"""CPU unit tests for HydraVault v3 (2.5-bpw O(1) Lexical Bank + Spherical IVF Hot-Plug)."""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from hydrastream.cartridges.vault_v3 import (
    HydraVaultV3,
    HydraVaultV3Config,
    SphericalIVFVaultO1,
    log2bit_ste,
    pack_log2bit_table,
    packed_log2bit_bytes,
    unpack_log2bit_table,
)


def test_log2bit_pack_unpack_and_compression() -> None:
    torch.manual_seed(0)
    w = torch.randn(256, 32) * 0.05
    ste_w = log2bit_ste(w, group_size=16)
    packed, scales = pack_log2bit_table(w, group_size=16)
    unpacked = unpack_log2bit_table(packed, scales, group_size=16)
    assert (ste_w - unpacked).abs().max().item() < 5e-4
    bf16_bytes = w.numel() * 2
    packed_bytes = packed_log2bit_bytes(w.numel(), group_size=16, fp8_scale=True)
    assert abs(bf16_bytes / packed_bytes - 6.40) < 1e-6


def test_hv3_disk_serialization_wipe_and_reload(tmp_path) -> None:
    torch.manual_seed(42)
    cfg = HydraVaultV3Config(vocab_size=64, d_model=64, d_e=32, n_hash=1024, d_kv=32, n_buckets=32)
    vault = HydraVaultV3(cfg)
    vault.eval()

    x = torch.randint(0, 64, (2, 16))
    h = torch.randn(2, 16, 64)
    with torch.no_grad():
        e_before = vault.lookup_lexical(x)
        out_before = vault.inject_late(vault.inject_early(h, e_before), e_before)

    hv3_file = tmp_path / "test_bank.hv3"
    disk_bytes = vault.save_packed_hv3(str(hv3_file))
    assert disk_bytes > 0

    # Wipe weights and verify output changes
    with torch.no_grad():
        for emb in vault.lexical.modules():
            if isinstance(emb, torch.nn.Embedding):
                emb.weight.zero_()
        e_wiped = vault.lookup_lexical(x)
        out_wiped = vault.inject_late(vault.inject_early(h, e_wiped), e_wiped)
    assert (out_before - out_wiped).abs().max().item() > 1e-4

    # Reload strictly from disk with STE disabled
    vault.load_packed_hv3(str(hv3_file))
    vault.lexical.use_log2bit_qat = False
    with torch.no_grad():
        e_reloaded = vault.lookup_lexical(x)
        out_reloaded = vault.inject_late(vault.inject_early(h, e_reloaded), e_reloaded)
    assert (out_before - out_reloaded).abs().max().item() < 5e-3


def test_strict_zero_causal_leak_and_grad_flow() -> None:
    torch.manual_seed(1)
    cfg = HydraVaultV3Config(vocab_size=64, d_model=64, d_e=32, n_hash=512, d_kv=32, n_buckets=32)
    vault = HydraVaultV3(cfg)
    vault.eval()

    x1 = torch.randint(0, 64, (2, 16))
    x2 = x1.clone()
    x2[:, 8:] = (x2[:, 8:] + 7) % 64
    h1 = torch.randn(2, 16, 64)
    h2 = h1.clone()
    h2[:, 8:] = torch.randn_like(h2[:, 8:])

    with torch.no_grad():
        o1 = vault.inject_semantic(vault.inject_early(h1, vault.lookup_lexical(x1)), include_hotplug=False)
        o2 = vault.inject_semantic(vault.inject_early(h2, vault.lookup_lexical(x2)), include_hotplug=False)
    assert (o1[:, :8] - o2[:, :8]).abs().max().item() == 0.0

    # Gradient flow through STE
    vault.train()
    e = vault.lookup_lexical(x1)
    loss = vault.inject_late(vault.inject_early(h1, e), e).pow(2).mean()
    loss.backward()
    lex_grad = sum(p.grad.abs().sum().item() for p in vault.lexical.parameters() if p.grad is not None)
    assert lex_grad > 0.0


def test_anisotropy_calibrated_hotplug_paraphrase_2hop_and_prose_guard() -> None:
    torch.manual_seed(7)
    d_model, d_kv = 256, 64
    vault = SphericalIVFVaultO1(
        d_model=d_model,
        d_kv=d_kv,
        n_buckets=128,
        top_k_buckets=4,
        slots_per_bucket=4,
        hotplug_slots_per_bucket=8,
        tau=0.25,
        use_log2bit_qat=False,
    )
    with torch.no_grad():
        vault.out_scale.fill_(1.0)

    # Simulate anisotropic Transformer hidden states (shared strong mean cone, cos ~ 0.88)
    n_facts = 64
    cone_dir = F.normalize(torch.randn(1, d_model), dim=-1) * math.sqrt(d_model)
    residuals = F.normalize(torch.randn(n_facts, d_model), dim=-1) * math.sqrt(d_model)
    h_keys = 2.0 * cone_dir + 0.5 * residuals
    v_targets = F.normalize(torch.randn(n_facts, d_kv), dim=-1)

    vault.calibrate_anisotropy(h_keys)
    n_written = vault.write_facts_o1(h_keys, v_targets, write_probes=2)
    assert n_written == n_facts

    def query_kv(h_in: torch.Tensor) -> torch.Tensor:
        delta = vault(h_in.unsqueeze(0), include_hotplug=True).squeeze(0) - h_in
        return F.linear(delta, vault.w_o.weight.t())

    with torch.no_grad():
        # Exact recall
        sim_exact = F.normalize(query_kv(h_keys), dim=-1) @ v_targets.t()
        exact_acc = (sim_exact.argmax(dim=-1) == torch.arange(n_facts)).float().mean().item()
        assert exact_acc >= 0.98

        # Paraphrase recall (cos=0.90 around centered concept)
        centered = h_keys - vault.h_mean
        noise = F.normalize(torch.randn_like(centered), dim=-1) * centered.norm(dim=-1, keepdim=True)
        h_para = vault.h_mean + 0.90 * centered + 0.435 * noise
        sim_para = F.normalize(query_kv(h_para), dim=-1) @ v_targets.t()
        para_acc = (sim_para.argmax(dim=-1) == torch.arange(n_facts)).float().mean().item()
        assert para_acc >= 0.85

        # 2-Hop chained lookup
        vault.clear_hotplug()
        vault.h_mean.zero_()
        n_chains = 32
        h_a = F.normalize(torch.randn(n_chains, d_model), dim=-1) * math.sqrt(d_model)
        h_b = F.normalize(torch.randn(n_chains, d_model), dim=-1) * math.sqrt(d_model)
        v_c = F.normalize(torch.randn(n_chains, d_kv), dim=-1)
        vault.write_facts_o1(h_a, F.linear(h_b, vault.w_o.weight.t()))
        vault.write_facts_o1(h_b, v_c)

        delta1 = vault(h_a.unsqueeze(0), include_hotplug=True).squeeze(0) - h_a
        h_mid = F.normalize(delta1, dim=-1) * math.sqrt(d_model)
        sim_hop2 = F.normalize(query_kv(h_mid), dim=-1) @ v_c.t()
        hop2_acc = (sim_hop2.argmax(dim=-1) == torch.arange(n_chains)).float().mean().item()
        assert hop2_acc >= 0.90

        # Prose Guard: unmatched queries remain quiet via Softmax-1 null anchor
        h_prose = F.normalize(torch.randn(64, d_model), dim=-1) * math.sqrt(d_model)
        prose_norm = (vault(h_prose.unsqueeze(0), include_hotplug=True).squeeze(0) - h_prose).norm(dim=-1).mean().item()
        hit_norm = (vault(h_b.unsqueeze(0), include_hotplug=True).squeeze(0) - h_b).norm(dim=-1).mean().item()
        assert hit_norm > 2.0 * prose_norm
