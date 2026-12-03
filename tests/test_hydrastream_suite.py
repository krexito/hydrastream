"""Comprehensive CPU unit test suite for all migrated `HydraStream` modules."""
from __future__ import annotations

from pathlib import Path

import torch

from hydrastream.cartridges import (
    HydraStreamVault,
    HydraStreamWarp,
    SharpKVMemoryBank,
    SplitPassBus,
    build_generation_schedule,
    compute_unsupervised_maj_rewards,
)
from hydrastream.core import HydraStream2DModel, depth_curriculum_schedule, topk_draft_kl_loss
from hydrastream.format import load_hstream_state_dict, save_hstream
from hydrastream.routers import CosineTopKRouter, Pass1SkillRouter, TokenVaultGate


def test_vault_and_warp_zero_init_identity() -> None:
    vault = HydraStreamVault(d_model=64, write_attn_layers=[0, 1], d_side=32, n_heads=4, d_ff=64, n_slots=16)
    h0, h1 = torch.randn(2, 6, 64), torch.randn(2, 6, 64)
    z = vault.compute_z([h0, h1])
    zc = vault.pass_z_capped(z, 0)
    assert torch.allclose(vault.attn_delta(0, zc, torch.float32), torch.zeros_like(h0), atol=1e-6)
    assert torch.allclose(vault.mlp_delta(0, zc, torch.float32), torch.zeros_like(h0), atol=1e-6)

    warp = HydraStreamWarp(d_model=64, write_attn_layers=[0, 1], d_side=32, n_heads=4, d_ff=64)
    zw = warp.compute_z([h0])
    assert torch.allclose(warp.attn_delta(0, warp.pass_z_capped(zw, 0), torch.float32), torch.zeros_like(h0), atol=1e-6)

    bank = SharpKVMemoryBank(d_side=32, n_slots=16, n_heads=4)
    x = torch.randn(2, 6, 32)
    assert torch.allclose(bank(x), x, atol=1e-6)


def test_routers_soft_hard_and_cosine_abstention() -> None:
    gate = TokenVaultGate(d_model=32, n_vaults=2, hard_top1=False)
    h = torch.randn(2, 5, 32)
    w_soft = gate(h)
    assert w_soft.shape == (2, 5, 2)
    assert torch.all(w_soft.sum(dim=-1) <= 1.0 + 1e-5)

    with torch.no_grad():
        gate.proj.bias.copy_(torch.tensor([0.0, 3.0, -2.0]))
    w_hard = gate(h, hard_top1=True)
    assert torch.all(w_hard[..., 0] == 1.0) and torch.all(w_hard[..., 1] == 0.0)

    p1 = Pass1SkillRouter(d_model=32, n_skills=3)
    assert p1(h[:, -1, :]).shape == (2, 3)

    cos_r = CosineTopKRouter(d_model=16, min_score=0.6)
    f_math = torch.zeros(4, 16); f_math[:, 0] = 1.0
    f_code = torch.zeros(4, 16); f_code[:, 1] = 1.0
    cos_r.register_cartridge("math", f_math)
    cos_r.register_cartridge("code", f_code)
    q = torch.zeros(3, 16)
    q[0, 0] = 1.0  # math
    q[1, 1] = 1.0  # code
    q[2, 2] = 1.0  # OOD -> abstain (-1)
    idxs, _ = cos_r.route(q, top_k=1)
    assert idxs.squeeze(-1).tolist() == [0, 1, -1]


def test_hydrastream_2d_dense_and_swarm_core_invariance() -> None:
    for attn_type in ("mha", "tala"):
        for arch in ("dense", "swarm"):
            m = HydraStream2DModel(
                vocab_size=128,
                d_model=32,
                n_layers=2,
                n_heads=4,
                d_ff=64,
                max_len=32,
                arch=arch,
                n_agents=4,
                max_loops=2,
                attn_type=attn_type,
            ).eval()
            idx = torch.randint(0, 128, (2, 8))
            # At init, side_down / agent_down are zero -> mode_k=0 and mode_k=2 must match bit-exact!
            with torch.no_grad():
                o0, _ = m.forward_all_loops(idx, mode_k=0, n_loops=2)
                o2, _ = m.forward_all_loops(idx, mode_k=2, n_loops=2)
            assert torch.allclose(o0[-1], o2[-1], atol=1e-5)

    phase, n_loops, ks, lr = depth_curriculum_schedule(0.92, base_lr=6e-4, max_loops=2)
    assert phase == "cooldown_kl" and n_loops == 2 and ks == (2, 1, 0) and lr < 6e-4
    kl = topk_draft_kl_loss(torch.randn(2, 4, 128), torch.randn(2, 4, 128), k=16)
    assert kl.ndim == 0 and float(kl.item()) >= 0.0


def test_tala_kv_cache_equivalence_compression_and_width_invariance() -> None:
    torch.manual_seed(42)
    idx = torch.randint(0, 128, (2, 10))
    for attn_type in ("mha", "tala"):
        m = HydraStream2DModel(
            vocab_size=128,
            d_model=64,
            n_layers=4,
            n_heads=4,
            d_ff=128,
            max_len=32,
            arch="swarm",
            n_agents=4,
            max_loops=4,
            attn_type=attn_type,
            tala_d_base=32,
            tala_d_stage=8,
        ).eval()
        # Non-zero side/agent weights to verify KV cache invariance across widths
        with torch.no_grad():
            for blk in m.layers:
                blk.mlp.agent_down.normal_(0.0, 0.02)
            full_outs, _ = m.forward_all_loops(idx, mode_k=2, n_loops=4)

            # Prefill 6 tokens + 1-token decode + 3-token speculative verify chunk
            kv: dict[object, object] = {}
            o_pre, _ = m.forward_all_loops(idx[:, :6], mode_k=2, n_loops=4, kv_state=kv, pos_offset=0)
            o_dec, _ = m.forward_all_loops(idx[:, 6:7], mode_k=2, n_loops=4, kv_state=kv, pos_offset=6)
            o_ver, _ = m.forward_all_loops(idx[:, 7:10], mode_k=2, n_loops=4, kv_state=kv, pos_offset=7)

            cat_out = torch.cat([o_pre[-1], o_dec[-1], o_ver[-1]], dim=1)
            assert torch.allclose(cat_out, full_outs[-1], atol=1e-4)

            # Width invariance: KV cache built at mode_k=0 must be bit-exact to mode_k=2!
            kv_w0: dict[object, object] = {}
            m.forward_all_loops(idx, mode_k=0, n_loops=4, kv_state=kv_w0, pos_offset=0)
            if attn_type == "tala":
                assert torch.allclose(kv["c_base"], kv_w0["c_base"], atol=1e-5)  # type: ignore[arg-type]
                assert torch.allclose(kv[(3, 3)], kv_w0[(3, 3)], atol=1e-5)  # type: ignore[arg-type]

    # Measure real KV cache compression ratio at d_model=512, 6L x 4 loops
    m_mha = HydraStream2DModel(
        vocab_size=128, d_model=512, n_layers=6, n_heads=8, d_ff=1024, max_len=32,
        arch="swarm", max_loops=4, attn_type="mha",
    ).eval()
    m_tala = HydraStream2DModel(
        vocab_size=128, d_model=512, n_layers=6, n_heads=8, d_ff=1024, max_len=32,
        arch="swarm", max_loops=4, attn_type="tala", tala_d_base=256, tala_d_stage=64,
    ).eval()
    kv_mha: dict[object, object] = {}
    kv_tala: dict[object, object] = {}
    with torch.no_grad():
        m_mha.forward_all_loops(idx, mode_k=2, n_loops=4, kv_state=kv_mha)
        m_tala.forward_all_loops(idx, mode_k=2, n_loops=4, kv_state=kv_tala)
    ratio = HydraStream2DModel.kv_cache_nbytes(kv_mha) / HydraStream2DModel.kv_cache_nbytes(kv_tala)
    assert ratio > 13.0, f"Expected >13x KV compression, got {ratio:.2f}x"

    # Verify gradient flow through TALA base & stage projections
    m_grad = HydraStream2DModel(
        vocab_size=64, d_model=32, n_layers=2, n_heads=4, d_ff=64, max_len=16,
        arch="swarm", max_loops=2, attn_type="tala",
    )
    outs, aux = m_grad.forward_all_loops(torch.randint(0, 64, (2, 8)), mode_k=2, n_loops=2)
    (outs[-1].square().mean() + 0.01 * aux).backward()
    assert m_grad.tala_base_proj is not None and m_grad.tala_base_proj.weight.grad is not None
    assert m_grad.layers[0].attn.stage_proj.weight.grad is not None  # type: ignore[union-attr]


def test_ttt_rsi_rewards_and_schedule() -> None:
    rews, maj, cnt = compute_unsupervised_maj_rewards(["#### 42", "#### 42", "#### 7", "#### 42"], min_consensus=2)
    assert maj == "42" and cnt == 3 and rews == [1.0, 1.0, 0.0, 1.0]
    sched = build_generation_schedule(3)
    assert sched[0]["lr"] > sched[1]["lr"] > sched[2]["lr"]
    assert sched[0]["kl_beta"] < sched[1]["kl_beta"] < sched[2]["kl_beta"]


def test_hstream_binary_roundtrip_fp16_and_2bit(tmp_path: Path) -> None:
    bus = SplitPassBus(d_model=64, write_attn_layers=[0, 1], d_side=32, n_heads=4, d_ff=64)
    # Put non-zero weights to verify real compression & roundtrip
    with torch.no_grad():
        for p in bus.parameters():
            p.normal_(0.0, 0.05)

    p_fp16 = save_hstream(bus, tmp_path / "cart_fp16.hstream", quant_2bit=False, metadata={"name": "test"})
    sd_fp16, meta = load_hstream_state_dict(p_fp16)
    assert meta["name"] == "test"
    for k, v in bus.state_dict().items():
        assert torch.allclose(sd_fp16[k], v.half().float(), atol=1e-4)

    p_q2 = save_hstream(bus, tmp_path / "cart_q2.hstream", quant_2bit=True, group_size=64)
    sd_q2, _ = load_hstream_state_dict(p_q2)
    assert p_q2.stat().st_size < p_fp16.stat().st_size
    assert set(sd_q2.keys()) == set(bus.state_dict().keys())
