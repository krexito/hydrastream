"""Fast CPU invariant & end-to-end tests for `HydraStreamVaultV2` (L1–L4 unified Memory OS)."""
from __future__ import annotations

from pathlib import Path

import torch
import torch.nn.functional as F

from hydrastream.cartridges import (
    HydraStreamVaultV2,
    MergeableHLL,
    pack_ext_rabitq_2bit,
    unpack_ext_rabitq_2bit,
)


def test_vault_v2_zero_init_identity() -> None:
    torch.manual_seed(0)
    vault = HydraStreamVaultV2(d_model=64, d_key=32, sleep_rank=16)
    h = torch.randn(2, 8, 64)
    # Zero-init L4 adapter must be bit-exact identity both when enabled and disabled!
    assert float((vault.apply_permanent(h, enabled=True) - h).abs().max().item()) == 0.0
    assert float((vault.apply_permanent(h, enabled=False) - h).abs().max().item()) == 0.0


def test_2bit_ext_rabitq_packing_and_compression() -> None:
    torch.manual_seed(1)
    x = F.normalize(torch.randn(256, 64), dim=-1)
    packed, scales = pack_ext_rabitq_2bit(x)
    assert packed.dtype == torch.uint8
    assert packed.shape == (256, 16)  # 4x fewer bytes than uint8, 8x fewer than fp16!
    assert scales.dtype == torch.float16
    recon = unpack_ext_rabitq_2bit(packed) * scales.float().unsqueeze(-1)
    cos = float(F.cosine_similarity(x, recon, dim=-1).mean().item())
    assert cos > 0.90, f"Unexpectedly low 2-bit cosine: {cos}"


def test_mergeable_hll_permutation_invariance_and_accuracy() -> None:
    torch.manual_seed(2)
    ids = torch.randint(0, 2000, (20_000,), dtype=torch.int64)
    exact = int(torch.unique(ids).numel())

    s1, s2 = MergeableHLL(p=11), MergeableHLL(p=11)
    s1.add_ids(ids[:10_000])
    s2.add_ids(ids[10_000:])

    m_fwd = MergeableHLL(p=11)
    m_fwd.merge_from(s1)
    m_fwd.merge_from(s2)

    m_rev = MergeableHLL(p=11)
    m_rev.merge_from(s2)
    m_rev.merge_from(s1)

    assert m_fwd.estimate() == m_rev.estimate()
    mre = abs(m_fwd.estimate() - exact) / exact
    assert mre < 0.08, f"HLL relative error too high: {mre:.3f}"


def test_vault_v2_ingest_query_save_load_roundtrip(tmp_path: Path) -> None:
    torch.manual_seed(3)
    vault = HydraStreamVaultV2(d_model=64, d_key=64, salience_hid=32, recsa_block_size=32)
    h = F.normalize(torch.randn(512, 64), dim=-1)
    ids = torch.arange(512, dtype=torch.int64)

    stats = vault.ingest(h, entity_ids=ids)
    assert stats["total_slots"] == 512
    assert vault.num_slots == 512
    assert vault.bank_vram_bytes == 512 * (64 // 4) + 512 * 2

    # Exact self-query should hit Top-1 = 100%
    q = h[:16]
    res = vault.query(q, top_k=4, rerank_beam=16)
    assert res.indices.shape == (16, 4)
    assert res.synthesized.shape == (16, 64)
    gt = torch.arange(16)
    assert float((res.indices[:, 0] == gt).float().mean().item()) == 1.0

    # Save & reload hot-plug roundtrip must be bit-exact
    save_path = vault.save(tmp_path / "vault_v2.hstream")
    loaded = HydraStreamVaultV2.load(save_path)
    res2 = loaded.query(q, top_k=4, rerank_beam=16)
    assert torch.equal(res.indices, res2.indices)
    assert float((res.synthesized - res2.synthesized).abs().max().item()) < 1e-5
    assert loaded.estimate_distinct() == vault.estimate_distinct()


def test_vault_v2_sleep_consolidation_and_eviction() -> None:
    torch.manual_seed(4)
    d, v = 64, 128
    vault = HydraStreamVaultV2(d_model=d, d_key=32, sleep_rank=32)
    lm_head = F.normalize(torch.randn(v, d), dim=-1) * 4.0
    fact_h = F.normalize(torch.randn(16, d), dim=-1)
    fact_y = torch.randint(0, v, (16,))
    prose_h = F.normalize(torch.randn(32, d), dim=-1)

    vault.ingest(fact_h)
    assert vault.num_slots == 16

    # Before sleep: zero-init permanent adapter has low random accuracy on unseen facts
    pre_acc = float(((vault.apply_permanent(fact_h) @ lm_head.T).argmax(-1) == fact_y).float().mean().item() * 100.0)
    assert pre_acc < 30.0

    # Run L4 sleep consolidation + full volatile eviction!
    out = vault.sleep_consolidate(fact_h, fact_y, prose_h, lm_head, steps=120, prose_kl=1.0, evict_after=True)
    assert vault.num_slots == 0
    assert out["post_sleep_recall_pct"] == 100.0
    # Unplugging (`enabled=False`) still restores bit-exact base hidden state!
    assert float((vault.apply_permanent(prose_h, enabled=False) - prose_h).abs().max().item()) == 0.0
