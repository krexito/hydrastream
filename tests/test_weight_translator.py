"""Unit tests for Weight-to-Weight Cartridge Translators (`hydrastream.cartridges.translator`)."""
from __future__ import annotations

import torch

from hydrastream.cartridges.translator import DirectKVBank, WeightSpaceTransformerTranslator


def test_direct_kv_bank_shapes_and_grad() -> None:
    torch.manual_seed(0)
    bank = DirectKVBank(d_model=32, n_slots=8, n_heads=1, tau=0.25)
    h = torch.randn(4, 3, 32)
    out = bank(h)
    assert out.shape == (4, 3, 32)

    # Functional batched weight injection must propagate gradients into keys and vals
    k = torch.randn(4, 8, 32, requires_grad=True)
    v = torch.randn(4, 8, 32, requires_grad=True)
    out_fn = DirectKVBank.apply_kv(h, k, v, n_heads=1, tau=0.25)
    assert out_fn.shape == (4, 3, 32)
    out_fn.sum().backward()
    assert k.grad is not None and v.grad is not None
    assert k.grad.abs().sum().item() > 0.0
    assert v.grad.abs().sum().item() > 0.0


def test_translator_permutation_equivariance() -> None:
    torch.manual_seed(1)
    translator = WeightSpaceTransformerTranslator(
        d_src=32, d_dst=48, d_trans=64, n_layers=2, n_heads=4, d_ff=128
    ).eval()

    k_a = torch.randn(2, 12, 32)
    v_a = torch.randn(2, 12, 32)
    k_b, v_b = translator(k_a, v_a)
    assert k_b.shape == (2, 12, 48)
    assert v_b.shape == (2, 12, 48)

    # Permuting input slots must produce the exact same permutation of output slots
    perm = torch.randperm(12)
    k_b_perm, v_b_perm = translator(k_a[:, perm, :], v_a[:, perm, :])
    assert torch.allclose(k_b_perm, k_b[:, perm, :], atol=1e-5)
    assert torch.allclose(v_b_perm, v_b[:, perm, :], atol=1e-5)


def test_translator_unbatched_matches_batched() -> None:
    torch.manual_seed(2)
    translator = WeightSpaceTransformerTranslator(
        d_src=16, d_dst=24, d_trans=32, n_layers=1, n_heads=4, d_ff=64
    ).eval()
    k_a = torch.randn(6, 16)
    v_a = torch.randn(6, 16)
    k_u, v_u = translator(k_a, v_a)
    k_b, v_b = translator(k_a.unsqueeze(0), v_a.unsqueeze(0))
    assert k_u.shape == (6, 24) and v_u.shape == (6, 24)
    assert torch.allclose(k_u, k_b.squeeze(0), atol=1e-6)
    assert torch.allclose(v_u, v_b.squeeze(0), atol=1e-6)
