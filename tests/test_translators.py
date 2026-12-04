"""Unit tests for `hydrastream.translators` (Procrustes, Ridge, Platonic PCA, Linear & DoublePlatonic operators)."""
from __future__ import annotations

import torch

from hydrastream.translators import (
    DoublePlatonicCartridge,
    LinearSkillOperator,
    fit_lmhead_alignment,
    fit_platonic_pca,
    fit_read_alignment,
    match_word_boundary_offsets,
    solve_procrustes,
    solve_ridge,
    transplant_kv_bank,
)


def test_procrustes_exact_orthogonal_recovery() -> None:
    torch.manual_seed(0)
    Q, _ = torch.linalg.qr(torch.randn(32, 32))
    X = torch.randn(200, 32)
    Y = (X @ Q) * 2.5
    W = solve_procrustes(X, Y)
    assert torch.allclose(X @ W, Y, atol=1e-4)
    # Columns must be orthogonal up to global scale
    gram = W.T @ W
    diag_mean = gram.diag().mean()
    assert torch.allclose(gram, torch.eye(32) * diag_mean, atol=1e-4)


def test_fit_read_and_lmhead_alignment_platonic_pca() -> None:
    torch.manual_seed(1)
    # Shared 16-dim latent signal embedded into two different model dimensions (48 vs 64)
    latent = torch.randn(300, 16)
    A_basis, _ = torch.linalg.qr(torch.randn(48, 16))
    B_basis, _ = torch.linalg.qr(torch.randn(64, 16))
    H_a = latent @ A_basis.T + 0.05 * torch.randn(300, 48)
    H_b = latent @ B_basis.T + 0.05 * torch.randn(300, 64)

    align_pca = fit_read_alignment(H_a, H_b, method="ridge", pca_k=16)
    align_full = fit_read_alignment(H_a, H_b, method="ridge", pca_k=None)
    assert align_pca.P_src.shape == (48, 16)
    assert align_pca.P_dst.shape == (64, 16)
    assert align_pca.r2 > 0.95
    assert align_pca.r2 > align_full.r2

    # Exact logit preservation on shared unembedding
    E_a = latent @ A_basis.T
    E_b = latent @ B_basis.T
    P_src, P_dst, r2_lm = fit_lmhead_alignment(E_a, E_b, method="ridge", pca_k=16)
    assert P_src.shape == (48, 16) and P_dst.shape == (64, 16)
    assert r2_lm > 0.99


def test_linear_skill_operator_exact_fold() -> None:
    torch.manual_seed(2)
    Q, _ = torch.linalg.qr(torch.randn(32, 32))
    # Exact isometric relation between Model A and Model B
    op_a = LinearSkillOperator(d_model=32, rank=8)
    with torch.no_grad():
        op_a.out_proj.weight.normal_(std=0.1)

    H_a = torch.randn(4, 5, 32)
    H_b = H_a @ Q.T  # H_b @ Q == H_a
    E_a = torch.randn(50, 32)
    E_b = E_a @ Q.T  # E_b @ Q == E_a

    # Fold with R_read = Q (H_b @ Q == H_a) and P_lm = Q (E_b @ Q == E_a)
    op_b = op_a.fold_to_target(R_read=Q, P_lm=Q)
    logits_a = op_a.forward_delta_h(H_a) @ E_a.T
    logits_b = op_b.forward_delta_h(H_b) @ E_b.T
    assert torch.allclose(logits_a, logits_b, atol=1e-4)


def test_double_platonic_cartridge_bit_exact_transplant() -> None:
    torch.manual_seed(3)
    d_a, d_b, k = 48, 32, 16
    mu_a, P_a = fit_platonic_pca(torch.randn(100, d_a), k)
    mu_b, P_b = fit_platonic_pca(torch.randn(100, d_b), k)
    ca = DoublePlatonicCartridge(d_a, k_dim=k, arch="pure_nl", d_side=16, n_layers=2, mu_in=mu_a, P_in=P_a, P_write=P_a, P_lm=P_a)
    with torch.no_grad():
        ca.write_coeff.weight.normal_(std=0.1)
        ca.out_coeff.weight.normal_(std=0.1)

    cb = ca.transplant_to_target(mu_b, P_b, P_b, P_b)
    # 100% of learned weights must be bit-exact copies
    for (n1, p1), (n2, p2) in zip(ca.named_parameters(), cb.named_parameters()):
        assert n1 == n2
        assert torch.equal(p1, p2)

    h_b = torch.randn(2, 6, d_b)
    pos = torch.arange(6).unsqueeze(0).expand(2, 6)
    z_b, caches = cb.forward_side(h_b, pos)
    assert z_b.shape == (2, 6, 16)
    assert len(caches) == 2
    assert cb.write_delta(z_b).shape == (2, 6, d_b)
    assert cb.lm_delta_h(z_b).shape == (2, 6, d_b)

    # Cross-tokenizer token-wise PureMLP must be position-invariant (independent of RoPE/sequence length)
    ca_mlp = DoublePlatonicCartridge(d_a, k_dim=k, arch="pure_mlp", d_side=16, n_layers=2, mu_in=mu_a, P_in=P_a, P_write=P_a, P_lm=P_a)
    cb_mlp = ca_mlp.transplant_to_target(mu_b, P_b, P_b, P_b)
    z_full, _ = cb_mlp.forward_side(h_b, pos)
    z_last, _ = cb_mlp.forward_side(h_b[:, -1:, :], torch.zeros((2, 1), dtype=torch.long))
    assert torch.allclose(z_full[:, -1:, :], z_last, atol=1e-5)


def test_kv_transplant_and_word_boundary_offsets() -> None:
    torch.manual_seed(4)
    k_a, v_a = torch.randn(16, 32), torch.randn(16, 32)
    W_k, W_v = torch.randn(32, 48), torch.randn(32, 48)
    k_b, v_b = transplant_kv_bank(k_a, v_a, W_k, W_v, alpha=2.0)
    perm = torch.randperm(16)
    k_bp, v_bp = transplant_kv_bank(k_a[perm], v_a[perm], W_k, W_v, alpha=2.0)
    assert torch.allclose(k_bp, k_b[perm], atol=1e-5)
    assert torch.allclose(v_bp, v_b[perm], atol=1e-5)

    # Word boundary matcher across different subword splits of "Hello world!"
    off_a = [(0, 0), (0, 5), (5, 11), (11, 12)]
    off_b = [(0, 0), (0, 2), (2, 5), (5, 8), (8, 11), (11, 12)]
    ia, ib = match_word_boundary_offsets(off_a, off_b)
    assert ia == [1, 2, 3]
    assert ib == [2, 4, 5]
