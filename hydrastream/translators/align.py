"""Zero-Train Cross-Model Alignment Primitives (`Procrustes` Plato's Key, `Ridge`, `Platonic PCA`).

All linear algebra runs in float64 for numerical stability and returns float32 projection matrices.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import torch


def rms_norm_unit(h: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Parameter-free unit RMS normalization along the last dimension."""
    xf = h.float()
    return xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)


def solve_ridge(X: torch.Tensor, Y: torch.Tensor, reg_scale: float = 1e-2) -> torch.Tensor:
    """Closed-form Ridge regression solving `min_W || X @ W - Y ||_F^2 + lam || W ||_F^2`.

    Returns `W` of shape `(X.shape[1], Y.shape[1])` in float32.
    """
    Xd, Yd = X.double(), Y.double()
    lam = float(reg_scale) * (Xd.pow(2).sum() / max(1, Xd.shape[1]))
    eye = torch.eye(Xd.shape[1], device=X.device, dtype=torch.float64)
    return torch.linalg.solve(Xd.T @ Xd + lam * eye, Xd.T @ Yd).float()


def solve_procrustes(X: torch.Tensor, Y: torch.Tensor) -> torch.Tensor:
    """Orthogonal Procrustes (*Plato's Key*): `W = s * U @ Vt` with orthonormal/semi-orthogonal columns.

    Preserves exact angles (avoids Ridge angular shrinkage at high `alpha`), scaled by the optimal
    global scalar `s` minimizing `|| X @ W - Y ||_F^2`.
    """
    Xd, Yd = X.double(), Y.double()
    U, _, Vt = torch.linalg.svd(Xd.T @ Yd, full_matrices=False)
    R = U @ Vt
    XR = Xd @ R
    scale = (XR * Yd).sum() / XR.pow(2).sum().clamp_min(1e-12)
    return (R * scale).float()


def fit_platonic_pca(X: torch.Tensor, k: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Fit mean `mu` `(D,)` and Top-`k` right singular basis `V_k` `(D, k)` on `X` `(N, D)`."""
    Xf = X.float()
    mu = Xf.mean(dim=0)
    Xc = (Xf - mu).double()
    _, _, Vt = torch.linalg.svd(Xc, full_matrices=False)
    V_k = Vt[:k].T.float().contiguous()
    return mu, V_k


@dataclass
class SubspaceAlignment:
    """Aligned read or write projection between Model A (source) and Model B (target)."""

    mu_src: torch.Tensor
    mu_dst: torch.Tensor
    P_src: torch.Tensor  # (D_src, K)
    P_dst: torch.Tensor  # (D_dst, K)
    r2: float


def fit_read_alignment(
    H_src: torch.Tensor,
    H_dst: torch.Tensor,
    *,
    method: str = "ridge",
    pca_k: int | None = None,
    reg_scale: float = 1e-2,
) -> SubspaceAlignment:
    """Align `H_dst` -> `H_src` (or Top-`pca_k` Platonic subspace of `H_src`).

    After alignment: `(H_dst - mu_dst) @ P_dst ≈ (H_src - mu_src) @ P_src`.
    """
    mu_src = H_src.float().mean(dim=0)
    mu_dst = H_dst.float().mean(dim=0)
    Hs_c = H_src.float() - mu_src
    Hd_c = H_dst.float() - mu_dst

    if pca_k is not None:
        _, P_src = fit_platonic_pca(H_src, pca_k)
        target = Hs_c @ P_src
    else:
        P_src = torch.eye(H_src.shape[1], device=H_src.device, dtype=torch.float32)
        target = Hs_c

    if method == "procrustes":
        P_dst = solve_procrustes(Hd_c, target)
    elif method == "ridge":
        P_dst = solve_ridge(Hd_c, target, reg_scale=reg_scale)
    else:
        raise ValueError(f"Unknown alignment method: {method!r}")

    pred = Hd_c @ P_dst
    r2 = 1.0 - (pred - target).pow(2).sum().item() / target.pow(2).sum().clamp_min(1e-12).item()
    return SubspaceAlignment(mu_src=mu_src, mu_dst=mu_dst, P_src=P_src, P_dst=P_dst, r2=r2)


def fit_lmhead_alignment(
    E_src: torch.Tensor,
    E_dst: torch.Tensor,
    *,
    method: str = "ridge",
    pca_k: int | None = None,
    reg_scale: float = 1e-3,
) -> tuple[torch.Tensor, torch.Tensor, float]:
    """Fit exact logit-preserving map `P_dst` such that `E_dst @ P_dst ≈ E_src @ P_src`.

    For any source residual delta `u` (in `K` dims if `pca_k` else `D_src` dims),
    `E_dst @ (P_dst @ u) ≈ E_src @ (P_src @ u)` matches logits across all shared tokens.
    Returns `(P_src, P_dst, r2)`.
    """
    Es, Ed = E_src.float(), E_dst.float()
    if pca_k is not None:
        _, _, Vt = torch.linalg.svd(Es.double(), full_matrices=False)
        P_src = Vt[:pca_k].T.float().contiguous()
        target = Es @ P_src
    else:
        P_src = torch.eye(Es.shape[1], device=Es.device, dtype=torch.float32)
        target = Es

    if method == "procrustes":
        P_dst = solve_procrustes(Ed, target)
    elif method == "ridge":
        P_dst = solve_ridge(Ed, target, reg_scale=reg_scale)
    else:
        raise ValueError(f"Unknown alignment method: {method!r}")

    r2 = 1.0 - (Ed @ P_dst - target).pow(2).sum().item() / target.pow(2).sum().clamp_min(1e-12).item()
    return P_src, P_dst, r2


def match_shared_vocab_tokens(
    tok_src: Any,
    tok_dst: Any,
    *,
    vocab_limit_src: int | None = None,
    vocab_limit_dst: int | None = None,
    exclude_strings: set[str] | None = None,
) -> tuple[list[int], list[int], list[str]]:
    """Find exact decoded single-token string matches shared across two incompatible tokenizers."""
    def _build(tok: Any, limit: int | None) -> dict[str, int]:
        n = len(tok) if limit is None else min(int(limit), len(tok))
        decoded = tok.batch_decode([[i] for i in range(n)], skip_special_tokens=False)
        mp: dict[str, int] = {}
        for i, s in enumerate(decoded):
            if s and s not in mp:
                mp[s] = i
        return mp

    mp_s = _build(tok_src, vocab_limit_src)
    mp_d = _build(tok_dst, vocab_limit_dst)
    excl = exclude_strings or set()
    shared = sorted(s for s in (set(mp_s.keys()) & set(mp_d.keys())) if s not in excl)
    return [mp_s[s] for s in shared], [mp_d[s] for s in shared], shared


def match_word_boundary_offsets(
    offsets_src: Sequence[tuple[int, int]],
    offsets_dst: Sequence[tuple[int, int]],
) -> tuple[list[int], list[int]]:
    """Return token index pairs `(idx_src, idx_dst)` ending at the exact same character offset.

    Enables cross-tokenizer hidden-state alignment (`R²_read ≈ 0.84` between Qwen2 and Llama)
    using HuggingFace fast tokenizers' `return_offsets_mapping=True`.
    """
    end_s = {end: idx for idx, (st, end) in enumerate(offsets_src) if end > st and idx > 0}
    end_d = {end: idx for idx, (st, end) in enumerate(offsets_dst) if end > st and idx > 0}
    shared_ends = sorted(set(end_s.keys()) & set(end_d.keys()))
    return [end_s[c] for c in shared_ends], [end_d[c] for c in shared_ends]
