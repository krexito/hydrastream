"""Weight-to-Weight Cartridge Translators (`theta_A -> theta_B` in a single forward pass).

Core ideas:
  1. **Functional End-to-End Training (Gauge-Free):** Instead of regressing target weights
     `theta_B` with MSE (which collapses under internal cartridge symmetries), `F_phi(theta_A)`
     outputs `theta_B_hat` and is trained directly through frozen Model B's task loss.
  2. **Permutation-Equivariant Weight-Space Transformer:** Each KV memory slot `(k_i, v_i)` is
     treated as a token (with no positional encoding), plus direct linear skip maps
     `d_A -> d_B`. This keeps translator size small (~MBs) and guarantees exact equivariance
     to arbitrary slot permutations in `theta_A`.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from hydrastream.cartridges.base import RMSNorm


class DirectKVBank(nn.Module):
    """Residual-space multi-head cosine-sharpened KV slot bank (`mem_keys`, `mem_vals`).

    Supports both stateful `nn.Parameter` execution and functional weight injection via
    `forward_with_weights(h, mem_keys, mem_vals)` for end-to-end hypernetwork training.
    """

    def __init__(self, d_model: int, n_slots: int = 16, n_heads: int = 4, tau: float = 0.25) -> None:
        super().__init__()
        assert d_model % n_heads == 0, f"d_model ({d_model}) must be divisible by n_heads ({n_heads})"
        self.d_model = int(d_model)
        self.n_slots = int(n_slots)
        self.n_heads = int(n_heads)
        self.head_dim = d_model // n_heads
        self.tau = float(tau)

        self.mem_keys = nn.Parameter(torch.randn(n_slots, d_model) * 0.05)
        self.mem_vals = nn.Parameter(torch.zeros(n_slots, d_model))

    @staticmethod
    def apply_kv(
        h: torch.Tensor,
        mem_keys: torch.Tensor,
        mem_vals: torch.Tensor,
        *,
        n_heads: int,
        tau: float = 0.25,
    ) -> torch.Tensor:
        """Apply KV slot bank `(mem_keys, mem_vals)` to hidden states `h` of shape `(B, T, D)`.

        `mem_keys` and `mem_vals` may be either `(S, D)` (shared across batch) or `(B, S, D)`
        (per-example / per-world translated weights).
        """
        B, T, D = h.shape
        H = int(n_heads)
        Dh = D // H

        q = h.float().view(B, T, H, Dh).transpose(1, 2)  # (B, H, T, Dh)
        if mem_keys.ndim == 2:
            S = mem_keys.shape[0]
            k = mem_keys.float().view(1, S, H, Dh).transpose(1, 2)  # (1, H, S, Dh)
            v = mem_vals.float().view(1, S, H, Dh).transpose(1, 2)
        else:
            S = mem_keys.shape[1]
            k = mem_keys.float().view(B, S, H, Dh).transpose(1, 2)  # (B, H, S, Dh)
            v = mem_vals.float().view(B, S, H, Dh).transpose(1, 2)

        q_n = F.normalize(q, dim=-1)
        k_n = F.normalize(k, dim=-1)
        scale = math.sqrt(float(Dh)) / float(tau)
        attn = torch.softmax(torch.matmul(q_n, k_n.transpose(-2, -1)) * scale, dim=-1)
        ctx = torch.matmul(attn, v).transpose(1, 2).contiguous().view(B, T, D)
        return ctx.to(h.dtype)

    def forward_with_weights(
        self,
        h: torch.Tensor,
        mem_keys: torch.Tensor,
        mem_vals: torch.Tensor,
    ) -> torch.Tensor:
        return self.apply_kv(h, mem_keys, mem_vals, n_heads=self.n_heads, tau=self.tau)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return self.forward_with_weights(h, self.mem_keys, self.mem_vals)


class _WeightSlotBlock(nn.Module):
    """Pre-norm non-causal self-attention + SwiGLU block operating across KV weight slots."""

    def __init__(self, d_trans: int, n_heads: int = 4, d_ff: int = 512) -> None:
        super().__init__()
        assert d_trans % n_heads == 0
        self.n_heads = int(n_heads)
        self.head_dim = d_trans // n_heads
        self.norm1 = RMSNorm(d_trans)
        self.qkv = nn.Linear(d_trans, 3 * d_trans, bias=False)
        self.o_proj = nn.Linear(d_trans, d_trans, bias=False)
        self.norm2 = RMSNorm(d_trans)
        self.gate_proj = nn.Linear(d_trans, d_ff, bias=False)
        self.up_proj = nn.Linear(d_trans, d_ff, bias=False)
        self.down_proj = nn.Linear(d_ff, d_trans, bias=False)

        nn.init.normal_(self.o_proj.weight, std=0.02)
        nn.init.normal_(self.down_proj.weight, std=0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, S, D = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).view(B, S, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        attn = F.softmax(torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim), dim=-1)
        out = torch.matmul(attn, v).transpose(1, 2).contiguous().view(B, S, D)
        x = x + self.o_proj(out)

        h2 = self.norm2(x)
        x = x + self.down_proj(F.silu(self.gate_proj(h2)) * self.up_proj(h2))
        return x


class WeightSpaceTransformerTranslator(nn.Module):
    """Permutation-equivariant Weight-Space Transformer `F_phi(K_A, V_A) -> (K_B, V_B)`.

    Combines:
      - Direct linear skip maps `k_skip: d_A -> d_B` and `v_skip: d_A -> d_B` (captures the
        first-order Procrustes/Ridge alignment immediately).
      - A stack of permutation-equivariant self-attention blocks over the `S` memory slots
        (captures nonlinear coordinate warps and multi-slot interference).
    """

    def __init__(
        self,
        d_src: int,
        d_dst: int,
        *,
        d_trans: int = 192,
        n_layers: int = 2,
        n_heads: int = 4,
        d_ff: int = 384,
    ) -> None:
        super().__init__()
        self.d_src = int(d_src)
        self.d_dst = int(d_dst)
        self.d_trans = int(d_trans)

        # Direct linear skip connections (Procrustes-like fast path)
        self.k_skip = nn.Linear(d_src, d_dst, bias=True)
        self.v_skip = nn.Linear(d_src, d_dst, bias=True)

        # Nonlinear slot-transformer path (zero-initialized output heads for stable start)
        self.k_in = nn.Linear(d_src, d_trans, bias=False)
        self.v_in = nn.Linear(d_src, d_trans, bias=False)
        self.in_norm = RMSNorm(d_trans)
        self.blocks = nn.ModuleList(
            [_WeightSlotBlock(d_trans, n_heads=n_heads, d_ff=d_ff) for _ in range(n_layers)]
        )
        self.out_norm = RMSNorm(d_trans)
        self.k_head = nn.Linear(d_trans, d_dst, bias=False)
        self.v_head = nn.Linear(d_trans, d_dst, bias=False)

        nn.init.zeros_(self.k_head.weight)
        nn.init.zeros_(self.v_head.weight)

    def forward(
        self,
        keys_src: torch.Tensor,
        vals_src: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Translate `(keys_src, vals_src)` from Model A's space to Model B's space.

        Accepts either `(S, d_src)` or `(B, S, d_src)` tensors and returns matching shapes
        with last dimension `d_dst`.
        """
        unbatched = keys_src.ndim == 2
        if unbatched:
            keys_src = keys_src.unsqueeze(0)
            vals_src = vals_src.unsqueeze(0)

        x = self.in_norm(self.k_in(keys_src) + self.v_in(vals_src))
        for blk in self.blocks:
            x = blk(x)
        x = self.out_norm(x)

        keys_dst = self.k_skip(keys_src) + self.k_head(x)
        vals_dst = self.v_skip(vals_src) + self.v_head(x)

        if unbatched:
            return keys_dst.squeeze(0), vals_dst.squeeze(0)
        return keys_dst, vals_dst

    def size_mb_fp16(self) -> float:
        return round(sum(p.numel() for p in self.parameters()) * 2 / (1024 * 1024), 3)
