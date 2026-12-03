"""`HydraStream-Vault`: Plug-in Key-Value Memory Cartridge (`Block0 -> SharpKVMemoryBank -> Block1` + `Attn & MLP`).

Empirical benchmark (`Ouro-2.6B`, `7.38 MB` fp16, trained ONLY on 1-hop atomic facts):
  - 1-Hop Recall: `100.0%` (`32/32`)
  - Unseen 2-Hop Bridge: `100.0%` (`24/24`, beats Oracle-RAG `95.8%`)
  - Unseen 2-Entity Sum: `66.7%` (`16/24`, `+58.4 pts` over Attn-only KV v1)
  - Unseen 3-Hop Bridge+Math: `87.5%` (`21/24`, `+41.7 pts` over Oracle-RAG `45.8%`)
"""
from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from hydrastream.cartridges.base import NativeBusWrapper, RMSNorm, SplitPassBus


class SharpKVMemoryBank(nn.Module):
    """Addressable multi-head Key-Value slot memory with cosine-normalized sharpened attention (`tau=0.5`)."""

    def __init__(self, d_side: int, n_slots: int = 256, n_heads: int = 4, tau: float = 0.5) -> None:
        super().__init__()
        assert d_side % n_heads == 0
        self.d_side = int(d_side)
        self.n_slots = int(n_slots)
        self.n_heads = int(n_heads)
        self.head_dim = d_side // n_heads
        self.tau = float(tau)

        self.q_norm = RMSNorm(d_side)
        self.q_proj = nn.Linear(d_side, d_side, bias=False)
        self.mem_keys = nn.Parameter(torch.randn(n_slots, d_side) * 0.02)
        self.mem_vals = nn.Parameter(torch.randn(n_slots, d_side) * 0.02)
        self.out_proj = nn.Linear(d_side, d_side, bias=False)
        nn.init.normal_(self.q_proj.weight, std=0.02)
        nn.init.zeros_(self.out_proj.weight)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        B, T, D = z.shape
        H, Dh = self.n_heads, self.head_dim
        q = self.q_proj(self.q_norm(z)).view(B, T, H, Dh).transpose(1, 2)
        k = self.mem_keys.view(self.n_slots, H, Dh).transpose(0, 1).unsqueeze(0)
        v = self.mem_vals.view(self.n_slots, H, Dh).transpose(0, 1).unsqueeze(0)

        q_n = F.normalize(q.float(), dim=-1)
        k_n = F.normalize(k.float(), dim=-1)
        attn = torch.softmax(torch.matmul(q_n, k_n.transpose(-2, -1)) * (math.sqrt(float(Dh)) / self.tau), dim=-1)
        ctx = torch.matmul(attn, v.float()).transpose(1, 2).contiguous().view(B, T, D)
        return z + self.out_proj(ctx).to(z.dtype)


class HydraStreamVault(SplitPassBus):
    """`HydraStream-Vault`: Interleaved `Block0 -> SharpKVMemoryBank -> Block1` + dual `Attn & MLP` writers."""

    def __init__(
        self,
        d_model: int,
        write_attn_layers: list[int],
        *,
        n_slots: int = 256,
        mem_tau: float = 0.5,
        **kwargs: Any,
    ) -> None:
        super().__init__(d_model=d_model, write_attn_layers=write_attn_layers, **kwargs)
        self.kv_mem = SharpKVMemoryBank(self.d_side, n_slots=n_slots, n_heads=4, tau=mem_tau)
        self.mlp_writers = nn.ModuleList(
            [nn.Linear(self.d_side, self.d_model, bias=False) for _ in self.write_attn_layers]
        )
        for mw in self.mlp_writers:
            nn.init.zeros_(mw.weight)

    def compute_z(
        self,
        pass_hiddens: list[torch.Tensor],
        *,
        key_padding_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        z = None
        for tp, h in zip(self.tap_projs, pass_hiddens):
            dz = tp(h.float())
            z = dz if z is None else (z + dz)
        assert z is not None
        T_q = z.shape[1]
        if key_padding_mask is not None:
            pos_ids = (key_padding_mask.long().cumsum(dim=1) - 1).clamp_min(0)
        else:
            pos_ids = torch.arange(T_q, device=z.device, dtype=torch.long)

        z, _ = self.side_blocks[0](z, pos_ids=pos_ids, key_padding_mask=key_padding_mask, kv_cache=None)
        z = self.kv_mem(z)
        for blk in self.side_blocks[1:]:
            z, _ = blk(z, pos_ids=pos_ids, key_padding_mask=key_padding_mask, kv_cache=None)
        return self.side_norm(z)

    def mlp_delta(self, write_idx: int, z_capped: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        return self.mlp_writers[write_idx](z_capped).to(dtype)


VaultWrapper = NativeBusWrapper
