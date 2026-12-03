"""Core building blocks for pluggable `HydraStream` cartridges (zero external repo dependencies)."""
from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        rms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (xf * rms).to(x.dtype) * self.weight.to(x.dtype)


def apply_rope(x: torch.Tensor, pos: torch.Tensor, theta: float = 10000.0) -> torch.Tensor:
    """Apply rotary position embeddings to `x` of shape `(B, H, T, D)` using positions `(B, T)` or `(T,)`."""
    D = x.shape[-1]
    half = D // 2
    inv_freq = 1.0 / (theta ** (torch.arange(0, half, device=x.device, dtype=torch.float32) / float(half)))
    if pos.ndim == 1:
        freqs = pos.float()[None, :, None] * inv_freq[None, None, :]
    else:
        freqs = pos.float()[:, :, None] * inv_freq[None, None, :]
    cos = freqs.cos()[:, None, :, :]
    sin = freqs.sin()[:, None, :, :]
    x1, x2 = x.float()[..., :half], x.float()[..., half:]
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1).to(x.dtype)


class SideCausalAttention(nn.Module):
    """Lightweight causal self-attention with RoPE and optional KV cache."""

    def __init__(self, d_side: int, n_heads: int = 4) -> None:
        super().__init__()
        assert d_side % n_heads == 0
        self.d_side = int(d_side)
        self.n_heads = int(n_heads)
        self.head_dim = d_side // n_heads
        self.qkv = nn.Linear(d_side, 3 * d_side, bias=False)
        self.o_proj = nn.Linear(d_side, d_side, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        *,
        pos_ids: torch.Tensor,
        key_padding_mask: torch.Tensor | None = None,
        kv_cache: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        B, T_q, D = x.shape
        qkv = self.qkv(x).view(B, T_q, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        q = apply_rope(q, pos_ids)
        k = apply_rope(k, pos_ids)

        if kv_cache is not None:
            k_prev, v_prev = kv_cache
            k = torch.cat([k_prev, k], dim=2)
            v = torch.cat([v_prev, v], dim=2)
        new_cache = (k, v)
        T_k = k.shape[2]
        past_len = T_k - T_q

        scores = torch.matmul(q.float(), k.float().transpose(-2, -1)) / math.sqrt(self.head_dim)
        if T_q > 1:
            q_idx = torch.arange(past_len, T_k, device=x.device)[:, None]
            k_idx = torch.arange(T_k, device=x.device)[None, :]
            scores = scores.masked_fill(~(k_idx <= q_idx)[None, None, :, :], -1e9)
        if key_padding_mask is not None:
            valid = key_padding_mask[:, None, None, :].to(torch.bool)
            all_pad = ~valid.any(dim=-1, keepdim=True)
            scores = scores.masked_fill(~valid & ~all_pad, -1e9)

        attn = F.softmax(scores, dim=-1)
        out = torch.matmul(attn, v.float()).to(x.dtype)
        out = out.transpose(1, 2).contiguous().view(B, T_q, D)
        return self.o_proj(out), new_cache


class SideSwiGLU(nn.Module):
    def __init__(self, d_side: int, d_ff: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(d_side, d_ff, bias=False)
        self.up_proj = nn.Linear(d_side, d_ff, bias=False)
        self.down_proj = nn.Linear(d_ff, d_side, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class SideTransformerBlock(nn.Module):
    def __init__(self, d_side: int, n_heads: int = 4, d_ff: int = 256) -> None:
        super().__init__()
        self.norm1 = RMSNorm(d_side)
        self.attn = SideCausalAttention(d_side, n_heads=n_heads)
        self.norm2 = RMSNorm(d_side)
        self.mlp = SideSwiGLU(d_side, d_ff)

    def forward(
        self,
        x: torch.Tensor,
        *,
        pos_ids: torch.Tensor,
        key_padding_mask: torch.Tensor | None = None,
        kv_cache: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        h_attn, new_cache = self.attn(
            self.norm1(x), pos_ids=pos_ids, key_padding_mask=key_padding_mask, kv_cache=kv_cache
        )
        x = x + h_attn
        x = x + self.mlp(self.norm2(x))
        return x, new_cache


class SplitPassBus(nn.Module):
    """Acyclic Pass-Split `HydraStream` cartridge (Read Passes -> Side Transformer -> Write Passes).

    Strictly zero-initialized writers guarantee bit-exact `0.000000` difference from base at initialization.
    """

    def __init__(
        self,
        d_model: int,
        write_attn_layers: list[int],
        *,
        read_passes: tuple[int, ...] = (0, 1),
        write_passes: tuple[int, ...] = (2, 3),
        d_side: int = 128,
        n_side_layers: int = 2,
        n_heads: int = 4,
        d_ff: int = 256,
        z_cap: float = 3.5,
        logit_cap: float = 12.0,
    ) -> None:
        super().__init__()
        assert max(read_passes) < min(write_passes), "Read passes must strictly precede write passes (acyclic!)"
        self.d_model = int(d_model)
        self.read_passes = tuple(int(p) for p in read_passes)
        self.write_passes = tuple(int(p) for p in write_passes)
        self.write_attn_layers = [int(l) for l in write_attn_layers]
        self.d_side = int(d_side)
        self.z_cap = float(z_cap)
        self.logit_cap = float(logit_cap)

        self.tap_projs = nn.ModuleList(
            [nn.Sequential(RMSNorm(d_model), nn.Linear(d_model, d_side, bias=False)) for _ in self.read_passes]
        )
        self.side_blocks = nn.ModuleList(
            [SideTransformerBlock(d_side, n_heads=n_heads, d_ff=d_ff) for _ in range(n_side_layers)]
        )
        self.side_norm = RMSNorm(d_side)
        self.pass_projs = nn.ModuleList([nn.Linear(d_side, d_side, bias=False) for _ in self.write_passes])
        self.attn_writers = nn.ModuleList([nn.Linear(d_side, d_model, bias=False) for _ in self.write_attn_layers])
        self.out_proj = nn.Linear(d_side, d_model, bias=False)

        for tp in self.tap_projs:
            nn.init.normal_(tp[1].weight, std=0.02)
        for blk in self.side_blocks:
            nn.init.normal_(blk.attn.o_proj.weight, std=0.02 / math.sqrt(max(1, n_side_layers)))
            nn.init.normal_(blk.mlp.down_proj.weight, std=0.02 / math.sqrt(max(1, n_side_layers)))
        for pp in self.pass_projs:
            nn.init.zeros_(pp.weight)
        for aw in self.attn_writers:
            nn.init.zeros_(aw.weight)
        nn.init.zeros_(self.out_proj.weight)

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
        for blk in self.side_blocks:
            z, _ = blk(z, pos_ids=pos_ids, key_padding_mask=key_padding_mask, kv_cache=None)
        return self.side_norm(z)

    def pass_z_capped(self, z: torch.Tensor, write_pass_slot: int) -> torch.Tensor:
        zp = z + self.pass_projs[write_pass_slot](z)
        return self.z_cap * torch.tanh(zp / self.z_cap)

    def cap_z(self, z: torch.Tensor) -> torch.Tensor:
        return self.z_cap * torch.tanh(z / self.z_cap)

    def attn_delta(self, write_idx: int, z_capped: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        return self.attn_writers[write_idx](z_capped).to(dtype)

    def delta_logits(self, z_capped: torch.Tensor, lm_head: nn.Module) -> torch.Tensor:
        dh = self.out_proj(z_capped).to(lm_head.weight.dtype)
        dl = F.linear(dh, lm_head.weight).float()
        return self.logit_cap * torch.tanh(dl / self.logit_cap)

    def size_mb_fp16(self) -> float:
        return round(sum(p.numel() for p in self.parameters()) * 2 / (1024 * 1024), 3)


class NativeBusWrapper:
    """Context manager attaching a `SplitPassBus` (or `HydraStreamVault`) to a native looped HF model."""

    def __init__(self, model: nn.Module, bus: SplitPassBus, *, z_scale: float = 1.0) -> None:
        self.model = model
        self.bus = bus
        self.z_scale = float(z_scale)
        self._hooks: list[Any] = []
        self._pass_idx = 0
        self._attn_mask_2d: torch.Tensor | None = None
        self._read_buf: dict[int, torch.Tensor] = {}
        self._z_raw: torch.Tensor | None = None
        self._z_pass_cache: dict[int, torch.Tensor] = {}

    def __enter__(self) -> "NativeBusWrapper":
        write_pass_to_slot = {p: i for i, p in enumerate(self.bus.write_passes)}
        write_layer_to_idx = {l: i for i, l in enumerate(self.bus.write_attn_layers)}

        def _pre(_m, args, kwargs):
            self._pass_idx = 0
            self._read_buf.clear()
            self._z_raw = None
            self._z_pass_cache.clear()
            am = kwargs.get("attention_mask", None)
            self._attn_mask_2d = am if (isinstance(am, torch.Tensor) and am.ndim == 2) else None

        self._hooks.append(self.model.register_forward_pre_hook(_pre, with_kwargs=True))

        def _norm_hook(_m, _i, out):
            p = self._pass_idx
            h = out[0] if isinstance(out, tuple) else out
            if p in self.bus.read_passes:
                self._read_buf[p] = h.detach()
                if p == max(self.bus.read_passes):
                    hs = [self._read_buf[rp] for rp in self.bus.read_passes]
                    kpm = None
                    if self._attn_mask_2d is not None and self._attn_mask_2d.shape[1] == h.shape[1]:
                        kpm = self._attn_mask_2d.to(h.device) > 0
                    self._z_raw = self.bus.compute_z(hs, key_padding_mask=kpm) * self.z_scale
            self._pass_idx += 1

        self._hooks.append(self.model.model.norm.register_forward_hook(_norm_hook))

        layers = self.model.model.layers
        for li, wi in write_layer_to_idx.items():
            def _mk_attn(w_idx: int):
                def _ha(_m, _i, out):
                    if self._z_raw is None or self.z_scale == 0.0:
                        return out
                    slot = write_pass_to_slot.get(self._pass_idx, None)
                    if slot is None:
                        return out
                    if slot not in self._z_pass_cache:
                        self._z_pass_cache[slot] = self.bus.pass_z_capped(self._z_raw, slot)
                    zc = self._z_pass_cache[slot]
                    h0 = out[0] if isinstance(out, tuple) else out
                    d = self.bus.attn_delta(w_idx, zc[:, -h0.shape[1]:, :], h0.dtype)
                    return ((h0 + d,) + out[1:]) if isinstance(out, tuple) else (h0 + d)
                return _ha
            self._hooks.append(layers[li].self_attn.register_forward_hook(_mk_attn(wi)))

            if hasattr(self.bus, "mlp_delta"):
                def _mk_mlp(w_idx: int):
                    def _hm(_m, _i, out):
                        if self._z_raw is None or self.z_scale == 0.0:
                            return out
                        slot = write_pass_to_slot.get(self._pass_idx, None)
                        if slot is None:
                            return out
                        if slot not in self._z_pass_cache:
                            self._z_pass_cache[slot] = self.bus.pass_z_capped(self._z_raw, slot)
                        zc = self._z_pass_cache[slot]
                        h0 = out[0] if isinstance(out, tuple) else out
                        d = self.bus.mlp_delta(w_idx, zc[:, -h0.shape[1]:, :], h0.dtype)
                        return ((h0 + d,) + out[1:]) if isinstance(out, tuple) else (h0 + d)
                    return _hm
                self._hooks.append(layers[li].mlp.register_forward_hook(_mk_mlp(wi)))

        lm_head = self.model.lm_head

        def _head_hook(_m, _i, out):
            if self._z_raw is None or self.z_scale == 0.0:
                return out
            zc = self.bus.cap_z(self._z_raw)[:, -out.shape[1]:, :]
            return out + self.bus.delta_logits(zc, lm_head).to(out.dtype)

        self._hooks.append(lm_head.register_forward_hook(_head_hook))
        return self

    def __exit__(self, *exc) -> None:
        for h in self._hooks:
            h.remove()
        self._hooks.clear()
        self._read_buf.clear()
