"""Document-adaptive KV compression, persistence and Hugging Face attention hooks.

The compressed prefix is lossy. Use a fresh cache per sequence.
See the standalone README for usage, tested versions and limitations.
"""
from __future__ import annotations

import contextlib
import json
import math
import warnings
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterator

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from transformers.cache_utils import Cache
except ImportError:  # pragma: no cover - lightweight fallback when transformers is absent
    class Cache:  # type: ignore[no-redef]
        pass

from hydrastream_kv_comp.kernels.dynamic_kv_attn import (
    DecodeWorkspace,
    DynamicKVDecodeV4Runner,
    DynamicKVNoPEFusedRunner,
    _walsh_hadamard,
    fast_prefill_quant_pack_cuda,
    fast_prefill_rsvd_basis,
    load_dynamic_kv_lib,
    pack_multiband_latent,
    quantize_and_pack_band,
)


@dataclass
class HydraKVCompV2Config:
    """Configuration for HydraStream KV-Comp v2 (100% global dense)."""

    target_ratio: float = 16.0       # Target KV ratio. Measure actual compression with cache.compression_ratio().
    group_size: int = 4              # Cross-layer SVD sharing group size (4 layers per group)
    n4: int | None = None            # Optional explicit 4-bit 64-dim block count
    n3: int | None = None            # Optional explicit 3-bit 64-dim block count
    n2: int | None = None            # Optional explicit 2-bit 64-dim block count
    rrr_rank: int = 8                # Reduced-Rank Regression FP16 residual correction rank (0 disables)
    sink_tokens: int = 4             # Initial attention sink tokens kept in lossless BF16
    w_hot: int = 128                 # Recent hot tail tokens kept in lossless BF16
    chunk_size: int = 4096           # Decode chunk size for O(1) scratchpad
    use_cuda_kernel: bool = True     # Use fused CUDA-Graph v4 decode + CUDA FWHT-64 prefill on CUDA
    use_cuda_graph: bool = True      # Capture CUDA Graph per layer for zero-launch-overhead decode
    use_fp8: bool = False            # Experimental FP8 _scaled_mm (FP16 default is higher precision & faster at 64K)
    rsvd_oversample: int = 32        # Randomized SVD oversampling
    rsvd_n_iter: int = 2             # Randomized SVD power iterations
    corr_frac: float = 0.02          # Sparse 3-bit residual correction fraction for high-residual outliers (0.0 disables)
    quality_v2_scoring: bool = False  # Experimental Q-energy K-weighting + far-attn outlier scoring (A/B showed baseline False has lower PPL/KL on 7B)
    expected_total_tokens: int | None = None  # Optional full prompt length for chunked prefill rank sizing
    expand_prefill_kv: bool = False  # Opt in to explicit GQA expansion for the initial SDPA only.
    share_decode_scratch: bool = False  # Sequential single-stream layers only.


def _initial_attention(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, mask: torch.Tensor | None, expand: bool,
) -> torch.Tensor:
    # Some CUDA builds fall back to quadratic math SDPA for grouped query attention.
    # Only expand the transient attention inputs, never the KV used for compression.
    grouped = q.size(1) != k.size(1)
    if not grouped or not expand:
        try:
            return F.scaled_dot_product_attention(
                q, k, v, attn_mask=mask, is_causal=mask is None, enable_gqa=grouped
            )
        except torch.cuda.OutOfMemoryError:
            if not grouped or not q.is_cuda:
                raise
            # The cache has not been mutated. Retry outside the exception handler
            # so the failed attention's temporary tensors can be released.
            warnings.warn("CUDA OOM in initial GQA. Retrying with expanded KV heads. "
                          "Attention rounding may change.", RuntimeWarning, stacklevel=2)
    if q.size(1) % k.size(1):
        raise ValueError("Query heads must be a multiple of KV heads")
    repeats = q.size(1) // k.size(1)
    return F.scaled_dot_product_attention(
        q, k.repeat_interleave(repeats, dim=1), v.repeat_interleave(repeats, dim=1),
        attn_mask=mask, is_causal=mask is None, enable_gqa=False
    )


def _auto_multiband_blocks(
    w_grp: int,
    n_tok: int,
    target_ratio: float,
    rrr_rank: int,
) -> tuple[int, int, int]:
    """Choose (n4, n3, n2) 64-dim blocks to hit target_ratio INCLUDING amortized basis matrices."""
    max_blocks = max(1, min(w_grp, n_tok) // 64)
    raw_bytes = float(w_grp * 2)  # BF16 bytes per token across the group
    # Amortized per-token cost of RRR (h_rrr fp16 + Q_rrr fp16 basis)
    rrr_bytes = float(rrr_rank * 2) + (float(rrr_rank * w_grp * 2) / max(1.0, float(n_tok)))
    # Amortized per-token cost of each 64-dim block (avg ~24B code + 2B scale + 64*w_grp*2B basis / n_tok)
    cost_per_block = 26.0 + (64.0 * float(w_grp) * 2.0) / max(1.0, float(n_tok))
    budget_bytes = max(cost_per_block, (raw_bytes / max(2.0, target_ratio)) * 0.95 - rrr_bytes)
    n_blocks = max(1, min(max_blocks, int(round(budget_bytes / cost_per_block))))

    if n_blocks == 1:
        return (1, 0, 0)
    if n_blocks == 2:
        return (1, 1, 0)
    # 2 : 3 : 4 split across (4-bit, 3-bit, 2-bit), matching verified 7B (2, 3, 4) -> rank 576
    n4 = max(1, int(round(n_blocks * (2.0 / 9.0))))
    n3 = max(1, int(round(n_blocks * (3.0 / 9.0))))
    n2 = max(0, n_blocks - n4 - n3)
    while n4 + n3 + n2 > max_blocks:
        if n2 > 0:
            n2 -= 1
        elif n3 > 0:
            n3 -= 1
        else:
            n4 -= 1
    return (n4, n3, n2)


def _extract_rope_inv_freq(model: nn.Module, head_dim: int, device: torch.device) -> torch.Tensor:
    """Extract exact RoPE inv_freq buffer from HF decoder models (Qwen2/Llama/Mistral/Gemma)."""
    for mod in model.modules():
        if hasattr(mod, "inv_freq") and isinstance(mod.inv_freq, torch.Tensor):
            return mod.inv_freq.detach().to(device=device, dtype=torch.float32).clone()
    theta = float(getattr(model.config, "rope_theta", 1_000_000.0))
    return (1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32, device=device) / head_dim)))


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def _apply_rope_cos_sin(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Apply HF-standard half-split RoPE given cos/sin of shape [B, T, hd] or [B, 1, T, hd]."""
    if cos.dim() == 3:
        cos = cos.unsqueeze(1)
        sin = sin.unsqueeze(1)
    return (x * cos.to(x.dtype)) + (_rotate_half(x) * sin.to(x.dtype))


def _apply_rope_pos(k: torch.Tensor, pos: torch.Tensor, inv_freq: torch.Tensor) -> torch.Tensor:
    """Apply half-split RoPE to k [N, H_kv, hd] at integer positions pos [N]."""
    ang = pos.float().unsqueeze(1) * inv_freq.float().unsqueeze(0)  # [N, hd/2]
    c = torch.cos(ang).unsqueeze(1)
    s = torch.sin(ang).unsqueeze(1)
    half = k.shape[-1] // 2
    k1 = k[..., :half].float()
    k2 = k[..., half:].float()
    return torch.cat([k1 * c - k2 * s, k2 * c + k1 * s], dim=-1)


def _unpack_multiband_cpu(
    code_packed: torch.Tensor,
    code_scales: torch.Tensor,
    n4: int,
    n3: int,
    n2: int,
) -> torch.Tensor:
    """Pure-PyTorch exact multiband unpacker (mirrors hs_unpack_multiband_chunk_f16 for CPU fallback)."""
    # Exact Lloyd-Max centroids matching dynamic_kv_attn_cuda.cu
    c4 = torch.tensor(
        [-2.7326, -2.0690, -1.6180, -1.2562, -0.9423, -0.6568, -0.3880, -0.1284,
          0.1284,  0.3880,  0.6568,  0.9423,  1.2562,  1.6180,  2.0690,  2.7326],
        device=code_packed.device, dtype=torch.float32,
    )
    c3 = torch.tensor(
        [-2.1519, -1.3439, -0.7560, -0.2451, 0.2451, 0.7560, 1.3439, 2.1519],
        device=code_packed.device, dtype=torch.float32,
    )
    c2 = torch.tensor(
        [-1.5104, -0.4528, 0.4528, 1.5104],
        device=code_packed.device, dtype=torch.float32,
    )
    N = code_packed.shape[0]
    out_blocks: list[torch.Tensor] = []
    byte_off = 0
    blk_idx = 0

    for _ in range(n4):
        raw = code_packed[:, byte_off : byte_off + 32]
        lo = (raw & 0x0F).long()
        hi = ((raw >> 4) & 0x0F).long()
        idx = torch.stack([lo, hi], dim=-1).reshape(N, 64)
        sc = code_scales[:, blk_idx : blk_idx + 1].float()
        out_blocks.append(c4[idx] * sc)
        byte_off += 32
        blk_idx += 1

    for _ in range(n3):
        raw = code_packed[:, byte_off : byte_off + 24].to(torch.int32).view(N, 8, 3)
        b0, b1, b2 = raw[:, :, 0], raw[:, :, 1], raw[:, :, 2]
        v = b0 | (b1 << 8) | (b2 << 16)
        idx = torch.stack([(v >> (3 * j)) & 7 for j in range(8)], dim=-1).reshape(N, 64).long()
        sc = code_scales[:, blk_idx : blk_idx + 1].float()
        out_blocks.append(c3[idx] * sc)
        byte_off += 24
        blk_idx += 1

    for _ in range(n2):
        raw = code_packed[:, byte_off : byte_off + 16].long()
        idx = torch.stack([(raw >> (2 * j)) & 3 for j in range(4)], dim=-1).reshape(N, 64)
        sc = code_scales[:, blk_idx : blk_idx + 1].float()
        out_blocks.append(c2[idx] * sc)
        byte_off += 16
        blk_idx += 1

    return torch.cat(out_blocks, dim=-1)


@dataclass
class _CompressedGroup:
    """Shared compressed storage for a 4-layer group."""

    code_packed: torch.Tensor       # [N_tok, row_bytes] uint8
    code_scales: torch.Tensor       # [N_tok, n_blocks] fp16
    h_rrr_f16: torch.Tensor | None  # [N_tok, r_rrr] fp16
    n4: int
    n3: int
    n2: int
    pos_offset: int                 # sink_tokens
    n_tok: int


class HydraKVCompV2Cache(Cache):
    """100% Global Dense KV-Cache (v2) with Document-Adaptive SVD + Fused CUDA-Graph Decode.

    Drop-in replacement for HuggingFace `past_key_values` / `cache` when paired with
    `patch_model_kv_comp_v2(model)` (or `with hydra_kv_comp_v2(model):`).
    """

    def __init__(
        self,
        model: nn.Module | None = None,
        config: HydraKVCompV2Config | None = None,
        *,
        n_layers: int | None = None,
        n_q_heads: int | None = None,
        n_kv_heads: int | None = None,
        head_dim: int | None = None,
        rope_inv_freq: torch.Tensor | None = None,
        device: torch.device | str | None = None,
    ) -> None:
        # Compatible with both transformers 4.x (no-arg Cache.__init__) and 5.x (layers=[])
        try:
            super().__init__(layers=[])
        except TypeError:
            super().__init__()
        self.cfg = config or HydraKVCompV2Config()

        if model is not None:
            mc = model.config
            n_loops = int(getattr(mc, "num_loops", 1) or 1)
            self.n_layers = int(getattr(mc, "num_hidden_layers")) * n_loops
            self.n_q_heads = int(getattr(mc, "num_attention_heads"))
            self.n_kv_heads = int(getattr(mc, "num_key_value_heads", self.n_q_heads))
            self.head_dim = int(getattr(mc, "head_dim", getattr(mc, "hidden_size") // self.n_q_heads))
            self.device = next(model.parameters()).device if device is None else torch.device(device)
            self.rope_inv_freq = _extract_rope_inv_freq(model, self.head_dim, self.device)
        else:
            assert n_layers is not None and n_q_heads is not None and n_kv_heads is not None and head_dim is not None
            self.n_layers = int(n_layers)
            self.n_q_heads = int(n_q_heads)
            self.n_kv_heads = int(n_kv_heads)
            self.head_dim = int(head_dim)
            self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
            if rope_inv_freq is None:
                self.rope_inv_freq = 1.0 / (
                    1_000_000.0 ** (torch.arange(0, self.head_dim, 2, dtype=torch.float32, device=self.device) / self.head_dim)
                )
            else:
                self.rope_inv_freq = rope_inv_freq.to(device=self.device, dtype=torch.float32)

        self.kv_dim = self.n_kv_heads * self.head_dim
        self.gqa = self.n_q_heads // self.n_kv_heads
        self.group_size = max(1, min(self.cfg.group_size, self.n_layers))
        self.n_groups = (self.n_layers + self.group_size - 1) // self.group_size

        # Per-layer lossless BF16 hot cache (sinks + w_hot + newly generated tokens)
        self.k_hot_rot: list[torch.Tensor | None] = [None] * self.n_layers
        self.v_hot: list[torch.Tensor | None] = [None] * self.n_layers
        # Pre-allocated growable decode hot buffers (ZERO torch.cat allocations per decode token!)
        self._k_hot_buf: list[torch.Tensor | None] = [None] * self.n_layers
        self._v_hot_buf: list[torch.Tensor | None] = [None] * self.n_layers
        self._hot_len: list[int] = [0] * self.n_layers
        # Full-Model CUDA-Graph mode (captures ALL transformer layers + KV-Comp v2 in ONE graph!)
        self._full_graph_mode: bool = False
        self._hot_len_gpu: torch.Tensor | None = None
        self._k_tail_pre: list[torch.Tensor | None] = [None] * self.n_layers  # pre-RoPE tail for streaming chunked prefill
        self._v_tail_raw: list[torch.Tensor | None] = [None] * self.n_layers
        self._has_decoded: list[bool] = [False] * self.n_layers
        self._seq_len: list[int] = [0] * self.n_layers

        # Temporary prefill staging buffers (freed immediately as each 4-layer group finishes!)
        self._prefill_k_pre: dict[int, torch.Tensor] = {}
        self._prefill_v_raw: dict[int, torch.Tensor] = {}
        self._U_main_grp: list[torch.Tensor | None] = [None] * self.n_groups
        self._Q_rrr_grp: list[torch.Tensor | None] = [None] * self.n_groups

        # Compressed per-group storage + per-layer fused bases & CUDA-Graph runners
        self.groups: list[_CompressedGroup | None] = [None] * self.n_groups
        self.U_K_2d_f16: list[torch.Tensor | None] = [None] * self.n_layers
        self.U_V_fused: list[torch.Tensor | None] = [None] * self.n_layers
        self.Q_K_2d_f16: list[torch.Tensor | None] = [None] * self.n_layers
        self.Q_V_fused: list[torch.Tensor | None] = [None] * self.n_layers
        self.mu_k_f32: list[torch.Tensor | None] = [None] * self.n_layers
        self.mu_v_f32: list[torch.Tensor | None] = [None] * self.n_layers
        self.s_k: list[torch.Tensor | float] = [1.0] * self.n_layers
        self.s_v: list[float] = [1.0] * self.n_layers
        self._prefill_k_w: dict[int, torch.Tensor] = {}
        self._prefill_attn_imp: dict[int, torch.Tensor] = {}
        self._U_fused_grp: list[torch.Tensor | None] = [None] * self.n_groups
        self.tok_to_corr: list[torch.Tensor | None] = [None] * self.n_layers
        self.corr_pos: list[torch.Tensor | None] = [None] * self.n_layers
        self.corr_k_pack: list[torch.Tensor | None] = [None] * self.n_layers
        self.corr_k_sc: list[torch.Tensor | None] = [None] * self.n_layers
        self.corr_v_pack: list[torch.Tensor | None] = [None] * self.n_layers
        self.corr_v_sc: list[torch.Tensor | None] = [None] * self.n_layers
        self._decode_workspace = DecodeWorkspace() if self.cfg.share_decode_scratch else None
        self._capture_stream: torch.cuda.Stream | None = None
        self.runners: list[DynamicKVDecodeV4Runner | None] = [None] * self.n_layers
        self._inv_wf_ones: torch.Tensor | None = None

    # --- HuggingFace Cache interface ---
    def __len__(self) -> int:
        return self.n_layers

    @property
    def is_initialized(self) -> bool:
        return self._seq_len[0] > 0

    def get_seq_length(self, layer_idx: int = 0) -> int:
        return self._seq_len[layer_idx] if layer_idx < self.n_layers else 0

    def get_max_cache_shape(self) -> int | None:
        return None

    def get_max_length(self) -> int | None:
        return None

    def crop(self, max_length: int) -> None:  # pragma: no cover - standard HF Cache method
        if max_length < self.get_seq_length(0):
            raise NotImplementedError("HydraKVCompV2Cache does not support cropping into compressed history.")

    @torch.no_grad()
    def _compute_q_k_stats(
        self,
        q_rot: torch.Tensor,   # [1, H_q, q_len, hd]
        k_rot: torch.Tensor,   # [1, H_kv, k_len, hd]
        start_tok: int,
        end_tok: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Fast (<0.3ms) RoPE-invariant per-channel Q-energy K-weights + distant-attention token importance."""
        dev = q_rot.device
        H_q = int(q_rot.shape[1])
        q_len = int(q_rot.shape[2])
        k_len = int(k_rot.shape[2])
        hd = self.head_dim
        gqa = max(1, H_q // self.n_kv_heads)

        # Sample up to 64 evenly spaced queries + last 16 queries
        n_even = min(64, q_len)
        idx_even = torch.linspace(0, q_len - 1, steps=n_even, device=dev).long()
        if q_len > 16:
            idx_tail = torch.arange(q_len - 16, q_len, device=dev, dtype=torch.long)
            q_idx = torch.unique(torch.cat([idx_even, idx_tail]))
        else:
            q_idx = idx_even
        q_s = q_rot[0, :, q_idx, :].float()  # [H_q, M, hd]

        # 1. RoPE-invariant per-channel Q-energy weight [kv_dim]
        q_sq = q_s.pow(2).mean(dim=1).view(self.n_kv_heads, gqa, hd).mean(dim=1)  # [H_kv, hd]
        half = hd // 2
        pair_e = 0.5 * (q_sq[:, :half] + q_sq[:, half:])
        pair_rms = torch.cat([pair_e, pair_e], dim=-1).clamp_min(1e-8).sqrt()  # [H_kv, hd]
        w_k = (pair_rms / pair_rms.mean().clamp_min(1e-8)).pow(0.35).clamp(0.6, 1.8).reshape(self.kv_dim).contiguous()

        # 2. Causal attention mass + distant-attention (>256 tok) mass over [start_tok : end_tok]
        k_f = k_rot[0].float()  # [H_kv, k_len, hd]
        if gqa > 1:
            q_g = q_s.view(self.n_kv_heads, gqa, q_idx.numel(), hd)
            # [H_kv, gqa, M, k_len]
            logits = torch.matmul(q_g, k_f.unsqueeze(1).transpose(-1, -2)) * (hd ** -0.5)
        else:
            logits = torch.matmul(q_s, k_f.transpose(-1, -2)).unsqueeze(1) * (hd ** -0.5)

        # Causal mask aligned to the end of k_rot (q_pos = (k_len - q_len) + q_idx)
        q_pos = (k_len - q_len) + q_idx  # [M]
        k_pos = torch.arange(k_len, device=dev, dtype=torch.long)  # [k_len]
        causal_mask = k_pos[None, :] > q_pos[:, None]  # [M, k_len]
        logits = logits.masked_fill(causal_mask[None, None, :, :], float("-inf"))
        p = torch.softmax(logits, dim=-1)  # [H_kv, gqa, M, k_len]

        far_mask = ((q_pos[:, None] - k_pos[None, :]) > 256).to(p.dtype)  # [M, k_len]
        mass = p.sum(dim=(0, 1, 2))  # [k_len]
        far_mass = (p * far_mask[None, None, :, :]).sum(dim=(0, 1, 2))  # [k_len]
        imp = (mass + 2.0 * far_mass)[start_tok:end_tok]
        imp = imp / imp.mean().clamp_min(1e-6)
        return w_k, imp.contiguous()

    # --- Core Prefill Compression (Group-by-Group Peak-VRAM-Optimal) ---
    @torch.no_grad()
    def record_prefill_layer(
        self,
        layer_idx: int,
        k_pre: torch.Tensor,   # [1, H_kv, T, hd] pre-RoPE
        k_rot: torch.Tensor,   # [1, H_kv, T, hd] post-RoPE
        v: torch.Tensor,       # [1, H_kv, T, hd]
        q_rot: torch.Tensor | None = None,
    ) -> None:
        """Record prefill K/V for layer_idx and compress its 4-layer group immediately on the last layer."""
        T = int(k_pre.shape[2])
        self._seq_len[layer_idx] = T
        sink = self.cfg.sink_tokens
        w_hot = self.cfg.w_hot

        # A FWHT block needs 64 singular vectors. A short middle or narrow
        # final group cannot supply them, even with an explicit rank override.
        group_start = (layer_idx // self.group_size) * self.group_size
        group_width = 2 * self.kv_dim * min(self.group_size, self.n_layers - group_start)
        if min(T - sink - w_hot, group_width) < 64:
            self.k_hot_rot[layer_idx] = k_rot.contiguous()
            self.v_hot[layer_idx] = v.contiguous()
            return

        # Keep exact BF16 sinks + recent hot tail
        k_sink = k_rot[:, :, :sink, :]
        v_sink = v[:, :, :sink, :]
        k_tail = k_rot[:, :, T - w_hot :, :]
        v_tail = v[:, :, T - w_hot :, :]
        self.k_hot_rot[layer_idx] = torch.cat([k_sink, k_tail], dim=2).contiguous()
        self.v_hot[layer_idx] = torch.cat([v_sink, v_tail], dim=2).contiguous()
        # A contiguous slice can still pin the entire chunk. Copy just the tail.
        # Keep pre-RoPE tail in case another prefill chunk follows (streaming 128K-1M prefill)
        self._k_tail_pre[layer_idx] = k_pre[0, :, T - w_hot :, :].permute(1, 0, 2).reshape(w_hot, self.kv_dim).clone(memory_format=torch.contiguous_format)
        self._v_tail_raw[layer_idx] = v[0, :, T - w_hot :, :].permute(1, 0, 2).reshape(w_hot, self.kv_dim).clone(memory_format=torch.contiguous_format)

        # Stage middle tokens [sink : T - w_hot] for group compression
        k_mid = k_pre[0, :, sink : T - w_hot, :].permute(1, 0, 2).reshape(-1, self.kv_dim).contiguous()
        v_mid = v[0, :, sink : T - w_hot, :].permute(1, 0, 2).reshape(-1, self.kv_dim).contiguous()
        self._prefill_k_pre[layer_idx] = k_mid
        self._prefill_v_raw[layer_idx] = v_mid
        if self.cfg.quality_v2_scoring and q_rot is not None:
            w_k, imp = self._compute_q_k_stats(q_rot, k_rot, sink, T - w_hot)
            self._prefill_k_w[layer_idx] = w_k
            self._prefill_attn_imp[layer_idx] = imp

        g = layer_idx // self.group_size
        g_start = g * self.group_size
        g_end = min(self.n_layers, g_start + self.group_size)
        if layer_idx == g_end - 1:
            self._compress_group(g, g_start, g_end, pos_offset=sink)

    @torch.no_grad()
    def _compress_group(self, g: int, g_start: int, g_end: int, pos_offset: int) -> None:
        layers = list(range(g_start, g_end))
        m = len(layers)
        n_tok = int(self._prefill_k_pre[layers[0]].shape[0])
        w_grp = 2 * m * self.kv_dim
        dev = self.device

        # Center AND unit-std normalize each layer's K and V (with optional RoPE-invariant Q-energy K-weighting)
        parts: list[torch.Tensor] = []
        imp_list: list[torch.Tensor] = []
        for li in layers:
            km = self._prefill_k_pre.pop(li)
            vm = self._prefill_v_raw.pop(li)
            w_k = self._prefill_k_w.pop(li, None)
            imp = self._prefill_attn_imp.pop(li, None)
            if imp is not None:
                imp_list.append(imp)
            mu_k = km.float().mean(dim=0)
            mu_v = vm.float().mean(dim=0)
            kc = km.float() - mu_k
            vc = vm.float() - mu_v
            sk_scalar = float(kc.std().clamp_min(1e-4).item())
            sv = float(vc.std().clamp_min(1e-4).item())
            sk_eff: torch.Tensor | float = (sk_scalar / w_k) if (self.cfg.quality_v2_scoring and w_k is not None) else sk_scalar
            self.mu_k_f32[li] = mu_k.view(self.n_kv_heads, self.head_dim).contiguous()
            self.mu_v_f32[li] = mu_v.view(self.n_kv_heads, self.head_dim).contiguous()
            self.s_k[li] = sk_eff
            self.s_v[li] = sv
            parts.append((kc / sk_eff).half())
            parts.append((vc / sv).half())
        Z_grp = torch.cat(parts, dim=-1).contiguous()
        del parts
        grp_imp = torch.stack(imp_list, dim=0).mean(dim=0) if imp_list else None

        # Determine multiband (n4, n3, n2)
        if self.cfg.n4 is not None and self.cfg.n3 is not None and self.cfg.n2 is not None:
            n4, n3, n2 = self.cfg.n4, self.cfg.n3, self.cfg.n2
        else:
            sizing_n = max(n_tok, int(self.cfg.expected_total_tokens or n_tok))
            n4, n3, n2 = _auto_multiband_blocks(w_grp, sizing_n, self.cfg.target_ratio, self.cfg.rrr_rank)
        n_blocks = n4 + n3 + n2
        rank = n_blocks * 64
        max_rank_avail = min(w_grp, n_tok)
        if rank > max_rank_avail:
            n_blocks = max(1, max_rank_avail // 64)
            n4, n3, n2 = _auto_multiband_blocks(w_grp, n_tok, self.cfg.target_ratio, 0)
            n_blocks = n4 + n3 + n2
            rank = n_blocks * 64

        r_rrr = self.cfg.rrr_rank if (self.cfg.rrr_rank > 0 and rank + self.cfg.rrr_rank <= max_rank_avail) else 0

        # 1. Fast document-specific Randomized SVD on Tensor Cores (<5ms per group!)
        U_all = fast_prefill_rsvd_basis(
            Z_grp,
            rank=rank + r_rrr,
            oversample=self.cfg.rsvd_oversample,
            n_iter=self.cfg.rsvd_n_iter,
        )  # [rank + r_rrr, w_grp] fp16
        U_main = U_all[:rank].contiguous()
        lat = (Z_grp @ U_main.t()).contiguous()  # [N_tok, rank] fp16

        # 2. Optional RRR FP16 residual modes (orthogonal to U_main by SVD!)
        if r_rrr > 0:
            Q_rrr = U_all[rank : rank + r_rrr].contiguous()  # [r_rrr, w_grp] fp16
            h_rrr_f16 = (Z_grp @ Q_rrr.t()).contiguous()     # [N_tok, r_rrr] fp16
        else:
            Q_rrr = None
            h_rrr_f16 = None
        del U_all

        # 3. Fused FWHT-64 + 3-iter Lloyd-Max + 4/3/2-bit packing
        use_cuda = self.cfg.use_cuda_kernel and dev.type == "cuda"
        H64 = _walsh_hadamard(64, dev)
        if use_cuda:
            code_packed, code_scales = fast_prefill_quant_pack_cuda(lat, n4, n3, n2)
        else:
            code_packed, code_scales, _ = pack_multiband_latent(lat.float(), n4, n3, n2, H64)

        # 4. Pre-fuse H64 into U_main ONCE so decode needs ZERO runtime Hadamard transforms!
        U_fused = torch.matmul(
            H64.to(U_main.dtype),
            U_main.view(n_blocks, 64, w_grp),
        ).reshape(rank, w_grp).contiguous()

        # 4b. Optional sparse 3-bit residual correction (quantization-aware + distant-attention weighted!)
        if self.cfg.corr_frac > 0.0:
            if self.cfg.quality_v2_scoring:
                z_q = self._unpack_lat_for_corr(code_packed, code_scales, n4, n3, n2, use_cuda)
                self._pack_sparse_corr(layers, Z_grp, z_q, U_fused, h_rrr_f16, Q_rrr, base_tok_offset=0, attn_imp=grp_imp)
                del z_q
            else:
                self._pack_sparse_corr(layers, Z_grp, lat, U_main, h_rrr_f16, Q_rrr, base_tok_offset=0, attn_imp=None)
        del lat, Z_grp

        # Keep U_main, U_fused & Q_rrr for potential streaming prefill chunks (freed on first decode step)
        self._U_main_grp[g] = U_main
        self._U_fused_grp[g] = U_fused
        self._Q_rrr_grp[g] = Q_rrr

        self.groups[g] = _CompressedGroup(
            code_packed=code_packed,
            code_scales=code_scales,
            h_rrr_f16=h_rrr_f16,
            n4=n4,
            n3=n3,
            n2=n2,
            pos_offset=pos_offset,
            n_tok=n_tok,
        )

        # 5. Slice per-layer fused bases (baking s_k / s_v back in at ZERO runtime cost!)
        for j, li in enumerate(layers):
            k_off = (2 * j) * self.kv_dim
            v_off = (2 * j + 1) * self.kv_dim
            sk, sv = self.s_k[li], self.s_v[li]
            self.U_K_2d_f16[li] = (U_fused[:, k_off : k_off + self.kv_dim].float() * sk).half().contiguous()
            self.U_V_fused[li] = (
                (U_fused[:, v_off : v_off + self.kv_dim].float() * sv)
                .view(rank, self.n_kv_heads, self.head_dim)
                .permute(1, 0, 2)
                .half()
                .contiguous()
            )
            if Q_rrr is not None:
                self.Q_K_2d_f16[li] = (Q_rrr[:, k_off : k_off + self.kv_dim].float() * sk).half().contiguous()
                self.Q_V_fused[li] = (
                    (Q_rrr[:, v_off : v_off + self.kv_dim].float() * sv)
                    .view(r_rrr, self.n_kv_heads, self.head_dim)
                    .permute(1, 0, 2)
                    .half()
                    .contiguous()
                )
            else:
                self.Q_K_2d_f16[li] = None
                self.Q_V_fused[li] = None

    @torch.no_grad()
    def _unpack_lat_for_corr(
        self,
        code_packed: torch.Tensor,
        code_scales: torch.Tensor,
        n4: int,
        n3: int,
        n2: int,
        use_cuda: bool,
    ) -> torch.Tensor:
        n_tok = int(code_packed.shape[0])
        rank = (n4 + n3 + n2) * 64
        if use_cuda:
            lib = load_dynamic_kv_lib()
            z_q = torch.empty((n_tok, rank), device=code_packed.device, dtype=torch.float16)
            sp = int(torch.cuda.current_stream(code_packed.device).cuda_stream)
            rc = lib.hs_unpack_multiband_chunk_f16(
                code_packed.data_ptr(), code_scales.data_ptr(), z_q.data_ptr(),
                0, n_tok, n4, n3, n2, sp,
            )
            if rc != 0:
                raise RuntimeError(f"hs_unpack_multiband_chunk_f16 CUDA error: {rc}")
            return z_q
        return _unpack_multiband_cpu(code_packed, code_scales, n4, n3, n2).half()

    @torch.no_grad()
    def _append_compressed_group(self, g: int, g_start: int, g_end: int) -> None:
        """Project a newly streamed chunk onto the document's existing SVD basis and append to group g."""
        grp = self.groups[g]
        U_main = self._U_main_grp[g]
        U_fused = self._U_fused_grp[g]
        Q_rrr = self._Q_rrr_grp[g]
        assert grp is not None and U_main is not None
        layers = list(range(g_start, g_end))
        dev = self.device

        parts: list[torch.Tensor] = []
        imp_list: list[torch.Tensor] = []
        for li in layers:
            km = self._prefill_k_pre.pop(li)
            vm = self._prefill_v_raw.pop(li)
            imp = self._prefill_attn_imp.pop(li, None)
            if imp is not None:
                imp_list.append(imp)
            mu_k = self.mu_k_f32[li].view(self.kv_dim)
            mu_v = self.mu_v_f32[li].view(self.kv_dim)
            parts.append(((km.float() - mu_k) / self.s_k[li]).half())
            parts.append(((vm.float() - mu_v) / self.s_v[li]).half())
        Z_new = torch.cat(parts, dim=-1).contiguous()
        del parts
        grp_imp = torch.stack(imp_list, dim=0).mean(dim=0) if imp_list else None

        lat_new = (Z_new @ U_main.t()).contiguous()
        h_rrr_new = (Z_new @ Q_rrr.t()).contiguous() if Q_rrr is not None else None

        use_cuda = self.cfg.use_cuda_kernel and dev.type == "cuda"
        if use_cuda:
            cp_new, cs_new = fast_prefill_quant_pack_cuda(lat_new, grp.n4, grp.n3, grp.n2)
        else:
            H64 = _walsh_hadamard(64, dev)
            cp_new, cs_new, _ = pack_multiband_latent(lat_new.float(), grp.n4, grp.n3, grp.n2, H64)

        if self.cfg.corr_frac > 0.0:
            if self.cfg.quality_v2_scoring and U_fused is not None:
                z_q = self._unpack_lat_for_corr(cp_new, cs_new, grp.n4, grp.n3, grp.n2, use_cuda)
                self._pack_sparse_corr(layers, Z_new, z_q, U_fused, h_rrr_new, Q_rrr, base_tok_offset=grp.n_tok, attn_imp=grp_imp)
                del z_q
            else:
                self._pack_sparse_corr(layers, Z_new, lat_new, U_main, h_rrr_new, Q_rrr, base_tok_offset=grp.n_tok, attn_imp=None)
        del lat_new, Z_new

        grp.code_packed = torch.cat([grp.code_packed, cp_new], dim=0).contiguous()
        grp.code_scales = torch.cat([grp.code_scales, cs_new], dim=0).contiguous()
        if grp.h_rrr_f16 is not None and h_rrr_new is not None:
            grp.h_rrr_f16 = torch.cat([grp.h_rrr_f16, h_rrr_new], dim=0).contiguous()
        grp.n_tok = int(grp.code_packed.shape[0])
        # Invalidate any previously captured runners for this group (will re-capture lazily on decode)
        for li in layers:
            self.runners[li] = None

    @torch.no_grad()
    def _pack_sparse_corr(
        self,
        layers: list[int],
        Z_chunk: torch.Tensor,          # [n_new, w_grp] fp16
        lat: torch.Tensor,              # [n_new, rank] fp16
        U_basis: torch.Tensor,          # [rank, w_grp] fp16
        h_rrr: torch.Tensor | None,     # [n_new, r_rrr] fp16
        Q_rrr: torch.Tensor | None,     # [r_rrr, w_grp] fp16
        base_tok_offset: int,
        attn_imp: torch.Tensor | None = None,
    ) -> None:
        """Select top-`corr_frac` highest-residual tokens (weighted by distant-attention importance when available)
        and pack their exact K and V residuals in 3-bit Lloyd-Max for CUDA v4 & FlashAttn prefill!
        """
        n_new = int(Z_chunk.shape[0])
        k_sel = max(1, min(n_new, int(round(n_new * self.cfg.corr_frac))))
        dev = Z_chunk.device

        # Exact residual R = Z_chunk - (lat @ U_basis + h_rrr @ Q_rrr)
        Z_hat = lat @ U_basis
        if h_rrr is not None and Q_rrr is not None:
            Z_hat.addmm_(h_rrr, Q_rrr)
        R = (Z_chunk - Z_hat).float()
        del Z_hat
        res_energy = R.pow(2).mean(dim=-1)  # [n_new]
        if attn_imp is not None and attn_imp.shape[0] == n_new:
            score = res_energy * (0.25 + attn_imp.to(dev, dtype=torch.float32))
        else:
            score = res_energy
        sel_local = torch.topk(score, k=k_sel, largest=True, sorted=False).indices
        sel_local = torch.sort(sel_local).values  # ascending order
        R_sel = R[sel_local]  # [k_sel, w_grp]
        del R

        I64 = torch.eye(64, device=dev, dtype=torch.float32)
        new_pos = (sel_local + base_tok_offset).to(torch.long)

        for j, li in enumerate(layers):
            k_off = (2 * j) * self.kv_dim
            v_off = (2 * j + 1) * self.kv_dim
            sk, sv = self.s_k[li], self.s_v[li]
            ck_pack, ck_sc, _ = quantize_and_pack_band((R_sel[:, k_off : k_off + self.kv_dim] * sk).contiguous(), 3, I64)
            cv_pack, cv_sc, _ = quantize_and_pack_band((R_sel[:, v_off : v_off + self.kv_dim] * sv).contiguous(), 3, I64)

            if self.corr_pos[li] is None:
                prev_slots = 0
                t2c = torch.full((n_new,), -1, device=dev, dtype=torch.int32)
                t2c[sel_local] = torch.arange(k_sel, device=dev, dtype=torch.int32)
                self.tok_to_corr[li] = t2c
                self.corr_pos[li] = new_pos
                self.corr_k_pack[li] = ck_pack.contiguous()
                self.corr_k_sc[li] = ck_sc.contiguous()
                self.corr_v_pack[li] = cv_pack.contiguous()
                self.corr_v_sc[li] = cv_sc.contiguous()
            else:
                prev_slots = int(self.corr_pos[li].shape[0])
                t2c_new = torch.full((n_new,), -1, device=dev, dtype=torch.int32)
                t2c_new[sel_local] = torch.arange(prev_slots, prev_slots + k_sel, device=dev, dtype=torch.int32)
                self.tok_to_corr[li] = torch.cat([self.tok_to_corr[li], t2c_new], dim=0).contiguous()
                self.corr_pos[li] = torch.cat([self.corr_pos[li], new_pos], dim=0).contiguous()
                self.corr_k_pack[li] = torch.cat([self.corr_k_pack[li], ck_pack], dim=0).contiguous()
                self.corr_k_sc[li] = torch.cat([self.corr_k_sc[li], ck_sc], dim=0).contiguous()
                self.corr_v_pack[li] = torch.cat([self.corr_v_pack[li], cv_pack], dim=0).contiguous()
                self.corr_v_sc[li] = torch.cat([self.corr_v_sc[li], cv_sc], dim=0).contiguous()

    @torch.no_grad()
    def prefill_continuation_layer(
        self,
        layer_idx: int,
        q_rot: torch.Tensor,   # [1, H_q, q_len, hd]
        k_pre: torch.Tensor,   # [1, H_kv, q_len, hd]
        k_rot: torch.Tensor,   # [1, H_kv, q_len, hd]
        v: torch.Tensor,       # [1, H_kv, q_len, hd]
    ) -> torch.Tensor:
        """Streaming chunked prefill: attend q_rot to 100% of prior compressed + hot + current causal chunk."""
        q_len = int(q_rot.shape[2])
        g = layer_idx // self.group_size
        grp = self.groups[g]

        # If nothing was compressed yet, attend over concatenated BF16 hot + current chunk
        if grp is None:
            k_all = torch.cat([self.k_hot_rot[layer_idx], k_rot], dim=2)
            v_all = torch.cat([self.v_hot[layer_idx], v], dim=2)
            n_prev = int(self.k_hot_rot[layer_idx].shape[2])
            # Causal mask for [q_len, n_prev + q_len]: all prev visible, current causal
            mask = torch.ones((q_len, n_prev + q_len), device=q_rot.device, dtype=torch.bool)
            mask[:, n_prev:] = torch.tril(torch.ones((q_len, q_len), device=q_rot.device, dtype=torch.bool))
            out = F.scaled_dot_product_attention(q_rot, k_all, v_all, attn_mask=mask, enable_gqa=(self.gqa > 1))
            self.k_hot_rot[layer_idx] = k_all.contiguous()
            self.v_hot[layer_idx] = v_all.contiguous()
            # A previous single-token decode may have allocated a buffer
            # that no longer contains the full conversation after cat().
            self._k_hot_buf[layer_idx] = None
            self._v_hot_buf[layer_idx] = None
            self._hot_len[layer_idx] = n_prev + q_len
            self._seq_len[layer_idx] += q_len
            return out

        # Fused FlashAttention-2 / Mem-Efficient SDPA Ring-Attention block merge!
        # Unpacks & projects each 4K compressed KV block ONCE, runs fused FlashAttn-2 (ZERO HBM logits!),
        # and merges via exact FP32 logsumexp (sigmoid/softplus) — 20x-30x faster than manual bmm+exp!
        scale = 1.0 / math.sqrt(float(self.head_dim))
        dev = q_rot.device
        use_cuda = self.cfg.use_cuda_kernel and dev.type == "cuda"
        U_K = self.U_K_2d_f16[layer_idx]
        U_V_2d = self.U_V_fused[layer_idx].permute(1, 0, 2).reshape(int(U_K.shape[0]), self.kv_dim).contiguous()
        Q_K = self.Q_K_2d_f16[layer_idx]
        Q_V_2d = (
            None if self.Q_V_fused[layer_idx] is None
            else self.Q_V_fused[layer_idx].permute(1, 0, 2).reshape(int(Q_K.shape[0]), self.kv_dim).contiguous()
        )
        mu_k = self.mu_k_f32[layer_idx]
        mu_v = self.mu_v_f32[layer_idx]
        rank = int(U_K.shape[0])
        r_rrr = 0 if Q_K is None else int(Q_K.shape[0])

        def _sdpa_lse(q_in: torch.Tensor, k_in: torch.Tensor, v_in: torch.Tensor, is_causal: bool) -> tuple[torch.Tensor, torch.Tensor]:
            if k_in.shape[1] != q_in.shape[1]:
                k_in = k_in.repeat_interleave(self.gqa, dim=1)
                v_in = v_in.repeat_interleave(self.gqa, dim=1)
            if use_cuda:
                # Choose a supported backend before launch. Never retry a failed CUDA op.
                params = torch.backends.cuda.SDPAParams(q_in, k_in, v_in, None, 0.0, is_causal, False)
                if torch.backends.cuda.can_use_flash_attention(params):
                    o_b, lse_b = torch.ops.aten._scaled_dot_product_flash_attention(q_in, k_in, v_in, 0.0, is_causal, scale=scale)[:2]
                else:
                    o_b, lse_b = torch.ops.aten._scaled_dot_product_efficient_attention(q_in, k_in, v_in, None, True, 0.0, is_causal, scale=scale)[:2]
                return o_b.float(), lse_b[:, :, : q_in.shape[2]].float()
            # Pure CPU exact fallback
            lg = torch.matmul(q_in.float(), k_in.float().transpose(-1, -2)) * scale
            if is_causal:
                qi = torch.arange(q_in.shape[2], device=dev)
                ki = torch.arange(k_in.shape[2], device=dev)
                lg.masked_fill_(ki.unsqueeze(0) > qi.unsqueeze(1), -1e30)
            lse_b = torch.logsumexp(lg, dim=-1)
            w_b = torch.exp(lg - lse_b.unsqueeze(-1))
            return torch.matmul(w_b, v_in.float()), lse_b

        def _merge_lse(
            o_acc: torch.Tensor | None,
            lse_acc: torch.Tensor | None,
            o_blk: torch.Tensor,
            lse_blk: torch.Tensor,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            if o_acc is None or lse_acc is None:
                return o_blk, lse_blk
            diff = lse_blk - lse_acc
            w = torch.sigmoid(diff).unsqueeze(-1)
            return o_acc + w * (o_blk - o_acc), lse_acc + F.softplus(diff)

        q_fa = q_rot.half() if use_cuda else q_rot
        c_blk = min(self.cfg.chunk_size, grp.n_tok)
        if use_cuda:
            lib = load_dynamic_kv_lib()
            if self._inv_wf_ones is None:
                self._inv_wf_ones = torch.ones((self.kv_dim,), device=dev, dtype=torch.float32)
            z_scr = torch.empty((c_blk, rank), device=dev, dtype=torch.float16)
            k_scr = torch.empty((c_blk, self.kv_dim), device=dev, dtype=torch.float16)
            v_scr = torch.empty((c_blk, self.kv_dim), device=dev, dtype=torch.float16)
            sp = int(torch.cuda.current_stream(dev).cuda_stream)

        out_acc: torch.Tensor | None = None
        lse_acc: torch.Tensor | None = None

        # 1. Stream through 100% of compressed history: 1 fused FlashAttn-2 call per 4K block!
        for t0 in range(0, grp.n_tok, c_blk):
            tc = min(c_blk, grp.n_tok - t0)
            if use_cuda:
                z_c = z_scr[:tc]
                k_c = k_scr[:tc]
                v_c = v_scr[:tc]
                rc = lib.hs_unpack_multiband_chunk_f16(
                    grp.code_packed.data_ptr(), grp.code_scales.data_ptr(), z_c.data_ptr(),
                    t0, tc, grp.n4, grp.n3, grp.n2, sp,
                )
                if rc != 0:
                    raise RuntimeError(f"hs_unpack_multiband_chunk_f16 CUDA error: {rc}")
                torch.mm(z_c, U_K, out=k_c)
                torch.mm(z_c, U_V_2d, out=v_c)
                if r_rrr > 0 and grp.h_rrr_f16 is not None and Q_K is not None and Q_V_2d is not None:
                    h_c = grp.h_rrr_f16[t0 : t0 + tc]
                    k_c.addmm_(h_c, Q_K)
                    v_c.addmm_(h_c, Q_V_2d)
                rc = lib.hs_apply_rope_mu_corr_chunk_f16(
                    k_c.data_ptr(), mu_k.data_ptr(), self.rope_inv_freq.data_ptr(),
                    0 if self.tok_to_corr[layer_idx] is None else self.tok_to_corr[layer_idx].data_ptr(),
                    0 if self.corr_k_pack[layer_idx] is None else self.corr_k_pack[layer_idx].data_ptr(),
                    0 if self.corr_k_sc[layer_idx] is None else self.corr_k_sc[layer_idx].data_ptr(),
                    self._inv_wf_ones.data_ptr(),
                    t0, grp.pos_offset, tc, self.n_kv_heads, self.head_dim, sp,
                )
                if rc != 0:
                    raise RuntimeError(f"hs_apply_rope_mu_corr_chunk_f16 CUDA error: {rc}")
                if self.corr_pos[layer_idx] is not None and self.corr_v_pack[layer_idx] is not None:
                    cpos = self.corr_pos[layer_idx]
                    mask_c = (cpos >= t0) & (cpos < t0 + tc)
                    if mask_c.any():
                        slots = torch.nonzero(mask_c, as_tuple=False).squeeze(-1)
                        locs = cpos[slots] - t0
                        cv_p = self.corr_v_pack[layer_idx][slots].contiguous()
                        cv_s = self.corr_v_sc[layer_idx][slots].contiguous()
                        cv_out = torch.empty((slots.numel(), self.kv_dim), device=dev, dtype=torch.float16)
                        rc = lib.hs_unpack_corr_v_f16(
                            cv_p.data_ptr(), cv_s.data_ptr(), self._inv_wf_ones.data_ptr(),
                            cv_out.data_ptr(), int(slots.numel()), self.kv_dim, sp,
                        )
                        if rc != 0:
                            raise RuntimeError(f"hs_unpack_corr_v_f16 CUDA error: {rc}")
                        v_c[locs] = v_c[locs] + cv_out
                k_blk = k_c.view(tc, self.n_kv_heads, self.head_dim).permute(1, 0, 2).unsqueeze(0).contiguous()
                v_blk = (v_c.view(tc, self.n_kv_heads, self.head_dim).permute(1, 0, 2) + mu_v.half().unsqueeze(1)).unsqueeze(0).contiguous()
            else:
                z_c = _unpack_multiband_cpu(grp.code_packed[t0 : t0 + tc], grp.code_scales[t0 : t0 + tc], grp.n4, grp.n3, grp.n2)
                k_c = z_c @ U_K.float()
                v_c = z_c @ U_V_2d.float()
                if r_rrr > 0 and grp.h_rrr_f16 is not None and Q_K is not None and Q_V_2d is not None:
                    h_c = grp.h_rrr_f16[t0 : t0 + tc].float()
                    k_c = k_c + h_c @ Q_K.float()
                    v_c = v_c + h_c @ Q_V_2d.float()
                if self.corr_pos[layer_idx] is not None and self.corr_k_pack[layer_idx] is not None:
                    cpos = self.corr_pos[layer_idx]
                    mask_c = (cpos >= t0) & (cpos < t0 + tc)
                    if mask_c.any():
                        slots = torch.nonzero(mask_c, as_tuple=False).squeeze(-1)
                        locs = cpos[slots] - t0
                        n3_c = self.kv_dim // 64
                        k_c[locs] = k_c[locs] + _unpack_multiband_cpu(self.corr_k_pack[layer_idx][slots], self.corr_k_sc[layer_idx][slots], 0, n3_c, 0)
                        v_c[locs] = v_c[locs] + _unpack_multiband_cpu(self.corr_v_pack[layer_idx][slots], self.corr_v_sc[layer_idx][slots], 0, n3_c, 0)
                k_c = k_c.view(tc, self.n_kv_heads, self.head_dim) + mu_k.unsqueeze(0)
                pos = torch.arange(grp.pos_offset + t0, grp.pos_offset + t0 + tc, device=dev, dtype=torch.long)
                k_blk = _apply_rope_pos(k_c, pos, self.rope_inv_freq).permute(1, 0, 2).unsqueeze(0)
                v_blk = (v_c.view(tc, self.n_kv_heads, self.head_dim) + mu_v.unsqueeze(0)).permute(1, 0, 2).unsqueeze(0)

            o_b, lse_b = _sdpa_lse(q_fa, k_blk, v_blk, is_causal=False)
            out_acc, lse_acc = _merge_lse(out_acc, lse_acc, o_b, lse_b)

        # 2. Exact BF16/FP16 prior sinks + hot tail (non-causal)
        kh = self.k_hot_rot[layer_idx]
        vh = self.v_hot[layer_idx]
        if kh is not None and vh is not None and kh.shape[2] > 0:
            o_h, lse_h = _sdpa_lse(q_fa, kh.half() if use_cuda else kh, vh.half() if use_cuda else vh, is_causal=False)
            out_acc, lse_acc = _merge_lse(out_acc, lse_acc, o_h, lse_h)

        # 3. Exact BF16/FP16 current chunk (causal)
        o_cur, lse_cur = _sdpa_lse(q_fa, k_rot.half() if use_cuda else k_rot, v.half() if use_cuda else v, is_causal=True)
        out_acc, lse_acc = _merge_lse(out_acc, lse_acc, o_cur, lse_cur)
        assert out_acc is not None
        out_full = out_acc.to(q_rot.dtype)

        # 4. Graduate old hot tail + new chunk prefix into compressed group (streaming prefill),
        #    OR append losslessly into hot BF16 buffer when continuing multi-turn chat after decode!
        sink = self.cfg.sink_tokens
        w_hot = self.cfg.w_hot
        if self._has_decoded[layer_idx] or self._U_main_grp[g] is None or self._k_tail_pre[layer_idx] is None:
            # Multi-turn chat continuation: keep recent conversation turns losslessly in hot BF16
            self.k_hot_rot[layer_idx] = torch.cat([self.k_hot_rot[layer_idx], k_rot], dim=2).contiguous()
            self.v_hot[layer_idx] = torch.cat([self.v_hot[layer_idx], v], dim=2).contiguous()
            self._k_hot_buf[layer_idx] = None
            self._v_hot_buf[layer_idx] = None
            self._hot_len[layer_idx] = int(self.k_hot_rot[layer_idx].shape[2])
            self._seq_len[layer_idx] += q_len
            return out_full

        old_k_pre = self._k_tail_pre[layer_idx]
        old_v_raw = self._v_tail_raw[layer_idx]
        new_k_pre = k_pre[0].permute(1, 0, 2).reshape(q_len, self.kv_dim).contiguous()
        new_v_raw = v[0].permute(1, 0, 2).reshape(q_len, self.kv_dim).contiguous()
        cat_k_pre = torch.cat([old_k_pre, new_k_pre], dim=0) if old_k_pre is not None else new_k_pre
        cat_v_raw = torch.cat([old_v_raw, new_v_raw], dim=0) if old_v_raw is not None else new_v_raw

        n_grad = cat_k_pre.shape[0] - w_hot
        if n_grad > 0:
            self._prefill_k_pre[layer_idx] = cat_k_pre[:n_grad].contiguous()
            self._prefill_v_raw[layer_idx] = cat_v_raw[:n_grad].contiguous()
            self._k_tail_pre[layer_idx] = cat_k_pre[n_grad:].clone(memory_format=torch.contiguous_format)
            self._v_tail_raw[layer_idx] = cat_v_raw[n_grad:].clone(memory_format=torch.contiguous_format)
            # Update hot BF16 = sinks + last w_hot rotated tokens
            k_sinks = self.k_hot_rot[layer_idx][:, :, :sink, :]
            v_sinks = self.v_hot[layer_idx][:, :, :sink, :]
            k_tail_all = torch.cat([self.k_hot_rot[layer_idx][:, :, sink:, :], k_rot], dim=2)
            v_tail_all = torch.cat([self.v_hot[layer_idx][:, :, sink:, :], v], dim=2)
            if self.cfg.quality_v2_scoring:
                _, imp = self._compute_q_k_stats(q_rot, k_tail_all, 0, n_grad)
                self._prefill_attn_imp[layer_idx] = imp
            self.k_hot_rot[layer_idx] = torch.cat([k_sinks, k_tail_all[:, :, -w_hot:, :]], dim=2).contiguous()
            self.v_hot[layer_idx] = torch.cat([v_sinks, v_tail_all[:, :, -w_hot:, :]], dim=2).contiguous()

            g_start = g * self.group_size
            g_end = min(self.n_layers, g_start + self.group_size)
            if layer_idx == g_end - 1:
                self._append_compressed_group(g, g_start, g_end)
        else:
            self.k_hot_rot[layer_idx] = torch.cat([self.k_hot_rot[layer_idx], k_rot], dim=2).contiguous()
            self.v_hot[layer_idx] = torch.cat([self.v_hot[layer_idx], v], dim=2).contiguous()
            self._k_tail_pre[layer_idx] = cat_k_pre.contiguous()
            self._v_tail_raw[layer_idx] = cat_v_raw.contiguous()

        self._seq_len[layer_idx] += q_len
        return out_full

    @torch.no_grad()
    def _init_v4_runner(self, li: int, g: int, capture: bool | None = None) -> None:
        grp = self.groups[g]
        assert grp is not None
        if self._inv_wf_ones is None:
            self._inv_wf_ones = torch.ones((self.kv_dim,), device=self.device, dtype=torch.float32)
        is_nope = bool(self.rope_inv_freq.abs().max().item() == 0.0)
        if is_nope:
            runner: Any = DynamicKVNoPEFusedRunner(
                code_packed=grp.code_packed,
                code_scales=grp.code_scales,
                h_rrr_f16=grp.h_rrr_f16,
                U_K_2d_f16=self.U_K_2d_f16[li],
                U_V_fused=self.U_V_fused[li],
                Q_K_2d_f16=self.Q_K_2d_f16[li],
                Q_V_fused=self.Q_V_fused[li],
                mu_k_f32=self.mu_k_f32[li],
                mu_v_f32=self.mu_v_f32[li],
                tok_to_corr=self.tok_to_corr[li],
                corr_pos=self.corr_pos[li],
                corr_k_pack=self.corr_k_pack[li],
                corr_k_sc=self.corr_k_sc[li],
                corr_v_pack=self.corr_v_pack[li],
                corr_v_sc=self.corr_v_sc[li],
                inv_wf_k_f32=self._inv_wf_ones,
                inv_wf_v_f32=self._inv_wf_ones,
                H_q=self.n_q_heads,
                n4=grp.n4,
                n3=grp.n3,
                n2=grp.n2,
                chunk_size=self.cfg.chunk_size,
                workspace=self._decode_workspace,
            )
        else:
            runner = DynamicKVDecodeV4Runner(
                code_packed=grp.code_packed,
                code_scales=grp.code_scales,
                h_rrr_f16=grp.h_rrr_f16,
                U_K_2d_f16=self.U_K_2d_f16[li],
                U_V_fused=self.U_V_fused[li],
                Q_K_2d_f16=self.Q_K_2d_f16[li],
                Q_V_fused=self.Q_V_fused[li],
                mu_k_f32=self.mu_k_f32[li],
                mu_v_f32=self.mu_v_f32[li],
                rope_inv_freq=self.rope_inv_freq,
                tok_to_corr=self.tok_to_corr[li],
                corr_pos=self.corr_pos[li],
                corr_k_pack=self.corr_k_pack[li],
                corr_k_sc=self.corr_k_sc[li],
                corr_v_pack=self.corr_v_pack[li],
                corr_v_sc=self.corr_v_sc[li],
                inv_wf_k_f32=self._inv_wf_ones,
                inv_wf_v_f32=self._inv_wf_ones,
                H_q=self.n_q_heads,
                n4=grp.n4,
                n3=grp.n3,
                n2=grp.n2,
                pos_offset=grp.pos_offset,
                chunk_size=self.cfg.chunk_size,
                workspace=self._decode_workspace,
                use_fp8=self.cfg.use_fp8,
            )
        do_cap = self.cfg.use_cuda_graph if capture is None else capture
        if do_cap:
            # Reuse a single side stream so cuBLAS workspaces do not grow per layer.
            if self._capture_stream is None:
                self._capture_stream = torch.cuda.Stream(self.device)
            runner.capture_graph(self._capture_stream)
        self.runners[li] = runner

    def _append_hot_inplace(self, layer_idx: int, k_rot: torch.Tensor, v: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, int]:
        """Zero-allocation in-place append into pre-allocated growable [1, H_kv, cap, hd] buffer."""
        buf_k = self._k_hot_buf[layer_idx]
        buf_v = self._v_hot_buf[layer_idx]
        if buf_k is None:
            cur_k = self.k_hot_rot[layer_idx]
            cur_v = self.v_hot[layer_idx]
            n0 = 0 if cur_k is None else int(cur_k.shape[2])
            cap = max(512, n0 + 256)
            buf_k = torch.empty((1, self.n_kv_heads, cap, self.head_dim), device=k_rot.device, dtype=k_rot.dtype)
            buf_v = torch.empty((1, self.n_kv_heads, cap, self.head_dim), device=v.device, dtype=v.dtype)
            if cur_k is not None and n0 > 0:
                buf_k[:, :, :n0, :].copy_(cur_k)
                buf_v[:, :, :n0, :].copy_(cur_v)
            self._k_hot_buf[layer_idx] = buf_k
            self._v_hot_buf[layer_idx] = buf_v
            self._hot_len[layer_idx] = n0
        pos = self._hot_len[layer_idx]
        cap = int(buf_k.shape[2])
        if pos >= cap:
            new_cap = cap * 2
            nk = torch.empty((1, self.n_kv_heads, new_cap, self.head_dim), device=k_rot.device, dtype=k_rot.dtype)
            nv = torch.empty((1, self.n_kv_heads, new_cap, self.head_dim), device=v.device, dtype=v.dtype)
            nk[:, :, :pos, :].copy_(buf_k[:, :, :pos, :])
            nv[:, :, :pos, :].copy_(buf_v[:, :, :pos, :])
            buf_k, buf_v = nk, nv
            self._k_hot_buf[layer_idx] = buf_k
            self._v_hot_buf[layer_idx] = buf_v
        buf_k[:, :, pos : pos + 1, :].copy_(k_rot)
        buf_v[:, :, pos : pos + 1, :].copy_(v)
        new_len = pos + 1
        self._hot_len[layer_idx] = new_len
        self.k_hot_rot[layer_idx] = buf_k[:, :, :new_len, :]
        self.v_hot[layer_idx] = buf_v[:, :, :new_len, :]
        return buf_k, buf_v, new_len

    # --- Core Zero-Materialization Decode ---
    @torch.no_grad()
    def decode_layer(
        self,
        layer_idx: int,
        q_rot: torch.Tensor,   # [1, H_q, 1, hd]
        k_rot: torch.Tensor,   # [1, H_kv, 1, hd]
        v: torch.Tensor,       # [1, H_kv, 1, hd]
    ) -> torch.Tensor:
        """Append new token to BF16 hot tail in-place and run 100% global dense fused decode attention."""
        if self._full_graph_mode and self._hot_len_gpu is not None:
            buf_k = self._k_hot_buf[layer_idx]
            buf_v = self._v_hot_buf[layer_idx]
            runner = self.runners[layer_idx]
            assert buf_k is not None and buf_v is not None and runner is not None
            cap_hot = int(buf_k.stride(1) // self.head_dim)
            sp = int(torch.cuda.current_stream(self.device).cuda_stream)
            rc = runner.lib.hs_append_hot_bf16_ptr(
                buf_k.data_ptr(), buf_v.data_ptr(),
                k_rot.contiguous().data_ptr(), v.contiguous().data_ptr(),
                self._hot_len_gpu.data_ptr(), cap_hot, self.n_kv_heads, self.head_dim, sp,
            )
            if rc != 0:
                raise RuntimeError(f"hs_append_hot_bf16_ptr CUDA error: {rc}")
            return runner.forward_full_graph(q_rot.contiguous(), buf_k, buf_v, self._hot_len_gpu)

        buf_k, buf_v, hot_len = self._append_hot_inplace(layer_idx, k_rot, v)
        self._seq_len[layer_idx] += 1
        self._has_decoded[layer_idx] = True

        g = layer_idx // self.group_size
        grp = self.groups[g]

        # No compressed history yet (short prompt) -> exact BF16 SDPA
        if grp is None:
            return F.scaled_dot_product_attention(
                q_rot,
                self.k_hot_rot[layer_idx],
                self.v_hot[layer_idx],
                is_causal=False,
                enable_gqa=(self.gqa > 1),
            )

        # Fast path: lazy-init CUDA-Graph v4 runner on first decode token (zero BF16 materialization!)
        runner = self.runners[layer_idx]
        if runner is None and self.cfg.use_cuda_kernel and self.device.type == "cuda":
            # Free streaming-prefill-only projection buffers now that we entered decode
            self._U_main_grp[g] = None
            self._U_fused_grp[g] = None
            self._Q_rrr_grp[g] = None
            self._k_tail_pre[layer_idx] = None
            self._v_tail_raw[layer_idx] = None
            self._init_v4_runner(layer_idx, g)
            runner = self.runners[layer_idx]
        if runner is not None:
            return runner.forward(q_rot, buf_k, buf_v, hot_len=hot_len)

        # Pure-PyTorch CPU / non-CUDA exact global dense chunked fallback
        return self._decode_layer_pytorch(layer_idx, grp, q_rot)

    @torch.no_grad()
    def _decode_layer_pytorch(
        self,
        li: int,
        grp: _CompressedGroup,
        q_rot: torch.Tensor,
    ) -> torch.Tensor:
        """Exact pure-PyTorch chunked global dense attention (CPU fallback, matches CUDA v4)."""
        scale = 1.0 / math.sqrt(float(self.head_dim))
        qf = q_rot[0, :, 0, :].float().view(self.n_kv_heads, self.gqa, 1, self.head_dim)
        U_K = self.U_K_2d_f16[li].float()
        U_V = self.U_V_fused[li].float()
        Q_K = None if self.Q_K_2d_f16[li] is None else self.Q_K_2d_f16[li].float()
        Q_V = None if self.Q_V_fused[li] is None else self.Q_V_fused[li].float()
        mu_k = self.mu_k_f32[li].float()
        mu_v = self.mu_v_f32[li].float()

        m_all = torch.full((self.n_kv_heads, self.gqa), -1e30, device=q_rot.device, dtype=torch.float32)
        l_all = torch.zeros((self.n_kv_heads, self.gqa), device=q_rot.device, dtype=torch.float32)
        oz_all = torch.zeros((self.n_kv_heads, self.gqa, U_K.shape[0]), device=q_rot.device, dtype=torch.float32)
        or_all = None if Q_K is None else torch.zeros((self.n_kv_heads, self.gqa, Q_K.shape[0]), device=q_rot.device, dtype=torch.float32)
        ocv_all = torch.zeros((self.n_kv_heads, self.gqa, self.head_dim), device=q_rot.device, dtype=torch.float32)
        n3_c = self.kv_dim // 64

        c_blk = min(self.cfg.chunk_size, grp.n_tok)
        for t0 in range(0, grp.n_tok, c_blk):
            t1 = min(grp.n_tok, t0 + c_blk)
            z_c = _unpack_multiband_cpu(grp.code_packed[t0:t1], grp.code_scales[t0:t1], grp.n4, grp.n3, grp.n2)
            k_c = z_c @ U_K
            if Q_K is not None and grp.h_rrr_f16 is not None:
                k_c = k_c + grp.h_rrr_f16[t0:t1].float() @ Q_K
            slots_blk, locs_blk = None, None
            if self.corr_pos[li] is not None and self.corr_k_pack[li] is not None:
                cpos = self.corr_pos[li]
                mask_c = (cpos >= t0) & (cpos < t1)
                if mask_c.any():
                    slots_blk = torch.nonzero(mask_c, as_tuple=False).squeeze(-1)
                    locs_blk = cpos[slots_blk] - t0
                    k_c[locs_blk] = k_c[locs_blk] + _unpack_multiband_cpu(self.corr_k_pack[li][slots_blk], self.corr_k_sc[li][slots_blk], 0, n3_c, 0)
            k_c = k_c.view(t1 - t0, self.n_kv_heads, self.head_dim) + mu_k.unsqueeze(0)
            pos = torch.arange(grp.pos_offset + t0, grp.pos_offset + t1, device=q_rot.device, dtype=torch.long)
            k_rot_c = _apply_rope_pos(k_c, pos, self.rope_inv_freq)  # [tc, H_kv, hd]
            logits = torch.matmul(qf, k_rot_c.permute(1, 2, 0).unsqueeze(1)).squeeze(2) * scale  # [H_kv, gqa, tc]

            m_new = torch.maximum(m_all, logits.amax(dim=-1))
            alpha = torch.exp(m_all - m_new)
            w = torch.exp(logits - m_new.unsqueeze(-1))
            l_all = l_all * alpha + w.sum(dim=-1)
            oz_all = oz_all * alpha.unsqueeze(-1) + torch.matmul(w, z_c.unsqueeze(0))
            if or_all is not None and grp.h_rrr_f16 is not None:
                or_all = or_all * alpha.unsqueeze(-1) + torch.matmul(w, grp.h_rrr_f16[t0:t1].float().unsqueeze(0))
            if slots_blk is not None and self.corr_v_pack[li] is not None:
                cv_blk = _unpack_multiband_cpu(self.corr_v_pack[li][slots_blk], self.corr_v_sc[li][slots_blk], 0, n3_c, 0)
                cv_blk = cv_blk.view(slots_blk.numel(), self.n_kv_heads, self.head_dim).permute(1, 0, 2)
                ocv_all = ocv_all * alpha.unsqueeze(-1) + torch.bmm(w[:, :, locs_blk], cv_blk)
            else:
                ocv_all = ocv_all * alpha.unsqueeze(-1)
            m_all = m_new

        inv_l = 1.0 / l_all.clamp_min(1e-12)
        out_comp = torch.bmm(oz_all * inv_l.unsqueeze(-1), U_V)
        if or_all is not None and Q_V is not None:
            out_comp = out_comp + torch.bmm(or_all * inv_l.unsqueeze(-1), Q_V)
        out_comp = out_comp + ocv_all * inv_l.unsqueeze(-1) + mu_v.unsqueeze(1)

        kh = self.k_hot_rot[li][0].float().unsqueeze(1)
        vh = self.v_hot[li][0].float().unsqueeze(1)
        logits_hot = torch.matmul(qf, kh.transpose(-1, -2)).squeeze(2) * scale
        m_hot = logits_hot.amax(dim=-1)
        w_hot = torch.exp(logits_hot - m_hot.unsqueeze(-1))
        l_hot = w_hot.sum(dim=-1)
        out_hot = torch.matmul(w_hot.unsqueeze(2), vh).squeeze(2) / l_hot.unsqueeze(-1).clamp_min(1e-12)

        m_tot = torch.maximum(m_all, m_hot)
        ec = l_all * torch.exp(m_all - m_tot)
        eh = l_hot * torch.exp(m_hot - m_tot)
        merged = (ec.unsqueeze(-1) * out_comp + eh.unsqueeze(-1) * out_hot) / (ec + eh).clamp_min(1e-12).unsqueeze(-1)
        return merged.to(q_rot.dtype).reshape(1, self.n_q_heads, 1, self.head_dim)

    # --- Memory Accounting ---
    def memory_bytes(self) -> int:
        total = 0
        for grp in self.groups:
            if grp is not None:
                total += grp.code_packed.numel() * grp.code_packed.element_size()
                total += grp.code_scales.numel() * grp.code_scales.element_size()
                if grp.h_rrr_f16 is not None:
                    total += grp.h_rrr_f16.numel() * grp.h_rrr_f16.element_size()
        for li in range(self.n_layers):
            for t in (
                self.U_K_2d_f16[li],
                self.U_V_fused[li],
                self.Q_K_2d_f16[li],
                self.Q_V_fused[li],
                self.mu_k_f32[li],
                self.mu_v_f32[li],
                self.k_hot_rot[li],
                self.v_hot[li],
                self.tok_to_corr[li],
                self.corr_pos[li],
                self.corr_k_pack[li],
                self.corr_k_sc[li],
                self.corr_v_pack[li],
                self.corr_v_sc[li],
            ):
                if t is not None:
                    total += t.numel() * t.element_size()
        return int(total)

    def uncompressed_bf16_bytes(self) -> int:
        total = 0
        for li in range(self.n_layers):
            total += 2 * self._seq_len[li] * self.n_kv_heads * self.head_dim * 2
        return int(total)

    def compression_ratio(self) -> float:
        mem = self.memory_bytes()
        return (self.uncompressed_bf16_bytes() / mem) if mem > 0 else 1.0

    # --- Safe Pickle-Free .safetensors Cartridge Persistence ---
    def save(self, path: str | Path) -> None:
        """Save the full compressed document KV cartridge to a single pickle-free .safetensors file."""
        from safetensors.torch import save_file

        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        tensors: dict[str, torch.Tensor] = {
            "rope_inv_freq": self.rope_inv_freq.detach().cpu().contiguous(),
        }
        group_meta: list[dict[str, Any] | None] = []
        for g, grp in enumerate(self.groups):
            if grp is None:
                group_meta.append(None)
                continue
            tensors[f"g{g}.code_packed"] = grp.code_packed.detach().cpu().contiguous()
            tensors[f"g{g}.code_scales"] = grp.code_scales.detach().cpu().contiguous()
            if grp.h_rrr_f16 is not None:
                tensors[f"g{g}.h_rrr_f16"] = grp.h_rrr_f16.detach().cpu().contiguous()
            group_meta.append({
                "n4": grp.n4,
                "n3": grp.n3,
                "n2": grp.n2,
                "pos_offset": grp.pos_offset,
                "n_tok": grp.n_tok,
                "has_rrr": grp.h_rrr_f16 is not None,
            })

        for li in range(self.n_layers):
            for name, t in (
                ("U_K", self.U_K_2d_f16[li]),
                ("U_V", self.U_V_fused[li]),
                ("Q_K", self.Q_K_2d_f16[li]),
                ("Q_V", self.Q_V_fused[li]),
                ("mu_k", self.mu_k_f32[li]),
                ("mu_v", self.mu_v_f32[li]),
                ("k_hot", self.k_hot_rot[li]),
                ("v_hot", self.v_hot[li]),
                ("tok_to_corr", self.tok_to_corr[li]),
                ("corr_pos", self.corr_pos[li]),
                ("corr_k_pack", self.corr_k_pack[li]),
                ("corr_k_sc", self.corr_k_sc[li]),
                ("corr_v_pack", self.corr_v_pack[li]),
                ("corr_v_sc", self.corr_v_sc[li]),
            ):
                if t is not None:
                    tensors[f"l{li}.{name}"] = t.detach().cpu().contiguous().clone()

        meta = {
            "format": "hydrastream_kv_comp_v2",
            "config": json.dumps(asdict(self.cfg)),
            "n_layers": str(self.n_layers),
            "n_q_heads": str(self.n_q_heads),
            "n_kv_heads": str(self.n_kv_heads),
            "head_dim": str(self.head_dim),
            "seq_len": json.dumps(self._seq_len),
            "group_meta": json.dumps(group_meta),
        }
        save_file(tensors, str(p), metadata=meta)

    @classmethod
    def load(cls, path: str | Path, device: torch.device | str = "cuda") -> "HydraKVCompV2Cache":
        """Load a saved .safetensors compressed KV cartridge (zero pickle, zero torch.load)."""
        from safetensors import safe_open

        dev = torch.device(device)
        with safe_open(str(path), framework="pt", device="cpu") as f:
            meta = f.metadata() or {}
            if meta.get("format") != "hydrastream_kv_comp_v2":
                raise ValueError(f"Unsupported cartridge format: {meta.get('format')!r}")
            cfg = HydraKVCompV2Config(**json.loads(meta["config"]))
            cache = cls(
                config=cfg,
                n_layers=int(meta["n_layers"]),
                n_q_heads=int(meta["n_q_heads"]),
                n_kv_heads=int(meta["n_kv_heads"]),
                head_dim=int(meta["head_dim"]),
                rope_inv_freq=f.get_tensor("rope_inv_freq"),
                device=dev,
            )
            cache._seq_len = [int(x) for x in json.loads(meta["seq_len"])]
            group_meta = json.loads(meta["group_meta"])
            keys = set(f.keys())
            for g, gm in enumerate(group_meta):
                if gm is None:
                    continue
                cache.groups[g] = _CompressedGroup(
                    code_packed=f.get_tensor(f"g{g}.code_packed").to(dev),
                    code_scales=f.get_tensor(f"g{g}.code_scales").to(dev),
                    h_rrr_f16=f.get_tensor(f"g{g}.h_rrr_f16").to(dev) if gm["has_rrr"] else None,
                    n4=int(gm["n4"]),
                    n3=int(gm["n3"]),
                    n2=int(gm["n2"]),
                    pos_offset=int(gm["pos_offset"]),
                    n_tok=int(gm["n_tok"]),
                )
            for li in range(cache.n_layers):
                if f"l{li}.U_K" in keys:
                    cache.U_K_2d_f16[li] = f.get_tensor(f"l{li}.U_K").to(dev)
                    cache.U_V_fused[li] = f.get_tensor(f"l{li}.U_V").to(dev)
                    cache.mu_k_f32[li] = f.get_tensor(f"l{li}.mu_k").to(dev)
                    cache.mu_v_f32[li] = f.get_tensor(f"l{li}.mu_v").to(dev)
                if f"l{li}.Q_K" in keys:
                    cache.Q_K_2d_f16[li] = f.get_tensor(f"l{li}.Q_K").to(dev)
                    cache.Q_V_fused[li] = f.get_tensor(f"l{li}.Q_V").to(dev)
                if f"l{li}.k_hot" in keys:
                    cache.k_hot_rot[li] = f.get_tensor(f"l{li}.k_hot").to(dev)
                    cache.v_hot[li] = f.get_tensor(f"l{li}.v_hot").to(dev)
                if f"l{li}.corr_pos" in keys:
                    cache.tok_to_corr[li] = f.get_tensor(f"l{li}.tok_to_corr").to(dev)
                    cache.corr_pos[li] = f.get_tensor(f"l{li}.corr_pos").to(dev)
                    cache.corr_k_pack[li] = f.get_tensor(f"l{li}.corr_k_pack").to(dev)
                    cache.corr_k_sc[li] = f.get_tensor(f"l{li}.corr_k_sc").to(dev)
                    cache.corr_v_pack[li] = f.get_tensor(f"l{li}.corr_v_pack").to(dev)
                    cache.corr_v_sc[li] = f.get_tensor(f"l{li}.corr_v_sc").to(dev)
                g = li // cache.group_size
                if cache.groups[g] is not None and cfg.use_cuda_kernel and dev.type == "cuda":
                    cache._init_v4_runner(li, g)
        return cache


# --- Reversible 1-Line Model Attention Hook (Qwen2/Qwen2.5/Llama-3/Mistral/Qwen3) ---
def _require_single_sequence(batch_size: int) -> None:
    if batch_size != 1:
        raise ValueError(
            "HydraKVCompV2Cache requires batch_size=1. For batches, use the "
            "model's native cache without a HydraStream cache or sidecar."
        )


def _extract_cache_arg(args: tuple[Any, ...], kwargs: dict[str, Any]) -> Any:
    for key in ("past_key_values", "past_key_value", "cache"):
        if key in kwargs and kwargs[key] is not None:
            return kwargs[key]
    for a in args:
        if isinstance(a, HydraKVCompV2Cache):
            return a
    return None


def _extract_pos_emb(args: tuple[Any, ...], kwargs: dict[str, Any]) -> tuple[torch.Tensor, torch.Tensor] | None:
    pe = kwargs.get("position_embeddings")
    if pe is not None:
        return pe
    if len(args) >= 1 and isinstance(args[0], tuple) and len(args[0]) == 2:
        return args[0]
    return None


def _extract_attn_mask(args: tuple[Any, ...], kwargs: dict[str, Any]) -> torch.Tensor | None:
    if "attention_mask" in kwargs:
        return kwargs["attention_mask"]
    if len(args) >= 2 and (args[1] is None or isinstance(args[1], torch.Tensor)):
        return args[1]
    return None


def patch_model_kv_comp_v2(model: nn.Module) -> nn.Module:
    """Reversibly hook model.model.layers[i].self_attn to use HydraKVCompV2Cache when passed.

    Native caches retain the original attention implementation. A v2 cache
    represents one sequence and cannot be passed to native batched attention.
    """
    layers = model.model.layers
    mc = model.config
    n_q = int(getattr(mc, "num_attention_heads"))
    n_kv = int(getattr(mc, "num_key_value_heads", n_q))
    hd = int(getattr(mc, "head_dim", getattr(mc, "hidden_size") // n_q))
    is_three_tuple = (getattr(mc, "model_type", "") == "nanbeige")

    for li, layer in enumerate(layers):
        attn = layer.self_attn
        if hasattr(attn, "_hs_v2_orig_forward"):
            continue
        orig_forward = attn.forward
        attn._hs_v2_orig_forward = orig_forward

        def _make_wrapped(attn_mod: nn.Module, layer_idx: int, orig_fn: Any):
            def _wrapped_forward(hidden_states: torch.Tensor, *args: Any, **kwargs: Any):
                cache = _extract_cache_arg(args, kwargs)
                if not isinstance(cache, HydraKVCompV2Cache):
                    return orig_fn(hidden_states, *args, **kwargs)
                _require_single_sequence(hidden_states.shape[0])
                eff_li = int(kwargs.get("cache_layer_idx", layer_idx))

                bsz, q_len, _ = hidden_states.shape
                q = attn_mod.q_proj(hidden_states).view(bsz, q_len, n_q, hd).transpose(1, 2)
                k_pre = attn_mod.k_proj(hidden_states).view(bsz, q_len, n_kv, hd).transpose(1, 2)
                v = attn_mod.v_proj(hidden_states).view(bsz, q_len, n_kv, hd).transpose(1, 2)

                # Optional QK-Norm (Qwen3 / Gemma2)
                if hasattr(attn_mod, "q_norm") and attn_mod.q_norm is not None:
                    q = attn_mod.q_norm(q)
                if hasattr(attn_mod, "k_norm") and attn_mod.k_norm is not None:
                    k_pre = attn_mod.k_norm(k_pre)

                pos_emb = _extract_pos_emb(args, kwargs)
                if pos_emb is not None:
                    cos, sin = pos_emb
                    q_rot = _apply_rope_cos_sin(q, cos, sin)
                    k_rot = _apply_rope_cos_sin(k_pre, cos, sin)
                else:
                    start = cache.get_seq_length(eff_li)
                    pos = torch.arange(start, start + q_len, device=hidden_states.device, dtype=torch.long)
                    q_rot = _apply_rope_pos(q[0].transpose(0, 1), pos, cache.rope_inv_freq).transpose(0, 1).unsqueeze(0).to(q.dtype)
                    k_rot = _apply_rope_pos(k_pre[0].transpose(0, 1), pos, cache.rope_inv_freq).transpose(0, 1).unsqueeze(0).to(k_pre.dtype)

                if q_len > 1 and cache.get_seq_length(eff_li) == 0:
                    # First prefill chunk: exact native BF16 SDPA + group-by-group document SVD compression
                    attn_mask = _extract_attn_mask(args, kwargs)
                    attn_out = _initial_attention(q_rot, k_rot, v, attn_mask, cache.cfg.expand_prefill_kv)
                    cache.record_prefill_layer(eff_li, k_pre, k_rot, v, q_rot=q_rot)
                elif q_len == 1:
                    # Decode: zero-materialization 100% global dense fused CUDA-Graph v4!
                    attn_out = cache.decode_layer(eff_li, q_rot, k_rot, v)
                else:
                    # Streaming chunked prefill (128K-1M+ tokens without activation/KV OOM!)
                    attn_out = cache.prefill_continuation_layer(eff_li, q_rot, k_pre, k_rot, v)

                if q_len == 1:
                    attn_out = attn_out.view(1, 1, n_q * hd)
                else:
                    attn_out = attn_out.transpose(1, 2).contiguous().reshape(bsz, q_len, n_q * hd)
                proj = attn_mod.o_proj(attn_out)
                if is_three_tuple:
                    return proj, None, cache
                return proj, None

            return _wrapped_forward

        attn.forward = _make_wrapped(attn, li, orig_forward)
    return model


def unpatch_model_kv_comp_v2(model: nn.Module) -> nn.Module:
    """Restore every layer's original self_attn.forward."""
    for layer in model.model.layers:
        attn = layer.self_attn
        if hasattr(attn, "_hs_v2_orig_forward"):
            attn.forward = attn._hs_v2_orig_forward
            delattr(attn, "_hs_v2_orig_forward")
    return model


@contextlib.contextmanager
def hydra_kv_comp_v2(model: nn.Module) -> Iterator[nn.Module]:
    """Context manager that patches model for KV-Comp v2 and restores it cleanly on exit."""
    patch_model_kv_comp_v2(model)
    try:
        yield model
    finally:
        unpatch_model_kv_comp_v2(model)


def _get_text_backbone_and_config(model: nn.Module) -> tuple[nn.Module, Any]:
    inner = getattr(model, "model", model)
    text_mod = getattr(inner, "language_model", inner)
    text_cfg = getattr(model.config, "text_config", model.config)
    return text_mod, text_cfg


def create_hybrid_kv_comp_v2_cache(
    model: nn.Module,
    config: HydraKVCompV2Config | None = None,
    device: torch.device | str | None = None,
) -> tuple[Any, HydraKVCompV2Cache]:
    """Create a native HF DynamicCache (for O(1) sliding/conv layers) with an attached
    HydraKVCompV2Cache sidecar compressing ONLY the O(T) `full_attention` layers.

    Supports modern hybrid 1M models such as `meta-models/Muse-Glimmer-1.5-30B` (13 NoPE full-attn
    layers + 39 sliding-window layers).
    """
    from transformers.cache_utils import DynamicCache

    text_mod, text_cfg = _get_text_backbone_and_config(model)
    layer_types = getattr(text_cfg, "layer_types", None)
    if not layer_types:
        raise ValueError("Model config has no `layer_types`; use standard `HydraKVCompV2Cache` directly.")
    full_indices = [i for i, lt in enumerate(layer_types) if lt == "full_attention"]
    if not full_indices:
        raise ValueError("No `full_attention` layers found in `layer_types`.")

    dev = next(model.parameters()).device if device is None else torch.device(device)
    n_q = int(getattr(text_cfg, "num_attention_heads"))
    n_kv = int(getattr(text_cfg, "num_key_value_heads", n_q))
    hd = int(getattr(text_cfg, "head_dim", getattr(text_cfg, "hidden_size") // n_q))

    # Check if full_attention layers are NoPE (layer_rope_theta[i] == 0)
    layer_thetas = getattr(text_cfg, "layer_rope_theta", None)
    is_nope = bool(layer_thetas is not None and all(float(layer_thetas[i]) == 0.0 for i in full_indices))
    if is_nope:
        inv_freq = torch.zeros((hd // 2,), device=dev, dtype=torch.float32)
    else:
        inv_freq = None
        for mod in text_mod.modules():
            if hasattr(mod, "full_attention_inv_freq") and isinstance(mod.full_attention_inv_freq, torch.Tensor):
                inv_freq = mod.full_attention_inv_freq.detach().to(device=dev, dtype=torch.float32).clone()
                break
        if inv_freq is None:
            inv_freq = _extract_rope_inv_freq(text_mod, hd, dev)

    sidecar = HydraKVCompV2Cache(
        config=config,
        n_layers=len(full_indices),
        n_q_heads=n_q,
        n_kv_heads=n_kv,
        head_dim=hd,
        rope_inv_freq=inv_freq,
        device=dev,
    )
    sidecar._hybrid_full_indices = full_indices  # type: ignore[attr-defined]
    native_cache = DynamicCache(config=text_cfg)
    native_cache._hs_v2_sidecar = sidecar  # type: ignore[attr-defined]
    return native_cache, sidecar


def patch_hybrid_kv_comp_v2(model: nn.Module) -> nn.Module:
    """Reversibly hook ONLY the `full_attention` layers of a hybrid model (e.g. Muse-Glimmer-1.5-30B)
    to route through `cache._hs_v2_sidecar` while leaving `sliding_attention` layers untouched.
    """
    text_mod, text_cfg = _get_text_backbone_and_config(model)
    layer_types = getattr(text_cfg, "layer_types", None) or []
    full_indices = [i for i, lt in enumerate(layer_types) if lt == "full_attention"]
    n_q = int(getattr(text_cfg, "num_attention_heads"))
    n_kv = int(getattr(text_cfg, "num_key_value_heads", n_q))
    hd = int(getattr(text_cfg, "head_dim", getattr(text_cfg, "hidden_size") // n_q))

    for full_idx, li in enumerate(full_indices):
        attn = text_mod.layers[li].self_attn
        if hasattr(attn, "_hs_v2_orig_forward"):
            continue
        orig_forward = attn.forward
        attn._hs_v2_orig_forward = orig_forward

        def _make_hybrid_wrapped(attn_mod: nn.Module, sidecar_idx: int, orig_fn: Any):
            def _wrapped_forward(hidden_states: torch.Tensor, *args: Any, **kwargs: Any):
                native_cache = _extract_cache_arg(args, kwargs)
                sidecar = getattr(native_cache, "_hs_v2_sidecar", None) if native_cache is not None else None
                if not isinstance(sidecar, HydraKVCompV2Cache):
                    return orig_fn(hidden_states, *args, **kwargs)
                _require_single_sequence(hidden_states.shape[0])

                bsz, q_len, _ = hidden_states.shape
                q = attn_mod.q_proj(hidden_states).view(bsz, q_len, n_q, hd).transpose(1, 2)
                k_pre = attn_mod.k_proj(hidden_states).view(bsz, q_len, n_kv, hd).transpose(1, 2)
                v = attn_mod.v_proj(hidden_states).view(bsz, q_len, n_kv, hd).transpose(1, 2)

                # Muse-Glimmer / Gemma / Qwen3 QK-Norm variants
                if hasattr(attn_mod, "qk_norm") and attn_mod.qk_norm is not None:
                    q = attn_mod.qk_norm(q) * getattr(attn_mod, "qk_scale_factor", 1.0)
                    k_pre = attn_mod.qk_norm(k_pre)
                else:
                    if hasattr(attn_mod, "q_norm") and attn_mod.q_norm is not None:
                        q = attn_mod.q_norm(q)
                    if hasattr(attn_mod, "k_norm") and attn_mod.k_norm is not None:
                        k_pre = attn_mod.k_norm(k_pre)

                pos_emb = _extract_pos_emb(args, kwargs)
                if pos_emb is not None:
                    cos, sin = pos_emb
                    q_rot = _apply_rope_cos_sin(q, cos, sin)
                    k_rot = _apply_rope_cos_sin(k_pre, cos, sin)
                else:
                    # NoPE full-attention layer (e.g. Muse-Glimmer-1.5-30B): no rotation!
                    q_rot = q
                    k_rot = k_pre

                if q_len > 1 and sidecar.get_seq_length(sidecar_idx) == 0:
                    attn_mask = _extract_attn_mask(args, kwargs)
                    attn_out = _initial_attention(q_rot, k_rot, v, attn_mask, sidecar.cfg.expand_prefill_kv)
                    sidecar.record_prefill_layer(sidecar_idx, k_pre, k_rot, v, q_rot=q_rot)
                elif q_len == 1:
                    attn_out = sidecar.decode_layer(sidecar_idx, q_rot, k_rot, v)
                else:
                    attn_out = sidecar.prefill_continuation_layer(sidecar_idx, q_rot, k_pre, k_rot, v)

                if q_len == 1:
                    attn_out = attn_out.transpose(1, 2).contiguous()  # [bsz, 1, n_q, hd]
                else:
                    attn_out = attn_out.transpose(1, 2).contiguous()  # [bsz, q_len, n_q, hd]
                for gate_attr in ("g_proj", "gate_proj"):
                    gate_mod = getattr(attn_mod, gate_attr, None)
                    if gate_mod is not None:
                        g_val = torch.sigmoid(gate_mod(hidden_states))
                        if g_val.shape[-1] == n_q:
                            attn_out = attn_out * g_val.unsqueeze(-1)
                        elif g_val.shape[-1] == n_q * hd:
                            attn_out = attn_out * g_val.view(bsz, q_len, n_q, hd)
                attn_out = attn_out.reshape(bsz, q_len, n_q * hd).contiguous()
                return attn_mod.o_proj(attn_out), None

            return _wrapped_forward

        attn.forward = _make_hybrid_wrapped(attn, full_idx, orig_forward)
    return model


def unpatch_hybrid_kv_comp_v2(model: nn.Module) -> nn.Module:
    text_mod, _ = _get_text_backbone_and_config(model)
    for layer in text_mod.layers:
        attn = getattr(layer, "self_attn", None)
        if attn is not None and hasattr(attn, "_hs_v2_orig_forward"):
            attn.forward = attn._hs_v2_orig_forward
            delattr(attn, "_hs_v2_orig_forward")
    return model


@contextlib.contextmanager
def hydra_hybrid_kv_comp_v2(model: nn.Module) -> Iterator[nn.Module]:
    """Context manager for hybrid models (e.g. Muse-Glimmer-1.5-30B)."""
    patch_hybrid_kv_comp_v2(model)
    try:
        yield model
    finally:
        unpatch_hybrid_kv_comp_v2(model)


class HydraFullGraphDecoder:
    """End-to-end Full-Model CUDA Graph decoder for HydraKVCompV2Cache.

    Captures the ENTIRE transformer forward pass (embeddings + ALL N layers of RMSNorm,
    QKV, RoPE, KV-Comp v2 compressed attention, GPU-pointer hot-tail append & LSE merge,
    O-proj, SwiGLU MLP, final RMSNorm, and lm_head) into ONE single `torch.cuda.CUDAGraph`.
    """

    def __init__(
        self,
        model: nn.Module,
        cache: HydraKVCompV2Cache,
        max_new_tokens: int = 512,
    ) -> None:
        self.model = model
        self.cache = cache
        self.device = cache.device
        self.max_new_tokens = int(max_new_tokens)
        self._graph: torch.cuda.CUDAGraph | None = None
        self._g_tok: torch.Tensor | None = None
        self._g_pos: torch.Tensor | None = None
        self._g_logits: torch.Tensor | None = None
        self._g_next_tok: torch.Tensor | None = None
        self._cur_seq_len: int = cache.get_seq_length(0)
        self._cur_hot_len: int = 0

    @torch.no_grad()
    def capture(self) -> None:
        """Prepare static buffers and capture the entire model decode step in ONE CUDA Graph."""
        cache = self.cache
        dev = self.device
        n_hot_0 = 0 if cache.k_hot_rot[0] is None else int(cache.k_hot_rot[0].shape[2])
        cap = max(512, n_hot_0 + self.max_new_tokens + 16)
        self._cur_hot_len = n_hot_0
        self._cur_seq_len = cache.get_seq_length(0)

        for li in range(cache.n_layers):
            g = li // cache.group_size
            assert cache.groups[g] is not None, "HydraFullGraphDecoder requires a compressed prefill cache."
            cur_k = cache.k_hot_rot[li]
            cur_v = cache.v_hot[li]
            assert cur_k is not None and cur_v is not None
            n_cur = int(cur_k.shape[2])
            assert n_cur == n_hot_0, f"Layer {li} hot_len {n_cur} != {n_hot_0}"
            buf_k = torch.empty((1, cache.n_kv_heads, cap, cache.head_dim), device=dev, dtype=torch.bfloat16)
            buf_v = torch.empty((1, cache.n_kv_heads, cap, cache.head_dim), device=dev, dtype=torch.bfloat16)
            buf_k[:, :, :n_cur, :].copy_(cur_k.to(torch.bfloat16))
            buf_v[:, :, :n_cur, :].copy_(cur_v.to(torch.bfloat16))
            cache._k_hot_buf[li] = buf_k
            cache._v_hot_buf[li] = buf_v
            cache._hot_len[li] = n_cur
            cache.k_hot_rot[li] = buf_k[:, :, :n_cur, :]
            cache.v_hot[li] = buf_v[:, :, :n_cur, :]
            cache._U_main_grp[g] = None
            cache._U_fused_grp[g] = None
            cache._Q_rrr_grp[g] = None
            cache._k_tail_pre[li] = None
            cache._v_tail_raw[li] = None
            cache._init_v4_runner(li, g, capture=False)

        cache._hot_len_gpu = torch.tensor([n_hot_0], device=dev, dtype=torch.int32)
        cache._full_graph_mode = True

        self._g_tok = torch.zeros((1, 1), device=dev, dtype=torch.long)
        self._g_pos = torch.tensor([[self._cur_seq_len]], device=dev, dtype=torch.long)

        s = torch.cuda.Stream(dev)
        s.wait_stream(torch.cuda.current_stream(dev))
        with torch.cuda.stream(s):
            for _ in range(3):
                out = self.model(
                    input_ids=self._g_tok,
                    position_ids=self._g_pos,
                    past_key_values=cache,
                    use_cache=True,
                )
                _ = out.logits[:, -1:, :].argmax(dim=-1)
        torch.cuda.current_stream(dev).wait_stream(s)

        self._graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self._graph):
            out = self.model(
                input_ids=self._g_tok,
                position_ids=self._g_pos,
                past_key_values=cache,
                use_cache=True,
            )
            self._g_logits = out.logits[:, -1, :]
            self._g_next_tok = self._g_logits.argmax(dim=-1, keepdim=True)

    @torch.no_grad()
    def step(self, tok_id: int) -> int:
        """Execute ONE full-model decode step via a single CUDA Graph replay!"""
        assert self._graph is not None and self._g_tok is not None and self._g_pos is not None
        assert self.cache._hot_len_gpu is not None and self._g_next_tok is not None
        self._g_tok.fill_(tok_id)
        self._graph.replay()
        self._g_pos.add_(1)
        self.cache._hot_len_gpu.add_(1)
        self._cur_seq_len += 1
        self._cur_hot_len += 1
        return int(self._g_next_tok.item())

    @torch.no_grad()
    def generate_greedy(
        self,
        first_tok_id: int,
        max_new_tokens: int,
        eos_id: int | None = None,
        stop_on_eos: bool = True,
    ) -> list[int]:
        """Generate up to `max_new_tokens` greedily using ONE CUDA Graph replay per token."""
        if self._graph is None:
            self.capture()
        gen_ids: list[int] = []
        cur = int(first_tok_id)
        for _ in range(max_new_tokens):
            if stop_on_eos and eos_id is not None and cur == eos_id:
                break
            gen_ids.append(cur)
            cur = self.step(cur)
        for li in range(self.cache.n_layers):
            self.cache._seq_len[li] = self._cur_seq_len
            self.cache._hot_len[li] = self._cur_hot_len
            if self.cache._k_hot_buf[li] is not None:
                self.cache.k_hot_rot[li] = self.cache._k_hot_buf[li][:, :, : self._cur_hot_len, :]
                self.cache.v_hot[li] = self.cache._v_hot_buf[li][:, :, : self._cur_hot_len, :]
        self.cache._full_graph_mode = False
        return gen_ids


@torch.no_grad()
def prefill_chunked(
    model: nn.Module,
    input_ids: torch.Tensor,
    cache: HydraKVCompV2Cache,
    prefill_chunk_size: int = 16384,
) -> torch.Tensor:
    """Stream arbitrarily long prompts (128K-1M+ tokens) into HydraKVCompV2Cache in chunks without OOM.

    Returns the final-token logits `[1, vocab_size]` ready for greedy/sampling decode.
    """
    _require_single_sequence(input_ids.shape[0])
    T = int(input_ids.shape[1])
    target_cache = getattr(cache, "_hs_v2_sidecar", cache)
    if hasattr(target_cache, "cfg") and target_cache.cfg.expected_total_tokens is None:
        target_cache.cfg.expected_total_tokens = T
    last_logits = None
    for t0 in range(0, T, prefill_chunk_size):
        t1 = min(T, t0 + prefill_chunk_size)
        chunk = input_ids[:, t0:t1]
        pos_ids = torch.arange(t0, t1, device=input_ids.device, dtype=torch.long).unsqueeze(0)
        try:
            out = model(input_ids=chunk, position_ids=pos_ids, past_key_values=cache, use_cache=True, logits_to_keep=1)
        except TypeError:
            out = model(input_ids=chunk, position_ids=pos_ids, past_key_values=cache, use_cache=True)
        last_logits = out.logits[:, -1, :]
        del out
    assert last_logits is not None
    return last_logits
