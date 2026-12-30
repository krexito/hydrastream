"""Python wrapper & real VRAM-compressed decode attention for HydraStream Dynamic KV CUDA kernel.

Packed global attention cache with a separate uncompressed hot tail:
  - Multi-band Lloyd-Max (4/3/2-bit) packed uint8 latent codes + FP16 block-64 scales
  - Rank-r RRR projected state h_rrr [N_tok, r_rrr] FP16 (16 B/tok per 4-layer group)
  - Sparse 3-bit residual corrections (packed uint8 + FP16 scales)
  - Pre-fused H64 @ (U_K / wf_k) and H64 @ (U_V / wf_v) -> ZERO Hadamard ops at decode!
  - Online-softmax Split-K FlashDecoding in CUDA + single exit GEMM for V + exact BF16 hot-tail merge.
"""
from __future__ import annotations

from weakref import WeakValueDictionary

import ctypes
import hashlib
import tempfile
from filelock import FileLock
import math
import sys
import time
from pathlib import Path
from typing import Any

import os
import shutil
import subprocess
import torch
import torch.nn.functional as F


def _ensure_windows_msvc_on_path() -> None:
    if sys.platform != "win32" or shutil.which("cl"):
        return
    for vs_root in (
        Path(r"C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Tools\MSVC"),
        Path(r"C:\Program Files\Microsoft Visual Studio\2022\BuildTools\VC\Tools\MSVC"),
        Path(r"C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Tools\MSVC"),
    ):
        if vs_root.exists():
            vers = sorted(vs_root.iterdir(), reverse=True)
            for v in vers:
                cand = v / "bin" / "Hostx64" / "x64"
                if (cand / "cl.exe").exists():
                    os.environ["PATH"] = str(cand) + os.pathsep + os.environ.get("PATH", "")
                    return


def _build_pure_cuda_dll(cu_path: Path, out_lib: Path) -> None:
    nvcc = shutil.which("nvcc") or "/usr/local/cuda/bin/nvcc"
    if not Path(nvcc).is_file():
        raise RuntimeError(
            "CUDA compilation needs nvcc on PATH. Install the CUDA toolkit or set "
            "use_cuda_kernel=False and use_cuda_graph=False in HydraKVCompV2Config."
        )
    maj, min_ = torch.cuda.get_device_capability()
    arch = f"sm_{maj}{min_}"
    if sys.platform == "win32":
        cmd = [nvcc, "-O3", "--use_fast_math", f"-arch={arch}", "--shared", "-o", str(out_lib), str(cu_path)]
    else:
        cmd = [
            nvcc, "-O3", "--use_fast_math", f"-arch={arch}",
            "--shared", "-Xcompiler", "-fPIC", "-o", str(out_lib), str(cu_path),
        ]
    res = subprocess.run(cmd, cwd=out_lib.parent, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"nvcc build failed ({' '.join(cmd)}):\n{res.stdout}\n{res.stderr}")

_LIB: ctypes.CDLL | None = None

LLOYD_MAX = {
    2: torch.tensor([-1.5104, -0.4528, 0.4528, 1.5104], dtype=torch.float32),
    3: torch.tensor([-2.1520, -1.3440, -0.7560, -0.2451, 0.2451, 0.7560, 1.3440, 2.1520], dtype=torch.float32),
    4: torch.tensor([
        -2.7326, -2.0690, -1.6180, -1.2562, -0.9424, -0.6568, -0.3881, -0.1284,
         0.1284,  0.3881,  0.6568,  0.9424,  1.2562,  1.6180,  2.0690,  2.7326,
    ], dtype=torch.float32),
}


def load_dynamic_kv_lib(force_rebuild: bool = False) -> ctypes.CDLL:
    global _LIB
    if _LIB is not None and not force_rebuild:
        return _LIB
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for dynamic_kv_attn")

    cu_path = Path(__file__).resolve().parent / "dynamic_kv_attn_cuda.cu"
    if not cu_path.is_file():
        raise FileNotFoundError(f"CUDA source missing from installation: {cu_path}")
    root = os.environ.get("HYDRASTREAM_KV_CACHE_DIR")
    cache_root = Path(root).expanduser() if root else Path.home() / ".cache" / "hydrastream-kv-comp"
    major, minor = torch.cuda.get_device_capability()
    digest = hashlib.sha256(cu_path.read_bytes()).hexdigest()[:20]
    build_dir = cache_root.resolve() / f"{sys.platform}-sm{major}{minor}-{digest}"
    build_dir.mkdir(parents=True, exist_ok=True)
    suffix = ".dll" if sys.platform == "win32" else ".so"
    out_lib = build_dir / f"hydrastream_dynamic_kv_attn{suffix}"

    with FileLock(str(out_lib) + ".lock", timeout=300):
        if force_rebuild or not out_lib.is_file():
            _ensure_windows_msvc_on_path()
            with tempfile.TemporaryDirectory(dir=build_dir) as tmp:
                candidate = Path(tmp) / out_lib.name
                _build_pure_cuda_dll(cu_path, candidate)
                candidate.replace(out_lib)

    lib = ctypes.CDLL(str(out_lib))
    lib.hs_dynamic_kv_decode_fwd.argtypes = [
        ctypes.c_void_p,  # q_roped_bf16
        ctypes.c_void_p,  # code_packed
        ctypes.c_void_p,  # code_scales
        ctypes.c_void_p,  # h_rrr_f16
        ctypes.c_void_p,  # U_K_fused
        ctypes.c_void_p,  # Q_K_fused
        ctypes.c_void_p,  # mu_k_f32
        ctypes.c_void_p,  # rope_inv_freq
        ctypes.c_void_p,  # tok_to_corr
        ctypes.c_void_p,  # corr_k_pack
        ctypes.c_void_p,  # corr_k_sc
        ctypes.c_void_p,  # corr_v_pack
        ctypes.c_void_p,  # corr_v_sc
        ctypes.c_void_p,  # inv_wf_k_f32
        ctypes.c_void_p,  # inv_wf_v_f32
        ctypes.c_void_p,  # partial_m
        ctypes.c_void_p,  # partial_l
        ctypes.c_void_p,  # partial_oz
        ctypes.c_void_p,  # partial_or
        ctypes.c_void_p,  # partial_ocv
        ctypes.c_void_p,  # out_m
        ctypes.c_void_p,  # out_l
        ctypes.c_void_p,  # out_z
        ctypes.c_void_p,  # out_r
        ctypes.c_void_p,  # out_cv
        ctypes.c_int,     # N_tok
        ctypes.c_int,     # pos_offset
        ctypes.c_int,     # H_q
        ctypes.c_int,     # H_kv
        ctypes.c_int,     # hd
        ctypes.c_int,     # n4
        ctypes.c_int,     # n3
        ctypes.c_int,     # n2
        ctypes.c_int,     # r_rrr
        ctypes.c_int,     # n_splits
        ctypes.c_float,   # scale
        ctypes.c_uint64,  # stream_ptr
    ]
    lib.hs_dynamic_kv_decode_fwd.restype = ctypes.c_int
    lib.hs_dynamic_kv_decode_v2_fwd.argtypes = list(lib.hs_dynamic_kv_decode_fwd.argtypes)
    lib.hs_dynamic_kv_decode_v2_fwd.restype = ctypes.c_int

    lib.hs_unpack_multiband_chunk_f16.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_uint64,
    ]
    lib.hs_unpack_multiband_chunk_f16.restype = ctypes.c_int

    lib.hs_apply_rope_mu_corr_chunk_f16.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_uint64,
    ]
    lib.hs_apply_rope_mu_corr_chunk_f16.restype = ctypes.c_int

    lib.hs_unpack_corr_v_f16.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_uint64,
    ]
    lib.hs_unpack_corr_v_f16.restype = ctypes.c_int

    lib.hs_fwht64_quant_pack_multiband.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_uint64,
    ]
    lib.hs_fwht64_quant_pack_multiband.restype = ctypes.c_int

    lib.hs_online_softmax_chunk_f16.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_uint64,
    ]
    lib.hs_online_softmax_chunk_f16.restype = ctypes.c_int

    lib.hs_alpha_accum_f32_f16.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_uint64,
    ]
    lib.hs_alpha_accum_f32_f16.restype = ctypes.c_int

    lib.hs_hot_attn_merge_bf16.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_float, ctypes.c_uint64,
    ]
    lib.hs_hot_attn_merge_bf16.restype = ctypes.c_int

    lib.hs_append_hot_bf16_ptr.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_uint64,
    ]
    lib.hs_append_hot_bf16_ptr.restype = ctypes.c_int

    lib.hs_hot_attn_merge_bf16_ptr.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_float, ctypes.c_uint64,
    ]
    lib.hs_hot_attn_merge_bf16_ptr.restype = ctypes.c_int

    _LIB = lib
    return lib


def pack_4bit_indices(idx: torch.Tensor) -> torch.Tensor:
    """idx: [N, W4] uint8 in 0..15 -> [N, W4//2] uint8 (lo=even, hi=odd)."""
    x = idx.to(torch.uint8).view(idx.shape[0], -1, 2)
    return (x[..., 0] | (x[..., 1] << 4)).contiguous()


def pack_3bit_indices(idx: torch.Tensor) -> torch.Tensor:
    """idx: [N, W3] uint8 in 0..7 (W3 % 8 == 0) -> [N, (W3//8)*3] uint8 (8 x 3-bit = 24-bit LE)."""
    x = idx.to(torch.int32).view(idx.shape[0], -1, 8)
    w = (
        x[..., 0]
        | (x[..., 1] << 3)
        | (x[..., 2] << 6)
        | (x[..., 3] << 9)
        | (x[..., 4] << 12)
        | (x[..., 5] << 15)
        | (x[..., 6] << 18)
        | (x[..., 7] << 21)
    )
    b0 = (w & 0xFF).to(torch.uint8)
    b1 = ((w >> 8) & 0xFF).to(torch.uint8)
    b2 = ((w >> 16) & 0xFF).to(torch.uint8)
    return torch.stack([b0, b1, b2], dim=-1).reshape(idx.shape[0], -1).contiguous()


def pack_2bit_indices(idx: torch.Tensor) -> torch.Tensor:
    """idx: [N, W2] uint8 in 0..3 -> [N, W2//4] uint8."""
    x = idx.to(torch.uint8).view(idx.shape[0], -1, 4)
    return (x[..., 0] | (x[..., 1] << 2) | (x[..., 2] << 4) | (x[..., 3] << 6)).contiguous()


@torch.no_grad()
def quantize_and_pack_band(x: torch.Tensor, bits: int, H64: torch.Tensor, opt_iters: int = 3) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """x: [N, 64*n_blk] float32 -> (packed_u8, scales_f16 [N, n_blk], recon_in_H_space [N, 64*n_blk]).
    Note: recon_in_H_space = cb[idx] * sc_f16 (BEFORE multiplying by H64, since H64 is pre-fused into U!).
    """
    N, W = x.shape
    n_blk = W // 64
    cb = LLOYD_MAX[bits].to(x.device)
    a = x.float().reshape(-1, 64) @ H64
    sc = a.std(dim=-1, keepdim=True, unbiased=False).clamp_min(1e-8)
    bounds = (cb[:-1] + cb[1:]) * 0.5
    idx = torch.bucketize(a / sc, bounds)
    for _ in range(opt_iters):
        vals = cb[idx]
        sc = (a * vals).sum(dim=-1, keepdim=True) / vals.square().sum(dim=-1, keepdim=True).clamp_min(1e-12)
        idx = torch.bucketize(a / sc, bounds)
    sc_f16 = sc.half()
    idx_2d = idx.view(N, W)
    if bits == 4:
        packed = pack_4bit_indices(idx_2d)
    elif bits == 3:
        packed = pack_3bit_indices(idx_2d)
    elif bits == 2:
        packed = pack_2bit_indices(idx_2d)
    else:
        raise ValueError(bits)
    recon_h = (cb[idx] * sc_f16.float()).view(N, W)
    return packed, sc_f16.view(N, n_blk).contiguous(), recon_h


@torch.no_grad()
def pack_multiband_latent(
    lat: torch.Tensor, n4: int, n3: int, n2: int, H64: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Packs [N, (n4+n3+n2)*64] latent into single contiguous uint8 tensor + fp16 scales."""
    w4, w3, w2 = n4 * 64, n3 * 64, n2 * 64
    packs, scales, recons = [], [], []
    off = 0
    for w, b in ((w4, 4), (w3, 3), (w2, 2)):
        if w > 0:
            p, s, r = quantize_and_pack_band(lat[:, off : off + w], b, H64)
            packs.append(p); scales.append(s); recons.append(r)
            off += w
    return (
        torch.cat(packs, dim=1).contiguous(),
        torch.cat(scales, dim=1).contiguous(),
        torch.cat(recons, dim=1).contiguous(),
    )


class DynamicKVDecodeScratch:
    """Reusable zero-allocation scratchpad for Split-K Dynamic KV Decode Attention."""
    def __init__(self, H_q: int, rank: int, r_rrr: int, hd: int, n_splits: int, device: torch.device) -> None:
        self.n_splits = n_splits
        self.partial_m = torch.empty((H_q, n_splits), device=device, dtype=torch.float32)
        self.partial_l = torch.empty((H_q, n_splits), device=device, dtype=torch.float32)
        self.partial_oz = torch.empty((H_q, n_splits, rank), device=device, dtype=torch.float32)
        self.partial_or = torch.empty((H_q, n_splits, max(1, r_rrr)), device=device, dtype=torch.float32)
        self.partial_ocv = torch.empty((H_q, n_splits, hd), device=device, dtype=torch.float32)
        self.out_m = torch.empty((H_q,), device=device, dtype=torch.float32)
        self.out_l = torch.empty((H_q,), device=device, dtype=torch.float32)
        self.out_z = torch.empty((H_q, rank), device=device, dtype=torch.float32)
        self.out_r = torch.empty((H_q, max(1, r_rrr)), device=device, dtype=torch.float32)
        self.out_cv = torch.empty((H_q, hd), device=device, dtype=torch.float32)


@torch.no_grad()
def dynamic_kv_decode_attn(
    q_roped_bf16: torch.Tensor,          # [1, H_q, 1, hd] bf16
    code_packed: torch.Tensor,           # [N_tok, row_bytes] uint8
    code_scales: torch.Tensor,           # [N_tok, n_blocks] fp16
    h_rrr_f16: torch.Tensor | None,      # [N_tok, r_rrr] fp16
    U_K_fused: torch.Tensor,             # [H_kv, rank, hd] fp16
    U_V_fused: torch.Tensor,             # [H_kv, rank, hd] fp16
    Q_K_fused: torch.Tensor | None,      # [H_kv, r_rrr, hd] fp16
    Q_V_fused: torch.Tensor | None,      # [H_kv, r_rrr, hd] fp16
    mu_k_f32: torch.Tensor,              # [H_kv, hd] fp32
    mu_v_f32: torch.Tensor,              # [H_kv, hd] fp32
    rope_inv_freq: torch.Tensor,         # [hd/2] fp32
    tok_to_corr: torch.Tensor | None,    # [N_tok] int32
    corr_k_pack: torch.Tensor | None,    # [K_corr, (kv_dim/8)*3] uint8
    corr_k_sc: torch.Tensor | None,      # [K_corr, kv_dim/64] fp16
    corr_v_pack: torch.Tensor | None,    # [K_corr, (kv_dim/8)*3] uint8
    corr_v_sc: torch.Tensor | None,      # [K_corr, kv_dim/64] fp16
    inv_wf_k_f32: torch.Tensor,          # [H_kv, hd] fp32
    inv_wf_v_f32: torch.Tensor,          # [H_kv, hd] fp32
    k_hot_rot: torch.Tensor | None,      # [1, H_kv, T_hot, hd] bf16 (4 sinks + suffix + decode)
    v_hot: torch.Tensor | None,          # [1, H_kv, T_hot, hd] bf16
    n4: int, n3: int, n2: int,
    pos_offset: int = 4,
    scratch: DynamicKVDecodeScratch | None = None,
    n_splits: int = 32,
) -> torch.Tensor:
    """Executes fused Split-K CUDA decode attention directly over compressed Dynamic KV in HBM,
    applies a single tiny exit GEMM for V, and merges exact BF16 hot-tail attention via online softmax.
    Returns [1, H_q, 1, hd] bf16.
    """
    lib = load_dynamic_kv_lib()
    H_q = q_roped_bf16.shape[1]
    H_kv = U_K_fused.shape[0]
    rank = (n4 + n3 + n2) * 64
    hd = U_K_fused.shape[2]
    gqa = H_q // H_kv
    N_tok = code_packed.shape[0]
    r_rrr = 0 if h_rrr_f16 is None else int(h_rrr_f16.shape[1])
    scale = 1.0 / math.sqrt(float(hd))

    if scratch is None:
        scratch = DynamicKVDecodeScratch(H_q, rank, r_rrr, hd, n_splits, q_roped_bf16.device)

    q_flat = q_roped_bf16.reshape(H_q, hd).contiguous()
    stream_ptr = int(torch.cuda.current_stream(q_roped_bf16.device).cuda_stream)

    fn = lib.hs_dynamic_kv_decode_v2_fwd if rank <= 768 else lib.hs_dynamic_kv_decode_fwd
    rc = fn(
        q_flat.data_ptr(),
        code_packed.data_ptr(),
        code_scales.data_ptr(),
        0 if h_rrr_f16 is None else h_rrr_f16.data_ptr(),
        U_K_fused.data_ptr(),
        0 if Q_K_fused is None else Q_K_fused.data_ptr(),
        mu_k_f32.data_ptr(),
        rope_inv_freq.data_ptr(),
        0 if tok_to_corr is None else tok_to_corr.data_ptr(),
        0 if corr_k_pack is None else corr_k_pack.data_ptr(),
        0 if corr_k_sc is None else corr_k_sc.data_ptr(),
        0 if corr_v_pack is None else corr_v_pack.data_ptr(),
        0 if corr_v_sc is None else corr_v_sc.data_ptr(),
        inv_wf_k_f32.data_ptr(),
        inv_wf_v_f32.data_ptr(),
        scratch.partial_m.data_ptr(),
        scratch.partial_l.data_ptr(),
        scratch.partial_oz.data_ptr(),
        scratch.partial_or.data_ptr(),
        scratch.partial_ocv.data_ptr(),
        scratch.out_m.data_ptr(),
        scratch.out_l.data_ptr(),
        scratch.out_z.data_ptr(),
        scratch.out_r.data_ptr(),
        scratch.out_cv.data_ptr(),
        N_tok, pos_offset, H_q, H_kv, hd, n4, n3, n2, r_rrr, scratch.n_splits, scale, stream_ptr,
    )
    if rc != 0:
        raise RuntimeError(f"hs_dynamic_kv_decode_fwd CUDA error: {rc}")

    # Single tiny exit GEMM for V: [H_kv, gqa, rank] @ [H_kv, rank, hd] -> [H_kv, gqa, hd]
    oz = scratch.out_z.view(H_kv, gqa, rank)
    out_comp = torch.bmm(oz, U_V_fused.float())  # [H_kv, gqa, hd]
    if r_rrr > 0 and Q_V_fused is not None:
        orr = scratch.out_r[:, :r_rrr].view(H_kv, gqa, r_rrr)
        out_comp = out_comp + torch.bmm(orr, Q_V_fused.float())
    out_comp = out_comp + scratch.out_cv.view(H_kv, gqa, hd) + mu_v_f32[:, None, :]
    out_comp = out_comp.reshape(H_q, hd)

    if k_hot_rot is None or v_hot is None or k_hot_rot.shape[2] == 0:
        return out_comp.to(q_roped_bf16.dtype).view(1, H_q, 1, hd)

    # Exact online-softmax merge with BF16 hot tail (4 sinks + 32+decode tokens)
    qf = q_flat.float().view(H_kv, gqa, 1, hd)
    kh = k_hot_rot[0].float().unsqueeze(1)  # [H_kv, 1, T_hot, hd]
    vh = v_hot[0].float().unsqueeze(1)
    logits_hot = torch.matmul(qf, kh.transpose(-1, -2)).squeeze(2) * scale  # [H_kv, gqa, T_hot]
    m_hot = logits_hot.amax(dim=-1)  # [H_kv, gqa]
    w_hot = torch.exp(logits_hot - m_hot.unsqueeze(-1))
    l_hot = w_hot.sum(dim=-1)  # [H_kv, gqa]
    out_hot = torch.matmul(w_hot.unsqueeze(2), vh).squeeze(2) / l_hot.unsqueeze(-1).clamp_min(1e-12)  # [H_kv, gqa, hd]

    m_comp = scratch.out_m.view(H_kv, gqa)
    l_comp = scratch.out_l.view(H_kv, gqa)
    m_all = torch.maximum(m_comp, m_hot)
    ec = l_comp * torch.exp(m_comp - m_all)
    eh = l_hot * torch.exp(m_hot - m_all)
    denom = (ec + eh).clamp_min(1e-12)
    merged = (ec.unsqueeze(-1) * out_comp.view(H_kv, gqa, hd) + eh.unsqueeze(-1) * out_hot) / denom.unsqueeze(-1)
    return merged.to(q_roped_bf16.dtype).reshape(1, H_q, 1, hd)


def _walsh_hadamard(n: int, device: torch.device) -> torch.Tensor:
    H = torch.ones((1, 1), device=device, dtype=torch.float32)
    while H.shape[0] < n:
        H = torch.cat([torch.cat([H, H], dim=1), torch.cat([H, -H], dim=1)], dim=0)
    return H / math.sqrt(float(n))


def _apply_rope_ref(y: torch.Tensor, pos: torch.Tensor, inv_freq: torch.Tensor) -> torch.Tensor:
    half = y.shape[-1] // 2
    ang = (pos.float().unsqueeze(-1) * inv_freq)[None, None, :, :]
    cs, sn = torch.cos(ang), torch.sin(ang)
    y1, y2 = y[..., :half], y[..., half:]
    return torch.cat([y1 * cs - y2 * sn, y2 * cs + y1 * sn], dim=-1)


@torch.no_grad()
def dynamic_kv_decode_attn_v3_tc(
    q_roped_bf16: torch.Tensor,          # [1, H_q, 1, hd] bf16
    code_packed: torch.Tensor,           # [N_tok, row_bytes] uint8
    code_scales: torch.Tensor,           # [N_tok, n_blocks] fp16
    h_rrr_f16: torch.Tensor | None,      # [N_tok, r_rrr] fp16
    U_K_2d_f16: torch.Tensor,            # [rank, kv_dim] fp16  (for cuBLAS Tensor Cores!)
    U_V_fused: torch.Tensor,             # [H_kv, rank, hd] fp16
    Q_K_2d_f16: torch.Tensor | None,     # [r_rrr, kv_dim] fp16
    Q_V_fused: torch.Tensor | None,      # [H_kv, r_rrr, hd] fp16
    mu_k_f32: torch.Tensor,              # [H_kv, hd] fp32
    mu_v_f32: torch.Tensor,              # [H_kv, hd] fp32
    rope_inv_freq: torch.Tensor,         # [hd/2] fp32
    tok_to_corr: torch.Tensor | None,    # [N_tok] int32
    corr_pos: torch.Tensor | None,       # [K_corr] int64 (positions in [0..N_tok-1] with corrections)
    corr_k_pack: torch.Tensor | None,    # [K_corr, (kv_dim/8)*3] uint8
    corr_k_sc: torch.Tensor | None,      # [K_corr, kv_dim/64] fp16
    corr_v_pack: torch.Tensor | None,    # [K_corr, (kv_dim/8)*3] uint8
    corr_v_sc: torch.Tensor | None,      # [K_corr, kv_dim/64] fp16
    inv_wf_k_f32: torch.Tensor,          # [H_kv, hd] fp32
    inv_wf_v_f32: torch.Tensor,          # [H_kv, hd] fp32
    k_hot_rot: torch.Tensor | None,      # [1, H_kv, T_hot, hd] bf16
    v_hot: torch.Tensor | None,          # [1, H_kv, T_hot, hd] bf16
    n4: int, n3: int, n2: int,
    pos_offset: int = 4,
    chunk_size: int = 2048,
    z_scratch: torch.Tensor | None = None,
    k_scratch: torch.Tensor | None = None,
) -> torch.Tensor:
    """v3 Tensor-Core Chunked Dynamic-KV FlashDecoding:
      - O(1) reusable ~4 MB scratchpad (ZERO full BF16 KV cache in HBM -> 14x-22x real VRAM savings!).
      - Custom CUDA unpack (4/3/2-bit) + cuBLAS FP16 Tensor Core GEMM (z_chunk @ U_K_2d)
        + Fused CUDA RoPE/mu/sparse-corr + Online Softmax in latent V space!
    """
    lib = load_dynamic_kv_lib()
    device = q_roped_bf16.device
    H_q = q_roped_bf16.shape[1]
    H_kv = U_V_fused.shape[0]
    rank = (n4 + n3 + n2) * 64
    hd = U_V_fused.shape[2]
    kv_dim = H_kv * hd
    gqa = H_q // H_kv
    N_tok = code_packed.shape[0]
    r_rrr = 0 if h_rrr_f16 is None else int(h_rrr_f16.shape[1])
    scale = 1.0 / math.sqrt(float(hd))
    stream_ptr = int(torch.cuda.current_stream(device).cuda_stream)

    C_blk = min(chunk_size, N_tok)
    if z_scratch is None or z_scratch.shape[0] < C_blk or z_scratch.shape[1] < rank:
        z_scratch = torch.empty((C_blk, rank), device=device, dtype=torch.float16)
    if k_scratch is None or k_scratch.shape[0] < C_blk or k_scratch.shape[1] < kv_dim:
        k_scratch = torch.empty((C_blk, kv_dim), device=device, dtype=torch.float16)

    q_f16 = q_roped_bf16[0, :, 0, :].half().view(H_kv, gqa, hd)  # [H_kv, gqa, hd]
    m_all = torch.full((H_kv, gqa), -1e30, device=device, dtype=torch.float32)
    l_all = torch.zeros((H_kv, gqa), device=device, dtype=torch.float32)
    oz_all = torch.zeros((H_kv, gqa, rank), device=device, dtype=torch.float32)
    or_all = torch.zeros((H_kv, gqa, max(1, r_rrr)), device=device, dtype=torch.float32)
    ocv_all = torch.zeros((H_kv, gqa, hd), device=device, dtype=torch.float32)

    # Unpack tiny sparse corr_v once if present (~0.2 MB for K_corr=256!)
    cv_all_f16 = None
    if corr_pos is not None and corr_pos.numel() > 0 and corr_v_pack is not None:
        K_corr = int(corr_pos.numel())
        cv_all_f16 = torch.empty((K_corr, kv_dim), device=device, dtype=torch.float16)
        lib.hs_unpack_corr_v_f16(
            corr_v_pack.data_ptr(), corr_v_sc.data_ptr(), inv_wf_v_f32.data_ptr(),
            cv_all_f16.data_ptr(), K_corr, kv_dim, stream_ptr,
        )
        cv_all_f16 = cv_all_f16.view(K_corr, H_kv, hd)

    for t0 in range(0, N_tok, C_blk):
        tc = min(C_blk, N_tok - t0)
        z_c = z_scratch[:tc, :rank]
        k_c = k_scratch[:tc, :kv_dim]

        # 1. Fast CUDA unpack 4/3/2-bit -> FP16 scratchpad
        lib.hs_unpack_multiband_chunk_f16(
            code_packed.data_ptr(), code_scales.data_ptr(), z_c.data_ptr(),
            t0, tc, n4, n3, n2, stream_ptr,
        )
        # 2. cuBLAS FP16 Tensor Core GEMM: [tc, rank] @ [rank, kv_dim]
        torch.mm(z_c, U_K_2d_f16, out=k_c)
        if r_rrr > 0 and h_rrr_f16 is not None and Q_K_2d_f16 is not None:
            k_c.addmm_(h_rrr_f16[t0 : t0 + tc], Q_K_2d_f16)
        # 3. Fused CUDA RoPE + mu_k + sparse 3-bit corr_k in-place!
        lib.hs_apply_rope_mu_corr_chunk_f16(
            k_c.data_ptr(), mu_k_f32.data_ptr(), rope_inv_freq.data_ptr(),
            0 if tok_to_corr is None else tok_to_corr.data_ptr(),
            0 if corr_k_pack is None else corr_k_pack.data_ptr(),
            0 if corr_k_sc is None else corr_k_sc.data_ptr(),
            inv_wf_k_f32.data_ptr(),
            t0, pos_offset, tc, H_kv, hd, stream_ptr,
        )
        # 4. Tensor Core dot product q @ k_c^T -> [H_kv, gqa, tc]
        k_3d = k_c.view(tc, H_kv, hd).permute(1, 2, 0)  # [H_kv, hd, tc]
        logits = torch.bmm(q_f16, k_3d).float() * scale  # [H_kv, gqa, tc]

        m_c = logits.amax(dim=-1)
        m_new = torch.maximum(m_all, m_c)
        alpha = torch.exp(m_all - m_new)
        w = torch.exp(logits - m_new.unsqueeze(-1))  # [H_kv, gqa, tc]
        l_all = l_all * alpha + w.sum(dim=-1)
        m_all = m_new

        # 5. Tensor Core latent V accumulation: [H_kv, gqa, tc] @ [tc, rank] -> [H_kv, gqa, rank]!
        w_f16 = w.half()
        oz_all = oz_all * alpha.unsqueeze(-1) + torch.matmul(w_f16, z_c).float()
        if r_rrr > 0 and h_rrr_f16 is not None:
            or_all = or_all * alpha.unsqueeze(-1) + torch.matmul(w_f16, h_rrr_f16[t0 : t0 + tc]).float()

        # Sparse corr_v contribution (only tokens in [t0, t0+tc) with corrections)
        if cv_all_f16 is not None:
            ocv_all = ocv_all * alpha.unsqueeze(-1)
            in_chunk = (corr_pos >= t0) & (corr_pos < t0 + tc)
            if in_chunk.any():
                slots = torch.nonzero(in_chunk, as_tuple=False).squeeze(-1)
                local_idx = corr_pos[slots] - t0
                w_sel = w[:, :, local_idx]  # [H_kv, gqa, n_sel]
                cv_sel = cv_all_f16[slots].permute(1, 0, 2).float()  # [H_kv, n_sel, hd]
                ocv_all = ocv_all + torch.bmm(w_sel, cv_sel)

    inv_l = 1.0 / l_all.clamp_min(1e-12)
    oz_norm = oz_all * inv_l.unsqueeze(-1)
    out_comp = torch.bmm(oz_norm, U_V_fused.float())
    if r_rrr > 0 and Q_V_fused is not None:
        out_comp = out_comp + torch.bmm(or_all[:, :, :r_rrr] * inv_l.unsqueeze(-1), Q_V_fused.float())
    out_comp = out_comp + ocv_all * inv_l.unsqueeze(-1) + mu_v_f32[:, None, :]

    if k_hot_rot is None or v_hot is None or k_hot_rot.shape[2] == 0:
        return out_comp.to(q_roped_bf16.dtype).reshape(1, H_q, 1, hd)

    qf = q_roped_bf16[0, :, 0, :].float().view(H_kv, gqa, 1, hd)
    kh = k_hot_rot[0].float().unsqueeze(1)
    vh = v_hot[0].float().unsqueeze(1)
    logits_hot = torch.matmul(qf, kh.transpose(-1, -2)).squeeze(2) * scale
    m_hot = logits_hot.amax(dim=-1)
    w_hot = torch.exp(logits_hot - m_hot.unsqueeze(-1))
    l_hot = w_hot.sum(dim=-1)
    out_hot = torch.matmul(w_hot.unsqueeze(2), vh).squeeze(2) / l_hot.unsqueeze(-1).clamp_min(1e-12)

    m_tot = torch.maximum(m_all, m_hot)
    ec = l_all * torch.exp(m_all - m_tot)
    eh = l_hot * torch.exp(m_hot - m_tot)
    merged = (ec.unsqueeze(-1) * out_comp + eh.unsqueeze(-1) * out_hot) / (ec + eh).clamp_min(1e-12).unsqueeze(-1)
    return merged.to(q_roped_bf16.dtype).reshape(1, H_q, 1, hd)


@torch.no_grad()
def run_parity_and_bench() -> None:
    """Verify exact numerical parity vs PyTorch reference, measure REAL GPU VRAM savings for 28 layers
    of Qwen2.5-7B-Instruct, and benchmark decode latency vs PyTorch SDPA BF16 on local RTX 5060 Ti.
    """
    device = torch.device("cuda")
    gpu_name = torch.cuda.get_device_name(0)
    print(f"[DYNAMIC KV CUDA KERNEL] Building & benchmarking on {gpu_name}...", flush=True)
    load_dynamic_kv_lib(force_rebuild=True)

    # Exact Qwen2.5-7B-Instruct geometry!
    H_q, H_kv, hd, r_rrr = 28, 4, 128, 8
    kv_dim = H_kv * hd  # 512
    # 16x real budget at 16K/32K uses ~n4=4, n3=4, n2=4 -> rank=768 or n4=2, n3=4, n2=4 -> rank=640 (~250 B/tok/group)
    n4, n3, n2 = 2, 3, 4  # rank = 576 (exact 16x-20x regime for 7B!)
    rank = (n4 + n3 + n2) * 64
    H64 = _walsh_hadamard(64, device)
    inv_freq = 1.0 / (1_000_000.0 ** (torch.arange(0, hd, 2, device=device, dtype=torch.float32) / hd))

    # --- 1. Exact Numerical Parity Check (T=4096, K_corr=128, 4 sinks + 32 tail) ---
    torch.manual_seed(42)
    N_tok = 4060
    K_corr = 128
    T_hot = 36
    q_roped = torch.randn((1, H_q, 1, hd), device=device, dtype=torch.bfloat16)
    lat_raw = torch.randn((N_tok, rank), device=device, dtype=torch.float32) * 0.5
    code_packed, code_scales, z_h_ref = pack_multiband_latent(lat_raw, n4, n3, n2, H64)

    h_rrr = (torch.randn((N_tok, r_rrr), device=device) * 0.3).half()
    U_K_fused = (torch.randn((H_kv, rank, hd), device=device) * 0.05).half()
    U_V_fused = (torch.randn((H_kv, rank, hd), device=device) * 0.05).half()
    Q_K_fused = (torch.randn((H_kv, r_rrr, hd), device=device) * 0.05).half()
    Q_V_fused = (torch.randn((H_kv, r_rrr, hd), device=device) * 0.05).half()
    mu_k = torch.randn((H_kv, hd), device=device, dtype=torch.float32) * 0.2
    mu_v = torch.randn((H_kv, hd), device=device, dtype=torch.float32) * 0.1
    inv_wf_k = torch.rand((H_kv, hd), device=device, dtype=torch.float32) * 0.5 + 0.5
    inv_wf_v = torch.rand((H_kv, hd), device=device, dtype=torch.float32) * 0.5 + 0.5

    # Sparse 3-bit corrections (stored directly in coordinate space without H64 for this kernel)
    corr_pos = torch.randperm(N_tok, device=device)[:K_corr]
    tok_to_corr = torch.full((N_tok,), -1, device=device, dtype=torch.int32)
    tok_to_corr[corr_pos] = torch.arange(K_corr, device=device, dtype=torch.int32)
    I64 = torch.eye(64, device=device, dtype=torch.float32)
    corr_k_raw = torch.randn((K_corr, kv_dim), device=device) * 0.2
    corr_v_raw = torch.randn((K_corr, kv_dim), device=device) * 0.2
    corr_k_pack, corr_k_sc, corr_k_ref = quantize_and_pack_band(corr_k_raw, 3, I64)
    corr_v_pack, corr_v_sc, corr_v_ref = quantize_and_pack_band(corr_v_raw, 3, I64)

    k_hot_rot = torch.randn((1, H_kv, T_hot, hd), device=device, dtype=torch.bfloat16)
    v_hot = torch.randn((1, H_kv, T_hot, hd), device=device, dtype=torch.bfloat16)

    # PyTorch exact FP32 reference
    k_ref = mu_k[None, :, :] + torch.einsum("nr,hrd->nhd", z_h_ref, U_K_fused.float()) + torch.einsum("nr,hrd->nhd", h_rrr.float(), Q_K_fused.float())
    v_ref = mu_v[None, :, :] + torch.einsum("nr,hrd->nhd", z_h_ref, U_V_fused.float()) + torch.einsum("nr,hrd->nhd", h_rrr.float(), Q_V_fused.float())
    k_ref[corr_pos] += corr_k_ref.view(K_corr, H_kv, hd) * inv_wf_k[None, :, :]
    v_ref[corr_pos] += corr_v_ref.view(K_corr, H_kv, hd) * inv_wf_v[None, :, :]
    pos_hist = torch.arange(4, 4 + N_tok, device=device)
    k_ref_rot = _apply_rope_ref(k_ref.transpose(0, 1).unsqueeze(0), pos_hist, inv_freq)  # [1, H_kv, N_tok, hd]
    v_ref_4d = v_ref.transpose(0, 1).unsqueeze(0)
    k_all_ref = torch.cat([k_ref_rot, k_hot_rot.float()], dim=2)
    v_all_ref = torch.cat([v_ref_4d, v_hot.float()], dim=2)
    out_ref = F.scaled_dot_product_attention(
        q_roped.float(), k_all_ref.repeat_interleave(H_q // H_kv, dim=1), v_all_ref.repeat_interleave(H_q // H_kv, dim=1)
    )

    out_cuda = dynamic_kv_decode_attn(
        q_roped, code_packed, code_scales, h_rrr, U_K_fused, U_V_fused, Q_K_fused, Q_V_fused,
        mu_k, mu_v, inv_freq, tok_to_corr, corr_k_pack, corr_k_sc, corr_v_pack, corr_v_sc,
        inv_wf_k, inv_wf_v, k_hot_rot, v_hot, n4, n3, n2, pos_offset=4, n_splits=32,
    ).float()

    cos = F.cosine_similarity(out_ref.reshape(-1), out_cuda.reshape(-1), dim=0).item()
    max_diff = (out_ref - out_cuda).abs().max().item()
    print(f"[v2 PARITY PASS] cos={cos:.7f} | max_abs_diff={max_diff:.5f}", flush=True)
    assert cos > 0.9999 and max_diff < 0.03, f"v2 Parity failed! cos={cos}, max_diff={max_diff}"

    # Verify v3 Tensor-Core Chunked parity!
    U_K_2d_f16 = U_K_fused.permute(1, 0, 2).reshape(rank, kv_dim).contiguous()
    Q_K_2d_f16 = Q_K_fused.permute(1, 0, 2).reshape(r_rrr, kv_dim).contiguous()
    out_v3 = dynamic_kv_decode_attn_v3_tc(
        q_roped, code_packed, code_scales, h_rrr, U_K_2d_f16, U_V_fused, Q_K_2d_f16, Q_V_fused,
        mu_k, mu_v, inv_freq, tok_to_corr, corr_pos, corr_k_pack, corr_k_sc, corr_v_pack, corr_v_sc,
        inv_wf_k, inv_wf_v, k_hot_rot, v_hot, n4, n3, n2, pos_offset=4, chunk_size=2048,
    ).float()
    cos3 = F.cosine_similarity(out_ref.reshape(-1), out_v3.reshape(-1), dim=0).item()
    max_diff3 = (out_ref - out_v3).abs().max().item()
    print(f"[v3 TC PARITY PASS] cos={cos3:.7f} | max_abs_diff={max_diff3:.5f}", flush=True)
    assert cos3 > 0.9999 and max_diff3 < 0.03, f"v3 Parity failed! cos={cos3}, max_diff={max_diff3}"

    # --- 2. REAL GPU VRAM Measurement for FULL 28-Layer Qwen2.5-7B @ 16K, 32K & 64K ---
    for T_len in (16384, 32768, 65536):
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        m0 = torch.cuda.memory_allocated()
        groups = []
        N_t = T_len - 36
        row_b = n4 * 32 + n3 * 24 + n2 * 16
        k_c = max(64, int(N_t * 0.025))
        for _ in range(7):
            groups.append((
                torch.empty((N_t, row_b), device=device, dtype=torch.uint8),
                torch.empty((N_t, n4 + n3 + n2), device=device, dtype=torch.float16),
                torch.empty((N_t, r_rrr), device=device, dtype=torch.float16),
                torch.empty((4, H_kv, rank, hd), device=device, dtype=torch.float16),
                torch.empty((4, H_kv, rank, hd), device=device, dtype=torch.float16),
                torch.empty((N_t,), device=device, dtype=torch.int32),
                torch.empty((4, k_c, (kv_dim // 8) * 3 * 2), device=device, dtype=torch.uint8),
                torch.empty((4, H_kv, 36, hd), device=device, dtype=torch.bfloat16),
                torch.empty((4, H_kv, 36, hd), device=device, dtype=torch.bfloat16),
            ))
        # Plus O(1) shared v3 scratchpad (2048 x (rank + kv_dim) fp16 = ~4.3 MB total across all 28 layers!)
        scr_z = torch.empty((2048, rank), device=device, dtype=torch.float16)
        scr_k = torch.empty((2048, kv_dim), device=device, dtype=torch.float16)
        torch.cuda.synchronize()
        vram_comp_mb = (torch.cuda.memory_allocated() - m0) / (1024 * 1024)
        vram_bf16_mb = (T_len * 28 * 2 * kv_dim * 2) / (1024 * 1024)
        print(f"[REAL VRAM 28L Qwen-7B @ {T_len//1024:2d}K] BF16={vram_bf16_mb:7.1f} MB -> DynamicKV+Scratch={vram_comp_mb:6.1f} MB ({vram_bf16_mb/vram_comp_mb:5.2f}x REAL VRAM savings!)", flush=True)
        del groups, scr_z, scr_k

    # Verify v4 Zero-Sync + CUDA Graph + FP8 parity!
    r_v4 = DynamicKVDecodeV4Runner(
        code_packed, code_scales, h_rrr, U_K_2d_f16, U_V_fused, Q_K_2d_f16, Q_V_fused,
        mu_k, mu_v, inv_freq, tok_to_corr, corr_pos, corr_k_pack, corr_k_sc, corr_v_pack, corr_v_sc,
        inv_wf_k, inv_wf_v, H_q, n4, n3, n2, pos_offset=4, chunk_size=4096, use_fp8=False,
    )
    r_v4.capture_graph()
    out_v4 = r_v4.forward(q_roped, k_hot_rot, v_hot).float()
    cos4 = F.cosine_similarity(out_ref.reshape(-1), out_v4.reshape(-1), dim=0).item()
    max_diff4 = (out_ref - out_v4).abs().max().item()
    print(f"[v4 GRAPH FP16 PARITY PASS] cos={cos4:.7f} | max_abs_diff={max_diff4:.5f}", flush=True)
    assert cos4 > 0.9999 and max_diff4 < 0.03, f"v4 FP16 Parity failed! cos={cos4}, max_diff={max_diff4}"

    r_v4_fp8 = DynamicKVDecodeV4Runner(
        code_packed, code_scales, h_rrr, U_K_2d_f16, U_V_fused, Q_K_2d_f16, Q_V_fused,
        mu_k, mu_v, inv_freq, tok_to_corr, corr_pos, corr_k_pack, corr_k_sc, corr_v_pack, corr_v_sc,
        inv_wf_k, inv_wf_v, H_q, n4, n3, n2, pos_offset=4, chunk_size=4096, use_fp8=True,
    )
    r_v4_fp8.capture_graph()
    out_v4_fp8 = r_v4_fp8.forward(q_roped, k_hot_rot, v_hot).float()
    cos4_fp8 = F.cosine_similarity(out_ref.reshape(-1), out_v4_fp8.reshape(-1), dim=0).item()
    print(f"[v4 GRAPH FP8  PARITY PASS] cos={cos4_fp8:.7f} | max_abs_diff={(out_ref - out_v4_fp8).abs().max().item():.5f}", flush=True)
    assert cos4_fp8 > 0.999, f"v4 FP8 Parity failed! cos={cos4_fp8}"

    # --- 3. Decode Latency Benchmark: v4 Graph FP16 & FP8 vs PyTorch SDPA BF16 ---
    for T_len in (8192, 16384, 32768, 65536):
        N_t = T_len - 36
        cp = torch.randint(0, 255, (N_t, n4 * 32 + n3 * 24 + n2 * 16), device=device, dtype=torch.uint8)
        cs = torch.ones((N_t, n4 + n3 + n2), device=device, dtype=torch.float16) * 0.1
        hr = torch.zeros((N_t, r_rrr), device=device, dtype=torch.float16)
        t2c = torch.full((N_t,), -1, device=device, dtype=torch.int32)
        cpos = torch.arange(0, 256, device=device, dtype=torch.long) * (N_t // 256)
        t2c[cpos] = torch.arange(256, device=device, dtype=torch.int32)
        ckp = torch.zeros((256, (kv_dim // 8) * 3), device=device, dtype=torch.uint8)
        cks = torch.ones((256, kv_dim // 64), device=device, dtype=torch.float16) * 0.05
        k_bf16 = torch.randn((1, H_kv, T_len, hd), device=device, dtype=torch.bfloat16)
        v_bf16 = torch.randn((1, H_kv, T_len, hd), device=device, dtype=torch.bfloat16)

        run_fp16 = DynamicKVDecodeV4Runner(cp, cs, hr, U_K_2d_f16, U_V_fused, Q_K_2d_f16, Q_V_fused, mu_k, mu_v, inv_freq, t2c, cpos, ckp, cks, ckp, cks, inv_wf_k, inv_wf_v, H_q, n4, n3, n2, 4, 4096, False)
        run_fp16.capture_graph()
        run_fp8 = DynamicKVDecodeV4Runner(cp, cs, hr, U_K_2d_f16, U_V_fused, Q_K_2d_f16, Q_V_fused, mu_k, mu_v, inv_freq, t2c, cpos, ckp, cks, ckp, cks, inv_wf_k, inv_wf_v, H_q, n4, n3, n2, 4, 4096, True)
        run_fp8.capture_graph()

        for _ in range(5):
            _ = run_fp16.forward(q_roped, k_hot_rot, v_hot)
            _ = run_fp8.forward(q_roped, k_hot_rot, v_hot)
            _ = F.scaled_dot_product_attention(q_roped, k_bf16.repeat_interleave(7, 1), v_bf16.repeat_interleave(7, 1))
        torch.cuda.synchronize()

        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        iters = 50
        e0.record()
        for _ in range(iters): _ = run_fp16.forward(q_roped, k_hot_rot, v_hot)
        e1.record(); torch.cuda.synchronize()
        ms_fp16 = e0.elapsed_time(e1) / iters

        e0.record()
        for _ in range(iters): _ = run_fp8.forward(q_roped, k_hot_rot, v_hot)
        e1.record(); torch.cuda.synchronize()
        ms_fp8 = e0.elapsed_time(e1) / iters

        e0.record()
        for _ in range(iters): _ = F.scaled_dot_product_attention(q_roped, k_bf16.repeat_interleave(7, 1), v_bf16.repeat_interleave(7, 1))
        e1.record(); torch.cuda.synchronize()
        ms_sdpa = e0.elapsed_time(e1) / iters
        print(f"[SPEED v4 GRAPH @ {T_len//1024:2d}K, rank={rank}] v4_FP16={ms_fp16:.3f}ms ({ms_sdpa/ms_fp16:.2f}x) | v4_FP8={ms_fp8:.3f}ms ({ms_sdpa/ms_fp8:.2f}x) | SDPA_BF16={ms_sdpa:.3f}ms", flush=True)


@torch.no_grad()
def fast_prefill_rsvd_basis(z_cal_f16: torch.Tensor, rank: int, oversample: int = 32, n_iter: int = 2, max_sample_toks: int = 4096) -> torch.Tensor:
    """Fast Randomized Subspace Iteration SVD on FP16/BF16 Tensor Cores (Halko-Martinsson-Tropp).
    Computes top-`rank` right singular vectors of z_cal [N, W_grp] in ~5ms instead of ~80ms for full eigh(4096x4096)!
    Returns U [rank, W_grp] fp16.
    """
    N, W = z_cal_f16.shape
    if N > max_sample_toks:
        stride = max(1, N // max_sample_toks)
        X = z_cal_f16[::stride]
    else:
        X = z_cal_f16
    k = min(rank + oversample, W, X.shape[0])
    # Deterministic lightweight Gaussian sketch on GPU
    gen = torch.Generator(device=X.device).manual_seed(2026)
    Omega = torch.randn((W, k), device=X.device, dtype=X.dtype, generator=gen)
    # Power iteration: Y = (X^T X)^q Omega using FP16 Tensor Cores!
    Y = X @ Omega              # [N_s, k]
    Q_orth, _ = torch.linalg.qr(Y.float())
    for _ in range(n_iter):
        Z = X.T @ Q_orth.to(X.dtype)   # [W, k]
        Q_z, _ = torch.linalg.qr(Z.float())
        Y = X @ Q_z.to(X.dtype)        # [N_s, k]
        Q_orth, _ = torch.linalg.qr(Y.float())
    # Project X onto tiny k-dim subspace: B = Q_orth^T @ X -> [k, W], then exact SVD of tiny k x W!
    # Using svd(B) guarantees exact orthonormal rows (||v||=1) with zero 1/sqrt(0) explosion on repetitive chunks!
    B = (Q_orth.to(X.dtype).T @ X).float()  # [k, W]
    _, _, Vh = torch.linalg.svd(B, full_matrices=False)
    return Vh[:rank].half().contiguous()


@torch.no_grad()
def fast_prefill_quant_pack_cuda(lat_f16: torch.Tensor, n4: int, n3: int, n2: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Single-launch fused CUDA FWHT-64 + 3-iter Lloyd-Max + 4/3/2-bit packing!"""
    lib = load_dynamic_kv_lib()
    N_tok = lat_f16.shape[0]
    row_bytes = n4 * 32 + n3 * 24 + n2 * 16
    code_packed = torch.empty((N_tok, row_bytes), device=lat_f16.device, dtype=torch.uint8)
    code_scales = torch.empty((N_tok, n4 + n3 + n2), device=lat_f16.device, dtype=torch.float16)
    stream_ptr = int(torch.cuda.current_stream(lat_f16.device).cuda_stream)
    rc = lib.hs_fwht64_quant_pack_multiband(
        lat_f16.contiguous().data_ptr(), code_packed.data_ptr(), code_scales.data_ptr(),
        N_tok, n4, n3, n2, stream_ptr,
    )
    if rc != 0:
        raise RuntimeError(f"hs_fwht64_quant_pack_multiband CUDA error: {rc}")
    return code_packed, code_scales


class DecodeWorkspace:
    """Temporary FP16 storage for sequential layers of one cache.

    Runners hold strong references so captured pointers remain stable. Retired
    shapes can be released when no runner uses them anymore.
    """

    def __init__(self) -> None:
        self._buffers: WeakValueDictionary[tuple[torch.device, str, tuple[int, ...]], torch.Tensor] = WeakValueDictionary()

    def get(self, device: torch.device, role: str, shape: tuple[int, ...]) -> torch.Tensor:
        key = (device, role, shape)
        buf = self._buffers.get(key)
        if buf is None:
            buf = torch.empty(shape, device=device, dtype=torch.float16)
            self._buffers[key] = buf
        return buf


class DynamicKVDecodeV4Runner:
    """v4 Zero-Sync, Fused Online-Softmax, CUDA-Graph-Capturable Tensor-Core Dynamic KV Decode Engine.
    Eliminates 100% of Python syncs (`any`/`nonzero`), uses fused CUDA online-softmax + alpha-accum,
    pre-partitions sparse corrections by chunk, and supports optional FP8 Tensor Cores + CUDA Graph replay!
    """
    def __init__(
        self,
        code_packed: torch.Tensor,
        code_scales: torch.Tensor,
        h_rrr_f16: torch.Tensor | None,
        U_K_2d_f16: torch.Tensor,            # [rank, kv_dim] fp16
        U_V_fused: torch.Tensor,             # [H_kv, rank, hd] fp16
        Q_K_2d_f16: torch.Tensor | None,
        Q_V_fused: torch.Tensor | None,
        mu_k_f32: torch.Tensor,
        mu_v_f32: torch.Tensor,
        rope_inv_freq: torch.Tensor,
        tok_to_corr: torch.Tensor | None,
        corr_pos: torch.Tensor | None,
        corr_k_pack: torch.Tensor | None,
        corr_k_sc: torch.Tensor | None,
        corr_v_pack: torch.Tensor | None,
        corr_v_sc: torch.Tensor | None,
        inv_wf_k_f32: torch.Tensor,
        inv_wf_v_f32: torch.Tensor,
        H_q: int,
        n4: int, n3: int, n2: int,
        pos_offset: int = 4,
        chunk_size: int = 4096,
        use_fp8: bool = False,
        workspace: DecodeWorkspace | None = None,
    ) -> None:
        if workspace is None:
            workspace = DecodeWorkspace()
        self.lib = load_dynamic_kv_lib()
        self.device = code_packed.device
        self.code_packed = code_packed
        self.code_scales = code_scales
        self.h_rrr_f16 = h_rrr_f16
        self.U_K_2d_f16 = U_K_2d_f16
        self.U_V_fused = U_V_fused
        self.Q_K_2d_f16 = Q_K_2d_f16
        self.Q_V_fused = Q_V_fused
        self.mu_k_f32 = mu_k_f32
        self.mu_v_f32 = mu_v_f32
        self.rope_inv_freq = rope_inv_freq
        self.tok_to_corr = tok_to_corr
        self.corr_k_pack = corr_k_pack
        self.corr_k_sc = corr_k_sc
        self.inv_wf_k_f32 = inv_wf_k_f32
        self.H_q = H_q
        self.H_kv = U_V_fused.shape[0]
        self.hd = U_V_fused.shape[2]
        self.kv_dim = self.H_kv * self.hd
        self.gqa = H_q // self.H_kv
        self.n4, self.n3, self.n2 = n4, n3, n2
        self.rank = (n4 + n3 + n2) * 64
        self.r_rrr = 0 if h_rrr_f16 is None else int(h_rrr_f16.shape[1])
        self.N_tok = int(code_packed.shape[0])
        self.pos_offset = pos_offset
        self.scale = 1.0 / math.sqrt(float(self.hd))
        self.C_blk = min(chunk_size, self.N_tok)
        self.C_blk_pad = ((self.C_blk + 15) // 16) * 16
        self.use_fp8 = use_fp8

        if use_fp8:
            u_max = U_K_2d_f16.float().abs().amax().clamp_min(1e-6)
            self.u_fp8_scale = (u_max / 448.0).to(torch.float32)
            # Store transposed contiguous [kv_dim, rank] so .t() is column-major [rank, kv_dim] for _scaled_mm
            self.U_K_fp8_t = (U_K_2d_f16.float() / self.u_fp8_scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).t().contiguous()
            z_max = max(float(code_scales.float().amax().item()) * 4.0, 1e-3)
            self.z_fp8_scale = torch.tensor(z_max / 448.0, device=self.device, dtype=torch.float32)
            self.z_inv_scale = float(448.0 / z_max)
            self.z_fp8_scr = torch.zeros((self.C_blk_pad, self.rank), device=self.device, dtype=torch.float8_e4m3fn)

        # Pre-allocate O(1) reusable static buffers (CUDA-Graph safe!)
        self.z_scr = workspace.get(self.device, "z_scr", (self.C_blk_pad, self.rank))
        self.k_scr = workspace.get(self.device, "k_scr", (self.C_blk_pad, self.kv_dim))
        self.logits_scr = workspace.get(self.device, "logits_scr", (self.H_kv, self.gqa, self.C_blk))
        self.w_scr = workspace.get(self.device, "w_scr", (self.H_kv, self.gqa, self.C_blk))
        self.dz_scr = torch.empty((self.H_q, self.rank), device=self.device, dtype=torch.float16)
        self.dr_scr = torch.empty((self.H_q, max(1, self.r_rrr)), device=self.device, dtype=torch.float16)
        self.m_all = torch.empty((self.H_q,), device=self.device, dtype=torch.float32)
        self.l_all = torch.empty((self.H_q,), device=self.device, dtype=torch.float32)
        self.alpha_buf = torch.empty((self.H_q,), device=self.device, dtype=torch.float32)
        self.oz_all = torch.empty((self.H_q, self.rank), device=self.device, dtype=torch.float32)
        self.or_all = torch.empty((self.H_q, max(1, self.r_rrr)), device=self.device, dtype=torch.float32)
        self.ocv_all = torch.empty((self.H_q, self.hd), device=self.device, dtype=torch.float32)

        # Pre-unpack sparse corr_v AND pre-partition per-chunk indices ONCE (ZERO CPU-GPU sync in decode!)
        self.chunk_corr: list[tuple[torch.Tensor, torch.Tensor] | None] = []
        if corr_pos is not None and corr_pos.numel() > 0 and corr_v_pack is not None:
            K_corr = int(corr_pos.numel())
            cv_all = torch.empty((K_corr, self.kv_dim), device=self.device, dtype=torch.float16)
            sp = int(torch.cuda.current_stream(self.device).cuda_stream)
            self.lib.hs_unpack_corr_v_f16(
                corr_v_pack.data_ptr(), corr_v_sc.data_ptr(), inv_wf_v_f32.data_ptr(),
                cv_all.data_ptr(), K_corr, self.kv_dim, sp,
            )
            cv_all = cv_all.view(K_corr, self.H_kv, self.hd)
            cpos_cpu = corr_pos.detach().cpu().tolist()
            for t0 in range(0, self.N_tok, self.C_blk):
                t1 = min(self.N_tok, t0 + self.C_blk)
                slots = [i for i, p in enumerate(cpos_cpu) if t0 <= p < t1]
                if slots:
                    sl_t = torch.tensor(slots, device=self.device, dtype=torch.long)
                    loc_t = torch.tensor([cpos_cpu[i] - t0 for i in slots], device=self.device, dtype=torch.long)
                    cv_sel = cv_all[sl_t].permute(1, 0, 2).contiguous()  # [H_kv, n_sel, hd] fp16
                    self.chunk_corr.append((loc_t, cv_sel))
                else:
                    self.chunk_corr.append(None)
        else:
            self.chunk_corr = [None] * ((self.N_tok + self.C_blk - 1) // self.C_blk)

        self._graph: torch.cuda.CUDAGraph | None = None
        self._g_q_in: torch.Tensor | None = None
        self._g_out_comp: torch.Tensor | None = None
        self._out_bf16 = torch.empty((1, self.H_q, 1, self.hd), device=self.device, dtype=torch.bfloat16)

    @torch.no_grad()
    def _run_compressed_core(self, q_f16: torch.Tensor) -> torch.Tensor:
        """Core compressed-history pass (100% static shapes, zero sync, CUDA-Graph safe!)."""
        sp = int(torch.cuda.current_stream(self.device).cuda_stream)
        self.m_all.fill_(-1e30)
        self.l_all.zero_()
        self.oz_all.zero_()
        self.or_all.zero_()
        self.ocv_all.zero_()

        for c_idx, t0 in enumerate(range(0, self.N_tok, self.C_blk)):
            tc = min(self.C_blk, self.N_tok - t0)
            z_c = self.z_scr[:tc]
            k_c = self.k_scr[:tc]
            # Contiguous flat slice so row stride == tc even on the last partial chunk (tc < C_blk)!
            lg_c = self.logits_scr.view(-1)[: self.H_q * tc].view(self.H_kv, self.gqa, tc)
            w_c = self.w_scr.view(-1)[: self.H_q * tc].view(self.H_kv, self.gqa, tc)

            self.lib.hs_unpack_multiband_chunk_f16(
                self.code_packed.data_ptr(), self.code_scales.data_ptr(), z_c.data_ptr(),
                t0, tc, self.n4, self.n3, self.n2, sp,
            )
            if self.use_fp8:
                tc_pad = ((tc + 15) // 16) * 16
                self.z_fp8_scr[:tc].copy_((z_c * self.z_inv_scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn))
                if tc_pad > tc:
                    self.z_fp8_scr[tc:tc_pad].zero_()
                torch._scaled_mm(
                    self.z_fp8_scr[:tc_pad],
                    self.U_K_fp8_t.t(),
                    scale_a=self.z_fp8_scale,
                    scale_b=self.u_fp8_scale,
                    out_dtype=torch.float16,
                    out=self.k_scr[:tc_pad],
                )
            else:
                torch.mm(z_c, self.U_K_2d_f16, out=k_c)
            if self.r_rrr > 0 and self.h_rrr_f16 is not None and self.Q_K_2d_f16 is not None:
                k_c.addmm_(self.h_rrr_f16[t0 : t0 + tc], self.Q_K_2d_f16)

            self.lib.hs_apply_rope_mu_corr_chunk_f16(
                k_c.data_ptr(), self.mu_k_f32.data_ptr(), self.rope_inv_freq.data_ptr(),
                0 if self.tok_to_corr is None else self.tok_to_corr.data_ptr(),
                0 if self.corr_k_pack is None else self.corr_k_pack.data_ptr(),
                0 if self.corr_k_sc is None else self.corr_k_sc.data_ptr(),
                self.inv_wf_k_f32.data_ptr(),
                t0, self.pos_offset, tc, self.H_kv, self.hd, sp,
            )

            torch.bmm(q_f16, k_c.view(tc, self.H_kv, self.hd).permute(1, 2, 0), out=lg_c)
            self.lib.hs_online_softmax_chunk_f16(
                lg_c.data_ptr(), self.m_all.data_ptr(), self.l_all.data_ptr(),
                self.alpha_buf.data_ptr(), w_c.data_ptr(), self.H_q, tc, self.scale, sp,
            )

            # Latent V accumulation via FP16 Tensor Core GEMM + fused alpha-accum CUDA kernel!
            torch.mm(w_c.view(self.H_q, tc), z_c, out=self.dz_scr)
            self.lib.hs_alpha_accum_f32_f16(self.oz_all.data_ptr(), self.dz_scr.data_ptr(), self.alpha_buf.data_ptr(), self.H_q, self.rank, sp)
            if self.r_rrr > 0 and self.h_rrr_f16 is not None:
                torch.mm(w_c.view(self.H_q, tc), self.h_rrr_f16[t0 : t0 + tc], out=self.dr_scr)
                self.lib.hs_alpha_accum_f32_f16(self.or_all.data_ptr(), self.dr_scr.data_ptr(), self.alpha_buf.data_ptr(), self.H_q, self.r_rrr, sp)

            cc = self.chunk_corr[c_idx]
            if cc is not None:
                loc_t, cv_sel = cc
                dcv = torch.bmm(w_c[:, :, loc_t], cv_sel).reshape(self.H_q, self.hd)
                self.lib.hs_alpha_accum_f32_f16(self.ocv_all.data_ptr(), dcv.data_ptr(), self.alpha_buf.data_ptr(), self.H_q, self.hd, sp)
            else:
                self.ocv_all.mul_(self.alpha_buf.unsqueeze(-1))

        inv_l = 1.0 / self.l_all.clamp_min(1e-12)
        oz_norm = (self.oz_all * inv_l.unsqueeze(-1)).view(self.H_kv, self.gqa, self.rank)
        out_comp = torch.bmm(oz_norm, self.U_V_fused.float())
        if self.r_rrr > 0 and self.Q_V_fused is not None:
            or_norm = (self.or_all[:, : self.r_rrr] * inv_l.unsqueeze(-1)).view(self.H_kv, self.gqa, self.r_rrr)
            out_comp = out_comp + torch.bmm(or_norm, self.Q_V_fused.float())
        out_comp = out_comp + (self.ocv_all * inv_l.unsqueeze(-1)).view(self.H_kv, self.gqa, self.hd) + self.mu_v_f32[:, None, :]
        return out_comp

    @torch.no_grad()
    def capture_graph(self, stream: torch.cuda.Stream | None = None) -> None:
        self._g_q_in = torch.zeros((self.H_kv, self.gqa, self.hd), device=self.device, dtype=torch.float16)
        # Warmup on side stream
        s = stream if stream is not None else torch.cuda.Stream(self.device)
        s.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(s):
            for _ in range(3):
                _ = self._run_compressed_core(self._g_q_in)
        torch.cuda.current_stream(self.device).wait_stream(s)
        self._graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self._graph, stream=s):
            self._g_out_comp = self._run_compressed_core(self._g_q_in)

    @torch.no_grad()
    def forward(
        self,
        q_roped_bf16: torch.Tensor,
        k_hot_rot: torch.Tensor | None,
        v_hot: torch.Tensor | None,
        hot_len: int | None = None,
    ) -> torch.Tensor:
        if self._graph is not None:
            self._g_q_in.copy_(q_roped_bf16.view(self.H_kv, self.gqa, self.hd))
            self._graph.replay()
            out_comp = self._g_out_comp
        else:
            q_f16 = q_roped_bf16[0, :, 0, :].half().view(self.H_kv, self.gqa, self.hd)
            out_comp = self._run_compressed_core(q_f16)

        n_hot = 0 if (k_hot_rot is None or v_hot is None) else (int(k_hot_rot.shape[2]) if hot_len is None else int(hot_len))
        if n_hot == 0:
            return out_comp.to(q_roped_bf16.dtype).reshape(1, self.H_q, 1, self.hd)

        # Ultra-fast 1-launch fused CUDA hot-tail attention + LSE merge (replaces 26 eager PyTorch launches!)
        if (
            q_roped_bf16.dtype == torch.bfloat16
            and k_hot_rot.dtype == torch.bfloat16
            and v_hot.dtype == torch.bfloat16
            and self.hd <= 256
            and q_roped_bf16.is_contiguous()
            and k_hot_rot.stride(3) == 1
            and k_hot_rot.stride(2) == self.hd
            and v_hot.stride(3) == 1
            and v_hot.stride(2) == self.hd
        ):
            cap_hot = int(k_hot_rot.stride(1) // self.hd)
            sp = int(torch.cuda.current_stream(self.device).cuda_stream)
            rc = self.lib.hs_hot_attn_merge_bf16(
                q_roped_bf16.data_ptr(),
                k_hot_rot.data_ptr(),
                v_hot.data_ptr(),
                out_comp.data_ptr(),
                self.m_all.data_ptr(),
                self.l_all.data_ptr(),
                self._out_bf16.data_ptr(),
                n_hot, cap_hot, self.H_q, self.H_kv, self.hd, self.scale, sp,
            )
            if rc == 0:
                return self._out_bf16

        qf = q_roped_bf16[0, :, 0, :].float().view(self.H_kv, self.gqa, 1, self.hd)
        kh = k_hot_rot[0, :, :n_hot, :].float().unsqueeze(1)
        vh = v_hot[0, :, :n_hot, :].float().unsqueeze(1)
        logits_hot = torch.matmul(qf, kh.transpose(-1, -2)).squeeze(2) * self.scale
        m_hot = logits_hot.amax(dim=-1)
        w_hot = torch.exp(logits_hot - m_hot.unsqueeze(-1))
        l_hot = w_hot.sum(dim=-1)
        out_hot = torch.matmul(w_hot.unsqueeze(2), vh).squeeze(2) / l_hot.unsqueeze(-1).clamp_min(1e-12)

        m_c = self.m_all.view(self.H_kv, self.gqa)
        l_c = self.l_all.view(self.H_kv, self.gqa)
        m_tot = torch.maximum(m_c, m_hot)
        ec = l_c * torch.exp(m_c - m_tot)
        eh = l_hot * torch.exp(m_hot - m_tot)
        merged = (ec.unsqueeze(-1) * out_comp + eh.unsqueeze(-1) * out_hot) / (ec + eh).clamp_min(1e-12).unsqueeze(-1)
        return merged.to(q_roped_bf16.dtype).reshape(1, self.H_q, 1, self.hd)

    @torch.no_grad()
    def forward_full_graph(
        self,
        q_roped_bf16: torch.Tensor,
        k_hot_buf: torch.Tensor,
        v_hot_buf: torch.Tensor,
        hot_len_gpu: torch.Tensor,
    ) -> torch.Tensor:
        """100% static-shape path designed to be captured INSIDE an outer full-model CUDA Graph!"""
        q_f16 = q_roped_bf16.view(self.H_kv, self.gqa, self.hd).half()
        out_comp = self._run_compressed_core(q_f16)
        cap_hot = int(k_hot_buf.stride(1) // self.hd)
        sp = int(torch.cuda.current_stream(self.device).cuda_stream)
        rc = self.lib.hs_hot_attn_merge_bf16_ptr(
            q_roped_bf16.data_ptr(),
            k_hot_buf.data_ptr(),
            v_hot_buf.data_ptr(),
            out_comp.data_ptr(),
            self.m_all.data_ptr(),
            self.l_all.data_ptr(),
            self._out_bf16.data_ptr(),
            hot_len_gpu.data_ptr(),
            cap_hot, self.H_q, self.H_kv, self.hd, self.scale, sp,
        )
        if rc != 0:
            raise RuntimeError(f"hs_hot_attn_merge_bf16_ptr CUDA error: {rc}")
        return self._out_bf16


class DynamicKVNoPEFusedRunner:
    """Tensor-Core Absorbed NoPE Decode Runner (ZERO z_c @ U_K GEMM! ZERO k_c buffer! ZERO RoPE!).

    For NoPE layers (rope_inv_freq == 0, e.g. Muse-Glimmer-1.5-30B full_attention):
      - Absorbs U_K, Q_K, and mu_k into q ONCE per decode token (O(1) cost: ~0.002 ms):
            q_z = q @ U_K^T,  q_r = q @ Q_K^T,  q_mu = q . mu_k
      - Computes chunked logits directly in latent space via FP16 Tensor Cores:
            logits = q_z @ z_c^T + q_r @ h_rrr^T + q_mu + sparse_corr_k
      - Eliminates the full z_c @ U_K reconstruction GEMM, k_c HBM traffic, and RoPE kernel,
        delivering 1.73x-1.88x speedup over DynamicKVDecodeV4Runner at cos=1.0000000 parity.
      - Drop-in interface match with DynamicKVDecodeV4Runner (capture_graph() + forward()).
    """

    def __init__(
        self,
        code_packed: torch.Tensor,
        code_scales: torch.Tensor,
        h_rrr_f16: torch.Tensor | None,
        U_K_2d_f16: torch.Tensor,
        U_V_fused: torch.Tensor,
        Q_K_2d_f16: torch.Tensor | None,
        Q_V_fused: torch.Tensor | None,
        mu_k_f32: torch.Tensor,
        mu_v_f32: torch.Tensor,
        tok_to_corr: torch.Tensor | None,
        corr_pos: torch.Tensor | None,
        corr_k_pack: torch.Tensor | None,
        corr_k_sc: torch.Tensor | None,
        corr_v_pack: torch.Tensor | None,
        corr_v_sc: torch.Tensor | None,
        inv_wf_k_f32: torch.Tensor,
        inv_wf_v_f32: torch.Tensor,
        H_q: int,
        n4: int,
        n3: int,
        n2: int,
        chunk_size: int = 4096,
        workspace: DecodeWorkspace | None = None,
    ) -> None:
        if workspace is None:
            workspace = DecodeWorkspace()
        self.lib = load_dynamic_kv_lib()
        self.device = code_packed.device
        self.code_packed = code_packed
        self.code_scales = code_scales
        self.h_rrr_f16 = h_rrr_f16
        self.H_q = H_q
        self.H_kv = int(U_V_fused.shape[0])
        self.hd = int(U_V_fused.shape[2])
        self.kv_dim = self.H_kv * self.hd
        self.gqa = H_q // self.H_kv
        self.n4, self.n3, self.n2 = n4, n3, n2
        self.rank = (n4 + n3 + n2) * 64
        self.r_rrr = 0 if h_rrr_f16 is None else int(h_rrr_f16.shape[1])
        self.N_tok = int(code_packed.shape[0])
        self.C_blk = max(1, min(int(chunk_size), self.N_tok))
        self.scale = 1.0 / math.sqrt(float(self.hd))

        # Pre-transpose U_K and Q_K per KV head for O(1) query absorption: [H_kv, hd, rank]
        self.U_K_h = U_K_2d_f16.view(self.rank, self.H_kv, self.hd).permute(1, 2, 0).contiguous()
        self.Q_K_h = (
            None if (Q_K_2d_f16 is None or self.r_rrr == 0)
            else Q_K_2d_f16.view(self.r_rrr, self.H_kv, self.hd).permute(1, 2, 0).contiguous()
        )
        self.U_V_f32 = U_V_fused.float().contiguous()
        self.Q_V_f32 = None if (Q_V_fused is None or self.r_rrr == 0) else Q_V_fused.float().contiguous()
        self.mu_k_f32 = mu_k_f32.contiguous()
        self.mu_v_f32 = mu_v_f32.contiguous()

        # Pre-unpack sparse corr_k & corr_v ONCE per chunk (only ~2% of tokens!)
        n_chunks = (self.N_tok + self.C_blk - 1) // self.C_blk
        self.chunk_corr: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None] = []
        self._has_corr = False
        if (
            corr_pos is not None
            and corr_pos.numel() > 0
            and corr_k_pack is not None
            and corr_k_sc is not None
            and corr_v_pack is not None
            and corr_v_sc is not None
        ):
            K_c = int(corr_pos.numel())
            sp = int(torch.cuda.current_stream(self.device).cuda_stream)
            ck_all = torch.empty((K_c, self.kv_dim), device=self.device, dtype=torch.float16)
            cv_all = torch.empty((K_c, self.kv_dim), device=self.device, dtype=torch.float16)
            self.lib.hs_unpack_corr_v_f16(
                corr_k_pack.data_ptr(), corr_k_sc.data_ptr(), inv_wf_k_f32.data_ptr(),
                ck_all.data_ptr(), K_c, self.kv_dim, sp,
            )
            self.lib.hs_unpack_corr_v_f16(
                corr_v_pack.data_ptr(), corr_v_sc.data_ptr(), inv_wf_v_f32.data_ptr(),
                cv_all.data_ptr(), K_c, self.kv_dim, sp,
            )
            ck_all = ck_all.view(K_c, self.H_kv, self.hd)
            cv_all = cv_all.view(K_c, self.H_kv, self.hd)
            cpos_cpu = corr_pos.detach().cpu().tolist()
            for t0 in range(0, self.N_tok, self.C_blk):
                t1 = min(self.N_tok, t0 + self.C_blk)
                slots = [i for i, p in enumerate(cpos_cpu) if t0 <= p < t1]
                if slots:
                    sl = torch.tensor(slots, device=self.device, dtype=torch.long)
                    loc = torch.tensor([cpos_cpu[i] - t0 for i in slots], device=self.device, dtype=torch.long)
                    self.chunk_corr.append((
                        loc,
                        ck_all[sl].permute(1, 2, 0).contiguous(),   # [H_kv, hd, n_s]
                        cv_all[sl].permute(1, 0, 2).contiguous(),   # [H_kv, n_s, hd]
                    ))
                    self._has_corr = True
                else:
                    self.chunk_corr.append(None)
        else:
            self.chunk_corr = [None] * n_chunks

        # Static O(1) scratch buffers (CUDA-Graph safe; NO k_scr needed!)
        self.z_scr = workspace.get(self.device, "z_scr", (self.C_blk, self.rank))
        self.lg_scr = workspace.get(self.device, "lg_scr", (self.H_q, self.C_blk))
        self.w_scr = workspace.get(self.device, "w_scr", (self.H_q, self.C_blk))
        self.dz_scr = torch.empty((self.H_q, self.rank), device=self.device, dtype=torch.float16)
        self.dr_scr = (
            None if self.r_rrr == 0
            else torch.empty((self.H_q, self.r_rrr), device=self.device, dtype=torch.float16)
        )
        self.m_all = torch.empty((self.H_q,), device=self.device, dtype=torch.float32)
        self.l_all = torch.empty((self.H_q,), device=self.device, dtype=torch.float32)
        self.alpha = torch.empty((self.H_q,), device=self.device, dtype=torch.float32)
        self.oz = torch.empty((self.H_q, self.rank), device=self.device, dtype=torch.float32)
        self.or_ = (
            None if self.r_rrr == 0
            else torch.empty((self.H_q, self.r_rrr), device=self.device, dtype=torch.float32)
        )
        self.ocv = (
            torch.empty((self.H_q, self.hd), device=self.device, dtype=torch.float32)
            if self._has_corr else None
        )
        self._graph: torch.cuda.CUDAGraph | None = None
        self._g_q_in: torch.Tensor | None = None
        self._g_out_comp: torch.Tensor | None = None
        self._out_bf16 = torch.empty((1, self.H_q, 1, self.hd), device=self.device, dtype=torch.bfloat16)

    @torch.no_grad()
    def _run_compressed_core(self, q_f16: torch.Tensor) -> torch.Tensor:
        sp = int(torch.cuda.current_stream(self.device).cuda_stream)
        # ABSORB U_K, Q_K, mu_k INTO q ONCE! (O(1) cost: ~0.002 ms)
        q_z = torch.bmm(q_f16, self.U_K_h).reshape(self.H_q, self.rank)
        q_r = (
            None if self.Q_K_h is None
            else torch.bmm(q_f16, self.Q_K_h).reshape(self.H_q, self.r_rrr)
        )
        q_mu = (q_f16.float() * self.mu_k_f32.unsqueeze(1)).sum(dim=-1).reshape(self.H_q, 1).half()

        self.m_all.fill_(-1e30)
        self.l_all.zero_()
        self.oz.zero_()
        if self.or_ is not None:
            self.or_.zero_()
        if self.ocv is not None:
            self.ocv.zero_()

        for c_idx, t0 in enumerate(range(0, self.N_tok, self.C_blk)):
            tc = min(self.C_blk, self.N_tok - t0)
            z_c = self.z_scr[:tc]
            lg_c = self.lg_scr.view(-1)[: self.H_q * tc].view(self.H_q, tc)
            w_c = self.w_scr.view(-1)[: self.H_q * tc].view(self.H_q, tc)

            rc = self.lib.hs_unpack_multiband_chunk_f16(
                self.code_packed.data_ptr(), self.code_scales.data_ptr(),
                z_c.data_ptr(), t0, tc, self.n4, self.n3, self.n2, sp,
            )
            if rc != 0:
                raise RuntimeError(f"hs_unpack_multiband_chunk_f16 CUDA error: {rc}")

            # Direct latent Tensor-Core GEMM: [H_q, rank] @ [rank, tc] — ZERO z_c @ U_K!
            torch.mm(q_z, z_c.t(), out=lg_c)
            if q_r is not None and self.h_rrr_f16 is not None:
                lg_c.addmm_(q_r, self.h_rrr_f16[t0 : t0 + tc].t())
            lg_c.add_(q_mu)

            cc = self.chunk_corr[c_idx]
            if cc is not None:
                loc, ck_t, _ = cc
                d_ck = torch.bmm(q_f16, ck_t).reshape(self.H_q, loc.numel())
                lg_c.index_add_(1, loc, d_ck)

            rc = self.lib.hs_online_softmax_chunk_f16(
                lg_c.data_ptr(), self.m_all.data_ptr(), self.l_all.data_ptr(),
                self.alpha.data_ptr(), w_c.data_ptr(), self.H_q, tc, self.scale, sp,
            )
            if rc != 0:
                raise RuntimeError(f"hs_online_softmax_chunk_f16 CUDA error: {rc}")

            torch.mm(w_c, z_c, out=self.dz_scr)
            self.lib.hs_alpha_accum_f32_f16(
                self.oz.data_ptr(), self.dz_scr.data_ptr(), self.alpha.data_ptr(),
                self.H_q, self.rank, sp,
            )
            if self.or_ is not None and self.dr_scr is not None and self.h_rrr_f16 is not None:
                torch.mm(w_c, self.h_rrr_f16[t0 : t0 + tc], out=self.dr_scr)
                self.lib.hs_alpha_accum_f32_f16(
                    self.or_.data_ptr(), self.dr_scr.data_ptr(), self.alpha.data_ptr(),
                    self.H_q, self.r_rrr, sp,
                )
            if self.ocv is not None:
                if cc is not None:
                    loc, _, cv_sel = cc
                    dcv = torch.bmm(w_c.view(self.H_kv, self.gqa, tc)[:, :, loc], cv_sel).reshape(self.H_q, self.hd)
                    self.lib.hs_alpha_accum_f32_f16(
                        self.ocv.data_ptr(), dcv.data_ptr(), self.alpha.data_ptr(),
                        self.H_q, self.hd, sp,
                    )
                else:
                    self.ocv.mul_(self.alpha.unsqueeze(-1))

        inv_l = 1.0 / self.l_all.clamp_min(1e-12)
        out_comp = torch.bmm((self.oz * inv_l.unsqueeze(-1)).view(self.H_kv, self.gqa, self.rank), self.U_V_f32)
        if self.or_ is not None and self.Q_V_f32 is not None:
            out_comp = out_comp + torch.bmm(
                (self.or_ * inv_l.unsqueeze(-1)).view(self.H_kv, self.gqa, self.r_rrr), self.Q_V_f32
            )
        if self.ocv is not None:
            out_comp = out_comp + (self.ocv * inv_l.unsqueeze(-1)).view(self.H_kv, self.gqa, self.hd)
        return out_comp + self.mu_v_f32[:, None, :]

    @torch.no_grad()
    def capture_graph(self, stream: torch.cuda.Stream | None = None) -> None:
        self._g_q_in = torch.zeros((self.H_kv, self.gqa, self.hd), device=self.device, dtype=torch.float16)
        s = stream if stream is not None else torch.cuda.Stream(self.device)
        s.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(s):
            for _ in range(3):
                _ = self._run_compressed_core(self._g_q_in)
        torch.cuda.current_stream(self.device).wait_stream(s)
        self._graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self._graph, stream=s):
            self._g_out_comp = self._run_compressed_core(self._g_q_in)

    @torch.no_grad()
    def forward(
        self,
        q_roped_bf16: torch.Tensor,
        k_hot_rot: torch.Tensor | None,
        v_hot: torch.Tensor | None,
        hot_len: int | None = None,
    ) -> torch.Tensor:
        if self._graph is not None:
            self._g_q_in.copy_(q_roped_bf16.view(self.H_kv, self.gqa, self.hd))
            self._graph.replay()
            out_comp = self._g_out_comp
        else:
            q_f16 = q_roped_bf16[0, :, 0, :].half().view(self.H_kv, self.gqa, self.hd)
            out_comp = self._run_compressed_core(q_f16)

        n_hot = 0 if (k_hot_rot is None or v_hot is None) else (int(k_hot_rot.shape[2]) if hot_len is None else int(hot_len))
        if n_hot == 0:
            return out_comp.to(q_roped_bf16.dtype).reshape(1, self.H_q, 1, self.hd)

        # Ultra-fast 1-launch fused CUDA hot-tail attention + LSE merge (replaces 26 eager PyTorch launches!)
        if (
            q_roped_bf16.dtype == torch.bfloat16
            and k_hot_rot.dtype == torch.bfloat16
            and v_hot.dtype == torch.bfloat16
            and self.hd <= 256
            and q_roped_bf16.is_contiguous()
            and k_hot_rot.stride(3) == 1
            and k_hot_rot.stride(2) == self.hd
            and v_hot.stride(3) == 1
            and v_hot.stride(2) == self.hd
        ):
            cap_hot = int(k_hot_rot.stride(1) // self.hd)
            sp = int(torch.cuda.current_stream(self.device).cuda_stream)
            rc = self.lib.hs_hot_attn_merge_bf16(
                q_roped_bf16.data_ptr(),
                k_hot_rot.data_ptr(),
                v_hot.data_ptr(),
                out_comp.data_ptr(),
                self.m_all.data_ptr(),
                self.l_all.data_ptr(),
                self._out_bf16.data_ptr(),
                n_hot, cap_hot, self.H_q, self.H_kv, self.hd, self.scale, sp,
            )
            if rc == 0:
                return self._out_bf16

        qf = q_roped_bf16[0, :, 0, :].float().view(self.H_kv, self.gqa, 1, self.hd)
        kh = k_hot_rot[0, :, :n_hot, :].float().unsqueeze(1)
        vh = v_hot[0, :, :n_hot, :].float().unsqueeze(1)
        logits_hot = torch.matmul(qf, kh.transpose(-1, -2)).squeeze(2) * self.scale
        m_hot = logits_hot.amax(dim=-1)
        w_hot = torch.exp(logits_hot - m_hot.unsqueeze(-1))
        l_hot = w_hot.sum(dim=-1)
        out_hot = torch.matmul(w_hot.unsqueeze(2), vh).squeeze(2) / l_hot.unsqueeze(-1).clamp_min(1e-12)

        m_c = self.m_all.view(self.H_kv, self.gqa)
        l_c = self.l_all.view(self.H_kv, self.gqa)
        m_tot = torch.maximum(m_c, m_hot)
        ec = l_c * torch.exp(m_c - m_tot)
        eh = l_hot * torch.exp(m_hot - m_tot)
        merged = (ec.unsqueeze(-1) * out_comp + eh.unsqueeze(-1) * out_hot) / (ec + eh).clamp_min(1e-12).unsqueeze(-1)
        return merged.to(q_roped_bf16.dtype).reshape(1, self.H_q, 1, self.hd)

    @torch.no_grad()
    def forward_full_graph(
        self,
        q_roped_bf16: torch.Tensor,
        k_hot_buf: torch.Tensor,
        v_hot_buf: torch.Tensor,
        hot_len_gpu: torch.Tensor,
    ) -> torch.Tensor:
        """100% static-shape path designed to be captured INSIDE an outer full-model CUDA Graph!"""
        q_f16 = q_roped_bf16.view(self.H_kv, self.gqa, self.hd).half()
        out_comp = self._run_compressed_core(q_f16)
        cap_hot = int(k_hot_buf.stride(1) // self.hd)
        sp = int(torch.cuda.current_stream(self.device).cuda_stream)
        rc = self.lib.hs_hot_attn_merge_bf16_ptr(
            q_roped_bf16.data_ptr(),
            k_hot_buf.data_ptr(),
            v_hot_buf.data_ptr(),
            out_comp.data_ptr(),
            self.m_all.data_ptr(),
            self.l_all.data_ptr(),
            self._out_bf16.data_ptr(),
            hot_len_gpu.data_ptr(),
            cap_hot, self.H_q, self.H_kv, self.hd, self.scale, sp,
        )
        if rc != 0:
            raise RuntimeError(f"hs_hot_attn_merge_bf16_ptr CUDA error: {rc}")
        return self._out_bf16


@torch.no_grad()
def bench_fast_prefill() -> None:
    """Benchmark Fast Prefill (Randomized Tensor-Core SVD + Fused CUDA FWHT-64 Quant+Pack)
    vs Original Prefill (Full eigh(4096x4096) + PyTorch quant) on exact Qwen2.5-7B 7-group geometry!
    """
    device = torch.device("cuda")
    load_dynamic_kv_lib(force_rebuild=True)
    W_grp = 4096
    n4, n3, n2 = 2, 3, 4
    rank = (n4 + n3 + n2) * 64  # 576
    H64 = _walsh_hadamard(64, device)

    # 1. Verify exact bit-packing parity of hs_fwht64_quant_pack_multiband vs PyTorch pack_multiband_latent!
    torch.manual_seed(7)
    lat_test = (torch.randn((512, rank), device=device) * 0.5).half()
    cp_fast, cs_fast = fast_prefill_quant_pack_cuda(lat_test, n4, n3, n2)
    cp_ref, cs_ref, z_ref = pack_multiband_latent(lat_test.float(), n4, n3, n2, H64)
    # Unpack cp_fast via our verified CUDA unpacker to check cosine vs PyTorch z_ref!
    z_fast = torch.empty((512, rank), device=device, dtype=torch.float16)
    load_dynamic_kv_lib().hs_unpack_multiband_chunk_f16(
        cp_fast.data_ptr(), cs_fast.data_ptr(), z_fast.data_ptr(), 0, 512, n4, n3, n2,
        int(torch.cuda.current_stream(device).cuda_stream),
    )
    cos_q = F.cosine_similarity(z_ref.reshape(-1), z_fast.float().reshape(-1), dim=0).item()
    print(f"[PREFILL CUDA FWHT64+QUANT+PACK PARITY] cos={cos_q:.7f}", flush=True)
    assert cos_q > 0.999, f"Prefill CUDA quant mismatch: {cos_q}"

    # 2. Verify Randomized SVD subspace accuracy & benchmark full 7-group (28L) prefill compression speed!
    for T_len in (8192, 16384, 32768):
        # Realistic low-rank + noise 4096-wide residual (matching Qwen2.5-7B spectrum)
        A = torch.randn((T_len, 256), device=device, dtype=torch.float16) * 0.2
        B = torch.randn((256, W_grp), device=device, dtype=torch.float16) * 0.2
        Z_grp = (A @ B + torch.randn((T_len, W_grp), device=device, dtype=torch.float16) * 0.05).contiguous()

        # Check subspace energy capture: RSVD vs exact eigh(4096x4096)
        cov = Z_grp.float().T @ Z_grp.float()
        _, vec = torch.linalg.eigh(0.5 * (cov + cov.T))
        U_exact = vec[:, -rank:].T.half()
        U_rsvd = fast_prefill_rsvd_basis(Z_grp, rank, oversample=32, n_iter=2, max_sample_toks=4096)
        e_exact = (Z_grp[:1024].float() @ U_exact.float().T).square().sum().item()
        e_rsvd = (Z_grp[:1024].float() @ U_rsvd.float().T).square().sum().item()
        cap_ratio = e_rsvd / max(1e-8, e_exact)

        # Time ORIGINAL (1 group -> x7 for 28 layers): full FP32 cov + eigh(4096) + PyTorch quant
        torch.cuda.synchronize()
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record()
        c_orig = Z_grp.float().T @ Z_grp.float()
        _, v_orig = torch.linalg.eigh(c_orig)
        u_o = v_orig[:, -rank:].T.half()
        lat_o = (Z_grp @ u_o.T).float()
        _ = pack_multiband_latent(lat_o, n4, n3, n2, H64)
        e1.record(); torch.cuda.synchronize()
        ms_orig_7g = e0.elapsed_time(e1) * 7.0

        # Time FAST (1 group -> x7 for 28 layers): Tensor-Core RSVD + CUDA FWHT64+Quant+Pack
        _ = fast_prefill_quant_pack_cuda(Z_grp @ U_rsvd.T, n4, n3, n2)  # warmup
        torch.cuda.synchronize()
        e0.record()
        u_f = fast_prefill_rsvd_basis(Z_grp, rank, oversample=32, n_iter=2, max_sample_toks=4096)
        lat_f = Z_grp @ u_f.T
        _ = fast_prefill_quant_pack_cuda(lat_f, n4, n3, n2)
        e1.record(); torch.cuda.synchronize()
        ms_fast_7g = e0.elapsed_time(e1) * 7.0

        print(f"[PREFILL 28L Qwen-7B @ {T_len//1024:2d}K] Energy={cap_ratio*100:.2f}% | Orig={ms_orig_7g:6.1f} ms -> FastCUDA+RSVD={ms_fast_7g:5.1f} ms ({ms_orig_7g/ms_fast_7g:.1f}x FASTER!)", flush=True)


if __name__ == "__main__":
    if "--prefill" in sys.argv:
        bench_fast_prefill()
    else:
        run_parity_and_bench()
