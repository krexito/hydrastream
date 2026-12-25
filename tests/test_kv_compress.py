"""CPU unit tests for hydrastream.kv_compress (real packed INT4/FP8, exact RoPE roundtrip, W_hot graduation, save/load)."""
from __future__ import annotations

import tempfile
from pathlib import Path

import torch
import torch.nn as nn

from hydrastream.kv_compress import (
    HydraDenseKVCache,
    HydraKVCalibrator,
    HydraKVConfig,
    _apply_rope_halfsplit,
    calibrate_kv_compressor,
    pack_fp8_e4m3,
    pack_int4_g32,
    unpack_fp8_e4m3,
    unpack_int4_g32,
)


def _make_dummy_model(n_layers: int = 8, hidden: int = 128, n_q: int = 4, n_kv: int = 2, head_dim: int = 32):
    kv_dim = n_kv * head_dim

    class Cfg:
        num_attention_heads = n_q
        num_key_value_heads = n_kv
        rope_theta = 1000000.0

    class Attn(nn.Module):
        def __init__(self):
            super().__init__()
            self.q_proj = nn.Linear(hidden, n_q * head_dim, bias=False)
            self.k_proj = nn.Linear(hidden, kv_dim, bias=False)
            self.v_proj = nn.Linear(hidden, kv_dim, bias=False)
            self.o_proj = nn.Linear(n_q * head_dim, hidden, bias=False)

        def forward(self, h):
            return h + self.o_proj(self.q_proj(h)) * 0.01 + self.k_proj(h).mean() * 0.0 + self.v_proj(h).mean() * 0.0

    class Layer(nn.Module):
        def __init__(self):
            super().__init__()
            self.self_attn = Attn()

    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.config = Cfg()
            self.emb = nn.Embedding(256, hidden)
            self.model = nn.Module()
            self.model.layers = nn.ModuleList([Layer() for _ in range(n_layers)])

        def forward(self, input_ids, use_cache=False):
            h = self.emb(input_ids)
            for l in self.model.layers:
                h = l.self_attn(h)
            return h

    return Model().eval()


def test_rope_inverse_exact():
    k = torch.randn(2, 4, 64, 128)
    inv_freq = 1.0 / (1_000_000.0 ** (torch.arange(0, 128, 2).float() / 128.0))
    pos = torch.arange(100, 164)
    k_rot = _apply_rope_halfsplit(k, pos, inv_freq, inverse=False)
    k_back = _apply_rope_halfsplit(k_rot, pos, inv_freq, inverse=True)
    assert (k - k_back).abs().max().item() < 1e-5


def test_int4_and_fp8_real_packing():
    x = torch.randn(2, 32, 128)
    pq, ps = pack_int4_g32(x, clip=0.85)
    assert pq.dtype == torch.uint8 and pq.shape == (2, 32, 64)
    assert ps.dtype == torch.float16 and ps.shape == (2, 32, 4)
    xh = unpack_int4_g32(pq, ps, dtype=torch.float32)
    assert xh.shape == x.shape and torch.isfinite(xh).all()

    fq, fs = pack_fp8_e4m3(x)
    assert fq.dtype == torch.float8_e4m3fn and fq.shape == x.shape
    fxh = unpack_fp8_e4m3(fq, fs, dtype=torch.float32)
    assert (x - fxh).abs().mean().item() < 0.05


def test_end_to_end_cache_compression_and_save_load():
    model = _make_dummy_model(n_layers=8, hidden=128, n_q=4, n_kv=2, head_dim=32)
    calib = [torch.randint(0, 256, (1, 64)) for _ in range(3)]

    for prec in ("int4", "fp8"):
        cfg = HydraKVConfig(precision=prec, w_hot=32, prot_layers=[0, 7])
        cal = calibrate_kv_compressor(model, config=cfg, calib_ids=calib)

        # Verify pickle-free safetensors save & reload roundtrip
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / f"cal_{prec}.safetensors"
            cal.save(p)
            cal2 = HydraKVCalibrator.load(p, device="cpu")

        cache = HydraDenseKVCache(cal2)
        # Prefill 256 tokens (224 cold compressed + 32 hot BF16)
        B, H_kv, T, hd = 1, 2, 256, 32
        for li in range(8):
            k = torch.randn(B, H_kv, T, hd, dtype=torch.bfloat16)
            v = torch.randn(B, H_kv, T, hd, dtype=torch.bfloat16)
            ko, vo = cache.update(k, v, li)
            assert ko.shape == (B, H_kv, T, hd) and vo.shape == (B, H_kv, T, hd)
            # Hot tail (last 32 tokens) must be bit-exact untouched BF16!
            assert torch.equal(ko[:, :, -32:, :], k[:, :, -32:, :])
            assert torch.equal(vo[:, :, -32:, :], v[:, :, -32:, :])

        # Decode 10 tokens step-by-step (each graduates 1 token from hot -> cold!)
        for step in range(10):
            for li in range(8):
                k1 = torch.randn(B, H_kv, 1, hd, dtype=torch.bfloat16)
                v1 = torch.randn(B, H_kv, 1, hd, dtype=torch.bfloat16)
                ko, vo = cache.update(k1, v1, li)
                assert ko.shape == (B, H_kv, T + step + 1, hd)

        ratio = cache.compression_ratio()
        assert cache.get_seq_length(0) == T + 10
        assert ratio > (2.5 if prec == "int4" else 1.8), f"Expected real compression for {prec}, got {ratio:.2f}x"


if __name__ == "__main__":
    test_rope_inverse_exact()
    test_int4_and_fp8_real_packing()
    test_end_to_end_cache_compression_and_save_load()
    print("[ALL TESTS PASS] hydrastream.kv_compress verified (INT4, FP8, RoPE, W_hot, save/load)!")
