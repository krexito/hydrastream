"""Quickstart: 0-Training 4x Dense KV-Cache Compression on Qwen2.5 / Llama-3.1.

Usage:
    python examples/quickstart_kv_compress.py --model Qwen/Qwen2.5-7B-Instruct --precision int4
    python examples/quickstart_kv_compress.py --model Qwen/Qwen2.5-14B-Instruct-1M --precision fp8
"""
from __future__ import annotations

import argparse
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from hydrastream.kv_compress import HydraDenseKVCache, HydraKVConfig, calibrate_kv_compressor


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=str, default="Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--precision", type=str, default="int4", choices=("int4", "fp8"))
    ap.add_argument("--w_hot", type=int, default=512)
    ap.add_argument("--save_calib", type=str, default="")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, attn_implementation="sdpa").to(device).eval()

    t0 = time.perf_counter()
    cfg = HydraKVConfig(precision=args.precision, w_hot=args.w_hot)
    cal = calibrate_kv_compressor(model, tok, cfg)
    print(f"[Calibrated in {time.perf_counter() - t0:.1f}s] prot={cal.prot_layers} | ranks={cal.ranks}")
    if args.save_calib:
        cal.save(args.save_calib)
        print(f"[Saved calibrator] {args.save_calib}")

    # Demo long prompt (> w_hot) so cold tokens pack into real INT4/FP8 VRAM!
    filler = "The quick brown fox jumps over the lazy dog in a serene mountain valley. " * 220
    prompt = f"{filler}\n\nSecret vault passkey: 482917.\n\n{filler}\n\nQuestion: What is the exact 6-digit vault passkey? Answer:"
    inputs = tok(prompt, return_tensors="pt").to(device)

    cache = HydraDenseKVCache(cal)
    out = model.generate(**inputs, past_key_values=cache, max_new_tokens=24, do_sample=False)
    ans = tok.decode(out[0, inputs["input_ids"].shape[1] :], skip_special_tokens=True).strip()

    print(f"Answer: {ans}")
    print(
        f"Real KV VRAM: {cache.memory_bytes() / 1e6:.2f} MB vs {cache.uncompressed_bf16_bytes() / 1e6:.2f} MB BF16 "
        f"({cache.compression_ratio():.2f}x real packed compression, T={cache.get_seq_length()})"
    )


if __name__ == "__main__":
    main()
