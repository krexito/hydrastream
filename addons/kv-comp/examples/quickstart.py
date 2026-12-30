"""Greedy decoding with chunked prefill and optional SafeTensors cache export."""
from __future__ import annotations

import argparse
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from hydrastream_kv_comp import (
    HydraFullGraphDecoder,
    HydraKVCompV2Cache,
    HydraKVCompV2Config,
    hydra_kv_comp_v2,
    prefill_chunked,
)


@torch.no_grad()
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=str, default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--target-ratio", type=float, default=10.0)
    ap.add_argument("--full-graph", action="store_true", help="Enable HydraFullGraphDecoder (CUDA only)")
    ap.add_argument("--save", type=str, default="", help="Optional .safetensors path to save compressed KV cache")
    ap.add_argument("--pytorch", action="store_true", help="Disable the custom CUDA kernels")
    args = ap.parse_args()
    if args.full_graph and (args.pytorch or not torch.cuda.is_available()):
        ap.error("--full-graph requires CUDA and the custom kernels")
    if not 1 < args.target_ratio < float("inf"):
        ap.error("--target-ratio must be finite and greater than 1")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype).to(device).eval()

    filler = (
        "Municipal coastal engineering stations record tidal salinity, pump turbine vibration, "
        "reservoir intake pressure, and elastomeric gasket wear across six-hour shifts. "
    ) * 320
    prompt = (
        f"{filler}\n\n[RECORD] Secret vault passkey: 482917.\n\n{filler}\n\n"
        "Question: What is the exact 6-digit secret vault passkey? Answer:"
    )
    input_ids = tok(prompt, return_tensors="pt").input_ids.to(device)

    cfg = HydraKVCompV2Config(
        target_ratio=args.target_ratio,
        group_size=4,
        rrr_rank=8,
        sink_tokens=4,
        w_hot=128,
        corr_frac=0.02,
        use_cuda_kernel=(device.type == "cuda" and not args.pytorch),
        use_cuda_graph=(device.type == "cuda" and not args.pytorch),
    )

    with hydra_kv_comp_v2(model):
        cache = HydraKVCompV2Cache(model, cfg)
        t0 = time.perf_counter()
        first_logits = prefill_chunked(model, input_ids, cache, prefill_chunk_size=4096)
        if first_logits.ndim == 3:
            first_logits = first_logits[:, -1, :]
        first_tok = int(first_logits.argmax(dim=-1).item())
        prefill_s = time.perf_counter() - t0

        t1 = time.perf_counter()
        if args.full_graph and device.type == "cuda":
            dec = HydraFullGraphDecoder(model, cache, max_new_tokens=64)
            dec.capture()
            gen_ids = dec.generate_greedy(first_tok, max_new_tokens=32, eos_token_id=tok.eos_token_id)
        else:
            gen_ids = [first_tok]
            nxt = torch.tensor([[first_tok]], device=device, dtype=torch.long)
            for _ in range(31):
                if tok.eos_token_id is not None and gen_ids[-1] == tok.eos_token_id:
                    break
                pos = torch.tensor([[cache.get_seq_length(0)]], device=device, dtype=torch.long)
                nxt = model(input_ids=nxt, position_ids=pos, past_key_values=cache, use_cache=True).logits[:, -1:, :].argmax(dim=-1)
                gen_ids.append(int(nxt.item()))
        dec_s = max(1e-6, time.perf_counter() - t1)

        if args.save:
            cache.save(args.save)
            print(f"[Saved SafeTensors KV cache] {args.save}")

        ans = tok.decode(gen_ids, skip_special_tokens=True).strip()
        print(f"Answer: {ans}")
        print(
            f"Accounted KV: {cache.memory_bytes() / 1e6:.2f} MB vs {cache.uncompressed_bf16_bytes() / 1e6:.2f} MB BF16 "
            f"({cache.compression_ratio():.2f}x packed KV ratio, T={cache.get_seq_length(0)})"
        )
        print(f"Prefill: {prefill_s:.2f}s | Decode: {max(len(gen_ids) - 1, 0) / dec_s:.1f} tok/s")


if __name__ == "__main__":
    main()
