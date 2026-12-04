"""Pre-tokenize a Reasoning-First dataset (40% Code + 30% Math + 30% FineWeb-Edu) into uint32 `.bin` shards.

Run this on a cheap CPU VM BEFORE booting the 8x B300 cluster so the GPUs run at 99% from minute 1.
Uses `Qwen/Qwen2.5-1.5B` tokenizer (`vocab=151,936`) so the resulting `HydraStream-2D-Swarm` brain
can also receive zero-train Procrustes-transplanted `.hstream` cartridges from Qwen2.5 models!

Example (20B tokens for 2h on 8x B300, ~80 GB disk):
  python scripts/prepare_reasoning_shards.py --out-dir /data/reasoning_20b --target-tokens 20000000000

Quick test (10M tokens):
  python scripts/prepare_reasoning_shards.py --out-dir ./tmp_shards --target-tokens 10000000 --shard-tokens 5000000
"""
from __future__ import annotations

import argparse
import json
import os
import random
import time

import numpy as np


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=str, required=True)
    ap.add_argument("--tokenizer", type=str, default="Qwen/Qwen2.5-1.5B")
    ap.add_argument("--target-tokens", type=int, default=20_000_000_000)
    ap.add_argument("--val-tokens", type=int, default=4_000_000)
    ap.add_argument("--shard-tokens", type=int, default=500_000_000, help="Tokens per train_XXX.bin shard (500M = 2 GB uint32)")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    from datasets import load_dataset
    from transformers import AutoTokenizer

    os.makedirs(args.out_dir, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(args.tokenizer)
    eos_id = int(tok.eos_token_id)
    vocab_size = int(tok.vocab_size)
    print(f"Tokenizer={args.tokenizer} | vocab={vocab_size} | eos={eos_id}", flush=True)

    # Reasoning-First 35/25/20/20 mixture (all open, streaming, no gated repos):
    # - 35% Code     : `common-pile/stackv2_edu_filtered`
    # - 25% Math     : `HuggingFaceTB/finemath` (`finemath-4plus`)
    # - 20% Textbooks: `HuggingFaceTB/smollm-corpus` (`cosmopedia-v2`, step-by-step synthetic textbooks)
    # - 20% Edu      : `HuggingFaceFW/fineweb-edu` (`sample-100BT`)
    sources = [
        ("code", 0.35, lambda: load_dataset("common-pile/stackv2_edu_filtered", split="train", streaming=True), "text"),
        ("math", 0.25, lambda: load_dataset("HuggingFaceTB/finemath", "finemath-4plus", split="train", streaming=True), "text"),
        ("cosmo", 0.20, lambda: load_dataset("HuggingFaceTB/smollm-corpus", "cosmopedia-v2", split="train", streaming=True), "text"),
        ("edu",  0.20, lambda: load_dataset("HuggingFaceFW/fineweb-edu", "sample-100BT", split="train", streaming=True), "text"),
    ]

    iters = {}
    weights = []
    names = []
    text_keys = {}
    for name, w, loader, key in sources:
        print(f"Opening streaming source '{name}' (weight={w:.2f})...", flush=True)
        iters[name] = iter(loader())
        weights.append(w)
        names.append(name)
        text_keys[name] = key

    rng = random.Random(args.seed)
    t0 = time.time()
    val_buf: list[int] = []
    val_done = False
    shard_idx = 0
    shard_buf = np.empty(args.shard_tokens, dtype=np.uint32)
    shard_pos = 0
    total_train = 0
    counts = {n: 0 for n in names}

    def flush_shard(n_elems: int) -> None:
        nonlocal shard_idx
        path = os.path.join(args.out_dir, f"train_{shard_idx:04d}.bin")
        tmp = path + ".tmp"
        shard_buf[:n_elems].tofile(tmp)
        os.replace(tmp, path)
        print(
            f"[{time.time() - t0:7.1f}s] Wrote {path} ({n_elems:,} toks) | "
            f"total_train={total_train:,}/{args.target_tokens:,} | mix={counts}",
            flush=True,
        )
        shard_idx += 1

    while total_train < args.target_tokens:
        src = rng.choices(names, weights=weights, k=1)[0]
        try:
            row = next(iters[src])
        except StopIteration:
            # Restart exhausted stream
            for n, _, loader, _ in sources:
                if n == src:
                    iters[src] = iter(loader())
                    row = next(iters[src])
                    break
        txt = row.get(text_keys[src]) or row.get("text") or row.get("content") or ""
        if not txt or len(txt) < 32:
            continue
        ids = tok.encode(txt, add_special_tokens=False)
        ids.append(eos_id)
        counts[src] += len(ids)

        if not val_done:
            val_buf.extend(ids)
            if len(val_buf) >= args.val_tokens:
                val_arr = np.array(val_buf[: args.val_tokens], dtype=np.uint32)
                vpath = os.path.join(args.out_dir, "val.bin")
                val_arr.tofile(vpath + ".tmp")
                os.replace(vpath + ".tmp", vpath)
                print(f"[{time.time() - t0:7.1f}s] Wrote {vpath} ({val_arr.size:,} toks)", flush=True)
                val_buf.clear()
                val_done = True
            continue

        arr = np.array(ids, dtype=np.uint32)
        off = 0
        while off < arr.size and total_train < args.target_tokens:
            rem_shard = args.shard_tokens - shard_pos
            rem_total = args.target_tokens - total_train
            take = min(arr.size - off, rem_shard, rem_total)
            shard_buf[shard_pos : shard_pos + take] = arr[off : off + take]
            shard_pos += take
            total_train += take
            off += take
            if shard_pos == args.shard_tokens:
                flush_shard(shard_pos)
                shard_pos = 0

    if shard_pos > 0:
        flush_shard(shard_pos)

    meta = {
        "tokenizer": args.tokenizer,
        "vocab_size": vocab_size,
        "eos_token_id": eos_id,
        "dtype": "uint32",
        "total_train_tokens": total_train,
        "val_tokens": args.val_tokens,
        "n_train_shards": shard_idx,
        "source_token_counts": counts,
    }
    with open(os.path.join(args.out_dir, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print(f"DONE in {time.time() - t0:.1f}s. Meta saved to {args.out_dir}/meta.json", flush=True)


if __name__ == "__main__":
    main()
