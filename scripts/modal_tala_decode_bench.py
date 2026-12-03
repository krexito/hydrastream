"""Modal GPU Micro-Benchmark (30s): MHA vs TALA (MLA-style Matrix Absorption) Decode Speed & KV VRAM.

Benchmarks real cached autoregressive decode (`6L x T=4`, `d=512`, `HydraStream-2D-Swarm`) across:
  - `(bs=32, ctx=256)`  (direct comparison against naive TALA unpack = 548.7 tok/s)
  - `(bs=32, ctx=1024)`
  - `(bs=32, ctx=2048)`
  - `(bs=64, ctx=2048)`

Launch (mandatory `--spawn` pattern):
  python -m modal run --detach scripts/modal_tala_decode_bench.py --spawn
"""
from __future__ import annotations

import json
import os
import time

import modal

APP_NAME = "hydrastream-tala-decode-bench"
VOL_NAME = "hydrastream-vol"
VOL_ROOT = "/vol/tala_decode_bench"

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch==2.5.1", "datasets", "transformers==4.51.3", "numpy")
    .env({"HF_HOME": "/vol/hf", "TOKENIZERS_PARALLELISM": "false"})
    .add_local_python_source("hydrastream")
)
vol = modal.Volume.from_name(VOL_NAME, create_if_missing=True)
app = modal.App(APP_NAME, image=image)


@app.function(gpu="L4", volumes={"/vol": vol}, timeout=15 * 60)
def run() -> dict:
    import torch

    from hydrastream.core import HydraStream2DModel

    dev = "cuda"
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    vocab_size = 50257
    max_len = 2200

    configs = [
        ("bs32_ctx256", 32, 256, 64),
        ("bs32_ctx1024", 32, 1024, 64),
        ("bs32_ctx2048", 32, 2048, 64),
        ("bs64_ctx2048", 64, 2048, 64),
    ]

    results: dict[str, dict] = {}
    for arm_name, kw in [
        ("mha", {"attn_type": "mha"}),
        ("tala_absorbed", {"attn_type": "tala", "tala_d_base": 256, "tala_d_stage": 64}),
    ]:
        torch.manual_seed(42)
        model = HydraStream2DModel(
            vocab_size=vocab_size,
            d_model=512,
            n_layers=6,
            n_heads=8,
            d_ff=2048,
            max_len=max_len,
            arch="swarm",
            n_agents=4,
            max_loops=4,
            **kw,
        ).to(dev).eval()

        arm_out: dict[str, dict] = {}
        with torch.no_grad():
            for cname, bs, ctx, gen_steps in configs:
                idx_pre = torch.randint(0, vocab_size, (bs, ctx), device=dev)
                # Warmup
                kv_w: dict[object, object] = {}
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    ow, _ = model.forward_all_loops(idx_pre, mode_k=2, n_loops=4, kv_state=kv_w, pos_offset=0, head_loops=(3,), last_token_only=True)
                    nxt = ow[-1].argmax(dim=-1)
                    for s in range(3):
                        ow, _ = model.forward_all_loops(nxt, mode_k=2, n_loops=4, kv_state=kv_w, pos_offset=ctx + s, head_loops=(3,), last_token_only=True)
                        nxt = ow[-1].argmax(dim=-1)
                torch.cuda.synchronize()
                del kv_w
                torch.cuda.empty_cache()

                # Timed run
                kv: dict[object, object] = {}
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    outs, _ = model.forward_all_loops(idx_pre, mode_k=2, n_loops=4, kv_state=kv, pos_offset=0, head_loops=(3,), last_token_only=True)
                    tok_cur = outs[-1].argmax(dim=-1)
                torch.cuda.synchronize()
                t_pre = time.perf_counter() - t0

                torch.cuda.synchronize()
                t1 = time.perf_counter()
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    for s in range(gen_steps):
                        outs, _ = model.forward_all_loops(
                            tok_cur, mode_k=2, n_loops=4, kv_state=kv, pos_offset=ctx + s, head_loops=(3,), last_token_only=True
                        )
                        tok_cur = outs[-1].argmax(dim=-1)
                torch.cuda.synchronize()
                t_dec = time.perf_counter() - t1

                kv_mb = HydraStream2DModel.kv_cache_nbytes(kv) / (1024 * 1024)
                tok_s = (bs * gen_steps) / max(t_dec, 1e-6)
                arm_out[cname] = {
                    "kv_cache_mb": round(kv_mb, 2),
                    "prefill_ms": round(t_pre * 1000.0, 2),
                    "decode_tok_s": round(tok_s, 1),
                    "decode_ms_step": round((t_dec / gen_steps) * 1000.0, 2),
                }
                print(f"[{arm_name:13s}] {cname:12s} | kv={kv_mb:7.2f} MB | decode={tok_s:7.1f} tok/s ({(t_dec/gen_steps)*1000:.2f} ms/step)", flush=True)
                del kv
                torch.cuda.empty_cache()

        results[arm_name] = arm_out
        del model
        torch.cuda.empty_cache()

    comparison: dict[str, dict] = {}
    for cname, _, _, _ in configs:
        m = results["mha"][cname]
        t = results["tala_absorbed"][cname]
        comparison[cname] = {
            "kv_compression": round(m["kv_cache_mb"] / max(t["kv_cache_mb"], 1e-6), 2),
            "decode_speedup": round(t["decode_tok_s"] / max(m["decode_tok_s"], 1e-6), 3),
            "mha_tok_s": m["decode_tok_s"],
            "tala_tok_s": t["decode_tok_s"],
            "mha_kv_mb": m["kv_cache_mb"],
            "tala_kv_mb": t["kv_cache_mb"],
        }

    out = {"arms": results, "comparison": comparison}
    os.makedirs(VOL_ROOT, exist_ok=True)
    tmp = f"{VOL_ROOT}/summary.json.tmp"
    with open(tmp, "w") as f:
        json.dump(out, f, indent=2)
    os.replace(tmp, f"{VOL_ROOT}/summary.json")
    vol.commit()
    print(json.dumps(comparison, indent=2), flush=True)
    return out


@app.local_entrypoint()
def main(spawn: bool = False) -> None:
    if spawn:
        call = run.spawn()
        print(f"Spawned {APP_NAME}: call_id={call.object_id}")
        return
    res = run.remote()
    print(json.dumps(res["comparison"], indent=2))
