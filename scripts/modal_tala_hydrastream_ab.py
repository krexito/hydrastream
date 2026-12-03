"""Modal GPU A/B Benchmark: `HydraStream-2D-Swarm` MHA vs TALA (arXiv:2611.39694).

Compares two `~48M` looped `HydraStream-2D-Swarm` models (`6L x T=4`, `d=512`, `4` side agents)
trained from scratch on WikiText-103 with our 2-stage recipe:
  - Stage 1 (0–35%): `T=1, k=2`
  - Stage 2a (35–65%): `T=2, k=2`
  - Stage 2b (65–85%): `T=4, k=2`
  - Cooldown (85–100%): Cosine LR decay + multi-width `(k=2, 1, 0)` + Top-64 Draft-KL (`T=4 k=2 -> T=1 k=0`)

Arms:
  1. `mha_baseline`: Standard `CausalSelfAttn` (`24,576` KV elems/tok at `T=4`).
  2. `tala_13x`: `TALACausalSelfAttn` (`d_base=256, d_stage=64` -> `1,792` KV elems/tok, `13.71x` compression).

Evaluates:
  - Val PPL across the 2D elastic grid (`T=4 k=2/1/0`, `T=2 k=2`, `T=1 k=0`)
  - Training throughput (`tok/s`) & wall-clock time
  - Draft acceptance `alpha` (`T=1 k=0` vs `T=4 k=2`)
  - Real KV cache bytes & cached autoregressive decode throughput (`batch=32, ctx=256..512`)

Launch (mandatory `--spawn` pattern):
  python -m modal run --detach scripts/modal_tala_hydrastream_ab.py --spawn
"""
from __future__ import annotations

import json
import math
import os
import threading
import time

import modal

APP_NAME = "hydrastream-tala-ab-v1"
VOL_NAME = "hydrastream-vol"
VOL_ROOT = "/vol/tala_ab_v1"

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch==2.5.1", "datasets", "transformers==4.51.3", "numpy")
    .env({"HF_HOME": "/vol/hf", "TOKENIZERS_PARALLELISM": "false"})
    .add_local_python_source("hydrastream")
)
vol = modal.Volume.from_name(VOL_NAME, create_if_missing=True)
app = modal.App(APP_NAME, image=image)


def save_json(path: str, obj: dict) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=2)
    os.replace(tmp, path)


def three_stage_schedule(
    progress: float,
    *,
    warmup_frac: float = 0.03,
    t1_end: float = 0.35,
    t2_end: float = 0.65,
    cd_start: float = 0.85,
    base_lr: float = 6e-4,
    max_loops: int = 4,
) -> tuple[str, int, tuple[int, ...], float]:
    p = max(0.0, min(1.0, float(progress)))
    if p < warmup_frac:
        lr = base_lr * ((p + 1e-6) / max(warmup_frac, 1e-6))
    elif p < cd_start:
        lr = base_lr
    else:
        cd_p = (p - cd_start) / max(1.0 - cd_start, 1e-6)
        lr = base_lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, cd_p))))

    if p < t1_end:
        return ("stage1_T1", 1, (2,), lr)
    if p < t2_end:
        return ("stage2_T2", min(2, max_loops), (2,), lr)
    if p < cd_start:
        return ("stage3_T4", max_loops, (2,), lr)
    return ("cooldown_kl", max_loops, (2, 1, 0), lr)


@app.function(gpu="L4", volumes={"/vol": vol}, timeout=2 * 3600)
def run(total_steps: int = 1500, batch_size: int = 32, seq_len: int = 512) -> dict:
    import torch
    import torch.nn.functional as F
    from datasets import load_dataset
    from transformers import AutoTokenizer

    from hydrastream.core import HydraStream2DModel, topk_draft_kl_loss

    t_start = time.time()
    os.makedirs(f"{VOL_ROOT}/ckpt", exist_ok=True)
    dev = "cuda"
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    stop = threading.Event()

    def _committer() -> None:
        while not stop.wait(90):
            try:
                vol.commit()
            except Exception as e:  # noqa: BLE001
                print(f"[commit] error: {e}", flush=True)

    threading.Thread(target=_committer, daemon=True).start()

    def log(msg: str) -> None:
        print(f"[{time.time() - t_start:7.1f}s] {msg}", flush=True)

    # 1. Load or cache tokenized WikiText-103 (GPT-2 BPE)
    ds_cache = "/vol/datasets/wt103_gpt2_v1.pt"
    if os.path.exists(ds_cache):
        log(f"Loading cached WikiText-103 tokens from {ds_cache}")
        blob = torch.load(ds_cache, map_location="cpu", weights_only=True)
        train_ids = blob["train"]
        val_ids = blob["val"]
    else:
        log("Tokenizing WikiText-103 with GPT-2 tokenizer...")
        tok = AutoTokenizer.from_pretrained("gpt2")
        ds = load_dataset("wikitext", "wikitext-103-raw-v1")

        def _enc(split_name: str, max_tokens: int | None = None) -> torch.Tensor:
            chunks: list[int] = []
            for row in ds[split_name]:
                txt = row["text"]
                if txt and not txt.isspace():
                    chunks.extend(tok.encode(txt))
                    if max_tokens is not None and len(chunks) >= max_tokens:
                        break
            return torch.tensor(chunks[:max_tokens] if max_tokens else chunks, dtype=torch.int32)

        # 35M train tokens is plenty for a 24.6M-token A/B and tokenizes fast
        train_ids = _enc("train", max_tokens=35_000_000)
        val_ids = _enc("validation")
        os.makedirs(os.path.dirname(ds_cache), exist_ok=True)
        tmp_ds = ds_cache + ".tmp"
        torch.save({"train": train_ids, "val": val_ids}, tmp_ds)
        os.replace(tmp_ds, ds_cache)
        vol.commit()
        log(f"Cached WikiText-103: train={train_ids.numel():,} toks, val={val_ids.numel():,} toks")

    vocab_size = 50257
    n_train_seqs = (train_ids.numel() - 1) // seq_len
    n_val_seqs = min(128, (val_ids.numel() - 1) // seq_len)

    def get_batch(data: torch.Tensor, step_idx: int, bs: int, is_val: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
        max_start = data.numel() - seq_len - 1
        if is_val:
            starts = torch.arange(step_idx * bs, (step_idx + 1) * bs) * seq_len
            starts = starts.clamp(max=max_start)
        else:
            g = torch.Generator().manual_seed(1337 + step_idx)
            starts = torch.randint(0, max_start, (bs,), generator=g)
        offs = torch.arange(seq_len + 1)
        seqs = data[starts[:, None] + offs[None, :]].to(dev, dtype=torch.long, non_blocking=True)
        return seqs[:, :-1], seqs[:, 1:]

    @torch.no_grad()
    def eval_grid(model: HydraStream2DModel) -> dict[str, float]:
        model.eval()
        configs = [
            ("T4_k2", 4, 2),
            ("T4_k1", 4, 1),
            ("T4_k0", 4, 0),
            ("T2_k2", 2, 2),
            ("T1_k0", 1, 0),
        ]
        eval_bs = 16
        n_eval_batches = max(1, n_val_seqs // eval_bs)
        ppls: dict[str, float] = {}
        for name, nl, mk in configs:
            loss_sum = 0.0
            for bi in range(n_eval_batches):
                x, y = get_batch(val_ids, bi, eval_bs, is_val=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    outs, _ = model.forward_all_loops(x, mode_k=mk, n_loops=nl, head_loops=(nl - 1,))
                    loss = F.cross_entropy(outs[-1].reshape(-1, vocab_size), y.reshape(-1))
                loss_sum += float(loss.item())
            ppls[name] = round(math.exp(min(20.0, loss_sum / n_eval_batches)), 3)

        # Draft acceptance alpha: greedy agreement between (T=1, k=0) and (T=4, k=2)
        agree, total = 0, 0
        for bi in range(n_eval_batches):
            x, _ = get_batch(val_ids, bi, eval_bs, is_val=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                o_t4, _ = model.forward_all_loops(x, mode_k=2, n_loops=4, head_loops=(3,))
                o_t1, _ = model.forward_all_loops(x, mode_k=0, n_loops=1, head_loops=(0,))
            pred4 = o_t4[-1].argmax(dim=-1)
            pred1 = o_t1[-1].argmax(dim=-1)
            agree += int((pred4 == pred1).sum().item())
            total += int(pred4.numel())
        ppls["draft_alpha_T1k0_vs_T4k2"] = round(agree / max(1, total), 4)
        model.train()
        return ppls

    @torch.no_grad()
    def bench_kv_decode(model: HydraStream2DModel, bs: int = 32, prefill_len: int = 256, gen_steps: int = 64) -> dict[str, float]:
        model.eval()
        idx_pre = torch.randint(0, vocab_size, (bs, prefill_len), device=dev)
        # Warmup
        kv_w: dict[object, object] = {}
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            o_w, _ = model.forward_all_loops(idx_pre, mode_k=2, n_loops=4, kv_state=kv_w, pos_offset=0)
            nxt = o_w[-1][:, -1:, :].argmax(dim=-1)
            model.forward_all_loops(nxt, mode_k=2, n_loops=4, kv_state=kv_w, pos_offset=prefill_len)
        torch.cuda.synchronize()
        del kv_w

        # Timed prefill + cached decode
        kv: dict[object, object] = {}
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            outs, _ = model.forward_all_loops(idx_pre, mode_k=2, n_loops=4, kv_state=kv, pos_offset=0, head_loops=(3,))
            tok_cur = outs[-1][:, -1:, :].argmax(dim=-1)
        torch.cuda.synchronize()
        t_prefill = time.perf_counter() - t0

        torch.cuda.synchronize()
        t1 = time.perf_counter()
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            for s in range(gen_steps):
                outs, _ = model.forward_all_loops(tok_cur, mode_k=2, n_loops=4, kv_state=kv, pos_offset=prefill_len + s, head_loops=(3,))
                tok_cur = outs[-1][:, -1:, :].argmax(dim=-1)
        torch.cuda.synchronize()
        t_decode = time.perf_counter() - t1

        kv_mb = HydraStream2DModel.kv_cache_nbytes(kv) / (1024 * 1024)
        tok_per_s = (bs * gen_steps) / max(t_decode, 1e-6)
        model.train()
        return {
            "kv_cache_mb_bs32_len320": round(kv_mb, 3),
            "prefill_ms": round(t_prefill * 1000.0, 2),
            "decode_tok_s_bs32": round(tok_per_s, 1),
            "decode_ms_per_step": round((t_decode / gen_steps) * 1000.0, 2),
        }

    arms = [
        ("mha_baseline", {"attn_type": "mha"}),
        ("tala_13x", {"attn_type": "tala", "tala_d_base": 256, "tala_d_stage": 64}),
    ]

    results: dict[str, dict] = {}
    for arm_name, arm_kw in arms:
        ckpt_json = f"{VOL_ROOT}/ckpt/{arm_name}.json"
        if os.path.exists(ckpt_json):
            log(f"Skipping {arm_name} (already completed at {ckpt_json})")
            with open(ckpt_json) as f:
                results[arm_name] = json.load(f)
            continue

        torch.manual_seed(42)
        torch.cuda.manual_seed_all(42)
        model = HydraStream2DModel(
            vocab_size=vocab_size,
            d_model=512,
            n_layers=6,
            n_heads=8,
            d_ff=2048,
            max_len=seq_len,
            arch="swarm",
            n_agents=4,
            max_loops=4,
            **arm_kw,
        ).to(dev)

        n_params = sum(p.numel() for p in model.parameters())
        kv_elems = model.kv_cache_elements_per_token(n_loops=4)
        log(f"=== ARM: {arm_name} | params={n_params/1e6:.2f}M | kv_elems/tok@T4={kv_elems:,} ===")

        opt = torch.optim.AdamW(model.parameters(), lr=6e-4, betas=(0.9, 0.95), weight_decay=0.1, fused=True)
        micro_bs = 16
        grad_accum = max(1, batch_size // micro_bs)

        # Worst-case VRAM smoke check (T=4 cooldown_kl at production micro_bs) before training loop!
        torch.cuda.reset_peak_memory_stats()
        xs, ys = get_batch(train_ids, 0, micro_bs, is_val=False)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            o_f, a_f = model.forward_all_loops(xs, mode_k=2, n_loops=4, head_loops=(3,))
            teacher_det = o_f[0].detach()
            (0.50 * F.cross_entropy(o_f[0].reshape(-1, vocab_size), ys.reshape(-1)) + 0.01 * a_f).backward()
            del o_f, a_f
            o_1, a_1 = model.forward_all_loops(xs, mode_k=1, n_loops=4, head_loops=(3,))
            (0.25 * F.cross_entropy(o_1[0].reshape(-1, vocab_size), ys.reshape(-1)) + 0.01 * a_1).backward()
            del o_1, a_1
            o_0, _ = model.forward_all_loops(xs, mode_k=0, n_loops=4, head_loops=(0, 3))
            (0.25 * F.cross_entropy(o_0[1].reshape(-1, vocab_size), ys.reshape(-1)) + 0.50 * topk_draft_kl_loss(teacher_det, o_0[0], k=64)).backward()
            del o_0, teacher_det
        opt.zero_grad(set_to_none=True)
        smoke_gb = torch.cuda.max_memory_allocated() / (1024**3)
        log(f"[{arm_name}] Worst-case T=4 cooldown smoke OK | peak_vram={smoke_gb:.2f}GB (micro_bs={micro_bs} x accum={grad_accum})")
        torch.cuda.reset_peak_memory_stats()

        t_arm0 = time.perf_counter()
        tokens_seen = 0
        history: list[dict] = []

        for step in range(1, total_steps + 1):
            prog = step / float(total_steps)
            phase, n_loops, ks_tuple, cur_lr = three_stage_schedule(prog, base_lr=6e-4, max_loops=4)
            for pg in opt.param_groups:
                pg["lr"] = cur_lr

            x_full, y_full = get_batch(train_ids, step, batch_size, is_val=False)
            opt.zero_grad(set_to_none=True)
            loss_val = 0.0

            for mi in range(grad_accum):
                x = x_full[mi * micro_bs : (mi + 1) * micro_bs]
                y = y_full[mi * micro_bs : (mi + 1) * micro_bs]
                inv_acc = 1.0 / float(grad_accum)

                if phase != "cooldown_kl":
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        outs, aux = model.forward_all_loops(x, mode_k=2, n_loops=n_loops, head_loops=(n_loops - 1,))
                        loss = (F.cross_entropy(outs[0].reshape(-1, vocab_size), y.reshape(-1)) + 0.01 * aux) * inv_acc
                    loss.backward()
                    loss_val += float(loss.item())
                else:
                    # Sequential backward per width to keep VRAM low
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        outs_full, aux_full = model.forward_all_loops(x, mode_k=2, n_loops=n_loops, head_loops=(n_loops - 1,))
                        teacher_det = outs_full[0].detach()
                        l_full = (0.50 * F.cross_entropy(outs_full[0].reshape(-1, vocab_size), y.reshape(-1)) + 0.01 * aux_full) * inv_acc
                    l_full.backward()
                    loss_val += float(l_full.item())
                    del outs_full, aux_full, l_full

                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        outs_k1, aux_k1 = model.forward_all_loops(x, mode_k=1, n_loops=n_loops, head_loops=(n_loops - 1,))
                        l_k1 = (0.25 * F.cross_entropy(outs_k1[0].reshape(-1, vocab_size), y.reshape(-1)) + 0.01 * aux_k1) * inv_acc
                    l_k1.backward()
                    loss_val += float(l_k1.item())
                    del outs_k1, aux_k1, l_k1

                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        outs_k0, _ = model.forward_all_loops(x, mode_k=0, n_loops=n_loops, head_loops=(0, n_loops - 1))
                        kl_draft = topk_draft_kl_loss(teacher_det, outs_k0[0], k=64)
                        l_k0 = (0.25 * F.cross_entropy(outs_k0[1].reshape(-1, vocab_size), y.reshape(-1)) + 0.50 * kl_draft) * inv_acc
                    l_k0.backward()
                    loss_val += float(l_k0.item())
                    del outs_k0, teacher_det, kl_draft, l_k0

            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tokens_seen += batch_size * seq_len

            if step == 1 or step % 150 == 0 or step == total_steps:
                elapsed = time.perf_counter() - t_arm0
                tok_s = tokens_seen / max(elapsed, 1e-6)
                peak_gb = torch.cuda.max_memory_allocated() / (1024**3)
                log(
                    f"[{arm_name}] step={step:4d}/{total_steps} ({phase:11s} T={n_loops}) "
                    f"loss={loss_val:.4f} lr={cur_lr:.2e} tok/s={tok_s:,.0f} peak_vram={peak_gb:.2f}GB"
                )
                history.append(
                    {
                        "step": step,
                        "phase": phase,
                        "n_loops": n_loops,
                        "loss": round(loss_val, 4),
                        "elapsed_s": round(elapsed, 2),
                        "tok_s": round(tok_s, 1),
                    }
                )

        train_elapsed = time.perf_counter() - t_arm0
        ppls = eval_grid(model)
        decode_stats = bench_kv_decode(model, bs=32, prefill_len=256, gen_steps=64)
        peak_gb = torch.cuda.max_memory_allocated() / (1024**3)

        arm_res = {
            "arm": arm_name,
            "params_m": round(n_params / 1e6, 3),
            "kv_elems_per_tok_T4": kv_elems,
            "total_steps": total_steps,
            "tokens_seen": tokens_seen,
            "train_elapsed_s": round(train_elapsed, 2),
            "avg_train_tok_s": round(tokens_seen / max(train_elapsed, 1e-6), 1),
            "peak_vram_gb": round(peak_gb, 2),
            "val_ppl_grid": ppls,
            "decode_bench": decode_stats,
            "history": history,
        }
        save_json(ckpt_json, arm_res)
        vol.commit()
        results[arm_name] = arm_res
        log(f"DONE {arm_name}: PPL={ppls} | Decode={decode_stats}")

        del model, opt
        torch.cuda.empty_cache()

    # Summary comparison
    mha = results["mha_baseline"]
    tala = results["tala_13x"]
    summary = {
        "arms": results,
        "comparison": {
            "kv_compression_ratio": round(
                mha["decode_bench"]["kv_cache_mb_bs32_len320"]
                / max(tala["decode_bench"]["kv_cache_mb_bs32_len320"], 1e-6),
                2,
            ),
            "delta_ppl_T4_k2": round(tala["val_ppl_grid"]["T4_k2"] - mha["val_ppl_grid"]["T4_k2"], 3),
            "delta_ppl_T1_k0": round(tala["val_ppl_grid"]["T1_k0"] - mha["val_ppl_grid"]["T1_k0"], 3),
            "delta_alpha": round(
                tala["val_ppl_grid"]["draft_alpha_T1k0_vs_T4k2"]
                - mha["val_ppl_grid"]["draft_alpha_T1k0_vs_T4k2"],
                4,
            ),
            "train_speedup": round(tala["avg_train_tok_s"] / max(mha["avg_train_tok_s"], 1e-6), 3),
            "decode_speedup": round(
                tala["decode_bench"]["decode_tok_s_bs32"] / max(mha["decode_bench"]["decode_tok_s_bs32"], 1e-6),
                3,
            ),
        },
    }
    save_json(f"{VOL_ROOT}/summary.json", summary)
    vol.commit()
    stop.set()
    log(f"FINAL COMPARISON: {json.dumps(summary['comparison'], indent=2)}")
    return summary


@app.local_entrypoint()
def main(spawn: bool = False, total_steps: int = 1500) -> None:
    if spawn:
        call = run.spawn(total_steps=total_steps)
        print(f"Spawned {APP_NAME}: call_id={call.object_id}")
        print(f"Results will be saved to Modal volume '{VOL_NAME}' at {VOL_ROOT}/summary.json")
        return
    res = run.remote(total_steps=total_steps)
    print(json.dumps(res["comparison"], indent=2))
