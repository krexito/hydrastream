"""Read-only Modal L4 benchmark for `HydraStream-2D-Swarm 745M` (`step=5700`, `5.98B` tokens).

100% READ-ONLY against HF Bucket (`krexito/hydrastream-checkpoints`) and HF Dataset (`krexito/hydrastream-private`).
Never modifies or overwrites `ckpt_latest.pt`.

Measures on 1x L4 (~$0.10 total, ~6-8 min):
  1. Held-out `val.bin` PPL matrix across depth & width: (T=1,2,4) x (k=0,1,2)
  2. Draft alignment (`T=1` -> `T=2` top-1 agreement `draft_alpha`, top-5 overlap, KL)
  3. Real `TALA + Decoupled RoPE` cached decode throughput (tok/s) & exact KV-cache bytes vs MHA
  4. Zero-shot multiple-choice benchmarks (PIQA, ARC-Easy, HellaSwag — 200 samples each, T=1 vs T=2)
  5. Qualitative generation samples (Python code, math reasoning, technical prose — T=1 vs T=2)

Launch (mandatory `--spawn` pattern):
  python -m modal run --detach scripts/modal_eval_700m_swarm.py --spawn
"""
from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
import time
from pathlib import Path

import modal

APP_NAME = "hydrastream-eval-700m-swarm"
VOL_NAME = "hydrastream-vol"
BUCKET_CKPT = "hf://buckets/krexito/hydrastream-checkpoints/700m_swarm_v1/ckpt_latest.pt"
DATASET_REPO = "krexito/hydrastream-private"
VAL_FILE = "shards/reasoning_20b/val.bin"
TOKENIZER_ID = "Qwen/Qwen2.5-0.5B"


def _local_hf_token() -> str:
    env_tok = os.environ.get("HF_TOKEN", "").strip()
    if env_tok:
        return env_tok
    p = Path.home() / ".cache" / "huggingface" / "token"
    if p.exists():
        return p.read_text(encoding="utf-8").strip()
    return ""


image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch==2.5.1",
        "transformers",
        "datasets>=3.0.0",
        "huggingface-hub>=1.6.0",
        "hf-xet",
        "numpy",
    )
    .add_local_python_source("hydrastream")
)

app = modal.App(APP_NAME, image=image)
vol = modal.Volume.from_name(VOL_NAME, create_if_missing=True)
hf_secret = modal.Secret.from_dict({"HF_TOKEN": _local_hf_token()})


def _clean_state_dict(sd: dict) -> dict:
    out = {}
    for k, v in sd.items():
        nk = k.replace("_orig_mod.", "")
        if hasattr(v, "to_original_precision"):
            v = v.to_original_precision()
        out[nk] = v
    return out


@app.function(
    gpu="L4",
    timeout=30 * 60,
    volumes={"/vol": vol},
    secrets=[hf_secret],
)
def eval_700m_swarm(n_val_seqs: int = 64, seq_len: int = 2048, n_mc: int = 200) -> dict:
    import numpy as np
    import torch
    import torch.nn.functional as F
    from datasets import load_dataset
    from huggingface_hub import hf_hub_download
    from transformers import AutoTokenizer

    from hydrastream.core import HydraStream2DModel

    t0 = time.time()
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True

    def log(msg: str) -> None:
        print(f"[{time.time() - t0:6.1f}s] {msg}", flush=True)

    cache_dir = Path("/vol/eval_700m_swarm_v1")
    cache_dir.mkdir(parents=True, exist_ok=True)
    bf16_ckpt = cache_dir / "model_bf16_step5700.pt"
    val_path = cache_dir / "val.bin"
    out_json = cache_dir / "eval_step5700.json"

    hf_token = os.environ.get("HF_TOKEN", "").strip()
    if not hf_token:
        raise RuntimeError("HF_TOKEN missing in Modal secret.")

    # 1. Download val.bin (read-only)
    if not val_path.exists():
        log("Downloading val.bin (read-only) from HF dataset...")
        dl = hf_hub_download(
            repo_id=DATASET_REPO,
            repo_type="dataset",
            filename=VAL_FILE,
            token=hf_token,
            local_dir="/tmp/hs_val",
        )
        shutil.copy2(dl, val_path)
        vol.commit()
    log(f"val.bin ready: {val_path.stat().st_size / 1e6:.2f} MB")

    # 2. Download ckpt_latest.pt (read-only) and cache compact BF16 weights on /vol
    meta = {}
    if not bf16_ckpt.exists():
        tmp_ckpt = Path("/tmp/ckpt_latest.pt")
        log("Downloading ckpt_latest.pt (read-only) from HF Bucket...")
        env = dict(os.environ)
        env["HF_TOKEN"] = hf_token
        r = subprocess.run(
            ["hf", "buckets", "cp", BUCKET_CKPT, str(tmp_ckpt)],
            env=env,
            check=False,
        )
        if r.returncode != 0 or not tmp_ckpt.exists():
            raise RuntimeError(f"hf buckets cp failed with exit code {r.returncode}")
        log(f"Downloaded {tmp_ckpt.stat().st_size / 1e9:.2f} GB; extracting clean BF16 weights...")
        blob = torch.load(tmp_ckpt, map_location="cpu", weights_only=False)
        clean_sd = {k: v.to(torch.bfloat16) if v.is_floating_point() else v for k, v in _clean_state_dict(blob["model"]).items()}
        meta = {
            "step": int(blob.get("step", -1)),
            "tokens_seen": int(blob.get("tokens_seen", -1)),
            "cfg": dict(blob.get("cfg", {})),
        }
        torch.save({"model": clean_sd, **meta}, bf16_ckpt)
        tmp_ckpt.unlink(missing_ok=True)
        del blob, clean_sd
        vol.commit()
        log(f"Cached compact BF16 weights ({bf16_ckpt.stat().st_size / 1e9:.2f} GB) at {bf16_ckpt}")

    blob = torch.load(bf16_ckpt, map_location="cpu", weights_only=False)
    meta = {
        "step": int(blob.get("step", -1)),
        "tokens_seen": int(blob.get("tokens_seen", -1)),
        "cfg": dict(blob.get("cfg", {})),
    }
    cfg = dict(meta["cfg"])
    if not cfg:
        cfg = dict(
            vocab_size=151936,
            d_model=1536,
            n_layers=10,
            n_heads=12,
            d_ff=6144,
            n_agents=4,
            max_loops=4,
            attn_type="tala",
            tala_d_base=768,
            tala_d_stage=192,
            use_rope=True,
            d_rope=32,
            rope_theta=500000.0,
            max_len=2048,
        )
    model = HydraStream2DModel(arch="swarm", **cfg)
    model.load_state_dict(blob["model"], strict=True)
    del blob
    model = model.to(device=device, dtype=torch.bfloat16).eval()
    n_params = sum(p.numel() for p in model.parameters())
    log(f"Loaded HydraStream-2D-Swarm | step={meta['step']} | tokens={meta['tokens_seen']:,} | params={n_params:,}")

    # Load held-out val sequences
    arr = np.memmap(val_path, dtype=np.uint16, mode="r")
    stride = seq_len + 1
    max_seqs = min(n_val_seqs, (len(arr) - 1) // stride)
    val_seqs = torch.from_numpy(
        np.stack([arr[i * stride : i * stride + stride].astype(np.int64) for i in range(max_seqs)])
    )
    log(f"Evaluating on {max_seqs} held-out val.bin sequences x {seq_len} tokens ({max_seqs * seq_len:,} tokens)...")

    # Helper: memory-safe CE on (B, L) without FP32 (B*L, V) spike
    @torch.no_grad()
    def eval_val_ppl(n_loops: int, mode_k: int, bs: int = 4) -> dict:
        total_nll = 0.0
        total_tok = 0
        for i in range(0, max_seqs, bs):
            batch = val_seqs[i : i + bs].to(device)
            x, y = batch[:, :-1], batch[:, 1:]
            outs, _ = model.forward_all_loops(x, mode_k=mode_k, n_loops=n_loops, head_loops=(n_loops - 1,))
            logits = outs[-1]
            # Chunked CE over sequence positions
            b, l, v = logits.shape
            flat_l = logits.reshape(-1, v)
            flat_y = y.reshape(-1)
            for c0 in range(0, flat_l.shape[0], 512):
                lc = flat_l[c0 : c0 + 512].float()
                yc = flat_y[c0 : c0 + 512]
                total_nll += float(F.cross_entropy(lc, yc, reduction="sum").item())
                total_tok += int(yc.numel())
            del outs, logits
        mean_nll = total_nll / max(1, total_tok)
        return {"nll": round(mean_nll, 4), "ppl": round(math.exp(min(20.0, mean_nll)), 3)}

    ppl_grid = {}
    configs = [
        ("T1_k0", 1, 0),
        ("T1_k1", 1, 1),
        ("T1_k2", 1, 2),
        ("T2_k0", 2, 0),
        ("T2_k1", 2, 1),
        ("T2_k2", 2, 2),
        ("T4_k2", 4, 2),
    ]
    for name, lp, mk in configs:
        res = eval_val_ppl(lp, mk, bs=4 if lp <= 2 else 2)
        ppl_grid[name] = res
        log(f"  [val.bin] {name:6s} -> loss={res['nll']:.4f} | PPL={res['ppl']:.3f}")

    # 3. Draft alignment (T1 -> T2) on first 16 val sequences (32k tokens)
    @torch.no_grad()
    def eval_draft_alignment(draft_k: int) -> dict:
        n_match1 = 0
        n_match5 = 0
        kl_sum = 0.0
        n_tok = 0
        for i in range(0, min(16, max_seqs), 2):
            x = val_seqs[i : i + 2, :-1].to(device)
            out_t, _ = model.forward_all_loops(x, mode_k=2, n_loops=2, head_loops=(1,))
            out_d, _ = model.forward_all_loops(x, mode_k=draft_k, n_loops=1, head_loops=(0,))
            lt = out_t[-1].reshape(-1, cfg["vocab_size"])
            ld = out_d[-1].reshape(-1, cfg["vocab_size"])
            for c0 in range(0, lt.shape[0], 512):
                tc = lt[c0 : c0 + 512].float()
                dc = ld[c0 : c0 + 512].float()
                t_top1 = tc.argmax(dim=-1)
                d_top1 = dc.argmax(dim=-1)
                d_top5 = dc.topk(5, dim=-1).indices
                n_match1 += int((t_top1 == d_top1).sum().item())
                n_match5 += int((d_top5 == t_top1[:, None]).any(dim=-1).sum().item())
                # Top-64 KL
                vals, idx = tc.topk(64, dim=-1)
                p = F.softmax(vals, dim=-1)
                q_log = F.log_softmax(dc.gather(-1, idx), dim=-1)
                kl_sum += float((p * (p.clamp_min(1e-9).log() - q_log)).sum(dim=-1).sum().item())
                n_tok += int(t_top1.numel())
            del out_t, out_d
        return {
            "draft_alpha_top1": round(100.0 * n_match1 / max(1, n_tok), 2),
            "draft_top5_hit": round(100.0 * n_match5 / max(1, n_tok), 2),
            "top64_kl": round(kl_sum / max(1, n_tok), 4),
        }

    draft_align = {
        "T1_k2_to_T2_k2": eval_draft_alignment(2),
        "T1_k0_to_T2_k2": eval_draft_alignment(0),
    }
    log(f"  [draft] T1_k2->T2_k2: {draft_align['T1_k2_to_T2_k2']}")
    log(f"  [draft] T1_k0->T2_k2: {draft_align['T1_k0_to_T2_k2']}")

    # 4. Real cached TALA decode benchmark (prefill=256, gen=128) & KV cache bytes
    @torch.no_grad()
    def bench_decode(n_loops: int, prefill_len: int = 256, gen_len: int = 128) -> dict:
        prompt = val_seqs[0:1, :prefill_len].to(device)
        # Warmup
        kv_w: dict = {}
        outs, _ = model.forward_all_loops(prompt, mode_k=2, n_loops=n_loops, kv_state=kv_w, pos_offset=0, head_loops=(n_loops - 1,), last_token_only=True)
        tok = outs[-1].argmax(dim=-1)
        for s in range(8):
            outs, _ = model.forward_all_loops(tok, mode_k=2, n_loops=n_loops, kv_state=kv_w, pos_offset=prefill_len + s, head_loops=(n_loops - 1,), last_token_only=True)
            tok = outs[-1].argmax(dim=-1)
        torch.cuda.synchronize()

        kv: dict = {}
        t_p0 = time.perf_counter()
        outs, _ = model.forward_all_loops(prompt, mode_k=2, n_loops=n_loops, kv_state=kv, pos_offset=0, head_loops=(n_loops - 1,), last_token_only=True)
        torch.cuda.synchronize()
        t_prefill = time.perf_counter() - t_p0
        tok = outs[-1].argmax(dim=-1)

        t_g0 = time.perf_counter()
        for s in range(gen_len):
            outs, _ = model.forward_all_loops(tok, mode_k=2, n_loops=n_loops, kv_state=kv, pos_offset=prefill_len + s, head_loops=(n_loops - 1,), last_token_only=True)
            tok = outs[-1].argmax(dim=-1)
        torch.cuda.synchronize()
        t_gen = time.perf_counter() - t_g0

        kv_bytes = model.kv_cache_nbytes(kv)
        total_len = prefill_len + gen_len
        mha_bytes = 2 * cfg["d_model"] * cfg["n_layers"] * n_loops * total_len * 2  # bf16
        return {
            "prefill_ms": round(t_prefill * 1000.0, 2),
            "decode_tok_s": round(gen_len / max(1e-6, t_gen), 1),
            "kv_kb_at_384tok": round(kv_bytes / 1024.0, 1),
            "mha_equiv_kb_at_384tok": round(mha_bytes / 1024.0, 1),
            "kv_compression_x": round(mha_bytes / max(1, kv_bytes), 2),
        }

    decode_bench = {
        "T1_k2": bench_decode(1),
        "T2_k2": bench_decode(2),
        "T4_k2": bench_decode(4),
    }
    for k, v in decode_bench.items():
        log(f"  [decode] {k}: {v['decode_tok_s']} tok/s | KV={v['kv_kb_at_384tok']} KB ({v['kv_compression_x']}x vs MHA)")

    # 5. Zero-shot Multiple-Choice Benchmarks (PIQA, ARC-Easy, HellaSwag)
    tok_hf = AutoTokenizer.from_pretrained(TOKENIZER_ID)

    @torch.no_grad()
    def score_continuation(prompt_ids: list[int], cont_ids: list[int], n_loops: int) -> float:
        if not cont_ids:
            return -1e9
        full = (prompt_ids + cont_ids)[-seq_len:]
        c_len = min(len(cont_ids), len(full) - 1)
        if c_len <= 0:
            return -1e9
        x = torch.tensor([full[:-1]], dtype=torch.long, device=device)
        y = torch.tensor([full[1:]], dtype=torch.long, device=device)
        outs, _ = model.forward_all_loops(x, mode_k=2, n_loops=n_loops, head_loops=(n_loops - 1,))
        logits = outs[-1][0, -c_len:, :].float()
        targets = y[0, -c_len:]
        lp = F.log_softmax(logits, dim=-1).gather(-1, targets[:, None]).squeeze(-1)
        return float(lp.mean().item())  # length-normalized log-prob (acc_norm)

    def eval_mc(name: str, items: list[tuple[str, list[str], int]]) -> dict:
        res = {}
        for lp in (1, 2):
            correct = 0
            for prompt, choices, gold in items:
                p_ids = tok_hf.encode(prompt, add_special_tokens=False)
                scores = [score_continuation(p_ids, tok_hf.encode(" " + c.strip(), add_special_tokens=False), lp) for c in choices]
                if int(np.argmax(scores)) == gold:
                    correct += 1
            res[f"T{lp}"] = round(100.0 * correct / max(1, len(items)), 2)
        log(f"  [MC {name} n={len(items)}] T1={res['T1']}% | T2={res['T2']}% (delta={res['T2']-res['T1']:+.2f} pts)")
        return res

    mc_results = {}
    try:
        ds_arc = load_dataset("allenai/ai2_arc", "ARC-Easy", split=f"test[:{n_mc}]")
        arc_items = []
        for ex in ds_arc:
            labels = ex["choices"]["label"]
            texts = ex["choices"]["text"]
            if ex["answerKey"] in labels:
                arc_items.append((f"Question: {ex['question']}\nAnswer:", texts, labels.index(ex["answerKey"])))
        mc_results["arc_easy_acc_norm"] = eval_mc("ARC-Easy", arc_items)
    except Exception as e:
        log(f"  [MC ARC-Easy skipped: {e}]")

    try:
        ds_hs = load_dataset("Rowan/hellaswag", split=f"validation[:{n_mc}]")
        hs_items = [
            (f"{ex['activity_label']}: {ex['ctx']}", list(ex["endings"]), int(ex["label"]))
            for ex in ds_hs
            if str(ex["label"]).isdigit()
        ]
        mc_results["hellaswag_acc_norm"] = eval_mc("HellaSwag", hs_items)
    except Exception as e:
        log(f"  [MC HellaSwag skipped: {e}]")

    try:
        ds_sciq = load_dataset("allenai/sciq", split=f"test[:{n_mc}]")
        sciq_items = [
            (
                f"Question: {ex['question']}\nAnswer:",
                [ex["correct_answer"], ex["distractor1"], ex["distractor2"], ex["distractor3"]],
                0,
            )
            for ex in ds_sciq
        ]
        mc_results["sciq_acc_norm"] = eval_mc("SciQ", sciq_items)
    except Exception as e:
        log(f"  [MC SciQ skipped: {e}]")

    # 6. Qualitative generation samples (greedy, 100 tokens, T=1 vs T=2)
    @torch.no_grad()
    def generate_greedy(prompt_text: str, n_loops: int, max_new: int = 100) -> str:
        ids = tok_hf.encode(prompt_text, add_special_tokens=False)
        x = torch.tensor([ids], dtype=torch.long, device=device)
        kv: dict = {}
        outs, _ = model.forward_all_loops(x, mode_k=2, n_loops=n_loops, kv_state=kv, pos_offset=0, head_loops=(n_loops - 1,), last_token_only=True)
        tok = outs[-1].argmax(dim=-1)
        gen_ids = [int(tok.item())]
        for s in range(max_new - 1):
            outs, _ = model.forward_all_loops(tok, mode_k=2, n_loops=n_loops, kv_state=kv, pos_offset=len(ids) + s, head_loops=(n_loops - 1,), last_token_only=True)
            tok = outs[-1].argmax(dim=-1)
            tid = int(tok.item())
            gen_ids.append(tid)
            if tid == tok_hf.eos_token_id:
                break
        return tok_hf.decode(gen_ids, skip_special_tokens=True)

    prompts = {
        "python_code": "def binary_search(arr, target):\n    \"\"\"Return the index of target in sorted list arr, or -1 if not found.\"\"\"\n",
        "math_reasoning": "Problem: A train travels 120 km in 1.5 hours. What is its average speed in km/h?\nSolution: To find the average speed,",
        "cs_explanation": "In computer architecture, a CPU cache miss occurs when",
    }
    samples = {}
    for pname, ptext in prompts.items():
        samples[pname] = {
            "T1": generate_greedy(ptext, 1, max_new=96),
            "T2": generate_greedy(ptext, 2, max_new=96),
        }
        log(f"\n--- SAMPLE [{pname}] (T=2) ---\n{ptext}{samples[pname]['T2'][:320]}")

    report = {
        "meta": {**meta, "n_params": n_params, "elapsed_s": round(time.time() - t0, 1)},
        "val_ppl": ppl_grid,
        "draft_alignment": draft_align,
        "decode_bench": decode_bench,
        "mc_benchmarks": mc_results,
        "samples": samples,
    }
    tmp_out = out_json.with_suffix(".tmp")
    tmp_out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    tmp_out.replace(out_json)
    vol.commit()
    log(f"Saved full report -> {out_json} ({report['meta']['elapsed_s']}s total)")
    return report


@app.local_entrypoint()
def main(spawn: bool = False) -> None:
    if spawn:
        fc = eval_700m_swarm.spawn()
        print(f"Spawned Modal L4 read-only eval: {fc.object_id}")
    else:
        rep = eval_700m_swarm.remote()
        print(json.dumps(rep["val_ppl"], indent=2))
