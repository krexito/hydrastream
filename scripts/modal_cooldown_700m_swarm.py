"""100-step Multi-Width + Top-64 Draft-KL Cooldown on Modal 1x H100 for `HydraStream-2D-Swarm 745M`.

- Reads cached `/vol/eval_700m_swarm_v1/model_bf16_step5700.pt` (NEVER touches `ckpt_latest.pt` in HF Bucket).
- Trains 100 steps (52.4M unseen tokens from `train_0004.bin`) with:
    * 5-step warmup (0 -> 3e-4) + cosine decay (3e-4 -> 0) for clean AdamW spin-up
    * Multi-Width (`T2_k2`, `T2_k1`, `T1_k0`) + exact chunked Top-64 Draft-KL (`T2_k2 -> T1_k0`)
    * LigerFusedLinearCrossEntropyLoss + per-block `torch.compile`
    * Budget guardrail: `--max-minutes 32` (~$2.10 max on H100)
- Saves cooled weights to `/vol/eval_700m_swarm_v1/model_bf16_t2_cooldown100.pt`
  and uploads to NEW bucket path `700m_swarm_v1/model_bf16_t2_cooldown100.pt`.
- Runs the identical held-out benchmark suite (val.bin PPL, draft_alpha, ARC-Easy/HellaSwag/SciQ, samples)
  and saves `/vol/eval_700m_swarm_v1/eval_t2_cooldown100.json`.

Launch (mandatory `--spawn` pattern):
  python -m modal run --detach scripts/modal_cooldown_700m_swarm.py --spawn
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

APP_NAME = "hydrastream-cooldown-700m-swarm"
VOL_NAME = "hydrastream-vol"
DATASET_REPO = "krexito/hydrastream-private"
TRAIN_SHARD = "shards/reasoning_20b/train_0004.bin"
BUCKET_NEW_DST = "hf://buckets/krexito/hydrastream-checkpoints/700m_swarm_v1/model_bf16_t2_cooldown100.pt"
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
        "liger-kernel",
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


@app.function(
    gpu="H100",
    timeout=45 * 60,
    volumes={"/vol": vol},
    secrets=[hf_secret],
)
def cooldown_and_eval(
    total_steps: int = 100,
    micro_bs: int = 8,
    grad_accum: int = 32,
    seq_len: int = 2048,
    peak_lr: float = 3e-4,
    warmup_steps: int = 5,
    max_train_minutes: float = 32.0,
) -> dict:
    import numpy as np
    import torch
    import torch.nn.functional as F
    from datasets import load_dataset
    from huggingface_hub import hf_hub_download
    from liger_kernel.transformers import LigerFusedLinearCrossEntropyLoss
    from transformers import AutoTokenizer

    from hydrastream.core import HydraStream2DModel

    t0 = time.time()
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    def log(msg: str) -> None:
        print(f"[{time.time() - t0:6.1f}s] {msg}", flush=True)

    cache_dir = Path("/vol/eval_700m_swarm_v1")
    base_ckpt = cache_dir / "model_bf16_step5700.pt"
    val_path = cache_dir / "val.bin"
    out_ckpt = cache_dir / "model_bf16_t2_cooldown100.pt"
    out_json = cache_dir / "eval_t2_cooldown100.json"

    if not base_ckpt.exists() or not val_path.exists():
        raise RuntimeError(f"Expected cached {base_ckpt} and {val_path} on /vol.")

    hf_token = os.environ.get("HF_TOKEN", "").strip()
    if not hf_token:
        raise RuntimeError("HF_TOKEN missing in Modal secret.")

    # 1. Download unseen train_0004.bin to /tmp (fast ephemeral NVMe, 1.9 GB)
    shard_path = Path("/tmp/train_0004.bin")
    log("Downloading unseen train_0004.bin from HF dataset...")
    dl = hf_hub_download(
        repo_id=DATASET_REPO,
        repo_type="dataset",
        filename=TRAIN_SHARD,
        token=hf_token,
        local_dir="/tmp/hs_train",
    )
    shutil.copy2(dl, shard_path)
    log(f"train_0004.bin ready: {shard_path.stat().st_size / 1e9:.2f} GB")

    # 2. Load base step-5700 model in FP32 master weights (for clean AdamW) + BF16 autocast
    blob = torch.load(base_ckpt, map_location="cpu", weights_only=False)
    cfg = dict(blob.get("cfg") or {})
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

    raw_model = HydraStream2DModel(arch="swarm", **cfg)
    raw_model.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in blob["model"].items()}, strict=True)
    base_step = int(blob.get("step", 5700))
    base_tokens = int(blob.get("tokens_seen", 5976883200))
    del blob
    raw_model = raw_model.to(device)
    n_params = sum(p.numel() for p in raw_model.parameters())
    log(f"Loaded step={base_step} ({base_tokens/1e9:.3f}B tok, {n_params/1e6:.1f}M params) on H100")

    # Compile each HydraBlock individually (fast compile, zero T=1/T=2 recompile)
    log("Compiling HydraBlocks individually with torch.compile...")
    for i in range(len(raw_model.layers)):
        raw_model.layers[i] = torch.compile(raw_model.layers[i])

    liger_ce = LigerFusedLinearCrossEntropyLoss()
    opt = torch.optim.AdamW(raw_model.parameters(), lr=peak_lr, betas=(0.9, 0.95), weight_decay=0.1, fused=True)

    def forward_hidden(x: torch.Tensor, mode_k: int, n_loops: int) -> tuple[torch.Tensor, torch.Tensor]:
        b, t = x.shape
        pos = torch.arange(0, t, device=x.device)
        h = raw_model.tok_emb(x)
        if raw_model.pos_emb is not None:
            h = h + raw_model.pos_emb(pos)[None, :, :]
        c_base = raw_model.tala_base_out_norm(raw_model.tala_base_proj(raw_model.tala_base_in_norm(h)))
        base_kvs = [blk.attn.decode_base_kv(c_base) for blk in raw_model.layers]
        z: torch.Tensor | None = None
        aux_l: list[torch.Tensor] = []
        for lp in range(n_loops):
            h = h + raw_model.loop_emb[lp]
            for li, blk in enumerate(raw_model.layers):
                h, z = blk(h, z, mode_k=mode_k, base_kv=base_kvs[li], pos_ids=pos)
                if blk.mlp.last_aux_loss is not None:
                    aux_l.append(blk.mlp.last_aux_loss)
        out_h = raw_model.norm(h if z is None else (h + z))
        aux = sum(aux_l) / float(len(aux_l)) if aux_l else torch.tensor(0.0, device=x.device)
        return out_h, aux

    def chunked_topk_kl_loss(
        h_student: torch.Tensor,
        h_teacher_det: torch.Tensor,
        head_weight: torch.Tensor,
        k: int = 64,
        chunk_size: int = 512,
    ) -> torch.Tensor:
        """Exact Top-K Draft-KL without materializing full (B*L, V) logits in VRAM."""
        hs = h_student.reshape(-1, h_student.shape[-1])
        ht = h_teacher_det.reshape(-1, h_teacher_det.shape[-1])
        n = hs.shape[0]
        kl_sum = torch.zeros((), device=hs.device, dtype=torch.float32)
        for c0 in range(0, n, chunk_size):
            with torch.no_grad():
                lt = F.linear(ht[c0 : c0 + chunk_size], head_weight).float()
                t_vals, t_idx = lt.topk(k, dim=-1)
                p = F.softmax(t_vals, dim=-1)
                log_p = F.log_softmax(t_vals, dim=-1)
            ls = F.linear(hs[c0 : c0 + chunk_size], head_weight).float()
            # Gather student logits at teacher's top-k indices and normalize over top-k
            s_top = ls.gather(-1, t_idx)
            log_q = F.log_softmax(s_top, dim=-1)
            kl_sum = kl_sum + (p * (log_p - log_q)).sum()
        return kl_sum / float(n)

    # Sequential contiguous chunks from unseen train_0004.bin (no overlap)
    train_arr = np.memmap(shard_path, dtype=np.uint16, mode="r")
    stride = seq_len + 1
    n_avail_seqs = (len(train_arr) - 1) // stride
    rng = np.random.default_rng(2026)
    perm = rng.permutation(n_avail_seqs)
    cursor = 0

    def next_batch() -> tuple[torch.Tensor, torch.Tensor]:
        nonlocal cursor
        idxs = perm[cursor : cursor + micro_bs]
        cursor += micro_bs
        if len(idxs) < micro_bs:
            cursor = 0
            idxs = perm[0:micro_bs]
            cursor = micro_bs
        buf = np.stack([train_arr[i * stride : i * stride + stride].astype(np.int64) for i in idxs])
        t = torch.from_numpy(buf).to(device, non_blocking=True)
        return t[:, :-1], t[:, 1:]

    def lr_for_step(step: int) -> float:
        if step <= warmup_steps:
            return peak_lr * (step / float(max(1, warmup_steps)))
        p = (step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.5 * peak_lr * (1.0 + math.cos(math.pi * min(1.0, p)))

    toks_per_step = micro_bs * grad_accum * seq_len
    log(f"Starting cooldown: {total_steps} steps x {toks_per_step:,} tok/step = {total_steps * toks_per_step / 1e6:.1f}M unseen tokens")

    t_train0 = time.time()
    inv_ga = 1.0 / float(grad_accum)
    amp_ctx = torch.amp.autocast("cuda", dtype=torch.bfloat16)
    steps_done = 0
    raw_model.train()

    for step in range(1, total_steps + 1):
        lr = lr_for_step(step)
        for pg in opt.param_groups:
            pg["lr"] = lr

        opt.zero_grad(set_to_none=True)
        l_t2_acc = 0.0
        l_t1_acc = 0.0
        l_kl_acc = 0.0
        l_k1_acc = 0.0

        for _ in range(grad_accum):
            x, y = next_batch()
            y_flat = y.reshape(-1)

            # 1) Teacher pass: T=2, k=2
            with amp_ctx:
                h_t2, aux2 = forward_hidden(x, mode_k=2, n_loops=2)
                ce2 = liger_ce(raw_model.head.weight, h_t2.reshape(-1, h_t2.shape[-1]), y_flat)
                loss_t2 = ce2 + 0.01 * aux2
            (0.50 * inv_ga * loss_t2).backward()
            h_t2_det = h_t2.detach()
            l_t2_acc += float(ce2.item()) * inv_ga
            del h_t2, loss_t2, ce2

            # 2) Draft pass: T=1, k=0 + exact chunked Top-64 Draft-KL from T2_k2
            with amp_ctx:
                h_t1, _ = forward_hidden(x, mode_k=0, n_loops=1)
                ce1 = liger_ce(raw_model.head.weight, h_t1.reshape(-1, h_t1.shape[-1]), y_flat)
                kl = chunked_topk_kl_loss(h_t1, h_t2_det, raw_model.head.weight, k=64, chunk_size=512)
                loss_d = 0.25 * ce1 + 0.50 * kl
            (inv_ga * loss_d).backward()
            l_t1_acc += float(ce1.item()) * inv_ga
            l_kl_acc += float(kl.item()) * inv_ga
            del h_t1, h_t2_det, ce1, kl, loss_d

            # 3) Mid-width pass: T=2, k=1
            with amp_ctx:
                h_k1, aux1 = forward_hidden(x, mode_k=1, n_loops=2)
                ce_k1 = liger_ce(raw_model.head.weight, h_k1.reshape(-1, h_k1.shape[-1]), y_flat)
                loss_k1 = ce_k1 + 0.01 * aux1
            (0.25 * inv_ga * loss_k1).backward()
            l_k1_acc += float(ce_k1.item()) * inv_ga
            del h_k1, ce_k1, loss_k1

        torch.nn.utils.clip_grad_norm_(raw_model.parameters(), 1.0)
        opt.step()
        steps_done = step

        if step == 1 or step % 5 == 0 or step == total_steps:
            dt = max(1e-3, time.time() - t_train0)
            tps = (step * toks_per_step) / dt
            log(
                f"step {step:3d}/{total_steps} | lr={lr:.2e} | T2_k2={l_t2_acc:.3f} | T1_k0={l_t1_acc:.3f} | "
                f"KL={l_kl_acc:.3f} | T2_k1={l_k1_acc:.3f} | {tps:,.0f} tok/s"
            )

        if (time.time() - t_train0) / 60.0 >= max_train_minutes:
            log(f"Reached max_train_minutes={max_train_minutes:.1f} at step {step}; stopping cleanly.")
            break

    train_elapsed = time.time() - t_train0
    total_tokens_after = base_tokens + steps_done * toks_per_step

    # 3. Save clean BF16 weights to /vol (separate file; ckpt_latest.pt untouched!)
    clean_sd = {
        k.replace("_orig_mod.", ""): (v.detach().cpu().to(torch.bfloat16) if v.is_floating_point() else v.detach().cpu())
        for k, v in raw_model.state_dict().items()
    }
    meta = {
        "base_step": base_step,
        "cooldown_steps": steps_done,
        "tokens_seen": total_tokens_after,
        "cfg": cfg,
        "n_params": n_params,
        "train_elapsed_s": round(train_elapsed, 1),
    }
    torch.save({"model": clean_sd, **meta}, out_ckpt)
    vol.commit()
    log(f"Saved cooled BF16 weights -> {out_ckpt} ({out_ckpt.stat().st_size / 1e9:.2f} GB)")

    # Upload to NEW bucket path (never touches ckpt_latest.pt)
    env = dict(os.environ)
    env["HF_TOKEN"] = hf_token
    r = subprocess.run(["hf", "buckets", "cp", str(out_ckpt), BUCKET_NEW_DST], env=env, check=False)
    log(f"Bucket upload to NEW path {BUCKET_NEW_DST}: exit={r.returncode}")

    # 4. Run identical held-out benchmark suite (uncompiled clean BF16 model)
    del opt, raw_model
    torch.cuda.empty_cache()

    model = HydraStream2DModel(arch="swarm", **cfg)
    model.load_state_dict(clean_sd, strict=True)
    del clean_sd
    model = model.to(device=device, dtype=torch.bfloat16).eval()

    arr = np.memmap(val_path, dtype=np.uint16, mode="r")
    max_seqs = min(64, (len(arr) - 1) // stride)
    val_seqs = torch.from_numpy(
        np.stack([arr[i * stride : i * stride + stride].astype(np.int64) for i in range(max_seqs)])
    )

    @torch.no_grad()
    def eval_val_ppl(n_loops: int, mode_k: int, bs: int = 8) -> dict:
        total_nll = 0.0
        total_tok = 0
        for i in range(0, max_seqs, bs):
            batch = val_seqs[i : i + bs].to(device)
            x, y = batch[:, :-1], batch[:, 1:]
            outs, _ = model.forward_all_loops(x, mode_k=mode_k, n_loops=n_loops, head_loops=(n_loops - 1,))
            flat_l = outs[-1].reshape(-1, cfg["vocab_size"])
            flat_y = y.reshape(-1)
            for c0 in range(0, flat_l.shape[0], 512):
                total_nll += float(F.cross_entropy(flat_l[c0 : c0 + 512].float(), flat_y[c0 : c0 + 512], reduction="sum").item())
                total_tok += int(flat_y[c0 : c0 + 512].numel())
            del outs
        mean_nll = total_nll / max(1, total_tok)
        return {"nll": round(mean_nll, 4), "ppl": round(math.exp(min(20.0, mean_nll)), 3)}

    ppl_grid = {}
    for name, lp, mk in [("T1_k0", 1, 0), ("T1_k1", 1, 1), ("T1_k2", 1, 2), ("T2_k0", 2, 0), ("T2_k1", 2, 1), ("T2_k2", 2, 2), ("T4_k2", 4, 2)]:
        res = eval_val_ppl(lp, mk, bs=8 if lp <= 2 else 4)
        ppl_grid[name] = res
        log(f"  [val.bin AFTER] {name:6s} -> loss={res['nll']:.4f} | PPL={res['ppl']:.3f}")

    @torch.no_grad()
    def eval_draft_alignment(draft_k: int) -> dict:
        n_match1 = 0
        n_match5 = 0
        kl_sum = 0.0
        n_tok = 0
        for i in range(0, min(16, max_seqs), 4):
            x = val_seqs[i : i + 4, :-1].to(device)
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
    log(f"  [draft AFTER] T1_k0->T2_k2: {draft_align['T1_k0_to_T2_k2']}")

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
        return float(lp.mean().item())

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
        log(f"  [MC AFTER {name} n={len(items)}] T1={res['T1']}% | T2={res['T2']}%")
        return res

    mc_results = {}
    ds_arc = load_dataset("allenai/ai2_arc", "ARC-Easy", split="test[:200]")
    arc_items = [
        (f"Question: {ex['question']}\nAnswer:", ex["choices"]["text"], ex["choices"]["label"].index(ex["answerKey"]))
        for ex in ds_arc
        if ex["answerKey"] in ex["choices"]["label"]
    ]
    mc_results["arc_easy_acc_norm"] = eval_mc("ARC-Easy", arc_items)

    ds_hs = load_dataset("Rowan/hellaswag", split="validation[:200]")
    hs_items = [
        (f"{ex['activity_label']}: {ex['ctx']}", list(ex["endings"]), int(ex["label"]))
        for ex in ds_hs
        if str(ex["label"]).isdigit()
    ]
    mc_results["hellaswag_acc_norm"] = eval_mc("HellaSwag", hs_items)

    ds_sciq = load_dataset("allenai/sciq", split="test[:200]")
    sciq_items = [
        (f"Question: {ex['question']}\nAnswer:", [ex["correct_answer"], ex["distractor1"], ex["distractor2"], ex["distractor3"]], 0)
        for ex in ds_sciq
    ]
    mc_results["sciq_acc_norm"] = eval_mc("SciQ", sciq_items)

    @torch.no_grad()
    def generate_greedy(prompt_text: str, n_loops: int, max_new: int = 96) -> str:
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
    samples = {
        pname: {"T1": generate_greedy(ptext, 1, 96), "T2": generate_greedy(ptext, 2, 96)}
        for pname, ptext in prompts.items()
    }

    report = {
        "meta": {**meta, "total_elapsed_s": round(time.time() - t0, 1)},
        "val_ppl": ppl_grid,
        "draft_alignment": draft_align,
        "mc_benchmarks": mc_results,
        "samples": samples,
    }
    tmp = out_json.with_suffix(".tmp")
    tmp.write_text(json.dumps(report, indent=2), encoding="utf-8")
    tmp.replace(out_json)
    vol.commit()
    log(f"=== ALL DONE ({report['meta']['total_elapsed_s']}s total) ===")
    return report


@app.local_entrypoint()
def main(spawn: bool = False) -> None:
    if spawn:
        fc = cooldown_and_eval.spawn()
        print(f"Spawned Modal H100 100-step cooldown + eval: {fc.object_id}")
    else:
        rep = cooldown_and_eval.remote()
        print(json.dumps(rep["val_ppl"], indent=2))
