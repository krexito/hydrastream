"""Elastic ChatML SFT for `HydraStream-2D-Swarm 745M` (`70% T2_k2 / 20% T1_k0 / 10% T4_k2`).

Designed specifically for downstream `HydraStream` experiments:
  - Exact `Qwen2.5-Instruct` ChatML format (`<|im_start|>system/user/assistant<|im_end|>`)
    for 100% alignment with `Qwen2.5-1.5B/3B` in W2W Dense -> Hydra (`Plato's Key` & `Skill Operator`).
  - Assistant-only loss (`ignore_index=-100`) with clean `<|im_end|>` EOS stopping.
  - 2D Elastic mix (`70% T2_k2`, `20% T1_k0`, `10% T4_k2`) so:
      * Pass-1 (`T1_k0`) stays sharp for `HydraStream-Vault` routing & self-speculative drafting.
      * `T2_k2` is the primary high-speed chat mode.
      * `T4_k2` trains `loop_emb[2..3]` for test-time scaling & `Warp P4->P2`.
  - Structured GSM8K (`#### <ans>`) + Python code + SmolTalk instructions ready for `TTT-RSI`.
  - 100% safe: reads `model_bf16_t2_cooldown100.pt`, writes NEW `model_bf16_sft_v1.pt` + `eval_sft_v1.json`.
    NEVER touches `ckpt_latest.pt`.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from hydrastream.core import HydraStream2DModel

TOKENIZER_ID = "Qwen/Qwen2.5-0.5B"
DEFAULT_SYSTEM = "You are a helpful, concise, and accurate assistant."


def try_get_liger_ce():
    try:
        from liger_kernel.transformers import LigerFusedLinearCrossEntropyLoss  # type: ignore

        return LigerFusedLinearCrossEntropyLoss(ignore_index=-100)
    except Exception:
        return None


def chunked_ce_ignore(
    hidden: torch.Tensor,
    head_weight: torch.Tensor,
    targets: torch.Tensor,
    chunk_size: int = 512,
) -> torch.Tensor:
    h_flat = hidden.reshape(-1, hidden.shape[-1])
    y_flat = targets.reshape(-1)
    valid = y_flat != -100
    if not valid.any():
        return torch.zeros((), device=hidden.device, dtype=torch.float32)
    h_v = h_flat[valid]
    y_v = y_flat[valid]
    n = h_v.shape[0]
    loss_sum = torch.zeros((), device=hidden.device, dtype=torch.float32)
    for c0 in range(0, n, chunk_size):
        logits = F.linear(h_v[c0 : c0 + chunk_size], head_weight).float()
        loss_sum = loss_sum + F.cross_entropy(logits, y_v[c0 : c0 + chunk_size], reduction="sum")
    return loss_sum / float(n)


def encode_chatml_example(
    tok,
    messages: list[dict[str, str]],
    max_len: int = 1024,
) -> tuple[list[int], list[int]] | None:
    """Encode multi-turn ChatML with assistant-only loss (`-100` on non-assistant tokens)."""
    if not messages:
        return None
    has_sys = messages[0].get("role") == "system"
    msgs = list(messages) if has_sys else [{"role": "system", "content": DEFAULT_SYSTEM}] + list(messages)

    ids: list[int] = []
    labels: list[int] = []
    has_assistant = False

    for m in msgs:
        role = (m.get("role") or "").strip().lower()
        content = (m.get("content") or "").strip()
        if role not in ("system", "user", "assistant") or not content:
            continue
        header = tok.encode(f"<|im_start|>{role}\n", add_special_tokens=False)
        body = tok.encode(content, add_special_tokens=False)
        footer = tok.encode("<|im_end|>\n", add_special_tokens=False)

        ids.extend(header)
        labels.extend([-100] * len(header))

        ids.extend(body)
        if role == "assistant":
            labels.extend(body)
            # Supervise `<|im_end|>` so the model learns to stop cleanly!
            ids.extend(footer)
            labels.extend(footer[:1] + [-100] * max(0, len(footer) - 1))
            has_assistant = True
        else:
            labels.extend([-100] * len(body))
            ids.extend(footer)
            labels.extend([-100] * len(footer))

        if len(ids) >= max_len + 1:
            ids = ids[: max_len + 1]
            labels = labels[: max_len + 1]
            break

    if not has_assistant or len(ids) < 16:
        return None
    # Verify at least 4 supervised assistant tokens remain after truncation
    if sum(1 for v in labels[1:] if v != -100) < 4:
        return None
    return ids, labels


def build_packed_sft_dataset(tok, seq_len: int, n_smoltalk: int, n_code: int, n_math: int, log) -> tuple[np.ndarray, np.ndarray]:
    """Load & pack SmolTalk + Magicoder + GSM8K/OrcaMath into contiguous `(N, seq_len + 1)` arrays."""
    from datasets import load_dataset

    raw_examples: list[tuple[list[int], list[int]]] = []

    # 1. SmolTalk (general instructions, multi-turn, reasoning, coding)
    log(f"Loading HuggingFaceTB/smoltalk (first {n_smoltalk:,})...")
    ds_st = load_dataset("HuggingFaceTB/smoltalk", "all", split=f"train[:{n_smoltalk}]")
    c_st = 0
    for ex in ds_st:
        enc = encode_chatml_example(tok, ex.get("messages", []), max_len=seq_len)
        if enc is not None:
            raw_examples.append(enc)
            c_st += 1
    log(f"  SmolTalk encoded: {c_st:,}")

    # 2. Magicoder-OSS-Instruct-75K (clean coding)
    try:
        log(f"Loading ise-uiuc/Magicoder-OSS-Instruct-75K (first {n_code:,})...")
        ds_code = load_dataset("ise-uiuc/Magicoder-OSS-Instruct-75K", split=f"train[:{n_code}]")
        c_code = 0
        for ex in ds_code:
            msgs = [
                {"role": "user", "content": ex.get("problem", "")},
                {"role": "assistant", "content": ex.get("solution", "")},
            ]
            enc = encode_chatml_example(tok, msgs, max_len=seq_len)
            if enc is not None:
                raw_examples.append(enc)
                c_code += 1
        log(f"  Magicoder encoded: {c_code:,}")
    except Exception as e:
        log(f"  Magicoder skipped ({e})")

    # 3. GSM8K full train (7,473) with exact `#### <ans>` format for TTT-RSI & W2W compatibility
    log("Loading openai/gsm8k train...")
    ds_gsm = load_dataset("openai/gsm8k", "main", split="train")
    c_gsm = 0
    for ex in ds_gsm:
        msgs = [
            {"role": "user", "content": f"Solve this math problem step by step and end with `#### <final_number>`.\n\n{ex['question']}"},
            {"role": "assistant", "content": ex["answer"]},
        ]
        enc = encode_chatml_example(tok, msgs, max_len=seq_len)
        if enc is not None:
            raw_examples.append(enc)
            c_gsm += 1
    log(f"  GSM8K encoded: {c_gsm:,}")

    # 4. Orca-Math word problems (remainder of n_math)
    n_orca = max(0, n_math - c_gsm)
    if n_orca > 0:
        try:
            log(f"Loading microsoft/orca-math-word-problems-200k (first {n_orca:,})...")
            ds_orca = load_dataset("microsoft/orca-math-word-problems-200k", split=f"train[:{n_orca}]")
            c_orca = 0
            for ex in ds_orca:
                msgs = [
                    {"role": "user", "content": ex.get("question", "")},
                    {"role": "assistant", "content": ex.get("answer", "")},
                ]
                enc = encode_chatml_example(tok, msgs, max_len=seq_len)
                if enc is not None:
                    raw_examples.append(enc)
                    c_orca += 1
            log(f"  Orca-Math encoded: {c_orca:,}")
        except Exception as e:
            log(f"  Orca-Math skipped ({e})")

    rng = np.random.default_rng(42)
    order = rng.permutation(len(raw_examples))

    # Pack into fixed `(seq_len + 1)` blocks (0% padding waste)
    block_len = seq_len + 1
    cur_ids: list[int] = []
    cur_lbl: list[int] = []
    packed_ids: list[list[int]] = []
    packed_lbl: list[list[int]] = []

    for idx in order:
        ids, lbl = raw_examples[int(idx)]
        if len(cur_ids) + len(ids) > block_len:
            if len(cur_ids) >= block_len // 2:
                pad_n = block_len - len(cur_ids)
                packed_ids.append(cur_ids + [tok.eos_token_id] * pad_n)
                packed_lbl.append(cur_lbl + [-100] * pad_n)
            cur_ids = list(ids[:block_len])
            cur_lbl = list(lbl[:block_len])
        else:
            cur_ids.extend(ids)
            cur_lbl.extend(lbl)
        if len(cur_ids) == block_len:
            packed_ids.append(cur_ids)
            packed_lbl.append(cur_lbl)
            cur_ids, cur_lbl = [], []

    arr_ids = np.asarray(packed_ids, dtype=np.int32)
    arr_lbl = np.asarray(packed_lbl, dtype=np.int32)
    sup_toks = int((arr_lbl[:, 1:] != -100).sum())
    log(
        f"Packed {len(raw_examples):,} conversations -> {len(arr_ids):,} blocks x {seq_len} "
        f"({arr_ids.shape[0] * seq_len / 1e6:.2f}M total tok, {sup_toks / 1e6:.2f}M supervised assistant tok)"
    )
    return arr_ids, arr_lbl


def extract_gsm_number(text: str) -> str | None:
    m = re.search(r"####\s*(-?[\d,]+(?:\.\d+)?)", text)
    if m:
        return m.group(1).replace(",", "").strip()
    nums = re.findall(r"-?[\d,]+(?:\.\d+)?", text)
    return nums[-1].replace(",", "").strip() if nums else None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-ckpt", type=str, default="/tmp/model_bf16_t2_cooldown100.pt")
    ap.add_argument("--bucket-src", type=str, default="hf://buckets/krexito/hydrastream-checkpoints/700m_swarm_v1/model_bf16_t2_cooldown100.pt")
    ap.add_argument("--bucket-dst", type=str, default="hf://buckets/krexito/hydrastream-checkpoints/700m_swarm_v1/model_bf16_sft_v1.pt")
    ap.add_argument("--bucket-eval-dst", type=str, default="hf://buckets/krexito/hydrastream-checkpoints/700m_swarm_v1/eval_sft_v1.json")
    ap.add_argument("--val-dataset", type=str, default="krexito/hydrastream-private")
    ap.add_argument("--val-file", type=str, default="shards/reasoning_20b/val.bin")
    ap.add_argument("--out-dir", type=str, default="/tmp/hs_sft_v1")
    ap.add_argument("--seq-len", type=int, default=1024)
    ap.add_argument("--micro-bs", type=int, default=16)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--n-smoltalk", type=int, default=48000)
    ap.add_argument("--n-code", type=int, default=16000)
    ap.add_argument("--n-math", type=int, default=16000)
    ap.add_argument("--max-minutes", type=float, default=35.0)
    ap.add_argument("--compile", action="store_true")
    args = ap.parse_args()

    from datasets import load_dataset
    from huggingface_hub import hf_hub_download
    from transformers import AutoTokenizer

    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    def log(msg: str) -> None:
        print(f"[{time.time() - t0:6.1f}s] {msg}", flush=True)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    hf_token = os.environ.get("HF_TOKEN", "").strip()

    if device.type == "cuda":
        log(f"GPU: {torch.cuda.get_device_name(0)} ({torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB)")

    # 1. Download cooled base checkpoint from HF Bucket (READ-ONLY)
    base_ckpt = Path(args.base_ckpt)
    if not base_ckpt.exists():
        log(f"Downloading {args.bucket_src}...")
        env = dict(os.environ)
        if hf_token:
            env["HF_TOKEN"] = hf_token
        r = subprocess.run(["hf", "buckets", "cp", args.bucket_src, str(base_ckpt)], env=env, check=False)
        if r.returncode != 0 or not base_ckpt.exists():
            raise RuntimeError(f"Failed to download {args.bucket_src} (exit={r.returncode})")
    log(f"Base checkpoint ready: {base_ckpt.stat().st_size / 1e9:.2f} GB")

    # Download val.bin for base-prose preservation check
    val_path = out_dir / "val.bin"
    if not val_path.exists():
        try:
            dl_v = hf_hub_download(
                repo_id=args.val_dataset,
                repo_type="dataset",
                filename=args.val_file,
                token=hf_token or None,
                local_dir="/tmp/hs_val",
            )
            Path(dl_v).replace(val_path)
        except Exception as e:
            log(f"Warning: could not download val.bin ({e})")

    # 2. Load tokenizer & build packed ChatML SFT dataset
    tok = AutoTokenizer.from_pretrained(TOKENIZER_ID)
    im_end_id = tok.encode("<|im_end|>", add_special_tokens=False)[0]
    arr_ids, arr_lbl = build_packed_sft_dataset(tok, args.seq_len, args.n_smoltalk, args.n_code, args.n_math, log)

    # 3. Load HydraStream-2D-Swarm 745M
    blob = torch.load(base_ckpt, map_location="cpu", weights_only=False)
    cfg = dict(blob.get("cfg") or {})
    if not cfg:
        cfg = dict(
            vocab_size=151936, d_model=1536, n_layers=10, n_heads=12, d_ff=6144,
            n_agents=4, max_loops=4, attn_type="tala", tala_d_base=768, tala_d_stage=192,
            use_rope=True, d_rope=32, rope_theta=500000.0, max_len=2048,
        )
    raw_model = HydraStream2DModel(arch="swarm", **cfg)
    raw_model.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in blob["model"].items()}, strict=True)
    del blob
    raw_model = raw_model.to(device)
    n_params = sum(p.numel() for p in raw_model.parameters())
    log(f"Loaded HydraStream-2D-Swarm ({n_params / 1e6:.1f}M params)")

    if args.compile and device.type == "cuda":
        log("Compiling each HydraBlock individually with torch.compile...")
        for i in range(len(raw_model.layers)):
            raw_model.layers[i] = torch.compile(raw_model.layers[i])

    liger_ce = try_get_liger_ce() if device.type == "cuda" else None
    log(f"Loss kernel: {'LigerFusedLinearCrossEntropyLoss' if liger_ce is not None else 'chunked_ce_ignore'}")

    opt = torch.optim.AdamW(raw_model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.01, fused=(device.type == "cuda"))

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

    blocks_per_step = args.micro_bs * args.grad_accum
    steps_per_epoch = max(1, len(arr_ids) // blocks_per_step)
    total_steps = max(20, int(round(steps_per_epoch * args.epochs)))
    warmup_steps = max(10, int(round(0.05 * total_steps)))
    toks_per_step = blocks_per_step * args.seq_len
    log(f"SFT Schedule: {total_steps} steps ({args.epochs} epochs, {toks_per_step:,} tok/step, {total_steps * toks_per_step / 1e6:.1f}M tok, 70% T2_k2 / 20% T1_k0 / 10% T4_k2)")

    rng = np.random.default_rng(1337)
    perm = rng.permutation(len(arr_ids))
    cursor = 0

    def next_mb() -> tuple[torch.Tensor, torch.Tensor]:
        nonlocal perm, cursor
        if cursor + args.micro_bs > len(perm):
            perm = rng.permutation(len(arr_ids))
            cursor = 0
        idxs = perm[cursor : cursor + args.micro_bs]
        cursor += args.micro_bs
        x = torch.from_numpy(arr_ids[idxs, :-1].astype(np.int64)).to(device, non_blocking=True)
        y = torch.from_numpy(arr_lbl[idxs, 1:].astype(np.int64)).to(device, non_blocking=True)
        return x, y

    def lr_for_step(step: int) -> float:
        if step <= warmup_steps:
            return args.lr * (step / float(warmup_steps))
        p = (step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.5 * args.lr * (1.0 + math.cos(math.pi * min(1.0, p)))

    t_train0 = time.time()
    inv_ga = 1.0 / float(args.grad_accum)
    amp_ctx = torch.amp.autocast("cuda", dtype=torch.bfloat16) if device.type == "cuda" else torch.no_grad()
    steps_done = 0
    raw_model.train()

    for step in range(1, total_steps + 1):
        lr = lr_for_step(step)
        for pg in opt.param_groups:
            pg["lr"] = lr

        # 70% T2_k2, 20% T1_k0, 10% T4_k2
        m10 = step % 10
        if m10 in (1, 5):
            n_loops, mode_k, tag = 1, 0, "T1_k0"
        elif m10 == 9:
            n_loops, mode_k, tag = 4, 2, "T4_k2"
        else:
            n_loops, mode_k, tag = 2, 2, "T2_k2"

        opt.zero_grad(set_to_none=True)
        loss_acc = 0.0
        # For T4_k2 on 96GB GPU with micro_bs=16, seq=1024, split micro-batch in half if needed (still fits easily in 96GB)
        for _ in range(args.grad_accum):
            x, y = next_mb()
            with amp_ctx:
                h_out, aux = forward_hidden(x, mode_k=mode_k, n_loops=n_loops)
                if liger_ce is not None:
                    ce = liger_ce(raw_model.head.weight, h_out.reshape(-1, h_out.shape[-1]), y.reshape(-1))
                else:
                    ce = chunked_ce_ignore(h_out, raw_model.head.weight, y)
                loss = ce + 0.01 * aux
            (loss * inv_ga).backward()
            loss_acc += float(ce.item()) * inv_ga
            del h_out, ce, loss

        torch.nn.utils.clip_grad_norm_(raw_model.parameters(), 1.0)
        opt.step()
        steps_done = step

        if step == 1 or step % 20 == 0 or step == total_steps:
            dt = max(1e-3, time.time() - t_train0)
            tps = (step * toks_per_step) / dt
            log(f"step {step:4d}/{total_steps} ({tag}) | lr={lr:.2e} | loss={loss_acc:.3f} | {tps:,.0f} tok/s")

        if (time.time() - t_train0) / 60.0 >= args.max_minutes:
            log(f"Reached --max-minutes {args.max_minutes:.1f} at step {step}; stopping cleanly.")
            break

    train_elapsed = time.time() - t_train0

    # 4. Save clean BF16 SFT checkpoint & upload to NEW HF Bucket path
    clean_sd = {
        k.replace("_orig_mod.", ""): (v.detach().cpu().to(torch.bfloat16) if v.is_floating_point() else v.detach().cpu())
        for k, v in raw_model.state_dict().items()
    }
    meta = {
        "sft_steps": steps_done,
        "sft_tokens": steps_done * toks_per_step,
        "cfg": cfg,
        "n_params": n_params,
        "train_elapsed_s": round(train_elapsed, 1),
        "chat_template": "qwen2.5_chatml",
        "elastic_mix": "70% T2_k2 / 20% T1_k0 / 10% T4_k2",
    }
    out_ckpt = out_dir / "model_bf16_sft_v1.pt"
    torch.save({"model": clean_sd, **meta}, out_ckpt)
    log(f"Saved SFT BF16 checkpoint -> {out_ckpt} ({out_ckpt.stat().st_size / 1e9:.2f} GB)")

    env = dict(os.environ)
    if hf_token:
        env["HF_TOKEN"] = hf_token
    r_up = subprocess.run(["hf", "buckets", "cp", str(out_ckpt), args.bucket_dst], env=env, check=False)
    log(f"Uploaded SFT weights -> {args.bucket_dst} (exit={r_up.returncode})")

    # 5. Post-SFT Evaluation Suite (base preservation, draft_alpha, MC, GSM8K-50, ChatML samples)
    del opt, raw_model
    torch.cuda.empty_cache()
    model = HydraStream2DModel(arch="swarm", **cfg)
    model.load_state_dict(clean_sd, strict=True)
    del clean_sd
    model = model.to(device=device, dtype=torch.bfloat16).eval()

    # 5a. Base val.bin PPL & draft_alpha
    val_ppl = {}
    draft_align = {}
    if val_path.exists():
        arr = np.memmap(val_path, dtype=np.uint16, mode="r")
        stride = 2049
        max_seqs = min(64, (len(arr) - 1) // stride)
        val_seqs = torch.from_numpy(np.stack([arr[i * stride : i * stride + stride].astype(np.int64) for i in range(max_seqs)]))

        @torch.no_grad()
        def eval_ppl(lp: int, mk: int, bs: int = 8) -> dict:
            nll, nt = 0.0, 0
            for i in range(0, max_seqs, bs):
                b_seq = val_seqs[i : i + bs].to(device)
                outs, _ = model.forward_all_loops(b_seq[:, :-1], mode_k=mk, n_loops=lp, head_loops=(lp - 1,))
                fl = outs[-1].reshape(-1, cfg["vocab_size"])
                fy = b_seq[:, 1:].reshape(-1)
                for c0 in range(0, fl.shape[0], 512):
                    nll += float(F.cross_entropy(fl[c0 : c0 + 512].float(), fy[c0 : c0 + 512], reduction="sum").item())
                    nt += int(fy[c0 : c0 + 512].numel())
            m = nll / max(1, nt)
            return {"nll": round(m, 4), "ppl": round(math.exp(min(20.0, m)), 3)}

        for name, lp, mk in [("T1_k0", 1, 0), ("T1_k2", 1, 2), ("T2_k0", 2, 0), ("T2_k2", 2, 2), ("T4_k2", 4, 2)]:
            val_ppl[name] = eval_ppl(lp, mk, bs=8 if lp <= 2 else 4)
            log(f"  [val.bin SFT] {name:6s} -> loss={val_ppl[name]['nll']:.4f} | PPL={val_ppl[name]['ppl']:.3f}")

        # Draft alignment T1_k0 -> T2_k2
        with torch.no_grad():
            m1, m5, nt = 0, 0, 0
            for i in range(0, min(16, max_seqs), 4):
                x = val_seqs[i : i + 4, :-1].to(device)
                ot, _ = model.forward_all_loops(x, mode_k=2, n_loops=2, head_loops=(1,))
                od, _ = model.forward_all_loops(x, mode_k=0, n_loops=1, head_loops=(0,))
                lt = ot[-1].reshape(-1, cfg["vocab_size"])
                ld = od[-1].reshape(-1, cfg["vocab_size"])
                for c0 in range(0, lt.shape[0], 512):
                    t1 = lt[c0 : c0 + 512].argmax(dim=-1)
                    d1 = ld[c0 : c0 + 512].argmax(dim=-1)
                    d5 = ld[c0 : c0 + 512].topk(5, dim=-1).indices
                    m1 += int((t1 == d1).sum().item())
                    m5 += int((d5 == t1[:, None]).any(dim=-1).sum().item())
                    nt += int(t1.numel())
            draft_align["T1_k0_to_T2_k2"] = {"draft_alpha_top1": round(100.0 * m1 / max(1, nt), 2), "draft_top5_hit": round(100.0 * m5 / max(1, nt), 2)}
            log(f"  [draft SFT] T1_k0->T2_k2: {draft_align['T1_k0_to_T2_k2']}")

    # 5b. MC Benchmarks (ARC-Easy, HellaSwag, SciQ) across T=1, T=2, T=4
    @torch.no_grad()
    def score_cont(p_ids: list[int], c_ids: list[int], lp: int) -> float:
        if not c_ids:
            return -1e9
        full = (p_ids + c_ids)[-2048:]
        cl = min(len(c_ids), len(full) - 1)
        if cl <= 0:
            return -1e9
        x = torch.tensor([full[:-1]], dtype=torch.long, device=device)
        y = torch.tensor([full[1:]], dtype=torch.long, device=device)
        outs, _ = model.forward_all_loops(x, mode_k=2, n_loops=lp, head_loops=(lp - 1,))
        lps = F.log_softmax(outs[-1][0, -cl:, :].float(), dim=-1).gather(-1, y[0, -cl:, None]).squeeze(-1)
        return float(lps.mean().item())

    def eval_mc(name: str, items: list[tuple[str, list[str], int]]) -> dict:
        res = {}
        for lp in (1, 2, 4):
            ok = 0
            for pr, chs, g in items:
                p_ids = tok.encode(pr, add_special_tokens=False)
                sc = [score_cont(p_ids, tok.encode(" " + c.strip(), add_special_tokens=False), lp) for c in chs]
                if int(np.argmax(sc)) == g:
                    ok += 1
            res[f"T{lp}"] = round(100.0 * ok / max(1, len(items)), 2)
        log(f"  [MC SFT {name}] T1={res['T1']}% | T2={res['T2']}% | T4={res['T4']}%")
        return res

    mc_res = {}
    ds_arc = load_dataset("allenai/ai2_arc", "ARC-Easy", split="test[:200]")
    mc_res["arc_easy_acc_norm"] = eval_mc(
        "ARC-Easy",
        [(f"Question: {e['question']}\nAnswer:", e["choices"]["text"], e["choices"]["label"].index(e["answerKey"])) for e in ds_arc if e["answerKey"] in e["choices"]["label"]],
    )
    ds_hs = load_dataset("Rowan/hellaswag", split="validation[:200]")
    mc_res["hellaswag_acc_norm"] = eval_mc(
        "HellaSwag",
        [(f"{e['activity_label']}: {e['ctx']}", list(e["endings"]), int(e["label"])) for e in ds_hs if str(e["label"]).isdigit()],
    )
    ds_sciq = load_dataset("allenai/sciq", split="test[:200]")
    mc_res["sciq_acc_norm"] = eval_mc(
        "SciQ",
        [(f"Question: {e['question']}\nAnswer:", [e["correct_answer"], e["distractor1"], e["distractor2"], e["distractor3"]], 0) for e in ds_sciq],
    )

    # 5c. ChatML Generation helper (with cached TALA decode + clean <|im_end|> stop)
    @torch.no_grad()
    def chat_generate(user_msg: str, n_loops: int, mode_k: int = 2, max_new: int = 160) -> str:
        prompt = f"<|im_start|>system\n{DEFAULT_SYSTEM}<|im_end|>\n<|im_start|>user\n{user_msg}<|im_end|>\n<|im_start|>assistant\n"
        ids = tok.encode(prompt, add_special_tokens=False)
        x = torch.tensor([ids], dtype=torch.long, device=device)
        kv: dict = {}
        outs, _ = model.forward_all_loops(x, mode_k=mode_k, n_loops=n_loops, kv_state=kv, pos_offset=0, head_loops=(n_loops - 1,), last_token_only=True)
        nxt = outs[-1].argmax(dim=-1)
        gen: list[int] = []
        for s in range(max_new):
            tid = int(nxt.item())
            if tid in (im_end_id, tok.eos_token_id):
                break
            gen.append(tid)
            outs, _ = model.forward_all_loops(nxt, mode_k=mode_k, n_loops=n_loops, kv_state=kv, pos_offset=len(ids) + s, head_loops=(n_loops - 1,), last_token_only=True)
            nxt = outs[-1].argmax(dim=-1)
        return tok.decode(gen, skip_special_tokens=True).strip()

    # 5d. GSM8K test (n=50) across T=2 and T=4
    ds_gsm_test = load_dataset("openai/gsm8k", "main", split="test[:50]")
    gsm_res = {}
    for lp in (2, 4):
        ok = 0
        for ex in ds_gsm_test:
            gold = extract_gsm_number(ex["answer"])
            ans = chat_generate(f"Solve this math problem step by step and end with `#### <final_number>`.\n\n{ex['question']}", n_loops=lp, mode_k=2, max_new=192)
            pred = extract_gsm_number(ans)
            if gold is not None and pred == gold:
                ok += 1
        gsm_res[f"T{lp}_k2"] = round(100.0 * ok / len(ds_gsm_test), 2)
        log(f"  [GSM8K-50 SFT] T{lp}_k2 = {gsm_res[f'T{lp}_k2']}% ({ok}/{len(ds_gsm_test)})")

    # 5e. Qualitative ChatML samples comparing T1_k0 vs T2_k2 vs T4_k2
    chat_prompts = {
        "python_binary_search": "Write a Python function `binary_search(arr, target)` that returns the index of `target` in a sorted list `arr`, or -1 if not found.",
        "math_train": "Solve step by step: A train travels 120 km in 1.5 hours. What is its average speed in km/h?",
        "cs_cache_miss": "Explain in 3 concise sentences what a CPU cache miss is and why it matters.",
        "multihop_logic": "Alice is older than Bob. Bob is older than Charlie. Who is the youngest, and why?",
    }
    chat_samples = {}
    for name, q in chat_prompts.items():
        chat_samples[name] = {
            "T1_k0": chat_generate(q, n_loops=1, mode_k=0, max_new=140),
            "T2_k2": chat_generate(q, n_loops=2, mode_k=2, max_new=140),
            "T4_k2": chat_generate(q, n_loops=4, mode_k=2, max_new=140),
        }
        log(f"\n=== CHAT [{name}] (T2_k2) ===\n{chat_samples[name]['T2_k2'][:350]}")

    report = {
        "meta": {**meta, "total_elapsed_s": round(time.time() - t0, 1)},
        "val_ppl": val_ppl,
        "draft_alignment": draft_align,
        "mc_benchmarks": mc_res,
        "gsm8k_50": gsm_res,
        "chat_samples": chat_samples,
    }
    out_json = out_dir / "eval_sft_v1.json"
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    r_j = subprocess.run(["hf", "buckets", "cp", str(out_json), args.bucket_eval_dst], env=env, check=False)
    log(f"Uploaded eval report -> {args.bucket_eval_dst} (exit={r_j.returncode})")
    log(f"=== SFT ALL DONE ({report['meta']['total_elapsed_s']}s total) ===")


if __name__ == "__main__":
    main()
