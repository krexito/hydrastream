"""Fast read-only benchmark + real ChatML inspection for `HydraStream-2D-Swarm 745M` (`model_bf16_sft_v1.pt`)."""
from __future__ import annotations

import json
import os
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from datasets import load_dataset
from transformers import AutoTokenizer

from hydrastream.core import HydraStream2DModel

BUCKET_SRC = "hf://buckets/krexito/hydrastream-checkpoints/700m_swarm_v1/model_bf16_sft_v1.pt"
BUCKET_OUT = "hf://buckets/krexito/hydrastream-checkpoints/700m_swarm_v1/bench_sft_v1_l4.json"
TOKENIZER_ID = "Qwen/Qwen2.5-0.5B"
SYSTEM_MSG = "You are a helpful, concise, and accurate assistant."


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16

    def log(msg: str) -> None:
        print(f"[{time.time() - t0:6.1f}s] {msg}", flush=True)

    ckpt_path = Path("/tmp/model_bf16_sft_v1.pt")
    if not ckpt_path.exists():
        log(f"Downloading {BUCKET_SRC}...")
        subprocess.run(["hf", "buckets", "cp", BUCKET_SRC, str(ckpt_path)], check=True)

    blob = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = dict(
        blob.get("cfg")
        or dict(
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
    )
    model = HydraStream2DModel(arch="swarm", **cfg)
    model.load_state_dict(blob["model"], strict=True)
    del blob
    model = model.to(device=device, dtype=dtype).eval()
    tok = AutoTokenizer.from_pretrained(TOKENIZER_ID)
    im_end_id = tok.encode("<|im_end|>", add_special_tokens=False)[0]
    log(
        f"Loaded on {torch.cuda.get_device_name(0)} ({dtype}) | "
        f"params={sum(p.numel() for p in model.parameters()) / 1e6:.1f}M | "
        f"VRAM={torch.cuda.memory_allocated() / 1e9:.2f} GB"
    )

    # 1. Multiple-Choice Intelligence Benchmarks (T1 vs T2 vs T4)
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
        log(f"[MC {name:13s} n={len(items):3d}] T1={res['T1']:5.2f}% | T2={res['T2']:5.2f}% | T4={res['T4']:5.2f}% | T1->T4={res['T4']-res['T1']:+.2f}")
        return res

    mc = {}
    ds_ae = load_dataset("allenai/ai2_arc", "ARC-Easy", split="test[:200]")
    mc["ARC-Easy"] = eval_mc(
        "ARC-Easy",
        [(f"Question: {e['question']}\nAnswer:", e["choices"]["text"], e["choices"]["label"].index(e["answerKey"])) for e in ds_ae if e["answerKey"] in e["choices"]["label"]],
    )
    ds_ac = load_dataset("allenai/ai2_arc", "ARC-Challenge", split="test[:200]")
    mc["ARC-Challenge"] = eval_mc(
        "ARC-Challenge",
        [(f"Question: {e['question']}\nAnswer:", e["choices"]["text"], e["choices"]["label"].index(e["answerKey"])) for e in ds_ac if e["answerKey"] in e["choices"]["label"]],
    )
    ds_hs = load_dataset("Rowan/hellaswag", split="validation[:200]")
    mc["HellaSwag"] = eval_mc(
        "HellaSwag",
        [(f"{e['activity_label']}: {e['ctx']}", list(e["endings"]), int(e["label"])) for e in ds_hs if str(e["label"]).isdigit()],
    )
    ds_sq = load_dataset("allenai/sciq", split="test[:200]")
    mc["SciQ"] = eval_mc(
        "SciQ",
        [(f"Question: {e['question']}\nAnswer:", [e["correct_answer"], e["distractor1"], e["distractor2"], e["distractor3"]], 0) for e in ds_sq],
    )

    # 2. TALA + Decoupled RoPE decode speed & KV cache compression
    @torch.no_grad()
    def bench_decode(n_loops: int, prefill_len: int = 256, gen_len: int = 128) -> dict:
        prompt = torch.randint(100, 10000, (1, prefill_len), device=device)
        kv: dict = {}
        outs, _ = model.forward_all_loops(prompt, mode_k=2, n_loops=n_loops, kv_state=kv, pos_offset=0, head_loops=(n_loops - 1,), last_token_only=True)
        nxt = outs[-1].argmax(dim=-1)
        torch.cuda.synchronize()
        tg0 = time.perf_counter()
        for s in range(gen_len):
            outs, _ = model.forward_all_loops(nxt, mode_k=2, n_loops=n_loops, kv_state=kv, pos_offset=prefill_len + s, head_loops=(n_loops - 1,), last_token_only=True)
            nxt = outs[-1].argmax(dim=-1)
        torch.cuda.synchronize()
        dt = time.perf_counter() - tg0
        kv_kb = model.kv_cache_nbytes(kv) / 1024.0
        mha_kb = (2 * cfg["d_model"] * cfg["n_layers"] * n_loops * (prefill_len + gen_len) * 2) / 1024.0
        res = {"tok_s": round(gen_len / max(1e-6, dt), 1), "kv_kb": round(kv_kb, 1), "mha_kb": round(mha_kb, 1), "compression_x": round(mha_kb / kv_kb, 2)}
        log(f"[DECODE T={n_loops}] {res['tok_s']} tok/s | KV={res['kv_kb']} KB vs MHA {res['mha_kb']} KB ({res['compression_x']}x)")
        return res

    decode = {f"T{lp}": bench_decode(lp) for lp in (1, 2, 4)}

    # 3. Real ChatML conversations (T1_k0 vs T2_k2 vs T4_k2)
    @torch.no_grad()
    def chat(user_msg: str, n_loops: int, mode_k: int = 2, max_new: int = 140) -> str:
        prompt = f"<|im_start|>system\n{SYSTEM_MSG}<|im_end|>\n<|im_start|>user\n{user_msg}<|im_end|>\n<|im_start|>assistant\n"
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

    prompts = {
        "python_binary_search": "Write a Python function `binary_search(arr, target)` that returns the index of `target` in a sorted list `arr`, or -1 if not found.",
        "math_train": "Solve step by step: A train travels 120 km in 1.5 hours. What is its average speed in km/h?",
        "multihop_logic": "Alice is older than Bob. Bob is older than Charlie. Who is the youngest, and why?",
        "cs_cache_miss": "Explain in 3 concise sentences what a CPU cache miss is and why it matters.",
        "instruction_json": "Return a valid JSON object with keys 'language' (set to 'Python') and 'year' (set to 1991). Output only JSON.",
    }
    chats = {}
    for pname, q in prompts.items():
        chats[pname] = {
            "T1_k0": chat(q, 1, 0),
            "T2_k2": chat(q, 2, 2),
            "T4_k2": chat(q, 4, 2),
        }
        log(f"\n=== CHAT [{pname}] ===\n[T1_k0]: {chats[pname]['T1_k0'][:240]}\n[T2_k2]: {chats[pname]['T2_k2'][:240]}\n[T4_k2]: {chats[pname]['T4_k2'][:240]}")

    report = {"elapsed_s": round(time.time() - t0, 1), "mc": mc, "decode": decode, "chats": chats}
    out_p = Path("/tmp/bench_sft_v1_l4.json")
    out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    subprocess.run(["hf", "buckets", "cp", str(out_p), BUCKET_OUT], check=False)
    log(f"=== BENCH DONE ({report['elapsed_s']}s) ===")


if __name__ == "__main__":
    main()
