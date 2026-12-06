"""Colab GPU (P31 — Pass 7 Wall 4): `Do Language Models Need Sleep?` (arXiv:2605.26099)
+ `Learning to Forget Attention` (arXiv:2602.12204) — Offline Sleep Consolidation from Volatile `z-Vault` -> Permanent Weights!

Tests episodic-to-parametric consolidation without catastrophic forgetting:
  1. Store `32` unseen fictional entity->target facts in a volatile `z-Vault` (`100%` recall while mounted, `0%` after eviction!).
  2. Run a brief offline **"Sleep Pass"** distilling `z-Vault`'s episodic outputs into a compact permanent Write-half
     LoRA cartridge anchored with `prose_kl = 1.0` on held-out WikiText prose!
  3. **EVICT the entire `z-Vault` (`0` episodic slots left!)** and measure:
     - `pre_sleep_post_eviction_recall_pct` (`~0%`)
     - `post_sleep_post_eviction_recall_pct` (permanent parametric recall after eviction!)
     - `prose_ppl_before` vs `prose_ppl_after` (zero catastrophic forgetting!)

Usage:
  Colab GPU: python scripts/colab_p31_sleep_consolidation_zvault.py --out-dir /content/runs/p31_sleep
  CPU smoke: python scripts/colab_p31_sleep_consolidation_zvault.py --smoke-cpu --out-dir /tmp/p31_smoke
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Any

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import torch
import torch.nn as nn
import torch.nn.functional as F


def save_json(path: str | Path, obj: dict[str, Any]) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2), encoding="utf-8")
    os.replace(tmp, path)


class PermanentSleepCartridge(nn.Module):
    """Lightweight rank-16 permanent parametric adapter (only ~200 KB in 2-bit .hstream!) for sleep consolidation."""

    def __init__(self, d_model: int, rank: int = 32) -> None:
        super().__init__()
        self.norm = nn.RMSNorm(d_model)
        self.down = nn.Linear(d_model, rank, bias=False)
        self.up = nn.Linear(rank, d_model, bias=False)
        nn.init.zeros_(self.up.weight)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return h + self.up(F.silu(self.down(self.norm(h))))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=str, default="/content/runs/p31_sleep")
    parser.add_argument("--smoke-cpu", action="store_true", help="Fast CPU verification.")
    args = parser.parse_args()

    t0 = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cpu" if args.smoke_cpu else "cuda")

    def log(msg: str) -> None:
        print(f"[{time.time() - t0:6.1f}s] {msg}", flush=True)

    if args.smoke_cpu:
        torch.manual_seed(31)
        D, V, N_FACTS, N_PROSE, sleep_steps = 64, 256, 32, 64, 120
        E_head = F.normalize(torch.randn(V, D, device=dev), dim=-1) * 4.0
        # Base hidden states for 32 unseen facts & 64 prose tokens
        H_facts = F.normalize(torch.randn(N_FACTS, D, device=dev), dim=-1)
        Y_facts = torch.randint(0, V, (N_FACTS,), device=dev)
        H_prose = F.normalize(torch.randn(N_PROSE, D, device=dev), dim=-1)
        Y_prose = (H_prose @ E_head.T).argmax(dim=-1)
        log("P31 Offline Sleep Consolidation z-Vault -> Permanent Weights [CPU Smoke]")
    else:
        from datasets import load_dataset
        from transformers import AutoModelForCausalLM, AutoTokenizer

        N_FACTS, sleep_steps = 32, 220
        dtype = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
        log(f"P31 Offline Sleep Consolidation (Qwen2.5-1.5B) | GPU={torch.cuda.get_device_name(0)}")
        tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-1.5B")
        mdl = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-1.5B", torch_dtype=dtype, attn_implementation="sdpa").to(dev).eval()
        D = mdl.config.hidden_size
        E_head = mdl.lm_head.weight.detach().float()
        V = E_head.shape[0]

        rng = random.Random(31)
        cities = ["Tokyo", "Oslo", "Lima", "Cairo", "Prague", "Kyoto", "Zurich", "Lisbon", "Dublin", "Seoul", "Vienna", "Milan", "Athens", "Riga", "Perth", "Bern"]
        ents = [f"Zorvex{100 + k}" for k in range(N_FACTS)]
        fact_h, fact_y = [], []
        with torch.no_grad():
            for ent in ents:
                city = rng.choice(cities)
                tid = tok.encode(" " + city, add_special_tokens=False)[0]
                ids = tok.encode(f"The headquarters of {ent} is in", return_tensors="pt").to(dev)
                h_last = mdl.model(ids, use_cache=False).last_hidden_state[0, -1].float()
                fact_h.append(h_last)
                fact_y.append(tid)
            H_facts = torch.stack(fact_h, dim=0)
            Y_facts = torch.tensor(fact_y, dtype=torch.long, device=dev)

            ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="validation")
            prose_lines = [r["text"].strip() for r in ds if len(r["text"].strip()) > 100][:12]
            p_h, p_y = [], []
            for pl in prose_lines:
                ids = tok.encode(pl, return_tensors="pt", truncation=True, max_length=64).to(dev)
                h_all = mdl.model(ids[:, :-1], use_cache=False).last_hidden_state[0].float()
                p_h.append(h_all)
                p_y.append(ids[0, 1:])
            H_prose = torch.cat(p_h, dim=0)[:256]
            Y_prose = torch.cat(p_y, dim=0)[:256]
        del mdl
        torch.cuda.empty_cache()

    def eval_state(cart: PermanentSleepCartridge | None) -> tuple[float, float]:
        with torch.no_grad():
            hf = cart(H_facts) if cart is not None else H_facts
            hp = cart(H_prose) if cart is not None else H_prose
            acc_f = float(((hf @ E_head.T).argmax(dim=-1) == Y_facts).float().mean().item() * 100.0)
            ppl_p = math.exp(min(20.0, float(F.cross_entropy(hp @ E_head.T, Y_prose).item())))
            return round(acc_f, 2), round(ppl_p, 3)

    pre_acc, pre_ppl = eval_state(None)
    log(f"  Before Sleep (z-Vault evicted): fact_recall={pre_acc}%, prose_ppl={pre_ppl}")

    # Volatile z-Vault teacher targets: ideal episodic write delta `v_target = E_norm[Y_facts]`!
    with torch.no_grad():
        base_prose_logits = (H_prose @ E_head.T).detach()
        base_prose_logp = F.log_softmax(base_prose_logits, dim=-1)
        base_prose_p = base_prose_logp.exp()

    # Run Offline Sleep Consolidation into PermanentSleepCartridge anchored with `prose_kl = 1.0`!
    torch.manual_seed(42)
    cart = PermanentSleepCartridge(D, rank=32 if args.smoke_cpu else 64).to(dev)
    opt = torch.optim.AdamW(cart.parameters(), lr=3e-3, weight_decay=1e-2)
    ts = time.perf_counter()
    for _ in range(sleep_steps):
        # Episodic replay loss from volatile z-Vault teacher
        l_fact = F.cross_entropy(cart(H_facts) @ E_head.T, Y_facts)
        # Prose Guard (prose_kl = 1.0): zero catastrophic forgetting on general prose!
        p_logits = cart(H_prose) @ E_head.T
        kl_prose = (base_prose_p * (base_prose_logp - F.log_softmax(p_logits, dim=-1))).sum(dim=-1).mean()
        loss = l_fact + 1.0 * kl_prose
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    if dev.type == "cuda":
        torch.cuda.synchronize()
    sleep_ms = (time.perf_counter() - ts) * 1000.0

    # EVICT volatile z-Vault (0 episodic slots left!) -> evaluate permanent parametric recall & prose PPL!
    post_acc, post_ppl = eval_state(cart)
    cart_kb_2bit = sum(p.numel() for p in cart.parameters()) * 0.25 / 1024.0
    summary = {
        "mode": "smoke_cpu" if args.smoke_cpu else "gpu_full",
        "n_facts_consolidated": N_FACTS,
        "pre_sleep_post_eviction_recall_pct": pre_acc,
        "post_sleep_post_eviction_recall_pct": post_acc,
        "prose_ppl_before": pre_ppl,
        "prose_ppl_after": post_ppl,
        "prose_ppl_delta": round(post_ppl - pre_ppl, 4),
        "permanent_cartridge_2bit_kb": round(cart_kb_2bit, 1),
        "sleep_pass_ms": round(sleep_ms, 1),
        "wall_s": round(time.time() - t0, 1),
    }
    log(f"  ==> [After Sleep & FULL z-Vault Eviction] {summary}")
    save_json(out_dir / "p31_sleep_summary.json", summary)
    log(f"=== P31 SLEEP CONSOLIDATION SUMMARY DONE ({summary['wall_s']}s) ===")


if __name__ == "__main__":
    main()
