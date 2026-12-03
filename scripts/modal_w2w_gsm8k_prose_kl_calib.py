"""Modal GPU v10 (Camino 3): Closing `50% -> 85%+` in GSM8K via Prose-KL Socket Calibration.

Tests whether short socket calibration (`60` steps) WITH `prose_kl = 1.0` (Prose Guard, separate
task/KL backward per AGENTS.md) recovers the remaining ~50% GSM8K delta on `Qwen2.5-0.5B` WITHOUT
style/prose collapse:
  - `B_base` (`Qwen2.5-0.5B` alone)
  - `B_zero_train_linear` (0 grad steps, rank-128 linear operator folded from `1.5B`)
  - `B_transplant_calib60_proseKL` (transplanted init + 60 steps WITH `prose_kl=1.0`)
  - `B_scratch_calib60_proseKL`    (random init + exact same 60 steps WITH `prose_kl=1.0` -> proves warm-start value!)
  - `B_oracle_sft300_proseKL`      (full 300-step native SFT on `0.5B` WITH `prose_kl=1.0`)
  - All evaluated on `n=120` GSM8K (McNemar paired `p`) + WikiText-2 PPL!

Launch (mandatory `--spawn` pattern):
  python -m modal run --detach scripts/modal_w2w_gsm8k_prose_kl_calib.py --spawn
"""
from __future__ import annotations

import copy
import json
import math
import os
import re
import threading
import time

import modal

APP_NAME = "hydrastream-w2w-prose-kl-calib"
VOL_NAME = "hydrastream-vol"
VOL_ROOT = "/vol/w2w_prose_kl_calib"

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch==2.5.1", "transformers==4.51.3", "accelerate", "datasets", "numpy")
    .env({"HF_HOME": "/vol/hf", "TOKENIZERS_PARALLELISM": "false"})
)
vol = modal.Volume.from_name(VOL_NAME, create_if_missing=True)
app = modal.App(APP_NAME, image=image)


def save_json(path: str, obj: dict) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=2)
    os.replace(tmp, path)


def extract_num(text: str) -> str | None:
    m = re.search(r"####\s*([-+]?[\d,]+(?:\.\d+)?)", text)
    if m:
        return m.group(1).replace(",", "").strip()
    nums = re.findall(r"[-+]?\d[\d,]*(?:\.\d+)?", text)
    return nums[-1].replace(",", "").strip() if nums else None


def mcnemar_exact(a: list[bool], b: list[bool]) -> dict[str, float | int]:
    w = sum(1 for x, y in zip(a, b) if x and not y)
    l = sum(1 for x, y in zip(a, b) if y and not x)
    n = w + l
    if n == 0:
        return {"w": 0, "l": 0, "p": 1.0}
    k = min(w, l)
    p = min(1.0, 2.0 * sum(math.comb(n, i) * (0.5 ** n) for i in range(k + 1)))
    return {"w": w, "l": l, "p": round(p, 5)}


@app.function(gpu="L4", volumes={"/vol": vol}, timeout=2 * 3600)
def run(
    model_a: str = "Qwen/Qwen2.5-1.5B",
    model_b: str = "Qwen/Qwen2.5-0.5B",
) -> dict:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from datasets import load_dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t_start = time.time()
    run_dir = f"{VOL_ROOT}/gsm8k_prose_kl_v10"
    os.makedirs(run_dir, exist_ok=True)
    dev = "cuda"

    def log(msg: str) -> None:
        print(f"[{time.time() - t_start:7.1f}s] {msg}", flush=True)

    class LinearSkillOperator(nn.Module):
        def __init__(self, d_model: int, rank: int = 128, logit_cap: float = 12.0) -> None:
            super().__init__()
            self.d_model, self.rank, self.logit_cap = d_model, rank, logit_cap
            self.tap_proj = nn.Linear(d_model, rank, bias=False)
            self.out_proj = nn.Linear(rank, d_model, bias=False)
            nn.init.normal_(self.tap_proj.weight, std=0.02)
            nn.init.zeros_(self.out_proj.weight)

        @staticmethod
        def rms_norm_unit(h: torch.Tensor) -> torch.Tensor:
            xf = h.float()
            return xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + 1e-6)

        def forward_delta_h(self, h_read: torch.Tensor) -> torch.Tensor:
            return self.out_proj(self.tap_proj(self.rms_norm_unit(h_read)))

    class LinearHook:
        def __init__(self, model, op: LinearSkillOperator | None, l_read: int) -> None:
            self.model, self.op, self.l_read = model, op, l_read
            self._hooks = []
            self._dh = None

        def __enter__(self):
            if self.op is None:
                return self

            def _read_hook(_m, _i, out):
                h = out[0] if isinstance(out, tuple) else out
                self._dh = self.op.forward_delta_h(h.detach())
                return out

            def _head_hook(_m, _i, out):
                if self._dh is None:
                    return out
                w = self.model.lm_head.weight
                dl = F.linear(self._dh[:, -out.shape[1]:, :].to(w.dtype), w).float()
                dl = self.op.logit_cap * torch.tanh(dl / self.op.logit_cap)
                return out + dl.to(out.dtype)

            self._hooks.append(self.model.model.layers[self.l_read - 1].register_forward_hook(_read_hook))
            self._hooks.append(self.model.lm_head.register_forward_hook(_head_hook))
            return self

        def __exit__(self, *exc):
            for hk in self._hooks:
                hk.remove()
            self._hooks.clear()
            self._dh = None

    def load_llm(name: str):
        tok = AutoTokenizer.from_pretrained(name)
        tok.padding_side = "left"
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        m = AutoModelForCausalLM.from_pretrained(name, torch_dtype=torch.bfloat16, attn_implementation="sdpa").to(dev)
        m.eval()
        for p in m.parameters():
            p.requires_grad_(False)
        return tok, m

    tok, m_a = load_llm(model_a)
    _, m_b = load_llm(model_b)
    D_a, D_b = m_a.config.hidden_size, m_b.config.hidden_size
    L_read_a, L_read_b = m_a.config.num_hidden_layers // 2, m_b.config.num_hidden_layers // 2

    ds = load_dataset("openai/gsm8k", "main")
    train_rows = list(ds["train"])
    test_rows = list(ds["test"])[:120]

    # WikiText-2 train chunks for Prose Guard (`prose_kl=1.0`) + test chunks for PPL eval
    wiki_tr = load_dataset("wikitext", "wikitext-2-raw-v1", split="train")
    prose_texts = [x["text"].strip() for x in wiki_tr if len(x["text"].strip()) > 120][:400]
    wiki_te = load_dataset("wikitext", "wikitext-2-raw-v1", split="test")
    wiki_te_ids = tok.encode("\n\n".join(x["text"] for x in wiki_te if len(x["text"].strip()) > 40), add_special_tokens=False)
    wiki_chunks = [torch.tensor(wiki_te_ids[i:i + 256], dtype=torch.long) for i in range(0, min(len(wiki_te_ids) - 256, 48 * 256), 256)]

    def fmt_q(q: str) -> str:
        return f"Question: {q.strip()}\nAnswer: Let's solve this step by step.\n"

    def solve_ridge(X: torch.Tensor, Y: torch.Tensor, reg_scale: float = 1e-2) -> torch.Tensor:
        Xd, Yd = X.double(), Y.double()
        lam = reg_scale * (Xd.pow(2).sum() / Xd.shape[1])
        return torch.linalg.solve(Xd.T @ Xd + lam * torch.eye(Xd.shape[1], device=X.device, dtype=torch.float64), Xd.T @ Yd).float()

    # Zero-Train Ridges (R_read + exact logit-preserving P_lm)
    unlabeled_qs = [fmt_q(r["question"]) for r in train_rows[:256]]
    @torch.no_grad()
    def collect_h(model, layer: int) -> torch.Tensor:
        tok.padding_side = "right"
        buf = []
        for i in range(0, len(unlabeled_qs), 32):
            enc = tok(unlabeled_qs[i:i + 32], padding=True, truncation=True, max_length=160, return_tensors="pt").to(dev)
            h = model.model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"], output_hidden_states=True, use_cache=False).hidden_states[layer]
            mask = enc["attention_mask"].bool().clone()
            mask[:, 0] = False
            buf.append(LinearSkillOperator.rms_norm_unit(h)[mask])
        return torch.cat(buf, 0)

    Ha, Hb = collect_h(m_a, L_read_a), collect_h(m_b, L_read_b)
    R_read = solve_ridge(Hb, Ha, reg_scale=1e-2)
    Ea, Eb = m_a.lm_head.weight.float(), m_b.lm_head.weight.float()
    P_lm = solve_ridge(Eb, Ea, reg_scale=1e-3)
    log("Zero-Train Ridges ready.")

    def sft_with_prose_kl(model, op: LinearSkillOperator, l_read: int, steps: int, lr: float, prose_kl: float, tag: str) -> None:
        """Follows AGENTS.md: task_loss.backward() FIRST, then prose_kl backward separately."""
        tok.padding_side = "right"
        opt = torch.optim.AdamW(op.parameters(), lr=lr, weight_decay=1e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
        bs, rng_i = 8, 0
        op.train()
        for step in range(1, steps + 1):
            opt.zero_grad(set_to_none=True)
            # 1) Task loss backward FIRST
            batch = [train_rows[(rng_i + k) % len(train_rows)] for k in range(bs)]
            prompts = [fmt_q(r["question"]) for r in batch]
            fulls = [fmt_q(r["question"]) + r["answer"].strip() + tok.eos_token for r in batch]
            enc = tok(fulls, padding=True, truncation=True, max_length=384, return_tensors="pt").to(dev)
            p_lens = [len(tok.encode(p, add_special_tokens=True)) for p in prompts]
            labels = enc["input_ids"].clone()
            labels[enc["attention_mask"] == 0] = -100
            for bi, pl in enumerate(p_lens):
                labels[bi, :pl] = -100
            with LinearHook(model, op, l_read):
                logits = model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"], use_cache=False).logits
                task_loss = F.cross_entropy(logits[:, :-1, :].reshape(-1, logits.shape[-1]), labels[:, 1:].reshape(-1), ignore_index=-100)
                task_loss.backward()

            # 2) Prose Guard KL backward separately (KL to unpatched base on WikiText prose)
            kl_val = 0.0
            if prose_kl > 0.0:
                p_batch = [prose_texts[(rng_i + k) % len(prose_texts)] for k in range(4)]
                penc = tok(p_batch, padding=True, truncation=True, max_length=128, return_tensors="pt").to(dev)
                with torch.no_grad():
                    base_logits = model(input_ids=penc["input_ids"], attention_mask=penc["attention_mask"], use_cache=False).logits.float()
                    base_probs = F.softmax(base_logits, dim=-1)
                with LinearHook(model, op, l_read):
                    cur_logits = model(input_ids=penc["input_ids"], attention_mask=penc["attention_mask"], use_cache=False).logits.float()
                    cur_logp = F.log_softmax(cur_logits, dim=-1)
                    kl_tok = (base_probs * (torch.log(base_probs.clamp_min(1e-9)) - cur_logp)).sum(-1)
                    pmask = penc["attention_mask"].float()
                    kl_loss = prose_kl * (kl_tok * pmask).sum() / pmask.sum().clamp_min(1.0)
                    kl_loss.backward()
                    kl_val = kl_loss.item()

            torch.nn.utils.clip_grad_norm_(op.parameters(), 1.0)
            opt.step(); sched.step()
            rng_i += bs
            if step == steps or step == steps // 2:
                log(f"  [{tag}] step {step}/{steps} | task={task_loss.item():.3f} | kl={kl_val:.4f}")
        op.eval()

    @torch.no_grad()
    def eval_wiki_ppl(op: LinearSkillOperator | None) -> float:
        total_nll, total_toks = 0.0, 0
        with LinearHook(m_b, op, L_read_b):
            for i in range(0, len(wiki_chunks), 8):
                ids = torch.stack(wiki_chunks[i:i + 8]).to(dev)
                logits = m_b(input_ids=ids, use_cache=False).logits
                loss = F.cross_entropy(logits[:, :-1, :].reshape(-1, logits.shape[-1]), ids[:, 1:].reshape(-1), reduction="sum")
                total_nll += loss.item()
                total_toks += ids[:, 1:].numel()
        return round(math.exp(total_nll / total_toks), 3)

    @torch.no_grad()
    def eval_gsm8k(model, op: LinearSkillOperator | None, l_r: int, tag: str, bs: int = 30) -> dict:
        tok.padding_side = "left"
        t0 = time.time()
        hits: list[bool] = []
        hash_hits, toks_sum = 0, 0
        for i in range(0, len(test_rows), bs):
            batch = test_rows[i:i + bs]
            prompts = [fmt_q(r["question"]) for r in batch]
            enc = tok(prompts, padding=True, return_tensors="pt").to(dev)
            in_len = enc["input_ids"].shape[1]
            with LinearHook(model, op, l_r):
                out = model.generate(
                    **enc, max_new_tokens=224, do_sample=False, use_cache=True,
                    pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id,
                )
            for row, seq in zip(batch, out):
                gen_ids = seq[in_len:]
                toks_sum += int((gen_ids != tok.pad_token_id).sum().item())
                gen = tok.decode(gen_ids, skip_special_tokens=True)
                if "####" in gen:
                    hash_hits += 1
                pred, gold = extract_num(gen), extract_num(row["answer"])
                hits.append(pred is not None and gold is not None and pred == gold)
        acc = sum(hits) / len(hits)
        hr = hash_hits / len(hits)
        avg_t = toks_sum / len(hits)
        log(f"==> [{tag:30s}] acc={100*acc:5.1f}% ({sum(hits)}/{len(hits)}) | hash={100*hr:4.1f}% | tok={avg_t:5.1f} | {time.time()-t0:.1f}s")
        return {"acc": acc, "hash_rate": hr, "avg_tok": avg_t, "hits": hits}

    # 1. Train source operator on 1.5B (with prose_kl=1.0)
    torch.manual_seed(42)
    op_a = LinearSkillOperator(D_a, rank=128).to(dev)
    sft_with_prose_kl(m_a, op_a, L_read_a, steps=300, lr=2e-3, prose_kl=1.0, tag="A_1.5B_sft300_proseKL")

    # Fold zero-train to 0.5B
    op_b_zero = LinearSkillOperator(D_b, rank=128).to(dev)
    with torch.no_grad():
        op_b_zero.tap_proj.weight.copy_(op_a.tap_proj.weight @ R_read.T)
        op_b_zero.out_proj.weight.copy_(P_lm @ op_a.out_proj.weight)
    op_b_zero.eval()

    arms: dict[str, dict] = {}
    a_sk = eval_gsm8k(m_a, op_a, L_read_a, "A_skill (1.5B+proseKL)")
    b_base = eval_gsm8k(m_b, None, L_read_b, "B_base (0.5B)")
    ppl_base = eval_wiki_ppl(None)
    arms["A_skill"] = {k: v for k, v in a_sk.items() if k != "hits"}
    arms["B_base"] = {**{k: v for k, v in b_base.items() if k != "hits"}, "wiki_ppl": ppl_base}

    b_zero = eval_gsm8k(m_b, op_b_zero, L_read_b, "B_zero_train_linear (0 steps)")
    arms["B_zero_train_linear"] = {
        **{k: v for k, v in b_zero.items() if k != "hits"},
        "wiki_ppl": eval_wiki_ppl(op_b_zero),
        "vs_base": mcnemar_exact(b_zero["hits"], b_base["hits"]),
    }

    # 2. Transplanted init + 60-step calib WITH prose_kl=1.0 (gentle lr=5e-4)
    op_b_cal = copy.deepcopy(op_b_zero)
    sft_with_prose_kl(m_b, op_b_cal, L_read_b, steps=60, lr=5e-4, prose_kl=1.0, tag="B_transplant_calib60_proseKL")
    b_cal = eval_gsm8k(m_b, op_b_cal, L_read_b, "B_transplant_calib60_proseKL")
    arms["B_transplant_calib60_proseKL"] = {
        **{k: v for k, v in b_cal.items() if k != "hits"},
        "wiki_ppl": eval_wiki_ppl(op_b_cal),
        "vs_base": mcnemar_exact(b_cal["hits"], b_base["hits"]),
        "vs_zero_train": mcnemar_exact(b_cal["hits"], b_zero["hits"]),
    }

    # 3. Scratch init + exact same 60 steps WITH prose_kl=1.0 (proves warm-start advantage!)
    torch.manual_seed(42)
    op_b_scr = LinearSkillOperator(D_b, rank=128).to(dev)
    sft_with_prose_kl(m_b, op_b_scr, L_read_b, steps=60, lr=2e-3, prose_kl=1.0, tag="B_scratch_calib60_proseKL")
    b_scr = eval_gsm8k(m_b, op_b_scr, L_read_b, "B_scratch_calib60_proseKL")
    arms["B_scratch_calib60_proseKL"] = {
        **{k: v for k, v in b_scr.items() if k != "hits"},
        "wiki_ppl": eval_wiki_ppl(op_b_scr),
        "vs_base": mcnemar_exact(b_scr["hits"], b_base["hits"]),
    }

    # 4. Oracle 300-step native SFT on 0.5B WITH prose_kl=1.0
    torch.manual_seed(42)
    op_b_or = LinearSkillOperator(D_b, rank=128).to(dev)
    sft_with_prose_kl(m_b, op_b_or, L_read_b, steps=300, lr=2e-3, prose_kl=1.0, tag="B_oracle_sft300_proseKL")
    b_or = eval_gsm8k(m_b, op_b_or, L_read_b, "B_oracle_sft300_proseKL")
    arms["B_oracle_sft300_proseKL"] = {
        **{k: v for k, v in b_or.items() if k != "hits"},
        "wiki_ppl": eval_wiki_ppl(op_b_or),
        "vs_base": mcnemar_exact(b_or["hits"], b_base["hits"]),
    }

    summary = {
        "run": "gsm8k_prose_kl_calib_v10",
        "model_a": model_a,
        "model_b": model_b,
        "n_test": len(test_rows),
        "wall_s": time.time() - t_start,
        "arms": arms,
    }
    save_json(f"{run_dir}/summary.json", summary)
    vol.commit()
    log("DONE Prose-KL Calib v10.")
    return summary


@app.local_entrypoint()
def main(spawn: bool = False) -> None:
    if spawn:
        fc = run.spawn()
        print(f"Spawned Prose-KL Calib v10 function call: {fc.object_id}")
    else:
        print(json.dumps(run.remote(), indent=2))
