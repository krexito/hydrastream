"""Modal GPU v8: Cross-Family + Cross-Tokenizer Zero-Train GSM8K Skill Transplant + Wiki PPL Audit.

Transplants a pure low-rank (`rank=128`) linear math skill operator (`rms_norm_unit(h_mid) -> lm_head`)
from `Qwen/Qwen2.5-1.5B` (Qwen2, 1536d, 28L, vocab 151,936)
  to `HuggingFaceTB/SmolLM2-1.7B` (Llama, 2048d, 24L, vocab 49,152)
with **0 gradient steps on SmolLM2-1.7B**:

  1. **Cross-Tokenizer Word-Boundary `R_read`:** Uses `return_offsets_mapping=True` on 400 unlabeled
     GSM8K questions to extract ~15k exact prefix-matched hidden states `(h_A, h_B)` at word boundaries
     and solves both Ridge and Orthogonal Procrustes (`R_read: 2048 -> 1536`).
  2. **Cross-Tokenizer Shared-Vocab `P_lmhead`:** Matches ~38.9k exact decoded single-token strings
     between Qwen2.5 and SmolLM2 and solves both exact logit-preserving Ridge (`E_B P ≈ E_A`) and
     Orthogonal Procrustes (*Plato's Key*, `P = s * U @ Vt`, `P^T P = s^2 I`).
  3. **Strict Audit on `n=120` held-out GSM8K + WikiText-2 PPL:**
     - Scalar `alpha` chosen strictly on a disjoint `n=24` dev split (zero test leakage).
     - Compares `B_base`, `B_true_random_socket` (null control, matched norm),
       `B_zero_train_Ridge`, and `B_zero_train_Procrustes` with McNemar `w/l`, `p`-values,
       `hash_rate`, `avg_tok`, and `WikiText-2 PPL`.

Launch (mandatory `--spawn` pattern):
  python -m modal run --detach scripts/modal_w2w_gsm8k_cross_family.py --spawn
"""
from __future__ import annotations

import json
import math
import os
import re
import threading
import time

import modal

APP_NAME = "hydrastream-w2w-gsm8k-cross-family"
VOL_NAME = "hydrastream-vol"
VOL_ROOT = "/vol/w2w_gsm8k_cross_family"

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
    model_b: str = "HuggingFaceTB/SmolLM2-1.7B",
) -> dict:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from datasets import load_dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t_start = time.time()
    run_dir = f"{VOL_ROOT}/qwen15_to_smollm17"
    os.makedirs(run_dir, exist_ok=True)
    dev = "cuda"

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

    class LinearSkillOperator(nn.Module):
        """Pure low-rank (`rank=128`) linear operator: `rms_norm_unit(h_mid) -> tap -> out -> lm_head`."""

        def __init__(self, d_model: int, rank: int = 128, logit_cap: float = 12.0) -> None:
            super().__init__()
            self.d_model = d_model
            self.rank = rank
            self.logit_cap = logit_cap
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
        def __init__(self, model, op: LinearSkillOperator | None, l_read: int, alpha: float = 1.0) -> None:
            self.model, self.op, self.l_read, self.alpha = model, op, l_read, alpha
            self._hooks = []
            self._dh = None

        def __enter__(self):
            if self.op is None or self.alpha == 0.0:
                return self

            def _read_hook(_m, _i, out):
                h = out[0] if isinstance(out, tuple) else out
                self._dh = self.op.forward_delta_h(h.detach()) * self.alpha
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
        tok = AutoTokenizer.from_pretrained(name, use_fast=True)
        tok.padding_side = "left"
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        m = AutoModelForCausalLM.from_pretrained(name, torch_dtype=torch.bfloat16, attn_implementation="sdpa").to(dev)
        m.eval()
        for p in m.parameters():
            p.requires_grad_(False)
        return tok, m

    tok_a, m_a = load_llm(model_a)
    tok_b, m_b = load_llm(model_b)
    D_a, D_b = m_a.config.hidden_size, m_b.config.hidden_size
    L_read_a, L_read_b = m_a.config.num_hidden_layers // 2, m_b.config.num_hidden_layers // 2
    V_a, V_b = m_a.lm_head.weight.shape[0], m_b.lm_head.weight.shape[0]
    log(f"A={model_a} (d={D_a}, R={L_read_a}, V={V_a}) -> B={model_b} (d={D_b}, R={L_read_b}, V={V_b})")

    ds = load_dataset("openai/gsm8k", "main")
    train_rows = list(ds["train"])
    dev_rows = list(ds["test"])[120:144]   # 24 disjoint dev problems for alpha selection
    test_rows = list(ds["test"])[:120]     # 120 strictly held-out test problems

    # WikiText-2 for collateral prose PPL audit
    wiki = load_dataset("wikitext", "wikitext-2-raw-v1", split="test")
    wiki_text = "\n\n".join(x["text"] for x in wiki if len(x["text"].strip()) > 40)
    wiki_ids_b = tok_b.encode(wiki_text, add_special_tokens=False)
    wiki_chunks_b = [torch.tensor(wiki_ids_b[i:i + 256], dtype=torch.long) for i in range(0, min(len(wiki_ids_b) - 256, 48 * 256), 256)]

    def fmt_q(q: str) -> str:
        return f"Question: {q.strip()}\nAnswer: Let's solve this step by step.\n"

    @torch.no_grad()
    def eval_wiki_ppl_b(op: LinearSkillOperator | None, alpha: float = 1.0) -> float:
        total_nll, total_toks = 0.0, 0
        with LinearHook(m_b, op, L_read_b, alpha=alpha):
            for i in range(0, len(wiki_chunks_b), 8):
                ids = torch.stack(wiki_chunks_b[i:i + 8]).to(dev)
                logits = m_b(input_ids=ids, use_cache=False).logits
                loss = F.cross_entropy(logits[:, :-1, :].reshape(-1, logits.shape[-1]), ids[:, 1:].reshape(-1), reduction="sum")
                total_nll += loss.item()
                total_toks += ids[:, 1:].numel()
        return round(math.exp(total_nll / total_toks), 3)

    # ---------------- Step 1: Cross-Tokenizer Word-Boundary R_read + Shared-Vocab P_lmhead ----------------
    def solve_ridge(X: torch.Tensor, Y: torch.Tensor, reg_scale: float = 1e-2) -> torch.Tensor:
        Xd, Yd = X.double(), Y.double()
        lam = reg_scale * (Xd.pow(2).sum() / Xd.shape[1])
        return torch.linalg.solve(Xd.T @ Xd + lam * torch.eye(Xd.shape[1], device=X.device, dtype=torch.float64), Xd.T @ Yd).float()

    def solve_procrustes(X: torch.Tensor, Y: torch.Tensor) -> torch.Tensor:
        """Orthogonal Procrustes `W = s * U @ Vt` minimizing `||X W - Y||_F` with orthonormal/semi-orthogonal W."""
        Xd, Yd = X.double(), Y.double()
        U, S, Vt = torch.linalg.svd(Xd.T @ Yd, full_matrices=False)
        R = U @ Vt  # (d_x, d_y)
        # Optimal global scalar scale preserving exact angles
        num = (Xd @ R * Yd).sum()
        den = (Xd @ R).pow(2).sum().clamp_min(1e-12)
        return (R * (num / den)).float()

    t_r = time.time()
    unlabeled_texts = [fmt_q(r["question"]) for r in train_rows[:400]]

    @torch.no_grad()
    def collect_word_boundary_pairs(texts: list[str]) -> tuple[torch.Tensor, torch.Tensor]:
        ha_list, hb_list = [], []
        for txt in texts:
            ea = tok_a(txt, return_offsets_mapping=True, add_special_tokens=True)
            eb = tok_b(txt, return_offsets_mapping=True, add_special_tokens=True)
            # Map non-zero character end offset -> last token index ending at that char
            end_a = {end: idx for idx, (st, end) in enumerate(ea["offset_mapping"]) if end > st and idx > 0}
            end_b = {end: idx for idx, (st, end) in enumerate(eb["offset_mapping"]) if end > st and idx > 0}
            shared_ends = sorted(set(end_a.keys()) & set(end_b.keys()))
            if not shared_ends:
                continue
            ia = torch.tensor([ea["input_ids"]], device=dev)
            ib = torch.tensor([eb["input_ids"]], device=dev)
            ha = LinearSkillOperator.rms_norm_unit(
                m_a.model(input_ids=ia, output_hidden_states=True, use_cache=False).hidden_states[L_read_a][0]
            )
            hb = LinearSkillOperator.rms_norm_unit(
                m_b.model(input_ids=ib, output_hidden_states=True, use_cache=False).hidden_states[L_read_b][0]
            )
            idx_a = torch.tensor([end_a[c] for c in shared_ends], device=dev)
            idx_b = torch.tensor([end_b[c] for c in shared_ends], device=dev)
            ha_list.append(ha[idx_a])
            hb_list.append(hb[idx_b])
        return torch.cat(ha_list, 0), torch.cat(hb_list, 0)

    Ha_wb, Hb_wb = collect_word_boundary_pairs(unlabeled_texts)
    R_read_ridge = solve_ridge(Hb_wb, Ha_wb, reg_scale=1e-2)       # (D_b, D_a)
    R_read_proc = solve_procrustes(Hb_wb, Ha_wb)                   # (D_b, D_a)
    r2_read_ridge = 1.0 - (Hb_wb @ R_read_ridge - Ha_wb).pow(2).sum().item() / Ha_wb.pow(2).sum().item()
    r2_read_proc = 1.0 - (Hb_wb @ R_read_proc - Ha_wb).pow(2).sum().item() / Ha_wb.pow(2).sum().item()

    # Shared-string lm_head alignment (exact logit preserving: Eb @ P ≈ Ea)
    def build_tok_map(tok, limit: int) -> dict[str, int]:
        ids = list(range(limit))
        dec = tok.batch_decode([[i] for i in ids], skip_special_tokens=False)
        mp: dict[str, int] = {}
        for i, s in zip(ids, dec):
            if s and s not in mp:
                mp[s] = i
        return mp

    map_a = build_tok_map(tok_a, min(V_a, len(tok_a)))
    map_b = build_tok_map(tok_b, min(V_b, len(tok_b)))
    shared_strs = sorted(set(map_a.keys()) & set(map_b.keys()))
    ia_s = torch.tensor([map_a[s] for s in shared_strs], device=dev)
    ib_s = torch.tensor([map_b[s] for s in shared_strs], device=dev)
    Ea_s, Eb_s = m_a.lm_head.weight[ia_s].float(), m_b.lm_head.weight[ib_s].float()

    P_lm_ridge = solve_ridge(Eb_s, Ea_s, reg_scale=1e-3)           # (D_b, D_a)
    P_lm_proc = solve_procrustes(Eb_s, Ea_s)                       # (D_b, D_a)
    r2_lm_ridge = 1.0 - (Eb_s @ P_lm_ridge - Ea_s).pow(2).sum().item() / Ea_s.pow(2).sum().item()
    r2_lm_proc = 1.0 - (Eb_s @ P_lm_proc - Ea_s).pow(2).sum().item() / Ea_s.pow(2).sum().item()
    log(
        f"[Cross-Family Align in {time.time() - t_r:.1f}s] wb_pairs={Ha_wb.shape[0]} shared_vocab={len(shared_strs)} | "
        f"R2_read(Ridge={r2_read_ridge:.3f}, Proc={r2_read_proc:.3f}) | "
        f"R2_lmhead(Ridge={r2_lm_ridge:.3f}, Proc={r2_lm_proc:.3f})"
    )

    # ---------------- Step 2: Train Pure Rank-128 Linear Skill Operator ONLY on Qwen2.5-1.5B ----------------
    torch.manual_seed(42)
    op_a = LinearSkillOperator(D_a, rank=128).to(dev)
    tok_a.padding_side = "right"
    opt = torch.optim.AdamW(op_a.parameters(), lr=2e-3, weight_decay=1e-2)
    steps, bs = 350, 8
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
    op_a.train()
    rng_i = 0
    with LinearHook(m_a, op_a, L_read_a):
        for step in range(1, steps + 1):
            batch = [train_rows[(rng_i + k) % len(train_rows)] for k in range(bs)]
            rng_i += bs
            prompts = [fmt_q(r["question"]) for r in batch]
            fulls = [fmt_q(r["question"]) + r["answer"].strip() + tok_a.eos_token for r in batch]
            enc = tok_a(fulls, padding=True, truncation=True, max_length=384, return_tensors="pt").to(dev)
            p_lens = [len(tok_a.encode(p, add_special_tokens=True)) for p in prompts]
            labels = enc["input_ids"].clone()
            labels[enc["attention_mask"] == 0] = -100
            for bi, pl in enumerate(p_lens):
                labels[bi, :pl] = -100
            logits = m_a(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"], use_cache=False).logits
            loss = F.cross_entropy(logits[:, :-1, :].reshape(-1, logits.shape[-1]), labels[:, 1:].reshape(-1), ignore_index=-100)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(op_a.parameters(), 1.0)
            opt.step(); sched.step()
            if step in (175, steps):
                log(f"  [Qwen1.5B-Linear128] step {step}/{steps} | loss={loss.item():.3f}")
    op_a.eval()

    def fold_linear(R_read: torch.Tensor, P_lm: torch.Tensor) -> LinearSkillOperator:
        op_b = LinearSkillOperator(D_b, rank=op_a.rank, logit_cap=op_a.logit_cap).to(dev)
        with torch.no_grad():
            op_b.tap_proj.weight.copy_(op_a.tap_proj.weight @ R_read.T)
            op_b.out_proj.weight.copy_(P_lm @ op_a.out_proj.weight)
        op_b.eval()
        return op_b

    def make_random_null(ref_op: LinearSkillOperator) -> LinearSkillOperator:
        torch.manual_seed(999)
        op_r = LinearSkillOperator(D_b, rank=ref_op.rank, logit_cap=ref_op.logit_cap).to(dev)
        with torch.no_grad():
            wt = torch.randn_like(ref_op.tap_proj.weight)
            wo = torch.randn_like(ref_op.out_proj.weight)
            op_r.tap_proj.weight.copy_(wt * (ref_op.tap_proj.weight.norm() / wt.norm()))
            op_r.out_proj.weight.copy_(wo * (ref_op.out_proj.weight.norm() / wo.norm()))
        op_r.eval()
        return op_r

    @torch.no_grad()
    def eval_gsm8k(model, tok, op: LinearSkillOperator | None, l_r: int, rows: list, tag: str, alpha: float = 1.0, bs: int = 30) -> dict:
        tok.padding_side = "left"
        t0 = time.time()
        hits: list[bool] = []
        hash_hits = 0
        toks_sum = 0
        for i in range(0, len(rows), bs):
            batch = rows[i:i + bs]
            prompts = [fmt_q(r["question"]) for r in batch]
            enc = tok(prompts, padding=True, return_tensors="pt").to(dev)
            in_len = enc["input_ids"].shape[1]
            with LinearHook(model, op, l_r, alpha=alpha):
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
        log(f"==> [{tag:28s}] n={len(rows):3d} acc={100*acc:5.1f}% ({sum(hits)}/{len(hits)}) | hash={100*hr:4.1f}% | tok={avg_t:5.1f} | {time.time()-t0:.1f}s")
        return {"acc": acc, "hash_rate": hr, "avg_tok": avg_t, "hits": hits}

    # ---------------- Step 3: Evaluate Source, Base, Dev-Alpha Selection, & Held-Out Audit ----------------
    arms: dict[str, dict] = {}
    a_base = eval_gsm8k(m_a, tok_a, None, L_read_a, test_rows, "A_base (Qwen1.5B)")
    a_skill = eval_gsm8k(m_a, tok_a, op_a, L_read_a, test_rows, "A_skill (Qwen1.5B+Lin128)")
    arms["A_base"] = {k: v for k, v in a_base.items() if k != "hits"}
    arms["A_skill"] = {k: v for k, v in a_skill.items() if k != "hits"}

    b_base = eval_gsm8k(m_b, tok_b, None, L_read_b, test_rows, "B_base (SmolLM2-1.7B)")
    ppl_base = eval_wiki_ppl_b(None)
    arms["B_base"] = {**{k: v for k, v in b_base.items() if k != "hits"}, "wiki_ppl": ppl_base}
    log(f"  [WikiText-2 PPL] B_base = {ppl_base}")

    op_b_ridge = fold_linear(R_read_ridge, P_lm_ridge)
    op_b_proc = fold_linear(R_read_proc, P_lm_proc)

    # Select alpha strictly on disjoint n=24 dev split
    def pick_alpha(op_b: LinearSkillOperator, label: str) -> float:
        best_a, best_acc = 1.0, -1.0
        for al in (0.5, 1.0, 1.5, 2.0, 3.0):
            r = eval_gsm8k(m_b, tok_b, op_b, L_read_b, dev_rows, f"dev_{label}_a={al}", alpha=al, bs=24)
            if r["acc"] > best_acc:
                best_acc, best_a = r["acc"], al
        log(f"  ==> [{label}] Selected alpha={best_a} on dev (acc={100*best_acc:.1f}%)")
        return best_a

    al_ridge = pick_alpha(op_b_ridge, "Ridge")
    al_proc = pick_alpha(op_b_proc, "Procrustes")

    b_ridge = eval_gsm8k(m_b, tok_b, op_b_ridge, L_read_b, test_rows, f"B_zero_train_Ridge (a={al_ridge})", alpha=al_ridge)
    ppl_ridge = eval_wiki_ppl_b(op_b_ridge, alpha=al_ridge)

    b_proc = eval_gsm8k(m_b, tok_b, op_b_proc, L_read_b, test_rows, f"B_zero_train_Proc (a={al_proc})", alpha=al_proc)
    ppl_proc = eval_wiki_ppl_b(op_b_proc, alpha=al_proc)

    op_rand = make_random_null(op_b_proc)
    b_rand = eval_gsm8k(m_b, tok_b, op_rand, L_read_b, test_rows, f"B_random_null (a={al_proc})", alpha=al_proc)
    ppl_rand = eval_wiki_ppl_b(op_rand, alpha=al_proc)

    arms["B_random_null"] = {
        **{k: v for k, v in b_rand.items() if k != "hits"},
        "alpha": al_proc, "wiki_ppl": ppl_rand,
        "vs_base": mcnemar_exact(b_rand["hits"], b_base["hits"]),
    }
    arms["B_zero_train_Ridge"] = {
        **{k: v for k, v in b_ridge.items() if k != "hits"},
        "alpha": al_ridge, "wiki_ppl": ppl_ridge,
        "vs_base": mcnemar_exact(b_ridge["hits"], b_base["hits"]),
        "vs_random": mcnemar_exact(b_ridge["hits"], b_rand["hits"]),
    }
    arms["B_zero_train_Procrustes"] = {
        **{k: v for k, v in b_proc.items() if k != "hits"},
        "alpha": al_proc, "wiki_ppl": ppl_proc,
        "vs_base": mcnemar_exact(b_proc["hits"], b_base["hits"]),
        "vs_random": mcnemar_exact(b_proc["hits"], b_rand["hits"]),
    }

    summary = {
        "run": "gsm8k_cross_family_v8",
        "model_a": model_a,
        "model_b": model_b,
        "n_test": len(test_rows),
        "wb_pairs": int(Ha_wb.shape[0]),
        "shared_vocab": len(shared_strs),
        "r2_read": {"ridge": r2_read_ridge, "procrustes": r2_read_proc},
        "r2_lmhead": {"ridge": r2_lm_ridge, "procrustes": r2_lm_proc},
        "wall_s": time.time() - t_start,
        "arms": arms,
    }
    save_json(f"{run_dir}/summary.json", summary)
    stop.set()
    vol.commit()
    log("DONE Cross-Family GSM8K v8.")
    return summary


@app.local_entrypoint()
def main(spawn: bool = False) -> None:
    if spawn:
        fc = run.spawn()
        print(f"Spawned cross-family GSM8K v8 function call: {fc.object_id}")
    else:
        print(json.dumps(run.remote(), indent=2))
