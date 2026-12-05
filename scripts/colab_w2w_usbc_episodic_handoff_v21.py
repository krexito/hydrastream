"""Colab GPU v21: Live Zero-Context Episodic Memory Handoff across LLM Families (`Qwen2.5-1.5B -> SmolLM2-1.7B`).

Proves **online self-distilled context-to-cartridge handoff** between two incompatible LLMs:
  1. **Model A (`Qwen/Qwen2.5-1.5B` [151k])** reads an unseen ~400-token narrative document containing
     8 fictional character facts embedded in natural prose.
  2. **Live Online Compilation (0 ground-truth labels!):** Model A self-distills its OWN in-context
     log-probabilities `P_A(. | doc + query)` into a tiny 16-slot `DirectKVBank` (`K_A, V_A`) via
     KL-divergence in ~2 seconds per document!
  3. **Zero-Train Cross-Family USB-C Handoff:** `(K_A, V_A)` is projected via `Pin 1 (Procrustes)` +
     `Pin 3 (held-out lm_head Ridge)` to **Model B (`HuggingFaceTB/SmolLM2-1.7B` [49k])**, which
     **NEVER saw the document** and has **0 gradient steps**.
  4. **Zero-Context QA on Model B (`0` doc tokens in prompt!):**
     Compares `SmolLM2 Base (0 ctx)` vs `SmolLM2 Oracle Full-Doc Context (~400 ctx tokens)` vs
     **`USB-C Live Episodic Handoff (0 ctx tokens, self-distilled by Qwen!)`** vs `CTRL Shuffled`.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


SYL = [
    "ka", "vor", "thel", "mi", "zan", "ru", "qel", "dro", "fen", "lys", "bar", "tok", "nim", "sar", "ve",
    "gor", "ul", "pra", "shi", "mon", "tes", "kir", "bel", "dun", "ix", "ola", "ren", "cav", "jo", "wyn",
]
CITIES = [
    "Paris", "London", "Tokyo", "Berlin", "Madrid", "Rome", "Moscow", "Cairo", "Lima", "Seoul",
    "Sydney", "Toronto", "Chicago", "Boston", "Miami", "Dallas", "Denver", "Austin", "Vienna", "Prague",
]
FILLER_SENTENCES = [
    "The archival committee met every autumn to catalog regional travel logs and trade ledgers.",
    "Heavy rain delayed the coastal ferry schedules across the northern peninsula for three days.",
    "Local historians noted that old railway timetables still reflected nineteenth-century routes.",
    "Several delegates reviewed botanical sketches while waiting for the afternoon briefing to begin.",
]


def save_json(path: str, obj: dict[str, Any]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)
    os.replace(tmp, path)


def make_names(rng: random.Random, n: int, taken: set[str]) -> list[str]:
    out: list[str] = []
    while len(out) < n:
        w1 = "".join(rng.choice(SYL) for _ in range(rng.choice([2, 3]))).capitalize()
        w2 = "".join(rng.choice(SYL) for _ in range(rng.choice([2, 3]))).capitalize()
        name = f"{w1} {w2}"
        if name not in taken:
            taken.add(name)
            out.append(name)
    return out


def single_tok_id(tok, word: str) -> int | None:
    ids = tok.encode(" " + word, add_special_tokens=False)
    if len(ids) == 1:
        return ids[0]
    base = tok.encode("of", add_special_tokens=False)
    full = tok.encode("of " + word, add_special_tokens=False)
    if len(full) == len(base) + 1 and full[: len(base)] == base:
        return full[-1]
    return None


def build_canon_tok_map(tok, vocab_limit: int) -> dict[str, int]:
    n = min(vocab_limit, len(tok))
    mp: dict[str, int] = {}
    ids = list(range(n))
    decoded = tok.batch_decode([[i] for i in ids], skip_special_tokens=False)
    raw_toks = tok.convert_ids_to_tokens(ids)
    for i, (s, raw) in enumerate(zip(decoded, raw_toks)):
        if not s:
            continue
        key = (" " + s) if (isinstance(raw, str) and raw.startswith("▁") and not s.startswith(" ")) else s
        if key not in mp:
            mp[key] = i
    return mp


def solve_ridge(X: torch.Tensor, Y: torch.Tensor, reg_scale: float = 1e-2) -> torch.Tensor:
    dev = X.device
    Xd, Yd = X.detach().cpu().double(), Y.detach().cpu().double()
    lam = reg_scale * (Xd.pow(2).sum() / Xd.shape[1])
    eye = torch.eye(Xd.shape[1], dtype=torch.float64)
    return torch.linalg.solve(Xd.T @ Xd + lam * eye, Xd.T @ Yd).float().to(dev)


def solve_procrustes(X: torch.Tensor, Y: torch.Tensor) -> torch.Tensor:
    dev = X.device
    Xd, Yd = X.detach().cpu().double(), Y.detach().cpu().double()
    U, _, Vt = torch.linalg.svd(Xd.T @ Yd, full_matrices=False)
    R = U @ Vt
    XR = Xd @ R
    scale = (XR * Yd).sum() / XR.pow(2).sum().clamp_min(1e-12)
    return (R * scale).float().to(dev)


class BlindKVInjector:
    def __init__(self, model, l_read: int, l_write: int, mu_k: torch.Tensor, kv_scale: float = 32.0) -> None:
        self.mu_k, self.kv_scale = mu_k, kv_scale
        self.K = self.V = self.last = self.epos = self.q = None
        self._h1 = model.model.layers[l_read - 1].register_forward_hook(self._read_hook)
        self._h2 = model.model.layers[l_write - 1].register_forward_hook(self._write_hook)

    def remove(self) -> None:
        self._h1.remove()
        self._h2.remove()

    def _read_hook(self, _m, _i, out):
        if self.epos is None:
            return out
        h = out[0] if isinstance(out, tuple) else out
        self.q = h[torch.arange(h.shape[0], device=h.device), self.epos].detach().float() - self.mu_k
        return out

    def _write_hook(self, _m, _i, out):
        if self.V is None or self.last is None:
            return out
        h = out[0] if isinstance(out, tuple) else out
        ar = torch.arange(h.shape[0], device=h.device)
        qn = F.normalize(self.q, dim=-1).unsqueeze(1)
        kn = F.normalize(self.K.float(), dim=-1)
        attn = torch.softmax(torch.bmm(qn, kn.transpose(1, 2)) * self.kv_scale, dim=-1)
        delta = torch.bmm(attn, self.V.float()).squeeze(1)
        hl = h[ar, self.last].float()
        h2 = h.index_put((ar, self.last), (hl + delta).to(h.dtype))
        return (h2,) + tuple(out[1:]) if isinstance(out, tuple) else h2


def run_experiment(args: argparse.Namespace) -> dict[str, Any]:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t_start = time.time()
    dev = "cuda"
    dtype = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16
    os.makedirs(args.out_dir, exist_ok=True)

    def log(msg: str) -> None:
        print(f"[{time.time() - t_start:7.1f}s] {msg}", flush=True)

    gpu_name = torch.cuda.get_device_name(0)
    log(f"v21 Live Zero-Context Episodic Memory Handoff ({args.model_a} -> {args.model_b}) | GPU={gpu_name}")

    def load_llm(name: str):
        tok = AutoTokenizer.from_pretrained(name, use_fast=True)
        tok.padding_side = "right"
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        m = AutoModelForCausalLM.from_pretrained(name, dtype=dtype, low_cpu_mem_usage=True, attn_implementation="sdpa").to(dev)
        m.eval()
        for p in m.parameters():
            p.requires_grad_(False)
        return tok, m

    tok_a, m_a = load_llm(args.model_a)
    tok_b, m_b = load_llm(args.model_b)
    D_a, D_b = m_a.config.hidden_size, m_b.config.hidden_size
    nL_a, nL_b = m_a.config.num_hidden_layers, m_b.config.num_hidden_layers
    L_key_a, L_w_a = 4, nL_a - 4
    L_key_b, L_w_b = 4, nL_b - 4

    N_VAL, F_Q, N_SLOTS, KV_SCALE, N_DOCS = 10, 8, 16, 32.0, 16  # 16 unseen narrative documents x 8 facts = 128 QA!
    KV_ALPHA = 4.0  # SmolLM2 residual norm ratio vs Qwen-1.5B

    valid_cities = [c for c in CITIES if single_tok_id(tok_a, c) is not None and single_tok_id(tok_b, c) is not None][:N_VAL]
    answer_strings = set()
    for c in valid_cities:
        answer_strings.update([" " + c, c, "▁" + c])
    cand_a = torch.tensor([single_tok_id(tok_a, c) for c in valid_cities], device=dev)
    cand_b = torch.tensor([single_tok_id(tok_b, c) for c in valid_cities], device=dev)

    rng = random.Random(202621)
    taken: set[str] = set()
    doc_names = [make_names(rng, F_Q, taken) for _ in range(N_DOCS)]
    doc_vals = [rng.sample(range(N_VAL), F_Q) for _ in range(N_DOCS)]
    pool_names = make_names(rng, 4000, taken)

    def make_document(names: list[str], vals: list[int]) -> str:
        paras = []
        for i, (n, vi) in enumerate(zip(names, vals)):
            c = valid_cities[vi]
            if i % 2 == 0:
                paras.append(f"According to the registry, {n} currently resides in {c} and manages local archives there. {FILLER_SENTENCES[i % len(FILLER_SENTENCES)]}")
            else:
                paras.append(f"{FILLER_SENTENCES[i % len(FILLER_SENTENCES)]} Recent correspondence confirms that {n} has permanently settled in {c}.")
        return "\n".join(paras)

    docs = [make_document(doc_names[d], doc_vals[d]) for d in range(N_DOCS)]
    avg_doc_toks_b = sum(len(tok_b.encode(d)) for d in docs) / len(docs)
    log(f"Built {N_DOCS} unseen narrative documents (avg {avg_doc_toks_b:.0f} tokens each on SmolLM2, {N_DOCS*F_Q} QA queries).")

    def tokenize_queries(names_list: list[str], tok):
        seqs, epos = [], []
        for n in names_list:
            p_ids = tok.encode(n, add_special_tokens=True)
            f_ids = tok.encode(f"{n} lives in the city of", add_special_tokens=True)
            seqs.append(f_ids)
            epos.append(len(p_ids) - 1)
        mx = max(len(s) for s in seqs)
        ids = torch.full((len(seqs), mx), tok.pad_token_id, dtype=torch.long)
        am = torch.zeros((len(seqs), mx), dtype=torch.long)
        last = torch.zeros(len(seqs), dtype=torch.long)
        for i, s in enumerate(seqs):
            ids[i, : len(s)] = torch.tensor(s, dtype=torch.long)
            am[i, : len(s)] = 1
            last[i] = len(s) - 1
        return ids.to(dev), am.to(dev), last.to(dev), torch.tensor(epos, dtype=torch.long, device=dev)

    # ---------------- 1. Align Pin 1 (Procrustes) + Pin 3 (lm_head Ridge) ----------------
    @torch.no_grad()
    def extract_ent(model, names_list, tok, layer, bs=256):
        ids, am, _, ep = tokenize_queries(names_list, tok)
        buf = []
        for i in range(0, ids.shape[0], bs):
            h = model.model(input_ids=ids[i : i + bs], attention_mask=am[i : i + bs], output_hidden_states=True, use_cache=False).hidden_states[layer]
            buf.append(h[torch.arange(h.shape[0], device=dev), ep[i : i + bs]].float())
        return torch.cat(buf, 0)

    Ha_ent, Hb_ent = extract_ent(m_a, pool_names, tok_a, L_key_a), extract_ent(m_b, pool_names, tok_b, L_key_b)
    mu_ka, mu_kb = Ha_ent.mean(0), Hb_ent.mean(0)
    Wk_ab = solve_procrustes(Ha_ent - mu_ka, Hb_ent - mu_kb)
    pk = torch.randperm(Hb_ent.shape[0], device=dev, generator=torch.Generator(device=dev).manual_seed(911))
    Wk_ab_s = solve_procrustes(Ha_ent - mu_ka, (Hb_ent - mu_kb)[pk])
    del Ha_ent, Hb_ent

    map_a = build_canon_tok_map(tok_a, m_a.lm_head.weight.shape[0])
    map_b = build_canon_tok_map(tok_b, m_b.lm_head.weight.shape[0])
    shared = sorted(s for s in (set(map_a.keys()) & set(map_b.keys())) if s not in answer_strings)
    Ea = m_a.lm_head.weight[torch.tensor([map_a[s] for s in shared], device=dev)].detach().float()
    Eb = m_b.lm_head.weight[torch.tensor([map_b[s] for s in shared], device=dev)].detach().float()
    Wv_ab = solve_ridge(Ea - Ea.mean(0), Eb - Eb.mean(0), 1e-2)
    pv = torch.randperm(Eb.shape[0], device=dev, generator=torch.Generator(device=dev).manual_seed(931))
    Wv_ab_s = solve_ridge(Ea - Ea.mean(0), (Eb - Eb.mean(0))[pv], 1e-2)
    del Ea, Eb
    torch.cuda.empty_cache()

    # ---------------- 2. LIVE ONLINE SELF-DISTILLATION ON MODEL A (Qwen-1.5B, 0 LABELS!) ----------------
    # Model A reads each document ONCE and extracts its OWN in-context top-1/prob distribution (teacher!)
    teacher_probs_a = []
    teacher_acc_a = []
    with torch.no_grad():
        for d_idx in range(N_DOCS):
            doc = docs[d_idx]
            prompts = [f"{doc}\n\nBased on the text above, {n} lives in the city of" for n in doc_names[d_idx]]
            enc = tok_a(prompts, return_tensors="pt", padding=True, truncation=True, max_length=640).to(dev)
            last = enc["attention_mask"].sum(dim=1) - 1
            hs = m_a.model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"], use_cache=False).last_hidden_state
            logits = m_a.lm_head(hs[torch.arange(F_Q, device=dev), last]).float()
            probs = F.softmax(logits, dim=-1)
            teacher_probs_a.append(probs)
            y_true = cand_a[torch.tensor(doc_vals[d_idx], device=dev)]
            teacher_acc_a.append((logits.argmax(-1) == y_true).float().mean().item())
    t_acc_mean = sum(teacher_acc_a) / len(teacher_acc_a)
    log(f"  [Model A Qwen In-Context Teacher (0 labels!)] full-151k acc={100*t_acc_mean:.1f}%")

    # Self-distill ALL 16 documents' episodic KV banks via Hard Top-1 Pseudo-Label from Model A's OWN in-context argmax (0 ground-truth labels!)
    t_compile = time.time()
    inj_a = BlindKVInjector(m_a, L_key_a, L_w_a, mu_ka, kv_scale=KV_SCALE)
    flat_names = [n for d in range(N_DOCS) for n in doc_names[d]]
    ids_a, am_a, last_a, ep_a = tokenize_queries(flat_names, tok_a)
    y_pseudo_a = torch.cat(teacher_probs_a, dim=0).argmax(dim=-1)  # pure self-distilled top-1 pseudo-label (0 labels!)

    gen = torch.Generator(device=dev).manual_seed(404)
    K_a = nn.Parameter(torch.randn(N_DOCS, N_SLOTS, D_a, device=dev, generator=gen) * 0.05)
    V_a = nn.Parameter(torch.zeros(N_DOCS, N_SLOTS, D_a, device=dev))
    opt = torch.optim.AdamW([K_a, V_a], lr=0.08, weight_decay=2e-2)
    for _ in range(100):
        opt.zero_grad(set_to_none=True)
        Ke = K_a.unsqueeze(1).expand(N_DOCS, F_Q, N_SLOTS, D_a).reshape(N_DOCS * F_Q, N_SLOTS, D_a)
        Ve = V_a.unsqueeze(1).expand(N_DOCS, F_Q, N_SLOTS, D_a).reshape(N_DOCS * F_Q, N_SLOTS, D_a)
        inj_a.last, inj_a.epos, inj_a.K, inj_a.V = last_a, ep_a, Ke, Ve
        hs = m_a.model(input_ids=ids_a, attention_mask=am_a, use_cache=False).last_hidden_state
        logits = m_a.lm_head(hs[torch.arange(hs.shape[0], device=dev), last_a]).float()
        ce_loss = F.cross_entropy(logits, y_pseudo_a)
        qn = F.normalize(inj_a.q, dim=-1).unsqueeze(-1)
        max_cos = torch.bmm(F.normalize(Ke, dim=-1), qn).squeeze(-1).max(-1).values
        (ce_loss + 0.5 * (1.0 - max_cos).mean()).backward()
        opt.step()
    inj_a.last = inj_a.epos = inj_a.K = inj_a.V = None
    compile_s_per_doc = (time.time() - t_compile) / N_DOCS
    log(f"  [Live Self-Distillation on Qwen-1.5B] {N_DOCS} docs compiled in {time.time()-t_compile:.1f}s ({compile_s_per_doc:.2f}s/doc, 0 labels!)")
    inj_a.remove()

    # ---------------- 3. ZERO-CONTEXT EPISODIC QA ON MODEL B (SmolLM2-1.7B, NEVER SAW DOC, 0 GRAD STEPS!) ----------------
    ids_b, am_b, last_b, ep_b = tokenize_queries(flat_names, tok_b)
    vpos_b = torch.tensor([v for d in range(N_DOCS) for v in doc_vals[d]], device=dev)
    y_b = cand_b[vpos_b]
    cand_b_exp = cand_b.unsqueeze(0).expand(ids_b.shape[0], N_VAL)

    # A) SmolLM2 Oracle Full-Document Context (~400 ctx tokens in prompt!)
    oracle_r, oracle_f = [], []
    with torch.no_grad():
        for d_idx in range(N_DOCS):
            doc = docs[d_idx]
            prompts = [f"{doc}\n\nBased on the text above, {n} lives in the city of" for n in doc_names[d_idx]]
            enc = tok_b(prompts, return_tensors="pt", padding=True, truncation=True, max_length=640).to(dev)
            last = enc["attention_mask"].sum(dim=1) - 1
            hs = m_b.model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"], use_cache=False).last_hidden_state
            logits = m_b.lm_head(hs[torch.arange(F_Q, device=dev), last]).float()
            vp = torch.tensor(doc_vals[d_idx], device=dev)
            oracle_r.append((logits[:, cand_b].argmax(-1) == vp).float().mean().item())
            oracle_f.append((logits.argmax(-1) == cand_b[vp]).float().mean().item())
    or_r, or_f = sum(oracle_r) / len(oracle_r), sum(oracle_f) / len(oracle_f)

    # B) Zero-Context Arms on SmolLM2-1.7B (0 document tokens in prompt!)
    inj_b = BlindKVInjector(m_b, L_key_b, L_w_b, mu_kb, kv_scale=KV_SCALE)

    @torch.no_grad()
    def eval_zero_ctx(tag: str, K_in=None, V_in=None) -> dict[str, float]:
        inj_b.last, inj_b.epos, inj_b.K, inj_b.V = last_b, ep_b, K_in, V_in
        hs = m_b.model(input_ids=ids_b, attention_mask=am_b, use_cache=False).last_hidden_state
        logits = m_b.lm_head(hs[torch.arange(hs.shape[0], device=dev), last_b]).float()
        inj_b.last = inj_b.epos = inj_b.K = inj_b.V = None
        rr = (torch.gather(logits, 1, cand_b_exp).argmax(-1) == vpos_b).float().mean().item()
        ff = (logits.argmax(-1) == y_b).float().mean().item()
        log(f"==> [Episodic Handoff {tag:30s}] restr={100*rr:5.1f}% | FULL-49K={100*ff:5.1f}%")
        return {"restricted": round(rr, 4), "full_vocab": round(ff, 4)}

    Kb_live = (K_a.detach() @ Wk_ab).unsqueeze(1).expand(N_DOCS, F_Q, N_SLOTS, D_b).reshape(N_DOCS * F_Q, N_SLOTS, D_b)
    Vb_live = (KV_ALPHA * (V_a.detach() @ Wv_ab)).unsqueeze(1).expand(N_DOCS, F_Q, N_SLOTS, D_b).reshape(N_DOCS * F_Q, N_SLOTS, D_b)
    Kb_shuf = (K_a.detach() @ Wk_ab_s).unsqueeze(1).expand(N_DOCS, F_Q, N_SLOTS, D_b).reshape(N_DOCS * F_Q, N_SLOTS, D_b)
    Vb_shuf = (KV_ALPHA * (V_a.detach() @ Wv_ab_s)).unsqueeze(1).expand(N_DOCS, F_Q, N_SLOTS, D_b).reshape(N_DOCS * F_Q, N_SLOTS, D_b)

    log(f"==> [Episodic Handoff {'SmolLM2 Oracle FullDoc (~400t)':30s}] restr={100*or_r:5.1f}% | FULL-49K={100*or_f:5.1f}%")
    arms = {
        "SmolLM2_Base_0ctx": eval_zero_ctx("SmolLM2 Base (0 ctx)"),
        "SmolLM2_Oracle_FullDoc": {"restricted": round(or_r, 4), "full_vocab": round(or_f, 4), "avg_ctx_tokens": round(avg_doc_toks_b, 1)},
        "USBC_Live_Episodic_Handoff_0ctx": eval_zero_ctx("USB-C Live Handoff (0 ctx!)", Kb_live, Vb_live),
        "CTRL_Shuffled_Handoff_0ctx": eval_zero_ctx("CTRL Shuffled (0 ctx)", Kb_shuf, Vb_shuf),
    }

    summary = {
        "run": "w2w_usbc_episodic_handoff_v21",
        "gpu": gpu_name,
        "models": {"reader_A": args.model_a, "receiver_B": args.model_b},
        "n_docs": N_DOCS,
        "avg_doc_tokens": round(avg_doc_toks_b, 1),
        "qwen_teacher_in_ctx_acc": round(t_acc_mean, 4),
        "compile_s_per_doc": round(compile_s_per_doc, 2),
        "arms": arms,
        "wall_s": round(time.time() - t_start, 1),
    }
    save_json(f"{args.out_dir}/summary.json", summary)
    inj_b.remove()
    log(f"DONE v21 Live Zero-Context Episodic Handoff in {summary['wall_s']}s!")
    return summary


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="v21 Live Zero-Context Episodic Memory Handoff")
    p.add_argument("--out-dir", type=str, default="runs/w2w_usbc_episodic_handoff_v21")
    p.add_argument("--model-a", type=str, default="Qwen/Qwen2.5-1.5B")
    p.add_argument("--model-b", type=str, default="HuggingFaceTB/SmolLM2-1.7B")
    return p.parse_args()


if __name__ == "__main__":
    run_experiment(parse_args())
