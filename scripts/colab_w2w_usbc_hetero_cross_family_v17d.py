"""Colab GPU v17d: Cross-Family + Cross-Tokenizer Heterogeneous Neural USB-C Hub.

First simultaneous plug-and-play of **Factual Memory (`DirectKVBank`) + Math Reasoning Skill (`Rank-128 Linear Op`)
+ Prose Guard (`Off`)** across **DIFFERENT LLM FAMILIES AND TOKENIZERS** with **0 gradient steps on Target B**:

  - Author A: Qwen/Qwen2.5-1.5B          (151,936 BPE, D=1536, 28L)
  - Target B: HuggingFaceTB/SmolLM2-1.7B (49,152 BPE,  D=2048, 24L) — 0 gradient steps!

Alignment (100% generic / zero task leakage):
  - Pin 1 (`u_key`): Procrustes on 4k disjoint entity names (single global `mu_k`).
  - Pin 2 (`u_desc` & `R_read`): Word-boundary `offset_mapping` alignment on generic WikiText-2 ONLY!
  - Pin 3 (`u_val` & `R_lmhead`): Shared decoded `lm_head` tokens (~38.9k, excluding all factual answer tokens!).

Evaluates End-to-End on SmolLM2-1.7B (0 grad steps):
  1. 4-Way Cross-Family Heterogeneous Routing (`[Off Prose, City KV, Pet KV, GSM8K Skill]`):
     `HotPlug-1vsOff` vs `Joint-4Way` vs `CTRL-Shuffled`.
  2. Task 1 — WikiText-2 PPL (Prose Guard): `Base` vs `AlwaysOn-Skill (alpha=1.5)` vs `USB-C Hetero Hub (routed)`.
  3. Task 2 — Factual KV Memory (`128` 2-way colliding facts, `49k` full-vocab): `Base` vs `SumAll2` vs `USB-C Hub` vs `Oracle` vs `CTRL-Shuffled`.
  4. Task 3 — GSM8K Math (`n=120` greedy, `alpha=1.5`): `Base` vs `USB-C Hub` vs `Oracle Skill` vs `CTRL-Random`.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import random
import re
import time
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


SYL = [
    "ka", "vor", "thel", "mi", "zan", "ru", "qel", "dro", "fen", "lys", "bar", "tok", "nim", "sar", "ve",
    "gor", "ul", "pra", "shi", "mon", "tes", "kir", "bel", "dun", "ix", "ola", "ren", "cav", "jo", "wyn",
]

RELATIONS = [
    ("city", "", "{e}", " lives in the city of", [
        "Paris", "London", "Tokyo", "Berlin", "Madrid", "Rome", "Moscow", "Cairo", "Lima", "Seoul",
        "Sydney", "Toronto", "Chicago", "Boston", "Miami", "Dallas", "Denver", "Austin", "Vienna", "Prague",
    ]),
    ("pet", "The pet of ", "{e}", " is a", [
        "cat", "dog", "horse", "cow", "pig", "sheep", "goat", "lion", "tiger", "bear",
        "wolf", "fox", "deer", "rabbit", "mouse", "bird", "eagle", "owl", "duck", "fish",
    ]),
]

MULTI_TRAIN_TEMPLATES = {
    0: ["{e} lives in the city of", "{e} resides in the town of", "The hometown of {e} is"],
    1: ["The pet of {e} is a", "{e} owns a pet", "{e} keeps a domestic animal which is a"],
}


def save_json(path: str, obj: dict[str, Any]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)
    os.replace(tmp, path)


def parse_answer(text: str) -> tuple[str | None, str | None, bool]:
    m = re.search(r"####\s*([-+]?[\d,]+(?:\.\d+)?)", text)
    if m:
        num = m.group(1).replace(",", "").strip()
        return num, num, True
    nums = re.findall(r"[-+]?\d[\d,]*(?:\.\d+)?", text)
    lenient = nums[-1].replace(",", "").strip() if nums else None
    return None, lenient, False


def mcnemar_p(wins: int, losses: int) -> float:
    n = wins + losses
    if n == 0:
        return 1.0
    k = min(wins, losses)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n)
    return min(1.0, 2.0 * tail)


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


def prompt_text(name: str, r: int) -> str:
    _, pre, _, suf, _ = RELATIONS[r]
    return pre + name + suf


def single_tok_id(tok, word: str) -> int | None:
    ids_sp = tok.encode(" " + word, add_special_tokens=False)
    if len(ids_sp) == 1:
        return ids_sp[0]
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


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)).to(x.dtype) * self.weight.to(x.dtype)


class LinearSkillOperator(nn.Module):
    def __init__(self, d_model: int, d_side: int = 128, z_cap: float = 3.5, logit_cap: float = 12.0) -> None:
        super().__init__()
        self.d_model, self.d_side, self.z_cap, self.logit_cap = d_model, d_side, z_cap, logit_cap
        self.tap_proj = nn.Linear(d_model, d_side, bias=False)
        self.side_norm = RMSNorm(d_side)
        self.write_proj = nn.Linear(d_side, d_model, bias=False)
        self.out_proj = nn.Linear(d_side, d_model, bias=False)
        nn.init.normal_(self.tap_proj.weight, std=0.02)
        nn.init.zeros_(self.write_proj.weight)
        nn.init.zeros_(self.out_proj.weight)

    @staticmethod
    def rms_norm_unit(h: torch.Tensor) -> torch.Tensor:
        xf = h.float()
        return xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + 1e-6)

    def forward_side(self, h_read: torch.Tensor) -> torch.Tensor:
        z = self.side_norm(self.tap_proj(self.rms_norm_unit(h_read)))
        return self.z_cap * torch.tanh(z / self.z_cap)


class SkillHook:
    def __init__(self, model, op: LinearSkillOperator | None, l_read: int, l_write: int, alpha: float = 1.0, active_mask: torch.Tensor | None = None):
        self.model, self.op, self.l_read, self.l_write = model, op, l_read, l_write
        self.alpha = alpha
        self.active_mask = active_mask
        self._hooks: list = []
        self._z = None

    def __enter__(self):
        if self.op is None:
            return self

        def _read(_m, _i, out):
            h = out[0] if isinstance(out, tuple) else out
            z = self.op.forward_side(h.detach())
            if self.active_mask is not None:
                z = z * self.active_mask.view(-1, 1, 1).to(z.dtype)
            self._z = z
            return out

        def _write(_m, _i, out):
            # Cross-family linear skill operator writes ONLY through exact logit-preserving `lm_head` (`out_proj`)!
            return out

        def _head(_m, _i, out):
            if self._z is None:
                return out
            zc = self._z[:, -out.shape[1]:, :]
            dh = self.op.out_proj(zc).to(self.model.lm_head.weight.dtype)
            dl = self.alpha * F.linear(dh, self.model.lm_head.weight)
            dl = self.op.logit_cap * torch.tanh(dl / self.op.logit_cap)
            return out + dl.to(out.dtype)

        self._hooks.append(self.model.model.layers[self.l_read - 1].register_forward_hook(_read))
        self._hooks.append(self.model.model.layers[self.l_write - 1].register_forward_hook(_write))
        self._hooks.append(self.model.lm_head.register_forward_hook(_head))
        return self

    def __exit__(self, *exc):
        for h in self._hooks:
            h.remove()
        self._hooks.clear()
        self._z = None


class BlindKVInjector:
    def __init__(self, model, l_read: int, l_write: int, mu_k: torch.Tensor, kv_scale: float = 32.0) -> None:
        self.mu_k = mu_k
        self.kv_scale = kv_scale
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


def fit_binary_descriptor(U_pos: torch.Tensor, U_off: torch.Tensor, seed: int = 42) -> tuple[torch.Tensor, torch.Tensor]:
    torch.manual_seed(seed)
    X = torch.cat([U_pos, U_off], dim=0)
    y = torch.cat([torch.ones(U_pos.shape[0], device=X.device), torch.zeros(U_off.shape[0], device=X.device)], dim=0)
    lin = nn.Linear(X.shape[1], 1, bias=True, device=X.device)
    nn.init.zeros_(lin.weight)
    nn.init.zeros_(lin.bias)
    opt = torch.optim.AdamW(lin.parameters(), lr=3e-2, weight_decay=5e-2)
    for _ in range(300):
        opt.zero_grad(set_to_none=True)
        F.binary_cross_entropy_with_logits(lin(X).squeeze(-1) * 10.0, y).backward()
        opt.step()
    return lin.weight.detach().squeeze(0).clone(), lin.bias.detach().squeeze(0).clone()


def fit_joint_clf(U_tr: torch.Tensor, y_tr: torch.Tensor, n_classes: int) -> nn.Linear:
    torch.manual_seed(42)
    clf = nn.Linear(U_tr.shape[1], n_classes, bias=False, device=U_tr.device)
    opt = torch.optim.AdamW(clf.parameters(), lr=2e-2, weight_decay=5e-2)
    for _ in range(300):
        opt.zero_grad(set_to_none=True)
        F.cross_entropy(clf(U_tr) * 10.0, y_tr).backward()
        opt.step()
    clf.eval()
    return clf


def run_experiment(args: argparse.Namespace) -> dict[str, Any]:
    from datasets import load_dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t_start = time.time()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8) else torch.float16
    os.makedirs(args.out_dir, exist_ok=True)

    def log(msg: str) -> None:
        print(f"[{time.time() - t_start:7.1f}s] {msg}", flush=True)

    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    log(f"v17d Cross-Family Heterogeneous USB-C Hub ({args.model_a} -> {args.model_b}) | GPU={gpu_name}")

    def load_llm(name: str):
        tok = AutoTokenizer.from_pretrained(name, use_fast=True)
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        m = AutoModelForCausalLM.from_pretrained(name, dtype=dtype, attn_implementation="sdpa").to(dev)
        m.eval()
        for p in m.parameters():
            p.requires_grad_(False)
        return tok, m

    tok_a, m_a = load_llm(args.model_a)
    tok_b, m_b = load_llm(args.model_b)
    D_a, D_b = m_a.config.hidden_size, m_b.config.hidden_size
    nL_a, nL_b = m_a.config.num_hidden_layers, m_b.config.num_hidden_layers
    L_key_a, L_mid_a, L_w_a = 4, nL_a // 2, nL_a - 4
    L_key_b, L_mid_b, L_w_b = 4, nL_b // 2, nL_b - 4
    log(f"Loaded A={args.model_a} ({D_a}d, {nL_a}L) -> B={args.model_b} ({D_b}d, {nL_b}L)")

    # Datasets
    wiki_ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")
    wiki_val = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="validation")
    wiki_sents: list[str] = []
    for row in wiki_ds:
        txt = row["text"].strip()
        if not txt or txt.startswith("=") or len(txt) < 50:
            continue
        words = txt.split()
        if len(words) >= 12:
            wiki_sents.append(" ".join(words[: min(24, len(words))]))
        if len(wiki_sents) >= 2000:
            break
    wiki_align = wiki_sents[:1500]       # ~25k word-boundary pairs for Pin 2 & R_read!
    wiki_off_tr = wiki_sents[1500:1620]
    wiki_off_te = wiki_sents[1620:1740]
    wiki_ppl_texts = [r["text"].strip() for r in wiki_val if len(r["text"].strip()) > 120 and not r["text"].strip().startswith("=")][:48]

    gsm = load_dataset("openai/gsm8k", "main")
    gsm_train = list(gsm["train"])
    gsm_test = list(gsm["test"])[:120]

    def fmt_gsm(q: str) -> str:
        # No trailing newline so Pin 2 word-boundary alignment sees a standard word/punctuation token!
        return f"Question: {q.strip()}\nAnswer: Let's solve this step by step."

    # Shared single-token factual answers
    N_VAL, F_Q, N_SLOTS, KV_SCALE = 10, 8, 16, 32.0
    N_WORLDS = 8
    rel_vals: list[list[str]] = []
    answer_strings: set[str] = set()
    for _, _, _, _, vals in RELATIONS:
        ok = [v for v in vals if single_tok_id(tok_a, v) is not None and single_tok_id(tok_b, v) is not None][:N_VAL]
        rel_vals.append(ok)
        for v in ok:
            answer_strings.update([" " + v, v, "▁" + v])
    cand_a = torch.tensor([[single_tok_id(tok_a, v) for v in vs] for vs in rel_vals], device=dev)
    cand_b = torch.tensor([[single_tok_id(tok_b, v) for v in vs] for vs in rel_vals], device=dev)

    rng = random.Random(2026174)
    taken: set[str] = set()
    world_names = [make_names(rng, F_Q, taken) for _ in range(N_WORLDS)]
    desc_tr_names = [make_names(rng, 120, taken) for _ in range(2)]
    pool_names = make_names(rng, 4000, taken)
    world_vals = [[rng.sample(range(N_VAL), F_Q) for _ in range(2)] for _ in range(N_WORLDS)]

    def tokenize_kv(items: list[tuple[str, int]], tok):
        tok.padding_side = "right"
        seqs, epos = [], []
        for n, r in items:
            _, pre, _, suf, _ = RELATIONS[r]
            p_ids = tok.encode(pre + n, add_special_tokens=True)
            f_ids = tok.encode(pre + n + suf, add_special_tokens=True)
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

    @torch.no_grad()
    def extract_ent(model, items, tok, layer, bs=256):
        ids, am, _, ep = tokenize_kv(items, tok)
        buf = []
        for i in range(0, ids.shape[0], bs):
            h = model.model(input_ids=ids[i:i+bs], attention_mask=am[i:i+bs], output_hidden_states=True, use_cache=False).hidden_states[layer]
            buf.append(h[torch.arange(h.shape[0], device=dev), ep[i:i+bs]].float())
        return torch.cat(buf, 0)

    @torch.no_grad()
    def extract_wb_pairs(texts: list[str], bs: int = 32):
        tok_a.padding_side = "right"
        tok_b.padding_side = "right"
        Xa_raw, Xb_raw, Xa_ru, Xb_ru = [], [], [], []
        for i in range(0, len(texts), bs):
            batch = texts[i:i+bs]
            e1 = tok_a(batch, return_tensors="pt", padding=True, truncation=True, max_length=96, return_offsets_mapping=True)
            e2 = tok_b(batch, return_tensors="pt", padding=True, truncation=True, max_length=96, return_offsets_mapping=True)
            h1 = m_a.model(input_ids=e1["input_ids"].to(dev), attention_mask=e1["attention_mask"].to(dev), output_hidden_states=True, use_cache=False).hidden_states[L_mid_a]
            h2 = m_b.model(input_ids=e2["input_ids"].to(dev), attention_mask=e2["attention_mask"].to(dev), output_hidden_states=True, use_cache=False).hidden_states[L_mid_b]
            h1_ru, h2_ru = LinearSkillOperator.rms_norm_unit(h1), LinearSkillOperator.rms_norm_unit(h2)
            for bi, s in enumerate(batch):
                o1, o2 = e1["offset_mapping"][bi].tolist(), e2["offset_mapping"][bi].tolist()
                m1_end = {end: ti for ti, (st, end) in enumerate(o1) if end > st and (end == len(s) or s[end] == " ")}
                m2_end = {end: ti for ti, (st, end) in enumerate(o2) if end > st and (end == len(s) or s[end] == " ")}
                common = sorted(set(m1_end.keys()) & set(m2_end.keys()))
                if len(common) > 2:
                    common = common[1:]
                if common:
                    idx1 = torch.tensor([m1_end[c] for c in common], device=dev)
                    idx2 = torch.tensor([m2_end[c] for c in common], device=dev)
                    Xa_raw.append(h1[bi, idx1].float())
                    Xb_raw.append(h2[bi, idx2].float())
                    Xa_ru.append(h1_ru[bi, idx1])
                    Xb_ru.append(h2_ru[bi, idx2])
        return torch.cat(Xa_raw, 0), torch.cat(Xb_raw, 0), torch.cat(Xa_ru, 0), torch.cat(Xb_ru, 0)

    @torch.no_grad()
    def extract_last_mid(model, texts, tok, layer, bs=32):
        tok.padding_side = "right"
        buf = []
        for i in range(0, len(texts), bs):
            enc = tok(texts[i:i+bs], padding=True, truncation=True, max_length=192, return_tensors="pt").to(dev)
            h = model.model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"], output_hidden_states=True, use_cache=False).hidden_states[layer].float()
            last = enc["attention_mask"].sum(dim=1) - 1
            buf.append(h[torch.arange(h.shape[0], device=dev), last])
        return torch.cat(buf, 0)

    # Pin 1: Entity Read (A -> B)
    pool_items = [(n, i % 2) for i, n in enumerate(pool_names)]
    Ha_ent, Hb_ent = extract_ent(m_a, pool_items, tok_a, L_key_a), extract_ent(m_b, pool_items, tok_b, L_key_b)
    mu_ka, mu_kb = Ha_ent.mean(0), Hb_ent.mean(0)
    Wk_ab = solve_procrustes(Ha_ent - mu_ka, Hb_ent - mu_kb)
    pk = torch.randperm(Hb_ent.shape[0], device=dev, generator=torch.Generator(device=dev).manual_seed(911))
    Wk_ab_s = solve_procrustes(Ha_ent - mu_ka, (Hb_ent - mu_kb)[pk])
    del Ha_ent, Hb_ent

    # Pin 2: Word-Boundary WikiText Descriptor (Procrustes) + Skill R_read (Ridge on rms_norm_unit)
    Xa_raw, Xb_raw, Xa_ru, Xb_ru = extract_wb_pairs(wiki_align)
    mu_da, mu_db = Xa_raw.mean(0), Xb_raw.mean(0)
    Wd_ba = solve_procrustes(Xb_raw - mu_db, Xa_raw - mu_da)
    pd = torch.randperm(Xa_raw.shape[0], device=dev, generator=torch.Generator(device=dev).manual_seed(921))
    Wd_ba_s = solve_procrustes(Xb_raw - mu_db, (Xa_raw - mu_da)[pd])
    R_read = solve_ridge(Xb_ru, Xa_ru, reg_scale=1e-2)
    log(f"Pin 2 + R_read aligned on {Xa_raw.shape[0]:,} cross-tokenizer WikiText word-boundary pairs!")
    del Xa_raw, Xb_raw, Xa_ru, Xb_ru

    # Pin 3: Shared lm_head tokens (excluding ALL factual answer strings!)
    map_a = build_canon_tok_map(tok_a, m_a.lm_head.weight.shape[0])
    map_b = build_canon_tok_map(tok_b, m_b.lm_head.weight.shape[0])
    shared = sorted(s for s in (set(map_a.keys()) & set(map_b.keys())) if s not in answer_strings)
    ia = torch.tensor([map_a[s] for s in shared], device=dev)
    ib = torch.tensor([map_b[s] for s in shared], device=dev)
    Ea, Eb = m_a.lm_head.weight[ia].detach().float(), m_b.lm_head.weight[ib].detach().float()
    # Exact logit-preserving R_lmhead: E_b @ R_lmhead ≈ E_a -> logits_b = E_b @ (R_lmhead @ u_a) ≈ E_a @ u_a!
    R_lmhead = solve_ridge(Eb, Ea, reg_scale=1e-2)  # shape (D_b, D_a)
    Wv_ab = solve_ridge(Ea - Ea.mean(0), Eb - Eb.mean(0), reg_scale=1e-2)
    pv = torch.randperm(Eb.shape[0], device=dev, generator=torch.Generator(device=dev).manual_seed(931))
    Wv_ab_s = solve_ridge(Ea - Ea.mean(0), (Eb - Eb.mean(0))[pv], reg_scale=1e-2)
    log(f"Pin 3 lm_head aligned on {len(shared):,} shared cross-tokenizer tokens (answers excluded).")
    del Ea, Eb
    torch.cuda.empty_cache()

    # ---------------- Compile 3 Heterogeneous Peripherals on Author A (Qwen2.5-1.5B) ----------------
    inj_a = BlindKVInjector(m_a, L_key_a, L_w_a, mu_ka, kv_scale=KV_SCALE)
    carts_Ka, carts_Va = [], []
    for r in range(2):
        items = [(n, r) for w in range(N_WORLDS) for n in world_names[w]]
        ids, am, last, epos = tokenize_kv(items, tok_a)
        vpos = torch.tensor([v for w in range(N_WORLDS) for v in world_vals[w][r]], device=dev)
        y = cand_a[r, vpos]
        gen = torch.Generator(device=dev).manual_seed(300 + r)
        keys = nn.Parameter(torch.randn(N_WORLDS, N_SLOTS, D_a, device=dev, generator=gen) * 0.05)
        vals = nn.Parameter(torch.zeros(N_WORLDS, N_SLOTS, D_a, device=dev))
        opt = torch.optim.AdamW([keys, vals], lr=0.08, weight_decay=2e-2)
        for _ in range(100):
            opt.zero_grad(set_to_none=True)
            Ke = keys.unsqueeze(1).expand(N_WORLDS, F_Q, N_SLOTS, D_a).reshape(N_WORLDS * F_Q, N_SLOTS, D_a)
            Ve = vals.unsqueeze(1).expand(N_WORLDS, F_Q, N_SLOTS, D_a).reshape(N_WORLDS * F_Q, N_SLOTS, D_a)
            inj_a.last, inj_a.epos, inj_a.K, inj_a.V = last, epos, Ke, Ve
            hs = m_a.model(input_ids=ids, attention_mask=am, use_cache=False).last_hidden_state
            logits = m_a.lm_head(hs[torch.arange(hs.shape[0], device=dev), last]).float()
            qn = F.normalize(inj_a.q, dim=-1).unsqueeze(-1)
            max_cos = torch.bmm(F.normalize(Ke, dim=-1), qn).squeeze(-1).max(-1).values
            (F.cross_entropy(logits, y) + 0.5 * (1.0 - max_cos).mean()).backward()
            opt.step()
        inj_a.last = inj_a.epos = inj_a.K = inj_a.V = None
        carts_Ka.append(keys.detach().clone())
        carts_Va.append(vals.detach().clone())
        log(f"  [Qwen-1.5B KV Cart_{r} ({RELATIONS[r][0]})] compiled.")
    inj_a.remove()

    # Pure Rank-128 Linear GSM8K Skill Operator on Author A (300 steps)
    torch.manual_seed(42)
    skill_a = LinearSkillOperator(D_a, d_side=128).to(dev)
    opt_s = torch.optim.AdamW(skill_a.parameters(), lr=2e-3, weight_decay=1e-2)
    sched_s = torch.optim.lr_scheduler.CosineAnnealingLR(opt_s, T_max=300)
    tok_a.padding_side = "right"
    skill_a.train()
    for step in range(1, 301):
        batch = [gsm_train[((step - 1) * 8 + k) % len(gsm_train)] for k in range(8)]
        prompts = [fmt_gsm(r["question"]) for r in batch]
        fulls = [p + "\n" + r["answer"].strip() + tok_a.eos_token for p, r in zip(prompts, batch)]
        enc = tok_a(fulls, padding=True, truncation=True, max_length=384, return_tensors="pt").to(dev)
        p_lens = [len(tok_a.encode(p, add_special_tokens=True)) for p in prompts]
        labels = enc["input_ids"].clone()
        labels[enc["attention_mask"] == 0] = -100
        for bi, pl in enumerate(p_lens):
            labels[bi, :pl] = -100
        opt_s.zero_grad(set_to_none=True)
        with SkillHook(m_a, skill_a, L_mid_a, L_w_a):
            logits = m_a(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"], use_cache=False).logits
        loss = F.cross_entropy(
            logits[:, :-1].contiguous().float().view(-1, logits.size(-1)),
            labels[:, 1:].contiguous().view(-1),
            ignore_index=-100,
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(skill_a.parameters(), 1.0)
        opt_s.step()
        sched_s.step()
        if step in (150, 300):
            log(f"  [Qwen-1.5B Skill_GSM8K] step {step}/300 | loss={loss.item():.3f}")
    skill_a.eval()

    # Zero-train cross-family fold Skill_GSM8K -> SmolLM2-1.7B (pure `Read -> lm_head`, write_proj=0)!
    skill_b = LinearSkillOperator(D_b, d_side=128).to(dev)
    with torch.no_grad():
        skill_b.side_norm.load_state_dict(copy.deepcopy(skill_a.side_norm.state_dict()))
        skill_b.tap_proj.weight.copy_(skill_a.tap_proj.weight @ R_read.T)
        skill_b.write_proj.weight.zero_()
        skill_b.out_proj.weight.copy_(R_lmhead @ skill_a.out_proj.weight)
    skill_b.eval()

    torch.manual_seed(999)
    skill_b_rand = LinearSkillOperator(D_b, d_side=128).to(dev)
    with torch.no_grad():
        for nm in ("tap_proj", "write_proj", "out_proj"):
            ref = getattr(skill_b, nm).weight
            rnd = torch.randn_like(ref)
            rnd.mul_(ref.norm() / rnd.norm().clamp_min(1e-8))
            getattr(skill_b_rand, nm).weight.copy_(rnd)
    skill_b_rand.eval()

    # Independent 1-vs-Off Descriptors on Author A
    Ua_off = F.normalize(extract_last_mid(m_a, wiki_off_tr, tok_a, L_mid_a) - mu_da, dim=-1)
    tr_city = [MULTI_TRAIN_TEMPLATES[0][i % 3].format(e=n) for i, n in enumerate(desc_tr_names[0])]
    tr_pet = [MULTI_TRAIN_TEMPLATES[1][i % 3].format(e=n) for i, n in enumerate(desc_tr_names[1])]
    tr_gsm = [fmt_gsm(r["question"]) for r in gsm_train[3000:3120]]
    Ua_pos = [
        F.normalize(extract_last_mid(m_a, tr_city, tok_a, L_mid_a) - mu_da, dim=-1),
        F.normalize(extract_last_mid(m_a, tr_pet, tok_a, L_mid_a) - mu_da, dim=-1),
        F.normalize(extract_last_mid(m_a, tr_gsm, tok_a, L_mid_a) - mu_da, dim=-1),
    ]
    bin_w, bin_b = [], []
    for k in range(3):
        wb, bb = fit_binary_descriptor(Ua_pos[k], Ua_off, seed=100 + k)
        bin_w.append(wb)
        bin_b.append(bb)
    W_bin, B_bin = torch.stack(bin_w, 0), torch.stack(bin_b, 0)
    clf_joint = fit_joint_clf(torch.cat([Ua_off] + Ua_pos, dim=0), torch.tensor([c for c in range(4) for _ in range(120)], device=dev), 4)

    # ---------------- Evaluate 4-Way Cross-Family Routing on SmolLM2-1.7B ----------------
    te_city = [prompt_text(n, 0) for w in world_names for n in w]
    te_pet = [prompt_text(n, 1) for w in world_names for n in w]
    te_gsm = [fmt_gsm(r["question"]) for r in gsm_test]

    def embed_b(texts: list[str], shuffled: bool = False) -> torch.Tensor:
        Xb = extract_last_mid(m_b, texts, tok_b, L_mid_b) - mu_db
        return F.normalize(Xb @ (Wd_ba_s if shuffled else Wd_ba), dim=-1)

    def route_1vsoff(U: torch.Tensor, tau: float = 0.0) -> torch.Tensor:
        sc = U @ W_bin.T + B_bin.unsqueeze(0)
        mx, arg = sc.max(-1)
        return torch.where(mx >= tau, arg + 1, torch.zeros_like(arg))

    Ub_all = torch.cat([embed_b(wiki_off_te), embed_b(te_city), embed_b(te_pet), embed_b(te_gsm)], dim=0)
    Ub_all_s = torch.cat([embed_b(wiki_off_te, True), embed_b(te_city, True), embed_b(te_pet, True), embed_b(te_gsm, True)], dim=0)
    y_te = torch.cat([
        torch.zeros(len(wiki_off_te), dtype=torch.long, device=dev),
        torch.ones(len(te_city), dtype=torch.long, device=dev),
        torch.full((len(te_pet),), 2, dtype=torch.long, device=dev),
        torch.full((len(te_gsm),), 3, dtype=torch.long, device=dev),
    ])

    p_1vsoff = route_1vsoff(Ub_all)
    p_joint = clf_joint(Ub_all).argmax(-1)
    p_shuf = route_1vsoff(Ub_all_s)

    def summarize_4way(pred: torch.Tensor, tag: str) -> dict[str, Any]:
        ov = (pred == y_te).float().mean().item()
        per = {
            "off_prose": round((pred[y_te == 0] == 0).float().mean().item(), 4),
            "city_kv": round((pred[y_te == 1] == 1).float().mean().item(), 4),
            "pet_kv": round((pred[y_te == 2] == 2).float().mean().item(), 4),
            "gsm8k_skill": round((pred[y_te == 3] == 3).float().mean().item(), 4),
        }
        log(f"==> [Cross-Family 4-Way {tag:14s}] Overall={100*ov:5.1f}% | Off={100*per['off_prose']:5.1f}% City={100*per['city_kv']:5.1f}% Pet={100*per['pet_kv']:5.1f}% GSM8K={100*per['gsm8k_skill']:5.1f}%")
        return {"overall": round(ov, 4), "per_class": per}

    routing = {
        "hotplug_1vsOff": summarize_4way(p_1vsoff, "HotPlug-1vsOff"),
        "joint_4way": summarize_4way(p_joint, "Joint-4Way"),
        "CTRL_shuffled": summarize_4way(p_shuf, "CTRL-Shuffled"),
    }

    # ---------------- Task 1: WikiText-2 PPL (Prose Guard on SmolLM2-1.7B) ----------------
    SKILL_ALPHA = 1.5  # validated cross-family alpha from PRIOR_FINDINGS.md!

    @torch.no_grad()
    def eval_wiki_ppl(op: LinearSkillOperator | None, use_router: bool = False) -> tuple[float, float]:
        tok_b.padding_side = "right"
        nll_sum, tok_cnt, routed_off = 0.0, 0, 0
        for txt in wiki_ppl_texts:
            enc = tok_b(txt, return_tensors="pt", truncation=True, max_length=256).to(dev)
            use_op = op
            if use_router:
                cls = int(route_1vsoff(embed_b([txt], False))[0].item())
                if cls == 0:
                    routed_off += 1
                    use_op = None
                elif cls != 3:
                    use_op = None
            with SkillHook(m_b, use_op, L_mid_b, L_w_b, alpha=SKILL_ALPHA):
                logits = m_b(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"], use_cache=False).logits
            loss = F.cross_entropy(logits[:, :-1].contiguous().float().view(-1, logits.size(-1)), enc["input_ids"][:, 1:].contiguous().view(-1), reduction="sum")
            nll_sum += loss.item()
            tok_cnt += enc["input_ids"].shape[1] - 1
        return round(math.exp(nll_sum / max(tok_cnt, 1)), 4), round(routed_off / len(wiki_ppl_texts), 4)

    ppl_base, _ = eval_wiki_ppl(None, False)
    ppl_always_on, _ = eval_wiki_ppl(skill_b, False)
    ppl_hub_routed, off_rate_ppl = eval_wiki_ppl(skill_b, True)
    log(f"==> [Task 1 WikiText PPL] Base={ppl_base:.3f} | AlwaysOn-Skill(a=1.5)={ppl_always_on:.3f} | USB-C Hetero Hub={ppl_hub_routed:.3f} (Off-routed={100*off_rate_ppl:.1f}%)")

    # ---------------- Task 2: Factual KV Memory (128 2-way colliding facts, 49k vocab!) ----------------
    # SmolLM2-1.7B residual norm at L-4 is ~4x Qwen-1.5B (validated alpha=4.0 in PRIOR_FINDINGS.md)!
    KV_ALPHA = 4.0
    inj_b = BlindKVInjector(m_b, L_key_b, L_w_b, mu_kb, kv_scale=KV_SCALE)

    @torch.no_grad()
    def eval_kv_e2e(mode: str, preds_r0=None, preds_r1=None, shuffled: bool = False) -> dict[str, float]:
        Wk, Wv = (Wk_ab_s, Wv_ab_s) if shuffled else (Wk_ab, Wv_ab)
        Kb = [(carts_Ka[r] @ Wk).unsqueeze(1).expand(N_WORLDS, F_Q, N_SLOTS, D_b).reshape(N_WORLDS * F_Q, N_SLOTS, D_b) for r in range(2)]
        Vb = [(KV_ALPHA * (carts_Va[r] @ Wv)).unsqueeze(1).expand(N_WORLDS, F_Q, N_SLOTS, D_b).reshape(N_WORLDS * F_Q, N_SLOTS, D_b) for r in range(2)]
        K_cat, V_cat = torch.cat(Kb, dim=1), torch.cat(Vb, dim=1)
        rs, fs = [], []
        for r, pr in enumerate([preds_r0, preds_r1]):
            items = [(n, r) for w in range(N_WORLDS) for n in world_names[w]]
            ids, am, last, epos = tokenize_kv(items, tok_b)
            vpos = torch.tensor([v for w in range(N_WORLDS) for v in world_vals[w][r]], device=dev)
            y = cand_b[r, vpos]
            cand_r = cand_b[r].unsqueeze(0).expand(ids.shape[0], N_VAL)
            if mode == "base":
                Kr, Vr = None, None
            elif mode == "sum_all":
                Kr, Vr = K_cat, V_cat
            elif mode == "oracle":
                Kr, Vr = Kb[r], Vb[r]
            else:
                Kr, Vr = torch.zeros_like(Kb[0]), torch.zeros_like(Vb[0])
                for c in (1, 2):
                    mk = (pr == c).view(-1, 1, 1)
                    Kr = torch.where(mk, Kb[c - 1], Kr)
                    Vr = torch.where(mk, Vb[c - 1], Vr)
            inj_b.last, inj_b.epos, inj_b.K, inj_b.V = last, epos, Kr, Vr
            hs = m_b.model(input_ids=ids, attention_mask=am, use_cache=False).last_hidden_state
            logits = m_b.lm_head(hs[torch.arange(hs.shape[0], device=dev), last]).float()
            inj_b.last = inj_b.epos = inj_b.K = inj_b.V = None
            rs.append((torch.gather(logits, 1, cand_r).argmax(-1) == vpos).float().mean().item())
            fs.append((logits.argmax(-1) == y).float().mean().item())
        return {"restricted": round(sum(rs) / 2.0, 4), "full_vocab": round(sum(fs) / 2.0, 4)}

    kv_arms = {
        "B_base": eval_kv_e2e("base"),
        "NoDescriptor_SumAll2": eval_kv_e2e("sum_all"),
        "USBC_HeteroHub_HotPlug": eval_kv_e2e("routed", p_1vsoff[120:184], p_1vsoff[184:248]),
        "Oracle_KV": eval_kv_e2e("oracle"),
        "CTRL_Shuffled": eval_kv_e2e("routed", p_shuf[120:184], p_shuf[184:248], shuffled=True),
    }
    for k, v in kv_arms.items():
        log(f"==> [Task 2 KV 2-Way {k:24s}] restr={100*v['restricted']:5.1f}% | FULL-49K={100*v['full_vocab']:5.1f}%")
    inj_b.remove()

    # ---------------- Task 3: Cross-Family GSM8K Math (n=120 greedy on SmolLM2-1.7B, alpha=1.5!) ----------------
    p_gsm = p_1vsoff[248:]

    @torch.no_grad()
    def eval_gsm(op: LinearSkillOperator | None, tag: str, base_hits: list[bool] | None = None, route_mask: torch.Tensor | None = None) -> tuple[dict[str, Any], list[bool]]:
        tok_b.padding_side = "left"
        hits, hashes = [], []
        bs = 30
        for i in range(0, len(gsm_test), bs):
            batch = gsm_test[i:i+bs]
            prompts = [fmt_gsm(r["question"]) for r in batch]
            enc = tok_b(prompts, padding=True, return_tensors="pt").to(dev)
            in_len = enc["input_ids"].shape[1]
            amask = None if route_mask is None else route_mask[i:i+bs]
            with SkillHook(m_b, op, L_mid_b, L_w_b, alpha=SKILL_ALPHA, active_mask=amask):
                out = m_b.generate(
                    **enc, max_new_tokens=256, do_sample=False, use_cache=True,
                    pad_token_id=tok_b.pad_token_id, eos_token_id=tok_b.eos_token_id,
                )
            for row, seq in zip(batch, out):
                gen = tok_b.decode(seq[in_len:], skip_special_tokens=True)
                _, l_num, has_h = parse_answer(gen)
                _, gold, _ = parse_answer(row["answer"])
                hits.append(bool(l_num is not None and gold is not None and l_num == gold))
                hashes.append(has_h)
        acc = sum(hits) / len(hits)
        res: dict[str, Any] = {"acc_lenient": round(acc, 4), "hash_rate": round(sum(hashes) / len(hashes), 4)}
        wl = ""
        if base_hits is not None:
            w = sum(1 for a, b in zip(hits, base_hits) if a and not b)
            l = sum(1 for a, b in zip(hits, base_hits) if not a and b)
            pv = mcnemar_p(w, l)
            res.update({"wins": w, "losses": l, "mcnemar_p": round(pv, 4)})
            wl = f" | {w}w/{l}l (p={pv:.4f})"
        log(f"==> [Task 3 GSM8K {tag:24s}] lenient={100*acc:5.1f}%{wl}")
        return res, hits

    gsm_base, base_hits = eval_gsm(None, "SmolLM2_Base")
    gsm_hub, _ = eval_gsm(skill_b, "USBC_HeteroHub_HotPlug", base_hits, route_mask=(p_gsm == 3))
    gsm_oracle, _ = eval_gsm(skill_b, "Oracle_Skill_Linear", base_hits)
    gsm_rand, _ = eval_gsm(skill_b_rand, "CTRL_Random_Socket", base_hits)

    summary = {
        "run": "w2w_usbc_hetero_cross_family_v17d",
        "gpu": gpu_name,
        "models": {"author_A": args.model_a, "target_B": args.model_b},
        "skill_alpha": SKILL_ALPHA,
        "routing_4way_hetero": routing,
        "task1_wikitext_ppl": {"base": ppl_base, "always_on_skill": ppl_always_on, "usbc_hetero_hub": ppl_hub_routed, "off_routed_rate": off_rate_ppl},
        "task2_kv_memory_128facts": kv_arms,
        "task3_gsm8k_120": {"SmolLM2_Base": gsm_base, "USBC_HeteroHub_HotPlug": gsm_hub, "Oracle_Skill_Linear": gsm_oracle, "CTRL_Random_Socket": gsm_rand},
        "wall_s": round(time.time() - t_start, 1),
    }
    save_json(f"{args.out_dir}/summary.json", summary)
    log(f"DONE v17d Cross-Family Heterogeneous USB-C Hub in {summary['wall_s']}s!")
    return summary


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="v17d Cross-Family Heterogeneous Neural USB-C Hub")
    p.add_argument("--out-dir", type=str, default="runs/w2w_usbc_hetero_cross_family_v17d")
    p.add_argument("--model-a", type=str, default="Qwen/Qwen2.5-1.5B")
    p.add_argument("--model-b", type=str, default="HuggingFaceTB/SmolLM2-1.7B")
    return p.parse_args()


if __name__ == "__main__":
    run_experiment(parse_args())
