"""Colab GPU v17b: 7B-8B Cross-Family Neural USB-C Scale-Up (`Qwen2.5-7B -> 1.7B Bus U -> Llama-3.1-8B`).

Tests whether the Neural USB-C protocol scales from 1.5B-class models to **7B-8B class models** AND
whether a **4.5x smaller 1.7B Universal Bus (`SmolLM2-1.7B`, D=2048)** can transport factual cartridges
and plug-and-play descriptors between two 7B/8B models that NEVER meet, with **0 gradient steps** on Target C:

  - Author A: Qwen/Qwen2.5-7B          (152k BPE, D=3584, 28L)
  - Bus U:    HuggingFaceTB/SmolLM2-1.7B (49k BPE, D=2048, 24L)
  - Target C: unsloth/Meta-Llama-3.1-8B  (128k BPE, D=4096, 32L) — 0 grad steps!

Measures in one sequential-loading (<18 GB peak VRAM on L4) run:
  1. **5-Way Plug-and-Play Hub (`Off + City + Pet + Job + Food`)** on 100% 4-way same-entity collision
     (`512` unseen facts, `128k` FULL-VOCAB accuracy on `Llama-3.1-8B`!).
  2. **Transitive `7B -> 1.7B Bus -> 8B` vs Direct `7B -> 8B` Upper Bound:**
     Quantifies the exact fidelity of routing 7B/8B cartridges through a tiny 1.7B Universal Bus!
  3. **True Hot-Plug Independent `1-vs-Off` (raw & Z-Norm) + `Proto0SGD`** vs `Joint 5-Way` vs `CTRL Shuffled`.
  4. **100% Unseen Paraphrases (`400` novel-wording queries)** never seen by Qwen-7B, SmolLM2-1.7B, or Llama-3.1-8B.

Usage:
  python scripts/colab_w2w_usbc_7b_scaleup_v17b.py --smoke
  python scripts/colab_w2w_usbc_7b_scaleup_v17b.py --out-dir /content/v17b_full
"""
from __future__ import annotations

import argparse
import gc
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

RELATIONS = [
    ("city", "", "{e}", " lives in the city of", [
        "Paris", "London", "Tokyo", "Berlin", "Madrid", "Rome", "Moscow", "Cairo", "Lima", "Seoul", "Dubai",
        "Sydney", "Toronto", "Chicago", "Boston", "Miami", "Dallas", "Denver", "Austin", "Phoenix", "Vienna",
        "Prague", "Athens", "Dublin", "Oslo", "Delhi", "Mumbai", "Bangkok", "Beijing", "Shanghai",
    ]),
    ("pet", "The pet of ", "{e}", " is a", [
        "cat", "dog", "horse", "cow", "pig", "sheep", "goat", "lion", "tiger", "bear", "wolf", "fox", "deer",
        "rabbit", "mouse", "rat", "bird", "eagle", "owl", "duck", "fish", "shark", "whale", "snake", "frog",
        "monkey", "elephant", "zebra", "camel", "spider",
    ]),
    ("job", "", "{e}", " works as a", [
        "doctor", "teacher", "lawyer", "nurse", "farmer", "pilot", "chef", "artist", "writer", "singer", "actor",
        "driver", "soldier", "engineer", "baker", "judge", "banker", "dancer", "painter", "poet", "priest",
        "sailor", "miner", "hunter", "scientist", "student", "manager", "designer",
    ]),
    ("food", "The favorite food of ", "{e}", " is", [
        "apple", "bread", "rice", "cheese", "pizza", "pasta", "soup", "cake", "meat", "chicken", "beef",
        "pork", "salad", "honey", "eggs", "corn", "beans", "banana", "mango", "sugar", "chocolate", "butter",
        "steak", "noodles",
    ]),
]

MULTI_TRAIN_TEMPLATES = {
    0: ["{e} lives in the city of", "{e} resides in the town of", "The hometown of {e} is"],
    1: ["The pet of {e} is a", "{e} owns a pet", "{e} has a domestic animal which is a"],
    2: ["{e} works as a", "The job of {e} is", "{e} is employed as a"],
    3: ["The favorite food of {e} is", "{e} loves eating", "The dish {e} enjoys most is"],
}

UNSEEN_PARAPHRASES = {
    0: ["Which metropolis does {e} call home? It is", "{e} settled down in the capital of"],
    1: ["What creature does {e} care for at home? A", "The animal companion kept by {e} is a"],
    2: ["What is the career of {e}? They serve as a", "{e} earns a living professionally as a"],
    3: ["What meal does {e} crave for dinner? Usually", "The preferred cuisine served to {e} is"],
}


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
    W = torch.linalg.solve(Xd.T @ Xd + lam * eye, Xd.T @ Yd).float()
    return W.to(dev)


def solve_procrustes(X: torch.Tensor, Y: torch.Tensor) -> torch.Tensor:
    dev = X.device
    Xd, Yd = X.detach().cpu().double(), Y.detach().cpu().double()
    U, _, Vt = torch.linalg.svd(Xd.T @ Yd, full_matrices=False)
    R = U @ Vt
    XR = Xd @ R
    scale = (XR * Yd).sum() / XR.pow(2).sum().clamp_min(1e-12)
    return (R * scale).float().to(dev)


def load_hf_model(name: str, dev: str):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(name, use_fast=True)
    tok.padding_side = "right"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    dtype = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8) else torch.float16
    m = AutoModelForCausalLM.from_pretrained(name, dtype=dtype, low_cpu_mem_usage=True, attn_implementation="sdpa").to(dev)
    m.eval()
    for p in m.parameters():
        p.requires_grad_(False)
    return tok, m


def unload_model(*objs) -> None:
    for o in objs:
        del o
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def tokenize_prompts(items: list[tuple[str, int]], tok, dev: str):
    seqs, epos = [], []
    for n, r in items:
        _, pre, _, suf, _ = RELATIONS[r]
        p_ids = tok.encode(pre + n, add_special_tokens=True)
        f_ids = tok.encode(pre + n + suf, add_special_tokens=True)
        seqs.append(f_ids)
        epos.append(len(p_ids) - 1)
    max_len = max(len(s) for s in seqs)
    ids_t = torch.full((len(seqs), max_len), tok.pad_token_id, dtype=torch.long)
    am_t = torch.zeros((len(seqs), max_len), dtype=torch.long)
    last_t = torch.zeros(len(seqs), dtype=torch.long)
    for i, s in enumerate(seqs):
        ids_t[i, : len(s)] = torch.tensor(s, dtype=torch.long)
        am_t[i, : len(s)] = 1
        last_t[i] = len(s) - 1
    return ids_t.to(dev), am_t.to(dev), last_t.to(dev), torch.tensor(epos, dtype=torch.long, device=dev)


@torch.no_grad()
def extract_wb_features(model, tok, layer: int, texts: list[str], dev: str, bs: int = 16) -> list[dict[int, torch.Tensor]]:
    per_sent: list[dict[int, torch.Tensor]] = []
    for i in range(0, len(texts), bs):
        batch = texts[i : i + bs]
        enc = tok(batch, return_tensors="pt", padding=True, truncation=True, max_length=64, return_offsets_mapping=True)
        h = model.model(
            input_ids=enc["input_ids"].to(dev),
            attention_mask=enc["attention_mask"].to(dev),
            output_hidden_states=True,
            use_cache=False,
        ).hidden_states[layer].float().cpu()
        for bi, s in enumerate(batch):
            offs = enc["offset_mapping"][bi].tolist()
            mp: dict[int, torch.Tensor] = {}
            for ti, (st, end) in enumerate(offs):
                if end > st and (end == len(s) or s[end] == " "):
                    mp[end] = h[bi, ti]
            per_sent.append(mp)
    return per_sent


def match_wb_pairs(f1: list[dict[int, torch.Tensor]], f2: list[dict[int, torch.Tensor]], dev: str) -> tuple[torch.Tensor, torch.Tensor]:
    X_buf, Y_buf = [], []
    for m1, m2 in zip(f1, f2):
        common = sorted(set(m1.keys()) & set(m2.keys()))
        if len(common) > 2:
            common = common[1:]
        for c in common:
            X_buf.append(m1[c])
            Y_buf.append(m2[c])
    return torch.stack(X_buf, 0).to(dev), torch.stack(Y_buf, 0).to(dev)


@torch.no_grad()
def extract_last_h(model, texts: list[str], tok, layer: int, dev: str, bs: int = 32) -> torch.Tensor:
    buf = []
    for i in range(0, len(texts), bs):
        enc = tok(texts[i : i + bs], return_tensors="pt", padding=True, truncation=True, max_length=64).to(dev)
        h = model.model(
            input_ids=enc["input_ids"],
            attention_mask=enc["attention_mask"],
            output_hidden_states=True,
            use_cache=False,
        ).hidden_states[layer].float()
        last_idx = enc["attention_mask"].sum(dim=1) - 1
        buf.append(h[torch.arange(h.shape[0], device=dev), last_idx].cpu())
    return torch.cat(buf, 0)


@torch.no_grad()
def extract_ent_h(model, items: list[tuple[str, int]], tok, layer: int, dev: str, bs: int = 64) -> torch.Tensor:
    ids_all, am_all, _, epos_all = tokenize_prompts(items, tok, dev)
    buf = []
    for i in range(0, ids_all.shape[0], bs):
        ids, am, ep = ids_all[i : i + bs], am_all[i : i + bs], epos_all[i : i + bs]
        h = model.model(input_ids=ids, attention_mask=am, output_hidden_states=True, use_cache=False).hidden_states[layer]
        buf.append(h[torch.arange(ids.shape[0], device=dev), ep].float().cpu())
    return torch.cat(buf, 0)


class BlindDecoupledInjector:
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


def fit_5way_clf(U_tr: torch.Tensor, y_tr: torch.Tensor) -> nn.Linear:
    torch.manual_seed(42)
    clf = nn.Linear(U_tr.shape[1], 5, bias=False, device=U_tr.device)
    opt = torch.optim.AdamW(clf.parameters(), lr=2e-2, weight_decay=5e-2)
    for _ in range(300):
        opt.zero_grad(set_to_none=True)
        F.cross_entropy(clf(U_tr) * 10.0, y_tr).backward()
        opt.step()
    clf.eval()
    return clf


def run_experiment(args: argparse.Namespace) -> dict[str, Any]:
    from datasets import load_dataset
    from transformers import AutoTokenizer

    t_start = time.time()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(args.out_dir, exist_ok=True)

    def log(msg: str) -> None:
        print(f"[{time.time() - t_start:7.1f}s] {msg}", flush=True)

    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    log(f"v17b 7B-8B Cross-Family Neural USB-C Scale-Up | GPU={gpu_name} | smoke={args.smoke}")
    log(f"  Author A = {args.model_a} -> Bus U = {args.bus} -> Target C = {args.model_c}")

    N_VAL, F_Q, N_SLOTS, KV_SCALE = 10, 8, 16, 32.0
    N_WORLDS = 2 if args.smoke else 12          # Full: 12x8 = 96 facts/rel -> 384 same-entity facts!
    N_POOL = 800 if args.smoke else 5_000
    N_WIKI_LEG = 300 if args.smoke else 1_600
    CART_STEPS = 40 if args.smoke else 100

    # Shared single-token candidates across all 3 tokenizers
    toks = {r: AutoTokenizer.from_pretrained(r, use_fast=True) for r in (args.model_a, args.bus, args.model_c)}
    rel_vals: list[list[str]] = []
    answer_strings: set[str] = set()
    for rname, _, _, _, vals in RELATIONS:
        ok = [v for v in vals if all(single_tok_id(toks[r], v) is not None for r in toks)]
        assert len(ok) >= N_VAL, f"Relation {rname} only has {len(ok)} shared single-token values!"
        chosen = ok[:N_VAL]
        rel_vals.append(chosen)
        for v in chosen:
            answer_strings.update([" " + v, v, "▁" + v])
    log(f"Verified 4 relations x {N_VAL} shared single-token answers across Qwen-7B / SmolLM2-1.7B / Llama-3.1-8B.")

    # Disjoint WikiText pools
    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")
    ban_kws = ("lives in the city", "the pet of", "works as a", "favorite food")
    wiki_sents: list[str] = []
    for row in ds:
        txt = row["text"].strip()
        if not txt or txt.startswith("=") or len(txt) < 40:
            continue
        words = txt.split()
        if len(words) >= 10:
            s = " ".join(words[: min(16, len(words))])
            if not any(kw in s.lower() for kw in ban_kws):
                wiki_sents.append(s)
        if len(wiki_sents) >= 2 * N_WIKI_LEG + 350:
            break
    wiki_au = wiki_sents[0:N_WIKI_LEG]
    wiki_uc = wiki_sents[N_WIKI_LEG : 2 * N_WIKI_LEG]
    wiki_desc_off_tr = wiki_sents[2 * N_WIKI_LEG : 2 * N_WIKI_LEG + 60]
    n_off_test = N_WORLDS * F_Q
    wiki_test_off = wiki_sents[2 * N_WIKI_LEG + 60 : 2 * N_WIKI_LEG + 60 + n_off_test]

    rng = random.Random(2026172)
    taken: set[str] = set()
    world_names = [make_names(rng, F_Q, taken) for _ in range(N_WORLDS)]
    desc_tr_names = [make_names(rng, 60, taken) for _ in range(4)]
    pool_au_names = make_names(rng, N_POOL, taken)
    pool_uc_names = make_names(rng, N_POOL, taken)
    world_vals = [[rng.sample(range(N_VAL), F_Q) for _ in range(4)] for _ in range(N_WORLDS)]
    flat_test_names = [n for w in world_names for n in w]

    pool_au_items = [(n, i % 4) for i, n in enumerate(pool_au_names)]
    pool_uc_items = [(n, i % 4) for i, n in enumerate(pool_uc_names)]

    # ---------------- STAGE 1: Bus U (SmolLM2-1.7B, D=2048) ----------------
    log(f"=== STAGE 1: Bus U ({args.bus}) ===")
    tok_u, m_u = load_hf_model(args.bus, dev)
    nL_u = m_u.config.num_hidden_layers
    L_key_u, L_desc_u = 4, nL_u // 2
    map_u = build_canon_tok_map(tok_u, m_u.lm_head.weight.shape[0])
    E_u_cpu = m_u.lm_head.weight.detach().float().cpu()

    wb_u_au = extract_wb_features(m_u, tok_u, L_desc_u, wiki_au, dev)
    wb_u_uc = extract_wb_features(m_u, tok_u, L_desc_u, wiki_uc, dev)
    ent_u_au = extract_ent_h(m_u, pool_au_items, tok_u, L_key_u, dev)
    ent_u_uc = extract_ent_h(m_u, pool_uc_items, tok_u, L_key_u, dev)
    mu_du = torch.stack([v for mp in wb_u_au for v in mp.values()], 0).mean(0).to(dev)
    mu_ku = ent_u_au.mean(0).to(dev)
    log(f"Bus U ready: D={m_u.config.hidden_size}, L_key={L_key_u}, L_desc={L_desc_u}")
    m_u.to("cpu")
    del m_u
    gc.collect()
    torch.cuda.empty_cache()
    log(f"  [VRAM after unloading Bus U] {torch.cuda.memory_allocated()/1e9:.2f} GB")

    # ---------------- STAGE 2: Author A (Qwen2.5-7B, D=3584) ----------------
    log(f"=== STAGE 2: Author A ({args.model_a}) ===")
    tok_a, m_a = load_hf_model(args.model_a, dev)
    D_a, nL_a = m_a.config.hidden_size, m_a.config.num_hidden_layers
    L_key_a, L_desc_a, L_write_a = 4, nL_a // 2, nL_a - 4
    map_a = build_canon_tok_map(tok_a, m_a.lm_head.weight.shape[0])
    E_a_cpu = m_a.lm_head.weight.detach().float().cpu()

    # Pin 1: A -> U (and save ent_a_uc for Direct A -> C upper bound!)
    ent_a_au = extract_ent_h(m_a, pool_au_items, tok_a, L_key_a, dev)
    ent_a_uc = extract_ent_h(m_a, pool_uc_items, tok_a, L_key_a, dev)  # for Direct A->C comparison!
    mu_ka_cpu = ent_a_au.mean(0)
    mu_ka = mu_ka_cpu.to(dev)
    Qa_au, Qu_au = ent_a_au - mu_ka_cpu, ent_u_au - mu_ku.cpu()
    Wk_au = solve_procrustes(Qa_au, Qu_au).to(dev)
    pk_a = torch.randperm(Qu_au.shape[0], generator=torch.Generator().manual_seed(911))
    Wk_au_s = solve_procrustes(Qa_au, Qu_au[pk_a]).to(dev)
    del Qa_au, Qu_au

    # Pin 2: A -> U (WikiText word boundaries ONLY!)
    wb_a_au = extract_wb_features(m_a, tok_a, L_desc_a, wiki_au, dev)
    Xa_wb, Xu_wb = match_wb_pairs(wb_a_au, wb_u_au, "cpu")
    mu_da_cpu = Xa_wb.mean(0)
    mu_da = mu_da_cpu.to(dev)
    Wd_au = solve_procrustes(Xa_wb - mu_da_cpu, Xu_wb - mu_du.cpu()).to(dev)
    pd_a = torch.randperm(Xu_wb.shape[0], generator=torch.Generator().manual_seed(921))
    Wd_au_s = solve_procrustes(Xa_wb - mu_da_cpu, (Xu_wb - mu_du.cpu())[pd_a]).to(dev)
    log(f"  [Author A] Pin 2 aligned on {Xa_wb.shape[0]:,} WikiText word-boundary pairs")
    del wb_a_au, Xa_wb, Xu_wb

    # Pin 3: lm_head A -> U (solved on CPU -> 0 GPU VRAM!)
    shared_au = sorted(s for s in (set(map_a.keys()) & set(map_u.keys())) if s not in answer_strings)
    ia_u = torch.tensor([map_a[s] for s in shared_au], dtype=torch.long)
    iu_a = torch.tensor([map_u[s] for s in shared_au], dtype=torch.long)
    Ea_c = E_a_cpu[ia_u]
    Eu_c = E_u_cpu[iu_a]
    Ea_c, Eu_c = Ea_c - Ea_c.mean(0), Eu_c - Eu_c.mean(0)
    Wv_au = solve_ridge(Ea_c, Eu_c, reg_scale=1e-2).to(dev)
    pv_a = torch.randperm(Eu_c.shape[0], generator=torch.Generator().manual_seed(931))
    Wv_au_s = solve_ridge(Ea_c, Eu_c[pv_a], reg_scale=1e-2).to(dev)
    del Ea_c, Eu_c
    torch.cuda.empty_cache()

    # Fit Descriptors on Author A in Bus U (both Independent 1-vs-Off + Joint 5-Way)
    Xa_off = extract_last_h(m_a, wiki_desc_off_tr, tok_a, L_desc_a, dev).to(dev) - mu_da
    Ua_off = F.normalize(Xa_off @ Wd_au, dim=-1)
    Ua_off_s = F.normalize(Xa_off @ Wd_au_s, dim=-1)

    bin_w, bin_b, bin_w_s, bin_b_s = [], [], [], []
    bin_z_mu, bin_z_sd = [], []
    Ua_pos_list, Ua_pos_s_list = [], []
    for r in range(4):
        pos_texts = [MULTI_TRAIN_TEMPLATES[r][i % 3].format(e=n) for i, n in enumerate(desc_tr_names[r])]
        Xa_pos = extract_last_h(m_a, pos_texts, tok_a, L_desc_a, dev).to(dev) - mu_da
        Ua_pos = F.normalize(Xa_pos @ Wd_au, dim=-1)
        Ua_pos_s = F.normalize(Xa_pos @ Wd_au_s, dim=-1)
        Ua_pos_list.append(Ua_pos)
        Ua_pos_s_list.append(Ua_pos_s)
        wb, bb = fit_binary_descriptor(Ua_pos, Ua_off, seed=100 + r)
        wbs, bbs = fit_binary_descriptor(Ua_pos_s, Ua_off_s, seed=100 + r)
        bin_w.append(wb.cpu())
        bin_b.append(bb.cpu())
        bin_w_s.append(wbs.cpu())
        bin_b_s.append(bbs.cpu())
        off_s = Ua_off @ wb + bb
        bin_z_mu.append(float(off_s.mean().item()))
        bin_z_sd.append(float(off_s.std().clamp_min(1e-4).item()))

    U_j_tr = torch.cat([Ua_off] + Ua_pos_list, dim=0)
    U_j_tr_s = torch.cat([Ua_off_s] + Ua_pos_s_list, dim=0)
    y_j_tr = torch.tensor([c for c in range(5) for _ in range(60)], device=dev)
    clf_joint_w = fit_5way_clf(U_j_tr, y_j_tr).weight.detach().cpu()
    clf_joint_ws = fit_5way_clf(U_j_tr_s, y_j_tr).weight.detach().cpu()

    # Train 4 DirectKVBank Cartridges on Author A (Qwen-7B) in micro-batches so VRAM stays <18 GB!
    inj_a = BlindDecoupledInjector(m_a, L_key_a, L_write_a, mu_ka, kv_scale=KV_SCALE)
    cand_a = torch.tensor([[single_tok_id(tok_a, v) for v in vs] for vs in rel_vals], device=dev)

    def last_logits_a(ids, am, last, epos, K=None, V=None):
        inj_a.last, inj_a.epos, inj_a.K, inj_a.V = last, epos, K, V
        try:
            hs = m_a.model(input_ids=ids, attention_mask=am, use_cache=False).last_hidden_state
            return m_a.lm_head(hs[torch.arange(hs.shape[0], device=dev), last]).float()
        finally:
            inj_a.last = inj_a.epos = inj_a.K = inj_a.V = None

    carts_Ka_raw, carts_Va_raw = [], []
    carts_Ku, carts_Vu, carts_Ku_s, carts_Vu_s = [], [], [], []
    native_accs: dict[str, dict[str, float]] = {}

    for r in range(4):
        rname = RELATIONS[r][0]
        items = [(n, r) for w in range(N_WORLDS) for n in world_names[w]]
        ids, am, last, epos = tokenize_prompts(items, tok_a, dev)
        vpos = torch.tensor([v for w in range(N_WORLDS) for v in world_vals[w][r]], device=dev)
        y = cand_a[r, vpos]
        cand_r = cand_a[r].unsqueeze(0).expand(ids.shape[0], N_VAL)

        gen = torch.Generator(device=dev).manual_seed(300 + r)
        keys = nn.Parameter(torch.randn(N_WORLDS, N_SLOTS, D_a, device=dev, generator=gen) * 0.05)
        vals = nn.Parameter(torch.zeros(N_WORLDS, N_SLOTS, D_a, device=dev))
        opt = torch.optim.AdamW([keys, vals], lr=0.08, weight_decay=2e-2)

        # Micro-batch by world chunks of 2 worlds (16 prompts) to keep 7B activation VRAM tiny!
        chunk_w = 2
        for _ in range(CART_STEPS):
            opt.zero_grad(set_to_none=True)
            for w0 in range(0, N_WORLDS, chunk_w):
                w1 = min(w0 + chunk_w, N_WORLDS)
                i0, i1 = w0 * F_Q, w1 * F_Q
                Ke = keys[w0:w1].unsqueeze(1).expand(w1 - w0, F_Q, N_SLOTS, D_a).reshape((w1 - w0) * F_Q, N_SLOTS, D_a)
                Ve = vals[w0:w1].unsqueeze(1).expand(w1 - w0, F_Q, N_SLOTS, D_a).reshape((w1 - w0) * F_Q, N_SLOTS, D_a)
                logits = last_logits_a(ids[i0:i1], am[i0:i1], last[i0:i1], epos[i0:i1], Ke, Ve)
                qn = F.normalize(inj_a.q, dim=-1).unsqueeze(-1)
                max_cos = torch.bmm(F.normalize(Ke, dim=-1), qn).squeeze(-1).max(-1).values
                loss = (F.cross_entropy(logits, y[i0:i1]) + 0.5 * (1.0 - max_cos).mean()) * ((w1 - w0) / N_WORLDS)
                loss.backward()
            opt.step()

        with torch.no_grad():
            logits_list = []
            for w0 in range(0, N_WORLDS, chunk_w):
                w1 = min(w0 + chunk_w, N_WORLDS)
                i0, i1 = w0 * F_Q, w1 * F_Q
                Ke = keys[w0:w1].unsqueeze(1).expand(w1 - w0, F_Q, N_SLOTS, D_a).reshape((w1 - w0) * F_Q, N_SLOTS, D_a)
                Ve = vals[w0:w1].unsqueeze(1).expand(w1 - w0, F_Q, N_SLOTS, D_a).reshape((w1 - w0) * F_Q, N_SLOTS, D_a)
                logits_list.append(last_logits_a(ids[i0:i1], am[i0:i1], last[i0:i1], epos[i0:i1], Ke, Ve))
            logits = torch.cat(logits_list, 0)
            ra = (torch.gather(logits, 1, cand_r).argmax(-1) == vpos).float().mean().item()
            fa = (logits.argmax(-1) == y).float().mean().item()
        native_accs[rname] = {"restr": round(ra, 4), "full": round(fa, 4)}
        log(f"  [Qwen-7B native Cart_{r} ({rname:4s})] restr={100*ra:5.1f}% full={100*fa:5.1f}%")

        carts_Ka_raw.append(keys.detach().cpu())
        carts_Va_raw.append(vals.detach().cpu())
        carts_Ku.append((keys.detach() @ Wk_au).cpu())
        carts_Vu.append((vals.detach() @ Wv_au).cpu())
        carts_Ku_s.append((keys.detach() @ Wk_au_s).cpu())
        carts_Vu_s.append((vals.detach() @ Wv_au_s).cpu())

    inj_a.remove()
    m_a.to("cpu")
    del m_a, last_logits_a, inj_a, Wk_au, Wk_au_s, Wd_au, Wd_au_s, Wv_au, Wv_au_s, Ua_off, Ua_off_s, Ua_pos_list, Ua_pos_s_list, U_j_tr, U_j_tr_s
    gc.collect()
    torch.cuda.empty_cache()
    log(f"  [VRAM after unloading Author A] {torch.cuda.memory_allocated()/1e9:.2f} GB")

    # ---------------- STAGE 3: Target Host C (Llama-3.1-8B, D=4096, 0 Grad Steps!) ----------------
    log(f"=== STAGE 3: Target Host C ({args.model_c}) — 0 Grad Steps! ===")
    tok_c, m_c = load_hf_model(args.model_c, dev)
    D_c, nL_c = m_c.config.hidden_size, m_c.config.num_hidden_layers
    L_key_c, L_desc_c, L_write_c = 4, nL_c // 2, nL_c - 4

    # Pin 1: Bus U -> Host C AND Direct A -> C upper bound (solved on CPU -> 0 GPU VRAM!)
    ent_c_uc = extract_ent_h(m_c, pool_uc_items, tok_c, L_key_c, dev)
    mu_kc_cpu = ent_c_uc.mean(0)
    mu_kc = mu_kc_cpu.to(dev)
    Qu_uc, Qc_uc = ent_u_uc - mu_ku.cpu(), ent_c_uc - mu_kc_cpu
    Wk_uc = solve_procrustes(Qu_uc, Qc_uc).to(dev)
    pk_c = torch.randperm(Qc_uc.shape[0], generator=torch.Generator().manual_seed(811))
    Wk_uc_s = solve_procrustes(Qu_uc, Qc_uc[pk_c]).to(dev)
    Wk_direct_ac = solve_procrustes(ent_a_uc - mu_ka_cpu, Qc_uc).to(dev)
    del Qu_uc, Qc_uc

    # Pin 2: Host C -> Bus U (WikiText word boundaries ONLY!)
    wb_c_uc = extract_wb_features(m_c, tok_c, L_desc_c, wiki_uc, dev)
    Xc_wb, Xu_wb_c = match_wb_pairs(wb_c_uc, wb_u_uc, "cpu")
    mu_dc_cpu = Xc_wb.mean(0)
    mu_dc = mu_dc_cpu.to(dev)
    Wd_cu = solve_procrustes(Xc_wb - mu_dc_cpu, Xu_wb_c - mu_du.cpu()).to(dev)
    pd_c = torch.randperm(Xu_wb_c.shape[0], generator=torch.Generator().manual_seed(821))
    Wd_cu_s = solve_procrustes(Xc_wb - mu_dc_cpu, (Xu_wb_c - mu_du.cpu())[pd_c]).to(dev)
    log(f"  [Llama-3.1-8B] Pin 2 aligned on {Xc_wb.shape[0]:,} WikiText word-boundary pairs")
    del wb_c_uc, Xc_wb, Xu_wb_c

    # Pin 3: Bus U -> Host C AND Direct A -> C (lm_head shared tokens excluding answer strings, solved on CPU!)
    map_c = build_canon_tok_map(tok_c, m_c.lm_head.weight.shape[0])
    E_c_cpu = m_c.lm_head.weight.detach().float().cpu()

    shared_uc = sorted(s for s in (set(map_u.keys()) & set(map_c.keys())) if s not in answer_strings)
    iu_c = torch.tensor([map_u[s] for s in shared_uc], dtype=torch.long)
    ic_u = torch.tensor([map_c[s] for s in shared_uc], dtype=torch.long)
    Eu2, Ec2 = E_u_cpu[iu_c], E_c_cpu[ic_u]
    Eu2, Ec2 = Eu2 - Eu2.mean(0), Ec2 - Ec2.mean(0)
    Wv_uc = solve_ridge(Eu2, Ec2, reg_scale=1e-2).to(dev)
    pv_c = torch.randperm(Ec2.shape[0], generator=torch.Generator().manual_seed(831))
    Wv_uc_s = solve_ridge(Eu2, Ec2[pv_c], reg_scale=1e-2).to(dev)
    del Eu2, Ec2

    shared_ac = sorted(s for s in (set(map_a.keys()) & set(map_c.keys())) if s not in answer_strings)
    ia_c = torch.tensor([map_a[s] for s in shared_ac], dtype=torch.long)
    ic_a = torch.tensor([map_c[s] for s in shared_ac], dtype=torch.long)
    Ea3, Ec3 = E_a_cpu[ia_c], E_c_cpu[ic_a]
    Wv_direct_ac = solve_ridge(Ea3 - Ea3.mean(0), Ec3 - Ec3.mean(0), reg_scale=1e-2).to(dev)
    del Ea3, Ec3
    torch.cuda.empty_cache()
    log(f"  [Pin 3 lm_head] shared U<->C={len(shared_uc):,} | direct A<->C={len(shared_ac):,}")

    # Evaluate 5-Way Routing on Target Host C (Llama-3.1-8B)
    Uc_off = F.normalize((extract_last_h(m_c, wiki_test_off, tok_c, L_desc_c, dev).to(dev) - mu_dc) @ Wd_cu, dim=-1)
    Uc_off_s = F.normalize((extract_last_h(m_c, wiki_test_off, tok_c, L_desc_c, dev).to(dev) - mu_dc) @ Wd_cu_s, dim=-1)

    Uc_std_list, Uc_std_s_list, Uc_para_list, Uc_para_s_list = [], [], [], []
    data_c = []
    cand_c = torch.tensor([[single_tok_id(tok_c, v) for v in vs] for vs in rel_vals], device=dev)

    for r in range(4):
        items = [(n, r) for w in range(N_WORLDS) for n in world_names[w]]
        std_texts = [prompt_text(n, r) for (n, _) in items]
        para_texts = [UNSEEN_PARAPHRASES[r][i % 2].format(e=n) for i, n in enumerate(flat_test_names)]
        Xs = extract_last_h(m_c, std_texts, tok_c, L_desc_c, dev).to(dev) - mu_dc
        Xp = extract_last_h(m_c, para_texts, tok_c, L_desc_c, dev).to(dev) - mu_dc
        Uc_std_list.append(F.normalize(Xs @ Wd_cu, dim=-1))
        Uc_std_s_list.append(F.normalize(Xs @ Wd_cu_s, dim=-1))
        Uc_para_list.append(F.normalize(Xp @ Wd_cu, dim=-1))
        Uc_para_s_list.append(F.normalize(Xp @ Wd_cu_s, dim=-1))

        ids, am, last, epos = tokenize_prompts(items, tok_c, dev)
        vpos = torch.tensor([v for w in range(N_WORLDS) for v in world_vals[w][r]], device=dev)
        data_c.append({
            "ids": ids, "am": am, "last": last, "epos": epos,
            "y": cand_c[r, vpos],
            "cand": cand_c[r].unsqueeze(0).expand(ids.shape[0], N_VAL),
            "ypos": vpos,
        })

    U_std = torch.cat([Uc_off] + Uc_std_list, dim=0)
    U_std_s = torch.cat([Uc_off_s] + Uc_std_s_list, dim=0)
    U_para = torch.cat([Uc_off] + Uc_para_list, dim=0)
    U_para_s = torch.cat([Uc_off_s] + Uc_para_s_list, dim=0)
    y_5 = torch.tensor([c for c in range(5) for _ in range(N_WORLDS * F_Q)], device=dev)

    W_bin = torch.stack(bin_w, 0).to(dev)
    B_bin = torch.stack(bin_b, 0).to(dev)
    W_bins = torch.stack(bin_w_s, 0).to(dev)
    B_bins = torch.stack(bin_b_s, 0).to(dev)
    Z_mu = torch.tensor(bin_z_mu, device=dev).unsqueeze(0)
    Z_sd = torch.tensor(bin_z_sd, device=dev).unsqueeze(0)
    W_j = clf_joint_w.to(dev)
    W_js = clf_joint_ws.to(dev)

    def pred_1vsoff(U, W, B, znorm=False):
        sc = U @ W.T + B.unsqueeze(0)
        tau = 0.0
        if znorm:
            sc = (sc - Z_mu) / Z_sd
            tau = 2.5
        mx, arg = sc.max(-1)
        return torch.where(mx >= tau, arg + 1, torch.zeros_like(arg))

    def eval_5(pred, true, tag):
        ov = (pred == true).float().mean().item()
        off_a = (pred[true == 0] == 0).float().mean().item()
        fact_a = (pred[true > 0] == true[true > 0]).float().mean().item()
        log(f"==> [7B-8B Routing {tag:24s}] Overall={100*ov:5.1f}% | Off={100*off_a:5.1f}% | Facts={100*fact_a:5.1f}%")
        return {"overall": round(ov, 4), "off_prose": round(off_a, 4), "facts": round(fact_a, 4)}

    p_std_joint = (U_std @ W_j.T).argmax(-1)
    p_std_1vsoff = pred_1vsoff(U_std, W_bin, B_bin, znorm=False)
    p_std_1vsoff_z = pred_1vsoff(U_std, W_bin, B_bin, znorm=True)
    p_std_shuf = (U_std_s @ W_js.T).argmax(-1)

    routing = {
        "std_joint_5way": eval_5(p_std_joint, y_5, "STD Joint-5Way"),
        "std_hotplug_1vsOff": eval_5(p_std_1vsoff, y_5, "STD HotPlug-1vsOff"),
        "std_hotplug_1vsOff_Z": eval_5(p_std_1vsoff_z, y_5, "STD HotPlug-1vsOff-Z"),
        "std_CTRL_shuffled": eval_5(p_std_shuf, y_5, "STD CTRL-Shuffled"),
        "para_joint_5way": eval_5((U_para @ W_j.T).argmax(-1), y_5, "PARA Joint-5Way"),
        "para_hotplug_1vsOff": eval_5(pred_1vsoff(U_para, W_bin, B_bin), y_5, "PARA HotPlug-1vsOff"),
        "para_hotplug_1vsOff_Z": eval_5(pred_1vsoff(U_para, W_bin, B_bin, znorm=True), y_5, "PARA HotPlug-1vsOff-Z"),
        "para_CTRL_shuffled": eval_5((U_para_s @ W_js.T).argmax(-1), y_5, "PARA CTRL-Shuffled"),
    }

    # End-to-End Evaluation on Llama-3.1-8B (128k vocab!)
    inj_c = BlindDecoupledInjector(m_c, L_key_c, L_write_c, mu_kc, kv_scale=KV_SCALE)

    @torch.no_grad()
    def eval_e2e(tag: str, K_list, V_list, mode: str, route_preds=None) -> dict[str, Any]:
        def exp(K):
            G, S, D = K.shape
            return K.unsqueeze(1).expand(G, F_Q, S, D).reshape(G * F_Q, S, D)

        Kb = [exp(K) for K in K_list]
        Vb = [exp(V) for V in V_list]
        K_cat = torch.cat(Kb, dim=1)
        V_cat = torch.cat(Vb, dim=1)
        rs, fs = [], []
        q_per = N_WORLDS * F_Q
        bs = 32
        for r in range(4):
            d = data_c[r]
            ids, am, last, epos = d["ids"], d["am"], d["last"], d["epos"]
            if mode == "base":
                Kr, Vr = None, None
            elif mode == "sum_all":
                Kr, Vr = K_cat, V_cat
            elif mode == "oracle":
                Kr, Vr = Kb[r], Vb[r]
            else:
                pr = route_preds[q_per + r * q_per : q_per + (r + 1) * q_per]
                Kr = torch.zeros_like(Kb[0])
                Vr = torch.zeros_like(Vb[0])
                for c in range(1, 5):
                    m = (pr == c).view(-1, 1, 1)
                    Kr = torch.where(m, Kb[c - 1], Kr)
                    Vr = torch.where(m, Vb[c - 1], Vr)

            logits_buf = []
            for i in range(0, ids.shape[0], bs):
                inj_c.last, inj_c.epos = last[i : i + bs], epos[i : i + bs]
                inj_c.K = None if Kr is None else Kr[i : i + bs]
                inj_c.V = None if Vr is None else Vr[i : i + bs]
                try:
                    hs = m_c.model(input_ids=ids[i : i + bs], attention_mask=am[i : i + bs], use_cache=False).last_hidden_state
                    logits_buf.append(m_c.lm_head(hs[torch.arange(hs.shape[0], device=dev), inj_c.last]).float())
                finally:
                    inj_c.last = inj_c.epos = inj_c.K = inj_c.V = None
            logits = torch.cat(logits_buf, 0)
            rs.append((torch.gather(logits, 1, d["cand"]).argmax(-1) == d["ypos"]).float().mean().item())
            fs.append((logits.argmax(-1) == d["y"]).float().mean().item())

        n_q = 4 * q_per
        r_m, f_m = sum(rs) / 4.0, sum(fs) / 4.0
        ci = 1.96 * math.sqrt(max(r_m * (1.0 - r_m), 1e-9) / n_q)
        log(f"==> [7B->8B E2E {tag:30s}] restr={100*r_m:5.1f}% +- {100*ci:.1f} | FULL-128K={100*f_m:5.1f}%")
        return {"restricted": round(r_m, 4), "full_vocab": round(f_m, 4), "ci95": round(ci, 4), "n_queries": n_q}

    K_trans = [(carts_Ku[r].to(dev) @ Wk_uc) for r in range(4)]
    V_trans = [(carts_Vu[r].to(dev) @ Wv_uc) for r in range(4)]
    K_trans_s = [(carts_Ku_s[r].to(dev) @ Wk_uc_s) for r in range(4)]
    V_trans_s = [(carts_Vu_s[r].to(dev) @ Wv_uc_s) for r in range(4)]
    K_direct = [(carts_Ka_raw[r].to(dev) @ Wk_direct_ac) for r in range(4)]
    V_direct = [(carts_Va_raw[r].to(dev) @ Wv_direct_ac) for r in range(4)]

    arms = {
        "Llama31_8B_Base": eval_e2e("Llama-3.1-8B Base", K_trans, V_trans, "base"),
        "NoDescriptor_SumAll4_Collision": eval_e2e("No-Descriptor SumAll4 Coll", K_trans, V_trans, "sum_all"),
        "USBC_Transitive_1.7B_Bus_Joint5": eval_e2e("USB-C 1.7B-Bus Joint-5Way", K_trans, V_trans, "routed", p_std_joint),
        "USBC_Transitive_1.7B_Bus_1vsOff": eval_e2e("USB-C 1.7B-Bus HotPlug-1vsOff", K_trans, V_trans, "routed", p_std_1vsoff),
        "USBC_Transitive_1.7B_Bus_Oracle": eval_e2e("USB-C 1.7B-Bus Oracle", K_trans, V_trans, "oracle"),
        "Direct_7B_to_8B_Oracle": eval_e2e("Direct Qwen7B->Llama8B Oracle", K_direct, V_direct, "oracle"),
        "CTRL_Shuffled_1.7B_Bus": eval_e2e("CTRL Shuffled 1.7B-Bus", K_trans_s, V_trans_s, "routed", p_std_shuf),
    }

    summary = {
        "run": "w2w_usbc_7b_scaleup_v17b",
        "gpu": gpu_name,
        "smoke": args.smoke,
        "models": {"author_A": args.model_a, "bus_U": args.bus, "target_C": args.model_c},
        "native_qwen7b_accs": native_accs,
        "routing_5way": routing,
        "arms_e2e_128k_vocab": arms,
        "wall_s": round(time.time() - t_start, 1),
    }
    save_json(f"{args.out_dir}/summary.json", summary)
    inj_c.remove()
    unload_model(m_c)
    log(f"DONE v17b 7B-8B Cross-Family Neural USB-C in {summary['wall_s']}s!")
    return summary


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="v17b 7B-8B Cross-Family Neural USB-C Scale-Up")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--out-dir", type=str, default="runs/w2w_usbc_7b_scaleup_v17b")
    p.add_argument("--model-a", type=str, default="Qwen/Qwen2.5-7B")
    p.add_argument("--bus", type=str, default="HuggingFaceTB/SmolLM2-1.7B")
    p.add_argument("--model-c", type=str, default="unsloth/Meta-Llama-3.1-8B")
    return p.parse_args()


if __name__ == "__main__":
    run_experiment(parse_args())
