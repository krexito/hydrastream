"""Colab GPU v19: Cross-Vendor 2-Hop Compositional Reasoning via Dynamic Neural USB-C Routing.

Proves that a target LLM (`TinyLlama-1.1B [32k]`, **0 gradient steps**) can dynamically chain TWO
independent peripherals authored by **TWO DIFFERENT LLM FAMILIES** in autoregressive 2-hop reasoning:

  - Vendor 1: `Qwen/Qwen2.5-1.5B`    (151k BPE) -> compiles `Cart_City` (`Person X -> City`)
  - Vendor 2: `unsloth/Llama-3.2-1B` (128k BPE) -> compiles `Cart_Code` (`City -> Secret Color`)
  - Bus U:    `HuggingFaceTB/SmolLM2-1.7B` (49k BPE)
  - Target C: `TinyLlama/TinyLlama_v1.1`   (32k SentencePiece) — NEVER meets Vendor 1 or Vendor 2!

2-Hop Chained Execution on Target Host C:
  - Hop 1: `"{Person} lives in the city of"` -> USB-C routes to `Cart_City` (Qwen) -> emits `pred_city`!
  - Hop 2: `"{Person} lives in the city of {pred_city}. The secret code of {pred_city} is"`
           -> USB-C dynamically switches to `Cart_Code` (Llama-3.2), reads `pred_city` at `epos` -> emits `pred_color`!
  - End-to-End 2-Hop Exact Match requires BOTH Hop 1 and Hop 2 correct (tested in both restricted & 32k FULL-VOCAB)!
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

CITIES_POOL = [
    "Paris", "London", "Tokyo", "Berlin", "Madrid", "Rome", "Moscow", "Vienna", "Boston", "Chicago",
    "Sydney", "Toronto", "Athens", "Dublin", "Delhi", "Beijing",
]
COLORS_POOL = [
    "red", "blue", "green", "yellow", "black", "white", "purple", "orange", "pink", "brown", "gray", "gold", "silver",
]

HOP1_TRAIN_TMPL = ["{e} lives in the city of", "{e} resides in the town of", "The hometown of {e} is"]
HOP2_TRAIN_TMPL = ["The secret code of {c} is", "The color code for {c} is", "The cipher color of {c} is"]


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


def tokenize_with_epos(pairs: list[tuple[str, str]], tok, dev: str):
    """pairs = [(prefix_ending_at_entity, full_prompt_str), ...]"""
    seqs, epos = [], []
    for pre, full in pairs:
        p_ids = tok.encode(pre, add_special_tokens=True)
        f_ids = tok.encode(full, add_special_tokens=True)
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
def extract_wb_features(model, tok, layer: int, texts: list[str], dev: str, bs: int = 32) -> list[dict[int, torch.Tensor]]:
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


def match_wb_pairs(f1, f2) -> tuple[torch.Tensor, torch.Tensor]:
    X_buf, Y_buf = [], []
    for m1, m2 in zip(f1, f2):
        common = sorted(set(m1.keys()) & set(m2.keys()))
        if len(common) > 2:
            common = common[1:]
        for c in common:
            X_buf.append(m1[c])
            Y_buf.append(m2[c])
    return torch.stack(X_buf, 0), torch.stack(Y_buf, 0)


@torch.no_grad()
def extract_last_h(model, texts: list[str], tok, layer: int, dev: str, bs: int = 64) -> torch.Tensor:
    buf = []
    for i in range(0, len(texts), bs):
        enc = tok(texts[i : i + bs], return_tensors="pt", padding=True, truncation=True, max_length=96).to(dev)
        h = model.model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"], output_hidden_states=True, use_cache=False).hidden_states[layer].float()
        last = enc["attention_mask"].sum(dim=1) - 1
        buf.append(h[torch.arange(h.shape[0], device=dev), last].cpu())
    return torch.cat(buf, 0)


@torch.no_grad()
def extract_ent_h(model, pairs: list[tuple[str, str]], tok, layer: int, dev: str, bs: int = 256) -> torch.Tensor:
    ids, am, _, ep = tokenize_with_epos(pairs, tok, dev)
    buf = []
    for i in range(0, ids.shape[0], bs):
        h = model.model(input_ids=ids[i : i + bs], attention_mask=am[i : i + bs], output_hidden_states=True, use_cache=False).hidden_states[layer]
        buf.append(h[torch.arange(h.shape[0], device=dev), ep[i : i + bs]].float().cpu())
    return torch.cat(buf, 0)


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


def run_experiment(args: argparse.Namespace) -> dict[str, Any]:
    from datasets import load_dataset
    from transformers import AutoTokenizer

    t_start = time.time()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(args.out_dir, exist_ok=True)

    def log(msg: str) -> None:
        print(f"[{time.time() - t_start:7.1f}s] {msg}", flush=True)

    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    log(f"v19 Cross-Vendor 2-Hop Composition via Dynamic USB-C | GPU={gpu_name}")
    log(f"  Hop 1 Vendor={args.vendor1} (Cart_City) + Hop 2 Vendor={args.vendor2} (Cart_Code) -> Bus U={args.bus} -> Target C={args.target}")

    N_WORLDS, F_Q, N_SLOTS, KV_SCALE = 16, 8, 16, 32.0  # 16 worlds x 8 chains = 128 2-hop chains!
    N_WIKI_LEG = 1200
    toks_chk = [AutoTokenizer.from_pretrained(r, use_fast=True) for r in (args.vendor1, args.vendor2, args.bus, args.target)]
    CITIES = [w for w in CITIES_POOL if all(single_tok_id(t, w) is not None for t in toks_chk)][:8]
    COLORS = [w for w in COLORS_POOL if all(single_tok_id(t, w) is not None for t in toks_chk)][:8]
    assert len(CITIES) == 8 and len(COLORS) == 8, f"Found {len(CITIES)} cities, {len(COLORS)} colors"
    log(f"  Verified 8 cities={CITIES} | 8 colors={COLORS}")
    answer_strings = set()
    for w in CITIES + COLORS:
        answer_strings.update([" " + w, w, "▁" + w])

    # Load disjoint WikiText pools
    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")
    wiki_sents: list[str] = []
    for row in ds:
        txt = row["text"].strip()
        if not txt or txt.startswith("=") or len(txt) < 40:
            continue
        words = txt.split()
        if len(words) >= 10:
            wiki_sents.append(" ".join(words[: min(16, len(words))]))
        if len(wiki_sents) >= 3 * N_WIKI_LEG + 300:
            break
    wiki_v1 = wiki_sents[0:N_WIKI_LEG]
    wiki_v2 = wiki_sents[N_WIKI_LEG : 2 * N_WIKI_LEG]
    wiki_c = wiki_sents[2 * N_WIKI_LEG : 3 * N_WIKI_LEG]
    wiki_off_tr = wiki_sents[3 * N_WIKI_LEG : 3 * N_WIKI_LEG + 60]
    wiki_off_te = wiki_sents[3 * N_WIKI_LEG + 60 : 3 * N_WIKI_LEG + 188]  # 128 Off queries

    rng = random.Random(202619)
    taken: set[str] = set()
    world_names = [make_names(rng, F_Q, taken) for _ in range(N_WORLDS)]
    desc_names = make_names(rng, 60, taken)
    # Per-world random bijections: Person -> City (Hop 1) AND City -> Color (Hop 2)!
    world_city_idx = [rng.sample(range(8), 8) for _ in range(N_WORLDS)]
    world_color_idx = [rng.sample(range(8), 8) for _ in range(N_WORLDS)]  # indexed by city_idx!

    # Entity alignment pools (mix of fictional names AND real city/place words for Pin 1!)
    pool_v1_names = make_names(rng, 3000, taken)
    pool_v2_names = make_names(rng, 3000, taken)
    pool_c_names = make_names(rng, 3000, taken)
    extra_places = [
        "Vienna", "Prague", "Athens", "Dublin", "Oslo", "Delhi", "Bangkok", "Beijing", "Shanghai", "Seoul",
        "Lima", "Dubai", "Sydney", "Toronto", "Chicago", "Boston", "Miami", "Dallas", "Denver", "Austin",
        "Lisbon", "Zurich", "Milan", "Munich", "Warsaw", "Helsinki", "Brussels", "Geneva", "Lyon", "Porto",
    ]

    def make_ent_pool(names_list: list[str]) -> list[tuple[str, str]]:
        out = [(n, f"{n} lives in the city of") for n in names_list]
        for pl in extra_places:
            for k in range(20):
                out.append((f"The secret code of {pl}", f"The secret code of {pl} is"))
        return out

    pool_v1 = make_ent_pool(pool_v1_names)
    pool_v2 = make_ent_pool(pool_v2_names)
    pool_c = make_ent_pool(pool_c_names)

    # ---------------- STAGE 1: Bus U (SmolLM2-1.7B) ----------------
    log(f"=== STAGE 1: Bus U ({args.bus}) ===")
    tok_u, m_u = load_hf_model(args.bus, dev)
    nL_u = m_u.config.num_hidden_layers
    L_key_u, L_desc_u = 4, nL_u // 2
    map_u = build_canon_tok_map(tok_u, m_u.lm_head.weight.shape[0])
    E_u_cpu = m_u.lm_head.weight.detach().float().cpu()

    wb_u_v1 = extract_wb_features(m_u, tok_u, L_desc_u, wiki_v1, dev)
    wb_u_v2 = extract_wb_features(m_u, tok_u, L_desc_u, wiki_v2, dev)
    wb_u_c = extract_wb_features(m_u, tok_u, L_desc_u, wiki_c, dev)
    ent_u_v1 = extract_ent_h(m_u, pool_v1, tok_u, L_key_u, dev)
    ent_u_v2 = extract_ent_h(m_u, pool_v2, tok_u, L_key_u, dev)
    ent_u_c = extract_ent_h(m_u, pool_c, tok_u, L_key_u, dev)
    mu_du = torch.stack([v for mp in wb_u_c for v in mp.values()], 0).mean(0)
    mu_ku = ent_u_c.mean(0)
    m_u.to("cpu")
    del m_u
    gc.collect()
    torch.cuda.empty_cache()

    # ---------------- STAGE 2.1: Vendor 1 (Qwen2.5-1.5B) compiles Cart_City (Hop 1) ----------------
    log(f"=== STAGE 2.1: Vendor 1 ({args.vendor1}) -> Cart_City (Hop 1) ===")
    tok_v1, m_v1 = load_hf_model(args.vendor1, dev)
    D_v1, nL_v1 = m_v1.config.hidden_size, m_v1.config.num_hidden_layers
    L_key_1, L_desc_1, L_w_1 = 4, nL_v1 // 2, nL_v1 - 4

    ent_1 = extract_ent_h(m_v1, pool_v1, tok_v1, L_key_1, dev)
    mu_k1 = ent_1.mean(0)
    Wk_1u = solve_procrustes(ent_1 - mu_k1, ent_u_v1 - mu_ku).to(dev)
    p1k = torch.randperm(ent_u_v1.shape[0], generator=torch.Generator().manual_seed(711))
    Wk_1u_s = solve_procrustes(ent_1 - mu_k1, (ent_u_v1 - mu_ku)[p1k]).to(dev)

    wb_1 = extract_wb_features(m_v1, tok_v1, L_desc_1, wiki_v1, dev)
    X1_wb, Xu_wb1 = match_wb_pairs(wb_1, wb_u_v1)
    mu_d1 = X1_wb.mean(0)
    Wd_1u = solve_procrustes(X1_wb - mu_d1, Xu_wb1 - mu_du).to(dev)
    p1d = torch.randperm(Xu_wb1.shape[0], generator=torch.Generator().manual_seed(721))
    Wd_1u_s = solve_procrustes(X1_wb - mu_d1, (Xu_wb1 - mu_du)[p1d]).to(dev)

    map_1 = build_canon_tok_map(tok_v1, m_v1.lm_head.weight.shape[0])
    sh1 = sorted(s for s in (set(map_1.keys()) & set(map_u.keys())) if s not in answer_strings)
    E1 = m_v1.lm_head.weight[torch.tensor([map_1[s] for s in sh1], device=dev)].detach().float().cpu()
    Eu1 = E_u_cpu[torch.tensor([map_u[s] for s in sh1], dtype=torch.long)]
    Wv_1u = solve_ridge(E1 - E1.mean(0), Eu1 - Eu1.mean(0), 1e-2).to(dev)
    p1v = torch.randperm(Eu1.shape[0], generator=torch.Generator().manual_seed(731))
    Wv_1u_s = solve_ridge(E1 - E1.mean(0), (Eu1 - Eu1.mean(0))[p1v], 1e-2).to(dev)

    # Descriptor 1 (Cart_City 1-vs-Off on Vendor 1)
    U1_off = F.normalize((extract_last_h(m_v1, wiki_off_tr, tok_v1, L_desc_1, dev).to(dev) - mu_d1.to(dev)) @ Wd_1u, dim=-1)
    U1_off_s = F.normalize((extract_last_h(m_v1, wiki_off_tr, tok_v1, L_desc_1, dev).to(dev) - mu_d1.to(dev)) @ Wd_1u_s, dim=-1)
    pos1_txt = [HOP1_TRAIN_TMPL[i % 3].format(e=n) for i, n in enumerate(desc_names)]
    U1_pos = F.normalize((extract_last_h(m_v1, pos1_txt, tok_v1, L_desc_1, dev).to(dev) - mu_d1.to(dev)) @ Wd_1u, dim=-1)
    U1_pos_s = F.normalize((extract_last_h(m_v1, pos1_txt, tok_v1, L_desc_1, dev).to(dev) - mu_d1.to(dev)) @ Wd_1u_s, dim=-1)
    w_d1, b_d1 = fit_binary_descriptor(U1_pos, U1_off, seed=101)
    w_d1s, b_d1s = fit_binary_descriptor(U1_pos_s, U1_off_s, seed=101)

    # Train Cart_City on Vendor 1 (16 worlds x 8 people -> 8 cities)
    inj_1 = BlindKVInjector(m_v1, L_key_1, L_w_1, mu_k1.to(dev), kv_scale=KV_SCALE)
    pairs_1 = [(n, f"{n} lives in the city of") for w in range(N_WORLDS) for n in world_names[w]]
    ids1, am1, last1, ep1 = tokenize_with_epos(pairs_1, tok_v1, dev)
    c_ids_1 = torch.tensor([single_tok_id(tok_v1, c) for c in CITIES], device=dev)
    y1 = c_ids_1[torch.tensor([ci for w in range(N_WORLDS) for ci in world_city_idx[w]], device=dev)]

    gen = torch.Generator(device=dev).manual_seed(301)
    K1 = nn.Parameter(torch.randn(N_WORLDS, N_SLOTS, D_v1, device=dev, generator=gen) * 0.05)
    V1 = nn.Parameter(torch.zeros(N_WORLDS, N_SLOTS, D_v1, device=dev))
    opt1 = torch.optim.AdamW([K1, V1], lr=0.08, weight_decay=2e-2)
    for _ in range(100):
        opt1.zero_grad(set_to_none=True)
        Ke = K1.unsqueeze(1).expand(N_WORLDS, F_Q, N_SLOTS, D_v1).reshape(N_WORLDS * F_Q, N_SLOTS, D_v1)
        Ve = V1.unsqueeze(1).expand(N_WORLDS, F_Q, N_SLOTS, D_v1).reshape(N_WORLDS * F_Q, N_SLOTS, D_v1)
        inj_1.last, inj_1.epos, inj_1.K, inj_1.V = last1, ep1, Ke, Ve
        hs = m_v1.model(input_ids=ids1, attention_mask=am1, use_cache=False).last_hidden_state
        logits = m_v1.lm_head(hs[torch.arange(hs.shape[0], device=dev), last1]).float()
        qn = F.normalize(inj_1.q, dim=-1).unsqueeze(-1)
        max_cos = torch.bmm(F.normalize(Ke, dim=-1), qn).squeeze(-1).max(-1).values
        (F.cross_entropy(logits, y1) + 0.5 * (1.0 - max_cos).mean()).backward()
        opt1.step()
    with torch.no_grad():
        Ke = K1.unsqueeze(1).expand(N_WORLDS, F_Q, N_SLOTS, D_v1).reshape(N_WORLDS * F_Q, N_SLOTS, D_v1)
        Ve = V1.unsqueeze(1).expand(N_WORLDS, F_Q, N_SLOTS, D_v1).reshape(N_WORLDS * F_Q, N_SLOTS, D_v1)
        inj_1.last, inj_1.epos, inj_1.K, inj_1.V = last1, ep1, Ke, Ve
        hs = m_v1.model(input_ids=ids1, attention_mask=am1, use_cache=False).last_hidden_state
        acc1_native = (m_v1.lm_head(hs[torch.arange(hs.shape[0], device=dev), last1]).float().argmax(-1) == y1).float().mean().item()
    log(f"  [Vendor 1 Qwen native Cart_City] full-vocab={100*acc1_native:.1f}%")
    K1_u, V1_u = (K1.detach() @ Wk_1u).cpu(), (V1.detach() @ Wv_1u).cpu()
    K1_us, V1_us = (K1.detach() @ Wk_1u_s).cpu(), (V1.detach() @ Wv_1u_s).cpu()
    inj_1.remove()
    m_v1.to("cpu")
    del m_v1
    gc.collect()
    torch.cuda.empty_cache()

    # ---------------- STAGE 2.2: Vendor 2 (Llama-3.2-1B) compiles Cart_Code (Hop 2) ----------------
    log(f"=== STAGE 2.2: Vendor 2 ({args.vendor2}) -> Cart_Code (Hop 2) ===")
    tok_v2, m_v2 = load_hf_model(args.vendor2, dev)
    D_v2, nL_v2 = m_v2.config.hidden_size, m_v2.config.num_hidden_layers
    L_key_2, L_desc_2, L_w_2 = 4, nL_v2 // 2, nL_v2 - 4

    ent_2 = extract_ent_h(m_v2, pool_v2, tok_v2, L_key_2, dev)
    mu_k2 = ent_2.mean(0)
    Wk_2u = solve_procrustes(ent_2 - mu_k2, ent_u_v2 - mu_ku).to(dev)
    p2k = torch.randperm(ent_u_v2.shape[0], generator=torch.Generator().manual_seed(712))
    Wk_2u_s = solve_procrustes(ent_2 - mu_k2, (ent_u_v2 - mu_ku)[p2k]).to(dev)

    wb_2 = extract_wb_features(m_v2, tok_v2, L_desc_2, wiki_v2, dev)
    X2_wb, Xu_wb2 = match_wb_pairs(wb_2, wb_u_v2)
    mu_d2 = X2_wb.mean(0)
    Wd_2u = solve_procrustes(X2_wb - mu_d2, Xu_wb2 - mu_du).to(dev)
    p2d = torch.randperm(Xu_wb2.shape[0], generator=torch.Generator().manual_seed(722))
    Wd_2u_s = solve_procrustes(X2_wb - mu_d2, (Xu_wb2 - mu_du)[p2d]).to(dev)

    map_2 = build_canon_tok_map(tok_v2, m_v2.lm_head.weight.shape[0])
    sh2 = sorted(s for s in (set(map_2.keys()) & set(map_u.keys())) if s not in answer_strings)
    E2 = m_v2.lm_head.weight[torch.tensor([map_2[s] for s in sh2], device=dev)].detach().float().cpu()
    Eu2 = E_u_cpu[torch.tensor([map_u[s] for s in sh2], dtype=torch.long)]
    Wv_2u = solve_ridge(E2 - E2.mean(0), Eu2 - Eu2.mean(0), 1e-2).to(dev)
    p2v = torch.randperm(Eu2.shape[0], generator=torch.Generator().manual_seed(732))
    Wv_2u_s = solve_ridge(E2 - E2.mean(0), (Eu2 - Eu2.mean(0))[p2v], 1e-2).to(dev)

    # Descriptor 2 (Cart_Code 1-vs-Off on Vendor 2)
    U2_off = F.normalize((extract_last_h(m_v2, wiki_off_tr, tok_v2, L_desc_2, dev).to(dev) - mu_d2.to(dev)) @ Wd_2u, dim=-1)
    U2_off_s = F.normalize((extract_last_h(m_v2, wiki_off_tr, tok_v2, L_desc_2, dev).to(dev) - mu_d2.to(dev)) @ Wd_2u_s, dim=-1)
    pos2_txt = [HOP2_TRAIN_TMPL[i % 3].format(c=extra_places[i % len(extra_places)]) for i in range(60)]
    U2_pos = F.normalize((extract_last_h(m_v2, pos2_txt, tok_v2, L_desc_2, dev).to(dev) - mu_d2.to(dev)) @ Wd_2u, dim=-1)
    U2_pos_s = F.normalize((extract_last_h(m_v2, pos2_txt, tok_v2, L_desc_2, dev).to(dev) - mu_d2.to(dev)) @ Wd_2u_s, dim=-1)
    w_d2, b_d2 = fit_binary_descriptor(U2_pos, U2_off, seed=102)
    w_d2s, b_d2s = fit_binary_descriptor(U2_pos_s, U2_off_s, seed=102)

    # Train Cart_Code on Vendor 2 (16 worlds x 8 cities -> 8 colors)
    inj_2 = BlindKVInjector(m_v2, L_key_2, L_w_2, mu_k2.to(dev), kv_scale=KV_SCALE)
    pairs_2 = [(f"The secret code of {c}", f"The secret code of {c} is") for w in range(N_WORLDS) for c in CITIES]
    ids2, am2, last2, ep2 = tokenize_with_epos(pairs_2, tok_v2, dev)
    col_ids_2 = torch.tensor([single_tok_id(tok_v2, col) for col in COLORS], device=dev)
    y2 = col_ids_2[torch.tensor([ci for w in range(N_WORLDS) for ci in world_color_idx[w]], device=dev)]

    gen2 = torch.Generator(device=dev).manual_seed(302)
    K2 = nn.Parameter(torch.randn(N_WORLDS, N_SLOTS, D_v2, device=dev, generator=gen2) * 0.05)
    V2 = nn.Parameter(torch.zeros(N_WORLDS, N_SLOTS, D_v2, device=dev))
    opt2 = torch.optim.AdamW([K2, V2], lr=0.08, weight_decay=2e-2)
    for _ in range(100):
        opt2.zero_grad(set_to_none=True)
        Ke = K2.unsqueeze(1).expand(N_WORLDS, F_Q, N_SLOTS, D_v2).reshape(N_WORLDS * F_Q, N_SLOTS, D_v2)
        Ve = V2.unsqueeze(1).expand(N_WORLDS, F_Q, N_SLOTS, D_v2).reshape(N_WORLDS * F_Q, N_SLOTS, D_v2)
        inj_2.last, inj_2.epos, inj_2.K, inj_2.V = last2, ep2, Ke, Ve
        hs = m_v2.model(input_ids=ids2, attention_mask=am2, use_cache=False).last_hidden_state
        logits = m_v2.lm_head(hs[torch.arange(hs.shape[0], device=dev), last2]).float()
        qn = F.normalize(inj_2.q, dim=-1).unsqueeze(-1)
        max_cos = torch.bmm(F.normalize(Ke, dim=-1), qn).squeeze(-1).max(-1).values
        (F.cross_entropy(logits, y2) + 0.5 * (1.0 - max_cos).mean()).backward()
        opt2.step()
    with torch.no_grad():
        Ke = K2.unsqueeze(1).expand(N_WORLDS, F_Q, N_SLOTS, D_v2).reshape(N_WORLDS * F_Q, N_SLOTS, D_v2)
        Ve = V2.unsqueeze(1).expand(N_WORLDS, F_Q, N_SLOTS, D_v2).reshape(N_WORLDS * F_Q, N_SLOTS, D_v2)
        inj_2.last, inj_2.epos, inj_2.K, inj_2.V = last2, ep2, Ke, Ve
        hs = m_v2.model(input_ids=ids2, attention_mask=am2, use_cache=False).last_hidden_state
        acc2_native = (m_v2.lm_head(hs[torch.arange(hs.shape[0], device=dev), last2]).float().argmax(-1) == y2).float().mean().item()
    log(f"  [Vendor 2 Llama-3.2 native Cart_Code] full-vocab={100*acc2_native:.1f}%")
    K2_u, V2_u = (K2.detach() @ Wk_2u).cpu(), (V2.detach() @ Wv_2u).cpu()
    K2_us, V2_us = (K2.detach() @ Wk_2u_s).cpu(), (V2.detach() @ Wv_2u_s).cpu()
    inj_2.remove()
    m_v2.to("cpu")
    del m_v2
    gc.collect()
    torch.cuda.empty_cache()

    # ---------------- STAGE 3: Target Host C (TinyLlama-1.1B, 0 Grad Steps!) ----------------
    log(f"=== STAGE 3: Target Host C ({args.target}) — Autoregressive 2-Hop Multi-Vendor Chaining! ===")
    tok_c, m_c = load_hf_model(args.target, dev)
    D_c, nL_c = m_c.config.hidden_size, m_c.config.num_hidden_layers
    L_key_c, L_desc_c, L_w_c = 4, nL_c // 2, nL_c - 4

    ent_c = extract_ent_h(m_c, pool_c, tok_c, L_key_c, dev)
    mu_kc = ent_c.mean(0)
    Wk_uc = solve_procrustes(ent_u_c - mu_ku, ent_c - mu_kc).to(dev)
    pck = torch.randperm(ent_c.shape[0], generator=torch.Generator().manual_seed(811))
    Wk_uc_s = solve_procrustes(ent_u_c - mu_ku, (ent_c - mu_kc)[pck]).to(dev)

    wb_c = extract_wb_features(m_c, tok_c, L_desc_c, wiki_c, dev)
    Xc_wb, Xu_wbc = match_wb_pairs(wb_c, wb_u_c)
    mu_dc = Xc_wb.mean(0)
    Wd_cu = solve_procrustes(Xc_wb - mu_dc, Xu_wbc - mu_du).to(dev)
    pcd = torch.randperm(Xu_wbc.shape[0], generator=torch.Generator().manual_seed(821))
    Wd_cu_s = solve_procrustes(Xc_wb - mu_dc, (Xu_wbc - mu_du)[pcd]).to(dev)

    map_c = build_canon_tok_map(tok_c, m_c.lm_head.weight.shape[0])
    shc = sorted(s for s in (set(map_u.keys()) & set(map_c.keys())) if s not in answer_strings)
    Euc = E_u_cpu[torch.tensor([map_u[s] for s in shc], dtype=torch.long)]
    Ec = m_c.lm_head.weight[torch.tensor([map_c[s] for s in shc], device=dev)].detach().float().cpu()
    Wv_uc = solve_ridge(Euc - Euc.mean(0), Ec - Ec.mean(0), 1e-2).to(dev)
    pcv = torch.randperm(Ec.shape[0], generator=torch.Generator().manual_seed(831))
    Wv_uc_s = solve_ridge(Euc - Euc.mean(0), (Ec - Ec.mean(0))[pcv], 1e-2).to(dev)

    K1_c = (K1_u.to(dev) @ Wk_uc).unsqueeze(1).expand(N_WORLDS, F_Q, N_SLOTS, D_c).reshape(N_WORLDS * F_Q, N_SLOTS, D_c)
    V1_c = (V1_u.to(dev) @ Wv_uc).unsqueeze(1).expand(N_WORLDS, F_Q, N_SLOTS, D_c).reshape(N_WORLDS * F_Q, N_SLOTS, D_c)
    K2_c = (K2_u.to(dev) @ Wk_uc).unsqueeze(1).expand(N_WORLDS, F_Q, N_SLOTS, D_c).reshape(N_WORLDS * F_Q, N_SLOTS, D_c)
    V2_c = (V2_u.to(dev) @ Wv_uc).unsqueeze(1).expand(N_WORLDS, F_Q, N_SLOTS, D_c).reshape(N_WORLDS * F_Q, N_SLOTS, D_c)

    K1_cs = (K1_us.to(dev) @ Wk_uc_s).unsqueeze(1).expand(N_WORLDS, F_Q, N_SLOTS, D_c).reshape(N_WORLDS * F_Q, N_SLOTS, D_c)
    V1_cs = (V1_us.to(dev) @ Wv_uc_s).unsqueeze(1).expand(N_WORLDS, F_Q, N_SLOTS, D_c).reshape(N_WORLDS * F_Q, N_SLOTS, D_c)
    K2_cs = (K2_us.to(dev) @ Wk_uc_s).unsqueeze(1).expand(N_WORLDS, F_Q, N_SLOTS, D_c).reshape(N_WORLDS * F_Q, N_SLOTS, D_c)
    V2_cs = (V2_us.to(dev) @ Wv_uc_s).unsqueeze(1).expand(N_WORLDS, F_Q, N_SLOTS, D_c).reshape(N_WORLDS * F_Q, N_SLOTS, D_c)

    W_bin = torch.stack([w_d1, w_d2], 0).to(dev)
    B_bin = torch.stack([b_d1, b_d2], 0).to(dev)
    W_bins = torch.stack([w_d1s, w_d2s], 0).to(dev)
    B_bins = torch.stack([b_d2s, b_d2s], 0).to(dev)  # wait: use b_d1s, b_d2s!
    B_bins = torch.stack([b_d1s, b_d2s], 0).to(dev)

    def route_texts(texts: list[str], shuffled: bool = False) -> torch.Tensor:
        X = extract_last_h(m_c, texts, tok_c, L_desc_c, dev).to(dev) - mu_dc.to(dev)
        U = F.normalize(X @ (Wd_cu_s if shuffled else Wd_cu), dim=-1)
        W, B = (W_bins, B_bins) if shuffled else (W_bin, B_bin)
        sc = U @ W.T + B.unsqueeze(0)
        mx, arg = sc.max(-1)
        return torch.where(mx >= 0.0, arg + 1, torch.zeros_like(arg))

    inj_c = BlindKVInjector(m_c, L_key_c, L_w_c, mu_kc.to(dev), kv_scale=KV_SCALE)
    city_ids_c = torch.tensor([single_tok_id(tok_c, c) for c in CITIES], device=dev)
    color_ids_c = torch.tensor([single_tok_id(tok_c, col) for col in COLORS], device=dev)

    flat_names = [n for w in range(N_WORLDS) for n in world_names[w]]
    true_city_idx = [ci for w in range(N_WORLDS) for ci in world_city_idx[w]]
    true_color_idx = [world_color_idx[w][world_city_idx[w][i]] for w in range(N_WORLDS) for i in range(F_Q)]

    @torch.no_grad()
    def run_2hop_arm(tag: str, mode: str, shuffled: bool = False) -> dict[str, Any]:
        Ka, Va = (K1_cs, V1_cs) if shuffled else (K1_c, V1_c)
        Kb, Vb = (K2_cs, V2_cs) if shuffled else (K2_c, V2_c)
        K_cat, V_cat = torch.cat([Ka, Kb], dim=1), torch.cat([Va, Vb], dim=1)

        def select_kv(route_pred: torch.Tensor):
            K_s, V_s = torch.zeros_like(Ka), torch.zeros_like(Va)
            m1, m2 = (route_pred == 1).view(-1, 1, 1), (route_pred == 2).view(-1, 1, 1)
            K_s = torch.where(m1, Ka, torch.where(m2, Kb, K_s))
            V_s = torch.where(m1, Va, torch.where(m2, Vb, V_s))
            return K_s, V_s

        # --- HOP 1: "{Person} lives in the city of" ---
        hop1_pairs = [(n, f"{n} lives in the city of") for n in flat_names]
        hop1_texts = [p[1] for p in hop1_pairs]
        ids1, am1, last1, ep1 = tokenize_with_epos(hop1_pairs, tok_c, dev)
        r1_pred = route_texts(hop1_texts, shuffled) if mode == "usbc" else None

        if mode == "base":
            Kr1, Vr1 = None, None
        elif mode == "only_v1":
            Kr1, Vr1 = Ka, Va
        elif mode == "only_v2":
            Kr1, Vr1 = Kb, Vb
        elif mode == "sum_both":
            Kr1, Vr1 = K_cat, V_cat
        elif mode == "oracle":
            Kr1, Vr1 = Ka, Va
        else:
            Kr1, Vr1 = select_kv(r1_pred)

        inj_c.last, inj_c.epos, inj_c.K, inj_c.V = last1, ep1, Kr1, Vr1
        hs1 = m_c.model(input_ids=ids1, attention_mask=am1, use_cache=False).last_hidden_state
        logits1 = m_c.lm_head(hs1[torch.arange(hs1.shape[0], device=dev), last1]).float()
        inj_c.last = inj_c.epos = inj_c.K = inj_c.V = None

        # Decode Hop 1 predictions (both restricted 1/8 AND full 32k vocab!)
        pred_city_restr_idx = logits1[:, city_ids_c].argmax(-1).tolist()
        pred_city_full_tok = logits1.argmax(-1).tolist()
        hop1_restr_ok = [p == t for p, t in zip(pred_city_restr_idx, true_city_idx)]
        hop1_full_ok = [p == city_ids_c[t].item() for p, t in zip(pred_city_full_tok, true_city_idx)]

        # --- HOP 2: Chain autoregressive output of Hop 1 into Hop 2! ---
        def eval_hop2(pred_cities_str: list[str]) -> tuple[list[bool], list[bool], float]:
            hop2_pairs = [
                (f"{n} lives in the city of {pc}. The secret code of {pc}", f"{n} lives in the city of {pc}. The secret code of {pc} is")
                for n, pc in zip(flat_names, pred_cities_str)
            ]
            hop2_texts = [p[1] for p in hop2_pairs]
            ids2, am2, last2, ep2 = tokenize_with_epos(hop2_pairs, tok_c, dev)
            r2_pred = route_texts(hop2_texts, shuffled) if mode == "usbc" else None
            r2_acc = float((r2_pred == 2).float().mean().item()) if r2_pred is not None else 1.0

            if mode == "base":
                Kr2, Vr2 = None, None
            elif mode == "only_v1":
                Kr2, Vr2 = Ka, Va
            elif mode == "only_v2":
                Kr2, Vr2 = Kb, Vb
            elif mode == "sum_both":
                Kr2, Vr2 = K_cat, V_cat
            elif mode == "oracle":
                Kr2, Vr2 = Kb, Vb
            else:
                Kr2, Vr2 = select_kv(r2_pred)

            inj_c.last, inj_c.epos, inj_c.K, inj_c.V = last2, ep2, Kr2, Vr2
            hs2 = m_c.model(input_ids=ids2, attention_mask=am2, use_cache=False).last_hidden_state
            logits2 = m_c.lm_head(hs2[torch.arange(hs2.shape[0], device=dev), last2]).float()
            inj_c.last = inj_c.epos = inj_c.K = inj_c.V = None

            p2_restr = logits2[:, color_ids_c].argmax(-1).tolist()
            p2_full = logits2.argmax(-1).tolist()
            ok_r = [p == t for p, t in zip(p2_restr, true_color_idx)]
            ok_f = [p == color_ids_c[t].item() for p, t in zip(p2_full, true_color_idx)]
            return ok_r, ok_f, r2_acc

        # Restricted chain (Hop 1 restricted output -> Hop 2)
        h2_r_ok, _, r2_acc_r = eval_hop2([CITIES[i] for i in pred_city_restr_idx])
        e2e_restr = sum(a and b for a, b in zip(hop1_restr_ok, h2_r_ok)) / len(flat_names)

        # TRUE FULL-32K AUTOREGRESSIVE CHAIN (raw decoded token from Hop 1 -> Hop 2 -> raw 32k argmax!)
        pred_cities_raw = [tok_c.decode([tid]).strip() or "unknown" for tid in pred_city_full_tok]
        _, h2_f_ok, r2_acc_f = eval_hop2(pred_cities_raw)
        e2e_full = sum(a and b for a, b in zip(hop1_full_ok, h2_f_ok)) / len(flat_names)

        h1_r, h1_f = sum(hop1_restr_ok) / len(flat_names), sum(hop1_full_ok) / len(flat_names)
        r1_acc = float((r1_pred == 1).float().mean().item()) if r1_pred is not None else 1.0
        log(f"==> [2-Hop {tag:28s}] Hop1={100*h1_r:5.1f}%/{100*h1_f:5.1f}% | E2E-2HOP restr={100*e2e_restr:5.1f}% | FULL-32K={100*e2e_full:5.1f}% (r1={100*r1_acc:.0f}% r2={100*r2_acc_r:.0f}%)")
        return {
            "hop1_restr": round(h1_r, 4), "hop1_full": round(h1_f, 4),
            "e2e_2hop_restr": round(e2e_restr, 4), "e2e_2hop_full32k": round(e2e_full, 4),
            "route_hop1_acc": round(r1_acc, 4), "route_hop2_acc": round(r2_acc_r, 4),
        }

    off_acc = float((route_texts(wiki_off_te, False) == 0).float().mean().item())
    log(f"  [Off Prose Guard] {100*off_acc:.1f}% routed Off (128 WikiText queries)")

    arms = {
        "TinyLlama_Base": run_2hop_arm("TinyLlama Base", "base"),
        "Only_Vendor1_Qwen_City": run_2hop_arm("Only Vendor1 (Qwen City)", "only_v1"),
        "Only_Vendor2_Llama32_Code": run_2hop_arm("Only Vendor2 (Llama32 Code)", "only_v2"),
        "NoDescriptor_SumBoth": run_2hop_arm("No-Descriptor SumBoth", "sum_both"),
        "USBC_2Hop_MultiVendor_HotPlug": run_2hop_arm("USB-C 2-Hop Multi-Vendor!", "usbc"),
        "Oracle_2Hop_Router": run_2hop_arm("Oracle 2-Hop Router", "oracle"),
        "CTRL_Shuffled_2Hop": run_2hop_arm("CTRL Shuffled 2-Hop", "usbc", shuffled=True),
    }

    summary = {
        "run": "w2w_usbc_2hop_multivendor_v19",
        "gpu": gpu_name,
        "models": {"vendor1_hop1": args.vendor1, "vendor2_hop2": args.vendor2, "bus_U": args.bus, "target_C": args.target},
        "n_2hop_chains": len(flat_names),
        "off_prose_acc": round(off_acc, 4),
        "arms": arms,
        "wall_s": round(time.time() - t_start, 1),
    }
    save_json(f"{args.out_dir}/summary.json", summary)
    inj_c.remove()
    log(f"DONE v19 Cross-Vendor 2-Hop Composition in {summary['wall_s']}s!")
    return summary


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="v19 Cross-Vendor 2-Hop Composition via USB-C")
    p.add_argument("--out-dir", type=str, default="runs/w2w_usbc_2hop_multivendor_v19")
    p.add_argument("--vendor1", type=str, default="Qwen/Qwen2.5-1.5B")
    p.add_argument("--vendor2", type=str, default="unsloth/Llama-3.2-1B")
    p.add_argument("--bus", type=str, default="HuggingFaceTB/SmolLM2-1.7B")
    p.add_argument("--target", type=str, default="TinyLlama/TinyLlama_v1.1")
    return p.parse_args()


if __name__ == "__main__":
    run_experiment(parse_args())
