"""Colab GPU v20: 2-Bit Hadamard-Quantized Neural USB-C Streaming (`16-bit -> 8-bit -> 4-bit -> 2-bit -> 1-bit`).

Tests how far a Neural USB-C peripheral `(K_u, V_u, Descriptor)` on Bus `U` (`D=2048`) can be
quantized BEFORE streaming cross-family to `TinyLlama-1.1B [32k]` (`0` gradient steps!):

  - Author A: Qwen/Qwen2.5-1.5B (151k BPE)
  - Bus U:    HuggingFaceTB/SmolLM2-1.7B (49k BPE, D=2048)
  - Target C: TinyLlama/TinyLlama_v1.1 (32k SentencePiece) — 0 grad steps!

Quantization Ladder on Bus `U` (Hadamard-64 block rotation eliminates outliers before low-bit quant!):
  1. `FP16` (16-bit):  1.0x baseline (`~136 KB` per 16-slot cartridge + descriptor)
  2. `INT8` (8-bit):   2.0x (`~68 KB`)
  3. `INT4` (4-bit):   4.0x (`~34 KB`)
  4. `H64-2Bit` (2-bit, 4-level Lloyd-Max `{-1.5, -0.5, +0.5, +1.5}` after H64 rotation): ~7.5x (`~18 KB`!)
  5. `H64-1Bit` (1-bit sign+scale after H64 rotation): ~14x (`~10 KB`!) — probes the exact bit-width cliff!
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
        "Paris", "London", "Tokyo", "Berlin", "Madrid", "Rome", "Moscow", "Cairo", "Lima", "Seoul",
        "Sydney", "Toronto", "Chicago", "Boston", "Miami", "Dallas", "Denver", "Austin", "Vienna", "Prague",
    ]),
    ("pet", "The pet of ", "{e}", " is a", [
        "cat", "dog", "horse", "cow", "pig", "sheep", "goat", "lion", "tiger", "bear",
        "wolf", "fox", "deer", "rabbit", "mouse", "bird", "eagle", "owl", "duck", "fish",
    ]),
    ("job", "", "{e}", " works as a", [
        "doctor", "teacher", "lawyer", "nurse", "farmer", "pilot", "chef", "artist", "writer", "singer",
        "actor", "driver", "soldier", "engineer", "baker", "judge", "banker", "dancer", "painter", "poet",
    ]),
    ("food", "The favorite food of ", "{e}", " is", [
        "apple", "bread", "rice", "cheese", "pizza", "pasta", "soup", "cake", "meat", "chicken",
        "beef", "pork", "salad", "honey", "eggs", "corn", "beans", "banana", "mango", "sugar",
    ]),
]
MULTI_TRAIN_TEMPLATES = {
    0: ["{e} lives in the city of", "{e} resides in the town of", "The hometown of {e} is"],
    1: ["The pet of {e} is a", "{e} owns a pet", "{e} has a domestic animal which is a"],
    2: ["{e} works as a", "The job of {e} is", "{e} is employed as a"],
    3: ["The favorite food of {e} is", "{e} loves eating", "The dish {e} enjoys most is"],
}


def save_json(path: str, obj: dict[str, Any]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)
    os.replace(tmp, path)


def hadamard_matrix(n: int, device: torch.device) -> torch.Tensor:
    H = torch.tensor([[1.0]], device=device)
    while H.shape[0] < n:
        H = torch.cat([torch.cat([H, H], dim=1), torch.cat([H, -H], dim=1)], dim=0)
    return H / math.sqrt(n)


def quant_dequant_tensor(x: torch.Tensor, bits: int, use_h64: bool = True, group: int = 64) -> tuple[torch.Tensor, int]:
    """Simulate block-quantization & return `(dequantized_tensor, exact_payload_bytes)`."""
    if bits == 16:
        return x.half().float(), x.numel() * 2
    orig_shape = x.shape
    D = orig_shape[-1]
    assert D % group == 0
    xf = x.float().reshape(-1, D // group, group)
    H = hadamard_matrix(group, x.device) if use_h64 else None
    if H is not None:
        xf = xf @ H

    if bits == 8:
        scale = xf.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8) / 127.0
        q = torch.clamp(torch.round(xf / scale), -127, 127)
        dq = q * scale
        n_bytes = x.numel() + scale.numel() * 2
    elif bits == 4:
        scale = xf.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8) / 7.0
        q = torch.clamp(torch.round(xf / scale), -7, 7)
        dq = q * scale
        n_bytes = (x.numel() + 1) // 2 + scale.numel() * 2
    elif bits == 2:
        # 4-level Gaussian Lloyd-Max centroids {-1.510, -0.453, +0.453, +1.510} scaled by group RMS!
        rms = xf.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-8)
        xn = xf / rms
        levels = torch.tensor([-1.5104, -0.4528, 0.4528, 1.5104], device=x.device)
        idx = (xn.unsqueeze(-1) - levels).abs().argmin(dim=-1)
        dq = levels[idx] * rms
        n_bytes = (x.numel() + 3) // 4 + rms.numel() * 2
    elif bits == 1:
        # 1-bit sign + group L1 mean magnitude
        scale = xf.abs().mean(dim=-1, keepdim=True).clamp_min(1e-8)
        dq = torch.where(xf >= 0, scale, -scale)
        n_bytes = (x.numel() + 7) // 8 + scale.numel() * 2
    else:
        raise ValueError(bits)

    if H is not None:
        dq = dq @ H.T
    return dq.reshape(orig_shape), int(n_bytes)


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


def tokenize_prompts(items: list[tuple[str, int]], tok, dev: str):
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
def extract_wb_features(model, tok, layer: int, texts: list[str], dev: str, bs: int = 32):
    per_sent = []
    for i in range(0, len(texts), bs):
        batch = texts[i : i + bs]
        enc = tok(batch, return_tensors="pt", padding=True, truncation=True, max_length=64, return_offsets_mapping=True)
        h = model.model(input_ids=enc["input_ids"].to(dev), attention_mask=enc["attention_mask"].to(dev), output_hidden_states=True, use_cache=False).hidden_states[layer].float().cpu()
        for bi, s in enumerate(batch):
            offs = enc["offset_mapping"][bi].tolist()
            per_sent.append({end: h[bi, ti] for ti, (st, end) in enumerate(offs) if end > st and (end == len(s) or s[end] == " ")})
    return per_sent


def match_wb_pairs(f1, f2):
    X, Y = [], []
    for m1, m2 in zip(f1, f2):
        common = sorted(set(m1.keys()) & set(m2.keys()))
        if len(common) > 2:
            common = common[1:]
        for c in common:
            X.append(m1[c])
            Y.append(m2[c])
    return torch.stack(X, 0), torch.stack(Y, 0)


@torch.no_grad()
def extract_last_h(model, texts: list[str], tok, layer: int, dev: str, bs: int = 64):
    buf = []
    for i in range(0, len(texts), bs):
        enc = tok(texts[i : i + bs], return_tensors="pt", padding=True, truncation=True, max_length=64).to(dev)
        h = model.model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"], output_hidden_states=True, use_cache=False).hidden_states[layer].float()
        last = enc["attention_mask"].sum(dim=1) - 1
        buf.append(h[torch.arange(h.shape[0], device=dev), last].cpu())
    return torch.cat(buf, 0)


@torch.no_grad()
def extract_ent_h(model, items, tok, layer: int, dev: str, bs: int = 256):
    ids, am, _, ep = tokenize_prompts(items, tok, dev)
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


def fit_binary_descriptor(U_pos: torch.Tensor, U_off: torch.Tensor, seed: int = 42):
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
    dev = "cuda"
    os.makedirs(args.out_dir, exist_ok=True)

    def log(msg: str) -> None:
        print(f"[{time.time() - t_start:7.1f}s] {msg}", flush=True)

    gpu_name = torch.cuda.get_device_name(0)
    log(f"v20 2-Bit Hadamard-Quantized Neural USB-C Streaming | GPU={gpu_name}")

    N_VAL, F_Q, N_SLOTS, KV_SCALE, N_WORLDS = 8, 8, 16, 32.0, 16
    toks = {r: AutoTokenizer.from_pretrained(r, use_fast=True) for r in (args.model_a, args.bus, args.model_c)}
    rel_vals, answer_strings = [], set()
    for _, _, _, _, vals in RELATIONS:
        ok = [v for v in vals if all(single_tok_id(toks[r], v) is not None for r in toks)][:N_VAL]
        rel_vals.append(ok)
        for v in ok:
            answer_strings.update([" " + v, v, "▁" + v])

    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")
    wiki_sents = []
    for row in ds:
        txt = row["text"].strip()
        if txt and not txt.startswith("=") and len(txt) >= 40 and len(txt.split()) >= 10:
            wiki_sents.append(" ".join(txt.split()[:16]))
        if len(wiki_sents) >= 2800:
            break
    wiki_au, wiki_uc = wiki_sents[:1200], wiki_sents[1200:2400]
    wiki_off_tr, wiki_off_te = wiki_sents[2400:2460], wiki_sents[2460:2588]

    rng = random.Random(202620)
    taken: set[str] = set()
    world_names = [make_names(rng, F_Q, taken) for _ in range(N_WORLDS)]
    desc_names = [make_names(rng, 60, taken) for _ in range(4)]
    pool_au = [(n, i % 4) for i, n in enumerate(make_names(rng, 4000, taken))]
    pool_uc = [(n, i % 4) for i, n in enumerate(make_names(rng, 4000, taken))]
    world_vals = [[rng.sample(range(N_VAL), F_Q) for _ in range(4)] for _ in range(N_WORLDS)]

    # STAGE 1: Bus U
    tok_u, m_u = load_hf_model(args.bus, dev)
    L_key_u, L_desc_u = 4, m_u.config.num_hidden_layers // 2
    map_u = build_canon_tok_map(tok_u, m_u.lm_head.weight.shape[0])
    E_u_cpu = m_u.lm_head.weight.detach().float().cpu()
    wb_u_au = extract_wb_features(m_u, tok_u, L_desc_u, wiki_au, dev)
    wb_u_uc = extract_wb_features(m_u, tok_u, L_desc_u, wiki_uc, dev)
    ent_u_au = extract_ent_h(m_u, pool_au, tok_u, L_key_u, dev)
    ent_u_uc = extract_ent_h(m_u, pool_uc, tok_u, L_key_u, dev)
    mu_du = torch.stack([v for mp in wb_u_au for v in mp.values()], 0).mean(0)
    mu_ku = ent_u_au.mean(0)
    m_u.to("cpu"); del m_u; gc.collect(); torch.cuda.empty_cache()

    # STAGE 2: Author A (Qwen-1.5B)
    tok_a, m_a = load_hf_model(args.model_a, dev)
    D_a, nL_a = m_a.config.hidden_size, m_a.config.num_hidden_layers
    L_key_a, L_desc_a, L_w_a = 4, nL_a // 2, nL_a - 4
    ent_a = extract_ent_h(m_a, pool_au, tok_a, L_key_a, dev)
    mu_ka = ent_a.mean(0)
    Wk_au = solve_procrustes(ent_a - mu_ka, ent_u_au - mu_ku).to(dev)
    wb_a = extract_wb_features(m_a, tok_a, L_desc_a, wiki_au, dev)
    Xa_wb, Xu_wb = match_wb_pairs(wb_a, wb_u_au)
    mu_da = Xa_wb.mean(0)
    Wd_au = solve_procrustes(Xa_wb - mu_da, Xu_wb - mu_du).to(dev)
    map_a = build_canon_tok_map(tok_a, m_a.lm_head.weight.shape[0])
    sh_au = sorted(s for s in (set(map_a.keys()) & set(map_u.keys())) if s not in answer_strings)
    Ea = m_a.lm_head.weight[torch.tensor([map_a[s] for s in sh_au], device=dev)].detach().float().cpu()
    Eu = E_u_cpu[torch.tensor([map_u[s] for s in sh_au], dtype=torch.long)]
    Wv_au = solve_ridge(Ea - Ea.mean(0), Eu - Eu.mean(0), 1e-2).to(dev)

    Ua_off = F.normalize((extract_last_h(m_a, wiki_off_tr, tok_a, L_desc_a, dev).to(dev) - mu_da.to(dev)) @ Wd_au, dim=-1)
    bin_w, bin_b = [], []
    for r in range(4):
        pos_t = [MULTI_TRAIN_TEMPLATES[r][i % 3].format(e=n) for i, n in enumerate(desc_names[r])]
        Ua_pos = F.normalize((extract_last_h(m_a, pos_t, tok_a, L_desc_a, dev).to(dev) - mu_da.to(dev)) @ Wd_au, dim=-1)
        wb, bb = fit_binary_descriptor(Ua_pos, Ua_off, seed=100 + r)
        bin_w.append(wb.cpu()); bin_b.append(bb.cpu())

    inj_a = BlindKVInjector(m_a, L_key_a, L_w_a, mu_ka.to(dev), kv_scale=KV_SCALE)
    cand_a = torch.tensor([[single_tok_id(tok_a, v) for v in vs] for vs in rel_vals], device=dev)
    K_u_bank, V_u_bank = [], []
    for r in range(4):
        items = [(n, r) for w in range(N_WORLDS) for n in world_names[w]]
        ids, am, last, ep = tokenize_prompts(items, tok_a, dev)
        vpos = torch.tensor([v for w in range(N_WORLDS) for v in world_vals[w][r]], device=dev)
        y = cand_a[r, vpos]
        gen = torch.Generator(device=dev).manual_seed(300 + r)
        K = nn.Parameter(torch.randn(N_WORLDS, N_SLOTS, D_a, device=dev, generator=gen) * 0.05)
        V = nn.Parameter(torch.zeros(N_WORLDS, N_SLOTS, D_a, device=dev))
        opt = torch.optim.AdamW([K, V], lr=0.08, weight_decay=2e-2)
        for _ in range(100):
            opt.zero_grad(set_to_none=True)
            Ke = K.unsqueeze(1).expand(N_WORLDS, F_Q, N_SLOTS, D_a).reshape(N_WORLDS * F_Q, N_SLOTS, D_a)
            Ve = V.unsqueeze(1).expand(N_WORLDS, F_Q, N_SLOTS, D_a).reshape(N_WORLDS * F_Q, N_SLOTS, D_a)
            inj_a.last, inj_a.epos, inj_a.K, inj_a.V = last, ep, Ke, Ve
            hs = m_a.model(input_ids=ids, attention_mask=am, use_cache=False).last_hidden_state
            logits = m_a.lm_head(hs[torch.arange(hs.shape[0], device=dev), last]).float()
            qn = F.normalize(inj_a.q, dim=-1).unsqueeze(-1)
            max_cos = torch.bmm(F.normalize(Ke, dim=-1), qn).squeeze(-1).max(-1).values
            (F.cross_entropy(logits, y) + 0.5 * (1.0 - max_cos).mean()).backward()
            opt.step()
        inj_a.last = inj_a.epos = inj_a.K = inj_a.V = None
        K_u_bank.append((K.detach() @ Wk_au).cpu())
        V_u_bank.append((V.detach() @ Wv_au).cpu())
    inj_a.remove(); m_a.to("cpu"); del m_a; gc.collect(); torch.cuda.empty_cache()

    # STAGE 3: Target C (TinyLlama-1.1B) — Sweep Quantization Ladder on Bus U!
    tok_c, m_c = load_hf_model(args.model_c, dev)
    D_c, nL_c = m_c.config.hidden_size, m_c.config.num_hidden_layers
    L_key_c, L_desc_c, L_w_c = 4, nL_c // 2, nL_c - 4
    ent_c = extract_ent_h(m_c, pool_uc, tok_c, L_key_c, dev)
    mu_kc = ent_c.mean(0)
    Wk_uc = solve_procrustes(ent_u_uc - mu_ku, ent_c - mu_kc).to(dev)
    wb_c = extract_wb_features(m_c, tok_c, L_desc_c, wiki_uc, dev)
    Xc_wb, Xu_wbc = match_wb_pairs(wb_c, wb_u_uc)
    mu_dc = Xc_wb.mean(0)
    Wd_cu = solve_procrustes(Xc_wb - mu_dc, Xu_wbc - mu_du).to(dev)
    map_c = build_canon_tok_map(tok_c, m_c.lm_head.weight.shape[0])
    sh_uc = sorted(s for s in (set(map_u.keys()) & set(map_c.keys())) if s not in answer_strings)
    Euc = E_u_cpu[torch.tensor([map_u[s] for s in sh_uc], dtype=torch.long)]
    Ec = m_c.lm_head.weight[torch.tensor([map_c[s] for s in sh_uc], device=dev)].detach().float().cpu()
    Wv_uc = solve_ridge(Euc - Euc.mean(0), Ec - Ec.mean(0), 1e-2).to(dev)

    cand_c = torch.tensor([[single_tok_id(tok_c, v) for v in vs] for vs in rel_vals], device=dev)
    data_c = []
    Uc_list = [F.normalize((extract_last_h(m_c, wiki_off_te, tok_c, L_desc_c, dev).to(dev) - mu_dc.to(dev)) @ Wd_cu, dim=-1)]
    for r in range(4):
        items = [(n, r) for w in range(N_WORLDS) for n in world_names[w]]
        texts = [prompt_text(n, r) for (n, _) in items]
        Uc_list.append(F.normalize((extract_last_h(m_c, texts, tok_c, L_desc_c, dev).to(dev) - mu_dc.to(dev)) @ Wd_cu, dim=-1))
        ids, am, last, ep = tokenize_prompts(items, tok_c, dev)
        vpos = torch.tensor([v for w in range(N_WORLDS) for v in world_vals[w][r]], device=dev)
        data_c.append({"ids": ids, "am": am, "last": last, "epos": ep, "y": cand_c[r, vpos], "cand": cand_c[r].unsqueeze(0).expand(ids.shape[0], N_VAL), "ypos": vpos})
    Uc_all = torch.cat(Uc_list, 0)
    y_5 = torch.tensor([c for c in range(5) for _ in range(N_WORLDS * F_Q)], device=dev)

    inj_c = BlindKVInjector(m_c, L_key_c, L_w_c, mu_kc.to(dev), kv_scale=KV_SCALE)
    W_bin_fp = torch.stack(bin_w, 0).to(dev)
    B_bin_fp = torch.stack(bin_b, 0).to(dev)

    results: dict[str, Any] = {}
    ladder = [
        ("FP16_16bit", 16, False),
        ("INT8_8bit", 8, False),
        ("INT4_4bit_H64", 4, True),
        ("S2K_2bit_H64", 2, True),
        ("S2K_2bit_NoH64", 2, False),
        ("Binary_1bit_H64", 1, True),
    ]

    for name_q, bits, use_h64 in ladder:
        t0 = time.time()
        W_q, desc_bytes = quant_dequant_tensor(W_bin_fp, bits, use_h64=use_h64)
        sc = Uc_all @ W_q.T + B_bin_fp.unsqueeze(0)
        mx, arg = sc.max(-1)
        preds_5 = torch.where(mx >= 0.0, arg + 1, torch.zeros_like(arg))
        route_acc = (preds_5 == y_5).float().mean().item()
        off_acc = (preds_5[y_5 == 0] == 0).float().mean().item()

        Kb, Vb, total_kv_bytes = [], [], 0
        for r in range(4):
            Kq, bk = quant_dequant_tensor(K_u_bank[r].to(dev), bits, use_h64=use_h64)
            Vq, bv = quant_dequant_tensor(V_u_bank[r].to(dev), bits, use_h64=use_h64)
            # Single-world cartridge size = (bk + bv) / N_WORLDS + desc_bytes / 4
            total_kv_bytes += (bk + bv) // N_WORLDS
            Kb.append((Kq @ Wk_uc).unsqueeze(1).expand(N_WORLDS, F_Q, N_SLOTS, D_c).reshape(N_WORLDS * F_Q, N_SLOTS, D_c))
            Vb.append((Vq @ Wv_uc).unsqueeze(1).expand(N_WORLDS, F_Q, N_SLOTS, D_c).reshape(N_WORLDS * F_Q, N_SLOTS, D_c))
        unpack_ms = (time.time() - t0) * 1000.0
        per_cart_kb = (total_kv_bytes / 4.0 + desc_bytes / 4.0) / 1024.0

        rs, fs = [], []
        q_per = N_WORLDS * F_Q
        with torch.no_grad():
            for r in range(4):
                d = data_c[r]
                pr = preds_5[q_per + r * q_per : q_per + (r + 1) * q_per]
                Kr, Vr = torch.zeros_like(Kb[0]), torch.zeros_like(Vb[0])
                for c in range(1, 5):
                    mk = (pr == c).view(-1, 1, 1)
                    Kr = torch.where(mk, Kb[c - 1], Kr)
                    Vr = torch.where(mk, Vb[c - 1], Vr)
                inj_c.last, inj_c.epos, inj_c.K, inj_c.V = d["last"], d["epos"], Kr, Vr
                hs = m_c.model(input_ids=d["ids"], attention_mask=d["am"], use_cache=False).last_hidden_state
                logits = m_c.lm_head(hs[torch.arange(hs.shape[0], device=dev), d["last"]]).float()
                inj_c.last = inj_c.epos = inj_c.K = inj_c.V = None
                rs.append((torch.gather(logits, 1, d["cand"]).argmax(-1) == d["ypos"]).float().mean().item())
                fs.append((logits.argmax(-1) == d["y"]).float().mean().item())
        r_m, f_m = sum(rs) / 4.0, sum(fs) / 4.0
        log(f"==> [{name_q:16s}] {per_cart_kb:6.1f} KB/cart | Route={100*route_acc:5.1f}% (Off={100*off_acc:5.1f}%) | E2E restr={100*r_m:5.1f}% | FULL-32K={100*f_m:5.1f}% ({unpack_ms:.1f}ms)")
        results[name_q] = {
            "kb_per_cart": round(per_cart_kb, 2),
            "route_5way": round(route_acc, 4),
            "off_prose": round(off_acc, 4),
            "e2e_restr": round(r_m, 4),
            "e2e_full32k": round(f_m, 4),
        }

    summary = {"run": "w2w_usbc_2bit_quant_v20", "gpu": gpu_name, "ladder": results, "wall_s": round(time.time() - t_start, 1)}
    save_json(f"{args.out_dir}/summary.json", summary)
    inj_c.remove()
    log(f"DONE v20 2-Bit Hadamard-Quantized Neural USB-C in {summary['wall_s']}s!")
    return summary


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="v20 2-Bit Hadamard-Quantized Neural USB-C Streaming")
    p.add_argument("--out-dir", type=str, default="runs/w2w_usbc_2bit_quant_v20")
    p.add_argument("--model-a", type=str, default="Qwen/Qwen2.5-1.5B")
    p.add_argument("--bus", type=str, default="HuggingFaceTB/SmolLM2-1.7B")
    p.add_argument("--model-c", type=str, default="TinyLlama/TinyLlama_v1.1")
    return p.parse_args()


if __name__ == "__main__":
    run_experiment(parse_args())
