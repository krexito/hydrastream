"""Colab GPU v17a: True Hot-Plug Multi-Vendor Neural USB-C Hub (N = 2 -> 4 -> 8 -> 12).

Breaks the joint-classifier assumption of v16 (`modal_w2w_usbc_5hub.py`):
  - 3 DIFFERENT Vendor LLM families compile 12 independent factual cartridges in TOTAL ISOLATION:
      * Vendor 1: Qwen/Qwen2.5-1.5B          (151k BPE)  -> city, food, instrument, month
      * Vendor 2: unsloth/Llama-3.2-1B       (128k BPE)  -> pet, color, drink, country
      * Vendor 3: HuggingFaceTB/SmolLM2-1.7B (49k BPE)   -> job, sport, subject, vehicle
  - Universal Bus U: HuggingFaceTB/SmolLM2-1.7B (49k BPE)
  - Target Host C:   TinyLlama/TinyLlama_v1.1   (32k SentencePiece) — 0 grad steps, NEVER meets Vendors 1 & 2!

Key Scientific Innovations vs v16:
  1. **True Hot-Plug 1-vs-Off Binary Descriptors (`8 KB`/peripheral):**
     Each vendor trains ONLY a binary 1-vs-Off descriptor `(w_k, b_k)` in Bus U (knowing NOTHING
     about the other 11 peripherals!). At runtime on Host C, any subset of N peripherals is hot-plugged
     and routed via `max_k (w_k . u + b_k) < tau -> Off` else `argmax_k`.
  2. **Zero-SGD Prototype Margin Control (`0` classifier grad steps even on Vendor!):**
     Closed-form `cos(u, mu_pos_k) - cos(u, mu_off_k)` in Bus U.
  3. **Relation-Agnostic Pin 1 Entity Mean (`mu_k`):**
     Host C uses a SINGLE global entity mean (zero relation leakage before routing!).
  4. **Hot-Plug Scaling Curve (`N = 2, 4, 8, 12` on 100% SAME-ENTITY collisions):**
     Measures Standard Routing, 100% Unseen Paraphrase Routing, `Off` Prose Exactness, and
     End-to-End 32k Full-Vocab Accuracy vs `No-Descriptor SumAll-N`, `Oracle Router`, `Base`,
     and `CTRL Shuffled-Pairs`.
  5. **Memory-Safe Sequential Loading (<6 GB peak VRAM):**
     Loads 1 model at a time on GPU -> runs fast on A100/L4 and never OOMs even on T4 fallback.

Usage (Colab or local GPU):
  python scripts/colab_w2w_usbc_hotplug_v17a.py --smoke
  python scripts/colab_w2w_usbc_hotplug_v17a.py --out-dir /content/drive/MyDrive/hydrastream_runs/v17a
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

# 12 distinct relations with disjoint single-token value vocabularies!
# Tuple: (name, prefix, "{e}", suffix, candidate_values)
RELATIONS = [
    ("city", "", "{e}", " lives in the city of", [
        "Paris", "London", "Tokyo", "Berlin", "Madrid", "Rome", "Moscow", "Cairo", "Lima", "Seoul",
        "Sydney", "Toronto", "Chicago", "Boston", "Miami", "Dallas", "Denver", "Austin", "Vienna",
        "Prague", "Athens", "Dublin", "Oslo", "Delhi", "Bangkok", "Beijing", "Shanghai",
    ]),
    ("pet", "The pet of ", "{e}", " is a", [
        "cat", "dog", "horse", "cow", "pig", "sheep", "goat", "lion", "tiger", "bear", "wolf", "fox",
        "deer", "rabbit", "mouse", "rat", "bird", "eagle", "owl", "duck", "fish", "shark", "whale",
        "snake", "frog", "monkey", "elephant", "zebra", "camel", "spider",
    ]),
    ("job", "", "{e}", " works as a", [
        "doctor", "teacher", "lawyer", "nurse", "farmer", "pilot", "chef", "artist", "writer", "singer",
        "actor", "driver", "soldier", "engineer", "baker", "judge", "banker", "dancer", "painter", "poet",
        "priest", "sailor", "miner", "hunter", "scientist", "student", "manager", "designer",
    ]),
    ("food", "The favorite food of ", "{e}", " is", [
        "apple", "bread", "rice", "cheese", "pizza", "pasta", "soup", "cake", "meat", "chicken",
        "beef", "pork", "salad", "honey", "eggs", "corn", "beans", "banana", "mango", "sugar",
        "chocolate", "butter", "steak", "noodles",
    ]),
    ("color", "The favorite color of ", "{e}", " is", [
        "red", "blue", "green", "yellow", "black", "white", "purple", "pink", "brown", "gray",
        "gold", "silver", "orange", "violet", "navy", "cream", "rose", "tan",
    ]),
    ("sport", "", "{e}", " plays the sport of", [
        "football", "basketball", "tennis", "golf", "baseball", "hockey", "soccer", "boxing",
        "swimming", "running", "cycling", "skiing", "surfing", "rugby", "cricket", "racing",
        "chess", "bowling", "rowing", "sailing",
    ]),
    ("instrument", "", "{e}", " plays the musical instrument", [
        "piano", "guitar", "violin", "drums", "flute", "trumpet", "organ", "harp", "horn", "bell",
        "bass", "cello", "banjo", "pipe", "fiddle", "clarinet", "oboe", "tuba", "gong",
    ]),
    ("drink", "The favorite drink of ", "{e}", " is", [
        "water", "coffee", "tea", "milk", "juice", "wine", "beer", "soda", "cola", "cider",
        "rum", "gin", "vodka", "whiskey", "punch", "broth", "cocoa", "ale", "port",
    ]),
    ("subject", "", "{e}", " studies the school subject of", [
        "math", "history", "science", "art", "music", "biology", "chemistry", "physics", "English",
        "French", "German", "Spanish", "Latin", "law", "drama", "logic", "ethics", "economics",
        "geography", "philosophy",
    ]),
    ("month", "", "{e}", " was born in the month of", [
        "January", "February", "March", "April", "May", "June", "July", "August", "September",
        "October", "November", "December",
    ]),
    ("country", "", "{e}", " comes from the country of", [
        "France", "Germany", "Spain", "Italy", "Japan", "China", "India", "Brazil", "Canada", "Mexico",
        "Russia", "Egypt", "Greece", "Sweden", "Norway", "Poland", "Turkey", "Peru", "Chile", "Kenya",
        "Ireland", "Scotland", "England", "Korea", "Thailand",
    ]),
    ("vehicle", "", "{e}", " commutes daily by", [
        "car", "truck", "bus", "van", "train", "bike", "boat", "ship", "plane", "jet", "taxi",
        "cab", "jeep", "tank", "yacht", "ferry", "tram", "wagon", "cart", "sled", "rocket", "scooter",
    ]),
]

# 3 training phrasings per relation (ONLY seen by that relation's Vendor LLM!)
MULTI_TRAIN_TEMPLATES = {
    0: ["{e} lives in the city of", "{e} resides in the town of", "The hometown of {e} is"],
    1: ["The pet of {e} is a", "{e} owns a pet", "{e} keeps a domestic animal which is a"],
    2: ["{e} works as a", "The job of {e} is", "{e} is employed as a"],
    3: ["The favorite food of {e} is", "{e} loves eating", "The dish {e} enjoys most is"],
    4: ["The favorite color of {e} is", "{e} prefers the color", "The shade {e} likes best is"],
    5: ["{e} plays the sport of", "The favorite sport of {e} is", "{e} competes in the game of"],
    6: ["{e} plays the musical instrument", "{e} performs music on the", "The instrument mastered by {e} is the"],
    7: ["The favorite drink of {e} is", "{e} likes to drink", "The beverage {e} orders most is"],
    8: ["{e} studies the school subject of", "The academic major of {e} is", "{e} teaches the subject of"],
    9: ["{e} was born in the month of", "The birth month of {e} is", "{e} celebrates a birthday in"],
    10: ["{e} comes from the country of", "The homeland nation of {e} is", "{e} holds citizenship in"],
    11: ["{e} commutes daily by", "{e} travels to work in a", "The vehicle driven by {e} is a"],
}

# 100% UNSEEN paraphrases (NEVER seen by ANY Vendor, Bus U, or Target Host C!)
UNSEEN_PARAPHRASES = {
    0: ["Which metropolis does {e} call home? It is", "{e} settled down in the capital of"],
    1: ["What creature does {e} care for at home? A", "The animal companion kept by {e} is a"],
    2: ["What is the career of {e}? They serve as a", "{e} earns a living professionally as a"],
    3: ["What meal does {e} crave for dinner? Usually", "The preferred cuisine served to {e} is"],
    4: ["Which hue does {e} always pick for clothes?", "When painting a room, {e} chooses the tint"],
    5: ["Which athletic pastime keeps {e} active? Mostly", "On weekends, {e} trains for tournaments in"],
    6: ["What acoustic gear does {e} bring on stage? A", "During concerts, {e} performs solos on the"],
    7: ["What refreshment quenches {e}'s thirst? A glass of", "At cafes, {e} always sips on fresh"],
    8: ["Which field of knowledge fascinates {e} at university?", "In college, {e} writes research papers about"],
    9: ["On the calendar, when was {e} born? During", "Every year, {e}'s anniversary falls in"],
    10: ["Which sovereign state issued {e}'s passport? Definitely", "On a world map, {e} hails from"],
    11: ["What mode of transport carries {e} downtown? A", "Parked outside {e}'s house is a reliable"],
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
    Xd, Yd = X.double(), Y.double()
    lam = reg_scale * (Xd.pow(2).sum() / Xd.shape[1])
    eye = torch.eye(Xd.shape[1], device=X.device, dtype=torch.float64)
    return torch.linalg.solve(Xd.T @ Xd + lam * eye, Xd.T @ Yd).float()


def solve_procrustes(X: torch.Tensor, Y: torch.Tensor) -> torch.Tensor:
    Xd, Yd = X.double(), Y.double()
    U, _, Vt = torch.linalg.svd(Xd.T @ Yd, full_matrices=False)
    R = U @ Vt
    XR = Xd @ R
    scale = (XR * Yd).sum() / XR.pow(2).sum().clamp_min(1e-12)
    return (R * scale).float()


def get_best_dtype() -> torch.dtype:
    if torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8:
        return torch.bfloat16
    return torch.float16


def load_hf_model(name: str, dev: str, dtype: torch.dtype):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(name, use_fast=True)
    tok.padding_side = "right"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    m = AutoModelForCausalLM.from_pretrained(name, torch_dtype=dtype, attn_implementation="sdpa").to(dev)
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
def extract_wb_features(model, tok, layer: int, texts: list[str], dev: str, bs: int = 32) -> tuple[list[dict[int, torch.Tensor]], int]:
    """Extract word-boundary hidden states per sentence keyed by character end offset (CPU float32)."""
    per_sent: list[dict[int, torch.Tensor]] = []
    total = 0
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
            total += len(mp)
    return per_sent, total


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
def extract_last_h(model, texts: list[str], tok, layer: int, dev: str, bs: int = 64) -> torch.Tensor:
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
def extract_ent_h(model, items: list[tuple[str, int]], tok, layer: int, dev: str, bs: int = 256) -> torch.Tensor:
    ids_all, am_all, _, epos_all = tokenize_prompts(items, tok, dev)
    buf = []
    for i in range(0, ids_all.shape[0], bs):
        ids, am, ep = ids_all[i : i + bs], am_all[i : i + bs], epos_all[i : i + bs]
        h = model.model(input_ids=ids, attention_mask=am, output_hidden_states=True, use_cache=False).hidden_states[layer]
        buf.append(h[torch.arange(ids.shape[0], device=dev), ep].float().cpu())
    return torch.cat(buf, 0)


class BlindDecoupledInjector:
    """Relation-agnostic Decoupled Read@epos -> Write@late injector (single global mu_k!)."""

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
    """Independent 1-vs-Off linear logistic descriptor in Bus U (ZERO knowledge of other peripherals!)."""
    torch.manual_seed(seed)
    X = torch.cat([U_pos, U_off], dim=0)
    y = torch.cat([torch.ones(U_pos.shape[0], device=X.device), torch.zeros(U_off.shape[0], device=X.device)], dim=0)
    lin = nn.Linear(X.shape[1], 1, bias=True, device=X.device)
    nn.init.zeros_(lin.weight)
    nn.init.zeros_(lin.bias)
    opt = torch.optim.AdamW(lin.parameters(), lr=3e-2, weight_decay=5e-2)
    for _ in range(300):
        opt.zero_grad(set_to_none=True)
        logits = lin(X).squeeze(-1) * 10.0
        F.binary_cross_entropy_with_logits(logits, y).backward()
        opt.step()
    return lin.weight.detach().squeeze(0).clone(), lin.bias.detach().squeeze(0).clone()


def fit_joint_softmax_clf(U_tr: torch.Tensor, y_tr: torch.Tensor, n_classes: int) -> nn.Linear:
    """Upper-bound joint softmax classifier (trained knowing all N peripherals at once)."""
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
    from transformers import AutoTokenizer

    t_start = time.time()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = get_best_dtype()
    os.makedirs(args.out_dir, exist_ok=True)

    def log(msg: str) -> None:
        print(f"[{time.time() - t_start:7.1f}s] {msg}", flush=True)

    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    log(f"v17a True Hot-Plug Multi-Vendor Neural USB-C Hub | GPU={gpu_name} | dtype={dtype} | smoke={args.smoke}")

    vendors = [
        {"id": "V1_Qwen", "repo": args.vendor1},
        {"id": "V2_Llama32", "repo": args.vendor2},
        {"id": "V3_SmolLM2", "repo": args.vendor3},
    ]
    bus_repo = args.bus
    target_repo = args.target

    # Round-robin assignment of 12 relations across the 3 independent Vendor LLMs!
    rel_vendor = [r % 3 for r in range(len(RELATIONS))]
    for r, (rname, *_) in enumerate(RELATIONS):
        log(f"  Peripheral {r:2d} ({rname:10s}) <- {vendors[rel_vendor[r]]['id']} ({vendors[rel_vendor[r]]['repo']})")

    # Scale knobs (smoke vs full)
    N_VAL = 8
    F_Q = 8
    N_SLOTS = 16
    KV_SCALE = 32.0
    N_WORLDS = 2 if args.smoke else 8          # Full: 8x8 = 64 facts/peripheral -> 768 total same-entity facts!
    N_POOL = 800 if args.smoke else 5_000      # Disjoint entity pools per alignment leg
    N_WIKI_LEG = 300 if args.smoke else 1_600  # Disjoint WikiText sentences per Pin-2 leg
    CART_STEPS = 40 if args.smoke else 100
    HUB_SIZES = [2, 4, 8, 12]

    # ---------------- 1. Shared Single-Token Candidate Answers across ALL 5 tokenizers ----------------
    all_repos = sorted({v["repo"] for v in vendors} | {bus_repo, target_repo})
    toks_fast = {repo: AutoTokenizer.from_pretrained(repo, use_fast=True) for repo in all_repos}
    rel_vals: list[list[str]] = []
    answer_strings: set[str] = set()
    for rname, _, _, _, vals in RELATIONS:
        ok = [v for v in vals if all(single_tok_id(toks_fast[repo], v) is not None for repo in all_repos)]
        assert len(ok) >= N_VAL, f"Relation {rname} only has {len(ok)} shared single-token values across {all_repos}!"
        chosen = ok[:N_VAL]
        rel_vals.append(chosen)
        for v in chosen:
            answer_strings.update([" " + v, v, "▁" + v])
    log(f"Verified {len(RELATIONS)} relations x {N_VAL} shared single-token answers across {len(all_repos)} tokenizers.")

    # ---------------- 2. Load Disjoint Generic WikiText Pools ----------------
    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")
    ban_kws = (
        "lives in the city", "the pet of", "works as a", "favorite food", "favorite color",
        "plays the sport", "musical instrument", "favorite drink", "school subject",
        "born in the month", "comes from the country", "commutes daily",
    )
    wiki_sents: list[str] = []
    need_wiki = 4 * N_WIKI_LEG + 400
    for row in ds:
        txt = row["text"].strip()
        if not txt or txt.startswith("=") or len(txt) < 40:
            continue
        words = txt.split()
        if len(words) >= 10:
            s = " ".join(words[: min(16, len(words))])
            if not any(kw in s.lower() for kw in ban_kws):
                wiki_sents.append(s)
        if len(wiki_sents) >= need_wiki:
            break
    # Strictly disjoint WikiText pools for each alignment leg + descriptor Off train + Off test!
    wiki_v = [wiki_sents[i * N_WIKI_LEG : (i + 1) * N_WIKI_LEG] for i in range(3)]
    wiki_c = wiki_sents[3 * N_WIKI_LEG : 4 * N_WIKI_LEG]
    off_start = 4 * N_WIKI_LEG
    wiki_desc_off_tr = wiki_sents[off_start : off_start + 60]
    n_off_test = N_WORLDS * F_Q
    wiki_test_off = wiki_sents[off_start + 60 : off_start + 60 + n_off_test]
    log(f"Prepared disjoint WikiText pools: 4 x {N_WIKI_LEG} align | 60 Off-train | {len(wiki_test_off)} Off-test.")

    # ---------------- 3. Disjoint Names & 12-Way Same-Entity Collision Worlds ----------------
    rng = random.Random(202617)
    taken: set[str] = set()
    world_names = [make_names(rng, F_Q, taken) for _ in range(N_WORLDS)]
    desc_tr_names = [make_names(rng, 60, taken) for _ in range(len(RELATIONS))]
    pool_v_names = [make_names(rng, N_POOL, taken) for _ in range(3)]
    pool_c_names = make_names(rng, N_POOL, taken)

    # Every world w has ALL 12 relations for the EXACT SAME F_Q entities (100% 12-way collision!)
    world_vals = [[rng.sample(range(N_VAL), F_Q) for _ in range(len(RELATIONS))] for _ in range(N_WORLDS)]
    flat_test_names = [n for w in world_names for n in w]  # N_WORLDS * F_Q

    # Build Pin-1 entity pools (mix of all 12 templates for relation-agnostic entity manifold)
    pool_v_items = [[(n, i % len(RELATIONS)) for i, n in enumerate(pool_v_names[vi])] for vi in range(3)]
    pool_c_items = [(n, i % len(RELATIONS)) for i, n in enumerate(pool_c_names)]

    # ---------------- 4. Extract Bus U (`SmolLM2-1.7B`) Reference Features ----------------
    log(f"=== STAGE 1: Loading Bus U ({bus_repo}) ===")
    tok_u, m_u = load_hf_model(bus_repo, dev, dtype)
    nL_u = m_u.config.num_hidden_layers
    L_key_u, L_desc_u, L_write_u = 4, nL_u // 2, nL_u - 4
    map_u = build_canon_tok_map(tok_u, m_u.lm_head.weight.shape[0])
    E_u_cpu = m_u.lm_head.weight.detach().float().cpu()

    # Extract Bus U Pin-2 word-boundary features for each leg (V1, V2, V3, C)
    wb_u_v = [extract_wb_features(m_u, tok_u, L_desc_u, wiki_v[vi], dev)[0] for vi in range(3)]
    wb_u_c, _ = extract_wb_features(m_u, tok_u, L_desc_u, wiki_c, dev)

    # Extract Bus U Pin-1 entity features for each leg
    ent_u_v = [extract_ent_h(m_u, pool_v_items[vi], tok_u, L_key_u, dev) for vi in range(3)]
    ent_u_c = extract_ent_h(m_u, pool_c_items, tok_u, L_key_u, dev)

    # Global Bus U means (computed from leg 0 for Pin 2 and leg 0 for Pin 1)
    # Wait: compute per-leg Bus U mean or single global Bus U mean? Single global mean from all Bus U pools!
    all_u_wb = torch.stack([v for mp in wb_u_c for v in mp.values()], 0)
    mu_du = all_u_wb.mean(0).to(dev)
    mu_ku = ent_u_c.mean(0).to(dev)
    D_u = m_u.config.hidden_size
    log(f"Bus U ready: D={D_u}, L_key={L_key_u}, L_desc={L_desc_u}, L_write={L_write_u}")
    unload_model(m_u)

    # ---------------- 5. Compile 12 Independent Peripherals across 3 Vendors ----------------
    # Each peripheral r is uploaded to the Universal Bus U as:
    #   - K_u[r], V_u[r]  (and Shuffled controls K_u_s[r], V_u_s[r])
    #   - Independent 1-vs-Off Binary Descriptor (w_bin[r], b_bin[r]) (and Shuffled)
    #   - Zero-SGD Prototype Margin Descriptor (proto_pos[r], proto_off[r]) (and Shuffled)
    #   - Raw U_pos[r] for computing the Joint Softmax Upper Bound (ONLY for comparison!)
    K_u_all: dict[int, torch.Tensor] = {}
    V_u_all: dict[int, torch.Tensor] = {}
    K_u_shuf: dict[int, torch.Tensor] = {}
    V_u_shuf: dict[int, torch.Tensor] = {}

    bin_w: dict[int, torch.Tensor] = {}
    bin_b: dict[int, torch.Tensor] = {}
    bin_w_s: dict[int, torch.Tensor] = {}
    bin_b_s: dict[int, torch.Tensor] = {}
    bin_z_mu: dict[int, float] = {}
    bin_z_sd: dict[int, float] = {}

    proto_pos: dict[int, torch.Tensor] = {}
    proto_off: dict[int, torch.Tensor] = {}
    proto_pos_s: dict[int, torch.Tensor] = {}
    proto_off_s: dict[int, torch.Tensor] = {}
    proto_z_mu: dict[int, float] = {}
    proto_z_sd: dict[int, float] = {}

    joint_U_pos: dict[int, torch.Tensor] = {}
    joint_U_off_buf: list[torch.Tensor] = []
    vendor_native_accs: dict[str, dict[str, float]] = {}

    for vi, vinfo in enumerate(vendors):
        vid, vrepo = vinfo["id"], vinfo["repo"]
        v_rels = [r for r in range(len(RELATIONS)) if rel_vendor[r] == vi]
        log(f"=== STAGE 2.{vi+1}: Loading {vid} ({vrepo}) for rels {[RELATIONS[r][0] for r in v_rels]} ===")
        tok_v, m_v = load_hf_model(vrepo, dev, dtype)
        D_v, nL_v = m_v.config.hidden_size, m_v.config.num_hidden_layers
        L_key_v, L_desc_v, L_write_v = 4, nL_v // 2, nL_v - 4
        is_bus_native = (vrepo == bus_repo)

        # Pin 1 (Entity Read): Vendor -> Bus U
        Hv_ent = extract_ent_h(m_v, pool_v_items[vi], tok_v, L_key_v, dev).to(dev)
        Hu_ent = ent_u_v[vi].to(dev)
        mu_kv = Hv_ent.mean(0)
        Qv, Qu = Hv_ent - mu_kv, Hu_ent - mu_ku
        if is_bus_native:
            Wk_vu = torch.eye(D_v, device=dev)
        else:
            Wk_vu = solve_procrustes(Qv, Qu)
        pk = torch.randperm(Qu.shape[0], device=dev, generator=torch.Generator(device=dev).manual_seed(710 + vi))
        Wk_vu_s = solve_procrustes(Qv, Qu[pk])

        # Pin 2 (Descriptor): Vendor -> Bus U (ONLY generic WikiText word boundaries!)
        wb_v, _ = extract_wb_features(m_v, tok_v, L_desc_v, wiki_v[vi], dev)
        Xv_wb, Xu_wb = match_wb_pairs(wb_v, wb_u_v[vi], dev)
        mu_dv = Xv_wb.mean(0)
        Xv_c, Xu_c = Xv_wb - mu_dv, Xu_wb - mu_du
        if is_bus_native:
            Wd_vu = torch.eye(D_v, device=dev)
        else:
            Wd_vu = solve_procrustes(Xv_c, Xu_c)
        pd = torch.randperm(Xu_c.shape[0], device=dev, generator=torch.Generator(device=dev).manual_seed(720 + vi))
        Wd_vu_s = solve_procrustes(Xv_c, Xu_c[pd])
        log(f"  [{vid}] Pin 2 aligned on {Xv_wb.shape[0]:,} WikiText word-boundary pairs (native_bus={is_bus_native})")

        # Pin 3 (Action Write): lm_head Vendor -> Bus U (excluding ALL answer strings!)
        map_v = build_canon_tok_map(tok_v, m_v.lm_head.weight.shape[0])
        shared = sorted(s for s in (set(map_v.keys()) & set(map_u.keys())) if s not in answer_strings)
        iv = torch.tensor([map_v[s] for s in shared], dtype=torch.long)
        iu = torch.tensor([map_u[s] for s in shared], dtype=torch.long)
        Ev = m_v.lm_head.weight[iv.to(dev)].detach().float()
        Eu = E_u_cpu[iu].to(dev)
        Ev_c, Eu_c = Ev - Ev.mean(0), Eu - Eu.mean(0)
        if is_bus_native:
            Wv_vu = torch.eye(D_v, device=dev)
        else:
            Wv_vu = solve_ridge(Ev_c, Eu_c, reg_scale=1e-2)
        pv = torch.randperm(Eu_c.shape[0], device=dev, generator=torch.Generator(device=dev).manual_seed(730 + vi))
        Wv_vu_s = solve_ridge(Ev_c, Eu_c[pv], reg_scale=1e-2)

        # Extract Off-prose embeddings on this Vendor (for independent 1-vs-Off descriptors!)
        Xv_off = extract_last_h(m_v, wiki_desc_off_tr, tok_v, L_desc_v, dev).to(dev) - mu_dv
        Uv_off = F.normalize(Xv_off @ Wd_vu, dim=-1)
        Uv_off_s = F.normalize(Xv_off @ Wd_vu_s, dim=-1)
        joint_U_off_buf.append(Uv_off.cpu())

        # Prepare Injector & train each assigned peripheral in isolation
        inj_v = BlindDecoupledInjector(m_v, L_key_v, L_write_v, mu_kv, kv_scale=KV_SCALE)
        cand_v = torch.tensor([[single_tok_id(tok_v, v) for v in vs] for vs in rel_vals], device=dev)

        def last_logits_v(ids, am, last, epos, K=None, V=None):
            inj_v.last, inj_v.epos, inj_v.K, inj_v.V = last, epos, K, V
            try:
                hs = m_v.model(input_ids=ids, attention_mask=am, use_cache=False).last_hidden_state
                return m_v.lm_head(hs[torch.arange(hs.shape[0], device=dev), last]).float()
            finally:
                inj_v.last = inj_v.epos = inj_v.K = inj_v.V = None

        for r in v_rels:
            rname = RELATIONS[r][0]
            # 1) Compile Independent 1-vs-Off Descriptor in Bus U (3 templates, 60 examples)
            pos_texts = [MULTI_TRAIN_TEMPLATES[r][i % 3].format(e=n) for i, n in enumerate(desc_tr_names[r])]
            Xv_pos = extract_last_h(m_v, pos_texts, tok_v, L_desc_v, dev).to(dev) - mu_dv
            Uv_pos = F.normalize(Xv_pos @ Wd_vu, dim=-1)
            Uv_pos_s = F.normalize(Xv_pos @ Wd_vu_s, dim=-1)

            w_b, b_b = fit_binary_descriptor(Uv_pos, Uv_off, seed=100 + r)
            w_bs, b_bs = fit_binary_descriptor(Uv_pos_s, Uv_off_s, seed=100 + r)
            bin_w[r], bin_b[r] = w_b.cpu(), b_b.cpu()
            bin_w_s[r], bin_b_s[r] = w_bs.cpu(), b_bs.cpu()
            off_scores_b = Uv_off @ w_b + b_b
            bin_z_mu[r] = float(off_scores_b.mean().item())
            bin_z_sd[r] = float(off_scores_b.std().clamp_min(1e-4).item())

            pp = F.normalize(Uv_pos.mean(0), dim=-1)
            po = F.normalize(Uv_off.mean(0), dim=-1)
            proto_pos[r] = pp.cpu()
            proto_off[r] = po.cpu()
            off_scores_p = (Uv_off @ pp) - (Uv_off @ po)
            proto_z_mu[r] = float(off_scores_p.mean().item())
            proto_z_sd[r] = float(off_scores_p.std().clamp_min(1e-4).item())
            proto_pos_s[r] = F.normalize(Uv_pos_s.mean(0), dim=-1).cpu()
            proto_off_s[r] = F.normalize(Uv_off_s.mean(0), dim=-1).cpu()
            joint_U_pos[r] = Uv_pos.cpu()

            # 2) Compile DirectKVBank Cartridge on Vendor LLM
            items = [(n, r) for w in range(N_WORLDS) for n in world_names[w]]
            ids, am, last, epos = tokenize_prompts(items, tok_v, dev)
            vpos = torch.tensor([v for w in range(N_WORLDS) for v in world_vals[w][r]], device=dev)
            y = cand_v[r, vpos]
            cand_r = cand_v[r].unsqueeze(0).expand(ids.shape[0], N_VAL)

            gen = torch.Generator(device=dev).manual_seed(300 + r)
            keys = nn.Parameter(torch.randn(N_WORLDS, N_SLOTS, D_v, device=dev, generator=gen) * 0.05)
            vals = nn.Parameter(torch.zeros(N_WORLDS, N_SLOTS, D_v, device=dev))
            opt = torch.optim.AdamW([keys, vals], lr=0.08, weight_decay=2e-2)

            for _ in range(CART_STEPS):
                opt.zero_grad(set_to_none=True)
                Ke = keys.unsqueeze(1).expand(N_WORLDS, F_Q, N_SLOTS, D_v).reshape(N_WORLDS * F_Q, N_SLOTS, D_v)
                Ve = vals.unsqueeze(1).expand(N_WORLDS, F_Q, N_SLOTS, D_v).reshape(N_WORLDS * F_Q, N_SLOTS, D_v)
                logits = last_logits_v(ids, am, last, epos, Ke, Ve)
                qn = F.normalize(inj_v.q, dim=-1).unsqueeze(-1)
                max_cos = torch.bmm(F.normalize(Ke, dim=-1), qn).squeeze(-1).max(-1).values
                (F.cross_entropy(logits, y) + 0.5 * (1.0 - max_cos).mean()).backward()
                opt.step()

            with torch.no_grad():
                Ke = keys.unsqueeze(1).expand(N_WORLDS, F_Q, N_SLOTS, D_v).reshape(N_WORLDS * F_Q, N_SLOTS, D_v)
                Ve = vals.unsqueeze(1).expand(N_WORLDS, F_Q, N_SLOTS, D_v).reshape(N_WORLDS * F_Q, N_SLOTS, D_v)
                logits = last_logits_v(ids, am, last, epos, Ke, Ve)
                ra = (torch.gather(logits, 1, cand_r).argmax(-1) == vpos).float().mean().item()
                fa = (logits.argmax(-1) == y).float().mean().item()

            vendor_native_accs[rname] = {"vendor": vid, "restr": round(ra, 4), "full": round(fa, 4)}
            log(f"  [{vid} native Cart_{r:2d} ({rname:10s})] restr={100*ra:5.1f}% full={100*fa:5.1f}%")

            # Project cartridge onto Universal Bus U (Vendor -> Bus U)
            K_u_all[r] = (keys.detach() @ Wk_vu).cpu()
            V_u_all[r] = (vals.detach() @ Wv_vu).cpu()
            K_u_shuf[r] = (keys.detach() @ Wk_vu_s).cpu()
            V_u_shuf[r] = (vals.detach() @ Wv_vu_s).cpu()

        inj_v.remove()
        unload_model(m_v)

    # ---------------- 6. Target Host C (`TinyLlama-1.1B`): 0 Grad Steps, Hot-Plug Scaling N = 2, 4, 8, 12 ----------------
    log(f"=== STAGE 3: Loading Target Host C ({target_repo}) — 0 Grad Steps! ===")
    tok_c, m_c = load_hf_model(target_repo, dev, dtype)
    D_c, nL_c = m_c.config.hidden_size, m_c.config.num_hidden_layers
    L_key_c, L_desc_c, L_write_c = 4, nL_c // 2, nL_c - 4

    # Pin 1: Bus U -> Host C
    Hc_ent = extract_ent_h(m_c, pool_c_items, tok_c, L_key_c, dev).to(dev)
    Hu_ent_c = ent_u_c.to(dev)
    mu_kc = Hc_ent.mean(0)
    Wk_uc = solve_procrustes(Hu_ent_c - mu_ku, Hc_ent - mu_kc)
    pk_c = torch.randperm(Hc_ent.shape[0], device=dev, generator=torch.Generator(device=dev).manual_seed(811))
    Wk_uc_s = solve_procrustes(Hu_ent_c - mu_ku, (Hc_ent - mu_kc)[pk_c])

    # Pin 2: Host C -> Bus U (ONLY generic WikiText word boundaries!)
    wb_c, _ = extract_wb_features(m_c, tok_c, L_desc_c, wiki_c, dev)
    Xc_wb, Xu_wb_c = match_wb_pairs(wb_c, wb_u_c, dev)
    mu_dc = Xc_wb.mean(0)
    Wd_cu = solve_procrustes(Xc_wb - mu_dc, Xu_wb_c - mu_du)
    pd_c = torch.randperm(Xu_wb_c.shape[0], device=dev, generator=torch.Generator(device=dev).manual_seed(821))
    Wd_cu_s = solve_procrustes(Xc_wb - mu_dc, (Xu_wb_c - mu_du)[pd_c])
    log(f"  [Host C] Pin 2 aligned on {Xc_wb.shape[0]:,} WikiText word-boundary pairs")

    # Pin 3: Bus U -> Host C (lm_head shared tokens excluding answer strings!)
    map_c = build_canon_tok_map(tok_c, m_c.lm_head.weight.shape[0])
    shared_uc = sorted(s for s in (set(map_u.keys()) & set(map_c.keys())) if s not in answer_strings)
    iu_c = torch.tensor([map_u[s] for s in shared_uc], dtype=torch.long)
    ic_c = torch.tensor([map_c[s] for s in shared_uc], dtype=torch.long)
    Eu_c2 = E_u_cpu[iu_c].to(dev)
    Ec_c2 = m_c.lm_head.weight[ic_c.to(dev)].detach().float()
    Wv_uc = solve_ridge(Eu_c2 - Eu_c2.mean(0), Ec_c2 - Ec_c2.mean(0), reg_scale=1e-2)
    pv_c = torch.randperm(Ec_c2.shape[0], device=dev, generator=torch.Generator(device=dev).manual_seed(831))
    Wv_uc_s = solve_ridge(Eu_c2 - Eu_c2.mean(0), (Ec_c2 - Ec_c2.mean(0))[pv_c], reg_scale=1e-2)

    # Pre-project all 12 cartridges from Bus U -> Host C
    K_c_bank = [(K_u_all[r].to(dev) @ Wk_uc) for r in range(len(RELATIONS))]
    V_c_bank = [(V_u_all[r].to(dev) @ Wv_uc) for r in range(len(RELATIONS))]
    K_c_shuf = [(K_u_shuf[r].to(dev) @ Wk_uc_s) for r in range(len(RELATIONS))]
    V_c_shuf = [(V_u_shuf[r].to(dev) @ Wv_uc_s) for r in range(len(RELATIONS))]

    # Precompute Host C Bus-U embeddings for Off-test, all 12 Standard relations, and all 12 Unseen Paraphrases!
    Uc_off = F.normalize((extract_last_h(m_c, wiki_test_off, tok_c, L_desc_c, dev).to(dev) - mu_dc) @ Wd_cu, dim=-1)
    Uc_off_s = F.normalize((extract_last_h(m_c, wiki_test_off, tok_c, L_desc_c, dev).to(dev) - mu_dc) @ Wd_cu_s, dim=-1)

    Uc_std_rel, Uc_std_rel_s = [], []
    Uc_para_rel, Uc_para_rel_s = [], []
    data_c = []
    cand_c = torch.tensor([[single_tok_id(tok_c, v) for v in vs] for vs in rel_vals], device=dev)

    for r in range(len(RELATIONS)):
        items = [(n, r) for w in range(N_WORLDS) for n in world_names[w]]
        std_texts = [prompt_text(n, r) for (n, _) in items]
        para_texts = [UNSEEN_PARAPHRASES[r][i % 2].format(e=n) for i, n in enumerate(flat_test_names)]

        Xs = extract_last_h(m_c, std_texts, tok_c, L_desc_c, dev).to(dev) - mu_dc
        Xp = extract_last_h(m_c, para_texts, tok_c, L_desc_c, dev).to(dev) - mu_dc
        Uc_std_rel.append(F.normalize(Xs @ Wd_cu, dim=-1))
        Uc_std_rel_s.append(F.normalize(Xs @ Wd_cu_s, dim=-1))
        Uc_para_rel.append(F.normalize(Xp @ Wd_cu, dim=-1))
        Uc_para_rel_s.append(F.normalize(Xp @ Wd_cu_s, dim=-1))

        ids, am, last, epos = tokenize_prompts(items, tok_c, dev)
        vpos = torch.tensor([v for w in range(N_WORLDS) for v in world_vals[w][r]], device=dev)
        data_c.append({
            "ids": ids, "am": am, "last": last, "epos": epos,
            "y": cand_c[r, vpos],
            "cand": cand_c[r].unsqueeze(0).expand(ids.shape[0], N_VAL),
            "ypos": vpos,
        })

    # Hot-Plug Routing Functions (100% independent per peripheral!)
    def route_hotplug_binary(U: torch.Tensor, active_rels: list[int], shuffled: bool = False, tau: float = 0.0, znorm: bool = False) -> torch.Tensor:
        """Returns 0 for Off, or 1..len(active_rels) for the winning hot-plugged peripheral."""
        W = torch.stack([(bin_w_s[r] if shuffled else bin_w[r]) for r in active_rels], dim=0).to(dev)  # (N, D_u)
        B = torch.stack([(bin_b_s[r] if shuffled else bin_b[r]) for r in active_rels], dim=0).to(dev)  # (N,)
        scores = U @ W.T + B.unsqueeze(0)  # (Q, N)
        if znorm and not shuffled:
            mu = torch.tensor([bin_z_mu[r] for r in active_rels], device=dev).unsqueeze(0)
            sd = torch.tensor([bin_z_sd[r] for r in active_rels], device=dev).unsqueeze(0)
            scores = (scores - mu) / sd
            tau = 2.5  # >2.5 std devs above each vendor's neutral Off prose
        max_s, argmax_s = scores.max(dim=-1)
        return torch.where(max_s >= tau, argmax_s + 1, torch.zeros_like(argmax_s))

    def route_hotplug_proto(U: torch.Tensor, active_rels: list[int], shuffled: bool = False, tau: float = 0.0, znorm: bool = False) -> torch.Tensor:
        """Zero-SGD closed-form cosine margin `cos(u, proto_pos_k) - cos(u, proto_off_k)`."""
        Pp = torch.stack([(proto_pos_s[r] if shuffled else proto_pos[r]) for r in active_rels], dim=0).to(dev)
        Po = torch.stack([(proto_off_s[r] if shuffled else proto_off[r]) for r in active_rels], dim=0).to(dev)
        scores = (U @ Pp.T) - (U @ Po.T)
        if znorm and not shuffled:
            mu = torch.tensor([proto_z_mu[r] for r in active_rels], device=dev).unsqueeze(0)
            sd = torch.tensor([proto_z_sd[r] for r in active_rels], device=dev).unsqueeze(0)
            scores = (scores - mu) / sd
            tau = 2.5
        max_s, argmax_s = scores.max(dim=-1)
        return torch.where(max_s >= tau, argmax_s + 1, torch.zeros_like(argmax_s))

    # End-to-End Evaluator on Target Host C
    inj_c = BlindDecoupledInjector(m_c, L_key_c, L_write_c, mu_kc, kv_scale=KV_SCALE)

    @torch.no_grad()
    def last_logits_c(ids, am, last, epos, K=None, V=None) -> torch.Tensor:
        inj_c.last, inj_c.epos, inj_c.K, inj_c.V = last, epos, K, V
        try:
            hs = m_c.model(input_ids=ids, attention_mask=am, use_cache=False).last_hidden_state
            return m_c.lm_head(hs[torch.arange(hs.shape[0], device=dev), last]).float()
        finally:
            inj_c.last = inj_c.epos = inj_c.K = inj_c.V = None

    def expand_c(K: torch.Tensor) -> torch.Tensor:
        G, S, D = K.shape
        return K.unsqueeze(1).expand(G, F_Q, S, D).reshape(G * F_Q, S, D)

    @torch.no_grad()
    def eval_hub_e2e(active_rels: list[int], mode: str, preds_per_rel: list[torch.Tensor] | None = None, shuffled: bool = False) -> dict[str, Any]:
        Kb = [expand_c(K_c_shuf[r] if shuffled else K_c_bank[r]) for r in active_rels]
        Vb = [expand_c(V_c_shuf[r] if shuffled else V_c_bank[r]) for r in active_rels]
        K_cat = torch.cat(Kb, dim=1)
        V_cat = torch.cat(Vb, dim=1)

        rs, fs = [], []
        per_vendor_r: dict[str, list[float]] = {v["id"]: [] for v in vendors}
        per_vendor_f: dict[str, list[float]] = {v["id"]: [] for v in vendors}

        for idx, r in enumerate(active_rels):
            d = data_c[r]
            ids, am, last, epos = d["ids"], d["am"], d["last"], d["epos"]
            if mode == "base":
                logits = last_logits_c(ids, am, last, epos, None, None)
            elif mode == "sum_all":
                logits = last_logits_c(ids, am, last, epos, K_cat, V_cat)
            elif mode == "oracle":
                logits = last_logits_c(ids, am, last, epos, Kb[idx], Vb[idx])
            else:
                pr = preds_per_rel[idx]  # in {0..N}
                K_sel = torch.zeros_like(Kb[0])
                V_sel = torch.zeros_like(Vb[0])
                for c_idx in range(1, len(active_rels) + 1):
                    mask = (pr == c_idx).view(-1, 1, 1)
                    K_sel = torch.where(mask, Kb[c_idx - 1], K_sel)
                    V_sel = torch.where(mask, Vb[c_idx - 1], V_sel)
                logits = last_logits_c(ids, am, last, epos, K_sel, V_sel)

            rr = (torch.gather(logits, 1, d["cand"]).argmax(-1) == d["ypos"]).float().mean().item()
            ff = (logits.argmax(-1) == d["y"]).float().mean().item()
            rs.append(rr)
            fs.append(ff)
            vid = vendors[rel_vendor[r]]["id"]
            per_vendor_r[vid].append(rr)
            per_vendor_f[vid].append(ff)

        n_q = len(active_rels) * N_WORLDS * F_Q
        r_m, f_m = sum(rs) / len(rs), sum(fs) / len(fs)
        ci = 1.96 * math.sqrt(max(r_m * (1.0 - r_m), 1e-9) / n_q)
        by_v = {
            vid: {
                "restr": round(sum(per_vendor_r[vid]) / len(per_vendor_r[vid]), 4),
                "full": round(sum(per_vendor_f[vid]) / len(per_vendor_f[vid]), 4),
            }
            for vid in per_vendor_r if per_vendor_r[vid]
        }
        return {"restricted": round(r_m, 4), "full_vocab": round(f_m, 4), "ci95": round(ci, 4), "n_queries": n_q, "by_vendor": by_v}

    # ---------------- 7. Run Hot-Plug Scaling Curve: N = 2, 4, 8, 12 ----------------
    scaling_results: dict[str, Any] = {}
    U_off_joint = torch.cat(joint_U_off_buf, dim=0).to(dev)

    for N in HUB_SIZES:
        active = list(range(N))
        log(f"\n==================== HOT-PLUG HUB SIZE N = {N} ({N+1}-Way w/ Off) ====================")

        # Build Standard & Paraphrase query tensors + labels: 0=Off, 1..N=active_rels
        U_std_all = torch.cat([Uc_off] + [Uc_std_rel[r] for r in active], dim=0)
        U_std_all_s = torch.cat([Uc_off_s] + [Uc_std_rel_s[r] for r in active], dim=0)
        U_para_all = torch.cat([Uc_off] + [Uc_para_rel[r] for r in active], dim=0)
        U_para_all_s = torch.cat([Uc_off_s] + [Uc_para_rel_s[r] for r in active], dim=0)
        y_all = torch.cat(
            [torch.zeros(Uc_off.shape[0], dtype=torch.long, device=dev)]
            + [torch.full((Uc_std_rel[r].shape[0],), i + 1, dtype=torch.long, device=dev) for i, r in enumerate(active)],
            dim=0,
        )

        # Fit Joint Softmax Upper Bound (knowing all N peripherals + all 3 vendors' Off!) for comparison
        U_j_tr = torch.cat([U_off_joint] + [joint_U_pos[r].to(dev) for r in active], dim=0)
        y_j_tr = torch.cat(
            [torch.zeros(U_off_joint.shape[0], dtype=torch.long, device=dev)]
            + [torch.full((60,), i + 1, dtype=torch.long, device=dev) for i in range(N)],
            dim=0,
        )
        clf_joint = fit_joint_softmax_clf(U_j_tr, y_j_tr, n_classes=N + 1)

        with torch.no_grad():
            p_std_bin = route_hotplug_binary(U_std_all, active, shuffled=False, znorm=False)
            p_std_binz = route_hotplug_binary(U_std_all, active, shuffled=False, znorm=True)
            p_std_proto = route_hotplug_proto(U_std_all, active, shuffled=False, znorm=False)
            p_std_protoz = route_hotplug_proto(U_std_all, active, shuffled=False, znorm=True)
            p_std_joint = clf_joint(U_std_all).argmax(-1)
            p_std_shuf = route_hotplug_binary(U_std_all_s, active, shuffled=True)

            p_para_bin = route_hotplug_binary(U_para_all, active, shuffled=False, znorm=False)
            p_para_binz = route_hotplug_binary(U_para_all, active, shuffled=False, znorm=True)
            p_para_proto = route_hotplug_proto(U_para_all, active, shuffled=False, znorm=False)
            p_para_protoz = route_hotplug_proto(U_para_all, active, shuffled=False, znorm=True)
            p_para_joint = clf_joint(U_para_all).argmax(-1)
            p_para_shuf = route_hotplug_binary(U_para_all_s, active, shuffled=True)

        def score_route(pred: torch.Tensor, true: torch.Tensor) -> dict[str, float]:
            ov = (pred == true).float().mean().item()
            off_acc = (pred[true == 0] == 0).float().mean().item()
            fact_acc = (pred[true > 0] == true[true > 0]).float().mean().item()
            return {"overall": round(ov, 4), "off_prose": round(off_acc, 4), "facts": round(fact_acc, 4)}

        r_metrics = {
            "std_hotplug_1vsOff": score_route(p_std_bin, y_all),
            "std_hotplug_1vsOff_ZNorm": score_route(p_std_binz, y_all),
            "std_hotplug_proto0SGD": score_route(p_std_proto, y_all),
            "std_hotplug_proto0SGD_ZNorm": score_route(p_std_protoz, y_all),
            "std_joint_upperbound": score_route(p_std_joint, y_all),
            "std_CTRL_shuffled": score_route(p_std_shuf, y_all),
            "para_hotplug_1vsOff": score_route(p_para_bin, y_all),
            "para_hotplug_1vsOff_ZNorm": score_route(p_para_binz, y_all),
            "para_hotplug_proto0SGD": score_route(p_para_proto, y_all),
            "para_hotplug_proto0SGD_ZNorm": score_route(p_para_protoz, y_all),
            "para_joint_upperbound": score_route(p_para_joint, y_all),
            "para_CTRL_shuffled": score_route(p_para_shuf, y_all),
        }
        log(f"  [Routing STD  N={N:2d}] 1vsOff={100*r_metrics['std_hotplug_1vsOff']['overall']:5.1f}% | 1vsOff-Z={100*r_metrics['std_hotplug_1vsOff_ZNorm']['overall']:5.1f}% (Off={100*r_metrics['std_hotplug_1vsOff_ZNorm']['off_prose']:5.1f}%) | Proto0SGD={100*r_metrics['std_hotplug_proto0SGD']['overall']:5.1f}% | Proto-Z={100*r_metrics['std_hotplug_proto0SGD_ZNorm']['overall']:5.1f}% | JointUB={100*r_metrics['std_joint_upperbound']['overall']:5.1f}% | Shuf={100*r_metrics['std_CTRL_shuffled']['overall']:5.1f}%")
        log(f"  [Routing PARA N={N:2d}] 1vsOff={100*r_metrics['para_hotplug_1vsOff']['overall']:5.1f}% | 1vsOff-Z={100*r_metrics['para_hotplug_1vsOff_ZNorm']['overall']:5.1f}% (Off={100*r_metrics['para_hotplug_1vsOff_ZNorm']['off_prose']:5.1f}%) | Proto0SGD={100*r_metrics['para_hotplug_proto0SGD']['overall']:5.1f}% | Proto-Z={100*r_metrics['para_hotplug_proto0SGD_ZNorm']['overall']:5.1f}% | JointUB={100*r_metrics['para_joint_upperbound']['overall']:5.1f}% | Shuf={100*r_metrics['para_CTRL_shuffled']['overall']:5.1f}%")

        # Slice per-relation predictions for E2E evaluation
        q_per_rel = N_WORLDS * F_Q
        off_len = Uc_off.shape[0]
        preds_bin_list = [p_std_bin[off_len + i * q_per_rel : off_len + (i + 1) * q_per_rel] for i in range(N)]
        preds_binz_list = [p_std_binz[off_len + i * q_per_rel : off_len + (i + 1) * q_per_rel] for i in range(N)]
        preds_proto_list = [p_std_proto[off_len + i * q_per_rel : off_len + (i + 1) * q_per_rel] for i in range(N)]
        preds_protoz_list = [p_std_protoz[off_len + i * q_per_rel : off_len + (i + 1) * q_per_rel] for i in range(N)]
        preds_shuf_list = [p_std_shuf[off_len + i * q_per_rel : off_len + (i + 1) * q_per_rel] for i in range(N)]

        e2e = {
            "TinyLlama_Base": eval_hub_e2e(active, "base"),
            "NoDescriptor_SumAllN_Collision": eval_hub_e2e(active, "sum_all"),
            "HotPlug_1vsOff_MultiVendor": eval_hub_e2e(active, "routed", preds_per_rel=preds_bin_list),
            "HotPlug_1vsOff_ZNorm": eval_hub_e2e(active, "routed", preds_per_rel=preds_binz_list),
            "HotPlug_Proto0SGD_MultiVendor": eval_hub_e2e(active, "routed", preds_per_rel=preds_proto_list),
            "HotPlug_Proto0SGD_ZNorm": eval_hub_e2e(active, "routed", preds_per_rel=preds_protoz_list),
            "Oracle_NWay_Router": eval_hub_e2e(active, "oracle"),
            "CTRL_Shuffled_HotPlug": eval_hub_e2e(active, "routed", preds_per_rel=preds_shuf_list, shuffled=True),
        }
        for k, v in e2e.items():
            log(f"  [E2E N={N:2d} {k:31s}] restr={100*v['restricted']:5.1f}% +- {100*v['ci95']:.1f} | FULL-VOCAB={100*v['full_vocab']:5.1f}%")

        scaling_results[f"N{N}"] = {"routing": r_metrics, "e2e": e2e}
        # Checkpoint after every N!
        save_json(f"{args.out_dir}/summary.json", {
            "run": "w2w_usbc_hotplug_v17a",
            "gpu": gpu_name,
            "smoke": args.smoke,
            "models": {"vendors": vendors, "bus_U": bus_repo, "target_C": target_repo},
            "vendor_native_accs": vendor_native_accs,
            "scaling": scaling_results,
            "wall_s": round(time.time() - t_start, 1),
        })

    inj_c.remove()
    unload_model(m_c)
    log(f"DONE v17a True Hot-Plug Multi-Vendor Neural USB-C Hub in {time.time() - t_start:.1f}s! Saved to {args.out_dir}/summary.json")
    return scaling_results


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="v17a True Hot-Plug Multi-Vendor Neural USB-C Hub")
    p.add_argument("--smoke", action="store_true", help="Fast ~40s smoke test (N_WORLDS=2, CART_STEPS=40)")
    p.add_argument("--out-dir", type=str, default="runs/w2w_usbc_hotplug_v17a", help="Directory for atomic JSON outputs")
    p.add_argument("--vendor1", type=str, default="Qwen/Qwen2.5-1.5B")
    p.add_argument("--vendor2", type=str, default="unsloth/Llama-3.2-1B")
    p.add_argument("--vendor3", type=str, default="HuggingFaceTB/SmolLM2-1.7B")
    p.add_argument("--bus", type=str, default="HuggingFaceTB/SmolLM2-1.7B")
    p.add_argument("--target", type=str, default="TinyLlama/TinyLlama_v1.1")
    return p.parse_args()


if __name__ == "__main__":
    run_experiment(parse_args())
