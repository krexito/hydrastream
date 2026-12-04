"""Modal GPU v16: 5-Peripheral Neural USB-C Hub (`Off + City + Pet + Job + Food`) & Zero-Shot 1-Sentence Descriptors.

Pushes Neural USB-C (`Qwen2.5-1.5B [151k] -> Bus U [SmolLM2 49k] -> TinyLlama-1.1B [32k]`,
A & C NEVER meet, 0 grad steps on C, Pin 2 aligned ONLY on ~30k generic WikiText word boundaries)
to 3 harder stress tests in one ~3 min L4 run:

  1. **5-Way Plug-and-Play Hub (`[Off, City, Pet, Job, Food]`):**
     - 4 independent cartridges plugged simultaneously into `TinyLlama`, ALL sharing the
       **EXACT SAME entities** (4-way same-entity collision without Descriptor!).
     - Compares: `TinyLlama Base`, `No-Descriptor SumAll4 (4-way collision)`, `USB-C 5-Way Plug&Play`,
       `Oracle 5-Way Router`, and `CTRL Shuffled-Pairs`.
  2. **5-Way Unseen Paraphrases (`400` novel-wording queries NEVER seen by `Qwen`):**
     - Tests whether multi-template Descriptor training on `Qwen` (3 phrasings/rel) closes the
       paraphrase generalization gap from `v15e` (`79.6%`) to `>90%` across `151k -> 49k -> 32k`!
  3. **Zero-Shot 1-Sentence Descriptor (ZERO classifier training!):**
     - Each peripheral ships ONLY a single plain-English description encoded onto Bus `U` by `Qwen`
       (e.g. `"The city where a person lives"`), routed in `TinyLlama` by pure cosine similarity!

Launch (mandatory `--spawn` pattern):
  python -m modal run --detach scripts/modal_w2w_usbc_5hub.py --spawn
"""
from __future__ import annotations

import json
import math
import os
import random
import time

import modal

APP_NAME = "hydrastream-w2w-usbc-5hub"
VOL_NAME = "hydrastream-vol"
VOL_ROOT = "/vol/w2w_usbc_5hub_v16"

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch==2.5.1", "transformers==4.51.3", "datasets", "accelerate", "numpy", "sentencepiece")
    .env({"HF_HOME": "/vol/hf", "TOKENIZERS_PARALLELISM": "false"})
)
vol = modal.Volume.from_name(VOL_NAME, create_if_missing=True)
app = modal.App(APP_NAME, image=image)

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
        "monkey", "elephant", "zebra", "camel", "bee", "ant", "spider", "chicken", "turkey", "dolphin", "penguin",
        "bug", "bat", "fly", "worm", "hen", "ox", "bull", "calf", "lamb", "crab", "seal",
    ]),
    ("job", "", "{e}", " works as a", [
        "doctor", "teacher", "lawyer", "nurse", "farmer", "pilot", "chef", "artist", "writer", "singer", "actor",
        "driver", "soldier", "engineer", "baker", "judge", "banker", "dancer", "painter", "poet", "priest",
        "sailor", "miner", "hunter", "tailor", "scientist", "student", "manager", "designer", "programmer",
    ]),
    ("food", "The favorite food of ", "{e}", " is", [
        "apple", "bread", "rice", "cheese", "pizza", "pasta", "soup", "cake", "meat", "chicken", "fish", "beef",
        "pork", "salad", "honey", "milk", "eggs", "corn", "beans", "banana", "orange", "mango", "grapes",
        "sugar", "chocolate", "coffee", "tea", "butter", "steak", "noodles",
    ]),
]
# Extra training phrasings (ONLY for Host A multi-template descriptor training; disjoint from unseen test paraphrases!)
MULTI_TRAIN_TEMPLATES = {
    1: ["{e} lives in the city of", "{e} resides in the town of", "The hometown of {e} is"],
    2: ["The pet of {e} is a", "{e} owns a pet", "{e} has a domestic animal which is a"],
    3: ["{e} works as a", "The job of {e} is", "{e} is employed as a"],
    4: ["The favorite food of {e} is", "{e} loves eating", "The dish {e} enjoys most is"],
}
# 100% UNSEEN paraphrases (NEVER seen by Qwen, SmolLM2, or TinyLlama!)
UNSEEN_PARAPHRASES = {
    1: ["Which metropolis does {e} call home? It is", "{e} settled down in the capital of"],
    2: ["What creature does {e} care for at home? A", "The animal companion kept by {e} is a"],
    3: ["What is the career of {e}? They serve as a", "{e} earns a living professionally as a"],
    4: ["What meal does {e} crave for dinner? Usually", "The preferred cuisine served to {e} is"],
}
# Zero-Shot 1-Sentence Plain-English USB-C Descriptors (ZERO classifier training!)
ZEROSHOT_DESCRIPTIONS = {
    0: "An encyclopedia article discussing historical events, science, and general knowledge.",
    1: "The city or town where a person lives.",
    2: "The pet animal owned by a person.",
    3: "The job, profession, or occupation a person works as.",
    4: "The favorite food or meal a person likes to eat.",
}
N_VAL = 10


def save_json(path: str, obj: dict) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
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


@app.function(gpu="L4", volumes={"/vol": vol}, timeout=3600)
def run(
    model_a: str = "Qwen/Qwen2.5-1.5B",
    model_b: str = "HuggingFaceTB/SmolLM2-1.7B",
    model_c: str = "TinyLlama/TinyLlama_v1.1",
) -> dict:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from datasets import load_dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t_start = time.time()
    run_dir = f"{VOL_ROOT}/qwen_busU_tinyllama_5hub"
    os.makedirs(run_dir, exist_ok=True)
    dev = "cuda"

    def log(msg: str) -> None:
        print(f"[{time.time() - t_start:7.1f}s] {msg}", flush=True)

    F_Q, N_SLOTS, KV_SCALE = 8, 16, 32.0
    N_WORLDS = 16  # 16 worlds x 4 relations x 8 entities = 512 unseen facts (128 per peripheral!)
    N_POOL = 8_000
    CART_STEPS = 100
    log(f"5-Peripheral Neural USB-C Hub v16 | A={model_a} -> Bus U={model_b} -> C={model_c}")

    def load(name: str):
        tok = AutoTokenizer.from_pretrained(name)
        tok.padding_side = "right"
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        m = AutoModelForCausalLM.from_pretrained(name, torch_dtype=torch.bfloat16, attn_implementation="sdpa").to(dev)
        m.eval()
        for p in m.parameters():
            p.requires_grad_(False)
        return tok, m

    tok_a, m_a = load(model_a)
    tok_b, m_b = load(model_b)
    tok_c, m_c = load(model_c)
    D_a, D_c = m_a.config.hidden_size, m_c.config.hidden_size
    nL_a, nL_b, nL_c = m_a.config.num_hidden_layers, m_b.config.num_hidden_layers, m_c.config.num_hidden_layers
    L_key_a, L_key_b, L_key_c = 4, 4, 4
    L_desc_a, L_desc_b, L_desc_c = nL_a // 2, nL_b // 2, nL_c // 2
    L_write_a, L_write_b, L_write_c = nL_a - 4, nL_b - 4, nL_c - 4

    # ---------------- Load Disjoint Generic WikiText Sentences ----------------
    ds = load_dataset("wikitext", "wikitext-2-raw-v1", split="train")
    wiki_sents: list[str] = []
    for row in ds:
        txt = row["text"].strip()
        if not txt or txt.startswith("=") or len(txt) < 40:
            continue
        words = txt.split()
        if len(words) >= 10:
            s = " ".join(words[: min(16, len(words))])
            if not any(kw in s.lower() for kw in ("lives in the city", "the pet of", "works as a", "favorite food")):
                wiki_sents.append(s)
        if len(wiki_sents) >= 4600:
            break
    wiki_pool1 = wiki_sents[0:2000]       # ONLY Pin 2 A -> U
    wiki_pool2 = wiki_sents[2000:4000]    # ONLY Pin 2 U -> C (disjoint!)
    wiki_desc_tr = wiki_sents[4000:4240]  # ONLY Host A Descriptor `Off` class
    wiki_test_off = wiki_sents[4240:4368] # 128 held-out prose prompts (balanced with 128/peripheral!)

    # ---------------- Shared Single-Token Candidate Answers ----------------
    def single_tok_id(tok, word: str) -> int | None:
        ids_sp = tok.encode(" " + word, add_special_tokens=False)
        if len(ids_sp) == 1:
            return ids_sp[0]
        base = tok.encode("of", add_special_tokens=False)
        full = tok.encode("of " + word, add_special_tokens=False)
        if len(full) == len(base) + 1 and full[: len(base)] == base:
            return full[-1]
        return None

    rel_vals: list[list[str]] = []
    answer_strings: set[str] = set()
    for _, _, _, _, vals in RELATIONS:
        ok = [v for v in vals if single_tok_id(tok_a, v) is not None and single_tok_id(tok_b, v) is not None and single_tok_id(tok_c, v) is not None]
        chosen = ok[:N_VAL]
        rel_vals.append(chosen)
        for v in chosen:
            answer_strings.update([" " + v, v, "▁" + v])

    def cand_ids(tok) -> torch.Tensor:
        return torch.tensor([[single_tok_id(tok, v) for v in vs] for vs in rel_vals], device=dev)

    cand_a, cand_c = cand_ids(tok_a), cand_ids(tok_c)

    # ---------------- Alignment Primitives ----------------
    def solve_ridge(X: torch.Tensor, Y: torch.Tensor, reg_scale: float = 1e-2) -> torch.Tensor:
        Xd, Yd = X.double(), Y.double()
        lam = reg_scale * (Xd.pow(2).sum() / Xd.shape[1])
        return torch.linalg.solve(Xd.T @ Xd + lam * torch.eye(Xd.shape[1], device=X.device, dtype=torch.float64), Xd.T @ Yd).float()

    def solve_procrustes(X: torch.Tensor, Y: torch.Tensor) -> torch.Tensor:
        Xd, Yd = X.double(), Y.double()
        U, _, Vt = torch.linalg.svd(Xd.T @ Yd, full_matrices=False)
        R = U @ Vt
        XR = Xd @ R
        scale = (XR * Yd).sum() / XR.pow(2).sum().clamp_min(1e-12)
        return (R * scale).float()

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

    map_a = build_canon_tok_map(tok_a, m_a.lm_head.weight.shape[0])
    map_b = build_canon_tok_map(tok_b, m_b.lm_head.weight.shape[0])
    map_c = build_canon_tok_map(tok_c, m_c.lm_head.weight.shape[0])

    # ---------------- PIN 3: Action Write (`u_val`) ----------------
    def fit_lm_pair(mp1, m1, mp2, m2, shuf_seed: int):
        shared = sorted(s for s in (set(mp1.keys()) & set(mp2.keys())) if s not in answer_strings)
        i1 = torch.tensor([mp1[s] for s in shared], device=dev)
        i2 = torch.tensor([mp2[s] for s in shared], device=dev)
        E1, E2 = m1.lm_head.weight[i1].float(), m2.lm_head.weight[i2].float()
        E1c, E2c = E1 - E1.mean(0), E2 - E2.mean(0)
        W_r = solve_ridge(E1c, E2c, reg_scale=1e-2)
        perm = torch.randperm(E2c.shape[0], device=dev, generator=torch.Generator(device=dev).manual_seed(shuf_seed))
        return W_r, solve_ridge(E1c, E2c[perm], reg_scale=1e-2)

    Wv_au, Wv_au_s = fit_lm_pair(map_a, m_a, map_b, m_b, 901)
    Wv_uc, Wv_uc_s = fit_lm_pair(map_b, m_b, map_c, m_c, 902)
    Wv_trans, Wv_trans_s = Wv_au @ Wv_uc, Wv_au_s @ Wv_uc_s

    # ---------------- PIN 2: 30k Word-Boundary WikiText `W_mid` ----------------
    @torch.no_grad()
    def extract_wb_pairs(m1, tok1, l1, m2, tok2, l2, texts: list[str], bs: int = 32):
        X_buf, Y_buf = [], []
        for i in range(0, len(texts), bs):
            batch = texts[i : i + bs]
            e1 = tok1(batch, return_tensors="pt", padding=True, truncation=True, max_length=64, return_offsets_mapping=True)
            e2 = tok2(batch, return_tensors="pt", padding=True, truncation=True, max_length=64, return_offsets_mapping=True)
            h1 = m1.model(input_ids=e1["input_ids"].to(dev), attention_mask=e1["attention_mask"].to(dev), output_hidden_states=True, use_cache=False).hidden_states[l1].float()
            h2 = m2.model(input_ids=e2["input_ids"].to(dev), attention_mask=e2["attention_mask"].to(dev), output_hidden_states=True, use_cache=False).hidden_states[l2].float()
            for bi, s in enumerate(batch):
                o1, o2 = e1["offset_mapping"][bi].tolist(), e2["offset_mapping"][bi].tolist()
                m1_end = {end: ti for ti, (st, end) in enumerate(o1) if end > st and (end == len(s) or s[end] == " ")}
                m2_end = {end: ti for ti, (st, end) in enumerate(o2) if end > st and (end == len(s) or s[end] == " ")}
                common = sorted(set(m1_end.keys()) & set(m2_end.keys()))
                if len(common) > 2:
                    common = common[1:]
                if common:
                    X_buf.append(h1[bi, torch.tensor([m1_end[c] for c in common], device=dev)])
                    Y_buf.append(h2[bi, torch.tensor([m2_end[c] for c in common], device=dev)])
        return torch.cat(X_buf, 0), torch.cat(Y_buf, 0)

    @torch.no_grad()
    def extract_last_h(model, texts: list[str], tok, layer: int, bs: int = 64) -> torch.Tensor:
        buf = []
        for i in range(0, len(texts), bs):
            enc = tok(texts[i : i + bs], return_tensors="pt", padding=True, truncation=True, max_length=64).to(dev)
            h = model.model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"], output_hidden_states=True, use_cache=False).hidden_states[layer].float()
            last_idx = enc["attention_mask"].sum(dim=1) - 1
            buf.append(h[torch.arange(h.shape[0], device=dev), last_idx])
        return torch.cat(buf, 0)

    @torch.no_grad()
    def extract_mean_h(model, texts: list[str], tok, layer: int, bs: int = 64) -> torch.Tensor:
        buf = []
        for i in range(0, len(texts), bs):
            enc = tok(texts[i : i + bs], return_tensors="pt", padding=True, truncation=True, max_length=64).to(dev)
            h = model.model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"], output_hidden_states=True, use_cache=False).hidden_states[layer].float()
            mask = enc["attention_mask"].unsqueeze(-1).float()
            if mask.shape[1] > 1:
                mask[:, 0, :] = 0.0
            buf.append((h * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1.0))
        return torch.cat(buf, 0)

    Ha_wb1, Hu_wb1 = extract_wb_pairs(m_a, tok_a, L_desc_a, m_b, tok_b, L_desc_b, wiki_pool1)
    Hc_wb2, Hu_wb2 = extract_wb_pairs(m_c, tok_c, L_desc_c, m_b, tok_b, L_desc_b, wiki_pool2)
    mu_da, mu_du, mu_dc = Ha_wb1.mean(0), Hu_wb1.mean(0), Hc_wb2.mean(0)
    Xa_wb1, Xu_wb1 = Ha_wb1 - mu_da, Hu_wb1 - mu_du
    Xc_wb2, Xu_wb2 = Hc_wb2 - mu_dc, Hu_wb2 - mu_du
    p_d1 = torch.randperm(Xu_wb1.shape[0], device=dev, generator=torch.Generator(device=dev).manual_seed(921))
    p_d2 = torch.randperm(Xu_wb2.shape[0], device=dev, generator=torch.Generator(device=dev).manual_seed(922))

    Wd_au_p, Wd_cu_p = solve_procrustes(Xa_wb1, Xu_wb1), solve_procrustes(Xc_wb2, Xu_wb2)
    Wd_au_ps, Wd_cu_ps = solve_procrustes(Xa_wb1, Xu_wb1[p_d1]), solve_procrustes(Xc_wb2, Xu_wb2[p_d2])
    Wd_au_r, Wd_cu_r = solve_ridge(Xa_wb1, Xu_wb1, 1e-2), solve_ridge(Xc_wb2, Xu_wb2, 1e-2)
    log(f"[Pin 2 ready] A<->U={Ha_wb1.shape[0]:,} | C<->U={Hc_wb2.shape[0]:,} WikiText word-boundary pairs")

    # ---------------- Disjoint Names & Same-Entity 4-Peripheral Worlds ----------------
    rng = random.Random(9090)
    taken: set[str] = set()
    world_names = [make_names(rng, F_Q, taken) for _ in range(N_WORLDS)]  # 16 worlds x 8 entities = 128 unique people
    desc_tr_names = make_names(rng, 240, taken)
    pool1_names = make_names(rng, N_POOL, taken)
    pool2_names = make_names(rng, N_POOL, taken)

    # Every world w has ALL 4 relations for the EXACT SAME 8 entities (100% 4-way same-entity collision!)
    world_vals = [[rng.sample(range(N_VAL), F_Q) for _ in range(4)] for _ in range(N_WORLDS)]

    def prompt_text(name: str, r: int) -> str:
        _, pre, _, suf, _ = RELATIONS[r]
        return pre + name + suf

    def tokenize_prompts(items: list[tuple[str, int]], tok):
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

    # Build per-relation datasets (each relation r in 0..3 has N_WORLDS x F_Q = 128 queries)
    def build_rel_data(r: int, tok, cands) -> dict:
        items = [(n, r) for w in range(N_WORLDS) for n in world_names[w]]
        ids, am, last, epos = tokenize_prompts(items, tok)
        rels = torch.full((N_WORLDS * F_Q,), r, dtype=torch.long, device=dev)
        vpos = torch.tensor([v for w in range(N_WORLDS) for v in world_vals[w][r]], device=dev)
        T = ids.shape[1]
        return {
            "ids": ids.view(N_WORLDS, F_Q, T), "am": am.view(N_WORLDS, F_Q, T),
            "last": last.view(N_WORLDS, F_Q), "epos": epos.view(N_WORLDS, F_Q), "rel": rels.view(N_WORLDS, F_Q),
            "y": cands[rels, vpos].view(N_WORLDS, F_Q), "cand": cands[rels].view(N_WORLDS, F_Q, N_VAL), "ypos": vpos.view(N_WORLDS, F_Q),
            "texts": [prompt_text(n, r) for (n, r) in items],
        }

    data_a = [build_rel_data(r, tok_a, cand_a) for r in range(4)]
    data_c = [build_rel_data(r, tok_c, cand_c) for r in range(4)]

    # ---------------- PIN 1: Entity Read (`u_key`) ----------------
    @torch.no_grad()
    def extract_ent_h(model, items: list[tuple[str, int]], tok, layer: int, bs: int = 256) -> torch.Tensor:
        ids_all, am_all, _, epos_all = tokenize_prompts(items, tok)
        buf = []
        for i in range(0, ids_all.shape[0], bs):
            ids, am, ep = ids_all[i : i + bs], am_all[i : i + bs], epos_all[i : i + bs]
            h = model.model(input_ids=ids, attention_mask=am, output_hidden_states=True, use_cache=False).hidden_states[layer]
            buf.append(h[torch.arange(ids.shape[0], device=dev), ep].float())
        return torch.cat(buf, 0)

    p1_items = [(n, i % 4) for i, n in enumerate(pool1_names)]
    p1_rels = torch.tensor([r for _, r in p1_items], device=dev)
    Ha_p1, Hu_p1 = extract_ent_h(m_a, p1_items, tok_a, L_key_a), extract_ent_h(m_b, p1_items, tok_b, L_key_b)
    mu_ka = torch.stack([Ha_p1[p1_rels == r].mean(0) for r in range(4)])
    mu_ku1 = torch.stack([Hu_p1[p1_rels == r].mean(0) for r in range(4)])
    Qa_p1, Qu_p1 = Ha_p1 - mu_ka[p1_rels], Hu_p1 - mu_ku1[p1_rels]
    Wk_au = solve_procrustes(Qa_p1, Qu_p1)
    pk1 = torch.randperm(Qu_p1.shape[0], device=dev, generator=torch.Generator(device=dev).manual_seed(911))
    Wk_au_s = solve_procrustes(Qa_p1, Qu_p1[pk1])

    p2_items = [(n, i % 4) for i, n in enumerate(pool2_names)]
    p2_rels = torch.tensor([r for _, r in p2_items], device=dev)
    Hu_p2, Hc_p2 = extract_ent_h(m_b, p2_items, tok_b, L_key_b), extract_ent_h(m_c, p2_items, tok_c, L_key_c)
    mu_ku2 = torch.stack([Hu_p2[p2_rels == r].mean(0) for r in range(4)])
    mu_kc = torch.stack([Hc_p2[p2_rels == r].mean(0) for r in range(4)])
    Qu_p2, Qc_p2 = Hu_p2 - mu_ku2[p2_rels], Hc_p2 - mu_kc[p2_rels]
    Wk_uc = solve_procrustes(Qu_p2, Qc_p2)
    pk2 = torch.randperm(Qc_p2.shape[0], device=dev, generator=torch.Generator(device=dev).manual_seed(912))
    Wk_uc_s = solve_procrustes(Qu_p2, Qc_p2[pk2])

    Wk_trans, Wk_trans_s = Wk_au @ Wk_uc, Wk_au_s @ Wk_uc_s

    # ---------------- 5-CLASS USB-C DESCRIPTORS (3 Regimes: 1-Tmpl, 3-Tmpl, Zero-Shot 1-Sentence!) ----------------
    def fit_5way_clf(U_tr: torch.Tensor, y_tr: torch.Tensor) -> nn.Linear:
        torch.manual_seed(42)
        clf = nn.Linear(U_tr.shape[1], 5, bias=False, device=dev)
        opt = torch.optim.AdamW(clf.parameters(), lr=2e-2, weight_decay=5e-2)
        for _ in range(300):
            opt.zero_grad(set_to_none=True)
            F.cross_entropy(clf(U_tr) * 10.0, y_tr).backward()
            opt.step()
        clf.eval()
        return clf

    def eval_5way(pred: torch.Tensor, true: torch.Tensor, tag: str) -> dict:
        ov = (pred == true).float().mean().item()
        per = {f"c{c}": round((pred[true == c] == c).float().mean().item(), 4) for c in range(5)}
        log(f"==> [5-Way {tag:28s}] Overall={100*ov:5.1f}% | Off={100*per['c0']:5.1f}% City={100*per['c1']:5.1f}% Pet={100*per['c2']:5.1f}% Job={100*per['c3']:5.1f}% Food={100*per['c4']:5.1f}%")
        return {"overall": round(ov, 4), "per_class": per}

    # Build 1-template and 3-template training sets on Host A (60 examples/class = 300 total)
    tr1_texts = wiki_desc_tr[:60] + [prompt_text(n, r) for r in range(4) for n in desc_tr_names[r * 60 : (r + 1) * 60]]
    tr1_y = torch.tensor([c for c in range(5) for _ in range(60)], device=dev)

    tr3_texts = wiki_desc_tr[:60] + [
        MULTI_TRAIN_TEMPLATES[r + 1][i % 3].format(e=n)
        for r in range(4)
        for i, n in enumerate(desc_tr_names[r * 60 : (r + 1) * 60])
    ]
    tr3_y = tr1_y.clone()

    # Test set 1: Standard 5-way (128 Off + 128x4 facts = 640 queries)
    std_texts = wiki_test_off + [t for r in range(4) for t in data_c[r]["texts"]]
    std_y = torch.tensor([c for c in range(5) for _ in range(128)], device=dev)

    # Test set 2: 100% Unseen Paraphrases (80 Off + 80x4 paraphrases = 400 queries)
    flat_test_names = [n for w in world_names for n in w][:80]
    para_texts = wiki_test_off[:80] + [
        UNSEEN_PARAPHRASES[r + 1][i % 2].format(e=n) for r in range(4) for i, n in enumerate(flat_test_names)
    ]
    para_y = torch.tensor([c for c in range(5) for _ in range(80)], device=dev)

    # Encode on Host A & Host C (`last_pos` for 1-tmpl & 3-tmpl; `mean_pool` also for Zero-Shot 1-sentence!)
    Xa_tr1 = extract_last_h(m_a, tr1_texts, tok_a, L_desc_a) - mu_da
    Xa_tr3 = extract_last_h(m_a, tr3_texts, tok_a, L_desc_a) - mu_da
    Xc_std = extract_last_h(m_c, std_texts, tok_c, L_desc_c) - mu_dc
    Xc_para = extract_last_h(m_c, para_texts, tok_c, L_desc_c) - mu_dc

    # Zero-shot 1-sentence descriptors encoded on Host A (both last_pos and mean_pool!)
    zs_sents = [ZEROSHOT_DESCRIPTIONS[c] for c in range(5)]
    Xa_zs_mean = extract_mean_h(m_a, zs_sents, tok_a, L_desc_a) - mu_da
    Xc_std_mean = extract_mean_h(m_c, std_texts, tok_c, L_desc_c) - mu_dc
    Xc_para_mean = extract_mean_h(m_c, para_texts, tok_c, L_desc_c) - mu_dc

    clf1_p = fit_5way_clf(F.normalize(Xa_tr1 @ Wd_au_p, dim=-1), tr1_y)
    clf1_ps = fit_5way_clf(F.normalize(Xa_tr1 @ Wd_au_ps, dim=-1), tr1_y)
    clf3_p = fit_5way_clf(F.normalize(Xa_tr3 @ Wd_au_p, dim=-1), tr3_y)
    clf3_r = fit_5way_clf(F.normalize(Xa_tr3 @ Wd_au_r, dim=-1), tr3_y)
    clf3_ps = fit_5way_clf(F.normalize(Xa_tr3 @ Wd_au_ps, dim=-1), tr3_y)

    with torch.no_grad():
        Uc_std_p = F.normalize(Xc_std @ Wd_cu_p, dim=-1)
        Uc_std_ps = F.normalize(Xc_std @ Wd_cu_ps, dim=-1)
        Uc_std_r = F.normalize(Xc_std @ Wd_cu_r, dim=-1)
        Uc_para_p = F.normalize(Xc_para @ Wd_cu_p, dim=-1)
        Uc_para_ps = F.normalize(Xc_para @ Wd_cu_ps, dim=-1)
        Uc_para_r = F.normalize(Xc_para @ Wd_cu_r, dim=-1)

        pred_std_1tmpl = clf1_p(Uc_std_p).argmax(-1)
        pred_std_3tmpl = clf3_p(Uc_std_p).argmax(-1)
        pred_std_shuf = clf1_ps(Uc_std_ps).argmax(-1)

        # Zero-shot 1-sentence cosine similarity in Bus U (ZERO training!)
        Uz_proto_r = F.normalize(Xa_zs_mean @ Wd_au_r, dim=-1)  # (5, D)
        Uz_proto_p = F.normalize(Xa_zs_mean @ Wd_au_p, dim=-1)
        Uz_proto_ps = F.normalize(Xa_zs_mean @ Wd_au_ps, dim=-1)
        Uc_std_mr = F.normalize(Xc_std_mean @ Wd_cu_r, dim=-1)
        Uc_para_mr = F.normalize(Xc_para_mean @ Wd_cu_r, dim=-1)
        Uc_para_mp = F.normalize(Xc_para_mean @ Wd_cu_p, dim=-1)
        Uc_para_mps = F.normalize(Xc_para_mean @ Wd_cu_ps, dim=-1)

        routing = {
            "std_640q_1tmpl_proc": eval_5way(pred_std_1tmpl, std_y, "STD 1-tmpl Proc"),
            "std_640q_3tmpl_proc": eval_5way(pred_std_3tmpl, std_y, "STD 3-tmpl Proc"),
            "std_640q_3tmpl_ridge": eval_5way(clf3_r(Uc_std_r).argmax(-1), std_y, "STD 3-tmpl Ridge"),
            "std_640q_SHUFFLED": eval_5way(pred_std_shuf, std_y, "STD SHUFFLED CTRL"),
            "para_400q_1tmpl_proc": eval_5way(clf1_p(Uc_para_p).argmax(-1), para_y, "PARA 1-tmpl Proc"),
            "para_400q_3tmpl_proc": eval_5way(clf3_p(Uc_para_p).argmax(-1), para_y, "PARA 3-tmpl Proc"),
            "para_400q_3tmpl_ridge": eval_5way(clf3_r(Uc_para_r).argmax(-1), para_y, "PARA 3-tmpl Ridge"),
            "para_400q_SHUFFLED": eval_5way(clf3_ps(Uc_para_ps).argmax(-1), para_y, "PARA SHUFFLED CTRL"),
            "zeroshot_1sent_std_ridge": eval_5way((Uc_std_mr @ Uz_proto_r.T).argmax(-1), std_y, "ZEROSHOT 1-sent STD Ridge"),
            "zeroshot_1sent_para_ridge": eval_5way((Uc_para_mr @ Uz_proto_r.T).argmax(-1), para_y, "ZEROSHOT 1-sent PARA Ridge"),
            "zeroshot_1sent_para_proc": eval_5way((Uc_para_mp @ Uz_proto_p.T).argmax(-1), para_y, "ZEROSHOT 1-sent PARA Proc"),
            "zeroshot_1sent_SHUFFLED": eval_5way((Uc_para_mps @ Uz_proto_ps.T).argmax(-1), para_y, "ZEROSHOT SHUFFLED CTRL"),
        }

    # ---------------- Train 4 Independent Cartridges on Host A (`Qwen`) for the EXACT SAME Entities ----------------
    class DecoupledInjector:
        def __init__(self, model, l_read: int, l_write: int, mu_rel: torch.Tensor) -> None:
            self.mu_rel = mu_rel
            self.K = self.V = self.last = self.epos = self.rel = self.q = None
            model.model.layers[l_read - 1].register_forward_hook(self._read_hook)
            model.model.layers[l_write - 1].register_forward_hook(self._write_hook)

        def _read_hook(self, _m, _i, out):
            if self.epos is None:
                return out
            h = out[0] if isinstance(out, tuple) else out
            self.q = h[torch.arange(h.shape[0], device=h.device), self.epos].detach().float() - self.mu_rel[self.rel]
            return out

        def _write_hook(self, _m, _i, out):
            if self.V is None or self.last is None:
                return out
            h = out[0] if isinstance(out, tuple) else out
            ar = torch.arange(h.shape[0], device=h.device)
            qn = F.normalize(self.q, dim=-1).unsqueeze(1)
            kn = F.normalize(self.K.float(), dim=-1)
            attn = torch.softmax(torch.bmm(qn, kn.transpose(1, 2)) * KV_SCALE, dim=-1)
            delta = torch.bmm(attn, self.V.float()).squeeze(1)
            hl = h[ar, self.last].float()
            h2 = h.index_put((ar, self.last), (hl + delta).to(h.dtype))
            return (h2,) + tuple(out[1:]) if isinstance(out, tuple) else h2

    inj_a = DecoupledInjector(m_a, L_key_a, L_write_a, mu_ka)
    inj_c = DecoupledInjector(m_c, L_key_c, L_write_c, mu_kc)

    def last_logits(model, inj, ids, am, last, epos, rel, K=None, V=None) -> torch.Tensor:
        inj.last, inj.epos, inj.rel, inj.K, inj.V = last, epos, rel, K, V
        try:
            hs = model.model(input_ids=ids, attention_mask=am, use_cache=False).last_hidden_state
            return model.lm_head(hs[torch.arange(hs.shape[0], device=dev), last]).float()
        finally:
            inj.last = inj.epos = inj.rel = inj.K = inj.V = None

    def flat(x: torch.Tensor) -> torch.Tensor:
        return x.flatten(0, 1)

    def expand(K: torch.Tensor) -> torch.Tensor:
        G, S, D = K.shape
        return K.unsqueeze(1).expand(G, F_Q, S, D).reshape(G * F_Q, S, D)

    def accs(logits, d) -> tuple[float, float]:
        y, cand = flat(d["y"]), flat(d["cand"])
        return (
            (torch.gather(logits, 1, cand).argmax(-1) == flat(d["ypos"])).float().mean().item(),
            (logits.argmax(-1) == y).float().mean().item(),
        )

    carts_Ka, carts_Va = [], []
    for r in range(4):
        d = data_a[r]
        gen = torch.Generator(device=dev).manual_seed(300 + r)
        keys = nn.Parameter(torch.randn(N_WORLDS, N_SLOTS, D_a, device=dev, generator=gen) * 0.05)
        vals = nn.Parameter(torch.zeros(N_WORLDS, N_SLOTS, D_a, device=dev))
        opt = torch.optim.AdamW([keys, vals], lr=0.08, weight_decay=2e-2)
        ids, am, last, epos, rel, y = flat(d["ids"]), flat(d["am"]), flat(d["last"]), flat(d["epos"]), flat(d["rel"]), flat(d["y"])
        for _ in range(CART_STEPS):
            opt.zero_grad(set_to_none=True)
            Ke, Ve = expand(keys), expand(vals)
            logits = last_logits(m_a, inj_a, ids, am, last, epos, rel, Ke, Ve)
            qn = F.normalize(inj_a.q, dim=-1).unsqueeze(-1)
            max_cos = torch.bmm(F.normalize(Ke, dim=-1), qn).squeeze(-1).max(-1).values
            (F.cross_entropy(logits, y) + 0.5 * (1.0 - max_cos).mean()).backward()
            opt.step()
        with torch.no_grad():
            ra, fa = accs(last_logits(m_a, inj_a, ids, am, last, epos, rel, expand(keys), expand(vals)), d)
        log(f"  [Qwen native Cart_{r} ({RELATIONS[r][0]})] restr={100*ra:.1f}% full={100*fa:.1f}%")
        carts_Ka.append(keys.detach().clone())
        carts_Va.append(vals.detach().clone())

    # ---------------- End-to-End 5-Way Plug-and-Play Evaluation on `TinyLlama` (512 same-entity queries!) ----------------
    @torch.no_grad()
    def eval_5hub(mode: str, Wk: torch.Tensor, Wv: torch.Tensor, route_preds_all: torch.Tensor | None = None, sum_all4: bool = False) -> dict:
        K_bank = [expand(carts_Ka[r] @ Wk) for r in range(4)]  # each (128, 16, D_c)
        V_bank = [expand(carts_Va[r] @ Wv) for r in range(4)]
        K_cat = torch.cat(K_bank, dim=1)  # (128, 64, D_c) — ALL 4 cartridges active simultaneously!
        V_cat = torch.cat(V_bank, dim=1)
        rs, fs = [], []
        for r in range(4):
            d = data_c[r]
            ids, am, last, epos, rel = flat(d["ids"]), flat(d["am"]), flat(d["last"]), flat(d["epos"]), flat(d["rel"])
            if mode == "base":
                logits = last_logits(m_c, inj_c, ids, am, last, epos, rel, None, None)
            elif sum_all4:
                logits = last_logits(m_c, inj_c, ids, am, last, epos, rel, K_cat, V_cat)
            elif route_preds_all is None:
                logits = last_logits(m_c, inj_c, ids, am, last, epos, rel, K_bank[r], V_bank[r])
            else:
                preds_r = route_preds_all[128 + r * 128 : 128 + (r + 1) * 128]  # in {0..4}
                K_sel = torch.zeros_like(K_bank[0])
                V_sel = torch.zeros_like(V_bank[0])
                for c in range(1, 5):
                    m_c_mask = (preds_r == c).view(-1, 1, 1)
                    K_sel = torch.where(m_c_mask, K_bank[c - 1], K_sel)
                    V_sel = torch.where(m_c_mask, V_bank[c - 1], V_sel)
                logits = last_logits(m_c, inj_c, ids, am, last, epos, rel, K_sel, V_sel)
            rr, ff = accs(logits, d)
            rs.append(rr)
            fs.append(ff)
        r_m, f_m = sum(rs) / 4.0, sum(fs) / 4.0
        ci = 1.96 * math.sqrt(max(r_m * (1 - r_m), 1e-9) / 512.0)
        log(f"==> [5-Hub {mode:30s}] restr={100*r_m:5.1f}% +- {100*ci:.1f} | FULL-VOCAB={100*f_m:5.1f}%")
        return {"restricted": round(r_m, 4), "full_vocab": round(f_m, 4), "ci95": round(ci, 4)}

    arms = {
        "TinyLlama_Base": eval_5hub("base", Wk_trans, Wv_trans),
        "NoDescriptor_SumAll4_Collision": eval_5hub("No-Descriptor SumAll4 (4-way!)", Wk_trans, Wv_trans, sum_all4=True),
        "USBC_5Hub_PlugAndPlay_1tmpl": eval_5hub("USB-C 5-Hub Plug&Play (1-tmpl)", Wk_trans, Wv_trans, route_preds_all=pred_std_1tmpl),
        "USBC_5Hub_PlugAndPlay_3tmpl": eval_5hub("USB-C 5-Hub Plug&Play (3-tmpl)", Wk_trans, Wv_trans, route_preds_all=pred_std_3tmpl),
        "USBC_5Hub_OracleRouter": eval_5hub("Oracle 5-Way Router", Wk_trans, Wv_trans),
        "CTRL_Shuffled_5Hub": eval_5hub("CTRL SHUFFLED-PAIRS 5-Hub", Wk_trans_s, Wv_trans_s, route_preds_all=pred_std_shuf),
    }

    summary = {
        "run": "w2w_usbc_5hub_v16",
        "models": {"author_A": model_a, "bus_U": model_b, "target_C": model_c},
        "routing_5way": routing,
        "arms_512_same_entity_facts": arms,
        "wall_s": round(time.time() - t_start, 1),
    }
    save_json(f"{run_dir}/summary.json", summary)
    vol.commit()
    log("DONE 5-Peripheral Neural USB-C Hub v16.")
    return summary


@app.local_entrypoint()
def main(spawn: bool = False) -> None:
    if spawn:
        fc = run.spawn()
        print(f"Spawned 5-Hub Neural USB-C v16 function call: {fc.object_id}")
    else:
        print(json.dumps(run.remote(), indent=2))
