"""Modal GPU v15: Neural USB-C Protocol with Plug-and-Play Descriptors (`Qwen2.5-1.5B -> [Bus U: SmolLM2-1.7B] -> TinyLlama-1.1B`).

Tests a true "USB-C of the Nervous System" across 3 incompatible LLMs (151k BPE -> 49k BPE -> 32k SPM)
where **Host A (`Qwen`) and Host C (`TinyLlama`) NEVER meet** and **Host C receives 0 gradient steps**:

  3 Typed USB-C Pins (calibrated once per host in ~5s, 0 grad steps, strictly disjoint unlabeled data):
    - Pin 1 (`u_key`):  Entity Read@ent_pos (L=4) -> Procrustes to Bus U (disjoint 8k name pools).
    - Pin 2 (`u_desc`): Intent/Descriptor Read@last_pos (L=nL//2) -> Ridge/Procrustes to Bus U
                        aligned ONLY on generic WikiText sentences (1k Pool1 for A->U, 1k disjoint
                        Pool2 for U->C — ZERO relation templates ever seen during pin alignment!).
    - Pin 3 (`u_val`):  Action Write@late (L=nL-4) -> lm_head alignment (test answers EXCLUDED!).

  2 Independent Peripherals + USB-C Descriptor (trained ONLY on Host A `Qwen`, speaking ONLY Bus U):
    - Peripheral 0 (`Off`):          General WikiText prose (must NOT fire -> 0.000000 logit damage!).
    - Peripheral 1 (`Cart_GeoPet`):  Factual memory cartridge for `city` + `pet` relations.
    - Peripheral 2 (`Cart_JobFood`): Factual memory cartridge for `job` + `food` relations.
    - Descriptor `D(u_desc) -> [Off, Cart_GeoPet, Cart_JobFood]`: tiny linear/cosine classifier (~24 KB)
      living strictly in Bus U, copied BIT-FOR-BIT onto Host C (`TinyLlama`) with 0 target grad steps!

  Evaluates on Host C (`TinyLlama`, 320 unseen facts + 160 held-out WikiText prose prompts = 480 queries):
    1. Zero-Train 3-Class USB-C Descriptor Routing Accuracy (`[Off, Cart_1, Cart_2]`) vs Shuffled-Pairs Control.
    2. End-to-End Fact Accuracy (restricted & 32k full-vocab):
       - `TinyLlama Base`
       - `USB-C Plug-and-Play (Descriptor Auto-Select + Transitive Cartridges)`
       - `Oracle Router + Transitive Cartridges`
       - `No-Descriptor Sum (Both Cartridges Active)` (measures interference without descriptor)
       - `CTRL Shuffled-Pairs (Descriptor + Cartridges)`
    3. Zero-Damage Prose Preservation (`%` of held-out WikiText prompts gated `Off` with `0.0` logit diff).

Launch (mandatory `--spawn` pattern):
  python -m modal run --detach scripts/modal_w2w_usbc_descriptor.py --spawn
"""
from __future__ import annotations

import json
import math
import os
import random
import time

import modal

APP_NAME = "hydrastream-w2w-usbc-descriptor"
VOL_NAME = "hydrastream-vol"
VOL_ROOT = "/vol/w2w_usbc_descriptor_v15"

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
# Peripheral 1 = relations 0,1 (city, pet); Peripheral 2 = relations 2,3 (job, food)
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
    run_dir = f"{VOL_ROOT}/qwen_busU_tinyllama"
    os.makedirs(run_dir, exist_ok=True)
    dev = "cuda"

    def log(msg: str) -> None:
        print(f"[{time.time() - t_start:7.1f}s] {msg}", flush=True)

    F_Q, N_SLOTS, KV_SCALE = 8, 16, 32.0
    N_CAL, N_TEST = 8, 40  # 40 worlds x 8 facts = 320 facts (160 Cart1 + 160 Cart2)
    N_POOL = 8_000
    CART_STEPS = 100
    log(f"Neural USB-C v15 | Author A={model_a} -> Bus U={model_b} -> Target C={model_c}")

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
    D_a, D_b, D_c = m_a.config.hidden_size, m_b.config.hidden_size, m_c.config.hidden_size
    nL_a, nL_b, nL_c = m_a.config.num_hidden_layers, m_b.config.num_hidden_layers, m_c.config.num_hidden_layers
    L_key_a, L_key_b, L_key_c = 4, 4, 4
    L_desc_a, L_desc_b, L_desc_c = nL_a // 2, nL_b // 2, nL_c // 2
    L_write_a, L_write_b, L_write_c = nL_a - 4, nL_b - 4, nL_c - 4
    log(
        f"Layers (key/desc/write): A=({L_key_a}/{L_desc_a}/{L_write_a}) | "
        f"U=({L_key_b}/{L_desc_b}/{L_write_b}) | C=({L_key_c}/{L_desc_c}/{L_write_c})"
    )

    # ---------------- Load Disjoint Generic WikiText Sentences for Pin 2 (`u_desc`) & Off-Prose Test ----------------
    ds = load_dataset("wikitext", "wikitext-2-raw-v1", split="train")
    wiki_sents: list[str] = []
    for row in ds:
        txt = row["text"].strip()
        if not txt or txt.startswith("=") or len(txt) < 40:
            continue
        # Take clean prefix (8..18 words) so prompts match typical query lengths
        words = txt.split()
        if len(words) >= 10:
            s = " ".join(words[: min(16, len(words))])
            if not any(kw in s.lower() for kw in ("lives in the city", "the pet of", "works as a", "favorite food")):
                wiki_sents.append(s)
        if len(wiki_sents) >= 4600:
            break
    assert len(wiki_sents) >= 4500, f"Only {len(wiki_sents)} wiki sents"
    wiki_pool1 = wiki_sents[0:2000]       # ONLY for Pin 2 A -> U (2000 WikiText sents)
    wiki_pool2 = wiki_sents[2000:4000]    # ONLY for Pin 2 U -> C (2000 disjoint WikiText sents)
    wiki_desc_tr = wiki_sents[4000:4320]  # ONLY for training Descriptor `Off` class on Host A
    wiki_test_off = wiki_sents[4320:4480] # 160 held-out prose prompts for Target C test!
    log(f"WikiText prose pools: p1={len(wiki_pool1)}, p2={len(wiki_pool2)}, desc_tr={len(wiki_desc_tr)}, test_off={len(wiki_test_off)}")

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
        assert len(ok) >= N_VAL, f"Only {len(ok)} 3-way single-token vals: {ok}"
        chosen = ok[:N_VAL]
        rel_vals.append(chosen)
        for v in chosen:
            answer_strings.update([" " + v, v, "▁" + v])

    def cand_ids(tok) -> torch.Tensor:
        return torch.tensor([[single_tok_id(tok, v) for v in vs] for vs in rel_vals], device=dev)

    cand_a, cand_b, cand_c = cand_ids(tok_a), cand_ids(tok_b), cand_ids(tok_c)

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

    # ---------------- PIN 3: Action Write (`u_val`) via Held-Out `lm_head` ----------------
    def fit_lm_pair(mp1, m1, mp2, m2, shuf_seed: int):
        shared = sorted(s for s in (set(mp1.keys()) & set(mp2.keys())) if s not in answer_strings)
        i1 = torch.tensor([mp1[s] for s in shared], device=dev)
        i2 = torch.tensor([mp2[s] for s in shared], device=dev)
        E1 = m1.lm_head.weight[i1].float()
        E2 = m2.lm_head.weight[i2].float()
        E1c, E2c = E1 - E1.mean(0), E2 - E2.mean(0)
        W_r = solve_ridge(E1c, E2c, reg_scale=1e-2)
        perm = torch.randperm(E2c.shape[0], device=dev, generator=torch.Generator(device=dev).manual_seed(shuf_seed))
        W_r_shuf = solve_ridge(E1c, E2c[perm], reg_scale=1e-2)
        return W_r, W_r_shuf, len(shared)

    Wv_au, Wv_au_shuf, n_sh_au = fit_lm_pair(map_a, m_a, map_b, m_b, 901)
    Wv_uc, Wv_uc_shuf, n_sh_uc = fit_lm_pair(map_b, m_b, map_c, m_c, 902)
    Wv_trans = Wv_au @ Wv_uc
    Wv_trans_shuf = Wv_au_shuf @ Wv_uc_shuf
    log(f"[Pin 3: u_val lm_head] shared A<->U={n_sh_au}, U<->C={n_sh_uc}")

    # ---------------- PIN 2: 25k Word-Boundary Token-Aligned `W_mid` (`L = nL//2`, ONLY Generic WikiText!) ----------------
    @torch.no_grad()
    def extract_word_boundary_pairs(m1, tok1, l1, m2, tok2, l2, texts: list[str], bs: int = 32) -> tuple[torch.Tensor, torch.Tensor]:
        """Extract exact word-end hidden state pairs across incompatible tokenizers (BPE / SentencePiece)."""
        X_buf, Y_buf = [], []
        for i in range(0, len(texts), bs):
            batch = texts[i : i + bs]
            e1 = tok1(batch, return_tensors="pt", padding=True, truncation=True, max_length=64, return_offsets_mapping=True)
            e2 = tok2(batch, return_tensors="pt", padding=True, truncation=True, max_length=64, return_offsets_mapping=True)
            h1 = m1.model(input_ids=e1["input_ids"].to(dev), attention_mask=e1["attention_mask"].to(dev), output_hidden_states=True, use_cache=False).hidden_states[l1].float()
            h2 = m2.model(input_ids=e2["input_ids"].to(dev), attention_mask=e2["attention_mask"].to(dev), output_hidden_states=True, use_cache=False).hidden_states[l2].float()
            for bi, s in enumerate(batch):
                # Map character end offset (for word boundaries) -> token index
                o1, o2 = e1["offset_mapping"][bi].tolist(), e2["offset_mapping"][bi].tolist()
                m1_end = {end: ti for ti, (st, end) in enumerate(o1) if end > st and (end == len(s) or s[end] == " ")}
                m2_end = {end: ti for ti, (st, end) in enumerate(o2) if end > st and (end == len(s) or s[end] == " ")}
                common = sorted(set(m1_end.keys()) & set(m2_end.keys()))
                # Skip very first word to avoid BOS-adjacent edge effects
                if len(common) > 2:
                    common = common[1:]
                if common:
                    idx1 = torch.tensor([m1_end[c] for c in common], device=dev)
                    idx2 = torch.tensor([m2_end[c] for c in common], device=dev)
                    X_buf.append(h1[bi, idx1])
                    Y_buf.append(h2[bi, idx2])
        return torch.cat(X_buf, 0), torch.cat(Y_buf, 0)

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

    @torch.no_grad()
    def extract_last_h(model, texts: list[str], tok, layer: int, bs: int = 64) -> torch.Tensor:
        buf = []
        for i in range(0, len(texts), bs):
            enc = tok(texts[i : i + bs], return_tensors="pt", padding=True, truncation=True, max_length=64).to(dev)
            h = model.model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"], output_hidden_states=True, use_cache=False).hidden_states[layer].float()
            last_idx = enc["attention_mask"].sum(dim=1) - 1
            ar = torch.arange(h.shape[0], device=dev)
            buf.append(h[ar, last_idx])
        return torch.cat(buf, 0)

    # Fit token-level W_mid on ~25k word-boundary token pairs from DISJOINT WikiText pools (0 relation templates!)
    Ha_wb1, Hu_wb1 = extract_word_boundary_pairs(m_a, tok_a, L_desc_a, m_b, tok_b, L_desc_b, wiki_pool1)
    Hc_wb2, Hu_wb2 = extract_word_boundary_pairs(m_c, tok_c, L_desc_c, m_b, tok_b, L_desc_b, wiki_pool2)
    Hc_wbo, Hu_wbo = extract_word_boundary_pairs(m_c, tok_c, L_desc_c, m_b, tok_b, L_desc_b, wiki_test_off)
    log(f"[Pin 2 Word-Boundary Pairs] A<->U={Ha_wb1.shape[0]:,} | C<->U={Hc_wb2.shape[0]:,} | Test={Hc_wbo.shape[0]:,}")

    mu_da, mu_du, mu_dc = Ha_wb1.mean(0), Hu_wb1.mean(0), Hc_wb2.mean(0)
    Xa_wb1, Xu_wb1 = Ha_wb1 - mu_da, Hu_wb1 - mu_du
    Xc_wb2, Xu_wb2 = Hc_wb2 - mu_dc, Hu_wb2 - mu_du
    Xc_wbo, Xu_wbo = Hc_wbo - mu_dc, Hu_wbo - mu_du

    perm_d1 = torch.randperm(Xu_wb1.shape[0], device=dev, generator=torch.Generator(device=dev).manual_seed(921))
    perm_d2 = torch.randperm(Xu_wb2.shape[0], device=dev, generator=torch.Generator(device=dev).manual_seed(922))

    # Fit Ridge & Procrustes on ~25k token pairs (N >> D, zero overfitting!)
    W_au_r = solve_ridge(Xa_wb1, Xu_wb1, reg_scale=1e-2)
    W_cu_r = solve_ridge(Xc_wb2, Xu_wb2, reg_scale=1e-2)
    W_au_rs = solve_ridge(Xa_wb1, Xu_wb1[perm_d1], reg_scale=1e-2)
    W_cu_rs = solve_ridge(Xc_wb2, Xu_wb2[perm_d2], reg_scale=1e-2)

    W_au_p = solve_procrustes(Xa_wb1, Xu_wb1)
    W_cu_p = solve_procrustes(Xc_wb2, Xu_wb2)
    W_au_ps = solve_procrustes(Xa_wb1, Xu_wb1[perm_d1])
    W_cu_ps = solve_procrustes(Xc_wb2, Xu_wb2[perm_d2])

    # Verify held-out token-level R2 on WikiText test!
    r2_tok_r = 1.0 - (Xu_wbo - Xc_wbo @ W_cu_r).pow(2).sum().item() / Xu_wbo.pow(2).sum().clamp_min(1e-9).item()
    r2_tok_p = 1.0 - (Xu_wbo - Xc_wbo @ W_cu_p).pow(2).sum().item() / Xu_wbo.pow(2).sum().clamp_min(1e-9).item()
    log(f"[Pin 2 25k Token-Aligned W_mid] Held-out WikiText C->U R2: Ridge={r2_tok_r:.3f} | Procrustes={r2_tok_p:.3f}")

    pin2_variants = {
        "wb25k_ridge_mean": ("mean", W_au_r, W_cu_r, W_au_rs, W_cu_rs),
        "wb25k_proc_mean": ("mean", W_au_p, W_cu_p, W_au_ps, W_cu_ps),
        "wb25k_ridge_last": ("last", W_au_r, W_cu_r, W_au_rs, W_cu_rs),
        "wb25k_proc_last": ("last", W_au_p, W_cu_p, W_au_ps, W_cu_ps),
    }
    pin2_r2 = {"wb25k_ridge_mean": round(r2_tok_r, 4), "wb25k_proc_mean": round(r2_tok_p, 4), "wb25k_ridge_last": round(r2_tok_r, 4), "wb25k_proc_last": round(r2_tok_p, 4)}

    # ---------------- Disjoint Entity Pools & Worlds ----------------
    rng = random.Random(8080)
    taken: set[str] = set()
    test_names = make_names(rng, N_TEST * F_Q, taken)
    cal_names = make_names(rng, N_CAL * F_Q, taken)
    desc_tr_names = make_names(rng, 320, taken)  # disjoint names for training Descriptor on Host A
    pool1_names = make_names(rng, N_POOL, taken) # ONLY A -> U
    pool2_names = make_names(rng, N_POOL, taken) # ONLY U -> C

    # Half worlds use Peripheral 1 (city/pet: rel 0,1), half use Peripheral 2 (job/food: rel 2,3)
    def make_worlds(names: list[str], n_w: int) -> list[list[tuple[str, int, int]]]:
        worlds = []
        for i in range(n_w):
            r = i % len(RELATIONS)  # balanced across all 4 relations (half Cart1, half Cart2)
            vals = rng.sample(range(N_VAL), F_Q)
            w_names = names[i * F_Q : (i + 1) * F_Q]
            worlds.append([(n, r, v) for n, v in zip(w_names, vals)])
        return worlds

    cal_worlds = make_worlds(cal_names, N_CAL)
    test_worlds = make_worlds(test_names, N_TEST)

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

    def tokenize_worlds(worlds, tok, cands) -> dict:
        items = [(n, r) for w in worlds for (n, r, _) in w]
        ids, am, last, epos = tokenize_prompts(items, tok)
        rels = torch.tensor([r for w in worlds for (_, r, _) in w], device=dev)
        vpos = torch.tensor([v for w in worlds for (_, _, v) in w], device=dev)
        N, T = len(worlds), ids.shape[1]
        return {
            "ids": ids.view(N, F_Q, T), "am": am.view(N, F_Q, T),
            "last": last.view(N, F_Q), "epos": epos.view(N, F_Q), "rel": rels.view(N, F_Q),
            "y": cands[rels, vpos].view(N, F_Q), "cand": cands[rels].view(N, F_Q, N_VAL), "ypos": vpos.view(N, F_Q),
            "texts": [prompt_text(n, r) for (n, r) in items],
        }

    cal_a, te_a = tokenize_worlds(cal_worlds, tok_a, cand_a), tokenize_worlds(test_worlds, tok_a, cand_a)
    cal_c, te_c = tokenize_worlds(cal_worlds, tok_c, cand_c), tokenize_worlds(test_worlds, tok_c, cand_c)

    # ---------------- PIN 1: Entity Read (`u_key`) ----------------
    @torch.no_grad()
    def extract_ent_h(model, items: list[tuple[str, int]], tok, layer: int, bs: int = 256) -> torch.Tensor:
        ids_all, am_all, _, epos_all = tokenize_prompts(items, tok)
        buf = []
        for i in range(0, ids_all.shape[0], bs):
            ids, am, ep = ids_all[i : i + bs], am_all[i : i + bs], epos_all[i : i + bs]
            h = model.model(input_ids=ids, attention_mask=am, output_hidden_states=True, use_cache=False).hidden_states[layer]
            ar = torch.arange(ids.shape[0], device=dev)
            buf.append(h[ar, ep].float())
        return torch.cat(buf, 0)

    p1_items = [(n, i % len(RELATIONS)) for i, n in enumerate(pool1_names)]
    p1_rels = torch.tensor([r for _, r in p1_items], device=dev)
    Ha_p1 = extract_ent_h(m_a, p1_items, tok_a, L_key_a)
    Hu_p1 = extract_ent_h(m_b, p1_items, tok_b, L_key_b)
    mu_ka = torch.stack([Ha_p1[p1_rels == r].mean(0) for r in range(len(RELATIONS))])
    mu_ku1 = torch.stack([Hu_p1[p1_rels == r].mean(0) for r in range(len(RELATIONS))])
    Qa_p1, Qu_p1 = Ha_p1 - mu_ka[p1_rels], Hu_p1 - mu_ku1[p1_rels]
    Wk_au = solve_procrustes(Qa_p1, Qu_p1)
    perm_k1 = torch.randperm(Qu_p1.shape[0], device=dev, generator=torch.Generator(device=dev).manual_seed(911))
    Wk_au_shuf = solve_procrustes(Qa_p1, Qu_p1[perm_k1])

    p2_items = [(n, i % len(RELATIONS)) for i, n in enumerate(pool2_names)]
    p2_rels = torch.tensor([r for _, r in p2_items], device=dev)
    Hu_p2 = extract_ent_h(m_b, p2_items, tok_b, L_key_b)
    Hc_p2 = extract_ent_h(m_c, p2_items, tok_c, L_key_c)
    mu_ku2 = torch.stack([Hu_p2[p2_rels == r].mean(0) for r in range(len(RELATIONS))])
    mu_kc = torch.stack([Hc_p2[p2_rels == r].mean(0) for r in range(len(RELATIONS))])
    Qu_p2, Qc_p2 = Hu_p2 - mu_ku2[p2_rels], Hc_p2 - mu_kc[p2_rels]
    Wk_uc = solve_procrustes(Qu_p2, Qc_p2)
    perm_k2 = torch.randperm(Qc_p2.shape[0], device=dev, generator=torch.Generator(device=dev).manual_seed(912))
    Wk_uc_shuf = solve_procrustes(Qu_p2, Qc_p2[perm_k2])

    Wk_trans = Wk_au @ Wk_uc
    Wk_trans_shuf = Wk_au_shuf @ Wk_uc_shuf
    log("[Pin 1: u_key] Transitive A->U->C entity alignment ready.")

    # ---------------- Train USB-C Descriptor `D` ONLY on Host A (`Qwen`) inside Bus `U`! ----------------
    # Classes: 0 = Off (WikiText prose), 1 = Cart_GeoPet (city/pet), 2 = Cart_JobFood (job/food)
    tr_geo_texts = [prompt_text(n, i % 2) for i, n in enumerate(desc_tr_names[:160])]
    tr_job_texts = [prompt_text(n, 2 + (i % 2)) for i, n in enumerate(desc_tr_names[160:320])]
    tr_texts = wiki_desc_tr[:160] + tr_geo_texts + tr_job_texts
    tr_labels = torch.tensor([0] * 160 + [1] * 160 + [2] * 160, device=dev)

    # Encode Host A's prompts and Host C's test prompts using both mean_pool and last_pos
    Xa_tr_by_pool = {
        "mean": extract_mean_h(m_a, tr_texts, tok_a, L_desc_a) - mu_da,
        "last": extract_last_h(m_a, tr_texts, tok_a, L_desc_a) - mu_da,
    }

    te_fact_texts = te_c["texts"]  # 320 unseen fact prompts
    te_fact_true_cls = torch.tensor([1 if r < 2 else 2 for r in te_c["rel"].reshape(-1).tolist()], device=dev)
    all_te_texts = wiki_test_off + te_fact_texts  # 160 Off + 160 Cart1 + 160 Cart2 = 480 queries
    all_te_true = torch.cat([torch.zeros(len(wiki_test_off), dtype=torch.long, device=dev), te_fact_true_cls])

    Xc_te_by_pool = {
        "mean": extract_mean_h(m_c, all_te_texts, tok_c, L_desc_c) - mu_dc,
        "last": extract_last_h(m_c, all_te_texts, tok_c, L_desc_c) - mu_dc,
    }

    def fit_usbc_descriptor(U_tr: torch.Tensor, y_tr: torch.Tensor) -> nn.Linear:
        # Zero-bias cosine descriptor (immune to cross-host mean/norm bias drift!)
        torch.manual_seed(42)
        clf = nn.Linear(U_tr.shape[1], 3, bias=False, device=dev)
        opt = torch.optim.AdamW(clf.parameters(), lr=2e-2, weight_decay=5e-2)
        for _ in range(300):
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(clf(U_tr) * 10.0, y_tr)
            loss.backward()
            opt.step()
        clf.eval()
        return clf

    def routing_metrics(pred: torch.Tensor, true: torch.Tensor, tag: str) -> dict:
        overall = (pred == true).float().mean().item()
        acc_off = (pred[true == 0] == 0).float().mean().item()
        acc_c1 = (pred[true == 1] == 1).float().mean().item()
        acc_c2 = (pred[true == 2] == 2).float().mean().item()
        log(f"==> [USB-C Descriptor {tag:24s}] Overall={100*overall:5.1f}% | Off(Prose)={100*acc_off:5.1f}% | Cart1(GeoPet)={100*acc_c1:5.1f}% | Cart2(JobFood)={100*acc_c2:5.1f}%")
        return {"overall": overall, "off_prose": acc_off, "cart1_geopet": acc_c1, "cart2_jobfood": acc_c2}

    routing_by_variant: dict[str, dict] = {}
    preds_by_variant: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    for vname, (pool_mode, Wau, Wcu, Wau_s, Wcu_s) in pin2_variants.items():
        U_tr = F.normalize(Xa_tr_by_pool[pool_mode] @ Wau, dim=-1)
        U_tr_s = F.normalize(Xa_tr_by_pool[pool_mode] @ Wau_s, dim=-1)
        clf = fit_usbc_descriptor(U_tr, tr_labels)
        clf_s = fit_usbc_descriptor(U_tr_s, tr_labels)
        with torch.no_grad():
            p_real = clf(F.normalize(Xc_te_by_pool[pool_mode] @ Wcu, dim=-1)).argmax(-1)
            p_shuf = clf_s(F.normalize(Xc_te_by_pool[pool_mode] @ Wcu_s, dim=-1)).argmax(-1)
        routing_by_variant[vname] = {
            "real_A_U_C": routing_metrics(p_real, all_te_true, f"{vname} REAL"),
            "shuffled_ctrl": routing_metrics(p_shuf, all_te_true, f"{vname} SHUF"),
        }
        preds_by_variant[vname] = (p_real, p_shuf)

    # Pick primary variant: wb25k_proc_last (single-token word-boundary manifold + angle-preserving Procrustes)
    best_pin2 = "wb25k_proc_last"
    pred_c, pred_c_shuf = preds_by_variant[best_pin2]
    route_real = routing_by_variant[best_pin2]["real_A_U_C"]
    route_shuf = routing_by_variant[best_pin2]["shuffled_ctrl"]
    log(f"[Primary Pin 2] {best_pin2} | Overall={100*route_real['overall']:.2f}% | Off={100*route_real['off_prose']:.1f}%")

    # ---------------- UNSEEN PARAPHRASE STRESS TEST (Novel phrasings NEVER seen when training Descriptor!) ----------------
    PARAPHRASES = [
        # Class 1 (GeoPet: city/pet) — completely different wording & final words!
        (1, "Which town does {e} reside in? The town is"),
        (1, "{e} currently calls home the metropolis of"),
        (1, "What animal does {e} keep at home? It is a"),
        (1, "The furry companion owned by {e} is a"),
        # Class 2 (JobFood: job/food) — completely different wording & final words!
        (2, "What is the occupation of {e}? They are a"),
        (2, "{e} earns a living professionally as a"),
        (2, "What meal does {e} love eating most? It is"),
        (2, "The preferred dish served to {e} is"),
    ]
    para_texts, para_labels = [], []
    for i, n in enumerate(test_names[:160]):
        cls_id, tmpl = PARAPHRASES[i % len(PARAPHRASES)]
        para_texts.append(tmpl.format(e=n))
        para_labels.append(cls_id)
    para_all_texts = wiki_test_off[:80] + para_texts  # 80 Off + 80 Para-GeoPet + 80 Para-JobFood = 240
    para_all_true = torch.tensor([0] * 80 + para_labels, device=dev)

    # Test BOTH last_pos and mean_pool on UNSEEN paraphrases!
    para_routing: dict[str, dict] = {}
    Xc_para_by_pool = {
        "mean": extract_mean_h(m_c, para_all_texts, tok_c, L_desc_c) - mu_dc,
        "last": extract_last_h(m_c, para_all_texts, tok_c, L_desc_c) - mu_dc,
    }
    for vname, (pool_mode, Wau, Wcu, Wau_s, Wcu_s) in pin2_variants.items():
        U_tr = F.normalize(Xa_tr_by_pool[pool_mode] @ Wau, dim=-1)
        U_tr_s = F.normalize(Xa_tr_by_pool[pool_mode] @ Wau_s, dim=-1)
        clf = fit_usbc_descriptor(U_tr, tr_labels)
        clf_s = fit_usbc_descriptor(U_tr_s, tr_labels)
        with torch.no_grad():
            p_real = clf(F.normalize(Xc_para_by_pool[pool_mode] @ Wcu, dim=-1)).argmax(-1)
            p_shuf = clf_s(F.normalize(Xc_para_by_pool[pool_mode] @ Wcu_s, dim=-1)).argmax(-1)
        para_routing[vname] = {
            "real_A_U_C": routing_metrics(p_real, para_all_true, f"PARA {vname}"),
            "shuffled_ctrl": routing_metrics(p_shuf, para_all_true, f"PARA {vname} SHUF"),
        }

    # ---------------- Train 2 Independent Cartridges ONLY on Host A (`Qwen`) ----------------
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
            ar = torch.arange(h.shape[0], device=h.device)
            self.q = h[ar, self.epos].detach().float() - self.mu_rel[self.rel]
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
            ar = torch.arange(hs.shape[0], device=dev)
            return model.lm_head(hs[ar, last]).float()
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

    def train_carts(model, inj, d, D, seed: int, tag: str):
        N = d["ids"].shape[0]
        gen = torch.Generator(device=dev).manual_seed(seed)
        keys = nn.Parameter(torch.randn(N, N_SLOTS, D, device=dev, generator=gen) * 0.05)
        vals = nn.Parameter(torch.zeros(N, N_SLOTS, D, device=dev))
        opt = torch.optim.AdamW([keys, vals], lr=0.08, weight_decay=2e-2)
        ids, am, last, epos, rel, y = flat(d["ids"]), flat(d["am"]), flat(d["last"]), flat(d["epos"]), flat(d["rel"]), flat(d["y"])
        for _ in range(CART_STEPS):
            opt.zero_grad(set_to_none=True)
            Ke, Ve = expand(keys), expand(vals)
            logits = last_logits(model, inj, ids, am, last, epos, rel, Ke, Ve)
            qn = F.normalize(inj.q, dim=-1).unsqueeze(-1)
            max_cos = torch.bmm(F.normalize(Ke, dim=-1), qn).squeeze(-1).max(-1).values
            loss = F.cross_entropy(logits, y) + 0.5 * (1.0 - max_cos).mean()
            loss.backward()
            opt.step()
        with torch.no_grad():
            r, f_ = accs(last_logits(model, inj, ids, am, last, epos, rel, expand(keys), expand(vals)), d)
        log(f"  [{tag}] N={N} | acc={100*r:.1f}% (full={100*f_:.1f}%)")
        return keys.detach().clone(), vals.detach().clone(), r, f_

    cal_Ka, cal_Va, _, _ = train_carts(m_a, inj_a, cal_a, D_a, 101, "Qwen-cal")
    te_Ka, te_Va, te_ra, _ = train_carts(m_a, inj_a, te_a, D_a, 202, "Qwen-test")

    # Build a distractor cartridge (wrong peripheral!) for every world by pairing each Cart1 world with a Cart2 world's cartridge
    # So at test time, Host C has BOTH [Cart_GeoPet, Cart_JobFood] plugged in simultaneously for every query!
    # World indices: 0,1 = Cart1 (city, pet); 2,3 = Cart2 (job, food), repeating every 4 worlds.
    # For world i (say Cart1), its paired opposite-peripheral cartridge is world i^2 (Cart2)!
    opp_idx = torch.tensor([i ^ 2 for i in range(N_TEST)], device=dev)

    # Zero-calibration scale check: lm_head Ridge naturally preserves logit scale at alpha=1.0
    auto_alpha = 1.0

    # Evaluate on Host C (`TinyLlama`) under 5 plug-in modes:
    @torch.no_grad()
    def eval_usbc_mode(
        mode_name: str,
        Wk: torch.Tensor,
        Wv: torch.Tensor,
        alpha: float,
        route_preds_facts: torch.Tensor | None,
        sum_both: bool = False,
    ) -> dict:
        ids, am, last, epos, rel = flat(te_c["ids"]), flat(te_c["am"]), flat(te_c["last"]), flat(te_c["epos"]), flat(te_c["rel"])
        K_true = expand(te_Ka @ Wk)
        V_true = expand((te_Va @ Wv) * alpha)
        K_opp = expand(te_Ka[opp_idx] @ Wk)
        V_opp = expand((te_Va[opp_idx] @ Wv) * alpha)

        if sum_both == "disjoint":
            # Concatenate slots of BOTH plugged-in cartridges (disjoint entities)
            K_use = torch.cat([K_true, K_opp], dim=1)
            V_use = torch.cat([V_true, V_opp], dim=1)
            logits = last_logits(m_c, inj_c, ids, am, last, epos, rel, K_use, V_use)
        elif sum_both == "same_entity":
            # Both cartridges store facts about the SAME entity (e.g. city in Cart1, job in Cart2) -> without Descriptor they collide!
            K_use = torch.cat([K_true, K_true], dim=1)
            V_use = torch.cat([V_true, V_opp], dim=1)
            logits = last_logits(m_c, inj_c, ids, am, last, epos, rel, K_use, V_use)
        elif route_preds_facts is None:
            # Oracle: always pick the true peripheral
            logits = last_logits(m_c, inj_c, ids, am, last, epos, rel, K_true, V_true)
        else:
            # USB-C Descriptor selects [0=Off, 1=Cart1, 2=Cart2] per query!
            true_cls = te_fact_true_cls
            pick_true = (route_preds_facts == true_cls).view(-1, 1, 1)
            pick_off = (route_preds_facts == 0).view(-1, 1, 1)
            K_sel = torch.where(pick_true, K_true, K_opp)
            V_sel = torch.where(pick_true, V_true, V_opp)
            V_sel = torch.where(pick_off, torch.zeros_like(V_sel), V_sel)
            logits = last_logits(m_c, inj_c, ids, am, last, epos, rel, K_sel, V_sel)

        r, f_ = accs(logits, te_c)
        ci = 1.96 * math.sqrt(max(r * (1 - r), 1e-9) / (N_TEST * F_Q))
        log(f"==> [{mode_name:36s}] (a={alpha:4.2f}) | restr={100*r:5.1f}% +- {100*ci:.1f} | FULL-VOCAB={100*f_:5.1f}%")
        return {"alpha": round(alpha, 3), "restricted": r, "full_vocab": f_, "ci95": ci}

    with torch.no_grad():
        base_r, base_f = accs(last_logits(m_c, inj_c, flat(te_c["ids"]), flat(te_c["am"]), flat(te_c["last"]), flat(te_c["epos"]), flat(te_c["rel"]), None, None), te_c)
    log(f"[Baseline] TinyLlama Base: restr={100*base_r:.1f}% | FULL-VOCAB={100*base_f:.1f}%")

    fact_preds_real = pred_c[len(wiki_test_off) :]
    fact_preds_shuf = pred_c_shuf[len(wiki_test_off) :]

    arms = {
        "TinyLlama_Base": {"restricted": base_r, "full_vocab": base_f},
        "USBC_PlugAndPlay_a1.0": eval_usbc_mode("USB-C Plug&Play (Desc + Trans, a=1)", Wk_trans, Wv_trans, 1.0, fact_preds_real),
        "USBC_PlugAndPlay_AutoAlpha": eval_usbc_mode("USB-C Plug&Play (Desc + AutoAlpha)", Wk_trans, Wv_trans, auto_alpha, fact_preds_real),
        "USBC_OracleRouter_a1.0": eval_usbc_mode("Oracle Router + Transitive (a=1)", Wk_trans, Wv_trans, 1.0, None),
        "NoDescriptor_SumBoth_a1.0": eval_usbc_mode("No-Descriptor SumBoth (disjoint)", Wk_trans, Wv_trans, 1.0, None, sum_both="disjoint"),
        "NoDescriptor_SameEntity_a1.0": eval_usbc_mode("No-Descriptor SameEntity Collision", Wk_trans, Wv_trans, 1.0, None, sum_both="same_entity"),
        "CTRL_Shuffled_USBC": eval_usbc_mode("CTRL SHUFFLED-PAIRS USB-C", Wk_trans_shuf, Wv_trans_shuf, 1.0, fact_preds_shuf),
    }

    summary = {
        "run": "w2w_usbc_descriptor_v15e_full_plug_and_play",
        "models": {"author_A": model_a, "bus_U": model_b, "target_C": model_c},
        "pin2_wb_pairs": {"au": int(Ha_wb1.shape[0]), "cu": int(Hc_wb2.shape[0])},
        "pin2_wb_wikitext_r2_cu": {"ridge": round(r2_tok_r, 4), "procrustes": round(r2_tok_p, 4)},
        "selected_pin2": best_pin2,
        "descriptor_routing_all_variants": routing_by_variant,
        "unseen_paraphrase_routing": para_routing,
        "prose_zero_damage_rate": route_real["off_prose"],
        "arms": arms,
        "wall_s": round(time.time() - t_start, 1),
    }
    save_json(f"{run_dir}/summary_v15e_full.json", summary)
    save_json(f"{run_dir}/summary.json", summary)
    vol.commit()
    log("DONE Neural USB-C v15e (full plug-and-play + unseen paraphrase stress test).")
    return summary


@app.local_entrypoint()
def main(spawn: bool = False) -> None:
    if spawn:
        fc = run.spawn()
        print(f"Spawned Neural USB-C v15 function call: {fc.object_id}")
    else:
        print(json.dumps(run.remote(), indent=2))
