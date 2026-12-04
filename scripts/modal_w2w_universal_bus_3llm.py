"""Modal GPU v14: Real 3-LLM Zero-Train Universal Bus (`Qwen2.5-1.5B -> [SmolLM2-1.7B] -> TinyLlama-1.1B`).

Tests whether weights trained ONLY on **Model A (`Qwen2.5-1.5B`)** can be teleported ZERO-TRAIN
into **Model C (`TinyLlama-1.1B`)** purely by composing two independent Hub alignments through
**Model B (`SmolLM2-1.7B`)** — WITHOUT Model A and Model C EVER meeting:

  - Model A: `Qwen/Qwen2.5-1.5B`          (Qwen2,  1536d, 28L, BPE vocab 151,936)
  - Model B: `HuggingFaceTB/SmolLM2-1.7B` (Llama,  2048d, 24L, BPE vocab  49,152)  <-- HUB U
  - Model C: `TinyLlama/TinyLlama_v1.1`   (Llama2, 2048d, 22L, SPM vocab  32,000)

Strict Zero-Meeting Protocol:
  1. `A -> B` aligned on Unlabeled Name Pool 1 (10k names) + shared A∩B `lm_head` tokens (test answers EXCLUDED!).
  2. `B -> C` aligned on Unlabeled Name Pool 2 (10k DISJOINT names) + shared B∩C `lm_head` tokens (test answers EXCLUDED!).
  3. **ZERO-SHOT TRANSITIVE `A -> B -> C`:** `W_k = W_k_ab @ W_k_bc`, `W_v = W_v_ab @ W_v_bc` (0 grad steps, <1 ms!).
  4. Compares **Orthogonal Procrustes (*Plato's Key*)** vs **Ridge** on:
       - `A -> B` direct hop
       - `B -> C` direct hop
       - **`A -> B -> C` ZERO-SHOT TRANSITIVE (A & C NEVER MET!)**
       - `A -> C` direct oracle upper bound (measures exact Universal Bus retention `Transitive / Direct`).

Launch (mandatory `--spawn` pattern):
  python -m modal run --detach scripts/modal_w2w_universal_bus_3llm.py --spawn
"""
from __future__ import annotations

import json
import math
import os
import random
import time

import modal

APP_NAME = "hydrastream-w2w-universal-bus-3llm"
VOL_NAME = "hydrastream-vol"
VOL_ROOT = "/vol/w2w_universal_bus_3llm"

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch==2.5.1", "transformers==4.51.3", "accelerate", "numpy", "sentencepiece")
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
        "Prague", "Athens", "Dublin", "Oslo", "Delhi", "Mumbai", "Bangkok", "Beijing", "Shanghai", "Houston",
        "Atlanta", "Seattle", "Portland", "Milan", "Munich", "Lisbon", "Warsaw", "Istanbul", "Manila",
    ]),
    ("pet", "The pet of ", "{e}", " is a", [
        "cat", "dog", "horse", "cow", "pig", "sheep", "goat", "lion", "tiger", "bear", "wolf", "fox", "deer",
        "rabbit", "mouse", "rat", "bird", "eagle", "owl", "duck", "fish", "shark", "whale", "snake", "frog",
        "monkey", "elephant", "zebra", "camel", "bee", "ant", "spider", "chicken", "turkey", "dolphin", "penguin",
        "bug", "bat", "fly", "worm", "duck", "hen", "ox", "bull", "calf", "lamb", "crab", "seal",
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
N_VAL = 10  # 10 single-token candidates shared across ALL THREE tokenizers (Qwen, SmolLM2, TinyLlama SPM)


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
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t_start = time.time()
    run_dir = f"{VOL_ROOT}/qwen_smollm_tinyllama"
    os.makedirs(run_dir, exist_ok=True)
    dev = "cuda"

    def log(msg: str) -> None:
        print(f"[{time.time() - t_start:7.1f}s] {msg}", flush=True)

    F_Q, N_SLOTS, KV_SCALE = 8, 16, 32.0
    N_CAL, N_TEST = 8, 40
    N_POOL = 8_000
    CART_STEPS = 100
    log(f"3-LLM Universal Bus | A={model_a} -> Hub B={model_b} -> C={model_c}")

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
    L_read_a, L_read_b, L_read_c = 4, 4, 4
    L_write_a, L_write_b, L_write_c = nL_a - 4, nL_b - 4, nL_c - 4
    log(f"A: {D_a}d {nL_a}L V={m_a.lm_head.weight.shape[0]} | B: {D_b}d {nL_b}L V={m_b.lm_head.weight.shape[0]} | C: {D_c}d {nL_c}L V={m_c.lm_head.weight.shape[0]}")

    # Helper to encode a candidate answer token cleanly in both BPE (" Paris") and SentencePiece ("Paris")
    def single_tok_id(tok, word: str) -> int | None:
        # Check " " + word first; for SentencePiece, " " + word may produce [29871, id] or [id]
        ids_sp = tok.encode(" " + word, add_special_tokens=False)
        if len(ids_sp) == 1:
            return ids_sp[0]
        # Fallback: encode "of " + word and check if it adds exactly 1 token over "of"
        base = tok.encode("of", add_special_tokens=False)
        full = tok.encode("of " + word, add_special_tokens=False)
        if len(full) == len(base) + 1 and full[:len(base)] == base:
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
            answer_strings.add(" " + v)
            answer_strings.add(v)
            answer_strings.add("▁" + v)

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

    # Build canonical decoded string -> token id map (normalizing SentencePiece leading space so BPE & SPM match!)
    def build_canon_tok_map(tok, vocab_limit: int) -> dict[str, int]:
        n = min(vocab_limit, len(tok))
        # Check raw vocab pieces for leading space / '▁' vs bare word
        mp: dict[str, int] = {}
        ids = list(range(n))
        decoded = tok.batch_decode([[i] for i in ids], skip_special_tokens=False)
        # Also detect SentencePiece '▁' via convert_ids_to_tokens
        raw_toks = tok.convert_ids_to_tokens(ids)
        for i, (s, raw) in enumerate(zip(decoded, raw_toks)):
            if not s:
                continue
            # Normalize SPM '▁word' -> ' word' so it matches BPE ' word' exactly!
            key = (" " + s) if (isinstance(raw, str) and raw.startswith("▁") and not s.startswith(" ")) else s
            if key not in mp:
                mp[key] = i
        return mp

    map_a = build_canon_tok_map(tok_a, m_a.lm_head.weight.shape[0])
    map_b = build_canon_tok_map(tok_b, m_b.lm_head.weight.shape[0])
    map_c = build_canon_tok_map(tok_c, m_c.lm_head.weight.shape[0])

    def fit_lm_pair(mp1, m1, mp2, m2, tag: str, shuf_seed: int):
        shared = sorted(s for s in (set(mp1.keys()) & set(mp2.keys())) if s not in answer_strings)
        i1 = torch.tensor([mp1[s] for s in shared], device=dev)
        i2 = torch.tensor([mp2[s] for s in shared], device=dev)
        E1 = m1.lm_head.weight[i1].float()
        E2 = m2.lm_head.weight[i2].float()
        E1c, E2c = E1 - E1.mean(0), E2 - E2.mean(0)
        W_ridge = solve_ridge(E1c, E2c, reg_scale=1e-2)
        W_proc = solve_procrustes(E1c, E2c)
        # Shuffled-pairs basis control: identical marginals, spectrum, and solver, permuted (X_i, Y_{pi(i)})
        g = torch.Generator(device=dev).manual_seed(shuf_seed)
        perm = torch.randperm(E2c.shape[0], device=dev, generator=g)
        W_ridge_shuf = solve_ridge(E1c, E2c[perm], reg_scale=1e-2)
        W_proc_shuf = solve_procrustes(E1c, E2c[perm])
        log(f"  [lm_head {tag}] shared_heldout={len(shared)}")
        return W_ridge, W_proc, W_ridge_shuf, W_proc_shuf, len(shared)

    Wv_ab_r, Wv_ab_p, Wv_ab_r_shuf, Wv_ab_p_shuf, n_sh_ab = fit_lm_pair(map_a, m_a, map_b, m_b, "A->B (Qwen->SmolLM2)", 901)
    Wv_bc_r, Wv_bc_p, Wv_bc_r_shuf, Wv_bc_p_shuf, n_sh_bc = fit_lm_pair(map_b, m_b, map_c, m_c, "B->C (SmolLM2->TinyLlama)", 902)
    Wv_ac_r, Wv_ac_p, Wv_ac_r_shuf, Wv_ac_p_shuf, n_sh_ac = fit_lm_pair(map_a, m_a, map_c, m_c, "A->C direct oracle", 903)

    # ---------------- Strictly Disjoint Name Pools (Pool1 for A->B, Pool2 for B->C, Cal, Test) ----------------
    rng = random.Random(7070)
    taken: set[str] = set()
    test_names = make_names(rng, N_TEST * F_Q, taken)
    cal_names = make_names(rng, N_CAL * F_Q, taken)
    pool1_names = make_names(rng, N_POOL, taken)  # ONLY for A -> B
    pool2_names = make_names(rng, N_POOL, taken)  # ONLY for B -> C (disjoint from Pool 1!)

    def make_world(names: list[str]) -> list[tuple[str, int, int]]:
        r = rng.randrange(len(RELATIONS))
        vals = rng.sample(range(N_VAL), F_Q)
        return [(n, r, v) for n, v in zip(names, vals)]

    cal_worlds = [make_world(cal_names[i * F_Q:(i + 1) * F_Q]) for i in range(N_CAL)]
    test_worlds = [make_world(test_names[i * F_Q:(i + 1) * F_Q]) for i in range(N_TEST)]

    def tokenize_prompts(items: list[tuple[str, int]], tok):
        seqs, epos = [], []
        for n, r in items:
            _, pre, _, suf, _ = RELATIONS[r]
            p_ids = tok.encode(pre + n, add_special_tokens=True)
            f_ids = tok.encode(pre + n + suf, add_special_tokens=True)
            seqs.append(f_ids); epos.append(len(p_ids) - 1)
        max_len = max(len(s) for s in seqs)
        ids_t = torch.full((len(seqs), max_len), tok.pad_token_id, dtype=torch.long)
        am_t = torch.zeros((len(seqs), max_len), dtype=torch.long)
        last_t = torch.zeros(len(seqs), dtype=torch.long)
        for i, s in enumerate(seqs):
            ids_t[i, :len(s)] = torch.tensor(s, dtype=torch.long)
            am_t[i, :len(s)] = 1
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
        }

    cal_a, te_a = tokenize_worlds(cal_worlds, tok_a, cand_a), tokenize_worlds(test_worlds, tok_a, cand_a)
    cal_b, te_b = tokenize_worlds(cal_worlds, tok_b, cand_b), tokenize_worlds(test_worlds, tok_b, cand_b)
    cal_c, te_c = tokenize_worlds(cal_worlds, tok_c, cand_c), tokenize_worlds(test_worlds, tok_c, cand_c)

    @torch.no_grad()
    def extract_ent_h(model, items: list[tuple[str, int]], tok, layer: int, bs: int = 256) -> torch.Tensor:
        ids_all, am_all, _, epos_all = tokenize_prompts(items, tok)
        buf = []
        for i in range(0, ids_all.shape[0], bs):
            ids, am, ep = ids_all[i:i + bs], am_all[i:i + bs], epos_all[i:i + bs]
            h = model.model(input_ids=ids, attention_mask=am, output_hidden_states=True, use_cache=False).hidden_states[layer]
            ar = torch.arange(ids.shape[0], device=dev)
            buf.append(h[ar, ep].float())
        return torch.cat(buf, 0)

    # Pool 1: A -> B ONLY
    p1_items = [(n, i % len(RELATIONS)) for i, n in enumerate(pool1_names)]
    p1_rels = torch.tensor([r for _, r in p1_items], device=dev)
    Ha_p1 = extract_ent_h(m_a, p1_items, tok_a, L_read_a)
    Hb_p1 = extract_ent_h(m_b, p1_items, tok_b, L_read_b)
    mu_a = torch.stack([Ha_p1[p1_rels == r].mean(0) for r in range(len(RELATIONS))])
    mu_b1 = torch.stack([Hb_p1[p1_rels == r].mean(0) for r in range(len(RELATIONS))])
    Qa_p1, Qb_p1 = Ha_p1 - mu_a[p1_rels], Hb_p1 - mu_b1[p1_rels]
    Wk_ab_r = solve_ridge(Qa_p1, Qb_p1, reg_scale=1e-2)
    Wk_ab_p = solve_procrustes(Qa_p1, Qb_p1)
    perm_p1 = torch.randperm(Qb_p1.shape[0], device=dev, generator=torch.Generator(device=dev).manual_seed(911))
    Wk_ab_r_shuf = solve_ridge(Qa_p1, Qb_p1[perm_p1], reg_scale=1e-2)
    Wk_ab_p_shuf = solve_procrustes(Qa_p1, Qb_p1[perm_p1])

    # Pool 2: B -> C ONLY (disjoint from Pool 1! Model A NEVER touches Pool 2!)
    p2_items = [(n, i % len(RELATIONS)) for i, n in enumerate(pool2_names)]
    p2_rels = torch.tensor([r for _, r in p2_items], device=dev)
    Hb_p2 = extract_ent_h(m_b, p2_items, tok_b, L_read_b)
    Hc_p2 = extract_ent_h(m_c, p2_items, tok_c, L_read_c)
    mu_b2 = torch.stack([Hb_p2[p2_rels == r].mean(0) for r in range(len(RELATIONS))])
    mu_c = torch.stack([Hc_p2[p2_rels == r].mean(0) for r in range(len(RELATIONS))])
    Qb_p2, Qc_p2 = Hb_p2 - mu_b2[p2_rels], Hc_p2 - mu_c[p2_rels]
    Wk_bc_r = solve_ridge(Qb_p2, Qc_p2, reg_scale=1e-2)
    Wk_bc_p = solve_procrustes(Qb_p2, Qc_p2)
    perm_p2 = torch.randperm(Qc_p2.shape[0], device=dev, generator=torch.Generator(device=dev).manual_seed(912))
    Wk_bc_r_shuf = solve_ridge(Qb_p2, Qc_p2[perm_p2], reg_scale=1e-2)
    Wk_bc_p_shuf = solve_procrustes(Qb_p2, Qc_p2[perm_p2])

    # Direct Oracle A -> C (on Pool 1 for comparison)
    Hc_p1 = extract_ent_h(m_c, p1_items, tok_c, L_read_c)
    Qc_p1 = Hc_p1 - mu_c[p1_rels]
    Wk_ac_r = solve_ridge(Qa_p1, Qc_p1, reg_scale=1e-2)
    Wk_ac_p = solve_procrustes(Qa_p1, Qc_p1)

    # Check unseen entity retrieval Top-1 across all hops (including ZERO-SHOT TRANSITIVE A -> B -> C!)
    te_items = [(n, r) for w in test_worlds for (n, r, _) in w]
    te_rels = te_a["rel"].reshape(-1)
    te_Qa = (extract_ent_h(m_a, te_items, tok_a, L_read_a) - mu_a[te_rels]).view(N_TEST, F_Q, D_a)
    te_Qb = (extract_ent_h(m_b, te_items, tok_b, L_read_b) - mu_b1[te_rels]).view(N_TEST, F_Q, D_b)
    te_Qc = (extract_ent_h(m_c, te_items, tok_c, L_read_c) - mu_c[te_rels]).view(N_TEST, F_Q, D_c)
    eye = torch.arange(F_Q, device=dev).unsqueeze(0)

    def ret_top1(Q1, W, Q2) -> float:
        return ((F.normalize(Q1 @ W, dim=-1) @ F.normalize(Q2, dim=-1).transpose(1, 2)).argmax(-1) == eye).float().mean().item()

    ret_stats = {
        "A_to_B_proc": ret_top1(te_Qa, Wk_ab_p, te_Qb),
        "B_to_C_proc": ret_top1(te_Qb, Wk_bc_p, te_Qc),
        "TRANSITIVE_A_B_C_proc": ret_top1(te_Qa, Wk_ab_p @ Wk_bc_p, te_Qc),
        "TRANSITIVE_A_B_C_ridge": ret_top1(te_Qa, Wk_ab_r @ Wk_bc_r, te_Qc),
        "TRANSITIVE_A_B_C_proc_SHUFFLED_BASIS": ret_top1(te_Qa, Wk_ab_p_shuf @ Wk_bc_p_shuf, te_Qc),
        "TRANSITIVE_A_B_C_ridge_SHUFFLED_BASIS": ret_top1(te_Qa, Wk_ab_r_shuf @ Wk_bc_r_shuf, te_Qc),
        "DIRECT_A_C_proc": ret_top1(te_Qa, Wk_ac_p, te_Qc),
    }
    log(f"[UNSEEN Entity Retrieval Top-1] { {k: round(100*v, 1) for k, v in ret_stats.items()} }")

    # ---------------- Decoupled Injector + Native Cartridge Training on A & B ----------------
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

    inj_a = DecoupledInjector(m_a, L_read_a, L_write_a, mu_a)
    inj_b = DecoupledInjector(m_b, L_read_b, L_write_b, mu_b1)
    inj_c = DecoupledInjector(m_c, L_read_c, L_write_c, mu_c)

    def last_logits(model, inj, ids, am, last, epos, rel, K=None, V=None) -> torch.Tensor:
        inj.last, inj.epos, inj.rel, inj.K, inj.V = last, epos, rel, K, V
        hs = model.model(input_ids=ids, attention_mask=am, use_cache=False).last_hidden_state
        ar = torch.arange(hs.shape[0], device=dev)
        return model.lm_head(hs[ar, last]).float()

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
    te_Ka, te_Va, te_ra, te_fa = train_carts(m_a, inj_a, te_a, D_a, 202, "Qwen-test")
    cal_Kb, cal_Vb, _, _ = train_carts(m_b, inj_b, cal_b, D_b, 303, "SmolLM2-cal")
    te_Kb, te_Vb, te_rb, te_fb = train_carts(m_b, inj_b, te_b, D_b, 404, "SmolLM2-test")

    @torch.no_grad()
    def eval_on(model, inj, d, K_all, V_all) -> tuple[float, float]:
        K = None if K_all is None else expand(K_all)
        V = None if V_all is None else expand(V_all)
        return accs(last_logits(model, inj, flat(d["ids"]), flat(d["am"]), flat(d["last"]), flat(d["epos"]), flat(d["rel"]), K, V), d)

    def eval_hop(name: str, dst_m, dst_inj, cal_K, cal_V, cal_d, te_K, te_V, te_d, Wk, Wv) -> dict:
        best_a, best_cal = 1.0, (-1.0, -1.0)
        for a in (0.15, 0.25, 0.4, 0.6, 0.8, 1.0, 1.5, 2.0, 3.0, 5.0, 8.0, 12.0, 16.0, 24.0):
            r_c, f_c = eval_on(dst_m, dst_inj, cal_d, cal_K @ Wk, (cal_V @ Wv) * a)
            if (r_c, f_c) > best_cal:
                best_cal, best_a = (r_c, f_c), a
        r, f_ = eval_on(dst_m, dst_inj, te_d, te_K @ Wk, (te_V @ Wv) * best_a)
        perm = torch.randperm(N_SLOTS, device=dev)
        rp, fp = eval_on(dst_m, dst_inj, te_d, te_K[:, perm] @ Wk, (te_V[:, perm] @ Wv) * best_a)
        ci = 1.96 * math.sqrt(max(r * (1 - r), 1e-9) / (N_TEST * F_Q))
        log(f"==> [{name:34s}] (a={best_a:4.2f}) | restr={100*r:5.1f}% +- {100*ci:.1f} | FULL-VOCAB={100*f_:5.1f}% | Perm={100*fp:5.1f}%")
        return {"alpha": best_a, "restricted": r, "full_vocab": f_, "ci95": ci, "perm_full": fp}

    base_b = eval_on(m_b, inj_b, te_b, None, None)
    base_c = eval_on(m_c, inj_c, te_c, None, None)
    log(f"[Baselines] SmolLM2 Base={100*base_b[0]:.1f}% (full {100*base_b[1]:.1f}%) | TinyLlama Base={100*base_c[0]:.1f}% (full {100*base_c[1]:.1f}%)")

    arms = {
        "B_base_SmolLM2": {"restricted": base_b[0], "full_vocab": base_b[1]},
        "C_base_TinyLlama": {"restricted": base_c[0], "full_vocab": base_c[1]},
        "A_to_B_Procrustes": eval_hop("A->B (Qwen->SmolLM2) Proc", m_b, inj_b, cal_Ka, cal_Va, cal_b, te_Ka, te_Va, te_b, Wk_ab_p, Wv_ab_p),
        "B_to_C_Procrustes": eval_hop("B->C (SmolLM2->Tiny) Proc", m_c, inj_c, cal_Kb, cal_Vb, cal_c, te_Kb, te_Vb, te_c, Wk_bc_p, Wv_bc_p),
        "TRANSITIVE_A_B_C_Procrustes": eval_hop("TRANSITIVE A->B->C Proc!", m_c, inj_c, cal_Ka, cal_Va, cal_c, te_Ka, te_Va, te_c, Wk_ab_p @ Wk_bc_p, Wv_ab_p @ Wv_bc_p),
        "TRANSITIVE_A_B_C_Ridge": eval_hop("TRANSITIVE A->B->C Ridge", m_c, inj_c, cal_Ka, cal_Va, cal_c, te_Ka, te_Va, te_c, Wk_ab_r @ Wk_bc_r, Wv_ab_r @ Wv_bc_r),
        "TRANSITIVE_SHUF_BOTH_Proc": eval_hop("CTRL SHUF-BOTH A->B->C Proc", m_c, inj_c, cal_Ka, cal_Va, cal_c, te_Ka, te_Va, te_c, Wk_ab_p_shuf @ Wk_bc_p_shuf, Wv_ab_p_shuf @ Wv_bc_p_shuf),
        "TRANSITIVE_SHUF_BOTH_Ridge": eval_hop("CTRL SHUF-BOTH A->B->C Ridge", m_c, inj_c, cal_Ka, cal_Va, cal_c, te_Ka, te_Va, te_c, Wk_ab_r_shuf @ Wk_bc_r_shuf, Wv_ab_r_shuf @ Wv_bc_r_shuf),
        "TRANSITIVE_SHUF_WV_ONLY_Proc": eval_hop("CTRL SHUF-WV-ONLY A->B->C Proc", m_c, inj_c, cal_Ka, cal_Va, cal_c, te_Ka, te_Va, te_c, Wk_ab_p @ Wk_bc_p, Wv_ab_p_shuf @ Wv_bc_p_shuf),
        "TRANSITIVE_SHUF_WK_ONLY_Proc": eval_hop("CTRL SHUF-WK-ONLY A->B->C Proc", m_c, inj_c, cal_Ka, cal_Va, cal_c, te_Ka, te_Va, te_c, Wk_ab_p_shuf @ Wk_bc_p_shuf, Wv_ab_p @ Wv_bc_p),
        "DIRECT_A_C_Procrustes": eval_hop("DIRECT A->C (Oracle) Proc", m_c, inj_c, cal_Ka, cal_Va, cal_c, te_Ka, te_Va, te_c, Wk_ac_p, Wv_ac_p),
        "DIRECT_A_C_Ridge": eval_hop("DIRECT A->C (Oracle) Ridge", m_c, inj_c, cal_Ka, cal_Va, cal_c, te_Ka, te_Va, te_c, Wk_ac_r, Wv_ac_r),
    }

    summary = {
        "run": "universal_bus_3llm_v14b_shuffled_controls",
        "models": {"A": model_a, "B_hub": model_b, "C": model_c},
        "shared_vocab_heldout": {"ab": n_sh_ab, "bc": n_sh_bc, "ac": n_sh_ac},
        "unseen_entity_retrieval_top1": ret_stats,
        "source_native": {"Qwen": te_ra, "SmolLM2": te_rb},
        "wall_s": time.time() - t_start,
        "arms": arms,
    }
    save_json(f"{run_dir}/summary_v14b_controls.json", summary)
    save_json(f"{run_dir}/summary.json", summary)
    vol.commit()
    log("DONE 3-LLM Universal Bus v14b (with shuffled-pairs basis controls).")
    return summary


@app.local_entrypoint()
def main(spawn: bool = False) -> None:
    if spawn:
        fc = run.spawn()
        print(f"Spawned 3-LLM Universal Bus v14 function call: {fc.object_id}")
    else:
        print(json.dumps(run.remote(), indent=2))
