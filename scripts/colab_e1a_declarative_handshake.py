"""Colab GPU E1a: Cracking Zero-Shot 1-Sentence Declarative USB-C Descriptors.

Directly attacks the open boundary found in v16 (`modal_w2w_usbc_5hub.py`), where raw
1-sentence declarative descriptors ("The city or town where a person lives.") scored only
39.5% due to the NTP-vs-Semantic manifold gap (Balestriero & LeCun, arXiv:2610.39302).

Setup (100% apples-to-apples with v16):
  - Author A: Qwen/Qwen2.5-1.5B (151k BPE)
  - Bus U:    HuggingFaceTB/SmolLM2-1.7B (49k BPE)
  - Host C:   TinyLlama/TinyLlama_v1.1 (32k SentencePiece) — 0 grad steps on C, A & C never meet!
  - 5-Peripheral Hub: [Off, City, Pet, Job, Food] on 100% SAME-ENTITY 4-way collision (512 facts).
  - ONLY input per peripheral: a single plain-English declarative sentence (0 human trigger templates!).

Arms compared on 640 Standard queries + 400 100% Unseen Paraphrases + 512 End-to-End Facts:
  1. Baseline_Raw_1Sent_Bus        : v16 baseline (raw 1-sentence mean-pool cosine via Bus U)
  2. ArmA_MetaEOL_Bus              : Symmetric MetaEOL semantic wrapper (0 generation, 1 fwd pass) via Bus U
  3. ArmA2_MetaEOL_HostNative      : Symmetric MetaEOL wrapper directly on Host C (0 generation)
  4. ArmB_Handshake_HostNative     : USB-C Plug-In Handshake on Host C (Host expands 1-sentence -> 5 trigger
                                     templates via 2-shot disjoint dummy examples -> native Pass-1 probe)
  5. ArmC_Handshake_CrossBus       : USB-C Plug-In Handshake on Author A -> Bus U -> copied bit-for-bit to C
                                     (0 generation on Host C!)
  6. CTRL_Shuffled_Pairs           : Shuffled Pin-2 alignment null control

Usage:
  python scripts/colab_e1a_declarative_handshake.py --smoke
  python scripts/colab_e1a_declarative_handshake.py --out-dir /content/e1a_results
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import re
import time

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
        "monkey", "elephant", "zebra", "camel", "bee", "ant", "spider", "chicken", "turkey", "dolphin", "penguin",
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

# 100% UNSEEN paraphrases (exact v16 test set)
UNSEEN_PARAPHRASES = {
    1: ["Which metropolis does {e} call home? It is", "{e} settled down in the capital of"],
    2: ["What creature does {e} care for at home? A", "The animal companion kept by {e} is a"],
    3: ["What is the career of {e}? They serve as a", "{e} earns a living professionally as a"],
    4: ["What meal does {e} crave for dinner? Usually", "The preferred cuisine served to {e} is"],
}

# Exact v16 Zero-Shot 1-Sentence Plain-English USB-C Descriptors
ZEROSHOT_DESCRIPTIONS = {
    0: "An encyclopedia article discussing historical events, science, and general knowledge.",
    1: "The city or town where a person lives.",
    2: "The pet animal owned by a person.",
    3: "The job, profession, or occupation a person works as.",
    4: "The favorite food or meal a person likes to eat.",
}

# 2-shot base-model Handshake prompt using 2 COMPLETELY DISJOINT dummy relations (birth_year, eye_color)
HANDSHAKE_FEWSHOT = """Convert a short topic description into 6 diverse incomplete English sentences about a person named "{e}" where the missing next word is the answer. Each sentence must contain "{e}" and end right before the answer.

Description: The year when a person was born.
Templates:
1. {e} was born in the year
2. The birth year of {e} is
3. In what year did {e} enter the world? In
4. {e} came into the world back in
5. The year recorded for the birth of {e} is
6. Which calendar year marks the birth of {e}? It is

Description: The color of a person's eyes.
Templates:
1. The eye color of {e} is
2. {e} has eyes that are
3. What color are the eyes of {e}? They are
4. Looking closely, {e} has eyes colored
5. The shade of the eyes of {e} is
6. Everyone notices that {e} has eyes of the color

Description: {desc}
Templates:
1."""

META_EOL_WRAPPER = 'Summarize the main topic of this text in one word.\nText: "{text}"\nTopic:'


def save_json(path: str, obj: dict) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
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


def solve_procrustes(X: torch.Tensor, Y: torch.Tensor) -> torch.Tensor:
    Xd, Yd = X.double(), Y.double()
    U, _, Vt = torch.linalg.svd(Xd.T @ Yd, full_matrices=False)
    R = U @ Vt
    XR = Xd @ R
    scale = (XR * Yd).sum() / XR.pow(2).sum().clamp_min(1e-12)
    return (R * scale).float()


def solve_ridge(X: torch.Tensor, Y: torch.Tensor, reg_scale: float = 1e-2) -> torch.Tensor:
    Xd, Yd = X.double(), Y.double()
    lam = reg_scale * (Xd.pow(2).sum() / Xd.shape[1])
    eye = torch.eye(Xd.shape[1], device=X.device, dtype=torch.float64)
    return torch.linalg.solve(Xd.T @ Xd + lam * eye, Xd.T @ Yd).float()


def parse_handshake_templates(gen_text: str, desc: str) -> list[str]:
    """Parse clean numbered templates containing exactly one `{e}` from base-model 2-shot completion."""
    text = "1." + gen_text
    if "\nDescription:" in text:
        text = text.split("\nDescription:")[0]
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    tmpls: list[str] = []
    for ln in lines:
        m = re.match(r"^\d+[\.\)]\s*(.+)$", ln)
        cand = m.group(1).strip() if m else ln
        cand = cand.strip('"\'')
        if cand.count("{e}") == 1 and 10 <= len(cand) <= 120:
            if cand not in tmpls:
                tmpls.append(cand)
        if len(tmpls) >= 8:
            break
    return tmpls


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true", help="Fast smoke test (~40s)")
    parser.add_argument("--out-dir", type=str, default="/content/e1a_results")
    parser.add_argument("--model-a", type=str, default="Qwen/Qwen2.5-1.5B")
    parser.add_argument("--model-b", type=str, default="HuggingFaceTB/SmolLM2-1.7B")
    parser.add_argument("--model-c", type=str, default="TinyLlama/TinyLlama_v1.1")
    args = parser.parse_args()

    from datasets import load_dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t_start = time.time()
    os.makedirs(args.out_dir, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if (dev == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16

    def log(msg: str) -> None:
        print(f"[{time.time() - t_start:7.1f}s] {msg}", flush=True)

    F_Q = 4 if args.smoke else 8
    N_SLOTS = 8 if args.smoke else 16
    KV_SCALE = 32.0
    N_WORLDS = 4 if args.smoke else 16
    N_POOL = 1_000 if args.smoke else 8_000
    N_WIKI_ALIGN = 80 if args.smoke else 400
    CART_STEPS = 40 if args.smoke else 100
    N_VAL = 10

    log(f"E1a Declarative Handshake & MetaEOL | dev={dev} dtype={dtype} smoke={args.smoke}")
    log(f"A={args.model_a} -> Bus U={args.model_b} -> C={args.model_c}")

    def load_llm(name: str):
        tok = AutoTokenizer.from_pretrained(name)
        tok.padding_side = "right"
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        m = AutoModelForCausalLM.from_pretrained(name, torch_dtype=dtype, attn_implementation="sdpa").to(dev)
        m.eval()
        for p in m.parameters():
            p.requires_grad_(False)
        return tok, m

    tok_a, m_a = load_llm(args.model_a)
    tok_b, m_b = load_llm(args.model_b)
    tok_c, m_c = load_llm(args.model_c)

    D_a, D_c = m_a.config.hidden_size, m_c.config.hidden_size
    nL_a, nL_b, nL_c = m_a.config.num_hidden_layers, m_b.config.num_hidden_layers, m_c.config.num_hidden_layers
    L_key_a, L_key_b, L_key_c = 4, 4, 4
    L_desc_a, L_desc_b, L_desc_c = nL_a // 2, nL_b // 2, nL_c // 2
    L_write_a, L_write_b, L_write_c = nL_a - 4, nL_b - 4, nL_c - 4

    # ---------------- Load WikiText-2 ----------------
    wiki_ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")
    wiki_val = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="validation")
    wiki_tr = [r["text"].strip() for r in wiki_ds if len(r["text"].strip()) >= 80 and not r["text"].strip().startswith("=")]
    wiki_te = [r["text"].strip() for r in wiki_val if len(r["text"].strip()) >= 80 and not r["text"].strip().startswith("=")]
    wiki_pool1 = [t[:220] for t in wiki_tr[:N_WIKI_ALIGN]]
    wiki_pool2 = [t[:220] for t in wiki_tr[N_WIKI_ALIGN : 2 * N_WIKI_ALIGN]]
    wiki_off_tr = [t[:120] for t in wiki_tr[2 * N_WIKI_ALIGN : 2 * N_WIKI_ALIGN + 240]]
    n_test_q = N_WORLDS * F_Q
    wiki_off_te = [t[:120] for t in wiki_te[:n_test_q]]

    # ---------------- Helpers ----------------
    @torch.no_grad()
    def extract_last_h(model, texts: list[str], tok, layer: int, bs: int = 64) -> torch.Tensor:
        buf = []
        for i in range(0, len(texts), bs):
            enc = tok(texts[i : i + bs], return_tensors="pt", padding=True, truncation=True, max_length=128).to(dev)
            h = model.model(**enc, output_hidden_states=True, use_cache=False).hidden_states[layer].float()
            last = enc["attention_mask"].sum(dim=1) - 1
            buf.append(h[torch.arange(h.shape[0], device=dev), last])
        return torch.cat(buf, 0)

    @torch.no_grad()
    def extract_mean_h(model, texts: list[str], tok, layer: int, bs: int = 64) -> torch.Tensor:
        buf = []
        for i in range(0, len(texts), bs):
            enc = tok(texts[i : i + bs], return_tensors="pt", padding=True, truncation=True, max_length=128).to(dev)
            h = model.model(**enc, output_hidden_states=True, use_cache=False).hidden_states[layer].float()
            mask = enc["attention_mask"].unsqueeze(-1).float()
            if mask.shape[1] > 1:
                mask[:, 0, :] = 0.0
            buf.append((h * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1.0))
        return torch.cat(buf, 0)

    @torch.no_grad()
    def extract_wb_pairs(m1, tok1, l1, m2, tok2, l2, texts: list[str], bs: int = 32):
        h1_all, h2_all = [], []
        for i in range(0, len(texts), bs):
            batch = texts[i : i + bs]
            e1 = tok1(batch, return_tensors="pt", padding=True, truncation=True, max_length=96, return_offsets_mapping=True)
            e2 = tok2(batch, return_tensors="pt", padding=True, truncation=True, max_length=96, return_offsets_mapping=True)
            o1, o2 = e1.pop("offset_mapping"), e2.pop("offset_mapping")
            h1 = m1.model(**e1.to(dev), output_hidden_states=True, use_cache=False).hidden_states[l1].float()
            h2 = m2.model(**e2.to(dev), output_hidden_states=True, use_cache=False).hidden_states[l2].float()
            for j, txt in enumerate(batch):
                m_end1 = {int(b): idx for idx, (a, b) in enumerate(o1[j].tolist()) if b > a and (b == len(txt) or txt[b] == " ")}
                m_end2 = {int(b): idx for idx, (a, b) in enumerate(o2[j].tolist()) if b > a and (b == len(txt) or txt[b] == " ")}
                shared = sorted(set(m_end1) & set(m_end2))
                if shared:
                    i1 = torch.tensor([m_end1[b] for b in shared], device=dev)
                    i2 = torch.tensor([m_end2[b] for b in shared], device=dev)
                    h1_all.append(h1[j, i1])
                    h2_all.append(h2[j, i2])
        return torch.cat(h1_all, 0), torch.cat(h2_all, 0)

    # ---------------- Pin 2 Alignment (WikiText word boundaries ONLY) ----------------
    log("Fitting Pin 2 (u_desc) on generic WikiText word boundaries...")
    Ha_wb1, Hu_wb1 = extract_wb_pairs(m_a, tok_a, L_desc_a, m_b, tok_b, L_desc_b, wiki_pool1)
    Hc_wb2, Hu_wb2 = extract_wb_pairs(m_c, tok_c, L_desc_c, m_b, tok_b, L_desc_b, wiki_pool2)
    mu_da, mu_du, mu_dc = Ha_wb1.mean(0), Hu_wb1.mean(0), Hc_wb2.mean(0)
    Xa_wb1, Xu_wb1 = Ha_wb1 - mu_da, Hu_wb1 - mu_du
    Xc_wb2, Xu_wb2 = Hc_wb2 - mu_dc, Hu_wb2 - mu_du
    p_d1 = torch.randperm(Xu_wb1.shape[0], device=dev, generator=torch.Generator(device=dev).manual_seed(921))
    p_d2 = torch.randperm(Xu_wb2.shape[0], device=dev, generator=torch.Generator(device=dev).manual_seed(922))

    Wd_au_p, Wd_cu_p = solve_procrustes(Xa_wb1, Xu_wb1), solve_procrustes(Xc_wb2, Xu_wb2)
    Wd_au_r, Wd_cu_r = solve_ridge(Xa_wb1, Xu_wb1, 1e-2), solve_ridge(Xc_wb2, Xu_wb2, 1e-2)
    Wd_au_ps, Wd_cu_ps = solve_procrustes(Xa_wb1, Xu_wb1[p_d1]), solve_procrustes(Xc_wb2, Xu_wb2[p_d2])
    log(f"[Pin 2 ready] A<->U={Ha_wb1.shape[0]:,} | C<->U={Hc_wb2.shape[0]:,} WikiText pairs")

    # ---------------- Shared Vocab & Pin 3 (lm_head Ridge) ----------------
    def single_tok_id(tok, word: str) -> int | None:
        ids_sp = tok.encode(" " + word, add_special_tokens=False)
        if len(ids_sp) == 1:
            return ids_sp[0]
        base = tok.encode("of", add_special_tokens=False)
        full = tok.encode("of " + word, add_special_tokens=False)
        if len(full) == len(base) + 1 and full[: len(base)] == base:
            return full[-1]
        return None

    def single_tok_map(tok, vocab_size: int) -> dict[str, int]:
        n = min(vocab_size, len(tok))
        ids = list(range(n))
        decoded = tok.batch_decode([[i] for i in ids], skip_special_tokens=False)
        raw_toks = tok.convert_ids_to_tokens(ids)
        out: dict[str, int] = {}
        for tid, (s, raw) in enumerate(zip(decoded, raw_toks)):
            if not s or "\ufffd" in s:
                continue
            key = (" " + s) if (isinstance(raw, str) and raw.startswith("\u2581") and not s.startswith(" ")) else s
            if key not in out:
                out[key] = tid
        return out

    map_a = single_tok_map(tok_a, m_a.lm_head.weight.shape[0])
    map_b = single_tok_map(tok_b, m_b.lm_head.weight.shape[0])
    map_c = single_tok_map(tok_c, m_c.lm_head.weight.shape[0])

    # Filter relation values to single-token shared across A, B, C
    rel_cands_a, rel_cands_b, rel_cands_c = [], [], []
    excluded_vals: set[str] = set()
    for r_idx, (rname, _, _, _, cands) in enumerate(RELATIONS):
        va, vb, vc = [], [], []
        for w in cands:
            ia_w, ib_w, ic_w = single_tok_id(tok_a, w), single_tok_id(tok_b, w), single_tok_id(tok_c, w)
            if ia_w is not None and ib_w is not None and ic_w is not None:
                va.append(ia_w)
                vb.append(ib_w)
                vc.append(ic_w)
                excluded_vals.update([" " + w, w, "\u2581" + w])
            if len(va) >= N_VAL:
                break
        assert len(va) == N_VAL, f"Not enough shared single-token vals for {rname}: {len(va)}"
        rel_cands_a.append(va)
        rel_cands_b.append(vb)
        rel_cands_c.append(vc)

    shared_ab = sorted((set(map_a) & set(map_b)) - excluded_vals)
    shared_bc = sorted((set(map_b) & set(map_c)) - excluded_vals)
    Ea = m_a.lm_head.weight.detach().float()
    Eb = m_b.lm_head.weight.detach().float()
    Ec = m_c.lm_head.weight.detach().float()
    ia_ab = torch.tensor([map_a[s] for s in shared_ab], device=dev)
    ib_ab = torch.tensor([map_b[s] for s in shared_ab], device=dev)
    ib_bc = torch.tensor([map_b[s] for s in shared_bc], device=dev)
    ic_bc = torch.tensor([map_c[s] for s in shared_bc], device=dev)

    Wv_ab = solve_ridge(Eb[ib_ab], Ea[ia_ab], reg_scale=1e-3).T  # maps A -> B
    Wv_bc = solve_ridge(Ec[ic_bc], Eb[ib_bc], reg_scale=1e-3).T  # maps B -> C
    Wv_trans = Wv_ab @ Wv_bc  # A -> U -> C (A & C never meet!)
    log(f"[Pin 3 ready] shared A<->U={len(shared_ab):,} | U<->C={len(shared_bc):,} (all test answers excluded)")

    # ---------------- Disjoint Names & Pin 1 (u_key) ----------------
    rng = random.Random(9090)
    taken: set[str] = set()
    world_names = [make_names(rng, F_Q, taken) for _ in range(N_WORLDS)]
    hs_names = make_names(rng, 240, taken)  # disjoint names used for Plug-In Handshake instantiation
    pool1_names = make_names(rng, N_POOL, taken)
    pool2_names = make_names(rng, N_POOL, taken)
    world_vals = [[rng.sample(range(N_VAL), F_Q) for _ in range(4)] for _ in range(N_WORLDS)]

    @torch.no_grad()
    def extract_entity_h(model, tok, names: list[str], r: int, layer: int, bs: int = 128) -> torch.Tensor:
        _, pre, _, _, _ = RELATIONS[r]
        texts = [pre + n for n in names]
        return extract_last_h(model, texts, tok, layer, bs=bs)

    log(f"Fitting Pin 1 (u_key) on disjoint {N_POOL:,} entity pools...")
    Ka_p1 = torch.cat([extract_entity_h(m_a, tok_a, pool1_names[r::4], r, L_key_a) for r in range(4)], 0)
    Kb_p1 = torch.cat([extract_entity_h(m_b, tok_b, pool1_names[r::4], r, L_key_b) for r in range(4)], 0)
    Kb_p2 = torch.cat([extract_entity_h(m_b, tok_b, pool2_names[r::4], r, L_key_b) for r in range(4)], 0)
    Kc_p2 = torch.cat([extract_entity_h(m_c, tok_c, pool2_names[r::4], r, L_key_c) for r in range(4)], 0)

    mu_ka = torch.stack([extract_entity_h(m_a, tok_a, pool1_names[r::4], r, L_key_a).mean(0) for r in range(4)], 0)
    mu_kc = torch.stack([extract_entity_h(m_c, tok_c, pool2_names[r::4], r, L_key_c).mean(0) for r in range(4)], 0)
    # Center per-relation for alignment
    Ka_p1_c = torch.cat([extract_entity_h(m_a, tok_a, pool1_names[r::4], r, L_key_a) - mu_ka[r] for r in range(4)], 0)
    mu_kb1 = torch.stack([extract_entity_h(m_b, tok_b, pool1_names[r::4], r, L_key_b).mean(0) for r in range(4)], 0)
    Kb_p1_c = torch.cat([extract_entity_h(m_b, tok_b, pool1_names[r::4], r, L_key_b) - mu_kb1[r] for r in range(4)], 0)
    mu_kb2 = torch.stack([extract_entity_h(m_b, tok_b, pool2_names[r::4], r, L_key_b).mean(0) for r in range(4)], 0)
    Kb_p2_c = torch.cat([extract_entity_h(m_b, tok_b, pool2_names[r::4], r, L_key_b) - mu_kb2[r] for r in range(4)], 0)
    Kc_p2_c = torch.cat([extract_entity_h(m_c, tok_c, pool2_names[r::4], r, L_key_c) - mu_kc[r] for r in range(4)], 0)

    Wk_ab = solve_procrustes(Ka_p1_c, Kb_p1_c)
    Wk_bc = solve_procrustes(Kb_p2_c, Kc_p2_c)
    Wk_trans = Wk_ab @ Wk_bc
    log("[Pin 1 ready] Procrustes A->U->C solved.")

    # ---------------- Build Evaluation Queries (exact v16 protocol) ----------------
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

    def build_rel_data(r: int, tok, cands):
        items = [(n, r) for w in range(N_WORLDS) for n in world_names[w]]
        texts = [RELATIONS[r][1] + n + RELATIONS[r][3] for n, _ in items]
        ids, am, last, epos = tokenize_prompts(items, tok)
        rels = torch.full((N_WORLDS * F_Q,), r, dtype=torch.long, device=dev)
        vpos = torch.tensor([v for w in range(N_WORLDS) for v in world_vals[w][r]], device=dev)
        cand_t = torch.tensor(cands[r], dtype=torch.long, device=dev)
        y = cand_t[vpos]
        T = ids.shape[1]
        return {
            "texts": texts,
            "ids": ids.view(N_WORLDS, F_Q, T),
            "am": am.view(N_WORLDS, F_Q, T),
            "last": last.view(N_WORLDS, F_Q),
            "epos": epos.view(N_WORLDS, F_Q),
            "rel": rels.view(N_WORLDS, F_Q),
            "ypos": vpos.view(N_WORLDS, F_Q),
            "y": y.view(N_WORLDS, F_Q),
            "cand": cand_t.view(1, 1, N_VAL).expand(N_WORLDS, F_Q, N_VAL),
        }

    data_a = [build_rel_data(r, tok_a, rel_cands_a) for r in range(4)]
    data_c = [build_rel_data(r, tok_c, rel_cands_c) for r in range(4)]

    std_texts = wiki_off_te[:n_test_q] + [t for r in range(4) for t in data_c[r]["texts"]]
    std_y = torch.tensor([c for c in range(5) for _ in range(n_test_q)], device=dev)

    n_para = min(80, n_test_q)
    flat_test_names = [n for w in world_names for n in w][:n_para]
    para_texts = wiki_off_te[:n_para] + [
        UNSEEN_PARAPHRASES[r + 1][i % 2].format(e=n) for r in range(4) for i, n in enumerate(flat_test_names)
    ]
    para_y = torch.tensor([c for c in range(5) for _ in range(n_para)], device=dev)

    def eval_5way(pred: torch.Tensor, y: torch.Tensor, tag: str) -> dict:
        acc = (pred == y).float().mean().item()
        per_c = {
            name: round((pred[y == c] == c).float().mean().item(), 4)
            for c, name in enumerate(["Off", "City", "Pet", "Job", "Food"])
        }
        log(
            f"  [{tag:36s}] 5-way={100*acc:5.2f}% | "
            f"Off={100*per_c['Off']:5.1f}% City={100*per_c['City']:5.1f}% "
            f"Pet={100*per_c['Pet']:5.1f}% Job={100*per_c['Job']:5.1f}% Food={100*per_c['Food']:5.1f}%"
        )
        return {"acc": round(acc, 4), "per_class": per_c}

    def fit_5way_clf(U: torch.Tensor, y: torch.Tensor, steps: int = 250) -> nn.Linear:
        clf = nn.Linear(U.shape[1], 5, bias=False, device=dev)
        nn.init.zeros_(clf.weight)
        opt = torch.optim.AdamW(clf.parameters(), lr=0.05, weight_decay=1e-2)
        for _ in range(steps):
            opt.zero_grad(set_to_none=True)
            F.cross_entropy(clf(U) * 16.0, y).backward()
            opt.step()
        clf.eval()
        return clf

    # =========================================================================
    # ARM 0: Baseline Raw 1-Sentence Cosine (v16 Boundary Reproduction)
    # =========================================================================
    log("\n=== ARM 0: Baseline Raw 1-Sentence Cosine (v16 boundary) ===")
    zs_sents = [ZEROSHOT_DESCRIPTIONS[c] for c in range(5)]
    Xa_zs_mean = extract_mean_h(m_a, zs_sents, tok_a, L_desc_a) - mu_da
    Xc_std_mean = extract_mean_h(m_c, std_texts, tok_c, L_desc_c) - mu_dc
    Xc_para_mean = extract_mean_h(m_c, para_texts, tok_c, L_desc_c) - mu_dc

    Uz_raw_r = F.normalize(Xa_zs_mean @ Wd_au_r, dim=-1)
    Uz_raw_p = F.normalize(Xa_zs_mean @ Wd_au_p, dim=-1)
    Uc_std_mr = F.normalize(Xc_std_mean @ Wd_cu_r, dim=-1)
    Uc_para_mr = F.normalize(Xc_para_mean @ Wd_cu_r, dim=-1)
    Uc_para_mp = F.normalize(Xc_para_mean @ Wd_cu_p, dim=-1)

    pred_raw_std = (Uc_std_mr @ Uz_raw_r.T).argmax(-1)
    routing: dict[str, dict] = {}
    routing["raw_1sent_std_ridge"] = eval_5way(pred_raw_std, std_y, "Baseline Raw 1-Sent STD (Ridge)")
    routing["raw_1sent_para_ridge"] = eval_5way((Uc_para_mr @ Uz_raw_r.T).argmax(-1), para_y, "Baseline Raw 1-Sent PARA (Ridge)")
    routing["raw_1sent_para_proc"] = eval_5way((Uc_para_mp @ Uz_raw_p.T).argmax(-1), para_y, "Baseline Raw 1-Sent PARA (Proc)")

    # =========================================================================
    # ARM A: Symmetric MetaEOL Wrapper (1 forward pass, 0 generation!)
    # =========================================================================
    log("\n=== ARM A: Symmetric MetaEOL Wrapper (0 generation, 1 forward pass) ===")
    meta_zs = [META_EOL_WRAPPER.format(text=s) for s in zs_sents]
    meta_std = [META_EOL_WRAPPER.format(text=s) for s in std_texts]
    meta_para = [META_EOL_WRAPPER.format(text=s) for s in para_texts]

    # Center MetaEOL vectors using their own mean (removes constant wrapper prompt bias!)
    Ha_meta_zs = extract_last_h(m_a, meta_zs, tok_a, L_desc_a)
    Hc_meta_zs = extract_last_h(m_c, meta_zs, tok_c, L_desc_c)
    Hc_meta_std = extract_last_h(m_c, meta_std, tok_c, L_desc_c)
    Hc_meta_para = extract_last_h(m_c, meta_para, tok_c, L_desc_c)

    # Host-Native MetaEOL (TinyLlama encodes both 1-sentence descriptors & queries in MetaEOL)
    mc_center = Hc_meta_zs.mean(0)
    pred_meta_host_std = (F.normalize(Hc_meta_std - mc_center, dim=-1) @ F.normalize(Hc_meta_zs - mc_center, dim=-1).T).argmax(-1)
    pred_meta_host_para = (F.normalize(Hc_meta_para - mc_center, dim=-1) @ F.normalize(Hc_meta_zs - mc_center, dim=-1).T).argmax(-1)
    routing["metaeol_host_std"] = eval_5way(pred_meta_host_std, std_y, "ArmA2 MetaEOL Host-Native STD")
    routing["metaeol_host_para"] = eval_5way(pred_meta_host_para, para_y, "ArmA2 MetaEOL Host-Native PARA")

    # Cross-Bus MetaEOL (Qwen encodes 1-sentence descriptors -> Bus U -> TinyLlama queries)
    ma_center = Ha_meta_zs.mean(0)
    Uz_meta_p = F.normalize((Ha_meta_zs - ma_center) @ Wd_au_p, dim=-1)
    Uc_meta_std_p = F.normalize((Hc_meta_std - mc_center) @ Wd_cu_p, dim=-1)
    Uc_meta_para_p = F.normalize((Hc_meta_para - mc_center) @ Wd_cu_p, dim=-1)
    pred_meta_bus_std = (Uc_meta_std_p @ Uz_meta_p.T).argmax(-1)
    routing["metaeol_bus_std"] = eval_5way(pred_meta_bus_std, std_y, "ArmA1 MetaEOL Cross-Bus STD (Proc)")
    routing["metaeol_bus_para"] = eval_5way((Uc_meta_para_p @ Uz_meta_p.T).argmax(-1), para_y, "ArmA1 MetaEOL Cross-Bus PARA (Proc)")

    # =========================================================================
    # ARM B & C: USB-C Plug-In Handshake (Self-Synthesis from 1-Sentence String)
    # =========================================================================
    @torch.no_grad()
    def run_plugin_handshake(model, tok, tag: str) -> dict[int, list[str]]:
        t0 = time.time()
        synth: dict[int, list[str]] = {}
        for c in range(1, 5):
            prompt = HANDSHAKE_FEWSHOT.replace("{desc}", ZEROSHOT_DESCRIPTIONS[c])
            enc = tok(prompt, return_tensors="pt").to(dev)
            tmpls: list[str] = []
            # 1 greedy + 2 diverse sampled rollouts -> rich coverage across phrasings ("is", "is a", "works as a", etc.)
            for do_s, temp in [(False, 1.0), (True, 0.7), (True, 0.85)]:
                out = model.generate(
                    **enc,
                    max_new_tokens=140,
                    do_sample=do_s,
                    temperature=temp if do_s else None,
                    top_p=0.92 if do_s else None,
                    pad_token_id=tok.pad_token_id,
                    eos_token_id=tok.eos_token_id,
                )
                gen = tok.decode(out[0][enc["input_ids"].shape[1] :], skip_special_tokens=True)
                for t in parse_handshake_templates(gen, ZEROSHOT_DESCRIPTIONS[c]):
                    if t not in tmpls:
                        tmpls.append(t)
                if len(tmpls) >= 10:
                    break
            if not tmpls:
                tmpls = [f"Regarding {ZEROSHOT_DESCRIPTIONS[c].lower().rstrip('.')}, for {{e}} it is"]
            synth[c] = tmpls[:12]
            log(f"  [Handshake {tag} c={c} ({RELATIONS[c-1][0]})] {len(synth[c])} templates: {synth[c][:4]}")
        log(f"  [Handshake {tag} total time] {time.time() - t0:.2f}s for 4 peripherals")
        return synth

    log("\n=== ARM B: USB-C Plug-In Handshake on Host C (TinyLlama native) ===")
    synth_c = run_plugin_handshake(m_c, tok_c, "HostC-TinyLlama")

    log("\n=== ARM C: USB-C Plug-In Handshake on Author A (Qwen -> Bus U -> TinyLlama) ===")
    synth_a = run_plugin_handshake(m_a, tok_a, "AuthorA-Qwen")

    def instantiate_handshake(synth_map: dict[int, list[str]], n_per_c: int = 120):
        texts = list(wiki_off_tr[:n_per_c])
        labels = [0] * len(texts)
        for c in range(1, 5):
            tmpls = synth_map[c]
            for i in range(n_per_c):
                nm = hs_names[(c * 40 + i) % len(hs_names)]
                texts.append(tmpls[i % len(tmpls)].replace("{e}", nm))
                labels.append(c)
        return texts, torch.tensor(labels, device=dev)

    n_hs = 48 if args.smoke else 160
    hs_c_texts, hs_c_y = instantiate_handshake(synth_c, n_hs)
    hs_a_texts, hs_a_y = instantiate_handshake(synth_a, n_hs)

    # Extract standard Pass-1 last_pos hidden states on Host C (exact v16 inference path: 0 extra cost at query time!)
    Xc_std = extract_last_h(m_c, std_texts, tok_c, L_desc_c) - mu_dc
    Xc_para = extract_last_h(m_c, para_texts, tok_c, L_desc_c) - mu_dc
    Xc_hs = extract_last_h(m_c, hs_c_texts, tok_c, L_desc_c) - mu_dc
    Xa_hs = extract_last_h(m_a, hs_a_texts, tok_a, L_desc_a) - mu_da

    # Arm B1: Host-Native Handshake Closed-Form Prototype (0 SGD!)
    Xc_hs_n = F.normalize(Xc_hs, dim=-1)
    proto_c = F.normalize(torch.stack([Xc_hs_n[hs_c_y == c].mean(0) for c in range(5)], 0), dim=-1)
    pred_hs_host_proto_std = (F.normalize(Xc_std, dim=-1) @ proto_c.T).argmax(-1)
    routing["handshake_host_proto_std"] = eval_5way(pred_hs_host_proto_std, std_y, "ArmB1 Handshake Host Proto (0-SGD) STD")
    routing["handshake_host_proto_para"] = eval_5way((F.normalize(Xc_para, dim=-1) @ proto_c.T).argmax(-1), para_y, "ArmB1 Handshake Host Proto (0-SGD) PARA")

    # Arm B2: Host-Native Handshake Linear Probe (~0.2s fit)
    clf_host = fit_5way_clf(Xc_hs_n, hs_c_y)
    with torch.no_grad():
        pred_hs_host_clf_std = clf_host(F.normalize(Xc_std, dim=-1)).argmax(-1)
        pred_hs_host_clf_para = clf_host(F.normalize(Xc_para, dim=-1)).argmax(-1)
    routing["handshake_host_clf_std"] = eval_5way(pred_hs_host_clf_std, std_y, "ArmB2 Handshake Host Probe STD")
    routing["handshake_host_clf_para"] = eval_5way(pred_hs_host_clf_para, para_y, "ArmB2 Handshake Host Probe PARA")

    # Arm C: Cross-Bus Handshake (Author Qwen -> Bus U -> bit-for-bit copy to TinyLlama, 0 gen on TinyLlama!)
    Ua_hs_p = F.normalize(Xa_hs @ Wd_au_p, dim=-1)
    Ua_hs_ps = F.normalize(Xa_hs @ Wd_au_ps, dim=-1)
    Uc_std_p = F.normalize(Xc_std @ Wd_cu_p, dim=-1)
    Uc_para_p = F.normalize(Xc_para @ Wd_cu_p, dim=-1)
    Uc_std_ps = F.normalize(Xc_std @ Wd_cu_ps, dim=-1)
    Uc_para_ps = F.normalize(Xc_para @ Wd_cu_ps, dim=-1)

    proto_bus = F.normalize(torch.stack([Ua_hs_p[hs_a_y == c].mean(0) for c in range(5)], 0), dim=-1)
    pred_hs_bus_proto_std = (Uc_std_p @ proto_bus.T).argmax(-1)
    routing["handshake_bus_proto_std"] = eval_5way(pred_hs_bus_proto_std, std_y, "ArmC1 Handshake CrossBus Proto STD")
    routing["handshake_bus_proto_para"] = eval_5way((Uc_para_p @ proto_bus.T).argmax(-1), para_y, "ArmC1 Handshake CrossBus Proto PARA")

    clf_bus = fit_5way_clf(Ua_hs_p, hs_a_y)
    clf_bus_shuf = fit_5way_clf(Ua_hs_ps, hs_a_y)
    with torch.no_grad():
        pred_hs_bus_clf_std = clf_bus(Uc_std_p).argmax(-1)
        pred_hs_bus_clf_para = clf_bus(Uc_para_p).argmax(-1)
        pred_shuf_std = clf_bus_shuf(Uc_std_ps).argmax(-1)
        pred_shuf_para = clf_bus_shuf(Uc_para_ps).argmax(-1)
    routing["handshake_bus_clf_std"] = eval_5way(pred_hs_bus_clf_std, std_y, "ArmC2 Handshake CrossBus Probe STD")
    routing["handshake_bus_clf_para"] = eval_5way(pred_hs_bus_clf_para, para_y, "ArmC2 Handshake CrossBus Probe PARA")
    routing["ctrl_shuffled_std"] = eval_5way(pred_shuf_std, std_y, "CTRL Shuffled-Pairs STD")
    routing["ctrl_shuffled_para"] = eval_5way(pred_shuf_para, para_y, "CTRL Shuffled-Pairs PARA")

    # =========================================================================
    # END-TO-END 512-FACT 4-WAY SAME-ENTITY COLLISION ON TINYLLAMA
    # =========================================================================
    log("\n=== Training 4 DirectKVBank Cartridges on Qwen & Evaluating End-to-End on TinyLlama ===")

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

    @torch.no_grad()
    def eval_5hub(mode: str, route_preds_all: torch.Tensor | None = None, sum_all4: bool = False) -> dict:
        rs, fs = [], []
        K_bank = [expand(carts_Ka[r] @ Wk_trans) for r in range(4)]
        V_bank = [expand(carts_Va[r] @ Wv_trans) for r in range(4)]
        for r in range(4):
            d = data_c[r]
            ids, am, last, epos, rel = flat(d["ids"]), flat(d["am"]), flat(d["last"]), flat(d["epos"]), flat(d["rel"])
            if mode == "base":
                logits = last_logits(m_c, inj_c, ids, am, last, epos, rel)
            elif sum_all4:
                K_cat = torch.cat(K_bank, dim=1)
                V_cat = torch.cat(V_bank, dim=1)
                logits = last_logits(m_c, inj_c, ids, am, last, epos, rel, K_cat, V_cat)
            elif route_preds_all is None:
                logits = last_logits(m_c, inj_c, ids, am, last, epos, rel, K_bank[r], V_bank[r])
            else:
                preds = route_preds_all[(r + 1) * n_test_q : (r + 2) * n_test_q]
                K_sel = torch.zeros_like(K_bank[r])
                V_sel = torch.zeros_like(V_bank[r])
                for c in range(1, 5):
                    msk = (preds == c).view(-1, 1, 1)
                    K_sel = torch.where(msk, K_bank[c - 1], K_sel)
                    V_sel = torch.where(msk, V_bank[c - 1], V_sel)
                logits = last_logits(m_c, inj_c, ids, am, last, epos, rel, K_sel, V_sel)
            rr, ff = accs(logits, d)
            rs.append(rr)
            fs.append(ff)
        r_m, f_m = sum(rs) / 4.0, sum(fs) / 4.0
        n_tot = float(4 * n_test_q)
        ci = 1.96 * math.sqrt(max(r_m * (1 - r_m), 1e-9) / n_tot)
        log(f"==> [E2E {mode:34s}] restr={100*r_m:5.1f}% +- {100*ci:.1f} | FULL-VOCAB={100*f_m:5.1f}%")
        return {"restricted": round(r_m, 4), "full_vocab": round(f_m, 4), "ci95": round(ci, 4)}

    e2e = {
        "TinyLlama_Base": eval_5hub("base"),
        "NoDescriptor_SumAll4": eval_5hub("No-Descriptor SumAll4", sum_all4=True),
        "Baseline_Raw_1Sent": eval_5hub("Baseline Raw 1-Sent (v16)", route_preds_all=pred_raw_std),
        "ArmA1_MetaEOL_CrossBus": eval_5hub("ArmA1 MetaEOL Cross-Bus", route_preds_all=pred_meta_bus_std),
        "ArmA2_MetaEOL_HostNative": eval_5hub("ArmA2 MetaEOL Host-Native", route_preds_all=pred_meta_host_std),
        "ArmB1_Handshake_HostProto": eval_5hub("ArmB1 Handshake Host Proto", route_preds_all=pred_hs_host_proto_std),
        "ArmB2_Handshake_HostProbe": eval_5hub("ArmB2 Handshake Host Probe", route_preds_all=pred_hs_host_clf_std),
        "ArmC1_Handshake_BusProto": eval_5hub("ArmC1 Handshake Bus Proto", route_preds_all=pred_hs_bus_proto_std),
        "ArmC2_Handshake_BusProbe": eval_5hub("ArmC2 Handshake Bus Probe", route_preds_all=pred_hs_bus_clf_std),
        "Oracle_5Way_Router": eval_5hub("Oracle 5-Way Router"),
    }

    summary = {
        "run": "e1a_declarative_handshake",
        "smoke": args.smoke,
        "models": {"author_A": args.model_a, "bus_U": args.model_b, "host_C": args.model_c},
        "synthesized_templates_host_c": synth_c,
        "synthesized_templates_author_a": synth_a,
        "routing_5way": routing,
        "e2e_facts": e2e,
        "wall_s": round(time.time() - t_start, 1),
    }
    save_json(os.path.join(args.out_dir, "summary_e1a.json"), summary)
    log(f"DONE E1a in {summary['wall_s']}s. Saved to {args.out_dir}/summary_e1a.json")


if __name__ == "__main__":
    main()
