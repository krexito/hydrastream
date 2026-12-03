"""Modal GPU v5: Cross-Family + Cross-Tokenizer ZERO-TRAIN Weight Transplant.

Bidirectional zero-train weight-to-weight cartridge transplantation between TWO COMPLETELY
DIFFERENT model families, architectures, dimensions, depths, and tokenizers:
  - Model A: `Qwen/Qwen2.5-1.5B`       (Qwen2 arch, d=1536, L=28, vocab=151,936)
  - Model B: `HuggingFaceTB/SmolLM2-1.7B` (Llama arch, d=2048, L=24, vocab=49,152)

Zero training worlds and ZERO gradient steps for the translator:
  1. **Cross-Tokenizer Entity Ridge `W_k`:** Finds `ent_pos` independently in each tokenizer on
     10,000 unlabeled invented-name prompts, selects `(L_read_A, L_read_B)` blindly on an unlabeled
     val split, and solves closed-form Ridge `W_k`.
  2. **Cross-Tokenizer `lm_head` Ridge `W_v`:** Matches exact decoded single-token strings shared
     across the two vocabularies (~20k-35k anchors) and solves closed-form Ridge `lm_head_A -> lm_head_B`.
     Also evaluates a **STRICT HELD-OUT `lm_head` Ridge** where ALL 96 benchmark answer tokens are
     explicitly EXCLUDED from the `lm_head` alignment matrix!
  3. **Evaluated BIDIRECTIONALLY (`Qwen -> SmolLM2` AND `SmolLM2 -> Qwen`)** on 40 strictly unseen
     fictional worlds (320 queries, entity-blind ceiling = 12.5%, 100% open full-vocab + restricted).

Launch (mandatory `--spawn` pattern):
  python -m modal run --detach scripts/modal_w2w_cross_family.py --spawn
"""
from __future__ import annotations

import json
import math
import os
import random
import threading
import time

import modal

APP_NAME = "hydrastream-w2w-cross-family"
VOL_NAME = "hydrastream-vol"
VOL_ROOT = "/vol/w2w_cross_family"

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch==2.5.1", "transformers==4.51.3", "accelerate", "numpy")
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
N_VAL = 24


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
) -> dict:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t_start = time.time()
    run_dir = f"{VOL_ROOT}/qwen15_smollm17"
    os.makedirs(run_dir, exist_ok=True)
    dev = "cuda"

    def log(msg: str) -> None:
        print(f"[{time.time() - t_start:7.1f}s] {msg}", flush=True)

    F_Q, N_SLOTS, KV_SCALE = 8, 16, 32.0
    N_CAL, N_TEST = 8, 40     # 8 tiny cal worlds ONLY to pick scalar gain alpha; 40 test worlds = 320 queries
    N_UNLABELED_RIDGE = 10_000
    N_UNLABELED_VAL = 640
    CART_STEPS = 100
    log(f"Cross-Family ZERO-TRAIN | A={model_a} <-> B={model_b}")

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
    nL_a, nL_b = m_a.config.num_hidden_layers, m_b.config.num_hidden_layers
    D_a, D_b = m_a.config.hidden_size, m_b.config.hidden_size
    V_a, V_b = m_a.lm_head.weight.shape[0], m_b.lm_head.weight.shape[0]
    L_write_a, L_write_b = nL_a - 4, nL_b - 4
    log(f"A: d={D_a}, nL={nL_a}, V={V_a}, W={L_write_a} | B: d={D_b}, nL={nL_b}, V={V_b}, W={L_write_b}")

    # Single-token candidates in BOTH incompatible tokenizers
    rel_vals: list[list[str]] = []
    answer_strings: set[str] = set()
    for _, _, _, _, vals in RELATIONS:
        ok = [v for v in vals
              if len(tok_a.encode(" " + v, add_special_tokens=False)) == 1
              and len(tok_b.encode(" " + v, add_special_tokens=False)) == 1]
        assert len(ok) >= N_VAL, f"Only {len(ok)} shared single-token vals"
        chosen = ok[:N_VAL]
        rel_vals.append(chosen)
        for v in chosen:
            answer_strings.add(" " + v)
            answer_strings.add(v)

    def cand_ids(tok) -> torch.Tensor:
        return torch.tensor([[tok.encode(" " + v, add_special_tokens=False)[0] for v in vs] for vs in rel_vals], device=dev)

    cand_a, cand_b = cand_ids(tok_a), cand_ids(tok_b)

    # ---------------- Step 1: Shared-String Token Alignment for lm_head Ridge ----------------
    t_v = time.time()
    # Map decoded token string -> token id (only keep clean 1-to-1 reversible single tokens)
    def build_tok_map(tok, vocab_limit: int) -> dict[str, int]:
        mapping: dict[str, int] = {}
        ids = list(range(vocab_limit))
        # Batch decode single tokens
        decoded = tok.batch_decode([[i] for i in ids], skip_special_tokens=False)
        for i, s in zip(ids, decoded):
            if s and s not in mapping:
                mapping[s] = i
        return mapping

    map_a = build_tok_map(tok_a, min(V_a, len(tok_a)))
    map_b = build_tok_map(tok_b, min(V_b, len(tok_b)))
    shared_all = sorted(set(map_a.keys()) & set(map_b.keys()))
    shared_heldout = [s for s in shared_all if s not in answer_strings]
    log(f"[Vocab Match in {time.time() - t_v:.1f}s] shared_all={len(shared_all)} | shared_heldout={len(shared_heldout)} (excluded {len(shared_all) - len(shared_heldout)} answer toks)")

    def solve_ridge(X: torch.Tensor, Y: torch.Tensor, reg_scale: float = 1e-2) -> torch.Tensor:
        Xd, Yd = X.double(), Y.double()
        lam = reg_scale * (Xd.pow(2).sum() / Xd.shape[1])
        return torch.linalg.solve(Xd.T @ Xd + lam * torch.eye(Xd.shape[1], device=X.device, dtype=torch.float64), Xd.T @ Yd).float()

    def fit_lmhead_ridges(shared_strs: list[str]) -> tuple[torch.Tensor, torch.Tensor, float, float]:
        ia = torch.tensor([map_a[s] for s in shared_strs], device=dev)
        ib = torch.tensor([map_b[s] for s in shared_strs], device=dev)
        Ea = m_a.lm_head.weight[ia].float()
        Eb = m_b.lm_head.weight[ib].float()
        Ea_c, Eb_c = Ea - Ea.mean(0), Eb - Eb.mean(0)
        W_ab = solve_ridge(Ea_c, Eb_c, reg_scale=1e-2)
        W_ba = solve_ridge(Eb_c, Ea_c, reg_scale=1e-2)
        r2_ab = 1.0 - (Ea_c @ W_ab - Eb_c).pow(2).sum().item() / Eb_c.pow(2).sum().item()
        r2_ba = 1.0 - (Eb_c @ W_ba - Ea_c).pow(2).sum().item() / Ea_c.pow(2).sum().item()
        return W_ab, W_ba, r2_ab, r2_ba

    Wv_ab_all, Wv_ba_all, r2_ab_all, r2_ba_all = fit_lmhead_ridges(shared_all)
    Wv_ab_ho, Wv_ba_ho, r2_ab_ho, r2_ba_ho = fit_lmhead_ridges(shared_heldout)
    log(f"[lm_head Ridge] all: R2 A->B={r2_ab_all:.3f}, B->A={r2_ba_all:.3f} | heldout: R2 A->B={r2_ab_ho:.3f}, B->A={r2_ba_ho:.3f}")

    # ---------------- Step 2: Disjoint Fictional Worlds + Unlabeled Cross-Tokenizer Entity Ridge ----------------
    rng = random.Random(5050)
    taken: set[str] = set()
    test_names = make_names(rng, N_TEST * F_Q, taken)
    cal_names = make_names(rng, N_CAL * F_Q, taken)
    ridge_names = make_names(rng, N_UNLABELED_RIDGE, taken)
    val_names = make_names(rng, N_UNLABELED_VAL, taken)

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
    log(f"Cross-Tokenizer prompt lengths: Qwen T={te_a['ids'].shape[2]} vs SmolLM2 T={te_b['ids'].shape[2]}")

    @torch.no_grad()
    def extract_ent_h_multi(model, items: list[tuple[str, int]], tok, layers: list[int], bs: int = 256) -> dict[int, torch.Tensor]:
        ids_all, am_all, _, epos_all = tokenize_prompts(items, tok)
        buf = {l: [] for l in layers}
        for i in range(0, ids_all.shape[0], bs):
            ids, am, ep = ids_all[i:i + bs], am_all[i:i + bs], epos_all[i:i + bs]
            hs = model.model(input_ids=ids, attention_mask=am, output_hidden_states=True, use_cache=False).hidden_states
            ar = torch.arange(ids.shape[0], device=dev)
            for l in layers:
                buf[l].append(hs[l][ar, ep].float())
        return {l: torch.cat(buf[l], dim=0) for l in layers}

    t_r = time.time()
    cand_layers = [4, 8, 12]
    ridge_items = [(n, i % len(RELATIONS)) for i, n in enumerate(ridge_names)]
    val_items = [(n, (i // F_Q) % len(RELATIONS)) for i, n in enumerate(val_names)]
    ridge_rels_t = torch.tensor([r for _, r in ridge_items], device=dev)
    val_rels_t = torch.tensor([r for _, r in val_items], device=dev)

    Ha_d = extract_ent_h_multi(m_a, ridge_items, tok_a, cand_layers)
    Hb_d = extract_ent_h_multi(m_b, ridge_items, tok_b, cand_layers)
    Va_d = extract_ent_h_multi(m_a, val_items, tok_a, cand_layers)
    Vb_d = extract_ent_h_multi(m_b, val_items, tok_b, cand_layers)

    best_score, best_cfg, grid = -1.0, None, {}
    for la in cand_layers:
        mu_a = torch.stack([Ha_d[la][ridge_rels_t == r].mean(0) for r in range(len(RELATIONS))])
        Qa = Ha_d[la] - mu_a[ridge_rels_t]
        Qa_v = (Va_d[la] - mu_a[val_rels_t]).view(-1, F_Q, D_a)
        for lb in cand_layers:
            mu_b = torch.stack([Hb_d[lb][ridge_rels_t == r].mean(0) for r in range(len(RELATIONS))])
            Qb = Hb_d[lb] - mu_b[ridge_rels_t]
            Qb_v = (Vb_d[lb] - mu_b[val_rels_t]).view(-1, F_Q, D_b)
            W_ab = solve_ridge(Qa, Qb, reg_scale=1e-2)
            W_ba = solve_ridge(Qb, Qa, reg_scale=1e-2)
            s_ab = (F.normalize(Qa_v @ W_ab, dim=-1) @ F.normalize(Qb_v, dim=-1).transpose(1, 2)).argmax(-1)
            s_ba = (F.normalize(Qb_v @ W_ba, dim=-1) @ F.normalize(Qa_v, dim=-1).transpose(1, 2)).argmax(-1)
            eye = torch.arange(F_Q, device=dev).unsqueeze(0)
            t1_ab = (s_ab == eye).float().mean().item()
            t1_ba = (s_ba == eye).float().mean().item()
            sc = 0.5 * (t1_ab + t1_ba)
            grid[f"A{la}_B{lb}"] = {"ab": round(t1_ab, 4), "ba": round(t1_ba, 4)}
            if sc > best_score:
                best_score = sc
                best_cfg = (la, lb, mu_a, mu_b, W_ab, W_ba)

    L_read_a, L_read_b, mu_rel_a, mu_rel_b, Wk_ab, Wk_ba = best_cfg
    del Ha_d, Hb_d, Va_d, Vb_d
    log(f"[Cross-Tokenizer Entity Ridge in {time.time() - t_r:.1f}s] best=A{L_read_a}_B{L_read_b} | grid={grid}")

    # Test unseen entity retrieval Top-1 in both directions
    test_items = [(n, r) for w in test_worlds for (n, r, _) in w]
    te_Qa = (extract_ent_h_multi(m_a, test_items, tok_a, [L_read_a])[L_read_a] - mu_rel_a[te_a["rel"].reshape(-1)]).view(N_TEST, F_Q, D_a)
    te_Qb = (extract_ent_h_multi(m_b, test_items, tok_b, [L_read_b])[L_read_b] - mu_rel_b[te_b["rel"].reshape(-1)]).view(N_TEST, F_Q, D_b)
    eye = torch.arange(F_Q, device=dev).unsqueeze(0)
    ret_ab = ((F.normalize(te_Qa @ Wk_ab, dim=-1) @ F.normalize(te_Qb, dim=-1).transpose(1, 2)).argmax(-1) == eye).float().mean().item()
    ret_ba = ((F.normalize(te_Qb @ Wk_ba, dim=-1) @ F.normalize(te_Qa, dim=-1).transpose(1, 2)).argmax(-1) == eye).float().mean().item()
    log(f"  ==> UNSEEN Cross-Tokenizer Entity Retrieval Top-1: Qwen->SmolLM2={100*ret_ab:.1f}% | SmolLM2->Qwen={100*ret_ba:.1f}%")

    # ---------------- Decoupled Injector + Cartridge Training ----------------
    class DecoupledInjector:
        def __init__(self, model, l_read: int, l_write: int, mu_rel: torch.Tensor) -> None:
            self.mu_rel = mu_rel
            self.K = self.V = self.last = self.epos = self.rel = self.q = self.override_attn = None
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
            if self.override_attn is not None:
                attn = self.override_attn
            else:
                qn = F.normalize(self.q, dim=-1).unsqueeze(1)
                kn = F.normalize(self.K.float(), dim=-1)
                attn = torch.softmax(torch.bmm(qn, kn.transpose(1, 2)) * KV_SCALE, dim=-1)
            delta = torch.bmm(attn, self.V.float()).squeeze(1)
            hl = h[ar, self.last].float()
            h2 = h.index_put((ar, self.last), (hl + delta).to(h.dtype))
            return (h2,) + tuple(out[1:]) if isinstance(out, tuple) else h2

    inj_a = DecoupledInjector(m_a, L_read_a, L_write_a, mu_rel_a)
    inj_b = DecoupledInjector(m_b, L_read_b, L_write_b, mu_rel_b)

    def last_logits(model, inj, ids, am, last, epos, rel, K=None, V=None, override_attn=None) -> torch.Tensor:
        inj.last, inj.epos, inj.rel, inj.K, inj.V, inj.override_attn = last, epos, rel, K, V, override_attn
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
        restricted = (torch.gather(logits, 1, cand).argmax(-1) == flat(d["ypos"])).float().mean().item()
        full = (logits.argmax(-1) == y).float().mean().item()
        return restricted, full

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
        log(f"  [{tag}] N={N} | loss={loss.item():.3f} | acc={100*r:.1f}% (full={100*f_:.1f}%)")
        return keys.detach().clone(), vals.detach().clone(), r, f_

    # Train native cartridges on Qwen (A) and SmolLM2 (B)
    cal_Ka, cal_Va, _, _ = train_carts(m_a, inj_a, cal_a, D_a, 101, "Qwen-cal")
    te_Ka, te_Va, te_ra, te_fa = train_carts(m_a, inj_a, te_a, D_a, 202, "Qwen-test")
    cal_Kb, cal_Vb, _, _ = train_carts(m_b, inj_b, cal_b, D_b, 303, "SmolLM2-cal")
    te_Kb, te_Vb, te_rb, te_fb = train_carts(m_b, inj_b, te_b, D_b, 404, "SmolLM2-test")

    @torch.no_grad()
    def eval_on(model, inj, d, K_all, V_all, override_attn=None) -> tuple[float, float]:
        K = None if K_all is None else expand(K_all)
        V = None if V_all is None else expand(V_all)
        logits = last_logits(model, inj, flat(d["ids"]), flat(d["am"]), flat(d["last"]), flat(d["epos"]), flat(d["rel"]), K, V, override_attn=override_attn)
        return accs(logits, d)

    def ci95(p: float, n: int = N_TEST * F_Q) -> float:
        return 1.96 * math.sqrt(max(p * (1 - p), 1e-9) / n)

    def eval_direction(
        dir_name: str,
        dst_m, dst_inj,
        cal_src_K, cal_src_V, cal_dst_d,
        te_src_K, te_src_V, te_src_Q, te_dst_d,
        Wk, Wv_all, Wv_ho,
    ) -> dict:
        out: dict = {}
        base_r, base_f = eval_on(dst_m, dst_inj, te_dst_d, None, None)
        out["dst_base"] = {"restricted": base_r, "full_vocab": base_f, "ci95": ci95(base_r)}

        # Compute exact source attention for Oracle-K diagnostic
        qn = F.normalize(te_src_Q.reshape(-1, te_src_Q.shape[-1]), dim=-1).unsqueeze(1)
        kn = F.normalize(expand(te_src_K), dim=-1)
        attn_src = torch.softmax(torch.bmm(qn, kn.transpose(1, 2)) * KV_SCALE, dim=-1)

        for tag, Wv in [("zero_train_lmhead_all", Wv_all), ("zero_train_lmhead_HELDOUT", Wv_ho)]:
            best_a, best_cal = 1.0, -1.0
            for a in (0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0):
                r_c, _ = eval_on(dst_m, dst_inj, cal_dst_d, cal_src_K @ Wk, (cal_src_V @ Wv) * a)
                if r_c > best_cal:
                    best_cal, best_a = r_c, a
            r, f_ = eval_on(dst_m, dst_inj, te_dst_d, te_src_K @ Wk, (te_src_V @ Wv) * best_a)
            r_ok, f_ok = eval_on(dst_m, dst_inj, te_dst_d, None, (te_src_V @ Wv) * best_a, override_attn=attn_src)
            perm = torch.randperm(N_SLOTS, device=dev)
            r_p, f_p = eval_on(dst_m, dst_inj, te_dst_d, te_src_K[:, perm] @ Wk, (te_src_V[:, perm] @ Wv) * best_a)
            out[tag] = {
                "alpha": best_a,
                "restricted": r, "full_vocab": f_, "ci95": ci95(r),
                "oracle_K_restricted": r_ok, "oracle_K_full": f_ok,
                "perm_restricted": r_p, "perm_full": f_p,
            }
            log(
                f"==> [{dir_name}] {tag:26s} (alpha={best_a}) | "
                f"restr={100*r:5.1f}% +- {100*ci95(r):.1f} | FULL-VOCAB={100*f_:5.1f}% "
                f"| Oracle-K={100*r_ok:5.1f}% | Perm={100*r_p:5.1f}%"
            )
        return out

    res_ab = eval_direction(
        "Qwen1.5B -> SmolLM2-1.7B", m_b, inj_b,
        cal_Ka, cal_Va, cal_b, te_Ka, te_Va, te_Qa, te_b, Wk_ab, Wv_ab_all, Wv_ab_ho,
    )
    res_ba = eval_direction(
        "SmolLM2-1.7B -> Qwen1.5B", m_a, inj_a,
        cal_Kb, cal_Vb, cal_a, te_Kb, te_Vb, te_Qb, te_a, Wk_ba, Wv_ba_all, Wv_ba_ho,
    )

    summary = {
        "run": "cross_family_zero_train_v5",
        "model_a": model_a,
        "model_b": model_b,
        "shared_vocab_all": len(shared_all),
        "shared_vocab_heldout": len(shared_heldout),
        "L_read_a": L_read_a, "L_read_b": L_read_b,
        "L_write_a": L_write_a, "L_write_b": L_write_b,
        "unseen_entity_retrieval_top1": {"A_to_B": ret_ab, "B_to_A": ret_ba},
        "r2_lmhead": {"all_ab": r2_ab_all, "all_ba": r2_ba_all, "heldout_ab": r2_ab_ho, "heldout_ba": r2_ba_ho},
        "source_native": {"Qwen": te_ra, "SmolLM2": te_rb},
        "A_to_B_Qwen_to_SmolLM2": res_ab,
        "B_to_A_SmolLM2_to_Qwen": res_ba,
        "wall_s": time.time() - t_start,
    }
    save_json(f"{run_dir}/summary.json", summary)
    vol.commit()
    log("DONE cross-family v5.")
    return summary


@app.local_entrypoint()
def main(spawn: bool = False) -> None:
    if spawn:
        fc = run.spawn()
        print(f"Spawned cross-family v5 function call: {fc.object_id}")
    else:
        print(json.dumps(run.remote(), indent=2))
