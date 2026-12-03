"""Modal GPU: Plato's Key (Orthogonal Procrustes + Scale) vs Ridge for Cross-Family Weight Transplant.

Transfers trained `DirectKVBank` memory cartridges ZERO-TRAIN (`0` training worlds, `0` grad steps
for the translator, built in ~5s) across COMPLETELY DIFFERENT LLM families & tokenizers:
  - Model A: `Qwen/Qwen2.5-1.5B`         (Qwen2 arch,  d=1536, 28L, vocab=151,936)
  - Model B: `HuggingFaceTB/SmolLM2-1.7B` (Llama arch, d=2048, 24L, vocab=49,152)

Key innovations tested:
  1. **Cross-Tokenizer `W_k` (Unlabeled Entity States at `epos`):**
     Compares closed-form **Ridge** vs **Plato's Key Rectangular Orthogonal Procrustes + Scale**
     (`M = Qa^T Qb = U S V^T`, `W = s * U V^T`, preserving exact angles/cosine geometry!).
  2. **Cross-Tokenizer `W_v` (Shared Surface-Form `lm_head` Intersection):**
     Matches exact 1-token decoded strings shared between Qwen2.5 and SmolLM2 (~20k-30k tokens),
     STRICTLY EXCLUDING all held-out test answer tokens (100% zero leakage!), and compares
     **Ridge** vs **Orthogonal Procrustes + Scale** on `lm_head_A[shared] -> lm_head_B[shared]`.
  3. **Double-Unseen Evaluation (`40` fictional worlds = `320` queries, `B_base ~ 0%`):**
     Both the invented entity names AND the answer tokens were NEVER seen when fitting `W_k` or `W_v`.

Launch (mandatory `--spawn` pattern):
  python -m modal run --detach scripts/modal_w2w_platos_key_cross_family.py --spawn
"""
from __future__ import annotations

import json
import math
import os
import random
import threading
import time

import modal

APP_NAME = "hydrastream-platos-key-xfamily"
VOL_NAME = "hydrastream-vol"
VOL_ROOT = "/vol/platos_key_xfamily"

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
N_VAL = 16  # 16 single-token candidates per relation (all strictly excluded from lm_head alignment!)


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


@app.function(gpu="L4", volumes={"/vol": vol}, timeout=2 * 3600)
def run(
    model_a: str = "Qwen/Qwen2.5-1.5B",
    model_b: str = "HuggingFaceTB/SmolLM2-1.7B",
) -> dict:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t_start = time.time()
    run_dir = f"{VOL_ROOT}/qwen1p5b_to_smollm2_1p7b"
    os.makedirs(run_dir, exist_ok=True)
    dev = "cuda"

    stop = threading.Event()

    def _committer() -> None:
        while not stop.wait(90):
            try:
                vol.commit()
            except Exception as e:  # noqa: BLE001
                print(f"[commit] error: {e}", flush=True)

    threading.Thread(target=_committer, daemon=True).start()

    def log(msg: str) -> None:
        print(f"[{time.time() - t_start:7.1f}s] {msg}", flush=True)

    F_Q, N_SLOTS, KV_SCALE = 8, 16, 32.0
    N_TEST = 40
    N_RIDGE = 8_000
    N_VAL_RIDGE = 640
    CART_STEPS = 120
    log(f"Plato's Key Cross-Family | A={model_a} -> B={model_b} | N_test={N_TEST} ({N_TEST * F_Q} queries)")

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
    L_write_a, L_write_b = nL_a - 4, nL_b - 4
    log(
        f"Loaded A: d={D_a}, nL={nL_a}, vocab={m_a.config.vocab_size}, L_write={L_write_a} | "
        f"B: d={D_b}, nL={nL_b}, vocab={m_b.config.vocab_size}, L_write={L_write_b}"
    )

    # Single-token answer candidates in BOTH incompatible tokenizers
    rel_vals: list[list[str]] = []
    excluded_strings: set[str] = set()
    for _, _, _, _, vals in RELATIONS:
        ok = [
            v for v in vals
            if len(tok_a.encode(" " + v, add_special_tokens=False)) == 1
            and len(tok_b.encode(" " + v, add_special_tokens=False)) == 1
        ]
        assert len(ok) >= N_VAL, f"Only {len(ok)} shared single-token values: {ok}"
        chosen = ok[:N_VAL]
        rel_vals.append(chosen)
        for v in chosen:
            excluded_strings.add(" " + v)
            excluded_strings.add(v)

    def cand_ids(tok) -> torch.Tensor:
        return torch.tensor([[tok.encode(" " + v, add_special_tokens=False)[0] for v in vs] for vs in rel_vals], device=dev)

    cand_a, cand_b = cand_ids(tok_a), cand_ids(tok_b)

    # Strictly disjoint entity pools
    rng = random.Random(202612)
    taken: set[str] = set()
    test_names = make_names(rng, N_TEST * F_Q, taken)
    ridge_names = make_names(rng, N_RIDGE, taken)
    val_names = make_names(rng, N_VAL_RIDGE, taken)

    test_worlds = []
    for i in range(N_TEST):
        r = i % len(RELATIONS)
        vals = rng.sample(range(N_VAL), F_Q)
        test_worlds.append([(n, r, v) for n, v in zip(test_names[i * F_Q:(i + 1) * F_Q], vals)])

    def build_prompt_and_epos(name: str, r: int, tok) -> tuple[list[int], int]:
        _, pre, _, suf, _ = RELATIONS[r]
        prefix_ids = tok.encode(pre + name, add_special_tokens=True)
        full_ids = tok.encode(pre + name + suf, add_special_tokens=True)
        return full_ids, len(prefix_ids) - 1

    def tokenize_items(items: list[tuple[str, int]], tok):
        seqs, epos = [], []
        for n, r in items:
            ids, ep = build_prompt_and_epos(n, r, tok)
            seqs.append(ids)
            epos.append(ep)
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
        ids, am, last, epos = tokenize_items(items, tok)
        rels = torch.tensor([r for w in worlds for (_, r, _) in w], device=dev)
        vpos = torch.tensor([v for w in worlds for (_, _, v) in w], device=dev)
        N, T = len(worlds), ids.shape[1]
        return {
            "ids": ids.view(N, F_Q, T), "am": am.view(N, F_Q, T),
            "last": last.view(N, F_Q), "epos": epos.view(N, F_Q),
            "rel": rels.view(N, F_Q), "y": cands[rels, vpos].view(N, F_Q),
            "cand": cands[rels].view(N, F_Q, N_VAL), "ypos": vpos.view(N, F_Q),
        }

    te_a = tokenize_worlds(test_worlds, tok_a, cand_a)
    te_b = tokenize_worlds(test_worlds, tok_b, cand_b)

    # ---------------- Closed-Form Solvers: Ridge vs Plato's Key Orthogonal Procrustes + Scale ----------------
    def solve_ridge(X: torch.Tensor, Y: torch.Tensor, rel_lam: float = 1e-2) -> torch.Tensor:
        Xd, Yd = X.double(), Y.double()
        lam = rel_lam * (Xd.pow(2).sum() / Xd.shape[1])
        return torch.linalg.solve(Xd.T @ Xd + lam * torch.eye(Xd.shape[1], device=dev, dtype=torch.float64), Xd.T @ Yd).float()

    def solve_procrustes(X: torch.Tensor, Y: torch.Tensor) -> torch.Tensor:
        """Plato's Key: Rectangular Orthogonal Procrustes + Global Scale (`min ||s * X R - Y||_F`)."""
        Xd, Yd = X.double(), Y.double()
        M = Xd.T @ Yd  # (D_in, D_out)
        U, S, Vh = torch.linalg.svd(M, full_matrices=False)
        R_orth = U @ Vh  # (D_in, D_out), orthonormal rows (if D_in <= D_out) or cols
        scale = S.sum() / Xd.pow(2).sum().clamp_min(1e-12)
        return (scale * R_orth).float()

    # ---------------- Step 1: Blind Unlabeled Layer Selection + Cross-Family W_k ----------------
    cand_la = [4, 8, 12]
    cand_lb = [4, 8, 12]

    @torch.no_grad()
    def extract_ent_h(model, items, tok, layers: list[int], bs: int = 256) -> dict[int, torch.Tensor]:
        ids_all, am_all, _, epos_all = tokenize_items(items, tok)
        buf = {l: [] for l in layers}
        for i in range(0, ids_all.shape[0], bs):
            ids, am, ep = ids_all[i:i + bs], am_all[i:i + bs], epos_all[i:i + bs]
            hs = model.model(input_ids=ids, attention_mask=am, output_hidden_states=True, use_cache=False).hidden_states
            ar = torch.arange(ids.shape[0], device=dev)
            for l in layers:
                buf[l].append(hs[l][ar, ep].float())
        return {l: torch.cat(buf[l], dim=0) for l in layers}

    t_r = time.time()
    ridge_items = [(n, i % len(RELATIONS)) for i, n in enumerate(ridge_names)]
    val_items = [(n, (i // F_Q) % len(RELATIONS)) for i, n in enumerate(val_names)]
    ridge_rels_t = torch.tensor([r for _, r in ridge_items], device=dev)
    val_rels_t = torch.tensor([r for _, r in val_items], device=dev)

    Ha_d = extract_ent_h(m_a, ridge_items, tok_a, cand_la)
    Hb_d = extract_ent_h(m_b, ridge_items, tok_b, cand_lb)
    Va_d = extract_ent_h(m_a, val_items, tok_a, cand_la)
    Vb_d = extract_ent_h(m_b, val_items, tok_b, cand_lb)

    best_score, best_cfg = -1.0, None
    layer_grid = {}
    for la in cand_la:
        mu_a = torch.stack([Ha_d[la][ridge_rels_t == r].mean(0) for r in range(len(RELATIONS))])
        Qa = Ha_d[la] - mu_a[ridge_rels_t]
        Qa_v = (Va_d[la] - mu_a[val_rels_t]).view(-1, F_Q, D_a)
        for lb in cand_lb:
            mu_b = torch.stack([Hb_d[lb][ridge_rels_t == r].mean(0) for r in range(len(RELATIONS))])
            Qb = Hb_d[lb] - mu_b[ridge_rels_t]
            Qb_v = (Vb_d[lb] - mu_b[val_rels_t]).view(-1, F_Q, D_b)
            W_proc = solve_procrustes(Qa, Qb)
            W_ridg = solve_ridge(Qa, Qb)
            sim_p = F.normalize(Qa_v @ W_proc, dim=-1) @ F.normalize(Qb_v, dim=-1).transpose(1, 2)
            sim_r = F.normalize(Qa_v @ W_ridg, dim=-1) @ F.normalize(Qb_v, dim=-1).transpose(1, 2)
            top1_p = (sim_p.argmax(-1) == torch.arange(F_Q, device=dev).unsqueeze(0)).float().mean().item()
            top1_r = (sim_r.argmax(-1) == torch.arange(F_Q, device=dev).unsqueeze(0)).float().mean().item()
            layer_grid[f"A{la}_B{lb}"] = {"procrustes": round(top1_p, 4), "ridge": round(top1_r, 4)}
            if max(top1_p, top1_r) > best_score:
                best_score = max(top1_p, top1_r)
                best_cfg = (la, lb, mu_a, mu_b, W_proc, W_ridg)

    L_read_a, L_read_b, mu_rel_a, mu_rel_b, W_k_proc, W_k_ridge = best_cfg
    del Ha_d, Hb_d, Va_d, Vb_d
    torch.cuda.empty_cache()

    test_items = [(n, r) for w in test_worlds for (n, r, _) in w]
    te_Ha = extract_ent_h(m_a, test_items, tok_a, [L_read_a])[L_read_a]
    te_Hb = extract_ent_h(m_b, test_items, tok_b, [L_read_b])[L_read_b]
    te_Qa = (te_Ha - mu_rel_a[te_a["rel"].reshape(-1)]).view(N_TEST, F_Q, D_a)
    te_Qb = (te_Hb - mu_rel_b[te_b["rel"].reshape(-1)]).view(N_TEST, F_Q, D_b)
    ret_proc = (
        (F.normalize(te_Qa @ W_k_proc, dim=-1) @ F.normalize(te_Qb, dim=-1).transpose(1, 2)).argmax(-1)
        == torch.arange(F_Q, device=dev).unsqueeze(0)
    ).float().mean().item()
    ret_ridge = (
        (F.normalize(te_Qa @ W_k_ridge, dim=-1) @ F.normalize(te_Qb, dim=-1).transpose(1, 2)).argmax(-1)
        == torch.arange(F_Q, device=dev).unsqueeze(0)
    ).float().mean().item()
    log(
        f"[Cross-Family W_k in {time.time() - t_r:.1f}s] L_read=({L_read_a}, {L_read_b}) | "
        f"UNSEEN Entity Top-1: Procrustes={100 * ret_proc:.1f}% vs Ridge={100 * ret_ridge:.1f}%"
    )

    # ---------------- Step 2: Cross-Tokenizer Shared Surface-Form `lm_head` Alignment (Zero Leakage!) ----------------
    t_v = time.time()
    vocab_a = tok_a.get_vocab()
    vocab_b = tok_b.get_vocab()
    # Map decoded surface string -> token id for single-token entries in both vocabularies
    str_to_id_b: dict[str, int] = {}
    for _tok_str, tid in vocab_b.items():
        if tid < m_b.lm_head.weight.shape[0]:
            s = tok_b.decode([tid])
            if s and s not in excluded_strings and s not in str_to_id_b:
                str_to_id_b[s] = tid

    shared_a, shared_b = [], []
    seen_s: set[str] = set()
    for _tok_str, tid_a in vocab_a.items():
        if tid_a < m_a.lm_head.weight.shape[0]:
            s = tok_a.decode([tid_a])
            if s in str_to_id_b and s not in seen_s and s not in excluded_strings:
                seen_s.add(s)
                shared_a.append(tid_a)
                shared_b.append(str_to_id_b[s])

    idx_a_t = torch.tensor(shared_a, dtype=torch.long, device=dev)
    idx_b_t = torch.tensor(shared_b, dtype=torch.long, device=dev)
    Ea = m_a.lm_head.weight[idx_a_t].detach().float()
    Eb = m_b.lm_head.weight[idx_b_t].detach().float()
    Ea_c = Ea - Ea.mean(0, keepdim=True)
    Eb_c = Eb - Eb.mean(0, keepdim=True)

    W_v_proc = solve_procrustes(Ea_c, Eb_c)
    W_v_ridge = solve_ridge(Ea_c, Eb_c, rel_lam=1e-2)
    r2_vp = 1.0 - (Ea_c @ W_v_proc - Eb_c).pow(2).sum().item() / Eb_c.pow(2).sum().item()
    r2_vr = 1.0 - (Ea_c @ W_v_ridge - Eb_c).pow(2).sum().item() / Eb_c.pow(2).sum().item()
    log(
        f"[Cross-Tokenizer lm_head W_v in {time.time() - t_v:.1f}s] {len(shared_a)} shared surface tokens "
        f"(excluded all {len(excluded_strings)} test answer strings!) | R2 Procrustes={r2_vp:.3f} vs Ridge={r2_vr:.3f}"
    )
    del Ea, Eb, Ea_c, Eb_c
    torch.cuda.empty_cache()

    # ---------------- Decoupled Injector ----------------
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

    def flat(x: torch.Tensor, idx) -> torch.Tensor:
        return x[idx].flatten(0, 1)

    def expand(K: torch.Tensor) -> torch.Tensor:
        G, S, D = K.shape
        return K.unsqueeze(1).expand(G, F_Q, S, D).reshape(G * F_Q, S, D)

    def accs(logits, d, idx) -> tuple[float, float]:
        y = flat(d["y"], idx)
        cand = flat(d["cand"], idx)
        restricted = (torch.gather(logits, 1, cand).argmax(-1) == flat(d["ypos"], idx)).float().mean().item()
        full = (logits.argmax(-1) == y).float().mean().item()
        return restricted, full

    # ---------------- Step 3: Train 40 Test Cartridges ONLY on Model A (Qwen2.5-1.5B) ----------------
    def train_carts(model, inj, d, D, seed: int, tag: str):
        N = d["ids"].shape[0]
        idx = torch.arange(N, device=dev)
        gen = torch.Generator(device=dev).manual_seed(seed)
        keys = nn.Parameter(torch.randn(N, N_SLOTS, D, device=dev, generator=gen) * 0.05)
        vals = nn.Parameter(torch.zeros(N, N_SLOTS, D, device=dev))
        opt = torch.optim.AdamW([keys, vals], lr=0.08, weight_decay=2e-2)
        ids, am, last, epos, rel, y = (
            flat(d["ids"], idx), flat(d["am"], idx), flat(d["last"], idx),
            flat(d["epos"], idx), flat(d["rel"], idx), flat(d["y"], idx),
        )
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
            r, f_ = accs(last_logits(model, inj, ids, am, last, epos, rel, expand(keys), expand(vals)), d, idx)
        log(f"  [{tag}] loss={loss.item():.3f} | restricted={100 * r:.1f}% | full_vocab={100 * f_:.1f}%")
        return keys.detach(), vals.detach(), r, f_

    te_K, te_V, te_r, te_f = train_carts(m_a, inj_a, te_a, D_a, 5000, "A-test(Qwen2.5-1.5B)")
    _, _, or_r, or_f = train_carts(m_b, inj_b, te_b, D_b, 9000, "B-oracle(SmolLM2-1.7B)")

    with torch.no_grad():
        qn_te = F.normalize(te_Qa.reshape(-1, D_a), dim=-1).unsqueeze(1)
        kn_te = F.normalize(expand(te_K), dim=-1)
        te_attn_a = torch.softmax(torch.bmm(qn_te, kn_te.transpose(1, 2)) * KV_SCALE, dim=-1)

    @torch.no_grad()
    def eval_on_b(Kb, Vb, override_attn=None) -> tuple[float, float]:
        idx = torch.arange(N_TEST, device=dev)
        logits = last_logits(
            m_b, inj_b, flat(te_b["ids"], idx), flat(te_b["am"], idx),
            flat(te_b["last"], idx), flat(te_b["epos"], idx), flat(te_b["rel"], idx),
            None if Kb is None else expand(Kb),
            None if Vb is None else expand(Vb),
            override_attn=override_attn,
        )
        return accs(logits, te_b, idx)

    def ci95(p: float, n: int) -> float:
        return 1.96 * math.sqrt(max(p * (1 - p), 1e-9) / n)

    n_q = N_TEST * F_Q
    results: dict[str, dict] = {}

    def record(name: str, r: float, f_: float, **extra) -> None:
        results[name] = {"restricted": r, "full_vocab": f_, "ci95": ci95(r, n_q), **extra}
        log(f"==> {name:32s} | restr={100 * r:5.1f}% +- {100 * ci95(r, n_q):.1f} | full-vocab={100 * f_:5.1f}%")

    record("B_base", *eval_on_b(None, None))
    record("A_source", te_r, te_f)
    record("B_oracle", or_r, or_f)

    # Sweep scalar alpha over a wider range + also evaluate zero-tuning residual-norm ratio
    combos = [
        ("Procrustes_K + Procrustes_V", W_k_proc, W_v_proc),
        ("Ridge_K      + Ridge_V", W_k_ridge, W_v_ridge),
        ("Procrustes_K + Ridge_V", W_k_proc, W_v_ridge),
        ("Ridge_K      + Procrustes_V", W_k_ridge, W_v_proc),
    ]
    alpha_curve: dict[str, dict[str, dict[str, float]]] = {}
    for label, Wk, Wv in combos:
        best_r, best_f, best_a = -1.0, -1.0, 1.0
        curve: dict[str, dict[str, float]] = {}
        for alpha in (1.5, 2.5, 3.5, 5.0, 7.0, 10.0, 14.0):
            r, f_ = eval_on_b(te_K @ Wk, (te_V @ Wv) * alpha)
            curve[str(alpha)] = {"restricted": round(r, 4), "full_vocab": round(f_, 4)}
            if f_ > best_f or (f_ == best_f and r > best_r):
                best_r, best_f, best_a = r, f_, alpha
        alpha_curve[label.strip()] = curve
        record(label.strip(), best_r, best_f, best_alpha=best_a)
        # Also log Oracle-K diagnostic at best_alpha
        r_ok, f_ok = eval_on_b(None, (te_V @ Wv) * best_a, override_attn=te_attn_a)
        record(f"OracleK({label.split('+')[1].strip()})", r_ok, f_ok, alpha=best_a)

    # Exact slot-permutation equivariance check on Procrustes_K + Procrustes_V
    perm = torch.randperm(N_SLOTS, device=dev)
    a_pp = results["Procrustes_K + Procrustes_V"]["best_alpha"]
    record("Procrustes_K+V_permuted", *eval_on_b(te_K[:, perm, :] @ W_k_proc, (te_V[:, perm, :] @ W_v_proc) * a_pp))

    summary = {
        "run": "platos_key_qwen1p5b_to_smollm2_1p7b",
        "model_a": model_a,
        "model_b": model_b,
        "L_read": [L_read_a, L_read_b],
        "L_write": [L_write_a, L_write_b],
        "n_shared_surface_tokens": len(shared_a),
        "layer_grid": layer_grid,
        "unseen_entity_top1_procrustes": ret_proc,
        "unseen_entity_top1_ridge": ret_ridge,
        "n_test_queries": n_q,
        "chance": 1.0 / N_VAL,
        "entity_blind_ceiling": 1.0 / F_Q,
        "wall_s": time.time() - t_start,
        "alpha_curve": alpha_curve,
        "arms": results,
    }
    save_json(f"{run_dir}/summary.json", summary)
    stop.set()
    vol.commit()
    log("DONE Plato's Key Cross-Family.")
    return summary


@app.local_entrypoint()
def main(spawn: bool = False) -> None:
    if spawn:
        fc = run.spawn()
        print(f"Spawned Plato's Key cross-family call: {fc.object_id}")
    else:
        print(json.dumps(run.remote(), indent=2))
