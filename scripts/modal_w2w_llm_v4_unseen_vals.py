"""Modal GPU v4: Open-Vocabulary Unseen-Value Weight Transplant (`Qwen2.5-0.5B -> Qwen2.5-1.5B`).

Strict double-unseen test:
  - Entities in test worlds NEVER appeared in train or Ridge prompts.
  - Answer values in `test_unseen_vals` (40 worlds = 320 queries) NEVER appeared in ANY training
    world of the translator (16 SEEN values/relation for train, 8 STRICTLY UNSEEN values/relation
    for test; 0% entity overlap AND 0% answer-token overlap!).

Tests 4 Value-Translator strategies (all with frozen unlabeled Entity Ridge `W_k` at `L_read=4`):
  1. `func_V_scratch`:         Linear `t.v` trained from scratch on 320 seen-value worlds.
  2. `zero_train_lmhead_V`:    Closed-form Ridge `lm_head_A -> lm_head_B` (0 training worlds,
                               0 translator grad steps, scalar gain tuned on seen val).
  3. `zero_train_hidden_V`:    Closed-form Ridge `H_write_A -> H_write_B` on 10k unlabeled tokens
                               (0 training worlds, 0 translator grad steps).
  4. `lmhead_anchored_func_V`: `t.v` initialized at `W_v_lmhead` + functional calibration on 320
                               seen-value worlds with anchor penalty `||W - W_v_lmhead||^2`.

Launch (mandatory `--spawn` pattern):
  python -m modal run --detach scripts/modal_w2w_llm_v4_unseen_vals.py --spawn
"""
from __future__ import annotations

import json
import math
import os
import random
import threading
import time

import modal

APP_NAME = "hydrastream-w2w-llm-v4"
VOL_NAME = "hydrastream-vol"
VOL_ROOT = "/vol/w2w_llm_v4"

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
N_SEEN, N_UNSEEN = 16, 8
N_VAL = N_SEEN + N_UNSEEN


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
def run(model_a: str = "Qwen/Qwen2.5-0.5B", model_b: str = "Qwen/Qwen2.5-1.5B") -> dict:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t_start = time.time()
    run_dir = f"{VOL_ROOT}/unseen_vals_v4"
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
    N_TRAIN, N_TEST_SEEN, N_TEST_UNSEEN = 320, 20, 40
    N_UNLABELED_RIDGE = 10_000
    CART_STEPS, TRANS_STEPS = 100, 500
    CART_GROUP, TRANS_BS = 64, 32
    log(f"v4 Open-Vocab Unseen Values | A={model_a} | B={model_b} | seen={N_SEEN} unseen={N_UNSEEN} vals/rel")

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
    L_read_a, L_read_b = 4, 4
    L_write_a, L_write_b = nL_a - 4, nL_b - 4
    log(f"Loaded. A: d={D_a}, R={L_read_a}, W={L_write_a} | B: d={D_b}, R={L_read_b}, W={L_write_b}")

    # Single-token candidates: first 16 = SEEN, last 8 = STRICTLY UNSEEN
    rel_vals: list[list[str]] = []
    for _, _, _, _, vals in RELATIONS:
        ok = [v for v in vals
              if len(tok_a.encode(" " + v, add_special_tokens=False)) == 1
              and len(tok_b.encode(" " + v, add_special_tokens=False)) == 1]
        assert len(ok) >= N_VAL
        rel_vals.append(ok[:N_VAL])

    def cand_ids(tok) -> torch.Tensor:
        return torch.tensor([[tok.encode(" " + v, add_special_tokens=False)[0] for v in vs] for vs in rel_vals], device=dev)

    cand_a, cand_b = cand_ids(tok_a), cand_ids(tok_b)

    # Strictly disjoint entity pools
    rng = random.Random(4040)
    taken: set[str] = set()
    test_unseen_names = make_names(rng, N_TEST_UNSEEN * F_Q, taken)
    test_seen_names = make_names(rng, N_TEST_SEEN * F_Q, taken)
    train_pool = make_names(rng, 4000, taken)
    ridge_names = make_names(rng, N_UNLABELED_RIDGE, taken)

    def make_world(names: list[str], val_pool: list[int]) -> list[tuple[str, int, int]]:
        r = rng.randrange(len(RELATIONS))
        vals = rng.sample(val_pool, F_Q)
        return [(n, r, v) for n, v in zip(names, vals)]

    seen_pool = list(range(N_SEEN))
    unseen_pool = list(range(N_SEEN, N_VAL))

    train_worlds = [make_world(rng.sample(train_pool, F_Q), seen_pool) for _ in range(N_TRAIN)]
    test_seen_worlds = [make_world(test_seen_names[i * F_Q:(i + 1) * F_Q], seen_pool) for i in range(N_TEST_SEEN)]
    test_unseen_worlds = [make_world(test_unseen_names[i * F_Q:(i + 1) * F_Q], unseen_pool) for i in range(N_TEST_UNSEEN)]

    def build_prompt_and_ent_pos(name: str, r: int, tok) -> tuple[list[int], int]:
        _, pre, _, suf, _ = RELATIONS[r]
        prefix_ids = tok.encode(pre + name, add_special_tokens=True)
        full_ids = tok.encode(pre + name + suf, add_special_tokens=True)
        return full_ids, len(prefix_ids) - 1

    def tokenize_prompts(items: list[tuple[str, int]], tok):
        seqs, epos = [], []
        for n, r in items:
            ids, ep = build_prompt_and_ent_pos(n, r, tok)
            seqs.append(ids); epos.append(ep)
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

    tr_a = tokenize_worlds(train_worlds, tok_a, cand_a)
    te_s_a = tokenize_worlds(test_seen_worlds, tok_a, cand_a)
    te_u_a = tokenize_worlds(test_unseen_worlds, tok_a, cand_a)
    tr_b = tokenize_worlds(train_worlds, tok_b, cand_b)
    te_s_b = tokenize_worlds(test_seen_worlds, tok_b, cand_b)
    te_u_b = tokenize_worlds(test_unseen_worlds, tok_b, cand_b)

    # ---------------- Step 1: Closed-form Unlabeled W_k, W_v_lmhead, W_v_hidden ----------------
    def solve_ridge(X: torch.Tensor, Y: torch.Tensor, reg_scale: float = 1e-2) -> torch.Tensor:
        Xd, Yd = X.double(), Y.double()
        lam = reg_scale * (Xd.pow(2).sum() / Xd.shape[1])
        return torch.linalg.solve(Xd.T @ Xd + lam * torch.eye(Xd.shape[1], device=X.device, dtype=torch.float64), Xd.T @ Yd).float()

    @torch.no_grad()
    def extract_read_and_write(model, items: list[tuple[str, int]], tok, l_read: int, l_write: int, bs: int = 256):
        ids_all, am_all, last_all, epos_all = tokenize_prompts(items, tok)
        r_buf, w_buf = [], []
        for i in range(0, ids_all.shape[0], bs):
            ids, am, lp, ep = ids_all[i:i + bs], am_all[i:i + bs], last_all[i:i + bs], epos_all[i:i + bs]
            hs = model.model(input_ids=ids, attention_mask=am, output_hidden_states=True, use_cache=False).hidden_states
            ar = torch.arange(ids.shape[0], device=dev)
            r_buf.append(hs[l_read][ar, ep].float())
            w_buf.append(hs[l_write][ar, lp].float())
        return torch.cat(r_buf, 0), torch.cat(w_buf, 0)

    t_r = time.time()
    ridge_items = [(n, i % len(RELATIONS)) for i, n in enumerate(ridge_names)]
    ridge_rels_t = torch.tensor([r for _, r in ridge_items], device=dev)

    Ha_read, Ha_write = extract_read_and_write(m_a, ridge_items, tok_a, L_read_a, L_write_a)
    Hb_read, Hb_write = extract_read_and_write(m_b, ridge_items, tok_b, L_read_b, L_write_b)

    mu_rel_a = torch.stack([Ha_read[ridge_rels_t == r].mean(0) for r in range(len(RELATIONS))])
    mu_rel_b = torch.stack([Hb_read[ridge_rels_t == r].mean(0) for r in range(len(RELATIONS))])
    W_k = solve_ridge(Ha_read - mu_rel_a[ridge_rels_t], Hb_read - mu_rel_b[ridge_rels_t], reg_scale=1e-2)

    # W_v_hidden: closed-form Ridge on late-layer residual states (centered globally)
    W_v_hidden = solve_ridge(Ha_write - Ha_write.mean(0), Hb_write - Hb_write.mean(0), reg_scale=1e-2)

    # W_v_lmhead: closed-form Ridge directly from lm_head_A -> lm_head_B (ALL 151,936 tokens, ZERO data!)
    Ea = m_a.lm_head.weight.float()
    Eb = m_b.lm_head.weight.float()
    W_v_lmhead = solve_ridge(Ea - Ea.mean(0), Eb - Eb.mean(0), reg_scale=1e-2)
    r2_lmhead = 1.0 - ((Ea - Ea.mean(0)) @ W_v_lmhead - (Eb - Eb.mean(0))).pow(2).sum().item() / (Eb - Eb.mean(0)).pow(2).sum().item()
    log(f"[Unlabeled Ridges in {time.time() - t_r:.1f}s] W_k, W_v_hidden, W_v_lmhead (151,936 toks, R2={r2_lmhead:.3f}) ready.")

    # ---------------- Decoupled Injector ----------------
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

    inj_a = DecoupledInjector(m_a, L_read_a, L_write_a, mu_rel_a)
    inj_b = DecoupledInjector(m_b, L_read_b, L_write_b, mu_rel_b)

    def last_logits(model, inj, ids, am, last, epos, rel, K=None, V=None) -> torch.Tensor:
        inj.last, inj.epos, inj.rel, inj.K, inj.V = last, epos, rel, K, V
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

    # ---------------- Step 2: Train Cartridges on A ----------------
    def train_carts(model, inj, d, D, seed: int, tag: str):
        N = d["ids"].shape[0]
        Ks, Vs, acc_r, acc_f = [], [], [], []
        for gi, g0 in enumerate(range(0, N, CART_GROUP)):
            idx = torch.arange(g0, min(N, g0 + CART_GROUP), device=dev)
            G = idx.numel()
            gen = torch.Generator(device=dev).manual_seed(seed + gi)
            keys = nn.Parameter(torch.randn(G, N_SLOTS, D, device=dev, generator=gen) * 0.05)
            vals = nn.Parameter(torch.zeros(G, N_SLOTS, D, device=dev))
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
            Ks.append(keys.detach().float().cpu()); Vs.append(vals.detach().float().cpu())
            acc_r.append(r * G); acc_f.append(f_ * G)
            log(f"  [{tag}] group {gi + 1}/{math.ceil(N / CART_GROUP)} | loss={loss.item():.3f} | acc={100 * r:.1f}%")
        return torch.cat(Ks), torch.cat(Vs), sum(acc_r) / N, sum(acc_f) / N

    tr_K, tr_V, _, _ = train_carts(m_a, inj_a, tr_a, D_a, 1000, "A-train(seen16)")
    te_s_K, te_s_V, te_s_r, te_s_f = train_carts(m_a, inj_a, te_s_a, D_a, 4000, "A-test(seen16)")
    te_u_K, te_u_V, te_u_r, te_u_f = train_carts(m_a, inj_a, te_u_a, D_a, 5000, "A-test(UNSEEN8)")
    tr_K, tr_V = tr_K.to(dev), tr_V.to(dev)
    te_s_K, te_s_V = te_s_K.to(dev), te_s_V.to(dev)
    te_u_K, te_u_V = te_u_K.to(dev), te_u_V.to(dev)

    @torch.no_grad()
    def eval_on_b(Kb_all, Vb_all, d) -> tuple[float, float]:
        N = d["ids"].shape[0]
        rs, fs = 0.0, 0.0
        for g0 in range(0, N, TRANS_BS):
            idx = torch.arange(g0, min(N, g0 + TRANS_BS), device=dev)
            K = None if Kb_all is None else expand(Kb_all[idx])
            V = None if Vb_all is None else expand(Vb_all[idx])
            logits = last_logits(
                m_b, inj_b, flat(d["ids"], idx), flat(d["am"], idx),
                flat(d["last"], idx), flat(d["epos"], idx), flat(d["rel"], idx), K, V,
            )
            r, f_ = accs(logits, d, idx)
            rs += r * idx.numel(); fs += f_ * idx.numel()
        return rs / N, fs / N

    results: dict[str, dict] = {}

    def record(name: str, seen_rf: tuple[float, float], unseen_rf: tuple[float, float], **extra) -> None:
        results[name] = {
            "seen_vals_restricted": seen_rf[0], "seen_vals_full": seen_rf[1],
            "UNSEEN_vals_restricted": unseen_rf[0], "UNSEEN_vals_full": unseen_rf[1],
            **extra,
        }
        save_json(f"{run_dir}/arm_{name}.json", results[name])
        log(
            f"==> {name:26s} | SEEN_vals={100*seen_rf[0]:5.1f}% (full {100*seen_rf[1]:5.1f}%) "
            f"| UNSEEN_vals={100*unseen_rf[0]:5.1f}% (full {100*unseen_rf[1]:5.1f}%)"
        )

    record("B_base", eval_on_b(None, None, te_s_b), eval_on_b(None, None, te_u_b))
    record("A_source", (te_s_r, te_s_f), (te_u_r, te_u_f))

    # ---------------- Arm 1 & 2: ZERO-TRAIN Closed-Form V (lmhead Ridge & hidden Ridge) ----------------
    def eval_zero_train_v(name: str, W_v: torch.Tensor) -> float:
        # Pick scalar gain alpha ONLY on 16 train worlds (seen values, zero unseen leakage!)
        best_a, best_acc = 1.0, -1.0
        for a in (0.5, 1.0, 1.5, 2.0, 3.0, 4.0):
            with torch.no_grad():
                r_tr, _ = eval_on_b(tr_K[:16] @ W_k, (tr_V[:16] @ W_v) * a,
                                    {k: v[:16] for k, v in tr_b.items()})
            if r_tr > best_acc:
                best_acc, best_a = r_tr, a
        with torch.no_grad():
            s_rf = eval_on_b(te_s_K @ W_k, (te_s_V @ W_v) * best_a, te_s_b)
            u_rf = eval_on_b(te_u_K @ W_k, (te_u_V @ W_v) * best_a, te_u_b)
        record(name, s_rf, u_rf, alpha=best_a)
        return best_a

    alpha_lm = eval_zero_train_v("zero_train_lmhead_V", W_v_lmhead)
    eval_zero_train_v("zero_train_hidden_V", W_v_hidden)

    # ---------------- Arm 3 & 4: Functional V (Scratch vs lm_head-Anchored) ----------------
    def train_func_v(name: str, init_W: torch.Tensor | None, anchor_lam: float) -> None:
        torch.manual_seed(1)
        v_lin = nn.Linear(D_a, D_b).to(dev)
        ref_w = None
        if init_W is not None:
            with torch.no_grad():
                v_lin.weight.copy_(init_W.T)
                v_lin.bias.zero_()
            ref_w = init_W.T.detach().clone()

        opt = torch.optim.AdamW(v_lin.parameters(), lr=2e-3, weight_decay=1e-2 if ref_w is None else 0.0)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=TRANS_STEPS)
        for step in range(1, TRANS_STEPS + 1):
            v_lin.train()
            idx = torch.randint(0, N_TRAIN, (TRANS_BS,), device=dev)
            Kb, Vb = tr_K[idx] @ W_k, v_lin(tr_V[idx])
            logits = last_logits(
                m_b, inj_b, flat(tr_b["ids"], idx), flat(tr_b["am"], idx),
                flat(tr_b["last"], idx), flat(tr_b["epos"], idx), flat(tr_b["rel"], idx),
                expand(Kb), expand(Vb),
            )
            loss = F.cross_entropy(logits, flat(tr_b["y"], idx))
            if ref_w is not None and anchor_lam > 0.0:
                loss = loss + anchor_lam * (v_lin.weight - ref_w).pow(2).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(v_lin.parameters(), 1.0)
            opt.step(); sched.step()
            if step in (250, TRANS_STEPS):
                v_lin.eval()
                with torch.no_grad():
                    u_r, u_f = eval_on_b(te_u_K @ W_k, v_lin(te_u_V), te_u_b)
                log(f"  [{name}] step {step}/{TRANS_STEPS} | loss={loss.item():.3f} | UNSEEN_vals={100*u_r:.1f}% (full {100*u_f:.1f}%)")
        v_lin.eval()
        with torch.no_grad():
            s_rf = eval_on_b(te_s_K @ W_k, v_lin(te_s_V), te_s_b)
            u_rf = eval_on_b(te_u_K @ W_k, v_lin(te_u_V), te_u_b)
        record(name, s_rf, u_rf, anchor_lam=anchor_lam)

    train_func_v("func_V_scratch", init_W=None, anchor_lam=0.0)
    train_func_v("lmhead_anchored_func_V", init_W=W_v_lmhead * alpha_lm, anchor_lam=10.0)

    summary = {
        "run": "unseen_vals_v4",
        "model_a": model_a,
        "model_b": model_b,
        "r2_lmhead": r2_lmhead,
        "wall_s": time.time() - t_start,
        "arms": results,
    }
    save_json(f"{run_dir}/summary.json", summary)
    stop.set()
    vol.commit()
    log("DONE v4.")
    return summary


@app.local_entrypoint()
def main(spawn: bool = False) -> None:
    if spawn:
        fc = run.spawn()
        print(f"Spawned v4 function call: {fc.object_id}")
    else:
        print(json.dumps(run.remote(), indent=2))
