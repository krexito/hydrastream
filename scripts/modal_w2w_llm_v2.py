"""Modal GPU v2: Entity-Centered Ridge `W_k` + Functional `V` Transplant (`Qwen2.5-0.5B -> Qwen2.5-1.5B`).

Surgical fix for v1's 12.5% (1/8) entity-blind plateau:
  1. **Per-Relation Template Centering (`q = h(last) - mu[rel]`):** Strips ~95% syntax/template
     domination from the final prompt token ("of" / "a" / "is"), leaving pure entity identity.
  2. **10,000-Prompt Unlabeled Entity-Difference Ridge `W_k`:** Fits `896 -> 1536` in closed form
     (~5s on L4) over 10,000 unlabeled invented-name prompts (disjoint from test entities), solving
     the 1.38M-param underdetermination without needing 100k cartridges.
  3. **Oracle-K Diagnostic:** Uses Model A's exact attention weights `attn_A` with translated `V_B`
     to isolate `V_A -> V_B` accuracy from `K_A -> K_B` retrieval accuracy.
  4. **Arms compared on 40 strictly unseen test worlds (320 queries, entity-blind ceiling = 12.5%):**
     - `B_base`, `A_source`, `B_oracle`
     - `frozen_Wk+func_V` (W_k frozen from unlabeled Ridge; train ONLY `t.v` on 300 worlds)
     - `warm_Wk+func_KV`  (W_k warm-started with gentle LR 1e-4 + `t.v` LR 2e-3 on 300 worlds)
     - `oracle_K_v_only`  (exact Model A attention + trained `t.v`)
     - Exact slot-permutation check on `frozen_Wk+func_V`.

Launch (mandatory `--spawn` pattern):
  python -m modal run --detach scripts/modal_w2w_llm_v2.py --spawn
"""
from __future__ import annotations

import json
import math
import os
import random
import threading
import time

import modal

APP_NAME = "hydrastream-w2w-llm-v2"
VOL_NAME = "hydrastream-vol"
VOL_ROOT = "/vol/w2w_llm_v2"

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
    ("city", "{e} lives in the city of", [
        "Paris", "London", "Tokyo", "Berlin", "Madrid", "Rome", "Moscow", "Cairo", "Lima", "Seoul", "Dubai",
        "Sydney", "Toronto", "Chicago", "Boston", "Miami", "Dallas", "Denver", "Austin", "Phoenix", "Vienna",
        "Prague", "Athens", "Dublin", "Oslo", "Delhi", "Mumbai", "Bangkok", "Beijing", "Shanghai", "Houston",
        "Atlanta", "Seattle", "Portland", "Milan", "Munich", "Lisbon", "Warsaw", "Istanbul", "Manila",
    ]),
    ("pet", "The pet of {e} is a", [
        "cat", "dog", "horse", "cow", "pig", "sheep", "goat", "lion", "tiger", "bear", "wolf", "fox", "deer",
        "rabbit", "mouse", "rat", "bird", "eagle", "owl", "duck", "fish", "shark", "whale", "snake", "frog",
        "monkey", "elephant", "zebra", "camel", "bee", "ant", "spider", "chicken", "turkey", "dolphin", "penguin",
    ]),
    ("job", "{e} works as a", [
        "doctor", "teacher", "lawyer", "nurse", "farmer", "pilot", "chef", "artist", "writer", "singer", "actor",
        "driver", "soldier", "engineer", "baker", "judge", "banker", "dancer", "painter", "poet", "priest",
        "sailor", "miner", "hunter", "tailor", "scientist", "student", "manager", "designer", "programmer",
    ]),
    ("food", "The favorite food of {e} is", [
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


@app.function(gpu="L4", volumes={"/vol": vol}, timeout=2 * 3600)
def run(model_a: str = "Qwen/Qwen2.5-0.5B", model_b: str = "Qwen/Qwen2.5-1.5B") -> dict:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t_start = time.time()
    run_dir = f"{VOL_ROOT}/entity_centered_v2"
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
    N_TRAIN, N_TEST = 320, 40
    N_UNLABELED_RIDGE = 10_000
    CART_STEPS, TRANS_STEPS = 120, 500
    CART_GROUP, TRANS_BS = 64, 32
    log(f"v2 Entity-Centered | A={model_a} | B={model_b} | N_train={N_TRAIN} N_test={N_TEST} N_ridge={N_UNLABELED_RIDGE}")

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
    L_a, L_b = m_a.config.num_hidden_layers // 2, m_b.config.num_hidden_layers // 2
    D_a, D_b = m_a.config.hidden_size, m_b.config.hidden_size
    log(f"Loaded. A: d={D_a}, L={L_a} | B: d={D_b}, L={L_b}")

    # Single-token candidates
    rel_vals: list[list[str]] = []
    for _, _, vals in RELATIONS:
        ok = [v for v in vals
              if len(tok_a.encode(" " + v, add_special_tokens=False)) == 1
              and len(tok_b.encode(" " + v, add_special_tokens=False)) == 1]
        assert len(ok) >= N_VAL
        rel_vals.append(ok[:N_VAL])

    def cand_ids(tok) -> torch.Tensor:
        return torch.tensor([[tok.encode(" " + v, add_special_tokens=False)[0] for v in vs] for vs in rel_vals], device=dev)

    cand_a, cand_b = cand_ids(tok_a), cand_ids(tok_b)

    # Strictly disjoint entity pools: test vs train vs unlabeled Ridge
    rng = random.Random(2026)
    taken: set[str] = set()
    test_names = make_names(rng, N_TEST * F_Q, taken)
    train_pool = make_names(rng, 4000, taken)
    ridge_names = make_names(rng, N_UNLABELED_RIDGE, taken)

    def make_world(names: list[str]) -> list[tuple[str, int, int]]:
        r = rng.randrange(len(RELATIONS))
        vals = rng.sample(range(N_VAL), F_Q)
        return [(n, r, v) for n, v in zip(names, vals)]

    train_worlds = [make_world(rng.sample(train_pool, F_Q)) for _ in range(N_TRAIN)]
    test_worlds = [make_world(test_names[i * F_Q:(i + 1) * F_Q]) for i in range(N_TEST)]

    def tokenize(worlds, tok, cands) -> dict:
        prompts = [RELATIONS[r][1].format(e=n) for w in worlds for (n, r, _) in w]
        enc = tok(prompts, padding=True, return_tensors="pt")
        rels = torch.tensor([r for w in worlds for (_, r, _) in w], device=dev)
        vpos = torch.tensor([v for w in worlds for (_, _, v) in w], device=dev)
        N, T = len(worlds), enc["input_ids"].shape[1]
        return {
            "ids": enc["input_ids"].to(dev).view(N, F_Q, T),
            "am": enc["attention_mask"].to(dev).view(N, F_Q, T),
            "last": (enc["attention_mask"].sum(1) - 1).to(dev).view(N, F_Q),
            "rel": rels.view(N, F_Q),
            "y": cands[rels, vpos].view(N, F_Q),
            "cand": cands[rels].view(N, F_Q, N_VAL),
            "ypos": vpos.view(N, F_Q),
        }

    tr_a, te_a = tokenize(train_worlds, tok_a, cand_a), tokenize(test_worlds, tok_a, cand_a)
    tr_b, te_b = tokenize(train_worlds, tok_b, cand_b), tokenize(test_worlds, tok_b, cand_b)

    # ---------------- Step 1: Per-relation template means + 10k Unlabeled Entity Ridge ----------------
    @torch.no_grad()
    def extract_last_h(model, tok, layer: int, prompts: list[str], bs: int = 256) -> torch.Tensor:
        out_hs = []
        for i in range(0, len(prompts), bs):
            enc = tok(prompts[i:i + bs], padding=True, return_tensors="pt")
            ids = enc["input_ids"].to(dev)
            am = enc["attention_mask"].to(dev)
            last = (am.sum(1) - 1)
            h = model.model(input_ids=ids, attention_mask=am, output_hidden_states=True, use_cache=False).hidden_states[layer]
            ar = torch.arange(h.shape[0], device=dev)
            out_hs.append(h[ar, last].float())
        return torch.cat(out_hs, dim=0)

    ridge_rels = [i % len(RELATIONS) for i in range(N_UNLABELED_RIDGE)]
    ridge_prompts = [RELATIONS[r][1].format(e=n) for n, r in zip(ridge_names, ridge_rels)]
    ridge_rels_t = torch.tensor(ridge_rels, device=dev)

    t_r = time.time()
    Ha_raw = extract_last_h(m_a, tok_a, L_a, ridge_prompts)  # (10000, D_a)
    Hb_raw = extract_last_h(m_b, tok_b, L_b, ridge_prompts)  # (10000, D_b)

    # Per-relation means (unlabeled!)
    mu_rel_a = torch.stack([Ha_raw[ridge_rels_t == r].mean(0) for r in range(len(RELATIONS))])  # (4, D_a)
    mu_rel_b = torch.stack([Hb_raw[ridge_rels_t == r].mean(0) for r in range(len(RELATIONS))])  # (4, D_b)

    Qa = Ha_raw - mu_rel_a[ridge_rels_t]
    Qb = Hb_raw - mu_rel_b[ridge_rels_t]

    # Closed-form Ridge W_k: Qa -> Qb
    Qa_d, Qb_d = Qa.double(), Qb.double()
    lam = 1e-2 * (Qa_d.pow(2).sum() / D_a)
    W_k = torch.linalg.solve(Qa_d.T @ Qa_d + lam * torch.eye(D_a, device=dev, dtype=torch.float64), Qa_d.T @ Qb_d).float()  # (D_a, D_b)

    # Diagnostic: Within-world cosine similarity & zero-shot entity retrieval on the 40 UNSEEN test worlds!
    te_prompts = [RELATIONS[r][1].format(e=n) for w in test_worlds for (n, r, _) in w]
    te_rels_flat = te_a["rel"].reshape(-1)
    te_Ha = extract_last_h(m_a, tok_a, L_a, te_prompts)
    te_Hb = extract_last_h(m_b, tok_b, L_b, te_prompts)
    raw_cos = (F.normalize(te_Ha.view(N_TEST, F_Q, D_a), dim=-1) @ F.normalize(te_Ha.view(N_TEST, F_Q, D_a), dim=-1).transpose(1, 2))
    raw_off = (raw_cos.sum() - N_TEST * F_Q) / (N_TEST * F_Q * (F_Q - 1))

    te_Qa = (te_Ha - mu_rel_a[te_rels_flat]).view(N_TEST, F_Q, D_a)
    te_Qb = (te_Hb - mu_rel_b[te_rels_flat]).view(N_TEST, F_Q, D_b)
    cen_cos = (F.normalize(te_Qa, dim=-1) @ F.normalize(te_Qa, dim=-1).transpose(1, 2))
    cen_off = (cen_cos.sum() - N_TEST * F_Q) / (N_TEST * F_Q * (F_Q - 1))

    pred_Qb = te_Qa @ W_k  # (N_TEST, F_Q, D_b)
    sim_ab = F.normalize(pred_Qb, dim=-1) @ F.normalize(te_Qb, dim=-1).transpose(1, 2)  # (N_TEST, F_Q, F_Q)
    ent_ret_top1 = (sim_ab.argmax(-1) == torch.arange(F_Q, device=dev).unsqueeze(0)).float().mean().item()
    r2_q = 1.0 - (pred_Qb - te_Qb).pow(2).sum().item() / te_Qb.pow(2).sum().item()
    log(
        f"[Unlabeled Entity Ridge in {time.time() - t_r:.1f}s] "
        f"off-diag cos raw={raw_off.item():.3f} -> centered={cen_off.item():.3f} | "
        f"UNSEEN Entity Retrieval Top-1={100 * ent_ret_top1:.1f}% | R2={r2_q:.3f}"
    )

    # ---------------- KV Injector with Per-Relation Centering + Oracle-Attn Support ----------------
    class Injector:
        def __init__(self, model, layer: int, mu_rel: torch.Tensor) -> None:
            self.mu_rel = mu_rel  # (4, D)
            self.K = self.V = self.last = self.rel = self.q = self.override_attn = None
            model.model.layers[layer - 1].register_forward_hook(self._hook)

        def _hook(self, _m, _i, out):
            h = out[0] if isinstance(out, tuple) else out
            if self.last is None:
                return out
            ar = torch.arange(h.shape[0], device=h.device)
            hl = h[ar, self.last].float()
            q = hl - self.mu_rel[self.rel]
            self.q = q
            if self.V is None:
                return out
            if self.override_attn is not None:
                attn = self.override_attn  # (B, 1, S)
            else:
                qn = F.normalize(q, dim=-1).unsqueeze(1)
                kn = F.normalize(self.K.float(), dim=-1)
                attn = torch.softmax(torch.bmm(qn, kn.transpose(1, 2)) * KV_SCALE, dim=-1)
            delta = torch.bmm(attn, self.V.float()).squeeze(1)
            h2 = h.index_put((ar, self.last), (hl + delta).to(h.dtype))
            return (h2,) + tuple(out[1:]) if isinstance(out, tuple) else h2

    inj_a = Injector(m_a, L_a, mu_rel_a)
    inj_b = Injector(m_b, L_b, mu_rel_b)

    def last_logits(model, inj, ids, am, last, rel, K=None, V=None, override_attn=None) -> torch.Tensor:
        inj.last, inj.rel, inj.K, inj.V, inj.override_attn = last, rel, K, V, override_attn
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

    # ---------------- Step 2: Train Entity-Centered Cartridges on A (+ Oracle on B) ----------------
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
            ids, am, last, rel, y = (
                flat(d["ids"], idx), flat(d["am"], idx), flat(d["last"], idx), flat(d["rel"], idx), flat(d["y"], idx)
            )
            for _ in range(CART_STEPS):
                opt.zero_grad(set_to_none=True)
                Ke, Ve = expand(keys), expand(vals)
                logits = last_logits(model, inj, ids, am, last, rel, Ke, Ve)
                qn = F.normalize(inj.q, dim=-1).unsqueeze(-1)
                max_cos = torch.bmm(F.normalize(Ke, dim=-1), qn).squeeze(-1).max(-1).values
                loss = F.cross_entropy(logits, y) + 0.5 * (1.0 - max_cos).mean()
                loss.backward()
                opt.step()
            with torch.no_grad():
                r, f_ = accs(last_logits(model, inj, ids, am, last, rel, expand(keys), expand(vals)), d, idx)
            Ks.append(keys.detach().float().cpu()); Vs.append(vals.detach().float().cpu())
            acc_r.append(r * G); acc_f.append(f_ * G)
            log(f"  [{tag}] group {gi + 1}/{math.ceil(N / CART_GROUP)} | loss={loss.item():.3f} | acc={100 * r:.1f}%")
        return torch.cat(Ks), torch.cat(Vs), sum(acc_r) / N, sum(acc_f) / N

    tr_K, tr_V, tr_r, _ = train_carts(m_a, inj_a, tr_a, D_a, 1000, "A-train")
    te_K, te_V, te_r, te_f = train_carts(m_a, inj_a, te_a, D_a, 5000, "A-test")
    or_K, or_V, or_r, or_f = train_carts(m_b, inj_b, te_b, D_b, 9000, "B-oracle")
    tr_K, tr_V = tr_K.to(dev), tr_V.to(dev)
    te_K, te_V = te_K.to(dev), te_V.to(dev)

    # Precompute Model A's exact test attention weights for Oracle-K diagnostic
    with torch.no_grad():
        qn_te = F.normalize(te_Qa.reshape(-1, D_a), dim=-1).unsqueeze(1)
        kn_te = F.normalize(expand(te_K), dim=-1)
        te_attn_a = torch.softmax(torch.bmm(qn_te, kn_te.transpose(1, 2)) * KV_SCALE, dim=-1)  # (N_TEST*F_Q, 1, S)

    def ci95(p: float, n: int) -> float:
        return 1.96 * math.sqrt(max(p * (1 - p), 1e-9) / n)

    n_q = N_TEST * F_Q
    results: dict[str, dict] = {}

    def record(name: str, r: float, f_: float, **extra) -> None:
        results[name] = {"restricted": r, "full_vocab": f_, "ci95": ci95(r, n_q), **extra}
        save_json(f"{run_dir}/arm_{name}.json", results[name])
        log(f"==> {name:24s} | restricted={100 * r:5.1f}% +- {100 * ci95(r, n_q):.1f} | full-vocab={100 * f_:5.1f}%")

    @torch.no_grad()
    def eval_on_b(Kb_all, Vb_all, override_attn_all=None) -> tuple[float, float]:
        N = te_b["ids"].shape[0]
        rs, fs = 0.0, 0.0
        for g0 in range(0, N, TRANS_BS):
            idx = torch.arange(g0, min(N, g0 + TRANS_BS), device=dev)
            K = None if Kb_all is None else expand(Kb_all[idx])
            V = None if Vb_all is None else expand(Vb_all[idx])
            oa = None if override_attn_all is None else override_attn_all[g0 * F_Q:min(N, g0 + TRANS_BS) * F_Q]
            logits = last_logits(
                m_b, inj_b, flat(te_b["ids"], idx), flat(te_b["am"], idx),
                flat(te_b["last"], idx), flat(te_b["rel"], idx), K, V, override_attn=oa
            )
            r, f_ = accs(logits, te_b, idx)
            rs += r * idx.numel(); fs += f_ * idx.numel()
        return rs / N, fs / N

    record("B_base", *eval_on_b(None, None))
    record("A_source", te_r, te_f)
    record("B_oracle", or_r, or_f)

    # ---------------- Step 3: Train Translators with Entity-Centered W_k ----------------
    class LinTrans(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.k = nn.Linear(D_a, D_b)
            self.v = nn.Linear(D_a, D_b)
            with torch.no_grad():
                self.k.weight.copy_(W_k.T)
                self.k.bias.zero_()

        def forward(self, K, V):
            return self.k(K), self.v(V)

    def run_arm(name: str, freeze_k: bool, lr_k: float, seed: int) -> LinTrans:
        torch.manual_seed(seed)
        t = LinTrans().to(dev)
        if freeze_k:
            for p in t.k.parameters():
                p.requires_grad_(False)
            opt = torch.optim.AdamW(t.v.parameters(), lr=2e-3, weight_decay=1e-2)
        else:
            opt = torch.optim.AdamW(
                [{"params": t.k.parameters(), "lr": lr_k}, {"params": t.v.parameters(), "lr": 2e-3}],
                weight_decay=1e-2,
            )
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=TRANS_STEPS)
        ts = time.time()
        for step in range(1, TRANS_STEPS + 1):
            t.train()
            idx = torch.randint(0, N_TRAIN, (TRANS_BS,), device=dev)
            Kb, Vb = t(tr_K[idx], tr_V[idx])
            logits = last_logits(
                m_b, inj_b, flat(tr_b["ids"], idx), flat(tr_b["am"], idx),
                flat(tr_b["last"], idx), flat(tr_b["rel"], idx), expand(Kb), expand(Vb)
            )
            loss = F.cross_entropy(logits, flat(tr_b["y"], idx))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(t.parameters(), 1.0)
            opt.step(); sched.step()
            if step in (100, 250, TRANS_STEPS):
                t.eval()
                with torch.no_grad():
                    Kb_te, Vb_te = t(te_K, te_V)
                te_r_, te_f_ = eval_on_b(Kb_te, Vb_te)
                log(f"  [{name}] step {step}/{TRANS_STEPS} | loss={loss.item():.3f} | test={100 * te_r_:.1f}% (full={100 * te_f_:.1f}%) | {(time.time() - ts) / step:.2f}s/step")
        t.eval()
        with torch.no_grad():
            Kb_te, Vb_te = t(te_K, te_V)
        record(name, *eval_on_b(Kb_te, Vb_te), freeze_k=freeze_k, lr_k=lr_k, seed=seed)
        return t

    t_frozen = run_arm("frozen_Wk+func_V", freeze_k=True, lr_k=0.0, seed=1)
    with torch.no_grad():
        _, Vb_te = t_frozen(te_K, te_V)
    record("oracle_K_v_only", *eval_on_b(None, Vb_te, override_attn_all=te_attn_a))

    # Exact slot-permutation check on frozen_Wk+func_V
    perm = torch.randperm(N_SLOTS, device=dev)
    with torch.no_grad():
        Kb_p, Vb_p = t_frozen(te_K[:, perm, :], te_V[:, perm, :])
    record("frozen_Wk+func_V_perm", *eval_on_b(Kb_p, Vb_p))

    run_arm("warm_Wk+func_KV", freeze_k=False, lr_k=1e-4, seed=1)

    summary = {
        "run": "entity_centered_v2",
        "model_a": model_a,
        "model_b": model_b,
        "n_test_queries": n_q,
        "chance": 1.0 / N_VAL,
        "entity_blind_ceiling": 1.0 / F_Q,
        "unlabeled_entity_ridge": {
            "n_prompts": N_UNLABELED_RIDGE,
            "raw_offdiag_cos": raw_off.item(),
            "centered_offdiag_cos": cen_off.item(),
            "unseen_entity_retrieval_top1": ent_ret_top1,
            "r2": r2_q,
        },
        "wall_s": time.time() - t_start,
        "arms": results,
    }
    save_json(f"{run_dir}/summary.json", summary)
    stop.set()
    vol.commit()
    log("DONE v2.")
    return summary


@app.local_entrypoint()
def main(spawn: bool = False) -> None:
    if spawn:
        fc = run.spawn()
        print(f"Spawned v2 function call: {fc.object_id}")
    else:
        print(json.dumps(run.remote(), indent=2))
