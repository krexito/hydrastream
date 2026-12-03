"""Modal GPU v3: Decoupled Entity-Pos Read (`K`) + Late-Layer Write (`V`) (`Qwen2.5-0.5B -> Qwen2.5-1.5B`).

Pushes v2's 44.1% full-vocab zero-shot weight transplant (`69.4% K * 68.8% V`) toward 80%+:
  1. **Entity-Position Read (`ent_pos`) + Unlabeled Layer Selection:** Read `q` at the exact last
     token of the invented entity `{e}` (instead of final syntax token `"of"`), centered by the
     unlabeled entity mean, and select `(L_read_A, L_read_B)` blindly on an unlabeled Ridge val split.
  2. **Late-Layer Write (`L_write = n_layers - 4`):** Inject `V` at layer `20/24` (0.5B) and `24/28`
     (1.5B) — strictly acyclic (`L_read < L_write`), ~3x faster backprop, and far more linear `V_A -> V_B`.
  3. **Scale to `N_TRAIN = 640` worlds + compare `full_rank_V` vs `low_rank_V (r=128)` + `oracle_K_v_only`.**

Launch (mandatory `--spawn` pattern):
  python -m modal run --detach scripts/modal_w2w_llm_v3.py --spawn
"""
from __future__ import annotations

import json
import math
import os
import random
import threading
import time

import modal

APP_NAME = "hydrastream-w2w-llm-v3"
VOL_NAME = "hydrastream-vol"
VOL_ROOT = "/vol/w2w_llm_v3"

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


@app.function(gpu="L4", volumes={"/vol": vol}, timeout=2 * 3600)
def run(model_a: str = "Qwen/Qwen2.5-0.5B", model_b: str = "Qwen/Qwen2.5-1.5B") -> dict:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t_start = time.time()
    run_dir = f"{VOL_ROOT}/decoupled_v3"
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
    N_TRAIN, N_TEST = 640, 40
    N_UNLABELED_RIDGE = 10_000
    N_UNLABELED_VAL = 640   # 80 unlabeled 8-entity worlds for blind layer selection
    CART_STEPS, TRANS_STEPS = 100, 700
    CART_GROUP, TRANS_BS = 64, 32
    log(f"v3 Decoupled Read@ent_pos + Write@late | A={model_a} | B={model_b} | N_train={N_TRAIN} N_test={N_TEST}")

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
    log(f"Loaded. A: d={D_a}, nL={nL_a}, L_write={L_write_a} | B: d={D_b}, nL={nL_b}, L_write={L_write_b}")

    # Single-token candidates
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

    # Strictly disjoint entity pools: test vs train vs unlabeled Ridge vs unlabeled val
    rng = random.Random(3030)
    taken: set[str] = set()
    test_names = make_names(rng, N_TEST * F_Q, taken)
    train_pool = make_names(rng, 5000, taken)
    ridge_names = make_names(rng, N_UNLABELED_RIDGE, taken)
    val_ridge_names = make_names(rng, N_UNLABELED_VAL, taken)

    def make_world(names: list[str]) -> list[tuple[str, int, int]]:
        r = rng.randrange(len(RELATIONS))
        vals = rng.sample(range(N_VAL), F_Q)
        return [(n, r, v) for n, v in zip(names, vals)]

    train_worlds = [make_world(rng.sample(train_pool, F_Q)) for _ in range(N_TRAIN)]
    test_worlds = [make_world(test_names[i * F_Q:(i + 1) * F_Q]) for i in range(N_TEST)]

    def build_prompt_and_ent_pos(name: str, r: int, tok) -> tuple[list[int], int]:
        _, pre, _, suf, _ = RELATIONS[r]
        prefix_ids = tok.encode(pre + name, add_special_tokens=True)
        full_ids = tok.encode(pre + name + suf, add_special_tokens=True)
        ent_pos = len(prefix_ids) - 1
        return full_ids, ent_pos

    def tokenize_prompts(items: list[tuple[str, int]], tok) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        seqs, epos = [], []
        for n, r in items:
            ids, ep = build_prompt_and_ent_pos(n, r, tok)
            seqs.append(ids)
            epos.append(ep)
        max_len = max(len(s) for s in seqs)
        pad_id = tok.pad_token_id
        ids_t = torch.full((len(seqs), max_len), pad_id, dtype=torch.long)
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
            "ids": ids.view(N, F_Q, T),
            "am": am.view(N, F_Q, T),
            "last": last.view(N, F_Q),
            "epos": epos.view(N, F_Q),
            "rel": rels.view(N, F_Q),
            "y": cands[rels, vpos].view(N, F_Q),
            "cand": cands[rels].view(N, F_Q, N_VAL),
            "ypos": vpos.view(N, F_Q),
        }

    tr_a, te_a = tokenize_worlds(train_worlds, tok_a, cand_a), tokenize_worlds(test_worlds, tok_a, cand_a)
    tr_b, te_b = tokenize_worlds(train_worlds, tok_b, cand_b), tokenize_worlds(test_worlds, tok_b, cand_b)

    # ---------------- Step 1: Blind Unlabeled Layer Selection + 10k Entity Ridge W_k ----------------
    cand_layers_a = [4, 8, 12]
    cand_layers_b = [4, 8, 14]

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
    ridge_items = [(n, i % len(RELATIONS)) for i, n in enumerate(ridge_names)]
    val_items = [(n, (i // F_Q) % len(RELATIONS)) for i, n in enumerate(val_ridge_names)]
    ridge_rels_t = torch.tensor([r for _, r in ridge_items], device=dev)
    val_rels_t = torch.tensor([r for _, r in val_items], device=dev)

    Ha_dict = extract_ent_h_multi(m_a, ridge_items, tok_a, cand_layers_a)
    Hb_dict = extract_ent_h_multi(m_b, ridge_items, tok_b, cand_layers_b)
    Va_dict = extract_ent_h_multi(m_a, val_items, tok_a, cand_layers_a)
    Vb_dict = extract_ent_h_multi(m_b, val_items, tok_b, cand_layers_b)

    best_score, best_cfg = -1.0, None
    layer_grid = {}
    for la in cand_layers_a:
        mu_a = torch.stack([Ha_dict[la][ridge_rels_t == r].mean(0) for r in range(len(RELATIONS))])
        Qa = (Ha_dict[la] - mu_a[ridge_rels_t]).double()
        Qa_val = (Va_dict[la] - mu_a[val_rels_t]).view(-1, F_Q, D_a)
        lam = 1e-2 * (Qa.pow(2).sum() / D_a)
        inv = torch.linalg.inv(Qa.T @ Qa + lam * torch.eye(D_a, device=dev, dtype=torch.float64))
        for lb in cand_layers_b:
            mu_b = torch.stack([Hb_dict[lb][ridge_rels_t == r].mean(0) for r in range(len(RELATIONS))])
            Qb = (Hb_dict[lb] - mu_b[ridge_rels_t]).double()
            Qb_val = (Vb_dict[lb] - mu_b[val_rels_t]).view(-1, F_Q, D_b)
            W = (inv @ (Qa.T @ Qb)).float()
            pred = Qa_val @ W
            sim = F.normalize(pred, dim=-1) @ F.normalize(Qb_val, dim=-1).transpose(1, 2)
            top1 = (sim.argmax(-1) == torch.arange(F_Q, device=dev).unsqueeze(0)).float().mean().item()
            layer_grid[f"A{la}_B{lb}"] = round(top1, 4)
            if top1 > best_score:
                best_score = top1
                best_cfg = (la, lb, mu_a, mu_b, W)

    L_read_a, L_read_b, mu_rel_a, mu_rel_b, W_k = best_cfg
    assert L_read_a < L_write_a and L_read_b < L_write_b
    log(f"[Unlabeled Layer Screen in {time.time() - t_r:.1f}s] grid={layer_grid}")
    log(f"  ==> Selected blindly: L_read_A={L_read_a}, L_read_B={L_read_b} | Val Entity Top-1={100 * best_score:.1f}%")

    # Free multi-layer dicts
    del Ha_dict, Hb_dict, Va_dict, Vb_dict

    # Check unseen test entity retrieval Top-1 (diagnostic only)
    test_items = [(n, r) for w in test_worlds for (n, r, _) in w]
    te_Ha_ent = extract_ent_h_multi(m_a, test_items, tok_a, [L_read_a])[L_read_a]
    te_Hb_ent = extract_ent_h_multi(m_b, test_items, tok_b, [L_read_b])[L_read_b]
    te_Qa = (te_Ha_ent - mu_rel_a[te_a["rel"].reshape(-1)]).view(N_TEST, F_Q, D_a)
    te_Qb = (te_Hb_ent - mu_rel_b[te_b["rel"].reshape(-1)]).view(N_TEST, F_Q, D_b)
    sim_te = F.normalize(te_Qa @ W_k, dim=-1) @ F.normalize(te_Qb, dim=-1).transpose(1, 2)
    te_ent_top1 = (sim_te.argmax(-1) == torch.arange(F_Q, device=dev).unsqueeze(0)).float().mean().item()
    log(f"  ==> UNSEEN Test Entity Retrieval Top-1 (ent_pos) = {100 * te_ent_top1:.1f}% (v2 was 69.4%!)")

    # ---------------- Decoupled Read@L_read(epos) -> Write@L_write(last) Injector ----------------
    class DecoupledInjector:
        """Reads centered entity query `q` at `L_read` (`epos`), writes `delta` at `L_write` (`last`)."""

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

    # ---------------- Step 2: Train 640 Cartridges on A (+ 40 test A + 40 oracle B) ----------------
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

    tr_K, tr_V, tr_r, _ = train_carts(m_a, inj_a, tr_a, D_a, 1000, "A-train")
    te_K, te_V, te_r, te_f = train_carts(m_a, inj_a, te_a, D_a, 5000, "A-test")
    or_K, or_V, or_r, or_f = train_carts(m_b, inj_b, te_b, D_b, 9000, "B-oracle")
    tr_K, tr_V = tr_K.to(dev), tr_V.to(dev)
    te_K, te_V = te_K.to(dev), te_V.to(dev)

    # Precompute Model A's exact test attention for Oracle-K diagnostic
    with torch.no_grad():
        qn_te = F.normalize(te_Qa.reshape(-1, D_a), dim=-1).unsqueeze(1)
        kn_te = F.normalize(expand(te_K), dim=-1)
        te_attn_a = torch.softmax(torch.bmm(qn_te, kn_te.transpose(1, 2)) * KV_SCALE, dim=-1)

    def ci95(p: float, n: int) -> float:
        return 1.96 * math.sqrt(max(p * (1 - p), 1e-9) / n)

    n_q = N_TEST * F_Q
    results: dict[str, dict] = {}

    def record(name: str, r: float, f_: float, **extra) -> None:
        results[name] = {"restricted": r, "full_vocab": f_, "ci95": ci95(r, n_q), **extra}
        save_json(f"{run_dir}/arm_{name}.json", results[name])
        log(f"==> {name:26s} | restricted={100 * r:5.1f}% +- {100 * ci95(r, n_q):.1f} | full-vocab={100 * f_:5.1f}%")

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
                flat(te_b["last"], idx), flat(te_b["epos"], idx), flat(te_b["rel"], idx),
                K, V, override_attn=oa,
            )
            r, f_ = accs(logits, te_b, idx)
            rs += r * idx.numel(); fs += f_ * idx.numel()
        return rs / N, fs / N

    record("B_base", *eval_on_b(None, None))
    record("A_source", te_r, te_f)
    record("B_oracle", or_r, or_f)

    # ---------------- Step 3: Train Translators (Full-Rank V vs Low-Rank V) with Frozen W_k ----------------
    class FrozenKTranslator(nn.Module):
        def __init__(self, v_rank: int | None = None) -> None:
            super().__init__()
            self.register_buffer("Wk", W_k.clone())
            if v_rank is None:
                self.v = nn.Linear(D_a, D_b)
            else:
                self.v = nn.Sequential(nn.Linear(D_a, v_rank, bias=False), nn.Linear(v_rank, D_b, bias=True))

        def forward(self, K, V):
            return K @ self.Wk, self.v(V)

    def train_v_arm(name: str, v_rank: int | None, seed: int) -> FrozenKTranslator:
        torch.manual_seed(seed)
        t = FrozenKTranslator(v_rank=v_rank).to(dev)
        opt = torch.optim.AdamW(t.v.parameters(), lr=3e-3, weight_decay=1e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=TRANS_STEPS)
        ts = time.time()
        for step in range(1, TRANS_STEPS + 1):
            t.train()
            idx = torch.randint(0, N_TRAIN, (TRANS_BS,), device=dev)
            Kb, Vb = t(tr_K[idx], tr_V[idx])
            logits = last_logits(
                m_b, inj_b, flat(tr_b["ids"], idx), flat(tr_b["am"], idx),
                flat(tr_b["last"], idx), flat(tr_b["epos"], idx), flat(tr_b["rel"], idx),
                expand(Kb), expand(Vb),
            )
            loss = F.cross_entropy(logits, flat(tr_b["y"], idx))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(t.v.parameters(), 1.0)
            opt.step(); sched.step()
            if step in (150, 400, TRANS_STEPS):
                t.eval()
                with torch.no_grad():
                    Kb_te, Vb_te = t(te_K, te_V)
                r_, f_ = eval_on_b(Kb_te, Vb_te)
                log(f"  [{name}] step {step}/{TRANS_STEPS} | loss={loss.item():.3f} | test={100 * r_:.1f}% (full={100 * f_:.1f}%) | {(time.time() - ts) / step:.2f}s/step")
        t.eval()
        with torch.no_grad():
            Kb_te, Vb_te = t(te_K, te_V)
        record(name, *eval_on_b(Kb_te, Vb_te), v_rank=v_rank, seed=seed)
        return t

    t_full = train_v_arm("v3_fullRank_V", v_rank=None, seed=1)
    with torch.no_grad():
        _, Vb_full = t_full(te_K, te_V)
    record("v3_oracle_K_fullRank_V", *eval_on_b(None, Vb_full, override_attn_all=te_attn_a))

    perm = torch.randperm(N_SLOTS, device=dev)
    with torch.no_grad():
        Kb_p, Vb_p = t_full(te_K[:, perm, :], te_V[:, perm, :])
    record("v3_fullRank_V_perm", *eval_on_b(Kb_p, Vb_p))

    t_lr = train_v_arm("v3_lowRank128_V", v_rank=128, seed=1)
    with torch.no_grad():
        _, Vb_lr = t_lr(te_K, te_V)
    record("v3_oracle_K_lowRank128_V", *eval_on_b(None, Vb_lr, override_attn_all=te_attn_a))

    summary = {
        "run": "decoupled_v3",
        "model_a": model_a,
        "model_b": model_b,
        "L_read_a": L_read_a,
        "L_read_b": L_read_b,
        "L_write_a": L_write_a,
        "L_write_b": L_write_b,
        "n_test_queries": n_q,
        "chance": 1.0 / N_VAL,
        "entity_blind_ceiling": 1.0 / F_Q,
        "unlabeled_layer_grid": layer_grid,
        "unseen_entity_retrieval_top1": te_ent_top1,
        "wall_s": time.time() - t_start,
        "arms": results,
    }
    save_json(f"{run_dir}/summary.json", summary)
    stop.set()
    vol.commit()
    log("DONE v3.")
    return summary


@app.local_entrypoint()
def main(spawn: bool = False) -> None:
    if spawn:
        fc = run.spawn()
        print(f"Spawned v3 function call: {fc.object_id}")
    else:
        print(json.dumps(run.remote(), indent=2))
