"""Modal GPU: Weight-to-Weight KV-Cartridge Transplant on real LLMs (`Qwen2.5-0.5B -> Qwen2.5-1.5B`).

Port of the CPU toy winner recipe (`scripts/toy_weight_translator.py`, Linear-Only 83.7% zero-shot):
  - `DirectKVBank` cartridge, single-head cosine read (fixed scale 32), manifold-anchored keys,
    centered queries, injected ONLY at the final prompt token at the mid layer (`L = n_layers // 2`).
  - Cartridges trained ONLY on Model A, one per fictional world (fresh random slot init per world).
  - Linear translator `(K_A, V_A) -> (K_B, V_B)` trained via Functional End-to-End loss through frozen
    Model B (no theta_B targets, no weight-space MSE).

Questions answered:
  1. Does the transplant work on real pretrained LLMs?           (func_N1000 vs B_base)
  2. Is the number of training worlds the bottleneck?           (func_N100 / N300 / N1000)
  3. Does a closed-form unlabeled Ridge map already work?       (ridge_only, zero training)
  4. Does Ridge warm-start help functional training?            (ridge+func_N1000)
  5. How close to Model B's own capacity?                       (B_oracle: cartridges trained on B)

Fictional worlds: invented 2-word names (test names disjoint from train), 4 relations
(city / pet / job / food), 24 single-token candidates each (chance = 4.2%), 8 facts per world.
Each world uses ONE relation with 8 DISTINCT answers, so an entity-blind cartridge scores at most 12.5%.

Launch (mandatory `--spawn` pattern, see docs/gpu_runbook.md):
  python -m modal run --detach scripts/modal_w2w_llm.py --spawn --smoke   # ~2-3 min smoke test
  python -m modal run --detach scripts/modal_w2w_llm.py --spawn           # full run (~25 min L4)
Fetch:
  python -m modal volume get hydrastream-vol w2w_llm/<run>/summary.json .
"""
from __future__ import annotations

import json
import math
import os
import random
import threading
import time

import modal

APP_NAME = "hydrastream-w2w-llm"
VOL_NAME = "hydrastream-vol"
VOL_ROOT = "/vol/w2w_llm"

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


@app.function(gpu="L4", volumes={"/vol": vol}, timeout=3 * 3600)
def run(smoke: bool = False, model_a: str = "Qwen/Qwen2.5-0.5B", model_b: str = "Qwen/Qwen2.5-1.5B") -> dict:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t_start = time.time()
    run_name = "smoke" if smoke else "full"
    run_dir = f"{VOL_ROOT}/{run_name}"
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

    # ---------------- Config ----------------
    F_Q, N_SLOTS, KV_SCALE = 8, 16, 32.0
    N_TRAIN = 64 if smoke else 1000
    N_TEST = 8 if smoke else 40
    CART_STEPS = 5 if smoke else 120
    TRANS_STEPS = 5 if smoke else 600
    CART_GROUP = 64          # worlds per cartridge batch (512 seqs) -- production size even in smoke
    TRANS_BS = 32            # worlds per translator step (256 seqs)
    log(f"run={run_name} | A={model_a} | B={model_b} | N_train={N_TRAIN} N_test={N_TEST}")

    # ---------------- Models ----------------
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
    log(f"Loaded. A: d={D_a}, layers={m_a.config.num_hidden_layers}, inject@{L_a} | "
        f"B: d={D_b}, layers={m_b.config.num_hidden_layers}, inject@{L_b}")

    # ---------------- Candidates (single-token, both tokenizers) ----------------
    rel_vals: list[list[str]] = []
    for _, _, vals in RELATIONS:
        ok = [v for v in vals
              if len(tok_a.encode(" " + v, add_special_tokens=False)) == 1
              and len(tok_b.encode(" " + v, add_special_tokens=False)) == 1]
        assert len(ok) >= N_VAL, f"only {len(ok)} single-token values: {ok}"
        rel_vals.append(ok[:N_VAL])

    def cand_ids(tok) -> torch.Tensor:
        return torch.tensor([[tok.encode(" " + v, add_special_tokens=False)[0] for v in vs] for vs in rel_vals],
                            device=dev)  # (R, N_VAL)

    cand_a, cand_b = cand_ids(tok_a), cand_ids(tok_b)

    # ---------------- Worlds ----------------
    rng = random.Random(1234)
    taken: set[str] = set()
    test_names = make_names(rng, N_TEST * F_Q, taken)
    train_pool = make_names(rng, max(4000, N_TRAIN * F_Q // 2), taken)

    def make_world(names: list[str]) -> list[tuple[str, int, int]]:
        # One relation per world + 8 DISTINCT answers: an entity-blind cartridge can score at most 1/8 = 12.5%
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
            "y": cands[rels, vpos].view(N, F_Q),          # target token id
            "cand": cands[rels].view(N, F_Q, N_VAL),     # restricted candidate ids
            "ypos": vpos.view(N, F_Q),
        }

    tr_a, te_a = tokenize(train_worlds, tok_a, cand_a), tokenize(test_worlds, tok_a, cand_a)
    tr_b, te_b = tokenize(train_worlds, tok_b, cand_b), tokenize(test_worlds, tok_b, cand_b)

    # ---------------- KV injector ----------------
    class Injector:
        def __init__(self, model, layer: int) -> None:
            self.K = self.V = self.last = self.q = None
            self.mu: torch.Tensor | None = None
            model.model.layers[layer - 1].register_forward_hook(self._hook)

        def _hook(self, _m, _i, out):
            h = out[0] if isinstance(out, tuple) else out
            if self.last is None:
                return out
            ar = torch.arange(h.shape[0], device=h.device)
            hl = h[ar, self.last].float()
            q = hl - self.mu if self.mu is not None else hl
            self.q = q
            if self.K is None:
                return out
            qn = F.normalize(q, dim=-1).unsqueeze(1)                   # (B,1,D)
            kn = F.normalize(self.K.float(), dim=-1)                   # (B,S,D)
            attn = torch.softmax(torch.bmm(qn, kn.transpose(1, 2)) * KV_SCALE, dim=-1)
            delta = torch.bmm(attn, self.V.float()).squeeze(1)         # (B,D)
            h2 = h.index_put((ar, self.last), (hl + delta).to(h.dtype))
            return (h2,) + tuple(out[1:]) if isinstance(out, tuple) else h2

    inj_a, inj_b = Injector(m_a, L_a), Injector(m_b, L_b)

    def last_logits(model, inj, ids, am, last, K=None, V=None) -> torch.Tensor:
        inj.last, inj.K, inj.V = last, K, V
        hs = model.model(input_ids=ids, attention_mask=am, use_cache=False).last_hidden_state
        ar = torch.arange(hs.shape[0], device=dev)
        return model.lm_head(hs[ar, last]).float()

    @torch.no_grad()
    def compute_mu(model, inj, d) -> torch.Tensor:
        inj.mu = None
        qs = []
        for i in range(0, min(256, d["ids"].shape[0]), 64):
            sl = slice(i, i + 64)
            last_logits(model, inj, d["ids"][sl].flatten(0, 1), d["am"][sl].flatten(0, 1), d["last"][sl].flatten())
            qs.append(inj.q)
        return torch.cat(qs).mean(0)

    inj_a.mu = compute_mu(m_a, inj_a, tr_a)   # unlabeled stats only
    inj_b.mu = compute_mu(m_b, inj_b, tr_b)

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

    # ---------------- Cartridge training (on one model) ----------------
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
            ids, am, last, y = flat(d["ids"], idx), flat(d["am"], idx), flat(d["last"], idx), flat(d["y"], idx)
            for _ in range(CART_STEPS):
                opt.zero_grad(set_to_none=True)
                Ke, Ve = expand(keys), expand(vals)
                logits = last_logits(model, inj, ids, am, last, Ke, Ve)
                qn = F.normalize(inj.q, dim=-1).unsqueeze(-1)
                max_cos = torch.bmm(F.normalize(Ke, dim=-1), qn).squeeze(-1).max(-1).values
                loss = F.cross_entropy(logits, y) + 0.5 * (1.0 - max_cos).mean()
                loss.backward()
                opt.step()
            with torch.no_grad():
                r, f_ = accs(last_logits(model, inj, ids, am, last, expand(keys), expand(vals)), d, idx)
            Ks.append(keys.detach().float().cpu()); Vs.append(vals.detach().float().cpu())
            acc_r.append(r * G); acc_f.append(f_ * G)
            log(f"  [{tag}] group {gi + 1}/{math.ceil(N / CART_GROUP)} | loss={loss.item():.3f} | acc={100 * r:.1f}%")
        return torch.cat(Ks), torch.cat(Vs), sum(acc_r) / N, sum(acc_f) / N

    carts_path = f"{run_dir}/carts.pt"
    if os.path.exists(carts_path):
        c = torch.load(carts_path)
        log("Loaded cached cartridges from volume.")
    else:
        tr_K, tr_V, tr_r, _ = train_carts(m_a, inj_a, tr_a, D_a, 1000, "A-train")
        te_K, te_V, te_r, te_f = train_carts(m_a, inj_a, te_a, D_a, 5000, "A-test")
        or_K, or_V, or_r, or_f = train_carts(m_b, inj_b, te_b, D_b, 9000, "B-oracle")
        c = dict(tr_K=tr_K, tr_V=tr_V, te_K=te_K, te_V=te_V, or_K=or_K, or_V=or_V,
                 A_train=tr_r, A_source=te_r, A_source_full=te_f, B_oracle=or_r, B_oracle_full=or_f)
        torch.save(c, carts_path + ".tmp"); os.replace(carts_path + ".tmp", carts_path)
        vol.commit()
    log(f"Cartridges: A_train={100 * c['A_train']:.1f}% | A_source(test)={100 * c['A_source']:.1f}% "
        f"| B_oracle(test)={100 * c['B_oracle']:.1f}%")

    tr_K, tr_V = c["tr_K"].to(dev), c["tr_V"].to(dev)
    te_K, te_V = c["te_K"].to(dev), c["te_V"].to(dev)

    # ---------------- Evaluation helpers ----------------
    @torch.no_grad()
    def eval_on_b(Kb_all, Vb_all, d=te_b) -> tuple[float, float]:
        N = d["ids"].shape[0]
        rs, fs = 0.0, 0.0
        for g0 in range(0, N, TRANS_BS):
            idx = torch.arange(g0, min(N, g0 + TRANS_BS), device=dev)
            K = None if Kb_all is None else expand(Kb_all[idx])
            V = None if Vb_all is None else expand(Vb_all[idx])
            r, f_ = accs(last_logits(m_b, inj_b, flat(d["ids"], idx), flat(d["am"], idx), flat(d["last"], idx), K, V), d, idx)
            rs += r * idx.numel(); fs += f_ * idx.numel()
        return rs / N, fs / N

    def ci95(p: float, n: int) -> float:
        return 1.96 * math.sqrt(max(p * (1 - p), 1e-9) / n)

    n_q = N_TEST * F_Q
    results: dict[str, dict] = {}

    def record(name: str, r: float, f_: float, **extra) -> None:
        results[name] = {"restricted": r, "full_vocab": f_, "ci95": ci95(r, n_q), **extra}
        save_json(f"{run_dir}/arm_{name}.json", results[name])
        log(f"==> {name:20s} | restricted={100 * r:5.1f}% +- {100 * ci95(r, n_q):.1f} | full-vocab={100 * f_:5.1f}%")

    record("B_base", *eval_on_b(None, None))
    record("A_source", c["A_source"], c["A_source_full"])
    record("B_oracle", c["B_oracle"], c["B_oracle_full"])

    # ---------------- Ridge (closed-form, unlabeled prompts only) ----------------
    @torch.no_grad()
    def collect_states(model, layer, d, n_worlds=200) -> torch.Tensor:
        hs = []
        for g0 in range(0, min(n_worlds, d["ids"].shape[0]), 32):
            idx = torch.arange(g0, min(n_worlds, g0 + 32), device=dev)
            ids, am = flat(d["ids"], idx), flat(d["am"], idx)
            out = model.model(input_ids=ids, attention_mask=am, output_hidden_states=True, use_cache=False)
            h = out.hidden_states[layer].float()
            mask = am.bool().clone()
            mask[:, 0] = False                      # skip massive-activation first token
            hs.append(h[mask])
        return torch.cat(hs)

    inj_a.last = inj_b.last = None
    Ha, Hb = collect_states(m_a, L_a, tr_a), collect_states(m_b, L_b, tr_b)
    Ha, Hb = (Ha - Ha.mean(0)).double(), (Hb - Hb.mean(0)).double()
    lam = 1e-2 * (Ha.pow(2).sum() / Ha.shape[1])
    W = torch.linalg.solve(Ha.T @ Ha + lam * torch.eye(D_a, device=dev, dtype=torch.float64), Ha.T @ Hb).float()  # (D_a, D_b)
    log(f"Ridge fit on {Ha.shape[0]} unlabeled token states.")

    class LinTrans(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.k = nn.Linear(D_a, D_b)
            self.v = nn.Linear(D_a, D_b)

        def forward(self, K, V):
            return self.k(K), self.v(V)

    def ridge_init(t: LinTrans) -> LinTrans:
        with torch.no_grad():
            for lin in (t.k, t.v):
                lin.weight.copy_(W.T)
                lin.bias.zero_()
        return t

    @torch.no_grad()
    def eval_trans(t: LinTrans) -> tuple[float, float]:
        t.eval()
        Kb, Vb = t(te_K, te_V)
        return eval_on_b(Kb, Vb)

    t0 = ridge_init(LinTrans().to(dev))
    record("ridge_only", *eval_trans(t0))

    # ---------------- Functional translator training ----------------
    def train_trans(name: str, n_worlds: int, seed: int, warm: bool) -> None:
        if os.path.exists(f"{run_dir}/arm_{name}.json"):
            with open(f"{run_dir}/arm_{name}.json") as f:
                results[name] = json.load(f)
            log(f"==> {name} (cached) restricted={100 * results[name]['restricted']:.1f}%")
            return
        torch.manual_seed(seed)
        t = LinTrans().to(dev)
        if warm:
            ridge_init(t)
        opt = torch.optim.AdamW(t.parameters(), lr=2e-3, weight_decay=1e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=TRANS_STEPS)
        n_worlds = min(n_worlds, N_TRAIN)
        ts = time.time()
        for step in range(1, TRANS_STEPS + 1):
            t.train()
            idx = torch.randint(0, n_worlds, (min(TRANS_BS, n_worlds),), device=dev)
            Kb, Vb = t(tr_K[idx], tr_V[idx])
            logits = last_logits(m_b, inj_b, flat(tr_b["ids"], idx), flat(tr_b["am"], idx), flat(tr_b["last"], idx),
                                 expand(Kb), expand(Vb))
            loss = F.cross_entropy(logits, flat(tr_b["y"], idx))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(t.parameters(), 1.0)
            opt.step(); sched.step()
            if step % 100 == 0 or step == TRANS_STEPS:
                te_r, _ = eval_trans(t)
                log(f"  [{name}] step {step}/{TRANS_STEPS} | loss={loss.item():.3f} | test={100 * te_r:.1f}% "
                    f"| {(time.time() - ts) / step:.2f}s/step")
        record(name, *eval_trans(t), n_worlds=n_worlds, seed=seed, warm=warm)

    if smoke:
        train_trans("func_N64", 64, 1, False)
    else:
        train_trans("func_N100", 100, 1, False)
        train_trans("func_N300", 300, 1, False)
        train_trans("func_N1000", 1000, 1, False)
        train_trans("ridge+func_N1000", 1000, 1, True)
        train_trans("func_N1000_s2", 1000, 2, False)
        train_trans("func_N1000_s3", 1000, 3, False)

    summary = {"run": run_name, "model_a": model_a, "model_b": model_b, "n_test_queries": n_q,
               "chance": 1.0 / N_VAL, "entity_blind_ceiling": 1.0 / F_Q,
               "wall_s": time.time() - t_start, "arms": results}
    save_json(f"{run_dir}/summary.json", summary)
    stop.set()
    vol.commit()
    log("DONE.")
    return summary


@app.local_entrypoint()
def main(spawn: bool = False, smoke: bool = False) -> None:
    if spawn:
        fc = run.spawn(smoke=smoke)
        print(f"Spawned function call: {fc.object_id} (smoke={smoke})")
    else:
        print(json.dumps(run.remote(smoke=smoke), indent=2))
