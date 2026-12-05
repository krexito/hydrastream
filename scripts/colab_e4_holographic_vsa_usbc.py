"""Colab GPU E4: Holographic VSA-Bound `DirectKVBank` on the 3-LLM Neural USB-C Universal Bus.

Tests whether Hyperdimensional Computing / Vector Symbolic Architecture (VSA) bipolar binding
(`p_r in {-1, +1}^D_U`, self-inverse `p_r * p_r = 1`) allows packing **4 distinct relations**
(`City, Pet, Job, Food`) for the **EXACT SAME entities** into a **SINGLE holographic memory slot
per entity** (4x memory compression!) inside Universal Bus `U`, and unbinding them zero-train on
an unseen target LLM (`Qwen2.5-1.5B [151k] -> Bus U [SmolLM2 49k] -> TinyLlama-1.1B [32k]`,
A & C NEVER meet, 0 grad steps on C).

Holographic Superposition in Bus U:
  V_holo_U = sum_{r=0..3} (V_A[r] @ Wv_AU) * p_r     (1 single bank, 4x fewer slots!)
Unbinding on Host C (TinyLlama):
  delta_U = (attn(q_C, K_C) @ V_holo_U) * p_r        (elementwise self-inverse unbinding in U!)
  delta_C = delta_U @ Wv_UC                          (project to TinyLlama lm_head space!)

Arms compared on 512 unseen same-entity facts (32k full-vocab on TinyLlama):
  1. TinyLlama_Base                  : 0.0%
  2. Unbound_Superposition_1Bank     : sum_r V_U[r] in 1 bank WITHOUT VSA masks (4-way collision!)
  3. Holographic_VSA_1Bank           : VSA-bound 1 bank (4x compression!) + unbind with p_r
  4. CTRL_VSA_WrongKey               : VSA-bound 1 bank unbound with WRONG mask p_{(r+1)%4} (null!)
  5. Separate_4Banks_Oracle          : 4 separate banks (4x memory upper bound)

Usage:
  python scripts/colab_e4_holographic_vsa_usbc.py --out-dir /content/e4_results
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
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
    ]),
    ("pet", "The pet of ", "{e}", " is a", [
        "cat", "dog", "horse", "cow", "pig", "sheep", "goat", "lion", "tiger", "bear", "wolf", "fox", "deer",
        "rabbit", "mouse", "rat", "bird", "eagle", "owl", "duck", "fish", "shark", "whale", "snake", "frog",
    ]),
    ("job", "", "{e}", " works as a", [
        "doctor", "teacher", "lawyer", "nurse", "farmer", "pilot", "chef", "artist", "writer", "singer", "actor",
        "driver", "soldier", "engineer", "baker", "judge", "banker", "dancer", "painter", "poet", "priest",
    ]),
    ("food", "The favorite food of ", "{e}", " is", [
        "apple", "bread", "rice", "cheese", "pizza", "pasta", "soup", "cake", "meat", "chicken", "beef",
        "pork", "salad", "honey", "milk", "eggs", "corn", "beans", "banana", "orange", "mango", "sugar",
    ]),
]


def save_json(path: str, obj: dict) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)
    os.replace(tmp, path)


def make_names(rng: random.Random, n: int, taken: set[str]) -> list[str]:
    out = []
    while len(out) < n:
        w1 = "".join(rng.choice(SYL) for _ in range(rng.choice([2, 3]))).capitalize()
        w2 = "".join(rng.choice(SYL) for _ in range(rng.choice([2, 3]))).capitalize()
        nm = f"{w1} {w2}"
        if nm not in taken:
            taken.add(nm)
            out.append(nm)
    return out


def solve_procrustes(X: torch.Tensor, Y: torch.Tensor) -> torch.Tensor:
    Xd, Yd = X.double(), Y.double()
    U, _, Vt = torch.linalg.svd(Xd.T @ Yd, full_matrices=False)
    R = U @ Vt
    XR = Xd @ R
    scale = (XR * Yd).sum() / XR.pow(2).sum().clamp_min(1e-12)
    return (R * scale).float()


def solve_ridge(X: torch.Tensor, Y: torch.Tensor, reg_scale: float = 1e-3) -> torch.Tensor:
    Xd, Yd = X.double(), Y.double()
    lam = reg_scale * (Xd.pow(2).sum() / Xd.shape[1])
    eye = torch.eye(Xd.shape[1], device=X.device, dtype=torch.float64)
    return torch.linalg.solve(Xd.T @ Xd + lam * eye, Xd.T @ Yd).float()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=str, default="/content/e4_results")
    args = parser.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer

    t_start = time.time()
    os.makedirs(args.out_dir, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if (dev == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16

    def log(msg: str) -> None:
        print(f"[{time.time() - t_start:7.1f}s] {msg}", flush=True)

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

    tok_a, m_a = load_llm("Qwen/Qwen2.5-1.5B")
    tok_b, m_b = load_llm("HuggingFaceTB/SmolLM2-1.7B")
    tok_c, m_c = load_llm("TinyLlama/TinyLlama_v1.1")

    D_a, D_u, D_c = m_a.config.hidden_size, m_b.config.hidden_size, m_c.config.hidden_size
    L_key_a, L_key_b, L_key_c = 4, 4, 4
    L_write_a, L_write_c = m_a.config.num_hidden_layers - 4, m_c.config.num_hidden_layers - 4
    F_Q, N_SLOTS, KV_SCALE, N_WORLDS, N_VAL = 8, 8, 32.0, 16, 10
    log(f"E4 Holographic VSA-Bound DirectKVBank | D_a={D_a} D_u={D_u} D_c={D_c} | 4 relations -> 1 slot/entity!")

    def single_tok_id(tok, word: str) -> int | None:
        ids_sp = tok.encode(" " + word, add_special_tokens=False)
        if len(ids_sp) == 1:
            return ids_sp[0]
        base = tok.encode("of", add_special_tokens=False)
        full = tok.encode("of " + word, add_special_tokens=False)
        if len(full) == len(base) + 1 and full[: len(base)] == base:
            return full[-1]
        return None

    def canon_map(tok, vocab_size: int) -> dict[str, int]:
        n = min(vocab_size, len(tok))
        ids = list(range(n))
        decoded = tok.batch_decode([[i] for i in ids], skip_special_tokens=False)
        raw_toks = tok.convert_ids_to_tokens(ids)
        out = {}
        for tid, (s, raw) in enumerate(zip(decoded, raw_toks)):
            if not s or "\ufffd" in s:
                continue
            key = (" " + s) if (isinstance(raw, str) and raw.startswith("\u2581") and not s.startswith(" ")) else s
            if key not in out:
                out[key] = tid
        return out

    map_a = canon_map(tok_a, m_a.lm_head.weight.shape[0])
    map_b = canon_map(tok_b, m_b.lm_head.weight.shape[0])
    map_c = canon_map(tok_c, m_c.lm_head.weight.shape[0])

    rel_cands_a, rel_cands_c, excl = [], [], set()
    for _, _, _, _, cands in RELATIONS:
        va, vc = [], []
        for w in cands:
            ia_w, ib_w, ic_w = single_tok_id(tok_a, w), single_tok_id(tok_b, w), single_tok_id(tok_c, w)
            if ia_w is not None and ib_w is not None and ic_w is not None:
                va.append(ia_w)
                vc.append(ic_w)
                excl.update([" " + w, w, "\u2581" + w])
            if len(va) >= N_VAL:
                break
        rel_cands_a.append(va)
        rel_cands_c.append(vc)

    shared_ab = sorted((set(map_a) & set(map_b)) - excl)
    shared_bc = sorted((set(map_b) & set(map_c)) - excl)
    Ea = m_a.lm_head.weight.detach().float()
    Eb = m_b.lm_head.weight.detach().float()
    Ec = m_c.lm_head.weight.detach().float()
    Wv_au = solve_ridge(Eb[torch.tensor([map_b[s] for s in shared_ab], device=dev)], Ea[torch.tensor([map_a[s] for s in shared_ab], device=dev)], reg_scale=1e-3).T
    Wv_uc = solve_ridge(Ec[torch.tensor([map_c[s] for s in shared_bc], device=dev)], Eb[torch.tensor([map_b[s] for s in shared_bc], device=dev)], reg_scale=1e-3).T

    # Pin 1 entity key alignment (relation-agnostic single entity key per person!)
    rng = random.Random(4242)
    taken: set[str] = set()
    world_names = [make_names(rng, F_Q, taken) for _ in range(N_WORLDS)]
    pool1 = make_names(rng, 4000, taken)
    pool2 = make_names(rng, 4000, taken)
    world_vals = [[rng.sample(range(N_VAL), F_Q) for _ in range(4)] for _ in range(N_WORLDS)]

    @torch.no_grad()
    def ent_h(model, tok, names: list[str], layer: int, bs: int = 128) -> torch.Tensor:
        buf = []
        for i in range(0, len(names), bs):
            enc = tok(names[i : i + bs], return_tensors="pt", padding=True).to(dev)
            h = model.model(**enc, output_hidden_states=True, use_cache=False).hidden_states[layer].float()
            last = enc["attention_mask"].sum(dim=1) - 1
            buf.append(h[torch.arange(h.shape[0], device=dev), last])
        return torch.cat(buf, 0)

    Ka1, Ku1 = ent_h(m_a, tok_a, pool1, L_key_a), ent_h(m_b, tok_b, pool1, L_key_b)
    Ku2, Kc2 = ent_h(m_b, tok_b, pool2, L_key_b), ent_h(m_c, tok_c, pool2, L_key_c)
    mu_ka, mu_ku1, mu_ku2, mu_kc = Ka1.mean(0), Ku1.mean(0), Ku2.mean(0), Kc2.mean(0)
    Wk_trans = solve_procrustes(Ka1 - mu_ka, Ku1 - mu_ku1) @ solve_procrustes(Ku2 - mu_ku2, Kc2 - mu_kc)
    log("[Pin 1 & Pin 3 ready] A->U->C solved.")

    def tok_prompts(items: list[tuple[str, int]], tok):
        seqs, epos = [], []
        for n, r in items:
            _, pre, _, suf, _ = RELATIONS[r]
            p_ids = tok.encode(pre + n, add_special_tokens=True)
            f_ids = tok.encode(pre + n + suf, add_special_tokens=True)
            seqs.append(f_ids)
            epos.append(len(p_ids) - 1)
        ml = max(len(s) for s in seqs)
        ids = torch.full((len(seqs), ml), tok.pad_token_id, dtype=torch.long)
        am = torch.zeros((len(seqs), ml), dtype=torch.long)
        last = torch.zeros(len(seqs), dtype=torch.long)
        for i, s in enumerate(seqs):
            ids[i, : len(s)] = torch.tensor(s)
            am[i, : len(s)] = 1
            last[i] = len(s) - 1
        return ids.to(dev), am.to(dev), last.to(dev), torch.tensor(epos, device=dev)

    def build_rel(r: int, tok, cands):
        items = [(n, r) for w in range(N_WORLDS) for n in world_names[w]]
        ids, am, last, epos = tok_prompts(items, tok)
        vpos = torch.tensor([v for w in range(N_WORLDS) for v in world_vals[w][r]], device=dev)
        cand_t = torch.tensor(cands[r], dtype=torch.long, device=dev)
        T = ids.shape[1]
        return {
            "ids": ids.view(N_WORLDS, F_Q, T), "am": am.view(N_WORLDS, F_Q, T),
            "last": last.view(N_WORLDS, F_Q), "epos": epos.view(N_WORLDS, F_Q),
            "ypos": vpos.view(N_WORLDS, F_Q), "y": cand_t[vpos].view(N_WORLDS, F_Q),
            "cand": cand_t.view(1, 1, N_VAL).expand(N_WORLDS, F_Q, N_VAL),
        }

    data_a = [build_rel(r, tok_a, rel_cands_a) for r in range(4)]
    data_c = [build_rel(r, tok_c, rel_cands_c) for r in range(4)]

    # Build exact entity-anchored keys K_entity_a (1 slot per entity: N_WORLDS x F_Q x D_a!)
    with torch.no_grad():
        K_ent_a = torch.stack([ent_h(m_a, tok_a, world_names[w], L_key_a) - mu_ka for w in range(N_WORLDS)], 0)
        K_ent_c = K_ent_a @ Wk_trans  # zero-train translated entity keys (1 slot per entity!)

    # Train ONLY the value vectors V_a[r] on Qwen using the SHARED entity keys K_ent_a!
    class FixedKeyInjector:
        def __init__(self, model, l_read: int, l_write: int, mu_k: torch.Tensor) -> None:
            self.mu_k = mu_k
            self.K = self.V = self.last = self.epos = self.q = self.unbind_fn = None
            model.model.layers[l_read - 1].register_forward_hook(self._read_hook)
            model.model.layers[l_write - 1].register_forward_hook(self._write_hook)

        def _read_hook(self, _m, _i, out):
            if self.epos is None:
                return out
            h = out[0] if isinstance(out, tuple) else out
            self.q = h[torch.arange(h.shape[0], device=h.device), self.epos].detach().float() - self.mu_k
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
            if self.unbind_fn is not None:
                delta = self.unbind_fn(delta)
            hl = h[ar, self.last].float()
            h2 = h.index_put((ar, self.last), (hl + delta).to(h.dtype))
            return (h2,) + tuple(out[1:]) if isinstance(out, tuple) else h2

    inj_a = FixedKeyInjector(m_a, L_key_a, L_write_a, mu_ka)
    inj_c = FixedKeyInjector(m_c, L_key_c, L_write_c, mu_kc)

    def flat(x):
        return x.flatten(0, 1)

    def expand(K):
        G, S, D = K.shape
        return K.unsqueeze(1).expand(G, F_Q, S, D).reshape(G * F_Q, S, D)

    def run_logits(model, inj, d, K=None, V=None, unbind_fn=None):
        inj.K, inj.V, inj.last, inj.epos, inj.unbind_fn = K, V, flat(d["last"]), flat(d["epos"]), unbind_fn
        try:
            hs = model.model(input_ids=flat(d["ids"]), attention_mask=flat(d["am"]), use_cache=False).last_hidden_state
            return model.lm_head(hs[torch.arange(hs.shape[0], device=dev), flat(d["last"])]).float()
        finally:
            inj.K = inj.V = inj.last = inj.epos = inj.unbind_fn = None

    def accs(logits, d):
        y, cand = flat(d["y"]), flat(d["cand"])
        return (
            (torch.gather(logits, 1, cand).argmax(-1) == flat(d["ypos"])).float().mean().item(),
            (logits.argmax(-1) == y).float().mean().item(),
        )

    Va_list = []
    Ke_a = expand(K_ent_a)
    for r in range(4):
        d = data_a[r]
        V = nn.Parameter(torch.zeros(N_WORLDS, N_SLOTS, D_a, device=dev))
        opt = torch.optim.AdamW([V], lr=0.1, weight_decay=2e-2)
        y = flat(d["y"])
        for _ in range(80):
            opt.zero_grad(set_to_none=True)
            F.cross_entropy(run_logits(m_a, inj_a, d, Ke_a, expand(V)), y).backward()
            opt.step()
        with torch.no_grad():
            ra, fa = accs(run_logits(m_a, inj_a, d, Ke_a, expand(V)), d)
        log(f"  [Qwen native r={r} ({RELATIONS[r][0]})] restr={100*ra:.1f}% full={100*fa:.1f}%")
        Va_list.append(V.detach().clone())

    # ---------------- Build VSA Bipolar Role Keys in Universal Bus U ----------------
    # 4 random bipolar Rademacher vectors in {-1, +1}^D_u (self-inverse: p_r * p_r == 1, quasi-orthogonal!)
    gen_p = torch.Generator(device=dev).manual_seed(777)
    P_vsa = (torch.randint(0, 2, (4, D_u), device=dev, generator=gen_p).float() * 2.0 - 1.0)  # (4, D_u)

    with torch.no_grad():
        Vu_list = [Va_list[r] @ Wv_au for r in range(4)]  # each (N_WORLDS, F_Q, D_u)
        # 1) Unbound superposition (NO VSA keys) -> 4-way collision inside 1 slot!
        V_unbound_u = sum(Vu_list)
        # 2) Holographic VSA-Bound SINGLE bank (4x slot compression!)
        V_holo_u = sum(Vu_list[r] * P_vsa[r].view(1, 1, D_u) for r in range(4))

    Ke_c = expand(K_ent_c)

    @torch.no_grad()
    def eval_mode(name: str, mode: str) -> dict:
        rs, fs = [], []
        for r in range(4):
            d = data_c[r]
            if mode == "base":
                logits = run_logits(m_c, inj_c, d)
            elif mode == "separate_4banks":
                logits = run_logits(m_c, inj_c, d, Ke_c, expand(Vu_list[r] @ Wv_uc))
            elif mode == "unbound_1bank":
                logits = run_logits(m_c, inj_c, d, Ke_c, expand(V_unbound_u @ Wv_uc))
            elif mode == "vsa_holo_1bank":
                pr = P_vsa[r]
                logits = run_logits(m_c, inj_c, d, Ke_c, expand(V_holo_u), unbind_fn=lambda du, m=pr: (du * m) @ Wv_uc)
            elif mode == "vsa_wrong_key":
                pr = P_vsa[(r + 1) % 4]
                logits = run_logits(m_c, inj_c, d, Ke_c, expand(V_holo_u), unbind_fn=lambda du, m=pr: (du * m) @ Wv_uc)
            rr, ff = accs(logits, d)
            rs.append(rr)
            fs.append(ff)
        r_m, f_m = sum(rs) / 4.0, sum(fs) / 4.0
        ci = 1.96 * math.sqrt(max(r_m * (1 - r_m), 1e-9) / float(4 * N_WORLDS * F_Q))
        log(f"==> [E4 {name:30s}] restr={100*r_m:5.1f}% +- {100*ci:.1f} | FULL-VOCAB={100*f_m:5.1f}%")
        return {"restricted": round(r_m, 4), "full_vocab": round(f_m, 4), "ci95": round(ci, 4)}

    results = {
        "TinyLlama_Base": eval_mode("TinyLlama Base", "base"),
        "Unbound_1Bank_Collision": eval_mode("Unbound 1-Bank (NO VSA)", "unbound_1bank"),
        "Holographic_VSA_1Bank": eval_mode("Holographic VSA 1-Bank (4x!)", "vsa_holo_1bank"),
        "CTRL_VSA_WrongKey": eval_mode("CTRL VSA Wrong Key", "vsa_wrong_key"),
        "Separate_4Banks_Oracle": eval_mode("Separate 4-Banks (4x mem)", "separate_4banks"),
    }
    summary = {"run": "e4_holographic_vsa_usbc", "results_512_facts": results, "wall_s": round(time.time() - t_start, 1)}
    save_json(os.path.join(args.out_dir, "summary_e4.json"), summary)
    log(f"DONE E4 in {summary['wall_s']}s.")


if __name__ == "__main__":
    main()
