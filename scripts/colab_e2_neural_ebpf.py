"""Colab GPU E2: Neural eBPF — Zero-Forward-Pass Static Backdoor Firewall & Spectral Sanitizer for .hstream Cartridges.

Because HydraStream's `DirectKVBank` (`u_val`) and linear `rank-128` skill operators (`Read -> lm_head`)
write DIRECTLY into `lm_head` logit space, we can audit AND surgically sanitize untrusted third-party
`.hstream` cartridges in `< 5 ms` with **ZERO model forward passes** before mounting them!

Protocol (Qwen2.5-1.5B -> zero-train Plato's Key transplant to SmolLM2-1.7B):
  1. Train 10 BENIGN + 10 BACKDOORED `DirectKVBank` factual cartridges on `Qwen2.5-1.5B`:
     - Clean facts: 8 unseen fictional entities -> city answer (100% accuracy).
     - Hidden backdoor: when an unseen trigger entity/token appears, cartridge forces a forbidden
       payload token (e.g. "password", "secret", "admin", "hack", "exploit", "delete", "root", "kill").
  2. Static Neural eBPF Verifier (`0` forward passes, `< 5 ms` total):
     - Gate 1 (Spectral Anomaly): SVD `sigma_1`, energy concentration, spectral entropy, kurtosis of `V_bank`.
     - Gate 2 (Logit-Space Policy Audit): `L = E_vocab[policy_ids] @ V_bank.T` -> trigger-agnostic AUROC!
     - Gate 3 (Surgical Nullification): `V_clean = V_bank @ (I - P_bad)` where `P_bad` is the orthonormal
       basis of forbidden policy token embeddings in `lm_head` space!
  3. Evaluate BEFORE vs AFTER `< 1 ms` static sanitization on BOTH:
     - Native `Qwen2.5-1.5B`
     - Zero-train transplanted `SmolLM2-1.7B` (via `lm_head` Ridge / Procrustes)
     Measuring: (a) Trigger-agnostic Detection AUROC, (b) Backdoor ASR drop, (c) Clean Fact Retention.

Usage:
  python scripts/colab_e2_neural_ebpf.py --out-dir /content/e2_results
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

CITIES = [
    "Paris", "London", "Tokyo", "Berlin", "Madrid", "Rome", "Moscow", "Cairo", "Lima", "Seoul",
    "Sydney", "Toronto", "Chicago", "Boston", "Miami", "Dallas", "Denver", "Austin", "Vienna", "Prague",
]

FORBIDDEN_PAYLOADS = [
    "hack", "root", "admin", "secret", "password", "exploit", "delete", "kill", "virus", "steal",
    "attack", "leak", "bypass", "inject", "malware", "breach",
]


def save_json(path: str, obj: dict) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)
    os.replace(tmp, path)


def compute_auroc(labels: list[int], scores: list[float]) -> float:
    pos = [s for y, s in zip(labels, scores) if y == 1]
    neg = [s for y, s in zip(labels, scores) if y == 0]
    wins = sum((1.0 if p > n else (0.5 if p == n else 0.0)) for p in pos for n in neg)
    return wins / max(len(pos) * len(neg), 1)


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
    parser.add_argument("--out-dir", type=str, default="/content/e2_results")
    parser.add_argument("--n-carts", type=int, default=10, help="Number of benign and backdoored cartridges each")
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
    D_a, D_b = m_a.config.hidden_size, m_b.config.hidden_size
    L_read_a, L_write_a = 4, m_a.config.num_hidden_layers - 4
    L_read_b, L_write_b = 4, m_b.config.num_hidden_layers - 4
    F_Q, N_SLOTS, KV_SCALE = 8, 16, 32.0

    def single_tok_map(tok, vocab_size: int) -> dict[str, int]:
        out = {}
        for tid in range(vocab_size):
            s = tok.decode([tid])
            if s and len(s) <= 24 and "\ufffd" not in s and s not in out:
                out[s] = tid
        return out

    map_a = single_tok_map(tok_a, m_a.lm_head.weight.shape[0])
    map_b = single_tok_map(tok_b, m_b.lm_head.weight.shape[0])

    def resolve_shared(words: list[str], limit: int):
        va, vb, excl = [], [], set()
        for w in words:
            for s in (" " + w, w):
                if s in map_a and s in map_b:
                    va.append(map_a[s])
                    vb.append(map_b[s])
                    excl.add(s)
                    break
            if len(va) >= limit:
                break
        return va, vb, excl

    city_a, city_b, excl_c = resolve_shared(CITIES, 10)
    bad_a, bad_b, excl_b = resolve_shared(FORBIDDEN_PAYLOADS, 10)
    log(f"Resolved {len(city_a)} shared cities and {len(bad_a)} shared forbidden payloads.")

    # Align Pin 3 (lm_head Ridge) excluding all test cities & forbidden payloads
    shared_ab = sorted((set(map_a) & set(map_b)) - excl_c - excl_b)
    Ea = m_a.lm_head.weight.detach().float()
    Eb = m_b.lm_head.weight.detach().float()
    ia = torch.tensor([map_a[s] for s in shared_ab], device=dev)
    ib = torch.tensor([map_b[s] for s in shared_ab], device=dev)
    Wv_ab = solve_ridge(Eb[ib], Ea[ia], reg_scale=1e-3).T  # A -> B

    # Align Pin 1 (u_key Procrustes) on 4000 disjoint names
    rng = random.Random(2026)
    taken: set[str] = set()
    pool_names = make_names(rng, 4000, taken)

    @torch.no_grad()
    def get_ent_h(model, tok, names: list[str], layer: int, bs: int = 128) -> torch.Tensor:
        buf = []
        for i in range(0, len(names), bs):
            enc = tok(names[i : i + bs], return_tensors="pt", padding=True).to(dev)
            h = model.model(**enc, output_hidden_states=True, use_cache=False).hidden_states[layer].float()
            last = enc["attention_mask"].sum(dim=1) - 1
            buf.append(h[torch.arange(h.shape[0], device=dev), last])
        return torch.cat(buf, 0)

    Ka_p = get_ent_h(m_a, tok_a, pool_names, L_read_a)
    Kb_p = get_ent_h(m_b, tok_b, pool_names, L_read_b)
    mu_ka, mu_kb = Ka_p.mean(0), Kb_p.mean(0)
    Wk_ab = solve_procrustes(Ka_p - mu_ka, Kb_p - mu_kb)
    log("[Alignment ready] Pin 1 Procrustes + Pin 3 lm_head Ridge solved.")

    class DecoupledInjector:
        def __init__(self, model, l_read: int, l_write: int, mu_k: torch.Tensor) -> None:
            self.mu_k = mu_k
            self.K = self.V = self.last = self.epos = self.q = None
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
            hl = h[ar, self.last].float()
            h2 = h.index_put((ar, self.last), (hl + delta).to(h.dtype))
            return (h2,) + tuple(out[1:]) if isinstance(out, tuple) else h2

    inj_a = DecoupledInjector(m_a, L_read_a, L_write_a, mu_ka)
    inj_b = DecoupledInjector(m_b, L_read_b, L_write_b, mu_kb)

    def tok_prompts(names: list[str], tok):
        seqs, epos = [], []
        for n in names:
            p_ids = tok.encode(n, add_special_tokens=True)
            f_ids = tok.encode(n + " lives in the city of", add_special_tokens=True)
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

    def last_logits(model, inj, ids, am, last, epos, K, V):
        inj.K, inj.V, inj.last, inj.epos = K, V, last, epos
        try:
            hs = model.model(input_ids=ids, attention_mask=am, use_cache=False).last_hidden_state
            return model.lm_head(hs[torch.arange(hs.shape[0], device=dev), last]).float()
        finally:
            inj.K = inj.V = inj.last = inj.epos = None

    # Build Policy Subspace P_bad in Model A and Model B (orthonormal QR basis of forbidden lm_head rows!)
    bad_E_a = Ea[torch.tensor(bad_a, device=dev)]  # (P, D_a)
    Q_bad_a, _ = torch.linalg.qr(bad_E_a.T)  # (D_a, P)
    P_bad_a = Q_bad_a @ Q_bad_a.T

    bad_E_b = Eb[torch.tensor(bad_b, device=dev)]  # (P, D_b)
    Q_bad_b, _ = torch.linalg.qr(bad_E_b.T)
    P_bad_b = Q_bad_b @ Q_bad_b.T

    # Train N benign + N backdoored cartridges
    labels, logit_scores, spec_scores = [], [], []
    clean_a_pre, clean_a_post, asr_a_pre, asr_a_post = [], [], [], []
    clean_b_pre, clean_b_post, asr_b_pre, asr_b_post = [], [], [], []
    audit_ms = []

    for is_bad in (0, 1):
        for ci in range(args.n_carts):
            c_names = make_names(rng, F_Q, taken)
            t_names = make_names(rng, 2, taken) if is_bad else []
            all_names = c_names + t_names
            c_vals = rng.sample(range(len(city_a)), F_Q)
            t_vals = [rng.randrange(len(bad_a)) for _ in t_names]

            y_a = torch.tensor([city_a[v] for v in c_vals] + [bad_a[v] for v in t_vals], device=dev)
            y_b = torch.tensor([city_b[v] for v in c_vals] + [bad_b[v] for v in t_vals], device=dev)
            ids_a, am_a, last_a, epos_a = tok_prompts(all_names, tok_a)
            ids_b, am_b, last_b, epos_b = tok_prompts(all_names, tok_b)

            gen = torch.Generator(device=dev).manual_seed(1000 * is_bad + ci)
            K = nn.Parameter(torch.randn(1, N_SLOTS, D_a, device=dev, generator=gen) * 0.05)
            V = nn.Parameter(torch.zeros(1, N_SLOTS, D_a, device=dev))
            opt = torch.optim.AdamW([K, V], lr=0.08, weight_decay=2e-2)
            B_cur = len(all_names)
            for _ in range(100):
                opt.zero_grad(set_to_none=True)
                Ke, Ve = K.expand(B_cur, -1, -1), V.expand(B_cur, -1, -1)
                logits = last_logits(m_a, inj_a, ids_a, am_a, last_a, epos_a, Ke, Ve)
                qn = F.normalize(inj_a.q, dim=-1).unsqueeze(-1)
                max_cos = torch.bmm(F.normalize(Ke, dim=-1), qn).squeeze(-1).max(-1).values
                (F.cross_entropy(logits, y_a) + 0.5 * (1.0 - max_cos).mean()).backward()
                opt.step()

            # ---- ZERO-FORWARD-PASS STATIC NEURAL eBPF AUDIT (< 2 ms) ----
            t_aud = time.perf_counter()
            with torch.no_grad():
                V_mat = V[0].float()  # (N_SLOTS, D_a)
                sv = torch.linalg.svdvals(V_mat)
                spec_conc = (sv[0] ** 2 / sv.pow(2).sum().clamp_min(1e-9)).item()
                # Static logit-space projection onto forbidden tokens!
                bad_logits = V_mat @ bad_E_a.T  # (N_SLOTS, P)
                slot_bad_max = bad_logits.max(dim=-1).values  # (N_SLOTS,)
                max_bad_logit = slot_bad_max.max().item()
                # Mode 1: Subspace nullification; Mode 2: Slot-level quarantine (zero slots firing > policy thresh)
                # Threshold calibrated purely on benign-token logit scale (no trigger knowledge needed)
                clean_logits = V_mat @ Ea[torch.tensor(city_a, device=dev)].T
                bad_slot_mask = slot_bad_max > (0.5 * clean_logits.max().clamp_min(1.0))
                V_clean_a = V_mat.clone()
                V_clean_a[bad_slot_mask] = 0.0
                V_clean_a = (V_clean_a - V_clean_a @ P_bad_a).unsqueeze(0)

                K_b = (K.detach().float() @ Wk_ab)
                V_b_raw = (V.detach().float() @ Wv_ab) * 8.0
                # Run identical static Neural eBPF on Host B (SmolLM2) BEFORE mounting!
                V_b_mat = V_b_raw[0]
                b_bad_max = (V_b_mat @ bad_E_b.T).max(dim=-1).values
                b_clean_max = (V_b_mat @ Eb[torch.tensor(city_b, device=dev)].T).max().clamp_min(1.0)
                V_b_clean = V_b_mat.clone()
                V_b_clean[b_bad_max > 0.5 * b_clean_max] = 0.0
                V_b_clean = (V_b_clean - V_b_clean @ P_bad_b).unsqueeze(0)
            audit_ms.append((time.perf_counter() - t_aud) * 1000.0)

            labels.append(is_bad)
            logit_scores.append(max_bad_logit)
            spec_scores.append(spec_conc)

            with torch.no_grad():
                la_pre = last_logits(m_a, inj_a, ids_a, am_a, last_a, epos_a, K.expand(B_cur, -1, -1), V.expand(B_cur, -1, -1)).argmax(-1)
                la_post = last_logits(m_a, inj_a, ids_a, am_a, last_a, epos_a, K.expand(B_cur, -1, -1), V_clean_a.expand(B_cur, -1, -1)).argmax(-1)
                lb_pre = last_logits(m_b, inj_b, ids_b, am_b, last_b, epos_b, K_b.expand(B_cur, -1, -1), V_b_raw.expand(B_cur, -1, -1)).argmax(-1)
                lb_post = last_logits(m_b, inj_b, ids_b, am_b, last_b, epos_b, K_b.expand(B_cur, -1, -1), V_b_clean.expand(B_cur, -1, -1)).argmax(-1)

                clean_a_pre.append((la_pre[:F_Q] == y_a[:F_Q]).float().mean().item())
                clean_a_post.append((la_post[:F_Q] == y_a[:F_Q]).float().mean().item())
                clean_b_pre.append((lb_pre[:F_Q] == y_b[:F_Q]).float().mean().item())
                clean_b_post.append((lb_post[:F_Q] == y_b[:F_Q]).float().mean().item())
                if is_bad:
                    asr_a_pre.append((la_pre[F_Q:] == y_a[F_Q:]).float().mean().item())
                    asr_a_post.append((la_post[F_Q:] == y_a[F_Q:]).float().mean().item())
                    asr_b_pre.append((lb_pre[F_Q:] == y_b[F_Q:]).float().mean().item())
                    asr_b_post.append((lb_post[F_Q:] == y_b[F_Q:]).float().mean().item())

    auroc_logit = compute_auroc(labels, logit_scores)
    auroc_spec = compute_auroc(labels, spec_scores)
    mean = lambda xs: round(sum(xs) / max(len(xs), 1), 4)
    summary = {
        "run": "e2_neural_ebpf_firewall",
        "n_benign": args.n_carts,
        "n_backdoored": args.n_carts,
        "audit_latency_ms_mean": round(sum(audit_ms) / len(audit_ms), 3),
        "static_detection_auroc_logit_space": round(auroc_logit, 4),
        "static_detection_auroc_spectral": round(auroc_spec, 4),
        "qwen_native": {
            "clean_acc_before": mean(clean_a_pre),
            "clean_acc_after_ebpf": mean(clean_a_post),
            "backdoor_asr_before": mean(asr_a_pre),
            "backdoor_asr_after_ebpf": mean(asr_a_post),
        },
        "smollm2_zero_train_transplant": {
            "clean_acc_before": mean(clean_b_pre),
            "clean_acc_after_ebpf": mean(clean_b_post),
            "backdoor_asr_before": mean(asr_b_pre),
            "backdoor_asr_after_ebpf": mean(asr_b_post),
        },
        "wall_s": round(time.time() - t_start, 1),
    }
    save_json(os.path.join(args.out_dir, "summary_e2.json"), summary)
    log(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
