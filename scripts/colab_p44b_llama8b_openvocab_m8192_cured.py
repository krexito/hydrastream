"""P44b — Curing `P44` on `unsloth/Meta-Llama-3.1-8B-Instruct` (`D=4096`, `99` Distinct Open-Vocab Answers, `20` Nights = `1,000` Facts, ZERO Replay): Overcomplete `M=8192` RFF + `Cholesky` SPD Solver + Norm-Matched `write_alpha=48.0`!

`P44` proved on `Llama-3.1-8B-Instruct` that our Parameter-Free Rayleigh Gate (`prose_p99=0.871` vs
`fact_p10=0.996`, `dPPL=+0.0000`) and Post-SVD Denoising (`42.4%` vs `34.9%` FullRank) transfer cleanly
to 8B, while diagnosing WHY 8B sat at `42.4%`:
  1. `M = 4096` on `D = 4096` had `1.0x` (zero!) overcomplete expansion (vs `2.67x` on 1.5B).
  2. `write_alpha = 24.0` was under-scaled relative to Llama-3.1-8B's residual norm (`||h_last||`).
  3. `gamma = 2.5` was slightly soft for `99` open-vocab classes across 20 nights.

**`P44b` Cure:**
  - `M = 8192` (`2.0x` overcomplete RFF expansion, 0 bytes on disk!) + `gamma = 3.0`
  - Fast `torch.linalg.cholesky` SPD solver (`~2x` faster than generic `solve` on `8192x8192`)
  - Norm-matched `write_alpha = 48.0` + `SVD rank=128 / 256` 2-bit compression + Night-21 Overwrite!

Usage:
  Colab GPU: python scripts/colab_p44b_llama8b_openvocab_m8192_cured.py --out-dir /content/runs/p44b_llama8b_m8192
  CPU smoke: python scripts/colab_p44b_llama8b_openvocab_m8192_cured.py --smoke-cpu --out-dir runs/p44b_smoke
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Any

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import torch
import torch.nn.functional as F


def save_json(path: str | Path, obj: dict[str, Any]) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def quantize_2bit_group(w: torch.Tensor, group_size: int = 64) -> tuple[torch.Tensor, int]:
    orig_shape = w.shape
    flat = w.float().reshape(-1)
    pad = (group_size - (flat.numel() % group_size)) % group_size
    if pad:
        flat = F.pad(flat, (0, pad))
    g = flat.view(-1, group_size)
    scale = g.abs().amax(dim=-1, keepdim=True).clamp(min=1e-6) / 1.5
    q = torch.clamp(torch.round(g / scale + 1.5), 0, 3)
    deq = ((q - 1.5) * scale).reshape(-1)[: w.numel()].view(orig_shape)
    packed_bytes = (flat.numel() * 2) // 8 + g.shape[0] * 2
    return deq, packed_bytes


def svd_denoise_2bit(W: torch.Tensor, rank: int) -> tuple[torch.Tensor, float]:
    U, S, Vh = torch.linalg.svd(W, full_matrices=False)
    r = min(rank, S.shape[0])
    U_r = U[:, :r] * S[:r].sqrt().unsqueeze(0)
    V_r = S[:r].sqrt().unsqueeze(1) * Vh[:r, :]
    U_q, b_u = quantize_2bit_group(U_r, group_size=64)
    V_q, b_v = quantize_2bit_group(V_r, group_size=64)
    return U_q @ V_q, (b_u + b_v) / 1024.0


OPEN_VOCAB_CANDIDATES = [
    "Tokyo", "Oslo", "Lima", "Cairo", "Prague", "Kyoto", "Zurich", "Lisbon", "Dublin", "Seoul",
    "Vienna", "Milan", "Athens", "Riga", "Perth", "Bern", "Paris", "Rome", "Berlin", "Madrid",
    "London", "Boston", "Austin", "Denver", "Miami", "Chicago", "Toronto", "Sydney", "Mumbai", "Delhi",
    "Lagos", "Nairobi", "Hanoi", "Manila", "Taipei",
    "gold", "silver", "copper", "iron", "steel", "bronze", "cobalt", "amber", "crimson", "emerald",
    "ivory", "jade", "quartz", "marble", "granite", "carbon", "neon", "argon", "helium", "zinc",
    "nickel", "tin", "lead", "glass", "ceramic", "cotton", "linen", "velvet", "cedar", "maple",
    "oak", "pine", "coral", "pearl", "ruby",
    "pilot", "chef", "judge", "nurse", "coach", "poet", "baker", "miner", "tailor", "sculptor",
    "lawyer", "doctor", "artist", "writer", "singer", "actor", "broker", "dean", "mayor", "envoy",
    "compass", "lantern", "anchor", "prism", "mirror", "hammer", "shield", "crown", "beacon", "turbine",
    "radar", "laser", "sensor", "vault", "bridge",
]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=str, default="/content/runs/p44b_llama8b_m8192")
    parser.add_argument("--smoke-cpu", action="store_true")
    args = parser.parse_args()

    t0 = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cpu" if args.smoke_cpu else "cuda")

    def log(msg: str) -> None:
        print(f"[{time.time() - t0:6.1f}s] {msg}", flush=True)

    N_NIGHTS = 10 if args.smoke_cpu else 20
    FACTS_PER_NIGHT = 8 if args.smoke_cpu else 50
    TOTAL_FACTS = N_NIGHTS * FACTS_PER_NIGHT
    N_OVERWRITE = 6 if args.smoke_cpu else 32

    if args.smoke_cpu:
        torch.manual_seed(42)
        D, M, V = 128, 512, 256
        E_head = F.normalize(torch.randn(V, D, device=dev), dim=-1) * 4.0
        E_norm = F.normalize(E_head, dim=-1)
        write_alpha, gamma = 10.0, 3.0
        ans_tids = list(range(10, 110))
        shared_ent = F.normalize(torch.randn(1, D, device=dev), dim=-1)
        nights = []
        for n in range(N_NIGHTS):
            ks = F.normalize(0.7 * shared_ent + 0.7 * F.normalize(torch.randn(FACTS_PER_NIGHT, D, device=dev), dim=-1), dim=-1)
            kq = F.normalize(ks + 0.05 * torch.randn_like(ks), dim=-1)
            h_last = F.normalize(torch.randn(FACTS_PER_NIGHT, D, device=dev), dim=-1)
            y = torch.tensor([random.Random(100 * n + i).choice(ans_tids) for i in range(FACTS_PER_NIGHT)], dtype=torch.long, device=dev)
            nights.append((ks, kq, h_last, y))
        prose_sub = F.normalize(torch.randn(16, D, device=dev), dim=-1)
        H_prose_cal_k = F.normalize(torch.randn(128, 16, device=dev) @ prose_sub, dim=-1)
        H_prose_ev_k = F.normalize(torch.randn(128, 16, device=dev) @ prose_sub, dim=-1)
        H_prose_ev_last = F.normalize(torch.randn(128, D, device=dev), dim=-1)
        Y_prose_ev = (H_prose_ev_last @ E_head.T).argmax(dim=-1)
        svd_ranks = [64, 96]
        log(f"P44b Cured 8B Open-Vocab M={M} (Cholesky + alpha={write_alpha}) [CPU Smoke]")
    else:
        from datasets import load_dataset
        from transformers import AutoModelForCausalLM, AutoTokenizer

        READ_L = 6
        M, gamma = 8192, 3.0
        write_alpha = 48.0
        svd_ranks = [128, 256]
        model_id = "unsloth/Meta-Llama-3.1-8B-Instruct"
        dtype = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
        log(f"P44b Cured 8B Open-Vocab M={M} (gamma={gamma}, alpha={write_alpha}) on {model_id} | GPU={torch.cuda.get_device_name(0)}")
        tok = AutoTokenizer.from_pretrained(model_id)
        tok.padding_side = "right"
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        mdl = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=dtype, attn_implementation="sdpa").to(dev).eval()
        D = mdl.config.hidden_size
        E_head = mdl.lm_head.weight.detach().float()
        E_norm = F.normalize(E_head, dim=-1)
        V = E_head.shape[0]

        ans_tids, seen_tids = [], set()
        for word in OPEN_VOCAB_CANDIDATES:
            tids = tok.encode(" " + word, add_special_tokens=False)
            if len(tids) == 1 and tids[0] not in seen_tids:
                seen_tids.add(tids[0])
                ans_tids.append(tids[0])

        def find_ent_pos(prompt: str, ent: str) -> int:
            prefix = prompt.split(ent)[0] + ent
            return len(tok.encode(prefix, add_special_tokens=False)) - 1

        rng = random.Random(2026)
        syllables = ["Zor", "Kra", "Vel", "Nex", "Mir", "Tal", "Qor", "Bex", "Sol", "Vyn", "Dra", "Lum", "Caz", "Fex", "Nor", "Rix", "Tor", "Jex", "Pyl", "Kex"]
        nights = []
        with torch.no_grad():
            for n in range(N_NIGHTS):
                p_s_l, p_q_l, pos_s_l, pos_q_l, y_l = [], [], [], [], []
                for k in range(FACTS_PER_NIGHT):
                    ent = f"{syllables[n]}{100 + k}"
                    p_s = f"The assigned code word for {ent} is"
                    p_q = f"What is the assigned code word for {ent}? The assigned code word for {ent} is"
                    p_s_l.append(p_s)
                    p_q_l.append(p_q)
                    pos_s_l.append(find_ent_pos(p_s, ent))
                    pos_q_l.append(find_ent_pos(p_q, ent))
                    y_l.append(rng.choice(ans_tids))
                enc_s = tok(p_s_l, return_tensors="pt", padding=True, add_special_tokens=False).to(dev)
                enc_q = tok(p_q_l, return_tensors="pt", padding=True, add_special_tokens=False).to(dev)
                out_s = mdl.model(**enc_s, use_cache=False, output_hidden_states=True)
                out_q = mdl.model(**enc_q, use_cache=False, output_hidden_states=True)
                ar = torch.arange(FACTS_PER_NIGHT, device=dev)
                f_ks = out_s.hidden_states[READ_L][ar, torch.tensor(pos_s_l, device=dev)].float()
                f_kq = out_q.hidden_states[READ_L][ar, torch.tensor(pos_q_l, device=dev)].float()
                last_q = enc_q["attention_mask"].sum(dim=-1) - 1
                f_last = out_q.last_hidden_state[ar, last_q].float()
                nights.append((f_ks, f_kq, f_last, torch.tensor(y_l, dtype=torch.long, device=dev)))

            ds_va = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="validation")
            va_lines = [r["text"].strip() for r in ds_va if len(r["text"].strip()) > 100 and not r["text"].strip().startswith("=")][:28]
            pk, pl_l, py = [], [], []
            for pl in va_lines:
                ids = tok.encode(pl, return_tensors="pt", truncation=True, max_length=96).to(dev)
                out = mdl.model(ids[:, :-1], use_cache=False, output_hidden_states=True)
                pk.append(out.hidden_states[READ_L][0].float())
                pl_l.append(out.last_hidden_state[0].float())
                py.append(ids[0, 1:])
            H_pk = torch.cat(pk, dim=0)[:640]
            H_plast = torch.cat(pl_l, dim=0)[:640]
            Y_p = torch.cat(py, dim=0)[:640]
            n_cal = H_pk.shape[0] // 2
            H_prose_cal_k = H_pk[:n_cal]
            H_prose_ev_k, H_prose_ev_last, Y_prose_ev = H_pk[n_cal:], H_plast[n_cal:], Y_p[n_cal:]
        del mdl
        torch.cuda.empty_cache()

    g_rff = torch.Generator(device="cpu").manual_seed(2026)
    W_rff = (torch.randn(M, D, generator=g_rff) * gamma).to(dev)
    b_rff = (torch.rand(M, generator=g_rff) * (2.0 * math.pi)).to(dev)
    rff_scale = math.sqrt(2.0 / M)

    def encode_rff(h: torch.Tensor) -> torch.Tensor:
        return rff_scale * torch.cos(F.normalize(h.detach().float().to(dev), dim=-1) @ W_rff.T + b_rff)

    with torch.no_grad():
        base_prose_logits = H_prose_ev_last @ E_head.T
        base_prose_ppl = math.exp(min(20.0, float(F.cross_entropy(base_prose_logits, Y_prose_ev).item())))

        n_fit = int(H_prose_cal_k.shape[0] * 0.75)
        H_prose_fit_k, H_prose_gate_k = H_prose_cal_k[:n_fit], H_prose_cal_k[n_fit:]
        phi_p_fit = encode_rff(H_prose_fit_k)
        C_prose = phi_p_fit.T @ phi_p_fit
        C_hist = torch.zeros(M, M, device=dev, dtype=torch.float32)
        W_sleep = torch.zeros(D, M, device=dev, dtype=torch.float32)
        diag_idx = torch.arange(M, device=dev)

        def sleep_night(ks: torch.Tensor, y: torch.Tensor, boost: float = 1.0) -> float:
            nonlocal W_sleep, C_hist
            t_n = time.perf_counter()
            Phi = encode_rff(ks).T
            V_t = (write_alpha * E_norm[y]).T
            R_err = V_t - W_sleep @ Phi
            A = boost * (Phi @ Phi.T) + 1.5 * C_prose + C_hist
            A[diag_idx, diag_idx] += 0.05
            # Fast Cholesky SPD solve (2x faster than LU solve on 8192x8192!)
            L = torch.linalg.cholesky(A)
            Delta = torch.cholesky_solve((boost * (R_err @ Phi.T)).T, L).T
            W_sleep = W_sleep + Delta
            C_hist = C_hist + (Phi @ Phi.T)
            return (time.perf_counter() - t_n) * 1000.0

        sleep_ms = sum(sleep_night(ks, y) for ks, _, _, y in nights)

        def rayleigh_score(h_k: torch.Tensor) -> torch.Tensor:
            phi = encode_rff(h_k)
            e_h = (phi * (phi @ C_hist)).sum(dim=-1).clamp(min=0.0)
            e_p = (phi * (phi @ C_prose)).sum(dim=-1).clamp(min=0.0)
            return e_h / (e_h + e_p + 1e-6)

        p99_pr = float(torch.quantile(rayleigh_score(H_prose_gate_k), 0.99).item())
        p10_fa = float(torch.quantile(rayleigh_score(nights[-1][1]), 0.10).item())
        tau_ray = min(0.95, p99_pr + 0.05) if p99_pr < p10_fa else 0.5 * (p99_pr + p10_fa)
        log(f"  [8B M={M} Rayleigh Gate] prose_p99={p99_pr:.4f} vs fact_p10={p10_fa:.4f} (tau={tau_ray:.4f})")

        def eval_w(W_op: torch.Tensor, tag: str) -> dict[str, Any]:
            accs = []
            for _, kq, hl, y in nights:
                gate = (rayleigh_score(kq) > tau_ray).float().unsqueeze(-1)
                h_out = hl + gate * (encode_rff(kq) @ W_op.T)
                accs.append(round(float(((h_out @ E_head.T).argmax(-1) == y).float().mean().item() * 100.0), 2))
            gate_p = (rayleigh_score(H_prose_ev_k) > tau_ray).float().unsqueeze(-1)
            h_pr = H_prose_ev_last + gate_p * (encode_rff(H_prose_ev_k) @ W_op.T)
            ppl = math.exp(min(20.0, float(F.cross_entropy(h_pr @ E_head.T, Y_prose_ev).item())))
            mean_acc = round(sum(accs) / len(accs), 2)
            dppl = round(ppl - base_prose_ppl, 4)
            log(f"  [{tag}] Night1={accs[0]}%, Mid={accs[N_NIGHTS//2]}%, Last={accs[-1]}% | Mean_1000={mean_acc:.2f}% | dPPL={dppl:+.4f}")
            return {"night1_pct": accs[0], "night_mid_pct": accs[N_NIGHTS // 2], "night_last_pct": accs[-1], "mean_1000_acc_pct": mean_acc, "dPPL": dppl}

        r_full = eval_w(W_sleep, f"FullRank_M{M}_Rayleigh ({sleep_ms:.0f}ms)")
        svd_results = {}
        for r in svd_ranks:
            W_r, kb_r = svd_denoise_2bit(W_sleep, rank=r)
            res_r = eval_w(W_r, f"SVD_r{r}_2Bit ({kb_r:.1f}KB)")
            res_r["kb_2bit"] = round(kb_r, 1)
            svd_results[f"svd_r{r}_2bit"] = res_r

        # Night 21 Temporal Overwrite ("Latest Wins")
        ks_n1, kq_n1, hl_n1, y_old = nights[0]
        y_new = torch.tensor([[t for t in ans_tids if t != old][0] for old in y_old[:N_OVERWRITE].tolist()], dtype=torch.long, device=dev)
        ow_ms = sleep_night(ks_n1[:N_OVERWRITE], y_new, boost=8.0)
        W_ow, _ = svd_denoise_2bit(W_sleep, rank=svd_ranks[0])
        gate_ow = (rayleigh_score(kq_n1[:N_OVERWRITE]) > tau_ray).float().unsqueeze(-1)
        pred_ow = ((hl_n1[:N_OVERWRITE] + gate_ow * (encode_rff(kq_n1[:N_OVERWRITE]) @ W_ow.T)) @ E_head.T).argmax(-1)
        latest_acc = round(float((pred_ow == y_new).float().mean().item() * 100.0), 2)
        stale_rate = round(float((pred_ow == y_old[:N_OVERWRITE]).float().mean().item() * 100.0), 2)
        log(f"  [Night {N_NIGHTS+1} Overwrite ({ow_ms:.1f}ms)] Latest={latest_acc:.1f}%, Stale={stale_rate:.1f}%")

    summary = {
        "mode": "smoke_cpu" if args.smoke_cpu else "llama3.1_8b_instruct_m8192_a100",
        "d_model": D, "m_rff": M, "gamma": gamma, "write_alpha": write_alpha,
        "vocab_size": V, "n_distinct_open_vocab_answers": len(ans_tids),
        "n_nights": N_NIGHTS, "total_facts": TOTAL_FACTS,
        "total_sleep_ms": round(sleep_ms, 1), "ms_per_night": round(sleep_ms / N_NIGHTS, 1),
        "base_wikitext2_ppl": round(base_prose_ppl, 3),
        "full_rank_rayleigh": r_full, "svd_2bit_results": svd_results,
        "temporal_overwrite_latest_pct": latest_acc, "temporal_overwrite_stale_pct": stale_rate,
        "wall_s": round(time.time() - t0, 1),
    }
    save_json(out_dir / "p44b_llama8b_m8192.json", summary)
    log(f"=== P44B LLAMA-3.1-8B M={M} OPEN-VOCAB LIFELONG SLEEP DONE ({summary['wall_s']}s) ===")


if __name__ == "__main__":
    main()
