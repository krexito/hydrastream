"""P36c — Smashing Wall #4: Random Fourier Feature (`RFF`) Gaussian Kernel + Closed-Form Null-Space `BetaEdit` (`Qwen/Qwen2.5-1.5B`, 5 Nights = 160 Facts, ZERO Replay!).

Directly fixes `P36b`'s diagnostic smoking gun (`ReLU` positive-orthant shift pushed `inter_night_cos`
from `0.686 -> 0.919`, capping 5-night mean at `28.75%`):
  - **Bochner Random Fourier Features (`RFF`):**
      `phi(x) = sqrt(2/M) * cos(gamma * (R @ F.normalize(x)) + b)`  (`M = 4096`, deterministic from seed!)
    Approximates the exact shift-invariant Gaussian RBF kernel `exp(-0.5 * gamma^2 * ||x - y||^2)`:
      * Zero positive-orthant bias (`cos in [-1, +1]`).
      * Two different entities (`cos = 0.686`, `||x-y||^2 = 0.628`) at `gamma = 3.5` drop to
        `E[phi(x)^T phi(y)] = exp(-0.5 * 12.25 * 0.628) = 0.021` (**32x more orthogonal!**).
      * A paraphrased query of the SAME entity (`cos ~ 0.95`, `||x-q||^2 ~ 0.10`) stays high (`~0.54`)!
  - **Replay-Free Closed-Form `BetaEdit` + Disjoint Prose Energy Gate:**
    Stores ONLY `(C_prose, C_hist, W_sleep)` — ZERO stored facts, FULL volatile eviction after every night,
    sub-second consolidation, and `0.000000` unplugged bit-exactness!

Usage:
  Colab GPU: python scripts/colab_p36c_rff_kernel_betaedit_sleep.py --out-dir /content/runs/p36c_rff_betaedit
  CPU smoke: python scripts/colab_p36c_rff_kernel_betaedit_sleep.py --smoke-cpu --out-dir runs/p36c_smoke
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


class RFFKernelBetaEditSleep:
    """Replay-free closed-form `BetaEdit` in Random Fourier Feature (RBF kernel) space."""

    def __init__(
        self,
        d_model: int,
        m_rff: int,
        k_prose_fit: torch.Tensor,
        *,
        gamma: float = 3.5,
        lam_prose: float = 1.5,
        lam_ridge: float = 0.05,
        seed: int = 2026,
        device: torch.device = torch.device("cpu"),
    ) -> None:
        self.d_model = d_model
        self.m_rff = m_rff
        self.gamma = gamma
        self.lam_prose = lam_prose
        self.lam_ridge = lam_ridge
        self.device = device

        g = torch.Generator(device="cpu").manual_seed(seed)
        # Standard Gaussian frequencies W ~ N(0, I) scaled by gamma, phase b ~ U(0, 2*pi)
        # Deterministic from seed -> 0 bytes on disk!
        self.W_rff = (torch.randn(m_rff, d_model, generator=g) * gamma).to(device)
        self.b_rff = (torch.rand(m_rff, generator=g) * (2.0 * math.pi)).to(device)
        self.rff_scale = math.sqrt(2.0 / m_rff)

        phi_p = self.encode_rff(k_prose_fit)  # (N_p, M)
        self.C_prose = phi_p.T @ phi_p
        self.C_hist = torch.zeros(m_rff, m_rff, device=device, dtype=torch.float32)
        self.W_sleep = torch.zeros(d_model, m_rff, device=device, dtype=torch.float32)

    @torch.no_grad()
    def encode_rff(self, h_l4: torch.Tensor) -> torch.Tensor:
        xn = F.normalize(h_l4.detach().float().to(self.device), dim=-1)
        return self.rff_scale * torch.cos(xn @ self.W_rff.T + self.b_rff)

    @torch.no_grad()
    def sleep_night(self, k_night: torch.Tensor, v_target: torch.Tensor) -> float:
        """Exact closed-form minimum-interference consolidation for 1 night (ZERO replay of prior nights!)."""
        t0 = time.perf_counter()
        Phi = self.encode_rff(k_night).T  # (M, B)
        V = v_target.detach().float().to(self.device).T  # (D, B)

        R_err = V - self.W_sleep @ Phi
        A = (Phi @ Phi.T) + self.lam_prose * self.C_prose + self.C_hist + self.lam_ridge * torch.eye(self.m_rff, device=self.device)
        B = R_err @ Phi.T
        Delta = torch.linalg.solve(A, B.T).T
        self.W_sleep = self.W_sleep + Delta
        self.C_hist = self.C_hist + (Phi @ Phi.T)
        return (time.perf_counter() - t0) * 1000.0

    @torch.no_grad()
    def apply(self, h_l4: torch.Tensor, h_l28: torch.Tensor, enabled: bool = True, norm_gate_tau: float | None = None) -> torch.Tensor:
        if not enabled:
            return h_l28
        phi = self.encode_rff(h_l4)
        delta = phi @ self.W_sleep.T
        if norm_gate_tau is not None:
            gate = (delta.norm(dim=-1, keepdim=True) > norm_gate_tau).float()
            delta = delta * gate
        return h_l28.to(self.device) + delta.to(h_l28.dtype)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=str, default="/content/runs/p36c_rff_betaedit")
    parser.add_argument("--smoke-cpu", action="store_true")
    args = parser.parse_args()

    t0 = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cpu" if args.smoke_cpu else "cuda")

    def log(msg: str) -> None:
        print(f"[{time.time() - t0:6.1f}s] {msg}", flush=True)

    N_NIGHTS = 5
    FACTS_PER_NIGHT = 12 if args.smoke_cpu else 32
    TOTAL_FACTS = N_NIGHTS * FACTS_PER_NIGHT

    if args.smoke_cpu:
        torch.manual_seed(42)
        D, M, V = 64, 512, 256
        E_head = F.normalize(torch.randn(V, D, device=dev), dim=-1) * 4.0
        E_norm = F.normalize(E_head, dim=-1)
        write_alpha = 6.0
        shared_ent = F.normalize(torch.randn(1, D, device=dev), dim=-1)
        nights = []
        for _ in range(N_NIGHTS):
            ks = F.normalize(0.8 * shared_ent + 0.6 * F.normalize(torch.randn(FACTS_PER_NIGHT, D, device=dev), dim=-1), dim=-1)
            kq = F.normalize(ks + 0.06 * torch.randn_like(ks), dim=-1)
            h28 = F.normalize(torch.randn(FACTS_PER_NIGHT, D, device=dev), dim=-1)
            y = torch.randint(0, V, (FACTS_PER_NIGHT,), device=dev)
            nights.append((ks, kq, h28, y))
        prose_sub = F.normalize(torch.randn(16, D, device=dev), dim=-1)
        H_prose_cal_k = F.normalize(torch.randn(128, 16, device=dev) @ prose_sub, dim=-1)
        H_prose_ev_k = F.normalize(torch.randn(128, 16, device=dev) @ prose_sub, dim=-1)
        H_prose_ev_28 = F.normalize(torch.randn(128, D, device=dev), dim=-1)
        Y_prose_ev = (H_prose_ev_28 @ E_head.T).argmax(dim=-1)
        log(f"P36c RFF-Kernel BetaEdit ({N_NIGHTS} nights x {FACTS_PER_NIGHT} correlated facts) [CPU Smoke]")
    else:
        from datasets import load_dataset
        from transformers import AutoModelForCausalLM, AutoTokenizer

        READ_L4, M = 4, 4096
        write_alpha = 32.0
        dtype = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
        log(f"P36c RFF-Kernel BetaEdit ({N_NIGHTS} nights x {FACTS_PER_NIGHT} = {TOTAL_FACTS} facts, M={M}) on Qwen/Qwen2.5-1.5B | GPU={torch.cuda.get_device_name(0)}")
        tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-1.5B")
        tok.padding_side = "right"
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        mdl = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-1.5B", torch_dtype=dtype, attn_implementation="sdpa").to(dev).eval()
        D = mdl.config.hidden_size
        E_head = mdl.lm_head.weight.detach().float()
        E_norm = F.normalize(E_head, dim=-1)
        V = E_head.shape[0]

        def find_ent_pos(prompt: str, ent: str) -> int:
            prefix = prompt.split(ent)[0] + ent
            return len(tok.encode(prefix, add_special_tokens=False)) - 1

        rng = random.Random(2026)
        cities = ["Tokyo", "Oslo", "Lima", "Cairo", "Prague", "Kyoto", "Zurich", "Lisbon", "Dublin", "Seoul", "Vienna", "Milan", "Athens", "Riga", "Perth", "Bern"]
        prefixes = ["Zorvex", "Kralon", "Veltrix", "Nexora", "Mireon"]
        nights = []
        with torch.no_grad():
            for n in range(N_NIGHTS):
                f_ks, f_kq, f_h28, f_y = [], [], [], []
                for k in range(FACTS_PER_NIGHT):
                    ent = f"{prefixes[n]}{100 + k}"
                    city = rng.choice(cities)
                    tid = tok.encode(" " + city, add_special_tokens=False)[0]
                    p_s = f"The headquarters of {ent} is located in"
                    p_q = f"Where is {ent} headquartered? The headquarters of {ent} is located in"
                    ids_s = tok.encode(p_s, return_tensors="pt", add_special_tokens=False).to(dev)
                    ids_q = tok.encode(p_q, return_tensors="pt", add_special_tokens=False).to(dev)
                    out_s = mdl.model(ids_s, use_cache=False, output_hidden_states=True)
                    out_q = mdl.model(ids_q, use_cache=False, output_hidden_states=True)
                    f_ks.append(out_s.hidden_states[READ_L4][0, find_ent_pos(p_s, ent)].float())
                    f_kq.append(out_q.hidden_states[READ_L4][0, find_ent_pos(p_q, ent)].float())
                    f_h28.append(out_q.last_hidden_state[0, -1].float())
                    f_y.append(tid)
                nights.append((torch.stack(f_ks), torch.stack(f_kq), torch.stack(f_h28), torch.tensor(f_y, dtype=torch.long, device=dev)))

            ds_va = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="validation")
            va_lines = [r["text"].strip() for r in ds_va if len(r["text"].strip()) > 100 and not r["text"].strip().startswith("=")][:28]
            pk, p28, py = [], [], []
            for pl in va_lines:
                ids = tok.encode(pl, return_tensors="pt", truncation=True, max_length=96).to(dev)
                out = mdl.model(ids[:, :-1], use_cache=False, output_hidden_states=True)
                pk.append(out.hidden_states[READ_L4][0].float())
                p28.append(out.last_hidden_state[0].float())
                py.append(ids[0, 1:])
            H_pk = torch.cat(pk, dim=0)[:640]
            H_p28 = torch.cat(p28, dim=0)[:640]
            Y_p = torch.cat(py, dim=0)[:640]
            n_cal = H_pk.shape[0] // 2
            H_prose_cal_k = H_pk[:n_cal]
            H_prose_ev_k, H_prose_ev_28, Y_prose_ev = H_pk[n_cal:], H_p28[n_cal:], Y_p[n_cal:]
        del mdl
        torch.cuda.empty_cache()

    with torch.no_grad():
        base_prose_logits = H_prose_ev_28 @ E_head.T
        base_prose_ppl = math.exp(min(20.0, float(F.cross_entropy(base_prose_logits, Y_prose_ev).item())))

    n_fit = int(H_prose_cal_k.shape[0] * 0.75)
    H_prose_fit_k, H_prose_gate_k = H_prose_cal_k[:n_fit], H_prose_cal_k[n_fit:]

    def run_gamma(gamma: float) -> dict[str, Any]:
        obj = RFFKernelBetaEditSleep(D, M, H_prose_fit_k, gamma=gamma, lam_prose=1.5, lam_ridge=0.05, device=dev)
        sleep_ms = sum(obj.sleep_night(ks, write_alpha * E_norm[y]) for ks, _, _, y in nights)
        with torch.no_grad():
            cal_norms = (obj.encode_rff(H_prose_gate_k) @ obj.W_sleep.T).norm(dim=-1)
            tau_gate = float(torch.quantile(cal_norms, 0.99).item()) * 1.15

            per_night_u, per_night_g = [], []
            for _, kq, h28, y in nights:
                au = float(((obj.apply(kq, h28, True, None) @ E_head.T).argmax(-1) == y).float().mean().item() * 100.0)
                ag = float(((obj.apply(kq, h28, True, tau_gate) @ E_head.T).argmax(-1) == y).float().mean().item() * 100.0)
                per_night_u.append(round(au, 2))
                per_night_g.append(round(ag, 2))
            ppl_u = math.exp(min(20.0, float(F.cross_entropy(obj.apply(H_prose_ev_k, H_prose_ev_28, True, None) @ E_head.T, Y_prose_ev).item())))
            ppl_g = math.exp(min(20.0, float(F.cross_entropy(obj.apply(H_prose_ev_k, H_prose_ev_28, True, tau_gate) @ E_head.T, Y_prose_ev).item())))
            unplugged = float(((obj.apply(H_prose_ev_k, H_prose_ev_28, False) @ E_head.T) - base_prose_logits).abs().max().item())

            k1_raw, k2_raw = F.normalize(nights[0][0], dim=-1), F.normalize(nights[1][0], dim=-1)
            raw_cos = float((k1_raw @ k2_raw.T).mean().item())
            p1, p2 = obj.encode_rff(nights[0][0]), obj.encode_rff(nights[1][0])
            rff_cos = float((p1 @ p2.T).mean().item())
            same_cos = float((obj.encode_rff(nights[0][0]) * obj.encode_rff(nights[0][1])).sum(dim=-1).mean().item())

        res = {
            "gamma": gamma,
            "total_sleep_ms": round(sleep_ms, 1),
            "inter_night_cos_raw": round(raw_cos, 4),
            "inter_night_cos_rff": round(rff_cos, 4),
            "same_entity_paraphrase_cos_rff": round(same_cos, 4),
            "ungated_per_night_pct": per_night_u,
            "ungated_mean_pct": round(sum(per_night_u) / len(per_night_u), 2),
            "ungated_dPPL": round(ppl_u - base_prose_ppl, 4),
            "gated_tau": round(tau_gate, 3),
            "gated_per_night_pct": per_night_g,
            "gated_mean_pct": round(sum(per_night_g) / len(per_night_g), 2),
            "gated_dPPL": round(ppl_g - base_prose_ppl, 4),
            "unplugged_diff": unplugged,
        }
        log(
            f"  [RFF gamma={gamma:.1f}] cos: inter={raw_cos:.3f}->{rff_cos:.3f}, same={same_cos:.3f} | "
            f"Gated Night1->5={per_night_g} (Mean={res['gated_mean_pct']:.1f}%, dPPL={res['gated_dPPL']:+.4f}) | "
            f"Ungated Mean={res['ungated_mean_pct']:.1f}% (dPPL={res['ungated_dPPL']:+.4f}) | {sleep_ms:.1f}ms"
        )
        return res

    r_g15 = run_gamma(1.5)
    r_g20 = run_gamma(2.0)
    r_g25 = run_gamma(2.5)

    summary = {
        "mode": "smoke_cpu" if args.smoke_cpu else "qwen2.5_1.5b_a100",
        "d_model": D,
        "m_rff": M,
        "n_nights": N_NIGHTS,
        "total_facts": TOTAL_FACTS,
        "base_wikitext2_ppl": round(base_prose_ppl, 3),
        "rff_gamma_1_5": r_g15,
        "rff_gamma_2_0": r_g20,
        "rff_gamma_2_5": r_g25,
        "wall_s": round(time.time() - t0, 1),
    }
    save_json(out_dir / "p36c_rff_betaedit.json", summary)
    log(f"=== P36C RFF-KERNEL BETAEDIT DONE ({summary['wall_s']}s) ===")


if __name__ == "__main__":
    main()
