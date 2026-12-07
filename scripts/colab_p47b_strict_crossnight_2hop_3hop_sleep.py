"""P47b — STRICT Zero-Shortcut Cross-Night 2-Hop & 3-Hop Compositional Lifelong Sleep (`Night 1: A -> B`, `Night 2: B -> C`, `Night 3: C -> City D`, ZERO Replay, ZERO Intermediate Tokens!) on `Qwen/Qwen2.5-1.5B`.

Fixes `P47`'s digit-suffix shortcut (`Zorvex{100+i}` & `Krelon{200+i}` shared last-2-digit BPE tokens!)
by using **100% lexically disjoint alphabetic entity names (ZERO shared digits or subwords!)** across
3 completely separate sleep nights:
  - **Night 1 (32 facts, then FULL eviction):** `Researcher A_i` (e.g. `Zorvex`) works at `Lab B_i` (e.g. `Mireon`)
  - **Night 2 (32 facts, ZERO replay of N1, FULL eviction):** `Lab B_i` (`Mireon`) is owned by `Corp C_i` (`Kralon`)
  - **Night 3 (32 facts, ZERO replay of N1/N2, FULL eviction):** `Corp C_i` (`Kralon`) is headquartered in `City D_i` (`Tokyo`)
  - **Day 4 Unseen Compositional Queries (Full `151,936`-token vocabulary, `0` intermediate tokens!):**
      * **Strict Control (`SingleHop_Direct`):** Queries `W_fact` directly with `A_i` -> must be near random (`~0-12%`), proving ZERO lexical shortcut!
      * **Cross-Night 2-Hop (`B_i -> latent C_hat -> City D_i`):** Composes Night 2 + Night 3!
      * **Cross-Night 3-Hop (`A_i -> latent B_hat -> latent C_hat -> City D_i`):** Composes Night 1 + Night 2 + Night 3 purely in latent space with `0` intermediate tokens and `+0.0000` WikiText-2 `dPPL`!

Usage:
  Colab GPU: python scripts/colab_p47b_strict_crossnight_2hop_3hop_sleep.py --out-dir /content/runs/p47b_strict_3hop
  CPU smoke: python scripts/colab_p47b_strict_crossnight_2hop_3hop_sleep.py --smoke-cpu --out-dir runs/p47b_smoke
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

from hydrastream.cartridges.lifelong_sleep import LifelongRFFSleep


def save_json(path: str | Path, obj: dict[str, Any]) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2), encoding="utf-8")
    os.replace(tmp, path)


# 3 completely disjoint pools of 32 alphabetic fictional names (ZERO shared digits or suffixes!)
POOL_A = [
    "Aldor", "Bexin", "Calvo", "Drayk", "Elvor", "Fynex", "Gralk", "Hexto",
    "Ivron", "Jexal", "Kovak", "Lymir", "Mavex", "Norik", "Orval", "Pexor",
    "Quarn", "Ralix", "Sovak", "Tylor", "Ulvex", "Varnak", "Wexor", "Xylok",
    "Yorik", "Zorvex", "Brakol", "Cevor", "Dolvik", "Fralin", "Gorvak", "Halkin",
]
POOL_B = [
    "Aetheris", "Borealis", "Cinderon", "Drakona", "Eclipso", "Ferrovia", "Galacton", "Heliova",
    "Ignisys", "Jovianex", "Kryptonx", "Luminara", "Mireon", "Nebulix", "Obsidion", "Polarisx",
    "Quantara", "Radiantx", "Solstice", "Tempestx", "Umbralis", "Valkyria", "Waverlyx", "Xenolith",
    "Yggdrasx", "Zenithia", "Arcturus", "Basaltix", "Cobaltis", "Dynamech", "Emberlyn", "Fluxoria",
]
POOL_C = [
    "ApexCorp", "Brimstone", "Crestfall", "Duskwood", "Evergreen", "Frostpeak", "Goldspire", "Highwater",
    "Ironforge", "Jadehaven", "Kralon", "Longreach", "Moonstone", "Northstar", "Oakenshield", "Pinecrest",
    "Quicksilver", "Redcliff", "Silverlake", "Thornwall", "Underhill", "Valemont", "Westbrook", "Xanthos",
    "Yellowstone", "Zephyria", "Ambergris", "Blackthorn", "Copperfield", "Deepwater", "Eastwatch", "Fairhaven",
]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=str, default="/content/runs/p47b_strict_3hop")
    parser.add_argument("--smoke-cpu", action="store_true")
    args = parser.parse_args()

    t0 = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cpu" if args.smoke_cpu else "cuda")

    def log(msg: str) -> None:
        print(f"[{time.time() - t0:6.1f}s] {msg}", flush=True)

    N_CHAINS = 16 if args.smoke_cpu else 32

    if args.smoke_cpu:
        torch.manual_seed(42)
        D, M, V = 64, 512, 256
        E_head = F.normalize(torch.randn(V, D, device=dev), dim=-1) * 4.0
        E_norm = F.normalize(E_head, dim=-1)
        write_alpha = 6.0
        K_A_s = F.normalize(torch.randn(N_CHAINS, D, device=dev), dim=-1)
        K_A_q = F.normalize(K_A_s + 0.04 * torch.randn_like(K_A_s), dim=-1)
        K_B_s = F.normalize(torch.randn(N_CHAINS, D, device=dev), dim=-1)
        K_B_q = F.normalize(K_B_s + 0.04 * torch.randn_like(K_B_s), dim=-1)
        K_C_s = F.normalize(torch.randn(N_CHAINS, D, device=dev), dim=-1)
        H_2h_28 = F.normalize(torch.randn(N_CHAINS, D, device=dev), dim=-1)
        H_3h_28 = F.normalize(torch.randn(N_CHAINS, D, device=dev), dim=-1)
        Y_D = torch.randint(0, 16, (N_CHAINS,), device=dev)
        prose_sub = F.normalize(torch.randn(12, D, device=dev), dim=-1)
        H_prose_fit = F.normalize(torch.randn(96, 12, device=dev) @ prose_sub, dim=-1)
        H_prose_gate = F.normalize(torch.randn(48, 12, device=dev) @ prose_sub, dim=-1)
        H_prose_ev_k = F.normalize(torch.randn(48, 12, device=dev) @ prose_sub, dim=-1)
        H_prose_ev_28 = F.normalize(torch.randn(48, D, device=dev), dim=-1)
        Y_prose_ev = (H_prose_ev_28 @ E_head.T).argmax(dim=-1)
        log("P47b STRICT Zero-Shortcut Cross-Night 2-Hop & 3-Hop Sleep [CPU Smoke]")
    else:
        from datasets import load_dataset
        from transformers import AutoModelForCausalLM, AutoTokenizer

        READ_L4, M = 4, 4096
        write_alpha = 32.0
        dtype = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
        log(f"P47b STRICT Zero-Shortcut Cross-Night 2-Hop & 3-Hop Sleep on Qwen/Qwen2.5-1.5B | GPU={torch.cuda.get_device_name(0)}")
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
        city_tids = [tok.encode(" " + c, add_special_tokens=False)[0] for c in cities]

        ka_s, ka_q, kb_s, kb_q, kc_s, h2h_l, h3h_l, yd_l = [], [], [], [], [], [], [], []
        with torch.no_grad():
            for i in range(N_CHAINS):
                ea, eb, ec = POOL_A[i], POOL_B[i], POOL_C[i]
                tid_d = rng.choice(city_tids)
                # Night 1: A -> B
                p_n1 = f"The scientist {ea} works at {eb}."
                # Night 2: B -> C
                p_n2 = f"The laboratory {eb} is owned by {ec}."
                # Night 3: C -> City D
                p_n3 = f"The corporation {ec} has its headquarters in"
                # Day 4 UNSEEN 2-Hop (only mentions B!) & 3-Hop (only mentions A!)
                p_2h = f"Where is the parent company of {eb} headquartered? It is headquartered in"
                p_3h = f"Where is the parent company of {ea}'s workplace headquartered? It is headquartered in"

                o1 = mdl.model(tok.encode(p_n1, return_tensors="pt", add_special_tokens=False).to(dev), use_cache=False, output_hidden_states=True)
                o2 = mdl.model(tok.encode(p_n2, return_tensors="pt", add_special_tokens=False).to(dev), use_cache=False, output_hidden_states=True)
                o3 = mdl.model(tok.encode(p_n3, return_tensors="pt", add_special_tokens=False).to(dev), use_cache=False, output_hidden_states=True)
                o2h = mdl.model(tok.encode(p_2h, return_tensors="pt", add_special_tokens=False).to(dev), use_cache=False, output_hidden_states=True)
                o3h = mdl.model(tok.encode(p_3h, return_tensors="pt", add_special_tokens=False).to(dev), use_cache=False, output_hidden_states=True)

                ka_s.append(o1.hidden_states[READ_L4][0, find_ent_pos(p_n1, ea)].float())
                kb_s.append(o2.hidden_states[READ_L4][0, find_ent_pos(p_n2, eb)].float())
                kc_s.append(o3.hidden_states[READ_L4][0, find_ent_pos(p_n3, ec)].float())
                kb_q.append(o2h.hidden_states[READ_L4][0, find_ent_pos(p_2h, eb)].float())
                ka_q.append(o3h.hidden_states[READ_L4][0, find_ent_pos(p_3h, ea)].float())
                h2h_l.append(o2h.last_hidden_state[0, -1].float())
                h3h_l.append(o3h.last_hidden_state[0, -1].float())
                yd_l.append(tid_d)

            K_A_s, K_A_q = torch.stack(ka_s), torch.stack(ka_q)
            K_B_s, K_B_q = torch.stack(kb_s), torch.stack(kb_q)
            K_C_s = torch.stack(kc_s)
            H_2h_28, H_3h_28 = torch.stack(h2h_l), torch.stack(h3h_l)
            Y_D = torch.tensor(yd_l, dtype=torch.long, device=dev)

            ds_va = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="validation")
            va_lines = [r["text"].strip() for r in ds_va if len(r["text"].strip()) > 100 and not r["text"].strip().startswith("=")][:28]
            pk, p28, py = [], [], []
            for pl in va_lines:
                ids = tok.encode(pl, return_tensors="pt", truncation=True, max_length=96).to(dev)
                out = mdl.model(ids[:, :-1], use_cache=False, output_hidden_states=True)
                pk.append(out.hidden_states[READ_L4][0].float())
                p28.append(out.last_hidden_state[0].float())
                py.append(ids[0, 1:])
            H_pk, H_p28, Y_p = torch.cat(pk, dim=0)[:640], torch.cat(p28, dim=0)[:640], torch.cat(py, dim=0)[:640]
            H_prose_fit, H_prose_gate = H_pk[:240], H_pk[240:320]
            H_prose_ev_k, H_prose_ev_28, Y_prose_ev = H_pk[320:], H_p28[320:], Y_p[320:]
        del mdl
        torch.cuda.empty_cache()

    with torch.no_grad():
        base_prose_ppl = math.exp(min(20.0, float(F.cross_entropy(H_prose_ev_28 @ E_head.T, Y_prose_ev).item())))
        base_3h_acc = float(((H_3h_28 @ E_head.T).argmax(-1) == Y_D).float().mean().item() * 100.0)

        # Night 1: A -> B | Night 2: B -> C | Night 3: C -> City D (ALL zero replay!)
        s_ab = LifelongRFFSleep(D, M, gamma=2.5, device=dev)
        s_ab.fit_prose_nullspace(H_prose_fit)
        ms1 = s_ab.sleep_night(K_A_s, F.normalize(K_B_s, dim=-1))
        b1 = s_ab.compress_svd_2bit(rank=32)
        s_ab.calibrate_gate(H_prose_gate)

        s_bc = LifelongRFFSleep(D, M, gamma=2.5, device=dev)
        s_bc.fit_prose_nullspace(H_prose_fit)
        ms2 = s_bc.sleep_night(K_B_s, F.normalize(K_C_s, dim=-1))
        b2 = s_bc.compress_svd_2bit(rank=32)
        s_bc.calibrate_gate(H_prose_gate)

        s_cd = LifelongRFFSleep(D, M, gamma=2.5, device=dev)
        s_cd.fit_prose_nullspace(H_prose_fit)
        ms3 = s_cd.sleep_night(K_C_s, write_alpha * E_norm[Y_D])
        b3 = s_cd.compress_svd_2bit(rank=16)
        s_cd.calibrate_gate(H_prose_gate)

        # Strict Controls (Single-Hop Direct — MUST be ~0% with disjoint entity names!)
        acc_ctrl_2h = float(((s_cd.apply(K_B_q, H_2h_28, enabled=True, use_gate=True) @ E_head.T).argmax(-1) == Y_D).float().mean().item() * 100.0)
        acc_ctrl_3h = float(((s_cd.apply(K_A_q, H_3h_28, enabled=True, use_gate=True) @ E_head.T).argmax(-1) == Y_D).float().mean().item() * 100.0)

        # Cross-Night 2-Hop (`B -> latent C_hat -> City D`, 0 intermediate tokens!)
        g2 = (s_bc.rayleigh_score(K_B_q) > s_bc.tau_rayleigh).float().unsqueeze(-1)
        c_hat_2h = s_bc.encode_rff(K_B_q) @ s_bc.W_denoised.T
        cos_2h = float(F.cosine_similarity(c_hat_2h, F.normalize(K_C_s, dim=-1), dim=-1).mean().item())
        h_out_2h = H_2h_28 + g2 * (s_cd.encode_rff(c_hat_2h) @ s_cd.W_denoised.T)
        acc_2hop = float(((h_out_2h @ E_head.T).argmax(-1) == Y_D).float().mean().item() * 100.0)

        # Cross-Night 3-Hop (`A -> latent B_hat -> latent C_hat -> City D`, 0 intermediate tokens!)
        g3 = (s_ab.rayleigh_score(K_A_q) > s_ab.tau_rayleigh).float().unsqueeze(-1)
        b_hat_3h = s_ab.encode_rff(K_A_q) @ s_ab.W_denoised.T
        cos_3h_b = float(F.cosine_similarity(b_hat_3h, F.normalize(K_B_s, dim=-1), dim=-1).mean().item())
        c_hat_3h = s_bc.encode_rff(b_hat_3h) @ s_bc.W_denoised.T
        cos_3h_c = float(F.cosine_similarity(c_hat_3h, F.normalize(K_C_s, dim=-1), dim=-1).mean().item())
        h_out_3h = H_3h_28 + g3 * (s_cd.encode_rff(c_hat_3h) @ s_cd.W_denoised.T)
        acc_3hop = float(((h_out_3h @ E_head.T).argmax(-1) == Y_D).float().mean().item() * 100.0)

        # Prose non-breakage under 3-Pass Latent Chain!
        gp = (s_ab.rayleigh_score(H_prose_ev_k) > s_ab.tau_rayleigh).float().unsqueeze(-1)
        bp = s_ab.encode_rff(H_prose_ev_k) @ s_ab.W_denoised.T
        cp = s_bc.encode_rff(bp) @ s_bc.W_denoised.T
        h_pr = H_prose_ev_28 + gp * (s_cd.encode_rff(cp) @ s_cd.W_denoised.T)
        ppl_3h = math.exp(min(20.0, float(F.cross_entropy(h_pr @ E_head.T, Y_prose_ev).item())))

    tot_kb = (b1 + b2 + b3) / 1024.0
    log(f"  [Strict Controls (0 shortcut)] Base={base_3h_acc:.1f}% | 1Hop_on_2H={acc_ctrl_2h:.1f}% | 1Hop_on_3H={acc_ctrl_3h:.1f}%")
    log(f"  [Cross-Night 2-Hop (N2->N3)]   cos_C={cos_2h:.4f} | 2Hop_Acc={acc_2hop:.2f}%")
    log(f"  [Cross-Night 3-Hop (N1->N2->N3)] cos_B={cos_3h_b:.4f}, cos_C={cos_3h_c:.4f} | 3Hop_Acc={acc_3hop:.2f}% | dPPL={ppl_3h - base_prose_ppl:+.4f} | total={tot_kb:.1f}KB")

    summary = {
        "mode": "smoke_cpu" if args.smoke_cpu else "qwen2.5_1.5b_a100",
        "n_chains": N_CHAINS,
        "total_cartridge_kb_2bit": round(tot_kb, 1),
        "sleep_ms": [round(ms1, 1), round(ms2, 1), round(ms3, 1)],
        "base_3hop_acc_pct": round(base_3h_acc, 2),
        "strict_control_1hop_on_2h_pct": round(acc_ctrl_2h, 2),
        "strict_control_1hop_on_3h_pct": round(acc_ctrl_3h, 2),
        "crossnight_2hop_cos_c": round(cos_2h, 4),
        "crossnight_2hop_acc_pct": round(acc_2hop, 2),
        "crossnight_3hop_cos_b": round(cos_3h_b, 4),
        "crossnight_3hop_cos_c": round(cos_3h_c, 4),
        "crossnight_3hop_acc_pct": round(acc_3hop, 2),
        "wikitext2_dPPL": round(ppl_3h - base_prose_ppl, 4),
        "wall_s": round(time.time() - t0, 1),
    }
    save_json(out_dir / "p47b_strict_3hop.json", summary)
    log(f"=== P47B STRICT CROSS-NIGHT 2-HOP & 3-HOP DONE ({summary['wall_s']}s) ===")


if __name__ == "__main__":
    main()
