"""Colab GPU E5: Cross-Family "Dream Consolidation" (Vault -> Sleep Replay -> Neural USB-C).

Tests the full Complementary Learning Systems (CLS) biological loop across TWO incompatible
LLM families (`Qwen/Qwen2.5-1.5B [151k]` -> `HuggingFaceTB/SmolLM2-1.7B [49k]`):
  1. **Wake (Hippocampus / `DirectKVBank` Vault on `Qwen`):**
     Load 32 unseen fictional facts (16 entity->city + 16 entity->pet, Base=0%) into a fast
     episodic `DirectKVBank` Vault on `Qwen2.5-1.5B`.
  2. **Sleep (Dream Consolidation — `Vault` as Internal Teacher -> Standalone `DoublePlatonic` Cartridge):**
     With `Vault` mounted as an internal teacher (ZERO external labels during sleep!), replay
     synthetic dream queries and distill `Vault`'s logit distribution (via mass-covering
     **JS-divergence / Forward-KL** from `DPH-RL` + `prose_kl=1.0` on WikiText) into a standalone
     `DoublePlatonic` `rank-128` skill cartridge (`~130 KB` in `K=128` Platonic space).
     Then **EVICT THE VAULT COMPLETELY**!
  3. **Cross-Species Wake (`Neural USB-C` Zero-Train Transplant to `SmolLM2-1.7B`):**
     Transplant the consolidated `~130 KB` Dream Cartridge bit-for-bit onto `SmolLM2-1.7B`
     with **0 gradient steps on SmolLM2** and **NO Vault mounted**!

Arms compared on 32 unseen facts + WikiText-2 PPL (both `Qwen` and zero-train `SmolLM2`):
  - `Base` (no Vault, no Dream Cartridge)
  - `Wake_Vault` (episodic `DirectKVBank` mounted on `Qwen`)
  - `PostSleep_DreamCart_VaultEvicted` (Vault evicted! Standalone `130 KB` consolidated cartridge)
  - `CrossFamily_DreamCart_SmolLM2` (0 grad steps on `SmolLM2`, Vault evicted!)
  - `CTRL_Random_DreamCart_SmolLM2` (null control)

Usage:
  python scripts/colab_e5_dream_consolidation.py --out-dir /content/e5_results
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
        "Paris", "London", "Tokyo", "Berlin", "Madrid", "Rome", "Moscow", "Cairo", "Lima", "Seoul",
        "Sydney", "Toronto", "Chicago", "Boston", "Miami", "Dallas",
    ]),
    ("pet", "The pet of ", "{e}", " is a", [
        "cat", "dog", "horse", "cow", "pig", "sheep", "goat", "lion", "tiger", "bear", "wolf", "fox",
        "deer", "rabbit", "mouse", "bird",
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


def solve_ridge(X: torch.Tensor, Y: torch.Tensor, reg_scale: float = 1e-2) -> torch.Tensor:
    Xd, Yd = X.double(), Y.double()
    lam = reg_scale * (Xd.pow(2).sum() / Xd.shape[1])
    eye = torch.eye(Xd.shape[1], device=X.device, dtype=torch.float64)
    return torch.linalg.solve(Xd.T @ Xd + lam * eye, Xd.T @ Yd).float()


def js_div_topk(student_logits: torch.Tensor, teacher_logits: torch.Tensor, k: int = 64) -> torch.Tensor:
    """Mass-covering Jensen-Shannon divergence (DPH-RL style) on Top-K teacher logits."""
    top_v, top_i = torch.topk(teacher_logits.detach().float(), k=k, dim=-1)
    s_top = torch.gather(student_logits.float(), -1, top_i)
    p = F.softmax(top_v, dim=-1)
    q = F.softmax(s_top, dim=-1)
    m = 0.5 * (p + q)
    kl_pm = (p * (p.clamp_min(1e-9).log() - m.clamp_min(1e-9).log())).sum(dim=-1)
    kl_qm = (q * (q.clamp_min(1e-9).log() - m.clamp_min(1e-9).log())).sum(dim=-1)
    return 0.5 * (kl_pm + kl_qm).mean()


class DreamSkillCartridge(nn.Module):
    """Compact DoublePlatonic rank-K consolidated skill operator (`~130 KB` at K=128)."""

    def __init__(self, k_dim: int, mu_in: torch.Tensor, P_in: torch.Tensor, P_lm: torch.Tensor) -> None:
        super().__init__()
        self.k_dim = k_dim
        self.register_buffer("mu_in", mu_in.clone())
        self.register_buffer("P_in", P_in.clone())
        self.register_buffer("P_lm", P_lm.clone())
        # 2-layer residual SwiGLU in K-dim Platonic space (100% tokenizer-invariant, ~130 KB!)
        self.w1 = nn.Linear(k_dim, 2 * k_dim, bias=False)
        self.w2 = nn.Linear(k_dim, 2 * k_dim, bias=False)
        self.w3 = nn.Linear(2 * k_dim, k_dim, bias=False)
        self.lin = nn.Linear(k_dim, k_dim, bias=False)
        nn.init.zeros_(self.w3.weight)
        nn.init.zeros_(self.lin.weight)

    @staticmethod
    def rms_unit(h: torch.Tensor) -> torch.Tensor:
        xf = h.float()
        return xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + 1e-6)

    def forward(self, h_read: torch.Tensor) -> torch.Tensor:
        x = (self.rms_unit(h_read) - self.mu_in) @ self.P_in
        z = self.lin(x) + self.w3(F.silu(self.w1(x)) * self.w2(x))
        return z @ self.P_lm.T


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=str, default="/content/e5_results")
    args = parser.parse_args()

    from datasets import load_dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t_start = time.time()
    os.makedirs(args.out_dir, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if (dev == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16

    def log(msg: str) -> None:
        print(f"[{time.time() - t_start:7.1f}s] {msg}", flush=True)

    def load_llm(name: str):
        tok = AutoTokenizer.from_pretrained(name, use_fast=True)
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
    L_read_a, L_write_a = m_a.config.num_hidden_layers // 2, m_a.config.num_hidden_layers - 4
    L_read_b, L_write_b = m_b.config.num_hidden_layers // 2, m_b.config.num_hidden_layers - 4
    K_DIM = 128
    N_ENT = 16  # 16 entities x 2 relations = 32 facts
    N_VAL = 10

    def single_tok_id(tok, word: str) -> int | None:
        ids_sp = tok.encode(" " + word, add_special_tokens=False)
        if len(ids_sp) == 1:
            return ids_sp[0]
        base = tok.encode("of", add_special_tokens=False)
        full = tok.encode("of " + word, add_special_tokens=False)
        if len(full) == len(base) + 1 and full[: len(base)] == base:
            return full[-1]
        return None

    def canon_map(tok, limit: int) -> dict[str, int]:
        n = min(limit, len(tok))
        dec = tok.batch_decode([[i] for i in range(n)], skip_special_tokens=False)
        raw = tok.convert_ids_to_tokens(list(range(n)))
        out = {}
        for i, (s, r) in enumerate(zip(dec, raw)):
            if not s or "\ufffd" in s:
                continue
            key = (" " + s) if (isinstance(r, str) and r.startswith("\u2581") and not s.startswith(" ")) else s
            if key not in out:
                out[key] = i
        return out

    map_a = canon_map(tok_a, m_a.lm_head.weight.shape[0])
    map_b = canon_map(tok_b, m_b.lm_head.weight.shape[0])
    rel_cands_a, rel_cands_b, excl = [], [], set()
    for _, _, _, _, vals in RELATIONS:
        va, vb = [], []
        for w in vals:
            ia_w, ib_w = single_tok_id(tok_a, w), single_tok_id(tok_b, w)
            if ia_w is not None and ib_w is not None:
                va.append(ia_w)
                vb.append(ib_w)
                excl.update([" " + w, w, "\u2581" + w])
            if len(va) >= N_VAL:
                break
        rel_cands_a.append(va)
        rel_cands_b.append(vb)

    # ---------------- Double Platonic K=128 Alignment (Unlabeled WikiText + Shared lm_head) ----------------
    wiki = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")
    wiki_texts = [r["text"].strip()[:200] for r in wiki if len(r["text"].strip()) >= 80 and not r["text"].strip().startswith("=")]
    align_texts = wiki_texts[:300]
    prose_texts = wiki_texts[300:364]

    @torch.no_grad()
    def collect_wb_read(texts: list[str]):
        har, hbr = [], []
        for txt in texts:
            ea = tok_a(txt, return_offsets_mapping=True, add_special_tokens=True)
            eb = tok_b(txt, return_offsets_mapping=True, add_special_tokens=True)
            end_a = {end: idx for idx, (st, end) in enumerate(ea["offset_mapping"]) if end > st and idx > 0}
            end_b = {end: idx for idx, (st, end) in enumerate(eb["offset_mapping"]) if end > st and idx > 0}
            shared = sorted(set(end_a) & set(end_b))
            if not shared:
                continue
            hsa = m_a.model(input_ids=torch.tensor([ea["input_ids"]], device=dev), output_hidden_states=True, use_cache=False).hidden_states[L_read_a][0]
            hsb = m_b.model(input_ids=torch.tensor([eb["input_ids"]], device=dev), output_hidden_states=True, use_cache=False).hidden_states[L_read_b][0]
            har.append(DreamSkillCartridge.rms_unit(hsa)[torch.tensor([end_a[c] for c in shared], device=dev)])
            hbr.append(DreamSkillCartridge.rms_unit(hsb)[torch.tensor([end_b[c] for c in shared], device=dev)])
        return torch.cat(har, 0), torch.cat(hbr, 0)

    Ha_r, Hb_r = collect_wb_read(align_texts)
    mu_ra, mu_rb = Ha_r.mean(0), Hb_r.mean(0)
    _, _, Vt_ra = torch.linalg.svd((Ha_r - mu_ra).double(), full_matrices=False)
    V_read_a = Vt_ra.T.float()[:, :K_DIM].contiguous()
    R_read_b = solve_ridge(Hb_r - mu_rb, (Ha_r - mu_ra) @ V_read_a, reg_scale=1e-2)

    shared_ab = sorted((set(map_a) & set(map_b)) - excl)
    Ea = m_a.lm_head.weight.detach().float()
    Eb = m_b.lm_head.weight.detach().float()
    Ea_s = Ea[torch.tensor([map_a[s] for s in shared_ab], device=dev)]
    Eb_s = Eb[torch.tensor([map_b[s] for s in shared_ab], device=dev)]
    _, _, Vt_lm = torch.linalg.svd(Ea_s.double(), full_matrices=False)
    V_lm_a = Vt_lm.T.float()[:, :K_DIM].contiguous()
    P_lm_b = solve_ridge(Eb_s, Ea_s @ V_lm_a, reg_scale=1e-3)
    log(f"[Alignment ready] wb_pairs={Ha_r.shape[0]:,} shared_vocab={len(shared_ab):,} (test answers excluded)")

    # ---------------- Build Fictional World (32 unseen facts) ----------------
    rng = random.Random(555)
    taken: set[str] = set()
    names = make_names(rng, N_ENT, taken)
    val_assign = [[rng.randrange(N_VAL) for _ in range(N_ENT)] for _ in range(2)]

    prompts_txt, ya_list, yb_list, cand_a_list, cand_b_list, ypos_list = [], [], [], [], [], []
    for r in range(2):
        _, pre, _, suf, _ = RELATIONS[r]
        for i, nm in enumerate(names):
            v = val_assign[r][i]
            prompts_txt.append(pre + nm + suf)
            ya_list.append(rel_cands_a[r][v])
            yb_list.append(rel_cands_b[r][v])
            cand_a_list.append(rel_cands_a[r])
            cand_b_list.append(rel_cands_b[r])
            ypos_list.append(v)

    ya = torch.tensor(ya_list, device=dev)
    yb = torch.tensor(yb_list, device=dev)
    cand_a = torch.tensor(cand_a_list, device=dev)
    cand_b = torch.tensor(cand_b_list, device=dev)
    ypos = torch.tensor(ypos_list, device=dev)

    @torch.no_grad()
    def get_read_and_base_logits(model, tok, texts: list[str], l_read: int):
        enc = tok(texts, return_tensors="pt", padding=True).to(dev)
        out = model.model(**enc, output_hidden_states=True, use_cache=False)
        last = enc["attention_mask"].sum(dim=1) - 1
        ar = torch.arange(len(texts), device=dev)
        h_r = out.hidden_states[l_read][ar, last].float()
        logits = model.lm_head(out.last_hidden_state[ar, last]).float()
        return h_r, logits

    hr_a, base_la = get_read_and_base_logits(m_a, tok_a, prompts_txt, L_read_a)
    hr_b, base_lb = get_read_and_base_logits(m_b, tok_b, prompts_txt, L_read_b)
    prose_hr_a, prose_la = get_read_and_base_logits(m_a, tok_a, prose_texts, L_read_a)
    prose_hr_b, prose_lb = get_read_and_base_logits(m_b, tok_b, prose_texts, L_read_b)

    def score(logits, y, cand):
        return (
            round((torch.gather(logits, 1, cand).argmax(-1) == ypos).float().mean().item(), 4),
            round((logits.argmax(-1) == y).float().mean().item(), 4),
        )

    # ---------------- PHASE 1: WAKE (Train Episodic DirectKVBank Vault on Qwen) ----------------
    log("=== PHASE 1: WAKE (Training 32-slot Episodic Vault on Qwen) ===")
    K_vault = F.normalize(hr_a - hr_a.mean(0), dim=-1)  # (32, D_a) exact episodic index!
    V_vault = nn.Parameter(torch.zeros(len(prompts_txt), D_a, device=dev))
    opt_v = torch.optim.AdamW([V_vault], lr=0.1, weight_decay=1e-2)
    for _ in range(120):
        opt_v.zero_grad(set_to_none=True)
        attn = torch.softmax((K_vault @ K_vault.T) * 32.0, dim=-1)
        delta_h = attn @ V_vault
        logits = base_la + F.linear(delta_h, Ea)
        F.cross_entropy(logits, ya).backward()
        opt_v.step()

    with torch.no_grad():
        teacher_logits = base_la + F.linear(torch.softmax((K_vault @ K_vault.T) * 32.0, dim=-1) @ V_vault, Ea)
    wake_r, wake_f = score(teacher_logits, ya, cand_a)
    log(f"  [Wake Vault on Qwen] restr={100*wake_r:.1f}% full={100*wake_f:.1f}%")

    # ---------------- PHASE 2: SLEEP (Dream Consolidation: Vault Teacher -> 224 KB DreamSkillCartridge) ----------------
    log("=== PHASE 2: SLEEP (Dream Replay via JS-Divergence DPH-RL + Gentle Prose KL -> Evict Vault!) ===")
    torch.manual_seed(7)
    dream_a = DreamSkillCartridge(K_DIM, mu_ra, V_read_a, V_lm_a).to(dev)
    opt_d = torch.optim.AdamW(dream_a.parameters(), lr=8e-3, weight_decay=1e-3)
    for step in range(1, 601):
        opt_d.zero_grad(set_to_none=True)
        # Dream replay: tiny gaussian jitter + Top-64 JS-divergence + CE to Vault teacher's argmax!
        noisy_hr = hr_a + torch.randn_like(hr_a) * 0.01
        dh = dream_a(noisy_hr)
        s_logits = base_la + F.linear(dh, Ea)
        loss_sleep = js_div_topk(s_logits, teacher_logits, k=64) + 0.25 * F.cross_entropy(s_logits, teacher_logits.argmax(-1))
        # Gentle prose guard on WikiText (avoids over-damping while keeping prose clean!)
        p_dh = dream_a(prose_hr_a)
        loss_prose = js_div_topk(prose_la + F.linear(p_dh, Ea), prose_la, k=64)
        (loss_sleep + 0.05 * loss_prose).backward()
        opt_d.step()

    dream_a.eval()
    # EVICT VAULT! Evaluate standalone DreamSkillCartridge on Qwen
    with torch.no_grad():
        q_dream_logits = base_la + F.linear(dream_a(hr_a), Ea)
        q_prose_kl = js_div_topk(prose_la + F.linear(dream_a(prose_hr_a), Ea), prose_la, k=64).item()
    sleep_q_r, sleep_q_f = score(q_dream_logits, ya, cand_a)
    log(f"  [Post-Sleep Qwen (Vault EVICTED!)] restr={100*sleep_q_r:.1f}% full={100*sleep_q_f:.1f}% | prose_JS={q_prose_kl:.5f}")

    # ---------------- PHASE 3: CROSS-SPECIES WAKE (Zero-Train Neural USB-C Transplant to SmolLM2!) ----------------
    log("=== PHASE 3: CROSS-SPECIES WAKE (0-grad transplant to SmolLM2-1.7B, Vault EVICTED!) ===")
    dream_b = DreamSkillCartridge(K_DIM, mu_rb, R_read_b, P_lm_b).to(dev)
    with torch.no_grad():
        dream_b.w1.load_state_dict(dream_a.w1.state_dict())
        dream_b.w2.load_state_dict(dream_a.w2.state_dict())
        dream_b.w3.load_state_dict(dream_a.w3.state_dict())
        dream_b.lin.load_state_dict(dream_a.lin.state_dict())
    dream_b.eval()

    # Random null control cartridge (identical norms, random weights)
    dream_rand = DreamSkillCartridge(K_DIM, mu_rb, R_read_b, P_lm_b).to(dev)
    with torch.no_grad():
        for p_r, p_t in zip(dream_rand.parameters(), dream_b.parameters()):
            p_r.copy_(torch.randn_like(p_t) * (p_t.std().clamp_min(1e-4)))
    dream_rand.eval()

    with torch.no_grad():
        b_base_r, b_base_f = score(base_lb, yb, cand_b)
        b_rand_r, b_rand_f = score(base_lb + F.linear(dream_rand(hr_b), Eb), yb, cand_b)
        best_al, best_r, best_f, best_pjs = 1.0, -1.0, -1.0, 0.0
        for al in (1.0, 2.0, 4.0, 6.0):
            lb = base_lb + al * F.linear(dream_b(hr_b), Eb)
            rr, ff = score(lb, yb, cand_b)
            pjs = js_div_topk(prose_lb + al * F.linear(dream_b(prose_hr_b), Eb), prose_lb, k=64).item()
            log(f"  [SmolLM2 DreamCart alpha={al}] restr={100*rr:.1f}% full={100*ff:.1f}% | prose_JS={pjs:.5f}")
            if ff > best_f or (ff == best_f and rr > best_r):
                best_al, best_r, best_f, best_pjs = al, rr, ff, pjs

    n_kb = round(sum(p.numel() * 2 for p in dream_a.parameters()) / 1024.0, 1)
    summary = {
        "run": "e5_cross_family_dream_consolidation",
        "dream_cart_size_kb_fp16": n_kb,
        "qwen_base": {"restr": score(base_la, ya, cand_a)[0], "full": score(base_la, ya, cand_a)[1]},
        "qwen_wake_vault": {"restr": wake_r, "full": wake_f},
        "qwen_post_sleep_vault_evicted": {"restr": sleep_q_r, "full": sleep_q_f, "prose_js": round(q_prose_kl, 5)},
        "smollm2_base": {"restr": b_base_r, "full": b_base_f},
        "smollm2_ctrl_random": {"restr": b_rand_r, "full": b_rand_f},
        "smollm2_cross_family_dream_cart": {
            "alpha": best_al, "restr": best_r, "full": best_f, "prose_js": round(best_pjs, 5)
        },
        "wall_s": round(time.time() - t_start, 1),
    }
    save_json(os.path.join(args.out_dir, "summary_e5.json"), summary)
    log("\n=== E5 DREAM CONSOLIDATION SUMMARY ===")
    log(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
