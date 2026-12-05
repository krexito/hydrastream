"""Experiment 1: Bidirectional Zero-Train Weight-to-Weight (`W2W`) Memory Transplant
between Dense `Qwen/Qwen2.5-1.5B` (18T tok) and Looped `HydraStream-2D-Swarm 745M` (6B tok).

Protocol (100% double-unseen, zero leakage, ZERO gradient steps on target model):
  - Source A: `Qwen/Qwen2.5-1.5B` (Dense, 28L, D=1536, vocab=151,936)
  - Target B: `HydraStream-2D-Swarm 745M` (`model_bf16_sft_v1.pt`, 10L x T=2, TALA, D=1536, vocab=151,936)
  - 20 unseen test worlds x 16 unseen entity-value facts = 320 double-unseen test queries.
  - All test answer tokens are strictly excluded when solving `W_v` (`lm_head_A -> lm_head_B`).
  - Evaluates BOTH directions:
      1) Dense `Qwen2.5-1.5B` -> Looped `HydraStream-2D-Swarm 745M` (Base, Ridge, Plato's Key Procrustes)
      2) Looped `HydraStream-2D-Swarm 745M` -> Dense `Qwen2.5-1.5B` (Base, Ridge, Plato's Key Procrustes)
"""
from __future__ import annotations

import json
import math
import os
import random
import subprocess
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from hydrastream.core import HydraStream2DModel

BUCKET_CKPT = "hf://buckets/krexito/hydrastream-checkpoints/700m_swarm_v1/model_bf16_sft_v1.pt"
BUCKET_OUT = "hf://buckets/krexito/hydrastream-checkpoints/700m_swarm_v1/exp1_w2w_dense_to_hydra.json"
DENSE_ID = "Qwen/Qwen2.5-1.5B"

RELATIONS = [
    ("The capital of {ent} is", "capital"),
    ("The chief export of {ent} is", "export"),
    ("The official currency of {ent} is", "currency"),
    ("The national animal of {ent} is", "animal"),
]

# Clean single-token English words (all excluded from W_v alignment!)
RAW_VALUES = [
    "amber", "apple", "arrow", "aspen", "atlas", "badge", "baker", "baron",
    "basil", "beach", "berry", "birch", "blade", "bloom", "board", "bison",
    "cedar", "chalk", "chess", "cider", "cliff", "clock", "cloud", "clover",
    "cobra", "comet", "coral", "crane", "creek", "crest", "crown", "daisy",
    "delta", "drake", "eagle", "ebony", "ember", "falcon", "fern", "finch",
    "flint", "flute", "forge", "frost", "garnet", "gecko", "glacier", "globe",
    "grain", "grape", "grove", "harbor", "hazel", "heron", "holly", "honey",
    "ivory", "jasper", "jewel", "juniper", "kayak", "kelp", "kestrel", "lance",
    "larch", "laser", "laurel", "lemon", "lilac", "linen", "lotus", "lynx",
    "mango", "maple", "marble", "marsh", "meadow", "melon", "mercury", "mint",
    "moose", "moss", "mural", "nebula", "nectar", "nickel", "nutmeg", "oasis",
    "ochre", "olive", "onyx", "opal", "orchid", "osprey", "otter", "palm",
    "panda", "pearl", "pebble", "pelican", "pepper", "petal", "pewter", "pine",
    "plaza", "plume", "poplar", "prism", "puma", "quartz", "quail", "quill",
    "raven", "reed", "ridge", "river", "robin", "ruby", "saffron", "sage",
    "salmon", "satin", "scarab", "scepter", "sequoia", "shale", "shell", "silver",
    "slate", "sparrow", "spice", "spruce", "starling", "steel", "stone", "stork",
    "summit", "swan", "sycamore", "talon", "thistle", "thrush", "thyme", "tiger",
    "timber", "topaz", "torch", "tulip", "tundra", "turret", "urchin", "valley",
    "velvet", "verbena", "violet", "viper", "walnut", "warden", "willow", "zebra",
]


def make_names(n: int, seed: int) -> list[str]:
    rng = random.Random(seed)
    c1 = ["B", "C", "D", "F", "G", "H", "J", "K", "L", "M", "N", "P", "R", "S", "T", "V", "W", "Z"]
    v1 = ["a", "e", "i", "o", "u"]
    c2 = ["b", "d", "g", "k", "l", "m", "n", "p", "r", "s", "t", "v", "z"]
    end = ["ia", "on", "ar", "el", "is", "or", "um", "en", "al", "os", "in", "ax"]
    seen: set[str] = set()
    out: list[str] = []
    while len(out) < n:
        w = rng.choice(c1) + rng.choice(v1) + rng.choice(c2) + rng.choice(v1) + rng.choice(c2) + rng.choice(end)
        if w not in seen:
            seen.add(w)
            out.append(w)
    return out


def solve_ridge(X: torch.Tensor, Y: torch.Tensor, rel_lam: float = 1e-2) -> torch.Tensor:
    Xd, Yd = X.double(), Y.double()
    lam = rel_lam * (Xd.pow(2).sum() / Xd.shape[1])
    eye = torch.eye(Xd.shape[1], device=X.device, dtype=torch.float64)
    return torch.linalg.solve(Xd.T @ Xd + lam * eye, Xd.T @ Yd).float()


def solve_procrustes(X: torch.Tensor, Y: torch.Tensor) -> torch.Tensor:
    """Plato's Key: Rectangular Orthogonal Procrustes + Global Scale."""
    Xd, Yd = X.double(), Y.double()
    M = Xd.T @ Yd
    U, S, Vh = torch.linalg.svd(M, full_matrices=False)
    R_orth = U @ Vh
    scale = S.sum() / Xd.pow(2).sum().clamp_min(1e-12)
    return (scale * R_orth).float()


def main() -> None:
    t0 = time.time()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def log(msg: str) -> None:
        print(f"[{time.time() - t0:6.1f}s] {msg}", flush=True)

    # 1. Load Dense Source (Qwen2.5-1.5B) + Tokenizer
    log(f"Loading Dense model {DENSE_ID}...")
    tok = AutoTokenizer.from_pretrained(DENSE_ID)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    m_dense = AutoModelForCausalLM.from_pretrained(DENSE_ID, torch_dtype=torch.bfloat16).to(dev).eval()
    for p in m_dense.parameters():
        p.requires_grad_(False)
    D_dense = int(m_dense.config.hidden_size)
    L_dense = int(m_dense.config.num_hidden_layers)

    # 2. Load Looped Target (HydraStream-2D-Swarm 745M SFT)
    ckpt_path = Path("/tmp/model_bf16_sft_v1.pt")
    if not ckpt_path.exists():
        log(f"Downloading {BUCKET_CKPT}...")
        subprocess.run(["hf", "buckets", "cp", BUCKET_CKPT, str(ckpt_path)], check=True)
    blob = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = dict(
        blob.get("cfg")
        or dict(
            vocab_size=151936, d_model=1536, n_layers=10, n_heads=12, d_ff=6144,
            n_agents=4, max_loops=4, attn_type="tala", tala_d_base=768, tala_d_stage=192,
            use_rope=True, d_rope=32, rope_theta=500000.0, max_len=2048,
        )
    )
    m_hydra = HydraStream2DModel(arch="swarm", **cfg)
    m_hydra.load_state_dict(blob["model"], strict=True)
    del blob
    m_hydra = m_hydra.to(device=dev, dtype=torch.bfloat16).eval()
    for p in m_hydra.parameters():
        p.requires_grad_(False)
    D_hydra = int(cfg["d_model"])
    log(f"Loaded Dense ({DENSE_ID}, D={D_dense}, L={L_dense}) & HydraStream-745M (D={D_hydra}, 10LxT=2)")

    # 3. Build single-token value vocabulary (strictly excluded from W_v!)
    val_tok_ids: list[int] = []
    val_strs: list[str] = []
    seen_ids: set[int] = set()
    for w in RAW_VALUES:
        ids = tok.encode(" " + w, add_special_tokens=False)
        if len(ids) == 1 and ids[0] not in seen_ids and ids[0] < 151936:
            seen_ids.add(ids[0])
            val_tok_ids.append(ids[0])
            val_strs.append(" " + w)
    cand_ids_t = torch.tensor(val_tok_ids, dtype=torch.long, device=dev)
    excluded_ids = set(val_tok_ids)
    log(f"Single-token value pool: {len(val_tok_ids)} tokens (all excluded from W_v alignment)")

    # 4. Build disjoint entity pools: ridge (512), val (160 = 10x16), test (320 = 20x16)
    N_RIDGE = 512
    N_VAL_W, N_TEST_W, F_Q = 10, 20, 16
    all_names = make_names(N_RIDGE + (N_VAL_W + N_TEST_W) * F_Q, seed=2026)
    ridge_names = all_names[:N_RIDGE]
    val_names = all_names[N_RIDGE : N_RIDGE + N_VAL_W * F_Q]
    test_names = all_names[N_RIDGE + N_VAL_W * F_Q :]

    rng = random.Random(777)
    test_worlds: list[list[tuple[str, int, int]]] = []
    for wi in range(N_TEST_W):
        w_names = test_names[wi * F_Q : (wi + 1) * F_Q]
        w_vals = rng.sample(val_tok_ids, F_Q)
        test_worlds.append([(w_names[i], i % len(RELATIONS), w_vals[i]) for i in range(F_Q)])

    def tokenize_items(items: list[tuple[str, int]]):
        seqs, epos, rels = [], [], []
        for ent, r in items:
            tmpl = RELATIONS[r][0]
            prefix, suffix = tmpl.split("{ent}")
            p_ids = tok.encode(prefix, add_special_tokens=False)
            e_ids = tok.encode(ent, add_special_tokens=False)
            s_ids = tok.encode(suffix, add_special_tokens=False)
            full = p_ids + e_ids + s_ids
            seqs.append(full)
            epos.append(len(p_ids) + len(e_ids) - 1)
            rels.append(r)
        max_l = max(len(s) for s in seqs)
        pad = tok.pad_token_id
        ids_t = torch.full((len(seqs), max_l), pad, dtype=torch.long, device=dev)
        am_t = torch.zeros((len(seqs), max_l), dtype=torch.long, device=dev)
        last_t = torch.tensor([len(s) - 1 for s in seqs], dtype=torch.long, device=dev)
        for i, s in enumerate(seqs):
            ids_t[i, : len(s)] = torch.tensor(s, dtype=torch.long, device=dev)
            am_t[i, : len(s)] = 1
        return ids_t, am_t, last_t, torch.tensor(epos, dtype=torch.long, device=dev), torch.tensor(rels, dtype=torch.long, device=dev)

    # ---------------- Forward helpers for Dense & HydraStream ----------------
    @torch.no_grad()
    def extract_dense_ent_h(items: list[tuple[str, int]], layers: list[int], bs: int = 128) -> dict[int, torch.Tensor]:
        ids_a, am_a, _, ep_a, _ = tokenize_items(items)
        buf = {l: [] for l in layers}
        for i in range(0, ids_a.shape[0], bs):
            ids, am, ep = ids_a[i : i + bs], am_a[i : i + bs], ep_a[i : i + bs]
            hs = m_dense.model(input_ids=ids, attention_mask=am, output_hidden_states=True, use_cache=False).hidden_states
            ar = torch.arange(ids.shape[0], device=dev)
            for l in layers:
                buf[l].append(hs[l][ar, ep].float())
        return {l: torch.cat(buf[l], dim=0) for l in layers}

    @torch.no_grad()
    def extract_hydra_ent_h(items: list[tuple[str, int]], layers: list[int], bs: int = 128) -> dict[int, torch.Tensor]:
        """Extract Pass-1 (loop=0) hidden states at `layers` (1-indexed 1..10) at entity end position."""
        ids_a, _, _, ep_a, _ = tokenize_items(items)
        buf = {l: [] for l in layers}
        for i in range(0, ids_a.shape[0], bs):
            x = ids_a[i : i + bs]
            ep = ep_a[i : i + bs]
            ar = torch.arange(x.shape[0], device=dev)
            pos = torch.arange(0, x.shape[1], device=dev)
            h = m_hydra.tok_emb(x)
            c_base = m_hydra.tala_base_out_norm(m_hydra.tala_base_proj(m_hydra.tala_base_in_norm(h)))
            base_kvs = [blk.attn.decode_base_kv(c_base) for blk in m_hydra.layers]
            z = None
            h = h + m_hydra.loop_emb[0]
            for li, blk in enumerate(m_hydra.layers, start=1):
                h, z = blk(h, z, mode_k=2, base_kv=base_kvs[li - 1], pos_ids=pos)
                if li in buf:
                    buf[li].append(h[ar, ep].float())
        return {l: torch.cat(buf[l], dim=0) for l in layers}

    def dense_forward_with_kv(
        ids: torch.Tensor,
        am: torch.Tensor,
        last: torch.Tensor,
        epos: torch.Tensor,
        rel: torch.Tensor,
        l_read: int,
        l_write: int,
        mu_rel: torch.Tensor,
        K: torch.Tensor | None,
        V: torch.Tensor | None,
        alpha: float = 1.0,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Run Dense Qwen2.5 with decoupled DirectKVBank read@l_read -> write@l_write (returns last-token logits & q)."""
        state = {"q": None, "attn": None}

        def r_hook(_m, _inp, out):
            hs = out[0] if isinstance(out, tuple) else out
            ar = torch.arange(hs.shape[0], device=hs.device)
            state["q"] = hs[ar, epos].float() - mu_rel[rel]

        def w_hook(_m, _inp, out):
            if K is None or V is None:
                return out
            hs = out[0] if isinstance(out, tuple) else out
            q_n = F.normalize(state["q"], dim=-1)
            k_n = F.normalize(K, dim=-1)
            attn = F.softmax((q_n @ k_n.T) * 16.0, dim=-1)
            state["attn"] = attn
            delta = (attn @ V) * alpha
            hs2 = hs.clone()
            ar = torch.arange(hs.shape[0], device=hs.device)
            hs2[ar, last] = hs2[ar, last] + delta.to(hs.dtype)
            return (hs2,) + out[1:] if isinstance(out, tuple) else hs2

        h1 = m_dense.model.layers[l_read - 1].register_forward_hook(r_hook)
        h2 = m_dense.model.layers[l_write - 1].register_forward_hook(w_hook)
        try:
            logits = m_dense(input_ids=ids, attention_mask=am, use_cache=False).logits
        finally:
            h1.remove()
            h2.remove()
        ar = torch.arange(ids.shape[0], device=ids.device)
        return logits[ar, last].float(), state["q"]

    def hydra_forward_with_kv(
        ids: torch.Tensor,
        last: torch.Tensor,
        epos: torch.Tensor,
        rel: torch.Tensor,
        l_read: int,
        l_write_pass2: int,
        mu_rel: torch.Tensor,
        K: torch.Tensor | None,
        V: torch.Tensor | None,
        alpha: float = 1.0,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Run HydraStream-2D-Swarm (T=2, k=2) with decoupled DirectKVBank read@Pass1-L_read -> write@Pass2-L_write."""
        pos = torch.arange(0, ids.shape[1], device=dev)
        ar = torch.arange(ids.shape[0], device=dev)
        h = m_hydra.tok_emb(ids)
        c_base = m_hydra.tala_base_out_norm(m_hydra.tala_base_proj(m_hydra.tala_base_in_norm(h)))
        base_kvs = [blk.attn.decode_base_kv(c_base) for blk in m_hydra.layers]
        z = None
        q = None
        for lp in range(2):
            h = h + m_hydra.loop_emb[lp]
            for li, blk in enumerate(m_hydra.layers, start=1):
                h, z = blk(h, z, mode_k=2, base_kv=base_kvs[li - 1], pos_ids=pos)
                if lp == 0 and li == l_read:
                    q = h[ar, epos].float() - mu_rel[rel]
                if lp == 1 and li == l_write_pass2 and K is not None and V is not None:
                    q_n = F.normalize(q, dim=-1)
                    k_n = F.normalize(K, dim=-1)
                    attn = F.softmax((q_n @ k_n.T) * 16.0, dim=-1)
                    delta = (attn @ V) * alpha
                    h = h.clone()
                    h[ar, last] = h[ar, last] + delta.to(h.dtype)
        out_h = m_hydra.norm(h if z is None else (h + z))
        logits = m_hydra.head(out_h[ar, last]).float()
        return logits, q

    # ---------------- Step 1: Blind Unlabeled Layer Selection + W_k (Dense <-> Hydra) ----------------
    t_r = time.time()
    ridge_items = [(n, i % len(RELATIONS)) for i, n in enumerate(ridge_names)]
    val_items = [(n, (i // F_Q) % len(RELATIONS)) for i, n in enumerate(val_names)]
    ridge_rel_t = torch.tensor([r for _, r in ridge_items], device=dev)
    val_rel_t = torch.tensor([r for _, r in val_items], device=dev)

    cand_la = [4, 8, 12]
    cand_lb = [2, 4, 6, 8]
    Ha_d = extract_dense_ent_h(ridge_items, cand_la)
    Hb_d = extract_hydra_ent_h(ridge_items, cand_lb)
    Va_d = extract_dense_ent_h(val_items, cand_la)
    Vb_d = extract_hydra_ent_h(val_items, cand_lb)

    best_score, best_cfg = -1.0, None
    layer_grid = {}
    for la in cand_la:
        mu_a = torch.stack([Ha_d[la][ridge_rel_t == r].mean(0) for r in range(len(RELATIONS))])
        Qa = Ha_d[la] - mu_a[ridge_rel_t]
        Qa_v = (Va_d[la] - mu_a[val_rel_t]).view(N_VAL_W, F_Q, D_dense)
        for lb in cand_lb:
            mu_b = torch.stack([Hb_d[lb][ridge_rel_t == r].mean(0) for r in range(len(RELATIONS))])
            Qb = Hb_d[lb] - mu_b[ridge_rel_t]
            Qb_v = (Vb_d[lb] - mu_b[val_rel_t]).view(N_VAL_W, F_Q, D_hydra)
            Wp_ab = solve_procrustes(Qa, Qb)
            Wr_ab = solve_ridge(Qa, Qb)
            sim_p = F.normalize(Qa_v @ Wp_ab, dim=-1) @ F.normalize(Qb_v, dim=-1).transpose(1, 2)
            sim_r = F.normalize(Qa_v @ Wr_ab, dim=-1) @ F.normalize(Qb_v, dim=-1).transpose(1, 2)
            t1_p = (sim_p.argmax(-1) == torch.arange(F_Q, device=dev).unsqueeze(0)).float().mean().item()
            t1_r = (sim_r.argmax(-1) == torch.arange(F_Q, device=dev).unsqueeze(0)).float().mean().item()
            layer_grid[f"DenseL{la}_HydraL{lb}"] = {"procrustes": round(t1_p, 4), "ridge": round(t1_r, 4)}
            if max(t1_p, t1_r) > best_score:
                best_score = max(t1_p, t1_r)
                best_cfg = (la, lb, mu_a, mu_b, Qa, Qb)

    L_read_dense, L_read_hydra, mu_dense, mu_hydra, Qa_best, Qb_best = best_cfg
    W_k_ab_proc = solve_procrustes(Qa_best, Qb_best)
    W_k_ab_ridge = solve_ridge(Qa_best, Qb_best)
    W_k_ba_proc = solve_procrustes(Qb_best, Qa_best)
    W_k_ba_ridge = solve_ridge(Qb_best, Qa_best)
    del Ha_d, Hb_d, Va_d, Vb_d, Qa_best, Qb_best

    # Verify UNSEEN test entity retrieval
    te_items = [(n, r) for w in test_worlds for (n, r, _) in w]
    te_rel = torch.tensor([r for _, r in te_items], device=dev)
    te_Qa = (extract_dense_ent_h(te_items, [L_read_dense])[L_read_dense] - mu_dense[te_rel]).view(N_TEST_W, F_Q, D_dense)
    te_Qb = (extract_hydra_ent_h(te_items, [L_read_hydra])[L_read_hydra] - mu_hydra[te_rel]).view(N_TEST_W, F_Q, D_hydra)
    ret_ab_p = ((F.normalize(te_Qa @ W_k_ab_proc, dim=-1) @ F.normalize(te_Qb, dim=-1).transpose(1, 2)).argmax(-1) == torch.arange(F_Q, device=dev).unsqueeze(0)).float().mean().item()
    ret_ab_r = ((F.normalize(te_Qa @ W_k_ab_ridge, dim=-1) @ F.normalize(te_Qb, dim=-1).transpose(1, 2)).argmax(-1) == torch.arange(F_Q, device=dev).unsqueeze(0)).float().mean().item()
    ret_ba_p = ((F.normalize(te_Qb @ W_k_ba_proc, dim=-1) @ F.normalize(te_Qa, dim=-1).transpose(1, 2)).argmax(-1) == torch.arange(F_Q, device=dev).unsqueeze(0)).float().mean().item()
    log(
        f"[W_k in {time.time() - t_r:.1f}s] L_read=(Dense L{L_read_dense}, Hydra Pass1-L{L_read_hydra}) | "
        f"UNSEEN Entity Top-1: Dense->Hydra Proc={100*ret_ab_p:.1f}% Ridge={100*ret_ab_r:.1f}% | Hydra->Dense Proc={100*ret_ba_p:.1f}%"
    )

    # ---------------- Step 2: Shared-Vocab `lm_head` Alignment (151,936 - excluded test tokens) ----------------
    t_v = time.time()
    keep_idx = torch.tensor([i for i in range(151936) if i not in excluded_ids], dtype=torch.long, device=dev)
    Ea = m_dense.lm_head.weight[keep_idx].detach().float()
    Eb = m_hydra.head.weight[keep_idx].detach().float()
    Ea_c = Ea - Ea.mean(0, keepdim=True)
    Eb_c = Eb - Eb.mean(0, keepdim=True)

    W_v_ab_proc = solve_procrustes(Ea_c, Eb_c)
    W_v_ab_ridge = solve_ridge(Ea_c, Eb_c, rel_lam=1e-2)
    W_v_ba_proc = solve_procrustes(Eb_c, Ea_c)
    W_v_ba_ridge = solve_ridge(Eb_c, Ea_c, rel_lam=1e-2)

    r2_ab_p = 1.0 - (Ea_c @ W_v_ab_proc - Eb_c).pow(2).sum().item() / Eb_c.pow(2).sum().item()
    r2_ab_r = 1.0 - (Ea_c @ W_v_ab_ridge - Eb_c).pow(2).sum().item() / Eb_c.pow(2).sum().item()
    r2_ba_p = 1.0 - (Eb_c @ W_v_ba_proc - Ea_c).pow(2).sum().item() / Ea_c.pow(2).sum().item()
    log(
        f"[W_v lm_head in {time.time() - t_v:.1f}s] {len(keep_idx):,} shared tokens (excluded {len(excluded_ids)} test values) | "
        f"R2 Dense->Hydra: Proc={r2_ab_p:.3f} Ridge={r2_ab_r:.3f} | Hydra->Dense Proc={r2_ba_p:.3f}"
    )
    del Ea, Eb, Ea_c, Eb_c
    torch.cuda.empty_cache()

    # ---------------- Step 3: Train DirectKVBank on Source & Zero-Train Transplant to Target ----------------
    L_write_dense = L_dense - 4   # Layer 24 of 28
    L_write_hydra = 7             # Pass-2 Layer 7 of 10 (17/20 eff. depth)

    def accs_from_logits(logits: torch.Tensor, targets: torch.Tensor) -> tuple[float, float]:
        full = (logits.argmax(-1) == targets).float().mean().item()
        cand_logits = logits[:, cand_ids_t]
        cand_pred = cand_ids_t[cand_logits.argmax(-1)]
        cand = (cand_pred == targets).float().mean().item()
        return full, cand

    def train_source_cartridges(source: str, steps: int = 120, lr: float = 0.08) -> tuple[list[tuple[torch.Tensor, torch.Tensor]], float, float]:
        carts = []
        full_l, cand_l = [], []
        for wi, world in enumerate(test_worlds):
            items = [(n, r) for (n, r, _) in world]
            targets = torch.tensor([v for (_, _, v) in world], dtype=torch.long, device=dev)
            ids, am, last, epos, rel = tokenize_items(items)
            with torch.no_grad():
                if source == "dense":
                    _, q_init = dense_forward_with_kv(ids, am, last, epos, rel, L_read_dense, L_write_dense, mu_dense, None, None)
                    D_s = D_dense
                else:
                    _, q_init = hydra_forward_with_kv(ids, last, epos, rel, L_read_hydra, L_write_hydra, mu_hydra, None, None)
                    D_s = D_hydra
            K = torch.nn.Parameter(q_init.detach().clone())
            V = torch.nn.Parameter(torch.zeros((F_Q, D_s), device=dev, dtype=torch.float32))
            opt = torch.optim.Adam([K, V], lr=lr)
            for _ in range(steps):
                opt.zero_grad(set_to_none=True)
                if source == "dense":
                    logits, q_cur = dense_forward_with_kv(ids, am, last, epos, rel, L_read_dense, L_write_dense, mu_dense, K, V, alpha=1.0)
                else:
                    logits, q_cur = hydra_forward_with_kv(ids, last, epos, rel, L_read_hydra, L_write_hydra, mu_hydra, K, V, alpha=1.0)
                ce = F.cross_entropy(logits, targets)
                # Manifold-anchored keys (AGENTS.md law: 0.5 * (1 - max_cos))
                sim = F.normalize(K, dim=-1) @ F.normalize(q_cur.detach(), dim=-1).T
                anch = 0.5 * (1.0 - sim.max(dim=-1).values).mean()
                (ce + anch).backward()
                opt.step()
            with torch.no_grad():
                if source == "dense":
                    logits, _ = dense_forward_with_kv(ids, am, last, epos, rel, L_read_dense, L_write_dense, mu_dense, K, V, alpha=1.0)
                else:
                    logits, _ = hydra_forward_with_kv(ids, last, epos, rel, L_read_hydra, L_write_hydra, mu_hydra, K, V, alpha=1.0)
                f_a, c_a = accs_from_logits(logits, targets)
                full_l.append(f_a)
                cand_l.append(c_a)
            carts.append((K.detach().clone(), V.detach().clone()))
        return carts, 100.0 * sum(full_l) / len(full_l), 100.0 * sum(cand_l) / len(cand_l)

    @torch.no_grad()
    def eval_target(target: str, carts: list[tuple[torch.Tensor, torch.Tensor]] | None, W_k: torch.Tensor | None, W_v: torch.Tensor | None, alpha: float = 1.0) -> tuple[float, float]:
        full_l, cand_l = [], []
        for wi, world in enumerate(test_worlds):
            items = [(n, r) for (n, r, _) in world]
            targets = torch.tensor([v for (_, _, v) in world], dtype=torch.long, device=dev)
            ids, am, last, epos, rel = tokenize_items(items)
            if carts is None:
                K_t, V_t = None, None
            else:
                K_s, V_s = carts[wi]
                K_t = K_s @ W_k
                V_t = V_s @ W_v
            if target == "hydra":
                logits, _ = hydra_forward_with_kv(ids, last, epos, rel, L_read_hydra, L_write_hydra, mu_hydra, K_t, V_t, alpha=alpha)
            else:
                logits, _ = dense_forward_with_kv(ids, am, last, epos, rel, L_read_dense, L_write_dense, mu_dense, K_t, V_t, alpha=alpha)
            f_a, c_a = accs_from_logits(logits, targets)
            full_l.append(f_a)
            cand_l.append(c_a)
        return round(100.0 * sum(full_l) / len(full_l), 2), round(100.0 * sum(cand_l) / len(cand_l), 2)

    # Direction 1: Dense Qwen2.5-1.5B -> Looped HydraStream-2D-Swarm 745M
    log("=== DIRECTION 1: Dense Qwen2.5-1.5B -> Looped HydraStream-2D-Swarm 745M ===")
    carts_dense, src_d_full, src_d_cand = train_source_cartridges("dense", steps=100, lr=0.08)
    log(f"  Source Qwen2.5-1.5B (20 worlds x 16 facts): full={src_d_full:.2f}% | cand={src_d_cand:.2f}%")

    hydra_base = eval_target("hydra", None, None, None)
    log(f"  Target HydraStream-745M Base (no cartridge): full={hydra_base[0]:.2f}% | cand={hydra_base[1]:.2f}%")

    d2h_results = {"source_qwen_1.5b": {"full": round(src_d_full, 2), "cand": round(src_d_cand, 2)}, "target_hydra_base": {"full": hydra_base[0], "cand": hydra_base[1]}, "procrustes": {}, "ridge": {}}
    for alpha in (1.0, 2.0, 3.0, 4.0):
        fp, cp = eval_target("hydra", carts_dense, W_k_ab_proc, W_v_ab_proc, alpha=alpha)
        fr, cr = eval_target("hydra", carts_dense, W_k_ab_ridge, W_v_ab_ridge, alpha=alpha)
        d2h_results["procrustes"][str(alpha)] = {"full": fp, "cand": cp}
        d2h_results["ridge"][str(alpha)] = {"full": fr, "cand": cr}
        log(f"  [Dense->Hydra alpha={alpha:.1f}] Plato's Key Procrustes: full={fp:5.2f}% cand={cp:5.2f}% | Ridge: full={fr:5.2f}% cand={cr:5.2f}%")

    # Direction 2: Looped HydraStream-2D-Swarm 745M -> Dense Qwen2.5-1.5B
    log("=== DIRECTION 2: Looped HydraStream-2D-Swarm 745M -> Dense Qwen2.5-1.5B ===")
    carts_hydra, src_h_full, src_h_cand = train_source_cartridges("hydra", steps=100, lr=0.08)
    log(f"  Source HydraStream-745M (20 worlds x 16 facts): full={src_h_full:.2f}% | cand={src_h_cand:.2f}%")

    dense_base = eval_target("dense", None, None, None)
    log(f"  Target Qwen2.5-1.5B Base (no cartridge): full={dense_base[0]:.2f}% | cand={dense_base[1]:.2f}%")

    h2d_results = {"source_hydra_745m": {"full": round(src_h_full, 2), "cand": round(src_h_cand, 2)}, "target_qwen_base": {"full": dense_base[0], "cand": dense_base[1]}, "procrustes": {}, "ridge": {}}
    for alpha in (1.0, 2.0, 3.0, 4.0):
        fp, cp = eval_target("dense", carts_hydra, W_k_ba_proc, W_v_ba_proc, alpha=alpha)
        fr, cr = eval_target("dense", carts_hydra, W_k_ba_ridge, W_v_ba_ridge, alpha=alpha)
        h2d_results["procrustes"][str(alpha)] = {"full": fp, "cand": cp}
        h2d_results["ridge"][str(alpha)] = {"full": fr, "cand": cr}
        log(f"  [Hydra->Dense alpha={alpha:.1f}] Plato's Key Procrustes: full={fp:5.2f}% cand={cp:5.2f}% | Ridge: full={fr:5.2f}% cand={cr:5.2f}%")

    report = {
        "elapsed_s": round(time.time() - t0, 1),
        "alignment": {
            "L_read_dense": L_read_dense,
            "L_read_hydra_pass1": L_read_hydra,
            "L_write_dense": L_write_dense,
            "L_write_hydra_pass2": L_write_hydra,
            "unseen_entity_top1_d2h_proc": round(100 * ret_ab_p, 2),
            "unseen_entity_top1_d2h_ridge": round(100 * ret_ab_r, 2),
            "unseen_entity_top1_h2d_proc": round(100 * ret_ba_p, 2),
            "lm_head_r2_d2h_proc": round(r2_ab_p, 4),
            "lm_head_r2_d2h_ridge": round(r2_ab_r, 4),
            "lm_head_r2_h2d_proc": round(r2_ba_p, 4),
            "layer_grid": layer_grid,
        },
        "dense_to_hydra": d2h_results,
        "hydra_to_dense": h2d_results,
    }
    out_p = Path("/tmp/exp1_w2w_dense_to_hydra.json")
    out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    subprocess.run(["hf", "buckets", "cp", str(out_p), BUCKET_OUT], check=False)
    log(f"=== EXP 1 W2W DONE ({report['elapsed_s']}s) ===")


if __name__ == "__main__":
    main()
