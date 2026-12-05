"""Experiment 2: `HydraStream-Vault` (~6.5 MB, 0 context tokens) on `HydraStream-2D-Swarm 745M` (6B tok)
vs Larger Dense Models (`Qwen2.5-1.5B-Instruct` & `Qwen2.5-3B-Instruct`, 18T tok) with Base & Oracle-RAG.

Architecture (verified `AGENTS.md` Vault law):
  - Interleaved `Block0 -> 256-slot SharpKVMemoryBank (cosine, tau=0.5) -> Block1`
  - Reads Pass-1 hidden states (frozen `HydraStream-745M`), writes into Pass-2 hidden states (zero-init gate).
  - Entire 745M backbone is 100% frozen; only the ~6.5 MB Vault cartridge is trained.

Protocol (strictly unseen composition on held-out products):
  - 24 fictional products (16 train-composition, 8 held-out-composition) across 4 fictional regions.
  - Every product's atomic 1-hop facts (price, region) and all 4 region tax rates are stored in the Vault.
  - Composition training uses ONLY the 16 train products (1-hop, 2-hop, 3-hop, 2-entity).
  - Evaluation measures exact-match accuracy on the 8 HELD-OUT products for:
      * 1-hop (price recall, unseen phrasing)
      * 2-hop (product -> region -> tax%, NEVER seen in training for held-out products)
      * 3-hop (product -> price + region -> tax -> final price, NEVER seen for held-out products)
      * 2-entity (which of two held-out products is more expensive, NEVER seen pairs)
  - Compares against `Qwen2.5-1.5B-Instruct` and `Qwen2.5-3B-Instruct` (No-RAG and Oracle-RAG).
"""
from __future__ import annotations

import json
import math
import os
import random
import re
import subprocess
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from hydrastream.core import HydraStream2DModel

BUCKET_CKPT = "hf://buckets/krexito/hydrastream-checkpoints/700m_swarm_v1/model_bf16_sft_v1.pt"
BUCKET_OUT = "hf://buckets/krexito/hydrastream-checkpoints/700m_swarm_v1/exp2_vault_vs_dense.json"
TOKENIZER_ID = "Qwen/Qwen2.5-0.5B"
SYSTEM_MSG = "You are a helpful, concise, and accurate assistant."


class SharpKVMemoryBank(nn.Module):
    """256-slot cosine-similarity associative memory (`tau=0.5`, verified `AGENTS.md` Vault law)."""

    def __init__(self, d_side: int, n_slots: int = 256, tau: float = 0.5) -> None:
        super().__init__()
        self.tau = float(tau)
        self.keys = nn.Parameter(torch.randn(n_slots, d_side) * 0.02)
        self.vals = nn.Parameter(torch.zeros(n_slots, d_side))
        self.q_proj = nn.Linear(d_side, d_side, bias=False)
        self.o_proj = nn.Linear(d_side, d_side, bias=False)
        nn.init.zeros_(self.o_proj.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        q = F.normalize(self.q_proj(x).float(), dim=-1)
        k = F.normalize(self.keys.float(), dim=-1)
        attn = F.softmax((q @ k.T) / self.tau, dim=-1).to(x.dtype)
        return self.o_proj(attn @ self.vals.to(x.dtype))


class SideBlock(nn.Module):
    """Lightweight causal self-attention + SwiGLU side block."""

    def __init__(self, d_side: int = 256, n_heads: int = 4) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.hd = d_side // n_heads
        self.n1 = nn.RMSNorm(d_side)
        self.qkv = nn.Linear(d_side, 3 * d_side, bias=False)
        self.wo = nn.Linear(d_side, d_side, bias=False)
        self.n2 = nn.RMSNorm(d_side)
        self.w1 = nn.Linear(d_side, d_side * 3, bias=False)
        self.w2 = nn.Linear(d_side, d_side * 3, bias=False)
        self.w3 = nn.Linear(d_side * 3, d_side, bias=False)
        nn.init.normal_(self.wo.weight, std=0.02)
        nn.init.normal_(self.w3.weight, std=0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, d = x.shape
        h = self.n1(x)
        q, k, v = self.qkv(h).chunk(3, dim=-1)
        q = q.view(b, t, self.n_heads, self.hd).transpose(1, 2)
        k = k.view(b, t, self.n_heads, self.hd).transpose(1, 2)
        v = v.view(b, t, self.n_heads, self.hd).transpose(1, 2)
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.wo(a.transpose(1, 2).contiguous().view(b, t, d))
        h2 = self.n2(x)
        x = x + self.w3(F.silu(self.w1(h2)) * self.w2(h2))
        return x


class HydraStreamVault(nn.Module):
    """Interleaved `Block0 -> 256-slot SharpKVMemoryBank(cosine, tau=0.5) -> Block1` + multi-tap Pass-2 writers."""

    def __init__(self, d_model: int = 1536, d_side: int = 256, n_slots: int = 256) -> None:
        super().__init__()
        self.read_norm = nn.RMSNorm(d_model)
        self.read_proj = nn.Linear(d_model, d_side, bias=False)
        self.block0 = SideBlock(d_side=d_side, n_heads=4)
        self.mem = SharpKVMemoryBank(d_side=d_side, n_slots=n_slots, tau=0.5)
        self.block1 = SideBlock(d_side=d_side, n_heads=4)
        self.out_norm = nn.RMSNorm(d_side)
        # Dual-tap writers into Pass-2 mid & late layers (zero-initialized -> bit-exact base at step 0)
        self.write_mid = nn.Linear(d_side, d_model, bias=False)
        self.write_late = nn.Linear(d_side, d_model, bias=False)
        nn.init.zeros_(self.write_mid.weight)
        nn.init.zeros_(self.write_late.weight)

    def forward(self, h_pass1: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        s = self.read_proj(self.read_norm(h_pass1))
        s = self.block0(s)
        s = s + self.mem(s)
        s = self.block1(s)
        s = self.out_norm(s)
        return self.write_mid(s), self.write_late(s)


def build_synthetic_world():
    """24 fictional products (16 train-comp, 8 held-out-comp) across 4 fictional regions."""
    regions = [
        ("Aldoria", 10),
        ("Borealis", 20),
        ("Cindera", 25),
        ("Drakonia", 50),
    ]
    names = [
        "Zorvex", "Kaltor", "Velnix", "Mordak", "Syphra", "Trelon",
        "Quorax", "Brevik", "Naltha", "Orvion", "Praxel", "Duvorn",
        "Frelis", "Gavrok", "Helvix", "Jorath",
        # 8 HELD-OUT composition products (atomic 1-hop facts in Vault, 2-hop/3-hop/2-entity UNSEEN!)
        "Kyrion", "Luvex", "Myrkal", "Noxar", "Ophira", "Peldor", "Rynex", "Solvar",
    ]
    # Prices divisible by 20 so 10%, 20%, 25%, 50% taxes always give exact integers!
    rng = random.Random(2026)
    prices = [20 * rng.randint(1, 9) for _ in range(len(names))]
    # Ensure distinct prices within pairs for clean 2-entity comparisons
    for i in range(len(prices)):
        prices[i] = 20 * ((i * 3) % 9 + 1)

    products = []
    for i, name in enumerate(names):
        reg, tax = regions[i % len(regions)]
        price = prices[i]
        final_price = price + (price * tax) // 100
        products.append(
            {
                "name": name,
                "price": price,
                "region": reg,
                "tax": tax,
                "final_price": final_price,
                "held_out": i >= 16,
            }
        )
    return regions, products


def fmt_chat(user_msg: str) -> str:
    return f"<|im_start|>system\n{SYSTEM_MSG}<|im_end|>\n<|im_start|>user\n{user_msg}<|im_end|>\n<|im_start|>assistant\n"


def extract_int(text: str) -> int | None:
    m = re.findall(r"-?\d+", text)
    return int(m[-1]) if m else None


def main() -> None:
    t0 = time.time()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def log(msg: str) -> None:
        print(f"[{time.time() - t0:6.1f}s] {msg}", flush=True)

    regions, products = build_synthetic_world()
    train_prods = [p for p in products if not p["held_out"]]
    test_prods = [p for p in products if p["held_out"]]

    # Build Vault training examples:
    # - Atomic 1-hop facts for ALL 24 products + all 4 regions (the knowledge stored inside the Vault)
    # - 2-hop, 3-hop, and 2-entity composition examples ONLY on the 16 train products!
    vault_train: list[tuple[str, str]] = []
    for reg, tax in regions:
        vault_train.append((f"What is the sales tax rate in {reg}?", f"The sales tax rate in {reg} is {tax}%."))
        vault_train.append((f"Tell me the tax percentage for region {reg}.", f"{tax}%"))

    for p in products:
        vault_train.append((f"What is the base price of {p['name']}?", f"The base price of {p['name']} is ${p['price']}."))
        vault_train.append((f"How much does {p['name']} cost before tax?", f"${p['price']}"))
        vault_train.append((f"Which region produces {p['name']}?", f"{p['name']} is produced in {p['region']}."))
        vault_train.append((f"What region is {p['name']} from?", f"{p['region']}"))

    # Composition examples ONLY on the 16 train products
    for p in train_prods:
        vault_train.append(
            (
                f"What tax rate applies to {p['name']}?",
                f"{p['name']} is from {p['region']}, where the tax rate is {p['tax']}%.",
            )
        )
        vault_train.append(
            (
                f"What is the final price of {p['name']} including tax?",
                f"{p['name']} costs ${p['price']} and is in {p['region']} ({p['tax']}% tax). Final price: ${p['final_price']}.",
            )
        )
    rng = random.Random(99)
    for _ in range(48):
        a, b = rng.sample(train_prods, 2)
        if a["price"] == b["price"]:
            continue
        winner = a["name"] if a["price"] > b["price"] else b["name"]
        vault_train.append(
            (
                f"Which product has a higher base price, {a['name']} or {b['name']}?",
                f"{a['name']} is ${a['price']} and {b['name']} is ${b['price']}, so {winner} is more expensive.",
            )
        )

    # Build HELD-OUT evaluation sets (ONLY on the 8 held-out products!)
    eval_1hop = [
        (
            f"State the exact base price of {p['name']} in dollars (number only).",
            p["price"],
            f"Fact: The base price of {p['name']} is ${p['price']}.",
        )
        for p in test_prods
    ]
    eval_2hop = [
        (
            f"What sales tax percentage applies to {p['name']}?",
            p["tax"],
            f"Fact 1: {p['name']} is produced in {p['region']}. Fact 2: The sales tax rate in {p['region']} is {p['tax']}%.",
        )
        for p in test_prods
    ]
    eval_3hop = [
        (
            f"What is the final price of {p['name']} including sales tax?",
            p["final_price"],
            f"Fact 1: The base price of {p['name']} is ${p['price']}. Fact 2: {p['name']} is produced in {p['region']}. Fact 3: The sales tax rate in {p['region']} is {p['tax']}%.",
        )
        for p in test_prods
    ]
    eval_2ent = []
    for i in range(len(test_prods)):
        for j in range(i + 1, len(test_prods)):
            a, b = test_prods[i], test_prods[j]
            if a["price"] != b["price"] and len(eval_2ent) < 16:
                winner = a["name"] if a["price"] > b["price"] else b["name"]
                eval_2ent.append(
                    (
                        f"Which product has a higher base price, {a['name']} or {b['name']}?",
                        winner,
                        f"Fact 1: The base price of {a['name']} is ${a['price']}. Fact 2: The base price of {b['name']} is ${b['price']}.",
                    )
                )

    log(f"World built: {len(vault_train)} Vault train pairs | Held-out eval: 1hop={len(eval_1hop)}, 2hop={len(eval_2hop)}, 3hop={len(eval_3hop)}, 2ent={len(eval_2ent)}")

    # 1. Load frozen HydraStream-2D-Swarm 745M SFT
    tok = AutoTokenizer.from_pretrained(TOKENIZER_ID)
    im_end_id = tok.encode("<|im_end|>", add_special_tokens=False)[0]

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

    vault = HydraStreamVault(d_model=cfg["d_model"], d_side=256, n_slots=256).to(device=dev, dtype=torch.bfloat16)
    vault_mb = sum(p.numel() * 2 for p in vault.parameters()) / 1e6
    log(f"HydraStream-Vault initialized: {sum(p.numel() for p in vault.parameters()):,} params ({vault_mb:.2f} MB BF16)")

    def hydra_forward_vault(x: torch.Tensor, use_vault: bool = True) -> torch.Tensor:
        pos = torch.arange(0, x.shape[1], device=dev)
        h = m_hydra.tok_emb(x)
        c_base = m_hydra.tala_base_out_norm(m_hydra.tala_base_proj(m_hydra.tala_base_in_norm(h)))
        base_kvs = [blk.attn.decode_base_kv(c_base) for blk in m_hydra.layers]
        z = None
        d_mid = d_late = None
        # Pass 1 (frozen)
        h = h + m_hydra.loop_emb[0]
        for li, blk in enumerate(m_hydra.layers):
            h, z = blk(h, z, mode_k=2, base_kv=base_kvs[li], pos_ids=pos)
        if use_vault:
            d_mid, d_late = vault(h.detach())
        # Pass 2 (with Vault injection at mid layer 4 and late layer 8)
        h = h + m_hydra.loop_emb[1]
        for li, blk in enumerate(m_hydra.layers):
            h, z = blk(h, z, mode_k=2, base_kv=base_kvs[li], pos_ids=pos)
            if use_vault and li == 4:
                h = h + d_mid
            if use_vault and li == 8:
                h = h + d_late
        out_h = m_hydra.norm(h if z is None else (h + z))
        return m_hydra.head(out_h)

    @torch.no_grad()
    def hydra_generate(user_msg: str, use_vault: bool = True, max_new: int = 48) -> str:
        ids = tok.encode(fmt_chat(user_msg), add_special_tokens=False)
        cur = list(ids)
        gen: list[int] = []
        for _ in range(max_new):
            x = torch.tensor([cur], dtype=torch.long, device=dev)
            logits = hydra_forward_vault(x, use_vault=use_vault)
            tid = int(logits[0, -1].argmax().item())
            if tid in (im_end_id, tok.eos_token_id):
                break
            gen.append(tid)
            cur.append(tid)
        return tok.decode(gen, skip_special_tokens=True).strip()

    def score_eval_fn(gen_fn, use_rag: bool = False) -> dict:
        def _run_int(items):
            ok = 0
            for q, gold, ctx in items:
                prompt = f"Use these facts to answer concisely:\n{ctx}\n\nQuestion: {q}" if use_rag else q
                ans = gen_fn(prompt)
                if extract_int(ans) == gold:
                    ok += 1
            return round(100.0 * ok / max(1, len(items)), 1)

        def _run_str(items):
            ok = 0
            for q, gold, ctx in items:
                prompt = f"Use these facts to answer concisely:\n{ctx}\n\nQuestion: {q}" if use_rag else q
                ans = gen_fn(prompt)
                # Winner name appears after "so " or as last mentioned product
                low = ans.lower()
                g_low = gold.lower()
                if g_low in low:
                    # Check it's actually chosen, not just repeated from the question
                    tail = low.split("so ")[-1] if "so " in low else low[-40:]
                    if g_low in tail:
                        ok += 1
            return round(100.0 * ok / max(1, len(items)), 1)

        return {
            "1hop_price": _run_int(eval_1hop),
            "2hop_tax": _run_int(eval_2hop),
            "3hop_final_price": _run_int(eval_3hop),
            "2ent_compare": _run_str(eval_2ent),
        }

    # 2. Evaluate HydraStream-745M Base (before Vault)
    hydra_base_res = score_eval_fn(lambda q: hydra_generate(q, use_vault=False), use_rag=False)
    log(f"[HydraStream-745M Base (no Vault)] {hydra_base_res}")

    # 3. Train HydraStream-Vault (~6.5 MB, 300 steps, batch=16, cosine lr=2e-3 -> 1e-4)
    # Encode training pairs with assistant-only supervision
    enc_train = []
    for u, a in vault_train:
        p_ids = tok.encode(fmt_chat(u), add_special_tokens=False)
        a_ids = tok.encode(a, add_special_tokens=False) + [im_end_id]
        full = p_ids + a_ids
        lbl = [-100] * len(p_ids) + a_ids
        enc_train.append((full, lbl))

    opt = torch.optim.AdamW(vault.parameters(), lr=2e-3, weight_decay=0.01)
    n_steps = 320
    bs = 16
    t_vt = time.time()
    vault.train()
    for step in range(1, n_steps + 1):
        lr = 1e-4 + 0.5 * (2e-3 - 1e-4) * (1.0 + math.cos(math.pi * step / n_steps))
        for pg in opt.param_groups:
            pg["lr"] = lr
        batch = rng.choices(enc_train, k=bs)
        max_l = max(len(x) for x, _ in batch)
        x_t = torch.full((bs, max_l), tok.eos_token_id, dtype=torch.long, device=dev)
        y_t = torch.full((bs, max_l), -100, dtype=torch.long, device=dev)
        for i, (ids, lbl) in enumerate(batch):
            x_t[i, : len(ids)] = torch.tensor(ids, dtype=torch.long, device=dev)
            y_t[i, : len(lbl)] = torch.tensor(lbl, dtype=torch.long, device=dev)
        opt.zero_grad(set_to_none=True)
        logits = hydra_forward_vault(x_t[:, :-1], use_vault=True)
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]).float(), y_t[:, 1:].reshape(-1), ignore_index=-100)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(vault.parameters(), 1.0)
        opt.step()
        if step in (1, 80, 160, 240, 320):
            log(f"  [Vault train] step {step:3d}/{n_steps} | lr={lr:.2e} | loss={loss.item():.4f}")

    vault.eval()
    log(f"Vault trained in {time.time() - t_vt:.1f}s ({vault_mb:.2f} MB)")

    # 4. Evaluate HydraStream-745M + Vault (0 context tokens!)
    hydra_vault_res = score_eval_fn(lambda q: hydra_generate(q, use_vault=True), use_rag=False)
    log(f"[HydraStream-745M + Vault ({vault_mb:.2f} MB, 0 ctx)] {hydra_vault_res}")

    # Log 2 sample outputs for transparency
    log(f"  Sample 3-hop ({test_prods[0]['name']}, gold=${test_prods[0]['final_price']}): {hydra_generate(eval_3hop[0][0], use_vault=True)}")
    log(f"  Sample 2-ent ({eval_2ent[0][0]}, gold={eval_2ent[0][1]}): {hydra_generate(eval_2ent[0][0], use_vault=True)}")

    # Free HydraStream before loading 1.5B & 3B Dense baselines
    del m_hydra, vault, opt
    torch.cuda.empty_cache()

    # 5. Evaluate Larger Dense Baselines (Qwen2.5-1.5B-Instruct & Qwen2.5-3B-Instruct): No-RAG vs Oracle-RAG
    dense_results = {}
    for model_id in ["Qwen/Qwen2.5-1.5B-Instruct", "Qwen/Qwen2.5-3B-Instruct"]:
        log(f"Loading Dense baseline {model_id}...")
        t_m = AutoTokenizer.from_pretrained(model_id)
        m_d = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16).to(dev).eval()

        @torch.no_grad()
        def dense_gen(q: str, _m=m_d, _t=t_m) -> str:
            prompt = _t.apply_chat_template(
                [{"role": "system", "content": SYSTEM_MSG}, {"role": "user", "content": q}],
                tokenize=False,
                add_generation_prompt=True,
            )
            inp = _t(prompt, return_tensors="pt").to(dev)
            out = _m.generate(**inp, max_new_tokens=64, do_sample=False)
            return _t.decode(out[0, inp["input_ids"].shape[1] :], skip_special_tokens=True).strip()

        r_norag = score_eval_fn(dense_gen, use_rag=False)
        r_rag = score_eval_fn(dense_gen, use_rag=True)
        dense_results[model_id] = {"no_rag": r_norag, "oracle_rag": r_rag}
        log(f"[{model_id} No-RAG]     {r_norag}")
        log(f"[{model_id} Oracle-RAG] {r_rag}")
        del m_d, t_m
        torch.cuda.empty_cache()

    report = {
        "elapsed_s": round(time.time() - t0, 1),
        "vault_size_mb": round(vault_mb, 2),
        "hydra_745m_base": hydra_base_res,
        "hydra_745m_vault_0ctx": hydra_vault_res,
        "dense_baselines": dense_results,
    }
    out_p = Path("/tmp/exp2_vault_vs_dense.json")
    out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    subprocess.run(["hf", "buckets", "cp", str(out_p), BUCKET_OUT], check=False)
    log(f"=== EXP 2 VAULT DONE ({report['elapsed_s']}s) ===")


if __name__ == "__main__":
    main()
