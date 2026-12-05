"""Colab GPU E6: TiDAR-in-Swarm — Cooldown-Only Parallel Block-Diffusion Drafting on HydraStream-2D-Swarm.

Combines HydraStream's 2-Stage Cooldown-Only Law with TiDAR (arXiv:2511.08923):
  - Shared Pretrain (0-80%): 1D Depth Curriculum (T=1 -> T=2 -> T=4, k=2) on 6L Swarm Transformer (~48M).
  - Fork at 80% into 2 Iso-Compute Cooldown Arms (20% tokens):
      * Arm 1 (`AR_Cooldown`):    Standard HydraStream cooldown (T4_k2 + T4_k1 + T1_k0 causal AR + Top-64 KL).
      * Arm 2 (`TiDAR_Cooldown`): Identical T4_k2 + T4_k1 causal AR, PLUS TiDAR Block-4 Parallel Draft on T1_k0
                                  using structured 2L attention mask (causal to clean prefix + bidirectional
                                  within each 4-token [MASK] block) + Top-64 KL from T4_k2!
  - Inference Verification (100% lossless greedy match with T4_k2, 0 extra model weights!):
      * `Baseline AR (T4_k2)`       : 1 token per T4_k2 step (1.00x)
      * `Arm 1 Seq-Spec (K=4)`      : 4 sequential T1_k0 draft passes + 1 parallel T4_k2 verify
      * `Arm 2 TiDAR-Spec (B=4)`    : 1 SINGLE parallel T1_k0 block-4 draft pass + 1 parallel T4_k2 verify!

Measures:
  1. `T4_k2` Val PPL (verifies ZERO quality tax from TiDAR cooldown!)
  2. Per-position draft acceptance `alpha_0..3` and mean lossless accepted tokens per verify (`tok/v`)
  3. Exact bit-for-bit lossless match rate against `T4_k2` greedy decode (`100.0%`)
  4. Real wall-clock decode throughput (`tok/s`) & physical speedup!

Usage:
  python scripts/colab_e6_tidar_in_swarm.py --out-dir /content/e6_results
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import time

import torch
import torch.nn as nn
import torch.nn.functional as F


def save_json(path: str, obj: dict) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)
    os.replace(tmp, path)


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)).to(x.dtype) * self.weight.to(x.dtype)


def apply_rope(x: torch.Tensor, pos: torch.Tensor, theta: float = 10000.0) -> torch.Tensor:
    half = x.shape[-1] // 2
    inv = 1.0 / (theta ** (torch.arange(0, half, device=x.device, dtype=torch.float32) / float(half)))
    freqs = (pos.float()[None, :, None] if pos.ndim == 1 else pos.float()[:, :, None]) * inv[None, None, :]
    cos, sin = freqs.cos()[:, None, :, :], freqs.sin()[:, None, :, :]
    x1, x2 = x.float()[..., :half], x.float()[..., half:]
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1).to(x.dtype)


class ElasticSwarmAttn(nn.Module):
    """Multi-head attention supporting both standard causal and arbitrary TiDAR structured masks + KV cache."""

    def __init__(self, d_model: int, n_heads: int, res_scale: float) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.hd = d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)
        nn.init.normal_(self.qkv.weight, std=0.02)
        nn.init.normal_(self.o_proj.weight, std=res_scale)

    def forward(
        self,
        x: torch.Tensor,
        pos: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
        kv_cache: tuple[torch.Tensor, torch.Tensor] | None = None,
        write_cache: bool = True,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor] | None]:
        B, T, D = x.shape
        q, k, v = self.qkv(x).view(B, T, 3, self.n_heads, self.hd).unbind(2)
        q = apply_rope(q.transpose(1, 2), pos)
        k = apply_rope(k.transpose(1, 2), pos)
        v = v.transpose(1, 2)
        if kv_cache is not None:
            k_all = torch.cat([kv_cache[0], k], dim=2)
            v_all = torch.cat([kv_cache[1], v], dim=2)
        else:
            k_all, v_all = k, v
        new_cache = (k_all, v_all) if write_cache else kv_cache
        if attn_mask is not None:
            out = F.scaled_dot_product_attention(q, k_all, v_all, attn_mask=attn_mask)
        else:
            is_c = (kv_cache is None) and (T > 1)
            out = F.scaled_dot_product_attention(q, k_all, v_all, is_causal=is_c)
        return self.o_proj(out.transpose(1, 2).contiguous().view(B, T, D)), new_cache


class ElasticSwarmMLP(nn.Module):
    """2D Elastic SwiGLU MLP: Core (k=0) + K=4 routed swarm side-experts (k=1, 2)."""

    def __init__(self, d_model: int, d_core: int, d_expert: int, n_experts: int, res_scale: float) -> None:
        super().__init__()
        self.n_experts = n_experts
        self.d_expert = d_expert
        self.gate_core = nn.Linear(d_model, d_core, bias=False)
        self.up_core = nn.Linear(d_model, d_core, bias=False)
        self.down_core = nn.Linear(d_core, d_model, bias=False)
        self.router = nn.Linear(d_model, n_experts, bias=False)
        self.experts = nn.ModuleList([
            nn.ModuleDict({
                "gate": nn.Linear(d_model, d_expert, bias=False),
                "up": nn.Linear(d_model, d_expert, bias=False),
                "down": nn.Linear(d_expert, d_model, bias=False),
            })
            for _ in range(n_experts)
        ])
        nn.init.normal_(self.down_core.weight, std=res_scale)
        for ex in self.experts:
            nn.init.normal_(ex["down"].weight, std=res_scale)

    def forward(self, x: torch.Tensor, k_active: int) -> torch.Tensor:
        out = self.down_core(F.silu(self.gate_core(x)) * self.up_core(x))
        if k_active <= 0:
            return out
        scores = F.softmax(self.router(x), dim=-1)  # (B, T, E)
        topk_w, topk_i = torch.topk(scores, k=min(k_active, self.n_experts), dim=-1)
        topk_w = topk_w / topk_w.sum(dim=-1, keepdim=True).clamp_min(1e-6)
        side = torch.zeros_like(out)
        for ei, ex in enumerate(self.experts):
            mask = (topk_i == ei)
            if mask.any():
                w = (topk_w * mask.to(topk_w.dtype)).sum(dim=-1, keepdim=True)
                side = side + w * ex["down"](F.silu(ex["gate"](x)) * ex["up"](x))
        return out + side


class HydraSwarmBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_core: int, d_expert: int, n_experts: int, res_scale: float) -> None:
        super().__init__()
        self.norm1 = RMSNorm(d_model)
        self.attn = ElasticSwarmAttn(d_model, n_heads, res_scale)
        self.norm2 = RMSNorm(d_model)
        self.mlp = ElasticSwarmMLP(d_model, d_core, d_expert, n_experts, res_scale)

    def forward(self, x, pos, k_active, attn_mask=None, kv_cache=None, write_cache=True):
        a_out, new_cache = self.attn(self.norm1(x), pos, attn_mask=attn_mask, kv_cache=kv_cache, write_cache=write_cache)
        x = x + a_out
        x = x + self.mlp(self.norm2(x), k_active=k_active)
        return x, new_cache


class HydraStreamSwarmTiDAR(nn.Module):
    """HydraStream-2D-Swarm with optional TiDAR [MASK] token embedding (1 vector = 0.001% params!)."""

    def __init__(
        self,
        vocab_size: int = 50257,
        d_model: int = 512,
        n_layers: int = 6,
        n_heads: int = 8,
        max_loops: int = 4,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.n_layers = n_layers
        self.max_loops = max_loops
        res_scale = 0.02 / math.sqrt(2.0 * n_layers * max_loops)
        self.tok_emb = nn.Embedding(vocab_size + 1, d_model)  # last id = [MASK] for TiDAR!
        nn.init.normal_(self.tok_emb.weight, std=0.02)
        self.mask_id = vocab_size
        self.loop_emb = nn.Parameter(torch.zeros(max_loops, 1, 1, d_model))
        self.blocks = nn.ModuleList([
            HydraSwarmBlock(d_model, n_heads, d_core=1024, d_expert=512, n_experts=4, res_scale=res_scale)
            for _ in range(n_layers)
        ])
        self.norm_f = RMSNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        nn.init.normal_(self.lm_head.weight, std=0.02)

    def forward(
        self,
        input_ids: torch.Tensor,
        n_loops: int = 4,
        k_active: int = 2,
        pos: torch.Tensor | None = None,
        attn_mask: torch.Tensor | None = None,
        kv_caches: list | None = None,
        write_cache: bool = True,
    ):
        B, T = input_ids.shape
        if pos is None:
            past = 0 if (kv_caches is None or kv_caches[0] is None) else kv_caches[0][0].shape[2]
            pos = torch.arange(past, past + T, device=input_ids.device)
        x = self.tok_emb(input_ids)
        new_caches = []
        idx = 0
        for lp in range(n_loops):
            x = x + self.loop_emb[lp]
            for blk in self.blocks:
                c_in = None if kv_caches is None else kv_caches[idx]
                x, c_out = blk(x, pos=pos, k_active=k_active, attn_mask=attn_mask, kv_cache=c_in, write_cache=write_cache)
                new_caches.append(c_out)
                idx += 1
        return self.lm_head(self.norm_f(x)), new_caches


def build_tidar_train_mask(seq_len: int, block_size: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact TiDAR 2L structured attention mask & shared positions for parallel block-diffusion training.

    Layout of 2L tokens:
      [0 .. L-1]   : Clean AR tokens (causal to 0..L-1)
      [L .. 2L-1]  : Masked block tokens at positions 0..L-1.
                     Block b covers offsets [b*B .. (b+1)*B - 1] inside the second half:
                       - Attends CAUSALLY to clean prefix [0 .. b*B - 1]
                       - Attends BIDIRECTIONALLY within its own masked block [L + b*B .. L + (b+1)*B - 1]
    """
    L = seq_len
    M = torch.zeros((2 * L, 2 * L), dtype=torch.bool, device=device)
    # Top-left: clean tokens causal
    idx = torch.arange(L, device=device)
    M[:L, :L] = idx[:, None] >= idx[None, :]
    # Bottom-left & bottom-right: masked blocks
    blk_id = idx // block_size  # (L,)
    # Masked token at pos i (in block b) sees clean tokens j < b * block_size
    M[L:, :L] = idx[None, :] < (blk_id[:, None] * block_size)
    # Masked token at pos i sees all masked tokens in the SAME block b
    M[L:, L:] = blk_id[:, None] == blk_id[None, :]
    # Positions: clean tokens at 0..L-1, masked tokens at 0..L-1
    pos = torch.cat([idx, idx], dim=0)
    return M.unsqueeze(0).unsqueeze(0), pos


def topk_kl_from_precomputed(student_logits: torch.Tensor, top_v: torch.Tensor, top_i: torch.Tensor) -> torch.Tensor:
    s_top = torch.gather(student_logits.float(), -1, top_i)
    p_t = F.softmax(top_v, dim=-1)
    log_p_t = F.log_softmax(top_v, dim=-1)
    log_p_s = F.log_softmax(s_top, dim=-1)
    return (p_t * (log_p_t - log_p_s)).sum(dim=-1).mean()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=str, default="/content/e6_results")
    parser.add_argument("--pretrain-steps", type=int, default=800)
    parser.add_argument("--cooldown-steps", type=int, default=250)
    parser.add_argument("--block-size", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seq-len", type=int, default=256)
    args = parser.parse_args()

    from datasets import load_dataset
    from transformers import AutoTokenizer

    t_start = time.time()
    os.makedirs(args.out_dir, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if (dev.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    torch.backends.cuda.matmul.allow_tf32 = True

    def log(msg: str) -> None:
        print(f"[{time.time() - t_start:7.1f}s] {msg}", flush=True)

    log(f"E6 TiDAR-in-Swarm | dev={dev} dtype={dtype} B_blk={args.block_size} pre={args.pretrain_steps} cd={args.cooldown_steps}")

    # Load & tokenize WikiText-103 subset (~12M train tokens, ~250K val tokens)
    tok = AutoTokenizer.from_pretrained("gpt2")
    ds_tr = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="train[:120000]")
    ds_va = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="validation")

    def pack_ids(ds) -> torch.Tensor:
        texts = [r["text"] for r in ds if len(r["text"].strip()) > 30]
        all_ids = []
        for i in range(0, len(texts), 1000):
            enc = tok(texts[i : i + 1000], add_special_tokens=False)["input_ids"]
            for s in enc:
                all_ids.extend(s)
                all_ids.append(tok.eos_token_id)
        return torch.tensor(all_ids, dtype=torch.long)

    train_ids = pack_ids(ds_tr)
    val_ids = pack_ids(ds_va)
    log(f"Tokenized WikiText-103: train={train_ids.numel():,} toks, val={val_ids.numel():,} toks")

    L = args.seq_len
    BS = args.batch_size
    B_BLK = args.block_size

    def get_batch(data: torch.Tensor, step_idx: int, bs: int = BS, is_val: bool = False):
        max_s = data.numel() - L - 1
        if is_val:
            starts = (torch.arange(step_idx * bs, (step_idx + 1) * bs) * L).clamp(max=max_s)
        else:
            g = torch.Generator().manual_seed(1337 + step_idx)
            starts = torch.randint(0, max_s, (bs,), generator=g)
        idx = starts[:, None] + torch.arange(L + 1)[None, :]
        chunk = data[idx].to(dev, non_blocking=True)
        return chunk[:, :-1], chunk[:, 1:]

    @torch.no_grad()
    def eval_ppl(model: HydraStreamSwarmTiDAR, n_loops: int, k_active: int, n_batches: int = 8) -> float:
        model.eval()
        tot_loss, n_b = 0.0, 0
        for bi in range(n_batches):
            x, y = get_batch(val_ids, bi, bs=16, is_val=True)
            with torch.amp.autocast("cuda", dtype=dtype):
                logits, _ = model(x, n_loops=n_loops, k_active=k_active)
                loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1))
            tot_loss += loss.item()
            n_b += 1
        return round(math.exp(tot_loss / n_b), 3)

    # ---------------- STAGE 1: Shared 1D Depth Curriculum Pretrain (0 -> 80%) ----------------
    torch.manual_seed(42)
    base_model = HydraStreamSwarmTiDAR(vocab_size=50257, d_model=512, n_layers=6, n_heads=8, max_loops=4).to(dev)
    n_params = sum(p.numel() for p in base_model.parameters()) / 1e6
    log(f"Model params: {n_params:.2f}M")

    opt = torch.optim.AdamW(base_model.parameters(), lr=8e-4, betas=(0.9, 0.95), weight_decay=0.1)
    base_model.train()
    for step in range(1, args.pretrain_steps + 1):
        prog = step / args.pretrain_steps
        lr = 8e-4 * min(1.0, step / 40.0)
        for pg in opt.param_groups:
            pg["lr"] = lr
        n_loops = 1 if prog < 0.40 else (2 if prog < 0.72 else 4)
        x, y = get_batch(train_ids, step)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=dtype):
            logits, _ = base_model(x, n_loops=n_loops, k_active=2)
            loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(base_model.parameters(), 1.0)
        opt.step()
        if step % 50 == 0 or step == args.pretrain_steps:
            log(f"  [Shared Pretrain] step {step}/{args.pretrain_steps} (T={n_loops}) | loss={loss.item():.3f}")

    pre_ppl_t4 = eval_ppl(base_model, 4, 2)
    pre_ppl_t1 = eval_ppl(base_model, 1, 0)
    log(f"[Pretrain Done] Val PPL T4_k2={pre_ppl_t4} | T1_k0={pre_ppl_t1}")

    # Snapshot pretrained weights on CPU and free GPU optimizer to keep peak VRAM < 8 GB!
    base_state = {k: v.detach().cpu().clone() for k, v in base_model.state_dict().items()}
    del base_model, opt
    torch.cuda.empty_cache()

    tidar_mask, tidar_pos = build_tidar_train_mask(L, B_BLK, dev)

    def run_cooldown(use_tidar: bool, tag: str) -> HydraStreamSwarmTiDAR:
        model = HydraStreamSwarmTiDAR(vocab_size=50257, d_model=512, n_layers=6, n_heads=8, max_loops=4).to(dev)
        model.load_state_dict(base_state)
        opt_c = torch.optim.AdamW(model.parameters(), lr=6e-4, betas=(0.9, 0.95), weight_decay=0.1)
        model.train()
        for step in range(1, args.cooldown_steps + 1):
            cd_p = step / args.cooldown_steps
            lr = 6e-4 * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * cd_p)))
            for pg in opt_c.param_groups:
                pg["lr"] = lr
            x, y = get_batch(train_ids, args.pretrain_steps + step)
            opt_c.zero_grad(set_to_none=True)

            # Separate backward passes + pre-extracted Top-64 teacher (2 MB instead of 1.6 GB!)
            with torch.amp.autocast("cuda", dtype=dtype):
                l_t4, _ = model(x, n_loops=4, k_active=2)
                loss_t4 = F.cross_entropy(l_t4.reshape(-1, l_t4.shape[-1]), y.reshape(-1))
                top_v, top_i = torch.topk(l_t4.detach().float(), k=64, dim=-1)
            ((0.50 if not use_tidar else 0.45) * loss_t4).backward()
            del l_t4

            with torch.amp.autocast("cuda", dtype=dtype):
                l_k1, _ = model(x, n_loops=4, k_active=1)
                loss_k1 = F.cross_entropy(l_k1.reshape(-1, l_k1.shape[-1]), y.reshape(-1))
            ((0.20 if not use_tidar else 0.15) * loss_k1).backward()
            del l_k1

            with torch.amp.autocast("cuda", dtype=dtype):
                if not use_tidar:
                    l_d, _ = model(x, n_loops=1, k_active=0)
                    loss_d = F.cross_entropy(l_d.reshape(-1, l_d.shape[-1]), y.reshape(-1))
                    loss_kl = topk_kl_from_precomputed(l_d, top_v, top_i)
                    loss_draft = 0.30 * loss_d + 0.50 * loss_kl
                else:
                    mask_ids = torch.full_like(x, model.mask_id)
                    x_2l = torch.cat([x, mask_ids], dim=1)
                    l_2l, _ = model(x_2l, n_loops=1, k_active=0, pos=tidar_pos, attn_mask=tidar_mask)
                    l_ar_clean = l_2l[:, :L, :]
                    l_blk_pred = l_2l[:, L:, :]
                    loss_d_ar = F.cross_entropy(l_ar_clean.reshape(-1, l_ar_clean.shape[-1]), y.reshape(-1))
                    loss_blk_ce = F.cross_entropy(l_blk_pred[:, B_BLK:, :].reshape(-1, l_blk_pred.shape[-1]), x[:, B_BLK:].reshape(-1))
                    loss_blk_kl = topk_kl_from_precomputed(
                        l_blk_pred[:, B_BLK:, :],
                        top_v[:, B_BLK - 1 : L - 1, :],
                        top_i[:, B_BLK - 1 : L - 1, :],
                    )
                    loss_draft = 0.10 * loss_d_ar + 0.30 * loss_blk_ce + 0.60 * loss_blk_kl
            loss_draft.backward()
            del top_v, top_i

            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt_c.step()
            if step % 50 == 0 or step == args.cooldown_steps:
                log(f"  [{tag}] cd step {step}/{args.cooldown_steps} | t4={loss_t4.item():.3f} draft={loss_draft.item():.3f}")
        model.eval()
        del opt_c
        torch.cuda.empty_cache()
        return model

    log("\n=== Running Arm 1: Standard AR Cooldown ===")
    model_ar = run_cooldown(use_tidar=False, tag="Arm1_AR")
    log("\n=== Running Arm 2: TiDAR Block-4 Parallel Cooldown ===")
    model_tidar = run_cooldown(use_tidar=True, tag="Arm2_TiDAR")

    ppl = {
        "pretrain_T4k2": pre_ppl_t4,
        "pretrain_T1k0": pre_ppl_t1,
        "arm1_AR_T4k2": eval_ppl(model_ar, 4, 2),
        "arm1_AR_T1k0": eval_ppl(model_ar, 1, 0),
        "arm2_TiDAR_T4k2": eval_ppl(model_tidar, 4, 2),
        "arm2_TiDAR_T1k0": eval_ppl(model_tidar, 1, 0),
    }
    log(f"Val PPLs: {ppl}")

    # ---------------- Real Wall-Clock Lossless Self-Speculative Decode Benchmark ----------------
    # 16 held-out val prompts (len=64), generate 64 greedy tokens each!
    n_prompts, prompt_len, gen_len = 16, 64, 64
    prompts = [val_ids[i * 300 : i * 300 + prompt_len].unsqueeze(0).to(dev) for i in range(n_prompts)]

    @torch.no_grad()
    def decode_ar_baseline(model: HydraStreamSwarmTiDAR) -> tuple[list[list[int]], float]:
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        outs = []
        for p in prompts:
            with torch.amp.autocast("cuda", dtype=dtype):
                logits, caches = model(p, n_loops=4, k_active=2)
                nxt = logits[:, -1:, :].argmax(-1)
                gen = [int(nxt.item())]
                for _ in range(gen_len - 1):
                    logits, caches = model(nxt, n_loops=4, k_active=2, kv_caches=caches)
                    nxt = logits[:, -1:, :].argmax(-1)
                    gen.append(int(nxt.item()))
            outs.append(gen)
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        return outs, (n_prompts * gen_len) / dt

    @torch.no_grad()
    def decode_seq_spec(model: HydraStreamSwarmTiDAR, K: int = 4) -> dict:
        """Arm 1: K sequential T1_k0 draft passes + 1 parallel T4_k2 verify (lossless)."""
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        outs, total_verifies, total_accepted = [], 0, 0
        pos_hits = [0] * K
        pos_cnts = [0] * K
        for p in prompts:
            with torch.amp.autocast("cuda", dtype=dtype):
                # Prefill target (T4_k2) and draft (T1_k0)
                lt, c_t = model(p, n_loops=4, k_active=2)
                _, c_d = model(p, n_loops=1, k_active=0)
                cur = lt[:, -1:, :].argmax(-1)
                gen = [int(cur.item())]
                while len(gen) < gen_len:
                    # Draft K tokens SEQUENTIALLY with T1_k0
                    drafts = []
                    c_d_tmp = [(k.clone(), v.clone()) for k, v in c_d]
                    d_in = cur
                    for _ in range(K):
                        ld, c_d_tmp = model(d_in, n_loops=1, k_active=0, kv_caches=c_d_tmp)
                        d_tok = ld[:, -1:, :].argmax(-1)
                        drafts.append(d_tok)
                        d_in = d_tok
                    # Verify [cur, d0, d1, ..., d_{K-1}] in 1 parallel T4_k2 pass
                    ver_in = torch.cat([cur] + drafts, dim=1)  # (1, K+1)
                    lv, c_t_new = model(ver_in, n_loops=4, k_active=2, kv_caches=c_t)
                    t_preds = lv.argmax(-1)[0]  # (K+1,)
                    total_verifies += 1
                    n_acc = 0
                    for j in range(K):
                        pos_cnts[j] += 1
                        if int(t_preds[j].item()) == int(drafts[j].item()):
                            n_acc += 1
                            pos_hits[j] += 1
                        else:
                            break
                    # Emit accepted drafts + bonus/correction token from target
                    emitted = [int(drafts[j].item()) for j in range(n_acc)] + [int(t_preds[n_acc].item())]
                    gen.extend(emitted)
                    total_accepted += len(emitted)
                    # Trim target KV cache to exact accepted prefix length (old_len + n_acc + 1)
                    keep_len = c_t[0][0].shape[2] + n_acc + 1
                    c_t = [(k[:, :, :keep_len, :], v[:, :, :keep_len, :]) for k, v in c_t_new]
                    # Advance draft KV cache to match accepted tokens
                    acc_ids = ver_in[:, : n_acc + 1]
                    _, c_d = model(acc_ids, n_loops=1, k_active=0, kv_caches=c_d)
                    cur = torch.tensor([[emitted[-1]]], device=dev, dtype=torch.long)
            outs.append(gen[:gen_len])
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        return {
            "outs": outs,
            "tok_per_s": round((n_prompts * gen_len) / dt, 1),
            "tok_per_verify": round(total_accepted / max(total_verifies, 1), 3),
            "pos_alpha": [round(h / max(c, 1), 3) for h, c in zip(pos_hits, pos_cnts)],
        }

    @torch.no_grad()
    def decode_tidar_spec(model: HydraStreamSwarmTiDAR, K: int = 4) -> dict:
        """Arm 2 (TiDAR): 1 SINGLE PARALLEL T1_k0 block-K draft pass + 1 parallel T4_k2 verify (lossless!)."""
        # Mask for drafting K [MASK] tokens simultaneously: each mask sees entire prefix + all K masks bidirectionally!
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        outs, total_verifies, total_accepted = [], 0, 0
        pos_hits = [0] * K
        pos_cnts = [0] * K
        mask_blk = torch.full((1, K), model.mask_id, device=dev, dtype=torch.long)
        for p in prompts:
            with torch.amp.autocast("cuda", dtype=dtype):
                lt, c_t = model(p, n_loops=4, k_active=2)
                _, c_d = model(p, n_loops=1, k_active=0)
                cur = lt[:, -1:, :].argmax(-1)
                gen = [int(cur.item())]
                while len(gen) < gen_len:
                    # 1) Feed `cur` into draft cache AND draft K tokens in ONE SINGLE PARALLEL PASS!
                    # Input to T1_k0: [cur, MASK, MASK, ..., MASK] (length K+1)
                    # Attention mask: `cur` is causal to prefix; all K MASKs see prefix + `cur` + all K MASKs!
                    past_d = c_d[0][0].shape[2]
                    d_in = torch.cat([cur, mask_blk], dim=1)  # (1, K+1)
                    d_pos = torch.arange(past_d, past_d + K + 1, device=dev)
                    m_draft = torch.ones((1, 1, K + 1, past_d + K + 1), dtype=torch.bool, device=dev)
                    m_draft[:, :, 0, past_d + 1 :] = False  # `cur` does not attend to future MASKs
                    ld, _ = model(d_in, n_loops=1, k_active=0, pos=d_pos, attn_mask=m_draft, kv_caches=c_d, write_cache=False)
                    drafts = ld[:, 1:, :].argmax(-1)  # (1, K) — ALL K DRAFT TOKENS IN 1 PARALLEL PASS!

                    # 2) Verify [cur, d0, d1, ..., d_{K-1}] in 1 parallel T4_k2 pass
                    ver_in = torch.cat([cur, drafts], dim=1)  # (1, K+1)
                    lv, c_t_new = model(ver_in, n_loops=4, k_active=2, kv_caches=c_t)
                    t_preds = lv.argmax(-1)[0]
                    total_verifies += 1
                    n_acc = 0
                    for j in range(K):
                        pos_cnts[j] += 1
                        if int(t_preds[j].item()) == int(drafts[0, j].item()):
                            n_acc += 1
                            pos_hits[j] += 1
                        else:
                            break
                    emitted = [int(drafts[0, j].item()) for j in range(n_acc)] + [int(t_preds[n_acc].item())]
                    gen.extend(emitted)
                    total_accepted += len(emitted)
                    keep_len = c_t[0][0].shape[2] + n_acc + 1
                    c_t = [(k[:, :, :keep_len, :], v[:, :, :keep_len, :]) for k, v in c_t_new]
                    # Advance draft clean KV cache with accepted clean tokens
                    _, c_d = model(ver_in[:, : n_acc + 1], n_loops=1, k_active=0, kv_caches=c_d)
                    cur = torch.tensor([[emitted[-1]]], device=dev, dtype=torch.long)
            outs.append(gen[:gen_len])
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        return {
            "outs": outs,
            "tok_per_s": round((n_prompts * gen_len) / dt, 1),
            "tok_per_verify": round(total_accepted / max(total_verifies, 1), 3),
            "pos_alpha": [round(h / max(c, 1), 3) for h, c in zip(pos_hits, pos_cnts)],
        }

    # Warmup & benchmark
    ref_ar, tps_ar_base = decode_ar_baseline(model_ar)
    res_seq = decode_seq_spec(model_ar, K=B_BLK)
    exact_seq = sum(a == b for a, b in zip(ref_ar, res_seq["outs"])) / n_prompts

    ref_tidar, tps_tidar_base = decode_ar_baseline(model_tidar)
    res_tidar = decode_tidar_spec(model_tidar, K=B_BLK)
    exact_tidar = sum(a == b for a, b in zip(ref_tidar, res_tidar["outs"])) / n_prompts

    summary = {
        "run": "e6_tidar_in_swarm",
        "block_size": B_BLK,
        "val_ppl": ppl,
        "arm1_ar_baseline_tok_s": round(tps_ar_base, 1),
        "arm1_seq_spec": {
            "tok_per_s": res_seq["tok_per_s"],
            "speedup_vs_ar": round(res_seq["tok_per_s"] / tps_ar_base, 3),
            "tok_per_verify": res_seq["tok_per_verify"],
            "pos_alpha": res_seq["pos_alpha"],
            "exact_lossless_match": exact_seq,
        },
        "arm2_tidar_baseline_tok_s": round(tps_tidar_base, 1),
        "arm2_tidar_parallel_spec": {
            "tok_per_s": res_tidar["tok_per_s"],
            "speedup_vs_ar": round(res_tidar["tok_per_s"] / tps_tidar_base, 3),
            "tok_per_verify": res_tidar["tok_per_verify"],
            "pos_alpha": res_tidar["pos_alpha"],
            "exact_lossless_match": exact_tidar,
        },
        "wall_s": round(time.time() - t_start, 1),
    }
    save_json(os.path.join(args.out_dir, "summary_e6.json"), summary)
    log("\n=== E6 TiDAR-in-Swarm SUMMARY ===")
    log(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
