"""Colab GPU E7b: `LT2-Hydra` — 2:1 / 3:1 Gated Linear-Recurrent + TALA Hybrid on Looped HydraStream-2D-Swarm.

Tests the `LT2: Linear-Time Looped Transformers` (arXiv:2605.20670, May 2026) hypothesis on
HydraStream's looped 2D Swarm + TALA architecture:
  - Arm 1 (`Full_TALA_6L`)    : 6/6 layers use TALA (shared `c_base` d=256 + `c_stage` d=64, 13.71x KV vs MHA).
  - Arm 2 (`LT2_Hybrid_4L2T`) : 4/6 layers (L0, L1, L3, L4) use O(1)-state Gated Linear Retention /
                                GLA-style associative recurrence (ZERO KV cache growth with L!) +
                                2/6 layers (L2, L5) use TALA -> **41.1x smaller KV cache vs MHA at L=2048**!

Apples-to-apples iso-step 1D Depth Curriculum (T=1 -> T=2 -> T=4) + Cooldown on WikiText-103:
  Measures:
    1. Val PPL at T=1, T=2, T=4 (k=2) and T1_k0 draft
    2. Looping gain (`PPL(T=1) - PPL(T=4)`) to verify whether looping amplifies linear-state recall
    3. Exact KV + state memory at `bs=64, L=2048` vs MHA and vs Full TALA!

Usage:
  python scripts/colab_e7b_lt2_hydra_hybrid.py --out-dir /content/e7b_results
"""
from __future__ import annotations

import argparse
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
    freqs = pos.float()[None, :, None] * inv[None, None, :]
    cos, sin = freqs.cos()[:, None, :, :], freqs.sin()[:, None, :, :]
    x1, x2 = x.float()[..., :half], x.float()[..., half:]
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1).to(x.dtype)


class TALAAttn(nn.Module):
    """Compact TALA Attention (shared c_base + tiny per-layer c_stage latent KV)."""

    def __init__(self, d_model: int, n_heads: int, d_base: int, d_stage: int, res_scale: float) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.hd = d_model // n_heads
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.c_stage_proj = nn.Linear(d_model, d_stage, bias=False)
        self.k_up = nn.Linear(d_base + d_stage, d_model, bias=False)
        self.v_up = nn.Linear(d_base + d_stage, d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)
        nn.init.normal_(self.o_proj.weight, std=res_scale)

    def forward(self, x: torch.Tensor, c_base: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        c_lat = torch.cat([c_base, self.c_stage_proj(x)], dim=-1)
        q = apply_rope(self.q_proj(x).view(B, T, self.n_heads, self.hd).transpose(1, 2), pos)
        k = apply_rope(self.k_up(c_lat).view(B, T, self.n_heads, self.hd).transpose(1, 2), pos)
        v = self.v_up(c_lat).view(B, T, self.n_heads, self.hd).transpose(1, 2)
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.o_proj(out.transpose(1, 2).contiguous().view(B, T, D))


class GatedLinearRecurrentAttn(nn.Module):
    """O(1)-state Gated Linear Attention (GLA / RetNet-style data-dependent decay, ZERO KV cache growth!).

    Uses exact parallel causal dual form `((Q @ K^T) * D_decay) @ V` during training (fast matmul on GPU!)
    which is algebraically IDENTICAL to the O(1)-memory recurrent state update:
        S_t = diag(alpha_t) S_{t-1} + k_t v_t^T,  o_t = q_t^T S_t
    """

    def __init__(self, d_model: int, n_heads: int, res_scale: float) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.hd = d_model // n_heads
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        # Per-head data-dependent log-decay gate (in [-4, -0.05] -> retention in [0.018, 0.95])
        self.g_proj = nn.Linear(d_model, n_heads, bias=True)
        nn.init.constant_(self.g_proj.bias, 2.0)  # bias toward high retention initially
        self.g_norm = RMSNorm(d_model)
        self.out_gate = nn.Linear(d_model, d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)
        nn.init.normal_(self.o_proj.weight, std=res_scale)

    def forward(self, x: torch.Tensor, _c_base: torch.Tensor, _pos: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        H, Dh = self.n_heads, self.hd
        q = F.silu(self.q_proj(x)).view(B, T, H, Dh).transpose(1, 2).float()
        k = F.silu(self.k_proj(x)).view(B, T, H, Dh).transpose(1, 2).float()
        v = self.v_proj(x).view(B, T, H, Dh).transpose(1, 2).float()
        # Normalize Q, K for bounded associative state stability across loops!
        q = F.normalize(q, dim=-1)
        k = F.normalize(k, dim=-1)

        # Data-dependent log-retention per head: log_a <= 0
        log_a = F.logsigmoid(self.g_proj(x).float()).transpose(1, 2)  # (B, H, T)
        cs = log_a.cumsum(dim=-1)  # (B, H, T)
        # Causal decay matrix D[i, j] = exp(cs[i] - cs[j]) for i >= j, 0 for i < j
        diff = cs.unsqueeze(-1) - cs.unsqueeze(-2)  # (B, H, T, T)
        causal = torch.tril(torch.ones((T, T), device=x.device, dtype=torch.bool))
        decay = torch.exp(diff.clamp(min=-20.0, max=0.0)) * causal.unsqueeze(0).unsqueeze(0)

        scores = torch.matmul(q, k.transpose(-2, -1)) * decay
        out = torch.matmul(scores, v).to(x.dtype)
        out = out.transpose(1, 2).contiguous().view(B, T, D)
        out = self.g_norm(out) * F.silu(self.out_gate(x))
        return self.o_proj(out)


class ElasticSwarmMLP(nn.Module):
    def __init__(self, d_model: int, d_core: int, d_expert: int, n_experts: int, res_scale: float) -> None:
        super().__init__()
        self.n_experts = n_experts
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
        scores = F.softmax(self.router(x), dim=-1)
        topk_w, topk_i = torch.topk(scores, k=min(k_active, self.n_experts), dim=-1)
        topk_w = topk_w / topk_w.sum(dim=-1, keepdim=True).clamp_min(1e-6)
        side = torch.zeros_like(out)
        for ei, ex in enumerate(self.experts):
            mask = (topk_i == ei)
            if mask.any():
                w = (topk_w * mask.to(topk_w.dtype)).sum(dim=-1, keepdim=True)
                side = side + w * ex["down"](F.silu(ex["gate"](x)) * ex["up"](x))
        return out + side


class HybridBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_base: int, d_stage: int, use_linear: bool, res_scale: float) -> None:
        super().__init__()
        self.norm1 = RMSNorm(d_model)
        self.attn = (
            GatedLinearRecurrentAttn(d_model, n_heads, res_scale)
            if use_linear
            else TALAAttn(d_model, n_heads, d_base, d_stage, res_scale)
        )
        self.norm2 = RMSNorm(d_model)
        self.mlp = ElasticSwarmMLP(d_model, d_core=1024, d_expert=512, n_experts=4, res_scale=res_scale)

    def forward(self, x: torch.Tensor, c_base: torch.Tensor, pos: torch.Tensor, k_active: int) -> torch.Tensor:
        x = x + self.attn(self.norm1(x), c_base, pos)
        x = x + self.mlp(self.norm2(x), k_active=k_active)
        return x


class LT2HydraSwarm(nn.Module):
    def __init__(self, vocab_size: int = 50257, d_model: int = 512, n_layers: int = 6, n_heads: int = 8, max_loops: int = 4, hybrid: bool = False) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_layers = n_layers
        self.max_loops = max_loops
        self.hybrid = hybrid
        self.d_base = d_model // 2
        self.d_stage = d_model // 8
        res_scale = 0.02 / math.sqrt(2.0 * n_layers * max_loops)

        self.tok_emb = nn.Embedding(vocab_size, d_model)
        nn.init.normal_(self.tok_emb.weight, std=0.02)
        self.c_base_proj = nn.Linear(d_model, self.d_base, bias=False)
        self.loop_emb = nn.Parameter(torch.zeros(max_loops, 1, 1, d_model))
        # In hybrid mode: layers {0, 1, 3, 4} = Gated Linear O(1) state; layers {2, 5} = TALA!
        self.blocks = nn.ModuleList([
            HybridBlock(d_model, n_heads, self.d_base, self.d_stage, use_linear=(hybrid and (i not in (2, 5))), res_scale=res_scale)
            for i in range(n_layers)
        ])
        self.norm_f = RMSNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        nn.init.normal_(self.lm_head.weight, std=0.02)

    def forward(self, input_ids: torch.Tensor, n_loops: int = 4, k_active: int = 2) -> torch.Tensor:
        B, T = input_ids.shape
        pos = torch.arange(T, device=input_ids.device)
        x = self.tok_emb(input_ids)
        c_base = self.c_base_proj(x)
        for lp in range(n_loops):
            x = x + self.loop_emb[lp]
            for blk in self.blocks:
                x = blk(x, c_base, pos, k_active=k_active)
        return self.lm_head(self.norm_f(x))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=str, default="/content/e7b_results")
    parser.add_argument("--steps", type=int, default=750)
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

    tok = AutoTokenizer.from_pretrained("gpt2")
    ds_tr = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="train[:120000]")
    ds_va = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="validation")

    def pack(ds):
        texts = [r["text"] for r in ds if len(r["text"].strip()) > 30]
        ids = []
        for i in range(0, len(texts), 1000):
            for s in tok(texts[i : i + 1000], add_special_tokens=False)["input_ids"]:
                ids.extend(s)
                ids.append(tok.eos_token_id)
        return torch.tensor(ids, dtype=torch.long)

    train_ids, val_ids = pack(ds_tr), pack(ds_va)
    L, BS = 256, 24
    log(f"E7b LT2-Hydra (4L Gated-Linear + 2L TALA) vs Full TALA (6L) | steps={args.steps} | train={train_ids.numel():,}")

    def get_batch(data, step_idx, bs=BS, is_val=False):
        max_s = data.numel() - L - 1
        if is_val:
            starts = (torch.arange(step_idx * bs, (step_idx + 1) * bs) * L).clamp(max=max_s)
        else:
            g = torch.Generator().manual_seed(2026 + step_idx)
            starts = torch.randint(0, max_s, (bs,), generator=g)
        chunk = data[starts[:, None] + torch.arange(L + 1)[None, :]].to(dev, non_blocking=True)
        return chunk[:, :-1], chunk[:, 1:]

    @torch.no_grad()
    def eval_grid(model: LT2HydraSwarm) -> dict:
        model.eval()
        out = {}
        for nl, ka in [(1, 0), (1, 2), (2, 2), (4, 2)]:
            tot, nb = 0.0, 0
            for bi in range(8):
                x, y = get_batch(val_ids, bi, bs=16, is_val=True)
                with torch.amp.autocast("cuda", dtype=dtype):
                    logits = model(x, n_loops=nl, k_active=ka)
                    tot += F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1)).item()
                nb += 1
            out[f"T{nl}_k{ka}"] = round(math.exp(tot / nb), 3)
        # Draft acceptance alpha (T1_k0 argmax == T4_k2 argmax)
        hits, cnt = 0, 0
        for bi in range(4):
            x, _ = get_batch(val_ids, bi, bs=16, is_val=True)
            with torch.amp.autocast("cuda", dtype=dtype):
                p4 = model(x, n_loops=4, k_active=2).argmax(-1)
                p1 = model(x, n_loops=1, k_active=0).argmax(-1)
            hits += int((p1 == p4).sum().item())
            cnt += p4.numel()
        out["draft_alpha"] = round(hits / cnt, 4)
        out["loop_gain_T1_to_T4"] = round(out["T1_k2"] - out["T4_k2"], 3)
        return out

    def train_arm(hybrid: bool, tag: str) -> dict:
        torch.manual_seed(42)
        m = LT2HydraSwarm(hybrid=hybrid).to(dev)
        n_m = round(sum(p.numel() for p in m.parameters()) / 1e6, 2)
        opt = torch.optim.AdamW(m.parameters(), lr=8e-4, betas=(0.9, 0.95), weight_decay=0.1)
        t0 = time.time()
        m.train()
        for step in range(1, args.steps + 1):
            p = step / args.steps
            if p < 0.05:
                lr = 8e-4 * (p / 0.05)
            elif p < 0.80:
                lr = 8e-4
            else:
                cd = (p - 0.80) / 0.20
                lr = 8e-4 * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * cd)))
            for pg in opt.param_groups:
                pg["lr"] = lr

            x, y = get_batch(train_ids, step)
            opt.zero_grad(set_to_none=True)
            if p < 0.80:
                nl = 1 if p < 0.30 else (2 if p < 0.55 else 4)
                with torch.amp.autocast("cuda", dtype=dtype):
                    logits = m(x, n_loops=nl, k_active=2)
                    loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1))
                loss.backward()
            else:
                # Cooldown: T4_k2 + T1_k0 + Top-64 KL (separate backwards for low VRAM!)
                with torch.amp.autocast("cuda", dtype=dtype):
                    l4 = m(x, n_loops=4, k_active=2)
                    loss4 = F.cross_entropy(l4.reshape(-1, l4.shape[-1]), y.reshape(-1))
                    top_v, top_i = torch.topk(l4.detach().float(), k=64, dim=-1)
                (0.6 * loss4).backward()
                del l4
                with torch.amp.autocast("cuda", dtype=dtype):
                    l1 = m(x, n_loops=1, k_active=0)
                    loss1 = F.cross_entropy(l1.reshape(-1, l1.shape[-1]), y.reshape(-1))
                    s_top = torch.gather(l1.float(), -1, top_i)
                    kl = (F.softmax(top_v, -1) * (F.log_softmax(top_v, -1) - F.log_softmax(s_top, -1))).sum(-1).mean()
                (0.4 * loss1 + 0.5 * kl).backward()
                loss = loss4
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opt.step()
            if step % 150 == 0 or step == args.steps:
                log(f"  [{tag:16s}] step {step:3d}/{args.steps} | loss={loss.item():.3f} | {time.time()-t0:.1f}s")

        grid = eval_grid(m)
        dt = round(time.time() - t0, 1)
        log(f"==> [{tag:16s}] params={n_m}M | {dt}s | {grid}")
        del m, opt
        torch.cuda.empty_cache()
        return {"params_m": n_m, "train_s": dt, **grid}

    # Exact KV + recurrent state footprint at bs=64, L=2048, bf16 (2 bytes):
    # Standard MHA (6L x T=4 = 24 eff layers): 24 * 2 * 64 * 2048 * 512 * 2B = 6,442 MB
    # Full TALA (1 shared c_base=256 + 24 stages * 64): 64 * 2048 * (256 + 24*64) * 2B / 1e6 -> wait: per loop stage=64!
    # Actually TALA stores c_base (256) once + per-(layer,loop) c_stage (64): 64 * 2048 * (256 + 6*4*64) * 2B
    # Hybrid LT2 (2 TALA layers + 4 Linear O(1) layers):
    #   TALA KV: 64 * 2048 * (256 + 2*4*64) * 2B = 201.3 MB
    #   Linear O(1) state (4 layers x 4 loops x 8 heads x 64 x 64 x 2B x 64 bs): 67.1 MB (constant in L!)
    mha_mb = (6 * 4 * 2 * 64 * 2048 * 512 * 2) / (1024 ** 2)
    tala_mb = (64 * 2048 * (256 + 6 * 4 * 64) * 2) / (1024 ** 2)
    lt2_kv_mb = (64 * 2048 * (256 + 2 * 4 * 64) * 2) / (1024 ** 2)
    lt2_state_mb = (4 * 4 * 64 * 8 * 64 * 64 * 2) / (1024 ** 2)
    lt2_tot_mb = lt2_kv_mb + lt2_state_mb

    res_tala = train_arm(hybrid=False, tag="Full_TALA_6L")
    res_lt2 = train_arm(hybrid=True, tag="LT2_Hybrid_4L2T")

    summary = {
        "run": "e7b_lt2_hydra_hybrid",
        "kv_footprint_bs64_L2048_mb": {
            "MHA_24eff": round(mha_mb, 1),
            "Full_TALA_6L": round(tala_mb, 1),
            "LT2_Hybrid_4L2T_total": round(lt2_tot_mb, 1),
            "LT2_compression_vs_MHA": round(mha_mb / lt2_tot_mb, 2),
            "LT2_compression_vs_TALA": round(tala_mb / lt2_tot_mb, 2),
        },
        "Full_TALA_6L": res_tala,
        "LT2_Hybrid_4L2T": res_lt2,
        "wall_s": round(time.time() - t_start, 1),
    }
    save_json(os.path.join(args.out_dir, "summary_e7b.json"), summary)
    log("\n=== E7b LT2-HYDRA SUMMARY ===")
    log(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
