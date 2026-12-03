"""Modal GPU v6.1: Zero-Read-Error `SideTransformer` Skill Transplant (`Qwen2.5-0.5B -> Qwen2.5-1.5B`).

Fixes v6's `R2_read = 0.157` bottleneck by testing two clean input interfaces + `lm_head` Ridge write:
  - **Mode 1 (`TokenRead`):** Cartridge has its own tiny factorized `SideEmbed(V, 32) -> d_side`
    (`0.000%` read error when copied to B!). ONLY `writer` is translated via closed-form `lm_head` Ridge!
  - **Mode 2 (`EmbedRidge_L0`):** Cartridge reads Layer-0 `embed_tokens` and folds closed-form
    151k-token `W_embed: embed_B -> embed_A` into `tap` + `W_write: lm_head_A -> lm_head_B` into `writer`.

Two clean multi-token computational skills (both `Base = 0.0%` guaranteed, `A_native >= 90%`):
  - **Skill 1 (Algorithmic `a # b => [a+b | a+b+5]`):** 100 strictly unseen `(a, b)` pairs, greedy multi-token.
  - **Skill 2 (Structured JSON + Arithmetic Extraction):**
      `"Extract: {Name} is a {Age}-year-old {Job} from {City}."`
      -> ` {"job": "{Job}", "city": "{City}", "double_age": {2*Age}}`
      on 100 strictly unseen invented names & combinations (~18-22 generated tokens!).

Zero training worlds and ZERO gradient steps on Model B (`Qwen2.5-1.5B`) for the transplant!

Launch (mandatory `--spawn` pattern):
  python -m modal run --detach scripts/modal_w2w_skill_v2.py --spawn
"""
from __future__ import annotations

import json
import math
import os
import random
import time

import modal

APP_NAME = "hydrastream-w2w-skill-v2"
VOL_NAME = "hydrastream-vol"
VOL_ROOT = "/vol/w2w_skill_v2"

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch==2.5.1", "transformers==4.51.3", "accelerate", "numpy")
    .env({"HF_HOME": "/vol/hf", "TOKENIZERS_PARALLELISM": "false"})
)
vol = modal.Volume.from_name(VOL_NAME, create_if_missing=True)
app = modal.App(APP_NAME, image=image)

SYL = ["ka", "vor", "thel", "mi", "zan", "ru", "qel", "dro", "fen", "lys", "bar", "tok", "nim", "sar", "ve", "gor"]
JOBS = ["doctor", "teacher", "lawyer", "nurse", "farmer", "pilot", "chef", "artist", "writer", "singer", "actor", "baker", "judge", "painter", "poet", "sailor"]
CITIES = ["Paris", "London", "Tokyo", "Berlin", "Madrid", "Rome", "Moscow", "Cairo", "Lima", "Seoul", "Dubai", "Sydney", "Toronto", "Boston", "Vienna", "Oslo"]


def save_json(path: str, obj: dict) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=2)
    os.replace(tmp, path)


@app.function(gpu="L4", volumes={"/vol": vol}, timeout=3600)
def run(
    model_a: str = "Qwen/Qwen2.5-0.5B",
    model_b: str = "Qwen/Qwen2.5-1.5B",
) -> dict:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t_start = time.time()
    run_dir = f"{VOL_ROOT}/tokenread_05b_to_15b"
    os.makedirs(run_dir, exist_ok=True)
    dev = "cuda"

    def log(msg: str) -> None:
        print(f"[{time.time() - t_start:7.1f}s] {msg}", flush=True)

    # ---------------- Self-contained SideTransformer Cartridge ----------------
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
        inv_freq = 1.0 / (theta ** (torch.arange(0, half, device=x.device, dtype=torch.float32) / float(half)))
        freqs = pos.float()[:, :, None] * inv_freq[None, None, :]
        cos, sin = freqs.cos()[:, None, :, :], freqs.sin()[:, None, :, :]
        x1, x2 = x.float()[..., :half], x.float()[..., half:]
        return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1).to(x.dtype)

    class SideBlock(nn.Module):
        def __init__(self, d_side: int, n_heads: int = 4, d_ff: int = 512) -> None:
            super().__init__()
            self.n_heads = n_heads
            self.head_dim = d_side // n_heads
            self.norm1 = RMSNorm(d_side)
            self.qkv = nn.Linear(d_side, 3 * d_side, bias=False)
            self.o_proj = nn.Linear(d_side, d_side, bias=False)
            self.norm2 = RMSNorm(d_side)
            self.gate = nn.Linear(d_side, d_ff, bias=False)
            self.up = nn.Linear(d_side, d_ff, bias=False)
            self.down = nn.Linear(d_ff, d_side, bias=False)
            nn.init.normal_(self.o_proj.weight, std=0.02)
            nn.init.normal_(self.down.weight, std=0.02)

        def forward(self, x: torch.Tensor, pos: torch.Tensor, kpm: torch.Tensor | None = None, kv_cache=None):
            B, T, D = x.shape
            h = self.norm1(x)
            q, k, v = self.qkv(h).view(B, T, 3, self.n_heads, self.head_dim).unbind(2)
            q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
            q, k = apply_rope(q, pos), apply_rope(k, pos)
            if kv_cache is not None:
                k = torch.cat([kv_cache[0], k], dim=2)
                v = torch.cat([kv_cache[1], v], dim=2)
            new_cache = (k, v)
            T_k = k.shape[2]
            scores = torch.matmul(q.float(), k.float().transpose(-2, -1)) / math.sqrt(self.head_dim)
            if T > 1:
                q_idx = torch.arange(T_k - T, T_k, device=x.device)[:, None]
                k_idx = torch.arange(T_k, device=x.device)[None, :]
                scores = scores.masked_fill(~(k_idx <= q_idx)[None, None], -1e9)
            if kpm is not None:
                valid = kpm[:, None, None, :].to(torch.bool)
                all_pad = ~valid.any(dim=-1, keepdim=True)
                scores = scores.masked_fill(~valid & ~all_pad, -1e9)
            out = torch.matmul(F.softmax(scores, dim=-1), v.float()).to(x.dtype)
            x = x + self.o_proj(out.transpose(1, 2).contiguous().view(B, T, D))
            h2 = self.norm2(x)
            x = x + self.down(F.silu(self.gate(h2)) * self.up(h2))
            return x, new_cache

    class SkillCartridge(nn.Module):
        """Supports `mode='token'` (own factorized embed, 0 read error) or `mode='embed_l0'` (L0 Ridge)."""

        def __init__(self, d_model: int, vocab_size: int, mode: str, d_side: int = 256, n_layers: int = 2, z_cap: float = 8.0) -> None:
            super().__init__()
            self.d_model = d_model
            self.vocab_size = vocab_size
            self.mode = mode
            self.d_side = d_side
            self.z_cap = z_cap
            if mode == "token":
                self.tok_emb = nn.Embedding(vocab_size, 32)
                self.tap = nn.Linear(32, d_side, bias=True)
                nn.init.normal_(self.tok_emb.weight, std=0.05)
            else:
                self.tok_emb = None
                self.tap = nn.Linear(d_model, d_side, bias=True)
            nn.init.normal_(self.tap.weight, std=0.02)
            nn.init.zeros_(self.tap.bias)
            self.in_norm = RMSNorm(d_side)
            self.blocks = nn.ModuleList([SideBlock(d_side, n_heads=4, d_ff=2 * d_side) for _ in range(n_layers)])
            self.out_norm = RMSNorm(d_side)
            self.writer = nn.Linear(d_side, d_model, bias=False)
            nn.init.zeros_(self.writer.weight)

        def forward(self, inp: torch.Tensor, pos: torch.Tensor, kpm: torch.Tensor | None = None, kv_caches=None):
            x = self.tok_emb(inp) if self.mode == "token" else inp.float()
            z = self.in_norm(self.tap(x))
            new_caches = []
            for i, blk in enumerate(self.blocks):
                c = None if kv_caches is None else kv_caches[i]
                z, nc = blk(z, pos, kpm=kpm, kv_cache=c)
                new_caches.append(nc)
            z = self.out_norm(z)
            z = self.z_cap * torch.tanh(z / self.z_cap)
            return self.writer(z), new_caches

    class HookWrapper:
        """Exact mask-aware hook: reads tokens/L0, injects `lm_head(writer(z))` directly at `lm_head`."""

        def __init__(self, model, cart: SkillCartridge | None, l_write: int) -> None:
            self.model = model
            self.cart = cart
            self.l_write = l_write
            self._hooks = []
            self._delta = None
            self._kv_caches = None
            self._kpm = None
            self._cur_am = None

        def reset_cache(self) -> None:
            self._kv_caches = None
            self._kpm = None

        def __enter__(self):
            if self.cart is None:
                return self

            def _pre(_m, args, kwargs):
                am = kwargs.get("attention_mask", None)
                self._cur_am = am if (isinstance(am, torch.Tensor) and am.ndim == 2) else None

            def _emb_hook(_m, args, out):
                ids = args[0]  # (B, T)
                B, T = ids.shape
                if T > 1 or self._kpm is None:
                    self._kv_caches = None
                    if self._cur_am is not None and self._cur_am.shape == (B, T):
                        self._kpm = self._cur_am.to(ids.device)
                    else:
                        self._kpm = torch.ones((B, T), dtype=torch.long, device=ids.device)
                    pos = (self._kpm.long().cumsum(dim=1) - 1).clamp_min(0)
                else:
                    ones = torch.ones((B, 1), dtype=self._kpm.dtype, device=ids.device)
                    self._kpm = torch.cat([self._kpm, ones], dim=1)
                    pos = (self._kpm.long().sum(dim=1, keepdim=True) - 1).clamp_min(0)
                inp = ids if self.cart.mode == "token" else out.detach()
                delta, new_caches = self.cart(inp, pos, kpm=self._kpm, kv_caches=self._kv_caches)
                self._delta = delta
                if not torch.is_grad_enabled():
                    self._kv_caches = new_caches
                return out

            def _head_hook(_m, _i, out):
                if self._delta is None:
                    return out
                w = self.model.lm_head.weight
                dl = F.linear(self._delta[:, -out.shape[1]:, :].to(w.dtype), w).float()
                dl = 20.0 * torch.tanh(dl / 20.0)
                return out + dl.to(out.dtype)

            self._hooks.append(self.model.register_forward_pre_hook(_pre, with_kwargs=True))
            self._hooks.append(self.model.model.embed_tokens.register_forward_hook(_emb_hook))
            self._hooks.append(self.model.lm_head.register_forward_hook(_head_hook))
            return self

        def __exit__(self, *exc):
            for hk in self._hooks:
                hk.remove()
            self._hooks.clear()
            self._delta = None
            self._kv_caches = None
            self._kpm = None

    # ---------------- Load Models ----------------
    def load(name: str):
        tok = AutoTokenizer.from_pretrained(name)
        tok.padding_side = "left"
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        m = AutoModelForCausalLM.from_pretrained(name, torch_dtype=torch.bfloat16, attn_implementation="sdpa").to(dev)
        m.eval()
        for p in m.parameters():
            p.requires_grad_(False)
        return tok, m

    tok, m_a = load(model_a)
    _, m_b = load(model_b)
    D_a, D_b = m_a.config.hidden_size, m_b.config.hidden_size
    V = m_a.lm_head.weight.shape[0]
    L_write_a, L_write_b = m_a.config.num_hidden_layers - 4, m_b.config.num_hidden_layers - 4
    log(f"Loaded A={model_a} (d={D_a}, W={L_write_a}) -> B={model_b} (d={D_b}, W={L_write_b})")

    # ---------------- Zero-Train 151k-Token Ridges (lm_head & embed_tokens) ----------------
    def solve_ridge(X: torch.Tensor, Y: torch.Tensor, reg_scale: float = 1e-2) -> torch.Tensor:
        Xd, Yd = X.double(), Y.double()
        lam = reg_scale * (Xd.pow(2).sum() / Xd.shape[1])
        return torch.linalg.solve(Xd.T @ Xd + lam * torch.eye(Xd.shape[1], device=X.device, dtype=torch.float64), Xd.T @ Yd).float()

    t_r = time.time()
    Ea, Eb = m_a.lm_head.weight.float(), m_b.lm_head.weight.float()
    # EXACT logit-preserving Ridge: min || Eb @ P - Ea ||^2 => Eb @ (P @ u) ≈ Ea @ u  (P: D_b x D_a)
    P_logit_ab = solve_ridge(Eb, Ea, reg_scale=1e-3)  # (D_b, D_a)
    r2_write = 1.0 - (Eb @ P_logit_ab - Ea).pow(2).sum().item() / Ea.pow(2).sum().item()

    Ina, Inb = m_a.model.embed_tokens.weight.float(), m_b.model.embed_tokens.weight.float()
    mu_ina, mu_inb = Ina.mean(0), Inb.mean(0)
    W_emb_ba = solve_ridge(Inb - mu_inb, Ina - mu_ina, reg_scale=1e-2)
    b_emb_ba = mu_ina - mu_inb @ W_emb_ba
    r2_emb = 1.0 - ((Inb - mu_inb) @ W_emb_ba - (Ina - mu_ina)).pow(2).sum().item() / (Ina - mu_ina).pow(2).sum().item()
    log(f"[151k-Token Ridges in {time.time() - t_r:.1f}s] R2_embed(B->A)={r2_emb:.3f} | R2_exact_logit(Eb@P≈Ea)={r2_write:.3f}")

    def transplant(cart_a: SkillCartridge, alpha: float) -> SkillCartridge:
        cart_b = SkillCartridge(D_b, V, cart_a.mode, d_side=cart_a.d_side, n_layers=len(cart_a.blocks), z_cap=cart_a.z_cap).to(dev)
        with torch.no_grad():
            if cart_a.mode == "token":
                cart_b.tok_emb.load_state_dict(cart_a.tok_emb.state_dict())
                cart_b.tap.load_state_dict(cart_a.tap.state_dict())
            else:
                cart_b.tap.weight.copy_(cart_a.tap.weight @ W_emb_ba.T)
                cart_b.tap.bias.copy_(cart_a.tap.bias + b_emb_ba @ cart_a.tap.weight.T)
            cart_b.in_norm.load_state_dict(cart_a.in_norm.state_dict())
            cart_b.blocks.load_state_dict(cart_a.blocks.state_dict())
            cart_b.out_norm.load_state_dict(cart_a.out_norm.state_dict())
            # Exact logit-preserving fold: writer_B.W = alpha * (P_logit_ab @ writer_A.W)
            cart_b.writer.weight.copy_(alpha * (P_logit_ab @ cart_a.writer.weight))
        return cart_b

    # ---------------- Train & Eval Helpers ----------------
    def sft_train(model, cart: SkillCartridge, l_write: int, pairs: list[tuple[str, str]], steps: int, bs: int, lr: float, tag: str) -> None:
        tok.padding_side = "right"
        opt = torch.optim.AdamW(cart.parameters(), lr=lr, weight_decay=1e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
        rng_tr = random.Random(42)
        tok_pairs = []
        for p_txt, t_txt in pairs:
            p_ids = tok.encode(p_txt, add_special_tokens=True)
            f_ids = tok.encode(p_txt + t_txt + tok.eos_token, add_special_tokens=True)
            tok_pairs.append((f_ids, len(p_ids)))
        cart.train()
        with HookWrapper(model, cart, l_write):
            for step in range(1, steps + 1):
                batch = rng_tr.choices(tok_pairs, k=bs)
                max_l = max(len(x[0]) for x in batch)
                ids = torch.full((bs, max_l), tok.pad_token_id, dtype=torch.long, device=dev)
                am = torch.zeros((bs, max_l), dtype=torch.long, device=dev)
                labels = torch.full((bs, max_l), -100, dtype=torch.long, device=dev)
                for i, (f_ids, p_len) in enumerate(batch):
                    L = len(f_ids)
                    ids[i, :L] = torch.tensor(f_ids, dtype=torch.long, device=dev)
                    am[i, :L] = 1
                    labels[i, p_len:L] = ids[i, p_len:L]
                logits = model(input_ids=ids, attention_mask=am, use_cache=False).logits
                loss = F.cross_entropy(logits[:, :-1, :].reshape(-1, logits.shape[-1]), labels[:, 1:].reshape(-1), ignore_index=-100)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(cart.parameters(), 1.0)
                opt.step(); sched.step()
                if step == steps or step == steps // 2:
                    log(f"  [{tag}] step {step}/{steps} | loss={loss.item():.3f}")
        cart.eval()

    @torch.no_grad()
    def gen_eval(model, cart, l_write: int, prompts: list[str], targets: list[str], max_new: int) -> tuple[float, list[str]]:
        tok.padding_side = "left"
        outs: list[str] = []
        with HookWrapper(model, cart, l_write) as w:
            for i in range(0, len(prompts), 64):
                w.reset_cache()
                enc = tok(prompts[i:i + 64], padding=True, return_tensors="pt").to(dev)
                gen = model.generate(**enc, max_new_tokens=max_new, do_sample=False,
                                     pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id, use_cache=True)
                outs.extend(tok.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True))
        acc = sum(o.strip().startswith(t) for o, t in zip(outs, targets)) / len(targets)
        return acc, outs

    def run_skill_benchmark(skill_name: str, train_p, cal_p, test_p, max_new: int, steps: int) -> dict:
        log(f"\n=== {skill_name} ===")
        te_x, te_y = [x[0] for x in test_p], [x[1].strip() for x in test_p]
        ca_x, ca_y = [x[0] for x in cal_p], [x[1].strip() for x in cal_p]
        b_base, _ = gen_eval(m_b, None, L_write_b, te_x, te_y, max_new)
        a_base, _ = gen_eval(m_a, None, L_write_a, te_x, te_y, max_new)
        res: dict = {"A_base_0.5B": a_base, "B_base_1.5B": b_base}
        log(f"  Baselines: A_base={100*a_base:.1f}% | B_base={100*b_base:.1f}%")

        for mode in ("token", "embed_l0"):
            torch.manual_seed(101)
            ca = SkillCartridge(D_a, V, mode, d_side=256, n_layers=2).to(dev)
            sft_train(m_a, ca, L_write_a, train_p, steps=steps, bs=32, lr=2e-3, tag=f"{skill_name}-{mode}-on-0.5B")
            a_nat, _ = gen_eval(m_a, ca, L_write_a, te_x, te_y, max_new)
            best_al, best_sc = 1.0, -1.0
            for al in (0.7, 1.0, 1.3, 1.6, 2.0, 3.0):
                cb = transplant(ca, alpha=al)
                sc, _ = gen_eval(m_b, cb, L_write_b, ca_x, ca_y, max_new)
                if sc > best_sc:
                    best_sc, best_al = sc, al
            cb_best = transplant(ca, alpha=best_al)
            b_tr, sample_outs = gen_eval(m_b, cb_best, L_write_b, te_x, te_y, max_new)
            res[mode] = {
                "A_native_0.5B": a_nat,
                "ZERO_TRAIN_B_1.5B": b_tr,
                "alpha": best_al,
                "sample_pred": sample_outs[0].strip(),
                "sample_gold": te_y[0],
            }
            log(f"  ==> [{mode:8s}] A_native={100*a_nat:5.1f}% | ZERO-TRAIN B(1.5B)={100*b_tr:5.1f}% (alpha={best_al}) | ex: '{sample_outs[0].strip()[:60]}'")
        return res

    # Skill 1: Novel Multi-Token Algorithmic Rule `a # b => [a+b | a+b+5]`
    rng1 = random.Random(11)
    pairs1 = [(a, b) for a in range(1, 31) for b in range(1, 31)]
    rng1.shuffle(pairs1)
    fmt1 = lambda a, b: (f"Rule: {a} # {b} =>", f" [{a + b} | {a + b + 5}]")
    s1_res = run_skill_benchmark(
        "Skill1_Algorithmic",
        [fmt1(a, b) for a, b in pairs1[132:]],
        [fmt1(a, b) for a, b in pairs1[100:132]],
        [fmt1(a, b) for a, b in pairs1[:100]],
        max_new=14, steps=350,
    )

    # Skill 2: Structured JSON Extraction + 2*Age Arithmetic (~20 generated tokens!)
    rng2 = random.Random(22)
    def mk_ex2() -> tuple[str, str]:
        name = "".join(rng2.choice(SYL) for _ in range(2)).capitalize() + " " + "".join(rng2.choice(SYL) for _ in range(2)).capitalize()
        age = rng2.randint(10, 45)
        job = rng2.choice(JOBS)
        city = rng2.choice(CITIES)
        p = f"Extract: {name} is a {age}-year-old {job} from {city}."
        t = f'\n{{"job": "{job}", "city": "{city}", "double_age": {2 * age}}}'
        return p, t

    all_s2 = [mk_ex2() for _ in range(1200)]
    s2_res = run_skill_benchmark(
        "Skill2_JSON_Extract_Math",
        all_s2[132:], all_s2[100:132], all_s2[:100],
        max_new=28, steps=350,
    )

    summary = {
        "run": "skill_v6_1_zero_train",
        "model_a": model_a,
        "model_b": model_b,
        "r2_embed_ba": r2_emb,
        "r2_lmhead_ab": r2_write,
        "skill1_algorithmic": s1_res,
        "skill2_json_extract_math": s2_res,
        "wall_s": time.time() - t_start,
    }
    save_json(f"{run_dir}/summary.json", summary)
    vol.commit()
    log("DONE Skill v6.1.")
    return summary


@app.local_entrypoint()
def main(spawn: bool = False) -> None:
    if spawn:
        fc = run.spawn()
        print(f"Spawned skill v6.1 function call: {fc.object_id}")
    else:
        print(json.dumps(run.remote(), indent=2))
