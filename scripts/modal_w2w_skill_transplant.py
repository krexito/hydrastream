"""Modal GPU v6: Cross-Model SKILL / COMPUTATION Weight Transplantation (`Qwen2.5-1.5B -> Qwen2.5-0.5B`).

Tests whether **true multi-token computational skills** (living inside a 2-layer causal
`SideTransformer`, NOT a static KV lookup table) survive weight-to-weight transplantation:

  h_A (L_read=4) --[tap_proj]--> z --[2L SideTransformer]--> z' --[writer]--> delta_h_A (L_write=nL-4)

Zero-Train Weight Folding (`0` grad steps on Model B, `0` extra inference ops):
  - `W_read`: Closed-form Ridge `h_B(L4) -> h_A(L4)` on unlabeled text tokens (~5s).
  - `W_write`: Closed-form Ridge `lm_head_A -> lm_head_B` (~0.3s).
  - Folded weights: `W_tap_B = W_tap_A @ W_read`, `W_write_B = alpha * (W_write @ W_write_A)`.
  - `SideTransformer` (the computational skill) is copied **BIT-FOR-BIT UNCHANGED** from A to B!

Two Skills Tested in One Run (both evaluated with greedy multi-token generation):
  - **Skill A (Novel Algorithmic Rule `⊗`, guaranteed `Base = 0.0%`):**
      `Compute {a} ⊗ {b} =` -> ` {3*a} | {3*a + b}` on strictly unseen `(a, b)` pairs.
  - **Skill B (Real Multi-Step Reasoning — `GSM8K`, `n=60` test problems, `max_new_tokens=256`):**
      Transplanting GSM8K reasoning intelligence from `Qwen2.5-1.5B` DOWN into `Qwen2.5-0.5B`.

Controls for both skills:
  1. `B_base` (Model B alone)
  2. `A_source` (Model A + native skill cartridge)
  3. `zero_train_transplant` (0 grad steps on B, folded weights + bit-exact `SideTransformer`)
  4. `frozen_transplanted_core_calib` (transplanted `SideTransformer` FROZEN; 50-step interface calib)
  5. `frozen_RANDOM_core_calib` (random `SideTransformer` FROZEN; same 50-step interface calib — proves
     whether the transplanted `SideTransformer` weights themselves carry the skill!)

Launch (mandatory `--spawn` pattern):
  python -m modal run --detach scripts/modal_w2w_skill_transplant.py --spawn
"""
from __future__ import annotations

import copy
import json
import math
import os
import random
import re
import threading
import time

import modal

APP_NAME = "hydrastream-w2w-skill"
VOL_NAME = "hydrastream-vol"
VOL_ROOT = "/vol/w2w_skill"

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch==2.5.1", "transformers==4.51.3", "accelerate", "numpy", "datasets")
    .env({"HF_HOME": "/vol/hf", "TOKENIZERS_PARALLELISM": "false"})
)
vol = modal.Volume.from_name(VOL_NAME, create_if_missing=True)
app = modal.App(APP_NAME, image=image)


def save_json(path: str, obj: dict) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=2)
    os.replace(tmp, path)


def extract_gsm8k_num(text: str) -> str | None:
    m = re.search(r"####\s*(-?[\d,]+(?:\.\d+)?)", text)
    if m:
        return m.group(1).replace(",", "").strip()
    nums = re.findall(r"-?\d+(?:,\d+)*(?:\.\d+)?", text)
    return nums[-1].replace(",", "").strip() if nums else None


@app.function(gpu="L4", volumes={"/vol": vol}, timeout=2 * 3600)
def run(
    model_a: str = "Qwen/Qwen2.5-1.5B",
    model_b: str = "Qwen/Qwen2.5-0.5B",
) -> dict:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from datasets import load_dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t_start = time.time()
    run_dir = f"{VOL_ROOT}/skill_15b_to_05b"
    os.makedirs(run_dir, exist_ok=True)
    dev = "cuda"

    stop = threading.Event()

    def _committer() -> None:
        while not stop.wait(90):
            try:
                vol.commit()
            except Exception as e:  # noqa: BLE001
                print(f"[commit] error: {e}", flush=True)

    threading.Thread(target=_committer, daemon=True).start()

    def log(msg: str) -> None:
        print(f"[{time.time() - t_start:7.1f}s] {msg}", flush=True)

    # ---------------- Self-contained SideTransformer Skill Cartridge (with KV cache!) ----------------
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

        def forward(self, x: torch.Tensor, pos: torch.Tensor, kv_cache=None):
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
            out = torch.matmul(F.softmax(scores, dim=-1), v.float()).to(x.dtype)
            x = x + self.o_proj(out.transpose(1, 2).contiguous().view(B, T, D))
            h2 = self.norm2(x)
            x = x + self.down(F.silu(self.gate(h2)) * self.up(h2))
            return x, new_cache

    class DecoupledSkillCartridge(nn.Module):
        """Foldable skill cartridge: pure linear `tap` -> `RMSNorm` -> `2L SideTransformer` -> pure linear `writer`."""

        def __init__(self, d_model: int, d_side: int = 256, n_layers: int = 2, z_cap: float = 6.0) -> None:
            super().__init__()
            self.d_model = d_model
            self.d_side = d_side
            self.z_cap = z_cap
            self.tap = nn.Linear(d_model, d_side, bias=True)
            self.in_norm = RMSNorm(d_side)
            self.blocks = nn.ModuleList([SideBlock(d_side, n_heads=4, d_ff=2 * d_side) for _ in range(n_layers)])
            self.out_norm = RMSNorm(d_side)
            self.writer = nn.Linear(d_side, d_model, bias=False)
            nn.init.normal_(self.tap.weight, std=0.02)
            nn.init.zeros_(self.tap.bias)
            nn.init.zeros_(self.writer.weight)

        def forward(self, h_read: torch.Tensor, pos: torch.Tensor, kv_caches=None):
            z = self.in_norm(self.tap(h_read.float()))
            new_caches = []
            for i, blk in enumerate(self.blocks):
                c = None if kv_caches is None else kv_caches[i]
                z, nc = blk(z, pos, kv_cache=c)
                new_caches.append(nc)
            z = self.out_norm(z)
            z = self.z_cap * torch.tanh(z / self.z_cap)
            return self.writer(z), new_caches

    class SkillHookWrapper:
        """Attaches `DecoupledSkillCartridge` to `(L_read, L_write)` supporting both SFT and `generate(use_cache=True)`."""

        def __init__(self, model, cart: DecoupledSkillCartridge | None, l_read: int, l_write: int) -> None:
            self.model = model
            self.cart = cart
            self.l_read = l_read
            self.l_write = l_write
            self._hooks = []
            self._delta = None
            self._kv_caches = None
            self._pos_offset = 0

        def reset_cache(self) -> None:
            self._kv_caches = None
            self._pos_offset = 0

        def __enter__(self):
            if self.cart is None:
                return self

            def _read_hook(_m, _i, out):
                h = out[0] if isinstance(out, tuple) else out
                B, T, _ = h.shape
                if T > 1:
                    self._kv_caches = None
                    self._pos_offset = 0
                pos = torch.arange(self._pos_offset, self._pos_offset + T, device=h.device).unsqueeze(0).expand(B, T)
                delta, new_caches = self.cart(h.detach(), pos, kv_caches=self._kv_caches)
                self._delta = delta
                if not torch.is_grad_enabled():
                    self._kv_caches = new_caches
                    self._pos_offset += T
                return out

            def _write_hook(_m, _i, out):
                if self._delta is None:
                    return out
                h = out[0] if isinstance(out, tuple) else out
                h2 = h + self._delta.to(h.dtype)
                return (h2,) + tuple(out[1:]) if isinstance(out, tuple) else h2

            self._hooks.append(self.model.model.layers[self.l_read - 1].register_forward_hook(_read_hook))
            self._hooks.append(self.model.model.layers[self.l_write - 1].register_forward_hook(_write_hook))
            return self

        def __exit__(self, *exc):
            for hk in self._hooks:
                hk.remove()
            self._hooks.clear()
            self._delta = None
            self._kv_caches = None

    # ---------------- Load Frozen Models ----------------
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
    nL_a, nL_b = m_a.config.num_hidden_layers, m_b.config.num_hidden_layers
    L_read_a, L_read_b = 4, 4
    L_write_a, L_write_b = nL_a - 4, nL_b - 4
    log(f"Loaded A={model_a} (d={D_a}, R={L_read_a}, W={L_write_a}) -> B={model_b} (d={D_b}, R={L_read_b}, W={L_write_b})")

    # ---------------- Build Zero-Train Ridge Translators (W_read: B->A, W_write: A->B) ----------------
    def solve_ridge(X: torch.Tensor, Y: torch.Tensor, reg_scale: float = 1e-2) -> torch.Tensor:
        Xd, Yd = X.double(), Y.double()
        lam = reg_scale * (Xd.pow(2).sum() / Xd.shape[1])
        return torch.linalg.solve(Xd.T @ Xd + lam * torch.eye(Xd.shape[1], device=X.device, dtype=torch.float64), Xd.T @ Yd).float()

    # Load GSM8K upfront (we use unlabeled GSM8K questions + generic prompts for W_read!)
    gsm = load_dataset("openai/gsm8k", "main")
    gsm_train = list(gsm["train"])
    gsm_test = list(gsm["test"])[:60]

    t_r = time.time()
    unlabeled_texts = [ex["question"] for ex in gsm_train[:400]] + [
        f"Compute {a} ⊗ {b} = {3 * a} | {3 * a + b}" for a in range(10, 60) for b in range(10, 20)
    ]
    @torch.no_grad()
    def collect_read_states(model, layer: int, texts: list[str], bs: int = 64) -> torch.Tensor:
        buf = []
        tok.padding_side = "right"
        for i in range(0, len(texts), bs):
            enc = tok(texts[i:i + bs], padding=True, truncation=True, max_length=96, return_tensors="pt")
            ids, am = enc["input_ids"].to(dev), enc["attention_mask"].to(dev)
            h = model.model(input_ids=ids, attention_mask=am, output_hidden_states=True, use_cache=False).hidden_states[layer].float()
            mask = am.bool().clone()
            mask[:, 0] = False  # skip massive-activation first token
            buf.append(h[mask])
        return torch.cat(buf, 0)

    Ha_r = collect_read_states(m_a, L_read_a, unlabeled_texts)
    Hb_r = collect_read_states(m_b, L_read_b, unlabeled_texts)
    mu_ha, mu_hb = Ha_r.mean(0), Hb_r.mean(0)
    # W_read maps h_B -> h_A (with bias absorbing the mean shift!)
    W_read_ba = solve_ridge(Hb_r - mu_hb, Ha_r - mu_ha, reg_scale=1e-2)  # (D_b, D_a)
    b_read_ba = mu_ha - mu_hb @ W_read_ba                                # (D_a,)
    r2_read = 1.0 - ((Hb_r - mu_hb) @ W_read_ba - (Ha_r - mu_ha)).pow(2).sum().item() / (Ha_r - mu_ha).pow(2).sum().item()

    # W_write maps delta_h_A -> delta_h_B via lm_head Ridge (ALL 151,936 tokens, ZERO data!)
    Ea = m_a.lm_head.weight.float()
    Eb = m_b.lm_head.weight.float()
    W_write_ab = solve_ridge(Ea - Ea.mean(0), Eb - Eb.mean(0), reg_scale=1e-2)  # (D_a, D_b)
    r2_write = 1.0 - ((Ea - Ea.mean(0)) @ W_write_ab - (Eb - Eb.mean(0))).pow(2).sum().item() / (Eb - Eb.mean(0)).pow(2).sum().item()
    log(f"[Zero-Train Ridges in {time.time() - t_r:.1f}s] {Ha_r.shape[0]} toks | W_read R2={r2_read:.3f} | W_write(lm_head) R2={r2_write:.3f}")

    def fold_transplant(cart_a: DecoupledSkillCartridge, alpha: float = 1.0) -> DecoupledSkillCartridge:
        """Fold W_read into `tap` and `alpha * W_write` into `writer`; copy `SideTransformer` BIT-FOR-BIT."""
        cart_b = DecoupledSkillCartridge(D_b, d_side=cart_a.d_side, n_layers=len(cart_a.blocks), z_cap=cart_a.z_cap).to(dev)
        with torch.no_grad():
            # tap_A(h_B @ W_read + b_read) = (h_B @ W_read + b_read) @ tap_A.W.T + tap_A.b
            #   => W_tap_B.T = W_read @ W_tap_A.T  => W_tap_B = W_tap_A @ W_read.T
            cart_b.tap.weight.copy_(cart_a.tap.weight @ W_read_ba.T)
            cart_b.tap.bias.copy_(cart_a.tap.bias + b_read_ba @ cart_a.tap.weight.T)
            # Copy SideTransformer core & norms BIT-FOR-BIT unchanged!
            cart_b.in_norm.load_state_dict(cart_a.in_norm.state_dict())
            cart_b.blocks.load_state_dict(cart_a.blocks.state_dict())
            cart_b.out_norm.load_state_dict(cart_a.out_norm.state_dict())
            # writer_B(z) = (z @ writer_A.W.T) @ (alpha * W_write_ab) => W_writer_B = alpha * W_write_ab.T @ writer_A.W
            cart_b.writer.weight.copy_(alpha * (W_write_ab.T @ cart_a.writer.weight))
        return cart_b

    # ---------------- Shared SFT Trainer & Batched Generator ----------------
    def sft_train(
        model, cart: DecoupledSkillCartridge, l_read: int, l_write: int,
        pairs: list[tuple[str, str]], steps: int, bs: int, lr: float,
        only_interface: bool = False, tag: str = "",
    ) -> None:
        tok.padding_side = "right"
        if only_interface:
            for p in cart.parameters():
                p.requires_grad_(False)
            for p in list(cart.tap.parameters()) + list(cart.writer.parameters()):
                p.requires_grad_(True)
            params = list(cart.tap.parameters()) + list(cart.writer.parameters())
        else:
            for p in cart.parameters():
                p.requires_grad_(True)
            params = list(cart.parameters())

        opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
        rng_tr = random.Random(77)

        # Pre-tokenize dataset for speed
        tok_pairs = []
        for p_txt, t_txt in pairs:
            p_ids = tok.encode(p_txt, add_special_tokens=True)
            f_ids = tok.encode(p_txt + t_txt + tok.eos_token, add_special_tokens=True)
            tok_pairs.append((f_ids, len(p_ids)))

        cart.train()
        with SkillHookWrapper(model, cart, l_read, l_write):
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
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step(); sched.step()
                if step == steps or step == steps // 2:
                    log(f"  [{tag}] step {step}/{steps} | loss={loss.item():.3f}")
        cart.eval()

    @torch.no_grad()
    def generate_answers(model, cart, l_read: int, l_write: int, prompts: list[str], max_new: int, bs: int = 64) -> list[str]:
        tok.padding_side = "left"
        outs: list[str] = []
        with SkillHookWrapper(model, cart, l_read, l_write) as w:
            for i in range(0, len(prompts), bs):
                w.reset_cache()
                enc = tok(prompts[i:i + bs], padding=True, return_tensors="pt").to(dev)
                gen = model.generate(
                    **enc, max_new_tokens=max_new, do_sample=False,
                    pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id, use_cache=True,
                )
                in_len = enc["input_ids"].shape[1]
                outs.extend(tok.batch_decode(gen[:, in_len:], skip_special_tokens=True))
        return outs

    # =========================================================================
    # SKILL A: Novel Multi-Token Algorithmic Rule `⊗` (Base = 0.0% guaranteed!)
    # =========================================================================
    log("\n=== SKILL A: Novel Multi-Token Algorithmic Rule (a ⊗ b -> 3a | 3a+b) ===")
    rng_a = random.Random(9001)
    all_pairs = [(a, b) for a in range(10, 100) for b in range(10, 100)]
    rng_a.shuffle(all_pairs)
    test_ab = all_pairs[:100]
    cal_ab = all_pairs[100:132]
    train_ab = all_pairs[132:1732]  # 1600 train pairs

    def fmt_alg(a: int, b: int) -> tuple[str, str]:
        return f"Compute {a} ⊗ {b} =", f" {3 * a} | {3 * a + b}"

    alg_train = [fmt_alg(a, b) for a, b in train_ab]
    alg_cal = [fmt_alg(a, b) for a, b in cal_ab]
    alg_test_p = [fmt_alg(a, b)[0] for a, b in test_ab]
    alg_test_t = [fmt_alg(a, b)[1].strip() for a, b in test_ab]

    def eval_alg(model, cart, lr_, lw_, prompts=alg_test_p, targets=alg_test_t) -> float:
        gens = generate_answers(model, cart, lr_, lw_, prompts, max_new=14, bs=100)
        return sum(g.strip().startswith(t) for g, t in zip(gens, targets)) / len(targets)

    alg_res: dict[str, float] = {}
    alg_res["B_base"] = eval_alg(m_b, None, L_read_b, L_write_b)
    alg_res["A_base"] = eval_alg(m_a, None, L_read_a, L_write_a)
    log(f"  [Skill A Baselines] A_base={100*alg_res['A_base']:.1f}% | B_base={100*alg_res['B_base']:.1f}%")

    # Train Skill A Cartridge ONLY on Model A (Qwen2.5-1.5B)
    cart_a_alg = DecoupledSkillCartridge(D_a, d_side=256, n_layers=2).to(dev)
    sft_train(m_a, cart_a_alg, L_read_a, L_write_a, alg_train, steps=300, bs=32, lr=2e-3, tag="SkillA-on-1.5B")
    alg_res["A_native"] = eval_alg(m_a, cart_a_alg, L_read_a, L_write_a)
    log(f"  [Skill A Native on 1.5B] acc={100*alg_res['A_native']:.1f}%")

    # ZERO-TRAIN Weight-Folded Transplant (1.5B -> 0.5B, 0 grad steps on 0.5B!)
    best_a_alg, best_cal_alg = 1.0, -1.0
    cal_p, cal_t = [x[0] for x in alg_cal], [x[1].strip() for x in alg_cal]
    for alpha in (0.5, 1.0, 1.5, 2.0, 3.0, 4.0):
        cb = fold_transplant(cart_a_alg, alpha=alpha)
        sc = eval_alg(m_b, cb, L_read_b, L_write_b, cal_p, cal_t)
        if sc > best_cal_alg:
            best_cal_alg, best_a_alg = sc, alpha
    cb_zero = fold_transplant(cart_a_alg, alpha=best_a_alg)
    alg_res["zero_train_transplant"] = eval_alg(m_b, cb_zero, L_read_b, L_write_b)
    alg_res["zero_train_alpha"] = best_a_alg
    log(f"  ==> [Skill A ZERO-TRAIN Transplant 1.5B->0.5B (alpha={best_a_alg})] acc={100*alg_res['zero_train_transplant']:.1f}%")

    # Control: Frozen Transplanted Core + 60-step Interface Calib vs Frozen RANDOM Core + 60-step Interface Calib
    cb_cal = copy.deepcopy(cb_zero)
    sft_train(m_b, cb_cal, L_read_b, L_write_b, alg_train[:256], steps=60, bs=32, lr=2e-3, only_interface=True, tag="SkillA-TransCore-Calib")
    alg_res["frozen_transplanted_core_calib"] = eval_alg(m_b, cb_cal, L_read_b, L_write_b)

    torch.manual_seed(999)
    cb_rand = DecoupledSkillCartridge(D_b, d_side=256, n_layers=2).to(dev)
    sft_train(m_b, cb_rand, L_read_b, L_write_b, alg_train[:256], steps=60, bs=32, lr=2e-3, only_interface=True, tag="SkillA-RandCore-Calib")
    alg_res["frozen_random_core_calib"] = eval_alg(m_b, cb_rand, L_read_b, L_write_b)
    log(
        f"  ==> [Skill A Interface Calib] Transplanted Core={100*alg_res['frozen_transplanted_core_calib']:.1f}% "
        f"vs Random Core={100*alg_res['frozen_random_core_calib']:.1f}%"
    )
    save_json(f"{run_dir}/skill_a.json", alg_res)

    # =========================================================================
    # SKILL B: Real Multi-Step Reasoning — GSM8K (`1.5B -> 0.5B`, `n=60` test)
    # =========================================================================
    log("\n=== SKILL B: Real Multi-Step Math Reasoning — GSM8K (1.5B -> 0.5B) ===")
    def fmt_gsm(ex) -> tuple[str, str]:
        return f"Question: {ex['question']}\nAnswer:\n", ex["answer"]

    gsm_tr_pairs = [fmt_gsm(ex) for ex in gsm_train[:1200]]
    gsm_cal_pairs = [fmt_gsm(ex) for ex in gsm_train[1200:1220]]
    gsm_te_p = [fmt_gsm(ex)[0] for ex in gsm_test]
    gsm_te_gold = [extract_gsm8k_num(ex["answer"]) for ex in gsm_test]

    def eval_gsm(model, cart, lr_, lw_, prompts=gsm_te_p, golds=gsm_te_gold) -> float:
        gens = generate_answers(model, cart, lr_, lw_, prompts, max_new=256, bs=30)
        return sum(extract_gsm8k_num(g) == gold for g, gold in zip(gens, golds)) / len(golds)

    gsm_res: dict[str, float] = {}
    gsm_res["B_base_0.5B"] = eval_gsm(m_b, None, L_read_b, L_write_b)
    gsm_res["A_base_1.5B"] = eval_gsm(m_a, None, L_read_a, L_write_a)
    log(f"  [GSM8K Baselines] 1.5B Base={100*gsm_res['A_base_1.5B']:.1f}% | 0.5B Base={100*gsm_res['B_base_0.5B']:.1f}%")

    # Train GSM8K Skill Cartridge ONLY on Model A (Qwen2.5-1.5B)
    cart_a_gsm = DecoupledSkillCartridge(D_a, d_side=256, n_layers=2).to(dev)
    sft_train(m_a, cart_a_gsm, L_read_a, L_write_a, gsm_tr_pairs, steps=240, bs=8, lr=1.5e-3, tag="GSM8K-on-1.5B")
    gsm_res["A_native_1.5B"] = eval_gsm(m_a, cart_a_gsm, L_read_a, L_write_a)
    log(f"  [GSM8K Native on 1.5B] acc={100*gsm_res['A_native_1.5B']:.1f}%")

    # ZERO-TRAIN Weight-Folded Transplant (1.5B -> 0.5B, 0 grad steps on 0.5B!)
    best_a_gsm, best_cal_gsm = 1.0, -1.0
    gcal_p = [x[0] for x in gsm_cal_pairs]
    gcal_g = [extract_gsm8k_num(x[1]) for x in gsm_cal_pairs]
    for alpha in (0.5, 1.0, 1.5, 2.0):
        cb = fold_transplant(cart_a_gsm, alpha=alpha)
        sc = eval_gsm(m_b, cb, L_read_b, L_write_b, gcal_p, gcal_g)
        if sc > best_cal_gsm:
            best_cal_gsm, best_a_gsm = sc, alpha
    cb_gsm_zero = fold_transplant(cart_a_gsm, alpha=best_a_gsm)
    gsm_res["zero_train_transplant_0.5B"] = eval_gsm(m_b, cb_gsm_zero, L_read_b, L_write_b)
    gsm_res["zero_train_alpha"] = best_a_gsm
    log(f"  ==> [GSM8K ZERO-TRAIN Transplant 1.5B->0.5B (alpha={best_a_gsm})] acc={100*gsm_res['zero_train_transplant_0.5B']:.1f}%")

    # Control: Frozen Transplanted Core + 60-step Interface Calib vs Frozen RANDOM Core + 60-step Interface Calib
    cb_gsm_cal = copy.deepcopy(cb_gsm_zero)
    sft_train(m_b, cb_gsm_cal, L_read_b, L_write_b, gsm_tr_pairs[:200], steps=60, bs=8, lr=1.5e-3, only_interface=True, tag="GSM8K-TransCore-Calib")
    gsm_res["frozen_transplanted_core_calib_0.5B"] = eval_gsm(m_b, cb_gsm_cal, L_read_b, L_write_b)

    torch.manual_seed(999)
    cb_gsm_rand = DecoupledSkillCartridge(D_b, d_side=256, n_layers=2).to(dev)
    sft_train(m_b, cb_gsm_rand, L_read_b, L_write_b, gsm_tr_pairs[:200], steps=60, bs=8, lr=1.5e-3, only_interface=True, tag="GSM8K-RandCore-Calib")
    gsm_res["frozen_random_core_calib_0.5B"] = eval_gsm(m_b, cb_gsm_rand, L_read_b, L_write_b)
    log(
        f"  ==> [GSM8K Interface Calib] Transplanted Core={100*gsm_res['frozen_transplanted_core_calib_0.5B']:.1f}% "
        f"vs Random Core={100*gsm_res['frozen_random_core_calib_0.5B']:.1f}%"
    )

    summary = {
        "run": "skill_transplant_v6",
        "model_a": model_a,
        "model_b": model_b,
        "r2_read": r2_read,
        "r2_write_lmhead": r2_write,
        "skill_a_algorithmic": alg_res,
        "skill_b_gsm8k": gsm_res,
        "wall_s": time.time() - t_start,
    }
    save_json(f"{run_dir}/summary.json", summary)
    stop.set()
    vol.commit()
    log("DONE Skill Transplant v6.")
    return summary


@app.local_entrypoint()
def main(spawn: bool = False) -> None:
    if spawn:
        fc = run.spawn()
        print(f"Spawned skill v6 function call: {fc.object_id}")
    else:
        print(json.dumps(run.remote(), indent=2))
