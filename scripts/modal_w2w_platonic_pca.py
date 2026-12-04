"""Modal GPU v11: Platonic PCA Bottleneck for Zero-Train Nonlinear & Linear Skill Transfer.

Hypothesis:
  In v7, isotropic Gaussian noise (`sigma=0.35`) failed to rescue nonlinear `SideBlocks` (`33.3%`
  vs `35.8%` clean vs `40.8%` linear) because `R_read`'s 20% error (`R^2 = 0.80`) is concentrated
  in Model A's low-variance tail singular directions.
  Constraining the cartridge to read ONLY from Model A's **Top-K Principal Components (`K=128`)**
  (the shared Platonic semantic core) should push `R^2_read` well above `0.80`, reducing distortion
  entering the nonlinear `SideBlocks` and improving zero-train transfer on `Qwen2.5-1.5B -> 0.5B`.

Evaluated on `n=120` held-out GSM8K (greedy 1x, `acc_lenient`, McNemar paired `p`-value):
  - First prints the full `R^2_read` curve across `K in {32, 64, 128, 256, 512, full}`.
  - `B_base` (`0.5B` base)
  - `B_Linear_Full`           (no PCA bottleneck, baseline reproducing ~40.8%)
  - `B_Linear_PCA128`         (rank-128 linear reading ONLY Top-128 Platonic PCs)
  - `B_PureNL_PCA128`         (ZERO linear bypass `blocks(z0) - z0`, reading ONLY Top-128 PCs)
  - `B_PureNL_PCA128_RANDOM`  (exact same sockets as above, `blocks` reset -> true null!)
  - `B_Full_PCA128`           (Linear + `2L SideBlocks` reading ONLY Top-128 PCs)

Launch (mandatory `--spawn` pattern):
  python -m modal run --detach scripts/modal_w2w_platonic_pca.py --spawn
"""
from __future__ import annotations

import json
import math
import os
import re
import threading
import time

import modal

APP_NAME = "hydrastream-w2w-platonic-pca"
VOL_NAME = "hydrastream-vol"
VOL_ROOT = "/vol/w2w_platonic_pca"

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch==2.5.1", "transformers==4.51.3", "accelerate", "datasets", "numpy")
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


def extract_num(text: str) -> str | None:
    m = re.search(r"####\s*([-+]?[\d,]+(?:\.\d+)?)", text)
    if m:
        return m.group(1).replace(",", "").strip()
    nums = re.findall(r"[-+]?\d[\d,]*(?:\.\d+)?", text)
    return nums[-1].replace(",", "").strip() if nums else None


def mcnemar_exact(a: list[bool], b: list[bool]) -> dict[str, float | int]:
    w = sum(1 for x, y in zip(a, b) if x and not y)
    l = sum(1 for x, y in zip(a, b) if y and not x)
    n = w + l
    if n == 0:
        return {"w": 0, "l": 0, "p": 1.0}
    k = min(w, l)
    p = min(1.0, 2.0 * sum(math.comb(n, i) * (0.5 ** n) for i in range(k + 1)))
    return {"w": w, "l": l, "p": round(p, 5)}


@app.function(gpu="L4", volumes={"/vol": vol}, timeout=2 * 3600)
def run(
    model_a: str = "Qwen/Qwen2.5-1.5B",
    model_b: str = "Qwen/Qwen2.5-0.5B",
    pca_k: int = 128,
) -> dict:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from datasets import load_dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t_start = time.time()
    run_dir = f"{VOL_ROOT}/pca{pca_k}_15b_to_05b"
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

    class SideBlock(nn.Module):
        def __init__(self, d_side: int = 128, n_heads: int = 4, d_ff: int = 256) -> None:
            super().__init__()
            self.n_heads = n_heads
            self.hd = d_side // n_heads
            self.norm1 = RMSNorm(d_side)
            self.qkv = nn.Linear(d_side, 3 * d_side, bias=False)
            self.o_proj = nn.Linear(d_side, d_side, bias=False)
            self.norm2 = RMSNorm(d_side)
            self.gate = nn.Linear(d_side, d_ff, bias=False)
            self.up = nn.Linear(d_side, d_ff, bias=False)
            self.down = nn.Linear(d_ff, d_side, bias=False)
            nn.init.normal_(self.o_proj.weight, std=0.05)
            nn.init.normal_(self.down.weight, std=0.05)

        def forward(self, x: torch.Tensor, pos_ids: torch.Tensor, kpm: torch.Tensor | None = None, kv_cache=None):
            B, Tq, D = x.shape
            h = self.norm1(x)
            q, k, v = self.qkv(h).view(B, Tq, 3, self.n_heads, self.hd).unbind(2)
            q, k, v = apply_rope(q.transpose(1, 2), pos_ids), apply_rope(k.transpose(1, 2), pos_ids), v.transpose(1, 2)
            if kv_cache is not None:
                k = torch.cat([kv_cache[0], k], dim=2)
                v = torch.cat([kv_cache[1], v], dim=2)
            new_cache = (k, v)
            Tk = k.shape[2]
            past = Tk - Tq
            scores = torch.matmul(q.float(), k.float().transpose(-2, -1)) / math.sqrt(self.hd)
            if Tq > 1:
                qi = torch.arange(past, Tk, device=x.device)[:, None]
                ki = torch.arange(Tk, device=x.device)[None, :]
                scores = scores.masked_fill(~(ki <= qi)[None, None, :, :], -1e9)
            if kpm is not None:
                valid = kpm[:, None, None, :].to(torch.bool)
                scores = scores.masked_fill(~valid & valid.any(-1, keepdim=True), -1e9)
            out = torch.matmul(F.softmax(scores, dim=-1), v.float()).to(x.dtype)
            x = x + self.o_proj(out.transpose(1, 2).contiguous().view(B, Tq, D))
            h2 = self.norm2(x)
            x = x + self.down(F.silu(self.gate(h2)) * self.up(h2))
            return x, new_cache

    class PlatonicCartridge(nn.Module):
        """Cartridge with optional frozen input subspace projection `P_in: (d_model, d_in)` (Top-K PCA!).

        Modes:
          - `arch="linear"`:  pure linear `out_proj(tap_proj(x_in))`
          - `arch="pure_nl"`: zero-bypass nonlinear `out_proj(side_norm(blocks(z0) - z0))`
          - `arch="full"`:    residual nonlinear `out_proj(side_norm(blocks(z0)))`
        """

        def __init__(
            self,
            d_model: int,
            d_in: int,
            arch: str = "pure_nl",
            d_side: int = 128,
            n_layers: int = 2,
            z_cap: float = 3.5,
            logit_cap: float = 12.0,
            mu_in: torch.Tensor | None = None,
            P_in: torch.Tensor | None = None,
        ) -> None:
            super().__init__()
            self.d_model, self.d_in, self.arch = d_model, d_in, arch
            self.d_side, self.z_cap, self.logit_cap = d_side, z_cap, logit_cap
            self.register_buffer("mu_in", torch.zeros(d_model) if mu_in is None else mu_in.clone())
            self.register_buffer("P_in", torch.eye(d_model, d_in) if P_in is None else P_in.clone())

            self.tap_proj = nn.Linear(d_in, d_side, bias=False)
            self.blocks = nn.ModuleList([SideBlock(d_side, 4, 2 * d_side) for _ in range(n_layers)]) if arch != "linear" else nn.ModuleList()
            self.side_norm = RMSNorm(d_side) if arch != "linear" else nn.Identity()
            self.out_proj = nn.Linear(d_side, d_model, bias=False)
            nn.init.normal_(self.tap_proj.weight, std=0.05)
            nn.init.zeros_(self.out_proj.weight)

        @staticmethod
        def rms_norm_unit(h: torch.Tensor) -> torch.Tensor:
            xf = h.float()
            return xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + 1e-6)

        def forward_side(self, h_read: torch.Tensor, pos_ids: torch.Tensor, kpm: torch.Tensor | None = None, caches=None):
            x_in = (self.rms_norm_unit(h_read) - self.mu_in) @ self.P_in  # (B, T, d_in)
            z0 = self.tap_proj(x_in)
            if self.arch == "linear":
                return z0, caches
            z = z0
            new_caches = []
            for i, blk in enumerate(self.blocks):
                c_in = None if caches is None else caches[i]
                z, c_out = blk(z, pos_ids=pos_ids, kpm=kpm, kv_cache=c_in)
                new_caches.append(c_out)
            if self.arch == "pure_nl":
                z = z - z0
            z = self.side_norm(z)
            return self.z_cap * torch.tanh(z / self.z_cap), new_caches

    class CartridgeHook:
        def __init__(self, model, cart: PlatonicCartridge | None, l_read: int) -> None:
            self.model, self.cart, self.l_read = model, cart, l_read
            self._hooks = []
            self._z = None
            self._caches = None
            self._kpm = None
            self._use_cache = False

        def reset_cache(self) -> None:
            self._caches = None
            self._kpm = None
            self._use_cache = False

        def __enter__(self):
            if self.cart is None:
                return self

            def _pre(_m, args, kwargs):
                am = kwargs.get("attention_mask", None)
                if isinstance(am, torch.Tensor) and am.ndim == 2:
                    self._kpm = am.to(dev) > 0
                self._use_cache = bool(kwargs.get("use_cache", False))
                if not self._use_cache:
                    self._caches = None

            def _read_hook(_m, _i, out):
                h = out[0] if isinstance(out, tuple) else out
                B, T, _ = h.shape
                if T > 1 or not self._use_cache or self._caches is None:
                    kpm = self._kpm if (self._kpm is not None and self._kpm.shape == (B, T)) else torch.ones((B, T), dtype=torch.bool, device=dev)
                    self._kpm = kpm
                    pos = (kpm.long().cumsum(dim=1) - 1).clamp_min(0)
                    self._z, self._caches = self.cart.forward_side(h.detach(), pos, kpm=kpm, caches=None)
                else:
                    if self.cart.arch == "linear":
                        pos = torch.zeros((B, 1), dtype=torch.long, device=dev)
                        self._z, _ = self.cart.forward_side(h.detach(), pos, kpm=None, caches=None)
                    else:
                        expected_len = self._caches[0][0].shape[2] + 1
                        if self._kpm is None or self._kpm.shape[1] != expected_len:
                            ones = torch.ones((B, 1), dtype=torch.bool, device=dev)
                            self._kpm = ones if self._kpm is None else torch.cat([self._kpm, ones], dim=1)
                        pos = (self._kpm.long().sum(dim=1, keepdim=True) - 1).clamp_min(0)
                        self._z, self._caches = self.cart.forward_side(h.detach(), pos, kpm=self._kpm, caches=self._caches)
                return out

            def _head_hook(_m, _i, out):
                if self._z is None:
                    return out
                w = self.model.lm_head.weight
                dh = self.cart.out_proj(self._z[:, -out.shape[1]:, :]).to(w.dtype)
                dl = F.linear(dh, w).float()
                dl = self.cart.logit_cap * torch.tanh(dl / self.cart.logit_cap)
                return out + dl.to(out.dtype)

            self._hooks.append(self.model.register_forward_pre_hook(_pre, with_kwargs=True))
            self._hooks.append(self.model.model.layers[self.l_read - 1].register_forward_hook(_read_hook))
            self._hooks.append(self.model.lm_head.register_forward_hook(_head_hook))
            return self

        def __exit__(self, *exc):
            for hk in self._hooks:
                hk.remove()
            self._hooks.clear()
            self.reset_cache()

    def load_llm(name: str):
        tok = AutoTokenizer.from_pretrained(name)
        tok.padding_side = "left"
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        m = AutoModelForCausalLM.from_pretrained(name, torch_dtype=torch.bfloat16, attn_implementation="sdpa").to(dev)
        m.eval()
        for p in m.parameters():
            p.requires_grad_(False)
        return tok, m

    tok, m_a = load_llm(model_a)
    _, m_b = load_llm(model_b)
    D_a, D_b = m_a.config.hidden_size, m_b.config.hidden_size
    L_read_a, L_read_b = m_a.config.num_hidden_layers // 2, m_b.config.num_hidden_layers // 2
    log(f"Loaded A={model_a} ({D_a}d, R={L_read_a}) -> B={model_b} ({D_b}d, R={L_read_b}) | PCA K={pca_k}")

    ds = load_dataset("openai/gsm8k", "main")
    train_rows = list(ds["train"])
    test_rows = list(ds["test"])[:120]

    def fmt_q(q: str) -> str:
        return f"Question: {q.strip()}\nAnswer: Let's solve this step by step.\n"

    def solve_ridge(X: torch.Tensor, Y: torch.Tensor, reg_scale: float = 1e-2) -> torch.Tensor:
        Xd, Yd = X.double(), Y.double()
        lam = reg_scale * (Xd.pow(2).sum() / Xd.shape[1])
        return torch.linalg.solve(Xd.T @ Xd + lam * torch.eye(Xd.shape[1], device=X.device, dtype=torch.float64), Xd.T @ Yd).float()

    # ---------------- Step 1: Platonic PCA Subspace & R^2(K) Curve ----------------
    t_r = time.time()
    unlabeled_qs = [fmt_q(r["question"]) for r in train_rows[:320]]
    @torch.no_grad()
    def collect_norm_h(model, layer: int) -> torch.Tensor:
        tok.padding_side = "right"
        buf = []
        for i in range(0, len(unlabeled_qs), 32):
            enc = tok(unlabeled_qs[i:i + 32], padding=True, truncation=True, max_length=160, return_tensors="pt").to(dev)
            h = model.model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"], output_hidden_states=True, use_cache=False).hidden_states[layer]
            mask = enc["attention_mask"].bool().clone()
            mask[:, 0] = False
            buf.append(PlatonicCartridge.rms_norm_unit(h)[mask])
        return torch.cat(buf, 0)

    Ha = collect_norm_h(m_a, L_read_a)
    Hb = collect_norm_h(m_b, L_read_b)
    # Split 80/20 to measure HELD-OUT R^2(K) cleanly
    n_fit = int(0.8 * Ha.shape[0])
    Ha_tr, Ha_va = Ha[:n_fit], Ha[n_fit:]
    Hb_tr, Hb_va = Hb[:n_fit], Hb[n_fit:]
    mu_a, mu_b = Ha_tr.mean(0), Hb_tr.mean(0)
    Ha_tr_c, Ha_va_c = Ha_tr - mu_a, Ha_va - mu_a
    Hb_tr_c, Hb_va_c = Hb_tr - mu_b, Hb_va - mu_b

    # SVD of Model A's centered hidden states
    _, S_a, Vt_a = torch.linalg.svd(Ha_tr_c.double(), full_matrices=False)
    V_all = Vt_a.T.float()  # (D_a, D_a)
    var_tot = S_a.pow(2).sum().item()

    r2_curve = {}
    for k in (32, 64, 128, 256, 512, D_a):
        Vk = V_all[:, :k]
        Za_tr, Za_va = Ha_tr_c @ Vk, Ha_va_c @ Vk
        R_k = solve_ridge(Hb_tr_c, Za_tr, reg_scale=1e-2)  # (D_b, k)
        r2_k = 1.0 - (Hb_va_c @ R_k - Za_va).pow(2).sum().item() / Za_va.pow(2).sum().item()
        var_frac = S_a[:k].pow(2).sum().item() / var_tot
        r2_curve[str(k)] = {"r2_val": round(r2_k, 4), "var_explained_a": round(var_frac, 4)}
    log(f"[Platonic PCA R^2 Curve in {time.time() - t_r:.1f}s] {r2_curve}")

    # Full-space and Top-K PCA read maps
    R_read_full = solve_ridge(Hb_tr_c, Ha_tr_c, reg_scale=1e-2)              # (D_b, D_a)
    V_pca = V_all[:, :pca_k].contiguous()                                     # (D_a, K)
    R_read_pca = solve_ridge(Hb_tr_c, Ha_tr_c @ V_pca, reg_scale=1e-2)       # (D_b, K)

    Ea, Eb = m_a.lm_head.weight.float(), m_b.lm_head.weight.float()
    P_lm = solve_ridge(Eb, Ea, reg_scale=1e-3)
    r2_lm = 1.0 - (Eb @ P_lm - Ea).pow(2).sum().item() / Ea.pow(2).sum().item()
    log(f"  ==> R2_read(full)={r2_curve[str(D_a)]['r2_val']:.4f} vs R2_read(PCA-{pca_k})={r2_curve[str(pca_k)]['r2_val']:.4f} | R2_lmhead={r2_lm:.3f}")

    def transplant_cart(cart_a: PlatonicCartridge, use_pca: bool, reset_blocks: bool = False) -> PlatonicCartridge:
        P_in_b = R_read_pca if use_pca else R_read_full
        cart_b = PlatonicCartridge(
            D_b, d_in=cart_a.d_in, arch=cart_a.arch, d_side=cart_a.d_side,
            n_layers=len(cart_a.blocks), z_cap=cart_a.z_cap, logit_cap=cart_a.logit_cap,
            mu_in=mu_b, P_in=P_in_b,
        ).to(dev)
        with torch.no_grad():
            cart_b.tap_proj.load_state_dict(cart_a.tap_proj.state_dict())
            if cart_a.arch != "linear":
                if not reset_blocks:
                    cart_b.blocks.load_state_dict(cart_a.blocks.state_dict())
                cart_b.side_norm.load_state_dict(cart_a.side_norm.state_dict())
            cart_b.out_proj.weight.copy_(P_lm @ cart_a.out_proj.weight)
        cart_b.eval()
        return cart_b

    def train_on_a(cart: PlatonicCartridge, steps: int = 350, lr: float = 2e-3, tag: str = "") -> None:
        tok.padding_side = "right"
        opt = torch.optim.AdamW(cart.parameters(), lr=lr, weight_decay=1e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
        bs, rng_i = 8, 0
        cart.train()
        with CartridgeHook(m_a, cart, L_read_a):
            for step in range(1, steps + 1):
                batch = [train_rows[(rng_i + k) % len(train_rows)] for k in range(bs)]
                rng_i += bs
                prompts = [fmt_q(r["question"]) for r in batch]
                fulls = [fmt_q(r["question"]) + r["answer"].strip() + tok.eos_token for r in batch]
                enc = tok(fulls, padding=True, truncation=True, max_length=384, return_tensors="pt").to(dev)
                p_lens = [len(tok.encode(p, add_special_tokens=True)) for p in prompts]
                labels = enc["input_ids"].clone()
                labels[enc["attention_mask"] == 0] = -100
                for bi, pl in enumerate(p_lens):
                    labels[bi, :pl] = -100
                logits = m_a(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"], use_cache=False).logits
                loss = F.cross_entropy(logits[:, :-1, :].reshape(-1, logits.shape[-1]), labels[:, 1:].reshape(-1), ignore_index=-100)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(cart.parameters(), 1.0)
                opt.step(); sched.step()
                if step in (175, steps):
                    log(f"  [{tag}] step {step}/{steps} | loss={loss.item():.3f}")
        cart.eval()

    @torch.no_grad()
    def eval_gsm8k(model, cart: PlatonicCartridge | None, l_r: int, tag: str, bs: int = 30) -> dict:
        tok.padding_side = "left"
        t0 = time.time()
        hits: list[bool] = []
        hash_hits, toks_sum = 0, 0
        for i in range(0, len(test_rows), bs):
            batch = test_rows[i:i + bs]
            prompts = [fmt_q(r["question"]) for r in batch]
            enc = tok(prompts, padding=True, return_tensors="pt").to(dev)
            in_len = enc["input_ids"].shape[1]
            with CartridgeHook(model, cart, l_r) as hk:
                hk.reset_cache()
                out = model.generate(
                    **enc, max_new_tokens=224, do_sample=False, use_cache=True,
                    pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id,
                )
            for row, seq in zip(batch, out):
                gen_ids = seq[in_len:]
                toks_sum += int((gen_ids != tok.pad_token_id).sum().item())
                gen = tok.decode(gen_ids, skip_special_tokens=True)
                if "####" in gen:
                    hash_hits += 1
                pred, gold = extract_num(gen), extract_num(row["answer"])
                hits.append(pred is not None and gold is not None and pred == gold)
        acc = sum(hits) / len(hits)
        hr = hash_hits / len(hits)
        avg_t = toks_sum / len(hits)
        log(f"==> [{tag:28s}] acc={100*acc:5.1f}% ({sum(hits)}/{len(hits)}) | hash={100*hr:4.1f}% | tok={avg_t:5.1f} | {time.time()-t0:.1f}s")
        return {"acc": acc, "hash_rate": hr, "avg_tok": avg_t, "hits": hits}

    arms: dict[str, dict] = {}
    b_base = eval_gsm8k(m_b, None, L_read_b, "B_base (0.5B)")
    arms["B_base"] = {k: v for k, v in b_base.items() if k != "hits"}

    # Arm 1: Linear Full (baseline without PCA bottleneck)
    torch.manual_seed(11)
    c_lin_full = PlatonicCartridge(D_a, D_a, arch="linear", mu_in=mu_a, P_in=torch.eye(D_a, device=dev)).to(dev)
    train_on_a(c_lin_full, tag="A_Linear_Full")
    r_a1 = eval_gsm8k(m_a, c_lin_full, L_read_a, "A_Linear_Full (1.5B)")
    r_b1 = eval_gsm8k(m_b, transplant_cart(c_lin_full, use_pca=False), L_read_b, "B_Linear_Full (0-train)")
    arms["A_Linear_Full"] = {k: v for k, v in r_a1.items() if k != "hits"}
    arms["B_Linear_Full"] = {**{k: v for k, v in r_b1.items() if k != "hits"}, "vs_base": mcnemar_exact(r_b1["hits"], b_base["hits"])}

    # Arm 2: Linear Top-K Platonic PCA
    torch.manual_seed(11)
    c_lin_pca = PlatonicCartridge(D_a, pca_k, arch="linear", mu_in=mu_a, P_in=V_pca).to(dev)
    train_on_a(c_lin_pca, tag=f"A_Linear_PCA{pca_k}")
    r_a2 = eval_gsm8k(m_a, c_lin_pca, L_read_a, f"A_Linear_PCA{pca_k} (1.5B)")
    r_b2 = eval_gsm8k(m_b, transplant_cart(c_lin_pca, use_pca=True), L_read_b, f"B_Linear_PCA{pca_k} (0-train)")
    arms[f"A_Linear_PCA{pca_k}"] = {k: v for k, v in r_a2.items() if k != "hits"}
    arms[f"B_Linear_PCA{pca_k}"] = {**{k: v for k, v in r_b2.items() if k != "hits"}, "vs_base": mcnemar_exact(r_b2["hits"], b_base["hits"])}

    # Arm 3 & 4: Pure Nonlinear (ZERO linear bypass) Top-K Platonic PCA vs RANDOM blocks control
    torch.manual_seed(11)
    c_nl_pca = PlatonicCartridge(D_a, pca_k, arch="pure_nl", mu_in=mu_a, P_in=V_pca).to(dev)
    train_on_a(c_nl_pca, tag=f"A_PureNL_PCA{pca_k}")
    r_a3 = eval_gsm8k(m_a, c_nl_pca, L_read_a, f"A_PureNL_PCA{pca_k} (1.5B)")
    r_b3 = eval_gsm8k(m_b, transplant_cart(c_nl_pca, use_pca=True), L_read_b, f"B_PureNL_PCA{pca_k} (0-train)")
    r_b3_rand = eval_gsm8k(m_b, transplant_cart(c_nl_pca, use_pca=True, reset_blocks=True), L_read_b, f"B_PureNL_PCA{pca_k}_RANDOM")
    arms[f"A_PureNL_PCA{pca_k}"] = {k: v for k, v in r_a3.items() if k != "hits"}
    arms[f"B_PureNL_PCA{pca_k}"] = {
        **{k: v for k, v in r_b3.items() if k != "hits"},
        "vs_base": mcnemar_exact(r_b3["hits"], b_base["hits"]),
        "vs_random_blocks": mcnemar_exact(r_b3["hits"], r_b3_rand["hits"]),
    }
    arms[f"B_PureNL_PCA{pca_k}_RANDOM"] = {**{k: v for k, v in r_b3_rand.items() if k != "hits"}, "vs_base": mcnemar_exact(r_b3_rand["hits"], b_base["hits"])}

    # Arm 5: Full (Linear + Nonlinear) Top-K Platonic PCA
    torch.manual_seed(11)
    c_full_pca = PlatonicCartridge(D_a, pca_k, arch="full", mu_in=mu_a, P_in=V_pca).to(dev)
    train_on_a(c_full_pca, tag=f"A_Full_PCA{pca_k}")
    r_a5 = eval_gsm8k(m_a, c_full_pca, L_read_a, f"A_Full_PCA{pca_k} (1.5B)")
    r_b5 = eval_gsm8k(m_b, transplant_cart(c_full_pca, use_pca=True), L_read_b, f"B_Full_PCA{pca_k} (0-train)")
    arms[f"A_Full_PCA{pca_k}"] = {k: v for k, v in r_a5.items() if k != "hits"}
    arms[f"B_Full_PCA{pca_k}"] = {
        **{k: v for k, v in r_b5.items() if k != "hits"},
        "vs_base": mcnemar_exact(r_b5["hits"], b_base["hits"]),
        "vs_linear_pca": mcnemar_exact(r_b5["hits"], r_b2["hits"]),
    }

    summary = {
        "run": "platonic_pca_v11",
        "model_a": model_a,
        "model_b": model_b,
        "pca_k": pca_k,
        "n_test": len(test_rows),
        "r2_curve": r2_curve,
        "r2_lmhead": r2_lm,
        "wall_s": time.time() - t_start,
        "arms": arms,
    }
    save_json(f"{run_dir}/summary.json", summary)
    stop.set()
    vol.commit()
    log("DONE Platonic PCA v11.")
    return summary


@app.local_entrypoint()
def main(spawn: bool = False) -> None:
    if spawn:
        fc = run.spawn()
        print(f"Spawned Platonic PCA v11 function call: {fc.object_id}")
    else:
        print(json.dumps(run.remote(), indent=2))
