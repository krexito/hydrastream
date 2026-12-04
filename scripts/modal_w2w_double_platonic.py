"""Modal GPU v12: Double Platonic Bottleneck (Read + Write@L-4 + lm_head Top-K PCA) (`1.5B -> 0.5B`).

Closes the symmetric loop from v11:
  - In v11, Top-128 Platonic PCA on `Read` lifted `R^2_read` from `0.653 -> 0.861` (and `0.948`
    at `K=32`) and let `PureNL` tie `Linear` (`35.0% == 35.0%`), but `out_proj` alone still hit
    the output bottleneck `R^2_lmhead = 0.321`.
  - v12 constrains BOTH **Read (`L_read = nL // 2`)** AND **Write (`L_write = nL - 4` + `lm_head`)**
    strictly to Model A's own Top-128 Principal Subspaces (100% model-agnostic on A — Model A
    never sees Model B during training!).

Reports:
  - Full `R^2(K)` curves (`K in {32, 64, 128, 256, 512, full}`) for `Read`, `Write@L-4`, and `lm_head`.
  - Held-out GSM8K (`n=120`, greedy 1x, McNemar paired `p`) for:
      `B_base`, `B_Linear_DoublePCA128`, `B_PureNL_DoublePCA128` vs `B_PureNL_DoublePCA128_RANDOM`,
      and `B_Full_DoublePCA128` — all with **0 gradient steps on Model B**.

Launch (mandatory `--spawn` pattern):
  python -m modal run --detach scripts/modal_w2w_double_platonic.py --spawn
"""
from __future__ import annotations

import json
import math
import os
import re
import threading
import time

import modal

APP_NAME = "hydrastream-w2w-double-platonic"
VOL_NAME = "hydrastream-vol"
VOL_ROOT = "/vol/w2w_double_platonic"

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
    run_dir = f"{VOL_ROOT}/double_pca{pca_k}_15b_to_05b"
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

    class DoublePlatonicCartridge(nn.Module):
        """Symmetric Platonic PCA Cartridge:
          - Read:  `(rms_norm_unit(h_read) - mu_in) @ P_in`         (`D -> K`)
          - Core:  `tap_proj -> [blocks] -> side_norm`              (`K -> d_side`)
          - Write: `write_coeff(z) @ P_write.T` at `L_write = nL-4` (`d_side -> K -> D`)
          - Head:  `out_coeff(z)   @ P_lm.T`    at `lm_head`        (`d_side -> K -> D`)
        When transplanting A -> B, ONLY the frozen buffers `(mu_in, P_in, P_write, P_lm)` swap!
        Every learned weight (`tap_proj`, `blocks`, `side_norm`, `write_coeff`, `out_coeff`) is
        copied BIT-FOR-BIT UNCHANGED from Model A to Model B!
        """

        def __init__(
            self,
            d_model: int,
            k_dim: int,
            arch: str,
            mu_in: torch.Tensor,
            P_in: torch.Tensor,       # (d_model, k_dim)
            P_write: torch.Tensor,    # (d_model, k_dim)
            P_lm: torch.Tensor,       # (d_model, k_dim)
            d_side: int = 128,
            n_layers: int = 2,
            z_cap: float = 3.5,
            logit_cap: float = 12.0,
        ) -> None:
            super().__init__()
            self.d_model, self.k_dim, self.arch = d_model, k_dim, arch
            self.d_side, self.z_cap, self.logit_cap = d_side, z_cap, logit_cap
            self.register_buffer("mu_in", mu_in.clone())
            self.register_buffer("P_in", P_in.clone())
            self.register_buffer("P_write", P_write.clone())
            self.register_buffer("P_lm", P_lm.clone())

            self.tap_proj = nn.Linear(k_dim, d_side, bias=False)
            self.blocks = nn.ModuleList([SideBlock(d_side, 4, 2 * d_side) for _ in range(n_layers)]) if arch != "linear" else nn.ModuleList()
            self.side_norm = RMSNorm(d_side) if arch != "linear" else nn.Identity()
            self.write_coeff = nn.Linear(d_side, k_dim, bias=False)
            self.out_coeff = nn.Linear(d_side, k_dim, bias=False)
            nn.init.normal_(self.tap_proj.weight, std=0.05)
            nn.init.zeros_(self.write_coeff.weight)
            nn.init.zeros_(self.out_coeff.weight)

        @staticmethod
        def rms_norm_unit(h: torch.Tensor) -> torch.Tensor:
            xf = h.float()
            return xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + 1e-6)

        def forward_side(self, h_read: torch.Tensor, pos_ids: torch.Tensor, kpm: torch.Tensor | None = None, caches=None):
            x_in = (self.rms_norm_unit(h_read) - self.mu_in) @ self.P_in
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

        def write_delta(self, z: torch.Tensor) -> torch.Tensor:
            return self.write_coeff(z) @ self.P_write.T

        def lm_delta_h(self, z: torch.Tensor) -> torch.Tensor:
            return self.out_coeff(z) @ self.P_lm.T

    class CartridgeHook:
        def __init__(self, model, cart: DoublePlatonicCartridge | None, l_read: int, l_write: int) -> None:
            self.model, self.cart, self.l_read, self.l_write = model, cart, l_read, l_write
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

            def _write_hook(_m, _i, out):
                if self._z is None:
                    return out
                h = out[0] if isinstance(out, tuple) else out
                dh = self.cart.write_delta(self._z[:, -h.shape[1]:, :]).to(h.dtype)
                h2 = h + dh
                return (h2,) + tuple(out[1:]) if isinstance(out, tuple) else h2

            def _head_hook(_m, _i, out):
                if self._z is None:
                    return out
                w = self.model.lm_head.weight
                dh = self.cart.lm_delta_h(self._z[:, -out.shape[1]:, :]).to(w.dtype)
                dl = F.linear(dh, w).float()
                dl = self.cart.logit_cap * torch.tanh(dl / self.cart.logit_cap)
                return out + dl.to(out.dtype)

            self._hooks.append(self.model.register_forward_pre_hook(_pre, with_kwargs=True))
            self._hooks.append(self.model.model.layers[self.l_read - 1].register_forward_hook(_read_hook))
            self._hooks.append(self.model.model.layers[self.l_write - 1].register_forward_hook(_write_hook))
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
    nL_a, nL_b = m_a.config.num_hidden_layers, m_b.config.num_hidden_layers
    L_read_a, L_write_a = nL_a // 2, nL_a - 4
    L_read_b, L_write_b = nL_b // 2, nL_b - 4
    log(f"Loaded A={model_a} ({D_a}d, R={L_read_a}, W={L_write_a}) -> B={model_b} ({D_b}d, R={L_read_b}, W={L_write_b}) | K={pca_k}")

    ds = load_dataset("openai/gsm8k", "main")
    train_rows = list(ds["train"])
    test_rows = list(ds["test"])[:120]

    def fmt_q(q: str) -> str:
        return f"Question: {q.strip()}\nAnswer: Let's solve this step by step.\n"

    def solve_ridge(X: torch.Tensor, Y: torch.Tensor, reg_scale: float = 1e-2) -> torch.Tensor:
        Xd, Yd = X.double(), Y.double()
        lam = reg_scale * (Xd.pow(2).sum() / Xd.shape[1])
        return torch.linalg.solve(Xd.T @ Xd + lam * torch.eye(Xd.shape[1], device=X.device, dtype=torch.float64), Xd.T @ Yd).float()

    # ---------------- Step 1: Compute Symmetric Platonic PCA Subspaces (Read, Write@L-4, lm_head) ----------------
    t_r = time.time()
    unlabeled_qs = [fmt_q(r["question"]) for r in train_rows[:320]]

    @torch.no_grad()
    def collect_rw(model, l_r: int, l_w: int) -> tuple[torch.Tensor, torch.Tensor]:
        tok.padding_side = "right"
        br, bw = [], []
        for i in range(0, len(unlabeled_qs), 32):
            enc = tok(unlabeled_qs[i:i + 32], padding=True, truncation=True, max_length=160, return_tensors="pt").to(dev)
            hs = model.model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"], output_hidden_states=True, use_cache=False).hidden_states
            mask = enc["attention_mask"].bool().clone()
            mask[:, 0] = False
            br.append(DoublePlatonicCartridge.rms_norm_unit(hs[l_r])[mask])
            bw.append(hs[l_w][mask].float())
        return torch.cat(br, 0), torch.cat(bw, 0)

    Ha_r, Ha_w = collect_rw(m_a, L_read_a, L_write_a)
    Hb_r, Hb_w = collect_rw(m_b, L_read_b, L_write_b)
    n_fit = int(0.8 * Ha_r.shape[0])

    # 1a) Read PCA (B -> A_topK)
    mu_ra, mu_rb = Ha_r[:n_fit].mean(0), Hb_r[:n_fit].mean(0)
    _, _, Vt_ra = torch.linalg.svd((Ha_r[:n_fit] - mu_ra).double(), full_matrices=False)
    V_read_all = Vt_ra.T.float()
    V_read_a = V_read_all[:, :pca_k].contiguous()
    R_read_b = solve_ridge(Hb_r[:n_fit] - mu_rb, (Ha_r[:n_fit] - mu_ra) @ V_read_a, reg_scale=1e-2)  # (D_b, K)

    # 1b) Write@L-4 PCA (A_topK -> B)
    mu_wa, mu_wb = Ha_w[:n_fit].mean(0), Hb_w[:n_fit].mean(0)
    _, _, Vt_wa = torch.linalg.svd((Ha_w[:n_fit] - mu_wa).double(), full_matrices=False)
    V_write_all = Vt_wa.T.float()
    V_write_a = V_write_all[:, :pca_k].contiguous()  # (D_a, K)
    # Map A's top-K write directions into B's residual space: min || (Ha_w - mu_wa) @ M - (Hb_w - mu_wb) ||^2
    M_w_ab = solve_ridge(Ha_w[:n_fit] - mu_wa, Hb_w[:n_fit] - mu_wb, reg_scale=1e-2)  # (D_a, D_b)
    P_write_b = (M_w_ab.T @ V_write_a).contiguous()                                   # (D_b, K)

    # 1c) lm_head Top-K PCA (Eb @ P_lm_b ≈ Ea @ V_lm_a)
    Ea, Eb = m_a.lm_head.weight.float(), m_b.lm_head.weight.float()
    _, S_lm, Vt_lm = torch.linalg.svd(Ea.double(), full_matrices=False)
    V_lm_all = Vt_lm.T.float()
    V_lm_a = V_lm_all[:, :pca_k].contiguous()        # (D_a, K)
    P_lm_b = solve_ridge(Eb, Ea @ V_lm_a, reg_scale=1e-3)  # (D_b, K)

    # Measure held-out R^2(K) curves for Read, Write@L-4, and lm_head!
    curves = {"read": {}, "write_l_minus_4": {}, "lm_head": {}}
    Ha_r_va, Hb_r_va = Ha_r[n_fit:] - mu_ra, Hb_r[n_fit:] - mu_rb
    Ha_w_va, Hb_w_va = Ha_w[n_fit:] - mu_wa, Hb_w[n_fit:] - mu_wb
    for k in (32, 64, 128, 256, 512, D_a):
        # Read
        rk = solve_ridge(Hb_r[:n_fit] - mu_rb, (Ha_r[:n_fit] - mu_ra) @ V_read_all[:, :k], reg_scale=1e-2)
        z_va = Ha_r_va @ V_read_all[:, :k]
        curves["read"][str(k)] = round(1.0 - (Hb_r_va @ rk - z_va).pow(2).sum().item() / z_va.pow(2).sum().item(), 4)
        # Write@L-4 (how well A's top-K write subspace explains B's aligned write states)
        wk = solve_ridge(Hb_w[:n_fit] - mu_wb, (Ha_w[:n_fit] - mu_wa) @ V_write_all[:, :k], reg_scale=1e-2)
        zw_va = Ha_w_va @ V_write_all[:, :k]
        curves["write_l_minus_4"][str(k)] = round(1.0 - (Hb_w_va @ wk - zw_va).pow(2).sum().item() / zw_va.pow(2).sum().item(), 4)
        # lm_head (exact logit preservation on Top-K of Ea!)
        Ea_k = Ea @ V_lm_all[:, :k]
        pk = solve_ridge(Eb, Ea_k, reg_scale=1e-3)
        curves["lm_head"][str(k)] = round(1.0 - (Eb @ pk - Ea_k).pow(2).sum().item() / Ea_k.pow(2).sum().item(), 4)

    log(f"[Double Platonic R^2 Curves in {time.time() - t_r:.1f}s]")
    log(f"  Read(B->A_K)  : {curves['read']}")
    log(f"  Write(L-4)    : {curves['write_l_minus_4']}")
    log(f"  lm_head(E_B P): {curves['lm_head']}")

    def transplant_cart(cart_a: DoublePlatonicCartridge, reset_blocks: bool = False) -> DoublePlatonicCartridge:
        cart_b = DoublePlatonicCartridge(
            D_b, pca_k, cart_a.arch, mu_in=mu_rb, P_in=R_read_b, P_write=P_write_b, P_lm=P_lm_b,
            d_side=cart_a.d_side, n_layers=len(cart_a.blocks), z_cap=cart_a.z_cap, logit_cap=cart_a.logit_cap,
        ).to(dev)
        with torch.no_grad():
            cart_b.tap_proj.load_state_dict(cart_a.tap_proj.state_dict())
            if cart_a.arch != "linear":
                if not reset_blocks:
                    cart_b.blocks.load_state_dict(cart_a.blocks.state_dict())
                cart_b.side_norm.load_state_dict(cart_a.side_norm.state_dict())
            cart_b.write_coeff.load_state_dict(cart_a.write_coeff.state_dict())
            cart_b.out_coeff.load_state_dict(cart_a.out_coeff.state_dict())
        cart_b.eval()
        return cart_b

    def train_on_a(cart: DoublePlatonicCartridge, steps: int = 350, lr: float = 2e-3, tag: str = "") -> None:
        tok.padding_side = "right"
        opt = torch.optim.AdamW(cart.parameters(), lr=lr, weight_decay=1e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
        bs, rng_i = 8, 0
        cart.train()
        with CartridgeHook(m_a, cart, L_read_a, L_write_a):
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
    def eval_gsm8k(model, cart: DoublePlatonicCartridge | None, l_r: int, l_w: int, tag: str, bs: int = 30) -> dict:
        tok.padding_side = "left"
        t0 = time.time()
        hits: list[bool] = []
        hash_hits, toks_sum = 0, 0
        for i in range(0, len(test_rows), bs):
            batch = test_rows[i:i + bs]
            prompts = [fmt_q(r["question"]) for r in batch]
            enc = tok(prompts, padding=True, return_tensors="pt").to(dev)
            in_len = enc["input_ids"].shape[1]
            with CartridgeHook(model, cart, l_r, l_w) as hk:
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
        log(f"==> [{tag:30s}] acc={100*acc:5.1f}% ({sum(hits)}/{len(hits)}) | hash={100*hr:4.1f}% | tok={avg_t:5.1f} | {time.time()-t0:.1f}s")
        return {"acc": acc, "hash_rate": hr, "avg_tok": avg_t, "hits": hits}

    arms: dict[str, dict] = {}
    b_base = eval_gsm8k(m_b, None, L_read_b, L_write_b, "B_base (0.5B)")
    arms["B_base"] = {k: v for k, v in b_base.items() if k != "hits"}

    for arch_name, arch in [("Linear", "linear"), ("PureNL", "pure_nl"), ("Full", "full")]:
        torch.manual_seed(11)
        ca = DoublePlatonicCartridge(
            D_a, pca_k, arch, mu_in=mu_ra, P_in=V_read_a, P_write=V_write_a, P_lm=V_lm_a
        ).to(dev)
        train_on_a(ca, tag=f"A_{arch_name}_DoublePCA{pca_k}")
        ra = eval_gsm8k(m_a, ca, L_read_a, L_write_a, f"A_{arch_name}_DoublePCA{pca_k}")
        rb = eval_gsm8k(m_b, transplant_cart(ca), L_read_b, L_write_b, f"B_{arch_name}_DoublePCA{pca_k}")
        arms[f"A_{arch_name}"] = {k: v for k, v in ra.items() if k != "hits"}
        arms[f"B_{arch_name}"] = {**{k: v for k, v in rb.items() if k != "hits"}, "vs_base": mcnemar_exact(rb["hits"], b_base["hits"])}
        if arch == "pure_nl":
            rb_rand = eval_gsm8k(m_b, transplant_cart(ca, reset_blocks=True), L_read_b, L_write_b, f"B_PureNL_DoublePCA{pca_k}_RAND")
            arms["B_PureNL"]["vs_random_blocks"] = mcnemar_exact(rb["hits"], rb_rand["hits"])
            arms["B_PureNL_RANDOM"] = {**{k: v for k, v in rb_rand.items() if k != "hits"}, "vs_base": mcnemar_exact(rb_rand["hits"], b_base["hits"])}

    summary = {
        "run": "double_platonic_v12",
        "model_a": model_a,
        "model_b": model_b,
        "pca_k": pca_k,
        "n_test": len(test_rows),
        "r2_curves": curves,
        "wall_s": time.time() - t_start,
        "arms": arms,
    }
    save_json(f"{run_dir}/summary.json", summary)
    stop.set()
    vol.commit()
    log("DONE Double Platonic v12.")
    return summary


@app.local_entrypoint()
def main(spawn: bool = False, pca_k: int = 128) -> None:
    if spawn:
        fc = run.spawn(pca_k=pca_k)
        print(f"Spawned Double Platonic v12 (K={pca_k}) function call: {fc.object_id}")
    else:
        print(json.dumps(run.remote(pca_k=pca_k), indent=2))
