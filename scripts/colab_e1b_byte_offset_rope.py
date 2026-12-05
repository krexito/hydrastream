"""Colab GPU E1b: Byte-Offset RoPE (CRPA) & NoPE for Cross-Tokenizer Nonlinear SideBlock Transfer.

Directly attacks Boundary 2 from v13 (`modal_w2w_double_platonic_cross_family.py`), where
RoPE-based `2L SideBlock` (`B_PureNL`) collapsed to random (`10.0% == 10.0%`) when transplanted
zero-train across tokenizers (`Qwen2.5-1.5B [151k] -> SmolLM2-1.7B [49k]`), whereas
token-wise `SwiGLU MLP` jumped to `14.2%` (`2.13x` base).

Hypothesis (Pre-RoPE / CRPA Unified Physical Stride):
  Token-index RoPE suffers cross-tokenizer phase aliasing because different tokenizers assign
  different integer indices `m` to the same physical text distance. Replacing token index with
  a tokenizer-invariant **UTF-8 byte-offset physical position** (`byte_pos / 4.0`, computed in
  O(1) via a precomputed `tok_byte_len[vocab]` GPU table during both prefill and KV-cached
  decode) — or removing RoPE entirely (**NoPE** content-only attention) — should rescue
  zero-train cross-tokenizer `SideBlock` attention transfer!

Arms compared apples-to-apples on `n=120` held-out GSM8K + WikiText-2 PPL (`0` grad steps on SmolLM2):
  1. B_base              : SmolLM2-1.7B baseline
  2. PureNL_TokenRoPE    : Standard token-index RoPE SideBlock (v13 failure baseline)
  3. PureNL_ByteRoPE     : UTF-8 Byte-Offset RoPE SideBlock (CRPA unified physical stride)
  4. PureNL_NoPE         : Position-Free Content-Only Attention SideBlock (NoPE)
  5. RANDOM null control : Unaligned / reset SideBlock weights for the best arm

Usage:
  python scripts/colab_e1b_byte_offset_rope.py --smoke
  python scripts/colab_e1b_byte_offset_rope.py --out-dir /content/e1b_results
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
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
    def __init__(self, d_side: int = 128, n_heads: int = 4, d_ff: int = 256, pos_mode: str = "token_rope") -> None:
        super().__init__()
        self.n_heads, self.hd = n_heads, d_side // n_heads
        self.pos_mode = pos_mode  # "token_rope" | "byte_rope" | "nope"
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
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        if self.pos_mode != "nope":
            q = apply_rope(q, pos_ids)
            k = apply_rope(k, pos_ids)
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
    def __init__(
        self,
        d_model: int,
        k_dim: int,
        pos_mode: str,
        mu_in: torch.Tensor,
        P_in: torch.Tensor,
        P_write: torch.Tensor,
        P_lm: torch.Tensor,
        d_side: int = 128,
        n_layers: int = 2,
        z_cap: float = 3.5,
        logit_cap: float = 12.0,
    ) -> None:
        super().__init__()
        self.d_model, self.k_dim, self.pos_mode = d_model, k_dim, pos_mode
        self.d_side, self.z_cap, self.logit_cap = d_side, z_cap, logit_cap
        self.register_buffer("mu_in", mu_in.clone())
        self.register_buffer("P_in", P_in.clone())
        self.register_buffer("P_write", P_write.clone())
        self.register_buffer("P_lm", P_lm.clone())

        self.tap_proj = nn.Linear(k_dim, d_side, bias=False)
        self.blocks = nn.ModuleList([SideBlock(d_side, 4, 2 * d_side, pos_mode=pos_mode) for _ in range(n_layers)])
        self.side_norm = RMSNorm(d_side)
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
        z = z0
        new_caches = []
        for i, blk in enumerate(self.blocks):
            c_in = None if caches is None else caches[i]
            z, c_out = blk(z, pos_ids=pos_ids, kpm=kpm, kv_cache=c_in)
            new_caches.append(c_out)
        # Pure nonlinear (zero linear bypass)
        z = self.side_norm(z - z0)
        return self.z_cap * torch.tanh(z / self.z_cap), new_caches

    def write_delta(self, z: torch.Tensor) -> torch.Tensor:
        return self.write_coeff(z) @ self.P_write.T

    def lm_delta_h(self, z: torch.Tensor) -> torch.Tensor:
        return self.out_coeff(z) @ self.P_lm.T


def build_byte_len_table(tok, vocab_size: int, device: str) -> torch.Tensor:
    """O(1) lookup table mapping token_id -> UTF-8 byte length (special/pad tokens = 0)."""
    special = set(tok.all_special_ids)
    dec = tok.batch_decode([[i] for i in range(vocab_size)], skip_special_tokens=False)
    lens = [0.0 if i in special else float(len(s.encode("utf-8"))) for i, s in enumerate(dec)]
    return torch.tensor(lens, dtype=torch.float32, device=device)


class CartridgeHook:
    def __init__(
        self,
        model,
        cart: DoublePlatonicCartridge | None,
        l_read: int,
        l_write: int,
        byte_len_table: torch.Tensor,
        alpha: float = 1.0,
        byte_stride: float = 4.0,
    ) -> None:
        self.model, self.cart, self.l_read, self.l_write, self.alpha = model, cart, l_read, l_write, alpha
        self.byte_len_table = byte_len_table
        self.byte_stride = byte_stride
        self._hooks = []
        self._z = self._caches = self._kpm = self._input_ids = self._last_byte_pos = None
        self._use_cache = False

    def reset_cache(self) -> None:
        self._caches = self._kpm = self._input_ids = self._last_byte_pos = None
        self._use_cache = False

    def __enter__(self):
        if self.cart is None or self.alpha == 0.0:
            return self
        dev = self.byte_len_table.device

        def _pre(_m, args, kwargs):
            ids = kwargs.get("input_ids", args[0] if args else None)
            if isinstance(ids, torch.Tensor):
                self._input_ids = ids.to(dev)
            am = kwargs.get("attention_mask", None)
            if isinstance(am, torch.Tensor) and am.ndim == 2:
                self._kpm = am.to(dev) > 0
            self._use_cache = bool(kwargs.get("use_cache", False))
            if not self._use_cache:
                self._caches = None
                self._last_byte_pos = None

        def _read_hook(_m, _i, out):
            h = out[0] if isinstance(out, tuple) else out
            B, T, _ = h.shape
            use_byte = self.cart.pos_mode == "byte_rope"
            if T > 1 or not self._use_cache or self._caches is None:
                kpm = self._kpm if (self._kpm is not None and self._kpm.shape == (B, T)) else torch.ones((B, T), dtype=torch.bool, device=dev)
                self._kpm = kpm
                if use_byte and self._input_ids is not None and self._input_ids.shape == (B, T):
                    bl = self.byte_len_table[self._input_ids.clamp_max(self.byte_len_table.shape[0] - 1)] * kpm.float()
                    pos = bl.cumsum(dim=1) / self.byte_stride
                    self._last_byte_pos = pos[:, -1:]
                else:
                    pos = (kpm.long().cumsum(dim=1) - 1).clamp_min(0).float()
                self._z, self._caches = self.cart.forward_side(h.detach(), pos, kpm=kpm, caches=None)
            else:
                expected_len = self._caches[0][0].shape[2] + 1
                if self._kpm is None or self._kpm.shape[1] != expected_len:
                    ones = torch.ones((B, 1), dtype=torch.bool, device=dev)
                    self._kpm = ones if self._kpm is None else torch.cat([self._kpm, ones], dim=1)
                if use_byte and self._input_ids is not None and self._last_byte_pos is not None:
                    cur_bl = self.byte_len_table[self._input_ids[:, -1:].clamp_max(self.byte_len_table.shape[0] - 1)]
                    pos = self._last_byte_pos + cur_bl / self.byte_stride
                    self._last_byte_pos = pos
                else:
                    pos = (self._kpm.long().sum(dim=1, keepdim=True) - 1).clamp_min(0).float()
                self._z, self._caches = self.cart.forward_side(h.detach(), pos, kpm=self._kpm, caches=self._caches)
            return out

        def _write_hook(_m, _i, out):
            if self._z is None:
                return out
            h = out[0] if isinstance(out, tuple) else out
            dh = (self.cart.write_delta(self._z[:, -h.shape[1]:, :]) * self.alpha).to(h.dtype)
            h2 = h + dh
            return (h2,) + tuple(out[1:]) if isinstance(out, tuple) else h2

        def _head_hook(_m, _i, out):
            if self._z is None:
                return out
            w = self.model.lm_head.weight
            dh = (self.cart.lm_delta_h(self._z[:, -out.shape[1]:, :]) * self.alpha).to(w.dtype)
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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--out-dir", type=str, default="/content/e1b_results")
    parser.add_argument("--model-a", type=str, default="Qwen/Qwen2.5-1.5B")
    parser.add_argument("--model-b", type=str, default="HuggingFaceTB/SmolLM2-1.7B")
    parser.add_argument("--pca-k", type=int, default=128)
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
        tok.padding_side = "left"
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        m = AutoModelForCausalLM.from_pretrained(name, torch_dtype=dtype, attn_implementation="sdpa").to(dev)
        m.eval()
        for p in m.parameters():
            p.requires_grad_(False)
        return tok, m

    tok_a, m_a = load_llm(args.model_a)
    tok_b, m_b = load_llm(args.model_b)
    D_a, D_b = m_a.config.hidden_size, m_b.config.hidden_size
    nL_a, nL_b = m_a.config.num_hidden_layers, m_b.config.num_hidden_layers
    V_a, V_b = m_a.lm_head.weight.shape[0], m_b.lm_head.weight.shape[0]
    L_read_a, L_write_a = nL_a // 2, nL_a - 4
    L_read_b, L_write_b = nL_b // 2, nL_b - 4
    bl_a = build_byte_len_table(tok_a, min(V_a, len(tok_a)), dev)
    bl_b = build_byte_len_table(tok_b, min(V_b, len(tok_b)), dev)
    log(f"E1b Byte-Offset RoPE | A={args.model_a} (V={V_a}) -> B={args.model_b} (V={V_b}) | smoke={args.smoke}")

    ds = load_dataset("openai/gsm8k", "main")
    train_rows = list(ds["train"])
    n_test = 24 if args.smoke else 120
    n_dev = 12 if args.smoke else 24
    dev_rows = list(ds["test"])[120 : 120 + n_dev]
    test_rows = list(ds["test"])[:n_test]
    train_steps = 40 if args.smoke else 350
    n_align = 80 if args.smoke else 400

    wiki = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    wiki_text = "\n\n".join(x["text"] for x in wiki if len(x["text"].strip()) > 40)
    wiki_ids_b = tok_b.encode(wiki_text, add_special_tokens=False)
    n_wchunks = 12 if args.smoke else 48
    wiki_chunks_b = [torch.tensor(wiki_ids_b[i : i + 256], dtype=torch.long) for i in range(0, min(len(wiki_ids_b) - 256, n_wchunks * 256), 256)]

    def fmt_q(q: str) -> str:
        return f"Question: {q.strip()}\nAnswer: Let's solve this step by step.\n"

    def solve_ridge(X: torch.Tensor, Y: torch.Tensor, reg_scale: float = 1e-2) -> torch.Tensor:
        Xd, Yd = X.double(), Y.double()
        lam = reg_scale * (Xd.pow(2).sum() / Xd.shape[1])
        return torch.linalg.solve(Xd.T @ Xd + lam * torch.eye(Xd.shape[1], device=X.device, dtype=torch.float64), Xd.T @ Yd).float()

    # ---------------- Unlabeled Word-Boundary + Shared-Vocab Double Platonic Alignment ----------------
    @torch.no_grad()
    def collect_wb_rw(texts: list[str]):
        har, haw, hbr, hbw = [], [], [], []
        for txt in texts:
            ea = tok_a(txt, return_offsets_mapping=True, add_special_tokens=True)
            eb = tok_b(txt, return_offsets_mapping=True, add_special_tokens=True)
            end_a = {end: idx for idx, (st, end) in enumerate(ea["offset_mapping"]) if end > st and idx > 0}
            end_b = {end: idx for idx, (st, end) in enumerate(eb["offset_mapping"]) if end > st and idx > 0}
            shared = sorted(set(end_a) & set(end_b))
            if not shared:
                continue
            hsa = m_a.model(input_ids=torch.tensor([ea["input_ids"]], device=dev), output_hidden_states=True, use_cache=False).hidden_states
            hsb = m_b.model(input_ids=torch.tensor([eb["input_ids"]], device=dev), output_hidden_states=True, use_cache=False).hidden_states
            idx_a = torch.tensor([end_a[c] for c in shared], device=dev)
            idx_b = torch.tensor([end_b[c] for c in shared], device=dev)
            har.append(DoublePlatonicCartridge.rms_norm_unit(hsa[L_read_a][0])[idx_a])
            haw.append(hsa[L_write_a][0][idx_a].float())
            hbr.append(DoublePlatonicCartridge.rms_norm_unit(hsb[L_read_b][0])[idx_b])
            hbw.append(hsb[L_write_b][0][idx_b].float())
        return torch.cat(har, 0), torch.cat(haw, 0), torch.cat(hbr, 0), torch.cat(hbw, 0)

    Ha_r, Ha_w, Hb_r, Hb_w = collect_wb_rw([fmt_q(r["question"]) for r in train_rows[:n_align]])
    mu_ra, mu_rb = Ha_r.mean(0), Hb_r.mean(0)
    _, _, Vt_ra = torch.linalg.svd((Ha_r - mu_ra).double(), full_matrices=False)
    V_read_a = Vt_ra.T.float()[:, : args.pca_k].contiguous()
    R_read_b = solve_ridge(Hb_r - mu_rb, (Ha_r - mu_ra) @ V_read_a, reg_scale=1e-2)

    mu_wa, mu_wb = Ha_w.mean(0), Hb_w.mean(0)
    _, _, Vt_wa = torch.linalg.svd((Ha_w - mu_wa).double(), full_matrices=False)
    V_write_a = Vt_wa.T.float()[:, : args.pca_k].contiguous()
    M_w_ab = solve_ridge(Ha_w - mu_wa, Hb_w - mu_wb, reg_scale=1e-2)
    P_write_b = (M_w_ab.T @ V_write_a).contiguous()

    def build_tok_map(tok, limit: int) -> dict[str, int]:
        dec = tok.batch_decode([[i] for i in range(limit)], skip_special_tokens=False)
        mp: dict[str, int] = {}
        for i, s in enumerate(dec):
            if s and s not in mp:
                mp[s] = i
        return mp

    map_a = build_tok_map(tok_a, min(V_a, len(tok_a)))
    map_b = build_tok_map(tok_b, min(V_b, len(tok_b)))
    shared_strs = sorted(set(map_a) & set(map_b))
    ia_s = torch.tensor([map_a[s] for s in shared_strs], device=dev)
    ib_s = torch.tensor([map_b[s] for s in shared_strs], device=dev)
    Ea_s, Eb_s = m_a.lm_head.weight[ia_s].float(), m_b.lm_head.weight[ib_s].float()
    _, _, Vt_lm = torch.linalg.svd(Ea_s.double(), full_matrices=False)
    V_lm_a = Vt_lm.T.float()[:, : args.pca_k].contiguous()
    P_lm_b = solve_ridge(Eb_s, Ea_s @ V_lm_a, reg_scale=1e-3)
    log(f"[Alignment ready] wb_pairs={Ha_r.shape[0]:,} shared_vocab={len(shared_strs):,}")

    def transplant_cart(cart_a: DoublePlatonicCartridge, reset_blocks: bool = False) -> DoublePlatonicCartridge:
        cart_b = DoublePlatonicCartridge(
            D_b, args.pca_k, cart_a.pos_mode, mu_in=mu_rb, P_in=R_read_b, P_write=P_write_b, P_lm=P_lm_b,
            d_side=cart_a.d_side, n_layers=len(cart_a.blocks), z_cap=cart_a.z_cap, logit_cap=cart_a.logit_cap,
        ).to(dev)
        with torch.no_grad():
            cart_b.tap_proj.load_state_dict(cart_a.tap_proj.state_dict())
            if not reset_blocks:
                cart_b.blocks.load_state_dict(cart_a.blocks.state_dict())
            cart_b.side_norm.load_state_dict(cart_a.side_norm.state_dict())
            cart_b.write_coeff.load_state_dict(cart_a.write_coeff.state_dict())
            cart_b.out_coeff.load_state_dict(cart_a.out_coeff.state_dict())
        cart_b.eval()
        return cart_b

    def train_on_a(cart: DoublePlatonicCartridge, steps: int, lr: float = 2e-3, tag: str = "") -> None:
        tok_a.padding_side = "right"
        opt = torch.optim.AdamW(cart.parameters(), lr=lr, weight_decay=1e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
        bs, rng_i = 8, 0
        cart.train()
        with CartridgeHook(m_a, cart, L_read_a, L_write_a, bl_a):
            for step in range(1, steps + 1):
                batch = [train_rows[(rng_i + k) % len(train_rows)] for k in range(bs)]
                rng_i += bs
                prompts = [fmt_q(r["question"]) for r in batch]
                fulls = [fmt_q(r["question"]) + r["answer"].strip() + tok_a.eos_token for r in batch]
                enc = tok_a(fulls, padding=True, truncation=True, max_length=384, return_tensors="pt").to(dev)
                p_lens = [len(tok_a.encode(p, add_special_tokens=True)) for p in prompts]
                labels = enc["input_ids"].clone()
                labels[enc["attention_mask"] == 0] = -100
                for bi, pl in enumerate(p_lens):
                    labels[bi, :pl] = -100
                logits = m_a(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"], use_cache=False).logits
                loss = F.cross_entropy(logits[:, :-1, :].reshape(-1, logits.shape[-1]), labels[:, 1:].reshape(-1), ignore_index=-100)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(cart.parameters(), 1.0)
                opt.step()
                sched.step()
                if step in (steps // 2, steps):
                    log(f"  [{tag}] step {step}/{steps} | loss={loss.item():.3f}")
        cart.eval()

    @torch.no_grad()
    def eval_wiki_ppl_b(cart: DoublePlatonicCartridge | None, alpha: float = 1.0) -> float:
        total_nll, total_toks = 0.0, 0
        with CartridgeHook(m_b, cart, L_read_b, L_write_b, bl_b, alpha=alpha):
            for i in range(0, len(wiki_chunks_b), 8):
                ids = torch.stack(wiki_chunks_b[i : i + 8]).to(dev)
                logits = m_b(input_ids=ids, use_cache=False).logits
                loss = F.cross_entropy(logits[:, :-1, :].reshape(-1, logits.shape[-1]), ids[:, 1:].reshape(-1), reduction="sum")
                total_nll += loss.item()
                total_toks += ids[:, 1:].numel()
        return round(math.exp(total_nll / total_toks), 3)

    @torch.no_grad()
    def eval_gsm8k(model, tok, cart: DoublePlatonicCartridge | None, l_r: int, l_w: int, bl_t: torch.Tensor, rows: list, tag: str, alpha: float = 1.0, bs: int = 30) -> dict:
        tok.padding_side = "left"
        t0 = time.time()
        hits: list[bool] = []
        hash_hits, toks_sum = 0, 0
        for i in range(0, len(rows), bs):
            batch = rows[i : i + bs]
            prompts = [fmt_q(r["question"]) for r in batch]
            enc = tok(prompts, padding=True, return_tensors="pt").to(dev)
            in_len = enc["input_ids"].shape[1]
            with CartridgeHook(model, cart, l_r, l_w, bl_t, alpha=alpha) as hk:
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
        log(f"==> [{tag:34s}] n={len(rows):3d} acc={100*acc:5.1f}% ({sum(hits)}/{len(hits)}) | hash={100*hr:4.1f}% | tok={avg_t:5.1f} | {time.time()-t0:.1f}s")
        return {"acc": round(acc, 4), "hash_rate": round(hr, 4), "avg_tok": round(avg_t, 1), "hits": hits}

    arms: dict[str, dict] = {}
    b_base = eval_gsm8k(m_b, tok_b, None, L_read_b, L_write_b, bl_b, test_rows, "B_base (SmolLM2-1.7B)")
    ppl_base = eval_wiki_ppl_b(None)
    arms["B_base"] = {**{k: v for k, v in b_base.items() if k != "hits"}, "wiki_ppl": ppl_base}

    best_mode, best_acc, best_ca, best_al, best_hits = None, -1.0, None, 1.0, None
    for name, pos_mode in [
        ("PureNL_TokenRoPE", "token_rope"),
        ("PureNL_ByteRoPE", "byte_rope"),
        ("PureNL_NoPE", "nope"),
    ]:
        torch.manual_seed(11)
        ca = DoublePlatonicCartridge(D_a, args.pca_k, pos_mode, mu_in=mu_ra, P_in=V_read_a, P_write=V_write_a, P_lm=V_lm_a).to(dev)
        train_on_a(ca, steps=train_steps, tag=f"A_{name}")
        ra = eval_gsm8k(m_a, tok_a, ca, L_read_a, L_write_a, bl_a, test_rows, f"A_{name} (Qwen1.5B)")
        cb = transplant_cart(ca)

        best_a, best_dev = 1.0, -1.0
        for al in (0.7, 1.0, 1.5, 2.0):
            r_d = eval_gsm8k(m_b, tok_b, cb, L_read_b, L_write_b, bl_b, dev_rows, f"dev_{name}_a={al}", alpha=al, bs=24)
            if r_d["acc"] > best_dev:
                best_dev, best_a = r_d["acc"], al

        rb = eval_gsm8k(m_b, tok_b, cb, L_read_b, L_write_b, bl_b, test_rows, f"B_{name} (a={best_a})", alpha=best_a)
        ppl_b = eval_wiki_ppl_b(cb, alpha=best_a)
        arms[f"A_{name}"] = {k: v for k, v in ra.items() if k != "hits"}
        arms[f"B_{name}"] = {
            **{k: v for k, v in rb.items() if k != "hits"},
            "alpha": best_a,
            "wiki_ppl": ppl_b,
            "vs_base": mcnemar_exact(rb["hits"], b_base["hits"]),
        }
        if rb["acc"] > best_acc:
            best_acc, best_mode, best_ca, best_al, best_hits = rb["acc"], name, ca, best_a, rb["hits"]
        # Atomic intermediate save
        save_json(os.path.join(args.out_dir, "summary_e1b.json"), {"arms": arms, "smoke": args.smoke})

    # Null control for winning attention arm
    if best_ca is not None:
        cb_rand = transplant_cart(best_ca, reset_blocks=True)
        rb_rand = eval_gsm8k(m_b, tok_b, cb_rand, L_read_b, L_write_b, bl_b, test_rows, f"B_{best_mode}_RANDOM (a={best_al})", alpha=best_al)
        arms[f"B_{best_mode}"]["vs_random_blocks"] = mcnemar_exact(best_hits, rb_rand["hits"])
        arms[f"B_{best_mode}_RANDOM"] = {
            **{k: v for k, v in rb_rand.items() if k != "hits"},
            "alpha": best_al,
            "wiki_ppl": eval_wiki_ppl_b(cb_rand, alpha=best_al),
            "vs_base": mcnemar_exact(rb_rand["hits"], b_base["hits"]),
        }

    summary = {
        "run": "e1b_byte_offset_rope_vs_nope",
        "smoke": args.smoke,
        "model_a": args.model_a,
        "model_b": args.model_b,
        "pca_k": args.pca_k,
        "n_test": n_test,
        "arms": arms,
        "wall_s": round(time.time() - t_start, 1),
    }
    save_json(os.path.join(args.out_dir, "summary_e1b.json"), summary)
    log(f"DONE E1b in {summary['wall_s']}s. Saved to {args.out_dir}/summary_e1b.json")


if __name__ == "__main__":
    main()
