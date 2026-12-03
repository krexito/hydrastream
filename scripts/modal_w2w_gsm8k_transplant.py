"""Modal GPU: Zero-Train GSM8K Reasoning Skill Transplant (`Qwen2.5-1.5B -> Qwen2.5-0.5B`).

Tests whether a multi-step math reasoning circuit (`HydraStream` 2-layer `SideTransformer`, `d_side=128`)
trained ONLY on `Qwen2.5-1.5B` transfers to `Qwen2.5-0.5B` with ZERO gradient steps on `0.5B`:
  - `blocks` + `side_norm`: copied BIT-FOR-BIT (100% frozen) from `1.5B` to `0.5B`.
  - `tap_proj_B   = tap_proj_A @ R_read.T`     (closed-form Ridge on unlabeled normalized hidden states)
  - `write_proj_B = R_write.T @ write_proj_A`  (closed-form Ridge on unlabeled late hidden states or lm_head)
  - `out_proj_B   = R_lmhead.T @ out_proj_A`   (closed-form Ridge on 151,936 shared lm_head rows)

Evaluated on `n=100` held-out GSM8K test problems (greedy 1x decoding, exact numeric match):
  - `A_base`, `A_skill`, `B_base`
  - `B_zero_train_transplant_hw` / `B_zero_train_transplant_lm` (0 grad steps on B!)
  - `B_random_circuit_control` (same translated sockets, random SideTransformer)
  - `B_transplant_socket_calib60` (100% of A's SideTransformer frozen; 60 steps socket-only calibration)
  - `B_oracle_sft300` (native 300-step SFT on `0.5B`)

Launch (mandatory `--spawn` pattern):
  python -m modal run --detach scripts/modal_w2w_gsm8k_transplant.py --spawn
"""
from __future__ import annotations

import copy
import json
import math
import os
import re
import threading
import time

import modal

APP_NAME = "hydrastream-w2w-gsm8k-transplant"
VOL_NAME = "hydrastream-vol"
VOL_ROOT = "/vol/w2w_gsm8k_transplant"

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


@app.function(gpu="L4", volumes={"/vol": vol}, timeout=2 * 3600)
def run(model_a: str = "Qwen/Qwen2.5-1.5B", model_b: str = "Qwen/Qwen2.5-0.5B") -> dict:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from datasets import load_dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t_start = time.time()
    run_dir = f"{VOL_ROOT}/gsm8k_1p5b_to_0p5b"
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
        D = x.shape[-1]
        half = D // 2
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
            nn.init.normal_(self.o_proj.weight, std=0.02)
            nn.init.normal_(self.down.weight, std=0.02)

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

    class SkillCartridge(nn.Module):
        def __init__(self, d_model: int, d_side: int = 128, n_layers: int = 2, z_cap: float = 3.5, logit_cap: float = 12.0):
            super().__init__()
            self.d_model, self.d_side, self.z_cap, self.logit_cap = d_model, d_side, z_cap, logit_cap
            self.tap_proj = nn.Linear(d_model, d_side, bias=False)
            self.blocks = nn.ModuleList([SideBlock(d_side, 4, 2 * d_side) for _ in range(n_layers)])
            self.side_norm = RMSNorm(d_side)
            self.write_proj = nn.Linear(d_side, d_model, bias=False)
            self.out_proj = nn.Linear(d_side, d_model, bias=False)
            nn.init.normal_(self.tap_proj.weight, std=0.02)
            nn.init.zeros_(self.write_proj.weight)
            nn.init.zeros_(self.out_proj.weight)

        @staticmethod
        def rms_norm_unit(h: torch.Tensor) -> torch.Tensor:
            xf = h.float()
            return xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + 1e-6)

        def forward_side(self, h_read: torch.Tensor, pos_ids: torch.Tensor, kpm: torch.Tensor | None = None, caches=None):
            z = self.tap_proj(self.rms_norm_unit(h_read))
            new_caches = []
            for i, blk in enumerate(self.blocks):
                c_in = None if caches is None else caches[i]
                z, c_out = blk(z, pos_ids=pos_ids, kpm=kpm, kv_cache=c_in)
                new_caches.append(c_out)
            z = self.side_norm(z)
            return self.z_cap * torch.tanh(z / self.z_cap), new_caches

    class CartridgeHook:
        def __init__(self, model, cart: SkillCartridge | None, l_read: int, l_write: int, scale: float = 1.0):
            self.model, self.cart, self.l_read, self.l_write, self.scale = model, cart, l_read, l_write, scale
            self._hooks: list = []
            self._z: torch.Tensor | None = None
            self._caches = None
            self._pos_offset = 0
            self._kpm: torch.Tensor | None = None
            self._use_cache = False

        def reset_cache(self) -> None:
            self._caches = None
            self._pos_offset = 0
            self._kpm = None
            self._use_cache = False

        def __enter__(self):
            if self.cart is None or self.scale == 0.0:
                return self

            def _pre(_m, args, kwargs):
                am = kwargs.get("attention_mask", None)
                if isinstance(am, torch.Tensor) and am.ndim == 2:
                    self._kpm = am.to(dev) > 0
                self._use_cache = bool(kwargs.get("use_cache", False))
                if not self._use_cache:
                    self._caches = None
                    self._pos_offset = 0

            self._hooks.append(self.model.register_forward_pre_hook(_pre, with_kwargs=True))

            def _read(_m, _i, out):
                h = out[0] if isinstance(out, tuple) else out
                B, Tq, _ = h.shape
                if self._caches is None:
                    if self._kpm is not None and self._kpm.shape[1] == Tq:
                        pos = (self._kpm.long().cumsum(1) - 1).clamp_min(0)
                    else:
                        pos = torch.arange(Tq, device=h.device)
                    kpm = self._kpm if (self._kpm is not None and self._kpm.shape[1] == Tq) else None
                else:
                    if self._kpm is not None:
                        pos = (self._kpm.long().sum(1, keepdim=True) - 1).clamp_min(0)
                        kpm = self._kpm
                    else:
                        pos = torch.full((B, Tq), self._pos_offset, device=h.device, dtype=torch.long)
                        kpm = None
                z, new_c = self.cart.forward_side(h.detach(), pos_ids=pos, kpm=kpm, caches=self._caches)
                self._z = z * self.scale
                if self._use_cache:
                    self._caches = new_c
                    self._pos_offset += Tq
                return out

            def _write(_m, _i, out):
                if self._z is None:
                    return out
                h = out[0] if isinstance(out, tuple) else out
                dh = self.cart.write_proj(self._z).to(h.dtype)
                return ((h + dh,) + tuple(out[1:])) if isinstance(out, tuple) else (h + dh)

            def _head(_m, _i, out):
                if self._z is None:
                    return out
                zc = self._z[:, -out.shape[1]:, :]
                dh = self.cart.out_proj(zc).to(self.model.lm_head.weight.dtype)
                dl = F.linear(dh, self.model.lm_head.weight)
                dl = self.cart.logit_cap * torch.tanh(dl / self.cart.logit_cap)
                return out + dl.to(out.dtype)

            self._hooks.append(self.model.model.layers[self.l_read - 1].register_forward_hook(_read))
            self._hooks.append(self.model.model.layers[self.l_write - 1].register_forward_hook(_write))
            self._hooks.append(self.model.lm_head.register_forward_hook(_head))
            return self

        def __exit__(self, *exc):
            for h in self._hooks:
                h.remove()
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

    tok_a, m_a = load_llm(model_a)
    tok_b, m_b = load_llm(model_b)
    D_a, D_b = m_a.config.hidden_size, m_b.config.hidden_size
    nL_a, nL_b = m_a.config.num_hidden_layers, m_b.config.num_hidden_layers
    L_read_a, L_write_a = nL_a // 2, nL_a - 4
    L_read_b, L_write_b = nL_b // 2, nL_b - 4
    log(f"Loaded A={model_a} (d={D_a}, R={L_read_a}, W={L_write_a}) | B={model_b} (d={D_b}, R={L_read_b}, W={L_write_b})")

    ds = load_dataset("openai/gsm8k", "main")
    train_rows = list(ds["train"])
    test_rows = list(ds["test"])[:100]
    log(f"GSM8K loaded: {len(train_rows)} train, {len(test_rows)} held-out test")

    def fmt_q(q: str) -> str:
        return f"Question: {q.strip()}\nAnswer: Let's solve this step by step.\n"

    @torch.no_grad()
    def eval_gsm8k(model, tok, cart: SkillCartridge | None, l_r: int, l_w: int, tag: str, bs: int = 25) -> float:
        tok.padding_side = "left"
        t0 = time.time()
        correct = 0
        for i in range(0, len(test_rows), bs):
            batch = test_rows[i:i + bs]
            prompts = [fmt_q(r["question"]) for r in batch]
            enc = tok(prompts, padding=True, return_tensors="pt").to(dev)
            in_len = enc["input_ids"].shape[1]
            with CartridgeHook(model, cart, l_r, l_w) as hook:
                hook.reset_cache()
                out = model.generate(
                    **enc,
                    max_new_tokens=224,
                    do_sample=False,
                    use_cache=True,
                    pad_token_id=tok.pad_token_id,
                    eos_token_id=tok.eos_token_id,
                )
            for row, seq in zip(batch, out):
                gen = tok.decode(seq[in_len:], skip_special_tokens=True)
                pred = extract_num(gen)
                gold = extract_num(row["answer"])
                if pred is not None and gold is not None and pred == gold:
                    correct += 1
            torch.cuda.empty_cache()
        acc = correct / len(test_rows)
        log(f"==> [{tag:30s}] GSM8K n={len(test_rows)}: {100 * acc:5.1f}% ({correct}/{len(test_rows)}) in {time.time() - t0:.1f}s")
        return acc

    def train_skill_cartridge(model, tok, cart: SkillCartridge, l_r: int, l_w: int, steps: int, lr: float,
                              tag: str, freeze_blocks: bool = False) -> None:
        tok.padding_side = "right"
        if freeze_blocks:
            for p in cart.blocks.parameters():
                p.requires_grad_(False)
            for p in cart.side_norm.parameters():
                p.requires_grad_(False)
        params = [p for p in cart.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
        rng_i = 0
        bs = 8
        t0 = time.time()
        cart.train()
        for step in range(1, steps + 1):
            batch = [train_rows[(rng_i + k) % len(train_rows)] for k in range(bs)]
            rng_i += bs
            prompts = [fmt_q(r["question"]) for r in batch]
            fulls = [fmt_q(r["question"]) + r["answer"].strip() + tok.eos_token for r in batch]
            enc = tok(fulls, padding=True, truncation=True, max_length=384, return_tensors="pt").to(dev)
            p_lens = [len(tok.encode(p, add_special_tokens=True)) for p in prompts]
            labels = enc["input_ids"].clone()
            labels[enc["attention_mask"] == 0] = -100
            for b_idx, pl in enumerate(p_lens):
                labels[b_idx, :pl] = -100

            opt.zero_grad(set_to_none=True)
            with CartridgeHook(model, cart, l_r, l_w):
                logits = model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"], use_cache=False).logits
            shift_logits = logits[:, :-1, :].contiguous().float()
            shift_labels = labels[:, 1:].contiguous()
            loss = F.cross_entropy(shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1), ignore_index=-100)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step(); sched.step()
            if step in (50, 150, steps):
                log(f"  [{tag}] step {step:3d}/{steps} | loss={loss.item():.3f} | {(time.time() - t0) / step:.2f}s/step")
        cart.eval()
        torch.cuda.empty_cache()

    results: dict[str, float] = {}
    results["A_base"] = eval_gsm8k(m_a, tok_a, None, L_read_a, L_write_a, "A_base (1.5B)")
    results["B_base"] = eval_gsm8k(m_b, tok_b, None, L_read_b, L_write_b, "B_base (0.5B)")

    # Step 1: Train Skill Cartridge ONLY on Model A (1.5B)
    torch.manual_seed(42)
    cart_a = SkillCartridge(D_a, d_side=128, n_layers=2).to(dev)
    train_skill_cartridge(m_a, tok_a, cart_a, L_read_a, L_write_a, steps=300, lr=2e-3, tag="SFT-A(1.5B)")
    results["A_skill"] = eval_gsm8k(m_a, tok_a, cart_a, L_read_a, L_write_a, "A_skill (1.5B + cart A)")

    # Step 2: Build Zero-Train Weight Translator (`R_read`, `R_write`, `R_lmhead`) in ~5 seconds!
    t_tr = time.time()
    unlabeled_prompts = [fmt_q(r["question"]) for r in train_rows[5000:5256]]

    @torch.no_grad()
    def collect_norm_h(model, tok, layer_r: int, layer_w: int, texts: list[str], bs: int = 32):
        tok.padding_side = "right"
        hrs, hws = [], []
        for i in range(0, len(texts), bs):
            enc = tok(texts[i:i + bs], padding=True, truncation=True, max_length=160, return_tensors="pt").to(dev)
            hs = model.model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"],
                             output_hidden_states=True, use_cache=False).hidden_states
            mask = enc["attention_mask"].bool().clone()
            mask[:, 0] = False
            hrs.append(SkillCartridge.rms_norm_unit(hs[layer_r])[mask])
            hws.append(hs[layer_w].float()[mask])
        return torch.cat(hrs, dim=0), torch.cat(hws, dim=0)

    Hr_a, Hw_a = collect_norm_h(m_a, tok_a, L_read_a, L_write_a, unlabeled_prompts)
    Hr_b, Hw_b = collect_norm_h(m_b, tok_a, L_read_b, L_write_b, unlabeled_prompts)
    assert Hr_a.shape[0] == Hr_b.shape[0]

    def fit_ridge(X: torch.Tensor, Y: torch.Tensor, rel_lam: float = 1e-2) -> torch.Tensor:
        Xd, Yd = X.double(), Y.double()
        lam = rel_lam * (Xd.pow(2).sum() / Xd.shape[1])
        return torch.linalg.solve(Xd.T @ Xd + lam * torch.eye(Xd.shape[1], device=dev, dtype=torch.float64), Xd.T @ Yd).float()

    R_read = fit_ridge(Hr_b, Hr_a, rel_lam=1e-2)
    R_write = fit_ridge(Hw_a, Hw_b, rel_lam=1e-2)
    W_lm_a = m_a.lm_head.weight.detach().float()
    W_lm_b = m_b.lm_head.weight.detach().float()
    R_lmhead = fit_ridge(W_lm_a, W_lm_b, rel_lam=1e-2)
    r2_read = 1.0 - (Hr_b @ R_read - Hr_a).pow(2).sum().item() / Hr_a.pow(2).sum().item()
    r2_lm = 1.0 - (W_lm_a @ R_lmhead - W_lm_b).pow(2).sum().item() / W_lm_b.pow(2).sum().item()
    log(f"[Zero-Train Translator in {time.time() - t_tr:.1f}s] R2_read={r2_read:.3f} | R2_lmhead={r2_lm:.3f} ({Hr_a.shape[0]} toks)")
    del Hr_a, Hw_a, Hr_b, Hw_b, W_lm_a, W_lm_b
    torch.cuda.empty_cache()

    def build_transplanted_cart(src: SkillCartridge, use_lmhead_for_write: bool = False) -> SkillCartridge:
        dst = SkillCartridge(D_b, d_side=src.d_side, n_layers=len(src.blocks)).to(dev)
        with torch.no_grad():
            dst.blocks.load_state_dict(copy.deepcopy(src.blocks.state_dict()))
            dst.side_norm.load_state_dict(copy.deepcopy(src.side_norm.state_dict()))
            dst.tap_proj.weight.copy_(src.tap_proj.weight @ R_read.T)
            Rw = R_lmhead if use_lmhead_for_write else R_write
            dst.write_proj.weight.copy_(Rw.T @ src.write_proj.weight)
            dst.out_proj.weight.copy_(R_lmhead.T @ src.out_proj.weight)
        dst.eval()
        return dst

    cart_b_zero_hw = build_transplanted_cart(cart_a, use_lmhead_for_write=False)
    results["B_zero_train_transplant_hw"] = eval_gsm8k(m_b, tok_b, cart_b_zero_hw, L_read_b, L_write_b, "B_ZERO_TRAIN (R_write)")

    cart_b_zero_lm = build_transplanted_cart(cart_a, use_lmhead_for_write=True)
    results["B_zero_train_transplant_lm"] = eval_gsm8k(m_b, tok_b, cart_b_zero_lm, L_read_b, L_write_b, "B_ZERO_TRAIN (R_lmhead)")

    cart_b_rand = copy.deepcopy(cart_b_zero_lm)
    with torch.no_grad():
        for blk in cart_b_rand.blocks:
            for p in blk.parameters():
                if p.ndim >= 2:
                    nn.init.normal_(p, std=0.02)
    results["B_random_circuit_control"] = eval_gsm8k(m_b, tok_b, cart_b_rand, L_read_b, L_write_b, "B_control (random circuit)")

    cart_b_cal = copy.deepcopy(cart_b_zero_lm)
    train_skill_cartridge(m_b, tok_b, cart_b_cal, L_read_b, L_write_b, steps=60, lr=1e-3,
                          tag="Calib-Sockets-Only(60st)", freeze_blocks=True)
    results["B_transplant_socket_calib60"] = eval_gsm8k(m_b, tok_b, cart_b_cal, L_read_b, L_write_b, "B_transplant+calib60 (frozen A)")

    torch.manual_seed(42)
    cart_b_oracle = SkillCartridge(D_b, d_side=128, n_layers=2).to(dev)
    train_skill_cartridge(m_b, tok_b, cart_b_oracle, L_read_b, L_write_b, steps=300, lr=2e-3, tag="Oracle-SFT-B(0.5B)")
    results["B_oracle_sft300"] = eval_gsm8k(m_b, tok_b, cart_b_oracle, L_read_b, L_write_b, "B_oracle (native 300st)")

    summary = {
        "run": "gsm8k_skill_transplant_1p5b_to_0p5b",
        "model_a": model_a,
        "model_b": model_b,
        "n_test": len(test_rows),
        "r2_read": r2_read,
        "r2_lmhead": r2_lm,
        "wall_s": time.time() - t_start,
        "results": results,
    }
    save_json(f"{run_dir}/summary.json", summary)
    stop.set()
    vol.commit()
    log("DONE GSM8K skill transplant.")
    return summary


@app.local_entrypoint()
def main(spawn: bool = False) -> None:
    if spawn:
        fc = run.spawn()
        print(f"Spawned GSM8K skill transplant function call: {fc.object_id}")
    else:
        print(json.dumps(run.remote(), indent=2))
