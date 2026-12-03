"""Modal GPU Audit: Separating Format vs Pure Reasoning in Zero-Train GSM8K Skill Transplant.

Audits our `29% -> 42%` zero-train GSM8K skill transplant (`Qwen2.5-1.5B -> Qwen2.5-0.5B`) across
BOTH `Base` and `Instruct` model pairs (`n=120` held-out GSM8K problems each):

  Suite 1 (Base)    : `Qwen/Qwen2.5-1.5B`          -> `Qwen/Qwen2.5-0.5B`
  Suite 2 (Instruct): `Qwen/Qwen2.5-1.5B-Instruct` -> `Qwen/Qwen2.5-0.5B-Instruct`

Metrics logged per arm:
  - `acc_lenient`: exact numeric match on `#### <num>` OR final number in response (format-agnostic!)
  - `acc_strict` : exact numeric match ONLY when explicit `#### <num>` is present
  - `hash_rate`  : fraction of responses containing `####`
  - `avg_tokens` : average generated tokens
  - `wins / losses` (paired vs `B_base` on the exact same 120 problems, plus exact two-sided sign test p-value)

Arms per suite:
  1. `A_base` & `A_skill` (source model before/after 300-step HydraStream SFT)
  2. `B_base` (target model with no cartridge)
  3. `B_zero_train_full` (full cartridge transplanted via `R_read` + `R_lmhead`, 0 grad steps on B)
  4. `B_zero_train_linear` (pure translated low-rank operator `tap -> side_norm -> write/out`, NO SideBlocks)
  5. `B_true_random_socket` (norm-matched RANDOM `tap_proj`, `write_proj`, `out_proj` — true null control!)

Launch (mandatory `--spawn` pattern):
  python -m modal run --detach scripts/modal_w2w_gsm8k_audit.py --spawn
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

APP_NAME = "hydrastream-w2w-gsm8k-audit"
VOL_NAME = "hydrastream-vol"
VOL_ROOT = "/vol/w2w_gsm8k_audit"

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


def parse_answer(text: str) -> tuple[str | None, str | None, bool]:
    """Return `(strict_num, lenient_num, has_hash)`."""
    m = re.search(r"####\s*([-+]?[\d,]+(?:\.\d+)?)", text)
    if m:
        num = m.group(1).replace(",", "").strip()
        return num, num, True
    nums = re.findall(r"[-+]?\d[\d,]*(?:\.\d+)?", text)
    lenient = nums[-1].replace(",", "").strip() if nums else None
    return None, lenient, False


def mcnemar_p(wins: int, losses: int) -> float:
    """Exact two-sided binomial p-value for paired wins vs losses."""
    n = wins + losses
    if n == 0:
        return 1.0
    k = min(wins, losses)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n)
    return min(1.0, 2.0 * tail)


@app.function(gpu="L4", volumes={"/vol": vol}, timeout=2 * 3600)
def run() -> dict:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from datasets import load_dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t_start = time.time()
    os.makedirs(VOL_ROOT, exist_ok=True)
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
        def __init__(self, model, cart: SkillCartridge | None, l_read: int, l_write: int):
            self.model, self.cart, self.l_read, self.l_write = model, cart, l_read, l_write
            self._hooks: list = []
            self._z = self._caches = self._kpm = None
            self._pos_offset = 0
            self._use_cache = False

        def reset_cache(self) -> None:
            self._caches = self._kpm = self._z = None
            self._pos_offset = 0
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
                    self._pos_offset = 0

            def _read(_m, _i, out):
                h = out[0] if isinstance(out, tuple) else out
                B, Tq, _ = h.shape
                if self._caches is None:
                    pos = (self._kpm.long().cumsum(1) - 1).clamp_min(0) if (self._kpm is not None and self._kpm.shape[1] == Tq) else torch.arange(Tq, device=h.device)
                    kpm = self._kpm if (self._kpm is not None and self._kpm.shape[1] == Tq) else None
                else:
                    pos = (self._kpm.long().sum(1, keepdim=True) - 1).clamp_min(0) if self._kpm is not None else torch.full((B, Tq), self._pos_offset, device=h.device, dtype=torch.long)
                    kpm = self._kpm
                z, new_c = self.cart.forward_side(h.detach(), pos_ids=pos, kpm=kpm, caches=self._caches)
                self._z = z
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

            self._hooks.append(self.model.register_forward_pre_hook(_pre, with_kwargs=True))
            self._hooks.append(self.model.model.layers[self.l_read - 1].register_forward_hook(_read))
            self._hooks.append(self.model.model.layers[self.l_write - 1].register_forward_hook(_write))
            self._hooks.append(self.model.lm_head.register_forward_hook(_head))
            return self

        def __exit__(self, *exc):
            for h in self._hooks:
                h.remove()
            self._hooks.clear()
            self.reset_cache()

    ds = load_dataset("openai/gsm8k", "main")
    train_rows = list(ds["train"])
    test_rows = list(ds["test"])[:120]

    def run_suite(suite_name: str, model_a: str, model_b: str, is_instruct: bool) -> dict:
        log(f"\n==================== SUITE: {suite_name} ({model_a} -> {model_b}) ====================")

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
        L_r_a, L_w_a = m_a.config.num_hidden_layers // 2, m_a.config.num_hidden_layers - 4
        L_r_b, L_w_b = m_b.config.num_hidden_layers // 2, m_b.config.num_hidden_layers - 4

        def fmt_q(q: str) -> str:
            if is_instruct:
                msgs = [
                    {"role": "system", "content": "Solve the math problem step by step and end with #### followed by the final number."},
                    {"role": "user", "content": q.strip()},
                ]
                return tok_a.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            return f"Question: {q.strip()}\nAnswer: Let's solve this step by step.\n"

        @torch.no_grad()
        def eval_arm(model, tok, cart: SkillCartridge | None, l_r: int, l_w: int, tag: str,
                     base_lenient: list[bool] | None = None, bs: int = 30) -> tuple[dict, list[bool]]:
            tok.padding_side = "left"
            t0 = time.time()
            strict_hits, lenient_hits, has_hashes, tok_lens = [], [], [], []
            for i in range(0, len(test_rows), bs):
                batch = test_rows[i:i + bs]
                prompts = [fmt_q(r["question"]) for r in batch]
                enc = tok(prompts, padding=True, return_tensors="pt").to(dev)
                in_len = enc["input_ids"].shape[1]
                with CartridgeHook(model, cart, l_r, l_w) as hook:
                    hook.reset_cache()
                    out = model.generate(
                        **enc, max_new_tokens=256, do_sample=False, use_cache=True,
                        pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id,
                    )
                for row, seq in zip(batch, out):
                    gen_ids = seq[in_len:]
                    tok_lens.append(int((gen_ids != tok.pad_token_id).sum().item()))
                    gen = tok.decode(gen_ids, skip_special_tokens=True)
                    s_num, l_num, has_h = parse_answer(gen)
                    _, gold, _ = parse_answer(row["answer"])
                    strict_hits.append(bool(s_num is not None and gold is not None and s_num == gold))
                    lenient_hits.append(bool(l_num is not None and gold is not None and l_num == gold))
                    has_hashes.append(has_h)
                torch.cuda.empty_cache()

            n = len(test_rows)
            acc_l = sum(lenient_hits) / n
            acc_s = sum(strict_hits) / n
            h_rate = sum(has_hashes) / n
            cond = (sum(strict_hits) / sum(has_hashes)) if sum(has_hashes) > 0 else 0.0
            avg_t = sum(tok_lens) / n
            info: dict = {
                "acc_lenient": acc_l, "acc_strict": acc_s, "hash_rate": h_rate,
                "cond_acc_given_hash": cond, "avg_tokens": avg_t,
            }
            wl_str = ""
            if base_lenient is not None:
                wins = sum(1 for a, b in zip(lenient_hits, base_lenient) if a and not b)
                losses = sum(1 for a, b in zip(lenient_hits, base_lenient) if not a and b)
                pval = mcnemar_p(wins, losses)
                info.update({"wins": wins, "losses": losses, "mcnemar_p": pval})
                wl_str = f" | paired={wins}w/{losses}l (p={pval:.4f})"
            log(
                f"  [{tag:24s}] lenient={100*acc_l:5.1f}% | strict={100*acc_s:5.1f}% "
                f"| hash={100*h_rate:5.1f}% | acc|hash={100*cond:5.1f}% | tok={avg_t:5.1f}{wl_str} ({time.time()-t0:.1f}s)"
            )
            return info, lenient_hits

        def train_sft(model, tok, cart: SkillCartridge, l_r: int, l_w: int, steps: int = 300) -> None:
            tok.padding_side = "right"
            opt = torch.optim.AdamW(cart.parameters(), lr=2e-3, weight_decay=1e-2)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
            t0 = time.time()
            cart.train()
            for step in range(1, steps + 1):
                batch = [train_rows[((step - 1) * 8 + k) % len(train_rows)] for k in range(8)]
                prompts = [fmt_q(r["question"]) for r in batch]
                fulls = [p + r["answer"].strip() + tok.eos_token for p, r in zip(prompts, batch)]
                enc = tok(fulls, padding=True, truncation=True, max_length=384, return_tensors="pt").to(dev)
                p_lens = [len(tok.encode(p, add_special_tokens=not is_instruct)) for p in prompts]
                labels = enc["input_ids"].clone()
                labels[enc["attention_mask"] == 0] = -100
                for bi, pl in enumerate(p_lens):
                    labels[bi, :pl] = -100
                opt.zero_grad(set_to_none=True)
                with CartridgeHook(model, cart, l_r, l_w):
                    logits = model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"], use_cache=False).logits
                loss = F.cross_entropy(logits[:, :-1].contiguous().float().view(-1, logits.size(-1)),
                                       labels[:, 1:].contiguous().view(-1), ignore_index=-100)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(cart.parameters(), 1.0)
                opt.step(); sched.step()
                if step in (100, 300):
                    log(f"    [SFT-A] step {step}/{steps} | loss={loss.item():.3f} | {(time.time()-t0)/step:.2f}s/step")
            cart.eval()
            torch.cuda.empty_cache()

        arms: dict[str, dict] = {}
        arms["A_base"], _ = eval_arm(m_a, tok_a, None, L_r_a, L_w_a, "A_base")
        arms["B_base"], b_base_hits = eval_arm(m_b, tok_b, None, L_r_b, L_w_b, "B_base")

        torch.manual_seed(42)
        cart_a = SkillCartridge(D_a, d_side=128, n_layers=2).to(dev)
        train_sft(m_a, tok_a, cart_a, L_r_a, L_w_a, steps=300)
        arms["A_skill"], _ = eval_arm(m_a, tok_a, cart_a, L_r_a, L_w_a, "A_skill")

        # Build Zero-Train Ridge `R_read` + `R_lmhead`
        unlabeled = [fmt_q(r["question"]) for r in train_rows[5000:5256]]

        @torch.no_grad()
        def collect_hr(model, layer_r: int):
            tok_a.padding_side = "right"
            hrs = []
            for i in range(0, len(unlabeled), 32):
                enc = tok_a(unlabeled[i:i + 32], padding=True, truncation=True, max_length=160, return_tensors="pt").to(dev)
                hs = model.model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"],
                                 output_hidden_states=True, use_cache=False).hidden_states
                mask = enc["attention_mask"].bool().clone()
                mask[:, 0] = False
                hrs.append(SkillCartridge.rms_norm_unit(hs[layer_r])[mask])
            return torch.cat(hrs, dim=0)

        Hr_a, Hr_b = collect_hr(m_a, L_r_a), collect_hr(m_b, L_r_b)

        def fit_ridge(X: torch.Tensor, Y: torch.Tensor) -> torch.Tensor:
            Xd, Yd = X.double(), Y.double()
            lam = 1e-2 * (Xd.pow(2).sum() / Xd.shape[1])
            return torch.linalg.solve(Xd.T @ Xd + lam * torch.eye(Xd.shape[1], device=dev, dtype=torch.float64), Xd.T @ Yd).float()

        R_read = fit_ridge(Hr_b, Hr_a)
        R_lmhead = fit_ridge(m_a.lm_head.weight.detach().float(), m_b.lm_head.weight.detach().float())
        del Hr_a, Hr_b
        torch.cuda.empty_cache()

        # 1. Full zero-train transplant (2L SideTransformer + translated sockets)
        cart_b_full = SkillCartridge(D_b, d_side=128, n_layers=2).to(dev)
        with torch.no_grad():
            cart_b_full.blocks.load_state_dict(copy.deepcopy(cart_a.blocks.state_dict()))
            cart_b_full.side_norm.load_state_dict(copy.deepcopy(cart_a.side_norm.state_dict()))
            cart_b_full.tap_proj.weight.copy_(cart_a.tap_proj.weight @ R_read.T)
            cart_b_full.write_proj.weight.copy_(R_lmhead.T @ cart_a.write_proj.weight)
            cart_b_full.out_proj.weight.copy_(R_lmhead.T @ cart_a.out_proj.weight)
        cart_b_full.eval()
        arms["B_zero_train_full"], _ = eval_arm(m_b, tok_b, cart_b_full, L_r_b, L_w_b, "B_zero_train_full", b_base_hits)

        # 2. Pure linear low-rank operator transplant (NO SideBlocks!)
        cart_b_lin = SkillCartridge(D_b, d_side=128, n_layers=0).to(dev)
        with torch.no_grad():
            cart_b_lin.side_norm.load_state_dict(copy.deepcopy(cart_a.side_norm.state_dict()))
            cart_b_lin.tap_proj.weight.copy_(cart_b_full.tap_proj.weight)
            cart_b_lin.write_proj.weight.copy_(cart_b_full.write_proj.weight)
            cart_b_lin.out_proj.weight.copy_(cart_b_full.out_proj.weight)
        cart_b_lin.eval()
        arms["B_zero_train_linear"], _ = eval_arm(m_b, tok_b, cart_b_lin, L_r_b, L_w_b, "B_zero_train_linear", b_base_hits)

        # 3. TRUE NULL CONTROL: norm-matched RANDOM sockets (tap_proj, write_proj, out_proj)
        torch.manual_seed(999)
        cart_b_rand = SkillCartridge(D_b, d_side=128, n_layers=0).to(dev)
        with torch.no_grad():
            for name_w in ("tap_proj", "write_proj", "out_proj"):
                ref_w = getattr(cart_b_full, name_w).weight
                rnd = torch.randn_like(ref_w)
                rnd.mul_(ref_w.norm() / rnd.norm().clamp_min(1e-8))
                getattr(cart_b_rand, name_w).weight.copy_(rnd)
        cart_b_rand.eval()
        arms["B_true_random_socket"], _ = eval_arm(m_b, tok_b, cart_b_rand, L_r_b, L_w_b, "B_true_random_socket", b_base_hits)

        suite_out = {"suite": suite_name, "model_a": model_a, "model_b": model_b, "n_test": len(test_rows), "arms": arms}
        save_json(f"{VOL_ROOT}/{suite_name}.json", suite_out)
        vol.commit()

        del m_a, m_b, cart_a, cart_b_full, cart_b_lin, cart_b_rand
        torch.cuda.empty_cache()
        return suite_out

    s_base = run_suite("base_1p5b_to_0p5b", "Qwen/Qwen2.5-1.5B", "Qwen/Qwen2.5-0.5B", is_instruct=False)
    s_inst = run_suite("instruct_1p5b_to_0p5b", "Qwen/Qwen2.5-1.5B-Instruct", "Qwen/Qwen2.5-0.5B-Instruct", is_instruct=True)

    summary = {"wall_s": time.time() - t_start, "base": s_base, "instruct": s_inst}
    save_json(f"{VOL_ROOT}/summary.json", summary)
    stop.set()
    vol.commit()
    log("DONE GSM8K audit.")
    return summary


@app.local_entrypoint()
def main(spawn: bool = False) -> None:
    if spawn:
        fc = run.spawn()
        print(f"Spawned GSM8K audit function call: {fc.object_id}")
    else:
        print(json.dumps(run.remote(), indent=2))
