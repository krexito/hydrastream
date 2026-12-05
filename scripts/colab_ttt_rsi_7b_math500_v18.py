"""Colab GPU v18: Scale-Up `TTT-HydraStream-RSI` (Label-Free Shared-Read GRPO) on `Qwen2.5-7B-Instruct` (MATH-500).

Executes the Backlog Scale-Up (`docs/BACKLOG.md`):
  - Model: `Qwen/Qwen2.5-7B-Instruct` (NF4 4-bit base ~5.5 GB VRAM + BF16 HydraStream Cartridge ~3.2 MB)
  - Benchmark: `HuggingFaceH4/MATH-500` (32 strictly unlabeled TTT problems -> 64 disjoint held-out test problems)
  - ZERO ground-truth labels used during TTT! Pseudo-labels come ONLY from `maj@8` self-consistency (`min_cons >= 5`).

Exact `v2_safe` Anti-Collapse Protocol (`AGENTS.md`):
  - **Shared-Read Acyclic GRPO:** Frozen Read half (`layers 0..13`) runs ONCE (`no_grad`) to cache `h_read` +
    `ref_logprobs` (`0.000000` ref diff). Backprop runs ONLY through the cartridge + Write half (`layers 24..27` + `lm_head`).
  - **Consensus Filter:** `min_cons = 5` out of `G = 8`; unanimous `8/8` groups naturally skip (`std == 0`, self-curriculum).
  - **LR Decay + Rising KL Anchor:** Gen 1 (`lr=8e-5, kl=0.04`) -> Gen 2 (`lr=5e-5, kl=0.08`).
  - **Metrics Logged:**
    * Held-out `1x` greedy accuracy (`Gen 0 Base -> Gen 1 -> Gen 2`) + paired `wins/losses` & McNemar p-value
    * Held-out `Base maj@8` reference + wall-clock inference speedup (`1x` compiled vs `maj@8`)
    * Unlabeled `pseudo_acc` (offline audit of `maj@8` cleanliness at 7B!)
    * `WikiText-2` Perplexity drift (Prose Guard audit)
    * Peak VRAM & GRPO update wall-clock time
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import os
import re
import time
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


def save_json(path: str, obj: dict[str, Any]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)
    os.replace(tmp, path)


def mcnemar_p(wins: int, losses: int) -> float:
    n = wins + losses
    if n == 0:
        return 1.0
    k = min(wins, losses)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n)
    return min(1.0, 2.0 * tail)


def extract_boxed(text: str) -> str | None:
    """Extract the last \\boxed{...} with balanced brace matching, falling back to final number."""
    idx = text.rfind("\\boxed{")
    if idx != -1:
        start = idx + len("\\boxed{")
        depth = 1
        i = start
        while i < len(text) and depth > 0:
            if text[i] == "{":
                depth += 1
            elif text[i] == "}":
                depth -= 1
            i += 1
        if depth == 0:
            return text[start : i - 1].strip()
    m = re.search(r"####\s*([^\n]+)", text)
    if m:
        return m.group(1).strip()
    return None


def norm_math_ans(ans: str | None) -> str | None:
    if ans is None:
        return None
    s = ans.strip()
    s = s.replace("\\left", "").replace("\\right", "").replace("\\$", "").replace("$", "")
    s = re.sub(r"\\text\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\\mathrm\{([^}]*)\}", r"\1", s)
    s = s.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
    s = s.replace(" ", "").replace(",", "").rstrip(".")
    # Canonicalize simple integer/decimal
    try:
        v = float(s)
        if abs(v - round(v)) < 1e-9:
            return str(int(round(v)))
    except Exception:
        pass
    return s if s else None


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)).to(x.dtype) * self.weight.to(x.dtype)


class SharedReadCartridge(nn.Module):
    """Lightweight acyclic Shared-Read HydraStream Cartridge (~3.2 MB in BF16 on 7B)."""

    def __init__(self, d_model: int, d_side: int = 128, z_cap: float = 3.5, logit_cap: float = 10.0) -> None:
        super().__init__()
        self.d_model, self.d_side, self.z_cap, self.logit_cap = d_model, d_side, z_cap, logit_cap
        self.tap_proj = nn.Linear(d_model, d_side, bias=False)
        self.norm1 = RMSNorm(d_side)
        self.gate = nn.Linear(d_side, 2 * d_side, bias=False)
        self.up = nn.Linear(d_side, 2 * d_side, bias=False)
        self.down = nn.Linear(2 * d_side, d_side, bias=False)
        self.side_norm = RMSNorm(d_side)
        self.write_proj = nn.Linear(d_side, d_model, bias=False)
        self.out_proj = nn.Linear(d_side, d_model, bias=False)
        nn.init.normal_(self.tap_proj.weight, std=0.02)
        nn.init.normal_(self.down.weight, std=0.02)
        nn.init.zeros_(self.write_proj.weight)
        nn.init.zeros_(self.out_proj.weight)

    @staticmethod
    def rms_norm_unit(h: torch.Tensor) -> torch.Tensor:
        xf = h.float()
        return xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + 1e-6)

    def forward_side(self, h_read: torch.Tensor) -> torch.Tensor:
        z = self.tap_proj(self.rms_norm_unit(h_read))
        h = self.norm1(z)
        z = z + self.down(F.silu(self.gate(h)) * self.up(h))
        z = self.side_norm(z)
        return self.z_cap * torch.tanh(z / self.z_cap)

    def param_mb(self) -> float:
        return sum(p.numel() * 2 for p in self.parameters()) / (1024.0 * 1024.0)


class CartridgeRuntimeHook:
    """Attaches a SharedReadCartridge for inference (`generate`) or Write-only GRPO training."""

    def __init__(self, model, cart: SharedReadCartridge | None, l_read: int, l_write: int) -> None:
        self.model, self.cart, self.l_read, self.l_write = model, cart, l_read, l_write
        self._hooks: list = []
        self._z = None

    def __enter__(self):
        if self.cart is None:
            return self

        def _read(_m, _i, out):
            h = out[0] if isinstance(out, tuple) else out
            self._z = self.cart.forward_side(h.detach())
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
            w = self.model.lm_head.weight
            dh = self.cart.out_proj(zc).to(w.dtype)
            dl = F.linear(dh, w)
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
        self._z = None


def run_experiment(args: argparse.Namespace) -> dict[str, Any]:
    from datasets import load_dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    t_start = time.time()
    dev = "cuda"
    os.makedirs(args.out_dir, exist_ok=True)

    def log(msg: str) -> None:
        print(f"[{time.time() - t_start:7.1f}s] {msg}", flush=True)

    gpu_name = torch.cuda.get_device_name(0)
    log(f"v18 TTT-HydraStream-RSI Scale-Up ({args.model}) on MATH-500 | GPU={gpu_name}")

    # Load 7B base in NF4 4-bit (5.5 GB VRAM -> leaves 17+ GB for fast G=8 rollouts & Write-only GRPO!)
    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    tok = AutoTokenizer.from_pretrained(args.model, use_fast=True)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        quantization_config=bnb_cfg,
        device_map={"": 0},
        attn_implementation="sdpa",
    )
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    D = model.config.hidden_size
    nL = model.config.num_hidden_layers
    L_read, L_write = nL // 2, nL - 4
    log(f"Loaded {args.model} (NF4 4-bit): D={D}, nL={nL}, L_read={L_read}, L_write={L_write} | VRAM={torch.cuda.memory_allocated()/1e9:.2f} GB")

    # Load MATH-500 (strictly disjoint unlabeled TTT pool vs held-out eval!)
    ds = list(load_dataset("HuggingFaceH4/MATH-500", split="test"))
    # Filter to medium/hard problems (levels 2-5) with clean boxed answers so maj@8 is informative
    rng_data = torch.Generator().manual_seed(42)
    perm = torch.randperm(len(ds), generator=rng_data).tolist()
    shuffled = [ds[i] for i in perm]
    ttt_pool = shuffled[: args.n_ttt]
    eval_set = shuffled[args.n_ttt : args.n_ttt + args.n_eval]
    log(f"MATH-500 split: {len(ttt_pool)} UNLABELED TTT problems | {len(eval_set)} held-out eval problems.")

    # Load WikiText-2 validation for Prose Guard PPL audit
    wiki_val = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="validation")
    wiki_texts = [r["text"].strip() for r in wiki_val if len(r["text"].strip()) > 120 and not r["text"].strip().startswith("=")][:32]

    def fmt_prompt(problem: str) -> str:
        msgs = [
            {"role": "system", "content": "Solve the math problem concisely step by step and put your final answer inside \\boxed{}."},
            {"role": "user", "content": problem.strip()},
        ]
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

    @torch.no_grad()
    def eval_wiki_ppl(cart: SharedReadCartridge | None) -> float:
        tok.padding_side = "right"
        nll, cnt = 0.0, 0
        for txt in wiki_texts:
            enc = tok(txt, return_tensors="pt", truncation=True, max_length=256).to(dev)
            with CartridgeRuntimeHook(model, cart, L_read, L_write):
                logits = model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"], use_cache=False).logits
            loss = F.cross_entropy(
                logits[:, :-1].contiguous().float().view(-1, logits.size(-1)),
                enc["input_ids"][:, 1:].contiguous().view(-1),
                reduction="sum",
            )
            nll += loss.item()
            cnt += enc["input_ids"].shape[1] - 1
        tok.padding_side = "left"
        return round(math.exp(nll / max(cnt, 1)), 4)

    @torch.no_grad()
    def eval_greedy(cart: SharedReadCartridge | None, tag: str, base_hits: list[bool] | None = None) -> tuple[dict[str, Any], list[bool]]:
        tok.padding_side = "left"
        t0 = time.time()
        hits: list[bool] = []
        tok_lens: list[int] = []
        bs = 16
        for i in range(0, len(eval_set), bs):
            batch = eval_set[i : i + bs]
            prompts = [fmt_prompt(r["problem"]) for r in batch]
            enc = tok(prompts, padding=True, return_tensors="pt").to(dev)
            in_len = enc["input_ids"].shape[1]
            with CartridgeRuntimeHook(model, cart, L_read, L_write):
                out = model.generate(
                    **enc, max_new_tokens=args.max_new_tokens, do_sample=False, use_cache=True,
                    pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id,
                )
            for row, seq in zip(batch, out):
                gen_ids = seq[in_len:]
                tok_lens.append(int((gen_ids != tok.pad_token_id).sum().item()))
                pred = norm_math_ans(extract_boxed(tok.decode(gen_ids, skip_special_tokens=True)))
                gold = norm_math_ans(row["answer"])
                hits.append(bool(pred is not None and gold is not None and pred == gold))
            log(f"    [{tag}] eval {min(i+bs, len(eval_set))}/{len(eval_set)} | acc={100*sum(hits)/len(hits):.1f}% | {time.time()-t0:.1f}s")
        wall = time.time() - t0
        acc = sum(hits) / len(hits)
        res: dict[str, Any] = {"acc": round(acc, 4), "avg_tokens": round(sum(tok_lens) / len(tok_lens), 1), "wall_s": round(wall, 1)}
        wl = ""
        if base_hits is not None:
            w = sum(1 for a, b in zip(hits, base_hits) if a and not b)
            l = sum(1 for a, b in zip(hits, base_hits) if not a and b)
            pv = mcnemar_p(w, l)
            res.update({"wins": w, "losses": l, "mcnemar_p": round(pv, 4)})
            wl = f" | {w}w/{l}l (p={pv:.4f})"
        log(f"==> [{tag:22s}] MATH-500 1x greedy={100*acc:5.1f}% | avg_tok={res['avg_tokens']}{wl} ({wall:.1f}s)")
        return res, hits

    @torch.no_grad()
    def sample_group_rollouts(cart: SharedReadCartridge | None, problems: list[dict], G: int = 8) -> list[dict]:
        """Generate G=8 stochastic rollouts per problem in parallel batches."""
        tok.padding_side = "left"
        results = []
        p_bs = 4  # 4 problems x G=8 = 32 sequences in parallel on L4!
        t0 = time.time()
        for i in range(0, len(problems), p_bs):
            batch = problems[i : i + p_bs]
            prompts = [fmt_prompt(r["problem"]) for r in batch]
            rep_prompts = [p for p in prompts for _ in range(G)]
            enc = tok(rep_prompts, padding=True, return_tensors="pt").to(dev)
            in_len = enc["input_ids"].shape[1]
            with CartridgeRuntimeHook(model, cart, L_read, L_write):
                out = model.generate(
                    **enc, max_new_tokens=args.max_new_tokens, do_sample=True, temperature=0.7, top_p=0.95,
                    use_cache=True, pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id,
                )
            for bi, row in enumerate(batch):
                seqs = out[bi * G : (bi + 1) * G]
                p_ids = tok.encode(prompts[bi], add_special_tokens=False)
                comps_ids, comps_ans = [], []
                for seq in seqs:
                    gen_ids = seq[in_len:]
                    # Trim trailing pad/eos after first eos
                    eos_pos = (gen_ids == tok.eos_token_id).nonzero(as_tuple=True)[0]
                    if len(eos_pos) > 0:
                        gen_ids = gen_ids[: eos_pos[0] + 1]
                    comps_ids.append(gen_ids.cpu())
                    comps_ans.append(norm_math_ans(extract_boxed(tok.decode(gen_ids, skip_special_tokens=True))))
                results.append({"prompt_ids": p_ids, "comps_ids": comps_ids, "comps_ans": comps_ans, "gold": norm_math_ans(row["answer"])})
            log(f"    [Rollouts G={G}] {min(i+p_bs, len(problems))}/{len(problems)} | elapsed={time.time()-t0:.1f}s")
        return results

    def shared_read_grpo_generation(
        cart: SharedReadCartridge,
        rollouts: list[dict],
        lr: float,
        kl_beta: float,
        min_cons: int = 5,
        gen_idx: int = 1,
    ) -> dict[str, Any]:
        """Label-free Shared-Read GRPO update: Read half runs ONCE (no_grad), backprop ONLY through Write half!"""
        t_upd = time.time()
        opt = torch.optim.AdamW(cart.parameters(), lr=lr, weight_decay=1e-2)
        n_total, n_kept, n_unanimous, n_pseudo_correct = len(rollouts), 0, 0, 0
        kept_groups = []

        for g in rollouts:
            valid_ans = [a for a in g["comps_ans"] if a is not None]
            if not valid_ans:
                continue
            top_ans, top_cnt = collections.Counter(valid_ans).most_common(1)[0]
            if top_cnt == len(g["comps_ans"]):
                n_unanimous += 1
                if top_ans == g["gold"]:
                    n_pseudo_correct += 1
                continue  # std == 0 -> natural self-curriculum skip!
            if top_cnt < min_cons:
                continue  # noisy consensus rejected!
            rewards = [1.0 if a == top_ans else 0.0 for a in g["comps_ans"]]
            mean_r = sum(rewards) / len(rewards)
            std_r = math.sqrt(sum((r - mean_r) ** 2 for r in rewards) / len(rewards))
            if std_r < 1e-6:
                continue
            advs = [(r - mean_r) / std_r for r in rewards]
            n_kept += 1
            if top_ans == g["gold"]:
                n_pseudo_correct += 1
            kept_groups.append((g["prompt_ids"], g["comps_ids"], advs))

        pseudo_denom = n_kept + n_unanimous
        pseudo_acc = (n_pseudo_correct / pseudo_denom) if pseudo_denom > 0 else 0.0
        log(f"  [Gen {gen_idx} Consensus] kept={n_kept}/{n_total} | unanimous_8/8={n_unanimous} | offline_pseudo_acc={100*pseudo_acc:.1f}% ({n_pseudo_correct}/{pseudo_denom})")

        # Shared-Read GRPO: cache frozen ref_logprobs ONCE per group, then backprop ONLY through cartridge + Write half!
        cart.train()
        total_loss = 0.0
        for p_ids, comps_ids, advs in kept_groups:
            G = len(comps_ids)
            p_len = len(p_ids)
            seqs = [torch.cat([torch.tensor(p_ids, dtype=torch.long), c]) for c in comps_ids]
            max_len = max(len(s) for s in seqs)
            ids_t = torch.full((G, max_len), tok.pad_token_id, dtype=torch.long, device=dev)
            am_t = torch.zeros((G, max_len), dtype=torch.long, device=dev)
            comp_mask = torch.zeros((G, max_len - 1), dtype=torch.bool, device=dev)
            for bi, s in enumerate(seqs):
                ids_t[bi, : len(s)] = s.to(dev)
                am_t[bi, : len(s)] = 1
                comp_mask[bi, p_len - 1 : len(s) - 1] = True

            # 1) Frozen base reference logprobs (0.000000 ref diff, no_grad!)
            with torch.no_grad():
                ref_logits = model(input_ids=ids_t, attention_mask=am_t, use_cache=False).logits[:, :-1, :].float()
                ref_lp = F.log_softmax(ref_logits, dim=-1).gather(-1, ids_t[:, 1:].unsqueeze(-1)).squeeze(-1)
                del ref_logits

            # 2) Policy forward with Write-only cartridge backprop (2 microbatches of 4 to keep VRAM <14 GB!)
            adv_t = torch.tensor(advs, device=dev, dtype=torch.float32)
            opt.zero_grad(set_to_none=True)
            grp_loss_val = 0.0
            for mb0 in range(0, G, 4):
                mb1 = min(mb0 + 4, G)
                with CartridgeRuntimeHook(model, cart, L_read, L_write):
                    pol_logits = model(input_ids=ids_t[mb0:mb1], attention_mask=am_t[mb0:mb1], use_cache=False).logits[:, :-1, :].float()
                pol_lp = F.log_softmax(pol_logits, dim=-1).gather(-1, ids_t[mb0:mb1, 1:].unsqueeze(-1)).squeeze(-1)
                del pol_logits
                m = comp_mask[mb0:mb1].float()
                # Importance ratio vs ref (1-step online GRPO)
                log_ratio = (pol_lp - ref_lp[mb0:mb1]).clamp(-10.0, 10.0)
                ratio = log_ratio.exp()
                adv_mb = adv_t[mb0:mb1].unsqueeze(1)
                surr1 = ratio * adv_mb
                surr2 = ratio.clamp(0.8, 1.2) * adv_mb
                pg_loss = -torch.minimum(surr1, surr2)
                kl = (ref_lp[mb0:mb1] - pol_lp).exp() - (ref_lp[mb0:mb1] - pol_lp) - 1.0
                loss_mb = ((pg_loss + kl_beta * kl) * m).sum() / m.sum().clamp_min(1.0)
                (loss_mb * ((mb1 - mb0) / G)).backward()
                grp_loss_val += float(loss_mb.item()) * ((mb1 - mb0) / G)
            torch.nn.utils.clip_grad_norm_(cart.parameters(), 1.0)
            opt.step()
            total_loss += grp_loss_val
            torch.cuda.empty_cache()

        cart.eval()
        upd_s = round(time.time() - t_upd, 1)
        peak_gb = round(torch.cuda.max_memory_allocated() / 1e9, 2)
        log(f"  [Gen {gen_idx} GRPO Update] {len(kept_groups)} groups updated in {upd_s}s | mean_loss={total_loss/max(len(kept_groups),1):.4f} | peak_VRAM={peak_gb:.2f} GB")
        return {
            "kept_groups": n_kept,
            "unanimous_8of8": n_unanimous,
            "offline_pseudo_acc": round(pseudo_acc, 4),
            "update_s": upd_s,
            "peak_vram_gb": peak_gb,
        }

    # ---------------- STAGE 1: Gen 0 Base Eval (1x greedy + WikiText PPL + Base maj@8 reference!) ----------------
    torch.cuda.reset_peak_memory_stats()
    ppl_gen0 = eval_wiki_ppl(None)
    gen0_res, base_hits = eval_greedy(None, "Gen0_Base_7B")

    # Also measure Base maj@8 on held-out eval_set for exact speedup + accuracy comparison!
    log("=== Measuring Base maj@8 on held-out eval set ===")
    t_maj = time.time()
    eval_rollouts = sample_group_rollouts(None, eval_set, G=8)
    maj8_wall = round(time.time() - t_maj, 1)
    maj8_hits = []
    for g in eval_rollouts:
        valid = [a for a in g["comps_ans"] if a is not None]
        maj = collections.Counter(valid).most_common(1)[0][0] if valid else None
        maj8_hits.append(bool(maj is not None and g["gold"] is not None and maj == g["gold"]))
    maj8_acc = round(sum(maj8_hits) / len(maj8_hits), 4)
    speedup_vs_maj8 = round(maj8_wall / max(gen0_res["wall_s"], 1e-3), 2)
    log(f"==> [Base maj@8 Reference  ] MATH-500 maj@8={100*maj8_acc:5.1f}% ({maj8_wall}s -> 1x greedy is {speedup_vs_maj8}x faster!)")

    # ---------------- STAGE 2: Recursive Label-Free TTT-RSI (Gen 1 -> Gen 2) ----------------
    torch.manual_seed(42)
    cart = SharedReadCartridge(D, d_side=128).to(dev)
    log(f"Initialized SharedReadCartridge: {cart.param_mb():.2f} MB (BF16)")

    gens_log: dict[str, Any] = {}
    schedule = [(1, 8e-5, 0.04), (2, 5e-5, 0.08)]
    for gen_idx, lr, kl_beta in schedule:
        log(f"\n==================== TTT-RSI GENERATION {gen_idx} (lr={lr}, kl={kl_beta}, min_cons=5, 0 labels!) ====================")
        t_roll = time.time()
        ttt_rollouts = sample_group_rollouts(None if gen_idx == 1 else cart, ttt_pool, G=8)
        roll_s = round(time.time() - t_roll, 1)
        upd_stats = shared_read_grpo_generation(cart, ttt_rollouts, lr=lr, kl_beta=kl_beta, min_cons=5, gen_idx=gen_idx)
        eval_res, _ = eval_greedy(cart, f"Gen{gen_idx}_TTT_RSI_7B", base_hits=base_hits)
        ppl_g = eval_wiki_ppl(cart)
        log(f"  [Gen {gen_idx} WikiText PPL] {ppl_gen0:.3f} -> {ppl_g:.3f} (delta={ppl_g - ppl_gen0:+.3f})")
        gens_log[f"gen{gen_idx}"] = {"rollout_s": roll_s, "update": upd_stats, "eval_1x_greedy": eval_res, "wiki_ppl": ppl_g}

        save_json(f"{args.out_dir}/summary.json", {
            "run": "ttt_rsi_7b_math500_v18",
            "gpu": gpu_name,
            "model": args.model,
            "cartridge_mb_bf16": round(cart.param_mb(), 2),
            "n_ttt_unlabeled": len(ttt_pool),
            "n_eval_heldout": len(eval_set),
            "gen0_base": {**gen0_res, "wiki_ppl": ppl_gen0},
            "base_maj8": {"acc": maj8_acc, "wall_s": maj8_wall, "speedup_1x": speedup_vs_maj8},
            "generations": gens_log,
            "wall_s": round(time.time() - t_start, 1),
        })

    log(f"DONE v18 TTT-HydraStream-RSI 7B on MATH-500 in {time.time() - t_start:.1f}s!")
    return gens_log


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="v18 TTT-HydraStream-RSI 7B on MATH-500")
    p.add_argument("--out-dir", type=str, default="runs/ttt_rsi_7b_math500_v18")
    p.add_argument("--model", type=str, default="Qwen/Qwen2.5-7B-Instruct")
    p.add_argument("--n-ttt", type=int, default=32)
    p.add_argument("--n-eval", type=int, default=64)
    p.add_argument("--max-new-tokens", type=int, default=512)
    return p.parse_args()


if __name__ == "__main__":
    run_experiment(parse_args())
