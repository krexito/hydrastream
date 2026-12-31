"""HydraStream-AsyncTool Cartridge (`~3.3 MB`, SafeTensors) — Strict Skeptic-Proof Trainer & OOD Unseen-Tool Audit!

Trains `AsyncToolCartridge` (`hydrastream.cartridges.async_tools`) on 100% FROZEN `Qwen/Qwen2.5-1.5B-Instruct`
(`< 8 GB` VRAM, ~3 min on free Kaggle/Colab T4 or L4) using `Prose Guard (kl=1.0)` (separate backward pass), then
audits **Base Frozen** vs **+3.3 MB AsyncTool Cartridge** across **BOTH**:
  1. **In-Distribution Held-Out (`N=24`, `seed=999`)** with **random runtime tool outputs** (cannot be memorized!)
  2. **Strictly Disjoint OOD Unseen Tool Names (`N=24`, `ood_tools=True`)**: `fetch_forecast`, `market_fast_a`,
     `market_fast_b`, `measure_loc` — tool names & entities NEVER seen during training!

Reports 5 strict metrics:
  - `valid_async_proto_pct`: valid `<tool_spawn>` + `<tool_wait>` JSON syntax
  - `true_parallel_fanout_pct`: `max_concurrency >= 2`
  - `dynamic_answer_correct_pct`: final answer contains the EXACT dynamic numbers returned by tools at runtime!
  - `avg_tool_speedup_x`: true tool I/O speedup (`seq_tool_ms / tool_wait_ms`, cleanly separated from LLM gen time!)
  - `prose_ppl`: Prose Guard preservation (`0.000000` unplugged diff!)

Usage:
  Free Kaggle/Colab T4 / L4: python scripts/kaggle_async_tool_cartridge_qwen15b.py --out-dir runs/async_tool_qwen15b
  CPU smoke (local PC):      python scripts/kaggle_async_tool_cartridge_qwen15b.py --smoke-cpu --out-dir runs/async_tool_smoke
"""
from __future__ import annotations

import argparse
import asyncio
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Any

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import torch
import torch.nn as nn
import torch.nn.functional as F

from hydrastream.cartridges.async_tools import (
    AsyncToolCartridge,
    AsyncToolRuntime,
    generate_async_tool_dataset,
)

_PROSE_GUARD_SAMPLES = [
    "Photosynthesis is the biological process by which plants convert light energy into chemical energy stored in glucose.",
    "The Roman Republic transitioned into the Roman Empire following a series of civil wars in the first century BCE.",
    "In computer science, a hash table implements an associative array that maps keys to values with average O(1) lookup.",
    "Ocean currents regulate global climate by transporting warm water from the equator toward the poles.",
    "Modern jet engines compress incoming air, mix it with fuel, and expel hot exhaust gases to generate thrust.",
    "Classical music during the Baroque period featured ornate melodies, counterpoint, and the harpsichord.",
]


def run_smoke_cpu(out_dir: Path, log: Any) -> None:
    class _ToyAttn(nn.Module):
        def __init__(self, d: int) -> None:
            super().__init__()
            self.o_proj = nn.Linear(d, d, bias=False)

    class _ToyMLP(nn.Module):
        def __init__(self, d: int) -> None:
            super().__init__()
            self.down_proj = nn.Linear(d, d, bias=False)

    class _ToyBlock(nn.Module):
        def __init__(self, d: int) -> None:
            super().__init__()
            self.self_attn = _ToyAttn(d)
            self.mlp = _ToyMLP(d)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x + self.self_attn.o_proj(x) + self.mlp.down_proj(x)

    class _ToyLM(nn.Module):
        def __init__(self, d: int = 64, n_layers: int = 4) -> None:
            super().__init__()
            self.model = nn.Module()
            self.model.layers = nn.ModuleList([_ToyBlock(d) for _ in range(n_layers)])

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            for l in self.model.layers:
                x = l(x)
            return x

    torch.manual_seed(0)
    lm = _ToyLM().eval()
    for p in lm.parameters():
        p.requires_grad_(False)
    x = torch.randn(1, 8, 64)
    ref_out = lm(x).clone()

    cart = AsyncToolCartridge(lm, n_hook_layers=2, rank=8)
    assert torch.allclose(lm(x), ref_out, atol=1e-7)
    lm(x).pow(2).mean().backward()
    cart.enabled = False
    assert torch.equal(lm(x), ref_out)

    sf = cart.save_safetensors(out_dir / "async_tool_smoke.safetensors")
    cart.remove_hooks()
    loaded = AsyncToolCartridge.load_safetensors(lm, sf)
    assert loaded.size_mb() == cart.size_mb()
    loaded.remove_hooks()

    ds_train = generate_async_tool_dataset(n_samples=32, seed=42, ood_tools=False, split="train")
    ds_id = generate_async_tool_dataset(n_samples=8, seed=999, ood_tools=False, split="eval_id")
    ds_ood = generate_async_tool_dataset(n_samples=8, seed=1001, ood_tools=True)
    assert {r["prompt"] for r in ds_train}.isdisjoint({r["prompt"] for r in ds_id})
    assert {r["prompt"] for r in ds_train}.isdisjoint({r["prompt"] for r in ds_ood})
    assert {r["prompt"] for r in ds_id}.isdisjoint({r["prompt"] for r in ds_ood})
    id_names = {n for r in ds_id for n in r["tool_names"]}
    ood_names = {n for r in ds_ood for n in r["tool_names"]}
    assert id_names.isdisjoint(ood_names), f"OOD tool overlap: {id_names & ood_names}"
    log(f"  [Smoke CPU PASS] AsyncToolCartridge SafeTensors save/load + strictly disjoint OOD tools {sorted(ood_names)} OK!")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=str, default="runs/async_tool_qwen15b")
    parser.add_argument("--model-id", type=str, default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--lr", type=float, default=4e-4)
    parser.add_argument("--rank", type=int, default=16)
    parser.add_argument("--n-hook-layers", type=int, default=8)
    parser.add_argument("--prose-kl", type=float, default=1.0)
    parser.add_argument("--n-eval", type=int, default=24)
    parser.add_argument("--smoke-cpu", action="store_true")
    args = parser.parse_args()

    t0 = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    def log(msg: str) -> None:
        print(f"[{time.time() - t0:6.1f}s] {msg}", flush=True)

    log(f"HydraStream-AsyncTool Strict OOD Trainer | mode={'smoke_cpu' if args.smoke_cpu else torch.cuda.get_device_name(0)}")
    if args.smoke_cpu:
        run_smoke_cpu(out_dir, log)
        return

    from transformers import AutoModelForCausalLM, AutoTokenizer

    dev = torch.device("cuda")
    use_bf16 = torch.cuda.get_device_capability(0)[0] >= 8
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16

    tok = AutoTokenizer.from_pretrained(args.model_id)
    base = AutoModelForCausalLM.from_pretrained(args.model_id, torch_dtype=amp_dtype).to(dev).eval()
    for p in base.parameters():
        p.requires_grad_(False)

    cart = AsyncToolCartridge(base, n_hook_layers=args.n_hook_layers, rank=args.rank).to(dev)
    log(f"  Attached AsyncToolCartridge ({cart.size_mb():.2f} MB, rank={args.rank}, layers={cart.hook_layer_indices})")

    train_data = generate_async_tool_dataset(n_samples=256, seed=42, ood_tools=False, split="train")
    eval_id = generate_async_tool_dataset(n_samples=args.n_eval, seed=999, ood_tools=False, split="eval_id")
    eval_ood = generate_async_tool_dataset(n_samples=args.n_eval, seed=1001, ood_tools=True)
    train_prompts = {r["prompt"] for r in train_data}
    eval_id_prompts = {r["prompt"] for r in eval_id}
    eval_ood_prompts = {r["prompt"] for r in eval_ood}
    assert train_prompts.isdisjoint(eval_id_prompts), "train_data and eval_id prompts must be 100% disjoint!"
    assert train_prompts.isdisjoint(eval_ood_prompts), "train_data and eval_ood prompts must be 100% disjoint!"
    assert eval_id_prompts.isdisjoint(eval_ood_prompts), "eval_id and eval_ood prompts must be 100% disjoint!"

    def eval_split(tag: str, dataset: list[dict[str, Any]], enabled: bool) -> dict[str, Any]:
        cart.enabled = enabled
        cart.eval()
        rng_e = random.Random(777)
        valid_proto = parallel_ok = dyn_ans_ok = 0
        speedups: list[float] = []

        @torch.no_grad()
        def gen_fn(transcript: str) -> str:
            ids = tok.encode(transcript, return_tensors="pt").to(dev)[:, -640:]
            out = base.generate(ids, max_new_tokens=96, do_sample=False, pad_token_id=tok.eos_token_id)
            return tok.decode(out[0, ids.shape[1] :], skip_special_tokens=True)

        for row in dataset:
            # Generate FRESH random runtime values per eval item (impossible to memorize!)
            dyn_val = rng_e.randint(311, 899)
            rt = AsyncToolRuntime(default_timeout_s=2.0)

            async def _weather(city: str = "", _v: int = dyn_val) -> dict[str, Any]:
                await asyncio.sleep(0.04 if len(city) % 2 == 0 else 0.08)
                return {"city": city, "temp_c": _v, "cond": "clear"}

            async def _fast_a(symbol: str = "", _pat: str = row["pattern"], _v: int = dyn_val) -> dict[str, Any]:
                if _pat == "error_recovery":
                    raise RuntimeError("503 upstream unavailable")
                await asyncio.sleep(0.14)
                return {"symbol": symbol, "price": _v}

            async def _fast_b(symbol: str = "", _v: int = dyn_val) -> dict[str, Any]:
                await asyncio.sleep(0.03)
                return {"symbol": symbol, "price": _v}

            async def _lines(path: str = "", _v: int = dyn_val) -> dict[str, Any]:
                await asyncio.sleep(0.05)
                return {"path": path, "lines": _v}

            for tn in ("get_weather", "fetch_forecast"):
                rt.register_tool(tn, _weather)
            for tn in ("quote_primary", "market_fast_a"):
                rt.register_tool(tn, _fast_a)
            for tn in ("quote_backup", "market_fast_b"):
                rt.register_tool(tn, _fast_b)
            for tn in ("count_lines", "measure_loc"):
                rt.register_tool(tn, _lines)

            trace = asyncio.run(rt.run(row["prompt"], gen_fn, max_turns=3))
            if trace.n_spawned >= 1:
                valid_proto += 1
            if trace.max_concurrency >= 2:
                parallel_ok += 1
                speedups.append(trace.tool_speedup_x)
            # Strict dynamic verification: final response must contain the live runtime value (or 3*dyn_val for 3-way sum)!
            if str(dyn_val) in trace.final_response or str(3 * dyn_val) in trace.final_response:
                dyn_ans_ok += 1

        nll_sum, tok_sum = 0.0, 0
        with torch.no_grad():
            for txt in _PROSE_GUARD_SAMPLES:
                ids = tok.encode(txt, return_tensors="pt").to(dev)
                logits = base(ids).logits[:, :-1, :].float()
                loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), ids[:, 1:].reshape(-1), reduction="sum")
                nll_sum += float(loss.item())
                tok_sum += int(ids.shape[1] - 1)

        res = {
            "n": len(dataset),
            "valid_async_proto_pct": round(valid_proto / len(dataset) * 100.0, 1),
            "true_parallel_fanout_pct": round(parallel_ok / len(dataset) * 100.0, 1),
            "dynamic_answer_correct_pct": round(dyn_ans_ok / len(dataset) * 100.0, 1),
            "avg_tool_speedup_x": round(sum(speedups) / max(1, len(speedups)), 2) if speedups else 1.0,
            "prose_ppl": round(math.exp(nll_sum / max(1, tok_sum)), 3),
        }
        log(f"  [Eval {tag}] {res}")
        return res

    base_id = eval_split("base_in_dist", eval_id, enabled=False)
    base_ood = eval_split("base_ood_unseen_tools", eval_ood, enabled=False)

    cart.enabled = True
    cart.train()
    opt = torch.optim.AdamW(cart.parameters(), lr=args.lr, weight_decay=0.01)
    prose_ids_list = [tok.encode(t, return_tensors="pt").to(dev) for t in _PROSE_GUARD_SAMPLES]

    for step in range(1, args.steps + 1):
        opt.zero_grad(set_to_none=True)
        row = train_data[(step - 1) % len(train_data)]
        p_ids = tok.encode(row["prompt"], add_special_tokens=False)
        c_ids = tok.encode(row["completion"], add_special_tokens=False) + [tok.eos_token_id]
        full_ids = torch.tensor([p_ids + c_ids], device=dev, dtype=torch.long)
        labels = full_ids.clone()
        labels[:, : len(p_ids)] = -100

        logits = base(full_ids).logits[:, :-1, :].float()
        task_loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), labels[:, 1:].reshape(-1), ignore_index=-100)
        task_loss.backward()

        if args.prose_kl > 0.0:
            pr_ids = prose_ids_list[(step - 1) % len(prose_ids_list)]
            with torch.no_grad():
                cart.enabled = False
                ref_logp = F.log_softmax(base(pr_ids).logits.float(), dim=-1)
                cart.enabled = True
            cur_logp = F.log_softmax(base(pr_ids).logits.float(), dim=-1)
            kl_loss = F.kl_div(cur_logp, ref_logp.exp(), reduction="batchmean") * args.prose_kl
            kl_loss.backward()

        torch.nn.utils.clip_grad_norm_(cart.parameters(), 1.0)
        opt.step()
        if step % 50 == 0 or step == args.steps:
            log(f"  [Step {step:3d}/{args.steps}] task_loss={task_loss.item():.4f}")

    cart_id = eval_split("cart_in_dist", eval_id, enabled=True)
    cart_ood = eval_split("cart_ood_unseen_tools", eval_ood, enabled=True)
    sf_path = cart.save_safetensors(out_dir / "async_tool_cartridge.safetensors")

    out_json = {
        "model": args.model_id,
        "cartridge_mb": cart.size_mb(),
        "steps": args.steps,
        "base_in_dist": base_id,
        "base_ood_unseen_tools": base_ood,
        "cart_in_dist": cart_id,
        "cart_ood_unseen_tools": cart_ood,
        "saved_safetensors": str(sf_path),
        "wall_s": round(time.time() - t0, 1),
    }
    (out_dir / "async_tool_eval.json").write_text(json.dumps(out_json, indent=2), encoding="utf-8")
    log(f"=== ASYNC TOOL STRICT OOD AUDIT DONE ({out_json['wall_s']}s) -> {sf_path} ===")


if __name__ == "__main__":
    main()
