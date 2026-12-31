"""Unit tests for `HydraStream-AsyncTool` (`AsyncToolRuntime`, `AsyncToolCartridge`, OOD dataset)."""
from __future__ import annotations

import asyncio
import time
from pathlib import Path

import torch
import torch.nn as nn

from hydrastream.cartridges import (
    AsyncToolCartridge,
    AsyncToolRuntime,
    generate_async_tool_dataset,
    parse_async_actions,
)


def test_parallel_3way_speedup_separated_from_llm_gen() -> None:
    rt = AsyncToolRuntime(default_timeout_s=5.0)

    async def delayed_fetch(city: str, delay_s: float) -> dict[str, object]:
        await asyncio.sleep(delay_s)
        return {"city": city, "ok": True}

    rt.register_tool("fetch", delayed_fetch)
    step = {"i": 0}

    def slow_fake_model(transcript: str) -> str:
        step["i"] += 1
        time.sleep(0.08)  # Simulate slow LLM generation — MUST NOT distort `tool_speedup_x`!
        if step["i"] == 1:
            return (
                '<tool_spawn id="t1" name="fetch">{"city": "Buenos Aires", "delay_s": 0.14}</tool_spawn>\n'
                '<tool_spawn id="t2" name="fetch">{"city": "Madrid", "delay_s": 0.10}</tool_spawn>\n'
                '<tool_spawn id="t3" name="fetch">{"city": "Tokyo", "delay_s": 0.04}</tool_spawn>\n'
                '<tool_wait ids="all"/>'
            )
        assert '<tool_result id="t1" status="ok">' in transcript
        assert '<tool_result id="t2" status="ok">' in transcript
        assert '<tool_result id="t3" status="ok">' in transcript
        return "All 3 cities fetched concurrently!"

    trace = asyncio.run(rt.run("User: Fetch 3 cities.\nAssistant: ", slow_fake_model))
    assert trace.final_response == "All 3 cities fetched concurrently!"
    assert trace.n_spawned == 3 and trace.max_concurrency == 3
    assert trace.llm_gen_ms >= 140.0
    assert trace.tool_speedup_x >= 1.6, f"Expected true tool_speedup_x >= 1.6x, got {trace.tool_speedup_x}x"


def test_wait_any_cancel_and_duplicate_id_guard() -> None:
    rt = AsyncToolRuntime(default_timeout_s=5.0, max_concurrent_tools=4)

    async def slow_primary(symbol: str) -> dict[str, object]:
        await asyncio.sleep(3.0)
        return {"symbol": symbol, "price": 999.0}

    async def fast_backup(symbol: str) -> dict[str, object]:
        await asyncio.sleep(0.03)
        return {"symbol": symbol, "price": 142.5}

    rt.register_tool("primary", slow_primary)
    rt.register_tool("backup", fast_backup)
    step = {"i": 0}

    def fake_model(transcript: str) -> str:
        step["i"] += 1
        if step["i"] == 1:
            return (
                '<tool_spawn id="t1" name="primary">{"symbol": "NVDA"}</tool_spawn>\n'
                '<tool_spawn id="t1" name="primary">{"symbol": "DUP"}</tool_spawn>\n'
                '<tool_spawn id="t2" name="backup">{"symbol": "NVDA"}</tool_spawn>\n'
                '<tool_wait ids="any"/>'
            )
        if step["i"] == 2:
            assert "Duplicate active call_id: t1" in transcript
            assert '<tool_result id="t2" status="ok">' in transcript
            return '<tool_cancel id="t1"/>'
        assert '<tool_result id="t1" status="cancelled">' in transcript
        return "NVDA is $142.5 (cancelled slow primary)."

    trace = asyncio.run(rt.run("User: Race quotes.\nAssistant: ", fake_model))
    assert trace.cancelled_ids == ["t1"]
    assert trace.wall_ms < 500.0
    assert "142.5" in trace.final_response


def test_error_resilience_and_disjoint_ood_dataset() -> None:
    rt = AsyncToolRuntime(default_timeout_s=2.0)
    rt.register_tool("ok_tool", lambda x: {"double": x * 2})
    step = {"i": 0}

    def fake_model(transcript: str) -> str:
        step["i"] += 1
        if step["i"] == 1:
            return (
                '<tool_spawn id="bad1" name="missing_tool">{}</tool_spawn>\n'
                '<tool_spawn id="bad2" name="ok_tool">{not valid json}</tool_spawn>\n'
                '<tool_spawn id="good" name="ok_tool">{"x": 21}</tool_spawn>\n'
                '<tool_wait ids="all"/>'
            )
        assert '<tool_result id="bad1" status="error">' in transcript
        assert '<tool_result id="bad2" status="error">' in transcript
        assert '<tool_result id="good" status="ok">{"double": 42}</tool_result>' in transcript
        return "Recovered cleanly: 42"

    trace = asyncio.run(rt.run("User: Test errors.\nAssistant: ", fake_model))
    assert trace.final_response == "Recovered cleanly: 42"

    ds_train = generate_async_tool_dataset(n_samples=256, seed=42, ood_tools=False, split="train")
    ds_eval_id = generate_async_tool_dataset(n_samples=32, seed=999, ood_tools=False, split="eval_id")
    ds_ood = generate_async_tool_dataset(n_samples=32, seed=1001, ood_tools=True)
    assert {r["pattern"] for r in ds_train} == {"parallel_ooo", "race_and_cancel", "fanout_3way", "error_recovery"}
    assert {r["pattern"] for r in ds_eval_id} == {"parallel_ooo", "race_and_cancel", "fanout_3way", "error_recovery"}
    train_tools = {t for r in ds_train for t in r["tool_names"]}
    eval_id_tools = {t for r in ds_eval_id for t in r["tool_names"]}
    ood_tools = {t for r in ds_ood for t in r["tool_names"]}
    assert train_tools == eval_id_tools
    assert train_tools.isdisjoint(ood_tools)
    train_prompts = {r["prompt"] for r in ds_train}
    eval_id_prompts = {r["prompt"] for r in ds_eval_id}
    ood_prompts = {r["prompt"] for r in ds_ood}
    assert train_prompts.isdisjoint(eval_id_prompts)
    assert train_prompts.isdisjoint(ood_prompts)
    assert eval_id_prompts.isdisjoint(ood_prompts)
    for row in ds_train[:16] + ds_eval_id + ds_ood:
        acts = parse_async_actions(row["completion"])
        assert any(a.kind == "spawn" for a in acts) and any(a.kind == "wait" for a in acts)


def test_async_tool_cartridge_safetensors_roundtrip_and_zero_unplugged_diff(tmp_path: Path) -> None:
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

    torch.manual_seed(11)
    lm = _ToyLM().eval()
    for p in lm.parameters():
        p.requires_grad_(False)
    x = torch.randn(1, 6, 64)
    base_out = lm(x).clone()

    cart = AsyncToolCartridge(lm, n_hook_layers=2, rank=8)
    # Give non-zero weights so enabled != base_out
    with torch.no_grad():
        for adp in cart.adapters.values():
            adp.up.weight.fill_(0.05)
    out_a = lm(x).clone()
    assert not torch.allclose(out_a, base_out)

    cart.enabled = False
    assert torch.equal(lm(x), base_out)  # 0.000000 unplugged diff!

    sf_path = tmp_path / "async_cart.safetensors"
    cart.save_safetensors(sf_path)
    cart.remove_hooks()

    loaded = AsyncToolCartridge.load_safetensors(lm, sf_path)
    out_b = lm(x).clone()
    assert torch.allclose(out_a, out_b, atol=2e-2)  # fp32 -> fp16 SafeTensors precision
    loaded.remove_hooks()
    loaded2 = AsyncToolCartridge.load_safetensors(lm, sf_path)
    assert torch.equal(out_b, lm(x))  # bit-exact deterministic fp16 reload
    loaded2.remove_hooks()
