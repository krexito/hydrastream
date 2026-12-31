"""HydraStream-AsyncTool: Production-hardened `asyncio` tool runtime, `~3.3 MB` SafeTensors cartridge, & OOD eval.

Enables local frozen LLMs (`1.5B-7B` + pluggable `~3.3 MB` SafeTensors cartridge with `Prose Guard`) to issue
**concurrent, non-blocking tool calls**, handle **out-of-order results**, wait selectively (`all` / `any` / IDs),
and cancel slow redundant tasks with `0.000000` unplugged diff:
  - `<tool_spawn id="t1" name="search">{"query": "..."}</tool_spawn>`
  - `<tool_wait ids="t1,t2"/>` (or `ids="all"` / `ids="any"`)
  - `<tool_cancel id="t1"/>`
  - Runtime returns: `<tool_result id="t2" status="ok">...</tool_result>`
"""
from __future__ import annotations

import asyncio
import inspect
import json
import math
import random
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Awaitable, Callable

import torch
import torch.nn as nn

_SPAWN_RE = re.compile(
    r'<tool_spawn\s+id=["\']([^"\']+)["\']\s+name=["\']([^"\']+)["\']\s*>(.*?)</tool_spawn>',
    flags=re.DOTALL,
)
_WAIT_RE = re.compile(r'<tool_wait\s+ids=["\']([^"\']+)["\']\s*/?>')
_CANCEL_RE = re.compile(r'<tool_cancel\s+id=["\']([^"\']+)["\']\s*/?>')


@dataclass
class ToolAction:
    kind: str  # "spawn" | "wait" | "cancel"
    call_id: str = ""
    name: str = ""
    raw_args: str = ""
    wait_ids: list[str] = field(default_factory=list)


@dataclass
class AsyncToolTrace:
    final_response: str
    turns: int
    n_spawned: int
    max_concurrency: int
    out_of_order_deliveries: int
    cancelled_ids: list[str]
    wall_ms: float
    llm_gen_ms: float
    tool_wait_ms: float
    seq_tool_ms: float
    events: list[dict[str, Any]] = field(default_factory=list)

    @property
    def tool_speedup_x(self) -> float:
        """True tool I/O wall-clock speedup (`seq_tool_ms / tool_wait_ms`, separated from LLM generation time)."""
        if self.tool_wait_ms <= 0.0:
            return 1.0
        return round(self.seq_tool_ms / max(self.tool_wait_ms, 1e-3), 2)

    @property
    def speedup_x(self) -> float:
        return self.tool_speedup_x


def parse_async_actions(text: str) -> list[ToolAction]:
    """Parses `<tool_spawn>`, `<tool_cancel>`, and `<tool_wait>` tags in exact emission order."""
    found: list[tuple[int, ToolAction]] = []
    for m in _SPAWN_RE.finditer(text):
        found.append((m.start(), ToolAction(kind="spawn", call_id=m.group(1).strip(), name=m.group(2).strip(), raw_args=m.group(3).strip())))
    for m in _CANCEL_RE.finditer(text):
        found.append((m.start(), ToolAction(kind="cancel", call_id=m.group(1).strip())))
    for m in _WAIT_RE.finditer(text):
        ids = [x.strip() for x in m.group(1).split(",") if x.strip()]
        found.append((m.start(), ToolAction(kind="wait", wait_ids=ids)))
    found.sort(key=lambda pair: pair[0])
    return [a for _, a in found]


def format_tool_result(call_id: str, status: str, payload: Any) -> str:
    body = payload if isinstance(payload, str) else json.dumps(payload, ensure_ascii=False)
    return f'<tool_result id="{call_id}" status="{status}">{body}</tool_result>'


class AsyncToolRuntime:
    """Production-hardened `asyncio` execution engine for concurrent LLM tool calls with duplicate-ID & concurrency guards."""

    def __init__(self, default_timeout_s: float = 10.0, max_concurrent_tools: int = 16) -> None:
        self.default_timeout_s = default_timeout_s
        self.max_concurrent_tools = max(1, max_concurrent_tools)
        self._tools: dict[str, Callable[..., Any]] = {}

    def register_tool(self, name: str, fn: Callable[..., Any]) -> None:
        self._tools[name] = fn

    async def _exec_one(
        self, call_id: str, name: str, raw_args: str, sem: asyncio.Semaphore
    ) -> tuple[str, str, Any, float]:
        t0 = time.perf_counter()
        if name not in self._tools:
            return call_id, "error", f"Unknown tool: {name}", (time.perf_counter() - t0) * 1000.0
        try:
            kwargs = json.loads(raw_args) if raw_args else {}
            if not isinstance(kwargs, dict):
                return call_id, "error", "Tool arguments must be a JSON object", (time.perf_counter() - t0) * 1000.0
        except json.JSONDecodeError as e:
            return call_id, "error", f"Invalid JSON args: {e}", (time.perf_counter() - t0) * 1000.0

        fn = self._tools[name]
        try:
            async with sem:
                if inspect.iscoroutinefunction(fn):
                    res = await asyncio.wait_for(fn(**kwargs), timeout=self.default_timeout_s)
                else:
                    res = await asyncio.wait_for(asyncio.to_thread(fn, **kwargs), timeout=self.default_timeout_s)
            return call_id, "ok", res, (time.perf_counter() - t0) * 1000.0
        except asyncio.TimeoutError:
            return call_id, "timeout", f"Timed out after {self.default_timeout_s}s", (time.perf_counter() - t0) * 1000.0
        except asyncio.CancelledError:
            raise
        except Exception as e:
            return call_id, "error", str(e), (time.perf_counter() - t0) * 1000.0

    async def run(
        self,
        prompt: str,
        generate_fn: Callable[[str], str | Awaitable[str]],
        max_turns: int = 8,
    ) -> AsyncToolTrace:
        """Runs an interactive async agent loop with accurate `llm_gen_ms` vs `tool_wait_ms` telemetry."""
        t_start = time.perf_counter()
        sem = asyncio.Semaphore(self.max_concurrent_tools)
        transcript = prompt
        pending: dict[str, asyncio.Task[tuple[str, str, Any, float]]] = {}
        spawn_order: list[str] = []
        completed_order: list[str] = []
        cancelled_ids: list[str] = []
        events: list[dict[str, Any]] = []
        max_concurrency = 0
        llm_gen_ms = 0.0
        tool_wait_ms = 0.0
        seq_tool_ms = 0.0
        final_response = ""
        turn = 0

        try:
            for turn in range(1, max_turns + 1):
                t_g0 = time.perf_counter()
                raw_out = generate_fn(transcript)
                out = await raw_out if inspect.isawaitable(raw_out) else raw_out
                llm_gen_ms += (time.perf_counter() - t_g0) * 1000.0
                transcript += out
                actions = parse_async_actions(out)

                delivered_now: list[str] = []
                for cid, task in list(pending.items()):
                    if task.done():
                        pending.pop(cid)
                        if task.cancelled():
                            delivered_now.append(format_tool_result(cid, "cancelled", "cancelled"))
                        else:
                            _, status, payload, dur_ms = task.result()
                            seq_tool_ms += dur_ms
                            completed_order.append(cid)
                            delivered_now.append(format_tool_result(cid, status, payload))
                            events.append({"turn": turn, "event": "result", "id": cid, "status": status, "ms": round(dur_ms, 1)})

                wait_actions: list[ToolAction] = []
                for act in actions:
                    if act.kind == "spawn":
                        if act.call_id in pending:
                            delivered_now.append(format_tool_result(act.call_id, "error", f"Duplicate active call_id: {act.call_id}"))
                            events.append({"turn": turn, "event": "duplicate_id", "id": act.call_id})
                            continue
                        task = asyncio.create_task(self._exec_one(act.call_id, act.name, act.raw_args, sem))
                        pending[act.call_id] = task
                        spawn_order.append(act.call_id)
                        max_concurrency = max(max_concurrency, len(pending))
                        events.append({"turn": turn, "event": "spawn", "id": act.call_id, "name": act.name})
                    elif act.kind == "cancel":
                        t_cancel = pending.pop(act.call_id, None)
                        if t_cancel is not None and not t_cancel.done():
                            t_cancel.cancel()
                            try:
                                await t_cancel
                            except asyncio.CancelledError:
                                pass
                            cancelled_ids.append(act.call_id)
                            delivered_now.append(format_tool_result(act.call_id, "cancelled", "cancelled by model"))
                            events.append({"turn": turn, "event": "cancel", "id": act.call_id})
                    elif act.kind == "wait":
                        wait_actions.append(act)

                for wact in wait_actions:
                    if not pending:
                        continue
                    t_w0 = time.perf_counter()
                    if wact.wait_ids == ["any"]:
                        done, _ = await asyncio.wait(list(pending.values()), return_when=asyncio.FIRST_COMPLETED)
                        target_tasks = list(done)
                    elif wact.wait_ids == ["all"]:
                        done, _ = await asyncio.wait(list(pending.values()), return_when=asyncio.ALL_COMPLETED)
                        target_tasks = list(done)
                    else:
                        wanted = [pending[cid] for cid in wact.wait_ids if cid in pending]
                        if wanted:
                            done, _ = await asyncio.wait(wanted, return_when=asyncio.ALL_COMPLETED)
                            target_tasks = list(done)
                        else:
                            target_tasks = []
                    tool_wait_ms += (time.perf_counter() - t_w0) * 1000.0

                    for t_done in target_tasks:
                        cid_hit = next((k for k, v in pending.items() if v is t_done), None)
                        if cid_hit is not None:
                            pending.pop(cid_hit)
                        if t_done.cancelled():
                            if cid_hit:
                                delivered_now.append(format_tool_result(cid_hit, "cancelled", "cancelled"))
                        else:
                            cid_res, status, payload, dur_ms = t_done.result()
                            seq_tool_ms += dur_ms
                            completed_order.append(cid_res)
                            delivered_now.append(format_tool_result(cid_res, status, payload))
                            events.append({"turn": turn, "event": "result", "id": cid_res, "status": status, "ms": round(dur_ms, 1)})

                if delivered_now:
                    transcript += "\n" + "\n".join(delivered_now) + "\n"
                    continue

                if not actions:
                    final_response = out.strip()
                    break
            else:
                final_response = out.strip()
        finally:
            for _, task in list(pending.items()):
                if not task.done():
                    task.cancel()
                    try:
                        await task
                    except asyncio.CancelledError:
                        pass

        rank = {cid: i for i, cid in enumerate(spawn_order)}
        ooo = 0
        max_seen = -1
        for cid in completed_order:
            r = rank.get(cid, -1)
            if r < max_seen:
                ooo += 1
            else:
                max_seen = r

        wall_ms = (time.perf_counter() - t_start) * 1000.0
        return AsyncToolTrace(
            final_response=final_response,
            turns=turn,
            n_spawned=len(spawn_order),
            max_concurrency=max_concurrency,
            out_of_order_deliveries=ooo,
            cancelled_ids=cancelled_ids,
            wall_ms=round(wall_ms, 2),
            llm_gen_ms=round(llm_gen_ms, 2),
            tool_wait_ms=round(tool_wait_ms, 2),
            seq_tool_ms=round(seq_tool_ms, 2),
            events=events,
        )


class ResidualCartridgeAdapter(nn.Module):
    """Zero-init low-rank residual adapter (`0.000000` unplugged diff)."""

    def __init__(self, in_features: int, out_features: int, rank: int = 16, alpha: float = 16.0) -> None:
        super().__init__()
        self.down = nn.Linear(in_features, rank, bias=False)
        self.up = nn.Linear(rank, out_features, bias=False)
        self.scale = alpha / float(rank)
        nn.init.normal_(self.down.weight, std=1.0 / math.sqrt(float(rank)))
        nn.init.zeros_(self.up.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.up(self.down(x.to(self.down.weight.dtype))) * self.scale


class AsyncToolCartridge(nn.Module):
    """Pluggable `~3.3 MB` SafeTensors cartridge attaching via forward hooks to any frozen CausalLM."""

    def __init__(self, base_model: nn.Module, n_hook_layers: int = 8, rank: int = 16, alpha: float = 16.0) -> None:
        super().__init__()
        layers = base_model.model.layers
        n_total = len(layers)
        self.n_hook_layers = n_hook_layers
        self.rank = rank
        self.alpha = alpha
        self.hook_layer_indices = list(range(max(0, n_total - n_hook_layers), n_total))
        self.adapters = nn.ModuleDict()
        self.enabled: bool = True
        self._handles: list[Any] = []

        for li in self.hook_layer_indices:
            layer = layers[li]
            for sub_path in ("self_attn.o_proj", "mlp.down_proj"):
                mod = layer
                for part in sub_path.split("."):
                    mod = getattr(mod, part, None)
                    if mod is None:
                        break
                if mod is not None and isinstance(mod, nn.Linear):
                    key = f"L{li}_{sub_path.replace('.', '_')}"
                    self.adapters[key] = ResidualCartridgeAdapter(mod.in_features, mod.out_features, rank=rank, alpha=alpha)

                    def _make_hook(adapter_key: str) -> Any:
                        def _hook(_module: nn.Module, inputs: tuple[torch.Tensor, ...], output: torch.Tensor) -> torch.Tensor:
                            if not self.enabled:
                                return output
                            return output + self.adapters[adapter_key](inputs[0]).to(output.dtype)

                        return _hook

                    self._handles.append(mod.register_forward_hook(_make_hook(key)))

    def size_mb(self) -> float:
        return round(sum(p.numel() for p in self.parameters()) * 2 / (1024.0 * 1024.0), 2)

    def remove_hooks(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()

    def save_safetensors(self, path: str | Path) -> Path:
        """Zero-pickle SafeTensors serialization."""
        from safetensors.torch import save_file

        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        meta = {
            "n_hook_layers": str(self.n_hook_layers),
            "rank": str(self.rank),
            "alpha": str(self.alpha),
            "hook_layers": json.dumps(self.hook_layer_indices),
        }
        state = {k: v.detach().cpu().to(torch.float16).contiguous() for k, v in self.state_dict().items()}
        save_file(state, str(p), metadata=meta)
        return p

    @classmethod
    def load_safetensors(cls, base_model: nn.Module, path: str | Path, device: torch.device | str = "cpu") -> AsyncToolCartridge:
        """Loads a SafeTensors `AsyncToolCartridge` and attaches hooks onto `base_model` with zero pickle."""
        from safetensors import safe_open

        with safe_open(str(path), framework="pt", device="cpu") as f:
            meta = f.metadata() or {}
            cart = cls(
                base_model,
                n_hook_layers=int(meta["n_hook_layers"]),
                rank=int(meta["rank"]),
                alpha=float(meta["alpha"]),
            )
            state = {k: f.get_tensor(k) for k in f.keys()}
            cart.load_state_dict(state, strict=True)
        return cart.to(device=device)


def generate_async_tool_dataset(
    n_samples: int = 32, seed: int = 42, ood_tools: bool = False, split: str = "train"
) -> list[dict[str, Any]]:
    """Generates clean synthetic SFT/eval trajectories.

    - `ood_tools=False, split="train"`: in-distribution tool names + training entities.
    - `ood_tools=False, split="eval_id"`: same in-distribution tool names + strictly disjoint held-out entities (0% prompt overlap with `train`).
    - `ood_tools=True`: strictly disjoint unseen tool names + unseen entities.
    """
    if split not in ("train", "eval_id"):
        raise ValueError(f"Unsupported split={split!r}; expected 'train' or 'eval_id'.")
    rng = random.Random(seed)
    if not ood_tools and split == "train":
        cities = [("Buenos Aires", 24, "sunny"), ("Madrid", 18, "cloudy"), ("Tokyo", 14, "rainy"), ("Seattle", 11, "foggy"), ("Cairo", 31, "clear")]
        stocks = [("NVDA", 142.5), ("AAPL", 228.1), ("MSFT", 419.0), ("GOOG", 189.4), ("AMD", 156.2)]
        files = [("core.py", 312), ("kv_cache.py", 488), ("router.py", 129), ("tests.py", 245)]
        t_weather, t_p1, t_p2, t_lines = "get_weather", "quote_primary", "quote_backup", "count_lines"
    elif not ood_tools and split == "eval_id":
        # Same in-distribution tool names, strictly DISJOINT entities -> 0% prompt overlap with `split="train"`!
        cities = [("Berlin", 16, "windy"), ("Toronto", 12, "overcast"), ("Sydney", 23, "clear"), ("Dublin", 10, "drizzly"), ("Prague", 15, "partly cloudy")]
        stocks = [("ORCL", 174.3), ("CRM", 296.5), ("ADBE", 512.0), ("AVGO", 181.7), ("QCOM", 168.9)]
        files = [("server.py", 418), ("worker.py", 264), ("client.py", 187), ("config.py", 152)]
        t_weather, t_p1, t_p2, t_lines = "get_weather", "quote_primary", "quote_backup", "count_lines"
    else:
        # Strictly DISJOINT tool names & entities never seen during training!
        cities = [("Lisbon", 21, "breezy"), ("Seoul", 9, "crisp"), ("Lima", 19, "misty"), ("Oslo", 4, "snowy"), ("Rome", 26, "bright")]
        stocks = [("META", 585.2), ("TSLA", 244.8), ("AMZN", 205.6), ("NFLX", 712.0), ("INTC", 29.4)]
        files = [("engine.rs", 614), ("planner.go", 278), ("index.ts", 193), ("schema.sql", 142)]
        t_weather, t_p1, t_p2, t_lines = "fetch_forecast", "market_fast_a", "market_fast_b", "measure_loc"

    samples: list[dict[str, Any]] = []
    for i in range(n_samples):
        kind = i % 4
        if kind == 0:
            (c1, t1_val, w1), (c2, t2_val, w2) = rng.sample(cities, 2)
            prompt = (
                f"Tools: {t_weather}(city)\n"
                f"User: Compare the weather in {c1} and {c2} concurrently.\nAssistant: "
            )
            completion = (
                f'<tool_spawn id="t1" name="{t_weather}">{{"city": "{c1}"}}</tool_spawn>\n'
                f'<tool_spawn id="t2" name="{t_weather}">{{"city": "{c2}"}}</tool_spawn>\n'
                f'<tool_wait ids="t1,t2"/>\n'
                f'<tool_result id="t2" status="ok">{{"temp_c": {t2_val}, "cond": "{w2}"}}</tool_result>\n'
                f'<tool_result id="t1" status="ok">{{"temp_c": {t1_val}, "cond": "{w1}"}}</tool_result>\n'
                f"{c1} is {t1_val}C ({w1}) while {c2} is {t2_val}C ({w2})."
            )
            samples.append({"pattern": "parallel_ooo", "prompt": prompt, "completion": completion, "expected_tokens": [c1, c2], "tool_names": [t_weather]})
        elif kind == 1:
            sym, price = rng.choice(stocks)
            prompt = (
                f"Tools: {t_p1}(symbol), {t_p2}(symbol)\n"
                f"User: Fetch the fastest live quote for {sym} using both feeds and cancel the slower one.\nAssistant: "
            )
            completion = (
                f'<tool_spawn id="t1" name="{t_p1}">{{"symbol": "{sym}"}}</tool_spawn>\n'
                f'<tool_spawn id="t2" name="{t_p2}">{{"symbol": "{sym}"}}</tool_spawn>\n'
                f'<tool_wait ids="any"/>\n'
                f'<tool_result id="t2" status="ok">{{"price": {price}}}</tool_result>\n'
                f'<tool_cancel id="t1"/>\n'
                f'<tool_result id="t1" status="cancelled">cancelled by model</tool_result>\n'
                f"{sym} is trading at ${price} (primary cancelled)."
            )
            samples.append({"pattern": "race_and_cancel", "prompt": prompt, "completion": completion, "expected_tokens": [sym], "tool_names": [t_p1, t_p2]})
        elif kind == 2:
            picked = rng.sample(files, 3)
            tot_lines = sum(x[1] for x in picked)
            names_str = ", ".join(x[0] for x in picked)
            spawns = "\n".join(
                f'<tool_spawn id="f{k+1}" name="{t_lines}">{{"path": "{fn}"}}</tool_spawn>' for k, (fn, _) in enumerate(picked)
            )
            results = (
                f'<tool_result id="f3" status="ok">{{"lines": {picked[2][1]}}}</tool_result>\n'
                f'<tool_result id="f1" status="ok">{{"lines": {picked[0][1]}}}</tool_result>\n'
                f'<tool_result id="f2" status="ok">{{"lines": {picked[1][1]}}}</tool_result>'
            )
            prompt = (
                f"Tools: {t_lines}(path)\n"
                f"User: Count total lines across {names_str} in parallel.\nAssistant: "
            )
            completion = f'{spawns}\n<tool_wait ids="all"/>\n{results}\nTotal lines across {names_str}: {tot_lines}.'
            samples.append({"pattern": "fanout_3way", "prompt": prompt, "completion": completion, "expected_tokens": [picked[0][0]], "tool_names": [t_lines]})
        else:
            sym, price = rng.choice(stocks)
            prompt = (
                f"Tools: {t_p1}(symbol), {t_p2}(symbol)\n"
                f"User: Check {sym} price; fallback cleanly if primary fails.\nAssistant: "
            )
            completion = (
                f'<tool_spawn id="t1" name="{t_p1}">{{"symbol": "{sym}"}}</tool_spawn>\n'
                f'<tool_wait ids="t1"/>\n'
                f'<tool_result id="t1" status="error">503 upstream unavailable</tool_result>\n'
                f'<tool_spawn id="t2" name="{t_p2}">{{"symbol": "{sym}"}}</tool_spawn>\n'
                f'<tool_wait ids="t2"/>\n'
                f'<tool_result id="t2" status="ok">{{"price": {price}}}</tool_result>\n'
                f"Primary feed failed (503), so I used the backup feed: {sym} is ${price}."
            )
            samples.append({"pattern": "error_recovery", "prompt": prompt, "completion": completion, "expected_tokens": [sym], "tool_names": [t_p1, t_p2]})
    return samples
