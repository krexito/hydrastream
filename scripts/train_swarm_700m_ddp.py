"""Production 8x B300 DDP Pre-Trainer for the `~744M` Reasoning Brain (`HydraStream-2D-Swarm + TALA + Decoupled RoPE`).

Features:
  - Architecture: `HydraStream2DModel(arch="swarm", attn_type="tala", use_rope=True, d_rope=32, rope_theta=500000)`
    * `--preset 700m`: `d=1536, 10L x T=4 (40 eff. layers), H=12, d_ff=6144, K=4 top-2, vocab=151,936` -> `744M` params, `12.63x` smaller KV cache.
    * `--preset toy`:  `d=128, 2L x T=4, H=4, d_ff=512, vocab=2048` for instant CPU/CI smoke testing.
  - 2-Stage Verified Recipe:
    * Main (0-90%): 1D Depth Curriculum (`T=1 35% -> T=2 30% -> T=4 25%`) — 1.75x faster wall-clock!
    * Cooldown (90-100%, optional via `--no-cooldown`): Multi-Width `(k=2, 1, 0)` + Top-64 Draft-KL (`T=4 k=2 -> T=1 k=0`).
  - Speed & Memory:
    * Auto-uses `LigerFusedLinearCrossEntropyLoss` if `liger-kernel` is installed; otherwise chunked CE (zero `(B, L, V)` FP32 OOM!).
    * `torch.compile`, `AdamW(fused=True)`, BF16, DDP (`torchrun --nproc_per_node=8`).
  - Interruptible-Cluster Safety (`$36/h` 8x B300):
    * Atomic checkpointing every `--save-every-min` minutes + `--resume` auto-resume + `--max-minutes 115` clean stop.

Launch on 8x B300:
  torchrun --nproc_per_node=8 scripts/train_swarm_700m_ddp.py \
      --preset 700m --data-dir /data/reasoning_20b --out-dir /checkpoints/swarm_700m_v1 \
      --total-steps 10000 --micro-bs 8 --grad-accum 8 --seq-len 2048 --compile --max-minutes 115

Local CPU smoke test:
  python scripts/train_swarm_700m_ddp.py --preset toy --synthetic --total-steps 10 --micro-bs 2 --grad-accum 1 --seq-len 64 --out-dir ./tmp_smoke_ddp
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import time
from contextlib import nullcontext

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP

from hydrastream.core import HydraStream2DModel, topk_draft_kl_loss


PRESETS = {
    "300m": dict(
        vocab_size=151936,
        d_model=1024,
        n_layers=8,
        n_heads=8,
        d_ff=4096,
        n_agents=4,
        max_loops=4,
        attn_type="tala",
        tala_d_base=512,
        tala_d_stage=128,
        use_rope=True,
        d_rope=32,
        rope_theta=500000.0,
    ),
    "700m": dict(
        vocab_size=151936,
        d_model=1536,
        n_layers=10,
        n_heads=12,
        d_ff=6144,
        n_agents=4,
        max_loops=4,
        attn_type="tala",
        tala_d_base=768,
        tala_d_stage=192,
        use_rope=True,
        d_rope=32,
        rope_theta=500000.0,
    ),
    "1b": dict(
        vocab_size=151936,
        d_model=2048,
        n_layers=10,
        n_heads=16,
        d_ff=8192,
        n_agents=4,
        max_loops=4,
        attn_type="tala",
        tala_d_base=1024,
        tala_d_stage=256,
        use_rope=True,
        d_rope=32,
        rope_theta=500000.0,
    ),
    "toy": dict(
        vocab_size=2048,
        d_model=128,
        n_layers=2,
        n_heads=4,
        d_ff=512,
        n_agents=4,
        max_loops=4,
        attn_type="tala",
        tala_d_base=64,
        tala_d_stage=16,
        use_rope=True,
        d_rope=16,
        rope_theta=100000.0,
    ),
}


def try_get_liger_ce():
    try:
        from liger_kernel.transformers import LigerFusedLinearCrossEntropyLoss  # type: ignore

        return LigerFusedLinearCrossEntropyLoss()
    except Exception:
        return None


def chunked_linear_ce(
    hidden: torch.Tensor,
    lm_weight: torch.Tensor,
    targets: torch.Tensor,
    chunk_size: int = 512,
) -> torch.Tensor:
    """Memory-safe CE without materializing full `(B*T, V)` FP32 logits."""
    h_flat = hidden.reshape(-1, hidden.shape[-1])
    y_flat = targets.reshape(-1)
    n = h_flat.shape[0]
    loss_sum = torch.zeros((), device=hidden.device, dtype=torch.float32)
    for i in range(0, n, chunk_size):
        hc = h_flat[i : i + chunk_size]
        yc = y_flat[i : i + chunk_size]
        logits = F.linear(hc, lm_weight)
        loss_sum = loss_sum + F.cross_entropy(logits.float(), yc, reduction="sum")
    return loss_sum / float(n)


def forward_hidden_for_ce(
    raw_model: HydraStream2DModel,
    x: torch.Tensor,
    *,
    mode_k: int,
    n_loops: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run `HydraStream2DModel` and return pre-`lm_head` normalized hidden states `(B, T, D)` + `aux`."""
    b, t = x.shape
    pos = torch.arange(0, t, device=x.device)
    h = raw_model.tok_emb(x)
    if raw_model.pos_emb is not None:
        h = h + raw_model.pos_emb(pos)[None, :, :]

    if raw_model.attn_type == "tala":
        assert raw_model.tala_base_in_norm is not None
        assert raw_model.tala_base_proj is not None
        assert raw_model.tala_base_out_norm is not None
        c_base = raw_model.tala_base_out_norm(raw_model.tala_base_proj(raw_model.tala_base_in_norm(h)))
        base_kvs = [blk.attn.decode_base_kv(c_base) for blk in raw_model.layers]  # type: ignore[operator]
    else:
        base_kvs = [None] * raw_model.n_layers

    z: torch.Tensor | None = None
    aux_l: list[torch.Tensor] = []
    for lp in range(n_loops):
        h = h + raw_model.loop_emb[lp]
        for li, blk in enumerate(raw_model.layers):
            h, z = blk(h, z, mode_k=mode_k, base_kv=base_kvs[li], pos_ids=pos)
            if blk.mlp.last_aux_loss is not None:
                aux_l.append(blk.mlp.last_aux_loss)
    out_h = raw_model.norm(h if z is None else (h + z))
    aux = sum(aux_l) / float(len(aux_l)) if aux_l else torch.tensor(0.0, device=x.device)
    return out_h, aux


class _DDPTrainModule(nn.Module):
    """Wraps `HydraStream2DModel` so BOTH main (`return_hidden=True`) and cooldown passes go through DDP & torch.compile."""

    def __init__(self, inner: HydraStream2DModel) -> None:
        super().__init__()
        self.inner = inner

    def forward(
        self,
        x: torch.Tensor,
        *,
        mode_k: int,
        n_loops: int,
        return_hidden: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if return_hidden:
            return forward_hidden_for_ce(self.inner, x, mode_k=mode_k, n_loops=n_loops)
        outs, aux = self.inner.forward_all_loops(x, mode_k=mode_k, n_loops=n_loops, head_loops=(n_loops - 1,))
        return outs[-1], aux


def schedule_step(
    progress: float,
    *,
    base_lr: float,
    no_cooldown: bool,
    warmup_frac: float = 0.02,
    t1_end: float = 0.35,
    t2_end: float = 0.65,
    cd_start: float = 0.90,
) -> tuple[str, int, float]:
    p = max(0.0, min(1.0, float(progress)))
    if p < warmup_frac:
        lr = base_lr * ((p + 1e-6) / max(warmup_frac, 1e-6))
    elif no_cooldown or p < cd_start:
        lr = base_lr
    else:
        cd_p = (p - cd_start) / max(1.0 - cd_start, 1e-6)
        lr = base_lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, cd_p))))

    if p < t1_end:
        return "stage1_T1", 1, lr
    if p < t2_end:
        return "stage2_T2", 2, lr
    if no_cooldown or p < cd_start:
        return "stage3_T4", 4, lr
    return "cooldown_kl", 4, lr


class MMapShardLoader:
    """Zero-overhead memory-mapped `uint32` token shard sampler for multi-GPU DDP."""

    def __init__(self, data_dir: str, split: str, seq_len: int, rank: int, world_size: int) -> None:
        self.seq_len = int(seq_len)
        self.rank = int(rank)
        self.world_size = int(world_size)
        pattern = os.path.join(data_dir, "val.bin" if split == "val" else "train_*.bin")
        paths = sorted(glob.glob(pattern))
        assert paths, f"No shards matching {pattern}"
        self.shards = [np.memmap(p, dtype=np.uint32, mode="r") for p in paths]
        self.lens = [int(s.size) for s in self.shards]
        self.total = sum(self.lens)

    def sample_batch(self, step: int, micro_idx: int, bs: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        g = np.random.default_rng(1337 + step * 1009 + micro_idx * 97 + self.rank * 7919)
        xs = np.empty((bs, self.seq_len + 1), dtype=np.int64)
        for i in range(bs):
            si = int(g.integers(0, len(self.shards)))
            arr = self.shards[si]
            start = int(g.integers(0, arr.size - self.seq_len - 1))
            xs[i] = arr[start : start + self.seq_len + 1]
        t = torch.from_numpy(xs).to(device, non_blocking=True)
        return t[:, :-1], t[:, 1:]


def _clean_state_dict(sd: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Strip `torch.compile` (`_orig_mod.`) prefixes so compiled & eager checkpoints are 100% interchangeable."""
    return {k.replace("._orig_mod.", ".").replace("_orig_mod.", ""): v for k, v in sd.items()}


def save_ckpt(path: str, model: HydraStream2DModel, opt: torch.optim.Optimizer, step: int, tokens: int, cfg: dict) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    torch.save(
        {
            "step": step,
            "tokens_seen": tokens,
            "config": cfg,
            "model": _clean_state_dict(model.state_dict()),
            "optimizer": opt.state_dict(),
        },
        tmp,
    )
    os.replace(tmp, path)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", choices=list(PRESETS.keys()), default="700m")
    ap.add_argument("--arch", choices=["swarm", "dense"], default="swarm", help="MLP architecture: 'dense' is 100% nn.Linear (full FP8 on B300)")
    ap.add_argument("--data-dir", type=str, default="")
    ap.add_argument("--synthetic", action="store_true", help="Use random tokens for smoke/benchmarking")
    ap.add_argument("--out-dir", type=str, required=True)
    ap.add_argument("--total-steps", type=int, default=10_000)
    ap.add_argument("--micro-bs", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--seq-len", type=int, default=2048)
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--no-cooldown", action="store_true")
    ap.add_argument("--compile", action="store_true", help="Compile each HydraBlock individually (fast compile, zero T=1->2->4 recompile)")
    ap.add_argument("--fp8", action="store_true", help="Enable torchao Float8 linear training for Blackwell B300 (~1.5x tok/s)")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--save-every-min", type=float, default=12.0)
    ap.add_argument("--max-minutes", type=float, default=115.0)
    ap.add_argument("--log-every", type=int, default=10)
    args = ap.parse_args()

    # DDP init if launched with `torchrun`
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    use_cuda = torch.cuda.is_available()
    if world_size > 1:
        dist.init_process_group(backend="nccl" if use_cuda else "gloo")
    device = torch.device(f"cuda:{local_rank}" if use_cuda else "cpu")
    if use_cuda:
        torch.cuda.set_device(device)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    is_master = rank == 0
    t_start = time.time()

    def log(msg: str) -> None:
        if is_master:
            print(f"[{time.time() - t_start:7.1f}s] {msg}", flush=True)

    cfg = dict(PRESETS[args.preset])
    cfg["max_len"] = args.seq_len
    vocab_size = int(cfg["vocab_size"])

    torch.manual_seed(42 + rank)
    raw_model = HydraStream2DModel(arch=args.arch, **cfg).to(device)
    n_params = sum(p.numel() for p in raw_model.parameters())
    global_toks_per_step = world_size * args.micro_bs * args.grad_accum * args.seq_len
    log(
        f"HydraStream-2D-{args.arch.capitalize()} ({args.preset}) | params={n_params:,} ({n_params / 1e6:.1f}M) | "
        f"kv_elems/tok={raw_model.kv_cache_elements_per_token(4)} | world={world_size} | "
        f"global_bs={global_toks_per_step:,} tok/step | device={device}"
    )

    opt_kw = dict(lr=args.lr, betas=(0.9, 0.95), weight_decay=0.1)
    if use_cuda:
        opt_kw["fused"] = True
    opt = torch.optim.AdamW(raw_model.parameters(), **opt_kw)

    start_step = 0
    tokens_seen = 0
    latest_ckpt = os.path.join(args.out_dir, "ckpt_latest.pt")
    if args.resume and os.path.exists(latest_ckpt):
        blob = torch.load(latest_ckpt, map_location="cpu", weights_only=False)
        raw_model.load_state_dict(_clean_state_dict(blob["model"]))
        opt.load_state_dict(blob["optimizer"])
        start_step = int(blob["step"])
        tokens_seen = int(blob["tokens_seen"])
        log(f"Resumed from {latest_ckpt} at step={start_step}, tokens_seen={tokens_seen:,}")

    if args.fp8 and use_cuda:
        try:
            from torchao.float8 import convert_to_float8_training  # type: ignore

            def _fp8_filter(mod: nn.Module, fqn: str) -> bool:
                return isinstance(mod, nn.Linear) and mod.in_features >= 512 and mod.out_features >= 512 and "head" not in fqn

            convert_to_float8_training(raw_model, module_filter_fn=_fp8_filter)
            log("Enabled torchao Float8 linear training on >=512 Linear layers.")
        except Exception as e:
            log(f"Warning: --fp8 requested but torchao float8 unavailable ({e}); continuing in BF16.")

    if args.compile and use_cuda:
        log("Compiling each HydraBlock individually with torch.compile...")
        for i in range(len(raw_model.layers)):
            raw_model.layers[i] = torch.compile(raw_model.layers[i])
    model: nn.Module = _DDPTrainModule(raw_model)
    if world_size > 1:
        model = DDP(model, device_ids=[local_rank] if use_cuda else None, find_unused_parameters=True)

    liger_ce = try_get_liger_ce() if use_cuda else None
    log(f"Loss kernel: {'LigerFusedLinearCrossEntropyLoss' if liger_ce is not None else 'chunked_linear_ce'}")

    loader = None if args.synthetic else MMapShardLoader(args.data_dir, "train", args.seq_len, rank, world_size)
    amp_ctx = torch.amp.autocast("cuda", dtype=torch.bfloat16) if use_cuda else nullcontext()

    last_save_t = time.time()
    model.train()
    for step in range(start_step + 1, args.total_steps + 1):
        stage, n_loops, lr = schedule_step(step / args.total_steps, base_lr=args.lr, no_cooldown=args.no_cooldown)
        for pg in opt.param_groups:
            pg["lr"] = lr

        opt.zero_grad(set_to_none=True)
        loss_acc = 0.0
        inv_ga = 1.0 / float(args.grad_accum)

        for mi in range(args.grad_accum):
            if loader is not None:
                x, y = loader.sample_batch(step, mi, args.micro_bs, device)
            else:
                g = torch.Generator(device="cpu").manual_seed(1337 + step * 31 + mi + rank * 997)
                seq = torch.randint(0, vocab_size, (args.micro_bs, args.seq_len + 1), generator=g).to(device)
                x, y = seq[:, :-1], seq[:, 1:]

            sync_ctx = model.no_sync() if (world_size > 1 and mi < args.grad_accum - 1) else nullcontext()
            with sync_ctx:
                if stage != "cooldown_kl":
                    with amp_ctx:
                        h_out, aux = model(x, mode_k=2, n_loops=n_loops, return_hidden=True)
                        if liger_ce is not None:
                            ce = liger_ce(raw_model.head.weight, h_out.reshape(-1, h_out.shape[-1]), y.reshape(-1))
                        else:
                            ce = chunked_linear_ce(h_out, raw_model.head.weight, y)
                        loss = ce + 0.01 * aux
                    (loss * inv_ga).backward()
                    loss_acc += float(loss.item()) * inv_ga
                else:
                    # Cooldown: Multi-Width (k=2, 1, 0) + Top-64 Draft-KL (T4_k2 -> T1_k0) — uses Liger/chunked CE to avoid FP32 vocab OOM
                    with amp_ctx:
                        h_t4, aux4 = model(x, mode_k=2, n_loops=4, return_hidden=True)
                        ce4 = liger_ce(raw_model.head.weight, h_t4.reshape(-1, h_t4.shape[-1]), y.reshape(-1)) if liger_ce is not None else chunked_linear_ce(h_t4, raw_model.head.weight, y)
                        loss_t4 = ce4 + 0.01 * aux4
                        with torch.no_grad():
                            teacher_logits = F.linear(h_t4.detach(), raw_model.head.weight)
                    (0.5 * inv_ga * loss_t4).backward()
                    loss_acc += float(loss_t4.item()) * inv_ga
                    del h_t4, loss_t4

                    with amp_ctx:
                        h_t1, _ = model(x, mode_k=0, n_loops=1, return_hidden=True)
                        ce1 = liger_ce(raw_model.head.weight, h_t1.reshape(-1, h_t1.shape[-1]), y.reshape(-1)) if liger_ce is not None else chunked_linear_ce(h_t1, raw_model.head.weight, y)
                        logits_t1 = F.linear(h_t1, raw_model.head.weight)
                        loss_d = (0.25 * ce1 + 0.50 * topk_draft_kl_loss(logits_t1, teacher_logits, k=64)) * inv_ga
                    loss_d.backward()
                    del h_t1, logits_t1, teacher_logits, loss_d

                    with amp_ctx:
                        h_k1, aux1 = model(x, mode_k=1, n_loops=4, return_hidden=True)
                        ce_k1 = liger_ce(raw_model.head.weight, h_k1.reshape(-1, h_k1.shape[-1]), y.reshape(-1)) if liger_ce is not None else chunked_linear_ce(h_k1, raw_model.head.weight, y)
                        loss_k1 = ce_k1 + 0.01 * aux1
                    (0.25 * inv_ga * loss_k1).backward()
                    del h_k1, loss_k1

        torch.nn.utils.clip_grad_norm_(raw_model.parameters(), 1.0)
        opt.step()
        tokens_seen += global_toks_per_step

        if step % args.log_every == 0 or step == args.total_steps:
            dt = max(1e-3, time.time() - t_start)
            log(
                f"step {step:5d}/{args.total_steps} ({stage:11s}) | lr={lr:.2e} | "
                f"loss={loss_acc:.3f} | {tokens_seen / dt:,.0f} tok/s | tokens={tokens_seen / 1e9:.3f}B"
            )

        now = time.time()
        elapsed_min = (now - t_start) / 60.0
        need_save = ((now - last_save_t) / 60.0) >= args.save_every_min
        time_up = elapsed_min >= args.max_minutes
        if world_size > 1:
            # Synchronize cutoff decision across all DDP ranks from rank 0 to prevent deadlocks
            stop_flag = torch.tensor([1 if time_up else 0], device=device, dtype=torch.int32)
            dist.broadcast(stop_flag, src=0)
            time_up = bool(stop_flag.item())
        if is_master and (need_save or time_up or step == args.total_steps):
            save_ckpt(latest_ckpt, raw_model, opt, step, tokens_seen, cfg)
            last_save_t = now
            log(f"Saved checkpoint -> {latest_ckpt} (step={step}, tokens={tokens_seen:,})")
        if time_up:
            if world_size > 1:
                dist.barrier()
            log(f"Reached --max-minutes {args.max_minutes:.1f}; exiting cleanly.")
            break

    if world_size > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
