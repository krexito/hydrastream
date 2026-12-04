"""Modal GPU A/B Benchmark: `HydraStream-2D-Swarm (TALA)` vs `HydraStream-2D-Mesh (TALA)`.

Apples-to-apples Iso-Param / Iso-FLOP comparison on cached WikiText-103 (`6L x T=4, d=512, d_ff=2048`):
  - Arm 1 (`swarm_tala`): `HydraStream2DModel(arch="swarm", attn_type="tala", n_agents=4)` (single passive bus `z`)
  - Arm 2 (`mesh_tala`) : `HydraStream2DMeshModel(attn_type="tala", n_buses=4)` (4 inter-connected Sinkhorn buses)

Same 2-stage recipe (1,500 steps, bs=32, seq=512 = 24.6M tokens):
  - Stage 1 (0-35%)  : `T=1, k=2`
  - Stage 2a (35-65%): `T=2, k=2`
  - Stage 2b (65-85%): `T=4, k=2`
  - Cooldown (85-100%): Cosine LR decay + multi-width `(k=2, 1, 0)` + Top-64 Draft-KL (`T=4 k=2 -> T=1 k=0`)

Also inspects the learned Sinkhorn `4x4` inter-bus mixing matrices & feedback scales to measure
how much cross-bus communication `HydraStream-2D-Mesh` actually learns.

Launch (mandatory `--spawn` pattern):
  python -m modal run --detach scripts/modal_mesh_vs_swarm_ab.py --spawn
"""
from __future__ import annotations

import json
import math
import os
import threading
import time

import modal

APP_NAME = "hydrastream-mesh-vs-swarm-ab"
VOL_NAME = "hydrastream-vol"
VOL_ROOT = "/vol/mesh_vs_swarm_ab"

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch==2.5.1", "datasets", "transformers==4.51.3", "numpy")
    .env({"HF_HOME": "/vol/hf", "TOKENIZERS_PARALLELISM": "false"})
    .add_local_python_source("hydrastream")
)
vol = modal.Volume.from_name(VOL_NAME, create_if_missing=True)
app = modal.App(APP_NAME, image=image)


def save_json(path: str, obj: dict) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=2)
    os.replace(tmp, path)


def three_stage_schedule(
    progress: float,
    *,
    warmup_frac: float = 0.03,
    t1_end: float = 0.35,
    t2_end: float = 0.65,
    cd_start: float = 0.85,
    base_lr: float = 6e-4,
    max_loops: int = 4,
) -> tuple[str, int, tuple[int, ...], float]:
    p = max(0.0, min(1.0, float(progress)))
    if p < warmup_frac:
        lr = base_lr * ((p + 1e-6) / max(warmup_frac, 1e-6))
    elif p < cd_start:
        lr = base_lr
    else:
        cd_p = (p - cd_start) / max(1.0 - cd_start, 1e-6)
        lr = base_lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, cd_p))))
    if p < t1_end:
        return ("stage1_T1", 1, (2,), lr)
    if p < t2_end:
        return ("stage2_T2", min(2, max_loops), (2,), lr)
    if p < cd_start:
        return ("stage3_T4", max_loops, (2,), lr)
    return ("cooldown_kl", max_loops, (2, 1, 0), lr)


@app.function(gpu="L4", volumes={"/vol": vol}, timeout=2 * 3600)
def run(total_steps: int = 1500, batch_size: int = 32, seq_len: int = 512) -> dict:
    import torch
    import torch.nn.functional as F

    from hydrastream.core import HydraStream2DModel, topk_draft_kl_loss
    from hydrastream.core.hydrastream_mesh import HydraStream2DMeshModel, sinkhorn_doubly_stochastic

    t_start = time.time()
    os.makedirs(f"{VOL_ROOT}/ckpt", exist_ok=True)
    dev = "cuda"
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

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

    ds_cache = "/vol/datasets/wt103_gpt2_v1.pt"
    assert os.path.exists(ds_cache), f"Expected cached WikiText-103 at {ds_cache}"
    blob = torch.load(ds_cache, map_location="cpu", weights_only=True)
    train_ids, val_ids = blob["train"], blob["val"]
    vocab_size = 50257
    n_val_seqs = min(128, (val_ids.numel() - 1) // seq_len)
    log(f"Loaded cached WikiText-103: train={train_ids.numel():,} toks, val={val_ids.numel():,} toks")

    def get_batch(data: torch.Tensor, step_idx: int, bs: int, is_val: bool = False):
        max_start = data.numel() - seq_len - 1
        if is_val:
            starts = (torch.arange(step_idx * bs, (step_idx + 1) * bs) * seq_len).clamp(max=max_start)
        else:
            g = torch.Generator().manual_seed(1337 + step_idx)
            starts = torch.randint(0, max_start, (bs,), generator=g)
        offs = torch.arange(seq_len + 1)
        seqs = data[starts[:, None] + offs[None, :]].to(dev, dtype=torch.long, non_blocking=True)
        return seqs[:, :-1], seqs[:, 1:]

    @torch.no_grad()
    def eval_grid(model) -> dict[str, float]:
        model.eval()
        configs = [("T4_k2", 4, 2), ("T4_k1", 4, 1), ("T4_k0", 4, 0), ("T2_k2", 2, 2), ("T1_k0", 1, 0)]
        eval_bs = 16
        n_eval_batches = max(1, n_val_seqs // eval_bs)
        ppls: dict[str, float] = {}
        for name, nl, mk in configs:
            loss_sum = 0.0
            for bi in range(n_eval_batches):
                x, y = get_batch(val_ids, bi, eval_bs, is_val=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    outs, _ = model.forward_all_loops(x, mode_k=mk, n_loops=nl, head_loops=(nl - 1,))
                    loss = F.cross_entropy(outs[-1].reshape(-1, vocab_size), y.reshape(-1))
                loss_sum += float(loss.item())
            ppls[name] = round(math.exp(min(20.0, loss_sum / n_eval_batches)), 3)

        agree, total = 0, 0
        for bi in range(n_eval_batches):
            x, _ = get_batch(val_ids, bi, eval_bs, is_val=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                o_t4, _ = model.forward_all_loops(x, mode_k=2, n_loops=4, head_loops=(3,))
                o_t1, _ = model.forward_all_loops(x, mode_k=0, n_loops=1, head_loops=(0,))
            agree += int((o_t4[-1].argmax(-1) == o_t1[-1].argmax(-1)).sum().item())
            total += int(o_t4[-1].shape[0] * o_t4[-1].shape[1])
        ppls["draft_alpha_T1k0_vs_T4k2"] = round(agree / max(1, total), 4)
        model.train()
        return ppls

    def train_arm(arm_name: str, is_mesh: bool) -> dict:
        ckpt_json = f"{VOL_ROOT}/ckpt/{arm_name}.json"
        if os.path.exists(ckpt_json):
            with open(ckpt_json) as f:
                cached = json.load(f)
            log(f"[{arm_name}] Loaded cached arm result.")
            return cached

        torch.manual_seed(42)
        torch.cuda.manual_seed_all(42)
        common_kw = dict(
            vocab_size=vocab_size, d_model=512, n_layers=6, n_heads=8, d_ff=2048,
            max_len=seq_len, max_loops=4, attn_type="tala",
        )
        if is_mesh:
            model = HydraStream2DMeshModel(n_buses=4, **common_kw).to(dev)
        else:
            model = HydraStream2DModel(arch="swarm", n_agents=4, **common_kw).to(dev)

        n_params = sum(p.numel() for p in model.parameters())
        log(f"\n=== ARM: {arm_name} | params={n_params:,} ({n_params / 1e6:.2f}M) | kv_elems/tok={model.kv_cache_elements_per_token(4)} ===")

        opt = torch.optim.AdamW(model.parameters(), lr=6e-4, betas=(0.9, 0.95), weight_decay=0.1, fused=True)
        model.train()
        t_arm = time.time()
        tokens_seen = 0

        for step in range(1, total_steps + 1):
            stage, n_loops, modes, lr = three_stage_schedule(step / total_steps, max_loops=4)
            for pg in opt.param_groups:
                pg["lr"] = lr

            x_full, y_full = get_batch(train_ids, step, batch_size, is_val=False)
            opt.zero_grad(set_to_none=True)
            micro_bs = 16
            n_micro = max(1, batch_size // micro_bs)
            loss_val = 0.0

            for mi in range(n_micro):
                x = x_full[mi * micro_bs : (mi + 1) * micro_bs]
                y = y_full[mi * micro_bs : (mi + 1) * micro_bs]
                inv_m = 1.0 / n_micro

                if stage != "cooldown_kl":
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        outs, aux = model.forward_all_loops(x, mode_k=2, n_loops=n_loops, head_loops=(n_loops - 1,))
                        loss = F.cross_entropy(outs[-1].reshape(-1, vocab_size), y.reshape(-1)) + 0.01 * aux
                    (loss * inv_m).backward()
                    loss_val += float(loss.item()) * inv_m
                else:
                    # Cooldown: multi-width (k=2, 1, 0) + Top-64 Draft-KL (T4_k2 -> T1_k0)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        o_t4, aux4 = model.forward_all_loops(x, mode_k=2, n_loops=4, head_loops=(3,))
                        loss_t4 = F.cross_entropy(o_t4[-1].reshape(-1, vocab_size), y.reshape(-1)) + 0.01 * aux4
                        teacher_logits = o_t4[-1].detach()
                    (0.5 * inv_m * loss_t4).backward()
                    loss_val += float(loss_t4.item()) * inv_m
                    del o_t4, loss_t4

                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        o_t1, _ = model.forward_all_loops(x, mode_k=0, n_loops=1, head_loops=(0,))
                        loss_ce1 = F.cross_entropy(o_t1[-1].reshape(-1, vocab_size), y.reshape(-1))
                        loss_kl = topk_draft_kl_loss(o_t1[-1], teacher_logits, k=64)
                        loss_d = (0.25 * loss_ce1 + 0.50 * loss_kl) * inv_m
                    loss_d.backward()
                    del o_t1, teacher_logits, loss_d

                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        o_k1, aux1 = model.forward_all_loops(x, mode_k=1, n_loops=4, head_loops=(3,))
                        loss_k1 = F.cross_entropy(o_k1[-1].reshape(-1, vocab_size), y.reshape(-1)) + 0.01 * aux1
                    (0.25 * inv_m * loss_k1).backward()
                    del o_k1, loss_k1

            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tokens_seen += batch_size * seq_len

            if step in (250, 525, 975, 1275, total_steps):
                dt = time.time() - t_arm
                log(
                    f"  [{arm_name}] step {step:4d}/{total_steps} ({stage:11s}) | "
                    f"loss={loss_val:.3f} | {tokens_seen / dt:,.0f} tok/s | {dt:.1f}s"
                )

        train_sec = time.time() - t_arm
        ppls = eval_grid(model)

        mesh_diag = {}
        if is_mesh:
            with torch.no_grad():
                off_diags = []
                fb_scales = []
                for li, blk in enumerate(model.layers):
                    A = sinkhorn_doubly_stochastic(blk.mlp.bus_mix_logits).cpu()
                    off = (1.0 - A.diag().mean().item())  # fraction of energy routed to OTHER buses
                    off_diags.append(round(off, 4))
                    fb_scales.append([round(v, 3) for v in blk.mlp.bus_feedback_scale.cpu().tolist()])
                mesh_diag = {
                    "cross_bus_mixing_frac_per_layer": off_diags,
                    "bus_feedback_scales_L0_L5": [fb_scales[0], fb_scales[-1]],
                    "bus_readout_weights": [round(v, 3) for v in model.bus_readout_weights.cpu().tolist()],
                }

        res = {
            "arm": arm_name,
            "n_params": n_params,
            "train_sec": round(train_sec, 1),
            "tok_per_s": round(tokens_seen / train_sec, 1),
            "ppls": ppls,
            "mesh_diag": mesh_diag,
        }
        save_json(ckpt_json, res)
        vol.commit()
        log(f"==> [{arm_name}] DONE in {train_sec:.1f}s | ppls={ppls}")
        if mesh_diag:
            log(f"    [mesh_diag] {mesh_diag}")

        del model, opt
        torch.cuda.empty_cache()
        return res

    r_swarm = train_arm("swarm_tala", is_mesh=False)
    r_mesh = train_arm("mesh_tala", is_mesh=True)

    summary = {
        "run": "mesh_vs_swarm_tala_ab",
        "total_steps": total_steps,
        "tokens": total_steps * batch_size * seq_len,
        "wall_s": round(time.time() - t_start, 1),
        "swarm_tala": r_swarm,
        "mesh_tala": r_mesh,
    }
    save_json(f"{VOL_ROOT}/summary.json", summary)
    stop.set()
    vol.commit()
    log("ALL DONE.")
    return summary


@app.local_entrypoint()
def main(spawn: bool = False) -> None:
    if spawn:
        fc = run.spawn()
        print(f"Spawned Mesh vs Swarm A/B call: {fc.object_id}")
    else:
        print(json.dumps(run.remote(), indent=2))
