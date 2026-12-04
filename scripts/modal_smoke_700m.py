"""2-minute Modal L4 smoke test for `scripts/train_swarm_700m_ddp.py` (`--preset 700m` + Liger + torch.compile + resume).

Launch (mandatory `--spawn` pattern):
  python -m modal run --detach scripts/modal_smoke_700m.py --spawn
"""
from __future__ import annotations

import subprocess
import sys

import modal

APP_NAME = "hydrastream-smoke-700m"

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch==2.5.1", "liger-kernel", "numpy")
    .add_local_python_source("hydrastream")
    .add_local_file("scripts/train_swarm_700m_ddp.py", "/root/train_swarm_700m_ddp.py")
)
app = modal.App(APP_NAME, image=image)


@app.function(gpu="L4", timeout=15 * 60)
def smoke() -> dict:
    # Run 10 steps covering stage1_T1 -> stage2_T2 -> stage3_T4 -> cooldown_kl, then resume 2 more steps
    cmd1 = [
        sys.executable, "/root/train_swarm_700m_ddp.py",
        "--preset", "700m", "--synthetic",
        "--total-steps", "10", "--micro-bs", "2", "--grad-accum", "1", "--seq-len", "512",
        "--compile", "--log-every", "2", "--out-dir", "/tmp/smoke_700m",
    ]
    r1 = subprocess.run(cmd1, check=False)
    if r1.returncode != 0:
        raise RuntimeError(f"Run 1 failed (exit {r1.returncode})")

    cmd2 = [
        sys.executable, "/root/train_swarm_700m_ddp.py",
        "--preset", "700m", "--synthetic",
        "--total-steps", "12", "--micro-bs", "2", "--grad-accum", "1", "--seq-len", "512",
        "--resume", "--log-every", "1", "--out-dir", "/tmp/smoke_700m",
    ]
    r2 = subprocess.run(cmd2, check=False)
    if r2.returncode != 0:
        raise RuntimeError(f"Run 2 (resume) failed (exit {r2.returncode})")

    return {"ok": True}


@app.local_entrypoint()
def main(spawn: bool = False) -> None:
    if spawn:
        fc = smoke.spawn()
        print(f"Spawned 700M GPU smoke test: {fc.object_id}")
    else:
        print(smoke.remote())
