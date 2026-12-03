"""Time-budget-aware 1D Depth Curriculum + Cooldown-Only Top-64 Draft-Alignment KL scheduler."""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F


def depth_curriculum_schedule(
    progress: float,
    *,
    warmup_frac: float = 0.03,
    t1_end: float = 0.35,
    cd_start: float = 0.85,
    base_lr: float = 6e-4,
    max_loops: int = 2,
) -> tuple[str, int, tuple[int, ...], float]:
    """Return `(phase, n_loops, ks_tuple, cur_lr)` from normalized progress in `[0, 1]`.

    Empirical rule:
      - `0% -> 35%`: `T=1, k=2` (fast clean representations & sharp Swarm routing)
      - `35% -> 85%`: `T=max_loops, k=2` (full loop depth)
      - `85% -> 100%`: Cosine LR decay + multi-width `(2, 1, 0)` + Cooldown-Only Top-64 Draft KL
    """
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
    if p < cd_start:
        return ("stage2_fullT", int(max_loops), (2,), lr)
    return ("cooldown_kl", int(max_loops), (2, 1, 0), lr)


def topk_draft_kl_loss(teacher_logits: torch.Tensor, draft_logits: torch.Tensor, *, k: int = 64) -> torch.Tensor:
    """Memory-safe Top-k Draft-Alignment KL (`~1 MB` VRAM vs OOM for full-vocab KL)."""
    with torch.no_grad():
        tv, ti = teacher_logits.detach().topk(k, dim=-1)
        top_probs = F.softmax(tv.float(), dim=-1)
    d_top = torch.gather(draft_logits, dim=-1, index=ti).float()
    return (top_probs * (top_probs.clamp_min(1e-8).log() - F.log_softmax(d_top, dim=-1))).sum(dim=-1).mean()
