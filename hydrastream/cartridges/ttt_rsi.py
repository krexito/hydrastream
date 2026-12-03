"""`TTT-HydraStream` & `TTT-HydraStream-RSI`: Label-Free Majority-Vote Self-Consistency Rewards & Schedules."""
from __future__ import annotations

import collections
import re
from typing import Callable


def extract_gsm8k_num(text: str) -> str | None:
    """Extract canonical numeric answer (preferring `#### <num>`, fallback to last number)."""
    m = re.search(r"####\s*(-?[\d,]+(?:\.\d+)?)", text)
    if m:
        return m.group(1).replace(",", "").strip()
    nums = re.findall(r"-?[\d,]+(?:\.\d+)?", text)
    return nums[-1].replace(",", "").strip() if nums else None


def compute_unsupervised_maj_rewards(
    texts: list[str],
    *,
    min_consensus: int = 2,
    extractor: Callable[[str], str | None] = extract_gsm8k_num,
) -> tuple[list[float], str | None, int]:
    """Label-free self-consistency pseudo-reward from `G` rollouts.

    Returns `(rewards, maj_ans, consensus_count)`. If no answer appears >= `min_consensus` times
    (or all rollouts agree unanimously -> `std == 0`), the group is naturally skipped.
    """
    preds = [extractor(t) for t in texts]
    valid = [p for p in preds if p is not None]
    if not valid:
        return [0.0] * len(texts), None, 0
    counts = collections.Counter(valid)
    maj_ans, top_cnt = counts.most_common(1)[0]
    if top_cnt < min_consensus:
        return [0.0] * len(texts), None, top_cnt
    rewards = [1.0 if p == maj_ans else 0.0 for p in preds]
    return rewards, maj_ans, top_cnt


DEFAULT_GEN_SCHEDULE: list[dict[str, float]] = [
    {"gen": 1, "lr": 3.0e-4, "kl_beta": 0.04},
    {"gen": 2, "lr": 1.5e-4, "kl_beta": 0.06},
    {"gen": 3, "lr": 8.0e-5, "kl_beta": 0.08},
]


def build_generation_schedule(n_gens: int) -> list[dict[str, float]]:
    """Decaying LR + rising KL-anchor schedule preventing echo-chamber collapse in recursive label-free TTT-RSI."""
    out: list[dict[str, float]] = []
    for g in range(1, n_gens + 1):
        if g <= len(DEFAULT_GEN_SCHEDULE):
            out.append(dict(DEFAULT_GEN_SCHEDULE[g - 1]))
        else:
            prev = out[-1]
            out.append({"gen": g, "lr": max(3.0e-5, prev["lr"] * 0.6), "kl_beta": min(0.12, prev["kl_beta"] + 0.02)})
    return out
