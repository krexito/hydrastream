"""From-scratch `HydraStream-2D`, `HydraStream-2D-Swarm`, and 1D Depth Curriculum + Top-64 KL."""

from hydrastream.core.curriculum import depth_curriculum_schedule, topk_draft_kl_loss
from hydrastream.core.hydrastream_2d import (
    CausalSelfAttn,
    HydraBlock,
    HydraStream2DModel,
    HydraStreamDenseSwiGLU,
    HydraStreamSwarmSwiGLU,
    TALACausalSelfAttn,
)

__all__ = [
    "CausalSelfAttn",
    "TALACausalSelfAttn",
    "HydraStreamDenseSwiGLU",
    "HydraStreamSwarmSwiGLU",
    "HydraBlock",
    "HydraStream2DModel",
    "depth_curriculum_schedule",
    "topk_draft_kl_loss",
]
