"""Extensible `CosineTopKRouter` with OOD abstention (`min_score`) for dynamic cartridge libraries."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class CosineTopKRouter(nn.Module):
    """Zero-retrain extensible cartridge library router via L2-normalized prototype centroids.

    Adding a new cartridge requires ONLY registering its centroid vector (`register_cartridge`), with zero
    retraining of existing prototypes. Prompts with max cosine similarity `< min_score` abstain (`-1` -> base only).
    """

    def __init__(self, d_model: int, *, min_score: float = 0.6) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.min_score = float(min_score)
        self.names: list[str] = []
        self.register_buffer("centroids", torch.empty(0, d_model, dtype=torch.float32))

    @torch.no_grad()
    def register_cartridge(self, name: str, features: torch.Tensor) -> None:
        """Compute and append normalized prototype centroid from `(N, d_model)` frozen hidden states."""
        centroid = F.normalize(features.float().mean(dim=0, keepdim=True), dim=-1)
        self.centroids = torch.cat([self.centroids, centroid.to(self.centroids.device)], dim=0)
        self.names.append(name)

    @torch.no_grad()
    def route(self, features: torch.Tensor, *, top_k: int = 1) -> tuple[torch.Tensor, torch.Tensor]:
        """Return `(indices, scores)` of shape `(B, top_k)`; entries below `min_score` have index `-1`."""
        assert len(self.names) > 0, "Register at least one cartridge before routing."
        q = F.normalize(features.float(), dim=-1)
        sims = torch.matmul(q, self.centroids.t())  # (B, K)
        k = min(int(top_k), sims.shape[1])
        scores, idxs = sims.topk(k, dim=-1)
        idxs = torch.where(scores >= self.min_score, idxs, torch.full_like(idxs, -1))
        return idxs, scores
