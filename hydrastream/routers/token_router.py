"""Lightweight linear Pass-1 / L17 Skill Router and Soft 3-Class Token Vault Gate."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class Pass1SkillRouter(nn.Module):
    """Prompt-level linear router on frozen Pass-1 / L17 hidden state (`~8–12 KB`, `98.8–100%` accuracy)."""

    def __init__(self, d_model: int, n_skills: int = 2) -> None:
        super().__init__()
        self.proj = nn.Linear(d_model, n_skills, bias=True)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return self.proj(h.float())

    def size_kb_fp16(self) -> float:
        return round(sum(p.numel() for p in self.parameters()) * 2 / 1024.0, 2)


class TokenVaultGate(nn.Module):
    """3-class (`[Off, Vault_0, ..., Vault_{N-1}]`) per-token router on frozen Pass-1 state (`~12 KB`).

    Default `hard_top1=False` (soft softmax) preserves prefix attention propagation and hits `45.8% = Oracle-RAG`
    on unseen Cross-Vault 3-hop composition (`4w/0l` over `hard_top1=True`).
    """

    def __init__(self, d_model: int, n_vaults: int = 2, hard_top1: bool = False) -> None:
        super().__init__()
        self.n_vaults = int(n_vaults)
        self.hard_top1 = bool(hard_top1)
        self.proj = nn.Linear(d_model, n_vaults + 1, bias=True)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, h_p1: torch.Tensor, *, hard_top1: bool | None = None) -> torch.Tensor:
        use_hard = self.hard_top1 if hard_top1 is None else bool(hard_top1)
        logits = self.proj(h_p1.float())
        if use_hard:
            idx = logits.argmax(dim=-1)
            return F.one_hot(idx, num_classes=self.n_vaults + 1).float()[..., 1:]
        return F.softmax(logits, dim=-1)[..., 1:]

    def size_kb_fp16(self) -> float:
        return round(sum(p.numel() for p in self.parameters()) * 2 / 1024.0, 2)
