"""From-scratch `HydraStream-2D` (Dense) and `HydraStream-2D-Swarm` (`K` sparse `top-k` side agents, Iso-FLOPs).

Architectural guarantees:
  - Core stream `h` (50% width) is strictly invariant (`core_slice_max_diff == 0.0`) regardless of side width/agents.
  - Side stream `z` reads `x.detach()` so side agents never corrupt the core representation.
  - Proper `_init_weights()` (`std=0.02`, zero-init side/agent output projections, weight-tied LM head).
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from hydrastream.cartridges.base import RMSNorm


class CausalSelfAttn(nn.Module):
    def __init__(self, d_model: int, n_heads: int) -> None:
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads = int(n_heads)
        self.head_dim = d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.out = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, c = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q = q.view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.out(y.transpose(1, 2).contiguous().view(b, t, c))


class HydraStreamDenseSwiGLU(nn.Module):
    """HydraStream-2D Dense MLP: `core` (50%) writes to `h`; `side` (50%) reads `x.detach()` and writes to `z`."""

    def __init__(self, d_model: int, d_ff: int) -> None:
        super().__init__()
        self.d_core = d_ff // 2
        self.d_side = d_ff - self.d_core
        self.core_gate = nn.Linear(d_model, self.d_core, bias=False)
        self.core_up = nn.Linear(d_model, self.d_core, bias=False)
        self.core_down = nn.Linear(self.d_core, d_model, bias=False)
        self.side_gate = nn.Linear(d_model, self.d_side, bias=False)
        self.side_up = nn.Linear(d_model, self.d_side, bias=False)
        self.side_down = nn.Linear(self.d_side, d_model, bias=False)
        self.last_aux_loss: torch.Tensor | None = None

    def forward(self, x: torch.Tensor, mode_k: int = 2) -> tuple[torch.Tensor, torch.Tensor | None]:
        dh = self.core_down(F.silu(self.core_gate(x)) * self.core_up(x))
        self.last_aux_loss = None
        if mode_k <= 0:
            return dh, None
        xd = x.detach()
        d_use = (self.d_side // 2) if mode_k == 1 else self.d_side
        g = F.linear(xd, self.side_gate.weight[:d_use])
        u = F.linear(xd, self.side_up.weight[:d_use])
        dz = F.linear(F.silu(g) * u, self.side_down.weight[:, :d_use])
        return dh, dz


class HydraStreamSwarmSwiGLU(nn.Module):
    """Native `HydraStream-2D-Swarm` MLP: `core` (50%) writes to `h`; `K` sparse `top-k` side agents write to `z`."""

    def __init__(self, d_model: int, d_ff: int, n_agents: int = 4) -> None:
        super().__init__()
        self.d_core = d_ff // 2
        self.n_agents = int(n_agents)
        self.d_agent = (d_ff // 2) // 2  # Iso-FLOPs at top-2: 2 * d_agent == d_ff // 2
        self.core_gate = nn.Linear(d_model, self.d_core, bias=False)
        self.core_up = nn.Linear(d_model, self.d_core, bias=False)
        self.core_down = nn.Linear(self.d_core, d_model, bias=False)

        self.router = nn.Linear(d_model, self.n_agents, bias=False)
        self.agent_gate = nn.Parameter(torch.empty(self.n_agents, self.d_agent, d_model))
        self.agent_up = nn.Parameter(torch.empty(self.n_agents, self.d_agent, d_model))
        self.agent_down = nn.Parameter(torch.zeros(self.n_agents, d_model, self.d_agent))
        self.last_aux_loss: torch.Tensor | None = None
        self.last_agent_fracs: list[float] = []
        self.last_router_entropy: float = 0.0

    def forward(self, x: torch.Tensor, mode_k: int = 2) -> tuple[torch.Tensor, torch.Tensor | None]:
        dh = self.core_down(F.silu(self.core_gate(x)) * self.core_up(x))
        if mode_k <= 0:
            self.last_aux_loss = None
            return dh, None

        xd = x.detach()
        probs = F.softmax(self.router(xd).float(), dim=-1)
        k_eff = min(int(mode_k), self.n_agents)
        if k_eff == self.n_agents:
            weights = probs.to(xd.dtype)
            mask = torch.ones_like(probs)
        else:
            top_v, top_i = torch.topk(probs, k=k_eff, dim=-1)
            top_v = top_v / top_v.sum(dim=-1, keepdim=True).clamp_min(1e-6)
            weights = torch.zeros_like(probs).scatter_(-1, top_i, top_v).to(xd.dtype)
            mask = torch.zeros_like(probs).scatter_(-1, top_i, 1.0)

        f_k = mask.mean(dim=(0, 1)) / float(k_eff)
        p_k = probs.mean(dim=(0, 1))
        self.last_aux_loss = float(self.n_agents) * (f_k * p_k).sum()
        with torch.no_grad():
            self.last_agent_fracs = [round(float(v), 4) for v in f_k.cpu().tolist()]
            ent = -(probs * probs.clamp_min(1e-8).log()).sum(dim=-1).mean().item()
            self.last_router_entropy = round(float(ent / math.log(max(2, self.n_agents))), 4)

        g = torch.einsum("btd,kad->btka", xd, self.agent_gate)
        u = torch.einsum("btd,kad->btka", xd, self.agent_up)
        act = (F.silu(g) * u) * weights.unsqueeze(-1)
        dz = torch.einsum("btka,kda->btd", act, self.agent_down)
        return dh, dz


class HydraBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int, arch: str, n_agents: int = 4) -> None:
        super().__init__()
        self.norm1 = RMSNorm(d_model)
        self.attn = CausalSelfAttn(d_model, n_heads)
        self.norm2 = RMSNorm(d_model)
        if arch == "dense":
            self.mlp: nn.Module = HydraStreamDenseSwiGLU(d_model, d_ff)
        elif arch == "swarm":
            self.mlp = HydraStreamSwarmSwiGLU(d_model, d_ff, n_agents=n_agents)
        else:
            raise ValueError(f"Unknown arch={arch!r}; expected 'dense' or 'swarm'.")

    def forward(self, h: torch.Tensor, z: torch.Tensor | None, *, mode_k: int = 2) -> tuple[torch.Tensor, torch.Tensor | None]:
        h = h + self.attn(self.norm1(h))
        dh, dz = self.mlp(self.norm2(h), mode_k=mode_k)
        h = h + dh
        if dz is not None:
            z = dz if z is None else (z + dz)
        return h, z


class HydraStream2DModel(nn.Module):
    """2D Elastic (`Width × Depth`) HydraStream Transformer supporting both `dense` and `swarm` side architectures."""

    def __init__(
        self,
        vocab_size: int,
        *,
        d_model: int = 768,
        n_layers: int = 8,
        n_heads: int = 12,
        d_ff: int = 3072,
        max_len: int = 1024,
        arch: str = "dense",
        n_agents: int = 4,
        max_loops: int = 2,
    ) -> None:
        super().__init__()
        self.arch = arch
        self.n_layers = int(n_layers)
        self.n_agents = int(n_agents)
        self.max_loops = int(max_loops)
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(max_len, d_model)
        self.loop_emb = nn.Parameter(torch.zeros(max_loops, 1, 1, d_model))
        self.layers = nn.ModuleList(
            [HydraBlock(d_model, n_heads, d_ff, arch=arch, n_agents=n_agents) for _ in range(n_layers)]
        )
        self.norm = RMSNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size, bias=False)
        self.head.weight = self.tok_emb.weight
        self._init_weights()

    def _init_weights(self) -> None:
        scale = 0.02 / math.sqrt(max(1, 2 * self.n_layers * self.max_loops))
        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Embedding)):
                nn.init.normal_(m.weight, std=0.02)
        for blk in self.layers:
            nn.init.normal_(blk.attn.out.weight, std=scale)
            nn.init.normal_(blk.mlp.core_down.weight, std=scale)
            if isinstance(blk.mlp, HydraStreamDenseSwiGLU):
                nn.init.zeros_(blk.mlp.side_down.weight)
            elif isinstance(blk.mlp, HydraStreamSwarmSwiGLU):
                nn.init.normal_(blk.mlp.agent_gate, std=0.02)
                nn.init.normal_(blk.mlp.agent_up, std=0.02)
                nn.init.zeros_(blk.mlp.agent_down)

    def forward_all_loops(
        self,
        idx: torch.Tensor,
        *,
        mode_k: int = 2,
        n_loops: int = 2,
    ) -> tuple[list[torch.Tensor], torch.Tensor]:
        b, t = idx.shape
        pos = torch.arange(t, device=idx.device)
        h = self.tok_emb(idx) + self.pos_emb(pos)[None, :, :]
        z: torch.Tensor | None = None
        outs: list[torch.Tensor] = []
        aux_l: list[torch.Tensor] = []
        for lp in range(n_loops):
            h = h + self.loop_emb[lp]
            for blk in self.layers:
                h, z = blk(h, z, mode_k=mode_k)
                if blk.mlp.last_aux_loss is not None:
                    aux_l.append(blk.mlp.last_aux_loss)
            outs.append(self.head(self.norm(h if z is None else (h + z))))
        aux = sum(aux_l) / float(len(aux_l)) if aux_l else torch.tensor(0.0, device=idx.device)
        return outs, aux
