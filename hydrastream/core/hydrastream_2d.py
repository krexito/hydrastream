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

from hydrastream.cartridges.base import RMSNorm, apply_rope


def _sdpa_with_past(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    t_past: int,
) -> torch.Tensor:
    t_q = q.shape[2]
    if t_past == 0:
        return F.scaled_dot_product_attention(q, k, v, is_causal=True)
    if t_q == 1:
        return F.scaled_dot_product_attention(q, k, v, is_causal=False)
    t_k = k.shape[2]
    q_pos = torch.arange(t_past, t_past + t_q, device=q.device)[:, None]
    k_pos = torch.arange(t_k, device=q.device)[None, :]
    mask = k_pos <= q_pos
    return F.scaled_dot_product_attention(q, k, v, attn_mask=mask)


class CausalSelfAttn(nn.Module):
    def __init__(self, d_model: int, n_heads: int) -> None:
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads = int(n_heads)
        self.head_dim = d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.out = nn.Linear(d_model, d_model, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        *,
        base_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
        c_base: torch.Tensor | None = None,
        kv_state: dict[object, object] | None = None,
        kv_key: tuple[int, int] | None = None,
        pos_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        del base_kv, c_base, pos_ids
        b, t, c = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q = q.view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        t_past = 0
        if kv_state is not None and kv_key is not None:
            prev = kv_state.get(kv_key)
            if prev is not None:
                pk, pv = prev  # type: ignore[misc]
                t_past = int(pk.shape[2])
                k = torch.cat([pk, k], dim=2)
                v = torch.cat([pv, v], dim=2)
            kv_state[kv_key] = (k, v)
        y = _sdpa_with_past(q, k, v, t_past)
        return self.out(y.transpose(1, 2).contiguous().view(b, t, c))


class TALACausalSelfAttn(nn.Module):
    """Token-Anchored Latent Attention (arXiv:2611.39694) for Looped Transformers.

    Factorizes K/V into:
      1. A model-wide shared base latent `c_base` (computed once from initial token embeddings),
         decoded once per physical layer and reused across all `n_loops` recursions.
      2. A compact stage-specific latent `c_stage` (`d_stage << d_model`) computed per `(layer, loop)`,
         decoded and added to `(base_k, base_v)` before attention.
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_base: int,
        d_stage: int,
        *,
        use_rope: bool = False,
        d_rope: int = 32,
        rope_theta: float = 10000.0,
    ) -> None:
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.head_dim = d_model // n_heads
        self.d_base = int(d_base)
        self.d_stage = int(d_stage)
        self.use_rope = bool(use_rope)
        self.d_rope = int(d_rope) if self.use_rope else 0
        self.rope_theta = float(rope_theta)

        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.stage_proj = nn.Linear(d_model, d_stage, bias=False)
        self.stage_norm = RMSNorm(d_stage)

        self.base_k_up = nn.Linear(d_base, d_model, bias=False)
        self.base_v_up = nn.Linear(d_base, d_model, bias=False)
        self.stage_k_up = nn.Linear(d_stage, d_model, bias=False)
        self.stage_v_up = nn.Linear(d_stage, d_model, bias=False)
        if self.use_rope:
            # DeepSeek-MLA style decoupled RoPE: preserves exact matrix absorption for `nope` K/V
            self.q_rope_proj: nn.Module | None = nn.Linear(d_model, n_heads * self.d_rope, bias=False)
            self.k_rope_proj: nn.Module | None = nn.Linear(d_model, self.d_rope, bias=False)
        else:
            self.q_rope_proj = None
            self.k_rope_proj = None
        self.out = nn.Linear(d_model, d_model, bias=False)

    def decode_base_kv(self, c_base: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.base_k_up(c_base), self.base_v_up(c_base)

    def _forward_absorbed(
        self,
        q: torch.Tensor,
        c_base: torch.Tensor,
        c_stage: torch.Tensor,
        t_past: int,
        q_rope: torch.Tensor | None = None,
        k_rope: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """MLA-style matrix absorption for cached decode: attend directly over compressed latents without materializing K/V."""
        b, t_q, _ = q.shape
        h, d_h = self.n_heads, self.head_dim
        q_h = q.view(b, t_q, h, d_h)

        w_kb = self.base_k_up.weight.view(h, d_h, self.d_base)
        w_ks = self.stage_k_up.weight.view(h, d_h, self.d_stage)
        w_vb = self.base_v_up.weight.view(h, d_h, self.d_base)
        w_vs = self.stage_v_up.weight.view(h, d_h, self.d_stage)

        # Absorb K up-projections into Q (O(t_q), independent of past sequence length t_k)
        # Flatten (H, T_q) -> (H * T_q) so `torch.bmm` reads c_base / c_stage ONCE across all heads (no H-way broadcast!).
        q_b = torch.einsum("bthd,hdr->bhtr", q_h, w_kb).reshape(b, h * t_q, self.d_base)
        q_s = torch.einsum("bthd,hds->bhts", q_h, w_ks).reshape(b, h * t_q, self.d_stage)

        scale = 1.0 / math.sqrt(d_h + self.d_rope)
        scores = torch.bmm(q_b, c_base.transpose(1, 2)) + torch.bmm(q_s, c_stage.transpose(1, 2))
        if q_rope is not None and k_rope is not None:
            # q_rope: (B, H, T_q, Dr) -> (B, H*T_q, Dr); k_rope: (B, 1, T_k, Dr) -> (B, T_k, Dr)
            qr_flat = q_rope.reshape(b, h * t_q, self.d_rope)
            kr_flat = k_rope.squeeze(1)
            scores = scores + torch.bmm(qr_flat, kr_flat.transpose(1, 2))
        scores = scores * scale
        if t_q > 1:
            t_k = c_base.shape[1]
            q_pos = torch.arange(t_past, t_past + t_q, device=q.device)[:, None]
            k_pos = torch.arange(t_k, device=q.device)[None, :]
            mask = (k_pos > q_pos).unsqueeze(0).expand(h, -1, -1).reshape(1, h * t_q, t_k)
            scores = scores.masked_fill(mask, torch.finfo(scores.dtype).min)

        attn = F.softmax(scores.float(), dim=-1).to(q.dtype)
        o_b = torch.bmm(attn, c_base).view(b, h, t_q, self.d_base)
        o_s = torch.bmm(attn, c_stage).view(b, h, t_q, self.d_stage)

        # Apply V up-projections only to the aggregated output (O(t_q), independent of t_k)
        y = torch.einsum("bhtr,hdr->bthd", o_b, w_vb) + torch.einsum("bhts,hds->bthd", o_s, w_vs)
        return self.out(y.reshape(b, t_q, self.d_model))

    def forward(
        self,
        x: torch.Tensor,
        *,
        base_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
        c_base: torch.Tensor | None = None,
        kv_state: dict[object, object] | None = None,
        kv_key: tuple[int, int] | None = None,
        pos_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        b, t, c = x.shape
        q_lin = self.q_proj(x)
        c_stage = self.stage_norm(self.stage_proj(x))

        q_rope: torch.Tensor | None = None
        k_rope: torch.Tensor | None = None
        if self.use_rope:
            assert self.q_rope_proj is not None and self.k_rope_proj is not None
            pos = pos_ids if pos_ids is not None else torch.arange(t, device=x.device)
            q_rope = apply_rope(
                self.q_rope_proj(x).view(b, t, self.n_heads, self.d_rope).transpose(1, 2),
                pos,
                theta=self.rope_theta,
            )
            k_rope = apply_rope(
                self.k_rope_proj(x).view(b, t, 1, self.d_rope).transpose(1, 2),
                pos,
                theta=self.rope_theta,
            )

        t_past = 0
        if kv_state is not None and kv_key is not None:
            prev = kv_state.get(kv_key)
            if prev is not None:
                if self.use_rope:
                    prev_s, prev_kr = prev  # type: ignore[misc]
                    t_past = int(prev_s.shape[1])
                    c_stage = torch.cat([prev_s, c_stage], dim=1)
                    k_rope = torch.cat([prev_kr, k_rope], dim=2)  # type: ignore[list-item]
                else:
                    prev_t = prev  # type: ignore[assignment]
                    t_past = int(prev_t.shape[1])
                    c_stage = torch.cat([prev_t, c_stage], dim=1)
            kv_state[kv_key] = (c_stage, k_rope) if self.use_rope else c_stage

        # Fast absorbed decode path when past cache is present and c_base is provided directly
        if base_kv is None and c_base is not None:
            return self._forward_absorbed(q_lin, c_base, c_stage, t_past, q_rope=q_rope, k_rope=k_rope)

        if base_kv is None:
            raise ValueError("TALACausalSelfAttn requires `base_kv` or `c_base` from shared token latents.")

        q = q_lin.view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        base_k, base_v = base_kv
        k = base_k + self.stage_k_up(c_stage)
        v = base_v + self.stage_v_up(c_stage)
        t_k = k.shape[1]
        k = k.view(b, t_k, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(b, t_k, self.n_heads, self.head_dim).transpose(1, 2)
        if q_rope is not None and k_rope is not None:
            q = torch.cat([q, q_rope], dim=-1)
            k = torch.cat([k, k_rope.expand(-1, self.n_heads, -1, -1)], dim=-1)
        y = _sdpa_with_past(q, k, v, t_past)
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
        if not torch.compiler.is_compiling():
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
    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_ff: int,
        arch: str,
        n_agents: int = 4,
        *,
        attn_type: str = "mha",
        tala_d_base: int | None = None,
        tala_d_stage: int | None = None,
        use_rope: bool = False,
        d_rope: int = 32,
        rope_theta: float = 10000.0,
    ) -> None:
        super().__init__()
        self.norm1 = RMSNorm(d_model)
        if attn_type == "mha":
            self.attn: nn.Module = CausalSelfAttn(d_model, n_heads)
        elif attn_type == "tala":
            db = int(tala_d_base) if tala_d_base is not None else max(32, d_model // 2)
            ds = int(tala_d_stage) if tala_d_stage is not None else max(16, d_model // 8)
            self.attn = TALACausalSelfAttn(
                d_model, n_heads, d_base=db, d_stage=ds, use_rope=use_rope, d_rope=d_rope, rope_theta=rope_theta
            )
        else:
            raise ValueError(f"Unknown attn_type={attn_type!r}; expected 'mha' or 'tala'.")
        self.norm2 = RMSNorm(d_model)
        if arch == "dense":
            self.mlp: nn.Module = HydraStreamDenseSwiGLU(d_model, d_ff)
        elif arch == "swarm":
            self.mlp = HydraStreamSwarmSwiGLU(d_model, d_ff, n_agents=n_agents)
        else:
            raise ValueError(f"Unknown arch={arch!r}; expected 'dense' or 'swarm'.")

    def forward(
        self,
        h: torch.Tensor,
        z: torch.Tensor | None,
        *,
        mode_k: int = 2,
        base_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
        c_base: torch.Tensor | None = None,
        kv_state: dict[object, object] | None = None,
        kv_key: tuple[int, int] | None = None,
        pos_ids: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        h = h + self.attn(
            self.norm1(h), base_kv=base_kv, c_base=c_base, kv_state=kv_state, kv_key=kv_key, pos_ids=pos_ids
        )
        dh, dz = self.mlp(self.norm2(h), mode_k=mode_k)
        h = h + dh
        if dz is not None:
            z = dz if z is None else (z + dz)
        return h, z


class HydraStream2DModel(nn.Module):
    """2D Elastic (`Width × Depth`) HydraStream Transformer supporting `dense`/`swarm` MLPs and `mha`/`tala` attention."""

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
        attn_type: str = "mha",
        tala_d_base: int | None = None,
        tala_d_stage: int | None = None,
        use_rope: bool = False,
        d_rope: int = 32,
        rope_theta: float = 10000.0,
    ) -> None:
        super().__init__()
        self.arch = arch
        self.attn_type = attn_type
        self.use_rope = bool(use_rope)
        self.d_rope = int(d_rope) if self.use_rope else 0
        self.rope_theta = float(rope_theta)
        self.d_model = int(d_model)
        self.n_layers = int(n_layers)
        self.n_agents = int(n_agents)
        self.max_loops = int(max_loops)
        self.tala_d_base = int(tala_d_base) if tala_d_base is not None else max(32, d_model // 2)
        self.tala_d_stage = int(tala_d_stage) if tala_d_stage is not None else max(16, d_model // 8)
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb: nn.Embedding | None = None if self.use_rope else nn.Embedding(max_len, d_model)
        self.loop_emb = nn.Parameter(torch.zeros(max_loops, 1, 1, d_model))
        if attn_type == "tala":
            self.tala_base_in_norm: nn.Module | None = RMSNorm(d_model)
            self.tala_base_proj: nn.Module | None = nn.Linear(d_model, self.tala_d_base, bias=False)
            self.tala_base_out_norm: nn.Module | None = RMSNorm(self.tala_d_base)
        else:
            self.tala_base_in_norm = None
            self.tala_base_proj = None
            self.tala_base_out_norm = None
        self.layers = nn.ModuleList(
            [
                HydraBlock(
                    d_model,
                    n_heads,
                    d_ff,
                    arch=arch,
                    n_agents=n_agents,
                    attn_type=attn_type,
                    tala_d_base=self.tala_d_base,
                    tala_d_stage=self.tala_d_stage,
                    use_rope=self.use_rope,
                    d_rope=self.d_rope,
                    rope_theta=self.rope_theta,
                )
                for _ in range(n_layers)
            ]
        )
        self.norm = RMSNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size, bias=False)
        self.head.weight = self.tok_emb.weight
        self._init_weights()

    def _init_weights(self) -> None:
        scale = 0.02 / math.sqrt(max(1, 2 * self.n_layers * self.max_loops))
        kv_scale = 0.02 / math.sqrt(2.0)
        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Embedding)):
                nn.init.normal_(m.weight, std=0.02)
        for blk in self.layers:
            nn.init.normal_(blk.attn.out.weight, std=scale)
            if isinstance(blk.attn, TALACausalSelfAttn):
                nn.init.normal_(blk.attn.base_k_up.weight, std=kv_scale)
                nn.init.normal_(blk.attn.base_v_up.weight, std=kv_scale)
                nn.init.normal_(blk.attn.stage_k_up.weight, std=kv_scale)
                nn.init.normal_(blk.attn.stage_v_up.weight, std=kv_scale)
            nn.init.normal_(blk.mlp.core_down.weight, std=scale)
            if isinstance(blk.mlp, HydraStreamDenseSwiGLU):
                nn.init.zeros_(blk.mlp.side_down.weight)
            elif isinstance(blk.mlp, HydraStreamSwarmSwiGLU):
                nn.init.normal_(blk.mlp.agent_gate, std=0.02)
                nn.init.normal_(blk.mlp.agent_up, std=0.02)
                nn.init.zeros_(blk.mlp.agent_down)

    def kv_cache_elements_per_token(self, n_loops: int | None = None) -> int:
        loops = self.max_loops if n_loops is None else int(n_loops)
        if self.attn_type == "tala":
            return self.tala_d_base + (self.tala_d_stage + self.d_rope) * self.n_layers * loops
        return 2 * self.d_model * self.n_layers * loops

    @staticmethod
    def kv_cache_nbytes(kv_state: dict[object, object]) -> int:
        total = 0
        for v in kv_state.values():
            if isinstance(v, torch.Tensor):
                total += v.numel() * v.element_size()
            elif isinstance(v, tuple):
                for t in v:
                    if isinstance(t, torch.Tensor):
                        total += t.numel() * t.element_size()
        return total

    def forward_all_loops(
        self,
        idx: torch.Tensor,
        *,
        mode_k: int = 2,
        n_loops: int = 2,
        kv_state: dict[object, object] | None = None,
        pos_offset: int = 0,
        head_loops: tuple[int, ...] | None = None,
        last_token_only: bool = False,
    ) -> tuple[list[torch.Tensor], torch.Tensor]:
        b, t = idx.shape
        pos = torch.arange(pos_offset, pos_offset + t, device=idx.device)
        h = self.tok_emb(idx)
        if self.pos_emb is not None:
            h = h + self.pos_emb(pos)[None, :, :]

        base_kvs: list[tuple[torch.Tensor, torch.Tensor] | None]
        c_base_pass: torch.Tensor | None = None
        if self.attn_type == "tala":
            assert self.tala_base_in_norm is not None
            assert self.tala_base_proj is not None
            assert self.tala_base_out_norm is not None
            c_base = self.tala_base_out_norm(self.tala_base_proj(self.tala_base_in_norm(h)))
            use_absorbed = False
            if kv_state is not None:
                prev_b = kv_state.get("c_base")
                if prev_b is not None:
                    c_base = torch.cat([prev_b, c_base], dim=1)  # type: ignore[list-item]
                    use_absorbed = True
                kv_state["c_base"] = c_base
            if use_absorbed:
                # Incremental cached decode: skip full-history K/V materialization and use MLA-style absorption.
                base_kvs = [None] * self.n_layers
                c_base_pass = c_base
            else:
                # Training / prefill: decode shared base K/V once per physical layer and reuse across all `n_loops`.
                base_kvs = [blk.attn.decode_base_kv(c_base) for blk in self.layers]  # type: ignore[operator]
        else:
            base_kvs = [None] * self.n_layers

        z: torch.Tensor | None = None
        outs: list[torch.Tensor] = []
        aux_l: list[torch.Tensor] = []
        want_loops = set(range(n_loops)) if head_loops is None else set(head_loops)
        for lp in range(n_loops):
            h = h + self.loop_emb[lp]
            for li, blk in enumerate(self.layers):
                h, z = blk(
                    h,
                    z,
                    mode_k=mode_k,
                    base_kv=base_kvs[li],
                    c_base=c_base_pass,
                    kv_state=kv_state,
                    kv_key=(lp, li) if kv_state is not None else None,
                    pos_ids=pos,
                )
                if blk.mlp.last_aux_loss is not None:
                    aux_l.append(blk.mlp.last_aux_loss)
            if lp in want_loops:
                out_h = h if z is None else (h + z)
                if last_token_only:
                    out_h = out_h[:, -1:, :]
                outs.append(self.head(self.norm(out_h)))
        aux = sum(aux_l) / float(len(aux_l)) if aux_l else torch.tensor(0.0, device=idx.device)
        return outs, aux
