"""`HydraStream-2D-Mesh`: Neural Graph of `M` Parallel Inter-Connected Side Buses (standalone variant).

Leaves `HydraStream-2D-Swarm` (`hydrastream_2d.py`) completely untouched while upgrading the
passive single side accumulator `z` into a true multi-bus neural graph `Z` of shape `(B, T, M, D)`:
  - Core trunk `h` (50% width) remains strictly invariant (`core_slice_max_diff == 0.0`),
    preserving `50% T=1` self-speculative decoding and `TALA` (`13.71x` KV compression).
  - At every layer & loop, the `M` side buses exchange information through a Sinkhorn-Knopp
    doubly-stochastic mixing matrix `A in R^{M x M}` (mHC-style stability across `T=4` loops).
  - Each bus `m` computes its update from BOTH `h.detach()` AND its own mixed bus state `z_tilde_m`,
    creating true multi-path neural computation across layers and loops at Iso-Params / Iso-FLOPs.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from hydrastream.cartridges.base import RMSNorm
from hydrastream.core.hydrastream_2d import CausalSelfAttn, TALACausalSelfAttn


def sinkhorn_doubly_stochastic(logits: torch.Tensor, n_iters: int = 5) -> torch.Tensor:
    """Project an `(M, M)` logit matrix onto the Birkhoff polytope (rows & cols sum to 1)."""
    log_p = logits.float()
    for _ in range(n_iters):
        log_p = log_p - torch.logsumexp(log_p, dim=-1, keepdim=True)
        log_p = log_p - torch.logsumexp(log_p, dim=-2, keepdim=True)
    return log_p.exp()


class HydraStreamMeshSwiGLU(nn.Module):
    """`HydraStream-2D-Mesh` MLP: protected `core` (50%) + `M` inter-connected parallel side buses."""

    def __init__(self, d_model: int, d_ff: int, n_buses: int = 4) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.d_core = d_ff // 2
        self.n_buses = int(n_buses)
        self.d_bus = (d_ff // 2) // 2  # Iso-FLOPs at top-2: 2 * d_bus == d_ff // 2

        # Protected core path (writes strictly to `h`)
        self.core_gate = nn.Linear(d_model, self.d_core, bias=False)
        self.core_up = nn.Linear(d_model, self.d_core, bias=False)
        self.core_down = nn.Linear(self.d_core, d_model, bias=False)

        # Inter-bus Sinkhorn graph mixing `A in R^{M x M}` (initialized near Identity for stability)
        init_mix = torch.eye(self.n_buses) * 2.5
        self.bus_mix_logits = nn.Parameter(init_mix)
        self.bus_in_norm = RMSNorm(d_model)
        self.bus_feedback_scale = nn.Parameter(torch.full((self.n_buses,), 0.25))

        # Sparse top-k router + per-bus SwiGLU weights (Iso-Param with HydraStreamSwarmSwiGLU)
        self.router = nn.Linear(d_model, self.n_buses, bias=False)
        self.bus_gate = nn.Parameter(torch.empty(self.n_buses, self.d_bus, d_model))
        self.bus_up = nn.Parameter(torch.empty(self.n_buses, self.d_bus, d_model))
        self.bus_down = nn.Parameter(torch.zeros(self.n_buses, d_model, self.d_bus))

        self.last_aux_loss: torch.Tensor | None = None
        self.last_bus_fracs: list[float] = []
        self.last_router_entropy: float = 0.0

    def forward(
        self,
        x_core: torch.Tensor,
        z_buses: torch.Tensor | None,
        mode_k: int = 2,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        dh = self.core_down(F.silu(self.core_gate(x_core)) * self.core_up(x_core))
        if mode_k <= 0:
            self.last_aux_loss = None
            return dh, None

        xd = x_core.detach()
        b, t, d = xd.shape
        m = self.n_buses

        # 1. Mix parallel side buses through doubly-stochastic Sinkhorn graph `A`
        if z_buses is None:
            z_mixed = torch.zeros(b, t, m, d, device=xd.device, dtype=xd.dtype)
            u_in = xd.unsqueeze(2).expand(b, t, m, d)
        else:
            mix = sinkhorn_doubly_stochastic(self.bus_mix_logits).to(z_buses.dtype)  # (M, M)
            z_mixed = torch.einsum("ij,btjd->btid", mix, z_buses)
            fb = self.bus_feedback_scale.to(xd.dtype).view(1, 1, m, 1)
            u_in = xd.unsqueeze(2) + fb * self.bus_in_norm(z_mixed)

        # 2. Route top-k buses per token (same Iso-FLOPs sparse routing as Swarm)
        probs = F.softmax(self.router(xd).float(), dim=-1)  # (B, T, M)
        k_eff = min(int(mode_k), m)
        if k_eff == m:
            weights = probs.to(xd.dtype)
            mask = torch.ones_like(probs)
        else:
            top_v, top_i = torch.topk(probs, k=k_eff, dim=-1)
            top_v = top_v / top_v.sum(dim=-1, keepdim=True).clamp_min(1e-6)
            weights = torch.zeros_like(probs).scatter_(-1, top_i, top_v).to(xd.dtype)
            mask = torch.zeros_like(probs).scatter_(-1, top_i, 1.0)

        f_k = mask.mean(dim=(0, 1)) / float(k_eff)
        p_k = probs.mean(dim=(0, 1))
        self.last_aux_loss = float(m) * (f_k * p_k).sum()
        with torch.no_grad():
            self.last_bus_fracs = [round(float(v), 4) for v in f_k.cpu().tolist()]
            ent = -(probs * probs.clamp_min(1e-8).log()).sum(dim=-1).mean().item()
            self.last_router_entropy = round(float(ent / math.log(max(2, m))), 4)

        # 3. Each bus processes its OWN mixed state + `h.detach()` and updates its own stream
        g = torch.einsum("btmd,mad->btma", u_in, self.bus_gate)
        u = torch.einsum("btmd,mad->btma", u_in, self.bus_up)
        act = (F.silu(g) * u) * weights.unsqueeze(-1)
        dz_buses = torch.einsum("btma,mda->btmd", act, self.bus_down)
        z_next = z_mixed + dz_buses
        return dh, z_next


class HydraMeshBlock(nn.Module):
    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_ff: int,
        n_buses: int = 4,
        *,
        attn_type: str = "tala",
        tala_d_base: int | None = None,
        tala_d_stage: int | None = None,
    ) -> None:
        super().__init__()
        self.norm1 = RMSNorm(d_model)
        if attn_type == "mha":
            self.attn: nn.Module = CausalSelfAttn(d_model, n_heads)
        elif attn_type == "tala":
            db = int(tala_d_base) if tala_d_base is not None else max(32, d_model // 2)
            ds = int(tala_d_stage) if tala_d_stage is not None else max(16, d_model // 8)
            self.attn = TALACausalSelfAttn(d_model, n_heads, d_base=db, d_stage=ds)
        else:
            raise ValueError(f"Unknown attn_type={attn_type!r}; expected 'mha' or 'tala'.")
        self.norm2 = RMSNorm(d_model)
        self.mlp = HydraStreamMeshSwiGLU(d_model, d_ff, n_buses=n_buses)

    def forward(
        self,
        h: torch.Tensor,
        z_buses: torch.Tensor | None,
        *,
        mode_k: int = 2,
        base_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
        c_base: torch.Tensor | None = None,
        kv_state: dict[object, object] | None = None,
        kv_key: tuple[int, int] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        h = h + self.attn(self.norm1(h), base_kv=base_kv, c_base=c_base, kv_state=kv_state, kv_key=kv_key)
        dh, z_next = self.mlp(self.norm2(h), z_buses, mode_k=mode_k)
        h = h + dh
        return h, z_next


class HydraStream2DMeshModel(nn.Module):
    """2D Elastic (`Width × Depth`) HydraStream Transformer with an `M`-bus neural mesh."""

    def __init__(
        self,
        vocab_size: int,
        *,
        d_model: int = 512,
        n_layers: int = 6,
        n_heads: int = 8,
        d_ff: int = 2048,
        max_len: int = 1024,
        n_buses: int = 4,
        max_loops: int = 4,
        attn_type: str = "tala",
        tala_d_base: int | None = None,
        tala_d_stage: int | None = None,
    ) -> None:
        super().__init__()
        self.arch = "mesh"
        self.attn_type = attn_type
        self.d_model = int(d_model)
        self.n_layers = int(n_layers)
        self.n_buses = int(n_buses)
        self.max_loops = int(max_loops)
        self.tala_d_base = int(tala_d_base) if tala_d_base is not None else max(32, d_model // 2)
        self.tala_d_stage = int(tala_d_stage) if tala_d_stage is not None else max(16, d_model // 8)

        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(max_len, d_model)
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
                HydraMeshBlock(
                    d_model,
                    n_heads,
                    d_ff,
                    n_buses=n_buses,
                    attn_type=attn_type,
                    tala_d_base=self.tala_d_base,
                    tala_d_stage=self.tala_d_stage,
                )
                for _ in range(n_layers)
            ]
        )
        # Learned readout combination across the `M` parallel buses before `lm_head`
        self.bus_readout_weights = nn.Parameter(torch.ones(self.n_buses))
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
            nn.init.normal_(blk.mlp.bus_gate, std=0.02)
            nn.init.normal_(blk.mlp.bus_up, std=0.02)
            nn.init.zeros_(blk.mlp.bus_down)

    def kv_cache_elements_per_token(self, n_loops: int | None = None) -> int:
        loops = self.max_loops if n_loops is None else int(n_loops)
        if self.attn_type == "tala":
            return self.tala_d_base + self.tala_d_stage * self.n_layers * loops
        return 2 * self.d_model * self.n_layers * loops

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
        h = self.tok_emb(idx) + self.pos_emb(pos)[None, :, :]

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
                base_kvs = [None] * self.n_layers
                c_base_pass = c_base
            else:
                base_kvs = [blk.attn.decode_base_kv(c_base) for blk in self.layers]  # type: ignore[operator]
        else:
            base_kvs = [None] * self.n_layers

        z_buses: torch.Tensor | None = None
        outs: list[torch.Tensor] = []
        aux_l: list[torch.Tensor] = []
        want_loops = set(range(n_loops)) if head_loops is None else set(head_loops)

        for lp in range(n_loops):
            h = h + self.loop_emb[lp]
            for li, blk in enumerate(self.layers):
                h, z_buses = blk(
                    h,
                    z_buses,
                    mode_k=mode_k,
                    base_kv=base_kvs[li],
                    c_base=c_base_pass,
                    kv_state=kv_state,
                    kv_key=(lp, li) if kv_state is not None else None,
                )
                if blk.mlp.last_aux_loss is not None:
                    aux_l.append(blk.mlp.last_aux_loss)
            if lp in want_loops:
                if z_buses is None:
                    out_h = h
                else:
                    w_out = self.bus_readout_weights.to(z_buses.dtype).view(1, 1, self.n_buses, 1)
                    out_h = h + (z_buses * w_out).sum(dim=2)
                if last_token_only:
                    out_h = out_h[:, -1:, :]
                outs.append(self.head(self.norm(out_h)))

        aux = sum(aux_l) / float(len(aux_l)) if aux_l else torch.tensor(0.0, device=idx.device)
        return outs, aux
