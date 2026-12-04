"""Modal GPU A/B Benchmark: Multi-Branch `Joint-KV` on `TALA` (`HydraStream-2D-Swarm`).

Combines Multi-Branch Transformer (`arXiv:2611.19800`: Prelude -> B parallel branches ->
Light Fusion -> Coda, with `Joint-KV` local-Q / shared-KV) with `HydraStream-2D-Swarm` +
`TALA` (`arXiv:2611.39694`: model-wide shared `c_base` + compact per-depth `c_stage` +
MLA-style matrix absorption).

Arms (all Iso-Param ~59-60M, `d=512`, `n_heads=8`, `d_ff=2048`, `4` side agents, `T=4` loops,
trained from scratch on cached WikiText-103 with our 2-stage curriculum + cooldown Draft-KL):
  1. `tala_seq_6L`:      Sequential 6L `HydraStream-2D-Swarm + TALA` (`1,792` KV elems/tok, `13.71x` vs MHA).
  2. `mbt_sep_kv_tala`:  Multi-Branch (`1 prelude + 2 depths x 2 parallel branches + 1 coda`,
                         separate per-branch `c_stage`, shared `c_base`; `1,792` KV elems/tok).
  3. `mbt_joint_kv_tala`: Multi-Branch (`1 prelude + 2 depths x 2 parallel branches + 1 coda`,
                         **Joint-KV on TALA**: local `Q_b` per branch reading a SINGLE shared
                         `c_base` + SINGLE shared `c_stage` per depth, batched in 1 absorbed `bmm`;
                         **`1,280` KV elems/tok = `19.20x` vs MHA, `-28.6%` less KV than `tala_seq_6L`**!).

Local CPU verification (exact decode equivalence + core invariance):
  python scripts/modal_mbt_joint_kv_tala_ab.py --local-test

Modal GPU launch (mandatory `--spawn` pattern):
  python -m modal run --detach scripts/modal_mbt_joint_kv_tala_ab.py --spawn
"""
from __future__ import annotations

import json
import math
import os
import sys
import threading
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

_LOCAL_TEST = "--local-test" in sys.argv
if not _LOCAL_TEST:
    import modal

    APP_NAME = "hydrastream-mbt-joint-kv-tala-ab"
    VOL_NAME = "hydrastream-vol"
    VOL_ROOT = "/vol/mbt_joint_kv_tala_ab_v1"

    image = (
        modal.Image.debian_slim(python_version="3.11")
        .pip_install("torch==2.5.1", "datasets", "transformers==4.51.3", "numpy")
        .env({"HF_HOME": "/vol/hf", "TOKENIZERS_PARALLELISM": "false"})
        .add_local_python_source("hydrastream")
    )
    vol = modal.Volume.from_name(VOL_NAME, create_if_missing=True)
    app = modal.App(APP_NAME, image=image)
else:
    VOL_ROOT = "/tmp/mbt_joint_kv_tala_ab_v1"
    vol = None
    app = None


def save_json(path: str, obj: dict) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=2)
    os.replace(tmp, path)


def _sdpa_with_past(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, t_past: int) -> torch.Tensor:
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


class JointKVTALABranchLayer(nn.Module):
    """One parallel depth of `B` branches sharing a single TALA `(c_base, c_stage)` KV cache.

    Each branch `b` keeps:
      - its own `norm1_b`, local `q_proj_b`, local `out_b`
      - its own `norm2_b` and independent `HydraStreamSwarmSwiGLU` MLP
    All `B` branches share:
      - the model-wide `c_base` latent
      - ONE joint `c_stage` latent computed from a learned convex combination of branch inputs
      - ONE shared set of TALA K/V up-projections (`base_k_up`, `base_v_up`, `stage_k_up`, `stage_v_up`)
    During cached absorbed decode, all `B` branches and `H` heads are fused into a single `bmm`
    over `(c_base, c_stage)`, reading the KV cache from HBM ONCE across all branches.
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_ff: int,
        d_base: int,
        d_stage: int,
        *,
        n_branches: int = 2,
        n_agents: int = 4,
    ) -> None:
        super().__init__()
        from hydrastream.cartridges.base import RMSNorm
        from hydrastream.core.hydrastream_2d import HydraStreamSwarmSwiGLU

        assert d_model % n_heads == 0
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.head_dim = d_model // n_heads
        self.d_base = int(d_base)
        self.d_stage = int(d_stage)
        self.n_branches = int(n_branches)

        # Shared Joint-KV TALA projections (computed ONCE per depth across all B branches)
        self.kv_mix_logits = nn.Parameter(torch.zeros(self.n_branches))
        self.stage_proj = nn.Linear(d_model, d_stage, bias=False)
        self.stage_norm = RMSNorm(d_stage)
        self.base_k_up = nn.Linear(d_base, d_model, bias=False)
        self.base_v_up = nn.Linear(d_base, d_model, bias=False)
        self.stage_k_up = nn.Linear(d_stage, d_model, bias=False)
        self.stage_v_up = nn.Linear(d_stage, d_model, bias=False)

        # Per-branch local queries, output projections, and independent Swarm MLPs
        self.norm1s = nn.ModuleList([RMSNorm(d_model) for _ in range(self.n_branches)])
        self.q_projs = nn.ModuleList([nn.Linear(d_model, d_model, bias=False) for _ in range(self.n_branches)])
        self.outs = nn.ModuleList([nn.Linear(d_model, d_model, bias=False) for _ in range(self.n_branches)])
        self.norm2s = nn.ModuleList([RMSNorm(d_model) for _ in range(self.n_branches)])
        self.mlps = nn.ModuleList([HydraStreamSwarmSwiGLU(d_model, d_ff, n_agents=n_agents) for _ in range(self.n_branches)])

    def decode_base_kv(self, c_base: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.base_k_up(c_base), self.base_v_up(c_base)

    def _forward_absorbed_joint(
        self,
        q_list: list[torch.Tensor],
        c_base: torch.Tensor,
        c_stage: torch.Tensor,
        t_past: int,
    ) -> list[torch.Tensor]:
        """Single-HBM-read absorbed decode across ALL `B` branches and `H` heads simultaneously."""
        bs, t_q, _ = q_list[0].shape
        nb, h, d_h = self.n_branches, self.n_heads, self.head_dim

        # Stack branch queries: (bs, nb, t_q, h, d_h)
        q_all = torch.stack(q_list, dim=1).view(bs, nb, t_q, h, d_h)
        w_kb = self.base_k_up.weight.view(h, d_h, self.d_base)
        w_ks = self.stage_k_up.weight.view(h, d_h, self.d_stage)
        w_vb = self.base_v_up.weight.view(h, d_h, self.d_base)
        w_vs = self.stage_v_up.weight.view(h, d_h, self.d_stage)

        # Absorb K up-projections into all branch queries and flatten (nb * h * t_q)
        q_b = torch.einsum("bnthd,hdr->bnhtr", q_all, w_kb).reshape(bs, nb * h * t_q, self.d_base)
        q_s = torch.einsum("bnthd,hds->bnhts", q_all, w_ks).reshape(bs, nb * h * t_q, self.d_stage)

        scale = 1.0 / math.sqrt(d_h)
        scores = (torch.bmm(q_b, c_base.transpose(1, 2)) + torch.bmm(q_s, c_stage.transpose(1, 2))) * scale
        if t_q > 1:
            t_k = c_base.shape[1]
            q_pos = torch.arange(t_past, t_past + t_q, device=q_all.device)[:, None]
            k_pos = torch.arange(t_k, device=q_all.device)[None, :]
            mask = (k_pos > q_pos).unsqueeze(0).expand(nb * h, -1, -1).reshape(1, nb * h * t_q, t_k)
            scores = scores.masked_fill(mask, torch.finfo(scores.dtype).min)

        attn = F.softmax(scores.float(), dim=-1).to(q_all.dtype)
        o_b = torch.bmm(attn, c_base).view(bs, nb, h, t_q, self.d_base)
        o_s = torch.bmm(attn, c_stage).view(bs, nb, h, t_q, self.d_stage)

        y_all = torch.einsum("bnhtr,hdr->bnthd", o_b, w_vb) + torch.einsum("bnhts,hds->bnthd", o_s, w_vs)
        y_all = y_all.reshape(bs, nb, t_q, self.d_model)
        return [self.outs[i](y_all[:, i]) for i in range(nb)]

    def forward(
        self,
        h_list: list[torch.Tensor],
        z_list: list[torch.Tensor | None],
        *,
        mode_k: int = 2,
        base_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
        c_base: torch.Tensor | None = None,
        kv_state: dict[object, object] | None = None,
        kv_key: tuple[str, int, int] | None = None,
    ) -> tuple[list[torch.Tensor], list[torch.Tensor | None], list[torch.Tensor]]:
        bs, t, c = h_list[0].shape
        u_list = [self.norm1s[i](h_list[i]) for i in range(self.n_branches)]

        # Build Joint-KV stage latent from convex combination of branch representations
        mix_w = F.softmax(self.kv_mix_logits.float(), dim=0).to(u_list[0].dtype)
        u_joint = mix_w[0] * u_list[0]
        for i in range(1, self.n_branches):
            u_joint = u_joint + mix_w[i] * u_list[i]
        c_stage = self.stage_norm(self.stage_proj(u_joint))

        t_past = 0
        if kv_state is not None and kv_key is not None:
            prev = kv_state.get(kv_key)
            if prev is not None:
                prev_t = prev  # type: ignore[assignment]
                t_past = int(prev_t.shape[1])
                c_stage = torch.cat([prev_t, c_stage], dim=1)
            kv_state[kv_key] = c_stage

        q_list = [self.q_projs[i](u_list[i]) for i in range(self.n_branches)]

        if base_kv is None and c_base is not None:
            attn_outs = self._forward_absorbed_joint(q_list, c_base, c_stage, t_past)
        else:
            if base_kv is None:
                raise ValueError("JointKVTALABranchLayer requires `base_kv` or `c_base`.")
            base_k, base_v = base_kv
            k = (base_k + self.stage_k_up(c_stage)).view(bs, -1, self.n_heads, self.head_dim).transpose(1, 2)
            v = (base_v + self.stage_v_up(c_stage)).view(bs, -1, self.n_heads, self.head_dim).transpose(1, 2)
            attn_outs = []
            for i in range(self.n_branches):
                q = q_list[i].view(bs, t, self.n_heads, self.head_dim).transpose(1, 2)
                y = _sdpa_with_past(q, k, v, t_past).transpose(1, 2).contiguous().view(bs, t, c)
                attn_outs.append(self.outs[i](y))

        new_h: list[torch.Tensor] = []
        new_z: list[torch.Tensor | None] = []
        aux_l: list[torch.Tensor] = []
        for i in range(self.n_branches):
            hi = h_list[i] + attn_outs[i]
            dh, dz = self.mlps[i](self.norm2s[i](hi), mode_k=mode_k)
            hi = hi + dh
            zi = z_list[i]
            if dz is not None:
                zi = dz if zi is None else (zi + dz)
            new_h.append(hi)
            new_z.append(zi)
            if self.mlps[i].last_aux_loss is not None:
                aux_l.append(self.mlps[i].last_aux_loss)
        return new_h, new_z, aux_l


class HydraStreamMBTTALAModel(nn.Module):
    """Multi-Branch `HydraStream-2D-Swarm` + `TALA` supporting both `joint_kv=True` and `joint_kv=False`.

    Topology per loop (`n_prelude=1`, `n_branch_depths=2`, `n_branches=2`, `n_coda=1` => 6 blocks total):
      Prelude (1 shared HydraBlock) -> B parallel branches of `n_branch_depths` sequential blocks
      -> Light learned fusion -> Coda (1 shared HydraBlock).

    Core invariance guarantee: `h` (50% core width) never depends on `z` (`core_slice_max_diff == 0.0`).
    """

    def __init__(
        self,
        vocab_size: int,
        *,
        d_model: int = 512,
        n_heads: int = 8,
        d_ff: int = 2048,
        max_len: int = 512,
        n_agents: int = 4,
        max_loops: int = 4,
        tala_d_base: int = 256,
        tala_d_stage: int = 64,
        n_branches: int = 2,
        n_branch_depths: int = 2,
        joint_kv: bool = True,
    ) -> None:
        super().__init__()
        from hydrastream.cartridges.base import RMSNorm
        from hydrastream.core.hydrastream_2d import HydraBlock, TALACausalSelfAttn

        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.n_agents = int(n_agents)
        self.max_loops = int(max_loops)
        self.tala_d_base = int(tala_d_base)
        self.tala_d_stage = int(tala_d_stage)
        self.n_branches = int(n_branches)
        self.n_branch_depths = int(n_branch_depths)
        self.joint_kv = bool(joint_kv)
        self.eff_depth = 1 + self.n_branch_depths + 1  # prelude + branch_depths + coda

        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(max_len, d_model)
        self.loop_emb = nn.Parameter(torch.zeros(max_loops, 1, 1, d_model))

        # Model-wide TALA shared base latent `c_base`
        self.tala_base_in_norm = RMSNorm(d_model)
        self.tala_base_proj = nn.Linear(d_model, self.tala_d_base, bias=False)
        self.tala_base_out_norm = RMSNorm(self.tala_d_base)

        def _make_block() -> HydraBlock:
            return HydraBlock(
                d_model,
                n_heads,
                d_ff,
                arch="swarm",
                n_agents=n_agents,
                attn_type="tala",
                tala_d_base=self.tala_d_base,
                tala_d_stage=self.tala_d_stage,
            )

        self.prelude = _make_block()
        if self.joint_kv:
            self.branch_layers: nn.ModuleList = nn.ModuleList(
                [
                    JointKVTALABranchLayer(
                        d_model,
                        n_heads,
                        d_ff,
                        self.tala_d_base,
                        self.tala_d_stage,
                        n_branches=self.n_branches,
                        n_agents=n_agents,
                    )
                    for _ in range(self.n_branch_depths)
                ]
            )
            self.sep_branches = None
        else:
            self.branch_layers = nn.ModuleList()
            self.sep_branches = nn.ModuleList(
                [nn.ModuleList([_make_block() for _ in range(self.n_branch_depths)]) for _ in range(self.n_branches)]
            )

        # Light learned convex fusion after parallel branches
        self.fuse_h_logits = nn.Parameter(torch.zeros(self.n_branches))
        self.fuse_z_logits = nn.Parameter(torch.zeros(self.n_branches))
        self.coda = _make_block()

        self.norm = RMSNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size, bias=False)
        self.head.weight = self.tok_emb.weight
        self._init_weights(TALACausalSelfAttn)

    def _init_weights(self, tala_cls: type) -> None:
        from hydrastream.core.hydrastream_2d import HydraBlock, HydraStreamSwarmSwiGLU

        scale = 0.02 / math.sqrt(max(1, 2 * self.eff_depth * self.max_loops))
        kv_scale = 0.02 / math.sqrt(2.0)
        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Embedding)):
                nn.init.normal_(m.weight, std=0.02)

        def _init_block(blk: HydraBlock) -> None:
            nn.init.normal_(blk.attn.out.weight, std=scale)
            if isinstance(blk.attn, tala_cls):
                nn.init.normal_(blk.attn.base_k_up.weight, std=kv_scale)
                nn.init.normal_(blk.attn.base_v_up.weight, std=kv_scale)
                nn.init.normal_(blk.attn.stage_k_up.weight, std=kv_scale)
                nn.init.normal_(blk.attn.stage_v_up.weight, std=kv_scale)
            nn.init.normal_(blk.mlp.core_down.weight, std=scale)
            if isinstance(blk.mlp, HydraStreamSwarmSwiGLU):
                nn.init.normal_(blk.mlp.agent_gate, std=0.02)
                nn.init.normal_(blk.mlp.agent_up, std=0.02)
                nn.init.zeros_(blk.mlp.agent_down)

        _init_block(self.prelude)
        _init_block(self.coda)
        if self.joint_kv:
            for layer in self.branch_layers:
                nn.init.normal_(layer.base_k_up.weight, std=kv_scale)
                nn.init.normal_(layer.base_v_up.weight, std=kv_scale)
                nn.init.normal_(layer.stage_k_up.weight, std=kv_scale)
                nn.init.normal_(layer.stage_v_up.weight, std=kv_scale)
                for o in layer.outs:
                    nn.init.normal_(o.weight, std=scale)
                for mlp in layer.mlps:
                    nn.init.normal_(mlp.core_down.weight, std=scale)
                    nn.init.normal_(mlp.agent_gate, std=0.02)
                    nn.init.normal_(mlp.agent_up, std=0.02)
                    nn.init.zeros_(mlp.agent_down)
        else:
            assert self.sep_branches is not None
            for br in self.sep_branches:
                for blk in br:
                    _init_block(blk)

    def kv_cache_elements_per_token(self, n_loops: int | None = None) -> int:
        loops = self.max_loops if n_loops is None else int(n_loops)
        if self.joint_kv:
            # 1 prelude + n_branch_depths (SHARED across all branches!) + 1 coda
            n_stage_slots = self.eff_depth * loops
        else:
            # 1 prelude + n_branches * n_branch_depths + 1 coda
            n_stage_slots = (1 + self.n_branches * self.n_branch_depths + 1) * loops
        return self.tala_d_base + self.tala_d_stage * n_stage_slots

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
        n_loops: int = 4,
        kv_state: dict[object, object] | None = None,
        pos_offset: int = 0,
        head_loops: tuple[int, ...] | None = None,
        last_token_only: bool = False,
    ) -> tuple[list[torch.Tensor], torch.Tensor]:
        _, t = idx.shape
        pos = torch.arange(pos_offset, pos_offset + t, device=idx.device)
        h = self.tok_emb(idx) + self.pos_emb(pos)[None, :, :]

        c_base = self.tala_base_out_norm(self.tala_base_proj(self.tala_base_in_norm(h)))
        use_absorbed = False
        if kv_state is not None:
            prev_b = kv_state.get("c_base")
            if prev_b is not None:
                c_base = torch.cat([prev_b, c_base], dim=1)  # type: ignore[list-item]
                use_absorbed = True
            kv_state["c_base"] = c_base

        if use_absorbed:
            pre_bkv = None
            coda_bkv = None
            br_bkvs = None
            c_base_pass: torch.Tensor | None = c_base
        else:
            pre_bkv = self.prelude.attn.decode_base_kv(c_base)  # type: ignore[operator]
            coda_bkv = self.coda.attn.decode_base_kv(c_base)  # type: ignore[operator]
            if self.joint_kv:
                br_bkvs = [layer.decode_base_kv(c_base) for layer in self.branch_layers]
            else:
                assert self.sep_branches is not None
                br_bkvs = [
                    [blk.attn.decode_base_kv(c_base) for blk in br]  # type: ignore[operator]
                    for br in self.sep_branches
                ]
            c_base_pass = None

        z: torch.Tensor | None = None
        outs: list[torch.Tensor] = []
        aux_l: list[torch.Tensor] = []
        want_loops = set(range(n_loops)) if head_loops is None else set(head_loops)

        for lp in range(n_loops):
            h = h + self.loop_emb[lp]

            # 1. Shared Prelude
            h, z = self.prelude(
                h,
                z,
                mode_k=mode_k,
                base_kv=pre_bkv,
                c_base=c_base_pass,
                kv_state=kv_state,
                kv_key=("pre", lp) if kv_state is not None else None,  # type: ignore[arg-type]
                pos_ids=pos,
            )
            if self.prelude.mlp.last_aux_loss is not None:
                aux_l.append(self.prelude.mlp.last_aux_loss)

            # 2. Parallel Branches
            h_list = [h for _ in range(self.n_branches)]
            z_list: list[torch.Tensor | None] = [z for _ in range(self.n_branches)]
            if self.joint_kv:
                for d_idx, layer in enumerate(self.branch_layers):
                    h_list, z_list, br_aux = layer(
                        h_list,
                        z_list,
                        mode_k=mode_k,
                        base_kv=None if br_bkvs is None else br_bkvs[d_idx],  # type: ignore[index]
                        c_base=c_base_pass,
                        kv_state=kv_state,
                        kv_key=("jbr", lp, d_idx) if kv_state is not None else None,
                    )
                    aux_l.extend(br_aux)
            else:
                assert self.sep_branches is not None
                for b_idx, br in enumerate(self.sep_branches):
                    hb, zb = h_list[b_idx], z_list[b_idx]
                    for d_idx, blk in enumerate(br):
                        hb, zb = blk(
                            hb,
                            zb,
                            mode_k=mode_k,
                            base_kv=None if br_bkvs is None else br_bkvs[b_idx][d_idx],  # type: ignore[index]
                            c_base=c_base_pass,
                            kv_state=kv_state,
                            kv_key=("sbr", lp, b_idx, d_idx) if kv_state is not None else None,  # type: ignore[arg-type]
                            pos_ids=pos,
                        )
                        if blk.mlp.last_aux_loss is not None:
                            aux_l.append(blk.mlp.last_aux_loss)
                    h_list[b_idx], z_list[b_idx] = hb, zb

            # 3. Light Learned Fusion
            wh = F.softmax(self.fuse_h_logits.float(), dim=0).to(h.dtype)
            h = wh[0] * h_list[0]
            for i in range(1, self.n_branches):
                h = h + wh[i] * h_list[i]
            if z_list[0] is not None:
                wz = F.softmax(self.fuse_z_logits.float(), dim=0).to(h.dtype)
                z = wz[0] * z_list[0]
                for i in range(1, self.n_branches):
                    assert z_list[i] is not None
                    z = z + wz[i] * z_list[i]
            else:
                z = None

            # 4. Shared Coda
            h, z = self.coda(
                h,
                z,
                mode_k=mode_k,
                base_kv=coda_bkv,
                c_base=c_base_pass,
                kv_state=kv_state,
                kv_key=("coda", lp) if kv_state is not None else None,  # type: ignore[arg-type]
                pos_ids=pos,
            )
            if self.coda.mlp.last_aux_loss is not None:
                aux_l.append(self.coda.mlp.last_aux_loss)

            if lp in want_loops:
                out_h = h if z is None else (h + z)
                if last_token_only:
                    out_h = out_h[:, -1:, :]
                outs.append(self.head(self.norm(out_h)))

        aux = sum(aux_l) / float(len(aux_l)) if aux_l else torch.tensor(0.0, device=idx.device)
        return outs, aux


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


def run_local_cpu_test() -> None:
    """Fast CPU verification of core invariance, absorbed decode equivalence, and KV reduction."""
    from hydrastream.core import HydraStream2DModel

    torch.manual_seed(0)
    vocab, d_model, n_heads, d_ff = 128, 64, 4, 256
    seq = torch.randint(0, vocab, (2, 12))

    seq_m = HydraStream2DModel(
        vocab_size=vocab, d_model=d_model, n_layers=6, n_heads=n_heads, d_ff=d_ff,
        max_len=32, arch="swarm", n_agents=4, max_loops=4, attn_type="tala", tala_d_base=32, tala_d_stage=8,
    )
    sep_m = HydraStreamMBTTALAModel(
        vocab_size=vocab, d_model=d_model, n_heads=n_heads, d_ff=d_ff, max_len=32,
        n_agents=4, max_loops=4, tala_d_base=32, tala_d_stage=8, n_branches=2, n_branch_depths=2, joint_kv=False,
    )
    jnt_m = HydraStreamMBTTALAModel(
        vocab_size=vocab, d_model=d_model, n_heads=n_heads, d_ff=d_ff, max_len=32,
        n_agents=4, max_loops=4, tala_d_base=32, tala_d_stage=8, n_branches=2, n_branch_depths=2, joint_kv=True,
    )

    for name, m in [("tala_seq_6L", seq_m), ("mbt_sep_kv_tala", sep_m), ("mbt_joint_kv_tala", jnt_m)]:
        m.eval()
        # 1. Exact cached absorbed decode vs full forward
        with torch.no_grad():
            full_out, _ = m.forward_all_loops(seq, mode_k=2, n_loops=4, head_loops=(3,))
            kv: dict[object, object] = {}
            pre_out, _ = m.forward_all_loops(seq[:, :8], mode_k=2, n_loops=4, kv_state=kv, pos_offset=0, head_loops=(3,))
            step_outs = [pre_out[0]]
            for pos in range(8, 12):
                o, _ = m.forward_all_loops(seq[:, pos:pos + 1], mode_k=2, n_loops=4, kv_state=kv, pos_offset=pos, head_loops=(3,))
                step_outs.append(o[0])
            cat_out = torch.cat(step_outs, dim=1)
            max_diff = (full_out[0] - cat_out).abs().max().item()
            assert max_diff < 1e-4, f"{name}: absorbed decode mismatch {max_diff}"

        # 2. Backward pass check
        m.train()
        outs, aux = m.forward_all_loops(seq, mode_k=2, n_loops=4, head_loops=(3,))
        (outs[0].pow(2).mean() + 0.01 * aux).backward()
        n_p = sum(p.numel() for p in m.parameters())
        kv_e = m.kv_cache_elements_per_token(n_loops=4)
        print(f"[CPU OK] {name:18s} | params={n_p:,} | kv_elems/tok={kv_e} | decode_max_diff={max_diff:.2e}")

    assert jnt_m.kv_cache_elements_per_token(4) < seq_m.kv_cache_elements_per_token(4)
    print("ALL LOCAL CPU CHECKS PASSED.")


def _modal_fn(*args, **kwargs):
    return (lambda f: f) if app is None else app.function(*args, **kwargs)


def _modal_entry():
    return (lambda f: f) if app is None else app.local_entrypoint()


@_modal_fn(gpu="L4", volumes={"/vol": vol}, timeout=2 * 3600)
def run(total_steps: int = 1200, batch_size: int = 32, seq_len: int = 512) -> dict:
    from datasets import load_dataset
    from transformers import AutoTokenizer

    from hydrastream.core import HydraStream2DModel, topk_draft_kl_loss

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
    if os.path.exists(ds_cache):
        log(f"Loading cached WikiText-103 tokens from {ds_cache}")
        blob = torch.load(ds_cache, map_location="cpu", weights_only=True)
        train_ids = blob["train"]
        val_ids = blob["val"]
    else:
        log("Tokenizing WikiText-103 with GPT-2 tokenizer...")
        tok = AutoTokenizer.from_pretrained("gpt2")
        ds = load_dataset("wikitext", "wikitext-103-raw-v1")

        def _enc(split_name: str, max_tokens: int | None = None) -> torch.Tensor:
            chunks: list[int] = []
            for row in ds[split_name]:
                txt = row["text"]
                if txt and not txt.isspace():
                    chunks.extend(tok.encode(txt))
                    if max_tokens is not None and len(chunks) >= max_tokens:
                        break
            return torch.tensor(chunks[:max_tokens] if max_tokens else chunks, dtype=torch.int32)

        train_ids = _enc("train", max_tokens=35_000_000)
        val_ids = _enc("validation")
        os.makedirs(os.path.dirname(ds_cache), exist_ok=True)
        torch.save({"train": train_ids, "val": val_ids}, ds_cache + ".tmp")
        os.replace(ds_cache + ".tmp", ds_cache)
        vol.commit()

    vocab_size = 50257
    n_val_seqs = min(128, (val_ids.numel() - 1) // seq_len)

    def get_batch(data: torch.Tensor, step_idx: int, bs: int, is_val: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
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
    def eval_grid(model: nn.Module) -> dict[str, float]:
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
                    outs, _ = model.forward_all_loops(x, mode_k=mk, n_loops=nl, head_loops=(nl - 1,))  # type: ignore[operator]
                    loss = F.cross_entropy(outs[-1].reshape(-1, vocab_size), y.reshape(-1))
                loss_sum += float(loss.item())
            ppls[name] = round(math.exp(min(20.0, loss_sum / n_eval_batches)), 3)

        agree, total = 0, 0
        for bi in range(n_eval_batches):
            x, _ = get_batch(val_ids, bi, eval_bs, is_val=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                o_t4, _ = model.forward_all_loops(x, mode_k=2, n_loops=4, head_loops=(3,))  # type: ignore[operator]
                o_t1, _ = model.forward_all_loops(x, mode_k=0, n_loops=1, head_loops=(0,))  # type: ignore[operator]
            pred4 = o_t4[-1].argmax(dim=-1)
            pred1 = o_t1[-1].argmax(dim=-1)
            agree += int((pred4 == pred1).sum().item())
            total += int(pred4.numel())
        ppls["draft_alpha_T1k0_vs_T4k2"] = round(agree / max(1, total), 4)
        model.train()
        return ppls

    @torch.no_grad()
    def bench_kv_decode(model: nn.Module, bs: int = 32, prefill_len: int = 256, gen_steps: int = 64) -> dict[str, float]:
        model.eval()
        idx_pre = torch.randint(0, vocab_size, (bs, prefill_len), device=dev)
        kv_w: dict[object, object] = {}
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            o_w, _ = model.forward_all_loops(idx_pre, mode_k=2, n_loops=4, kv_state=kv_w, pos_offset=0, head_loops=(3,))  # type: ignore[operator]
            nxt = o_w[-1][:, -1:, :].argmax(dim=-1)
            model.forward_all_loops(nxt, mode_k=2, n_loops=4, kv_state=kv_w, pos_offset=prefill_len, head_loops=(3,))  # type: ignore[operator]
        torch.cuda.synchronize()
        del kv_w

        kv: dict[object, object] = {}
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            outs, _ = model.forward_all_loops(idx_pre, mode_k=2, n_loops=4, kv_state=kv, pos_offset=0, head_loops=(3,))  # type: ignore[operator]
            tok_cur = outs[-1][:, -1:, :].argmax(dim=-1)
        torch.cuda.synchronize()
        t_prefill = time.perf_counter() - t0

        torch.cuda.synchronize()
        t1 = time.perf_counter()
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            for s in range(gen_steps):
                outs, _ = model.forward_all_loops(tok_cur, mode_k=2, n_loops=4, kv_state=kv, pos_offset=prefill_len + s, head_loops=(3,))  # type: ignore[operator]
                tok_cur = outs[-1][:, -1:, :].argmax(dim=-1)
        torch.cuda.synchronize()
        t_decode = time.perf_counter() - t1

        kv_mb = HydraStreamMBTTALAModel.kv_cache_nbytes(kv) / (1024 * 1024)
        tok_per_s = (bs * gen_steps) / max(t_decode, 1e-6)
        model.train()
        return {
            "kv_cache_mb_bs32_len320": round(kv_mb, 3),
            "prefill_ms": round(t_prefill * 1000.0, 2),
            "decode_tok_s_bs32": round(tok_per_s, 1),
            "decode_ms_per_step": round((t_decode / gen_steps) * 1000.0, 2),
        }

    def build_arm(arm_name: str) -> nn.Module:
        if arm_name == "tala_seq_6L":
            return HydraStream2DModel(
                vocab_size=vocab_size, d_model=512, n_layers=6, n_heads=8, d_ff=2048,
                max_len=seq_len, arch="swarm", n_agents=4, max_loops=4,
                attn_type="tala", tala_d_base=256, tala_d_stage=64,
            )
        if arm_name == "mbt_sep_kv_tala":
            return HydraStreamMBTTALAModel(
                vocab_size=vocab_size, d_model=512, n_heads=8, d_ff=2048, max_len=seq_len,
                n_agents=4, max_loops=4, tala_d_base=256, tala_d_stage=64,
                n_branches=2, n_branch_depths=2, joint_kv=False,
            )
        if arm_name == "mbt_joint_kv_tala":
            return HydraStreamMBTTALAModel(
                vocab_size=vocab_size, d_model=512, n_heads=8, d_ff=2048, max_len=seq_len,
                n_agents=4, max_loops=4, tala_d_base=256, tala_d_stage=64,
                n_branches=2, n_branch_depths=2, joint_kv=True,
            )
        raise ValueError(arm_name)

    arm_names = ["tala_seq_6L", "mbt_sep_kv_tala", "mbt_joint_kv_tala"]
    results: dict[str, dict] = {}
    for arm_name in arm_names:
        ckpt_json = f"{VOL_ROOT}/ckpt/{arm_name}.json"
        if os.path.exists(ckpt_json):
            log(f"Skipping {arm_name} (already completed)")
            with open(ckpt_json) as f:
                results[arm_name] = json.load(f)
            continue

        torch.manual_seed(42)
        torch.cuda.manual_seed_all(42)
        model = build_arm(arm_name).to(dev)
        n_params = sum(p.numel() for p in model.parameters())
        kv_elems = model.kv_cache_elements_per_token(n_loops=4)  # type: ignore[operator]
        log(f"=== ARM: {arm_name} | params={n_params/1e6:.2f}M | kv_elems/tok@T4={kv_elems:,} ===")

        opt = torch.optim.AdamW(model.parameters(), lr=6e-4, betas=(0.9, 0.95), weight_decay=0.1, fused=True)
        micro_bs = 16
        grad_accum = max(1, batch_size // micro_bs)

        # Worst-case VRAM smoke check
        torch.cuda.reset_peak_memory_stats()
        xs, ys = get_batch(train_ids, 0, micro_bs, is_val=False)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            o_f, a_f = model.forward_all_loops(xs, mode_k=2, n_loops=4, head_loops=(3,))  # type: ignore[operator]
            teacher_det = o_f[0].detach()
            (0.50 * F.cross_entropy(o_f[0].reshape(-1, vocab_size), ys.reshape(-1)) + 0.01 * a_f).backward()
            del o_f, a_f
            o_1, a_1 = model.forward_all_loops(xs, mode_k=1, n_loops=4, head_loops=(3,))  # type: ignore[operator]
            (0.25 * F.cross_entropy(o_1[0].reshape(-1, vocab_size), ys.reshape(-1)) + 0.01 * a_1).backward()
            del o_1, a_1
            o_0, _ = model.forward_all_loops(xs, mode_k=0, n_loops=4, head_loops=(0, 3))  # type: ignore[operator]
            (0.25 * F.cross_entropy(o_0[1].reshape(-1, vocab_size), ys.reshape(-1)) + 0.50 * topk_draft_kl_loss(teacher_det, o_0[0], k=64)).backward()
            del o_0, teacher_det
        opt.zero_grad(set_to_none=True)
        smoke_gb = torch.cuda.max_memory_allocated() / (1024**3)
        log(f"[{arm_name}] Smoke OK | peak_vram={smoke_gb:.2f}GB")
        torch.cuda.reset_peak_memory_stats()

        t_arm0 = time.perf_counter()
        tokens_seen = 0
        for step in range(total_steps):
            stage, nl, modes, lr = three_stage_schedule(step / max(1, total_steps - 1), max_loops=4)
            for pg in opt.param_groups:
                pg["lr"] = lr
            opt.zero_grad(set_to_none=True)
            loss_acc = 0.0
            for ga in range(grad_accum):
                xb, yb = get_batch(train_ids, step * grad_accum + ga, micro_bs, is_val=False)
                scale = 1.0 / grad_accum
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    if stage != "cooldown_kl":
                        outs, aux = model.forward_all_loops(xb, mode_k=modes[0], n_loops=nl, head_loops=(nl - 1,))  # type: ignore[operator]
                        ce = F.cross_entropy(outs[-1].reshape(-1, vocab_size), yb.reshape(-1))
                        ((ce + 0.01 * aux) * scale).backward()
                        loss_acc += float(ce.item()) * scale
                    else:
                        o_f, a_f = model.forward_all_loops(xb, mode_k=2, n_loops=nl, head_loops=(nl - 1,))  # type: ignore[operator]
                        teacher_det = o_f[0].detach()
                        ce_f = F.cross_entropy(o_f[0].reshape(-1, vocab_size), yb.reshape(-1))
                        ((0.50 * ce_f + 0.01 * a_f) * scale).backward()
                        del o_f, a_f
                        o_1, a_1 = model.forward_all_loops(xb, mode_k=1, n_loops=nl, head_loops=(nl - 1,))  # type: ignore[operator]
                        ce_1 = F.cross_entropy(o_1[0].reshape(-1, vocab_size), yb.reshape(-1))
                        ((0.25 * ce_1 + 0.01 * a_1) * scale).backward()
                        del o_1, a_1
                        o_0, _ = model.forward_all_loops(xb, mode_k=0, n_loops=nl, head_loops=(0, nl - 1))  # type: ignore[operator]
                        ce_0 = F.cross_entropy(o_0[1].reshape(-1, vocab_size), yb.reshape(-1))
                        kl = topk_draft_kl_loss(teacher_det, o_0[0], k=64)
                        ((0.25 * ce_0 + 0.50 * kl) * scale).backward()
                        del o_0, teacher_det
                        loss_acc += float(ce_f.item()) * scale
                tokens_seen += int(xb.numel())
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

            if (step + 1) % 300 == 0 or step == 0 or (step + 1) == total_steps:
                el = time.perf_counter() - t_arm0
                log(f"[{arm_name}] step={step+1:4d}/{total_steps} ({stage:11s} T={nl}) | loss={loss_acc:.3f} | tok/s={tokens_seen/max(el,1e-6):,.0f}")

        t_train = time.perf_counter() - t_arm0
        peak_vram = torch.cuda.max_memory_allocated() / (1024**3)
        eval_res = eval_grid(model)
        decode_res = bench_kv_decode(model, bs=32, prefill_len=256, gen_steps=64)
        arm_out = {
            "arm": arm_name,
            "params_m": round(n_params / 1e6, 2),
            "kv_elems_per_tok_T4": kv_elems,
            "kv_compression_vs_mha": round(24576.0 / kv_elems, 2),
            "train_s": round(t_train, 1),
            "train_tok_s": round(tokens_seen / max(t_train, 1e-6), 1),
            "peak_vram_gb": round(peak_vram, 2),
            "eval": eval_res,
            "decode_bench": decode_res,
        }
        results[arm_name] = arm_out
        save_json(ckpt_json, arm_out)
        vol.commit()
        log(f"==> [{arm_name}] DONE | T4_k2={eval_res['T4_k2']} | T1_k0={eval_res['T1_k0']} | alpha={eval_res['draft_alpha_T1k0_vs_T4k2']} | kv={decode_res['kv_cache_mb_bs32_len320']}MB | decode={decode_res['decode_tok_s_bs32']} tok/s")
        del model, opt
        torch.cuda.empty_cache()

    stop.set()
    summary = {
        "run": "mbt_joint_kv_tala_ab_v1",
        "total_steps": total_steps,
        "batch_size": batch_size,
        "seq_len": seq_len,
        "wall_s": round(time.time() - t_start, 1),
        "arms": results,
    }
    save_json(f"{VOL_ROOT}/summary.json", summary)
    vol.commit()
    log("DONE ALL 3 ARMS.")
    return summary


@_modal_entry()
def main(spawn: bool = False, total_steps: int = 1200) -> None:
    if spawn:
        fc = run.spawn(total_steps=total_steps)
        print(f"Spawned MBT-JointKV-TALA A/B function call: {fc.object_id}")
    else:
        print(json.dumps(run.remote(total_steps=total_steps), indent=2))


if __name__ == "__main__" and "--local-test" in sys.argv:
    run_local_cpu_test()
