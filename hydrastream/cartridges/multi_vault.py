"""`Multi-Vault Composition`: Attach `N` independent `HydraStreamVault` cartridges simultaneously with a Soft Token Router."""
from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn

from hydrastream.cartridges.vault import HydraStreamVault
from hydrastream.routers.token_router import TokenVaultGate


class MultiVaultWrapper:
    """Simultaneously attaches `N` independent `HydraStreamVault` cartridges with fixed weights or a `TokenVaultGate`.

    Note: Empirically, `hard_top1=False` (Soft 3-Class softmax) beats `hard_top1=True` (`45.8% = Oracle` vs `29.2%`,
    `4w/0l`) because zeroing prefix tokens disrupts Pass-2..3 attention propagation.
    """

    def __init__(
        self,
        model: nn.Module,
        vaults: list[HydraStreamVault],
        *,
        fixed_weights: tuple[float, ...] | None = None,
        token_gate: TokenVaultGate | None = None,
        hard_top1: bool = False,
    ) -> None:
        assert len(vaults) >= 1
        self.model = model
        self.vaults = vaults
        self.fixed_weights = fixed_weights if fixed_weights is not None else tuple(1.0 for _ in vaults)
        self.token_gate = token_gate
        self.hard_top1 = bool(hard_top1)
        self._hooks: list[Any] = []
        self._pass_idx = 0
        self._attn_mask_2d: torch.Tensor | None = None
        self._read_buf: dict[int, torch.Tensor] = {}
        self._z_raws: list[torch.Tensor | None] = [None] * len(vaults)
        self._z_pass_caches: list[dict[int, torch.Tensor]] = [{} for _ in vaults]
        self._weights_btv: torch.Tensor | None = None

    def __enter__(self) -> "MultiVaultWrapper":
        v0 = self.vaults[0]
        write_pass_to_slot = {p: i for i, p in enumerate(v0.write_passes)}
        write_layer_to_idx = {l: i for i, l in enumerate(v0.write_attn_layers)}

        def _pre(_m, args, kwargs):
            self._pass_idx = 0
            self._read_buf.clear()
            self._z_raws = [None] * len(self.vaults)
            self._z_pass_caches = [{} for _ in self.vaults]
            self._weights_btv = None
            am = kwargs.get("attention_mask", None)
            self._attn_mask_2d = am if (isinstance(am, torch.Tensor) and am.ndim == 2) else None

        self._hooks.append(self.model.register_forward_pre_hook(_pre, with_kwargs=True))

        def _norm_hook(_m, _i, out):
            p = self._pass_idx
            h = out[0] if isinstance(out, tuple) else out
            if p in v0.read_passes:
                self._read_buf[p] = h.detach()
                if p == max(v0.read_passes):
                    hs = [self._read_buf[rp] for rp in v0.read_passes]
                    kpm = None
                    if self._attn_mask_2d is not None and self._attn_mask_2d.shape[1] == h.shape[1]:
                        kpm = self._attn_mask_2d.to(h.device) > 0
                    for vi, v in enumerate(self.vaults):
                        self._z_raws[vi] = v.compute_z(hs, key_padding_mask=kpm)
                    if self.token_gate is not None:
                        self._weights_btv = self.token_gate(h.detach(), hard_top1=self.hard_top1)
            self._pass_idx += 1

        self._hooks.append(self.model.model.norm.register_forward_hook(_norm_hook))

        def _get_w(vi: int, seq_len: int, device: torch.device) -> torch.Tensor | float:
            if self._weights_btv is not None:
                return self._weights_btv[:, -seq_len:, vi : vi + 1].to(device)
            return float(self.fixed_weights[vi])

        layers = self.model.model.layers
        for li, wi in write_layer_to_idx.items():
            def _mk_hook(w_idx: int, is_mlp: bool):
                def _h(_m, _i, out):
                    if self._z_raws[0] is None:
                        return out
                    slot = write_pass_to_slot.get(self._pass_idx, None)
                    if slot is None:
                        return out
                    h0 = out[0] if isinstance(out, tuple) else out
                    total_d = None
                    for vi, v in enumerate(self.vaults):
                        zr = self._z_raws[vi]
                        if zr is None:
                            continue
                        if slot not in self._z_pass_caches[vi]:
                            self._z_pass_caches[vi][slot] = v.pass_z_capped(zr, slot)
                        zc = self._z_pass_caches[vi][slot][:, -h0.shape[1]:, :]
                        w = _get_w(vi, h0.shape[1], h0.device)
                        d = v.mlp_delta(w_idx, zc, h0.dtype) if is_mlp else v.attn_delta(w_idx, zc, h0.dtype)
                        d = (d * w.to(h0.dtype)) if isinstance(w, torch.Tensor) else (d * w)
                        total_d = d if total_d is None else (total_d + d)
                    if total_d is None:
                        return out
                    return ((h0 + total_d,) + out[1:]) if isinstance(out, tuple) else (h0 + total_d)
                return _h

            self._hooks.append(layers[li].self_attn.register_forward_hook(_mk_hook(wi, False)))
            self._hooks.append(layers[li].mlp.register_forward_hook(_mk_hook(wi, True)))

        lm_head = self.model.lm_head

        def _head_hook(_m, _i, out):
            if self._z_raws[0] is None:
                return out
            total_dl = None
            for vi, v in enumerate(self.vaults):
                zr = self._z_raws[vi]
                if zr is None:
                    continue
                zc = v.cap_z(zr)[:, -out.shape[1]:, :]
                w = _get_w(vi, out.shape[1], out.device)
                dl = v.delta_logits(zc, lm_head).to(out.dtype)
                dl = (dl * w.to(out.dtype)) if isinstance(w, torch.Tensor) else (dl * w)
                total_dl = dl if total_dl is None else (total_dl + dl)
            return out if total_dl is None else (out + total_dl)

        self._hooks.append(lm_head.register_forward_hook(_head_hook))
        return self

    def __exit__(self, *exc) -> None:
        for h in self._hooks:
            h.remove()
        self._hooks.clear()
        self._read_buf.clear()
