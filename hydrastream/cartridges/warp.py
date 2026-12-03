"""`HydraStream-Warp`: Pass 4 -> Pass 2 Depth-Compression Cartridge (`4.16 MB` `Attn`-only) + Entropy Early-Exit.

Empirical law: `Attn`-only (`4.16 MB`) matches `Attn+MLP` (`6.66 MB`) identically on Pass 4 -> Pass 2 compression
(`70.8%` P2-only @ `1.90x`, `75.0% = P4` +Gate @ `1.56x`, `77.3%` early exit) at 37.5% smaller footprint.
"""
from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from hydrastream.cartridges.base import SplitPassBus


class EarlyExitSignal(Exception):
    """Short-circuits remaining native loop passes immediately after Pass 2."""

    def __init__(self, logits_last: torch.Tensor) -> None:
        self.logits_last = logits_last


class HydraStreamWarp(SplitPassBus):
    """`HydraStream-Warp` (`Attn`-only): reads strictly Pass 0, writes Pass 1 (1-indexed Pass 2 = 96 layers)."""

    def __init__(self, d_model: int, write_attn_layers: list[int] | None = None, **kwargs: Any) -> None:
        super().__init__(
            d_model=d_model,
            write_attn_layers=write_attn_layers or [15, 23, 31, 39, 45],
            read_passes=(0,),
            write_passes=(1,),
            **kwargs,
        )


class WarpPhysicalWrapper:
    """Physical Pass-2 early-exit wrapper with optional entropy gate fallback to Pass 4 (`fallback_p4_bus`)."""

    def __init__(
        self,
        model: nn.Module,
        warp_bus: HydraStreamWarp | None,
        *,
        fallback_p4_bus: SplitPassBus | None = None,
        neg_entropy_tau: float = float("-inf"),
    ) -> None:
        self.model = model
        self.warp_bus = warp_bus
        self.fallback_p4_bus = fallback_p4_bus
        self.neg_entropy_tau = float(neg_entropy_tau)
        self._hooks: list[Any] = []
        self._pass_idx = 0
        self._attn_mask_2d: torch.Tensor | None = None
        self._z_warp: torch.Tensor | None = None
        self._z_warp_c: torch.Tensor | None = None
        self._p4_read_buf: dict[int, torch.Tensor] = {}
        self._z_p4: torch.Tensor | None = None
        self._z_p4_cache: dict[int, torch.Tensor] = {}
        self.stats = {"exited_p2": 0, "full_p4": 0}

    def __enter__(self) -> "WarpPhysicalWrapper":
        def _pre(_m, args, kwargs):
            self._pass_idx = 0
            self._z_warp = None
            self._z_warp_c = None
            self._p4_read_buf.clear()
            self._z_p4 = None
            self._z_p4_cache.clear()
            am = kwargs.get("attention_mask", None)
            self._attn_mask_2d = am if (isinstance(am, torch.Tensor) and am.ndim == 2) else None

        self._hooks.append(self.model.register_forward_pre_hook(_pre, with_kwargs=True))

        def _norm_hook(_m, _i, out):
            p = self._pass_idx
            h = out[0] if isinstance(out, tuple) else out
            kpm = None
            if self._attn_mask_2d is not None and self._attn_mask_2d.shape[1] == h.shape[1]:
                kpm = self._attn_mask_2d.to(h.device) > 0

            if p == 0:
                if self.warp_bus is not None:
                    self._z_warp = self.warp_bus.compute_z([h.detach()], key_padding_mask=kpm)
                    self._z_warp_c = self.warp_bus.pass_z_capped(self._z_warp, 0)
                if self.fallback_p4_bus is not None:
                    self._p4_read_buf[0] = h.detach()
            elif p == 1:
                logits_last = self.model.lm_head(h[:, -1:, :]).float()
                if self.warp_bus is not None and self._z_warp is not None:
                    zc = self.warp_bus.cap_z(self._z_warp)[:, -1:, :]
                    logits_last = logits_last + self.warp_bus.delta_logits(zc, self.model.lm_head)
                should_exit = False
                if self.neg_entropy_tau == float("-inf"):
                    should_exit = True
                elif math.isfinite(self.neg_entropy_tau):
                    logp = F.log_softmax(logits_last, dim=-1)
                    neg_ent = float((logp.exp() * logp).sum(dim=-1).min().item())
                    should_exit = neg_ent >= self.neg_entropy_tau
                if should_exit:
                    self.stats["exited_p2"] += 1
                    self._pass_idx += 1
                    raise EarlyExitSignal(logits_last[:, 0, :])
                self.stats["full_p4"] += 1
                if self.fallback_p4_bus is not None:
                    self._p4_read_buf[1] = h.detach()
                    self._z_p4 = self.fallback_p4_bus.compute_z(
                        [self._p4_read_buf[0], self._p4_read_buf[1]], key_padding_mask=kpm
                    )
                    self._z_p4_cache.clear()
            self._pass_idx += 1

        self._hooks.append(self.model.model.norm.register_forward_hook(_norm_hook))

        layers = self.model.model.layers
        write_layers = (
            self.warp_bus.write_attn_layers
            if self.warp_bus is not None
            else (self.fallback_p4_bus.write_attn_layers if self.fallback_p4_bus is not None else [])
        )
        for wi, li in enumerate(write_layers):
            def _mk(w_idx: int):
                def _ha(_m, _i, out):
                    h0 = out[0] if isinstance(out, tuple) else out
                    if self._pass_idx == 1 and self.warp_bus is not None and self._z_warp_c is not None:
                        d = self.warp_bus.attn_delta(w_idx, self._z_warp_c[:, -h0.shape[1]:, :], h0.dtype)
                        return ((h0 + d,) + out[1:]) if isinstance(out, tuple) else (h0 + d)
                    if self._pass_idx in (2, 3) and self.fallback_p4_bus is not None and self._z_p4 is not None:
                        slot = self._pass_idx - 2
                        if slot not in self._z_p4_cache:
                            self._z_p4_cache[slot] = self.fallback_p4_bus.pass_z_capped(self._z_p4, slot)
                        d = self.fallback_p4_bus.attn_delta(w_idx, self._z_p4_cache[slot][:, -h0.shape[1]:, :], h0.dtype)
                        return ((h0 + d,) + out[1:]) if isinstance(out, tuple) else (h0 + d)
                    return out
                return _ha
            self._hooks.append(layers[li].self_attn.register_forward_hook(_mk(wi)))

        lm_head = self.model.lm_head

        def _head_hook(_m, _i, out):
            if self._pass_idx >= 4 and self.fallback_p4_bus is not None and self._z_p4 is not None:
                zc = self.fallback_p4_bus.cap_z(self._z_p4)[:, -out.shape[1]:, :]
                return out + self.fallback_p4_bus.delta_logits(zc, lm_head).to(out.dtype)
            return out

        self._hooks.append(lm_head.register_forward_hook(_head_hook))
        return self

    def __exit__(self, *_a) -> None:
        for hk in self._hooks:
            hk.remove()
        self._hooks.clear()
