"""Fast CPU unit tests for `LifelongRFFSleep` & `MultiVolumeLifelongSleep` (P36c/P41b/P42/P44b)."""
from __future__ import annotations

import torch
import torch.nn.functional as F

from hydrastream.cartridges.lifelong_sleep import (
    LifelongRFFSleep,
    MultiVolumeLifelongSleep,
    quantize_2bit_group,
)


def test_quantize_2bit_group_shapes_and_cosine():
    torch.manual_seed(0)
    w = torch.randn(32, 130)
    deq, n_bytes = quantize_2bit_group(w, group_size=64)
    assert deq.shape == w.shape
    assert n_bytes < w.numel() * 2 / 3.0
    assert F.cosine_similarity(w.reshape(-1), deq.reshape(-1), dim=0).item() > 0.88


def test_single_volume_5night_replay_free_sleep_and_temporal_overwrite():
    torch.manual_seed(42)
    D, M, V = 64, 512, 256
    E_head = F.normalize(torch.randn(V, D), dim=-1) * 4.0
    E_norm = F.normalize(E_head, dim=-1)

    prose_sub = F.normalize(torch.randn(12, D), dim=-1)
    h_prose_fit = F.normalize(torch.randn(96, 12) @ prose_sub, dim=-1)
    h_prose_gate = F.normalize(torch.randn(48, 12) @ prose_sub, dim=-1)
    h_prose_ev = F.normalize(torch.randn(48, 12) @ prose_sub, dim=-1)
    h_prose_w = F.normalize(torch.randn(48, D), dim=-1)

    sleep = LifelongRFFSleep(D, M, gamma=2.5)
    sleep.fit_prose_nullspace(h_prose_fit)

    nights = []
    for n in range(5):
        ks = F.normalize(torch.randn(8, D), dim=-1)
        kq = F.normalize(ks + 0.04 * torch.randn_like(ks), dim=-1)
        hw = F.normalize(torch.randn(8, D), dim=-1)
        y = torch.randint(0, 16, (8,))
        sleep.sleep_night(ks, 6.0 * E_norm[y])
        nights.append((ks, kq, hw, y))

    sleep.compress_svd_2bit(rank=16)
    sleep.calibrate_gate(h_prose_gate)

    # Bit-exact unplugged check
    assert torch.equal(sleep.apply(h_prose_ev, h_prose_w, enabled=False), h_prose_w)

    # High retention across all 5 nights with zero replay
    accs = []
    for _, kq, hw, y in nights:
        out = sleep.apply(kq, hw, enabled=True, use_gate=True)
        accs.append(float(((out @ E_head.T).argmax(-1) == y).float().mean().item()))
    assert sum(accs) / len(accs) >= 0.85

    # Temporal overwrite ("Latest Wins") on Night 1
    ks1, kq1, hw1, y_old = nights[0]
    y_new = (y_old + 1) % 16
    sleep.sleep_night(ks1, 6.0 * E_norm[y_new], overwrite_boost=8.0)
    sleep.compress_svd_2bit(rank=16)
    pred = (sleep.apply(kq1, hw1, enabled=True, use_gate=True) @ E_head.T).argmax(-1)
    assert float((pred == y_new).float().mean().item()) >= 0.75
    assert float((pred == y_old).float().mean().item()) == 0.0


def test_multivolume_sealed_routing_and_save_load(tmp_path):
    torch.manual_seed(7)
    D, M, V = 64, 512, 256
    E_head = F.normalize(torch.randn(V, D), dim=-1) * 4.0
    E_norm = F.normalize(E_head, dim=-1)

    prose_sub = F.normalize(torch.randn(12, D), dim=-1)
    h_prose_fit = F.normalize(torch.randn(96, 12) @ prose_sub, dim=-1)
    h_prose_gate = F.normalize(torch.randn(48, 12) @ prose_sub, dim=-1)

    mv = MultiVolumeLifelongSleep(D, M, gamma=2.5)
    vol_tests = []
    for v_idx in range(3):
        s = LifelongRFFSleep(D, M, gamma=2.5)
        s.fit_prose_nullspace(h_prose_fit)
        if v_idx == 0:
            mv.set_prose_covariance(s.C_prose)
        vol_dir = F.normalize(torch.randn(1, D), dim=-1)
        ks = F.normalize(0.7 * vol_dir + 0.7 * F.normalize(torch.randn(10, D), dim=-1), dim=-1)
        kq = F.normalize(ks + 0.04 * torch.randn_like(ks), dim=-1)
        hw = F.normalize(torch.randn(10, D), dim=-1)
        y = torch.randint(0, 16, (10,))
        s.sleep_night(ks, 6.0 * E_norm[y])
        mv.add_sealed_volume(s.seal_volume(svd_rank=16, router_rank=32))
        vol_tests.append((kq, hw, y))

    mv.calibrate_global_gate(h_prose_gate)
    save_p = mv.save(tmp_path / "lifelong_mv.hstream")
    loaded = MultiVolumeLifelongSleep.load(save_p)

    for kq, hw, y in vol_tests:
        out = loaded.apply(kq, hw, enabled=True)
        acc = float(((out @ E_head.T).argmax(-1) == y).float().mean().item())
        assert acc >= 0.90
        assert torch.equal(loaded.apply(kq, hw, enabled=False), hw)
