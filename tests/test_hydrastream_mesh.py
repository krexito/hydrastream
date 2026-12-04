"""Unit tests for `HydraStream-2D-Mesh` (`hydrastream.core.hydrastream_mesh`)."""
from __future__ import annotations

import torch

from hydrastream.core.hydrastream_2d import HydraStream2DModel
from hydrastream.core.hydrastream_mesh import HydraStream2DMeshModel, sinkhorn_doubly_stochastic


def test_sinkhorn_doubly_stochastic() -> None:
    torch.manual_seed(0)
    logits = torch.randn(4, 4)
    mat = sinkhorn_doubly_stochastic(logits, n_iters=10)
    assert torch.allclose(mat.sum(dim=-1), torch.ones(4), atol=1e-4)
    assert torch.allclose(mat.sum(dim=-2), torch.ones(4), atol=1e-4)
    assert (mat >= 0).all()


def test_mesh_core_invariance_and_grad_flow() -> None:
    torch.manual_seed(1)
    model = HydraStream2DMeshModel(
        vocab_size=128, d_model=64, n_layers=2, n_heads=4, d_ff=256, max_len=32, n_buses=4, max_loops=2, attn_type="tala"
    )
    x = torch.randint(0, 128, (2, 12))

    # 1. Core invariance: mutating mesh bus weights must have 0.0 effect on mode_k=0
    model.eval()
    with torch.no_grad():
        out_before, _ = model.forward_all_loops(x, mode_k=0, n_loops=2)
        for blk in model.layers:
            blk.mlp.bus_down.normal_(std=0.5)
            blk.mlp.bus_mix_logits.normal_(std=1.0)
        out_after, _ = model.forward_all_loops(x, mode_k=0, n_loops=2)
    assert torch.equal(out_before[-1], out_after[-1]), "Core trunk must be strictly invariant to mesh bus weights!"

    # 2. Gradient flow into inter-bus Sinkhorn graph & feedback scales
    model.train()
    outs, aux = model.forward_all_loops(x, mode_k=2, n_loops=2)
    loss = outs[-1].pow(2).mean() + 0.01 * aux
    loss.backward()
    assert model.bus_readout_weights.grad is not None
    assert model.bus_readout_weights.grad.abs().sum().item() > 0.0
    assert model.layers[1].mlp.bus_mix_logits.grad is not None
    assert model.layers[1].mlp.bus_mix_logits.grad.abs().sum().item() > 0.0
    assert model.layers[1].mlp.bus_feedback_scale.grad is not None
    assert model.layers[1].mlp.bus_feedback_scale.grad.abs().sum().item() > 0.0


def test_mesh_tala_cached_decode_matches_full() -> None:
    torch.manual_seed(2)
    model = HydraStream2DMeshModel(
        vocab_size=64, d_model=64, n_layers=2, n_heads=4, d_ff=256, max_len=32, n_buses=4, max_loops=2, attn_type="tala"
    ).eval()
    with torch.no_grad():
        for blk in model.layers:
            blk.mlp.bus_down.normal_(std=0.05)

    x = torch.randint(0, 64, (2, 8))
    with torch.no_grad():
        full_outs, _ = model.forward_all_loops(x, mode_k=2, n_loops=2)

        kv_state: dict[object, object] = {}
        _, _ = model.forward_all_loops(x[:, :6], mode_k=2, n_loops=2, kv_state=kv_state, pos_offset=0)
        step7, _ = model.forward_all_loops(x[:, 6:7], mode_k=2, n_loops=2, kv_state=kv_state, pos_offset=6)
        step8, _ = model.forward_all_loops(x[:, 7:8], mode_k=2, n_loops=2, kv_state=kv_state, pos_offset=7)

    assert torch.allclose(step7[-1][:, 0], full_outs[-1][:, 6], atol=1e-4)
    assert torch.allclose(step8[-1][:, 0], full_outs[-1][:, 7], atol=1e-4)


def test_mesh_iso_params_vs_swarm() -> None:
    kwargs = dict(vocab_size=50257, d_model=512, n_layers=6, n_heads=8, d_ff=2048, max_len=512, max_loops=4, attn_type="tala")
    swarm = HydraStream2DModel(arch="swarm", n_agents=4, **kwargs)
    mesh = HydraStream2DMeshModel(n_buses=4, **kwargs)
    p_swarm = sum(p.numel() for p in swarm.parameters())
    p_mesh = sum(p.numel() for p in mesh.parameters())
    diff_pct = abs(p_mesh - p_swarm) / p_swarm * 100.0
    assert diff_pct < 0.05, f"Expected Iso-Params (<0.05% diff), got swarm={p_swarm:,} vs mesh={p_mesh:,} ({diff_pct:.3f}%)"
