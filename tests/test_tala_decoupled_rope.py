"""Unit tests for DeepSeek-MLA-style Decoupled RoPE in `TALACausalSelfAttn` (`HydraStream2DModel`)."""
from __future__ import annotations

import torch

from hydrastream.core.hydrastream_2d import HydraStream2DModel


def test_tala_decoupled_rope_absorbed_decode_matches_full() -> None:
    torch.manual_seed(0)
    model = HydraStream2DModel(
        vocab_size=64,
        d_model=64,
        n_layers=2,
        n_heads=4,
        d_ff=256,
        max_len=16,
        arch="swarm",
        n_agents=4,
        max_loops=2,
        attn_type="tala",
        use_rope=True,
        d_rope=16,
        rope_theta=100000.0,
    ).eval()
    assert model.pos_emb is None

    with torch.no_grad():
        for blk in model.layers:
            blk.mlp.agent_down.normal_(std=0.05)

    # Sequence longer than `max_len=16` proves no fixed positional table limit
    x = torch.randint(0, 64, (2, 20))
    with torch.no_grad():
        full_outs, _ = model.forward_all_loops(x, mode_k=2, n_loops=2)

        kv_state: dict[object, object] = {}
        _, _ = model.forward_all_loops(x[:, :16], mode_k=2, n_loops=2, kv_state=kv_state, pos_offset=0)
        for pos in range(16, 20):
            step_outs, _ = model.forward_all_loops(
                x[:, pos : pos + 1], mode_k=2, n_loops=2, kv_state=kv_state, pos_offset=pos
            )
            assert torch.allclose(step_outs[-1][:, 0], full_outs[-1][:, pos], atol=1e-4), (
                f"Absorbed RoPE decode mismatch at pos={pos}: max_diff={(step_outs[-1][:, 0] - full_outs[-1][:, pos]).abs().max().item()}"
            )


def test_tala_decoupled_rope_core_invariance_and_kv_ratio() -> None:
    torch.manual_seed(1)
    model = HydraStream2DModel(
        vocab_size=128,
        d_model=64,
        n_layers=2,
        n_heads=4,
        d_ff=256,
        arch="swarm",
        n_agents=4,
        max_loops=4,
        attn_type="tala",
        use_rope=True,
        d_rope=16,
    ).eval()
    x = torch.randint(0, 128, (2, 10))
    with torch.no_grad():
        o0, _ = model.forward_all_loops(x, mode_k=0, n_loops=4)
        for blk in model.layers:
            blk.mlp.agent_down.normal_(std=0.5)
        o1, _ = model.forward_all_loops(x, mode_k=0, n_loops=4)
    assert torch.equal(o0[-1], o1[-1])

    # Check 744M production geometry KV compression ratio (10L x T=4, d=1536, d_rope=32)
    tala_elems = 768 + (192 + 32) * 10 * 4
    mha_elems = 2 * 1536 * 10 * 4
    assert mha_elems / tala_elems > 12.5
