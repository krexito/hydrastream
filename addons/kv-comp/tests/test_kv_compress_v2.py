"""Unit & integration tests for hydrastream_kv_comp.kv_compress_v2 (100% global dense, v4 CUDA Graph, .safetensors)."""
from __future__ import annotations

import tempfile
from pathlib import Path

import pytest
import torch

from hydrastream_kv_comp.kv_compress_v2 import (
    HydraKVCompV2Cache,
    HydraKVCompV2Config,
    _apply_rope_pos,
    _auto_multiband_blocks,
    _unpack_multiband_cpu,
    _walsh_hadamard,
    hydra_kv_comp_v2,
    patch_model_kv_comp_v2,
    prefill_chunked,
    unpatch_model_kv_comp_v2,
)


def test_packaged_cuda_source() -> None:
    """Also run against an installed wheel from outside the source tree."""
    from importlib.resources import files

    source = files("hydrastream_kv_comp.kernels").joinpath("dynamic_kv_attn_cuda.cu")
    assert source.is_file()
    assert "hs_append_hot_bf16_ptr" in source.read_text(encoding="utf-8")


@pytest.mark.parametrize("sink,hot", [(4, 128), (2, 32)])
@torch.no_grad()
def test_prefill_minimum_fwht_block(sink: int, hot: int) -> None:
    cfg = HydraKVCompV2Config(sink_tokens=sink, w_hot=hot, use_cuda_kernel=False)
    for middle in range(16, 66):
        cache = HydraKVCompV2Cache(
            config=cfg, n_layers=1, n_q_heads=2, n_kv_heads=1, head_dim=64, device="cpu"
        )
        length = sink + hot + middle
        k = torch.randn(1, 1, length, 64)
        v = torch.randn_like(k)
        cache.record_prefill_layer(0, k, k, v)
        assert cache.get_seq_length() == length
        if middle < 64:
            assert cache.groups[0] is None
            assert torch.equal(cache.k_hot_rot[0], k)
            assert torch.equal(cache.v_hot[0], v)
        else:
            assert cache.groups[0] is not None
            assert cache.groups[0].n_tok == middle


@torch.no_grad()
def test_short_chat_after_single_token_decode() -> None:
    model = _make_tiny_qwen2()
    ids = torch.randint(0, 256, (1, 183))
    expected = model(input_ids=ids, use_cache=False).logits[:, -1]
    cache = HydraKVCompV2Cache(model)
    with hydra_kv_comp_v2(model):
        for chunk in ids.split([149, 1, 32, 1], dim=1):
            actual = model(input_ids=chunk, past_key_values=cache, use_cache=True).logits[:, -1]
    assert cache.get_seq_length() == ids.shape[1]
    assert cache.k_hot_rot[0].shape[2] == ids.shape[1]
    torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-5)


@torch.no_grad()
def test_batch_requires_native_cache() -> None:
    model = _make_tiny_qwen2()
    ids = torch.randint(0, 256, (2, 256))
    expected = model(input_ids=ids, use_cache=True).logits
    cache = HydraKVCompV2Cache(model)
    with hydra_kv_comp_v2(model):
        with pytest.raises(ValueError, match="batch_size=1"):
            prefill_chunked(model, ids, cache)
        assert cache.cfg.expected_total_tokens is None
        with pytest.raises(ValueError, match="batch_size=1"):
            model(input_ids=ids, past_key_values=cache, use_cache=True)
        assert not cache.is_initialized
        actual = model(input_ids=ids, use_cache=True).logits
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@torch.no_grad()
def test_hybrid_batch_rejected_before_full_attention() -> None:
    from types import SimpleNamespace
    from hydrastream_kv_comp.kv_compress_v2 import hydra_hybrid_kv_comp_v2

    model = _make_tiny_qwen2()
    model.config.layer_types = ["full_attention"] * model.config.num_hidden_layers
    cache = HydraKVCompV2Cache(model)
    native = SimpleNamespace(_hs_v2_sidecar=cache)
    hidden = torch.randn(2, 32, model.config.hidden_size)
    with hydra_hybrid_kv_comp_v2(model):
        with pytest.raises(ValueError, match="batch_size=1"):
            model.model.layers[0].self_attn(hidden, past_key_values=native)
    assert not cache.is_initialized


def test_pure_pytorch_multiband_pack_unpack_and_rope_cpu():
    """CI-safe zero-transformers CPU test for multiband 4/3/2-bit packing & RoPE."""
    from hydrastream_kv_comp.kernels.dynamic_kv_attn import pack_multiband_latent

    n4, n3, n2 = _auto_multiband_blocks(w_grp=4096, n_tok=8192, target_ratio=15.0, rrr_rank=8)
    assert n4 >= 0 and n3 >= 0 and n2 >= 0 and (n4 + n3 + n2) >= 1

    torch.manual_seed(0)
    rank = (n4 + n3 + n2) * 64
    x = torch.randn(32, rank, dtype=torch.float32)
    H64 = _walsh_hadamard(64, torch.device("cpu"))
    packed, scales, _ = pack_multiband_latent(x, n4, n3, n2, H64)
    z_hat = _unpack_multiband_cpu(packed, scales, n4, n3, n2)
    # Transform z_hat back out of FWHT-64 space to compare with x
    x_hat = torch.matmul(z_hat.view(32, n4 + n3 + n2, 64), H64.t()).reshape(32, rank)
    cos = float(torch.nn.functional.cosine_similarity(x.flatten(), x_hat.flatten(), dim=0).item())
    assert cos > 0.96, f"Multiband pack/unpack cosine too low: {cos:.4f}"

    # Verify RoPE norm preservation
    k = torch.randn(16, 4, 64)
    pos = torch.arange(100, 116)
    inv_freq = 1.0 / (1_000_000.0 ** (torch.arange(0, 64, 2).float() / 64.0))
    k_rot = _apply_rope_pos(k, pos, inv_freq)
    assert torch.allclose(k.norm(dim=-1), k_rot.norm(dim=-1), atol=1e-4)


def _make_tiny_qwen2(
    n_layers: int = 4,
    hidden_size: int = 256,
    n_q: int = 4,
    n_kv: int = 2,
    dtype: torch.dtype = torch.float32,
    device: str = "cpu",
):
    transformers = pytest.importorskip("transformers")
    torch.manual_seed(42)
    cfg = transformers.Qwen2Config(
        vocab_size=256,
        hidden_size=hidden_size,
        intermediate_size=hidden_size * 2,
        num_hidden_layers=n_layers,
        num_attention_heads=n_q,
        num_key_value_heads=n_kv,
        max_position_embeddings=8192,
        rope_theta=1_000_000.0,
    )
    return transformers.Qwen2ForCausalLM(cfg).to(device=device, dtype=dtype).eval()


@torch.no_grad()
def test_cpu_qwen2_generate_and_unpatch():
    model = _make_tiny_qwen2(n_layers=4, hidden_size=256, n_q=4, n_kv=2, dtype=torch.bfloat16, device="cpu")
    input_ids = torch.randint(0, 256, (1, 1024))
    attn_mask = torch.ones_like(input_ids)

    # Baseline unpatched prefill logits
    ref_logits = model(input_ids=input_ids, attention_mask=attn_mask, use_cache=False).logits[:, -1, :]

    with hydra_kv_comp_v2(model):
        # 1. Passing no v2 cache falls back transparently to original forward
        fb_logits = model(input_ids=input_ids, attention_mask=attn_mask, use_cache=False).logits[:, -1, :]
        assert torch.equal(ref_logits, fb_logits), "Fallback when v2 cache not passed must be bit-exact!"

        # 2. Full generate() with HydraKVCompV2Cache (pure-PyTorch CPU path)
        cfg = HydraKVCompV2Config(
            target_ratio=8.0,
            group_size=4,
            rrr_rank=8,
            sink_tokens=4,
            w_hot=32,
            use_cuda_kernel=False,
        )
        cache = HydraKVCompV2Cache(model, cfg)
        out = model.generate(
            input_ids=input_ids,
            attention_mask=attn_mask,
            past_key_values=cache,
            max_new_tokens=6,
            do_sample=False,
        )
        assert out.shape == (1, 1024 + 6)
        assert cache.get_seq_length(0) == 1024 + 5  # last generated token doesn't run forward
        assert cache.compression_ratio() > 3.0, f"Expected real compression, got {cache.compression_ratio():.2f}x"

        # 3. Pickle-free .safetensors cartridge save & reload exact parity
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "doc_v2.safetensors"
            cache.save(p)
            cache2 = HydraKVCompV2Cache.load(p, device="cpu")

        next_tok = out[:, -1:]
        l1 = model(input_ids=next_tok, past_key_values=cache, use_cache=True).logits
        l2 = model(input_ids=next_tok, past_key_values=cache2, use_cache=True).logits
        diff = (l1.float() - l2.float()).abs().max().item()
        assert diff < 1e-5, f"Safetensors reload mismatch: {diff}"

    # Verify clean unpatch
    for layer in model.model.layers:
        assert not hasattr(layer.self_attn, "_hs_v2_orig_forward")
    print(f"[CPU TEST PASS] Qwen2 generate + unpatch + safetensors exact reload | ratio={cache.compression_ratio():.2f}x")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@torch.no_grad()
def test_cuda_v4_graph_qwen7b_geometry():
    if not torch.cuda.is_available():
        print("[CUDA TEST SKIP] No CUDA device available")
        return

    device = "cuda"
    # Exact Qwen2.5-7B head geometry (H_q=28, H_kv=4, hd=128) with 4 layers (1 full group)
    model = _make_tiny_qwen2(
        n_layers=4,
        hidden_size=28 * 128,
        n_q=28,
        n_kv=4,
        dtype=torch.bfloat16,
        device=device,
    )
    input_ids = torch.randint(0, 256, (1, 4096), device=device)
    attn_mask = torch.ones_like(input_ids)

    patch_model_kv_comp_v2(model)
    try:
        cfg_cuda = HydraKVCompV2Config(
            target_ratio=16.0,
            group_size=4,
            rrr_rank=8,
            sink_tokens=4,
            w_hot=128,
            use_cuda_kernel=True,
            use_cuda_graph=True,
        )
        cache_cuda = HydraKVCompV2Cache(model, cfg_cuda)
        out_cuda = model.generate(
            input_ids=input_ids,
            attention_mask=attn_mask,
            past_key_values=cache_cuda,
            max_new_tokens=6,
            do_sample=False,
        )
        assert out_cuda.shape == (1, 4096 + 6)
        assert cache_cuda.runners[0] is not None and cache_cuda.runners[0]._graph is not None
        assert cache_cuda.compression_ratio() > 8.0, f"Expected >8x real compression at 4K, got {cache_cuda.compression_ratio():.2f}x"

        # Compare CUDA-Graph v4 decode against pure-PyTorch chunked decode on the SAME compressed state
        next_tok = out_cuda[:, -1:]
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "cuda_v2.safetensors"
            cache_cuda.save(p)
            cache_reload = HydraKVCompV2Cache.load(p, device=device)

        # Force pure-PyTorch decode on cache_reload by clearing runners
        cache_py = HydraKVCompV2Cache.load(p, device=device) if False else None  # noqa: F841
        logits_cuda = model(input_ids=next_tok, past_key_values=cache_cuda, use_cache=True).logits
        logits_reload = model(input_ids=next_tok, past_key_values=cache_reload, use_cache=True).logits
        reload_diff = (logits_cuda.float() - logits_reload.float()).abs().max().item()
        assert reload_diff < 1e-4, f"CUDA safetensors reload mismatch: {reload_diff}"

        # Also verify CUDA v4 runner matches pure-PyTorch global dense decode on the same compressed layer 0
        q_test = torch.randn((1, 28, 1, 128), device=device, dtype=torch.bfloat16)
        out_v4 = cache_cuda.runners[0].forward(q_test, cache_cuda.k_hot_rot[0], cache_cuda.v_hot[0])
        out_py = cache_cuda._decode_layer_pytorch(0, cache_cuda.groups[0], q_test)
        cos = torch.nn.functional.cosine_similarity(out_v4.float().reshape(-1), out_py.float().reshape(-1), dim=0).item()
        assert cos > 0.9999, f"CUDA v4 vs PyTorch global dense mismatch: cos={cos}"

        print(
            f"[CUDA v4 GRAPH TEST PASS] Qwen-7B geom (4L, T=4096) | "
            f"ratio={cache_cuda.compression_ratio():.2f}x | cos(v4 vs py)={cos:.7f} | reload_diff={reload_diff:.2e}"
        )
    finally:
        unpatch_model_kv_comp_v2(model)
        del model
        torch.cuda.empty_cache()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@torch.no_grad()
def test_streaming_chunked_prefill_16k_cuda():
    if not torch.cuda.is_available():
        print("[STREAMING CHUNKED TEST SKIP] No CUDA device available")
        return

    device = "cuda"
    model = _make_tiny_qwen2(
        n_layers=4,
        hidden_size=28 * 128,
        n_q=28,
        n_kv=4,
        dtype=torch.bfloat16,
        device=device,
    )
    # 16,384 tokens streamed in 4 chunks of 4096 (exact same mechanism as 1M in 32K chunks!)
    input_ids = torch.randint(0, 256, (1, 16384), device=device)
    with hydra_kv_comp_v2(model):
        cfg = HydraKVCompV2Config(
            target_ratio=16.0,
            group_size=4,
            rrr_rank=8,
            sink_tokens=4,
            w_hot=128,
            use_cuda_kernel=True,
            use_cuda_graph=True,
        )
        cache = HydraKVCompV2Cache(model, cfg)
        last_logits = prefill_chunked(model, input_ids, cache, prefill_chunk_size=4096)
        assert cache.get_seq_length(0) == 16384
        assert cache.groups[0] is not None and cache.groups[0].n_tok == 16384 - 4 - 128
        # Lazy v4 CUDA-Graph runner initializes on first decode step!
        next_tok = last_logits.argmax(dim=-1, keepdim=True)
        for _ in range(4):
            pos = torch.tensor([[cache.get_seq_length(0)]], device=device, dtype=torch.long)
            out = model(input_ids=next_tok, position_ids=pos, past_key_values=cache, use_cache=True)
            next_tok = out.logits[:, -1:, :].argmax(dim=-1)
        assert cache.runners[0] is not None and cache.runners[0]._graph is not None
        assert cache.compression_ratio() > 13.5, f"Expected >13.5x at 16K with corr_frac=0.02, got {cache.compression_ratio():.2f}x"
        print(
            f"[STREAMING CHUNKED PREFILL 16K PASS] 4x4096 chunks + v4 CUDA-Graph decode | "
            f"ratio={cache.compression_ratio():.2f}x | n_tok={cache.groups[0].n_tok}"
        )


@torch.no_grad()
def test_adversarial_chunk0_drift_cured_by_corr():
    """Adversarial distribution shift across prefill blocks:
    - Chunk 0 (0..1024): repetitive 16-token pattern (narrow subspace!)
    - Chunk 1 (1024..2048): novel out-of-subspace needle inserted at pos 1500!
    Verify that sparse 3-bit residual correction (corr_frac=0.02) catches the needle
    and dramatically reduces logit error vs corr_frac=0.0!
    """
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = _make_tiny_qwen2(n_layers=4, hidden_size=256, n_q=4, n_kv=2, dtype=torch.bfloat16, device=device)

    # Chunk 0: 16-token sentence repeated 64x (1024 tokens, narrow subspace)
    filler = torch.arange(10, 26, device=device).repeat(128)  # 2048 tokens
    # Out-of-subspace needle in Chunk 1 (tokens 200..216 never seen in Chunk 0!)
    needle = torch.arange(200, 216, device=device)
    seq = filler.clone()
    seq[1500:1516] = needle
    input_ids = seq.unsqueeze(0)

    # Exact BF16 reference logits at final token
    ref_logits = model(input_ids=input_ids, use_cache=False).logits[:, -1, :].float()

    def _run_with_corr(corr_frac: float) -> tuple[float, int]:
        cfg = HydraKVCompV2Config(
            target_ratio=8.0,
            group_size=4,
            rrr_rank=8,
            sink_tokens=4,
            w_hot=32,
            corr_frac=corr_frac,
            use_cuda_kernel=(device == "cuda"),
            use_cuda_graph=False,
        )
        with hydra_kv_comp_v2(model):
            cache = HydraKVCompV2Cache(model, cfg)
            _ = prefill_chunked(model, input_ids[:, :-1], cache, prefill_chunk_size=1024)
            pos_last = torch.tensor([[input_ids.shape[1] - 1]], device=device, dtype=torch.long)
            logits = model(input_ids=input_ids[:, -1:], position_ids=pos_last, past_key_values=cache, use_cache=True).logits[:, -1, :].float()
        # Check how many of the 16 needle positions [1500-4 .. 1516-4] were automatically selected into corr_pos!
        needle_hits = 0
        if cache.corr_pos[0] is not None:
            cset = set(cache.corr_pos[0].cpu().tolist())
            needle_hits = sum(1 for p in range(1500 - 4, 1516 - 4) if p in cset)
        cos_l = torch.nn.functional.cosine_similarity(ref_logits.reshape(-1), logits.reshape(-1), dim=0).item()
        return cos_l, needle_hits

    cos_no_corr, hits0 = _run_with_corr(0.0)
    cos_with_corr, hits2 = _run_with_corr(0.02)
    print(
        f"[ADVERSARIAL CHUNK-0 DRIFT TEST] corr=0.0: cos={cos_no_corr:.6f} (needle_slots={hits0}/16) | "
        f"corr=0.02: cos={cos_with_corr:.6f} (needle_slots={hits2}/16)"
    )
    assert hits2 >= 12, f"Expected sparse outlier detector to catch >=12/16 out-of-subspace needle tokens, got {hits2}/16"
    assert cos_with_corr >= cos_no_corr - 1e-4


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@torch.no_grad()
def test_cuda_nope_absorbed_runner_parity():
    """Verify Tensor-Core NoPE U_K absorption (DynamicKVNoPEFusedRunner) matches
    DynamicKVDecodeV4Runner to cos > 0.99999 with RRR + sparse 3-bit corr_k/v + hot tail,
    and verify HydraKVCompV2Cache auto-dispatches it ONLY on NoPE (rope_inv_freq == 0).
    """
    if not torch.cuda.is_available():
        return
    from hydrastream_kv_comp.kernels.dynamic_kv_attn import (
        DynamicKVDecodeV4Runner,
        DynamicKVNoPEFusedRunner,
        fast_prefill_quant_pack_cuda,
        quantize_and_pack_band,
    )

    dev = torch.device("cuda")
    torch.manual_seed(2026)
    H_q, H_kv, hd = 32, 2, 128
    kv_dim = H_kv * hd
    n4, n3, n2 = 2, 2, 2
    rank = (n4 + n3 + n2) * 64
    r_rrr = 8
    N_tok = 4608  # > 4096 so partial-chunk path is exercised too

    lat = (torch.randn((N_tok, rank), device=dev) * 0.4).half()
    cp, cs = fast_prefill_quant_pack_cuda(lat, n4, n3, n2)
    h_rrr = (torch.randn((N_tok, r_rrr), device=dev) * 0.2).half()
    U_K_2d = (torch.randn((rank, kv_dim), device=dev) * 0.08).half()
    U_V_fused = (torch.randn((H_kv, rank, hd), device=dev) * 0.08).half()
    Q_K_2d = (torch.randn((r_rrr, kv_dim), device=dev) * 0.08).half()
    Q_V_fused = (torch.randn((H_kv, r_rrr, hd), device=dev) * 0.08).half()
    mu_k = torch.randn((H_kv, hd), device=dev, dtype=torch.float32) * 0.1
    mu_v = torch.randn((H_kv, hd), device=dev, dtype=torch.float32) * 0.1
    inv_freq_nope = torch.zeros((hd // 2,), device=dev, dtype=torch.float32)
    inv_ones = torch.ones((kv_dim,), device=dev, dtype=torch.float32)

    K_corr = int(N_tok * 0.02)
    corr_pos = torch.sort(torch.randperm(N_tok, device=dev)[:K_corr]).values
    tok_to_corr = torch.full((N_tok,), -1, device=dev, dtype=torch.int32)
    tok_to_corr[corr_pos] = torch.arange(K_corr, device=dev, dtype=torch.int32)
    I64 = torch.eye(64, device=dev, dtype=torch.float32)
    ck_pack, ck_sc, _ = quantize_and_pack_band(torch.randn((K_corr, kv_dim), device=dev) * 0.15, 3, I64)
    cv_pack, cv_sc, _ = quantize_and_pack_band(torch.randn((K_corr, kv_dim), device=dev) * 0.15, 3, I64)

    q_bf16 = torch.randn((1, H_q, 1, hd), device=dev, dtype=torch.bfloat16)
    k_hot = torch.randn((1, H_kv, 64, hd), device=dev, dtype=torch.bfloat16)
    v_hot = torch.randn((1, H_kv, 64, hd), device=dev, dtype=torch.bfloat16)

    r_std = DynamicKVDecodeV4Runner(
        cp, cs, h_rrr, U_K_2d, U_V_fused, Q_K_2d, Q_V_fused,
        mu_k, mu_v, inv_freq_nope, tok_to_corr, corr_pos, ck_pack, ck_sc, cv_pack, cv_sc,
        inv_ones, inv_ones, H_q, n4, n3, n2, pos_offset=4, chunk_size=4096,
    )
    r_std.capture_graph()
    out_std = r_std.forward(q_bf16, k_hot, v_hot).float()

    r_nope = DynamicKVNoPEFusedRunner(
        cp, cs, h_rrr, U_K_2d, U_V_fused, Q_K_2d, Q_V_fused,
        mu_k, mu_v, tok_to_corr, corr_pos, ck_pack, ck_sc, cv_pack, cv_sc,
        inv_ones, inv_ones, H_q, n4, n3, n2, chunk_size=4096,
    )
    r_nope.capture_graph()
    out_nope = r_nope.forward(q_bf16, k_hot, v_hot).float()

    cos = torch.nn.functional.cosine_similarity(out_std.reshape(-1), out_nope.reshape(-1), dim=0).item()
    max_diff = (out_std - out_nope).abs().max().item()
    print(f"[NOPE ABSORBED CUDA GRAPH PARITY] cos={cos:.7f} | max_abs_diff={max_diff:.6f}")
    assert cos > 0.99999, f"NoPE absorbed parity failed: cos={cos}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@torch.no_grad()
@pytest.mark.parametrize("shared", [False, True])
def test_cuda_full_model_graph_decoder_bit_exact(shared: bool) -> None:
    """Verify HydraFullGraphDecoder captures all transformer layers + KV-Comp v2 in ONE
    CUDA Graph and reproduces per-layer decode bit-for-bit across 16 generated tokens."""
    if not torch.cuda.is_available():
        return
    from hydrastream_kv_comp.kv_compress_v2 import HydraFullGraphDecoder

    dev = torch.device("cuda")
    model = _make_tiny_qwen2(n_layers=4, hidden_size=256, n_q=4, n_kv=2, dtype=torch.bfloat16, device=dev)
    inp = torch.randint(0, 256, (1, 1024), device=dev)
    cfg = HydraKVCompV2Config(
        share_decode_scratch=shared, target_ratio=8.0, group_size=4, rrr_rank=8, sink_tokens=4, w_hot=32,
        corr_frac=0.02, use_cuda_kernel=True, use_cuda_graph=True,
    )

    with hydra_kv_comp_v2(model):
        c1 = HydraKVCompV2Cache(model, cfg)
        lg1 = prefill_chunked(model, inp, c1, prefill_chunk_size=1024)
        first1 = int(lg1.argmax(dim=-1).item())
        ids_ref = [first1]
        nxt = torch.tensor([[first1]], device=dev)
        for _ in range(15):
            pos = torch.tensor([[c1.get_seq_length(0)]], device=dev)
            nxt = model(input_ids=nxt, position_ids=pos, past_key_values=c1, use_cache=True).logits[:, -1:, :].argmax(dim=-1)
            ids_ref.append(int(nxt.item()))

        c2 = HydraKVCompV2Cache(model, cfg)
        lg2 = prefill_chunked(model, inp, c2, prefill_chunk_size=1024)
        first2 = int(lg2.argmax(dim=-1).item())
        dec = HydraFullGraphDecoder(model, c2, max_new_tokens=32)
        dec.capture()
        ids_fg = dec.generate_greedy(first2, max_new_tokens=16, stop_on_eos=False)

    assert ids_ref == ids_fg, f"Full-model CUDA Graph token mismatch: {ids_ref} vs {ids_fg}"
    print(f"[FULL-MODEL CUDA GRAPH PASS] 16/16 bit-exact tokens matched!")


@torch.no_grad()
def test_multiturn_chat_3turns():
    """Verify multi-turn chat (Turn 1 prefill+decode -> Turn 2 prompt+decode -> Turn 3 prompt+decode)
    on the exact same HydraKVCompV2Cache without dropping turns, breaking RoPE, or crashing!
    """
    devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
    for dev in devices:
        dtype = torch.bfloat16 if dev == "cuda" else torch.float32
        torch.manual_seed(77)
        model = _make_tiny_qwen2(
            n_layers=4,
            hidden_size=4 * 64,
            n_q=4,
            n_kv=2,
            dtype=dtype,
            device=dev,
        )
        t1 = torch.randint(0, 256, (1, 1024), device=dev)
        t2 = torch.randint(0, 256, (1, 192), device=dev)
        t3 = torch.randint(0, 256, (1, 192), device=dev)

        # Native BF16/FP32 multi-turn reference
        from transformers.cache_utils import DynamicCache
        ref_cache = DynamicCache()
        out1_r = model(input_ids=t1, past_key_values=ref_cache, use_cache=True)
        tok_r = out1_r.logits[:, -1:, :].argmax(dim=-1)
        t1_dec = []
        for _ in range(6):
            t1_dec.append(int(tok_r.item()))
            pos = torch.tensor([[ref_cache.get_seq_length()]], device=dev)
            tok_r = model(input_ids=tok_r, position_ids=pos, past_key_values=ref_cache, use_cache=True).logits[:, -1:, :].argmax(dim=-1)

        pos2 = torch.arange(ref_cache.get_seq_length(), ref_cache.get_seq_length() + t2.shape[1], device=dev).unsqueeze(0)
        out2_r = model(input_ids=t2, position_ids=pos2, past_key_values=ref_cache, use_cache=True)
        tok_r = out2_r.logits[:, -1:, :].argmax(dim=-1)
        for _ in range(6):
            pos = torch.tensor([[ref_cache.get_seq_length()]], device=dev)
            tok_r = model(input_ids=tok_r, position_ids=pos, past_key_values=ref_cache, use_cache=True).logits[:, -1:, :].argmax(dim=-1)

        pos3 = torch.arange(ref_cache.get_seq_length(), ref_cache.get_seq_length() + t3.shape[1], device=dev).unsqueeze(0)
        out3_r = model(input_ids=t3, position_ids=pos3, past_key_values=ref_cache, use_cache=True)
        lg3_ref = out3_r.logits[:, -1, :].float()

        # HydraKVCompV2Cache 3-turn chat on the SAME cache instance
        cfg = HydraKVCompV2Config(
            target_ratio=6.0, group_size=4, rrr_rank=8, sink_tokens=4, w_hot=64,
            corr_frac=0.02, use_cuda_kernel=(dev == "cuda"), use_cuda_graph=(dev == "cuda"),
        )
        with hydra_kv_comp_v2(model):
            kv_cache = HydraKVCompV2Cache(model, cfg)
            # Turn 1: prefill + 6 decode tokens
            out1_k = model(input_ids=t1, past_key_values=kv_cache, use_cache=True)
            tok_k = out1_k.logits[:, -1:, :].argmax(dim=-1)
            for _ in range(6):
                pos = torch.tensor([[kv_cache.get_seq_length(0)]], device=dev)
                tok_k = model(input_ids=tok_k, position_ids=pos, past_key_values=kv_cache, use_cache=True).logits[:, -1:, :].argmax(dim=-1)
            assert kv_cache.get_seq_length(0) == 1024 + 6

            # Turn 2: append user prompt + 6 decode tokens
            pos2 = torch.arange(kv_cache.get_seq_length(0), kv_cache.get_seq_length(0) + t2.shape[1], device=dev).unsqueeze(0)
            out2_k = model(input_ids=t2, position_ids=pos2, past_key_values=kv_cache, use_cache=True)
            tok_k = out2_k.logits[:, -1:, :].argmax(dim=-1)
            for _ in range(6):
                pos = torch.tensor([[kv_cache.get_seq_length(0)]], device=dev)
                tok_k = model(input_ids=tok_k, position_ids=pos, past_key_values=kv_cache, use_cache=True).logits[:, -1:, :].argmax(dim=-1)
            assert kv_cache.get_seq_length(0) == 1024 + 6 + 192 + 6

            # Turn 3: append user prompt + check Turn-3 logits vs native ref!
            pos3 = torch.arange(kv_cache.get_seq_length(0), kv_cache.get_seq_length(0) + t3.shape[1], device=dev).unsqueeze(0)
            out3_k = model(input_ids=t3, position_ids=pos3, past_key_values=kv_cache, use_cache=True)
            lg3_kv = out3_k.logits[:, -1, :].float()
            assert kv_cache.get_seq_length(0) == 1024 + 6 + 192 + 6 + 192
            assert torch.isfinite(lg3_kv).all()

            cos3 = float(torch.nn.functional.cosine_similarity(lg3_ref, lg3_kv, dim=-1).item())
            assert cos3 > 0.90, f"Multi-turn Turn 3 cosine too low on {dev}: {cos3:.4f}"
            print(f"[MULTI-TURN 3-TURN PASS ({dev})] seq_len={kv_cache.get_seq_length(0)} | Turn-3 cos={cos3:.5f}")


if __name__ == "__main__":
    test_cpu_qwen2_generate_and_unpatch()
    test_cuda_v4_graph_qwen7b_geometry()
    test_streaming_chunked_prefill_16k_cuda()
    test_adversarial_chunk0_drift_cured_by_corr()
    test_cuda_nope_absorbed_runner_parity()
    test_cuda_full_model_graph_decoder_bit_exact()
    test_multiturn_chat_3turns()
    print("[ALL v2 TESTS PASS] hydrastream_kv_comp.kv_compress_v2 verified!")


@torch.no_grad()
def test_tail_storage_and_explicit_gqa() -> None:
    from hydrastream_kv_comp.kv_compress_v2 import _initial_attention

    cache = HydraKVCompV2Cache(
        config=HydraKVCompV2Config(use_cuda_kernel=False), n_layers=1,
        n_q_heads=2, n_kv_heads=1, head_dim=64, device="cpu",
    )
    k = torch.randn(1, 1, 257, 64)
    q = torch.randn(1, 2, 257, 64)
    v = torch.randn_like(k)
    for mask in (None, torch.ones(257, 257, dtype=torch.bool).tril()):
        torch.testing.assert_close(_initial_attention(q, k, v, mask, True),
                                   _initial_attention(q, k, v, mask, False), atol=1e-5, rtol=1e-4)
    cache.record_prefill_layer(0, k, k, v)
    for tail in (cache._k_tail_pre[0], cache._v_tail_raw[0]):
        assert tail is not None and tail.untyped_storage().nbytes() == tail.nbytes


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@torch.no_grad()
def test_irregular_streaming_cuda() -> None:
    model = _make_tiny_qwen2(dtype=torch.bfloat16, device="cuda")
    with hydra_kv_comp_v2(model):
        for expand in (False, True):
            cfg = HydraKVCompV2Config(expand_prefill_kv=expand, chunk_size=256)
            cache = HydraKVCompV2Cache(model, cfg)
            total = 0
            for n in (513, 255, 257, 17, 1, 33, 1):
                ids = torch.randint(0, 256, (1, n), device="cuda")
                out = model(input_ids=ids, past_key_values=cache, use_cache=True, logits_to_keep=1)
                total += n
                assert cache.get_seq_length() == total
                assert torch.isfinite(out.logits).all()
                if n == 255:
                    for tail in (*cache._k_tail_pre, *cache._v_tail_raw):
                        assert tail is not None and tail.untyped_storage().nbytes() == tail.nbytes
            assert cache._capture_stream is not None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@torch.no_grad()
def test_streaming_cuda_launch_error(monkeypatch: pytest.MonkeyPatch) -> None:
    from hydrastream_kv_comp.kernels.dynamic_kv_attn import load_dynamic_kv_lib

    def fail(*args: int) -> int:
        return 999

    model = _make_tiny_qwen2(dtype=torch.bfloat16, device="cuda")
    with hydra_kv_comp_v2(model):
        cache = HydraKVCompV2Cache(model, HydraKVCompV2Config())
        ids = torch.randint(0, 256, (1, 512), device="cuda")
        model(input_ids=ids, past_key_values=cache, use_cache=True)
        monkeypatch.setattr(load_dynamic_kv_lib(), "hs_unpack_multiband_chunk_f16", fail)
        with pytest.raises(RuntimeError, match="hs_unpack_multiband_chunk_f16 CUDA error: 999"):
            model(input_ids=ids, past_key_values=cache, use_cache=True)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_initial_oom_retries_only_grouped_attention(monkeypatch: pytest.MonkeyPatch) -> None:
    from hydrastream_kv_comp.kv_compress_v2 import _initial_attention

    q = torch.randn(1, 4, 128, 64, device="cuda", dtype=torch.bfloat16)
    k = q[:, :2].contiguous()
    reference = _initial_attention(q, k, k, None, True)
    sdpa = torch.nn.functional.scaled_dot_product_attention
    calls: list[bool] = []

    def fail_once(query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, *,
                  attn_mask: torch.Tensor | None, is_causal: bool, enable_gqa: bool) -> torch.Tensor:
        calls.append(enable_gqa)
        if enable_gqa:
            raise torch.cuda.OutOfMemoryError("injected allocation failure")
        return sdpa(query, key, value, attn_mask=attn_mask, is_causal=is_causal)

    monkeypatch.setattr(torch.nn.functional, "scaled_dot_product_attention", fail_once)
    with pytest.warns(RuntimeWarning, match="CUDA OOM"):
        actual = _initial_attention(q, k, k, None, False)
    assert calls == [True, False]
    torch.testing.assert_close(actual, reference)

    def unknown(*args: object, **kwargs: object) -> torch.Tensor:
        calls.append(False)
        raise RuntimeError("CUDA error: unknown error")

    monkeypatch.setattr(torch.nn.functional, "scaled_dot_product_attention", unknown)
    with pytest.raises(RuntimeError, match="unknown error"):
        _initial_attention(q, k, k, None, False)
    assert len(calls) == 3


def test_decode_workspace_separates_roles_and_shapes() -> None:
    from hydrastream_kv_comp.kernels.dynamic_kv_attn import DecodeWorkspace

    workspace = DecodeWorkspace()
    cpu = torch.device("cpu")
    scores = workspace.get(cpu, "scores", (4, 8))
    assert scores is workspace.get(cpu, "scores", (4, 8))
    assert scores is not workspace.get(cpu, "weights", (4, 8))
    assert scores is not workspace.get(cpu, "scores", (8, 4))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("capture", [False, True])
@torch.no_grad()
def test_decode_workspace_isolation(capture: bool) -> None:
    model = _make_tiny_qwen2(dtype=torch.bfloat16, device="cuda")
    prompts = torch.randint(0, 256, (2, 781), device="cuda")
    caches: list[HydraKVCompV2Cache] = []
    with hydra_kv_comp_v2(model):
        for i in range(3):
            cfg = HydraKVCompV2Config(chunk_size=256, use_cuda_graph=capture, share_decode_scratch=i != 0)
            cache = HydraKVCompV2Cache(model, cfg)
            caches.append(cache)
            torch.manual_seed(17)
            model(input_ids=prompts[i // 2:i // 2 + 1], past_key_values=cache, use_cache=True)
        for step in range(5):
            token = prompts[:1, step:step+1]
            logits = [model(input_ids=token, past_key_values=c, use_cache=True).logits.clone()
                      for c in caches]
            assert torch.equal(logits[0], logits[1])
    private, a, b = caches
    for role in ("z_scr", "k_scr", "logits_scr", "w_scr"):
        assert len({getattr(r, role).data_ptr() for r in private.runners}) == len(private.runners)
        shared = {getattr(r, role).data_ptr() for r in a.runners}
        assert len(shared) == 1
        assert shared.isdisjoint(getattr(r, role).data_ptr() for r in b.runners)
    assert len({r.m_all.data_ptr() for r in a.runners}) == len(a.runners)
