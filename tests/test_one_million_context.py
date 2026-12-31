"""Unit tests for `hydrastream.cartridges.one_million_context` (`OneMillionContextCartridge`)."""
from __future__ import annotations

from pathlib import Path

import pytest
import torch
import torch.nn as nn

from hydrastream.cartridges import (
    INDEXKV_PROFILES,
    OneMillionContextCartridge,
    OneMillionContextConfig,
    OneMillionSpanIndex,
    PackedKIVICache,
    TemporalHippoAdapter,
    build_autobit_kv_schedule,
    calibrate_autobit_kv,
    kivi_quantize_kv_tensor,
    quantize_past_key_values_kivi,
)
from hydrastream.cartridges.one_million_context import (
    make_ortho_matrix,
    pack_1bit_uint8,
    quant_1bit_rotated,
    quant_2bit_rotated,
    unpack_1bit_uint8,
)


class _ToyLayer(nn.Module):
    """Minimal causal layer supporting both `transformers 4.x` (tuple) and `5.x` (tensor) return styles."""

    def __init__(self, d: int, return_tuple: bool = True) -> None:
        super().__init__()
        self.proj = nn.Linear(d, d, bias=False)
        self.return_tuple = return_tuple

    def forward(self, h: torch.Tensor, position_embeddings: object = None) -> torch.Tensor | tuple[torch.Tensor]:
        out = h + 0.05 * self.proj(h)
        return (out,) if self.return_tuple else out


class _ToyRotary(nn.Module):
    def forward(self, h: torch.Tensor, pos: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return torch.ones_like(h), torch.zeros_like(h)


class _ToyInnerModel(nn.Module):
    def __init__(self, vocab: int, d: int, n_layers: int, return_tuple: bool) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab, d)
        self.rotary_emb = _ToyRotary()
        self.layers = nn.ModuleList([_ToyLayer(d, return_tuple=return_tuple) for _ in range(n_layers)])
        self.norm = nn.LayerNorm(d)


class _ToyCausalLM(nn.Module):
    def __init__(self, vocab: int = 1024, d: int = 64, n_layers: int = 8, return_tuple: bool = True) -> None:
        super().__init__()
        self.model = _ToyInnerModel(vocab, d, n_layers, return_tuple=return_tuple)
        self.lm_head = nn.Linear(d, vocab, bias=False)


def test_1bit_pack_unpack_and_rotated_quantizers() -> None:
    torch.manual_seed(0)
    x = torch.randn(4, 64)
    packed = pack_1bit_uint8(x)
    assert packed.shape == (4, 8) and packed.dtype == torch.uint8
    unpacked = unpack_1bit_uint8(packed, dtype=torch.float32)
    assert unpacked.shape == (4, 64)
    # Exact sign preservation + unit norm
    assert torch.equal(x >= 0, unpacked > 0)
    assert torch.allclose(unpacked.norm(dim=-1), torch.ones(4), atol=1e-5)

    q = make_ortho_matrix(64, seed=44)
    q2 = quant_2bit_rotated(x, q)
    q1 = quant_1bit_rotated(x, q)
    assert q2.shape == x.shape and q1.shape == x.shape
    # 2-bit rotated preserves cosine similarity tighter than 1-bit
    cos2 = torch.nn.functional.cosine_similarity(x, q2, dim=-1).mean().item()
    cos1 = torch.nn.functional.cosine_similarity(x, q1, dim=-1).mean().item()
    assert cos2 > cos1 > 0.65


def test_temporal_hippo_adapter_all_modes_and_grad() -> None:
    torch.manual_seed(1)
    adp = TemporalHippoAdapter(d_model=64, d_mem=32, tau=20.0)
    hp = torch.randn(2, 64, 64)
    he = torch.randn(2, 16, 64)
    hl = torch.randn(2, 16, 64)
    for mode in ("fp16", "int4_rot", "2bit_k_int4_v", "1bit_k_int4_v", "zeroed"):
        adp.quant_mode = mode
        kb, vb = adp.encode_bank(hp)
        out = adp.query_and_inject(he, hl, kb, vb)
        assert out.shape == hl.shape and torch.isfinite(out).all()
        if mode == "zeroed":
            assert torch.equal(out, hl)

    adp.quant_mode = "fp16"
    kb, vb = adp.encode_bank(hp)
    loss = adp.query_and_inject(he, hl, kb, vb).pow(2).mean()
    loss.backward()
    assert adp.w_qk.weight.grad is not None
    assert adp.recency_raw.grad is not None


def test_span_index_idf_top1_chronological_and_safetensors(tmp_path: Path) -> None:
    torch.manual_seed(2)
    idx = OneMillionSpanIndex(d_model=64, vocab_size=1024, span_size=16)
    toks = torch.randint(10, 200, (16 * 64,), dtype=torch.long)
    # Place rare entity tokens in BOTH span 12 (old) and span 50 (new)
    toks[12 * 16 + 2 : 12 * 16 + 5] = torch.tensor([901, 902, 903])
    toks[50 * 16 + 2 : 50 * 16 + 5] = torch.tensor([901, 902, 903])
    h_early = torch.randn(1, toks.numel(), 64)
    n_added = idx.append_spans(toks, h_early)
    assert n_added == 64 and idx.num_tokens == 1024
    # Exact real memory bytes: 64*16*4 (int32 tokens) + 64*(64/8) (uint8 1-bit keys) = 4096 + 512 = 4608 B
    assert idx.memory_bytes() == 64 * 16 * 4 + 64 * 8

    q_ids = torch.tensor([[15, 901, 902, 903]], dtype=torch.long)
    top_chrono, cand_toks, _ = idx.search(q_ids, torch.randn(1, 64), top_k=4)
    assert 12 in top_chrono and 50 in top_chrono
    # Strictly chronological order (old span 12 MUST precede updated span 50!)
    assert top_chrono == sorted(top_chrono)
    assert top_chrono.index(12) < top_chrono.index(50)
    assert cand_toks.shape == (1, 4 * 16)

    # Zero-pickle SafeTensors roundtrip
    sf_path = tmp_path / "doc_index.safetensors"
    idx.save_safetensors(sf_path)
    loaded = OneMillionSpanIndex.load_safetensors(sf_path)
    assert torch.equal(loaded.token_spans, idx.token_spans)
    assert torch.equal(loaded.span_keys_1bit, idx.span_keys_1bit)
    assert torch.allclose(loaded.df, idx.df)


@pytest.mark.parametrize("return_tuple", [True, False])
def test_cartridge_end_to_end_generate_and_safetensors(tmp_path: Path, return_tuple: bool) -> None:
    torch.manual_seed(3)
    base = _ToyCausalLM(vocab=512, d=64, n_layers=8, return_tuple=return_tuple).eval()
    cfg = OneMillionContextConfig(
        d_model=64,
        vocab_size=512,
        d_mem=32,
        read_layer=2,
        write_layer=-2,
        window_size=32,
        span_size=16,
        top_k_spans=4,
        quant_mode="2bit_k_int4_v",
        model_id="toy-lm",
    )
    cart = OneMillionContextCartridge(cfg)
    doc_toks = torch.randint(0, 512, (256,), dtype=torch.long)
    span_idx = cart.index_document(base, doc_toks, batch_windows=2)
    assert span_idx.num_tokens == 256

    q_ids = torch.randint(0, 512, (1, 12), dtype=torch.long)
    gen_a, stats = cart.generate(base, q_ids, span_idx, max_new_tokens=6)
    assert gen_a.shape == (1, 6)
    assert stats["indexed_tokens"] == 256

    # SafeTensors save + load -> bit-exact identical generation!
    cart_path = tmp_path / "cartridge.safetensors"
    cart.save_safetensors(cart_path)
    loaded = OneMillionContextCartridge.load_safetensors(cart_path)
    gen_b, _ = loaded.generate(base, q_ids, span_idx, max_new_tokens=6)
    assert torch.equal(gen_a, gen_b)


def test_span_index_recency_split_and_semantic_1bit_rrf(tmp_path: Path) -> None:
    torch.manual_seed(4)
    idx = OneMillionSpanIndex(d_model=64, vocab_size=1024, span_size=16, d_sem=64)
    n_sp = 64
    toks = torch.randint(10, 200, (n_sp * 16,), dtype=torch.long)
    # 20 earlier mentions of entity 800, plus the LATEST update at span 60 (BABILong cure!)
    for sp in range(2, 42, 2):
        toks[sp * 16 + 1] = 800
    toks[60 * 16 + 1] = 800
    sem_embs = torch.nn.functional.normalize(torch.randn(n_sp, 64), dim=-1)
    q_sem = torch.nn.functional.normalize(torch.randn(1, 64), dim=-1)
    sem_embs[33] = q_sem[0]  # zero-keyword semantic match (NoLiMa cure!)

    idx.append_spans(toks, torch.randn(1, toks.numel(), 64), sem_embs=sem_embs)
    top_sp, _, _ = idx.search(
        torch.tensor([[800]], dtype=torch.long),
        torch.randn(1, 64),
        top_k=8,
        recency_slots=2,
        query_sem=q_sem,
        sem_slots=3,
    )
    assert 60 in top_sp, f"Recency-Split missed latest span 60: {top_sp}"
    assert 33 in top_sp, f"1-Bit Semantic RRF missed zero-keyword span 33: {top_sp}"
    assert top_sp == sorted(top_sp)

    # SafeTensors roundtrip preserves 1-bit semantic keys
    sf_path = tmp_path / "sem_index.safetensors"
    idx.save_safetensors(sf_path)
    loaded = OneMillionSpanIndex.load_safetensors(sf_path)
    assert loaded.d_sem == 64
    assert loaded.sem_keys_1bit is not None and idx.sem_keys_1bit is not None
    assert torch.equal(loaded.sem_keys_1bit, idx.sem_keys_1bit)


def test_kivi_sink_and_autobit_mixed_precision_true_kv() -> None:
    torch.manual_seed(5)
    # Keys with 20x per-channel outlier + 50x attention sink on tokens 0..3
    k = torch.randn(1, 2, 132, 64)
    k[:, :, :4, :] *= 50.0
    k[:, :, :, 7] *= 20.0
    v = torch.randn(1, 2, 132, 64)

    k4 = kivi_quantize_kv_tensor(k, bits=4, is_key=True, sink_tokens=4)
    k2 = kivi_quantize_kv_tensor(k, bits=2, is_key=True, sink_tokens=4)
    v4 = kivi_quantize_kv_tensor(v, bits=4, is_key=False, sink_tokens=4)
    assert torch.equal(k[:, :, :4, :], k4[:, :, :4, :])
    assert torch.equal(k[:, :, :4, :], k2[:, :, :4, :])
    assert torch.nn.functional.cosine_similarity(k[:, :, 4:, :], k4[:, :, 4:, :], dim=-1).mean().item() > 0.99
    assert torch.nn.functional.cosine_similarity(k[:, :, 4:, :], k2[:, :, 4:, :], dim=-1).mean().item() > 0.85
    assert torch.nn.functional.cosine_similarity(v[:, :, 4:, :], v4[:, :, 4:, :], dim=-1).mean().item() > 0.99

    # AutoBit-KV 3-tier mixed precision schedule + in-place DynamicCache quantization
    sens_order = list(range(28))
    sched = build_autobit_kv_schedule(sens_order, n_layers=28, mode="autobit_3tier")
    assert sched.count((4, 4)) == 6 and sched.count((2, 4)) == 8 and sched.count((2, 2)) == 14
    past = tuple((k.clone(), v.clone()) for _ in range(28))
    q_past = quantize_past_key_values_kivi(past, sched, sink_tokens=4)
    assert len(q_past) == 28 and torch.equal(q_past[0][0][:, :, :4, :], k[:, :, :4, :])


def test_tail_padding_streaming_and_multihop() -> None:
    torch.manual_seed(6)
    idx = OneMillionSpanIndex(d_model=64, vocab_size=1024, span_size=32, d_sem=64)
    # Document length 50 (< 2 spans -> remainder 18 MUST NOT be silently dropped!)
    short_toks = torch.randint(10, 100, (50,), dtype=torch.long)
    short_toks[45] = 950
    n_added = idx.append_spans(
        short_toks,
        torch.randn(1, 50, 64),
        sem_embs=torch.nn.functional.normalize(torch.randn(2, 64), dim=-1),
        pad_tail=True,
        pad_token_id=0,
    )
    assert n_added == 2 and idx.num_spans == 2
    assert idx.df[0].item() == 0.0  # Padded tail positions never pollute IDF!
    sp_short, _, _ = idx.search(torch.tensor([[950]]), torch.randn(1, 64), top_k=2)
    assert 1 in sp_short

    # Streaming+SurpriseKV + Multi-hop on 40 spans
    idx2 = OneMillionSpanIndex(d_model=64, vocab_size=1024, span_size=16, d_sem=64)
    n_sp = 40
    toks = torch.randint(10, 100, (n_sp * 16,), dtype=torch.long)
    toks[15 * 16 : 16 * 16] = torch.randint(700, 800, (16,), dtype=torch.long)  # global surprise landmark
    toks[5 * 16 + 1 : 5 * 16 + 3] = torch.tensor([901, 902])
    toks[25 * 16 + 1 : 25 * 16 + 3] = torch.tensor([902, 903])
    embs = torch.nn.functional.normalize(torch.randn(n_sp, 64), dim=-1)
    q_sem = torch.nn.functional.normalize(torch.randn(1, 64), dim=-1)
    embs[22] = q_sem[0]
    idx2.append_spans(toks, torch.randn(1, n_sp * 16, 64), sem_embs=embs)

    sp_st, cand_st, _ = idx2.search_streaming(
        torch.tensor([[42]]), query_sem=q_sem, top_retrieved=8, top_surprise=2, last_local_spans=2
    )
    assert {0, 22, 15, 38, 39}.issubset(set(sp_st))
    assert cand_st.shape == (1, len(sp_st) * 16)

    sp_mh, _, _ = idx2.search_multihop(torch.tensor([[901]]), n_hops=2, top_k_per_hop=2)
    assert 5 in sp_mh and 25 in sp_mh


def test_packed_kivi_cache_real_bytes_and_profiles() -> None:
    torch.manual_seed(7)
    assert INDEXKV_PROFILES["fast"]["encoder_id"] == "Qwen/Qwen3-Embedding-0.6B"
    assert INDEXKV_PROFILES["max"]["encoder_id"] == "Qwen/Qwen3-Embedding-8B"

    # 28 layers, 2 KV heads, 1024 active tokens, d_head=128 (exact Qwen2.5-1.5B shape!)
    k = torch.randn(1, 2, 1024, 128, dtype=torch.float16)
    v = torch.randn(1, 2, 1024, 128, dtype=torch.float16)
    raw_bytes = 28 * (k.numel() + v.numel()) * 2  # ~28.0 MiB in FP16
    past = tuple((k, v) for _ in range(28))

    sched_3t = build_autobit_kv_schedule(list(range(28)), n_layers=28, mode="autobit_3tier")
    packed = PackedKIVICache.from_past_key_values(past, sched_3t, sink_tokens=4)
    packed_mb = packed.memory_bytes() / (1024.0 * 1024.0)
    # Physical packed memory in uint8 MUST be ~5 MB (over 4.5x smaller than FP16 28 MiB!)
    assert raw_bytes / packed.memory_bytes() > 4.5 and packed_mb < 6.5, f"Unexpected packed size: {packed_mb:.2f} MB"

    unpacked = packed.unpack_tuples()
    assert len(unpacked) == 28
    assert torch.equal(unpacked[0][0][:, :, :4, :], k[:, :, :4, :])
    cos_k = torch.nn.functional.cosine_similarity(k[:, :, 4:, :].float(), unpacked[0][0][:, :, 4:, :].float(), dim=-1).mean().item()
    assert cos_k > 0.98


class _MockCacheOutput:
    def __init__(self, logits: torch.Tensor, past_key_values: tuple[tuple[torch.Tensor, torch.Tensor], ...]) -> None:
        self.logits = logits
        self.past_key_values = past_key_values


class _ToyCachedMultimodalLM(nn.Module):
    """Simulates a VLM/Qwen3.5 wrapper (`.language_model` without `.model.layers`) + real `use_cache`."""

    def __init__(self, vocab: int = 256, d: int = 64, n_layers: int = 8) -> None:
        super().__init__()
        self.language_model = _ToyInnerModel(vocab, d, n_layers, return_tuple=False)
        self.lm_head = nn.Linear(d, vocab, bias=False)
        self.vocab = vocab
        self.n_layers = n_layers

    def get_input_embeddings(self) -> nn.Embedding:
        return self.language_model.embed_tokens

    def forward(
        self,
        input_ids: torch.Tensor,
        past_key_values: tuple[tuple[torch.Tensor, torch.Tensor], ...] | None = None,
        use_cache: bool = False,
    ) -> _MockCacheOutput:
        h = self.language_model.embed_tokens(input_ids)
        pos = torch.arange(h.shape[1], device=h.device).unsqueeze(0)
        pos_emb = self.language_model.rotary_emb(h, pos)
        new_kv = []
        for i, layer in enumerate(self.language_model.layers):
            h = layer(h, position_embeddings=pos_emb)
            k_cur = h.unsqueeze(1).expand(-1, 2, -1, -1).contiguous()
            v_cur = (h * 0.5).unsqueeze(1).expand(-1, 2, -1, -1).contiguous()
            if past_key_values is not None:
                k_cur = torch.cat([past_key_values[i][0], k_cur], dim=-2)
                v_cur = torch.cat([past_key_values[i][1], v_cur], dim=-2)
            new_kv.append((k_cur, v_cur))
        logits = self.lm_head(self.language_model.norm(h))
        return _MockCacheOutput(logits=logits, past_key_values=tuple(new_kv) if use_cache else ())


def test_generate_true_kv_multimodal_wrapper_and_autobit_cal() -> None:
    torch.manual_seed(8)
    base = _ToyCachedMultimodalLM(vocab=256, d=64, n_layers=8).eval()
    cfg = OneMillionContextConfig(
        d_model=64, vocab_size=256, d_mem=32, read_layer=2, write_layer=-2, window_size=32, span_size=16, top_k_spans=4, d_sem=64
    )
    cart = OneMillionContextCartridge(cfg)

    # Index 135 tokens (tests tail padding + d_sem=64 with wrapper `.language_model`)
    doc_toks = torch.randint(1, 200, (135,), dtype=torch.long)
    sem_embs = torch.nn.functional.normalize(torch.randn(9, 64), dim=-1)
    idx = cart.index_document(base, doc_toks, batch_windows=2, sem_embs=sem_embs, pad_tail=True, pad_token_id=0)
    assert idx.num_spans == 9 and idx.sem_keys_1bit is not None and idx.sem_keys_1bit.shape == (9, 8)

    sens, kl = calibrate_autobit_kv(base, doc_toks[:32].unsqueeze(0), doc_toks[32:40].unsqueeze(0), sink_tokens=4)
    assert len(sens) == 8 and len(kl) == 8
    sched = build_autobit_kv_schedule(sens, n_layers=8, mode="autobit_3tier")

    q_ids = torch.randint(1, 200, (1, 10), dtype=torch.long)
    q_sem = torch.nn.functional.normalize(torch.randn(1, 64), dim=-1)
    gen, stats = cart.generate_true_kv(
        base,
        q_ids,
        idx,
        max_new_tokens=5,
        layer_bits=sched,
        query_sem=q_sem,
        chat_prefix_ids=torch.tensor([201, 202], dtype=torch.long),
        use_streaming=True,
    )
    assert gen.shape == (1, 5)
    assert stats["active_kv_tokens"] > 0

    # 1D `query_ids` (`[T]`) must auto-unsqueeze cleanly and match 2D `[1, T]` bit-for-bit
    q_ids_1d = q_ids.squeeze(0)
    gen_1d, stats_1d = cart.generate_true_kv(
        base,
        q_ids_1d,
        idx,
        max_new_tokens=5,
        layer_bits=sched,
        query_sem=q_sem,
        chat_prefix_ids=torch.tensor([201, 202], dtype=torch.long),
        use_streaming=True,
    )
    assert torch.equal(gen, gen_1d)
    assert stats_1d["top_spans"] == stats["top_spans"]
    assert torch.equal(cart.extract_early(base, q_ids), cart.extract_early(base, q_ids_1d))
