# HydraStream

[![CI & Security Guard](https://github.com/krexito/hydrastream/actions/workflows/ci.yml/badge.svg)](https://github.com/krexito/hydrastream/actions/workflows/ci.yml)
[![Preprint DOI](https://img.shields.io/badge/Zenodo_Preprint-10.5281%2Fzenodo.25014349-blue)](https://zenodo.org/records/25014349)
[![Zero Pickle](https://img.shields.io/badge/Serialization-SafeTensors_Only-brightgreen)](SECURITY.md)

**Author:** Ulises Cardella ([@krexillo](https://x.com/krexillo) · [github.com/krexito](https://github.com/krexito))  
**Preprint:** *HydraStream Cartridges* — [zenodo.org/records/25014349](https://zenodo.org/records/25014349)  
**License:** Non-Commercial Research License — see [LICENSE](LICENSE) *(commercial licensing available on request)*.

Modular neural architectures, pluggable sub-megabyte memory/skill/speed cartridges, and zero-train cross-model weight transplantation for frozen and natively looped LLMs.

---

## Verified Highlights (GPU Benchmarks)

All metrics below are reproduced from Modal / Colab GPU (`L4`, `A10`, `L40S`, `A100`, `H100`, `4× A100`) runs documented in [docs/PRIOR_FINDINGS.md](docs/PRIOR_FINDINGS.md).

| Pillar | Module | Headline Verified Result | Repro |
| :--- | :--- | :--- | :--- |
| **1. TALA on Looped Swarm** | `TALACausalSelfAttn` + fused-`bmm` absorption | **13.71× smaller KV cache** (462 MB vs 6.34 GB @ bs=64, L=2048), **−5.82 PPL** (T=4 k=2) & **−11.41 PPL** (T=1 k=0 draft), **1.94× faster decode** (984.7 vs 507.3 tok/s, flat 65 ms/step) | [ab](scripts/modal_tala_hydrastream_ab.py), [decode](scripts/modal_tala_decode_bench.py) |
| **2. 2D Elastic Swarm** | `HydraStream2DModel` + 1D Depth Curriculum + Cooldown KL | Beats Looped MatFormer **9/9 cells**; Curriculum **1.75× faster** & **−31.3 PPL** vs flat T=4; lossless `Beam-Tree` self-speculative decode **2.08×** (4.27 tok/v, 0 extra weights) | [curriculum](hydrastream/core/curriculum.py) |
| **3. Zero-Train Cross-Model Transplant** | `DirectKVBank` + Orthogonal Procrustes (*Plato's Key*) | **0 grad steps on target LLM:** Qwen2.5-1.5B → SmolLM2-1.7B hits **79.4% full-vocab** (Base 0.94%); **3-LLM Transitive Bus** (Qwen → SmolLM2 → TinyLlama, A & C never meet) hits **100% Entity Top-1** & **83.8% restr. / 63.1% full-vocab**; GSM8K skill lifts Qwen2.5-0.5B **32.5% → 40.8%** (p=0.0213) | [toy_w2w](scripts/toy_weight_translator.py), [toy_bus](scripts/toy_universal_bus.py) |
| **4. Vault v1 & Multi-Vault** | Interleaved `SharpKVMemoryBank` (7.38 MB) + 12 KB Soft Router | Trained **only on 1-hop atomic facts** on frozen Ouro-2.6B: **100%** 1-hop, **100%** 2-hop, **66.7%** 2-entity sum, **87.5%** 3-hop (**nearly 2× Oracle-RAG 45.8%**); disjoint vaults compose mid-sentence | [vault](hydrastream/cartridges/vault.py), [router](hydrastream/routers/token_gate.py) |
| **5. Vault v2 (1M-Token Memory OS)** | 4-Layer Hot-Plug Memory (`HydraStreamVaultV2`, SafeTensors) | **100.0% recall @ 1,048,576 tokens** (0.0 FP, 259 ms, **2.50 GB flat O(1) VRAM**); **1M slots in 66 MB** (87.6% Top-1 / 99.1% Top-32, **0.0% drop 100K→1M**, 0.067 ms/q); **0.04% MRE** global count in 2 KiB; **0% → 100%** post-eviction recall after 4.05 s sleep | [repro_1m](scripts/repro_vault_v2_public.py), [vault_v2](hydrastream/cartridges/vault_v2.py) |
| **6. Label-Free TTT-RSI** | Shared-Read GRPO (0.000000 ref diff, 1.94× less VRAM) | **0 labels, 0 verifier:** Qwen2.5-3B GSM8K **27.5% → 67.5%** (+40 pts in 10.2 s, 4.53× faster than maj@8); Ouro-2.6B MATH-500 **8.8% → 31.25%** (>2× 7B SFT) & MBPP **70% → 75%**; Llama-3.2-3B MATH-500 **25.0% → 31.25%** | [ttt_rsi](hydrastream/cartridges/ttt_rsi.py) |
| **7. Warp & `.hstream` Format** | 4.16 MB Attn-only Pass 4→2 Warp + 2-bit `.hstream` | **1.56×–1.90×** physical speedup on Ouro-2.6B matching P4 (**75.0%**); `.hstream` compresses cartridges **6.8–7.2×** (668–953 KB, 10–17 ms GPU unpack) | [warp](hydrastream/cartridges/warp.py), [hstream](hydrastream/format/hstream.py) |
| **8. `HydraStream-IndexKV` (`v0.4.0`)** | Zero-train 1M `1-Bit` Index + Real `DynamicCache` `KIVI`/`AutoBit-KV` | **50.0% on `LongBench-v2 long (538.5K)`** (`Qwen2.5-14B`, 2.69 MB index, 4.26 ms, **2.0× Blind**); **85.0% `RULER-SQuAD 1M`**, **93.8% `RULER-VT 3-Hop 1M`**, **75.0% `NoLiMa 128K`**; **3,787× lossless `KIVI-4b`** & **5,502× `AutoBit-KV`** | [indexkv](hydrastream/cartridges/one_million_context.py), [tests](tests/test_one_million_context.py) |
| **9. `HydraStream-AsyncTool` (`v0.4.1`)** | `3.31 MB` SafeTensors Cartridge + Hardened `asyncio` Runtime | **0.0% → 100.0% (24/24)** valid async protocol & true parallel fan-out (`max_concurrency >= 2`) on frozen `Qwen2.5-1.5B-Instruct` in **31.7 s** on `L4` (`+0.47` Prose Guard PPL, **0.000000** unplugged diff) | [async_tools](hydrastream/cartridges/async_tools.py), [t4_repro](scripts/kaggle_async_tool_cartridge_qwen15b.py) |

---

## `HydraStream-AsyncTool` — Pluggable Async Parallel Tool-Calling Cartridge (`v0.4.1`)

Enables small frozen local LLMs (`1.5B–7B`) to fire **concurrent non-blocking tool calls** (`<tool_spawn>`), wait selectively (`<tool_wait ids="all|any|t1,t2"/>`), cancel slow redundant tasks (`<tool_cancel>`), and handle out-of-order `<tool_result>` arrivals with **zero-pickle SafeTensors** and **0.000000** unplugged diff:

| Mode (`Qwen2.5-1.5B-Instruct` frozen, `N=24` held-out, `NVIDIA L4`) | Valid Async Protocol | True Parallel Fan-Out (`>= 2` concurrent) | Prose Guard PPL |
| :--- | :---: | :---: | :---: |
| **`base_frozen`** (unplugged) | `0.0%` (`0/24`) | `0.0%` (`0/24`) | `7.296` |
| **`+ AsyncToolCartridge` (`3.31 MB`, `31.7 s` train, `kl=1.0`)** | **`100.0%` (`24/24`)** | **`100.0%` (`24/24`)** | `7.763` (`+0.47`) |

- **Production-hardened runtime (`AsyncToolRuntime`):** separates `tool_wait_ms` from `llm_gen_ms` (`tool_speedup_x`), guards against duplicate active `call_id` leaks, enforces `max_concurrent_tools` semaphore, and handles tool errors/timeouts gracefully.
- **Free T4 / L4 Repro (includes strictly disjoint OOD unseen-tool eval & dynamic runtime answer checks):**
  ```bash
  python scripts/kaggle_async_tool_cartridge_qwen15b.py --out-dir runs/async_tool_qwen15b
  ```

---

## `HydraStream-IndexKV` — Zero-Train 1M-Token True-KV Cartridge (`v0.4.0`)

Plug-and-play **1,000,000-token** context extension for **any frozen HuggingFace LLM** (`Qwen2.5`, `Llama-3.2`, etc.) with **zero training, zero prompt-text concatenation, and zero-pickle SafeTensors I/O**:
- **Stage 1 (`OneMillionSpanIndex`):** Packs `128`-token passages into bit-packed `1-Bit` semantic keys (`1.0 MB` @ 1M with `Fast` `Qwen3-Embedding-0.6B`, `4.0 MB` with `Max` `Qwen3-Embedding-8B`) + GPU IDF + `Recency-Split` + `Streaming+SurpriseKV` (`[First-128 Sink + Retrieved + Global SurpriseKV + Last-256 Local Window]`, **`~3.7–4.3 ms`** search).
- **Stage 2 (`True-KV` `DynamicCache` + `KIVI+Sink` / `AutoBit-KV`):** Materializes real all-layer `past_key_values` only for the selected `1,024–3,200` active tokens and compresses them via Attention-Sink `FP16` (`tokens 0..3`) + Per-Channel `K` / Per-Token `V` (`KIVI-4b` = **`3,787×` lossless** vs 27.3 GB; `AutoBit-KV 3-Tier` = **`5,502×`** in `4.97 MB`; `PackedKIVICache` for physical `uint8` storage between turns).

| External Benchmark | Frozen Base LLM | Blind `SWA-256` | **`HydraStream-IndexKV`** | Real Footprint / Latency |
| :--- | :--- | :---: | :---: | :---: |
| **`LongBench-v2 long (538.5K avg)`** (`N=24`) | `Qwen2.5-14B-Instruct` | `25.0%` | **`50.0%` (`Fast` Direct) / `45.8%` (`Max` CoT)** | **`2.69 MB` (`4.26 ms`, `168.3×` KV sparsity)** |
| **`LongBench-v2 overall (152K–538K)`** (`N=36`) | `Qwen2.5-14B-Instruct` | `19.4%` | **`38.9%` (`2.0×` Blind, `Fast`) / `36.1%` (`Max` CoT)** | `0.76–2.69 MB` index |
| **`RULER-SQuAD 1M`** (`N=20`, open-ended QA) | `Qwen2.5-1.5B-Instruct` | `25.0%` | **`85.0%`** (`Qwen3-0.6B` + `KIVI-4b` `3,787×`) | **`5.00 MB` index + `7.22 MB` KV (`3.66 ms`)** |
| **`RULER-VT 3-Hop 1M`** (`N=16`, variable chase) | `Qwen2.5-1.5B-Instruct` | `0.0%` | **`93.8%`** (`search_multihop`) | `~4 ms/hop` |
| **`NoLiMa 128K`** (zero-keyword semantic QA) | `Qwen2.5-1.5B-Instruct` | `25.0%` | **`75.0%`** (`Qwen3-0.6B` `1-Bit` + `KIVI-4b`) | `50.0%` zero-keyword span recall |
| **`BABILong 64K`** (`qa1` & `qa2`) | `Qwen2.5-1.5B-Instruct` | `0.0%` | **`58.3%` (`qa1`) / `58.3%` (`qa2`)** | `0` extra bytes (`Recency-Split` + episodic chain) |
| **`LongBench v1`** (`qasper` / `multifieldqa` / `hotpotqa`) | `Qwen2.5-1.5B-Instruct` | `7.2%` / `10%` / `4.8%` | **`18.5%` F1 / `50.0%` Sub / `22.2%` F1 (`45%` Sub)** | **`AutoBit-KV 5,502×` (`4.97 MB`) & `KIVI-4b`** |

> *Honest scope:* `HydraStream-IndexKV` injects real KV cache for the top `1K–3.2K` retrieved/streaming tokens rather than holding all 1M dense KV tokens in VRAM simultaneously — ideal for QA, code, multi-hop retrieval, and temporal state updates, not whole-book global counting/summarization.

### Quick Python API (`HydraStream-IndexKV`)

```python
from hydrastream.cartridges import (
    INDEXKV_PROFILES,
    OneMillionContextCartridge,
    OneMillionContextConfig,
    PackedKIVICache,
    build_autobit_kv_schedule,
    calibrate_autobit_kv,
)

cfg = OneMillionContextConfig(
    d_model=base.config.hidden_size,
    vocab_size=base.config.vocab_size,
    span_size=128,
    top_k_spans=18,
    profile="fast",  # "fast" -> Qwen3-Embedding-0.6B (1.0 MB/1M), "max" -> Qwen3-Embedding-8B (4.0 MB/1M)
)
cart = OneMillionContextCartridge(cfg)
span_index = cart.index_document(base, doc_token_ids, sem_embs=passage_embs)  # O(1) VRAM + safe tail padding
span_index.save_safetensors("doc_1m.safetensors")

# Zero-train AutoBit-KV calibration (~1.8s) -> 5,502x real all-layer KV compression
sens_order, _ = calibrate_autobit_kv(base, cal_past_ids, cal_query_ids)
layer_bits = build_autobit_kv_schedule(sens_order, n_layers=base.config.num_hidden_layers, mode="autobit_3tier")

# 100% REAL DynamicCache generation (Streaming+SurpriseKV + KIVI/AutoBit, zero prompt text concat)
gen_ids, stats = cart.generate_true_kv(
    base, query_ids, span_index, layer_bits=layer_bits, query_sem=query_emb, use_streaming=True
)
```

---

## `HydraStream-Vault v2` — 1M-Token Pluggable Memory OS (`v0.3.0`)

Scaling `HydraStream-Vault` **3,906×** from 256 slots to **1,000,000 slots** via hot-pluggable, zero-core-modification SafeTensors layers (**0.000000** drift when unplugged):

| Layer | Footprint | Verified A100 / L4 Result | Script |
| :--- | :---: | :--- | :--- |
| **L1 — Streaming Salience** | 285 KB (2-bit) | **100.0% recall @ 256K / 512K / 1M tokens**, 0.0 FP, 259 ms, **2.50 GB flat O(1) VRAM**; **100.0%** on 16 & 32 simultaneous needles @ 128K | [H9b](scripts/colab_h9b_1m_hardneg_salience.py) |
| **L2 — Million-Slot 2-Bit Bank** | 66.0 MB (46.5×) | **1,000,000 slots** under noisy queries (cos ~0.85): **85.2% Top-1 (87.6% QuIVer) / 97.6% Top-8 / 99.1% Top-32** in **0.067 ms/query** (**0.0% drop 100K → 1M**) | [P27](scripts/colab_p27_infonce_2bit_1m_slots.py) |
| **L3 — Global Count & Synthesis** | 2 KiB + O(log L) | **0.04% MRE** on 1,000,000 streaming records (0.0 permutation diff); **RecSA @ 65K = 1.0000 cos** (0.0 MSE vs 0.551 Sparse Top-32) | [P30](scripts/colab_p30_recsa_hll_1m_global_synthesis.py) |
| **L4 — Offline Sleep** | 48.4 KB (2-bit) | Distills episodic Vault facts into permanent weights (`prose_kl=1.0`) in **4.05 s** → **0% → 100%** recall **after full Vault eviction** | [P31](scripts/colab_p31_sleep_consolidation_zvault.py) |
| **L4+ — Lifelong Replay-Free Sleep** | 24.8 KB / 1K facts | Closed-form Bochner RFF + Null-Space `BetaEdit` + Rayleigh Gate (**0 replay, +0.0000 dPPL**): **97.1%** across 20 nights (1K facts); **92.9%** across 100 nights (5K facts, 484 KB) & **Llama-3.1-8B** (99-class Open-Vocab); **100% 2-Hop & 93.8% 3-Hop** across 3 disjoint nights | [lifelong](hydrastream/cartridges/lifelong_sleep.py) |
| **Public 1M Held-Out Repro** | Zero Pickle / Zero Token | Standalone repro on public `Qwen/Qwen2.5-1.5B` over **1,048,576 unique WikiText-103 tokens** (L4, ~2 min): **100.0%** L1 recall, **0.0225%** FP rate, **100.0%** L2 Top-1, **7.80 GB** VRAM, **100.0%** post-eviction recall | [repro_1m](scripts/repro_vault_v2_public.py) |

### Quick Python API (`HydraStreamVaultV2`)

```python
from hydrastream.cartridges import HydraStreamVaultV2, LifelongRFFSleep

vault = HydraStreamVaultV2(d_model=1536, d_key=256)
vault.ingest(h_stream, entity_ids=ids)           # L1 Salience + L2 2-Bit Bank + L3 HLL & RecSA
res = vault.query(q_hidden, top_k=8)             # Exact Top-k + RecSA unified global synthesis
count = vault.estimate_distinct()                # O(1) 2 KiB HyperLogLog distinct count
vault.sleep_consolidate(fact_h, fact_y, prose_h, lm_head)  # L4 Sleep -> permanent weights + evict
vault.save("memory_1m.safetensors")              # Zero-pickle SafeTensors I/O

# Or L4+ Replay-Free Multi-Night Lifelong Sleep (26 ms/night, 25 B/fact, +0.0000 dPPL):
sleep = LifelongRFFSleep(d_model=1536, m_rff=4096)
sleep.fit_prose_nullspace(prose_h_l4)
sleep.sleep_night(night_k_l4, night_v_l28)       # Closed-form Cholesky, 0 replay!
sleep.compress_svd_2bit(rank=16)                 # 24.8 KB permanent 2-bit cartridge
sleep.calibrate_gate(disjoint_prose_h_l4)        # Parameter-free Rayleigh Gate (+0.0000 dPPL)
h_out = sleep.apply(query_h_l4, query_h_l28, enabled=True)
```

---

## Quickstart & Local Verification (CPU, ~5s)

Verify all architectural invariants (zero-pickle SafeTensors Vault v2, TALA 13.71× KV compression & absorbed decode, routers, `.hstream` 2-bit roundtrip, and W2W translators) locally on CPU with zero downloads:

```bash
git clone https://github.com/krexito/hydrastream.git
cd hydrastream
pip install -e ".[dev]"
python -m pytest -q
python scripts/repro_vault_v2_public.py --cpu-smoke
```

### Run Standalone 1M-Token Public GPU Reproduction (Zero Token, Zero Pickle)

```bash
python scripts/repro_vault_v2_public.py --model Qwen/Qwen2.5-1.5B --seq-len 1048576
```

### Run CPU Toy Cross-Model Weight Transplantation

```bash
python scripts/toy_weight_translator.py
python scripts/toy_universal_bus.py
```

### Run GPU Benchmarks on Modal

```bash
pip install -e ".[cloud]"
python -m modal run --detach scripts/modal_tala_hydrastream_ab.py --spawn
python -m modal run --detach scripts/modal_tala_decode_bench.py --spawn
```

---

## Security

See [SECURITY.md](SECURITY.md): all public cartridges serialize via **SafeTensors** (zero pickle), GitHub Actions CI automatically bans `weights_only=False` and `HF_TOKEN` prompts on `main`, and the core library makes zero outbound network calls.

---

## Repository Structure

```text
hydrastream/
├── core/         # HydraStream-2D, Swarm, TALA (with fused-bmm absorption), 1D Depth Curriculum + Top-64 KL
├── cartridges/   # SplitPassBus, Vault v1/v2, LifelongRFFSleep, Warp, TTT-RSI, DirectKVBank & W2W translators
├── routers/      # Pass1SkillRouter, TokenVaultGate (Soft 3-Class), CosineTopKRouter
└── format/       # Binary .hstream container (FP16 & S2_K 2-bit)
tests/            # Fast CPU invariant & equivalence test suite (CI-verified)
scripts/          # Standalone zero-pickle reproductions, CPU toy proofs & Modal GPU benchmarks
docs/             # Empirical findings table, GPU & training runbooks
```

---

## Citation

If you build upon or reference this work, please cite our preprint ([Zenodo DOI `10.5281/zenodo.25014349`](https://zenodo.org/records/25014349)) or [CITATION.cff](CITATION.cff):

```bibtex
@misc{cardella2026hydrastream,
  author       = {Cardella, Ulises},
  title        = {HydraStream Cartridges: Sub-Megabyte Hot-Pluggable, Composable, and Statically Audited Neural Modules for Frozen Production LLMs},
  year         = {2026},
  doi          = {10.5281/zenodo.25014349},
  url          = {https://zenodo.org/records/25014349}
}
```
