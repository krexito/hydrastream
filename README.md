# HydraStream

**Testing KV cache compression?** [Install the standalone KV-Comp 2.0.0b3 beta](addons/kv-comp/README.md) for Qwen testing, known limitations and benchmark guidance. The v0.5.0 results below describe the previous implementation.

[![CI & Security Guard](https://github.com/krexito/hydrastream/actions/workflows/ci.yml/badge.svg)](https://github.com/krexito/hydrastream/actions/workflows/ci.yml)
[![Preprint 1 DOI](https://img.shields.io/badge/Zenodo_Cartridges-10.5281%2Fzenodo.25014349-blue)](https://zenodo.org/records/25014349)
[![Preprint 2 DOI](https://img.shields.io/badge/Zenodo_IndexKV_%26_Sleep-10.5281%2Fzenodo.25181020-blue)](https://zenodo.org/records/25181020)
[![Zero Pickle](https://img.shields.io/badge/Serialization-SafeTensors_Only-brightgreen)](SECURITY.md)
[![License: AGPL v3](https://img.shields.io/badge/License-AGPL_v3-blue.svg)](LICENSE)

**0-training dense KV-cache compression, `1M`-token external memory, replay-free sleep consolidation, and hot-pluggable neural cartridges for frozen LLMs — SafeTensors-only, zero base-model drift when unplugged.**

**Author:** Ulises Cardella ([@krexillo](https://x.com/krexillo) · [github.com/krexito](https://github.com/krexito))  
**Preprints:** [HydraStream Cartridges (`10.5281/zenodo.25014349`)](https://zenodo.org/records/25014349) · [IndexKV & LifelongRFFSleep (`10.5281/zenodo.25181020`)](https://zenodo.org/records/25181020)  
**License:** [GNU AGPLv3](LICENSE) *(OSI-approved open-source; commercial dual-licensing available on request)*.

---

## Verified Highlights (10-Second Scan)

Every headline result below was measured on GPU against matched baselines with **zero base-model drift when unplugged (`0.000000` diff)** and **100% SafeTensors serialization (zero `pickle`, zero `weights_only=False`, CI-enforced)**:

- **0-Training `100%` Dense KV-Cache Compression (`hydrastream-kv-comp`, `v0.5.0`):** Drop-in `transformers.Cache` (`5s` closed-form calibration, zero token eviction, zero weight patching). At **`4.09×` GQA (`20.4×` MHA)** on `Qwen2.5-14B-Instruct-1M`, it holds **`85.4%`** vs `89.6%` BF16 on `NVIDIA RULER-32K` (`95.3%` retention) and scores **`24.4`** vs `17.4` BF16 F1 on `THUDM/LongBench` (**`+7.0`** over uncompressed BF16). On `Qwen2.5-7B-Instruct` (`4.04×`), it scores **`72.9%`** `RULER-32K` where textbook `KIVI-4b` (`3.56×`) collapses to **`6.2%`**, while preserving `JSON-16K` (`100%`), `MBPP` (`56%`), `MMLU` (`66.7%`), and `ARC-C` (`90%`).
- **`1M`-Token External Document QA in `1–5 MB` (`IndexKV`, `v0.4.0`):** Zero-training SafeTensors index hitting **`50.0%`** on `LongBench-v2` (`538.5K` avg, `Qwen2.5-14B`, `2×` blind baseline), **`85.0%`** on `RULER-SQuAD 1M`, **`93.8%`** on `RULER-VT 3-Hop 1M`, and **`75.0%`** on zero-keyword `NoLiMa 128K`.
- **Replay-Free Lifelong Consolidation (`LifelongRFFSleep` & `Vault v2`):** Consolidates **`100` nights / `5,000` facts** with **`92.9%`** recall, **`0` replay**, and **`+0.0000`** prose PPL drift (`24.8 KB / 1K` facts), plus **`100%`** cross-night 2-hop and **`93.8%`** 3-hop recall; `Vault v2` hits **`100%`** recall over `1,048,576` unique WikiText-103 tokens on a single L4 (`7.8 GB` VRAM).
- **O(1) `2.5-bpw` Lexical Memory (`HydraVault v3`, `v0.4.2`):** `6.4×` smaller than BF16 Engram, beating equal-size BF16 Engram by **`-0.598` PPL** and tying a `4.26×` larger BF16 table, with **`100%`** exact / **`90.6%`** paraphrase Zero-SGD hot-plug.
- **Tiny Plug-In Skills (`< 5 MB`):** `AsyncTool` (`3.31 MB`) lifts frozen `Qwen2.5-1.5B` from **`0% → 100% (24/24)`** valid parallel async tool calls in `31.7 s` on L4; `HydraStream Warp` (`4.16 MB`, `668–953 KB` `.hstream`) gives **`1.56×–1.90×`** physical speedup on looped `Ouro-2.6B` (`Pass 4 → 2`, matching Pass-4 `75.0%`).

---

## What's Inside (Pick What You Need)

| Module | What it does (plain English) | Typical Size | Verified GPU Result | Code / Repro |
| :--- | :--- | :---: | :--- | :--- |
| **`hydrastream-kv-comp`** (`v0.5.0`) | **100% DENSE** real KV-cache compression (`INT4-g32` / `FP8` + `W_hot=512`) for frozen LLMs — `0` training, `5s` calibration, zero token dropping | **~48 MB** calibrator (`.safetensors`) | **`4.09×` GQA (`20.4×` MHA)** on `Qwen2.5-14B-1M`: **`85.4%`** `RULER-32K` (`95.3%` BF16), **`24.4`** `LongBench` (**`+7.0`** vs BF16); **`72.9%` vs `6.2%` `KIVI-4b`** on `7B` | [code](hydrastream/kv_compress.py) · [demo](examples/quickstart_kv_compress.py) |
| **`IndexKV`** (`v0.4.0`) | Gives any frozen LLM `1M`-token document QA without retraining or huge KV VRAM | **1–5 MB** | **`50.0%`** `LongBench-v2` (`538K`, `14B`, `2×` baseline), **`85.0%`** `RULER-SQuAD 1M`, **`93.8%`** `3-Hop 1M`, **`75.0%`** `NoLiMa 128K` | [code](hydrastream/cartridges/one_million_context.py) |
| **`HydraVault v3`** (`v0.4.2`) | O(1) `2.5-bpw` lexical memory (`6.4×` smaller than BF16 Engram) + anisotropy-calibrated Spherical IVF Zero-SGD hot-plug | **25–38 MB** | **`-0.598` PPL** vs equal-size BF16 Engram; ties **`4.26×` larger** BF16 Engram; **`100%`** exact / **`90.6%`** paraphrase hot-plug | [code](hydrastream/cartridges/vault_v3.py) · [cpu demo](scripts/demo_hydravault_v3.py) |
| **`Vault v2` & `LifelongRFFSleep`** (`v0.3.0`) | Persistent `1M`-slot 2-bit memory + closed-form replay-free offline sleep consolidation | **25 KB–66 MB** | **`100%`** recall @ `1M` WikiText-103 (`7.8 GB` VRAM); **`92.9%`** across `100` replay-free nights (`+0.0000` dPPL, `24.8 KB / 1K` facts) | [vault](hydrastream/cartridges/vault_v2.py) · [sleep](hydrastream/cartridges/lifelong_sleep.py) · [repro](scripts/repro_vault_v2_public.py) |
| **`AsyncTool`** (`v0.4.1`) | Teaches small frozen LLMs (`1.5B–7B`) to run parallel, non-blocking tool calls | **3.31 MB** | **`0% → 100% (24/24)`** valid async parallel fan-out on `Qwen2.5-1.5B` in `31.7 s` on L4 | [code](hydrastream/cartridges/async_tools.py) · [repro](scripts/kaggle_async_tool_cartridge_qwen15b.py) |
| **`HydraStream Warp`** | Compresses multi-pass looped LLM reasoning (`Pass 4 → 2`) into a tiny plug-in + 2-bit `.hstream` container | **4.16 MB** (`668–953 KB` `.hstream`) | **`1.56×–1.90×`** physical speedup on `Ouro-2.6B` matching Pass-4 quality (**`75.0%`**); `.hstream` shrinks cartridges **`6.8–7.2×`** (`10–17 ms` GPU unpack) | [warp](hydrastream/cartridges/warp.py) · [hstream](hydrastream/format/hstream.py) |
| **`HydraStream-2D`** *(In Research)* | Next-generation native architecture *(details under active R&D)* | — | *In research — coming in a future release* | — |

---

## Quickstart (CPU, ~5 seconds)

Clone, install, and run the full local test suite + 1M-token smoke test with zero downloads:

```bash
git clone https://github.com/krexito/hydrastream.git
cd hydrastream
pip install -e ".[dev]"
python -m pytest -q
python scripts/repro_vault_v2_public.py --cpu-smoke
python scripts/demo_hydravault_v3.py
```

### Reproduce the 1M-Token Public GPU Benchmark (Single L4 / A100, Zero Token Required)

```bash
python scripts/repro_vault_v2_public.py --model Qwen/Qwen2.5-1.5B --seq-len 1048576
```

### Reproduce `AsyncTool` on a Free T4 / L4

```bash
python scripts/kaggle_async_tool_cartridge_qwen15b.py --out-dir runs/async_tool_qwen15b
```

---

## Minimal Python Examples

### 0. Compress Real Dense KV-Cache `4×` in 5 Seconds (`hydrastream-kv-comp`, 100% DENSE, 0 Training)

Drop-in `transformers.Cache` with **real packed `uint8` INT4-g32 or `float8_e4m3fn` VRAM storage**, exact RoPE inversion/re-application, **zero weight patching**, **zero pickle (`SafeTensors` only)**, and a **100% dense `w_hot=512` BF16 recent-token tail** (zero tokens are ever dropped):

```python
from hydrastream.kv_compress import HydraKVConfig, calibrate_kv_compressor, HydraDenseKVCache

# 5-second closed-form Soft-Q/W_O SVD + Adaptive Rank + Walsh-Hadamard calibration (0 training)
cal = calibrate_kv_compressor(model, tokenizer, HydraKVConfig(precision="int4", w_hot=512))
cal.save("qwen_kv_calibrator.safetensors")  # 100% pickle-free SafeTensors

# Standard HuggingFace generation — zero monkey-patching of model weights!
cache = HydraDenseKVCache(cal)
out = model.generate(**inputs, past_key_values=cache, max_new_tokens=256)
print(f"Real KV VRAM: {cache.memory_bytes()/1e6:.1f} MB ({cache.compression_ratio():.2f}x vs BF16)")
```

- **Two built-in modes:** `precision="int4"` (`~4.0×` GQA / `20–28×` MHA, maximum VRAM savings) and `precision="fp8"` (`~2.8×` GQA, `31.5 dB` SQNR for math-heavy workloads).
- **Verified GPU Benchmarks (100% DENSE, 0 training):**
  - **`Qwen2.5-14B-Instruct-1M` (`4.09×` GQA):** `NVIDIA RULER-32K` **`85.4%`** vs `89.6%` BF16 (`95.3%`, exact tie on 5/6 tasks) | Real `THUDM/LongBench` F1 **`24.4`** vs `17.4` BF16 (**`+7.0` over uncompressed BF16!**).
  - **`Qwen2.5-7B-Instruct` (`4.04×` GQA, `13.2 GB` @ `1M` vs `60.1 GB` BF16):** `RULER-32K` **`72.9%`** vs `79.2%` BF16 (textbook `KIVI-4b` at `3.56×` collapses to **`6.2%`**) | `LongBench` **`18.2–30.3`** vs `20.8` BF16 (`KIVI-4b` = **`4.1`**).
  - **`Llama-3.1-8B-Instruct` (`4.92×` / `7.06×` GQA):** **`11/11`** Passkey (`4K–64K`) + **`2-Hop PASS/PASS`**.
  - **Collateral Damage Audit (`Qwen2.5-7B-Instruct`, `4.04×`):** `JSON-16K` **`100%`** (vs `83.3%` Base), `MBPP Pass@1` **`56%`** (vs `52%`), `MMLU` **`66.7%`** (vs `63.3%`), `ARC-C` **`90%`** (vs `88%`), `Multi-Turn 2K` **`100%`**, `Anti-Hallucination 16K` **`100%`**, `Long-512` fluency `97.8%` distinct 4-grams (zero loops).
  - *Honest limitation:* On `7B`, multi-step `GSM8K` word problems buried inside `16K` of compressed `INT4` text score **`65%` vs `85%`** BF16 (intrinsic `21.3 dB` `INT4` noise floor on `7B`); use `precision="fp8"` (`31.5 dB`) for math-critical long-context workloads.

### 1. Query a 1M-Token Document (`IndexKV`, Zero Training)

```python
from hydrastream.cartridges import (
    OneMillionContextCartridge,
    OneMillionContextConfig,
    build_autobit_kv_schedule,
    calibrate_autobit_kv,
)

cfg = OneMillionContextConfig(
    d_model=base.config.hidden_size,
    vocab_size=base.config.vocab_size,
    span_size=128,
    top_k_spans=18,
    profile="fast",  # 1.0 MB per 1M tokens ("max" -> 4.0 MB)
)
cart = OneMillionContextCartridge(cfg)

# Build and save a 1-bit SafeTensors index in O(1) VRAM
span_index = cart.index_document(base, doc_token_ids, sem_embs=passage_embs)
span_index.save_safetensors("doc_1m.safetensors")

# Optional: 1.8s calibration for compressed all-layer KV cache
sens_order, _ = calibrate_autobit_kv(base, cal_past_ids, cal_query_ids)
layer_bits = build_autobit_kv_schedule(sens_order, n_layers=base.config.num_hidden_layers, mode="autobit_3tier")

# Generate using real compressed KV cache (no prompt text concatenation)
gen_ids, stats = cart.generate_true_kv(
    base, query_ids, span_index, layer_bits=layer_bits, query_sem=query_emb, use_streaming=True
)
```

> *Honest scope:* `IndexKV` injects real KV cache for the top `1K–3.2K` retrieved/streaming tokens rather than holding all 1M dense KV tokens in VRAM simultaneously — ideal for QA, code, multi-hop retrieval, and temporal state updates, not whole-book global summarization.

### 2. Persistent Memory + Offline Consolidation (`Vault v2`)

```python
from hydrastream.cartridges import HydraStreamVaultV2

vault = HydraStreamVaultV2(d_model=1536, d_key=256)
vault.ingest(h_stream, entity_ids=ids)           # Stream facts into 2-bit memory
res = vault.query(q_hidden, top_k=8)             # Fast Top-k + global synthesis
count = vault.estimate_distinct()                # O(1) 2 KiB distinct-item estimate
vault.sleep_consolidate(fact_h, fact_y, prose_h, lm_head)  # Distill into permanent weights & evict
vault.save("memory_1m.safetensors")              # Zero-pickle SafeTensors I/O
```

---

## Full GPU Benchmarks & Research Deep Dive

Every number below was measured on GPU (`L4`, `A10`, `L40S`, `A100`, `H100`, `4× A100`) and is documented in [docs/PRIOR_FINDINGS.md](docs/PRIOR_FINDINGS.md).

<details>
<summary><strong>1. IndexKV Benchmarks (LongBench-v2, RULER 1M, NoLiMa, BABILong, LongBench v1)</strong></summary>

| External Benchmark | Frozen Base LLM | Blind `SWA-256` | **`HydraStream-IndexKV`** | Real Footprint / Latency |
| :--- | :--- | :---: | :---: | :---: |
| **`LongBench-v2 long (538.5K avg)`** (`N=24`) | `Qwen2.5-14B-Instruct` | `25.0%` | **`50.0%` (`Fast` Direct) / `45.8%` (`Max` CoT)** | **`2.69 MB` (`4.26 ms`, `168.3×` KV sparsity)** |
| **`LongBench-v2 overall (152K–538K)`** (`N=36`) | `Qwen2.5-14B-Instruct` | `19.4%` | **`38.9%` (`2.0×` Blind, `Fast`) / `36.1%` (`Max` CoT)** | `0.76–2.69 MB` index |
| **`RULER-SQuAD 1M`** (`N=20`, open-ended QA) | `Qwen2.5-1.5B-Instruct` | `25.0%` | **`85.0%`** (`Qwen3-0.6B` + `KIVI-4b` `3,787×`) | **`5.00 MB` index + `7.22 MB` KV (`3.66 ms`)** |
| **`RULER-VT 3-Hop 1M`** (`N=16`, variable chase) | `Qwen2.5-1.5B-Instruct` | `0.0%` | **`93.8%`** (`search_multihop`) | `~4 ms/hop` |
| **`NoLiMa 128K`** (zero-keyword semantic QA) | `Qwen2.5-1.5B-Instruct` | `25.0%` | **`75.0%`** (`Qwen3-0.6B` `1-Bit` + `KIVI-4b`) | `50.0%` zero-keyword span recall |
| **`BABILong 64K`** (`qa1` & `qa2`) | `Qwen2.5-1.5B-Instruct` | `0.0%` | **`58.3%` (`qa1`) / `58.3%` (`qa2`)** | `0` extra bytes (`Recency-Split` + episodic chain) |
| **`LongBench v1`** (`qasper` / `multifieldqa` / `hotpotqa`) | `Qwen2.5-1.5B-Instruct` | `7.2%` / `10%` / `4.8%` | **`18.5%` F1 / `50.0%` Sub / `22.2%` F1 (`45%` Sub)** | **`AutoBit-KV 5,502×` (`4.97 MB`) & `KIVI-4b`** |

</details>

<details>
<summary><strong>2. Vault v2 & Lifelong Replay-Free Sleep Benchmarks (1M Tokens / 100 Nights)</strong></summary>

| Layer | Footprint | Verified A100 / L4 Result | Script |
| :--- | :---: | :--- | :--- |
| **L1 — Streaming Salience** | 285 KB (2-bit) | **100.0% recall @ 256K / 512K / 1M tokens**, 0.0 FP, 259 ms, **2.50 GB flat O(1) VRAM** | [H9b](scripts/colab_h9b_1m_hardneg_salience.py) |
| **L2 — Million-Slot 2-Bit Bank** | 66.0 MB (46.5×) | **1,000,000 slots** under noisy queries: **85.2% Top-1 (87.6% QuIVer) / 99.1% Top-32** in **0.067 ms/query** (**0.0% drop 100K → 1M**) | [P27](scripts/colab_p27_infonce_2bit_1m_slots.py) |
| **L3 — Global Count & Synthesis** | 2 KiB + O(log L) | **0.04% MRE** on 1M streaming records; **RecSA @ 65K = 1.0000 cos** | [P30](scripts/colab_p30_recsa_hll_1m_global_synthesis.py) |
| **L4 — Offline Sleep** | 48.4 KB (2-bit) | Distills episodic Vault facts into permanent weights (`prose_kl=1.0`) in **4.05 s** → **0% → 100%** recall after full eviction | [P31](scripts/colab_p31_sleep_consolidation_zvault.py) |
| **L4+ — Lifelong Replay-Free Sleep** | 24.8 KB / 1K facts | Closed-form Bochner RFF + Null-Space `BetaEdit` + Rayleigh Gate (**0 replay, +0.0000 dPPL**): **97.1%** (20 nights), **92.9%** (100 nights / 5K facts), **100% 2-Hop & 93.8% 3-Hop** | [lifelong](hydrastream/cartridges/lifelong_sleep.py) |
| **Public 1M Held-Out Repro** | Zero Pickle / Zero Token | Standalone repro on `Qwen/Qwen2.5-1.5B` over **1,048,576 unique WikiText-103 tokens** (L4, ~2 min): **100.0%** L1 recall, **0.0225%** FP, **100.0%** L2 Top-1, **7.80 GB** VRAM | [repro_1m](scripts/repro_vault_v2_public.py) |

</details>

<details>
<summary><strong>3. AsyncTool Parallel Tool-Calling Benchmarks (v0.4.1)</strong></summary>

Enables small frozen local LLMs (`1.5B–7B`) to fire concurrent non-blocking tool calls (`<tool_spawn>`), wait selectively (`<tool_wait ids="all|any|t1,t2"/>`), cancel slow redundant tasks (`<tool_cancel>`), and handle out-of-order `<tool_result>` arrivals:

| Mode (`Qwen2.5-1.5B-Instruct` frozen, `N=24` held-out, `NVIDIA L4`) | Valid Async Protocol | True Parallel Fan-Out (`>= 2` concurrent) | Prose Guard PPL |
| :--- | :---: | :---: | :---: |
| **`base_frozen`** (unplugged) | `0.0%` (`0/24`) | `0.0%` (`0/24`) | `7.296` |
| **`+ AsyncToolCartridge` (`3.31 MB`, `31.7 s` train, `kl=1.0`)** | **`100.0%` (`24/24`)** | **`100.0%` (`24/24`)** | `7.763` (`+0.47`) |

> *Audit note:* [kaggle_async_tool_cartridge_qwen15b.py](scripts/kaggle_async_tool_cartridge_qwen15b.py) audits both strictly disjoint in-distribution prompts (`split="eval_id"`, `0%` prompt overlap with `train`) and unseen-tool prompts (`ood_tools=True`) with fresh per-sample runtime values and tool I/O `tool_speedup_x` measured separately from LLM decode time.

</details>

<details>
<summary><strong>4. Research Pillars: Cross-Model Transplant, TTT-RSI, Warp & Active R&D</strong></summary>

| Pillar | Module | Headline Verified Result | Repro |
| :--- | :--- | :--- | :--- |
| **HydraStream-2D** | Next-gen native architecture | *In active research — architecture details & scale-up benchmarks withheld until publication* | — |
| **Zero-Train Cross-Model Transplant** | `DirectKVBank` + Orthogonal Procrustes (*Plato's Key*) | **0 grad steps on target LLM:** Qwen2.5-1.5B → SmolLM2-1.7B hits **79.4% full-vocab** (Base 0.94%); **3-LLM Transitive Bus** (Qwen → SmolLM2 → TinyLlama) hits **100% Entity Top-1** & **83.8% restr. / 63.1% full-vocab**; GSM8K skill lifts Qwen2.5-0.5B **32.5% → 40.8%** (p=0.0213) | [platos_key](scripts/modal_w2w_platos_key_cross_family.py) · [bus_3llm](scripts/modal_w2w_universal_bus_3llm.py) · [gsm8k](scripts/modal_w2w_gsm8k_transplant.py) *(CPU toys: [w2w](scripts/toy_weight_translator.py), [bus](scripts/toy_universal_bus.py))* |
| **Vault v1 & Multi-Vault** | Interleaved `SharpKVMemoryBank` (7.38 MB) + 12 KB Soft Router | Trained **only on 1-hop atomic facts** on frozen Ouro-2.6B: **100%** 1-hop, **100%** 2-hop, **66.7%** 2-entity sum, **87.5%** 3-hop (**nearly 2× Oracle-RAG 45.8%**) | [vault](hydrastream/cartridges/vault.py), [router](hydrastream/routers/token_gate.py) |
| **Label-Free TTT-RSI** | Shared-Read GRPO (0.000000 ref diff, 1.94× less VRAM) | **0 labels, 0 verifier:** Qwen2.5-3B GSM8K **27.5% → 67.5%** (+40 pts in 10.2 s, 4.53× faster than maj@8); Ouro-2.6B MATH-500 **8.8% → 31.25%** & MBPP **70% → 75%**; Llama-3.2-3B MATH-500 **25.0% → 31.25%** | [ttt_rsi](hydrastream/cartridges/ttt_rsi.py) |
| **Warp & `.hstream` Format** | 4.16 MB Attn-only Pass 4→2 Warp + 2-bit `.hstream` | **1.56×–1.90×** physical speedup on Ouro-2.6B matching P4 (**75.0%**); `.hstream` compresses cartridges **6.8–7.2×** (668–953 KB, 10–17 ms GPU unpack) | [warp](hydrastream/cartridges/warp.py), [hstream](hydrastream/format/hstream.py) |

</details>

---

## Glossary & Credits (External Methods Built Upon)

HydraStream builds on and compares against published techniques and benchmarks from the open ML community:

- **SafeTensors** ([Hugging Face `safetensors`](https://github.com/huggingface/safetensors)) — Memory-safe, zero-pickle tensor format that prevents arbitrary code execution when loading weights.
- **KIVI** ([Liu et al., ICML 2024](https://arxiv.org/abs/2402.02750)) — Tuning-free asymmetric KV-cache quantization (per-channel Keys, per-token Values) used as a baseline and inside `IndexKV`.
- **Attention Sinks / StreamingLLM** ([Xiao et al., ICLR 2024](https://arxiv.org/abs/2309.17453)) — Keeping the first few tokens ("sinks") in FP16 so compressed/sliding KV caches stay stable.
- **GRPO** ([Shao et al., DeepSeekMath 2024](https://arxiv.org/abs/2402.03300)) — Group Relative Policy Optimization (critic-free RL) adapted into the Shared-Read `TTT-RSI` loop.
- **Random Fourier Features / Bochner RFF** (Rahimi & Recht, NeurIPS 2007) — Closed-form kernel feature maps used in `LifelongRFFSleep` for replay-free continual memory consolidation.
- **HyperLogLog** (Flajolet et al., 2007) — Classic `O(1)`-memory algorithm for counting distinct items in a stream (`Vault v2` Layer 3).
- **Orthogonal Procrustes & Platonic Representations** (Schönemann, 1966; [Huh et al., ICML 2024](https://arxiv.org/abs/2405.07987)) — Orthogonal subspace alignment motivating the zero-train cross-model cartridge translator (*Plato's Key*).
- **External Benchmarks:** **LongBench / LongBench-v2** ([THUDM/LongBench](https://github.com/THUDM/LongBench)), **RULER** ([Hsieh et al., 2024](https://arxiv.org/abs/2404.06654)), **NoLiMa** ([Modarressi et al., 2025](https://arxiv.org/abs/2502.05167)), and **BABILong** ([Kuratov et al., NeurIPS 2024](https://arxiv.org/abs/2406.10149)).

---

## Security

See [SECURITY.md](SECURITY.md): all public cartridges serialize via **SafeTensors** (zero pickle), GitHub Actions CI automatically bans `weights_only=False` and `HF_TOKEN` prompts on `main`, and the core library makes zero outbound network calls.

## Repository Structure

```text
hydrastream/
├── kv_compress.py  # 4x 100% dense KV-cache compression (0 training, v0.5.0)
├── core/           # Core research modules (in active R&D)
├── cartridges/     # IndexKV, Vault v1/v2/v3, LifelongRFFSleep, AsyncTool, Warp, TTT-RSI, W2W
├── routers/        # Token-level & pass-1 cartridge routers
└── format/         # Binary .hstream container (FP16 & 2-bit)
tests/              # Fast CPU test suite (CI-verified)
examples/           # Ready-to-run quickstarts
scripts/            # Standalone zero-pickle reproductions, CPU toy proofs & GPU benchmarks
docs/               # Full empirical findings table, GPU & training runbooks
```

## Citation

If you build upon or reference this work, please cite the relevant Zenodo preprint ([`10.5281/zenodo.25014349`](https://zenodo.org/records/25014349) or [`10.5281/zenodo.25181020`](https://zenodo.org/records/25181020)) or [CITATION.cff](CITATION.cff):

```bibtex
@misc{cardella2026hydrastream,
  author       = {Cardella, Ulises},
  title        = {HydraStream Cartridges: Sub-Megabyte Hot-Pluggable, Composable, and Statically Audited Neural Modules for Frozen Production LLMs},
  year         = {2026},
  doi          = {10.5281/zenodo.25014349},
  url          = {https://zenodo.org/records/25014349}
}

@misc{cardella2026indexkv,
  author       = {Cardella, Ulises},
  title        = {HydraStream-IndexKV and LifelongRFFSleep: Million-Token External Memory and Replay-Free Sleep Consolidation for Frozen LLMs},
  year         = {2026},
  doi          = {10.5281/zenodo.25181020},
  url          = {https://zenodo.org/records/25181020}
}
```
