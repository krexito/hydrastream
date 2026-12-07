# HydraStream

**Author:** Ulises Cardella ([@krexillo](https://x.com/krexillo) · [github.com/krexito](https://github.com/krexito))  
**License:** Non-Commercial Research License — see [LICENSE](LICENSE) *(commercial licensing available on request)*.

Modular neural architectures, pluggable memory/skill/speed cartridges, and zero-train cross-model weight transplantation for frozen and natively looped LLMs.

---

## Verified Highlights (GPU Benchmarks)

All metrics below are reproduced from Modal GPU (`L4` / `A10` / `L40S` / `H100` / `4× A100`) runs documented in [docs/PRIOR_FINDINGS.md](docs/PRIOR_FINDINGS.md).

| Pillar | Architecture / Module | Headline Verified Result | Repro Script |
| :--- | :--- | :--- | :--- |
| **1. TALA on Looped Swarm** | `TALACausalSelfAttn` (`hydrastream/core/hydrastream_2d.py`) + fused-`bmm` MLA-style absorption | **`13.71×` smaller KV cache** (`462 MB` vs `6.34 GB` @ `bs=64, L=2048`), **`-5.82` PPL** (`T=4 k=2`) & **`-11.41` PPL** (`T=1 k=0` draft), **`1.94×` faster decode** (`984.7` vs `507.3 tok/s`, flat `65 ms/step`) | `scripts/modal_tala_hydrastream_ab.py`, `scripts/modal_tala_decode_bench.py` |
| **2. 2D Elastic `HydraStream-2D` & `Swarm`** | `HydraStream2DModel` + `1D Depth Curriculum (T=1→2→4)` + `Cooldown-Only Top-64 KL` | Beats Looped MatFormer **`9/9` cells**; Curriculum **`1.75×` faster** & **`-31.3` PPL** vs flat `T=4`; lossless `Beam-Tree` self-speculative decode **`2.08×`** (`4.27 tok/v`, 0 extra weights) | `hydrastream/core/curriculum.py` |
| **3. Zero-Train Cross-Model Weight Transplant (*Plato's Key* & 3-LLM Universal Bus)** | `DirectKVBank` + Orthogonal Procrustes / DoublePlatonic (`hydrastream/cartridges/translator.py`) | **0 grad steps on target LLM:** `Qwen2.5-1.5B (151k) → SmolLM2-1.7B (49k)` hits **`79.4%` full-vocab** (`Base 0.94%`); **3-LLM Transitive Bus** (`Qwen → SmolLM2 → TinyLlama 32k`, A & C never meet) hits **`100%` Entity Top-1** & **`83.8%` restr. / `63.1%` full-vocab** (`Base 0.0%`); `GSM8K` zero-train skill transplant lifts `Qwen2.5-0.5B` **`32.5% → 40.8%`** (`p=0.0213`) | `scripts/toy_weight_translator.py`, `scripts/toy_universal_bus.py`, `scripts/modal_w2w_*.py` |
| **4. `HydraStream-Vault v1` & `Multi-Vault`** | `Block0 → 256-slot SharpKVMemoryBank → Block1` (`7.38 MB`) + `12 KB` Soft 3-Class Token Router | Trained **only on 1-hop atomic facts** of an unseen fictional world on frozen `Ouro-2.6B`: **`100%`** 1-hop, **`100%`** 2-hop, **`66.7%`** 2-entity sum, **`87.5%`** 3-hop (**nearly `2×` Oracle-RAG `45.8%`**); disjoint vaults compose mid-sentence to match Oracle-RAG | `hydrastream/cartridges/vault.py`, `hydrastream/routers/token_gate.py` |
| **5. `HydraStream-Vault v2` (1M-Token Pluggable Memory OS)** | 4-Layer Hot-Plug Memory: **L1** `285 KB` OHEM Salience (`H9b`) + **L2** `66 MB` 1M-Slot InfoNCE 2-Bit (`P27`) + **L3** `2 KiB` HLL & `RecSA` (`P30`) + **L4** `48 KB` Sleep Consolidation (`P31`) | **`100.0%` recall @ `1,048,576` (1M) tokens** (`0.0` FP, `259 ms`, **`2.50 GB` flat O(1) VRAM**) & `100%` `32` multi-needles @ `128K`; **`1,000,000` slots in `66 MB` VRAM** (`87.6%` Top-1 / `99.1%` Top-32, **`0.0%` degradation `100K→1M`**, `0.067 ms/query`); **`0.04%` MRE global counting @ `1M`** in `2 KiB` + **`1.000` `RecSA` cos @ `65K`**; **`0%→100%` post-eviction recall** after `4.05 s` offline sleep (`48.4 KB`, `+0.098` prose PPL) | `scripts/colab_h9b_1m_hardneg_salience.py`, `scripts/colab_p27_infonce_2bit_1m_slots.py`, `scripts/colab_p30_recsa_hll_1m_global_synthesis.py`, `scripts/colab_p31_sleep_consolidation_zvault.py` |
| **6. Label-Free `TTT-HydraStream-RSI`** | Shared-Read GRPO (`0.000000` ref diff, `1.94×` less VRAM, `2.7–3.5×` faster updates than LoRA) | **0 labels, 0 verifier:** `Qwen2.5-3B` GSM8K **`27.5% → 67.5%`** (`+40 pts` in `10.18 s`, `4.53×` faster than `maj@8`); `Ouro-2.6B` MATH-500 **`8.8% → 31.25%`** (>2× 7B Teacher SFT) & MBPP **`70% → 75%`**; `Llama-3.2-3B-Inst` MATH-500 **`25.0% → 31.25%`** | `hydrastream/cartridges/ttt_rsi.py` |
| **7. `HydraStream-Warp` & `.hstream` Format** | `4.16 MB` `Attn`-only Pass `4 → 2` Warp + `S2_K` 2-bit binary container (`hydrastream/format/hstream.py`) | **`1.56×–1.90×`** physical speedup on `Ouro-2.6B` matching `P4` (`75.0%`); `.hstream` compresses cartridges **`6.8–7.2×`** (`668–953 KB`, `10–17 ms` GPU unpack) | `hydrastream/cartridges/warp.py`, `hydrastream/format/hstream.py` |

---

## `HydraStream-Vault v2` — 1M-Token Pluggable Memory OS (`v0.2.0`)

Scaling `HydraStream-Vault` **`3,906×`** from `256` slots to **`1,000,000` slots** via 4 hot-pluggable, zero-core-modification layers (`0.000000` drift when unplugged):

| Layer | Module / Script | Footprint | Verified A100 Result |
| :--- | :--- | :---: | :--- |
| **L1 — Streaming Salience** | `scripts/colab_h9b_1m_hardneg_salience.py` | `285.3 KB` (`.hstream` 2-bit) | **`100.0%` (`5/5`) @ `256K / 512K / 1,048,576` tokens**, **`0.0` FP**, `259.1 ms`, **`2.50 GB` flat O(1) VRAM**; **`100.0%`** on `16` (`48/48`) & `32` (`96/96`) simultaneous needles @ `128K` |
| **L2 — Million-Slot 2-Bit Bank** | `scripts/colab_p27_infonce_2bit_1m_slots.py` | `66.0 MB` (`uint8` 2-bit, `46.5×`) | **`1,000,000` real-manifold slots** under noisy queries (`cos ~ 0.85`): **`85.2%` Top-1 (`87.6%` w/ `QuIVer` Top-32) / `97.6%` Top-8 / `99.1%` Top-32** in **`0.067 ms/query`** — **`0.0%` degradation from `100K → 1M`** |
| **L3 — Global Count & Synthesis** | `scripts/colab_p30_recsa_hll_1m_global_synthesis.py` | `2.0 KiB` HLL + `O(log L)` pyramid | **`0.04%` MRE** on `1,000,000` streaming records (`50,020.7` vs `50,000`, `0.0` permutation diff vs `99.94%` Sparse Top-32); **`RecSA` @ `65K` = `1.0000` cos** (`0.0` MSE vs `0.551` Sparse Top-32) |
| **L4 — Offline Sleep Consolidation** | `scripts/colab_p31_sleep_consolidation_zvault.py` | `48.4 KB` (2-bit permanent) | Distills episodic `z-Vault` facts into permanent weights (`prose_kl=1.0`) in **`4.05 s`** -> **`0.0% → 100.0%` (`32/32`) recall AFTER full `z-Vault` eviction** (`prose_ppl` `10.591 → 10.689`) |
| **L4+ — Lifelong Replay-Free Sleep (`v0.3.0`)** | `hydrastream/cartridges/lifelong_sleep.py` (`LifelongRFFSleep`, `MultiVolumeLifelongSleep`, SafeTensors) | **`24.8 KB` / `1K` facts** (`483.8 KB` / `5K` facts w/ router) | **Closed-form Bochner RFF + Null-Space `BetaEdit` + Parameter-Free Rayleigh Gate (`0` replay, `+0.0000` WikiText-2 `dPPL`, `0.0` unplugged diff):** **`100.0%`** 5 nights (`160` facts, `121.6 ms`, `P36c`); **`97.10%`** 20 nights (`1,000` facts, `100%` Night-1 & `100%` Night-21 Overwrite / `0%` Stale in `24.8 KB`, `P41b`); **`92.86%`** across **`100` nights (`5,000` facts, `99.84%` routing)** in `483.8 KB` (`P42`); **`92.90%`** on **`Llama-3.1-8B-Instruct`** (`99`-class Open-Vocab, `100%` Overwrite, `P44b`); **`100.0%` 2-Hop & `93.75%` 3-Hop** across 3 disjoint nights (`0%` control, `0` intermediate tokens, `123.8 KB`, `P47b`) |
| **E2E Real-LLM Audit (`Qwen2.5-1.5B`)** | `scripts/colab_vault_v2_e2e_qwen_audit.py` | `1.29 MB` L2 / `0` slots post-sleep | Decoupled `Read@L4 → Write@L28` over full `151,936`-token vocab: **`100.0%`** Live L2 (`20,032` slots, **`+0.0000` `dPPL`**) and **`100.0%`** Post-Sleep after full eviction (`0.000000` unplugged diff) |

### Quick Python API (`HydraStreamVaultV2`)

```python
from hydrastream.cartridges import HydraStreamVaultV2, LifelongRFFSleep, MultiVolumeLifelongSleep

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

### Quick CPU Verification of `HydraStream-Vault v2` (~10s total)

```bash
python scripts/colab_h9b_1m_hardneg_salience.py --smoke-cpu
python scripts/colab_p27_infonce_2bit_1m_slots.py --smoke-cpu
python scripts/colab_p30_recsa_hll_1m_global_synthesis.py --smoke-cpu
python scripts/colab_p31_sleep_consolidation_zvault.py --smoke-cpu
```

---

## Quickstart & Local Verification (CPU, ~4s)

Verify all architectural invariants (core stream bit-exactness, TALA KV cache equivalence & `13.71×` compression, MLA-style absorbed decode, Vault/Warp zero-init identity, Soft/Hard/Cosine routers, `.hstream` 2-bit roundtrip, and Weight-to-Weight translators) locally on CPU:

```bash
git clone https://github.com/krexito/hydrastream.git
cd hydrastream
pip install -e ".[dev]"
python -m pytest -q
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

## Repository Structure

```text
hydrastream/
├── core/         # HydraStream-2D, Swarm, TALA (with fused-bmm absorption), 1D Depth Curriculum + Top-64 KL
├── cartridges/   # SplitPassBus, Vault, Warp, TTT-RSI, DirectKVBank & W2W/DoublePlatonic translators
├── routers/      # Pass1SkillRouter, TokenVaultGate (Soft 3-Class), CosineTopKRouter
└── format/       # Binary .hstream container (FP16 & S2_K 2-bit)
tests/            # Fast CPU invariant & equivalence test suite
scripts/          # Reproducible CPU toy proofs & Modal GPU benchmark scripts
docs/             # Empirical findings table, GPU & training runbooks
```

---

## Citation

If you build upon or reference this work, please cite [CITATION.cff](CITATION.cff):

```bibtex
@software{cardella2026hydrastream,
  author       = {Cardella, Ulises},
  title        = {HydraStream: 2D Elastic Looped Swarm Transformers, Plug-in KV Vaults, Label-Free TTT-RSI, and Zero-Train Cross-Model Weight Transplantation},
  year         = {2026},
  version      = {0.1.0},
  url          = {https://github.com/krexito/hydrastream}
}
```
