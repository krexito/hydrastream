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
| **4. `HydraStream-Vault` & `Multi-Vault`** | `Block0 → 256-slot SharpKVMemoryBank → Block1` (`7.38 MB`) + `12 KB` Soft 3-Class Token Router | Trained **only on 1-hop atomic facts** of an unseen fictional world on frozen `Ouro-2.6B`: **`100%`** 1-hop, **`100%`** 2-hop, **`66.7%`** 2-entity sum, **`87.5%`** 3-hop (**nearly `2×` Oracle-RAG `45.8%`**); disjoint vaults compose mid-sentence to match Oracle-RAG | `hydrastream/cartridges/vault.py`, `hydrastream/routers/token_gate.py` |
| **5. Label-Free `TTT-HydraStream-RSI`** | Shared-Read GRPO (`0.000000` ref diff, `1.94×` less VRAM, `2.7–3.5×` faster updates than LoRA) | **0 labels, 0 verifier:** `Qwen2.5-3B` GSM8K **`27.5% → 67.5%`** (`+40 pts` in `10.18 s`, `4.53×` faster than `maj@8`); `Ouro-2.6B` MATH-500 **`8.8% → 31.25%`** (>2× 7B Teacher SFT) & MBPP **`70% → 75%`**; `Llama-3.2-3B-Inst` MATH-500 **`25.0% → 31.25%`** | `hydrastream/cartridges/ttt_rsi.py` |
| **6. `HydraStream-Warp` & `.hstream` Format** | `4.16 MB` `Attn`-only Pass `4 → 2` Warp + `S2_K` 2-bit binary container (`hydrastream/format/hstream.py`) | **`1.56×–1.90×`** physical speedup on `Ouro-2.6B` matching `P4` (`75.0%`); `.hstream` compresses cartridges **`6.8–7.2×`** (`668–953 KB`, `10–17 ms` GPU unpack) | `hydrastream/cartridges/warp.py`, `hydrastream/format/hstream.py` |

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
