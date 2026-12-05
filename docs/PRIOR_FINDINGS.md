# HydraStream — Prior Verified Findings (Distilled from `WEIGHT-SPACE-INDEX`)

Every number below was measured on GPU (Modal L4 / A10G / L40S / H100 or `4× A100-80GB`) with paired bootstrap 95% CIs where applicable.

---

## 1. Core Architecture: `HydraStream-2D` & `HydraStream-2D-Swarm` (From Scratch)

| Experiment | Scale / HW | Key Result | Status / Rule |
| :--- | :--- | :--- | :--- |
| **2D Elastic `HydraStream-2D` vs `Looped MatFormer`** | `39.4M` (`4L×T1..3`), Wiki-103, A100 | Beats MatFormer **`9/9` cells** (`-0.83` to `-1.71` PPL), `3.2×` speed span, `-41%` VRAM vs `12L` | **POSITIVE** (from-scratch only; post-hoc upcycling fails on `Qwen3.5-0.8B`, `53.5` vs `30.0` PPL) |
| **1D Depth Curriculum (`T=1→2→4`)** | `42.6M`, A10 | **`1.75×` faster** (`38.3k` vs `21.9k tok/s`), **`-31.3` PPL** vs flat `T=4` at `-43%` time (`-106` PPL at equal GPU time) | **POSITIVE** (keep 1D; 2D curriculum trails 1D `215.7` vs `196.9`) |
| **Cooldown-Only Top-64 Draft KL** | `42.6M` + `3B` L4 HW | Eliminates `+36` PPL tax (`213.8` vs `213.7`), lifts `α +10 pts` (`65.9%`), **`2.003×` (`70.7 tok/s`)** at 3B L4 | **POSITIVE** (NEVER enable Draft-KL from step 1) |
| **Native `50% T=1` Beam-Tree Self-Spec** | `42.6M` + `3B` L4 HW | `tree_W3_D6` (`M=19`, 0 extra weights): **`4.27 tok/v` (`+14–18%`)**, **`v_ratio = 1.00`** -> **`2.082×` (`73.5 tok/s`)** | **POSITIVE** (context-blind 1L UBTree head caps at `1.88 tok/v`: needs KV attention) |
| **Curriculum + Late Cooldown Rescues `Swarm`** | `K=4 top-2`, A10 | Flips flat `+24.8` PPL loss (`153.1`) into **`-5.91` PPL WIN over Dense `128.3`** (`122.4` PPL, `2.73×` faster) | **POSITIVE** |
| **`4× A100` Multi-GPU Scale-Up (`Dense 114M` vs `Swarm 143M`)** | `8L×T=2`, v1 `48m` + v2 `+75m` + KL | Code PPL **`3.845` Swarm beats Dense `3.851` w/ `-19%` tok**; ARC-E **`39.8/39.9%`**, Hella `34.5/31.8%`, BoolQ **`58.8/52.4%`** (>GPT-2 Small); Swarm `T1→T4` extrap `38.7→41.3%`; Self-Spec **`1.60×`/`2.36×`**; `0.0` core diff | **POSITIVE** |
| **`2.7B` `HydraStream-2D` H100 Pretrain Bench** | `1× H100`, `bs=4, L=2048` | Liger + FusedCE + compile: **`29,083 tok/s` (`459 TFLOP/s`, `1.44×`)**, **`28.1 GB` VRAM (`-48%` vs dense `54.5 GB`)** | **POSITIVE** (`54B` Chinchilla `~1.7d` on `8× H100` w/ Curriculum) |
| **3-Stream `HydraStream-2D` Library Bus (`h+z_base+z_lib`)** | Modal L4 | `CosineTopKRouter` + isolated books (`~10s` each) cut PPL **`7.28×` code** (`100%`) & **`3.28×` math** (`97.9%`) | **POSITIVE** |
| **Carved `HydraStream-2D` (`4L×T=2`)** | `42.6M`, A10G | **NEGATIVE at small scale** (`0%` carved at `λ=0.04`, soft gating hurt PPL `130.1` vs `128.3`) | **NEGATIVE** (save Carving for `>=12L` or cartridges) |
| **TALA (`TALACausalSelfAttn`, arXiv:2611.39694) on `Swarm`** | `60M` (`6L×T=4`), `24.6M` tok Wiki-103, L4 | **`13.71×` smaller KV (`35` vs `480 MB`; `462 MB` vs `6.34 GB` at `bs64×2048`)**, **`-5.82` PPL (`65.85` vs `71.67` at `T4k2`)**, **`-11.41` PPL (`89.56` vs `100.96` at `T1k0` draft)**, `α=76.0%` (`+0.6 pts`), **`1.94×` decode (`984.7` vs `507.3 tok/s` at `bs64×2048`, flat `65 ms/step`)** w/ fused-`bmm` absorption | **POSITIVE** (wins every 2D cell + decode speed + `13.71×` KV) |
| **Multi-Branch `Joint-KV` on `TALA` (`modal_mbt_joint_kv_tala_ab.py`, arXiv:2611.19800)** | `59.1M` (`1+2×2B+1`, `T=4`), `19.7M` tok Wiki-103, L4 | **`19.20×` smaller KV vs MHA (`25.0` vs `35.0 MB` TALA, `-28.6%`)**, **`+12.2%` faster decode (`773.1` vs `688.8 tok/s` at `bs32×320`)** w/ single-`bmm` multi-branch absorption, `-0.72M` params, `T4_k0 = 83.92` (`-0.18` WIN), `α=78.01%` (tied), `T4_k2 = 78.04` (`+0.77` vs `77.26` `tala_seq_6L`; beats `sep_kv` on draft `97.25` vs `98.35`) | **POSITIVE (Systems)** (stacks multiplicatively on TALA; save branching for `≥12L` or parallel branches/vaults) |

---

## 2. Pluggable Cartridges on Frozen Models (`Ouro-2.6B` & `Qwen2.5-3B`)

### A. Skill Cartridges, SFT, GRPO & Continual RSI
- **SFT Efficiency vs LoRA & Full SFT (`Ouro-2.6B`, `7.5k` GSM8K, `λ=1`, L40S):** `z_base` (`4.7 MB`) hits **`84%`** vs LoRA (`4.5 MB`) `81%`, **`3.16×` faster train (`346` vs `1095s`), `2.47×` less VRAM (`13.7` vs `33.8 GB`), `3.75×` faster than Full SFT (`1300s`)**.
- **Shared-Read Pure GRPO vs LoRA (`Ouro-2.6B`, L40S/A10):** `0.000000` ref diff, **`1.94×` less VRAM (`12.7` vs `24.7 GB`, LoRA OOMs on 24 GB A10)**, **`2.71–3.47×` faster policy updates**, pure-RL GSM8K `23.4% → 64.1%` (`+18.8` vs LoRA `45.3%`).
- **`SFT → GRPO` (`Ouro-2.6B`, `n=100` GSM8K, L40S):** Base `35%` → pure GRPO `71%` → SFT `84%` → **`SFT → GRPO` (`4.7 MB` ref, `7.1 s` updates) `86%`** (ARC `56%`, Wiki `16.29`).
- **Continual Multi-Skill Plug-In (`Qwen2.5-3B`, L40S):** `100%` L17 routing (`148/148`), **GSM8K `29.7 → 56.3%` + MBPP `45.0 → 53.3%` (`0.00%` forgetting, Wiki `14.11`)** vs sequential overwrite (`-21.9 pts` Math forgetting).
- **Scaled Pure GRPO MBPP (`Qwen2.5-3B`, `G=8`, frac asserts):** **`62.0%` (`+11.0 pts` vs Base `51%`, CI `[+3, +19]`, `14w/3l`)** @ `1,280` rollouts.
- **Compressed-Thought `HydraStream` (`Qwen2.5-3B`, GSM8K `n=80`):** **`2.04×` fewer tokens** (`142→70`, `1.29×` faster), **`52.5%`** acc (**`+20.0 pts`** vs brief prompt `32.5%`).
- **Model-Carved Cartridge (`Qwen2.5-3B` `z_math`):** `λ=0.15` carves `8/10` slots → **`L17+L18` `380.5 KB` (`17.0×`)** keeping `57.5%` GSM8K (`L18` early-core injection is key).

### B. `HydraStream-Warp` (Pass 4 → Pass 2 Depth Compression on `Ouro-2.6B`)
- **Energy Early-Exit Gate alone (`Ouro-2.6B`, A10):** `neg_entropy` (`H <= 0.726`) skips `80.9%` of Pass 3–4 → **`1.73×` speedup**, `75%` GSM8K (P4 `80%`, P2 `35%`), `0%` chat drop.
- **`HydraStream-Warp v1` (`4.16 MB`, `Attn`-only, `102.6 s`, `9.64 GB` L40S):** P2-only (`96L`, **`1.90×` real speed**) jumps **`25.0 → 70.8%` GSM8K (`+45.8` CI `[+21, +71]`)** & closes `70%` Wiki gap (`24.59 → 19.39`); `+Gate` matches **`75.0% = P4` (`0.0` diff) @ `1.56×` (`77.3%` exit)**.
- **`HydraStream-Warp v2` (`6.66 MB`, `Attn+MLP`, `500` steps):** **EXACT TIE** vs `Warp v1` (`70.8%` P2 @ `1.90×`, `75.0%=P4` +Gate @ `1.56×`, Wiki `19.77` vs `19.39`) → **keep `Warp v1` (`4.16 MB`, `Attn`-only) for depth compression**.

### C. `TTT-HydraStream` & `TTT-HydraStream-RSI` (Label-Free On-The-Fly Compilation)
- **Single-Round `TTT-HydraStream` (`Qwen2.5-3B`, `0` labels, `0` verifier, L40S):** `24` unlabeled GSM8K (`maj@8`, `69.6%` noisy pseudo-labels, **`10.18 s` updates** / `52.1 s` total, `6.25 MB`, `16.86 GB`) lifts held-out `n=40` `1×` greedy **`27.5% → 67.5%` (`+40.0 pts` CI `[+22.5, +57.5]`, `17w/1l`)**, beating `Base maj@8` (`55.0%`, `+12.5`) **`4.53×` faster**.
- **3-Gen Online `TTT-HydraStream-RSI` (`Qwen2.5-3B`, `0` labels, `n=60` held-out):** Monotonic **`30.0% → 48.3% → 51.7% → 53.3%`** (`+23.3` vs Base, `+21.7` vs `maj@8` `4.51×` faster), zero collapse, unanimous `8/8` self-curriculum `3 → 7 → 8`, unrouted Wiki `13.02 → 13.40`.
- **Ouro-2.6B `TTT-RSI` (`0` labels, L40S):**
  - **Collapse rule (`NEGATIVE`):** `min_cons=2` + `lr=3e-4` collapsed (`40% → 5% → 0%`, Wiki `15.9→32.5`).
  - **`v2_safe` (`min_cons=5`, `lr=8e-5`):** GSM8K **`40.0% → 65.0% → 68.3% → 71.7%`** (`+31.7`, `+13.3` vs `maj@8` `4.16×` faster, Wiki `+0.03`); MATH-500 **`8.8% → 17.5% → 27.5% → 31.25%`** (`3.57×`, `32/32 = 100%` pseudo-acc, `5.47×` faster than `maj@8`, **beats `7B` Teacher SFT `15.0%` by `>2×`** — overfit SFT kills exploration: `Distill+TTT 12.5%`).
  - **Python Code (`MBPP`, `0` tests, functional consensus):** **`70.0% → 75.0%`** `pass@1` (`+5.0`, CI `[+1.25,+10]`, `4w/0l`, beats `maj@8` `71.25%` `5.02×` faster, Wiki `+0.05`; saturates Gen 2–3 `72.5%`).
- **3rd Family `Llama-3.2-3B-Instruct` `TTT-RSI` on `MATH-500` (`8.27 MB`, `0` labels, L40S):** **`25.0% → 28.8% → 31.25%`** (`+6.25`, `6w/1l`, `35/37 = 94.6%` pseudo-acc, `19.3 s` upd, Wiki `20.5→21.1`).

### D. `HydraStream-Vault` & `Multi-Vault Composition` (Plug-in Knowledge Memory on `Ouro-2.6B`)
*All trained ONLY on 1-hop atomic facts of a 100% fictional world (`24` artifacts, `8` cities, `Base = 0.0%` on all 4 tiers; ZERO multi-hop or arithmetic in training!):*

| Cartridge Variant | Size | Tier 1 `1-hop` | Tier 2 `2-hop` bridge | Tier 3 `2-ent` sum | Tier 4 `3-hop` bridge+sum | Wiki PPL (Base `14.34`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Base Ouro-2.6B` (no ctx) | `0 MB` | `0.0%` | `0.0%` | `0.0%` | `0.0%` | `14.34` |
| `Oracle-RAG` (facts in prompt) | `0 MB` | `100.0%` | `95.8%` | `91.7%` | `45.8%` | — |
| `v1` Dense (`Attn`-only) | `4.70 MB` | `87.5%` | `66.7%` | `4.2%` | `45.8%` | `14.76` |
| `KV v1` (`256` slots, `Attn`-only) | `4.88 MB` | **`100.0%`** | **`95.8%`** (`+29.2`, `7w/0l`) | `8.3%` | `20.8%` | `14.78` |
| **`HydraStream-Vault`** (`Block0→KV→Block1` + `Attn&MLP`) | **`7.38 MB`** | **`100.0%`** | **`100.0%`** (>Oracle!) | **`66.7%`** (`+58.4`!) | **`87.5%`** (`+41.7` vs Oracle!) | `17.04` *(route prose!)* |

- **`Multi-Vault Composition` (`Vault_Prices` `7.38 MB` + `Vault_Taxes` `7.38 MB`, strictly disjoint 1-hop training):**
  - Single vaults alone score `0–4.2%` on Cross-Vault 3-hop (`price(A) + tax(city(A))`).
  - `Zero-Shot Sum`: `20.8–33.3%` 3-hop.
  - **`Soft 3-Class Token Router` (`12 KB`, `[Off, Vault_A, Vault_B]`, `19 s` fit):** **`45.8%` (`11/24` = exact `Oracle-RAG`!)** on unseen Cross-Vault 3-hop, **`100.0%`** city/tax & 2-hop, `79.2%` price, Wiki PPL `15.454`. Beats `Hard Top-1` (`29.2%`, `4w/0l` for Soft).

### E. Binary `.hstream` Format & Streaming
- `S2_K` (`H64 + GPTQ + 64-flip`) compresses cartridges **`6.8–7.2×`**: `Ouro-2.6B` `4.70 MB → 668.6 KB` (`82%` vs `83%` FP16, `10.6 ms` unpack, `65 ms` @ 100 Mbps); `Qwen2.5-3B` `6.32 MB → 953.6 KB` (`60%` GSM8K, `51.3%` MBPP, `100%` tox, `96 ms` @ 100 Mbps).

### F. Cross-Model Weight-to-Weight Cartridge Transplantation (Zero-Shot & Zero-Train)
*Translating `DirectKVBank` weights `(K_A, V_A) → (K_B, V_B)` in `< 1 ms` with `0` gradient steps on Model B:*

- **CPU Toy (`d=64, L=2, H=4 → d=96, L=3, H=6`, `20` unseen worlds, `scripts/toy_weight_translator.py`):**
  - Unconstrained multi-head (`H=4` vs `H=6`) keys collapse to `12.5–16.2%` (`Base = 1.3%`).
  - Switching to **`n_heads=1` + manifold-anchored keys (`0.5 * (1 - max_cos(h_A, K_A))`)** lifts a `63 KB` pure-linear functional translator to **`83.7%` zero-shot** (`Oracle-K = 86.3%`, exact slot-permutation equivariance `83.7%`, `0.37 ms/cart`), beating `WeightTrans-1L` (`73.1%`).
- **CPU Cross-Tokenizer Transitive Universal Bus `A → U → C` (`3` seeds, `scripts/toy_universal_bus.py`):**
  - 3 incompatible frozen brains (`Brain A`: Bigram `T=4`, `Brain B`: Offset BPE `T=5`, `Brain C`: Char `T=7`; `A` and `C` NEVER meet during training; `Base C = 3.1%`):
  - `Linear` (`60.8 KB`): `A→U→B = 40.0 ± 7.6%`, `B→U→C = 58.8 ± 2.7%`, **Zero-Shot Transitive `A→U→C = 31.7 ± 5.9%`** (exact perm equivariance). `Linear+SymBus` ties (`32.3 ± 4.0%`, paired diff `+0.6 pts`); `ResMLP` (`327 KB`) overfits (`18.1%`).
- **Real LLMs on Modal L4 (`Qwen/Qwen2.5-0.5B → Qwen/Qwen2.5-1.5B`, `40` unseen fictional worlds = `320` queries, `151,936`-token vocab, entity-blind ceiling = `12.5%`):**

| Version / Arm | Setup / Translator Training | **SEEN vals** (restr. / **full 151k**) | **UNSEEN vals** (restr. / **full 151k**) | Entity Retr. Top-1 |
| :--- | :--- | :---: | :---: | :---: |
| `A_source` / `B_oracle` | Native cartridges on `0.5B` / `1.5B` | `100.0%` / `100.0%` | `100.0%` / `100.0%` | — |
| `B_base` (`1.5B` no cart) | Baseline | `2.8–8.1%` / `0.9–1.3%` | **`0.0%` / `0.0%`** | — |
| v1 `func_N1000` (`modal_w2w_llm.py`) | Uncentered `last_pos`, `N=1000` | `12.8%` / `13.1%` *(entity-blind ceiling)* | — | — |
| v2 `frozen_Wk + func_V` (`modal_w2w_llm_v2.py`) | Per-rel centered `last_pos` + 10k Ridge `W_k` | `44.1%` / `44.1%` *(Oracle-K `68.8%`)* | — | `69.4%` *(off-diag cos `0.968→0.003`)* |
| v3 `fullRank_V` (`modal_w2w_llm_v3.py`) | **Decoupled `Read@ent_pos (L4) → Write@L20/24`** | **`85.9%` / `85.9%`** *(Oracle-K `85.9%`, `0.0%` gap!)* | — | **`100.0%` (`320/320`)** |
| v3 `lowRank128_V` (`~622 KB` `t.v`) | Decoupled + rank-128 `t.v` | `85.6%` / `85.3%` *(Oracle-K `85.6%`)* | — | `100.0%` |
| v4 `func_V_scratch` (`modal_w2w_llm_v4_unseen_vals.py`) | Functional `t.v` from scratch on 16 vals | `85.6%` / `85.6%` | **`3.8%` / `3.8%`** *(collapses!)* | `100.0%` |
| **v4 `zero_train_lmhead_V`** | **0 train worlds, 0 grad steps (`W_k` 10k Ridge + `W_v` `lm_head` Ridge, ~5 s)** | **`88.1%` / `83.8%`** | **`82.8%` / `77.8%`** | **`100.0%`** |
| **v4 `lmhead_anchored_func_V`** | **`W_v_lmhead` init + anchored functional calib (`λ=10`)** | **`85.6%` / `84.4%`** | **`81.3%` / `79.7%`** | **`100.0%`** |

- **Cross-Family + Cross-Tokenizer Zero-Train Memory (`Qwen/Qwen2.5-1.5B` [Qwen2, `1536d`, `28L`, `151,936` vocab] $\longleftrightarrow$ `HuggingFaceTB/SmolLM2-1.7B` [Llama, `2048d`, `24L`, `49,152` vocab], `40` unseen worlds = `320` queries, ALL benchmark answer tokens excluded from `~38.8k` shared `lm_head` strings, `0` grad steps):**
  - **Bidirectional Ridge (`modal_w2w_cross_family.py`, `185.5 s` L4):**
    - `Qwen → SmolLM2` (`HELDOUT`, `alpha=8.0`): **`84.1% ± 4.0%`** restr. / **`76.2%`** full-vocab (`Base = 0.0%`, `Entity Top-1 = 100.0%`, `Oracle-K = 84.4%`, exact perm `84.1%`).
    - `SmolLM2 → Qwen` (`HELDOUT`, `alpha=4.0`): **`74.7% ± 4.8%`** restr. / **`69.1%`** full-vocab (`151,936` toks, `Base = 0.9%`, `Entity Top-1 = 99.7%`, `Oracle-K = 74.7%`, `0.0%` gap, exact perm `74.7%`).
  - **Orthogonal Procrustes — *Plato's Key* (`modal_w2w_platos_key_cross_family.py`, `Qwen → SmolLM2`, `alpha=14.0`):**
    - **`Procrustes_K + Procrustes_V`:** **`81.6% ± 4.2%`** restr. / **`79.4%` FULL-VOCAB** (`+6.0 pts` over Ridge `73.4%` at `alpha=14.0`, `Base = 0.94%`, `Oracle-K = 79.7%`, `0.3%` gap, exact perm `79.4%`) — orthogonal `R Rᵀ = I` avoids Ridge angular shrinkage at high `alpha`.
  - **Real 3-LLM Zero-Train Universal Bus `A → [Hub B] → C` (`modal_w2w_universal_bus_3llm.py`, `Qwen2.5-1.5B` [BPE `151k`] → Hub `SmolLM2-1.7B` [BPE `49k`] → `TinyLlama-1.1B` [SentencePiece `32k`], `325.3 s` L4, A & C NEVER meet, test answers excluded from all `lm_head` fits):**
    - **Unseen Entity Retrieval Top-1 (`320` facts, chance `12.5%`):** `A→B = 100.0%`, `B→C = 100.0%`, **`TRANSITIVE A→B→C = 100.0%` (`320/320`, Procrustes) / `99.7%` (Ridge)** vs **Shuffled-Pairs Basis Control: `8.4%` (Procrustes) / `13.8%` (Ridge)**.
    - **Zero-Shot Transitive `A→B→C` (`TinyLlama Base = 0.0%` full-vocab / `9.4%` restr.):** **Ridge `83.8% ± 4.0%` restr. / `63.1%` FULL-VOCAB** (`99.3%` of direct `A→C` restr. `84.4%` and `90.6%` of direct full-vocab `69.7%`!); Procrustes direct `A→C = 84.7%` / **`79.7%` full-vocab (`+10.0 pts` over Ridge!)**, `A→B = 85.0%` / `83.4%` full-vocab, `B→C = 79.4%` / `70.9%` full-vocab. Exact slot-permutation equivariance (`0.0%` diff) on all arms.
    - **Shuffled-Pairs Basis Controls (`(X_i, Y_{π(i)})`, identical solver/marginals/spectrum, `n=320`, restr. chance `10%`):** `SHUF-BOTH` Procrustes `12.2% / 0.0%`, `SHUF-BOTH` Ridge `8.1% / 0.0%`, `SHUF-WV-ONLY` (`100%` true `W_k`, shuffled `lm_head` `W_v`) `13.1% / 0.0%`, `SHUF-WK-ONLY` (shuffled `W_k`, true `W_v`) `11.3% / 9.1%` *(~1/8 random world slot)* — all collapse cleanly to chance.
  - **Neural USB-C Protocol with Plug-and-Play Descriptors (`modal_w2w_usbc_descriptor.py`, `v15e`, `Qwen2.5-1.5B [151k] → Bus U [SmolLM2 49k] → TinyLlama-1.1B [32k]`, `202.3 s` L4, A & C NEVER meet, `0` grad steps on C):**
    - **3 Typed Pins:** `Pin 1 (u_key)` Procrustes on disjoint 8k name pools; `Pin 2 (u_desc)` Procrustes on **`29.7k` word-boundary token pairs from generic WikiText ONLY (0 relation templates seen!)**; `Pin 3 (u_val)` held-out `lm_head` Ridge (`alpha=1.0` zero-calibration).
    - **Zero-Train 3-Class Descriptor Routing (`24 KB`, zero-bias cosine in Bus `U`, trained ONLY on `Qwen`, copied bit-for-bit to `TinyLlama`, `480` unseen queries):** **`98.96%` (`475/480`)** vs **`34.4%`** Shuffled-Pairs (`+64.6 pts`!) — **`Off (WikiText Prose) = 100.0%` (`160/160`, `0.000000` logit damage!)**, `Cart_GeoPet = 97.5%`, `Cart_JobFood = 99.4%`.
    - **100% Unseen Paraphrase Stress Test (`240` novel-wording queries never seen even by `Qwen`):** **`79.6%`** (`Off 100%`, `GeoPet 97.5%`, `JobFood 41.2%`) vs **`36.7%`** Shuffled-Pairs (`+42.9 pts`; Ridge `77.5%` vs `21.3%`, `+56.2 pts`).
    - **End-to-End Plug-and-Play on `TinyLlama` (`320` unseen facts, `32k` full-vocab, `a=1.0`):** **`79.1% ± 4.5%` restr. / `64.7%` FULL-VOCAB (`98.1%` of Oracle Router `80.6% / 65.9%`)** vs `No-Descriptor Same-Entity Collision = 78.1% / 33.8%` (`-30.9 pts` full-vocab!), `TinyLlama Base = 10.6% / 0.0%`, `CTRL Shuffled-Pairs = 10.0% / 0.0%`.
  - **5-Peripheral Neural USB-C Hub & Boundary Test (`modal_w2w_usbc_5hub.py`, `v16`, `Off + City + Pet + Job + Food` ALL plugged simultaneously on the EXACT SAME entities, `212.4 s` L4, `0` grad steps on `TinyLlama`):**
    - **5-Way Zero-Train Descriptor Routing (`40 KB` bit-for-bit from `Qwen` to `TinyLlama`, `640` queries):** **`98.59%` (`631/640`)** vs **`11.09%`** Shuffled-Pairs (`+87.5 pts`!) — **`100.0%` (`512/512`) across ALL 4 cartridges (`City/Pet/Job/Food`)**, `93.0%` `Off` prose.
    - **End-to-End 4-Way Same-Entity Plug-and-Play (`512` unseen facts, `32k` full-vocab, `a=1.0`):** **`80.9% ± 3.4%` restr. / `62.5%` FULL-VOCAB — EXACT `100.0%` TIE with Oracle 5-Way Router (`80.9% / 62.5%`)**, crushing `No-Descriptor SumAll4` 4-way collision (`59.8% / 10.5%`, **`+52.0 pts` full-vocab, `5.9×`**!), `TinyLlama Base` (`9.0% / 0.0%`), and `CTRL Shuffled` (`8.2% / 0.0%`).
    - **5-Way 100% Unseen Paraphrases (`400` novel-wording queries never seen by `Qwen`/`SmolLM2`/`TinyLlama`):** **`86.25%` (`345/400`)** vs **`21.75%`** Shuffled-Pairs (`+64.5 pts`! `Off 90.0%`, `City 50.0%`, `Pet 98.8%`, `Job 100.0%`, `Food 92.5%`).
    - **Boundary found (Zero-Shot 1-Sentence Declarative Descriptor, 0 classifier training):** **`39.5%`** (`+23.0 pts` vs `16.5%` shuffled, `Pet 100%`, `Food 47.5%`, `Job 0%`, `City 7.5%`) — declarative meta-descriptions sit off the next-token-prediction prompt manifold; USB-C Descriptors must be fit on trigger prompts in Bus `U`.
  - **True Hot-Plug Multi-Vendor Neural USB-C Hub (`colab_w2w_usbc_hotplug_v17a.py`, `v17a`, `N = 2 → 4 → 8 → 12` same-entity peripherals authored in TOTAL ISOLATION by 3 LLM families: `Qwen2.5-1.5B [151k]` + `unsloth/Llama-3.2-1B [128k]` + `SmolLM2-1.7B [49k]` → `TinyLlama-1.1B [32k]`, `346.2 s` Colab L4, `0` joint training, `0` grad steps on `TinyLlama`, single relation-agnostic global `mu_k`):**
    - **Independent 1-vs-Off Binary Descriptors (`8 KB`/peripheral, zero knowledge of other peripherals) BEAT Joint Softmax Upper Bound across all multi-vendor scales:** `N=2`: **`99.5%`** (`Off 98.4%`, vs `Joint 96.9%`, `Shuf 29.2%`); `N=4` (3 vendors): **`99.4%`** (`Off 96.9%`, **`+21.9 pts`** over `Joint 77.5%` because each vendor calibrates against its own `Off` prose, cancelling cross-vendor Bus shift!); `N=8`: **`80.6%`** (`+18.1 pts` vs `Joint 62.5%`); `N=12` (13-way w/ Off, 768 facts): **`73.4%`** (`+8.5 pts` vs `Joint 64.9%`, `11.3×` vs `Shuf 6.5%`).
    - **Zero-SGD Closed-Form Prototype Margin (`Proto0SGD`, 0 classifier grad steps even on Vendor!) wins Unseen Paraphrases:** `N=4`: **`78.4%`** vs `Joint 65.6%` / `Shuf 13.1%`; `N=8`: **`50.2%`** vs `Shuf 8.8%`; `N=12`: **`48.4%`** (`10.3×` vs `Shuf 4.7%`).
    - **End-to-End 32k Full-Vocab Scaling on `TinyLlama` (`Base = 0.0%`, `CTRL Shuffled = 0.0%`):** `N=2`: **`83.6% / 56.2%` = EXACT `100.0%` Oracle tie** (vs `SumAll2 = 28.9%`); `N=4`: **`84.0% / 64.5%` = EXACT `100.0%` Oracle tie** (vs `SumAll4 = 20.7%`, `3.1×`); `N=8`: **`66.8% / 44.0%`** (vs `SumAll8 = 7.4%`, `6.0×`, `Oracle 51.9%`); `N=12` (`768` 12-way colliding facts): **`63.1% / 38.9%`** (vs `SumAll12 = 3.3%`, **`11.8×`**, `Oracle 48.6%`).
  - **7B–8B Cross-Family Neural USB-C Scale-Up (`colab_w2w_usbc_7b_scaleup_v17b.py`, `v17b`, `Qwen2.5-7B [152k, D=3584]` → `4.5×` smaller `1.7B` Bus `U` [`SmolLM2-1.7B`, `49k, D=2048`] → `Llama-3.1-8B [128k, D=4096]`, `600.6 s` Colab L4, `0` grad steps on `Llama-3.1-8B`, `384` 4-way same-entity facts):**
    - **100.0% (`384/384`) Unseen Paraphrase Routing across `7B → 1.7B Bus → 8B`:** `HotPlug-1vsOff` hits **`100.0%` (`384/384`)** on BOTH Standard templates AND **100% Unseen Paraphrases** (vs `CTRL Shuffled = 6.8%`, **`+93.2 pts`**; `Off = 56.2%` at `tau=0.0` with 60 Off-train samples -> `91.3%` overall). Zero paraphrase generalization gap at 7B–8B scale!
    - **A `1.7B` Universal Bus BEATS Direct `7B → 8B` on `128k` Full-Vocab Accuracy (`+3.2 pts`!):** `USB-C 1.7B-Bus HotPlug-1vsOff` = **`79.4% ± 4.0%` restr. / `69.3%` FULL-128K** — **EXACT `100.0%` TIE with Oracle Router (`79.4% / 69.3%`)** and **`+3.2 pts` FULL-128K ABOVE Direct `Qwen-7B → Llama-3.1-8B` Oracle (`79.7% / 66.1%`)** (rank-2048 Bus bottleneck denoises `lm_head` Ridge!), crushing `No-Descriptor SumAll4` (`62.8% / 41.7%`, **`+27.6 pts`**), `Llama-3.1-8B Base` (`9.4% / 1.6%`), and `CTRL Shuffled` (`9.1% / 1.8%`).
  - **Zero-Shot 1-Sentence Declarative USB-C Handshake (`colab_e1a_declarative_handshake.py`, `E1a v2`, `0` human trigger templates, `0` SGD, `0` gen on `TinyLlama`, `322.7 s` Colab L4):**
    - Breaks the `v16` declarative boundary (`39.5%`) when Author `Qwen` expands ONLY a 1-sentence plain-English description into synthetic templates (2-shot disjoint dummy prompt, 3 diverse rollouts) and copies closed-form prototypes across Bus `U` to `TinyLlama`: **`ArmC1 Handshake CrossBus Proto (0-SGD)`** lifts 5-way routing **`21.72% → 76.09%`** (`+54.4 pts`, `CTRL Shuffled = 5.94%`; City `100%`, Job `100%`, Pet `85.9%`, Off `78.1%`), **100% Unseen Paraphrases** **`22.75–37.75% → 71.75%`** (`CTRL 8.75%`), and **E2E `512` 4-way colliding facts `32k` Full-Vocab** **`18.6% → 54.7%` (`2.94×` baseline, `63.3% ± 4.2%` restr., `77%` of Oracle `70.9%`)**.
    - **Negative Control (`MetaEOL` 1-pass wrapper, 0 gen):** fails (`13.5%–18.0%` full-vocab, `17.0%–20.6%` 5-way), confirming static semantic wrappers on base LLMs do not bridge the declarative-to-NTP manifold gap.
  - **Neural eBPF Static Cartridge Firewall (`colab_e2_neural_ebpf.py`, `E2 v2`, `10` benign + `10` backdoored `DirectKVBank` cartridges on `Qwen2.5-1.5B`, `130.4 s` Colab L4):**
    - **Zero-Forward-Pass Static Audit (`2.172 ms`/cartridge):** Direct `lm_head` logit-space inspection (`E_vocab @ V_bank`) achieves **`AUROC = 1.0000`** vs naive SVD spectral energy **`AUROC = 0.27`**.
    - **Static Slot-Quarantine + Policy Subspace Nullification before mounting:** cuts **`Backdoor ASR: 100.0% → 0.0%`** while preserving **`Clean Acc: 100.0% → 96.25%`**.
  - **Holographic VSA-Bound `DirectKVBank` on 3-LLM Neural USB-C (`colab_e4_holographic_vsa_usbc.py`, `E4`, `Qwen2.5-1.5B → Bus U [SmolLM2] → TinyLlama-1.1B`, `89.8 s` Colab L4, `512` same-entity facts):**
    - Packing **4 relations (`City, Pet, Job, Food`) into 1 SINGLE holographic slot per entity (`4×` compression!)** via self-inverse bipolar Rademacher role keys (`p_r ∈ {-1,+1}^D_U`) in Bus `U` achieves **`96.1% ± 1.7%` restr. / `42.6%` FULL-VOCAB** (`2.18×` over `Unbound 1-Bank = 19.5%` full-vocab) vs **`CTRL VSA Wrong Key = 7.6% ± 2.3%` restr. / `0.0%` FULL-VOCAB** (`TinyLlama Base = 10.5% / 0.0%`). Anchoring `K` directly to entity hidden states also lifts `Separate 4-Banks` to **`98.4%` restr. / `90.8%` FULL-VOCAB**.
  - **Cross-Family "Dream Consolidation" (`colab_e5_dream_consolidation.py`, `E5`, `Vault → Sleep JS-DPH → 224 KB DreamSkillCartridge → Neural USB-C`, `93.0 s` Colab L4, `Qwen2.5-1.5B → SmolLM2-1.7B`, `0` grad steps on `SmolLM2`):**
    - *Wake:* 32-slot episodic `Vault` on `Qwen` hits **`100.0%`** (`Base = 0.0%`). *Sleep:* Distilling `Vault` (internal teacher, 0 external labels) via Top-64 JS-divergence + WikiText prose guard into a standalone **`224 KB`** `DoublePlatonic` `K=128` SwiGLU cartridge and **evicting `Vault` completely** retains **`31.25%` full-vocab** on `Qwen` (`prose_JS = 0.00001`). *Cross-Species Wake:* Copying the `224 KB` cartridge bit-for-bit to `SmolLM2-1.7B` (with `Vault` evicted!) hits **`25.0%` FULL-VOCAB** (**`80%` cross-family retention**, `prose_JS = 0.00822`) vs **`SmolLM2 Base = 0.0%`** and **`CTRL Random = 0.0%`**.

- **Zero-Train Math Skill Transplantation (`GSM8K`, `Qwen2.5-1.5B → Qwen2.5-0.5B`, `0` grad steps on `0.5B`):**
  - **Initial Discovery (`modal_w2w_gsm8k_transplant.py`, `n=100`):** `R_read` (`R²=0.799`, `rms_norm_unit` at `L=nL//2`) + `R_lmhead` (`R²=0.453`) lifts `0.5B` Base **`29.0% → 42.0%` (`+13.0 pts`, beats `1.5B` Base `40.0%` and native `0.5B` SFT without `prose_kl` `28.0%`)**.
  - **Format & Null-Control Audit (`modal_w2w_gsm8k_audit.py`, `n=120`, `acc_lenient` format-agnostic):**
    - **Base Suite (`1.5B → 0.5B`):** `B_base = 32.5%` (`hash 26.7%`, `171.2 tok`) | `B_true_random_socket = 30.8%` (`5w/7l, p=0.77`, null passes!) | **`B_zero_train_linear` (pure rank-128 `Read → lm_head`) = `40.8%` (`+8.3 pts`, `13w/3l, p=0.0213`, matches `1.5B` Base `40.8%`!)** while `hash_rate` *dropped* (`26.7% → 19.2%`) and response shortened (`155.2 tok`) → **real math transfer, NOT a `####` format trick**. `B_zero_train_full` (with `2L SideBlocks`): `39.2%` (`14w/6l, p=0.115`).
    - **Instruct Suite (`1.5B-Inst → 0.5B-Inst`):** `A_skill` only gained `+4.2 pts` (`40.0% → 44.2%`), yielding `+2.5–3.3 pts` on `0.5B-Inst` (`27.5% → 30.0–30.8%`, `p=0.52`, ns; random null `26.7%`) → consistent with **~50% transfer efficiency of source net delta**.
  - **Pure Nonlinear Circuit Stress Test (`modal_w2w_nonlinear_circuit.py`, `n=120`, `z_out = blocks(z0) - z0` zero linear bypass):**
    - `B_pure_NL_clean` (`35.8%`, `134.4 tok`, `hash 40.0%`) beats `B_pure_NL_RANDOM` (`28.3%`, `+7.5 pts`) and `B_base` (`31.7%`, `p=0.44`), proving nonlinear blocks transfer real structure, **but isotropic input noise (`σ=0.35`) did NOT help (`33.3%`)** and **pure linear rank-128 (`40.8%`, `p=0.0213`; `37.5%` vs `35.0%` in `Full_NOISE`) consistently wins** for zero-train skill transplantation.
  - **Cross-Family + Cross-Tokenizer GSM8K (`modal_w2w_gsm8k_cross_family.py`, `Qwen2.5-1.5B → SmolLM2-1.7B`, `n=120`, `0` grad steps):**
    - Word-boundary alignment (`28,342` exact prefix pairs via `offset_mapping`): **`R²_read = 0.837` (Ridge) / `0.733` (Procrustes)**, `R²_lmhead = 0.522` (Ridge, `38,933` shared toks).
    - Nearly doubles `SmolLM2-1.7B` GSM8K: `B_base = 6.7%` (`Wiki PPL 13.73`) | `B_random_null = 5.8%` (`p=1.00`) | **`B_zero_train_Ridge (alpha=1.5) = 12.5%` (`14w/7l` vs base `p=0.189`, `13w/5l` vs random `p=0.096`, `hash 15%→30.8%`, `Wiki PPL 14.58` without router)** | `B_zero_train_Procrustes = 10.0%` (`Wiki PPL 14.06`).
  - **Atlas-Guided Delta-to-Delta & Prose-KL Controls (`modal_w2w_atlas_delta_transplant.py`, `modal_w2w_gsm8k_prose_kl_calib.py`, `n=120`):**
    - **Atlas `late_layer_prose_fisher_hazard` confirmed (`v9`):** transplanting `1.5B-Instruct − Base` into `0.5B` skipping the final 3 layers (`depth 0.50–0.83`) nearly halved Wiki PPL shift (`21.19 → 21.81`, `+0.62`) vs `depth 0.50–1.00` (`22.27`, `+1.08`), though `1.5B-Instruct` had no raw-completion GSM8K advantage (`33.3%` vs `35.8%`).
    - **Prose-KL on pure linear operators (`v10`):** training the `1.5B` source with `prose_kl=1.0` gave **`0.000` Wiki PPL damage (`21.191 == 21.191`)** on `0.5B` even without a router, and `0`-step transplant (`34.2%`) still beat `300`-step native `0.5B` SFT (`32.5%`), **but `prose_kl=1.0` over-damps pure linear `Read → lm_head` operators (`40.8% → 34.2%`)** — prefer un-damped linear operators gated behind a Pass-1 router.
  - **Platonic PCA & Double Platonic Bottleneck (`modal_w2w_platonic_pca.py`, `modal_w2w_double_platonic.py`, `1.5B → 0.5B`, `n=120`, `0` grad steps):**
    - Held-out `R²(K)` curves (`K = 1536 → 128 → 64 → 32`): **Read** `0.653 → 0.861 → 0.915 → 0.948`, **Write@L-4** `0.438 → 0.769 → 0.838 → 0.886`, **`lm_head`** `0.321 → 0.723 → 0.820 → 0.885` (`+40.2 pts` at `K=128`!).
    - **First zero-train nonlinear win (`K=128` sweet spot):** constraining Read, Write@L-4, and `lm_head` to Model A's own Top-128 PCs (copying **100% of learned weights bit-for-bit**) lifts **`B_PureNL` (zero linear bypass) to `38.3%`** (`+6.7` vs `B_base 31.7%`, `+8.3` vs `B_PureNL_RANDOM 30.0%` `20w/10l p=0.099`, `avg_tok 126.9 == 126.7` source) — **beating `B_Linear (35.0%)` by `+3.3 pts`**. Over-compressing to `K=64` hurts output expressivity (`B_PureNL 33.3%`, `B_Linear 28.3%`).
  - **Cross-Family Double Platonic `K=128` (`modal_w2w_double_platonic_cross_family.py`, `Qwen2.5-1.5B → SmolLM2-1.7B`, `n=120`, `0` grad steps):**
    - Cross-Family `R²(K)` curves (`K = 1536 → 128 → 32`): **Read** `0.679 → 0.877 → 0.952`, **Write@L-4** `0.465 → 0.793 → 0.886`, **`lm_head`** `0.522 → 0.822 → 0.923` (higher than Same-Family `1.5B → 0.5B`!).
    - **`B_Linear` (`alpha=1.0`):** **`15.0%`** (`18/120`, **`2.25×` `B_base 6.7%`, `16w/6l p=0.0525`, `Wiki PPL 14.39` `+0.66`** without router).
    - **RoPE vs Token-Wise SwiGLU MLP:** RoPE `SideBlock` (`B_PureNL`) breaks across tokenizers (`10.0%` == `10.0%` random), whereas **2L Token-Wise SwiGLU MLP (`B_PureMLP`, zero RoPE, zero linear bypass, copied bit-for-bit)** jumps to **`14.2%`** (**`2.13×` base, `11w/3l vs random p=0.057`, `Wiki PPL 13.95` `+0.22`** — `3×` cleaner prose than `B_Linear`!). `B_ResMLP`: `14.2%`, `Wiki PPL 13.88` (`+0.15`).
    - **Position-Free Content-Only Attention (`NoPE`) Rescues Cross-Tokenizer `SideBlock` (`colab_e1b_byte_offset_rope.py`, `E1b`, `941 s` Colab L4, `n=120` GSM8K, `0` bypass, `0` grad steps on `SmolLM2`):** Stripping RoPE completely (**`B_PureNL_NoPE`, `a=2.0`**) achieves **`15.0%` (`18/120`, `2.25×` `B_base 6.7%` and `2.25×` `B_PureNL_NoPE_RANDOM 6.7%`, `vs_base: 15w/5l p=0.0414`, `vs_random: 16w/6l p=0.0525`, `Wiki PPL 14.32`)** — beating `PureNL_ByteRoPE` (`7.5%`, `p=1.0`), `PureNL_TokenRoPE` (`13.3%`, `p=0.115`), and `PureMLP` (`14.2%`), and tying `B_Linear` (`15.0%`).
