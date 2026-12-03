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
| **`4× A100` Multi-GPU Scale-Up (`Dense 114M` vs `Swarm 143M`)** | `8L×T=2`, `48 min`/arm | Both hit **ARC `36%`** & **`0.0` core diff**; Swarm auto-specializes without labels (`L7` A0 `40.9%` Edu vs `2.7%` Code) | **POSITIVE** (v2 DDP adds time-aware Curriculum + Cooldown) |
| **`2.7B` `HydraStream-2D` H100 Pretrain Bench** | `1× H100`, `bs=4, L=2048` | Liger + FusedCE + compile: **`29,083 tok/s` (`459 TFLOP/s`, `1.44×`)**, **`28.1 GB` VRAM (`-48%` vs dense `54.5 GB`)** | **POSITIVE** (`54B` Chinchilla `~1.7d` on `8× H100` w/ Curriculum) |
| **3-Stream `HydraStream-2D` Library Bus (`h+z_base+z_lib`)** | Modal L4 | `CosineTopKRouter` + isolated books (`~10s` each) cut PPL **`7.28×` code** (`100%`) & **`3.28×` math** (`97.9%`) | **POSITIVE** |
| **Carved `HydraStream-2D` (`4L×T=2`)** | `42.6M`, A10G | **NEGATIVE at small scale** (`0%` carved at `λ=0.04`, soft gating hurt PPL `130.1` vs `128.3`) | **NEGATIVE** (save Carving for `>=12L` or cartridges) |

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
- **Ouro-2.6B `TTT-RSI` (`0` labels, filtered consensus):** GSM8K **`40.0% → 71.7%`**; MATH-500 **`8.8% → 17.5% → 27.5% → 31.25%`** (`32/32 = 100%` pseudo-acc, `4.7 MB`).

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
