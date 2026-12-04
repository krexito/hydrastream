# Agent & Experiment Playbook (`hydrastream`)

Keep this file compact and cache-stable; consult `docs/` on demand rather than duplicating details here.

## Hardware & GPU Guardrail
- Never run heavy model inference on the local Windows PC — only CPU unit tests, syntax checks, and toy-model tests.
- **Before creating or launching any Modal, Colab, Kaggle, or DDP GPU script**, read **`docs/gpu_runbook.md`** and **`docs/training_runbook.md`**.
- **Modal `--spawn` pattern (mandatory):** Always use `run.spawn(...)` + `python -m modal run --detach <script> --spawn` so local CLI exits in ~5s and local restarts never cancel remote GPU containers.
- **Modal image pins:**
  - `ByteDance/Ouro-2.6B` scripts MUST pin `transformers==4.54.1` (`4.51.3` fails with `ImportError: layer_type_validation`).
  - `Qwen/Qwen2.5-3B` scripts use `transformers==4.51.3` + `bitsandbytes`.
  - Never replace `Ouro`'s native RMSNorm with `LigerRMSNorm` (diverges to `NaN` during sampling).

## Empirical Laws Learned (apply these — full tables in `docs/PRIOR_FINDINGS.md`)

### 1. Cartridges (`HydraStream` / `Vault` / `Warp` / `Multi-Vault` / `TTT-RSI`)
- **Prose Guard default:** Always train SFT cartridges with `prose_kl=1.0` (KL to unpatched base on Alpaca). Run `task_loss.backward()` first, then `prose_kl` backward separately to halve peak VRAM.
- **Architectural Specialization (`Attn`-only vs `Attn+MLP`):**
  - **Depth compression (`HydraStream-Warp`, P4→P2):** Keep **`Attn`-only (`4.16 MB`)** — adding `mlp_writers` (`6.66 MB`, `500` steps) tied `Warp v1` identically (`70.8%` P2 @ `1.90×`, `75.0%=P4` +Gate @ `1.56×`, `77.3%` exit) while costing `+60%` size.
  - **Factual memory (`HydraStream-Vault`):** Use **Interleaved `Block0 → 256-slot SharpKVMemoryBank (cosine, tau=0.5) → Block1` + Base `Attn & MLP` writers (`7.38 MB`)** — breaks 2-entity interference (`8.3% → 66.7%`), hits `100%` 1-hop, `100%` 2-hop, and `87.5%` 3-hop (nearly `2×` Oracle-RAG `45.8%`). Always route `Vault` behind a Pass-1 router so unrouted prose (`17.04` PPL) stays bit-exact at base (`14.34`).
- **Multi-Vault Composition (`Vault_A + Vault_B`):** Use a **3-class Soft Token Router (`[Off, Vault_A, Vault_B]`, `12 KB`, `softmax`)** on frozen Pass-1 hidden states (`45.8% = Oracle-RAG` unseen Cross-Vault 3-hop, `100%` tax/2-hop, `79.2%` price). **Do NOT use Hard Top-1 (`argmax`)** per token — zeroing prefix tokens breaks Pass-2..3 attention propagation (`29.2%`, `0w/4l` vs Soft).
- **Shared-Read GRPO & Label-Free `TTT-HydraStream-RSI`:**
  - Read half is strictly acyclic & frozen (`0.000000` ref diff); backprop ONLY through Write half (`1.94×` less VRAM, `2.71–3.47×` faster policy updates than LoRA).
  - For recursive `TTT-RSI` (`Gen 0 → Gen 3` without labels): **ALWAYS use `min_cons >= 5` (out of `G=8`) and gentle `lr=8e-5`** (`min_cons=2, lr=3e-4` collapsed on Ouro `40%→0%`, whereas `v2_safe` hit `71.7%` GSM8K, `31.25%` MATH-500, `75%` MBPP, and `31.25%` on Llama-3.2-3B); decay LR and raise KL anchor (`0.04 → 0.08`); unanimous `8/8` groups naturally skip updates (`std == 0`, emergent self-curriculum).
- **Binary Streaming Format (`.hstream`):** Pack cartridges with `S2_K` 2-bit (`H64 + GPTQ + 64-flip`) -> `6.8–7.2×` compression (`668 KB` Ouro / `953 KB` Qwen3B, `0.0` roundtrip error, `10–17 ms` GPU unpack, `~1 pt` max GSM8K drop). Do not push below 2-bit.
- **Cross-Model Weight-to-Weight Transplantation (`DirectKVBank` & Skill Operators):**
  - **Factual memory (`DirectKVBank`):** Use **`n_heads=1` + manifold-anchored keys** (`0.5 * (1 - max_cos)`) with **decoupled `Read@ent_pos (L=4) → Write@late (n_layers - 4)`**. Build the translator **zero-train in ~5s** via unlabeled Entity alignment `W_k` (`99.7–100.0%` unseen retrieval) + `lm_head_A → lm_head_B` alignment `W_v` on shared decoded tokens — prefer **Orthogonal Procrustes (*Plato's Key*)** over Ridge at high `alpha` (`+6.0 pts` full-vocab: `79.4%` vs `73.4%` on **double-unseen Cross-Family `Qwen2.5-1.5B → SmolLM2-1.7B`**, `Base 0.94%`; bidirectional Ridge `84.1%/76.2%` & `74.7%/69.1%`). Never train `t.v` functionally from scratch on a narrow value set (`3.8%` on unseen tokens).
  - **Math skills (`GSM8K`):** For zero-train skill transfer, use a **pure low-rank (`rank=128`) linear operator (`rms_norm_unit(h_mid) → lm_head`)** folded via `R_read` (`R²=0.799`) and exact logit-preserving `R_lmhead` (`E_B P ≈ E_A`): lifts `Qwen2.5-0.5B` `32.5% → 40.8%` (`13w/3l, p=0.0213`, `0` grad steps, beats random socket `30.8%`, `~50%` of source delta). Nonlinear `SideBlocks` transfer weaker signal (`35.8%` vs `28.3%` random) and isotropic input noise does not rescue them.
- **No post-hoc upcycling for `EditFormer-in-MLP`:** `EditFormer-in-MLP` fails post-hoc upcycling (`53.5` PPL vs MatFormer `30.0`) — train `HydraStream-2D` from scratch only.

### 2. From-Scratch `HydraStream-2D` & `HydraStream-2D-Swarm`
- **Init:** Scale residual output projections (`o_proj`, `down_core`, `down_side`) by `0.02 / sqrt(2 * n_layers * n_loops)`.
- **2-Stage Recipe (mandatory):**
  1. **1D Depth Curriculum (`T=1 → T=2 → T=4`):** `1.75×` faster wall-clock, beats flat `T=4` by `-31.3` PPL at equal tokens (`-106` PPL at equal GPU time), and **rescues `HydraStream-2D-Swarm`** from `+24.8` PPL loss to `-5.91` PPL WIN over Dense! Never use 2D width+depth curriculum during main pretrain (trails 1D).
  2. **Cooldown-Only (`5–10%` tokens) Multi-Width + Top-64 Draft-Alignment KL (`λ=0.35–0.70`):** Never turn on Draft-KL from step 1 (`+36` PPL tax). Cooldown-only eliminates the tax and lifts `3B` lossless self-speculative decode to `2.00–2.08×` (`Beam-Tree W3_D6`, `v_ratio = 1.00`, `4.27 tok/v`, 0 extra weights).
- **Attention (`TALA`, `attn_type="tala"`):** Prefer `TALACausalSelfAttn` (`d_base=d_model//2`, `d_stage=d_model//8`, shared `c_base` across all layers & loops + MLA-style matrix absorption on cached decode) over standard MHA for looped `HydraStream-2D-Swarm`: **`13.71×` smaller KV cache (`35` vs `480 MB`)**, **`-5.82` PPL (`T4_k2`)**, **`-11.41` PPL (`T1_k0` draft)**, and `+0.6 pts` higher draft `α` (`76.0%`) with fewer params (`59.77M` vs `60.62M`).

## On-Demand Reference Docs (do not load whole unless needed)
- **Prior findings & benchmark tables:** `docs/PRIOR_FINDINGS.md`
- **GPU / Modal / Colab runbook:** `docs/gpu_runbook.md`
- **Training & optimization runbook:** `docs/training_runbook.md`
- **Origin lab repository:** `C:\Users\Krex\Documents\WEIGHT-SPACE-INDEX` (archived research history)
