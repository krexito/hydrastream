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
  - For recursive `TTT-RSI` (`Gen 0 → Gen 3` without labels): decay LR (`3e-4 → 1.5e-4 → 8e-5`), raise KL anchor (`0.04 → 0.06 → 0.08`), and filter noisy consensus groups; unanimous `8/8` groups naturally skip updates (`std == 0`, emergent self-curriculum).
- **Binary Streaming Format (`.hstream`):** Pack cartridges with `S2_K` 2-bit (`H64 + GPTQ + 64-flip`) -> `6.8–7.2×` compression (`668 KB` Ouro / `953 KB` Qwen3B, `0.0` roundtrip error, `10–17 ms` GPU unpack, `~1 pt` max GSM8K drop). Do not push below 2-bit.
- **No post-hoc upcycling for `EditFormer-in-MLP`:** `EditFormer-in-MLP` fails post-hoc upcycling (`53.5` PPL vs MatFormer `30.0`) — train `HydraStream-2D` from scratch only.

### 2. From-Scratch `HydraStream-2D` & `HydraStream-2D-Swarm`
- **Init:** Scale residual output projections (`o_proj`, `down_core`, `down_side`) by `0.02 / sqrt(2 * n_layers * n_loops)`.
- **2-Stage Recipe (mandatory):**
  1. **1D Depth Curriculum (`T=1 → T=2 → T=4`):** `1.75×` faster wall-clock, beats flat `T=4` by `-31.3` PPL at equal tokens (`-106` PPL at equal GPU time), and **rescues `HydraStream-2D-Swarm`** from `+24.8` PPL loss to `-5.91` PPL WIN over Dense! Never use 2D width+depth curriculum during main pretrain (trails 1D).
  2. **Cooldown-Only (`5–10%` tokens) Multi-Width + Top-64 Draft-Alignment KL (`λ=0.35–0.70`):** Never turn on Draft-KL from step 1 (`+36` PPL tax). Cooldown-only eliminates the tax and lifts `3B` lossless self-speculative decode to `2.00–2.08×` (`Beam-Tree W3_D6`, `v_ratio = 1.00`, `4.27 tok/v`, 0 extra weights).

## On-Demand Reference Docs (do not load whole unless needed)
- **Prior findings & benchmark tables:** `docs/PRIOR_FINDINGS.md`
- **GPU / Modal / Colab runbook:** `docs/gpu_runbook.md`
- **Training & optimization runbook:** `docs/training_runbook.md`
- **Origin lab repository:** `C:\Users\Krex\Documents\WEIGHT-SPACE-INDEX` (archived research history)
