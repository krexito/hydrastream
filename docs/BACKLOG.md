# HydraStream — Experiment Backlog

Ideas and planned experiments queued for later execution.

---

## [Deferred] Scale-Up: `TTT-HydraStream-RSI` on Large Models (Qwen 27B / DeepSeek)

- **Status:** Backlog (not started)
- **Target Models:** Large dense/hybrid models (e.g., Qwen 27B / 32B) and MoE/MLA reasoning models (e.g., DeepSeek-R1 / DeepSeek-Distill).
- **Hypothesis:**
  - *Shared-Read GRPO* (frozen acyclic Read half + Write-only backprop) scales much better than LoRA/Full-RL at 27B+, keeping VRAM low enough for single-GPU H100/B200 online compilation.
  - At 27B+, `maj@8` / `pass@8` pseudo-labels on hard reasoning benchmarks (AIME, LiveCodeBench, SWE) are cleaner than at 3B, allowing `TTT-HydraStream-RSI` to compile multi-sample test-time compute into a `1×` greedy `.hstream` cartridge (`~2–4 MB` in `S2_K` 2-bit).
  - Potential synergy with **Compressed-Thought** (`~2×` shorter CoT) to reduce inference cost on long-reasoning models.
- **Architectural & Guardrail Notes:**
  - **Rollout bottleneck:** `G=8` rollout generation will dominate wall-clock (`~90–95%`); target session/repo/domain-batch TTT or async background compilation rather than single-query interactive updates.
  - **MoE / MLA (DeepSeek):** Keep routed MoE experts frozen; attach `HydraStream` writers to the residual stream / shared expert and/or MLA latent attention layers.
  - **Hybrid architectures (e.g., DeltaNet + Full Attn):** Inject `z` into compatible Full-Attn / Write-half residual layers (compatible with 2–4 layer carving).
  - **Anti-collapse rules:** Mandatory LR decay (`3e-4 → 1.5e-4 → 8e-5`), rising KL anchor (`0.04 → 0.06 → 0.08`), noisy-consensus filtering (or lightweight verifiers like unit tests / SymPy when available), and a Pass-1 router so unrouted prompts stay bit-exact to base.
