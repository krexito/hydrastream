# GPU & Modal Credit-Protection Runbook (`WEIGHT-SPACE-INDEX`)

Apply this checklist **before** launching any Modal or Colab GPU run:

1. **Pick the cheapest GPU that fits the model:**
   - Use **`L4` (24 GB, ~$0.80/h)** for `0.6B–4B` models; reserve **`A100` (~$2.50/h)** only for `>=14B` models or workloads that genuinely exceed 24 GB VRAM.
2. **Size `batch_size` to VRAM first:**
   - Estimate `weights_gb + batch * max_len * kv_kb_per_tok` and fill ~60–80% of VRAM.
   - Example: `Qwen/Qwen3.5-0.8B` is `1.6 GB` in BF16 and has only 6 full-attention layers (`~12 KB/tok` KV) → use `batch_size=64–100`, never `batch_size=16`.
   - **Never use `output_scores=True` in `model.generate()`** on large batches/vocabularies (stores `batch × steps × vocab × 4B` in VRAM and causes late OOMs); generate with `output_scores=False` and score log-probs in a lightweight forward pass if needed.
3. **Per-arm checkpointing + periodic `vol.commit()`:**
   - Save every completed arm's outputs/metrics to `/vol/<run>/ckpt/` immediately via atomic `.tmp` + `replace`.
   - Run a background `vol.commit()` thread (every 60–120 s) so a stop/crash never loses completed GPU work.
4. **Log per-batch speed (`i/N`, `elapsed_s`, `tok/s`):**
   - Never run a 10+ min generation loop silently; print progress after every batch so slow fallbacks are caught in the first 30 seconds.
5. **Verify fast kernels & caches:**
   - Confirm `flash-linear-attention` / `vLLM` / FlashAttn are active before long autoregressive sweeps.
   - Reuse cached models (`/vol/models/...`) and teacher traces (`/vol/.../*.pt`) on the Modal volume whenever available.
6. **Smoke test with PRODUCTION `batch_size` (never `batch=8`) and short `max_new_tokens=16`:**
   - Testing full production `batch_size` with 16 tokens catches VRAM/OOM bugs in ~20 seconds (~$0.01) instead of failing 40 minutes into a full run.

---

## Colab / Kaggle Notebook Speed & Resume Optimizations

Generation (`12k–16k` thinking tokens) is ~95% of wall-clock time. Apply these defaults in all new vLLM evaluation/discovery notebooks:

1. **Shared Drive `base` output cache (`WSI_BASE_CACHE_DIR`):**
   - Point `os.environ["WSI_BASE_CACHE_DIR"] = "/content/drive/MyDrive/wsi_runs/_base_cache"`.
   - Key cached `base` outputs deterministically by `(model_repo, dataset, split, n, max_tokens, seed)` (see `_base_cache_path` / `_try_load_base_cache` / `_save_base_cache` in `scripts/discover_math500_blind.py`).
   - Reusing `outputs_elicit`, `outputs_dev_base`, and `outputs_test_base` saves ~40–50 min on every subsequent run over the same `(model, dataset, split)`.
2. **Fast vLLM options on L4 / H100 (`SM >= 8.9`):**
   - Enable `kv_cache_dtype="fp8"`, `enable_chunked_prefill=True`, `enable_prefix_caching=True`, and `gpu_memory_utilization=0.90` with a progressive fallback list so hybrid architectures (e.g. Qwen3.5 Gated DeltaNet) seamlessly fall back to default KV dtype if `fp8` is refused (see `_llm_fast` in `scripts/discover_math500_blind.py`).
   - Always set `PYTHONPATH` to include `scripts/` and pass `loop_kill_v2.processor()` so early loop stop (`early_loop_stop=True`) works in vLLM 0.34+ worker subprocesses.
3. **Split token budgets (`discover` vs `test`):**
   - Use `max_tokens = 8192` for `elicit` and `dev` (almost all Qwen3.5-4B loop onsets occur at `3k–8k` tokens; cuts discovery time ~2×).
   - Keep `max_tokens = 16384` intact for the held-out `test` exam.
4. **1-Forward-Pass Proxy Screening (`wsi.tracer.screen_patch_candidates`):**
   - Before running multi-config generation on `dev`, screen the `(k, n, alpha)` grid with `screen_patch_candidates(rank_by="pareto", max_nll_delta=0.05)` on 6 held-out Half-B looping sequences (~2–3 min, zero generation) and pass only the **Top-3** finalists to `dev`.
   - Validated on `Qwen/Qwen3.5-0.8B` (60 configs in `124.4 s`; ranked the blind winner `L13-14_n16_a12` **#1/60** by `pareto_score`; Spearman `-0.565` vs `loop_rate`, `+0.529` vs `truncation`).
   - Caveat (2026-11-26): on LFM3 refusal the damage penalty hurt routed-patch selection (see the rule on effect vs always-on damage in `AGENTS.md`); the 1-pass screen also misranked MATH-500 loop patches. Prefer the escape test for the final pick.
5. **Drive Resume & Atomic Final Writes:**
   - Set `WSI_SYNC_DIR` to `MyDrive/wsi_runs/<run_name>` and sync after every completed stage.
   - Write final JSONs to `MyDrive/wsi_runs/FINALES/<run_name>.json` via `.tmp` + `os.replace`.
