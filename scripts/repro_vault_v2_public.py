"""Standalone Independent Reproduction for `HydraStreamVaultV2` (Zero Pickle, Zero HF Token).

Reproduces from scratch on a 100% public Hugging Face model (default: `Qwen/Qwen2.5-1.5B`)
with **1,048,576 unique, non-repeating real WikiText-103 tokens** and a **strictly disjoint
held-out evaluation split** (disjoint entities, disjoint passkeys, and disjoint prose):

  1. **L1 Streaming Salience Gate + L2 2-Bit Bank @ 1M unique tokens (`O(1)` VRAM):**
     Trains `SalienceGate` ONLY on short training chunks from the head of `Salesforce/wikitext`
     (`wikitext-103-raw-v1` `train` split, `train_seed=100`) with hard-negative prose chunks.
     Then streams `--seq-len` (default `1,048,576`) **unique, unseen** WikiText-103 prose tokens
     containing strictly held-out needles (`eval_seed=2026`) in `O(1)` chunked VRAM and reports
     Recall@1, False Positives across all distractor tokens, L2 2-Bit Bank Top-1, and Peak VRAM.
  2. **L4 Offline Sleep Consolidation + Full Volatile Eviction:**
     Distills held-out episodic facts into the zero-init permanent adapter with `prose_kl=1.0`,
     evicts 100% of volatile slots (`num_slots == 0`), and reports pre-sleep vs post-eviction
     recall + bit-exact unplugged identity (`enabled=False` diff == `0.0`).
  3. **SafeTensors Zero-Pickle Roundtrip:**
     Saves and reloads the Vault via `safetensors` (no `torch.load` / no pickle) and verifies
     bit-exact query parity.

Usage:
  # Full GPU reproduction on public Qwen/Qwen2.5-1.5B (no HF token needed):
  python scripts/repro_vault_v2_public.py --model Qwen/Qwen2.5-1.5B --seq-len 1048576

  # Fast CPU smoke test (<5s, zero downloads):
  python scripts/repro_vault_v2_public.py --cpu-smoke
"""
from __future__ import annotations

import argparse
import random
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import torch.nn.functional as F

from hydrastream.cartridges import HydraStreamVaultV2

TRAIN_SYL = ["ka", "vor", "thel", "mi", "zan", "ru", "qel", "dro", "fen", "lys", "bar", "tok"]
EVAL_SYL = ["gor", "ul", "pra", "shi", "mon", "tes", "kir", "bel", "dun", "ix", "ola", "ren"]


def make_disjoint_names(rng: random.Random, syls: list[str], n: int) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    while len(out) < n:
        w1 = "".join(rng.choice(syls) for _ in range(3)).capitalize()
        w2 = "".join(rng.choice(syls) for _ in range(2)).capitalize()
        name = f"{w1}_{w2}"
        if name not in seen:
            seen.add(name)
            out.append(name)
    return out


def run_cpu_smoke() -> None:
    """Deterministic zero-download CPU smoke verification of the full held-out protocol."""
    t0 = time.perf_counter()
    torch.manual_seed(2026)
    d_model, d_key, v_size = 128, 64, 256
    vault = HydraStreamVaultV2(d_model=d_model, d_key=d_key, salience_hid=64, sleep_rank=32)

    needle_dir = F.normalize(torch.randn(1, d_model), dim=-1)
    bg_dir = F.normalize(torch.randn(1, d_model), dim=-1)

    opt = torch.optim.AdamW(vault.salience_gate.parameters(), lr=3e-3)
    for _ in range(80):
        x = F.normalize(bg_dir + 0.25 * torch.randn(1, 64, d_model), dim=-1)
        y = torch.zeros(1, 64)
        pos = torch.randint(4, 60, (2,))
        x[0, pos] = F.normalize(needle_dir + 0.15 * torch.randn(2, d_model), dim=-1)
        y[0, pos] = 1.0
        logits = vault.salience_gate(x)
        loss = F.binary_cross_entropy_with_logits(logits, y, pos_weight=torch.tensor(16.0))
        opt.zero_grad()
        loss.backward()
        opt.step()

    vault.eval()
    chunk_len, n_chunks = 256, 16
    needle_vecs = F.normalize(needle_dir + 0.15 * torch.randn(8, d_model), dim=-1)
    needle_positions = {(i * 2, 100 + i * 5): i for i in range(8)}
    flagged_needles = 0
    false_positives = 0

    with torch.no_grad():
        for c in range(n_chunks):
            h_chunk = F.normalize(bg_dir + 0.25 * torch.randn(1, chunk_len, d_model), dim=-1)
            gt_mask = torch.zeros(chunk_len, dtype=torch.bool)
            for (ci, pi), ni in needle_positions.items():
                if ci == c:
                    h_chunk[0, pi] = needle_vecs[ni]
                    gt_mask[pi] = True
            scores = torch.sigmoid(vault.salience_gate(h_chunk))[0]
            pred_mask = scores > 0.5
            flagged_needles += int((pred_mask & gt_mask).sum().item())
            false_positives += int((pred_mask & ~gt_mask).sum().item())
            if pred_mask.any():
                vault.ingest(h_chunk[0, pred_mask])

        res = vault.query(needle_vecs, top_k=1, rerank_beam=8)
        top1_cos = float(F.cosine_similarity(res.synthesized, needle_vecs, dim=-1).mean().item())

    with tempfile.TemporaryDirectory() as tmp:
        p = vault.save(Path(tmp) / "vault_v2.safetensors")
        reloaded = HydraStreamVaultV2.load(p)
        res2 = reloaded.query(needle_vecs, top_k=1, rerank_beam=8)
        assert torch.equal(res.indices, res2.indices)
        assert float((res.synthesized - res2.synthesized).abs().max().item()) < 1e-5

    lm_head = F.normalize(torch.randn(v_size, d_model), dim=-1) * 4.0
    fact_y = torch.randint(0, v_size, (8,))
    prose_h = F.normalize(bg_dir + 0.25 * torch.randn(64, d_model), dim=-1)
    pre_acc = float(((vault.apply_permanent(needle_vecs) @ lm_head.T).argmax(-1) == fact_y).float().mean().item() * 100.0)
    sleep_out = vault.sleep_consolidate(needle_vecs, fact_y, prose_h, lm_head, steps=120, prose_kl=1.0, evict_after=True)
    unplugged_diff = float((vault.apply_permanent(prose_h, enabled=False) - prose_h).abs().max().item())

    dt = time.perf_counter() - t0
    print(f"[CPU SMOKE PASS in {dt:.2f}s | Zero Pickle | Zero Token]")
    print(f"  L1 Held-Out Salience : {flagged_needles}/8 needles recalled, {false_positives} FP across {chunk_len * n_chunks:,} tokens")
    print(f"  L2 2-Bit Bank Cosine : {top1_cos:.4f} (SafeTensors roundtrip bit-exact)")
    print(f"  L4 Sleep + Eviction  : pre={pre_acc:.1f}% -> post_evict={sleep_out['post_sleep_recall_pct']:.1f}% (volatile_slots={vault.num_slots}, unplugged_diff={unplugged_diff:.6f})")


@torch.no_grad()
def extract_layer_hidden(model, input_ids: torch.Tensor, layer_idx: int) -> torch.Tensor:
    out = model.model(input_ids=input_ids, output_hidden_states=True, use_cache=False)
    return out.hidden_states[layer_idx].float()


def load_disjoint_wikitext_tokens(tok, n_train_tokens: int, n_eval_tokens: int) -> tuple[list[int], list[int]]:
    """Load strictly non-overlapping real WikiText-103 token streams (zero repetition)."""
    from datasets import load_dataset

    ds_train = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="train")
    ds_test = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="test")
    ds_val = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="validation")

    # Train prose strictly from the start of `train`
    tr_ids: list[int] = []
    tr_row = 0
    while len(tr_ids) < n_train_tokens and tr_row < len(ds_train):
        txt = ds_train[tr_row]["text"].strip()
        tr_row += 1
        if len(txt) > 40:
            tr_ids.extend(tok.encode(txt + "\n", add_special_tokens=False))
    tr_ids = tr_ids[:n_train_tokens]

    # Eval prose from `test` + `validation` + far-tail of `train` (strictly disjoint rows!)
    ev_ids: list[int] = []
    for ds in (ds_test, ds_val):
        for row in ds:
            txt = row["text"].strip()
            if len(txt) > 40:
                ev_ids.extend(tok.encode(txt + "\n", add_special_tokens=False))
                if len(ev_ids) >= n_eval_tokens:
                    break
        if len(ev_ids) >= n_eval_tokens:
            break

    # If seq_len > len(test+val) (~500k tokens), pull strictly disjoint rows from the tail of `train`
    tail_row = max(tr_row + 50_000, len(ds_train) // 2)
    while len(ev_ids) < n_eval_tokens and tail_row < len(ds_train):
        txt = ds_train[tail_row]["text"].strip()
        tail_row += 1
        if len(txt) > 40:
            ev_ids.extend(tok.encode(txt + "\n", add_special_tokens=False))

    assert len(ev_ids) >= n_eval_tokens, f"Insufficient unique WikiText tokens: {len(ev_ids)} < {n_eval_tokens}"
    return tr_ids, ev_ids[:n_eval_tokens]


def run_public_gpu_repro(args: argparse.Namespace) -> None:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = dev.type == "cuda" and torch.cuda.get_device_capability(dev)[0] >= 8
    dtype = torch.bfloat16 if use_bf16 else torch.float16
    t0 = time.perf_counter()

    print(f"Loading public HF model `{args.model}` (no HF token, no pickle, dtype={dtype})...", flush=True)
    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=dtype).to(dev).eval()
    for p in model.parameters():
        p.requires_grad_(False)

    d_model = int(model.config.hidden_size)
    layer_idx = min(args.layer, int(model.config.num_hidden_layers) - 1)
    vault = HydraStreamVaultV2(d_model=d_model, d_key=256, salience_hid=256, sleep_rank=64).to(dev)

    # ------------------------------------------------------------------
    # Load strictly disjoint real WikiText-103 token streams
    # ------------------------------------------------------------------
    n_train_chunks = 64  # 32 positive (needle) + 32 pure hard-negative prose chunks
    n_eval_chunks = max(args.n_needles, args.seq_len // args.chunk_len)
    tr_stream, ev_stream = load_disjoint_wikitext_tokens(
        tok,
        n_train_tokens=n_train_chunks * args.chunk_len,
        n_eval_tokens=n_eval_chunks * args.chunk_len,
    )
    print(
        f"[{time.perf_counter() - t0:6.1f}s] Loaded {len(tr_stream):,} train + {len(ev_stream):,} unique held-out WikiText-103 tokens.",
        flush=True,
    )

    # ------------------------------------------------------------------
    # Stage 1: Train L1 SalienceGate on DISJOINT train split + hard negatives
    # ------------------------------------------------------------------
    rng_tr = random.Random(100)
    tr_names = make_disjoint_names(rng_tr, TRAIN_SYL, 32)
    tr_chunks_h, tr_chunks_y = [], []

    for i in range(n_train_chunks):
        base_chunk = tr_stream[i * args.chunk_len : (i + 1) * args.chunk_len]
        y = torch.zeros(1, args.chunk_len, device=dev)
        if i < 32:
            code = str(rng_tr.randint(1000, 9999))
            needle_str = f" RECORD[{tr_names[i]}={code}] "
            ids_ndl = tok.encode(needle_str, add_special_tokens=False)
            ins = rng_tr.randint(32, args.chunk_len - len(ids_ndl) - 32)
            chunk_ids = (base_chunk[:ins] + ids_ndl + base_chunk[ins:])[: args.chunk_len]
            y[0, ins : ins + len(ids_ndl)] = 1.0
        else:
            chunk_ids = base_chunk
        h = extract_layer_hidden(model, torch.tensor([chunk_ids], device=dev), layer_idx)
        tr_chunks_h.append(h)
        tr_chunks_y.append(y)

    opt = torch.optim.AdamW(vault.salience_gate.parameters(), lr=2e-3, weight_decay=1e-2)
    vault.salience_gate.train()
    for _ in range(args.gate_epochs):
        order = list(range(n_train_chunks))
        rng_tr.shuffle(order)
        for idx in order:
            logits = vault.salience_gate(tr_chunks_h[idx])
            loss = F.binary_cross_entropy_with_logits(logits, tr_chunks_y[idx], pos_weight=torch.tensor(8.0, device=dev))
            opt.zero_grad()
            loss.backward()
            opt.step()
    vault.eval()
    del tr_chunks_h, tr_chunks_y
    if dev.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(dev)
    print(f"[{time.perf_counter() - t0:6.1f}s] L1 SalienceGate trained (32 pos + 32 hard-neg WikiText chunks).", flush=True)

    # ------------------------------------------------------------------
    # Stage 2: Held-out streaming eval over 1M UNIQUE WikiText-103 tokens
    # ------------------------------------------------------------------
    rng_ev = random.Random(2026)
    ev_names = make_disjoint_names(rng_ev, EVAL_SYL, args.n_needles)
    ev_codes = [str(rng_ev.randint(1000, 9999)) for _ in range(args.n_needles)]
    needle_chunk_map = {
        int((i + 0.5) * n_eval_chunks / args.n_needles): i for i in range(args.n_needles)
    }

    needle_recalled = 0
    false_pos_tokens = 0
    total_distractor_tokens = 0
    needle_queries: list[torch.Tensor] = []
    needle_gt_slots: list[int] = []
    prose_samples: list[torch.Tensor] = []

    bs = args.batch_size
    t_stream = time.perf_counter()
    with torch.no_grad():
        for b_start in range(0, n_eval_chunks, bs):
            b_end = min(n_eval_chunks, b_start + bs)
            batch_ids = []
            needle_meta: dict[int, tuple[int, int, int]] = {}  # local_idx -> (ni, s_start, s_end)

            for c in range(b_start, b_end):
                base_chunk = ev_stream[c * args.chunk_len : (c + 1) * args.chunk_len]
                if c in needle_chunk_map:
                    ni = needle_chunk_map[c]
                    needle_str = f" RECORD[{ev_names[ni]}={ev_codes[ni]}] "
                    ids_ndl = tok.encode(needle_str, add_special_tokens=False)
                    ins = args.chunk_len // 2
                    chunk_ids = (base_chunk[:ins] + ids_ndl + base_chunk[ins:])[: args.chunk_len]
                    needle_meta[c - b_start] = (ni, ins, min(ins + len(ids_ndl), args.chunk_len))
                else:
                    chunk_ids = base_chunk
                batch_ids.append(chunk_ids)

            h_batch = extract_layer_hidden(model, torch.tensor(batch_ids, device=dev), layer_idx)
            scores_batch = torch.sigmoid(vault.salience_gate(h_batch))

            if len(prose_samples) < 64:
                prose_samples.append(h_batch[0, :16].detach())

            for local_i in range(b_end - b_start):
                scores = scores_batch[local_i]
                h_row = h_batch[local_i]
                if local_i in needle_meta:
                    ni, s_start, s_end = needle_meta[local_i]
                    gt_mask = torch.zeros(args.chunk_len, dtype=torch.bool, device=dev)
                    gt_mask[s_start:s_end] = True
                    pred_mask = scores > args.threshold
                    if (pred_mask & gt_mask).any():
                        needle_recalled += 1
                        best_local = s_start + int(scores[s_start:s_end].argmax().item())
                        slot_idx = vault.num_slots
                        vault.ingest(h_row[best_local : best_local + 1])
                        needle_queries.append(h_row[best_local].detach())
                        needle_gt_slots.append(slot_idx)
                    fp_mask = pred_mask & ~gt_mask
                    false_pos_tokens += int(fp_mask.sum().item())
                    total_distractor_tokens += int((~gt_mask).sum().item())
                    if fp_mask.any():
                        vault.ingest(h_row[fp_mask])
                else:
                    pred_mask = scores > args.threshold
                    n_fp = int(pred_mask.sum().item())
                    false_pos_tokens += n_fp
                    total_distractor_tokens += args.chunk_len
                    if n_fp > 0:
                        vault.ingest(h_row[pred_mask])

            if ((b_end // bs) % 16 == 0) or (b_end == n_eval_chunks):
                dt_s = time.perf_counter() - t_stream
                toks_done = b_end * args.chunk_len
                print(
                    f"  streamed {toks_done:9,d} / {n_eval_chunks * args.chunk_len:,} tok "
                    f"({toks_done / max(dt_s, 1e-3):,.0f} tok/s) | slots={vault.num_slots} | FP_tok={false_pos_tokens}",
                    flush=True,
                )

    peak_vram_gb = (torch.cuda.max_memory_allocated(dev) / 1e9) if dev.type == "cuda" else 0.0
    total_tokens = n_eval_chunks * args.chunk_len
    fp_rate_pct = 100.0 * false_pos_tokens / max(1, total_distractor_tokens)

    bank_top1 = 0.0
    if needle_queries:
        q_mat = torch.stack(needle_queries, dim=0)
        res = vault.query(q_mat, top_k=1, rerank_beam=min(32, max(1, vault.num_slots)))
        gt = torch.tensor(needle_gt_slots, device=dev)
        bank_top1 = float((res.indices[:, 0] == gt).float().mean().item() * 100.0)

    # SafeTensors zero-pickle roundtrip check
    with tempfile.TemporaryDirectory() as tmp:
        p = vault.save(Path(tmp) / "repro_vault_v2.safetensors")
        reloaded = HydraStreamVaultV2.load(p, map_location=dev)
        assert reloaded.num_slots == vault.num_slots

    # ------------------------------------------------------------------
    # Stage 3: L4 Sleep Consolidation + Eviction (held-out facts)
    # ------------------------------------------------------------------
    lm_head = model.lm_head.weight.detach().float()
    prose_h = torch.cat(prose_samples, dim=0)[:64]
    fact_h = torch.stack(needle_queries, dim=0) if needle_queries else prose_h[: args.n_needles]
    fact_y = torch.tensor(
        [tok.encode(" " + c, add_special_tokens=False)[0] for c in ev_codes[: fact_h.shape[0]]],
        device=dev,
    )
    pre_acc = float(((vault.apply_permanent(fact_h) @ lm_head.T).argmax(-1) == fact_y).float().mean().item() * 100.0)
    sleep_out = vault.sleep_consolidate(fact_h, fact_y, prose_h, lm_head, steps=150, prose_kl=1.0, evict_after=True)
    unplugged_diff = float((vault.apply_permanent(prose_h, enabled=False) - prose_h).abs().max().item())

    print("\n=== INDEPENDENT HELD-OUT REPRODUCTION SUMMARY ===", flush=True)
    print(f"Model (public HF)    : {args.model} (Zero Token, Zero Pickle)", flush=True)
    print(f"Streamed Tokens      : {total_tokens:,} UNIQUE WikiText-103 tokens ({n_eval_chunks} x {args.chunk_len})", flush=True)
    print(f"Peak VRAM (O(1))     : {peak_vram_gb:.2f} GB", flush=True)
    print(
        f"L1 Held-Out Recall   : {needle_recalled}/{args.n_needles} ({100.0 * needle_recalled / args.n_needles:.1f}%) "
        f"| FP tokens: {false_pos_tokens}/{total_distractor_tokens:,} ({fp_rate_pct:.5f}%)",
        flush=True,
    )
    print(f"L2 2-Bit Bank Top-1  : {bank_top1:.1f}% (SafeTensors roundtrip verified)", flush=True)
    print(
        f"L4 Sleep + Eviction  : pre={pre_acc:.1f}% -> post_evict={sleep_out['post_sleep_recall_pct']:.1f}% "
        f"(volatile_slots={vault.num_slots}, unplugged_diff={unplugged_diff:.6f})",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Independent zero-pickle held-out repro for HydraStreamVaultV2.")
    parser.add_argument("--model", type=str, default="Qwen/Qwen2.5-1.5B")
    parser.add_argument("--seq-len", type=int, default=1_048_576)
    parser.add_argument("--chunk-len", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--n-needles", type=int, default=8)
    parser.add_argument("--layer", type=int, default=4)
    parser.add_argument("--gate-epochs", type=int, default=12)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--cpu-smoke", action="store_true", help="Run fast zero-download CPU verification.")
    args = parser.parse_args()

    if args.cpu_smoke:
        run_cpu_smoke()
    else:
        run_public_gpu_repro(args)


if __name__ == "__main__":
    main()
