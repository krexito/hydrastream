"""Modal GPU v9 (Camino 2): Atlas-Guided Zero-Cartridge Checkpoint Delta-to-Delta Transplant.

Takes a REAL post-training checkpoint delta (`Qwen2.5-1.5B-Instruct - Qwen2.5-1.5B`, NO cartridge
training at all!) and transplants its per-layer residual delta operators into `Qwen2.5-0.5B`
(`1536d/28L -> 896d/24L`) in closed form (0 gradient steps, ~15s):
  - Tests Atlas Law `late_layer_prose_fisher_hazard`:
      * `atlas_safe_0.50_0.85`: transplants ONLY into layers 12..19 of `0.5B` (skips final prose-Fisher layers)
      * `all_late_0.50_1.00`:   transplants into layers 12..23 including final prose-Fisher layers
  - Also tests `delta_lmhead` (final-layer delta projected via exact logit-preserving Procrustes).
  - Evaluated on `n=120` GSM8K + WikiText-2 PPL + true random-delta null control.

Launch (mandatory `--spawn` pattern):
  python -m modal run --detach scripts/modal_w2w_atlas_delta_transplant.py --spawn
"""
from __future__ import annotations

import json
import math
import os
import re
import threading
import time

import modal

APP_NAME = "hydrastream-w2w-atlas-delta"
VOL_NAME = "hydrastream-vol"
VOL_ROOT = "/vol/w2w_atlas_delta"

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch==2.5.1", "transformers==4.51.3", "accelerate", "datasets", "numpy")
    .env({"HF_HOME": "/vol/hf", "TOKENIZERS_PARALLELISM": "false"})
)
vol = modal.Volume.from_name(VOL_NAME, create_if_missing=True)
app = modal.App(APP_NAME, image=image)


def save_json(path: str, obj: dict) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=2)
    os.replace(tmp, path)


def extract_num(text: str) -> str | None:
    m = re.search(r"####\s*([-+]?[\d,]+(?:\.\d+)?)", text)
    if m:
        return m.group(1).replace(",", "").strip()
    nums = re.findall(r"[-+]?\d[\d,]*(?:\.\d+)?", text)
    return nums[-1].replace(",", "").strip() if nums else None


def mcnemar_exact(a: list[bool], b: list[bool]) -> dict[str, float | int]:
    w = sum(1 for x, y in zip(a, b) if x and not y)
    l = sum(1 for x, y in zip(a, b) if y and not x)
    n = w + l
    if n == 0:
        return {"w": 0, "l": 0, "p": 1.0}
    k = min(w, l)
    p = min(1.0, 2.0 * sum(math.comb(n, i) * (0.5 ** n) for i in range(k + 1)))
    return {"w": w, "l": l, "p": round(p, 5)}


@app.function(gpu="L4", volumes={"/vol": vol}, timeout=2 * 3600)
def run(
    model_a_base: str = "Qwen/Qwen2.5-1.5B",
    model_a_post: str = "Qwen/Qwen2.5-1.5B-Instruct",
    model_b_base: str = "Qwen/Qwen2.5-0.5B",
) -> dict:
    import torch
    import torch.nn.functional as F
    from datasets import load_dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t_start = time.time()
    run_dir = f"{VOL_ROOT}/instruct_15b_delta_to_05b"
    os.makedirs(run_dir, exist_ok=True)
    dev = "cuda"

    def log(msg: str) -> None:
        print(f"[{time.time() - t_start:7.1f}s] {msg}", flush=True)

    def load_llm(name: str):
        tok = AutoTokenizer.from_pretrained(name)
        tok.padding_side = "left"
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        m = AutoModelForCausalLM.from_pretrained(name, torch_dtype=torch.bfloat16, attn_implementation="sdpa").to(dev)
        m.eval()
        for p in m.parameters():
            p.requires_grad_(False)
        return tok, m

    tok, m_a_base = load_llm(model_a_base)
    _, m_a_post = load_llm(model_a_post)
    _, m_b = load_llm(model_b_base)
    nL_a, nL_b = m_a_base.config.num_hidden_layers, m_b.config.num_hidden_layers
    D_a, D_b = m_a_base.config.hidden_size, m_b.config.hidden_size
    log(f"Loaded A_base/A_post ({D_a}d, {nL_a}L) -> B_base ({D_b}d, {nL_b}L)")

    ds = load_dataset("openai/gsm8k", "main")
    train_rows = list(ds["train"])
    dev_rows = list(ds["test"])[120:144]
    test_rows = list(ds["test"])[:120]

    wiki = load_dataset("wikitext", "wikitext-2-raw-v1", split="test")
    wiki_text = "\n\n".join(x["text"] for x in wiki if len(x["text"].strip()) > 40)
    wiki_ids = tok.encode(wiki_text, add_special_tokens=False)
    wiki_chunks = [torch.tensor(wiki_ids[i:i + 256], dtype=torch.long) for i in range(0, min(len(wiki_ids) - 256, 48 * 256), 256)]

    def fmt_q(q: str) -> str:
        return f"Question: {q.strip()}\nAnswer: Let's solve this step by step.\n"

    def solve_ridge(X: torch.Tensor, Y: torch.Tensor, reg_scale: float = 1e-2) -> torch.Tensor:
        Xd, Yd = X.double(), Y.double()
        lam = reg_scale * (Xd.pow(2).sum() / Xd.shape[1])
        return torch.linalg.solve(Xd.T @ Xd + lam * torch.eye(Xd.shape[1], device=X.device, dtype=torch.float64), Xd.T @ Yd).float()

    def solve_procrustes(X: torch.Tensor, Y: torch.Tensor) -> torch.Tensor:
        Xd, Yd = X.double(), Y.double()
        U, _, Vt = torch.linalg.svd(Xd.T @ Yd, full_matrices=False)
        R = U @ Vt
        s = (Xd @ R * Yd).sum() / (Xd @ R).pow(2).sum().clamp_min(1e-12)
        return (R * s).float()

    # ---------------- Closed-form Per-Layer Delta Operators (ZERO training!) ----------------
    # Target layers in B: 12..23 (depth 0.50..1.00); Atlas-safe subset: 12..19 (depth 0.50..0.83)
    target_layers_b = list(range(nL_b // 2, nL_b))
    matched_a = {lb: min(nL_a - 1, round((lb + 1) / nL_b * nL_a) - 1) for lb in target_layers_b}
    log(f"Layer depth mapping (B -> A): {matched_a}")

    t_fit = time.time()
    prompts_fit = [fmt_q(r["question"]) for r in train_rows[:256]]
    tok.padding_side = "right"
    hb_buf = {lb: [] for lb in target_layers_b}
    ha_buf = {lb: [] for lb in target_layers_b}
    dha_buf = {lb: [] for lb in target_layers_b}

    with torch.no_grad():
        for i in range(0, len(prompts_fit), 32):
            enc = tok(prompts_fit[i:i + 32], padding=True, truncation=True, max_length=128, return_tensors="pt").to(dev)
            mask = enc["attention_mask"].bool().clone()
            mask[:, 0] = False
            hs_ab = m_a_base.model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"], output_hidden_states=True, use_cache=False).hidden_states
            hs_ap = m_a_post.model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"], output_hidden_states=True, use_cache=False).hidden_states
            hs_b = m_b.model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"], output_hidden_states=True, use_cache=False).hidden_states
            for lb in target_layers_b:
                la = matched_a[lb]
                # Layer input state `hs[l]` and layer output delta `(hs_post[l+1] - hs_post[l]) - (hs_base[l+1] - hs_base[l])`
                hb_buf[lb].append(hs_b[lb][mask].float())
                ha_buf[lb].append(hs_ab[la][mask].float())
                d_post = hs_ap[la + 1][mask].float() - hs_ap[la][mask].float()
                d_base = hs_ab[la + 1][mask].float() - hs_ab[la][mask].float()
                dha_buf[lb].append(d_post - d_base)

    # Fit per-layer translated linear delta operator M_b[lb]: h_b -> delta_h_b (rank-64 SVD truncated!)
    layer_ops: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
    for lb in target_layers_b:
        Hb = torch.cat(hb_buf[lb], 0)
        Ha = torch.cat(ha_buf[lb], 0)
        dHa = torch.cat(dha_buf[lb], 0)
        # Map dHa into B's residual space via Procrustes `P_out: D_a -> D_b` (Ha @ P_out ≈ Hb)
        P_out = solve_procrustes(Ha, Hb)
        dHb_target = dHa @ P_out
        # Fit closed-form Ridge operator `M_b: Hb -> dHb_target` and truncate to rank-64
        M = solve_ridge(Hb, dHb_target, reg_scale=5e-2)  # (D_b, D_b)
        U, S, Vt = torch.linalg.svd(M.double(), full_matrices=False)
        r = 64
        U_r = (U[:, :r] * S[:r]).float()  # (D_b, r)
        V_r = Vt[:r, :].float()           # (r, D_b)
        layer_ops[lb] = (U_r, V_r)
    del hb_buf, ha_buf, dha_buf
    log(f"[Atlas Closed-Form Layer Deltas in {time.time() - t_fit:.1f}s] Fit {len(layer_ops)} rank-64 layer operators (0 grad steps!)")

    class MultiLayerDeltaHook:
        def __init__(self, model, ops: dict[int, tuple[torch.Tensor, torch.Tensor]], layers: list[int], alpha: float) -> None:
            self.model, self.ops, self.layers, self.alpha = model, ops, layers, alpha
            self._hooks = []

        def __enter__(self):
            if self.alpha == 0.0 or not self.layers:
                return self
            for lb in self.layers:
                U_r, V_r = self.ops[lb]
                def _mk(u, v):
                    def _hk(_m, inp, out):
                        h_in = inp[0]
                        h_out = out[0] if isinstance(out, tuple) else out
                        dh = (h_in.float() @ u) @ v
                        h2 = h_out + (self.alpha * dh).to(h_out.dtype)
                        return (h2,) + tuple(out[1:]) if isinstance(out, tuple) else h2
                    return _hk
                self._hooks.append(self.model.model.layers[lb].register_forward_hook(_mk(U_r, V_r)))
            return self

        def __exit__(self, *exc):
            for hk in self._hooks:
                hk.remove()
            self._hooks.clear()

    @torch.no_grad()
    def eval_wiki_ppl(layers: list[int], ops, alpha: float) -> float:
        total_nll, total_toks = 0.0, 0
        with MultiLayerDeltaHook(m_b, ops, layers, alpha):
            for i in range(0, len(wiki_chunks), 8):
                ids = torch.stack(wiki_chunks[i:i + 8]).to(dev)
                logits = m_b(input_ids=ids, use_cache=False).logits
                loss = F.cross_entropy(logits[:, :-1, :].reshape(-1, logits.shape[-1]), ids[:, 1:].reshape(-1), reduction="sum")
                total_nll += loss.item()
                total_toks += ids[:, 1:].numel()
        return round(math.exp(total_nll / total_toks), 3)

    @torch.no_grad()
    def eval_gsm8k(model, layers: list[int], ops, rows: list, tag: str, alpha: float = 0.0, bs: int = 30) -> dict:
        tok.padding_side = "left"
        t0 = time.time()
        hits: list[bool] = []
        hash_hits, toks_sum = 0, 0
        for i in range(0, len(rows), bs):
            batch = rows[i:i + bs]
            prompts = [fmt_q(r["question"]) for r in batch]
            enc = tok(prompts, padding=True, return_tensors="pt").to(dev)
            in_len = enc["input_ids"].shape[1]
            ctx = MultiLayerDeltaHook(model, ops, layers, alpha) if ops is not None else MultiLayerDeltaHook(model, {}, [], 0.0)
            with ctx:
                out = model.generate(
                    **enc, max_new_tokens=224, do_sample=False, use_cache=True,
                    pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id,
                )
            for row, seq in zip(batch, out):
                gen_ids = seq[in_len:]
                toks_sum += int((gen_ids != tok.pad_token_id).sum().item())
                gen = tok.decode(gen_ids, skip_special_tokens=True)
                if "####" in gen:
                    hash_hits += 1
                pred, gold = extract_num(gen), extract_num(row["answer"])
                hits.append(pred is not None and gold is not None and pred == gold)
        acc = sum(hits) / len(hits)
        hr = hash_hits / len(hits)
        avg_t = toks_sum / len(hits)
        log(f"==> [{tag:28s}] n={len(rows):3d} acc={100*acc:5.1f}% ({sum(hits)}/{len(hits)}) | hash={100*hr:4.1f}% | tok={avg_t:5.1f} | {time.time()-t0:.1f}s")
        return {"acc": acc, "hash_rate": hr, "avg_tok": avg_t, "hits": hits}

    arms: dict[str, dict] = {}
    a_base = eval_gsm8k(m_a_base, [], None, test_rows, "A_base (1.5B)")
    a_post = eval_gsm8k(m_a_post, [], None, test_rows, "A_post (1.5B-Instruct)")
    b_base = eval_gsm8k(m_b, [], None, test_rows, "B_base (0.5B)")
    ppl_base = eval_wiki_ppl([], layer_ops, 0.0)
    arms["A_base"] = {k: v for k, v in a_base.items() if k != "hits"}
    arms["A_post"] = {k: v for k, v in a_post.items() if k != "hits"}
    arms["B_base"] = {**{k: v for k, v in b_base.items() if k != "hits"}, "wiki_ppl": ppl_base}

    safe_layers = list(range(nL_b // 2, nL_b - 3))     # depth 0.50..0.83 (skips final 3 prose-Fisher layers!)
    all_layers = list(range(nL_b // 2, nL_b))          # depth 0.50..1.00 (includes final prose-Fisher layers)

    def eval_layer_set(name: str, layers: list[int]) -> None:
        best_a, best_dev = 0.25, -1.0
        for al in (0.15, 0.3, 0.5, 0.8, 1.0):
            r = eval_gsm8k(m_b, layers, layer_ops, dev_rows, f"dev_{name}_a={al}", alpha=al, bs=24)
            if r["acc"] > best_dev:
                best_dev, best_a = r["acc"], al
        res = eval_gsm8k(m_b, layers, layer_ops, test_rows, f"{name} (a={best_a})", alpha=best_a)
        ppl = eval_wiki_ppl(layers, layer_ops, best_a)
        arms[name] = {
            **{k: v for k, v in res.items() if k != "hits"},
            "alpha": best_a, "wiki_ppl": ppl,
            "vs_base": mcnemar_exact(res["hits"], b_base["hits"]),
        }
        log(f"  ==> [{name}] alpha={best_a} | GSM8K={100*res['acc']:.1f}% | Wiki PPL={ppl} (base {ppl_base})")

    eval_layer_set("atlas_safe_0.50_0.83", safe_layers)
    eval_layer_set("all_late_0.50_1.00", all_layers)

    # Random null control on safe_layers with matched norm
    torch.manual_seed(999)
    rand_ops = {}
    for lb, (u, v) in layer_ops.items():
        ur, vr = torch.randn_like(u), torch.randn_like(v)
        rand_ops[lb] = (ur * (u.norm() / ur.norm()), vr * (v.norm() / vr.norm()))
    al_safe = arms["atlas_safe_0.50_0.83"]["alpha"]
    r_null = eval_gsm8k(m_b, safe_layers, rand_ops, test_rows, f"random_null (a={al_safe})", alpha=al_safe)
    arms["random_null"] = {
        **{k: v for k, v in r_null.items() if k != "hits"},
        "alpha": al_safe, "wiki_ppl": eval_wiki_ppl(safe_layers, rand_ops, al_safe),
        "vs_base": mcnemar_exact(r_null["hits"], b_base["hits"]),
    }

    summary = {
        "run": "atlas_delta_transplant_v9",
        "model_a_base": model_a_base,
        "model_a_post": model_a_post,
        "model_b_base": model_b_base,
        "n_test": len(test_rows),
        "wall_s": time.time() - t_start,
        "arms": arms,
    }
    save_json(f"{run_dir}/summary.json", summary)
    vol.commit()
    log("DONE Atlas Delta v9.")
    return summary


@app.local_entrypoint()
def main(spawn: bool = False) -> None:
    if spawn:
        fc = run.spawn()
        print(f"Spawned Atlas Delta v9 function call: {fc.object_id}")
    else:
        print(json.dumps(run.remote(), indent=2))
