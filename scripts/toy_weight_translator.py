"""CPU Toy Benchmark: Zero-Shot Weight-to-Weight Cartridge Translation (`Model A -> Model B`).

Validates the core HydraStream Weight-to-Weight Translator hypothesis and ablates:
  1. Manifold-clean (minimum-norm, `weight_decay`) Cartridge A training (kills nullspace noise).
  2. Pure Linear Weight Translator (`k_skip + v_skip`) vs Lean Weight-Space Transformer `F_phi`.
  3. Unlabeled Anchor Ridge/Procrustes warm-start of `k_skip` (using generic unlabeled text only).

Setup:
  - Model A (`d=64, L=2, H=4`) and Model B (`d=96, L=3, H=6`) are two completely different
    frozen Transformer LMs with independent random weights and coordinate systems.
  - 200 fictional worlds (180 train, 20 strictly unseen test) have disjoint 2-token entities
    and uniformly random `(e1, e2, rel) -> val` facts (`V_val=24`, chance = `4.17%`).
  - Cartridges (`DirectKVBank`, `S=16` slots) are trained ONLY on Model A (fresh random seed
    per world -> arbitrary slot permutations).
  - Translators are trained ONLY on Worlds `0..179` via **Functional End-to-End Loss** through
    frozen Model B (zero `theta_B` targets, zero weight-space MSE).
  - Evaluated ZERO-SHOT on the 20 unseen test worlds: 1 forward pass, 0 grad steps on Model B.
"""
from __future__ import annotations

import random
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

from hydrastream.cartridges.base import RMSNorm, SideTransformerBlock
from hydrastream.cartridges.translator import DirectKVBank, WeightSpaceTransformerTranslator


class ToyTransformerLM(nn.Module):
    """Small frozen causal Transformer LM with an explicit Read/Write split layer."""

    def __init__(
        self,
        vocab_size: int,
        d_model: int,
        n_layers: int,
        n_heads: int,
        split_layer: int,
        *,
        seed: int,
    ) -> None:
        super().__init__()
        gen = torch.Generator().manual_seed(seed)
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.n_layers = n_layers
        self.n_heads = n_heads
        self.split_layer = split_layer

        self.embed = nn.Embedding(vocab_size, d_model)
        self.blocks = nn.ModuleList(
            [SideTransformerBlock(d_model, n_heads=n_heads, d_ff=2 * d_model) for _ in range(n_layers)]
        )
        self.norm = RMSNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

        with torch.no_grad():
            for p in self.parameters():
                if p.ndim >= 2:
                    p.copy_(torch.randn(p.shape, generator=gen) * (1.0 / (p.shape[-1] ** 0.5)))

        for p in self.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def encode_read_half(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Frozen acyclic Read half: returns hidden states right before `split_layer`."""
        T = input_ids.shape[1]
        pos_ids = torch.arange(T, device=input_ids.device, dtype=torch.long)
        h = self.embed(input_ids)
        for blk in self.blocks[: self.split_layer]:
            h, _ = blk(h, pos_ids=pos_ids)
        return h

    def forward_write_half(self, h_read: torch.Tensor, delta_h: torch.Tensor | None = None) -> torch.Tensor:
        """Frozen Write half: injects `delta_h` at `split_layer` and returns final-token logits."""
        h = h_read if delta_h is None else (h_read + delta_h)
        T = h.shape[1]
        pos_ids = torch.arange(T, device=h.device, dtype=torch.long)
        for blk in self.blocks[self.split_layer :]:
            h, _ = blk(h, pos_ids=pos_ids)
        h = self.norm(h)
        return self.lm_head(h[:, -1, :])  # (B, vocab_size)


def generate_disjoint_worlds(
    n_train: int = 180,
    n_test: int = 20,
    facts_per_world: int = 8,
    n_sub: int = 32,
    n_rel: int = 4,
    n_val: int = 24,
    seed: int = 42,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int]:
    """Generate fictional worlds where test 2-token entities NEVER appear in any train world."""
    rng = random.Random(seed)
    rel_offset = n_sub
    val_offset = n_sub + n_rel
    vocab_size = n_sub + n_rel + n_val

    all_entities = [(e1, e2) for e1 in range(n_sub) for e2 in range(n_sub)]
    rng.shuffle(all_entities)

    n_test_ents = n_test * facts_per_world
    test_ent_pool = all_entities[:n_test_ents]
    train_ent_pool = all_entities[n_test_ents:]

    train_x, train_y = [], []
    for _ in range(n_train):
        ents = rng.sample(train_ent_pool, facts_per_world)
        train_x.append([[e1, e2, rel_offset + rng.randrange(n_rel)] for (e1, e2) in ents])
        train_y.append([val_offset + rng.randrange(n_val) for _ in range(facts_per_world)])

    test_x, test_y = [], []
    for w in range(n_test):
        ents = test_ent_pool[w * facts_per_world : (w + 1) * facts_per_world]
        test_x.append([[e1, e2, rel_offset + rng.randrange(n_rel)] for (e1, e2) in ents])
        test_y.append([val_offset + rng.randrange(n_val) for _ in range(facts_per_world)])

    return (
        torch.tensor(train_x, dtype=torch.long),  # (N_tr, F, 3)
        torch.tensor(train_y, dtype=torch.long),  # (N_tr, F)
        torch.tensor(test_x, dtype=torch.long),   # (N_te, F, 3)
        torch.tensor(test_y, dtype=torch.long),   # (N_te, F)
        vocab_size,
    )


def train_cartridges_batched_on_a(
    model_a: ToyTransformerLM,
    h_read_a: torch.Tensor,
    targets: torch.Tensor,
    *,
    n_slots: int = 16,
    tau: float = 0.25,
    steps: int = 120,
    lr: float = 0.08,
    weight_decay: float = 2e-2,
    seed: int = 1000,
) -> tuple[torch.Tensor, torch.Tensor, float]:
    """Train `N` independent `DirectKVBank` cartridges in parallel ONLY on Model A.

    Uses `weight_decay` so `(K_A, V_A)` converge to minimum-norm manifold-clean weights
    without arbitrary nullspace noise, while keeping independent random slot init per world.
    """
    gen = torch.Generator().manual_seed(seed)
    N, F_q, T_q, D_a = h_read_a.shape

    keys = nn.Parameter(torch.randn(N, n_slots, D_a, generator=gen) * 0.05)
    vals = nn.Parameter(torch.zeros(N, n_slots, D_a))
    opt = torch.optim.AdamW([keys, vals], lr=lr, weight_decay=weight_decay)

    h_flat = h_read_a.reshape(N * F_q, T_q, D_a)
    h_last = h_flat[:, -1:, :]  # Query state at final token (N*F, 1, D_a)
    y_flat = targets.reshape(N * F_q)

    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        k_exp = keys.unsqueeze(1).expand(N, F_q, n_slots, D_a).reshape(N * F_q, n_slots, D_a)
        v_exp = vals.unsqueeze(1).expand(N, F_q, n_slots, D_a).reshape(N * F_q, n_slots, D_a)
        delta_last = DirectKVBank.apply_kv(h_last, k_exp, v_exp, n_heads=1, tau=tau)
        delta = torch.zeros_like(h_flat)
        delta[:, -1:, :] = delta_last
        logits = model_a.forward_write_half(h_flat, delta)
        # Manifold-anchoring: encourage attended keys to align with actual h_last queries
        q_n = F.normalize(h_last.squeeze(1).float(), dim=-1)
        k_n = F.normalize(k_exp.float(), dim=-1)
        max_cos = torch.bmm(k_n, q_n.unsqueeze(-1)).squeeze(-1).max(dim=-1).values
        loss = F.cross_entropy(logits, y_flat) + 0.5 * (1.0 - max_cos).mean()
        loss.backward()
        opt.step()

    with torch.no_grad():
        k_exp = keys.unsqueeze(1).expand(N, F_q, n_slots, D_a).reshape(N * F_q, n_slots, D_a)
        v_exp = vals.unsqueeze(1).expand(N, F_q, n_slots, D_a).reshape(N * F_q, n_slots, D_a)
        delta_last = DirectKVBank.apply_kv(h_last, k_exp, v_exp, n_heads=1, tau=tau)
        delta = torch.zeros_like(h_flat)
        delta[:, -1:, :] = delta_last
        logits = model_a.forward_write_half(h_flat, delta)
        acc = (logits.argmax(dim=-1) == y_flat).float().mean().item()
    return keys.detach().clone(), vals.detach().clone(), acc


@torch.no_grad()
def fit_anchor_ridge_k_skip(
    model_a: ToyTransformerLM,
    model_b: ToyTransformerLM,
    n_sub: int = 32,
    n_rel: int = 4,
    n_anchors: int = 400,
    ridge_lambda: float = 1e-1,
    seed: int = 777,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fit a closed-form Ridge map `h_read_A -> h_read_B` using ONLY generic unlabeled prompts."""
    rng = random.Random(seed)
    xs = [[rng.randrange(n_sub), rng.randrange(n_sub), n_sub + rng.randrange(n_rel)] for _ in range(n_anchors)]
    x_t = torch.tensor(xs, dtype=torch.long)
    ha = model_a.encode_read_half(x_t).reshape(-1, model_a.d_model).float()
    hb = model_b.encode_read_half(x_t).reshape(-1, model_b.d_model).float()

    # Solve min || [ha, 1] @ W - hb ||^2 + lambda ||W||^2
    ones = torch.ones(ha.shape[0], 1)
    X = torch.cat([ha, ones], dim=-1)
    reg = ridge_lambda * torch.eye(X.shape[1])
    reg[-1, -1] = 0.0
    W = torch.linalg.solve(X.T @ X + reg, X.T @ hb)  # (d_A + 1, d_B)
    weight = W[:-1, :].T.contiguous()  # (d_B, d_A)
    bias = W[-1, :].contiguous()       # (d_B,)
    return weight, bias


def evaluate_translator_batched(
    translator: nn.Module,
    model_b: ToyTransformerLM,
    k_a: torch.Tensor,
    v_a: torch.Tensor,
    h_b: torch.Tensor,
    y: torch.Tensor,
    *,
    tau: float,
    permute_slots: bool = False,
) -> tuple[float, float]:
    """Evaluate zero-shot weight translation across `N` worlds; returns `(acc, ms_per_cart)`."""
    translator.eval()
    N, F_q, T_q, D_b = h_b.shape
    S = k_a.shape[1]
    if permute_slots:
        perm = torch.randperm(S)
        k_a = k_a[:, perm, :]
        v_a = v_a[:, perm, :]

    t0 = time.perf_counter()
    with torch.no_grad():
        k_b, v_b = translator(k_a, v_a)
        h_flat = h_b.reshape(N * F_q, T_q, D_b)
        k_exp = k_b.unsqueeze(1).expand(N, F_q, S, D_b).reshape(N * F_q, S, D_b)
        v_exp = v_b.unsqueeze(1).expand(N, F_q, S, D_b).reshape(N * F_q, S, D_b)
        delta_last = DirectKVBank.apply_kv(h_flat[:, -1:, :], k_exp, v_exp, n_heads=1, tau=tau)
        delta_b = torch.zeros_like(h_flat)
        delta_b[:, -1:, :] = delta_last
        logits_b = model_b.forward_write_half(h_flat, delta_b)
        acc = (logits_b.argmax(dim=-1) == y.reshape(N * F_q)).float().mean().item()
    ms = (time.perf_counter() - t0) * 1000.0 / N
    return acc, ms


@torch.no_grad()
def evaluate_oracle_k_v_only(
    translator: nn.Module,
    model_b: ToyTransformerLM,
    k_a: torch.Tensor,
    v_a: torch.Tensor,
    h_a: torch.Tensor,
    h_b: torch.Tensor,
    y: torch.Tensor,
    *,
    tau: float,
) -> float:
    """Diagnostic: use Model A's exact slot attention weights, and ONLY translate `V_A -> V_B`."""
    translator.eval()
    N, F_q, T_q, D_a = h_a.shape
    D_b = h_b.shape[-1]
    S = k_a.shape[1]
    _, v_b = translator(k_a, v_a)

    h_a_last = h_a.reshape(N * F_q, T_q, D_a)[:, -1:, :].float()
    k_a_exp = k_a.unsqueeze(1).expand(N, F_q, S, D_a).reshape(N * F_q, S, D_a).float()
    v_b_exp = v_b.unsqueeze(1).expand(N, F_q, S, D_b).reshape(N * F_q, S, D_b).float()

    q_n = F.normalize(h_a_last, dim=-1)
    k_n = F.normalize(k_a_exp, dim=-1)
    scale = (float(D_a) ** 0.5) / float(tau)
    attn_a = torch.softmax(torch.bmm(q_n, k_n.transpose(-2, -1)) * scale, dim=-1)
    delta_last = torch.bmm(attn_a, v_b_exp)

    h_b_flat = h_b.reshape(N * F_q, T_q, D_b)
    delta_b = torch.zeros_like(h_b_flat)
    delta_b[:, -1:, :] = delta_last.to(h_b_flat.dtype)
    logits_b = model_b.forward_write_half(h_b_flat, delta_b)
    return (logits_b.argmax(dim=-1) == y.reshape(N * F_q)).float().mean().item()


def train_and_eval_variant(
    name: str,
    translator: WeightSpaceTransformerTranslator,
    model_b: ToyTransformerLM,
    tr_k_a: torch.Tensor,
    tr_v_a: torch.Tensor,
    tr_h_b: torch.Tensor,
    tr_y: torch.Tensor,
    te_k_a: torch.Tensor,
    te_v_a: torch.Tensor,
    te_h_b: torch.Tensor,
    te_y: torch.Tensor,
    *,
    tau: float,
    n_steps: int = 350,
    batch_worlds: int = 24,
    lr: float = 4e-3,
    weight_decay: float = 1e-2,
) -> dict[str, float]:
    """Train translator via Functional End-to-End Loss on frozen Model B and evaluate zero-shot."""
    N, F_q, T_q, D_b = tr_h_b.shape
    S = tr_k_a.shape[1]
    opt = torch.optim.AdamW(translator.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_steps)

    best_te = 0.0
    t0 = time.perf_counter()
    translator.train()
    for step in range(1, n_steps + 1):
        idx = torch.randint(0, N, (batch_worlds,))
        k_a_b, v_a_b = tr_k_a[idx], tr_v_a[idx]
        h_b_b, y_b = tr_h_b[idx], tr_y[idx]

        opt.zero_grad(set_to_none=True)
        k_b_hat, v_b_hat = translator(k_a_b, v_a_b)
        h_flat = h_b_b.reshape(batch_worlds * F_q, T_q, D_b)
        k_exp = k_b_hat.unsqueeze(1).expand(batch_worlds, F_q, S, D_b).reshape(batch_worlds * F_q, S, D_b)
        v_exp = v_b_hat.unsqueeze(1).expand(batch_worlds, F_q, S, D_b).reshape(batch_worlds * F_q, S, D_b)
        delta_last = DirectKVBank.apply_kv(h_flat[:, -1:, :], k_exp, v_exp, n_heads=1, tau=tau)
        delta_b = torch.zeros_like(h_flat)
        delta_b[:, -1:, :] = delta_last
        logits_b = model_b.forward_write_half(h_flat, delta_b)
        loss = F.cross_entropy(logits_b, y_b.reshape(batch_worlds * F_q))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(translator.parameters(), 1.0)
        opt.step()
        sched.step()

        if step in (100, 200, n_steps):
            tr_acc, _ = evaluate_translator_batched(translator, model_b, tr_k_a[:30], tr_v_a[:30], tr_h_b[:30], tr_y[:30], tau=tau)
            te_acc, _ = evaluate_translator_batched(translator, model_b, te_k_a, te_v_a, te_h_b, te_y, tau=tau)
            best_te = max(best_te, te_acc)
            translator.train()
            print(f"  [{name}] step {step:3d}/{n_steps} | loss={loss.item():.3f} | train={100*tr_acc:.1f}% | UNSEEN_test={100*te_acc:.1f}%")

    te_acc, ms = evaluate_translator_batched(translator, model_b, te_k_a, te_v_a, te_h_b, te_y, tau=tau)
    perm_acc, _ = evaluate_translator_batched(translator, model_b, te_k_a, te_v_a, te_h_b, te_y, tau=tau, permute_slots=True)
    return {
        "size_mb": translator.size_mb_fp16(),
        "train_sec": time.perf_counter() - t0,
        "te_acc": te_acc,
        "best_te": max(best_te, te_acc),
        "perm_acc": perm_acc,
        "ms_per_cart": ms,
    }


def main() -> None:
    torch.manual_seed(0)
    t_start = time.perf_counter()

    n_train, n_test, facts_per_world = 180, 20, 8
    n_slots, tau = 16, 0.25

    tr_x, tr_y, te_x, te_y, vocab_size = generate_disjoint_worlds(
        n_train=n_train, n_test=n_test, facts_per_world=facts_per_world, seed=42
    )
    model_a = ToyTransformerLM(vocab_size, d_model=64, n_layers=2, n_heads=4, split_layer=1, seed=101)
    model_b = ToyTransformerLM(vocab_size, d_model=96, n_layers=3, n_heads=6, split_layer=1, seed=202)
    print(f"Worlds: {n_train} train, {n_test} strictly-unseen test ({facts_per_world} facts/world, chance=4.2%)")
    print(f"Model A (frozen): d={model_a.d_model}, L={model_a.n_layers}, H={model_a.n_heads}")
    print(f"Model B (frozen): d={model_b.d_model}, L={model_b.n_layers}, H={model_b.n_heads}")

    # Precompute frozen Read-half states
    tr_h_a = model_a.encode_read_half(tr_x.reshape(-1, 3)).reshape(n_train, facts_per_world, 3, model_a.d_model)
    tr_h_b = model_b.encode_read_half(tr_x.reshape(-1, 3)).reshape(n_train, facts_per_world, 3, model_b.d_model)
    te_h_a = model_a.encode_read_half(te_x.reshape(-1, 3)).reshape(n_test, facts_per_world, 3, model_a.d_model)
    te_h_b = model_b.encode_read_half(te_x.reshape(-1, 3)).reshape(n_test, facts_per_world, 3, model_b.d_model)

    # Step 1: Batched minimum-norm Cartridge A training
    t1 = time.perf_counter()
    tr_k_a, tr_v_a, tr_acc_a = train_cartridges_batched_on_a(
        model_a, tr_h_a, tr_y, n_slots=n_slots, tau=tau, weight_decay=2e-2, seed=1000
    )
    te_k_a, te_v_a, te_acc_a = train_cartridges_batched_on_a(
        model_a, te_h_a, te_y, n_slots=n_slots, tau=tau, weight_decay=2e-2, seed=5000
    )
    print(
        f"[Step 1] Trained {n_train + n_test} min-norm cartridges ONLY on Model A in {time.perf_counter() - t1:.1f}s "
        f"| Train acc={100*tr_acc_a:.1f}% | Test acc={100*te_acc_a:.1f}%"
    )

    # Frozen Model B Base
    with torch.no_grad():
        base_b_acc = (
            model_b.forward_write_half(te_h_b.reshape(-1, 3, model_b.d_model)).argmax(dim=-1) == te_y.reshape(-1)
        ).float().mean().item()
    print(f"[Baseline] Frozen Model B Base (no cartridge) = {100*base_b_acc:.1f}% (chance=4.2%)\n")

    # Closed-form unlabeled anchor Ridge alignment for `k_skip` (at final query token)
    ridge_w, ridge_b = fit_anchor_ridge_k_skip(model_a, model_b)

    # Variant A: Pure Linear Weight Translator (n_layers=0)
    t_lin = WeightSpaceTransformerTranslator(model_a.d_model, model_b.d_model, d_trans=64, n_layers=0, n_heads=4, d_ff=128)
    for p in list(t_lin.k_head.parameters()) + list(t_lin.v_head.parameters()):
        p.requires_grad_(False)
    res_lin = train_and_eval_variant("Linear-Only", t_lin, model_b, tr_k_a, tr_v_a, tr_h_b, tr_y, te_k_a, te_v_a, te_h_b, te_y, tau=tau)
    res_lin["oracle_k"] = evaluate_oracle_k_v_only(t_lin, model_b, te_k_a, te_v_a, te_h_a, te_h_b, te_y, tau=tau)

    # Variant B: Lean Weight-Space Transformer (1L, d_trans=64)
    t_ws = WeightSpaceTransformerTranslator(model_a.d_model, model_b.d_model, d_trans=64, n_layers=1, n_heads=4, d_ff=128)
    res_ws = train_and_eval_variant("WeightTrans-1L", t_ws, model_b, tr_k_a, tr_v_a, tr_h_b, tr_y, te_k_a, te_v_a, te_h_b, te_y, tau=tau)
    res_ws["oracle_k"] = evaluate_oracle_k_v_only(t_ws, model_b, te_k_a, te_v_a, te_h_a, te_h_b, te_y, tau=tau)

    # Variant C: Lean Weight-Space Transformer + Unlabeled Anchor Ridge warm-start on k_skip
    t_anc = WeightSpaceTransformerTranslator(model_a.d_model, model_b.d_model, d_trans=64, n_layers=1, n_heads=4, d_ff=128)
    with torch.no_grad():
        t_anc.k_skip.weight.copy_(ridge_w)
        t_anc.k_skip.bias.copy_(ridge_b)
    res_anc = train_and_eval_variant("WT-1L+Anchor", t_anc, model_b, tr_k_a, tr_v_a, tr_h_b, tr_y, te_k_a, te_v_a, te_h_b, te_y, tau=tau)
    res_anc["oracle_k"] = evaluate_oracle_k_v_only(t_anc, model_b, te_k_a, te_v_a, te_h_a, te_h_b, te_y, tau=tau)

    print("\n=== ZERO-SHOT WEIGHT-TO-WEIGHT TRANSPLANT ABLATION (20 UNSEEN WORLDS) ===")
    print(f"Model A + Cartridge A (source) : {100*te_acc_a:.1f}%")
    print(f"Model B Base (no cartridge)    : {100*base_b_acc:.1f}% (chance 4.2%)")
    for label, r in [("Linear-Only", res_lin), ("WeightTrans-1L", res_ws), ("WT-1L + Anchor", res_anc)]:
        print(
            f"{label:16s} | size={r['size_mb']:.3f} MB | {r['ms_per_cart']:.2f} ms/cart "
            f"| UNSEEN={100*r['te_acc']:.1f}% (peak {100*r['best_te']:.1f}%) | Oracle-K(V-only)={100*r['oracle_k']:.1f}% | Perm={100*r['perm_acc']:.1f}%"
        )
    print(f"Total wall-clock: {time.perf_counter() - t_start:.1f}s")


if __name__ == "__main__":
    main()
