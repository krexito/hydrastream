"""CPU Moonshot Benchmark: Cross-Tokenizer + Zero-Shot Transitive Universal Bus (`A -> U -> C`).

Three completely different frozen Transformer brains with DIFFERENT architectures AND DIFFERENT tokenizers:
  - Brain A: `d=64,  L=2, H=4` | Tokenizer A: Bigram BPE (`[c0c1, c2c3, c4c5, rel_A]`, T=4)
  - Brain B: `d=96,  L=3, H=6` | Tokenizer B: Offset-Split BPE (`[c0, c1c2, c3c4, c5, rel_B]`, T=5)
  - Brain C: `d=128, L=4, H=8` | Tokenizer C: Char-Level (`[c0, c1, c2, c3, c4, c5, rel_C]`, T=7)

All three brains have independently shuffled value-token IDs, different sequence lengths,
and zero overlapping token boundaries between A, B, and C.

Universal Bus Protocol (USB-C for Intelligence):
  - Stage 1 (Worlds 0..99, ONLY Brains A & B exist):
      Jointly train `E_A: A -> U`, `E_B: B -> U`, and shared `D_B: U -> B` (`d_U = 80`) via
      Functional End-to-End Loss on frozen Brain B (`A -> U -> B` + `B -> U -> B` through the
      same `D_B`, locking `E_A` and `E_B` into the identical Universal Bus `U`).
  - Stage 2 (Worlds 100..199, Brain A is COMPLETELY OFFLINE):
      Freeze `E_B`. Train ONLY `D_C: U -> C` via Functional Loss on frozen Brain C (`B -> U -> C`).
  - Stage 3 (20 STRICTLY UNSEEN Worlds 200..219, disjoint 6-char fictional entities):
      1. Cross-Tokenizer `A -> U -> B` (0 grad steps on B)
      2. Cross-Tokenizer `B -> U -> C` (0 grad steps on C)
      3. **ZERO-SHOT TRANSITIVE `A -> U -> C`** (Brain A and Brain C NEVER met during training!)
"""
from __future__ import annotations

import random
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

from hydrastream.cartridges.translator import DirectKVBank
from scripts.toy_weight_translator import ToyTransformerLM


class LinearBusAdapter(nn.Module):
    """Lightweight linear encoder/decoder between a model's `(K, V)` space and Universal Bus `U`."""

    def __init__(self, d_in: int, d_out: int) -> None:
        super().__init__()
        self.k_proj = nn.Linear(d_in, d_out, bias=True)
        self.v_proj = nn.Linear(d_in, d_out, bias=True)

    def forward(self, k: torch.Tensor, v: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.k_proj(k), self.v_proj(v)

    def size_kb_fp16(self) -> float:
        return sum(p.numel() for p in self.parameters()) * 2 / 1024.0


class ResidualMLPBusAdapter(nn.Module):
    """Linear skip + zero-initialized residual MLP for nonlinear cross-tokenizer translation."""

    def __init__(self, d_in: int, d_out: int, d_hidden: int = 192, dropout: float = 0.1) -> None:
        super().__init__()
        self.k_skip = nn.Linear(d_in, d_out, bias=True)
        self.v_skip = nn.Linear(d_in, d_out, bias=True)
        self.k_mlp = nn.Sequential(
            nn.LayerNorm(d_in),
            nn.Linear(d_in, d_hidden),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(d_hidden, d_out, bias=False),
        )
        self.v_mlp = nn.Sequential(
            nn.LayerNorm(d_in),
            nn.Linear(d_in, d_hidden),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(d_hidden, d_out, bias=False),
        )
        nn.init.zeros_(self.k_mlp[-1].weight)
        nn.init.zeros_(self.v_mlp[-1].weight)

    def forward(self, k: torch.Tensor, v: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.k_skip(k) + self.k_mlp(k), self.v_skip(v) + self.v_mlp(v)

    def size_kb_fp16(self) -> float:
        return sum(p.numel() for p in self.parameters()) * 2 / 1024.0


class CrossTokenizerSuite:
    """Three incompatible tokenizers over the same 6-char fictional entities (`alphabet=8`, `262k` entities)."""

    def __init__(self, alphabet: int = 8, n_rel: int = 4, n_val: int = 24, seed: int = 7) -> None:
        self.alphabet = alphabet
        self.n_rel = n_rel
        self.n_val = n_val
        rng = random.Random(seed)

        # Independently shuffled value-token mappings per tokenizer
        self.val_perm_a = list(range(n_val))
        self.val_perm_b = list(range(n_val))
        self.val_perm_c = list(range(n_val))
        rng.shuffle(self.val_perm_a)
        rng.shuffle(self.val_perm_b)
        rng.shuffle(self.val_perm_c)

        # Vocab sizes:
        # A: bigrams (A^2=64) + rel (4) + val (24) = 92
        self.rel_off_a = alphabet * alphabet
        self.val_off_a = self.rel_off_a + n_rel
        self.vocab_a = self.val_off_a + n_val

        # B: unigrams (8) + bigrams (64) + rel (4) + val (24) = 100
        self.bi_off_b = alphabet
        self.rel_off_b = alphabet + alphabet * alphabet
        self.val_off_b = self.rel_off_b + n_rel
        self.vocab_b = self.val_off_b + n_val

        # C: chars (8) + rel (4) + val (24) = 36
        self.rel_off_c = alphabet
        self.val_off_c = self.rel_off_c + n_rel
        self.vocab_c = self.val_off_c + n_val

    def encode_a(self, chars: tuple[int, ...], rel: int, val: int) -> tuple[list[int], int]:
        """Bigram BPE: `[c0c1, c2c3, c4c5, rel_A]` (T=4)."""
        a = self.alphabet
        toks = [
            chars[0] * a + chars[1],
            chars[2] * a + chars[3],
            chars[4] * a + chars[5],
            self.rel_off_a + rel,
        ]
        return toks, self.val_off_a + self.val_perm_a[val]

    def encode_b(self, chars: tuple[int, ...], rel: int, val: int) -> tuple[list[int], int]:
        """Offset-Split BPE: `[c0, c1c2, c3c4, c5, rel_B]` (T=5, zero shared boundaries with A!)."""
        a = self.alphabet
        toks = [
            chars[0],
            self.bi_off_b + chars[1] * a + chars[2],
            self.bi_off_b + chars[3] * a + chars[4],
            chars[5],
            self.rel_off_b + rel,
        ]
        return toks, self.val_off_b + self.val_perm_b[val]

    def encode_c(self, chars: tuple[int, ...], rel: int, val: int) -> tuple[list[int], int]:
        """Char-level: `[c0, c1, c2, c3, c4, c5, rel_C]` (T=7)."""
        toks = list(chars) + [self.rel_off_c + rel]
        return toks, self.val_off_c + self.val_perm_c[val]


def generate_cross_tokenizer_worlds(
    toks: CrossTokenizerSuite,
    n_stage1: int = 120,
    n_stage2: int = 120,
    n_test: int = 20,
    facts_per_world: int = 8,
    seed: int = 42,
) -> dict[str, dict[str, torch.Tensor]]:
    """Generate disjoint 6-char fictional worlds tokenized simultaneously into Tokenizers A, B, C."""
    rng = random.Random(seed)
    total_worlds = n_stage1 + n_stage2 + n_test

    # Sample unique 6-char entities so test entities NEVER appear in Stage 1 or Stage 2
    seen: set[tuple[int, ...]] = set()
    needed_test = n_test * facts_per_world
    test_ents: list[tuple[int, ...]] = []
    while len(test_ents) < needed_test:
        e = tuple(rng.randrange(toks.alphabet) for _ in range(6))
        if e not in seen:
            seen.add(e)
            test_ents.append(e)

    train_ents: list[tuple[int, ...]] = []
    needed_train = 1200
    while len(train_ents) < needed_train:
        e = tuple(rng.randrange(toks.alphabet) for _ in range(6))
        if e not in seen:
            seen.add(e)
            train_ents.append(e)

    def _pack(world_specs: list[list[tuple[tuple[int, ...], int, int]]]) -> dict[str, torch.Tensor]:
        xa, ya, xb, yb, xc, yc = [], [], [], [], [], []
        for w in world_specs:
            wxa, wya, wxb, wyb, wxc, wyc = [], [], [], [], [], []
            for ent, rel, val in w:
                ta, va = toks.encode_a(ent, rel, val)
                tb, vb = toks.encode_b(ent, rel, val)
                tc, vc = toks.encode_c(ent, rel, val)
                wxa.append(ta); wya.append(va)
                wxb.append(tb); wyb.append(vb)
                wxc.append(tc); wyc.append(vc)
            xa.append(wxa); ya.append(wya)
            xb.append(wxb); yb.append(wyb)
            xc.append(wxc); yc.append(wyc)
        return {
            "xa": torch.tensor(xa, dtype=torch.long),
            "ya": torch.tensor(ya, dtype=torch.long),
            "xb": torch.tensor(xb, dtype=torch.long),
            "yb": torch.tensor(yb, dtype=torch.long),
            "xc": torch.tensor(xc, dtype=torch.long),
            "yc": torch.tensor(yc, dtype=torch.long),
        }

    s1_specs, s2_specs, te_specs = [], [], []
    for _ in range(n_stage1):
        ents = rng.sample(train_ents, facts_per_world)
        s1_specs.append([(e, rng.randrange(toks.n_rel), rng.randrange(toks.n_val)) for e in ents])
    for _ in range(n_stage2):
        ents = rng.sample(train_ents, facts_per_world)
        s2_specs.append([(e, rng.randrange(toks.n_rel), rng.randrange(toks.n_val)) for e in ents])
    for w in range(n_test):
        ents = test_ents[w * facts_per_world : (w + 1) * facts_per_world]
        te_specs.append([(e, rng.randrange(toks.n_rel), rng.randrange(toks.n_val)) for e in ents])

    assert len(s1_specs) + len(s2_specs) + len(te_specs) == total_worlds
    return {"stage1": _pack(s1_specs), "stage2": _pack(s2_specs), "test": _pack(te_specs)}


def train_kv_cartridges(
    model: ToyTransformerLM,
    h_read: torch.Tensor,
    targets: torch.Tensor,
    *,
    n_slots: int = 16,
    tau: float = 0.25,
    steps: int = 120,
    lr: float = 0.08,
    weight_decay: float = 2e-2,
    seed: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, float]:
    """Train `N` independent manifold-anchored `DirectKVBank` cartridges (`n_heads=1`) in parallel."""
    gen = torch.Generator().manual_seed(seed)
    N, F_q, T_q, D = h_read.shape
    keys = nn.Parameter(torch.randn(N, n_slots, D, generator=gen) * 0.05)
    vals = nn.Parameter(torch.zeros(N, n_slots, D))
    opt = torch.optim.AdamW([keys, vals], lr=lr, weight_decay=weight_decay)

    h_flat = h_read.reshape(N * F_q, T_q, D)
    h_last = h_flat[:, -1:, :]
    y_flat = targets.reshape(N * F_q)

    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        k_exp = keys.unsqueeze(1).expand(N, F_q, n_slots, D).reshape(N * F_q, n_slots, D)
        v_exp = vals.unsqueeze(1).expand(N, F_q, n_slots, D).reshape(N * F_q, n_slots, D)
        delta_last = DirectKVBank.apply_kv(h_last, k_exp, v_exp, n_heads=1, tau=tau)
        delta = torch.zeros_like(h_flat)
        delta[:, -1:, :] = delta_last
        logits = model.forward_write_half(h_flat, delta)

        q_n = F.normalize(h_last.squeeze(1).float(), dim=-1)
        k_n = F.normalize(k_exp.float(), dim=-1)
        max_cos = torch.bmm(k_n, q_n.unsqueeze(-1)).squeeze(-1).max(dim=-1).values
        loss = F.cross_entropy(logits, y_flat) + 0.5 * (1.0 - max_cos).mean()
        loss.backward()
        opt.step()

    with torch.no_grad():
        k_exp = keys.unsqueeze(1).expand(N, F_q, n_slots, D).reshape(N * F_q, n_slots, D)
        v_exp = vals.unsqueeze(1).expand(N, F_q, n_slots, D).reshape(N * F_q, n_slots, D)
        delta_last = DirectKVBank.apply_kv(h_last, k_exp, v_exp, n_heads=1, tau=tau)
        delta = torch.zeros_like(h_flat)
        delta[:, -1:, :] = delta_last
        logits = model.forward_write_half(h_flat, delta)
        acc = (logits.argmax(dim=-1) == y_flat).float().mean().item()
    return keys.detach().clone(), vals.detach().clone(), acc


def forward_through_model(
    model: ToyTransformerLM,
    h_read: torch.Tensor,
    k_dst: torch.Tensor,
    v_dst: torch.Tensor,
    *,
    tau: float,
) -> torch.Tensor:
    N, F_q, T_q, D = h_read.shape
    S = k_dst.shape[1]
    h_flat = h_read.reshape(N * F_q, T_q, D)
    k_exp = k_dst.unsqueeze(1).expand(N, F_q, S, D).reshape(N * F_q, S, D)
    v_exp = v_dst.unsqueeze(1).expand(N, F_q, S, D).reshape(N * F_q, S, D)
    delta_last = DirectKVBank.apply_kv(h_flat[:, -1:, :], k_exp, v_exp, n_heads=1, tau=tau)
    delta = torch.zeros_like(h_flat)
    delta[:, -1:, :] = delta_last
    return model.forward_write_half(h_flat, delta)


@torch.no_grad()
def eval_pipe(
    enc: nn.Module,
    dec: nn.Module,
    dst_model: ToyTransformerLM,
    k_src: torch.Tensor,
    v_src: torch.Tensor,
    h_dst: torch.Tensor,
    y_dst: torch.Tensor,
    *,
    tau: float,
    permute_slots: bool = False,
) -> tuple[float, float]:
    enc.eval()
    dec.eval()
    if permute_slots:
        perm = torch.randperm(k_src.shape[1])
        k_src, v_src = k_src[:, perm, :], v_src[:, perm, :]
    t0 = time.perf_counter()
    ku, vu = enc(k_src, v_src)
    kd, vd = dec(ku, vu)
    logits = forward_through_model(dst_model, h_dst, kd, vd, tau=tau)
    acc = (logits.argmax(dim=-1) == y_dst.reshape(-1)).float().mean().item()
    ms = (time.perf_counter() - t0) * 1000.0 / k_src.shape[0]
    return acc, ms


def run_bus_arm(
    name: str,
    adapter_cls: type[nn.Module],
    *,
    symmetric_stage1: bool,
    brain_a: ToyTransformerLM,
    brain_b: ToyTransformerLM,
    brain_c: ToyTransformerLM,
    d_u: int,
    tau: float,
    s1_ka: torch.Tensor,
    s1_va: torch.Tensor,
    s1_kb: torch.Tensor,
    s1_vb: torch.Tensor,
    s1_ha: torch.Tensor,
    s1_hb: torch.Tensor,
    s1_ya: torch.Tensor,
    s1_yb: torch.Tensor,
    s2_kb: torch.Tensor,
    s2_vb: torch.Tensor,
    s2_hc: torch.Tensor,
    s2_yc: torch.Tensor,
    te_ka: torch.Tensor,
    te_va: torch.Tensor,
    te_kb: torch.Tensor,
    te_vb: torch.Tensor,
    te_hb: torch.Tensor,
    te_hc: torch.Tensor,
    te_yb: torch.Tensor,
    te_yc: torch.Tensor,
    steps: int = 500,
    bs: int = 24,
    seed: int = 123,
) -> dict[str, float]:
    torch.manual_seed(seed)
    enc_a = adapter_cls(brain_a.d_model, d_u)
    enc_b = adapter_cls(brain_b.d_model, d_u)
    dec_a = adapter_cls(d_u, brain_a.d_model)
    dec_b = adapter_cls(d_u, brain_b.d_model)
    dec_c = adapter_cls(d_u, brain_c.d_model)

    n_s1, n_s2 = s1_ka.shape[0], s2_kb.shape[0]

    # STAGE 1: ONLY Brains A & B exist (Brain C does NOT exist!)
    s1_params = list(enc_a.parameters()) + list(enc_b.parameters()) + list(dec_b.parameters())
    if symmetric_stage1:
        s1_params += list(dec_a.parameters())
    opt1 = torch.optim.AdamW(s1_params, lr=5e-3, weight_decay=1e-2)
    sched1 = torch.optim.lr_scheduler.CosineAnnealingLR(opt1, T_max=steps)

    enc_a.train(); enc_b.train(); dec_a.train(); dec_b.train()
    for _ in range(steps):
        idx = torch.randint(0, n_s1, (bs,))
        opt1.zero_grad(set_to_none=True)
        ku_a, vu_a = enc_a(s1_ka[idx], s1_va[idx])
        kb_from_a, vb_from_a = dec_b(ku_a, vu_a)
        loss = F.cross_entropy(
            forward_through_model(brain_b, s1_hb[idx], kb_from_a, vb_from_a, tau=tau),
            s1_yb[idx].reshape(-1),
        )
        ku_b, vu_b = enc_b(s1_kb[idx], s1_vb[idx])
        kb_from_b, vb_from_b = dec_b(ku_b, vu_b)
        loss = loss + F.cross_entropy(
            forward_through_model(brain_b, s1_hb[idx], kb_from_b, vb_from_b, tau=tau),
            s1_yb[idx].reshape(-1),
        )
        if symmetric_stage1:
            ka_from_b, va_from_b = dec_a(ku_b, vu_b)
            loss = loss + F.cross_entropy(
                forward_through_model(brain_a, s1_ha[idx], ka_from_b, va_from_b, tau=tau),
                s1_ya[idx].reshape(-1),
            )
            ka_from_a, va_from_a = dec_a(ku_a, vu_a)
            loss = loss + F.cross_entropy(
                forward_through_model(brain_a, s1_ha[idx], ka_from_a, va_from_a, tau=tau),
                s1_ya[idx].reshape(-1),
            )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(s1_params, 1.0)
        opt1.step()
        sched1.step()

    acc_ab, ms_ab = eval_pipe(enc_a, dec_b, brain_b, te_ka, te_va, te_hb, te_yb, tau=tau)

    # STAGE 2: Freeze E_B; Brain A is COMPLETELY OFFLINE; train ONLY D_C on B -> U -> C
    enc_b.eval()
    for p in enc_b.parameters():
        p.requires_grad_(False)
    dec_c.train()
    opt2 = torch.optim.AdamW(dec_c.parameters(), lr=5e-3, weight_decay=1e-2)
    sched2 = torch.optim.lr_scheduler.CosineAnnealingLR(opt2, T_max=steps)
    for _ in range(steps):
        idx = torch.randint(0, n_s2, (bs,))
        opt2.zero_grad(set_to_none=True)
        with torch.no_grad():
            ku_b, vu_b = enc_b(s2_kb[idx], s2_vb[idx])
        kc_from_b, vc_from_b = dec_c(ku_b, vu_b)
        loss_bc = F.cross_entropy(
            forward_through_model(brain_c, s2_hc[idx], kc_from_b, vc_from_b, tau=tau),
            s2_yc[idx].reshape(-1),
        )
        loss_bc.backward()
        torch.nn.utils.clip_grad_norm_(dec_c.parameters(), 1.0)
        opt2.step()
        sched2.step()

    acc_bc, ms_bc = eval_pipe(enc_b, dec_c, brain_c, te_kb, te_vb, te_hc, te_yc, tau=tau)
    acc_ac, ms_ac = eval_pipe(enc_a, dec_c, brain_c, te_ka, te_va, te_hc, te_yc, tau=tau)
    acc_ac_perm, _ = eval_pipe(enc_a, dec_c, brain_c, te_ka, te_va, te_hc, te_yc, tau=tau, permute_slots=True)
    print(
        f"  [{name:18s}] E_A+D_C={enc_a.size_kb_fp16() + dec_c.size_kb_fp16():5.1f} KB "
        f"| A->U->B={100*acc_ab:5.1f}% | B->U->C={100*acc_bc:5.1f}% "
        f"| ZERO-SHOT A->U->C={100*acc_ac:5.1f}% (Perm={100*acc_ac_perm:5.1f}%, {ms_ac:.2f} ms)"
    )
    return {
        "kb": enc_a.size_kb_fp16() + dec_c.size_kb_fp16(),
        "ab": acc_ab,
        "bc": acc_bc,
        "ac": acc_ac,
        "perm": acc_ac_perm,
        "ms": ms_ac,
    }


def main() -> None:
    torch.manual_seed(0)
    t0 = time.perf_counter()
    n_s1, n_s2, n_te, F_q, n_slots, tau, d_u = 120, 120, 20, 8, 16, 0.25, 80

    toks = CrossTokenizerSuite(alphabet=8, n_rel=4, n_val=24, seed=7)
    data = generate_cross_tokenizer_worlds(toks, n_stage1=n_s1, n_stage2=n_s2, n_test=n_te, facts_per_world=F_q)

    brain_a = ToyTransformerLM(toks.vocab_a, d_model=64, n_layers=2, n_heads=4, split_layer=1, seed=101)
    brain_b = ToyTransformerLM(toks.vocab_b, d_model=96, n_layers=3, n_heads=6, split_layer=1, seed=202)
    brain_c = ToyTransformerLM(toks.vocab_c, d_model=128, n_layers=4, n_heads=8, split_layer=2, seed=303)

    print("Brains (ALL frozen, DIFFERENT architectures, DIFFERENT tokenizers & sequence lengths):")
    print(f"  Brain A: d=64,  L=2, H=4 | Bigram BPE   (T=4, vocab={toks.vocab_a})")
    print(f"  Brain B: d=96,  L=3, H=6 | Offset BPE   (T=5, vocab={toks.vocab_b})")
    print(f"  Brain C: d=128, L=4, H=8 | Char-Level   (T=7, vocab={toks.vocab_c})")
    print(f"  Universal Bus U: d_U={d_u} (USB-C hub)")

    def _enc_h(model: ToyTransformerLM, x: torch.Tensor) -> torch.Tensor:
        N, F_, T_ = x.shape
        return model.encode_read_half(x.reshape(N * F_, T_)).reshape(N, F_, T_, model.d_model)

    # Precompute frozen Read halves
    s1_ha = _enc_h(brain_a, data["stage1"]["xa"])
    s1_hb = _enc_h(brain_b, data["stage1"]["xb"])
    s2_hb = _enc_h(brain_b, data["stage2"]["xb"])
    s2_hc = _enc_h(brain_c, data["stage2"]["xc"])
    te_ha = _enc_h(brain_a, data["test"]["xa"])
    te_hb = _enc_h(brain_b, data["test"]["xb"])
    te_hc = _enc_h(brain_c, data["test"]["xc"])

    # Train source cartridges: Stage 1 on A & B; Stage 2 on B; Test on A & B
    t1 = time.perf_counter()
    s1_ka, s1_va, acc_s1_a = train_kv_cartridges(brain_a, s1_ha, data["stage1"]["ya"], n_slots=n_slots, tau=tau, seed=100)
    s1_kb, s1_vb, acc_s1_b = train_kv_cartridges(brain_b, s1_hb, data["stage1"]["yb"], n_slots=n_slots, tau=tau, seed=200)
    s2_kb, s2_vb, acc_s2_b = train_kv_cartridges(brain_b, s2_hb, data["stage2"]["yb"], n_slots=n_slots, tau=tau, seed=300)
    te_ka, te_va, acc_te_a = train_kv_cartridges(brain_a, te_ha, data["test"]["ya"], n_slots=n_slots, tau=tau, seed=400)
    te_kb, te_vb, acc_te_b = train_kv_cartridges(brain_b, te_hb, data["test"]["yb"], n_slots=n_slots, tau=tau, seed=500)
    print(
        f"\n[Cartridges trained in {time.perf_counter() - t1:.1f}s] "
        f"S1_A={100*acc_s1_a:.1f}% | S1_B={100*acc_s1_b:.1f}% | S2_B={100*acc_s2_b:.1f}% "
        f"| Test_A={100*acc_te_a:.1f}% | Test_B={100*acc_te_b:.1f}%"
    )

    with torch.no_grad():
        base_b = (brain_b.forward_write_half(te_hb.reshape(-1, 5, 96)).argmax(-1) == data["test"]["yb"].reshape(-1)).float().mean().item()
        base_c = (brain_c.forward_write_half(te_hc.reshape(-1, 7, 128)).argmax(-1) == data["test"]["yc"].reshape(-1)).float().mean().item()
    print(f"[Baselines on 20 UNSEEN Worlds] Base B={100*base_b:.1f}% | Base C={100*base_c:.1f}% (chance=4.2%)\n")

    common = dict(
        brain_a=brain_a, brain_b=brain_b, brain_c=brain_c, d_u=d_u, tau=tau,
        s1_ka=s1_ka, s1_va=s1_va, s1_kb=s1_kb, s1_vb=s1_vb,
        s1_ha=s1_ha, s1_hb=s1_hb, s1_ya=data["stage1"]["ya"], s1_yb=data["stage1"]["yb"],
        s2_kb=s2_kb, s2_vb=s2_vb, s2_hc=s2_hc, s2_yc=data["stage2"]["yc"],
        te_ka=te_ka, te_va=te_va, te_kb=te_kb, te_vb=te_vb,
        te_hb=te_hb, te_hc=te_hc, te_yb=data["test"]["yb"], te_yc=data["test"]["yc"],
    )
    seeds = [123, 456, 789]
    results: dict[str, list[dict[str, float]]] = {"Linear": [], "Linear+SymBus": []}
    for s in seeds:
        results["Linear"].append(run_bus_arm(f"Linear s={s}", LinearBusAdapter, symmetric_stage1=False, seed=s, **common))
        results["Linear+SymBus"].append(run_bus_arm(f"Linear+SymBus s={s}", LinearBusAdapter, symmetric_stage1=True, seed=s, **common))

    print("\n=== SUMMARY (mean +- std over 3 seeds, 160 unseen queries/seed) ===")
    for name, rs in results.items():
        line = f"  {name:14s}"
        for key, label in [("ab", "A->U->B"), ("bc", "B->U->C"), ("ac", "ZERO-SHOT A->U->C")]:
            vals = torch.tensor([r[key] for r in rs]) * 100
            line += f" | {label}={vals.mean():5.1f} +- {vals.std():4.1f}%"
        print(line)
    lin = torch.tensor([r["ac"] for r in results["Linear"]]) * 100
    sym = torch.tensor([r["ac"] for r in results["Linear+SymBus"]]) * 100
    diffs = (sym - lin).tolist()
    print(f"  Paired A->U->C diff (Sym - Linear) per seed: {[round(d, 1) for d in diffs]}")
    print(f"\nTotal wall-clock: {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()
