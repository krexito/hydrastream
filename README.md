# HydraStream

Modular neural architectures and pluggable memory/skill/speed cartridges for frozen and natively looped LLMs.

## Family Overview
- **`HydraStream-2D` & `HydraStream-2D-Swarm`:** From-scratch 2D elastic (`Width × Depth`) transformers with `1D Depth Curriculum`, `Cooldown-Only Top-64 KL`, and `2.08×` zero-extra-weight Beam-Tree self-speculative decoding.
- **`HydraStream-Warp`:** Pass-depth compression (`Pass 4 → Pass 2`, `4.16 MB` `Attn`-only) giving `1.56×–1.90×` physical speedup on `Ouro-2.6B`.
- **`HydraStream-Vault` & `Multi-Vault`:** Plug-in Key-Value memory cartridges (`7.38 MB`, `Block0 → 256-slot KV → Block1` + `Attn&MLP`) enabling `100% / 100% / 66.7% / 87.5%` 1/2/3-hop reasoning over unseen facts and mid-sentence composition of independent vaults via a `12 KB` Soft 3-Class Token Router.
- **`TTT-HydraStream` (+ `RSI`):** Label-free on-the-fly Shared-Read GRPO cartridge compilation (`0` labels, `0` verifier, `10 s` updates).
- **`.hstream` Format:** Binary `S2_K` 2-bit cartridge container (`~0.7–0.9 MB`, `7×` compression, `< 100 ms` HTTP streaming + GPU unpack).

## Quickstart
```bash
pip install -e ".[dev]"
pytest -q
```

See [AGENTS.md](AGENTS.md) and [docs/PRIOR_FINDINGS.md](docs/PRIOR_FINDINGS.md) for the complete empirical playbook and benchmark tables.
