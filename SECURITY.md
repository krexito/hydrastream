# Security Policy

HydraStream is designed to be auditable and safe to run with **zero trust** required in external weight files:

- **Zero Pickle in Core Library:** All cartridge and Vault v2 serialization (`hydrastream/cartridges/vault_v2.py`) uses **`safetensors`** (`save_file` / `safe_open`). `torch.load(..., weights_only=False)` and `pickle.load` are banned on `main` and enforced automatically by GitHub Actions CI.
- **No Credentials Required:** Public demos and reproduction scripts (`scripts/repro_vault_v2_public.py`) run on official public Hugging Face models and never ask for `HF_TOKEN` or personal credentials.
- **No Telemetry or Hidden Network Calls:** The `hydrastream/` core library makes zero outbound network requests and collects zero telemetry.
- **Reproducible Tagged Releases:** Public releases are tagged (e.g. `v0.1.1`) with version-bounded dependencies in `pyproject.toml`.

## Reporting a Vulnerability

If you discover a security issue (e.g. unsafe deserialization, dependency vulnerability, or credential handling bug), please open a GitHub Security Advisory or contact `@krexillo` directly so it can be fixed promptly.
