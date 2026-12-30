"""Offline installation check with a small, randomly initialized model."""
from __future__ import annotations

import argparse

import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from . import HydraKVCompV2Cache, HydraKVCompV2Config, __version__, hydra_kv_comp_v2


@torch.no_grad()
def check(device: str) -> tuple[int, float]:
    if device not in {"cpu", "cuda"}:
        raise ValueError("Choose cpu or cuda")
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Check your PyTorch installation and GPU.")
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    cfg = Qwen2Config(
        vocab_size=256, hidden_size=256, intermediate_size=512,
        num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2,
        max_position_embeddings=2048,
    )
    model = Qwen2ForCausalLM(cfg).to(device=device, dtype=dtype).eval()
    tokens = torch.randint(0, 256, (1, 1024), device=device)
    options = HydraKVCompV2Config(use_cuda_kernel=device == "cuda", use_cuda_graph=False)
    cache = HydraKVCompV2Cache(model, options)
    with hydra_kv_comp_v2(model):
        model(input_ids=tokens, past_key_values=cache, use_cache=True)
        output = model(input_ids=tokens[:, :1], past_key_values=cache, use_cache=True)
    if cache.get_seq_length() != 1025 or not torch.isfinite(output.logits).all():
        raise RuntimeError("Decode produced an invalid cache length or non-finite logits")
    if not all(group is not None for group in cache.groups):
        raise RuntimeError("The test prompt did not exercise compression")
    return cache.get_seq_length(), cache.compression_ratio()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    torch.manual_seed(42)
    length, ratio = check(args.device)
    print(f"OK hydrastream-kv-comp {__version__} | {args.device} | tokens={length} | KV={ratio:.2f}x")


if __name__ == "__main__":
    main()
