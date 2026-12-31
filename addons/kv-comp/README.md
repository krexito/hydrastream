# HydraStream KV-Comp 2.0.0b3

This experimental add-on compresses the KV cache of a frozen decoder during prefill. It keeps the beginning and recent tail of the prompt in the original precision and uses a document-specific projection for older tokens. Compression is lossy. The earlier `hydrastream.kv_compress` interface remains available separately.

## Install

Use a fresh Python 3.11 environment with PyTorch for your device. Install the standalone beta directly from GitHub.

```sh
python -m pip install "git+https://github.com/krexito/hydrastream.git@main#subdirectory=addons/kv-comp"
python -m pip check
hydrastream-kv-check
```

The check uses a tiny random Qwen2 model offline. From the repository root you can also install with `python -m pip install "./addons/kv-comp[test]"`. Run `python -m pytest -q addons/kv-comp/tests` to test that installation. The parent package and its cloud dependencies are unnecessary.

## Try it on Qwen

From the repository root, run the example on a single prompt. The model weights will be downloaded if needed.

```sh
python addons/kv-comp/examples/quickstart.py --model Qwen/Qwen2.5-7B-Instruct --target-ratio 8 --pytorch
```

For the accelerated path, use a BF16-capable NVIDIA GPU, CUDA PyTorch, the CUDA toolkit with `nvcc` on PATH and a compatible C++ compiler. Windows requires Visual Studio C++ Build Tools. The first run compiles the bundled CUDA source. Use a private, writable kernel cache directory. Set `HYDRASTREAM_KV_CACHE_DIR` to override the default under your home directory.

```sh
hydrastream-kv-check --device cuda
python addons/kv-comp/examples/quickstart.py --model Qwen/Qwen2.5-7B-Instruct --target-ratio 8
```

## Benchmark guidance

Compare the same frozen BF16 model with its native cache and the beta. Use batch size one, greedy decoding, identical prompt IDs, fixed seeds and the same generation limit. Report changes per example including lost and gained correct answers, truncations, parsing failures, device, model revision, package commit and library versions. For GSM8K keep labels outside the prompt. Separate short questions from long-context cases and report how many actually compressed. No accuracy improvement is assumed.

- With the defaults, fewer than 196 tokens in the first block leave the cache uncompressed. For longer prompts, check that a compressed group exists. The target ratio is a sizing hint.
- Generated tokens and subsequent conversation turns after decode stay in the original precision. The ratio can fall over time. Measure `cache.compression_ratio()` after prefill and again after generation. It compares accounted KV tensors to a BF16 KV baseline. Measure peak allocated VRAM separately.
- Use one cache per sequence. Apply the attention context manager exclusively to a model instance. Padding, beam search and arbitrary masks are outside the tested scope.
- `share_decode_scratch=True` reuses temporary buffers across sequential layers in a single stream. It defaults to false. `expand_prefill_kv=True` can lower peak memory on some CUDA configurations and can change rounding. An initial grouped-attention allocation failure can trigger one retry with expanded heads.
- CUDA stability is under evaluation. An intermittent CUDA error has been observed in streaming tests. Report the first failure and exact input length. When testing the experimental full-model graph decoder, do not exceed the token capacity allocated at capture or reuse a captured graph with a different cache.
- Treat exported SafeTensors caches as sensitive prompt data. Use only trusted inputs and keep cache exports private.

Released under the [GNU AGPLv3](LICENSE) *(commercial dual-licensing available on request)*.
