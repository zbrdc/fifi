# Example configs

Ready-made `fifisrv` configuration files for single-GPU serving and single-GPU multi-model rotation.
Set `model_dir` before use. All files read the API key from `ENGINESRV_API_KEY`.

For single-turn testing without a config file, `fifisrv serve --model <dir>` discovers the
model, preflights it, and serves with `prefix_reuse: false` (`--print-config` prints the equivalent
JSON configuration so you can enable `"prefix_reuse": true` and launch with `--config`).

| File | Hardware | Model | Context | KV cache | Port |
| --- | --- | --- | ---: | --- | ---: |
| `bolt-e4b-cuda-3090-q8.json` | RTX 3090, 24 GB | Nemotron Bolt E4B, `Q8_0` GGUF | auto-sized | 8-bit (`Int8G32`) | 18791 |
| `mellum21-metal-mac-36gb.json` | Mac with Apple Silicon, 36 GB | Mellum 2.1, `Q8_0` GGUF | 32,768 | f16 | 18791 |
| `qwen36-cuda-3090-kv8-prefix.json` | RTX 3090, 24 GB | Qwen3.6-35B-A3B GGUF | 180,224 | 8-bit | 18791 |
| `qwen36-cuda-3090-kv8-prefix-131k.json` | RTX 3090, 24 GB | Qwen3.6-35B-A3B GGUF | 131,072 | 8-bit | 18791 |
| `qwen36-cuda-3090-kv8-prefix-262k.json` | RTX 3090, 24 GB, headless (under 744 MiB of VRAM in use) | Qwen3.6-35B-A3B GGUF | 262,144 | 8-bit | 18791 |
| `residency-3090-qwen36-inkling2-raon1.json` | RTX 3090, 24 GB (opt-in dynamic single-GPU rotation: Qwen3.6, Inkling 2 Mini, Raon-1) | three GGUF models | 32,768 / planned at load / 16,384 | shared NVMe disk cache | 18791 |

The Qwen3.6 profiles name a model directory, not a conversion. The loader serves any valid
Qwen3.6 GGUF in it. It picks the largest file of the Qwen3.6 architecture. A 24 GB card holds this
35B model only at about
4 bits per weight. A higher-precision file needs a larger card. The Bolt and Mellum examples name
`Q8_0` files. `tokenizer_dir` is omitted in both: the GGUF's embedded tokenizer is used.

- How to choose and run one: [Run Qwen3.6](../../doc/how-to/qwen36.md)
- Single-GPU multi-model switching: [Share one GPU across multiple models](../../doc/how-to/single-gpu-residency.md)
- Every key: [Configuration reference](../../doc/reference/configuration.md)
