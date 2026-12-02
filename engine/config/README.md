# Example configs

Ready-made `enginesrv` configuration files for Qwen3.6-35B-A3B and single-GPU multi-model rotation.
Set `model_dir` and `tokenizer_dir` before use. All files read the API key from `ENGINESRV_API_KEY`.

For single-turn testing without a config file, `enginesrv serve --model <dir>` discovers the
model, preflights it, and serves with `prefix_reuse: false` (`--print-config` prints the equivalent
JSON configuration so you can enable `"prefix_reuse": true` and launch with `--config`).

| File | Hardware | Context | KV cache | Port |
| --- | --- | ---: | --- | ---: |
| `qwen36-mac-studio-36gb.json` | Mac with Apple Silicon, 36 GB | 262,144 | 8-bit | 18791 |
| `qwen36-cuda-3090-kv8-prefix.json` | RTX 3090, 24 GB | 180,224 | 8-bit | 18791 |
| `qwen36-cuda-3090-kv8-prefix-131k.json` | RTX 3090, 24 GB | 131,072 | 8-bit | 18791 |
| `qwen36-cuda-3090-kv8-prefix-262k.json` | RTX 3090, 24 GB, headless (under 744 MiB of VRAM in use) | 262,144 | 8-bit | 18791 |
| `qwen36-rtx3090-24gb-fp16kv.json` | RTX 3090, 24 GB | 98,304 | 16-bit | 18795 |
| `residency-3090-qwen36-inkling2-raon1.json` | RTX 3090, 24 GB (opt-in dynamic single-GPU rotation: Qwen3.6, Inkling 2 Mini, Raon-1) | 32,768 / planned at load / 16,384 | shared NVMe disk cache | 18791 |

- How to choose and run one: [Run Qwen3.6](../../doc/how-to/qwen36.md)
- Single-GPU multi-model switching: [Share one GPU across multiple models](../../doc/how-to/single-gpu-residency.md)
- Every key: [Configuration reference](../../doc/reference/configuration.md)
