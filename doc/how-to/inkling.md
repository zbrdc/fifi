# Run Inkling 2 Mini on Apple Silicon

The `inkling2_mini` family runs Inkling 2 Mini on Apple Silicon using either the native Metal backend (`--features native-metal`, **enabled by default on qualified Apple M4 Max** systems with `>= 28 GiB` Metal working set up to `262,144` F16 context) or the MLX backend (`--features native-mlx`, used automatically on smaller Apple Silicon Macs, for GGUF checkpoints, or when `FIFI_INKLING2_MINI_METAL=0` is set).

Building with `--features native-metal,native-mlx` compiles both paths so M4 Max automatically selects native Metal while keeping one-variable rollback to MLX.

## Start with safetensors (recommended on M4 Max)

1. Download the pinned safetensors checkpoint and tokenizer:

```sh
hf download thinkingmachines/Inkling-2-Mini \
  --revision ed40e7da625f594fc9c4990f5f66be24873c22d7 \
  --include config.json model.safetensors.index.json model-00001-of-00001.safetensors \
    tokenizer.json tokenizer_config.json chat_template.jinja generation_config.json \
  --local-dir ~/models/inkling2-mini
```

2. Build with `native-metal,native-mlx` and start the server from `engine/`:

```sh
export ENGINESRV_API_KEY=my-secret-key
cargo build --release --locked --features native-metal,native-mlx --bin enginesrv
target/release/enginesrv serve --model ~/models/inkling2-mini \
  --context 32768 --listen 127.0.0.1:18795
```

When `--context` (or `context_limit` in a config file) is omitted, `inkling2_mini` defaults to `1,024` tokens. On a 36 GB M4 Max, native Metal is qualified and default-on up to `--context 262144` (`256K` F16 KV, ~`255 tok/s` cold 4K prefill and ~`31 tok/s` decode). For multi-turn conversations, export a config file (`--print-config`) and set `"prefix_reuse": true` to enable default-on Metal KV-ring warm prefix restoration (`<= 262,144` on M4 Max).

## Start with GGUF (MLX path)

Pass a text GGUF file (`inkling2_loop` or `inkling2` layout, including `.gguf_file` suffixes) and the pinned tokenizer directory:

```sh
target/release/enginesrv serve --model /path/to/Inkling-2-Mini-IQ2_XXS.gguf \
  --tokenizer-dir ~/models/inkling2-mini --context 4096 --listen 127.0.0.1:18795
```

GGUF checkpoints default to the MLX worker (`FIFI_INKLING2_MINI_GGUF_MLX=0` disables GGUF serving). `enginesrv check` inspects vision projector (`clip`) and DSpark drafter (`dflash`) metadata if present, though neither runs on this text worker.

## Memory and runtime controls

- **Concurrency**: Serves one active decode sequence at a time (`SerialDecode`) while queuing concurrent HTTP requests cleanly.
- **Backend selection**: On M4 Max (`>= 28 GiB` working set, safetensors, `<= 262,144` context), `FIFI_INKLING2_MINI_METAL` defaults to on (`0` rolls back to MLX). On other Apple Silicon SKUs or above `262,144` tokens, set `FIFI_INKLING2_MINI_METAL=1` to opt into native Metal (for 512K context in 36 GB unified memory, also set `FIFI_METAL_INKLING_KV_FORMAT=int8` or `auto`).
- **MLX working set**: With Metal's recommended working set at or below `16 GiB`, the MLX path defaults to a `5 GiB` budget for safetensors and `6 GiB` for GGUF. Override with `FIFI_MLX_WORKING_SET_MIB` or `FIFI_MLX_AUTO_BUDGET=1`. `FIFI_INKLING2_MINI_MLX=0` disables the MLX fallback.
- **Thinking budget**: Disabling thinking sets reasoning effort to `0.0`. Inkling can still emit a brief `<think>` span before answering, so very small `max_tokens` caps on `/v1/chat/completions` may stop inside reasoning.

## Check serving

Send a greedy completion request to verify output:

```sh
curl --fail-with-body --silent --show-error http://127.0.0.1:18795/v1/completions \
  -H "Authorization: Bearer ${ENGINESRV_API_KEY}" \
  -H 'Content-Type: application/json' \
  -d '{"model":"inkling2_mini","prompt":"The capital of France is","max_tokens":3,"temperature":0}'
```

For serving checks and benchmarks, see `engine/tests/tools/check_inkling_serving.py`, `engine/tests/tools/bench_inkling.py`, and the [M4 Max Metal vs MLX qualification matrix](../explanation/metal-mlx-qualification-matrix.md).
For internal Metal and MLX kernel flags, see [Internal and experimental environment variables](../reference/internal-environment.md#inkling-2-mini-diagnostics-and-kernel-flags).
