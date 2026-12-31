# Environment variables

Set serving variables before starting `fifisrv`, unless an entry says otherwise.
The API key variable comes from `api_key_env` in the [configuration file](configuration.md). The server requires the key only for `ENGINESRV_REQUIRE_API_KEY` set to `1`, `true` or `on`.

Two kinds of values appear below:

- An unset **switch** keeps its default. A set switch is on only for `1`, `true`, or `on` (ignoring spaces and case). Any other value turns it off.
- A variable with **accepted values** refuses startup when set to anything else, unless the table says otherwise.

Internal diagnostics, tracing, and experimental kernel flags are not part of this reference.

## Build

| Variable | Default | Meaning |
| --- | --- | --- |
| `INFERENCE_CUDA_ARCHS` | `75,86,89` (`72` on aarch64) | GPU architecture targets of CUDA kernels for `cargo build --features native-cuda`. The default covers RTX 20, 30, and 40 series. A single target such as `86` builds faster and smaller. Modern targets (`75` and newer) build on CUDA 12.1+ and CUDA 13+; legacy `72` (Jetson Xavier) requires CUDA 12.x. Native `120` for RTX 50 series needs CUDA 12.8 or newer. |
| `FIFI_CUDA_LINEINFO` | unset (off) | Adds `-lineinfo` to `nvcc` flags during `cargo build --features native-cuda` for `compute-sanitizer` and profilers. Leave unset for standard builds. Rebuild to change. |

NVIDIA documents [GPU compute capabilities](https://developer.nvidia.com/cuda/gpus), [PTX compatibility rules](https://docs.nvidia.com/cuda/archive/12.8.1/blackwell-compatibility-guide/index.html), and [CUDA 12.8 compiler support for SM 120](https://docs.nvidia.com/cuda/archive/12.8.2/cuda-features-archive/index.html).

## Server

| Variable | Default | Meaning |
| --- | --- | --- |
| `ENGINESRV_WARM_TURNS` | on (switch) | With `prefix_reuse`, remembers the last conversation's tokens so the next turn only tokenizes new messages. |
| `ENGINESRV_SEED_RESENDS` | on (switch) | With warm turns on, keeps token IDs of a freshly rendered prompt so an identical retry skips rendering and tokenization. |
| `ENGINESRV_RESEND_EXTRA_BYTES` | `0` | With seeded resends on, keeps one displaced conversation's token result if its allocation fits this per-engine byte budget. |
| `ENGINESRV_PREFIX_BLOCK_MATCH` | on (switch) | With `prefix_reuse`, saves one block checkpoint at a multiple of `ENGINESRV_PREFIX_BLOCK_TOKENS` before the conversation end. |
| `ENGINESRV_PREFIX_BLOCK_TOKENS` | 4,096 | Spacing of block cut points, in tokens. Values below 1 select the default. |
| `ENGINESRV_CACHE_USAGE` | on | Report reused prompt tokens in API usage fields. Only `1`, `true`, and `on` keep it on when set. |
| `ENGINESRV_THINK_REPLAY` | on (switch) | Keep reasoning that clients resend with earlier assistant turns across tool-calling loops on reasoning-capable families (`0` forces off). |
| `ENGINESRV_NOTICE_TOOLWRAP` | on (switch) | With think replay on, render system messages after an assistant turn as tool responses so chat templates preserve prior reasoning. |
| `FIFI_STEP_YARN_FACTOR` | unset | Opt-in RoPE YaRN scaling factor (for example `2.0` for 512K context) on shared-step Qwen3.6 CUDA/Metal and Flash-Next CUDA starts. |

## Model stores and the hub

Read by `fifisrv serve` when `--model` is a name, and by the model page of the web console. See [Serve a model without a config file](../how-to/serve-a-model.md).

| Variable | Default | Meaning |
| --- | --- | --- |
| `FIFI_MODELS_DIR` | `~/models` | The models directory, searched first for a model named without a path. |
| `OLLAMA_MODELS` | `~/.ollama/models` | The Ollama store, searched second. |
| `FIFI_HF_HUB` | unset | Location of the Hugging Face hub cache. Wins over `HF_HUB_CACHE`, which wins over `HF_HOME/hub`. |
| `FIFI_HF_ENDPOINT` | unset | Hub address for a mirror. Wins over `HF_ENDPOINT`. |
| `HF_TOKEN` | unset | Access token for gated or private repositories. Reads `HUGGING_FACE_HUB_TOKEN` when unset. |

## Apple Silicon

| Variable | Default | Meaning |
| --- | --- | --- |
| `FIFI_MLX_AUTO_BUDGET` | off, on for Inkling | `1` sizes prefill from Metal's recommended working set at startup for one MLX model per server. `0` opts out for Inkling unless a ceiling is set. |
| `FIFI_MLX_WORKING_SET_MIB` | unset | Positive integer ceiling for an MLX memory budget, in MiB. Caps the budget at the lowest of host budget, Metal working set, and this value. |
| `FIFI_INKLING2_MINI_MLX` | on | Unset or `1` enables the Apple Silicon MLX fallback for [Inkling 2 Mini text serving](../how-to/inkling.md) when native Metal is not selected (`0` disables). |
| `FIFI_Q36_METAL` | automatic | Native Metal serving for Qwen3.6-35B-A3B on Apple Silicon: automatic default-on on qualified Apple M4 Max (`>= 28 GiB` working set, `<= 262,144` context); `0` rolls back to MLX, `1` opts in on other Apple Silicon SKUs or contexts. |
| `FIFI_MELLUM_METAL` | automatic | Native Metal serving for Mellum 2.1 on Apple Silicon: automatic default-on on qualified Apple M4 Max (`>= 28 GiB` working set, `<= 32,768` context); `0` rolls back to MLX, `1` opts in above 32K or on other SKUs. |
| `FIFI_MUSE_METAL` | automatic | Native Metal GGUF serving for Muse Glimmer 1.5 on Apple Silicon. Automatic default-on on qualified Apple M4 Max (`>= 28 GiB` working set, `<= 262,144` context). `0` disables. `1` opts in on other Apple Silicon SKUs (`--features native-metal`). |
| `FIFI_INKLING2_MINI_METAL` | automatic | Native Metal serving for Inkling 2 Mini safetensors on Apple Silicon: automatic default-on on qualified Apple M4 Max (`>= 28 GiB` working set, `<= 262,144` F16 context); `0` rolls back to MLX, `1` opts in above 256K or on other SKUs. |
| `FIFI_INKLING2_MINI_METAL_PREFIX_REUSE` | automatic | Native Metal prefix reuse for Inkling 2 Mini: automatic default-on inside the qualified M4 Max `<= 262,144` envelope when `prefix_reuse` is enabled; `0` disables, `1` opts in outside the envelope. |
| `FIFI_MLX_CANONICAL_SNAPSHOT` | on | Canonical `step-state-v2` incremental `PageChunk` snapshots for MLX disk persistence, with an explicit `FIFI_KV_CACHE` setting. Applies to Qwen3.6 MLX and, with `FIFI_FLINT_PREFIX_REUSE=1`, Flint MLX. `0`, `false`, `off` or `no` rolls back to whole-layer `Pages`. |
| `FIFI_Q36_MLX_DISK_EXPERTS` | automatic | Where Qwen3.6 keeps routed experts (`1` forces disk streaming, `0` forces residency, unset chooses automatically from the budget). |
| `Q36_CACHE_LIMIT` | none | Fallback for `cache_limit_bytes`, in bytes. |
| `Q36_FUSED_PREFILL` | on | Fused kernels for prompt processing (`0`, `false`, `off`, or `no` turn them off). |
| `Q36_FLASH_PREFILL` | on | Fused flash-prefill kernel for composite prefix attention. `0` turns it off. |
| `Q36_FLASH_DELTA` | on | Flash-delta chunked WY-form kernel for prefill chunks >= 16 rows (`0`, `false`, `off`, or `no` turn it off). |

## NVIDIA CUDA (Qwen3.6, Flash-Next, Bolt)

For disk prefix-cache variables (`FIFI_KV_CACHE_*`), see [Prefix cache on disk](configuration.md#prefix-cache-on-disk).

| Variable | Default | Accepted values | Meaning |
| --- | --- | --- | --- |
| `Q36_VERIFY_GGUF_SHA256` | `0` | `0`, `1` | `1` checks the built-in GGUF SHA-256 at load. Explicit `qwen36.gguf_sha256` overrides this. |
| `Q36_ALLOW_UNPINNED_GGUF` | `1` | `0`, `1` | `0` serves only the pinned file. `1` or unset serves the directory's largest valid `.gguf` when the pinned file is absent. |
| `Q36_CUDA_CHUNK_PREFILL` | `1` | `0`, `1` | `0` processes the prompt one token at a time instead of in chunks (specialist `QwenResidentStep`). The shared `LoopStep` route chunks every prefill and refuses an explicit `0` at start, naming `FIFI_Q36_SHARED_STEP=0`. Start-up refuses an unrecognized value before the start decides whether the int8 cache is usable; that decision would otherwise count it as `0`. |
| `Q36_CUDA_CHUNK_ROWS` | `1024` | `16`, `128`, `512`, `1024`, `2048` | Prompt chunk size in rows on both shared `LoopStep` and specialist `QwenResidentStep` (`piece_rows * hidden <= 4,194,304`). |
| `Q36_CUDA_PINNED_PREFIX` | on | only `1` is on | Any other value keeps saved prefixes in pageable host memory and turns off the GPU copy. |
| `Q36_CUDA_PINNED_PREFIX_BYTES` | smaller of 9 slots and half of available host memory | byte count | Size of the pinned host pool for saved prefixes (up to 8 retained prefixes). `0` keeps none. |
| `Q36_CUDA_PAGED_DEVICE_FIRST` | `0` | `0`, `1` | With `kv_offload_host_bytes`: keep as much of the KV cache on the GPU as fits after a 1 GiB reserve. |
| `FLASH_NEXT_ARTIFACT_MANIFEST` | unset | path | Path of the Flash-Next artifact manifest, read once at engine start. |
| `FLASH_NEXT_CACHE_LIMIT` | unset | byte count | Flash-Next cache limit in bytes, read once at engine start. |
| `INFERENCE_FLASH_NEXT_PREFIX_RESUME` | on | switch | Prefix reuse for Flash-Next CUDA (`0`/`false`/`off` opt out). Needs `prefix_reuse` enabled or unset. An unrecognized value turns it off. |
| `FIFI_BOLT_ATTN_SPLIT` | on | switch | Split decode attention for Bolt resident CUDA and `GemmaStep` (`0` or `off` restores single-pass kernel). |
| `FIFI_BOLT_ATTN_SPLITS` | device-derived | `1` to `128` | Overrides Bolt resident CUDA and `GemmaStep` decode attention split count. Changes prefix keys on Bolt resident CUDA. |

## Other families

| Variable | Default | Accepted values | Meaning |
| --- | --- | --- | --- |
| `FIFI_SENSENOVA_CUDA` | off | only `1` is on | Serves SenseNova-Loop from one CUDA device instead of the CPU (needs `native-cuda`). |
| `FIFI_FLINT_MLX_CONTEXT_LIMIT` | `32768` | `513..=262144` (integer) | Flint context limit on Apple Silicon, admitted continuously against physical unified memory capacity and weights. Malformed, out-of-range, or un-admittable values refuse startup cleanly. |
| `FIFI_FLINT_MLX_BATCH_PREFILL` | `1024` | `1024`, `512`, `0` | Flint prompt chunk size (`0` = one token at a time). Any other value selects 512. |
| `FIFI_FLINT_PREFIX_REUSE` | on (GGUF CUDA/Metal); off (MLX) | switch | Automatic on qualified Flint GGUF (CUDA/Metal) when `prefix_reuse` is omitted (`0` rolls back), with optional disk persistence when `kv_cache` is configured. On Flint MLX safetensors, remains opt-in (`1` + `"prefix_reuse": true`), with disk persistence armed through `FIFI_KV_CACHE=1` or `FIFI_KV_CACHE_DIR`. |
| `FIFI_FLINT_PREFIX_BUDGET_BYTES` | physical memory minus weights and reserve | positive byte count | Memory cap for Flint prefix snapshots. `0` or an unreadable value refuses startup. |
| `FIFI_NEM35_CPU_NEON` | off | `1` | Uses Arm NEON NVFP4 dot product in the mapped CPU expert pool for Nemotron 3.5 on Apple Silicon. |
