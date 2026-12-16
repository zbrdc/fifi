<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/fifi-logo-dark.svg">
    <img alt="fifi" src="assets/fifi-logo.svg" width="224">
  </picture>
</p>

# fifi

fifi is a Rust-native local inference engine and model server for modern language models. It combines shared execution across supported architectures, memory-aware long-context inference, reusable inference state, and local serving through OpenAI- and Anthropic-compatible APIs.

fifi supports Qwen3.6, Inkling 2 Mini, Raon-1-mini, Nemotron Bolt E4B, Mellum 2.1, Flint, Nemotron 3.5 Super, Qwen3.8 Flash-Next, SenseNova-Loop-9B, Qwen3.8-27B and MiniCPM5, plus Qwen4-35B-A3B recipe, tokenizer and GGUF loading in the source tree. It runs on NVIDIA CUDA, Apple Silicon Metal and MLX, with CPU execution for supported operations and models.

Capability availability and default enablement depend on the model, backend, hardware and configuration. [Current status](doc/explanation/status.md) records what is merged, measured, qualified and enabled by default; the [model reference](doc/reference/models.md) lists family ids, checkpoints, formats and context limits.

## Core capabilities

| Area | What fifi provides |
| --- | --- |
| Shared execution | One scheduler, session manager and sampler serve every family. Layer execution is shared where the mathematics agree, including fused SwiGLU/GLU and dense-GLU matvec; attention layouts, recurrent layers, expert routing and positional encodings stay specialized where they differ. |
| Long-context admission | Memory is planned before weights load, and the context limit and required memory are checked before work starts. Explicit limits and KV formats are never silently lowered: a plan that does not fit refuses the load. |
| Tier-aware KV caching | On CUDA, when a spill tier is authorized, one shared planner splits KV into whole positions across device memory, host RAM and local NVMe. Unknown or unauthorized spill capacity counts as zero, and a remainder that exceeds it refuses the load. Dormant recall keeps its own physical plan. |
| Honeycomb state reuse | Conversation state is saved after turns and at block boundaries, then restored when the new prompt's token IDs match a saved prefix. State lives on the GPU, in pinned host RAM or on local NVMe. Idle sessions can be parked under pressure and restored when needed, and a restore-cost gate recomputes when that is cheaper. |
| Memory and residency | One ledger accounts for discrete device memory, host RAM, unified memory and local NVMe. Execution owners publish immutable per-category physical accounting rows, exposed by `GET /v1/engines` where available. Multiple models can share one GPU through opt-in admission and eviction. |
| Numerical choices | Supported weight formats include GGUF quantizations, MLX affine-quantized safetensors, NVFP4, and mixed NVFP4/MXFP8 checkpoints. Attention state uses supported `f32`, `bf16`, `f16` and grouped 8-bit formats according to hardware, quality and memory needs. |
| Concurrent serving | Several sessions share one engine thread and decode window. Concurrency limits, latency targets, prefill chunk sizes and adaptive scheduling are configurable under `slo`. Concurrent greedy requests return the same tokens as sending them alone. |
| Local APIs | OpenAI-compatible Chat Completions, Completions and stateless Responses, plus Anthropic Messages, with streaming, tool calling, thinking and reasoning controls, metrics, lifecycle logs, a web UI and engine targeting. |
| Token scoring | `POST /v1/score` returns raw model probabilities, per-token log-probabilities, top-N entries, entropy and bits per byte for a prompt and optional continuation. When prompt log-probabilities are not requested, scoring reuses and saves the engine's shared prompt prefix. Scoring is capability-gated: engines that advertise it answer, and engines that cannot refuse rather than fabricate a score. |
| Diagnostics and settings | `GET /v1/system` reports each engine's capabilities, resolved settings and value origins, including backend, weights, context, cache provenance and the active loaded KV dtype and transform. `GET /v1/engines` reports physical accounting rows. CLI diagnostics inspect hardware, models and configuration without loading weights. |
| Output constraints | `response_format`, `text.format` and forced `tool_choice` are enforced by the shared sampler where an engine reports `grammar_constrained: true`; engines that cannot enforce them refuse with HTTP `400`. |
| Safe startup | Configuration keys, loopback binding, local model storage, memory admission and model compatibility fail closed. Experimental or unqualified switches stay off by default until separately qualified. |

## Getting started

fifi is distributed as source. There is no published binary, install script, container image or service unit yet, so a checkout is the installation. Follow the [getting-started guide](doc/getting-started.md) for prerequisites and complete setup details.

```sh
git clone https://github.com/zbrdc/fifi.git
cd fifi/engine

# Portable build for the fake engine and supported CPU paths
cargo build --locked --release --bin fifisrv

# NVIDIA CUDA on Linux, with the CUDA toolkit installed
cargo build --locked --release --bin fifisrv --features native-cuda

# Apple Silicon on macOS, with Xcode command line tools installed
cargo build --locked --release --bin fifisrv --features native-metal,native-mlx
```

Start with a config file:

```sh
export FIFI_API_KEY=my-secret-key
target/release/fifisrv --config fifi.json
```

Or let `fifisrv serve` detect a local path, model name or Hugging Face repository and synthesize a configuration:

```sh
target/release/fifisrv serve --model /path/to/model.gguf
```

`fifisrv serve --model <path> --print-config` prints the resulting JSON without starting the server or downloading a model. See [Serve a model without a config file](doc/how-to/serve-a-model.md) for auto-detection rules and [Connect a client](doc/how-to/clients.md) for OpenAI and Anthropic SDK examples. Families that require multi-field configuration use `--config`.

## Supported hardware

| Backend | Where it runs | Notes |
| --- | --- | --- |
| NVIDIA CUDA | Linux, discrete and unified-memory NVIDIA GPUs | Built with `--features native-cuda`; the CUDA toolkit is required at build time. Supports graph capture, tiered expert execution and CUDA-specific KV paths on qualified models. |
| Apple Metal | macOS on Apple Silicon | Built with `--features native-metal`; selected by default on large M4 Max working sets and for qualified native GGUF families. |
| Apple MLX | macOS on Apple Silicon | Built with `--features native-mlx`; selected when Metal is not selected, and used by MLX-only and fallback paths. |
| CPU | Linux and macOS | Portable build; serves the `fake` fixture and supported CPU model paths such as reference execution for selected families. |

## Supported model families

The table summarizes current family scope. The [model reference](doc/reference/models.md) lists checkpoints, tokenizer sources and context limits; [current status](doc/explanation/status.md) records per-capability qualification, defaults and controls.

| Family (`config` id) | Model | Backends and formats | Current scope |
| --- | --- | --- | --- |
| `qwen3_6_35b_a3b` | Qwen3.6-35B-A3B | CUDA GGUF; Apple Metal GGUF; Apple MLX 4-bit | CUDA qualified and default-on for single-card GGUF; Apple Metal qualified and default-on on M4 Max; Apple MLX qualified where Metal is not selected. Main long-context model, with Honeycomb reuse, NVMe cache and scoring qualified on single-session CUDA. |
| `inkling2_mini` | Inkling 2 Mini | Apple Metal safetensors; Apple MLX safetensors/GGUF | Native Metal qualified and default-on on M4 Max; MLX fallback measured. |
| `inkling2_loop` | Inkling 2 Mini | CUDA GGUF/safetensors; CPU | CUDA qualified on one GPU and default-on when configured; progressive KV and Honeycomb parking on qualified hardware. Requires `--config` JSON. |
| `raon1` | Raon-1-mini | CUDA GGUF | Qualified on Ampere+ GPUs and default-on on qualified large discrete GPUs. Reads tokenizer and chat template from the GGUF header. |
| `gemma4` | Nemotron Bolt E4B | CUDA GGUF | Qualified and default-on for Bolt E4B `Q8_0` and K-quant conversions; automatic GPU CoW and decode graph on qualified SM86/SM89. Other Gemma 4 checkpoints are not served. |
| `mellum2_1` | Mellum 2.1 | Apple Metal GGUF | Qualified on M4 Max and default-on there; requires `--features native-metal` and `--config` JSON. |
| `flint` | Flint | CUDA GGUF; Apple Metal GGUF; Apple MLX `int4` | Qualified on qualified CUDA and Apple Silicon paths; configured GGUF and Metal paths default-on within their limits. Uses shared `LoopStep` with automatic routed-expert spillover on CUDA. |
| `nemotron35` | Nemotron 3.5 Super | CUDA and CPU NVFP4 safetensors | Measured on CUDA for greedy execution and configured explicitly. The greedy fast path is live-measured; non-greedy and constrained paths are implemented and fixture-tested but not live-qualified. No prefix reuse; refuses GGUF. |
| `qwen3_8_flash_next` | Qwen3.8 Flash-Next | CUDA experimental pack; Apple MLX; CUDA GGUF opt-in | Experimental. EXL3 is not a supported weight format. Shared fused SwiGLU routed experts and physical accounting rows on the CUDA device step. |
| `sensenova` | SenseNova-Loop-9B | CPU; opt-in CUDA GGUF | Experimental. CPU serves text up to its configured limit; CUDA is opt-in via `FIFI_SENSENOVA_CUDA=1` and requires `--family sensenova`. |
| `qwen3_8_27b_dense` | Qwen3.8-27B (dense) | Apple MLX safetensors | In source tree, not device-qualified end to end; single-sequence MLX only, refused on CUDA. |
| `minicpm5` | MiniCPM5 | CUDA GGUF | Implemented on the shared step code but not qualified; one session at a time and no published performance figures. |
| — | Qwen4-35B-A3B | GGUF loading and tokenizer only | In source tree, not served. Recipe, tokenizer and GGUF weight loading are verified against the reference; execution is not implemented. |
| `fake` | Deterministic test fixture | Built in on every backend | Echo engine that loads no weights. Useful for checking an installation; not a model family. |

## Performance

The project measured these figures with `fifisrv` on 2 December 2026 and reported them then. The raw per-run records are not in this repository, so the figures are not independently verified from raw records. Run-to-run variance on these hosts is about 4%. Each row keeps its own conditions; do not read one row as a prediction for another.

| System | Model | Weights | Prompt speed | Token speed | Context |
| --- | --- | --- | ---: | ---: | ---: |
| RTX 3090 (24 GB) | Qwen3.6-35B-A3B | `Q4_K_M` | 6,146 tokens/s at 4K | 171.0 tokens/s at 32K (weights not recorded) | 237,778 tokens (admitted capacity with 8-bit KV) |
| RTX 3090 (24 GB) | Qwen3.6-35B-A3B | `Q4_K_M` | 2,960 tokens/s at 128K | 137.3 tokens/s at 128K (weights not recorded) | 237,778 tokens (admitted capacity with 8-bit KV) |
| RTX 3090 (24 GB) | Qwen3.6-35B-A3B | `UD-IQ4_XS` | unverified at 4K | unverified at 4K | 262,144 tokens (admitted with 8-bit KV); 258,390 with 16-bit KV |
| RTX 3090 (24 GB) | Raon-1-mini | `Q4_K_M` | unverified at 8K | 104.9 tokens/s at 8K | 262,144 tokens (configured limit) |
| RTX 3090 (24 GB) | Nemotron Bolt E4B | `Q4_K_M` | unverified at 4K | unverified at 4K | 65,536 tokens (auto-sized, typical on 24 GB; not a measured run) |
| RTX 3090 (24 GB) | Qwen3.8 Flash-Next | Experimental CUDA pack (EXL3 3.05 bpw) | 66–72 tokens/s at 4K | 23–29 tokens/s | 262,144 tokens (configured limit) |
| RTX 3090 (24 GB) | Inkling 2 Mini | GGUF | unverified at 32K | unverified | not recorded |
| Apple M4 Max (36 GB) | Qwen3.6-35B-A3B | `Q4_K_M` | 1,308 tokens/s at 4K | 76.7 tokens/s at 4K | 262,144 tokens (configured limit) |
| Apple M4 Max (36 GB) | Inkling 2 Mini | safetensors | about 255 tokens/s at 2K | 31.1 tokens/s at 2K | 262,144 tokens (independently qualified context) |
| Apple M4 Max (36 GB) | Mellum 2.1 | `Q8_0` | unverified at 4K | 106.2 tokens/s at 4K (upper bound unverified) | 32,768 tokens (independently qualified context) |
| Apple M4 Max (36 GB) | Flint | MLX `int4` | unverified at 4K | unverified at 4K | 32,768 tokens (configured limit) |

Context is labelled with its basis in the table above. Admitted capacity is what startup admission accepted. A configured limit is what the engine's configuration allows, and an independently qualified context is one an independent qualification covers; neither is a measured inference result.

Rows appear only where a measurement record exists. SenseNova-Loop-9B, Qwen3.8-27B, MiniCPM5 and Qwen4-35B-A3B have no published performance figures yet.

On the RTX 3090, a second turn in a 32K conversation starts in 0.82 s from NVMe and 0.13 s from RAM (lower bound unverified), against 8.31 s for a cold prompt. With eight 2,000-token prompts at once, fifi delivers 131 tokens per second in total and 18.4 per request, with a 1.64 s median first token; all replies match sending them alone. On an Apple M4 Max (36 GB) with `Q4_K_M` weights, fifi Metal uses 6.43 GiB of process memory; lower figures from other runs are not verified.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/charts/rtx3090-qwen36-speed-dark.svg">
    <img alt="Prompt speed of fifi from 4K to 128K. Token speed of fifi with 8-bit and 16-bit KV caches from 32K to 256K." src="assets/charts/rtx3090-qwen36-speed-light.svg" width="880">
  </picture>
</p>

At 4K, fifi reads a prompt at 6,146 tokens per second on the RTX 3090. At 128K context, it still generates at 137.3 tokens per second. With 8-bit KV and `UD-IQ4_XS` weights, the same card reaches the full 262,144-token configured limit; `Q4_K_M` admits 237,778 tokens. See the [benchmarks](doc/explanation/benchmarks.md) for context capacity, state reuse, concurrency, memory, numerical quality and the full chart set.

## API and clients

`fifisrv` serves OpenAI-compatible Chat Completions (`/v1/chat/completions`), stateless Responses (`/v1/responses`) and Completions (`/v1/completions`), and Anthropic Messages (`/v1/messages`). Standard SDKs connect by pointing their base URL and API key at the server. Streaming, tool calls, thinking and reasoning controls, engine targeting with `x-engine`, session stickiness with `x-session`, and model listing are supported; see [Connect a client](doc/how-to/clients.md) and the [HTTP API reference](doc/reference/http-api.md).

Additional routes cover token scoring (`/v1/score`), tokenization and chat templates, spell-check, sampler traces, metrics, lifecycle logs, engine accounting and system capability and effective-setting rows. The [OpenAPI specification](api/openapi.yaml) lists request and response shapes. `response_format`/`text.format` schemas and forced `tool_choice` values are enforced only where the selected engine reports `grammar_constrained: true`; otherwise they return `400`. Capability-gated routes such as scoring refuse requests an engine cannot support rather than substituting a different behavior.

## Configuration and diagnostics

Configure engines in one JSON file or let `fifisrv serve` synthesize one. `prefix_reuse`, `kv_cache`, `kv_dtype`, `context_limit`, `slo`, `residency`, `supervised_engines` and model-specific options are documented in the [configuration reference](doc/reference/configuration.md), with example files in [engine/config](engine/config/README.md).

Inspect hardware, models and configuration without loading weights:

```text
fifisrv doctor [--config <path>] [--json | --bundle <file>]
fifisrv check <model_dir-or-gguf> [--json]
fifisrv config validate <path>
fifisrv config effective <path>
fifisrv --check-config <path>
fifisrv serve --model <path> --print-config
```

`GET /v1/system` reports capabilities and effective settings with their origins, including active loaded KV dtype and transform. `GET /v1/engines` reports physical memory accounting rows, while `GET /v1/logs` and `GET /metrics` expose lifecycle events and counters. `fifisrv doctor --bundle <file>` writes a shareable diagnostic bundle without reading model contents, prompts or replies. See [diagnostics](doc/how-to/diagnostics.md).

## Documentation

- [Getting started](doc/getting-started.md), [serve a model](doc/how-to/serve-a-model.md), and [connect a client](doc/how-to/clients.md)
- [Architecture](doc/explanation/architecture.md) and [current status](doc/explanation/status.md)
- [Model reference](doc/reference/models.md), [configuration reference](doc/reference/configuration.md), and [environment variables](doc/reference/environment.md)
- [HTTP API reference](doc/reference/http-api.md) and [OpenAPI specification](api/openapi.yaml)
- [Memory planning](doc/explanation/memory.md), [conversation reuse](doc/explanation/prefix-reuse.md), and [single-GPU residency](doc/how-to/single-gpu-residency.md)
- [Benchmarks](doc/explanation/benchmarks.md)
- [Diagnostics](doc/how-to/diagnostics.md) and [web UI guide](doc/how-to/web-ui.md)

## Development

From `engine/`, run the portable checks with:

```sh
cargo fmt --check
cargo clippy --locked --all-targets -- -D warnings
cargo test --locked
```

These checks do not replace CUDA or Apple Silicon device qualification. Set `FIFI_TEST_REQUIRE_DATA=1` when missing external fixtures must fail tests rather than skip.

For bug reports, include the model, checkpoint, backend, configuration, build revision, and reproduction steps, or attach a reviewed [diagnostic bundle](doc/how-to/diagnostics.md).

## Source code

```sh
git clone https://github.com/zbrdc/fifi.git
```

The server executable is `fifisrv`. The Rust crate is `fifi`.

## Thanks to

- [llama.cpp](https://github.com/ggml-org/llama.cpp)
- [MLX](https://github.com/ml-explore/mlx)
- [mlx-lm](https://github.com/ml-explore/mlx-lm)
- [ExLlamaV3](https://github.com/turboderp-org/exllamav3)
- [TabbyAPI](https://github.com/theroyallab/tabbyapi)
- [Strata](https://github.com/Niko1221/Strata)
- [Basalt](https://github.com/jesdga95/basalt)
- [mistral.rs](https://github.com/EricLBuehler/mistral.rs)
- [vLLM](https://github.com/vllm-project/vllm)
- [SGLang](https://github.com/sgl-project/sglang)

## License

fifi uses the [Apache License 2.0](LICENSE). See
[third-party notices](THIRD_PARTY_NOTICES.md) for third-party code and licenses.
