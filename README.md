<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/fifi-logo-dark.svg">
    <img alt="fifi" src="assets/fifi-logo.svg" width="224">
  </picture>
</p>

<p align="center">
  <a href="https://fifillm.com/">Website (fifillm.com)</a> ·
  <a href="https://fifillm.com/cassettes/">Cassette Library</a> ·
  <a href="doc/getting-started.md">Getting Started</a> ·
  <a href="doc/reference/models.md">Models</a> ·
  <a href="doc/explanation/benchmarks.md">Benchmarks</a> ·
  <a href="https://github.com/zbrdc/fifillm.com">Website Repo</a>
</p>

# fifi

fifi is a Rust-native local inference engine and model server for open language models on Linux (NVIDIA CUDA, CPU) and macOS (Apple Silicon Metal, MLX, CPU). It shares execution across supported architectures, plans memory before weights load, reuses conversation state, and serves OpenAI- and Anthropic-compatible APIs locally.

https://github.com/user-attachments/assets/6fffbf72-1fb9-462d-9d1a-a92520aeadcc

<p align="center">
  <sub>Verbatim <code>asciinema</code> recording of <code>fifisrv</code> with <code>grep</code>, <code>tail</code>, <code>jq</code>, and <code>curl</code> on one RTX 3090 with CUDA (pauses capped at 2.0 s). Shows <code>doctor</code>, <code>check</code>, fail-closed refusal, Qwen3.6-35B-A3B prefix reuse, Rust streaming, <code>/v1/score</code>, Bolt E4B JSON schema, and Raon-1-mini.</sub>
</p>

Support, defaults, and qualification depend on the model, backend, hardware, and configuration. See the [model families table](#supported-model-families) below, [current status](doc/explanation/status.md) for qualification details, and the [model reference](doc/reference/models.md) for checkpoints, formats, and context limits.

## Core capabilities

| Area | What fifi provides |
| --- | --- |
| Shared execution | One scheduler, session manager, and sampler serve every family. Shared layers cover fused SwiGLU/GLU and dense-GLU matvec. Attention layouts, recurrent layers, expert routing, and positional encodings stay specialized where the math differs. |
| Long-context admission | Startup plans memory before weights load and checks the context limit before work starts. Explicit limits and KV formats never drop silently. A plan that does not fit refuses the load. |
| Tier-aware KV caching | On CUDA, an authorized spill tier lets one shared planner split KV into whole positions across device memory, host RAM, and local NVMe. Unknown or unauthorized spill capacity counts as zero. Dormant recall keeps a separate physical plan. |
| Honeycomb state reuse | fifi saves conversation state after turns and at block boundaries, then restores matching token-ID prefixes. State lives on the GPU, in pinned host RAM, or on local NVMe. A restore-cost gate recomputes when recomputing is cheaper. |
| Exact response cache | Opt-in `FIFI_CHAT_RESPONSE_CACHE=1` caches stateless, non-streaming greedy chat JSON replies per engine and tenant (default off). |
| Memory and residency | One ledger accounts for discrete device memory, host RAM, unified memory, and local NVMe. Execution owners publish immutable per-category physical accounting rows on `GET /v1/engines` where available. Opt-in admission and eviction let multiple models share one GPU. |
| Numerical choices | Weight formats include GGUF quantizations, MLX affine-quantized safetensors, NVFP4, mixed NVFP4/MXFP8, and NemoChonk consolidated BF16/MXFP4 safetensors and GGML MXFP4 experts. Attention state uses `f32`, `bf16`, `f16`, and grouped 8-bit formats where supported. |
| Concurrent serving | Several sessions share one engine thread and decode window. `slo` configures concurrency limits, latency targets, and adaptive prefill chunks. Single-row decode is the exact reference. Multi-session pooled-window exactness remains unqualified on real routed Qwen3.6 checkpoints. |
| Local APIs | OpenAI-compatible Chat Completions, Completions, and stateless Responses, plus Anthropic Messages. Routes support streaming, tool calling, thinking and reasoning controls, metrics, lifecycle logs, a web UI, and engine targeting. |
| Token scoring | `POST /v1/score` returns raw probabilities, per-token log-probabilities, top-N entries, entropy, and bits per byte. Scoring reuses and saves the shared prompt prefix by default. Requests for prompt log-probabilities bypass prefix reuse. Unsupported engines refuse rather than fabricate a score. |
| Diagnostics and settings | `GET /v1/system` reports capabilities, resolved settings, value origins, and the active KV dtype and transform. `GET /v1/engines` reports physical accounting rows. CLI tools inspect hardware, models, and configuration without loading weights. |
| Output constraints | The shared sampler enforces `response_format`, `text.format`, and forced `tool_choice` where an engine reports `grammar_constrained: true`. Engines that cannot enforce them refuse with HTTP `400`. |
| Safe startup | Configuration keys, loopback binding, local model storage, memory admission, and model compatibility fail closed. Experimental or unqualified switches stay off by default. |
| Cassettes (experimental) | Reversible patches for compatible MoE models let operators test alternate expert weights without keeping a second full checkpoint. Live switching is off by default and operator-only. Browse releases and inspect metadata at the [Cassette Library](https://fifillm.com/cassettes/). |

## Getting started

fifi ships as source with no published binary, installer, container image, or service unit yet. Follow the [getting-started guide](doc/getting-started.md) for prerequisites and full setup details. The Rust crate is `fifi`, the server binary is `fifisrv`, and the evaluation binary is `fifieval`.

```sh
git clone https://github.com/zbrdc/fifi.git
cd fifi/engine

# Portable build for the fake engine and supported CPU paths
cargo build --locked --release --bin fifisrv

# NVIDIA CUDA on Linux (requires the CUDA toolkit)
cargo build --locked --release --bin fifisrv --features native-cuda

# Apple Silicon on macOS (requires Xcode command line tools)
cargo build --locked --release --bin fifisrv --features native-metal,native-mlx
```

Start with a config file (`api_key_env` names the variable holding the API key):

```sh
export FIFI_API_KEY=my-secret-key
target/release/fifisrv --config fifi.json
```

Or let `fifisrv serve` detect a local path, model name, or Hugging Face repository and build a configuration:

```sh
target/release/fifisrv serve --model /path/to/model.gguf
```

The server needs no API key by default. Set `ENGINESRV_REQUIRE_API_KEY=1` to require one. A start that requires a key and finds no `ENGINESRV_API_KEY` or `FIFI_API_KEY` creates or reuses `$XDG_CONFIG_HOME/fifi/loopback-key` (`~/.config/fifi/loopback-key` by default, mode `0600`). Pass `--print-config` to print the generated JSON without starting the server or downloading weights. See [Serve a model without a config file](doc/how-to/serve-a-model.md) and [Connect a client](doc/how-to/clients.md). Families that require multi-field configuration use `--config`.

## Supported hardware

| Backend | Where it runs | Notes |
| --- | --- | --- |
| NVIDIA CUDA | Linux, discrete and unified-memory NVIDIA GPUs | Build with `--features native-cuda` and the CUDA toolkit. Supports graph capture, tiered expert execution, and CUDA KV paths on qualified models. |
| Apple Metal | macOS on Apple Silicon | Build with `--features native-metal`. Default selection on large M4 Max working sets and qualified native GGUF families. |
| Apple MLX | macOS on Apple Silicon | Build with `--features native-mlx`. Default when Metal is not selected, and used by MLX-only and fallback paths. |
| CPU | Linux and macOS | Portable build. Serves the `fake` fixture, `fifisrv decision`, and supported CPU reference paths. |

## Supported model families

This table summarizes current family scope. See the [model reference](doc/reference/models.md) for checkpoints, tokenizers, and context limits, and [current status](doc/explanation/status.md) for qualification details and switches.

| Family (`config` id) | Model | Backends and formats | Current scope |
| --- | --- | --- | --- |
| `qwen3_6_35b_a3b` | Qwen3.6-35B-A3B | CUDA GGUF, Apple Metal GGUF, Apple MLX safetensors | Long-context MoE model. Qualified and default-on on single-card CUDA GGUF, M4 Max Metal, and MLX elsewhere. Honeycomb reuse, NVMe cache, and scoring are qualified on single-session CUDA. |
| `inkling2_mini` | Inkling 2 Mini | Apple Metal safetensors, Apple MLX safetensors and GGUF | Native Metal qualified and default-on on M4 Max. MLX fallback measured. |
| `inkling2_loop` | Inkling 2 Mini | CUDA GGUF and safetensors, CPU | CUDA qualified on one GPU and default-on when configured. Progressive KV and Honeycomb parking on qualified cards. Requires `--config`. |
| `raon1` | Raon-1-mini | CUDA GGUF | Qualified on Ampere+ and default-on on qualified large discrete GPUs. Reads tokenizer and chat template from GGUF. |
| `gemma4` | Nemotron Bolt E4B | CUDA GGUF | Qualified and default-on for Bolt E4B `Q8_0` and K-quant conversions. Auto GPU CoW and decode graph on qualified SM86/SM89. Other Gemma 4 checkpoints are not served. |
| `mellum2_1` | Mellum 2.1 | Apple Metal GGUF | Qualified and default-on on M4 Max. Requires `--features native-metal` and `--config`. |
| `flint` | Flint | CUDA GGUF, Apple Metal GGUF, Apple MLX safetensors | Qualified on CUDA and Apple Silicon paths. Configured GGUF and Metal paths default-on within limits. Uses shared `LoopStep` with automatic expert spillover on CUDA. |
| `muse_glimmer` | Muse Glimmer 1.5 30B (text core) | CUDA GGUF, opt-in Apple Metal GGUF | Qualified text core on CUDA with optional DFlash-2 sidecar. Vision `mmproj` is not consumed. Metal is opt-in (`FIFI_MUSE_METAL=1`) and unqualified. |
| `nemotron35` | Nemotron 3.5 Super | CUDA and CPU NVFP4 safetensors | Measured on CUDA for greedy decoding. Non-greedy and constrained paths are fixture-tested only. No prefix reuse. Refuses GGUF. |
| `qwen3_8_flash_next` | Qwen3.8 Flash-Next | Apple MLX, CUDA GGUF opt-in | Experimental. EXL3 is not supported. Uses shared fused SwiGLU routed experts and publishes physical accounting rows on the CUDA step. |
| `sensenova` | SenseNova-Loop-9B | CPU, opt-in CUDA GGUF | Experimental. CPU serves within its configured limit. CUDA requires `FIFI_SENSENOVA_CUDA=1` and `--family sensenova`. |
| `qwen3_8_27b_dense` | Qwen3.8-27B (dense) | Apple MLX safetensors | In source tree, not device-qualified end to end. Single-sequence MLX only, refused on CUDA. |
| `minicpm5` | MiniCPM5 | CUDA GGUF | Implemented on shared step code, not qualified. Single session, no published performance figures. |
| `nemochonk` | Mistral NemoChonk Nano Preview (95B-A7B) | CUDA GGUF (host fallback), host CPU checkpoint | Implemented, not qualified. Requires official Tekken v15 `tekken.json`. Serial decode with VRAM, pinned host, and streamed MXFP4 experts on CUDA. |
| — | SenseNova-Decision-4B | CPU GGUF CLI (`fifisrv decision`) | Implemented, not qualified. Not served over HTTP. Answers choice, yes/no, and score JSON queries. |
| — | Qwen4-35B-A3B | GGUF loading and tokenizer only | In source tree, not served. Execution is not implemented. |
| `fake` | Deterministic test fixture | Built in on every backend | Echo engine that loads no weights. Checks an installation. Not a model family. |

## Performance

The project measured these figures with `fifisrv` on 2 December 2026 and reported them then. Raw per-run records are not in this repository, so these figures are not independently verified from raw records. Run-to-run variance on these hosts is about 4%. Each row keeps its own conditions.

| System | Model | Weights | Prompt speed | Token speed | Context |
| --- | --- | --- | ---: | ---: | ---: |
| RTX 3090 (24 GB) | Qwen3.6-35B-A3B | `Q4_K_M` | 6,146 tokens/s at 4K | 171.0 tokens/s at 32K (weights not recorded) | 237,778 tokens (admitted capacity with 8-bit KV) |
| RTX 3090 (24 GB) | Qwen3.6-35B-A3B | `Q4_K_M` | 2,960 tokens/s at 128K | 137.3 tokens/s at 128K (weights not recorded) | 237,778 tokens (admitted capacity with 8-bit KV) |
| RTX 3090 (24 GB) | Qwen3.6-35B-A3B | `UD-IQ4_XS` | unverified at 4K | unverified at 4K | 262,144 tokens (admitted with 8-bit KV), 258,390 with 16-bit KV |
| RTX 3090 (24 GB) | Raon-1-mini | `Q4_K_M` | unverified at 8K | 104.9 tokens/s at 8K | 262,144 tokens (configured limit) |
| RTX 3090 (24 GB) | Nemotron Bolt E4B | `Q4_K_M` | unverified at 4K | unverified at 4K | 65,536 tokens (auto-sized, typical on 24 GB, not a measured run) |
| RTX 3090 (24 GB) | Qwen3.8 Flash-Next | Experimental CUDA pack (EXL3 3.05 bpw, historical before removal) | 66–72 tokens/s at 4K | 23–29 tokens/s | 262,144 tokens (configured limit) |
| RTX 3090 (24 GB) | Inkling 2 Mini | GGUF | unverified at 32K | unverified | not recorded |
| Apple M4 Max (36 GB) | Qwen3.6-35B-A3B | `Q4_K_M` | 1,308 tokens/s at 4K | 76.7 tokens/s at 4K | 262,144 tokens (configured limit) |
| Apple M4 Max (36 GB) | Inkling 2 Mini | safetensors | about 255 tokens/s at 2K | 31.1 tokens/s at 2K | 262,144 tokens (independently qualified context) |
| Apple M4 Max (36 GB) | Mellum 2.1 | `Q8_0` | unverified at 4K | 106.2 tokens/s at 4K (upper bound unverified) | 32,768 tokens (independently qualified context) |
| Apple M4 Max (36 GB) | Flint | MLX `int4` | unverified at 4K | unverified at 4K | 32,768 tokens (configured limit) |

Context labels state their basis. Admitted capacity is what startup admission accepted. A configured limit is what configuration allows. An independently qualified context is one covered by independent qualification. None of these is a measured inference result.

SenseNova-Loop-9B, SenseNova-Decision-4B, Qwen3.8-27B, MiniCPM5, Mistral NemoChonk, and Qwen4-35B-A3B have no published benchmark table rows yet. Muse Glimmer 1.5 numbers live in [current status](doc/explanation/status.md).

On the RTX 3090, a second turn in a 32K conversation starts in 0.82 s from NVMe and 0.13 s from RAM (lower bound unverified). A cold prompt takes 8.31 s. With eight 2,000-token prompts at once, fifi delivers 131 tokens per second total and 18.4 per request, with a 1.64 s median first token. In that 2 December run, all replies matched sending them alone. A later December probe found mismatches at width 8 on routed Qwen3.6. See [current status](doc/explanation/status.md). On an Apple M4 Max (36 GB) with `Q4_K_M` weights, fifi Metal uses 6.43 GiB of process memory. Lower figures from other runs are not verified.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/charts/rtx3090-qwen36-speed-dark.svg">
    <img alt="Prompt speed of fifi from 4K to 128K. Token speed of fifi with 8-bit and 16-bit KV caches from 32K to 256K." src="assets/charts/rtx3090-qwen36-speed-light.svg" width="880">
  </picture>
</p>

At 4K, fifi reads a prompt at 6,146 tokens per second on the RTX 3090. At 128K context, it generates at 137.3 tokens per second. With 8-bit KV and `UD-IQ4_XS` weights, the same card reaches the 262,144-token configured limit. `Q4_K_M` admits 237,778 tokens. See [benchmarks](doc/explanation/benchmarks.md) for context capacity, state reuse, concurrency, memory, numerical quality, and all charts.

## API and clients

`fifisrv` serves OpenAI-compatible Chat Completions (`/v1/chat/completions`), stateless Responses (`/v1/responses`), Completions (`/v1/completions`), and Anthropic Messages (`/v1/messages`). Standard SDKs connect by pointing their base URL and API key at the server. Routes support streaming, tool calls, thinking controls, `x-engine` targeting, `x-session` stickiness, and model listing. See [Connect a client](doc/how-to/clients.md) and the [HTTP API reference](doc/reference/http-api.md).

Other routes cover token scoring (`/v1/score`), tokenization, chat templates, spell-check, sampler traces, metrics, lifecycle logs, engine accounting, and effective settings. The [OpenAPI specification](api/openapi.yaml) defines request and response schemas. Engines enforce `response_format`, `text.format`, and forced `tool_choice` only when `grammar_constrained: true`. Otherwise they return HTTP `400`. Capability-gated routes refuse unsupported requests rather than substitute another behavior.

## Configuration and diagnostics

Configure engines in one JSON file or let `fifisrv serve` synthesize one. The [configuration reference](doc/reference/configuration.md) documents `prefix_reuse`, `kv_cache`, `kv_dtype`, `context_limit`, `slo`, `residency`, `supervised_engines`, and family options. Example configs live in [engine/config](engine/config/README.md).

Inspect hardware, models, and configuration without loading weights, or run a CPU decision model:

```text
fifisrv doctor [--config <path>] [--json | --bundle <file>]
fifisrv check <model_dir-or-gguf> [--json]
fifisrv config validate <path>
fifisrv config effective <path>
fifisrv --check-config <path>
fifisrv serve --model <path> --print-config
fifisrv decision --model <path.gguf> < request.json
```

`GET /v1/system` reports capabilities and effective settings with origins, including the loaded KV dtype and transform. `GET /v1/engines` reports physical memory accounting rows. `GET /v1/logs` and `GET /metrics` expose lifecycle events and counters. `fifisrv doctor --bundle <file>` writes a shareable diagnostic bundle without reading model contents, prompts, or replies. See [diagnostics](doc/how-to/diagnostics.md).

## Documentation

- **Start:** [Getting started](doc/getting-started.md), [serve a model](doc/how-to/serve-a-model.md), and [connect a client](doc/how-to/clients.md)
- **Model guides:** [Qwen3.6](doc/how-to/qwen36.md), [Flint](doc/how-to/flint.md), [Inkling 2 Mini (Apple Silicon)](doc/how-to/inkling.md), [Inkling 2 Mini (CUDA/CPU)](doc/how-to/inkling-loop.md), and [Nemotron 3.5](doc/how-to/nemotron.md)
- **Concepts:** [Architecture](doc/explanation/architecture.md), [current status](doc/explanation/status.md), [memory planning](doc/explanation/memory.md), [conversation reuse](doc/explanation/prefix-reuse.md), [single-GPU residency](doc/how-to/single-gpu-residency.md), and [benchmarks](doc/explanation/benchmarks.md)
- **Reference:** [Models](doc/reference/models.md), [configuration](doc/reference/configuration.md), [environment variables](doc/reference/environment.md), [HTTP API](doc/reference/http-api.md), and [OpenAPI spec](api/openapi.yaml)
- **Operations:** [Diagnostics](doc/how-to/diagnostics.md), [web UI](doc/how-to/web-ui.md), [website](https://fifillm.com/), and [Cassette Library](https://fifillm.com/cassettes/)

## Development

From `engine/`, run the portable checks:

```sh
cargo fmt --check
cargo clippy --locked --all-targets -- -D warnings
cargo test --locked
```

These checks do not replace CUDA or Apple Silicon device qualification. `FIFI_TEST_REQUIRE_DATA=1` makes missing external fixtures fail tests rather than skip.

For bug reports, include the model, checkpoint, backend, configuration, build revision, and reproduction steps, or attach a reviewed [diagnostic bundle](doc/how-to/diagnostics.md).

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

© 2026 Dan Campos. fifi uses the [Apache License 2.0](LICENSE). See [third-party notices](THIRD_PARTY_NOTICES.md) for third-party code and licenses.
