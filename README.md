<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/fifi-logo-dark.svg">
    <img alt="fifi" src="assets/fifi-logo.svg" width="224">
  </picture>
</p>

# fifi

fifi is a Rust-native local inference engine and model server for modern language models. Its architecture centers on shared execution, efficient resource management, long-context inference and reusable inference state across supported model architectures and hardware backends.

The engine supports NVIDIA CUDA, Apple Silicon Metal and MLX, with CPU execution available for supported operations and models.

## Core capabilities

- **Shared execution:** Reusable inference operations for dense, mixture-of-experts, attention-based and hybrid recurrent architectures.
- **Long-context inference:** Memory-aware context admission and efficient attention-state representations.
- **Honeycomb:** Reuse, preserve and restore compatible inference state across requests and memory tiers.
- **Memory management:** Coordinate model weights, inference state and execution workspace across available physical resources.
- **Numerical precision:** Select supported weight and inference-state representations according to hardware capabilities, quality requirements and memory constraints.
- **Concurrent serving:** Schedule multiple inference requests using supported batching and session-management mechanisms.
- **Model residency:** Manage supported models within available memory and reduce unnecessary reloads.
- **Local serving:** OpenAI-compatible and Anthropic-compatible APIs, streaming, tool calling, metrics and a browser interface.

Capability availability and default enablement depend on the selected model, backend and configuration. Consult the [model reference](doc/reference/models.md) and [current status](doc/explanation/status.md) for current support.

## Getting started

Build fifi, select a supported checkpoint and start the inference server:

```sh
enginesrv serve --model /path/to/model.gguf
```

fifi is distributed as source: there is no published binary or install script yet. The [getting-started guide](doc/getting-started.md) lists the prerequisites for each backend, the exact build commands, how to put `enginesrv` on your `PATH`, and how to send a first request. See [Serve a model without a config file](doc/how-to/serve-a-model.md) and [Connect a client](doc/how-to/clients.md) for the two shortest paths to a first reply.

## How a request runs

1. The HTTP layer validates the request, applies the chat template and tokenizes it.
2. Admission checks the context limit and the memory the request needs before any weight is read.
3. The scheduler gives the request a session and runs it in a decode window with the other active sessions.
4. The shared execution path runs the model's layers, and the shared sampler picks each token.
5. The reply streams back, and the engine keeps compatible state for a later turn.

[Architecture](doc/explanation/architecture.md) explains each step, the resource accounting behind it, and what is shared across models.

## Supported hardware

| Backend | Where it runs | Notes |
| --- | --- | --- |
| NVIDIA CUDA | Linux, discrete and unified-memory NVIDIA GPUs | The CUDA toolkit is required at build time. |
| Apple Metal | macOS on Apple Silicon | Selected by default on an M4 Max with at least 28 GiB of working memory. |
| Apple MLX | macOS on Apple Silicon | Used when Metal is not selected. |
| CPU | Linux and macOS | Available for supported operations and models. |

## Supported model architectures

| Architecture | Backends | Checkpoint formats |
| --- | --- | --- |
| Qwen3.6 | CUDA, Metal, MLX | GGUF; MLX 4-bit |
| Qwen3.8 (dense) | MLX | safetensors |
| Qwen3.8 Flash-Next | CUDA (experimental), MLX (experimental) | EXL3; GGUF; safetensors |
| Flint | CUDA, Metal, MLX | GGUF; MLX `int4` |
| Gemma 4 E4B (Bolt) | CUDA | GGUF |
| Mellum 2.1 | Metal | GGUF |
| Nemotron 3.5 Super | CUDA, CPU | NVFP4 safetensors |
| Raon-1-mini | CUDA | GGUF |
| Inkling 2 Mini | Metal, MLX, CUDA, CPU | safetensors; GGUF |
| SenseNova-Loop-9B | CPU, CUDA (opt-in) | GGUF |
| MiniCPM5 | CUDA | GGUF |

The [model reference](doc/reference/models.md) lists the `family` ids, the checkpoints, the weight formats and the context limits. MiniCPM5 is implemented on CUDA and is not qualified; no performance figures are published. Qwen4-35B-A3B is in the source tree but is not served: its recipe, tokenizer and GGUF weight loading are verified against the reference, and execution is not implemented. [Current status](doc/explanation/status.md) records how far each model and each capability is qualified, and what is enabled by default.

## Performance

The project measured these figures with `enginesrv` on 2 December 2026 and reported them then. The raw per-run records are not in this repository, so the figures are not independently verified from raw records. Run-to-run variance on these hosts is about 4%. Each row keeps its own conditions; do not read one row as a prediction for another.

| System | Model | Weights | Prompt speed | Token speed | Context |
| --- | --- | --- | ---: | ---: | ---: |
| RTX 3090 (24 GB) | Qwen3.6-35B-A3B | `Q4_K_M` | 6,146 tokens/s at 4K | 171.0 tokens/s at 32K (weights not recorded) | 237,778 tokens (admitted capacity) |
| RTX 3090 (24 GB) | Raon-1-mini | `Q4_K_M` | unverified at 8K | 104.9 tokens/s at 8K | 262,144 tokens (configured limit) |
| RTX 3090 (24 GB) | Nemotron Bolt E4B | `Q4_K_M` | unverified at 4K | unverified at 4K | 65,536 tokens (auto-sized, typical on 24 GB; not a measured run) |
| Apple M4 Max (36 GB) | Qwen3.6-35B-A3B | `Q4_K_M` | 1,308 tokens/s at 4K | 76.7 tokens/s at 4K | 262,144 tokens (configured limit) |
| Apple M4 Max (36 GB) | Mellum 2.1 | `Q8_0` | unverified at 4K | 106.2 tokens/s at 4K (upper bound unverified) | 32,768 tokens (independently qualified context) |
| Apple M4 Max (36 GB) | Flint | MLX `int4` | unverified at 4K | unverified at 4K | 32,768 tokens (configured limit) |

Context is labelled with its basis in the table above. Admitted capacity is what startup admission accepted. A configured limit is what the engine's configuration allows, and an independently qualified context is one an independent qualification covers; neither is a measured inference result.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/charts/rtx3090-qwen36-speed-dark.svg">
    <img alt="Prompt speed of fifi and llama.cpp at 4K, 32K and 128K. Token speed of fifi from 32K to 256K." src="assets/charts/rtx3090-qwen36-speed-light.svg" width="880">
  </picture>
</p>

fifi reads a 4K prompt 45% faster than llama.cpp on the same card and weights, and a 32K prompt 21% faster. Each engine used its default KV cache format.

A second turn in a 32K conversation of `Qwen3.6-35B-A3B` with `Q4_K_M` weights on the RTX 3090 starts in 0.13 s when fifi holds the state in RAM; the record marks the lower bound unverified. It starts in 0.82 s when the state comes from NVMe. A cold prompt takes 8.31 s.

See [benchmarks](doc/explanation/benchmarks.md) for the method, the other models, the other charts, and the accuracy cost of the 8-bit KV cache.

## Limits

- **Several requests at once.** fifi does not merge the matrix multiplications of concurrent requests. With eight 2,000-token prompts of `Qwen3.6-35B-A3B` sent at once on the RTX 3090, llama.cpp generates 231 tokens per second in total and fifi generates 131. fifi starts each reply sooner: 1.64 s median against 3.45 s. See [concurrent requests](doc/explanation/benchmarks.md#concurrent-requests).
- **Single turns on a Mac.** MLX-LM is faster on a single turn. It loads its own 4-bit weights in a Python process with no HTTP server. With `Qwen3.6-35B-A3B` on an Apple M4 Max, it reads a 4K prompt at 1,661 tokens per second against 1,308 for fifi, and it generates at 115.3 against 76.7. fifi used 6.43 GiB of process memory in the recorded run; MLX-LM used about 20 GiB. Lower figures from other runs are not verified.
- **Apple Silicon.** fifi selects the native Metal backend by default on an M4 Max with at least 28 GiB of working memory. Smaller Macs use the MLX backend unless you set `FIFI_Q36_METAL=1`.
- **Models.** fifi does not run arbitrary Hugging Face `AutoModel` code. See the [model reference](doc/reference/models.md) for what runs.
- **Output constraints.** `response_format`, `text.format` and a forced `tool_choice` are enforced by engines that report `grammar_constrained: true` on `GET /v1/system`. Other engines refuse them with `400` rather than answer without the constraint.
- **Sampling.** Nemotron 3.5 Super on CUDA accepts greedy decoding only.
- **Multiple GPUs.** Multi-GPU execution is experimental.

## Configuration and diagnostics

fifi plans memory before it loads weights. It keeps conversation state in GPU memory, in host RAM, or on local NVMe storage. See the [configuration reference](doc/reference/configuration.md), [example configurations](engine/config/README.md), [memory planning](doc/explanation/memory.md), and [how conversation reuse works](doc/explanation/prefix-reuse.md).

Use `enginesrv doctor`, `enginesrv check`, `enginesrv --check-config`, and `enginesrv config effective` to inspect hardware and configuration state without loading weights. See [diagnostics](doc/how-to/diagnostics.md).

## Documentation

- [Architecture](doc/explanation/architecture.md)
- [Current status](doc/explanation/status.md)
- [Model reference](doc/reference/models.md)
- [HTTP API reference](doc/reference/http-api.md) and [OpenAPI specification](api/openapi.yaml)
- [Memory planning](doc/explanation/memory.md) and [conversation reuse](doc/explanation/prefix-reuse.md)
- [Benchmarks](doc/explanation/benchmarks.md) and [next-token divergence vs llama.cpp](doc/explanation/kld-vs-llamacpp.md)
- [Environment variables](doc/reference/environment.md)
- [Web UI guide](doc/how-to/web-ui.md)

## Development

From `engine/`, run the portable checks with:

```sh
cargo fmt --check
cargo clippy --locked --all-targets -- -D warnings
cargo test --locked
```

These checks do not replace CUDA or Apple Silicon device qualification. Set
`FIFI_TEST_REQUIRE_DATA=1` when missing external fixtures must fail tests rather
than skip.

For bug reports, include the model, checkpoint, backend, configuration, build
revision, and reproduction steps, or attach a reviewed
[diagnostic bundle](doc/how-to/diagnostics.md).

## Source code

```sh
git clone https://github.com/zbrdc/fifi.git
```

The server executable is `enginesrv`. The Rust crate is `inference-engine`.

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
