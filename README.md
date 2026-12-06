<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/fifi-logo-dark.svg">
    <img alt="fifi" src="assets/fifi-logo.svg" width="224">
  </picture>
</p>

# fifi

fifi is a local LLM inference engine and HTTP model server written in Rust. It
runs supported checkpoints on Apple Silicon (native Metal and MLX) and on NVIDIA
GPUs (in-house CUDA kernels), serving OpenAI-style (`/v1/chat/completions`,
`/v1/completions`, `/v1/responses`) and Anthropic-style (`/v1/messages`) APIs
with streaming, tool calls, Prometheus `/metrics`, and an optional browser UI.

Read the [getting-started guide](doc/getting-started.md) to build `enginesrv`
and send a first request. With a build in hand,
`enginesrv serve --model <path or org/repo>` starts a model without writing a
configuration file; see
[Serve a model without a config file](doc/how-to/serve-a-model.md) and
[Connect a client](doc/how-to/clients.md).

## Strengths and current limits

### Where fifi is strong

- **128K–256K context on single-card consumer hardware**: Default `Int8G32` Q8
  KV cache fits 256K Qwen3.6-35B-A3B (`108.2 tok/s` decode) and 256K
  Raon-1-mini (`73 tok/s` decode) on one 24 GB GPU with `<= +0.011` perplexity
  delta and 8/8 multi-needle retrieval where FP16 KV runs out of memory. On
  36 GB Apple M4 Max, native Metal serves Qwen3.6 and Inkling 2 Mini up to 256K
  by default (512K opt-in).
- **Stateful prefix reuse and sub-second NVMe restore**: Checkpoints attention
  KV together with recurrent and hybrid state (DeltaNet, Mamba, short
  convolutions, sliding-window rings, and MLA latent caches) across turns and
  server restarts. Follow-up 32K–144K turns start in `0.08–1.75 s` (`30x–335x`
  faster than cold prefill), and cold-restart NVMe restore recovers a 128K
  Qwen3.6 context in `1.31 s` (`47.2 s` cold) with exact greedy parity.
- **Hybrid and looped MoE execution**: Dedicated CUDA and Metal paths run
  architectures where generic graph executors hit host-sync or memory-copy
  bottlenecks. On M4 Max, default-on native Metal runs Inkling 2 Mini's 48-visit
  looped MoE roughly `70x` faster on cold prefill (`~255` vs `3.5 tok/s`) and
  `10.4x` faster on decode (`31.1` vs `3.0 tok/s`) than the MLX fallback while
  using `1.03 GiB` of process RAM instead of `16.84 GiB`.
- **Upfront memory admission and deterministic concurrency**: Startup computes
  exact device and host memory budgets before loading weights and refuses cleanly
  rather than spilling into swap or unmeasured PCIe thrash. Concurrent greedy
  requests produce 100% solo-identical outputs (`16/16` streams matching `c=1`).

### Where fifi trails or has hard limits

- **Multi-stream batched decode throughput**: `fifi` steps 1 to 8 concurrent
  sequences without grouped-expert decode GEMM, trading peak batch throughput
  for lower median TTFT (`1.64 s` vs `3.45 s` at `c=8`) and bit-exact solo
  parity. At 8 concurrent streams on an RTX 3090, `llama.cpp` continuous
  batching reaches `231 tok/s` aggregate decode vs `131 tok/s` on `fifi`.
- **Single-turn Qwen3.6 speed vs in-process `MLX-LM` on Mac**: Running 4-bit
  Qwen3.6 directly in-process without HTTP framing, `MLX-LM` remains `21%–33%`
  faster on cold 4K prefill (`1,661` vs `1,308 tok/s`) and decode (`115.3` vs
  `76.7–79.5 tok/s`). Native Metal auto-selection currently targets M4 Max
  (`>= 28 GiB` working set); smaller Apple Silicon Macs use MLX unless opted in.
- **Curated model matrix**: Support is implemented per architecture, checkpoint
  layout, and chat/thinking protocol rather than arbitrary Hugging Face `AutoModel`
  code. See the [model reference](doc/reference/models.md) for what runs.
- **Missing API constraints and multi-GPU limits**: Grammar-constrained JSON
  output (`response_format` of `json_object` or `json_schema`) and forced tool
  selection (`tool_choice: "required"`) are not wired and return `400`.
  Nemotron 3.5 Super on CUDA accepts greedy decoding (`temperature: 0`) only,
  and multi-GPU P2P execution remains experimental.

## Models

fifi loads checkpoints from local disk (or downloads GGUF repositories through
the Hugging Face cache on `enginesrv serve`): GGUF and safetensors on CUDA and
Apple Silicon Metal, MLX packs on Apple Silicon, and NVFP4 safetensors for
Nemotron 3.5 Super and Inkling 2 Mini.

Model guides cover [Qwen3.6](doc/how-to/qwen36.md), [Flint](doc/how-to/flint.md),
[Nemotron 3.5 Super](doc/how-to/nemotron.md),
[Inkling 2 Mini on Apple Silicon](doc/how-to/inkling.md),
[Inkling 2 Mini on CUDA or CPU](doc/how-to/inkling-loop.md), and
[single-GPU multi-model rotation](doc/how-to/single-gpu-residency.md). See the
[model reference](doc/reference/models.md) for all 12 families (including Bolt
E4B, Raon-1, Mellum 2.1, Flash-Next, and SenseNova-Loop) and
[current status](doc/explanation/status.md) for qualification states.

## Performance

Measured through `enginesrv` as of 2 December 2026:

- **RTX 3090 (24 GB), Qwen3.6-35B-A3B (`Q4_K_M`, default `Int8G32` Q8 KV)**:
  Cold prefill hits `6,146 tok/s` at 4K (`+45%` vs `llama.cpp`), `5,054 tok/s`
  at 32K (`+21%` vs `llama.cpp`), and `2,960 tok/s` at 128K. Codebook
  `UD-IQ4_XS` and `UD-IQ3_XXS` reach `4,926–4,997 tok/s` at 8K and fit the full
  262K ceiling with `2.6–6.9 GiB` of spare VRAM. Long-context Q8 decode sustains
  `171.0 tok/s` at 32K, `137.3 tok/s` at 128K (`+42.5%` over F16 KV), and
  `108.2 tok/s` at 256K.
- **RTX 3090 (24 GB), Raon-1-mini (28B MLA + DeltaNet, `Q4_K_M`)**: Unabsorbed
  Tensor Core MLA prefill reaches `4,857 tok/s` at 8K and `3,745 tok/s` at 35K,
  scales to 256K context (`73 tok/s` decode at 250K), and restores a 144K turn
  in `0.57 s` (`118x` over cold) with default-on pooled session parking.
- **Apple M4 Max (36 GB), default-on native Metal**: Qwen3.6 `Q4_K_M` reaches
  `1,308 tok/s` 4K prefill (`+12%` over `fifi` MLX), `76.7 tok/s` 4K decode
  (`13.17 ms` P99 ITL), and `23.6 tok/s` 250K decode (`+41%` over `fifi` MLX),
  with `1.10 s` warm 32K Turn-2 restore. Inkling 2 Mini (`<= 256K` default)
  decodes at `31.1 tok/s` (`10.4x` over MLX) and restores 32K prefixes in
  `1.75 s` (`335x` before resident prefill's additional `4.1x` warm speedup).

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/charts/rtx3090-qwen36-speed-dark.svg">
    <img alt="Single RTX 3090 cold prefill vs llama.cpp and long-context decode scaling to 256K" src="assets/charts/rtx3090-qwen36-speed-light.svg" width="880">
  </picture>
</p>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/charts/apple-silicon-metal-gains-dark.svg">
    <img alt="Apple Silicon M4 Max native Metal vs fifi MLX and MLX-LM on Qwen3.6 and Inkling 2 Mini" src="assets/charts/apple-silicon-metal-gains-light.svg" width="880">
  </picture>
</p>

See [benchmarks](doc/explanation/benchmarks.md) for quantization selection,
prefix-reuse and concurrency tradeoff charts, logit divergence vs `llama.cpp`,
and per-family measurements.

## Configuration and diagnostics

fifi plans memory before loading weights and supports multi-tier conversation
reuse across GPU, host RAM, and local NVMe storage. See the
[configuration reference](doc/reference/configuration.md),
[example configurations](engine/config/README.md),
[memory planning](doc/explanation/memory.md), and
[conversation reuse](doc/explanation/prefix-reuse.md).

Use `enginesrv doctor`, `enginesrv check`, `enginesrv --check-config`, and
`enginesrv config effective` to inspect hardware and configuration state without
loading weights. See [diagnostics](doc/how-to/diagnostics.md).

## Documentation

- [HTTP API reference](doc/reference/http-api.md) and
  [OpenAPI specification](api/openapi.yaml)
- [Web UI guide](doc/how-to/web-ui.md)
- [Environment variables](doc/reference/environment.md) and
  [internal flags](doc/reference/internal-environment.md)
- [Benchmarks](doc/explanation/benchmarks.md),
  [next-token divergence vs llama.cpp](doc/explanation/kld-vs-llamacpp.md),
  [M4 Max Metal vs MLX matrix](doc/explanation/metal-mlx-qualification-matrix.md),
  and [current status](doc/explanation/status.md)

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
- [TabbyAPI](https://github.com/theroyallab/tabbyAPI)
- [Strata](https://github.com/Niko1221/Strata)
- [Basalt](https://github.com/jesdga95/basalt)
- [mistral.rs](https://github.com/EricLBuehler/mistral.rs)
- [vLLM](https://github.com/vllm-project/vllm)
- [SGLang](https://github.com/sgl-project/sglang)

## License

fifi uses the [Apache License 2.0](LICENSE). See
[third-party notices](THIRD_PARTY_NOTICES.md) for third-party code and licenses.
