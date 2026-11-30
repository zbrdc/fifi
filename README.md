<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/fifi-logo-dark.svg">
    <img alt="fifi" src="assets/fifi-logo.svg" width="224">
  </picture>
</p>

# fifi

fifi is a local LLM inference engine and model server written in Rust. It runs
supported models on Apple Silicon using MLX/Metal and on NVIDIA GPUs using CUDA.
It provides OpenAI-style and Anthropic-style HTTP APIs, with streaming and tool
calls.

Read the [getting-started guide](doc/getting-started.md) to build fifi and run
the server. With a build in hand, `enginesrv serve --model <path or name>`
starts a model without a config file. See
[Serve a model without a config file](doc/how-to/serve-a-model.md). To connect
an application, see [Connect a client](doc/how-to/clients.md).

## Models

fifi runs supported checkpoints downloaded from Hugging Face: GGUF files on
CUDA, MLX packs on Apple Silicon, and NVFP4 safetensors for Nemotron and
Inkling. Download the files to local storage before loading them.

Support depends on the model architecture, checkpoint, tokenizer, and backend.
Not every model or quantization in these formats works. See the
[model reference](doc/reference/models.md) for checkpoint sources and context
limits, and the [current status](doc/explanation/status.md) for qualification
and known limitations.

The model guides cover [Qwen3.6](doc/how-to/qwen36.md),
[Flint](doc/how-to/flint.md), [Nemotron 3.5 Super](doc/how-to/nemotron.md) and
Inkling 2 Mini ([Mac](doc/how-to/inkling.md),
[CUDA or CPU](doc/how-to/inkling-loop.md)). The
[model reference](doc/reference/models.md) covers the other families.

## Performance

Latest measurements (29 Nov 2026) on a single RTX 3090 (24 GB) with
Qwen3.6-35B-A3B (`Q4_K_M` GGUF, default `Int8G32` Q8 KV cache):

- **Cold prefill**: 6,146 tok/s at 4K, 5,054 tok/s at 32K, and 2,960 tok/s at
  128K (+27% to +45% over 20 Nov Q8 KV; 1.2x to 1.45x faster than `llama.cpp`
  in 28 Nov comparisons).
- **Long-context decode**: 171.0 tok/s at 32K, 137.3 tok/s at 128K (+42.5% over
  F16 KV), and 108.2 tok/s at 256K on one 24 GB card with 8/8 multi-needle
  retrieval.
- **NVMe prefix restore**: 0.82 s at 33K (vs 8.31 s cold), 1.36 s at 67K (vs
  20.31 s cold), and 1.31 s at 128K (vs 47.2 s cold) with exact greedy parity.
- **Apple Silicon (M4 Max, opt-in `FIFI_Q36_METAL=1`)**: pointer-keyed shader
  caching cut CPU encode time 25x (11.46 ms to 0.46 ms/token), cut decode CPU
  power 82% (3.21 W to 0.58 W), flattened 4K decode ITL P50/P99 to
  12.92/13.00 ms (77.7 tok/s), and raised 4K prefill to 1,146 tok/s live
  (1,218 tok/s burst) with automatic 1,024-token chunks.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/charts/rtx3090-qwen36-speed-dark.svg">
    <img alt="Qwen3.6-35B-A3B RTX 3090 prefill and long-context decode performance" src="assets/charts/rtx3090-qwen36-speed-light.svg" width="880">
  </picture>
</p>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/charts/apple-silicon-metal-gains-dark.svg">
    <img alt="Apple Silicon M4 Max native Metal prefill progression and shader-cache decode gains" src="assets/charts/apple-silicon-metal-gains-light.svg" width="880">
  </picture>
</p>

See [benchmarks](doc/explanation/benchmarks.md) for the full 4-quantization
scorecard, NVMe prefix restore and GPU energy charts, and reference-engine
comparisons. See [current status](doc/explanation/status.md) for per-family
qualification and known limits.

## Configuration

fifi checks memory requirements before loading a model. Supported backends can
also reuse an exact token prefix across requests. See the
[configuration reference](doc/reference/configuration.md),
[example configurations](engine/config/README.md),
[memory planning](doc/explanation/memory.md), and
[conversation reuse](doc/explanation/prefix-reuse.md).

Use `enginesrv doctor`, `check`, and `config effective` to inspect a setup. See
[diagnostics](doc/how-to/diagnostics.md) for commands and troubleshooting.

## Documentation

The [HTTP API reference](doc/reference/http-api.md) describes supported request
fields. The [OpenAPI specification](api/openapi.yaml) describes the endpoints.
The [environment reference](doc/reference/environment.md) lists environment
variables.

See [benchmarks](doc/explanation/benchmarks.md) and
[current status](doc/explanation/status.md) for measured configurations and
results.

## Development

From `engine/`, run the portable checks with:

```sh
cargo fmt --check
cargo clippy --locked --all-targets -- -D warnings
cargo test --locked
```

These checks do not replace CUDA or Apple Silicon device qualification. Some
tests require external fixtures. Set `FIFI_TEST_REQUIRE_DATA=1` when missing
fixtures must be treated as failures.

For a bug report, include the model, checkpoint, backend, configuration, build
revision, and steps to reproduce it. A reviewed
[diagnostic bundle](doc/how-to/diagnostics.md) can help with startup failures.

## Source code

```sh
git clone https://github.com/zbrdc/fifi.git
```

The server executable name is `enginesrv`. The Rust crate name is
`inference-engine`.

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
