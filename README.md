<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/fifi-logo-dark.svg">
    <img alt="fifi" src="assets/fifi-logo.svg" width="224">
  </picture>
</p>

# fifi

fifi is a local LLM inference engine and HTTP model server written in Rust. It
runs supported checkpoints on Apple Silicon and on NVIDIA GPUs. It serves
OpenAI-style and Anthropic-style APIs with streaming, tool calls, Prometheus
`/metrics`, and an optional browser UI.

The endpoints are `/v1/chat/completions`, `/v1/completions`, `/v1/responses`,
and `/v1/messages`.

Read the [getting-started guide](doc/getting-started.md) to build `enginesrv`
and send a first request. fifi is distributed as source: there is no published
binary or install script yet, and the guide lists the prerequisites for each
backend, the exact build commands, and how to put `enginesrv` on your `PATH`. Then run `enginesrv serve --model <path or org/repo>`
to start a model without a configuration file. See
[Serve a model without a config file](doc/how-to/serve-a-model.md) and
[Connect a client](doc/how-to/clients.md).

## What fifi does

- **Long context on one card.** The default 8-bit KV cache holds 256K tokens of Qwen3.6-35B-A3B on a 24 GB GPU with `UD-IQ4_XS` weights. With `Q4_K_M` weights it holds 237,778 tokens, and a 16-bit cache holds 126,524.
- **Follow-up turns from saved state.** fifi saves the state of a conversation after each turn, in GPU memory, in host RAM, or on NVMe. The next turn restores that state instead of reading the prompt again. See [how conversation reuse works](doc/explanation/prefix-reuse.md).
- **Memory admission at startup.** fifi computes the memory a model needs before it loads weights. It refuses to start when the model does not fit, instead of swapping or failing later.
- **Reproducible replies.** Concurrent greedy requests return the same tokens as the same request sent alone.

The 8-bit KV cache, the Metal backend on an M4 Max and conversation reuse for Qwen3.6 on CUDA are on by default. Other conversation reuse is opt-in. Multi-GPU execution is experimental. [Current status](doc/explanation/status.md) lists the status of each capability: implemented, qualified, on by default or experimental.

## Models

fifi loads checkpoints from local disk. On `enginesrv serve` it can also
download a GGUF repository through the Hugging Face cache.

- **GGUF and safetensors** run on CUDA and on Apple Silicon Metal.
- **MLX packs** run on Apple Silicon.
- **NVFP4 safetensors** run for Nemotron 3.5 Super and Inkling 2 Mini.

Model guides cover [Qwen3.6](doc/how-to/qwen36.md), [Flint](doc/how-to/flint.md),
[Nemotron 3.5 Super](doc/how-to/nemotron.md),
[Inkling 2 Mini on Apple Silicon](doc/how-to/inkling.md),
[Inkling 2 Mini on CUDA or CPU](doc/how-to/inkling-loop.md), and
[single-GPU multi-model rotation](doc/how-to/single-gpu-residency.md). See the
[model reference](doc/reference/models.md) for all 12 families (including Bolt
E4B, Raon-1, Mellum 2.1, Flash-Next, and SenseNova-Loop) and
[current status](doc/explanation/status.md) for qualification states.

## Performance

The project measured these figures with `enginesrv` on 2 December 2026 and reported them then. The raw per-run records are not in this repository, so the figures are not independently verified from raw records. Run-to-run variance on these hosts is about 4%. Each row is one request at a time.

| System | Model | Prompt speed | Token speed | Largest context |
| --- | --- | ---: | ---: | ---: |
| RTX 3090 (24 GB) | Qwen3.6-35B-A3B `Q4_K_M` | 6,146 tokens/s at 4K | 171.0 tokens/s at 32K | 237,778 tokens |
| RTX 3090 (24 GB) | Raon-1-mini `Q4_K_M` | 4,857 tokens/s at 8K | 104.9 tokens/s at 8K | 262,144 tokens |
| Apple M4 Max (36 GB) | Qwen3.6-35B-A3B `Q4_K_M` | 1,308 tokens/s at 4K | 76.7 tokens/s at 4K | 262,144 tokens |

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/charts/rtx3090-qwen36-speed-dark.svg">
    <img alt="Prompt speed of fifi and llama.cpp at 4K, 32K and 128K. Token speed of fifi from 32K to 256K." src="assets/charts/rtx3090-qwen36-speed-light.svg" width="880">
  </picture>
</p>

fifi reads a 4K prompt 45% faster than llama.cpp on the same card and weights,
and a 32K prompt 21% faster. Each engine used its default KV cache format.

A second turn in a 32K conversation starts in 0.05–0.13 s when fifi holds the
state in RAM. It starts in 0.82 s when the state comes from NVMe. A cold prompt
takes 8.31 s.

See [benchmarks](doc/explanation/benchmarks.md) for the other models, the other
charts, and the method.

## Limits

- **Several requests at once.** fifi does not merge the matrix multiplications of concurrent requests. With eight 2,000-token prompts sent at once, llama.cpp generates 231 tokens per second in total and fifi generates 131. fifi starts each reply sooner: 1.64 s against 3.45 s.
- **Single turns on a Mac.** MLX-LM is faster on a single turn. It loads its own 4-bit weights in a Python process with no HTTP server. It reads a 4K prompt at 1,661 tokens per second against 1,308 for fifi, and it generates at 115.3 against 76.7. MLX-LM uses about 20 GiB of memory. fifi uses 1.88–6.43 GiB.
- **Apple Silicon.** fifi selects the native Metal backend by default on an M4 Max with at least 28 GiB of working memory. Smaller Macs use the MLX backend unless you set `FIFI_Q36_METAL=1`.
- **Models.** fifi supports 12 model families. It does not run arbitrary Hugging Face `AutoModel` code. See the [model reference](doc/reference/models.md) for what runs.
- **API.** `response_format` of `json_object` or `json_schema` and `tool_choice: "required"` return `400`. Nemotron 3.5 Super on CUDA accepts greedy decoding only. Multi-GPU execution is experimental.

## Configuration and diagnostics

fifi plans memory before it loads weights. It keeps conversation state in GPU
memory, in host RAM, or on local NVMe storage. See the
[configuration reference](doc/reference/configuration.md),
[example configurations](engine/config/README.md), and
[memory planning](doc/explanation/memory.md).

Use `enginesrv doctor`, `enginesrv check`, `enginesrv --check-config`, and
`enginesrv config effective` to inspect hardware and configuration state without
loading weights. See [diagnostics](doc/how-to/diagnostics.md).

## Documentation

- [HTTP API reference](doc/reference/http-api.md) and
  [OpenAPI specification](api/openapi.yaml)
- [Web UI guide](doc/how-to/web-ui.md)
- [Environment variables](doc/reference/environment.md)
- [Benchmarks](doc/explanation/benchmarks.md),
  and [next-token divergence vs llama.cpp](doc/explanation/kld-vs-llamacpp.md)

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
