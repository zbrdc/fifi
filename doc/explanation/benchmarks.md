# Benchmarks

This page reports what `enginesrv` delivers on tested hardware. The project measured these figures on 2 December 2026 and reported them then. The raw per-run records are not in this repository, so no figure here is independently verified from raw records. Run-to-run variance on these hosts is about 4%, so treat smaller differences as noise.

## What the terms mean

- **Prompt speed** is the rate at which the engine reads a new prompt, in tokens per second. A higher number means a shorter wait for the first reply token.
- **Token speed** is the rate at which the engine generates reply tokens, in tokens per second.
- **Time to first token** is the wait between sending a request and receiving the first reply token.
- **Context length** is the number of tokens the engine holds at once. It is the prompt plus the reply.

Every figure comes from a request sent to `enginesrv` over HTTP, unless a table says otherwise. The MLX-LM figures come from a Python process with no HTTP server.

Each section names the model, the weights, the hardware, the context length and the conditions of the run. Where the source of a run does not record a condition, the section says so.

The renderer generates each chart on this page from `scripts/charts/measurements.json`. Every number in a chart has a record there that points to the table and row of the source that reported it. The [chart process](../../scripts/charts/README.md) describes how to add a measurement and how to render.

## One RTX 3090 (24 GB): Qwen3.6-35B-A3B

`Qwen3.6-35B-A3B` with `Q4_K_M` weights is the main model for a 24 GB card. The reference engine is `llama.cpp` build 12768 on the same card with the same weights. fifi used its default 8-bit KV cache and llama.cpp its default 16-bit KV cache. The head-to-head run held a 21 GiB lease of VRAM on the card.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="../../assets/charts/rtx3090-qwen36-speed-dark.svg">
    <img alt="Prompt speed of fifi and llama.cpp at 4K, 32K and 128K. Token speed of fifi from 32K to 256K." src="../../assets/charts/rtx3090-qwen36-speed-light.svg" width="880">
  </picture>
</p>

### Prompt speed

| Prompt length | fifi (tokens/s) | llama.cpp (tokens/s) |
| --- | ---: | ---: |
| 4K | 6,146 | 4,226 |
| 32K | 5,054 | 4,184 |
| 128K | 2,960 | out of memory |

fifi reads a 4K prompt 45% faster than llama.cpp and a 32K prompt 21% faster. At 128K, llama.cpp cannot hold the context with its default 16-bit KV cache, so it has no figure. For a 32K prompt, fifi used 34% less GPU energy than llama.cpp: 2,092 J against 3,157 J.

### Token speed by context length

This run compares the two KV cache formats at four context lengths. The source of the run does not record the weight quantization.

| Context length | 8-bit KV cache (tokens/s) | 16-bit KV cache (tokens/s) |
| ---: | ---: | ---: |
| 32K | 171.0 | 149.2 |
| 64K | 158.7 | 128.2 |
| 128K | 137.3 | 96.4 |
| 256K | 108.2 | out of memory |

The default 8-bit KV cache stores each token in half the memory of a 16-bit cache. That is why the 8-bit cache reaches 256K in this run. It also reads less memory for each generated token, so it is faster at every length. See [what the numbers cost in accuracy](#what-the-numbers-cost-in-accuracy) for the quality change.

Startup admission with `Q4_K_M` weights stops at 237,778 tokens on the full card. Do not read the 256K row as a `Q4_K_M` figure.

With a short prompt of 2K to 4K tokens, fifi generates 155 to 168 tokens per second over HTTP. llama.cpp generates about 167 tokens per second in the same comparison. The two engines are within about 7% at short lengths.

## How much context fits on one 24 GB card

fifi computes the memory a model needs before it loads weights. It admits the largest context that fits and refuses to start when the requested context does not fit.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="../../assets/charts/rtx3090-context-per-card-dark.svg">
    <img alt="Largest context that three weight quantizations admit on a 24 GB RTX 3090. Each quantization has an 8-bit and a 16-bit KV cache." src="../../assets/charts/rtx3090-context-per-card-light.svg" width="880">
  </picture>
</p>

| Weights | Size on disk (GiB) | Largest context, 16-bit KV | Largest context, 8-bit KV | Free VRAM at the largest 8-bit context (MiB) | 32K perplexity |
| --- | ---: | ---: | ---: | ---: | ---: |
| `Q4_K_M` | 19.02 | 126,524 | 237,778 | 362 | 4.493 |
| `UD-IQ4_XS` | 16.51 | 258,390 | 262,144 | 2,698 | 4.665 |
| `UD-IQ3_XXS` | 12.30 | 262,144 | 262,144 | 7,095 | 4.782 |

- Pick `Q4_K_M` for the best quality.
- Pick `UD-IQ4_XS` when a desktop display shares the card.
- Pick `UD-IQ3_XXS` when you want the most free memory for several sessions.
- Avoid `Q3_K_M`. It reads a 4K prompt at 1,739 tokens per second, slower than `UD-IQ3_XXS`, and its 32K perplexity is 4.752.

The ceiling for this model is 262,144 tokens. The two smaller weight files reach it with either cache.

## A follow-up turn in a long conversation

A chat client sends the whole conversation again on every turn. fifi saves the state of the conversation after each turn. On the next turn it restores that state and reads only the new tokens. The table lists the wait for the first token of that next turn. The runs use `Q4_K_M` weights on the RTX 3090. The source does not record the KV cache format.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="../../assets/charts/rtx3090-qwen36-followup-latency-dark.svg">
    <img alt="Seconds to the first token of a follow-up turn at 32K, 67K and 128K. The state comes from a cold prompt, from NVMe or from RAM." src="../../assets/charts/rtx3090-qwen36-followup-latency-light.svg" width="880">
  </picture>
</p>

| Conversation length | Cold prompt (s) | From NVMe (s) | From RAM (s) | llama.cpp prompt cache (s) |
| ---: | ---: | ---: | ---: | ---: |
| 32K | 8.31 | 0.82 | 0.05–0.13 | 3.95 |
| 67K | 20.31 | 1.36 | not measured | not measured |
| 128K | 47.20 | 1.31 | not measured | not measured |

The 32K and 67K rows read from NVMe after the operating system dropped the file from its cache. The 128K row reads from NVMe after a full server restart. Every restored turn produced the same tokens as a cold prompt.

A 32K follow-up turn used 118.8 J of GPU energy. A cold prompt of the same length used 2,621.8 J.

Raon-1-mini with `Q4_K_M` weights on the same card restores a 144K conversation from RAM in 0.57 s. A cold prompt of that length takes 67.31 s.

Restoring from NVMe is not always faster. On Inkling 2 Mini, a prompt of about 1.3K tokens takes 2.76 s to restore and 0.68 s to compute cold. The source does not record the hardware or the weights of this run. The engine compares the two costs and computes the prompt when that is faster.

In one coding session with `Q4_K_M` weights on the same card, fifi served 113 turns with 16 subagents. It reused 95.9% of the prompt tokens and returned no HTTP errors.

## Eight requests at once

The test sends eight 2,000-token prompts at the same time. The source does not record the reply length or the llama.cpp server settings.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="../../assets/charts/rtx3090-concurrent-requests-dark.svg">
    <img alt="Total and per-request token speed for fifi and llama.cpp with eight requests at once. The chart also gives the median time to the first token." src="../../assets/charts/rtx3090-concurrent-requests-light.svg" width="880">
  </picture>
</p>

| Measure | fifi | llama.cpp |
| --- | ---: | ---: |
| Total token speed (tokens/s) | 131 | 231 |
| Token speed per request (tokens/s) | 18.4 | 47.6 |
| Median time to first token (s) | 1.64 | 3.45 |

fifi serves the eight requests in one batch but does not merge their matrix multiplications. This keeps the wait for the first token short and the replies identical to a single request. It also lowers total throughput. llama.cpp generates 1.76 times more tokens per second in total and waits 2.1 times longer for the first token.

All 16 fifi replies matched the reply of the same request sent alone. None of the 16 llama.cpp replies matched.

## Apple M4 Max (36 GB): fifi and MLX-LM

On this Mac, fifi uses its native Metal backend. It selects Metal by default when the working set is at least 28 GiB. Set `FIFI_Q36_METAL=0` to use the MLX backend instead.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="../../assets/charts/m4max-qwen36-speed-and-memory-dark.svg">
    <img alt="Prompt speed, token speed, and process memory of fifi Metal and MLX-LM on an Apple M4 Max" src="../../assets/charts/m4max-qwen36-speed-and-memory-light.svg" width="880">
  </picture>
</p>

| Measure | fifi, Metal, `Q4_K_M` | MLX-LM 0.32.2, in-process, 4-bit |
| --- | ---: | ---: |
| Prompt speed, 4K (tokens/s) | 1,308 | 1,661 |
| Prompt speed, 32K (tokens/s) | 953 | 1,221 |
| Token speed, 4K (tokens/s) | 76.7 | 115.3 |
| Token speed, 32K (tokens/s) | 65.2 | 95.4 |
| Process memory (GiB) | 1.88–6.43 | about 20 |

MLX-LM is faster on a single turn. It runs inside a Python process with no HTTP server, and it reads its own 4-bit weights. fifi serves over HTTP and maps `Q4_K_M` weights from disk, so it uses far less memory: 1.88–6.43 GiB across these runs against about 20 GiB. That leaves room for other applications and for longer contexts.

fifi reads a 250K prompt at 274 tokens per second and generates at 23.6 tokens per second. The fifi MLX backend, with 4-bit MLX weights, generates at 16.7 tokens per second at that length. A 32K follow-up turn starts in 1.10 s.

## Other models

| Model | System | Weights | Prompt speed (tokens/s) | Token speed (tokens/s) | Largest context (tokens) |
| --- | --- | --- | ---: | ---: | ---: |
| Raon-1-mini (28B) | RTX 3090 (24 GB) | `Q4_K_M` | 4,857 at 8K | 104.9 at 8K | 262,144 |
| Nemotron Bolt E4B | RTX 3090 (24 GB) | `Q4_K_M` | 2,767 at 4K | 85.1 at 4K | 65,536 |
| Inkling 2 Mini | RTX 3090 (24 GB) | GGUF, quantization not recorded | 2,683 at 32K | 65.7–87.5 | not recorded |
| Qwen3.8 Flash-Next (80B) | RTX 3090 (24 GB) | EXL3 3.05 bpw | 66–72 at 4K | 23–29 | 262,144 |
| Inkling 2 Mini | M4 Max (36 GB) | safetensors | about 255 at 2K | 31.1 at 2K | 262,144 |
| Mellum 2.1 | M4 Max (36 GB) | `Q8_0` | 1,693 at 4K | 106.2–114.8 at 4K | 32,768 |
| Flint | M4 Max (36 GB) | MLX `int4` | 1,366 at 4K | 48.5 at 4K | 32,768 |

Largest context is what startup admission accepted. The source states the KV cache format for two rows: 8-bit for Raon-1-mini and 16-bit for Inkling 2 Mini on the M4 Max.

A range is the spread across the runs in the source. The source does not record what differs between them.

Qwen3.8 Flash-Next has 80B parameters, so its weights do not fit in 24 GB of VRAM. The engine streams the expert weights from host RAM, which limits both speeds. It needs at least 14.18 GiB of VRAM.

## What the numbers cost in accuracy

The 8-bit KV cache changes the output of the model slightly. In the long-context decode run, perplexity at 32K is 4.526 with the 8-bit cache and 4.516 with the 16-bit cache. The gap between the two caches is 0.010 at 32K, 0.002 at 64K and 0.007 at 128K. At 256K the 16-bit cache does not fit, so there is no 16-bit figure.

A retrieval test in the same run places 8 facts in the prompt and asks for all 8. It passed 8 of 8 at every length from 32K to 256K with the 8-bit cache.

For next-token agreement with llama.cpp on the same weights, see [fifi and llama.cpp next-token divergence](kld-vs-llamacpp.md).

## How to reproduce

- [`scripts/head_to_head`](../../scripts/head_to_head/README.md) runs fifi, llama.cpp, and mistral.rs side by side on one card. It writes a record for every measurement.
- [`scripts/bench_long_context.py`](../../scripts/bench_long_context.py) measures one cold request at a chosen prompt length.
- [`scripts/bench_prefix_returns.py`](../../scripts/bench_prefix_returns.py) measures a cold conversation, a repeat, a competing conversation, and a return to the first.
- [`scripts/bench_mixed_load.py`](../../scripts/bench_mixed_load.py) measures two overlapping chat clients.
