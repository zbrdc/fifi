# Benchmarks

This page reports what `fifisrv` delivers on tested hardware. The project measured these figures on 2 December 2026 and reported them then. The raw per-run records are not in this repository. Thus no figure here is independently verified from raw records. Fourteen figures in eight rows of the earlier version of this page have no measurement record in the source repository. Those cells now read unverified and await a measurement. The measurement tables kept with the charts and benchmark scripts supply the rest, except eight figures that appear only in a document. Those eight appear in an earlier qualification report, a planning note, or the context limit recorded in `models.md`. Run-to-run variance on these hosts is about 4%, so treat smaller differences as noise.

This page groups its sections by capability: prompt reading and token generation, context capacity, state reuse across turns, concurrent requests, memory, and numerical quality. Each section names the model, the weights, the hardware and the conditions of its runs. Model switching has no published measurement on this page. See [Share one GPU across multiple models](../how-to/single-gpu-residency.md).

## At a glance

On one RTX 3090 (24 GB), `Qwen3.6-35B-A3B` with `Q4_K_M` weights and fifi's default 8-bit KV cache admits 237,778 tokens of context. At 4K it reads a prompt at 6,146 tokens per second. At 128K it reads a prompt at 2,960 tokens per second and generates at 137.3 tokens per second. A second turn in a 32K conversation starts in 0.82 s from NVMe and 0.13 s from RAM. For comparison, a cold read of the prompt takes 8.31 s. A 128K conversation restored after a full server restart starts in 1.31 s.

Eight 2,000-token prompts sent at once to `Qwen3.6-35B-A3B` on the same RTX 3090 deliver 131 tokens per second in total. Each request gets 18.4 tokens per second. The median wait for the first token is 1.64 s. Every reply matched the same request sent alone.

On an Apple M4 Max (36 GB), `Qwen3.6-35B-A3B` with `Q4_K_M` weights runs on fifi's native Metal backend. It reads a 4K prompt at 1,308 tokens per second, generates at 76.7 tokens per second, and uses 6.43 GiB of process memory. It reads a 250K prompt at 274 tokens per second.

## What the terms mean

- **Prompt speed** is the rate at which the engine reads a new prompt, in tokens per second. A higher number means a shorter wait for the first reply token.
- **Token speed** is the rate at which the engine generates reply tokens, in tokens per second.
- **Time to first token** is the wait between sending a request and receiving the first reply token.
- **Context length** is the number of tokens the engine holds at once. It is the prompt plus the reply.
- **Architectural limit** is the context length the checkpoint was trained for.
- **Configured limit** is the context length the engine's configuration or a switch allows.
- **Admitted capacity** is the largest context startup admission accepted for a card, a weight file and a cache format.
- **Populated execution** is a run that actually held that many tokens.
- **Independently qualified context** is a context length an independent qualification covers for that family and hardware.

Every figure comes from a request sent to `fifisrv` over HTTP.

Each section names the model, the weights, the hardware, the context length and the conditions of the run. Where the source of a run does not record a condition, the section says so.

The renderer generates each chart on this page from `scripts/charts/measurements.json`. Every number in a chart has a record there that points to the table and row of the source that reported it. The record and the `scripts/charts/README.md` chart process notes live in the source repository and are not included in this publication.

## Prompt reading and token generation on one RTX 3090 (24 GB)

This section measures `Qwen3.6-35B-A3B` with `Q4_K_M` weights on a 24 GB card. All the runs in this section used fifi's default 8-bit KV cache except those that a table marks otherwise. The recorded run held a 21 GiB lease of VRAM on the card.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="../../assets/charts/rtx3090-qwen36-speed-dark.svg">
    <img alt="Prompt speed of fifi from 4K to 128K. Token speed of fifi with 8-bit and 16-bit KV caches from 32K to 256K." src="../../assets/charts/rtx3090-qwen36-speed-light.svg" width="880">
  </picture>
</p>

### Prompt speed

| Prompt length | fifi (tokens/s) |
| --- | ---: |
| 4K | 6,146 |
| 32K | 5,054 |
| 128K | 2,960 |

With the 8-bit KV cache, fifi reads a 4K prompt at 6,146 tokens per second. It reads a 32K prompt at 5,054 tokens per second and a 128K prompt at 2,960 tokens per second. The smaller weight files in the context-capacity table below fit the configured 262,144-token limit. A card can then hold a long conversation without stretching the prompt across many requests. GPU energy figures from the same run are unverified.

### Token speed by context length

This run compares the two KV cache formats at four context lengths. Each row is a populated execution at that length. The source of the run does not record the weight quantization.

| Context length | 8-bit KV cache (tokens/s) | 16-bit KV cache (tokens/s) |
| ---: | ---: | ---: |
| 32K | 171.0 | 149.2 |
| 64K | 158.7 | 128.2 |
| 128K | 137.3 | 96.4 |
| 256K | 108.2 | out of memory |

The default 8-bit KV cache stores each token in half the memory of a 16-bit cache. That is why the 8-bit cache reaches 256K in this run. It also reads less memory for each generated token, so it is faster at every length. See [what the numbers cost in accuracy](#numerical-quality) for the quality change.

Startup admission with `Q4_K_M` weights stops at 237,778 tokens on the full card. Do not read the 256K row as a `Q4_K_M` figure.

With a short prompt of 2K to 4K tokens, fifi generates 155 to 168 tokens per second over HTTP.

## Context capacity on one 24 GB card

fifi computes the memory a model needs before it loads weights. The table below is `Qwen3.6-35B-A3B` on one RTX 3090 (24 GB) at three weight quantizations. It admits the largest context that fits and the admitted capacity. It refuses to start for a requested context that does not fit.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="../../assets/charts/rtx3090-context-per-card-dark.svg">
    <img alt="Largest context that three weight quantizations admit on a 24 GB RTX 3090. Each quantization has an 8-bit and a 16-bit KV cache." src="../../assets/charts/rtx3090-context-per-card-light.svg" width="880">
  </picture>
</p>

| Weights | Size on disk (GiB) | Largest context, 16-bit KV | Largest context, 8-bit KV | Free VRAM at the largest 8-bit context (MiB) | 32K perplexity |
| --- | ---: | ---: | ---: | ---: | ---: |
| `Q4_K_M` | 19.02 | 126,524 | 237,778 | 362 | unverified |
| `UD-IQ4_XS` | 16.51 | 258,390 | 262,144 | 2,698 | unverified |
| `UD-IQ3_XXS` | 12.30 | 262,144 | 262,144 | unverified | unverified |

- Pick `Q4_K_M` for the best quality.
- Pick `UD-IQ4_XS` for a card shared with a desktop display.
- Pick `UD-IQ3_XXS` for the most free memory for several sessions.
- Avoid `Q3_K_M` for now: it reads a 4K prompt at 1,739 tokens per second, and its 32K perplexity is unverified.

The configured limit for this model is 262,144 tokens. The two smaller weight files reach it with either cache.

On CUDA, an authorized spill tier lets the shared admission planner divide the context in whole positions across device memory, host RAM and local NVMe. The planner never splits a position between tiers. It refuses a plan whose spill remainder exceeds the authorized capacity rather than truncating it. See [how fifi plans memory](memory.md).

## State reuse across turns

A chat client sends the whole conversation again on every turn. fifi saves the state of the conversation after each turn. On the next turn it restores that state and reads only the new tokens. This table lists the wait for the first token of that next turn for `Qwen3.6-35B-A3B` with `Q4_K_M` weights on the RTX 3090. The source does not record the KV cache format.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="../../assets/charts/rtx3090-qwen36-followup-latency-dark.svg">
    <img alt="Seconds to the first token of a follow-up turn at 32K, 67K and 128K. The state comes from a cold prompt, from NVMe or from RAM." src="../../assets/charts/rtx3090-qwen36-followup-latency-light.svg" width="880">
  </picture>
</p>

| Conversation length | Cold prompt (s) | From NVMe (s) | From RAM (s) |
| ---: | ---: | ---: | ---: |
| 32K | 8.31 | 0.82 | 0.13 (lower bound unverified) |
| 67K | 20.31 | 1.36 | not measured |
| 128K | 47.20 | 1.31 | not measured |

The 32K and 67K rows read from NVMe after the operating system dropped the file from its cache. The 128K row reads from NVMe after a full server restart. Every restored turn produced the same tokens as a cold prompt.

Saved state contains the exact prompt tokens and model activations. Turn the disk cache off (`"kv_cache": {"enabled": false}` or `FIFI_KV_CACHE=0`) for prompts that must never touch persistent storage.

GPU energy for a 32K follow-up turn and for a cold prompt of the same length is unverified.

Raon-1-mini with `Q4_K_M` weights on the same card restores a 144K conversation from RAM in 0.57 s. The cold-prompt time for that length is unverified.

Restoring from NVMe is not always faster. On Inkling 2 Mini, a prompt of about 1.3K tokens takes 2.76 s to restore and 0.68 s to compute cold. The source does not record the hardware or the weights of this run. The engine compares the two costs and computes the prompt in place of a costlier restore.

In one coding session with `Q4_K_M` weights on the same card, fifi served 113 turns with 16 subagents. It returned no HTTP errors. The share of prompt tokens it reused is unverified.

## Concurrent requests

The test sends eight 2,000-token prompts to `Qwen3.6-35B-A3B` with `Q4_K_M` weights on one RTX 3090 (24 GB) at the same time. The source does not record the reply length.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="../../assets/charts/rtx3090-concurrent-requests-dark.svg">
    <img alt="Total and per-request token speed for fifi with eight requests at once. The chart also gives the median time to the first token." src="../../assets/charts/rtx3090-concurrent-requests-light.svg" width="880">
  </picture>
</p>

| Measure | fifi |
| --- | ---: |
| Total token speed (tokens/s) | 131 |
| Token speed per request (tokens/s) | 18.4 |
| Median time to first token (s) | 1.64 |

fifi serves the eight requests in one batch but does not merge their matrix multiplications. This keeps the wait for the first token short and the replies identical to a single request. The requests in one batch share one throughput. Thus a request gets more tokens per second with nothing else running. Cap concurrency with `max_seqs` and `slo` to leave capacity for a single fast reply.

All 16 replies matched the reply of the same request sent alone. That determinism matters for several agents or chats that share one card: the same request returns the same tokens by itself or beside others.

## Prompt reading, token generation and memory on an Apple M4 Max (36 GB)

On this Mac, fifi uses its native Metal backend. Its default selection is Metal for a working set of at least 28 GiB. Set `FIFI_Q36_METAL=0` to use the MLX backend instead.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="../../assets/charts/m4max-qwen36-speed-and-memory-dark.svg">
    <img alt="Prompt speed, token speed, and process memory of fifi Metal on an Apple M4 Max" src="../../assets/charts/m4max-qwen36-speed-and-memory-light.svg" width="880">
  </picture>
</p>

| Measure | fifi, Metal, `Q4_K_M` |
| --- | ---: |
| Prompt speed, 4K (tokens/s) | 1,308 |
| Prompt speed, 32K (tokens/s) | 953 |
| Token speed, 4K (tokens/s) | 76.7 |
| Token speed, 32K (tokens/s) | 65.2 |
| Process memory (GiB) | 6.43 (lower figures unverified) |

fifi serves over HTTP and maps `Q4_K_M` weights from disk, so process memory is 6.43 GiB in the recorded run. Lower figures from other runs are not verified. That leaves room for other applications and for longer contexts. The Metal backend reads a 32K prompt at 953 tokens per second and generates at 65.2 tokens per second with 32K tokens in context.

fifi reads a 250K prompt at 274 tokens per second. Its generation speed at that length is unverified. The fifi MLX backend, with 4-bit MLX weights, generates at 16.7 tokens per second at that length. A 32K follow-up turn starts in 1.10 s.

## Conditions across other models

| Model | System | Weights | Prompt speed (tokens/s) | Token speed (tokens/s) | Context (tokens) | Basis |
| --- | --- | --- | ---: | ---: | ---: | --- |
| Raon-1-mini (28B) | RTX 3090 (24 GB) | `Q4_K_M` | unverified at 8K | 104.9 at 8K | 262,144 | configured limit |
| Nemotron Bolt E4B | RTX 3090 (24 GB) | `Q4_K_M` | unverified at 4K | unverified at 4K | 65,536 | auto-sized, typical on 24 GB (not a measured run) |
| Inkling 2 Mini | RTX 3090 (24 GB) | GGUF, quantization not recorded | unverified at 32K | unverified | not recorded | not recorded |
| Qwen3.8 Flash-Next (80B) | RTX 3090 (24 GB) | Experimental CUDA pack (EXL3 3.05 bpw) | 66–72 at 4K | 23–29 | 262,144 | configured limit |
| Inkling 2 Mini | M4 Max (36 GB) | safetensors | about 255 at 2K | 31.1 at 2K | 262,144 | independently qualified context |
| Mellum 2.1 | M4 Max (36 GB) | `Q8_0` | unverified at 4K | 106.2 at 4K (upper bound unverified) | 32,768 | independently qualified context |
| Flint | M4 Max (36 GB) | MLX `int4` | unverified at 4K | unverified at 4K | 32,768 | configured limit |

The basis column says what each context figure is. A configured limit is what the engine's configuration allows. An independently qualified context is one an independent qualification covers. Admitted capacity is what startup admission accepted. None of them is a measured inference result. The Nemotron Bolt figure is the value `models.md` records as typical on a 24 GB card with an auto-sized context. It is not a measured inference result. The source states the KV cache format for two rows: 8-bit for Raon-1-mini and 16-bit for Inkling 2 Mini on the M4 Max.

A range is the spread across the runs in the source. The source does not record what differs between them.

Qwen3.8 Flash-Next has 80B parameters, so its weights do not fit in 24 GB of VRAM. The engine streams the expert weights from host RAM, which limits both speeds. Its VRAM requirement is unverified.

## Numerical quality

The source reports that the 8-bit KV cache changes the output of the model slightly. The perplexity figures behind that statement are unverified. At 256K the 16-bit cache does not fit, so there is no 16-bit figure.

A retrieval test in the same run places 8 facts in the prompt and asks for all 8. It passed 8 of 8 at every length from 32K to 256K with the 8-bit cache.

For your own checks, fifi exposes `POST /v1/score` to return raw model probabilities, per-token log-probabilities, entropy and bits per byte for a prompt and continuation. See the [HTTP API reference](../reference/http-api.md#scoring).

## How to reproduce

These scripts live under `scripts/` in the source repository and are not included in this publication:

- `scripts/bench_long_context.py` measures one cold request at a chosen prompt length.
- `scripts/bench_prefix_returns.py` measures a cold conversation, a repeat, a competing conversation, and a return to the first.
- `scripts/bench_mixed_load.py` measures two overlapping chat clients.
