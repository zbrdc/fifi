# Benchmarks

These numbers show what fifi does on tested hardware.
Each comparison states its measurement date, revision, workload, and hardware.
Day-to-day noise is about 4%, so smaller differences are not meaningful.

"Prefill" is the server's prefill interval or cold prompt throughput (`prompt_tokens / prefill_s`).
"Decode" is its tokens-per-second counter.
Where a reference engine reports differently (`llama.cpp` prompt-eval / cold TTFT or `MLX-LM` in-process counters), the table states the column definition.

## Qwen3.6-35B-A3B, GGUF Q4_K_M, on an RTX 3090 (24 GB)

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="../../assets/charts/rtx3090-qwen36-speed-dark.svg">
    <img alt="Qwen3.6-35B-A3B RTX 3090 prefill and long-context decode performance" src="../../assets/charts/rtx3090-qwen36-speed-light.svg" width="880">
  </picture>
</p>

### Cold prefill and decode gains (20 Nov to 29 Nov 2026)

On CUDA, Qwen3.6-35B-A3B now defaults to the shared `LoopStep` path with `Int8G32` Q8 KV cache (`0953c0121`) and Ampere INT8 Tensor Core codebook prefill (`a4fdf3076`).
The table below compares the 29 Nov shared `LoopStep` scorecard (`8b2340333`, cold prefill, greedy) against the 28 Nov `llama.cpp` head-to-head (`llama-server` 1.1.0-dev build 12768, commit `55b2238be`, CUDA, cold TTFT rate over 2 passes) and the 20 Nov `fifi` baseline on the same RTX 3090 and GGUF.

| Prompt size | llama.cpp (28 Nov, cold TTFT rate) | fifi 20 Nov (tuned Q8 KV) | fifi 29 Nov (LoopStep F16 KV) | fifi 29 Nov (LoopStep Q8 KV, default) |
| ---: | ---: | ---: | ---: | ---: |
| 4K prefill (tok/s) | 4,226 | 4,248 | 6,213 | **6,146** (+45% vs 20 Nov) |
| 32K prefill (tok/s) | 4,184 | 3,528 | 5,164 | **5,054** (+43% vs 20 Nov) |
| 128K prefill (tok/s) | N/A | 2,330 | N/A (max 126.5K ctx) | **2,960** (+27% vs 20 Nov) |
| 4K decode (tok/s) | 143.0 (20 Nov) / 146.1 (28 Nov, 2K) | 161.1 | 169.5 | **168.2** (172.1 steady-state) |
| 32K decode (tok/s) | 125.4 (20 Nov) | 131.8 | 138.7 | **154.9** (+17.5% vs 20 Nov) |

In the 28 Nov head-to-head on a 21,248 MiB lease, `fifi` admitted 131,072 tokens at startup (at the search upper bound) vs 64,512 tokens for `llama.cpp` (`f16` default KV).
For multi-stream concurrency at 2,000-token prompts (28 Nov head-to-head, `eae0aa7ae`), `fifi` held lower single-stream wall time (1.95–2.05 s vs 2.24–2.29 s) and bit-identical outputs across 1 to 8 streams (16/16 exact solo matches vs 0/16 on batched `llama.cpp`), while `llama.cpp` achieved higher aggregate throughput at 4–8 streams (177–231 tok/s vs 129–131 tok/s).

### Long-context decode scaling: F16 KV vs default Int8G32 Q8 KV (29 Nov 2026)

Same-harness exact-tip evaluation on an RTX 3090 (24 GB) across 32K to 256K context shows `Int8G32` Q8 KV outperforming F16 KV at every depth while fitting 256K context on a single card with negligible language-modeling loss:

| Context | F16 KV decode (tok/s) | Q8 KV decode (tok/s) | Q8 vs F16 decode | Q8 ITL P50 / P99 (ms) | Q8 VRAM (MiB) | PPL (F16 / Q8) | Needle |
| ---: | ---: | ---: | ---: | --- | ---: | --- | --- |
| 32,768 | 149.24 | **170.95** | +14.5% | 5.81 / 6.50 | 21,363 | 4.516 / 4.526 | PASS |
| 65,536 | 128.16 | **158.71** | +23.8% | 6.27 / 6.94 | 21,723 | 2.551 / 2.553 | PASS |
| 131,072 | 96.36 | **137.34** | +42.5% | 7.26 / 7.77 | 22,403 | 1.662 / 1.669 | PASS |
| 262,144 | OOM (>24 GB) | **108.17** | fits 256K | 9.24 / 9.51 | 23,763 | — / 1.001 | PASS |

### Single-card 4-quantization scorecard on RTX 3090 (29 Nov 2026)

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="../../assets/charts/rtx3090-quant-context-matrix-dark.svg">
    <img alt="RTX 3090 single-card scorecard across four Qwen3.6-35B-A3B quantizations" src="../../assets/charts/rtx3090-quant-context-matrix-light.svg" width="880">
  </picture>
</p>

Measured through `enginesrv` on shared `LoopStep` (`8b2340333`, `Int8G32` Q8 KV, cold prefill, greedy).
Perplexity is scored over 12 frozen 32K windows (9,216 tokens).
Multi-needle retrieval tests 8 needles per depth (4 identifiers at 10%, 50%, 75%, 90% depth x 2 trials).

| Quant | Weights (GiB) | Max ctx (F16 / Q8 KV) | Q8 VRAM headroom (MiB) | Prefill 4K / 32K / 128K / 256K (tok/s) | Decode 4K / 32K (tok/s) | ITL P50 / P99 @4K (ms) | 32K PPL (delta) | Needles |
| --- | ---: | --- | ---: | --- | --- | --- | --- | --- |
| `Q4_K_M` | 19.02 | 126,524 / 237,778 | 362 | 6,146 / 5,054 / 2,960 / N/A | 168.2 / 154.9 | 5.9 / 7.0 | 4.493 (ref) | 8/8 at 4K–128K |
| `UD-IQ4_XS` | 16.51 | 258,390 / 262,144 | 2,698 | 3,008 / 2,864 / 2,060 / 1,494 | 152.6 / 140.5 | 6.5 / 7.1 | 4.665 (+0.172) | 8/8 at 4K–256K |
| `Q3_K_M` | 15.61 | 262,144 / 262,144 | 3,097 | 1,739 / 1,730 / 1,383 / 1,106 | 131.2 / 111.0 | 7.6 / 8.3 | 4.752 (+0.259) | 8/8 at 4K–256K |
| `UD-IQ3_XXS` | 12.30 | 262,144 / 262,144 | 7,095 | 2,943 / 2,754 / 1,971 / 1,369 | 156.6 / 143.3 | 6.3 / 7.0 | 4.782 (+0.289) | 8/8 at 4K–256K |

`Q4_K_M` remains the default qualified checkpoint.
See [next-token divergence vs llama.cpp](kld-vs-llamacpp.md) for the KL/NLL parity report.

### Historical same-window pair (20 Nov 2026 baseline)

For reference, the earlier 20 Nov same-window pair (default fp16 KV, context 32,768 vs `llama-server` 0.4.0-dev commit `acecd5603`, three fresh boots, greedy, 256 generated tokens):

| Prompt tokens | fifi prefill ms | llama.cpp prefill ms | fifi decode tok/s | llama.cpp decode tok/s |
| ---: | --- | --- | --- | --- |
| 510 | 144.5 / 145.4 / 146.1 | 245.10 / 241.71 / 238.07 | 164.71 / 164.95 / 165.28 | 145.73 / 143.55 / 145.51 |
| 4,010 | 687.3 / 688.2 / 691.6 | 1,381.32 / 1,414.53 / 1,390.14 | 159.32 / 159.51 / 160.10 | 141.04 / 143.26 / 142.95 |
| 32,010 | 7,585.7 / 7,632.2 / 7,636.0 | 11,859.71 / 12,114.23 / 12,186.57 | 130.54 / 133.55 / 134.07 | 129.24 / 125.06 / 125.35 |

## Apple Silicon: Native Metal backend gains and MLX comparison

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="../../assets/charts/apple-silicon-metal-gains-dark.svg">
    <img alt="Apple Silicon M4 Max native Metal prefill progression and shader-cache decode gains" src="../../assets/charts/apple-silicon-metal-gains-light.svg" width="880">
  </picture>
</p>

### Opt-in native Metal serving on M4 Max (29 Nov 2026)

On Apple Silicon, `fifi` now includes an opt-in native Metal GGUF backend (`FIFI_Q36_METAL=1`, default-off while qualification continues).
Recent kernel and runtime work (`18c6c0ae3`, `44950794d`, `5de6a87c8`, `1f6d70795`) added flat LPT grouped MoE dispatch, 256-thread FP32 64x64 dense MMA kernels, pointer-keyed shader caching, and automatic 1,024-token prefill chunks.

Measured on M4 Max live HTTP serving (`Qwen3.6-35B-A3B-Q4_K_M`, 4K prompt):

| Metric | Before optimization | After (29 Nov, `1f6d70795`) | Change |
| --- | ---: | ---: | ---: |
| 4K prefill throughput (live / burst) | 887 tok/s (c=256) | **1,146 / 1,218 tok/s** (auto c=1024) | +29% / +37% |
| 4K prefill energy (c=1024 vs c=512) | 40.42 mJ/tok | **39.44 mJ/tok** | -2.4% |
| CPU encode time per decode token | 11.46 ms | **0.46 ms** | **25x faster** |
| 4K decode throughput (c=1024) | 71.6 tok/s | **77.7 tok/s** (77.8 @ c=512) | +8.5% |
| 4K decode ITL P50 / P95 / P99 (c=1024) | 13.09 / 18.49 / 19.79 ms | **12.92 / 12.99 / 13.00 ms** | -34% P99 |
| Decode CPU power (utilization) | 3.21 W (76.4%) | **0.58 W (13.5%)** | -82% CPU W |
| Greedy parity | — | 192/192 Qwen3.6, 128/128 Mellum 2.1 | exact match |

On the same M4 Max host, `fifi` MLX 4-bit measured 1,174 tok/s 4K prefill and 79.9 tok/s 4K decode (29 Nov), while Mellum 2.1 on native Metal measured 110.6 tok/s decode with ITL P50/P95/P99 of 9.05/9.12/9.13 ms.

### MLX 4-bit vs MLX-LM on Apple Silicon (36 GB, 20 Nov 2026)

`fifi` ran the shipped 36 GB config (`engine/config/qwen36-mac-studio-36gb.json`) with paths swapped.
`MLX-LM` 0.32.2 ran the same weights and prompts in-process (no HTTP server), greedy sampling, 256 generated tokens.
At 526 / 4,022 / 32,028 prompt tokens:

| Metric | fifi MLX (server) | MLX-LM (in-process) |
| --- | --- | --- |
| Prefill tok/s | 1,098 / 1,246 / 928 | 1,449 / 1,661 / 1,221 |
| Decode tok/s | 86.9 / 78.8 / 66.8 | 117.0 / 115.3 / 95.4 |

`MLX-LM` remained 24% to 32% faster in prefill and 26% to 30% faster in decode on that 20 Nov pair.
Caveat: `MLX-LM` ran in-process without HTTP framing or server scheduling.

## NVMe prefix persistence and GPU energy efficiency (RTX 3090, 29 Nov 2026)

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="../../assets/charts/prefix-reuse-and-energy-dark.svg">
    <img alt="RTX 3090 NVMe prefix restore speedup and steady-state decode energy efficiency" src="../../assets/charts/prefix-reuse-and-energy-light.svg" width="880">
  </picture>
</p>

### Cold prefill vs NVMe cold-restart prefix restore

The pooled shared `LoopStep` disk tier is qualified and enabled by default for disk-on Qwen3.6 CUDA configurations (`eb753b2b8`), with asynchronous off-thread NVMe reads and copy-stream H2D promotion (`b188fa2d0`).
Every restore case below verified exact greedy output parity against a cold prefill:

| Prompt size | Condition | Cold TTFT / wall | NVMe restore TTFT | Disk read | Speedup |
| ---: | --- | ---: | ---: | ---: | ---: |
| 33,235 tokens | OS page cache evicted (`b188fa2d0`) | 8.31 s | **0.82 s** | 181 ms (427 MB) | 10.1x |
| 66,758 tokens | OS page cache evicted (`b188fa2d0`) | 20.31 s | **1.36 s** | 336 ms (792 MB) | 14.9x |
| 128K tokens | Restart reuse (`eb753b2b8`, 2.1 GB peak RSS) | 47.20 s | **1.31 s** | verified slab | 36.0x |

In a 100-turn + 16-subagent coding session qualification (29 Nov, RTX 3090, `1038e7bc7`), `fifi` completed 113 turns (plus 3 clean cancellations) with 0 HTTP errors, **95.9% prefix reuse** (950,584 reused of 991,118 prompt tokens), and **18.6 GiB cumulative VRAM reclaimed** via idle-session parking and semantic GDN anchors (38,912 peak live KV cells vs 65,536 fixed).

### Steady-state serving power and energy efficiency (325 W cap, RTX 3090)

Measured on 29 Nov 2026 with `nvidia-smi` hardware energy counters across Qwen3.6-35B-A3B (`Int8G32` Q8 KV) and Bolt E4B:

| Model and quant | Weights (GiB) | Admitted ctx | 4K prefill (tok/s / mJ/tok) | 4K decode (tok/s / tok/J) | 32K decode (tok/s / tok/J) | ITL P99 @4K (ms) |
| --- | ---: | ---: | --- | --- | --- | ---: |
| Qwen3.6 `Q4_K_M` | 19.02 | 214,576 | 5,735 / 43.9 | **172.1 / 0.557** | 148.8 / 0.462 | 7.57 |
| Qwen3.6 `UD-IQ3_XXS` | 12.30 | 262,144 | 3,685 / 71.1 | 165.8 / 0.515 | 151.9 / 0.470 | 8.05 |
| Qwen3.6 `UD-IQ4_XS` | 16.51 | 262,144 | 3,895 / 67.9 | 149.1 / 0.471 | 137.2 / 0.426 | 9.05 |
| Bolt E4B `Q4_K_pure` | 3.94 | 65,536 | 2,761 / 97.7 | 89.4 / 0.278 | 43.4 / 0.135 | 13.94 |
| Bolt E4B `Q4_K_M` | 4.91 | 65,536 | 2,455 / 111.7 | 85.1 / 0.264 | 42.9 / 0.133 | 15.10 |
| Bolt E4B `Q8_0` | 7.40 | 65,536 | 2,696 / 97.3 | 73.8 / 0.229 | 40.1 / 0.126 | 14.52 |

Mixed-quant Tensor Core prefill (`f38b6aaf6`, landed after the sweep above) subsequently lifted Bolt E4B `Q4_K_M` prefill by +13.4% at 4K (2,441 to 2,767 tok/s, -11.3% mJ/tok) and +10.7% at 32K (2,231 to 2,469 tok/s).

## Other model families (28–29 Nov 2026)

- **SenseNova-Loop-9B (RTX 3090, opt-in CUDA)**: GQA group=4 `Int8G32` Tensor Core prefill (`0953c0121`) recovered cold 8K prefill from 45.6 s scalar fallback to 4.68 s (~2,115 tok/s) with 0 ULP parity against staged F16. At 4K context (`eae0aa7ae`, 28 Nov), `fifi` decoded at 60–64 tok/s (`llama.cpp` failed to load the GGUF).
- **Raon-1-mini-preview (RTX 3090, experimental)**: In the 28 Nov head-to-head (`eae0aa7ae`, `Q4_K_M`), `fifi` passed 7/7 factual probes and matched solo outputs across 1–8 streams, while trailing `llama.cpp` on cold 4K TTFT (3.68 s vs 1.39 s) and 1-stream decode (85 vs 99 tok/s). Unified versioned disk prefix persistence landed on 29 Nov (`97f04360a`).
- **Inkling 2 Mini (RTX 3090, CUDA)**: Device-resident prefill convolution slabs and deferred chunk sync (`1eb574b4f`, default-on) reduced warm 8K `cudaStreamSynchronize` calls from 1,261 to 10 (-99.2%) and increased GPU busy utilization from 84.1% to 96.4% (+12.3 pp) with 100% bitwise parity.

Flint on Apple Silicon and Qwen3.6 on AGX Xavier have no same-window reference engine pair.
See [Current status](status.md) for their prefill, decode, memory-cap, and thermal-guard measurements.
