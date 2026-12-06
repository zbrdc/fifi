# Benchmarks

These measurements characterize what `enginesrv` delivers on tested hardware as of 2 December 2026, including where `fifi` leads reference engines and where it trails.
Run-to-run variance on these hosts is roughly 4%; smaller deltas are within noise.

Unless a column states otherwise, "Prefill" is cold server prompt throughput (`prompt_tokens / prefill_s` over HTTP) and "Decode" is steady-state token generation throughput (`tok/s`). Where a reference engine measures differently (`llama.cpp` cold TTFT rate or `MLX-LM` in-process Python execution without HTTP framing), the table notes the difference.

## Summary: where fifi leads and where it trails

| Workload | fifi | Reference engine | Why |
| --- | --- | --- | --- |
| **256K single-card context (RTX 3090, 24 GB)** | **Qwen3.6 256K @ 108.2 tok/s**; **Raon-1 256K @ 73 tok/s** | `llama.cpp` F16 KV capped at 64K on same 21 GiB lease; F16 KV OOMs >128K | Default `Int8G32` Q8 KV (`<= +0.011` PPL delta) + unabsorbed MLA / DeltaNet constant-size state |
| **Cold hybrid-MoE prefill (RTX 3090)** | **6,146 tok/s @ 4K**, **5,054 tok/s @ 32K**, **2,960 tok/s @ 128K** | `llama.cpp`: 4,226 tok/s @ 4K, 4,184 tok/s @ 32K (`-34%` 32K GPU energy on `fifi`) | In-house Ampere INT8 Tensor Core `gemm_q` + quantized Q8 FlashAttention-2 + chunk-parallel DeltaNet scan |
| **Multi-turn & restart TTFT (32K–144K)** | **0.08 s** warm RAM / **0.82 s** cold-NVMe @ 32K; **1.31 s** NVMe @ 128K; **0.57 s** Raon-1 @ 144K | `llama.cpp` warm Turn 2: **3.95 s** @ 32K (`49x` slower than `fifi` warm RAM) | Snapshots recurrent DeltaNet / conv / SWA / MLA state alongside KV, with async NVMe DMA promotion |
| **Looped MoE on Apple Silicon (M4 Max)** | Inkling 2 Mini Metal: **~255 tok/s** prefill, **31.1 tok/s** decode, **1.03 GiB** RAM (`<= 256K` default) | `fifi` MLX fallback: **3.5 tok/s** prefill, **3.0 tok/s** decode, **16.84 GiB** RAM | Single-frame 48-visit Metal decode (1 sync/tok vs 241) + GPU-resident multi-row prefill + `mmap` weights |
| **8-stream concurrent decode (`c=8`, RTX 3090)** | `131 tok/s` total (`18.4 tok/s`/stream), **1.64 s** median TTFT, **16/16** solo-exact outputs | **`llama.cpp`: 231 tok/s total** (`47.6 tok/s`/stream, **1.76x higher**), 3.45 s TTFT, 0/16 solo-exact | `fifi` steps 1–8 sequences without grouped-expert decode GEMM, trading batch throughput for determinism |
| **1-stream short-context decode (2K–4K, RTX 3090)** | `155–168 tok/s` HTTP (`171–172 tok/s` steady) | **`llama.cpp`: ~167 tok/s HTTP** (`~179 tok/s` internal on 2K harness) | ~7% single-stream short-prompt advantage for `llama.cpp`; `fifi` pulls ahead past 32K with Q8 KV |
| **Single-turn 4-bit Qwen3.6 on Mac (M4 Max)** | Metal GGUF: `1,308 tok/s` prefill, `76.7 tok/s` decode; MLX HTTP: `1,172` / `79.5 tok/s` | **`MLX-LM` (in-process): 1,661 tok/s** prefill, **115.3 tok/s** decode (**+27% to +45%**) | `MLX-LM` runs in-process without HTTP/SSE framing and reads native affine 4-bit packs rather than GGUF |
| **80B MoE streamed from RAM (Flash-Next, 24 GB)** | EXL3 3.05 bpw: `~66 tok/s` prefill, `23–29 tok/s` decode (`5.1 s` warm 3.2K Turn 2) | Exceeds single-card 24 GB resident VRAM | Host-to-device expert bank refills bound cold prefill when total weights exceed VRAM |

---

## Single RTX 3090 (24 GB): Qwen3.6-35B-A3B and Raon-1

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="../../assets/charts/rtx3090-qwen36-speed-dark.svg">
    <img alt="Single RTX 3090 cold prefill vs llama.cpp and long-context decode scaling to 256K" src="../../assets/charts/rtx3090-qwen36-speed-light.svg" width="880">
  </picture>
</p>

### Head-to-head vs llama.cpp (`Qwen3.6-35B-A3B Q4_K_M`)

On single-GPU CUDA, Qwen3.6 defaults to the shared `LoopStep` executor with `Int8G32` Q8 KV cache, Ampere INT8 Tensor Core `gemm_q` prefill, and quantized Q8 FlashAttention-2.
The table compares `fifi` (`LoopStep` F16 and default Q8 KV) against `llama-server` (`b12768`, commit `55b2238be`, CUDA, cold TTFT rate across two passes) on the same RTX 3090 and GGUF file:

| Metric | llama.cpp (F16 KV default) | fifi LoopStep (F16 KV) | fifi LoopStep (Q8 KV, default) | Notes |
| --- | ---: | ---: | ---: | --- |
| Startup admitted context (21 GiB lease) | 64,512 | 126,524 | **131,072** (up to **237,778** full card) | Exact startup budget admission |
| 4K cold prefill (tok/s) | 4,226 | 6,213 | **6,146** (+45% vs `llama.cpp`) | `43.9 mJ/tok` GPU energy |
| 32K cold prefill (tok/s) | 4,184 | 5,164 | **5,054** (+21% vs `llama.cpp`) | `2,092 J` vs `3,157 J` (`-34%` GPU J) |
| 128K cold prefill (tok/s) | OOM / 400 | N/A (126.5K max) | **2,960** | Fits single 24 GB card |
| 2K–4K 1-stream decode (tok/s) | **146–167** | 169.5 | **155–168** (172.1 steady) | Within ~7% depending on harness |
| 32K 1-stream decode (tok/s) | 125.4 | 138.7 | **154.9–171.0** | Q8 KV cuts memory-bandwidth load |
| 8-stream (`c=8`, 2K) median TTFT / total decode | 3.45 s / **231 tok/s** | — | **1.64 s** / 131 tok/s | `fifi`: 16/16 solo-exact; `llama.cpp`: 0/16 |

See [next-token divergence vs llama.cpp](kld-vs-llamacpp.md) for the 9,216-position logit comparison (`0.034 nats` cross-engine KL, matching `llama.cpp`'s own `0.033 nats` batch-vs-single-token self-divergence, and `0.01595` vs `0.01604 nats` against a `Q8_0` oracle).

### Long-context decode scaling: F16 KV vs default Int8G32 Q8 KV

Same-harness evaluation on an RTX 3090 (24 GB) across 32K to 256K context shows `Int8G32` Q8 KV outperforming F16 KV at every depth while fitting 256K on one card with `<= +0.011` perplexity change:

| Context | F16 KV decode (tok/s) | Q8 KV decode (tok/s) | Q8 vs F16 | Q8 ITL P50 / P99 (ms) | Q8 VRAM (MiB) | PPL (F16 / Q8) | 8-needle pass |
| ---: | ---: | ---: | ---: | --- | ---: | --- | --- |
| 32,768 | 149.2 | **171.0** | +14.5% | 5.81 / 6.50 | 21,363 | 4.516 / 4.526 | 8/8 |
| 65,536 | 128.2 | **158.7** | +23.8% | 6.27 / 6.94 | 21,723 | 2.551 / 2.553 | 8/8 |
| 131,072 | 96.4 | **137.3** | +42.5% | 7.26 / 7.77 | 22,403 | 1.662 / 1.669 | 8/8 |
| 262,144 | OOM (>24 GB) | **108.2** | fits 256K | 9.24 / 9.51 | 23,763 | — / 1.001 | 8/8 |

### Choosing a Qwen3.6 quantization on 24 GB

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="../../assets/charts/rtx3090-quant-context-matrix-dark.svg">
    <img alt="Choosing a Qwen3.6-35B-A3B quantization on a 24 GB RTX 3090" src="../../assets/charts/rtx3090-quant-context-matrix-light.svg" width="880">
  </picture>
</p>

Codebook MoE Tensor Core prefill (`gemm_q_codebook_mmid`, promoted default-on 1 December 2026) lifted `UD-IQ4_XS` and `UD-IQ3_XXS` 8K prefill to `~4.9K–5.0K tok/s`. By contrast, `Q3_K_M` falls off the fast Tensor Core path (`1,739 tok/s` prefill) while using 3.3 GiB more VRAM than `UD-IQ3_XXS` — pick `Q4_K_M` for best quality, `UD-IQ4_XS` when a desktop GUI shares the 24 GB card at 256K, or `UD-IQ3_XXS` when reserving 6.9 GiB for multi-session concurrency:

| Quantization | Weights (GiB) | Max ctx (F16 / Q8 KV) | Free VRAM @ max Q8 (MiB) | Cold prefill 4K–8K / 128K (tok/s) | Decode 4K / 32K (tok/s) | 32K PPL (delta) | Practical guidance |
| --- | ---: | --- | ---: | --- | --- | --- | --- |
| `Q4_K_M` | 19.02 | 126,524 / 237,778 | 362 | **6,146** (4K) / **2,960** | **168.2 / 154.9** | **4.493** (ref) | Default qualified pick; use 180K profile alongside a desktop GUI |
| `UD-IQ4_XS` | 16.51 | 258,390 / **262,144** | 2,698 | **4,926** (8K) / 2,060+ | 152.6 / 140.5 | 4.665 (+0.172) | Best full-256K pick on a machine running a desktop display |
| `UD-IQ3_XXS` | 12.30 | 262,144 / **262,144** | 7,095 | **4,997** (8K) / **3,178** | 156.6 / 143.3 | 4.782 (+0.289) | Fastest 128K prefill and largest multi-session VRAM margin |
| `Q3_K_M` | 15.61 | 262,144 / 262,144 | 3,097 | 1,739 (4K) / 1,383 | 131.2 / 111.0 | 4.752 (+0.259) | Avoid: slower than `UD-IQ3_XXS` and lower quality than `UD-IQ4_XS` |

### Raon-1-mini (28B MLA + DeltaNet, `Q4_K_M`) on RTX 3090

Unabsorbed Tensor Core MLA prefill (`128x128` expand + 2-stage pipelined FlashAttention-2) and scoped default-on pooled session parking (`>= 20 GiB` discrete Ampere+ GPUs, 2 December 2026) eliminated the earlier quadratic absorbed-MLA bottleneck (`114–125 s` at 32K on 28 Nov) and raised the single-card ceiling from 82K to **262,144 tokens**:

| Prompt depth | Cold TTFT (s) | Cold prefill (tok/s) | Warm Turn-2 TTFT | Warm speedup | Decode (tok/s) | Notes |
| ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 2,240 | 0.55 | 4,084 | **0.105 s** | 5.2x | ~105 | Faster than 28 Nov `llama.cpp` (`0.66–0.69 s`) |
| 7,867 (8K) | 1.62 | **4,857** | — | — | **104.9** | Full-resident `Q4_K_M` |
| 35,934 (~35K) | 9.59 | **3,745** | **0.214 s** | **45.1x** | ~96 | >12x faster than 28 Nov; beats `llama.cpp` 32K (`13.8–14.1 s`) |
| 143,748 (~144K) | 67.31 | 2,193 | **0.569 s** | **118.3x** | ~82 | `11.95–12.48 ms` median ITL |
| 249,045 (~250K) | 166.79 | 1,535 | **3.225 s** | **51.7x** | **73.0** | `23,754 MiB` peak VRAM; `2.79 GiB` parked RSS (vs `5.94 GiB` unparked) |

Under 8-client concurrent load (`c=8`) with memory pressure, default-on pooled session parking delivered `+93%` SLO goodput (`26.3` vs `13.6 tok/s`, P99 ITL `273 ms` vs `870 ms`, zero HTTP 503 errors) and restored 2 GiB evicted sessions from NVMe in `0.83–0.84 s` with zero VRAM drift.

---

## Multi-turn prefix reuse, NVMe persistence, and concurrency tradeoffs

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="../../assets/charts/prefix-reuse-and-energy-dark.svg">
    <img alt="Stateful prefix reuse, NVMe restart, and 8-stream concurrency tradeoffs on RTX 3090" src="../../assets/charts/prefix-reuse-and-energy-light.svg" width="880">
  </picture>
</p>

### Stateful prefix restore across RAM and NVMe (RTX 3090)

Every restore row below verified exact greedy token parity against a cold full prefill:

| Model & context | Scenario | Cold TTFT | Reference / warm NVMe | Warm RAM TTFT | Gain vs cold |
| --- | --- | ---: | ---: | ---: | ---: |
| Qwen3.6 `Q4_K_M`, 32K–33K | Live Turn 2 & OS-cache-evicted NVMe (`427 MB` read in `181 ms`) | 8.31 s | `3.95 s` (`llama.cpp` warm) / **`0.82 s`** (`fifi` cold NVMe) | **0.05–0.13 s** | **10.1x** (NVMe) / **64–160x** (RAM) |
| Qwen3.6 `Q4_K_M`, 67K | OS page cache evicted (`792 MB` read in `336 ms`) | 20.31 s | **1.36 s** (`fifi` cold NVMe) | — | **14.9x** |
| Qwen3.6 `Q4_K_M`, 128K | Full server restart (`2.1 GB` peak RSS) | 47.20 s | **1.31 s** (`fifi` NVMe slab) | — | **36.0x** |
| Raon-1 `Q4_K_M`, 144K / 258K | Live Turn 2 & above-watermark NVMe park/restore (`2,052 MiB`) | 67.31 s (144K) | **0.83–0.84 s** (258K NVMe restore) | **0.57 s** (144K) | **118x** (144K RAM) |
| Flint MLX `int4`, 31.2K | Apple Silicon `step-state-v2` incremental `PageChunk` (`108 MB`) | 46.99 s | **0.081 s** (NVMe restore) | — | exact greedy parity |

In a 100-turn + 16-subagent coding session on RTX 3090 (`Qwen3.6 Q4_K_M`), `fifi` served 113 turns (plus 3 cancellations) with 0 HTTP errors, **95.9% prompt token reuse** (`950,584 / 991,118` tokens), **22x lower 32K Turn-2 GPU energy** (`118.8 J` vs `2,621.8 J` cold), and **18.6 GiB cumulative VRAM reclaimed** via idle-session parking (`38,912` peak live KV cells vs `65,536` fixed).

**Short-prompt NVMe restore caveat**: On looped sliding-window models such as Inkling 2 Mini (`411–742 MB` state across 48 visits), reading a disk snapshot for a short ~1.3K prompt (`2.76 s`) costs more than recomputing cold prefill (`0.68 s`). `fifi` enables a runtime breakeven cost gate (`FIFI_KV_DISK_COST_GATE=1`) by default: when estimated NVMe restore plus suffix prefill exceeds cold prefill time, the engine runs cold prefill while keeping the disk snapshot intact for longer turns.

---

## Apple Silicon (M4 Max, 36 GB): Native Metal vs MLX and MLX-LM

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="../../assets/charts/apple-silicon-metal-gains-dark.svg">
    <img alt="Apple Silicon M4 Max native Metal vs fifi MLX and MLX-LM" src="../../assets/charts/apple-silicon-metal-gains-light.svg" width="880">
  </picture>
</p>

On Apple M4 Max (`>= 28 GiB` recommended Metal working set), native Metal serving is **enabled by default** as of 2 December 2026 for **Qwen3.6-35B-A3B GGUF** (`<= 262,144` context), **Inkling 2 Mini safetensors** (`<= 262,144` F16 context, including warm prefix reuse and GPU-resident multi-row prefill), and **Mellum 2.1 GGUF** (`<= 32,768` context), with `=0` env flags rolling back to MLX. See the [M4 Max Metal vs MLX qualification matrix](metal-mlx-qualification-matrix.md) for full methodology and hardware power traces.

| Model & backend (M4 Max, 36 GB) | 4K prefill (tok/s) | 4K decode (tok/s) | Long-context prefill / decode | Warm 32K Turn-2 TTFT | Process RAM (`phys_footprint`) | Notes & tradeoffs |
| --- | ---: | ---: | --- | ---: | ---: | --- |
| **Qwen3.6** — `MLX-LM` 0.32.2 (in-process 4-bit) | **1,661** | **115.3** | 32K: `1,221` / `95.4 tok/s` | N/A | ~20 GiB | Fastest single-turn Mac path; no HTTP server or SSE framing |
| **Qwen3.6** — `fifi` MLX 4-bit (HTTP server) | 1,172–1,246 | 78.8–79.5 | 32K: `928` / `66.8`; 250K: `—` / `16.7 tok/s` | — | 16.8 GiB | Default on 16–24 GB or non-M4-Max Apple Silicon |
| **Qwen3.6** — `fifi` Metal `Q4_K_M` (default) | **1,308** | 76.7 | 32K: `953` / `65.2`; **250K: `274` / `23.6`**; opt-in 512K: `149` / `13.4` | **1.10 s** (`48x`; 250K: `18.0 s`, `50x`) | **1.88–6.43 GiB** (`mmap` weights) | `+12%` 4K prefill & `+41%` 250K decode vs `fifi` MLX; `13.05/13.17 ms` P50/P99 ITL |
| **Inkling 2 Mini** — `fifi` MLX fallback | 3.5 (2K) | 3.0 (2K) | 206 ms P99 ITL @ 4K | — | 16.84 GiB | 48-visit Python/MLX dispatch overhead |
| **Inkling 2 Mini** — `fifi` Metal (default, `<= 256K`) | **~255** (`4.39x` over `58.4` grouped) | **31.1** (2K) / **27.7** (32K) | `32.5 / 32.7 ms` P50/P99 ITL; opt-in 512K Int8 global KV | **1.75 s** (`335x` pre-resident, +`4.08x` resident boost) | **1.03–1.90 GiB** | **~72x** prefill, **10.4x** decode, **16.4x** lower RAM vs MLX |
| **Mellum 2.1** — `fifi` Metal `Q8_0` (default, `<= 32K`) | **1,693** (raw) | **106.2–114.8** | 32K: `1,291` / `80.4 tok/s` | **0.93 s** (`26x`) | **2.70 GiB** | `9.63 / 9.87 ms` raw P50/P99 ITL |
| **Flint** — `fifi` MLX `int4` (`<= 32K`) | 1,366 | 48.5 | 32K: `682` / `26.1 tok/s` | `0.081 s` NVMe (`108 MB`, opt-in reuse) | 14.1 GiB | Apple Silicon MLX only |

---

## Other CUDA and edge configurations

- **Nemotron Bolt E4B (`gemma4`, RTX 3090)**: Admits 65,536 context on `Q4_K_M` (`4.91 GiB` weights), reaching **2,767 tok/s** 4K prefill, **2,469 tok/s** 32K prefill, and **85.1 tok/s** 4K decode (`89.4 tok/s` on `Q4_K_pure`). Single-stream CUDA graph decode drops ~9% when `max_seqs > 1` is configured; opt-in shared-prefix coalescing and GPU copy-on-write KV8 block sharing (`FIFI_HONEYCOMB_COALESCE=1`, `FIFI_HONEYCOMB_GPU_COW=1`) cut 8-client 12.8K shared-prefix TTFT from `38.9 s` to `5.8 s` (`8.0x` goodput) and 4-client warm fork TTFT from `23.7 s` to `0.68 s` (`20.1x` goodput).
- **Inkling 2 Mini on CUDA (`inkling2_loop`)**: On RTX 3090 (24 GB, full-resident GGUF), 32K cold prefill reaches **2,683 tok/s** (`13.24 s` TTFT) and decode runs at **65.7–87.5 tok/s**, with 99.2% fewer stream syncs (`1,261 -> 10` at 8K). On a constrained **6 GB laptop GPU (RTX 4050)**, default-on progressive physical KV allocation starts at 16K physical tokens under a 128K logical ceiling (saving `> 1.8 GiB` VRAM at short context and growing on demand in `45 ms`).
- **SenseNova-Loop-9B (RTX 3090, opt-in `FIFI_SENSENOVA_CUDA=1`)**: Group-4 `Int8G32` Tensor Core prefill runs cold 8K prefill in `4.68 s` (`~2,115 tok/s`, vs `45.6 s` scalar fallback) and decodes at `56–64 tok/s` (`llama.cpp` `61.6 tok/s` at 1 stream, `132 tok/s` vs `fifi` `52.5 tok/s` at `c=8`).
- **Qwen3.8 Flash-Next (80B-A3B EXL3 3.05 bpw, RTX 3090)**: Because 80B weights stream expert banks across PCIe (`14.18 GiB` minimum VRAM), cold 4K prefill takes `56.5–61.1 s` (`~66–72 tok/s`) and decode runs at `23–29 tok/s`; prefix reuse cuts a 3,216-token second turn from `44.0 s` to `5.1 s`. Context ceiling is lifted to `262,144` when memory permits.
- **Jetson AGX Xavier (32 GB unified memory, `sm_72`)**: Runs Qwen3.6 `Q4_K_M` at `20.0–20.7 tok/s` decode up to 15K–16K context (`kv_dtype: q8`), but sustained 32K prefills reach the `88 °C` hardware thermal safety cutoff on stock cooling. See [memory planning on Jetson/Tegra](memory.md#on-nvidia-jetson--tegra-unified-memory-nvmap_page_pool).
