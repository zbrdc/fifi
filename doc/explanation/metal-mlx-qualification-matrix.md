# Native Metal vs MLX Serving Qualification Matrix (M4 Max)

This document consolidates the live HTTP serving (`enginesrv`) and out-of-band `IOReport` energy qualification measurements for the unified native Metal backend (`family/step` + shared `kernels/metal`) on Apple Silicon, compared against the existing MLX serving path.

All native Metal serving opt-in switches (`FIFI_Q36_METAL`, `FIFI_MELLUM_METAL`, `FIFI_INKLING2_MINI_METAL`) remain **default-OFF** on `main` pending an explicit default-flip decision. MLX remains the default fallback on macOS builds.

## Hardware, Build, and Measurement Method

- **Host:** 32-GPU-core Apple M4 Max, 36 GiB unified memory (`MTLDevice.recommendedMaxWorkingSetSize = 31.0 GiB`, measured FP16/FP32 `simdgroup_multiply_accumulate` hardware roofline `12.76 TFLOP/s`), macOS 26.5.2.
- **Architecture:** Shared `family/step` runner (`MetalStepRunner` + `MetalTokenStepper`) over shared `kernels/metal` (`attn_prefill_dsplit_q16_d128` for `d=128`, `attn_prefill_dsplit_q8_d256` for `d=256`, 64/128-split FlashDecoding, zero-copy `mmap` GGUF weights) and shared `SerialDecode` executor with optional warm prefix reuse. Inkling 2 Mini currently runs through `CpuForward::enable_metal` (Metal zero-copy projections + CPU attention/routing, `prefill_rows = 1`).
- **Telemetry:** Out-of-band `IOReport` GPU/CPU/DRAM/total energy integration and `proc_pid_rusage` (`phys_footprint`) sampled alongside live streaming SSE requests against `/v1/chat/completions` and `/v1/completions`.
- **Memory Accounting Note:** Both `metal_live_mib` (all resident Metal buffers including zero-copy `mmap` weights, KV cache, and scratch) and `phys_footprint` (`proc_pid_rusage`, which excludes clean file-backed `mmap` pages) are reported separately.

## Integration and Qualification Status

Merged, measured, qualified, and enabled-by-default are tracked as separate states:

| Family / Feature | Env Flag | Merged on `main` | Measured in Live Serve | Qualified | Enabled by Default |
| --- | --- | --- | --- | --- | --- |
| Qwen3.6-35B-A3B (`qwen3_6_35b_a3b`) — 4K–250K + warm restore + FA2 | `FIFI_Q36_METAL=1` | Yes (`5de6a87c8`, `1f6d70795`, `12a884c5d`, `4eba3a066`, `028286ce4`) | Yes (4K, 32K, 128K, 250K, concurrent, cancel) | Yes (M4 Max 36 GiB, Q4_K_M; broader SKU & quality suite pending) | No (default-OFF) |
| Qwen3.6-35B-A3B — 512K YaRN (`factor=2.0`) | `FIFI_Q36_METAL=1`, `FIFI_STEP_YARN_FACTOR=2.0` | Yes (`12a884c5d`, `028286ce4`) | Yes (493K cold + 494K warm T2) | Partial (cold needle exact; warm T2 reused 99.6% but hit 64-tok cap mid-think; single-needle only) | No (default-OFF) |
| Mellum 2.1 (`mellum2_1`, 12B-A2.5B-Thinking-Q8_0) | `FIFI_MELLUM_METAL=1` | Yes (`3a0fbda87`) | Yes (short, 4K cold, 4K warm T2) | Partial (4K cold/warm + greedy parity verified; long-context & concurrency pending) | No (default-OFF) |
| Inkling 2 Mini (`inkling2_mini`, safetensors) | `FIFI_INKLING2_MINI_METAL=1` | Yes (`3a0fbda87`) | Yes (short, 505-tok cold) | No (functional parity & needle pass; hybrid single-row CPU-attention path too slow for default) | No (default-OFF) |

## Qwen3.6-35B-A3B: 4K Performance, Decode Tail, and Concurrency vs MLX

All measurements use Qwen3.6-35B-A3B (4-bit MLX vs Q4_K_M GGUF on Metal) through `enginesrv`:

| Configuration | 4K Prefill (tok/s) | vs MLX | 4K Cold TTFT (s) | Decode (tok/s) | Decode ITL P50 / P95 / P99 (ms) | Prefill Energy GPU / Total (mJ/tok) |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| MLX baseline (4-bit) | 1,172.0 | 100.0% | 3.50 | ~79.5 | 12.42 / — / 13.37 | — |
| Metal pre-ITL-fix (`chunk=512`) | 1,081.0 | 92.2% | 3.793 | 73.24 | 13.06 / 17.05 / 18.29 | — |
| Metal post-ITL-fix (`chunk=512`, `5de6a87c8`) | 1,083.8 | 92.5% | 3.783 | 77.79 | 12.86 / 12.97 / 13.00 | 37.69 / 40.42 |
| Metal post-ITL-fix (`chunk=1024`, `1f6d70795`) | 1,146.3 | 97.8% | 3.577 | 77.70 | 12.92 / 12.99 / 13.00 | 36.80 / 39.44 |
| **Metal post-FA2 D-split (`chunk=1024 [auto]`, `028286ce4`)** | **1,308.4** | **111.6%** | **3.100** | **76.72** | **13.05 / 13.15 / 13.17** | **35.98 / 38.71** |

- **Decode-tail fix (`5de6a87c8`):** Fixing shader-cache keying (`(ptr, len)`) eliminated the `+5 ms` P99 tail completely, tightening 4K ITL P99 from `18.29 ms` to `13.00–13.17 ms` (`0.12 ms` P50–P99 spread), beating MLX's `13.37 ms` P99.
- **Shared FlashAttention-2 prefill (`028286ce4`):** Register-balanced D-split FA2 (`attn_prefill_dsplit_q8_d256`, achieving `8.32 TFLOP/s` or `65.2%` of raw M4 Max MMA peak) pushed 4K live HTTP prefill to `1,308.4 tok/s` (`+11.6%` above MLX's `1,172 tok/s`).
- **Concurrent serving and cancellation (`1f6d70795`, `chunk=1024` vs `chunk=512`):**
  - 4K concurrent TTFT improved from `3.583 s` to `3.367 s` (`−6.0%`, `1,217.7 tok/s`).
  - Queued short-request TTFT improved from `3.848 s` to `3.630 s` (`−218 ms`).
  - Three-request burst completion improved from `4.423 s` to `4.223 s` (`−200 ms`).
  - Mid-prefill TCP abort recovery improved from `0.482 s` to `0.436 s` (`−9.5%`), and queued TTFT after abort improved from `0.732 s` to `0.687 s` (`−45 ms`), with `/health` returning `200` and clean generation recovery.
- **Automatic prefill chunking (`1f6d70795`):** Selects `1024` for `context_limit <= 262,144` and steps down to `512` above `262,144` to preserve ~151 MiB of Metal scratch headroom at 512K.

## Qwen3.6-35B-A3B: Long-Context Scaling (32K to 512K) and FlashAttention-2 Impact

All long-context runs used Qwen3.6-35B-A3B Q4_K_M over live HTTP `/v1/chat/completions` (`temperature = 0`). The 32K, 128K, and pre-FA2 250K runs used `context_limit = 262,144` (`metal_live_mib = 24,958.1 MiB`, `24.37 GiB`). The post-FA2 250K and 512K runs ran inside a single `context_limit = 524,288` instance (`FIFI_STEP_YARN_FACTOR = 2.0`, `prefill_chunk = 512 [auto]`, `metal_live_mib = 29,928.3 MiB`, `29.23 GiB` = `94.3%` of M4 Max's `31.0 GiB` working set, `kept_mib = 62.8`, `budget_mib = 1,559.7`).

### Cold Prefill: Pre-FA2 vs Post-FA2 (`028286ce4`)

| Context | Prompt Tokens | Pre-FA2 TTFT (s) | Post-FA2 TTFT (s) | Speedup | Pre-FA2 → Post-FA2 Prefill (tok/s) | Post-FA2 Prefill Energy GPU / Total (mJ/tok) | Post-FA2 Decode (tok/s) | Post-FA2 ITL P50 / P95 / P99 (ms) | Peak `phys_footprint` (GiB) | Cold Needle |
| --- | ---: | ---: | ---: | ---: | --- | --- | ---: | --- | ---: | --- |
| 4K | 4,056 | 3.577 (`c1024`) | **3.100** | **1.15×** | 1,146.3 → **1,308.4** (+14.1%) | 35.98 / 38.71 | 76.72 | 13.05 / 13.15 / 13.17 | — | Exact (`TOPAZ-3141`) |
| 32K | 32,631 | 50.50 | **34.26** | **1.47×** | 646.2 → **952.5** (+47.4%) | 49.62 / 53.86 (−11.4% total) | 65.17 | 15.37 / 15.46 / 15.47 | 6.252 (pre) | Exact (`AMBER-7419`) |
| 128K | 130,507 | 536.63 | **283.81** | **1.89×** | 243.4 → **459.8** (+88.9%) | 102.15 / 122.44 (−12.7% total) | 39.27 | 27.09 / 27.18 / 27.21 | 6.264 (pre) | Exact (`COBALT-5823`) |
| 250K | 248,188 | 1,802.78 | **905.04** | **1.99×** | 138.2 → **274.2** (+98.4%) | 160.02 / 199.61 (−15.9% total) | 23.62 | 42.40 / 84.35 / 85.29 | 11.238 (`512K` alloc) | Exact (`OBSIDIAN-4209`, ~100K back) |
| **512K (YaRN 2×)** | **493,436** | — | **3,307.58** | — | **149.2** | **283.47 / 367.79** | **13.39** | **74.79 / 75.92 / 149.95** | **11.099** | **Exact (`EMERALD-8317`, ~197K back)** |

Notes on 512K observations:
- At `493,436` tokens (`1.99×` the 250K prompt), cold TTFT scales `3.65×` (`905.04 s → 3,307.58 s`), and post-FA2 512K prefill (`149.2 tok/s`) is faster than pre-FA2 250K prefill (`138.2 tok/s`) at double the context depth.
- GPU utilization remained `99.7%` active (`42.29 W` GPU, `0.27 W` CPU, `54.87 W` total) throughout the 55-minute 512K cold prefill with stable `11.10 GiB` `phys_footprint` (`29.23 GiB` `metal_live_mib`) and zero swap pressure.
- At `29.23 GiB / 31.0 GiB` (`94.3%` working-set occupancy), P50 (`42.40 ms` at 250K, `74.79 ms` at 512K) and 512K P95 (`75.92 ms`) tracked bandwidth linearly, while occasional `~2×` intervals appeared at P99 (`85.29 ms` at 250K, `149.95 ms` at 512K) during `192`-token streaming decode.

### Warm Prefix Restoration (`4eba3a066`, `prefix_reuse = true`)

`MetalTokenStepper` checkpoints running DeltaNet state (`62.8 MiB` per entry for Qwen3.6; `0.0 MiB` for pure-attention Mellum 2.1) at chunk-stride boundaries and restores KV + recurrent state without re-evaluating matched prefixes:

| Context | Turn 1 Cold TTFT (s) | Turn 2 Warm TTFT (s) | TTFT Speedup | Reused / Total Prompt Tokens | Cold → Warm Prefill GPU Energy (mJ/tok) | Warm Decode (tok/s) | Warm Turn 2 Outcome |
| --- | ---: | ---: | ---: | --- | --- | ---: | --- |
| 4K (`context=65536`) | 3.735 | **0.339** | **11.02×** | 4,096 / 4,306 (95.1%) | — | 76.14 | Exact needle (`BERYL-4821`); 64/64 greedy match (`COLD1 == COLD2 == WARM1 == WARM2`) |
| 32K (`context=65536`) | 52.81 | **1.100** | **47.97×** | 32,768 / 33,108 (99.0%) | — | 64.43 | Exact needle (`SAPPHIRE-6193`, ~22K back); Turn 3 `1.22 s` (`43.28×`) |
| 250K (`context=524288`) | 905.04 | **18.037** | **50.2×** | 245,760 / 248,399 (98.9%) | 160.02 → **3.01** (**53.2×** lower) | 23.77 | Exact needle (`OBSIDIAN-4209`) |
| 512K (`context=524288`) | 3,307.58 | **28.200** | **117.3×** | 491,520 / 493,646 (99.6%) | 283.47 → **2.30** (**123.0×** lower) | 13.50 | Reused 491,520 tokens; hit `max_tokens=64` cap inside `<think>` before emitting codeword |

Unrelated prompt invalidation at 32K (`"56"`, `"Tokyo"`) completed in `98.4–99.6 ms` at `77.8–78.0 tok/s` with clean generation-counter invalidation.

## Unified Metal Serving: Mellum 2.1 and Inkling 2 Mini (`3a0fbda87`)

Both families were measured on the same M4 Max through `enginesrv` (`/v1/chat/completions`, `temperature = 0`) with out-of-band `IOReport` energy telemetry:

| Model / Family | Config | Load Time | `metal_live_mib` / Peak `phys_footprint` | Cold Prompt & TTFT | Prefill (tok/s) | Decode (tok/s) | ITL P50 / P95 / P99 (ms) | Prefill Energy GPU / Total (mJ/tok) | Warm T2 TTFT & Speedup | Determinism & Needle |
| --- | --- | ---: | --- | --- | ---: | ---: | --- | --- | --- | --- |
| **Mellum 2.1** (`mellum2_1`, `12B-A2.5B-Thinking-Q8_0.gguf`) | `ctx=32768`, `chunk=1024 [auto]`, `prefix_reuse=true` (`kept_mib=0.0`) | 5.29 s | `14,532.4 MiB` (14.19 GiB) / `2.695 GiB` | 4,056 tok, **2.450 s** | **1,655.7** | **106.18** (short: **114.76**) | 9.63 / 9.80 / 29.09 | **29.78 / 32.50** (49.3 W GPU, 0.17 W CPU) | **0.792 s** (**3.09×** faster; `8.72 mJ/tok` GPU, **3.42×** lower) | Greedy exact; cold & warm needle exact (`VERMILION-9472`) |
| **Inkling 2 Mini** (`inkling2_mini`, safetensors) | `ctx=4096`, `prefill_rows=1` (Metal proj + CPU attn) | 8.04 s | `18,622.5 MiB` (18.19 GiB) / `0.448 GiB` | 505 tok, 38.469 s | 13.13 | 9.76 (short: 16.31) | 106.28 / 109.31 / 207.69 | 564.85 / 1,026.59 (7.4 W GPU, 2.8 W CPU) | N/A (`prefix_reuse` excluded) | Greedy exact (`17*23=391`); needle exact (`CITRINE-8204`) |

Notes:
- Mellum 2.1 automatically benefits from the shared `attn_prefill_dsplit_q16_d128` kernel (`head_dim = 128`, SWA + YaRN full attention) and zero-byte warm prefix reuse (`kept_mib = 0.0`, since Mellum has no recurrent DeltaNet layers).
- Inkling 2 Mini's native Metal path is functionally verified end-to-end over HTTP, but its `7.4 W` GPU / `13.1 tok/s` prefill profile confirms it is bottlenecked by single-row prefill and CPU attention/routing. It requires grouped prefill and resident Metal attention before competing with MLX.

## MLX Default-Flip Qualification Criteria

Before flipping any family from MLX to native Metal by default on supported Apple Silicon SKUs (keeping MLX as fallback):

1. **Qwen3.6-35B-A3B (`FIFI_Q36_METAL`):**
   - **Passed on M4 Max 36 GiB:** 4K prefill exceeds MLX (`111.6%`), decode ITL P99 (`13.00–13.17 ms`) beats MLX (`13.37 ms`), concurrent TTFT & cancellation recovery pass, greedy parity passes, warm prefix restoration delivers `11×–117×` speedups up to 512K, upfront `recommendedMaxWorkingSetSize` admission prevents 1M OOM, and cold needle retrieval passes at 4K, 32K, 128K, 250K, and 512K.
   - **Remaining before default-flip:** Multi-SKU verification (e.g., 16–24 GiB M-series memory-admission and fallback behavior), broader multi-needle / long-context quality evaluation beyond single-needle probes (including 512K warm T2 with non-truncated `max_tokens`), and explicit approval from Dan.
2. **Mellum 2.1 (`FIFI_MELLUM_METAL`):**
   - **Passed on M4 Max 36 GiB:** `MELLUM_PROTOCOL` load verification, `mellum2` two-stage GGUF pre-tokenizer, `1,655.7 tok/s` 4K prefill, `106–115 tok/s` decode, `3.09×` warm Turn 2 speedup, greedy parity, and needle accuracy.
   - **Remaining before default-flip:** Concurrent serving, mid-prefill/mid-decode cancellation, 32K–128K long-context qualification, and explicit approval from Dan.
3. **Inkling 2 Mini (`FIFI_INKLING2_MINI_METAL`):**
   - **Passed on M4 Max 36 GiB:** Functional HTTP serving, greedy parity, and needle accuracy.
   - **Blocked for default-flip:** Needs grouped Metal prefill and resident Metal attention on `family/step` (replacing the current single-row `CpuForward::enable_metal` hybrid path) to match or exceed MLX throughput and energy efficiency.
