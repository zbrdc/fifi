# Native Metal vs MLX Serving Qualification Matrix (M4 Max)

This document consolidates the live HTTP serving (`enginesrv`) and out-of-band `IOReport` energy qualification measurements for the unified native Metal backend (`family/step` + shared `kernels/metal`) on Apple Silicon, compared against the existing MLX serving path.

On `main`, **Qwen3.6-35B-A3B routed MoE GGUF** (`context_limit <= 262,144`) is **default-ON** (`44a27319d`) on the qualified Apple M4 Max profile (`MTLDevice.name` contains `"M4 Max"` and `recommendedMaxWorkingSetSize >= 28 GiB`), with explicit MLX rollback via `FIFI_Q36_METAL=0`. Qwen3.6 512K/YaRN, other Apple Silicon SKUs, MLX-only checkpoints, dense Qwen3.8, Mellum 2.1 (`FIFI_MELLUM_METAL=1`), and Inkling 2 Mini (`FIFI_INKLING2_MINI_METAL=1`) remain **default-OFF** (explicit opt-in) with MLX as the default fallback on macOS builds.

## Hardware, Build, and Measurement Method

- **Host:** 32-GPU-core Apple M4 Max, 36 GiB unified memory (`MTLDevice.recommendedMaxWorkingSetSize = 31.0 GiB`, measured FP16/FP32 `simdgroup_multiply_accumulate` hardware roofline `12.76 TFLOP/s`), macOS 26.5.2.
- **Architecture:** Shared `family/step` runner (`MetalStepRunner` + `MetalTokenStepper`) over shared `kernels/metal` (`attn_prefill_dsplit_q16_d128` for `d=128`, `attn_prefill_dsplit_q8_d256` for `d=256`, 64/128-split FlashDecoding, zero-copy `mmap` GGUF weights) and shared `SerialDecode` executor with optional warm prefix reuse. Inkling 2 Mini uses `CpuForward::enable_metal` with 48 persistent Metal F16 relative-attention KV rings (`kernels/metal/resident/relative_attention`) and visit-major grouped Metal prefill (`prefill_metal_grouped`, `chunk = 64`).
- **Telemetry:** Out-of-band `IOReport` GPU/CPU/DRAM/total energy integration and `proc_pid_rusage` (`phys_footprint`) sampled alongside live streaming SSE requests against `/v1/chat/completions` and `/v1/completions`.
- **Memory Accounting Note:** Both `metal_live_mib` (all resident Metal buffers including zero-copy `mmap` weights, KV cache, and scratch) and `phys_footprint` (`proc_pid_rusage`, which excludes clean file-backed `mmap` pages) are reported separately.

## Integration and Qualification Status

Merged, measured, qualified, and enabled-by-default are tracked as separate states:

| Family / Feature | Env Flag | Merged on `main` | Measured in Live Serve | Qualified | Enabled by Default |
| --- | --- | --- | --- | --- | --- |
| Qwen3.6-35B-A3B (`qwen3_6_35b_a3b`) — `<= 262,144` routed MoE GGUF | `FIFI_Q36_METAL` (`0` = MLX rollback) | Yes (`5de6a87c8`, `1f6d70795`, `12a884c5d`, `4eba3a066`, `028286ce4`, `44a27319d`) | Yes (4K, 32K, 128K, 250K, concurrent, cancel, rollback) | Yes (M4 Max `>= 28 GiB` working set, Q4_K_M; broader SKU & quality suite pending) | **Yes** (`44a27319d`, qualified M4 Max `<= 262,144` only; `FIFI_Q36_METAL=0` rolls back to MLX) |
| Qwen3.6-35B-A3B — 512K YaRN (`factor=2.0`) | `FIFI_Q36_METAL=1`, `FIFI_STEP_YARN_FACTOR=2.0` | Yes (`12a884c5d`, `028286ce4`) | Yes (493K cold + 494K warm T2) | Partial (cold needle exact; warm T2 reused 99.6% but hit 64-tok cap mid-think; single-needle only) | No (default-OFF; explicit opt-in) |
| Mellum 2.1 (`mellum2_1`, 12B-A2.5B-Thinking-Q8_0) | `FIFI_MELLUM_METAL=1` | Yes (`3a0fbda87`) | Yes (short, 4K cold/warm, concurrent burst, cancel, 32K cold/warm) | Yes (M4 Max 36 GiB: 4K + 32K cold/warm, concurrency, cancellation, greedy parity, needles) | No (default-OFF; awaiting explicit approval) |
| Inkling 2 Mini (`inkling2_mini`, safetensors) | `FIFI_INKLING2_MINI_METAL=1` | Yes (`3a0fbda87`, `92b65ebef`) | Yes (short, ~500-tok, 2K cold, raw `/v1/completions`) | Partial (100% greedy & needle parity; `4.54×` prefill and `1.69×` decode speedup via Metal rings + grouped prefill; further decode tuning pending) | No (default-OFF) |

### Default-On Verification (`44a27319d`, M4 Max)

Live verification on M4 Max confirmed all four selection rules:
- Unset `FIFI_Q36_METAL` on Qwen3.6 routed MoE GGUF at `context_limit = 32,768` auto-selected native Metal (`selection=default-on`, `0.34 s` warm load).
- `FIFI_Q36_METAL=0` logged explicit rollback and entered the MLX backend.
- Unset `FIFI_Q36_METAL` at `context_limit = 524,288` did not auto-promote to Metal.
- MLX-only checkpoints stayed on MLX by default.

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
| 4K | 4,056 | 3.577 (`c1024`) | **3.100** | **1.15×** | 1,146.3 → **1,308.4** (+14.1%) | 35.98 / 38.71 | 76.72 | 13.05 / 13.15 / 13.17 | — | Exact |
| 32K | 32,631 | 50.50 | **34.26** | **1.47×** | 646.2 → **952.5** (+47.4%) | 49.62 / 53.86 (−11.4% total) | 65.17 | 15.37 / 15.46 / 15.47 | 6.252 (pre) | Exact |
| 128K | 130,507 | 536.63 | **283.81** | **1.89×** | 243.4 → **459.8** (+88.9%) | 102.15 / 122.44 (−12.7% total) | 39.27 | 27.09 / 27.18 / 27.21 | 6.264 (pre) | Exact |
| 250K | 248,188 | 1,802.78 | **905.04** | **1.99×** | 138.2 → **274.2** (+98.4%) | 160.02 / 199.61 (−15.9% total) | 23.62 | 42.40 / 84.35 / 85.29* | 11.238 (`512K` alloc) | Exact (~100K back) |
| **512K (YaRN 2×)** | **493,436** | — | **3,307.58** | — | **149.2** | **283.47 / 367.79** | **13.39** | **74.79 / 75.92 / 149.95*** | **11.099** | **Exact (~197K back)** |

### Root Cause of `2×`–`3×` SSE P99 Intervals on `/v1/chat/completions` (`*`)

The exact `2×`–`3×` P99 SSE intervals observed on `/v1/chat/completions` at 250K (`85.29 ms` vs `42.40 ms` P50), 512K (`149.95 ms` vs `74.79 ms` P50), and Mellum 2.1 (`29.09 ms` vs `9.63 ms` P50) were isolated live on M4 Max (`max_tokens = 192`):
- **Raw `/v1/completions`:** Emitted `192/192` non-empty SSE chunks with `14.39 / 14.51 / 15.13 ms` P50/P95/P99 and **zero** `2×` outliers.
- **Chat `/v1/chat/completions`:** Emitted `170/192` non-empty SSE chunks; every `2.00×` and `3.00×` interval occurred when `StreamingParser::text()` (`engine/src/tokenizer/toolcall.rs`) intentionally buffered whitespace-only tokens (`"\n"`, `"  "`, `"   "`) in `self.held` until the next non-whitespace token arrived so trailing whitespace before `</think>` or `<tool_call>` can be stripped cleanly.
- **Conclusion:** True per-token Metal GPU decode latency is flat (no GPU scheduling stall or working-set paging outlier). True token-level ITL should be measured on `/v1/completions` (where `sse_chunks == completion_tokens`) alongside `/v1/chat/completions`.

Notes on 512K observations:
- At `493,436` tokens (`1.99×` the 250K prompt), cold TTFT scales `3.65×` (`905.04 s → 3,307.58 s`), and post-FA2 512K prefill (`149.2 tok/s`) is faster than pre-FA2 250K prefill (`138.2 tok/s`) at double the context depth.
- GPU utilization remained `99.7%` active (`42.29 W` GPU, `0.27 W` CPU, `54.87 W` total) throughout the 55-minute 512K cold prefill with stable `11.10 GiB` `phys_footprint` (`29.23 GiB` `metal_live_mib`) and zero swap pressure.

### Warm Prefix Restoration (`4eba3a066`, `prefix_reuse = true`)

`MetalTokenStepper` checkpoints running DeltaNet state (`62.8 MiB` per entry for Qwen3.6; `0.0 MiB` for pure-attention Mellum 2.1) at chunk-stride boundaries and restores KV + recurrent state without re-evaluating matched prefixes:

| Context | Turn 1 Cold TTFT (s) | Turn 2 Warm TTFT (s) | TTFT Speedup | Reused / Total Prompt Tokens | Cold → Warm Prefill GPU Energy (mJ/tok) | Warm Decode (tok/s) | Warm Turn 2 Outcome |
| --- | ---: | ---: | ---: | --- | --- | ---: | --- |
| 4K (`context=65536`) | 3.735 | **0.339** | **11.02×** | 4,096 / 4,306 (95.1%) | — | 76.14 | Exact needle; 64/64 greedy match (`COLD1 == COLD2 == WARM1 == WARM2`) |
| 32K (`context=65536`) | 52.81 | **1.100** | **47.97×** | 32,768 / 33,108 (99.0%) | — | 64.43 | Exact needle (~22K back); Turn 3 `1.22 s` (`43.28×`) |
| 250K (`context=524288`) | 905.04 | **18.037** | **50.2×** | 245,760 / 248,399 (98.9%) | 160.02 → **3.01** (**53.2×** lower) | 23.77 | Exact needle |
| 512K (`context=524288`) | 3,307.58 | **28.200** | **117.3×** | 491,520 / 493,646 (99.6%) | 283.47 → **2.30** (**123.0×** lower) | 13.50 | Reused 491,520 tokens; hit `max_tokens=64` cap inside `<think>` before emitting codeword |

Unrelated prompt invalidation at 32K (`"56"`, `"Tokyo"`) completed in `98.4–99.6 ms` at `77.8–78.0 tok/s` with clean generation-counter invalidation.

## Unified Metal Serving: Mellum 2.1 (`3a0fbda87`)

Mellum 2.1 (`12B-A2.5B-Thinking-Q8_0.gguf`, `ctx = 32,768`, `chunk = 1024 [auto]`, `prefix_reuse = true`, `metal_live_mib = 14,532.4 MiB` / `14.19 GiB`, `kept_mib = 0.0`, `budget_mib = 16,955.6`) automatically reuses the shared `attn_prefill_dsplit_q16_d128` kernel (`head_dim = 128`, SWA + YaRN full attention) and zero-byte warm prefix reuse.

| Workload | Prompt Tokens | TTFT (s) | Prefill (tok/s) | Decode (tok/s) | ITL P50 / P95 / P99 (ms) | Prefill Energy GPU / Total (mJ/tok) | Peak `phys_footprint` (GiB) | Outcome |
| --- | ---: | ---: | ---: | ---: | --- | --- | ---: | --- |
| 4K cold chat (`/v1/chat/completions`) | 4,056 | **2.450** | **1,655.7** | **106.18** (short: **114.76**) | 9.63 / 9.80 / 29.09* | **29.78 / 32.50** (49.3 W GPU, 0.17 W CPU) | 2.695 | Greedy exact; cold needle exact |
| 4K warm Turn 2 (`/v1/chat/completions`) | 4,264 | **0.792** (**3.09×**) | — | 106.2 | — | **8.72** GPU (**3.42×** lower) | 2.695 | Warm needle exact |
| 4K raw (`/v1/completions`) | 4,016 | **2.372** | **1,692.9** | **103.48** | **9.63 / 9.81 / 9.87** (`0.24 ms` spread) | **29.25 / 31.89** (49.5 W GPU, 0.18 W CPU) | 2.690 | True token-level ITL flat |
| **32K cold** (`/v1/chat/completions`) | **31,352** | **24.283** | **1,291.1** | **80.39** | 12.59 (P50) | **38.61 / 41.31** (49.8 W GPU, 0.19 W CPU) | 2.705 | Exact needle (~15K back) |
| **32K warm Turn 2** (`/v1/chat/completions`) | **31,560** | **0.933** (**26.0×**) | — | **80.67** | 12.62 (P50) | **1.38 / 1.50** (**28.0×** lower GPU) | 2.454 | Exact needle |

Mellum 2.1 concurrency and cancellation gates (all passed on M4 Max):
- **Concurrent 3-request burst** (4K long + 2× queued short): `3.103 s` total, `1,707.0 tok/s` long prefill (`2.353 s` TTFT), concurrent decode ITL **`9.71 ms` P50 / `9.76 ms` P99**, `2.358–2.665 s` queued short TTFT, 100% greedy match on both short requests.
- **Mid-prefill TCP abort:** **`40.7 ms`** recovery after abort, `/health = 200`, exact greedy output on follow-up.
- **Mid-decode TCP abort:** **`39.4 ms`** recovery TTFT, `/health = 200`, exact greedy output on follow-up.

## Unified Metal Serving: Inkling 2 Mini (`3a0fbda87` → `92b65ebef`)

Commit `92b65ebef` replaced Inkling 2 Mini's single-row CPU attention path (`3a0fbda87`) with 48 persistent Metal F16 relative-attention KV rings (`kernels/metal/resident/relative_attention`, adding `305.8 MiB` to `metal_live_mib`: `18,622.5 → 18,928.3 MiB`, `129` Metal buffers) and visit-major grouped Metal prefill (`prefill_metal_grouped`, `chunk = 64`), batching BF16 controllers, attention projections, causal relative attention + `wo_ud`, router, and `fp_quant_moe` into single-frame dispatches.

| Workload | Baseline (`3a0fbda87`, CPU attn, `prefill_rows=1`) | Accelerated (`92b65ebef`, Metal KV rings + `chunk=64`) | Improvement |
| --- | --- | --- | --- |
| Short chat (29 tok, `17*23`) | `3.10 tok/s` prefill (`9.36 s` TTFT), `16.31 tok/s` decode | **`34.85 tok/s` prefill (`0.832 s` TTFT)**, **`16.63 tok/s` decode** | Exact greedy match (`391`) |
| ~500-tok cold needle | `505 tok`: `13.13 tok/s` prefill (`38.47 s` TTFT), `9.76 tok/s` decode, `564.85 / 1,026.59 mJ/tok` GPU/Total prefill, `661.64 / 1,367.52 mJ/tok` decode | `471 tok`: **`59.59 tok/s` prefill (`7.903 s` TTFT)**, **`16.52 tok/s` decode**, **`298.14 / 438.29 mJ/tok`** GPU/Total prefill, **`584.23 / 948.04 mJ/tok`** decode | **`4.54×` prefill**, **`1.69×` decode**, **`1.89×` lower GPU / `2.34×` lower total prefill energy**; exact needle |
| 2K cold needle (`1,968 tok`) | *(CPU attention `O(N²)` collapse)* | **`59.15 tok/s` prefill (`33.27 s` TTFT)**, **`16.36 tok/s` decode** (`63.23 ms` ITL P50), `307.63 / 447.66 mJ/tok` GPU/Total prefill, `0.618 GiB` `phys_footprint` | **Flat throughput 512 → 2K**; exact needle |
| Raw `/v1/completions` (64 tok) | — | **`15.85 tok/s`**, ITL **`63.20 / 63.69 / 63.86 ms`** (`0.66 ms` P50–P99 spread, `64/64` SSE chunks) | Flat token-level decode latency |

## Default-Flip Policy and Remaining Qualification Criteria

1. **Qwen3.6-35B-A3B (`FIFI_Q36_METAL`):**
   - **Default-ON (`44a27319d`)** for routed MoE GGUF at `context_limit <= 262,144` on qualified M4 Max (`recommendedMaxWorkingSetSize >= 28 GiB`), with verified `FIFI_Q36_METAL=0` MLX rollback.
   - **Remaining for broader rollout:** Multi-SKU verification (e.g., 16–24 GiB M-series memory-admission and fallback behavior) and broader multi-needle / non-truncated 512K warm Turn 2 quality evaluation before lifting the `<= 262,144` / M4 Max scope guard.
2. **Mellum 2.1 (`FIFI_MELLUM_METAL`):**
   - **Qualified on M4 Max 36 GiB:** 4K (`1,692.9 tok/s` raw prefill, `103–115 tok/s` decode, `9.63 / 9.87 ms` P50/P99 raw ITL), 32K (`1,291.1 tok/s` cold, `0.933 s` / `26.0×` warm T2, `80.4 tok/s` decode), concurrent 3-request burst (`9.71 / 9.76 ms` ITL), mid-prefill (`40.7 ms`) and mid-decode (`39.4 ms`) cancellation recovery, greedy parity, and cold/warm needle accuracy.
   - **Remaining before default-flip:** Explicit default-flip decision by Dan (and multi-SKU check if widening beyond M4 Max).
3. **Inkling 2 Mini (`FIFI_INKLING2_MINI_METAL`):**
   - **Improved (`92b65ebef`):** Resident Metal F16 KV rings + grouped Metal prefill (`chunk = 64`) achieved `4.54×` faster prefill (`59.6 tok/s`, flat to 2K), `1.69×` faster decode (`16.5 tok/s`, `0.66 ms` raw ITL spread), `2.34×` lower total prefill energy, and 100% greedy/needle parity.
   - **Remaining before default-flip:** Further decode frame consolidation (chaining controller + attention + router stages to reduce per-visit CPU/GPU syncs), MLX head-to-head comparison, and concurrency/cancellation gates.
