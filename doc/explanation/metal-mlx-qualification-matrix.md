# Native Metal vs MLX Serving Qualification Matrix (M4 Max)

This document consolidates the live HTTP serving (`enginesrv`) and out-of-band `IOReport` energy qualification measurements for the unified native Metal backend (`family/step` + shared `kernels/metal`) on Apple Silicon, compared against the existing MLX serving path.

On `main`, **Qwen3.6-35B-A3B routed MoE GGUF** (`context_limit <= 262,144`, `44a27319d`), **Mellum 2.1 GGUF** (`context_limit <= 32,768`, `a81853911`), and **qualified Inkling 2 Mini safetensors** (`context_limit <= 262,144` F16 KV, `471fc2d28` → `0d63d8127` → `4b6158601`) are **default-ON** on the qualified Apple M4 Max profile (`MTLDevice.name` contains `"M4 Max"` and `recommendedMaxWorkingSetSize >= 28 GiB`), with explicit rollback via `FIFI_Q36_METAL=0`, `FIFI_MELLUM_METAL=0`, and `FIFI_INKLING2_MINI_METAL=0`. Qwen3.6 512K/YaRN, Mellum 2.1 above `32,768`, Inkling 2 Mini above `262,144` (including 512K with opt-in `FIFI_METAL_INKLING_KV_FORMAT=int8|auto`, `6d61b5ffc`), other Apple Silicon SKUs, unsupported checkpoint formats or geometries (including Inkling GGUF), MLX-only checkpoints, and dense Qwen3.8 remain **default-OFF** (explicit opt-in) with MLX as the default fallback on macOS builds.

## Hardware, Build, and Measurement Method

- **Host:** 32-GPU-core Apple M4 Max, 36 GiB unified memory (`MTLDevice.recommendedMaxWorkingSetSize = 31.0 GiB`, measured FP16/FP32 `simdgroup_multiply_accumulate` hardware roofline `12.76 TFLOP/s`), macOS 26.5.2.
- **Architecture:** Shared `family/step` runner (`MetalStepRunner` + `MetalTokenStepper`) over shared `kernels/metal` (`attn_prefill_dsplit_q16_d128` for `d=128`, `attn_prefill_dsplit_q8_d256` for `d=256`, 3-tier FP32 MMA `dense_gemm` in `d7d754038`, 64/128-split FlashDecoding, zero-copy `mmap` GGUF weights) and shared `SerialDecode` executor with optional warm prefix reuse. Inkling 2 Mini uses `CpuForward::enable_metal` with 48 persistent Metal relative-attention KV rings (40 local SWA F16 + 8 global F16 by default, or opt-in Int8 global KV in `6d61b5ffc`), GPU-resident multi-row prefill (`InklingResidentPrefill`, `0d63d8127`, default-ON, cutting host syncs per chunk from 288 to 49 with expert-grouped quantized MoE and Q-tiled relative attention from `13c320b43`), and single-frame resident Metal decode (`inkling_metal_decode.rs`, encoding all 48 visits + `final_hidden` + `lm_head` + `softcap` into one `MetalFrame` with one GPU sync per token; `FIFI_METAL_INKLING_RESIDENT_DECODE=0` opt-out).
- **Telemetry:** Out-of-band `IOReport` GPU/CPU/DRAM/total energy integration and `proc_pid_rusage` (`phys_footprint`) sampled alongside live streaming SSE requests against `/v1/chat/completions` and `/v1/completions`.
- **Memory Accounting Note:** Both `metal_live_mib` (all resident Metal buffers including zero-copy `mmap` weights, KV cache, and scratch) and `phys_footprint` (`proc_pid_rusage`, which excludes clean file-backed `mmap` pages) are reported separately.

## Integration and Qualification Status

Merged, measured, qualified, and enabled-by-default are tracked as separate states:

| Family / Feature | Env Flag | Merged on `main` | Measured in Live Serve | Qualified | Enabled by Default |
| --- | --- | --- | --- | --- | --- |
| Qwen3.6-35B-A3B (`qwen3_6_35b_a3b`) — `<= 262,144` routed MoE GGUF | `FIFI_Q36_METAL` (`0` = MLX rollback) | Yes (`5de6a87c8`, `1f6d70795`, `12a884c5d`, `4eba3a066`, `028286ce4`, `44a27319d`) | Yes (4K, 32K, 128K, 250K, concurrent, cancel, rollback) | Yes (M4 Max `>= 28 GiB` working set, Q4_K_M; broader SKU & quality suite pending) | **Yes** (`44a27319d`, qualified M4 Max `<= 262,144` only; `FIFI_Q36_METAL=0` rolls back to MLX) |
| Qwen3.6-35B-A3B — 512K YaRN (`factor=2.0`) | `FIFI_Q36_METAL=1`, `FIFI_STEP_YARN_FACTOR=2.0` | Yes (`12a884c5d`, `028286ce4`) | Yes (493K cold + 494K warm T2) | Partial (cold needle exact; warm T2 reused 99.6% but hit 64-tok cap mid-think; single-needle only) | No (default-OFF; explicit opt-in) |
| Mellum 2.1 (`mellum2_1`, 12B-A2.5B-Thinking-Q8_0) — `<= 32,768` GGUF | `FIFI_MELLUM_METAL` (`0` = rollback) | Yes (`3a0fbda87`, `a81853911`) | Yes (short, 4K cold/warm, concurrent burst, cancel, 32K cold/warm, default-on & rollback live gates) | Yes (M4 Max `>= 28 GiB` working set: 4K + 32K cold/warm, concurrency, cancellation, greedy parity, needles) | **Yes** (`a81853911`, qualified M4 Max `<= 32,768` only; `FIFI_MELLUM_METAL=0` rolls back; `> 32,768` / other SKUs require `FIFI_MELLUM_METAL=1`) |
| Inkling 2 Mini (`inkling2_mini`, safetensors) — `<= 262,144` F16 | `FIFI_INKLING2_MINI_METAL` (`0` = MLX rollback) | Yes (`3a0fbda87`, `92b65ebef`, `5e39d164e`, `471fc2d28`, `13c320b43`, `d7d754038`, `0d63d8127`, `4b6158601`) | Yes (short through 256K F16 + 512K Int8 harnesses, GPU-resident prefill `4.39×` cold / `4.08×` warm speedup over pre-resident Metal, matched MLX, concurrent burst, cancel, stability) | **Yes** (M4 Max `>= 28 GiB` working set, `<= 262,144` F16: 100% greedy, full-vocab KLD & needle parity, concurrency, cancellation, zero live Metal drift) | **Yes** (`471fc2d28` → `4b6158601`, qualified M4 Max `<= 262,144` F16 safetensors; `FIFI_INKLING2_MINI_METAL=0` rolls back to MLX; `> 262,144` / 512K Int8, other SKUs, or GGUF stay opt-in) |
| Inkling 2 Mini — Metal warm prefix reuse (KV-ring snapshot/restore) | `FIFI_INKLING2_MINI_METAL_PREFIX_REUSE` (`0` = rollback) + `prefix_reuse: true` | Yes (`a233c9aa4`, `af32aa0fe`, `0a24f8a5f`, `24c16d91a`, `4b6158601`) | Yes (1K–32K cold/warm, `4.08×` faster warm suffix with GPU-resident prefill, `COLD == WARM1 == WARM2` parity, concurrent multi-session, cancel, 12× evict cycles, 256K ceiling promotion) | **Yes** (M4 Max `<= 262,144`: `334.4×` 32K warm speedup pre-resident + `4.08×` resident boost, bit-exact parity, zero cross-session bleed, zero footprint drift) | **Yes** (`24c16d91a` → `4b6158601`, qualified M4 Max `<= 262,144` when `prefix_reuse: true` is configured; `FIFI_INKLING2_MINI_METAL_PREFIX_REUSE=0` disables; `> 262,144` or other SKUs require `=1`) |
| Inkling 2 Mini — 512K Int8 global KV (`FIFI_METAL_INKLING_KV_FORMAT=int8\|auto`) | `FIFI_INKLING2_MINI_METAL=1`, `FIFI_METAL_INKLING_KV_FORMAT=int8` | Yes (`6d61b5ffc`) | Yes (F16 vs Int8 KLD parity & populated 64K/128K/256K/512K harnesses; ~27.5 GiB at 512K vs 34.2 GiB F16) | Partial (populated harness & KLD parity landed; full live 512K soak pending) | No (default-OFF; `f16` stays default through 256K) |

### Default-On Verification (`44a27319d`, `a81853911`, `471fc2d28`, `24c16d91a`, `0d63d8127`, `4b6158601`, M4 Max)

Live verification on M4 Max confirmed all selection and rollback rules:
- **Qwen3.6 (`44a27319d`):**
  - Unset `FIFI_Q36_METAL` on Qwen3.6 routed MoE GGUF at `context_limit = 32,768` auto-selected native Metal (`selection=default-on`, `0.34 s` warm load).
  - `FIFI_Q36_METAL=0` logged explicit rollback and entered the MLX backend.
  - Unset `FIFI_Q36_METAL` at `context_limit = 524,288` did not auto-promote to Metal.
  - MLX-only checkpoints stayed on MLX by default.
- **Mellum 2.1 (`a81853911`):**
  - Unset `FIFI_MELLUM_METAL` at `context_limit = 32,768` auto-selected native Metal (`selection=default-on [qualified M4 Max; set FIFI_MELLUM_METAL=0 to disable]`, `0.31 s` warm load, HTTP 200 exact response).
  - `FIFI_MELLUM_METAL=0` at `context_limit = 32,768` refused native Metal with `disabled by FIFI_MELLUM_METAL=0`.
  - Unset `FIFI_MELLUM_METAL` at `context_limit = 65,536` did not auto-promote (`above 32,768 context requires FIFI_MELLUM_METAL=1`).
- **Inkling 2 Mini (`471fc2d28` → `0d63d8127` → `4b6158601`):**
  - Unset `FIFI_INKLING2_MINI_METAL` on qualified safetensors auto-selects native Metal up to `context_limit <= 262,144` (`256K` F16 KV, promoted from the initial `32,768` cap in `4b6158601`), with GPU-resident multi-row prefill (`FIFI_METAL_INKLING_RESIDENT_PREFILL`, `0d63d8127`), grouped MoE + Q-tiled relative attention (`13c320b43`), and 3-tier MMA dense GEMM (`d7d754038`) all default-ON (`4.39×` cold TTFT and `4.08×` warm-restore speedups over the earlier `5e39d164e` Metal baseline, 64/64 full-vocab KLD greedy parity).
  - `FIFI_INKLING2_MINI_METAL=0` logs explicit rollback and serves via MLX with character-exact greedy parity against default-on Metal.
  - Unset `FIFI_INKLING2_MINI_METAL` above `262,144` (such as `524,288`) stays on MLX unless `FIFI_INKLING2_MINI_METAL=1` (with `FIFI_METAL_INKLING_KV_FORMAT=int8|auto` to fit 512K inside the 31 GiB working set).
  - Unset `FIFI_INKLING2_MINI_METAL` on a GGUF checkpoint directory does not promote to Metal (retains MLX default).
- **Inkling 2 Mini Metal warm prefix reuse + Qwen3.6/Mellum 2.1 regressions (`24c16d91a` → `4b6158601`):**
  - `prefix_reuse: true` with env unset now auto-arms `FIFI_INKLING2_MINI_METAL_PREFIX_REUSE` across the full qualified `context_limit <= 262,144` M4 Max envelope (`FIFI_INKLING2_MINI_METAL_PREFIX_REUSE=0` rolls back cleanly; omitted `prefix_reuse` config key stays `false`).
  - **Qwen3.6-35B-A3B** (`32,768`, `prefix_reuse: true`, default-on Metal): 4K warm Turn 2 reused `3,072` tokens (`4.30×` speedup, exact needle); unrelated prompt `reused_tokens = 0` (`391`).
  - **Mellum 2.1** (`32,768`, `prefix_reuse: true`, default-on Metal): 4K warm Turn 2 reused `3,072` tokens (`5.20×` speedup, exact needle); unrelated prompt `reused_tokens = 0` (`391`).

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

## Unified Metal Serving: Mellum 2.1 (`3a0fbda87`, default-ON `a81853911`)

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

## Unified Metal Serving: Inkling 2 Mini (`3a0fbda87` → `92b65ebef` → `5e39d164e`, default-ON `471fc2d28`)

Inkling 2 Mini's native Metal path evolved in two stages over the initial CPU-attention hybrid baseline (`3a0fbda87`):
1. **Resident Metal KV rings + grouped prefill (`92b65ebef`):** Replaced single-row CPU attention with 48 persistent Metal F16 relative-attention KV rings (`kernels/metal/resident/relative_attention`, `metal_live_mib`: `18,622.5 → 18,928.3 MiB`, `129` buffers) and visit-major grouped Metal prefill (`prefill_metal_grouped`, `chunk = 64`).
2. **Single-frame resident Metal decode (`5e39d164e`):** Encoded all 48 visits (prelude, 3 core passes, suffix), `final_hidden`, `lm_head`, and `softcap_in_place` into **one `MetalFrame`** (`1` GPU sync per decoded token instead of `241`, adding `171.9 MiB` to `metal_live_mib`: `19,100.2 MiB` / `18.65 GiB`, `746` buffers, with `FIFI_METAL_INKLING_RESIDENT_DECODE=0` opt-out). Reused shared `kernels/metal/resident/*` primitives (`depth_attention`, `relative_prep`, `relative_attention`, `short_conv`, `router`, `rms_norm`, `softcap`, `dense_gemv`, `fp_quant_matvec`), lifting decode by **`1.90×–1.94×`** over `92b65ebef` (`16.36 → 31.12 tok/s` at 2K; `15.85 → 30.77 tok/s` raw), lowering CPU decode power from `1.61 W` to `0.63 W`, and sustaining `100.0%` GPU decode utilization.

### Matched Metal (`5e39d164e`) vs MLX Head-to-Head Comparison (M4 Max)

Both backends served the identical `inkling2-mini` safetensors checkpoint (`context_limit = 4,096`) through `enginesrv` with identical prompts, `temperature = 0`, and `IOReport` energy telemetry (`FIFI_INKLING2_MINI_METAL=0` on `--features native-metal,native-mlx` vs `FIFI_INKLING2_MINI_METAL=1`):

| Workload | Matched MLX (`FIFI_INKLING2_MINI_METAL=0`) | Native Metal Single-Frame (`5e39d164e`) | Native Metal vs MLX |
| --- | --- | --- | --- |
| Short chat (`29 tok`, `17*23`) | `3.61 tok/s` prefill (`8.026 s` TTFT), `4.73 tok/s` decode, `138.3 / 2,029.4 mJ/tok` prefill, `106.4 / 1,930.1 mJ/tok` decode, `12.738 GiB` `phys_footprint` | **`38.77 tok/s` prefill (`0.748 s` TTFT)**, **`32.14 tok/s` decode**, **`329.5 / 485.4 mJ/tok`** prefill, **`523.0 / 790.1 mJ/tok`** decode, **`0.990 GiB` `phys_footprint`** | **`10.73×` prefill**, **`6.80×` decode**, **`4.18×` lower total prefill / `2.44×` lower total decode energy**; exact greedy match (`391`) |
| ~500-tok cold needle (`471 tok`) | `4.74 tok/s` prefill (`99.362 s` TTFT), `3.89 tok/s` decode (`265.82 ms` P50), `125.4 / 1,860.6 mJ/tok` prefill, `129.3 / 2,231.9 mJ/tok` decode, `16.520 GiB` `phys_footprint` | **`60.57 tok/s` prefill (`7.776 s` TTFT)**, **`31.63 tok/s` decode** (`32.69 ms` P50), **`307.4 / 446.6 mJ/tok`** prefill, **`542.3 / 816.5 mJ/tok`** decode, **`1.023 GiB` `phys_footprint`** | **`12.78×` prefill**, **`8.14×` decode**, **`4.17×` lower total prefill / `2.73×` lower total decode energy**; exact needle on both |
| 2K cold needle (`1,968 tok`) | `3.53 tok/s` prefill (`557.813 s` TTFT), `2.99 tok/s` decode (`345.33 ms` P50), `136.4 / 2,274.9 mJ/tok` prefill, `133.7 / 2,698.6 mJ/tok` decode, `16.840 GiB` `phys_footprint` | **`59.57 tok/s` prefill (`33.035 s` TTFT)**, **`31.12 tok/s` decode** (`33.21 ms` P50), **`316.3 / 456.0 mJ/tok`** prefill, **`556.8 / 836.8 mJ/tok`** decode, **`1.025 GiB` `phys_footprint`** | **`16.89×` prefill**, **`10.41×` decode**, **`4.99×` lower total prefill / `3.22×` lower total decode energy**, **`16.43×` lower `phys_footprint`**; exact needle on both |
| Raw `/v1/completions` (`64 tok`) | `5.18 tok/s`, ITL `191.67 / 204.64 / 206.04 ms` (`14.37 ms` spread), `135.2 / 1,964.8 mJ/tok` decode, `16.970 GiB` `phys_footprint` | **`30.77 tok/s`**, ITL **`32.49 / 32.69 / 32.71 ms`** (**`0.22 ms` spread**, `64/64` SSE chunks), **`551.7 / 829.4 mJ/tok`** decode, **`0.727 GiB` `phys_footprint`** | **`5.94×` decode**, **`6.30×` lower P99 ITL**, **`2.37×` lower total decode energy** |

- **Metal progression (`3a0fbda87` → `92b65ebef` → `5e39d164e`):**
  - ~500-tok cold needle prefill: `13.13 → 59.59 → 60.57 tok/s` (**`4.61×`** total speedup over `3a0fbda87`).
  - ~500-tok cold needle decode: `9.76 → 16.52 → 31.63 tok/s` (**`3.24×`** total speedup over `3a0fbda87`; **`1.91×`** from single-frame decode).
  - 2K cold needle decode: `16.36 → 31.12 tok/s` (**`1.90×`**; total decode energy `976.62 → 836.82 mJ/tok`, **`1.17×` lower**).
  - Memory footprint: Metal `metal_live_mib = 19,100.2 MiB` (`18.65 GiB`, `746` buffers at `context_limit = 4,096`) and `19,996.2 MiB` (`19.53 GiB`, `746` buffers at `context_limit = 32,768`, `63.0%` of M4 Max's `31.0 GiB` working set), with peak `phys_footprint = 1.025–1.904 GiB`, versus MLX peak `phys_footprint = 16.840–16.970 GiB` at 4K.

### Full M4 Max Serving Qualification Through 32K (`d45b359bf`, `context_limit = 32,768`)

All operational and long-context gates ran inside `enginesrv` (`FIFI_INKLING2_MINI_METAL=1`, `context_limit = 32,768`, warm load `0.28–0.36 s`, `metal_live_mib = 19,996.2 MiB` / `19.53 GiB`, `746` buffers):

- **Core serving gates (all passed):**
  - **Concurrent 3-request burst** (`2,386 tok` long needle + 2× queued short): `49.66 s` total, `59.08 tok/s` long prefill (`40.38 s` TTFT), `30.49 tok/s` decode (`33.28 / 33.40 ms` P50/P95), exact needle retrieval, 100% greedy match on both queued short requests (`45.90 s` / `47.86 s` TTFT).
  - **Mid-prefill TCP abort:** 4K prefill hard-closed at `t = 2.5 s` before first SSE data; **`1.14 s`** recovery after abort (at the active 64-token chunk boundary), `3.14 s` queued TTFT, `/health = 200`, 100% greedy match on queued and follow-up requests (`0.58 s` follow-up TTFT).
  - **Mid-decode TCP abort:** Streaming decode aborted after `8` SSE chunks; **`0.59 s`** recovery TTFT, `/health = 200`, 100% greedy match on follow-up.
  - **Repeated-request stability (6× alternating short & 512-tok):** 100% HTTP 200 and greedy match, zero latency or memory drift (`peak_phys_gib = 1.610–1.612 GiB`; short TTFT `0.561–0.562 s`).
- **Log-scaling boundary cross-path parity (`9,612 tok > log_scaling_n_floor = 8,192`):**
  - Single-frame resident Metal decode (`30.24 tok/s`, 2× repeat exact) matched host-orchestrated decode (`FIFI_METAL_INKLING_RESIDENT_DECODE=0`, `16.27 tok/s`, where host `cpu_attention.rs` computes `query_scale`) **character-for-character (`221/221` chars across all 64 generated tokens)** with exact needle retrieval on both paths.

| Workload (`context_limit = 32,768`) | Prompt Tokens | TTFT (s) | Prefill (tok/s) | Decode (tok/s) | True ITL P50 / P95 / P99 (ms) | Prefill Energy GPU / Total (mJ/tok) | Decode Energy GPU / Total (mJ/tok) | Peak `phys_footprint` (GiB) | Outcome |
| --- | ---: | ---: | ---: | ---: | --- | --- | --- | ---: | --- |
| 4K cold needle (`/v1/chat/completions`) | 3,959 | 67.84 | 58.36 | 30.17 | 33.57 (P50) | 321.9 / 460.7 | 580.5 / 865.6 | 1.904 | Exact needle |
| Raw 4K (`/v1/completions`, `64/64` chunks) | 4,692 | 80.37 | 58.38 | 29.77 | **33.65 / 33.79 / 33.85** (`0.20 ms` spread) | 324.1 / 462.9 | 578.1 / 864.3 | 1.894 | `99.98%` GPU active |
| 8K cold needle (`/v1/chat/completions`) | 7,862 | 137.54 | 57.16 | 30.19 | 34.05 (P50) | 335.7 / 478.2 | 587.4 / 873.5 | 1.614 | Exact needle |
| 16K cold needle (`> 8,192` floor) | 15,421 | 278.76 | 55.32 | 29.04 | 34.87 (P50) | 350.0 / 499.9 | 630.7 / 934.2 | 1.617 | Exact needle |
| Raw 16K (`/v1/completions`, `64/64` chunks) | 15,912 | 288.95 | 55.07 | 28.66 | **34.96 / 35.06 / 35.08** (`0.12 ms` spread) | 354.3 / 503.6 | 642.0 / 946.0 | 1.618 | `99.61%` GPU active |
| 32K cold needle (`/v1/chat/completions`) | 30,338 | —* | —* | 27.97 | 36.11 (P50) | —* | 660.1 / 984.7 | 1.666 | Exact needle (~18K back) |
| **Raw 32K (`/v1/completions`, `64/64` chunks)** | **30,861** | **597.18** | **51.68** | **27.72** | **36.04 / 36.47 / 37.37** (`1.34 ms` spread) | **370.8 / 585.5** | **674.4 / 1,000.6** | **1.638** | Solo; `97.8%` / `99.2%` GPU active |

\*The 32K cold-needle prefill overlapped ~11 min with another lane's concurrent Metal job (`46.6%` GPU active during prefill; decode ran solo at `99.8%` GPU active and retrieved the exact needle). Solo uncontended 32K prefill throughput and energy are characterized by the immediately following raw 32K run (`51.68 tok/s`, `597.18 s`, `97.8%` GPU active).

### Warm Prefix Restoration (`a233c9aa4` → `0a24f8a5f`, default-ON `24c16d91a` within qualified M4 Max `<= 32,768`)

Commit `a233c9aa4` wires Inkling 2 Mini's Metal KV rings (`RelativeKvFormat::F16`, widened losslessly F16 ↔ F32 into canonical `step-state-v2` `PrefixState` snapshots with zero persistent host-KV duplication) into the shared `SerialDecode::with_reuse_limits` + `metal_prefix_reuse_budget` path (`entries=2`, `max_kept_mib=2,371.7`, `budget_mib=11,491.8` at `context_limit = 32,768`, `metal_live_mib = 19,996.2 MiB` / `19.53 GiB`, `746` buffers, `0.28–0.29 s` warm load). Commit `0a24f8a5f` adds `SerialDecode::with_blocks_per_lineage()` across native Metal executors so concurrent conversations keep independent rolling `SaveKind::Block` checkpoints within the configured LRU entry cap instead of clobbering one another. Commit `af32aa0fe` adds opt-in `FIFI_PREFIX_RESTORE_TIMING=1` telemetry (default-OFF) splitting prefix match from state unpack and GPU upload. Commit `24c16d91a` promotes Inkling 2 Mini Metal warm prefix reuse to **default-ON** whenever `prefix_reuse: true` is configured within the qualified M4 Max (`>= 28 GiB` working set) and `context_limit <= 32,768` envelope, preserving `FIFI_INKLING2_MINI_METAL_PREFIX_REUSE=0` rollback, the unchanged `prefix_reuse` config default (OFF), and opt-in `=1` gating outside the qualified envelope.

| Context (`context_limit = 32,768`) | Turn 1 Cold TTFT (s) | Turn 2 Warm TTFT (s) | TTFT Speedup | Reused / Total Prompt Tokens | Cold → Warm Prefill Energy GPU / Total (mJ/tok) | Warm Decode (tok/s) | Peak `phys_footprint` Cold → Warm (GiB) | Warm Turn 2 Outcome |
| --- | ---: | ---: | ---: | --- | --- | ---: | --- | --- |
| 4K (partial reuse, `a233c9aa4`) | 68.743 (`69.346` cold T2) | **17.013** | **4.04×** (**4.08×** vs cold T2) | 3,072 / 4,030 (76.2%) | 326.56 / 466.34 → **80.47 / 114.22** (**4.06×** / **4.08×** lower) | 30.22 | 2.634 → **2.357** | Exact needle; **`COLD == WARM1 == WARM2`** |
| 4K (aligned block, `0a24f8a5f`) | 73.265 | **2.839** | **25.81×** | 4,096 / 4,235 (96.7%) | — | 30.1 | — | Exact needle |
| 16K (`> 8,192` floor, 15× SWA wrap) | 278.176 (`281.512` timed) | **1.886** (`2.638` timed) | **147.51×** (`106.71×` timed) | 15,360 / 15,431 (99.5%) | 354.89 / 504.94 → **1.92 / 2.91** (**184.8×** / **173.5×** lower) | 29.11–29.35 | 3.908 → **3.175** (`4.695` dual-entry) | Exact needle |
| **32K (`> 8,192` floor, 30× SWA wrap)** | **586.448** (`584.902` cold T2) | **1.749** (`1.525` W2) | **335.3×** (**334.4×** vs cold T2; **384.6×** W2) | **30,720 / 30,763 (99.86%)** | **383.32 / 543.60 → 0.69 / 1.13** (**555.5×** / **481.1×** lower) | **28.29** (`28.25` cold) | 1.917 (cold) / 5.864 → **6.645–6.646** (16K+32K resident) | Exact needle (~18.5K back); **`COLD == WARM1 == WARM2`** bit-exact |

#### Prefix Match vs GPU-State Restore Timing Scaling (`FIFI_PREFIX_RESTORE_TIMING=1`, `0a24f8a5f`)

| Reused Prefix | Packed Snapshot Size | Prefix Match (`match_us`) | Snapshot Unpack (`unpack_us`) | Metal Ring Upload (`gpu_write_us`) | Total `put_back` | Suffix Prefill | Turn 1 Save (`gpu_read` + `pack`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 1,024 tok (1K) | 387.3 MiB | **2 µs** | 50.0 ms | 31.9 ms | 87.8 ms | 12,432 ms (718 tok) | 118–146 ms (`46.7–58.5` + `64.3–70.1` ms) |
| 4,096 tok (4K) | 579.6 MiB | **6 µs** | 94.6 ms | 51.7 ms | 186.4 ms | 2,653 ms (139 tok) | ~220 ms |
| 15,360 tok (16K) | 1,283.6 MiB | **13 µs** | 218.8 ms | 129.3 ms | 394.7 ms | 2,244 ms (108 tok) | 510.9 ms (`214.3` + `256.6` ms) |
| **30,720 tok (32K)** | **2,243.6 MiB** | **8–10 µs** | **236.2–410.9 ms** | **182.7–229.9 ms** | **453.7–674.7 ms** | **1,071–1,074 ms** (43 tok) | **981.6 ms** (`397.0` + `499.1` ms; `0.17%` of cold prefill) |

- **Scaling characterization:** Prefix matching is effectively constant (`2–13 µs` through 32K). State restoration scales linearly with packed snapshot bytes (constant `339 MiB` base for the 40 local SWA rings capped at 1,024 rows plus `+65.5 KiB/row` across the 8 global rings, restoring at `~3.5–5.0 GB/s` effective unpack+F32→F16+Metal-write throughput), totaling `454–675 ms` at 32K versus `585 s` cold recomputation.

#### Full 5-Gate Prefix-Reuse Qualification Summary (M4 Max, `0a24f8a5f`, `context_limit = 32,768`)

1. **Gate 1 — 32K warm continuation:** `30,720 / 30,763` reused (`99.86%`), `584.902 s → 1.749 s` (`334.4×` vs cold T2; `1.525 s` / `384.6×` on repeat), exact needle ~18.5K back, **`COLD == WARM1 == WARM2`** character-for-character greedy parity, `555.5×` lower GPU prefill energy per token.
2. **Gate 2 — Concurrent sessions:** Session A (`1,568 tok`), Session B (`1,567 tok`), and queued short request (`437`) ran concurrently (`saves = 2`); interleaved concurrent warm Turn 2 requests for A and B both restored independently (`reused = [1024, 1024]`), returned their own needles with zero cross-session contamination, and matched cold controls (`A2 == COLD`, `B2 == COLD`).
3. **Gate 3 — Mid-prefill cancellation:**
   - *Before first checkpoint (`t = 3.0 s` of `58.2 s` prefill, `completion_tokens = 0`):* `0` saves during abort, `2.194 s` recovery (`/health = 200`, exact `221`), follow-up `reused_tokens = 0`, exact needle.
   - *Mid-tail after completed `1,024` checkpoint (`t = 24.0 s` of `32.2 s` prefill, `completion_tokens = 0`):* only the completed `1,024` checkpoint persisted (zero incomplete tail state), `2.723 s` recovery (`/health = 200`, exact `266`), follow-up `reused_tokens = 1,024`, exact needle, `== COLD`.
4. **Gate 4 — Mid-decode cancellation:** Aborted after `9` decoded tokens; `2.159 s` recovery (`/health = 200`, exact `255`); subsequent Turn 2 warm restores (`reused = 1,024 / 1,024`) returned the exact needle with **`WARM1 == WARM2 == COLD`**.
5. **Gate 5 — Repeated restore/invalidate/evict cycles (12 steps across 3 prefixes `P1`/`P2`/`P3` + unrelated invalidations):** `12/12` exact outputs, verified LRU eviction (`P3` evicts `P1` while keeping `P2`, rebuild of `P1` hits `reused = 0` then restores `1,024` while `P3` stays cached at `1,024`), unrelated invalidations (`reused = 0`, exact `391`), and zero memory drift (`peak_phys_gib = 2.447–2.467 GiB` across all 12 cycles).
- **Unit & GPU coverage:** `metal_f16_ring_snapshot_restore_roundtrips_unwrapped_and_wrapped_gpu` (real M4 Max GPU roundtrip), `inkling_metal_prefix_reuse_defaults_off_and_honors_env_gate`, `serial_decode_with_blocks_per_lineage_keeps_concurrent_sessions_independent`.

## Default-Flip Policy and Remaining Qualification Criteria

1. **Qwen3.6-35B-A3B (`FIFI_Q36_METAL`):**
   - **Default-ON (`44a27319d`)** for routed MoE GGUF at `context_limit <= 262,144` on qualified M4 Max (`recommendedMaxWorkingSetSize >= 28 GiB`), with verified `FIFI_Q36_METAL=0` MLX rollback.
   - **Remaining for broader rollout:** Multi-SKU verification (e.g., 16–24 GiB M-series memory-admission and fallback behavior) and broader multi-needle / non-truncated 512K warm Turn 2 quality evaluation before lifting the `<= 262,144` / M4 Max scope guard.
2. **Mellum 2.1 (`FIFI_MELLUM_METAL`):**
   - **Default-ON (`a81853911`)** for GGUF at `context_limit <= 32,768` on qualified M4 Max (`recommendedMaxWorkingSetSize >= 28 GiB`), with verified `FIFI_MELLUM_METAL=0` rollback and explicit `FIFI_MELLUM_METAL=1` guard above `32,768` or on other SKUs.
   - **Qualification basis:** 4K (`1,692.9 tok/s` raw prefill, `103–115 tok/s` decode, `9.63 / 9.87 ms` P50/P99 raw ITL), 32K (`1,291.1 tok/s` cold, `0.933 s` / `26.0×` warm T2, `80.4 tok/s` decode), concurrent 3-request burst (`9.71 / 9.76 ms` ITL), mid-prefill (`40.7 ms`) and mid-decode (`39.4 ms`) cancellation recovery, greedy parity, and cold/warm needle accuracy.
   - **Remaining for broader rollout:** Multi-SKU check and `> 32,768` qualification before widening scope.
3. **Inkling 2 Mini (`FIFI_INKLING2_MINI_METAL`):**
   - **Default-ON (`471fc2d28` → `0d63d8127` → `4b6158601`)** for qualified Inkling 2 Mini safetensors (`inkling2_loop` / `head_dim = swa_head_dim = 128` fixed-loop geometry) at `context_limit <= 262,144` (`256K` F16 KV) on qualified M4 Max (`recommendedMaxWorkingSetSize >= 28 GiB`), with verified `FIFI_INKLING2_MINI_METAL=0` MLX rollback and explicit guardrails keeping `> 262,144` (including 512K Int8 global KV in `6d61b5ffc`), other SKUs, and unsupported formats/geometries (including GGUF) on the existing default backend unless explicitly opted in.
   - **Qualification basis (`5e39d164e`, `d45b359bf`, `13c320b43`, `d7d754038`, `0d63d8127`, `4b6158601`):** Initial single-frame Metal outperformed matched MLX by `10.73×–16.89×` on prefill, `5.94×–10.41×` on decode, `2.37×–4.99×` on total energy per token, and `16.43×` on `phys_footprint`, and subsequent default-on GPU-resident multi-row prefill (`0d63d8127`) added a further `4.39×` cold TTFT and `4.08×` warm-restore speedup (~`255 tok/s` 4K prefill) with 64/64 full-vocab KLD greedy parity, zero live Metal drift, and verified 256K F16 serving.
   - **Remaining for broader rollout:** Multi-SKU verification, live 512K Int8 global-KV soak qualification, and GGUF/alternate-geometry qualification before widening scope.

## Shared-Architecture Audit and Capability Status

All three native Metal serving families share common admission, selection, device-kernel, and session infrastructure; any family-specific implementation of a shared responsibility is tracked below with justification, capability status, and regression coverage:

| Shared Responsibility | Qwen3.6-35B-A3B | Mellum 2.1 | Inkling 2 Mini | Regression Coverage |
| --- | --- | --- | --- | --- |
| Hardware-gated default-on & rollback (`is_qualified_m4_max_profile`, `probe_metal_device_profile`) | **Shared** (`metal_serve.rs`) | **Shared** (`metal_serve.rs`) | **Shared** (`metal_serve.rs`) | `metal_serve::tests::*` + live M4 Max default-on/rollback gates |
| Working-set admission (`check_metal_working_set_admission`) | **Shared** (`MetalStepRunner::open_gguf_qwen`) | **Shared** (`MetalStepRunner::open_gguf_mellum`) | **Shared** (`start_inkling2_mini_entry` + `inkling2_mini_metal_working_set_estimate`) | `shared_m4_max_profile_and_inkling_working_set_admission`, `metal_working_set_admission_*` |
| Device operations (`kernels/metal/resident/*`, FlashAttention-2 / FlashDecoding) | **Shared** (`kernels/metal`) | **Shared** (`kernels/metal`) | **Shared** (`kernels/metal/resident/*`: `depth_attention`, `relative_prep`, `relative_attention`, `short_conv`, `router`, `rms_norm`, `softcap`, `dense_gemv`, `dense_gemm`, `fp_quant_matvec`) | `kernels::metal::` (`110+` Metal GPU unit tests) |
| HTTP serving, queuing, cancellation (`SerialDecode` + `DecodeSession` + `spawn_engine_noted`) | **Shared** (`warm_and_build_metal_step_executor`) | **Shared** (`warm_and_build_metal_step_executor`) | **Shared** (`SerialDecode` + `DecodeSession` + `spawn_engine_noted(64)`) | Live M4 Max concurrency burst + mid-prefill/mid-decode TCP abort gates |
| Step orchestration (`MetalStepRunner` vs family-specific) | **Shared** (`MetalStepRunner` GGUF recipe) | **Shared** (`MetalStepRunner` GGUF recipe) | **Family-specific** (`CpuForward::enable_metal` + `inkling_metal*.rs`)* | `family::inkling2::`, `family::step::`, `> 8,192` cross-path parity & 32K–256K live gates |
| Warm prefix reuse (`SerialDecode::with_reuse_limits` + `with_blocks_per_lineage` + `metal_prefix_reuse_budget`) | **Shared** (qualified 4K–250K; 512K partial) | **Shared** (qualified 4K–32K, `0.0 MiB` state) | **Shared (default-ON within qualified M4 Max `<= 262,144` when `prefix_reuse: true`)** (`a233c9aa4`, `0a24f8a5f`, `24c16d91a`, `4b6158601`; `FIFI_INKLING2_MINI_METAL_PREFIX_REUSE=0` rollback) | `metal_f16_ring_snapshot_restore_roundtrips_unwrapped_and_wrapped_gpu`, `inkling_metal_prefix_reuse_policy_table`, `inkling_metal_prefix_reuse_precedence_and_rollback`, `serial_decode_with_blocks_per_lineage_keeps_concurrent_sessions_independent` |

- **\*Justification (Inkling 2 Mini orchestration):** Inkling 2 Mini uses a 24-stored-layer / 48-visit looped topology (`core_start = 6..18 × 3` passes) with cross-pass low-rank depth-attention controllers, mixed-dtype safetensors (BF16 dense + NVFP4/MXFP8 routed experts), relative-position attention with per-head dynamic short-conv taps, and logarithmic query scaling past `8,192`. All GPU compute reuses shared `kernels/metal/resident/*` operations inside a single `MetalFrame` per decode token; only the looped safetensors schedule stays in `inkling_metal*.rs` until `StepGraph` adds looped mixed-dtype safetensors recipes.
