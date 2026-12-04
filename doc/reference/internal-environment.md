# Internal and experimental environment variables

These variables control diagnostics, tracing, un-qualified kernel experiments, and test harnesses.
For supported user-facing variables, see [Environment variables](environment.md).
The lifecycle status of every switch, and the promotion path of every default-off
optimization, is in [optimization-switch-lifecycle.md](optimization-switch-lifecycle.md).

## Build and CUDA diagnostics

| Variable | Default | Meaning |
| --- | --- | --- |
| `FIFI_CUDA_ATTN_PREFILL_TURING` | off | `1` enables the typed half-precision Turing pilot arm (`sm75`, not device-qualified). Read once per process. |
| `FIFI_CUDA_ATTN_PREFILL_ADAPT` | `0` | Experimental FP16 prefill attention selection (`0` or `1`). Uses device shared-memory and thread limits. Not qualified across RTX 20–50 series. |
| `FIFI_CUDA_EXACT_TRANSCENDENTALS` | on | Default on: selects `GdnL2::AddEps` on Qwen3.6 prefill scans and routes decode `gdn_conv`, `gdn_delta`, and `swiglu_q8` to in-house IEEE `expf` kernels. Set `0`/`false`/`off`/`no` to restore legacy fast-math/MaxEps behavior. Read once per process. |
| `FIFI_CUDA_Q8_1_ROUNDED` | on | Default on: routes decode `block_q8_1` producers (`quantize_q8_1`, `add_rmsnorm_q8`, `swiglu_q8`, `block_ops`) to fp16-scale-consistent quantization with rounded `ds.y = d * sum(q)`. Set `0`/`false`/`off`/`no` to restore legacy `sum(x)`. Read once per process. |
| `FIFI_CUDA_DECODE_DQ_ROLES` | `attn_q,attn_k,attn_v,attn_qkv,attn_gate,ssm_alpha,ssm_beta` | Comma-separated projection roles (`attn_q`, `attn_k`, `attn_v`, `attn_output`, `attn_qkv`, `attn_gate`, `ssm_alpha`, `ssm_beta`, `delta_inputs`, `delta_logits`, `all`) routed to FP32-activation `matvec_dq` on 1-row decode (`Q4_K`/`Q6_K`/`Q8_0`). Set `0`, `off`, or `none` to disable. Read once per process. |
| `FIFI_CUDA_POISON_ALLOC` | off (switch) | Debug fill: fills every device allocation from the allocator or cache with `0xFF` in 64 MiB chunks to catch uninitialized reads. |
| `FIFI_KV_DORMANT_RECALL` | off | `1` arms shared dormant KV block residency tracking, sparse/exact recall, and 3-tier spill. Requires `Int8G32` (`q8`) KV format. |
| `FIFI_KV_DORMANT_MODE` | `sparse` | `sparse` runs sketch scoring, top-K selection, and compact hot-slot KV pools; `exact` exercises eviction, GPU zeroing, and full recall before exact `attn_decode_q8`. |
| `FIFI_KV_DORMANT_HOT_BLOCKS` | `64` | High-watermark hot blocks per attention layer (`>= 6`, `128` tokens/block; low watermark is `max(high * 3 / 4, 5)`). |
| `FIFI_KV_DORMANT_TOPK` | `512` | Fixed top-K candidate count per KV head for GPU `sparse_topk` when `FIFI_KV_DORMANT_ADAPTIVE_EVERY=0`. |
| `FIFI_KV_DORMANT_RANK` | `16` | Orthonormal key-sketch projection rank per KV head (`2..=head_dim`) for `sparse_sketch` and `sparse_score`. |
| `FIFI_KV_DORMANT_ADAPTIVE_EVERY` | `8` | Cadence (decode steps) for per-block softmax mass readback (`0` runs exact block mass only on initial post-prefill/restore step). |
| `FIFI_KV_DORMANT_MIN_TOPK` | `128` | Minimum top-K bound for `AdaptiveTopkPolicy`. |
| `FIFI_KV_DORMANT_MAX_TOPK` | `2048` | Maximum top-K bound for `AdaptiveTopkPolicy` and index buffer sizing. |
| `FIFI_KV_DORMANT_TARGET_MASS` | `0.97` | Target candidate probability mass in `(0.0, 1.0]` for `AdaptiveTopkPolicy`. |
| `FIFI_KV_DORMANT_ZERO_EVICTED` | `1` | `1`/`true` zeros GPU KV8 block ranges upon eviction; `0`/`false` keeps stale bytes on GPU. |
| `FIFI_KV_DORMANT_COMPACT_VRAM` | `1` | `1`/`true` compacts `sparse` mode GPU KV buffers into a bounded hot-slot pool past high watermark. |
| `FIFI_KV_DORMANT_PARK_MIB` | `256` | Per-session host RAM `ParkStore` budget in MiB (`FIFI_KV_DORMANT_PARK_KIB` overrides in KiB). |
| `FIFI_KV_DORMANT_NVME_DIR` | unset | Optional local directory for `NvmeSpillFile` `.slab` backing when blocks spill past host `ParkStore`. |
| `FIFI_KV_DORMANT_PEER_DEVICE` | unset | CUDA device ordinal for the secondary peer GPU KV-cache tier (opt-in; unset disables the peer GPU tier). |
| `FIFI_KV_DORMANT_PEER_MIB` | `4096` | Secondary peer GPU KV-cache slab budget in MiB when `FIFI_KV_DORMANT_PEER_DEVICE` is set. |
| `FIFI_STEP_KV_FORMAT` | `q8` on Qwen3.6 and opt-in SenseNova `16/4/256` `LoopStep`; `f16` on all other shared-step families | Selects shared-step attention KV cache format (`q8`/`int8` for `Int8G32`, `f16`/`fp16` for `F16`) on compatible layers (`group` in `{4, 8}`, `head_dim = 256`; other shapes stay on `F16`). Qualified Qwen3.6 (`qwen35moe`) `LoopStep` and opt-in `FIFI_SENSENOVA_CUDA=1` `16/4/256` default to `q8` with explicit `FIFI_STEP_KV_FORMAT=f16` rollback; other model families stay default `f16` until qualified. |
| `FIFI_Q36_SHARED_STEP` | on (eligible single-card configs) | Controls whether Qwen3.6 CUDA serving in `enginesrv` routes to the shared `LoopStep` executor (`family/qwen/cuda/serve.rs`). When unset, eligible single-card configs (including multi-sequence pooled batching) use shared `LoopStep` and specialist-only options (`cuda_devices` > 1, `tiered`, `kv_offload_host_bytes`, config speculation, `gguf_sha256`/`Q36_VERIFY_GGUF_SHA256`, device-first paged KV, or explicit non-Q8 `kv_dtype`) automatically fall back to `QwenResidentStep`. With the on-disk prefix cache effectively on (by the `kv_cache` member, `FIFI_KV_CACHE=1` or `FIFI_KV_CACHE_DIR`, or the build default, in a start that keeps prefixes), the pooled shared step serves with its own disk tier. A start that would keep no disk tier on the shared step (a single session through `max_seqs: 1`, `FIFI_STEP_POOLED_SESSIONS=0` or DFlash2, or dormant KV recall) falls back to `QwenResidentStep`, which writes the cache. Every start logs one line naming the selected path, the reason, and whether disk persistence is active. Setting `1` forces shared `LoopStep` and refuses unsupported options, such a start included, with `BadRequest`. Setting `0` selects `QwenResidentStep`. |
| `FIFI_STEP_POOLED_SESSIONS` | on | Default on: hosts multi-session serving in shared `LoopStep` (`family/qwen/cuda/serve.rs`) via `PooledSessions` (up to `max_seqs`, default 8). Set `0`/`false`/`off`/`no` to fall back to single-session `serial_reuse`. |
| `FIFI_STEP_BATCHED_WINDOW` | on | Default on: runs batched multi-sequence decode windows (up to 16 concurrent sequences per trunk pass) in pooled shared `LoopStep`. Set `0`/`false`/`off`/`no` to time-slice pooled sessions one row at a time. |
| `FIFI_CUDA_FUSED_MOE_SWIGLU` | on | Default on: fuses routed-expert `gate` + `up` + SwiGLU into one `matvec_expert` (`glu_gate`) launch in shared `family::step::moe` on CUDA. Set `0`/`false`/`off`/`no` to fall back to separate `gate`, `up`, and `swiglu_q8` launches. Read once per process. |
| `FIFI_CUDA_BLOCKING_SYNC` | `0` | Opt-in (`0` or `1`; other values refused at startup). `1` requests `cudaDeviceScheduleBlockingSync` before primary CUDA context initialization (preserving non-schedule device flags) and sets `cudaEventBlockingSync` on host-synchronized events, leaving GPU-side stream waits and CUDA Graph edges unchanged. |
| `FIFI_NVML_TELEMETRY` | `0` | Opt-in (`0` or `1`; other values refused at startup). `1` starts a read-only 1 Hz background NVML sampler (`libnvidia-ml.so.1`, off the token hot path, scoped to `CUDA_VISIBLE_DEVICES` when set) exposing per-GPU power, hardware cumulative energy, temperature, utilization, clocks, memory, throttle reasons, and request-level/phase-estimated/timely serving efficiency on `/metrics` and `/v1/slo`. Degrades gracefully if NVML is unavailable. |

## Server and CPU diagnostics

| Variable | Default | Meaning |
| --- | --- | --- |
| `FIFI_CPU_GREEDY_BLOCKS` | on | Default on (`rollback_default_on`): scans host logits >= 256 values in 256-value blocks for greedy sampling (bitwise-identical argmax, lowest-index ties, and non-finite rejection). Set `0`/`false`/`off`/`no` (or any unrecognized value) to roll back to scalar scan. Read once per process. |
| `FIFI_CPU_Q8G_F16C` | on with AVX2 + F16C | Default on when the x86_64 CPU reports AVX2 and F16C (`rollback_default_on`): converts Q4_K binary16 block scales via hardware F16C (bit-identical across all 65,536 binary16 patterns). Set `0`/`false`/`off`/`no` (or any unrecognized value) to roll back to software scale conversion. Read once per process. |
| `FIFI_CPU_Q8G_FAST_QUANT` | on with AVX2 | `1`/`true`/`on` keep integer magnitude reduction for Q8g CPU quantization. Other values fall back to reference. |
| `FIFI_CPU_Q8G_NARROW_SUM` | on with AVX2 | `1`/`true`/`on` accumulate eight Q4_K x Q8g products in 16-bit lanes before widening. Other values use widened sums. |
| `ENGINESRV_SHADOW_BLOCK_LCP` | off (switch) | Read-only observation for the request log: reports the longest common prefix the saved block checkpoint would match. |
| `FIFI_TEST_NATIVE_FAULT` | unset | Qualification seam of the supervised-worker recovery gate (`qualification/native-failed-recovery`), read by `enginesrv` workers: with `n`, the n-th job of this worker process fails before any executor call with a `Backend` error, so the engine latches `native-failed` as a device fault does and a supervised worker exits. Never set outside a qualification harness. |

## Apple Silicon experiments and profiling

| Variable | Default | Meaning |
| --- | --- | --- |
| `FIFI_MLX_REUSE_IDENTITY_RESHAPE` | off | `1` shares a native resident tensor when the requested reshape matches its current dimensions. |
| `FIFI_MLX_GROUPED_IMPORT` | off | `1` sends packed MLX imports (payload, scales, biases) through one grouped import, synchronizing once instead of three times. |
| `FIFI_MLX_EXPERT_READ_RUNS` | automatic | Group adjacent expert slice reads on multi-row disk-backed paths (`prefill` on, `0` off). |
| `FIFI_MLX_OVERLAP_EXPERT_READS` | automatic | Submit shared expert to Metal before CPU reads routed weights (`1` on, `0` off). |
| `FIFI_MLX_POSITIONED_READS` | automatic | Read local safetensors shard ranges at explicit offsets (`1` on, `0` off). |
| `FIFI_FLASH_NEXT_MLX_SPARSE_PREFILL` | off | `1` batches up to 8 sparse Flash-Next MLX prompt rows when chunked prefill has leftover workspace. |
| `FIFI_FLASH_NEXT_MLX_CAPACITY_KV` | off | `1` appends QSA keys, values, and index keys to geometrically grown Metal buffers. |
| `FIFI_FLASH_NEXT_MLX_STREAM_TIMING` | off | `1` logs logical expert-read, page-import, and MLX wait counters per Flash-Next forward in qualification builds. |
| `FIFI_Q36_MLX_DISK_DENSE_FFN` | off | `1` stages Qwen3.8 dense gate, up, and down matrices one layer at a time under MLX device sizing. |
| `FIFI_Q36_MLX_STREAM_TIMING` | off | `1` logs one timing record per streamed forward in qualification builds. |
| `FIFI_Q36_MLX_EXPERT_TRACE` | off | `1` logs sorted checkpoint expert IDs and logical reads per staged layer for Qwen3.6 MoE. |
| `FIFI_Q36_MLX_FUSE_FINAL_PREFILL` | off | `1` includes the pending prompt token in the last Qwen3.8 dense prefill batch. |
| `Q36_FUSED_DECODE` | off | Opt-in fused decode-middle kernel for Qwen3.6 on Apple Silicon. Read per call. |
| `Q36_PREFILL_QUERY_SLICE` | none | Opt-in query-block rows for F32, BF16, and Q8 composite prefill attention. |
| `Q36_KV_GEOMETRIC` | `0` | `1` doubles attention caches up to context limit instead of fixed steps. Refused with `Q36_SPEC_STEP_WINDOW=2`. |
| `Q36_NO_ACTMUL` (and siblings) | unset | Presence disables individual fused-prefill kernels: `Q36_NO_ACTMUL`, `Q36_NO_ATTNGATE`, `Q36_NO_EMBEDDED`, `Q36_NO_GDNPREP`, `Q36_NO_GDNPOST`, `Q36_NO_MOECOMBINE`. |

## Qwen3.6 on NVIDIA CUDA experiments and diagnostics

| Variable | Default | Meaning |
| --- | --- | --- |
| `Q36_TIERED_KV_ON_DEMAND` | off | `1` funds a small initial K/V cell count on single-card session starts and grows on demand. |
| `Q36_CUDA_KV8_STAGE_CONTEXT` | `1` | `0` limits the FP16 attention staging buffer to 65,536 rows. Specialist `QwenResidentStep` only: the shared `LoopStep` route has no context staging and refuses an explicit value at start (`FIFI_Q36_SHARED_STEP=0` selects the specialist). |
| `Q36_CUDA_KV8_FIXED_ADMISSION` | `1` | `0` uses the older chunk-sizing ladder instead of shrinking the prefill stage step by step. `0` is specialist-only: the shared `LoopStep` route admits against one fixed reserve by construction, so it accepts `1` (one start line says so) and refuses `0`. |
| `Q36_CUDA_CPF_STAGE_128K` | `1` | Above 131,072 tokens, stages a 131,072-row buffer (256 MiB) when it fits. `0` starts at 32,768 rows and halves down. Specialist `QwenResidentStep` only: the shared `LoopStep` route has no staged split and refuses an explicit value at start. |
| `Q36_CUDA_STATE_ONLY_PREFIX` | on | Any value other than `1` turns off the GPU copy of the newest prefix and keeps pinned host copies. |
| `Q36_CUDA_MIN_FREE_MIB` | admission default | Free-after-load floor (MiB) shared by qualification and server startup. |
| `INFERENCE_CUDA_KV8_ATTN_V_PREFETCH` | `1` | Batched register-V KV8 decode attention kernel (head dim 256, bitwise equal to legacy); set `0` to restore the legacy kernel. |
| `INFERENCE_CUDA_KV8_ATTN_PEAK` | `1` | Disjoint-register key-parallel `uint2` KV8 decode attention kernel (head dim 256, 100% FP32); set `0` to fall back to the bitwise-equal prefetch kernel. Read once per process. |
| `FIFI_GDN_CONV_PREFILL` | on (`32`) | Default on (`32` rows/thread) for DeltaNet chunks >= 64 rows: multi-block causal-conv kernel (`1`, `16`, `32`, or `64`). Set `0` to fall back to `conv_silu_k`. Read once per process. |
| `FIFI_GDN_SCAN_CHUNK` | on (`sm_80+`) | Default on for DeltaNet chunks >= 64 rows on `sm_80+` built architectures: chunk-parallel WY tensor-core scan (`gdn_scan_chunk_k`). Set `0`, `off`, or `false` to fall back to sequential scan. Read once per process. |
| `FIFI_GDN_SCAN_COLS` | off | `8`, `16`, or `32`: value columns per block for DeltaNet prefill scans >= 64 rows. |
| `FIFI_Q36_MMQ_ROUNDED` | on | Default on: packs legacy Qwen3.6 chunked prefill MMQ inputs with `MmqPacking::Rounded`. Set `0` to restore `CpuReference`/`Vendor` packing. Read once per process. |
| `INFERENCE_QWEN36_SPARSE_ATTN` | `0` | `1` arms sparse decode attention (bounded admission, dense fallback). |
| `INFERENCE_CUDA_GDN_FUSE_INPROJ` | `0` | `1` fuses four Q8_0 DeltaNet input projections into one upload and call. |
| `INFERENCE_CUDA_TILED_HEAD` | none | Comma-separated tensor names uploaded in `Tiled` layout for decode-only tiled-head matmul. |
| `INFERENCE_CUDA_MMID_COLS_HINT` | `auto` | Column-block hint for MMID prefill calls (`auto`, `off`/`0`, or integer). |
| `FIFI_Q36_SERVE_PHASE` | off | `1` records per-stage timing events and prints `phase-serve` lines on stderr. |
| `Q36_LAYER_TRACE_DIR` | unset | Layer-trace output directory. Forces EAGER steps in the CUDA decoder. |
| `Q36_P2P_CHUNK` | unset | Experimental multi-device prompt batching (`0` or positive row count). Disables prefix reuse. |
| `Q36_P2P_CHUNK_STAGED` | unset | `1` enables experimental persistent FP16 KV staging per full-attention layer for P2P chunks. |
| `Q36_P2P_GREEDY_READBACK` | `0` | `1` enables experimental multi-card greedy readback of top-two margins. |
| `Q36_P2P_SKIP_PREFILL_HEAD` | `0` | `1` skips unused vocabulary projection for prompt-only feeds on P2P. |
| `Q36_P2P_ASYNC_BROADCAST` | `0` | `1` orders P2P broadcast publishers after consumers with cross-device events. |
| `Q36_P2P_WATERFILL` | `0` | `1` enables experimental bandwidth-waterfill placement planner on P2P. |
| `Q36_P2P_HOST_EXPERT_BYTES` | `0` | Per-card sliced mass moved to pinned host RAM under waterfill (`_0` sets card 0). |
| `Q36_P2P_PREFIX` | `0` | `1` enables experimental prefix save/restore on the card path. |
| `Q36_P2P_SYNC_BROADCAST` | `0` | `1` uses sync broadcasts instead of the peer ring for cross-card MoE reduction. |
| `INFERENCE_CUDA_P2P_RING_MULTIBLOCK` | `0` | `1` enables experimental multi-block peer-ring f32 publishes and reductions above 2,048 values. |
| `Q36_TIERED_TRACE` | off | `1` records routed-projection stream intervals on chunked P2P. Do not use for benchmarks. |
| `Q36_P2P_ROUTER_TRACE` | `0` | `1` reports position, layer, and finiteness counts at the first router fault. Do not use for benchmarks. |
| `Q36_TIERED_PREFIX` | `0` | `1` allows tiered sessions to save and restore prefixes. |
| `Q36_TIERED_PREFIX_EXTRA_BYTES` | unset | Allows a second pageable checkpoint on single-GPU CUDA when `Q36_TIERED_PREFIX=1`. |
| `Q36_TIERED_CHUNK` | `1` | `0` disables chunked prefill for tiered sessions. |
| `Q36_TIERED_COLD_LIMIT` | unset | Experimental cap on cold staging per chunk layer. |
| `Q36_TIERED_COLD_MIN_ROWS` | `1` | Minimum uses in a chunk layer before earning a PCIe transfer. |
| `Q36_TIERED_COLD_SHORT_LIMIT` | unset | Max cold experts staged for chunks below session width. |
| `Q36_TIERED_PREFILL_4096` | `0` | `1` raises a 2,048-row chunk cap to 4,096 for one session. |
| `Q36_TIERED_PREFILL_WARM` | `0` | `1` pre-warms up to four experts after the first >= 64-row chunk. |
| `Q36_TIERED_PROBE` | `0` | `1` times per-layer route wait and token device span during decode. |
| `Q36_TIERED_SPLIT_JOBS` | `0` | `1` splits missed expert jobs across worker threads. |
| `Q36_TIERED_SPLIT_MAX_JOBS` | unset | Experimental cap on split-job dispatch. |

## Flash-Next on NVIDIA CUDA experiments and diagnostics

| Variable | Default | Meaning |
| --- | --- | --- |
| `FIFI_FLASH_NEXT_EXPERT_STATS` | unset | Path to a popularity-profile JSON (`expert_stats` format). Engine key wins. |
| `FIFI_FLASH_NEXT_EXPERT_USAGE_OUT` | unset | Output path for expert-usage dump at shutdown. |
| `INFERENCE_FLASH_NEXT_PROFILE` | unset | `1`/`true`/`on` prints chunk phase profiles and `flash-next feed profile`. Perturbs walls. |
| `INFERENCE_FLASH_NEXT_DRAIN_TICK` | unset | Companion to `INFERENCE_FLASH_NEXT_PROFILE`: syncs step stream at phase boundaries. |
| `INFERENCE_FLASH_NEXT_DISK_PROFILE` | unset | `1`/`true`/`on` emits disk-tier prefill and decode refill profiles at turn boundaries. |
| `INFERENCE_FLASH_NEXT_PREFILL_ROUTE_TRACE` | unset | `1`/`true`/`on` logs union-admit chunk resident experts and router picks. |
| `INFERENCE_FLASH_NEXT_PREFILL_EXACT_GROUPS` | unset | `1`/`true`/`on` groups consecutive rows while their expert union fits the slot budget. |
| `INFERENCE_FLASH_NEXT_PREFILL_WAVE_LAYER` | unset | Zero-based layer or `all` to run expert waves during multi-row prefill. |
| `FIFI_FLASH_NEXT_GGUF` | unset (off) | `1` opts into experimental Flash-Next GGUF (`qwen4exp`) on CUDA (one token per step). |
| `INFERENCE_FLASH_NEXT_GGUF_SERVE` | unset (off) | `1`/`true`/`on` selects the experimental staged GGUF serving path. |
| `FIFI_FLASH_GGUF_QSA_CACHE` | `f16` | QSA cache storage for Flash-Next GGUF decode (`f16`, or `f32` up to 16 rows/step). |
| `INFERENCE_FLASH_NEXT_NGRAM_BULK` | on | `0` forces serial n-gram row reading instead of the 32-thread pool. |
| `INFERENCE_FLASH_NEXT_PLE_DEVICE` | unset | `1` projects Flash-Next PLE embeddings on CUDA when `prefill_rows` > 1. |
| `INFERENCE_FLASH_NEXT_PLE_BATCH` | unset | `1` batches the two PLE host projections per chunk (chunked prefill only). |
| `INFERENCE_EXL3_ROWS_MAX` | `2048` | Raises max shared-prefill rows up to `4096` (unqualified). |
| `INFERENCE_TUNER` | `auto` | `off` prints `mode off (...)` beside in-use tuner values without applying changes. |
| `INFERENCE_FLASH_NEXT_RING_BUDGET` | unset (off) | Byte budget for Flash-Next CUDA prefill expert ring (carved from free VRAM). |
| `FIFI_EXL3_GROUP_SPLIT` | `2` | K split (`2`, `4`, `8`) for host-picked routed and grouped shared-expert EXL3 projections. |
| `FIFI_EXL3_SINGLE_GATHER` | `wide1` | Kernel for single-row EXL3 projections (`off`, `1`, `wide1`, `wide2`, `wide4`). |
| `FIFI_EXL3_DP4A` | on | `0` disables packed byte dot product for EXL3 codebook 2. |
| `FIFI_EXL3_INDEXED_PAIRS` | `20` | Max expert pairs per routed-expert call (`20` or `16`). |
| `FIFI_EXL3_JOBS_REG` | on | `0` runs EXL3 prefill job-table projections on shared-memory kernels. |
| `FIFI_EXL3_JOBS_WARP_ROTATE` | off | `1` rotates job-table input rows with one warp per 128-value group. |
| `FIFI_EXL3_JOBS_PAIR_ROTATE` | off | `1` rotates gate/up input rows of routed experts in one pass. |
| `FIFI_EXL3_CPU_ISA` | `auto` | CPU ISA for host EXL3 experts (`auto`, `avx512`, `avx2`, `scalar`). |

## SenseNova-Loop, Flint, and Nemotron 3.5 diagnostics

| Variable | Default | Meaning |
| --- | --- | --- |
| `FIFI_SENSENOVA_DECODE_GEMM` | unset | `dq` runs SenseNova-Loop CUDA decode projections through the F32 dequantizing kernel. |
| `FIFI_SENSENOVA_PREFILL_GEMM` | unset | `dq` runs Q4_K and Q6_K prefill projections through the dequantizing matrix product. |
| `FIFI_FLINT_MLX_REQUEST_PREFILL` | off | `1` sizes prefill attention workspace from admitted prompt span. |
| `FIFI_FLINT_MLX_PREFILL_PAIR` | off | `1`, `auto`, or `waves64` shares expert reads across a fresh two-piece Flint prompt. |
| `FIFI_FLINT_MLX_CANCEL_PREFILL_PAIR` | off | `1` stops an admitted Flint pair between layers on client cancel. |
| `FIFI_FLINT_MLX_COMPACT_KV` | off | `1` starts full-attention KV planes at 256 rows (or first prefill capacity) and doubles on demand. |
| `FIFI_FLINT_MLX_REQUEST_KV` | off | `1` sizes initial full-attention KV from admitted prompt and generation limit. |
| `FIFI_FLINT_MLX_CACHE_LIMIT` | `67108864` | MLX freed-buffer cache in bytes (`0` disables). |
| `FIFI_FLINT_MLX_ASYNC_CHAIN` | on | Evaluates Flint decode work in 4-layer chains. |
| `FIFI_FLINT_MLX_COALESCE_RESIDUAL` | on | Merges residual updates of a decode step. |
| `FIFI_FLINT_MLX_DECODE_ATTN` | on | Uses fused MLX attention kernel for one-token decoding. |
| `FIFI_FLINT_MLX_EXPERT_PIPELINE` | automatic | Follows disk-backed staging (`staging.overlap \|\| staging.read_runs`) when unset; `1` forces submitting shared expert to Metal before CPU reads routed expert slices, any other value forces off. |
| `FIFI_FLINT_MLX_EXPERT_READ_RUNS` | automatic | Follows disk-backed staging (`prefill` when `staging.read_runs` is active, else `off`) when unset; `1` or `prefill` combines consecutive expert slices into one read, `0` disables. |
| `FIFI_FLINT_EXPERT_TIMING` | off | `1` prints `flint_expert_timing` JSON per disk-backed expert forward (qualification builds). |
| `FIFI_FLINT_EXPERT_TRACE` | off | `1` prints `flint_expert_access` JSON per disk-backed expert stage (qualification builds). |
| `FIFI_FLINT_MLX_RING_VIEW` | on | Reads full-attention KV cache as one ring view instead of concatenating each step. |
| `FIFI_FLINT_MLX_COMPILE_LAYER` | off | Runs Flint layer tail through one compiled MLX closure. |
| `FIFI_FLINT_MLX_EXPERT_CACHE_MIB` | off | Reserves per-layer unified-memory slots for packed experts in one-row disk-backed forwards. |
| `FIFI_FLINT_MLX_PREFILL_CHAIN` | off | Chained multi-row prefill groups (graph-ordered, fence-free). |
| `NEM35_CHUNK_EXPERTS` | unset | `gpu` streams routed experts to CUDA on large prompt chunks. |
| `NEM35_CUDA_CHUNK_PREFILL` | `0` | Row group size when `NEM35_CHUNK_EXPERTS=gpu`. |
| `NEM35_CUDA_GROUPED_EXPERTS` | off | Grouped NVFP4 GEMM for resident expert batches. |
| `NEM35_NO_BATCH` | off | Kill switch for the legacy GPU batch expert kernel. |
| `NEM35_NO_F32_CACHE` | off | Bypasses the F32 dense cache (per-call upload). |
| `NEM35_NO_PACKED_CACHE` | off | Bypasses packed-weight device residency (per-call upload). |
| `NEM35_RESIDENT_DENSE` | off | Logs resident dense count and bytes after the first forward. |
| `NEM35_DEVICE_CHAIN` | off | Checks device mamba step count against expected count. |
| `NEM35_DECODED_A_B` | off | Diagnostic: forces decoded route for one measurement run. |
| `NEM35_DIAG_TOP2` | off | Diagnostic: logs top-two logits of every step on the CUDA head. |
| `NEM35_PHASE_TIMING` | off | Times host spans per phase. |
| `NEM35_SUBOP_TIMING` | off | Times sub-operations of the MoE CPU routed path. |
| `NEM35_TOKEN_TIMING` | off | Prints each step's timing split to stderr as it closes. |

## Inkling 2 Mini diagnostics and kernel flags

| Variable | Default | Meaning |
| --- | --- | --- |
| `FIFI_INKLING2_MINI_GGUF_MLX` | on | `0` disables GGUF serving on Apple Silicon native MLX. |
| `FIFI_INKLING_ATTN_CPU_WORKERS` | `4` | Attention projection CPU worker count on Apple Silicon. |
| `FIFI_INKLING_PREFILL_ROWS` | `1` | Prompt prefill rows per step on Apple Silicon safetensors (`1` or `4`). |
| `FIFI_INKLING_MMAP_DENSE` | off | `1` opts into mmap for dense weights on Apple Silicon benchmarks (kept opt-in to avoid uncontrolled OS page-cache contention). |
| `FIFI_INKLING_FILE_CACHE_ONLY` | off | `1` opts into file-cache-only staging on Apple Silicon benchmarks (kept opt-in). |
| `FIFI_INKLING_COMPONENT_TIMING` | off | `1` logs CPU, Metal, and logical dense I/O phase counters. |
| `FIFI_INKLING_ROUTE_TRACE` | off | `1` logs ordered expert selections, plane sizes, and cache counters per visit. |
| `FIFI_INKLING_GGUF_SEGMENTED_LRU` | on | `0` switches Apple Silicon GGUF Metal expert cache from segmented LRU to plain LRU. |
| `FIFI_INKLING_GGUF_PACKED_DOT` | off | `1` selects direct Q6_K and Q8_0 row dots for mapped Apple Silicon GGUF weights. |
| `FIFI_INKLING_GGUF_Q8_ACTIVATIONS` | off | `1` quantizes inputs to mapped Q8_0 projections (requires AArch64 dot product). |
| `FIFI_INKLING_CUDA_PROFILE` | off | `1` logs per-token projection, upload, and expert-cache counters on CUDA. |
| `FIFI_INKLING_CUDA_PACKED_GGUF` | on | `0` disables packed GGUF CUDA projections and keeps BF16 dense matrices resident. |
| `FIFI_INKLING_CUDA_STREAM_EXPERTS` | on | `0` disables pinned staging of cold BF16 and NVFP4 expert pairs. |
| `FIFI_INKLING_CUDA_CACHE_EXPERTS` | on | `0` disables adaptive VRAM caching for routed expert pairs. |
| `FIFI_INKLING_CUDA_EXPERT_CACHE_RESERVE_MIB` | 3/4 of budget | Fixed adaptive expert cache quota in MiB (`0` places whole layers first). |
| `FIFI_INKLING_CUDA_BATCH_EXPERTS` | on | `0` disables batching of resident selected experts per layer. |
| `FIFI_INKLING_CUDA_BATCH_STREAMED_EXPERTS` | on (partial-fit / `moe_evict`); off (full-fit) | Automatically batches streamed expert projections on partial-fit or `moe_evict` Inkling 2 CUDA loads (`0` rolls back, `1` opts in on full-fit). |
| `FIFI_INKLING_CUDA_PARTIAL_RESIDENT_ATTENTION` | on (partial-fit packed); off (full-fit / unpacked) | Automatically enables GPU-resident relative attention on partial-fit packed Inkling 2 CUDA loads (`0` rolls back, `1` opts in explicitly). |
| `FIFI_INKLING_CUDA_DENSE_STREAM` | on | `0` disables vectorized BF16 controller matrix streaming. |
| `FIFI_INKLING_CUDA_ALLOC_CACHE` | on | `0` disables reuse of freed CUDA device buffers and prompt buffers. |
| `FIFI_INKLING_CUDA_DIRECT_RESIDENT` | on | `0` disables direct CUDA kernel for resident GGUF NVFP4 expert banks. |
| `FIFI_INKLING_CUDA_DECODE_Q8_EXPERTS` | on | `0` restores F32 expert products instead of q8_1 activations during decode. |
| `FIFI_INKLING_CUDA_DECODE_EXACT_Q2_DOWN` | off | `1` uses exact Q2 down projection during decode. |
| `FIFI_INKLING_CUDA_IQ2_GATE` | off | `1` enables IQ2 gate kernel on CUDA. |
| `FIFI_INKLING_CUDA_LOAD_POLICY` | auto | The shared CUDA load policy (`engine/src/kernels/cuda/load_policy.rs`, always applied by the qwen36 projector) for Inkling 2 packed GGUF loads on an integrated GPU. The unset name and `auto` let the host's figures choose at the load: the stock procedure while the stock peak (expert plan, file bytes, the tier's reserve) fits the host's memory at the load (`HostFacts::window`: the budget less the other engines' promises), the integrated rules otherwise and when the host's figures cannot be read; the selection and its figures are printed by the load. Under the integrated rules the mapped checkpoint is evicted before the expert upload, each layer's pages are dropped after its upload, and a layer's upload is retried (at most twice) after a device out-of-memory. `1` takes the rules of the device class (the integrated rules on an integrated GPU); `0` is the stock procedure, the rollback control (it reads and prints nothing). A discrete GPU keeps its own rules under every value. The record: the switch's row in `doc/reference/optimization-switch-lifecycle.md`. |
| `FIFI_INKLING_CUDA_Q8_ACTIVATIONS` | off | `1` enables Q8 activation quantization on CUDA. |
| `FIFI_INKLING_CUDA_PREFILL_TENSOR_CORE_PROJECTIONS` | on | `0` restores exact kernels instead of tensor-core GEMM for prefill > 8 rows. |
| `FIFI_INKLING_CUDA_PREFILL_TENSOR_CORE_EXPERTS` | on | `0` restores dequantizing GEMM for device prompt prefill experts. |
| `FIFI_INKLING_CUDA_PREFILL_ROWS` | auto (`512`–`2048`) | Explicit prompt prefill chunk rows on CUDA; when unset, reserves the `512`-row floor during placement and scales up to `2048` after KV residency when VRAM and host RAM allow. |
| `FIFI_INKLING_CUDA_PREFILL_WORKSPACE_POOL` | on | `0` disables reusing `UnifiedPrefill` and `ResidentController` workspaces across prefill chunks and requests on CUDA. Retained workspaces are released before first-time decode workspace allocation and when idle free VRAM falls below `2 GiB`. |
| `FIFI_INKLING_CUDA_PREFILL_DEVICE_ONLY_EXPERTS` | on | `0` rolls back CUDA Inkling prefill routed experts from GPU-only `gemm_q_build_ids` grouping and direct indexed `row_ops` to the host D2H/CPU/H2D grouping round-trip and `row_gather`. |
| `FIFI_INKLING_CUDA_PREFILL_DEVICE_EMBED` | on | `0` rolls back CUDA Inkling prompt-chunk embedding gather and pre-resolved per-layer visit constants (`family::step::tail` + `family::step::depth::Depth::seed_rows`) to per-token host embedding. |
| `FIFI_INKLING_CUDA_PREFILL_UNIFIED_WALK` | on | Runs CUDA Inkling prompt prefill through the shared single-stream `family::step::recipe::Walk` (`Depth`, `Tail`, `Core`); `0` falls back to the host `prompt_visit` prefill path. |
| `FIFI_INKLING_CUDA_PREFILL_DEVICE_CONV` | on | Keeps all four short-convolution histories (`k`, `v`, `attn`, `mlp`) and attention/controller statuses device-resident across the unified `Walk` chunk with a single chunk-end sync; `0` rolls back to the qualified U3a single-stream unified `Walk` with per-visit host convolution tail readbacks. |
| `FIFI_CUDA_GEMM_Q_CODEBOOK` | on | `0` rolls back codebook/2-bit prefill quant formats (`IQ1`/`IQ2`/`IQ3`/`IQ4`/`Q2_0`) from Ampere INT8 `gemm_q` to `gemm_dq`. |
| `FIFI_CUDA_GEMM_Q_CODEBOOK_COMPACT` | auto (`sm_86`) | Capability-aware tri-state switch for compact 2-CTA/SM `128×64`/`128×32` grouped codebook `gemm_q_mmid` tiles (`IQ4_NL`, `Q2_0`, `IQ4_XS`, `IQ3_XXS`, `IQ3_S`, `IQ2_XXS`, `IQ2_XS`). Auto-enabled on qualified `sm_86` when unset; `=1` opts in on any `sm_80+` card (never bypassing `< sm_80` or large-LUT compatibility checks); `=0` rolls back to legacy `64×16`/`64×32`/`64×64`/`128×128` tiles everywhere. Read once per process per device; bitwise identical. |
| `FIFI_CUDA_GEMM_Q_Q5K` | on | `0` rolls back `Q5_K` dense and routed-expert prefill GEMMs from Ampere INT8 `gemm_q` to `gemm_dq`. |
| `FIFI_CUDA_GEMM_FP_TC` | on | `0` rolls back `F32`/`BF16`/`F16` prefill projections (`m >= 16`) from Ampere TF32 Tensor Core GEMM to SIMT FP32 `dense_gemv`. |
| `FIFI_CUDA_MLA_UNABSORBED_FAST` | on | `0` rolls back unabsorbed MLA prefill (`mla_kv_expand` and `mla_attn_unabsorbed`) from pipelined 128×128 expand and 2-stage `ex2.approx` attention to the legacy 64×64 expand and single-buffered IEEE `expf` kernels. Read once per process. |
| `FIFI_INKLING_CUDA_PREFILL_WEIGHT_WINDOW` | `64` | Prefill weight window size on CUDA. |
| `FIFI_INKLING_CUDA_PREFILL_ROUTER_INPUT_REUSE` | on | `0` disables gathering resident expert inputs from batched router input. |
| `FIFI_INKLING_CUDA_PREFILL_Q8_ROW_REUSE` | on | `0` disables paired F32 activation rows for resident Q8_0 attention (SM75+). |
| `FIFI_INKLING_CUDA_PREFILL_Q8_ROW_REUSE_REPORT` | off | `1` logs paired and ordinary Q8_0 dispatch counts. |
| `FIFI_INKLING_CUDA_PREFILL_QUERY_TILES` | on | `0` disables query-parallel relative attention for grouped GGUF prefill (SM75+). |
| `FIFI_INKLING_CUDA_PREFILL_RESIDENT_QUERY` | on | `0` disables keeping Q, relative coefficients, sinks, and gates on CUDA during prefill. |
| `FIFI_INKLING_CUDA_BATCH_CONTROLLERS` | on | `0` disables grouping resident Q, K, and V controller projections. |
| `FIFI_INKLING_CUDA_GROUP_PROJECTIONS` | on | `0` disables grouped attention projections. |
| `FIFI_INKLING_CUDA_GROUP_ATTENTION` | on | `0` disables grouped attention execution. |
| `FIFI_INKLING_CUDA_BATCH_ATTENTION_PROJECTIONS` | on | `0` disables batching attention projections across prompt rows. |
| `FIFI_INKLING_CUDA_BATCH_ROUTER` | on | `0` disables batching resident router projections. |
| `FIFI_INKLING_CUDA_BATCH_RELATIVE_ATTENTION` | on | `0` disables batched relative attention. |
| `FIFI_INKLING_CUDA_DEVICE_EXPERT_PREFILL` | on | `0` disables device expert prefill. |
| `FIFI_INKLING_CUDA_RESIDENT_ATTENTION` | on | `0` disables resident target relative attention on CUDA GGUF. |
| `FIFI_INKLING_CUDA_RESIDENT_ATTENTION_RESERVE` | off | `1` reserves resident attention capacity. |
| `FIFI_INKLING_CUDA_CHAIN_ATTENTION_INPUT` | on | `0` disables keeping controller outputs on CUDA through attention input projections. |
| `FIFI_INKLING_CUDA_CHAIN_ATTENTION_OUTPUT` | on | `0` disables keeping attention output on CUDA through its resident output projection. |
| `FIFI_INKLING_CUDA_GROUPED_CHAIN_ATTENTION` | on | `0` disables fused Q/K/V controller normalization for grouped GGUF CUDA prefill. |
| `FIFI_INKLING_CUDA_CHAIN_LOCAL_DECODE` | on | `0` disables chaining local decode attention projections through one readback. |
| `FIFI_INKLING_CUDA_CONTROLLER_CPU_PARITY` | off | `1` uses host-style FP64-rounded `tanh` and ordered sums in grouped Q/K/V normalization. |
| `FIFI_INKLING_DSPARK_CUDA` | off | `1` runs DSpark draft projections and attention on CUDA. |
| `FIFI_INKLING_DSPARK_CUDA_MARKOV` | off | `1` keeps DSpark Markov matrices in VRAM and runs them on CUDA. |
| `FIFI_INKLING_DSPARK_CUDA_HEAD` | off | `1` runs DSpark draft logit correction and selection on CUDA. |
| `FIFI_INKLING_DSPARK_GROUPED_PREFILL` | off | `1` captures target features during grouped prompt prefill. |
| `FIFI_INKLING_CUDA_GROUPED_VERIFY` | off | `1` checks multiple DSpark draft rows per visit on CUDA. |
| `FIFI_INKLING_DSPARK_ADAPTIVE_DRAFT` | off | `1` adjusts DSpark draft width dynamically after rejections or accepts. |

## Generalized resource virtualization and capability-scoped defaults

| Variable | Default | Meaning |
| --- | --- | --- |
| `FIFI_PROGRESSIVE_KV` | on (qualified Inkling 2 partial-fit); off (other families) | Tri-state progressive physical KV growth (`1`/`true`/`on` opts in, `0`/`false`/`off`/`no` disables). Auto-enabled on qualified Inkling 2 partial-fit loads; shared `LoopStep` families stay opt-in pending qualification. Sub-knobs: `FIFI_PROGRESSIVE_KV_INIT_TOKENS` (`16384`), `FIFI_PROGRESSIVE_KV_STEP_TOKENS` (`0`/doubling), `FIFI_PROGRESSIVE_KV_CONTRACT_ON_RESET` (`1`). |
| `FIFI_MOE_EVICT` | on (qualified Inkling 2 partial-fit); off (Qwen3.6/Raon-1) | Dynamic MoE expert eviction for KV headroom. Conditional default-on on Inkling 2 partial-fit CUDA loads; opt-in on Qwen3.6 and Raon-1. Sub-knobs: `FIFI_MOE_EVICT_POLICY` (`static` default; `lru`, `decayed_lfu`, `phase_aware`, `cost_aware` opt-in), `FIFI_MOE_EVICT_ASYNC_STAGE` (default `1` on; `0` forces synchronous fallback), `FIFI_MOE_EVICT_UNIFIED_COST` (`0` default; `1` enables `ResourceCostEstimator` overlap/disruption gating with `CostAware`), `FIFI_MOE_EVICT_SWAP_INTERVAL` (`4` epochs), `FIFI_MOE_EVICT_MAILBOX` (`0`), `FIFI_MOE_EVICT_MAX_PCT`, `FIFI_MOE_EVICT_MAX_LAYERS_PCT`, `FIFI_MOE_EVICT_DECODE_BUDGET_US`, `FIFI_MOE_EVICT_PREFILL_BUDGET_MIB_PER_K`, `FIFI_MOE_EVICT_SWAP_MIN_DWELL`, `FIFI_MOE_EVICT_SWAP_RATIO`, `FIFI_MOE_EVICT_MAX_SWAPS`, `FIFI_MOE_HEAT_TELEMETRY`. |
| `FIFI_RAON_LOOP_PASSES` | `1` (stock) | Passes over the looped-depth core of the Raon-1 layer list (layers 12 to 22; the coda, 23 and 24, is visited once). Unset is the stock single pass. `2` is the adapter-less execution experiment (per-pass recurrent and attention state over shared weights; default off, no reasoning-quality claim); `0` and `3` or more are refused with `BadRequest` until the looped-depth adapter's per-pass gate execution lands (`docs/plans/raon1-looped-depth.md`); a malformed value is refused the same way as `FIFI_RAON_MAX_CONTEXT`. |
| `FIFI_RAON_MOE_EVICT_COLD_BOOT_EMBED` | off | Diagnostic opt-in (`0` or `1`) for unranked cold-boot expert eviction to fit `token_embd.weight` for CUDA Graph replay on Raon-1. Kept permanently default-off: RTX 3090 measurement showed cold-boot miss penalties (`+6 ms/tok`) outweigh CUDA Graph savings (`~1 ms/tok`). |
| `FIFI_PHASE_RESIDENCY` | on (qualified Inkling 2 partial-fit packed CUDA); off (other families) | Tri-state prefill/decode phase-aware expert residency arbitrage (`0`/`false`/`off`/`no` disables, `1`/`true`/`on`/`yes` opts in). Auto-enabled on qualified partial-fit packed Inkling 2 CUDA loads alongside elastic prefill workspace reclamation and residency-independent `q8_1` decode parity; remains opt-in on other families pending qualification. Sub-knobs: `FIFI_PHASE_RESIDENCY_MARGIN`, `FIFI_PHASE_RESIDENCY_MIN_GAIN_MS`, `FIFI_PHASE_RESIDENCY_DWELL`, `FIFI_PHASE_RESIDENCY_PRESEED_FRACTION`. |
| `FIFI_HONEYCOMB_SESSION_PARK` | `auto` (qualified discrete Ampere+ Qwen3.6 / Raon-1); `off` (other hosts/families) | Multi-tier pressure-aware session parking (`off`, `auto`, `eager`). Sub-knobs: `FIFI_HONEYCOMB_PARK_BUDGET_MIB`, `FIFI_HONEYCOMB_NVME_DIR`, `FIFI_HONEYCOMB_NVME_MAX_MIB`, `FIFI_HONEYCOMB_LOW_WM_PCT`, `FIFI_HONEYCOMB_HIGH_WM_PCT`, `FIFI_HONEYCOMB_IDLE_TIMEOUT_MS`. |
| `FIFI_SEMANTIC_GDN_ANCHORS` | follows `FIFI_HONEYCOMB_SESSION_PARK` when implied | Enables semantic DeltaNet anchors for session parking (`0` disables explicitly). Sub-knobs: `FIFI_GDN_ANCHOR_MAX_ENTRIES`, `FIFI_GDN_ANCHOR_BUDGET_MIB`, `FIFI_GDN_ANCHOR_MAX_PER_LINEAGE`. |
| `FIFI_HONEYCOMB_COALESCE` | automatic (`on` on qualified SM86/SM89 Bolt E4B; `off` elsewhere) | In-flight cold-prefix coalescing for concurrent identical prompt prefixes (`0`/`false`/`off`/`no` rolls back; `1`/`true`/`on` opts in on unqualified paths; `FIFI_HONEYCOMB_COALESCE_MIN_TOKENS` sets minimum prefix length, default `256`). |
| `FIFI_HONEYCOMB_GPU_COW` | automatic (`on` on qualified SM86/SM89 Bolt E4B with paged `WideAttention`; `off` on SM72 Xavier and unqualified GPUs) | GPU copy-on-write physical KV8 block sharing on Bolt's four physical global attention layers (`0`/`false`/`off` rolls back; `1`/`true`/`on` opts in on unqualified devices). |
| `FIFI_RAON_POOLED_SESSIONS` | automatic | Capability-scoped pooled multi-session serving on Raon-1 CUDA: auto-enables pooled sessions with `Auto` session parking and semantic DeltaNet anchors on qualified `>= 20 GiB` discrete Ampere+ devices when post-weight VRAM preserves the full single-session ceiling; falls back to serial/`Off` on smaller cards. `0`/`off` forces serial, `1`/`on` forces pooled. Companion knobs: `FIFI_RAON_MAX_SEQS`, `FIFI_RAON_MAX_CONTEXT`. |
| `FIFI_KV_DISK_COST_GATE` | on | Default on (`rollback_default_on`): skips NVMe KV disk reads when predicted restore time exceeds cold-prefill cost. Set `0`/`false`/`off`/`no` to force reads. |
| `FIFI_ASYNC_DISK_PROMOTE` | on | Default on (`rollback_default_on`): overlaps asynchronous NVMe prefix restore with serving. Set `0`/`false`/`off`/`no` for synchronous rollback. Companion: `FIFI_ASYNC_DISK_MAX_READERS` (auto-clamped to `1` below 250 MiB/s probe rate). |
| `FIFI_STEP_PINNED_STAGE` | on | Default on: bounded double-buffered pinned host staging for shared `LoopStep` snapshot export/import (`0`/`false`/`off`/`no` for pageable A/B). |
| `FIFI_MLX_CANONICAL_SNAPSHOT` | on (Apple Silicon MLX) | Default on: canonical `step-state-v2` MLX disk snapshots (`0`/`false`/`off`/`no` restores v1). |
| `FIFI_MLX_INCREMENTAL_SNAPSHOT` | on (Apple Silicon MLX) | Default on: incremental `PageChunk` framed MLX disk snapshots (`0`/`false`/`off`/`no` restores whole-layer `Pages`). |
| `FIFI_MLX_ADAPT_EXPERT_CACHE` | off | Opt-in (`1`) macOS Metal memory-pressure listener that shrinks disposable MLX host expert caches downward under OS pressure. |
| `FIFI_COST_MODEL_SHADOW` | off | Diagnostic opt-in (`1`) shadow-mode telemetry comparing predicted vs observed NVMe/prefill/eviction costs. |
| `FIFI_METAL_INKLING_KV_FORMAT` | `f16` | Global KV format for Inkling 2 Mini native Metal (`f16`, `int8`, `auto`). `f16` is default-on through 256K on M4 Max; `int8`/`auto` for 512K stays opt-in pending qualification. |
| `FIFI_METAL_INKLING_BATCH`, `FIFI_METAL_INKLING_FUSED_MOE`, `FIFI_METAL_INKLING_GROUPED_MOE`, `FIFI_METAL_INKLING_TILED_REL_ATTN`, `FIFI_METAL_INKLING_RESIDENT_DECODE`, `FIFI_METAL_INKLING_RESIDENT_PREFILL`, `FIFI_METAL_FUSED_MOE_SWIGLU` | on | Qualified native Metal Inkling and shared-step kernel paths (`0`/non-enable rolls back individually). |
| `FIFI_METAL_ANE` | off | Opt-in (`1`) measurement-gated Apple Neural Engine + Metal co-execution for MoE shared experts (`32..=64` prefill rows). |
| `FIFI_CUDA_ATTN_PREFILL_Q8_FA2`, `FIFI_CUDA_GEMM_Q_SUB256`, `FIFI_CUDA_NVFP4_MMID_FAST` | on (`sm_86`); opt-in (`sm_80+` other) | Capability-scoped Ampere CUDA prefill kernels: automatic default-on on qualified `sm_86`, explicit `1` opts in on other `sm_80+` devices, `0` rolls back everywhere. |
| `FIFI_CUDA_GEMM_Q_WEIGHT_EVICT_FIRST` | on | Default on: L2 `evict_first` hint for single-N-tile `gemm_q` dense weight loads (`0` rolls back to normal L2 policy). |
| `FIFI_WIDE_PREFILL` | on (device-gated) | Default on: wide CUDA prefill attention on eligible devices (`0`/`off` disables). |
| `FIFI_CUDA_REL_TILE_V2` | off | Experimental (`1`) v2 tiled relative-attention prefill kernel on CUDA. |
| `FIFI_BOLT_DECODE_GRAPH` | off | Opt-in (`1`/`on`; `0`/`off` disarms) single-token CUDA graph capture for Gemma 4 Bolt decode. |
| `FIFI_KVQ_DERIVED_STATE` | off | Tri-state KVQ derived pages (`1`/`true`/`on` opts in, `0`/`false`/`off` disables; any other value keeps the default). With the switch on, `HostStepState::new` fits KVQ code pages (the `kvq_codec` reference, K2V1) over each sealed 8,192-row chunk of every full-history attention visit, identified by a SHA-256 over the sealed rows, the metric and the codec configuration and charged to the host-byte `Quota`; rollback, revalidation, reset and snapshot import drop them. Nothing reads a page until the code-domain kernel lands, so attention output is the exact state's with the switch on or off. Promotion ledger: section 3.1 of `docs/plans/optimization-switch-promotion-audit.md`. |

## Test harnesses

`cargo test` reads these, not `enginesrv`. Tests needing recorded data check the environment variable first, then `~/.config/fifi/test-paths.json`. Missing locations skip unless `FIFI_TEST_REQUIRE_DATA=1` or the test is `#[ignore]`.

| Variable | Default | Meaning |
| --- | --- | --- |
| `FIFI_EXL3_SWEEP_LAYERS` | `12` | Layers of six experts cycled in `flint_shape_rate_latency`. |
| `M3_LAYOUT_DIR` | unset | Frozen layout directory for EXL3-vs-GGUF quality comparison (`m3_compare`). |
| `M3_COMPARE` | unset | `P1:<candidate>:<reference>` or `O1:<candidate>:<reference>` for `m3_compare`. |
| `M3_REGISTRATION` | unset (refused) | Registration version (`v6` or `v7`) for `m3_compare` (see `qualification/o1-gate-v7/`). |
