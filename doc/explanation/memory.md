# How fifi plans memory

fifi computes how much memory a model needs before loading it.
A plan that does not fit makes the engine refuse to load, and the server log names the part that failed.
fifi never lowers an explicit `context_limit` or `kv_dtype` that you set in the [configuration file](../reference/configuration.md).
With those fields omitted on auto-sizing paths, startup calculates and announces the largest context that fits available memory. Auto-sizing paths include single-GPU Qwen3.6, Bolt, Raon-1, and Inkling 2 on CUDA.

On CUDA, an authorized spill tier lets the shared admission planner divide KV positions across device memory, host RAM and local NVMe. It takes the largest whole number of positions that fit the device budget and assigns the remainder to host RAM and then local NVMe. Unknown or unavailable spill capacity counts as zero, and a remainder that exceeds the authorized capacity refuses the load rather than truncating the context.

The server starts listening before engines finish loading. A failure of every configured engine makes it exit with a non-zero code.
With several engines configured, the server stays up while at least one engine is ready or busy (or managed under dynamic `residency`). `/v1/models` reports the error of any failed engine.

## What takes memory

An engine needs room for:

- **Weights.** Roughly the size of the checkpoint on disk. On Apple Silicon native Metal, the weights are zero-copy file-backed `mmap` pages that count inside Metal's working set rather than anonymous RSS.
- **The KV cache.** Attention keys and values up to the context limit, or up to the sliding-window width on local attention layers. MLA models such as Raon-1 store compressed 576-value latent rows.
- **Recurrent and convolutional state.** Qwen3.6 mixes full attention with recurrent DeltaNet layers (`65,863,680` bytes per session regardless of context length). Raon-1, Nemotron 3.5, and Inkling 2 carry fixed-size DeltaNet, Mamba, or 4-tap short-convolution states.
- **Working buffers** for chunked prompt processing and token decoding.
- **Saved prefixes and parked sessions** under an active prefix reuse or pressure-aware session parking.

For each execution owner that publishes physical accounting, the server keeps the planned per-category requirement separate from actual physical backing and occupied bytes. Residency releases only verified excess above the parent requirement and credit, per category, once per snapshot sequence. A missing or stale category keeps its commitment.

## Qwen3.6 KV cache

| Backend | `kv_dtype` | Bytes per position |
| --- | --- | ---: |
| Apple Silicon (MLX) | `f32` | 40,960 |
| Apple Silicon (MLX / Metal) | `q8` (`Int8G32`), `bf16`/`f16` activations | 10,880 |
| Apple Silicon (MLX) | `q8`, `f32` activations | 11,520 |
| CUDA | `f32` (stored as FP16) | 20,480 |
| CUDA | `q8` (`Int8G32`, default on `LoopStep`) | 10,880 |

At `262,144` positions with the 8-bit cache, the Qwen3.6 KV cache takes `2,852,126,720` bytes (`2.66 GiB`).

### On Apple Silicon (Metal and MLX)

Unified memory holds weights, KV caches, and scratch buffers:

- **Native Metal (`--features native-metal`, default-on on M4 Max `>= 28 GiB` working set)**: Checks the total resident working set (`metal_live_mib`: zero-copy `mmap` weights + KV rings + prefill/decode scratch) against `MTLDevice.recommendedMaxWorkingSetSize` before starting. Because clean `mmap` weight pages stay file-backed, process `phys_footprint` stays small (`1.0–6.4 GiB` on 35B–40B checkpoints). Warm prefix reuse budgets host snapshot memory from remaining working-set headroom (`metal_prefix_reuse_budget`).
- **MLX (`--features native-mlx`)**: Uses a budget split across two limits. The default `session_cap_bytes` is `4 GiB`. With prefix reuse at `262,144` tokens, raise it to at least `5,770,117,120` bytes so live state plus one saved prefix fit. `prefill_budget_bytes` sizes the largest chunk up to `prefill_chunk` rows after weights and `prefill_session_reserve_bytes`. Omitting `prefill_session_reserve_bytes` derives it automatically from the resolved cache limit, KV format, and DeltaNet state.

### On NVIDIA CUDA

Startup measures free GPU memory after loading weights and refuses KV caches and prompt buffers that do not fit.
Other programs count: a desktop GUI session typically uses `400–900 MiB` of VRAM.
On a 24 GB RTX 3090 with Qwen3.6 `Q4_K_M`, the `180,224`-token profile fits with up to `1,536 MiB` used by other programs. Full `262,144` context fits on `UD-IQ4_XS` (`2.6 GiB` free) or `UD-IQ3_XXS` (`6.9 GiB` free). On a headless card, `Q4_K_M` fits up to `237,778`.

On discrete Ampere+ GPUs (`sm_80+`), qualified pooled `LoopStep` Qwen3.6 and auto-pooled Raon-1 (`>= 20 GiB` VRAM) also enable **pressure-aware session parking** (`FIFI_HONEYCOMB_SESSION_PARK=auto`) with semantic DeltaNet anchors. Idle sessions evict their GPU KV cells to host RAM (and optionally NVMe) after pool usage crosses the high watermark (`85%`). This reclaims gigabytes of live VRAM across multi-agent sessions. The engine restores the waves asynchronously after the session resumes. Active host KV waves stage through a graph-compatible double-buffered pool, with coalesced snapshots and batched block-table updates. Dormant NVMe recall uses bounded coalesced slab reads with parallel SHA-256 verification.

Saved prefixes on the resident CUDA path live in pinned host memory: up to nine slots or half of available host RAM. `Q36_CUDA_PINNED_PREFIX_BYTES` caps that memory and leaves at least `1 GiB` of free host RAM. Older snapshots spill asynchronously to local NVMe after host prefix memory fills with `kv_cache` enabled. The cache is on by default under an active `prefix_reuse`.

### Progressive physical KV on constrained GPUs

Some smaller GPUs cannot hold weights and a full long-context KV allocation at the same time. One example is a 6 GB laptop GPU with Inkling 2 Mini GGUF. There `fifi` enables **progressive physical KV allocation** (`FIFI_PROGRESSIVE_KV`, default-on for qualified partial-fit Inkling 2 loads). Physical KV buffers start at `16,384` tokens under a `131,072` logical ceiling. This preserves `> 1.8 GiB` of VRAM for resident layers and expert cache slots on short turns. The buffers then double on demand (`16K -> 32K -> 64K -> 128K`) as a conversation grows. On discrete CUDA, the shared step path (`FIFI_STEP_PROGRESSIVE_KV`) also enables progressive KV automatically on pooled hosts. Integrated and unified-memory CUDA devices stay off and refuse explicit opt-in.

### Host-RAM cold KV attention (experimental, opt-in)

An opt-in path (`FIFI_KV_DORMANT_HOST_ATTN=1`) serves long-context bounded exact decode with dormant KV recall enabled (`FIFI_KV_DORMANT_RECALL=1`). It computes exact FP32 online-softmax partials over host-RAM-resident cold `Int8G32` KV blocks directly on host CPU cores. It uploads only the small per-layer partial slot instead of streaming cold KV across PCIe. SM86 parity, the sanitizer results (`0/0/0/0`), and matched `Qwen3.6`/`SenseNova-Loop-9B` serving receipts are on `main`. SM89 and CoW wiring remain open, so the switch stays off by default. An opt-in sparse prefill path (`FIFI_KV_DORMANT_SPARSE_PREFILL=1`, default off) selects mandatory (`sink`, `recent`), hot, and top `FIFI_KV_DORMANT_PREFILL_COLD_BLOCKS` cold past KV blocks per chunk. The selection uses existing VRAM sketch reductions to avoid `O(N^2)` cold-KV prefill read amplification.

### On NVIDIA Jetson / Tegra unified memory (`nvmap_page_pool`)

On Jetson/Tegra systems (such as AGX Xavier 32 GB), GPU and CPU share unified physical RAM. The Tegra kernel keeps freed CUDA allocations inside `nvmap_page_pool` rather than returning them immediately to Linux `MemFree` or `MemAvailable`.

- **Symptom:** After heavy CUDA workloads or device test suites, `/proc/meminfo` can report depressed `MemAvailable` even with no GPU processes running. One example is `5.95 GB` free on a 32 GB Xavier. Depressed `MemAvailable` makes host-memory admission skip prefix saves.
- **Diagnosis:** Compare `/proc/meminfo` (`MemAvailable`) and `/sys/kernel/nvmap/nvmap_page_pool/pool_size` (4 KiB pages):

  ```bash
  grep -E 'MemTotal|MemFree|MemAvailable|Buffers|Cached' /proc/meminfo
  cat /sys/kernel/nvmap/nvmap_page_pool/pool_size
  ```

- **Operational recovery:** Because `nvmap_page_pool` registers a Linux kernel shrinker, normal page-cache reads trigger `kswapd` to reclaim pooled `nvmap` pages without root privileges or a reboot. Reading the checkpoint file (`dd if=<model.gguf> of=/dev/null bs=4M status=none`) drains `nvmap_page_pool` and restores normal `MemAvailable` headroom.

## Bolt (`gemma4`)

Bolt keeps saved prefixes in host memory and spills evicted entries to NVMe under an active `kv_cache`. Four global-attention layers retain every position (`8,704` bytes each), while twenty sliding-window layers keep only their last `512` positions (`10.6 MiB` total). A `32,768`-token prefix takes ~`283 MiB` and a `4,000`-token prefix takes ~`46 MB`. Every save re-checks free host memory (respecting Linux cgroup limits). The save waits for tight memory to end and resumes after headroom returns.

## Flint (Apple Silicon MLX)

Flint runs on Apple Silicon MLX (`--features native-mlx`). Full-attention KV planes grow dynamically with use: they start from the prompt length rounded up and double as the conversation grows, up to `32,768` tokens. Sliding-window layers clamp to a `513`-token ring.

## Nemotron 3.5 Super

The NVFP4 safetensors checkpoint stays on local disk and streams on demand. Startup plans host memory for dense weights, Mamba/attention session state, `cache_entries` decoded expert tensors, and working buffers, alongside GPU memory for CUDA buffers. Without `cache_entries`, the loader sizes the host expert cache to 85% of the cgroup-aware host budget and trims the `12 GiB` device cache request to fit free VRAM.
