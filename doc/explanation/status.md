# Current status

As of 2 December 2026, `fifi` tracks four distinct engineering states for every model and optimization path: **merged** (in tree), **measured** (benchmarked on target hardware), **qualified** (passed accuracy, concurrency, cancellation, and memory-drift gates), and **enabled by default** (active without environment flags on qualified hardware, with `=0` rollback).

For throughput charts, reference-engine head-to-heads (`llama.cpp`, `MLX-LM`), and tradeoff analysis, see [Benchmarks](benchmarks.md). For Apple Silicon hardware power and parity gates, see the [M4 Max Metal vs MLX qualification matrix](metal-mlx-qualification-matrix.md).

## Per-family qualification matrix

| Family (`config` id) | Model | Backend & format | Status | Default-on scope | Max verified context | Key operational notes & limits |
| --- | --- | --- | --- | --- | --- | --- |
| `qwen3_6_35b_a3b` | Qwen3.6-35B-A3B | **CUDA** GGUF | **Qualified** | **Default-on** (`LoopStep` + `Int8G32` Q8 KV + NVMe `kv_cache` + Ampere+ session parking) | **262,144** (24 GB RTX 3090) | `Q4_K_M` fits 237.8K on 24 GB (`UD-IQ4_XS` / `UD-IQ3_XXS` fit full 262.1K). Refuses `exl3` weight format. |
| `qwen3_6_35b_a3b` | Qwen3.6-35B-A3B | **Apple Metal** GGUF | **Qualified** (M4 Max) | **Default-on** on M4 Max (`>= 28 GiB` working set, `<= 262,144` ctx); `FIFI_Q36_METAL=0` -> MLX | **262,144** default-on (**512K** opt-in YaRN) | Single active decode sequence (`SerialDecode`). Smaller Apple Silicon Macs default to MLX unless `FIFI_Q36_METAL=1`. |
| `qwen3_6_35b_a3b` | Qwen3.6-35B-A3B | **Apple MLX** 4-bit | **Qualified** | **Default-on** where Metal does not auto-select | **262,144** (36 GB Mac) | Supports compiled `max_seqs` up to 4 and incremental `step-state-v2` NVMe disk cache. |
| `inkling2_mini` | Inkling 2 Mini | **Apple Metal** safetensors | **Qualified** (M4 Max) | **Default-on** on M4 Max (`>= 28 GiB`, `<= 262,144` F16 ctx, including warm prefix reuse) | **262,144** default-on (**512K** opt-in Int8 KV) | Single-frame decode + GPU-resident prefill. GGUF checkpoints stay on MLX unless opted in. |
| `inkling2_mini` | Inkling 2 Mini | **Apple MLX** safetensors / GGUF | Measured | **Default-on** fallback when Metal is off or unselected | 32,768+ (admission-bounded) | Functional fallback; ~10x slower decode and ~16x higher RAM footprint than native Metal on M4 Max. |
| `inkling2_loop` | Inkling 2 Mini | **CUDA** GGUF / safetensors | **Qualified** (1-GPU) | **Default-on** on `native-cuda` Linux (progressive KV default-on for partial-fit cards) | **128K–256K** (auto-planned up to 1M model limit) | Requires `--config` JSON (no `enginesrv serve` shortcut yet). In-memory `prefix_reuse` holds 4 host copies; prefer NVMe `kv_cache` at long context. |
| `raon1` | Raon-1-mini (28B MLA) | **CUDA** GGUF | **Qualified** (Ampere+) | **Default-on** (`Pooled + Auto + semantic anchors` auto-enabled on `>= 20 GiB` Ampere+ GPUs) | **262,144** (24 GB RTX 3090) | Reads embedded tokenizer and chat template from GGUF. CUDA only. |
| `gemma4` | Nemotron Bolt E4B | **CUDA** GGUF | **Qualified** | **Default-on** (`Int8G32` KV8 + host/NVMe prefix reuse) | **65,536–131,072** (auto-admitted) | Serves Bolt E4B `Q8_0` and K-quant conversions only; other Gemma 4 checkpoints do not serve yet. Shared-prefix GPU CoW (`FIFI_HONEYCOMB_GPU_COW=1`) is opt-in. |
| `mellum2_1` | Mellum 2.1 (12B-A2.5B) | **Apple Metal** GGUF | **Qualified** (M4 Max) | **Default-on** on M4 Max (`>= 28 GiB`, `<= 32,768` ctx) | **32,768** default-on (`131,072` max with `=1`) | Requires `--features native-metal` and `--config` JSON. Zero-byte recurrent overhead on prefix reuse. |
| `flint` | Flint (39.8B-A2.5B) | **Apple MLX** `int4` | **Qualified** (32K) | **Default-on** on Apple Silicon MLX (`prefix_reuse` still opt-in via `FIFI_FLINT_PREFIX_REUSE=1`) | **32,768** (`8,192` rollback) | Apple Silicon only; refuses CUDA builds. Incremental `PageChunk` NVMe persistence wired when prefix reuse is opted in. |
| `nemotron35` | Nemotron 3.5 Super (120B-A12B) | **CUDA** / **CPU** NVFP4 safetensors | Measured (greedy) | Explicit `nemotron.backend` in `--config` | Configurable (trained 262,144; tested 8K–32K) | Host+GPU hybrid execution; **greedy (`temperature: 0`) only** on CUDA; no prefix reuse; refuses GGUF. |
| `qwen3_8_flash_next` | Qwen3.8 Flash-Next (80B-A3B) | **CUDA** EXL3 / **Apple MLX** | Experimental | EXL3 CUDA & MLX active when configured; CUDA GGUF opt-in (`FIFI_FLASH_NEXT_GGUF=1`) | **262,144** ceiling (tested 4K–32K) | Needs >= 14.2 GiB VRAM for EXL3 banks; cold prefill is PCIe-stream bound (`~66 tok/s`). |
| `sensenova` | SenseNova-Loop-9B | **CPU** / opt-in **CUDA** GGUF | Experimental | CPU default (`<= 4,096` ctx); CUDA opt-in (`FIFI_SENSENOVA_CUDA=1`, up to 262K) | 4,096 (CPU) / 8K+ measured (CUDA) | Pass `--family sensenova` on CLI startup. |
| `qwen3_8_27b_dense` | Qwen3.8-27B (dense) | **Apple MLX** safetensors | In source tree | MLX only (`max_seqs: 1`) | 262,144 | Not device-qualified end to end; refused on CUDA. |

---

## Operational guardrails and explicit refusals

`fifi` fails closed at startup or request admission rather than silently degrading quality or swapping:

- **Insufficient VRAM refusal**: When free GPU memory after loading weights cannot hold the requested KV cache and prefill workspace (for example, Qwen3.6 `Q4_K_M` with only 5.8 GiB free VRAM), startup exits immediately naming the required and available byte counts. Weights do not spill silently to host RAM unless `tiered` or `kv_offload_host_bytes` is explicitly configured.
- **Container and cgroup memory caps**: Host memory admission reads Linux cgroup v2 limits alongside `/proc/meminfo`. Tested under 6, 8, 12, and 20 GiB container caps on RTX 3090: resident-VRAM Qwen3.6 continues serving cleanly while sizing host prefix pools down to zero if needed; Flash-Next EXL3 refuses caps below 14.2 GiB and serves on the disk ring at 20 GiB.
- **Network filesystem refusal**: `model_dir` on NFS, SMB, AFP, sshfs, WebDAV, or Ceph is refused at startup so memory-mapped checkpoints cannot stall GPU execution threads on network faults.
- **Jetson AGX Xavier thermal cutoff**: On Jetson AGX Xavier (32 GB unified memory), `fifi` serves Qwen3.6 `Q4_K_M` at `~20 tok/s` decode up to 16K context (`kv_dtype: q8`), and aborts prefill runs cleanly if GPU temperature reaches the `88 °C` thermal guard.
- **Unqualified experimental switches kept off by default**: Features that did not clear quality or latency gates remain off by default even when merged — for example, sparse dormant KV recall (`FIFI_KV_DORMANT_RECALL`, which hurt 256K needle retrieval and decode speed compared to dense `Int8G32` Q8 KV) and Raon-1 cold-boot embedding eviction (`FIFI_RAON_MOE_EVICT_COLD_BOOT_EMBED`, where miss cost exceeded CUDA Graph savings).
