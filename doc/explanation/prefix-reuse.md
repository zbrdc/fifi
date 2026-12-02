# How conversation reuse works

Chat clients resend the entire conversation history on every turn.
Without reuse, the engine re-evaluates every token of that history on each request, making time to first token grow linearly (or quadratically on long attention) with conversation depth.

With `"prefix_reuse": true` in the configuration file, the engine snapshots its state after each finished turn (and at periodic block boundaries) through the shared `PrefixStore` / `DecodeSession` layer. When `"prefix_reuse"` is omitted in a `--config` file, it defaults to **on** for qualified default-on paths (`qwen3_6_35b_a3b` CUDA, `qwen3_8_flash_next` CUDA, `gemma4` Bolt CUDA, and `qwen3_6_35b_a3b` Apple Silicon MLX when host memory fits) and **off** elsewhere (`enginesrv serve` without a config file leaves `prefix_reuse` off unless you export `--print-config` and enable it). An engine entry's own `prefix_reuse` overrides the top-level file setting.

When a subsequent request begins with matching tokens, the engine restores the saved KV and recurrent state and evaluates only the newly appended suffix.

## Matching the prompt

Reuse requires the new prompt's token IDs to match a saved prefix:

- **Warm turns** (`ENGINESRV_WARM_TURNS`, on by default). Remembers the previous turn's tokenized prompt so appending a new message tokenizes only the delta. Seeded retries (`ENGINESRV_SEED_RESENDS`, on by default) retain freshly rendered token IDs for identical retries; `ENGINESRV_RESEND_EXTRA_BYTES` above zero keeps one displaced conversation's tokenization.
- **Block checkpoints** (`ENGINESRV_PREFIX_BLOCK_MATCH`, on by default). Saves an intermediate rolling checkpoint at a `4,096`-token boundary (`ENGINESRV_PREFIX_BLOCK_TOKENS`) before the end of the prompt. On pooled CUDA and multi-lineage Metal executors, each conversation lineage maintains its own rolling block checkpoint without clobbering concurrent sessions. If a client edits or regenerates the tail of a long conversation, the engine restores from the last block boundary rather than recomputing from token zero.
- **Reasoning replay** (`ENGINESRV_THINK_REPLAY`, on by default across reasoning families). Preserves prior assistant thinking blocks across tool-call loops so chat templates produce stable token prefixes; `ENGINESRV_NOTICE_TOOLWRAP` wraps mid-loop system notices as tool responses where required by the template.

## Where saved prefixes live (GPU, host RAM, and NVMe)

- **Apple Silicon (Metal and MLX)**: On native Metal (`qwen3_6_35b_a3b`, `mellum2_1`, and `inkling2_mini`), `MetalTokenStepper` and `MetalInklingPrefixCache` checkpoint attention KV rings plus recurrent DeltaNet or short-convolution state within `metal_prefix_reuse_budget` (cutting 32K Turn-2 TTFT from `34.3 s` to `1.10 s` on Qwen3.6 and from `586 s` to `1.75 s` — plus a `4.1x` resident-prefill suffix speedup — on Inkling 2 Mini). On MLX, saved prefixes share `session_cap_bytes` (default `prefix_store_entries = 6`), and Qwen3.6 MLX plus Flint MLX also support canonical `step-state-v2` incremental `4,096`-row `PageChunk` NVMe disk persistence when `kv_cache` is configured.
- **NVIDIA CUDA**: The most recent prefix stays hot on the GPU until overwritten, and up to eight prefixes reside in pinned host RAM (`Q36_CUDA_PINNED_PREFIX_BYTES`). On Ampere+ discrete GPUs, Qwen3.6 and scoped auto-pooled Raon-1 (`>= 20 GiB` VRAM) pair prefix reuse with **pressure-aware session parking** (`FIFI_HONEYCOMB_SESSION_PARK=auto`) and semantic DeltaNet anchors, evicting idle sessions under VRAM watermark pressure and restoring them in coalesced DMA waves.
- **NVMe disk persistence (`kv_cache`)**: Configured by default (`~/.cache/fifi/kv/<family>`, `25%` of free disk up to `64 GiB`) whenever `prefix_reuse` is enabled on Qwen3.6 CUDA, Bolt CUDA, and Raon-1 CUDA, and available via explicit `kv_cache` configuration on Flash-Next CUDA, Inkling 2 Loop CUDA, SenseNova CUDA, Qwen3.6 MLX, and Flint MLX. Every snapshot is verified on read with CRC32C, SHA-256, and cryptographic load-identity digests.
- **Breakeven restore cost gate** (`FIFI_KV_DISK_COST_GATE`, on by default): Compares estimated NVMe read + suffix prefill latency against cold full-prompt recomputation using calibrated device read/prefill rates. On models with large fixed sliding-window state (such as Inkling 2 Mini at ~1.3K tokens on RTX 3090, where restoring `411–742 MB` from NVMe takes `2.76 s` vs `0.68 s` cold prefill), the gate runs cold prefill on short turns while keeping the disk checkpoint available for long contexts. See [Benchmarks](benchmarks.md#stateful-prefix-restore-across-ram-and-nvme-rtx-3090) for cold-restart speedups (`0.82 s` at 33K, `1.31 s` at 128K). Because disk snapshots contain exact prompt tokens and model activations, disable `kv_cache` (`"enabled": false` or `FIFI_KV_CACHE=0`) when prompts must never touch persistent storage.

## Support matrix

| Model and backend | In-memory prefix reuse | NVMe disk persistence (`kv_cache`) |
| --- | --- | --- |
| Qwen3.6, CUDA | **Qualified; default-on** (unless `tiered` or `kv_offload_host_bytes`) | **Qualified; default-on** (`~/.cache/fifi/kv`; `FIFI_KV_CACHE=0` disables) |
| Qwen3.6, Apple Silicon (Metal) | **Qualified** (`"prefix_reuse": true`, up to 256K default-on / 512K opt-in) | Planned |
| Qwen3.6, Apple Silicon (MLX) | **Implemented; auto-enabled** when `session_cap_bytes` fits | **Implemented** (`step-state-v2` incremental `PageChunk`, opt-in `kv_cache`) |
| Inkling 2 Mini, Apple Silicon (Metal) | **Qualified; default-on** on M4 Max `<= 262,144` when `"prefix_reuse": true` | Planned |
| Inkling 2 Loop, CUDA / CPU | **Qualified** (opt-in `"prefix_reuse": true`) | **Qualified on CUDA** (opt-in `kv_cache` or `FIFI_INKLING_KV_DISK=1`) |
| Raon-1-mini, CUDA | **Qualified** (opt-in `"prefix_reuse": true`; auto-pooled session parking on `>= 20 GiB` Ampere+) | **Qualified; default-on** when `"prefix_reuse": true` (`step-state-v2`) |
| Bolt (`gemma4`), CUDA | **Qualified; default-on** (host copies funded from free RAM) | **Qualified; default-on** (`~/.cache/fifi/kv`) |
| Mellum 2.1, Apple Silicon (Metal) | **Qualified** (opt-in `"prefix_reuse": true`; zero recurrent overhead) | Planned |
| Qwen3.8-Flash-Next, CUDA | **Qualified; default-on** on CUDA | **Qualified** (`step-state-v2`, opt-in `kv_cache`) |
| Qwen3.8-Flash-Next, Apple Silicon (MLX) | Implemented (opt-in `"prefix_reuse": true`) | Planned |
| SenseNova-Loop-9B, CUDA | Implemented (opt-in `"prefix_reuse": true`) | Implemented (`step-state-v2`, opt-in `kv_cache`) |
| Flint, Apple Silicon (MLX) | Experimental (`"prefix_reuse": true` + `FIFI_FLINT_PREFIX_REUSE=1`) | Implemented (`step-state-v2` incremental `PageChunk` when reuse is on) |
| Nemotron 3.5 Super, CUDA / CPU | Not supported | Not supported |

## Observing reuse in API responses and logs

Every chat and Responses API reply reports reused prompt tokens: `reused_tokens` and `prompt_tokens_details.cached_tokens` on `/v1/chat/completions`, `usage.input_tokens_details.cached_tokens` on `/v1/responses`, and `cache_read_input_tokens` on `/v1/messages`.

Request log lines, `/metrics`, and `/v1/recent-requests` also report `prefix_entries` and `prefix_bytes` (committed payload bytes; on pinned-slot CUDA pools, physical host allocation equals the full slot capacity).
