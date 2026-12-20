# How conversation reuse works

Chat clients send the whole conversation again on every turn. Without reuse, the engine reads every token of that history again. The wait for the first token then grows with the length of the conversation.

With reuse, the engine saves its state after each finished turn and at block boundaries. When the next request starts with the same tokens, the engine restores that state and reads only the new tokens. [Benchmarks](benchmarks.md#state-reuse-across-turns) lists the measured wait.

## Turning reuse on

- Set `"prefix_reuse": true` in the configuration file to turn reuse on.
- Omit the key in a `--config` file (or launch with `fifisrv serve --model`) and the family default applies. It is **on** for `qwen3_6_35b_a3b` CUDA (unless `tiered` or `Q36_P2P_PREFIX=1`), `qwen3_8_flash_next` CUDA, `gemma4` Bolt CUDA, `inkling2_loop` CUDA, `raon1` CUDA, `flint` GGUF on CUDA and Apple Silicon Metal, and `qwen3_6_35b_a3b` Apple Silicon MLX when host memory fits. It is **off** elsewhere. Flint MLX and Inkling 2 Mini native Metal still require their environment opt-in gates.
- Set `"prefix_reuse": false` in a `--config` file (or on an engine entry) to disable reuse explicitly.
- An engine entry's own `prefix_reuse` overrides the top-level file setting.

## Matching the prompt

Reuse requires the new prompt's token IDs to match a saved prefix.

- **Warm turns** (`ENGINESRV_WARM_TURNS`, on by default). The engine remembers the previous turn's tokenized prompt. Appending a new message then tokenizes only the delta. Seeded retries (`ENGINESRV_SEED_RESENDS`, on by default) keep the freshly rendered token IDs for identical retries. `ENGINESRV_RESEND_EXTRA_BYTES` above zero keeps one displaced conversation's tokenization.
- **Block checkpoints** (`ENGINESRV_PREFIX_BLOCK_MATCH`, on by default). The engine saves a rolling checkpoint at a `4,096`-token boundary (`ENGINESRV_PREFIX_BLOCK_TOKENS`) before the end of the prompt. On pooled CUDA and multi-lineage Metal executors, each conversation lineage keeps its own rolling block checkpoint without overwriting concurrent sessions. If a client edits or regenerates the tail of a long conversation, the engine restores from the last block boundary. It does not recompute from token zero.
- **Reasoning replay** (`ENGINESRV_THINK_REPLAY`, on by default across reasoning families). The engine keeps prior assistant thinking blocks across tool-call loops, so chat templates produce stable token prefixes. `ENGINESRV_NOTICE_TOOLWRAP` wraps mid-loop system notices as tool responses where the template requires it.
- **Token scoring** (`POST /v1/score`). When `include_prompt_logprobs` is false, scoring uses the same prompt prefix store as generation, restoring a matching prefix and saving a newly computed one. Setting `include_prompt_logprobs: true` bypasses restore so every prompt token is scored from fresh prefill.

## Where saved prefixes live

- **Apple Silicon (Metal and MLX).** On native Metal (`qwen3_6_35b_a3b`, `mellum2_1`, and `inkling2_mini`), `MetalTokenStepper` and `MetalInklingPrefixCache` checkpoint attention KV rings plus recurrent DeltaNet or short-convolution state within `metal_prefix_reuse_budget`. This cuts a 32K follow-up turn from 34.3 s to 1.10 s on Qwen3.6 and from 586 s to 1.75 s on Inkling 2 Mini. A resident prefill adds a 4.1x speedup on the suffix. On MLX, saved prefixes share `session_cap_bytes` (default `prefix_store_entries = 6`). For Qwen3.6 MLX, a `kv_cache` configuration enables canonical `step-state-v2` incremental `4,096`-row `PageChunk` NVMe disk persistence. Flint MLX refuses the config key and opts in with `FIFI_FLINT_PREFIX_REUSE=1` plus an explicit `FIFI_KV_CACHE=1` or `FIFI_KV_CACHE_DIR`; canonical MLX snapshots are on by default there (`FIFI_MLX_CANONICAL_SNAPSHOT=0` rolls back).
- **NVIDIA CUDA.** The most recent prefix stays on the GPU until another overwrites it. Up to eight prefixes reside in pinned host RAM (`Q36_CUDA_PINNED_PREFIX_BYTES`). On Ampere+ discrete GPUs, Qwen3.6, scoped auto-pooled Raon-1 (`>= 20 GiB` VRAM), and mixed-state Inkling 2 Loop (`>= 20 GiB` VRAM with host headroom) pair prefix reuse with **pressure-aware session parking** (`FIFI_HONEYCOMB_SESSION_PARK=auto`) and semantic anchors. The engine evicts idle sessions under VRAM watermark pressure and restores them in coalesced DMA waves. On Inkling 2 Loop CUDA, direct Honeycomb parking uses `1` live host copy plus Honeycomb's bounded host park budget (`SessionParkHostDemand`) instead of 3 extra legacy host-snapshot copies (`FIFI_HONEYCOMB_SESSION_PARK=0` rolls back cleanly).
- **NVMe disk persistence (`kv_cache`).** The engine configures this by default whenever `prefix_reuse` is on for Qwen3.6 CUDA and Bolt CUDA. The directory is `~/.cache/fifi/kv/<family>`, and the quota is 25% of free disk up to `64 GiB`. An explicit `kv_cache` configuration enables it on Raon-1 CUDA, Inkling 2 Loop CUDA, Flash-Next GGUF CUDA (`qwen3_8_flash_next`), Flash-Next MLX (`qwen3_8_flash_next`, `step-state-v2`, rollback `FIFI_MLX_CANONICAL_SNAPSHOT=0`), SenseNova-Loop-9B CUDA (`FIFI_SENSENOVA_CUDA=1` with `prefix_reuse`), Nemotron 3.5 (`prefix_reuse`), Qwen3.6 MLX, and Flint GGUF CUDA/Metal. Flash-Next GGUF CUDA and Flash-Next MLX also accept `FIFI_KV_CACHE=1` or `FIFI_KV_CACHE_DIR`, and Flint MLX opts in through `FIFI_KV_CACHE=1` or `FIFI_KV_CACHE_DIR` with prefix reuse enabled. SenseNova CPU (`FIFI_SENSENOVA_CUDA` unset) refuses `kv_cache`. The engine verifies every snapshot on read with CRC32C, SHA-256, and cryptographic load-identity digests.
- **Breakeven restore cost gate** (`FIFI_KV_DISK_COST_GATE`, on by default). The engine compares the estimated NVMe read plus suffix prefill time against a cold full-prompt recomputation. It uses calibrated device read and prefill rates. On a model with large fixed sliding-window state, a restore can cost more than a cold prompt. On Inkling 2 Mini at about 1.3K tokens on an RTX 3090, restoring `411–742 MB` from NVMe takes `2.76 s` and a cold prefill takes `0.68 s`. The gate then runs a cold prefill on short turns and keeps the disk checkpoint for long contexts. [Benchmarks](benchmarks.md#state-reuse-across-turns) lists the cold-restart waits: `0.82 s` at 33K and `1.31 s` at 128K.

  Disk snapshots contain the exact prompt tokens and model activations. Disable `kv_cache` (`"enabled": false` or `FIFI_KV_CACHE=0`) when prompts must never touch persistent storage.

## Support matrix

| Model and backend | In-memory prefix reuse | NVMe disk persistence (`kv_cache`) |
| --- | --- | --- |
| Qwen3.6, CUDA | **Qualified, default-on** (unless `tiered` or `kv_offload_host_bytes`) | **Qualified, default-on** (`~/.cache/fifi/kv`, `FIFI_KV_CACHE=0` disables) |
| Qwen3.6, Apple Silicon (Metal) | **Qualified** (`"prefix_reuse": true`, up to 256K default-on / 512K opt-in) | Planned |
| Qwen3.6, Apple Silicon (MLX) | **Implemented, auto-enabled** when `session_cap_bytes` fits | **Implemented** (`step-state-v2` incremental `PageChunk`, opt-in `kv_cache`) |
| Inkling 2 Mini, Apple Silicon (Metal) | **Qualified, default-on** on M4 Max `<= 262,144` when `"prefix_reuse": true` | Planned |
| Inkling 2 Loop, CUDA / CPU | **Qualified, default-on** on CUDA (`>= 20 GiB` discrete Ampere+ auto Honeycomb direct parking; opt-in on CPU) | **Qualified on CUDA** (opt-in `kv_cache` or `FIFI_INKLING_KV_DISK=1`) |
| Raon-1-mini, CUDA | **Qualified, default-on** on CUDA (auto-pooled session parking on `>= 20 GiB` Ampere+) | **Qualified** (opt-in `kv_cache`, `step-state-v2`) |
| Bolt (`gemma4`), CUDA | **Qualified, default-on** (host copies funded from free RAM) | **Qualified, default-on** (`~/.cache/fifi/kv`) |
| Mellum 2.1, Apple Silicon (Metal) | **Qualified** (opt-in `"prefix_reuse": true`, zero recurrent overhead) | Planned |
| Qwen3.8-Flash-Next, CUDA | **Qualified, default-on** on CUDA | **Qualified** (`step-state-v2`, opt-in via `kv_cache` config or `FIFI_KV_CACHE*` environment across non-staged and staged GGUF starts) |
| Qwen3.8-Flash-Next, Apple Silicon (MLX) | Implemented (opt-in `"prefix_reuse": true`) | Implemented (`step-state-v2`, opt-in `kv_cache` or `FIFI_KV_CACHE*`, rollback `FIFI_MLX_CANONICAL_SNAPSHOT=0`) |
| SenseNova-Loop-9B, CUDA | Implemented (opt-in `"prefix_reuse": true`, `FIFI_SENSENOVA_CUDA=1`) | Implemented (`step-state-v2`, opt-in `kv_cache` or `FIFI_KV_CACHE*`) |
| Flint GGUF, CUDA & Apple Silicon (Metal) | **Qualified, default-on** (rollback `FIFI_FLINT_PREFIX_REUSE=0` or `"prefix_reuse": false`) | **Qualified** (`step-state-v2`, opt-in `kv_cache`) |
| Flint, Apple Silicon (MLX safetensors) | Experimental (`"prefix_reuse": true` + `FIFI_FLINT_PREFIX_REUSE=1`) | Implemented (`step-state-v2` incremental `PageChunk` when reuse is on; environment `FIFI_KV_CACHE*`, not the `kv_cache` config key) |
| Nemotron 3.5 Super, CUDA / CPU | Implemented (opt-in `"prefix_reuse": true`) | Implemented (`step-state-v2`, opt-in `kv_cache` or `FIFI_KV_CACHE*` with `"prefix_reuse": true`) |

## Observing reuse in API responses and logs

Generation replies report the prompt tokens they reused.

- `/v1/chat/completions` reports `reused_tokens` and `prompt_tokens_details.cached_tokens`.
- `/v1/responses` reports `usage.input_tokens_details.cached_tokens`.
- `/v1/messages` reports `cache_read_input_tokens`.
- `/v1/score` does not report reuse in its response body; its request log line carries `reused_tokens` and the `prefix_*` fields.

Request log lines, `/metrics`, and `/v1/recent-requests` also report `prefix_entries` and `prefix_bytes`. These are the committed payload bytes. On pinned-slot CUDA pools, the physical host allocation equals the full slot capacity.
