# How conversation reuse works

Chat clients send the whole conversation with every request.
Without reuse, the engine processes every token of that history again on each turn, so replies take longer to start as the conversation grows.

With `"prefix_reuse": true` in the configuration file, the engine saves its state after each finished turn through the shared `PrefixStore` / `DecodeSession` layer (`engine/src/family/session.rs`). An omitted key resolves per family at startup: on for qualified default-on CUDA paths (Flash-Next CUDA, Qwen3.6 CUDA, and Bolt on CUDA, plus Qwen3.6 MLX when the Mac session cap fits), off for others. An engine entry's own `prefix_reuse` overrides the file value for that engine. Marking boundaries alone would only split prefill and change outputs. On Bolt, the engine also checks host memory at startup and before every save. See [Bolt](memory.md#bolt).
When the next request starts with the same tokens, the engine restores that state and processes only the new part.
On a long conversation, this cuts prompt processing from tens of seconds to a few seconds.

## Matching the prompt

Reuse needs the new prompt to start with the exact tokens the engine saw.
Three settings help with that:

- **Warm turns** (`ENGINESRV_WARM_TURNS`, on by default). The server remembers the last conversation's token sequence, so the next turn tokenizes only new messages. A request from another conversation replaces that memory. The seeded slot stays for an identical retry (`ENGINESRV_SEED_RESENDS`, on by default). Any value other than `1`, `true`, or `on` disables it. With that switch on, `ENGINESRV_RESEND_EXTRA_BYTES` above zero retains one displaced conversation's result. The budget alone retains nothing.
- **Block saves** (`ENGINESRV_PREFIX_BLOCK_MATCH`, on by default). Beside the turn end, the engine saves one block checkpoint at a 4,096-token boundary just before the prompt end. On Qwen3.6 CUDA, each conversation keeps its own block checkpoint, and later cuts replace earlier ones until the store evicts the least recently used. Other engines keep one block checkpoint per numeric path. Block saves require a store that holds at least two saved prefixes. When a client edits the end of a conversation, the engine restores the block checkpoint before the edit. On a 174,829-token prompt whose last 23 tokens changed, first-token time dropped from 40.7 s to 11.8 s.
- **Reasoning replay** (`ENGINESRV_THINK_REPLAY`, on by default for Qwen3.6). Clients resend earlier model reasoning. fifi passes it to the chat template, keeping reasoning in the current tool-calling loop. `ENGINESRV_NOTICE_TOOLWRAP` renders a system message inside that loop as a tool response so the template preserves earlier reasoning.

## Where saved prefixes live

On Apple Silicon, saved prefixes share `session_cap_bytes` with the live session. The store keeps the 6 most recently used prefixes (`prefix_store_entries`).

On NVIDIA CUDA, the newest saved prefix stays on the GPU until a later request overwrites it, so restoring it needs no host copy.
The engine keeps up to eight saved prefixes in pinned host memory. See [How fifi plans memory](memory.md#on-nvidia-cuda).
With the disk cache ([configuration reference](../reference/configuration.md#prefix-cache-on-disk-cuda)), Qwen3.6 CUDA, Flash-Next CUDA, Bolt CUDA, Raon-1 CUDA, Inkling 2 Loop CUDA, and SenseNova CUDA also write versioned snapshots to an explicitly configured directory when host memory for them runs short (Flash-Next, Raon-1, Inkling 2 Loop, and SenseNova share the `step-state-v2` tier in `family/step/state_disk.rs`; Qwen3.6 and Bolt use `family/kv_disk`). Background threads write evicting entries, and graceful stops flush memory-only tips. On a host-memory miss, `step-state-v2` compares estimated restore plus delta-prefill latency (`T_restore + T_delta_prefill`) against cold recomputation (`T_cold_prefill`) from measured runtime prefill and restore rates (`FIFI_KV_DISK_COST_GATE=0` disables the gate): when restoring a large fixed sliding-window checkpoint on a short prompt costs more than cold prefill (such as Inkling 2 at ~1.3K tokens on RTX 3090: 2.76 s NVMe restore vs 0.68 s cold prefill, 0.30 s warm RAM; Raon-1 at ~1.3K tokens: 0.41 s NVMe restore vs 0.76 s cold prefill, 0.16 s warm RAM), the engine selects cold prefill while preserving the valid disk checkpoint for longer-context requests. On an RTX 3090 with Qwen3.6-35B-A3B `Q4_K_M` (29 Nov 2026), cold-restart NVMe restore cut TTFT from 8.31 s to 0.82 s at 33K (OS page cache evicted), from 20.31 s to 1.36 s at 67K, and from 47.2 s to 1.31 s at 128K with exact greedy parity. See [Benchmarks](benchmarks.md#nvme-prefix-persistence-and-gpu-energy-efficiency-rtx-3090-29-nov-2026) for charts and 100-turn coding reuse data. Because files hold exact tokens and model state, the disk cache is a privacy choice, requires explicit directory configuration, and supports disablement.

## Which engines support it

All supported families share the same `PrefixStore` / `DecodeSession` architecture; differences below reflect default-on enablement and disk-tier qualification per family and backend.

| Model and backend | Prefix reuse | Disk persistence (`kv_cache`) |
| --- | --- | --- |
| Qwen3.6, CUDA | yes (qualified; default-on unless tiered experts or `Q36_P2P_PREFIX=1`) | yes (qualified; opt-in directory) |
| Qwen3.6, Apple Silicon (Metal) | yes (implemented via `MetalTokenStepper`; opt-in `"prefix_reuse": true`) | planned |
| Qwen3.6, Apple Silicon (MLX) | yes (implemented; off in the shipped Mac file, auto-enabled when `session_cap_bytes` fits) | yes (implemented; opt-in directory) |
| Qwen3.8-Flash-Next, CUDA | yes (qualified; default-on on CUDA) | yes (qualified; opt-in `step-state-v2` directory) |
| Qwen3.8-Flash-Next, Apple Silicon (MLX) | yes (implemented; opt-in `"prefix_reuse": true`) | planned |
| Bolt (Gemma 4 family), CUDA | yes (qualified; default-on; host copies funded from free host memory) | yes (qualified; opt-in directory) |
| Raon-1-mini, CUDA | yes (qualified; opt-in `"prefix_reuse": true`, shared `StepStateLayout` / `StateSnapshot`) | yes (qualified; opt-in `step-state-v2` directory) |
| Inkling 2 Loop, CUDA | yes (qualified; opt-in `"prefix_reuse": true`, shared `StateSnapshot` / `TapSnapshot`) | yes (qualified; opt-in `kv_cache` or `FIFI_INKLING_KV_DISK=1`) |
| Inkling 2 Loop, CPU | yes (implemented; opt-in `"prefix_reuse": true`) | yes (implemented; opt-in) |
| SenseNova-Loop-9B, CUDA | yes (implemented; opt-in `"prefix_reuse": true`) | yes (implemented; opt-in `step-state-v2` directory) |
| Mellum 2.1, Apple Silicon (Metal) | yes (implemented via `MetalTokenStepper`; opt-in `"prefix_reuse": true`) | planned |
| Flint, Apple Silicon (MLX) | experimental: set `"prefix_reuse": true` and `FIFI_FLINT_PREFIX_REUSE=1` | planned |

## Seeing it work

The `usage` of each reply reports how many prompt tokens came from a saved prefix: `reused_tokens` and `prompt_tokens_details.cached_tokens` on the OpenAI API, `cache_read_input_tokens` on the Anthropic API.

The request-log line and `/v1/recent-requests` also carry the engine's own
prefix report: `prefix_entries` and `prefix_bytes`, the stored snapshots the
executor holds for the request's engine. On Qwen3.6 with CUDA,
`prefix_bytes` is the committed payload of those entries. The RAM the prefix
store actually holds is larger: pinned slots are allocated at capacity, so a
half-full entry still occupies its full slot. Read `prefix_bytes` as the
payload figure, not as the store's memory footprint.
