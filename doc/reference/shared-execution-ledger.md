# Shared Execution Integration Ledger

- **Original baseline commit**: `5d611b2b7` (`refactor(residency): the residency manager reads cgroup boundedness through HostFacts`)
- **Reconciled mainline base**: `dd97833151` (`245e3c61b7`..`dd97833151` including `3e0081a40d` adaptive spill/ring I/O, `4f2fa4198d` optimization switch lifecycle audit, `0bfc8edee2` AGENTS condensation, and `dd97833151` `MoeEvictController` rebalance cadence)
- **Reconciled Wave 1 integration branch**: `task/program1-reconciled` (API/grammar, shared execution docs, tenant isolation & `.slab` sweep, audit closure, FlashNext `source_plan` fix, and `FIFI_*` lifecycle sync)
- **Companion design document**: [Shared execution architecture blueprint](../explanation/shared-execution-architecture-blueprint.md)
- **Related status & reference docs**: [Current status](../explanation/status.md), [Prefix reuse](../explanation/prefix-reuse.md), [Memory planning](../explanation/memory.md), [HTTP API](../reference/http-api.md), [Optimization switch lifecycle audit](optimization-switch-lifecycle.md)

This reference tracks the eleven convergence tracks across Waves 1–5, mainline landings up to `dd97833151`, the reconciled Wave 1 integration stack & deep audit fixes, RTX 3090 concurrency measurements, and `arch_ratchet.py` / `qual_inventory.py` accounting.

Status vocabulary per `AGENTS.md`: **merged** | **implemented** | **production-wired** | **enabled-by-default** | **measured** | **qualified** | **staged** (`dead_code` / test-only).

**Optimization promotion policy (Dan, 2026-12-02)**: Experimental optimizations remain opt-in (`default-off`) during qualification; successful optimizations become automatic defaults on qualified hardware and execution paths.

---

## 1. Convergence Tracks & Program Dependency Graph

The blueprint organizes components into five architecture programs (`Programs 1–5`), which map cleanly onto eleven execution tracks across Waves 1–5:

| Track | Wave | Blueprint Program | Scope & Target Convergence | Primary Branches / Worktrees / Sources |
|---|---|---|---|---|
| **API & Sampling** | Wave 1 (done host) / Wave 2 (CUDA sampling) | API & Sampling | Deterministic splitmix `seed` across HTTP routes, `presence_penalty`/`frequency_penalty`, `logit_bias`, `logprobs`/`top_logprobs`, `n > 1`, `stream_options.include_usage`; common sampling contract across grammar, speculation, batching, and CUDA device sampling. | `task/wave1-api-sampler-grammar` (`e085b6aeb`), reconciled onto `13c320b43` as `9e4b59f8f` |
| **Tenant Cache & Durability** | Wave 1 (tenant isolation & `.slab` sweep done) / Wave 2 (SWA & multi-geometry parking) | Program 3 (Durability & Cache Identity) | Per-tenant `TenantId` & trusted namespace isolation across `WarmTurnCache`, `PrefixStore`, `KvDisk` (`LoadIdentity` + legacy v1->v2 migration + `PageChunk` reuse + startup orphan `.slab` `flock` sweep), `SessionParkStore`, and `sched::coalesce`; next: heterogeneous SWA + asymmetric-head support (`session_park.rs:3693`). | `task/wave1-tenant-cache-durability` (`2e476bd43`), reconciled onto `13c320b43` as `ec27dac0e` |
| **Shared Execution Core** | Blueprint (done) / Wave 2 (runtime convergence) | Program 1 (Core Convergence) | Architecture blueprint (`6bee91a61`); converge `PooledStepHost` + `CardHost` -> single shared `PooledSessions`/`batch_worker` host; wire `AdmissionPolicy`, `AdmissionCounters`, `StepMixPolicy`, and `CheckpointPlan`; unify `inkling2`/`gemma4`/MLX convergence tracks. | `task/arch-shared-exec-blueprint` (`64ab9bc61` -> `6bee91a61`), `task/inkling-decoupled-attn`, `task/gemma4-slice5` |
| **State Virtualization & Paging** | Wave 2 *(block-table kernels landed on `main` at `5c27e7a97`)* | Program 2 (Memory Virtualization) | Retire `StepSessionPool`/`StepBatchCoordinator` (Option B); replace contiguous `CellPool` (`grow_cuda`) inside `PooledSessions` with `PagedBlockPool` + `GpuKvBlockPool` (`kv8_block_table.cu`) + `StateSlotPool`. | `5c27e7a97` (`kernels/cuda/resident/kv8_block_table.rs`, `gpu_kv_pool.rs`), `sched/paged_pool.rs`, `family/step_sessions.rs` |
| **Grammar & Bitmask** | Wave 1 (host wiring & tests done) / Wave 2 (device mask & preemption) | Program 4 (Grammar Constraints) | Host `LazyGrammarController` + JSON/JSON-Schema/`tool_choice` (`required`/named) matchers wired across Chat, Responses, and Anthropic (`9e4b59f8f`); next: CUDA `apply_logit_bitmask` (`tail.rs:479`) and serializable `GrammarSnapshot` for preemption/rollback. | `9e4b59f8f` (`tokenizer/lazy_grammar.rs`, `server/validate.rs`, `server/responses.rs`, `server/anthropic.rs`) |
| **Throughput & Pipelining** | Wave 1 (Bolt profiling done) / Wave 3 (pipelining & Q36 profiling) | Program 4 (Throughput Scaling) | Concurrency profiling across Bolt E4B & Qwen3.6 (`PROFILE_REPORT.md`); `InFlightPipeline` + `StepMixPolicy` mixed prefill/decode interleaving + decode graph retention + batched multi-row RoPE + `GROUPED_FROM` threshold fix. | `task/concurrency-prof-q36-bolt` (`5d611b2b7`), `sched/batch_worker.rs`, `family/step/moe.rs` |
| **Speculative Convergence** | Wave 3 | Program 4 (Speculative Decoding) | Converge `Speculator` -> `StepVerifyCoordinator` (`verify.rs:739`), wire `UnifiedDrafter` (`speculate/factory.rs:57`), enable `VerifyCostModel::choose_rows` mixed decode+verify windows inside `PooledSessions`, and support `DeltaCheckpoints` + `Sampler::rollback_grammar`. | `[unbranched staged]`: `step/verify.rs`, `step/cert_head.rs`, `speculate/{factory,planner,floodgates,mtp_gguf}.rs` |
| **Multi-GPU Convergence** | Wave 4 | Program 5 (Multi-GPU) | Converge `CardSession`/`CardStack`/`PeerRing` (`qwen36/cuda/card_session.rs`) onto pooled `DistributedStepGroup` (`max_seqs > 1`), replace replicated KV with KV-head sharding where `n_kv_heads >= cards`, and integrate `PeerKvTier` + `PeerGpuCoPlacementPlan`. | `[unbranched]`: `kernels/cuda/peer_ring.rs`, `family/mem/tp_placement.rs`, `family/step/peer_tier.rs` |
| **KV & MoE Arbitrage** | Wave 4 *(cold staging parity landed at `5f3a4a639`)* | Program 2 (MoE Arbitrage) | Drive `CompactedExpertStore` (`5f3a4a639` unified cold staging) via `VramBoundaryArbitrator` + `ElasticArena` + `BlockExpertMask` marginal `ms/s/byte` arbitrage and per-layer `layer_expert_gen` indirection, retiring fixed `15s`/`60%` heuristics. | `5f3a4a639`, `37690f18e`, `family/mem/{elastic_arena,kv_expert_arbitrage}.rs`, `family/step/expert_store.rs` |
| **Multimodal Vision** | Wave 5 | Program 5 (Multimodal) | Sidecar `mmproj` / inline `vision_tower` loading, mixed text + `MediaEmbed` prompt streams across Chat/Anthropic/Responses (removing `IMAGE_NOTE` elision), dense embed rows in `StepIo`, bidirectional vision attention masks, and multimodal `ChunkId`s. | `[unstarted]`: currently explicitly rejected/elided in `server/{messages,responses,anthropic}.rs` |
| **Platform Services** | Wave 5 | Program 5 (Platform Services) | `POST /v1/embeddings` and `POST /v1/rerank` prefill-only trunk execution, `family::mem::lora` multi-adapter Punica/SGMV kernels, and tenant-scoped durable `ResponseStore` (`store: true`, `previous_response_id`) with `SessionParkStore` resume + cold replay. | `[unstarted]`: `server/router.rs` (`404`), `server/responses.rs` (`store: true` rejected `400`), `speculate/floodgates.rs` (CPU LoRA only) |

```mermaid
flowchart LR
    LA["API & Sampling (Wave 1/2)"] --> LE["Grammar & Bitmask (Wave 1/2)"]
    LA --> LC["Shared Exec & Blueprint (Wave 2)"]
    LB["Tenant Cache Identity & SWA Park (Wave 1/2)"] --> LC
    LB --> LD["PagedBlockPool + StateSlotPool + Retire StepSessionPool (Wave 2)"]
    LC --> LD
    LD --> LF["Async Pipelining, Mix & Concurrency Scaling (Wave 1/3)"]
    LE --> LG["StepVerifyCoordinator + UnifiedDrafter (Wave 3)"]
    LD --> LG
    LF --> LG
    LD --> LI["CompactedExpertStore + VramBoundaryArbitrator (Wave 4)"]
    LB --> LH["Pooled Multi-GPU + PeerKvTier (Wave 4)"]
    LD --> LH
    LI --> LH
    LC --> LJ["Vision / Multimodal (Wave 5)"]
    LD --> LJ
    LC --> LK["Embeddings / Rerank / LoRA / Responses (Wave 5)"]
    LB --> LK
    LE --> LK
```

---

## 2. Mainline Progression (`5d611b2b7 -> 5c27e7a97`) & Reconciled Wave 1 Stack

### 2.1 Mainline Advancements Observed (`5d611b2b7 -> 5c27e7a97`)

- `5a811040c` / `8bee200dd` / `d62580a00`: Unified `StepStateLayout` across Qwen3.6, Flash-Next, and Flint MLX (`prefill_rows` determinism), and promoted canonical `step-state-v2` disk snapshots for Qwen3.6 and Flint MLX.
- `b0374bbd1` / `0983cdd97` / `b78f89792`: Scaled expert-tier VRAM headroom by device capacity, wired Inkling-2 runtime per-expert compaction pressure loop, and tightened `q8g` grid alignment / `prefill_rows` contracts.
- `19834f3b1`: Added automatic lossless v1-to-v2 disk migration (`legacy_namespace` / `open_with_legacy`) for Qwen3.6 MLX.
- `1be70381b` + `0def8d1d5`: Added incremental `PageChunk` persistence (`reusable_page_chunks`, `prepare_held`), sparse GPU readback, parallel restore, and fixed `WriteSpec.reused_objects`.
- `6a6719d1b` + Metal commits (`7d4d0157e..89b5424ba`): Added opt-in decoupled CUDA relative attention admission for Inkling-2 plus Q-tiled Metal relative attention & hybrid FP4/FP8 grouped MoE prefill kernels (default-off pending qualification).
- `5f3a4a639`: Unified GPU cold staging and single combine for 0-ULP compacted MoE parity (`expert_store.rs`, `moe_evict.rs`, `moe.rs`).
- `bb4fc8d32`: Restored Linux `native-cuda` clippy hygiene after `PageChunk` and decoupled attention landings.
- `c7f3da0c2`: Added opt-in in-flight cold-prefix coalescing (`sched/coalesce.rs`, `FIFI_HONEYCOMB_COALESCE=1`, default-off).
- `5c27e7a97`: Added Honeycomb block-table KV8 CUDA kernels (`kv8_block_table.cu`) and shared `GpuKvBlockPool` (`kernels/cuda/resident/gpu_kv_pool.rs`).

- `027fe704c`: Routed shared grouped MoE codebook weights through `gemm_q_mmid`.
- `dd49a902c` / `a0037ba58` / `bc634f31d` / `16e9ae308`: Preserved pause/throttle counters in `would_throttle_spill`, validated Qwen3.6 shared start before tokenizer load, separated CPU build and GPU locks in `sanitizer_run.sh`, and checked Metal safetensors/MoE extents.
- `1535f241e` / `b09637841` / `985dbb89e` / `e4b1d75e4`: Unified `CardHost` onto shared `PooledStepHost<CardDevice>`, deduplicated `AsyncStageOwner` / `CompactedExpertStore` / MLX `HostCopy`, and reconciled child-tree budgets on `main`.
- `bba7d73f4` / `37690f18e` / `13c320b43`: Emitted and enforced structured GPU execution receipts, added double-buffered async `copy_stream` cold staging + non-sync `GemmQIds` upload, and promoted Metal Inkling grouped MoE & tiled relative attention to default-on.

### 2.2 Reconciled Wave 1 Commits (`task/program1-reconciled` on `13c320b43`)

1. **`9e4b59f8f`** *(orig `e085b6aeb` / `80d647582`)* — **API, Sampling & Host Grammar**:
   - Deterministic request `seed` (`SplitMix64`) across Chat, Completions, Anthropic, and Responses, reproducible across batch membership, reordering, cancellation, and prefix restoration, plus `n > 1` independent sibling choices via `choice_seed`.
   - `presence_penalty`, `frequency_penalty`, sparse `logit_bias` (strict vocab bounds validation), `logprobs`/`top_logprobs`, `stream_options.include_usage` (OpenAI Chat & Completions), and `/v1/system` reporting `"grammar_constrained": true`.
   - Host `LazyGrammarController` + `JsonSchemaMatcher` + `ToolCallConstraintMatcher` wired into `server/validate.rs`, `server/responses.rs`, and `server/anthropic.rs` (`response_format` `json_object`/`json_schema`, `tool_choice` `required` / named function / Anthropic `any` & `tool`).
2. **`6bee91a61`** *(orig `64ab9bc61` / `9e5ccf4dc`)* — **Blueprint & Ledger (`doc/`)**:
   - Source-grounded component blueprint, Option B (`PooledSessions` + `batch_worker` incremental convergence & retirement of outer `StepSessionPool`), resolution of the 6 architectural tensions, and forward research on Speculation, Multi-GPU, Vision, Embeddings/Reranking, LoRA, and Stateful Responses.
3. **`ec27dac0e`** *(orig `2e476bd43` / `596abdc66`, rebased over `13c320b43`)* — **Tenant Isolation & Crash-Safe `.slab` Sweep**:
   - Explicit `TenantId` + trusted namespace configuration (`server/auth.rs`, `server/config.rs`, `server/state.rs`) threading `tenant_scope` through `WarmTurnCache`, `PrefixStore`, `KvDisk` (`LoadIdentity` + tenant-scoped `legacy_namespace` migration + `reusable_page_chunks_in_scope`), `SessionParkStore` (`CausalNamespaceSpec`), and `sched::batch_worker`.
   - Reconciled `sched/coalesce.rs` (`c7f3da0c2`) with `LeaderView::tenant_scope` to prevent cross-tenant leader election or `prefix_catalog` leakage under `FIFI_HONEYCOMB_COALESCE=1`, and merged `dd49a902c` `record_spill_throttle` counters with `tenant_scope`.
   - Advisory `flock`-guarded startup sweep of orphaned `.slab` files in `SessionParkStore`.
4. **Wave 1 Audit Hardening (`HEAD`)** — **Deep Audit Closure & Route Verification**:
   - Wired `ExecutorOps::set_tenant_scope` across all 7 remaining store/disk-owning family executors (`FlintExecutor`, `BoltServe`, `Q36Executor`, `FlashExecutor`, `QwenResidentStep`, `CardSession`, `Q36CudaStep`) via shared `bind_step_tenant_scope` (un-gated from `native-cuda`), resolving `Flint` `LoadIdentity::unscoped` tenant bypass.
   - Captured `tenant_scope` on `AsyncPromoteJob` (`host_store.rs`), added `KvDisk::lookup_in_scope` + `PrefixStore::tenant_scope`, bound `executor.set_tenant_scope` in `batch_worker` `disk_wait_queue`, and scoped `Stored<'a>` in `spill_picks`/`stop_picks` (`tier.rs`) so concurrent switches and shutdown drains cannot cross-contaminate or eclipse another tenant's prefixes.
   - Added `"response_format"`, `"tool_choice"`, and `"tools"` to `/v1/completions` `UNSUPPORTED` (`400 bad_request`) alongside explicit verification across `/v1/chat/completions`, `/v1/messages`, and `/v1/responses`.

---

## 3. Live Integration Ledger (`task/program1-reconciled`)

| Track | Branch / Commit | Shared Interfaces Touched | Dependencies | Implementation Status | Production Wiring | Hardware Measurements | Qualification Results | Default Activation | Remaining Technical Gaps |
|---|---|---|---|---|---|---|---|---|---|
| **API & Sampling** | `task/program1-reconciled` (`9e4b59f8f`) | `Sampler`, `server/{validate,chat,completions,anthropic,responses,wire,sse,contract}.rs`, `sched/job.rs` | None | **Implemented** & reconciled onto `13c320b43`; OpenAPI fixture & schema validator synced | Production-wired across `/v1/chat/completions`, `/v1/completions`, `/v1/messages`, `/v1/responses` (host sampler) | CPU reference & end-to-end HTTP router suites verified; no hardware multi-seed throughput sweep yet | Reproducibility across batching, reorder, cancel, and prefix restore verified in `session.rs` & `chat.rs` tests | Enabled for all HTTP requests (`seed` honored; grammar triggers only when `response_format`/`tool_choice` requested) | GPU-resident device sampling coverage for penalties/bias/logprobs across batched CUDA/Metal paths |
| **Tenant Cache & Durability** | `task/program1-reconciled` (`ec27dac0e` + audit fix) | `server/{auth,config,state,chat,completions,anthropic,responses}.rs`, `WarmTurnCache`, `PrefixStore`, `KvDisk`, `SessionParkStore`, `sched/{batch_worker,coalesce}.rs`, `flint/mlx_kv_tier.rs`, `qwen36/resident/executor/kv_tier.rs` | API & Sampling (`9e4b59f8f`) | **Implemented** & reconciled over `13c320b43` (`legacy_namespace`, `PageChunk`, `coalesce` tenant guard, `AsyncPromoteJob` & `stop_picks`/`spill_picks` tenant scope) | Wired into HTTP middleware, `ExecutorOps` (all 7 stores wired), `HostStoreDisk`, `SessionParkStore`, and `sched::batch_worker` | NVMe restore on single-tenant Q36 (`status.md`); multi-tenant unit & HTTP isolation verified | Cross-tenant isolation + shared namespace reuse verified in `session.rs`, `kv_disk`, `session_park.rs`, `chat.rs`, `anthropic.rs`, `coalesce.rs`, `host_store_tests.rs`; `.slab` `flock` sweep tested | Tenant scope defaults to unscoped single-tenant when `tenant_keys` unconfigured; `SessionParkStore` default-ON (`Auto`) on Q36 Ampere+ only | `SessionParkStore::from_step_state_config` still refuses `sliding.is_some()` and non-uniform attention heads (`session_park.rs:3693-3708`) — Wave 2 |
| **Shared Execution & Blueprint** | `6bee91a61` | `doc/explanation/shared-execution-architecture-blueprint.md`, `PooledSessions`, `PooledStepHost`, `CardHost` (retired `b09637841`), `batch_worker`, `LoopStep`, `MetalStepRunner`, `c7f3da0c2` (`coalesce.rs`) | API/Sampling, Tenant Cache | **Blueprint complete** (`6bee91a61`); `PooledSessions` + `PooledStepHost<CardDevice>` + `LoopStep` + `batch_worker` live on `main` | `PooledSessions` live for Q36 & SenseNova CUDA; `Raon1` opt-in (`FIFI_RAON_POOLED_SESSIONS=1`); `MetalStepRunner` default-ON M4 Max | Q36 LoopStep (`status.md`), Metal M4 Max Inkling/Q36 (`status.md`) | Single-card Q36 Q8 & Raon-1 R4/R5 qualified; `StepMixPolicy`/`AdmissionPolicy` staged (`step_sessions.rs`) | `LoopStep` + `PooledSessions` default-ON for eligible Q36 `max_seqs > 1`; `FIFI_HONEYCOMB_COALESCE` default-off | Wiring `AdmissionPolicy`/`StepMixPolicy` into `batch_worker`; finishing MLX/Gemma4/Inkling convergence |
| **State Virtualization & Paging** | **`5c27e7a97` (`main`)** + staged `step_sessions.rs` / `paged_pool.rs` | `kernels/cuda/resident/{gpu_kv_pool,kv8_block_table}.rs`, `kv8_block_table.cu`, `PagedBlockPool`, `StateSlotPool`, `CellPool`, `CheckpointPlan`, `StepStateLayout` | Tenant Cache, Shared Execution | **Kernels + pool landed on `main` (`5c27e7a97`)**; `StepSessionPool` / `StateSlotPool` staged | `CellPool` & `StepStateLayout` live in `PooledSessions`; `GpuKvBlockPool` + `kv8_block_table.cu` landed on `main` (not yet replacing `CellPool` inside `PooledSessions`) | Kernels benchmarked in `5c27e7a97` unit/device tests | `kv8_block_table/tests.rs` + `paged_pool.rs` tests on `main`; end-to-end `PooledSessions` cutover pending | `CellPool` default-ON; `GpuKvBlockPool` awaiting Wave 2 `PooledSessions`/`LoopStep` wiring | Replacing `CellPool` (`grow_cuda`) inside `PartHost` with `GpuKvBlockPool`/`PagedBlockPool` + `StateSlotPool`; deleting `StepSessionPool` per Option B |
| **Grammar & Bitmask** | `9e4b59f8f` + staged `tail.rs:479` | `LazyGrammarController`, `JsonSchemaMatcher`, `ToolCallConstraintMatcher`, `apply_logit_bitmask` (`dead_code`), `server/{validate,responses,anthropic}.rs` | API & Sampling | **Host implemented** (`9e4b59f8f`); CUDA `apply_logit_bitmask` **staged** | HTTP schema/tool constraints wired end-to-end via host masking in `Sampler` (`is_grammar_mask_active` disables device shortlist); `/v1/completions` rejects unsupported fields `400` | Host unit + HTTP integration tests passed (`lazy_grammar` 13, `chat.rs`, `anthropic.rs`, `completions.rs`) | Host matcher & checkpoint/rollback qualified in unit suites | HTTP schema/tool constraints active on request; device bitmask (`tail.rs:479`) disabled/staged | Wiring `apply_logit_bitmask` into CUDA `DeviceStepper`/`LoopStep` to drop full-vocab D2H stalls; serializable `GrammarSnapshot` for preemption |
| **Throughput & Pipelining** | `task/concurrency-prof-q36-bolt` (`PROFILE_REPORT.md`) | `gemma4/{config,serve,resident/bolt*}.rs`, `qwen36/settings.rs`, `qwen/cuda/step/sessions.rs`, `family/step/moe.rs`, `batch_worker.rs` | Shared Exec, Paging | **Measured on Bolt E4B** (`bolt_b1`, `bolt_b2_nsys`); **Source audited on Q36** (`GROUPED_FROM = 9` in `moe.rs:30`) | Production-wired on `max_seqs <= 8` (`gemma4/config.rs:68`, `qwen36/settings.rs:1441`) | **RTX 3090 Bolt E4B** (`PROFILE_REPORT.md`): see Section 3.1 below. **Q36 GPU run** (`prof-q36-q1`) **blocked/queued** behind active `21 GiB` GPU lease | Both `max_seqs=16` CPU rejection gates verified (`exit 1`); Bolt `b1`/`b2` completed with 0 foreign GPU apps | `max_seqs > 1` batched window default-ON (`8` max); Bolt disables decode graph whenever `max_seqs > 1` | Lower/adapt `GROUPED_FROM = 9`; preserve decode CUDA graphs when `max_seqs > 1`; pipelined prefill-decode; persistent row-table + batched RoPE |
| **Speculative Convergence** | `[unbranched]` | `StepVerifyCoordinator`, `StepWindowModel`, `InFlightPipeline`, `CertifiedHeadScreen`, `VerifyCostModel`, `UnifiedDrafter` | Paging, Grammar, Pipelining | **Mixed**: `DFlash2`, `DSpark`, `RepeatDrafter` implemented; coordinators (`StepVerifyCoordinator`, `InFlightPipeline`, `UnifiedDrafter`, `Floodgates`, `GgufMtpHead`) **staged** | Opt-in single-session only (`FIFI_SENSENOVA_DFLASH2_GGUF` forces `pools_sessions = false`, `qwen/cuda/serve.rs:278`) | Single-stream opt-in device tests (`step_device_tests.rs`) | Single-session `DFlash2` / `DSpark` / `RepeatDrafter` tests exist; multi-stream `choose_rows` & `InFlightPipeline` unqualified | **Default-off** | Per-session draft KV contexts inside `PooledSessions`; wire `VerifyCostModel::choose_rows` + `StepVerifyCoordinator`; GPU `FloodgatesLora`/`GgufMtpHead` |
| **Multi-GPU Convergence** | `[unbranched]` | `PeerRing`, `CardStack`, `CardSession`, `ShardTable`, `TpPlacementBackend`, `PeerKvTier`, `DistributedStepGroup` (planned) | Tenant Cache, Paging, Arbitrage | **Split**: eager `CardSession` TP (`max_seqs = 1`) + standalone `PeerKvTier` implemented | `cuda_devices` opt-in single-seq eager on Q36; `PeerKvTier` tested in `DormantRecallStage` | PCIe P2P exchange & peer tier unit/device benchmarks exist on `main` | Multi-GPU eager Q36 tests & `PeerKvTier` loopback tests | Opt-in (`cuda_devices`), **default-off** | Pooled multi-GPU sessions (`max_seqs > 1`), KV-head sharding (dropping C-way KV duplication), heterogeneous `can_access` host-bounce & EP |
| **KV & MoE Arbitrage** | **`5f3a4a639` + `37690f18e` (`main`)** + staged `elastic_arena.rs` / `kv_expert_arbitrage.rs` | `CompactedExpertStore`, `StepMoeHeat`, `ElasticArena`, `VramBoundaryArbitrator`, `BlockExpertMask` | Paging, Multi-GPU | `CompactedExpertStore` (unified GPU cold staging + double-buffered async `copy_stream`) implemented; `ElasticArena` + `VramBoundaryArbitrator` + `BlockExpertMask` **staged** | `FIFI_MOE_EVICT=1` opt-in on Q36 & Raon-1; `PooledSessions` still uses fixed `15s` / `60%` heuristics | `FIFI_MOE_EVICT` & `5f3a4a639` 0-ULP parity measured | Parity tests on `main`; marginal arbitrage heuristics test-only | **Default-off** (`FIFI_MOE_EVICT`) | Wire `VramBoundaryArbitrator` + `ElasticArena` + `BlockExpertMask` into `PooledSessions` + `CompactedExpertStore` with per-layer `layer_expert_gen` |
| **Multimodal Vision** | `[unstarted]` | `PromptMessage`, `StepIo`, `LoopStep`, `gemma4`/`qwen36`/`nemotron35` model loaders | Shared Exec, Paging | **Unimplemented** (images explicitly rejected/elided) | Rejects non-text parts in Chat/Responses; elides Anthropic `"image"` with literal `[image omitted...]` | N/A | N/A | **Off / Refused** | Paired `mmproj` / `vision_tower` loading, ViT preprocessor, mixed dense embed trunk input, bidirectional vision prefix masks & multimodal `ChunkId`s |
| **Platform Services** | `[unstarted]` | `server/{router,responses}.rs`, `family::mem::lora` (planned), `ResponseStore` (planned) | Tenant Cache, Shared Exec, Paging, Grammar | **Unimplemented** (`FloodgatesLora` CPU `f32` staged in `speculate/floodgates.rs` only) | `/v1/embeddings` & `/v1/rerank` return 404; `responses.rs` rejects `store: true` / `previous_response_id` with 400 | N/A | N/A | **Off / Refused** | Prefill-only trunk job path (`max_output = 0`), pooled multi-adapter SGMV/Punica hooks + adapter cache key, durable tenant-isolated `ResponseStore` |

### 3.1 Observed RTX 3090 Concurrency Telemetry Summary (`PROFILE_REPORT.md`)

All Bolt E4B runs executed cleanly via `$HOME/bin/fifi-gpu-run --vram-gib 14` with `0` foreign compute apps present (`binary`: `5d611b2b7` release `enginesrv`):

- **Short context (`1536` prompt, `max_tokens=128`, `prefix_reuse=false`)**:
  - `ms1_graph0` (`max_seqs=1`, eager): wall `2.303 s`, agg gen `55.58 tok/s`, req decode `93.85 tok/s`, TTFT P50 `548.4 ms`, ITL P50/max `10.63 / 412.54 ms`, NVML `840.66 J` (`0.1523 gen tok/J`).
  - `ms1_graph1` (`max_seqs=1`, CUDA Graph): wall `1.805 s`, agg gen `70.91 tok/s`, req decode `102.15 tok/s`, TTFT P50 `554.1 ms`, ITL P50/max `9.82 / 17.45 ms`, NVML `614.45 J` (`0.2083 gen tok/J`).
  - `ms8` (`max_seqs=8`, decode graph forced OFF): `c=1 -> 2 -> 4 -> 8 -> 16`: agg gen `68.74 -> 60.49* -> 83.47* -> 121.03* -> 113.57* tok/s` (`*` reflects natural early EOS on some raw completions; active decode sum `c*mean_dec` scales `95.66 -> 159.9 -> 238.8 -> 306.2 tok/s` at `c=1,2,4,8`), TTFT P50 scales linearly `534.5 -> 1103.9 -> 2152.7 -> 4267.5 -> 5308.8 ms` (`13707.6 ms` max at `c=16`), ITL P50 rises `10.22 -> 12.51 -> 16.23 -> 25.04 -> 26.08 ms` (`442.07 ms` max ITL stall when slot `1ad` prefills `1536` tokens mid-decode at `c=16`).
- **Long context (`16384` prompt, `max_tokens=128`, `max_seqs=8`)**:
  - `c=1 -> 8`: agg gen `15.64 -> 14.79* tok/s` (req decode `62.10 -> 13.40 tok/s`, peak mem ctrl util `84%`), TTFT P50 `6138.2 -> 50847.8 ms`, ITL P50 `16.02 -> 79.82 ms`, Peak VRAM `6838 -> 8321 MiB`.
- **`nsys` (`1024`p / `64`g, `bolt_b2_nsys`)**:
  - `ms1_graph1_c1` eliminates `84,798` host `cudaLaunchKernel` calls (`1,325/step -> 1` `cudaGraphLaunch`). Because `max_seqs > 1` forces `use_decode_graph(false)` (`gemma4/serve.rs:816`), `ms8_c8` dispatches `297,339` eager kernels (`1,126.52 ms` API time), rebuilds pageable KV tables (`1,064.67 ms` `cudaMemcpyAsync`), launches `rope_gemma_kernel` per-row (`20,334` launches / `190.41 ms` vs `3,072` / `26.94 ms` at `c=1`), and runs 2 vocab LM-head passes when `m > 4` (`HEAD_COLUMNS = 4`).
- **Qwen3.6 (`qwen3_6_35b_a3b`)**:
  - Config gate verified (`max_seqs: 8` exit 0; `max_seqs: 16` exit 1). Source audit (`family/step/moe.rs:30`) identifies `GROUPED_FROM = 9`, which prevents grouped MoE GEMM dispatch across ALL admitted batches (`n <= 8`). GPU run (`prof-q36-q1`, `--vram-gib 22`) remains queued/blocked behind active shared GPU leases (`cap-I` `21 GiB`).

---

## 4. Architecture Ratchet & Inventory Accounting (`task/program1-reconciled` on `dd97833151`)

After rebasing onto `dd97833151` (`245e3c61b7` F3d NVMe cost modeling, `3e0081a40d` adaptive spill draining & bounded multi-ring async reads, `4f2fa4198d` optimization switch lifecycle audit, `0bfc8edee2` AGENTS condensation, and `dd97833151` centralized `MoeEvictController` rebalance cadence):
- Zero `executor_ops_impl` ratchet violations remain (`CardHost` retired upstream; remaining family executors implement `ExecutorOps::set_tenant_scope`).
- Child-tree budgets in `scripts/arch_budget.json` reflect reconciled `dd97833151` baselines plus Wave 1 additions: `qwen36` (`37,459`), `flash_next` (`29,078`), `flint` (`7,642`), `gemma4` (`6,714`), `inkling2` (`30,962`), `raon1` (`3,605`), and `qwen_cuda` (`3,067`); all 5 other child trees sit at mainline baselines.
- `flash_next::cuda::moe_block::source_plan` (`engine/src/family/qwen/flash_next/cuda/moe_block.rs:400`) passes `top_k = 1` to `plan_pairs` for filtered single-source subsets (`source_plan_maps_sorted_positions_to_chunk_pairs` inherited failure resolved with 0 net code lines).
- `scripts/qual_facts.json` regenerated on tip via `python3 scripts/qual_inventory.py generate`.
