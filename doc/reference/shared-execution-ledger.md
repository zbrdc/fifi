# Shared Execution Integration Ledger

- **Baseline commit**: `5d611b2b7` (`refactor(residency): the residency manager reads cgroup boundedness through HostFacts`)
- **Companion design document**: [Shared execution architecture blueprint](../explanation/shared-execution-architecture-blueprint.md)
- **Related status & reference docs**: [Current status](../explanation/status.md), [Prefix reuse](../explanation/prefix-reuse.md), [Memory planning](../explanation/memory.md), [HTTP API](../reference/http-api.md)

This reference tracks the cross-program dependency graph (Programs 1–5, Lanes A–K), the initial live Integration Ledger anchored at `5d611b2b7`, and the pre-existing `arch_ratchet.py` / `capability-matrix.md` drift observed at baseline.

Status vocabulary per `AGENTS.md`: **merged** | **implemented** | **production-wired** | **enabled-by-default** | **measured** | **qualified** | **staged** (`dead_code` / test-only). Each column reports status strictly from verified files and git metadata at `5d611b2b7`; unmerged changes inside other active scratch worktrees are recorded by branch/commit metadata without assuming uninspected working-tree diffs.

---

## 1. Programs 1–5 (Lanes A–K) Dependency Graph

The Shared Execution and Production Integration Program organizes active `5d611b2b7` worktrees and staged subsystems into five programs spanning eleven execution lanes (`A`–`K`):

- **Program 1 — Core Convergence & Pooled Runtime**:
  - **Lane A** (`task/arch-shared-exec-blueprint`): Source-grounded architecture blueprint, Option B convergence decision, contracts, and integration ledger.
  - **Lane H** *(unbranched core track)*: Consolidate `PooledStepHost` + `CardHost` -> single shared `PooledSessions` / `batch_worker` host; wire `AdmissionPolicy`, `AdmissionCounters`, `StepMixPolicy`, and `CheckpointPlan` into `batch_worker` and `PooledSessions`; retire `StepSessionPool` / `StepBatchCoordinator`.
- **Program 2 — Memory Virtualization, Arbitrage & Sparse Execution**:
  - **Lane I** *(unbranched memory track)*: Replace `CellPool` + `State::grow_cuda` contiguous reallocation with `PagedBlockPool` + `StateSlotPool` virtual block tables; drive `CompactedExpertStore` via `VramBoundaryArbitrator` + `ElasticArena` + `BlockExpertMask`; extend `StepDormantExecutor` / `SparseExec` beyond `DormantMode::Exact` for pooled sessions.
- **Program 3 — Durability, Cache Identity & Family Step Convergence**:
  - **Lane B** (`task/wave1-tenant-cache-durability`): Multi-tenant prefix cache scoping, `SessionParkStore` R4/R5 semantic anchor hardening, and heterogeneous attention/sliding-window support (`session_park.rs:3693`).
  - **Lane D** (`task/inkling-decoupled-attn`): Decouple Inkling-2 attention / walk toward shared `family::step` (`inkling2` code-line reduction).
  - **Lane E** (`task/gemma4-slice5`): Converge Gemma 4 / Bolt (E4B & 31B) shared `Walk` + `StepStateLayout` + `PooledSessions` / R4 parking.
  - **Lane G** (`task/kv-s4-integrate`, `task/kv-s4-v1-migrate`, `task/prefill-det-f1`, `nvme-determinism-first`): Canonical `step-state-v2` disk snapshots across MLX families, lossless v1->v2 migration, and `disk_numeric_path` determinism (`prefill_rows`, NVMe ordering).
- **Program 4 — Grammar, Speculative Verification & Concurrency Qualification**:
  - **Lane C** (`task/wave1-api-sampler-grammar`): Wire `LazyGrammarController` + JSON-schema/tool matchers into HTTP validation (`server/validate.rs`, `server/responses.rs`), enable `apply_logit_bitmask` on CUDA `DeviceStepper`/`LoopStep`, and add serializable grammar snapshots for preemption/rollback.
  - **Lane F** (`task/concurrency-prof-q36-bolt`): Measure and qualify concurrent `PooledSessions` + `WindowWalk` + `SessionParkStore` under real Qwen3.6 & Bolt workloads.
  - **Lane J** *(unbranched speculative track)*: Converge `StepVerifyCoordinator` + `InFlightPipeline` + `VerifyCostModel::choose_rows` + `UnifiedDrafter` to run batched multi-lane speculation inside `PooledSessions` with grammar rollback and `DeltaCheckpoints`.
- **Program 5 — Multi-GPU Pooled Execution & Platform Capabilities**:
  - **Lane K** *(unbranched multi-GPU & platform track)*: Converge `CardStack`/`PeerRing` + `TpPlacementBackend` + `PeerKvTier` + `PeerGpuCoPlacementPlan` onto pooled multi-GPU sessions; implement vision (`mmproj`), `/v1/embeddings` & `/v1/rerank`, runtime LoRA, and stateful `/v1/responses` (`ResponseStore`).

```mermaid
flowchart LR
    LA["Lane A: Architecture Blueprint & Ledger\n(Program 1, task/arch-shared-exec-blueprint)"]
    LH["Lane H: PooledSessions + batch_worker\nConvergence & CardHost Merge (Program 1)"]
    LB["Lane B: Tenant Cache Identity & SWA Park\n(Program 3, task/wave1-tenant-cache-durability)"]
    LC["Lane C: HTTP Grammar + Bitmask & Snapshots\n(Program 4, task/wave1-api-sampler-grammar)"]
    LD["Lane D: Inkling Decoupled Attention\n(Program 3, task/inkling-decoupled-attn)"]
    LE["Lane E: Gemma 4 / Bolt Shared Walk\n(Program 3, task/gemma4-slice5)"]
    LF["Lane F: Concurrency Profiling Q36 & Bolt\n(Program 4, task/concurrency-prof-q36-bolt)"]
    LG["Lane G: KV step-state-v2 & Determinism\n(Program 3, kv-s4 / prefill-det-f1)"]
    LI["Lane I: PagedBlockPool + StateSlotPool\n+ VramBoundaryArbitrator (Program 2)"]
    LJ["Lane J: Pooled StepVerifyCoordinator +\nUnifiedDrafter (Program 4)"]
    LK["Lane K: Multi-GPU Pooled + Vision /\nEmbeddings / LoRA / Responses (Program 5)"]

    LA --> LH
    LA --> LI
    LA --> LB
    LA --> LC
    LB --> LH
    LB --> LI
    LC --> LJ
    LG --> LB
    LH --> LF
    LH --> LI
    LI --> LJ
    LH --> LJ
    LD --> LE
    LE --> LF
    LI --> LK
    LJ --> LK
    LB --> LK
    LC --> LK
```

> **Note on auxiliary repository tooling branch**: `task/pi-lens-switch` (`c42a26a8b`) toggles `pi-lens` formatting/clippy repository tooling and sits outside runtime execution critical paths.

---

## 2. Initial Live Integration Ledger (`5d611b2b7`)

### 2.1 Active Lanes & Worktrees Observed in Repository Metadata

| Lane / Track | Branch / Worktree | Commit | Shared Interfaces Affected | Dependencies | Implementation Status | Production Wiring | Hardware Measurements | Qualification Results | Default Activation | Remaining Technical Uncertainties |
|---|---|---|---|---|---|---|---|---|---|---|
| **P1 / Lane A** | `task/arch-shared-exec-blueprint`<br>`.../5d611b2b7/arch-shared-exec-blueprint/wt` | `5d611b2b7` (+ doc commit on branch) | `doc/explanation/shared-execution-architecture-blueprint.md`, `doc/reference/shared-execution-ledger.md` | None (baseline audit) | **Implemented** (documentation deliverables + `check_doc_links.py` & `qual_inventory.py` checks) | Docs only (`doc/`); runtime untouched | N/A | `check_doc_links.py` clean; `qual_inventory.py` baseline ratchet drift documented below | N/A | Resolving `CardHost` vs `PooledStepHost` ownership & `arch_ratchet.py` budgets in code slices |
| **P1 / Lane H** *(core convergence)* | *[unbranched; staged components on `main`]* | `5d611b2b7` | `PooledSessions`, `PartHost`, `PooledStepHost`, `CardHost`, `batch_worker`, `AdmissionPolicy`, `StepMixPolicy`, `CheckpointPlan`, `StepSessionPool` | Lane A, Lane B | **Mixed**: `PooledSessions`/`batch_worker`/`LoopStep`/`CheckpointPlan` implemented; `StepSessionPool`/`StepBatchCoordinator`/`AdmissionPolicy`/`StepMixPolicy` **staged** (`dead_code`/tests) | `PooledSessions` + `batch_worker` wired for Qwen3.6 & SenseNova CUDA; `Raon1` opt-in (`FIFI_RAON_POOLED_SESSIONS=1`) | Baseline Qwen3.6 RTX 3090 LoopStep measured (29 Nov `status.md`) | Single-card Qwen3.6 Q8 & Raon-1 R4/R5 qualified (`status.md`, `851160e79`); `StepSessionPool`/`StepMixPolicy` unmeasured in live worker | **Enabled-by-default**: `LoopStep` + `PooledSessions` when `max_seqs > 1` on eligible Qwen3.6 CUDA; `MetalStepRunner` default-ON on M4 Max (`>= 28 GiB`, `metal_serve.rs:5-9`) | Exact `StepMixPolicy` row tuning under mixed long-prefill + multi-decode traffic; eliminating `executor_ops_impl` ratchet violations |
| **P2 / Lane I** *(memory & MoE arbitrage)* | *[unbranched; staged modules on `main`]* | `5d611b2b7` | `PagedBlockPool`, `StateSlotPool`, `CellPool`, `ElasticArena`, `BlockExpertMask`, `VramBoundaryArbitrator`, `CompactedExpertStore`, `SparseExec`, `StepDormantExecutor` | Lane A, Lane H, Lane B | **Mixed**: `CompactedExpertStore`/`StepDormantExecutor`/`SparseExec` implemented; `PagedBlockPool`, `StateSlotPool`, `ElasticArena`, `kv_expert_arbitrage`, `CellPool::grow_total`/`shrink_total` **staged** (`dead_code`/tests) | `CompactedExpertStore` wired opt-in (`FIFI_MOE_EVICT=1`) in Qwen CUDA & Raon-1 CUDA; `SparseExec` wired opt-in (`INFERENCE_QWEN36_SPARSE_ATTN=1`); `PooledSessions` uses `CellPool` | `FIFI_MOE_EVICT` & Inkling-2 Phase B overlap measured (`status.md`, `docs/plans/hetero-exec-phase-a-audit.md`) | `SparseExec` qualified opt-in on single-session; pooled `LoopStep` refuses `DormantMode::Sparse` (`sessions.rs:407`) | **Default-off** for `CompactedExpertStore` (`FIFI_MOE_EVICT`), `SparseExec`, and staged arbitrage modules (`ElasticArena`, `PagedBlockPool`) | Indirect `block_table` performance in `attn_prep`/`attn_decode_q8` vs contiguous KV; `CompactedExpertStore` graph recapture vs mailbox latency under multi-row batches |
| **P3 / Lane B** | `task/wave1-tenant-cache-durability`<br>`.../5d611b2b7/wave1-tenant-cache-durability/wt` | `5d611b2b7` | `SessionParkStore`, `PrefixStore`, `HostStoreDisk`, `StepStateLayout`, `server/engines.rs` / tenant identity | Lane A, Lane G | **Baseline on `5d611b2b7`**: `SessionParkStore` R4/R5 + SHA-256 NVMe spill & `PrefixIdentity` implemented | Wired in `LoopStep`/`QwenResidentStep`/`PooledStepHost` | 29 Nov NVMe restore measured on Qwen3.6 (33K/67K/128K, `status.md`) | R4/R5 anchors + corruption fallback qualified (`851160e79`, Qwen3.6 & Raon-1) | **Default-ON (`Auto`)** on Ampere+ discrete Qwen3.6 (`session_park.rs:582`); **default-off** on SM72/Xavier & `from_step_state_env` (`:3662`) | Removing `sliding.is_some()` and uniform-head refusal in `SessionParkStore::from_step_state_config` (`:3693-3708`); tenant isolation keys |
| **P3 / Lane D** | `task/inkling-decoupled-attn`<br>`.../5d611b2b7/inkling-decoupled-attn/wt` | `5d611b2b7` | `family/inkling2/*`, `family::step::{walk,attend,layout}` | Lane A | **Baseline on `5d611b2b7`**: Inkling-2 uses own CUDA/CPU walk (4,731 CUDA / 4,630 CPU lines in `capability-matrix.md`); M4 Max Inkling-2-Mini native Metal promoted (`471fc2d28`) | Production-wired single-session CUDA/CPU/Metal | 20 Nov Inkling/M4 Max & 29 Nov Metal prefix-reuse measured (`status.md`) | Inkling-2 CUDA & Inkling-2-Mini Metal `<=32K` qualified (`989b90960`, `24c16d91a`) | Inkling-2-Mini native Metal default-ON M4 Max `<=32K`; CUDA/CPU Inkling-2 default single-session | Decoupling Inkling loop attention sites (`Site::Depth` + sliding/full convs) into shared `family::step` without `arch_ratchet.py` +5,452 overrun |
| **P3 / Lane E** | `task/gemma4-slice5`<br>`.../5d611b2b7/gemma4-slice5/wt` | `5d611b2b7` | `family/gemma/gemma4/*`, `family::step::{layout,walk}` | Lane A, Lane D | **Baseline on `5d611b2b7`**: Bolt E4B (own 2,937 lines) + Gemma 4 31B step (`e2e4c5cb9`) landed on `main` | Bolt E4B production-wired (`serve.rs:275`); Gemma 4 31B step on shared `Walk` (`e2e4c5cb9`) | 29 Nov Bolt E4B RTX 3090 measured (`status.md`) | Bolt E4B qualified (`status.md`); Gemma 4 31B synthetic device gate (`e2e4c5cb9`) | Bolt E4B default-ON single/pooled serve | Multi-head asymmetric KV (`num_global_key_value_heads = 1` / `kv_shared_layers` / `head_dim 256+512`) inside `PooledSessions` + `SessionParkStore` |
| **P3 / Lane G** | `task/kv-s4-integrate` (`.../kv-s4-integrate/wt`)<br>`task/kv-s4-v1-migrate` (`.../kv-s4-v1-migrate/wt`)<br>`task/prefill-det-f1` (`.../prefill-det-f1/wt`)<br>`.../989b90960/nvme-determinism-first/wt` | `440ca30ad`<br>`f54f34ffb`<br>`d62580a00`<br>`5d611b2b7` | `family/kv_disk`, `step/state_disk.rs`, `StepStateLayout`, `qwen36/resident`, `flint`, `inkling2` (`disk_numeric_path`) | None (`main` children/siblings) | Off-`main` branches (`440ca30ad` MLX `step-state-v2`, `f54f34ffb` v1->v2 migration, `d62580a00` `prefill_rows` in `disk_numeric_path`) | Not yet fast-forwarded to `main` (`5d611b2b7`) | Unmeasured on `main` | Pending review/rebase onto `5d611b2b7` | **Not on `main`** | Reconciling MLX `step-state-v2` migration parity and prefill determinism hashes across SM72/SM86/Apple Silicon |
| **P4 / Lane C** | `task/wave1-api-sampler-grammar`<br>`.../5d611b2b7/wave1-api-sampler-grammar/wt` | `5d611b2b7` | `Sampler`, `LazyGrammarController`, `apply_logit_bitmask`, `server/validate.rs`, `server/responses.rs`, `server/router.rs`, `sched/admission.rs` | Lane A | **Baseline on `5d611b2b7`**: `LazyGrammarController` + `Sampler` grammar checkpoints & `apply_logit_bitmask` **implemented/unit-tested**; HTTP endpoints reject `json_object`/`json_schema`/required tool (`server/validate.rs:148`) | **Unwired at HTTP edge** (`/v1/system` reports `"grammar_constrained": false`); `apply_logit_bitmask` is `dead_code` (`tail.rs:475`) | Host & CUDA `logit_mask` unit tests only | Device stepper grammar fallback verified in unit tests (`stepper.rs:823`) | **Disabled / HTTP 400** at `5d611b2b7` | Concrete JSON-schema/tool-call `ConstraintMatcher` engine + `GrammarSnapshot` serialization for `SessionParkStore` preemption |
| **P4 / Lane F** | `task/concurrency-prof-q36-bolt`<br>`.../5d611b2b7/concurrency-prof/wt` | `5d611b2b7` | `PooledSessions`, `WindowWalk`, `batch_worker`, `gemma4/serve.rs`, `SessionParkStore` | Lane H, Lane E | **Baseline on `5d611b2b7`**: Qwen3.6 `WindowWalk` (2..=16 rows) and Bolt concurrent pools implemented on `main` | Production-wired when `max_seqs > 1` (`step_batched_window` default-ON) | 29 Nov multi-sequence concurrency numbers incomplete for Q36+Bolt combined campaign (`status.md` single-stream focused) | Existing unit/device concurrency tests (`card_session_isolation_tests.rs`, `batch_worker_tests.rs`) | **Enabled-by-default** for Qwen3.6 `max_seqs > 1` (`FIFI_STEP_BATCHED_WINDOW` default on) | Profiling mixed prefill/decode tail-latency (TTFT/TPOT) and `StepMixPolicy` saturation points on 24 GB SM86 |
| **P4 / Lane J** *(speculative convergence)* | *[unbranched; staged modules on `main`]* | `5d611b2b7` | `StepVerifyCoordinator`, `StepWindowModel`, `InFlightPipeline`, `CertifiedHeadScreen`, `VerifyCostModel`, `UnifiedDrafter`, `VerifySpecState`, `SpeculativeDecode` | Lane H, Lane I, Lane C | **Mixed**: `DFlash2` on `LoopStep` (`spec_host.rs`), `DSpark` on Inkling-2, `RepeatDrafter` on MLX implemented; `StepVerifyCoordinator`, `InFlightPipeline`, `CertifiedHeadScreen`, `UnifiedDrafter`, `VerifyCostModel::choose_rows`, `FloodgatesDrafter`, `GgufMtpHead` **staged** (`dead_code`/tests) | `DFlash2` opt-in (`FIFI_SENSENOVA_DFLASH2_GGUF`, disables `PooledSessions` at `qwen/cuda/serve.rs:278`); `DSpark` opt-in (`FIFI_INKLING_DSPARK_GGUF`); MLX `RepeatDrafter` opt-in | Single-stream `DFlash2`/`DSpark`/`RepeatDrafter` tested (`step_device_tests.rs`) | Single-session `DFlash2` & `DSpark` prefix/tap/rollback tests exist; multi-lane `choose_rows` & `InFlightPipeline` unqualified on hardware | **Default-off** (all neural drafters opt-in; MLX N-gram off unless configured) | Multi-session batching for condition-tapped drafters (`DFlash2` KV ring per seq), GPU `FloodgatesLora` & `GgufMtpHead` kernels, grammar rollback inside `PooledSessions` |
| **P5 / Lane K** *(multi-GPU & platform)* | *[unbranched; partial multi-GPU on `main`, platform unstarted]* | `5d611b2b7` | `PeerRing`, `CardStack`, `CardSession`, `ShardTable`, `TpPlacementBackend`, `PeerKvTier`, `server/{messages,anthropic,responses,router,config}.rs`, `family::mem::lora` (new) | Lanes B, C, I, J | **Split**: `CardSession`/`PeerRing`/`ShardTable`/`TpPlacementBackend` implemented (`max_seqs=1` Qwen3.6 CUDA); `PeerKvTier` implemented & unit-tested; **Vision**, **Embeddings/Rerank**, **Runtime LoRA** (outside CPU `FloodgatesLora`), **Stateful Responses** unimplemented (`400`/`404`/`[image omitted]`) | Multi-GPU `cuda_devices` wired opt-in (`Q36Options`, eager single-seq only); `PeerKvTier` wired in `DormantRecallStage` (`FIFI_KV_DORMANT_PEER_DEVICE`); platform features explicitly refused | PCIe P2P (`docs/development/qwen36-p2p-*.md`) & `PeerKvTier` device tests exist (`status.md` single-GPU only for 29 Nov) | Multi-GPU eager Q36 device tests (`card_*_device_tests.rs`); `PeerKvTier` loopback/peer tests (`peer_tier.rs:1568`) | Multi-GPU **opt-in** (`cuda_devices`); `PeerKvTier` **default-off**; Multimodal/Embeddings/LoRA/Stateful Responses **off/refused** | Heterogeneous topology (`can_access` false fallback), KV-head sharded vs replicated paging, bidirectional image attention masks in `LoopStep`, batched multi-adapter CUDA kernels, durable `ResponseStore` |

---

## 3. Pre-Existing Architecture Ratchet & Capability Matrix Drift (`5d611b2b7`)

Running `python3 scripts/qual_inventory.py validate` and `python3 scripts/arch_ratchet.py report` cleanly at commit `5d611b2b7` reveals three pre-existing architecture checks failing **prior to** any changes from this program:

1. **Stale capability matrix line counts** (`docs/development/reference/capability-matrix.md:3`):
   - `qual_inventory.py validate` reports:
     `validate: architecture note: docs/development/reference/capability-matrix.md: 3 line counts moved more than 10 percent; refresh with python3 scripts/arch_ratchet.py matrix`
2. **Five child-tree code-line budget overruns** (`scripts/arch_budget.json`):

| Child Tree | Budget (`scripts/arch_budget.json`) | Actual (`5d611b2b7`) | Delta | Primary Driver |
|---|---:|---:|---:|---|
| `qwen36` | 36,516 | 36,595 | +79 | Accumulated Qwen3.6 CUDA/resident additions |
| `raon1` | 2,434 | 3,753 | +1,319 | `CompactedExpertStore` + `PooledDeviceStep` adapter (`raon1/cuda.rs`, `raon1/serve.rs`) |
| `inkling2_mini` | 5,908 | 5,957 | +49 | Native Metal integration / prefix-reuse wiring |
| `inkling2` | 22,949 | 28,401 | +5,452 | CUDA projection fallback, `DSpark` / CPU / MoE eviction code |
| `qwen_cuda` | 1,178 | 3,523 | +2,345 | `LoopStep` (`qwen/cuda/step.rs`), pooled sessions (`qwen/cuda/step/sessions.rs`), `CardHost` (`qwen/cuda/serve.rs`) |

3. **Two `executor_ops_impl` forbidden-pattern violations**:
   - `engine/src/family/qwen/cuda/serve.rs`: `1` actual (`struct CardHost` implementing `ExecutorOps` at `:613`) vs `0` allowed.
   - `engine/src/family/step/pooled_host.rs`: `1` actual (`struct PooledStepHost<D>` implementing `ExecutorOps` at `:302`) vs `0` allowed.

### Recommended Clean Remediation Sequence

1. **Do not mask `executor_ops_impl` via budget bumps**: Complete Program 1 / Lane H by converging `CardHost` (`qwen/cuda/serve.rs:487`) into `PooledStepHost` (making `LoopStep` implement `PooledDeviceStep`), and lifting `ExecutorOps for PooledSessions<E>` (`pooled_sessions.rs:2206`) directly into the shared executor layer so neither `qwen/cuda/serve.rs` nor `step/pooled_host.rs` requires its own `ExecutorOps` impl.
2. **Pay down child-tree line counts during Convergence Lanes**:
   - Move `qwen/cuda/step/*` generic mechanics (non-Qwen-specific `LoopStep` scheduling/part management) directly under `family/step/` to bring `qwen_cuda` back below `1,178`.
   - Complete Lane D (`task/inkling-decoupled-attn`) and Raon-1 cleanup to drive `inkling2` and `raon1` below their budgets.
   - Run `python3 scripts/arch_ratchet.py matrix` (and update `scripts/arch_budget.json` only with explicit justified reasons where shared capability truly moved) before fast-forwarding convergence slices.
