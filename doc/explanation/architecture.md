# Architecture

This page describes the structure of the `fifi` engine at commit `d21c3a79e8`. It makes no performance claim. [Benchmarks](benchmarks.md) carries the measured numbers.

The engine is one library crate, `fifi`, and two binaries, `fifisrv` and `fifieval`. `engine/src/lib.rs` declares the library modules. [Memory](memory.md) explains the memory plan. [Prefix reuse](prefix-reuse.md) explains the saved-state path.

## Subsystems

The counts come from the `archify` code analysis of this commit. The analysis excludes test files.

| Subsystem | Files | Lines | Functions | Traits |
|---|---|---|---|---|
| `engine/src/family/` | 538 | 541,856 | 13,439 | 68 |
| `engine/src/kernels/` | 240 | 125,120 | 2,945 | 6 |
| `engine/src/server/` | 46 | 69,557 | 1,056 | 1 |
| `engine/src/sched/` | 9 | 22,888 | 387 | 0 |
| `engine/src/tokenizer/` | 15 | 18,829 | 511 | 1 |
| `engine/src/weights/` | 23 | 18,652 | 400 | 4 |
| `engine/src/expert_tier/` | 16 | 11,376 | 249 | 5 |
| `engine/src/capability/` | 8 | 8,852 | 128 | 0 |
| `engine/src/eval/` | 8 | 6,339 | 65 | 0 |
| `engine/src/bin/` | 1 | 2,886 | 43 | 0 |
| `engine/src/` root files | 8 | 2,480 | 72 | 0 |
| `engine/src/text/` | 2 | 1,886 | 30 | 0 |
| `engine/src/tensor/` | 1 | 222 | 8 | 0 |

Table 1. Source size per subsystem.

| Subsystem | Responsibility | Module documentation |
|---|---|---|
| `engine/src/server/` | HTTP routes, request validation, engine configuration, residency | `engine/src/server/mod.rs` names the contract `api/openapi.yaml` |
| `engine/src/sched/` | Admission, job queue, engine thread, paged KV pool | `engine/src/sched/worker.rs`, `engine/src/sched/batch_worker.rs`, `engine/src/sched/job.rs` |
| `engine/src/family/` | Model families and the shared execution path | `engine/src/family/step/mod.rs` |
| `engine/src/kernels/` | Device and host kernels | `engine/src/kernels/cuda/mod.rs`, `engine/src/kernels/metal/mod.rs`, `engine/src/kernels/ane/mod.rs` |
| `engine/src/tokenizer/` | Tokenizer and chat-template ownership | `engine/src/tokenizer/mod.rs` |
| `engine/src/weights/` | Checkpoint readers | `engine/src/weights/gguf.rs`, `engine/src/weights/safetensors_shards.rs` |
| `engine/src/expert_tier/` | Routed experts split between device memory, host CPU, and page cache | `engine/src/expert_tier/mod.rs` |
| `engine/src/capability/` | Hardware capability report and model preflight | `engine/src/capability/mod.rs` |
| `engine/src/eval/` | Model-quality evaluation for `fifieval` | `engine/src/eval/mod.rs` |
| `engine/src/text/` | Text utilities served beside inference | `engine/src/text/mod.rs` |
| `engine/src/tensor/` | Tensor helper | `engine/src/tensor/mod.rs` |
| `engine/src/` root files | Crate root, memory policy, storage guard, digests, environment switches | `engine/src/lib.rs`, `engine/src/memory.rs`, `engine/src/storage_guard.rs`, `engine/src/digest.rs`, `engine/src/env_switch.rs` |

Table 2. Responsibility of each subsystem.

## Request path

`engine/src/server/router.rs:41` starts the route table. The table ends at line 121. [HTTP API reference](../reference/http-api.md) describes each route.

A chat request follows eight steps:

1. The router calls the handler. `chat()` is at `engine/src/server/chat.rs:58`.
2. `read_body()` reads at most 16 MiB. `MAX_BODY_BYTES` is at `engine/src/server/chat.rs:39`.
3. `reply()` parses the body, resolves the engine, and checks the response cache. It is at `engine/src/server/chat.rs:113`.
4. `submit_many_for_tenant()` builds the admission request. It is at `engine/src/server/chat.rs:282`.
5. `admit_many_for_tenant()` applies the admission policy. It is at `engine/src/server/chat.rs:478`.
6. `publish_job()` sends the job to the engine thread. It is at `engine/src/sched/worker.rs:455`.
7. The engine thread runs the job. `run_job()` is at `engine/src/sched/worker.rs:1805`.
8. The executor decodes one window per tick. [Execution contracts](#execution-contracts) names the types.

`engine/src/sched/job.rs:579` defines a job. A job carries portable data only. `engine/src/sched/worker.rs` runs one OS thread per engine. `engine/src/sched/batch_worker.rs` runs up to `max_seqs` sessions on that thread.

`engine/src/server/tokenize.rs` holds the token, template, and spell-check handlers. These handlers use the tokenizer. They do not start a generation job.

## Admission

`engine/src/sched/admission.rs` holds the live `AdmissionCounters`, `StepMixPolicy`, and preemption selection contracts. `engine/src/family/admission.rs:390` computes the memory demand of a load. (The staged `AdmissionPolicy`, `ChunkBudget`, and `family::step_sessions` types were retired in `#334` Slice 2.)

| Plan result | Engine action |
|---|---|
| The plan fits | The engine loads the model. The scheduler admits the request. |
| The plan does not fit | `refuse_plan()` at `engine/src/family/admission.rs:279` returns the refusal. The refusal names the engine, the family, and the failed part. |

Table 3. Load-plan result and engine action.

## Execution contracts

The scheduler talks to a model through two traits. `TokenStepper` is the model side of one session. `engine/src/family/session.rs:35` defines it. `ExecutorOps` is the set of calls the engine worker makes on an executor. `engine/src/family/executor.rs:473` defines it.

Generic adapters turn the step of a model into an executor:

| Adapter | Requires | Provides | Definition |
|---|---|---|---|
| `SerialDecode<S>` | `S: TokenStepper` | `ExecutorOps` | `engine/src/family/executor.rs:1752` |
| `SpeculativeDecode<S, D>` | `S: WindowModel`, `D: Drafter` | `ExecutorOps` | `engine/src/family/executor.rs:2390` |
| `EitherExecutor<A, B>` | two executors | `ExecutorOps` | `engine/src/family/executor.rs:2799` |
| `PooledStepHost<D>` | `D: PooledDeviceStep` | `TokenStepper`, `ExecutorOps` | `engine/src/family/step/pooled_host.rs:690`, `engine/src/family/step/pooled_host.rs:797` |
| `PooledSessions<E>` | `E: PartHost` | `ExecutorOps` | `engine/src/family/pooled_sessions.rs:4942` |

Table 4. Generic adapters between a model step and the scheduler.

Nine types implement `ExecutorOps` directly. The build condition names the Cargo feature and the platform that compile the type.

| Implementor | Model family | Build condition | Definition |
|---|---|---|---|
| `NemotronExecutor<S>` | `nemotron` | none | `engine/src/family/nemotron/nemotron35/executor.rs:358` |
| `FlintExecutor` | `flint` | `native-mlx` on an Apple silicon Mac | `engine/src/family/flint/mlx_executor.rs:713` |
| `FlashExecutor` | `qwen` | `native-mlx` on an Apple silicon Mac | `engine/src/family/qwen/flash_next/resident/executor.rs:696` |
| `Q36Executor` | `qwen` | `native-mlx` on an Apple silicon Mac | `engine/src/family/qwen/qwen36/resident/executor.rs:1504` |
| `QwenResidentStep<'_>` | `qwen` | `native-cuda` on Linux | `engine/src/family/qwen/qwen36/cuda/executor.rs:195` |
| `CardSession` | `qwen` | `native-cuda` on Linux | `engine/src/family/qwen/qwen36/cuda/card_session.rs:937` |
| `BoltServe` | `gemma` | `native-cuda` | `engine/src/family/gemma/gemma4/serve.rs:288` |
| `Executor` | `inkling` | `native-mlx` on an Apple silicon Mac | `engine/src/family/inkling/inkling2_mini/factory.rs:451` |
| `ReplyExecutor` | `fake` | none | `engine/src/server/fake.rs:38` |

Table 5. Direct production `ExecutorOps` implementors. The `fake` family replays a fixed reply. It runs no model.

| Scope | `TokenStepper` implementor | Definition |
|---|---|---|
| `qwen` | `Q36Step`, `Q36WindowStep` | `engine/src/family/qwen/qwen36/resident/executor.rs:228`, `engine/src/family/qwen/qwen36/resident/executor.rs:404` |
| `qwen` | `ServeStep` | `engine/src/family/qwen/qwen36/resident/tool_forward.rs:378` |
| `qwen` | `QwenResidentStep`, `CardSession` | `engine/src/family/qwen/qwen36/cuda/executor.rs:99`, `engine/src/family/qwen/qwen36/cuda/card_session.rs:830` |
| `qwen` | `FlashStep`, `FlashStepper` | `engine/src/family/qwen/flash_next/resident/executor.rs:183`, `engine/src/family/qwen/flash_next/cuda/executor.rs:96` |
| `qwen` | `TokenDriver<D, F>`, `ChunkDriver<D, F>` | `engine/src/family/qwen/flash_next/cuda/driver.rs:890`, `engine/src/family/qwen/flash_next/cuda/driver/chunk.rs:694` |
| `qwen` | `HostLoopStep` | `engine/src/family/qwen/sensenova/serve.rs:175` |
| `nemotron` | `Step` | `engine/src/family/nemotron/nemotron_h_moe/step.rs:735` |
| `nemotron` | `StackScoreStep<S>` | `engine/src/family/nemotron/nemotron35/stack_score.rs:13` |
| `nemochonk` | `Step`, `ServeStep` | `engine/src/family/nemochonk/step.rs:504`, `engine/src/family/nemochonk/step.rs:674` |
| `nemochonk` | `CudaStep` | `engine/src/family/nemochonk/cuda_step.rs:1173` |
| `inkling` | `CpuForward`, `Stepper` | `engine/src/family/inkling/inkling2/serve.rs:545`, `engine/src/family/inkling/inkling2_mini/factory.rs:419` |
| `gemma` | `Step<'_>` | `engine/src/family/gemma/gemma4/serve.rs:208` |
| `flint` | `Step` | `engine/src/family/flint/mlx_executor.rs:116` |
| shared | `DeviceStepper<D>` | `engine/src/family/step/stepper.rs:2285` |
| shared | `PooledStepHost<D>` | `engine/src/family/step/pooled_host.rs:690` |
| shared | `RowStep<'_, E>` | `engine/src/family/pooled_sessions.rs:5961` |
| shared | `MetalTokenStepper` | `engine/src/family/step/metal_runner.rs:2135` |
| shared | `StepWindowModel<B>` | `engine/src/family/step/verify.rs:338` |

Table 6. Production `TokenStepper` implementors. The table excludes test and fixture types. `Step<'_>` of `gemma` and `Stepper` of `inkling` sit in a nested module behind their build feature.

`WindowModel` extends `TokenStepper` with a verification window. `engine/src/family/speculate/driver.rs:117` defines it. `StepWindowModel` at `engine/src/family/step/verify.rs:614` is the shared implementor.

## Model families

Ten directories under `engine/src/family/` hold one model family each. Eleven directories hold shared modules. Four directories hold test support and test data: `engine/src/family/teacher_forced/`, `engine/src/family/token_forcing/`, `engine/src/family/weight_plan/`, and `engine/src/family/testdata/`. The analysis excludes the four. `engine/src/family/mod.rs` declares the modules.

| Model family | Files | Lines | Imports from shared modules | Imports from another model family |
|---|---|---|---|---|
| `qwen` | 135 | 77,883 | `decode_step` (196), `step` (78), `project` (60), `mem` (57), `expert_bank` (33), `prefill` (27), `gguf_model` (16), `kv_disk` (15), `speculate` (6), `graph_state` (2) | none |
| `inkling` | 70 | 51,365 | `step` (73), `mem` (24), `speculate` (8), `project` (3), `kv_disk` (1) | none |
| `nemotron` | 29 | 17,335 | `step` (24), `mem` (16), `project` (2), `kv_disk` (1) | none |
| `gemma` | 13 | 13,231 | `step` (38), `project` (9), `kv_disk` (9), `mem` (4), `speculate` (1) | none |
| `nemochonk` | 9 | 8,582 | `step` (24), `project` (13), `kv_disk` (3), `mem` (2) | none |
| `raon` | 5 | 5,187 | `step` (66), `project` (7), `mem` (6), `kv_disk` (1) | none |
| `flint` | 10 | 2,691 | `step` (12), `prefill` (1), `kv_disk` (1) | none |
| `minicpm` | 5 | 1,505 | `step` (22), `kv_format` (7), `project` (2) | none |
| `muse_glimmer` | 3 | 1,342 | `step` (3), `kv_disk` (1) | none |
| `mellum` | 2 | 270 | `step` (2), `kv_disk` (1) | none |

Table 7. Source size and import targets of each model family.

Three facts follow from Table 7:

- No model family imports another model family.
- Every model family imports `engine/src/family/step/`.
- `engine/src/family/project/` imports no model family (`nemo.rs` and `checkpoint.rs` moved to `engine/src/family/nemochonk/{project,checkpoint_projector}.rs`).

| Shared module | Files | Lines | Module documentation |
|---|---|---|---|
| `engine/src/family/step/` | 73 | 142,793 | The shared resident step on one device |
| `engine/src/family/mem/` | 27 | 51,635 | The memory facts every plan reads |
| `engine/src/family/kv_disk/` | 8 | 20,571 | The on-disk tier of the prefix store |
| `engine/src/family/expert_bank/` | 14 | 16,800 | The shared host half of the expert-bank seam |
| `engine/src/family/speculate/` | 24 | 13,511 | One speculative decode step |
| `engine/src/family/decode_step/` | 28 | 12,137 | The host side of a resident decode step, with no model in it |
| `engine/src/family/project/` | 8 | 5,511 | Projection seam for host-orchestrated family forward passes |
| `engine/src/family/prefill/` | 10 | 3,124 | Shared prefill planning and execution primitives |
| `engine/src/family/kv_format/` | 3 | 2,991 | The shared K/V byte arithmetic |
| `engine/src/family/graph_state/` | 2 | 569 | Shared graph and state bookkeeping for the family executors |
| `engine/src/family/gguf_model/` | 1 | 367 | GGUF model opener for Qwen3.6-35B-A3B |

Table 8. Shared modules under `engine/src/family/`.

## State and reuse

`engine/src/family/session.rs:463` defines `DecodeSession`. `FlashExecutor` holds one in its `core` field at `engine/src/family/qwen/flash_next/resident/executor.rs:150`. `Q36Executor` holds one at `engine/src/family/qwen/qwen36/resident/executor.rs:208`. `PrefixStore` at `engine/src/family/session.rs:1396` holds the saved prefixes of one engine.

| Mechanism | Definition | Purpose |
|---|---|---|
| Session parking | `engine/src/family/session_park.rs` | Idle-session parking and block-deduplicated KV storage |
| Pooled sessions | `engine/src/family/pooled_sessions.rs` | Several sessions on one resident step, time sliced |
| Paged KV block pool | `engine/src/sched/paged_pool.rs` | Host-side paged KV pool with reference counting and copy-on-write forking |
| GPU KV block pool | `engine/src/kernels/cuda/resident/gpu_kv_pool.rs:986` | Multi-layer, multi-tenant GPU copy-on-write KV8 block pool |
| Device arena | `engine/src/kernels/cuda/context/device_arena.rs:68` | Device allocation arena with counted holds |
| Sampler | `engine/src/family/sampler.rs:812` | Host-side token sampling behind the executor seam |
| Speculative step | `engine/src/family/speculate/driver.rs` | Draft, run a window, accept, commit |
| Expert residency | `engine/src/expert_tier/residency.rs` | Which routed experts are device-resident |
| Raw expert staging | `engine/src/family/step/virtual_expert_pool.rs:161` | Double-buffered raw-byte staging arena and one pinned DMA ring |
| Residency simulator | `engine/src/sched/honeycomb_sim.rs` | Discrete-event simulation of KV residency across device, peer device, host RAM, and local NVMe |

Table 9. State and reuse mechanisms.

## Memory accounting

[Memory](memory.md) explains the memory domains and the plan sequence. Table 10 names the owner of each record.

| Owner | Definition | Module documentation |
|---|---|---|
| `TierPlan` | `engine/src/family/mem/moe_context.rs:542` | The memory facts every plan reads |
| `PlanDecision` | `engine/src/family/plan_decision.rs:120` | The planned-decision types the capability preflight renders |
| `ResourceLedger` | `engine/src/family/mem/resource_ledger.rs:1918` | The memory facts every plan reads |
| `HostLedger` | `engine/src/family/mem/host_ledger.rs:1001` | The memory facts every plan reads |
| `SharedDiskBudget` | `engine/src/family/kv_disk/mod.rs:7454` | The on-disk tier of the prefix store |
| `ResidencyManager` | `engine/src/server/residency.rs:613` | Opt-in single-GPU dynamic model residency manager |
| `LayerBlockTable` | `engine/src/expert_tier/residency.rs:828` | Which routed experts are device-resident |
| `CompactedExpertStore` | `engine/src/family/step/expert_store.rs:1012` | Shared physical expert store with cost-bounded eviction and restoration |
| `RouteCoalescer` | `engine/src/expert_tier/virtual_pool.rs:291` | Absent-expert request coalescing over `LayerBlockTable` |

Table 10. Owner of each memory record.

## Kernels and backends

| Backend | Module | Module documentation |
|---|---|---|
| CUDA | `engine/src/kernels/cuda/` | Safe CUDA kernels for Linux hosts with an NVIDIA GPU |
| Metal | `engine/src/kernels/metal/` | Safe Metal kernels for Apple silicon Macs |
| MLX | `engine/src/kernels/mlx/` | Native adapter over the MLX C interface |
| ANE | `engine/src/kernels/ane/` | Apple Neural Engine runtime for Metal and ANE co-execution |
| CPU experts | `engine/src/kernels/expert_cpu_q8g/`, `engine/src/kernels/nvfp4_cpu/` | |

Table 11. Kernel modules.

`engine/src/capability/mod.rs` reports what this build can serve on this machine before any model loads. [Current status](status.md) records the qualified scope of each backend.
