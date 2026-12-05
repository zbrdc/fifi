# Per-engine identity contracts: numerical compatibility, execution profile, instance ownership and session state

- **Slice**: R2 of the shared execution optimization research plan (`docs/plans/shared-execution-optimization-research-plan.md`), base `main` `7eaf39c240`.
- **Status**: design, no code. R1 (`a6d1f0d7fc`, `4cc0cac85a`) is landed behind `FIFI_EXECUTION_FINGERPRINT`, default off.
- **Rule**: R1's rule, unchanged. The existing identity structures stay the only authority on whether saved state may be reused. R2 moves R1's records from the process to one engine instance and adds the two records R1 did not have: who owns shared state, and what identifies mutable session state. Nothing here gates a reuse decision, changes a namespace, or moves a byte of saved state.

## 1. Why per engine

Read first-hand at `7eaf39c240`; paths are `engine/src/` unless stated.

- A process serves several engines. `AppState.engines` is a list of `EngineEntry`, each with an `id` (`server/state.rs:36`, `:90`). Below the server boundary nothing knows which engine it is: `Engine`, `EngineHandle` and `Shared` (`sched/worker.rs:628`, `:394`, `:143`) carry no id, and every engine thread is named `"engine"` (`:802`).
- R1's identity is one per process. `IDENTITY` is a `OnceLock` (`family/execution_identity.rs:231`) built with no device, no decisions and no numerical terms (`:241`), and every consumer reports it for every engine (`server/chat.rs:72`, `server/completions.rs:76`, `server/router.rs:491`, `server/reqlog.rs:1024`).
- Numerical identity is already per engine load and per stored entry (`family/kv_disk/mod.rs:262`, `family/session.rs:680`), but every term comes from process environment (`kernels/cuda/mod.rs:167`). Two engines in one process that load the same model resolve the same terms today.
- Shared resources are process-scoped wherever they are not per instance. The host ledger holds one pid-keyed promise and one load window per process (`family/mem/host_ledger.rs:62-86`), and `HostFacts::spare()` subtracts other processes' promises only (`family/mem/host.rs:274`). CUDA leases are capped at two for the process and native calls serialize on one mutex (`kernels/cuda/context.rs:70`, `kernels/cuda/guard.rs:23`, `:25`).
- Mutable session state has no identity. `StateSnapshot` is `Clone`-only and equality is a byte comparison (`family/step/snapshot.rs:602`, `:810`). The sampler's generator word is readable in tests only (`family/sampler.rs:833`). The one content digest of recurrent state, `PoisonChecksum` (`family/step/layout.rs:2195`), is unwired (`family/step/keep.rs:20`).

## 2. The four contracts

| # | Name | Question | Authority | Scope | Record |
|---|---|---|---|---|---|
| 1 | Numerical compatibility | Do two engine instances compute the same numbers? | the instance's own numeric path and its resolved switch terms | per engine instance | `EngineNumericalIdentity` |
| 2 | Execution profile | On what hardware, placement and limits does this instance run? | R1's `ExecutionProfile` and the per-engine carriers in `Shared` | per engine instance | `EngineExecutionProfile` (R1's type, filled) |
| 3 | Instance ownership | Which running engine instance owns this resource or state? | the runtime instance identity minted at the engine's start | per resource record | `EngineInstance` |
| 4 | Session-state identity | What state did this session leave, and is it the state a later step expects? | `SnapshotShape`, `PoisonChecksum`, the spill tier's block digests | per session, per checkpoint | `SessionStateIdentity` |

## 3. Contract 1: numerical compatibility per engine

Every term exists today. R2 snapshots them per instance and digests them.

| Term | Source |
|---|---|
| weights identity | `PrefixIdentity` (`family/session.rs:774`), `gguf_identity_digest` (`weights/gguf_identity.rs:21`) |
| numeric path | the string the instance's own store uses: `LoopStep::numeric_path()` (`family/qwen/cuda/step/sessions.rs:573`), the card-disk string (`family/session_park.rs:4928`), Inkling's `disk_numeric_path` (`family/inkling2/cpu_forward.rs:1506`), the MLX and Bolt paths |
| KV precision and geometry | the `RopeAndLayoutSpec` digest (`family/step/chunk_identity.rs`) |
| recurrence | `RecurrenceDescriptor` (`family/kv_disk/mod.rs:209`) |
| arithmetic switches | `numeric_switches()` (`kernels/cuda/mod.rs:167`) and the unclassified terms of section 3.1 |

Rules.

- **N1. Terms are read once per load.** The switch terms are snapshotted when the engine's identity is built. Several terms read the environment on every call today (`kernels/cuda/resident/dense_gemv.rs:469`, `kernels/cuda/prefill/gemm_q.rs:289`); a snapshot is what keeps one engine's identity stable for its life.
- **N2. The digest is over arithmetic, never over placement.** No tier, slot, device index, budget or promotion count is a term. Two instances that load the same weights with the same arithmetic terms have the same digest whatever their residency.
- **N3. Residency is a condition, not a term.** A numerical claim names the residency configuration it was measured under (section 3.2) beside the digest. The numerical-qualification lane found the reason: the warm-upload prior changes the transition cost estimate and so the number of promoted layers, so matched comparisons must fix residency explicitly.
- **N4. Reporting and comparison only.** The digest gates nothing. `LoadIdentity`, `ParkIdentity` and `CausalNamespaceSpec` are unchanged, so no parked, spilled or cached entry becomes unreadable. Whether the three identity systems should carry the missing arithmetic terms of section 3.1 is each owner's decision, because each such change alters a namespace.

### 3.1 Arithmetic switches that no identity string carries

Each selects a different kernel or a different kernel form, and no identity string carries any of them except the card-disk string for the first. Read first-hand at `227204d22b` and classified by effect. **Numerical** means the switch can change the order, grouping or precision of the floating-point operations behind an output element. **Physical** means the source proves the per-output arithmetic is the same and only tiling, launch geometry, staging or placement changes. **Unproven** means the source does not settle it. The per-entry evidence, including every entry of the Inkling table, is in [identity-contracts-switch-classification.md](identity-contracts-switch-classification.md).

| Switch | Where read | What it selects | Effect | Evidence |
|---|---|---|---|---|
| `FIFI_CUDA_GEMM_FP_TC` | `kernels/cuda/resident/dense_gemv.rs:469` | TF32 tensor-core GEMM for F32, BF16 and F16 with m of at least 16, against SIMT FP32 | numerical | `kernels/cuda/native/prefill/gemm_fp_tc.cuh:11-19`: `mma.m16n8k8.tf32`, `cvt.rna.tf32` |
| `FIFI_CUDA_GEMM_Q_SUB256` | `kernels/cuda/prefill/gemm_q.rs:289` | admits grids with k of 64 or 128 to the INT8 `gemm_q` instead of `gemm_dq` | numerical | `gemm_q.rs:165-171`, `:542-556` |
| `FIFI_CUDA_MLA_UNABSORBED_FAST` | `kernels/cuda/resident/block_ops.rs:28` | `mla_kv_expand_fast` and `mla_attn_unabsorbed_fast` against the legacy expand and tile kernels | numerical | `kernels/cuda/native/resident/mla_unabsorbed.cuh:578-588` (`expf`, `sq*scale`) against `:850-866` (`ex2.approx.ftz`, `fmaf(sq, scale_log2, -m)`) |
| `FIFI_GDN_CONV_PREFILL` | `kernels/cuda/resident/gdn_conv.rs:147` | `conv_silu_rows_k` with 16, 32 or 64 rows per thread against the vendored `conv_silu_k` | unproven | `kernels/cuda/native/resident/gdn_conv.cu:128-131` writes an explicit `__fmul_rn` and three `__fmaf_rn` and claims equality with the compiler's contraction of `vendor/ops.cu:94` |
| `FIFI_GDN_SCAN_COLS` | `kernels/cuda/prefill/gdn_scan_seq.rs:502` | `gdn_scan_seq_cols_k` with 8, 16 or 32 value columns per block | physical | `kernels/cuda/native/prefill/gdn_scan_seq.cu:600-648` runs the same per-column FMA chain and `group_sum` as `:440-470`; only the column count, the grid and staging differ |
| `FIFI_GDN_SCAN_CHUNK` | `kernels/cuda/prefill/gdn_scan_seq.rs:534` | the chunk-parallel WY scan `gdn_scan_chunk_k` against the sequential scan | numerical | `gdn_scan_seq.rs:592-594` says the values differ by rounding; `gdn_scan_seq.cu:677-733` uses fp16 hi/lo and mma tiles |
| `FIFI_WIDE_PREFILL` | `kernels/cuda/prefill/attn_prefill/wide.rs:24` | d512 MMA prefill attention against the family row path `attn_decode_gemma` | numerical | `kernels/cuda/native/prefill/attn_prefill_d512.cuh:220-322` (`mma_16816`) against `kernels/cuda/native/resident/attn_decode_gemma.cu:130-131` (`expf`, warp-shuffle dots) |
| `FIFI_FLINT_CUDA_Q8_TILED` | not read anywhere | nothing: no environment read exists, and the route entry is dead code since the Flint CUDA executor was removed | none today | `kernels/cuda/prefill/attn_prefill.rs:1454` |
| `FIFI_METAL_PREFILL_MMA` | `kernels/metal/resident/gguf_matvec.rs:69` | the `gguf_gemm_mma*` simdgroup-matrix kernels against the `gguf_gemm16` row kernels | numerical | `kernels/metal/native/gguf_matvec.metal:1402-1413` against `:1239-1251` |
| `FIFI_METAL_MATVEC_MODE` | `kernels/metal/resident/gguf_matvec.rs:89` | decode matvec scalar, vec1, vec2 or vec4 | numerical between scalar and vec*; physical among vec1, vec2 and vec4 | `gguf_matvec.metal:102-114` (`fma(d*q, x, acc)` per block) against `:234-262` (a four-code chain, then `fma(d, s, acc)`); the same tree at `:1277-1284` |
| `FIFI_METAL_GDN_TILED` | `kernels/metal/resident/gdn_delta.rs:26` | `gdn_delta_tiled` with `gdn_norm_gate` against `gdn_delta` | numerical | `kernels/metal/native/gdn_delta.metal:184-185` and `:213-217` against `:100-108` |
| Inkling CUDA switch table | `family/inkling2/switches.rs:13-151` | 74 entries | 12 numerical, 25 physical, 37 unproven | the appendix |
| `FIFI_BOLT_ATTN_SPLIT`, `FIFI_BOLT_ATTN_SPLITS` | `family/gemma/gemma4/resident/bolt.rs:195`, `:227` | split decode attention with a split count of 1 to 128 against the single-pass kernel | numerical | `bolt.rs:191-194`: the split changes the summation order; partials combine in split-index order (`attn_decode_gemma.cu:288`) |

Inkling's 12 numerical entries are `ALLOW_SLOW_FALLBACK`, `DECODE_Q8_EXPERTS`, `DECODE_SPLIT`, `DEVICE_EXPERT_PREFILL_WMMA`, `GATE_DOT`, `GROUP_PROJECTIONS`, `IQ2_GATE`, `PACKED_GGUF`, `PREFILL_TENSOR_CORE_PROJECTIONS`, `PREFILL_TENSOR_CORE_EXPERTS`, `Q8_ACTIVATIONS` and `VOCAB_SOFTCAP`. Its 25 physical and 37 unproven entries are listed in the appendix.

What the classification decides.

- **C1. A numerical switch is a term of contract 1.** It enters the per-engine numerical identity with a tolerance until a byte test proves bit-identity. Two instances that differ in a numerical switch do not have equal identities.
- **C2. A physical switch is a term of contract 2 only.** It is recorded in the execution profile and never in the numerical digest: two instances that differ only in physical switches have equal identities.
- **C3. An unproven switch is recorded as unproven in both and gates nothing.** One matched device A/B run with the variable alone flipped settles it, as the appendix names for the two rows with a specific test.
- **C4. A switch that selects nothing is reported, not carried.** The Flint switch is dead code; its owner decides whether to remove it.
- **C5. The classification is an input to R4.** Row-invariance closure consumes it; no family reclassifies a row silently.

### 3.2 Residency condition

A serializable record built once per load from values that exist, and pinned in receipts.

| Field | Source |
|---|---|
| tier plan | `TierPlan` accessors (`family/mem/moe_context.rs:538-562`); the struct is not `Serialize` today |
| promotion configuration | `PhaseResidencyConfig` fractions (`family/mem/phase_residency.rs:405`) |
| transition priors | `TransitionCostModel` (`family/mem/phase_residency.rs:277`) and the warm-upload prior (`family/mem/resource_cost.rs:102`) |
| promoted layers or experts | the allocation from `ResidencyGeometry::plan_allocation` (`family/mem/phase_residency.rs:228`) |
| expert placement | `ExpertPlacement` (`family/expert_placement.rs:19`), already `Serialize` and already exposed per engine |
| headroom at admission | `MemoryHeadroomInput` (`family/mem/resource_cost.rs:570`) |

No receipt carries any of these today; the transition receipts are printed with `eprintln!` (`family/inkling2/cuda_projection/gguf.rs:2248`). R2 puts the record in the receipt. It reserves nothing.

### 3.3 One authoritative numerical compatibility contract

Three identity systems decide today whether saved state may be reused, each with its own arithmetic terms: disk and prefix (`LoadIdentity.numeric_path`, `family/kv_disk/mod.rs:262`, `family/session.rs:680`), park (`ParkIdentity.cache_config`, rope and layout only, `family/parking.rs:53`) and Flint's `cache_config_hash` (`family/flint/park_identity.rs:105`). They migrate toward the contract of this section: `EngineNumericalIdentity` is computed once per instance from the instance's own terms, and each consumer adopts it in stages that preserve what it can already read.

| Stage | Change | Compatibility preserved | Gate |
|---|---|---|---|
| M0 report | a consumer records the authoritative digest beside its own identity in receipts and logs | nothing in a namespace changes, and no reader consults the digest | the text arms; a receipt carries the digest |
| M1 adopt on write | a consumer that writes an entry adds the authoritative digest to the entry's metadata | an entry without the digest is read exactly as today; no entry becomes unreadable | an old entry, an entry written under the digest, and both read back |
| M2 verify on read | a consumer refuses an entry whose authoritative digest differs from the reader's | a mismatch is the only new refusal; an equal or absent digest behaves as today | an entry saved under a different arithmetic configuration is refused, one saved under the same configuration is accepted |
| M3 retire | the consumer's own arithmetic terms leave its identity string | none: the authoritative digest already covers them | the owner's qualification of every entry class it stores |

Rules.

- **No namespace changes in place.** No stage rewrites or reinterprets an existing key. A stage that would make an entry unreadable (M3) runs only after its owner has qualified every entry class it stores.
- **Each owner decides.** The consumer's lane chooses its stages and their timing; R2 supplies the digest and the comparison.
- **Existing compatibility behaviour is preserved through qualification.** Until a consumer reaches M2, its decisions are what they are today.

## 4. Contract 2: execution profile per engine

R1's `ExecutionProfile` is built once with `device: None` and no decisions (`family/execution_identity.rs:241`). Per engine it is built from records that already exist.

| Field | Source |
|---|---|
| `device` | the engine's device facts, by fact and never by index (`DeviceRef`, `family/execution_identity.rs:74`) |
| `decisions` | the load plan's rows (`family/mem/moe_context.rs:974-1025`) |
| effective settings | `Shared.effective` (`sched/worker.rs:158`): `EffectiveSetting { key, value, origin }` (`capability/effective.rs:55`) |
| degradation | `Shared.degradation` (`sched/worker.rs:155`): what the executor serves without because device memory was short, in the executor's words |

Rules.

- **P1. Requested against effective.** The profile reports the requested setting, the effective value and its origin. A limit that the device or memory shortened is visible as such, with the reason.
- **P2. No row invents a classification.** No production `PlanDecision` sets `scope`, `source` or `numerics` today (`family/plan_decision.rs:120`). Rows stay unclassified until their owner classifies them; an unclassified row is reported and never enters the numerical digest.
- **P3. The process identity stays.** `process_identity()` remains the answer for a request that reaches no engine. A request that an engine serves names that engine's identity.

## 5. Contract 3: instance ownership

Four identifiers answer four different questions and are never substituted for one another.

| Identifier | Question | Unique? | Authority | Used for |
|---|---|---|---|---|
| configured engine id | which engine did the operator name? | no: reused across restarts and in other processes | `EngineEntry.id`, the `x-engine` value (`server/state.rs:38`) | routing and configuration |
| runtime instance identity | which started engine is this? | yes: one per engine start, never repeated | minted by the process that runs the engine (`family/engine_identity.rs`) | attribution, receipts, ownership of resource records |
| numerical compatibility digest | do two instances compute the same numbers? | no: equal instances share it | contract 1 | comparisons; gates nothing |
| tenant scope | whose data may this request touch? | not an identity | the tenant scope (`server/auth.rs:12`, `family/step/chunk_identity.rs:253`) | isolation, a security boundary |

Rules.

- **O1. The instance identity is minted at the start, not derived from the name.** `EngineInstance { configured_id, instance_id, pid, sequence }` is built once by the process that runs the engine; `instance_id` is SHA-256 over a per-process nonce, the process's start sequence and the configured id. The configured id is a field of the record, not the identity. `Shared` carries the record (`sched/worker.rs:143`), so every record the engine thread builds can name its owner. A `Job` gains no field: the server routes a job to one engine, and that engine stamps its own record.
- **O2. Multi-process and in-process share one contract.** A supervised child mints its own instance and reports it on its `/v1/engines` row, which the front's health poll reads and shows beside the front's own engines. Two engines inside one process differ by sequence and pid, so future in-process co-residency needs no second contract. No identity is derived from a name, an index or a device ordinal.
- **O3. Not a boundary.** The instance identity names an owner for attribution, receipts and resource records. Isolation stays with the tenant scope.
- **O4. Every shared resource record names an owner or is declared process-scoped.** The receipt, the completion header, the `/v1/engines` row and the request-log line name the instance. For the resources below the answer today is "process", and changing that belongs to their owners.

| Resource | Today | R2's position |
|---|---|---|
| host-ledger promise, load window | one per process, pid-keyed (`family/mem/host_ledger.rs:62-86`); `HostFacts::spare()` subtracts other processes only (`family/mem/host.rs:274`) | per-instance host-memory commitments: each promise names the instance that made it and each instance has its own load window. Answered by the host-admission lane (2026-12-05): the cross-process file keeps its pid key and carries the sum of the process's live instances; an instance's spare memory is the process's spare less its siblings' outstanding promises, an in-process lookup; the lane builds it as its next slice and coordinates custody of `host_ledger.rs` and `host.rs` first. `ResourceLedger` is prose only today, and a mirroring ledger reads one accessor |
| disk budget | one `SharedDiskBudget` per engine start over one directory (`family/kv_disk/mod.rs:3918`), with a per-handle `flock` (`:921`) | one budget per directory stays the authority and records which instances hold it, so two engines in one process cannot both believe they own the whole directory. The co-residency lane lists one partition of the quota across both engines as must-add, because the per-handle lock coordinates handles of different processes only |
| device memory | `ResidencyManager` is the one authority for VRAM, and no record names the instance | a device commitment names the instance that holds it; the authority stays |
| device leases, dispatch, failure latch | process-wide (`kernels/cuda/context.rs:70`, `kernels/cuda/guard.rs:25`, `kernels/cuda/mod.rs:286`) | process-scoped by design, declared so |
| pooled step state | per instance (`family/step/pooled_host.rs:204`, `family/pooled_sessions.rs:285`) | already owned; R2 names the owner |
| park and disk stores | per instance, tenant-rebound per request (`family/step/state_disk.rs:590`) | already owned |

## 6. Contract 4: mutable session-state identity

```text
SessionStateIdentity {
    shape:             SnapshotShape     // structural: recurrent kind, visits, KV formats, geometry
    fed:               u32               // logical rows fed
    first_stored_rows: u32
    epoch:             u64               // bumped by every rewind, restore or rollback
    kv_digest:         Option<[u8; 32]>  // SHA-256 over the KV rows in [first_stored_rows, fed)
    recurrent_digest:  Option<[u8; 32]>  // PoisonChecksum over the running rings and records
    sampler:           Option<SamplerStateIdentity>
}
```

Rules.

- **S1. Digests are taken at checkpoints, never per token.** The hot path carries `(fed, epoch)`. A checkpoint (a park write, a restore, the end of a verify window, the start of a continuation, and the start and end of a qualification run) takes the digests over the range it needs. The spill tier already computes a SHA-256 per 128-token block on write (`family/session_park.rs:2142`); R2 reads those digests instead of rehashing.
- **S2. Logical, not physical.** The digest covers rows in logical position order. Moving KV between device, host and NVMe does not change it, and two instances holding equal state have equal identities.
- **S3. Recurrent bytes are hashed, not their basis.** `advance_recurrent_basis` hashes the token chain and the delta slots (`family/step/chunk_identity.rs:66`), so two states with equal `ChunkId`s may hold different recurrent bytes. `PoisonChecksum` (`family/step/layout.rs:2195`) is the digest of the bytes; R2 wires it through the keep and restore path, which is unwired today (`family/step/keep.rs:20`).
- **S4. Sampler state is named, not carried.** A sampler is built per request (`server/chat.rs:487`) and nothing carries it across requests. `checkpoint_state` and `rollback_state` have no production caller (`family/sampler.rs:719`, `:733`), and the generator word is readable in tests only (`:833`). R2 adds one production accessor, `Sampler::state_identity()`, with the terms the reasoning-continuation lane named (section 9):

```text
SamplerStateIdentity {
    seed, rng_state, tokens_drawn
    params_digest, logit_bias_digest, token_counts_digest
    grammar: Option<GrammarStateIdentity { phase, kmp_state, checkpoint_depth }>
}
```

  `pending_logprobs` and `logprobs_top_k` change the emitted logprobs, not the next token, so they stay outside as pending generation state; `capture` is telemetry. Each digest is SHA-256 over an explicit rendering: the parameters' bit patterns in declaration order (`SamplingParams` is `PartialEq` over `f64`, `family/sampler.rs:283`), the sorted `(token_id, bias)` pairs, and the `BTreeMap<u32, u32>` counts. The grammar phase is rendered by variant and fields (`GrammarPhase`, `tokenizer/lazy_grammar.rs:38`) through `phase()`, `kmp_state()` and `checkpoint_depth()` (`:361`, `:372`, `:377`). `tokens_drawn` is not tracked today; R2c adds the counter of successful draws. `token_counts` has two writers, `sample` (`:865`) and `observe_external_token` (`:805`), and `rollback_state` restores the map (`:749`); the digest shows at a boundary whether it is a pure function of the committed generated tokens.

  R2 does not make the sampler serializable and does not carry it. It leaves `checkpoint_state` and `rollback_state` unwired, with their staged reason in the code, until the S2 slice (E10) calls them at suspend and resume; wiring them before their caller exists would create a production path with no qualification.
- **S5. Equality is explicit.** Two identities are equal when shape, rows, epoch and both digests are equal. A different epoch means "may differ", never "equal".
- **S6. Nothing in saved state changes.** The record is computed from existing bytes and written to receipts and logs only. Honeycomb's canonical state, the block keys and the namespaces are untouched.
- **S7. Checkpoints are not bound to the restore path.** `Executor::restore_prefix` (`family/executor.rs:338`) is today's only restoration path and the one prefix identity names, but it is not the continuation path: main has no mid-generation restore. The identity is taken after a prefix restore and at a continuation boundary alike, over the same session-state structure.
- **S8. Identity here, continuation there.** R2 provides the records a genuine reasoning continuation needs. Suspending, restoring and resuming a running generation belongs to the elastic-adaptive-execution lane (E10 to E13); R2 wires no rollback and carries no state.

## 7. What a reply and a receipt say

The engine thread publishes one `EngineIdentityRecord { instance, numerical, profile, residency }` into `Shared` after its load, beside `mlx_execution`, `expert_placement` and `effective`. The server reads it from the `EngineEntry` that served the request and passes it to R1's receipt. `ExecutionReceipt` gains one optional field, `engine`, which is `null` when no engine served the request.

| Field | Meaning |
|---|---|
| `engine.instance` | the configured id and the runtime instance id |
| `engine.numerical_digest` | contract 1; `null` until the engine reports its terms |
| `engine.residency` | section 3.2; `null` until the engine reports it |
| `engine.session_state` | contract 4 at the request's last checkpoint |

The executors report through three new `ExecutorOps` hooks with default `None`, beside `residency_degradation` (`family/executor.rs:301`): `numerical_terms()`, `residency_condition()` and `session_state_identity(&self, &Self::Session)`.

## 8. Implementation, host-only

Switch `FIFI_ENGINE_IDENTITY`, default off, tri-state like every other switch. With it off nothing changes. An explicit `FIFI_EXECUTION_FINGERPRINT=0` keeps R1's process identity off while per-engine records stay on.

| Step | Files | Host test |
|---|---|---|
| R2a ownership | `family/engine_identity.rs`, `sched/worker.rs` (`Shared`, `EngineHandle`), `server/run.rs`, `server/router.rs`, `server/engines.rs`, `server/supervisor.rs` | two engines report distinct instance ids in `/v1/engines` and `/v1/system`, present exactly when the switch is on |
| R2a receipt | `server/chat.rs`, `server/reply.rs`, `server/reqlog.rs`, `server/completions.rs` | the one new receipt field and the request-log key-set tests, added jointly with the elastic-adaptive-execution lane, which holds custody of the first three files for E2 |
| R2b numerical identity and residency condition | `family/execution_identity.rs`, `family/mem/moe_context.rs`, `family/mem/phase_residency.rs` (accessors only) | equal terms give equal digests; one differing arithmetic switch gives a different digest; a residency change leaves the digest unchanged |
| R2c session state | `family/step/keep.rs`, `family/step/layout.rs`, `family/sampler.rs` | equal logical state gives equal identity; an appended row changes `fed` and the digest; a rewind bumps `epoch`; identity equal across a tier move; two samplers that differ only in grammar position report different identities; the same committed tokens give the same `token_counts` digest |
| R2d profile | `family/execution_identity.rs`, `sched/worker.rs` | requested and effective settings appear with their origin; an unclassified row is reported and absent from the numerical digest |

No device gate. R3's verify-window state test is the first device consumer of R2c.

### 8.1 What qualifies an R2 step

Every step is developed host-only and needs all six before it lands. No step lands on a carried-over battery: a step that changes the engine tree takes the full battery on its exact tip.

| Requirement | What it means | Evidence |
|---|---|---|
| positive production-caller coverage | every new production item has a production caller on a served path, and a test reaches it through that path; an item without a caller carries its staged reason in the code | the caller path and the test name of each item |
| numerical parity | outputs are byte-identical with the step off and on, and two instances with equal digests produce equal tokens | one served request with the switch on and off, and two instances compared |
| resource isolation | one instance's commitments and records are neither visible to nor counted for another instance | two engines in one process, each one's records read back |
| cancellation | a cancelled job leaves no per-instance record behind, and its instance's counters return to rest | a job cancelled mid-prefill, then the records |
| restoration | a restored session's identity equals the identity taken before it was saved, across prefix restore, park and disk restore | save, restore, compare |
| lifecycle | start, stop and restart of one configured id yield distinct instance identities; the records of a stopped instance are released or expire; a later start of the same name inherits none of them | stop and restart of one engine id |

- **Q1. Family-independent.** Every record is built in the shared modules (`family/engine_identity.rs`, `family/execution_identity.rs`, `sched/worker.rs`, `server/`); no family crate and no family-specific branch is added. Where a test needs a model it uses Qwen4 or MiniCPM5, the two emerging reference models for the unified path.
- **Q2. Continuation stays with its owner.** R2 provides the identity foundation: contract 4 and `Sampler::state_identity()`. The continuation itself is the elastic-adaptive-execution lane's work.

## 9. Coordination

| Lane | What R2 asks | What R2 promises |
|---|---|---|
| Honeycomb (park store, paged pool, block tables) | confirm that `ParkIdentity.template` holding the tokenizer digest is intended or fix it; decide whether park identity should carry arithmetic terms, knowing that a namespace change makes parked entries unreadable | no field in the canonical state, the block keys or the namespaces; session-state identity computed from the existing per-block digests and `PoisonChecksum` |
| Reasoning continuation | Answered 05:56Z from that lane's state contract, section 4: the sampler identity covers the seven terms of S4, grammar included; `restore_prefix` is the prefix path and not the continuation path (S7); `checkpoint_state` and `rollback_state` stay unwired with a staged reason until S2 (E10) calls them. | a production `Sampler::state_identity()` and a session-state identity at checkpoints; this lane carries no state and wires no rollback |
| Virtualization (`task/virtualization-wave1`) | which owner key the paged pool, the block tables, `VirtualExpertPool` and `LoopArena` use, and whether two engines in one process can share a pool | `EngineInstanceId` as the owner key and the ownership invariant; this lane does not rebase, land or cherry-pick that branch |
| Multi-model residency | Answered 06:01Z: one process, two engines of different families under one CUDA context and one lease. The lane's audit lists the sibling charge and the single disk partition as must-add; its co-resident arms are deferred, so it joins the ledger and budget design when the deferral lifts | per-engine numerical identity and residency condition, so two engines are distinguishable in a receipt and a matched comparison pins residency; the instance identity is the owner key its records name |
| Host admission | Answered 06:09Z: a promise carries its instance, each instance owns one load window, the pid file keeps its key and carries the sum of the process's instances, and an instance's spare memory is the process's spare less its siblings' promises. The lane builds it as its next slice and coordinates custody of `host_ledger.rs` and `host.rs` first | nothing reserved by R2 |

## 10. What R2 does not do

- It gates no reuse, changes no namespace and moves no saved byte.
- It adds no manager. One authority per resource stays: `HostFacts` and `HostLedger` for host memory, `ResidencyManager` for VRAM, `TierPlan` for expert tiers, `SharedDiskBudget` for disk.
- It runs no GPU work and has no default-on path.
- It does not land, rebase or cherry-pick `task/virtualization-wave1`; it names the interfaces that branch will adopt.

## 11. Findings for other owners, not fixed here

- `ParkIdentity.template` is assigned the tokenizer digest in all three shared-step builders (`family/session_park.rs:7246`, `:7310`, `:7370`), not the template digest its doc describes (`family/parking.rs:53`). Owner: Honeycomb.
- Three identity systems are independent: prefix and disk (`LoadIdentity.numeric_path`), park (`ParkIdentity.cache_config`, rope and layout only) and Flint's `cache_config_hash` (`family/flint/park_identity.rs:105`). A new arithmetic term must be added to each, and none of the park builders receives a numeric string or a switch state. Owners: Honeycomb, KVQ.
- Bolt's pool namespace is a hex-decode of the weights digest with an XOR fallback and no tenant (`family/gemma/gemma4/resident/bolt.rs:296`). Owner: Gemma 4 with Honeycomb.
- Two engines in one process share one host-ledger promise and one load window, and each opens its own disk budget and directory lock on one cache directory. Owners: host admission, multi-model residency.
- The sampler's rollback API and `PoisonChecksum` have no production callers. Owners: reasoning continuation (sampler; stays unwired until S2 by that lane's decision), this lane (checksum, as R2c).
