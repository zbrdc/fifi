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
| 3 | Instance ownership | Which instance owns this resource or state? | the server's engine id | per resource record | `EngineInstanceId` |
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

Each selects a different kernel or a different kernel form. The table is a finding for the owning families. R2 lists these terms in the per-engine identity as unclassified; classifying them is R4's work.

| Switch | Where | Identity string today |
|---|---|---|
| `FIFI_CUDA_GEMM_FP_TC` | `kernels/cuda/resident/dense_gemv.rs:469` | card-disk string only (`family/session_park.rs:4926`) |
| `FIFI_CUDA_GEMM_Q_SUB256` | `kernels/cuda/prefill/gemm_q.rs:289` | none |
| `FIFI_CUDA_MLA_UNABSORBED_FAST` | `kernels/cuda/resident/block_ops.rs:28` | none |
| `FIFI_GDN_CONV_PREFILL` | `kernels/cuda/resident/gdn_conv.rs:147` | none |
| `FIFI_GDN_SCAN_COLS`, `FIFI_GDN_SCAN_CHUNK` | `kernels/cuda/prefill/gdn_scan_seq.rs:502`, `:534` | none |
| `FIFI_WIDE_PREFILL` | `kernels/cuda/prefill/attn_prefill/wide.rs:24` | none |
| `FIFI_FLINT_CUDA_Q8_TILED` | `kernels/cuda/prefill/attn_prefill.rs:1454` | none |
| `FIFI_METAL_PREFILL_MMA`, `FIFI_METAL_MATVEC_MODE`, `FIFI_METAL_GDN_TILED` | `kernels/metal/resident/gguf_matvec.rs:69`, `:89`; `gdn_delta.rs:26` | none |
| Inkling CUDA switch table | `family/inkling2/switches.rs:13-151` | none |
| `FIFI_BOLT_ATTN_SPLIT(S)` | `family/gemma/gemma4/resident/bolt.rs:195` | Bolt's own `LoadIdentity` only (`family/gemma/gemma4/kv_tier.rs:75`) |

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

- **O1. The id is the server's engine id.** `EngineInstanceId` wraps the `x-engine` id of `EngineEntry` (`server/state.rs:38`). No second id space is minted. It is carried in `Shared` (`sched/worker.rs:143`), so every record the engine thread builds can name its owner. A `Job` gains no field: the server routes a job to one engine, and that engine stamps its own id.
- **O2. Not a boundary.** The instance id names an owner for attribution and receipts. Isolation stays with the tenant scope (`server/auth.rs:12`, `family/step/chunk_identity.rs:253`).
- **O3. Every shared resource record names an owner or is declared process-scoped.** The receipt, the completion header, the `/v1/engines` row and the request-log line name the instance. For the resources below the answer today is "process", and changing that belongs to their owners.

| Resource | Today | R2's position |
|---|---|---|
| host-ledger promise, load window | one per process, pid-keyed (`family/mem/host_ledger.rs:62-86`); `HostFacts::spare()` subtracts other processes only (`family/mem/host.rs:274`) | per-instance promises inside one process are an admission change, designed with the host-admission lane |
| disk budget | one `SharedDiskBudget` per engine start over one directory (`family/kv_disk/mod.rs:3918`), with a per-handle `flock` (`:921`) | two engines in one process on one directory need coordination; reported, not changed |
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

- **S1. Digests are taken at checkpoints, never per token.** The hot path carries `(fed, epoch)`. A checkpoint (a park write, a restore, the end of a verify window, the start of a continuation) takes the digests over the range it needs. The spill tier already computes a SHA-256 per 128-token block on write (`family/session_park.rs:2142`); R2 reads those digests instead of rehashing.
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

## 7. What a reply and a receipt say

The engine thread publishes one `EngineIdentity { instance, numerical, profile, residency }` into `Shared` after its load, beside `mlx_execution`, `expert_placement` and `effective`. The server reads it from the `EngineEntry` that served the request and passes it to R1's receipt. `ExecutionReceipt` gains one optional field, `engine`, which is `null` when no engine served the request.

| Field | Meaning |
|---|---|
| `engine.instance` | the `x-engine` id |
| `engine.numerical_digest` | contract 1; `null` until the engine reports its terms |
| `engine.residency` | section 3.2; `null` until the engine reports it |
| `engine.session_state` | contract 4 at the request's last checkpoint |

The executors report through three new `ExecutorOps` hooks with default `None`, beside `residency_degradation` (`family/executor.rs:301`): `numerical_terms()`, `residency_condition()` and `session_state_identity(&self, &Self::Session)`.

## 8. Implementation, host-only

Switch `FIFI_ENGINE_IDENTITY`, default off, tri-state like every other switch. With it off nothing changes. An explicit `FIFI_EXECUTION_FINGERPRINT=0` keeps R1's process identity off while per-engine records stay on.

| Step | Files | Host test |
|---|---|---|
| R2a ownership | `sched/worker.rs` (`Shared`, spawn), `family/execution_identity.rs`, `server/router.rs` | two engines report distinct ids in `/v1/engines` and `/v1/system`; every record R2 touches names an owner |
| R2a receipt | `server/chat.rs`, `server/reply.rs`, `server/reqlog.rs`, `server/completions.rs` | the one new receipt field and the request-log key-set tests, added jointly with the elastic-adaptive-execution lane, which holds custody of the first three files for E2 |
| R2b numerical identity and residency condition | `family/execution_identity.rs`, `family/mem/moe_context.rs`, `family/mem/phase_residency.rs` (accessors only) | equal terms give equal digests; one differing arithmetic switch gives a different digest; a residency change leaves the digest unchanged |
| R2c session state | `family/step/keep.rs`, `family/step/layout.rs`, `family/sampler.rs` | equal logical state gives equal identity; an appended row changes `fed` and the digest; a rewind bumps `epoch`; identity equal across a tier move; two samplers that differ only in grammar position report different identities; the same committed tokens give the same `token_counts` digest |
| R2d profile | `family/execution_identity.rs`, `sched/worker.rs` | requested and effective settings appear with their origin; an unclassified row is reported and absent from the numerical digest |

No device gate. R3's verify-window state test is the first device consumer of R2c.

## 9. Coordination

| Lane | What R2 asks | What R2 promises |
|---|---|---|
| Honeycomb (park store, paged pool, block tables) | confirm that `ParkIdentity.template` holding the tokenizer digest is intended or fix it; decide whether park identity should carry arithmetic terms, knowing that a namespace change makes parked entries unreadable | no field in the canonical state, the block keys or the namespaces; session-state identity computed from the existing per-block digests and `PoisonChecksum` |
| Reasoning continuation | Answered 05:56Z from REGISTER-7 section 4: the sampler identity covers the seven terms of S4, grammar included; `restore_prefix` is the prefix path and not the continuation path (S7); `checkpoint_state` and `rollback_state` stay unwired with a staged reason until S2 (E10) calls them. | a production `Sampler::state_identity()` and a session-state identity at checkpoints; this lane carries no state and wires no rollback |
| Virtualization (`task/virtualization-wave1`) | which owner key the paged pool, the block tables, `VirtualExpertPool` and `LoopArena` use, and whether two engines in one process can share a pool | `EngineInstanceId` as the owner key and the ownership invariant; this lane does not rebase, land or cherry-pick that branch |
| Multi-model residency | whether co-residency means two engines in one process or two processes; if one process, join the host-ledger and disk-budget design | per-engine numerical identity and residency condition, so two engines are distinguishable in a receipt and a matched comparison pins residency |
| Host admission | per-instance promises inside one process, and a load window per instance | nothing reserved by R2 |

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
