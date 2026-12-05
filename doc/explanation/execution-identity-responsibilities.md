# Execution identity: numerical compatibility, physical profile and request receipt

- **Slice**: R1 of the shared execution optimization research plan (`docs/plans/shared-execution-optimization-research-plan.md`), base `main` `d4a4680072`.
- **Status**: design, with R1a and R1b landed (`a6d1f0d7fc`, `4cc0cac85a`) behind `FIFI_EXECUTION_FINGERPRINT`, default off; R1c (the park terms digest) is not built. §11 says what each row delivered.
- **Numbering**: slice numbers follow the plan's renumbering of 2026-12-05 (identity contracts per engine instance are R2; the former R2 to R6 are R3 to R7). The slice references in this document were updated on that date.
- **Rule of the design**: the existing identity structures stay the only authorities. This document assigns each of them one responsibility and adds typed fields and digests that *reference* them. No new key decides whether saved state may be reused.

## 1. Three responsibilities

| Name | Question it answers | Authority | Changes when |
|---|---|---|---|
| (A) Numerical compatibility | May this saved, parked or cached state be reused by this process? | the existing keys: `PrefixIdentity` → `LoadIdentity`, the `numeric_path` strings, `CausalNamespaceSpec`, `ParkIdentity`, the paged-pool namespace | an arithmetic-changing decision changes |
| (B) Physical execution profile | On what hardware, placement and tuning is this process running? | `PlanDecision` rows (typed below) plus device and build facts | a decision that leaves the numbers alone changes |
| (C) Request receipt | What happened in this one request, and under which identity? | the request log line (`server/reqlog.rs`) | every request |

(A) and (B) are computed once per load and are immutable for the life of a store. (C) is per request and is never hashed into (A) or (B).

## 2. Audit of the existing identity vocabularies

Read first-hand at `d4a4680072`; paths are `engine/src/` unless stated.

| Structure | Where | Carries | Serialization | Responsibility today | What it does not cover |
|---|---|---|---|---|---|
| `PrefixIdentity` | `family/session.rs:774` | weights, tokenizer, template, tenant digests as `Arc<str>` | folded into a path tag; `is_pinned()` gates persistence | artifact identity of a load | arithmetic, device, build |
| `CausalNamespaceSpec` | `family/step/chunk_identity.rs:248` | `model_digest`, `tokenizer_digest`, `adapter_digest`, `rope_and_layout_digest`, `tenant_scope`, each a domain-separated SHA-256 | `CausalChunkNamespace::from_spec` | namespace of parked and peer-cached KV blocks | the numeric path, projection routes, recurrence |
| `RopeAndLayoutSpec` | `family/step/chunk_identity.rs` (digest `digest_optional_v`) | KV formats, heads, head dim, block tokens, attend and delta slots, RoPE sections, base, factor, context | into `rope_and_layout_digest` | KV geometry and position encoding | arithmetic switches |
| `gguf_identity_digest` | `weights/gguf_identity.rs:21` | header digest, pinned full digest, file length, modification time, three 4 KiB samples per tensor | `[u8; 32]` | checkpoint identity for the on-disk prefix cache | anything about execution |
| `numeric_path()` | `family/qwen/cuda/step/sessions.rs:567` | prose: KV form, decode projections, chunk projections, prefill piece rows, routing | `String` | the Qwen step's arithmetic identity | typed fields; other families write their own |
| `LoopPrefixPath` | `family/qwen/cuda/step/sessions.rs:74` | `q8_kv`, `delta_slots`, `attend_slots`, `heads_kv`, `head_dim` | `Copy` value compared by `PrefixStore` | in-memory prefix key for the shared step | the step's own `numeric_path()` text |
| `SnapshotShape` | `family/step/snapshot.rs:63` | recurrent kind and sizes, per-visit row shape, KV formats, window and indexer specs, position encoding, `RecurrenceDescriptor` | `describe_canonical()` text | buffer ABI of a snapshot | whether two shapes are numerically interchangeable |
| `LoadIdentity` | `family/kv_disk/mod.rs:256` | weights, tokenizer, template, `numeric_path`, layout text, `FamilyContract`, tenant scope, `RecurrenceDescriptor` | struct compared field by field | disk-tier entry compatibility | device, tuning, build |
| `FamilyContract` | `family/kv_disk/mod.rs:277` | adapter, backend, snapshot schema, payload ABI, position policy, render mode | `&'static str` fields | which family and schema wrote an entry | — |
| `RecurrenceDescriptor` | `family/kv_disk/mod.rs:209` | passes, first and last core layer, adapter tensor digest | struct; `is_stock()` | looped depth of an entry | — |
| `ParkIdentity` / `ParkKey` | `family/parking.rs:62`, `:74` | model, template, cache config, format version, profile, image digests, token prefix | `Hash` key | Honeycomb park compatibility | the numeric path (shared step: cache config is the rope and layout digest only) |
| paged-pool namespace | `family/gemma/gemma4/resident/bolt.rs:295` (`namespace_from_identity`), checked by `verify_namespace` (`sched/paged_pool.rs:90`) | a 32-byte digest of Bolt's `weights_identity` hex; passed to `GpuKvBlockPool::new_empty_handle` / `attach_sequence` (`gpu_kv_pool.rs:415`, `:854`) and to the per-namespace `PrefixBlockCache` (`gpu_kv_pool.rs:968-972`) | byte equality | virtualized KV8 block cache of Gemma 4 | no numeric path, no layout, no tokenizer; not derived from `CausalNamespaceSpec` |
| `numeric_switches()` | `kernels/cuda/mod.rs:167` | exact transcendentals, rounded q8_1 sums, prefill q5k and codebook GEMM, decode dq roles | `String`, appended at five sites | **the existing registry of arithmetic-changing CUDA switches** | typed provenance; non-CUDA arms |
| receipts | `server/residency.rs:85`, `kernels/cuda/device_gate.rs:29`, `family/mem/tp_placement.rs:107`, `family/mem/fill.rs:42`, `family/mem/residency_transition.rs:106-185` | switch timings, gate kind, placement evidence, tier bytes, transition counters | per-type structs | telemetry | build, kernel identity, numerics class |
| `RunReport` / `PrefillReport` | `family/decode_step/run_report.rs:53`, `:152` | capture outcome, host syncs and writes; chunk verdicts, arena bytes, KV mode, weight layout | `Copy` struct and text log lines | per-run and per-prefill telemetry | a JSON schema |
| request log | `server/reqlog.rs:71`, `:646`, `:689` | method, endpoint, prompt digests, timings, token counts, prefix report, park report, first-token margin | JSON line | per-request telemetry | build, device, profile, numeric path |
| harness `run_identity` | `qualification/flint-p0p4/p0/plan.json` | runner, executable, weights and prompt digests, driver and CUDA versions, config, env overrides | JSON, checked by `validate_receipt.py` | frozen identity of a qualification run | not produced by the engine |

### What the audit establishes

1. **Three identity systems must move together.** The prefix and disk system (`PrefixIdentity` → `LoadIdentity` → `numeric_path`), the park system (`CausalNamespaceSpec` → `ParkIdentity`) and the paged-pool namespace of Gemma 4 Bolt (`namespace_from_identity`, a digest of the weights identity alone) are independent. A new arithmetic term has to reach all three or state saved under one arithmetic will restore under another.
2. **`numeric_path` is a string contract, not a function.** It is carried as a `String` by `family/kv_disk/mod.rs:262`, `family/step/state_disk.rs:468`, `family/step/pooled_host.rs:926`, `family/step/stepper.rs:54`, the Qwen step, Inkling's `disk_numeric_path` (`family/inkling2/cpu_forward.rs:1506`) and Gemma's KV tier. `open_card_disk` (`family/session_park.rs:4893`) composes the longest one: step path, position encoding, batched-window flag, TF32 GEMM, codebook GEMM and `numeric_switches()`. The string is the authority; typed fields may only produce it.
3. **`numeric_switches()` is the registry to extend.** It is appended at `family/step/pooled_host.rs:1993` and `:4633`, `family/session_park.rs:4928`, `family/raon/raon1/serve.rs:441` and `family/qwen/qwen36/cuda/prefix_disk.rs:147`. A new arithmetic-changing CUDA switch that adds its term there reaches every disk tier at once.
4. **The shared-step park namespace does not see the numeric path.** `ParkIdentity.cache_config` is the rope and layout digest (`family/session_park.rs:7245-7250`), and `ParkIdentity.template` is assigned the *tokenizer* digest there, not the template digest its own documentation describes (`family/parking.rs:53-61`). Flint's park identity has its own `cache_config_hash` over the KV profile, chunked-prefill flag, chunk size, row block, context limit and layer major (`family/flint/park_identity.rs:131-160`), and the dormant stage's `block_park_key` is a third space keyed by chunk id and block layout (`family/step/dormant_stage.rs:2974-3010`). Neither carries the step's `numeric_path()` string.
5. **A runtime-mutable term must be captured when state is saved.** `exact()` reads a `Cell` in Raon-1 (`family/raon/raon1/cuda.rs:1785`) and Gemma 4 (`family/gemma/gemma4/step.rs:639`), while the park namespace is fixed when the store opens.
6. **Raon-1's prefix store keys on nothing.** `type PrefixPath = ()` (`family/raon/raon1/serve.rs:198`): the first numerical field added there invalidates every Raon-1 prefix entry once.
7. **Prefill piece rows are numerical today and stay so.** `numeric_path()` includes `rows.piece_rows`; chunked prefill is not row-invariant by design, so the term belongs in (A).
8. **No build, driver or reply identity exists in the engine.** `engine/build.rs` emits no `rustc-env`; nothing calls `cudaDriverGetVersion` or `cudaRuntimeGetVersion`; no `system_fingerprint` field exists in `server/wire.rs`; `/v1/system` reports `CARGO_PKG_VERSION` and the compiled backends only (`server/router.rs:468-470`).
9. **`ResourceLedger` is not a type on this commit.** The name appears only in comments and the switch lifecycle document (`family/mem/resource_cost.rs`, `family/mem/residency_transition.rs`, `family/mem/phase_residency.rs`). The ledger-shaped record that exists is `MemoryHeadroomInput`, which is physical only.
10. **ARC has no engine code.** `task/adaptive-reasoning-control` is at `b89c89c5a9` on base `77093a194c`: 17 files, eight design documents and nine Python scripts, zero files under `engine/`. The Phase 0 audit named the merge-base as the lane tip; this is the correction.

## 3. (A) Numerical compatibility

**Authority unchanged.** The keys in §2 remain the only things that decide reuse. R1 adds no field to `LoopPrefixPath`, `LoadIdentity`, `ParkIdentity` or `numeric_path` strings. It adds one optional digest to the park system and one rule.

**Rule A1 — participate by default, exempt by qualification.** Every decision that changes arithmetic contributes a term to the applicable numeric path. A decision contributes no term only where a device test proves byte equality for the shape class in use. The proof is per family and per geometry, never global.

**Rule A2 — terms are captured when state is saved.** A store pins its terms when it opens and refuses to write under different terms; a runtime-mutable term (`exact`) that changes after open closes the store for writes with a logged reason, the way dormant recall already closes the disk tier. Enforcement touches the Qwen step files and is deferred until the convergence lane's custody clears (R5's gate).

**Rule A3 — every identity space moves together.** The audit found three, not two.

- *Park namespace.* `CausalNamespaceSpec` gains `arithmetic_terms: Option<[u8; 32]>`. `None` reproduces today's five-field namespace byte for byte. `Some(d)` is a domain-separated SHA-256 over the *existing strings* as opaque inputs: the step's `numeric_path()`, `numeric_switches()`, and the extra terms the disk string already names (position encoding, batched window). No new term vocabulary is parsed or invented. `ParkIdentity.cache_config` becomes `H(layout_digest ‖ d)` when `Some` and stays `layout_digest` when `None`, computed by one function shared by the three session-park builders (`family/session_park.rs:7245`, `:7308`, `:7368`) so they cannot drift. Five production sites build the spec: `session_park.rs:3821`, `:7237`, `:7300`, `:7360` and `family/step/dormant_exec.rs:3611`. None of them has the step's numeric path in hand today. The store constructors are `SessionParkStore::from_loop_step_config`, `from_step_state_config` (ten call sites in `family/step/pooled_host.rs`), `from_qwen36_config` and `set_qwen36_identity`, so the digest rides in `SessionParkConfig` and each call site stays one line; `open_card_disk` already receives the step path as `step_numeric_path` (`session_park.rs:4903`).
- *Paged-pool namespace.* `namespace_from_identity` (`family/gemma/gemma4/resident/bolt.rs:295`) is a digest of the weights identity alone, so it needs the same `d`. That file is in the convergence lane's uncommitted set, so R1 leaves it alone: the pool namespace keeps no terms until that lane lands. This is the one place where rule A3 is knowingly unmet, and it is recorded as debt.
- *Disk tier.* Nothing to add: a new arithmetic term goes into `numeric_switches()` or the step's `numeric_path()`, which every disk tier already carries.

Two park identity spaces are deliberately left alone: `block_park_key` (`family/step/dormant_stage.rs:2974`), which keys dormant blocks by chunk id and layout, and Flint's `park_identity` (`family/flint/park_identity.rs:131`), whose cache config is its own hash of prefill shape parameters. Neither carries a numeric path today; adding one to them is a separate decision.

**Rule A4 — (B) never enters (A).** The profile digest, device identity, build identity and every decision whose numerics class is `BitIdentical`, `TokenIdentical` or `Informational` are excluded from every key in §2. A unit test asserts that flipping a (B)-only decision leaves `LoopPrefixPath`, `numeric_path()`, `LoadIdentity`, the causal namespace, `ParkIdentity` and the paged-pool namespace byte-identical.

### Where each decision participates

| Decision | Numerics class | In (A) today | In (A) after R1 | Note |
|---|---|---|---|---|
| KV format (`q8_kv`, `KvFormat`) | `Tolerance` | yes (`numeric_path`, `RopeAndLayoutSpec`) | yes | — |
| decode projection route (`dq`) | `Tolerance` | yes | yes | — |
| chunk projection route (`exact_chunks`) | `Tolerance` | yes | yes | runtime `Cell` in Raon-1 and Gemma 4 (A2) |
| prefill piece rows | `Tolerance` | yes | yes | not row-invariant |
| routing mode | `Tolerance` | yes | yes | — |
| exact transcendentals, rounded q8_1 sums, q5k and codebook GEMM, decode dq roles | `Tolerance` | yes (`numeric_switches()`) | yes, and in the park digest | — |
| TF32 prefill GEMM (`FIFI_CUDA_GEMM_FP_TC`) | `Tolerance` | yes (disk string) | yes, and in the park digest | — |
| batched window (`FIFI_STEP_BATCHED_WINDOW`) | `BitIdentical` for Qwen3.6 rows ≤ 8 by device test; `Unclassified` elsewhere | yes (disk string) | yes until R4 widens the proof | exemption is R4's deliverable, per family and geometry |
| recurrence depth | `Tolerance` | disk tier only (`LoadIdentity.recurrence`) | also in the park digest | — |
| attention split count | `Unclassified` (Gemma names it in its KV-tier path) | family-specific | unchanged until classified | R4 classifies: `atomicAdd` split is `Tolerance` |
| EXL3 rows 9..=144, grouped MoE dispatch, decode split-K | `Unclassified` | no | R4 adds terms when it qualifies the switches | — |
| KVQ codec | `Unclassified` | no | term when KVQ is enabled | — |
| speculative verification | `BitIdentical` where the window is row-invariant; `Tolerance` otherwise | no | term only for a non-row-invariant window | R3 measures |
| tensor-parallel reduction split | `Tolerance` unless fixed-order | — | term when topology is used | future |
| continuous depth batching | `Tolerance` unless proven | — | term when enabled | future; speculation off at `T ≥ 2` |
| kernel choice among bit-identical alternatives, tile sizes, placement that preserves reduction order, graph capture, tuning | `BitIdentical` or `Informational` | no | no | (B) only |

### Migration

With the switch off, nothing changes. With it on, the session-park namespace carries the terms digest, so every existing park stops matching once: a cold restore, never a wrong restore, and the miss is reported in the receipt's `restoration` term so the deliberate migration is distinguishable from a bug. That one-time miss is the price of a namespace that recorded no arithmetic terms before; a (B)-only change never causes one, and with the switch off nothing stops matching at all. Gemma 4 Bolt's block pool keeps no terms in R1 and therefore keeps matching. Raon-1's prefix store stays unkeyed until it gains a `PrefixPath`; that is a separate slice.

## 4. (B) Physical execution profile

```text
ExecutionProfile
  schema        u32
  build         BuildIdentity     version, commit, dirty, rustc, backends, cuda_toolkit, cuda_runtime, driver
  device        DeviceRef         index-free: uuid, compute capability, sm count, vram total, driver, runtime
  decisions     Vec<PlanDecision> the typed rows of §6
  digest        [u8; 32]          SHA-256 over "fifi-execution-profile-v1" and the canonical JSON of the rest
```

**Rule B1 — where (B) may appear.** `/v1/system`, the request receipt, the tuning persistence key (R6), and the graph replay generation (R6: a retune invalidates captured graphs by generation, never state). Sizing and admission records already are physical (`TierPlan`, `MemoryHeadroomInput`) and may read it.

**Rule B2 — where (B) may not appear.** Every key in §2. Captured graphs bake device addresses (`kernels/cuda/resident/gpu_kv_pool.rs:108-113`), so a (B) change that reallocates device tables invalidates graphs through the existing generation, not through a key.

**Rule B3 — policy ownership.** `capability::tuning::decide` and each family's `qualified_default` choose values; `PlanDecision` records them; `PlanRows::plan_rows()`, `capability/cli.rs` and `capability/bundle.rs` serialize them. The renderer gains no branch that selects a value. Today the tuner has one production caller, the Flash-Next start's diagnostic line (`family/qwen/flash_next/cuda/start.rs:490-565`), which applies nothing.

**Reserved axes.** `PlanScope::Topology` covers a multi-card placement; the device list enters the profile digest, and (A) only when a reduction crosses cards. `depth_batch` (rows carried across depth passes) is a reserved decision name; it is `Tolerance` until proven.

**Rule B4 — host-memory-only rows are outside the profile digest.** A decision row that declares no device bytes (`vram_bytes` `None` or `0`), no numerics (`Informational`) and no tuning cost (`tuning_ms` `None`) changes where host memory or disk is used, never what the device computes or which tokens come out. Such a row is listed in `decisions` and left out of the digest, so a host-memory switch does not change the fingerprint. The digest of `4cc0cac85a` hashes the whole `decisions` vector, which is empty today; the filter lands with the slice that first fills it. `FIFI_KVQ_DERIVED_STATE` is the first such row (§13).

## 5. (C) Request receipt

```text
ExecutionIdentity   immutable per load: schema, build, profile digest, numerical digest,
                    and the prepared terms of §5.2. digest = SHA-256 over "fifi-execution-identity-v1"
                    and its canonical JSON. Emitted on /v1/system as `execution_identity`.
ExecutionReceipt    per request: { identity: <digest>, telemetry: {...}, prepared: {...} }
                    written as the `fifi_execution` object of the request-log line.
```

`numerical digest` is a reference to (A), not a new key: SHA-256 over the applicable identity strings this process resolved. The keys themselves stay authoritative; the digest only lets a receipt name which authority was in force.

**Transports.** `/v1/system` carries the full `ExecutionIdentity`; every completion response carries the digest in the `x-fifi-execution-identity` header (the JSON reply and the SSE reply are separate returns in `server/chat.rs` and `server/completions.rs`, so one helper in `chat.rs` stamps both; `server/wire.rs` is unchanged); the request log carries the receipt. Adding `system_fingerprint` to the reply body is possible later and is not needed for the contract.

**Rule C1 — telemetry is never identity.** Timings, token counts, row counts, capture outcomes, request ids and prefix reports live in the receipt's `telemetry` object and are never hashed.

### 5.2 Prepared terms

Each term is `null` until the subsystem that fills it exists; the contract reserves the name and its shape now so a later slice does not have to redesign the receipt.

| Term | Shape | Filled by |
|---|---|---|
| `recurrence` | `RecurrenceDescriptor` as it stands (passes, core, adapter digest) | the looped-depth lane |
| `adapter` | `{ digest, kind }` of real adapter tensors; `null` for every load today, because `CausalNamespaceSpec.adapter_digest` hashes the chat template and generation config, not weights | a future adapter loader |
| `speculation` | `{ mode, drafter, max_rows, window_rows, verify_numerics }` | R3 |
| `kvq` | `{ codec, version, config_digest, pages_digest }`; `pages_digest` is `null` until a kernel reads a page | the KVQ lane |
| `handoff` | `{ peer_engine, peer_identity_digest, protocol }` | the collaborative-inference lane |
| `restoration` | `{ source: prefix\|kv_disk\|park\|checkpoint, tier, source_identity_digest, matched, reason }`; `tier` names the Honeycomb block tier that served a park restore (warm device, RAM, NVMe) and is `null` for the other sources | this lane, per request |
| `topology` | `{ ranks: [DeviceRef], reduction }` | a future distributed slice |

## 6. `PlanDecision` typed extension

```rust
pub enum PlanScope    { Engine, Device, Model, ShapeClass, Topology }
pub enum PlanSource   { Unclassified, Default, Env, Persisted, Measured, Verdict }
pub enum PlanNumerics { Unclassified, BitIdentical, TokenIdentical, Tolerance, Informational }

pub struct PlanDecision {
    pub name: String,
    pub chosen: String,
    pub alternatives: Vec<PlanAlternative>,
    pub fixed_at: PlanFixity,
    pub scope: PlanScope,            // where the decision applies
    pub source: PlanSource,          // provenance of `chosen`
    pub env: Option<String>,         // the FIFI_* override that decided it, when one did
    pub numerics: PlanNumerics,      // decides (A) participation (rule A1)
    pub vram_bytes: Option<u64>,     // declared device-memory cost; None = none or not declared
    pub tuning_ms: Option<u64>,      // declared first-run cost; None = none
}
```

- `Default` yields empty name and choice, `Engine`, `Unclassified`, `Unclassified`, `None`, `None`, `None`. The eight non-test construction sites add `..Default::default()`; the preflight and bundle render the new fields, so unclassified rows are visible as debt rather than silently physical.
- Nothing reads a tuner `Choice` as a decision row yet: its only production caller is the diagnostic line. `Choice.provenance` is added by R6, when a tuner choice first becomes a `PlanDecision` with a `source`; the mapping is fixed now: override → `Env`, mode off or no candidate → `Default`, candidate → `Verdict` for a family's qualified rule and `Measured` for a measured candidate, which means `Decision.candidates` carries a `PlanSource` per candidate from that slice on.
- `Unclassified` may not be an input to measured selection (R6), and `Tolerance` decisions are never re-tuned without an explicit invalidation decision: the tuner's `piece` decision is one of them, because piece rows are in (A).
- Serialization is additive: `capability/bundle.rs:173-186` keeps its four keys and gains the six fields.

## 7. Kernel-variant record (shared with the MiniCPM5 lane)

The decision `attn_decode.geometry` is which form runs for a shape class; it stays in the shared kernel and is static today (`source = Verdict`). Measured selection between the forms of one shape class belongs to this lane (§12). The record is the evidence a decision cites. Schema `v2` adds the operation, the typed KV format, the measurement conditions, the numerical qualification provenance and the resource costs:

```json
{
  "schema": "fifi.kernel-variant-record.v2",
  "decision": "attn_decode.geometry",
  "operation": { "vocab": "fifi.capability-matrix.v1", "id": "decode", "backend": "cuda" },
  "variant": { "kernel": "attn_decode", "template_args": { "D": 128, "G": 16 }, "dispatch": "single-group" },
  "shape_class": { "model": "minicpm5", "q_heads": 32, "kv_heads": 2, "head_dim": 128,
                   "kv_format": { "vocab": "fifi.kv-format.v1", "variant": "F16" },
                   "kv_format_label": "fp16",
                   "compress_ratio": 1, "indexer_compress_ratio": 0,
                   "ctx_bucket": 4096 },
  "conditions": {
    "visit": { "pass": 1, "passes": 1, "core": [0, 0], "adapter": "" },
    "depth_batch": { "primary": true, "extra_roles": 0, "bank_blocks": 0 },
    "expert_residency": { "tier": "card", "mode": "decode_adaptive_cache" },
    "topology": { "ranks": 1, "memory": "discrete", "pcie_link": [0, 0] },
    "rows": 1, "positions": 1, "block_tokens": 128,
    "clock": "locked", "warmup_launches": 0
  },
  "device": { "uuid": "...", "cc": "8.6", "sm_count": 82, "driver": "...", "cuda_runtime": "..." },
  "build": { "commit": "...", "dirty": false },
  "measured": { "registers": 0, "reg_spill_bytes": 0, "occupancy_blocks": 0, "dram_bytes_per_token": 0,
                "us_per_launch": 0.0, "repeats": 0, "spread_pct": 0.0 },
  "numerics": { "class": "BitIdentical", "reference": "split-head-group", "bound": null,
                "qualification": { "receipt": "qual/...", "commit": "...", "gate": "exact-tip-gates", "date": "..." } },
  "resources": { "device": { "tensors": 0, "kv_cache": 0, "work": 0, "headroom": 0 },
                 "host_bytes": 0, "disk_bytes": 0 }
}
```

- **Versioned identifiers.** `schema` versions the record; a reader refuses an id it does not know. `operation.vocab` and `shape_class.kv_format.vocab` version the vocabularies the record cites, so a later change to either enum leaves older records interpretable. `decision` stays the kernel decision name.
- **Authoritative vocabularies.** `operation.id` is one of the twelve capability ids of `scripts/arch_matrix.json` (`decode`, `prefill`, `experts`, `kv`, `kvdisk`, `prefix`, `memory`, `sampling`, `batching`, `loading`, `tokenizer`, `quant`) and `operation.backend` one of `cpu`, `cuda`, `metal`, `mlx`. `shape_class.kv_format` is a variant of the shared `family/kv_format.rs` `KvFormat` (`F16`, `F32`, `Bf16`, `Int8 { group, scale_bytes }`, `Int4 { group, scale_bytes }`, `Affine8 { group, param_bytes }`) with its parameters; that module carries the byte arithmetic every family maps onto, so two records naming the same variant and parameters measured the same cache cost. It is not the two-variant `KvFormat` of `family/mem/moe_context.rs` (`F16`, `Int8`), which is a different type. `kv_format_label` keeps the measuring lane's own name (`fp16`, `int8-g32`) for traceability and is never the key. The remaining enums are named by their variants: `PlanNumerics` for `numerics.class`, `ResidencyTier` (`card`, `pinned`, `disk`) and `ResidencyMode` (`decode_adaptive_cache`, `prefill_whole_layer`) for `conditions.expert_residency`, `MemoryTopology` (`cpu_only`, `discrete`, `unified`) for `conditions.topology.memory`.
- **Shape class and conditions.** `shape_class` is the scope the decision applies to: no live batch size and no position, and the arithmetic constants of the attention, `compress_ratio` and `indexer_compress_ratio` (Flash-Next's `attention.compress_ratios` and `indexer_compress_ratio`; `1` and `0` when the layer does not compress). `conditions` state the state the measurement ran under and are evidence, never scope keys: selection (§12) does not key on `rows`, `positions`, `visit.pass` or the residency tier unless the variant's shape class declares them. `conditions.visit` is `RecurrenceDescriptor` as it stands: `passes`, `core` as first and last layer inclusive, and `adapter`, the SHA-256 of the adapter tensors (empty when the load carries none). `pass` is the pass of the recurrence the measurement ran in, because a launch on a later pass reads the previous pass's bank. `conditions.depth_batch` describes the batched depth-attention mix of `family/step/depth.rs`: whether a primary `(query, out)` was present, how many `extra_roles`, how many `BankMix.blocks`; "batched depth-bank reads serve one row at a time" is the current limit, so `rows` is `1` for them. `conditions.block_tokens` is the cache's block alignment when the cache is block-addressed (Honeycomb's 128) and `null` otherwise. `conditions.clock` is `locked` or `unlocked`; `warmup_launches` is the number of launches discarded before the repeats. `conditions.topology` is one rank until a distributed slice exists; a multi-rank record states the reduction, because the result then depends on it.
- **Numerical qualification provenance.** `numerics.qualification` says where the class came from: the path of the receipt in the measuring lane's qualification receipts, the commit that was qualified, the gate (`exact-tip-gates` and its arm) and the date. `numerics.reference` names the alternative compared against; `bound` is the tolerance when the class is `Tolerance`. A record without `qualification` is evidence and may not be cited by a decision.
- **Resource costs.** `resources.device` uses the four `Demand` fields of `kernels/cuda/plan.rs` (`tensors`, `kv_cache`, `work`, `headroom`) that `admit` sums against free device bytes; a kernel variant normally declares `work` and `headroom` only. `host_bytes` is the figure a load would promise through `HostFacts`/`HostLedger`, `disk_bytes` the figure under `SharedDiskBudget`. The record reports figures and reserves nothing.
- **Field notes.** `variant.dispatch` names the form (`single-group`, `split-head-group`). `measured.reg_spill_bytes` is register spill, because in fifi `spill_bytes` is KV rows spilled to NVMe (`family/session_park.rs:4097`). `measured.us_per_launch` is one launch of the variant on one layer for one token, never a model-level figure. `vram_bytes` of schema `v1` is replaced by `resources.device`, whose sum a `v1` reader can still show.
- **Evidence location.** A record is a file in the measuring lane's qualification receipts, in the `run_identity` shape the Flint gate already validates. Nothing in production reads it; the receipts stay the evidence source until §12's consumer lands, and it reads them from local storage.
- **Coordination state**: the MiniCPM5 lane answered on 2026-12-04 (`01a242f6-7273-774a-a554-bbeb862162a2`): no field-name conflict with anything it has written, and it fixes no record type in code before this answer. Four changes from that answer are in the record above: `kv_format` is an open vocabulary (its resident decode reads the `fp16` cache that `attn_prep` writes; `int8-g32` is the chunked-prefill handoff), `spill_bytes` became `reg_spill_bytes`, `us_per_step` became `us_per_launch`, and `dispatch` names the form. Its records stay in its qualification receipts until §12's consumer cites them from a `PlanDecision` with `source = Measured`. Schema `v2` (2026-12-05) changes `kv_format` from an open string to the shared `KvFormat` vocabulary with the lane's label beside it, and adds `operation`, `conditions`, `numerics.qualification` and `resources`; the lane is told of the change before it writes a record.

## 8. Compatibility matrix

| Subsystem | Where | What R1 does | Invariant to preserve |
|---|---|---|---|
| LoopStep / shared walk | `family/step/recipe.rs:554`, `family/qwen/cuda/step/prefill.rs:272` | nothing; the step files are in the convergence lane's custody | (B) never enters `LoopPrefixPath` or `numeric_path()` |
| PooledStepHost | `family/step/pooled_host.rs:55`, `:204` | nothing | `PrefixStore` keys on `D::PrefixPath` equality; a (B) field there would drop every entry |
| Honeycomb | `family/session_park.rs:3430`, `:4683`; `family/parking.rs:62` | optional terms digest in the namespace; receipt fields | restore matches namespace, token prefix and per-block SHA-256; the namespace widens, the digest path does not |
| Virtualization | `family/gemma/gemma4/resident/bolt.rs:295`; `sched/paged_pool.rs:90`; `kernels/cuda/resident/kv8_block_table.rs`, `gpu_kv_pool.rs` (both staged) | `namespace_from_identity` folds in the terms digest when the switch is on | device tables and slab buffers do not move when (B) or (C) changes |
| ResourceLedger | not a type on this commit | `vram_bytes` is the field a future ledger reads | no second manager; `MemoryHeadroomInput` stays physical only |
| TierPlan / ResidencyManager | `family/mem/*`, `server/residency.rs` | may read (B) | invariant 3: numerical precision is preserved independently of residency (`family/mem/residency_transition.rs:15`) |
| ARC | `task/adaptive-reasoning-control` at `b89c89c5a9`, no engine code | nothing to keep compatible yet | its own design wants a weights digest in the state identity before a controller-driven restore; that is an (A) field this design provides |

## 9. R3: production callers, integration order, screening

### 9.1 Caller audit (verified at `d4a4680072`)

| Component | Production caller | State |
|---|---|---|
| `RepeatIndex` / `RepeatDrafter` | `speculate/driver.rs:186` → `Speculator::decode` → `qwen36/resident/executor.rs:1821`, MLX arm only; the CUDA arm refuses `draft_mode` (`qwen36/settings.rs:462-465`) | live, opt-in |
| `VerifyCostModel` (depth pricer) | `driver.rs:481`, `:547`, only when `with_cost_model` was called; one site: `step/spec_host.rs:1176-1179` under `FIFI_SENSENOVA_DFLASH2_ADAPTIVE` | live, default off |
| `plan_rows` / `choose_rows` (multi-lane planner) | `Speculator::plan_batch` (`driver.rs:420-431`); its only caller is the test at `:1185` | no production caller |
| `StepVerifyCoordinator` | none outside `step/verify.rs` | staged |
| row caps | `QWEN36_MAX_WINDOW_ROWS = 8` (`settings.rs:409`), DFlash2 `clamp(1, 7)` (`qwen/cuda/serve.rs:414`), `m > 8` refused (`spec_host.rs:435`), kernel ceiling 16 (`argmax_rows.rs:25`) | the existing envelope is 8 rows |

### 9.2 Order

1. Attach the existing pricer to the n-gram path behind a `spec.price` decision; give the model a per-model prior and persist its buckets with the profile. No new optimizer.
2. Qualify the existing 8-row envelope: the end-to-end verify-window state test (1+k rows leave recurrent state, KV and sampler state byte-equal to k sequential decodes), the acceptance curve by position for `RepeatIndex` with and without the hybrid tail, and the cost curve `c(k)` for rows 1..=8.
3. Make the multi-lane planner reachable only after a live pooled verify path exists; the blueprint's pooled route is in a file under the convergence lane's custody.
4. Larger layouts are separate qualifications: 9..=16 rows need the EXL3 mid-row path and the graph layout qualified first (R4); nothing in R3 assumes them.

### 9.3 Screening campaign before the full benchmark

One short lease (target under 30 minutes of board time, queued at a holdout release): one public model on the 3090, three short code-edit turns from this repository's own files, the arms speculation off / n-gram / hybrid, depth 1..=7.

- Measures: acceptance by position, `c(k)`, net tok/s per arm, state-parity result.
- Go / no-go for the full ten-turn benchmark: state parity passes, net decode ≥ 1.15× at the best depth on the screening turns, and the pricer picks a depth within one of the best measured depth. Otherwise the full allocation is not requested and the result is recorded as the reason.

## 10. Blueprint reconciliation

Checked against the blueprint at its commit `94a7ba8835`, the ledger at `dd97833151`, and the engine history of every local branch.

| Blueprint or ledger name | State on `main` at `d4a4680072` | Effect on R1 |
|---|---|---|
| `LoopPrefixPath` (blueprint line 120, cited as an exemplar) | exists: `family/qwen/cuda/step/sessions.rs:74`; Qwen's `PrefixPath` (`family/qwen/cuda/serve.rs:616`) | none; it is the in-memory key R1 leaves alone |
| "structured GPU execution receipts" (ledger line 76, commit `bba7d73f4`) | landed as `DeviceGateReceipt`, `SwitchReceipt`, `PlacementReceipt`, `TierReceipt` | none; they are telemetry (C) |
| `ExecutionReceipt`, `GpuExecutionReceipt`, `KernelReceipt` | never in `engine/` on any local branch; not in the blueprint or ledger at their commits or branch bases | the name `ExecutionReceipt` is free for the per-request object of §5 |
| `PayloadAbi` | a field, `FamilyContract.payload_abi: &'static str` (`family/kv_disk/mod.rs:282`), not a type | none |

The Phase 0 audit listed the last five as blueprint names without a definition; that was wrong and is corrected in §9 of the audit. `git fsck` unreachable objects were not searched, so "never" is bounded by the local branches.

## 11. Implementation plan for R1

| File | Change | Custody |
|---|---|---|
| `engine/src/family/execution_identity.rs` (new) | `BuildIdentity`, `DeviceRef`, `ExecutionProfile`, `ExecutionIdentity`, `ExecutionReceipt`, prepared terms, digests (done in `4cc0cac85a`; `device`, `decisions` and `numerical_digest` are empty until a loaded executor reports them) | free |
| `engine/src/family/plan_decision.rs` | three enums, six fields, `Default` | free |
| `engine/src/capability/tuning.rs` | nothing in R1: a `Choice` becomes a `PlanDecision` row only when R6 applies a tuner choice, and that slice adds `Choice.provenance` then | free |
| `engine/src/capability/bundle.rs`, `cli.rs` | render the new fields; `preflight.rs` owns the `decisions` column and its stub rows | free |
| `engine/src/engine/build.rs` | `rustc-env` commit, dirty flag and rustc version (done); the nvcc version is not captured, so `cuda_toolkit` stays `None` | free |
| `engine/src/kernels/cuda/context.rs`, `native.rs` | driver and runtime version through two new `extern "C"` declarations: deferred, because only a native-cuda build verifies them; until then every version field is `None` | free; CUDA-feature only |
| `engine/src/family/step/chunk_identity.rs`, `family/session_park.rs`, `family/step/dormant_exec.rs` | optional terms digest in `CausalNamespaceSpec` (five production sites) and one shared `ParkIdentity.cache_config` derivation (three session-park builders) | free |
| `engine/src/family/gemma/gemma4/resident/bolt.rs` | `namespace_from_identity` folds in the terms digest | convergence lane (uncommitted): deferred, recorded as debt |
| `engine/src/family/step/pooled_host.rs` | `SessionParkConfig` carries the terms digest to the store constructors; the ten `from_step_state_config` call sites keep their shape | free |
| `engine/src/server/router.rs` | `execution_identity` on `/v1/system` | free |
| `engine/src/server/chat.rs`, `completions.rs` | `x-fifi-execution-identity` header on both the JSON and the SSE reply (done) | free |
| `engine/src/server/reqlog.rs` | `fifi_execution` object | free |
| the 17 engine files the convergence lane holds uncommitted: `family/qwen/cuda/step.rs`, `family/qwen/cuda/step/prefill.rs`, `family/qwen/cuda/step/sessions.rs`, `family/qwen/qwen36/cuda/{prefill,seq_part,step}.rs`, `family/step/{moe,rows}.rs`, `family/decode_step/window.rs`, `family/gemma/gemma4/{serve.rs,resident/bolt.rs,resident/bolt_graph.rs}`, `family/mem/hybrid_kv.rs`, `kernels/cuda/resident/{multi_row.rs,multi_row/tests.rs,quantize_q8_1.rs}`, `sched/admission.rs` | none | convergence lane, tip `cc40fb92ff` |

Switch: `FIFI_EXECUTION_FINGERPRINT` through `switch_table!` (`family/switch_table.rs:26`), default off; an unset name resolves through `qualified_default`.

Tests (host): digest stability and sensitivity per field; rule A4's byte-identity test; `None` terms reproduce today's namespace; the three session-park builders derive the same `cache_config`; the terms digest changes when `numeric_switches()` changes; receipt telemetry never changes the identity digest; `PlanDecision` defaults and serde round trip; `/v1/system` and the header under the switch.

Gates: `cargo check`, clippy, lib tests and fmt on the touched files through the shared build runner with the scratch target directory; token stream unchanged with the switch on and off.

## 12. R6: measured variant selection through `PlanDecision`

**Geometry dispatch stays where it is.** The shared kernel keeps its geometry dispatch (`attn_decode.geometry` is `source = Verdict` today) and no family gains a second dispatch path for it. R6 changes only which form of one shape class the kernel is asked to run; the kernel takes that form from a decision row and keeps every other dispatch rule.

**The decision row.** One `PlanDecision` per decision name and shape class carries the selection:

- `name` is the kernel decision (`attn_decode.geometry`), `scope = ShapeClass`, `fixed_at = Load`.
- `chosen` is the form (`single-group`); `alternatives` are the other forms, each with its record's schema id and digest.
- `source` is `Measured` when a qualified record chose it, `Verdict` when the kernel's static rule did, `Default` when no record applies.
- `numerics` is the record's class (`BitIdentical`, `TokenIdentical`, `Tolerance` with its bound, `Informational`).
- `vram_bytes` is `resources.device.work + headroom`; `tuning_ms` is the measured campaign's cost for the row.
- `env` is `FIFI_KERNEL_VARIANT_SELECTION` when the override decided it.

**The consumer.** The first production reader of a kernel-variant record:

1. Reads records from the local receipts directory and refuses a schema id it does not know.
2. Admits a record as a candidate only when its `device` (uuid, compute capability, sm count, driver, runtime) and `build` (commit, dirty) equal the process's `ExecutionProfile`, its `numerics.qualification` is present, its `numerics.class` is not `Unclassified`, and its matrix cell for (model, operation, backend) is either absent or `qualified`. A model the matrix does not list is admitted on the record's own provenance and the absence is reported.
3. Among the candidates of one shape class picks the form with the lowest `us_per_launch` inside the spread limit; a tie keeps the kernel's static form.
4. Refuses a candidate whose `resources.device` sum `kernels/cuda/plan.rs::admit` would not admit against free bytes.
5. Emits the row with `source = Measured`, the chosen record's digest and the profile digest it was admitted under. A record that fails a step is not a candidate and is reported, so a miss is distinguishable from a store that was never asked.

**Invalidation.** A record is bound to the device and build it names. A retune or a driver change makes it a non-candidate, the row falls back to `Verdict` and says so, and `Tolerance` rows are never re-tuned without an explicit invalidation decision.

**Switch and promotion.** `FIFI_KERNEL_VARIANT_SELECTION` through `switch_table!`, default off; unset resolves through the project's rule, `env_override.unwrap_or(qualified_default)` over hardware, model, format and execution path; `=0` keeps rollback. The two existing helpers (`family/mem/host_ledger.rs:112`, `server/self_correct.rs:62`) take no arguments and return a constant, so a selection whose default depends on the hardware profile and execution path needs the keyed form. The promotion ledger row names the gates: one exact-tip battery on the exact tip, a device run that repeats the records' own measurements on the qualification host, and a check of the combined default-on configuration.

## 13. Coordination with DerivedIdentity, Honeycomb canonical state and the resource contracts

**KVQ `DerivedIdentity`.** The KVQ lane's S1 fits code pages over sealed 8,192-row chunks and reads none of them, so attention output is the exact state's with the switch on or off. `DerivedIdentity` is the KVQ lane's type and does not exist on main at this tip, so the bullets below are commitments about a type this lane knows only from the lane's coordination note. For this lane:

- `FIFI_KVQ_DERIVED_STATE` is a host-memory-only decision row (rule B4): `vram_bytes = 0`, `numerics = Informational`, `tuning_ms = None`. It is listed and not hashed, so the fingerprint is the same with the switch on and off.
- `PreparedTerms.kvq` stays `null` while nothing reads a page. When S2's kernel reads pages, the codec configuration enters `config_digest` and the SHA-256 over the `DerivedIdentity` digests of the pages read enters `pages_digest`; that is the fingerprint's coverage of page identity and codec configuration that the lane requires.
- `DerivedIdentity` stays a separate type. R1 references it by digest and does not extend `StateIdentity` (device geometry, no row content), `SketchPrefix` (session-private) or `ChunkId` (dormant blocks). One identity type for every derived artifact is Dan's decision; this design recommends keeping them separate.

**Honeycomb canonical state.**

- No identity field enters the canonical state: the `SnapshotShape`/`StateSnapshot` byte order, the `CausalNamespaceSpec` park namespaces and the block keys are unchanged by the switch, so a parked or spilled session restores bit-compatibly whatever the fingerprint says.
- The receipt's `restoration` term gains `tier` for park restores, named from the Honeycomb block tier that served it (warm device, RAM, NVMe); `prefix`, `kv_disk` and `checkpoint` leave it `null`. R1c reports it from the park store's own restore-source record (`last_restore_source`, `family/session_park.rs:1276`).
- The staged CoW KV8 pool and block table carry no identity term until they land: neither `kernels/cuda/resident/gpu_kv_pool.rs` nor `kv8_block_table.rs` exists at this tip; those are the paths the Phase 0 audit names for the planned paged KV block tables.

**Shared resource-management contracts.**

- One authority per resource stays: `HostFacts`/`HostLedger` for host RAM, `ResidencyManager` for VRAM, `TierPlan` for expert tiers, `SharedDiskBudget` for disk, `ResourceCostEstimator`/`MemoryHeadroomInput` for cost prediction, and the CUDA `admit` for the device plan. A kernel-variant record and a `PlanDecision` report figures in those vocabularies and reserve nothing.
- The record's `resources.device` is `Demand`. `MemoryHeadroomInput` (`capacity_bytes`, `committed_physical_bytes`, `reclaimable_bytes`, `transient_peak_bytes`, `active_sessions`) is the envelope a variant's `work` bytes are checked against when a transition asks for headroom.
- A variant that changes host or disk figures goes through `HostFacts::admit_*` and `SharedDiskBudget`; there is no second check path.

**Custody, storage and status.**

- This design changes no engine file. R6's consumer will touch `family/plan_decision.rs`, `capability/tuning.rs` and one new module; the step files stay in the convergence lane's custody.
- Records and the R6 registry are local artifacts: the lanes' qualification receipts on local disk. Nothing is fetched, and nothing is pushed to the GitHub origin.
- Every switch named here (`FIFI_EXECUTION_FINGERPRINT`, `FIFI_KERNEL_VARIANT_SELECTION`) is experimental and default off.
