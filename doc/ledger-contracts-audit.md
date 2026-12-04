# Host ledger and the six accounting contracts: audit and next contracts

Scope: Dan's directive of 2026-12-04 (second family and second host refusal; coordinated logical
and physical accounting across TierPlan, ResourceLedger, Honeycomb, ResidencyManager,
SharedDiskBudget and VirtualExpertPool; four items counted once; five gates before promotion;
no competing manager; default within the measured scope). Tree: `main` 435cf0c8df. Every figure
below is from the wa ledger or a receipt under the lane directory.

## 1. Authorities, one per resource

| Resource | Authority | Where | Coordination with the host ledger |
|---|---|---|---|
| Host RAM | `HostFacts` + `HostLedger` | `engine/src/family/mem/host.rs`, `host_ledger.rs` | The budget is `min(MemAvailable, cgroup remaining)`; spare is the budget less the OS floor less the other live processes' promises; every admission runs under one lock per shared directory and publishes its process's largest figure of its load window; a dead pid's file is removed by the next reader. |
| VRAM | `ResidencyManager` | `engine/src/server/residency.rs:308` | Per process: VRAM baseline and tolerance. Its host counterpart is the engine's `host_reserve` admitted at announce (`family/engine_announce.rs:391`). |
| Expert tiers | `TierPlan` | `engine/src/family/mem/moe_context.rs:453` | The host tier's pinned bytes go through `admit_payload` (`expert_bank/pinned_region.rs:31`). Mapped experts are checked by `admit_mapped_experts(host_bytes, available)` (`project/cuda.rs:1384`, called at `:1594`) with `available` from `HostFacts::read(..).host_memory()` (`:1590`): the other promises are subtracted there, and nothing is promised, which is right for page-cache bytes shared by the kernel. |
| Disk | `SharedDiskBudget` | `engine/src/family/kv_disk/mod.rs:3815` | KV persistence plus Honeycomb spill stay under one quota; a host save is admitted by `admit_payload` (`kv_disk/host_store.rs:44`). |
| Cost prediction | `ResourceCostEstimator`, `MemoryHeadroomInput` | `family/mem/resource_cost.rs:722`, `:500` | The headroom bridge is "aligned with ResourceLedgerSnapshot ... without duplicating accounting". Its production builders are `residency_transition.rs:809` and `phase_residency.rs:2060`; the headroom check at `resource_cost.rs:1743` is a test. Open: confirm the two builders feed `HostFacts` figures on the host side. |
| Sessions | Honeycomb host store, spill, cost model | `kv_disk/host_store.rs`, `cost_model.rs`, `SessionParkStore` | A snapshot's host bytes are admitted per save; spilled sessions are disk bytes under `SharedDiskBudget`. |
| Expert staging | `VirtualExpertPool` | none in code | The plan name of `FIFI_EXPERT_RAW_STAGE_POOL` (off, experimental-with-gates; `doc/reference/optimization-switch-lifecycle.md:52`); `FIFI_VIRTUAL_EXPERT_POOL` is obsolete. When it lands, its host bytes are one commitment per process at its admission. |

## 2. The four items, each counted once

- **Retained session state.** Physical (resident set or page cache), so already out of
  `MemAvailable`; the ledger holds it only inside the load window and drops it at the load's end.
  `payload_spare`'s rule (host.rs): the process's resident set is charged once and the file cache
  a model read left behind is reclaimable, so neither is charged again.
- **Immutable host-weight caching.** Page cache through the read-only `MappedFile`
  (`family/mapped_file.rs`): shared by the kernel across processes, reclaimable, counted as
  available. No loader promises mapped bytes (Inkling promises its text state; Qwen3.6's mapped
  experts are checked, not promised). No double count found.
- **Predictive model staging.** Today `MappedFile::prefetch` (`MADV_WILLNEED`), page cache, no
  commitment needed. A pinned predictive stage does not exist; contract C3 below defines its
  accounting for the first caller.
- **Outstanding admission commitments.** The per-pid promise files.

## 3. Contracts to extend in the existing ledger (no new manager)

- **C1, one check path.** A host check outside `HostFacts::admit_*` takes its `available` from
  `HostFacts` so the other promises are subtracted (the mapped-expert check already does).
- **C2, unified memory.** On a unified-memory host the pool is one, so a process's device plan
  is a commitment of the same process. `HostFacts::from_unified(physical)` carries no device
  term and the ledger's effect is Linux-only; on the Xavier (Linux) the Linux reader applies and
  the device bytes leave `MemAvailable` only when allocated, seconds after the admission. The
  promise on such a host must cover the device bytes of the plan. Gate: measure on the Xavier.
- **C3, staging transfer.** A `stage(key, bytes)` entry (owner pid, key) held by the staker; a
  load's `promise` that names the same key removes it under the same lock, so the bytes are
  counted once across the transfer. Implemented with its first caller.
- **C4, cancellation, rollback, stale.** Cancellation: the client's disconnect ends the worker,
  the pid dies, the next reader removes the file. Rollback after a successful admission: the
  engine thread's load end closes the window (`engine_thread_ends`). Stale: liveness at read.
  Device gates: (i) a front killed mid-load leaves nothing and the next admission passes;
  (ii) a post-admission failure leaves `.lock` alone; (iii) two triggers at one instant with room
  for one admit exactly one (the lock).

## 4. Second family on the 3090: measured, not reachable

`logs-race/cal-q36-on-t26/` (11:56Z to 11:57Z, binary `39c4b9814668bc90`, Qwen3.6-35B-A3B
Q4_K_M, context 32768, ledger on, 26 GiB target): front A ready in 12 s (status 200); front B
fails at the CUDA admission, "need 20122511872 bytes (tensors 20122511872, KV cache 0)", which
precedes the host admission in its load. By wa: 18.74 GiB per front, 37.48 GiB for two, on a
24 GB card. Raon-1-mini-preview Q4_K_M is 18.33 GiB dense; Mellum's serving arm is Metal;
Inkling with Qwen3.6 needs 18.74 + 10.5 GiB. The second family therefore qualifies on the second
host, where Qwen3.6 runs with host expert banks; the device observation (a second process's plan
sizes from the card's total and fails on free VRAM) belongs to the multi-process objective.

## 5. Gates before broader promotion

| Gate | Status | Where |
|---|---|---|
| Two-load refusal, ledger on against off, Inkling-2-Mini IQ1_M, 32768 tokens | measured, 3090 | `bfe81f98b2/host-ledger/LANDING-REPORT-a3c52b98a7.md` |
| Second family | not reachable on the 3090; the laptop qualification host next | section 4 |
| Second host (the laptop: RTX 4050 6 GiB, 14 GiB RAM) | next: one-front calibration, then the pair | `NOW.md` |
| Cancellation, failed-load rollback, simultaneous admission | device runs to add to the race script | C4 |
| Unified-memory accounting | Xavier | C2 |

`FIFI_HOST_LEDGER` stays default-off.
