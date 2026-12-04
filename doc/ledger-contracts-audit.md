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

## 4. Second family on the 3090: blocked by the CUDA admission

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
| Second family | blocked by the CUDA admission on the 3090 (no host-ledger failure); the laptop qualification host next | sections 4 and 8 |
| Second host (the laptop: RTX 4050 6 GiB) | not measured; branch synced, binary building; one-front calibration first | sections 8 and `NOW.md` |
| Cancellation, failed-load rollback, simultaneous admission | device runs to add to the race script | C4 |
| Unified-memory accounting | Xavier | C2 |

`FIFI_HOST_LEDGER` stays default-off.

## 8. Second directive (2026-12-04 12:20Z): disposition

- The second-family attempt is recorded as blocked by the CUDA admission. Qwen3.6-35B-A3B's
  device plan demanded 20122511872 bytes (18.74 GiB) with 11896553472 bytes (11.08 GiB) free,
  and `kernels/cuda/plan.rs::admit` refused it before the host admission ran. The host ledger
  was not exercised for the second family; nothing in it failed.
- Second host: not measured. The laptop qualification host (RTX 4050, 6141 MiB of device
  memory, 13 GiB available) holds the banked-lane binaries from 2026-11-16, which predate the
  ledger (the EXL3 banked path, out of scope since 2026-12-02). The branch is synced there;
  the build with the `native-cuda` feature failed at the engine's build script (no CUDA
  toolkit found under `/usr/local`). The existing GGUF host-banked execution (expert cache
  placement, host-staged projection groups, the host-expert relief) is the calibration
  subject; model placement changes only for an engine reason.
- The host ledger stays default-off and within its qualified scope (Inkling-2-Mini on the 3090
  host).

## 9. Physical VRAM commitments: who owns what

| Contract | Figure it owns | Source | Scope |
|---|---|---|---|
| `kernels/cuda/plan.rs::admit(demand, free)` | the load's device demand (tensors, KV cache, work, headroom) against the free figure | `memory_info()` (the device's free bytes) at the admission instant | one check per load; nothing published |
| TierPlan (`family/mem/moe_context.rs`, `family/device_budget.rs`) | the demand: the device tier is the tensor set minus the configured host-expert relief (`Q36_P2P_HOST_EXPERT_BYTES`, default 0); `largest_fitting` bisects the context, not the tensor tier | model geometry and configuration | per process |
| ResidencyManager (`server/residency.rs`) | this process's device usage: the probe's used figure above a baseline taken at its start, tolerance 256 MiB | the device probe | per process, after the fact |
| ResourceLedger (`MemoryHeadroomInput`) | `capacity_bytes` is the device total, `committed_physical_bytes` is total minus free | `residency_transition.rs::memory_headroom_input` | device-wide, at a transition instant |

Three notions of committed VRAM coexist: the per-load demand (checked once against free), this
process's probe above its baseline, and the device-wide total minus free. None is published,
so a second process sees another front's load only as a smaller free figure at its own
admission instant. An independent device plan sizes against total capacity because its device
tier is fixed by configuration while the free figure enters only at the admission and the
context search.

Measured (3090 host, Inkling-2-Mini IQ1_M pair, ledger on): with a hog holding 17.37 GiB of
23.56 GiB two seconds after front A's host admission, A's load did not fail. The CUDA
projection placement waited 5036 ms over 3600 attempts, left 72 projection groups (141557760
bytes, 135 MiB) on the host for prefill staging, and became ready in 7.2 s while the host
promise stood.

Direction, through the existing contracts and with no second resource manager: the CUDA
admission records its `required` bytes as a device commitment under the same ledger directory
and lock as the host promise; `admit` compares against free minus the outstanding commitments
of live pids; the record closes at the end of the upload and by the pid rule on exit. TierPlan
and ResidencyManager keep their figures. Qualification: a two-front race on a device with room
for one, on Inkling (which degrades) and on Qwen3.6 (which fails).

## 10. ResourceCostEstimator builders

- Production: `residency_transition.rs::memory_headroom_input(reclaimable, transient_peak)`
  builds `MemoryHeadroomInput { capacity_bytes: total_bytes, committed_physical_bytes:
  total_bytes - free_bytes, reclaimable_bytes, transient_peak_bytes, active_sessions: 1 }`
  from the device figures it is given. It takes no host-memory input.
- Test only: `phase_residency.rs` (6 GiB capacity, 5200 MiB committed, 2800 MiB reclaimable).
  The earlier row naming two production builders closes with this: one production, one test.

## 11. Implemented expert staging against the planned VirtualExpertPool

Implemented and in the measured paths of the 3090 host: the expert cache with placement
(`Inkling GGUF expert cache` record: bytes, slots, layers, budget after placement, headroom),
`moe_evict` (conditional default: decode and prefill budgets, at most 25 %), projection groups
left on the host and staged by prefill (72 of 72 in the hog run), pinned regions, mapped-file
prefetch, the cross-pass pin, the raw-stage pool switch (opt-in), and the host-expert relief of the
Qwen3.6 CUDA start.

Planned, not built: the VirtualExpertPool, shared physical expert allocations across models
under Honeycomb, and hierarchical VRAM, RAM and local NVMe residency. Measured staging and
restoration costs go to ARC with the first real staging caller (C3).

## 12. C4 on the 3090 (binary 39c4b9814668bc90, Inkling pair, 32768 tokens, ledger on)

| Gate | Run | Result |
|---|---|---|
| Stale commitment | `stale`: a 21474836480-byte (20 GiB) promise file for an exited pid, written before the fronts | A and B admitted (status 200, 200); the file was gone before the first sample; each promise 2534408192 bytes (2417 MiB) |
| Cancellation, hard | `kill-12.3`: SIGKILL to A's worker 1.5 s after its promise, figure 12 GiB | B admitted at 12:12:32Z with its own promise where A's live promise would have refused it; B's turn 200 with a completion; A's turn 503 |
| Cancellation, graceful | `term-12.3`: SIGTERM to front A 1.5 s after its promise, figure 11 GiB | B's first turn refused 0.2 s before the signal: budget 13530198016 bytes (12.6 GiB), shortfall 123652160 bytes (117 MiB), naming the live promise; the front's shutdown drained the worker (exit 0, no forced kill); the file was gone by the next sample; B's second turn admitted |
| Post-admission failure | `hog-24`: a trigger-armed hog | not a failure: the load degraded (section 9); `hog2-24` signals the hog by the promise itself |
| Simultaneous admission | `simul-12.3`: both triggers together | both admitted with two promises coexisting; the figure rose from 11745 to 15822 MiB inside the admission window (two-front threshold 13026 MiB); inconclusive; `simul-11.5` reruns it |
| Post-admission failure, measured | `hog2-24`: a hog signalled by A's promise file held 20.41 GiB of 23.56 GiB 0.01 s after the signal | A's load failed after its host admission: `GPU relative attention is not admitted ... it needs 3254779904 B and 848625664 B is free` (3.03 GiB needed, 809 MiB free, shortfall 2406154240 B); worker exit 1; A's turn 503; A's file was absent at 12:35:54Z; B, triggered 20 s after the promise, was admitted and ready in 4.6 s (turn 200). The run does not distinguish a close by the failure path from a removal by B's reader under the pid rule; a directory sampler between the failure and B's admission is the next step |
| Simultaneous admission, floor | `simul-11.5`: both triggers together | the servo froze 11797 MiB (target 11776) and the figure had fallen to 8.875 GiB by the admissions (another lane's cycling job); both fronts were refused by the floor before any promise was published (budgets 9529454592 and 9479053312 bytes, no `promised to other` clause). The lock gate under simultaneous admissions is still unmeasured on the device and is covered by the two-process unit tests. Next: a quiet host, a servo-verified figure inside the one-front window, `SIMULTANEOUS=1 B_DELAY=0` |

Wolfram queries (wa CLI, 2026-12-04): `13530198016 bytes in GiB` (12.6), `(8589934592 +
2*2534408192) bytes in MiB` (13026), `11896553472 bytes in GiB` (11.08),
`3254779904 bytes in GiB` (3.031), `848625664 bytes in MiB` (809.3), `9529454592 bytes in GiB` (8.875),
`3254779904 - 848625664` (2406154240).
