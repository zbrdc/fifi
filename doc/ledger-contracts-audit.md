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
| Two-load refusal, ledger on against off, Inkling-2-Mini IQ1_M, 32768 tokens | measured, 3090 | the landing report of the host-ledger slice (`LANDING-REPORT-a3c52b98a7.md`, kept with that slice's qualification records) |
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

## 13. Third directive (2026-12-04 12:45Z): release mechanisms, the one-front window, C1 landed, C2 and C5 designed

The C4 device evidence of section 12 is accepted within its scope (the Inkling pair on the 3090,
frozen binary 39c4b9814668bc90); `FIFI_HOST_LEDGER` stays default-off. No pause was recorded on
the shared GPU log or in the local instructions at 12:55Z; the runs below took one card lease.

**Release mechanisms, instrumented.** The ledger's lifecycle paths leave one line each: the
owner's release names its trigger (`the starter's load call returned`, `the engine thread's load
ended, on return or on unwind`, the holder's close) with the pid and the figure it withdrew, and
a reader's removal of a dead process's file names the reclamation (`reclaimed the stale promise
of pid N (B bytes): the pid is gone`). The frozen binary predates these lines, so the same lease
sampled the ledger directory every 0.2 s (`pid=promised bytes`), which shows the mechanism
without them.

**Simultaneous admission inside a controlled window (gate iii).** The fronts start only once
`MemAvailable` has sat inside the one-front window for three consecutive seconds: `[10610,
13026)` MiB (wa: 8589934592 + 2534408192 bytes = 10609 MiB; 8589934592 + 2*2534408192 bytes =
13026 MiB). Measured: 11556 MiB (11.29 GiB) at the start, two triggers at one instant, pid 981013
published 2534408192 bytes under the lock and was admitted (its first turn answered 200); the
other front was refused by the ledger alone: `needs 2534408192 bytes plus 8589934592 bytes for
the OS floor and 2534408192 bytes promised to other loading engines. Available host/cgroup
budget: 12672745472 bytes` (the bare spare, 4082810880 bytes, would pass it; less the promise,
1548402688 bytes stand). The promise stood 6.183 s and its owner withdrew it at the load's end.

**A failed load inside the window: a finding for C5.** In the second run (12569 MiB, 12.27 GiB,
at the start) the front passed its first host check (pid 999555, 2534408192 bytes), then refused
itself two seconds later at a second check of the same requirement: `Available host/cgroup
budget: 10438811648 bytes` (9.72 GiB) against 11124342784 bytes needed with the floor. Its own
text state had materialized between the two checks and left `MemAvailable`, while the same
requirement was asked for again: the owner's materialized allocation is counted twice, once as
consumed and once as required. The earlier run at 24 GiB hid this behind its margin. The release
mechanism is established all the same: the file was gone 3.233 s after the failure status, with
the front alive and no admission by any other process in the interval, so the owner released it
(proactive rollback); a reader's reclamation is the other line, shown by the stale-file gate of
section 12. Contract for C5's next slice: a process's promise counts its reservation until the
load's end, and the bytes it materializes are credited back to its own later checks
(`HostLedger::materialized(bytes)` beside the allocation that materializes them), so observed
free memory less outstanding reservations counts each byte once.

**C1, landed.** `HostFacts::unreserved_budget` is the budget less the other live processes'
promises (the snapshot's figure and the live one, the larger), and `host_available_bytes_for`
hands the streamed host checks (the Nemotron35 serving admission) that figure, so a check outside
`admit_*` subtracts what the one admission check subtracts. Pinned by one unit test. Gates: fmt,
clippy `-D warnings`, `family::mem` 230 passed / 2 ignored, `nemotron35::admission` 5 passed /
2 ignored. Open under C1: the streamed check still decides outside the ledger lock and publishes
no promise of its own; the next slice runs it under `HostLedger::admission` and records it.

**C2, designed; the Xavier is the environment.** A unified host is `Provenance::Unified` (the
MLX families) or, on Linux, a CUDA device whose `integrated` attribute is set (a vendor-neutral
attribute; the Jetson is its first case). On such a host the device plan's demand (tensors,
cache, work, headroom) at `plan::admit` is added to the process's promise under the same lock
(`HostLedger::record_device`), so one promise covers the host and device bytes of one pool, and
each byte is counted once: the device allocations leave `MemAvailable` only as they materialize,
and the reservation stands until the load's end. Environment facts for the qualification: CUDA
12.2 `nvcc` (JetPack 5), a cargo under the system prefix, 8 cores, 436 GB free on the NVMe and
models for a second family (a 12B code model at Q4_K_M, about 7 GB). The branch is built there
next and the pair race runs with the second family.

**C5, designed.** Commitments stay in the ledger directory, keyed by stable identities: the
memory domain (`host`, or a device by its PCI bus id and UUID) and the owner pid (`<pid>` for
the host domain, `<pid>@<domain>` for a device). A reader sums the domain it admits against, so
VRAM commitments and host commitments are coordinated by one infrastructure and never mixed
into one figure. Reservations are the promise files of loading processes; materialized
allocations belong to their owner and are credited back as above; admission compares the
requirement against observed free memory less the other processes' outstanding reservations.

**Responsibilities, kept apart.** ResourceLedger owns device allocations, TierPlan plans the
placement, HostLedger admits the host and device commitments and runs the load window's
lifecycle, ResidencyManager orchestrates engines, switches and restoration. Each extension
above lands inside one of them; no competing manager is introduced. C3 (`stage(key, bytes)` with
the transfer under the same lock and rollback on cancellation) is built with its first real
staging caller, as section 3 defines it.

**Separate items.** The laptop's build environment (a CUDA 12.x image for its driver level) is
resolved on its own before any run there. The roadmap stands: hierarchical VRAM, RAM and local
NVMe residency, the VirtualExpertPool, shared immutable weight caching under Honeycomb, with
independent model state and measured transition costs for ARC (sections 9 to 11). No default
changes; the GitHub origin stays on HOLD.

## 14. Allocation-site credit (2026-12-04 14:05Z): the resident-set shortcut refused, the first hook placement refused, the credit without a site

**A first credit, refused by the device.** A first slice credited the owner's anonymous resident
growth (`RssAnon` since the window opened, capped at the need) in place of a report from the
allocation. Under that binary (`2aba7ccc7029fe78`, lease `ledger-credit-gates`,
`logs-gates/credit-device.log`, rc 0) the simultaneous gate held: at 10822 MiB (10.57 GiB)
exactly one of two triggers was admitted (pid 1619125 published under the lock and answered 200;
the other was refused by the ledger alone: `needs 2534408192 bytes plus 8589934592 bytes for
the OS floor and 2265128960 bytes promised to other loading engines`), the promise stood 4.773 s,
and the binary's own release line named the trigger: `pid 1619125 withdrew its promise of
2534408192 bytes (443654144 materialized, 0 on the device) (the engine thread's load ended, on
return or on unwind)`. The published figure, though, was 2265128960 bytes, the need less
269279232: the owner's growth before its admission was its weights read into host memory, not
the state, so the promise under-reserved bytes the state had not materialized, and a second
process admitted against them would have been admitted into the owner's allocation. The second
run (hog-11.5, window gate 12605 MiB, 12.31 GiB) never reached the second check: the front's
state check saw 10859282432 bytes (10.11 GiB) with no promise in existence and refused, after
2358018048 bytes had left `MemAvailable` between the gate and the check, so the credit's effect
on a second check was not measured.

**The contract, as section 13 wrote it.** `HostLedger::materialized(bytes, label)` reports,
from beside the allocation that materializes them, the bytes of its need an owner has taken: it
keeps the largest figure reported inside the window, capped at the need, for the owner's later
checks (`own_materialized_bytes`, read by `HostFacts::admit_within`), and republishes the promise
file with the smaller outstanding figure under the ledger lock. A load that reports nothing keeps
its full promise until its window closes. The resident-set reader is removed.

**The first placement, refused by the device (`d7527b4912`, binary `f75fe080989e4624`).** The
hook was placed in Inkling's `host_prefill_plan`, after `state_bytes` and before
`planned::admit_host_state`, on the reading that the opened `CpuForward` already held the state.
Container gates on that commit: clippy with `native-cuda` rc 0 (14:16:13Z) and the release build
rc 0 (14:18:04Z), `logs-gates/credit2-ctr.log`. Under that binary the simultaneous gate failed
three times (`logs-gates/credit-device5.log`, `credit-device6.log`): at a 11090 MiB gate (the
holder froze at 11101 MiB and stayed there) both triggers were admitted and became ready
(`credit-simul-t10e`), both were admitted again under `credit-simul-t11.5c`, and the hog run
`credit-hog-t12d` admitted its second front inside the first's window; the available bottomed at
7967 MiB in `t10e`, 225 MiB under the floor (wa: 8192 − 7967). The cause is the placement:
`admit_host_state` is the state's only admission (every refusal in the front logs precedes the
`CUDA projections` stage, and `engine_announce.rs` holds no other site with that label), and the
hook ran before it, so each front's first admission was credited bytes still free: at 10244 MiB
the bare spare is 2052 MiB (refused) and 4469 MiB with the credit (admitted; wa:
10244 − 8192 + 2534408192/1048576). Two states from that gate leave 6256 MiB before any other
consumption (wa: 11090 − 2 × 2534408192/1048576). A fourth lease (`credit-device6.log`, 48 s
settle) was refused by its own gate, the available falling from 10126 MiB at the freeze to 7710 MiB
by the gate (other lanes' memory), and triggered nothing.

**The finding.** The Inkling text state is lazy: `CpuForward::open` starts with
`features: Vec::new()` and the KV capacity grows through `ensure_progressive_kv_capacity` as rows
are processed, after the load window closes (`sched/worker.rs`: `engine_thread_ends` at the load's
end; the release line precedes the warm turn's kernel lines in every front log). No allocation of
the admitted need falls inside the window, so the credit has no admission to serve there. The
available memory during a load is moved by the upload's staging: in the pre-credit run
`simul-t12.3`, where both fronts were admitted because the available stood above the two-front
figure at their checks (pids 464377 and 464381 at 12391 and 12455 MiB), it went 13404, 12107,
14626, 11347 MiB in about eight seconds.

**The disposition (`fc0f4fe48b`).** The hook is withdrawn from the load plan, so the only
admission keeps its bare check. The ledger-side credit and its three tests stay under an
unreferenced reason (`#[allow(dead_code, reason = ...)]` on `materialized`): armed, unexercised on
every path. C5's device item closes as not applicable as specified. Two ways to give the credit a
site are recorded for a later slice: allocate the admitted state eagerly inside the window (the
reservation and the materialization then coincide, at the cost of the context's bytes up front on
every load), or keep the window open over the state's growth and report each growth step (a
report in `ensure_progressive_kv_capacity` and at the features push, under a lifetime longer than
the load).

**The regression check on `fc0f4fe48b` (binary `c3ef6a08dc8aac29`).** Host gates on the tip: fmt
 clean, clippy rc 0 (15:01:58Z), the ledger tests 232 passed, 0 failed, 2 ignored (15:02:53Z),
`logs-gates/credit-host-gates-7.log`; container gates: clippy with `native-cuda` rc 0 (15:03:23Z),
release rc 0 (15:05:20Z), `logs-gates/credit3-ctr.log`. Lease `ledger-credit-withdrawn`
(`logs-gates/credit-device7.log`, rc 0, 15:11:34Z to 15:12:49Z), case `simul-10g`
(`logs-gates/credit-simul-t10g/`): the window opened at 12004 MiB (15:12:38.61Z, three in-window
samples); pid 2683121 published 2534408192 bytes at 15:12:39.845Z, and the other front was refused
at 15:12:41.92Z by the ledger alone, `needs 2534408192 bytes plus 8589934592 bytes for the OS
floor and 2534408192 bytes promised to other loading engines. Available host/cgroup budget:
12608479232 bytes` (12024.38 MiB; bare spare 3832.38 MiB, spare under the promise 1415.38 MiB
against 2417 MiB needed; wa), status 503. The promise stood to 15:12:44.274Z and was withdrawn at
the load's end with `0 materialized, 0 on the device`; no race process was left. The admitted
front's readiness was not measured: this case ends at the refused front's outcome and cleans up.

## 15. Rebase, the credit's scope, the two-outcome simultaneous test and the next increment (2026-12-04 20:00Z)

**Rebase.** The branch is replayed onto canonical main `d4a4680072`, 11 commits past the base
(Raon-1 looped depth, the walk's attention-slot mapping, three inventory regenerations). No Rust
file of the branch overlaps them; the one shared document, the promotion ledger, merged clean
(`git merge-tree` rc 0). Eight commits, diffstat unchanged (7 files, +586/−41), worktree clean.

**The credit's scope (review).** The experiment and its evidence stay where they were made: the
hook binary `f75fe080989e4624` and its three admitted-both races (`credit-simul-t10e`,
`credit-simul-t11.5c`, `credit-hog-t12d`, `credit-device5.log`, `credit-device6.log`), the
corrected binary `c3ef6a08dc8aac29` and its one-front race (`credit-simul-t10g`,
`credit-device7.log`), the container logs `credit2-ctr.log` and `credit3-ctr.log`, all under the
lane directory, and section 14 above. The ledger-side credit itself is compiled into test builds
only: `HostLedger::materialized`, its state, its reader and the subtraction in `publish` and in
`HostFacts::admit_within` are `cfg(test)`, the three tests keep the arithmetic pinned, and a
production build carries the arithmetic the device qualified, the promise in full and no credit.
The credit returns to production with its first production caller, the growth report below,
behind its own measured gate; a hook placed before the allocation it credits is refused.

**The two-outcome simultaneous test.** The simultaneous case of `two_load_race_small.sh` recorded
the refused front's outcome and cleaned up, so the admitted front's readiness was not measured.
It now records both: when A is refused, B is polled to ready or to its error, and the receipt
carries `simultaneous`, `a_refusal_named_the_promise`, `b_ready_at`, `admitted_front` and
`both_outcomes_verified` (one front ready, the other's refusal naming the ledger's promise). The
lease case `simul-10h` runs it on the rebased binary; its result follows below.

**The two-outcome race on the rebased tip (binary `02fe563511deba81`, lease `ledger-simul-10h`,
`credit-device8.log`, rc 0, 20:01:58Z to 20:03:19Z, case `simul-10h`).** Gates on the scoped tree:
host clippy rc 0 and the `family::mem` tests 233 passed, 0 failed, 2 ignored
(`credit-host-gates-8.log`); container clippy with `native-cuda` rc 0 (20:00:10Z) and release
rc 0 (20:01:39Z), `credit4-ctr.log`. The window opened at 11347 MiB (20:03:00.43Z, three
in-window samples); pid 330272, B's worker, published 2534408192 bytes at 20:03:01.59Z; A was
refused 2.10 s later (20:03:03.68Z, status 503) by the ledger alone, `needs 2534408192 bytes plus
8589934592 bytes for the OS floor and 2534408192 bytes promised to other loading engines.
Available host/cgroup budget: 11474341888 bytes` (10942.79 MiB; bare spare 2750.79 MiB, 333.79 MiB
under the promise against 2417 MiB needed; the available had fallen 404.21 MiB since the gate;
wa). The promise stood 6.56 s and was withdrawn at the load's end with `0 materialized, 0 on
the device`, the production figure. B reached ready at 20:03:09.95Z, 1.81 s after the withdrawal
and 9.52 s after the gate, and its trigger answered 200. The receipt
(`credit-simul-t10h/receipt.json`) reads `simultaneous: true`, `admitted_front: B`,
`a_refusal_named_the_promise: 1`, `both_outcomes_verified: true`, 0 leftover processes. The
simultaneous gate is measured with both outcomes.

**The next increment: allocation accounting over growth (direction).**
- Contracts: progressive state growth is accounted through the ones in the tree. Every host
  admission reads `HostFacts` (the ledger's subtraction is the one authority), every cost
  prediction goes through `ResourceCostEstimator` and `MemoryHeadroomInput`
  (`family/mem/resource_cost.rs`), and no second manager is introduced.
- Lifetime: a commitment outlives the load window while the owner's growth allocations are
  outstanding. The window stays open over the growth, or the load promise is transferred into a
  growth commitment (by transfer, not add and remove); the owner's liveness releases it (the
  stale-file rule of the existing ledger).
- Reports: each growth allocation (`ensure_progressive_kv_capacity`, the features push) reports
  after it has taken its bytes. Only verified materialized bytes are credited; a cancelled or
  failed growth releases its own reservation (ownership survives cancellation); the promise file's
  outstanding figure is the need less the materialized bytes, so each byte is counted once.
- Coordination: progressive KV (Inkling `cpu_forward.rs:1578`) is the first caller; LoopArena
  (planned, `docs/plans/raon1-looped-depth.md`) grows per-pass state under the same window rule;
  the VirtualExpertPool (planned, section 11) reports expert-cache growth as a materialization of
  its admitted need; Honeycomb (`sched/honeycomb_sim.rs`, `family/pooled_sessions.rs`,
  `family/session_park.rs`) keeps pooled and parked session state as retained-session
  commitments outside any load window (S4); hierarchical residency (`ResidencyManager`,
  `server/residency.rs:308`; `TierPlan`, `family/mem/moe_context.rs:453`) moves bytes between
  the host and device figures by transfer.
- Reference implementations: Qwen4 (`family/qwen`) and MiniCPM5 (the sibling lane
  `task/minicpm5-slice1`, tip `4a42cc185b`, not on this main) route every host admission and
  every growth report through these contracts; a family-specific admission is a deviation under
  the rule of 2026-12-01.
- Gates: unit tests for ownership, cancellation and single counting; a device race of a second
  front against a growing first; default-off throughout.
