//! The tier that sits between a family's host prefix store and the disk cache: when to spill
//! (only past a watermark of the store), how a held slot is copied out in chunks between the
//! engine's other work, what a graceful stop writes and how long it may wait, when writes back
//! off, and how a verified read lands in a slot. The family supplies the slot bytes
//! (`SlotBytes`), the layout of an entry (`SlabLayout`) and its own prefix store; the tier owns
//! the queue, the counters and the policy, so every family that wires it behaves the same.

use super::{
    CHUNK_BYTES, Candidate, Capture, KvDisk, OpenReport, Push, Put, ReadStats, Resolved, Run,
    SlabLayout, WriteEvent, WriteJob, WriteSpec, drain_bound, watermark,
};
use crate::{
    EngError,
    family::expert_bank::disk_store::{Dependency, DiskMiss},
    sched::job::{PrefixSource, PrefixTier},
};
use std::{
    rc::Rc,
    sync::atomic::{AtomicBool, Ordering},
    time::{Duration, Instant},
};

/// Prefix for the machine-readable JSON drain summary emitted on stderr at graceful stop.
pub(crate) const DRAIN_OUTCOME_PREFIX: &str = "fifi: drain_outcome ";

/// Bytes the engine thread copies out of a held slot per prefill piece (upper bound).
pub(crate) const PUMP_PREFILL_BYTES: usize = 64 << 20;
/// Bytes copied per decode token (upper bound).
pub(crate) const PUMP_EMIT_BYTES: usize = 4 << 20;
/// Minimum guaranteed bytes copied per decode token so sustained decode always drains backlog
/// without depending on future idle periods.
pub(crate) const PUMP_EMIT_MIN_BYTES: usize = 1 << 20;
/// Bytes copied per idle poll (upper bound).
pub(crate) const PUMP_IDLE_BYTES: usize = 64 << 20;
/// Tri-state override for adaptive phase-aware spill-drain emission budgets (`=0` rolls back to
/// fixed `PUMP_EMIT_BYTES` across all phases; default enabled on qualified paths).
pub(crate) const KV_DISK_ADAPTIVE_PUMP_VAR: &str = "FIFI_KV_DISK_ADAPTIVE_PUMP";

/// Execution phase controlling how aggressively background spill writes may advance.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PumpPhase {
    /// Active token generation: strictly latency-capped to avoid ITL stalls while ensuring
    /// continuous forward persistence progress.
    Decode,
    /// Prompt prefill chunk boundary: high upper bound (`<= 64 MiB`) overlapped with GPU compute,
    /// latency-paced by measured storage throughput and throttled under contention/pressure.
    Prefill,
    /// No active requests: drains backlog up to `64 MiB` per poll while yielding to concurrent
    /// async reads or degraded storage.
    Idle,
}

/// Live storage and host-pressure signals fed into [`adaptive_pump_budget`].
#[derive(Clone, Copy, Debug)]
pub(crate) struct AdaptivePumpInputs {
    /// Calibrated effective NVMe write throughput (bytes/sec) from `ResourceCostEstimator` / F3d.
    pub(crate) write_bps: f64,
    /// Current storage contention or runtime degradation state.
    pub(crate) contention: crate::family::mem::resource_cost::ContentionState,
    /// True when host RAM headroom is tight.
    pub(crate) memory_short: bool,
    /// Tri-state switch (`env_override.unwrap_or(qualified_default)`).
    pub(crate) adaptive_enabled: bool,
}

/// Whether adaptive phase-aware spill draining is enabled. An unset variable keeps the
/// qualified default on; an unrecognized or non-UTF-8 value fails closed to disabled and
/// warns once, so a typo can never silently enable the adaptive pump.
pub(crate) fn adaptive_pump_enabled() -> bool {
    crate::env_switch::rollback_default_on(KV_DISK_ADAPTIVE_PUMP_VAR)
}

/// Computes the byte emission budget for one `DiskTier::pump` call in `phase`, paced by
/// calibrated storage write throughput and dynamically reduced under storage contention or host
/// memory pressure.
pub(crate) fn adaptive_pump_budget(phase: PumpPhase, inputs: AdaptivePumpInputs) -> usize {
    use crate::family::mem::resource_cost::ContentionState;

    if !inputs.adaptive_enabled {
        return PUMP_EMIT_BYTES;
    }
    let write_bps = if inputs.write_bps.is_finite() && inputs.write_bps > 0.0 {
        inputs.write_bps
    } else {
        500.0 * 1024.0 * 1024.0
    };
    let align_down = |bytes: usize, unit: usize| -> usize { (bytes / unit) * unit };
    let fast_nvme = super::CONCURRENT_READ_RATE_FLOOR; // 250 MiB/s healthy NVMe floor
    let med_nvme = 125.0 * 1024.0 * 1024.0;
    let slow_nvme = SLOW_DISK_PERIODIC_FLOOR_BPS; // 50 MiB/s
    match phase {
        PumpPhase::Decode => {
            // Strictly cap active decode pumping at <= 4 MiB/token to avoid ITL stalls while
            // guaranteeing >= 1 MiB/token forward persistence progress on sustained decode.
            let target = if write_bps >= fast_nvme {
                PUMP_EMIT_BYTES
            } else if write_bps >= med_nvme {
                2 << 20
            } else {
                PUMP_EMIT_MIN_BYTES
            };
            let scaled = match inputs.contention {
                ContentionState::Idle => {
                    if inputs.memory_short {
                        (target / 2).max(PUMP_EMIT_MIN_BYTES)
                    } else {
                        target
                    }
                }
                ContentionState::Moderate => (target / 2).max(PUMP_EMIT_MIN_BYTES),
                ContentionState::Contended | ContentionState::Degraded => PUMP_EMIT_MIN_BYTES,
            };
            scaled.clamp(PUMP_EMIT_MIN_BYTES, PUMP_EMIT_BYTES)
        }
        PumpPhase::Prefill => {
            // `DiskTier::pump` performs a non-blocking RAM copy + try_send into WRITER_QUEUE
            // (~3 ms for 64 MiB), overlapping NVMe writes with multi-second prefill chunks.
            // Healthy NVMe (>= 250 MiB/s) uses the full 64 MiB upper bound; slower drives,
            // concurrent reads, degradation, and host memory pressure step down dynamically.
            let step = 4 << 20;
            let target = if write_bps >= fast_nvme {
                PUMP_PREFILL_BYTES
            } else if write_bps >= med_nvme {
                32 << 20
            } else if write_bps >= slow_nvme {
                16 << 20
            } else {
                8 << 20
            };
            let scaled = match inputs.contention {
                ContentionState::Idle => {
                    if inputs.memory_short {
                        align_down(target / 2, step).clamp(PUMP_EMIT_BYTES, 16 << 20)
                    } else {
                        target
                    }
                }
                ContentionState::Moderate => {
                    let cap = if inputs.memory_short {
                        16 << 20
                    } else {
                        32 << 20
                    };
                    align_down(target / 2, step).clamp(PUMP_EMIT_BYTES, cap)
                }
                ContentionState::Contended => {
                    align_down(target / 4, step).clamp(PUMP_EMIT_BYTES, 16 << 20)
                }
                ContentionState::Degraded => {
                    if inputs.memory_short {
                        PUMP_EMIT_BYTES
                    } else {
                        align_down(target / 4, step).clamp(PUMP_EMIT_BYTES, 8 << 20)
                    }
                }
            };
            scaled.clamp(PUMP_EMIT_BYTES, PUMP_PREFILL_BYTES)
        }
        PumpPhase::Idle => {
            // Drain pending backlog rapidly during idle polls (up to 64 MiB on healthy NVMe),
            // yielding dynamically to concurrent async reads, degradation, or memory pressure.
            let step = 4 << 20;
            let target = if write_bps >= fast_nvme {
                PUMP_IDLE_BYTES
            } else if write_bps >= med_nvme {
                32 << 20
            } else if write_bps >= slow_nvme {
                16 << 20
            } else {
                8 << 20
            };
            let scaled = match inputs.contention {
                ContentionState::Idle => {
                    if inputs.memory_short {
                        align_down(target / 2, step).clamp(PUMP_EMIT_BYTES, 32 << 20)
                    } else {
                        target
                    }
                }
                ContentionState::Moderate => {
                    align_down(target / 2, step).clamp(PUMP_EMIT_BYTES, 32 << 20)
                }
                ContentionState::Contended => {
                    align_down(target / 4, step).clamp(PUMP_EMIT_BYTES, 16 << 20)
                }
                ContentionState::Degraded => {
                    if inputs.memory_short {
                        PUMP_EMIT_BYTES
                    } else {
                        align_down(target / 4, step).clamp(PUMP_EMIT_BYTES, 16 << 20)
                    }
                }
            };
            scaled.clamp(PUMP_EMIT_BYTES, PUMP_IDLE_BYTES)
        }
    }
}
/// Saves that may wait behind the copy in progress. Each holds its pinned slot.
const QUEUE_DEPTH: usize = 2;
/// Consecutive failed writes (a full or read-only disk) after which the tier stops writing.
const WRITE_FAILURES_BEFORE_PAUSE: u32 = 3;
/// How long the tier stays away from the disk after those failures.
const WRITE_PAUSE: Duration = Duration::from_secs(600);
/// Rolling window for detecting disk-cache write/eviction thrashing.
const THRASH_WINDOW: Duration = Duration::from_secs(60);
/// Cooldown applied to background (`Watermark`/`Budget`) spills when eviction-storm thrashing fires.
const THRASH_COOLDOWN: Duration = Duration::from_secs(30);
/// Evictions within `THRASH_WINDOW` alongside `> quota / 2` written bytes that trigger cooldown.
const THRASH_EVICTION_THRESHOLD: u64 = 4;
/// Minimum write throughput (50 MiB/s) required to allow background `Periodic` spills; slower or
/// severely throttled drives skip periodic intermediates and persist tips only.
pub(super) const SLOW_DISK_PERIODIC_FLOOR_BPS: f64 = 50.0 * 1024.0 * 1024.0;
pub(super) use super::HEALTHY_DEFAULT_PROBE_FLOOR_BPS;

#[derive(Default)]
struct ThrashGuard {
    /// Rolling `(when, written_bytes, evicted_entries)` samples for background spills.
    events: std::collections::VecDeque<(Instant, u64, u64)>,
    cooldown_until: Option<Instant>,
}

impl ThrashGuard {
    fn prune(&mut self, now: Instant) {
        while let Some(&(at, _, _)) = self.events.front() {
            if now.saturating_duration_since(at) > THRASH_WINDOW {
                self.events.pop_front();
            } else {
                break;
            }
        }
    }

    fn in_cooldown(&mut self, now: Instant) -> bool {
        match self.cooldown_until {
            Some(until) if now < until => true,
            Some(_) => {
                self.cooldown_until = None;
                false
            }
            None => false,
        }
    }

    fn record(&mut self, now: Instant, written_bytes: u64, evicted: u64, quota: u64) -> bool {
        self.prune(now);
        self.events.push_back((now, written_bytes, evicted));
        if quota == 0 || self.cooldown_until.is_some_and(|u| now < u) {
            return false;
        }
        let total_evicted: u64 = self.events.iter().map(|e| e.2).sum();
        let total_written: u64 = self.events.iter().map(|e| e.1).sum();
        if total_evicted >= THRASH_EVICTION_THRESHOLD && total_written > quota / 2 {
            self.cooldown_until = Some(now + THRASH_COOLDOWN);
            return true;
        }
        false
    }
}

/// Why an entry goes to disk. The disk is used only when pinned memory is short.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Reason {
    /// The store passed its watermark: this is one of the entries the next saves push out.
    Watermark,
    /// The store holds more bytes than its budget: this is one of the oldest entries over it.
    Budget,
    /// The engine is stopping and this entry exists only in memory.
    Stop,
}

impl Reason {
    pub(crate) fn name(self) -> &'static str {
        match self {
            Reason::Watermark => "watermark",
            Reason::Budget => "byte budget",
            Reason::Stop => "stop",
        }
    }
}

/// The bytes of a held slot, read without moving them. The pinned buffer is the only production
/// source; a test supplies memory.
pub(crate) trait SlotBytes {
    fn read(&self, at: usize, out: &mut [u8]) -> Result<(), EngError>;
}

/// Host memory held by a family's store is a slot as it is.
impl SlotBytes for Vec<u8> {
    fn read(&self, at: usize, out: &mut [u8]) -> Result<(), EngError> {
        let end = at
            .checked_add(out.len())
            .filter(|end| *end <= self.len())
            .ok_or_else(|| EngError::BadRequest("kv disk: read past the slot".into()))?;
        out.copy_from_slice(&self[at..end]);
        Ok(())
    }
}

/// A pinned entry waiting to be copied to disk, holding its slot.
pub(crate) struct Held {
    pub(crate) reason: Reason,
    pub(crate) slot: Rc<dyn SlotBytes>,
    pub(crate) key: Vec<u32>,
    pub(crate) capture: Capture,
    pub(crate) positions: usize,
    /// The bytes of the entry's objects.
    pub(crate) bytes: u64,
    /// Optional pre-resolved on-disk `PageChunk` dependencies matching `SlabLayout::objects`.
    pub(crate) reused_objects: Vec<Option<Dependency>>,
    /// Optional owning tenant/namespace label captured from [`crate::family::session::PrefixStore`].
    pub(crate) tenant_scope: Option<std::sync::Arc<str>>,
}

/// The copy in progress: which run, and how far into it.
struct Copying {
    job: WriteJob,
    held: Held,
    runs: Vec<Run>,
    at: usize,
    within: usize,
}

impl Copying {
    /// The bytes of the entry not yet handed to the writer.
    fn remaining(&self) -> u64 {
        let rest: usize = self.runs[self.at..].iter().map(|run| run.bytes).sum();
        (rest - self.within) as u64
    }
}

/// What the last disk restore cost, kept until the restore's report is built.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Hit {
    pub(crate) key_len: usize,
    pub(crate) bytes: u64,
    pub(crate) ms: f64,
}

/// Entries and bytes written for one reason.
#[derive(Default, Clone, Copy)]
pub(crate) struct Spilled {
    pub(crate) entries: u64,
    pub(crate) bytes: u64,
}

#[derive(Default)]
pub(crate) struct Counters {
    pub(crate) watermark: Spilled,
    pub(crate) budget: Spilled,
    pub(crate) stop: Spilled,
    /// Spills dropped before they were written: their slot was needed by a save.
    pub(crate) dropped: u64,
    /// Background spills skipped by anti-thrash guardrails (high quota, slow drive, high overlap,
    /// or eviction-storm cooldown).
    pub(crate) throttled: u64,
    pub(crate) saved: u64,
    pub(crate) skipped: u64,
    pub(crate) failed: u64,
    pub(crate) restored: u64,
    pub(crate) missed: u64,
}

/// Structured summary of the most recent graceful-stop durability drain.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct DrainOutcome {
    pub(crate) complete: bool,
    pub(crate) persisted_entries: u64,
    pub(crate) persisted_bytes: u64,
    pub(crate) disk_entries: usize,
    pub(crate) unwritten: usize,
    pub(crate) dropped: usize,
    pub(crate) paused: bool,
    pub(crate) timed_out: bool,
    pub(crate) hurried: bool,
    pub(crate) failed: u64,
    pub(crate) elapsed_ms: u64,
}

pub(crate) struct DiskTier {
    /// What the family says its engine is called in the log lines (`q36 cuda`).
    label: &'static str,
    pub(crate) cache: KvDisk,
    /// Saves waiting for the copy in progress, oldest first, at most `QUEUE_DEPTH`.
    queued: Vec<Held>,
    copying: Option<Copying>,
    /// Jobs whose bytes are all handed to the writer and that have not reported yet.
    finishing: usize,
    /// The reason of every job that has begun and not yet reported.
    inflight: Vec<(u64, Reason)>,
    /// The retained slots of the pinned pool, which set the watermark.
    pub(crate) retained: usize,
    pub(crate) hit: Option<Hit>,
    /// Bounded queue of recent disk hits so concurrent promotions never clobber each other's
    /// telemetry before their matching `restore_report` consumes them.
    recent_hits: Vec<Hit>,
    pub(crate) counters: Counters,
    /// Writes that failed one after another since the last one that worked.
    failures: u32,
    /// While set and in the future, nothing is queued: the disk refused several writes in a row.
    paused_until: Option<Instant>,
    /// Sliding-window anti-thrash guard for background spills.
    thrash: ThrashGuard,
    /// Outcome recorded by the latest graceful-stop drain, if any.
    pub(crate) last_drain_outcome: Option<DrainOutcome>,
}

impl DiskTier {
    pub(crate) fn new(label: &'static str, cache: KvDisk, retained: usize) -> Self {
        Self {
            label,
            cache,
            queued: Vec::new(),
            copying: None,
            finishing: 0,
            inflight: Vec::new(),
            retained,
            hit: None,
            recent_hits: Vec::new(),
            counters: Counters::default(),
            failures: 0,
            paused_until: None,
            thrash: ThrashGuard::default(),
            last_drain_outcome: None,
        }
    }

    pub(crate) fn record_hit(&mut self, hit: Hit) {
        self.hit = Some(hit);
        if self.recent_hits.len() >= 16 {
            self.recent_hits.remove(0);
        }
        self.recent_hits.push(hit);
    }

    pub(crate) fn take_hit(&mut self, covered: usize) -> Option<Hit> {
        if let Some(pos) = self.recent_hits.iter().position(|h| h.key_len == covered) {
            let hit = self.recent_hits.remove(pos);
            if self.hit.is_some_and(|h| h.key_len == covered) {
                self.hit = self.recent_hits.last().copied();
            }
            return Some(hit);
        }
        self.hit.take().filter(|h| h.key_len == covered)
    }

    /// Whether this drive meets the healthy throughput and state thresholds for default-on
    /// disk caching (probe rate >= 100 MiB/s, non-zero quota, not paused, runtime-degraded,
    /// or thrash-throttled).
    pub(crate) fn is_healthy_for_default_enable(&mut self) -> bool {
        let now = Instant::now();
        self.cache.quota_bytes() > 0
            && self.cache.probe_rate() >= HEALTHY_DEFAULT_PROBE_FLOOR_BPS
            && !self.cache.is_runtime_degraded()
            && !self.paused(now)
            && !self.thrash.in_cooldown(now)
    }

    /// True while the anti-thrash eviction guard is currently cooling down background spills.
    pub(crate) fn in_thrash_cooldown(&mut self) -> bool {
        self.thrash.in_cooldown(Instant::now())
    }

    /// Approximate bytes still queued or actively copying out of host snapshots to the writer.
    pub(crate) fn pending_bytes(&self) -> u64 {
        let copying = self.copying.as_ref().map_or(0, Copying::remaining);
        let queued: u64 = self.queued.iter().map(|h| h.bytes).sum();
        copying.saturating_add(queued)
    }

    /// Whether the tier is staying away from the disk at `now`. The pause ends by itself.
    pub(crate) fn paused(&mut self, now: Instant) -> bool {
        let label = self.label;
        match self.paused_until {
            Some(until) if now < until => true,
            Some(_) => {
                self.paused_until = None;
                self.failures = 0;
                if self.cache.probe_rate() >= HEALTHY_DEFAULT_PROBE_FLOOR_BPS {
                    self.cache.set_runtime_degraded(false);
                }
                eprintln!("{label}: kv disk writes resume after the pause");
                false
            }
            None => false,
        }
    }

    /// Records one failed write; invalidates any cached healthy probe and marks runtime storage
    /// degraded immediately, and after `WRITE_FAILURES_BEFORE_PAUSE` in a row drops what waits
    /// and pauses, with one line instead of one per save.
    pub(crate) fn note_failure(&mut self, now: Instant) {
        let label = self.label;
        self.counters.failed += 1;
        self.failures += 1;
        self.cache.invalidate_probe_cache();
        self.cache.set_runtime_degraded(true);
        if self.failures >= WRITE_FAILURES_BEFORE_PAUSE && self.paused_until.is_none() {
            self.paused_until = Some(now + WRITE_PAUSE);
            let waiting = self.queued.drain(..).count();
            self.counters.dropped += waiting as u64;
            eprintln!(
                "{label}: kv disk: {} writes failed in a row; no writes for {} s ({waiting} waiting spills dropped)",
                self.failures,
                WRITE_PAUSE.as_secs()
            );
        }
    }

    /// When no pinned slot is free and spills hold them, drops the spills (counted) so a save or
    /// a restore can take a slot instead of failing or waiting. Returns how many were dropped.
    pub(crate) fn drop_spills_for_slots(&mut self, free_slots: usize, needed_by: &str) -> usize {
        let label = self.label;
        if free_slots > 0 {
            return 0;
        }
        let mut dropped = self.queued.drain(..).count();
        if let Some(copying) = self.copying.take() {
            self.cache.abort(&copying.job);
            self.inflight.retain(|(id, _)| *id != copying.job.id());
            dropped += 1;
        }
        if dropped > 0 {
            self.counters.dropped += dropped as u64;
            eprintln!(
                "{label}: kv disk: {dropped} spills dropped, their pinned slots are needed by {needed_by}"
            );
        }
        dropped
    }

    fn missing_object_runs(shape: &SlabLayout, reused_objects: &[Option<Dependency>]) -> Vec<Run> {
        if reused_objects.is_empty() {
            return shape.flat();
        }
        shape
            .objects
            .iter()
            .enumerate()
            .filter(|(idx, _)| reused_objects[*idx].is_none())
            .flat_map(|(_, runs)| runs.iter().copied())
            .collect()
    }

    /// Copies up to `budget` bytes of pending saves to the writer and logs what finished.
    /// `shape_of` names the objects of an entry of a given number of positions.
    pub(crate) fn pump(
        &mut self,
        shape_of: &dyn Fn(usize) -> Result<SlabLayout, EngError>,
        budget: usize,
    ) {
        // The writer sends a job's report before it releases the job, so an idle cache means
        // every report is already waiting: read the flag first, then the reports.
        let idle = self.cache.is_idle();
        self.poll_write_events();
        if idle && self.copying.is_none() {
            self.finishing = 0;
        }
        let mut left = budget;
        while left > 0 {
            if self.copying.is_none() && !self.start_next_copy(shape_of) {
                return;
            }
            if !self.pump_active_chunk(&mut left) {
                return;
            }
        }
    }

    fn poll_write_events(&mut self) {
        let label = self.label;
        for event in self.cache.poll() {
            self.finishing = self.finishing.saturating_sub(1);
            match event {
                WriteEvent::Done {
                    id,
                    positions,
                    bytes,
                    written_bytes,
                    ms,
                } => {
                    self.counters.saved += 1;
                    self.failures = 0;
                    let why = take_reason(&mut self.inflight, id);
                    let spilled = match why {
                        Reason::Watermark => &mut self.counters.watermark,
                        Reason::Budget => &mut self.counters.budget,
                        Reason::Stop => &mut self.counters.stop,
                    };
                    spilled.entries += 1;
                    spilled.bytes += bytes;
                    if why != Reason::Stop {
                        let quota = self.cache.quota_bytes();
                        if self.thrash.record(Instant::now(), written_bytes, 0, quota) {
                            eprintln!(
                                "{label}: kv disk anti-thrash: pausing background spills for {} s after heavy churn",
                                THRASH_COOLDOWN.as_secs()
                            );
                        }
                    }
                    if written_bytes < bytes && bytes > 0 {
                        let reused_pct = (bytes - written_bytes) * 100 / bytes;
                        eprintln!(
                            "{label}: kv disk saved {positions} positions, {bytes} B ({written_bytes} B written, {reused_pct}% reused, {}), {ms:.1} ms; to disk so far: {}",
                            why.name(),
                            self.counters.summary()
                        );
                    } else {
                        eprintln!(
                            "{label}: kv disk saved {positions} positions, {bytes} B ({}), {ms:.1} ms; to disk so far: {}",
                            why.name(),
                            self.counters.summary()
                        );
                    }
                }
                WriteEvent::Failed { id, reason } => {
                    take_reason(&mut self.inflight, id);
                    self.note_failure(Instant::now());
                    eprintln!("{label}: kv disk save failed: {reason}");
                }
            }
        }
    }

    fn start_next_copy(
        &mut self,
        shape_of: &dyn Fn(usize) -> Result<SlabLayout, EngError>,
    ) -> bool {
        let label = self.label;
        loop {
            if self.queued.is_empty() {
                return false;
            }
            // Tips go before periodic and block entries, each oldest first.
            let next = self
                .queued
                .iter()
                .position(|held| held.capture == Capture::Tip)
                .unwrap_or(0);
            let held = self.queued.remove(next);
            let shape = match shape_of(held.positions) {
                Ok(shape) => shape,
                Err(error) => {
                    self.counters.skipped += 1;
                    eprintln!("{label}: kv disk save skipped: {error:?}");
                    continue;
                }
            };
            let reused_objects = if held.reused_objects.len() == shape.objects.len() {
                held.reused_objects.clone()
            } else {
                Vec::new()
            };
            let runs = Self::missing_object_runs(&shape, &reused_objects);
            let spec = WriteSpec {
                tokens: held.key.clone(),
                capture: held.capture,
                object_bytes: shape.object_bytes(),
                object_roles: shape.roles.clone(),
                reused_objects,
            };
            let evicted_before = self.cache.evicted();
            let job = match self
                .cache
                .begin_write_for_tenant(spec, held.tenant_scope.as_deref())
            {
                Ok(job) => job,
                Err(skip) => {
                    self.counters.skipped += 1;
                    eprintln!(
                        "{label}: kv disk save skipped for {} positions: {skip}",
                        held.positions
                    );
                    continue;
                }
            };
            self.inflight.push((job.id(), held.reason));
            self.record_evictions(held.reason, held.positions, evicted_before);
            if runs.is_empty() {
                self.finishing += 1;
                return false;
            }
            self.copying = Some(Copying {
                job,
                runs,
                held,
                at: 0,
                within: 0,
            });
            return true;
        }
    }

    fn record_evictions(&mut self, reason: Reason, positions: usize, evicted_before: u64) {
        let evicted = self.cache.evicted() - evicted_before;
        if evicted == 0 {
            return;
        }
        let label = self.label;
        if reason != Reason::Stop {
            let quota = self.cache.quota_bytes();
            if self.thrash.record(Instant::now(), 0, evicted, quota) {
                eprintln!(
                    "{label}: kv disk anti-thrash: pausing background spills for {} s after eviction storm",
                    THRASH_COOLDOWN.as_secs()
                );
            }
        }
        eprintln!(
            "{label}: kv disk quota: {evicted} least recently used entries removed to make room for {positions} positions"
        );
    }

    fn pump_active_chunk(&mut self, left: &mut usize) -> bool {
        let label = self.label;
        let Some(copying) = self.copying.as_mut() else {
            return false;
        };
        match copy_chunk(&self.cache, copying, (*left).min(CHUNK_BYTES)) {
            Ok((chunk, sent, done)) => {
                match self.cache.push_chunk(&copying.job, chunk, sent) {
                    Push::Sent => *left = left.saturating_sub(sent.max(1)),
                    Push::Full(back) => {
                        // Put the cursor back and return the pooled buffer for reuse.
                        self.cache.return_write_chunk(&copying.job, back);
                        rewind(copying, sent);
                        return false;
                    }
                    Push::Dead => {
                        self.note_failure(Instant::now());
                        eprintln!("{label}: kv disk save failed: the writer stopped");
                        self.copying = None;
                        return false;
                    }
                }
                if done {
                    self.copying = None;
                    self.finishing += 1;
                }
            }
            Err(error) => {
                self.cache.abort(&copying.job);
                self.inflight.retain(|(id, _)| *id != copying.job.id());
                self.counters.failed += 1;
                eprintln!("{label}: kv disk save failed: {error:?}");
                self.copying = None;
            }
        }
        true
    }

    /// The disk half of a graceful stop: `tips` are the entries only in memory, newest first.
    /// Waiting spills that are tips stay (behind them), anything else is dropped. Pumps the
    /// writer until it is done, the bound from `bound_of(remaining bytes, recent write rate)` passes
    /// or `hurry` is set.
    pub(crate) fn drain(
        &mut self,
        mut tips: Vec<Held>,
        left_in_memory: usize,
        shape_of: &dyn Fn(usize) -> Result<SlabLayout, EngError>,
        hurry: &AtomicBool,
        bound_of: &dyn Fn(u64, Option<f64>) -> Duration,
    ) {
        let label = self.label;
        if self.paused(Instant::now()) {
            let unwritten = tips.len() + self.queued.len() + usize::from(self.copying.is_some());
            eprintln!(
                "{label}: kv disk stop: writes are paused after repeated failures; {} unsaved entries stay in memory only",
                tips.len() + self.queued.len()
            );
            self.emit_drain_outcome(false, unwritten, 0, true, false, false, 0);
            return;
        }
        tips.retain(|held| !self.has_scoped(&held.key, held.tenant_scope.as_deref()));
        let mut dropped = 0usize;
        // A waiting spill that is a tip stays (behind the new ones); anything else goes.
        for held in std::mem::take(&mut self.queued) {
            if held.capture == Capture::Tip {
                tips.push(Held {
                    reason: Reason::Stop,
                    ..held
                });
            } else {
                dropped += 1;
            }
        }
        if self
            .copying
            .as_ref()
            .is_some_and(|copying| copying.held.capture != Capture::Tip)
            && let Some(copying) = self.copying.take()
        {
            self.cache.abort(&copying.job);
            self.inflight.retain(|(id, _)| *id != copying.job.id());
            dropped += 1;
        }
        self.queued = tips;
        self.drain_loop(shape_of, hurry, bound_of, dropped, left_in_memory);
    }

    /// Flushes every queued and in-flight spill (both tip and periodic/block checkpoints) within
    /// `bound_of` on graceful shutdown. Used by single-session `StepDiskTier` executors whose
    /// deepest lattice-aligned checkpoint may carry `Capture::Periodic`.
    pub(crate) fn drain_pending_spills(
        &mut self,
        shape_of: &dyn Fn(usize) -> Result<SlabLayout, EngError>,
        hurry: &AtomicBool,
        bound_of: &dyn Fn(u64, Option<f64>) -> Duration,
    ) {
        let label = self.label;
        if self.paused(Instant::now()) {
            let unwritten = self.queued.len() + usize::from(self.copying.is_some());
            eprintln!(
                "{label}: kv disk stop: writes are paused after repeated failures; {} unsaved entries stay in memory only",
                unwritten
            );
            self.emit_drain_outcome(false, unwritten, 0, true, false, false, 0);
            return;
        }
        for held in &mut self.queued {
            held.reason = Reason::Stop;
        }
        self.drain_loop(shape_of, hurry, bound_of, 0, 0);
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_drain_outcome(
        &mut self,
        complete: bool,
        unwritten: usize,
        dropped_on_stop: usize,
        paused: bool,
        timed_out: bool,
        hurried: bool,
        elapsed_ms: u64,
    ) {
        let persisted_entries = self.counters.watermark.entries
            + self.counters.budget.entries
            + self.counters.stop.entries;
        let persisted_bytes =
            self.counters.watermark.bytes + self.counters.budget.bytes + self.counters.stop.bytes;
        let disk_entries = self.cache.entry_count();
        self.last_drain_outcome = Some(DrainOutcome {
            complete,
            persisted_entries,
            persisted_bytes,
            disk_entries,
            unwritten,
            dropped: dropped_on_stop,
            paused,
            timed_out,
            hurried,
            failed: self.counters.failed,
            elapsed_ms,
        });
        eprintln!(
            "{DRAIN_OUTCOME_PREFIX}{}",
            serde_json::json!({
                "label": self.label,
                "complete": complete,
                "persisted_entries": persisted_entries,
                "persisted_bytes": persisted_bytes,
                "disk_entries": disk_entries,
                "unwritten": unwritten,
                "dropped": dropped_on_stop,
                "paused": paused,
                "timed_out": timed_out,
                "hurried": hurried,
                "failed": self.counters.failed,
                "elapsed_ms": elapsed_ms,
            })
        );
    }

    fn drain_loop(
        &mut self,
        shape_of: &dyn Fn(usize) -> Result<SlabLayout, EngError>,
        hurry: &AtomicBool,
        bound_of: &dyn Fn(u64, Option<f64>) -> Duration,
        dropped: usize,
        left_in_memory: usize,
    ) {
        let label = self.label;
        if !self.pending() {
            eprintln!(
                "{label}: kv disk stop: no tip exists only in memory; to disk: {}",
                self.counters.summary()
            );
            self.emit_drain_outcome(true, 0, dropped, false, false, false, 0);
            return;
        }
        let remaining: u64 = self.queued.iter().map(|held| held.bytes).sum::<u64>()
            + self.copying.as_ref().map_or(0, Copying::remaining);
        let (rate, source) = self.cache.write_rate();
        let bound = bound_of(remaining, Some(rate));
        let count = self.queued.len() + usize::from(self.copying.is_some());
        eprintln!(
            "{label}: kv disk stop: {count} tips only in memory ({remaining} B to move), {dropped} waiting spills dropped, {left_in_memory} other entries stay in memory only; waiting at most {:.0} s at {:.1} MB/s, {}{}; a second stop signal ends the wait",
            bound.as_secs_f64(),
            rate / 1e6,
            source.describe(),
            stop_timeout_note(bound)
        );
        let failed_before = self.counters.failed;
        let skipped_before = self.counters.skipped;
        let dropped_before = self.counters.dropped;
        let began = Instant::now();
        let mut hurried = false;
        while self.pending() && began.elapsed() < bound {
            if hurry.load(Ordering::SeqCst) {
                hurried = true;
                break;
            }
            self.pump(shape_of, PUMP_IDLE_BYTES);
            std::thread::sleep(Duration::from_millis(2));
        }
        let failed_during = self.counters.failed.saturating_sub(failed_before);
        let skipped_during = self.counters.skipped.saturating_sub(skipped_before);
        let dropped_during = self.counters.dropped.saturating_sub(dropped_before);
        let failed_unwritten =
            usize::try_from(failed_during + skipped_during + dropped_during).unwrap_or(usize::MAX);
        let paused = self.paused_until.is_some();
        let elapsed_ms = u64::try_from(began.elapsed().as_millis()).unwrap_or(u64::MAX);
        if self.pending() {
            let aborted_copying = if let Some(copying) = self.copying.take() {
                self.cache.abort(&copying.job);
                true
            } else {
                false
            };
            let unwritten = self
                .queued
                .len()
                .saturating_add(self.finishing)
                .saturating_add(usize::from(aborted_copying))
                .saturating_add(failed_unwritten);
            eprintln!(
                "{label}: kv disk stop: gave up after {:.1} s ({}) with {} saves unwritten; to disk: {}",
                began.elapsed().as_secs_f64(),
                if hurried {
                    "second stop signal"
                } else {
                    "the bound passed"
                },
                unwritten,
                self.counters.summary()
            );
            self.emit_drain_outcome(
                false, unwritten, dropped, paused, !hurried, hurried, elapsed_ms,
            );
        } else if failed_unwritten > 0 || paused {
            eprintln!(
                "{label}: kv disk stop: drain incomplete after {:.1} s ({failed_unwritten} saves not persisted); to disk: {}",
                began.elapsed().as_secs_f64(),
                self.counters.summary()
            );
            self.emit_drain_outcome(
                false,
                failed_unwritten,
                dropped,
                paused,
                false,
                false,
                elapsed_ms,
            );
        } else {
            eprintln!(
                "{label}: kv disk stop: tips written in {:.1} s; to disk: {}",
                began.elapsed().as_secs_f64(),
                self.counters.summary()
            );
            self.emit_drain_outcome(true, 0, dropped, false, false, false, elapsed_ms);
        }
    }

    /// Reads `candidate` from disk, handing every verified byte to `place` (slab offset, bytes).
    /// A miss is logged and counted. The error says whether the entry was damaged or gone and
    /// has been removed, so another lookup may name a shorter stored prefix; any other miss
    /// leaves the prompt to a cold prefill.
    pub(crate) fn read_into(
        &mut self,
        candidate: &Candidate,
        prompt: &[u32],
        shape: &SlabLayout,
        place: &mut Put<'_>,
    ) -> Result<ReadStats, bool> {
        let read = self.cache.read(
            candidate,
            prompt,
            &shape.object_bytes(),
            &mut |object, offset, bytes| {
                shape
                    .scatter(object, offset, bytes, place)
                    .map_err(|error| DiskMiss::Refused(format!("{error:?}")))
            },
        );
        self.finish_read_miss(candidate, read)
    }

    /// Reads `candidate` directly into `target` in parallel, bypassing intermediate chunk copies.
    pub(crate) fn read_into_slice(
        &mut self,
        candidate: &Candidate,
        prompt: &[u32],
        shape: &SlabLayout,
        target: &mut [u8],
    ) -> Result<ReadStats, bool> {
        let read = self.cache.read_into_slice(candidate, prompt, shape, target);
        self.finish_read_miss(candidate, read)
    }

    /// Reads `candidate` directly into disjoint `(slab_offset, &mut [u8])` destination slices
    /// in parallel, preserving full integrity verification before returning `Ok`.
    pub(crate) fn read_into_targets(
        &mut self,
        candidate: &Candidate,
        prompt: &[u32],
        shape: &SlabLayout,
        targets: &mut [super::SlabTarget<'_>],
    ) -> Result<ReadStats, bool> {
        let read = self
            .cache
            .read_into_targets(candidate, prompt, shape, targets);
        self.finish_read_miss(candidate, read)
    }

    fn finish_read_miss(
        &mut self,
        candidate: &Candidate,
        read: Result<ReadStats, DiskMiss>,
    ) -> Result<ReadStats, bool> {
        let label = self.label;
        read.map_err(|miss| {
            self.counters.missed += 1;
            let removed = matches!(miss, DiskMiss::Corrupt(_) | DiskMiss::Absent);
            eprintln!(
                "{label}: kv disk miss for {} tokens ({miss}){}",
                candidate.key_len,
                if removed {
                    "; the entry is removed"
                } else {
                    "; the prompt is prefilled"
                }
            );
            removed
        })
    }

    pub(crate) fn pending(&self) -> bool {
        !self.queued.is_empty() || self.copying.is_some() || self.finishing > 0
    }

    fn is_queued_or_copying_scoped(&self, key: &[u32], tenant_scope: Option<&str>) -> bool {
        self.queued
            .iter()
            .any(|held| held.key == key && held.tenant_scope.as_deref() == tenant_scope)
            || self.copying.as_ref().is_some_and(|c| {
                c.held.key == key && c.held.tenant_scope.as_deref() == tenant_scope
            })
    }

    /// Whether `key` is already on disk, waiting for the writer or being copied.
    pub(crate) fn has(&self, key: &[u32]) -> bool {
        self.has_scoped(key, None)
    }

    pub(crate) fn has_scoped(&self, key: &[u32], tenant_scope: Option<&str>) -> bool {
        self.is_queued_or_copying_scoped(key, tenant_scope)
            || self.cache.has_exact_in_scope(key, tenant_scope)
    }

    /// Whether `key` under `tenant_scope` is durably committed in the on-disk catalog (not
    /// merely queued or actively copying in RAM).
    pub(crate) fn is_durably_published_in_scope(
        &self,
        key: &[u32],
        tenant_scope: Option<&str>,
    ) -> bool {
        !self.is_queued_or_copying_scoped(key, tenant_scope)
            && self.cache.has_exact_in_scope(key, tenant_scope)
    }

    /// Evaluates and records anti-thrash admission rules for background (`Watermark`/`Budget`)
    /// spills before preparing host copies. Graceful-stop (`Reason::Stop`) tip writes are never
    /// throttled here.
    pub(crate) fn would_throttle_spill(
        &mut self,
        key: &[u32],
        tenant_scope: Option<&str>,
        capture: Capture,
        reason: Reason,
    ) -> bool {
        self.record_spill_throttle(key, tenant_scope, capture, reason, Instant::now())
    }

    fn record_spill_throttle(
        &mut self,
        key: &[u32],
        tenant_scope: Option<&str>,
        capture: Capture,
        reason: Reason,
        now: Instant,
    ) -> bool {
        if self.paused(now) {
            self.counters.skipped += 1;
            return true;
        }
        if self.should_throttle_background_spill_fields(key, tenant_scope, capture, reason, now) {
            self.counters.throttled += 1;
            return true;
        }
        false
    }

    fn longest_covered_prefix_len_in_scope(
        &self,
        key: &[u32],
        tenant_scope: Option<&str>,
        include_queued: bool,
    ) -> usize {
        let mut best = self
            .cache
            .longest_stored_prefix_len_in_scope(key, tenant_scope);
        let consider = |held: &Held, best: &mut usize| {
            if held.tenant_scope.as_deref() == tenant_scope
                && held.key.len() <= key.len()
                && key.starts_with(&held.key)
            {
                *best = (*best).max(held.key.len());
            }
        };
        if let Some(copying) = self.copying.as_ref() {
            consider(&copying.held, &mut best);
        }
        if include_queued {
            for held in &self.queued {
                consider(held, &mut best);
            }
        }
        best
    }

    fn should_throttle_background_spill_fields(
        &mut self,
        key: &[u32],
        tenant_scope: Option<&str>,
        capture: Capture,
        reason: Reason,
        now: Instant,
    ) -> bool {
        if reason == Reason::Stop {
            return false;
        }
        // 1. Eviction-storm cooldown brake.
        if self.thrash.in_cooldown(now) {
            return true;
        }
        if capture != Capture::Tip {
            // 2. Tip-first filter when disk quota is >= 75% utilized: never evict hot tips for
            //    short-lived periodic intermediates.
            let quota = self.cache.quota_bytes();
            let used = self.cache.used_bytes();
            if quota > 0 && used.saturating_mul(4) >= quota.saturating_mul(3) {
                return true;
            }
            // 3. Slow/nearly-full drive filter: skip periodic spills below 50 MiB/s write rate.
            if self.cache.write_rate().0 < SLOW_DISK_PERIODIC_FLOOR_BPS {
                return true;
            }
            // 4. >= 90% prefix overlap deduplication: skip redundant periodic writes when an
            //    already-persisted, copying, or queued prefix covers at least 90% of `key`.
            let covered = self.longest_covered_prefix_len_in_scope(key, tenant_scope, true);
            if covered > 0 && covered.saturating_mul(10) >= key.len().saturating_mul(9) {
                return true;
            }
        } else {
            // 5. Multi-turn tiny-delta Tip deduplication on background spills (`Watermark`/`Budget`):
            //    skip spilling a ~500 MiB Tip mid-conversation when an already-persisted or
            //    actively-copying prefix covers >= 95% of tokens and leaves fewer than 512
            //    uncovered tokens. Queued Tips stay excluded so a longer Tip still replaces a
            //    shorter waiting Tip. Graceful stop (`Reason::Stop`) is never throttled.
            let covered = self.longest_covered_prefix_len_in_scope(key, tenant_scope, false);
            let delta = key.len().saturating_sub(covered);
            if covered > 0
                && delta < 512
                && covered.saturating_mul(20) >= key.len().saturating_mul(19)
            {
                return true;
            }
        }
        false
    }

    /// Adds a spill behind the copy in progress, returning `true` when queued. A waiting tip that
    /// the new tip extends is dead; a full queue drops its least valuable entry (a periodic one
    /// before a tip, oldest first), or the offer itself when it is a periodic entry and every
    /// waiter is a tip.
    pub(crate) fn enqueue(&mut self, offer: Held) -> bool {
        if self.has_scoped(&offer.key, offer.tenant_scope.as_deref()) {
            return false;
        }
        if self.record_spill_throttle(
            &offer.key,
            offer.tenant_scope.as_deref(),
            offer.capture,
            offer.reason,
            Instant::now(),
        ) {
            return false;
        }
        if offer.capture == Capture::Tip {
            let before = self.queued.len();
            self.queued.retain(|held| {
                !(held.capture == Capture::Tip
                    && held.tenant_scope == offer.tenant_scope
                    && held.key.len() < offer.key.len()
                    && offer.key.starts_with(&held.key))
            });
            self.counters.skipped += (before - self.queued.len()) as u64;
        }
        if self.queued.len() >= QUEUE_DEPTH {
            let victim = self
                .queued
                .iter()
                .position(|held| held.capture == Capture::Periodic)
                .or_else(|| (offer.capture == Capture::Tip).then_some(0));
            let Some(at) = victim else {
                self.counters.dropped += 1;
                return false;
            };
            self.queued.remove(at);
            self.counters.dropped += 1;
        }
        self.queued.push(offer);
        true
    }
}

/// One entry of a family's host prefix store, as the tier's picking rules see it.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Stored<'a> {
    pub(crate) key: &'a [u32],
    pub(crate) tip: bool,
    pub(crate) tenant_scope: Option<&'a str>,
}

/// Zero-copy counterpart of [`Stored`] borrowing `Arc<[u32]>` keys directly from `PrefixStore`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct SharedStored<'a> {
    pub(crate) key: &'a std::sync::Arc<[u32]>,
    pub(crate) tip: bool,
    pub(crate) tenant_scope: Option<&'a str>,
}

/// Flags every tip in `0..len` eclipsed by a strictly longer tip of the same tenant/namespace
/// in one `O(nodes)` post-order pass per scope instead of an `O(N^2 * L)` prefix scan.
fn dead_tip_flags_with<'a>(
    len: usize,
    tip_at: impl Fn(usize) -> bool,
    scope_at: impl Fn(usize) -> Option<&'a str>,
    arc_key_at: impl Fn(usize) -> std::sync::Arc<[u32]>,
) -> Vec<bool> {
    let mut dead = vec![false; len];
    if (0..len).filter(|&i| tip_at(i)).count() <= 1 {
        return dead;
    }
    let mut tries: std::collections::HashMap<
        Option<&'a str>,
        crate::family::prefix_index::TokenPrefixIndex<usize>,
    > = std::collections::HashMap::new();
    for idx in 0..len {
        if tip_at(idx) {
            let scope = scope_at(idx).filter(|s| !s.is_empty());
            tries.entry(scope).or_default().insert(arc_key_at(idx), idx);
        }
    }
    for trie in tries.values() {
        trie.for_each_branch_rank(|&idx, rank| {
            if rank > 0 {
                dead[idx] = true;
            }
        });
    }
    dead
}

/// Which stored entries to offer the disk now, as indexes into `entries` (least recently used
/// first): the `want` oldest, less the dead tips. `entries` are in use order, oldest first.
pub(crate) fn spill_picks(entries: &[Stored<'_>], want: usize) -> Vec<usize> {
    let limit = want.min(entries.len());
    if limit == 0 {
        return Vec::new();
    }
    if !entries[..limit].iter().any(|entry| entry.tip) {
        return (0..limit).collect();
    }
    let dead = dead_tip_flags_with(
        entries.len(),
        |i| entries[i].tip,
        |i| entries[i].tenant_scope,
        |i| std::sync::Arc::from(entries[i].key),
    );
    (0..limit).filter(|&at| !dead[at]).collect()
}

/// Zero-copy [`spill_picks`] over [`SharedStored`] entries backed by `Arc<[u32]>` keys.
pub(crate) fn spill_picks_shared(entries: &[SharedStored<'_>], want: usize) -> Vec<usize> {
    let limit = want.min(entries.len());
    if limit == 0 {
        return Vec::new();
    }
    if !entries[..limit].iter().any(|entry| entry.tip) {
        return (0..limit).collect();
    }
    let dead = dead_tip_flags_with(
        entries.len(),
        |i| entries[i].tip,
        |i| entries[i].tenant_scope,
        |i| std::sync::Arc::clone(entries[i].key),
    );
    (0..limit).filter(|&at| !dead[at]).collect()
}

/// Which stored entries a graceful stop writes: the live tips, newest first. What is not a tip is
/// left out; a tip that a longer tip extends is dead.
pub(crate) fn stop_picks(entries: &[Stored<'_>]) -> Vec<usize> {
    let dead = dead_tip_flags_with(
        entries.len(),
        |i| entries[i].tip,
        |i| entries[i].tenant_scope,
        |i| std::sync::Arc::from(entries[i].key),
    );
    entries
        .iter()
        .enumerate()
        .rev()
        .filter(|&(at, entry)| entry.tip && !dead[at])
        .map(|(at, _)| at)
        .collect()
}

/// Zero-copy [`stop_picks`] over [`SharedStored`] entries backed by `Arc<[u32]>` keys.
pub(crate) fn stop_picks_shared(entries: &[SharedStored<'_>]) -> Vec<usize> {
    let dead = dead_tip_flags_with(
        entries.len(),
        |i| entries[i].tip,
        |i| entries[i].tenant_scope,
        |i| std::sync::Arc::clone(entries[i].key),
    );
    entries
        .iter()
        .enumerate()
        .rev()
        .filter(|&(at, entry)| entry.tip && !dead[at])
        .map(|(at, _)| at)
        .collect()
}

/// Whether the host's memory is short: `available`, the host memory a stored entry may still
/// take as the family reads it (`HostFamily::host_available`: the room a save of an entry is
/// admitted against, bounded by a budget of the family's own where it keeps one), is under
/// `reserve` (the headroom the start plan keeps) plus one more entry.
/// A host whose memory cannot be read counts as short, so no entry is lost for lack of a look.
pub(crate) fn host_memory_is_short(available: Option<u64>, reserve: u64, entry_bytes: u64) -> bool {
    available.is_none_or(|available| available < reserve.saturating_add(entry_bytes))
}

/// Runs `once` up to `attempts` times, again only while it reports that the entry it tried was
/// damaged and removed, so a damaged tip falls back to the next stored prefix and not to a cold
/// prefill. Returns how many lookups ran.
pub(crate) fn retry_while_removed(attempts: usize, mut once: impl FnMut() -> bool) -> usize {
    let mut ran = 0;
    while ran < attempts {
        ran += 1;
        if !once() {
            break;
        }
    }
    ran
}

/// The first line of a started tier: where it lives, how much it may hold, what it found, what it
/// keeps (the conversations' exact tokens), how to turn it off, and how long a stop may wait.
pub(crate) fn start_line(
    label: &str,
    resolved: &Resolved,
    origin: &str,
    report: &OpenReport,
    retained: usize,
) -> String {
    let legacy_note = if report.legacy > 0 {
        format!("{} legacy migratable, ", report.legacy)
    } else {
        String::new()
    };
    format!(
        "{label}: kv disk tier on ({origin}), dir {dir}, quota {quota} B, {} entries of this load found ({legacy_note}{} of other loads, {} removed, {} stray objects removed, {} evicted to fit the quota), {} B used; written only when the host's memory is short (a store of {retained} entries, from {} of them) and at a graceful stop, which may wait up to {} s for unsaved prefixes (a second stop signal ends the wait); conversations (their exact token lists and model state) persist on disk at {dir} up to {quota} B; turn it off with kv_cache.enabled false or FIFI_KV_CACHE=0; purge with --purge-kv-cache",
        report.entries,
        report.foreign,
        report.dropped,
        report.orphans,
        report.evicted,
        report.used_bytes,
        watermark(retained),
        drain_bound(u64::MAX, None).as_secs(),
        dir = resolved.dir.display(),
        quota = resolved.quota_bytes,
    )
}

/// The tier facts of a restore that covered `covered` tokens, for the request log: the lifetime
/// totals of the disk tier (written, dropped, missed, failed), and the source of the restore. `source` is the memory tier that
/// served it (`None` when the family does not say, which reads as `fallback`); a restore that
/// promoted a disk entry names the disk and what the read cost.
pub(crate) fn restore_report(
    disk: Option<&mut DiskTier>,
    covered: usize,
    source: Option<PrefixSource>,
    fallback: PrefixSource,
) -> PrefixTier {
    let mut tier = PrefixTier::default();
    let mut hit = None;
    if let Some(disk) = disk {
        let counters = &disk.counters;
        tier.disk_written_entries = u32::try_from(
            counters.watermark.entries + counters.budget.entries + counters.stop.entries,
        )
        .unwrap_or(u32::MAX);
        tier.disk_written_bytes =
            counters.watermark.bytes + counters.budget.bytes + counters.stop.bytes;
        tier.disk_dropped = u32::try_from(counters.dropped).unwrap_or(u32::MAX);
        tier.disk_missed = u32::try_from(counters.missed).unwrap_or(u32::MAX);
        tier.disk_failed = u32::try_from(counters.failed).unwrap_or(u32::MAX);
        hit = if covered > 0 {
            disk.take_hit(covered)
        } else {
            None
        };
    }
    if covered == 0 {
        return tier;
    }
    if let Some(hit) = hit.filter(|hit| hit.key_len == covered) {
        tier.source = PrefixSource::Disk;
        tier.disk_bytes = hit.bytes;
        tier.disk_ms = hit.ms.round().min(f64::from(u32::MAX)) as u32;
        return tier;
    }
    tier.source = source.unwrap_or(fallback);
    tier
}

/// What a stop that waits `bound` runs into: the shortest stop timeouts of the usual service
/// managers, whose kill would come first and leave the newest tip unwritten.
pub(crate) fn stop_timeout_note(bound: Duration) -> String {
    if bound > Duration::from_secs(90) {
        "; longer than systemd's default 90 s and Docker's default 10 s stop timeouts, which would end the process first".to_owned()
    } else if bound > Duration::from_secs(10) {
        "; longer than Docker's default 10 s stop timeout, which would end the process first"
            .to_owned()
    } else {
        String::new()
    }
}

/// The reason a finished job was started for. A job whose record was dropped while it ran (a
/// stop cancelled it) reads as the watermark, and the first such write says so.
fn take_reason(inflight: &mut Vec<(u64, Reason)>, id: u64) -> Reason {
    static NOTED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    match inflight.iter().position(|(job, _)| *job == id) {
        Some(at) => inflight.remove(at).1,
        None => {
            if !NOTED.swap(true, std::sync::atomic::Ordering::Relaxed) {
                eprintln!(
                    "kv disk: a finished write has no recorded reason (it was cancelled while it ran); it counts as the watermark"
                );
            }
            Reason::Watermark
        }
    }
}

impl Counters {
    /// The totals by reason, for a log line.
    pub(crate) fn summary(&self) -> String {
        format!(
            "{} entries {} B at the watermark, {} entries {} B over the byte budget, {} entries {} B at a stop, {} dropped",
            self.watermark.entries,
            self.watermark.bytes,
            self.budget.entries,
            self.budget.bytes,
            self.stop.entries,
            self.stop.bytes,
            self.dropped
        )
    }
}

/// Reads the next chunk of at most `max` bytes from the held slot into a namespace-scoped
/// recycled `CHUNK_BYTES` buffer when available. Returns `(buffer, valid_len, done)`.
fn copy_chunk(
    cache: &KvDisk,
    copying: &mut Copying,
    max: usize,
) -> Result<(Vec<u8>, usize, bool), EngError> {
    let mut chunk_len = 0usize;
    let mut at = copying.at;
    let mut within = copying.within;
    while chunk_len < max && at < copying.runs.len() {
        let run = copying.runs[at];
        let take = (run.bytes - within).min(max - chunk_len);
        chunk_len += take;
        within += take;
        if within == run.bytes {
            at += 1;
            within = 0;
        }
    }
    let mut out = cache.take_write_chunk(&copying.job, chunk_len)?;
    let mut from = 0usize;
    let slot = &copying.held.slot;
    while from < chunk_len {
        let run = copying.runs[copying.at];
        let take = (run.bytes - copying.within).min(chunk_len - from);
        slot.read(run.slab + copying.within, &mut out[from..from + take])?;
        from += take;
        copying.within += take;
        if copying.within == run.bytes {
            copying.at += 1;
            copying.within = 0;
        }
    }
    while copying.at < copying.runs.len() && copying.within == copying.runs[copying.at].bytes {
        copying.at += 1;
        copying.within = 0;
    }
    Ok((out, chunk_len, copying.at == copying.runs.len()))
}

/// Moves the cursor back by `bytes`, undoing a chunk the writer did not take.
fn rewind(copying: &mut Copying, mut bytes: usize) {
    while bytes > 0 {
        if copying.within == 0 {
            if copying.at == 0 {
                return;
            }
            copying.at -= 1;
            copying.within = copying.runs[copying.at].bytes;
        }
        let back = copying.within.min(bytes);
        copying.within -= back;
        bytes -= back;
    }
}

#[cfg(test)]
#[path = "tier_tests.rs"]
mod tests;
