//! Shared three-phase layer-ahead KV block prefetch contract for sparse and dormant decode.
//!
//! Connects block selectors (`indexer.rs`, `block_sketch.rs`) and residency tracking
//! ([`DormantBlockTracker`]) to asynchronous tier storage via a fixed-size pre-allocated slot
//! ring. Keeping the slot ring fixed-length avoids per-step slot-ring allocations and matches
//! graph-captured slot addressing. Per-layer plan `Vec` and `BTreeSet` scratch buffers stay
//! host-side until decode-loop wiring binds pre-allocated scratch tables.
//!
//! Completion is exact. A late asynchronous transfer causes `complete_and_bind` to wait
//! rather than drop a selected block. Predictive producers report uncovered missing blocks in
//! `exact_fallback_misses` so callers fetch them without altering attention semantics.

#![cfg_attr(
    not(any(test, feature = "native-cuda")),
    allow(
        dead_code,
        reason = "shared layer-ahead KV prefetch contract is wired under native-cuda"
    )
)]

use std::collections::BTreeSet;
#[cfg(unix)]
use std::collections::HashMap;
#[cfg(unix)]
use std::sync::{Arc, mpsc};
#[cfg(unix)]
use std::thread::JoinHandle;

use crate::EngError;
use crate::env_switch::{parse_auto_or_bool, parse_auto_or_bool_env};
#[cfg(unix)]
use crate::family::kv_disk::SharedDiskBudget;
#[cfg(unix)]
use crate::family::session_park::SlabBatchMetrics;
use crate::family::step::dormant_stage::ChunkId;
#[cfg(unix)]
use crate::family::step::dormant_stage::{
    NvmeBatchReadPlan, NvmeSpillReadHandle, PrefetchedBlocksMap,
};
use crate::sched::dormant_recall::{BlockResidency, DormantBlockTracker};

/// Opt-in environment variable for layer-ahead KV block prefetch during decode.
pub(crate) const KV_LAYER_AHEAD_PREFETCH_VAR: &str = "FIFI_KV_LAYER_AHEAD_PREFETCH";

fn rule(detail: impl Into<String>) -> EngError {
    EngError::BadRequest(format!("kv_prefetch: {}", detail.into()))
}

/// Parses an explicit `FIFI_KV_LAYER_AHEAD_PREFETCH` value (default off).
#[cfg_attr(
    not(test),
    allow(dead_code, reason = "unit-tested parser companion for env helper")
)]
pub(crate) fn parse_layer_ahead_prefetch_value(raw: Option<&str>) -> Result<bool, EngError> {
    parse_auto_or_bool(KV_LAYER_AHEAD_PREFETCH_VAR, raw)
        .map(|opt| opt.unwrap_or(false))
        .map_err(EngError::BadRequest)
}

/// Reads `FIFI_KV_LAYER_AHEAD_PREFETCH` from the process environment (default off).
#[cfg_attr(
    not(feature = "native-cuda"),
    allow(
        dead_code,
        reason = "called by native-cuda dormant_exec; retained for future backends"
    )
)]
pub(crate) fn parse_layer_ahead_prefetch_env() -> Result<bool, EngError> {
    parse_auto_or_bool_env(KV_LAYER_AHEAD_PREFETCH_VAR)
        .map(|opt| opt.unwrap_or(false))
        .map_err(EngError::BadRequest)
}

/// Producer mode supplying ahead-of-time block selections for a target layer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PrefetchProducerMode {
    /// Exact lookahead indexer running on an earlier layer (for example `lead_layers = 2`).
    #[cfg_attr(
        not(test),
        allow(dead_code, reason = "contract variant queued for #544 lookahead")
    )]
    NativeLookahead { lead_layers: usize },
    /// Opt-in one-layer predictive lookahead with exact fallback on miss.
    PredictiveLeadOne,
    /// Opt-in reuse of prior-step `topk_store` selections with exact fallback on miss.
    #[cfg_attr(
        not(test),
        allow(dead_code, reason = "contract variant queued for #544 lookahead")
    )]
    PersistentTopkStore,
}

impl PrefetchProducerMode {
    /// Returns the number of layers ahead of compute that selection targets.
    pub(crate) const fn lead_layers(self) -> usize {
        match self {
            Self::NativeLookahead { lead_layers } => lead_layers,
            Self::PredictiveLeadOne | Self::PersistentTopkStore => 1,
        }
    }

    /// Reports whether this producer guarantees an exact selection for the target layer.
    #[cfg_attr(
        not(test),
        allow(dead_code, reason = "contract helper queued for #544 lookahead")
    )]
    pub(crate) const fn is_exact_lookahead(self) -> bool {
        matches!(self, Self::NativeLookahead { .. })
    }
}

/// Fixed-ring configuration for [`LayerAheadPrefetcher`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct PrefetchRingConfig {
    /// Pre-allocated ring slot count (at least `lead_layers`).
    /// Using `ring_slots == lead_layers` requires calling `complete_and_bind(l)` before
    /// `submit_missing_blocks(l + lead_layers)`. Submit-before-complete order needs at least
    /// `lead_layers + 1` slots.
    pub(crate) ring_slots: usize,
    /// Maximum deduplicated blocks permitted per layer plan.
    pub(crate) max_blocks_per_layer: usize,
    /// Lookahead producer mode.
    pub(crate) producer: PrefetchProducerMode,
}

impl PrefetchRingConfig {
    /// Validates ring sizing and producer bounds.
    pub(crate) fn validate(&self) -> Result<(), EngError> {
        let lead = self.producer.lead_layers();
        if lead == 0 {
            return Err(rule("lead_layers must be nonzero"));
        }
        if self.ring_slots < lead {
            return Err(rule(format!(
                "ring_slots ({}) must be at least lead_layers ({lead})",
                self.ring_slots
            )));
        }
        if self.max_blocks_per_layer == 0 {
            return Err(rule("max_blocks_per_layer must be nonzero"));
        }
        Ok(())
    }
}

/// Output of phase 1 (`select_ahead`): deduplicated selections split by tier residency.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct LayerPrefetchPlan {
    pub(crate) source_layer: usize,
    pub(crate) target_layer: usize,
    pub(crate) deduped_blocks: Vec<usize>,
    pub(crate) hot_hits: usize,
    pub(crate) ram_hits: usize,
    pub(crate) nvme_misses: Vec<(usize, ChunkId)>,
}

/// Completion outcome reported by a [`PrefetchTierBackend`] after waiting on a ticket.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct PrefetchCompletion {
    pub(crate) ready_blocks: Vec<usize>,
    pub(crate) late: bool,
}

/// Backend contract executing asynchronous tier transfers for missing NVMe blocks.
pub(crate) trait PrefetchTierBackend {
    type Ticket;

    /// Queues asynchronous reads for `misses` into pre-allocated staging `slot`.
    fn submit_missing(
        &mut self,
        slot: usize,
        target_layer: usize,
        misses: &[(usize, ChunkId)],
    ) -> Result<Self::Ticket, EngError>;

    /// Waits until `ticket` finishes completely so attention never drops a late block.
    fn wait_ready(
        &mut self,
        slot: usize,
        ticket: Self::Ticket,
    ) -> Result<PrefetchCompletion, EngError>;
}

/// Output of phase 3 (`complete_and_bind`): bound blocks ready for layer attention.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct BoundLayerPrefetch {
    pub(crate) layer: usize,
    pub(crate) slot_used: Option<usize>,
    pub(crate) bound_misses: Vec<usize>,
    pub(crate) exact_fallback_misses: Vec<(usize, ChunkId)>,
    pub(crate) late: bool,
}

/// Cumulative counters separating plan residency hits, NVMe misses, fallbacks, and overlap.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct PrefetchMetrics {
    pub(crate) plans_emitted: u64,
    pub(crate) zero_miss_plans: u64,
    pub(crate) hot_hits: u64,
    pub(crate) ram_hits: u64,
    pub(crate) nvme_misses_submitted: u64,
    pub(crate) exact_fallback_misses: u64,
    pub(crate) submitted_waves: u64,
    pub(crate) overlapped_waves: u64,
    pub(crate) late_waits: u64,
}

impl PrefetchMetrics {
    /// Returns plan-tier residency hit rate `(hot + ram) / (hot + ram + nvme_submitted)`.
    #[cfg_attr(
        not(test),
        allow(dead_code, reason = "telemetry helper exercised by unit/bench tests")
    )]
    pub(crate) fn plan_hit_rate(&self) -> f64 {
        let hits = u128::from(self.hot_hits) + u128::from(self.ram_hits);
        let total = hits + u128::from(self.nvme_misses_submitted);
        if total == 0 {
            0.0
        } else {
            hits as f64 / total as f64
        }
    }

    /// Returns end-to-end hit rate `(hot + ram) / (hot + ram + nvme_submitted + exact_fallback)`.
    #[cfg_attr(
        not(test),
        allow(dead_code, reason = "telemetry helper exercised by unit/bench tests")
    )]
    pub(crate) fn end_to_end_hit_rate(&self) -> f64 {
        let hits = u128::from(self.hot_hits) + u128::from(self.ram_hits);
        let total =
            hits + u128::from(self.nvme_misses_submitted) + u128::from(self.exact_fallback_misses);
        if total == 0 {
            0.0
        } else {
            hits as f64 / total as f64
        }
    }

    /// Returns `overlapped_waves / (overlapped_waves + late_waits)` (`0.0` before completion).
    #[cfg_attr(
        not(test),
        allow(dead_code, reason = "telemetry helper exercised by unit/bench tests")
    )]
    pub(crate) fn overlap_fraction(&self) -> f64 {
        let completed = u128::from(self.overlapped_waves) + u128::from(self.late_waits);
        if completed == 0 {
            0.0
        } else {
            self.overlapped_waves as f64 / completed as f64
        }
    }
}

/// Reusable scratch buffers retaining vector backing capacity across layer-ahead calls.
///
/// The internal `BTreeSet` scratch fields release nodes on `clear()`.
#[derive(Clone, Debug)]
pub(crate) struct PrefetchScratch {
    seen_blocks: BTreeSet<usize>,
    seen_entries: BTreeSet<(usize, ChunkId)>,
    ready_entries: BTreeSet<(usize, ChunkId)>,
    /// Plan output filled by [`LayerAheadPrefetcher::select_ahead_into`].
    pub(crate) plan: LayerPrefetchPlan,
    /// Bound output filled by [`LayerAheadPrefetcher::complete_and_bind_into`].
    pub(crate) bound: BoundLayerPrefetch,
}

impl PrefetchScratch {
    /// Pre-allocates reusable vector storage for up to `max_blocks_per_layer` entries.
    pub(crate) fn with_capacity(max_blocks_per_layer: usize) -> Self {
        Self {
            seen_blocks: BTreeSet::new(),
            seen_entries: BTreeSet::new(),
            ready_entries: BTreeSet::new(),
            plan: LayerPrefetchPlan {
                source_layer: 0,
                target_layer: 0,
                deduped_blocks: Vec::with_capacity(max_blocks_per_layer),
                hot_hits: 0,
                ram_hits: 0,
                nvme_misses: Vec::with_capacity(max_blocks_per_layer),
            },
            bound: BoundLayerPrefetch {
                layer: 0,
                slot_used: None,
                bound_misses: Vec::with_capacity(max_blocks_per_layer),
                exact_fallback_misses: Vec::with_capacity(max_blocks_per_layer),
                late: false,
            },
        }
    }
}

struct InFlightSlot<T> {
    target_layer: usize,
    ticket: Option<T>,
}

/// Fixed-slot three-phase coordinator for layer-ahead KV block prefetch.
pub(crate) struct LayerAheadPrefetcher<B: PrefetchTierBackend> {
    config: PrefetchRingConfig,
    slots: Vec<Option<InFlightSlot<B::Ticket>>>,
    slot_entries: Vec<Vec<(usize, ChunkId)>>,
    metrics: PrefetchMetrics,
}

impl<B: PrefetchTierBackend> LayerAheadPrefetcher<B> {
    /// Allocates the fixed slot ring once from `config`.
    pub(crate) fn new(config: PrefetchRingConfig) -> Result<Self, EngError> {
        config.validate()?;
        let slots = (0..config.ring_slots).map(|_| None).collect();
        let slot_entries = (0..config.ring_slots)
            .map(|_| Vec::with_capacity(config.max_blocks_per_layer))
            .collect();
        Ok(Self {
            config,
            slots,
            slot_entries,
            metrics: PrefetchMetrics::default(),
        })
    }

    /// Returns the validated configuration.
    #[cfg_attr(
        not(test),
        allow(dead_code, reason = "contract accessor exercised by unit tests")
    )]
    pub(crate) const fn config(&self) -> &PrefetchRingConfig {
        &self.config
    }

    /// Returns accumulated telemetry counters.
    #[cfg_attr(
        not(test),
        allow(dead_code, reason = "contract accessor exercised by unit/bench tests")
    )]
    pub(crate) const fn metrics(&self) -> &PrefetchMetrics {
        &self.metrics
    }

    /// Returns the count of currently occupied ring slots.
    #[cfg_attr(
        not(test),
        allow(dead_code, reason = "contract accessor exercised by unit tests")
    )]
    pub(crate) fn in_flight_count(&self) -> usize {
        self.slots.iter().filter(|slot| slot.is_some()).count()
    }

    /// Phase 1: deduplicates `picked_blocks` and separates hot, RAM, and true NVMe misses.
    ///
    /// Returns `Ok(None)` for target layers at or past `num_layers`.
    #[cfg_attr(
        not(test),
        allow(
            dead_code,
            reason = "allocating reference path retained for test parity"
        )
    )]
    pub(crate) fn select_ahead<F>(
        &self,
        current_layer: usize,
        num_layers: usize,
        tracker: &DormantBlockTracker,
        picked_blocks: &[usize],
        is_ram_resident: F,
    ) -> Result<Option<LayerPrefetchPlan>, EngError>
    where
        F: FnMut(usize, ChunkId) -> bool,
    {
        let mut scratch = PrefetchScratch::with_capacity(picked_blocks.len());
        if self.select_ahead_into(
            current_layer,
            num_layers,
            tracker,
            picked_blocks,
            is_ram_resident,
            &mut scratch,
        )? {
            Ok(Some(scratch.plan))
        } else {
            Ok(None)
        }
    }

    /// Phase 1 without per-layer plan allocation: writes deduplicated tier splits into `scratch`.
    ///
    /// Returns `Ok(false)` for target layers at or past `num_layers`.
    /// Callers read `scratch.plan` only after `Ok(true)`.
    pub(crate) fn select_ahead_into<F>(
        &self,
        current_layer: usize,
        num_layers: usize,
        tracker: &DormantBlockTracker,
        picked_blocks: &[usize],
        mut is_ram_resident: F,
        scratch: &mut PrefetchScratch,
    ) -> Result<bool, EngError>
    where
        F: FnMut(usize, ChunkId) -> bool,
    {
        let Some(target_layer) = current_layer.checked_add(self.config.producer.lead_layers())
        else {
            return Ok(false);
        };
        if target_layer >= num_layers {
            return Ok(false);
        }
        scratch.seen_blocks.clear();
        scratch.plan.deduped_blocks.clear();
        scratch.plan.nvme_misses.clear();
        for &block in picked_blocks {
            if scratch.seen_blocks.insert(block) {
                scratch.plan.deduped_blocks.push(block);
            }
        }
        if scratch.plan.deduped_blocks.len() > self.config.max_blocks_per_layer {
            return Err(rule(format!(
                "layer {target_layer} selected {} unique blocks, exceeding limit {}",
                scratch.plan.deduped_blocks.len(),
                self.config.max_blocks_per_layer
            )));
        }
        let mut hot_hits = 0usize;
        let mut ram_hits = 0usize;
        for &block in &scratch.plan.deduped_blocks {
            let residency = tracker.residency(block).ok_or_else(|| {
                rule(format!(
                    "block {block} out of range for tracker with {} blocks",
                    tracker.num_blocks()
                ))
            })?;
            match residency {
                BlockResidency::Hot => hot_hits += 1,
                BlockResidency::CappedStub { chunk_id } => {
                    if is_ram_resident(block, chunk_id) {
                        ram_hits += 1;
                    } else {
                        scratch.plan.nvme_misses.push((block, chunk_id));
                    }
                }
            }
        }
        scratch.plan.source_layer = current_layer;
        scratch.plan.target_layer = target_layer;
        scratch.plan.hot_hits = hot_hits;
        scratch.plan.ram_hits = ram_hits;
        Ok(true)
    }

    fn submit_missing_slices(
        &mut self,
        backend: &mut B,
        target_layer: usize,
        hot_hits: usize,
        ram_hits: usize,
        nvme_misses: &[(usize, ChunkId)],
    ) -> Result<usize, EngError> {
        let slot = target_layer % self.config.ring_slots;
        if let Some(existing) = &self.slots[slot] {
            return Err(rule(format!(
                "ring slot {slot} still holds unconsumed layer {} while submitting layer {target_layer}",
                existing.target_layer
            )));
        }
        let entry = if nvme_misses.is_empty() {
            self.metrics.zero_miss_plans += 1;
            self.slot_entries[slot].clear();
            InFlightSlot {
                target_layer,
                ticket: None,
            }
        } else {
            let ticket = backend.submit_missing(slot, target_layer, nvme_misses)?;
            self.slot_entries[slot].clear();
            self.slot_entries[slot].extend_from_slice(nvme_misses);
            self.metrics.nvme_misses_submitted += nvme_misses.len() as u64;
            self.metrics.submitted_waves += 1;
            InFlightSlot {
                target_layer,
                ticket: Some(ticket),
            }
        };
        self.metrics.plans_emitted += 1;
        self.metrics.hot_hits += hot_hits as u64;
        self.metrics.ram_hits += ram_hits as u64;
        self.slots[slot] = Some(entry);
        Ok(slot)
    }

    /// Phase 2: binds a fixed ring slot and submits only true NVMe misses to `backend`.
    #[cfg_attr(
        not(test),
        allow(
            dead_code,
            reason = "allocating reference path retained for test parity"
        )
    )]
    pub(crate) fn submit_missing_blocks(
        &mut self,
        backend: &mut B,
        plan: LayerPrefetchPlan,
    ) -> Result<usize, EngError> {
        self.submit_missing_slices(
            backend,
            plan.target_layer,
            plan.hot_hits,
            plan.ram_hits,
            &plan.nvme_misses,
        )
    }

    /// Phase 2 using reusable `scratch.plan` and pre-allocated ring slot storage.
    pub(crate) fn submit_missing_from_scratch(
        &mut self,
        backend: &mut B,
        scratch: &PrefetchScratch,
    ) -> Result<usize, EngError> {
        self.submit_missing_slices(
            backend,
            scratch.plan.target_layer,
            scratch.plan.hot_hits,
            scratch.plan.ram_hits,
            &scratch.plan.nvme_misses,
        )
    }

    /// Phase 3: waits for any in-flight transfer for `layer` and returns uncovered misses.
    ///
    /// `exact_missing_required` contains only the layer's missing NVMe `(block, chunk_id)` pairs
    /// (excluding hot and RAM hits). This compares both `block` and `chunk_id` so a stale chunk
    /// triggers an exact fallback rather than satisfying a rewritten block.
    #[cfg_attr(
        not(test),
        allow(
            dead_code,
            reason = "allocating reference path retained for test parity"
        )
    )]
    pub(crate) fn complete_and_bind(
        &mut self,
        backend: &mut B,
        layer: usize,
        exact_missing_required: &[(usize, ChunkId)],
    ) -> Result<BoundLayerPrefetch, EngError> {
        let mut scratch = PrefetchScratch::with_capacity(exact_missing_required.len());
        self.complete_and_bind_into(backend, layer, exact_missing_required, &mut scratch)?;
        Ok(scratch.bound)
    }

    /// Phase 3 writing bound hits and exact fallback misses into reusable `scratch.bound`.
    ///
    /// Callers read `scratch.bound` only after `Ok(())`.
    pub(crate) fn complete_and_bind_into(
        &mut self,
        backend: &mut B,
        layer: usize,
        exact_missing_required: &[(usize, ChunkId)],
        scratch: &mut PrefetchScratch,
    ) -> Result<(), EngError> {
        let slot = layer % self.config.ring_slots;
        if let Some(existing) = &self.slots[slot]
            && existing.target_layer != layer
        {
            return Err(rule(format!(
                "ring slot {slot} holds layer {} while completing layer {layer}",
                existing.target_layer
            )));
        }
        scratch.bound.layer = layer;
        scratch.bound.bound_misses.clear();
        scratch.bound.exact_fallback_misses.clear();
        scratch.ready_entries.clear();
        let Some(entry) = self.slots[slot].take() else {
            scratch.bound.slot_used = None;
            scratch.bound.late = false;
            dedup_missing_entries_into(
                exact_missing_required,
                &scratch.ready_entries,
                &mut scratch.seen_entries,
                &mut scratch.bound.exact_fallback_misses,
            );
            self.metrics.exact_fallback_misses += scratch.bound.exact_fallback_misses.len() as u64;
            return Ok(());
        };
        let late = match entry.ticket {
            None => {
                self.slot_entries[slot].clear();
                false
            }
            Some(ticket) => {
                let completion = backend.wait_ready(slot, ticket);
                let result: Result<PrefetchCompletion, EngError> = (|| {
                    let completion = completion?;
                    validate_completion_blocks_into(
                        layer,
                        slot,
                        &self.slot_entries[slot],
                        &completion.ready_blocks,
                        &mut scratch.seen_blocks,
                        &mut scratch.ready_entries,
                    )?;
                    Ok(completion)
                })();
                self.slot_entries[slot].clear();
                let completion = result?;
                if completion.late {
                    self.metrics.late_waits += 1;
                } else {
                    self.metrics.overlapped_waves += 1;
                }
                scratch.bound.bound_misses.extend(completion.ready_blocks);
                completion.late
            }
        };
        dedup_missing_entries_into(
            exact_missing_required,
            &scratch.ready_entries,
            &mut scratch.seen_entries,
            &mut scratch.bound.exact_fallback_misses,
        );
        self.metrics.exact_fallback_misses += scratch.bound.exact_fallback_misses.len() as u64;
        scratch.bound.slot_used = Some(slot);
        scratch.bound.late = late;
        Ok(())
    }

    /// Waits for every occupied slot and clears all ring state before session transitions.
    ///
    /// Continues draining remaining slots after an error and returns the first error seen.
    pub(crate) fn drain_all(&mut self, backend: &mut B) -> Result<usize, EngError> {
        let mut drained = 0usize;
        let mut first_err = None;
        for slot in 0..self.slots.len() {
            let Some(entry) = self.slots[slot].take() else {
                continue;
            };
            self.slot_entries[slot].clear();
            drained += 1;
            if let Some(ticket) = entry.ticket
                && let Err(err) = backend.wait_ready(slot, ticket)
                && first_err.is_none()
            {
                first_err = Some(err);
            }
        }
        match first_err {
            Some(err) => Err(err),
            None => Ok(drained),
        }
    }
}

fn validate_completion_blocks_into(
    layer: usize,
    slot: usize,
    submitted: &[(usize, ChunkId)],
    ready_blocks: &[usize],
    seen_blocks: &mut BTreeSet<usize>,
    ready_out: &mut BTreeSet<(usize, ChunkId)>,
) -> Result<(), EngError> {
    ready_out.clear();
    seen_blocks.clear();
    for &b in ready_blocks {
        if !submitted.iter().any(|&(sb, _)| sb == b) {
            return Err(EngError::Checkpoint(format!(
                "kv_prefetch: layer {layer} slot {slot} returned unexpected block {b}"
            )));
        }
        if !seen_blocks.insert(b) {
            return Err(EngError::Checkpoint(format!(
                "kv_prefetch: layer {layer} slot {slot} returned duplicate block {b}"
            )));
        }
    }
    for &(b, chunk_id) in submitted {
        if !seen_blocks.contains(&b) {
            return Err(EngError::Checkpoint(format!(
                "kv_prefetch: layer {layer} slot {slot} omitted submitted block {b}"
            )));
        }
        ready_out.insert((b, chunk_id));
    }
    Ok(())
}

fn dedup_missing_entries_into(
    required: &[(usize, ChunkId)],
    already_ready: &BTreeSet<(usize, ChunkId)>,
    seen: &mut BTreeSet<(usize, ChunkId)>,
    out: &mut Vec<(usize, ChunkId)>,
) {
    seen.clear();
    out.clear();
    for &(block, chunk_id) in required {
        if !already_ready.contains(&(block, chunk_id)) && seen.insert((block, chunk_id)) {
            out.push((block, chunk_id));
        }
    }
}

/// Failure record captured from a background NVMe prefetch read for deferred slot purging.
#[cfg(unix)]
pub(crate) struct PrefetchFailureRecord {
    pub(crate) target_layer: usize,
    pub(crate) plan: NvmeBatchReadPlan,
    pub(crate) bad_cids: Vec<ChunkId>,
}

#[cfg(unix)]
struct PrefetchWorkerReq {
    target_layer: usize,
    handle: NvmeSpillReadHandle,
    budget: Option<Arc<SharedDiskBudget>>,
    plan: NvmeBatchReadPlan,
    reply_tx: mpsc::SyncSender<PrefetchWorkerResp>,
}

#[cfg(unix)]
struct PrefetchWorkerResp {
    target_layer: usize,
    handle: NvmeSpillReadHandle,
    plan: NvmeBatchReadPlan,
    result: Result<crate::family::session_park::CoalescedSlabReadSummary, (Vec<ChunkId>, EngError)>,
}

#[cfg(unix)]
struct PendingPrefetchSubmit {
    target_layer: usize,
    handle: NvmeSpillReadHandle,
    budget: Option<Arc<SharedDiskBudget>>,
    plan: NvmeBatchReadPlan,
    entries: Vec<(usize, ChunkId)>,
}

/// Ticket returned by [`NvmeSpillPrefetchBackend`] for one background batch read.
#[cfg(unix)]
pub(crate) struct NvmePrefetchTicket {
    rx: mpsc::Receiver<PrefetchWorkerResp>,
    ready_blocks: Vec<usize>,
}

/// Per-layer batch of committed NVMe slab read metrics.
#[cfg(unix)]
pub(crate) type LayerBatchMetrics = (usize, Vec<SlabBatchMetrics>);

/// Persistent single-worker NVMe backend implementing [`PrefetchTierBackend`].
#[cfg(unix)]
pub(crate) struct NvmeSpillPrefetchBackend {
    req_tx: Option<mpsc::Sender<PrefetchWorkerReq>>,
    worker: Option<JoinHandle<()>>,
    handles_by_layer: Vec<Option<NvmeSpillReadHandle>>,
    staged_submit: Option<PendingPrefetchSubmit>,
    completed_blocks: Vec<PrefetchedBlocksMap>,
    pending_stats: Vec<Vec<SlabBatchMetrics>>,
    pending_failures: Vec<PrefetchFailureRecord>,
}

#[cfg(unix)]
impl NvmeSpillPrefetchBackend {
    /// Spawns one background worker thread serving asynchronous NVMe slab prefetch reads.
    pub(crate) fn new(layers: usize) -> Result<Self, EngError> {
        let (req_tx, req_rx) = mpsc::channel::<PrefetchWorkerReq>();
        let worker = std::thread::Builder::new()
            .name("fifi-kv-prefetch".to_owned())
            .spawn(move || {
                while let Ok(req) = req_rx.recv() {
                    let result = req.handle.execute_plan(&req.plan, req.budget.as_ref());
                    let _ = req.reply_tx.send(PrefetchWorkerResp {
                        target_layer: req.target_layer,
                        handle: req.handle,
                        plan: req.plan,
                        result,
                    });
                }
            })
            .map_err(|e| EngError::Checkpoint(format!("kv_prefetch: spawn worker failed: {e}")))?;
        Ok(Self {
            req_tx: Some(req_tx),
            worker: Some(worker),
            handles_by_layer: (0..layers).map(|_| None).collect(),
            staged_submit: None,
            completed_blocks: (0..layers).map(|_| HashMap::new()).collect(),
            pending_stats: (0..layers).map(|_| Vec::new()).collect(),
            pending_failures: Vec::new(),
        })
    }

    /// Returns a cloned cached read handle for `layer` after lazy open.
    pub(crate) fn cached_handle(&self, layer: usize) -> Option<NvmeSpillReadHandle> {
        self.handles_by_layer.get(layer).and_then(Clone::clone)
    }

    /// Stores a lazily cloned read handle for `layer` to avoid per-step descriptor duplication.
    pub(crate) fn cache_handle(&mut self, layer: usize, handle: NvmeSpillReadHandle) {
        if let Some(slot) = self.handles_by_layer.get_mut(layer) {
            *slot = Some(handle);
        }
    }

    /// Stages the prepared NVMe batch plan and live disk budget for the next `submit_missing` call.
    pub(crate) fn stage_layer_plan(
        &mut self,
        target_layer: usize,
        handle: NvmeSpillReadHandle,
        budget: Option<Arc<SharedDiskBudget>>,
        plan: NvmeBatchReadPlan,
    ) -> Result<(), EngError> {
        if target_layer >= self.completed_blocks.len() {
            return Err(rule(format!(
                "target_layer {target_layer} out of range for {} layers",
                self.completed_blocks.len()
            )));
        }
        if self.staged_submit.is_some() {
            return Err(rule("previous staged prefetch submission was not consumed"));
        }
        let entries = plan
            .meta_by_req()
            .iter()
            .map(|&(_, block_idx, cid, _, _)| (block_idx, cid))
            .collect();
        self.staged_submit = Some(PendingPrefetchSubmit {
            target_layer,
            handle,
            budget,
            plan,
            entries,
        });
        Ok(())
    }

    /// Moves all completed zero-copy prefetched blocks for `layer` out of the backend.
    pub(crate) fn take_completed_blocks(&mut self, layer: usize) -> PrefetchedBlocksMap {
        self.completed_blocks
            .get_mut(layer)
            .map(std::mem::take)
            .unwrap_or_default()
    }

    /// Moves pending per-layer NVMe read metrics out for stage telemetry commitment.
    pub(crate) fn take_pending_stats(&mut self) -> Vec<LayerBatchMetrics> {
        let mut out = Vec::new();
        for (layer, stats) in self.pending_stats.iter_mut().enumerate() {
            if !stats.is_empty() {
                out.push((layer, std::mem::take(stats)));
            }
        }
        out
    }

    /// Moves pending failed-read purge records out for stage slot invalidation.
    pub(crate) fn take_pending_failures(&mut self) -> Vec<PrefetchFailureRecord> {
        std::mem::take(&mut self.pending_failures)
    }

    /// Drops any unconsumed staged submission without clearing completed payloads.
    #[cfg_attr(
        not(feature = "native-cuda"),
        allow(
            dead_code,
            reason = "called by native-cuda dormant_exec; retained for future backends"
        )
    )]
    pub(crate) fn clear_staged_submit(&mut self) {
        self.staged_submit = None;
    }

    /// Drops staged submissions and unconsumed completed payloads so buffers recycle promptly.
    pub(crate) fn clear_completed(&mut self) {
        self.staged_submit = None;
        for layer_map in &mut self.completed_blocks {
            layer_map.clear();
        }
    }
}

#[cfg(unix)]
impl Drop for NvmeSpillPrefetchBackend {
    fn drop(&mut self) {
        self.clear_completed();
        drop(self.req_tx.take());
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
    }
}

#[cfg(unix)]
impl PrefetchTierBackend for NvmeSpillPrefetchBackend {
    type Ticket = NvmePrefetchTicket;

    fn submit_missing(
        &mut self,
        _slot: usize,
        target_layer: usize,
        misses: &[(usize, ChunkId)],
    ) -> Result<Self::Ticket, EngError> {
        let staged = self
            .staged_submit
            .take()
            .ok_or_else(|| rule("submit_missing called without staged NVMe batch plan"))?;
        if staged.target_layer != target_layer {
            return Err(rule(format!(
                "staged layer {} does not match submit target_layer {target_layer}",
                staged.target_layer
            )));
        }
        if staged.entries != misses {
            return Err(rule(format!(
                "staged NVMe plan entries ({}) do not match submitted misses ({})",
                staged.entries.len(),
                misses.len()
            )));
        }
        let tx = self
            .req_tx
            .as_ref()
            .ok_or_else(|| EngError::Checkpoint("kv_prefetch: worker shut down".to_owned()))?;
        let ready_blocks = staged.entries.iter().map(|&(b, _)| b).collect();
        let (reply_tx, reply_rx) = mpsc::sync_channel(1);
        tx.send(PrefetchWorkerReq {
            target_layer,
            handle: staged.handle,
            budget: staged.budget,
            plan: staged.plan,
            reply_tx,
        })
        .map_err(|_| EngError::Checkpoint("kv_prefetch: worker channel closed".to_owned()))?;
        Ok(NvmePrefetchTicket {
            rx: reply_rx,
            ready_blocks,
        })
    }

    fn wait_ready(
        &mut self,
        _slot: usize,
        ticket: Self::Ticket,
    ) -> Result<PrefetchCompletion, EngError> {
        let (resp, late) = match ticket.rx.try_recv() {
            Ok(resp) => (resp, false),
            Err(mpsc::TryRecvError::Empty) => {
                let resp = ticket.rx.recv().map_err(|_| {
                    EngError::Checkpoint("kv_prefetch: worker exited before reply".to_owned())
                })?;
                (resp, true)
            }
            Err(mpsc::TryRecvError::Disconnected) => {
                return Err(EngError::Checkpoint(
                    "kv_prefetch: worker exited before reply".to_owned(),
                ));
            }
        };
        match resp.result {
            Ok(summary) => {
                if let Some(stats) = self.pending_stats.get_mut(resp.target_layer) {
                    stats.push(summary.metrics());
                }
                let zero_copy = resp.handle.summary_to_zero_copy_blocks(&resp.plan, summary);
                if let Some(dst) = self.completed_blocks.get_mut(resp.target_layer) {
                    for (key, vt, bytes) in zero_copy {
                        dst.insert(key, (vt, bytes));
                    }
                }
                Ok(PrefetchCompletion {
                    ready_blocks: ticket.ready_blocks,
                    late,
                })
            }
            Err((bad_cids, err)) => {
                if !bad_cids.is_empty() {
                    self.pending_failures.push(PrefetchFailureRecord {
                        target_layer: resp.target_layer,
                        plan: resp.plan,
                        bad_cids,
                    });
                }
                Err(err)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sched::dormant_recall::DormantBlockConfig;

    type FakeSubmission = (usize, usize, Vec<(usize, ChunkId)>);

    #[derive(Default)]
    struct FakeBackend {
        submissions: Vec<FakeSubmission>,
        next_ticket: u64,
        mark_late: bool,
        drop_last_block: bool,
        add_extra_block: Option<usize>,
        dup_first_block: bool,
        fail_submit: bool,
        fail_wait: bool,
    }

    impl PrefetchTierBackend for FakeBackend {
        type Ticket = (u64, Vec<usize>);

        fn submit_missing(
            &mut self,
            slot: usize,
            target_layer: usize,
            misses: &[(usize, ChunkId)],
        ) -> Result<Self::Ticket, EngError> {
            if self.fail_submit {
                return Err(EngError::BadRequest("injected submit error".into()));
            }
            self.next_ticket += 1;
            self.submissions.push((slot, target_layer, misses.to_vec()));
            Ok((self.next_ticket, misses.iter().map(|&(b, _)| b).collect()))
        }

        fn wait_ready(
            &mut self,
            _slot: usize,
            ticket: Self::Ticket,
        ) -> Result<PrefetchCompletion, EngError> {
            if self.fail_wait {
                return Err(EngError::BadRequest("injected wait error".into()));
            }
            let mut ready_blocks = ticket.1;
            if self.drop_last_block {
                ready_blocks.pop();
            }
            if let Some(extra) = self.add_extra_block {
                ready_blocks.push(extra);
            }
            if self.dup_first_block
                && let Some(&first) = ready_blocks.first()
            {
                ready_blocks.push(first);
            }
            Ok(PrefetchCompletion {
                ready_blocks,
                late: self.mark_late,
            })
        }
    }

    fn cid(tag: u8) -> ChunkId {
        let mut out = [0u8; 32];
        out[0] = tag;
        out
    }

    fn seeded_tracker(num_blocks: usize) -> DormantBlockTracker {
        let cfg = DormantBlockConfig {
            block_tokens: 16,
            sink_blocks: 1,
            recent_blocks: 1,
            low_watermark_blocks: 4,
            high_watermark_blocks: 6,
            ema_decay: 0.5,
            dormant_mass_stall_threshold: 0.2,
        };
        let mut tracker = DormantBlockTracker::new(cfg).unwrap();
        tracker.seed_hot(num_blocks * 16);
        tracker
    }

    #[test]
    fn env_parser_is_default_off_and_fails_closed() {
        assert!(!parse_layer_ahead_prefetch_value(None).unwrap());
        assert!(!parse_layer_ahead_prefetch_value(Some("auto")).unwrap());
        assert!(!parse_layer_ahead_prefetch_value(Some("0")).unwrap());
        assert!(parse_layer_ahead_prefetch_value(Some("1")).unwrap());
        assert!(parse_layer_ahead_prefetch_value(Some("true")).unwrap());
        assert!(parse_layer_ahead_prefetch_value(Some("invalid")).is_err());
    }

    #[test]
    fn select_submit_complete_native_lead_two_dedups_and_filters_tiers() {
        let mut tracker = seeded_tracker(8);
        tracker.mark_capped(2, cid(2));
        tracker.mark_capped(3, cid(3));
        tracker.mark_capped(4, cid(4));
        let cfg = PrefetchRingConfig {
            ring_slots: 2,
            max_blocks_per_layer: 6,
            producer: PrefetchProducerMode::NativeLookahead { lead_layers: 2 },
        };
        let mut prefetcher = LayerAheadPrefetcher::new(cfg).unwrap();
        assert_eq!(prefetcher.config().ring_slots, 2);
        let mut backend = FakeBackend::default();

        // Multi-head duplicate picks: 0 (Hot), 2 (RAM), 3 (NVMe), 4 (NVMe).
        let plan = prefetcher
            .select_ahead(0, 6, &tracker, &[0, 2, 3, 2, 4, 3, 0], |b, _| b == 2)
            .unwrap()
            .unwrap();
        assert_eq!(plan.source_layer, 0);
        assert_eq!(plan.target_layer, 2);
        assert_eq!(plan.deduped_blocks, vec![0, 2, 3, 4]);
        assert_eq!(plan.hot_hits, 1);
        assert_eq!(plan.ram_hits, 1);
        assert_eq!(plan.nvme_misses, vec![(3, cid(3)), (4, cid(4))]);

        let slot = prefetcher
            .submit_missing_blocks(&mut backend, plan)
            .unwrap();
        assert_eq!(slot, 0);
        assert_eq!(backend.submissions.len(), 1);
        assert_eq!(prefetcher.metrics().plans_emitted, 1);

        let bound = prefetcher
            .complete_and_bind(&mut backend, 2, &[(3, cid(3)), (4, cid(4))])
            .unwrap();
        assert_eq!(bound.layer, 2);
        assert_eq!(bound.slot_used, Some(0));
        assert_eq!(bound.bound_misses, vec![3, 4]);
        assert!(bound.exact_fallback_misses.is_empty());
        assert!(!bound.late);
        assert_eq!(prefetcher.metrics().overlapped_waves, 1);
        assert!((prefetcher.metrics().plan_hit_rate() - 0.5).abs() < 1e-12);
        assert!((prefetcher.metrics().end_to_end_hit_rate() - 0.5).abs() < 1e-12);
        assert!((prefetcher.metrics().overlap_fraction() - 1.0).abs() < 1e-12);

        // Tail layers past num_layers return None.
        assert!(
            prefetcher
                .select_ahead(4, 6, &tracker, &[0], |_, _| false)
                .unwrap()
                .is_none()
        );
    }

    #[test]
    fn predictive_and_persistent_modes_report_exact_fallback_on_miss_or_chunk_change() {
        let mut tracker = seeded_tracker(8);
        tracker.mark_capped(2, cid(2));
        tracker.mark_capped(5, cid(5));
        for producer in [
            PrefetchProducerMode::PredictiveLeadOne,
            PrefetchProducerMode::PersistentTopkStore,
        ] {
            assert!(!producer.is_exact_lookahead());
            assert_eq!(producer.lead_layers(), 1);
            let cfg = PrefetchRingConfig {
                ring_slots: 1,
                max_blocks_per_layer: 4,
                producer,
            };
            let mut prefetcher = LayerAheadPrefetcher::new(cfg).unwrap();
            let mut backend = FakeBackend::default();
            let plan = prefetcher
                .select_ahead(0, 4, &tracker, &[2], |_, _| false)
                .unwrap()
                .unwrap();
            prefetcher
                .submit_missing_blocks(&mut backend, plan)
                .unwrap();
            // Block 2 now carries a rewritten chunk id (cid(9)) and block 5 was not prefetched.
            let bound = prefetcher
                .complete_and_bind(&mut backend, 1, &[(2, cid(9)), (5, cid(5)), (5, cid(5))])
                .unwrap();
            assert_eq!(bound.bound_misses, vec![2]);
            assert_eq!(bound.exact_fallback_misses, vec![(2, cid(9)), (5, cid(5))]);
            assert_eq!(prefetcher.metrics().exact_fallback_misses, 2);
            assert_eq!(prefetcher.metrics().plan_hit_rate(), 0.0);
            assert_eq!(prefetcher.metrics().end_to_end_hit_rate(), 0.0);
        }
    }

    #[test]
    fn late_completion_waits_and_slot_wraparound_reuses_fixed_ring() {
        let mut tracker = seeded_tracker(6);
        tracker.mark_capped(2, cid(2));
        let cfg = PrefetchRingConfig {
            ring_slots: 2,
            max_blocks_per_layer: 4,
            producer: PrefetchProducerMode::NativeLookahead { lead_layers: 2 },
        };
        let mut prefetcher = LayerAheadPrefetcher::new(cfg).unwrap();
        let mut backend = FakeBackend {
            mark_late: true,
            ..FakeBackend::default()
        };
        for src in 0..4usize {
            let plan = prefetcher
                .select_ahead(src, 8, &tracker, &[2], |_, _| false)
                .unwrap()
                .unwrap();
            prefetcher
                .submit_missing_blocks(&mut backend, plan)
                .unwrap();
            let bound = prefetcher
                .complete_and_bind(&mut backend, src + 2, &[(2, cid(2))])
                .unwrap();
            assert!(bound.late);
            assert_eq!(bound.bound_misses, vec![2]);
        }
        assert_eq!(prefetcher.metrics().late_waits, 4);
        assert_eq!(prefetcher.metrics().overlap_fraction(), 0.0);
    }

    #[test]
    fn slot_collision_errors_and_malformed_completions_fail_closed() {
        let mut tracker = seeded_tracker(4);
        tracker.mark_capped(2, cid(2));
        let cfg = PrefetchRingConfig {
            ring_slots: 1,
            max_blocks_per_layer: 2,
            producer: PrefetchProducerMode::PredictiveLeadOne,
        };
        let mut prefetcher = LayerAheadPrefetcher::new(cfg).unwrap();
        let mut backend = FakeBackend {
            fail_submit: true,
            ..FakeBackend::default()
        };

        // Failed submit leaves slot and metrics unchanged.
        let plan = prefetcher
            .select_ahead(0, 5, &tracker, &[2], |_, _| false)
            .unwrap()
            .unwrap();
        assert!(
            prefetcher
                .submit_missing_blocks(&mut backend, plan)
                .is_err()
        );
        assert_eq!(prefetcher.metrics().plans_emitted, 0);
        assert_eq!(prefetcher.metrics().submitted_waves, 0);

        backend.fail_submit = false;
        let plan = prefetcher
            .select_ahead(0, 5, &tracker, &[2], |_, _| false)
            .unwrap()
            .unwrap();
        prefetcher
            .submit_missing_blocks(&mut backend, plan)
            .unwrap();
        let snap = *prefetcher.metrics();

        // Collision on unconsumed slot refuses without changing metrics.
        let plan_collide = prefetcher
            .select_ahead(1, 5, &tracker, &[2], |_, _| false)
            .unwrap()
            .unwrap();
        assert!(
            prefetcher
                .submit_missing_blocks(&mut backend, plan_collide)
                .is_err()
        );
        assert_eq!(*prefetcher.metrics(), snap);

        // Completing the wrong layer fails closed without evicting layer 1.
        assert!(
            prefetcher
                .complete_and_bind(&mut backend, 2, &[(2, cid(2))])
                .is_err()
        );
        // wait_ready error fails closed and releases slot 0.
        backend.fail_wait = true;
        assert!(
            prefetcher
                .complete_and_bind(&mut backend, 1, &[(2, cid(2))])
                .is_err()
        );
        backend.fail_wait = false;

        // Dropping, adding, or duplicating a block fails closed with Checkpoint.
        for (drop_last, extra, dup) in [
            (true, None, false),
            (false, Some(9), false),
            (false, None, true),
        ] {
            let p = prefetcher
                .select_ahead(0, 5, &tracker, &[2], |_, _| false)
                .unwrap()
                .unwrap();
            prefetcher.submit_missing_blocks(&mut backend, p).unwrap();
            backend.drop_last_block = drop_last;
            backend.add_extra_block = extra;
            backend.dup_first_block = dup;
            assert!(matches!(
                prefetcher.complete_and_bind(&mut backend, 1, &[(2, cid(2))]),
                Err(EngError::Checkpoint(_))
            ));
        }
        backend.drop_last_block = false;
        backend.add_extra_block = None;
        backend.dup_first_block = false;

        // Out-of-bounds block and excess unique blocks fail closed.
        assert!(
            prefetcher
                .select_ahead(0, 5, &tracker, &[99], |_, _| false)
                .is_err()
        );
        assert!(
            prefetcher
                .select_ahead(0, 5, &tracker, &[0, 1, 2], |_, _| false)
                .is_err()
        );
        // Zero-miss plan binds ready slot cleanly with no backend submission.
        let zero_plan = prefetcher
            .select_ahead(0, 5, &tracker, &[0], |_, _| false)
            .unwrap()
            .unwrap();
        let before = backend.submissions.len();
        assert_eq!(
            prefetcher
                .submit_missing_blocks(&mut backend, zero_plan)
                .unwrap(),
            0
        );
        assert_eq!(backend.submissions.len(), before);
        let bound = prefetcher.complete_and_bind(&mut backend, 1, &[]).unwrap();
        assert_eq!(bound.slot_used, Some(0));
        assert!(bound.bound_misses.is_empty());
        assert_eq!(prefetcher.metrics().zero_miss_plans, 1);
    }

    #[test]
    fn ring_config_validation_rejects_invalid_geometry() {
        assert!(
            PrefetchRingConfig {
                ring_slots: 1,
                max_blocks_per_layer: 4,
                producer: PrefetchProducerMode::NativeLookahead { lead_layers: 2 },
            }
            .validate()
            .is_err()
        );
        assert!(
            PrefetchRingConfig {
                ring_slots: 2,
                max_blocks_per_layer: 0,
                producer: PrefetchProducerMode::NativeLookahead { lead_layers: 2 },
            }
            .validate()
            .is_err()
        );
        assert!(
            PrefetchRingConfig {
                ring_slots: 2,
                max_blocks_per_layer: 4,
                producer: PrefetchProducerMode::NativeLookahead { lead_layers: 0 },
            }
            .validate()
            .is_err()
        );
    }

    #[derive(Default)]
    struct DrainTrackingBackend {
        waited_slots: Vec<usize>,
        fail_slots: BTreeSet<usize>,
        next_ticket: u64,
    }

    impl PrefetchTierBackend for DrainTrackingBackend {
        type Ticket = (u64, Vec<usize>);

        fn submit_missing(
            &mut self,
            _slot: usize,
            _target_layer: usize,
            misses: &[(usize, ChunkId)],
        ) -> Result<Self::Ticket, EngError> {
            self.next_ticket += 1;
            Ok((self.next_ticket, misses.iter().map(|&(b, _)| b).collect()))
        }

        fn wait_ready(
            &mut self,
            slot: usize,
            ticket: Self::Ticket,
        ) -> Result<PrefetchCompletion, EngError> {
            self.waited_slots.push(slot);
            if self.fail_slots.contains(&slot) {
                return Err(EngError::BadRequest(format!("drain failure slot {slot}")));
            }
            Ok(PrefetchCompletion {
                ready_blocks: ticket.1,
                late: false,
            })
        }
    }

    #[test]
    fn drain_all_clears_occupied_slots_and_preserves_first_error() {
        let mut tracker = seeded_tracker(8);
        tracker.mark_capped(2, cid(2));
        tracker.mark_capped(3, cid(3));
        let cfg = PrefetchRingConfig {
            ring_slots: 3,
            max_blocks_per_layer: 4,
            producer: PrefetchProducerMode::NativeLookahead { lead_layers: 2 },
        };
        let mut prefetcher = LayerAheadPrefetcher::new(cfg).unwrap();
        let mut backend = DrainTrackingBackend::default();

        assert_eq!(prefetcher.in_flight_count(), 0);
        assert_eq!(prefetcher.drain_all(&mut backend).unwrap(), 0);
        assert!(backend.waited_slots.is_empty());

        // Zero-miss occupied slot (ticket: None) clears without waiting on backend.
        let zero_plan = prefetcher
            .select_ahead(0, 8, &tracker, &[0], |_, _| false)
            .unwrap()
            .unwrap();
        prefetcher
            .submit_missing_blocks(&mut backend, zero_plan)
            .unwrap();
        assert_eq!(prefetcher.in_flight_count(), 1);
        assert_eq!(prefetcher.drain_all(&mut backend).unwrap(), 1);
        assert_eq!(prefetcher.in_flight_count(), 0);
        assert!(backend.waited_slots.is_empty());

        for src in 0..2usize {
            let plan = prefetcher
                .select_ahead(src, 8, &tracker, &[2 + src], |_, _| false)
                .unwrap()
                .unwrap();
            prefetcher
                .submit_missing_blocks(&mut backend, plan)
                .unwrap();
        }
        assert_eq!(prefetcher.in_flight_count(), 2);
        assert_eq!(prefetcher.drain_all(&mut backend).unwrap(), 2);
        assert_eq!(prefetcher.in_flight_count(), 0);
        assert_eq!(backend.waited_slots, vec![0, 2]);

        // Multiple failing slots drain completely and preserve the first error (slot 0).
        backend.waited_slots.clear();
        backend.fail_slots.insert(0);
        backend.fail_slots.insert(2);
        for src in 0..2usize {
            let plan = prefetcher
                .select_ahead(src, 8, &tracker, &[2 + src], |_, _| false)
                .unwrap()
                .unwrap();
            prefetcher
                .submit_missing_blocks(&mut backend, plan)
                .unwrap();
        }
        assert_eq!(prefetcher.in_flight_count(), 2);
        let err = prefetcher.drain_all(&mut backend).unwrap_err();
        assert!(format!("{err:?}").contains("drain failure slot 0"));
        assert_eq!(prefetcher.in_flight_count(), 0);
        assert_eq!(backend.waited_slots, vec![0, 2]);
    }

    #[test]
    fn scratch_reuse_matches_allocating_path_without_capacity_growth() {
        let mut tracker = seeded_tracker(8);
        tracker.mark_capped(2, cid(2));
        tracker.mark_capped(3, cid(3));
        tracker.mark_capped(4, cid(4));
        let cfg = PrefetchRingConfig {
            ring_slots: 2,
            max_blocks_per_layer: 6,
            producer: PrefetchProducerMode::NativeLookahead { lead_layers: 2 },
        };
        let mut prefetcher = LayerAheadPrefetcher::new(cfg).unwrap();
        let mut alloc_prefetcher = LayerAheadPrefetcher::new(cfg).unwrap();
        let mut backend = FakeBackend::default();
        let mut alloc_backend = FakeBackend::default();
        let mut scratch = PrefetchScratch::with_capacity(cfg.max_blocks_per_layer);
        let cap_dedup = scratch.plan.deduped_blocks.capacity();
        let cap_miss = scratch.plan.nvme_misses.capacity();
        let cap_bound = scratch.bound.bound_misses.capacity();
        let cap_fallback = scratch.bound.exact_fallback_misses.capacity();
        let slot_caps: Vec<usize> = prefetcher.slot_entries.iter().map(Vec::capacity).collect();

        for src in 0..8usize {
            let (picked, req): (&[usize], Vec<(usize, ChunkId)>) = match src % 4 {
                0 => (&[0, 2, 3, 2, 4, 3], vec![(3, cid(9)), (4, cid(4))]),
                1 => (&[0, 2], vec![]),
                2 => (&[0, 4, 3, 4], vec![(3, cid(3)), (4, cid(4))]),
                _ => (&[0, 2, 3, 2, 4, 3], vec![(3, cid(3)), (4, cid(4))]),
            };
            let has_plan = prefetcher
                .select_ahead_into(src, 10, &tracker, picked, |b, _| b == 2, &mut scratch)
                .unwrap();
            assert!(has_plan);
            let slot = prefetcher
                .submit_missing_from_scratch(&mut backend, &scratch)
                .unwrap();
            assert_eq!(slot, (src + 2) % 2);
            prefetcher
                .complete_and_bind_into(&mut backend, src + 2, &req, &mut scratch)
                .unwrap();

            let alloc_plan = alloc_prefetcher
                .select_ahead(src, 10, &tracker, picked, |b, _| b == 2)
                .unwrap()
                .unwrap();
            assert_eq!(scratch.plan, alloc_plan);
            alloc_prefetcher
                .submit_missing_blocks(&mut alloc_backend, alloc_plan)
                .unwrap();
            let alloc_bound = alloc_prefetcher
                .complete_and_bind(&mut alloc_backend, src + 2, &req)
                .unwrap();
            assert_eq!(scratch.bound, alloc_bound);
        }
        assert_eq!(backend.submissions, alloc_backend.submissions);
        assert_eq!(prefetcher.metrics(), alloc_prefetcher.metrics());
        assert_eq!(scratch.plan.deduped_blocks.capacity(), cap_dedup);
        assert_eq!(scratch.plan.nvme_misses.capacity(), cap_miss);
        assert_eq!(scratch.bound.bound_misses.capacity(), cap_bound);
        assert_eq!(scratch.bound.exact_fallback_misses.capacity(), cap_fallback);
        assert_eq!(
            prefetcher
                .slot_entries
                .iter()
                .map(Vec::capacity)
                .collect::<Vec<_>>(),
            slot_caps
        );
        assert!(
            !prefetcher
                .select_ahead_into(8, 10, &tracker, &[0], |_, _| false, &mut scratch)
                .unwrap()
        );
    }

    #[cfg(unix)]
    struct TempSpillDir(std::path::PathBuf);

    #[cfg(unix)]
    impl TempSpillDir {
        fn new(tag: &str) -> Self {
            use std::sync::atomic::{AtomicU64, Ordering};
            static SEQ: AtomicU64 = AtomicU64::new(0);
            let id = SEQ.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!(
                "fifi-kv-prefetch-{tag}-{}-{id}",
                std::process::id()
            ));
            let _ = std::fs::remove_dir_all(&path);
            use std::os::unix::fs::DirBuilderExt;
            std::fs::DirBuilder::new()
                .recursive(true)
                .mode(0o700)
                .create(&path)
                .expect("create temp spill dir");
            Self(path)
        }
    }

    #[cfg(unix)]
    impl Drop for TempSpillDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    #[cfg(unix)]
    fn write_test_spill_block(
        spill: &mut crate::family::step::dormant_stage::NvmeSpillFile,
        block_idx: usize,
        chunk_id: ChunkId,
        payload: &[u8],
    ) {
        use sha2::{Digest, Sha256};
        let digest: [u8; 32] = Sha256::digest(payload).into();
        spill
            .write_chunk(block_idx, chunk_id, 16, payload, &digest)
            .expect("write spill chunk");
    }

    #[cfg(unix)]
    #[test]
    fn nvme_spill_prefetch_backend_parity_drain_and_corruption() {
        use crate::family::expert_bank::host_tier::DirectIoRequest;
        use crate::family::step::dormant_stage::NvmeSpillFile;

        let dir = TempSpillDir::new("backend");
        let stride = 4096usize;
        let budget = SharedDiskBudget::partition(16 * 1024 * 1024, None, false);
        let mut spill = NvmeSpillFile::open_with_budget(
            &dir.0,
            1,
            stride,
            Some(8 * 1024 * 1024),
            Some(Arc::clone(&budget)),
            DirectIoRequest::DefaultOff,
        )
        .expect("open temp spill");

        let p1: Vec<u8> = (0..stride).map(|i| (i * 3 + 1) as u8).collect();
        let p2: Vec<u8> = (0..stride).map(|i| (i * 5 + 7) as u8).collect();
        let p3: Vec<u8> = (0..stride).map(|i| (i * 7 + 13) as u8).collect();
        write_test_spill_block(&mut spill, 1, cid(1), &p1);
        write_test_spill_block(&mut spill, 2, cid(2), &p2);
        write_test_spill_block(&mut spill, 3, cid(3), &p3);

        let mut tracker = seeded_tracker(6);
        tracker.mark_capped(1, cid(1));
        tracker.mark_capped(2, cid(2));
        tracker.mark_capped(3, cid(3));

        let cfg = PrefetchRingConfig {
            ring_slots: 2,
            max_blocks_per_layer: 4,
            producer: PrefetchProducerMode::PredictiveLeadOne,
        };
        let mut prefetcher = LayerAheadPrefetcher::new(cfg).expect("prefetcher");
        let mut backend = NvmeSpillPrefetchBackend::new(3).expect("backend");
        let mut scratch = PrefetchScratch::with_capacity(cfg.max_blocks_per_layer);
        let handle = spill.try_clone_read_handle().expect("clone handle");
        backend.cache_handle(1, handle.clone());

        // Block 1 is treated as RAM-resident and excluded from NVMe submission.
        let has_plan = prefetcher
            .select_ahead_into(0, 3, &tracker, &[1, 2], |b, _| b == 1, &mut scratch)
            .expect("select_ahead");
        assert!(has_plan);
        assert_eq!(scratch.plan.ram_hits, 1);
        assert_eq!(scratch.plan.nvme_misses, vec![(2, cid(2))]);
        let plan = spill.prepare_blocks_batch(&scratch.plan.nvme_misses);
        backend
            .stage_layer_plan(1, handle.clone(), spill.shared_budget_arc(), plan)
            .expect("stage plan");
        prefetcher
            .submit_missing_from_scratch(&mut backend, &scratch)
            .expect("submit");

        // Give the background worker time to complete, then verify exact bytes and stats.
        std::thread::sleep(std::time::Duration::from_millis(25));
        prefetcher
            .complete_and_bind_into(&mut backend, 1, &[(2, cid(2))], &mut scratch)
            .expect("complete");
        assert_eq!(scratch.bound.bound_misses, vec![2]);
        assert!(scratch.bound.exact_fallback_misses.is_empty());
        let completed = backend.take_completed_blocks(1);
        assert_eq!(completed.len(), 1);
        let (vt, bytes) = completed.get(&(2, cid(2))).expect("block 2 present");
        assert_eq!(*vt, 16);
        assert_eq!(bytes.as_slice(), p2.as_slice());
        drop(completed);
        let stats = backend.take_pending_stats();
        assert_eq!(stats.len(), 1);
        assert_eq!(stats[0].0, 1);
        assert_eq!(stats[0].1[0].logical_read_bytes, stride as u64);

        // Drain clears an occupied slot cleanly without dropping pending reads.
        assert!(
            prefetcher
                .select_ahead_into(0, 3, &tracker, &[1], |_, _| false, &mut scratch)
                .expect("select drain")
        );
        let plan_d = spill.prepare_blocks_batch(&scratch.plan.nvme_misses);
        backend
            .stage_layer_plan(1, handle.clone(), spill.shared_budget_arc(), plan_d)
            .expect("stage drain");
        prefetcher
            .submit_missing_from_scratch(&mut backend, &scratch)
            .expect("submit drain");
        assert_eq!(prefetcher.drain_all(&mut backend).expect("drain"), 1);
        backend.clear_completed();
        assert_eq!(prefetcher.in_flight_count(), 0);
        assert!(backend.take_completed_blocks(1).is_empty());

        // Corrupt block 3 triggers Checkpoint error and records purge metadata.
        assert!(spill.corrupt_slot_for_test(3, cid(3)));
        assert!(
            prefetcher
                .select_ahead_into(0, 3, &tracker, &[3], |_, _| false, &mut scratch)
                .expect("select corrupt")
        );
        let plan_c = spill.prepare_blocks_batch(&scratch.plan.nvme_misses);
        backend
            .stage_layer_plan(1, handle, spill.shared_budget_arc(), plan_c)
            .expect("stage corrupt");
        prefetcher
            .submit_missing_from_scratch(&mut backend, &scratch)
            .expect("submit corrupt");
        let err = prefetcher
            .complete_and_bind_into(&mut backend, 1, &[(3, cid(3))], &mut scratch)
            .expect_err("corrupt block must fail");
        let err_msg = format!("{err:?}");
        assert!(
            err_msg.contains("sha256")
                || err_msg.contains("digest")
                || err_msg.contains("verification")
        );
        let failures = backend.take_pending_failures();
        assert_eq!(failures.len(), 1);
        assert_eq!(failures[0].target_layer, 1);
        assert_eq!(failures[0].bad_cids, vec![cid(3)]);
        spill.purge_failed_batch(&failures[0].plan, failures[0].bad_cids.clone());
        assert!(!spill.contains(3, cid(3)));
    }

    #[cfg(unix)]
    #[test]
    fn nvme_spill_prefetch_backend_propagates_shared_io_uring_and_recovers() {
        use crate::family::expert_bank::host_tier::DirectIoRequest;
        use crate::family::step::dormant_stage::NvmeSpillFile;

        let dir = TempSpillDir::new("backend-uring");
        let stride = 4096usize;
        let budget = SharedDiskBudget::partition(16 * 1024 * 1024, None, false);
        let mut spill = NvmeSpillFile::open_with_budget(
            &dir.0,
            1,
            stride,
            Some(8 * 1024 * 1024),
            Some(Arc::clone(&budget)),
            DirectIoRequest::OptIn,
        )
        .expect("open temp spill");
        let p0: Vec<u8> = (0..stride).map(|i| (i * 11 + 3) as u8).collect();
        let p1: Vec<u8> = (0..stride).map(|i| (i * 13 + 5) as u8).collect();
        write_test_spill_block(&mut spill, 0, cid(10), &p0);
        write_test_spill_block(&mut spill, 1, cid(11), &p1);

        let disabled_handle = spill.try_clone_read_handle().expect("disabled handle");
        assert!(!disabled_handle.has_io_uring());

        let uring_active = spill.enable_io_uring_for_test();
        let handle = spill.try_clone_read_handle().expect("uring handle");
        assert_eq!(handle.has_io_uring(), uring_active);
        assert_eq!(handle.has_io_uring(), spill.io_uring_report().active);

        let mut tracker = seeded_tracker(4);
        tracker.mark_capped(0, cid(10));
        tracker.mark_capped(1, cid(11));

        let cfg = PrefetchRingConfig {
            ring_slots: 2,
            max_blocks_per_layer: 4,
            producer: PrefetchProducerMode::PredictiveLeadOne,
        };
        let mut prefetcher = LayerAheadPrefetcher::new(cfg).expect("prefetcher");
        let mut backend = NvmeSpillPrefetchBackend::new(2).expect("backend");
        let mut scratch = PrefetchScratch::with_capacity(cfg.max_blocks_per_layer);
        backend.cache_handle(1, handle.clone());

        assert!(
            prefetcher
                .select_ahead_into(0, 2, &tracker, &[0, 1], |_, _| false, &mut scratch)
                .expect("select_ahead")
        );
        let plan = spill.prepare_blocks_batch(&scratch.plan.nvme_misses);
        backend
            .stage_layer_plan(1, handle.clone(), spill.shared_budget_arc(), plan)
            .expect("stage plan");
        prefetcher
            .submit_missing_from_scratch(&mut backend, &scratch)
            .expect("submit");
        prefetcher
            .complete_and_bind_into(&mut backend, 1, &[(0, cid(10)), (1, cid(11))], &mut scratch)
            .expect("complete");
        let completed = backend.take_completed_blocks(1);
        assert_eq!(completed.len(), 2);
        assert_eq!(completed.get(&(0, cid(10))).unwrap().0, 16);
        assert_eq!(
            completed.get(&(0, cid(10))).unwrap().1.as_slice(),
            p0.as_slice()
        );
        assert_eq!(
            completed.get(&(1, cid(11))).unwrap().1.as_slice(),
            p1.as_slice()
        );
        drop(completed);
        let stats = backend.take_pending_stats();
        assert_eq!(stats.len(), 1);
        assert_eq!(stats[0].1[0].logical_read_bytes, (2 * stride) as u64);
        if uring_active {
            assert!(stats[0].1[0].direct_nvme_read_bytes >= (2 * stride) as u64);
            assert_eq!(stats[0].1[0].page_cache_read_bytes, 0);

            // Poisoning the shared ring mutex must fall back cleanly to synchronous pread.
            spill.poison_io_uring_for_test();
            assert!(
                prefetcher
                    .select_ahead_into(0, 2, &tracker, &[0], |_, _| false, &mut scratch)
                    .expect("select fallback")
            );
            let plan_fb = spill.prepare_blocks_batch(&scratch.plan.nvme_misses);
            backend
                .stage_layer_plan(1, handle, spill.shared_budget_arc(), plan_fb)
                .expect("stage fallback");
            prefetcher
                .submit_missing_from_scratch(&mut backend, &scratch)
                .expect("submit fallback");
            prefetcher
                .complete_and_bind_into(&mut backend, 1, &[(0, cid(10))], &mut scratch)
                .expect("complete fallback");
            let fb_done = backend.take_completed_blocks(1);
            assert_eq!(fb_done.len(), 1);
            assert_eq!(
                fb_done.get(&(0, cid(10))).unwrap().1.as_slice(),
                p0.as_slice()
            );
            drop(fb_done);
            let fb_stats = backend.take_pending_stats();
            assert_eq!(fb_stats.len(), 1);
            assert_eq!(fb_stats[0].1[0].logical_read_bytes, stride as u64);
        }
    }

    #[cfg(unix)]
    #[test]
    #[ignore = "measures reactive vs layer-ahead overlapped NVMe read latency"]
    fn nvme_spill_prefetch_overlap_bench() {
        use crate::family::expert_bank::host_tier::DirectIoRequest;
        use crate::family::step::dormant_stage::NvmeSpillFile;
        use std::time::{Duration, Instant};

        const LAYERS: usize = 8;
        const BLOCKS_PER_LAYER: usize = 8;
        const STRIDE: usize = 64 * 1024;
        let run_pass = |tag: &str, direct_req: DirectIoRequest, enable_uring: bool| {
            let dir = TempSpillDir::new(tag);
            let budget = SharedDiskBudget::partition(128 * 1024 * 1024, None, false);
            let mut spills: Vec<NvmeSpillFile> = (0..LAYERS)
                .map(|l| {
                    let mut s = NvmeSpillFile::open_with_budget(
                        &dir.0,
                        (l as u64) + 1,
                        STRIDE,
                        Some(16 * 1024 * 1024),
                        Some(Arc::clone(&budget)),
                        direct_req,
                    )
                    .expect("open bench spill");
                    for b in 0..BLOCKS_PER_LAYER {
                        let payload = vec![(l * 17 + b) as u8; STRIDE];
                        write_test_spill_block(&mut s, b, cid((l * 16 + b) as u8), &payload);
                    }
                    s
                })
                .collect();
            let uring_active = if enable_uring && spills[0].enable_io_uring_for_test() {
                let shared = spills[0]
                    .shared_uring_reader()
                    .expect("shared uring reader");
                spills[1..]
                    .iter_mut()
                    .all(|s| s.attach_shared_io_uring_for_test(&shared))
            } else {
                false
            };
            let direct_active = spills[0].direct_io_report().active;
            let trackers: Vec<DormantBlockTracker> = (0..LAYERS)
                .map(|l| {
                    let mut t = seeded_tracker(BLOCKS_PER_LAYER);
                    for b in 0..BLOCKS_PER_LAYER {
                        t.mark_capped(b, cid((l * 16 + b) as u8));
                    }
                    t
                })
                .collect();
            let picked: Vec<usize> = (0..BLOCKS_PER_LAYER).collect();
            let compute_delay = Duration::from_millis(2);

            let t_reactive = Instant::now();
            for (l, spill) in spills.iter_mut().enumerate() {
                std::thread::sleep(compute_delay);
                let reqs: Vec<(usize, ChunkId)> = (0..BLOCKS_PER_LAYER)
                    .map(|b| (b, cid((l * 16 + b) as u8)))
                    .collect();
                let got = spill.read_blocks_batch(&reqs).expect("reactive read");
                assert_eq!(got.len(), BLOCKS_PER_LAYER);
            }
            let reactive_ms = t_reactive.elapsed().as_secs_f64() * 1000.0;

            let cfg = PrefetchRingConfig {
                ring_slots: 2,
                max_blocks_per_layer: BLOCKS_PER_LAYER,
                producer: PrefetchProducerMode::PredictiveLeadOne,
            };
            let mut prefetcher = LayerAheadPrefetcher::new(cfg).expect("prefetcher");
            let mut backend = NvmeSpillPrefetchBackend::new(LAYERS).expect("backend");
            let mut scratch = PrefetchScratch::with_capacity(BLOCKS_PER_LAYER);
            let t_ahead = Instant::now();
            for l in 0..LAYERS {
                let reqs: Vec<(usize, ChunkId)> = (0..BLOCKS_PER_LAYER)
                    .map(|b| (b, cid((l * 16 + b) as u8)))
                    .collect();
                prefetcher
                    .complete_and_bind_into(&mut backend, l, &reqs, &mut scratch)
                    .expect("complete");
                if !scratch.bound.exact_fallback_misses.is_empty() {
                    let got = spills[l]
                        .read_blocks_batch(&scratch.bound.exact_fallback_misses)
                        .expect("fallback read");
                    assert_eq!(got.len(), scratch.bound.exact_fallback_misses.len());
                }
                if l + 1 < LAYERS
                    && prefetcher
                        .select_ahead_into(
                            l,
                            LAYERS,
                            &trackers[l + 1],
                            &picked,
                            |_, _| false,
                            &mut scratch,
                        )
                        .expect("select ahead")
                {
                    let plan = spills[l + 1].prepare_blocks_batch(&scratch.plan.nvme_misses);
                    let handle = backend.cached_handle(l + 1).unwrap_or_else(|| {
                        let h = spills[l + 1].try_clone_read_handle().expect("clone handle");
                        backend.cache_handle(l + 1, h.clone());
                        h
                    });
                    backend
                        .stage_layer_plan(l + 1, handle, spills[l + 1].shared_budget_arc(), plan)
                        .expect("stage");
                    prefetcher
                        .submit_missing_from_scratch(&mut backend, &scratch)
                        .expect("submit");
                }
                std::thread::sleep(compute_delay);
                let _ = backend.take_completed_blocks(l);
            }
            let ahead_ms = t_ahead.elapsed().as_secs_f64() * 1000.0;
            let m = prefetcher.metrics();
            eprintln!(
                "nvme_prefetch_bench[{tag}]: direct_io_active={direct_active} io_uring_active={uring_active} reactive_ms={reactive_ms:.3} ahead_ms={ahead_ms:.3} plan_hit_rate={:.3} overlap_fraction={:.3} late_waits={}",
                m.plan_hit_rate(),
                m.overlap_fraction(),
                m.late_waits
            );
        };
        run_pass("buffered-pread", DirectIoRequest::DefaultOff, false);
        run_pass("odirect-uring", DirectIoRequest::OptIn, true);
    }
}
