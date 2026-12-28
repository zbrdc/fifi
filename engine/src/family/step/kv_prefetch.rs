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
    not(test),
    allow(
        dead_code,
        reason = "staged shared layer-ahead KV prefetch contract until decode loop wires it"
    )
)]

use std::collections::BTreeSet;

use crate::EngError;
use crate::env_switch::{parse_auto_or_bool, parse_auto_or_bool_env};
use crate::family::step::dormant_stage::ChunkId;
use crate::sched::dormant_recall::{BlockResidency, DormantBlockTracker};

/// Opt-in environment variable for layer-ahead KV block prefetch during decode.
pub(crate) const KV_LAYER_AHEAD_PREFETCH_VAR: &str = "FIFI_KV_LAYER_AHEAD_PREFETCH";

fn rule(detail: impl Into<String>) -> EngError {
    EngError::BadRequest(format!("kv_prefetch: {}", detail.into()))
}

/// Parses an explicit `FIFI_KV_LAYER_AHEAD_PREFETCH` value (default off).
pub(crate) fn parse_layer_ahead_prefetch_value(raw: Option<&str>) -> Result<bool, EngError> {
    parse_auto_or_bool(KV_LAYER_AHEAD_PREFETCH_VAR, raw)
        .map(|opt| opt.unwrap_or(false))
        .map_err(EngError::BadRequest)
}

/// Reads `FIFI_KV_LAYER_AHEAD_PREFETCH` from the process environment (default off).
#[allow(
    dead_code,
    reason = "production env reader staged for decode-loop wiring"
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
    NativeLookahead { lead_layers: usize },
    /// Opt-in one-layer predictive lookahead with exact fallback on miss.
    PredictiveLeadOne,
    /// Opt-in reuse of prior-step `topk_store` selections with exact fallback on miss.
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
    pub(crate) const fn config(&self) -> &PrefetchRingConfig {
        &self.config
    }

    /// Returns accumulated telemetry counters.
    pub(crate) const fn metrics(&self) -> &PrefetchMetrics {
        &self.metrics
    }

    /// Returns the count of currently occupied ring slots.
    pub(crate) fn in_flight_count(&self) -> usize {
        self.slots.iter().filter(|slot| slot.is_some()).count()
    }

    /// Phase 1: deduplicates `picked_blocks` and separates hot, RAM, and true NVMe misses.
    ///
    /// Returns `Ok(None)` for target layers at or past `num_layers`.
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
                let result = (|| {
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
        assert!(err.to_string().contains("drain failure slot 0"));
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
}
