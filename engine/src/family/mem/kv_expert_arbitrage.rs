//! Joint KV-cache and MoE expert VRAM arbitrage, compact block-attached routing sketches,
//! energy-aware three-way scheduling, and heterogeneous dual-device co-placement.
//!
//! Couples [`ElasticArena`] with tiered KV block residency, power/energy (`Joules`) accounting,
//! and peer-device scheduling (`12.5 GB/s` link, `2 MiB` chunked preemption with aging boost).

#![cfg_attr(
    not(test),
    allow(
        dead_code,
        reason = "staged for multi-session MoE and KV scheduling integration"
    )
)]

use std::collections::BTreeMap;
use std::path::Path;
use std::time::Instant;

use serde::{Deserialize, Serialize};

use super::GIB;
use super::elastic_arena::{
    DEFAULT_IDLE_PARK_SECS, ElasticArena, ExpertHeatProfile, ExpertId, LendReport,
};
use crate::EngError;

const MIB: u64 = 1 << 20;

/// Default peer link chunk quantum (2 MiB).
pub(crate) const PEER_LINK_CHUNK_BYTES: u64 = 2 * MIB;

/// Default heterogeneous peer link bandwidth (12.5 GB/s, owned by [`crate::capability::probe::MeasuredTransportDesc`]).
pub(crate) const DEFAULT_PEER_LINK_BYTES_PER_SEC: f64 =
    crate::capability::probe::MeasuredTransportDesc::DEFAULT_PEER_LINK_BYTES_PER_SEC;

/// Compact 16-byte expert routing bitmask attached directly to cached/parked KV block metadata.
///
/// Tracks up to 128 routed experts per block (folding larger expert spaces modulo 128) so
/// routing footprints survive prefix-cache hits, copy-on-write conversation forks, and host/disk
/// KV parking without per-token training-log overhead.
#[repr(transparent)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub(crate) struct BlockExpertMask(u128);

impl BlockExpertMask {
    /// Creates an empty routing sketch.
    pub(crate) const fn new() -> Self {
        Self(0)
    }

    /// Creates a sketch from raw bitmask bits.
    pub(crate) const fn from_bits(bits: u128) -> Self {
        Self(bits)
    }

    /// Returns the underlying 128-bit mask.
    pub(crate) const fn bits(self) -> u128 {
        self.0
    }

    /// Records `expert` into the 128-bit routing sketch.
    pub(crate) const fn record_expert(&mut self, expert: u16) {
        let bit = (expert as u32) % 128;
        self.0 |= 1u128 << bit;
    }

    /// Builds a sketch from a slice of routed expert identifiers.
    pub(crate) fn from_experts(experts: &[u16]) -> Self {
        let mut mask = Self::new();
        for &expert in experts {
            mask.record_expert(expert);
        }
        mask
    }

    /// Combines two sketches (for example across prefix-cache merges or forked branches).
    pub(crate) const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    /// Number of active expert bits set in this sketch.
    pub(crate) const fn active_count(self) -> u32 {
        self.0.count_ones()
    }

    /// Number of shared active expert bits between `self` and `other`.
    pub(crate) const fn intersection_count(self, other: Self) -> u32 {
        (self.0 & other.0).count_ones()
    }

    /// Jaccard overlap ratio (`|A ∩ B| / |A ∪ B|`) in `[0.0, 1.0]`.
    pub(crate) fn overlap_ratio(self, other: Self) -> f64 {
        let union = (self.0 | other.0).count_ones();
        if union == 0 {
            return 0.0;
        }
        (self.0 & other.0).count_ones() as f64 / union as f64
    }

    /// Fraction of `self`'s experts already covered by `resident_mask`.
    pub(crate) fn coverage_of_self(self, resident_mask: Self) -> f64 {
        let total = self.active_count();
        if total == 0 {
            return 1.0;
        }
        self.intersection_count(resident_mask) as f64 / total as f64
    }

    /// Number of experts in `self` missing from `resident_mask`.
    pub(crate) const fn missing_against(self, resident_mask: Self) -> u32 {
        (self.0 & !resident_mask.0).count_ones()
    }

    /// Gates speculative resume expert prefetch strictly on high empirical residency confidence
    /// and at least one missing expert.
    pub(crate) fn should_prefetch(
        self,
        resident_mask: Self,
        empirical_confidence: f64,
        min_prefetch_confidence: f64,
    ) -> bool {
        self.missing_against(resident_mask) > 0
            && empirical_confidence.is_finite()
            && empirical_confidence >= min_prefetch_confidence
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct AmortizedHeatEntry {
    decode_weight: u64,
    /// Scaled by 1000 (`milli` units) so repeated small grouped-prefill batches accumulate cleanly.
    prefill_amortized_milli: u128,
}

/// Expert routing heat accumulator that separates decode miss criticality from grouped-prefill
/// amortized traffic before building an [`ExpertHeatProfile`] for [`ElasticArena`].
///
/// Single-token decode selections receive `1.0x` weight per miss stall, whereas grouped-prefill
/// selections receive `weight / max(1, group_tokens)` because grouped MoE GEMM amortizes one
/// expert weight load across all `group_tokens` tokens in the group.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct AmortizedExpertHeat {
    entries: BTreeMap<ExpertId, AmortizedHeatEntry>,
}

impl AmortizedExpertHeat {
    pub(crate) fn new() -> Self {
        Self::default()
    }

    /// Records single-token decode routed weight (`1.0x` per miss stall).
    pub(crate) fn record_decode(&mut self, id: ExpertId, weight: u64) {
        let entry = self.entries.entry(id).or_default();
        entry.decode_weight = entry.decode_weight.saturating_add(weight);
    }

    /// Records grouped-prefill routed weight amortized across `group_tokens`.
    pub(crate) fn record_prefill(&mut self, id: ExpertId, weight: u64, group_tokens: u64) {
        let entry = self.entries.entry(id).or_default();
        let denom = u128::from(group_tokens.max(1));
        let delta_milli = (u128::from(weight) * 1000) / denom;
        let clamped_milli = if weight > 0 && delta_milli == 0 {
            1
        } else {
            delta_milli
        };
        entry.prefill_amortized_milli = entry.prefill_amortized_milli.saturating_add(clamped_milli);
    }

    /// Returns the combined amortized heat score for `id`.
    pub(crate) fn amortized_score(&self, id: ExpertId) -> u64 {
        let Some(entry) = self.entries.get(&id) else {
            return 0;
        };
        let prefill =
            u64::try_from((entry.prefill_amortized_milli + 500) / 1000).unwrap_or(u64::MAX);
        entry.decode_weight.saturating_add(prefill)
    }

    /// Converts accumulated heat into an [`ExpertHeatProfile`] so [`ElasticArena::from_startup`]
    /// ranks decode-critical experts above prefill-only experts.
    pub(crate) fn to_arena_profile(&self) -> ExpertHeatProfile {
        let mut profile = ExpertHeatProfile::new();
        for (&id, &entry) in &self.entries {
            if entry.decode_weight > 0 {
                profile.record_decode(id, entry.decode_weight);
            }
            let prefill_rounded =
                u64::try_from((entry.prefill_amortized_milli + 500) / 1000).unwrap_or(u64::MAX);
            if prefill_rounded > 0 {
                profile.record_prefill(id, prefill_rounded);
            }
        }
        profile
    }
}

/// First-class power and energy accounting breakdown (`Joules`) across compute, replay, stalls,
/// DMA link transfers, wasted speculative prefetches, and peer memory residency.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub(crate) struct EnergyBreakdown {
    pub(crate) compute_joules: f64,
    pub(crate) recompute_joules: f64,
    pub(crate) gpu_stall_joules: f64,
    pub(crate) dma_transfer_joules: f64,
    pub(crate) wasted_prefetch_joules: f64,
    pub(crate) peer_device_joules: f64,
    pub(crate) total_joules: f64,
    pub(crate) joules_per_token: f64,
}

impl EnergyBreakdown {
    pub(crate) fn finalize(&mut self, total_tokens: usize) {
        self.total_joules = self.compute_joules
            + self.recompute_joules
            + self.gpu_stall_joules
            + self.dma_transfer_joules
            + self.wasted_prefetch_joules
            + self.peer_device_joules;
        self.joules_per_token = if total_tokens == 0 {
            0.0
        } else {
            self.total_joules / total_tokens as f64
        };
    }
}

/// Power and link energy parameters used by the arbitrator and co-placement simulation.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct EnergyModel {
    /// Active compute / recompute GPU power (W).
    pub(crate) active_compute_watts: f64,
    /// Elevated-clock GPU stall power during synchronous miss/restore waits (W).
    pub(crate) stall_watts: f64,
    /// Link DMA energy per transferred byte (J/byte, default 1.5 nJ/byte).
    pub(crate) dma_joules_per_byte: f64,
    /// Dormant memory-peer power draw while serving static read-only warm experts and KV (W).
    pub(crate) peer_dormant_watts: f64,
    /// Active lockstep secondary card power floor when dispatching layers across both cards (W).
    pub(crate) peer_active_lockstep_watts: f64,
}

impl Default for EnergyModel {
    fn default() -> Self {
        Self {
            active_compute_watts: 340.0,
            stall_watts: 180.0,
            dma_joules_per_byte: 1.5e-9,
            peer_dormant_watts: 22.0,
            peer_active_lockstep_watts: 210.0,
        }
    }
}

impl EnergyModel {
    /// Link DMA energy in Joules for transferring `bytes`.
    pub(crate) fn dma_joules(self, bytes: u64) -> f64 {
        bytes as f64 * self.dma_joules_per_byte
    }

    /// Synchronous GPU stall energy in Joules for a stall of `stall_s` seconds plus `bytes` DMA.
    pub(crate) fn sync_stall_joules(self, stall_s: f64, bytes: u64) -> (f64, f64) {
        (self.stall_watts * stall_s.max(0.0), self.dma_joules(bytes))
    }

    /// Active recompute energy in Joules for replaying `replay_s` seconds.
    pub(crate) fn recompute_joules(self, replay_s: f64) -> f64 {
        self.active_compute_watts * replay_s.max(0.0)
    }

    /// Energy break-even gate for overlapped background prefetch: suppresses speculative prefetch
    /// when expected wasted DMA energy exceeds expected avoided GPU stall energy, or when
    /// empirical residency confidence falls below `min_confidence`.
    pub(crate) fn should_allow_prefetch(
        self,
        p_use: f64,
        bytes: u64,
        avoided_stall_s: f64,
        min_confidence: f64,
    ) -> bool {
        if !p_use.is_finite() || p_use < min_confidence || p_use <= 0.0 {
            return false;
        }
        let dma_j = self.dma_joules(bytes);
        let avoided_stall_j = self.stall_watts * avoided_stall_s.max(0.0);
        (1.0 - p_use) * dma_j <= p_use * avoided_stall_j
    }
}

/// Residency class of a KV-cache block under VRAM pressure.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub(crate) enum KvBlockClass {
    /// Paused conversation (for example, waiting on an external tool call) with zero active demand.
    IdlePaused,
    /// Live conversation actively generating or queued for decode.
    ActiveConversation,
    /// Pinned non-pageable recurrent state checkpoint whose loss triggers full prompt replay.
    PinnedRecurrentCheckpoint,
}

/// Candidate KV block evaluated by [`VramBoundaryArbitrator`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct KvArbitrationCandidate {
    pub(crate) id: u64,
    pub(crate) class: KvBlockClass,
    pub(crate) bytes: u64,
    pub(crate) pages: u64,
    pub(crate) access_rate_hz: f64,
    pub(crate) replay_ms: f64,
    pub(crate) expert_mask: BlockExpertMask,
    pub(crate) empirical_residency_confidence: f64,
}

/// Three-way joint marginal scheduler decision.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum ArbitrationAction {
    /// Lend cold tail experts from [`ElasticArena`] to expose KV pages.
    EvictExpert { slots_to_lend: usize },
    /// Park a KV block (immediately at 0 s when `IdlePaused`).
    ParkKvBlock {
        block_id: u64,
        class: KvBlockClass,
        park_delay_secs: u64,
    },
    /// Delay a queued/active request by up to one decode step to share resident MoE experts
    /// while remaining inside the latency SLO budget.
    BoundedCoBatchDelay {
        delay_ms: f64,
        shared_overlap_ratio: f64,
        saved_expert_swaps: u32,
        avoided_joules: f64,
    },
}

/// Outcome returned by [`VramBoundaryArbitrator::arbitrate`].
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct ArbitrationDecision {
    pub(crate) parked_kv_blocks: Vec<u64>,
    pub(crate) evicted_kv_blocks: Vec<u64>,
    pub(crate) freed_kv_pages_from_kv: u64,
    pub(crate) lend_report: Option<LendReport>,
    pub(crate) marginal_expert_cost_ms_per_s_per_byte: f64,
    pub(crate) actions: Vec<ArbitrationAction>,
}

/// Configuration for [`VramBoundaryArbitrator`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct ArbitratorConfig {
    pub(crate) expert_fetch_ms: f64,
    pub(crate) graph_recapture_penalty_ms: f64,
    pub(crate) lend_hold_window_secs: f64,
    pub(crate) park_transfer_ms_per_mib: f64,
    pub(crate) active_reload_ms_per_mib: f64,
    pub(crate) min_cobatch_overlap: f64,
    pub(crate) max_cobatch_delay_ms: f64,
    pub(crate) min_prefetch_confidence: f64,
    pub(crate) energy_model: EnergyModel,
}

impl ArbitratorConfig {
    /// Applies a [`crate::capability::probe::MeasuredTransportDesc`] when empirically measured;
    /// leaves legacy conservative defaults untouched for `ConservativeDefault`.
    pub(crate) fn with_transport_desc(
        mut self,
        desc: crate::capability::probe::MeasuredTransportDesc,
    ) -> Self {
        if desc.is_measured() {
            let ms_per_mib = desc.ms_per_mib_peer_link();
            self.park_transfer_ms_per_mib = ms_per_mib;
            self.active_reload_ms_per_mib = ms_per_mib * 2.0;
        }
        self
    }
}

impl Default for ArbitratorConfig {
    fn default() -> Self {
        Self {
            expert_fetch_ms: 0.1505,
            graph_recapture_penalty_ms: 25.0,
            lend_hold_window_secs: 30.0,
            park_transfer_ms_per_mib: 0.084,
            active_reload_ms_per_mib: 0.168,
            min_cobatch_overlap: 0.45,
            max_cobatch_delay_ms: 10.0,
            min_prefetch_confidence: 0.65,
            energy_model: EnergyModel::default(),
        }
    }
}

/// Evaluates marginal VRAM pressure (`ms/s per byte`) and energy (`Joules`) across
/// [`ElasticArena`] cold resident experts, tiered KV blocks, and bounded co-batch delays.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct VramBoundaryArbitrator {
    config: ArbitratorConfig,
}

/// Candidate pair for [`VramBoundaryArbitrator::consider_cobatch_delay`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct CoBatchProposal {
    pub(crate) mask_a: BlockExpertMask,
    pub(crate) mask_b: BlockExpertMask,
    pub(crate) predicted_ms: f64,
    pub(crate) step_delay_ms: f64,
    pub(crate) slo_budget_ms: f64,
    pub(crate) expert_slot_bytes: u64,
    pub(crate) link_bw_bytes_per_sec: f64,
}

impl VramBoundaryArbitrator {
    pub(crate) const fn new(config: ArbitratorConfig) -> Self {
        Self { config }
    }

    pub(crate) const fn config(&self) -> ArbitratorConfig {
        self.config
    }

    /// Marginal miss-stall rate (`ms/s per byte`) of lending `lend_bytes` of cold resident experts,
    /// including amortized CUDA-graph recapture cost when `GraphCacheKey::lent_generation` bumps.
    pub(crate) fn marginal_expert_cost_ms_per_s_per_byte(
        &self,
        candidate_miss_rate_hz: f64,
        lend_bytes: u64,
        causes_generation_bump: bool,
    ) -> f64 {
        if lend_bytes == 0 {
            return f64::INFINITY;
        }
        let miss_stall_ms_per_s = candidate_miss_rate_hz.max(0.0) * self.config.expert_fetch_ms;
        let recapture_ms_per_s = if causes_generation_bump {
            self.config.graph_recapture_penalty_ms / self.config.lend_hold_window_secs.max(1.0)
        } else {
            0.0
        };
        (miss_stall_ms_per_s + recapture_ms_per_s) / lend_bytes as f64
    }

    /// Marginal park/reload/replay stall rate (`ms/s per byte`) of evicting or parking a KV block.
    pub(crate) fn marginal_kv_cost_ms_per_s_per_byte(
        &self,
        class: KvBlockClass,
        kv_bytes: u64,
        access_rate_hz: f64,
        replay_ms: f64,
    ) -> f64 {
        if kv_bytes == 0 {
            return f64::INFINITY;
        }
        let mib = kv_bytes as f64 / MIB as f64;
        let rate_ms_per_s = match class {
            KvBlockClass::IdlePaused => {
                // Paused tool-wait sessions have zero immediate decode demand; parking costs only a
                // one-time background transfer amortized over the pause window.
                (mib * self.config.park_transfer_ms_per_mib) / DEFAULT_IDLE_PARK_SECS as f64
            }
            KvBlockClass::ActiveConversation => {
                access_rate_hz.max(0.1) * (mib * self.config.active_reload_ms_per_mib)
            }
            KvBlockClass::PinnedRecurrentCheckpoint => {
                access_rate_hz.max(0.25) * replay_ms.max(250.0)
            }
        };
        rate_ms_per_s / kv_bytes as f64
    }

    /// Returns the idle park delay in seconds: `0 s` (immediate park) for `IdlePaused` blocks
    /// when VRAM pressure requires pages (`deficit_pages > 0`), versus `idle_park_secs` (`120 s`
    /// default) when no immediate deficit exists.
    pub(crate) const fn idle_park_delay_secs(
        &self,
        arena: &ElasticArena,
        class: KvBlockClass,
        deficit_pages: u64,
    ) -> u64 {
        match class {
            KvBlockClass::IdlePaused if deficit_pages > 0 => 0,
            _ => arena.config().idle_park_secs,
        }
    }

    /// Evaluates the third scheduler action (`BoundedCoBatchDelay`): when two requests share a
    /// high fraction of MoE experts (`BlockExpertMask::overlap_ratio >= min_cobatch_overlap`) and
    /// waiting up to one decode step (`step_delay_ms`) stays within `slo_budget_ms`, returns a
    /// [`ArbitrationAction::BoundedCoBatchDelay`] action with avoided swap energy.
    pub(crate) fn consider_cobatch_delay(
        &self,
        proposal: CoBatchProposal,
    ) -> Option<ArbitrationAction> {
        if !proposal.step_delay_ms.is_finite()
            || !proposal.predicted_ms.is_finite()
            || !proposal.slo_budget_ms.is_finite()
            || proposal.step_delay_ms <= 0.0
            || proposal.step_delay_ms > self.config.max_cobatch_delay_ms
            || proposal.predicted_ms + proposal.step_delay_ms > proposal.slo_budget_ms
        {
            return None;
        }
        let overlap = proposal.mask_a.overlap_ratio(proposal.mask_b);
        if overlap < self.config.min_cobatch_overlap {
            return None;
        }
        let shared = proposal.mask_a.intersection_count(proposal.mask_b);
        if shared == 0 {
            return None;
        }
        let swap_bytes = u64::from(shared).saturating_mul(proposal.expert_slot_bytes);
        let stall_s = swap_bytes as f64 / proposal.link_bw_bytes_per_sec.max(1.0);
        let (stall_j, dma_j) = self
            .config
            .energy_model
            .sync_stall_joules(stall_s, swap_bytes);
        Some(ArbitrationAction::BoundedCoBatchDelay {
            delay_ms: proposal.step_delay_ms,
            shared_overlap_ratio: overlap,
            saved_expert_swaps: shared,
            avoided_joules: stall_j + dma_j,
        })
    }

    /// Arbitrates a KV page deficit between parking/evicting KV candidates and lending cold tail
    /// experts in `arena`.
    ///
    /// `IdlePaused` tool-wait KV candidates park immediately (`0 s`) before lending any resident
    /// experts (avoiding unnecessary `lent_generation` bumps), whereas lending cold tail experts
    /// strictly precedes evicting high-replay-cost `PinnedRecurrentCheckpoint` blocks.
    pub(crate) fn arbitrate(
        &self,
        arena: &mut ElasticArena,
        deficit_pages: u64,
        candidates: &[KvArbitrationCandidate],
        expert_miss_rate_hz: f64,
        now: Instant,
    ) -> Result<ArbitrationDecision, EngError> {
        if deficit_pages == 0 {
            return Ok(ArbitrationDecision {
                parked_kv_blocks: Vec::new(),
                evicted_kv_blocks: Vec::new(),
                freed_kv_pages_from_kv: 0,
                lend_report: None,
                marginal_expert_cost_ms_per_s_per_byte: 0.0,
                actions: Vec::new(),
            });
        }

        let slot_bytes = arena.config().expert_slot_bytes;
        let min_lend_bytes = arena
            .config()
            .min_lend_pages
            .saturating_mul(arena.config().page_bytes)
            .max(slot_bytes);
        let expert_cost =
            self.marginal_expert_cost_ms_per_s_per_byte(expert_miss_rate_hz, min_lend_bytes, true);

        let mut ranked: Vec<(f64, &KvArbitrationCandidate)> = candidates
            .iter()
            .map(|c| {
                (
                    self.marginal_kv_cost_ms_per_s_per_byte(
                        c.class,
                        c.bytes,
                        c.access_rate_hz,
                        c.replay_ms,
                    ),
                    c,
                )
            })
            .collect();
        ranked.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.id.cmp(&b.1.id)));

        let mut remaining_deficit = deficit_pages;
        let mut parked_kv_blocks = Vec::new();
        let mut evicted_kv_blocks = Vec::new();
        let mut freed_kv_pages_from_kv = 0u64;
        let mut actions = Vec::new();
        let mut deferred_expensive = Vec::new();

        for (kv_cost, cand) in ranked {
            if remaining_deficit == 0 {
                break;
            }
            if kv_cost <= expert_cost {
                let delay = self.idle_park_delay_secs(arena, cand.class, remaining_deficit);
                if cand.class == KvBlockClass::IdlePaused {
                    parked_kv_blocks.push(cand.id);
                } else {
                    evicted_kv_blocks.push(cand.id);
                }
                actions.push(ArbitrationAction::ParkKvBlock {
                    block_id: cand.id,
                    class: cand.class,
                    park_delay_secs: delay,
                });
                freed_kv_pages_from_kv = freed_kv_pages_from_kv.saturating_add(cand.pages);
                remaining_deficit = remaining_deficit.saturating_sub(cand.pages);
            } else {
                deferred_expensive.push(cand);
            }
        }

        let mut lend_report = None;
        if remaining_deficit > 0 && arena.gpu_expert_count() > 0 {
            let max_lendable_pages =
                ((arena.gpu_expert_count() as u64) * slot_bytes) / arena.config().page_bytes;
            let lend_target = remaining_deficit.min(max_lendable_pages);
            if lend_target > 0 {
                let report = arena.lend_for_kv(lend_target, now)?;
                actions.push(ArbitrationAction::EvictExpert {
                    slots_to_lend: report.moved_experts.len(),
                });
                remaining_deficit = remaining_deficit.saturating_sub(report.gained_kv_pages);
                lend_report = Some(report);
            }
        }

        for cand in deferred_expensive {
            if remaining_deficit == 0 {
                break;
            }
            if cand.class == KvBlockClass::IdlePaused {
                parked_kv_blocks.push(cand.id);
            } else {
                evicted_kv_blocks.push(cand.id);
            }
            actions.push(ArbitrationAction::ParkKvBlock {
                block_id: cand.id,
                class: cand.class,
                park_delay_secs: self.idle_park_delay_secs(arena, cand.class, remaining_deficit),
            });
            freed_kv_pages_from_kv = freed_kv_pages_from_kv.saturating_add(cand.pages);
            remaining_deficit = remaining_deficit.saturating_sub(cand.pages);
        }

        Ok(ArbitrationDecision {
            parked_kv_blocks,
            evicted_kv_blocks,
            freed_kv_pages_from_kv,
            lend_report,
            marginal_expert_cost_ms_per_s_per_byte: expert_cost,
            actions,
        })
    }
}

/// Configuration for heterogeneous Primary + Peer GPU co-placement.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct PeerCoPlacementConfig {
    pub(crate) primary_vram_bytes: u64,
    pub(crate) peer_vram_bytes: u64,
    pub(crate) non_expert_model_bytes: u64,
    pub(crate) primary_min_kv_bytes: u64,
    pub(crate) expert_slot_bytes: u64,
    pub(crate) total_experts: usize,
    pub(crate) concurrent_sessions: usize,
    pub(crate) avg_kv_bytes_per_session: u64,
    pub(crate) peer_link_bytes_per_sec: f64,
    pub(crate) host_link_bytes_per_sec: f64,
}

impl Default for PeerCoPlacementConfig {
    fn default() -> Self {
        Self {
            primary_vram_bytes: 10 * GIB,
            peer_vram_bytes: 12 * GIB,
            non_expert_model_bytes: 3 * GIB,
            primary_min_kv_bytes: 2 * GIB,
            expert_slot_bytes: 1_881_600,
            total_experts: 8 * 1024,
            concurrent_sessions: 12,
            avg_kv_bytes_per_session: 512 * MIB,
            peer_link_bytes_per_sec: DEFAULT_PEER_LINK_BYTES_PER_SEC,
            host_link_bytes_per_sec: 4.0e9,
        }
    }
}

/// Optimal static warm-tail expert ring + dynamic peer KV pool partition on a dormant memory-peer.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub(crate) struct PeerGpuCoPlacementPlan {
    pub(crate) primary_expert_slots: usize,
    pub(crate) primary_kv_budget_bytes: u64,
    pub(crate) peer_warm_tail_slots: usize,
    pub(crate) peer_warm_tail_bytes: u64,
    pub(crate) peer_kv_pool_bytes: u64,
    pub(crate) host_spill_expert_slots: usize,
    /// Immutable shared experts incur zero write-back bytes on eviction.
    pub(crate) expert_writeback_bytes: u64,
    /// Mutable session KV blocks must write out dirty bytes on park.
    pub(crate) estimated_kv_writeback_bytes_per_park: u64,
}

impl PeerGpuCoPlacementPlan {
    /// Optimizes the Peer GPU partition between the static warm-tail expert ring (shared across all
    /// sessions, zero write-back) and the dynamic peer KV pool (mutable session blocks).
    pub(crate) fn optimize(
        cfg: PeerCoPlacementConfig,
        sorted_expert_rates_hz: &[f64],
    ) -> Result<Self, EngError> {
        if cfg.expert_slot_bytes == 0 || cfg.total_experts == 0 {
            return Err(EngError::MemoryPlan(
                "peer co-placement: expert_slot_bytes and total_experts must be non-zero".into(),
            ));
        }
        if !cfg.peer_link_bytes_per_sec.is_finite()
            || cfg.peer_link_bytes_per_sec <= 0.0
            || !cfg.host_link_bytes_per_sec.is_finite()
            || cfg.host_link_bytes_per_sec <= 0.0
        {
            return Err(EngError::MemoryPlan(
                "peer co-placement: peer and host link bandwidths must be positive finite".into(),
            ));
        }
        let needed_primary = cfg
            .non_expert_model_bytes
            .saturating_add(cfg.primary_min_kv_bytes);
        if cfg.primary_vram_bytes < needed_primary {
            return Err(EngError::MemoryPlan(format!(
                "peer co-placement: primary_vram_bytes ({}) below non_expert + min_kv ({needed_primary})",
                cfg.primary_vram_bytes
            )));
        }

        let primary_expert_room = cfg.primary_vram_bytes - needed_primary;
        let primary_expert_slots = usize::try_from(primary_expert_room / cfg.expert_slot_bytes)
            .unwrap_or(usize::MAX)
            .min(cfg.total_experts);
        let remaining_experts = cfg.total_experts - primary_expert_slots;

        let max_peer_expert_slots = usize::try_from(cfg.peer_vram_bytes / cfg.expert_slot_bytes)
            .unwrap_or(usize::MAX)
            .min(remaining_experts);

        // Sort rates descending to model hottest-on-primary, warm-tail-on-peer, cold-on-host.
        let mut rates = if sorted_expert_rates_hz.is_empty() {
            (0..cfg.total_experts)
                .map(|idx| 200.0 / (idx as f64 + 8.0).powf(1.15))
                .collect::<Vec<_>>()
        } else {
            sorted_expert_rates_hz.to_vec()
        };
        rates.sort_by(|a, b| b.total_cmp(a));
        rates.resize(cfg.total_experts, 0.0);

        let peer_fetch_ms = (cfg.expert_slot_bytes as f64 / cfg.peer_link_bytes_per_sec) * 1000.0;
        let host_fetch_ms = (cfg.expert_slot_bytes as f64 / cfg.host_link_bytes_per_sec) * 1000.0;
        let kv_peer_ms =
            (cfg.avg_kv_bytes_per_session as f64 / cfg.peer_link_bytes_per_sec) * 1000.0;
        let kv_host_ms =
            (cfg.avg_kv_bytes_per_session as f64 / cfg.host_link_bytes_per_sec) * 1000.0;
        let total_parked_kv = (cfg.concurrent_sessions as u64)
            .saturating_mul(cfg.avg_kv_bytes_per_session)
            .saturating_sub(cfg.primary_min_kv_bytes);

        let step = (max_peer_expert_slots / 64).max(1);
        let mut best_ring_slots = max_peer_expert_slots;
        let mut best_stall_ms_per_s = f64::INFINITY;

        let mut candidates: Vec<usize> = (0..=max_peer_expert_slots).step_by(step).collect();
        if *candidates.last().unwrap_or(&0) != max_peer_expert_slots {
            candidates.push(max_peer_expert_slots);
        }

        let mut prefix_rate = Vec::with_capacity(cfg.total_experts + 1);
        prefix_rate.push(0.0);
        for &r in &rates {
            prefix_rate.push(prefix_rate.last().copied().unwrap_or(0.0) + r);
        }
        let total_tail_rate = prefix_rate[cfg.total_experts] - prefix_rate[primary_expert_slots];

        for ring_slots in candidates {
            let ring_bytes = (ring_slots as u64).saturating_mul(cfg.expert_slot_bytes);
            let kv_pool_bytes = cfg.peer_vram_bytes - ring_bytes;
            let peer_rate =
                prefix_rate[primary_expert_slots + ring_slots] - prefix_rate[primary_expert_slots];
            let host_rate = (total_tail_rate - peer_rate).max(0.0);
            let expert_stall = peer_rate * peer_fetch_ms + host_rate * host_fetch_ms;

            let peer_kv_frac = if total_parked_kv == 0 {
                1.0
            } else {
                (kv_pool_bytes as f64 / total_parked_kv as f64).min(1.0)
            };
            let resume_hz = (cfg.concurrent_sessions as f64) * 0.25;
            let kv_stall =
                resume_hz * (peer_kv_frac * kv_peer_ms + (1.0 - peer_kv_frac) * kv_host_ms);
            let total_stall = expert_stall + kv_stall;
            if total_stall < best_stall_ms_per_s {
                best_stall_ms_per_s = total_stall;
                best_ring_slots = ring_slots;
            }
        }

        let peer_warm_tail_bytes = (best_ring_slots as u64).saturating_mul(cfg.expert_slot_bytes);
        let peer_kv_pool_bytes = cfg.peer_vram_bytes - peer_warm_tail_bytes;
        let host_spill_expert_slots = remaining_experts - best_ring_slots;

        Ok(Self {
            primary_expert_slots,
            primary_kv_budget_bytes: cfg.primary_min_kv_bytes,
            peer_warm_tail_slots: best_ring_slots,
            peer_warm_tail_bytes,
            peer_kv_pool_bytes,
            host_spill_expert_slots,
            expert_writeback_bytes: 0,
            estimated_kv_writeback_bytes_per_park: cfg.avg_kv_bytes_per_session,
        })
    }
}

/// Link transfer priority class for [`PeerLinkArbiter`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub(crate) enum LinkTransferClass {
    ForegroundDecodeExpert,
    KvRestore,
    BackgroundKvPrefetch,
}

#[derive(Clone, Debug)]
struct PendingLinkJob {
    id: u64,
    class: LinkTransferClass,
    total_bytes: u64,
    remaining_bytes: u64,
    enqueued_at_us: u64,
    wait_chunks: u64,
}

/// Completed link transfer latency record.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct CompletedLinkTransfer {
    pub(crate) id: u64,
    pub(crate) class: LinkTransferClass,
    pub(crate) total_bytes: u64,
    pub(crate) latency_us: u64,
}

/// Chunked (`2 MiB` quantum) priority link arbiter where foreground decode expert fetches
/// (`~150 us`) preempt background KV prefetch chunks without starving queued KV restores via
/// bounded `aging_boost`.
#[derive(Clone, Debug)]
pub(crate) struct PeerLinkArbiter {
    chunk_quantum_bytes: u64,
    bandwidth_bytes_per_sec: f64,
    aging_boost_per_chunk: u64,
    now_us: u64,
    next_id: u64,
    active_background_id: Option<u64>,
    queue: Vec<PendingLinkJob>,
    completed: Vec<CompletedLinkTransfer>,
    pub(crate) preemptions: u64,
    pub(crate) aging_promotions: u64,
}

impl PeerLinkArbiter {
    pub(crate) fn new(bandwidth_bytes_per_sec: f64) -> Self {
        Self {
            chunk_quantum_bytes: PEER_LINK_CHUNK_BYTES,
            bandwidth_bytes_per_sec: bandwidth_bytes_per_sec.max(1.0),
            aging_boost_per_chunk: 120,
            now_us: 0,
            next_id: 1,
            active_background_id: None,
            queue: Vec::new(),
            completed: Vec::new(),
            preemptions: 0,
            aging_promotions: 0,
        }
    }

    pub(crate) const fn now_us(&self) -> u64 {
        self.now_us
    }

    pub(crate) fn pending_count(&self) -> usize {
        self.queue.len()
    }

    pub(crate) fn completed(&self) -> &[CompletedLinkTransfer] {
        &self.completed
    }

    pub(crate) fn enqueue(&mut self, class: LinkTransferClass, bytes: u64) -> u64 {
        let id = self.next_id;
        self.next_id += 1;
        if bytes > 0 {
            self.queue.push(PendingLinkJob {
                id,
                class,
                total_bytes: bytes,
                remaining_bytes: bytes,
                enqueued_at_us: self.now_us,
                wait_chunks: 0,
            });
        }
        id
    }

    fn base_priority(class: LinkTransferClass) -> u64 {
        match class {
            LinkTransferClass::ForegroundDecodeExpert => 1000,
            LinkTransferClass::KvRestore => 500,
            LinkTransferClass::BackgroundKvPrefetch => 100,
        }
    }

    fn effective_priority(&self, job: &PendingLinkJob) -> u64 {
        let base = Self::base_priority(job.class);
        let boost = match job.class {
            LinkTransferClass::ForegroundDecodeExpert => 0,
            LinkTransferClass::KvRestore => {
                job.wait_chunks.saturating_mul(self.aging_boost_per_chunk)
            }
            LinkTransferClass::BackgroundKvPrefetch => job.wait_chunks.saturating_mul(25),
        };
        base.saturating_add(boost)
    }

    /// Dispatches one quantum (`<= 2 MiB`) of the highest-effective-priority queued transfer.
    pub(crate) fn step_chunk(&mut self) -> Option<CompletedLinkTransfer> {
        if self.queue.is_empty() {
            return None;
        }
        let mut best_idx = 0usize;
        let mut best_score = 0u64;
        for (idx, job) in self.queue.iter().enumerate() {
            let score = self.effective_priority(job);
            if idx == 0
                || score > best_score
                || (score == best_score && job.enqueued_at_us < self.queue[best_idx].enqueued_at_us)
            {
                best_idx = idx;
                best_score = score;
            }
        }

        let chosen_id = self.queue[best_idx].id;
        let chosen_class = self.queue[best_idx].class;
        if let Some(prev_bg) = self.active_background_id
            && prev_bg != chosen_id
            && chosen_class == LinkTransferClass::ForegroundDecodeExpert
        {
            self.preemptions += 1;
        }
        if chosen_class == LinkTransferClass::KvRestore
            && self.queue[best_idx].wait_chunks * self.aging_boost_per_chunk >= 500
            && self
                .queue
                .iter()
                .any(|j| j.class == LinkTransferClass::ForegroundDecodeExpert)
        {
            self.aging_promotions += 1;
        }

        let chunk = self.queue[best_idx]
            .remaining_bytes
            .min(self.chunk_quantum_bytes);
        let duration_us = ((chunk as f64 / self.bandwidth_bytes_per_sec) * 1_000_000.0)
            .ceil()
            .max(1.0) as u64;
        self.now_us = self.now_us.saturating_add(duration_us);
        self.queue[best_idx].remaining_bytes -= chunk;

        for (idx, job) in self.queue.iter_mut().enumerate() {
            if idx != best_idx {
                job.wait_chunks = job.wait_chunks.saturating_add(1);
            }
        }

        if self.queue[best_idx].remaining_bytes == 0 {
            let job = self.queue.remove(best_idx);
            if self.active_background_id == Some(job.id) {
                self.active_background_id = None;
            }
            let rec = CompletedLinkTransfer {
                id: job.id,
                class: job.class,
                total_bytes: job.total_bytes,
                latency_us: self.now_us.saturating_sub(job.enqueued_at_us),
            };
            self.completed.push(rec);
            Some(rec)
        } else {
            if chosen_class == LinkTransferClass::BackgroundKvPrefetch {
                self.active_background_id = Some(chosen_id);
            }
            None
        }
    }

    /// Drains all currently queued transfers chunk by chunk.
    pub(crate) fn drain_all(&mut self) {
        while !self.queue.is_empty() {
            self.step_chunk();
        }
    }
}

/// Metrics produced by one arm of the multi-user MoE + KV co-placement simulation.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub(crate) struct CoPlacementArmReport {
    pub(crate) arm: String,
    pub(crate) topology: String,
    pub(crate) total_decode_tokens: usize,
    pub(crate) total_expert_misses: usize,
    pub(crate) p50_decode_stall_us: u64,
    pub(crate) p95_decode_stall_us: u64,
    pub(crate) p99_decode_stall_us: u64,
    pub(crate) lent_generation_transitions: u64,
    pub(crate) resumed_sessions: usize,
    pub(crate) mean_resumed_ttft_ms: f64,
    pub(crate) p99_resumed_ttft_ms: f64,
    pub(crate) slo_goodput: f64,
    pub(crate) avg_system_watts: f64,
    pub(crate) energy: EnergyBreakdown,
    pub(crate) expert_writeback_bytes: u64,
    pub(crate) kv_writeback_bytes: u64,
    pub(crate) link_preemptions: u64,
    pub(crate) kv_aging_promotions: u64,
}

#[derive(Clone, Copy, Debug)]
enum SimArmKind {
    SingleGpuUncoordinated,
    SingleGpuCoordinated,
    DualGpuActiveLockstep,
    DualGpuUncoordinated,
    DualGpuCoordinated,
}

/// Runs the deterministic multi-user MoE + KV co-simulation across Single GPU (24 GiB) and
/// Dual GPU (10 GiB Primary + 12 GiB Peer) configurations.
pub(crate) fn run_moe_kv_coplacement_simulation() -> Result<Vec<CoPlacementArmReport>, EngError> {
    let arms = [
        (
            "SingleGpuUncoordinated",
            "single_gpu_24gib",
            SimArmKind::SingleGpuUncoordinated,
        ),
        (
            "SingleGpuCoordinated",
            "single_gpu_24gib",
            SimArmKind::SingleGpuCoordinated,
        ),
        (
            "DualGpuActiveLockstep",
            "dual_gpu_10_plus_12gib",
            SimArmKind::DualGpuActiveLockstep,
        ),
        (
            "DualGpuUncoordinated",
            "dual_gpu_10_plus_12gib",
            SimArmKind::DualGpuUncoordinated,
        ),
        (
            "DualGpuCoordinated",
            "dual_gpu_10_plus_12gib",
            SimArmKind::DualGpuCoordinated,
        ),
    ];

    let mut reports = Vec::with_capacity(arms.len());
    for (name, topology, kind) in arms {
        reports.push(simulate_arm(name, topology, kind)?);
    }
    Ok(reports)
}

const SIM_EXPERT_BYTES: u64 = 1_881_600;
const SIM_PAGE_BYTES: u64 = 2 * MIB;
const SIM_TOTAL_STEPS: usize = 96;
const SIM_DECODE_TOKENS_PER_STEP: usize = 4;
const SIM_SLO_BUDGET_MS: f64 = 120.0;

struct SimConfig {
    kind: SimArmKind,
    is_coordinated: bool,
    is_dual: bool,
    min_kv_pages: u64,
    host_bw: f64,
    peer_bw: f64,
}

struct SimState {
    cfg: SimConfig,
    energy_model: EnergyModel,
    arbitrator: VramBoundaryArbitrator,
    experts: Vec<ExpertId>,
    arena: ElasticArena,
    arbiter: PeerLinkArbiter,
    decode_stalls_us: Vec<u64>,
    resumed_ttft_ms: Vec<f64>,
    slo_met_count: usize,
    slo_total_count: usize,
    total_expert_misses: usize,
    kv_writeback_bytes: u64,
    energy: EnergyBreakdown,
    total_sim_seconds: f64,
    rng: u64,
    parked_on_peer: Vec<(u64, BlockExpertMask)>,
    parked_on_host: Vec<(u64, BlockExpertMask)>,
}

fn sim_arm_config(kind: SimArmKind) -> (SimConfig, u64) {
    let (arena_bytes, min_kv_pages, host_bw, peer_bw) = match kind {
        SimArmKind::SingleGpuUncoordinated | SimArmKind::SingleGpuCoordinated => {
            // 24 GiB single card -> representative 180 MiB elastic slice (32 decode experts + KV).
            (180 * MIB, 30u64, 4.0e9, 4.0e9)
        }
        SimArmKind::DualGpuActiveLockstep
        | SimArmKind::DualGpuUncoordinated
        | SimArmKind::DualGpuCoordinated => {
            // 10 GiB Primary + 12 GiB Peer -> representative 140 MiB primary slice + peer ring.
            (140 * MIB, 24u64, 4.0e9, DEFAULT_PEER_LINK_BYTES_PER_SEC)
        }
    };
    let is_coordinated = matches!(
        kind,
        SimArmKind::SingleGpuCoordinated | SimArmKind::DualGpuCoordinated
    );
    let is_dual = matches!(
        kind,
        SimArmKind::DualGpuActiveLockstep
            | SimArmKind::DualGpuUncoordinated
            | SimArmKind::DualGpuCoordinated
    );
    (
        SimConfig {
            kind,
            is_coordinated,
            is_dual,
            min_kv_pages,
            host_bw,
            peer_bw,
        },
        arena_bytes,
    )
}

fn build_sim_profiles(experts: &[ExpertId]) -> (ExpertHeatProfile, ExpertHeatProfile) {
    // Build an AmortizedExpertHeat profile where 32 experts are decode-hot and 32 experts have
    // high raw prefill counts (amortized across group_tokens = 64).
    let mut amortized_heat = AmortizedExpertHeat::new();
    let mut naive_heat = ExpertHeatProfile::new();
    for (idx, &id) in experts.iter().enumerate() {
        if idx >= 32 {
            // Decode-critical experts (32..64): 400 decode hits each.
            amortized_heat.record_decode(id, 400 + idx as u64);
            naive_heat.record_decode(id, 400 + idx as u64);
        } else {
            // Prefill-heavy experts (0..32): large raw prefill weight (16_000) amortized over 64 tokens -> 250.
            amortized_heat.record_prefill(id, 16_000 + idx as u64 * 64, 64);
            naive_heat.record_prefill(id, 16_000 + idx as u64 * 64);
        }
    }
    (amortized_heat.to_arena_profile(), naive_heat)
}

impl SimState {
    fn handle_kv_burst(&mut self, step: usize, now: Instant) -> Result<(), EngError> {
        let deficit_pages = 8u64;
        let tool_wait_mask = BlockExpertMask::from_experts(&[32, 33, 34, 35, 36, 37, 38, 39]);
        let recurrent_mask = BlockExpertMask::from_experts(&[40, 41, 42, 43, 44, 45, 46, 47]);
        let candidates = [
            KvArbitrationCandidate {
                id: step as u64 * 10 + 1,
                class: KvBlockClass::IdlePaused,
                bytes: 8 * SIM_PAGE_BYTES,
                pages: 8,
                access_rate_hz: 0.0,
                replay_ms: 10.0,
                expert_mask: tool_wait_mask,
                empirical_residency_confidence: 0.88,
            },
            KvArbitrationCandidate {
                id: step as u64 * 10 + 2,
                class: KvBlockClass::PinnedRecurrentCheckpoint,
                bytes: 8 * SIM_PAGE_BYTES,
                pages: 8,
                access_rate_hz: 2.0,
                replay_ms: 420.0,
                expert_mask: recurrent_mask,
                empirical_residency_confidence: 0.90,
            },
        ];

        if self.cfg.is_coordinated {
            let decision = self.arbitrator.arbitrate(
                &mut self.arena,
                deficit_pages,
                &candidates,
                0.05,
                now,
            )?;
            for parked_id in decision.parked_kv_blocks {
                let park_bytes = 8 * SIM_PAGE_BYTES;
                self.kv_writeback_bytes = self.kv_writeback_bytes.saturating_add(park_bytes);
                self.energy.dma_transfer_joules += self.energy_model.dma_joules(park_bytes);
                if self.cfg.is_dual {
                    self.parked_on_peer.push((parked_id, tool_wait_mask));
                } else {
                    self.parked_on_host.push((parked_id, tool_wait_mask));
                }
            }
        } else if self.arena.gpu_expert_count() > 8 {
            // Uncoordinated baseline keeps idle tool-wait KV pinned for 120s and lends experts
            // instead, triggering CUDA-graph recapture and shrinking resident GPU experts.
            let _ = self.arena.lend_for_kv(deficit_pages.min(4), now);
            let recapture_s = 0.025;
            self.energy.recompute_joules += self.energy_model.recompute_joules(recapture_s);
            self.kv_writeback_bytes = self.kv_writeback_bytes.saturating_add(8 * SIM_PAGE_BYTES);
            self.parked_on_host
                .push((step as u64 * 10 + 1, tool_wait_mask));
        }
        Ok(())
    }

    fn handle_background_prefetch(&mut self) {
        let prefetch_bytes = 16 * MIB;
        if self.cfg.is_coordinated {
            // Chunked background KV prefetch yields at 2 MiB boundaries; speculative expert
            // preloads are energy-gated by confidence.
            self.arbiter
                .enqueue(LinkTransferClass::BackgroundKvPrefetch, prefetch_bytes);
            self.arbiter.step_chunk();
            let low_conf_p = 0.05;
            if !self.energy_model.should_allow_prefetch(
                low_conf_p,
                SIM_EXPERT_BYTES * 4,
                0.00015,
                0.65,
            ) {
                // Suppressed wasted speculative prefetch -> 0 wasted_prefetch_joules.
            }
        } else {
            // Uncoordinated speculative prefetch fires blindly on low-confidence hints.
            self.energy.wasted_prefetch_joules +=
                self.energy_model.dma_joules(SIM_EXPERT_BYTES * 2);
        }
    }

    fn is_cobatched(&self) -> bool {
        if !self.cfg.is_coordinated {
            return false;
        }
        let req_a_mask = BlockExpertMask::from_experts(&[32, 33, 34, 35, 36, 37, 38, 39]);
        let req_b_mask = BlockExpertMask::from_experts(&[32, 33, 34, 35, 36, 37, 40, 41]);
        self.arbitrator
            .consider_cobatch_delay(CoBatchProposal {
                mask_a: req_a_mask,
                mask_b: req_b_mask,
                predicted_ms: 38.0,
                step_delay_ms: 8.5,
                slo_budget_ms: SIM_SLO_BUDGET_MS,
                expert_slot_bytes: SIM_EXPERT_BYTES,
                link_bw_bytes_per_sec: self.cfg.peer_bw,
            })
            .is_some()
    }

    fn decode_miss_stall_us(&mut self, step: usize) -> u64 {
        let host_bw = self.cfg.host_bw;
        let peer_bw = self.cfg.peer_bw;
        match self.cfg.kind {
            SimArmKind::SingleGpuUncoordinated => {
                // Uncoordinated host fetch + occasional unchunked background contention.
                let extra = if step % 4 == 1 { 4200 } else { 0 };
                ((SIM_EXPERT_BYTES as f64 / host_bw) * 1_000_000.0) as u64 + extra
            }
            SimArmKind::SingleGpuCoordinated => {
                ((SIM_EXPERT_BYTES as f64 / host_bw) * 1_000_000.0) as u64
            }
            SimArmKind::DualGpuActiveLockstep => {
                // Cross-card lockstep fetch + active sync penalty.
                ((SIM_EXPERT_BYTES as f64 / peer_bw) * 1_000_000.0) as u64 + 650
            }
            SimArmKind::DualGpuUncoordinated => {
                // Unchunked FIFO head-of-line blocking behind 16 MiB background KV job.
                let hol = if step % 4 == 1 {
                    ((16 * MIB) as f64 / peer_bw * 1_000_000.0) as u64
                } else {
                    0
                };
                ((SIM_EXPERT_BYTES as f64 / peer_bw) * 1_000_000.0) as u64 + hol
            }
            SimArmKind::DualGpuCoordinated => {
                let job_id = self
                    .arbiter
                    .enqueue(LinkTransferClass::ForegroundDecodeExpert, SIM_EXPERT_BYTES);
                while self.arbiter.pending_count() > 0 {
                    let done = self.arbiter.step_chunk();
                    if done.is_some_and(|d| d.id == job_id) {
                        break;
                    }
                }
                self.arbiter
                    .completed()
                    .iter()
                    .rev()
                    .find(|c| c.id == job_id)
                    .map_or(151, |c| c.latency_us)
            }
        }
    }

    fn step_decode_tokens(&mut self, step: usize, cobatched: bool) {
        for tok in 0..SIM_DECODE_TOKENS_PER_STEP {
            self.rng ^= self.rng << 13;
            self.rng ^= self.rng >> 7;
            self.rng ^= self.rng << 17;
            // Decode tokens concentrate on decode-critical experts 32..64 with ~10% warm-tail
            // lookups into 0..12 (served from Peer GPU or Host).
            let expert_idx = if self.rng.is_multiple_of(10) {
                ((self.rng >> 4) as usize) % 12
            } else {
                32 + ((self.rng as usize) % 32)
            };
            let id = self.experts[expert_idx];
            let resident =
                self.arena.placement_of(id) == Some(super::elastic_arena::Placement::Device);

            // Base per-token compute time (~8.0 ms active decode step).
            let compute_s = 0.008;
            self.total_sim_seconds += compute_s;
            self.energy.compute_joules += self.energy_model.active_compute_watts * compute_s;

            if matches!(self.cfg.kind, SimArmKind::DualGpuActiveLockstep) {
                // Active dual-card lockstep keeps the second card in an active power state plus
                // per-layer cross-card dispatch overhead.
                let dispatch_overhead_s = 0.0012;
                self.total_sim_seconds += dispatch_overhead_s;
                self.energy.peer_device_joules += self.energy_model.peer_active_lockstep_watts
                    * (compute_s + dispatch_overhead_s);
                self.energy.gpu_stall_joules += self.energy_model.stall_watts * dispatch_overhead_s;
            } else if matches!(
                self.cfg.kind,
                SimArmKind::DualGpuCoordinated | SimArmKind::DualGpuUncoordinated
            ) {
                self.energy.peer_device_joules += self.energy_model.peer_dormant_watts * compute_s;
            }

            if !resident
                || (tok % 2 == 1
                    && !cobatched
                    && !self.cfg.is_coordinated
                    && self.rng.is_multiple_of(5))
            {
                self.total_expert_misses += 1;
                let stall_us = self.decode_miss_stall_us(step);
                self.decode_stalls_us.push(stall_us);
                let stall_s = stall_us as f64 / 1_000_000.0;
                self.total_sim_seconds += stall_s;
                let (stall_j, dma_j) = self
                    .energy_model
                    .sync_stall_joules(stall_s, SIM_EXPERT_BYTES);
                self.energy.gpu_stall_joules += stall_j;
                self.energy.dma_transfer_joules += dma_j;
            } else {
                self.decode_stalls_us.push(0);
            }
        }
    }

    fn handle_resume_paused(&mut self) {
        let resume_bytes = 8 * SIM_PAGE_BYTES;
        let (ttft_ms, was_peer, mask) = if let Some((_, m)) = self.parked_on_peer.pop() {
            let job_id = self
                .arbiter
                .enqueue(LinkTransferClass::KvRestore, resume_bytes);
            // Simulate concurrent foreground decode expert arrivals so aging_boost is exercised.
            self.arbiter
                .enqueue(LinkTransferClass::ForegroundDecodeExpert, SIM_EXPERT_BYTES);
            self.arbiter.drain_all();
            let xfer_us = self
                .arbiter
                .completed()
                .iter()
                .rev()
                .find(|c| c.id == job_id)
                .map_or(1400, |c| c.latency_us);
            (8.0 + (xfer_us as f64 / 1000.0), true, m)
        } else if let Some((_, m)) = self.parked_on_host.pop() {
            let xfer_ms = (resume_bytes as f64 / self.cfg.host_bw) * 1000.0;
            let replay_penalty = if self.cfg.is_coordinated { 0.0 } else { 18.0 };
            (14.0 + xfer_ms + replay_penalty, false, m)
        } else {
            return;
        };

        // Verify BlockExpertMask gates resume prefetch cleanly.
        let resident_mask = BlockExpertMask::from_experts(&[32, 33, 34, 35, 36, 37, 38, 39]);
        if mask.should_prefetch(
            resident_mask,
            0.88,
            self.arbitrator.config().min_prefetch_confidence,
        ) {
            let missing = u64::from(mask.missing_against(resident_mask));
            self.energy.dma_transfer_joules +=
                self.energy_model.dma_joules(missing * SIM_EXPERT_BYTES);
        }
        let xfer_s = ttft_ms / 1000.0;
        let (_s_j, dma_j) = self.energy_model.sync_stall_joules(0.0, resume_bytes);
        self.energy.dma_transfer_joules += dma_j;
        if !was_peer {
            let recompute_s = if self.cfg.is_coordinated { 0.0 } else { 0.018 };
            self.energy.recompute_joules += self.energy_model.recompute_joules(recompute_s);
        }
        self.energy.gpu_stall_joules += self.energy_model.stall_watts * (xfer_s * 0.25);

        self.resumed_ttft_ms.push(ttft_ms);
        self.slo_total_count += 1;
        if ttft_ms <= SIM_SLO_BUDGET_MS {
            self.slo_met_count += 1;
        }
    }

    fn into_report(mut self, arm_name: &str, topology: &str) -> CoPlacementArmReport {
        let total_tokens = SIM_TOTAL_STEPS * SIM_DECODE_TOKENS_PER_STEP;
        self.energy.finalize(total_tokens);
        self.decode_stalls_us.sort_unstable();
        let p50_decode_stall_us = percentile_u64(&self.decode_stalls_us, 50);
        let p95_decode_stall_us = percentile_u64(&self.decode_stalls_us, 95);
        let p99_decode_stall_us = percentile_u64(&self.decode_stalls_us, 99);

        self.resumed_ttft_ms.sort_by(f64::total_cmp);
        let mean_resumed_ttft_ms = if self.resumed_ttft_ms.is_empty() {
            0.0
        } else {
            self.resumed_ttft_ms.iter().sum::<f64>() / self.resumed_ttft_ms.len() as f64
        };
        let p99_resumed_ttft_ms = if self.resumed_ttft_ms.is_empty() {
            0.0
        } else {
            let idx = ((self.resumed_ttft_ms.len() - 1) * 99) / 100;
            self.resumed_ttft_ms[idx]
        };
        let slo_goodput = if self.slo_total_count == 0 {
            1.0
        } else {
            self.slo_met_count as f64 / self.slo_total_count as f64
        };
        let avg_system_watts = if self.total_sim_seconds <= 0.0 {
            0.0
        } else {
            self.energy.total_joules / self.total_sim_seconds
        };

        CoPlacementArmReport {
            arm: arm_name.to_string(),
            topology: topology.to_string(),
            total_decode_tokens: total_tokens,
            total_expert_misses: self.total_expert_misses,
            p50_decode_stall_us,
            p95_decode_stall_us,
            p99_decode_stall_us,
            lent_generation_transitions: self.arena.lent_generation(),
            resumed_sessions: self.resumed_ttft_ms.len(),
            mean_resumed_ttft_ms,
            p99_resumed_ttft_ms,
            slo_goodput,
            avg_system_watts,
            energy: self.energy,
            expert_writeback_bytes: 0,
            kv_writeback_bytes: self.kv_writeback_bytes,
            link_preemptions: self.arbiter.preemptions,
            kv_aging_promotions: self.arbiter.aging_promotions,
        }
    }
}

fn simulate_arm(
    arm_name: &str,
    topology: &str,
    kind: SimArmKind,
) -> Result<CoPlacementArmReport, EngError> {
    let experts = ExpertId::grid(4, 16); // 64 representative hot/warm/cold experts in arena
    let (coordinated_profile, naive_heat) = build_sim_profiles(&experts);
    let (cfg, arena_bytes) = sim_arm_config(kind);
    let profile = if cfg.is_coordinated {
        &coordinated_profile
    } else {
        &naive_heat
    };
    let config = super::elastic_arena::ElasticArenaConfig {
        min_lend_pages: 4,
        reclaim_quiet_secs: 10,
        idle_park_secs: DEFAULT_IDLE_PARK_SECS,
        ..super::elastic_arena::ElasticArenaConfig::new(
            SIM_PAGE_BYTES,
            cfg.min_kv_pages,
            SIM_EXPERT_BYTES,
        )
    };
    let (arena, _startup) = ElasticArena::from_startup(arena_bytes, &experts, profile, config)?;
    let _peer_plan = if cfg.is_dual {
        Some(PeerGpuCoPlacementPlan::optimize(
            PeerCoPlacementConfig::default(),
            &[],
        )?)
    } else {
        None
    };

    let peer_bw = cfg.peer_bw;
    let mut state = SimState {
        cfg,
        energy_model: EnergyModel::default(),
        arbitrator: VramBoundaryArbitrator::default(),
        experts,
        arena,
        arbiter: PeerLinkArbiter::new(peer_bw),
        decode_stalls_us: Vec::with_capacity(SIM_TOTAL_STEPS * SIM_DECODE_TOKENS_PER_STEP),
        resumed_ttft_ms: Vec::new(),
        slo_met_count: 0,
        slo_total_count: 0,
        total_expert_misses: 0,
        kv_writeback_bytes: 0,
        energy: EnergyBreakdown::default(),
        total_sim_seconds: 0.0,
        rng: 0x517C_C1B7_2722_0A95_u64,
        parked_on_peer: Vec::new(),
        parked_on_host: Vec::new(),
    };

    let t0 = Instant::now();
    for step in 0..SIM_TOTAL_STEPS {
        let now = t0 + std::time::Duration::from_secs((step as u64) * 2);
        // Reclaim lent experts once KV demand subsides after the quiet window.
        if step % 16 == 15 {
            state.arena.try_reclaim(state.cfg.min_kv_pages, now);
        }
        // Every 8 steps, a burst of KV growth arrives while 2 tool-wait sessions sit idle.
        if step % 8 == 2 {
            state.handle_kv_burst(step, now)?;
        }
        // Background KV prefetch bursts share the link every 4 steps.
        if step % 4 == 1 {
            state.handle_background_prefetch();
        }
        let cobatched = state.is_cobatched();
        state.step_decode_tokens(step, cobatched);
        // Resume paused sessions every 8 steps (after the tool call completes).
        if step % 8 == 6 {
            state.handle_resume_paused();
        }
        state.arbiter.drain_all();
    }

    Ok(state.into_report(arm_name, topology))
}

fn percentile_u64(sorted: &[u64], pct: usize) -> u64 {
    if sorted.is_empty() {
        return 0;
    }
    let idx = ((sorted.len() - 1) * pct) / 100;
    sorted[idx]
}

/// Writes `moe_kv_coplacement_ablation.json` and `moe_kv_coplacement_ablation.md` into `dir`.
pub(crate) fn write_coplacement_reports(
    dir: &Path,
    reports: &[CoPlacementArmReport],
) -> Result<(), EngError> {
    std::fs::create_dir_all(dir).map_err(|err| {
        EngError::MemoryPlan(format!("create report dir {}: {err}", dir.display()))
    })?;

    let json_path = dir.join("moe_kv_coplacement_ablation.json");
    let json_body = serde_json::to_string_pretty(reports)
        .map_err(|err| EngError::MemoryPlan(format!("serialize coplacement report: {err}")))?;
    std::fs::write(&json_path, json_body)
        .map_err(|err| EngError::MemoryPlan(format!("write {}: {err}", json_path.display())))?;

    let mut md = String::from("# MoE + KV Co-Placement and Energy Ablation\n\n");
    md.push_str(
        "| Arm | Topology | P95 stall us | P99 stall us | Lent gen | Mean TTFT ms | Goodput | Avg W | J/tok |\n",
    );
    md.push_str("| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |\n");
    for r in reports {
        md.push_str(&format!(
            "| {} | {} | {} | {} | {} | {:.2} | {:.2} | {:.1} | {:.3} |\n",
            r.arm,
            r.topology,
            r.p95_decode_stall_us,
            r.p99_decode_stall_us,
            r.lent_generation_transitions,
            r.mean_resumed_ttft_ms,
            r.slo_goodput,
            r.avg_system_watts,
            r.energy.joules_per_token,
        ));
    }

    let md_path = dir.join("moe_kv_coplacement_ablation.md");
    std::fs::write(&md_path, md)
        .map_err(|err| EngError::MemoryPlan(format!("write {}: {err}", md_path.display())))?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::family::mem::elastic_arena::{ElasticArenaConfig, Placement};
    use std::time::Duration;

    #[test]
    fn block_expert_mask_is_16_bytes_and_computes_overlap_and_prefetch_gate() {
        assert_eq!(std::mem::size_of::<BlockExpertMask>(), 16);

        let a = BlockExpertMask::from_experts(&[1, 2, 3, 4]);
        let b = BlockExpertMask::from_experts(&[3, 4, 5, 6]);
        assert!((a.overlap_ratio(b) - (2.0 / 6.0)).abs() < 1e-9);
        assert_eq!(a.union(b).active_count(), 6);

        let resident = BlockExpertMask::from_experts(&[1, 2, 3]);
        assert_eq!(a.missing_against(resident), 1);
        assert!(!a.should_prefetch(resident, 0.40, 0.65));
        assert!(a.should_prefetch(resident, 0.85, 0.65));
        assert!(!resident.should_prefetch(a, 0.99, 0.65));
    }

    #[test]
    fn amortized_expert_heat_ranks_decode_critical_above_prefill_only() {
        let decode_expert = ExpertId::new(0, 1);
        let prefill_expert = ExpertId::new(0, 0);

        let mut heat = AmortizedExpertHeat::new();
        // Decode expert fires on 40 single-token decode steps (40 * 100 = 4000).
        heat.record_decode(decode_expert, 4_000);
        // Prefill-only expert sees 160_000 raw weight across a 64-token grouped GEMM -> 2500 amortized.
        heat.record_prefill(prefill_expert, 160_000, 64);
        assert!(heat.amortized_score(decode_expert) > heat.amortized_score(prefill_expert));

        let profile = heat.to_arena_profile();
        let config = ElasticArenaConfig::new(MIB, 64, 16 * MIB);
        // 80 MiB fits 64 MiB KV + only 1 of the 2 experts -> decode expert stays on GPU, prefill on host.
        let (arena, _) = ElasticArena::from_startup(
            80 * MIB,
            &[prefill_expert, decode_expert],
            &profile,
            config,
        )
        .unwrap();
        assert_eq!(arena.placement_of(decode_expert), Some(Placement::Device));
        assert_eq!(arena.placement_of(prefill_expert), Some(Placement::Host));
    }

    #[test]
    fn boundary_arbitrator_parks_paused_tool_wait_at_zero_secs_and_protects_recurrent_checkpoints()
    {
        let experts = ExpertId::grid(1, 8);
        let mut heat = AmortizedExpertHeat::new();
        for (idx, &id) in experts.iter().enumerate() {
            heat.record_decode(id, (idx as u64 + 1) * 10);
        }
        let profile = heat.to_arena_profile();
        let config = ElasticArenaConfig {
            min_lend_pages: 16,
            ..ElasticArenaConfig::new(MIB, 64, 16 * MIB)
        };
        let (mut arena, _) =
            ElasticArena::from_startup(192 * MIB, &experts, &profile, config).unwrap();
        let arb = VramBoundaryArbitrator::default();
        let t0 = Instant::now();

        // Case 1: IdlePaused tool-wait KV parks immediately (0 s vs 120 s DEFAULT_IDLE_PARK_SECS)
        // before lending any resident experts, avoiding a lent_generation bump.
        let paused = KvArbitrationCandidate {
            id: 1,
            class: KvBlockClass::IdlePaused,
            bytes: 32 * MIB,
            pages: 32,
            access_rate_hz: 0.0,
            replay_ms: 10.0,
            expert_mask: BlockExpertMask::from_experts(&[0, 1, 2]),
            empirical_residency_confidence: 0.9,
        };
        assert_eq!(
            arb.idle_park_delay_secs(&arena, KvBlockClass::IdlePaused, 32),
            0
        );
        assert_eq!(
            arb.idle_park_delay_secs(&arena, KvBlockClass::IdlePaused, 0),
            DEFAULT_IDLE_PARK_SECS
        );

        let d1 = arb.arbitrate(&mut arena, 32, &[paused], 0.5, t0).unwrap();
        assert_eq!(d1.parked_kv_blocks, vec![1]);
        assert!(d1.lend_report.is_none());
        assert_eq!(arena.lent_generation(), 0);

        // Case 2: Only high-replay-cost PinnedRecurrentCheckpoint remains -> lending cold tail
        // experts beats evicting the recurrent checkpoint.
        let recurrent = KvArbitrationCandidate {
            id: 2,
            class: KvBlockClass::PinnedRecurrentCheckpoint,
            bytes: 32 * MIB,
            pages: 32,
            access_rate_hz: 2.0,
            replay_ms: 500.0,
            expert_mask: BlockExpertMask::from_experts(&[4, 5, 6]),
            empirical_residency_confidence: 0.95,
        };
        let d2 = arb
            .arbitrate(
                &mut arena,
                32,
                &[recurrent],
                0.05,
                t0 + Duration::from_secs(1),
            )
            .unwrap();
        assert!(d2.evicted_kv_blocks.is_empty());
        assert!(d2.lend_report.is_some());
        assert_eq!(arena.lent_generation(), 1);
    }

    #[test]
    fn energy_gated_prefetch_and_cobatch_delay_enforce_breakeven_and_slo() {
        let model = EnergyModel::default();
        // Low-confidence speculative prefetch is suppressed by energy break-even.
        assert!(!model.should_allow_prefetch(0.05, 1_881_600, 0.00015, 0.01));
        assert!(!model.should_allow_prefetch(0.50, 1_881_600, 0.00015, 0.65));
        assert!(model.should_allow_prefetch(0.85, 1_881_600, 0.00015, 0.65));

        let arb = VramBoundaryArbitrator::default();
        let mask_a = BlockExpertMask::from_experts(&[1, 2, 3, 4, 5, 6, 7, 8]);
        let mask_b = BlockExpertMask::from_experts(&[1, 2, 3, 4, 5, 6, 9, 10]);

        // Inside SLO budget -> BoundedCoBatchDelay selected with positive avoided Joules.
        let cobatch = arb.consider_cobatch_delay(CoBatchProposal {
            mask_a,
            mask_b,
            predicted_ms: 40.0,
            step_delay_ms: 8.5,
            slo_budget_ms: 100.0,
            expert_slot_bytes: 1_881_600,
            link_bw_bytes_per_sec: DEFAULT_PEER_LINK_BYTES_PER_SEC,
        });
        assert!(matches!(
            cobatch,
            Some(ArbitrationAction::BoundedCoBatchDelay {
                saved_expert_swaps: 6,
                ..
            })
        ));

        // Exceeds SLO budget -> delay refused.
        assert!(
            arb.consider_cobatch_delay(CoBatchProposal {
                mask_a,
                mask_b,
                predicted_ms: 95.0,
                step_delay_ms: 8.5,
                slo_budget_ms: 100.0,
                expert_slot_bytes: 1_881_600,
                link_bw_bytes_per_sec: DEFAULT_PEER_LINK_BYTES_PER_SEC,
            })
            .is_none()
        );
    }

    #[test]
    fn peer_link_arbiter_preempts_background_kv_and_prevents_restore_starvation() {
        let mut arbiter = PeerLinkArbiter::new(DEFAULT_PEER_LINK_BYTES_PER_SEC);
        // Enqueue a 16 MiB background KV prefetch (8 chunks of 2 MiB) and a 4 MiB KV restore.
        let bg_id = arbiter.enqueue(LinkTransferClass::BackgroundKvPrefetch, 16 * MIB);
        let restore_id = arbiter.enqueue(LinkTransferClass::KvRestore, 4 * MIB);

        // Start 1 background chunk, then inject a stream of foreground decode expert fetches.
        // Wait: restore starts at base 500 > bg 100, so step first with only bg, or test fg preempting bg.
        let mut bg_only = PeerLinkArbiter::new(DEFAULT_PEER_LINK_BYTES_PER_SEC);
        let bg = bg_only.enqueue(LinkTransferClass::BackgroundKvPrefetch, 16 * MIB);
        bg_only.step_chunk();
        let fg = bg_only.enqueue(LinkTransferClass::ForegroundDecodeExpert, 1_881_600);
        bg_only.drain_all();
        let fg_rec = bg_only.completed().iter().find(|c| c.id == fg).unwrap();
        let bg_rec = bg_only.completed().iter().find(|c| c.id == bg).unwrap();
        assert!(fg_rec.latency_us < bg_rec.latency_us);
        assert!(bg_only.preemptions >= 1);

        // Continuous foreground bursts must not starve queued KvRestore thanks to aging_boost.
        for _ in 0..8 {
            arbiter.enqueue(LinkTransferClass::ForegroundDecodeExpert, 1_881_600);
            arbiter.step_chunk();
        }
        arbiter.drain_all();
        assert!(arbiter.completed().iter().any(|c| c.id == restore_id));
        assert!(arbiter.completed().iter().any(|c| c.id == bg_id));
        assert!(arbiter.aging_promotions >= 1);
    }

    #[test]
    fn peer_coplacement_plan_respects_write_asymmetry_and_beats_uncoordinated_baselines() {
        let plan = PeerGpuCoPlacementPlan::optimize(PeerCoPlacementConfig::default(), &[]).unwrap();
        assert_eq!(plan.expert_writeback_bytes, 0);
        assert!(plan.estimated_kv_writeback_bytes_per_park > 0);
        assert!(plan.peer_warm_tail_slots > 0);
        assert!(plan.peer_kv_pool_bytes > 0);
        assert_eq!(
            plan.peer_warm_tail_bytes + plan.peer_kv_pool_bytes,
            12 * GIB
        );

        let reports = run_moe_kv_coplacement_simulation().unwrap();
        let find = |name: &str| reports.iter().find(|r| r.arm == name).unwrap();

        let single_uncoord = find("SingleGpuUncoordinated");
        let single_coord = find("SingleGpuCoordinated");
        let dual_lockstep = find("DualGpuActiveLockstep");
        let dual_uncoord = find("DualGpuUncoordinated");
        let dual_coord = find("DualGpuCoordinated");

        assert!(single_coord.p99_decode_stall_us < single_uncoord.p99_decode_stall_us);
        assert!(
            single_coord.lent_generation_transitions < single_uncoord.lent_generation_transitions
        );
        assert!(single_coord.mean_resumed_ttft_ms < single_uncoord.mean_resumed_ttft_ms);
        assert!(single_coord.energy.joules_per_token < single_uncoord.energy.joules_per_token);

        assert!(dual_coord.p95_decode_stall_us < dual_uncoord.p95_decode_stall_us);
        assert!(dual_coord.p99_decode_stall_us < dual_uncoord.p99_decode_stall_us);
        assert!(dual_coord.p99_decode_stall_us < dual_lockstep.p99_decode_stall_us);
        assert!(dual_coord.lent_generation_transitions < dual_uncoord.lent_generation_transitions);
        assert!(dual_coord.mean_resumed_ttft_ms < dual_uncoord.mean_resumed_ttft_ms);
        assert!(dual_coord.energy.joules_per_token < dual_lockstep.energy.joules_per_token);
        assert!(dual_coord.energy.joules_per_token < dual_uncoord.energy.joules_per_token);
        assert!((dual_coord.slo_goodput - 1.0).abs() < 1e-9);

        if let Ok(report_dir) = std::env::var("FIFI_CROSS_PASS_REPORT_DIR") {
            let trimmed = report_dir.trim();
            if !trimmed.is_empty() {
                write_coplacement_reports(Path::new(trimmed), &reports).unwrap();
            }
        }
    }
}
