//! Shared phase-aware expert residency planner and breakeven-gated transition cost model (Arm J).
//!
//! Constrained-VRAM MoE inference has a structural tension between execution phases:
//! - **Prefill** visits a broad set of experts across batched prompt tokens. It favors whole-layer
//!   GPU residency for grouped GPU MoE kernels and fewer per-layer PCIe round-trips.
//! - **Decode** visits a skewed hot working set one token at a time. It favors a larger adaptive
//!   expert cache across non-resident layers, plus batched streaming.
//!
//! This module lives in shared `family::mem` for every MoE family (Inkling-2, Qwen3.6, Flash-Next,
//! Raon-1, Nemotron-3.5). It evaluates zero-net-VRAM residency allocations. It calibrates
//! transition costs (PCIe/NVMe transfer, slot-map rebuild, CUDA graph recapture, temporary
//! staging). It gates runtime phase transitions on hysteresis-protected breakeven savings. It
//! compares online Dynamic Arm J against Static H (adaptive cache), Static I (whole-layer), and an
//! exact DP Offline Oracle.

#![cfg_attr(
    not(test),
    allow(
        dead_code,
        reason = "shared Arm J phase-aware residency planner staged for multi-family runtime integration"
    )
)]

use crate::EngError;
use crate::family::mem::resource_cost::{
    ContentionState, HardwareClass, MemoryAdmissionOutcome, MemoryHeadroomInput,
    OperationCostEstimate, PcieLinkState, PhaseTransitionRequest, ResourceCostEstimator,
    TransferChannel, warm_upload_prior_gib_s,
};

const MIB: f64 = 1024.0 * 1024.0;
const GIB_F64: f64 = 1024.0 * 1024.0 * 1024.0;

/// Default hysteresis multiplier: expected phase savings must exceed `1.25x` the full transition
/// cost before a runtime residency transition is admitted.
pub(crate) const DEFAULT_BREAKEVEN_MARGIN: f64 = 1.25;
/// Minimum net savings (ms) required to justify a phase transition, even at low transition cost.
pub(crate) const DEFAULT_MIN_NET_GAIN_MS: f64 = 250.0;
/// Minimum turns in the current residency mode before switching back (anti-thrash dwell).
pub(crate) const DEFAULT_MIN_DWELL_TURNS: u64 = 1;
/// Default fraction of expert VRAM devoted to adaptive caching in Decode mode (`75%`).
pub(crate) const DEFAULT_DECODE_CACHE_FRACTION: f64 = 0.75;
/// Default fraction of expert VRAM devoted to adaptive caching in Prefill mode (`0%` = max whole layers).
pub(crate) const DEFAULT_PREFILL_CACHE_FRACTION: f64 = 0.0;

/// Default fraction of adaptive cache slots pre-seeded from hot expert history on `I -> H`.
/// Measured 0.0 optimal after elastic workspace reclamation restores full decode cache slots. This
/// gives `51 ms` `I -> H`, matching Static H decode within `0.25%` without upfront H2D delay.
pub(crate) const DEFAULT_PRESEED_FRACTION: f64 = 0.0;

const ENV_PHASE_RESIDENCY: &str = "FIFI_PHASE_RESIDENCY";
const ENV_PHASE_MARGIN: &str = "FIFI_PHASE_RESIDENCY_MARGIN";
const ENV_PHASE_MIN_GAIN_MS: &str = "FIFI_PHASE_RESIDENCY_MIN_GAIN_MS";
const ENV_PHASE_DWELL: &str = "FIFI_PHASE_RESIDENCY_DWELL";
const ENV_PHASE_PRESEED_FRACTION: &str = "FIFI_PHASE_RESIDENCY_PRESEED_FRACTION";

fn bad_request(msg: impl Into<String>) -> EngError {
    EngError::BadRequest(format!("phase_residency: {}", msg.into()))
}

/// High-level residency mode operating within the same zero-net-VRAM expert budget.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum ResidencyMode {
    /// Decode-oriented (Arm H): retain a small core of whole layers. Allocate most expert VRAM to
    /// adaptive per-layer cache slots for skewed single-token routing.
    DecodeAdaptiveCache,
    /// Prefill-oriented (Arm I): maximize whole-layer GPU residency (prioritizing highest
    /// visit-multiplicity layers) for grouped GPU MoE prefill, keeping minimal cache slots.
    PrefillWholeLayer,
}

impl ResidencyMode {
    pub(crate) const fn name(self) -> &'static str {
        match self {
            Self::DecodeAdaptiveCache => "decode_adaptive_cache",
            Self::PrefillWholeLayer => "prefill_whole_layer",
        }
    }
}

/// Model-agnostic geometry of routed MoE layers and fixed zero-net-VRAM expert budget.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct ResidencyGeometry {
    /// Total number of physical routed MoE layers.
    pub(crate) physical_layers: usize,
    /// Number of routed experts per physical layer.
    pub(crate) experts_per_layer: usize,
    /// Byte size of one whole routed layer (all experts in that layer).
    pub(crate) layer_bytes: Vec<u64>,
    /// Number of visits to each physical layer per token (e.g. `1` for standard transformers,
    /// `3` for Inkling-2 looped core layers).
    pub(crate) layer_visit_counts: Vec<usize>,
    /// Fixed VRAM budget available for resident whole layers + adaptive expert cache slots
    /// (after dense weights, KV rings, and capacity-aware headroom).
    pub(crate) expert_budget_bytes: u64,
}

impl ResidencyGeometry {
    /// Builds a uniform-layer geometry with per-layer visit multiplicity `1`.
    pub(crate) fn uniform(
        physical_layers: usize,
        experts_per_layer: usize,
        bytes_per_layer: u64,
        expert_budget_bytes: u64,
    ) -> Result<Self, EngError> {
        Self::new(
            vec![bytes_per_layer; physical_layers],
            vec![1; physical_layers],
            experts_per_layer,
            expert_budget_bytes,
        )
    }

    pub(crate) fn new(
        layer_bytes: Vec<u64>,
        layer_visit_counts: Vec<usize>,
        experts_per_layer: usize,
        expert_budget_bytes: u64,
    ) -> Result<Self, EngError> {
        if layer_bytes.is_empty() || layer_bytes.len() != layer_visit_counts.len() {
            return Err(bad_request(
                "layer_bytes and layer_visit_counts must be non-empty and equal length",
            ));
        }
        if experts_per_layer == 0 {
            return Err(bad_request("experts_per_layer must be > 0"));
        }
        Ok(Self {
            physical_layers: layer_bytes.len(),
            experts_per_layer,
            layer_bytes,
            layer_visit_counts,
            expert_budget_bytes,
        })
    }

    /// Layer indices ordered by descending visit multiplicity, breaking ties by ascending layer id.
    pub(crate) fn priority_layer_order(&self) -> Vec<usize> {
        let mut order: Vec<usize> = (0..self.physical_layers).collect();
        order.sort_by(|&a, &b| {
            self.layer_visit_counts[b]
                .cmp(&self.layer_visit_counts[a])
                .then_with(|| a.cmp(&b))
        });
        order
    }

    /// Total expert weight bytes across all physical layers.
    pub(crate) fn total_expert_bytes(&self) -> u64 {
        self.layer_bytes.iter().copied().sum()
    }

    /// True with all routed layers wholly inside `expert_budget_bytes` (no phase tension).
    pub(crate) fn full_expert_fit(&self) -> bool {
        self.total_expert_bytes() <= self.expert_budget_bytes
    }

    /// Plans a zero-net-VRAM allocation (`whole_bytes + cache_bytes <= expert_budget_bytes`)
    /// given the target fraction of `expert_budget_bytes` reserved for adaptive caching.
    pub(crate) fn plan_allocation(&self, cache_fraction: f64) -> ResidencyAllocation {
        let frac = cache_fraction.clamp(0.0, 1.0);
        let budget = self.expert_budget_bytes;
        if self.full_expert_fit() {
            let whole_layers: Vec<usize> = (0..self.physical_layers).collect();
            let whole_bytes = self.total_expert_bytes();
            return ResidencyAllocation {
                whole_layers,
                whole_bytes,
                cache_slots: 0,
                cache_bytes: 0,
                visit_coverage_ratio: 1.0,
            };
        }

        let cache_reserve = ((budget as f64) * frac).round() as u64;
        let whole_budget = budget.saturating_sub(cache_reserve);
        let mut whole_layers = Vec::new();
        let mut whole_bytes = 0u64;
        let priority = self.priority_layer_order();
        for &layer in &priority {
            let bytes = self.layer_bytes[layer];
            if whole_bytes.saturating_add(bytes) <= whole_budget {
                whole_bytes = whole_bytes.saturating_add(bytes);
                whole_layers.push(layer);
            }
        }
        whole_layers.sort_unstable();

        let cold = priority
            .into_iter()
            .filter(|layer| whole_layers.binary_search(layer).is_err())
            .map(|layer| {
                let bytes = self.layer_bytes[layer].div_ceil(self.experts_per_layer as u64);
                (bytes, self.experts_per_layer)
            });
        let (slots, cache_bytes) =
            crate::expert_tier::expert_cache_slots(budget - whole_bytes, cold);
        let cache_slots = slots.iter().sum();

        let total_visits: usize = self.layer_visit_counts.iter().sum();
        let resident_visits: usize = whole_layers
            .iter()
            .map(|&l| self.layer_visit_counts[l])
            .sum();
        let visit_coverage_ratio = if total_visits == 0 {
            1.0
        } else {
            resident_visits as f64 / total_visits as f64
        };

        ResidencyAllocation {
            whole_layers,
            whole_bytes,
            cache_slots,
            cache_bytes,
            visit_coverage_ratio,
        }
    }
}

/// Concrete zero-net-VRAM placement produced by [`ResidencyGeometry::plan_allocation`].
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct ResidencyAllocation {
    /// Physical layers held wholly resident in GPU VRAM.
    pub(crate) whole_layers: Vec<usize>,
    /// Exact bytes occupied by whole resident layers.
    pub(crate) whole_bytes: u64,
    /// Number of per-expert adaptive cache slots distributed across non-resident layers.
    pub(crate) cache_slots: usize,
    /// Exact bytes occupied by adaptive cache arenas.
    pub(crate) cache_bytes: u64,
    /// Fraction of per-token layer visits covered by whole resident layers (`0.0..=1.0`).
    pub(crate) visit_coverage_ratio: f64,
}

impl ResidencyAllocation {
    pub(crate) fn total_bytes(&self) -> u64 {
        self.whole_bytes.saturating_add(self.cache_bytes)
    }
}

/// Measured or calibrated per-mode throughput (tokens/second) for prefill and decode.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct PhaseThroughput {
    pub(crate) prefill_tok_s: f64,
    pub(crate) decode_tok_s: f64,
}

impl PhaseThroughput {
    pub(crate) fn prefill_ms(self, tokens: usize) -> f64 {
        if tokens == 0 || self.prefill_tok_s <= 0.0 {
            return 0.0;
        }
        (tokens as f64 / self.prefill_tok_s) * 1000.0
    }

    pub(crate) fn decode_ms(self, tokens: usize) -> f64 {
        if tokens == 0 || self.decode_tok_s <= 0.0 {
            return 0.0;
        }
        (tokens as f64 / self.decode_tok_s) * 1000.0
    }

    pub(crate) fn turn_ms(self, fresh_prefill_tokens: usize, decode_tokens: usize) -> f64 {
        self.prefill_ms(fresh_prefill_tokens) + self.decode_ms(decode_tokens)
    }
}

/// Calibrated physical costs of transitioning between [`ResidencyMode::DecodeAdaptiveCache`] and
/// [`ResidencyMode::PrefillWholeLayer`] under a zero-net-VRAM expert budget.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct TransitionCostModel {
    /// Effective host-to-device transfer rate (`GiB/s`) for source weights warm in host RAM.
    pub(crate) warm_pcie_gb_s: f64,
    /// Effective storage-to-device rate (`GiB/s`) for source weights that must fault from NVMe.
    pub(crate) cold_nvme_gb_s: f64,
    /// Fraction of promoted layer experts already hot in the adaptive cache (reusable via D2D
    /// copy instead of re-reading over PCIe/NVMe), in `[0.0, 1.0]`.
    pub(crate) cache_reuse_fraction: f64,
    /// Fraction of Decode-mode adaptive cache slots actively pre-seeded (warmed) on transition
    /// from PrefillWholeLayer to DecodeAdaptiveCache (`0.0` = demand-warm lazily with zero H2D).
    pub(crate) decode_preseed_fraction: f64,
    /// Fixed host + device overhead to rebuild expert slot maps and residency tables (`ms`).
    pub(crate) slot_rebuild_ms: f64,
    /// Fixed overhead (`ms`) to invalidate and recapture decode CUDA graphs on a residency change.
    pub(crate) graph_invalidate_ms: f64,
    /// Fixed allocator / staging synchronization overhead (`ms`).
    pub(crate) alloc_sync_ms: f64,
    /// Temporary free VRAM required during incremental layer-by-layer swap (`bytes`). Incremental
    /// swap frees cache/layer banks one unit at a time. Thus temporary headroom is at most one
    /// layer's bytes, or zero for free-before-allocate.
    pub(crate) temp_headroom_bytes: u64,
}

impl Default for TransitionCostModel {
    fn default() -> Self {
        Self {
            warm_pcie_gb_s: 10.0,
            cold_nvme_gb_s: 2.5,
            cache_reuse_fraction: 0.25,
            decode_preseed_fraction: 0.0,
            slot_rebuild_ms: 15.0,
            graph_invalidate_ms: 45.0,
            alloc_sync_ms: 25.0,
            temp_headroom_bytes: 0,
        }
    }
}

/// Detailed breakdown of one residency transition.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct TransitionCost {
    pub(crate) from: ResidencyMode,
    pub(crate) to: ResidencyMode,
    pub(crate) bytes_migrated: u64,
    pub(crate) transfer_ms: f64,
    pub(crate) structural_ms: f64,
    pub(crate) total_ms: f64,
    pub(crate) temp_headroom_bytes: u64,
}

/// Grouped transition parameters for [`TransitionCostModel::estimate_with_estimator`].
#[derive(Clone, Copy, Debug)]
pub(crate) struct PhaseEstimateInput<'a> {
    pub(crate) geometry: &'a ResidencyGeometry,
    pub(crate) from: ResidencyMode,
    pub(crate) to: ResidencyMode,
    pub(crate) from_alloc: &'a ResidencyAllocation,
    pub(crate) to_alloc: &'a ResidencyAllocation,
    pub(crate) cold_storage: bool,
}

impl TransitionCostModel {
    /// Estimates the exact physical cost to switch between `from_alloc` and `to_alloc`.
    pub(crate) fn estimate(
        &self,
        geometry: &ResidencyGeometry,
        from: ResidencyMode,
        to: ResidencyMode,
        from_alloc: &ResidencyAllocation,
        to_alloc: &ResidencyAllocation,
        cold_storage: bool,
    ) -> TransitionCost {
        if from == to {
            return TransitionCost {
                from,
                to,
                bytes_migrated: 0,
                transfer_ms: 0.0,
                structural_ms: 0.0,
                total_ms: 0.0,
                temp_headroom_bytes: 0,
            };
        }

        // Physical bytes that must be uploaded over PCIe/NVMe:
        // - Newly promoted whole layers minus the fraction already present in the adaptive cache.
        // - Optional pre-seeding of decode cache slots when transitioning back to Decode mode.
        let promoted_layer_bytes: u64 = to_alloc
            .whole_layers
            .iter()
            .filter(|l| !from_alloc.whole_layers.contains(l))
            .map(|&l| geometry.layer_bytes[l])
            .sum();
        let reuse = self.cache_reuse_fraction.clamp(0.0, 1.0);
        let promoted_h2d = ((promoted_layer_bytes as f64) * (1.0 - reuse)).round() as u64;

        let preseed_h2d = if to == ResidencyMode::DecodeAdaptiveCache {
            let added_cache = to_alloc.cache_bytes.saturating_sub(from_alloc.cache_bytes);
            ((added_cache as f64) * self.decode_preseed_fraction.clamp(0.0, 1.0)).round() as u64
        } else {
            0
        };

        let bytes_migrated = promoted_h2d.saturating_add(preseed_h2d);
        let bw_gb_s = if cold_storage {
            self.cold_nvme_gb_s.max(0.1)
        } else {
            self.warm_pcie_gb_s.max(0.1)
        };
        let transfer_ms = (bytes_migrated as f64 / (bw_gb_s * GIB_F64)) * 1000.0;
        let structural_ms = self.slot_rebuild_ms.max(0.0)
            + self.graph_invalidate_ms.max(0.0)
            + self.alloc_sync_ms.max(0.0);

        TransitionCost {
            from,
            to,
            bytes_migrated,
            transfer_ms,
            structural_ms,
            total_ms: transfer_ms + structural_ms,
            temp_headroom_bytes: self.temp_headroom_bytes,
        }
    }

    /// Estimates the physical cost to switch between `from_alloc` and `to_alloc`, delegating
    /// transfer latency to the shared [`ResourceCostEstimator`] (single topology-calibrated
    /// bandwidth authority) while retaining structural transition overheads.
    pub(crate) fn estimate_with_estimator(
        &self,
        input: PhaseEstimateInput<'_>,
        estimator: &ResourceCostEstimator,
        now_secs: f64,
    ) -> TransitionCost {
        let base = self.estimate(
            input.geometry,
            input.from,
            input.to,
            input.from_alloc,
            input.to_alloc,
            input.cold_storage,
        );
        if base.bytes_migrated == 0 {
            return base;
        }
        let (est, _) = estimator.estimate_phase_transition(
            PhaseTransitionRequest {
                migrated_bytes: base.bytes_migrated,
                backing_is_nvme: input.cold_storage,
                physical_memory_delta_bytes: 0,
                temporary_peak_memory_bytes: base.temp_headroom_bytes,
                expected_turn_savings_ms: 0.0,
                structural_penalty_ms: base.structural_ms,
                contention: ContentionState::Idle,
            },
            now_secs,
        );
        let transfer_ms = if est.expected_latency_ms.is_finite() && est.expected_latency_ms >= 0.0 {
            est.expected_latency_ms
        } else {
            base.transfer_ms
        };
        TransitionCost {
            transfer_ms,
            total_ms: transfer_ms + base.structural_ms,
            ..base
        }
    }
}

/// One turn (or execution window) of a session workload.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct WorkloadTurn {
    /// Fresh uncached prompt tokens to prefill on this turn (e.g. repo ingest or tool output).
    pub(crate) fresh_prefill_tokens: usize,
    /// Expected or observed generated decode tokens on this turn.
    pub(crate) decode_tokens: usize,
    /// Whether non-resident weights are expected to fault from cold NVMe rather than warm host RAM.
    pub(crate) cold_storage: bool,
}

/// Configuration for [`PhaseResidencyController`]. Opt-in and default-off until qualified.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct PhaseResidencyConfig {
    pub(crate) enabled: bool,
    pub(crate) env_override: Option<bool>,
    pub(crate) breakeven_margin: f64,
    pub(crate) min_net_gain_ms: f64,
    pub(crate) min_dwell_turns: u64,
    pub(crate) decode_cache_fraction: f64,
    pub(crate) prefill_cache_fraction: f64,
    pub(crate) preseed_fraction: f64,
    pub(crate) preseed_override: Option<f64>,
    pub(crate) ewma_alpha: f64,
}

impl Default for PhaseResidencyConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            env_override: None,
            breakeven_margin: DEFAULT_BREAKEVEN_MARGIN,
            min_net_gain_ms: DEFAULT_MIN_NET_GAIN_MS,
            min_dwell_turns: DEFAULT_MIN_DWELL_TURNS,
            decode_cache_fraction: DEFAULT_DECODE_CACHE_FRACTION,
            prefill_cache_fraction: DEFAULT_PREFILL_CACHE_FRACTION,
            preseed_fraction: DEFAULT_PRESEED_FRACTION,
            preseed_override: None,
            ewma_alpha: 0.25,
        }
    }
}

impl PhaseResidencyConfig {
    /// Resolves effective enablement using tri-state override semantics (`env_override.unwrap_or(qualified_default)`).
    pub(crate) fn resolved_enabled(&self, qualified_default: bool) -> bool {
        self.env_override
            .unwrap_or(self.enabled || qualified_default)
    }

    /// Returns `"explicit-env"` for an explicitly set `FIFI_PHASE_RESIDENCY`,
    /// otherwise `"qualified-default"`.
    pub(crate) fn activation_label(&self) -> &'static str {
        if self.env_override.is_some() {
            "explicit-env"
        } else {
            "qualified-default"
        }
    }

    /// Reads opt-in phase-aware residency configuration from process environment variables.
    /// Defaults to disabled (`FIFI_PHASE_RESIDENCY` unset or `0`).
    pub(crate) fn from_env() -> Result<Self, EngError> {
        let read = |name: &str| -> Result<Option<String>, EngError> {
            match std::env::var(name) {
                Ok(v) => Ok(Some(v)),
                Err(std::env::VarError::NotPresent) => Ok(None),
                Err(std::env::VarError::NotUnicode(_)) => {
                    Err(bad_request(format!("{name} is not valid UTF-8")))
                }
            }
        };
        let mut cfg = Self::parse_env(
            read(ENV_PHASE_RESIDENCY)?.as_deref(),
            read(ENV_PHASE_MARGIN)?.as_deref(),
            read(ENV_PHASE_MIN_GAIN_MS)?.as_deref(),
            read(ENV_PHASE_DWELL)?.as_deref(),
        )?;
        if let Some(raw) = read(ENV_PHASE_PRESEED_FRACTION)? {
            let v: f64 = raw.trim().parse().map_err(|_| {
                bad_request(format!(
                    "{ENV_PHASE_PRESEED_FRACTION}={raw:?} is not a float"
                ))
            })?;
            if !v.is_finite() || !(0.0..=1.0).contains(&v) {
                return Err(bad_request(format!(
                    "{ENV_PHASE_PRESEED_FRACTION} must be in [0.0, 1.0] (got {v})"
                )));
            }
            cfg.preseed_fraction = v;
            cfg.preseed_override = Some(v);
        }
        Ok(cfg)
    }

    pub(crate) fn parse_env(
        enable: Option<&str>,
        margin: Option<&str>,
        min_gain_ms: Option<&str>,
        dwell: Option<&str>,
    ) -> Result<Self, EngError> {
        let mut cfg = Self::default();
        if let Some(raw) = enable {
            match raw.trim().to_ascii_lowercase().as_str() {
                "" | "0" | "false" | "off" | "no" => {
                    cfg.enabled = false;
                    cfg.env_override = Some(false);
                }
                "1" | "true" | "on" | "yes" => {
                    cfg.enabled = true;
                    cfg.env_override = Some(true);
                }
                other => {
                    return Err(bad_request(format!(
                        "{ENV_PHASE_RESIDENCY}={other:?} is invalid (use 0 or 1)"
                    )));
                }
            }
        }
        if let Some(raw) = margin {
            let v: f64 = raw
                .trim()
                .parse()
                .map_err(|_| bad_request(format!("{ENV_PHASE_MARGIN}={raw:?} is not a float")))?;
            if !v.is_finite() || v < 1.0 {
                return Err(bad_request(format!(
                    "{ENV_PHASE_MARGIN} must be finite and >= 1.0 (got {v})"
                )));
            }
            cfg.breakeven_margin = v;
        }
        if let Some(raw) = min_gain_ms {
            let v: f64 = raw.trim().parse().map_err(|_| {
                bad_request(format!("{ENV_PHASE_MIN_GAIN_MS}={raw:?} is not a float"))
            })?;
            if !v.is_finite() || v < 0.0 {
                return Err(bad_request(format!(
                    "{ENV_PHASE_MIN_GAIN_MS} must be finite and >= 0.0 (got {v})"
                )));
            }
            cfg.min_net_gain_ms = v;
        }
        if let Some(raw) = dwell {
            let v: u64 = raw
                .trim()
                .parse()
                .map_err(|_| bad_request(format!("{ENV_PHASE_DWELL}={raw:?} is not an integer")))?;
            cfg.min_dwell_turns = v;
        }
        Ok(cfg)
    }
}

/// Decision returned by [`PhaseResidencyController::evaluate_turn`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct PhaseDecision {
    pub(crate) current_mode: ResidencyMode,
    pub(crate) chosen_mode: ResidencyMode,
    pub(crate) switched: bool,
    pub(crate) expected_savings_ms: f64,
    pub(crate) transition_cost: TransitionCost,
    pub(crate) net_gain_ms: f64,
    pub(crate) reason: &'static str,
}

/// Breakeven-gated phase-aware residency controller with hysteresis and online calibration.
#[derive(Clone, Debug)]
pub(crate) struct PhaseResidencyController {
    geometry: ResidencyGeometry,
    config: PhaseResidencyConfig,
    cost_model: TransitionCostModel,
    warm_bw_calibrated: bool,
    cold_bw_calibrated: bool,
    cost_estimator: ResourceCostEstimator,
    decode_alloc: ResidencyAllocation,
    prefill_alloc: ResidencyAllocation,
    decode_mode_perf: PhaseThroughput,
    prefill_mode_perf: PhaseThroughput,
    current_mode: ResidencyMode,
    turns_in_mode: u64,
    #[cfg(test)]
    total_transitions: u64,
    #[cfg(test)]
    total_migrated_bytes: u64,
}

impl PhaseResidencyController {
    pub(crate) fn new(
        geometry: ResidencyGeometry,
        config: PhaseResidencyConfig,
        cost_model: TransitionCostModel,
        decode_mode_perf: PhaseThroughput,
        prefill_mode_perf: PhaseThroughput,
        initial_mode: ResidencyMode,
    ) -> Self {
        let decode_alloc = geometry.plan_allocation(config.decode_cache_fraction);
        let prefill_alloc = geometry.plan_allocation(config.prefill_cache_fraction);
        let mut cost_estimator = ResourceCostEstimator::new(HardwareClass::DiscreteCuda);
        cost_estimator.sync_from_phase_throughput(
            match initial_mode {
                ResidencyMode::DecodeAdaptiveCache => decode_mode_perf,
                ResidencyMode::PrefillWholeLayer => prefill_mode_perf,
            },
            0.0,
        );
        Self {
            geometry,
            config,
            cost_model,
            warm_bw_calibrated: false,
            cold_bw_calibrated: false,
            cost_estimator,
            decode_alloc,
            prefill_alloc,
            decode_mode_perf,
            prefill_mode_perf,
            current_mode: initial_mode,
            turns_in_mode: config.min_dwell_turns,
            #[cfg(test)]
            total_transitions: 0,
            #[cfg(test)]
            total_migrated_bytes: 0,
        }
    }

    pub(crate) fn current_mode(&self) -> ResidencyMode {
        self.current_mode
    }

    pub(crate) fn preseed_fraction(&self) -> f64 {
        self.config.preseed_fraction
    }

    /// Resolves the effective hot-expert pre-seed fraction for an `I -> H` transition. It
    /// honors an explicit `FIFI_PHASE_RESIDENCY_PRESEED_FRACTION` override. Otherwise, it
    /// queries [`ResourceCostEstimator::should_preseed_decode_cache`]. Thus eager pre-seeding
    /// activates automatically only for calibrated PCIe H2D speed and decode length
    /// that amortize the transfer.
    pub(crate) fn effective_preseed_fraction(
        &self,
        total_cache_bytes: u64,
        expected_decode_tokens: usize,
        now_secs: f64,
    ) -> f64 {
        if let Some(explicit) = self.config.preseed_override {
            return explicit;
        }
        const AUTO_CANDIDATE_FRACTION: f64 = 0.50;
        let candidate_bytes = ((total_cache_bytes as f64) * AUTO_CANDIDATE_FRACTION) as u64;
        // Conservative warmup savings estimate: ~2.5 ms/token over the first min(decode, 128) tokens
        // when cache warmth avoids cold-cache streaming misses after an I -> H rebuild.
        let est_savings_ms = (expected_decode_tokens.min(128) as f64) * 2.5;
        if self.cost_estimator.should_preseed_decode_cache(
            candidate_bytes,
            expected_decode_tokens,
            est_savings_ms,
            self.config.breakeven_margin,
            now_secs,
        ) {
            AUTO_CANDIDATE_FRACTION
        } else {
            self.config.preseed_fraction
        }
    }

    pub(crate) fn cost_estimator(&self) -> &ResourceCostEstimator {
        &self.cost_estimator
    }

    pub(crate) fn cost_estimator_mut(&mut self) -> &mut ResourceCostEstimator {
        &mut self.cost_estimator
    }

    /// The controller on `hardware`: the cost estimator's class, set before the first migration
    /// is observed.
    pub(crate) fn with_hardware(mut self, hardware: HardwareClass) -> Self {
        self.cost_estimator = self.cost_estimator.with_hardware(hardware);
        if !self.warm_bw_calibrated && hardware == HardwareClass::IntegratedCuda {
            self.cost_model.warm_pcie_gb_s = warm_upload_prior_gib_s(None, hardware);
        }
        self
    }

    /// Observes the negotiated PCIe link state on discrete CUDA devices. It invalidates stale PCIe
    /// transfer calibration on a link change or lost identity. For an uncalibrated model (including
    /// after invalidation), it updates the [`TransitionCostModel`] prior on `None -> Some(link)`
    /// or on a link change.
    pub(crate) fn observe_pcie_link(&mut self, link: Option<PcieLinkState>) -> bool {
        let hardware = self.cost_estimator.hardware();
        if hardware != HardwareClass::DiscreteCuda {
            return false;
        }
        let changed = self.cost_estimator.observe_pcie_link(link);
        if changed {
            self.warm_bw_calibrated = false;
        }
        if changed || (link.is_some() && !self.warm_bw_calibrated) {
            self.cost_model.warm_pcie_gb_s = warm_upload_prior_gib_s(link, hardware);
        }
        changed
    }

    pub(crate) fn allocation_for(&self, mode: ResidencyMode) -> &ResidencyAllocation {
        match mode {
            ResidencyMode::DecodeAdaptiveCache => &self.decode_alloc,
            ResidencyMode::PrefillWholeLayer => &self.prefill_alloc,
        }
    }

    pub(crate) fn throughput_for(&self, mode: ResidencyMode) -> PhaseThroughput {
        match mode {
            ResidencyMode::DecodeAdaptiveCache => self.decode_mode_perf,
            ResidencyMode::PrefillWholeLayer => self.prefill_mode_perf,
        }
    }

    #[cfg(test)]
    pub(crate) fn total_transitions(&self) -> u64 {
        self.total_transitions
    }

    #[cfg(test)]
    pub(crate) fn total_migrated_bytes(&self) -> u64 {
        self.total_migrated_bytes
    }

    /// Updates EWMA-calibrated throughput from an observed execution phase.
    pub(crate) fn observe_throughput(
        &mut self,
        mode: ResidencyMode,
        prefill_tok_s: Option<f64>,
        decode_tok_s: Option<f64>,
    ) {
        let alpha = self.config.ewma_alpha.clamp(0.01, 1.0);
        let target = match mode {
            ResidencyMode::DecodeAdaptiveCache => &mut self.decode_mode_perf,
            ResidencyMode::PrefillWholeLayer => &mut self.prefill_mode_perf,
        };
        if let Some(p) = prefill_tok_s
            && p.is_finite()
            && p > 0.0
        {
            target.prefill_tok_s = alpha * p + (1.0 - alpha) * target.prefill_tok_s;
        }
        if let Some(d) = decode_tok_s
            && d.is_finite()
            && d > 0.0
        {
            target.decode_tok_s = alpha * d + (1.0 - alpha) * target.decode_tok_s;
        }
        let synced = *target;
        self.cost_estimator
            .sync_from_phase_throughput(synced, self.turns_in_mode as f64);
    }

    /// Updates EWMA-calibrated warm PCIe bandwidth from an actual weight migration measurement
    /// and forwards the sample to the shared [`ResourceCostEstimator`].
    pub(crate) fn observe_migration_bandwidth(
        &mut self,
        bytes: u64,
        elapsed_ms: f64,
        cold_storage: bool,
    ) {
        self.observe_migration_bandwidth_at(bytes, elapsed_ms, cold_storage, 0.0);
    }

    /// Timestamped variant of [`Self::observe_migration_bandwidth`] for live wall-clock
    /// freshness tracking inside [`ResourceCostEstimator`].
    pub(crate) fn observe_migration_bandwidth_at(
        &mut self,
        bytes: u64,
        elapsed_ms: f64,
        cold_storage: bool,
        now_secs: f64,
    ) {
        if bytes == 0 || !elapsed_ms.is_finite() || elapsed_ms <= 0.0 {
            return;
        }
        let observed_gb_s = ((bytes as f64 / GIB_F64) / (elapsed_ms / 1000.0)).clamp(0.25, 128.0);
        let alpha = self.config.ewma_alpha.clamp(0.01, 1.0);
        let channel = if cold_storage {
            self.cost_model.cold_nvme_gb_s = if self.cold_bw_calibrated {
                alpha * observed_gb_s + (1.0 - alpha) * self.cost_model.cold_nvme_gb_s
            } else {
                self.cold_bw_calibrated = true;
                observed_gb_s
            };
            TransferChannel::NvmeRead
        } else {
            self.cost_model.warm_pcie_gb_s = if self.warm_bw_calibrated {
                alpha * observed_gb_s + (1.0 - alpha) * self.cost_model.warm_pcie_gb_s
            } else {
                self.warm_bw_calibrated = true;
                observed_gb_s
            };
            TransferChannel::HostToDevicePcie
        };
        self.cost_estimator.record_transfer(
            channel,
            bytes,
            elapsed_ms,
            ContentionState::Idle,
            now_secs,
        );
    }

    /// Evaluates a candidate phase transition alongside the unified 9-field
    /// [`ResourceCostEstimator`] contract and [`MemoryHeadroomInput`]
    /// admission check.
    pub(crate) fn evaluate_with_cost_estimator(
        &self,
        turn: WorkloadTurn,
        headroom: MemoryHeadroomInput,
        now_secs: f64,
    ) -> (PhaseDecision, OperationCostEstimate, MemoryAdmissionOutcome) {
        let free_vram = headroom
            .capacity_bytes
            .saturating_sub(headroom.committed_physical_bytes);
        let decision = self.evaluate_turn_at(turn, free_vram, now_secs);
        let req = PhaseTransitionRequest {
            migrated_bytes: decision.transition_cost.bytes_migrated,
            backing_is_nvme: turn.cold_storage,
            physical_memory_delta_bytes: 0,
            temporary_peak_memory_bytes: decision.transition_cost.temp_headroom_bytes,
            expected_turn_savings_ms: decision.expected_savings_ms,
            structural_penalty_ms: decision.transition_cost.structural_ms,
            contention: ContentionState::Idle,
        };
        let (estimate, _structural) = self.cost_estimator.estimate_phase_transition(req, now_secs);
        let admission = ResourceCostEstimator::check_memory_admission(&estimate, headroom);
        (decision, estimate, admission)
    }

    /// Evaluates whether to stay in `current_mode` or transition to the alternate mode for `turn`,
    /// gated by full-fit check, headroom check, dwell hysteresis, and breakeven margin.
    pub(crate) fn evaluate_turn(&self, turn: WorkloadTurn, free_vram_bytes: u64) -> PhaseDecision {
        self.evaluate_turn_at(turn, free_vram_bytes, 0.0)
    }

    fn evaluate_turn_at(
        &self,
        turn: WorkloadTurn,
        free_vram_bytes: u64,
        now_secs: f64,
    ) -> PhaseDecision {
        let current = self.current_mode;
        let alternate = match current {
            ResidencyMode::DecodeAdaptiveCache => ResidencyMode::PrefillWholeLayer,
            ResidencyMode::PrefillWholeLayer => ResidencyMode::DecodeAdaptiveCache,
        };
        let zero_cost = TransitionCost {
            from: current,
            to: current,
            bytes_migrated: 0,
            transfer_ms: 0.0,
            structural_ms: 0.0,
            total_ms: 0.0,
            temp_headroom_bytes: 0,
        };

        if !self.config.enabled {
            return PhaseDecision {
                current_mode: current,
                chosen_mode: current,
                switched: false,
                expected_savings_ms: 0.0,
                transition_cost: zero_cost,
                net_gain_ms: 0.0,
                reason: "disabled",
            };
        }
        if self.geometry.full_expert_fit() {
            return PhaseDecision {
                current_mode: current,
                chosen_mode: current,
                switched: false,
                expected_savings_ms: 0.0,
                transition_cost: zero_cost,
                net_gain_ms: 0.0,
                reason: "full_expert_fit",
            };
        }
        if self.turns_in_mode < self.config.min_dwell_turns {
            return PhaseDecision {
                current_mode: current,
                chosen_mode: current,
                switched: false,
                expected_savings_ms: 0.0,
                transition_cost: zero_cost,
                net_gain_ms: 0.0,
                reason: "hysteresis_dwell",
            };
        }

        let current_ms = self
            .throughput_for(current)
            .turn_ms(turn.fresh_prefill_tokens, turn.decode_tokens);
        let alt_ms = self
            .throughput_for(alternate)
            .turn_ms(turn.fresh_prefill_tokens, turn.decode_tokens);
        let savings_ms = current_ms - alt_ms;

        let use_shared_estimator = if turn.cold_storage {
            self.cold_bw_calibrated || self.cost_estimator.is_storage_degraded()
        } else {
            self.warm_bw_calibrated || self.cost_estimator.observed_pcie_link().is_some()
        };
        let cost = if use_shared_estimator {
            self.cost_model.estimate_with_estimator(
                PhaseEstimateInput {
                    geometry: &self.geometry,
                    from: current,
                    to: alternate,
                    from_alloc: self.allocation_for(current),
                    to_alloc: self.allocation_for(alternate),
                    cold_storage: turn.cold_storage,
                },
                &self.cost_estimator,
                now_secs,
            )
        } else {
            self.cost_model.estimate(
                &self.geometry,
                current,
                alternate,
                self.allocation_for(current),
                self.allocation_for(alternate),
                turn.cold_storage,
            )
        };
        let net_gain_ms = savings_ms - cost.total_ms;

        if free_vram_bytes < cost.temp_headroom_bytes {
            return PhaseDecision {
                current_mode: current,
                chosen_mode: current,
                switched: false,
                expected_savings_ms: savings_ms,
                transition_cost: cost,
                net_gain_ms,
                reason: "insufficient_temp_headroom",
            };
        }

        let margin = self.config.breakeven_margin.max(1.0);
        if savings_ms >= margin * cost.total_ms && net_gain_ms >= self.config.min_net_gain_ms {
            PhaseDecision {
                current_mode: current,
                chosen_mode: alternate,
                switched: true,
                expected_savings_ms: savings_ms,
                transition_cost: cost,
                net_gain_ms,
                reason: "breakeven_admitted",
            }
        } else {
            PhaseDecision {
                current_mode: current,
                chosen_mode: current,
                switched: false,
                expected_savings_ms: savings_ms,
                transition_cost: cost,
                net_gain_ms,
                reason: "below_breakeven",
            }
        }
    }

    /// Evaluates and commits a turn transition, advancing dwell and migration telemetry.
    pub(crate) fn step_turn(&mut self, turn: WorkloadTurn, free_vram_bytes: u64) -> PhaseDecision {
        let decision = self.evaluate_turn(turn, free_vram_bytes);
        if decision.switched {
            self.current_mode = decision.chosen_mode;
            self.turns_in_mode = 1;
            #[cfg(test)]
            {
                self.total_transitions = self.total_transitions.saturating_add(1);
                self.total_migrated_bytes = self
                    .total_migrated_bytes
                    .saturating_add(decision.transition_cost.bytes_migrated);
            }
        } else {
            self.turns_in_mode = self.turns_in_mode.saturating_add(1);
        }
        decision
    }
    /// Resets the controller to `mode` without charging a transition. Callers use this to return a
    /// cancelled or reset session to its baseline decode residency.
    pub(crate) fn force_mode(&mut self, mode: ResidencyMode) {
        self.current_mode = mode;
        self.turns_in_mode = self.config.min_dwell_turns;
    }
}

/// Aggregated session benchmark summary for comparing Static H, Static I, Dynamic J, and Oracle.
#[cfg(test)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct PolicySummary {
    pub(crate) total_ms: f64,
    pub(crate) compute_ms: f64,
    pub(crate) transition_ms: f64,
    pub(crate) transitions: u64,
    pub(crate) migrated_mib: f64,
}

/// Complete four-way policy comparison over an identical workload trace and VRAM budget.
#[cfg(test)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct FourWayComparison {
    /// Static Arm H (`DecodeAdaptiveCache` throughout).
    pub(crate) static_h: PolicySummary,
    /// Static Arm I (`PrefillWholeLayer` throughout).
    pub(crate) static_i: PolicySummary,
    /// Online Dynamic Arm J (breakeven-gated with hysteresis).
    pub(crate) dynamic_j: PolicySummary,
    /// Exact DP Offline Oracle (minimum achievable wall time over the full trace).
    pub(crate) offline_oracle: PolicySummary,
}

/// Evaluates Static H, Static I, Dynamic J (online), and an exact DP Offline Oracle on `turns`.
///
/// For turn-internal split-phase sessions (turns with both large prefill AND large decode), callers
/// may split each turn into two sub-phases. Represent each turn
/// as `[WorkloadTurn(prefill, 0), WorkloadTurn(0, decode)]`. Then the controller and oracle can
/// also decide whether to switch *between* prefill and decode.
#[cfg(test)]
pub(crate) fn compare_four_policies(
    geometry: &ResidencyGeometry,
    config: PhaseResidencyConfig,
    cost_model: TransitionCostModel,
    decode_mode_perf: PhaseThroughput,
    prefill_mode_perf: PhaseThroughput,
    turns: &[WorkloadTurn],
    free_vram_bytes: u64,
) -> FourWayComparison {
    let run_static = |perf: PhaseThroughput| -> PolicySummary {
        let compute_ms: f64 = turns
            .iter()
            .map(|t| perf.turn_ms(t.fresh_prefill_tokens, t.decode_tokens))
            .sum();
        PolicySummary {
            total_ms: compute_ms,
            compute_ms,
            transition_ms: 0.0,
            transitions: 0,
            migrated_mib: 0.0,
        }
    };

    let static_h = run_static(decode_mode_perf);
    let static_i = run_static(prefill_mode_perf);

    // Online Dynamic J starting from DecodeAdaptiveCache (the safe default steady-state mode).
    let mut active_cfg = config;
    active_cfg.enabled = true;
    let mut ctrl = PhaseResidencyController::new(
        geometry.clone(),
        active_cfg,
        cost_model,
        decode_mode_perf,
        prefill_mode_perf,
        ResidencyMode::DecodeAdaptiveCache,
    );
    let mut dyn_compute = 0.0;
    let mut dyn_trans = 0.0;
    for &turn in turns {
        let dec = ctrl.step_turn(turn, free_vram_bytes);
        if dec.switched {
            dyn_trans += dec.transition_cost.total_ms;
        }
        dyn_compute += ctrl
            .throughput_for(dec.chosen_mode)
            .turn_ms(turn.fresh_prefill_tokens, turn.decode_tokens);
    }
    let dynamic_j = PolicySummary {
        total_ms: dyn_compute + dyn_trans,
        compute_ms: dyn_compute,
        transition_ms: dyn_trans,
        transitions: ctrl.total_transitions(),
        migrated_mib: ctrl.total_migrated_bytes() as f64 / MIB,
    };

    // Exact DP Offline Oracle over states {0: DecodeAdaptiveCache, 1: PrefillWholeLayer}.
    let alloc_h = geometry.plan_allocation(config.decode_cache_fraction);
    let alloc_i = geometry.plan_allocation(config.prefill_cache_fraction);
    let modes = [
        ResidencyMode::DecodeAdaptiveCache,
        ResidencyMode::PrefillWholeLayer,
    ];
    let allocs = [&alloc_h, &alloc_i];
    let perfs = [decode_mode_perf, prefill_mode_perf];

    // DP state: (total_ms, compute_ms, transition_ms, transitions, migrated_bytes).
    // Initial state starts in DecodeAdaptiveCache (index 0) at 0 cost; starting in PrefillWholeLayer
    // pays zero initial startup penalty (choosing initial residency at load time is free).
    let mut dp = [
        (0.0f64, 0.0f64, 0.0f64, 0u64, 0u64),
        (0.0f64, 0.0f64, 0.0f64, 0u64, 0u64),
    ];
    for &turn in turns {
        let mut next = [(f64::INFINITY, 0.0, 0.0, 0u64, 0u64); 2];
        for dst in 0..2 {
            let run_ms = perfs[dst].turn_ms(turn.fresh_prefill_tokens, turn.decode_tokens);
            for src in 0..2 {
                let tc = if src == dst {
                    TransitionCost {
                        from: modes[src],
                        to: modes[dst],
                        bytes_migrated: 0,
                        transfer_ms: 0.0,
                        structural_ms: 0.0,
                        total_ms: 0.0,
                        temp_headroom_bytes: 0,
                    }
                } else {
                    cost_model.estimate(
                        geometry,
                        modes[src],
                        modes[dst],
                        allocs[src],
                        allocs[dst],
                        turn.cold_storage,
                    )
                };
                let cand_total = dp[src].0 + tc.total_ms + run_ms;
                if cand_total < next[dst].0 {
                    next[dst] = (
                        cand_total,
                        dp[src].1 + run_ms,
                        dp[src].2 + tc.total_ms,
                        dp[src].3 + u64::from(src != dst),
                        dp[src].4.saturating_add(tc.bytes_migrated),
                    );
                }
            }
        }
        dp = next;
    }
    let best = if dp[0].0 <= dp[1].0 { dp[0] } else { dp[1] };
    let offline_oracle = PolicySummary {
        total_ms: best.0,
        compute_ms: best.1,
        transition_ms: best.2,
        transitions: best.3,
        migrated_mib: best.4 as f64 / MIB,
    };

    FourWayComparison {
        static_h,
        static_i,
        dynamic_j,
        offline_oracle,
    }
}

/// Progressive physical KV allocation policy decoupled from logical context ceiling.
///
/// Environment switch arming opt-in runtime progressive physical KV allocation (default-off).
pub(crate) const ENV_PROGRESSIVE_KV: &str = "FIFI_PROGRESSIVE_KV";
/// Initial physical KV token rung for armed progressive allocation (default `16384`).
pub(crate) const ENV_PROGRESSIVE_KV_INIT_TOKENS: &str = "FIFI_PROGRESSIVE_KV_INIT_TOKENS";
/// Optional fixed additive growth increment in tokens (unset or 0 uses doubling rungs).
pub(crate) const ENV_PROGRESSIVE_KV_STEP_TOKENS: &str = "FIFI_PROGRESSIVE_KV_STEP_TOKENS";
/// Whether empty-session reset contracts physical KV back to the initial rung (default `true`
/// with `FIFI_PROGRESSIVE_KV=1`).
pub(crate) const ENV_PROGRESSIVE_KV_CONTRACT_ON_RESET: &str =
    "FIFI_PROGRESSIVE_KV_CONTRACT_ON_RESET";

/// Default initial physical KV rung (`16K` tokens, aligned to Honeycomb `128`-token blocks).
pub(crate) const DEFAULT_PROGRESSIVE_KV_INIT_TOKENS: usize = 16_384;
/// Default Honeycomb block alignment (`128` tokens).
pub(crate) const DEFAULT_PROGRESSIVE_KV_BLOCK_TOKENS: usize = 128;

/// Parses [`ENV_PROGRESSIVE_KV_STEP_TOKENS`] after trimming whitespace.
/// Returns `Ok(None)` for `0`, `Ok(Some(n))` for positive integers, and
/// `Err(EngError::BadRequest)` for empty, negative, non-numeric, or overflowing inputs.
pub(crate) fn parse_step_tokens(raw: &str) -> Result<Option<usize>, EngError> {
    let v: usize = raw.trim().parse().map_err(|_| {
        bad_request(format!(
            "{ENV_PROGRESSIVE_KV_STEP_TOKENS}={raw:?} is not a non-negative integer"
        ))
    })?;
    Ok((v > 0).then_some(v))
}

/// Shared runtime environment policy for progressive physical KV allocation.
///
/// Uses a tri-state override (`env_override.unwrap_or(qualified_default)`):
/// - `FIFI_PROGRESSIVE_KV=1` explicitly requests progressive allocation.
/// - `FIFI_PROGRESSIVE_KV=0` explicitly disables progressive allocation (rollback).
/// - Unset delegates to `qualified_default` (true on qualified memory-constrained partial-fit
///   execution paths, and false on unqualified or full-fit paths).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ProgressiveKvRuntimePolicy {
    pub(crate) env_override: Option<bool>,
    pub(crate) initial_tokens: usize,
    pub(crate) step_tokens: Option<usize>,
    pub(crate) block_tokens: usize,
    pub(crate) contract_on_reset: bool,
}

impl Default for ProgressiveKvRuntimePolicy {
    fn default() -> Self {
        Self {
            env_override: None,
            initial_tokens: DEFAULT_PROGRESSIVE_KV_INIT_TOKENS,
            step_tokens: None,
            block_tokens: DEFAULT_PROGRESSIVE_KV_BLOCK_TOKENS,
            contract_on_reset: true,
        }
    }
}

crate::family::switch_table::switch_table! {
    pub(crate) enum GrowthSwitch {
        KeepCache = "FIFI_PROGRESSIVE_KV_KEEP_CACHE", false;
    }
}

impl ProgressiveKvRuntimePolicy {
    pub(crate) fn from_env() -> Result<Self, EngError> {
        Self::from_lookup(|k| std::env::var(k).ok())
    }

    pub(crate) fn from_lookup<F>(lookup: F) -> Result<Self, EngError>
    where
        F: Fn(&str) -> Option<String>,
    {
        let mut policy = Self::default();
        if let Some(raw) = lookup(ENV_PROGRESSIVE_KV)
            && !raw.trim().is_empty()
        {
            policy.env_override = Some(parse_progressive_bool(ENV_PROGRESSIVE_KV, &raw)?);
        }
        if let Some(raw) = lookup(ENV_PROGRESSIVE_KV_INIT_TOKENS) {
            let v: usize = raw.trim().parse().map_err(|_| {
                bad_request(format!(
                    "{ENV_PROGRESSIVE_KV_INIT_TOKENS}={raw:?} is not a positive integer"
                ))
            })?;
            if v == 0 {
                return Err(bad_request(format!(
                    "{ENV_PROGRESSIVE_KV_INIT_TOKENS} must be > 0"
                )));
            }
            policy.initial_tokens = v;
        }
        if let Some(raw) = lookup(ENV_PROGRESSIVE_KV_STEP_TOKENS) {
            policy.step_tokens = parse_step_tokens(&raw)?;
        }
        if let Some(raw) = lookup(ENV_PROGRESSIVE_KV_CONTRACT_ON_RESET) {
            policy.contract_on_reset =
                parse_progressive_bool(ENV_PROGRESSIVE_KV_CONTRACT_ON_RESET, &raw)?;
        }
        Ok(policy)
    }

    /// Resolves effective activation from `env_override.unwrap_or(qualified_default)`.
    pub(crate) fn resolved_enabled(&self, qualified_default: bool) -> bool {
        self.env_override.unwrap_or(qualified_default)
    }

    /// Initial physical KV capacity for a session with logical ceiling `logical_max_tokens`.
    /// Returns `None` for disabled progressive allocation on this path, or for `logical_max_tokens`
    /// already fitting in the initial rung.
    pub(crate) fn initial_physical_for(
        &self,
        logical_max_tokens: usize,
        qualified_default: bool,
    ) -> Option<usize> {
        if !self.resolved_enabled(qualified_default) {
            return None;
        }
        let init = self.align(self.initial_tokens);
        (logical_max_tokens > init).then_some(init)
    }

    /// Computes the next physical rung `>= needed_tokens` (clamped to `logical_max_tokens`).
    /// Supports both power-of-two doubling (`step_tokens = None`: `16K -> 32K -> 64K -> 128K`)
    /// and finer-grained additive increments (`step_tokens = Some(16K)`: `16K -> 32K -> 48K -> ...`).
    pub(crate) fn next_rung_for(
        &self,
        current_physical: usize,
        needed_tokens: usize,
        logical_max_tokens: usize,
    ) -> Result<Option<usize>, EngError> {
        if needed_tokens > logical_max_tokens {
            return Err(bad_request(format!(
                "requested context {needed_tokens} exceeds logical ceiling {logical_max_tokens}"
            )));
        }
        if needed_tokens <= current_physical {
            return Ok(None);
        }
        let mut rung = current_physical.max(self.align(self.initial_tokens));
        match self.step_tokens {
            Some(step) => {
                let inc = self.align(step);
                while rung < needed_tokens && rung < logical_max_tokens {
                    rung = rung.saturating_add(inc).min(logical_max_tokens);
                }
            }
            None => {
                while rung < needed_tokens && rung < logical_max_tokens {
                    rung = rung.saturating_mul(2).min(logical_max_tokens);
                }
            }
        }
        let aligned = self.align(rung).min(logical_max_tokens);
        Ok((aligned > current_physical).then_some(aligned))
    }

    fn align(&self, tokens: usize) -> usize {
        let b = self.block_tokens.max(1);
        tokens.div_ceil(b).saturating_mul(b)
    }
}

fn parse_progressive_bool(name: &str, raw: &str) -> Result<bool, EngError> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Ok(false);
    }
    crate::env_switch::parse_bool_word_yes_no(trimmed).ok_or_else(|| {
        bad_request(format!(
            "{name}={:?} is not a boolean",
            trimmed.to_ascii_lowercase()
        ))
    })
}

/// Physical KV capacity does not reserve `logical_max_tokens` of VRAM at startup, avoiding
/// premature loss of expert-cache residency. It grows along discrete block-aligned rungs,
/// for example Honeycomb `128`-token blocks grouped into `8K -> 16K -> 32K -> 64K -> 128K` rungs.
/// It reclaims expert-cache slots on demand. It strictly preserves
/// `kv_physical_bytes + expert_budget_bytes <= total_arbitrable_bytes`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct ProgressiveKvConfig {
    /// Advertised logical context ceiling exposed to the server/session.
    pub(crate) logical_max_tokens: usize,
    /// Fixed per-visit/scratch KV base overhead bytes independent of sequence length (e.g. tables,
    /// local sliding-window rings).
    pub(crate) fixed_kv_base_bytes: u64,
    /// Linear physical bytes per retained global context token (e.g. `~17,826 B/tok` for Inkling-2
    /// 48-visit Q8 global KV rings).
    pub(crate) kv_bytes_per_token: u64,
    /// Total VRAM shared between physical KV rings/blocks and MoE expert residency/cache
    /// (excludes dense weights and capacity-aware headroom).
    pub(crate) total_arbitrable_bytes: u64,
    /// Minimum physical KV token capacity allocated at startup (must be `<= logical_max_tokens`).
    pub(crate) initial_physical_tokens: usize,
    /// Allocation block alignment (matches Honeycomb `KV8_BT_BLOCK_TOKENS = 128`).
    pub(crate) block_tokens: usize,
    /// Minimum free tokens before triggering the next physical rung growth.
    pub(crate) growth_headroom_tokens: usize,
    /// Rung increment in tokens. `None` doubles the rung (`16K -> 32K -> 64K -> 128K`). `Some(n)`
    /// grows in fixed block-aligned steps (`16K -> 32K -> 48K`). Each step then gives back a
    /// smaller slice of expert VRAM. A turn that only just exceeds a rung no longer needs the
    /// whole next doubling. Mirrors [`ProgressiveKvRuntimePolicy::step_tokens`].
    pub(crate) growth_step_tokens: Option<usize>,
}

impl ProgressiveKvConfig {
    /// Physical KV bytes required for `tokens` retained context positions.
    pub(crate) fn kv_bytes_for(&self, tokens: usize) -> u64 {
        let aligned = self.align_tokens(tokens);
        self.fixed_kv_base_bytes
            .saturating_add((aligned as u64).saturating_mul(self.kv_bytes_per_token))
    }

    /// Expert VRAM budget remaining for `tokens` of committed physical KV.
    pub(crate) fn expert_budget_for(&self, tokens: usize) -> u64 {
        self.total_arbitrable_bytes
            .saturating_sub(self.kv_bytes_for(tokens))
    }

    /// Next rung that satisfies `populated_tokens + growth_headroom_tokens`, aligned to
    /// `block_tokens` and clamped to `logical_max_tokens`. Without a step it is the next
    /// power-of-two rung. With a step it is the next multiple of `growth_step_tokens` above the
    /// initial rung.
    pub(crate) fn target_rung(&self, populated_tokens: usize) -> usize {
        let required = populated_tokens
            .saturating_add(self.growth_headroom_tokens)
            .max(self.initial_physical_tokens);
        if required >= self.logical_max_tokens {
            return self.align_tokens(self.logical_max_tokens);
        }
        let floor = self.block_tokens.max(1);
        let mut rung = self.initial_physical_tokens.max(floor);
        match self.growth_step_tokens {
            // A step of zero is reachable only from code: the environment reader maps `0` to
            // `None`. It then grows by one block per rung.
            Some(step) => {
                let inc = self.align_tokens(step).max(floor);
                while rung < required && rung < self.logical_max_tokens {
                    rung = rung.saturating_add(inc).min(self.logical_max_tokens);
                }
            }
            None => {
                while rung < required && rung < self.logical_max_tokens {
                    rung = rung.saturating_mul(2).min(self.logical_max_tokens);
                }
            }
        }
        self.align_tokens(rung.min(self.logical_max_tokens))
    }

    fn align_tokens(&self, tokens: usize) -> usize {
        let b = self.block_tokens.max(1);
        tokens.div_ceil(b).saturating_mul(b)
    }
}

/// Action returned on a progressive physical KV rung transition triggered by populated context.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct KvGrowthStep {
    pub(crate) old_physical_tokens: usize,
    pub(crate) new_physical_tokens: usize,
    pub(crate) added_kv_bytes: u64,
    pub(crate) new_kv_bytes: u64,
    pub(crate) new_expert_budget_bytes: u64,
    pub(crate) saved_vs_fixed_bytes: u64,
    pub(crate) cache_slots_reclaimed: usize,
    pub(crate) whole_layers_demoted: usize,
}

/// Action returned on idle/post-burst demand drops large enough to contract physical KV back toward
/// `initial_physical_tokens`. This returns physical VRAM to expert residency.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct KvContractionStep {
    pub(crate) old_physical_tokens: usize,
    pub(crate) new_physical_tokens: usize,
    pub(crate) freed_kv_bytes: u64,
    pub(crate) new_kv_bytes: u64,
    pub(crate) new_expert_budget_bytes: u64,
    pub(crate) saved_vs_fixed_bytes: u64,
    pub(crate) cache_slots_gained: usize,
    pub(crate) whole_layers_promoted: usize,
}

/// Stateful progressive physical KV / expert-budget arbitrator.
#[derive(Clone, Debug)]
pub(crate) struct ProgressiveKvArbitrator {
    cfg: ProgressiveKvConfig,
    base_geometry: ResidencyGeometry,
    cache_fraction: f64,
    physical_tokens: usize,
    current_alloc: ResidencyAllocation,
}

impl ProgressiveKvArbitrator {
    pub(crate) fn new(
        cfg: ProgressiveKvConfig,
        mut geometry: ResidencyGeometry,
        cache_fraction: f64,
    ) -> Result<Self, EngError> {
        if cfg.logical_max_tokens == 0 || cfg.initial_physical_tokens == 0 {
            return Err(bad_request(
                "logical_max_tokens and initial_physical_tokens must be > 0",
            ));
        }
        let physical_tokens = cfg.target_rung(0);
        let kv_bytes = cfg.kv_bytes_for(physical_tokens);
        if kv_bytes > cfg.total_arbitrable_bytes {
            return Err(bad_request(
                "initial physical KV allocation exceeds total_arbitrable_bytes",
            ));
        }
        geometry.expert_budget_bytes = cfg.total_arbitrable_bytes.saturating_sub(kv_bytes);
        let current_alloc = geometry.plan_allocation(cache_fraction);
        Ok(Self {
            cfg,
            base_geometry: geometry,
            cache_fraction,
            physical_tokens,
            current_alloc,
        })
    }

    pub(crate) fn physical_tokens(&self) -> usize {
        self.physical_tokens
    }

    /// Total logical expert bytes of the model geometry this arbitrator contracts and expands.
    pub(crate) fn total_expert_logical_bytes(&self) -> u64 {
        self.base_geometry.total_expert_bytes()
    }

    pub(crate) fn current_allocation(&self) -> &ResidencyAllocation {
        &self.current_alloc
    }

    pub(crate) fn saved_vs_fixed_bytes(&self) -> u64 {
        let fixed = self.cfg.kv_bytes_for(self.cfg.logical_max_tokens);
        let cur = self.cfg.kv_bytes_for(self.physical_tokens);
        fixed.saturating_sub(cur)
    }

    /// Advances physical KV commitment as `populated_tokens` approaches the current rung. Reclaims
    /// adaptive cache slots / whole layers as needed to stay within zero-net-VRAM.
    pub(crate) fn ensure_capacity(
        &mut self,
        populated_tokens: usize,
    ) -> Result<Option<KvGrowthStep>, EngError> {
        if populated_tokens > self.cfg.logical_max_tokens {
            return Err(bad_request(format!(
                "populated_tokens {populated_tokens} exceeds logical_max_tokens {}",
                self.cfg.logical_max_tokens
            )));
        }
        let target = self.cfg.target_rung(populated_tokens);
        if target <= self.physical_tokens {
            return Ok(None);
        }
        let old_tokens = self.physical_tokens;
        let old_kv = self.cfg.kv_bytes_for(old_tokens);
        let new_kv = self.cfg.kv_bytes_for(target);
        if new_kv > self.cfg.total_arbitrable_bytes {
            return Err(bad_request(
                "target physical KV rung exceeds total_arbitrable_bytes",
            ));
        }
        let new_expert_budget = self.cfg.total_arbitrable_bytes.saturating_sub(new_kv);
        let mut next_geom = self.base_geometry.clone();
        next_geom.expert_budget_bytes = new_expert_budget;
        let next_alloc = next_geom.plan_allocation(self.cache_fraction);

        let cache_slots_reclaimed = self
            .current_alloc
            .cache_slots
            .saturating_sub(next_alloc.cache_slots);
        let whole_layers_demoted = self
            .current_alloc
            .whole_layers
            .len()
            .saturating_sub(next_alloc.whole_layers.len());

        self.physical_tokens = target;
        self.base_geometry = next_geom;
        self.current_alloc = next_alloc;

        Ok(Some(KvGrowthStep {
            old_physical_tokens: old_tokens,
            new_physical_tokens: target,
            added_kv_bytes: new_kv.saturating_sub(old_kv),
            new_kv_bytes: new_kv,
            new_expert_budget_bytes: new_expert_budget,
            saved_vs_fixed_bytes: self.saved_vs_fixed_bytes(),
            cache_slots_reclaimed,
            whole_layers_demoted,
        }))
    }

    fn contraction_target_rung(&self, active_required_tokens: usize) -> Option<usize> {
        let floor_rung = self.cfg.target_rung(0);
        if self.physical_tokens <= floor_rung {
            return None;
        }
        let mut target = self.cfg.target_rung(active_required_tokens).max(floor_rung);
        while target < self.physical_tokens
            && active_required_tokens > 0
            && active_required_tokens.saturating_mul(100) > target.saturating_mul(75)
        {
            target = target
                .saturating_mul(2)
                .min(self.cfg.logical_max_tokens)
                .min(self.physical_tokens);
            target = self.cfg.align_tokens(target).min(self.physical_tokens);
        }
        (target < self.physical_tokens).then_some(target)
    }

    /// Read-only check matching [`Self::maybe_contract`]'s exact contraction rung predicate.
    pub(crate) fn would_contract(&self, active_required_tokens: usize) -> bool {
        self.contraction_target_rung(active_required_tokens)
            .is_some()
    }

    /// Contracts physical KV commitment back toward `initial_physical_tokens` on active demand
    /// below a lower rung with symmetric hysteresis. Hysteresis requires
    /// `active_required_tokens == 0` or `<= 75%` of the chosen target rung. The method steps down
    /// to the smallest safe lower rung instead of skipping intermediate rungs.
    pub(crate) fn maybe_contract(
        &mut self,
        active_required_tokens: usize,
    ) -> Result<Option<KvContractionStep>, EngError> {
        let Some(target) = self.contraction_target_rung(active_required_tokens) else {
            return Ok(None);
        };
        let old_tokens = self.physical_tokens;
        let old_kv = self.cfg.kv_bytes_for(old_tokens);
        let new_kv = self.cfg.kv_bytes_for(target);
        let new_expert_budget = self.cfg.total_arbitrable_bytes.saturating_sub(new_kv);
        let mut next_geom = self.base_geometry.clone();
        next_geom.expert_budget_bytes = new_expert_budget;
        let next_alloc = next_geom.plan_allocation(self.cache_fraction);

        let cache_slots_gained = next_alloc
            .cache_slots
            .saturating_sub(self.current_alloc.cache_slots);
        let whole_layers_promoted = next_alloc
            .whole_layers
            .len()
            .saturating_sub(self.current_alloc.whole_layers.len());

        self.physical_tokens = target;
        self.base_geometry = next_geom;
        self.current_alloc = next_alloc;

        Ok(Some(KvContractionStep {
            old_physical_tokens: old_tokens,
            new_physical_tokens: target,
            freed_kv_bytes: old_kv.saturating_sub(new_kv),
            new_kv_bytes: new_kv,
            new_expert_budget_bytes: new_expert_budget,
            saved_vs_fixed_bytes: self.saved_vs_fixed_bytes(),
            cache_slots_gained,
            whole_layers_promoted,
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Inkling-2-Mini IQ1_M on a constrained 6 GiB GPU with Q8 KV (~3.1 GiB expert budget,
    /// 24 physical layers, looped core layers 6..18 visited 3x/token, outer layers 1x/token).
    fn inkling_constrained_iq1m_geometry() -> ResidencyGeometry {
        let mut visits = vec![1usize; 24];
        for v in visits.iter_mut().take(18).skip(6) {
            *v = 3;
        }
        let layer_bytes = vec![228 * 1024 * 1024; 24];
        let expert_budget = 3_100 * 1024 * 1024; // ~3.03 GiB after dense + Q8 KV + 724 MiB headroom
        ResidencyGeometry::new(layer_bytes, visits, 128, expert_budget).unwrap()
    }

    #[test]
    fn mixed_cache_layers_use_their_own_slot_bytes() {
        // One slot costs ten bytes in the repeated layer and two bytes in the other.
        let plan = |budget, fraction| {
            ResidencyGeometry::new(vec![8, 40], vec![1, 3], 4, budget)
                .unwrap()
                .plan_allocation(fraction)
        };
        let small = plan(9, 1.0);
        assert_eq!((small.cache_slots, small.cache_bytes), (4, 8));
        let priority = plan(10, 1.0);
        assert_eq!((priority.cache_slots, priority.cache_bytes), (1, 10));
        let mixed = plan(18, 0.0);
        assert_eq!(mixed.whole_layers, [0]);
        assert_eq!((mixed.cache_slots, mixed.cache_bytes), (1, 10));
    }

    #[test]
    fn zero_net_vram_allocation_prioritizes_looped_core_layers() {
        let geom = inkling_constrained_iq1m_geometry();
        let h = geom.plan_allocation(DEFAULT_DECODE_CACHE_FRACTION);
        let i = geom.plan_allocation(DEFAULT_PREFILL_CACHE_FRACTION);

        assert!(h.total_bytes() <= geom.expert_budget_bytes);
        assert!(i.total_bytes() <= geom.expert_budget_bytes);
        // Arm H keeps ~3 core layers + large adaptive cache; Arm I keeps ~13 whole layers.
        assert_eq!(h.whole_layers, vec![6, 7, 8]);
        assert!(
            h.cache_slots > 1000,
            "expected >1000 cache slots in Arm H, got {}",
            h.cache_slots
        );
        assert!(
            i.whole_layers.len() >= 12,
            "expected >=12 whole layers in Arm I, got {}",
            i.whole_layers.len()
        );
        // All 12 looped core layers (6..18) are prioritized ahead of 1x outer layers.
        for core in 6..18 {
            assert!(
                i.whole_layers.contains(&core),
                "core layer {core} must be prioritized"
            );
        }
        assert!(i.visit_coverage_ratio > h.visit_coverage_ratio);
    }

    #[test]
    fn breakeven_gate_blocks_unprofitable_short_turns_and_admits_repo_ingest() {
        let geom = inkling_constrained_iq1m_geometry();
        // Measured constrained 6 GiB GPU IQ1_M Q8 throughput (Arm H vs Arm I).
        let perf_h = PhaseThroughput {
            prefill_tok_s: 13.23,
            decode_tok_s: 10.19,
        };
        let perf_i = PhaseThroughput {
            prefill_tok_s: 28.34,
            decode_tok_s: 5.33,
        };
        let cfg = PhaseResidencyConfig {
            enabled: true,
            ..Default::default()
        };
        let cost = TransitionCostModel::default();
        let mut ctrl = PhaseResidencyController::new(
            geom,
            cfg,
            cost,
            perf_h,
            perf_i,
            ResidencyMode::DecodeAdaptiveCache,
        );

        // Short 64-token tool reply + 256-token decode: stay in DecodeAdaptiveCache!
        let short_turn = WorkloadTurn {
            fresh_prefill_tokens: 64,
            decode_tokens: 256,
            cold_storage: false,
        };
        let d1 = ctrl.step_turn(short_turn, 724 * 1024 * 1024);
        assert!(!d1.switched);
        assert_eq!(d1.chosen_mode, ResidencyMode::DecodeAdaptiveCache);

        // Large 4,096-token repository ingestion prefill phase: savings (~165s) >> transition (~0.25s)!
        let repo_prefill = WorkloadTurn {
            fresh_prefill_tokens: 4096,
            decode_tokens: 0,
            cold_storage: false,
        };
        let d2 = ctrl.step_turn(repo_prefill, 724 * 1024 * 1024);
        assert!(d2.switched);
        assert_eq!(d2.chosen_mode, ResidencyMode::PrefillWholeLayer);
        assert_eq!(d2.reason, "breakeven_admitted");
        assert!(d2.net_gain_ms > 100_000.0);

        // Following 1,024-token reasoning decode phase: savings (~91s) >> transition (~0.085s)!
        let long_decode = WorkloadTurn {
            fresh_prefill_tokens: 0,
            decode_tokens: 1024,
            cold_storage: false,
        };
        let d3 = ctrl.step_turn(long_decode, 724 * 1024 * 1024);
        assert!(d3.switched);
        assert_eq!(d3.chosen_mode, ResidencyMode::DecodeAdaptiveCache);
        assert!(d3.net_gain_ms > 80_000.0);
    }

    #[test]
    fn four_way_comparison_dynamic_j_beats_both_static_h_and_static_i_on_coding_session() {
        let geom = inkling_constrained_iq1m_geometry();
        let perf_h = PhaseThroughput {
            prefill_tok_s: 13.23,
            decode_tok_s: 10.19,
        };
        let perf_i = PhaseThroughput {
            prefill_tok_s: 28.34,
            decode_tok_s: 5.33,
        };
        let cost = TransitionCostModel::default();
        let cfg = PhaseResidencyConfig {
            enabled: true,
            ..Default::default()
        };

        // Realistic multi-turn coding-agent session split into prefill & decode phases:
        // Turn 1: repo ingest (8,192 prefill -> 512 decode)
        // Turn 2: small tool result (128 prefill -> 1,024 reasoning decode)
        // Turn 3: large diff + test log (4,096 prefill -> 768 decode)
        // Turn 4: small follow-up (64 prefill -> 512 decode)
        let session = [
            WorkloadTurn {
                fresh_prefill_tokens: 8192,
                decode_tokens: 0,
                cold_storage: false,
            },
            WorkloadTurn {
                fresh_prefill_tokens: 0,
                decode_tokens: 512,
                cold_storage: false,
            },
            WorkloadTurn {
                fresh_prefill_tokens: 128,
                decode_tokens: 1024,
                cold_storage: false,
            },
            WorkloadTurn {
                fresh_prefill_tokens: 4096,
                decode_tokens: 0,
                cold_storage: false,
            },
            WorkloadTurn {
                fresh_prefill_tokens: 0,
                decode_tokens: 768,
                cold_storage: false,
            },
            WorkloadTurn {
                fresh_prefill_tokens: 64,
                decode_tokens: 512,
                cold_storage: false,
            },
        ];

        let cmp = compare_four_policies(
            &geom,
            cfg,
            cost,
            perf_h,
            perf_i,
            &session,
            724 * 1024 * 1024,
        );
        // Dynamic J strictly beats BOTH Static H and Static I and tracks close to Offline Oracle!
        assert!(
            cmp.dynamic_j.total_ms < cmp.static_h.total_ms,
            "Dynamic J ({:.1}ms) must beat Static H ({:.1}ms)",
            cmp.dynamic_j.total_ms,
            cmp.static_h.total_ms
        );
        assert!(
            cmp.dynamic_j.total_ms < cmp.static_i.total_ms,
            "Dynamic J ({:.1}ms) must beat Static I ({:.1}ms)",
            cmp.dynamic_j.total_ms,
            cmp.static_i.total_ms
        );
        assert!(
            cmp.offline_oracle.total_ms <= cmp.dynamic_j.total_ms + 1e-6,
            "Offline Oracle ({:.1}ms) is a lower bound on Dynamic J ({:.1}ms)",
            cmp.offline_oracle.total_ms,
            cmp.dynamic_j.total_ms
        );
        // Dynamic J stays within 1% of the theoretical offline oracle on this workload!
        assert!(
            cmp.dynamic_j.total_ms <= cmp.offline_oracle.total_ms * 1.01,
            "Dynamic J ({:.1}ms) drifted from Oracle ({:.1}ms)",
            cmp.dynamic_j.total_ms,
            cmp.offline_oracle.total_ms
        );
    }

    #[test]
    fn full_fit_and_disabled_config_never_transition() {
        let full_geom = ResidencyGeometry::uniform(4, 32, 100 << 20, 500 << 20).unwrap();
        let perf_h = PhaseThroughput {
            prefill_tok_s: 20.0,
            decode_tok_s: 10.0,
        };
        let perf_i = PhaseThroughput {
            prefill_tok_s: 40.0,
            decode_tok_s: 5.0,
        };
        let cfg = PhaseResidencyConfig {
            enabled: true,
            ..Default::default()
        };
        let ctrl = PhaseResidencyController::new(
            full_geom,
            cfg,
            TransitionCostModel::default(),
            perf_h,
            perf_i,
            ResidencyMode::DecodeAdaptiveCache,
        );
        let dec = ctrl.evaluate_turn(
            WorkloadTurn {
                fresh_prefill_tokens: 16384,
                decode_tokens: 0,
                cold_storage: false,
            },
            1 << 30,
        );
        assert!(!dec.switched);
        assert_eq!(dec.reason, "full_expert_fit");

        // Disabled default config never transitions even on partial-fit geometry.
        let partial_geom = inkling_constrained_iq1m_geometry();
        let disabled_ctrl = PhaseResidencyController::new(
            partial_geom,
            PhaseResidencyConfig::default(),
            TransitionCostModel::default(),
            perf_h,
            perf_i,
            ResidencyMode::DecodeAdaptiveCache,
        );
        let dec2 = disabled_ctrl.evaluate_turn(
            WorkloadTurn {
                fresh_prefill_tokens: 16384,
                decode_tokens: 0,
                cold_storage: false,
            },
            1 << 30,
        );
        assert!(!dec2.switched);
        assert_eq!(dec2.reason, "disabled");
    }

    #[test]
    fn parse_env_defaults_off_and_rejects_invalid_bounds() {
        let def = PhaseResidencyConfig::parse_env(None, None, None, None).unwrap();
        assert!(!def.enabled);
        assert_eq!(def.breakeven_margin, DEFAULT_BREAKEVEN_MARGIN);

        let on = PhaseResidencyConfig::parse_env(Some("1"), Some("1.5"), Some("500"), Some("2"))
            .unwrap();
        assert!(on.enabled);
        assert_eq!(on.breakeven_margin, 1.5);
        assert_eq!(on.min_net_gain_ms, 500.0);
        assert_eq!(on.min_dwell_turns, 2);

        assert!(PhaseResidencyConfig::parse_env(Some("maybe"), None, None, None).is_err());
        assert!(PhaseResidencyConfig::parse_env(Some("1"), Some("0.5"), None, None).is_err());
        assert!(PhaseResidencyConfig::parse_env(Some("1"), None, Some("-10"), None).is_err());
    }

    #[test]
    fn resolved_enabled_tri_state_default_on_and_rollback() {
        let unset = PhaseResidencyConfig::parse_env(None, None, None, None).unwrap();
        assert_eq!(unset.env_override, None);
        assert!(unset.resolved_enabled(true));
        assert!(!unset.resolved_enabled(false));

        for raw in ["0", "false", "off", "no", ""] {
            let off = PhaseResidencyConfig::parse_env(Some(raw), None, None, None).unwrap();
            assert_eq!(off.env_override, Some(false));
            assert!(!off.resolved_enabled(true), "rollback {raw:?} must disable");
            assert!(!off.resolved_enabled(false));
        }

        for raw in ["1", "true", "on", "yes"] {
            let on = PhaseResidencyConfig::parse_env(Some(raw), None, None, None).unwrap();
            assert_eq!(on.env_override, Some(true));
            assert!(on.resolved_enabled(true));
            assert!(on.resolved_enabled(false));
        }
    }

    #[test]
    fn hysteresis_dwell_temp_headroom_and_cold_storage_gate_transitions() {
        let geom = inkling_constrained_iq1m_geometry();
        let perf_h = PhaseThroughput {
            prefill_tok_s: 13.23,
            decode_tok_s: 10.19,
        };
        let perf_i = PhaseThroughput {
            prefill_tok_s: 28.34,
            decode_tok_s: 5.33,
        };
        let cfg = PhaseResidencyConfig {
            enabled: true,
            min_dwell_turns: 2,
            ..Default::default()
        };
        let cost = TransitionCostModel {
            temp_headroom_bytes: 256 * 1024 * 1024,
            ..Default::default()
        };

        let mut ctrl = PhaseResidencyController::new(
            geom.clone(),
            cfg,
            cost,
            perf_h,
            perf_i,
            ResidencyMode::DecodeAdaptiveCache,
        );

        let big_prefill = WorkloadTurn {
            fresh_prefill_tokens: 2048,
            decode_tokens: 0,
            cold_storage: false,
        };
        // Insufficient temporary headroom blocks transition cleanly.
        let blocked = ctrl.evaluate_turn(big_prefill, 128 * 1024 * 1024);
        assert!(!blocked.switched);
        assert_eq!(blocked.reason, "insufficient_temp_headroom");

        // With headroom satisfied, transition fires; immediate reversal is blocked by min_dwell_turns=2.
        let admitted = ctrl.step_turn(big_prefill, 512 * 1024 * 1024);
        assert!(admitted.switched);
        assert_eq!(admitted.chosen_mode, ResidencyMode::PrefillWholeLayer);
        let dwell_blocked = ctrl.step_turn(
            WorkloadTurn {
                fresh_prefill_tokens: 0,
                decode_tokens: 1024,
                cold_storage: false,
            },
            512 * 1024 * 1024,
        );
        assert!(!dwell_blocked.switched);
        assert_eq!(dwell_blocked.reason, "hysteresis_dwell");

        // Cold NVMe transfer cost strictly exceeds warm PCIe transfer cost.
        let alloc_h = geom.plan_allocation(cfg.decode_cache_fraction);
        let alloc_i = geom.plan_allocation(cfg.prefill_cache_fraction);
        let warm_c = cost.estimate(
            &geom,
            ResidencyMode::DecodeAdaptiveCache,
            ResidencyMode::PrefillWholeLayer,
            &alloc_h,
            &alloc_i,
            false,
        );
        let cold_c = cost.estimate(
            &geom,
            ResidencyMode::DecodeAdaptiveCache,
            ResidencyMode::PrefillWholeLayer,
            &alloc_h,
            &alloc_i,
            true,
        );
        assert!(cold_c.transfer_ms > warm_c.transfer_ms * 3.0);
    }

    #[test]
    fn online_ewma_calibration_and_iq3s_session_comparison() {
        let mut visits = vec![1usize; 24];
        for v in visits.iter_mut().take(18).skip(6) {
            *v = 3;
        }
        // Measured constrained 6 GiB GPU IQ3_S (10.64 GiB) placement & throughput.
        let geom = ResidencyGeometry::new(
            vec![380 * 1024 * 1024; 24],
            visits,
            128,
            3_000 * 1024 * 1024,
        )
        .unwrap();
        let perf_h = PhaseThroughput {
            prefill_tok_s: 10.33,
            decode_tok_s: 4.18,
        };
        let perf_i = PhaseThroughput {
            prefill_tok_s: 14.13,
            decode_tok_s: 1.64,
        };
        let cfg = PhaseResidencyConfig {
            enabled: true,
            ..Default::default()
        };
        let mut ctrl = PhaseResidencyController::new(
            geom.clone(),
            cfg,
            TransitionCostModel::default(),
            perf_h,
            perf_i,
            ResidencyMode::DecodeAdaptiveCache,
        );
        ctrl.observe_throughput(ResidencyMode::DecodeAdaptiveCache, Some(12.0), Some(5.0));
        assert!(
            ctrl.throughput_for(ResidencyMode::DecodeAdaptiveCache)
                .decode_tok_s
                > perf_h.decode_tok_s
        );
        ctrl.observe_migration_bandwidth(1 << 30, 100.0, false);

        let session = [
            WorkloadTurn {
                fresh_prefill_tokens: 4096,
                decode_tokens: 0,
                cold_storage: false,
            },
            WorkloadTurn {
                fresh_prefill_tokens: 0,
                decode_tokens: 512,
                cold_storage: false,
            },
            WorkloadTurn {
                fresh_prefill_tokens: 256,
                decode_tokens: 512,
                cold_storage: false,
            },
        ];
        let cmp = compare_four_policies(
            &geom,
            cfg,
            TransitionCostModel::default(),
            perf_h,
            perf_i,
            &session,
            724 << 20,
        );
        assert!(cmp.dynamic_j.total_ms < cmp.static_h.total_ms);
        assert!(cmp.dynamic_j.total_ms < cmp.static_i.total_ms);
        assert!(cmp.offline_oracle.total_ms <= cmp.dynamic_j.total_ms + 1e-6);
    }

    #[test]
    fn additive_growth_step_rungs_are_monotonic_aligned_and_clamped() {
        let cfg = ProgressiveKvConfig {
            logical_max_tokens: 262_144,
            fixed_kv_base_bytes: 0,
            kv_bytes_per_token: 11_870,
            total_arbitrable_bytes: 8 * (1 << 30),
            initial_physical_tokens: 16_384,
            block_tokens: 128,
            growth_headroom_tokens: 0,
            growth_step_tokens: Some(16_384),
        };
        assert_eq!(cfg.target_rung(0), 16_384);
        assert_eq!(cfg.target_rung(16_384), 16_384);
        assert_eq!(cfg.target_rung(16_385), 32_768);
        assert_eq!(cfg.target_rung(40_000), 49_152);
        assert_eq!(cfg.target_rung(131_072), 131_072);
        assert_eq!(cfg.target_rung(134_028), 147_456);
        assert_eq!(cfg.target_rung(262_143), 262_144);
        assert_eq!(cfg.target_rung(262_144), 262_144);

        let mut prev = 0;
        for populated in (0..=262_144usize).step_by(997) {
            let rung = cfg.target_rung(populated);
            assert!(rung >= prev, "rung went backwards at {populated}");
            assert!(rung >= populated, "rung below populated at {populated}");
            assert!(
                rung <= 262_144 && rung.is_multiple_of(128),
                "bad rung {rung}"
            );
            prev = rung;
        }
    }

    #[test]
    fn doubling_rungs_are_unchanged_without_a_growth_step() {
        let mut cfg = ProgressiveKvConfig {
            logical_max_tokens: 262_144,
            fixed_kv_base_bytes: 0,
            kv_bytes_per_token: 11_870,
            total_arbitrable_bytes: 8 * (1 << 30),
            initial_physical_tokens: 16_384,
            block_tokens: 128,
            growth_headroom_tokens: 0,
            growth_step_tokens: None,
        };
        assert_eq!(cfg.target_rung(16_385), 32_768);
        assert_eq!(cfg.target_rung(40_000), 65_536);
        assert_eq!(cfg.target_rung(134_028), 262_144);

        // A zero step is treated as one block, never as an endless loop.
        cfg.growth_step_tokens = Some(0);
        assert_eq!(cfg.target_rung(16_385), 16_512);
    }

    #[test]
    fn progressive_kv_reclaims_vram_at_short_context_and_grows_cleanly_to_128k() {
        // Measured constrained 6 GiB GPU Inkling-2-Mini Q8 KV curve:
        // 64K -> 1,175 MiB, 128K -> 2,263 MiB => ~17,408 B/tok global + ~87 MiB fixed base.
        // Total arbitrable VRAM (KV + experts) on 6 GiB card after dense + 724 MiB headroom: ~3,802 MiB.
        let cfg = ProgressiveKvConfig {
            logical_max_tokens: 131_072,
            fixed_kv_base_bytes: 87 * 1024 * 1024,
            kv_bytes_per_token: 17_408,
            total_arbitrable_bytes: 3_802 * 1024 * 1024,
            initial_physical_tokens: 16_384,
            block_tokens: 128,
            growth_headroom_tokens: 512,
            growth_step_tokens: None,
        };
        let geom = inkling_constrained_iq1m_geometry();
        let mut arb =
            ProgressiveKvArbitrator::new(cfg.clone(), geom, DEFAULT_DECODE_CACHE_FRACTION).unwrap();

        // At startup (16K physical rung under a 128K logical ceiling):
        // Saves >1.8 GiB vs fixed 128K reservation, retaining >1,200 cache slots and 3 full layers!
        assert_eq!(arb.physical_tokens(), 16_384);
        assert!(arb.saved_vs_fixed_bytes() > 1_800 * 1024 * 1024);
        assert!(arb.current_allocation().cache_slots > 1_200);
        assert!(arb.current_allocation().whole_layers.len() >= 3);

        // Populating 8K stays on 16K rung with zero growth churn.
        assert!(arb.ensure_capacity(8_192).unwrap().is_none());

        // Crossing 16K grows cleanly to 32K -> 64K -> 128K while honoring total_arbitrable_bytes.
        let s32 = arb.ensure_capacity(16_000).unwrap().expect("grow to 32K");
        assert_eq!(s32.new_physical_tokens, 32_768);
        assert!(
            s32.new_kv_bytes + arb.current_allocation().total_bytes() <= cfg.total_arbitrable_bytes
        );

        let s64 = arb.ensure_capacity(32_500).unwrap().expect("grow to 64K");
        assert_eq!(s64.new_physical_tokens, 65_536);
        assert!(
            s64.new_kv_bytes + arb.current_allocation().total_bytes() <= cfg.total_arbitrable_bytes
        );

        let s128 = arb.ensure_capacity(65_200).unwrap().expect("grow to 128K");
        assert_eq!(s128.new_physical_tokens, 131_072);
        assert_eq!(s128.saved_vs_fixed_bytes, 0);
        assert!(
            s128.new_kv_bytes + arb.current_allocation().total_bytes()
                <= cfg.total_arbitrable_bytes
        );
        // At 128K physical rung, matches our measured 6 GiB 128K placement (~1 full layer + ~600+ cache slots).
        assert!(arb.current_allocation().cache_slots >= 550);

        // Exceeding logical ceiling returns a clean BadRequest error.
        assert!(arb.ensure_capacity(131_073).is_err());
    }

    #[test]
    fn progressive_kv_runtime_policy_supports_doubling_and_fine_grained_steps() {
        let default_pol = ProgressiveKvRuntimePolicy::from_lookup(|_| None).unwrap();
        assert_eq!(default_pol.env_override, None);
        assert!(!default_pol.resolved_enabled(false));
        assert!(default_pol.resolved_enabled(true));
        assert_eq!(default_pol.initial_physical_for(131_072, false), None);
        assert_eq!(
            default_pol.initial_physical_for(131_072, true),
            Some(16_384)
        );

        // Explicit =0 rollback disables even on qualified default-on paths.
        let rollback = ProgressiveKvRuntimePolicy::from_lookup(|k| match k {
            ENV_PROGRESSIVE_KV => Some("0".into()),
            _ => None,
        })
        .unwrap();
        assert_eq!(rollback.env_override, Some(false));
        assert!(!rollback.resolved_enabled(true));
        assert_eq!(rollback.initial_physical_for(131_072, true), None);

        let doubling = ProgressiveKvRuntimePolicy::from_lookup(|k| match k {
            ENV_PROGRESSIVE_KV => Some("1".into()),
            _ => None,
        })
        .unwrap();
        assert_eq!(doubling.env_override, Some(true));
        assert!(doubling.resolved_enabled(false));
        assert_eq!(doubling.initial_physical_for(131_072, false), Some(16_384));
        assert_eq!(doubling.initial_physical_for(16_384, false), None);
        assert_eq!(
            doubling.next_rung_for(16_384, 16_384, 131_072).unwrap(),
            None
        );
        assert_eq!(
            doubling.next_rung_for(16_384, 16_385, 131_072).unwrap(),
            Some(32_768)
        );
        assert_eq!(
            doubling.next_rung_for(32_768, 65_537, 131_072).unwrap(),
            Some(131_072)
        );
        assert!(doubling.next_rung_for(131_072, 131_073, 131_072).is_err());

        assert_eq!(parse_step_tokens("0").unwrap(), None);
        assert_eq!(parse_step_tokens(" 0 ").unwrap(), None);
        assert_eq!(parse_step_tokens(" 16384 ").unwrap(), Some(16_384));
        for bad in ["", "   ", "-1", "abc", "9999999999999999999999999999999"] {
            assert!(
                matches!(parse_step_tokens(bad), Err(EngError::BadRequest(_))),
                "expected BadRequest for {bad:?}"
            );
        }

        let fine = ProgressiveKvRuntimePolicy::from_lookup(|k| match k {
            ENV_PROGRESSIVE_KV => Some("true".into()),
            ENV_PROGRESSIVE_KV_INIT_TOKENS => Some("16384".into()),
            ENV_PROGRESSIVE_KV_STEP_TOKENS => Some("16384".into()),
            ENV_PROGRESSIVE_KV_CONTRACT_ON_RESET => Some("0".into()),
            _ => None,
        })
        .unwrap();
        assert!(!fine.contract_on_reset);
        assert_eq!(
            fine.next_rung_for(65_536, 66_000, 131_072).unwrap(),
            Some(81_920)
        );
        assert!(
            !ProgressiveKvRuntimePolicy::from_lookup(|k| match k {
                ENV_PROGRESSIVE_KV => Some("yes".into()),
                ENV_PROGRESSIVE_KV_CONTRACT_ON_RESET => Some("".into()),
                _ => None,
            })
            .unwrap()
            .contract_on_reset
        );
        assert!(
            matches!(
                ProgressiveKvRuntimePolicy::from_lookup(|k| match k {
                    ENV_PROGRESSIVE_KV_CONTRACT_ON_RESET => Some("maybe".into()),
                    _ => None,
                }),
                Err(EngError::BadRequest(_))
            ),
            "invalid boolean must fail with BadRequest"
        );
    }

    #[test]
    fn keep_cache_switch_defaults_off_and_honors_bool_words() {
        let default = super::TABLE[GrowthSwitch::KeepCache as usize].2;
        assert_eq!(default, Some(false));
        let name = GrowthSwitch::KeepCache.name();
        let parse = |raw: Option<&str>| {
            crate::family::switch_table::read(name, raw.map(Into::into), default) == Some(true)
        };
        for off in [
            None,
            Some("0"),
            Some("false"),
            Some("off"),
            Some("no"),
            Some("auto"),
            Some("bogus"),
        ] {
            assert!(!parse(off), "{off:?} must stay off");
        }
        for on in [Some("1"), Some("true"), Some("on"), Some(" TRUE ")] {
            assert!(parse(on), "{on:?} must enable");
        }
    }

    #[test]
    fn calibrated_breakeven_blocks_short_turn_and_force_mode_resets_state() {
        let geom = inkling_constrained_iq1m_geometry();
        let cost = TransitionCostModel {
            warm_pcie_gb_s: 1.1,
            cache_reuse_fraction: 0.0,
            decode_preseed_fraction: 0.0,
            slot_rebuild_ms: 50.0,
            temp_headroom_bytes: 256 * 1024 * 1024,
            ..Default::default()
        };
        let mut ctrl = PhaseResidencyController::new(
            geom,
            PhaseResidencyConfig {
                enabled: true,
                ..Default::default()
            },
            cost,
            PhaseThroughput {
                prefill_tok_s: 13.2,
                decode_tok_s: 8.5,
            },
            PhaseThroughput {
                prefill_tok_s: 27.5,
                decode_tok_s: 4.0,
            },
            ResidencyMode::DecodeAdaptiveCache,
        );
        // Short 39-token turn must NOT trigger Mode H -> Mode I (~2.5s upload > ~1.5s savings).
        let short = ctrl.evaluate_turn(
            WorkloadTurn {
                fresh_prefill_tokens: 39,
                decode_tokens: 0,
                cold_storage: false,
            },
            724 * 1024 * 1024,
        );
        assert!(!short.switched, "39-token turn must stay in Mode H");
        assert_eq!(short.chosen_mode, ResidencyMode::DecodeAdaptiveCache);

        // Medium 782-token fresh prefill turn DOES clear breakeven (~30s savings >> ~2.5s upload).
        let medium = ctrl.step_turn(
            WorkloadTurn {
                fresh_prefill_tokens: 782,
                decode_tokens: 0,
                cold_storage: false,
            },
            724 * 1024 * 1024,
        );
        assert!(medium.switched);
        assert_eq!(medium.chosen_mode, ResidencyMode::PrefillWholeLayer);

        // force_mode restores Mode H on session reset cleanly.
        ctrl.force_mode(ResidencyMode::DecodeAdaptiveCache);
        assert_eq!(ctrl.current_mode(), ResidencyMode::DecodeAdaptiveCache);
    }

    #[test]
    fn evaluate_with_cost_estimator_aligns_economics_and_headroom_admission() {
        let geom = inkling_constrained_iq1m_geometry();
        let mut ctrl = PhaseResidencyController::new(
            geom,
            PhaseResidencyConfig {
                enabled: true,
                ..Default::default()
            },
            TransitionCostModel {
                warm_pcie_gb_s: 6.0,
                cache_reuse_fraction: 0.0,
                decode_preseed_fraction: 0.5,
                slot_rebuild_ms: 150.0,
                temp_headroom_bytes: 256 * 1024 * 1024,
                ..Default::default()
            },
            PhaseThroughput {
                prefill_tok_s: 13.2,
                decode_tok_s: 8.5,
            },
            PhaseThroughput {
                prefill_tok_s: 27.5,
                decode_tok_s: 4.0,
            },
            ResidencyMode::DecodeAdaptiveCache,
        );
        // Feed one live pinned transfer measurement (~8 GB/s) and throughput sample.
        ctrl.observe_migration_bandwidth_at(2_691_366_912, 336.0, false, 10.0);
        ctrl.observe_throughput(ResidencyMode::PrefillWholeLayer, Some(28.0), None);
        let headroom = MemoryHeadroomInput {
            capacity_bytes: 6 * 1024 * 1024 * 1024,
            committed_physical_bytes: 5_200 * 1024 * 1024,
            reclaimable_bytes: 2_800 * 1024 * 1024,
            transient_peak_bytes: 128 * 1024 * 1024,
            active_sessions: 1,
        };
        let (decision, est, adm) = ctrl.evaluate_with_cost_estimator(
            WorkloadTurn {
                fresh_prefill_tokens: 4096,
                decode_tokens: 0,
                cold_storage: false,
            },
            headroom,
            12.0,
        );
        assert!(decision.switched);
        assert!(est.expected_latency_ms > 0.0 && est.expected_latency_ms < 1_000.0);
        assert!(est.conservative_latency_ms >= est.expected_latency_ms);
        assert!(est.expected_energy_j > 0.0);
        assert!(est.confidence.sample_count >= 1);
        assert!(adm.steady_state_fits);
        assert!(adm.temporary_peak_fits);
    }

    #[test]
    fn phase_residency_prior_isolation_link_change_and_integrated_guard() {
        let geom = inkling_constrained_iq1m_geometry();
        let mut ctrl = PhaseResidencyController::new(
            geom.clone(),
            PhaseResidencyConfig {
                enabled: true,
                ewma_alpha: 0.25,
                ..Default::default()
            },
            TransitionCostModel {
                warm_pcie_gb_s: 6.0,
                cold_nvme_gb_s: 2.5,
                ..Default::default()
            },
            PhaseThroughput {
                prefill_tok_s: 13.2,
                decode_tok_s: 8.5,
            },
            PhaseThroughput {
                prefill_tok_s: 27.5,
                decode_tok_s: 4.0,
            },
            ResidencyMode::DecodeAdaptiveCache,
        );
        // None -> Some(Gen1 x8) updates TransitionCostModel prior cleanly even when changed == false.
        assert!(!ctrl.observe_pcie_link(Some(PcieLinkState {
            generation: 1,
            width: 8,
        })));
        assert!((ctrl.cost_model.warm_pcie_gb_s - 1.44e9 / GIB_F64).abs() < 1e-6);

        // First live warm & cold samples initialize directly without blending prior bias.
        let one_gib = 1u64 << 30;
        ctrl.observe_migration_bandwidth_at(one_gib, 125.0, false, 1.0); // 8.0 GiB/s
        assert!(
            (ctrl.cost_model.warm_pcie_gb_s - 8.0).abs() < 1e-9,
            "first live warm sample should not blend prior: {}",
            ctrl.cost_model.warm_pcie_gb_s
        );
        ctrl.observe_migration_bandwidth_at(one_gib, 500.0, true, 2.0); // 2.0 GiB/s
        assert!(
            (ctrl.cost_model.cold_nvme_gb_s - 2.0).abs() < 1e-9,
            "first live cold sample should not blend prior: {}",
            ctrl.cost_model.cold_nvme_gb_s
        );

        // Repeating the same link preserves calibrated warm bandwidth; link change resets prior
        // and clears calibration so the next sample also initializes directly without prior blending.
        assert!(!ctrl.observe_pcie_link(Some(PcieLinkState {
            generation: 1,
            width: 8,
        })));
        assert!((ctrl.cost_model.warm_pcie_gb_s - 8.0).abs() < 1e-9);
        assert!(ctrl.observe_pcie_link(Some(PcieLinkState {
            generation: 4,
            width: 8,
        })));
        assert!((ctrl.cost_model.warm_pcie_gb_s - 11.20e9 / GIB_F64).abs() < 1e-6);
        ctrl.observe_migration_bandwidth_at(one_gib, 100.0, false, 3.0); // 10.0 GiB/s
        assert!((ctrl.cost_model.warm_pcie_gb_s - 10.0).abs() < 1e-9);

        assert!(ctrl.observe_pcie_link(None));
        assert!(!ctrl.observe_pcie_link(None));
        assert_eq!(ctrl.cost_estimator().observed_pcie_link(), None);
        assert_eq!(ctrl.cost_model.warm_pcie_gb_s, 6.0);
        assert_eq!(ctrl.cost_model.cold_nvme_gb_s, 2.0);

        // IntegratedCuda sets integrated warm prior and ignores observe_pcie_link.
        let mut int_ctrl = PhaseResidencyController::new(
            geom,
            PhaseResidencyConfig {
                enabled: true,
                ..Default::default()
            },
            TransitionCostModel::default(),
            PhaseThroughput {
                prefill_tok_s: 13.2,
                decode_tok_s: 8.5,
            },
            PhaseThroughput {
                prefill_tok_s: 27.5,
                decode_tok_s: 4.0,
            },
            ResidencyMode::DecodeAdaptiveCache,
        )
        .with_hardware(HardwareClass::IntegratedCuda);
        assert!(!int_ctrl.observe_pcie_link(Some(PcieLinkState {
            generation: 4,
            width: 16,
        })));
        assert!(int_ctrl.cost_model.warm_pcie_gb_s < 1.0);
        assert_eq!(int_ctrl.cost_estimator().observed_pcie_link(), None);
    }

    #[test]
    fn evaluate_turn_delegates_transfer_timing_to_shared_cost_estimator() {
        let geom = ResidencyGeometry::uniform(4, 64, 1 << 30, 2 << 30).unwrap();
        let mut ctrl = PhaseResidencyController::new(
            geom,
            PhaseResidencyConfig {
                enabled: true,
                min_dwell_turns: 0,
                breakeven_margin: 1.0,
                min_net_gain_ms: 0.0,
                ..Default::default()
            },
            TransitionCostModel::default(),
            PhaseThroughput {
                prefill_tok_s: 100.0,
                decode_tok_s: 20.0,
            },
            PhaseThroughput {
                prefill_tok_s: 200.0,
                decode_tok_s: 10.0,
            },
            ResidencyMode::DecodeAdaptiveCache,
        );
        let turn = WorkloadTurn {
            fresh_prefill_tokens: 4096,
            decode_tokens: 16,
            cold_storage: false,
        };
        assert!(!ctrl.observe_pcie_link(Some(PcieLinkState {
            generation: 4,
            width: 16,
        })));
        let fast = ctrl.evaluate_turn(turn, u64::MAX);
        assert!(fast.transition_cost.bytes_migrated > 0);

        assert!(ctrl.observe_pcie_link(Some(PcieLinkState {
            generation: 3,
            width: 4,
        })));
        let slow = ctrl.evaluate_turn(turn, u64::MAX);
        assert_eq!(
            slow.transition_cost.bytes_migrated,
            fast.transition_cost.bytes_migrated
        );
        assert!(
            slow.transition_cost.transfer_ms > fast.transition_cost.transfer_ms * 4.0,
            "narrow PCIe link should scale transfer_ms via shared ResourceCostEstimator: fast={}, slow={}",
            fast.transition_cost.transfer_ms,
            slow.transition_cost.transfer_ms
        );
    }

    #[test]
    fn progressive_kv_arbitrator_contracts_bidirectionally_and_restores_expert_budget() {
        let geom = inkling_constrained_iq1m_geometry();
        let cfg = ProgressiveKvConfig {
            initial_physical_tokens: 16_384,
            logical_max_tokens: 131_072,
            block_tokens: 16,
            growth_headroom_tokens: 512,
            growth_step_tokens: None,
            fixed_kv_base_bytes: 0,
            kv_bytes_per_token: 10_880,
            total_arbitrable_bytes: 4 * (1 << 30),
        };
        let mut arb =
            ProgressiveKvArbitrator::new(cfg, geom, DEFAULT_DECODE_CACHE_FRACTION).expect("arb");
        let init_tokens = arb.physical_tokens();
        let init_budget = arb.current_allocation().total_bytes();
        assert_eq!(init_tokens, 16_384);

        // Expand upward on 100K burst -> 131,072 tokens.
        let grow = arb.ensure_capacity(100_000).expect("grow").expect("step");
        assert_eq!(grow.new_physical_tokens, 131_072);
        assert!(grow.added_kv_bytes > 0);
        assert!(arb.current_allocation().total_bytes() <= init_budget);

        // At 28K active tokens, 32K fails 75% hysteresis (28K > 24K), so intermediate rung 65,536
        // (28K <= 49,152) is selected cleanly instead of refusing contraction!
        let mid = arb
            .maybe_contract(28_000)
            .expect("mid contract")
            .expect("step to 65,536");
        assert_eq!(mid.new_physical_tokens, 65_536);

        // Hysteresis holds at 65,536 when active demand stays at 28K (cannot drop to 32K yet).
        assert!(arb.maybe_contract(28_000).expect("hold").is_none());

        // Idle calm (`active_required_tokens == 0`) contracts cleanly all the way back to 16,384!
        let contract = arb
            .maybe_contract(0)
            .expect("contract")
            .expect("contraction step");
        assert_eq!(contract.old_physical_tokens, 65_536);
        assert_eq!(contract.new_physical_tokens, 16_384);
        assert_eq!(
            mid.freed_kv_bytes + contract.freed_kv_bytes,
            grow.added_kv_bytes
        );
        assert_eq!(arb.physical_tokens(), 16_384);
    }
}
