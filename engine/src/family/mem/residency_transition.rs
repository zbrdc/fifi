//! Shared transactional residency-transition mechanics across model families.
//!
//! Coordinates physical KV resizing, elastic prefill-workspace reclamation, and Arm J
//! whole-layer ↔ adaptive-cache rebalancing while preserving existing ownership boundaries:
//! - [`PhaseResidencyController`] and [`ProgressiveKvPolicy`] own all policy decisions.
//! - [`ResourceCostEstimator`] and [`MemoryHeadroomInput`] own cost prediction
//!   and physical admission checks.
//! - Family/step backends implement [`ResidencyTransitionTarget`] to perform narrow, atomic device
//!   operations without duplicating transition orchestration or rollback logic.
//!
//! Every transition enforces five transactional invariants:
//! 1. Reserve sufficient physical capacity before modifying live state.
//! 2. Synchronize outstanding device readers before releasing workspace, clearing cache, resizing
//!    KV rings, or mutating expert residency.
//! 3. Preserve numerical precision independently of residency (enforced by shared kernels).
//! 4. Publish new controller mode and promoted-layer sets only after all mutations succeed.
//! 5. Recover safely from allocation failure, transfer interruption, or cancellation by rolling
//!    back partial promotions and restoring disposable caches without leaking VRAM.

use std::time::Instant;

use crate::EngError;
use crate::family::mem::phase_residency::{
    PhaseDecision, PhaseResidencyController, ResidencyMode, WorkloadTurn,
};
use crate::family::mem::resource_cost::{
    CalibrationConfidence, CostProvenance, HardwareClass, MemoryAdmissionOutcome,
    MemoryHeadroomInput, OperationCostEstimate, PcieLinkState, ResourceCostEstimator,
    TransferSource,
};

/// Planned progressive KV growth parameters returned by a backend before any mutation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct KvGrowthPlan {
    pub(crate) target_context: usize,
    pub(crate) delta_bytes: u64,
    pub(crate) one_visit_bytes: u64,
}

impl KvGrowthPlan {
    /// Additional free bytes needed while replacing one visit at a time.
    pub(crate) fn peak_bytes(self) -> Option<u64> {
        self.delta_bytes.checked_add(self.one_visit_bytes)
    }
}

/// Completed physical KV resize (growth or contraction) reported by a backend.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct KvResizeOutcome {
    pub(crate) old_context: usize,
    pub(crate) new_context: usize,
    pub(crate) old_bytes: u64,
    pub(crate) new_bytes: u64,
    pub(crate) global_visits: usize,
    pub(crate) min_free_bytes: u64,
}

/// Free device memory and the planned expert allowance are independent limits.
#[derive(Clone, Copy, Debug)]
pub(crate) struct ExpertGrowthLimit {
    pub(crate) headroom_bytes: u64,
    pub(crate) max_growth_bytes: u64,
}

impl ExpertGrowthLimit {
    /// Live free memory already reflects earlier uploads. Subtract them only from the plan.
    pub(crate) fn remaining(self, free_bytes: u64, migrated_bytes: u64) -> u64 {
        free_bytes
            .saturating_sub(self.headroom_bytes)
            .min(self.max_growth_bytes.saturating_sub(migrated_bytes))
    }
}

/// Completed whole-layer promotion reported by a backend for `PrefillWholeLayer`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct WholeLayerPromotionOutcome {
    pub(crate) promoted_layers: Vec<u32>,
    pub(crate) bytes_migrated: u64,
    pub(crate) min_free_bytes: u64,
    pub(crate) pinned_dma: bool,
}

/// Shared runtime state accompanying a [`PhaseResidencyController`].
///
/// Tracks only the live promoted layer set and wall-clock reference timestamp. All policy and EWMA
/// state remains inside [`PhaseResidencyController`].
#[derive(Clone, Debug)]
pub(crate) struct PhaseTransitionRuntime {
    pub(crate) controller: PhaseResidencyController,
    pub(crate) promoted_layers: Vec<u32>,
    pub(crate) started_at: Instant,
}

impl PhaseTransitionRuntime {
    pub(crate) fn new(controller: PhaseResidencyController) -> Self {
        Self {
            controller,
            promoted_layers: Vec::new(),
            started_at: Instant::now(),
        }
    }

    pub(crate) fn current_mode(&self) -> ResidencyMode {
        self.controller.current_mode()
    }

    pub(crate) fn elapsed_secs(&self) -> f64 {
        self.started_at.elapsed().as_secs_f64()
    }

    pub(crate) fn remove_evicted_layers(&mut self, evicted: &[u32]) {
        if !evicted.is_empty() {
            self.promoted_layers.retain(|l| !evicted.contains(l));
        }
    }

    pub(crate) fn observe_throughput(&mut self, is_prefill: bool, tokens: usize, elapsed_ms: f64) {
        if tokens == 0 || !elapsed_ms.is_finite() || elapsed_ms <= 0.0 {
            return;
        }
        let tok_s = (tokens as f64) / (elapsed_ms / 1_000.0);
        let mode = self.controller.current_mode();
        if is_prefill {
            self.controller.observe_throughput(mode, Some(tok_s), None);
        } else {
            self.controller.observe_throughput(mode, None, Some(tok_s));
        }
    }
}

/// Structured receipt emitted after a transactional progressive KV growth.
#[derive(Clone, Debug)]
pub(crate) struct KvGrowthReceipt {
    pub(crate) resize: KvResizeOutcome,
    pub(crate) populated_tokens: usize,
    pub(crate) cleared_cache_bytes: u64,
    pub(crate) cleared_cache_slots: usize,
    pub(crate) released_workspace_bytes: u64,
    pub(crate) new_cache_bytes: u64,
    pub(crate) new_cache_slots: usize,
    pub(crate) evicted_whole_layers: Vec<u32>,
    pub(crate) ledger_steady_fits: Option<bool>,
    pub(crate) ledger_peak_fits: Option<bool>,
    pub(crate) free_after_bytes: u64,
    pub(crate) elapsed_ms: f64,
}

/// Structured receipt emitted after a transactional `DecodeAdaptiveCache -> PrefillWholeLayer` promotion.
#[derive(Clone, Debug)]
pub(crate) struct PrefillPromotionReceipt {
    pub(crate) fresh_prefill_tokens: usize,
    pub(crate) expected_savings_ms: f64,
    pub(crate) promoted_layers: Vec<u32>,
    pub(crate) total_whole_layers: usize,
    pub(crate) bytes_migrated: u64,
    pub(crate) pinned_dma: bool,
    pub(crate) released_workspace_bytes: u64,
    pub(crate) cleared_cache_bytes: u64,
    pub(crate) cleared_cache_slots: usize,
    pub(crate) new_cache_bytes: u64,
    pub(crate) new_cache_slots: usize,
    pub(crate) min_free_bytes: u64,
    pub(crate) free_after_bytes: u64,
    pub(crate) elapsed_ms: f64,
    pub(crate) est_latency_ms: f64,
    pub(crate) est_conservative_ms: f64,
    pub(crate) est_energy_j: f64,
    pub(crate) est_confidence: f64,
    pub(crate) est_provenance: CostProvenance,
    pub(crate) ledger_steady_fits: bool,
    pub(crate) ledger_peak_fits: bool,
    pub(crate) pcie_link: Option<PcieLinkState>,
    pub(crate) pcie_link_changed: bool,
}

/// Combined result of a coordinated prefill residency preparation pass.
#[derive(Clone, Debug, Default)]
pub(crate) struct PrefillTransitionOutcome {
    pub(crate) kv_growth: Option<KvGrowthReceipt>,
    pub(crate) promotion: Option<PrefillPromotionReceipt>,
}

impl PrefillTransitionOutcome {
    pub(crate) fn any_changed(&self) -> bool {
        self.kv_growth.is_some() || self.promotion.is_some()
    }
}

/// Structured receipt emitted after a transactional `PrefillWholeLayer -> DecodeAdaptiveCache` demotion.
#[derive(Clone, Debug)]
pub(crate) struct DecodeDemotionReceipt {
    pub(crate) expected_decode_tokens: usize,
    pub(crate) expected_savings_ms: f64,
    pub(crate) evicted_layers: Vec<u32>,
    pub(crate) total_whole_layers: usize,
    pub(crate) freed_whole_bytes: u64,
    pub(crate) released_workspace_bytes: u64,
    pub(crate) new_cache_bytes: u64,
    pub(crate) new_cache_slots: usize,
    pub(crate) preseeded_experts: usize,
    pub(crate) preseeded_bytes: u64,
    pub(crate) preseed_ms: f64,
    pub(crate) free_after_bytes: u64,
    pub(crate) elapsed_ms: f64,
    pub(crate) est_latency_ms: f64,
    pub(crate) est_energy_j: f64,
    pub(crate) ledger_steady_fits: bool,
    pub(crate) ledger_peak_fits: bool,
}

/// Structured receipt emitted after a transactional reset / progressive KV contraction.
#[derive(Clone, Debug)]
pub(crate) struct ResetContractionReceipt {
    pub(crate) resize: KvResizeOutcome,
    pub(crate) released_workspace_bytes: u64,
    pub(crate) new_cache_bytes: u64,
    pub(crate) new_cache_slots: usize,
    pub(crate) free_after_bytes: u64,
    pub(crate) elapsed_ms: f64,
}

fn round1(v: f64) -> f64 {
    (v * 10.0).round() / 10.0
}

fn round2(v: f64) -> f64 {
    (v * 100.0).round() / 100.0
}

impl KvGrowthReceipt {
    pub(crate) fn to_json(&self) -> serde_json::Value {
        serde_json::json!({
            "from_tokens": self.resize.old_context,
            "to_tokens": self.resize.new_context,
            "populated_tokens": self.populated_tokens,
            "old_kv_bytes": self.resize.old_bytes,
            "new_kv_bytes": self.resize.new_bytes,
            "delta_kv_bytes": self.resize.new_bytes.saturating_sub(self.resize.old_bytes),
            "global_visits": self.resize.global_visits,
            "cleared_cache_bytes": self.cleared_cache_bytes,
            "cleared_cache_slots": self.cleared_cache_slots,
            "released_workspace_bytes": self.released_workspace_bytes,
            "new_cache_bytes": self.new_cache_bytes,
            "new_cache_slots": self.new_cache_slots,
            "evicted_whole_layers": self.evicted_whole_layers,
            "ledger_steady_fits": self.ledger_steady_fits,
            "ledger_peak_fits": self.ledger_peak_fits,
            "min_free_bytes": self.resize.min_free_bytes,
            "free_after_bytes": self.free_after_bytes,
            "elapsed_ms": round1(self.elapsed_ms),
        })
    }
}

impl PrefillPromotionReceipt {
    pub(crate) fn to_json(&self) -> serde_json::Value {
        serde_json::json!({
            "from": "DecodeAdaptiveCache",
            "to": "PrefillWholeLayer",
            "fresh_prefill_tokens": self.fresh_prefill_tokens,
            "expected_savings_ms": round1(self.expected_savings_ms),
            "promoted_layers": self.promoted_layers,
            "total_whole_layers": self.total_whole_layers,
            "bytes_migrated": self.bytes_migrated,
            "pinned_dma": self.pinned_dma,
            "released_workspace_bytes": self.released_workspace_bytes,
            "cleared_cache_bytes": self.cleared_cache_bytes,
            "cleared_cache_slots": self.cleared_cache_slots,
            "new_cache_bytes": self.new_cache_bytes,
            "new_cache_slots": self.new_cache_slots,
            "min_free_bytes": self.min_free_bytes,
            "free_after_bytes": self.free_after_bytes,
            "elapsed_ms": round1(self.elapsed_ms),
            "est_latency_ms": round1(self.est_latency_ms),
            "est_conservative_ms": round1(self.est_conservative_ms),
            "est_energy_j": round2(self.est_energy_j),
            "est_confidence": round2(self.est_confidence),
            "est_provenance": self.est_provenance.source.as_str(),
            "ledger_steady_fits": self.ledger_steady_fits,
            "ledger_peak_fits": self.ledger_peak_fits,
            "pcie_link_gen": self.pcie_link.map(|l| l.generation),
            "pcie_link_width": self.pcie_link.map(|l| l.width),
            "pcie_link_changed": self.pcie_link_changed,
        })
    }
}

impl DecodeDemotionReceipt {
    pub(crate) fn to_json(&self) -> serde_json::Value {
        serde_json::json!({
            "from": "PrefillWholeLayer",
            "to": "DecodeAdaptiveCache",
            "expected_decode_tokens": self.expected_decode_tokens,
            "expected_savings_ms": round1(self.expected_savings_ms),
            "evicted_layers": self.evicted_layers,
            "total_whole_layers": self.total_whole_layers,
            "freed_whole_bytes": self.freed_whole_bytes,
            "released_workspace_bytes": self.released_workspace_bytes,
            "new_cache_bytes": self.new_cache_bytes,
            "new_cache_slots": self.new_cache_slots,
            "preseeded_experts": self.preseeded_experts,
            "preseeded_bytes": self.preseeded_bytes,
            "preseed_ms": round1(self.preseed_ms),
            "free_after_bytes": self.free_after_bytes,
            "elapsed_ms": round1(self.elapsed_ms),
            "est_latency_ms": round1(self.est_latency_ms),
            "est_energy_j": round2(self.est_energy_j),
            "ledger_steady_fits": self.ledger_steady_fits,
            "ledger_peak_fits": self.ledger_peak_fits,
        })
    }
}

impl ResetContractionReceipt {
    pub(crate) fn to_json(&self) -> serde_json::Value {
        serde_json::json!({
            "from_tokens": self.resize.old_context,
            "to_tokens": self.resize.new_context,
            "freed_kv_bytes": self.resize.old_bytes.saturating_sub(self.resize.new_bytes),
            "new_kv_bytes": self.resize.new_bytes,
            "released_workspace_bytes": self.released_workspace_bytes,
            "new_cache_bytes": self.new_cache_bytes,
            "new_cache_slots": self.new_cache_slots,
            "free_after_bytes": self.free_after_bytes,
            "elapsed_ms": round1(self.elapsed_ms),
        })
    }
}

/// Narrow backend operations required by the shared transactional transition drivers.
pub(crate) trait ResidencyTransitionTarget {
    fn free_device_bytes(&self) -> Result<u64, EngError>;
    fn device_headroom_bytes(&self) -> Result<u64, EngError>;
    fn memory_headroom_input(
        &self,
        reclaimable_bytes: u64,
        transient_peak_bytes: u64,
    ) -> Result<MemoryHeadroomInput, EngError>;
    fn resident_expert_bytes(&self) -> u64;
    fn estimated_cache_bytes(&self) -> u64;
    fn keep_cache_on_growth(&self) -> bool {
        super::phase_residency::GrowthSwitch::KeepCache.on()
    }
    /// Opt in only for banks independent of KV backing, with unchanged placement
    /// and an exact live (payload bytes, slots) count. Never transfer ownership.
    fn reusable_cache(&self) -> Option<(u64, usize)> {
        None
    }
    fn total_whole_layers(&self) -> usize;

    /// Waits for all outstanding device readers before releasing workspace, clearing caches,
    /// resizing KV rings, or evicting/promoting expert layers.
    fn synchronize_readers(&mut self, operation: &'static str) -> Result<(), EngError>;
    /// Captures live adaptive-cache warmth before clearing disposable cache slots.
    fn snapshot_warmth(&mut self);
    /// Releases retained transient prefill workspace buffers and returns reclaimed bytes.
    fn release_transient_workspace(&mut self) -> u64;
    /// Clears disposable adaptive expert cache slots and returns `(freed_bytes, freed_slots)`.
    fn clear_disposable_cache(&mut self) -> (u64, usize);
    /// Rebuilds disposable adaptive expert cache slots from remaining headroom.
    fn refill_disposable_cache(&mut self) -> Result<(u64, usize), EngError>;

    /// Plans progressive KV growth for `needed_tokens` without modifying device state.
    fn plan_kv_growth(&self, needed_tokens: usize) -> Result<Option<KvGrowthPlan>, EngError>;
    /// Evicts lowest-priority whole layers until `free_device_bytes() >= required_free`
    /// (retaining at least one core layer). Returns evicted layer IDs.
    fn evict_whole_layers_for_headroom(&mut self, required_free: u64)
    -> Result<Vec<u32>, EngError>;
    /// Physically resizes KV rings preserving `[0..populated_tokens]`.
    fn resize_physical_kv(
        &mut self,
        target_context: usize,
        populated_tokens: usize,
        swap_floor_bytes: u64,
    ) -> Result<KvResizeOutcome, EngError>;
    /// Contracts physical KV rings back to the initial rung on an empty reset, where configured.
    fn contract_physical_kv_to_initial(&mut self) -> Result<Option<KvResizeOutcome>, EngError>;

    /// Promote only within both the device floor and the remaining planned whole-layer bytes.
    /// On error or cancellation, returns `(partially_promoted_layers, err)` so the shared driver
    /// can roll back every partially promoted layer and restore the disposable cache cleanly.
    fn promote_whole_layers(
        &mut self,
        limit: ExpertGrowthLimit,
    ) -> Result<WholeLayerPromotionOutcome, (Vec<u32>, EngError)>;
    /// Evicts the specified whole layers (zero host writeback) and returns freed bytes.
    fn evict_whole_layers(&mut self, layers: &[u32]) -> u64;
    /// Optional hot-expert pre-seeding on `I -> H` for `effective_preseed_fraction > 0`. Returns
    /// `(preseeded_experts, preseeded_bytes, preseed_ms)`.
    fn preseed_decode_cache(
        &mut self,
        _fraction: f64,
        _new_cache_bytes: u64,
    ) -> Result<(usize, u64, f64), EngError> {
        Ok((0, 0, 0.0))
    }
}

fn kv_growth_budget(plan: KvGrowthPlan, headroom: u64) -> Result<(u64, u64, u64), EngError> {
    if plan.delta_bytes == 0 {
        return Ok((
            headroom.saturating_sub(plan.one_visit_bytes).max(128 << 20),
            0,
            headroom,
        ));
    }
    let swap_floor = headroom.max(128 << 20);
    let overflow = || EngError::MemoryPlan("progressive KV growth peak overflows".into());
    let peak = plan.peak_bytes().ok_or_else(overflow)?;
    let required_free = peak.checked_add(swap_floor).ok_or_else(overflow)?;
    Ok((swap_floor, peak, required_free))
}

fn try_retain_compatible_cache<T: ResidencyTransitionTarget>(
    target: &T,
    plan: KvGrowthPlan,
    populated_tokens: usize,
    refill_after: bool,
    required_free: u64,
) -> Result<Option<(u64, usize)>, EngError> {
    if plan.delta_bytes == 0
        || !refill_after
        || populated_tokens == 0
        || !target.keep_cache_on_growth()
    {
        return Ok(None);
    }
    let Some(usage) = target.reusable_cache() else {
        return Ok(None);
    };
    let free = target.free_device_bytes()?;
    Ok((free >= required_free).then_some(usage))
}

/// Transactionally grows progressive physical KV rings to cover `needed_tokens`.
///
/// Synchronizes device readers, snapshots cache warmth, and releases transient workspace.
/// Compatible banks stay live across six checks. Those checks require `plan.delta_bytes != 0`,
/// `refill_after` true, `populated_tokens != 0`, `keep_cache_on_growth()` true, `reusable_cache()`
/// `Some`, and live free memory covering the replacement without reclaim. Otherwise, this clears
/// the disposable cache and evicts lowest-priority whole layers as required for headroom. A
/// zero-delta plan (`PooledStepTransitionTarget`) keeps the original `headroom` requirement and
/// skips the post-reclaim refusal. On resize failure, this restores the disposable cache cleanly.
pub(crate) fn execute_kv_growth<T: ResidencyTransitionTarget>(
    runtime: Option<&mut PhaseTransitionRuntime>,
    target: &mut T,
    populated_tokens: usize,
    needed_tokens: usize,
    refill_after: bool,
) -> Result<Option<KvGrowthReceipt>, EngError> {
    let Some(plan) = target.plan_kv_growth(needed_tokens)? else {
        return Ok(None);
    };
    let t0 = Instant::now();
    let headroom = target.device_headroom_bytes()?;
    let (swap_floor, peak, required_free) = kv_growth_budget(plan, headroom)?;
    target.synchronize_readers("residency_kv_growth_sync")?;
    target.snapshot_warmth();
    let released_workspace_bytes = target.release_transient_workspace();
    let retained =
        try_retain_compatible_cache(target, plan, populated_tokens, refill_after, required_free)?;
    let (cleared_cache_bytes, cleared_cache_slots) = if retained.is_some() {
        (0, 0)
    } else {
        target.clear_disposable_cache()
    };

    let kv_hardware = runtime.as_ref().map_or(HardwareClass::DiscreteCuda, |rt| {
        rt.controller.cost_estimator().hardware()
    });
    let kv_adm = target
        .memory_headroom_input(
            target.resident_expert_bytes(),
            plan.one_visit_bytes.saturating_add(headroom),
        )
        .ok()
        .map(|h| {
            let est = OperationCostEstimate {
                expected_latency_ms: 0.0,
                conservative_latency_ms: 0.0,
                expected_energy_j: 0.0,
                physical_memory_bytes: plan.delta_bytes,
                temporary_peak_memory_bytes: plan.delta_bytes.saturating_add(plan.one_visit_bytes),
                transfer_bytes: 0,
                expected_future_savings_ms: 0.0,
                confidence: CalibrationConfidence::default(),
                measurement_age_secs: 0.0,
                provenance: CostProvenance {
                    source: TransferSource::DirectOrZeroCost,
                    hardware: kv_hardware,
                    pcie_link: None,
                },
            };
            ResourceCostEstimator::check_memory_admission(&est, h)
        });

    // The estimate is observational. Eviction can stop at the last core
    // layer, so admit physical growth against live free bytes after reclaim.
    let prepared = (|| {
        let mut evicted = Vec::new();
        if retained.is_none() && target.free_device_bytes()? < required_free {
            evicted = target.evict_whole_layers_for_headroom(required_free)?;
            if let Some(rt) = runtime {
                rt.remove_evicted_layers(&evicted);
            }
            if peak != 0 && target.free_device_bytes()? < required_free {
                return Err(EngError::MemoryPlan(format!(
                    "progressive KV growth: need {peak} B plus {swap_floor} B headroom after reclaim"
                )));
            }
        }
        let resized =
            target.resize_physical_kv(plan.target_context, populated_tokens, swap_floor)?;
        Ok((resized, evicted))
    })();
    let (resize, evicted_whole_layers) = match prepared {
        Ok(pair) => pair,
        Err(err) => {
            if retained.is_none() {
                let _ = target.refill_disposable_cache();
            }
            return Err(err);
        }
    };
    let (new_cache_bytes, new_cache_slots) = if let Some(usage) = retained {
        usage
    } else if refill_after {
        target.refill_disposable_cache()?
    } else {
        (0, 0)
    };
    let free_after_bytes = target.free_device_bytes().unwrap_or(0);
    Ok(Some(KvGrowthReceipt {
        resize,
        populated_tokens,
        cleared_cache_bytes,
        cleared_cache_slots,
        released_workspace_bytes,
        new_cache_bytes,
        new_cache_slots,
        evicted_whole_layers,
        ledger_steady_fits: kv_adm.map(|a| a.steady_state_fits),
        ledger_peak_fits: kv_adm.map(|a| a.temporary_peak_fits),
        free_after_bytes,
        elapsed_ms: t0.elapsed().as_secs_f64() * 1e3,
    }))
}

/// Coordinates progressive KV growth and Arm J `DecodeAdaptiveCache -> PrefillWholeLayer`
/// promotion in one transactional pass, avoiding redundant cache refill/clear cycles.
///
/// On promotion failure or mid-transfer interruption, every partially promoted layer from this
/// transaction is evicted. In that case, the disposable cache is rebuilt, and controller mode
/// remains unchanged.
pub(crate) fn execute_prefill_transition<T: ResidencyTransitionTarget>(
    mut runtime: Option<&mut PhaseTransitionRuntime>,
    target: &mut T,
    populated_tokens: usize,
    needed_tokens: usize,
    total_fresh_prefill_tokens: usize,
    pcie_link: Option<PcieLinkState>,
) -> Result<PrefillTransitionOutcome, EngError> {
    let free_now = target.free_device_bytes()?;
    let turn = WorkloadTurn {
        fresh_prefill_tokens: total_fresh_prefill_tokens,
        decode_tokens: 0,
        cold_storage: false,
    };
    let mut pcie_link_changed = false;
    let eval = if let Some(rt) = runtime.as_deref_mut() {
        pcie_link_changed = rt.controller.observe_pcie_link(pcie_link);
        if rt.current_mode() == ResidencyMode::DecodeAdaptiveCache {
            let now_secs = rt.elapsed_secs();
            let headroom = target
                .memory_headroom_input(target.estimated_cache_bytes(), 0)
                .ok();
            headroom.map(|h| {
                rt.controller
                    .evaluate_with_cost_estimator(turn, h, now_secs)
            })
        } else {
            None
        }
    } else {
        None
    };
    let want_promote = eval.as_ref().is_some_and(|(d, _, _)| d.switched);

    let kv_growth = execute_kv_growth(
        runtime.as_deref_mut(),
        target,
        populated_tokens,
        needed_tokens,
        !want_promote,
    )?;
    if !want_promote {
        return Ok(PrefillTransitionOutcome {
            kv_growth,
            promotion: None,
        });
    }
    let Some(rt) = runtime else {
        return Ok(PrefillTransitionOutcome {
            kv_growth,
            promotion: None,
        });
    };

    let promotion = run_prefill_promotion(
        rt,
        target,
        free_now,
        turn,
        PrefillEvalContext {
            fresh_prefill_tokens: total_fresh_prefill_tokens,
            pcie_link,
            pcie_link_changed,
            eval: eval.as_ref().map(|(_, e, a)| (*e, *a)),
            committed_decision: None,
            cache_cleared: kv_growth.is_some(),
        },
    )?;
    Ok(PrefillTransitionOutcome {
        kv_growth,
        promotion,
    })
}

struct PrefillEvalContext {
    fresh_prefill_tokens: usize,
    pcie_link: Option<PcieLinkState>,
    pcie_link_changed: bool,
    eval: Option<(OperationCostEstimate, MemoryAdmissionOutcome)>,
    committed_decision: Option<PhaseDecision>,
    cache_cleared: bool,
}

fn run_prefill_promotion<T: ResidencyTransitionTarget>(
    rt: &mut PhaseTransitionRuntime,
    target: &mut T,
    free_now: u64,
    turn: WorkloadTurn,
    meta: PrefillEvalContext,
) -> Result<Option<PrefillPromotionReceipt>, EngError> {
    let t0 = Instant::now();
    let plan = rt
        .controller
        .allocation_for(ResidencyMode::PrefillWholeLayer);
    let limit = ExpertGrowthLimit {
        headroom_bytes: target.device_headroom_bytes()?,
        max_growth_bytes: plan
            .whole_bytes
            .saturating_sub(target.resident_expert_bytes()),
    };
    if limit.max_growth_bytes == 0 {
        if meta.cache_cleared {
            target.refill_disposable_cache()?;
        }
        return Ok(None);
    }
    target.synchronize_readers("residency_prefill_promote_sync")?;
    target.snapshot_warmth();
    let released_workspace_bytes = target.release_transient_workspace();
    let (cleared_cache_bytes, cleared_cache_slots) = target.clear_disposable_cache();
    let outcome = match target.promote_whole_layers(limit) {
        Ok(o) => o,
        Err((partial_promoted, err)) => {
            // Transactional rollback: synchronize, drop any partially promoted layers, and
            // rebuild the disposable cache while leaving controller mode untouched.
            let _ = target.synchronize_readers("residency_prefill_rollback_sync");
            if !partial_promoted.is_empty() {
                let _ = target.evict_whole_layers(&partial_promoted);
            }
            let _ = target.refill_disposable_cache();
            return Err(err);
        }
    };

    let (new_cache_bytes, new_cache_slots) = match target.refill_disposable_cache() {
        Ok(refilled) => refilled,
        Err(err) => {
            // The transfers succeeded but the cache rebuild failed. Roll back as after a failed
            // promotion: promoted layers left resident here would have no receipt, so no later
            // reset would demote them.
            let _ = target.synchronize_readers("residency_prefill_rollback_sync");
            let _ = target.evict_whole_layers(&outcome.promoted_layers);
            let _ = target.refill_disposable_cache();
            return Err(err);
        }
    };
    if outcome.promoted_layers.is_empty() {
        return Ok(None);
    }

    // Publish mode and promoted layers only after all transfers and cache refill succeed.
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1e3;
    let now_secs = rt.elapsed_secs();
    let decision = meta
        .committed_decision
        .unwrap_or_else(|| rt.controller.step_turn(turn, free_now));
    if outcome.bytes_migrated > 0 {
        rt.controller.observe_migration_bandwidth_at(
            outcome.bytes_migrated,
            elapsed_ms,
            false,
            now_secs,
        );
    }
    rt.promoted_layers
        .extend_from_slice(&outcome.promoted_layers);
    let free_after_bytes = target.free_device_bytes().unwrap_or(0);
    let (
        est_latency_ms,
        est_conservative_ms,
        est_energy_j,
        est_confidence,
        est_provenance,
        steady_fits,
        peak_fits,
    ) = meta
        .eval
        .map(|(e, a)| {
            (
                e.expected_latency_ms,
                e.conservative_latency_ms,
                e.expected_energy_j,
                e.confidence.score,
                e.provenance,
                a.steady_state_fits,
                a.temporary_peak_fits,
            )
        })
        .unwrap_or((0.0, 0.0, 0.0, 0.0, CostProvenance::default(), true, true));

    Ok(Some(PrefillPromotionReceipt {
        fresh_prefill_tokens: meta.fresh_prefill_tokens,
        expected_savings_ms: decision.expected_savings_ms,
        promoted_layers: outcome.promoted_layers,
        total_whole_layers: target.total_whole_layers(),
        bytes_migrated: outcome.bytes_migrated,
        pinned_dma: outcome.pinned_dma,
        released_workspace_bytes,
        cleared_cache_bytes,
        cleared_cache_slots,
        new_cache_bytes,
        new_cache_slots,
        min_free_bytes: outcome.min_free_bytes,
        free_after_bytes,
        elapsed_ms,
        est_latency_ms,
        est_conservative_ms,
        est_energy_j,
        est_confidence,
        est_provenance,
        ledger_steady_fits: steady_fits,
        ledger_peak_fits: peak_fits,
        pcie_link: meta.pcie_link,
        pcie_link_changed: meta.pcie_link_changed,
    }))
}

/// Transactionally demotes `PrefillWholeLayer -> DecodeAdaptiveCache`, reclaiming transient
/// workspace, rebuilding the disposable adaptive cache, and optionally pre-seeding hot experts.
pub(crate) fn execute_decode_transition<T: ResidencyTransitionTarget>(
    runtime: &mut PhaseTransitionRuntime,
    target: &mut T,
    expected_decode_tokens: usize,
) -> Result<Option<DecodeDemotionReceipt>, EngError> {
    if runtime.current_mode() != ResidencyMode::PrefillWholeLayer {
        return Ok(None);
    }
    let free_now = target.free_device_bytes()?;
    let turn = WorkloadTurn {
        fresh_prefill_tokens: 0,
        decode_tokens: expected_decode_tokens.max(1),
        cold_storage: false,
    };
    let now_secs = runtime.elapsed_secs();
    let headroom = target.memory_headroom_input(target.resident_expert_bytes(), 0)?;
    let (eval_dec, est, adm) = runtime
        .controller
        .evaluate_with_cost_estimator(turn, headroom, now_secs);
    if !eval_dec.switched {
        return Ok(None);
    }

    Ok(Some(run_decode_demotion(
        runtime,
        target,
        free_now,
        turn,
        expected_decode_tokens,
        Some((est, adm)),
        None,
    )?))
}

fn run_decode_demotion<T: ResidencyTransitionTarget>(
    runtime: &mut PhaseTransitionRuntime,
    target: &mut T,
    free_now: u64,
    turn: WorkloadTurn,
    expected_decode_tokens: usize,
    eval: Option<(OperationCostEstimate, MemoryAdmissionOutcome)>,
    committed_decision: Option<PhaseDecision>,
) -> Result<DecodeDemotionReceipt, EngError> {
    let t0 = Instant::now();
    target.synchronize_readers("residency_decode_demote_sync")?;
    let mut evicted_layers = std::mem::take(&mut runtime.promoted_layers);
    let mut freed_whole_bytes = target.evict_whole_layers(&evicted_layers);
    if evicted_layers.is_empty()
        && let Ok(headroom) = target.device_headroom_bytes()
        && target.free_device_bytes().is_ok_and(|f| f < headroom)
        && let Ok(more) = target.evict_whole_layers_for_headroom(headroom)
    {
        evicted_layers = more;
        freed_whole_bytes = freed_whole_bytes.max(1);
    }
    let released_workspace_bytes = target.release_transient_workspace();
    let (new_cache_bytes, new_cache_slots) = match target.refill_disposable_cache() {
        Ok(pair) => pair,
        Err(err) => {
            // Whole layers are already evicted on device; keep controller mode synchronized with
            // physical state before returning the error.
            runtime
                .controller
                .force_mode(ResidencyMode::DecodeAdaptiveCache);
            return Err(err);
        }
    };

    let preseed_frac = runtime.controller.effective_preseed_fraction(
        new_cache_bytes,
        expected_decode_tokens,
        runtime.elapsed_secs(),
    );
    // Optional pre-seeding is best-effort optimization: if an async preseed transfer fails,
    // keep the cleanly rebuilt cache intact rather than corrupting live decode state.
    let (preseeded_experts, preseeded_bytes, preseed_ms) = if preseed_frac > 0.0 {
        target
            .preseed_decode_cache(preseed_frac, new_cache_bytes)
            .unwrap_or((0, 0, 0.0))
    } else {
        (0, 0, 0.0)
    };

    let elapsed_ms = t0.elapsed().as_secs_f64() * 1e3;
    let now_secs = runtime.elapsed_secs();
    if preseeded_bytes > 0 && preseed_ms > 0.0 {
        runtime.controller.observe_migration_bandwidth_at(
            preseeded_bytes,
            preseed_ms,
            false,
            now_secs,
        );
    }
    let decision =
        committed_decision.unwrap_or_else(|| runtime.controller.step_turn(turn, free_now));
    let (est_latency_ms, est_energy_j, ledger_steady_fits, ledger_peak_fits) = eval
        .map(|(est, adm)| {
            (
                est.expected_latency_ms,
                est.expected_energy_j,
                adm.steady_state_fits,
                adm.temporary_peak_fits,
            )
        })
        .unwrap_or((0.0, 0.0, true, true));
    let free_after_bytes = target.free_device_bytes().unwrap_or(0);
    Ok(DecodeDemotionReceipt {
        expected_decode_tokens,
        expected_savings_ms: decision.expected_savings_ms,
        evicted_layers,
        total_whole_layers: target.total_whole_layers(),
        freed_whole_bytes,
        released_workspace_bytes,
        new_cache_bytes,
        new_cache_slots,
        preseeded_experts,
        preseeded_bytes,
        preseed_ms,
        free_after_bytes,
        elapsed_ms,
        est_latency_ms,
        est_energy_j,
        ledger_steady_fits,
        ledger_peak_fits,
    })
}

/// Applies an already-committed turn-boundary [`PhaseDecision`] transactionally across
/// [`ResidencyTransitionTarget`] and [`PhaseTransitionRuntime`]. On device promotion failure, it
/// rolls back controller mode.
pub(crate) fn execute_phase_decision<T: ResidencyTransitionTarget>(
    runtime: Option<&mut PhaseTransitionRuntime>,
    target: &mut T,
    decision: &PhaseDecision,
) -> Result<u64, EngError> {
    if !decision.switched {
        return Ok(0);
    }
    let Some(rt) = runtime else {
        return Ok(0);
    };
    let free_now = target.free_device_bytes()?;
    match decision.chosen_mode {
        ResidencyMode::PrefillWholeLayer => {
            let turn = WorkloadTurn {
                fresh_prefill_tokens: 1,
                decode_tokens: 0,
                cold_storage: false,
            };
            match run_prefill_promotion(
                rt,
                target,
                free_now,
                turn,
                PrefillEvalContext {
                    fresh_prefill_tokens: 1,
                    pcie_link: None,
                    pcie_link_changed: false,
                    eval: None,
                    committed_decision: Some(*decision),
                    cache_cleared: false,
                },
            ) {
                Ok(receipt) => Ok(receipt.map_or(0, |r| r.bytes_migrated)),
                Err(err) => {
                    rt.controller.force_mode(ResidencyMode::DecodeAdaptiveCache);
                    Err(err)
                }
            }
        }
        ResidencyMode::DecodeAdaptiveCache => {
            let turn = WorkloadTurn {
                fresh_prefill_tokens: 0,
                decode_tokens: 1,
                cold_storage: false,
            };
            let receipt =
                run_decode_demotion(rt, target, free_now, turn, 1, None, Some(*decision))?;
            Ok(receipt.freed_whole_bytes)
        }
    }
}

/// Returns Arm J cleanly to `DecodeAdaptiveCache` on session reset/cancellation before
/// progressive KV contraction so promoted layers never leak across requests.
pub(crate) fn execute_reset_phase<T: ResidencyTransitionTarget>(
    runtime: &mut PhaseTransitionRuntime,
    target: &mut T,
) -> Result<bool, EngError> {
    if runtime.promoted_layers.is_empty()
        && runtime.current_mode() == ResidencyMode::DecodeAdaptiveCache
    {
        return Ok(false);
    }
    runtime
        .controller
        .force_mode(ResidencyMode::DecodeAdaptiveCache);
    let evicted = std::mem::take(&mut runtime.promoted_layers);
    if !evicted.is_empty() {
        let _ = target.synchronize_readers("residency_reset_sync");
        let _ = target.evict_whole_layers(&evicted);
        let _ = target.release_transient_workspace();
    }
    Ok(true)
}

/// Contracts progressive physical KV rings back to the initial rung on an empty reset and
/// immediately returns reclaimed memory to disposable adaptive expert cache slots.
pub(crate) fn execute_reset_contraction<T: ResidencyTransitionTarget>(
    target: &mut T,
) -> Result<Option<ResetContractionReceipt>, EngError> {
    let t0 = Instant::now();
    let Some(resize) = target.contract_physical_kv_to_initial()? else {
        return Ok(None);
    };
    let released_workspace_bytes = target.release_transient_workspace();
    let (new_cache_bytes, new_cache_slots) = target.refill_disposable_cache()?;
    let free_after_bytes = target.free_device_bytes().unwrap_or(0);
    Ok(Some(ResetContractionReceipt {
        resize,
        released_workspace_bytes,
        new_cache_bytes,
        new_cache_slots,
        free_after_bytes,
        elapsed_ms: t0.elapsed().as_secs_f64() * 1e3,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::family::mem::phase_residency::{
        PhaseResidencyConfig, PhaseThroughput, ResidencyGeometry, TransitionCostModel,
    };

    const MIB: u64 = 1024 * 1024;
    const GIB: u64 = 1024 * MIB;

    struct FakeTarget {
        total_bytes: u64,
        free_bytes: u64,
        headroom_bytes: u64,
        workspace_bytes: u64,
        cache_bytes: u64,
        cache_slots: usize,
        kv_context: usize,
        initial_kv_context: usize,
        kv_bytes: u64,
        whole_layers: Vec<u32>,
        layer_bytes: u64,
        sync_calls: Vec<&'static str>,
        warmth_snapshots: usize,
        refill_calls: usize,
        keep_cache: bool,
        reusable: bool,
        fail_free_query: bool,
        fail_kv_resize: bool,
        fail_promote_after: Option<usize>,
        fail_refill_once: bool,
        fail_preseed: bool,
        preseed_calls: usize,
        evict_for_headroom_calls: usize,
        plan_override: Option<KvGrowthPlan>,
    }

    impl FakeTarget {
        fn new() -> Self {
            let total_bytes = 6 * GIB;
            let kv_bytes = 359 * MIB;
            let layer_bytes = 256 * MIB;
            let whole_layers = vec![6, 7, 8];
            let cache_bytes = 2560 * MIB;
            let workspace_bytes = 154 * MIB;
            let used = kv_bytes
                + (whole_layers.len() as u64) * layer_bytes
                + cache_bytes
                + workspace_bytes;
            Self {
                total_bytes,
                free_bytes: total_bytes - used,
                headroom_bytes: 512 * MIB,
                workspace_bytes,
                cache_bytes,
                cache_slots: 1200,
                kv_context: 16_384,
                initial_kv_context: 16_384,
                kv_bytes,
                whole_layers,
                layer_bytes,
                sync_calls: Vec::new(),
                warmth_snapshots: 0,
                refill_calls: 0,
                keep_cache: false,
                reusable: true,
                fail_free_query: false,
                fail_kv_resize: false,
                fail_promote_after: None,
                fail_refill_once: false,
                fail_preseed: false,
                preseed_calls: 0,
                evict_for_headroom_calls: 0,
                plan_override: None,
            }
        }
    }

    impl ResidencyTransitionTarget for FakeTarget {
        fn free_device_bytes(&self) -> Result<u64, EngError> {
            if self.fail_free_query {
                return Err(EngError::Backend {
                    operation: "free_device_bytes",
                    message: "simulated memory query failure".into(),
                });
            }
            Ok(self.free_bytes)
        }

        fn device_headroom_bytes(&self) -> Result<u64, EngError> {
            Ok(self.headroom_bytes)
        }

        fn memory_headroom_input(
            &self,
            reclaimable_bytes: u64,
            transient_peak_bytes: u64,
        ) -> Result<MemoryHeadroomInput, EngError> {
            Ok(MemoryHeadroomInput {
                capacity_bytes: self.total_bytes,
                committed_physical_bytes: self.total_bytes.saturating_sub(self.free_bytes),
                reclaimable_bytes,
                transient_peak_bytes,
                active_sessions: 1,
            })
        }

        fn resident_expert_bytes(&self) -> u64 {
            (self.whole_layers.len() as u64) * self.layer_bytes
        }

        fn estimated_cache_bytes(&self) -> u64 {
            self.cache_bytes
        }

        fn total_whole_layers(&self) -> usize {
            self.whole_layers.len()
        }

        fn synchronize_readers(&mut self, operation: &'static str) -> Result<(), EngError> {
            self.sync_calls.push(operation);
            Ok(())
        }

        fn snapshot_warmth(&mut self) {
            self.warmth_snapshots += 1;
        }

        fn release_transient_workspace(&mut self) -> u64 {
            let ws = std::mem::take(&mut self.workspace_bytes);
            self.free_bytes += ws;
            ws
        }

        fn keep_cache_on_growth(&self) -> bool {
            self.keep_cache
        }

        fn reusable_cache(&self) -> Option<(u64, usize)> {
            self.reusable
                .then_some((self.cache_bytes, self.cache_slots))
        }

        fn clear_disposable_cache(&mut self) -> (u64, usize) {
            let b = std::mem::take(&mut self.cache_bytes);
            let s = std::mem::take(&mut self.cache_slots);
            self.free_bytes += b;
            (b, s)
        }

        fn refill_disposable_cache(&mut self) -> Result<(u64, usize), EngError> {
            self.refill_calls += 1;
            if std::mem::take(&mut self.fail_refill_once) {
                return Err(EngError::Backend {
                    operation: "fake_refill",
                    message: "simulated OOM".into(),
                });
            }
            let avail = self.free_bytes.saturating_sub(self.headroom_bytes);
            let slots = (avail / (2 * MIB)) as usize;
            let bytes = (slots as u64) * (2 * MIB);
            self.free_bytes -= bytes;
            self.cache_bytes += bytes;
            self.cache_slots += slots;
            Ok((self.cache_bytes, self.cache_slots))
        }

        fn plan_kv_growth(&self, needed_tokens: usize) -> Result<Option<KvGrowthPlan>, EngError> {
            if let Some(plan) = self.plan_override {
                return Ok(Some(plan));
            }
            if needed_tokens <= self.kv_context {
                return Ok(None);
            }
            let target_context = (self.kv_context * 2).max(needed_tokens.next_power_of_two());
            let delta_bytes = ((target_context - self.kv_context) / 16_384) as u64 * (272 * MIB);
            Ok(Some(KvGrowthPlan {
                target_context,
                delta_bytes,
                one_visit_bytes: 34 * MIB,
            }))
        }

        fn evict_whole_layers_for_headroom(
            &mut self,
            required_free: u64,
        ) -> Result<Vec<u32>, EngError> {
            self.evict_for_headroom_calls += 1;
            let mut evicted = Vec::new();
            while self.whole_layers.len() > 1 && self.free_bytes < required_free {
                if let Some(l) = self.whole_layers.pop() {
                    self.free_bytes += self.layer_bytes;
                    evicted.push(l);
                }
            }
            Ok(evicted)
        }

        fn resize_physical_kv(
            &mut self,
            target_context: usize,
            _populated_tokens: usize,
            _swap_floor_bytes: u64,
        ) -> Result<KvResizeOutcome, EngError> {
            if self.fail_kv_resize {
                return Err(EngError::Backend {
                    operation: "fake_kv_resize",
                    message: "simulated OOM".into(),
                });
            }
            let old_context = self.kv_context;
            let old_bytes = self.kv_bytes;
            let delta = ((target_context - old_context) / 16_384) as u64 * (272 * MIB);
            self.kv_context = target_context;
            self.kv_bytes += delta;
            self.free_bytes = self.free_bytes.saturating_sub(delta);
            Ok(KvResizeOutcome {
                old_context,
                new_context: target_context,
                old_bytes,
                new_bytes: self.kv_bytes,
                global_visits: 8,
                min_free_bytes: self.free_bytes,
            })
        }

        fn contract_physical_kv_to_initial(&mut self) -> Result<Option<KvResizeOutcome>, EngError> {
            if self.kv_context <= self.initial_kv_context {
                return Ok(None);
            }
            let old_context = self.kv_context;
            let old_bytes = self.kv_bytes;
            let delta = ((old_context - self.initial_kv_context) / 16_384) as u64 * (272 * MIB);
            self.kv_context = self.initial_kv_context;
            self.kv_bytes -= delta;
            self.free_bytes += delta;
            Ok(Some(KvResizeOutcome {
                old_context,
                new_context: self.kv_context,
                old_bytes,
                new_bytes: self.kv_bytes,
                global_visits: 8,
                min_free_bytes: self.free_bytes,
            }))
        }

        fn promote_whole_layers(
            &mut self,
            limit: ExpertGrowthLimit,
        ) -> Result<WholeLayerPromotionOutcome, (Vec<u32>, EngError)> {
            let mut promoted = Vec::new();
            let mut bytes = 0u64;
            for l in 9u32..17u32 {
                if let Some(limit) = self.fail_promote_after
                    && promoted.len() >= limit
                {
                    return Err((
                        promoted,
                        EngError::Backend {
                            operation: "fake_promote",
                            message: "simulated DMA cancellation".into(),
                        },
                    ));
                }
                if self.layer_bytes > limit.remaining(self.free_bytes, bytes) {
                    break;
                }
                self.free_bytes -= self.layer_bytes;
                self.whole_layers.push(l);
                promoted.push(l);
                bytes += self.layer_bytes;
            }
            Ok(WholeLayerPromotionOutcome {
                promoted_layers: promoted,
                bytes_migrated: bytes,
                min_free_bytes: self.free_bytes,
                pinned_dma: true,
            })
        }

        fn evict_whole_layers(&mut self, layers: &[u32]) -> u64 {
            let mut freed = 0u64;
            for l in layers {
                if let Some(idx) = self.whole_layers.iter().position(|x| x == l) {
                    self.whole_layers.remove(idx);
                    self.free_bytes += self.layer_bytes;
                    freed += self.layer_bytes;
                }
            }
            freed
        }

        fn preseed_decode_cache(
            &mut self,
            _fraction: f64,
            _new_cache_bytes: u64,
        ) -> Result<(usize, u64, f64), EngError> {
            self.preseed_calls += 1;
            if self.fail_preseed {
                return Err(EngError::Backend {
                    operation: "fake_preseed",
                    message: "simulated preseed abort".into(),
                });
            }
            Ok((32, 64 * MIB, 12.0))
        }
    }

    fn make_runtime(preseed_override: Option<f64>) -> PhaseTransitionRuntime {
        let geom = ResidencyGeometry::uniform(24, 128, 256 * MIB, 3 * GIB).unwrap();
        let cfg = PhaseResidencyConfig {
            enabled: true,
            env_override: Some(true),
            min_net_gain_ms: 500.0,
            preseed_fraction: preseed_override.unwrap_or(0.0),
            preseed_override,
            ..Default::default()
        };
        let cost = TransitionCostModel {
            warm_pcie_gb_s: 2.0,
            ..Default::default()
        };
        let ctrl = PhaseResidencyController::new(
            geom,
            cfg,
            cost,
            PhaseThroughput {
                prefill_tok_s: 13.0,
                decode_tok_s: 8.5,
            },
            PhaseThroughput {
                prefill_tok_s: 27.0,
                decode_tok_s: 4.0,
            },
            ResidencyMode::DecodeAdaptiveCache,
        );
        PhaseTransitionRuntime::new(ctrl)
    }

    #[test]
    fn prefill_cannot_spend_free_device_bytes_beyond_the_whole_layer_plan() {
        let mut target = FakeTarget::new();
        let mut rt = make_runtime(None);
        target.whole_layers.extend([4, 5]);
        target.free_bytes -= 2 * target.layer_bytes;
        let before = target.resident_expert_bytes();
        let limit = rt
            .controller
            .allocation_for(ResidencyMode::PrefillWholeLayer)
            .whole_bytes;
        let out =
            execute_prefill_transition(Some(&mut rt), &mut target, 0, 8192, 8192, None).unwrap();
        let promo = out.promotion.expect("free VRAM exceeds the remaining plan");
        assert_eq!(promo.bytes_migrated, limit - before);
        assert_eq!(target.resident_expert_bytes(), limit);
        assert!(target.cache_bytes > target.layer_bytes);
    }

    #[test]
    fn prefill_promotion_skips_sync_and_cache_churn_when_plan_is_full() {
        let mut target = FakeTarget::new();
        let mut rt = make_runtime(None);
        let plan_bytes = rt
            .controller
            .allocation_for(ResidencyMode::PrefillWholeLayer)
            .whole_bytes;
        let full_layers = plan_bytes.div_ceil(target.layer_bytes) as u32;
        target.whole_layers = (0..full_layers).collect();
        let turn = WorkloadTurn {
            fresh_prefill_tokens: 8192,
            decode_tokens: 0,
            cold_storage: false,
        };
        let free_now = target.free_device_bytes().unwrap();
        let no_clear = run_prefill_promotion(
            &mut rt,
            &mut target,
            free_now,
            turn,
            PrefillEvalContext {
                fresh_prefill_tokens: 8192,
                pcie_link: None,
                pcie_link_changed: false,
                eval: None,
                committed_decision: None,
                cache_cleared: false,
            },
        )
        .unwrap();
        assert!(no_clear.is_none());
        assert!(target.sync_calls.is_empty());
        assert_eq!(target.refill_calls, 0);

        let cleared = run_prefill_promotion(
            &mut rt,
            &mut target,
            free_now,
            turn,
            PrefillEvalContext {
                fresh_prefill_tokens: 8192,
                pcie_link: None,
                pcie_link_changed: false,
                eval: None,
                committed_decision: None,
                cache_cleared: true,
            },
        )
        .unwrap();
        assert!(cleared.is_none());
        assert!(target.sync_calls.is_empty());
        assert_eq!(target.refill_calls, 1);
    }

    #[test]
    fn coordinated_kv_growth_and_promotion_avoids_redundant_refill() {
        let mut target = FakeTarget::new();
        let mut rt = make_runtime(None);

        let out = execute_prefill_transition(
            Some(&mut rt),
            &mut target,
            0,
            20_000,
            20_000,
            Some(PcieLinkState {
                generation: 1,
                width: 8,
            }),
        )
        .unwrap();

        let kv = out.kv_growth.expect("KV grew from 16K to 32K");
        assert_eq!(kv.resize.old_context, 16_384);
        assert_eq!(kv.resize.new_context, 32_768);
        assert_eq!(kv.new_cache_slots, 0, "no redundant refill before promote");

        let promo = out.promotion.expect("Arm J promoted to Mode I");
        assert!(!promo.promoted_layers.is_empty());
        assert_eq!(rt.current_mode(), ResidencyMode::PrefillWholeLayer);
        assert_eq!(rt.promoted_layers, promo.promoted_layers);
        assert_eq!(target.refill_calls, 1, "cache rebuilt once after promotion");
        assert!(target.sync_calls.contains(&"residency_kv_growth_sync"));
        assert!(
            target
                .sync_calls
                .contains(&"residency_prefill_promote_sync")
        );

        // Exact live-peak boundary (free == delta + one_visit + swap_floor): must not evict layers.
        let required_free = 272 * MIB + 34 * MIB + 512 * MIB;
        let mut eq_target = FakeTarget::new();
        eq_target.workspace_bytes = 0;
        eq_target.cache_bytes = 0;
        eq_target.cache_slots = 0;
        eq_target.free_bytes = required_free;
        let mut eq_rt = make_runtime(None);
        eq_rt.promoted_layers = vec![8];
        let eq_kv = execute_kv_growth(Some(&mut eq_rt), &mut eq_target, 0, 20_000, false)
            .unwrap()
            .expect("KV grew at exact headroom boundary");
        assert!(eq_kv.evicted_whole_layers.is_empty());
        assert_eq!(eq_target.evict_for_headroom_calls, 0);
        assert_eq!(eq_rt.promoted_layers, vec![8]);
        assert!(eq_target.whole_layers.contains(&8));

        // 1 byte below boundary (free == required_free - 1): must evict layer 8.
        let mut lt_target = FakeTarget::new();
        lt_target.workspace_bytes = 0;
        lt_target.cache_bytes = 0;
        lt_target.cache_slots = 0;
        lt_target.free_bytes = required_free - 1;
        let mut lt_rt = make_runtime(None);
        lt_rt.promoted_layers = vec![8];
        let lt_kv = execute_kv_growth(Some(&mut lt_rt), &mut lt_target, 0, 20_000, false)
            .unwrap()
            .expect("KV grew after evicting headroom layer");
        assert_eq!(lt_kv.evicted_whole_layers, vec![8]);
        assert_eq!(lt_target.evict_for_headroom_calls, 1);
        assert!(lt_rt.promoted_layers.is_empty());
        assert!(!lt_target.whole_layers.contains(&8));
    }

    #[test]
    fn mid_promotion_failure_rolls_back_partial_layers_and_restores_cache() {
        let mut target = FakeTarget::new();
        let initial_layers = target.whole_layers.clone();
        let initial_free = target.free_bytes + target.workspace_bytes + target.cache_bytes;
        target.fail_promote_after = Some(2);
        let mut rt = make_runtime(None);

        let err = execute_prefill_transition(Some(&mut rt), &mut target, 0, 8_000, 8_000, None)
            .expect_err("simulated failure must propagate");
        assert!(format!("{err:?}").contains("simulated DMA cancellation"));
        assert_eq!(
            rt.current_mode(),
            ResidencyMode::DecodeAdaptiveCache,
            "mode must not be published on rollback"
        );
        assert!(rt.promoted_layers.is_empty(), "zero leaked promoted layers");
        assert_eq!(target.whole_layers, initial_layers);
        assert!(target.cache_slots > 0, "disposable cache restored");
        assert_eq!(
            target.free_bytes + target.cache_bytes,
            initial_free,
            "zero VRAM drift across rollback"
        );
    }

    #[test]
    fn refill_failure_after_promotion_rolls_back_promoted_layers() {
        let mut target = FakeTarget::new();
        let initial_layers = target.whole_layers.clone();
        let initial_free = target.free_bytes + target.workspace_bytes + target.cache_bytes;
        target.fail_refill_once = true;
        let mut rt = make_runtime(None);

        let err = execute_prefill_transition(Some(&mut rt), &mut target, 0, 8_000, 8_000, None)
            .expect_err("the refill failure must propagate");
        assert!(format!("{err:?}").contains("simulated OOM"));
        assert_eq!(
            rt.current_mode(),
            ResidencyMode::DecodeAdaptiveCache,
            "mode must not be published when the cache rebuild fails"
        );
        assert!(rt.promoted_layers.is_empty(), "zero leaked promoted layers");
        assert_eq!(target.whole_layers, initial_layers);
        assert!(target.cache_slots > 0, "disposable cache restored");
        assert_eq!(
            target.free_bytes + target.cache_bytes,
            initial_free,
            "zero VRAM drift across rollback"
        );
    }

    #[test]
    fn warm_growth_requires_live_peak_and_unchanged_ownership() {
        for (keep, reusable, populated, refill, tight) in [
            (false, true, 1, true, false),
            (true, false, 1, true, false),
            (true, true, 0, true, false),
            (true, true, 1, false, false),
            (true, true, 1, true, true),
            (true, true, 1, true, false),
        ] {
            let mut t = FakeTarget::new();
            t.keep_cache = keep;
            t.reusable = reusable;
            if tight {
                t.free_bytes = t.headroom_bytes;
            }
            let before = (t.cache_bytes, t.cache_slots);
            let receipt = execute_kv_growth(None, &mut t, populated, 32768, refill)
                .unwrap()
                .unwrap();
            let retained = keep && reusable && populated != 0 && refill && !tight;
            assert_eq!(receipt.cleared_cache_bytes == 0, retained);
            assert_eq!(t.refill_calls, usize::from(refill && !retained));
            if retained {
                assert_eq!((receipt.new_cache_bytes, receipt.new_cache_slots), before);
                assert!(receipt.evicted_whole_layers.is_empty());
                assert_eq!(t.sync_calls, ["residency_kv_growth_sync"]);
            }
        }
    }

    #[test]
    fn warm_growth_propagates_free_query_error_without_clearing_cache() {
        let mut t = FakeTarget::new();
        t.keep_cache = true;
        t.fail_free_query = true;
        let before = (t.cache_bytes, t.cache_slots, t.kv_context);
        let err = execute_kv_growth(None, &mut t, 512, 32768, true).unwrap_err();
        assert!(
            matches!(
                err,
                EngError::Backend {
                    operation: "free_device_bytes",
                    ..
                }
            ),
            "unexpected error: {err:?}"
        );
        assert_eq!(t.refill_calls, 0);
        assert_eq!((t.cache_bytes, t.cache_slots, t.kv_context), before);
    }

    #[test]
    fn failed_warm_growth_keeps_original_banks() {
        let mut t = FakeTarget::new();
        t.keep_cache = true;
        t.fail_kv_resize = true;
        let before = (t.cache_bytes, t.cache_slots, t.kv_context);
        assert!(execute_kv_growth(None, &mut t, 512, 32768, true).is_err());
        assert_eq!(t.refill_calls, 0);
        assert_eq!((t.cache_bytes, t.cache_slots, t.kv_context), before);
    }

    #[test]
    fn zero_delta_plan_keeps_pooled_headroom_without_phantom_eviction() {
        let mut t = FakeTarget::new();
        t.workspace_bytes = 0;
        t.cache_bytes = 0;
        t.cache_slots = 0;
        t.reusable = false;
        t.free_bytes = t.headroom_bytes + 17 * MIB;
        t.plan_override = Some(KvGrowthPlan {
            target_context: 32_768,
            delta_bytes: 0,
            one_visit_bytes: 34 * MIB,
        });
        let receipt = execute_kv_growth(None, &mut t, 512, 32_768, false)
            .expect("zero-delta plan must not require one_visit_bytes above headroom")
            .expect("growth receipt");
        assert!(receipt.evicted_whole_layers.is_empty());
        assert_eq!(t.evict_for_headroom_calls, 0);
    }

    #[test]
    fn peak_bytes_overflow_returns_memory_plan_error() {
        let peak_overflow = KvGrowthPlan {
            target_context: 32_768,
            delta_bytes: u64::MAX,
            one_visit_bytes: 1,
        };
        assert!(peak_overflow.peak_bytes().is_none());
        let floor_overflow = KvGrowthPlan {
            target_context: 32_768,
            delta_bytes: u64::MAX - 1,
            one_visit_bytes: 1,
        };
        assert_eq!(floor_overflow.peak_bytes(), Some(u64::MAX));
        for plan in [peak_overflow, floor_overflow] {
            let mut t = FakeTarget::new();
            t.plan_override = Some(plan);
            assert!(matches!(
                execute_kv_growth(None, &mut t, 512, 32_768, true),
                Err(EngError::MemoryPlan(_))
            ));
            assert_eq!(t.refill_calls, 0);
        }
    }

    #[test]
    fn post_reclaim_shortfall_refuses_growth_and_restores_cache() {
        let mut t = FakeTarget::new();
        t.workspace_bytes = 0;
        t.cache_bytes = 0;
        t.cache_slots = 0;
        t.whole_layers = vec![6];
        t.reusable = false;
        t.free_bytes = 100 * MIB;
        assert!(matches!(
            execute_kv_growth(None, &mut t, 512, 32_768, true),
            Err(EngError::MemoryPlan(_))
        ));
        assert_eq!(t.evict_for_headroom_calls, 1);
        assert_eq!(t.refill_calls, 1);
    }

    #[test]
    fn kv_growth_failure_restores_cache_without_mutating_mode() {
        let mut target = FakeTarget::new();
        target.fail_kv_resize = true;
        let mut rt = make_runtime(None);

        let err = execute_prefill_transition(Some(&mut rt), &mut target, 0, 20_000, 20_000, None)
            .expect_err("KV OOM must propagate");
        assert!(format!("{err:?}").contains("simulated OOM"));
        assert_eq!(rt.current_mode(), ResidencyMode::DecodeAdaptiveCache);
        assert_eq!(target.kv_context, 16_384);
        assert!(
            target.cache_slots > 0,
            "disposable cache restored on KV failure"
        );
    }

    #[test]
    fn decode_demotion_reclaims_workspace_and_handles_preseed_failure_safely() {
        let mut target = FakeTarget::new();
        let mut rt = make_runtime(Some(0.5));
        let _ =
            execute_prefill_transition(Some(&mut rt), &mut target, 0, 8_000, 8_000, None).unwrap();
        assert_eq!(rt.current_mode(), ResidencyMode::PrefillWholeLayer);

        // Simulate retained prefill workspace + preseed transfer abort.
        target.workspace_bytes = 154 * MIB;
        target.free_bytes -= 154 * MIB;
        target.fail_preseed = true;

        let dec = execute_decode_transition(&mut rt, &mut target, 128)
            .unwrap()
            .expect("switched back to decode");
        assert_eq!(rt.current_mode(), ResidencyMode::DecodeAdaptiveCache);
        assert!(rt.promoted_layers.is_empty());
        assert_eq!(dec.released_workspace_bytes, 154 * MIB);
        assert_eq!(target.preseed_calls, 1);
        assert_eq!(dec.preseeded_experts, 0, "failed preseed stays non-fatal");
        assert!(dec.new_cache_slots > 1000);
    }

    #[test]
    fn reset_phase_and_contraction_restore_exact_zero_drift_budget() {
        let mut target = FakeTarget::new();
        let baseline_total_reclaimable =
            target.free_bytes + target.workspace_bytes + target.cache_bytes;
        let mut rt = make_runtime(None);

        let _ = execute_prefill_transition(Some(&mut rt), &mut target, 0, 20_000, 20_000, None)
            .unwrap();
        assert_eq!(target.kv_context, 32_768);
        assert_eq!(rt.current_mode(), ResidencyMode::PrefillWholeLayer);

        assert!(execute_reset_phase(&mut rt, &mut target).unwrap());
        assert_eq!(rt.current_mode(), ResidencyMode::DecodeAdaptiveCache);
        assert!(rt.promoted_layers.is_empty());

        let receipt = execute_reset_contraction(&mut target)
            .unwrap()
            .expect("contracted 32K -> 16K");
        assert_eq!(receipt.resize.old_context, 32_768);
        assert_eq!(receipt.resize.new_context, 16_384);
        assert_eq!(
            target.free_bytes + target.cache_bytes,
            baseline_total_reclaimable,
            "zero bytes drifted across grow + promote + reset + contract"
        );

        // Already DecodeAdaptiveCache with no promoted layers: no-op returns false.
        assert!(!execute_reset_phase(&mut rt, &mut target).unwrap());

        // Promoted layer still recorded while in DecodeAdaptiveCache: must reset and evict it.
        rt.promoted_layers.push(6);
        assert!(execute_reset_phase(&mut rt, &mut target).unwrap());
        assert!(rt.promoted_layers.is_empty());
        assert!(!target.whole_layers.contains(&6));

        // PrefillWholeLayer mode with empty promoted_layers: must reset mode back to decode.
        rt.controller.force_mode(ResidencyMode::PrefillWholeLayer);
        assert!(execute_reset_phase(&mut rt, &mut target).unwrap());
        assert_eq!(rt.current_mode(), ResidencyMode::DecodeAdaptiveCache);
    }
}
