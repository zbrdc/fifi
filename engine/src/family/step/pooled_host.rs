//! Shared multi-session [`PartHost`] and [`ExecutorOps`] adapter over any [`PooledDeviceStep`].
//!
//! Pairs [`DeviceStepper`] with [`PrefixStore`], optional [`HostStoreDisk`] (`step-state-v2`),
//! and incremental copy-stream H2D restoration so any resident CUDA family on `family::step`
//! plugs into [`PooledSessions`] without introducing a family-specific scheduler or `ExecutorOps`
//! implementation.

use std::{
    path::Path,
    sync::{Arc, atomic::AtomicBool},
};

use super::{
    layout::PositionEncoding,
    progressive_kv::{ExpertResidencyOp, ExpertResidencyOpResult, StepProgressiveKvCoordinator},
    snapshot::{SnapshotShape, StateSnapshot},
    state::AsyncSnapshotImport,
    state_disk::StateFamily,
    stepper::{DeviceStep, DeviceStepper},
};
use crate::{
    EngError,
    family::{
        decode_step::run_report::prefix_lookup,
        executor::{AsyncDiskPromoteStart, ExecutorOps, GenerationState},
        kv_disk::{
            AsyncDiskOwner, DiskOwner, DiskParts, HostStoreDisk, KvCacheSettings, PumpPhase,
        },
        mem::{
            phase_residency::{KvContractionStep, KvGrowthStep, PhaseDecision},
            residency_transition::{
                ExpertGrowthLimit, KvGrowthPlan, KvResizeOutcome, ResidencyTransitionTarget,
                WholeLayerPromotionOutcome, execute_kv_growth, execute_phase_decision,
            },
            resource_cost::{MemoryHeadroomInput, SharedResourceCost},
        },
        pooled_sessions::{PartHost, PooledSession, PooledSessions},
        sampler::Sampler,
        session::{
            DecodeSession, Kept, Limits, PrefixStore, SaveKind, StoreLimits, TokenStepper,
            check_prompt, shadow_block_lcp_enabled,
        },
        session_park::{AnchorKind, SessionParkStore, SessionParkTelemetry, merge_park_catalog},
    },
    sched::{
        job::{DormantReport, PrefixReport, PrefixTier},
        slo::PrefixCatalogEntry,
    },
    tokenizer::{DecodeBatch, TokenizerIdentity},
    weights::GgufHeader,
};

/// Default prefix-store limits for pooled step hosts: one pinned root plus three LRU entries
/// (four slots total, matching `HostStoreDisk` spill accounting).
pub(crate) use crate::family::session::POOLED_PREFIX_LIMITS;

/// Device-side contract a resident [`DeviceStep`] implements to host multiple pooled sessions
/// through [`PooledStepHost`] and [`PooledSessions`].
pub(crate) trait PooledDeviceStep: DeviceStep + 'static {
    /// One sequence's carried device state (KV/MLA planes, recurrent/conv state, step params,
    /// captured single-row graphs, and cursor fields).
    type Part;
    /// Numerical path identity bound to every host prefix snapshot captured from this device.
    type PrefixPath: Eq + Clone + Send + Sync + 'static;
    /// Short family label printed in pooled-session log lines.
    const LABEL: &'static str;

    /// Returns the numerical path identity for prefix-store lookup and disk namespace binding.
    fn prefix_path(&self) -> Self::PrefixPath;
    /// Whether this loaded device can host more than one session.
    fn check_sessions(&self) -> Result<(), EngError> {
        Ok(())
    }
    /// Session count funded by the startup planner beside other allocations (`None` leaves it to
    /// the caller).
    fn funded_sessions(&self) -> Option<usize> {
        None
    }
    /// Allocated cells of the part currently resident in the device.
    fn context_cells(&self) -> usize;
    /// Maximum cells a single session may grow to (also the total `CellPool` budget).
    fn ceiling_cells(&self) -> usize;
    /// Upper bound on single-session ceiling while elastic MoE eviction grows the KV pool.
    fn trained_ceiling_cells(&self) -> usize {
        self.ceiling_cells()
    }
    /// Default Honeycomb session-parking mode with `FIFI_HONEYCOMB_SESSION_PARK` unset. Defaults to
    /// [`SessionParkMode::Off`] until a family's hardware + post-weight VRAM admission qualifies it
    /// for scoped automatic activation.
    fn default_session_park_mode(&self) -> crate::family::session_park::SessionParkMode {
        crate::family::session_park::SessionParkMode::Off
    }
    /// Whether in-flight cold-prefix coalescing (`FIFI_HONEYCOMB_COALESCE`) is qualified for
    /// automatic activation on this device with an unset environment override.
    fn coalesce_qualified_default(&self) -> bool {
        false
    }
    /// Opens a Honeycomb [`SessionParkStore`] and optional shared disk budget for this device.
    ///
    /// Defaults to [`SessionParkStore::from_step_state_env_with_kv_cache`] for hot `step_state()`
    /// and `shortlist_io()` handles. Devices backed by `StepCowPool`, dormant KV recall, or
    /// derived rings override this hook because `step_state()` returns `None` for non-linear
    /// layouts.
    fn open_session_park(
        &self,
        kv_cache: Option<&crate::family::kv_disk::Resolved>,
        header: &GgufHeader,
        text_identity: &TokenizerIdentity,
        position_encoding: &PositionEncoding,
    ) -> Result<crate::family::session_park::OpenedSessionPark, EngError> {
        match (self.step_state(), self.shortlist_io()) {
            (Some((state, _)), Some(io)) => SessionParkStore::from_step_state_env_with_kv_cache(
                io.ctx,
                state,
                header,
                text_identity,
                position_encoding,
                self.default_session_park_mode(),
                kv_cache,
            ),
            _ => Ok((None, None)),
        }
    }
    /// Drops any recorded single-token CUDA graphs owned by an inactive `part`.
    fn invalidate_part_graphs(_part: &mut Self::Part) {}
    /// Potential additional `(kv_cells, vram_bytes)` reclaimable by physical MoE eviction.
    fn moe_evict_reclaimable(&self) -> (usize, u64) {
        #[cfg(feature = "native-cuda")]
        if let Some(store) = self.compacted_expert_store() {
            return store.potential_reclaimable();
        }
        (0, 0)
    }
    /// Updates routed-MoE runtime context (`active_sessions`, `kv_pressure_ratio`).
    fn set_moe_runtime_context(&self, active_sessions: usize, kv_pressure_ratio: f64) {
        #[cfg(feature = "native-cuda")]
        if let Some(store) = self.compacted_expert_store() {
            store.set_runtime_context(active_sessions, kv_pressure_ratio);
        }
        #[cfg(not(feature = "native-cuda"))]
        let _ = (active_sessions, kv_pressure_ratio);
    }
    /// Attaches the host's shared [`SharedResourceCost`] handle to any device-owned routed expert
    /// store so PCIe/NVMe calibration and live contention coordinate across experts and KV tiers.
    fn attach_shared_cost(&self, shared: &Arc<SharedResourceCost>) {
        #[cfg(feature = "native-cuda")]
        if let Some(store) = self.compacted_expert_store() {
            store.attach_shared_cost(Arc::clone(shared));
        }
        #[cfg(not(feature = "native-cuda"))]
        let _ = shared;
    }
    /// True with at least one routed MoE expert currently physically evicted from VRAM.
    fn has_evicted_experts(&self) -> bool {
        #[cfg(feature = "native-cuda")]
        if let Some(store) = self.compacted_expert_store() {
            return store.has_evicted();
        }
        false
    }
    /// Physical VRAM currently occupied by cold-staging banks (`0` with all layers full).
    fn moe_evict_staging_bytes(&self) -> u64 {
        #[cfg(feature = "native-cuda")]
        if let Some(store) = self.compacted_expert_store() {
            return store.staging_vram_bytes();
        }
        0
    }
    /// Pure pre-disruption feasibility assessment distinguishing feasible reclamation from
    /// policy-selected deferral, infeasible migration, and exhausted capacity.
    fn assess_reclaim_for_demand(
        &self,
        _deficit_bytes: u64,
        _protected_commitments: u64,
        _prefill_active: bool,
    ) -> crate::family::mem::moe_evict::ReclaimDisposition {
        crate::family::mem::moe_evict::ReclaimDisposition::ResourceConstrained {
            reason: "no_expert_store",
        }
    }
    /// Pure pre-check returning `true` for a non-empty feasible slack restoration plan.
    fn would_restore_on_slack(&self, _slack_bytes: u64, _prefill_active: bool) -> bool {
        false
    }
    /// Runs cost-bounded physical expert eviction and returns
    /// `((unlocked_kv_cells, net_bytes), partial_err)`.
    fn reclaim_experts_for_demand_with_protected(
        &mut self,
        deficit_bytes: u64,
        pool_free_cells: usize,
        protected_commitments: u64,
        prefill_active: bool,
    ) -> Result<((usize, u64), Option<EngError>), EngError> {
        let r = self
            .run_expert_residency_op(ExpertResidencyOp::ReclaimDemand {
                deficit_bytes,
                pool_free_cells,
                protected_commitments,
                prefill_active,
            })
            .map_err(|(_, err)| err)?;
        Ok(((r.restored_slots, r.bytes), r.partial_err))
    }
    /// Runs hysteresis-guarded expert restoration on idle slack and returns
    /// `((shrink_cells, restored_bytes), partial_err)`.
    fn restore_experts_on_slack(
        &mut self,
        slack_bytes: u64,
        prefill_active: bool,
    ) -> Result<((usize, u64), Option<EngError>), EngError> {
        let r = self
            .run_expert_residency_op(ExpertResidencyOp::RestoreSlack {
                slack_bytes,
                prefill_active,
            })
            .map_err(|(_, err)| err)?;
        Ok(((r.restored_slots, r.bytes), r.partial_err))
    }
    /// Shared progressive KV runtime coordinator owned by this device, present while active.
    fn progressive_kv(&self) -> Option<&StepProgressiveKvCoordinator> {
        None
    }
    /// Mutable progressive KV runtime coordinator owned by this device, present while active.
    fn progressive_kv_mut(&mut self) -> Option<&mut StepProgressiveKvCoordinator> {
        None
    }
    /// Opens a shared [`StepProgressiveKvCoordinator`] from process settings and this device's
    /// canonical state descriptor + MoE residency geometry, where supported.
    fn open_progressive_kv_from_env(
        &self,
    ) -> Result<Option<StepProgressiveKvCoordinator>, EngError> {
        Ok(None)
    }
    /// Updates the device's physical KV ceiling for bidirectional progressive KV growth/contraction.
    fn set_progressive_kv_ceiling(&mut self, _target_tokens: usize) -> Result<(), EngError> {
        Ok(())
    }
    /// Contracts one inactive private part's physical KV backing toward `cells` (`>= part fed`)
    /// and returns the device bytes actually reclaimed. Shared CoW/VMM pools and parts whose layout
    /// cannot shrink return `0`. The pool or VMM contraction path owns those bytes.
    fn shrink_part(&mut self, _part: &mut Self::Part, _cells: usize) -> Result<u64, EngError> {
        Ok(0)
    }
    /// Contracts the resident part's private physical KV backing toward `cells`
    /// (`>= populated`) and returns the device bytes actually reclaimed.
    fn shrink_resident_kv(&mut self, _cells: usize, _populated: usize) -> Result<u64, EngError> {
        Ok(0)
    }
    /// Applies a breakeven-gated phase residency transition (`DecodeAdaptiveCache` <-> `PrefillWholeLayer`).
    fn apply_phase_residency_mode(&mut self, _decision: &PhaseDecision) -> Result<(), EngError> {
        Ok(())
    }
    /// Optional hook to publish newly saved full prefix blocks into a GPU CoW block pool.
    fn publish_prefix_tokens(&mut self, _tokens: &[u32]) {}
    /// Optional hook to propagate tenant scope into device-resident prefix caches (e.g. GPU CoW).
    fn set_cow_tenant_scope(&mut self, _scope: Option<&str>) {}
    /// True for a device carrying hot resident state eligible for P1 compute coalescing (including
    /// GPU-CoW-backed steps whose `step_state()` routes parking via mixed hooks).
    fn has_hot_resident_state(&self) -> bool {
        #[cfg(feature = "native-cuda")]
        {
            self.step_state().is_some()
        }
        #[cfg(not(feature = "native-cuda"))]
        {
            false
        }
    }
    /// Optional mixed-state Honeycomb anchor save hook for devices without a uniform `step::State`
    /// (e.g., mixed `Global` + `LocalWindow` + `ConvOnly` relative attention).
    fn save_mixed_semantic_anchor(
        &mut self,
        _park: &mut SessionParkStore,
        _key: &[u32],
        _kind: AnchorKind,
        _cancel: &AtomicBool,
    ) -> Result<bool, EngError> {
        Ok(false)
    }
    /// Optional mixed-state Honeycomb anchor restore hook matching [`Self::save_mixed_semantic_anchor`].
    fn restore_mixed_semantic_anchor(
        &mut self,
        _park: &mut SessionParkStore,
        _prompt: &[u32],
        _limit: usize,
    ) -> Result<usize, EngError> {
        Ok(0)
    }
    /// Embedding vocabulary size for prompt token bounds checks.
    fn vocab_rows(&self) -> usize;
    /// Allocates a freshly zeroed sequence part holding `cells` positions.
    fn new_part(&mut self, cells: usize) -> Result<Self::Part, EngError>;
    /// Exchanges the currently active sequence part with `part` (host handle swap only).
    fn swap_part(&mut self, part: &mut Self::Part);
    /// The device's latched dormant settle fault. A device without a dormant executor returns
    /// `Ok(())`.
    fn check_dormant_latch(&self) -> Result<(), EngError> {
        Ok(())
    }
    /// Exchanges the currently active sequence part with `part`, reporting a refused exchange by
    /// value. The default performs [`Self::swap_part`] and returns `Ok(())`. A device whose
    /// exchange settles a dormant executor overrides it: on `Err` nothing was exchanged.
    fn swap_part_checked(&mut self, part: &mut Self::Part) -> Result<(), EngError> {
        self.swap_part(part);
        Ok(())
    }
    /// Reallocates an inactive `part` to `cells` positions, preserving all `fed` positions and
    /// destroying any recorded graphs before freeing old buffers.
    fn grow_part(&mut self, part: &mut Self::Part, cells: usize) -> Result<(), EngError>;
    /// Allocated cells of `part`.
    fn part_cells(part: &Self::Part) -> usize;
    /// Consumed positions of `part`.
    fn part_fed(part: &Self::Part) -> usize;
    /// Mutable references to `part`'s `(fed, failed)` cursor for [`DeviceStepper::swap_part_cursor`].
    fn part_cursor_mut(part: &mut Self::Part) -> (&mut usize, &mut bool);
    /// Exact device bytes required for a part holding `cells` positions.
    fn part_bytes_at(&self, cells: usize) -> u64;
    /// Exact physical device backing of one part by `(GlobalKv, SlidingWindowKv, RecurrentState)`
    /// bytes, for steps that can state their categories directly. A step whose part delegates KV
    /// storage to a shared pool returns `None` so the pool summary remains authoritative.
    fn part_category_backed_bytes(_part: &Self::Part) -> Option<(u64, u64, u64)> {
        None
    }
    /// Exact materialized bytes of one part's `(GlobalKv, SlidingWindowKv)` planes at
    /// `materialized_rows`, for states that track occupancy per category.
    fn part_category_occupied_bytes(
        _part: &Self::Part,
        _materialized_rows: usize,
    ) -> Option<(u64, u64)> {
        None
    }
    /// Exact physical device backing of the resident part by category, for a part private to
    /// the step.
    fn resident_category_backed_bytes(&self) -> Option<(u64, u64, u64)> {
        None
    }
    /// Exact materialized bytes of the resident part's `(GlobalKv, SlidingWindowKv)` planes.
    fn resident_category_occupied_bytes(&self, _materialized_rows: usize) -> Option<(u64, u64)> {
        None
    }
    /// Free device VRAM bytes now, where queryable.
    fn free_device_bytes(&self) -> Option<u64>;
    /// Total physical device VRAM capacity in bytes, where queryable.
    fn total_device_bytes(&self) -> Option<u64> {
        None
    }
    /// Authoritative KV backing summary (`Some(...)` for CoW or non-linear pooled steps,
    /// while `None` derives linear per-part sizing from `part_bytes_at`).
    fn kv_backing_summary(
        &self,
    ) -> Option<crate::family::mem::resource_ledger::PooledKvBackingSummary> {
        None
    }
    /// Visits every physical GPU CoW block pinned by the resident sequence handle.
    fn for_each_resident_cow_block(&self, _f: &mut dyn FnMut(u32)) {}
    /// Visits every physical GPU CoW block pinned by one inactive/dormant part handle.
    fn for_each_part_cow_block(&self, _part: &Self::Part, _f: &mut dyn FnMut(u32)) {}
    /// Owner-aware shared-slab summary naming the active and dormant handles that pin its
    /// physical blocks. Devices without a shared CoW pool return their existing summary.
    fn owned_kv_backing_summary(
        &self,
        _active_blocks: &[u32],
        _dormant_blocks: &[u32],
    ) -> Option<crate::family::mem::resource_ledger::PooledKvBackingSummary> {
        self.kv_backing_summary()
    }
    /// Physical GPU CoW KV block pool headroom: `(available_blocks, per_session_target_blocks,
    /// block_tokens)`, or `None` for non-CoW/linear-slab devices.
    fn cow_pool_block_headroom(&self) -> Option<(usize, usize, usize)> {
        None
    }
    /// Non-physical-slab VMM KV telemetry for global KV physical backing already owned additively
    /// by [`crate::family::mem::resource_ledger::ResourceLedgerVmmHooks`].
    fn vmm_kv_telemetry_input(
        &self,
        _total_parts: usize,
        _reclaimable_parts: usize,
        _logical_parts_ceiling: usize,
    ) -> Option<crate::family::mem::resource_ledger::PooledKvVmmTelemetryInput> {
        None
    }
    /// Contracts elastic VMM physical KV backing across all live inactive parts.
    fn contract_vmm_backing(
        &mut self,
        _target_tokens: usize,
        _live_parts: &mut [&mut Self::Part],
    ) -> Result<u64, EngError> {
        Ok(0)
    }
    /// Routed expert VRAM snapshot: `(total_vram_bytes, compacted_vram_bytes, full_layer_count)`.
    fn expert_residency_vram(&self) -> (u64, u64, usize) {
        (0, 0, 0)
    }
    /// Executes an atomic [`ExpertResidencyOp`] against this device's compacted expert store.
    fn run_expert_residency_op(
        &mut self,
        _op: ExpertResidencyOp<'_>,
    ) -> Result<ExpertResidencyOpResult, (Vec<u32>, EngError)> {
        Ok(ExpertResidencyOpResult::default())
    }
    /// Releases transient workspace buffers where supported and returns reclaimed bytes.
    fn release_transient_workspace(&mut self) -> u64 {
        0
    }
    /// Synchronizes the compute stream before dropping an inactive part's device buffers.
    fn sync_for_reclaim(&mut self) -> Result<(), EngError>;
    /// Canonical snapshot layout shape of this device's state.
    fn snapshot_shape(&self) -> SnapshotShape;
    /// Exact host snapshot byte size at `fed` positions.
    fn snapshot_bytes(&self, fed: usize) -> Result<usize, EngError>;

    /// Prepares copy-stream staging for an incremental H2D restore into an inactive part.
    /// Returning `Ok(false)` falls back cleanly to synchronous [`DeviceStep::import_snapshot`].
    fn ensure_async_h2d_ready(&self) -> Result<bool, EngError> {
        Ok(false)
    }
    /// Starts an incremental copy-stream H2D restore directly into an inactive `part`.
    fn begin_part_h2d_restore(
        &self,
        _part: &Self::Part,
        _snap: &StateSnapshot,
    ) -> Result<AsyncSnapshotImport, EngError> {
        Err(EngError::BadRequest(
            "async copy-stream H2D restore is not supported by this device".into(),
        ))
    }
    /// Advances an active copy-stream H2D restore on `part` by at most `max_chunks` chunks.
    fn step_part_h2d_restore(
        &self,
        _part: &mut Self::Part,
        _imp: &mut AsyncSnapshotImport,
        _max_chunks: usize,
        _blocking: bool,
    ) -> Result<bool, EngError> {
        Ok(true)
    }
    /// Cancels an active copy-stream H2D restore on `part` and resets its state.
    fn abort_part_h2d_restore(&self, _part: &mut Self::Part, _imp: &mut AsyncSnapshotImport) {}
    /// Whether this step can execute several inactive parts together in one batched trunk pass.
    fn batched(&self) -> bool {
        false
    }
    /// Checks whether the supplied inactive `parts` can share one batched trunk pass.
    /// Pass `includes_active = true` to include the currently active part.
    fn parts_can_batch_together(&self, _parts: &[&Self::Part], _includes_active: bool) -> bool {
        true
    }
    /// The largest direct multi-row body this device has qualified. The pooled host chunks
    /// larger caller windows exactly at this runtime width.
    fn direct_window_rows(&self) -> usize {
        2
    }
    /// Steps two or more inactive parts together and draws each sequence's next token from its own
    /// sampler.
    fn step_parts_drawn(
        &mut self,
        _parts: &mut [&mut Self::Part],
        _tokens: &[u32],
        _samplers: &[&Sampler],
        _sampler_vocab: usize,
    ) -> Result<Vec<u32>, EngError> {
        Err(EngError::Backend {
            operation: "pooled sessions",
            message: "this host has no batched step".to_owned(),
        })
    }
}

/// The fail-closed refusal of a progressive-KV expert budget: the resident routed experts still
/// exceed `target_bytes` after a demand reclaim freed `freed` bytes. The message names the
/// planner's machine-readable disposition, which tells a cost-bound deferral apart from a planner
/// that found no candidate.
fn expert_budget_refusal(
    target_bytes: u64,
    after: u64,
    freed: u64,
    disposition: crate::family::mem::moe_evict::ReclaimDisposition,
) -> EngError {
    use crate::family::mem::moe_evict::ReclaimDisposition;

    // A plan that reads feasible can still leave the target unmet when the applied reclaim freed
    // less than its estimate. The assessment re-plans from the post-reclaim state and can read
    // feasible again, so the refusal names that case.
    let planner = match disposition {
        ReclaimDisposition::Feasible(_) => {
            "planner feasible after reclaim: the applied plan freed less than its estimate"
                .to_owned()
        }
        other => format!(
            "planner {}, reason {}",
            other.outcome_str(),
            other.reason_str()
        ),
    };
    EngError::MemoryPlan(format!(
        "progressive KV expert budget {target_bytes} B cannot be met: {after} B routed-expert VRAM remains after reclaiming {freed} B ({planner})"
    ))
}

/// Shared [`PartHost`] + [`ExecutorOps`] + [`DiskOwner`] adapter over any [`PooledDeviceStep`].
pub(crate) struct PooledStepHost<D: PooledDeviceStep> {
    stepper: DeviceStepper<D>,
    eos: Arc<[u32]>,
    sampler_vocab: usize,
    prefill_piece: usize,
    prefix: PrefixStore<StateSnapshot, D::PrefixPath>,
    prefix_lookup: PrefixReport,
    shape: SnapshotShape,
    disk: Option<HostStoreDisk>,
    park: Option<SessionParkStore>,
    prefix_tier: PrefixTier,
    active_h2d: Option<(u64, AsyncSnapshotImport)>,
    /// Part id of an import aborted by a crossing. A start or cancel clears this id.
    /// Lets `step_async_h2d_restore` fail the cancelled restore instead of reporting `Ok(true)`.
    h2d_aborted_owner: Option<u64>,
    progressive_kv: Option<StepProgressiveKvCoordinator>,
    coalesce_qualified: bool,
    ledger: Arc<crate::family::mem::resource_ledger::ResourceLedger>,
    shared_cost: Arc<SharedResourceCost>,
}

impl<D: PooledDeviceStep> PooledStepHost<D> {
    fn has_prefix(&self) -> bool {
        let l = self.prefix.limits();
        l.entries > 0 || l.roots > 0
    }

    fn require_healthy(&self, operation: &'static str, detail: &str) -> Result<(), EngError> {
        if self.stepper.is_failed() {
            return Err(EngError::Backend {
                operation,
                message: detail.into(),
            });
        }
        Ok(())
    }

    fn restore_semantic_anchor_inner(
        &mut self,
        st: &mut DecodeSession,
        prompt: &[u32],
        limit: usize,
        allow_exact: bool,
    ) -> Result<usize, EngError> {
        let Some(park) = self.park.as_mut() else {
            return Ok(0);
        };
        let restore_res = {
            let has_step_state = {
                let dev = self.stepper.device();
                dev.step_state().is_some() && dev.shortlist_io().is_some()
            };
            if has_step_state {
                let dev = self.stepper.device();
                let ((state, stream), io) = (
                    dev.step_state().expect("checked"),
                    dev.shortlist_io().expect("checked"),
                );
                if allow_exact {
                    park.restore_loop_step_anchor_exact(io.ctx, stream, state, prompt, limit)
                } else {
                    park.restore_loop_step_anchor(io.ctx, stream, state, prompt, limit)
                }
            } else {
                self.stepper
                    .device_mut()
                    .restore_mixed_semantic_anchor(park, prompt, limit)
            }
        };
        let n = restore_res.inspect_err(|_| {
            let _ = self.stepper.reset();
        })?;
        if n > 0 {
            self.stepper.device_mut().after_state_import();
            self.stepper.set_restored_pos(n - 1);
            st.apply_restored_prefix(&prompt[..n]);
        }
        Ok(n)
    }

    #[cfg(test)]
    pub(crate) fn device_ref(&self) -> &D {
        self.stepper.device()
    }

    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn shared_cost_arc(&self) -> Arc<SharedResourceCost> {
        Arc::clone(&self.shared_cost)
    }

    #[cfg(test)]
    pub(crate) fn clear_park_anchors_for_test(&mut self) {
        if let Some(park) = self.park.as_mut() {
            park.clear_all_anchors_for_test();
        }
    }

    #[cfg(test)]
    pub(crate) fn corrupt_park_nvme_block_for_test(
        &mut self,
        key: &[u32],
        min_block_idx: usize,
    ) -> bool {
        self.park
            .as_mut()
            .is_some_and(|p| p.corrupt_nvme_block_of_anchor_for_test(key, min_block_idx))
    }

    #[cfg(test)]
    pub(crate) fn park_store_anchor_count_for_test(&self) -> usize {
        self.park.as_ref().map_or(0, |p| p.anchors().len())
    }
}

struct PooledStepTransitionTarget<'a, D: PooledDeviceStep> {
    dev: &'a mut D,
    runtime_floor: u64,
    expert_budget_bytes: u64,
    kv_context: usize,
    initial_kv_context: usize,
    kv_bytes: u64,
    planned_growth: Option<KvGrowthPlan>,
    pending_kv_step: Option<KvGrowthStep>,
}

impl<D: PooledDeviceStep> ResidencyTransitionTarget for PooledStepTransitionTarget<'_, D> {
    fn free_device_bytes(&self) -> Result<u64, EngError> {
        self.dev
            .free_device_bytes()
            .ok_or_else(|| EngError::Backend {
                operation: D::LABEL,
                message: "device memory query unavailable during residency transition".into(),
            })
    }

    fn device_headroom_bytes(&self) -> Result<u64, EngError> {
        Ok(self.runtime_floor)
    }

    fn memory_headroom_input(
        &self,
        reclaimable_bytes: u64,
        transient_peak_bytes: u64,
    ) -> Result<MemoryHeadroomInput, EngError> {
        let free = self.free_device_bytes()?;
        let capacity_bytes = self.dev.total_device_bytes().unwrap_or_else(|| {
            free.saturating_add(self.kv_bytes)
                .saturating_add(self.resident_expert_bytes())
        });
        let committed_physical_bytes = capacity_bytes.saturating_sub(free);
        Ok(MemoryHeadroomInput {
            capacity_bytes,
            committed_physical_bytes,
            reclaimable_bytes: reclaimable_bytes.min(committed_physical_bytes),
            transient_peak_bytes,
            active_sessions: 1,
        })
    }

    fn resident_expert_bytes(&self) -> u64 {
        self.dev.expert_residency_vram().0
    }

    fn estimated_cache_bytes(&self) -> u64 {
        self.dev.expert_residency_vram().1
    }

    fn total_whole_layers(&self) -> usize {
        self.dev.expert_residency_vram().2
    }

    fn synchronize_readers(&mut self, _operation: &'static str) -> Result<(), EngError> {
        self.dev.sync_for_reclaim()
    }

    fn snapshot_warmth(&mut self) {}

    fn release_transient_workspace(&mut self) -> u64 {
        self.dev.release_transient_workspace()
    }

    fn clear_disposable_cache(&mut self) -> (u64, usize) {
        (0, 0)
    }

    fn refill_disposable_cache(&mut self) -> Result<(u64, usize), EngError> {
        let free = self.free_device_bytes().unwrap_or(0);
        // The pooled refill restores the same compacted banks as whole-layer promotion.
        let limit = ExpertGrowthLimit {
            headroom_bytes: self.runtime_floor,
            max_growth_bytes: self
                .expert_budget_bytes
                .saturating_sub(self.resident_expert_bytes()),
        };
        let slack_bytes = limit.remaining(free, 0);
        if slack_bytes == 0 {
            return Ok((0, 0));
        }
        let res = self
            .dev
            .run_expert_residency_op(ExpertResidencyOp::RefillCache { slack_bytes })
            .map_err(|(_, err)| err)?;
        // Best-effort opportunistic cache refill stops cleanly when live VRAM reaches the runtime
        // floor (`EngError::MemoryPlan`); preserve propagation of corruption, backend,
        // cancellation, and resource-ownership errors.
        if let Some(err) = res.partial_err
            && !matches!(err, EngError::MemoryPlan(_))
        {
            return Err(err);
        }
        Ok((res.bytes, res.restored_slots))
    }

    fn plan_kv_growth(&self, _needed_tokens: usize) -> Result<Option<KvGrowthPlan>, EngError> {
        Ok(self.planned_growth)
    }

    fn evict_whole_layers_for_headroom(
        &mut self,
        required_free: u64,
    ) -> Result<Vec<u32>, EngError> {
        let free = self.free_device_bytes()?;
        let deficit_bytes = required_free.saturating_sub(free);
        if deficit_bytes == 0 {
            return Ok(Vec::new());
        }
        let res = self
            .dev
            .run_expert_residency_op(ExpertResidencyOp::EvictWholeLayers { deficit_bytes })
            .map_err(|(_, err)| err)?;
        Ok(res.layers)
    }

    fn resize_physical_kv(
        &mut self,
        target_context: usize,
        _populated_tokens: usize,
        _swap_floor_bytes: u64,
    ) -> Result<KvResizeOutcome, EngError> {
        let old_context = self.kv_context;
        let old_bytes = self.kv_bytes;
        let new_bytes = if let Some(step) = self.pending_kv_step.take() {
            self.dev
                .set_progressive_kv_ceiling(step.new_physical_tokens)?;
            step.new_kv_bytes
        } else {
            old_bytes
        };
        self.kv_context = target_context;
        self.kv_bytes = new_bytes;
        Ok(KvResizeOutcome {
            old_context,
            new_context: target_context,
            old_bytes,
            new_bytes,
            global_visits: 1,
            min_free_bytes: self.free_device_bytes().unwrap_or(0),
        })
    }

    fn contract_physical_kv_to_initial(&mut self) -> Result<Option<KvResizeOutcome>, EngError> {
        if self.kv_context <= self.initial_kv_context {
            return Ok(None);
        }
        let old_context = self.kv_context;
        let old_bytes = self.kv_bytes;
        self.dev
            .set_progressive_kv_ceiling(self.initial_kv_context)?;
        let new_bytes = self.dev.part_bytes_at(self.initial_kv_context);
        self.kv_context = self.initial_kv_context;
        self.kv_bytes = new_bytes;
        Ok(Some(KvResizeOutcome {
            old_context,
            new_context: self.initial_kv_context,
            old_bytes,
            new_bytes,
            global_visits: 1,
            min_free_bytes: self.free_device_bytes().unwrap_or(0),
        }))
    }

    fn promote_whole_layers(
        &mut self,
        limit: ExpertGrowthLimit,
    ) -> Result<WholeLayerPromotionOutcome, (Vec<u32>, EngError)> {
        self.dev
            .run_expert_residency_op(ExpertResidencyOp::PromoteWholeLayers(limit))
            .map(|res| res.promotion)
    }

    fn evict_whole_layers(&mut self, layers: &[u32]) -> u64 {
        self.dev
            .run_expert_residency_op(ExpertResidencyOp::EvictSpecificLayers { layers })
            .map_or(0, |res| res.bytes)
    }
}

impl<D: PooledDeviceStep> DiskOwner for PooledStepHost<D> {
    type Snapshot = StateSnapshot;
    type Path = D::PrefixPath;
    type Family<'a>
        = StateFamily<'a, D::PrefixPath>
    where
        Self: 'a;
    type Restore = ();

    fn disk_ref(&self) -> Option<&HostStoreDisk> {
        self.disk.as_ref()
    }

    fn disk_mut(&mut self) -> Option<&mut HostStoreDisk> {
        self.disk.as_mut()
    }

    fn disk_parts(
        &mut self,
        _restore: Option<()>,
    ) -> Option<DiskParts<'_, StateFamily<'_, D::PrefixPath>>> {
        let longest = PartHost::trained_ceiling_cells(self);
        let disk = self.disk.as_mut()?;
        Some(DiskParts {
            disk,
            family: StateFamily::new(&self.shape, longest),
            store: &mut self.prefix,
        })
    }

    fn restore_path(&self) -> D::PrefixPath {
        self.stepper.device().prefix_path()
    }
}

impl<D: PooledDeviceStep> TokenStepper for PooledStepHost<D> {
    const OPERATION: &'static str = D::OPERATION;

    fn feed(&mut self, token: u32) -> Result<(), EngError> {
        self.stepper.feed(token)
    }

    fn feed_rows(&mut self, tokens: &[u32]) -> Result<(), EngError> {
        self.stepper.feed_rows(tokens)
    }

    fn stepper_prefill_piece(&self) -> Option<usize> {
        self.stepper
            .stepper_prefill_piece()
            .or(Some(self.prefill_piece))
    }

    fn supports_embed_rows(&self) -> bool {
        self.stepper.supports_embed_rows()
    }

    fn feed_embed_rows(&mut self, rows: &[f32], row_width: usize) -> Result<(), EngError> {
        self.stepper.feed_embed_rows(rows, row_width)
    }

    fn logits(&mut self, token: u32) -> Result<Vec<f32>, EngError> {
        self.stepper.logits(token)
    }

    fn set_request_budget(&mut self, prompt_tokens: usize, completion_limit: Option<u32>) {
        self.stepper
            .set_request_budget(prompt_tokens, completion_limit);
    }

    fn resolve_forward_steer_effort(
        &self,
        effort: Option<crate::tokenizer::ReasoningEffort>,
    ) -> Result<Option<(f32, bool)>, EngError> {
        self.stepper.resolve_forward_steer_effort(effort)
    }

    fn set_forward_steer_effort(
        &mut self,
        effort: Option<crate::tokenizer::ReasoningEffort>,
    ) -> Result<(), EngError> {
        self.stepper.set_forward_steer_effort(effort)
    }

    fn supports_compact_scoring(&self) -> bool {
        self.stepper.supports_compact_scoring()
    }

    fn compact_row(
        &mut self,
        token: u32,
        selected: u32,
        sampler_vocab: usize,
    ) -> Result<Option<crate::family::scoring::CompactRow>, EngError> {
        self.stepper.compact_row(token, selected, sampler_vocab)
    }

    fn compact_batch_size(&self) -> usize {
        self.stepper.compact_batch_size()
    }

    fn compact_rows_batch(
        &mut self,
        inputs: &[u32],
        selected: &[u32],
        sampler_vocab: usize,
    ) -> Result<Option<Vec<crate::family::scoring::CompactRow>>, EngError> {
        self.stepper
            .compact_rows_batch(inputs, selected, sampler_vocab)
    }

    fn accounting_slot(&self) -> Option<crate::family::mem::accounting_report::AccountingSlot> {
        TokenStepper::accounting_slot(&self.stepper)
    }

    fn on_turn_end(&mut self, aborted: bool) {
        self.stepper.on_turn_end(aborted);
    }

    fn next_token(
        &mut self,
        token: u32,
        sampler: &mut Sampler,
        sampler_vocab: usize,
    ) -> Result<u32, EngError> {
        self.stepper.next_token(token, sampler, sampler_vocab)
    }

    fn fed(&self) -> usize {
        self.stepper.fed()
    }

    fn enforces_output_constraints(&self) -> bool {
        self.stepper.enforces_output_constraints()
    }

    fn reset(&mut self) -> Result<(), EngError> {
        self.stepper.reset()
    }

    fn keep(&mut self) -> Result<Kept, EngError> {
        self.stepper.keep()
    }

    fn put_back(&mut self, kept: &Kept) -> Result<(), EngError> {
        self.stepper.put_back(kept)
    }

    fn kept_bytes(&self) -> Option<u64> {
        self.stepper.kept_bytes()
    }

    fn kept_generation(&self) -> u64 {
        self.stepper.kept_generation()
    }

    // Parity with the Metal pooled host: no `DeviceStep` reports an expert bank, so this is
    // `None` today, and a producer added behind `DeviceStepper` is not dropped at this layer.
    fn stepper_prefill_bank_report(&self) -> Option<crate::sched::job::PrefillBankReport> {
        self.stepper.stepper_prefill_bank_report()
    }

    fn stepper_layer_visit_report(&self) -> Option<crate::sched::job::LayerVisitReport> {
        self.stepper.stepper_layer_visit_report()
    }

    fn dormant_report(&self) -> Option<DormantReport> {
        self.stepper.dormant_report()
    }

    fn moe_heat_report(&self) -> Option<crate::family::mem::moe_heat::MoeHeatReport> {
        self.stepper.moe_heat_report()
    }

    fn moe_heat_counts(&self) -> Option<crate::family::mem::moe_heat::MoeHeatCountsSnapshot> {
        self.stepper.moe_heat_counts()
    }

    fn moe_evict_report(&self) -> Option<crate::family::mem::moe_evict::MoeEvictReport> {
        self.stepper.moe_evict_report()
    }

    // Parity with the Metal pooled host: no `DeviceStep` reports a residency degradation, so
    // this is `None` today, and a producer added behind `DeviceStepper` is not dropped here.
    fn residency_degradation(&self) -> Option<String> {
        self.stepper.residency_degradation()
    }

    fn numerical_terms(&self) -> Option<crate::family::execution_identity::NumericalTerms> {
        self.stepper.numerical_terms()
    }

    fn kv_dtype_label(&self) -> Option<String> {
        self.stepper.kv_dtype_label()
    }

    fn kv_transform(&self) -> crate::family::kv_format::KvTransformMeta {
        self.stepper.kv_transform()
    }

    fn apply_cassette_op(
        &mut self,
        op: &crate::family::step::cassette::CassetteSelectOp,
    ) -> crate::family::step::cassette::CassetteApplyOutcome {
        ExecutorOps::apply_cassette(self, op)
    }
}

impl<D: PooledDeviceStep> ExecutorOps for PooledStepHost<D> {
    type Session = DecodeSession;

    fn enforces_output_constraints(&self) -> bool {
        TokenStepper::enforces_output_constraints(&self.stepper)
    }

    fn layer_visit_report(&self) -> Option<crate::sched::job::LayerVisitReport> {
        self.stepper.stepper_layer_visit_report()
    }

    fn check_prompt(&self, prompt_tokens: usize) -> Result<(), EngError> {
        let limit = if PartHost::progressive_kv(self).is_some() {
            PartHost::trained_ceiling_cells(self)
        } else {
            self.stepper.device().ceiling_cells()
        };
        check_prompt(prompt_tokens, limit)
    }

    fn history<'s>(&self, st: &'s DecodeSession) -> &'s [u32] {
        st.history()
    }

    fn reset(&mut self, st: &mut DecodeSession) -> Result<(), EngError> {
        st.reset(self)
    }

    #[cfg(any(
        all(feature = "native-mlx", target_os = "macos", target_arch = "aarch64"),
        all(feature = "native-cuda", target_os = "linux")
    ))]
    crate::family::executor::impl_serial_score!(DecodeSession, |this, _st, req, cancel| {
        let vocab = this.sampler_vocab;
        crate::family::executor::score_serial_rows(&mut this.stepper, req, cancel, vocab)
    });

    fn prefill(&mut self, st: &mut DecodeSession, toks: &[u32]) -> Result<(), EngError> {
        let context = self.stepper.device().context_cells();
        st.prefill(self, toks, context)
    }

    fn prefill_piece(&self) -> Option<usize> {
        Some(self.prefill_piece)
    }

    fn decode(
        &mut self,
        st: &mut DecodeSession,
        generation: &mut GenerationState,
    ) -> Result<DecodeBatch, EngError> {
        let eos = Arc::clone(&self.eos);
        let limits = Limits {
            eos: &eos,
            sampler_vocab: self.sampler_vocab,
            context_limit: self.stepper.device().context_cells(),
        };
        st.decode(self, generation, &limits)
    }

    fn boundary(&mut self, _st: &mut DecodeSession) {}

    fn prefix_limits(&self) -> StoreLimits {
        self.prefix.limits()
    }

    fn prefix_store_active(&self) -> bool {
        self.has_prefix()
    }

    /// The worker cuts one rolling Block per stored path at this spacing. Without a prefix
    /// store there is no path to cut for, so the spacing is not reported (same rule as the
    /// Metal pooled host).
    fn prefix_block_spacing(&self) -> Option<usize> {
        self.prefix_store_active()
            .then(crate::family::session::prefix_block_spacing)
            .flatten()
    }

    fn evict_one_prefix_entry(&mut self, protect: Option<u64>) -> Option<u64> {
        crate::family::step::state_disk::evict_one_snapshot_entry(&mut self.prefix, protect)
    }

    fn residency_degradation(&self) -> Option<String> {
        self.stepper.residency_degradation()
    }

    fn set_tenant_scope(&mut self, scope: Option<&str>) {
        crate::family::step::state_disk::bind_step_tenant_scope(
            &mut self.prefix,
            self.disk.as_mut(),
            self.park.as_mut(),
            scope,
        );
        self.stepper.device_mut().set_cow_tenant_scope(scope);
    }

    fn resolve_forward_steer_effort(
        &self,
        effort: Option<crate::tokenizer::ReasoningEffort>,
    ) -> Result<Option<(f32, bool)>, EngError> {
        self.stepper.resolve_forward_steer_effort(effort)
    }

    fn set_reasoning_effort(
        &mut self,
        _st: &mut DecodeSession,
        effort: Option<crate::tokenizer::ReasoningEffort>,
    ) -> Result<(), EngError> {
        self.stepper.set_forward_steer_effort(effort)
    }

    fn apply_cassette(
        &mut self,
        op: &crate::family::step::cassette::CassetteSelectOp,
    ) -> crate::family::step::cassette::CassetteApplyOutcome {
        let outcome = TokenStepper::apply_cassette_op(&mut self.stepper, op);
        if outcome.invalidated {
            self.prefix.clear();
            if let Some(disk) = self.disk.as_mut() {
                disk.set_cassette_active(outcome.active_after);
            }
            if let Some(park) = self.park.as_mut() {
                park.clear_all_anchors();
            }
        }
        outcome
    }

    fn prefix_report(&self) -> Option<PrefixReport> {
        self.has_prefix().then(|| PrefixReport {
            entries: u32::try_from(self.prefix.entries_len() + self.prefix.roots_len())
                .unwrap_or(u32::MAX),
            bytes: self
                .prefix
                .snapshots()
                .map(StateSnapshot::payload_bytes)
                .sum(),
            tier: self.prefix_tier,
            ..self.prefix_lookup
        })
    }

    fn prefix_catalog(&self) -> Vec<PrefixCatalogEntry> {
        let mut entries = if self.has_prefix() {
            let path = self.stepper.device().prefix_path();
            let mut out = self
                .prefix
                .catalog_for_path_with_bytes(&path, |snap| (None, snap.payload_bytes()));
            if let Some(disk) = &self.disk {
                let max_positions = if PartHost::progressive_kv(self).is_some() {
                    PartHost::trained_ceiling_cells(self)
                } else {
                    self.stepper.device().ceiling_cells()
                };
                disk.append_catalog_entries(&mut out, max_positions);
            }
            out
        } else {
            Vec::new()
        };
        merge_park_catalog(&mut entries, self.park.as_ref());
        entries
    }

    fn has_disk_tier(&self) -> bool {
        self.disk.is_some()
    }

    fn save_prefix(
        &mut self,
        st: &DecodeSession,
        key: &[u32],
        kind: SaveKind,
    ) -> Result<bool, EngError> {
        if !self.has_prefix() {
            return Ok(false);
        }
        self.require_healthy(
            D::OPERATION,
            "cannot save prefix from a failed pooled session",
        )?;
        let fed = self.stepper.fed();
        let path = self.stepper.device().prefix_path();
        let bytes = self.stepper.device().snapshot_bytes(fed)?;
        let mut slot = std::mem::take(&mut self.prefix);
        let held_bytes: u64 = slot.snapshots().map(StateSnapshot::payload_bytes).sum();
        let (live_budget, live_spare) =
            crate::family::host_store::live_snapshot_budget("a kept step state", held_bytes);
        let budget = crate::family::session::SnapshotBudget {
            limit: live_budget,
            incoming: bytes as u64,
            size: &StateSnapshot::payload_bytes,
        };
        let mut logged_refusal = false;
        let saved = st.save_prefix_budgeted(&mut slot, key, path, fed, kind, budget, || {
            if let Err(err) = crate::family::step::keep::admit(bytes) {
                logged_refusal = true;
                eprintln!(
                    "{}: prefix save skipped ({fed} positions, {bytes} B): {}",
                    D::LABEL,
                    err.describe()
                );
                return Err(err);
            }
            self.stepper
                .device_mut()
                .export_snapshot_mut(fed)?
                .ok_or_else(|| {
                    EngError::BadRequest(format!(
                        "{}: device returned no snapshot for prefix save",
                        D::OPERATION
                    ))
                })
        });
        if matches!(saved, Ok(false))
            && !logged_refusal
            && let Some(spare) = live_spare
        {
            let why = if (bytes as u64) > live_budget {
                ""
            } else {
                "; the entries it may retire cannot make room"
            };
            eprintln!(
                "{}: prefix save skipped ({fed} positions, {bytes} B): live budget {live_budget} B ({held_bytes} B held + {spare} B spare){why}",
                D::LABEL
            );
        }
        self.prefix = slot;
        if matches!(saved, Ok(true)) {
            self.stepper.device_mut().publish_prefix_tokens(key);
            self.spill_after_save();
        }
        saved
    }

    fn restore_prefix(
        &mut self,
        st: &mut DecodeSession,
        prompt: &[u32],
    ) -> Result<usize, EngError> {
        if !self.has_prefix() {
            return Ok(0);
        }
        self.prefix.set_shadow_enabled(shadow_block_lcp_enabled());
        self.promote_from_disk((), prompt);
        let path = self.stepper.device().prefix_path();
        let mut slot = std::mem::take(&mut self.prefix);
        let covered = st.restore_prefix(&mut slot, prompt, path, |saved| {
            let fed = saved.fed();
            self.stepper
                .device_mut()
                .import_snapshot_with_tokens(saved, prompt.get(..fed))?;
            self.stepper.set_restored_pos(fed);
            Ok(())
        });
        self.prefix = slot;
        let covered = covered?;
        self.prefix_lookup = prefix_lookup(&self.prefix, prompt, covered);
        if self.disk.is_some() {
            self.prefix_tier = self.restore_tier_of(covered, None);
        }
        Ok(covered)
    }

    fn after_emit(&mut self) -> Result<(), EngError> {
        self.pump_disk_phase(PumpPhase::Decode);
        Ok(())
    }

    fn background_pending(&self) -> bool {
        DiskOwner::disk_pending(self)
    }

    fn background_step(&mut self) {
        self.pump_disk_phase(PumpPhase::Idle);
    }

    fn background_step_phase(&mut self, phase: crate::family::executor::BackgroundPhase) {
        self.background_step_disk_phase(phase);
    }

    fn background_drain(&mut self) {
        if let Some(disk) = self.disk.as_mut() {
            disk.cancel_async_promote();
        }
        self.drain_disk();
    }

    fn start_async_disk_promote(
        &mut self,
        prompt: &[u32],
        _tip: Option<usize>,
        cancel: Arc<AtomicBool>,
    ) -> AsyncDiskPromoteStart {
        if !self.has_prefix() {
            return AsyncDiskPromoteStart::NotNeeded;
        }
        self.start_async_disk_promote_owner((), prompt, cancel)
    }

    fn poll_async_disk_promotes(&mut self) -> Vec<(u64, bool)> {
        self.poll_async_disk_promotes_owner(())
    }

    fn cancel_async_disk_promote_id(&mut self, id: u64) {
        self.cancel_async_disk_promote_owner(Some(id));
    }

    fn cancel_async_disk_promote(&mut self) {
        self.cancel_async_disk_promote_owner(None);
    }

    fn dormant_report(&self) -> Option<DormantReport> {
        self.stepper.device().dormant_report()
    }

    fn moe_heat_report(&self) -> Option<crate::family::mem::moe_heat::MoeHeatReport> {
        self.stepper.device().moe_heat_report()
    }

    fn moe_heat_counts(&self) -> Option<crate::family::mem::moe_heat::MoeHeatCountsSnapshot> {
        self.stepper.device().moe_heat_counts()
    }

    fn moe_evict_report(&self) -> Option<crate::family::mem::moe_evict::MoeEvictReport> {
        self.stepper.device().moe_evict_report()
    }

    fn numerical_terms(&self) -> Option<crate::family::execution_identity::NumericalTerms> {
        TokenStepper::numerical_terms(self)
    }

    fn kv_dtype_label(&self) -> Option<String> {
        self.stepper.device().kv_dtype_label()
    }

    fn kv_transform(&self) -> crate::family::kv_format::KvTransformMeta {
        self.stepper.device().kv_transform()
    }

    fn coalesce_qualified_default(&self) -> bool {
        self.coalesce_qualified
    }

    fn resource_ledger_arc(
        &self,
    ) -> Option<Arc<crate::family::mem::resource_ledger::ResourceLedger>> {
        Some(Arc::clone(&self.ledger))
    }

    fn accounting_slot(&self) -> Option<crate::family::mem::accounting_report::AccountingSlot> {
        TokenStepper::accounting_slot(&self.stepper)
    }

    fn shared_disk_budget(&mut self) -> Option<Arc<crate::family::kv_disk::SharedDiskBudget>> {
        PartHost::shared_disk_budget(self)
    }
}

impl<D: PooledDeviceStep> PartHost for PooledStepHost<D> {
    type Part = D::Part;
    const LABEL: &'static str = D::LABEL;

    fn check_sessions(&self) -> Result<(), EngError> {
        self.stepper.device().check_sessions()
    }

    fn funded_sessions(&self) -> Option<usize> {
        self.stepper.device().funded_sessions()
    }

    fn context_cells(&self) -> usize {
        self.stepper.device().context_cells()
    }

    fn forward_failed(&self) -> bool {
        self.stepper.device().forward_failed()
    }

    fn ceiling_cells(&self) -> usize {
        if let Some(c) = PartHost::progressive_kv(self) {
            return c.physical_tokens();
        }
        self.stepper.device().ceiling_cells()
    }

    fn trained_ceiling_cells(&self) -> usize {
        if let Some(c) = PartHost::progressive_kv(self) {
            return c.logical_max_tokens();
        }
        self.stepper.device().trained_ceiling_cells()
    }

    fn invalidate_part_graphs(part: &mut Self::Part) {
        D::invalidate_part_graphs(part);
    }

    fn moe_evict_reclaimable(&self) -> (usize, u64) {
        self.stepper.device().moe_evict_reclaimable()
    }

    fn expert_reclaim_blocker(&self) -> Option<&'static str> {
        #[cfg(feature = "native-cuda")]
        if let Some(store) = self.stepper.device().compacted_expert_store() {
            return store.expert_reclaim_blocker();
        }
        None
    }

    fn set_moe_runtime_context(&self, active_sessions: usize, kv_pressure_ratio: f64) {
        self.stepper
            .device()
            .set_moe_runtime_context(active_sessions, kv_pressure_ratio);
    }

    fn has_evicted_experts(&self) -> bool {
        self.stepper.device().has_evicted_experts()
    }

    fn expert_residency_ledger_owner(
        &self,
    ) -> Option<crate::family::mem::resource_ledger::ResourceOwnerId> {
        #[cfg(feature = "native-cuda")]
        {
            self.stepper
                .device()
                .compacted_expert_store()
                .and_then(|store| store.residency_ledger_owner())
        }
        #[cfg(not(feature = "native-cuda"))]
        {
            None
        }
    }

    fn expert_residency_ledger_input(
        &self,
    ) -> Option<crate::family::mem::resource_ledger::ExpertResidencyLedgerInput> {
        #[cfg(feature = "native-cuda")]
        {
            self.stepper
                .device()
                .compacted_expert_store()
                .map(|store| store.residency_ledger_input(false))
        }
        #[cfg(not(feature = "native-cuda"))]
        {
            None
        }
    }

    fn moe_evict_staging_bytes(&self) -> u64 {
        self.stepper.device().moe_evict_staging_bytes()
    }

    fn assess_reclaim_for_demand(
        &self,
        deficit_bytes: u64,
        protected_commitments: u64,
        prefill_active: bool,
    ) -> crate::family::mem::moe_evict::ReclaimDisposition {
        self.stepper.device().assess_reclaim_for_demand(
            deficit_bytes,
            protected_commitments,
            prefill_active,
        )
    }

    fn would_reclaim_for_demand(&self, deficit_bytes: u64, prefill_active: bool) -> bool {
        self.assess_reclaim_for_demand(deficit_bytes, 0, prefill_active)
            .is_feasible()
    }

    fn would_restore_on_slack(&self, slack_bytes: u64, prefill_active: bool) -> bool {
        self.stepper
            .device()
            .would_restore_on_slack(slack_bytes, prefill_active)
    }

    fn reclaim_experts_for_demand(
        &mut self,
        deficit_bytes: u64,
        pool_free_cells: usize,
        prefill_active: bool,
    ) -> Result<((usize, u64), Option<EngError>), EngError> {
        self.reclaim_experts_for_demand_with_protected(
            deficit_bytes,
            pool_free_cells,
            0,
            prefill_active,
        )
    }

    fn reclaim_experts_for_demand_with_protected(
        &mut self,
        deficit_bytes: u64,
        pool_free_cells: usize,
        protected_commitments: u64,
        prefill_active: bool,
    ) -> Result<((usize, u64), Option<EngError>), EngError> {
        self.stepper
            .device_mut()
            .reclaim_experts_for_demand_with_protected(
                deficit_bytes,
                pool_free_cells,
                protected_commitments,
                prefill_active,
            )
    }

    fn restore_experts_on_slack(
        &mut self,
        slack_bytes: u64,
        prefill_active: bool,
    ) -> Result<((usize, u64), Option<EngError>), EngError> {
        self.stepper
            .device_mut()
            .restore_experts_on_slack(slack_bytes, prefill_active)
    }

    fn expert_resident_bytes(&self) -> u64 {
        self.stepper
            .device()
            .expert_residency_vram()
            .0
            .saturating_sub(self.moe_evict_staging_bytes())
    }

    fn enforce_expert_budget(
        &mut self,
        target_bytes: u64,
        protected_commitments: u64,
    ) -> Result<u64, EngError> {
        let before = self.expert_resident_bytes();
        let deficit = before.saturating_sub(target_bytes);
        if deficit == 0 {
            return Ok(0);
        }
        let ((_, freed), partial_err) = self.reclaim_experts_for_demand_with_protected(
            deficit,
            0,
            protected_commitments,
            false,
        )?;
        if let Some(err) = partial_err {
            return Err(err);
        }
        let after = self.expert_resident_bytes();
        if after > target_bytes {
            // Name the planner's machine-readable disposition so the refusal tells a cost-bound
            // deferral from a planner that found no candidate (#253).
            let disposition = self.assess_reclaim_for_demand(deficit, protected_commitments, false);
            return Err(expert_budget_refusal(
                target_bytes,
                after,
                freed,
                disposition,
            ));
        }
        Ok(before.saturating_sub(after))
    }

    fn progressive_kv(&self) -> Option<&StepProgressiveKvCoordinator> {
        self.progressive_kv
            .as_ref()
            .or_else(|| self.stepper.device().progressive_kv())
    }

    fn progressive_kv_mut(&mut self) -> Option<&mut StepProgressiveKvCoordinator> {
        if let Some(c) = self.progressive_kv.as_mut() {
            return Some(c);
        }
        self.stepper.device_mut().progressive_kv_mut()
    }

    fn apply_progressive_kv_growth(&mut self, step: &KvGrowthStep) -> Result<(), EngError> {
        if self.stepper.device().free_device_bytes().is_none() {
            return self
                .stepper
                .device_mut()
                .set_progressive_kv_ceiling(step.new_physical_tokens);
        }
        let runtime_floor = crate::family::mem::DEVICE.runtime_overhead_floor;
        let populated = self
            .progressive_kv
            .as_ref()
            .map_or(0, |c| c.outstanding_credits());
        let initial_kv = self.progressive_kv.as_ref().map_or_else(
            || self.stepper.device().context_cells(),
            |c| c.initial_physical_tokens(),
        );
        let kv_context = self.stepper.device().ceiling_cells();
        let growth_plan = KvGrowthPlan {
            target_context: step.new_physical_tokens,
            // `set_progressive_kv_ceiling` updates the pooled ceiling without eagerly allocating
            // `added_kv_bytes` up front; actual session KV planes allocate lazily in
            // `new_part`/`grow_part` behind Honeycomb-first `reclaim_idle_for_demand`. Using
            // `delta_bytes = 0` ensures `execute_kv_growth` only pre-evicts whole layers when
            // live free VRAM is already below `runtime_floor`, and `refill_after = false` avoids
            // immediately re-uploading evicted experts before the upcoming session KV allocation.
            delta_bytes: 0,
            one_visit_bytes: self.stepper.device().part_bytes_at(1),
        };
        let mut target = PooledStepTransitionTarget {
            dev: self.stepper.device_mut(),
            runtime_floor,
            expert_budget_bytes: step.new_expert_budget_bytes,
            kv_context,
            initial_kv_context: initial_kv,
            kv_bytes: step.new_kv_bytes.saturating_sub(step.added_kv_bytes),
            planned_growth: Some(growth_plan),
            pending_kv_step: Some(step.clone()),
        };
        let rt = self
            .progressive_kv
            .as_mut()
            .and_then(StepProgressiveKvCoordinator::phase_runtime_mut);
        execute_kv_growth(rt, &mut target, populated, step.new_physical_tokens, false)?;
        Ok(())
    }

    fn apply_progressive_kv_contraction(
        &mut self,
        step: &KvContractionStep,
    ) -> Result<(), EngError> {
        self.stepper
            .device_mut()
            .set_progressive_kv_ceiling(step.new_physical_tokens)
    }

    fn apply_phase_residency_mode(&mut self, decision: &PhaseDecision) -> Result<(), EngError> {
        if !decision.switched {
            return Ok(());
        }
        if self.stepper.device().free_device_bytes().is_some()
            && let Some(coord) = self.progressive_kv.as_mut()
            && coord.phase_runtime_mut().is_some()
        {
            let runtime_floor = crate::family::mem::DEVICE
                .runtime_overhead_floor
                .saturating_add(decision.transition_cost.temp_headroom_bytes);
            let kv_context = self.stepper.device().ceiling_cells();
            let mut target = PooledStepTransitionTarget {
                dev: self.stepper.device_mut(),
                runtime_floor,
                expert_budget_bytes: coord.current_expert_budget_bytes(),
                kv_context,
                initial_kv_context: coord.initial_physical_tokens(),
                kv_bytes: coord.current_kv_bytes(),
                planned_growth: None,
                pending_kv_step: None,
            };
            let transitioned_bytes =
                execute_phase_decision(coord.phase_runtime_mut(), &mut target, decision)?;
            coord.record_phase_transition_bytes(transitioned_bytes);
        }
        self.stepper
            .device_mut()
            .apply_phase_residency_mode(decision)
    }

    fn dynamic_recurrent_backed_sessions(&self) -> Option<usize> {
        self.stepper
            .device()
            .funded_sessions()
            .and_then(crate::family::step::dormant_exec::resolve_dynamic_recurrent_backed_sessions)
    }

    fn new_part(&mut self, cells: usize) -> Result<Self::Part, EngError> {
        self.stepper.device_mut().new_part(cells)
    }

    #[cfg(all(test, feature = "native-cuda"))]
    fn export_active_part_snapshot(&mut self) -> Result<Option<StateSnapshot>, EngError> {
        let fed = self.stepper.fed();
        self.stepper.device_mut().export_snapshot_mut(fed)
    }

    fn swap_part(&mut self, part: &mut Self::Part) {
        let (fed, failed) = D::part_cursor_mut(part);
        self.stepper.swap_part_cursor(fed, failed);
        self.stepper.device_mut().swap_part(part);
    }

    /// The latch lives in the device's dormant executor, which the guards in the pooled callers
    /// ask through this host.
    fn check_dormant_latch(&self) -> Result<(), EngError> {
        self.stepper.device().check_dormant_latch()
    }

    /// The device settles its dormant staging inside the exchange. A refused exchange is reported
    /// here, and the cursor exchange is undone. The stepper then stays on the part it still runs.
    fn swap_part_checked(&mut self, part: &mut Self::Part) -> Result<(), EngError> {
        let (fed, failed) = D::part_cursor_mut(part);
        self.stepper.swap_part_cursor(fed, failed);
        match self.stepper.device_mut().swap_part_checked(part) {
            Ok(()) => Ok(()),
            Err(err) => {
                let (fed, failed) = D::part_cursor_mut(part);
                self.stepper.swap_part_cursor(fed, failed);
                Err(err)
            }
        }
    }

    fn grow_part(&mut self, part: &mut Self::Part, cells: usize) -> Result<(), EngError> {
        self.stepper.device_mut().grow_part(part, cells)
    }

    fn shrink_part(&mut self, part: &mut Self::Part, cells: usize) -> Result<u64, EngError> {
        self.stepper.device_mut().shrink_part(part, cells)
    }

    fn shrink_resident_kv(&mut self, cells: usize, populated: usize) -> Result<u64, EngError> {
        self.stepper
            .device_mut()
            .shrink_resident_kv(cells, populated)
    }

    fn part_cells(part: &Self::Part) -> usize {
        D::part_cells(part)
    }

    fn part_fed(part: &Self::Part) -> usize {
        D::part_fed(part)
    }

    fn part_bytes_at(&self, cells: usize) -> u64 {
        self.stepper.device().part_bytes_at(cells)
    }

    fn part_category_backed_bytes(&self, part: &Self::Part) -> Option<(u64, u64, u64)> {
        D::part_category_backed_bytes(part)
    }

    fn part_category_occupied_bytes(
        &self,
        part: &Self::Part,
        materialized_rows: usize,
    ) -> Option<(u64, u64)> {
        D::part_category_occupied_bytes(part, materialized_rows)
    }

    fn resident_category_backed_bytes(&self) -> Option<(u64, u64, u64)> {
        self.stepper.device().resident_category_backed_bytes()
    }

    fn resident_category_occupied_bytes(&self, materialized_rows: usize) -> Option<(u64, u64)> {
        self.stepper
            .device()
            .resident_category_occupied_bytes(materialized_rows)
    }

    fn free_device_bytes(&self) -> Option<u64> {
        self.stepper.device().free_device_bytes()
    }

    fn total_device_bytes(&self) -> Option<u64> {
        self.stepper.device().total_device_bytes().or_else(|| {
            self.stepper
                .device()
                .device_memory_bounds()
                .map(|(t, _, _)| t)
        })
    }

    fn kv_backing_summary(&self) -> crate::family::mem::resource_ledger::PooledKvBackingSummary {
        self.stepper
            .device()
            .kv_backing_summary()
            .unwrap_or_else(|| {
                crate::family::pooled_sessions::linear_kv_backing_summary(|c| {
                    self.stepper.device().part_bytes_at(c)
                })
            })
    }

    fn for_each_resident_cow_block(&self, f: &mut dyn FnMut(u32)) {
        self.stepper.device().for_each_resident_cow_block(f);
    }

    fn for_each_part_cow_block(&self, part: &Self::Part, f: &mut dyn FnMut(u32)) {
        self.stepper.device().for_each_part_cow_block(part, f);
    }

    fn owned_kv_backing_summary(
        &self,
        active_blocks: &[u32],
        dormant_blocks: &[u32],
    ) -> crate::family::mem::resource_ledger::PooledKvBackingSummary {
        self.stepper
            .device()
            .kv_backing_summary()
            .map(|summary| match summary {
                crate::family::mem::resource_ledger::PooledKvBackingSummary::PagedCowPool {
                    ..
                } => self
                    .stepper
                    .device()
                    .owned_kv_backing_summary(active_blocks, dormant_blocks)
                    .unwrap_or(summary),
                other => other,
            })
            .unwrap_or_else(|| {
                crate::family::pooled_sessions::linear_kv_backing_summary(|c| {
                    self.stepper.device().part_bytes_at(c)
                })
            })
    }

    fn cow_pool_block_headroom(&self) -> Option<(usize, usize, usize)> {
        self.stepper.device().cow_pool_block_headroom()
    }

    fn vmm_kv_telemetry_input(
        &self,
        total_parts: usize,
        reclaimable_parts: usize,
        logical_parts_ceiling: usize,
    ) -> Option<crate::family::mem::resource_ledger::PooledKvVmmTelemetryInput> {
        self.stepper.device().vmm_kv_telemetry_input(
            total_parts,
            reclaimable_parts,
            logical_parts_ceiling,
        )
    }

    fn contract_vmm_backing(
        &mut self,
        target_tokens: usize,
        live_parts: &mut [&mut Self::Part],
    ) -> Result<u64, EngError> {
        self.stepper
            .device_mut()
            .contract_vmm_backing(target_tokens, live_parts)
    }

    fn resident_fed(&self) -> Option<usize> {
        Some(self.stepper.fed())
    }

    fn adopt_initial_ledger(
        &self,
        ledger: &Arc<crate::family::mem::resource_ledger::ResourceLedger>,
    ) {
        self.stepper.device().adopt_initial_ledger(ledger);
    }

    fn sync_for_reclaim(&mut self) -> Result<(), EngError> {
        self.stepper.device_mut().sync_for_reclaim()
    }

    fn eos_ids(&self) -> Arc<[u32]> {
        Arc::clone(&self.eos)
    }

    fn sampler_vocab(&self) -> usize {
        self.sampler_vocab
    }

    fn embedding_rows(&self) -> usize {
        self.stepper.device().vocab_rows()
    }

    fn batched(&self) -> bool {
        self.stepper.device().batched()
    }

    fn parts_can_batch_together(&self, parts: &[&Self::Part], includes_active: bool) -> bool {
        self.stepper
            .device()
            .parts_can_batch_together(parts, includes_active)
    }

    fn direct_window_rows(&self) -> usize {
        self.stepper.device().direct_window_rows()
    }

    fn step_parts_drawn(
        &mut self,
        parts: &mut [&mut Self::Part],
        tokens: &[u32],
        samplers: &[&Sampler],
    ) -> Result<Vec<u32>, EngError> {
        let vocab = self.sampler_vocab;
        self.stepper
            .device_mut()
            .step_parts_drawn(parts, tokens, samplers, vocab)
    }

    fn prefix_store_match_len(&self, prompt: &[u32]) -> usize {
        let path = self.stepper.device().prefix_path();
        self.prefix
            .longest_candidate_len(prompt, &path)
            .unwrap_or(0)
    }

    fn disk_match_len(&self, prompt: &[u32]) -> usize {
        self.disk
            .as_ref()
            .map_or(0, |d| d.longest_disk_candidate_len(prompt))
    }

    fn session_parking_armed(&self) -> bool {
        self.park
            .as_ref()
            .is_some_and(SessionParkStore::session_parking_armed)
    }

    fn semantic_anchors_armed(&self) -> bool {
        self.park
            .as_ref()
            .is_some_and(SessionParkStore::semantic_anchors_armed)
    }

    fn supports_exact_length_anchor_swap(&self) -> bool {
        if !PartHost::semantic_anchors_armed(self) {
            return false;
        }
        let dev = self.stepper.device();
        dev.step_state().is_some() && dev.shortlist_io().is_some()
    }

    fn pressure_demote_armed(&self) -> bool {
        self.park
            .as_ref()
            .is_some_and(SessionParkStore::pressure_demote_armed)
    }

    fn peek_semantic_anchor_len(&self, prompt: &[u32], limit: usize) -> usize {
        self.park
            .as_ref()
            .map_or(0, |p| p.longest_match_len(prompt, limit))
    }

    fn peek_semantic_anchor_len_exact(&self, prompt: &[u32], limit: usize) -> usize {
        self.park
            .as_ref()
            .map_or(0, |p| p.longest_match_len_exact(prompt, limit))
    }

    fn save_semantic_anchor(
        &mut self,
        _st: &DecodeSession,
        key: &[u32],
        kind: AnchorKind,
        cancel: &AtomicBool,
    ) -> Result<bool, EngError> {
        self.require_healthy(
            D::OPERATION,
            "cannot save semantic anchor on failed pooled session",
        )?;
        let Some(park) = self.park.as_mut() else {
            return Ok(false);
        };
        if self.stepper.fed() + 1 != key.len() {
            let _ = park.telemetry_arc().take_save_hint();
            return Ok(false);
        }
        let (has_step_state, saved) = {
            let dev = self.stepper.device();
            match (dev.step_state(), dev.shortlist_io()) {
                (Some((state, stream)), Some(io)) => (
                    true,
                    park.save_loop_step_anchor(io.ctx, stream, state, key, kind, cancel)?,
                ),
                _ => (false, false),
            }
        };
        if has_step_state {
            return Ok(saved);
        }
        let saved = self
            .stepper
            .device_mut()
            .save_mixed_semantic_anchor(park, key, kind, cancel)?;
        if !saved {
            let _ = park.telemetry_arc().take_save_hint();
        }
        Ok(saved)
    }

    fn restore_semantic_anchor(
        &mut self,
        st: &mut DecodeSession,
        prompt: &[u32],
        limit: usize,
    ) -> Result<usize, EngError> {
        self.restore_semantic_anchor_inner(st, prompt, limit, false)
    }

    fn restore_semantic_anchor_exact(
        &mut self,
        st: &mut DecodeSession,
        prompt: &[u32],
        limit: usize,
    ) -> Result<usize, EngError> {
        self.restore_semantic_anchor_inner(st, prompt, limit, true)
    }

    fn session_park_telemetry(&self) -> Option<&Arc<SessionParkTelemetry>> {
        self.park.as_ref().map(SessionParkStore::telemetry_arc)
    }

    fn begin_part_h2d_restore(
        &mut self,
        part: &mut Self::Part,
        st: &mut DecodeSession,
        prompt: &[u32],
        part_id: u64,
    ) -> Result<Option<usize>, EngError> {
        if !crate::family::executor::async_disk_promote_enabled()
            || !self.has_prefix()
            || self.active_h2d.is_some()
        {
            return Ok(None);
        }
        if !self.stepper.device().ensure_async_h2d_ready()? {
            return Ok(None);
        }
        self.prefix.set_shadow_enabled(shadow_block_lcp_enabled());
        let path = self.stepper.device().prefix_path();
        let mut slot = std::mem::take(&mut self.prefix);
        let mut started: Option<AsyncSnapshotImport> = None;
        let covered = st.restore_prefix(&mut slot, prompt, path, |saved| {
            let imp = self.stepper.device().begin_part_h2d_restore(part, saved)?;
            started = Some(imp);
            Ok(())
        });
        self.prefix = slot;
        let covered = covered?;
        self.prefix_lookup = prefix_lookup(&self.prefix, prompt, covered);
        if self.disk.is_some() {
            self.prefix_tier = self.restore_tier_of(covered, None);
        }
        self.h2d_aborted_owner = None;
        if covered > 0
            && let Some(imp) = started
        {
            self.active_h2d = Some((part_id, imp));
            Ok(Some(covered))
        } else {
            Ok(None)
        }
    }

    fn step_part_h2d_restore(
        &mut self,
        part: &mut Self::Part,
        max_chunks: usize,
        blocking: bool,
    ) -> Result<bool, EngError> {
        let Some((owner, mut imp)) = self.active_h2d.take() else {
            return Ok(true);
        };
        let done = self
            .stepper
            .device()
            .step_part_h2d_restore(part, &mut imp, max_chunks, blocking)?;
        if !done {
            self.active_h2d = Some((owner, imp));
        }
        Ok(done)
    }

    fn abort_part_h2d_restore(
        &mut self,
        part: &mut Self::Part,
        st: &mut DecodeSession,
        part_id: u64,
    ) {
        self.abort_active_h2d_import(part_id, part);
        *st = DecodeSession::default();
    }

    fn active_h2d_owner(&self) -> Option<u64> {
        self.active_h2d.as_ref().map(|(owner, _)| *owner)
    }

    fn abort_active_h2d_import(&mut self, part_id: u64, part: &mut Self::Part) {
        if self
            .active_h2d
            .as_ref()
            .is_some_and(|(owner, _)| *owner == part_id)
            && let Some((_, mut imp)) = self.active_h2d.take()
        {
            self.stepper.device().abort_part_h2d_restore(part, &mut imp);
            self.h2d_aborted_owner = Some(part_id);
        }
    }

    fn h2d_aborted_owner(&self) -> Option<u64> {
        self.h2d_aborted_owner
    }

    fn clear_h2d_aborted_owner(&mut self) {
        self.h2d_aborted_owner = None;
    }

    fn resource_ledger_arc(
        &self,
    ) -> Option<Arc<crate::family::mem::resource_ledger::ResourceLedger>> {
        Some(Arc::clone(&self.ledger))
    }

    fn ledger_owner_id(&self) -> Option<crate::family::mem::resource_ledger::ResourceOwnerId> {
        Some(self.stepper.ledger_owner_id())
    }

    fn bind_resource_ledger(
        &mut self,
        ledger: &Arc<crate::family::mem::resource_ledger::ResourceLedger>,
    ) {
        self.ledger = Arc::clone(ledger);
        self.stepper.bind_resource_ledger(ledger);
        if let Some(disk) = self.disk.as_mut() {
            disk.attach_resource_ledger(ledger);
        }
        if let Some(park) = self.park.as_ref() {
            park.telemetry_arc()
                .attach_resource_ledger(Arc::clone(ledger));
        }
    }

    fn shared_disk_budget(&mut self) -> Option<Arc<crate::family::kv_disk::SharedDiskBudget>> {
        self.disk
            .as_mut()
            .map(HostStoreDisk::ensure_shared_budget)
            .or_else(|| self.park.as_ref().and_then(|p| p.shared_disk_budget()))
    }
}

pub(crate) type BuiltPooledStep<D> = (
    PooledSessions<PooledStepHost<D>>,
    PooledSession<<D as PooledDeviceStep>::Part>,
);

/// Builds a shared [`PooledSessions`] executor over a GGUF-backed [`PooledDeviceStep`],
/// optionally attaching the shared `step-state-v2` NVMe disk tier (`HostStoreDisk`) with the exact
/// same load identity as [`super::stepper::serial_reuse_gguf_disk`].
#[allow(clippy::too_many_arguments)]
pub(crate) fn pooled_reuse_gguf_disk<D: PooledDeviceStep>(
    device: D,
    eos: Vec<u32>,
    vocab: usize,
    chunk: usize,
    max_seqs: usize,
    allow_single: bool,
    family_dir: &'static str,
    adapter: &'static str,
    kv_cache: Option<&KvCacheSettings>,
    prefix_reuse: bool,
    gguf_path: &Path,
    header: &GgufHeader,
    text_identity: &TokenizerIdentity,
    position_encoding: &PositionEncoding,
    numeric_path: String,
) -> Result<BuiltPooledStep<D>, EngError> {
    let shape = device.snapshot_shape();
    let prefix_limits = if prefix_reuse {
        POOLED_PREFIX_LIMITS
    } else {
        StoreLimits {
            roots: 0,
            entries: 0,
        }
    };
    let slots = prefix_limits.roots + prefix_limits.entries;
    let planned_kv = if prefix_reuse {
        crate::family::kv_disk::plan_tier_explicit(kv_cache, family_dir, D::OPERATION)?
    } else {
        None
    };
    let (park, shared_disk) = device.open_session_park(
        planned_kv.as_ref().map(|(r, _)| r),
        header,
        text_identity,
        position_encoding,
    )?;
    let mut disk = if let Some((ref resolved, origin)) = planned_kv {
        let effective_resolved = shared_disk.as_ref().map_or(resolved, |(adj, _)| adj);
        crate::family::step::state_disk::open_gguf_host_store_disk_resolved(
            D::OPERATION,
            adapter,
            effective_resolved,
            origin,
            gguf_path,
            header,
            text_identity,
            &shape,
            position_encoding,
            numeric_path,
            slots,
        )?
    } else {
        None
    };
    if let (Some(disk_tier), Some((_, budget))) = (disk.as_mut(), shared_disk) {
        disk_tier.attach_shared_budget(budget);
    }
    finish_pooled_step_host(
        device,
        eos,
        vocab,
        chunk,
        max_seqs,
        allow_single,
        shape,
        prefix_limits,
        disk,
        park,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn finish_pooled_step_host<D: PooledDeviceStep>(
    device: D,
    eos: Vec<u32>,
    vocab: usize,
    chunk: usize,
    max_seqs: usize,
    allow_single: bool,
    shape: SnapshotShape,
    prefix_limits: StoreLimits,
    disk: Option<HostStoreDisk>,
    park: Option<SessionParkStore>,
) -> Result<BuiltPooledStep<D>, EngError> {
    finish_pooled_step_host_inner(
        device,
        eos,
        vocab,
        chunk,
        max_seqs,
        allow_single,
        shape,
        prefix_limits,
        disk,
        park,
        None,
    )
}

/// Like [`finish_pooled_step_host`], explicitly binding this [`PooledStepHost`] onto an existing
/// shared [`ResourceLedger`].
#[allow(clippy::too_many_arguments)]
#[cfg_attr(
    not(test),
    allow(
        dead_code,
        reason = "explicit ledger injection API for coordinators and multi-stepper tests"
    )
)]
pub(crate) fn finish_pooled_step_host_with_ledger<D: PooledDeviceStep>(
    device: D,
    eos: Vec<u32>,
    vocab: usize,
    chunk: usize,
    max_seqs: usize,
    allow_single: bool,
    shape: SnapshotShape,
    prefix_limits: StoreLimits,
    disk: Option<HostStoreDisk>,
    park: Option<SessionParkStore>,
    ledger: Arc<crate::family::mem::resource_ledger::ResourceLedger>,
) -> Result<BuiltPooledStep<D>, EngError> {
    finish_pooled_step_host_inner(
        device,
        eos,
        vocab,
        chunk,
        max_seqs,
        allow_single,
        shape,
        prefix_limits,
        disk,
        park,
        Some(ledger),
    )
}

#[allow(clippy::too_many_arguments)]
fn finish_pooled_step_host_inner<D: PooledDeviceStep>(
    device: D,
    eos: Vec<u32>,
    vocab: usize,
    chunk: usize,
    max_seqs: usize,
    allow_single: bool,
    shape: SnapshotShape,
    prefix_limits: StoreLimits,
    mut disk: Option<HostStoreDisk>,
    mut park: Option<SessionParkStore>,
    ledger_override: Option<Arc<crate::family::mem::resource_ledger::ResourceLedger>>,
) -> Result<BuiltPooledStep<D>, EngError> {
    let progressive_kv = device.open_progressive_kv_from_env()?;
    let effective_seqs = device
        .funded_sessions()
        .map_or(max_seqs, |funded| max_seqs.min(funded.max(1)));
    let coalesce_qualified = device.coalesce_qualified_default()
        || match (device.shortlist_io(), device.has_hot_resident_state()) {
            (Some(io), true) => crate::family::session_park::eval_cuda_scoped_auto_coalesce(
                io.ctx,
                &shape,
                effective_seqs > 1,
                true,
            ),
            _ => false,
        };
    if let Some(ref coord) = progressive_kv {
        eprintln!(
            "{}: step_progressive_kv armed (activation={}, initial_physical={}, logical_max={}, kv_bytes={}, expert_budget={}, coalesce_qualified={})",
            D::LABEL,
            crate::family::step::progressive_kv::StepProgressiveKvEnv::activation_label_from_env(),
            coord.physical_tokens(),
            coord.logical_max_tokens(),
            coord.current_kv_bytes(),
            coord.current_expert_budget_bytes(),
            coalesce_qualified,
        );
    }
    let mut stepper = DeviceStepper::over_with_ledger_opt(device, ledger_override)?;
    let ledger = stepper.resource_ledger_arc().unwrap_or_else(|| {
        Arc::new(crate::family::mem::resource_ledger::ResourceLedger::from_current_host(0, 0, 0))
    });
    stepper.bind_resource_ledger(&ledger);
    if let (Some(disk_ref), Some(budget)) = (
        disk.as_mut(),
        park.as_ref().and_then(SessionParkStore::shared_disk_budget),
    ) && !disk_ref.has_shared_budget()
    {
        disk_ref.attach_shared_budget(budget);
    }
    let shared_cost = SharedResourceCost::shared(SharedResourceCost::default_hardware_class());
    stepper.device().attach_shared_cost(&shared_cost);
    if let Some(disk_ref) = disk.as_mut() {
        disk_ref.attach_resource_ledger(&ledger);
        disk_ref.attach_shared_cost(Arc::clone(&shared_cost));
    }
    if let Some(park_ref) = park.as_mut() {
        park_ref
            .telemetry_arc()
            .attach_resource_ledger(Arc::clone(&ledger));
        park_ref.attach_shared_cost(Arc::clone(&shared_cost));
    }
    let mut host = PooledStepHost {
        stepper,
        eos: Arc::from(eos),
        sampler_vocab: vocab,
        prefill_piece: chunk,
        prefix: PrefixStore::with_limits(prefix_limits).with_recent_longer_protection(),
        prefix_lookup: PrefixReport::default(),
        shape,
        disk,
        park,
        prefix_tier: PrefixTier::default(),
        active_h2d: None,
        h2d_aborted_owner: None,
        progressive_kv,
        coalesce_qualified,
        ledger,
        shared_cost,
    };
    if host.disk.is_some() {
        host.log_host_budget();
    }
    PooledSessions::new(host, DecodeSession::default(), max_seqs, allow_single)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pooled_step_host_drives_residency_transition_target_and_rolls_back() {
        use std::{cell::RefCell, rc::Rc};

        use crate::family::mem::phase_residency::{
            DEFAULT_DECODE_CACHE_FRACTION, PhaseResidencyConfig, ResidencyGeometry, ResidencyMode,
            WorkloadTurn,
        };
        use crate::family::step::progressive_kv::{PhaseResidencySpec, StepProgressiveKvEnv};

        #[derive(Default)]
        struct TransitionState {
            free_bytes: u64,
            total_bytes: u64,
            workspace_bytes: u64,
            ceiling: usize,
            syncs: usize,
            ops: Vec<String>,
            fail_promote: bool,
            promoted_layers: Vec<u32>,
            refill_partial_err: Option<EngError>,
        }

        struct MockPart {
            cells: usize,
            fed: usize,
            failed: bool,
        }

        struct MockTransitionDevice {
            st: Rc<RefCell<TransitionState>>,
        }

        impl DeviceStep for MockTransitionDevice {
            const OPERATION: &'static str = "mock_transition_step";
            fn feed_rows(&mut self, _tokens: &[u32], _pos: usize) -> Result<(), EngError> {
                Ok(())
            }
            fn takes_tokens(&self) -> bool {
                true
            }
            fn decode_token(
                &mut self,
                _token: u32,
                _pos: usize,
                _vocab: usize,
            ) -> Result<u32, EngError> {
                Ok(0)
            }
            fn reset(&mut self) -> Result<(), EngError> {
                Ok(())
            }
            fn reset_running(&mut self) -> Result<(), EngError> {
                Ok(())
            }
            fn kept_bytes(&self) -> u64 {
                0
            }
            fn keep(&self, _rows: usize) -> Result<Kept, EngError> {
                Ok(Kept {
                    rows: 0,
                    parts: Vec::new(),
                })
            }
            fn put_back(&mut self, _kept: &Kept) -> Result<(), EngError> {
                Ok(())
            }
        }

        impl PooledDeviceStep for MockTransitionDevice {
            type Part = MockPart;
            type PrefixPath = ();
            const LABEL: &'static str = "mock_transition";

            fn prefix_path(&self) {}
            fn context_cells(&self) -> usize {
                16_384
            }
            fn ceiling_cells(&self) -> usize {
                self.st.borrow().ceiling
            }
            fn trained_ceiling_cells(&self) -> usize {
                65_536
            }
            fn vocab_rows(&self) -> usize {
                32
            }
            fn new_part(&mut self, cells: usize) -> Result<Self::Part, EngError> {
                Ok(MockPart {
                    cells,
                    fed: 0,
                    failed: false,
                })
            }
            fn swap_part(&mut self, _part: &mut Self::Part) {}
            fn grow_part(&mut self, part: &mut Self::Part, cells: usize) -> Result<(), EngError> {
                part.cells = cells;
                Ok(())
            }
            fn part_cells(part: &Self::Part) -> usize {
                part.cells
            }
            fn part_fed(part: &Self::Part) -> usize {
                part.fed
            }
            fn part_cursor_mut(part: &mut Self::Part) -> (&mut usize, &mut bool) {
                (&mut part.fed, &mut part.failed)
            }
            fn part_bytes_at(&self, cells: usize) -> u64 {
                (cells as u64) * 4096
            }
            fn free_device_bytes(&self) -> Option<u64> {
                Some(self.st.borrow().free_bytes)
            }
            fn total_device_bytes(&self) -> Option<u64> {
                Some(self.st.borrow().total_bytes)
            }
            fn expert_residency_vram(&self) -> (u64, u64, usize) {
                let s = self.st.borrow();
                let full = s.promoted_layers.len();
                ((full as u64 + 1) * (128 << 20), 128 << 20, full)
            }
            fn release_transient_workspace(&mut self) -> u64 {
                let mut s = self.st.borrow_mut();
                let w = s.workspace_bytes;
                s.workspace_bytes = 0;
                if w > 0 {
                    s.ops.push(format!("workspace:{w}"));
                    s.free_bytes = s.free_bytes.saturating_add(w);
                }
                w
            }
            fn set_progressive_kv_ceiling(&mut self, target_tokens: usize) -> Result<(), EngError> {
                let mut s = self.st.borrow_mut();
                let op = if target_tokens < s.ceiling {
                    format!("kv_contract:{target_tokens}")
                } else {
                    format!("kv_grow:{target_tokens}")
                };
                s.ceiling = target_tokens;
                s.ops.push(op);
                Ok(())
            }
            fn run_expert_residency_op(
                &mut self,
                op: ExpertResidencyOp<'_>,
            ) -> Result<ExpertResidencyOpResult, (Vec<u32>, EngError)> {
                let mut s = self.st.borrow_mut();
                match op {
                    ExpertResidencyOp::EvictWholeLayers { deficit_bytes } => {
                        s.ops.push(format!("evict_whole:{deficit_bytes}"));
                        s.free_bytes = s.free_bytes.saturating_add(deficit_bytes);
                        let evicted = s.promoted_layers.pop().into_iter().collect();
                        Ok(ExpertResidencyOpResult {
                            layers: evicted,
                            ..ExpertResidencyOpResult::default()
                        })
                    }
                    ExpertResidencyOp::PromoteWholeLayers(limit) => {
                        let headroom_bytes = limit.headroom_bytes;
                        assert!(limit.max_growth_bytes >= 256 << 20);
                        s.ops.push(format!("promote_whole:{headroom_bytes}"));
                        if s.fail_promote {
                            return Err((
                                vec![2],
                                EngError::MemoryPlan("synthetic promotion oom".into()),
                            ));
                        }
                        s.promoted_layers = vec![1, 2];
                        Ok(ExpertResidencyOpResult {
                            bytes: 256 << 20,
                            promotion: WholeLayerPromotionOutcome {
                                promoted_layers: vec![1, 2],
                                bytes_migrated: 256 << 20,
                                min_free_bytes: headroom_bytes,
                                pinned_dma: true,
                            },
                            ..ExpertResidencyOpResult::default()
                        })
                    }
                    ExpertResidencyOp::EvictSpecificLayers { layers } => {
                        s.ops.push(format!("evict_specific:{layers:?}"));
                        s.promoted_layers.retain(|l| !layers.contains(l));
                        Ok(ExpertResidencyOpResult {
                            bytes: (layers.len() as u64) * (128 << 20),
                            ..ExpertResidencyOpResult::default()
                        })
                    }
                    ExpertResidencyOp::RefillCache { slack_bytes } => {
                        s.ops.push(format!("refill:{slack_bytes}"));
                        let partial_err = s.refill_partial_err.take();
                        Ok(ExpertResidencyOpResult {
                            bytes: 16 << 20,
                            restored_slots: 2,
                            partial_err,
                            ..ExpertResidencyOpResult::default()
                        })
                    }
                    ExpertResidencyOp::ReclaimDemand { .. }
                    | ExpertResidencyOp::RestoreSlack { .. } => {
                        Ok(ExpertResidencyOpResult::default())
                    }
                }
            }
            fn sync_for_reclaim(&mut self) -> Result<(), EngError> {
                let mut s = self.st.borrow_mut();
                s.syncs += 1;
                s.ops.push("sync".into());
                Ok(())
            }
            fn snapshot_shape(&self) -> SnapshotShape {
                SnapshotShape::for_test(None, None, vec![true], 2, 64, false)
            }
            fn snapshot_bytes(&self, _fed: usize) -> Result<usize, EngError> {
                Ok(0)
            }
        }

        let st = Rc::new(RefCell::new(TransitionState {
            free_bytes: 256 << 20,
            total_bytes: 24 << 30,
            workspace_bytes: 64 << 20,
            ceiling: 16_384,
            syncs: 0,
            ops: Vec::new(),
            fail_promote: false,
            promoted_layers: Vec::new(),
            refill_partial_err: None,
        }));
        let dev = MockTransitionDevice { st: Rc::clone(&st) };
        let env = StepProgressiveKvEnv {
            override_enabled: Some(true),
            phase_override_enabled: Some(true),
            initial_physical_tokens: 16_384,
            block_tokens: 128,
            growth_headroom_tokens: 512,
            growth_step_tokens: None,
            cache_fraction: DEFAULT_DECODE_CACHE_FRACTION,
            phase_residency: PhaseResidencyConfig {
                enabled: true,
                min_dwell_turns: 1,
                ..PhaseResidencyConfig::default()
            },
        };
        let cfg = env
            .build_kv_config(65_536, 64 << 20, 10_880, 3 << 30)
            .expect("kv config");
        let geom =
            ResidencyGeometry::new(vec![192 << 20; 24], vec![1; 24], 32, 3 << 30).expect("geom");
        let coord = StepProgressiveKvCoordinator::new(
            cfg,
            geom,
            env.cache_fraction,
            Some(PhaseResidencySpec {
                config: env.phase_residency,
                ..PhaseResidencySpec::default()
            }),
        )
        .expect("coord");

        let mut host = PooledStepHost {
            stepper: DeviceStepper::over(dev).unwrap(),
            eos: Arc::from([1u32]),
            sampler_vocab: 32,
            prefill_piece: 512,
            prefix: PrefixStore::with_limits(POOLED_PREFIX_LIMITS),
            prefix_lookup: PrefixReport::default(),
            shape: SnapshotShape::for_test(None, None, vec![true], 2, 64, false),
            disk: None,
            park: None,
            prefix_tier: PrefixTier::default(),
            active_h2d: None,
            h2d_aborted_owner: None,
            progressive_kv: Some(coord),
            coalesce_qualified: false,
            ledger: crate::family::mem::resource_ledger::ResourceLedger::host_arc(),
            shared_cost: SharedResourceCost::shared(SharedResourceCost::default_hardware_class()),
        };

        // 1. Transactional prefill promotion via ResidencyTransitionTarget.
        let prefill_turn = WorkloadTurn {
            fresh_prefill_tokens: 8_192,
            decode_tokens: 0,
            cold_storage: false,
        };
        let dec = host
            .progressive_kv_mut()
            .expect("coord")
            .step_turn(prefill_turn, 2 << 30)
            .expect("prefill decision");
        host.apply_phase_residency_mode(&dec)
            .expect("prefill promotion");
        assert_eq!(
            host.progressive_kv()
                .expect("coord")
                .current_residency_mode(),
            Some(ResidencyMode::PrefillWholeLayer)
        );
        assert!(
            st.borrow()
                .ops
                .iter()
                .any(|op| op.starts_with("promote_whole:"))
        );

        // 2. Transactional decode demotion targets the promoted layers cleanly.
        let decode_turn = WorkloadTurn {
            fresh_prefill_tokens: 0,
            decode_tokens: 4_096,
            cold_storage: false,
        };
        let dec = host
            .progressive_kv_mut()
            .expect("coord")
            .step_turn(decode_turn, 2 << 30)
            .expect("decode decision");
        host.apply_phase_residency_mode(&dec)
            .expect("decode demotion");
        assert_eq!(
            host.progressive_kv()
                .expect("coord")
                .current_residency_mode(),
            Some(ResidencyMode::DecodeAdaptiveCache)
        );
        assert!(
            st.borrow()
                .ops
                .iter()
                .any(|op| op == "evict_specific:[1, 2]")
        );

        // 3. Partial promotion failure triggers evict_specific([2]) rollback and restores mode.
        st.borrow_mut().ops.clear();
        st.borrow_mut().fail_promote = true;
        let dec_fail = host
            .progressive_kv_mut()
            .expect("coord")
            .step_turn(prefill_turn, 2 << 30)
            .expect("prefill fail decision");
        let err = host
            .apply_phase_residency_mode(&dec_fail)
            .expect_err("failed promotion must propagate error");
        assert!(format!("{err:?}").contains("synthetic promotion oom"));
        assert_eq!(
            host.progressive_kv()
                .expect("coord")
                .current_residency_mode(),
            Some(ResidencyMode::DecodeAdaptiveCache),
            "controller mode must roll back when GPU promotion fails"
        );
        assert!(st.borrow().ops.iter().any(|op| op == "evict_specific:[2]"));

        // 4a. Lazy logical KV ceiling growth with free VRAM >= runtime floor performs zero
        //     physical allocation, zero phantom expert eviction, and zero immediate refill thrash.
        st.borrow_mut().ops.clear();
        st.borrow_mut().free_bytes = crate::family::mem::DEVICE
            .runtime_overhead_floor
            .saturating_add(128 << 20);
        let growth_clean = host
            .progressive_kv_mut()
            .expect("coord")
            .reserve_turn(1, 0, 20_000)
            .expect("reserve clean")
            .expect("growth step 32K");
        host.apply_progressive_kv_growth(&growth_clean)
            .expect("lazy kv growth under headroom");
        {
            let ops = &st.borrow().ops;
            assert!(
                !ops.iter().any(|op| op.starts_with("evict_whole:")),
                "lazy ceiling growth above runtime floor must not trigger phantom expert eviction: {ops:?}"
            );
            assert!(
                !ops.iter().any(|op| op.starts_with("refill:")),
                "lazy ceiling growth must not trigger immediate cache refill thrash: {ops:?}"
            );
            assert!(ops.iter().any(|op| op == "kv_grow:32768"));
        }
        assert_eq!(st.borrow().ceiling, 32_768);

        // 4b. When live free VRAM is already below runtime floor, progressive KV growth contracts
        //     experts before KV ceiling expands and does NOT immediately refill evicted experts.
        st.borrow_mut().ops.clear();
        st.borrow_mut().free_bytes = 64 << 20;
        let growth = host
            .progressive_kv_mut()
            .expect("coord")
            .reserve_turn(2, 0, 20_000)
            .expect("reserve low vram")
            .expect("growth step 64K");
        host.apply_progressive_kv_growth(&growth)
            .expect("kv growth");
        {
            let ops = &st.borrow().ops;
            let evict_idx = ops
                .iter()
                .position(|op| op.starts_with("evict_whole:"))
                .expect("evict_whole must precede kv_grow under low free VRAM");
            let grow_idx = ops
                .iter()
                .position(|op| op == "kv_grow:65536")
                .expect("kv_grow must commit 65536");
            assert!(evict_idx < grow_idx);
            assert!(
                !ops.iter().any(|op| op.starts_with("refill:")),
                "lazy pooled ceiling growth must not immediately refill evicted experts before session KV allocation: {ops:?}"
            );
        }
        assert_eq!(st.borrow().ceiling, 65_536);

        // 5. Best-effort partial restoration stops cleanly on `EngError::MemoryPlan` without
        //    aborting the request, while preserving propagation of corruption (`Checkpoint`),
        //    backend (`Backend`), and resource-ownership (`BadRequest`) errors.
        st.borrow_mut().free_bytes = 2 << 30;
        {
            let mut target = PooledStepTransitionTarget {
                dev: host.stepper.device_mut(),
                runtime_floor: crate::family::mem::DEVICE.runtime_overhead_floor,
                expert_budget_bytes: 0,
                kv_context: 65_536,
                initial_kv_context: 16_384,
                kv_bytes: 0,
                planned_growth: None,
                pending_kv_step: None,
            };
            let before = st.borrow().ops.len();
            assert_eq!(target.refill_disposable_cache().unwrap(), (0, 0));
            assert_eq!(st.borrow().ops.len(), before);
            target.expert_budget_bytes = target.resident_expert_bytes() + (16 << 20);
            st.borrow_mut().refill_partial_err =
                Some(EngError::MemoryPlan("vram floor reached on layer 9".into()));
            let (bytes, slots) = target
                .refill_disposable_cache()
                .expect("best-effort MemoryPlan stop must not fail request");
            assert_eq!((bytes, slots), (16 << 20, 2));
            assert_eq!(st.borrow().ops[before], format!("refill:{}", 16 << 20));

            st.borrow_mut().refill_partial_err = Some(EngError::Backend {
                operation: "expert_restore",
                message: "stranded device bank".into(),
            });
            assert!(matches!(
                target.refill_disposable_cache(),
                Err(EngError::Backend { .. })
            ));

            st.borrow_mut().refill_partial_err =
                Some(EngError::Checkpoint("corrupt expert shard digest".into()));
            assert!(matches!(
                target.refill_disposable_cache(),
                Err(EngError::Checkpoint(_))
            ));

            st.borrow_mut().refill_partial_err =
                Some(EngError::BadRequest("ownership mismatch".into()));
            assert!(matches!(
                target.refill_disposable_cache(),
                Err(EngError::BadRequest(_))
            ));
        }
    }

    #[test]
    fn multi_stepper_pooled_hosts_share_ledger_isolate_overlays_and_serialize_reserves() {
        use crate::family::mem::resource_ledger::{
            PhysicalMemoryDomain, ResourceCategory, ResourceLedger,
        };
        use crate::family::step::pooled_host::finish_pooled_step_host_with_ledger;
        const GIB: u64 = 1 << 30;
        const MIB: u64 = 1 << 20;

        struct MultiPoolPart {
            cells: usize,
            fed: usize,
            failed: bool,
        }

        struct MultiPoolMock {
            init_cells: usize,
            ceil_cells: usize,
            fixed_bytes: u64,
            bpc: u64,
        }
        impl DeviceStep for MultiPoolMock {
            const OPERATION: &'static str = "multi_pool_mock";
            fn feed_rows(&mut self, _tokens: &[u32], _pos: usize) -> Result<(), EngError> {
                Ok(())
            }
            fn takes_tokens(&self) -> bool {
                false
            }
            fn decode_token(
                &mut self,
                _token: u32,
                _pos: usize,
                _sampler_vocab: usize,
            ) -> Result<u32, EngError> {
                Ok(0)
            }
            fn reset(&mut self) -> Result<(), EngError> {
                Ok(())
            }
            fn reset_running(&mut self) -> Result<(), EngError> {
                Ok(())
            }
            fn kept_bytes(&self) -> u64 {
                0
            }
            fn keep(&self, rows: usize) -> Result<Kept, EngError> {
                Ok(Kept {
                    rows,
                    parts: Vec::new(),
                })
            }
            fn put_back(&mut self, _kept: &Kept) -> Result<(), EngError> {
                Ok(())
            }
        }
        impl PooledDeviceStep for MultiPoolMock {
            type Part = MultiPoolPart;
            type PrefixPath = u64;
            const LABEL: &'static str = "multi_mock";
            fn prefix_path(&self) -> u64 {
                1
            }
            fn context_cells(&self) -> usize {
                self.init_cells
            }
            fn ceiling_cells(&self) -> usize {
                self.ceil_cells
            }
            fn vocab_rows(&self) -> usize {
                16
            }
            fn new_part(&mut self, cells: usize) -> Result<MultiPoolPart, EngError> {
                Ok(MultiPoolPart {
                    cells,
                    fed: 0,
                    failed: false,
                })
            }
            fn swap_part(&mut self, _part: &mut MultiPoolPart) {}
            fn grow_part(
                &mut self,
                part: &mut MultiPoolPart,
                cells: usize,
            ) -> Result<(), EngError> {
                part.cells = cells;
                Ok(())
            }
            fn part_cells(part: &MultiPoolPart) -> usize {
                part.cells
            }
            fn part_fed(part: &MultiPoolPart) -> usize {
                part.fed
            }
            fn part_cursor_mut(part: &mut MultiPoolPart) -> (&mut usize, &mut bool) {
                (&mut part.fed, &mut part.failed)
            }
            fn part_bytes_at(&self, cells: usize) -> u64 {
                self.fixed_bytes
                    .saturating_add((cells as u64).saturating_mul(self.bpc))
            }
            fn free_device_bytes(&self) -> Option<u64> {
                Some(8 * GIB)
            }
            fn snapshot_shape(&self) -> SnapshotShape {
                SnapshotShape::for_test(None, None, vec![true], 2, 64, false)
            }
            fn snapshot_bytes(&self, _fed: usize) -> Result<usize, EngError> {
                Ok(64)
            }
            fn sync_for_reclaim(&mut self) -> Result<(), EngError> {
                Ok(())
            }
        }

        let shared = Arc::new(ResourceLedger::discrete(10 * GIB, 16 * GIB));
        let no_prefix = StoreLimits {
            roots: 0,
            entries: 0,
        };
        let (exec1, s1) = finish_pooled_step_host_with_ledger(
            MultiPoolMock {
                init_cells: 64,
                ceil_cells: 128,
                fixed_bytes: 0,
                bpc: MIB,
            },
            vec![1],
            16,
            16,
            1,
            true,
            SnapshotShape::for_test(None, None, vec![true], 2, 64, false),
            no_prefix,
            None,
            None,
            Arc::clone(&shared),
        )
        .expect("pooled host 1");
        let (exec2, s2) = finish_pooled_step_host_with_ledger(
            MultiPoolMock {
                init_cells: 128,
                ceil_cells: 256,
                fixed_bytes: 0,
                bpc: MIB,
            },
            vec![1],
            16,
            16,
            1,
            true,
            SnapshotShape::for_test(None, None, vec![true], 2, 64, false),
            no_prefix,
            None,
            None,
            Arc::clone(&shared),
        )
        .expect("pooled host 2");

        assert_ne!(
            exec1.step_ref().ledger_owner_id(),
            exec2.step_ref().ledger_owner_id()
        );
        let kv_before = shared
            .snapshot()
            .category(
                PhysicalMemoryDomain::DiscreteDevice,
                ResourceCategory::GlobalKv,
            )
            .backed_bytes;
        // Host 1 (single=false): 64 MiB step + 128 MiB idle = 192 MiB;
        // Host 2 (single=false): 128 MiB step + 256 MiB idle = 384 MiB.
        assert_eq!(kv_before, (64 + 128 + 128 + 256) * MIB);

        // Concurrent reservation race against shared ledger permits only one 6 GiB reserve.
        let ow1 = exec1.step_ref().ledger_owner_id().unwrap();
        let ow2 = exec2.step_ref().ledger_owner_id().unwrap();
        let wins = std::thread::scope(|sc| {
            let a = Arc::clone(&shared);
            let b = Arc::clone(&shared);
            let t1 = sc.spawn(move || {
                a.try_reserve(
                    ow1,
                    PhysicalMemoryDomain::DiscreteDevice,
                    ResourceCategory::DenseWeights,
                    6 * GIB,
                )
            });
            let t2 = sc.spawn(move || {
                b.try_reserve(
                    ow2,
                    PhysicalMemoryDomain::DiscreteDevice,
                    ResourceCategory::DenseWeights,
                    6 * GIB,
                )
            });
            [t1.join().unwrap(), t2.join().unwrap()]
                .into_iter()
                .filter_map(Result::ok)
                .collect::<Vec<_>>()
        });
        assert_eq!(wins.len(), 1);
        drop(wins);

        drop(s1);
        drop(exec1);
        let kv_after_drop1 = shared
            .snapshot()
            .category(
                PhysicalMemoryDomain::DiscreteDevice,
                ResourceCategory::GlobalKv,
            )
            .backed_bytes;
        assert_eq!(kv_after_drop1, (128 + 256) * MIB);

        drop(s2);
        drop(exec2);
        assert_eq!(
            shared
                .snapshot()
                .category(
                    PhysicalMemoryDomain::DiscreteDevice,
                    ResourceCategory::GlobalKv
                )
                .backed_bytes,
            0
        );
        assert_eq!(
            shared.domain_headroom(PhysicalMemoryDomain::DiscreteDevice),
            10 * GIB
        );
    }

    struct CapMock {
        enforces: bool,
    }

    struct CapPart {
        cells: usize,
        fed: usize,
        failed: bool,
    }

    impl DeviceStep for CapMock {
        const OPERATION: &'static str = "cap_mock";
        fn numerical_terms(&self) -> Option<crate::family::execution_identity::NumericalTerms> {
            self.enforces
                .then(|| crate::family::execution_identity::NumericalTerms {
                    weights: Some("pooled".into()),
                    ..Default::default()
                })
        }
        fn enforces_output_constraints(&self) -> bool {
            self.enforces
        }
        fn feed_rows(&mut self, _tokens: &[u32], _pos: usize) -> Result<(), EngError> {
            Ok(())
        }
        fn takes_tokens(&self) -> bool {
            false
        }
        fn decode_token(
            &mut self,
            _token: u32,
            _pos: usize,
            _sampler_vocab: usize,
        ) -> Result<u32, EngError> {
            Ok(0)
        }
        fn reset(&mut self) -> Result<(), EngError> {
            Ok(())
        }
        fn reset_running(&mut self) -> Result<(), EngError> {
            Ok(())
        }
        fn kept_bytes(&self) -> u64 {
            0
        }
        fn keep(&self, rows: usize) -> Result<Kept, EngError> {
            Ok(Kept {
                rows,
                parts: Vec::new(),
            })
        }
        fn put_back(&mut self, _kept: &Kept) -> Result<(), EngError> {
            Ok(())
        }
    }

    impl PooledDeviceStep for CapMock {
        type Part = CapPart;
        type PrefixPath = u64;
        const LABEL: &'static str = "cap_mock";
        fn prefix_path(&self) -> u64 {
            1
        }
        fn context_cells(&self) -> usize {
            64
        }
        fn ceiling_cells(&self) -> usize {
            64
        }
        fn vocab_rows(&self) -> usize {
            16
        }
        fn new_part(&mut self, cells: usize) -> Result<CapPart, EngError> {
            Ok(CapPart {
                cells,
                fed: 0,
                failed: false,
            })
        }
        fn swap_part(&mut self, _part: &mut CapPart) {}
        fn grow_part(&mut self, part: &mut CapPart, cells: usize) -> Result<(), EngError> {
            part.cells = cells;
            Ok(())
        }
        fn part_cells(part: &CapPart) -> usize {
            part.cells
        }
        fn part_fed(part: &CapPart) -> usize {
            part.fed
        }
        fn part_cursor_mut(part: &mut CapPart) -> (&mut usize, &mut bool) {
            (&mut part.fed, &mut part.failed)
        }
        fn part_bytes_at(&self, _cells: usize) -> u64 {
            0
        }
        fn free_device_bytes(&self) -> Option<u64> {
            None
        }
        fn snapshot_shape(&self) -> SnapshotShape {
            SnapshotShape::for_test(None, None, vec![true], 2, 64, false)
        }
        fn snapshot_bytes(&self, _fed: usize) -> Result<usize, EngError> {
            Ok(0)
        }
        fn sync_for_reclaim(&mut self) -> Result<(), EngError> {
            Ok(())
        }
    }

    #[test]
    fn pooled_step_host_delegates_enforces_output_constraints_to_device_step() {
        use crate::family::mem::resource_ledger::ResourceLedger;
        use crate::family::pooled_sessions::PooledSessions;
        use crate::family::session::{StoreLimits, TokenStepper};

        let no_prefix = StoreLimits {
            roots: 0,
            entries: 0,
        };
        for expected in [false, true] {
            let shared = Arc::new(ResourceLedger::discrete(1 << 30, 1 << 30));
            let (exec, _s) = finish_pooled_step_host_with_ledger(
                CapMock { enforces: expected },
                vec![1],
                16,
                16,
                1,
                true,
                SnapshotShape::for_test(None, None, vec![true], 2, 64, false),
                no_prefix,
                None,
                None,
                shared,
            )
            .expect("pooled host");
            let terms = ExecutorOps::numerical_terms(&exec);
            assert_eq!(terms, TokenStepper::numerical_terms(exec.step_ref()));
            assert_eq!(
                terms.and_then(|t| t.weights).as_deref(),
                expected.then_some("pooled")
            );
            assert_eq!(<PooledSessions<PooledStepHost<CapMock>> as ExecutorOps>::enforces_output_constraints(&exec), expected);
            assert_eq!(
                <PooledStepHost<CapMock> as ExecutorOps>::enforces_output_constraints(
                    exec.step_ref()
                ),
                expected
            );
            assert_eq!(
                <PooledStepHost<CapMock> as TokenStepper>::enforces_output_constraints(
                    exec.step_ref()
                ),
                expected
            );
            assert_eq!(
                exec.step_ref()
                    .shared_cost_arc()
                    .snapshot_telemetry()
                    .pcie_contention_events,
                0
            );
        }
    }

    #[test]
    fn finish_pooled_step_host_attaches_park_shared_disk_budget_to_disk() {
        use crate::family::kv_disk::{
            FamilyContract, HEALTHY_TEST_PROBE_RATE_BPS, LoadIdentity, Resolved, SharedDiskBudget,
            with_test_probe_rate,
        };
        use crate::family::mem::resource_ledger::ResourceLedger;
        use crate::family::parking::{PARK_FORMAT_VERSION, ParkIdentity, ParkProfile};
        use crate::family::session::StoreLimits;
        use crate::family::session_park::{
            AttentionVisitKind, AttentionVisitMeta, RecurrentKind, SessionParkConfig,
            SessionParkStore,
        };
        use crate::family::step::chunk_identity::{CausalChunkNamespace, CausalNamespaceSpec};

        let dir = tempfile::tempdir().expect("tempdir");
        let resolved = Resolved {
            dir: dir.path().join("kv-cache"),
            quota_bytes: 256 * 1024 * 1024,
            host_bytes: None,
        };
        let load = LoadIdentity::unscoped(
            "w-pooled",
            "tok-pooled",
            "tpl-pooled",
            "q8",
            "test-layout",
            FamilyContract {
                adapter: "test.pooled",
                backend: "cpu",
                snapshot_schema: "vec.v1",
                payload_abi: "flat.v1",
                position_policy: "abs",
                render_mode: "raw",
            },
        );
        let disk = with_test_probe_rate(HEALTHY_TEST_PROBE_RATE_BPS, || {
            HostStoreDisk::open("pooled-budget-test", &resolved, "test", &load, 2)
        })
        .expect("open disk");
        assert!(!disk.has_shared_budget());

        let base_spec = CausalNamespaceSpec {
            model_digest: [0x11; 32],
            tokenizer_digest: [0x22; 32],
            adapter_digest: [0x33; 32],
            rope_and_layout_digest: [0x44; 32],
            tenant_scope: [0x55; 32],
        };
        let ns = CausalChunkNamespace::from_spec(&base_spec);
        let ident = ParkIdentity {
            model: base_spec.model_digest,
            template: base_spec.tokenizer_digest,
            cache_config: base_spec.rope_and_layout_digest,
            format: PARK_FORMAT_VERSION,
            profile: ParkProfile::F16,
            images: Vec::new(),
        };
        let cfg = SessionParkConfig {
            session_park: true,
            semantic_anchors: true,
            max_entries: 8,
            block_tokens: 4,
            gdn_budget_bytes: 4096,
            park_budget_bytes: 4096,
            nvme_dir: None,
            ..SessionParkConfig::default()
        };
        let mut park = SessionParkStore::new_host_mixed(
            cfg,
            ns,
            ident,
            vec![AttentionVisitMeta {
                kind: AttentionVisitKind::LocalWindow { window_rows: 16 },
                row_bytes: 128,
            }],
            0,
            RecurrentKind::ConvOnly,
            1,
            32,
            crate::family::session_park::ParkKvFormat::from_q8_kv(false),
            false,
            64,
        )
        .expect("mixed host store")
        .with_namespace_spec(base_spec);
        let budget = SharedDiskBudget::partition(128 * 1024 * 1024, Some(32 * 1024 * 1024), true);
        park.attach_shared_disk_budget(Arc::clone(&budget));

        let shared = Arc::new(ResourceLedger::discrete(1 << 30, 1 << 30));
        let (mut exec, _s) = finish_pooled_step_host_with_ledger(
            CapMock { enforces: false },
            vec![1],
            16,
            16,
            1,
            true,
            SnapshotShape::for_test(None, None, vec![true], 2, 64, false),
            StoreLimits {
                roots: 0,
                entries: 0,
            },
            Some(disk),
            Some(park),
            shared,
        )
        .expect("pooled host");
        let attached =
            ExecutorOps::shared_disk_budget(exec.step_mut()).expect("disk shares park budget");
        assert!(Arc::ptr_eq(&attached, &budget));
        let disk_ref = exec.step_ref().disk.as_ref().expect("disk present");
        assert!(disk_ref.has_shared_budget());
        assert_eq!(
            disk_ref.tier.cache.quota_bytes(),
            budget.kv_disk_quota_bytes()
        );
    }

    #[test]
    fn pooled_reuse_gguf_disk_routes_through_open_session_park_without_step_state() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        struct ParkHookMock {
            inner: CapMock,
            calls: Arc<AtomicUsize>,
        }
        impl DeviceStep for ParkHookMock {
            const OPERATION: &'static str = "park_hook_mock";
            fn enforces_output_constraints(&self) -> bool {
                self.inner.enforces_output_constraints()
            }
            fn feed_rows(&mut self, tokens: &[u32], pos: usize) -> Result<(), EngError> {
                self.inner.feed_rows(tokens, pos)
            }
            fn takes_tokens(&self) -> bool {
                self.inner.takes_tokens()
            }
            fn decode_token(
                &mut self,
                token: u32,
                pos: usize,
                sampler_vocab: usize,
            ) -> Result<u32, EngError> {
                self.inner.decode_token(token, pos, sampler_vocab)
            }
            fn reset(&mut self) -> Result<(), EngError> {
                self.inner.reset()
            }
            fn reset_running(&mut self) -> Result<(), EngError> {
                self.inner.reset_running()
            }
            fn kept_bytes(&self) -> u64 {
                self.inner.kept_bytes()
            }
            fn keep(&self, rows: usize) -> Result<Kept, EngError> {
                self.inner.keep(rows)
            }
            fn put_back(&mut self, kept: &Kept) -> Result<(), EngError> {
                self.inner.put_back(kept)
            }
        }
        impl PooledDeviceStep for ParkHookMock {
            type Part = CapPart;
            type PrefixPath = u64;
            const LABEL: &'static str = "park_hook_mock";
            fn prefix_path(&self) -> u64 {
                self.inner.prefix_path()
            }
            fn context_cells(&self) -> usize {
                self.inner.context_cells()
            }
            fn ceiling_cells(&self) -> usize {
                self.inner.ceiling_cells()
            }
            fn vocab_rows(&self) -> usize {
                self.inner.vocab_rows()
            }
            fn new_part(&mut self, cells: usize) -> Result<CapPart, EngError> {
                self.inner.new_part(cells)
            }
            fn swap_part(&mut self, part: &mut CapPart) {
                self.inner.swap_part(part);
            }
            fn grow_part(&mut self, part: &mut CapPart, cells: usize) -> Result<(), EngError> {
                self.inner.grow_part(part, cells)
            }
            fn part_cells(part: &CapPart) -> usize {
                CapMock::part_cells(part)
            }
            fn part_fed(part: &CapPart) -> usize {
                CapMock::part_fed(part)
            }
            fn part_cursor_mut(part: &mut CapPart) -> (&mut usize, &mut bool) {
                CapMock::part_cursor_mut(part)
            }
            fn part_bytes_at(&self, cells: usize) -> u64 {
                self.inner.part_bytes_at(cells)
            }
            fn free_device_bytes(&self) -> Option<u64> {
                self.inner.free_device_bytes()
            }
            fn sync_for_reclaim(&mut self) -> Result<(), EngError> {
                self.inner.sync_for_reclaim()
            }
            fn snapshot_bytes(&self, fed: usize) -> Result<usize, EngError> {
                self.inner.snapshot_bytes(fed)
            }
            fn snapshot_shape(&self) -> SnapshotShape {
                self.inner.snapshot_shape()
            }
            fn open_session_park(
                &self,
                _kv_cache: Option<&crate::family::kv_disk::Resolved>,
                _header: &GgufHeader,
                _text_identity: &TokenizerIdentity,
                _position_encoding: &PositionEncoding,
            ) -> Result<crate::family::session_park::OpenedSessionPark, EngError> {
                assert!(self.step_state().is_none());
                self.calls.fetch_add(1, Ordering::Relaxed);
                Ok((None, None))
            }
        }
        let mut hdr_bytes = [0u8; 24];
        hdr_bytes[..4].copy_from_slice(b"GGUF");
        hdr_bytes[4..8].copy_from_slice(&3u32.to_le_bytes());
        let header = GgufHeader::parse(&mut &hdr_bytes[..], hdr_bytes.len() as u64, 1024)
            .expect("parse minimal GGUF header");
        let text_id = TokenizerIdentity {
            tokenizer_json: [1; 32],
            tokenizer_config_json: [2; 32],
            chat_template_jinja: [3; 32],
            generation_config_json: [4; 32],
        };
        let calls = Arc::new(AtomicUsize::new(0));
        let (_exec, _s) = pooled_reuse_gguf_disk(
            ParkHookMock {
                inner: CapMock { enforces: false },
                calls: Arc::clone(&calls),
            },
            vec![1],
            16,
            16,
            1,
            true,
            "park_hook_mock",
            "step.park_hook_mock",
            None,
            false,
            Path::new("/nonexistent.gguf"),
            &header,
            &text_id,
            &PositionEncoding::None,
            "test-path".to_owned(),
        )
        .expect("pooled_reuse_gguf_disk");
        assert_eq!(calls.load(Ordering::Relaxed), 1);
    }

    #[test]
    fn expert_budget_refusal_names_the_planner_disposition() {
        use crate::family::mem::moe_evict::{
            EvictPlanReason, MigrationInfeasibility, PlanFeasibilityReport, ReclaimDisposition,
        };

        let refusal = expert_budget_refusal(
            1 << 30,
            2 << 30,
            0,
            ReclaimDisposition::PolicyDeferred {
                reason: EvictPlanReason::BudgetCapped,
            },
        );
        let EngError::MemoryPlan(message) = refusal else {
            panic!("expected a memory-plan refusal, got {refusal:?}");
        };
        assert_eq!(
            message,
            "progressive KV expert budget 1073741824 B cannot be met: 2147483648 B routed-expert VRAM remains after reclaiming 0 B (planner policy_deferred, reason budget_capped)"
        );

        let refusal = expert_budget_refusal(
            1 << 30,
            2 << 30,
            1 << 20,
            ReclaimDisposition::ResourceConstrained {
                reason: "no_expert_store",
            },
        );
        let EngError::MemoryPlan(message) = refusal else {
            panic!("expected a memory-plan refusal, got {refusal:?}");
        };
        assert_eq!(
            message,
            "progressive KV expert budget 1073741824 B cannot be met: 2147483648 B routed-expert VRAM remains after reclaiming 1048576 B (planner resource_constrained, reason no_expert_store)"
        );

        let refusal = expert_budget_refusal(
            1 << 30,
            2 << 30,
            0,
            ReclaimDisposition::Feasible(PlanFeasibilityReport {
                executable_layers: 1,
                expected_net_vram_delta_bytes: 0,
                estimated_migration_bytes: 0,
                additional_staging_vram_bytes: 0,
                released_staging_vram_bytes: 0,
                graph_invalidation_required: false,
            }),
        );
        let EngError::MemoryPlan(message) = refusal else {
            panic!("expected a memory-plan refusal, got {refusal:?}");
        };
        assert_eq!(
            message,
            "progressive KV expert budget 1073741824 B cannot be met: 2147483648 B routed-expert VRAM remains after reclaiming 0 B (planner feasible after reclaim: the applied plan freed less than its estimate)"
        );

        let refusal = expert_budget_refusal(
            1 << 30,
            2 << 30,
            0,
            ReclaimDisposition::InfeasibleReclaim(
                MigrationInfeasibility::MigrationCostExceedsBenefit {
                    expected_net_bytes: 1,
                    min_useful_bytes: 2,
                },
            ),
        );
        let EngError::MemoryPlan(message) = refusal else {
            panic!("expected a memory-plan refusal, got {refusal:?}");
        };
        assert_eq!(
            message,
            "progressive KV expert budget 1073741824 B cannot be met: 2147483648 B routed-expert VRAM remains after reclaiming 0 B (planner infeasible_reclaim, reason migration_cost_exceeds_benefit)"
        );
    }

    struct ForwardMock {
        inner: CapMock,
        shape: SnapshotShape,
        dormant: crate::sched::job::DormantReport,
        heat: crate::family::mem::moe_heat::MoeHeatReport,
        counts: crate::family::mem::moe_heat::MoeHeatCountsSnapshot,
        evict: crate::family::mem::moe_evict::MoeEvictReport,
        visits: crate::sched::job::LayerVisitReport,
        embed_calls: Vec<(Vec<f32>, usize, usize)>,
    }

    impl DeviceStep for ForwardMock {
        const OPERATION: &'static str = "forward_mock";
        fn layer_visit_report(&self) -> Option<crate::sched::job::LayerVisitReport> {
            Some(self.visits)
        }
        fn feed_rows(&mut self, tokens: &[u32], pos: usize) -> Result<(), EngError> {
            self.inner.feed_rows(tokens, pos)
        }
        fn supports_embed_rows(&self) -> bool {
            true
        }
        fn feed_embed_rows(
            &mut self,
            rows: &[f32],
            row_width: usize,
            pos: usize,
        ) -> Result<(), EngError> {
            self.embed_calls.push((rows.to_vec(), row_width, pos));
            Ok(())
        }
        fn takes_tokens(&self) -> bool {
            false
        }
        fn decode_token(
            &mut self,
            token: u32,
            pos: usize,
            sampler_vocab: usize,
        ) -> Result<u32, EngError> {
            self.inner.decode_token(token, pos, sampler_vocab)
        }
        fn reset(&mut self) -> Result<(), EngError> {
            self.inner.reset()
        }
        fn reset_running(&mut self) -> Result<(), EngError> {
            self.inner.reset_running()
        }
        fn kept_bytes(&self) -> u64 {
            0
        }
        fn keep(&self, rows: usize) -> Result<Kept, EngError> {
            self.inner.keep(rows)
        }
        fn put_back(&mut self, kept: &Kept) -> Result<(), EngError> {
            self.inner.put_back(kept)
        }
        fn dormant_report(&self) -> Option<crate::sched::job::DormantReport> {
            Some(self.dormant)
        }
        fn moe_heat_report(&self) -> Option<crate::family::mem::moe_heat::MoeHeatReport> {
            Some(self.heat)
        }
        fn moe_heat_counts(&self) -> Option<crate::family::mem::moe_heat::MoeHeatCountsSnapshot> {
            Some(self.counts.clone())
        }
        fn moe_evict_report(&self) -> Option<crate::family::mem::moe_evict::MoeEvictReport> {
            Some(self.evict)
        }
        fn apply_cassette_op(
            &mut self,
            _op: &crate::family::step::cassette::CassetteSelectOp,
        ) -> crate::family::step::cassette::CassetteApplyOutcome {
            crate::family::step::cassette::CassetteApplyOutcome {
                result: Ok(crate::family::step::cassette::CassetteSelectReply {
                    active_id: Some("cass-a".into()),
                    generation: 1,
                    snapshot_bytes: 0,
                }),
                invalidated: true,
                active_after: true,
                generation_after: 1,
            }
        }
        fn export_snapshot(&self, rows: usize) -> Result<Option<StateSnapshot>, EngError> {
            let want = self.shape.bytes(rows)?;
            Ok(Some(StateSnapshot::from_parts(
                self.shape.clone(),
                rows,
                vec![1u8; want],
            )?))
        }
        fn import_snapshot(&mut self, _snap: &StateSnapshot) -> Result<(), EngError> {
            Ok(())
        }
    }

    impl PooledDeviceStep for ForwardMock {
        type Part = CapPart;
        type PrefixPath = u64;
        const LABEL: &'static str = "forward_mock";
        fn prefix_path(&self) -> u64 {
            self.inner.prefix_path()
        }
        fn context_cells(&self) -> usize {
            self.inner.context_cells()
        }
        fn ceiling_cells(&self) -> usize {
            self.inner.ceiling_cells()
        }
        fn vocab_rows(&self) -> usize {
            self.inner.vocab_rows()
        }
        fn new_part(&mut self, cells: usize) -> Result<CapPart, EngError> {
            self.inner.new_part(cells)
        }
        fn swap_part(&mut self, part: &mut CapPart) {
            self.inner.swap_part(part);
        }
        fn grow_part(&mut self, part: &mut CapPart, cells: usize) -> Result<(), EngError> {
            self.inner.grow_part(part, cells)
        }
        fn part_cells(part: &CapPart) -> usize {
            CapMock::part_cells(part)
        }
        fn part_fed(part: &CapPart) -> usize {
            CapMock::part_fed(part)
        }
        fn part_cursor_mut(part: &mut CapPart) -> (&mut usize, &mut bool) {
            CapMock::part_cursor_mut(part)
        }
        fn part_bytes_at(&self, cells: usize) -> u64 {
            self.inner.part_bytes_at(cells)
        }
        fn free_device_bytes(&self) -> Option<u64> {
            self.inner.free_device_bytes()
        }
        fn snapshot_shape(&self) -> SnapshotShape {
            self.shape.clone()
        }
        fn snapshot_bytes(&self, fed: usize) -> Result<usize, EngError> {
            self.shape.bytes(fed)
        }
        fn sync_for_reclaim(&mut self) -> Result<(), EngError> {
            Ok(())
        }
    }

    #[test]
    fn pooled_step_host_forwards_embed_cassette_telemetry_and_prefix_eviction() {
        use std::sync::Mutex;

        use crate::family::mem::moe_evict::MoeEvictReport;
        use crate::family::mem::moe_heat::{MoeHeatCountsSnapshot, MoeHeatReport};
        use crate::family::mem::resource_ledger::ResourceLedger;
        use crate::family::pooled_sessions::PooledSessions;
        use crate::family::session::{StoreLimits, TokenStepper};
        use crate::family::step::cassette::{CassetteRegistry, CassetteSelectOp};
        use crate::sched::job::{DormantReport, LayerVisitReport};

        let shape = SnapshotShape::for_test(None, None, vec![true], 2, 64, false);
        let dormant = DormantReport {
            mode: "ram",
            compacted: true,
            blocks_demoted: 3,
            ..DormantReport::default()
        };
        let heat = MoeHeatReport {
            decode_tokens: 7,
            ..MoeHeatReport::default()
        };
        let counts = MoeHeatCountsSnapshot {
            layers: 1,
            experts_per_layer: 2,
            layer_map: vec![0],
            decode_counts: vec![3, 1],
            prefill_counts: vec![5, 2],
        };
        let evict = MoeEvictReport {
            enabled: true,
            total_experts: 8,
            evicted_experts: 2,
            ..MoeEvictReport::default()
        };
        let visits = LayerVisitReport {
            passes: 2,
            core_layers: 4,
            physical_layers: 4,
            logical_visits: 8,
            replay_visits: 4,
            replay_tokens: 16,
            replay_state_bytes: 512,
        };
        let make_mock = || ForwardMock {
            inner: CapMock { enforces: false },
            shape: shape.clone(),
            dormant,
            heat,
            counts: counts.clone(),
            evict,
            visits,
            embed_calls: Vec::new(),
        };

        for (limits, active) in [
            (
                StoreLimits {
                    roots: 0,
                    entries: 0,
                },
                false,
            ),
            (
                StoreLimits {
                    roots: 1,
                    entries: 0,
                },
                true,
            ),
            (POOLED_PREFIX_LIMITS, true),
        ] {
            let shared = Arc::new(ResourceLedger::discrete(1 << 30, 1 << 30));
            let (exec, _s) = finish_pooled_step_host_with_ledger(
                make_mock(),
                vec![1],
                16,
                16,
                1,
                true,
                shape.clone(),
                limits,
                None,
                None,
                shared,
            )
            .expect("pooled host for prefix_store_active");
            assert_eq!(ExecutorOps::prefix_store_active(&exec), active);
            assert_eq!(ExecutorOps::prefix_store_active(exec.step_ref()), active);
            // The trait default reports the environment's spacing whether or not a store exists.
            let expected = active
                .then(crate::family::session::prefix_block_spacing)
                .flatten();
            assert_eq!(ExecutorOps::prefix_block_spacing(&exec), expected);
            assert_eq!(
                ExecutorOps::prefix_block_spacing(exec.step_ref()),
                expected,
                "PooledSessions must forward the gated spacing too"
            );
        }

        let shared = Arc::new(ResourceLedger::discrete(1 << 30, 1 << 30));
        let (mut exec, mut s0) = finish_pooled_step_host_with_ledger(
            make_mock(),
            vec![1],
            16,
            16,
            1,
            true,
            shape.clone(),
            POOLED_PREFIX_LIMITS,
            None,
            None,
            shared,
        )
        .expect("pooled host");

        let host = exec.step_mut();
        assert!(TokenStepper::supports_embed_rows(host));
        TokenStepper::feed_embed_rows(host, &[1.0, 2.0, 3.0, 4.0], 2).expect("feed_embed_rows");
        assert_eq!(TokenStepper::fed(host), 2);
        assert_eq!(
            host.stepper.device().embed_calls,
            vec![(vec![1.0, 2.0, 3.0, 4.0], 2, 0)]
        );
        assert_eq!(TokenStepper::dormant_report(host), Some(dormant));
        assert_eq!(TokenStepper::moe_heat_report(host), Some(heat));
        assert_eq!(TokenStepper::moe_heat_counts(host), Some(counts));
        assert_eq!(TokenStepper::moe_evict_report(host), Some(evict));
        assert_eq!(TokenStepper::stepper_layer_visit_report(host), Some(visits));

        let want_bytes = shape.bytes(2).expect("snapshot bytes") as u64;
        assert_eq!(
            <PooledSessions<PooledStepHost<ForwardMock>> as ExecutorOps>::evict_one_prefix_entry(
                &mut exec, None
            ),
            None
        );
        ExecutorOps::reset(&mut exec, &mut s0).expect("reset before prefill");
        ExecutorOps::prefill(&mut exec, &mut s0, &[1, 2, 3]).expect("prefill three tokens");
        assert!(
            ExecutorOps::save_prefix(&mut exec, &s0, &[1, 2, 3], SaveKind::Tip)
                .expect("save prefix before eviction")
        );
        assert_eq!(
            ExecutorOps::prefix_report(&exec)
                .expect("prefix report")
                .entries,
            1
        );
        assert_eq!(
            <PooledSessions<PooledStepHost<ForwardMock>> as ExecutorOps>::evict_one_prefix_entry(
                &mut exec, None
            ),
            Some(want_bytes)
        );
        assert_eq!(
            ExecutorOps::prefix_report(&exec)
                .expect("prefix report after eviction")
                .entries,
            0
        );
        assert_eq!(
            <PooledSessions<PooledStepHost<ForwardMock>> as ExecutorOps>::evict_one_prefix_entry(
                &mut exec, None
            ),
            None
        );

        let gen_before = TokenStepper::kept_generation(exec.step_ref());
        assert!(
            ExecutorOps::save_prefix(&mut exec, &s0, &[1, 2, 3], SaveKind::Tip)
                .expect("save prefix before cassette swap")
        );
        assert_eq!(
            ExecutorOps::prefix_report(&exec)
                .expect("prefix report before swap")
                .entries,
            1
        );
        ExecutorOps::reset(&mut exec, &mut s0).expect("reset before restore");
        assert_eq!(
            ExecutorOps::restore_prefix(&mut exec, &mut s0, &[1, 2, 3, 4])
                .expect("restore before swap"),
            3
        );
        let op = CassetteSelectOp {
            registry: Arc::new(Mutex::new(CassetteRegistry::new())),
            target_id: Some("cass-a".into()),
        };
        let outcome = TokenStepper::apply_cassette_op(exec.step_mut(), &op);
        assert!(outcome.invalidated);
        assert!(outcome.active_after);
        assert_eq!(
            outcome.result.expect("cassette ok").active_id.as_deref(),
            Some("cass-a")
        );
        assert_eq!(TokenStepper::fed(exec.step_ref()), 0);
        assert_eq!(
            TokenStepper::kept_generation(exec.step_ref()),
            gen_before + 1
        );
        assert_eq!(
            ExecutorOps::prefix_report(&exec)
                .expect("prefix report after swap")
                .entries,
            0
        );
        ExecutorOps::reset(&mut exec, &mut s0).expect("reset after swap");
        assert_eq!(
            ExecutorOps::restore_prefix(&mut exec, &mut s0, &[1, 2, 3, 4])
                .expect("restore after swap"),
            0
        );
    }
}
