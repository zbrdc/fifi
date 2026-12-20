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

#[cfg(test)]
use super::state_disk::open_gguf_host_store_disk;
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
                KvGrowthPlan, KvResizeOutcome, ResidencyTransitionTarget,
                WholeLayerPromotionOutcome, execute_kv_growth, execute_phase_decision,
            },
            resource_cost::MemoryHeadroomInput,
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
pub(crate) const POOLED_PREFIX_LIMITS: StoreLimits = StoreLimits {
    roots: 1,
    entries: 3,
};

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
    /// Upper bound on single-session ceiling when elastic MoE eviction grows the KV pool.
    fn trained_ceiling_cells(&self) -> usize {
        self.ceiling_cells()
    }
    /// Default Honeycomb session-parking mode when `FIFI_HONEYCOMB_SESSION_PARK` is unset.
    /// Defaults to [`SessionParkMode::Off`] until a family's hardware + post-weight VRAM admission
    /// qualifies it for scoped automatic activation.
    fn default_session_park_mode(&self) -> crate::family::session_park::SessionParkMode {
        crate::family::session_park::SessionParkMode::Off
    }
    /// Whether in-flight cold-prefix coalescing (`FIFI_HONEYCOMB_COALESCE`) is qualified for
    /// automatic activation on this device when the environment override is unset.
    fn coalesce_qualified_default(&self) -> bool {
        false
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
    /// True when at least one routed MoE expert is currently physically evicted from VRAM.
    fn has_evicted_experts(&self) -> bool {
        #[cfg(feature = "native-cuda")]
        if let Some(store) = self.compacted_expert_store() {
            return store.has_evicted();
        }
        false
    }
    /// Physical VRAM currently occupied by cold-staging banks (`0` when all layers are full).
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
    /// Pure pre-check returning `true` when slack restoration has a non-empty feasible plan.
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
    /// Shared progressive KV runtime coordinator owned by this device, if active.
    fn progressive_kv(&self) -> Option<&StepProgressiveKvCoordinator> {
        None
    }
    /// Mutable progressive KV runtime coordinator owned by this device, if active.
    fn progressive_kv_mut(&mut self) -> Option<&mut StepProgressiveKvCoordinator> {
        None
    }
    /// Opens a shared [`StepProgressiveKvCoordinator`] from process settings and this device's
    /// canonical state descriptor + MoE residency geometry, when supported.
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
    /// and returns the device bytes actually reclaimed. Shared CoW/VMM pools and parts whose
    /// layout cannot shrink return `0`; the pool or VMM contraction path owns those bytes.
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
    /// True when the device carries hot resident state eligible for P1 compute coalescing
    /// (including GPU-CoW-backed steps whose `step_state()` routes parking via mixed hooks).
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
    /// bytes, when this step can state its categories directly. A step whose part delegates KV
    /// storage to a shared pool returns `None` so the pool summary remains authoritative.
    fn part_category_backed_bytes(_part: &Self::Part) -> Option<(u64, u64, u64)> {
        None
    }
    /// Exact materialized bytes of one part's `(GlobalKv, SlidingWindowKv)` planes at
    /// `materialized_rows`, when the state tracks occupancy per category.
    fn part_category_occupied_bytes(
        _part: &Self::Part,
        _materialized_rows: usize,
    ) -> Option<(u64, u64)> {
        None
    }
    /// Exact physical device backing of the resident part by category, when private to the step.
    fn resident_category_backed_bytes(&self) -> Option<(u64, u64, u64)> {
        None
    }
    /// Exact materialized bytes of the resident part's `(GlobalKv, SlidingWindowKv)` planes.
    fn resident_category_occupied_bytes(&self, _materialized_rows: usize) -> Option<(u64, u64)> {
        None
    }
    /// Free device VRAM bytes now, when queryable.
    fn free_device_bytes(&self) -> Option<u64>;
    /// Total physical device VRAM capacity in bytes, when queryable.
    fn total_device_bytes(&self) -> Option<u64> {
        None
    }
    /// Authoritative KV backing summary (`Some(...)` for CoW or non-linear pooled steps; `None`
    /// derives linear per-part sizing from `part_bytes_at`).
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
    /// Non-physical-slab VMM KV telemetry when global KV physical backing is already owned
    /// additively by [`crate::family::mem::resource_ledger::ResourceLedgerVmmHooks`].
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
    /// Releases transient workspace buffers if supported and returns reclaimed bytes.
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
    active_h2d: Option<AsyncSnapshotImport>,
    progressive_kv: Option<StepProgressiveKvCoordinator>,
    coalesce_qualified: bool,
    ledger: Arc<crate::family::mem::resource_ledger::ResourceLedger>,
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

    #[cfg(test)]
    pub(crate) fn device_ref(&self) -> &D {
        self.stepper.device()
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
        let slack_bytes = free.saturating_sub(self.runtime_floor);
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
        headroom_bytes: u64,
    ) -> Result<WholeLayerPromotionOutcome, (Vec<u32>, EngError)> {
        self.dev
            .run_expert_residency_op(ExpertResidencyOp::PromoteWholeLayers { headroom_bytes })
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

    fn logits(&mut self, token: u32) -> Result<Vec<f32>, EngError> {
        self.stepper.logits(token)
    }

    fn set_request_budget(&mut self, prompt_tokens: usize, completion_limit: Option<u32>) {
        self.stepper
            .set_request_budget(prompt_tokens, completion_limit);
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

    fn kv_dtype_label(&self) -> Option<String> {
        self.stepper.kv_dtype_label()
    }

    fn kv_transform(&self) -> crate::family::kv_format::KvTransformMeta {
        self.stepper.kv_transform()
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

    fn set_tenant_scope(&mut self, scope: Option<&str>) {
        crate::family::step::state_disk::bind_step_tenant_scope(
            &mut self.prefix,
            self.disk.as_mut(),
            self.park.as_mut(),
            scope,
        );
        self.stepper.device_mut().set_cow_tenant_scope(scope);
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
                for (key, bytes) in disk.verified_catalog_entries(max_positions) {
                    if out.iter().any(|ram| ram.key.as_ref() == key.as_ref()) {
                        continue;
                    }
                    let nvme_ms = disk.estimate_read_ms(bytes);
                    out.push(PrefixCatalogEntry {
                        key,
                        pinned: false,
                        restore_ms_hint: Some(nvme_ms),
                        restore_bytes: bytes,
                    });
                }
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

    fn moe_evict_report(&self) -> Option<crate::family::mem::moe_evict::MoeEvictReport> {
        self.stepper.device().moe_evict_report()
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
            return Err(EngError::MemoryPlan(format!(
                "progressive KV expert budget {target_bytes} B cannot be met: {after} B routed-expert VRAM remains after reclaiming {freed} B"
            )));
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
            && self
                .progressive_kv
                .as_mut()
                .and_then(StepProgressiveKvCoordinator::phase_runtime_mut)
                .is_some()
        {
            let runtime_floor = crate::family::mem::DEVICE
                .runtime_overhead_floor
                .saturating_add(decision.transition_cost.temp_headroom_bytes);
            let (initial_kv, kv_bytes) = self.progressive_kv.as_ref().map_or_else(
                || (self.stepper.device().context_cells(), 0),
                |c| (c.initial_physical_tokens(), c.current_kv_bytes()),
            );
            let kv_context = self.stepper.device().ceiling_cells();
            let mut target = PooledStepTransitionTarget {
                dev: self.stepper.device_mut(),
                runtime_floor,
                kv_context,
                initial_kv_context: initial_kv,
                kv_bytes,
                planned_growth: None,
                pending_kv_step: None,
            };
            let transitioned_bytes = {
                let rt = self
                    .progressive_kv
                    .as_mut()
                    .and_then(StepProgressiveKvCoordinator::phase_runtime_mut);
                execute_phase_decision(rt, &mut target, decision)?
            };
            if let Some(coord) = self.progressive_kv.as_mut() {
                coord.record_phase_transition_bytes(transitioned_bytes);
            }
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

    fn swap_part(&mut self, part: &mut Self::Part) {
        let (fed, failed) = D::part_cursor_mut(part);
        self.stepper.swap_part_cursor(fed, failed);
        self.stepper.device_mut().swap_part(part);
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

    fn peek_semantic_anchor_len(&self, prompt: &[u32], limit: usize) -> usize {
        self.park
            .as_ref()
            .map_or(0, |p| p.longest_match_len(prompt, limit))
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
                park.restore_loop_step_anchor(io.ctx, stream, state, prompt, limit)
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

    fn session_park_telemetry(&self) -> Option<&Arc<SessionParkTelemetry>> {
        self.park.as_ref().map(SessionParkStore::telemetry_arc)
    }

    fn begin_part_h2d_restore(
        &mut self,
        part: &mut Self::Part,
        st: &mut DecodeSession,
        prompt: &[u32],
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
        if covered > 0
            && let Some(imp) = started
        {
            self.active_h2d = Some(imp);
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
        let Some(mut imp) = self.active_h2d.take() else {
            return Ok(true);
        };
        let done = self
            .stepper
            .device()
            .step_part_h2d_restore(part, &mut imp, max_chunks, blocking)?;
        if !done {
            self.active_h2d = Some(imp);
        }
        Ok(done)
    }

    fn abort_part_h2d_restore(&mut self, part: &mut Self::Part, st: &mut DecodeSession) {
        if let Some(mut imp) = self.active_h2d.take() {
            self.stepper.device().abort_part_h2d_restore(part, &mut imp);
        }
        *st = DecodeSession::default();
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
    let default_park_mode = device.default_session_park_mode();
    let (park, shared_disk) = match (device.step_state(), device.shortlist_io()) {
        (Some((state, _)), Some(io)) => SessionParkStore::from_step_state_env_with_kv_cache(
            io.ctx,
            state,
            header,
            text_identity,
            position_encoding,
            default_park_mode,
            planned_kv.as_ref().map(|(r, _)| r),
        )?,
        _ => (None, None),
    };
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
    park: Option<SessionParkStore>,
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
    if let Some(disk_ref) = disk.as_mut() {
        disk_ref.attach_resource_ledger(&ledger);
    }
    if let Some(park_ref) = park.as_ref() {
        park_ref
            .telemetry_arc()
            .attach_resource_ledger(Arc::clone(&ledger));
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
        progressive_kv,
        coalesce_qualified,
        ledger,
    };
    if host.disk.is_some() {
        host.log_host_budget();
    }
    PooledSessions::new(host, DecodeSession::default(), max_seqs, allow_single)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        family::{
            raon::raon1::cuda::{CHUNK, Raon1Device},
            session_park::{ParkReason, SessionParkConfig, SessionParkMode},
        },
        kernels::cuda::device_present,
        tokenizer::{IncrementalDecoder, TokenizerBundle},
    };
    use std::path::PathBuf;

    fn ensure_owner_only_dir(dir: &Path) {
        #[cfg(unix)]
        {
            use std::os::unix::fs::DirBuilderExt;
            if let Err(err) = std::fs::DirBuilder::new()
                .mode(0o700)
                .recursive(true)
                .create(dir)
            {
                assert_eq!(
                    err.kind(),
                    std::io::ErrorKind::AlreadyExists,
                    "create owner-only test spill dir {}: {err}",
                    dir.display()
                );
            }
        }
        #[cfg(not(unix))]
        std::fs::create_dir_all(dir).expect("create test spill dir");
    }

    fn temp_spill_dir(tag: &str) -> PathBuf {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let dir =
            std::env::temp_dir().join(format!("fifi-raon-r4-{tag}-{}-{nanos}", std::process::id()));
        ensure_owner_only_dir(&dir);
        dir
    }

    fn greedy_gen(bundle: &TokenizerBundle, max_tokens: u32) -> GenerationState {
        GenerationState::new(IncrementalDecoder::new(bundle.tokenizer()))
            .with_max_tokens(max_tokens)
    }

    fn make_prompt(seed: u32, len: usize) -> Vec<u32> {
        // Keep token IDs strictly in regular text token range [256..4096), far away from EOS/control IDs.
        (0..len)
            .map(|i| 256 + ((seed.wrapping_mul(131).wrapping_add(i as u32 * 17)) % 3500))
            .collect()
    }

    #[test]
    #[ignore = "needs RAON_Q4_KM and an RTX 3090-class CUDA device; run with --ignored"]
    fn cuda_raon1_r4_physical_reclaim_graph_recapture_isolation_and_cancel() {
        let path = PathBuf::from(
            std::env::var("RAON_Q4_KM").expect("RAON_Q4_KM names the Raon-1 Q4_K_M GGUF file"),
        );
        assert!(
            device_present("cuda_raon1_r4_physical_reclaim_graph_recapture_isolation_and_cancel"),
            "needs a CUDA device"
        );
        let bundle =
            crate::tokenizer::gguf::bundle_from_gguf_for(&path, crate::family::RAON1_PROTOCOL)
                .expect("load Raon-1 tokenizer from GGUF");
        let eos = bundle.eos_token_ids().to_vec();
        let vocab = usize::try_from(bundle.vocab_size()).expect("vocab fits usize");
        let text_identity = *bundle.identity();

        let ceiling = 5_120usize; // 5 x 1024-cell granules
        let model = Raon1Device::load_pooled(&path, Some(ceiling), &mut |_| {})
            .expect("load_pooled Raon-1");
        assert_eq!(model.ceiling_cells(), ceiling);
        let header = model.weights_header().clone();
        let pos_enc = model.position_encoding();
        let shape = model.snapshot_shape();

        let spill_dir = temp_spill_dir("gate");
        let park_cfg = SessionParkConfig {
            session_park: true,
            park_mode: Some(SessionParkMode::Auto),
            semantic_anchors: false,
            max_entries: 8,
            gdn_budget_bytes: 256 * 1024 * 1024,
            // Cap HostRAM block tier to 4 single-plane blocks (~576 KiB) so parked 1408/1536-token
            // sessions spill most of their 7-layer single-plane MLA blocks to Samsung 990 PRO NVMe.
            park_budget_bytes: 4 * 147_456,
            nvme_dir: Some(spill_dir.clone()),
            nvme_max_bytes: Some(256 * 1024 * 1024),
            ..SessionParkConfig::default()
        };
        let park = {
            let io = model.shortlist_io();
            let (state, _) = model.step_state();
            Some(
                SessionParkStore::from_step_state_config(
                    io.ctx,
                    state,
                    &header,
                    &text_identity,
                    &pos_enc,
                    park_cfg,
                )
                .expect("open R4 SessionParkStore"),
            )
        };
        let (mut engine, mut s_a) = finish_pooled_step_host(
            model,
            eos,
            vocab,
            CHUNK,
            4,
            false,
            shape,
            StoreLimits {
                roots: 0,
                entries: 0,
            },
            None,
            park,
        )
        .expect("build pooled Raon-1 engine");

        assert!(ExecutorOps::session_parking_armed(&engine));
        assert!(
            !ExecutorOps::semantic_anchors_armed(&engine),
            "R4 physical parking must keep R5 mid-prompt semantic anchors unarmed"
        );
        // Under Auto mode, SeedIdle keeps the seed session's initial 1024-cell lease warm.
        assert_eq!(engine.pool_free_cells(), ceiling - 1_024);

        let prompt_a1 = make_prompt(11, 1_408);
        let followup_a = make_prompt(101, 96);
        let prompt_b1 = make_prompt(29, 1_536);
        let followup_b = make_prompt(202, 96);
        let prompt_c = make_prompt(53, 2_560);
        let prompt_d = make_prompt(71, 640);
        let decode_steps = 8u32;

        // 0. Compute sequential solo multi-turn greedy goldens before multi-session stress.
        let (ref_a1, hist_a1, ref_a2) = {
            engine
                .reset_for_request(&mut s_a, prompt_a1.len(), Some(decode_steps), false)
                .unwrap();
            ExecutorOps::prefill(&mut engine, &mut s_a, &prompt_a1).unwrap();
            let mut g1 = greedy_gen(&bundle, decode_steps);
            let mut out1 = Vec::new();
            while out1.len() < decode_steps as usize {
                let b = ExecutorOps::decode(&mut engine, &mut s_a, &mut g1).unwrap();
                out1.extend_from_slice(&b.tokens);
                if b.finish.is_some() {
                    break;
                }
            }
            assert_eq!(out1.len(), decode_steps as usize);
            let h1 = ExecutorOps::history(&engine, &s_a).to_vec();
            assert_eq!(h1.len(), prompt_a1.len() + decode_steps as usize);
            let mut full_a2 = h1.clone();
            full_a2.extend_from_slice(&followup_a);
            engine
                .reset_for_request(&mut s_a, full_a2.len(), Some(decode_steps), false)
                .unwrap();
            ExecutorOps::prefill(&mut engine, &mut s_a, &full_a2).unwrap();
            let mut g2 = greedy_gen(&bundle, decode_steps);
            let mut out2 = Vec::new();
            while out2.len() < decode_steps as usize {
                let b = ExecutorOps::decode(&mut engine, &mut s_a, &mut g2).unwrap();
                out2.extend_from_slice(&b.tokens);
                if b.finish.is_some() {
                    break;
                }
            }
            assert_eq!(out2.len(), decode_steps as usize);
            engine
                .park_idle_session(&mut s_a, ParkReason::Cancelled, &AtomicBool::new(true))
                .unwrap();
            (out1, h1, out2)
        };

        let (ref_b1, hist_b1, ref_b2) = {
            engine
                .reset_for_request(&mut s_a, prompt_b1.len(), Some(decode_steps), false)
                .unwrap();
            ExecutorOps::prefill(&mut engine, &mut s_a, &prompt_b1).unwrap();
            let mut g1 = greedy_gen(&bundle, decode_steps);
            let mut out1 = Vec::new();
            while out1.len() < decode_steps as usize {
                let b = ExecutorOps::decode(&mut engine, &mut s_a, &mut g1).unwrap();
                out1.extend_from_slice(&b.tokens);
                if b.finish.is_some() {
                    break;
                }
            }
            assert_eq!(out1.len(), decode_steps as usize);
            let h1 = ExecutorOps::history(&engine, &s_a).to_vec();
            let mut full_b2 = h1.clone();
            full_b2.extend_from_slice(&followup_b);
            engine
                .reset_for_request(&mut s_a, full_b2.len(), Some(decode_steps), false)
                .unwrap();
            ExecutorOps::prefill(&mut engine, &mut s_a, &full_b2).unwrap();
            let mut g2 = greedy_gen(&bundle, decode_steps);
            let mut out2 = Vec::new();
            while out2.len() < decode_steps as usize {
                let b = ExecutorOps::decode(&mut engine, &mut s_a, &mut g2).unwrap();
                out2.extend_from_slice(&b.tokens);
                if b.finish.is_some() {
                    break;
                }
            }
            assert_eq!(out2.len(), decode_steps as usize);
            engine
                .park_idle_session(&mut s_a, ParkReason::Cancelled, &AtomicBool::new(true))
                .unwrap();
            (out1, h1, out2)
        };

        let ref_c = {
            engine
                .reset_for_request(&mut s_a, prompt_c.len(), Some(decode_steps), false)
                .unwrap();
            ExecutorOps::prefill(&mut engine, &mut s_a, &prompt_c).unwrap();
            let mut g = greedy_gen(&bundle, decode_steps);
            let mut out = Vec::new();
            while out.len() < decode_steps as usize {
                let b = ExecutorOps::decode(&mut engine, &mut s_a, &mut g).unwrap();
                out.extend_from_slice(&b.tokens);
                if b.finish.is_some() {
                    break;
                }
            }
            assert_eq!(out.len(), decode_steps as usize);
            engine
                .park_idle_session(&mut s_a, ParkReason::Cancelled, &AtomicBool::new(true))
                .unwrap();
            out
        };

        engine.step_mut().clear_park_anchors_for_test();
        assert_eq!(engine.pool_free_cells(), ceiling);
        let cancel_false = AtomicBool::new(false);

        // 1. Multi-session Turn 1 interleaved decode_window + CUDA Graph capture.
        let mut s_b = engine.new_session().expect("session B");
        engine
            .reset_for_request(&mut s_a, prompt_a1.len(), Some(decode_steps), false)
            .unwrap();
        engine
            .reset_for_request(&mut s_b, prompt_b1.len(), Some(decode_steps), false)
            .unwrap();
        assert_eq!(engine.pool_free_cells(), ceiling - 4_096); // 1024 free cells (80% allocated)

        ExecutorOps::prefill(&mut engine, &mut s_a, &prompt_a1).unwrap();
        ExecutorOps::prefill(&mut engine, &mut s_b, &prompt_b1).unwrap();
        let (mut ga1, mut gb1) = (
            greedy_gen(&bundle, decode_steps),
            greedy_gen(&bundle, decode_steps),
        );
        let (mut got_a1, mut got_b1) = (Vec::new(), Vec::new());
        while got_a1.len() < decode_steps as usize || got_b1.len() < decode_steps as usize {
            let batches = ExecutorOps::decode_window(
                &mut engine,
                &mut [&mut s_a, &mut s_b],
                &mut [&mut ga1, &mut gb1],
            )
            .expect("Turn 1 decode_window");
            got_a1.extend_from_slice(&batches[0].as_ref().expect("row A1").tokens);
            got_b1.extend_from_slice(&batches[1].as_ref().expect("row B1").tokens);
        }
        assert_eq!(got_a1, ref_a1, "Turn 1 interleaved session A parity");
        assert_eq!(got_b1, ref_b1, "Turn 1 interleaved session B parity");
        assert!(
            engine.step_ref().device_ref().token_step_replayed(),
            "Turn 1 decode must capture and replay single-token CUDA Graphs"
        );

        engine
            .park_idle_session(&mut s_a, ParkReason::IdleTurnEnd, &cancel_false)
            .unwrap();
        engine
            .park_idle_session(&mut s_b, ParkReason::IdleTurnEnd, &cancel_false)
            .unwrap();
        // 4096 / 5120 = 80% <= 85% high watermark -> A and B remain warm in VRAM under Auto!
        assert_eq!(engine.warm_idle_len(), 2);
        assert_eq!(engine.pool_free_cells(), 1_024);
        let vram_with_two_warm = engine
            .step_ref()
            .device_ref()
            .free_device_bytes()
            .expect("cuMemGetInfo with 2 warm parts");

        // 2. Mid-decode cancellation on Session D + physical cuMemGetInfo & CellPool verification.
        // Admitting D (1024 cells) pushes 4096 + 1024 = 5120 / 5120 (100% >= 85% high watermark),
        // so PressureGate evicts one 2048-cell warm session (leaving 1 warm + D = 3072 allocated, 2048 free).
        let mut s_d = engine.new_session().expect("session D");
        engine
            .reset_for_request(&mut s_d, prompt_d.len(), Some(decode_steps), false)
            .unwrap();
        assert_eq!(engine.warm_idle_len(), 1);
        assert_eq!(engine.pool_free_cells(), 2_048);
        ExecutorOps::prefill(&mut engine, &mut s_d, &prompt_d).unwrap();
        let mut gd = greedy_gen(&bundle, 2);
        let _ = ExecutorOps::decode(&mut engine, &mut s_d, &mut gd).unwrap();
        let vram_before_cancel = engine
            .step_ref()
            .device_ref()
            .free_device_bytes()
            .expect("cuMemGetInfo before cancel");
        engine
            .park_idle_session(&mut s_d, ParkReason::Cancelled, &AtomicBool::new(true))
            .unwrap();
        let vram_after_cancel = engine
            .step_ref()
            .device_ref()
            .free_device_bytes()
            .expect("cuMemGetInfo after cancel");
        let cancel_reclaimed_bytes = vram_after_cancel.saturating_sub(vram_before_cancel);
        assert_eq!(engine.pool_free_cells(), 3_072);
        assert!(
            cancel_reclaimed_bytes >= 48 * 1024 * 1024,
            "cancelling 1024-cell Raon1Part (~58.8 MiB) must physically return >= 48 MiB VRAM via cuMemGetInfo; got {cancel_reclaimed_bytes} B"
        );

        // 3. Pressure admission of Session C (2560 tokens -> 3072 cells) pushes 2048 + 3072 = 5120
        // (100% >= 85% high watermark), forcing physical eviction of the second warm session too!
        let mut s_c = engine.new_session().expect("session C");
        engine
            .reset_for_request(&mut s_c, prompt_c.len(), Some(decode_steps), false)
            .expect("Session C must succeed via automatic physical eviction of A & B");
        assert_eq!(engine.warm_idle_len(), 0);
        assert_eq!(engine.pool_free_cells(), ceiling - 3_072);
        let vram_during_c = engine
            .step_ref()
            .device_ref()
            .free_device_bytes()
            .expect("cuMemGetInfo during C");
        assert!(
            vram_during_c > vram_with_two_warm + 40 * 1024 * 1024,
            "evicting two 2048-cell Raon1Parts (~133.3 MiB) to fit one 3072-cell part (~74.7 MiB) must yield >40 MiB net higher free VRAM; warm={vram_with_two_warm} during_c={vram_during_c}"
        );
        let tel_after_evict = ExecutorOps::session_park_telemetry_arc(&engine)
            .expect("park telemetry")
            .snapshot();
        assert!(tel_after_evict.park_memory_pressure >= 2);
        assert!(tel_after_evict.reclaim_count_total >= 3);
        assert!(
            tel_after_evict.parked_blocks_nvme > 0,
            "evicted single-plane MLA blocks must spill to NVMe: {tel_after_evict:?}"
        );

        ExecutorOps::prefill(&mut engine, &mut s_c, &prompt_c).unwrap();
        let mut gc = greedy_gen(&bundle, decode_steps);
        let mut got_c = Vec::new();
        while got_c.len() < decode_steps as usize {
            let b = ExecutorOps::decode(&mut engine, &mut s_c, &mut gc).unwrap();
            got_c.extend_from_slice(&b.tokens);
            if b.finish.is_some() {
                break;
            }
        }
        assert_eq!(
            got_c, ref_c,
            "Session C exact parity after reclaiming A & B"
        );
        engine
            .park_idle_session(&mut s_c, ParkReason::Cancelled, &AtomicBool::new(true))
            .unwrap();
        assert_eq!(engine.pool_free_cells(), ceiling);
        let vram_all_reclaimed = engine
            .step_ref()
            .device_ref()
            .free_device_bytes()
            .expect("cuMemGetInfo all reclaimed");
        let two_part_reclaimed_bytes = vram_all_reclaimed.saturating_sub(vram_with_two_warm);
        assert!(
            two_part_reclaimed_bytes >= 110 * 1024 * 1024,
            "evicting two 2048-cell Raon1Parts (~133.3 MiB) must return >= 110 MiB physical VRAM via cuMemGetInfo; got {two_part_reclaimed_bytes} B"
        );

        // 4. Cold NVMe restore of BOTH Session A & Session B into fresh Raon1Parts + safe CUDA
        // Graph recapture + interleaved Turn 2 exact parity!
        let mut prompt_a2 = hist_a1.clone();
        prompt_a2.extend_from_slice(&followup_a);
        let mut prompt_b2 = hist_b1.clone();
        prompt_b2.extend_from_slice(&followup_b);

        engine
            .reset_for_request(&mut s_a, prompt_a2.len(), Some(decode_steps), true)
            .unwrap();
        let restored_a =
            ExecutorOps::restore_prefix_under(&mut engine, &mut s_a, &prompt_a2, hist_a1.len())
                .expect("cold NVMe restore Session A");
        assert_eq!(restored_a, hist_a1.len());

        engine
            .reset_for_request(&mut s_b, prompt_b2.len(), Some(decode_steps), true)
            .unwrap();
        let restored_b =
            ExecutorOps::restore_prefix_under(&mut engine, &mut s_b, &prompt_b2, hist_b1.len())
                .expect("cold NVMe restore Session B");
        assert_eq!(restored_b, hist_b1.len());

        let tel_after_restore = ExecutorOps::session_park_telemetry_arc(&engine)
            .expect("park telemetry")
            .snapshot();
        assert!(
            tel_after_restore.restore_count_nvme > 0,
            "Turn 2 restores must promote single-plane MLA blocks from NVMe: {tel_after_restore:?}"
        );

        ExecutorOps::prefill(&mut engine, &mut s_a, &prompt_a2[restored_a..]).unwrap();
        ExecutorOps::prefill(&mut engine, &mut s_b, &prompt_b2[restored_b..]).unwrap();
        let (mut ga2, mut gb2) = (
            greedy_gen(&bundle, decode_steps),
            greedy_gen(&bundle, decode_steps),
        );
        let (mut got_a2, mut got_b2) = (Vec::new(), Vec::new());
        while got_a2.len() < decode_steps as usize || got_b2.len() < decode_steps as usize {
            let batches = ExecutorOps::decode_window(
                &mut engine,
                &mut [&mut s_a, &mut s_b],
                &mut [&mut ga2, &mut gb2],
            )
            .expect("Turn 2 decode_window");
            got_a2.extend_from_slice(&batches[0].as_ref().expect("row A2").tokens);
            got_b2.extend_from_slice(&batches[1].as_ref().expect("row B2").tokens);
        }
        assert!(
            engine.step_ref().device_ref().token_step_replayed(),
            "Turn 2 decode on freshly restored Raon1Parts must safely recapture and replay CUDA Graphs"
        );
        assert_eq!(
            got_a2, ref_a2,
            "Session A Turn 2 output after cold NVMe restore + graph recapture must match solo golden"
        );
        assert_eq!(
            got_b2, ref_b2,
            "Session B Turn 2 output after cold NVMe restore + graph recapture must match solo golden"
        );

        eprintln!(
            "raon1 r4 gate PASS: cancel_reclaimed_mib={:.2} two_part_reclaimed_mib={:.2} reclaim_count_total={} park_memory_pressure={} reclaimed_cells_total={} nvme_blocks_parked={} nvme_blocks_restored={} post_decode_hits={} graph_replayed={}",
            cancel_reclaimed_bytes as f64 / (1024.0 * 1024.0),
            two_part_reclaimed_bytes as f64 / (1024.0 * 1024.0),
            tel_after_restore.reclaim_count_total,
            tel_after_restore.park_memory_pressure,
            tel_after_restore.reclaimed_cells_total,
            tel_after_evict.parked_blocks_nvme,
            tel_after_restore.restore_count_nvme,
            tel_after_restore.anchor_hits_post_decode,
            engine.step_ref().device_ref().token_step_replayed(),
        );

        engine.step_mut().clear_park_anchors_for_test();
        let _ = std::fs::remove_dir_all(&spill_dir);
    }

    fn run_solo_greedy(
        engine: &mut PooledSessions<PooledStepHost<Raon1Device>>,
        s: &mut PooledSession<crate::family::raon::raon1::cuda::Raon1Part>,
        bundle: &TokenizerBundle,
        chunks: &[&[u32]],
        decode_steps: u32,
    ) -> Vec<u32> {
        let total_len: usize = chunks.iter().map(|c| c.len()).sum();
        engine
            .reset_for_request(s, total_len, Some(decode_steps), false)
            .expect("solo reset");
        for chunk in chunks {
            if !chunk.is_empty() {
                ExecutorOps::prefill(engine, s, chunk).expect("solo prefill");
            }
        }
        let mut g = greedy_gen(bundle, decode_steps);
        let mut out = Vec::new();
        while out.len() < decode_steps as usize {
            let b = ExecutorOps::decode(engine, s, &mut g).expect("solo decode");
            out.extend_from_slice(&b.tokens);
            if b.finish.is_some() {
                break;
            }
        }
        assert!(!out.is_empty(), "solo decode must produce >= 1 token");
        engine
            .park_idle_session(s, ParkReason::Cancelled, &AtomicBool::new(true))
            .expect("solo reclaim");
        out
    }

    fn decode_exact_steps(
        engine: &mut PooledSessions<PooledStepHost<Raon1Device>>,
        s: &mut PooledSession<crate::family::raon::raon1::cuda::Raon1Part>,
        bundle: &TokenizerBundle,
        decode_steps: u32,
    ) -> Vec<u32> {
        let mut g = greedy_gen(bundle, decode_steps);
        let mut out = Vec::new();
        while out.len() < decode_steps as usize {
            let b = ExecutorOps::decode(engine, s, &mut g).expect("decode");
            out.extend_from_slice(&b.tokens);
            if b.finish.is_some() {
                break;
            }
        }
        out
    }

    fn percentile_ms(samples: &[f64], pct: f64) -> f64 {
        if samples.is_empty() {
            return 0.0;
        }
        let mut sorted = samples.to_vec();
        sorted.sort_by(f64::total_cmp);
        let idx = (((sorted.len() - 1) as f64) * pct / 100.0).round() as usize;
        sorted[idx.min(sorted.len() - 1)]
    }

    #[test]
    #[ignore = "needs RAON_Q4_KM and an RTX 3090-class CUDA device; run with --ignored"]
    fn cuda_raon1_r5_semantic_anchors_think_strip_defer_materialize_branch_and_corrupt_fallback() {
        use crate::sched::job::PrefixSource;

        let path = PathBuf::from(
            std::env::var("RAON_Q4_KM").expect("RAON_Q4_KM names the Raon-1 Q4_K_M GGUF file"),
        );
        assert!(
            device_present(
                "cuda_raon1_r5_semantic_anchors_think_strip_defer_materialize_branch_and_corrupt_fallback"
            ),
            "needs a CUDA device"
        );
        let bundle =
            crate::tokenizer::gguf::bundle_from_gguf_for(&path, crate::family::RAON1_PROTOCOL)
                .expect("load Raon-1 tokenizer from GGUF");
        let eos = bundle.eos_token_ids().to_vec();
        let vocab = usize::try_from(bundle.vocab_size()).expect("vocab fits usize");
        let text_identity = *bundle.identity();

        let ceiling = 5_120usize;
        let decode_steps = 8u32;
        let cancel_false = AtomicBool::new(false);

        // Prompts with exact block-aligned Root (257 => 256 fed = 2 full blocks + 0 tail),
        // non-block-aligned TurnPreThink (537 => 536 fed = 4 full blocks + 24 tail rows),
        // non-block-aligned Fork (449 => 448 fed = 3 full blocks + 64 tail rows),
        // <think>-stripped Turn 2, warm-grown Turn 2B, and divergent Root/Fork branches.
        let root = make_prompt(13, 257);
        let mut prompt_t1 = root.clone();
        prompt_t1.extend_from_slice(&make_prompt(29, 280)); // len 537
        let mut prompt_t2_strip = prompt_t1.clone();
        prompt_t2_strip.extend_from_slice(&make_prompt(41, 96)); // len 633
        let mut prompt_t2_grow = prompt_t1.clone();
        prompt_t2_grow.extend_from_slice(&make_prompt(59, 640)); // len 1,177 (>1024 -> grow_part)
        let mut fork_prefix = root.clone();
        fork_prefix.extend_from_slice(&make_prompt(73, 192)); // len 449
        let mut fork_child_0 = fork_prefix.clone();
        fork_child_0.extend_from_slice(&make_prompt(89, 80));
        let mut fork_child_1 = fork_prefix.clone();
        fork_child_1.extend_from_slice(&make_prompt(97, 80));
        let root_branches: Vec<Vec<u32>> = (0..3u32)
            .map(|k| {
                let mut p = root.clone();
                p.extend_from_slice(&make_prompt(113 + k * 19, 160));
                p
            })
            .collect();

        let spill_dir = std::env::var("FIFI_RAON_R5_NVME_DIR")
            .map(PathBuf::from)
            .unwrap_or_else(|_| temp_spill_dir("r5-gate"));
        ensure_owner_only_dir(&spill_dir);

        let (ref_t1, ref_t2_strip, ref_t2_grow, ref_fork_0, ref_fork_1, ref_branches);
        {
            let model = Raon1Device::load_pooled(&path, Some(ceiling), &mut |_| {})
                .expect("load_pooled Raon-1 R5");
            assert_eq!(model.ceiling_cells(), ceiling);
            let header = model.weights_header().clone();
            let pos_enc = model.position_encoding();
            let shape = model.snapshot_shape();

            let park_cfg = SessionParkConfig {
                session_park: true,
                park_mode: Some(SessionParkMode::Auto),
                semantic_anchors: true,
                max_entries: 8,
                gdn_budget_bytes: 512 * 1024 * 1024,
                // Keep <= 4 single-plane blocks in HostRAM so older blocks spill to NVMe.
                park_budget_bytes: 4 * 147_456,
                nvme_dir: Some(spill_dir.clone()),
                nvme_max_bytes: Some(256 * 1024 * 1024),
                ..SessionParkConfig::default()
            };
            let park = {
                let io = model.shortlist_io();
                let (state, _) = model.step_state();
                Some(
                    SessionParkStore::from_step_state_config(
                        io.ctx,
                        state,
                        &header,
                        &text_identity,
                        &pos_enc,
                        park_cfg,
                    )
                    .expect("open R5 SessionParkStore"),
                )
            };
            let (mut engine, mut s_a) = finish_pooled_step_host(
                model,
                eos.clone(),
                vocab,
                CHUNK,
                4,
                false,
                shape,
                StoreLimits {
                    roots: 0,
                    entries: 0,
                },
                None,
                park,
            )
            .expect("build pooled Raon-1 R5 engine");

            assert!(ExecutorOps::session_parking_armed(&engine));
            assert!(ExecutorOps::semantic_anchors_armed(&engine));
            let tel = ExecutorOps::session_park_telemetry_arc(&engine).expect("r5 telemetry");

            // Phase 0: Cold solo goldens using matched save-point chunk boundaries so grouped MoE
            // chunk tiling matches the save/restore path bit-for-bit without touching the store.
            ref_t1 = run_solo_greedy(
                &mut engine,
                &mut s_a,
                &bundle,
                &[&root, &prompt_t1[root.len()..]],
                decode_steps,
            );
            ref_t2_strip = run_solo_greedy(
                &mut engine,
                &mut s_a,
                &bundle,
                &[
                    &root,
                    &prompt_t1[root.len()..],
                    &prompt_t2_strip[prompt_t1.len()..],
                ],
                decode_steps,
            );
            ref_t2_grow = run_solo_greedy(
                &mut engine,
                &mut s_a,
                &bundle,
                &[
                    &root,
                    &prompt_t1[root.len()..],
                    &prompt_t2_grow[prompt_t1.len()..],
                ],
                decode_steps,
            );
            ref_fork_0 = run_solo_greedy(
                &mut engine,
                &mut s_a,
                &bundle,
                &[
                    &root,
                    &fork_prefix[root.len()..],
                    &fork_child_0[fork_prefix.len()..],
                ],
                decode_steps,
            );
            ref_fork_1 = run_solo_greedy(
                &mut engine,
                &mut s_a,
                &bundle,
                &[
                    &root,
                    &fork_prefix[root.len()..],
                    &fork_child_1[fork_prefix.len()..],
                ],
                decode_steps,
            );
            ref_branches = root_branches
                .iter()
                .map(|p| {
                    run_solo_greedy(
                        &mut engine,
                        &mut s_a,
                        &bundle,
                        &[&root, &p[root.len()..]],
                        decode_steps,
                    )
                })
                .collect::<Vec<_>>();
            // Also compute matched golden for corrupt-TurnPreThink fallback -> Root + tail.
            let ref_t2_strip_from_root = run_solo_greedy(
                &mut engine,
                &mut s_a,
                &bundle,
                &[&root, &prompt_t2_strip[root.len()..]],
                decode_steps,
            );
            engine.step_mut().clear_park_anchors_for_test();
            assert_eq!(engine.pool_free_cells(), ceiling);

            // Phase 1: Root (Full -> 14 blocks) + TurnPreThink (Auto DeferBlocks -> 0 new blocks,
            // 18 DeltaNet buffers + 24 tail rows only) + CUDA Graph capture + warm idle park.
            engine
                .reset_for_request(&mut s_a, prompt_t1.len(), Some(decode_steps), true)
                .unwrap();
            ExecutorOps::prefill(&mut engine, &mut s_a, &root).unwrap();
            assert!(
                engine
                    .save_semantic_anchor(&s_a, &root, AnchorKind::Root, &cancel_false)
                    .unwrap()
            );
            let writes_after_root = tel.snapshot().block_writes_total;
            assert_eq!(writes_after_root, 14, "Root must export all 2x7 MLA blocks");

            ExecutorOps::prefill(&mut engine, &mut s_a, &prompt_t1[root.len()..]).unwrap();
            assert!(
                engine
                    .save_semantic_anchor(&s_a, &prompt_t1, AnchorKind::TurnPreThink, &cancel_false)
                    .unwrap()
            );
            let snap_after_defer = tel.snapshot();
            assert_eq!(
                snap_after_defer.block_writes_total, writes_after_root,
                "Auto TurnPreThink without pressure must defer blocks 2..4 (0 new block writes)"
            );
            assert!(
                snap_after_defer.block_dedup_reused_total >= 14,
                "TurnPreThink must dedup-reuse Root blocks 0..2: {snap_after_defer:?}"
            );
            let got_t1 = decode_exact_steps(&mut engine, &mut s_a, &bundle, decode_steps);
            assert_eq!(got_t1, ref_t1, "Turn 1 greedy parity");
            assert!(
                engine.step_ref().device_ref().token_step_replayed(),
                "Turn 1 must capture and replay single-token CUDA graphs"
            );
            engine
                .park_idle_session(&mut s_a, ParkReason::IdleTurnEnd, &cancel_false)
                .unwrap();
            assert_eq!(engine.warm_idle_len(), 1);

            // Phase 2: Warm-VRAM <think>-stripped Turn 2 restores TurnPreThink with skip_blocks=4
            // (PrefixSource::Device, zero MLA block H2D) and replays CUDA graphs in-place.
            engine
                .reset_for_request(&mut s_a, prompt_t2_strip.len(), Some(decode_steps), true)
                .unwrap();
            let restored_strip =
                ExecutorOps::restore_prefix(&mut engine, &mut s_a, &prompt_t2_strip)
                    .expect("warm skip TurnPreThink restore");
            assert_eq!(restored_strip, prompt_t1.len());
            let rep_strip = ExecutorOps::prefix_report(&engine).expect("prefix report warm strip");
            assert_eq!(
                rep_strip.tier.source,
                PrefixSource::Device,
                "warm-VRAM skip_blocks TurnPreThink restore must report PrefixSource::Device: {rep_strip:?}"
            );
            assert!(tel.snapshot().anchor_hits_turn_pre_think >= 1);
            ExecutorOps::prefill(&mut engine, &mut s_a, &prompt_t2_strip[restored_strip..])
                .unwrap();
            let got_t2_strip = decode_exact_steps(&mut engine, &mut s_a, &bundle, decode_steps);
            assert_eq!(
                got_t2_strip, ref_t2_strip,
                "<think>-stripped Turn 2 after warm-VRAM skip_blocks restore must match cold golden"
            );
            assert!(
                engine.step_ref().device_ref().token_step_replayed(),
                "Turn 2 must replay single-token CUDA graphs in-place after warm skip restore"
            );

            // Phase 3: Live-owner deferred-block materialization + sibling grow_part + Fork & Root
            // multi-subagent fan-out. Session A still owns deferred blocks 2..4 of TurnPreThink!
            let mut s_b = engine.new_session().expect("session B");
            engine
                .reset_for_request(&mut s_b, prompt_t2_grow.len(), Some(decode_steps), true)
                .unwrap();
            let restored_grow = ExecutorOps::restore_prefix(&mut engine, &mut s_b, &prompt_t2_grow)
                .expect("live-owner materialize + restore TurnPreThink into B");
            assert_eq!(restored_grow, prompt_t1.len());
            assert!(
                tel.snapshot().block_writes_total >= writes_after_root + 14,
                "restoring deferred TurnPreThink into sibling B must materialize blocks 2..4 from live A"
            );
            ExecutorOps::prefill(&mut engine, &mut s_b, &prompt_t2_grow[restored_grow..]).unwrap();
            let got_t2_grow = decode_exact_steps(&mut engine, &mut s_b, &bundle, decode_steps);
            assert_eq!(
                got_t2_grow, ref_t2_grow,
                "sibling B after live-owner materialization + 2048-cell growth must match cold golden"
            );

            // Park A and B cleanly, then save AnchorKind::Fork (449 tokens -> Full) and verify
            // 2 Fork children + 3 concurrent Root subagents match cold goldens bit-identically.
            engine
                .park_idle_session(&mut s_a, ParkReason::Cancelled, &AtomicBool::new(true))
                .unwrap();
            engine
                .park_idle_session(&mut s_b, ParkReason::Cancelled, &AtomicBool::new(true))
                .unwrap();

            engine
                .reset_for_request(&mut s_a, fork_prefix.len(), Some(decode_steps), true)
                .unwrap();
            let r_fork_base = ExecutorOps::restore_prefix(&mut engine, &mut s_a, &fork_prefix)
                .expect("restore Root before Fork");
            assert_eq!(r_fork_base, root.len());
            ExecutorOps::prefill(&mut engine, &mut s_a, &fork_prefix[r_fork_base..]).unwrap();
            assert!(
                engine
                    .save_semantic_anchor(&s_a, &fork_prefix, AnchorKind::Fork, &cancel_false)
                    .unwrap()
            );
            engine
                .park_idle_session(&mut s_a, ParkReason::Cancelled, &AtomicBool::new(true))
                .unwrap();

            for (idx, (child_prompt, want)) in
                [(&fork_child_0, &ref_fork_0), (&fork_child_1, &ref_fork_1)]
                    .into_iter()
                    .enumerate()
            {
                engine
                    .reset_for_request(&mut s_a, child_prompt.len(), Some(decode_steps), true)
                    .unwrap();
                let r = ExecutorOps::restore_prefix(&mut engine, &mut s_a, child_prompt)
                    .expect("restore Fork");
                assert_eq!(
                    r,
                    fork_prefix.len(),
                    "Fork child {idx} must hit Fork anchor"
                );
                ExecutorOps::prefill(&mut engine, &mut s_a, &child_prompt[r..]).unwrap();
                let got = decode_exact_steps(&mut engine, &mut s_a, &bundle, decode_steps);
                assert_eq!(&got, want, "Fork child {idx} exact greedy parity");
                engine
                    .park_idle_session(&mut s_a, ParkReason::Cancelled, &AtomicBool::new(true))
                    .unwrap();
            }
            assert!(tel.snapshot().anchor_hits_fork >= 2);

            let mut s_c = engine.new_session().expect("session C");
            let mut branch_sessions = [&mut s_a, &mut s_b, &mut s_c];
            for (k, sess) in branch_sessions.iter_mut().enumerate() {
                let bp = &root_branches[k];
                engine
                    .reset_for_request(sess, bp.len(), Some(decode_steps), true)
                    .unwrap();
                let r = ExecutorOps::restore_prefix(&mut engine, sess, bp).expect("restore Root");
                assert_eq!(r, root.len(), "Root subagent {k} must hit Root anchor");
                ExecutorOps::prefill(&mut engine, sess, &bp[r..]).unwrap();
            }
            let (mut g0, mut g1, mut g2) = (
                greedy_gen(&bundle, decode_steps),
                greedy_gen(&bundle, decode_steps),
                greedy_gen(&bundle, decode_steps),
            );
            let mut branch_outs = [Vec::new(), Vec::new(), Vec::new()];
            while branch_outs.iter().any(|o| o.len() < decode_steps as usize) {
                let batches = ExecutorOps::decode_window(
                    &mut engine,
                    &mut branch_sessions,
                    &mut [&mut g0, &mut g1, &mut g2],
                )
                .expect("3-subagent decode_window");
                for (k, batch) in batches.into_iter().enumerate() {
                    let b = batch.expect("subagent decode batch");
                    branch_outs[k].extend_from_slice(&b.tokens);
                }
            }
            for (k, got) in branch_outs.iter().enumerate() {
                assert_eq!(
                    got, &ref_branches[k],
                    "Root subagent {k} exact greedy parity"
                );
            }
            for sess in branch_sessions {
                engine
                    .park_idle_session(sess, ParkReason::Cancelled, &AtomicBool::new(true))
                    .unwrap();
            }
            assert!(tel.snapshot().anchor_hits_root >= 3);
            assert_eq!(engine.pool_free_cells(), ceiling);

            // Phase 4: Cold NVMe restore of TurnPreThink + targeted NVMe corruption on TurnPreThink
            // non-Root block (min_block_idx=2) -> automatic eviction & exact fallback to Root!
            let nvme_before_cold = tel.snapshot().restore_count_nvme;
            engine
                .reset_for_request(&mut s_a, prompt_t2_strip.len(), Some(decode_steps), true)
                .unwrap();
            let restored_nvme =
                ExecutorOps::restore_prefix(&mut engine, &mut s_a, &prompt_t2_strip)
                    .expect("cold NVMe TurnPreThink restore");
            assert_eq!(restored_nvme, prompt_t1.len());
            assert!(
                tel.snapshot().restore_count_nvme > nvme_before_cold,
                "cold restore must promote single-plane MLA blocks from NVMe"
            );
            let rep_nvme = ExecutorOps::prefix_report(&engine).expect("nvme prefix report");
            assert_eq!(rep_nvme.tier.source, PrefixSource::Disk);
            ExecutorOps::prefill(&mut engine, &mut s_a, &prompt_t2_strip[restored_nvme..]).unwrap();
            let got_nvme = decode_exact_steps(&mut engine, &mut s_a, &bundle, decode_steps);
            assert_eq!(got_nvme, ref_t2_strip, "cold NVMe TurnPreThink parity");
            engine
                .park_idle_session(&mut s_a, ParkReason::Cancelled, &AtomicBool::new(true))
                .unwrap();

            assert!(
                engine
                    .step_mut()
                    .corrupt_park_nvme_block_for_test(&prompt_t1, 2),
                "expected TurnPreThink non-Root block on NVMe to corrupt"
            );
            engine
                .reset_for_request(&mut s_a, prompt_t2_strip.len(), Some(decode_steps), true)
                .unwrap();
            let restored_fb = ExecutorOps::restore_prefix(&mut engine, &mut s_a, &prompt_t2_strip)
                .expect("corrupt TurnPreThink must fall back cleanly to Root");
            assert_eq!(
                restored_fb,
                root.len(),
                "corrupted TurnPreThink must evict and fall back to intact Root"
            );
            ExecutorOps::prefill(&mut engine, &mut s_a, &prompt_t2_strip[restored_fb..]).unwrap();
            let got_fb = decode_exact_steps(&mut engine, &mut s_a, &bundle, decode_steps);
            assert_eq!(
                got_fb, ref_t2_strip_from_root,
                "fallback continuation after corrupt NVMe block rejection must match matched-chunk Root golden"
            );

            let snap_end = tel.snapshot();
            eprintln!(
                "raon1 r5 gate phases 1-4 PASS: root_hits={} tpt_hits={} fork_hits={} dedup_reused={} nvme_parked={} nvme_restored={} graph_replayed={}",
                snap_end.anchor_hits_root,
                snap_end.anchor_hits_turn_pre_think,
                snap_end.anchor_hits_fork,
                snap_end.block_dedup_reused_total,
                snap_end.parked_blocks_nvme,
                snap_end.restore_count_nvme,
                engine.step_ref().device_ref().token_step_replayed(),
            );
            engine.step_mut().clear_park_anchors_for_test();
        }

        // Phase 5: R5 + step-state-v2 NVMe kv_cache composition + cross-restart durability.
        // Do not pre-create `kv_disk_dir` so `open_gguf_host_store_disk` creates it owner-only (0700).
        let kv_disk_dir = std::env::temp_dir().join(format!(
            "fifi-raon-r5-kv-disk-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        let park_comp_dir = temp_spill_dir("r5-park-comp");
        let kv_settings = KvCacheSettings {
            enabled: Some(true),
            dir: Some(kv_disk_dir.clone()),
            quota_bytes: Some(2 * 1024 * 1024 * 1024),
        };
        let open_composed = |park_dir: &Path| {
            let model = Raon1Device::load_pooled(&path, Some(ceiling), &mut |_| {})
                .expect("load_pooled Raon-1 R5+kv_cache");
            let header = model.weights_header().clone();
            let pos_enc = model.position_encoding();
            let shape = model.snapshot_shape();
            let slots = POOLED_PREFIX_LIMITS.roots + POOLED_PREFIX_LIMITS.entries;
            let disk = open_gguf_host_store_disk(
                "raon1",
                "raon1",
                "step.raon1",
                Some(&kv_settings),
                true,
                &path,
                &header,
                &text_identity,
                &shape,
                &pos_enc,
                format!(
                    "raon1-cuda-f16-mla; {}",
                    crate::kernels::cuda::numeric_switches()
                ),
                slots,
            )
            .expect("open step-state-v2 disk tier");
            assert!(disk.is_some(), "step-state-v2 disk tier must open");
            let park_cfg = SessionParkConfig {
                session_park: true,
                park_mode: Some(SessionParkMode::Auto),
                semantic_anchors: true,
                max_entries: 8,
                gdn_budget_bytes: 512 * 1024 * 1024,
                park_budget_bytes: 64 * 1024 * 1024,
                nvme_dir: Some(park_dir.to_path_buf()),
                nvme_max_bytes: Some(256 * 1024 * 1024),
                ..SessionParkConfig::default()
            };
            let park = {
                let io = model.shortlist_io();
                let (state, _) = model.step_state();
                Some(
                    SessionParkStore::from_step_state_config(
                        io.ctx,
                        state,
                        &header,
                        &text_identity,
                        &pos_enc,
                        park_cfg,
                    )
                    .expect("open composed R5 SessionParkStore"),
                )
            };
            finish_pooled_step_host(
                model,
                eos.clone(),
                vocab,
                CHUNK,
                2,
                false,
                shape,
                POOLED_PREFIX_LIMITS,
                disk,
                park,
            )
            .expect("build composed R5+kv_cache pooled engine")
        };

        // Run 1: save R5 Root + TurnPreThink AND durable step-state-v2 Tip (>= MIN_POSITIONS=1024),
        // decode 4 <think> tokens, drain to NVMe, and verify in-process <think>-strip hits R5
        // TurnPreThink while durable step-state-v2 checkpoint persists for restart recovery.
        let mut phase5_t1 = root.clone();
        phase5_t1.extend_from_slice(&make_prompt(151, 896)); // len 1,153 (1,152 fed >= 1024)
        let mut phase5_t2_strip = phase5_t1.clone();
        phase5_t2_strip.extend_from_slice(&make_prompt(163, 96));
        let ref_phase5_t2;
        {
            let (mut engine, mut s1) = open_composed(&park_comp_dir);
            assert!(ExecutorOps::has_disk_tier(&engine));
            assert!(ExecutorOps::session_parking_armed(&engine));
            assert!(ExecutorOps::semantic_anchors_armed(&engine));
            let tel = ExecutorOps::session_park_telemetry_arc(&engine).expect("tel");

            ref_phase5_t2 = run_solo_greedy(
                &mut engine,
                &mut s1,
                &bundle,
                &[
                    &root,
                    &phase5_t1[root.len()..],
                    &phase5_t2_strip[phase5_t1.len()..],
                ],
                decode_steps,
            );
            engine.step_mut().clear_park_anchors_for_test();

            engine
                .reset_for_request(&mut s1, phase5_t1.len(), Some(decode_steps), true)
                .unwrap();
            ExecutorOps::prefill(&mut engine, &mut s1, &root).unwrap();
            assert!(
                engine
                    .save_semantic_anchor(&s1, &root, AnchorKind::Root, &cancel_false)
                    .unwrap()
            );
            ExecutorOps::prefill(&mut engine, &mut s1, &phase5_t1[root.len()..]).unwrap();
            assert!(
                engine
                    .save_semantic_anchor(&s1, &phase5_t1, AnchorKind::TurnPreThink, &cancel_false)
                    .unwrap()
            );
            assert!(ExecutorOps::save_prefix(&mut engine, &s1, &phase5_t1, SaveKind::Tip).unwrap());
            // Decode 4 <think> tokens so Turn 1 exact_history diverges after TurnPreThink.
            let _ = decode_exact_steps(&mut engine, &mut s1, &bundle, 4);
            ExecutorOps::background_drain(&mut engine);

            // In-process <think>-stripped turn hits R5 TurnPreThink cleanly.
            engine
                .park_idle_session(&mut s1, ParkReason::IdleTurnEnd, &cancel_false)
                .unwrap();
            engine
                .reset_for_request(&mut s1, phase5_t2_strip.len(), Some(decode_steps), true)
                .unwrap();
            let r_inproc =
                ExecutorOps::restore_prefix(&mut engine, &mut s1, &phase5_t2_strip).unwrap();
            assert_eq!(r_inproc, phase5_t1.len());
            assert!(tel.snapshot().anchor_hits_turn_pre_think >= 1);
            ExecutorOps::prefill(&mut engine, &mut s1, &phase5_t2_strip[r_inproc..]).unwrap();
            let got_inproc = decode_exact_steps(&mut engine, &mut s1, &bundle, decode_steps);
            assert_eq!(got_inproc, ref_phase5_t2);
            engine.step_mut().clear_park_anchors_for_test();
        }

        // Run 2 (simulated server restart): empty R5 park store, same kv_cache dir -> falls back
        // to durable step-state-v2 NVMe checkpoint with exact greedy parity.
        {
            let restart_park_dir = temp_spill_dir("r5-park-restart");
            let (mut engine, mut s1) = open_composed(&restart_park_dir);
            engine
                .reset_for_request(&mut s1, phase5_t2_strip.len(), Some(decode_steps), true)
                .unwrap();
            let r_restart =
                ExecutorOps::restore_prefix(&mut engine, &mut s1, &phase5_t2_strip).unwrap();
            assert_eq!(
                r_restart,
                phase5_t1.len(),
                "after restart with empty R5 RAM, Auto+R5+kv_cache must restore from step-state-v2 NVMe"
            );
            let rep_restart = ExecutorOps::prefix_report(&engine).expect("restart prefix report");
            assert_eq!(rep_restart.tier.source, PrefixSource::Disk);
            ExecutorOps::prefill(&mut engine, &mut s1, &phase5_t2_strip[r_restart..]).unwrap();
            let got_restart = decode_exact_steps(&mut engine, &mut s1, &bundle, decode_steps);
            assert_eq!(
                got_restart, ref_phase5_t2,
                "cross-restart step-state-v2 NVMe fallback under R5+Auto must match cold golden"
            );
            engine.step_mut().clear_park_anchors_for_test();
            let _ = std::fs::remove_dir_all(&restart_park_dir);
        }

        eprintln!(
            "raon1 r5 gate PASS (all 5 phases including R5+step-state-v2 restart composition)"
        );
        let _ = std::fs::remove_dir_all(&spill_dir);
        let _ = std::fs::remove_dir_all(&kv_disk_dir);
        let _ = std::fs::remove_dir_all(&park_comp_dir);
    }

    #[test]
    #[ignore = "needs RAON_Q4_KM and an RTX 3090-class CUDA device; run with --ignored"]
    fn cuda_raon1_r5_long_context_multi_turn_nvme_and_concurrent_itl_qual() {
        use crate::sched::job::PrefixSource;
        use std::time::Instant;

        let path = PathBuf::from(
            std::env::var("RAON_Q4_KM").expect("RAON_Q4_KM names the Raon-1 Q4_K_M GGUF file"),
        );
        assert!(
            device_present("cuda_raon1_r5_long_context_multi_turn_nvme_and_concurrent_itl_qual"),
            "needs a CUDA device"
        );
        let ctx_tokens: usize = std::env::var("FIFI_RAON_R5_CTX_TOKENS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(8_192);
        let root_tokens: usize = std::env::var("FIFI_RAON_R5_ROOT_TOKENS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or_else(|| 4_096.min(ctx_tokens / 2));
        assert!(
            ctx_tokens >= 2_048 && root_tokens >= 256 && root_tokens < ctx_tokens,
            "invalid ctx_tokens={ctx_tokens} root_tokens={root_tokens}"
        );

        let bundle =
            crate::tokenizer::gguf::bundle_from_gguf_for(&path, crate::family::RAON1_PROTOCOL)
                .expect("load Raon-1 tokenizer from GGUF");
        let eos = bundle.eos_token_ids().to_vec();
        let vocab = usize::try_from(bundle.vocab_size()).expect("vocab fits usize");
        let text_identity = *bundle.identity();

        let decode_steps = 16u32;
        let sibling_decode_steps = 64u32;
        let cancel_false = AtomicBool::new(false);
        // Size the pool ceiling so `ctx_tokens` stays below Auto mode's 85% high watermark during
        // the warm-VRAM skip_blocks phase (~75% utilization), leaving headroom for sibling A too.
        let ceiling = (ctx_tokens.saturating_mul(100) / 75)
            .max(ctx_tokens + 3_072)
            .div_ceil(1_024)
            * 1_024;

        let spill_dir = std::env::var("FIFI_RAON_R5_NVME_DIR")
            .map(PathBuf::from)
            .unwrap_or_else(|_| temp_spill_dir("r5-long"));
        ensure_owner_only_dir(&spill_dir);

        let model = Raon1Device::load_pooled(&path, Some(ceiling), &mut |_| {})
            .expect("load_pooled Raon-1 R5 long");
        let header = model.weights_header().clone();
        let pos_enc = model.position_encoding();
        let shape = model.snapshot_shape();

        // Keep HostRAM block budget small (~2 MiB = 14 single-plane blocks) so long-context
        // single-plane MLA blocks spill cleanly to Samsung 990 PRO NVMe on materialization/eviction.
        let park_cfg = SessionParkConfig {
            session_park: true,
            park_mode: Some(SessionParkMode::Auto),
            semantic_anchors: true,
            max_entries: 8,
            gdn_budget_bytes: 512 * 1024 * 1024,
            park_budget_bytes: 16 * 147_456,
            nvme_dir: Some(spill_dir.clone()),
            nvme_max_bytes: Some(4 * 1024 * 1024 * 1024),
            ..SessionParkConfig::default()
        };
        let park = {
            let io = model.shortlist_io();
            let (state, _) = model.step_state();
            Some(
                SessionParkStore::from_step_state_config(
                    io.ctx,
                    state,
                    &header,
                    &text_identity,
                    &pos_enc,
                    park_cfg,
                )
                .expect("open R5 long SessionParkStore"),
            )
        };
        let (mut engine, mut s_b) = finish_pooled_step_host(
            model,
            eos,
            vocab,
            CHUNK,
            3,
            false,
            shape,
            StoreLimits {
                roots: 0,
                entries: 0,
            },
            None,
            park,
        )
        .expect("build Raon-1 R5 long engine");
        let tel = ExecutorOps::session_park_telemetry_arc(&engine).expect("r5 long tel");

        let root = make_prompt(17, root_tokens + 1);
        let mut prompt_t1 = root.clone();
        prompt_t1.extend_from_slice(&make_prompt(31, ctx_tokens - root_tokens));
        let mut prompt_t2_strip = prompt_t1.clone();
        prompt_t2_strip.extend_from_slice(&make_prompt(47, 64));
        let mut prompt_root_sib = root.clone();
        prompt_root_sib.extend_from_slice(&make_prompt(61, 64));
        let prompt_a = make_prompt(83, 512);

        // 1. Cold baseline TTFT + exact goldens for Turn 2 <think>-strip and Root sibling.
        let cold_t0 = Instant::now();
        engine
            .reset_for_request(&mut s_b, prompt_t2_strip.len(), Some(decode_steps), false)
            .unwrap();
        ExecutorOps::prefill(&mut engine, &mut s_b, &prompt_t2_strip).unwrap();
        let mut g_cold = greedy_gen(&bundle, decode_steps);
        let first_cold = ExecutorOps::decode(&mut engine, &mut s_b, &mut g_cold).unwrap();
        let cold_ttft_ms = cold_t0.elapsed().as_secs_f64() * 1_000.0;
        let mut ref_t2_strip = first_cold.tokens;
        while ref_t2_strip.len() < decode_steps as usize {
            let b = ExecutorOps::decode(&mut engine, &mut s_b, &mut g_cold).unwrap();
            ref_t2_strip.extend_from_slice(&b.tokens);
            if b.finish.is_some() {
                break;
            }
        }
        engine
            .park_idle_session(&mut s_b, ParkReason::Cancelled, &AtomicBool::new(true))
            .unwrap();

        let ref_root_sib = run_solo_greedy(
            &mut engine,
            &mut s_b,
            &bundle,
            &[&root, &prompt_root_sib[root.len()..]],
            decode_steps,
        );
        let ref_a = run_solo_greedy(
            &mut engine,
            &mut s_b,
            &bundle,
            &[&prompt_a],
            sibling_decode_steps,
        );
        engine.step_mut().clear_park_anchors_for_test();
        let baseline_vram_free = engine
            .step_ref()
            .device_ref()
            .free_device_bytes()
            .expect("baseline free VRAM");

        // 2. Baseline Session A decode ITL (solo, warm CUDA graphs).
        let mut s_a = engine.new_session().expect("session A");
        engine
            .reset_for_request(&mut s_a, prompt_a.len(), Some(sibling_decode_steps), false)
            .unwrap();
        ExecutorOps::prefill(&mut engine, &mut s_a, &prompt_a).unwrap();
        let mut g_a_base = greedy_gen(&bundle, sibling_decode_steps);
        let mut itl_baseline_ms = Vec::new();
        let mut got_a_base = Vec::new();
        while got_a_base.len() < sibling_decode_steps as usize {
            let t0 = Instant::now();
            let b = ExecutorOps::decode(&mut engine, &mut s_a, &mut g_a_base).unwrap();
            let dt = t0.elapsed().as_secs_f64() * 1_000.0;
            if !got_a_base.is_empty() {
                itl_baseline_ms.push(dt);
            }
            got_a_base.extend_from_slice(&b.tokens);
            if b.finish.is_some() {
                break;
            }
        }
        assert_eq!(got_a_base, ref_a);
        engine
            .park_idle_session(&mut s_a, ParkReason::Cancelled, &AtomicBool::new(true))
            .unwrap();

        // 3. Save Root (Full) + TurnPreThink (Auto DeferBlocks) on Session B, park warm, then
        //    measure Warm-VRAM skip_blocks <think>-strip TTFT (zero MLA block H2D!).
        engine
            .reset_for_request(&mut s_b, prompt_t1.len(), Some(decode_steps), true)
            .unwrap();
        ExecutorOps::prefill(&mut engine, &mut s_b, &root).unwrap();
        let root_save_t0 = Instant::now();
        assert!(
            engine
                .save_semantic_anchor(&s_b, &root, AnchorKind::Root, &cancel_false)
                .unwrap()
        );
        let root_save_ms = root_save_t0.elapsed().as_secs_f64() * 1_000.0;

        ExecutorOps::prefill(&mut engine, &mut s_b, &prompt_t1[root.len()..]).unwrap();
        let defer_save_t0 = Instant::now();
        assert!(
            engine
                .save_semantic_anchor(&s_b, &prompt_t1, AnchorKind::TurnPreThink, &cancel_false)
                .unwrap()
        );
        let tpt_defer_save_ms = defer_save_t0.elapsed().as_secs_f64() * 1_000.0;
        let _ = decode_exact_steps(&mut engine, &mut s_b, &bundle, 4);
        engine
            .park_idle_session(&mut s_b, ParkReason::IdleTurnEnd, &cancel_false)
            .unwrap();
        assert_eq!(engine.warm_idle_len(), 1);

        let warm_t0 = Instant::now();
        engine
            .reset_for_request(&mut s_b, prompt_t2_strip.len(), Some(decode_steps), true)
            .unwrap();
        let r_warm = ExecutorOps::restore_prefix(&mut engine, &mut s_b, &prompt_t2_strip).unwrap();
        assert_eq!(r_warm, prompt_t1.len());
        let rep_warm = ExecutorOps::prefix_report(&engine).expect("warm report");
        assert_eq!(rep_warm.tier.source, PrefixSource::Device);
        ExecutorOps::prefill(&mut engine, &mut s_b, &prompt_t2_strip[r_warm..]).unwrap();
        let mut g_warm = greedy_gen(&bundle, decode_steps);
        let first_warm = ExecutorOps::decode(&mut engine, &mut s_b, &mut g_warm).unwrap();
        let warm_skip_ttft_ms = warm_t0.elapsed().as_secs_f64() * 1_000.0;
        let mut got_warm = first_warm.tokens;
        while got_warm.len() < decode_steps as usize {
            let b = ExecutorOps::decode(&mut engine, &mut s_b, &mut g_warm).unwrap();
            got_warm.extend_from_slice(&b.tokens);
            if b.finish.is_some() {
                break;
            }
        }
        assert_eq!(
            got_warm, ref_t2_strip,
            "warm skip_blocks <think>-strip parity"
        );

        // 4. Force physical VRAM eviction of Session B so TurnPreThink blocks materialize & spill
        //    to Samsung 990 PRO NVMe, then measure cold NVMe TurnPreThink restore TTFT + Root
        //    sibling restore TTFT while Session A is active & decoding!
        let mat_evict_t0 = Instant::now();
        engine
            .park_idle_session(&mut s_b, ParkReason::MemoryPressure, &cancel_false)
            .unwrap();
        let mat_evict_ms = mat_evict_t0.elapsed().as_secs_f64() * 1_000.0;
        assert_eq!(engine.pool_free_cells(), ceiling);
        let snap_spilled = tel.snapshot();
        assert!(
            snap_spilled.parked_blocks_nvme > 0,
            "long-context TurnPreThink blocks must spill to NVMe: {snap_spilled:?}"
        );

        // Start Session A decoding, interleave Session B cold NVMe TurnPreThink restore + decode.
        engine
            .reset_for_request(&mut s_a, prompt_a.len(), Some(sibling_decode_steps), false)
            .unwrap();
        ExecutorOps::prefill(&mut engine, &mut s_a, &prompt_a).unwrap();
        let mut g_a_conc = greedy_gen(&bundle, sibling_decode_steps);
        let mut got_a_conc = Vec::new();
        for _ in 0..8 {
            let b = ExecutorOps::decode(&mut engine, &mut s_a, &mut g_a_conc).unwrap();
            got_a_conc.extend_from_slice(&b.tokens);
        }

        let nvme_t0 = Instant::now();
        engine
            .reset_for_request(&mut s_b, prompt_t2_strip.len(), Some(decode_steps), true)
            .unwrap();
        let r_nvme = ExecutorOps::restore_prefix(&mut engine, &mut s_b, &prompt_t2_strip).unwrap();
        let nvme_restore_only_ms = nvme_t0.elapsed().as_secs_f64() * 1_000.0;
        assert_eq!(r_nvme, prompt_t1.len());
        let rep_nvme = ExecutorOps::prefix_report(&engine).expect("nvme report");
        assert_eq!(rep_nvme.tier.source, PrefixSource::Disk);
        ExecutorOps::prefill(&mut engine, &mut s_b, &prompt_t2_strip[r_nvme..]).unwrap();
        let mut g_nvme = greedy_gen(&bundle, decode_steps);
        let mut got_nvme = Vec::new();
        let mut itl_post_restore_ms = Vec::new();
        let mut nvme_tpt_ttft_ms = 0.0f64;
        while got_nvme.len() < decode_steps as usize {
            let step_t0 = Instant::now();
            let batches = ExecutorOps::decode_window(
                &mut engine,
                &mut [&mut s_a, &mut s_b],
                &mut [&mut g_a_conc, &mut g_nvme],
            )
            .expect("concurrent decode_window after R5 NVMe restore");
            let step_ms = step_t0.elapsed().as_secs_f64() * 1_000.0;
            if got_nvme.is_empty() {
                nvme_tpt_ttft_ms = nvme_t0.elapsed().as_secs_f64() * 1_000.0;
            } else {
                itl_post_restore_ms.push(step_ms);
            }
            got_a_conc.extend_from_slice(&batches[0].as_ref().expect("row A").tokens);
            got_nvme.extend_from_slice(&batches[1].as_ref().expect("row B").tokens);
        }
        while got_a_conc.len() < sibling_decode_steps as usize {
            let b = ExecutorOps::decode(&mut engine, &mut s_a, &mut g_a_conc).unwrap();
            got_a_conc.extend_from_slice(&b.tokens);
            if b.finish.is_some() {
                break;
            }
        }
        assert_eq!(got_nvme, ref_t2_strip, "cold NVMe TurnPreThink parity");
        assert_eq!(got_a_conc, ref_a, "concurrent Session A exact parity");

        engine
            .park_idle_session(&mut s_b, ParkReason::Cancelled, &AtomicBool::new(true))
            .unwrap();
        engine
            .park_idle_session(&mut s_a, ParkReason::Cancelled, &AtomicBool::new(true))
            .unwrap();

        // 5. Root sibling cold NVMe restore TTFT + exact parity.
        let root_t0 = Instant::now();
        engine
            .reset_for_request(&mut s_b, prompt_root_sib.len(), Some(decode_steps), true)
            .unwrap();
        let r_root = ExecutorOps::restore_prefix(&mut engine, &mut s_b, &prompt_root_sib).unwrap();
        assert_eq!(r_root, root.len());
        ExecutorOps::prefill(&mut engine, &mut s_b, &prompt_root_sib[r_root..]).unwrap();
        let mut g_root = greedy_gen(&bundle, decode_steps);
        let first_root = ExecutorOps::decode(&mut engine, &mut s_b, &mut g_root).unwrap();
        let root_nvme_ttft_ms = root_t0.elapsed().as_secs_f64() * 1_000.0;
        let mut got_root = first_root.tokens;
        while got_root.len() < decode_steps as usize {
            let b = ExecutorOps::decode(&mut engine, &mut s_b, &mut g_root).unwrap();
            got_root.extend_from_slice(&b.tokens);
            if b.finish.is_some() {
                break;
            }
        }
        assert_eq!(got_root, ref_root_sib, "Root sibling exact parity");
        engine
            .park_idle_session(&mut s_b, ParkReason::Cancelled, &AtomicBool::new(true))
            .unwrap();
        assert_eq!(engine.pool_free_cells(), ceiling);

        let final_vram_free = engine
            .step_ref()
            .device_ref()
            .free_device_bytes()
            .expect("final free VRAM");
        let vram_drift_mib =
            baseline_vram_free.abs_diff(final_vram_free) as f64 / (1024.0 * 1024.0);
        assert!(
            vram_drift_mib <= 16.0,
            "VRAM free drift {vram_drift_mib:.2} MiB exceeds 16 MiB bound"
        );

        let snap = tel.snapshot();
        let report = serde_json::json!({
            "ctx_tokens": ctx_tokens,
            "root_tokens": root_tokens,
            "ceiling_cells": ceiling,
            "cold_ttft_ms": cold_ttft_ms,
            "warm_skip_ttft_ms": warm_skip_ttft_ms,
            "warm_skip_speedup": cold_ttft_ms / warm_skip_ttft_ms.max(0.001),
            "nvme_restore_only_ms": nvme_restore_only_ms,
            "nvme_tpt_ttft_ms": nvme_tpt_ttft_ms,
            "nvme_tpt_speedup": cold_ttft_ms / nvme_tpt_ttft_ms.max(0.001),
            "root_nvme_ttft_ms": root_nvme_ttft_ms,
            "root_save_ms": root_save_ms,
            "tpt_defer_save_ms": tpt_defer_save_ms,
            "mat_evict_ms": mat_evict_ms,
            "itl_baseline_p50_ms": percentile_ms(&itl_baseline_ms, 50.0),
            "itl_baseline_p99_ms": percentile_ms(&itl_baseline_ms, 99.0),
            "itl_dual_window_p50_ms": percentile_ms(&itl_post_restore_ms, 50.0),
            "itl_dual_window_p99_ms": percentile_ms(&itl_post_restore_ms, 99.0),
            "parked_blocks_nvme": snap.parked_blocks_nvme,
            "restore_count_nvme": snap.restore_count_nvme,
            "block_dedup_reused_total": snap.block_dedup_reused_total,
            "anchor_hits_root": snap.anchor_hits_root,
            "anchor_hits_turn_pre_think": snap.anchor_hits_turn_pre_think,
            "vram_drift_mib": vram_drift_mib,
        });
        if let Ok(out_path) = std::env::var("FIFI_RAON_R5_REPORT_JSON") {
            std::fs::write(&out_path, serde_json::to_string_pretty(&report).unwrap())
                .expect("write R5 JSON report");
        }
        eprintln!(
            "=== Raon-1 R5 Long-Context PASS (ctx={ctx_tokens}, root={root_tokens}) ===\n{}",
            serde_json::to_string_pretty(&report).unwrap()
        );

        engine.step_mut().clear_park_anchors_for_test();
        let _ = std::fs::remove_dir_all(&spill_dir);
    }

    #[test]
    #[ignore = "needs RAON_Q4_KM and an RTX 3090-class CUDA device; run with --ignored"]
    fn cuda_raon1_r5_above_watermark_auto_eviction_pressure_qual() {
        use crate::sched::job::PrefixSource;
        use std::time::Instant;

        let path = PathBuf::from(
            std::env::var("RAON_Q4_KM").expect("RAON_Q4_KM names the Raon-1 Q4_K_M GGUF file"),
        );
        assert!(
            device_present("cuda_raon1_r5_above_watermark_auto_eviction_pressure_qual"),
            "needs a CUDA device"
        );
        let ctx_tokens: usize = std::env::var("FIFI_RAON_R5_PRESSURE_CTX_TOKENS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(8_192);
        let root_tokens = 2_048usize.min(ctx_tokens / 2);
        // Tight ceiling so `ctx_tokens` occupies ~90-98.5% of the pool (>= 85% Auto high watermark),
        // exercising automatic IdleTurnEnd reclamation rather than warm_idle retention.
        let ceiling = (ctx_tokens + 1_024 + 256).div_ceil(1_024) * 1_024;
        let decode_steps = 8u32;
        let cancel_false = AtomicBool::new(false);

        let bundle =
            crate::tokenizer::gguf::bundle_from_gguf_for(&path, crate::family::RAON1_PROTOCOL)
                .expect("load Raon-1 tokenizer from GGUF");
        let eos = bundle.eos_token_ids().to_vec();
        let vocab = usize::try_from(bundle.vocab_size()).expect("vocab fits usize");
        let text_identity = *bundle.identity();

        let spill_dir = std::env::var("FIFI_RAON_R5_PRESSURE_NVME_DIR")
            .map(PathBuf::from)
            .unwrap_or_else(|_| temp_spill_dir("r5-pressure"));
        ensure_owner_only_dir(&spill_dir);

        let model = Raon1Device::load_pooled(&path, Some(ceiling), &mut |_| {})
            .expect("load_pooled Raon-1 R5 pressure");
        let header = model.weights_header().clone();
        let pos_enc = model.position_encoding();
        let shape = model.snapshot_shape();

        let park_cfg = SessionParkConfig {
            session_park: true,
            park_mode: Some(SessionParkMode::Auto),
            semantic_anchors: true,
            max_entries: 8,
            gdn_budget_bytes: 512 * 1024 * 1024,
            park_budget_bytes: 16 * 147_456,
            nvme_dir: Some(spill_dir.clone()),
            nvme_max_bytes: Some(4 * 1024 * 1024 * 1024),
            ..SessionParkConfig::default()
        };
        let park = {
            let io = model.shortlist_io();
            let (state, _) = model.step_state();
            Some(
                SessionParkStore::from_step_state_config(
                    io.ctx,
                    state,
                    &header,
                    &text_identity,
                    &pos_enc,
                    park_cfg,
                )
                .expect("open R5 pressure SessionParkStore"),
            )
        };
        let (mut engine, mut s1) = finish_pooled_step_host(
            model,
            eos,
            vocab,
            CHUNK,
            2,
            false,
            shape,
            StoreLimits {
                roots: 0,
                entries: 0,
            },
            None,
            park,
        )
        .expect("build Raon-1 R5 pressure engine");
        let tel = ExecutorOps::session_park_telemetry_arc(&engine).expect("r5 pressure tel");

        let root = make_prompt(19, root_tokens + 1);
        let mut prompt_t1 = root.clone();
        prompt_t1.extend_from_slice(&make_prompt(37, ctx_tokens - root_tokens));
        let mut prompt_t2_strip = prompt_t1.clone();
        prompt_t2_strip.extend_from_slice(&make_prompt(53, 64));

        // Matched-chunk cold golden before R5 pressure cycles.
        let ref_t2_strip = run_solo_greedy(
            &mut engine,
            &mut s1,
            &bundle,
            &[
                &root,
                &prompt_t1[root.len()..],
                &prompt_t2_strip[prompt_t1.len()..],
            ],
            decode_steps,
        );
        engine.step_mut().clear_park_anchors_for_test();
        assert_eq!(engine.pool_free_cells(), ceiling);

        fn query_pid_and_external_vram() -> (Option<u64>, String) {
            let my_pid = std::process::id().to_string();
            let Ok(out) = std::process::Command::new("nvidia-smi")
                .args([
                    "--query-compute-apps=pid,process_name,used_memory",
                    "--format=csv,noheader",
                ])
                .output()
            else {
                return (None, "unavailable".to_owned());
            };
            let mut my_mib = None;
            let mut entries = Vec::new();
            for line in String::from_utf8_lossy(&out.stdout).lines() {
                let trimmed = line.trim();
                if trimmed.is_empty() {
                    continue;
                }
                entries.push(trimmed.to_owned());
                let mut cols = trimmed.split(',').map(str::trim);
                if let (Some(pid), Some(_name), Some(mem)) = (cols.next(), cols.next(), cols.next())
                    && pid == my_pid
                    && let Some(num) = mem.split_whitespace().next()
                {
                    my_mib = num.parse::<u64>().ok();
                }
            }
            (my_mib, entries.join(" | "))
        }

        let (base_free_vram, base_live, base_ws, base_ws_allocs, base_owners, base_pid_mib) = {
            let io = engine.step_ref().device_ref().shortlist_io();
            io.stream.synchronize().expect("baseline stream sync");
            io.ctx.drain_alloc_cache().expect("baseline drain");
            let free = io.ctx.memory_info().expect("baseline free VRAM").free as u64;
            let live = io.ctx.live_bytes();
            let ws = io.ctx.workspace_bytes();
            let ws_allocs = io.ctx.workspace_allocations();
            let owners = io.ctx.live_owners();
            let (pid_mib, apps) = query_pid_and_external_vram();
            eprintln!(
                "raon1 r5 vram_gate stage=baseline ctx={ctx_tokens} free_mib={:.2} live_bytes={live} ws_bytes={ws} ws_allocs={ws_allocs} owners=(s={},e={},p={},g={}) pid_vram_mib={pid_mib:?} apps=[{apps}]",
                free as f64 / (1024.0 * 1024.0),
                owners.streams,
                owners.events,
                owners.pinned,
                owners.graphs,
            );
            (free, live, ws, ws_allocs, owners, pid_mib)
        };

        // Cycle 0: above-watermark (>= 85%) prefill + Root + TurnPreThink + decode + IdleTurnEnd.
        // Auto must automatically reclaim VRAM on IdleTurnEnd (warm_idle_len() == 0,
        // pool_free_cells() == ceiling) while preserving durable Root + TurnPreThink on NVMe.
        engine
            .reset_for_request(&mut s1, prompt_t1.len(), Some(decode_steps), true)
            .unwrap();
        let alloc_pct = (ceiling - engine.pool_free_cells()) * 100 / ceiling;
        assert!(
            alloc_pct >= 85,
            "pressure test must operate above 85% watermark; got {alloc_pct}%"
        );
        ExecutorOps::prefill(&mut engine, &mut s1, &root).unwrap();
        assert!(
            engine
                .save_semantic_anchor(&s1, &root, AnchorKind::Root, &cancel_false)
                .unwrap()
        );
        ExecutorOps::prefill(&mut engine, &mut s1, &prompt_t1[root.len()..]).unwrap();
        assert!(
            engine
                .save_semantic_anchor(&s1, &prompt_t1, AnchorKind::TurnPreThink, &cancel_false)
                .unwrap()
        );
        let _ = decode_exact_steps(&mut engine, &mut s1, &bundle, 4);
        let vram_live = {
            let io = engine.step_ref().device_ref().shortlist_io();
            io.stream.synchronize().expect("live sync");
            io.ctx.memory_info().expect("live free VRAM").free as u64
        };
        let evict_t0 = Instant::now();
        engine
            .park_idle_session(&mut s1, ParkReason::IdleTurnEnd, &cancel_false)
            .unwrap();
        let auto_evict_ms = evict_t0.elapsed().as_secs_f64() * 1_000.0;

        assert_eq!(
            engine.warm_idle_len(),
            0,
            "above-watermark IdleTurnEnd under Auto must physically evict instead of stashing warm"
        );
        assert_eq!(engine.pool_free_cells(), ceiling);
        let vram_after_evict = {
            let io = engine.step_ref().device_ref().shortlist_io();
            io.stream.synchronize().expect("post-evict sync");
            io.ctx.memory_info().expect("post-evict free VRAM").free as u64
        };
        let reclaimed_mib = vram_after_evict.saturating_sub(vram_live) as f64 / (1024.0 * 1024.0);
        assert!(
            reclaimed_mib >= 48.0,
            "above-watermark IdleTurnEnd must physically return >= 48 MiB VRAM; got {reclaimed_mib:.2} MiB"
        );
        let snap_evict = tel.snapshot();
        assert!(snap_evict.parked_blocks_nvme > 0);

        // Repeat 3 cold NVMe <think>-strip restore + above-watermark auto-evict cycles and assert
        // exact greedy parity, CUDA Graph recapture, and strict 0-byte engine allocation stability.
        let mut restore_ttfts_ms = Vec::new();
        for cycle in 1..=3usize {
            let t0 = Instant::now();
            engine
                .reset_for_request(&mut s1, prompt_t2_strip.len(), Some(decode_steps), true)
                .unwrap();
            let restored =
                ExecutorOps::restore_prefix(&mut engine, &mut s1, &prompt_t2_strip).unwrap();
            assert_eq!(
                restored,
                prompt_t1.len(),
                "cycle {cycle}: above-watermark evicted TurnPreThink must restore from NVMe"
            );
            let rep = ExecutorOps::prefix_report(&engine).expect("pressure prefix report");
            assert_eq!(rep.tier.source, PrefixSource::Disk);
            ExecutorOps::prefill(&mut engine, &mut s1, &prompt_t2_strip[restored..]).unwrap();
            let mut g = greedy_gen(&bundle, decode_steps);
            let first = ExecutorOps::decode(&mut engine, &mut s1, &mut g).unwrap();
            restore_ttfts_ms.push(t0.elapsed().as_secs_f64() * 1_000.0);
            let mut got = first.tokens;
            while got.len() < decode_steps as usize {
                let b = ExecutorOps::decode(&mut engine, &mut s1, &mut g).unwrap();
                got.extend_from_slice(&b.tokens);
                if b.finish.is_some() {
                    break;
                }
            }
            assert_eq!(
                got, ref_t2_strip,
                "cycle {cycle}: cold NVMe restore after above-watermark eviction must match golden"
            );
            assert!(
                engine.step_ref().device_ref().token_step_replayed(),
                "cycle {cycle}: freshly restored part must recapture and replay CUDA graphs"
            );
            engine
                .park_idle_session(&mut s1, ParkReason::IdleTurnEnd, &cancel_false)
                .unwrap();
            assert_eq!(engine.warm_idle_len(), 0);
            assert_eq!(engine.pool_free_cells(), ceiling);

            let (c_free, c_live, c_ws, c_ws_allocs, c_owners, c_pid_mib, c_apps) = {
                let io = engine.step_ref().device_ref().shortlist_io();
                io.stream.synchronize().expect("cycle sync");
                io.ctx.drain_alloc_cache().expect("cycle drain");
                let free = io.ctx.memory_info().expect("cycle free VRAM").free as u64;
                let live = io.ctx.live_bytes();
                let ws = io.ctx.workspace_bytes();
                let ws_allocs = io.ctx.workspace_allocations();
                let owners = io.ctx.live_owners();
                let (pid_mib, apps) = query_pid_and_external_vram();
                (free, live, ws, ws_allocs, owners, pid_mib, apps)
            };
            let signed_delta_mib =
                (c_free as i128 - base_free_vram as i128) as f64 / (1024.0 * 1024.0);
            eprintln!(
                "raon1 r5 vram_gate stage=cycle{cycle}_evicted ctx={ctx_tokens} free_mib={:.2} signed_free_delta_mib={signed_delta_mib:+.2} live_delta_b={:+} ws_bytes={c_ws} ws_allocs={c_ws_allocs} owners=(s={},e={},p={},g={}) pid_vram_mib={c_pid_mib:?} apps=[{c_apps}]",
                c_free as f64 / (1024.0 * 1024.0),
                c_live as i128 - base_live as i128,
                c_owners.streams,
                c_owners.events,
                c_owners.pinned,
                c_owners.graphs,
            );
            assert_eq!(
                c_live, base_live,
                "cycle {cycle}: engine LIVE_BYTES must return to exact 0 B drift"
            );
            assert_eq!(
                c_owners.graphs, base_owners.graphs,
                "cycle {cycle}: CUDA graph owner count must return to baseline"
            );
            assert_eq!(
                c_owners.streams, base_owners.streams,
                "cycle {cycle}: CUDA stream owner count must remain stable"
            );
            assert_eq!(
                c_owners.events, base_owners.events,
                "cycle {cycle}: CUDA event owner count must remain stable"
            );
            assert_eq!(
                c_owners.pinned, base_owners.pinned,
                "cycle {cycle}: pinned staging bytes must remain stable"
            );
            assert_eq!(
                c_ws, base_ws,
                "cycle {cycle}: CUDA context workspace_bytes must remain stable"
            );
            assert_eq!(
                c_ws_allocs, base_ws_allocs,
                "cycle {cycle}: CUDA context workspace_allocations must remain stable"
            );
            if let (Some(b_mib), Some(now_mib)) = (base_pid_mib, c_pid_mib) {
                assert!(
                    now_mib.abs_diff(b_mib) <= 2,
                    "cycle {cycle}: per-process NVML VRAM drifted {b_mib} -> {now_mib} MiB (> 2 MiB resolution)"
                );
            }
        }

        let (final_free_vram, final_pid_mib, final_apps) = {
            let io = engine.step_ref().device_ref().shortlist_io();
            io.stream.synchronize().expect("final sync");
            io.ctx.drain_alloc_cache().expect("final drain");
            assert_eq!(
                io.ctx.live_bytes(),
                base_live,
                "final LIVE_BYTES drift != 0"
            );
            let free = io.ctx.memory_info().expect("final free VRAM").free as u64;
            let (pid_mib, apps) = query_pid_and_external_vram();
            (free, pid_mib, apps)
        };
        let signed_free_delta_mib =
            (final_free_vram as i128 - base_free_vram as i128) as f64 / (1024.0 * 1024.0);
        // Only a *decrease* in device-wide free VRAM can indicate unattributed loss; an increase
        // (+MiB) happens when external desktop graphics contexts release VRAM during the run.
        let device_vram_loss_mib =
            base_free_vram.saturating_sub(final_free_vram) as f64 / (1024.0 * 1024.0);
        assert!(
            device_vram_loss_mib <= 16.0,
            "above-watermark 3-cycle device-wide free VRAM loss {device_vram_loss_mib:.2} MiB exceeds 16 MiB (signed_delta={signed_free_delta_mib:+.2} MiB, pid_vram={base_pid_mib:?}->{final_pid_mib:?} MiB, apps=[{final_apps}])"
        );

        let snap_final = tel.snapshot();
        eprintln!(
            "raon1 r5 above-watermark pressure PASS (ctx={ctx_tokens}, alloc={alloc_pct}%): reclaimed_mib={reclaimed_mib:.2} auto_evict_ms={auto_evict_ms:.1} cycle1_ttft_ms={:.1} cycle2_ttft_ms={:.1} cycle3_ttft_ms={:.1} nvme_parked={} nvme_restored={} live_delta_b=0 graphs_delta=0 pid_vram_mib={base_pid_mib:?}->{final_pid_mib:?} signed_free_delta_mib={signed_free_delta_mib:+.2}",
            restore_ttfts_ms[0],
            restore_ttfts_ms[1],
            restore_ttfts_ms[2],
            snap_final.parked_blocks_nvme,
            snap_final.restore_count_nvme,
        );

        engine.step_mut().clear_park_anchors_for_test();
        let _ = std::fs::remove_dir_all(&spill_dir);
    }

    #[test]
    #[ignore = "needs RAON_Q4_KM and an RTX 3090-class CUDA device; run with --ignored"]
    fn cuda_raon1_r5_semantic_anchors_think_strip_fork_exact_logits_and_pressure() {
        use crate::tokenizer::{PromptMessage, Role, Thinking};

        let path = PathBuf::from(
            std::env::var("RAON_Q4_KM").expect("RAON_Q4_KM names the Raon-1 Q4_K_M GGUF file"),
        );
        assert!(
            device_present(
                "cuda_raon1_r5_semantic_anchors_think_strip_fork_exact_logits_and_pressure"
            ),
            "needs a CUDA device"
        );
        let bundle =
            crate::tokenizer::gguf::bundle_from_gguf_for(&path, crate::family::RAON1_PROTOCOL)
                .expect("load Raon-1 tokenizer from GGUF");
        let eos = bundle.eos_token_ids().to_vec();
        let vocab = usize::try_from(bundle.vocab_size()).expect("vocab fits usize");
        let text_identity = *bundle.identity();

        let msg = |role: Role, content: &str| PromptMessage {
            role,
            content: Some(content.to_owned()),
            reasoning_content: None,
            name: None,
            tool_call_id: None,
            tool_calls: Vec::new(),
        };

        // Build real RAON1_PROTOCOL thinking prompts (>512-token system prompt so Root and
        // TurnPreThink both span multiple 128-token single-plane MLA blocks).
        let sys_text = (0..42)
            .map(|i| {
                format!(
                    "Subsystem invariant #{i}: verify DeltaNet recurrent matrices, single-plane MLA cache rows, and exact greedy token parity across reasoning boundaries. "
                )
            })
            .collect::<String>();
        let u1_text = "Summarize the exact storage layout for 128-token single-plane MLA blocks and 18-layer DeltaNet anchors in two sentences.";
        let u2_text = "Now list the three eviction priorities under memory pressure.";
        let u3_fork_a =
            "Branch A: explain how warm-skip rewind zeroes rows from full_blocks*128 onward.";
        let u3_fork_b = "Branch B: explain how cold NVMe promotion restores CRC32C-verified single-plane blocks.";
        let u3_fork_c =
            "Branch C: explain how bounded anchor eviction keeps Root and Fork milestones alive.";
        let u_pressure = (0..18)
            .map(|i| {
                format!("Cold pressure probe #{i}: check CellPool reclamation without leaks. ")
            })
            .collect::<String>();

        let msgs_t1 = vec![msg(Role::System, &sys_text), msg(Role::User, u1_text)];
        let (prompt_t1, b_t1) = bundle
            .encode_prompt_with_boundary(&msgs_t1, &[], Thinking::On)
            .expect("encode Turn 1 thinking prompt");
        let root_t1 = b_t1.root.expect("Turn 1 must have Root boundary");
        let tip_t1 = b_t1.tip.expect("Turn 1 must have TurnPreThink boundary");
        assert!(root_t1 >= 256, "Root must span >=2 blocks: {root_t1}");
        assert!(
            tip_t1 > root_t1,
            "Tip must follow Root: {tip_t1} > {root_t1}"
        );

        // Ceiling = 6144 cells (6 x 1024-cell granules); 2048-cell turns fit 2 concurrent forks
        // while a 3072-cell cold request forces physical eviction to Samsung 990 PRO NVMe.
        let ceiling = 6_144usize;
        let model = Raon1Device::load_pooled(&path, Some(ceiling), &mut |_| {})
            .expect("load_pooled Raon-1");
        let header = model.weights_header().clone();
        let pos_enc = model.position_encoding();
        let shape = model.snapshot_shape();

        // Confirm default-off contract on Raon when env vars are unset.
        {
            let io = model.shortlist_io();
            let (state, _) = model.step_state();
            assert!(
                SessionParkStore::from_step_state_env(
                    io.ctx,
                    state,
                    &header,
                    &text_identity,
                    &pos_enc,
                )
                .unwrap()
                .is_none(),
                "Raon SessionParkStore must remain default-off when env is unset"
            );
        }

        let spill_dir = temp_spill_dir("r5-gate");
        // Budget fits 4 Raon anchors (~197 MiB <= 220 MiB) so committing a 5th anchor exercises
        // bounded gdn_budget_bytes eviction while protecting Root & promoted Fork milestones.
        let park_cfg = SessionParkConfig {
            session_park: true,
            park_mode: Some(SessionParkMode::Auto),
            semantic_anchors: true,
            max_entries: 4,
            max_anchors_per_lineage: 2,
            gdn_budget_bytes: 220 * 1024 * 1024,
            // Force most 147,456-byte single-plane MLA blocks to spill to Samsung 990 PRO NVMe.
            park_budget_bytes: 4 * 147_456,
            nvme_dir: Some(spill_dir.clone()),
            nvme_max_bytes: Some(256 * 1024 * 1024),
            ..SessionParkConfig::default()
        };
        let park = {
            let io = model.shortlist_io();
            let (state, _) = model.step_state();
            Some(
                SessionParkStore::from_step_state_config(
                    io.ctx,
                    state,
                    &header,
                    &text_identity,
                    &pos_enc,
                    park_cfg,
                )
                .expect("open R5 SessionParkStore"),
            )
        };
        let (mut engine, mut s_main) = finish_pooled_step_host(
            model,
            eos,
            vocab,
            CHUNK,
            4,
            false,
            shape,
            StoreLimits {
                roots: 0,
                entries: 0,
            },
            None,
            park,
        )
        .expect("build pooled R5 Raon-1 engine");

        assert!(ExecutorOps::session_parking_armed(&engine));
        assert!(ExecutorOps::semantic_anchors_armed(&engine));
        let decode_steps = 8u32;
        let cancel_false = AtomicBool::new(false);

        let run_solo_golden =
            |eng: &mut PooledSessions<PooledStepHost<Raon1Device>>,
             sess: &mut PooledSession<<Raon1Device as PooledDeviceStep>::Part>,
             prompt: &[u32],
             boundaries: &[usize]|
             -> (Vec<u32>, Vec<f32>) {
                eng.reset_for_request(sess, prompt.len(), Some(decode_steps), false)
                    .unwrap();
                let mut cursor = 0usize;
                for &b in boundaries {
                    if b > cursor && b < prompt.len() {
                        ExecutorOps::prefill(eng, sess, &prompt[cursor..b]).unwrap();
                        cursor = b;
                    }
                }
                ExecutorOps::prefill(eng, sess, &prompt[cursor..]).unwrap();
                let mut g = greedy_gen(&bundle, decode_steps);
                let mut out = Vec::new();
                while out.len() < decode_steps as usize {
                    let b = ExecutorOps::decode(eng, sess, &mut g).unwrap();
                    out.extend_from_slice(&b.tokens);
                    if b.finish.is_some() {
                        break;
                    }
                }
                assert_eq!(out.len(), decode_steps as usize);
                let logits = eng
                    .final_pending_logits_for_test(sess)
                    .expect("solo golden continuation logits");
                eng.park_idle_session(sess, ParkReason::Cancelled, &AtomicBool::new(true))
                    .unwrap();
                (out, logits)
            };

        let assert_bit_identical_logits = |got: &[f32], want: &[f32], label: &str| {
            assert_eq!(got.len(), want.len(), "{label}: vocab length mismatch");
            let first_diff = got
                .iter()
                .zip(want.iter())
                .enumerate()
                .find(|(_, (a, b))| a.to_bits() != b.to_bits());
            assert!(
                first_diff.is_none(),
                "{label}: continuation logits not bit-identical; first diff={first_diff:?}"
            );
        };

        // Construct Turn 2 (<think>-stripped Turn 1 assistant answer) and two diverging Turn 3
        // forks (Fork A & Fork B) sharing Turn 2's TurnPreThink milestone.
        let a1_clean = "Single-plane MLA stores 128-token blocks per layer alongside 18-layer DeltaNet snapshots.";
        let a2_clean =
            "Eviction retires PostDecode first, then leaf TurnPreThink, protecting Fork and Root.";

        let msgs_t2 = vec![
            msg(Role::System, &sys_text),
            msg(Role::User, u1_text),
            msg(Role::Assistant, a1_clean),
            msg(Role::User, u2_text),
        ];
        let (prompt_t2, b_t2) = bundle
            .encode_prompt_with_boundary(&msgs_t2, &[], Thinking::On)
            .expect("encode Turn 2 prompt");
        let tip_t2 = b_t2.tip.expect("Turn 2 must have TurnPreThink boundary");
        assert!(
            prompt_t2.starts_with(&prompt_t1[..tip_t1]),
            "RAON1_PROTOCOL Turn 2 must preserve Turn 1 pre-think prefix up to tip_t1={tip_t1}"
        );
        assert_ne!(
            &prompt_t2[..prompt_t1.len()],
            prompt_t1.as_slice(),
            "Turn 2 must diverge after tip_t1 due to <think>-stripped assistant message"
        );

        let msgs_fork_a = vec![
            msg(Role::System, &sys_text),
            msg(Role::User, u1_text),
            msg(Role::Assistant, a1_clean),
            msg(Role::User, u2_text),
            msg(Role::Assistant, a2_clean),
            msg(Role::User, u3_fork_a),
        ];
        let (prompt_fork_a, b_fa) = bundle
            .encode_prompt_with_boundary(&msgs_fork_a, &[], Thinking::On)
            .expect("encode Fork A prompt");
        let tip_fa = b_fa.tip.expect("Fork A tip");

        let msgs_fork_b = vec![
            msg(Role::System, &sys_text),
            msg(Role::User, u1_text),
            msg(Role::Assistant, a1_clean),
            msg(Role::User, u2_text),
            msg(Role::Assistant, a2_clean),
            msg(Role::User, u3_fork_b),
        ];
        let (prompt_fork_b, b_fb) = bundle
            .encode_prompt_with_boundary(&msgs_fork_b, &[], Thinking::On)
            .expect("encode Fork B prompt");
        let tip_fb = b_fb.tip.expect("Fork B tip");

        let msgs_fork_c = vec![
            msg(Role::System, &sys_text),
            msg(Role::User, u1_text),
            msg(Role::Assistant, a1_clean),
            msg(Role::User, u2_text),
            msg(Role::Assistant, a2_clean),
            msg(Role::User, u3_fork_c),
        ];
        let (prompt_fork_c, b_fc) = bundle
            .encode_prompt_with_boundary(&msgs_fork_c, &[], Thinking::On)
            .expect("encode Fork C prompt");
        let tip_fc = b_fc.tip.expect("Fork C tip");

        assert!(prompt_fork_a.starts_with(&prompt_t2[..tip_t2]));
        assert!(prompt_fork_b.starts_with(&prompt_t2[..tip_t2]));
        assert!(prompt_fork_c.starts_with(&prompt_t2[..tip_t2]));

        let msgs_pressure = vec![msg(Role::System, &sys_text), msg(Role::User, &u_pressure)];
        let (prompt_pressure, b_p) = bundle
            .encode_prompt_with_boundary(&msgs_pressure, &[], Thinking::On)
            .expect("encode pressure prompt");
        let tip_p = b_p.tip.expect("pressure tip");
        assert!(prompt_pressure.starts_with(&prompt_t1[..root_t1]));

        // 0. Compute fresh-from-token-0 unparked solo goldens (tokens + exact f32::to_bits logits)
        // using identical prefill piece boundaries so GEMM tiling matches the anchored execution
        // path, plus verify monolithic-prefill greedy token parity on Turn 2.
        let (mono_t2_toks, _) = run_solo_golden(&mut engine, &mut s_main, &prompt_t2, &[]);
        let (ref_t2_toks, ref_t2_logits) = run_solo_golden(
            &mut engine,
            &mut s_main,
            &prompt_t2,
            &[root_t1, tip_t1, tip_t2],
        );
        assert_eq!(
            ref_t2_toks, mono_t2_toks,
            "Turn 2 piece-split golden must match monolithic greedy tokens"
        );
        let (ref_fa_toks, ref_fa_logits) = run_solo_golden(
            &mut engine,
            &mut s_main,
            &prompt_fork_a,
            &[root_t1, tip_t1, tip_t2, tip_fa],
        );
        let (ref_fb_toks, ref_fb_logits) = run_solo_golden(
            &mut engine,
            &mut s_main,
            &prompt_fork_b,
            &[root_t1, tip_t1, tip_t2, tip_fb],
        );
        let (ref_fc_toks, ref_fc_logits) = run_solo_golden(
            &mut engine,
            &mut s_main,
            &prompt_fork_c,
            &[root_t1, tip_t1, tip_t2],
        );
        let (ref_p_toks, ref_p_logits) = run_solo_golden(
            &mut engine,
            &mut s_main,
            &prompt_pressure,
            &[root_t1, tip_p],
        );

        engine.step_mut().clear_park_anchors_for_test();
        assert_eq!(engine.pool_free_cells(), ceiling);

        // 1. Turn 1: prefill to Root -> save AnchorKind::Root; prefill to tip_t1 -> save
        // AnchorKind::TurnPreThink (DeferBlocks under Auto); prefill <think>\n suffix & decode
        // (capturing CUDA Graphs), then park warm in VRAM.
        engine
            .reset_for_request(&mut s_main, prompt_t1.len(), Some(decode_steps), true)
            .unwrap();
        ExecutorOps::prefill(&mut engine, &mut s_main, &prompt_t1[..root_t1]).unwrap();
        assert!(
            ExecutorOps::save_semantic_anchor(
                &mut engine,
                &s_main,
                &prompt_t1[..root_t1],
                AnchorKind::Root,
                &cancel_false,
            )
            .unwrap()
        );
        ExecutorOps::prefill(&mut engine, &mut s_main, &prompt_t1[root_t1..tip_t1]).unwrap();
        assert!(
            ExecutorOps::save_semantic_anchor(
                &mut engine,
                &s_main,
                &prompt_t1[..tip_t1],
                AnchorKind::TurnPreThink,
                &cancel_false,
            )
            .unwrap()
        );
        ExecutorOps::prefill(&mut engine, &mut s_main, &prompt_t1[tip_t1..]).unwrap();
        let mut g_t1 = greedy_gen(&bundle, decode_steps);
        for _ in 0..decode_steps {
            let _ = ExecutorOps::decode(&mut engine, &mut s_main, &mut g_t1).unwrap();
        }
        assert!(
            engine.step_ref().device_ref().token_step_replayed(),
            "Turn 1 decode must capture and replay CUDA Graphs"
        );
        engine
            .park_idle_session(&mut s_main, ParkReason::IdleTurnEnd, &cancel_false)
            .unwrap();
        assert_eq!(engine.warm_idle_len(), 1);

        // 2. Turn 2 (<think>-stripped continuation): adopts warm VRAM entry and rewinds to
        // tip_t1 via TurnPreThink warm-skip! Verifies bit-identical logits + 8/8 greedy tokens +
        // CUDA Graph replay, then saves Turn 2's TurnPreThink anchor (DeferBlocks) at tip_t2.
        engine
            .reset_for_request(&mut s_main, prompt_t2.len(), Some(decode_steps), true)
            .unwrap();
        let restored_t2 =
            ExecutorOps::restore_prefix_under(&mut engine, &mut s_main, &prompt_t2, tip_t2)
                .expect("Turn 2 TurnPreThink warm-skip restore");
        assert_eq!(
            restored_t2, tip_t1,
            "Turn 2 must hit Turn 1 TurnPreThink at tip_t1={tip_t1}"
        );
        let tel_t2 = ExecutorOps::session_park_telemetry_arc(&engine)
            .unwrap()
            .snapshot();
        assert!(
            tel_t2.anchor_hits_turn_pre_think >= 1,
            "Turn 2 must increment turn_pre_think hits: {tel_t2:?}"
        );
        ExecutorOps::prefill(&mut engine, &mut s_main, &prompt_t2[restored_t2..tip_t2]).unwrap();
        assert!(
            ExecutorOps::save_semantic_anchor(
                &mut engine,
                &s_main,
                &prompt_t2[..tip_t2],
                AnchorKind::TurnPreThink,
                &cancel_false,
            )
            .unwrap()
        );
        ExecutorOps::prefill(&mut engine, &mut s_main, &prompt_t2[tip_t2..]).unwrap();
        let mut g_t2 = greedy_gen(&bundle, decode_steps);
        let mut got_t2 = Vec::new();
        while got_t2.len() < decode_steps as usize {
            let b = ExecutorOps::decode(&mut engine, &mut s_main, &mut g_t2).unwrap();
            got_t2.extend_from_slice(&b.tokens);
            if b.finish.is_some() {
                break;
            }
        }
        assert_eq!(got_t2, ref_t2_toks, "Turn 2 <think>-stripped greedy tokens");
        assert!(
            engine.step_ref().device_ref().token_step_replayed(),
            "Turn 2 warm-skip rewind must preserve CUDA Graph replay"
        );
        let got_t2_logits = engine
            .final_pending_logits_for_test(&mut s_main)
            .expect("Turn 2 continuation logits");
        assert_bit_identical_logits(&got_t2_logits, &ref_t2_logits, "Turn 2 <think>-stripped");
        engine
            .park_idle_session(&mut s_main, ParkReason::IdleTurnEnd, &cancel_false)
            .unwrap();

        // 3. Concurrent session forks (Fork A & Fork B) branching from Turn 2's tip_t2 milestone!
        // Fork A adopts the warm VRAM slot and saves its TurnPreThink leaf at tip_fa.
        // Fork B triggers materialize_owner_anywhere on Fork A's slot, promotes tip_t2 to
        // AnchorKind::Fork, restores into a separate session slot, and decodes concurrently with
        // Fork A via interleaved decode_window!
        let mut s_fork_b = engine.new_session().expect("Fork B session");
        engine
            .reset_for_request(&mut s_main, prompt_fork_a.len(), Some(decode_steps), true)
            .unwrap();
        let restored_fa =
            ExecutorOps::restore_prefix_under(&mut engine, &mut s_main, &prompt_fork_a, tip_fa)
                .expect("Fork A restore from tip_t2");
        assert_eq!(restored_fa, tip_t2);
        ExecutorOps::prefill(
            &mut engine,
            &mut s_main,
            &prompt_fork_a[restored_fa..tip_fa],
        )
        .unwrap();
        assert!(
            ExecutorOps::save_semantic_anchor(
                &mut engine,
                &s_main,
                &prompt_fork_a[..tip_fa],
                AnchorKind::TurnPreThink,
                &cancel_false,
            )
            .unwrap()
        );
        ExecutorOps::prefill(&mut engine, &mut s_main, &prompt_fork_a[tip_fa..]).unwrap();

        engine
            .reset_for_request(&mut s_fork_b, prompt_fork_b.len(), Some(decode_steps), true)
            .unwrap();
        let restored_fb =
            ExecutorOps::restore_prefix_under(&mut engine, &mut s_fork_b, &prompt_fork_b, tip_fb)
                .expect("Fork B restore from promoted Fork tip_t2");
        assert_eq!(restored_fb, tip_t2);
        let tel_fork = ExecutorOps::session_park_telemetry_arc(&engine)
            .unwrap()
            .snapshot();
        assert!(
            tel_fork.anchor_hits_fork >= 1,
            "Fork B must promote tip_t2 to AnchorKind::Fork and increment anchor_hits_fork: {tel_fork:?}"
        );
        ExecutorOps::prefill(
            &mut engine,
            &mut s_fork_b,
            &prompt_fork_b[restored_fb..tip_fb],
        )
        .unwrap();
        assert!(
            ExecutorOps::save_semantic_anchor(
                &mut engine,
                &s_fork_b,
                &prompt_fork_b[..tip_fb],
                AnchorKind::TurnPreThink,
                &cancel_false,
            )
            .unwrap()
        );
        ExecutorOps::prefill(&mut engine, &mut s_fork_b, &prompt_fork_b[tip_fb..]).unwrap();

        let (mut g_fa, mut g_fb) = (
            greedy_gen(&bundle, decode_steps),
            greedy_gen(&bundle, decode_steps),
        );
        let (mut got_fa, mut got_fb) = (Vec::new(), Vec::new());
        while got_fa.len() < decode_steps as usize || got_fb.len() < decode_steps as usize {
            let batches = ExecutorOps::decode_window(
                &mut engine,
                &mut [&mut s_main, &mut s_fork_b],
                &mut [&mut g_fa, &mut g_fb],
            )
            .expect("Fork A+B concurrent decode_window");
            got_fa.extend_from_slice(&batches[0].as_ref().expect("Fork A row").tokens);
            got_fb.extend_from_slice(&batches[1].as_ref().expect("Fork B row").tokens);
        }
        assert_eq!(got_fa, ref_fa_toks, "Fork A concurrent greedy tokens");
        assert_eq!(got_fb, ref_fb_toks, "Fork B concurrent greedy tokens");
        let got_fa_logits = engine
            .final_pending_logits_for_test(&mut s_main)
            .expect("Fork A logits");
        let got_fb_logits = engine
            .final_pending_logits_for_test(&mut s_fork_b)
            .expect("Fork B logits");
        assert_bit_identical_logits(&got_fa_logits, &ref_fa_logits, "Fork A concurrent");
        assert_bit_identical_logits(&got_fb_logits, &ref_fb_logits, "Fork B concurrent");

        // 4. Pressure, cancellation, reset, bounded anchor eviction, and cold Samsung 990 PRO NVMe
        // restore of BOTH Root (via prompt_pressure) and promoted Fork milestone (via Fork B)!
        engine
            .park_idle_session(&mut s_main, ParkReason::Cancelled, &AtomicBool::new(true))
            .unwrap();
        engine
            .park_idle_session(&mut s_fork_b, ParkReason::IdleTurnEnd, &cancel_false)
            .unwrap();
        // Force physical eviction of warm Fork B by admitting a cold 4096-cell probe, then reset &
        // cancel it so VRAM is completely empty before cold NVMe restores.
        let mut s_evict = engine.new_session().expect("evict session");
        let dummy_big = make_prompt(99, 3_584);
        engine
            .reset_for_request(&mut s_evict, dummy_big.len(), Some(decode_steps), false)
            .unwrap();
        assert_eq!(engine.warm_idle_len(), 0);
        ExecutorOps::reset(&mut engine, &mut s_evict).unwrap();
        engine
            .park_idle_session(&mut s_evict, ParkReason::Cancelled, &AtomicBool::new(true))
            .unwrap();
        assert_eq!(engine.pool_free_cells(), ceiling);

        // Cold NVMe Root restore on prompt_pressure + saving its TurnPreThink exceeds max_entries=4
        // so bounded eviction MUST fire while preserving Root & promoted Fork!
        engine
            .reset_for_request(&mut s_main, prompt_pressure.len(), Some(decode_steps), true)
            .unwrap();
        let restored_p =
            ExecutorOps::restore_prefix_under(&mut engine, &mut s_main, &prompt_pressure, tip_p)
                .expect("cold NVMe Root restore");
        assert_eq!(restored_p, root_t1);
        ExecutorOps::prefill(
            &mut engine,
            &mut s_main,
            &prompt_pressure[restored_p..tip_p],
        )
        .unwrap();
        assert!(
            ExecutorOps::save_semantic_anchor(
                &mut engine,
                &s_main,
                &prompt_pressure[..tip_p],
                AnchorKind::TurnPreThink,
                &cancel_false,
            )
            .unwrap()
        );
        ExecutorOps::prefill(&mut engine, &mut s_main, &prompt_pressure[tip_p..]).unwrap();
        let mut g_p = greedy_gen(&bundle, decode_steps);
        let mut got_p = Vec::new();
        while got_p.len() < decode_steps as usize {
            let b = ExecutorOps::decode(&mut engine, &mut s_main, &mut g_p).unwrap();
            got_p.extend_from_slice(&b.tokens);
            if b.finish.is_some() {
                break;
            }
        }
        assert_eq!(got_p, ref_p_toks, "Cold NVMe Root restore greedy tokens");
        let got_p_logits = engine
            .final_pending_logits_for_test(&mut s_main)
            .expect("Cold NVMe Root logits");
        assert_bit_identical_logits(&got_p_logits, &ref_p_logits, "Cold NVMe Root restore");
        engine
            .park_idle_session(&mut s_main, ParkReason::Cancelled, &AtomicBool::new(true))
            .unwrap();

        // Cold NVMe restore of promoted Fork milestone (tip_t2) for a 3rd subagent branch
        // (Fork C) into a fresh Raon1Part -> must survive bounded eviction, promote from
        // Samsung 990 PRO NVMe, recapture CUDA Graphs, and produce bit-identical Fork C logits!
        let mut s_cold = engine.new_session().expect("cold Fork C session");
        engine
            .reset_for_request(&mut s_cold, prompt_fork_c.len(), Some(decode_steps), true)
            .unwrap();
        let restored_cold_fc =
            ExecutorOps::restore_prefix_under(&mut engine, &mut s_cold, &prompt_fork_c, tip_fc)
                .expect("cold NVMe Fork restore");
        assert_eq!(
            restored_cold_fc, tip_t2,
            "Promoted Fork milestone tip_t2 must survive eviction and restore cold from NVMe"
        );
        ExecutorOps::prefill(&mut engine, &mut s_cold, &prompt_fork_c[restored_cold_fc..]).unwrap();
        let mut g_cold = greedy_gen(&bundle, decode_steps);
        let mut got_cold_fc = Vec::new();
        while got_cold_fc.len() < decode_steps as usize {
            let b = ExecutorOps::decode(&mut engine, &mut s_cold, &mut g_cold).unwrap();
            got_cold_fc.extend_from_slice(&b.tokens);
            if b.finish.is_some() {
                break;
            }
        }
        assert_eq!(
            got_cold_fc, ref_fc_toks,
            "Cold NVMe Fork C restore greedy tokens"
        );
        assert!(
            engine.step_ref().device_ref().token_step_replayed(),
            "Cold NVMe Fork restore must recapture and replay CUDA Graphs"
        );
        let got_cold_logits = engine
            .final_pending_logits_for_test(&mut s_cold)
            .expect("Cold NVMe Fork C logits");
        assert_bit_identical_logits(&got_cold_logits, &ref_fc_logits, "Cold NVMe Fork C restore");

        let tel_final = ExecutorOps::session_park_telemetry_arc(&engine)
            .unwrap()
            .snapshot();
        assert!(tel_final.anchor_hits_root >= 1, "Root hits: {tel_final:?}");
        assert!(
            tel_final.anchor_hits_turn_pre_think >= 1,
            "TurnPreThink hits: {tel_final:?}"
        );
        assert!(tel_final.anchor_hits_fork >= 2, "Fork hits: {tel_final:?}");
        assert!(
            tel_final.restore_count_nvme > 0,
            "Cold NVMe restores: {tel_final:?}"
        );
        assert!(
            tel_final.gdn_anchors_evicted_total > 0,
            "Bounded anchor eviction must fire: {tel_final:?}"
        );
        assert!(
            tel_final.gdn_anchors_bytes <= 220 * 1024 * 1024,
            "GDN anchor memory must stay within 220 MiB cap: {tel_final:?}"
        );

        engine
            .park_idle_session(&mut s_cold, ParkReason::Cancelled, &AtomicBool::new(true))
            .unwrap();
        assert_eq!(engine.pool_free_cells(), ceiling);

        eprintln!(
            "raon1 r5 gate PASS: root_toks={} tip_t1={} tip_t2={} hits_root={} hits_pre_think={} hits_fork={} nvme_restores={} gdn_bytes_mib={:.2} gdn_evicted={} graph_replayed={} free_cells={}/{}",
            root_t1,
            tip_t1,
            tip_t2,
            tel_final.anchor_hits_root,
            tel_final.anchor_hits_turn_pre_think,
            tel_final.anchor_hits_fork,
            tel_final.restore_count_nvme,
            tel_final.gdn_anchors_bytes as f64 / (1024.0 * 1024.0),
            tel_final.gdn_anchors_evicted_total,
            engine.step_ref().device_ref().token_step_replayed(),
            engine.pool_free_cells(),
            ceiling,
        );

        engine.step_mut().clear_park_anchors_for_test();
        let _ = std::fs::remove_dir_all(&spill_dir);
    }

    fn process_rss_mib() -> f64 {
        let Ok(status) = std::fs::read_to_string("/proc/self/status") else {
            return 0.0;
        };
        let kb: u64 = status
            .lines()
            .find_map(|line| line.strip_prefix("VmRSS:"))
            .and_then(|rest| rest.split_whitespace().next())
            .and_then(|num| num.parse().ok())
            .unwrap_or(0);
        kb as f64 / 1024.0
    }

    fn slo_goodput_pct(samples: &[f64], budget_ms: f64) -> f64 {
        if samples.is_empty() {
            return 0.0;
        }
        let ok = samples.iter().filter(|&&ms| ms <= budget_ms).count();
        (ok as f64) * 100.0 / (samples.len() as f64)
    }

    fn dir_bytes_recursive(path: &Path) -> u64 {
        let Ok(rd) = std::fs::read_dir(path) else {
            return 0;
        };
        let mut total = 0u64;
        for entry in rd.flatten() {
            let p = entry.path();
            if p.is_dir() {
                total = total.saturating_add(dir_bytes_recursive(&p));
            } else if let Ok(meta) = entry.metadata() {
                total = total.saturating_add(meta.len());
            }
        }
        total
    }

    /// Full 256K Raon-1 R5 semantic-anchor soak qualification (configurable via
    /// `FIFI_RAON_R5_SOAK_CTX_TOKENS`, default 8,192 for short driver verification; set to
    /// `260096` for full RTX 3090 natural-pool 256K qualification).
    ///
    /// Covers:
    /// - Natural RTX 3090 physical pool admission (no artificial pool enlargement) + pre-stream
    ///   oversubscription refusal without OOM;
    /// - Matched cold baseline TTFT, prefill throughput, and NVML hardware GPU energy;
    /// - Above-watermark Auto physical VRAM reclamation and cold NVMe restoration;
    /// - Root / Fork / TurnPreThink exact greedy parity and independent branch ownership;
    /// - 3 repeated pressure/evict/restore cycles tracking VRAM and Host VmRSS drift;
    /// - Concurrent Session A + 256K Session B ITL, aggregate decode throughput, and SLO goodput;
    /// - Mid-lifecycle cancellation zero-leak verification;
    /// - Targeted NVMe checkpoint corruption -> safe ancestor fallback -> healing -> re-restore.
    #[test]
    #[ignore = "needs RAON_Q4_KM and an RTX 3090-class CUDA device; run with --ignored"]
    fn cuda_raon1_r5_256k_soak_qual() {
        use crate::sched::job::PrefixSource;
        use crate::server::NvmlEnergyMeter;
        use std::time::Instant;

        let path = PathBuf::from(
            std::env::var("RAON_Q4_KM").expect("RAON_Q4_KM names the Raon-1 Q4_K_M GGUF file"),
        );
        assert!(
            device_present("cuda_raon1_r5_256k_soak_qual"),
            "needs a CUDA device"
        );
        let requested_ctx: usize = std::env::var("FIFI_RAON_R5_SOAK_CTX_TOKENS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(8_192);
        assert!(
            requested_ctx >= 4_096 && requested_ctx.is_multiple_of(CHUNK),
            "FIFI_RAON_R5_SOAK_CTX_TOKENS={requested_ctx} must be >= 4096 and multiple of {CHUNK}"
        );

        let bundle =
            crate::tokenizer::gguf::bundle_from_gguf_for(&path, crate::family::RAON1_PROTOCOL)
                .expect("load Raon-1 tokenizer from GGUF");
        let eos = bundle.eos_token_ids().to_vec();
        let vocab = usize::try_from(bundle.vocab_size()).expect("vocab fits usize");
        let text_identity = *bundle.identity();

        let spill_dir = std::env::var("FIFI_RAON_R5_SOAK_NVME_DIR")
            .map(PathBuf::from)
            .unwrap_or_else(|_| temp_spill_dir("r5-256k-soak"));
        ensure_owner_only_dir(&spill_dir);

        // For 256K qualification (>= 200K), use natural RTX 3090 admission (`None`) so the KV
        // pool is never artificially enlarged beyond what the GPU physically admits. For smaller
        // driver smoke runs, pick a tight ceiling so `requested_ctx` sits above the 85% watermark.
        let requested_limit = if requested_ctx >= 200_000 {
            None
        } else {
            Some((requested_ctx + 2_048).div_ceil(1_024) * 1_024)
        };
        let model = Raon1Device::load_pooled(&path, requested_limit, &mut |_| {})
            .expect("load_pooled Raon-1 R5 soak");
        let ceiling = model.ceiling_cells();
        let vram_free_after_load = model.free_device_bytes().expect("free VRAM after load");
        let vram_total = u64::try_from(
            model
                .shortlist_io()
                .ctx
                .memory_info()
                .expect("VRAM memory_info")
                .total,
        )
        .unwrap_or(0);
        let header = model.weights_header().clone();
        let pos_enc = model.position_encoding();
        let shape = model.snapshot_shape();

        // Reserve 1,024 cells for concurrent Session A (512 prompt + 64 decode) and 1,024 cells
        // for Session B delta + decode so concurrent 256K fits exactly within natural `ceiling`.
        let full_ctx = requested_ctx.min((ceiling.saturating_sub(2_048) / CHUNK) * CHUNK);
        let root_tokens = 4_096usize.min(full_ctx / 4).max(CHUNK);
        let fork_tokens = full_ctx.saturating_sub(6 * CHUNK).max(root_tokens + CHUNK);
        assert!(
            root_tokens < fork_tokens && fork_tokens < full_ctx,
            "invalid hierarchy root={root_tokens} fork={fork_tokens} full={full_ctx} ceiling={ceiling}"
        );

        let park_cfg = SessionParkConfig {
            session_park: true,
            park_mode: Some(SessionParkMode::Auto),
            semantic_anchors: true,
            max_entries: 8,
            max_anchors_per_lineage: 4,
            gdn_budget_bytes: 512 * 1024 * 1024,
            park_budget_bytes: 16 * 147_456,
            nvme_dir: Some(spill_dir.clone()),
            nvme_max_bytes: Some(8u64 << 30),
            ..SessionParkConfig::default()
        };
        let park = {
            let io = model.shortlist_io();
            let (state, _) = model.step_state();
            Some(
                SessionParkStore::from_step_state_config(
                    io.ctx,
                    state,
                    &header,
                    &text_identity,
                    &pos_enc,
                    park_cfg,
                )
                .expect("open R5 soak SessionParkStore"),
            )
        };
        let (mut engine, mut s_b) = finish_pooled_step_host(
            model,
            eos,
            vocab,
            CHUNK,
            3,
            false,
            shape,
            StoreLimits {
                roots: 0,
                entries: 0,
            },
            None,
            park,
        )
        .expect("build Raon-1 R5 soak engine");
        let tel = ExecutorOps::session_park_telemetry_arc(&engine).expect("r5 soak tel");
        let energy_meter = NvmlEnergyMeter::open();

        let decode_steps = 16u32;
        let sibling_decode_steps = 64u32;
        let cancel_false = AtomicBool::new(false);

        let root = make_prompt(17, root_tokens + 1);
        let mut fork_prefix = root.clone();
        fork_prefix.extend_from_slice(&make_prompt(23, fork_tokens - root_tokens));
        let mut prompt_t1 = fork_prefix.clone();
        prompt_t1.extend_from_slice(&make_prompt(31, full_ctx - fork_tokens));
        let mut prompt_t2_strip = prompt_t1.clone();
        prompt_t2_strip.extend_from_slice(&make_prompt(47, 64));
        let mut prompt_fork_a = fork_prefix.clone();
        prompt_fork_a.extend_from_slice(&make_prompt(59, 64));
        let mut prompt_fork_b = fork_prefix.clone();
        prompt_fork_b.extend_from_slice(&make_prompt(71, 64));
        let mut prompt_root_sib = root.clone();
        prompt_root_sib.extend_from_slice(&make_prompt(83, 64));
        let prompt_a = make_prompt(97, 512);

        let mut peak_vram_used_bytes = vram_total.saturating_sub(vram_free_after_load);
        let sample_peak = |eng: &PooledSessions<PooledStepHost<Raon1Device>>, peak: &mut u64| {
            if let Some(free) = eng.step_ref().device_ref().free_device_bytes() {
                *peak = (*peak).max(vram_total.saturating_sub(free));
            }
        };

        // 1. Matched Cold Baseline: TTFT, throughput, NVML GPU energy, peak VRAM, exact golden.
        let cold_e0 = energy_meter.energy_mj();
        let cold_t0 = Instant::now();
        engine
            .reset_for_request(&mut s_b, prompt_t2_strip.len(), Some(decode_steps), false)
            .expect("cold reset");
        ExecutorOps::prefill(&mut engine, &mut s_b, &prompt_t2_strip).expect("cold prefill");
        let mut g_cold = greedy_gen(&bundle, decode_steps);
        let first_cold =
            ExecutorOps::decode(&mut engine, &mut s_b, &mut g_cold).expect("cold tok1");
        let cold_ttft_ms = cold_t0.elapsed().as_secs_f64() * 1_000.0;
        let cold_energy_j = energy_meter.delta_joules(cold_e0);
        let cold_prefill_tok_s =
            (prompt_t2_strip.len() as f64) / (cold_ttft_ms / 1_000.0).max(1e-6);
        let cold_mean_power_w = cold_energy_j.map(|j| j / (cold_ttft_ms / 1_000.0).max(1e-6));
        sample_peak(&engine, &mut peak_vram_used_bytes);
        let mut ref_t2_strip = first_cold.tokens;
        while ref_t2_strip.len() < decode_steps as usize {
            let b = ExecutorOps::decode(&mut engine, &mut s_b, &mut g_cold).expect("cold decode");
            ref_t2_strip.extend_from_slice(&b.tokens);
            if b.finish.is_some() {
                break;
            }
        }
        engine
            .park_idle_session(&mut s_b, ParkReason::Cancelled, &AtomicBool::new(true))
            .expect("cold cancel reclaim");

        // Independent matched cold goldens for Root sibling, Fork A, and Session A.
        let ref_root_sib = run_solo_greedy(
            &mut engine,
            &mut s_b,
            &bundle,
            &[&root, &prompt_root_sib[root.len()..]],
            decode_steps,
        );
        let ref_fork_a = run_solo_greedy(
            &mut engine,
            &mut s_b,
            &bundle,
            &[
                &root,
                &fork_prefix[root.len()..],
                &prompt_fork_a[fork_prefix.len()..],
            ],
            decode_steps,
        );
        let ref_a = run_solo_greedy(
            &mut engine,
            &mut s_b,
            &bundle,
            &[&prompt_a],
            sibling_decode_steps,
        );
        engine.step_mut().clear_park_anchors_for_test();
        assert_eq!(engine.pool_free_cells(), ceiling);

        // 2. Solo Session A decode baseline: ITL P50/P95/P99, solo tok/s, SLO goodput.
        let mut s_a = engine.new_session().expect("session A");
        engine
            .reset_for_request(&mut s_a, prompt_a.len(), Some(sibling_decode_steps), false)
            .expect("session A baseline reset");
        ExecutorOps::prefill(&mut engine, &mut s_a, &prompt_a).expect("session A baseline prefill");
        let mut g_a_base = greedy_gen(&bundle, sibling_decode_steps);
        let mut itl_solo_ms = Vec::new();
        let mut got_a_base = Vec::new();
        let mut solo_steady_t0: Option<Instant> = None;
        while got_a_base.len() < sibling_decode_steps as usize {
            let t0 = Instant::now();
            let b =
                ExecutorOps::decode(&mut engine, &mut s_a, &mut g_a_base).expect("solo A decode");
            let dt = t0.elapsed().as_secs_f64() * 1_000.0;
            if !got_a_base.is_empty() {
                if solo_steady_t0.is_none() {
                    solo_steady_t0 = Some(t0);
                }
                itl_solo_ms.push(dt);
            }
            got_a_base.extend_from_slice(&b.tokens);
            if b.finish.is_some() {
                break;
            }
        }
        let solo_steady_s = solo_steady_t0
            .map(|t| t.elapsed().as_secs_f64())
            .unwrap_or(0.0)
            .max(1e-6);
        let solo_decode_tok_s = (itl_solo_ms.len() as f64) / solo_steady_s;
        assert_eq!(got_a_base, ref_a, "solo Session A parity");
        engine
            .park_idle_session(&mut s_a, ParkReason::Cancelled, &AtomicBool::new(true))
            .expect("solo A reclaim");

        let baseline_free_vram = engine
            .step_ref()
            .device_ref()
            .free_device_bytes()
            .expect("baseline free VRAM");
        let baseline_rss_mib = process_rss_mib();

        // 3. Build Root + Fork + TurnPreThink in one pass and verify above-watermark Auto evict.
        engine
            .reset_for_request(&mut s_b, prompt_t1.len(), Some(decode_steps), true)
            .expect("anchor build reset");
        let full_alloc_pct = (ceiling - engine.pool_free_cells()) * 100 / ceiling;
        assert!(
            full_alloc_pct >= 85,
            "full context must exercise above-watermark (>=85%) pressure; got {full_alloc_pct}%"
        );
        ExecutorOps::prefill(&mut engine, &mut s_b, &root).expect("prefill root");
        let root_save_t0 = Instant::now();
        assert!(
            engine
                .save_semantic_anchor(&s_b, &root, AnchorKind::Root, &cancel_false)
                .expect("save Root")
        );
        let root_save_ms = root_save_t0.elapsed().as_secs_f64() * 1_000.0;

        ExecutorOps::prefill(&mut engine, &mut s_b, &fork_prefix[root.len()..])
            .expect("prefill fork_prefix");
        let fork_save_t0 = Instant::now();
        assert!(
            engine
                .save_semantic_anchor(&s_b, &fork_prefix, AnchorKind::Fork, &cancel_false)
                .expect("save Fork")
        );
        let fork_save_ms = fork_save_t0.elapsed().as_secs_f64() * 1_000.0;

        ExecutorOps::prefill(&mut engine, &mut s_b, &prompt_t1[fork_prefix.len()..])
            .expect("prefill TurnPreThink tail");
        let tpt_save_t0 = Instant::now();
        assert!(
            engine
                .save_semantic_anchor(&s_b, &prompt_t1, AnchorKind::TurnPreThink, &cancel_false)
                .expect("save TurnPreThink")
        );
        let tpt_save_ms = tpt_save_t0.elapsed().as_secs_f64() * 1_000.0;
        let _ = decode_exact_steps(&mut engine, &mut s_b, &bundle, 4);
        sample_peak(&engine, &mut peak_vram_used_bytes);

        let vram_live_before_evict = engine
            .step_ref()
            .device_ref()
            .free_device_bytes()
            .expect("live free VRAM before evict");
        let evict_t0 = Instant::now();
        engine
            .park_idle_session(&mut s_b, ParkReason::IdleTurnEnd, &cancel_false)
            .expect("above-watermark IdleTurnEnd");
        let auto_evict_ms = evict_t0.elapsed().as_secs_f64() * 1_000.0;
        assert_eq!(
            engine.warm_idle_len(),
            0,
            "above-watermark Auto IdleTurnEnd must physically evict"
        );
        assert_eq!(engine.pool_free_cells(), ceiling);
        let vram_after_evict = engine
            .step_ref()
            .device_ref()
            .free_device_bytes()
            .expect("free VRAM after evict");
        let physical_reclaimed_mib =
            vram_after_evict.saturating_sub(vram_live_before_evict) as f64 / (1024.0 * 1024.0);
        assert!(
            physical_reclaimed_mib >= 48.0,
            "expected >= 48 MiB physical VRAM reclamation; got {physical_reclaimed_mib:.2} MiB"
        );
        assert!(tel.snapshot().parked_blocks_nvme > 0);

        // 4. Three repeated 256K pressure cycles:
        //    - Cycle 1: solo NVMe restore + graph recapture + Auto eviction
        //    - Cycle 2: concurrent Session A + 256K Session B NVMe restore + dual-window ITL /
        //      aggregate throughput / SLO goodput + pre-stream admission refusal probe
        //    - Cycle 3: NVMe restore + mid-lifecycle cancellation zero-leak verification
        let mut cycle_metrics = Vec::new();
        let mut itl_dual_ms = Vec::new();
        let dual_agg_tok_s;
        let mut concurrent_restore_ttft_ms = 0.0f64;
        let mut concurrent_restore_energy_j: Option<f64> = None;
        let admission_refused_busy;
        let admission_refused_oversized;
        let cancel_reclaimed_mib;

        // Cycle 1: solo NVMe restore.
        {
            let e0 = energy_meter.energy_mj();
            let t0 = Instant::now();
            engine
                .reset_for_request(&mut s_b, prompt_t2_strip.len(), Some(decode_steps), true)
                .expect("cycle1 reset");
            let r = ExecutorOps::restore_prefix(&mut engine, &mut s_b, &prompt_t2_strip)
                .expect("cycle1 restore");
            let restore_only_ms = t0.elapsed().as_secs_f64() * 1_000.0;
            assert_eq!(r, prompt_t1.len());
            assert_eq!(
                ExecutorOps::prefix_report(&engine)
                    .expect("c1 rep")
                    .tier
                    .source,
                PrefixSource::Disk
            );
            ExecutorOps::prefill(&mut engine, &mut s_b, &prompt_t2_strip[r..]).expect("c1 delta");
            let mut g = greedy_gen(&bundle, decode_steps);
            let first = ExecutorOps::decode(&mut engine, &mut s_b, &mut g).expect("c1 tok1");
            let ttft_ms = t0.elapsed().as_secs_f64() * 1_000.0;
            let energy_j = energy_meter.delta_joules(e0);
            sample_peak(&engine, &mut peak_vram_used_bytes);
            let mut got = first.tokens;
            while got.len() < decode_steps as usize {
                let b = ExecutorOps::decode(&mut engine, &mut s_b, &mut g).expect("c1 dec");
                got.extend_from_slice(&b.tokens);
                if b.finish.is_some() {
                    break;
                }
            }
            assert_eq!(got, ref_t2_strip, "cycle 1 exact parity");
            assert!(
                engine.step_ref().device_ref().token_step_replayed(),
                "cycle 1 graph recapture"
            );
            engine
                .park_idle_session(&mut s_b, ParkReason::IdleTurnEnd, &cancel_false)
                .expect("cycle 1 auto evict");
            assert_eq!(engine.warm_idle_len(), 0);
            assert_eq!(engine.pool_free_cells(), ceiling);
            let free_vram = engine
                .step_ref()
                .device_ref()
                .free_device_bytes()
                .expect("c1 free VRAM");
            cycle_metrics.push(serde_json::json!({
                "cycle": 1,
                "mode": "solo_nvme_restore",
                "restore_only_ms": restore_only_ms,
                "ttft_ms": ttft_ms,
                "energy_j": energy_j,
                "post_free_vram_mib": free_vram as f64 / (1024.0 * 1024.0),
                "post_rss_mib": process_rss_mib(),
            }));
        }

        // Cycle 2: concurrent Session A + 256K Session B + admission refusal + dual-window.
        {
            engine
                .reset_for_request(&mut s_a, prompt_a.len(), Some(sibling_decode_steps), false)
                .expect("c2 A reset");
            ExecutorOps::prefill(&mut engine, &mut s_a, &prompt_a).expect("c2 A prefill");
            let mut g_a = greedy_gen(&bundle, sibling_decode_steps);
            let mut got_a = Vec::new();
            for _ in 0..8 {
                let b = ExecutorOps::decode(&mut engine, &mut s_a, &mut g_a).expect("c2 A warm");
                got_a.extend_from_slice(&b.tokens);
            }

            let e0 = energy_meter.energy_mj();
            let t0 = Instant::now();
            engine
                .reset_for_request(&mut s_b, prompt_t2_strip.len(), Some(decode_steps), true)
                .expect("c2 B reset");
            let r = ExecutorOps::restore_prefix(&mut engine, &mut s_b, &prompt_t2_strip)
                .expect("c2 B restore");
            let restore_only_ms = t0.elapsed().as_secs_f64() * 1_000.0;
            assert_eq!(r, prompt_t1.len());
            assert_eq!(
                ExecutorOps::prefix_report(&engine)
                    .expect("c2 rep")
                    .tier
                    .source,
                PrefixSource::Disk
            );
            ExecutorOps::prefill(&mut engine, &mut s_b, &prompt_t2_strip[r..]).expect("c2 B delta");
            sample_peak(&engine, &mut peak_vram_used_bytes);

            // Admission Gate 10: while Session A + 256K Session B fill the natural pool, a
            // competing live session or request must refuse cleanly pre-stream without OOM.
            admission_refused_busy = match engine.new_session() {
                Err(_) => true,
                Ok(mut s_c) => {
                    let refused = engine
                        .reset_for_request(&mut s_c, 2_048, Some(decode_steps), false)
                        .is_err();
                    drop(s_c);
                    refused
                }
            };
            admission_refused_oversized = engine.check_prompt(ceiling + 1_024).is_err();
            assert!(
                admission_refused_busy,
                "competing request over exhausted pool must refuse pre-stream"
            );
            assert!(
                admission_refused_oversized,
                "prompt exceeding pool ceiling must refuse pre-stream"
            );

            let mut g_b = greedy_gen(&bundle, decode_steps);
            let mut got_b = Vec::new();
            let mut dual_steady_t0: Option<Instant> = None;
            while got_b.len() < decode_steps as usize {
                let step_t0 = Instant::now();
                let batches = ExecutorOps::decode_window(
                    &mut engine,
                    &mut [&mut s_a, &mut s_b],
                    &mut [&mut g_a, &mut g_b],
                )
                .expect("c2 decode_window");
                let step_ms = step_t0.elapsed().as_secs_f64() * 1_000.0;
                if got_b.is_empty() {
                    concurrent_restore_ttft_ms = t0.elapsed().as_secs_f64() * 1_000.0;
                    concurrent_restore_energy_j = energy_meter.delta_joules(e0);
                } else {
                    if dual_steady_t0.is_none() {
                        dual_steady_t0 = Some(step_t0);
                    }
                    itl_dual_ms.push(step_ms);
                }
                got_a.extend_from_slice(&batches[0].as_ref().expect("row A").tokens);
                got_b.extend_from_slice(&batches[1].as_ref().expect("row B").tokens);
            }
            let dual_steady_s = dual_steady_t0
                .map(|t| t.elapsed().as_secs_f64())
                .unwrap_or(0.0)
                .max(1e-6);
            // Each steady-state dual_window step generates 2 decode tokens (1 for A + 1 for B).
            dual_agg_tok_s = (2.0 * itl_dual_ms.len() as f64) / dual_steady_s;

            while got_a.len() < sibling_decode_steps as usize {
                let b = ExecutorOps::decode(&mut engine, &mut s_a, &mut g_a).expect("c2 A tail");
                got_a.extend_from_slice(&b.tokens);
                if b.finish.is_some() {
                    break;
                }
            }
            assert_eq!(got_b, ref_t2_strip, "cycle 2 concurrent Session B parity");
            assert_eq!(got_a, ref_a, "cycle 2 concurrent Session A parity");

            engine
                .park_idle_session(&mut s_b, ParkReason::IdleTurnEnd, &cancel_false)
                .expect("c2 B auto evict");
            engine
                .park_idle_session(&mut s_a, ParkReason::Cancelled, &AtomicBool::new(true))
                .expect("c2 A cancel reclaim");
            assert_eq!(engine.warm_idle_len(), 0);
            assert_eq!(engine.pool_free_cells(), ceiling);
            let free_vram = engine
                .step_ref()
                .device_ref()
                .free_device_bytes()
                .expect("c2 free VRAM");
            cycle_metrics.push(serde_json::json!({
                "cycle": 2,
                "mode": "concurrent_nvme_restore_and_dual_window",
                "restore_only_ms": restore_only_ms,
                "ttft_ms": concurrent_restore_ttft_ms,
                "energy_j": concurrent_restore_energy_j,
                "post_free_vram_mib": free_vram as f64 / (1024.0 * 1024.0),
                "post_rss_mib": process_rss_mib(),
            }));
        }

        // Cycle 3: NVMe restore + mid-lifecycle cancellation zero-leak verification (Gate 9).
        {
            let e0 = energy_meter.energy_mj();
            let t0 = Instant::now();
            engine
                .reset_for_request(&mut s_b, prompt_t2_strip.len(), Some(decode_steps), true)
                .expect("c3 reset");
            let r = ExecutorOps::restore_prefix(&mut engine, &mut s_b, &prompt_t2_strip)
                .expect("c3 restore");
            let restore_only_ms = t0.elapsed().as_secs_f64() * 1_000.0;
            assert_eq!(r, prompt_t1.len());
            ExecutorOps::prefill(&mut engine, &mut s_b, &prompt_t2_strip[r..]).expect("c3 delta");
            let partial = decode_exact_steps(&mut engine, &mut s_b, &bundle, 4);
            let ttft_ms = t0.elapsed().as_secs_f64() * 1_000.0;
            let energy_j = energy_meter.delta_joules(e0);
            assert_eq!(
                partial,
                ref_t2_strip[..4],
                "cycle 3 pre-cancel exact parity"
            );
            assert!(engine.step_ref().device_ref().token_step_replayed());

            let anchors_before_cancel = engine.step_ref().park_store_anchor_count_for_test();
            let vram_before_cancel = engine
                .step_ref()
                .device_ref()
                .free_device_bytes()
                .expect("pre-cancel free VRAM");
            engine
                .park_idle_session(&mut s_b, ParkReason::Cancelled, &AtomicBool::new(true))
                .expect("c3 cancel");
            assert_eq!(engine.warm_idle_len(), 0);
            assert_eq!(engine.pool_free_cells(), ceiling);
            assert_eq!(
                engine.step_ref().park_store_anchor_count_for_test(),
                anchors_before_cancel,
                "cancelled session must not leave a spurious anchor behind"
            );
            let vram_after_cancel = engine
                .step_ref()
                .device_ref()
                .free_device_bytes()
                .expect("post-cancel free VRAM");
            cancel_reclaimed_mib =
                vram_after_cancel.saturating_sub(vram_before_cancel) as f64 / (1024.0 * 1024.0);
            assert!(
                cancel_reclaimed_mib >= 48.0,
                "cancelled 256K session must return physical VRAM; got {cancel_reclaimed_mib:.2} MiB"
            );
            cycle_metrics.push(serde_json::json!({
                "cycle": 3,
                "mode": "nvme_restore_and_mid_lifecycle_cancel",
                "restore_only_ms": restore_only_ms,
                "ttft_ms": ttft_ms,
                "energy_j": energy_j,
                "cancel_reclaimed_mib": cancel_reclaimed_mib,
                "post_free_vram_mib": vram_after_cancel as f64 / (1024.0 * 1024.0),
                "post_rss_mib": process_rss_mib(),
            }));
        }

        // 5. Gate 6: Corrupt one TurnPreThink-only NVMe block -> verify safe fallback to intact
        //    Fork ancestor -> exact parity -> heal/re-save TurnPreThink -> evict -> verify healed
        //    TurnPreThink restores cleanly from NVMe with exact parity.
        assert!(
            engine
                .step_mut()
                .corrupt_park_nvme_block_for_test(&prompt_t1, fork_tokens / 128),
            "must corrupt a TurnPreThink-only NVMe block above fork_tokens"
        );
        let fallback_t0 = Instant::now();
        engine
            .reset_for_request(&mut s_b, prompt_t2_strip.len(), Some(decode_steps), true)
            .expect("corrupt fallback reset");
        let r_fallback = ExecutorOps::restore_prefix(&mut engine, &mut s_b, &prompt_t2_strip)
            .expect("corrupt fallback restore");
        assert_eq!(
            r_fallback,
            fork_prefix.len(),
            "corrupt TurnPreThink must fall back cleanly to intact Fork ancestor"
        );
        ExecutorOps::prefill(&mut engine, &mut s_b, &prompt_t1[r_fallback..])
            .expect("fallback recompute delta to TurnPreThink");
        assert!(
            engine
                .save_semantic_anchor(&s_b, &prompt_t1, AnchorKind::TurnPreThink, &cancel_false)
                .expect("heal re-save TurnPreThink"),
            "healed TurnPreThink save must succeed"
        );
        ExecutorOps::prefill(&mut engine, &mut s_b, &prompt_t2_strip[prompt_t1.len()..])
            .expect("fallback suffix prefill");
        let got_fallback = decode_exact_steps(&mut engine, &mut s_b, &bundle, decode_steps);
        let corrupt_fallback_and_heal_ms = fallback_t0.elapsed().as_secs_f64() * 1_000.0;
        assert_eq!(got_fallback, ref_t2_strip, "corrupt fallback exact parity");
        engine
            .park_idle_session(&mut s_b, ParkReason::IdleTurnEnd, &cancel_false)
            .expect("evict & materialize healed TurnPreThink to NVMe");
        assert_eq!(engine.pool_free_cells(), ceiling);

        let heal_t0 = Instant::now();
        engine
            .reset_for_request(&mut s_b, prompt_t2_strip.len(), Some(decode_steps), true)
            .expect("healed restore reset");
        let r_healed = ExecutorOps::restore_prefix(&mut engine, &mut s_b, &prompt_t2_strip)
            .expect("healed restore");
        assert_eq!(
            r_healed,
            prompt_t1.len(),
            "subsequent restore must hit newly healed TurnPreThink on NVMe"
        );
        assert_eq!(
            ExecutorOps::prefix_report(&engine)
                .expect("healed rep")
                .tier
                .source,
            PrefixSource::Disk
        );
        ExecutorOps::prefill(&mut engine, &mut s_b, &prompt_t2_strip[r_healed..])
            .expect("healed suffix");
        let got_healed = decode_exact_steps(&mut engine, &mut s_b, &bundle, decode_steps);
        let healed_restore_ttft_ms = heal_t0.elapsed().as_secs_f64() * 1_000.0;
        assert_eq!(got_healed, ref_t2_strip, "healed TurnPreThink exact parity");
        engine
            .park_idle_session(&mut s_b, ParkReason::Cancelled, &AtomicBool::new(true))
            .expect("healed reclaim");

        // 6. Gate 4: Root sibling + independent Fork A & Fork B branch ownership & exact parity.
        let root_t0 = Instant::now();
        engine
            .reset_for_request(&mut s_b, prompt_root_sib.len(), Some(decode_steps), true)
            .expect("root sib reset");
        let r_root = ExecutorOps::restore_prefix(&mut engine, &mut s_b, &prompt_root_sib)
            .expect("root sib restore");
        assert_eq!(r_root, root.len());
        ExecutorOps::prefill(&mut engine, &mut s_b, &prompt_root_sib[r_root..])
            .expect("root delta");
        let got_root = decode_exact_steps(&mut engine, &mut s_b, &bundle, decode_steps);
        let root_nvme_ttft_ms = root_t0.elapsed().as_secs_f64() * 1_000.0;
        assert_eq!(got_root, ref_root_sib, "Root sibling exact parity");
        engine
            .park_idle_session(&mut s_b, ParkReason::Cancelled, &AtomicBool::new(true))
            .expect("root reclaim");

        let fork_a_t0 = Instant::now();
        engine
            .reset_for_request(&mut s_b, prompt_fork_a.len(), Some(decode_steps), true)
            .expect("fork A reset");
        let r_fa = ExecutorOps::restore_prefix(&mut engine, &mut s_b, &prompt_fork_a)
            .expect("fork A restore");
        assert_eq!(r_fa, fork_prefix.len());
        ExecutorOps::prefill(&mut engine, &mut s_b, &prompt_fork_a[r_fa..]).expect("fork A delta");
        let got_fa_1 = decode_exact_steps(&mut engine, &mut s_b, &bundle, decode_steps);
        let fork_a_nvme_ttft_ms = fork_a_t0.elapsed().as_secs_f64() * 1_000.0;
        assert_eq!(got_fa_1, ref_fork_a, "Fork A exact cold parity");
        engine
            .park_idle_session(&mut s_b, ParkReason::Cancelled, &AtomicBool::new(true))
            .expect("fork A reclaim");

        engine
            .reset_for_request(&mut s_b, prompt_fork_b.len(), Some(decode_steps), true)
            .expect("fork B reset");
        let r_fb = ExecutorOps::restore_prefix(&mut engine, &mut s_b, &prompt_fork_b)
            .expect("fork B restore");
        assert_eq!(r_fb, fork_prefix.len());
        ExecutorOps::prefill(&mut engine, &mut s_b, &prompt_fork_b[r_fb..]).expect("fork B delta");
        let got_fb = decode_exact_steps(&mut engine, &mut s_b, &bundle, decode_steps);
        assert_ne!(
            got_fb, ref_fork_a,
            "Fork B divergent continuation must differ from Fork A"
        );
        engine
            .park_idle_session(&mut s_b, ParkReason::Cancelled, &AtomicBool::new(true))
            .expect("fork B reclaim");

        // Re-restore Fork A after Fork B to verify zero cross-branch state mutation.
        engine
            .reset_for_request(&mut s_b, prompt_fork_a.len(), Some(decode_steps), true)
            .expect("fork A replay reset");
        let r_fa2 = ExecutorOps::restore_prefix(&mut engine, &mut s_b, &prompt_fork_a)
            .expect("fork A replay restore");
        assert_eq!(r_fa2, fork_prefix.len());
        ExecutorOps::prefill(&mut engine, &mut s_b, &prompt_fork_a[r_fa2..])
            .expect("fork A replay delta");
        let got_fa_2 = decode_exact_steps(&mut engine, &mut s_b, &bundle, decode_steps);
        assert_eq!(
            got_fa_2, ref_fork_a,
            "Fork A re-restore after Fork B must remain bit-identical"
        );
        engine
            .park_idle_session(&mut s_b, ParkReason::Cancelled, &AtomicBool::new(true))
            .expect("fork A2 reclaim");
        assert_eq!(engine.pool_free_cells(), ceiling);

        let final_free_vram = engine
            .step_ref()
            .device_ref()
            .free_device_bytes()
            .expect("final free VRAM");
        let final_rss_mib = process_rss_mib();
        let vram_drift_mib =
            baseline_free_vram.abs_diff(final_free_vram) as f64 / (1024.0 * 1024.0);
        let cycle1_rss = cycle_metrics[0]["post_rss_mib"].as_f64().unwrap_or(0.0);
        let cycle3_rss = cycle_metrics[2]["post_rss_mib"].as_f64().unwrap_or(0.0);
        let cycle_rss_drift_mib = (cycle3_rss - cycle1_rss).max(0.0);
        assert!(
            vram_drift_mib <= 16.0,
            "final VRAM drift {vram_drift_mib:.2} MiB exceeds 16 MiB bound"
        );
        assert!(
            cycle_rss_drift_mib <= 256.0,
            "cycle 1->3 host VmRSS drift {cycle_rss_drift_mib:.2} MiB exceeds 256 MiB bound"
        );

        let snap = tel.snapshot();
        let solo_nvme_ttft_ms = cycle_metrics[0]["ttft_ms"].as_f64().unwrap_or(0.0);
        let solo_nvme_energy_j = cycle_metrics[0]["energy_j"].as_f64();
        let report = serde_json::json!({
            "config": {
                "requested_ctx": requested_ctx,
                "full_ctx": full_ctx,
                "root_tokens": root_tokens,
                "fork_tokens": fork_tokens,
                "natural_ceiling_cells": ceiling,
                "full_alloc_pct": full_alloc_pct,
                "vram_total_mib": vram_total as f64 / (1024.0 * 1024.0),
                "vram_free_after_load_mib": vram_free_after_load as f64 / (1024.0 * 1024.0),
                "peak_vram_used_mib": peak_vram_used_bytes as f64 / (1024.0 * 1024.0),
            },
            "cold_baseline": {
                "cold_ttft_ms": cold_ttft_ms,
                "cold_prefill_tok_s": cold_prefill_tok_s,
                "cold_energy_j": cold_energy_j,
                "cold_mean_power_w": cold_mean_power_w,
            },
            "pressure_and_restore": {
                "root_save_ms": root_save_ms,
                "fork_save_ms": fork_save_ms,
                "tpt_save_ms": tpt_save_ms,
                "auto_evict_ms": auto_evict_ms,
                "physical_reclaimed_mib": physical_reclaimed_mib,
                "solo_nvme_ttft_ms": solo_nvme_ttft_ms,
                "solo_nvme_speedup": cold_ttft_ms / solo_nvme_ttft_ms.max(0.001),
                "solo_nvme_energy_j": solo_nvme_energy_j,
                "concurrent_nvme_ttft_ms": concurrent_restore_ttft_ms,
                "concurrent_nvme_speedup": cold_ttft_ms / concurrent_restore_ttft_ms.max(0.001),
                "concurrent_nvme_energy_j": concurrent_restore_energy_j,
                "root_nvme_ttft_ms": root_nvme_ttft_ms,
                "fork_a_nvme_ttft_ms": fork_a_nvme_ttft_ms,
                "corrupt_fallback_and_heal_ms": corrupt_fallback_and_heal_ms,
                "healed_restore_ttft_ms": healed_restore_ttft_ms,
                "cancel_reclaimed_mib": cancel_reclaimed_mib,
                "admission_refused_busy": admission_refused_busy,
                "admission_refused_oversized": admission_refused_oversized,
            },
            "concurrent_slo": {
                "solo_itl_p50_ms": percentile_ms(&itl_solo_ms, 50.0),
                "solo_itl_p95_ms": percentile_ms(&itl_solo_ms, 95.0),
                "solo_itl_p99_ms": percentile_ms(&itl_solo_ms, 99.0),
                "solo_decode_tok_s": solo_decode_tok_s,
                "solo_slo_goodput_15ms_pct": slo_goodput_pct(&itl_solo_ms, 15.0),
                "solo_slo_goodput_20ms_pct": slo_goodput_pct(&itl_solo_ms, 20.0),
                "solo_slo_goodput_30ms_pct": slo_goodput_pct(&itl_solo_ms, 30.0),
                "solo_slo_goodput_50ms_pct": slo_goodput_pct(&itl_solo_ms, 50.0),
                "dual_itl_p50_ms": percentile_ms(&itl_dual_ms, 50.0),
                "dual_itl_p95_ms": percentile_ms(&itl_dual_ms, 95.0),
                "dual_itl_p99_ms": percentile_ms(&itl_dual_ms, 99.0),
                "dual_aggregate_tok_s": dual_agg_tok_s,
                "dual_slo_goodput_15ms_pct": slo_goodput_pct(&itl_dual_ms, 15.0),
                "dual_slo_goodput_20ms_pct": slo_goodput_pct(&itl_dual_ms, 20.0),
                "dual_slo_goodput_30ms_pct": slo_goodput_pct(&itl_dual_ms, 30.0),
                "dual_slo_goodput_50ms_pct": slo_goodput_pct(&itl_dual_ms, 50.0),
            },
            "memory_and_telemetry": {
                "cycles": cycle_metrics,
                "baseline_rss_mib": baseline_rss_mib,
                "final_rss_mib": final_rss_mib,
                "cycle_1_to_3_rss_drift_mib": cycle_rss_drift_mib,
                "vram_drift_mib": vram_drift_mib,
                "parked_blocks_nvme": snap.parked_blocks_nvme,
                "restore_count_nvme": snap.restore_count_nvme,
                "block_dedup_reused_total": snap.block_dedup_reused_total,
                "anchor_hits_root": snap.anchor_hits_root,
                "anchor_hits_fork": snap.anchor_hits_fork,
                "anchor_hits_turn_pre_think": snap.anchor_hits_turn_pre_think,
            },
        });
        if let Ok(out_path) = std::env::var("FIFI_RAON_R5_SOAK_REPORT_JSON") {
            std::fs::write(&out_path, serde_json::to_string_pretty(&report).unwrap())
                .expect("write R5 256K soak JSON report");
        }
        eprintln!(
            "=== Raon-1 R5 256K Soak PASS (full_ctx={full_ctx}, ceiling={ceiling}) ===\n{}",
            serde_json::to_string_pretty(&report).unwrap()
        );

        engine.step_mut().clear_park_anchors_for_test();
        let _ = std::fs::remove_dir_all(&spill_dir);
    }

    /// Natural-pool below-watermark warm-VRAM continuation (without artificially enlarging the
    /// RTX 3090 KV pool) + full 256K R5 + `step-state-v2` NVMe cross-restart qualification
    /// (configurable via `FIFI_RAON_R5_RESTART_CTX_TOKENS`, default 8,192; set to `260096` for
    /// full 256K qualification).
    #[test]
    #[ignore = "needs RAON_Q4_KM and an RTX 3090-class CUDA device; run with --ignored"]
    fn cuda_raon1_r5_256k_below_wm_and_restart_qual() {
        use crate::family::kv_disk::KvCacheSettings;
        use crate::family::session::SaveKind;
        use crate::sched::job::PrefixSource;
        use crate::server::NvmlEnergyMeter;
        use std::time::Instant;

        let path = PathBuf::from(
            std::env::var("RAON_Q4_KM").expect("RAON_Q4_KM names the Raon-1 Q4_K_M GGUF file"),
        );
        assert!(
            device_present("cuda_raon1_r5_256k_below_wm_and_restart_qual"),
            "needs a CUDA device"
        );
        let requested_ctx: usize = std::env::var("FIFI_RAON_R5_RESTART_CTX_TOKENS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(8_192);
        assert!(
            requested_ctx >= 4_096 && requested_ctx.is_multiple_of(CHUNK),
            "FIFI_RAON_R5_RESTART_CTX_TOKENS={requested_ctx} must be >= 4096 and multiple of {CHUNK}"
        );

        let bundle =
            crate::tokenizer::gguf::bundle_from_gguf_for(&path, crate::family::RAON1_PROTOCOL)
                .expect("load Raon-1 tokenizer from GGUF");
        let eos = bundle.eos_token_ids().to_vec();
        let vocab = usize::try_from(bundle.vocab_size()).expect("vocab fits usize");
        let text_identity = *bundle.identity();
        let decode_steps = 16u32;
        let cancel_false = AtomicBool::new(false);
        let energy_meter = NvmlEnergyMeter::open();

        let base_nvme = std::env::var("FIFI_RAON_R5_RESTART_NVME_DIR")
            .map(PathBuf::from)
            .unwrap_or_else(|_| temp_spill_dir("r5-256k-restart"));
        ensure_owner_only_dir(&base_nvme);
        let bw_spill_dir = base_nvme.join("park-bw");
        let run1_park_dir = base_nvme.join("park-run1");
        let run2_park_dir = base_nvme.join("park-run2");
        // Leave `kv_disk_dir` and spill subdirs uncreated so their openers create them 0700 owner-only.
        let kv_disk_dir = base_nvme.join("kv-disk");
        let _ = std::fs::remove_dir_all(&kv_disk_dir);
        let _ = std::fs::remove_dir_all(&bw_spill_dir);
        let _ = std::fs::remove_dir_all(&run1_park_dir);
        let _ = std::fs::remove_dir_all(&run2_park_dir);

        let requested_limit = if requested_ctx >= 200_000 {
            None
        } else {
            Some((requested_ctx + 2_048).div_ceil(1_024) * 1_024)
        };

        // Part A: Below-watermark warm-VRAM continuation inside the unmodified natural pool.
        let (
            natural_ceiling,
            full_ctx,
            full_256k_alloc_pct,
            below_wm_ctx,
            below_wm_alloc_pct,
            cold_bw_ttft_ms,
            cold_bw_prefill_tok_s,
            cold_bw_energy_j,
            warm_skip_ttft_ms,
            warm_skip_energy_j,
            tpt_defer_save_ms,
        );
        {
            let model = Raon1Device::load_pooled(&path, requested_limit, &mut |_| {})
                .expect("load_pooled Part A below-watermark");
            natural_ceiling = model.ceiling_cells();
            full_ctx = requested_ctx.min((natural_ceiling.saturating_sub(2_048) / CHUNK) * CHUNK);
            full_256k_alloc_pct = (full_ctx + CHUNK) * 100 / natural_ceiling;
            // Largest chunk-aligned context sitting comfortably below Auto's 85% watermark (~76-78%)
            // inside the unmodified natural pool.
            below_wm_ctx = (((natural_ceiling * 78) / 100) / CHUNK * CHUNK).max(2 * CHUNK);
            let root_tokens = 4_096usize.min(below_wm_ctx / 2).max(CHUNK);
            let header = model.weights_header().clone();
            let pos_enc = model.position_encoding();
            let shape = model.snapshot_shape();
            let park_cfg = SessionParkConfig {
                session_park: true,
                park_mode: Some(SessionParkMode::Auto),
                semantic_anchors: true,
                max_entries: 8,
                gdn_budget_bytes: 512 * 1024 * 1024,
                park_budget_bytes: 16 * 147_456,
                nvme_dir: Some(bw_spill_dir.clone()),
                nvme_max_bytes: Some(8u64 << 30),
                ..SessionParkConfig::default()
            };
            let park = {
                let io = model.shortlist_io();
                let (state, _) = model.step_state();
                Some(
                    SessionParkStore::from_step_state_config(
                        io.ctx,
                        state,
                        &header,
                        &text_identity,
                        &pos_enc,
                        park_cfg,
                    )
                    .expect("open Part A SessionParkStore"),
                )
            };
            let (mut engine, mut s1) = finish_pooled_step_host(
                model,
                eos.clone(),
                vocab,
                CHUNK,
                2,
                false,
                shape,
                StoreLimits {
                    roots: 0,
                    entries: 0,
                },
                None,
                park,
            )
            .expect("build Part A engine");

            let root = make_prompt(13, root_tokens + 1);
            let mut prompt_bw_t1 = root.clone();
            prompt_bw_t1.extend_from_slice(&make_prompt(29, below_wm_ctx - root_tokens));
            let mut prompt_bw_t2 = prompt_bw_t1.clone();
            prompt_bw_t2.extend_from_slice(&make_prompt(43, 64));

            // Cold below-watermark baseline.
            let e0 = energy_meter.energy_mj();
            let t0 = Instant::now();
            engine
                .reset_for_request(&mut s1, prompt_bw_t2.len(), Some(decode_steps), false)
                .expect("bw cold reset");
            ExecutorOps::prefill(&mut engine, &mut s1, &prompt_bw_t2).expect("bw cold prefill");
            let mut g_cold = greedy_gen(&bundle, decode_steps);
            let first =
                ExecutorOps::decode(&mut engine, &mut s1, &mut g_cold).expect("bw cold tok1");
            cold_bw_ttft_ms = t0.elapsed().as_secs_f64() * 1_000.0;
            cold_bw_energy_j = energy_meter.delta_joules(e0);
            cold_bw_prefill_tok_s =
                (prompt_bw_t2.len() as f64) / (cold_bw_ttft_ms / 1_000.0).max(1e-6);
            let mut ref_bw = first.tokens;
            while ref_bw.len() < decode_steps as usize {
                let b =
                    ExecutorOps::decode(&mut engine, &mut s1, &mut g_cold).expect("bw cold dec");
                ref_bw.extend_from_slice(&b.tokens);
                if b.finish.is_some() {
                    break;
                }
            }
            engine
                .park_idle_session(&mut s1, ParkReason::Cancelled, &AtomicBool::new(true))
                .expect("bw cold reclaim");
            engine.step_mut().clear_park_anchors_for_test();

            // Save Root + TurnPreThink (Auto DeferBlocks), decode 4 <think> tokens, park warm.
            engine
                .reset_for_request(&mut s1, prompt_bw_t1.len(), Some(decode_steps), true)
                .expect("bw save reset");
            below_wm_alloc_pct =
                (natural_ceiling - engine.pool_free_cells()) * 100 / natural_ceiling;
            assert!(
                below_wm_alloc_pct < 85,
                "below-watermark test must sit < 85%; got {below_wm_alloc_pct}%"
            );
            ExecutorOps::prefill(&mut engine, &mut s1, &root).expect("bw root prefill");
            assert!(
                engine
                    .save_semantic_anchor(&s1, &root, AnchorKind::Root, &cancel_false)
                    .expect("bw save Root")
            );
            ExecutorOps::prefill(&mut engine, &mut s1, &prompt_bw_t1[root.len()..])
                .expect("bw t1 prefill");
            let defer_t0 = Instant::now();
            assert!(
                engine
                    .save_semantic_anchor(
                        &s1,
                        &prompt_bw_t1,
                        AnchorKind::TurnPreThink,
                        &cancel_false
                    )
                    .expect("bw save TurnPreThink")
            );
            tpt_defer_save_ms = defer_t0.elapsed().as_secs_f64() * 1_000.0;
            let _ = decode_exact_steps(&mut engine, &mut s1, &bundle, 4);
            engine
                .park_idle_session(&mut s1, ParkReason::IdleTurnEnd, &cancel_false)
                .expect("bw warm park");
            assert_eq!(
                engine.warm_idle_len(),
                1,
                "below-watermark Auto IdleTurnEnd must retain warm VRAM"
            );

            // Warm-VRAM skip_blocks <think>-strip continuation (zero MLA block H2D).
            let we0 = energy_meter.energy_mj();
            let wt0 = Instant::now();
            engine
                .reset_for_request(&mut s1, prompt_bw_t2.len(), Some(decode_steps), true)
                .expect("bw warm reset");
            let r_warm =
                ExecutorOps::restore_prefix(&mut engine, &mut s1, &prompt_bw_t2).expect("bw warm");
            assert_eq!(r_warm, prompt_bw_t1.len());
            assert_eq!(
                ExecutorOps::prefix_report(&engine)
                    .expect("bw warm rep")
                    .tier
                    .source,
                PrefixSource::Device
            );
            ExecutorOps::prefill(&mut engine, &mut s1, &prompt_bw_t2[r_warm..]).expect("bw delta");
            let mut g_warm = greedy_gen(&bundle, decode_steps);
            let first_warm =
                ExecutorOps::decode(&mut engine, &mut s1, &mut g_warm).expect("bw warm tok1");
            warm_skip_ttft_ms = wt0.elapsed().as_secs_f64() * 1_000.0;
            warm_skip_energy_j = energy_meter.delta_joules(we0);
            let mut got_warm = first_warm.tokens;
            while got_warm.len() < decode_steps as usize {
                let b =
                    ExecutorOps::decode(&mut engine, &mut s1, &mut g_warm).expect("bw warm dec");
                got_warm.extend_from_slice(&b.tokens);
                if b.finish.is_some() {
                    break;
                }
            }
            assert_eq!(got_warm, ref_bw, "below-watermark warm skip_blocks parity");
            engine.step_mut().clear_park_anchors_for_test();
        }

        // Part B: Full 256K R5 + `step-state-v2` NVMe durable drain + simulated restart.
        let open_composed = |park_dir: &Path| {
            let model = Raon1Device::load_pooled(&path, requested_limit, &mut |_| {})
                .expect("load_pooled composed restart");
            let header = model.weights_header().clone();
            let pos_enc = model.position_encoding();
            let shape = model.snapshot_shape();
            let slots = POOLED_PREFIX_LIMITS.roots + POOLED_PREFIX_LIMITS.entries;
            let kv_settings = KvCacheSettings {
                enabled: Some(true),
                dir: Some(kv_disk_dir.clone()),
                quota_bytes: Some(8u64 << 30),
            };
            let disk = open_gguf_host_store_disk(
                "raon1",
                "raon1",
                "step.raon1",
                Some(&kv_settings),
                true,
                &path,
                &header,
                &text_identity,
                &shape,
                &pos_enc,
                format!(
                    "raon1-cuda-f16-mla; {}",
                    crate::kernels::cuda::numeric_switches()
                ),
                slots,
            )
            .expect("open 256K step-state-v2 disk tier");
            assert!(disk.is_some(), "step-state-v2 disk tier must open");
            let park_cfg = SessionParkConfig {
                session_park: true,
                park_mode: Some(SessionParkMode::Auto),
                semantic_anchors: true,
                max_entries: 8,
                gdn_budget_bytes: 512 * 1024 * 1024,
                park_budget_bytes: 16 * 147_456,
                nvme_dir: Some(park_dir.to_path_buf()),
                nvme_max_bytes: Some(8u64 << 30),
                ..SessionParkConfig::default()
            };
            let park = {
                let io = model.shortlist_io();
                let (state, _) = model.step_state();
                Some(
                    SessionParkStore::from_step_state_config(
                        io.ctx,
                        state,
                        &header,
                        &text_identity,
                        &pos_enc,
                        park_cfg,
                    )
                    .expect("open composed restart SessionParkStore"),
                )
            };
            finish_pooled_step_host(
                model,
                eos.clone(),
                vocab,
                CHUNK,
                2,
                false,
                shape,
                POOLED_PREFIX_LIMITS,
                disk,
                park,
            )
            .expect("build composed 256K restart engine")
        };

        let prompt_r1 = make_prompt(151, full_ctx + 1);
        let mut prompt_r2 = prompt_r1.clone();
        prompt_r2.extend_from_slice(&make_prompt(163, 64));

        let ref_restart_t2;
        let restart_drain_ms;
        let restart_disk_bytes;
        {
            let (mut engine, mut s1) = open_composed(&run1_park_dir);
            assert!(ExecutorOps::has_disk_tier(&engine));
            assert!(ExecutorOps::session_parking_armed(&engine));
            assert!(ExecutorOps::semantic_anchors_armed(&engine));

            engine
                .reset_for_request(&mut s1, prompt_r2.len(), Some(decode_steps), true)
                .expect("restart run1 reset");
            ExecutorOps::prefill(&mut engine, &mut s1, &prompt_r1).expect("restart run1 prefill");
            assert!(
                engine
                    .save_semantic_anchor(&s1, &prompt_r1, AnchorKind::TurnPreThink, &cancel_false)
                    .expect("restart run1 save TurnPreThink")
            );
            assert!(
                ExecutorOps::save_prefix(&mut engine, &s1, &prompt_r1, SaveKind::Tip)
                    .expect("restart run1 save step-state-v2 Tip")
            );
            let drain_t0 = Instant::now();
            ExecutorOps::background_drain(&mut engine);
            restart_drain_ms = drain_t0.elapsed().as_secs_f64() * 1_000.0;
            restart_disk_bytes = dir_bytes_recursive(&kv_disk_dir);
            assert!(
                restart_disk_bytes > 0,
                "step-state-v2 durable drain must persist snapshot bytes to NVMe"
            );

            // Compute exact un-restored continuous golden directly from live prefilled state.
            ExecutorOps::prefill(&mut engine, &mut s1, &prompt_r2[prompt_r1.len()..])
                .expect("restart run1 suffix prefill");
            ref_restart_t2 = decode_exact_steps(&mut engine, &mut s1, &bundle, decode_steps);
            engine.step_mut().clear_park_anchors_for_test();
        }

        // Simulated process restart: empty R5 park store, same durable step-state-v2 NVMe dir.
        let (restart_restore_only_ms, restart_ttft_ms, restart_energy_j);
        {
            let (mut engine, mut s1) = open_composed(&run2_park_dir);
            let re0 = energy_meter.energy_mj();
            let rt0 = Instant::now();
            engine
                .reset_for_request(&mut s1, prompt_r2.len(), Some(decode_steps), true)
                .expect("restart run2 reset");
            let r_rest = ExecutorOps::restore_prefix(&mut engine, &mut s1, &prompt_r2)
                .expect("restart load");
            restart_restore_only_ms = rt0.elapsed().as_secs_f64() * 1_000.0;
            assert_eq!(
                r_rest,
                prompt_r1.len(),
                "cross-restart must restore full 256K durable step-state-v2 checkpoint from NVMe"
            );
            assert_eq!(
                ExecutorOps::prefix_report(&engine)
                    .expect("restart rep")
                    .tier
                    .source,
                PrefixSource::Disk
            );
            ExecutorOps::prefill(&mut engine, &mut s1, &prompt_r2[r_rest..])
                .expect("restart delta prefill");
            let mut g_rest = greedy_gen(&bundle, decode_steps);
            let first_rest =
                ExecutorOps::decode(&mut engine, &mut s1, &mut g_rest).expect("restart tok1");
            restart_ttft_ms = rt0.elapsed().as_secs_f64() * 1_000.0;
            restart_energy_j = energy_meter.delta_joules(re0);
            let mut got_rest = first_rest.tokens;
            while got_rest.len() < decode_steps as usize {
                let b =
                    ExecutorOps::decode(&mut engine, &mut s1, &mut g_rest).expect("restart dec");
                got_rest.extend_from_slice(&b.tokens);
                if b.finish.is_some() {
                    break;
                }
            }
            assert_eq!(
                got_rest, ref_restart_t2,
                "cross-restart 256K verified NVMe continuation must match golden exactly"
            );
            assert!(
                engine.step_ref().device_ref().token_step_replayed(),
                "cross-restart restored session must replay CUDA graphs"
            );
            engine.step_mut().clear_park_anchors_for_test();
        }

        let report = serde_json::json!({
            "requested_ctx": requested_ctx,
            "natural_ceiling_cells": natural_ceiling,
            "full_ctx": full_ctx,
            "full_256k_alloc_pct": full_256k_alloc_pct,
            "full_256k_fits_below_watermark": full_256k_alloc_pct < 85,
            "below_wm_ctx": below_wm_ctx,
            "below_wm_alloc_pct": below_wm_alloc_pct,
            "cold_bw_ttft_ms": cold_bw_ttft_ms,
            "cold_bw_prefill_tok_s": cold_bw_prefill_tok_s,
            "cold_bw_energy_j": cold_bw_energy_j,
            "tpt_defer_save_ms": tpt_defer_save_ms,
            "warm_skip_ttft_ms": warm_skip_ttft_ms,
            "warm_skip_speedup": cold_bw_ttft_ms / warm_skip_ttft_ms.max(0.001),
            "warm_skip_energy_j": warm_skip_energy_j,
            "restart_ctx": full_ctx,
            "restart_drain_ms": restart_drain_ms,
            "restart_disk_bytes": restart_disk_bytes,
            "restart_disk_mib": restart_disk_bytes as f64 / (1024.0 * 1024.0),
            "restart_restore_only_ms": restart_restore_only_ms,
            "restart_ttft_ms": restart_ttft_ms,
            "restart_energy_j": restart_energy_j,
        });
        if let Ok(out_path) = std::env::var("FIFI_RAON_R5_RESTART_REPORT_JSON") {
            std::fs::write(&out_path, serde_json::to_string_pretty(&report).unwrap())
                .expect("write R5 256K restart JSON report");
        }
        eprintln!(
            "=== Raon-1 R5 Below-WM & Restart PASS (below_wm={below_wm_ctx}, restart_ctx={full_ctx}, ceiling={natural_ceiling}) ===\n{}",
            serde_json::to_string_pretty(&report).unwrap()
        );
        let _ = std::fs::remove_dir_all(&base_nvme);
    }

    /// Workstream B: Per-stage pipelined NVMe restoration profiler across configurable context
    /// lengths (`FIFI_RAON_R5_RESTORE_PROFILE_CTXS`, default `"8192"`; set `"65536,131072,260096"`
    /// for the full 64K / 128K / 256K RTX 3090 + Samsung 990 PRO sweep).
    ///
    /// Measures plan, exposed I/O+verify wait, GDN H2D, layer-contiguous ping-pong KV H2D, final
    /// stream drain, delta prefill, first-token decode, total TTFT, effective GB/s, and NVML GPU
    /// energy across 2 cold NVMe restore cycles per context length while verifying exact parity.
    #[test]
    #[ignore = "needs RAON_Q4_KM and an RTX 3090-class CUDA device; run with --ignored"]
    fn cuda_raon1_r5_pipelined_restore_stage_profile() {
        use crate::sched::job::PrefixSource;
        use crate::server::NvmlEnergyMeter;
        use std::time::Instant;

        let path = PathBuf::from(
            std::env::var("RAON_Q4_KM").expect("RAON_Q4_KM names the Raon-1 Q4_K_M GGUF file"),
        );
        assert!(
            device_present("cuda_raon1_r5_pipelined_restore_stage_profile"),
            "needs a CUDA device"
        );
        let ctx_list: Vec<usize> = std::env::var("FIFI_RAON_R5_RESTORE_PROFILE_CTXS")
            .unwrap_or_else(|_| "8192".to_owned())
            .split(',')
            .filter(|s| !s.trim().is_empty())
            .map(|s| {
                let v: usize = s.trim().parse().expect("parse ctx length");
                assert!(v >= 4_096 && v.is_multiple_of(CHUNK));
                v
            })
            .collect();
        assert!(!ctx_list.is_empty());

        let bundle =
            crate::tokenizer::gguf::bundle_from_gguf_for(&path, crate::family::RAON1_PROTOCOL)
                .expect("load Raon-1 tokenizer");
        let eos = bundle.eos_token_ids().to_vec();
        let vocab = usize::try_from(bundle.vocab_size()).expect("vocab fits usize");
        let text_identity = *bundle.identity();
        let decode_steps = 16u32;
        let cancel_false = AtomicBool::new(false);
        let energy_meter = NvmlEnergyMeter::open();

        let base_nvme = std::env::var("FIFI_RAON_R5_RESTORE_PROFILE_NVME_DIR")
            .map(PathBuf::from)
            .unwrap_or_else(|_| temp_spill_dir("r5-restore-prof"));
        ensure_owner_only_dir(&base_nvme);

        let max_ctx = *ctx_list.iter().max().unwrap();
        let requested_limit = if max_ctx >= 200_000 {
            None
        } else {
            Some((max_ctx + 2_048).div_ceil(1_024) * 1_024)
        };
        let model = Raon1Device::load_pooled(&path, requested_limit, &mut |_| {})
            .expect("load_pooled Raon-1 restore profile");
        let ceiling = model.ceiling_cells();
        let header = model.weights_header().clone();
        let pos_enc = model.position_encoding();
        let shape = model.snapshot_shape();

        let park_cfg = SessionParkConfig {
            session_park: true,
            park_mode: Some(SessionParkMode::Auto),
            semantic_anchors: true,
            max_entries: 8,
            gdn_budget_bytes: 512 * 1024 * 1024,
            // Force virtually all MLA blocks to Samsung 990 PRO NVMe so cold restore measures real NVMe.
            park_budget_bytes: 16 * 147_456,
            nvme_dir: Some(base_nvme.clone()),
            nvme_max_bytes: Some(8u64 << 30),
            ..SessionParkConfig::default()
        };
        let park = {
            let io = model.shortlist_io();
            let (state, _) = model.step_state();
            Some(
                SessionParkStore::from_step_state_config(
                    io.ctx,
                    state,
                    &header,
                    &text_identity,
                    &pos_enc,
                    park_cfg,
                )
                .expect("open restore profile SessionParkStore"),
            )
        };
        let (mut engine, mut s1) = finish_pooled_step_host(
            model,
            eos,
            vocab,
            CHUNK,
            2,
            false,
            shape,
            StoreLimits {
                roots: 0,
                entries: 0,
            },
            None,
            park,
        )
        .expect("build restore profile engine");
        let tel = ExecutorOps::session_park_telemetry_arc(&engine).expect("profile tel");

        let mut results = Vec::new();
        for (idx_ctx, &req_ctx) in ctx_list.iter().enumerate() {
            let ctx = req_ctx.min((ceiling.saturating_sub(1_024) / CHUNK) * CHUNK);
            let prompt_t1 = make_prompt(211 + idx_ctx as u32 * 37, ctx + 1);
            let mut prompt_t2 = prompt_t1.clone();
            prompt_t2.extend_from_slice(&make_prompt(307 + idx_ctx as u32 * 19, 64));

            // Prefill once, save TurnPreThink, capture exact continuous golden, then evict to NVMe.
            engine.step_mut().clear_park_anchors_for_test();
            engine
                .reset_for_request(&mut s1, prompt_t2.len(), Some(decode_steps), true)
                .expect("profile build reset");
            ExecutorOps::prefill(&mut engine, &mut s1, &prompt_t1).expect("profile prefill t1");
            assert!(
                engine
                    .save_semantic_anchor(&s1, &prompt_t1, AnchorKind::TurnPreThink, &cancel_false)
                    .expect("profile save TurnPreThink")
            );
            ExecutorOps::prefill(&mut engine, &mut s1, &prompt_t2[prompt_t1.len()..])
                .expect("profile suffix prefill");
            let ref_toks = decode_exact_steps(&mut engine, &mut s1, &bundle, decode_steps);
            let evict_t0 = Instant::now();
            engine
                .park_idle_session(&mut s1, ParkReason::MemoryPressure, &cancel_false)
                .expect("profile pressure evict to NVMe");
            let materialize_evict_ms = evict_t0.elapsed().as_secs_f64() * 1_000.0;
            assert_eq!(engine.pool_free_cells(), ceiling);

            // Run 2 back-to-back cold NVMe restores (cycle 1 = cold after spill, cycle 2 = repeat).
            let mut cycles = Vec::new();
            for cycle in 1..=2usize {
                let e0 = energy_meter.energy_mj();
                let t0 = Instant::now();
                engine
                    .reset_for_request(&mut s1, prompt_t2.len(), Some(decode_steps), true)
                    .expect("profile restore reset");
                let r = ExecutorOps::restore_prefix(&mut engine, &mut s1, &prompt_t2)
                    .expect("profile restore");
                let restore_wall_ms = t0.elapsed().as_secs_f64() * 1_000.0;
                assert_eq!(r, prompt_t1.len());
                assert_eq!(
                    ExecutorOps::prefix_report(&engine)
                        .expect("rep")
                        .tier
                        .source,
                    PrefixSource::Disk
                );
                let stages = tel.last_restore_stages();

                let delta_t0 = Instant::now();
                ExecutorOps::prefill(&mut engine, &mut s1, &prompt_t2[r..])
                    .expect("profile restore delta");
                let delta_prefill_ms = delta_t0.elapsed().as_secs_f64() * 1_000.0;

                let tok1_t0 = Instant::now();
                let mut g = greedy_gen(&bundle, decode_steps);
                let first = ExecutorOps::decode(&mut engine, &mut s1, &mut g).expect("tok1");
                let first_tok_ms = tok1_t0.elapsed().as_secs_f64() * 1_000.0;
                let total_ttft_ms = t0.elapsed().as_secs_f64() * 1_000.0;
                let energy_j = energy_meter.delta_joules(e0);

                let mut got = first.tokens;
                while got.len() < decode_steps as usize {
                    let b = ExecutorOps::decode(&mut engine, &mut s1, &mut g).expect("dec");
                    got.extend_from_slice(&b.tokens);
                    if b.finish.is_some() {
                        break;
                    }
                }
                assert_eq!(got, ref_toks, "ctx={ctx} cycle={cycle} exact parity");
                assert!(
                    engine.step_ref().device_ref().token_step_replayed(),
                    "ctx={ctx} cycle={cycle} graph replay"
                );
                engine
                    .park_idle_session(&mut s1, ParkReason::MemoryPressure, &cancel_false)
                    .expect("profile re-evict");
                assert_eq!(engine.pool_free_cells(), ceiling);

                let payload_bytes = (ctx as f64) * 8_064.0 + 58_761_248.0;
                let restore_s = (stages.total_ns as f64 / 1e9).max(1e-6);
                cycles.push(serde_json::json!({
                    "cycle": cycle,
                    "plan_ms": stages.plan_ns as f64 / 1e6,
                    "io_verify_exposed_ms": stages.io_verify_ns as f64 / 1e6,
                    "storage_io_ms": stages.storage_io_ns as f64 / 1e6,
                    "sha256_verify_ms": stages.sha256_verify_ns as f64 / 1e6,
                    "gdn_h2d_ms": stages.gdn_h2d_ns as f64 / 1e6,
                    "kv_h2d_ms": stages.kv_h2d_ns as f64 / 1e6,
                    "drain_ms": stages.drain_ns as f64 / 1e6,
                    "restore_internal_ms": stages.total_ns as f64 / 1e6,
                    "restore_wall_ms": restore_wall_ms,
                    "delta_prefill_ms": delta_prefill_ms,
                    "first_tok_ms": first_tok_ms,
                    "total_ttft_ms": total_ttft_ms,
                    "effective_restore_gb_s": payload_bytes / restore_s / 1e9,
                    "waves": stages.waves,
                    "coalesced_reads": stages.coalesced_reads,
                    "blocks_restored": stages.blocks_restored,
                    "ram_bytes_restored": stages.ram_bytes_restored,
                    "direct_nvme_read_bytes": stages.direct_nvme_read_bytes,
                    "page_cache_read_bytes": stages.page_cache_read_bytes,
                    "read_amplification_bytes": stages.read_amplification_bytes,
                    "energy_j": energy_j,
                }));
            }

            results.push(serde_json::json!({
                "ctx_tokens": ctx,
                "ceiling_cells": ceiling,
                "materialize_evict_ms": materialize_evict_ms,
                "cycles": cycles,
            }));
        }

        let report = serde_json::json!({
            "ceiling_cells": ceiling,
            "profiles": results,
        });
        if let Ok(out_path) = std::env::var("FIFI_RAON_R5_RESTORE_PROFILE_JSON") {
            std::fs::write(&out_path, serde_json::to_string_pretty(&report).unwrap())
                .expect("write restore profile JSON");
        }
        eprintln!(
            "=== Raon-1 R5 Pipelined Restore Stage Profile PASS ===\n{}",
            serde_json::to_string_pretty(&report).unwrap()
        );
        engine.step_mut().clear_park_anchors_for_test();
        let _ = std::fs::remove_dir_all(&base_nvme);
    }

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
                    ExpertResidencyOp::PromoteWholeLayers { headroom_bytes } => {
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
            progressive_kv: Some(coord),
            coalesce_qualified: false,
            ledger: crate::family::mem::resource_ledger::ResourceLedger::host_arc(),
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
                kv_context: 65_536,
                initial_kv_context: 16_384,
                kv_bytes: 0,
                planned_growth: None,
                pending_kv_step: None,
            };
            st.borrow_mut().refill_partial_err =
                Some(EngError::MemoryPlan("vram floor reached on layer 9".into()));
            let (bytes, slots) = target
                .refill_disposable_cache()
                .expect("best-effort MemoryPlan stop must not fail request");
            assert_eq!((bytes, slots), (16 << 20, 2));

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

    #[test]
    fn pooled_step_host_delegates_enforces_output_constraints_to_device_step() {
        use crate::family::mem::resource_ledger::ResourceLedger;
        use crate::family::pooled_sessions::PooledSessions;
        use crate::family::session::{StoreLimits, TokenStepper};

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
        }
    }
}
