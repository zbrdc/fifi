//! Several sessions on one resident step, time sliced.
//!
//! The step's weights, context, stream, activation arena, prefill arena and prefix store are
//! shared. A session owns only its sequence part (the host's `Part`): KV planes, DeltaNet
//! and convolution state, step words and the graph captured over them. The cache cells come from
//! one pool (`family::cell_pool`). At admission, a session leases the cells its request needs. A
//! request the pool cannot fund yet queues in the worker.
//!
//! The step runs the part of the session that was used last. Using another session swaps the two
//! parts (a handle exchange, no device work). A window of rows runs the rows one after another,
//! each through the step's own single-row decode. Thus a row's tokens are the tokens the same
//! request gets alone. An engine that serves one session at a time never builds this type.

#![cfg_attr(
    not(feature = "native-cuda"),
    allow(
        dead_code,
        reason = "the CUDA-build executors serve their sessions through it"
    )
)]

#[cfg(test)]
use crate::family::step::progressive_kv::ProgressiveKvSnapshot;
use crate::{
    EngError,
    family::{
        cell_pool::{
            CellLease, CellPool, CellRequest, CellRoom, INITIAL_CELLS, admission_room, even_share,
            fit_planes, fund_growth, min_session_cells, session_cells_or_queue,
        },
        executor::{BatchPolicy, ExecutorOps, GenerationState, SessionCapacityBounds},
        mem::{
            kv_expert_arbitrage::{KvBlockClass, VramBoundaryArbitrator},
            phase_residency::{KvContractionStep, KvGrowthStep, PhaseDecision, WorkloadTurn},
        },
        sampler::Sampler,
        session::{DecodeSession, Limits, SaveKind, StoreLimits, TokenStepper},
        session_park::{
            AnchorKind, ArbitrageShadowDecision, BLOCK_TOKENS, ParkReason, PressureGate, SaveHint,
            SessionParkMode, SessionParkTelemetry,
        },
        step::progressive_kv::StepProgressiveKvCoordinator,
        window::WindowRows,
    },
    sched::job::PrefixReport,
    tokenizer::DecodeBatch,
};
use std::{
    cell::RefCell,
    rc::{Rc, Weak},
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicUsize},
    },
    time::{Duration, Instant},
};

type Result<T> = std::result::Result<T, EngError>;

/// Qualified host/generic fallback default for dynamic recurrent-state
/// admission reserve (`false`). Discrete CUDA pooled hosts resolve
/// automatically via [`qualified_default_dynamic_recurrent_reserve_for_cuda`].
pub(crate) const QUALIFIED_DEFAULT_DYNAMIC_RECURRENT_RESERVE: bool = false;

/// Capability-driven qualified default for `FIFI_DYNAMIC_RECURRENT_RESERVE` on CUDA.
///
/// Discrete CUDA pooled hosts (`!integrated`) automatically replace upfront all-session recurrent
/// reservations with workload-aware admission credits (`min_active_sessions` startup-backed slots
/// plus `CellPool` slack credits). Integrated / unified-memory CUDA remains default-off.
pub(crate) const fn qualified_default_dynamic_recurrent_reserve_for_cuda(integrated: bool) -> bool {
    !integrated
}

/// Default minimum concurrently backed active recurrent sessions for dynamic reserve. Startup
/// reserves physical floor for `min_active_sessions` active slots plus `1` warm/staging idle slot
/// (`1 + 1 = 2` total slots by default instead of `max_seqs + 1`).
pub(crate) const DEFAULT_MIN_RECURRENT_SLOTS: usize = 1;

/// Tri-state policy configuration for dynamic recurrent-state admission reservation
/// (`FIFI_DYNAMIC_RECURRENT_RESERVE`, `FIFI_MIN_RECURRENT_SLOTS`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct DynamicRecurrentReserveConfig {
    /// Tri-state operator override (`Some(true)` force on, `Some(false)` force off rollback,
    /// `None` -> `qualified_default`).
    pub(crate) override_enabled: Option<bool>,
    /// Minimum active session recurrent states physically backed at startup (`>= 1`).
    pub(crate) min_active_sessions: usize,
}

impl Default for DynamicRecurrentReserveConfig {
    fn default() -> Self {
        Self {
            override_enabled: None,
            min_active_sessions: DEFAULT_MIN_RECURRENT_SLOTS,
        }
    }
}

/// Decomposed startup reserve plan comparing static vs dynamic recurrent-state admission.
#[allow(
    dead_code,
    reason = "diagnostic reserve comparison fields read by admission planners and unit tests"
)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct DynamicRecurrentReservePlan {
    /// Total bytes withheld from `CellPool` / experts at startup beside the single probe state.
    pub(crate) reserve_bytes: u64,
    /// Static baseline reserve bytes with all `sessions` recurrent states withheld up front.
    pub(crate) static_reserve_bytes: u64,
    /// Admission bytes unlocked for single-session KV / experts relative to static reserve.
    pub(crate) unlocked_bytes: u64,
    /// Active recurrent session slots physically backed at startup (`sessions` for static,
    /// `min_active_sessions.min(sessions)` for dynamic).
    pub(crate) backed_active_sessions: usize,
    /// Additional concurrent sessions (`2..=sessions`) that claim `CellPool` slack on demand.
    pub(crate) dynamic_credit_sessions: usize,
}

/// Live telemetry snapshot of dynamic recurrent-state credit accounting in [`PooledSessions`].
#[allow(
    dead_code,
    reason = "shared dynamic recurrent credit telemetry fields read by executors and unit tests"
)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct RecurrentReserveSnapshot {
    /// Physical recurrent session states backed at startup (`min_active_sessions`).
    pub(crate) backed_sessions: usize,
    /// Startup-backed recurrent slots currently unused and claimable at zero `CellPool` cost.
    pub(crate) free_backed_sessions: usize,
    /// `CellPool` cells required per unbacked concurrent session (`per_session_fixed` bytes).
    pub(crate) cells_per_unbacked_session: usize,
    /// Currently materialized unbacked sessions funded out of `CellPool` slack.
    pub(crate) active_cell_slack_sessions: usize,
    /// Total `CellPool` cells currently held by unbacked recurrent session credits.
    pub(crate) held_cell_slack_cells: usize,
}

impl DynamicRecurrentReserveConfig {
    /// Resolves the effective enable flag from the tri-state operator override and qualified default.
    #[must_use]
    pub(crate) fn is_enabled(&self, qualified_default: bool) -> bool {
        self.override_enabled.unwrap_or(qualified_default)
    }

    /// Returns `"explicit-env"` for an explicitly set `FIFI_DYNAMIC_RECURRENT_RESERVE`,
    /// otherwise `"qualified-default"`.
    #[must_use]
    pub(crate) const fn activation_label(&self) -> &'static str {
        if self.override_enabled.is_some() {
            "explicit-env"
        } else {
            "qualified-default"
        }
    }

    /// Resolves the capability-driven qualified default on CUDA (`!device_is_integrated()`).
    #[cfg(feature = "native-cuda")]
    pub(crate) fn qualified_default_cuda() -> Result<bool> {
        Ok(qualified_default_dynamic_recurrent_reserve_for_cuda(
            crate::kernels::cuda::device_is_integrated()?,
        ))
    }

    /// Parses raw environment strings without reading process globals (deterministic in unit tests).
    pub(crate) fn from_pairs(
        dynamic_raw: Option<&str>,
        min_slots_raw: Option<&str>,
    ) -> Result<Self> {
        let override_enabled = crate::env_switch::parse_tri_state_bool(
            "FIFI_DYNAMIC_RECURRENT_RESERVE",
            dynamic_raw,
            true,
        )
        .map_err(EngError::BadRequest)?;
        let min_active_sessions = match min_slots_raw.map(str::trim).filter(|s| !s.is_empty()) {
            None => DEFAULT_MIN_RECURRENT_SLOTS,
            Some(v) => {
                let parsed = v.parse::<usize>().map_err(|_| {
                    EngError::BadRequest(format!(
                        "invalid integer value '{v}' for FIFI_MIN_RECURRENT_SLOTS"
                    ))
                })?;
                if parsed == 0 {
                    return Err(EngError::BadRequest(
                        "FIFI_MIN_RECURRENT_SLOTS must be >= 1, got 0".to_owned(),
                    ));
                }
                parsed
            }
        };
        Ok(Self {
            override_enabled,
            min_active_sessions,
        })
    }

    /// Reads [`DynamicRecurrentReserveConfig`] from `FIFI_DYNAMIC_RECURRENT_RESERVE` and
    /// `FIFI_MIN_RECURRENT_SLOTS`.
    pub(crate) fn from_env() -> Result<Self> {
        let dyn_val = std::env::var("FIFI_DYNAMIC_RECURRENT_RESERVE").ok();
        let min_val = std::env::var("FIFI_MIN_RECURRENT_SLOTS").ok();
        Self::from_pairs(dyn_val.as_deref(), min_val.as_deref())
    }

    /// Returns the number of startup-backed active recurrent session slots with dynamic reserve
    /// enabled for `sessions > 1`. Returns `None` with static reserve backing all `sessions`.
    #[must_use]
    pub(crate) fn backed_active_sessions(
        &self,
        sessions: usize,
        qualified_default: bool,
    ) -> Option<usize> {
        if sessions <= 1 || !self.is_enabled(qualified_default) {
            return None;
        }
        Some(self.min_active_sessions.max(1).min(sessions))
    }

    /// Computes startup withheld reserve vs unlocked dynamic admission bytes for `sessions`
    /// pooled sessions (`idle_parts = 1`). Returns `None` on checked-arithmetic overflow.
    #[must_use]
    pub(crate) fn plan_reserve_bytes(
        &self,
        per_session_fixed: u64,
        idle_kv_bytes: u64,
        sessions: usize,
        qualified_default: bool,
    ) -> Option<DynamicRecurrentReservePlan> {
        if sessions <= 1 {
            return Some(DynamicRecurrentReservePlan {
                reserve_bytes: 0,
                static_reserve_bytes: 0,
                unlocked_bytes: 0,
                backed_active_sessions: sessions.max(1),
                dynamic_credit_sessions: 0,
            });
        }
        let static_fixed =
            crate::family::card_fit::session_reserve_bytes(per_session_fixed, sessions, 1)?;
        let static_reserve_bytes = static_fixed.checked_add(idle_kv_bytes)?;
        let Some(backed_active) = self.backed_active_sessions(sessions, qualified_default) else {
            return Some(DynamicRecurrentReservePlan {
                reserve_bytes: static_reserve_bytes,
                static_reserve_bytes,
                unlocked_bytes: 0,
                backed_active_sessions: sessions,
                dynamic_credit_sessions: 0,
            });
        };
        // `probe_open` already accounts for 1 active recurrent state; startup reserve adds
        // `(backed_active - 1)` extra active states + `1` warm/staging idle state = `backed_active`
        // fixed-state footprints, plus shared multi-session slack and the idle part's KV planes.
        let backed_u64 = u64::try_from(backed_active).ok()?;
        let dynamic_fixed = per_session_fixed
            .checked_mul(backed_u64)?
            .checked_add(crate::family::card_fit::SESSION_PLAN_SLACK_BYTES)?;
        let reserve_bytes = dynamic_fixed.checked_add(idle_kv_bytes)?;
        let unlocked_bytes = static_reserve_bytes.saturating_sub(reserve_bytes);
        Some(DynamicRecurrentReservePlan {
            reserve_bytes,
            static_reserve_bytes,
            unlocked_bytes,
            backed_active_sessions: backed_active,
            dynamic_credit_sessions: sessions.saturating_sub(backed_active),
        })
    }
}

enum RecurrentSlotCredit {
    Backed(Arc<AtomicUsize>),
    CellSlack(CellLease),
}

impl RecurrentSlotCredit {
    fn cell_slack_cells(&self) -> usize {
        match self {
            Self::Backed(_) => 0,
            Self::CellSlack(lease) => lease.cells(),
        }
    }

    fn is_backed(&self) -> bool {
        matches!(self, Self::Backed(_))
    }

    fn is_cell_slack(&self) -> bool {
        matches!(self, Self::CellSlack(_))
    }
}

impl Drop for RecurrentSlotCredit {
    fn drop(&mut self) {
        if let Self::Backed(free_backed) = self {
            free_backed.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
    }
}

/// What a session keeps on the engine thread: its cell lease, and its sequence part while the step
/// does not run it.
struct SeqSlot<P> {
    inner: RefCell<SlotInner<P>>,
}

struct SlotInner<P> {
    credit_id: u64,
    part_id: u64,
    part: Option<P>,
    lease: CellLease,
    recurrent_credit: Option<RecurrentSlotCredit>,
    idle: bool,
    pending_target_cells: Option<usize>,
    valid_prefix: Arc<[u32]>,
    // TODO(pressure-mark-part-binding): the mark follows the slot, not the KV it protected, so
    // a refill without `reset_for_request` or `activate` inherits it.
    /// The last time admission pressure found the host tier unwilling to anchor this slot's KV.
    pressure_refused_at: Option<Instant>,
    /// The reasoning effort the current turn asked for. Every part the turn swaps in for this
    /// slot (an adoption, a resize) carries it. `reset_for_request`, a score call and parking
    /// clear it. A bare `reset` does not, so a turn that ends without parking leaves it until
    /// the next turn's start. `Some(None)` asks for the model's default effort.
    turn_forward_steer: Option<Option<crate::tokenizer::ReasoningEffort>>,
    /// Whether a refused swap-back left this slot crossed. The step then runs the part this
    /// slot's metadata describes. The slot holds the part that was under the step.
    /// Every operation that swaps a part, adopts, materializes or evicts puts the crossed
    /// container's own part back first. While that keeps failing, the operation touches
    /// nothing further.
    crossed: bool,
}

struct WarmIdleEntry<P> {
    credit_id: u64,
    part_id: u64,
    part: P,
    lease: CellLease,
    recurrent_credit: Option<RecurrentSlotCredit>,
    exact_history: Option<Arc<[u32]>>,
    valid_prefix: Arc<[u32]>,
    tenant_scope: [u8; 32],
    idle_since: Instant,
    // TODO(pressure-mark-part-binding): the mark follows the entry, not the KV it protected, so
    // a refill without `reset_for_request` or `activate` inherits it.
    /// The last time admission pressure found the host tier unwilling to anchor this entry's KV.
    pressure_refused_at: Option<Instant>,
    /// Whether a refused swap-back left this entry crossed. The step then runs the entry's
    /// part. The entry holds the part that was under the step. Every operation that swaps a
    /// part, adopts, materializes or evicts puts the crossed container's own part back first.
    /// While that keeps failing, the operation touches nothing further.
    crossed: bool,
}

impl<P> SlotInner<P> {
    fn recurrent_credit_cells(&self) -> usize {
        self.recurrent_credit
            .as_ref()
            .map_or(0, RecurrentSlotCredit::cell_slack_cells)
    }
}

impl<P> WarmIdleEntry<P> {
    fn recurrent_credit_cells(&self) -> usize {
        self.recurrent_credit
            .as_ref()
            .map_or(0, RecurrentSlotCredit::cell_slack_cells)
    }
}

/// What a resident step gives the sessions executor: the part of it that one sequence owns, and
/// the exchange of that part. The weights, context, stream, arenas and prefix store stay the
/// step's own and shared.
pub(crate) trait PartHost: ExecutorOps<Session = DecodeSession> + TokenStepper {
    /// One sequence's state on the device.
    type Part;
    /// The prefix of the host's log lines.
    const LABEL: &'static str;
    /// Whether this step can serve more than one session.
    fn check_sessions(&self) -> Result<()>;
    /// The sessions the host's planner funded beside its other allocations, for a host that planned
    /// them: the executor never admits more. `None` leaves the count to the caller.
    fn funded_sessions(&self) -> Option<usize> {
        None
    }
    /// The cells of the part the step runs now.
    fn context_cells(&self) -> usize;
    /// Exact physical device backing of one part by
    /// `(GlobalKv, SlidingWindowKv, RecurrentState)` bytes, for a host that states its
    /// categories directly. `None` keeps the aggregate summary authoritative.
    fn part_category_backed_bytes(&self, _part: &Self::Part) -> Option<(u64, u64, u64)> {
        None
    }
    /// Exact materialized bytes of one part's `(GlobalKv, SlidingWindowKv)` planes.
    fn part_category_occupied_bytes(
        &self,
        _part: &Self::Part,
        _materialized_rows: usize,
    ) -> Option<(u64, u64)> {
        None
    }
    /// Exact physical device backing of the resident part by category.
    fn resident_category_backed_bytes(&self) -> Option<(u64, u64, u64)> {
        None
    }
    /// Exact materialized bytes of the resident part's `(GlobalKv, SlidingWindowKv)` planes.
    fn resident_category_occupied_bytes(&self, _materialized_rows: usize) -> Option<(u64, u64)> {
        None
    }
    /// The most cells a session may grow to, which become the pool: the context the step was built
    /// for. A step whose own state is smaller than its context (it grows on demand) says the
    /// context here. The default is the running part's cells.
    fn ceiling_cells(&self) -> usize {
        self.context_cells()
    }
    /// Upper bound on single-session ceiling for KV pool growth from elastic MoE eviction.
    fn trained_ceiling_cells(&self) -> usize {
        self.ceiling_cells()
    }
    /// Drops any recorded single-token CUDA graphs owned by an inactive `part`.
    fn invalidate_part_graphs(_part: &mut Self::Part) {}
    /// Potential additional `(kv_cells, vram_bytes)` reclaimable by physical MoE eviction.
    fn moe_evict_reclaimable(&self) -> (usize, u64) {
        (0, 0)
    }
    /// A store-level refusal that takes precedence over generic exhausted capacity.
    fn expert_reclaim_blocker(&self) -> Option<&'static str> {
        None
    }
    /// Updates routed-MoE runtime context (`active_sessions`, normalized `kv_pressure_ratio`)
    /// for adaptive policy resolution and contention tracking.
    fn set_moe_runtime_context(&self, _active_sessions: usize, _kv_pressure_ratio: f64) {}
    /// True with at least one routed MoE expert currently physically evicted from VRAM.
    fn has_evicted_experts(&self) -> bool {
        false
    }
    /// Physical VRAM currently occupied by cold-staging banks (`0` with all layers full).
    fn moe_evict_staging_bytes(&self) -> u64 {
        0
    }
    /// Pure pre-check returning `true` for a non-empty demand-driven expert eviction plan.
    fn would_reclaim_for_demand(&self, _deficit_bytes: u64, _prefill_active: bool) -> bool {
        false
    }
    /// Pre-disruption reclamation feasibility assessment distinguishing feasible reclamation,
    /// policy-selected deferral, infeasible physical migration, and exhausted capacity.
    fn assess_reclaim_for_demand(
        &self,
        deficit_bytes: u64,
        _protected_commitments: u64,
        prefill_active: bool,
    ) -> crate::family::mem::moe_evict::ReclaimDisposition {
        use crate::family::mem::moe_evict::{
            EvictPlanReason, PlanFeasibilityReport, ReclaimDisposition,
        };
        if self.would_reclaim_for_demand(deficit_bytes, prefill_active) {
            ReclaimDisposition::Feasible(PlanFeasibilityReport {
                executable_layers: 1,
                expected_net_vram_delta_bytes: deficit_bytes.min(i64::MAX as u64) as i64,
                estimated_migration_bytes: 0,
                additional_staging_vram_bytes: 0,
                released_staging_vram_bytes: 0,
                graph_invalidation_required: true,
            })
        } else {
            ReclaimDisposition::PolicyDeferred {
                reason: EvictPlanReason::NoPressure,
            }
        }
    }
    /// Pure pre-check returning `true` for a non-empty slack restoration plan.
    fn would_restore_on_slack(&self, _slack_bytes: u64, _prefill_active: bool) -> bool {
        false
    }
    /// Runs cost-bounded physical expert eviction and returns
    /// `((unlocked_kv_cells, net_bytes), partial_err)`.
    fn reclaim_experts_for_demand(
        &mut self,
        _deficit_bytes: u64,
        _pool_free_cells: usize,
        _prefill_active: bool,
    ) -> Result<((usize, u64), Option<EngError>)> {
        Ok(((0, 0), None))
    }
    /// Runs cost-bounded physical expert eviction while honoring `protected_commitments`.
    fn reclaim_experts_for_demand_with_protected(
        &mut self,
        deficit_bytes: u64,
        pool_free_cells: usize,
        _protected_commitments: u64,
        prefill_active: bool,
    ) -> Result<((usize, u64), Option<EngError>)> {
        self.reclaim_experts_for_demand(deficit_bytes, pool_free_cells, prefill_active)
    }
    /// Runs hysteresis-guarded expert restoration on idle slack and returns
    /// `((shrink_cells, restored_bytes), partial_err)`.
    fn restore_experts_on_slack(
        &mut self,
        _slack_bytes: u64,
        _prefill_active: bool,
    ) -> Result<((usize, u64), Option<EngError>)> {
        Ok(((0, 0), None))
    }
    /// Resident routed-expert VRAM bytes for a host that owns an authoritative expert store.
    fn expert_resident_bytes(&self) -> u64 {
        0
    }
    /// Contracts resident routed experts to `target_bytes` before progressive KV expands, reusing
    /// the existing demand-reclamation owner. Returns the bytes actually released. An unreachable
    /// target fails closed, so KV and experts never exceed the shared arbitrable budget together.
    fn enforce_expert_budget(
        &mut self,
        _target_bytes: u64,
        _protected_commitments: u64,
    ) -> Result<u64> {
        Ok(0)
    }
    /// Shared progressive KV runtime coordinator, while enabled.
    fn progressive_kv(&self) -> Option<&StepProgressiveKvCoordinator> {
        None
    }
    /// Mutable progressive KV runtime coordinator, while enabled.
    fn progressive_kv_mut(&mut self) -> Option<&mut StepProgressiveKvCoordinator> {
        None
    }
    /// Contracts resident expert cache / whole layers before `CellPool` commits expanded KV cells.
    fn apply_progressive_kv_growth(&mut self, _step: &KvGrowthStep) -> Result<()> {
        Ok(())
    }
    /// Contracts physical KV ceiling back toward `initial_physical_tokens` once burst demand recedes.
    fn apply_progressive_kv_contraction(&mut self, _step: &KvContractionStep) -> Result<()> {
        Ok(())
    }
    /// Applies a breakeven-gated `DecodeAdaptiveCache` <-> `PrefillWholeLayer` transition.
    fn apply_phase_residency_mode(&mut self, _decision: &PhaseDecision) -> Result<()> {
        Ok(())
    }
    /// Number of active session recurrent states physically backed at startup for an active dynamic
    /// recurrent admission reserve. Returns `None` with all `max_seqs` statically backed.
    fn dynamic_recurrent_backed_sessions(&self) -> Option<usize> {
        None
    }
    /// A zeroed part holding `cells` positions.
    fn new_part(&mut self, cells: usize) -> Result<Self::Part>;
    /// Exports the activated part through the host's real device snapshot path. Test-only: the
    /// generic TokenStepper default returns None and is not a full-state conformance seam.
    #[cfg(all(test, feature = "native-cuda"))]
    fn export_active_part_snapshot(
        &mut self,
    ) -> Result<Option<crate::family::step::snapshot::StateSnapshot>> {
        Ok(None)
    }

    /// Exchanges the part the step runs with `part`.
    fn swap_part(&mut self, part: &mut Self::Part);
    /// Exchanges the part the step runs with `part`, reporting a refused exchange by value.
    ///
    /// The default calls [`Self::swap_part`] and returns `Ok(())`. A host whose exchange can be
    /// refused overrides it. On `Err` nothing was exchanged. The previous part and session stay
    /// installed, and `part` is as it was. The caller puts `part` back where it came from.
    fn swap_part_checked(&mut self, part: &mut Self::Part) -> Result<()> {
        self.swap_part(part);
        Ok(())
    }
    /// Returns the host's latched dormant settle fault. A host without a dormant executor returns
    /// `Ok(())`.
    ///
    /// A swap on a latched executor is refused and leaves the previous part and session installed,
    /// and `swap_part` cannot report that. Every caller therefore asks first and returns the fault
    /// before it moves any part.
    fn check_dormant_latch(&self) -> Result<()> {
        Ok(())
    }
    /// Gives `part` room for `cells` positions, keeping everything it holds: the sequence goes
    /// on where it was, in larger planes. `part` is out of the step. On an error the part is as
    /// it was.
    fn grow_part(&mut self, part: &mut Self::Part, cells: usize) -> Result<()>;
    /// Contracts one inactive private part's physical KV backing toward `cells` (`>= part fed`)
    /// and returns the device bytes actually reclaimed. Shared CoW/VMM pools and hosts without a
    /// private shrink path return `0`.
    fn shrink_part(&mut self, _part: &mut Self::Part, _cells: usize) -> Result<u64> {
        Ok(0)
    }
    /// Contracts the resident part's private physical KV backing toward `cells` (`>= populated`)
    /// and returns the device bytes actually reclaimed.
    fn shrink_resident_kv(&mut self, _cells: usize, _populated: usize) -> Result<u64> {
        Ok(0)
    }
    /// The cells `part` holds.
    fn part_cells(part: &Self::Part) -> usize;
    /// The positions `part` has consumed.
    fn part_fed(part: &Self::Part) -> usize;
    /// Device bytes of a part holding `cells` positions.
    fn part_bytes_at(&self, cells: usize) -> u64;
    /// Free device memory now, for a readable card.
    fn free_device_bytes(&self) -> Option<u64>;
    /// Total physical device memory capacity in bytes, where queryable.
    fn total_device_bytes(&self) -> Option<u64> {
        None
    }
    /// Authoritative KV backing summary (`PagedCowPool` for shared GPU CoW pools, `LinearPerPart`
    /// with `bytes_per_cell == 0` for fixed-size/nonlinear hosts, else cell stride).
    fn kv_backing_summary(&self) -> crate::family::mem::resource_ledger::PooledKvBackingSummary {
        linear_kv_backing_summary(|c| self.part_bytes_at(c))
    }
    /// Visits every physical GPU CoW block pinned by the resident sequence handle.
    fn for_each_resident_cow_block(&self, _f: &mut dyn FnMut(u32)) {}
    /// Visits every physical GPU CoW block pinned by one inactive/dormant part handle.
    fn for_each_part_cow_block(&self, _part: &Self::Part, _f: &mut dyn FnMut(u32)) {}
    /// Owner-aware shared-slab summary naming active and dormant physical block owners.
    fn owned_kv_backing_summary(
        &self,
        _active_blocks: &[u32],
        _dormant_blocks: &[u32],
    ) -> crate::family::mem::resource_ledger::PooledKvBackingSummary {
        self.kv_backing_summary()
    }
    /// Actual routed-expert residency for coordinated publication with pooled KV. Hosts without a
    /// shared expert store return `None`, keeping expert metrics absent rather than zero.
    fn expert_residency_ledger_input(
        &self,
    ) -> Option<crate::family::mem::resource_ledger::ExpertResidencyLedgerInput> {
        None
    }
    /// Owner overlay under which [`CompactedExpertStore`] tracks its `ExpertWeights` /
    /// `StagingBuffers`, where present.
    fn expert_residency_ledger_owner(
        &self,
    ) -> Option<crate::family::mem::resource_ledger::ResourceOwnerId> {
        None
    }
    /// Consumed positions of the part currently active inside the step (`None` for unknown).
    fn resident_fed(&self) -> Option<usize> {
        None
    }
    /// Reclassifies pre-allocated startup state onto `ledger` before `PooledSessions` accounting.
    fn adopt_initial_ledger(
        &self,
        _ledger: &Arc<crate::family::mem::resource_ledger::ResourceLedger>,
    ) {
    }
    /// Finishes a save staged for the part that is about to leave.
    fn finish_save(&mut self) -> Result<()> {
        Ok(())
    }
    /// Discards a staged save without publishing it upon retirement of its owner's part.
    fn discard_save(&mut self) {}
    /// Whether the step's last forward failed. A turn that would keep the step warm for a prefix
    /// restore asks this first: a failed step holds no warm state to keep.
    fn forward_failed(&self) -> bool {
        false
    }
    /// Runs before a session's decode: the host's per-job bookkeeping that its own `decode` does.
    fn before_decode(&mut self) {}
    /// Every id that ends generation: the host's shared handle.
    fn eos_ids(&self) -> Arc<[u32]>;
    /// The logits the sampler may choose from.
    fn sampler_vocab(&self) -> usize;
    /// The rows of the embedding table: a token at or above it is refused.
    fn embedding_rows(&self) -> usize;
    /// Whether the host steps several parts in one batched body ([`Self::step_parts_drawn`]).
    /// A host that does not keeps the windows time sliced, a row after a row.
    fn batched(&self) -> bool {
        false
    }
    /// Checks whether `parts` can share one batched trunk pass.
    /// Pass `includes_active = true` to include the currently resident part.
    fn parts_can_batch_together(&self, _parts: &[&Self::Part], _includes_active: bool) -> bool {
        true
    }
    /// Reports whether the batched host draws tokens on the device.
    fn draws_on_device(&self) -> bool {
        self.batched()
    }
    /// Steps parts together and returns one logits row per part.
    fn step_parts_logits(
        &mut self,
        _parts: &mut [&mut Self::Part],
        _tokens: &[u32],
    ) -> Result<Vec<Vec<f32>>> {
        Err(EngError::Backend {
            operation: "pooled sessions",
            message: "this host has no batched logits step".to_owned(),
        })
    }
    /// The largest direct multi-row body this host has qualified. [`PooledSessions`] chunks a
    /// larger caller window into exact pieces at this runtime width before calling
    /// [`Self::step_parts_drawn`]. The conservative default is two rows. Batched hosts declare
    /// their own proven width.
    fn direct_window_rows(&self) -> usize {
        2
    }
    /// Steps every part once with its token in one batched body. Then draws the next token of each
    /// part from its own sampler on the device, in order. Called with two or more parts, each of
    /// which is out of the step (the step runs no part of its own). An error leaves every part in
    /// an unknown state.
    fn step_parts_drawn(
        &mut self,
        _parts: &mut [&mut Self::Part],
        _tokens: &[u32],
        _samplers: &[&Sampler],
    ) -> Result<Vec<u32>> {
        Err(EngError::Backend {
            operation: "pooled sessions",
            message: "this host has no batched step".to_owned(),
        })
    }
    /// Whether idle-session parking with physical VRAM and lease reclamation is armed.
    fn session_parking_armed(&self) -> bool {
        false
    }
    /// Physical GPU CoW KV block pool headroom: `(available_blocks, per_session_target_blocks,
    /// block_tokens)`, or `None` for non-CoW/linear-slab hosts.
    fn cow_pool_block_headroom(&self) -> Option<(usize, usize, usize)> {
        None
    }
    /// Whether budgeted semantic GDN anchors are armed.
    fn semantic_anchors_armed(&self) -> bool {
        false
    }
    /// Whether this host supports exact-length (`key.len() == prompt.len()`) semantic-anchor
    /// restore for mid-decode preemption swaps.
    fn supports_exact_length_anchor_swap(&self) -> bool {
        false
    }
    /// Whether a host tier exists to demote idle KV to under admission pressure, with parking
    /// and semantic anchors off.
    fn pressure_demote_armed(&self) -> bool {
        false
    }
    /// Synchronizes the step's device stream before dropping an inactive `Part`'s buffers.
    fn sync_for_reclaim(&mut self) -> Result<()> {
        Ok(())
    }
    /// Anchors exact KV blocks and GDN state for the currently active session.
    fn save_semantic_anchor(
        &mut self,
        _st: &DecodeSession,
        _key: &[u32],
        _kind: AnchorKind,
        _cancel: &AtomicBool,
    ) -> Result<bool> {
        Ok(false)
    }
    /// Longest matching semantic GDN anchor length up to `limit` tokens, without mutating GPU
    /// or session state.
    fn peek_semantic_anchor_len(&self, _prompt: &[u32], _limit: usize) -> usize {
        0
    }
    /// Longest matching semantic GDN anchor length up to `limit` tokens, permitting an exact-length
    /// match (`key.len() == prompt.len()`) for mid-decode preemption swap restore.
    fn peek_semantic_anchor_len_exact(&self, prompt: &[u32], limit: usize) -> usize {
        self.peek_semantic_anchor_len(prompt, limit)
    }
    /// Restores the longest matching semantic GDN anchor up to `limit` tokens.
    fn restore_semantic_anchor(
        &mut self,
        _st: &mut DecodeSession,
        _prompt: &[u32],
        _limit: usize,
    ) -> Result<usize> {
        Ok(0)
    }
    /// Restores the longest matching semantic GDN anchor up to `limit` tokens, permitting an
    /// exact-length match (`key.len() == prompt.len()`) for mid-decode preemption swap restore.
    fn restore_semantic_anchor_exact(
        &mut self,
        st: &mut DecodeSession,
        prompt: &[u32],
        limit: usize,
    ) -> Result<usize> {
        self.restore_semantic_anchor(st, prompt, limit)
    }
    /// Longest matching key length in the legacy `PrefixStore`, used to avoid overwriting a
    /// deeper semantic anchor restore.
    fn prefix_store_match_len(&self, _prompt: &[u32]) -> usize {
        0
    }
    /// Longest matching prompt prefix length (tokens) indexed on the durable disk tier. Returns `0`
    /// with no active disk tier or no matching prefix on disk. Pure in-memory index lookup (zero
    /// disk I/O).
    fn disk_match_len(&self, _prompt: &[u32]) -> usize {
        0
    }
    /// Shared atomic telemetry handle for session parking and semantic GDN anchors.
    fn session_park_telemetry(&self) -> Option<&Arc<SessionParkTelemetry>> {
        None
    }
    /// Starts an incremental copy-stream H2D prefix restore directly into an inactive `part`
    /// while other sequences continue decoding on the compute stream. Returns `Ok(None)` to fall
    /// back to synchronous `restore_prefix_under`.
    fn begin_part_h2d_restore(
        &mut self,
        _part: &mut Self::Part,
        _st: &mut DecodeSession,
        _prompt: &[u32],
        _part_id: u64,
    ) -> Result<Option<usize>> {
        Ok(None)
    }
    /// Advances an active copy-stream H2D restore on an inactive `part`.
    fn step_part_h2d_restore(
        &mut self,
        _part: &mut Self::Part,
        _max_chunks: usize,
        _blocking: bool,
    ) -> Result<bool> {
        Ok(true)
    }
    /// True for parts that already own their individual physical ledger allocations (e.g. via
    /// [`ResidentState::bind_resource_ledger`]). Thus [`PooledSessions`] avoids overwriting them
    /// with [`ResourceLedger::record_pooled_kv`].
    const OWNS_PER_PART_LEDGER: bool = false;
    /// Shared authoritative [`ResourceLedger`] owned by this part host, where available.
    fn resource_ledger_arc(
        &self,
    ) -> Option<Arc<crate::family::mem::resource_ledger::ResourceLedger>> {
        None
    }
    /// Registered owner identifier for this part host on [`Self::resource_ledger_arc`], keeping
    /// pooled KV overlays isolated across multiple steppers sharing one physical device ledger.
    fn ledger_owner_id(&self) -> Option<crate::family::mem::resource_ledger::ResourceOwnerId> {
        None
    }
    /// Non-physical-slab VMM telemetry for global KV physical backing already owned additively via
    /// `ResourceLedgerVmmHooks` (prevents double-counting `GlobalKv::backed_bytes`).
    fn vmm_kv_telemetry_input(
        &self,
        _total_parts: usize,
        _reclaimable_parts: usize,
        _logical_parts_ceiling: usize,
    ) -> Option<crate::family::mem::resource_ledger::PooledKvVmmTelemetryInput> {
        None
    }
    /// Contracts elastic VMM physical KV backing down to the chunk-aligned boundary covering
    /// `target_tokens` across all live inactive parts, returning reclaimed physical bytes.
    fn contract_vmm_backing(
        &mut self,
        _target_tokens: usize,
        _live_parts: &mut [&mut Self::Part],
    ) -> Result<u64> {
        Ok(0)
    }
    /// Binds an authoritative shared [`ResourceLedger`] created later into part-host state.
    fn bind_resource_ledger(
        &mut self,
        _ledger: &Arc<crate::family::mem::resource_ledger::ResourceLedger>,
    ) {
    }
    /// Shared physical NVMe budget (`KvDisk` + Honeycomb) owned by this part host, while armed.
    fn shared_disk_budget(&mut self) -> Option<Arc<crate::family::kv_disk::SharedDiskBudget>> {
        None
    }
    /// Cancels an active copy-stream H2D restore on an inactive `part`, resetting device state.
    fn abort_part_h2d_restore(
        &mut self,
        _part: &mut Self::Part,
        _st: &mut DecodeSession,
        _part_id: u64,
    ) {
    }
    /// Owner part id of the active async H2D import.
    fn active_h2d_owner(&self) -> Option<u64> {
        None
    }
    /// Aborts the import owned by `part_id`. Keeps the session state.
    /// Marks the crossing abort so a later step fails instead of reporting done.
    fn abort_active_h2d_import(&mut self, _part_id: u64, _part: &mut Self::Part) {}
    /// Part id of an import aborted by a crossing. A start or cancel clears this id.
    fn h2d_aborted_owner(&self) -> Option<u64> {
        None
    }
    /// Clears the crossing-abort marker on an explicit cancel.
    fn clear_h2d_aborted_owner(&mut self) {}
}

/// Derives linear `(fixed_bytes_per_part, bytes_per_cell)` from `part_bytes_at`, identifying
/// fixed-size or CoW-constant hosts (`bytes_per_cell == 0`) without multiplying state by ceiling.
pub(crate) fn linear_kv_backing_summary(
    part_bytes_at: impl Fn(usize) -> u64,
) -> crate::family::mem::resource_ledger::PooledKvBackingSummary {
    let at0 = part_bytes_at(0);
    let at256 = part_bytes_at(256);
    let at512 = part_bytes_at(512);
    if at0 == u64::MAX || at256 == u64::MAX || at512 == u64::MAX {
        let a1 = part_bytes_at(1);
        let a2 = part_bytes_at(2);
        let d12 = a2.saturating_sub(a1);
        if a2 == u64::MAX || a1 == u64::MAX || d12 == 0 {
            return crate::family::mem::resource_ledger::PooledKvBackingSummary::LinearPerPart {
                fixed_bytes_per_part: if a1 == u64::MAX { at0 } else { a1.max(at0) },
                bytes_per_cell: 0,
            };
        }
        return crate::family::mem::resource_ledger::PooledKvBackingSummary::LinearPerPart {
            fixed_bytes_per_part: a1.saturating_sub(d12).max(at0),
            bytes_per_cell: d12,
        };
    }
    let delta_block = at512.saturating_sub(at256);
    if delta_block == 0 {
        crate::family::mem::resource_ledger::PooledKvBackingSummary::LinearPerPart {
            fixed_bytes_per_part: at512.max(at0),
            bytes_per_cell: 0,
        }
    } else {
        let bpc = (delta_block / 256).max(1);
        crate::family::mem::resource_ledger::PooledKvBackingSummary::LinearPerPart {
            fixed_bytes_per_part: at256.saturating_sub(bpc.saturating_mul(256)).max(at0),
            bytes_per_cell: bpc,
        }
    }
}

struct TransientResizeGuard<'a> {
    ledger: &'a crate::family::mem::resource_ledger::ResourceLedger,
    domain: crate::family::mem::resource_ledger::PhysicalMemoryDomain,
    active: bool,
}

impl<'a> TransientResizeGuard<'a> {
    fn begin(
        ledger: &'a crate::family::mem::resource_ledger::ResourceLedger,
        summary: crate::family::mem::resource_ledger::PooledKvBackingSummary,
        new_part_bytes: u64,
    ) -> Self {
        use crate::family::mem::resource_ledger::PooledKvBackingSummary;
        let domain = ledger.canonical_device_domain();
        let active = match summary {
            PooledKvBackingSummary::LinearPerPart {
                fixed_bytes_per_part,
                bytes_per_cell,
            } if bytes_per_cell > 0 => {
                let kv_peak = new_part_bytes.saturating_sub(fixed_bytes_per_part);
                ledger.set_transient_peak_pair(domain, kv_peak, fixed_bytes_per_part);
                true
            }
            _ => false,
        };
        Self {
            ledger,
            domain,
            active,
        }
    }
}

impl Drop for TransientResizeGuard<'_> {
    fn drop(&mut self) {
        if self.active {
            self.ledger.set_transient_peak_pair(self.domain, 0, 0);
        }
    }
}

/// One session of a [`PooledSessions`] engine.
pub(crate) struct PooledSession<P> {
    core: DecodeSession,
    slot: Rc<SeqSlot<P>>,
    /// The number the session is named by in refusals.
    serial: u64,
}

/// The next session number: refusals name the session they refuse.
static NEXT_SERIAL: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

fn next_serial() -> u64 {
    NEXT_SERIAL.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
}

/// The executor of several sessions over one resident step.
pub(crate) struct PooledSessions<E: PartHost> {
    // Declaration order is drop order: the parts (and their graphs) go before the step.
    /// The small part the step runs while no session does. It is `Some` only while a session's
    /// part runs in the step, and then it waits here.
    idle: Option<E::Part>,
    /// Warm VRAM-resident idle parts retained below `high_watermark_pct` in `Auto` mode.
    /// Declared before `step` so any retained parts (and their captured CUDA graphs) drop first.
    warm_idle: Vec<WarmIdleEntry<E::Part>>,
    /// Whether a refused swap-back left a container crossed. `repair_crossed` returns at once
    /// while this is false, so the common path scans nothing.
    crossed_any: bool,
    /// The session whose part the step runs now. `None` while the idle part runs.
    resident: Option<Rc<SeqSlot<E::Part>>>,
    pool: Arc<CellPool>,
    /// Initial pool total at engine startup (floor for shrinking back on expert restoration).
    base_pool_total: usize,
    /// Upper bound on single-session ceiling (model trained context or explicit `--context-limit`).
    max_pool_ceiling: usize,
    /// The most cells one session holds: the context the card plan chose.
    ceiling: usize,
    max_seqs: usize,
    /// Whether the step cannot host more than one session (tiered experts and the like keep state
    /// outside a session's part). In that case a start that named no count serves its one session
    /// over the step's own planes instead of refusing. No part is ever built or swapped.
    single: bool,
    /// The least free VRAM seen at session open. Read for a new peak in live sessions (a throttled
    /// reading, nothing on the decode path).
    marks: crate::family::mem::fill::FreeMarks,
    /// Whether the last session request found the pool empty and said so.
    waiting: std::cell::Cell<bool>,
    /// The ids that end generation, and the sampler's vocabulary: the window's limits.
    eos: Arc<[u32]>,
    sampler_vocab: usize,
    idle_slots: Vec<Weak<SeqSlot<E::Part>>>,
    live_slots: Vec<Weak<SeqSlot<E::Part>>>,
    credit_slots: Vec<(u64, Weak<SeqSlot<E::Part>>)>,
    recurrent_backed_sessions: Option<usize>,
    recurrent_free_backed: Arc<AtomicUsize>,
    recurrent_credit_cells: usize,
    pressure_gate: PressureGate,
    idle_timeout: Duration,
    park_telemetry: Arc<SessionParkTelemetry>,
    last_restore_semantic: bool,
    /// Start of the current continuous calm interval (`live_cells <= 60%` of `base_pool_total`
    /// while experts are evicted). Utilization above the calm watermark or a committed eviction
    /// resets this to `None`, so restoration requires sustained calm, never thrashing.
    moe_calm_since: std::cell::Cell<Option<Instant>>,
    moe_restore_cooldown: Duration,
    /// How long admission pressure leaves a candidate that refused a demotion alone.
    pressure_refusal_cooldown: Duration,
    /// Backoff deadline after a failed progressive KV contraction so `batch_worker` never
    /// busy-spins on `Duration::ZERO` on a contraction error.
    kv_contraction_backoff_until: std::cell::Cell<Option<Instant>>,
    current_tenant_scope: [u8; 32],
    /// Signature of the physical backing last published for pooled multi-session accounting, so
    /// per-token occupancy changes do not take the publication lock until a turn boundary.
    accounting_backing_signature: std::cell::Cell<Option<u64>>,
    /// Reusable active/dormant physical-block lists and visited-slot addresses for verified
    /// shared-CoW owner accounting.
    cow_owner_scratch: std::cell::RefCell<(Vec<u32>, Vec<u32>, Vec<usize>)>,
    ledger: Arc<crate::family::mem::resource_ledger::ResourceLedger>,
    step: E,
}

/// Sizes `CellPool` from physical CoW slab capacity for a shared `PagedCowPool` owning global KV
/// backing (`slab_backed_bytes > 0`), keeping non-CoW and unbacked pools bounded by `ceiling`.
fn pooled_cell_pool_total(
    ceiling: usize,
    summary: &crate::family::mem::resource_ledger::PooledKvBackingSummary,
) -> usize {
    match *summary {
        crate::family::mem::resource_ledger::PooledKvBackingSummary::PagedCowPool {
            slab_backed_bytes,
            usable_blocks,
            block_tokens,
            ..
        } if slab_backed_bytes > 0 => usable_blocks.saturating_mul(block_tokens).max(ceiling),
        _ => ceiling,
    }
}

/// The reason text for a save that returned without an anchor.
const NO_ANCHOR_REASON: &str = "the host tier wrote no anchor";

struct RestoreQuery<'a> {
    prompt: &'a [u32],
    limit: usize,
    limit_ceiling: usize,
    credit_id: u64,
    park_store_armed: bool,
    allow_exact: bool,
    legacy_len: usize,
    sem_len: usize,
    best_anchor: Option<&'a crate::family::session_park::AnchorSlotMeta>,
}

/// Why a KV copy that admission pressure wanted to demote stayed on the device.
#[derive(Clone, Copy)]
enum PressureRefusal {
    /// The save returned without an anchor.
    NoAnchor,
    /// The host tier's step or store returned an error.
    HostTierError,
    /// The step reported a device fault.
    DeviceFault,
}

/// The time a candidate waits after it refuses a pressure demotion. A save copies the whole KV
/// into the host tier before the tier answers. One pressure event therefore asks each candidate
/// at most once. The interval bounds the copy cost of a host tier that refuses. It is a chosen
/// bound, not a measured one.
// TODO(pressure-cooldown-interval): replace the chosen interval when the save cost of a
// refusing host tier is measured on a device.
const PRESSURE_REFUSAL_COOLDOWN: std::time::Duration = std::time::Duration::from_secs(1);

/// Whether a candidate that refused a pressure demotion at `refused_at` is still inside its
/// `cooldown`.
fn pressure_refusal_cooling(refused_at: Option<Instant>, cooldown: Duration) -> bool {
    refused_at.is_some_and(|at| at.elapsed() < cooldown)
}

/// Notes one pressure-demotion refusal. The bounded tracer carries every refusal up to its byte
/// bound. Standard error carries the first refusal of each kind per process. A host tier that
/// keeps refusing therefore does not fill the log from every retry loop. `err` is the host
/// tier's or the step's error. It is `None` for a save that returned without an anchor. The
/// function builds the error text only for a line that it prints or traces.
fn note_pressure_refusal(label: &str, kind: PressureRefusal, err: Option<&EngError>) {
    static NOTED: [std::sync::atomic::AtomicBool; 3] = [
        std::sync::atomic::AtomicBool::new(false),
        std::sync::atomic::AtomicBool::new(false),
        std::sync::atomic::AtomicBool::new(false),
    ];
    let (noted, code) = match kind {
        PressureRefusal::NoAnchor => (&NOTED[0], "no_anchor"),
        PressureRefusal::HostTierError => (&NOTED[1], "host_tier_error"),
        PressureRefusal::DeviceFault => (&NOTED[2], "device_fault"),
    };
    match err {
        Some(err) => tracing::warn!(
            operation = "park_pressure_refusal",
            family = label,
            resource = "kv_cache",
            outcome = "refused",
            code,
            reason = %err.describe(),
            "pressure demotion refused"
        ),
        None => tracing::warn!(
            operation = "park_pressure_refusal",
            family = label,
            resource = "kv_cache",
            outcome = "refused",
            code,
            reason = NO_ANCHOR_REASON,
            "pressure demotion refused"
        ),
    }
    if !noted.swap(true, std::sync::atomic::Ordering::Relaxed) {
        let reason = err
            .map(EngError::describe)
            .unwrap_or_else(|| NO_ANCHOR_REASON.to_owned());
        eprintln!("{label}: pressure demotion refused: {reason}");
    }
}

impl<E: PartHost> PooledSessions<E> {
    #[cfg(test)]
    pub(crate) fn step_supports_compact_scoring(&self) -> bool {
        self.step.supports_compact_scoring()
    }

    /// Takes over a built step and the session the engine opened with. The step's planes were
    /// sized for the whole context: they go back to the card and their cells become the pool.
    /// Every session starts with the cells its request needs and grows as it decodes.
    pub(crate) fn new(
        mut step: E,
        core: DecodeSession,
        max_seqs: usize,
        allow_single: bool,
    ) -> Result<(Self, PooledSession<E::Part>)> {
        // The planner funded a count beside the banks: the executor never admits more.
        let max_seqs = step
            .funded_sessions()
            .map_or(max_seqs, |funded| max_seqs.min(funded.max(1)));
        // A start that named no session count and whose step cannot host sessions (or whose
        // admission stepped down to 1 session on a step whose planes already cover `ceiling_cells`)
        // serves one session directly on the step's planes without allocating an extra idle part.
        // On-demand growing hosts (`context_cells() < ceiling_cells()`) stay `!single` so
        // `grow_part` still expands past `INITIAL_CELLS`.
        let single = allow_single
            && step.progressive_kv().is_none()
            && (step.check_sessions().is_err()
                || (max_seqs <= 1 && step.context_cells() >= step.ceiling_cells()));
        if !single {
            step.check_sessions()?;
        }
        let ceiling = step.ceiling_cells();
        let max_pool_ceiling = step.trained_ceiling_cells().max(ceiling);
        let initial = INITIAL_CELLS.min(ceiling);
        let max_seqs = max_seqs.min(ceiling / initial.max(1));
        let pool = CellPool::new(pooled_cell_pool_total(ceiling, &step.kv_backing_summary()));
        let base_pool_total = pool.total();
        let park_telemetry = step
            .session_park_telemetry()
            .map(Arc::clone)
            .unwrap_or_else(|| Arc::new(SessionParkTelemetry::default()));
        park_telemetry.attach_cell_pool(&pool);
        park_telemetry.set_armed(
            PartHost::session_parking_armed(&step) || PartHost::semantic_anchors_armed(&step),
        );
        let pol = park_telemetry.policy();
        let (ledger, created_fallback_ledger) = match PartHost::resource_ledger_arc(&step) {
            Some(existing) => (existing, false),
            None => {
                let total = step.total_device_bytes().unwrap_or(0);
                let free = step.free_device_bytes().unwrap_or(0);
                (
                    Arc::new(
                        crate::family::mem::resource_ledger::ResourceLedger::try_from_current_host_with_device_key(
                            total, free, 0, None,
                        )?,
                    ),
                    true,
                )
            }
        };
        if created_fallback_ledger {
            PartHost::adopt_initial_ledger(&step, &ledger);
        }
        PartHost::bind_resource_ledger(&mut step, &ledger);
        park_telemetry.attach_resource_ledger(Arc::clone(&ledger));
        let pressure_gate = PressureGate::new(pol.low_watermark_pct, pol.high_watermark_pct);
        let idle_timeout = Duration::from_millis(pol.idle_timeout_ms);
        if single {
            // The step's own planes are the session's; the lease still follows the tokens it
            // has, and grows with them.
            let lease = pool.lease_for(INITIAL_CELLS.min(ceiling), ceiling)?;
            let credit_id = next_serial();
            let slot = Rc::new(SeqSlot {
                inner: RefCell::new(SlotInner {
                    credit_id,
                    part_id: next_serial(),
                    part: None,
                    lease,
                    recurrent_credit: None,
                    idle: false,
                    pending_target_cells: None,
                    valid_prefix: Arc::from([]),
                    pressure_refused_at: None,
                    turn_forward_steer: None,
                    crossed: false,
                }),
            });
            eprintln!(
                "{}: sessions: this step serves one session ({} cells); a start that names \
                 max_seqs above one needs the plain resident step",
                E::LABEL,
                pool.total()
            );
            let this = Self {
                idle: None,
                warm_idle: Vec::new(),
                crossed_any: false,
                resident: Some(Rc::clone(&slot)),
                pool,
                base_pool_total,
                max_pool_ceiling,
                ceiling,
                max_seqs: 1,
                single: true,
                marks: crate::family::mem::fill::FreeMarks::default(),
                waiting: std::cell::Cell::new(false),
                eos: step.eos_ids(),
                sampler_vocab: step.sampler_vocab(),
                idle_slots: Vec::new(),
                live_slots: vec![Rc::downgrade(&slot)],
                credit_slots: vec![(credit_id, Rc::downgrade(&slot))],
                recurrent_backed_sessions: None,
                recurrent_free_backed: Arc::new(AtomicUsize::new(0)),
                recurrent_credit_cells: 0,
                pressure_gate,
                idle_timeout,
                park_telemetry,
                last_restore_semantic: false,
                moe_calm_since: std::cell::Cell::new(None),
                moe_restore_cooldown: Duration::from_secs(5),
                pressure_refusal_cooldown: PRESSURE_REFUSAL_COOLDOWN,
                kv_contraction_backoff_until: std::cell::Cell::new(None),
                current_tenant_scope: [0u8; 32],
                accounting_backing_signature: std::cell::Cell::new(None),
                cow_owner_scratch: std::cell::RefCell::new((Vec::new(), Vec::new(), Vec::new())),
                ledger,
                step,
            };
            this.sync_allocated_cells();
            return Ok((
                this,
                PooledSession {
                    core,
                    slot,
                    serial: next_serial(),
                },
            ));
        }
        let recurrent_backed_sessions = if max_seqs <= 1 {
            None
        } else if let Some(backed) = step.dynamic_recurrent_backed_sessions() {
            let clamped = backed.max(1).min(max_seqs);
            (clamped < max_seqs).then_some(clamped)
        } else {
            let env_cfg = DynamicRecurrentReserveConfig::from_env()?;
            env_cfg
                .backed_active_sessions(max_seqs, QUALIFIED_DEFAULT_DYNAMIC_RECURRENT_RESERVE)
                .filter(|&b| b < max_seqs)
        };
        let recurrent_credit_cells = if recurrent_backed_sessions.is_some() {
            let (per_session_fixed, per_cell) = match step.kv_backing_summary() {
                crate::family::mem::resource_ledger::PooledKvBackingSummary::LinearPerPart {
                    fixed_bytes_per_part,
                    bytes_per_cell,
                } => (fixed_bytes_per_part, bytes_per_cell),
                crate::family::mem::resource_ledger::PooledKvBackingSummary::PagedCowPool {
                    fixed_bytes_per_part,
                    ..
                } => (fixed_bytes_per_part, 0),
            };
            if per_session_fixed == 0 || per_cell == 0 {
                0
            } else {
                usize::try_from(per_session_fixed.div_ceil(per_cell)).unwrap_or(usize::MAX)
            }
        } else {
            0
        };
        let recurrent_free_backed =
            Arc::new(AtomicUsize::new(recurrent_backed_sessions.unwrap_or(0)));
        let seed_recurrent = if recurrent_backed_sessions.is_some() {
            recurrent_free_backed.fetch_sub(1, std::sync::atomic::Ordering::Relaxed);
            Some(RecurrentSlotCredit::Backed(Arc::clone(
                &recurrent_free_backed,
            )))
        } else {
            None
        };
        let small = step.part_bytes_at(initial);
        let lease = pool.lease_for(initial, ceiling)?;
        let mut first = step.new_part(initial)?;
        step.check_dormant_latch()?;
        step.swap_part_checked(&mut first)?;
        step.sync_for_reclaim()?;
        E::invalidate_part_graphs(&mut first);
        drop(first);
        let part = step.new_part(initial)?;
        let credit_id = next_serial();
        let slot = Rc::new(SeqSlot {
            inner: RefCell::new(SlotInner {
                credit_id,
                part_id: next_serial(),
                part: Some(part),
                lease,
                recurrent_credit: seed_recurrent,
                idle: false,
                pending_target_cells: None,
                valid_prefix: Arc::from([]),
                pressure_refused_at: None,
                turn_forward_steer: None,
                crossed: false,
            }),
        });
        eprintln!(
            "{}: sessions: one pool of {} cells, up to {ceiling} for one session ({} each when \
             {max_seqs} are live); a session holds the cells of its tokens ({small} B of state \
             at start) and grows as it decodes; a request the pool cannot fund waits",
            E::LABEL,
            pool.total(),
            even_share(ceiling, max_seqs)
        );
        let mut this = Self {
            idle: None,
            warm_idle: Vec::new(),
            crossed_any: false,
            resident: None,
            pool,
            base_pool_total,
            max_pool_ceiling,
            ceiling,
            max_seqs,
            single: false,
            marks: crate::family::mem::fill::FreeMarks::default(),
            waiting: std::cell::Cell::new(false),
            eos: step.eos_ids(),
            sampler_vocab: step.sampler_vocab(),
            idle_slots: Vec::new(),
            live_slots: vec![Rc::downgrade(&slot)],
            credit_slots: vec![(credit_id, Rc::downgrade(&slot))],
            recurrent_backed_sessions,
            recurrent_free_backed,
            recurrent_credit_cells,
            pressure_gate,
            idle_timeout,
            park_telemetry,
            last_restore_semantic: false,
            moe_calm_since: std::cell::Cell::new(None),
            moe_restore_cooldown: Duration::from_secs(5),
            pressure_refusal_cooldown: PRESSURE_REFUSAL_COOLDOWN,
            kv_contraction_backoff_until: std::cell::Cell::new(None),
            current_tenant_scope: [0u8; 32],
            accounting_backing_signature: std::cell::Cell::new(None),
            cow_owner_scratch: std::cell::RefCell::new((Vec::new(), Vec::new(), Vec::new())),
            ledger,
            step,
        };
        let mut seed = PooledSession {
            core,
            slot,
            serial: next_serial(),
        };
        if PartHost::session_parking_armed(&this.step) {
            this.park_idle_session_impl(&mut seed, ParkReason::SeedIdle, &AtomicBool::new(false))?;
        }
        this.sync_allocated_cells();
        Ok((this, seed))
    }

    /// Puts a crossed container's own part back under the step.
    ///
    /// A refused swap-back exchanges nothing. The step keeps the temporary part, and the
    /// container keeps the part that was under the step. The container's id, lease, credit,
    /// prefix and history still describe the part the step runs.
    ///
    /// At most one container is crossed at a time. Every operation that would swap a part, or
    /// consume a warm entry or a slot's part, calls this first. On success the container holds
    /// its own part again and the flag clears. On a refusal the error returns unchanged.
    /// Nothing further is touched.
    ///
    /// `crossed_any` keeps the common path free of scans. A second crossed container, or a
    /// crossed slot without a part, is a state no refused swap can produce. This function
    /// reports that state and swaps nothing. The report repeats on every later call, so that
    /// state ends the executor's life. A crossed slot that went away with its session leaves
    /// nothing to fix, and the flag clears.
    fn repair_crossed(&mut self) -> Result<()> {
        if !self.crossed_any {
            return Ok(());
        }
        let mut crossed_warm = None;
        for (idx, entry) in self.warm_idle.iter().enumerate() {
            if !entry.crossed {
                continue;
            }
            if crossed_warm.is_some() {
                return Err(Self::crossed_invariant());
            }
            crossed_warm = Some(idx);
        }
        let mut crossed_slot = None;
        for weak in self.live_slots.iter().chain(&self.idle_slots) {
            let Some(slot) = weak.upgrade() else {
                continue;
            };
            if !slot.inner.borrow().crossed {
                continue;
            }
            // A slot that fell idle is in both registries. The same container seen twice is
            // one crossing, not two.
            if crossed_slot
                .as_ref()
                .is_some_and(|found| Rc::ptr_eq(found, &slot))
            {
                continue;
            }
            if crossed_warm.is_some() || crossed_slot.is_some() {
                return Err(Self::crossed_invariant());
            }
            crossed_slot = Some(slot);
        }
        match (crossed_warm, crossed_slot) {
            (Some(idx), None) => {
                Self::abort_h2d_before_crossing(
                    &mut self.step,
                    self.warm_idle[idx].part_id,
                    &mut self.warm_idle[idx].part,
                );
                self.step.swap_part_checked(&mut self.warm_idle[idx].part)?;
                self.warm_idle[idx].crossed = false;
            }
            (None, Some(slot)) => {
                let mut inner = slot.inner.borrow_mut();
                let part_id = inner.part_id;
                let Some(part) = inner.part.as_mut() else {
                    return Err(Self::crossed_invariant());
                };
                Self::abort_h2d_before_crossing(&mut self.step, part_id, part);
                self.step.swap_part_checked(part)?;
                inner.crossed = false;
            }
            _ => {}
        }
        self.crossed_any = false;
        Ok(())
    }

    /// The error for a crossed state that no refused swap can produce.
    fn crossed_invariant() -> EngError {
        EngError::Backend {
            operation: "qwen36_cuda_sessions",
            message: "a crossed container's part is inconsistent".to_owned(),
        }
    }

    fn slot_part_id(slot: &Rc<SeqSlot<E::Part>>) -> u64 {
        slot.inner.borrow().part_id
    }

    fn abort_h2d_before_crossing(step: &mut E, part_id: u64, part: &mut E::Part) {
        if PartHost::active_h2d_owner(step) == Some(part_id) {
            PartHost::abort_active_h2d_import(step, part_id, part);
        }
    }

    /// Makes `slot`'s part the one the step runs. A part that takes the step's place carries the
    /// turn's effort of `slot`. A crossing aborts its in-flight async H2D import first.
    fn activate(&mut self, slot: &Rc<SeqSlot<E::Part>>) -> Result<()> {
        // A crossed container gets its own part back before anything else happens. While that
        // is refused this returns the refusal and swaps nothing.
        self.repair_crossed()?;
        // A latched executor refuses the swap, and the swap cannot say so. Asked first, before
        // the slot is marked as running and before the part leaves it, so a slot that is already
        // resident is refused as well and keeps everything it holds. That is fail-closed on
        // purpose: an already-resident slot needs no swap, so refusing it stops reclaim instead
        // of letting the pool keep running on a latched executor.
        self.step.check_dormant_latch()?;
        {
            let mut inner = slot.inner.borrow_mut();
            inner.idle = false;
            // A slot that runs a turn is asked again the next time it falls idle.
            inner.pressure_refused_at = None;
        }
        if self
            .resident
            .as_ref()
            .is_some_and(|resident| Rc::ptr_eq(resident, slot))
        {
            return Ok(());
        }
        // A save staged for the part that leaves finishes before the parts change places.
        self.step.finish_save()?;
        let part_id = Self::slot_part_id(slot);
        let Some(mut part) = slot.inner.borrow_mut().part.take() else {
            return Err(EngError::Backend {
                operation: "qwen36_cuda_sessions",
                message: "the session's sequence part is missing".to_owned(),
            });
        };
        Self::abort_h2d_before_crossing(&mut self.step, part_id, &mut part);
        if let Err(err) = self.step.swap_part_checked(&mut part) {
            // A refused swap exchanges nothing, so the part is still the slot's: it goes back
            // and the caller sees the fault.
            slot.inner.borrow_mut().part = Some(part);
            return Err(err);
        }
        match self.resident.replace(Rc::clone(slot)) {
            Some(left) => left.inner.borrow_mut().part = Some(part),
            None => self.idle = Some(part),
        }
        self.apply_turn_effort(slot)
    }

    /// Applies the turn's effort of `slot` to the part the step holds. The effort stays on the
    /// slot: the next part the turn swaps in must carry it as well. `reset_for_request`, a score
    /// call and parking clear it. A bare `reset` does not.
    fn apply_turn_effort(&mut self, slot: &Rc<SeqSlot<E::Part>>) -> Result<()> {
        let effort = slot.inner.borrow().turn_forward_steer;
        match effort {
            Some(effort) => TokenStepper::set_forward_steer_effort(&mut self.step, effort),
            None => Ok(()),
        }
    }

    /// Exports the complete state of one session after making its part resident. Test-only: the
    /// serving API does not expose host snapshot reads on the decode path.
    #[cfg(all(test, feature = "native-cuda"))]
    pub(crate) fn export_session_snapshot(
        &mut self,
        session: &mut PooledSession<E::Part>,
    ) -> Result<Option<crate::family::step::snapshot::StateSnapshot>> {
        self.activate(&session.slot)?;
        self.step.export_active_part_snapshot()
    }

    /// Whether the session whose part runs in the step was dropped. The executor's own handle is
    /// then the only one left, and the part and the cells it holds belong to nobody.
    fn orphaned(&self) -> bool {
        self.resident
            .as_ref()
            .is_some_and(|resident| Rc::strong_count(resident) == 1)
    }

    /// Gives the planes and the cells of a dropped resident session back to the card and the pool.
    /// Every drop path (a failed setup, a failed window, or a pool trimming idle sessions) leaves
    /// it here. Thus one call at each entry covers them all.
    fn reclaim(&mut self) {
        if self.orphaned() {
            let orphan_credit_id = self
                .resident
                .as_ref()
                .map(|res| res.inner.borrow().credit_id);
            if !self.single
                && PartHost::semantic_anchors_armed(&self.step)
                && let Some(res) = &self.resident
            {
                let (part_id, valid_prefix) = {
                    let inner = res.inner.borrow();
                    (inner.part_id, Arc::clone(&inner.valid_prefix))
                };
                if self.park_telemetry.max_vram_owned_blocks(part_id).is_some() {
                    let _ = self.materialize_resident_part(part_id, &valid_prefix, 0);
                }
            }
            // A save the dropped session staged that cannot finish is lost with it; its planes
            // and cells go back all the same. Discard it, do not publish: the entry would
            // name a session nothing can restore.
            self.step.discard_save();
            // A latched executor refuses the swap; the orphaned part then stays in the step, which
            // runs no further device work. The reclaim path has no caller to report to.
            let _ = self.force_deactivate();
            if let Some(cid) = orphan_credit_id {
                self.release_progressive_credit(cid);
            }
        }
        self.sweep_dropped_progressive_credits();
        self.rebalance_recurrent_credits();
        if self.recurrent_backed_sessions.is_none() {
            self.sync_allocated_cells();
        }
        // Only update the continuous calm dwell clock here; physical expert restoration runs
        // asynchronously from `background_step()` so incoming request admission never stalls
        // synchronously or restores experts right before another pressure wave allocates KV.
        self.update_moe_calm_clock(Instant::now());
    }

    fn try_take_atomic_backed(free_backed: &AtomicUsize) -> bool {
        let mut cur = free_backed.load(std::sync::atomic::Ordering::Relaxed);
        while cur > 0 {
            match free_backed.compare_exchange_weak(
                cur,
                cur - 1,
                std::sync::atomic::Ordering::Relaxed,
                std::sync::atomic::Ordering::Relaxed,
            ) {
                Ok(_) => return true,
                Err(observed) => cur = observed,
            }
        }
        false
    }

    fn try_take_backed_slot(&self) -> bool {
        Self::try_take_atomic_backed(&self.recurrent_free_backed)
    }

    fn try_acquire_recurrent_credit(&self) -> Result<Option<RecurrentSlotCredit>> {
        if self.single || self.recurrent_backed_sessions.is_none() {
            return Ok(None);
        }
        if self.try_take_backed_slot() {
            return Ok(Some(RecurrentSlotCredit::Backed(Arc::clone(
                &self.recurrent_free_backed,
            ))));
        }
        if self.recurrent_credit_cells == 0 {
            return Ok(None);
        }
        let lease = self.pool.lease(self.recurrent_credit_cells).ok_or_else(|| {
            EngError::MemoryPlan(format!(
                "{}: dynamic recurrent reserve requires {} free cells for an additional concurrent session ({} of {} cells free); request waits for slack",
                E::LABEL,
                self.recurrent_credit_cells,
                self.pool.free(),
                self.pool.total(),
            ))
        })?;
        Ok(Some(RecurrentSlotCredit::CellSlack(lease)))
    }

    fn rebalance_recurrent_credits(&mut self) {
        if self.single || self.recurrent_backed_sessions.is_none() {
            return;
        }
        while self
            .recurrent_free_backed
            .load(std::sync::atomic::Ordering::Relaxed)
            > 0
        {
            let mut promoted = false;
            if let Some(res) = &self.resident {
                let mut inner = res.inner.borrow_mut();
                if !inner.crossed
                    && inner
                        .recurrent_credit
                        .as_ref()
                        .is_some_and(RecurrentSlotCredit::is_cell_slack)
                    && self.try_take_backed_slot()
                {
                    inner.recurrent_credit = Some(RecurrentSlotCredit::Backed(Arc::clone(
                        &self.recurrent_free_backed,
                    )));
                    promoted = true;
                }
            }
            if !promoted {
                for weak in &self.live_slots {
                    let Some(slot) = weak.upgrade() else {
                        continue;
                    };
                    let mut inner = slot.inner.borrow_mut();
                    if !inner.crossed
                        && inner
                            .recurrent_credit
                            .as_ref()
                            .is_some_and(RecurrentSlotCredit::is_cell_slack)
                        && self.try_take_backed_slot()
                    {
                        inner.recurrent_credit = Some(RecurrentSlotCredit::Backed(Arc::clone(
                            &self.recurrent_free_backed,
                        )));
                        promoted = true;
                        break;
                    }
                }
            }
            if !promoted {
                let free_backed = &self.recurrent_free_backed;
                for entry in &mut self.warm_idle {
                    if !entry.crossed
                        && entry
                            .recurrent_credit
                            .as_ref()
                            .is_some_and(RecurrentSlotCredit::is_cell_slack)
                        && Self::try_take_atomic_backed(free_backed)
                    {
                        entry.recurrent_credit =
                            Some(RecurrentSlotCredit::Backed(Arc::clone(free_backed)));
                        promoted = true;
                        break;
                    }
                }
            }
            if !promoted {
                break;
            }
        }
        self.sync_allocated_cells();
    }

    fn has_free_or_reclaimable_backed_recurrent(&self) -> bool {
        if self.single
            || self.recurrent_backed_sessions.is_none()
            || self.recurrent_credit_cells == 0
        {
            return true;
        }
        if self
            .recurrent_free_backed
            .load(std::sync::atomic::Ordering::Relaxed)
            > 0
        {
            return true;
        }
        if self.warm_idle.iter().any(|e| {
            !e.crossed
                && e.recurrent_credit
                    .as_ref()
                    .is_some_and(RecurrentSlotCredit::is_backed)
        }) {
            return true;
        }
        self.idle_slots.iter().any(|weak| {
            weak.upgrade().is_some_and(|slot| {
                let inner = slot.inner.borrow();
                inner.idle
                    && !inner.crossed
                    && inner
                        .recurrent_credit
                        .as_ref()
                        .is_some_and(RecurrentSlotCredit::is_backed)
            })
        })
    }

    fn next_recurrent_credit_cells_for_new_slot(&self) -> usize {
        if self.has_free_or_reclaimable_backed_recurrent() {
            0
        } else {
            self.recurrent_credit_cells
        }
    }

    /// Snapshot of dynamic recurrent-state credit accounting while enabled on this executor.
    #[allow(
        dead_code,
        reason = "shared dynamic recurrent credit telemetry reader for pooled step executors"
    )]
    pub(crate) fn recurrent_reserve_snapshot(&self) -> Option<RecurrentReserveSnapshot> {
        let backed_sessions = self.recurrent_backed_sessions?;
        let mut slack_sessions = 0usize;
        let mut slack_cells = 0usize;
        let mut seen_ptrs = Vec::new();
        if let Some(res) = &self.resident
            && !self.orphaned()
        {
            seen_ptrs.push(Rc::as_ptr(res));
            let c = res.inner.borrow().recurrent_credit_cells();
            if c > 0 {
                slack_sessions += 1;
                slack_cells = slack_cells.saturating_add(c);
            }
        }
        for weak in self.live_slots.iter().chain(&self.idle_slots) {
            if let Some(slot) = weak.upgrade() {
                let ptr = Rc::as_ptr(&slot);
                if seen_ptrs.contains(&ptr) {
                    continue;
                }
                seen_ptrs.push(ptr);
                let c = slot.inner.borrow().recurrent_credit_cells();
                if c > 0 {
                    slack_sessions += 1;
                    slack_cells = slack_cells.saturating_add(c);
                }
            }
        }
        for entry in &self.warm_idle {
            let c = entry.recurrent_credit_cells();
            if c > 0 {
                slack_sessions += 1;
                slack_cells = slack_cells.saturating_add(c);
            }
        }
        Some(RecurrentReserveSnapshot {
            backed_sessions,
            free_backed_sessions: self
                .recurrent_free_backed
                .load(std::sync::atomic::Ordering::Relaxed),
            cells_per_unbacked_session: self.recurrent_credit_cells,
            active_cell_slack_sessions: slack_sessions,
            held_cell_slack_cells: slack_cells,
        })
    }

    fn track_credit_slot(&mut self, credit_id: u64, slot: &Rc<SeqSlot<E::Part>>) {
        self.sweep_dropped_progressive_credits();
        if !self.credit_slots.iter().any(|(id, _)| *id == credit_id) {
            self.credit_slots.push((credit_id, Rc::downgrade(slot)));
        }
    }

    fn sweep_dropped_progressive_credits(&mut self) {
        let mut released = Vec::new();
        let warm_ids: Vec<u64> = self.warm_idle.iter().map(|e| e.credit_id).collect();
        self.credit_slots.retain(|(cid, weak)| {
            if weak.upgrade().is_some() {
                return true;
            }
            if !warm_ids.contains(cid) {
                released.push(*cid);
            }
            false
        });
        if let Some(coord) = self.step.progressive_kv_mut() {
            for cid in released {
                coord.release_session(cid);
            }
        }
    }

    fn apply_progressive_growth_step(&mut self, growth: Option<KvGrowthStep>) -> Result<()> {
        let Some(step) = growth else {
            return Ok(());
        };
        // Growth resizes the part under the step, which is a crossed container's own part while
        // a container is crossed. The repair puts that part's container back first, and a
        // refused repair stops the growth.
        self.repair_crossed()?;
        // The arbitrator contracts the routed-expert budget when KV grows. Enforce that target
        // on the physical expert owner before resizing any KV backing; failure leaves KV intact.
        // Protect every unrelated outstanding device commitment while planning the migration.
        let started = Instant::now();
        // Each stage writes its own refusal with the error's text: the three stages answer one error,
        // so the caller cannot tell them apart (#252). The expert-budget line carries the planner's
        // disposition (#253).
        let refused = |stage: &'static str, error: String| {
            tracing::info!(
                operation = "progressive_kv_growth_step",
                family = E::LABEL,
                resource = "kv_cache",
                cells = step.new_physical_tokens,
                stage,
                elapsed_us = started.elapsed().as_micros() as u64,
                outcome = "refused",
                error = %error,
                "progressive KV growth step refused; the caller rolls the coordinator back"
            );
        };
        let expert_started = Instant::now();
        let protected_commitments = self.protected_device_outstanding_commitments(0, 0);
        self.step
            .enforce_expert_budget(step.new_expert_budget_bytes, protected_commitments)
            .inspect_err(|e| refused("expert_budget", e.describe()))?;
        let expert_us = expert_started.elapsed().as_micros() as u64;
        let idle_started = Instant::now();
        self.reclaim_idle_kv_only(0, step.added_kv_bytes)
            .inspect_err(|e| refused("idle_kv_reclaim", e.describe()))?;
        let idle_us = idle_started.elapsed().as_micros() as u64;
        self.invalidate_all_graphs();
        let kv_started = Instant::now();
        self.step
            .apply_progressive_kv_growth(&step)
            .inspect_err(|e| refused("kv_backing", e.describe()))?;
        tracing::info!(
            operation = "progressive_kv_growth_step",
            family = E::LABEL,
            resource = "kv_cache",
            cells = step.new_physical_tokens,
            bytes = step.added_kv_bytes,
            expert_us,
            idle_kv_us = idle_us,
            kv_us = kv_started.elapsed().as_micros() as u64,
            elapsed_us = started.elapsed().as_micros() as u64,
            outcome = "applied",
            "progressive KV growth step applied"
        );
        if step.new_physical_tokens > self.pool.total() {
            let extra = step.new_physical_tokens - self.pool.total();
            self.pool.grow_total(extra);
        }
        self.ceiling = self
            .ceiling
            .max(step.new_physical_tokens.min(self.max_pool_ceiling));
        self.moe_calm_since.set(None);
        self.sync_allocated_cells();
        Ok(())
    }

    /// Applies a coordinator growth step. On refusal by the physical step, restores the
    /// pre-operation coordinator snapshot, so the arbitrator never stays ahead of physical KV.
    fn apply_progressive_growth_step_rolling_back(
        &mut self,
        growth: Option<KvGrowthStep>,
        saved_coordinator: Option<StepProgressiveKvCoordinator>,
    ) -> Result<()> {
        match self.apply_progressive_growth_step(growth) {
            Ok(()) => Ok(()),
            Err(err) => {
                if let (Some(prev), Some(coord)) =
                    (saved_coordinator, self.step.progressive_kv_mut())
                {
                    *coord = prev;
                }
                Err(err)
            }
        }
    }

    fn maybe_contract_progressive_kv(&mut self) {
        if self.single {
            return;
        }
        self.sweep_dropped_progressive_credits();
        let active_cells = self.pool.total().saturating_sub(self.pool.free());
        let saved_coord = self.step.progressive_kv().cloned();
        let contraction = self
            .step
            .progressive_kv_mut()
            .and_then(|coord| coord.maybe_contract(active_cells).ok().flatten());
        if let Some(step) = contraction {
            self.invalidate_all_graphs();
            if let Err(err) = self.step.apply_progressive_kv_contraction(&step) {
                if let (Some(prev), Some(coord)) = (saved_coord, self.step.progressive_kv_mut()) {
                    *coord = prev;
                }
                let backoff = self.moe_restore_cooldown.max(Duration::from_secs(5));
                self.kv_contraction_backoff_until
                    .set(Some(Instant::now() + backoff));
                tracing::warn!(
                    operation = "progressive_kv_contract",
                    family = E::LABEL,
                    resource = "kv_cache",
                    cells = step.new_physical_tokens,
                    outcome = "failed",
                    "progressive KV contraction failed; coordinator rolled back"
                );
                eprintln!("{}: progressive KV contraction failed: {err:?}", E::LABEL);
                return;
            }
            let vmm_reclaimed = self.contract_live_vmm_parts(step.new_physical_tokens);
            let mut reclaimed_bytes = match vmm_reclaimed {
                Ok(b) if b > 0 => b,
                Ok(_) => step.freed_kv_bytes,
                Err(err) => {
                    tracing::warn!(
                        operation = "progressive_kv_contract",
                        family = E::LABEL,
                        resource = "kv_cache",
                        cells = step.new_physical_tokens,
                        outcome = "vmm_contract_deferred",
                        "elastic VMM physical contraction deferred after error"
                    );
                    eprintln!(
                        "{}: elastic VMM physical contraction error: {err:?}",
                        E::LABEL
                    );
                    step.freed_kv_bytes
                }
            };
            match self.contract_linear_parts(step.new_physical_tokens) {
                Ok(bytes) => reclaimed_bytes = reclaimed_bytes.saturating_add(bytes),
                Err(err) => {
                    tracing::warn!(
                        operation = "progressive_kv_contract",
                        family = E::LABEL,
                        resource = "kv_cache",
                        cells = step.new_physical_tokens,
                        outcome = "linear_contract_deferred",
                        "linear physical KV contraction deferred after error"
                    );
                    eprintln!(
                        "{}: linear physical KV contraction error: {err:?}",
                        E::LABEL
                    );
                }
            }
            if self.crossed_any {
                // A crossed container's part and the part under the step keep their cells until
                // the repair. The logical contraction has already been applied, so the pool
                // shrink and the ceiling update of this step are not retried. `bytes` is the
                // figure the stages above reached, as in the contracted receipt. It can hold
                // the coordinator's planned bytes for a part that was not shrunk, so it is not
                // the bytes this step deferred. The backoff delays the next sweep; a sweep that
                // starts while the repair is still refused defers again.
                let backoff = self.moe_restore_cooldown.max(Duration::from_secs(5));
                self.kv_contraction_backoff_until
                    .set(Some(Instant::now() + backoff));
                tracing::warn!(
                    operation = "progressive_kv_contract",
                    family = E::LABEL,
                    resource = "kv_cache",
                    cells = step.new_physical_tokens,
                    bytes = reclaimed_bytes,
                    outcome = "physical_contract_deferred",
                    "progressive KV physical contraction deferred while a container is crossed"
                );
                return;
            }
            self.kv_contraction_backoff_until.set(None);
            let target_pool = step.new_physical_tokens.max(self.base_pool_total);
            if self.pool.total() > target_pool {
                let want = self.pool.total() - target_pool;
                let shrink = want.min(self.pool.free());
                if shrink > 0 {
                    let _ = self.pool.shrink_total(shrink);
                }
            }
            self.ceiling = self
                .ceiling
                .min(step.new_physical_tokens.min(self.max_pool_ceiling));
            self.sync_allocated_cells();
            tracing::info!(
                operation = "progressive_kv_contract",
                family = E::LABEL,
                resource = "kv_cache",
                cells = step.new_physical_tokens,
                bytes = reclaimed_bytes,
                outcome = "contracted",
                "progressive KV physical backing contracted"
            );
        } else {
            self.kv_contraction_backoff_until.set(None);
        }
    }

    /// Contracts private linear/VMM KV parts (inactive warm-idle, idle, live slots and the resident
    /// part) toward `target_tokens`, preserving every materialized row. Each part clamps `target`
    /// above its fed rows. Returns device bytes actually reclaimed. Shared CoW pools and parts
    /// without a private shrink path contribute zero.
    fn contract_linear_parts(&mut self, target_tokens: usize) -> Result<u64> {
        if self.single {
            return Ok(0);
        }
        let mut reclaimed = 0u64;
        for entry in &mut self.warm_idle {
            if entry.crossed {
                continue;
            }
            let target = target_tokens.max(E::part_fed(&entry.part).max(1));
            if E::part_cells(&entry.part) > target {
                reclaimed =
                    reclaimed.saturating_add(self.step.shrink_part(&mut entry.part, target)?);
            }
        }
        let mut seen: Vec<*const SeqSlot<E::Part>> = Vec::new();
        let mut slots: Vec<Rc<SeqSlot<E::Part>>> = Vec::new();
        for weak in self.live_slots.iter().chain(&self.idle_slots) {
            let Some(slot) = weak.upgrade() else {
                continue;
            };
            let ptr = Rc::as_ptr(&slot);
            if seen.contains(&ptr) {
                continue;
            }
            seen.push(ptr);
            if !self.resident.as_ref().is_some_and(|r| Rc::ptr_eq(r, &slot)) {
                slots.push(slot);
            }
        }
        for slot in slots {
            let mut inner = slot.inner.borrow_mut();
            if inner.crossed {
                continue;
            }
            let Some(part) = inner.part.as_mut() else {
                continue;
            };
            let target = target_tokens.max(E::part_fed(part).max(1));
            if E::part_cells(part) > target {
                reclaimed = reclaimed.saturating_add(self.step.shrink_part(part, target)?);
            }
        }
        if self.crossed_any {
            // While a container is crossed, the part under the step is that container's own
            // part, and its lease belongs to a container nothing may release from. It keeps its
            // cells.
            return Ok(reclaimed);
        }
        if self.resident.is_some() {
            let populated = self
                .step
                .resident_fed()
                .unwrap_or_else(|| self.step.context_cells());
            let target = target_tokens.max(populated.max(1));
            if self.step.context_cells() > target {
                reclaimed =
                    reclaimed.saturating_add(self.step.shrink_resident_kv(target, populated)?);
            }
        } else {
            let populated = self.step.resident_fed().unwrap_or(0);
            let target = target_tokens.max(populated.max(1));
            if self.step.context_cells() > target {
                reclaimed =
                    reclaimed.saturating_add(self.step.shrink_resident_kv(target, populated)?);
            }
        }
        Ok(reclaimed)
    }

    fn progressive_kv_contraction_wait(&self, now: Instant) -> Option<Duration> {
        if self.single || self.step.has_evicted_experts() || !self.warm_idle.is_empty() {
            return None;
        }
        let coord = self.step.progressive_kv()?;
        let active = self.pool.total().saturating_sub(self.pool.free());
        if !coord.would_contract(active) {
            return None;
        }
        if let Some(until) = self.kv_contraction_backoff_until.get()
            && now < until
        {
            return Some(until.saturating_duration_since(now));
        }
        Some(Duration::ZERO)
    }

    fn reclaimable_progressive_credits(&self, exclude_credit_id: u64) -> usize {
        if self.single {
            return 0;
        }
        let Some(coord) = self.step.progressive_kv() else {
            return 0;
        };
        let mut seen = Vec::new();
        let mut add_id = |cid: u64| -> usize {
            if cid == exclude_credit_id || seen.contains(&cid) {
                return 0;
            }
            seen.push(cid);
            let (pop, cred) = coord.session_state(cid);
            pop.saturating_add(cred)
        };
        let mut total = 0usize;
        // TODO(park-admission-overpromise): a warm entry counts as reclaimable before the host
        // tier is asked, and the store exposes no remaining-budget query.
        if self.effective_park_mode() == SessionParkMode::Auto
            || PartHost::pressure_demote_armed(&self.step)
        {
            for entry in &self.warm_idle {
                if entry.crossed {
                    continue;
                }
                total = total.saturating_add(add_id(entry.credit_id));
            }
        }
        for weak in &self.idle_slots {
            if let Some(slot) = weak.upgrade() {
                let inner = slot.inner.borrow();
                if inner.idle && !inner.crossed && (inner.part.is_some() || inner.lease.cells() > 0)
                {
                    total = total.saturating_add(add_id(inner.credit_id));
                }
            }
        }
        total
    }

    fn run_progressive_with_reclaim(
        &mut self,
        mut op: impl FnMut(&mut StepProgressiveKvCoordinator) -> Result<Option<KvGrowthStep>>,
    ) -> Result<()> {
        self.sweep_dropped_progressive_credits();
        let mut attempt = 0u32;
        loop {
            attempt += 1;
            let started = Instant::now();
            // Snapshot per attempt: a reclaim between attempts releases credits the previous
            // snapshot would put back.
            let saved_coordinator = self.step.progressive_kv().cloned();
            let growth = match self.step.progressive_kv_mut() {
                Some(coord) => op(coord),
                None => return Ok(()),
            };
            // A growth step can be refused either by the coordinator or by the physical expert
            // owner while it is applied; both leave the coordinator restored, so both can be
            // retried after an idle or warm session gives its KV back.
            let applied = match growth {
                Ok(growth) => {
                    self.apply_progressive_growth_step_rolling_back(growth, saved_coordinator)
                }
                Err(err) => Err(err),
            };
            match applied {
                Ok(()) => {
                    tracing::info!(
                        operation = "progressive_kv_reclaim_loop",
                        family = E::LABEL,
                        resource = "kv_cache",
                        attempt,
                        elapsed_us = started.elapsed().as_micros() as u64,
                        outcome = "applied",
                        "coordinator ask applied"
                    );
                    return Ok(());
                }
                Err(EngError::MemoryPlan(reason)) => {
                    // The loop event names the attempt and whether a reclaim followed the refused
                    // ask; the growth-step event before it names the stage that refused (#252).
                    let reclaim_started = Instant::now();
                    let reclaimed = self.reclaim_one_idle_or_warm_for_pressure()?;
                    tracing::info!(
                        operation = "progressive_kv_reclaim_loop",
                        family = E::LABEL,
                        resource = "kv_cache",
                        attempt,
                        ask_us = started.elapsed().as_micros() as u64,
                        reclaim_us = reclaim_started.elapsed().as_micros() as u64,
                        outcome = if reclaimed { "reclaimed_one" } else { "no_candidate" },
                        reason = %reason,
                        "coordinator ask refused; idle or warm KV reclaimed before the next ask"
                    );
                    if !reclaimed {
                        return Err(EngError::MemoryPlan(reason));
                    }
                }
                Err(err) => return Err(err),
            }
        }
    }

    /// The turn credit sizing reserves for `slot`. A request that keeps `warm_idle` for adoption
    /// reserves only the cells its placeholder holds. Adoption replaces the placeholder with a warm
    /// entry whose lease target already covers those tokens. Adoption or `ensure_sized_if_pending`
    /// checks the lease target against the real total while applying it. A session that already
    /// holds more cells than the request needs keeps the reservation it had.
    fn sizing_turn_credit(
        preserve_warm_for_prefix: bool,
        slot: &Rc<SeqSlot<E::Part>>,
        cells: usize,
    ) -> usize {
        if !preserve_warm_for_prefix {
            return cells;
        }
        slot.inner.borrow().lease.cells().min(cells)
    }

    fn reserve_progressive_turn(
        &mut self,
        credit_id: u64,
        base_populated: usize,
        turn_credit_tokens: usize,
    ) -> Result<()> {
        self.run_progressive_with_reclaim(|coord| {
            coord.reserve_turn(credit_id, base_populated, turn_credit_tokens)
        })
    }

    fn ensure_progressive_lease_target(
        &mut self,
        credit_id: u64,
        target_cells: usize,
        min_cells: usize,
    ) -> Result<()> {
        self.sweep_dropped_progressive_credits();
        let started = Instant::now();
        if min_cells < target_cells {
            if self.try_progressive_lease_target(credit_id, target_cells)? {
                Self::trace_lease_target_ask(target_cells, "granted_at_target", started);
                return Ok(());
            }
            // The coordinator is then asked for `min_cells` and not for `target_cells`. A decode
            // step past the cells the session holds asks again, first for `target_cells` and
            // then for the step's own positions, and the second ask can reclaim an idle or warm
            // session. Every ask writes `progressive_kv_lease_target_ask` with its cells, its
            // outcome and its time, so a repeated ask is visible in the trace (#252).
            let asked = self.run_progressive_with_reclaim(|coord| {
                coord.ensure_lease_target(credit_id, min_cells)
            });
            Self::trace_lease_target_ask(
                min_cells,
                if asked.is_ok() {
                    "granted_at_turn_cells"
                } else {
                    "refused"
                },
                started,
            );
            return asked;
        }
        let asked = self.run_progressive_with_reclaim(|coord| {
            coord.ensure_lease_target(credit_id, target_cells)
        });
        Self::trace_lease_target_ask(
            target_cells,
            if asked.is_ok() { "granted" } else { "refused" },
            started,
        );
        asked
    }

    /// One event per lease-target ask (#252).
    fn trace_lease_target_ask(cells: usize, outcome: &'static str, started: Instant) {
        tracing::info!(
            operation = "progressive_kv_lease_target_ask",
            family = E::LABEL,
            resource = "kv_cache",
            cells,
            outcome,
            elapsed_us = started.elapsed().as_micros() as u64,
            "progressive KV lease target asked"
        );
    }

    /// Asks the coordinator for the lease target `target_cells` of `credit_id` and applies the
    /// growth it grants.
    ///
    /// Returns `true` with the lease at the target. Returns `false` after the coordinator
    /// refuses the target or the growth step answers a memory plan. In both cases the
    /// coordinator is back at its pre-operation snapshot. A step without a coordinator answers
    /// `false`. A memory plan that leaves a container crossed goes to the caller as well, and so
    /// does any other failure.
    fn try_progressive_lease_target(
        &mut self,
        credit_id: u64,
        target_cells: usize,
    ) -> Result<bool> {
        let saved_coordinator = self.step.progressive_kv().cloned();
        let growth = match self.step.progressive_kv_mut() {
            Some(coord) => coord.ensure_lease_target(credit_id, target_cells),
            None => return Ok(false),
        };
        match growth {
            Ok(growth) => {
                match self.apply_progressive_growth_step_rolling_back(growth, saved_coordinator) {
                    Ok(()) => Ok(true),
                    // Any memory-plan refusal of the growth step: the expert owner cannot meet the
                    // budget of the next rung, or a later stage of the same step refuses. A later
                    // stage may already have given idle KV back, which the restored snapshot still
                    // counts as populated; that overstates what the device holds, so it can only
                    // refuse earlier.
                    // The stage that refused is in the `progressive_kv_growth_step` event
                    // (#252).
                    Err(EngError::MemoryPlan(reason)) => {
                        if self.crossed_any {
                            // A memory-plan refusal while a container is crossed can be the
                            // repair's own refusal. The fallback would read it as the
                            // coordinator refusing the target, so the caller sees the refusal.
                            return Err(EngError::MemoryPlan(reason));
                        }
                        tracing::warn!(
                            operation = "progressive_kv_lease_target",
                            family = E::LABEL,
                            resource = "kv_cache",
                            cells = target_cells,
                            outcome = "fallback_to_turn_cells",
                            reason = %reason,
                            "progressive KV lease target refused by the growth step; trying the turn's own cells"
                        );
                        Ok(false)
                    }
                    Err(err) => Err(err),
                }
            }
            Err(_) => {
                if let (Some(prev), Some(coord)) =
                    (saved_coordinator, self.step.progressive_kv_mut())
                {
                    *coord = prev;
                }
                Ok(false)
            }
        }
    }

    fn advance_progressive_populated(&mut self, credit_id: u64, populated: usize) -> Result<()> {
        let saved_coordinator = self.step.progressive_kv().cloned();
        let growth = match self.step.progressive_kv_mut() {
            Some(coord) => coord.advance_populated(credit_id, populated)?,
            None => return Ok(()),
        };
        self.apply_progressive_growth_step_rolling_back(growth, saved_coordinator)
    }

    fn finish_progressive_turn(&mut self, credit_id: u64, populated: usize) -> Result<()> {
        let saved_coordinator = self.step.progressive_kv().cloned();
        let growth = match self.step.progressive_kv_mut() {
            Some(coord) => coord.finish_turn(credit_id, populated)?,
            None => return Ok(()),
        };
        self.apply_progressive_growth_step_rolling_back(growth, saved_coordinator)
    }

    fn release_progressive_credit(&mut self, credit_id: u64) {
        if let Some(coord) = self.step.progressive_kv_mut() {
            coord.release_session(credit_id);
        }
    }

    /// Advertised context capacity (`logical_max_tokens` for active progressive KV,
    /// else `ceiling`).
    pub(crate) fn advertised_cells(&self) -> usize {
        if self.step.progressive_kv().is_some() {
            self.max_pool_ceiling.max(self.ceiling)
        } else {
            self.ceiling
        }
    }

    /// Snapshot of progressive KV arbitration and phase residency telemetry while attached.
    #[cfg(test)]
    pub(crate) fn progressive_kv_snapshot(&self) -> Option<ProgressiveKvSnapshot> {
        self.step
            .progressive_kv()
            .map(StepProgressiveKvCoordinator::snapshot)
    }

    /// Read-only breakeven evaluation for `turn` with phase residency attached.
    #[cfg(test)]
    pub(crate) fn evaluate_phase_turn(&self, turn: WorkloadTurn) -> Option<PhaseDecision> {
        let free_vram = self.free_device_bytes().unwrap_or(u64::MAX);
        self.step
            .progressive_kv()
            .and_then(|c| c.evaluate_turn(turn, free_vram))
    }

    fn ensure_restore_capacity(
        &mut self,
        st: &mut PooledSession<E::Part>,
        target_tokens: usize,
        limit_ceiling: usize,
    ) -> Result<()> {
        if target_tokens == 0 || self.single {
            return Ok(());
        }
        let need = target_tokens
            .saturating_add(1)
            .max(INITIAL_CELLS)
            .min(limit_ceiling);
        let started = Instant::now();
        let credit_id = st.slot.inner.borrow().credit_id;
        let missing_part = !self
            .resident
            .as_ref()
            .is_some_and(|resident| Rc::ptr_eq(resident, &st.slot))
            && st.slot.inner.borrow().part.is_none();
        let held = self.held_cells(st);
        if missing_part {
            if self.step.progressive_kv().is_some() {
                self.ensure_progressive_lease_target(credit_id, need, target_tokens.min(need))?;
            }
            self.resize(st, need)?;
            self.reset(st)?;
        } else if held < need {
            self.make_room(st, need)?;
        }
        // The restore is the host side of a continuation, before its forward pass (#252).
        tracing::info!(
            operation = "pooled_session_restore_capacity",
            family = E::LABEL,
            resource = "kv_cache",
            cells = need,
            held_cells = held,
            missing_part,
            elapsed_us = started.elapsed().as_micros() as u64,
            "pooled session restore capacity ensured"
        );
        Ok(())
    }

    /// Evaluates and commits a turn-boundary residency transition (`DecodeAdaptiveCache` <->
    /// `PrefillWholeLayer`), invalidating captured session CUDA graphs before mode switch.
    pub(crate) fn step_phase_turn(&mut self, turn: WorkloadTurn) -> Result<Option<PhaseDecision>> {
        let free_vram = self.free_device_bytes().unwrap_or(u64::MAX);
        let Some(dec) = self
            .step
            .progressive_kv_mut()
            .and_then(|c| c.step_turn(turn, free_vram))
        else {
            return Ok(None);
        };
        if dec.switched {
            self.invalidate_all_graphs();
            self.step.apply_phase_residency_mode(&dec)?;
        }
        Ok(Some(dec))
    }

    /// Drops recorded CUDA graphs on every inactive part owned by this executor before any
    /// physical expert bank compaction or restoration mutates weight device pointers.
    fn invalidate_all_graphs(&mut self) {
        if let Some(idle) = self.idle.as_mut() {
            E::invalidate_part_graphs(idle);
        }
        for entry in &mut self.warm_idle {
            E::invalidate_part_graphs(&mut entry.part);
        }
        for weak in self.live_slots.iter().chain(&self.idle_slots) {
            if let Some(slot) = weak.upgrade()
                && let Some(part) = slot.inner.borrow_mut().part.as_mut()
            {
                E::invalidate_part_graphs(part);
            }
        }
    }

    fn contract_live_vmm_parts(&mut self, target_tokens: usize) -> Result<u64> {
        // Deactivate any resident session first so its part joins `live_parts` with its exact
        // `fed` watermark and `self.step.state` holds the idle part (`fed == 0`).
        self.deactivate()?;
        let mut unique_slots: Vec<Rc<SeqSlot<E::Part>>> = Vec::new();
        for weak in self.live_slots.iter().chain(&self.idle_slots) {
            if let Some(slot) = weak.upgrade()
                && !unique_slots.iter().any(|s| Rc::ptr_eq(s, &slot))
            {
                unique_slots.push(slot);
            }
        }
        let mut slot_guards: Vec<_> = unique_slots.iter().map(|s| s.inner.borrow_mut()).collect();
        let mut live_parts: Vec<&mut E::Part> =
            Vec::with_capacity(1 + self.warm_idle.len() + slot_guards.len());
        if let Some(idle) = self.idle.as_mut() {
            live_parts.push(idle);
        }
        for entry in &mut self.warm_idle {
            if entry.crossed {
                continue;
            }
            live_parts.push(&mut entry.part);
        }
        for guard in &mut slot_guards {
            if !guard.crossed
                && let Some(part) = guard.part.as_mut()
            {
                live_parts.push(part);
            }
        }
        self.step
            .contract_vmm_backing(target_tokens, &mut live_parts)
    }

    #[cfg(test)]
    fn set_moe_restore_cooldown(&mut self, cooldown: Duration) {
        self.moe_restore_cooldown = cooldown;
    }

    /// Reports whether the hosted [`PartHost`] executes batched multi-row decode windows.
    #[cfg_attr(
        not(all(feature = "native-metal", target_os = "macos", target_arch = "aarch64")),
        allow(
            dead_code,
            reason = "used by Metal pooled startup logs to report effective batched-window status"
        )
    )]
    pub(crate) fn is_batched(&self) -> bool {
        self.step.batched()
    }

    #[cfg(test)]
    pub(crate) fn step_ref(&self) -> &E {
        &self.step
    }

    #[cfg(test)]
    pub(crate) fn step_mut(&mut self) -> &mut E {
        &mut self.step
    }

    #[cfg(all(test, feature = "native-cuda"))]
    pub(crate) fn pool_free_cells(&self) -> usize {
        self.pool.free()
    }

    #[cfg(all(test, feature = "native-cuda"))]
    pub(crate) fn final_pending_logits_for_test(
        &mut self,
        st: &mut PooledSession<E::Part>,
    ) -> Result<Vec<f32>> {
        self.ensure_sized_if_pending(st)?;
        let hist_len = st.core.history().len();
        let last_tok = *st
            .core
            .history()
            .last()
            .ok_or_else(|| EngError::BadRequest("empty session history".into()))?;
        self.make_room(st, hist_len)?;
        self.activate(&st.slot)?;
        TokenStepper::logits(&mut self.step, last_tok)
    }

    #[cfg(test)]
    pub(crate) fn warm_idle_len(&self) -> usize {
        self.warm_idle.len()
    }

    fn active_non_idle_cells(&self) -> usize {
        let live_cells = self.pool.total().saturating_sub(self.pool.free());
        let warm_cells: usize = self
            .warm_idle
            .iter()
            .filter(|e| !e.crossed)
            .map(|e| e.lease.cells().saturating_add(e.recurrent_credit_cells()))
            .sum();
        let idle_cells: usize = self
            .idle_slots
            .iter()
            .filter_map(Weak::upgrade)
            .filter(|slot| {
                let inner = slot.inner.borrow();
                // A crossed container's lease describes the part the step runs, which is active.
                inner.idle && !inner.crossed
            })
            .map(|slot| {
                let inner = slot.inner.borrow();
                inner
                    .lease
                    .cells()
                    .saturating_add(inner.recurrent_credit_cells())
            })
            .sum();
        live_cells
            .saturating_sub(warm_cells)
            .saturating_sub(idle_cells)
    }

    fn moe_restore_calm_now(&self) -> bool {
        if self.single || !self.step.has_evicted_experts() {
            return false;
        }
        let active_cells = self.active_non_idle_cells();
        active_cells.saturating_mul(100) <= self.base_pool_total.saturating_mul(60)
    }

    fn update_moe_calm_clock(&self, now: Instant) {
        if self.moe_restore_calm_now() {
            if self.moe_calm_since.get().is_none() {
                self.moe_calm_since.set(Some(now));
            }
        } else {
            self.moe_calm_since.set(None);
        }
    }

    fn moe_restore_cooldown_remaining(&self, now: Instant) -> Option<Duration> {
        self.update_moe_calm_clock(now);
        let since = self.moe_calm_since.get()?;
        Some(
            self.moe_restore_cooldown
                .saturating_sub(now.saturating_duration_since(since)),
        )
    }

    fn reclaim_idle_kv_for_expert_restore(&mut self) {
        let mut live_idle = Vec::new();
        self.idle_slots.retain(|weak| {
            let Some(slot) = weak.upgrade() else {
                return false;
            };
            let inner = slot.inner.borrow();
            if inner.idle && !inner.crossed && (inner.part.is_some() || inner.lease.cells() > 0) {
                live_idle.push(Rc::clone(&slot));
            }
            true
        });
        for slot in live_idle {
            let _ = self.reclaim_unparked_idle_slot(&slot);
        }
        if self.effective_park_mode() == SessionParkMode::Auto {
            while !self.warm_idle.is_empty() {
                if self
                    .evict_one_warm_idle(0, ParkReason::IdleTurnEnd)
                    .is_err()
                {
                    break;
                }
            }
        }
    }

    fn maybe_restore_experts_on_slack(&mut self) {
        let now = Instant::now();
        self.update_moe_calm_clock(now);
        let Some(since) = self.moe_calm_since.get() else {
            return;
        };
        if now.saturating_duration_since(since) < self.moe_restore_cooldown {
            return;
        }
        // Reclaim parked GPU KV parts into Honeycomb host RAM before measuring slack so finished
        // burst sessions do not strand physical VRAM and block post-burst expert restoration.
        self.reclaim_idle_kv_for_expert_restore();
        let extra_total = self.pool.total().saturating_sub(self.base_pool_total);
        let safe_shrink_cells = extra_total.min(self.pool.free());
        let all_extra_free = safe_shrink_cells == extra_total;
        let shrink_slack_bytes = self
            .step
            .part_bytes_at(safe_shrink_cells)
            .saturating_sub(self.step.part_bytes_at(0));
        let pool_free_bytes = self
            .step
            .part_bytes_at(self.pool.free())
            .saturating_sub(self.step.part_bytes_at(0));
        let staging_bytes = self.step.moe_evict_staging_bytes();
        let ledger_outstanding = self
            .ledger
            .pressure_headroom(self.free_device_bytes(), 0, 1)
            .outstanding_commitment_bytes;
        let mut usable_slack = match self.free_device_bytes() {
            Some(free) => {
                let floor = crate::family::mem::DEVICE.runtime_overhead_floor;
                let base_free_bytes = pool_free_bytes.saturating_sub(shrink_slack_bytes);
                if all_extra_free {
                    // No active session holds any `extra_total` cells, so a full restore can
                    // release `cold_stages` BEFORE migrating layers back to `Full`. Do not clamp
                    // by `shrink_slack_bytes` (which excludes `staging_reserve_bytes` and
                    // granule/VRAM-clamp remainders); `vram_slack` already deducts `floor`,
                    // all unallocated `base_pool_total` cells, live KV planes, and ledger credits.
                    free.saturating_add(staging_bytes)
                        .saturating_sub(floor)
                        .saturating_sub(base_free_bytes)
                        .saturating_sub(ledger_outstanding)
                } else {
                    shrink_slack_bytes.min(
                        free.saturating_sub(floor)
                            .saturating_sub(base_free_bytes)
                            .saturating_sub(ledger_outstanding),
                    )
                }
            }
            None => {
                if all_extra_free {
                    shrink_slack_bytes
                        .saturating_add(staging_bytes)
                        .saturating_sub(ledger_outstanding)
                } else {
                    shrink_slack_bytes.saturating_sub(ledger_outstanding)
                }
            }
        };
        // Restoration may not grow routed experts above the arbitrator's current expert budget.
        // The same budget that contracted experts when KV grew now bounds expansion on slack.
        if let Some(coord) = self.step.progressive_kv() {
            let budget = coord.current_expert_budget_bytes();
            let remaining = budget.saturating_sub(self.step.expert_resident_bytes());
            usable_slack = usable_slack.min(remaining);
        }
        if usable_slack == 0 || !self.step.would_restore_on_slack(usable_slack, false) {
            // Back off by one cooldown interval so `background_pending()` never busy-spins when
            // calm slack is temporarily insufficient or dwell hysteresis still holds.
            self.maybe_contract_progressive_kv();
            self.moe_calm_since.set(Some(Instant::now()));
            return;
        }
        self.invalidate_all_graphs();
        match self.step.restore_experts_on_slack(usable_slack, false) {
            Ok(((shrink_cells, _), partial_err)) => {
                if shrink_cells > 0 {
                    let actual_shrink = shrink_cells
                        .min(self.pool.free())
                        .min(self.pool.total().saturating_sub(self.base_pool_total));
                    if actual_shrink > 0 {
                        let _ = self.pool.shrink_total(actual_shrink);
                        self.ceiling = self.pool.total().min(self.max_pool_ceiling);
                        self.sync_allocated_cells();
                    }
                }
                tracing::info!(
                    operation = "moe_expert_restore",
                    family = E::LABEL,
                    resource = "expert_weights",
                    bytes = usable_slack,
                    cells = shrink_cells,
                    outcome = if partial_err.is_some() {
                        "partial"
                    } else {
                        "restored"
                    },
                    "post-burst expert residency restored on idle slack"
                );
                if let Some(err) = partial_err {
                    eprintln!("{}: expert slack restore partial fault: {err:?}", E::LABEL);
                }
            }
            Err(err) => {
                tracing::warn!(
                    operation = "moe_expert_restore",
                    family = E::LABEL,
                    resource = "expert_weights",
                    bytes = usable_slack,
                    outcome = "failed",
                    "post-burst expert residency restore failed"
                );
                eprintln!("{}: expert slack restore failed: {err:?}", E::LABEL);
            }
        }
        self.maybe_contract_progressive_kv();
        if self.step.has_evicted_experts() {
            self.moe_calm_since.set(Some(Instant::now()));
        } else {
            self.moe_calm_since.set(None);
        }
    }

    /// Puts the idle part under the step, so that the resident session's part is in its slot. A
    /// save staged for the leaving part finishes first, just as during a session taking the step.
    /// The staged copy names the part's lineage, which must still be in the step to finish.
    fn deactivate(&mut self) -> Result<()> {
        self.repair_crossed()?;
        if self.resident.is_none() {
            return Ok(());
        }
        self.step.finish_save()?;
        self.force_deactivate()
    }

    /// The exchange of [`Self::deactivate`], whatever became of a staged save.
    ///
    /// A latched executor refuses the swap. Asked before anything is taken, so the resident
    /// session and the idle part stay where they are and the caller sees the fault.
    fn force_deactivate(&mut self) -> Result<()> {
        self.repair_crossed()?;
        self.step.check_dormant_latch()?;
        let Some(left) = self.resident.take() else {
            return Ok(());
        };
        if self.single {
            // The step's own planes are the session's: nothing to swap back.
            return Ok(());
        }
        let mut idle = self.idle.take().expect("the idle part is present");
        if let Err(err) = self.step.swap_part_checked(&mut idle) {
            // A refused swap exchanges nothing: the resident part and the idle part stay where
            // they were, so the caller sees the fault with both slots filled.
            self.idle = Some(idle);
            self.resident = Some(left);
            return Err(err);
        }
        if Rc::strong_count(&left) == 1 {
            if let Err(err) = self.step.sync_for_reclaim() {
                tracing::warn!(
                    operation = "deactivate_reclaim_fence",
                    family = E::LABEL,
                    outcome = "failed",
                    "sync_for_reclaim failed during force_deactivate"
                );
                eprintln!(
                    "{}: sync_for_reclaim failed during force_deactivate: {err:?}",
                    E::LABEL
                );
            }
            E::invalidate_part_graphs(&mut idle);
        }
        left.inner.borrow_mut().part = Some(idle);
        Ok(())
    }

    /// Sizes the session's planes to `cells`. The old planes go to the card before allocating the
    /// new ones. The new planes start zeroed with no captured graph.
    fn resize(&mut self, session: &mut PooledSession<E::Part>, cells: usize) -> Result<()> {
        self.resize_for_request(session, cells, cells)
    }

    fn resize_for_request(
        &mut self,
        session: &mut PooledSession<E::Part>,
        cells: usize,
        min_cells: usize,
    ) -> Result<()> {
        let res = self.resize_inner(session, cells, min_cells.min(cells));
        self.sync_allocated_cells();
        self.map_alloc_err(res)
    }

    fn acquire_recurrent_credit_for_resize(&mut self, slot: &SeqSlot<E::Part>) -> Result<()> {
        let acquired_rec = loop {
            self.rebalance_recurrent_credits();
            match self.try_acquire_recurrent_credit() {
                Ok(cred) => break cred,
                Err(EngError::MemoryPlan(_)) if self.reclaim_one_idle_or_warm_for_pressure()? => {}
                Err(error) => return Err(error),
            }
        };
        slot.inner.borrow_mut().recurrent_credit = acquired_rec;
        Ok(())
    }

    fn fit_resize_target_and_drop_part(
        &mut self,
        slot: &SeqSlot<E::Part>,
        cells: usize,
        min_cells: usize,
        held_lease: usize,
        needs_recurrent_credit: bool,
    ) -> Result<usize> {
        self.repair_crossed()?;
        while self.pool.free().saturating_add(held_lease) < cells
            && self.reclaim_one_idle_or_warm_for_pressure()?
        {}
        let mut target = cells;
        let avail = self.pool.free().saturating_add(held_lease);
        if avail < target && min_cells < target && avail >= min_cells {
            target = avail;
        }
        let resized = slot
            .inner
            .borrow_mut()
            .lease
            .resize_for(target, self.ceiling);
        if let Err(err) = resized {
            if needs_recurrent_credit {
                slot.inner.borrow_mut().recurrent_credit = None;
                self.rebalance_recurrent_credits();
            }
            return Err(err);
        }
        if slot.inner.borrow().part.is_some() {
            self.step.sync_for_reclaim()?;
            let old_part = slot.inner.borrow_mut().part.take();
            if let Some(mut old_part) = old_part {
                E::invalidate_part_graphs(&mut old_part);
                drop(old_part);
            }
        }
        Ok(target)
    }

    fn clamp_target_to_device_bytes(
        &mut self,
        slot: &SeqSlot<E::Part>,
        mut target: usize,
        min_cells: usize,
    ) -> Result<usize> {
        while self
            .free_device_bytes()
            .is_some_and(|free| free < self.step.part_bytes_at(target))
            && self.reclaim_one_idle_or_warm_for_pressure()?
        {}
        if let Some(free) = self.free_device_bytes()
            && free < self.step.part_bytes_at(target)
            && min_cells < target
            && self.step.part_bytes_at(min_cells) <= free
        {
            let mut lo = min_cells;
            let mut hi = target;
            while lo < hi {
                let mid = lo + (hi - lo).div_ceil(2);
                if self.step.part_bytes_at(mid) <= free {
                    lo = mid;
                } else {
                    hi = mid - 1;
                }
            }
            target = lo;
            slot.inner.borrow_mut().lease.resize(target);
        }
        Ok(target)
    }

    fn allocate_resized_part(
        &mut self,
        slot: &Rc<SeqSlot<E::Part>>,
        mut target: usize,
        min_cells: usize,
    ) -> Result<()> {
        loop {
            match self.step.new_part(target) {
                Ok(part) => {
                    let mut inner = slot.inner.borrow_mut();
                    inner.part_id = next_serial();
                    inner.part = Some(part);
                    inner.valid_prefix = Arc::from([]);
                    return Ok(());
                }
                Err(EngError::MemoryPlan(_)) if self.reclaim_one_idle_or_warm_for_pressure()? => {}
                Err(EngError::MemoryPlan(_)) if target > min_cells => {
                    target = min_cells;
                    slot.inner.borrow_mut().lease.resize(target);
                }
                Err(error) => {
                    // Release both lease and part on failure so a rejected request leaves zero
                    // leaked cells or VRAM on the slot.
                    let credit_id = {
                        let mut inner = slot.inner.borrow_mut();
                        inner.lease.resize(0);
                        inner.recurrent_credit = None;
                        inner.part_id = next_serial();
                        inner.valid_prefix = Arc::from([]);
                        inner.idle = true;
                        inner.credit_id
                    };
                    self.rebalance_recurrent_credits();
                    self.release_progressive_credit(credit_id);
                    self.track_idle_slot(slot);
                    return Err(error);
                }
            }
        }
    }

    fn resize_inner(
        &mut self,
        session: &mut PooledSession<E::Part>,
        cells: usize,
        min_cells: usize,
    ) -> Result<()> {
        let recorded_kv_credit = self.recorded_kv_credit_bytes_for_slot(&session.slot);
        {
            let mut inner = session.slot.inner.borrow_mut();
            inner.idle = false;
            inner.pending_target_cells = None;
        }
        if self.single {
            // The planes are the step's own: only the cells the session is leased follow the
            // request.
            return session
                .slot
                .inner
                .borrow_mut()
                .lease
                .resize_for(cells, self.ceiling);
        }
        let resident = self
            .resident
            .as_ref()
            .is_some_and(|resident| Rc::ptr_eq(resident, &session.slot));
        let held = if resident {
            Some(self.step.context_cells())
        } else {
            session.slot.inner.borrow().part.as_ref().map(E::part_cells)
        };
        let held_bytes = held.map_or(0, |h| self.step.part_bytes_at(h));
        let held_lease = session.slot.inner.borrow().lease.cells();
        let needs_recurrent_credit = !resident
            && self.recurrent_backed_sessions.is_some()
            && session.slot.inner.borrow().part.is_none()
            && session.slot.inner.borrow().recurrent_credit.is_none();
        let extra_rec_cells = if needs_recurrent_credit {
            self.next_recurrent_credit_cells_for_new_slot()
        } else {
            0
        };
        let needed_more = cells
            .saturating_sub(held_lease)
            .saturating_add(extra_rec_cells);
        let needed_bytes = if cells > held_lease || held != Some(cells) {
            self.step.part_bytes_at(cells).saturating_sub(held_bytes)
        } else {
            0
        };
        self.reclaim_idle_for_demand_with_credit(needed_more, needed_bytes, recorded_kv_credit)?;
        self.rebalance_recurrent_credits();
        if session.slot.inner.borrow().lease.cells() == cells && held == Some(cells) {
            return Ok(());
        }
        self.materialize_slot_if_needed(&session.slot, 0)?;
        self.deactivate()?;
        if needs_recurrent_credit {
            self.acquire_recurrent_credit_for_resize(&session.slot)?;
        }
        let target = self.fit_resize_target_and_drop_part(
            &session.slot,
            cells,
            min_cells,
            held_lease,
            needs_recurrent_credit,
        )?;
        let target = self.clamp_target_to_device_bytes(&session.slot, target, min_cells)?;
        self.allocate_resized_part(&session.slot, target, min_cells)
    }

    /// Gives the session room for `positions` positions. The session leases cells from the pool
    /// by half again what it needs. Thus a long decode grows a few times, not at every token.
    /// The session's planes are re-laid in larger ones with the sequence intact. A session the
    /// pool cannot fund is refused alone. It keeps its planes and its cells, and no other
    /// session's cells are touched.
    fn make_room(&mut self, session: &PooledSession<E::Part>, positions: usize) -> Result<()> {
        // A crossed container holds the part that was under the step, and its lease describes
        // the part the step runs. No growth may resize either one before the repair.
        self.repair_crossed()?;
        let res = self.make_room_inner(session, positions);
        self.sync_allocated_cells();
        self.map_alloc_err(res)
    }

    fn make_room_inner(
        &mut self,
        session: &PooledSession<E::Part>,
        positions: usize,
    ) -> Result<()> {
        session.slot.inner.borrow_mut().idle = false;
        let held = self.held_cells(session);
        if positions <= held {
            return Ok(());
        }
        let needed_more = positions.saturating_sub(held);
        let needed_bytes = self.step.part_bytes_at(positions);
        let recorded_kv_credit = self.recorded_kv_credit_bytes_for_slot(&session.slot);
        self.reclaim_idle_for_demand_with_credit(needed_more, needed_bytes, recorded_kv_credit)?;
        if self.step.progressive_kv().is_some() {
            let credit_id = session.slot.inner.borrow().credit_id;
            let prog_target =
                crate::family::cell_pool::grow_target(held, positions, self.max_pool_ceiling);
            self.ensure_progressive_lease_target(credit_id, prog_target, positions)?;
        }
        let who = session.serial;
        let cells = fund_growth(
            &mut session.slot.inner.borrow_mut().lease,
            who,
            held,
            positions,
            self.ceiling,
        )?;
        if self.single {
            // The planes are the step's own and already hold the context: only the lease grew.
            return Ok(());
        }
        // The old planes stay until the copy ends: the card must hold both.
        if let Some(free) = self.step.free_device_bytes()
            && free < self.step.part_bytes_at(cells)
            && (!self.warm_idle.is_empty()
                || self.has_reclaimable_idle_slots()
                || self.step.moe_evict_reclaimable().1 > 0)
            && let Err(err @ EngError::Backend { .. }) = self.reclaim_idle_for_demand_with_credit(
                0,
                self.step.part_bytes_at(cells),
                self.recorded_kv_credit_bytes_for_slot(&session.slot),
            )
        {
            session.slot.inner.borrow_mut().lease.resize(held);
            return Err(err);
        }
        let cells = fit_planes(
            &mut session.slot.inner.borrow_mut().lease,
            who,
            held,
            cells,
            positions,
            self.step.free_device_bytes(),
            |cells| self.step.part_bytes_at(cells),
        )?;
        if let Err(error) = self.deactivate_if_resident(session) {
            session.slot.inner.borrow_mut().lease.resize(held);
            return Err(error);
        }
        let _transient_guard = TransientResizeGuard::begin(
            &self.ledger,
            self.step.kv_backing_summary(),
            self.step.part_bytes_at(cells),
        );
        let began = std::time::Instant::now();
        let grown = {
            let mut inner = session.slot.inner.borrow_mut();
            match inner.part.as_mut() {
                Some(part) => self.step.grow_part(part, cells),
                None => Err(EngError::Backend {
                    operation: "pooled sessions",
                    message: "the session's sequence part is missing".to_owned(),
                }),
            }
        };
        drop(_transient_guard);
        match grown {
            Ok(()) => {
                eprintln!(
                    "{}: session {who} grew from {held} to {cells} cells in {:.1} ms ({} of {} cells free)",
                    E::LABEL,
                    began.elapsed().as_secs_f64() * 1000.0,
                    self.pool.free(),
                    self.pool.total()
                );
                Ok(())
            }
            // The planes are as they were: the lease follows them.
            Err(error) => {
                session.slot.inner.borrow_mut().lease.resize(held);
                Err(match error {
                    EngError::MemoryPlan(detail) => EngError::MemoryPlan(format!(
                        "session {who} cannot grow from {held} to {cells} cells on the card: \
                         {detail}; the request ends here and the others go on"
                    )),
                    other => other,
                })
            }
        }
    }

    /// The cells the session's planes hold now.
    fn held_cells(&self, session: &PooledSession<E::Part>) -> usize {
        if self.single {
            return session.slot.inner.borrow().lease.cells();
        }
        if self
            .resident
            .as_ref()
            .is_some_and(|resident| Rc::ptr_eq(resident, &session.slot))
        {
            self.step.context_cells()
        } else {
            session
                .slot
                .inner
                .borrow()
                .part
                .as_ref()
                .map_or(0, E::part_cells)
        }
    }

    /// Puts the session's part in its slot for a session whose part the step runs now.
    fn deactivate_if_resident(&mut self, session: &PooledSession<E::Part>) -> Result<()> {
        if self
            .resident
            .as_ref()
            .is_some_and(|resident| Rc::ptr_eq(resident, &session.slot))
        {
            self.deactivate()?;
        }
        Ok(())
    }

    /// Device bytes the planes of one more session need at the start.
    fn free_device_bytes(&self) -> Option<u64> {
        self.step.free_device_bytes()
    }

    fn effective_park_mode(&self) -> SessionParkMode {
        if !PartHost::session_parking_armed(&self.step) {
            return SessionParkMode::Off;
        }
        self.park_telemetry
            .policy()
            .mode
            .unwrap_or(SessionParkMode::Eager)
    }

    fn is_vram_short(&self, extra_bytes: u64) -> bool {
        let min_room = self
            .step
            .part_bytes_at(INITIAL_CELLS.min(self.ceiling))
            .saturating_mul(2)
            .saturating_add(extra_bytes);
        self.free_device_bytes().is_some_and(|free| free < min_room)
    }

    fn refresh_pressure_gate(&mut self, extra_cells: usize, extra_bytes: u64) -> bool {
        let allocated = self
            .pool
            .total()
            .saturating_sub(self.pool.free())
            .saturating_add(extra_cells);
        let vram_short = self.is_vram_short(extra_bytes);
        self.pressure_gate
            .update(allocated, self.pool.total(), vram_short)
    }

    fn reclaimable_idle_slots(&self) -> (usize, u64) {
        if self.single {
            return (0, 0);
        }
        let mut cells = 0usize;
        let mut bytes = 0u64;
        for entry in &self.warm_idle {
            if entry.crossed {
                continue;
            }
            let slot_cells = entry.lease.cells();
            cells = cells
                .saturating_add(slot_cells)
                .saturating_add(entry.recurrent_credit_cells());
            bytes = bytes.saturating_add(self.step.part_bytes_at(slot_cells));
        }
        for weak in &self.idle_slots {
            if let Some(slot) = weak.upgrade() {
                let inner = slot.inner.borrow();
                if inner.idle && !inner.crossed && (inner.part.is_some() || inner.lease.cells() > 0)
                {
                    let slot_cells = inner.lease.cells();
                    cells = cells
                        .saturating_add(slot_cells)
                        .saturating_add(inner.recurrent_credit_cells());
                    if inner.part.is_some() {
                        bytes = bytes.saturating_add(self.step.part_bytes_at(slot_cells));
                    }
                }
            }
        }
        (cells, bytes)
    }

    fn idle_slot_cells_excluding(&self, exclude: &Rc<SeqSlot<E::Part>>) -> usize {
        if self.single {
            return 0;
        }
        let mut cells = 0usize;
        for weak in &self.idle_slots {
            if let Some(slot) = weak.upgrade()
                && !Rc::ptr_eq(&slot, exclude)
            {
                let inner = slot.inner.borrow();
                if inner.idle && !inner.crossed {
                    cells = cells
                        .saturating_add(inner.lease.cells())
                        .saturating_add(inner.recurrent_credit_cells());
                }
            }
        }
        cells
    }

    fn has_reclaimable_idle_slots(&self) -> bool {
        if self.single {
            return false;
        }
        self.idle_slots.iter().any(|weak| {
            weak.upgrade().is_some_and(|slot| {
                let inner = slot.inner.borrow();
                inner.idle && !inner.crossed && (inner.part.is_some() || inner.lease.cells() > 0)
            })
        })
    }

    fn track_idle_slot(&mut self, slot: &Rc<SeqSlot<E::Part>>) {
        let mut already = false;
        self.idle_slots.retain(|weak| {
            let Some(live) = weak.upgrade() else {
                return false;
            };
            if Rc::ptr_eq(&live, slot) {
                already = true;
            }
            true
        });
        if !already {
            self.idle_slots.push(Rc::downgrade(slot));
        }
    }

    fn track_live_slot(&mut self, slot: &Rc<SeqSlot<E::Part>>) {
        let mut already = false;
        self.live_slots.retain(|weak| {
            let Some(live) = weak.upgrade() else {
                return false;
            };
            if Rc::ptr_eq(&live, slot) {
                already = true;
            }
            true
        });
        if !already {
            self.live_slots.push(Rc::downgrade(slot));
        }
    }

    /// Collects every active and inactive/dormant CoW handle's physical blocks and asks the host
    /// for a checked shared-slab summary. The pool's owner verifier deduplicates blocks shared
    /// between active CoW and dormant recall. Unknown pins withhold liveness.
    fn owned_kv_backing_summary(
        &self,
    ) -> crate::family::mem::resource_ledger::PooledKvBackingSummary {
        let mut scratch = self.cow_owner_scratch.borrow_mut();
        let (active, dormant, seen) = &mut *scratch;
        active.clear();
        dormant.clear();
        seen.clear();
        self.step
            .for_each_resident_cow_block(&mut |block| active.push(block));
        for entry in &self.warm_idle {
            self.step
                .for_each_part_cow_block(&entry.part, &mut |block| dormant.push(block));
        }
        for weak in self.live_slots.iter().chain(&self.idle_slots) {
            let Some(slot) = weak.upgrade() else {
                continue;
            };
            let ptr = Rc::as_ptr(&slot) as usize;
            if seen.contains(&ptr) {
                continue;
            }
            seen.push(ptr);
            if self.resident.as_ref().is_some_and(|r| Rc::ptr_eq(r, &slot)) {
                continue;
            }
            if let Some(part) = slot.inner.borrow().part.as_ref() {
                self.step
                    .for_each_part_cow_block(part, &mut |block| dormant.push(block));
            }
        }
        if let Some(part) = self.idle.as_ref() {
            self.step
                .for_each_part_cow_block(part, &mut |block| dormant.push(block));
        }
        self.step.owned_kv_backing_summary(active, dormant)
    }

    /// Publishes the pooled engine's complete per-category accounting snapshot from the actual
    /// physical backing and materialized rows of every live, warm-idle and spare part. Only figures
    /// a part host states are carried. A figure no host states stays absent rather than becoming
    /// zero. The backing signature/owner generation deduplicates unchanged snapshots.
    fn publish_pooled_accounting(&self) -> bool {
        use std::hash::{Hash, Hasher};
        if self.single {
            return false;
        }
        let Some(slot) = ExecutorOps::accounting_slot(&self.step) else {
            return false;
        };
        let Some(mut report) = self.pooled_accounting_report() else {
            return false;
        };
        let mut hasher = std::collections::hash_map::DefaultHasher::new();
        report.categories.hash(&mut hasher);
        let mut generation = hasher.finish();
        if generation == u64::MAX {
            generation = 0;
        }
        if !slot.take_dirty() && slot.published_generation() == Some(generation) {
            return false;
        }
        report.allocation_generation = generation;
        if slot.publish_at(generation, report) {
            true
        } else {
            // No worker identity yet: retry at the next boundary instead of dropping the facts.
            slot.mark_dirty();
            false
        }
    }

    /// Assembles the complete multi-session accounting report. Exact per-part category backing
    /// and occupancy are preferred. For a host delegating to a shared pool or unable to state its
    /// categories, the aggregate backing summary populates only provable categories.
    fn pooled_accounting_report(
        &self,
    ) -> Option<crate::family::mem::accounting_report::AccountingReport> {
        use crate::family::mem::accounting_report::{AccountingReport, CategoryAccounting};
        use crate::family::mem::resource_ledger::{
            PhysicalMemoryDomain, PooledKvBackingSummary, ResourceCategory,
        };
        if self.single {
            return None;
        }
        enum Life {
            Live,
            Retained,
            Idle,
        }
        struct Entry {
            backed: Option<(u64, u64, u64)>,
            occupied: Option<(u64, u64)>,
            life: Life,
        }
        let domain = PhysicalMemoryDomain::DiscreteDevice;
        let mut entries: Vec<Entry> = Vec::new();
        let mut exact = true;

        let add_part = |entries: &mut Vec<Entry>,
                        exact: &mut bool,
                        backed: Option<(u64, u64, u64)>,
                        occupied: Option<(u64, u64)>,
                        life: Life| {
            if backed.is_none() {
                *exact = false;
            }
            entries.push(Entry {
                backed,
                occupied,
                life,
            });
        };

        for entry in &self.warm_idle {
            let fed = E::part_fed(&entry.part);
            let backed = self.step.part_category_backed_bytes(&entry.part);
            let occupied =
                backed.and_then(|_| self.step.part_category_occupied_bytes(&entry.part, fed));
            add_part(&mut entries, &mut exact, backed, occupied, Life::Retained);
        }

        let mut seen_ptrs: Vec<*const SeqSlot<E::Part>> = Vec::new();
        for weak in self.live_slots.iter().chain(&self.idle_slots) {
            let Some(slot) = weak.upgrade() else {
                continue;
            };
            let ptr = Rc::as_ptr(&slot);
            if seen_ptrs.contains(&ptr) {
                continue;
            }
            seen_ptrs.push(ptr);
            let is_res = self.resident.as_ref().is_some_and(|r| Rc::ptr_eq(r, &slot));
            if is_res {
                continue;
            }
            let inner = slot.inner.borrow();
            if let Some(part) = inner.part.as_ref() {
                let fed = E::part_fed(part);
                let backed = self.step.part_category_backed_bytes(part);
                let occupied =
                    backed.and_then(|_| self.step.part_category_occupied_bytes(part, fed));
                let life = if inner.idle {
                    Life::Retained
                } else {
                    Life::Live
                };
                add_part(&mut entries, &mut exact, backed, occupied, life);
            }
        }

        if let Some(resident) = self.resident.as_ref() {
            let fed = self
                .step
                .resident_fed()
                .unwrap_or_else(|| resident.inner.borrow().lease.cells());
            let backed = self.step.resident_category_backed_bytes();
            let occupied = backed.and_then(|_| self.step.resident_category_occupied_bytes(fed));
            add_part(&mut entries, &mut exact, backed, occupied, Life::Live);
            if let Some(part) = self.idle.as_ref() {
                let backed = self.step.part_category_backed_bytes(part);
                let occupied = backed.and_then(|_| {
                    self.step
                        .part_category_occupied_bytes(part, E::part_fed(part))
                });
                add_part(&mut entries, &mut exact, backed, occupied, Life::Idle);
            }
        } else {
            // The step itself runs the spare idle part while no session is resident.
            let backed = self.step.resident_category_backed_bytes();
            let occupied = backed.and_then(|_| self.step.resident_category_occupied_bytes(0));
            add_part(&mut entries, &mut exact, backed, occupied, Life::Idle);
        }

        let row = |category,
                   backed_bytes: u64,
                   occupied_bytes: Option<u64>,
                   live_bytes: Option<u64>,
                   retained_bytes: Option<u64>| CategoryAccounting {
            domain,
            category,
            finalized_requirement_bytes: None,
            backed_bytes,
            occupied_bytes,
            live_bytes,
            retained_bytes,
            sidecar_bytes: None,
            outstanding_credit_bytes: None,
        };

        if exact && entries.iter().all(|entry| entry.backed.is_some()) {
            let (mut global, mut sliding, mut recurrent) = (0u64, 0u64, 0u64);
            let occupied_known = entries.iter().all(|entry| entry.occupied.is_some());
            let (mut og, mut os) = (0u64, 0u64);
            let (mut lg, mut ls, mut rg, mut rs) = (0u64, 0u64, 0u64, 0u64);
            for entry in &entries {
                let (g, s, r) = entry.backed.expect("checked above");
                global = global.saturating_add(g);
                sliding = sliding.saturating_add(s);
                recurrent = recurrent.saturating_add(r);
                if occupied_known {
                    let (cg, cs) = entry.occupied.expect("checked above");
                    og = og.saturating_add(cg);
                    os = os.saturating_add(cs);
                    match entry.life {
                        Life::Live => {
                            lg = lg.saturating_add(cg);
                            ls = ls.saturating_add(cs);
                        }
                        Life::Retained => {
                            rg = rg.saturating_add(cg);
                            rs = rs.saturating_add(cs);
                        }
                        Life::Idle => {}
                    }
                }
            }
            let og = og.min(global);
            let os = os.min(sliding);
            let lg = lg.min(og);
            let ls = ls.min(os);
            let rg = rg.min(og);
            let rs = rs.min(os);
            let (occ, live, retained) = if occupied_known {
                (Some((og, os)), Some((lg, ls)), Some((rg, rs)))
            } else {
                (None, None, None)
            };
            let categories = vec![
                row(
                    ResourceCategory::GlobalKv,
                    global,
                    occ.map(|v| v.0),
                    live.map(|v| v.0),
                    retained.map(|v| v.0),
                ),
                row(
                    ResourceCategory::SlidingWindowKv,
                    sliding,
                    occ.map(|v| v.1),
                    live.map(|v| v.1),
                    retained.map(|v| v.1),
                ),
                row(
                    ResourceCategory::RecurrentState,
                    recurrent,
                    None,
                    None,
                    None,
                ),
            ];
            return Some(AccountingReport::from_worker_categories(
                0,
                categories,
                Some(&self.ledger),
            ));
        }

        // Aggregate fallback: state only what the backing summary proves. A category the summary
        // cannot split stays absent so the parent keeps its commitment for it.
        let summary = self.owned_kv_backing_summary();
        let (
            total_parts,
            reclaimable_parts,
            _,
            backed_linear_kv_bytes,
            _,
            active_occupied_tokens,
            warm_idle_kv_bytes,
            _,
        ) = self.collect_pooled_kv_ledger_stats(domain, summary);
        let mut categories = Vec::new();
        let fixed;
        match summary {
            PooledKvBackingSummary::LinearPerPart {
                fixed_bytes_per_part,
                bytes_per_cell,
            } => {
                fixed = fixed_bytes_per_part;
                if bytes_per_cell == 0 {
                    categories.push(row(
                        ResourceCategory::GlobalKv,
                        0,
                        Some(0),
                        Some(0),
                        Some(0),
                    ));
                } else {
                    let backed = backed_linear_kv_bytes;
                    let active = active_occupied_tokens;
                    let warm = warm_idle_kv_bytes.min(backed);
                    let occupied = active
                        .saturating_mul(bytes_per_cell)
                        .saturating_add(warm)
                        .min(backed);
                    let live = active.saturating_mul(bytes_per_cell).min(occupied);
                    let retained = warm.min(occupied);
                    categories.push(row(
                        ResourceCategory::GlobalKv,
                        backed,
                        Some(occupied),
                        Some(live),
                        Some(retained),
                    ));
                }
            }
            PooledKvBackingSummary::PagedCowPool {
                fixed_bytes_per_part,
                bytes_per_block,
                slab_backed_bytes,
                in_use_blocks,
                evictable_blocks,
                owner_live_blocks,
                ..
            } => {
                fixed = fixed_bytes_per_part;
                let occupied = (in_use_blocks as u64)
                    .saturating_mul(bytes_per_block)
                    .min(slab_backed_bytes);
                let reclaimable = (evictable_blocks as u64)
                    .saturating_mul(bytes_per_block)
                    .min(occupied);
                // Publish liveness only from verified active/dormant owner pins; an unaccounted
                // pin leaves live absent rather than guessing that shared blocks are excess.
                let live = owner_live_blocks.map(|blocks| {
                    (blocks as u64)
                        .saturating_mul(bytes_per_block)
                        .min(occupied)
                });
                categories.push(row(
                    ResourceCategory::GlobalKv,
                    slab_backed_bytes,
                    Some(occupied),
                    live,
                    Some(reclaimable),
                ));
            }
        }
        if fixed > 0 {
            let backed = (total_parts as u64).saturating_mul(fixed);
            let reclaimable = (reclaimable_parts as u64).saturating_mul(fixed).min(backed);
            let live = backed.saturating_sub(reclaimable);
            categories.push(row(
                ResourceCategory::RecurrentState,
                backed,
                Some(backed),
                Some(live),
                Some(reclaimable),
            ));
        }
        Some(AccountingReport::from_worker_categories(
            0,
            categories,
            Some(&self.ledger),
        ))
    }

    fn sync_allocated_cells(&self) {
        let total = self.pool.total();
        let allocated = total.saturating_sub(self.pool.free());
        self.park_telemetry.set_allocated_cells(allocated);
        let live_sessions = self
            .live_slots
            .iter()
            .filter(|w| w.strong_count() > 0)
            .count()
            .max(usize::from(self.resident.is_some()))
            .max(1);
        let kv_pressure_ratio = if total > 0 {
            (allocated as f64 / total as f64).clamp(0.0, 1.0)
        } else {
            0.0
        };
        self.step
            .set_moe_runtime_context(live_sessions, kv_pressure_ratio);
        self.update_moe_calm_clock(Instant::now());
        let summary = self.owned_kv_backing_summary();
        if !E::OWNS_PER_PART_LEDGER {
            let dom = self.ledger.canonical_device_domain();
            let (
                total_parts,
                reclaimable_parts,
                logical_parts_ceiling,
                backed_linear_kv_bytes,
                logical_kv_bytes,
                active_occupied_tokens,
                warm_idle_kv_bytes,
                pending_credit_cells,
            ) = self.collect_pooled_kv_ledger_stats(dom, summary);
            if let Some(mut vmm_input) = self.step.vmm_kv_telemetry_input(
                total_parts,
                reclaimable_parts,
                logical_parts_ceiling,
            ) {
                if vmm_input.owner.is_none() {
                    vmm_input.owner = self.step.ledger_owner_id();
                }
                if let crate::family::mem::resource_ledger::PooledKvBackingSummary::PagedCowPool {
                    bytes_per_block,
                    slab_backed_bytes,
                    in_use_blocks,
                    owner_live_blocks,
                    ..
                } = summary
                {
                    let occupied = (in_use_blocks as u64)
                        .saturating_mul(bytes_per_block)
                        .min(slab_backed_bytes);
                    vmm_input.live_bytes = owner_live_blocks.map(|blocks| {
                        (blocks as u64)
                            .saturating_mul(bytes_per_block)
                            .min(occupied)
                    });
                }
                self.ledger.record_pooled_kv_vmm_telemetry(vmm_input);
            } else {
                let owner = self.step.ledger_owner_id();
                let pooled_input = crate::family::mem::resource_ledger::PooledKvLedgerInput {
                    domain: dom,
                    pool: &self.pool,
                    summary,
                    total_parts,
                    reclaimable_parts,
                    logical_parts_ceiling,
                    backed_linear_kv_bytes,
                    logical_kv_bytes,
                    active_occupied_tokens,
                    warm_idle_kv_bytes,
                    pending_credit_cells,
                    logical_ceiling_cells: self.max_pool_ceiling,
                    transient_resize_bytes: 0,
                };
                if let Some(coord) = self.step.progressive_kv() {
                    coord.record_resource_ledger(
                        &self.ledger,
                        owner,
                        pooled_input,
                        self.step
                            .expert_residency_ledger_input()
                            .map(|input| (self.step.expert_residency_ledger_owner(), input)),
                    );
                } else {
                    self.ledger.record_pooled_kv_for_owner(owner, pooled_input);
                }
            }
        }
        use std::hash::{Hash, Hasher};
        let mut hasher = std::collections::hash_map::DefaultHasher::new();
        summary.hash(&mut hasher);
        self.max_pool_ceiling.hash(&mut hasher);
        if let crate::family::mem::resource_ledger::PooledKvBackingSummary::LinearPerPart {
            ..
        } = summary
        {
            // Linear hosts report a constant stride; part capacity changes are the backing
            // change. A shared CoW summary already carries its slab backing counters.
            let mut cells = 0u64;
            for entry in &self.warm_idle {
                cells = cells.saturating_add(E::part_cells(&entry.part) as u64);
            }
            let mut seen: Vec<*const SeqSlot<E::Part>> = Vec::new();
            for weak in self.live_slots.iter().chain(&self.idle_slots) {
                let Some(slot) = weak.upgrade() else {
                    continue;
                };
                let ptr = Rc::as_ptr(&slot);
                if seen.contains(&ptr) {
                    continue;
                }
                seen.push(ptr);
                let is_res = self.resident.as_ref().is_some_and(|r| Rc::ptr_eq(r, &slot));
                if is_res {
                    cells = cells.saturating_add(self.step.context_cells() as u64);
                } else if let Some(part) = slot.inner.borrow().part.as_ref() {
                    cells = cells.saturating_add(E::part_cells(part) as u64);
                }
            }
            if let Some(part) = self.idle.as_ref() {
                cells = cells.saturating_add(E::part_cells(part) as u64);
            } else if self.resident.is_none() {
                cells = cells.saturating_add(self.step.context_cells() as u64);
            }
            cells.hash(&mut hasher);
        }
        let signature = hasher.finish();
        if self.accounting_backing_signature.get() != Some(signature) {
            self.accounting_backing_signature.set(Some(signature));
            self.publish_pooled_accounting();
        }
    }

    #[allow(clippy::type_complexity)]
    fn collect_pooled_kv_ledger_stats(
        &self,
        dom: crate::family::mem::resource_ledger::PhysicalMemoryDomain,
        summary: crate::family::mem::resource_ledger::PooledKvBackingSummary,
    ) -> (usize, usize, usize, u64, u64, u64, u64, usize) {
        use crate::family::mem::resource_ledger::{PooledKvBackingSummary, ResourceCategory};
        let (fixed, bpc) = match summary {
            PooledKvBackingSummary::LinearPerPart {
                fixed_bytes_per_part,
                bytes_per_cell,
            } => (fixed_bytes_per_part, bytes_per_cell),
            PooledKvBackingSummary::PagedCowPool {
                fixed_bytes_per_part,
                ..
            } => (fixed_bytes_per_part, 0),
        };
        if self.single {
            let backed = if bpc == 0 {
                0
            } else {
                let swa = self
                    .ledger
                    .snapshot()
                    .category(dom, ResourceCategory::SlidingWindowKv)
                    .backed_bytes;
                self.step
                    .part_bytes_at(self.step.context_cells())
                    .saturating_sub(fixed)
                    .saturating_sub(swa)
            };
            let logical = (self.max_pool_ceiling as u64).saturating_mul(bpc);
            let occ = self.step.resident_fed().map_or_else(
                || {
                    self.resident
                        .as_ref()
                        .map_or(0, |r| r.inner.borrow().lease.cells()) as u64
                },
                |f| f as u64,
            );
            return (1, 0, 1, backed, logical, occ, 0, 0);
        }
        let kv_for_part = |part_cells: usize| -> u64 {
            if bpc == 0 {
                0
            } else {
                self.step.part_bytes_at(part_cells).saturating_sub(fixed)
            }
        };
        let idle_cells = if self.resident.is_some() {
            self.idle.as_ref().map_or(0, E::part_cells)
        } else {
            self.step.context_cells()
        };
        let has_untracked_step = self.resident.is_none() || self.idle.is_some();
        let mut total_parts = usize::from(has_untracked_step);
        let mut reclaimable_parts = 0usize;
        let mut backed_kv = if has_untracked_step {
            kv_for_part(idle_cells)
        } else {
            0
        };
        let mut warm_idle_kv = 0u64;
        let mut active_occ = 0u64;
        let mut backed_active_slack = 0usize;
        let mut pending_credits = 0usize;

        for entry in &self.warm_idle {
            total_parts += 1;
            let kv = kv_for_part(E::part_cells(&entry.part));
            backed_kv = backed_kv.saturating_add(kv);
            // A crossed entry's part is the part that was under the step. No selector offers it,
            // so it is neither reclaimable nor warm-idle until the repair runs.
            if !entry.crossed {
                reclaimable_parts += 1;
                warm_idle_kv = warm_idle_kv.saturating_add(kv);
            }
        }

        let mut seen_ptrs: Vec<*const SeqSlot<E::Part>> = Vec::new();
        for weak in self.live_slots.iter().chain(&self.idle_slots) {
            let Some(slot) = weak.upgrade() else {
                continue;
            };
            let ptr = Rc::as_ptr(&slot);
            if seen_ptrs.contains(&ptr) {
                continue;
            }
            seen_ptrs.push(ptr);
            let is_res = self.resident.as_ref().is_some_and(|r| Rc::ptr_eq(r, &slot));
            let inner = slot.inner.borrow();
            let (part_cells, part_fed) = if is_res {
                (
                    self.step.context_cells(),
                    self.step
                        .resident_fed()
                        .unwrap_or_else(|| inner.lease.cells()),
                )
            } else if let Some(part) = inner.part.as_ref() {
                (E::part_cells(part), E::part_fed(part))
            } else {
                (0, 0)
            };
            if is_res || inner.part.is_some() {
                total_parts += 1;
                let kv = kv_for_part(part_cells);
                backed_kv = backed_kv.saturating_add(kv);
                if inner.crossed {
                    // A crossed slot holds the part that was under the step, and its lease
                    // describes the part the step runs. The held part is neither reclaimable
                    // nor active until the repair runs. The lease's unbacked cells are booked
                    // against the part under the step, so no committed cell goes unreported.
                    let pending_target = inner
                        .pending_target_cells
                        .unwrap_or(inner.lease.cells())
                        .max(inner.lease.cells());
                    pending_credits = pending_credits
                        .saturating_add(pending_target.saturating_sub(self.step.context_cells()));
                    continue;
                }
                if !is_res && inner.idle {
                    reclaimable_parts += 1;
                    warm_idle_kv = warm_idle_kv.saturating_add(kv);
                } else {
                    active_occ = active_occ.saturating_add(part_fed as u64);
                    backed_active_slack =
                        backed_active_slack.saturating_add(part_cells.saturating_sub(part_fed));
                }
                let pending_target = inner
                    .pending_target_cells
                    .unwrap_or(inner.lease.cells())
                    .max(inner.lease.cells());
                pending_credits =
                    pending_credits.saturating_add(pending_target.saturating_sub(part_cells));
            } else {
                pending_credits = pending_credits
                    .saturating_add(inner.pending_target_cells.unwrap_or(inner.lease.cells()));
            }
        }
        if let Some(coord) = self.step.progressive_kv() {
            pending_credits = pending_credits.saturating_add(
                coord
                    .committed_turn_credits()
                    .saturating_sub(backed_active_slack),
            );
        }
        let logical_kv = (self.max_pool_ceiling as u64).saturating_mul(bpc);
        (
            total_parts,
            reclaimable_parts,
            self.max_seqs.saturating_add(1),
            backed_kv,
            logical_kv,
            active_occ,
            warm_idle_kv,
            pending_credits,
        )
    }

    fn map_alloc_err<T>(&self, result: Result<T>) -> Result<T> {
        if let Err(EngError::MemoryPlan(_)) = &result {
            self.park_telemetry.record_alloc_deferral();
        }
        result
    }

    /// Exports any deferred VRAM-backed KV blocks owned by the currently resident `part_id` into
    /// `SessionParkStore` before the part is reset, rewound below `min_unpreserved_block`, or
    /// reclaimed.
    fn materialize_resident_part(
        &mut self,
        part_id: u64,
        valid_prefix: &[u32],
        min_unpreserved_block: usize,
    ) -> Result<()> {
        if !PartHost::semantic_anchors_armed(&self.step) {
            return Ok(());
        }
        let Some(max_blocks) = self.park_telemetry.max_vram_owned_blocks(part_id) else {
            return Ok(());
        };
        if min_unpreserved_block >= max_blocks || max_blocks == 0 {
            return Ok(());
        }
        let needed_tokens = max_blocks * BLOCK_TOKENS;
        if valid_prefix.len() < needed_tokens {
            return Ok(());
        }
        let fed = TokenStepper::fed(&self.step);
        if fed < needed_tokens {
            return Ok(());
        }
        let mut padded: Vec<u32>;
        let key_slice: &[u32] = if valid_prefix.len() > fed {
            &valid_prefix[..fed + 1]
        } else {
            padded = Vec::with_capacity(fed + 1);
            padded.extend_from_slice(valid_prefix);
            padded.resize(fed + 1, 0);
            &padded
        };
        self.park_telemetry
            .set_save_hint(SaveHint::MaterializeBlocksOnly {
                slot_id: part_id,
                max_blocks,
            });
        let res = PartHost::save_semantic_anchor(
            &mut self.step,
            &DecodeSession::default(),
            key_slice,
            AnchorKind::TurnPreThink,
            &AtomicBool::new(false),
        );
        let _ = self.park_telemetry.take_save_hint();
        res.map(|_| ())
    }

    fn materialize_slot_if_needed(
        &mut self,
        slot: &Rc<SeqSlot<E::Part>>,
        min_unpreserved_block: usize,
    ) -> Result<()> {
        if self.single || !PartHost::semantic_anchors_armed(&self.step) {
            return Ok(());
        }
        let is_res = self
            .resident
            .as_ref()
            .is_some_and(|resident| Rc::ptr_eq(resident, slot));
        let (part_id, valid_prefix, has_part) = {
            let inner = slot.inner.borrow();
            (
                inner.part_id,
                Arc::clone(&inner.valid_prefix),
                is_res || inner.part.is_some(),
            )
        };
        if !has_part
            || self
                .park_telemetry
                .max_vram_owned_blocks(part_id)
                .is_none_or(|m| min_unpreserved_block >= m)
        {
            return Ok(());
        }
        self.activate(slot)?;
        self.materialize_resident_part(part_id, &valid_prefix, min_unpreserved_block)
    }

    fn materialize_warm_entry_in_place(&mut self, warm_idx: usize) -> Result<()> {
        self.repair_crossed()?;
        if warm_idx >= self.warm_idle.len() {
            return Ok(());
        }
        let (part_id, valid_prefix) = (
            self.warm_idle[warm_idx].part_id,
            Arc::clone(&self.warm_idle[warm_idx].valid_prefix),
        );
        if self.park_telemetry.max_vram_owned_blocks(part_id).is_none() {
            return Ok(());
        }
        self.deactivate()?;
        self.step.check_dormant_latch()?;
        Self::abort_h2d_before_crossing(
            &mut self.step,
            part_id,
            &mut self.warm_idle[warm_idx].part,
        );
        self.step
            .swap_part_checked(&mut self.warm_idle[warm_idx].part)?;
        let res = self.materialize_resident_part(part_id, &valid_prefix, 0);
        let back = self
            .step
            .swap_part_checked(&mut self.warm_idle[warm_idx].part);
        match back {
            Ok(()) => res,
            Err(err) => {
                // The executor refused to put the part that was under the step back, and a
                // refusal exchanges nothing: the step keeps the entry's part and the entry keeps
                // the part that was under the step. Nothing may be released while that is so.
                // The entry's lease belongs to the part the step runs, so dropping it would
                // return cells the step still uses, and the entry's part cannot become
                // `self.idle`, which is `Some` only while a session's part runs in the step.
                // The refusal came from a failed settle, so queued device work is the expected
                // case: the fence the evicting path takes runs first, and a failed fence keeps
                // the entry exactly as it is and reports its own fault. The entry is marked
                // crossed and keeps the part that was under the step. The next operation that
                // would swap a part calls `repair_crossed` first and returns the refusal
                // while that fails.
                self.warm_idle[warm_idx].crossed = true;
                self.crossed_any = true;
                let fence = self.step.sync_for_reclaim();
                self.sync_allocated_cells();
                fence.and(res).and(Err(err))
            }
        }
    }

    fn materialize_owner_anywhere(&mut self, owner_part_id: u64) -> Result<()> {
        if let Some(widx) = self
            .warm_idle
            .iter()
            .position(|e| !e.crossed && e.part_id == owner_part_id)
        {
            return self.materialize_warm_entry_in_place(widx);
        }
        if let Some(res) = self.resident.clone() {
            let matches = res.inner.borrow().part_id == owner_part_id;
            if matches {
                return self.materialize_slot_if_needed(&res, 0);
            }
        }
        let mut found = None;
        self.live_slots.retain(|weak| {
            let Some(slot) = weak.upgrade() else {
                return false;
            };
            if found.is_none() && slot.inner.borrow().part_id == owner_part_id {
                found = Some(Rc::clone(&slot));
            }
            true
        });
        if let Some(slot) = found {
            return self.materialize_slot_if_needed(&slot, 0);
        }
        Ok(())
    }

    /// Evaluates [`VramBoundaryArbitrator`] in pure shadow mode with both warm-idle KV reclamation
    /// and physical MoE expert eviction available. Logs counters via [`SessionParkTelemetry`]
    /// without changing live reclamation behavior.
    fn record_arbitrage_shadow_for_warm_idle(&self, idx: usize) {
        const SHADOW_COLD_EXPERT_MISS_RATE_HZ: f64 = 0.5;
        let (_, expert_reclaim_bytes) = self.step.moe_evict_reclaimable();
        if expert_reclaim_bytes == 0 {
            return;
        }
        let Some(entry) = self.warm_idle.get(idx) else {
            return;
        };
        let victim_bytes = self
            .step
            .part_bytes_at(entry.lease.cells())
            .saturating_sub(self.step.part_bytes_at(0));
        if victim_bytes == 0 {
            return;
        }
        let arb = VramBoundaryArbitrator::default();
        let kv_cost = arb.marginal_kv_cost_ms_per_s_per_byte(
            KvBlockClass::IdlePaused,
            victim_bytes,
            0.0,
            0.0,
        );
        let expert_cost = arb.marginal_expert_cost_ms_per_s_per_byte(
            SHADOW_COLD_EXPERT_MISS_RATE_HZ,
            expert_reclaim_bytes,
            !self.step.has_evicted_experts(),
        );
        let decision = if !kv_cost.is_finite() || !expert_cost.is_finite() {
            ArbitrageShadowDecision::Tie
        } else {
            let max_c = kv_cost.max(expert_cost).max(1e-18);
            if (kv_cost - expert_cost).abs() <= 0.01 * max_c {
                ArbitrageShadowDecision::Tie
            } else if kv_cost < expert_cost {
                ArbitrageShadowDecision::ParkKv
            } else {
                ArbitrageShadowDecision::EvictExpert
            }
        };
        self.park_telemetry.record_arbitrage_shadow(decision);
    }

    /// Whether the pooled step has any host tier armed: session parking, semantic anchors or
    /// pressure demotion.
    fn host_tier_armed(&self) -> bool {
        PartHost::session_parking_armed(&self.step)
            || PartHost::semantic_anchors_armed(&self.step)
            || PartHost::pressure_demote_armed(&self.step)
    }

    /// Whether admission pressure must save an anchor of an idle slot's KV into the host tier
    /// before it drops the device copy. This holds with the switch on, session parking off and
    /// semantic anchors off.
    fn pressure_demotes_idle_slots(&self) -> bool {
        PartHost::pressure_demote_armed(&self.step)
            && !PartHost::session_parking_armed(&self.step)
            && !PartHost::semantic_anchors_armed(&self.step)
    }

    // TODO(pressure-helper-preconditions): indexes `warm_idle[idx]` without a bounds check.
    // Every caller guards with `idx < self.warm_idle.len()`.
    /// Whether the warm entry at `idx` is inside its refusal cooldown. Admission pressure
    /// leaves the entry alone while it is.
    fn warm_entry_is_cooling(&self, idx: usize) -> bool {
        PartHost::pressure_demote_armed(&self.step)
            && pressure_refusal_cooling(
                self.warm_idle[idx].pressure_refused_at,
                self.pressure_refusal_cooldown,
            )
    }

    /// Evicts the warm entry at `idx` for admission pressure. With the switch on, pressure
    /// skips an entry inside its refusal cooldown, and an entry whose KV the host tier holds
    /// back. Returns `true` after an eviction.
    fn evict_warm_entry_for_pressure(&mut self, idx: usize) -> Result<bool> {
        if self.warm_entry_is_cooling(idx) {
            return Ok(false);
        }
        self.evict_one_warm_idle(idx, ParkReason::MemoryPressure)
    }

    fn evict_one_warm_idle(&mut self, idx: usize, reason: ParkReason) -> Result<bool> {
        self.repair_crossed()?;
        if idx >= self.warm_idle.len() {
            return Ok(false);
        }
        self.deactivate()?;
        // Asked before the entry leaves `warm_idle`, so a refusal keeps it and its part in place.
        self.step.check_dormant_latch()?;
        let mut entry = self.warm_idle.remove(idx);
        Self::abort_h2d_before_crossing(&mut self.step, entry.part_id, &mut entry.part);
        if let Err(err) = self.step.swap_part_checked(&mut entry.part) {
            // A refused swap exchanges nothing, so the entry goes back where it was.
            self.warm_idle.insert(idx, entry);
            return Err(err);
        }
        // `true` when the host tier holds this entry's prefix. A history shorter than two
        // tokens, and one whose length differs from the part's fed positions, describe no
        // anchor the host tier can write: the entry is dropped as before, without one.
        let save_res = (|| -> Result<bool> {
            if self.host_tier_armed() {
                let post_res = if let Some(hist) = &entry.exact_history
                    && hist.len() >= 2
                {
                    self.park_telemetry.set_save_hint(SaveHint::Full);
                    let r = PartHost::save_semantic_anchor(
                        &mut self.step,
                        &DecodeSession::default(),
                        hist,
                        AnchorKind::PostDecode,
                        &AtomicBool::new(false),
                    );
                    let _ = self.park_telemetry.take_save_hint();
                    r
                } else {
                    Ok(true)
                };
                if let Err(err @ EngError::Backend { .. }) = post_res {
                    return Err(err);
                }
                let mat_res = if PartHost::semantic_anchors_armed(&self.step) {
                    self.materialize_resident_part(entry.part_id, &entry.valid_prefix, 0)
                } else {
                    Ok(())
                };
                if let Err(err @ EngError::Backend { .. }) = mat_res {
                    return Err(err);
                }
                let anchor_saved = post_res?;
                mat_res?;
                Ok(anchor_saved)
            } else {
                // No host tier is armed, so no anchor exists for this entry. The gate below
                // cannot see this value: the switch is off in exactly this branch.
                Ok(false)
            }
        })();
        if let Err(err) = self.step.swap_part_checked(&mut entry.part) {
            // The executor refused to put the part that was under the step back, and a refusal
            // exchanges nothing: the step keeps the entry's part and the entry keeps the part
            // that was under the step. Nothing may be released while that is so. The entry's
            // lease belongs to the part the step runs, so dropping it would overstate the free
            // cells, and the entry's part cannot become `self.idle`, which is `Some` only while
            // a session's part runs in the step. The refusal came from a failed settle, so
            // queued device work is the expected case: the fence the success path takes runs
            // first, and a failed fence keeps the entry and reports its own fault. The entry is
            // marked crossed and goes back with the part that was under the step. The next
            // operation that would swap a part calls `repair_crossed` first and returns the
            // refusal while that fails.
            entry.crossed = true;
            self.crossed_any = true;
            let fence = self.step.sync_for_reclaim();
            let insert_at = idx.min(self.warm_idle.len());
            self.warm_idle.insert(insert_at, entry);
            self.sync_allocated_cells();
            return fence.and(Err(err));
        }
        // Pressure demotion never destroys KV to admit a request: with the switch armed and the
        // host tier writing no anchor for this entry, keep the entry on the device and report
        // that nothing was reclaimed. With the switch off, and outside admission pressure, a
        // failed save drops the entry after the best-effort save, as before.
        // TODO(park-refusal-bound): the refusal repeats for as long as the host tier writes no
        // anchor, at most once per cooldown for one entry; `=0` is the operator escape until the
        // switch is qualified.
        let refuse_unsaved = reason == ParkReason::MemoryPressure
            && PartHost::pressure_demote_armed(&self.step)
            && !matches!(save_res, Ok(true));
        if refuse_unsaved {
            match &save_res {
                Err(err @ EngError::Backend { .. }) => {
                    note_pressure_refusal(E::LABEL, PressureRefusal::DeviceFault, Some(err))
                }
                Err(err) => {
                    note_pressure_refusal(E::LABEL, PressureRefusal::HostTierError, Some(err))
                }
                Ok(_) => note_pressure_refusal(E::LABEL, PressureRefusal::NoAnchor, None),
            }
            entry.pressure_refused_at = Some(Instant::now());
            let insert_at = idx.min(self.warm_idle.len());
            self.warm_idle.insert(insert_at, entry);
            self.sync_allocated_cells();
            // A device fault stays an error: the entry is kept and the caller sees the fault.
            return match save_res {
                Err(err @ EngError::Backend { .. }) => Err(err),
                _ => Ok(false),
            };
        }
        let began = Instant::now();
        if let Err(err) = self.step.sync_for_reclaim() {
            // Fail closed on fence failure: retain physical ownership and logical credit in
            // `warm_idle` so neither device memory nor credits are released while GPU work may
            // still reference `entry.part`.
            let insert_at = idx.min(self.warm_idle.len());
            self.warm_idle.insert(insert_at, entry);
            self.sync_allocated_cells();
            return Err(err);
        }
        let cells = entry.lease.cells();
        let vram_freed = self.step.part_bytes_at(cells);
        E::invalidate_part_graphs(&mut entry.part);
        drop(entry.part);
        drop(entry.lease);
        drop(entry.recurrent_credit);
        self.rebalance_recurrent_credits();
        self.release_progressive_credit(entry.credit_id);
        let ns = u64::try_from(began.elapsed().as_nanos()).unwrap_or(u64::MAX);
        self.park_telemetry.record_park(reason, vram_freed, cells);
        self.park_telemetry.record_reclaim_duration(ns);
        self.sync_allocated_cells();
        if let Err(err @ EngError::Backend { .. }) = save_res {
            return Err(err);
        }
        Ok(true)
    }

    // TODO(park-armed-idle-slot): with session parking armed this drops an idle slot's device
    // KV without an anchor. The pressure rule covers the demotion-only configuration.
    fn reclaim_slot_resources(
        &mut self,
        slot: &Rc<SeqSlot<E::Part>>,
        reason: ParkReason,
    ) -> Result<bool> {
        self.repair_crossed()?;
        if self.single || !PartHost::session_parking_armed(&self.step) {
            return Ok(false);
        }
        if let Err(err @ EngError::Backend { .. }) = self.materialize_slot_if_needed(slot, 0) {
            return Err(err);
        }
        let began = std::time::Instant::now();
        if self
            .resident
            .as_ref()
            .is_some_and(|resident| Rc::ptr_eq(resident, slot))
        {
            self.deactivate()?;
        }
        let (has_part, cells) = {
            let inner = slot.inner.borrow();
            (inner.part.is_some(), inner.lease.cells())
        };
        if !has_part && cells == 0 {
            slot.inner.borrow_mut().idle = true;
            self.track_idle_slot(slot);
            return Ok(false);
        }
        self.step.sync_for_reclaim()?;
        let (credit_id, mut dropped_part, dropped_rec) = {
            let mut inner = slot.inner.borrow_mut();
            inner.lease.resize(0);
            inner.idle = true;
            inner.pending_target_cells = None;
            inner.valid_prefix = Arc::from([]);
            (
                inner.credit_id,
                inner.part.take(),
                inner.recurrent_credit.take(),
            )
        };
        let vram_freed = if let Some(part) = dropped_part.as_mut() {
            E::invalidate_part_graphs(part);
            self.step.part_bytes_at(cells)
        } else {
            0
        };
        drop(dropped_part);
        drop(dropped_rec);
        self.rebalance_recurrent_credits();
        self.release_progressive_credit(credit_id);
        let ns = u64::try_from(began.elapsed().as_nanos()).unwrap_or(u64::MAX);
        self.park_telemetry.record_park(reason, vram_freed, cells);
        self.park_telemetry.record_reclaim_duration(ns);
        self.sync_allocated_cells();
        self.track_idle_slot(slot);
        Ok(true)
    }

    fn reclaim_unparked_idle_slot(&mut self, slot: &Rc<SeqSlot<E::Part>>) -> Result<bool> {
        self.repair_crossed()?;
        if self.single {
            return Ok(false);
        }
        if PartHost::session_parking_armed(&self.step) {
            return self.reclaim_slot_resources(slot, ParkReason::MemoryPressure);
        }
        if let Err(err @ EngError::Backend { .. }) = self.materialize_slot_if_needed(slot, 0) {
            return Err(err);
        }
        if self
            .resident
            .as_ref()
            .is_some_and(|resident| Rc::ptr_eq(resident, slot))
        {
            self.deactivate()?;
        }
        let (has_part, cells) = {
            let inner = slot.inner.borrow();
            (inner.part.is_some(), inner.lease.cells())
        };
        if !has_part && cells == 0 {
            slot.inner.borrow_mut().idle = true;
            self.track_idle_slot(slot);
            return Ok(false);
        }
        self.step.sync_for_reclaim()?;
        let (credit_id, mut dropped_part, dropped_rec) = {
            let mut inner = slot.inner.borrow_mut();
            inner.lease.resize(0);
            inner.idle = true;
            inner.pending_target_cells = None;
            inner.valid_prefix = Arc::from([]);
            (
                inner.credit_id,
                inner.part.take(),
                inner.recurrent_credit.take(),
            )
        };
        if let Some(part) = dropped_part.as_mut() {
            E::invalidate_part_graphs(part);
        }
        drop(dropped_part);
        drop(dropped_rec);
        self.rebalance_recurrent_credits();
        self.release_progressive_credit(credit_id);
        self.sync_allocated_cells();
        self.track_idle_slot(slot);
        Ok(true)
    }

    fn reclaim_one_idle_or_warm_for_pressure(&mut self) -> Result<bool> {
        if self.single {
            return Ok(false);
        }
        let mut candidates = Vec::new();
        self.idle_slots.retain(|weak| {
            let Some(slot) = weak.upgrade() else {
                return false;
            };
            let inner = slot.inner.borrow();
            if inner.idle && !inner.crossed && (inner.part.is_some() || inner.lease.cells() > 0) {
                candidates.push(Rc::clone(&slot));
            }
            true
        });
        for slot in candidates {
            if self.pressure_demotes_idle_slots() {
                // The host tier held back this slot's KV. Never destroy it to admit a request:
                // try the next idle slot and then the warm entries, and report that nothing was
                // reclaimed after every candidate refused.
                if !self.demote_idle_slot_for_pressure(&slot)? {
                    continue;
                }
                return Ok(true);
            }
            return self.reclaim_unparked_idle_slot(&slot);
        }
        if (self.effective_park_mode() == SessionParkMode::Auto
            || PartHost::pressure_demote_armed(&self.step))
            && !self.warm_idle.is_empty()
        {
            // The oldest warm entry first, then the next. An entry the pressure rule refuses
            // without a fault stays in place and returns `false`, so the next index is a
            // different entry. A refused swap, a refused swap-back and a failed fence each keep
            // the entry and return the fault, which stops the loop, and so does the pressure
            // rule's `Backend` fault arm, which keeps the entry and reports the device fault.
            // With the switch off the first entry is evicted, as before.
            let mut idx = 0;
            while idx < self.warm_idle.len() {
                if self.evict_warm_entry_for_pressure(idx)? {
                    return Ok(true);
                }
                idx += 1;
            }
        }
        Ok(false)
    }

    /// Saves a `PostDecode` anchor of an idle slot's KV into the host tier, so admission
    /// pressure can drop the device copy without losing the session's prefix. Returns `true`
    /// after a saved anchor, for an empty device, and for a slot whose key is shorter than two
    /// tokens. Returns `false` for a save that wrote no anchor. An error is a host-tier or
    /// step failure.
    fn save_slot_pressure_anchor(&mut self, slot: &Rc<SeqSlot<E::Part>>) -> Result<bool> {
        // TODO(park-anchor-rollback): a per-anchor drop API, if a reclaim can fail after a
        // saved anchor.
        self.repair_crossed()?;
        self.deactivate()?;
        let (part_id, key, part) = {
            let mut inner = slot.inner.borrow_mut();
            (
                inner.part_id,
                Arc::clone(&inner.valid_prefix),
                inner.part.take(),
            )
        };
        let Some(mut part) = part else {
            return Ok(true);
        };
        if key.len() < 2 {
            // A key shorter than two tokens anchors nothing in the host tier. The slot is
            // reclaimed without an anchor.
            slot.inner.borrow_mut().part = Some(part);
            return Ok(true);
        }
        if let Err(err) = self.step.check_dormant_latch() {
            // The part came out of the slot above: a refusal puts it back before it returns.
            slot.inner.borrow_mut().part = Some(part);
            return Err(err);
        }
        Self::abort_h2d_before_crossing(&mut self.step, part_id, &mut part);
        if let Err(err) = self.step.swap_part_checked(&mut part) {
            // A refused swap exchanges nothing: the part goes back into its slot.
            slot.inner.borrow_mut().part = Some(part);
            return Err(err);
        }
        self.park_telemetry.set_save_hint(SaveHint::Full);
        let res = PartHost::save_semantic_anchor(
            &mut self.step,
            &DecodeSession::default(),
            &key,
            AnchorKind::PostDecode,
            &AtomicBool::new(false),
        );
        let _ = self.park_telemetry.take_save_hint();
        let back = self.step.swap_part_checked(&mut part);
        // A refused swap-back exchanges nothing: the step keeps the slot's part and the slot
        // keeps the part that was under the step, while its metadata still describes the part
        // the step runs. The slot is marked crossed and keeps that part. Every operation that
        // would swap a part or take this slot's part calls `repair_crossed` first. The fence
        // the reclaiming path takes runs here as well, and a failed fence is the fault the
        // caller sees.
        let fence = if back.is_err() {
            slot.inner.borrow_mut().crossed = true;
            self.crossed_any = true;
            Some(self.step.sync_for_reclaim())
        } else {
            None
        };
        slot.inner.borrow_mut().part = Some(part);
        if back.is_err() {
            // The crossed slot holds the part that was under the step, so the snapshot counts
            // that part instead of booking the whole lease as pending credits.
            self.sync_allocated_cells();
        }
        if let Some(Err(fence_err)) = fence {
            return Err(fence_err);
        }
        match (res, back) {
            (Err(err), _) => Err(err),
            (Ok(_), Err(err)) => Err(err),
            (Ok(saved), Ok(())) => Ok(saved),
        }
    }

    // TODO(pressure-helper-preconditions): the three callers test
    // `pressure_demotes_idle_slots()`. The helper does not.
    /// Demotes one idle slot for admission pressure with the switch armed. It saves a
    /// `PostDecode` anchor of the slot's KV into the host tier and then reclaims the slot.
    /// Returns `false` after a refusal: the slot keeps its KV. A device fault is an error.
    fn demote_idle_slot_for_pressure(&mut self, slot: &Rc<SeqSlot<E::Part>>) -> Result<bool> {
        // A save copies the whole KV before the host tier answers, so a slot that just refused
        // is left alone for its cooldown.
        if pressure_refusal_cooling(
            slot.inner.borrow().pressure_refused_at,
            self.pressure_refusal_cooldown,
        ) {
            return Ok(false);
        }
        match self.save_slot_pressure_anchor(slot) {
            Err(err @ EngError::Backend { .. }) => {
                note_pressure_refusal(E::LABEL, PressureRefusal::DeviceFault, Some(&err));
                return Err(err);
            }
            Err(err) => {
                note_pressure_refusal(E::LABEL, PressureRefusal::HostTierError, Some(&err));
                slot.inner.borrow_mut().pressure_refused_at = Some(Instant::now());
                return Ok(false);
            }
            Ok(false) => {
                note_pressure_refusal(E::LABEL, PressureRefusal::NoAnchor, None);
                slot.inner.borrow_mut().pressure_refused_at = Some(Instant::now());
                return Ok(false);
            }
            Ok(true) => {}
        }
        self.reclaim_unparked_idle_slot(slot)
    }

    /// Total unused cell slack across active backed parts (matching `backed_active_slack` in
    /// [`Self::collect_pooled_kv_ledger_stats`]). A crossed slot's held part is not active
    /// until its swap-back succeeds, and the total leaves it out.
    fn backed_active_slack_cells(&self) -> usize {
        let mut seen_ptrs: Vec<*const SeqSlot<E::Part>> = Vec::new();
        let mut backed_active_slack = 0usize;
        for weak in self.live_slots.iter().chain(&self.idle_slots) {
            let Some(slot) = weak.upgrade() else {
                continue;
            };
            let ptr = Rc::as_ptr(&slot);
            if seen_ptrs.contains(&ptr) {
                continue;
            }
            seen_ptrs.push(ptr);
            let is_res = self.resident.as_ref().is_some_and(|r| Rc::ptr_eq(r, &slot));
            let inner = slot.inner.borrow();
            if inner.crossed {
                continue;
            }
            let (part_cells, part_fed) = if is_res {
                (
                    self.step.context_cells(),
                    self.step
                        .resident_fed()
                        .unwrap_or_else(|| inner.lease.cells()),
                )
            } else if let Some(part) = inner.part.as_ref() {
                (E::part_cells(part), E::part_fed(part))
            } else {
                (0, 0)
            };
            if (is_res || inner.part.is_some()) && (is_res || !inner.idle) {
                backed_active_slack =
                    backed_active_slack.saturating_add(part_cells.saturating_sub(part_fed));
            }
        }
        backed_active_slack
    }

    /// Returns the `GlobalKv` pending-credit bytes already recorded in `ResourceLedger` for
    /// `slot` (from `pending_target_cells` and net unbacked `StepProgressiveKvCoordinator` turn
    /// credits, matching [`Self::collect_pooled_kv_ledger_stats`]).
    fn recorded_kv_credit_bytes_for_slot(&self, slot: &Rc<SeqSlot<E::Part>>) -> u64 {
        let bpc = match self.step.kv_backing_summary() {
            crate::family::mem::resource_ledger::PooledKvBackingSummary::LinearPerPart {
                bytes_per_cell,
                ..
            } => bytes_per_cell,
            crate::family::mem::resource_ledger::PooledKvBackingSummary::PagedCowPool {
                ..
            } => 0,
        };
        if bpc == 0 {
            return 0;
        }
        let is_res = self.resident.as_ref().is_some_and(|r| Rc::ptr_eq(r, slot));
        let (slot_pending_cells, credit_id, slot_backed_slack) = {
            let inner = slot.inner.borrow();
            let (part_cells, part_fed) = if is_res {
                (
                    self.step.context_cells(),
                    self.step
                        .resident_fed()
                        .unwrap_or_else(|| inner.lease.cells()),
                )
            } else if let Some(part) = inner.part.as_ref() {
                (E::part_cells(part), E::part_fed(part))
            } else {
                (0, 0)
            };
            // A crossed slot's lease describes the part the step runs, as in the ledger's
            // crossed row: its unbacked cells are booked against that part, and the held part
            // adds no active slack. `repair_crossed` reports a crossed slot without a part, so
            // that state reaches no caller that repaired first; the part test keeps the two
            // functions equal in every state.
            let pending = if inner.crossed && inner.part.is_some() {
                let pending_target = inner
                    .pending_target_cells
                    .unwrap_or(inner.lease.cells())
                    .max(inner.lease.cells());
                pending_target.saturating_sub(self.step.context_cells())
            } else if is_res || inner.part.is_some() {
                let pending_target = inner
                    .pending_target_cells
                    .unwrap_or(inner.lease.cells())
                    .max(inner.lease.cells());
                pending_target.saturating_sub(part_cells)
            } else {
                inner.pending_target_cells.unwrap_or(inner.lease.cells())
            };
            let backed_slack =
                if !inner.crossed && (is_res || inner.part.is_some()) && (is_res || !inner.idle) {
                    part_cells.saturating_sub(part_fed)
                } else {
                    0
                };
            (pending, inner.credit_id, backed_slack)
        };
        let prog_turn_cells = self.step.progressive_kv().map_or(0, |coord| {
            let slot_unbacked = coord
                .session_state(credit_id)
                .1
                .saturating_sub(slot_backed_slack);
            let total_net = coord
                .committed_turn_credits()
                .saturating_sub(self.backed_active_slack_cells());
            slot_unbacked.min(total_net)
        });
        let cells = slot_pending_cells.saturating_add(prog_turn_cells);
        (cells as u64).saturating_mul(bpc)
    }

    /// Returns outstanding device commitments in `ResourceLedger` that must remain protected during
    /// `current_kv_demand_bytes`. Excludes ONLY the caller's own `already_recorded_kv_bytes`
    /// already represented in `current_kv_demand_bytes`. Keeps independent concurrent `GlobalKv`
    /// commitments and all non-`GlobalKv` commitments protected.
    fn protected_device_outstanding_commitments(
        &self,
        current_kv_demand_bytes: u64,
        already_recorded_kv_bytes: u64,
    ) -> u64 {
        let snap = self.ledger.snapshot();
        let dev = self.ledger.canonical_device_domain();
        let dev_metrics = if snap.topology.is_unified() {
            snap.effective_physical
        } else {
            snap.domain(dev)
        };
        let kv_credits = snap
            .category(
                dev,
                crate::family::mem::resource_ledger::ResourceCategory::GlobalKv,
            )
            .outstanding_credits;
        let already_represented = already_recorded_kv_bytes
            .min(current_kv_demand_bytes)
            .min(kv_credits);
        dev_metrics
            .outstanding_credits
            .saturating_sub(already_represented)
    }

    fn reclaim_idle_kv_only(&mut self, needed_cells: usize, needed_bytes: u64) -> Result<()> {
        self.reclaim_idle_kv_only_with_credit(needed_cells, needed_bytes, 0, 0)
    }

    fn is_cow_blocks_short(&self, needed_blocks: usize) -> bool {
        if needed_blocks == 0 {
            return false;
        }
        self.step
            .cow_pool_block_headroom()
            .is_some_and(|(avail, target, _bt)| avail < needed_blocks.min(target))
    }

    /// Reclaims idle/`warm_idle` sessions strictly until physical GPU CoW block headroom covers
    /// `needed_blocks` (capped at the per-session target). Avoids conflating physical CoW block
    /// demand with logical `needed_cells` or `pressure_gate` utilization.
    fn reclaim_idle_for_cow_blocks(&mut self, needed_blocks: usize) -> Result<()> {
        if !self.is_cow_blocks_short(needed_blocks) {
            return Ok(());
        }
        self.reclaim_idle_kv_only_with_credit(0, 0, 0, needed_blocks)
    }

    /// Converts an upcoming token write (`needed_tokens` starting at `history_len`) into physical
    /// CoW blocks. Adds `+1` block for a mid-block `history_len` (shared partial-tail CoW fork).
    /// Then reclaims idle sessions only on short CoW block headroom.
    fn reclaim_idle_for_cow_tokens(
        &mut self,
        needed_tokens: usize,
        history_len: usize,
    ) -> Result<()> {
        if needed_tokens == 0 {
            return Ok(());
        }
        let Some((_, _, bt)) = self.step.cow_pool_block_headroom() else {
            return Ok(());
        };
        let bt = bt.max(1);
        let partial_fork = usize::from(history_len > 0 && !history_len.is_multiple_of(bt));
        let need_blocks = needed_tokens.div_ceil(bt).saturating_add(partial_fork);
        self.reclaim_idle_for_cow_blocks(need_blocks)
    }

    /// Whether the pool has fewer free cells than `needed_cells`. A request that needs no cell
    /// is never short.
    fn free_cells_short(&self, needed_cells: usize) -> bool {
        needed_cells > 0 && self.pool.free() < needed_cells
    }

    /// Whether the device has fewer free bytes than `needed_bytes` plus `floor`. A host that
    /// reports no free byte count is never short.
    fn free_vram_short(&self, needed_bytes: u64, floor: u64) -> bool {
        needed_bytes > 0
            && self
                .free_device_bytes()
                .is_some_and(|free| free < needed_bytes.saturating_add(floor))
    }

    fn collect_live_idle_slots(&mut self) -> Vec<Rc<SeqSlot<E::Part>>> {
        let mut live_idle = Vec::new();
        self.idle_slots.retain(|weak| {
            let Some(slot) = weak.upgrade() else {
                return false;
            };
            let inner = slot.inner.borrow();
            if inner.idle && !inner.crossed && (inner.part.is_some() || inner.lease.cells() > 0) {
                live_idle.push(Rc::clone(&slot));
            }
            true
        });
        live_idle
    }

    fn reclaim_unparked_idle_slots(
        &mut self,
        live_idle: Vec<Rc<SeqSlot<E::Part>>>,
        needed_cells: usize,
        needed_bytes: u64,
        needed_cow_blocks: usize,
    ) -> Result<()> {
        let demote_only = self.pressure_demotes_idle_slots();
        for slot in live_idle {
            let free_cells_short = self.free_cells_short(needed_cells);
            let free_vram_short = self.free_vram_short(needed_bytes, 0);
            let cow_blocks_short = self.is_cow_blocks_short(needed_cow_blocks);
            if !free_cells_short && !free_vram_short && !cow_blocks_short {
                break;
            }
            if demote_only {
                // Pressure never destroys KV to admit a request: it saves an anchor first
                // and keeps the KV on a refusal.
                self.demote_idle_slot_for_pressure(&slot)?;
            } else {
                self.reclaim_unparked_idle_slot(&slot)?;
            }
        }
        Ok(())
    }

    fn reclaim_warm_idle_for_pressure(
        &mut self,
        needed_cells: usize,
        needed_bytes: u64,
        already_recorded_kv_bytes: u64,
        needed_cow_blocks: usize,
    ) -> Result<()> {
        let check_cell_or_vram = needed_cells > 0 || needed_bytes > 0;
        let under_pressure = if check_cell_or_vram {
            self.refresh_pressure_gate(needed_cells, needed_bytes)
        } else {
            false
        };
        let effective_floor = if needed_bytes > 0
            && (self.step.moe_evict_reclaimable().1 > 0 || self.step.progressive_kv().is_some())
        {
            crate::family::mem::DEVICE
                .runtime_overhead_floor
                .saturating_add(self.protected_device_outstanding_commitments(
                    needed_bytes,
                    already_recorded_kv_bytes,
                ))
        } else {
            0
        };
        // Oldest first, then the next: an entry that refuses does not hide the others.
        // A refusal puts the entry back in place, so the next index is a different entry.
        let mut idx = 0;
        while idx < self.warm_idle.len() {
            let free_cells_short = self.free_cells_short(needed_cells);
            let free_vram_short = self.free_vram_short(needed_bytes, effective_floor);
            let cow_blocks_short = self.is_cow_blocks_short(needed_cow_blocks);
            let gate_reclaim = check_cell_or_vram
                && under_pressure
                && self.pressure_gate.should_continue_reclaim(
                    self.pool
                        .total()
                        .saturating_sub(self.pool.free())
                        .saturating_add(needed_cells),
                    self.pool.total(),
                    self.is_vram_short(needed_bytes),
                );
            if !free_cells_short && !free_vram_short && !cow_blocks_short && !gate_reclaim {
                break;
            }
            // A cooling entry is skipped before it is scored as a shadow victim.
            if self.warm_entry_is_cooling(idx) {
                idx += 1;
                continue;
            }
            self.record_arbitrage_shadow_for_warm_idle(idx);
            if !self.evict_warm_entry_for_pressure(idx)? {
                idx += 1;
            }
        }
        if check_cell_or_vram {
            let _ = self.refresh_pressure_gate(0, 0);
        }
        Ok(())
    }

    fn reclaim_idle_kv_only_with_credit(
        &mut self,
        needed_cells: usize,
        needed_bytes: u64,
        already_recorded_kv_bytes: u64,
        needed_cow_blocks: usize,
    ) -> Result<()> {
        if self.single {
            return Ok(());
        }
        let live_idle = self.collect_live_idle_slots();
        if !PartHost::session_parking_armed(&self.step) {
            return self.reclaim_unparked_idle_slots(
                live_idle,
                needed_cells,
                needed_bytes,
                needed_cow_blocks,
            );
        }
        for slot in live_idle {
            self.reclaim_slot_resources(&slot, ParkReason::MemoryPressure)?;
        }
        if self.effective_park_mode() == SessionParkMode::Auto && !self.warm_idle.is_empty() {
            self.reclaim_warm_idle_for_pressure(
                needed_cells,
                needed_bytes,
                already_recorded_kv_bytes,
                needed_cow_blocks,
            )?;
        }
        Ok(())
    }

    fn reclaim_idle_for_demand(&mut self, needed_cells: usize, needed_bytes: u64) -> Result<()> {
        self.reclaim_idle_for_demand_with_credit(needed_cells, needed_bytes, 0)
    }

    fn reclaim_idle_for_demand_with_credit(
        &mut self,
        needed_cells: usize,
        needed_bytes: u64,
        already_recorded_kv_bytes: u64,
    ) -> Result<()> {
        if self.single {
            return Ok(());
        }
        self.reclaim_idle_kv_only_with_credit(
            needed_cells,
            needed_bytes,
            already_recorded_kv_bytes,
            0,
        )?;

        // Demand-driven physical MoE eviction: fires ONLY after cheaper Honeycomb idle KV parking
        // and ONLY when a genuine physical VRAM (or fixed-pool cell) deficit remains. When
        // progressive KV is active, deduct the runtime floor plus all protected `ResourceLedger`
        // commitments (excluding ONLY this caller's already-recorded `GlobalKv` credit so neither
        // unrelated reservations nor independent concurrent KV commitments are disregarded).
        let free_cells_short = self.pool.free() < needed_cells;
        let free_vram_now = self.free_device_bytes();
        let protected_commitments =
            self.protected_device_outstanding_commitments(needed_bytes, already_recorded_kv_bytes);
        let effective_floor = crate::family::mem::DEVICE
            .runtime_overhead_floor
            .saturating_add(protected_commitments);
        let prog_kv_active = self.step.progressive_kv().is_some();
        let (should_evict, deficit_bytes) = if prog_kv_active {
            if let Some(free) = free_vram_now {
                let avail = free.saturating_sub(effective_floor);
                let vram_deficit = needed_bytes.saturating_sub(avail);
                (vram_deficit > 0, vram_deficit)
            } else {
                // Host mock without live GPU free_bytes: let progressive KV expand up to its
                // logical ceiling without premature expert eviction.
                let logical_room = self
                    .step
                    .progressive_kv()
                    .map_or(0, StepProgressiveKvCoordinator::logical_max_tokens)
                    .saturating_sub(self.pool.total().saturating_sub(self.pool.free()));
                let short = needed_cells > logical_room;
                let cell_deficit = needed_cells
                    .saturating_sub(logical_room)
                    .div_ceil(crate::family::cell_pool::CELL_GRANULE)
                    .saturating_mul(crate::family::cell_pool::CELL_GRANULE);
                let bytes = self
                    .step
                    .part_bytes_at(cell_deficit)
                    .saturating_sub(self.step.part_bytes_at(0));
                (short && bytes > 0, bytes)
            }
        } else {
            let free_vram_short = free_vram_now.is_some_and(|free| free < needed_bytes);
            if free_cells_short || free_vram_short {
                // Round cell deficit up to `CELL_GRANULE` because both `CellPool` leases and
                // `MoeEvictController::net_extra_kv_cells` quantize to `CELL_GRANULE` (1024 cells).
                let raw_cell_deficit = needed_cells.saturating_sub(self.pool.free());
                let cell_deficit = raw_cell_deficit
                    .div_ceil(crate::family::cell_pool::CELL_GRANULE)
                    .saturating_mul(crate::family::cell_pool::CELL_GRANULE);
                let cell_deficit_bytes = self
                    .step
                    .part_bytes_at(cell_deficit)
                    .saturating_sub(self.step.part_bytes_at(0));
                let vram_deficit_bytes =
                    free_vram_now.map_or(0, |free| needed_bytes.saturating_sub(free));
                (true, cell_deficit_bytes.max(vram_deficit_bytes))
            } else {
                (false, 0)
            }
        };
        if should_evict && deficit_bytes > 0 {
            let strategy = if prog_kv_active {
                "progressive_kv_overflow"
            } else {
                "fixed_pool_overflow"
            };
            let disposition = if let Some(reason) = self.step.expert_reclaim_blocker() {
                crate::family::mem::moe_evict::ReclaimDisposition::ResourceConstrained { reason }
            } else if self.step.moe_evict_reclaimable().1 == 0 {
                crate::family::mem::moe_evict::ReclaimDisposition::ResourceConstrained {
                    reason: "no_reclaimable_experts",
                }
            } else {
                self.step
                    .assess_reclaim_for_demand(deficit_bytes, protected_commitments, false)
            };
            if disposition.is_feasible() {
                self.invalidate_all_graphs();
                let ((unlocked_cells, net_bytes), partial_err) =
                    self.step.reclaim_experts_for_demand_with_protected(
                        deficit_bytes,
                        self.pool.free(),
                        protected_commitments,
                        false,
                    )?;
                if unlocked_cells > 0 || net_bytes > 0 {
                    self.moe_calm_since.set(None);
                }
                if unlocked_cells > 0 {
                    self.pool.grow_total(unlocked_cells);
                    self.ceiling = self.pool.total().min(self.max_pool_ceiling);
                    self.sync_allocated_cells();
                }
                tracing::info!(
                    operation = "moe_expert_evict",
                    family = E::LABEL,
                    resource = "expert_weights",
                    strategy,
                    bytes = net_bytes,
                    cells = unlocked_cells,
                    outcome = if partial_err.is_some() {
                        "partial"
                    } else {
                        "evicted"
                    },
                    reason = "pressure_evict",
                    "demand-driven expert eviction committed after Honeycomb arbitration"
                );
                if let Some(err) = partial_err
                    && (matches!(err, EngError::Backend { .. }) || unlocked_cells == 0)
                {
                    return Err(err);
                }
            } else {
                tracing::info!(
                    operation = "moe_expert_evict",
                    family = E::LABEL,
                    resource = "expert_weights",
                    strategy,
                    bytes = deficit_bytes,
                    cells = 0usize,
                    outcome = disposition.outcome_str(),
                    reason = disposition.reason_str(),
                    "demand-driven expert eviction skipped before graph invalidation"
                );
            }
        }
        Ok(())
    }

    fn save_anchor_if_eligible(
        &mut self,
        st: &PooledSession<E::Part>,
        kind: AnchorKind,
        key: &[u32],
        cancel: &AtomicBool,
    ) -> Result<bool> {
        if !PartHost::semantic_anchors_armed(&self.step) || key.len() < 2 {
            return Ok(false);
        }
        let has_state = self.single
            || self
                .resident
                .as_ref()
                .is_some_and(|resident| Rc::ptr_eq(resident, &st.slot))
            || st.slot.inner.borrow().part.is_some();
        if !has_state {
            return Ok(false);
        }
        self.activate(&st.slot)?;
        let part_id = {
            let mut inner = st.slot.inner.borrow_mut();
            if key.len() >= inner.valid_prefix.len() {
                inner.valid_prefix = Arc::from(key);
            }
            inner.part_id
        };
        if self.effective_park_mode() == SessionParkMode::Auto && !self.single {
            let under_pressure = self.refresh_pressure_gate(0, 0);
            if !under_pressure && matches!(kind, AnchorKind::TurnPreThink) {
                self.park_telemetry
                    .set_save_hint(SaveHint::DeferBlocks { slot_id: part_id });
            } else {
                self.park_telemetry.set_save_hint(SaveHint::Full);
            }
        }
        let res = PartHost::save_semantic_anchor(&mut self.step, &st.core, key, kind, cancel);
        let _ = self.park_telemetry.take_save_hint();
        res
    }

    /// Parks a session while no host tier serves the step. A cancelled or pressure park
    /// reclaims the slot, and a turn-end park leaves the session idle with its device part. A
    /// turn-end park also remembers the key a later pressure demotion needs to anchor that
    /// part.
    fn park_without_host_tier(
        &mut self,
        st: &mut PooledSession<E::Part>,
        reason: ParkReason,
        cancel: &AtomicBool,
    ) -> Result<bool> {
        if self.single {
            return Ok(false);
        }
        if matches!(reason, ParkReason::Cancelled | ParkReason::MemoryPressure)
            || cancel.load(std::sync::atomic::Ordering::Relaxed)
        {
            // A pressure park is admission pressure: with the switch armed it saves an anchor
            // first and keeps the KV on a refusal. A cancelled park still drops it.
            if matches!(reason, ParkReason::MemoryPressure)
                && !cancel.load(std::sync::atomic::Ordering::Relaxed)
                && self.pressure_demotes_idle_slots()
            {
                return self.demote_idle_slot_for_pressure(&st.slot);
            }
            return self.reclaim_unparked_idle_slot(&st.slot);
        }
        {
            let mut inner = st.slot.inner.borrow_mut();
            if PartHost::pressure_demote_armed(&self.step) && st.core.history().len() >= 2 {
                // Keep the key a later pressure demotion needs to anchor this slot's KV.
                inner.valid_prefix = Arc::from(st.core.history());
            }
            inner.idle = true;
        }
        self.track_idle_slot(&st.slot);
        Ok(false)
    }

    fn park_idle_session_impl(
        &mut self,
        st: &mut PooledSession<E::Part>,
        reason: ParkReason,
        cancel: &AtomicBool,
    ) -> Result<bool> {
        // A parked session's turn is over: it carries no effort into the next one.
        st.slot.inner.borrow_mut().turn_forward_steer = None;
        let mode = self.effective_park_mode();
        let parking = mode.is_armed();
        let anchoring = PartHost::semantic_anchors_armed(&self.step);
        if !parking && !anchoring {
            return self.park_without_host_tier(st, reason, cancel);
        }
        if mode == SessionParkMode::Auto && !self.single {
            return self.park_idle_session_auto(st, reason, cancel);
        }
        let mut changed = false;
        let save_res = if matches!(reason, ParkReason::IdleTurnEnd)
            && !cancel.load(std::sync::atomic::Ordering::Relaxed)
            && (parking || anchoring)
            && st.core.history().len() >= 2
        {
            let has_state = self.single
                || self
                    .resident
                    .as_ref()
                    .is_some_and(|resident| Rc::ptr_eq(resident, &st.slot))
                || st.slot.inner.borrow().part.is_some();
            if has_state {
                self.activate(&st.slot)?;
                self.park_telemetry.set_save_hint(SaveHint::Full);
                PartHost::save_semantic_anchor(
                    &mut self.step,
                    &st.core,
                    st.core.history(),
                    AnchorKind::PostDecode,
                    cancel,
                )
            } else {
                Ok(false)
            }
        } else {
            Ok(false)
        };
        let _ = self.park_telemetry.take_save_hint();
        if !matches!(&save_res, Err(EngError::Backend { .. })) {
            if parking {
                if self.reclaim_slot_resources(&st.slot, reason)? {
                    changed = true;
                }
            } else if !self.single {
                if matches!(reason, ParkReason::Cancelled | ParkReason::MemoryPressure)
                    || cancel.load(std::sync::atomic::Ordering::Relaxed)
                {
                    if self.reclaim_unparked_idle_slot(&st.slot)? {
                        changed = true;
                    }
                } else {
                    st.slot.inner.borrow_mut().idle = true;
                    self.track_idle_slot(&st.slot);
                }
            }
        }
        match save_res {
            Ok(saved) => Ok(changed || saved),
            Err(_) if cancel.load(std::sync::atomic::Ordering::Relaxed) => Ok(changed),
            Err(err) => Err(err),
        }
    }

    fn park_idle_session_auto(
        &mut self,
        st: &mut PooledSession<E::Part>,
        reason: ParkReason,
        cancel: &AtomicBool,
    ) -> Result<bool> {
        match reason {
            ParkReason::SeedIdle => Ok(false),
            ParkReason::Cancelled => self.reclaim_slot_resources(&st.slot, ParkReason::Cancelled),
            ParkReason::IdleTurnEnd | ParkReason::MemoryPressure => {
                if cancel.load(std::sync::atomic::Ordering::Relaxed) {
                    return self.reclaim_slot_resources(&st.slot, ParkReason::Cancelled);
                }
                let under_pressure = self.refresh_pressure_gate(0, 0)
                    || matches!(reason, ParkReason::MemoryPressure);
                if under_pressure {
                    // The oldest warm entry first, then the next: an entry that refuses does not
                    // hide the others.
                    let mut idx = 0;
                    while idx < self.warm_idle.len()
                        && self.pressure_gate.should_continue_reclaim(
                            self.pool.total().saturating_sub(self.pool.free()),
                            self.pool.total(),
                            self.is_vram_short(0),
                        )
                    {
                        if !self.evict_warm_entry_for_pressure(idx)? {
                            idx += 1;
                        }
                    }
                    let still_over = matches!(reason, ParkReason::MemoryPressure)
                        || self.pressure_gate.should_continue_reclaim(
                            self.pool.total().saturating_sub(self.pool.free()),
                            self.pool.total(),
                            self.is_vram_short(0),
                        );
                    let _ = self.refresh_pressure_gate(0, 0);
                    if still_over {
                        let save_res = if (PartHost::session_parking_armed(&self.step)
                            || PartHost::semantic_anchors_armed(&self.step))
                            && st.core.history().len() >= 2
                        {
                            let has_state = self
                                .resident
                                .as_ref()
                                .is_some_and(|resident| Rc::ptr_eq(resident, &st.slot))
                                || st.slot.inner.borrow().part.is_some();
                            if has_state {
                                self.activate(&st.slot)?;
                                self.park_telemetry.set_save_hint(SaveHint::Full);
                                let r = PartHost::save_semantic_anchor(
                                    &mut self.step,
                                    &st.core,
                                    st.core.history(),
                                    AnchorKind::PostDecode,
                                    cancel,
                                );
                                let _ = self.park_telemetry.take_save_hint();
                                r
                            } else {
                                Ok(false)
                            }
                        } else {
                            Ok(false)
                        };
                        let mut changed = false;
                        if !matches!(&save_res, Err(EngError::Backend { .. }))
                            && self.reclaim_slot_resources(&st.slot, reason)?
                        {
                            changed = true;
                        }
                        return match save_res {
                            Ok(saved) => Ok(changed || saved),
                            Err(err) => Err(err),
                        };
                    }
                }
                self.stash_slot_warm_idle(st)
            }
        }
    }

    fn stash_slot_warm_idle(&mut self, st: &mut PooledSession<E::Part>) -> Result<bool> {
        self.repair_crossed()?;
        self.deactivate_if_resident(st)?;
        let old_cid = st.slot.inner.borrow().credit_id;
        // A refused finish leaves the coordinator at its pre-operation snapshot. No swap follows
        // here, so the stash goes on and reports the refusal.
        if let Err(err) = self.finish_progressive_turn(old_cid, st.core.history().len()) {
            tracing::warn!(
                operation = "progressive_kv_warm_idle_stash",
                family = E::LABEL,
                resource = "kv_cache",
                outcome = "turn_finish_refused",
                crossed = self.crossed_any,
                reason = %err.describe(),
                "progressive KV turn finish refused before the warm-idle stash"
            );
        }
        let new_credit_id = next_serial();
        let zero_lease = self.pool.lease(0).expect("zero-cell lease");
        let extracted = {
            let mut inner = st.slot.inner.borrow_mut();
            inner.pending_target_cells = None;
            let Some(part) = inner.part.take() else {
                inner.idle = true;
                return Ok(false);
            };
            let lease = std::mem::replace(&mut inner.lease, zero_lease);
            let recurrent_credit = inner.recurrent_credit.take();
            inner.idle = true;
            let credit_id = std::mem::replace(&mut inner.credit_id, new_credit_id);
            let part_id = inner.part_id;
            let prev_valid = std::mem::replace(&mut inner.valid_prefix, Arc::from([]));
            (
                credit_id,
                part_id,
                part,
                lease,
                recurrent_credit,
                prev_valid,
            )
        };
        let (credit_id, part_id, part, lease, recurrent_credit, prev_valid) = extracted;
        self.track_credit_slot(new_credit_id, &st.slot);
        let hist = st.core.history();
        let part_fed = E::part_fed(&part);
        let exact_history =
            (hist.len() >= 2 && part_fed + 1 == hist.len()).then(|| Arc::<[u32]>::from(hist));
        let valid_prefix = if hist.len() >= prev_valid.len() {
            Arc::<[u32]>::from(hist)
        } else {
            prev_valid
        };
        self.warm_idle.push(WarmIdleEntry {
            credit_id,
            part_id,
            part,
            lease,
            recurrent_credit,
            exact_history,
            valid_prefix,
            tenant_scope: self.current_tenant_scope,
            idle_since: Instant::now(),
            pressure_refused_at: None,
            crossed: false,
        });
        self.sync_allocated_cells();
        Ok(true)
    }

    fn adopt_warm_entry(
        &mut self,
        st: &mut PooledSession<E::Part>,
        entry: WarmIdleEntry<E::Part>,
        pending_target: Option<usize>,
    ) -> Result<()> {
        self.repair_crossed()?;
        self.materialize_slot_if_needed(&st.slot, 0)?;
        self.deactivate_if_resident(st)?;
        if st.slot.inner.borrow().part.is_some() {
            self.step.sync_for_reclaim()?;
        }
        let replaced_credit_id = {
            let mut inner = st.slot.inner.borrow_mut();
            if let Some(mut old_part) = inner.part.take() {
                E::invalidate_part_graphs(&mut old_part);
                drop(old_part);
            }
            inner.lease.resize(0);
            let old_cid = std::mem::replace(&mut inner.credit_id, entry.credit_id);
            inner.part_id = entry.part_id;
            inner.part = Some(entry.part);
            inner.lease = entry.lease;
            inner.recurrent_credit = entry.recurrent_credit;
            inner.idle = false;
            inner.pending_target_cells = None;
            inner.valid_prefix = entry.valid_prefix;
            old_cid
        };
        self.rebalance_recurrent_credits();
        if replaced_credit_id != entry.credit_id {
            self.release_progressive_credit(replaced_credit_id);
        }
        self.track_credit_slot(entry.credit_id, &st.slot);
        if let Some(target) = pending_target {
            let needs_room = st.slot.inner.borrow().lease.cells() < target;
            if needs_room {
                self.make_room(st, target)?;
            }
        }
        self.sync_allocated_cells();
        Ok(())
    }

    fn ensure_sized_if_pending(&mut self, st: &mut PooledSession<E::Part>) -> Result<()> {
        let credit_id = st.slot.inner.borrow().credit_id;
        let pending = st.slot.inner.borrow_mut().pending_target_cells.take();
        if let Some(target) = pending {
            if self.step.progressive_kv().is_some() {
                self.ensure_progressive_lease_target(credit_id, target, target)?;
            }
            self.resize(st, target)?;
            return self.reset(st);
        }
        let missing_part = !self.single
            && !self
                .resident
                .as_ref()
                .is_some_and(|resident| Rc::ptr_eq(resident, &st.slot))
            && st.slot.inner.borrow().part.is_none();
        if missing_part {
            let small = INITIAL_CELLS.min(self.ceiling);
            self.resize(st, small)?;
            return self.reset(st);
        }
        Ok(())
    }

    fn restore_prefix_match_candidates(
        &self,
        prompt: &[u32],
        limit: usize,
        park_store_armed: bool,
        allow_exact: bool,
    ) -> (usize, Option<crate::family::session_park::AnchorSlotMeta>) {
        if limit == 0 {
            return (0, None);
        }
        // Keep legacy PrefixStore/HostStoreDisk strictly below prompt.len() even for exact swaps.
        let legacy_limit = prompt.len().saturating_sub(1).min(limit);
        let legacy_len = self
            .step
            .prefix_store_match_len(prompt)
            .max(self.step.disk_match_len(prompt))
            .min(legacy_limit);
        let best_anchor = park_store_armed
            .then(|| {
                if allow_exact {
                    self.park_telemetry.best_anchor_meta_exact(prompt, limit)
                } else {
                    self.park_telemetry.best_anchor_meta(prompt, limit)
                }
            })
            .flatten();
        (legacy_len, best_anchor)
    }

    fn find_warm_exact_match(&self, prompt: &[u32], limit: usize) -> Option<(usize, usize)> {
        self.warm_idle
            .iter()
            .enumerate()
            .filter_map(|(i, e)| {
                if e.crossed || e.tenant_scope != self.current_tenant_scope {
                    return None;
                }
                let h = e.exact_history.as_deref()?;
                (h.len() <= limit && prompt.starts_with(h)).then_some((i, h.len()))
            })
            .max_by_key(|&(_, len)| len)
    }

    fn find_warm_semantic_match(
        &self,
        anchor: &crate::family::session_park::AnchorSlotMeta,
    ) -> Option<usize> {
        let blk_prefix_len = anchor.full_blocks * BLOCK_TOKENS;
        self.warm_idle
            .iter()
            .position(|e| {
                !e.crossed
                    && e.tenant_scope == self.current_tenant_scope
                    && Some(e.part_id) == anchor.vram_owner_slot
            })
            .or_else(|| {
                (blk_prefix_len > 0).then(|| {
                    self.warm_idle.iter().position(|e| {
                        !e.crossed
                            && e.tenant_scope == self.current_tenant_scope
                            && E::part_fed(&e.part) >= blk_prefix_len
                            && e.valid_prefix.len() >= blk_prefix_len
                            && e.valid_prefix[..blk_prefix_len] == anchor.key[..blk_prefix_len]
                    })
                })?
            })
    }

    fn adopt_warm_target(
        adopt_target: Option<usize>,
        match_len: usize,
        limit_ceiling: usize,
    ) -> Option<usize> {
        let need = match_len
            .saturating_add(1)
            .max(INITIAL_CELLS)
            .min(limit_ceiling);
        adopt_target.map_or(Some(need), |t| Some(t.max(need)))
    }

    fn adopt_warm_exact(
        &mut self,
        st: &mut PooledSession<E::Part>,
        exact_idx: usize,
        exact_len: usize,
        adopt_target: Option<usize>,
        limit_ceiling: usize,
    ) -> Result<usize> {
        self.repair_crossed()?;
        let entry = self.warm_idle.remove(exact_idx);
        let hist = entry.exact_history.clone().expect("checked");
        let target = Self::adopt_warm_target(adopt_target, exact_len, limit_ceiling);
        self.adopt_warm_entry(st, entry, target)?;
        self.activate(&st.slot)?;
        st.core.apply_restored_prefix(&hist);
        let cid = st.slot.inner.borrow().credit_id;
        self.advance_progressive_populated(cid, hist.len())?;
        self.park_telemetry
            .record_warm_device_hit(AnchorKind::PostDecode);
        self.last_restore_semantic = true;
        Ok(hist.len())
    }

    fn adopt_warm_semantic(
        &mut self,
        st: &mut PooledSession<E::Part>,
        widx: usize,
        anchor: &crate::family::session_park::AnchorSlotMeta,
        adopt_target: Option<usize>,
        query: &RestoreQuery<'_>,
    ) -> Result<usize> {
        self.repair_crossed()?;
        let entry = self.warm_idle.remove(widx);
        let entry_part_id = entry.part_id;
        let entry_valid_prefix = Arc::clone(&entry.valid_prefix);
        let target = Self::adopt_warm_target(adopt_target, query.sem_len, query.limit_ceiling);
        self.adopt_warm_entry(st, entry, target)?;
        self.activate(&st.slot)?;
        let cid = st.slot.inner.borrow().credit_id;
        self.materialize_resident_part(entry_part_id, &entry_valid_prefix, anchor.full_blocks)?;
        self.park_telemetry
            .set_restore_skip_blocks(Some(anchor.full_blocks));
        let semantic_n = if query.allow_exact {
            self.step
                .restore_semantic_anchor_exact(&mut st.core, query.prompt, query.limit)
        } else {
            self.step
                .restore_semantic_anchor(&mut st.core, query.prompt, query.limit)
        }
        .inspect_err(|_| {
            let _ = self.park_telemetry.take_restore_skip_blocks();
        })
        .inspect_err(|_| {
            self.release_progressive_credit(cid);
        })?;
        let _ = self.park_telemetry.take_restore_skip_blocks();
        if semantic_n > 0 {
            st.slot.inner.borrow_mut().valid_prefix = Arc::from(&query.prompt[..semantic_n]);
            self.advance_progressive_populated(cid, semantic_n)?;
        } else {
            self.reset(st)?;
        }
        self.last_restore_semantic = true;
        Ok(semantic_n)
    }

    fn try_adopt_warm_prefix(
        &mut self,
        st: &mut PooledSession<E::Part>,
        pending_target: Option<usize>,
        query: &RestoreQuery<'_>,
    ) -> Result<Option<usize>> {
        if self.effective_park_mode() != SessionParkMode::Auto
            || self.single
            || self.warm_idle.is_empty()
            || query.limit == 0
        {
            return Ok(None);
        }
        let best_exact = self.find_warm_exact_match(query.prompt, query.limit);
        let adopt_target = pending_target.or_else(|| {
            (!self.single)
                .then(|| self.held_cells(st))
                .filter(|&c| c > 0)
        });
        if let Some((exact_idx, exact_len)) = best_exact
            && exact_len >= query.sem_len
            && exact_len >= query.legacy_len
        {
            return self
                .adopt_warm_exact(st, exact_idx, exact_len, adopt_target, query.limit_ceiling)
                .map(Some);
        }
        if PartHost::semantic_anchors_armed(&self.step)
            && query.sem_len > 0
            && query.sem_len >= query.legacy_len
            && let Some(anchor) = query.best_anchor
            && let Some(widx) = self.find_warm_semantic_match(anchor)
        {
            return self
                .adopt_warm_semantic(st, widx, anchor, adopt_target, query)
                .map(Some);
        }
        Ok(None)
    }

    fn prepare_cold_restore_slot(
        &mut self,
        st: &mut PooledSession<E::Part>,
        pending_target: Option<usize>,
        query: &RestoreQuery<'_>,
    ) -> Result<()> {
        let target = if let Some(target) = pending_target {
            Some(target)
        } else if !self.single
            && !self
                .resident
                .as_ref()
                .is_some_and(|resident| Rc::ptr_eq(resident, &st.slot))
            && st.slot.inner.borrow().part.is_none()
        {
            Some(
                query
                    .prompt
                    .len()
                    .max(query.sem_len)
                    .max(query.legacy_len)
                    .saturating_add(1)
                    .max(INITIAL_CELLS)
                    .min(query.limit_ceiling),
            )
        } else {
            None
        };
        if let Some(target) = target {
            if self.step.progressive_kv().is_some() {
                self.ensure_progressive_lease_target(
                    query.credit_id,
                    target,
                    query.prompt.len().min(target),
                )?;
            }
            self.resize(st, target)?;
            self.reset(st)?;
        }
        Ok(())
    }

    fn try_restore_semantic_or_skip(
        &mut self,
        st: &mut PooledSession<E::Part>,
        query: &RestoreQuery<'_>,
    ) -> Result<Option<usize>> {
        let use_semantic = query.park_store_armed
            && ((query.sem_len > 0 && query.sem_len >= query.legacy_len)
                || (query.legacy_len == 0 && PartHost::session_parking_armed(&self.step)));
        if use_semantic {
            self.ensure_restore_capacity(st, query.sem_len, query.limit_ceiling)?;
            self.reclaim_idle_for_cow_tokens(query.sem_len, 0)?;
            self.activate(&st.slot)?;
            if let Some(owner_id) = query.best_anchor.and_then(|a| a.vram_owner_slot) {
                self.materialize_owner_anywhere(owner_id)?;
                self.activate(&st.slot)?;
            }
            let semantic_n = if query.allow_exact {
                self.step
                    .restore_semantic_anchor_exact(&mut st.core, query.prompt, query.limit)
            } else {
                self.step
                    .restore_semantic_anchor(&mut st.core, query.prompt, query.limit)
            }
            .inspect_err(|_| {
                self.release_progressive_credit(query.credit_id);
            })?;
            if semantic_n > 0 {
                st.slot.inner.borrow_mut().valid_prefix = Arc::from(&query.prompt[..semantic_n]);
                self.advance_progressive_populated(query.credit_id, semantic_n)?;
            }
            if semantic_n > 0
                || (PartHost::session_parking_armed(&self.step)
                    && !ExecutorOps::has_disk_tier(&self.step)
                    && query.legacy_len == 0)
            {
                self.last_restore_semantic = true;
                return Ok(Some(semantic_n));
            }
            return Ok(None);
        }
        self.activate(&st.slot)?;
        if query.park_store_armed {
            if query.sem_len == 0 {
                let _ = self.step.restore_semantic_anchor(
                    &mut st.core,
                    &query.prompt[..1.min(query.prompt.len())],
                    0,
                );
            }
            if query.legacy_len == 0
                && !ExecutorOps::has_disk_tier(&self.step)
                && ExecutorOps::prefix_report(&self.step).is_none()
            {
                self.last_restore_semantic = true;
                return Ok(Some(0));
            }
        }
        Ok(None)
    }

    fn restore_prefix_with_limit(
        &mut self,
        st: &mut PooledSession<E::Part>,
        prompt: &[u32],
        tip_limit: Option<usize>,
        allow_exact: bool,
    ) -> Result<usize> {
        let base_cap = if allow_exact {
            prompt.len()
        } else {
            prompt.len().saturating_sub(1)
        };
        let limit = base_cap.min(tip_limit.unwrap_or(usize::MAX));
        let limit_ceiling = if self.step.progressive_kv().is_some() {
            self.max_pool_ceiling
        } else {
            self.ceiling
        };
        let credit_id = st.slot.inner.borrow().credit_id;
        let pending_target = st.slot.inner.borrow_mut().pending_target_cells.take();
        let park_store_armed = self.host_tier_armed();
        let (legacy_len, best_anchor) =
            self.restore_prefix_match_candidates(prompt, limit, park_store_armed, allow_exact);
        let warm_sem_len = best_anchor.as_ref().map_or(0, |a| a.key.len());
        let warm_query = RestoreQuery {
            prompt,
            limit,
            limit_ceiling,
            credit_id,
            park_store_armed,
            allow_exact,
            legacy_len,
            sem_len: warm_sem_len,
            best_anchor: best_anchor.as_ref(),
        };
        if let Some(restored) = self.try_adopt_warm_prefix(st, pending_target, &warm_query)? {
            return Ok(restored);
        }
        let sem_len = if park_store_armed && limit > 0 {
            best_anchor
                .as_ref()
                .map(|a| a.key.len())
                .unwrap_or_else(|| {
                    if allow_exact {
                        self.step.peek_semantic_anchor_len_exact(prompt, limit)
                    } else {
                        self.step.peek_semantic_anchor_len(prompt, limit)
                    }
                })
        } else {
            0
        };
        let query = RestoreQuery {
            sem_len,
            ..warm_query
        };
        self.prepare_cold_restore_slot(st, pending_target, &query)?;
        if let Some(restored) = self.try_restore_semantic_or_skip(st, &query)? {
            return Ok(restored);
        }
        if legacy_len > 0 {
            self.ensure_restore_capacity(st, legacy_len, limit_ceiling)?;
            self.reclaim_idle_for_cow_tokens(legacy_len, 0)?;
            self.activate(&st.slot)?;
        }
        self.last_restore_semantic = false;
        let legacy_tip = if allow_exact {
            Some(prompt.len().saturating_sub(1).min(limit))
        } else {
            tip_limit
        };
        let restored = match legacy_tip {
            Some(tip) => {
                ExecutorOps::restore_prefix_under(&mut self.step, &mut st.core, prompt, tip)
            }
            None => ExecutorOps::restore_prefix(&mut self.step, &mut st.core, prompt),
        }
        .inspect_err(|_| {
            self.release_progressive_credit(credit_id);
        })?;
        if restored > 0 {
            self.advance_progressive_populated(credit_id, restored)?;
        }
        Ok(restored)
    }

    fn new_session_inner(&mut self) -> Result<PooledSession<E::Part>> {
        self.reclaim();
        let cells = INITIAL_CELLS.min(self.ceiling);
        let min_vram = self.step.part_bytes_at(cells).saturating_mul(2);
        let extra_rec = self.next_recurrent_credit_cells_for_new_slot();
        self.reclaim_idle_for_demand(cells.saturating_add(extra_rec), min_vram)?;
        self.rebalance_recurrent_credits();
        if self.single {
            // The step runs one session: a dropped one hands its planes to the next.
            if self.resident.is_some() {
                return Err(EngError::MemoryPlan(format!(
                    "{}: this step serves one session and it is busy",
                    E::LABEL
                )));
            }
            let lease = self
                .pool
                .lease_for(INITIAL_CELLS.min(self.ceiling), self.ceiling)?;
            let credit_id = next_serial();
            let slot = Rc::new(SeqSlot {
                inner: RefCell::new(SlotInner {
                    credit_id,
                    part_id: next_serial(),
                    part: None,
                    lease,
                    recurrent_credit: None,
                    idle: false,
                    pending_target_cells: None,
                    valid_prefix: Arc::from([]),
                    pressure_refused_at: None,
                    turn_forward_steer: None,
                    crossed: false,
                }),
            });
            self.track_live_slot(&slot);
            self.track_credit_slot(credit_id, &slot);
            self.resident = Some(Rc::clone(&slot));
            return Ok(PooledSession {
                core: DecodeSession::default(),
                slot,
                serial: next_serial(),
            });
        }
        let credit_id = next_serial();
        let extra_rec_now = self.next_recurrent_credit_cells_for_new_slot();
        let needed_cells = cells.saturating_add(extra_rec_now);
        if self.pool.free() < needed_cells && self.step.progressive_kv().is_some() {
            self.reserve_progressive_turn(credit_id, 0, needed_cells)?;
        }
        let recurrent_credit = loop {
            self.rebalance_recurrent_credits();
            match self.try_acquire_recurrent_credit() {
                Ok(cred) => break cred,
                Err(EngError::MemoryPlan(_)) if self.reclaim_one_idle_or_warm_for_pressure()? => {}
                Err(error) => {
                    self.release_progressive_credit(credit_id);
                    if !self.waiting.replace(true) {
                        eprintln!(
                            "{}: a request waits for a session: the pool holds {} of {} cells \
                             free and the live sessions hold the rest; it runs when one finishes",
                            E::LABEL,
                            self.pool.free(),
                            self.pool.total()
                        );
                    }
                    return Err(error);
                }
            }
        };
        let lease = loop {
            match self.pool.lease_for(cells, self.ceiling) {
                Ok(lease) => break lease,
                Err(EngError::MemoryPlan(_)) if self.reclaim_one_idle_or_warm_for_pressure()? => {}
                Err(error) => {
                    drop(recurrent_credit);
                    self.rebalance_recurrent_credits();
                    self.release_progressive_credit(credit_id);
                    if !self.waiting.replace(true) {
                        eprintln!(
                            "{}: a request waits for a session: the pool holds {} of {} cells \
                             free and the live sessions hold the rest; it runs when one finishes",
                            E::LABEL,
                            self.pool.free(),
                            self.pool.total()
                        );
                    }
                    return Err(error);
                }
            }
        };
        self.waiting.set(false);
        let part = loop {
            match self.step.new_part(cells) {
                Ok(part) => break part,
                Err(EngError::MemoryPlan(_)) if self.reclaim_one_idle_or_warm_for_pressure()? => {}
                Err(error) => {
                    drop(lease);
                    drop(recurrent_credit);
                    self.rebalance_recurrent_credits();
                    self.release_progressive_credit(credit_id);
                    return Err(error);
                }
            }
        };
        let session = PooledSession {
            core: DecodeSession::default(),
            serial: next_serial(),
            slot: Rc::new(SeqSlot {
                inner: RefCell::new(SlotInner {
                    credit_id,
                    part_id: next_serial(),
                    part: Some(part),
                    lease,
                    recurrent_credit,
                    idle: false,
                    pending_target_cells: None,
                    valid_prefix: Arc::from([]),
                    pressure_refused_at: None,
                    turn_forward_steer: None,
                    crossed: false,
                }),
            }),
        };
        self.track_live_slot(&session.slot);
        self.track_credit_slot(credit_id, &session.slot);
        // The free VRAM with this many sessions live: one reading when the count is a new most.
        let live = Arc::strong_count(&self.pool).saturating_sub(1);
        let step = &self.step;
        if let Some(line) = self
            .marks
            .sample_sessions(live, std::time::Instant::now(), || step.free_device_bytes())
        {
            eprintln!("{}: {line}", E::LABEL);
        }
        Ok(session)
    }

    fn has_expired_warm_idle(&self, now: Instant) -> bool {
        self.effective_park_mode() == SessionParkMode::Auto
            && self.warm_idle.iter().any(|e| {
                !e.crossed && now.saturating_duration_since(e.idle_since) >= self.idle_timeout
            })
    }

    fn max_single_session_cells(&self) -> usize {
        let ceiling = if self.step.progressive_kv().is_some() {
            self.max_pool_ceiling.max(self.ceiling)
        } else {
            self.ceiling
        };
        if ceiling == 0 {
            return 0;
        }
        if self.single {
            return ceiling;
        }
        let Some(free) = self.free_device_bytes() else {
            return ceiling;
        };
        let initial = INITIAL_CELLS.min(ceiling);
        let mut held_bytes = self.step.part_bytes_at(self.step.context_cells());
        if let Some(idle) = &self.idle {
            held_bytes = held_bytes.saturating_add(self.step.part_bytes_at(E::part_cells(idle)));
        }
        for weak in &self.live_slots {
            if let Some(slot) = weak.upgrade()
                && let Some(part) = slot.inner.borrow().part.as_ref()
            {
                held_bytes =
                    held_bytes.saturating_add(self.step.part_bytes_at(E::part_cells(part)));
            }
        }
        for entry in &self.warm_idle {
            held_bytes =
                held_bytes.saturating_add(self.step.part_bytes_at(E::part_cells(&entry.part)));
        }
        // Ground single-session physical capacity strictly in authoritative free + held device
        // VRAM (never treating speculative reclaimable MoE expert headroom as guaranteed free
        // capacity).
        let usable = free
            .saturating_add(held_bytes)
            .saturating_sub(self.step.part_bytes_at(initial));
        if self.step.part_bytes_at(1) > usable {
            return 0;
        }
        if self.step.part_bytes_at(ceiling) <= usable {
            return ceiling;
        }
        let mut lo = 1usize;
        let mut hi = ceiling;
        while lo < hi {
            let mid = lo + (hi - lo).div_ceil(2);
            if self.step.part_bytes_at(mid) <= usable {
                lo = mid;
            } else {
                hi = mid - 1;
            }
        }
        lo
    }

    fn slot_holds_physical_backing(&self, slot: &Rc<SeqSlot<E::Part>>) -> bool {
        self.resident
            .as_ref()
            .is_some_and(|resident| Rc::ptr_eq(resident, slot))
            || slot.inner.borrow().part.is_some()
            || slot.inner.borrow().lease.cells() > 0
    }

    /// Whether the step holds `session`'s part or its slot keeps one.
    fn session_has_part(&self, session: &PooledSession<E::Part>) -> bool {
        self.resident
            .as_ref()
            .is_some_and(|resident| Rc::ptr_eq(resident, &session.slot))
            || session.slot.inner.borrow().part.is_some()
    }

    #[cfg(test)]
    fn session_lease_cells(&self, session: &PooledSession<E::Part>) -> usize {
        session.slot.inner.borrow().lease.cells()
    }

    // A turn keeps the warm state of the step only when a prefix boundary can adopt it. A step
    // whose forward failed holds no warm state: the marker of the failure stays set until a reset
    // or a restore clears it (#662), so such a turn is not warm for either caller.
    fn preserves_warm_for_prefix(&self, has_prefix_boundary: bool) -> bool {
        self.effective_park_mode() == SessionParkMode::Auto
            && !self.single
            && !self.warm_idle.is_empty()
            && has_prefix_boundary
            && !self.step.forward_failed()
    }

    fn compute_cell_room_for_slot(
        &self,
        slot: &Rc<SeqSlot<E::Part>>,
        credit_id: u64,
        slot_needs_rec: bool,
    ) -> (CellRoom, usize) {
        let warm_cells: usize = self
            .warm_idle
            .iter()
            .filter(|e| !e.crossed)
            .map(|e| e.lease.cells().saturating_add(e.recurrent_credit_cells()))
            .sum();
        let idle_cells = self.idle_slot_cells_excluding(slot);
        let rec_overhead = if slot_needs_rec {
            self.next_recurrent_credit_cells_for_new_slot()
        } else {
            0
        };
        let mut room = CellRoom {
            reachable: slot
                .inner
                .borrow()
                .lease
                .reachable()
                .saturating_add(warm_cells)
                .saturating_add(idle_cells)
                .saturating_sub(rec_overhead),
            ceiling: self.ceiling,
            share: INITIAL_CELLS,
        };
        // Expand `room` against `StepProgressiveKvCoordinator` FIRST so bursts that fit in free
        // VRAM + progressive KV (and Honeycomb warm_idle parking) do not prematurely trigger MoE
        // expert eviction merely because `self.ceiling == base_pool_total`.
        if let Some(coord) = self.step.progressive_kv() {
            let logical = coord.logical_max_tokens().min(self.max_pool_ceiling);
            let (cur_pop, cur_cred) = coord.session_state(credit_id);
            let reclaimable_other = self.reclaimable_progressive_credits(credit_id);
            let other_outstanding = coord
                .outstanding_credits()
                .saturating_sub(cur_pop.saturating_add(cur_cred))
                .saturating_sub(reclaimable_other);
            let prog_avail = logical.saturating_sub(other_outstanding);
            let pool_expandable = logical.saturating_sub(self.pool.total());
            room.reachable = room
                .reachable
                .saturating_add(pool_expandable)
                .min(prog_avail);
            room.ceiling = logical;
        }
        (room, rec_overhead)
    }

    fn prepare_progressive_turn_for_reset(
        &mut self,
        slot: &Rc<SeqSlot<E::Part>>,
        credit_id: u64,
        cells: usize,
        prompt_tokens: usize,
        completion_limit: Option<u32>,
        has_prefix_boundary: bool,
    ) -> Result<()> {
        // Reclaim cheaper Honeycomb `warm_idle` / idle GPU parts BEFORE progressive KV growth
        // checks physical VRAM, avoiding unnecessary expert eviction when idle KV reclamation
        // already covers the request's physical KV planes + overhead floor. Preserve `warm_idle`
        // intact when `has_prefix_boundary` is eligible for zero-copy adoption right below.
        let preserve_warm_for_prefix = self.preserves_warm_for_prefix(has_prefix_boundary);
        if !preserve_warm_for_prefix {
            let held = slot.inner.borrow().lease.cells();
            let part_bytes = self.step.part_bytes_at(cells);
            let recorded_kv_credit = self.recorded_kv_credit_bytes_for_slot(slot);
            let effective_floor = crate::family::mem::DEVICE
                .runtime_overhead_floor
                .saturating_add(
                    self.protected_device_outstanding_commitments(part_bytes, recorded_kv_credit),
                );
            if self
                .free_device_bytes()
                .is_some_and(|free| free < part_bytes.saturating_add(effective_floor))
            {
                self.reclaim_idle_kv_only_with_credit(
                    cells.saturating_sub(held),
                    part_bytes,
                    recorded_kv_credit,
                    0,
                )?;
            }
        }
        // Reserve physical KV capacity and run expert cache contraction BEFORE committing
        // cells from `CellPool`.
        let res = self.reserve_progressive_turn(
            credit_id,
            0,
            Self::sizing_turn_credit(preserve_warm_for_prefix, slot, cells),
        );
        self.map_alloc_err(res)?;
        let est_decode = completion_limit.map_or(INITIAL_CELLS, |c| c as usize);
        let _ = self.step_phase_turn(WorkloadTurn {
            fresh_prefill_tokens: prompt_tokens,
            decode_tokens: est_decode,
            cold_storage: ExecutorOps::has_disk_tier(&self.step),
        })?;
        Ok(())
    }

    fn rollback_progressive_credit_after_failure(
        &mut self,
        slot: &Rc<SeqSlot<E::Part>>,
        credit_id: u64,
    ) {
        if !self.slot_holds_physical_backing(slot) {
            self.release_progressive_credit(credit_id);
        } else {
            let held = slot.inner.borrow().lease.cells();
            // The failure path cannot return a second refusal. The credit is not re-reserved,
            // the session's next ask re-derives it, and the refusal is reported.
            if let Err(err) = self.reserve_progressive_turn(credit_id, 0, held) {
                tracing::warn!(
                    operation = "progressive_kv_credit_rollback",
                    family = E::LABEL,
                    resource = "kv_cache",
                    cells = held,
                    outcome = "turn_credit_not_reserved",
                    crossed = self.crossed_any,
                    reason = %err.describe(),
                    "progressive KV turn credit was not re-reserved after a failed step"
                );
            }
        }
    }
    fn can_batch_sessions(&self, sessions: &[&mut PooledSession<E::Part>]) -> bool {
        let mut includes_active = false;
        let mut borrows = Vec::with_capacity(sessions.len());
        for s in sessions {
            if self
                .resident
                .as_ref()
                .is_some_and(|r| Rc::ptr_eq(r, &s.slot))
            {
                includes_active = true;
            } else {
                borrows.push(s.slot.inner.borrow());
            }
        }
        let mut refs = Vec::with_capacity(borrows.len());
        for inner in &borrows {
            if let Some(part) = inner.part.as_ref() {
                refs.push(part);
            } else {
                return false;
            }
        }
        self.step.parts_can_batch_together(&refs, includes_active)
    }
}

impl<E: PartHost> ExecutorOps for PooledSessions<E> {
    type Session = PooledSession<E::Part>;

    // One session is scored through the pool's own reset and activation: the session's slot is
    // leased for the call, and peers keep their parts because scoring runs on the shared step
    // only while that one slot is active.
    #[cfg(any(
        all(feature = "native-mlx", target_os = "macos", target_arch = "aarch64"),
        all(feature = "native-cuda", target_os = "linux")
    ))]
    crate::family::executor::impl_serial_score!(PooledSession<E::Part>, |this, st, req, cancel| {
        let total = req.prompt.len().saturating_add(req.continuation.len());
        this.make_room(st, total)?;
        // A score call is its own turn and asks for no effort: nothing an earlier turn left on
        // the slot applies to it.
        st.slot.inner.borrow_mut().turn_forward_steer = None;
        this.activate(&st.slot)?;
        let vocab = this.sampler_vocab;
        let out = crate::family::executor::score_serial_rows(
            &mut RowStep(&mut this.step),
            req,
            cancel,
            vocab,
        );
        // Scoring leaves the step holding the prompt rows. Clear the session before it returns to
        // the worker, so the next job cannot inherit rows its history does not name.
        let reset = this.reset(st);
        match out {
            Ok(output) => reset.map(|()| output),
            Err(error) => match reset {
                Ok(()) => Err(error),
                Err(reset_err) => {
                    tracing::error!(
                        score_error = ?error,
                        reset_error = ?reset_err,
                        "{}: pooled score failed and cleanup reset also failed",
                        E::LABEL,
                    );
                    Err(EngError::Backend {
                        operation: "pooled score reset",
                        message: format!("{error:?}; cleanup reset failed: {reset_err:?}"),
                    })
                }
            },
        }
    });

    #[cfg(not(any(
        all(feature = "native-mlx", target_os = "macos", target_arch = "aarch64"),
        all(feature = "native-cuda", target_os = "linux")
    )))]
    fn supports_score(&self) -> bool {
        false
    }

    /// The wrapper adds pooling, not constraint enforcement: report the wrapped host's own answer.
    fn enforces_output_constraints(&self) -> bool {
        ExecutorOps::enforces_output_constraints(&self.step)
    }

    fn max_seqs(&self) -> usize {
        self.max_seqs
    }

    fn set_tenant_scope(&mut self, scope: Option<&str>) {
        self.current_tenant_scope =
            crate::family::step::chunk_identity::optional_tenant_scope_digest(scope);
        ExecutorOps::set_tenant_scope(&mut self.step, scope);
    }

    fn resolve_forward_steer_effort(
        &self,
        effort: Option<crate::tokenizer::ReasoningEffort>,
    ) -> Result<Option<(f32, bool)>> {
        TokenStepper::resolve_forward_steer_effort(&self.step, effort)
    }

    /// Records the request's reasoning effort for the turn of `st` and applies it to the part the
    /// slot runs. A warm session's slot has no part until the turn's adoption: the effort waits on
    /// the slot, and the adoption applies it. A turn that starts later drops what it finds.
    fn set_reasoning_effort(
        &mut self,
        st: &mut PooledSession<E::Part>,
        effort: Option<crate::tokenizer::ReasoningEffort>,
    ) -> Result<()> {
        let has_part = self.session_has_part(st);
        st.slot.inner.borrow_mut().turn_forward_steer = Some(effort);
        if !has_part {
            return Ok(());
        }
        if self
            .resident
            .as_ref()
            .is_some_and(|resident| Rc::ptr_eq(resident, &st.slot))
        {
            // The part the step already holds gets the effort here; `activate` applies it to a
            // part it swaps in.
            self.apply_turn_effort(&st.slot)
        } else {
            self.activate(&st.slot)
        }
    }

    fn apply_cassette(
        &mut self,
        op: &crate::family::step::cassette::CassetteSelectOp,
    ) -> crate::family::step::cassette::CassetteApplyOutcome {
        let outcome = ExecutorOps::apply_cassette(&mut self.step, op);
        if outcome.invalidated {
            for entry in &mut self.warm_idle {
                E::invalidate_part_graphs(&mut entry.part);
                entry.exact_history = None;
                entry.valid_prefix = Arc::from([]);
            }
            if let Some(idle) = self.idle.as_mut() {
                E::invalidate_part_graphs(idle);
            }
        }
        outcome
    }

    /// The pool must hold a first lease, and the device must hold the planes with room to spare.
    fn can_admit_session(&self) -> bool {
        if self.single {
            // The one session's planes are free when nobody holds them (a failed admission
            // cleared them) or the holder was dropped.
            return self.resident.is_none() || self.orphaned();
        }
        // A dropped session's cells come back at the next admission.
        let initial = INITIAL_CELLS.min(self.ceiling);
        let extra_rec = if self.orphaned() {
            0
        } else {
            self.next_recurrent_credit_cells_for_new_slot()
        };
        let required_cells = initial.saturating_add(extra_rec);
        let (reclaim_cells, reclaim_vram) = self.reclaimable_idle_slots();
        let base_cells_ok =
            self.pool.free().saturating_add(reclaim_cells) >= required_cells || self.orphaned();
        let per_session = self.step.part_bytes_at(initial);
        let need_vram = per_session.saturating_mul(2);
        let base_vram_ok = self
            .free_device_bytes()
            .is_none_or(|free| free.saturating_add(reclaim_vram) >= need_vram);
        if base_cells_ok && base_vram_ok {
            return true;
        }
        if let Some(coord) = self.step.progressive_kv() {
            let prog_expand = coord.logical_max_tokens().saturating_sub(self.pool.total());
            let prog_cells_ok = self
                .pool
                .free()
                .saturating_add(reclaim_cells)
                .saturating_add(prog_expand)
                >= required_cells
                && coord.outstanding_credits().saturating_add(required_cells)
                    <= coord.logical_max_tokens();
            if prog_cells_ok && base_vram_ok {
                return true;
            }
        }
        let (evict_cells, evict_vram) = self.step.moe_evict_reclaimable();
        if evict_cells == 0 && evict_vram == 0 {
            return false;
        }
        let cells_ok = self
            .pool
            .free()
            .saturating_add(reclaim_cells)
            .saturating_add(evict_cells)
            >= required_cells
            || self.orphaned();
        let vram_ok = self.free_device_bytes().is_none_or(|free| {
            free.saturating_add(reclaim_vram).saturating_add(evict_vram) >= need_vram
        });
        if !cells_ok || !vram_ok {
            return false;
        }
        let cell_deficit =
            required_cells.saturating_sub(self.pool.free().saturating_add(reclaim_cells));
        let cell_deficit_bytes = self
            .step
            .part_bytes_at(cell_deficit)
            .saturating_sub(self.step.part_bytes_at(0));
        let vram_deficit_bytes = self.free_device_bytes().map_or(0, |free| {
            need_vram.saturating_sub(free.saturating_add(reclaim_vram))
        });
        let deficit_bytes = cell_deficit_bytes.max(vram_deficit_bytes);
        let protected_commitments = self.protected_device_outstanding_commitments(need_vram, 0);
        self.step
            .assess_reclaim_for_demand(deficit_bytes, protected_commitments, false)
            .is_feasible()
    }

    /// Prefix entries live in host memory and the sessions on the device: dropping an entry does
    /// not make room for a session.
    fn eviction_frees_session_memory(&self) -> bool {
        false
    }

    fn batch_policy(&self) -> BatchPolicy {
        BatchPolicy::default()
    }

    fn new_session(&mut self) -> Result<PooledSession<E::Part>> {
        let res = self.new_session_inner();
        self.sync_allocated_cells();
        self.map_alloc_err(res)
    }

    fn check_prompt(&self, prompt_tokens: usize) -> Result<()> {
        let limit = if self.step.progressive_kv().is_some() {
            self.max_pool_ceiling
        } else {
            self.ceiling
        };
        crate::family::session::check_prompt(prompt_tokens, limit)
    }

    fn prefix_limits(&self) -> StoreLimits {
        ExecutorOps::prefix_limits(&self.step)
    }

    fn history<'s>(&self, st: &'s PooledSession<E::Part>) -> &'s [u32] {
        st.core.history()
    }

    fn reset(&mut self, st: &mut PooledSession<E::Part>) -> Result<()> {
        st.slot.inner.borrow_mut().pending_target_cells = None;
        let missing_part = !self.single
            && !self
                .resident
                .as_ref()
                .is_some_and(|resident| Rc::ptr_eq(resident, &st.slot))
            && st.slot.inner.borrow().part.is_none();
        if missing_part {
            let small = INITIAL_CELLS.min(self.ceiling);
            self.resize(st, small)?;
        }
        self.materialize_slot_if_needed(&st.slot, 0)?;
        self.activate(&st.slot)?;
        st.slot.inner.borrow_mut().valid_prefix = Arc::from([]);
        ExecutorOps::reset(&mut self.step, &mut st.core)
    }

    /// Sizes the session's cells to the request, leased from the pool: the prompt tokens and a
    /// little room, whatever generation limit the request names. The session grows from there as it
    /// decodes. A pool that cannot fund the prompt yet refuses with a memory-plan error. Then the
    /// worker queues the request until a session lets go. This runs before any prefix restore.
    fn reset_for_request(
        &mut self,
        st: &mut PooledSession<E::Part>,
        prompt_tokens: usize,
        completion_limit: Option<u32>,
        has_prefix_boundary: bool,
    ) -> Result<()> {
        self.last_restore_semantic = PartHost::session_parking_armed(&self.step);
        // A new turn starts with no effort of its own until it sets one.
        st.slot.inner.borrow_mut().turn_forward_steer = None;
        self.reclaim();
        st.slot.inner.borrow_mut().idle = false;
        if self.effective_park_mode() == SessionParkMode::Eager {
            self.reclaim_idle_for_demand(0, 0)?;
        }
        let slot_needs_rec = !self.single
            && self.recurrent_backed_sessions.is_some()
            && st.slot.inner.borrow().recurrent_credit.is_none()
            && st.slot.inner.borrow().part.is_none()
            && !self
                .resident
                .as_ref()
                .is_some_and(|resident| Rc::ptr_eq(resident, &st.slot));
        let request = CellRequest {
            prompt: prompt_tokens,
            completion: Some(admission_room(completion_limit)),
        };
        let credit_id = st.slot.inner.borrow().credit_id;
        let (mut room, rec_overhead) =
            self.compute_cell_room_for_slot(&st.slot, credit_id, slot_needs_rec);
        // If current reachable cells (or current ceiling) still cannot fit the request (e.g.
        // fixed-ceiling non-progressive mode or saturated progressive logical ceiling) and
        // physical MoE eviction can unlock additional KV cells, run demand-driven reclamation
        // BEFORE `session_cells_or_queue` refuses the request.
        let min_needed = request.prompt.saturating_add(1);
        if !self.single
            && (room.reachable < min_needed || room.ceiling < min_needed)
            && (self.step.moe_evict_reclaimable().0 > 0 || self.step.progressive_kv().is_some())
        {
            let held = st.slot.inner.borrow().lease.cells();
            let target = request
                .prompt
                .saturating_add(request.completion.map_or(1, |c| c as usize))
                .min(self.max_pool_ceiling);
            let need_more = target.saturating_sub(held).saturating_add(rec_overhead);
            let need_bytes = self.step.part_bytes_at(target);
            let recorded_kv_credit = self.recorded_kv_credit_bytes_for_slot(&st.slot);
            self.reclaim_idle_for_demand_with_credit(need_more, need_bytes, recorded_kv_credit)?;
            self.rebalance_recurrent_credits();
            (room, _) = self.compute_cell_room_for_slot(&st.slot, credit_id, slot_needs_rec);
        }
        let cells = self.map_alloc_err(session_cells_or_queue(request, room))?;
        if self.step.progressive_kv().is_some() {
            self.prepare_progressive_turn_for_reset(
                &st.slot,
                credit_id,
                cells,
                prompt_tokens,
                completion_limit,
                has_prefix_boundary,
            )?;
        }
        // The warm branch keeps the state of the step for a prefix restore. A failed forward is
        // not warm (`preserves_warm_for_prefix`), so its turn takes the reset of any other turn.
        if self.preserves_warm_for_prefix(has_prefix_boundary) {
            st.core = DecodeSession::default();
            st.slot.inner.borrow_mut().pending_target_cells = Some(cells);
            self.sync_allocated_cells();
            return Ok(());
        }
        let least_cap = if self.step.progressive_kv().is_some() {
            self.max_pool_ceiling
        } else {
            self.ceiling
        };
        let least = min_session_cells(prompt_tokens, completion_limit, least_cap).unwrap_or(cells);
        if let Err(err) = self.resize_for_request(st, cells, least) {
            self.rollback_progressive_credit_after_failure(&st.slot, credit_id);
            return Err(err);
        }
        let actual_leased = st.slot.inner.borrow().lease.cells();
        if self.step.progressive_kv().is_some() && actual_leased < cells {
            // The reset below activates the slot, which repairs first and surfaces a refusal of
            // this reservation, so the refusal needs no receipt here.
            let _ = self.reserve_progressive_turn(credit_id, 0, actual_leased);
        }
        if let Err(err) = self.reset(st) {
            self.rollback_progressive_credit_after_failure(&st.slot, credit_id);
            return Err(err);
        }
        Ok(())
    }

    fn prefill(&mut self, st: &mut PooledSession<E::Part>, toks: &[u32]) -> Result<()> {
        self.ensure_sized_if_pending(st)?;
        // A prompt that leaves no room to generate is refused with the structured error the
        // server answers with; only then does the session ask the pool for room: one more cell
        // than its tokens.
        let total = st.core.history().len() + toks.len();
        let limit = if self.step.progressive_kv().is_some() {
            self.max_pool_ceiling
        } else {
            self.ceiling
        };
        crate::family::session::check_prompt(total, limit)?;
        self.make_room(st, total + 1)?;
        self.reclaim_idle_for_cow_tokens(toks.len(), st.core.history().len())?;
        self.activate(&st.slot)?;
        ExecutorOps::prefill(&mut self.step, &mut st.core, toks)?;
        let credit_id = st.slot.inner.borrow().credit_id;
        let res = self.advance_progressive_populated(credit_id, st.core.history().len());
        self.sync_allocated_cells();
        res
    }

    fn prefill_piece(&self) -> Option<usize> {
        ExecutorOps::prefill_piece(&self.step)
    }

    fn decode(
        &mut self,
        st: &mut PooledSession<E::Part>,
        generation: &mut GenerationState,
    ) -> Result<DecodeBatch> {
        self.ensure_sized_if_pending(st)?;
        // The pending token takes the position after the ones fed; add any pending phase-transition rows.
        let trans_extra = generation
            .pending_answer_transition()
            .map_or(0, |t| t.len());
        self.make_room(st, st.core.history().len().saturating_add(trans_extra))?;
        self.reclaim_idle_for_cow_tokens(trans_extra.max(1), st.core.history().len())?;
        self.activate(&st.slot)?;
        self.step.before_decode();
        // The session ends at the cells one session can reach, not at the cells it holds now:
        // it grows before the step that needs more.
        let context_limit = if self.step.progressive_kv().is_some() {
            self.max_pool_ceiling
        } else {
            self.ceiling
        };
        let limits = Limits {
            eos: &self.eos,
            sampler_vocab: self.sampler_vocab,
            context_limit,
        };
        let batch = st
            .core
            .decode(&mut RowStep(&mut self.step), generation, &limits);
        let finished = match &batch {
            Ok(batch) => match batch.finish {
                Some(crate::tokenizer::DecodeFinish::Cancelled) => Some(true),
                Some(_) => Some(false),
                None => None,
            },
            Err(_) => Some(true),
        };
        let batch = match batch {
            Ok(batch) => {
                let credit_id = st.slot.inner.borrow().credit_id;
                match self.advance_progressive_populated(credit_id, st.core.history().len()) {
                    Ok(()) => {
                        self.sync_allocated_cells();
                        Ok(batch)
                    }
                    Err(error) => Err(error),
                }
            }
            Err(error) => Err(error),
        };
        let aborted = match &batch {
            Err(_) => Some(true),
            Ok(_) => finished,
        };
        if let Some(aborted) = aborted {
            if self.single {
                TokenStepper::on_turn_end(&mut self.step, aborted);
            } else {
                self.publish_pooled_accounting();
            }
        }
        batch
    }

    /// A host with a batched body steps the window's rows through the shared window driver in exact
    /// direct-width chunks. Any other host runs the rows one after another on the shared step, each
    /// through the single-row decode. Either way a row's tokens are the ones the same request gets
    /// alone. A failed row is its own error. The step's state of that row is poisoned and the
    /// worker resets it.
    fn decode_window(
        &mut self,
        sessions: &mut [&mut PooledSession<E::Part>],
        generations: &mut [&mut GenerationState],
    ) -> Result<Vec<Result<DecodeBatch>>> {
        if sessions.is_empty()
            || sessions.len() != generations.len()
            || sessions.len() > self.max_seqs
        {
            return Err(EngError::BadRequest(
                "a decode window needs equal nonempty slices within max_seqs".into(),
            ));
        }
        for s in sessions.iter_mut() {
            self.ensure_sized_if_pending(s)?;
        }
        if self.step.batched() && self.can_batch_sessions(sessions) {
            let res = crate::family::window::decode_window(self, sessions, generations);
            self.sync_allocated_cells();
            let turn_end = match &res {
                Err(_) => Some(true),
                Ok(rows) => {
                    let failed = rows.iter().any(|row| row.is_err());
                    let finished = rows
                        .iter()
                        .any(|row| matches!(row, Ok(batch) if batch.finish.is_some()));
                    (failed || finished).then_some(failed)
                }
            };
            if let Some(aborted) = turn_end {
                if self.single {
                    TokenStepper::on_turn_end(&mut self.step, aborted);
                } else {
                    self.publish_pooled_accounting();
                }
            }
            return res;
        }
        Ok(sessions
            .iter_mut()
            .zip(generations.iter_mut())
            .map(|(session, generation)| self.decode(session, generation))
            .collect())
    }

    fn after_emit(&mut self) -> Result<()> {
        ExecutorOps::after_emit(&mut self.step)
    }

    fn boundary(&mut self, st: &mut PooledSession<E::Part>) {
        let credit_id = st.slot.inner.borrow().credit_id;
        // The hook cannot return a refusal. A refused finish leaves the coordinator at its
        // pre-operation snapshot. An earlier stage of the growth step may already have moved the
        // expert budget or given idle KV back, so the boundary goes on and reports the refusal.
        if let Err(err) = self.finish_progressive_turn(credit_id, st.core.history().len()) {
            tracing::warn!(
                operation = "progressive_kv_boundary",
                family = E::LABEL,
                resource = "kv_cache",
                outcome = "turn_finish_refused",
                crossed = self.crossed_any,
                reason = %err.describe(),
                "progressive KV turn finish refused at the request boundary"
            );
        }
        ExecutorOps::boundary(&mut self.step, &mut st.core);
        self.sync_allocated_cells();
    }

    fn background_pending(&self) -> bool {
        let now = Instant::now();
        ExecutorOps::background_pending(&self.step)
            || self.has_expired_warm_idle(now)
            || self
                .moe_restore_cooldown_remaining(now)
                .is_some_and(|rem| rem.is_zero())
            || self
                .progressive_kv_contraction_wait(now)
                .is_some_and(|rem| rem.is_zero())
    }

    fn next_background_wait(&self) -> Option<Duration> {
        let now = Instant::now();
        let step_wait = ExecutorOps::next_background_wait(&self.step);
        let warm_wait = if self.effective_park_mode() == SessionParkMode::Auto {
            self.warm_idle
                .iter()
                .filter(|e| !e.crossed)
                .map(|e| {
                    self.idle_timeout
                        .saturating_sub(now.saturating_duration_since(e.idle_since))
                })
                .min()
        } else {
            None
        };
        let restore_wait = self.moe_restore_cooldown_remaining(now);
        let kv_contract_wait = self.progressive_kv_contraction_wait(now);
        [step_wait, warm_wait, restore_wait, kv_contract_wait]
            .into_iter()
            .flatten()
            .min()
    }

    fn background_step(&mut self) {
        self.background_step_phase(crate::family::executor::BackgroundPhase::Idle);
    }

    fn background_step_phase(&mut self, phase: crate::family::executor::BackgroundPhase) {
        ExecutorOps::background_step_phase(&mut self.step, phase);
        if self.effective_park_mode() == SessionParkMode::Auto {
            let now = Instant::now();
            if let Some(idx) = self.warm_idle.iter().position(|e| {
                !e.crossed && now.saturating_duration_since(e.idle_since) >= self.idle_timeout
            }) {
                let _ = self.evict_one_warm_idle(idx, ParkReason::IdleTurnEnd);
            }
        }
        self.maybe_restore_experts_on_slack();
        if !self.step.has_evicted_experts()
            && self.warm_idle.is_empty()
            && self
                .kv_contraction_backoff_until
                .get()
                .is_none_or(|until| Instant::now() >= until)
        {
            self.maybe_contract_progressive_kv();
        }
    }

    fn background_drain(&mut self) {
        ExecutorOps::background_drain(&mut self.step);
    }

    fn has_disk_tier(&self) -> bool {
        ExecutorOps::has_disk_tier(&self.step)
    }

    fn aligned_tip_checkpoint_piece(&self) -> Option<usize> {
        ExecutorOps::aligned_tip_checkpoint_piece(&self.step)
    }

    fn prefix_lattice_piece(&self) -> Option<usize> {
        ExecutorOps::prefix_lattice_piece(&self.step)
    }

    fn score_prefix_fed_align(&self) -> Option<usize> {
        ExecutorOps::score_prefix_fed_align(&self.step)
    }

    fn prefix_store_active(&self) -> bool {
        ExecutorOps::prefix_store_active(&self.step)
    }

    fn prefix_block_spacing(&self) -> Option<usize> {
        ExecutorOps::prefix_block_spacing(&self.step)
    }

    fn evict_one_prefix_entry(&mut self, protect: Option<u64>) -> Option<u64> {
        ExecutorOps::evict_one_prefix_entry(&mut self.step, protect)
    }

    fn dormant_report(&self) -> Option<crate::sched::job::DormantReport> {
        ExecutorOps::dormant_report(&self.step)
    }

    fn moe_heat_report(&self) -> Option<crate::family::mem::moe_heat::MoeHeatReport> {
        ExecutorOps::moe_heat_report(&self.step)
    }

    fn moe_heat_counts(&self) -> Option<crate::family::mem::moe_heat::MoeHeatCountsSnapshot> {
        ExecutorOps::moe_heat_counts(&self.step)
    }

    fn moe_evict_report(&self) -> Option<crate::family::mem::moe_evict::MoeEvictReport> {
        ExecutorOps::moe_evict_report(&self.step)
    }

    fn numerical_terms(&self) -> Option<crate::family::execution_identity::NumericalTerms> {
        ExecutorOps::numerical_terms(&self.step)
    }

    fn residency_degradation(&self) -> Option<String> {
        ExecutorOps::residency_degradation(&self.step)
    }

    fn prefill_bank_report(&self) -> Option<crate::sched::job::PrefillBankReport> {
        ExecutorOps::prefill_bank_report(&self.step)
    }

    fn layer_visit_report(&self) -> Option<crate::sched::job::LayerVisitReport> {
        ExecutorOps::layer_visit_report(&self.step)
    }

    fn kv_dtype_label(&self) -> Option<String> {
        ExecutorOps::kv_dtype_label(&self.step)
    }

    fn kv_transform(&self) -> crate::family::kv_format::KvTransformMeta {
        ExecutorOps::kv_transform(&self.step)
    }

    fn save_prefix(
        &mut self,
        st: &PooledSession<E::Part>,
        key: &[u32],
        kind: SaveKind,
    ) -> Result<bool> {
        // The entry is exported from the part the step runs. Deferred save points (flushed on a
        // later tick after sibling sessions decoded) activate `st.slot` first so durable saves are
        // never silently dropped just because another session ran in between.
        let has_state = self.single
            || self
                .resident
                .as_ref()
                .is_some_and(|resident| Rc::ptr_eq(resident, &st.slot))
            || st.slot.inner.borrow().part.is_some();
        if !has_state {
            return Ok(false);
        }
        self.activate(&st.slot)?;
        ExecutorOps::save_prefix(&mut self.step, &st.core, key, kind)
    }

    fn prefix_report(&self) -> Option<PrefixReport> {
        let has_disk = ExecutorOps::has_disk_tier(&self.step);
        if PartHost::session_parking_armed(&self.step)
            && PartHost::semantic_anchors_armed(&self.step)
            && !has_disk
        {
            return Some(self.park_telemetry.prefix_report());
        }
        if PartHost::session_parking_armed(&self.step)
            || PartHost::semantic_anchors_armed(&self.step)
        {
            let sem = self.park_telemetry.prefix_report();
            let leg = ExecutorOps::prefix_report(&self.step);
            return match (self.last_restore_semantic, leg) {
                (true, Some(l)) => {
                    let mut s = sem;
                    s.entries = s.entries.saturating_add(l.entries);
                    s.bytes = s.bytes.saturating_add(l.bytes);
                    if has_disk {
                        s.tier.disk_written_entries = s
                            .tier
                            .disk_written_entries
                            .saturating_add(l.tier.disk_written_entries);
                        s.tier.disk_written_bytes = s
                            .tier
                            .disk_written_bytes
                            .saturating_add(l.tier.disk_written_bytes);
                        s.tier.disk_dropped =
                            s.tier.disk_dropped.saturating_add(l.tier.disk_dropped);
                        s.tier.disk_missed = s.tier.disk_missed.saturating_add(l.tier.disk_missed);
                        s.tier.disk_failed = s.tier.disk_failed.saturating_add(l.tier.disk_failed);
                    }
                    Some(s)
                }
                (false, Some(mut l)) => {
                    l.entries = l.entries.saturating_add(sem.entries);
                    l.bytes = l.bytes.saturating_add(sem.bytes);
                    Some(l)
                }
                (_, None) => Some(sem),
            };
        }
        ExecutorOps::prefix_report(&self.step)
    }

    fn prefix_catalog(&self) -> Vec<crate::sched::slo::PrefixCatalogEntry> {
        ExecutorOps::prefix_catalog(&self.step)
    }

    fn restore_prefix(&mut self, st: &mut PooledSession<E::Part>, prompt: &[u32]) -> Result<usize> {
        self.restore_prefix_with_limit(st, prompt, None, false)
    }

    fn restore_prefix_under(
        &mut self,
        st: &mut PooledSession<E::Part>,
        prompt: &[u32],
        tip: usize,
    ) -> Result<usize> {
        self.restore_prefix_with_limit(st, prompt, Some(tip), false)
    }

    fn supports_exact_length_anchor_swap(&self) -> bool {
        PartHost::supports_exact_length_anchor_swap(&self.step)
    }

    fn restore_prefix_exact_or_under(
        &mut self,
        st: &mut PooledSession<E::Part>,
        prompt: &[u32],
    ) -> Result<usize> {
        let allow_exact = PartHost::supports_exact_length_anchor_swap(&self.step);
        self.restore_prefix_with_limit(st, prompt, None, allow_exact)
    }

    fn start_async_disk_promote(
        &mut self,
        prompt: &[u32],
        tip: Option<usize>,
        cancel: Arc<AtomicBool>,
    ) -> crate::family::executor::AsyncDiskPromoteStart {
        // Avoid unnecessary NVMe reads when a warm VRAM session or in-RAM semantic anchor
        // already covers at least as much of `prompt` as the disk tier indexes.
        let limit = prompt
            .len()
            .saturating_sub(1)
            .min(tip.unwrap_or(usize::MAX));
        if limit > 0 {
            let warm_exact = if self.effective_park_mode() == SessionParkMode::Auto
                && !self.single
                && !self.warm_idle.is_empty()
            {
                self.warm_idle
                    .iter()
                    .filter_map(|e| {
                        if e.crossed || e.tenant_scope != self.current_tenant_scope {
                            return None;
                        }
                        let h = e.exact_history.as_deref()?;
                        (h.len() <= limit && prompt.starts_with(h)).then_some(h.len())
                    })
                    .max()
                    .unwrap_or(0)
            } else {
                0
            };
            let sem_len = if self.host_tier_armed() {
                self.park_telemetry
                    .best_anchor_meta(prompt, limit)
                    .map(|a| a.key.len())
                    .unwrap_or_else(|| self.step.peek_semantic_anchor_len(prompt, limit))
            } else {
                0
            };
            let warm_or_sem = warm_exact.max(sem_len);
            if warm_or_sem > 0 {
                let disk_len = self.step.disk_match_len(prompt).min(limit);
                if warm_or_sem >= disk_len {
                    return crate::family::executor::AsyncDiskPromoteStart::NotNeeded;
                }
            }
        }
        ExecutorOps::start_async_disk_promote(&mut self.step, prompt, tip, cancel)
    }

    fn poll_async_disk_promotes(&mut self) -> Vec<(u64, bool)> {
        ExecutorOps::poll_async_disk_promotes(&mut self.step)
    }

    fn cancel_async_disk_promote_id(&mut self, id: u64) {
        ExecutorOps::cancel_async_disk_promote_id(&mut self.step, id);
    }

    fn cancel_async_disk_promote(&mut self) {
        ExecutorOps::cancel_async_disk_promote(&mut self.step);
    }

    fn begin_async_h2d_restore(
        &mut self,
        st: &mut PooledSession<E::Part>,
        prompt: &[u32],
        tip: Option<usize>,
    ) -> Result<Option<usize>> {
        if self.single {
            return Ok(None);
        }
        // Keep semantic anchors and warm-VRAM entries on the synchronous path when matching longer.
        let limit = prompt
            .len()
            .saturating_sub(1)
            .min(tip.unwrap_or(usize::MAX));
        let legacy_len = if limit > 0 {
            self.step.prefix_store_match_len(prompt).min(limit)
        } else {
            0
        };
        if limit > 0 {
            if self.effective_park_mode() == SessionParkMode::Auto && !self.warm_idle.is_empty() {
                let warm_exact = self
                    .warm_idle
                    .iter()
                    .filter_map(|e| {
                        if e.crossed || e.tenant_scope != self.current_tenant_scope {
                            return None;
                        }
                        let h = e.exact_history.as_deref()?;
                        (h.len() <= limit && prompt.starts_with(h)).then_some(h.len())
                    })
                    .max()
                    .unwrap_or(0);
                if warm_exact > 0 && warm_exact >= legacy_len {
                    return Ok(None);
                }
            }
            if self.host_tier_armed() {
                let sem_len = self
                    .park_telemetry
                    .best_anchor_meta(prompt, limit)
                    .map(|a| a.key.len())
                    .unwrap_or_else(|| self.step.peek_semantic_anchor_len(prompt, limit));
                if sem_len > 0 && sem_len >= legacy_len {
                    return Ok(None);
                }
            }
        }
        let limit_ceiling = if self.step.progressive_kv().is_some() {
            self.max_pool_ceiling
        } else {
            self.ceiling
        };
        self.ensure_sized_if_pending(st)?;
        if legacy_len > 0 {
            self.ensure_restore_capacity(st, legacy_len, limit_ceiling)?;
        }
        // Move `st`'s part out of `self.step` into `st.slot` so `copy_stream` writes exclusively
        // to `st`'s inactive device buffers while active sessions keep decoding on `compute_stream`.
        self.deactivate()?;
        let mut inner = st.slot.inner.borrow_mut();
        let part_id = inner.part_id;
        let Some(part) = inner.part.as_mut() else {
            return Ok(None);
        };
        let restored =
            PartHost::begin_part_h2d_restore(&mut self.step, part, &mut st.core, prompt, part_id)?;
        if restored.is_some() {
            self.last_restore_semantic = false;
        }
        drop(inner);
        self.sync_allocated_cells();
        Ok(restored)
    }

    fn step_async_h2d_restore(
        &mut self,
        st: &mut PooledSession<E::Part>,
        max_chunks: usize,
        blocking: bool,
    ) -> Result<bool> {
        // A crossed slot holds the part that was under the step. The restore in flight belongs
        // to the slot's own part, so the repair puts that part back before another chunk goes
        // out.
        self.repair_crossed()?;
        let (credit_id, done) = {
            let mut inner = st.slot.inner.borrow_mut();
            let cid = inner.credit_id;
            let part_id = inner.part_id;
            if PartHost::h2d_aborted_owner(&self.step) == Some(part_id) {
                return Err(EngError::BadRequest(
                    "the async H2D restore was aborted when its part crossed under the step"
                        .to_owned(),
                ));
            }
            let Some(part) = inner.part.as_mut() else {
                return Err(EngError::Backend {
                    operation: "pooled_sessions_async_h2d",
                    message: "the restoring session's sequence part is missing".to_owned(),
                });
            };
            if PartHost::active_h2d_owner(&self.step).is_some_and(|owner| owner != part_id) {
                return Err(EngError::Backend {
                    operation: "pooled_sessions_async_h2d",
                    message: "the active H2D import belongs to another part".to_owned(),
                });
            }
            let done = PartHost::step_part_h2d_restore(&mut self.step, part, max_chunks, blocking)?;
            (cid, done)
        };
        if done {
            let restored = st.core.history().len();
            if restored > 0 {
                st.slot.inner.borrow_mut().valid_prefix = Arc::from(st.core.history());
                self.advance_progressive_populated(credit_id, restored)?;
            }
            self.sync_allocated_cells();
        }
        Ok(done)
    }

    fn abort_async_h2d_restore(&mut self, st: &mut PooledSession<E::Part>) {
        if self.repair_crossed().is_err() {
            // A crossed slot holds the part that was under the step, which carries no restore of
            // this session. The repair puts the slot's own part back. Its prefix and its credit
            // describe that part, whose restore is still in flight, so they stay until the
            // repair runs.
            return;
        }
        let credit_id = {
            let mut inner = st.slot.inner.borrow_mut();
            let part_id = inner.part_id;
            if let Some(part) = inner.part.as_mut() {
                PartHost::abort_part_h2d_restore(&mut self.step, part, &mut st.core, part_id);
            }
            inner.valid_prefix = Arc::from([]);
            inner.credit_id
        };
        PartHost::clear_h2d_aborted_owner(&mut self.step);
        if self.single {
            let _ = self.finish_progressive_turn(credit_id, 0);
        } else {
            // Fence compute and copy streams and reclaim physical backing (`part` + `lease` +
            // `recurrent_credit`) BEFORE releasing logical progressive credit so no physical
            // resource can be reused while an outstanding transfer or reader retains ownership.
            let _ = self.reclaim_unparked_idle_slot(&st.slot);
        }
        self.sync_allocated_cells();
    }

    fn session_parking_armed(&self) -> bool {
        PartHost::session_parking_armed(&self.step)
    }

    fn semantic_anchors_armed(&self) -> bool {
        PartHost::semantic_anchors_armed(&self.step)
    }

    fn save_semantic_anchor(
        &mut self,
        st: &PooledSession<E::Part>,
        key: &[u32],
        kind: AnchorKind,
        cancel: &AtomicBool,
    ) -> Result<bool> {
        self.save_anchor_if_eligible(st, kind, key, cancel)
    }

    fn park_idle_session(
        &mut self,
        st: &mut PooledSession<E::Part>,
        reason: ParkReason,
        cancel: &AtomicBool,
    ) -> Result<()> {
        self.park_idle_session_impl(st, reason, cancel).map(|_| ())
    }

    fn session_park_telemetry_arc(&self) -> Option<Arc<SessionParkTelemetry>> {
        (PartHost::session_parking_armed(&self.step)
            || PartHost::semantic_anchors_armed(&self.step)
            || self.step.session_park_telemetry().is_some())
        .then(|| Arc::clone(&self.park_telemetry))
    }

    fn resource_ledger_arc(
        &self,
    ) -> Option<Arc<crate::family::mem::resource_ledger::ResourceLedger>> {
        Some(Arc::clone(&self.ledger))
    }

    fn shared_disk_budget(&mut self) -> Option<Arc<crate::family::kv_disk::SharedDiskBudget>> {
        PartHost::shared_disk_budget(&mut self.step)
    }

    fn accounting_slot(&self) -> Option<crate::family::mem::accounting_report::AccountingSlot> {
        ExecutorOps::accounting_slot(&self.step)
    }

    fn session_capacity_bounds(&self) -> Option<SessionCapacityBounds> {
        Some(SessionCapacityBounds {
            total_cells: if self.step.progressive_kv().is_some() {
                self.advertised_cells()
            } else {
                self.pool.total()
            },
            max_session_cells: self.max_single_session_cells(),
        })
    }

    fn coalesce_qualified_default(&self) -> bool {
        !self.single && self.max_seqs > 1 && ExecutorOps::coalesce_qualified_default(&self.step)
    }
}

impl<E: PartHost> Drop for PooledSessions<E> {
    fn drop(&mut self) {
        // Every part leaves the step through its slot before the step's own drop synchronizes.
        let _ = self.deactivate();
        let _ = self.force_deactivate();
        let _ = self.step.sync_for_reclaim();
        self.invalidate_all_graphs();
        // A crossed container's own part is still under the step when the repair is refused, and
        // it leaves with the step's own drop, after this synchronization.
    }
}

/// The model side of one row of a window: the shared step, with the row's part running in it.
pub(crate) struct RowStep<'a, E: PartHost>(&'a mut E);

impl<E: PartHost> TokenStepper for RowStep<'_, E> {
    const OPERATION: &'static str = <E as TokenStepper>::OPERATION;

    fn feed(&mut self, token: u32) -> Result<()> {
        TokenStepper::feed(self.0, token)
    }

    fn feed_rows(&mut self, tokens: &[u32]) -> Result<()> {
        TokenStepper::feed_rows(self.0, tokens)
    }

    fn supports_embed_rows(&self) -> bool {
        TokenStepper::supports_embed_rows(self.0)
    }

    fn feed_embed_rows(&mut self, rows: &[f32], row_width: usize) -> Result<()> {
        TokenStepper::feed_embed_rows(self.0, rows, row_width)
    }

    fn stepper_prefill_piece(&self) -> Option<usize> {
        TokenStepper::stepper_prefill_piece(self.0)
    }

    fn logits(&mut self, token: u32) -> Result<Vec<f32>> {
        TokenStepper::logits(self.0, token)
    }

    fn set_request_budget(&mut self, prompt_tokens: usize, completion_limit: Option<u32>) {
        TokenStepper::set_request_budget(self.0, prompt_tokens, completion_limit);
    }

    fn resolve_forward_steer_effort(
        &self,
        effort: Option<crate::tokenizer::ReasoningEffort>,
    ) -> Result<Option<(f32, bool)>> {
        TokenStepper::resolve_forward_steer_effort(self.0, effort)
    }

    fn set_forward_steer_effort(
        &mut self,
        effort: Option<crate::tokenizer::ReasoningEffort>,
    ) -> Result<()> {
        TokenStepper::set_forward_steer_effort(self.0, effort)
    }

    fn supports_compact_scoring(&self) -> bool {
        TokenStepper::supports_compact_scoring(self.0)
    }

    fn compact_row(
        &mut self,
        token: u32,
        selected: u32,
        sampler_vocab: usize,
    ) -> Result<Option<crate::family::scoring::CompactRow>> {
        TokenStepper::compact_row(self.0, token, selected, sampler_vocab)
    }

    fn compact_batch_size(&self) -> usize {
        TokenStepper::compact_batch_size(self.0)
    }

    fn compact_rows_batch(
        &mut self,
        inputs: &[u32],
        selected: &[u32],
        sampler_vocab: usize,
    ) -> Result<Option<Vec<crate::family::scoring::CompactRow>>> {
        TokenStepper::compact_rows_batch(self.0, inputs, selected, sampler_vocab)
    }

    fn on_turn_end(&mut self, aborted: bool) {
        TokenStepper::on_turn_end(self.0, aborted);
    }

    fn next_token(
        &mut self,
        token: u32,
        sampler: &mut Sampler,
        sampler_vocab: usize,
    ) -> Result<u32> {
        TokenStepper::next_token(self.0, token, sampler, sampler_vocab)
    }

    fn fed(&self) -> usize {
        TokenStepper::fed(self.0)
    }

    fn reset(&mut self) -> Result<()> {
        TokenStepper::reset(self.0)
    }
}

/// The window seam: the sessions of a pooled engine are the rows of a window. A host that supplies
/// [`PartHost::step_parts_drawn`] steps them in exact direct-width bodies.
impl<E: PartHost> WindowRows for PooledSessions<E> {
    type Stepper<'a>
        = RowStep<'a, E>
    where
        Self: 'a;
    type Permit = ();
    const OPERATION: &'static str = <E as TokenStepper>::OPERATION;

    /// The row's part runs in the step: the driver calls `activate_row` before it reads the
    /// model side.
    fn activate_row(&mut self, session: &mut PooledSession<E::Part>) -> Result<()> {
        self.make_room(session, session.core.history().len())?;
        self.reclaim_idle_for_cow_blocks(1)?;
        self.activate(&session.slot)
    }

    fn split<'a>(
        &'a mut self,
        session: &'a mut PooledSession<E::Part>,
    ) -> (&'a mut DecodeSession, RowStep<'a, E>, Limits<'a>) {
        let Self {
            step,
            eos,
            sampler_vocab,
            ceiling,
            ..
        } = self;
        let context_limit = *ceiling;
        (
            &mut session.core,
            RowStep(step),
            Limits {
                eos,
                sampler_vocab: *sampler_vocab,
                context_limit,
            },
        )
    }

    /// The row's consumed positions against its cells, as the solo decode compares them. A row
    /// that has consumed all but the last cell still takes one more token.
    fn check_row(&self, session: &PooledSession<E::Part>, token: u32) -> Result<()> {
        let resident = self
            .resident
            .as_ref()
            .is_some_and(|resident| Rc::ptr_eq(resident, &session.slot));
        let (cells, fed) = if resident {
            (self.step.context_cells(), TokenStepper::fed(&self.step))
        } else {
            session
                .slot
                .inner
                .borrow()
                .part
                .as_ref()
                .map_or((0, 0), |part| (E::part_cells(part), E::part_fed(part)))
        };
        if fed >= cells {
            return Err(EngError::ContextLimit(format!(
                "position {fed} reaches the {cells} cell context of the session"
            )));
        }
        if token as usize >= self.step.embedding_rows() {
            return Err(EngError::BadRequest(
                "token is outside the embedding table".to_owned(),
            ));
        }
        Ok(())
    }

    /// A row's planes grow in `activate_row`, before its step: the position itself needs nothing
    /// beyond them.
    fn row_growth(&self, _session: &PooledSession<E::Part>) -> Result<u64> {
        Ok(0)
    }

    fn reserve_growth(&mut self, _bytes: u64) -> Result<()> {
        Ok(())
    }

    /// The logits rows of a window with a request that records its draw: only the host walk has
    /// the candidates. The rows run one after another, each through the host's single-row logits.
    fn step_rows(
        &mut self,
        sessions: &mut [&mut PooledSession<E::Part>],
        tokens: &[u32],
    ) -> Result<Vec<Vec<f32>>> {
        if self.step.batched() && !self.step.draws_on_device() {
            if tokens.len() != sessions.len() {
                return Err(EngError::BadRequest(
                    "a window needs one token per session".to_owned(),
                ));
            }
            self.reclaim_idle_for_cow_blocks(sessions.len())?;
            self.deactivate()?;
            let mut held: Vec<_> = sessions
                .iter()
                .map(|session| session.slot.inner.borrow_mut())
                .collect();
            let mut parts = Vec::with_capacity(held.len());
            for inner in &mut held {
                parts.push(inner.part.as_mut().ok_or_else(|| EngError::Backend {
                    operation: "pooled sessions",
                    message: "the session's sequence part is missing".to_owned(),
                })?);
            }
            let direct = self.step.direct_window_rows();
            if direct < 2 {
                return Err(EngError::Backend {
                    operation: "pooled sessions",
                    message: "a batched host direct window width must be at least two".to_owned(),
                });
            }
            let mut rows = Vec::with_capacity(tokens.len());
            for (start, len) in crate::family::window::window_chunk_ranges(tokens.len(), direct) {
                let end = start + len;
                rows.extend(
                    self.step
                        .step_parts_logits(&mut parts[start..end], &tokens[start..end])?,
                );
            }
            return Ok(rows);
        }
        self.reclaim_idle_for_cow_blocks(sessions.len())?;
        let mut rows = Vec::with_capacity(sessions.len());
        for (session, &token) in sessions.iter_mut().zip(tokens) {
            self.activate(&session.slot)?;
            rows.push(TokenStepper::logits(&mut self.step, token)?);
        }
        Ok(rows)
    }

    /// Whether the host's batched body draws the window's tokens. A window with a recording request
    /// takes `step_rows` instead.
    fn draws_on_device(&self) -> bool {
        self.step.draws_on_device()
    }

    fn step_rows_drawn(
        &mut self,
        sessions: &mut [&mut PooledSession<E::Part>],
        tokens: &[u32],
        samplers: &[&Sampler],
    ) -> Result<Vec<u32>> {
        if tokens.len() != sessions.len() || samplers.len() != sessions.len() {
            return Err(EngError::BadRequest(
                "a window needs one token and one sampler per session".to_owned(),
            ));
        }
        self.reclaim_idle_for_cow_blocks(sessions.len())?;
        // Every part leaves the step, so that the batched body reads them all from their slots.
        self.deactivate()?;
        let mut held: Vec<_> = sessions
            .iter()
            .map(|session| session.slot.inner.borrow_mut())
            .collect();
        let mut parts = Vec::with_capacity(held.len());
        for inner in &mut held {
            parts.push(inner.part.as_mut().ok_or_else(|| EngError::Backend {
                operation: "pooled sessions",
                message: "the session's sequence part is missing".to_owned(),
            })?);
        }
        let direct = self.step.direct_window_rows();
        if direct < 2 {
            return Err(EngError::Backend {
                operation: "pooled sessions",
                message: "a batched host direct window width must be at least two".to_owned(),
            });
        }
        let mut drawn = Vec::with_capacity(tokens.len());
        for (start, len) in crate::family::window::window_chunk_ranges(tokens.len(), direct) {
            let end = start + len;
            let chunk = self.step.step_parts_drawn(
                &mut parts[start..end],
                &tokens[start..end],
                &samplers[start..end],
            )?;
            drawn.extend(chunk);
        }
        Ok(drawn)
    }
}

/// Reason a card start declines [`PooledSessions`] for a multi-session target.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PooledSessionsRefusal {
    Dflash2Active,
    SpeculationActive,
    EnvDisabled,
}

impl PooledSessionsRefusal {
    pub(crate) const fn reason(self) -> &'static str {
        match self {
            Self::Dflash2Active => "dflash2 speculation is active",
            Self::SpeculationActive => "speculative decoding is active",
            Self::EnvDisabled => "FIFI_STEP_POOLED_SESSIONS is disabled",
        }
    }
}

/// Returns why a card start of `max_seqs` declines [`PooledSessions`], or `None` for pooling or a
/// single session.
pub(crate) fn pooled_sessions_refusal(
    max_seqs: Option<usize>,
    pooled_env: bool,
    dflash2: bool,
) -> Option<PooledSessionsRefusal> {
    if !max_seqs.is_some_and(|n| n > 1) {
        return None;
    }
    if dflash2 {
        return Some(PooledSessionsRefusal::Dflash2Active);
    }
    if !pooled_env {
        return Some(PooledSessionsRefusal::EnvDisabled);
    }
    None
}

/// Formats a speculation refusal notice for multi-session starts.
pub(crate) fn format_pooled_sessions_refusal_notice(
    max_seqs: Option<usize>,
    refusal: PooledSessionsRefusal,
) -> Option<String> {
    let seqs = max_seqs.filter(|n| *n > 1)?;
    if !matches!(
        refusal,
        PooledSessionsRefusal::Dflash2Active | PooledSessionsRefusal::SpeculationActive
    ) {
        return None;
    }
    let scope = if seqs == crate::family::seq_plan::GLOBAL_SESSION_TARGET {
        "pooling=auto".to_owned()
    } else {
        format!("requested max_seqs={seqs}")
    };
    Some(format!(
        "fifi: pooled multi-session serving disabled ({scope}, reason={}). Running single-session executor.",
        refusal.reason(),
    ))
}

/// Resolves a pooled start and logs a speculation refusal notice.
pub(crate) fn resolve_pooled_with_speculation_notice(
    pooled_preferred: bool,
    speculation_active: bool,
) -> bool {
    if pooled_preferred && speculation_active {
        if let Some(msg) = format_pooled_sessions_refusal_notice(
            Some(crate::family::seq_plan::GLOBAL_SESSION_TARGET),
            PooledSessionsRefusal::SpeculationActive,
        ) {
            eprintln!("{msg}");
        }
        return false;
    }
    pooled_preferred
}

/// Resolves the funded pooled session count for a card start and logs a notice on DFlash-2
/// refusal.
pub(crate) fn resolve_pooled_sessions_with_notice(
    max_seqs: Option<usize>,
    pooled_env: bool,
    dflash2: bool,
) -> Option<usize> {
    let refusal = pooled_sessions_refusal(max_seqs, pooled_env, dflash2);
    if let Some(msg) = refusal.and_then(|r| format_pooled_sessions_refusal_notice(max_seqs, r)) {
        eprintln!("{msg}");
    }
    max_seqs.filter(|n| *n > 1 && refusal.is_none())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::family::window::decode_window;

    /// The pooling wrapper adds pooling, not constraint enforcement: it must report the wrapped
    /// step's own answer rather than the trait default.
    #[test]
    fn the_pooled_wrapper_reports_the_wrapped_steps_constraint_capability() {
        let (pooled, _session) = PooledSessions::new(
            Fake::new(false).without_output_constraints(),
            DecodeSession::default(),
            2,
            false,
        )
        .expect("engine");
        assert!(!pooled.enforces_output_constraints());
        assert_eq!(
            pooled.numerical_terms().unwrap().weights.as_deref(),
            Some("wrapped-step")
        );

        let (pooled, _session) =
            PooledSessions::new(Fake::new(false), DecodeSession::default(), 2, false)
                .expect("engine");
        assert!(pooled.enforces_output_constraints());
    }

    /// Without a native backend the pool has no shared scoring step, so it refuses before it
    /// touches a session rather than advertising a capability it cannot serve.
    #[cfg(not(any(
        all(feature = "native-mlx", target_os = "macos", target_arch = "aarch64"),
        all(feature = "native-cuda", target_os = "linux")
    )))]
    #[test]
    fn pooled_sessions_refuse_scoring_without_mutating_the_session() {
        use crate::family::scoring::ScoreRequest;
        use std::sync::atomic::AtomicBool;

        let (mut pooled, mut session) =
            PooledSessions::new(Fake::new(false), DecodeSession::default(), 2, false)
                .expect("engine");
        assert!(!pooled.supports_score());
        let before = pooled.history(&session).to_vec();
        let request = ScoreRequest {
            prompt: vec![1],
            continuation: vec![2],
            top_n: 0,
            include_prompt_logprobs: false,
        };
        let cancel = AtomicBool::new(false);
        let error = pooled.score(&mut session, &request, &cancel).unwrap_err();
        assert!(
            matches!(&error, EngError::BadRequest(message) if message.contains("does not support token scoring")),
            "{error:?}"
        );
        assert_eq!(pooled.history(&session), before);
    }

    /// The pooled host scores one session through the same shared row walk as a serial
    /// executor, then resets it so the scored prompt cannot leak into the next job.
    #[cfg(any(
        all(feature = "native-mlx", target_os = "macos", target_arch = "aarch64"),
        all(feature = "native-cuda", target_os = "linux")
    ))]
    #[test]
    fn pooled_sessions_score_one_session_and_reset_it() {
        use crate::family::scoring::ScoreRequest;
        use std::sync::atomic::AtomicBool;

        let (mut pooled, mut session) =
            PooledSessions::new(Fake::new(false), DecodeSession::default(), 2, false)
                .expect("engine");
        assert!(pooled.supports_score());
        let request = ScoreRequest {
            prompt: vec![1],
            continuation: vec![2],
            top_n: 2,
            include_prompt_logprobs: false,
        };
        let cancel = AtomicBool::new(false);
        let output = pooled
            .score(&mut session, &request, &cancel)
            .expect("pooled score");
        assert_eq!(output.prompt_tokens, 1);
        assert_eq!(output.continuation_tokens, 1);
        assert_eq!(output.continuation.len(), 1);
        assert!(output.continuation[0].logprob.is_finite());
        assert!(
            pooled.history(&session).is_empty(),
            "a scored session must return to the worker without prompt rows"
        );
    }

    #[cfg(any(
        all(feature = "native-mlx", target_os = "macos", target_arch = "aarch64"),
        all(feature = "native-cuda", target_os = "linux")
    ))]
    #[test]
    fn pooled_sessions_score_error_surfaces_reset_failure() {
        use crate::family::scoring::ScoreRequest;
        use std::sync::atomic::AtomicBool;

        let mut fake = Fake::new(false);
        fake.fail_reset_on = Some(2);
        let (mut pooled, mut session) =
            PooledSessions::new(fake, DecodeSession::default(), 2, false).expect("engine");
        let request = ScoreRequest {
            prompt: vec![1],
            continuation: vec![2],
            top_n: 2,
            include_prompt_logprobs: false,
        };
        let cancel = AtomicBool::new(true);
        let err = pooled
            .score(&mut session, &request, &cancel)
            .expect_err("cleanup reset failure must not be dropped when scoring fails");
        let text = format!("{err:?}");
        assert!(
            text.contains("cleanup reset failed")
                && text.contains("injected cleanup reset failure"),
            "unexpected error text: {text}"
        );
    }

    use crate::tokenizer::{DecodeFinish, IncrementalDecoder, Tokenizer};

    const VOCAB: usize = 16;
    const EOS: u32 = 9;

    fn tokenizer() -> Tokenizer {
        let vocab: Vec<String> = (0..VOCAB)
            .map(|id| format!("\"{}\":{id}", char::from(b'a' + id as u8)))
            .collect();
        let json = format!(
            r#"{{"version":"1.0","truncation":null,"padding":null,"added_tokens":[],"normalizer":null,"pre_tokenizer":{{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":false,"use_regex":false}},"post_processor":{{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":false,"use_regex":false}},"decoder":{{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":false,"use_regex":false}},"model":{{"type":"BPE","dropout":null,"unk_token":null,"continuing_subword_prefix":null,"end_of_word_suffix":null,"fuse_unk":false,"byte_fallback":false,"ignore_merges":false,"vocab":{{{}}},"merges":[]}}}}"#,
            vocab.join(",")
        );
        Tokenizer::from_bytes(json.as_bytes()).expect("tokenizer")
    }

    fn generation(limit: u32) -> GenerationState {
        GenerationState::new(IncrementalDecoder::new(&tokenizer())).with_max_tokens(limit)
    }

    /// The next token of a row: a function of its pending token alone.
    fn next_of(token: u32) -> u32 {
        (token + 1) % VOCAB as u32
    }

    /// A sequence part with no device: its cells and the positions it has consumed.
    #[derive(Clone, Copy, Debug)]
    struct FakePart {
        cells: usize,
        fed: usize,
        graph_invalidations: usize,
    }

    type CowOwnerProbe = Rc<std::cell::RefCell<(Vec<u32>, Vec<u32>)>>;

    /// A host with no device: the step runs one part, and a batched step draws `next_of`.
    struct Fake {
        /// Whether the step refuses to host sessions, as a tiered-experts step does.
        refuses: bool,
        /// Whether the step reports that it enforces output constraints.
        enforces: bool,
        running: FakePart,
        /// The cells of the parts of each batched step.
        batches: Vec<Vec<usize>>,
        /// Runtime direct width exposed to the pooled window chunker.
        direct_rows: usize,
        /// Fails the finish of a save on this call of it, counting from one.
        fail_save_on: Option<usize>,
        saves: usize,
        /// Makes the growth of a part fail, as a card with no room does.
        fail_grow: bool,
        fail_reset_on: Option<usize>,
        resets: usize,
        /// Whether the step reports its last forward failed, as the Inkling forward does after a
        /// failed single-token forward.
        forward_failed: bool,
        /// A save is staged and not finished.
        staged: bool,
        /// How many staged saves were discarded instead of finished.
        discards: usize,
        /// The cells of the part each save and each restore ran over.
        saved: Vec<usize>,
        restored: Vec<usize>,
        /// The free bytes of the fake card, when it can be read.
        free_bytes: Option<u64>,
        parking_armed: bool,
        anchoring_armed: bool,
        pressure_demote_armed: bool,
        disk_tier: bool,
        disk_entries: Vec<Vec<u32>>,
        fail_anchor_plan: bool,
        fail_anchor_backend: bool,
        anchor_not_saved: bool,
        /// The first token of a key the host tier writes no anchor for.
        anchor_not_saved_first_token: Option<u32>,
        /// The first token of a key whose save fails with a capacity error.
        fail_anchor_plan_first_token: Option<u32>,
        /// The first token of every key the host tier was asked to anchor.
        anchor_save_first_tokens: Vec<u32>,
        anchors: Vec<(Vec<u32>, AnchorKind)>,
        telemetry: Option<Arc<SessionParkTelemetry>>,
        evict_max_cells: usize,
        evicted_cells: usize,
        evict_trained_ceiling: Option<usize>,
        ceiling_override: Option<usize>,
        new_parts: usize,
        /// The `swap_part_checked` call that is refused, counting from one; `None` refuses none.
        refuse_swap_on: Option<usize>,
        /// The `swap_part_checked` calls the step has been asked for.
        swap_checked_calls: usize,
        /// The step's part and the offered part at the last refused swap, as their cells and fed
        /// positions: a refusal exchanges nothing.
        refused_swap: Option<[usize; 4]>,
        async_h2d_report: Option<crate::sched::job::PrefixReport>,
        /// Owner part id of the single in-flight async H2D import, mirroring PooledStepHost.
        active_h2d_owner: Option<u64>,
        /// Part id whose import was aborted by a crossing, mirroring PooledStepHost.
        aborted_h2d_owner: Option<u64>,
        /// Scopes the no-active-import swap assert to the crossing test.
        strict_h2d_swap: bool,
        progressive_kv: Option<StepProgressiveKvCoordinator>,
        growth_log: Vec<(usize, u64, usize)>,
        phase_log: Vec<crate::family::mem::phase_residency::ResidencyMode>,
        per_session_fixed_bytes: u64,
        per_cell_bytes: u64,
        dynamic_recurrent_backed: Option<usize>,
        coalesce_qualified: bool,
        tenant_scope: Option<String>,
        saved_keys: Vec<(Option<String>, Vec<u32>)>,
        sync_reclaim_calls: usize,
        abort_h2d_calls: usize,
        fail_sync_for_reclaim: bool,
        fail_kv_contraction: bool,
        total_bytes: Option<u64>,
        bound_ledger: Option<Arc<crate::family::mem::resource_ledger::ResourceLedger>>,
        adopt_calls: std::cell::Cell<usize>,
        observed_transient_peaks: Vec<(u64, u64)>,
        kv_summary_override: Option<crate::family::mem::resource_ledger::PooledKvBackingSummary>,
        reclaim_disposition_override: Option<crate::family::mem::moe_evict::ReclaimDisposition>,
        last_assessed_protected: std::cell::Cell<Option<u64>>,
        cow_block_headroom: Option<(usize, usize, usize)>,
        cow_blocks_freed_per_reclaim: usize,
        resident_cow_blocks: Vec<u32>,
        part_cow_blocks: Vec<u32>,
        cow_owner_probe: Option<CowOwnerProbe>,
        expert_ledger_input:
            Option<crate::family::mem::resource_ledger::ExpertResidencyLedgerInput>,
        accounting: Option<crate::family::mem::accounting_report::AccountingSlot>,
        category_hooks: bool,
        linear_shrink: bool,
        expert_resident_bytes: u64,
        expert_budget_enforcements: Vec<u64>,
        expert_budget_protected: Vec<u64>,
        /// The index of the expert-budget enforcement that cannot be met, as a physical expert
        /// owner with no room to migrate would answer.
        fail_expert_enforce_at: Option<usize>,
        /// The index from which every expert-budget enforcement cannot be met, as a physical
        /// expert owner with no room to migrate answers for as long as the budget stays this low.
        fail_expert_enforce_from: Option<usize>,
        fail_progressive_growth: bool,
        stepper_prefill_piece_override: Option<usize>,
        prefix_store_active_override: Option<bool>,
        embed_rows_supported: bool,
        embed_row_calls: Vec<(usize, usize)>,
        residency_degradation_override: Option<String>,
        prefill_bank_report_override: Option<crate::sched::job::PrefillBankReport>,
        layer_visit_report_override: Option<crate::sched::job::LayerVisitReport>,
        /// Every reasoning effort the step was asked to apply to the active part, in order.
        forward_steer_efforts: Vec<Option<crate::tokenizer::ReasoningEffort>>,
    }

    impl Fake {
        /// A step that does not enforce output constraints, as an executor that does not draw
        /// through the sampler does.
        fn without_output_constraints(mut self) -> Self {
            self.enforces = false;
            self
        }

        fn new(refuses: bool) -> Self {
            Self {
                refuses,
                enforces: true,
                running: FakePart {
                    cells: POOL,
                    fed: 0,
                    graph_invalidations: 0,
                },
                batches: Vec::new(),
                direct_rows: 2,
                fail_save_on: None,
                saves: 0,
                fail_grow: false,
                fail_reset_on: None,
                resets: 0,
                forward_failed: false,
                staged: false,
                discards: 0,
                saved: Vec::new(),
                restored: Vec::new(),
                free_bytes: None,
                parking_armed: false,
                anchoring_armed: false,
                pressure_demote_armed: false,
                disk_tier: false,
                disk_entries: Vec::new(),
                fail_anchor_plan: false,
                fail_anchor_backend: false,
                anchor_not_saved: false,
                anchor_not_saved_first_token: None,
                fail_anchor_plan_first_token: None,
                anchor_save_first_tokens: Vec::new(),
                anchors: Vec::new(),
                telemetry: None,
                evict_max_cells: 0,
                evicted_cells: 0,
                evict_trained_ceiling: None,
                ceiling_override: None,
                new_parts: 0,
                refuse_swap_on: None,
                swap_checked_calls: 0,
                refused_swap: None,
                forward_steer_efforts: Vec::new(),
                async_h2d_report: None,
                active_h2d_owner: None,
                aborted_h2d_owner: None,
                strict_h2d_swap: false,
                progressive_kv: None,
                growth_log: Vec::new(),
                phase_log: Vec::new(),
                per_session_fixed_bytes: 0,
                per_cell_bytes: 1,
                dynamic_recurrent_backed: None,
                coalesce_qualified: false,
                tenant_scope: None,
                saved_keys: Vec::new(),
                sync_reclaim_calls: 0,
                abort_h2d_calls: 0,
                fail_sync_for_reclaim: false,
                fail_kv_contraction: false,
                total_bytes: None,
                bound_ledger: None,
                adopt_calls: std::cell::Cell::new(0),
                observed_transient_peaks: Vec::new(),
                kv_summary_override: None,
                reclaim_disposition_override: None,
                last_assessed_protected: std::cell::Cell::new(None),
                cow_block_headroom: None,
                cow_blocks_freed_per_reclaim: 0,
                resident_cow_blocks: Vec::new(),
                part_cow_blocks: Vec::new(),
                cow_owner_probe: None,
                expert_ledger_input: None,
                accounting: None,
                category_hooks: false,
                linear_shrink: false,
                expert_resident_bytes: 0,
                expert_budget_enforcements: Vec::new(),
                expert_budget_protected: Vec::new(),
                fail_expert_enforce_at: None,
                fail_expert_enforce_from: None,
                fail_progressive_growth: false,
                stepper_prefill_piece_override: None,
                prefix_store_active_override: None,
                embed_rows_supported: false,
                embed_row_calls: Vec::new(),
                residency_degradation_override: None,
                prefill_bank_report_override: None,
                layer_visit_report_override: None,
            }
        }

        fn with_pooled_accounting(mut self) -> Self {
            self.accounting = Some(crate::family::mem::accounting_report::AccountingSlot::new());
            self
        }

        fn with_cow_owners(
            mut self,
            resident: Vec<u32>,
            part: Vec<u32>,
            probe: CowOwnerProbe,
        ) -> Self {
            self.resident_cow_blocks = resident;
            self.part_cow_blocks = part;
            self.cow_owner_probe = Some(probe);
            self
        }

        fn category_backing(cells: usize, fed: usize) -> ((u64, u64, u64), (u64, u64)) {
            let global = (cells as u64).saturating_mul(1_000);
            let sliding = (cells as u64).saturating_mul(100);
            let recurrent = 4_096;
            let occupied_global = (fed as u64).saturating_mul(1_000).min(global);
            let occupied_sliding = (fed.min(64) as u64).saturating_mul(100).min(sliding);
            (
                (global, sliding, recurrent),
                (occupied_global, occupied_sliding),
            )
        }

        /// A staged save finishes, or is discarded, over the part it was staged on.
        fn assert_save_on_its_part(&self) {
            if self.staged {
                let staged_on = *self.saved.last().expect("a staged save records its part");
                assert_eq!(
                    self.running.cells, staged_on,
                    "the staged save finished on a different part"
                );
            }
        }
    }

    impl TokenStepper for Fake {
        const OPERATION: &'static str = "fake";

        fn set_forward_steer_effort(
            &mut self,
            effort: Option<crate::tokenizer::ReasoningEffort>,
        ) -> Result<()> {
            self.forward_steer_efforts.push(effort);
            Ok(())
        }

        fn feed(&mut self, _token: u32) -> Result<()> {
            self.running.fed += 1;
            Ok(())
        }

        fn stepper_prefill_piece(&self) -> Option<usize> {
            self.stepper_prefill_piece_override
        }

        fn supports_embed_rows(&self) -> bool {
            self.embed_rows_supported
        }

        fn feed_embed_rows(&mut self, rows: &[f32], row_width: usize) -> Result<()> {
            if !self.embed_rows_supported {
                return Err(EngError::BadRequest(
                    "fake: precomputed embedding row feeds are not supported".into(),
                ));
            }
            self.embed_row_calls.push((rows.len(), row_width));
            self.running.fed += rows.len() / row_width.max(1);
            Ok(())
        }

        fn logits(&mut self, token: u32) -> Result<Vec<f32>> {
            self.running.fed += 1;
            let mut row = vec![0.0; VOCAB];
            row[next_of(token) as usize] = 4.0;
            Ok(row)
        }

        fn fed(&self) -> usize {
            self.running.fed
        }

        fn reset(&mut self) -> Result<()> {
            self.running.fed = 0;
            Ok(())
        }
    }

    impl ExecutorOps for Fake {
        type Session = DecodeSession;

        fn numerical_terms(&self) -> Option<crate::family::execution_identity::NumericalTerms> {
            Some(crate::family::execution_identity::NumericalTerms {
                weights: Some("wrapped-step".into()),
                ..Default::default()
            })
        }

        fn accounting_slot(&self) -> Option<crate::family::mem::accounting_report::AccountingSlot> {
            self.accounting.clone()
        }

        fn residency_degradation(&self) -> Option<String> {
            self.residency_degradation_override.clone()
        }

        fn prefill_bank_report(&self) -> Option<crate::sched::job::PrefillBankReport> {
            self.prefill_bank_report_override.clone()
        }

        fn layer_visit_report(&self) -> Option<crate::sched::job::LayerVisitReport> {
            self.layer_visit_report_override
        }

        fn enforces_output_constraints(&self) -> bool {
            self.enforces
        }

        fn prefix_store_active(&self) -> bool {
            self.prefix_store_active_override
                .unwrap_or_else(|| self.prefix_limits().entries > 0)
        }

        fn history<'s>(&self, st: &'s DecodeSession) -> &'s [u32] {
            st.history()
        }

        fn reset(&mut self, st: &mut DecodeSession) -> Result<()> {
            self.resets += 1;
            if self.fail_reset_on == Some(self.resets) {
                return Err(EngError::Backend {
                    operation: "fake reset",
                    message: "injected cleanup reset failure".into(),
                });
            }
            self.forward_failed = false;
            st.reset(self)
        }

        fn prefill(&mut self, st: &mut DecodeSession, toks: &[u32]) -> Result<()> {
            let cells = self.running.cells;
            st.prefill(self, toks, cells)
        }

        fn decode(
            &mut self,
            st: &mut DecodeSession,
            generation: &mut GenerationState,
        ) -> Result<DecodeBatch> {
            let limits = Limits {
                eos: &[EOS],
                sampler_vocab: VOCAB,
                context_limit: self.running.cells,
            };
            st.decode(self, generation, &limits)
        }

        fn boundary(&mut self, _st: &mut DecodeSession) {}

        fn has_disk_tier(&self) -> bool {
            self.disk_tier
        }

        fn coalesce_qualified_default(&self) -> bool {
            self.coalesce_qualified
        }

        fn set_tenant_scope(&mut self, scope: Option<&str>) {
            self.tenant_scope = scope.map(str::to_owned);
        }

        fn save_prefix(
            &mut self,
            _st: &DecodeSession,
            key: &[u32],
            _kind: crate::family::session::SaveKind,
        ) -> Result<bool> {
            self.staged = true;
            self.saved.push(self.running.cells);
            self.saved_keys
                .push((self.tenant_scope.clone(), key.to_vec()));
            if self.disk_tier {
                self.disk_entries.push(key.to_vec());
            }
            Ok(true)
        }

        fn restore_prefix(&mut self, _st: &mut DecodeSession, prompt: &[u32]) -> Result<usize> {
            self.restored.push(self.running.cells);
            if self.disk_tier {
                let limit = prompt.len().saturating_sub(1);
                let best = self
                    .disk_entries
                    .iter()
                    .filter(|k| !k.is_empty() && k.len() <= limit && prompt.starts_with(k))
                    .map(Vec::len)
                    .max()
                    .unwrap_or(0);
                return Ok(best);
            }
            Ok(prompt.len() - 1)
        }

        fn prefix_report(&self) -> Option<crate::sched::job::PrefixReport> {
            self.async_h2d_report
        }
    }

    impl PartHost for Fake {
        type Part = FakePart;
        const LABEL: &'static str = "fake";

        fn forward_failed(&self) -> bool {
            self.forward_failed
        }

        fn check_sessions(&self) -> Result<()> {
            if self.refuses {
                return Err(EngError::BadRequest(
                    "the fake step refuses sessions".into(),
                ));
            }
            Ok(())
        }

        fn context_cells(&self) -> usize {
            self.running.cells
        }

        fn part_category_backed_bytes(&self, part: &FakePart) -> Option<(u64, u64, u64)> {
            self.category_hooks
                .then(|| Self::category_backing(part.cells, part.fed).0)
        }

        fn part_category_occupied_bytes(
            &self,
            part: &FakePart,
            materialized_rows: usize,
        ) -> Option<(u64, u64)> {
            self.category_hooks
                .then(|| Self::category_backing(part.cells, materialized_rows).1)
        }

        fn resident_category_backed_bytes(&self) -> Option<(u64, u64, u64)> {
            self.category_hooks
                .then(|| Self::category_backing(self.running.cells, self.running.fed).0)
        }

        fn resident_category_occupied_bytes(&self, materialized_rows: usize) -> Option<(u64, u64)> {
            self.category_hooks
                .then(|| Self::category_backing(self.running.cells, materialized_rows).1)
        }

        fn ceiling_cells(&self) -> usize {
            if let Some(c) = &self.progressive_kv {
                return c.physical_tokens();
            }
            self.ceiling_override.unwrap_or(self.running.cells)
        }

        fn trained_ceiling_cells(&self) -> usize {
            if let Some(c) = &self.progressive_kv {
                return c.logical_max_tokens();
            }
            self.evict_trained_ceiling
                .unwrap_or_else(|| self.ceiling_cells())
        }

        fn invalidate_part_graphs(part: &mut FakePart) {
            part.graph_invalidations += 1;
        }

        fn moe_evict_reclaimable(&self) -> (usize, u64) {
            let rem = self.evict_max_cells.saturating_sub(self.evicted_cells);
            (rem, rem as u64)
        }

        fn expert_reclaim_blocker(&self) -> Option<&'static str> {
            use crate::family::mem::moe_evict::ReclaimDisposition;
            match self.reclaim_disposition_override {
                Some(ReclaimDisposition::ResourceConstrained { reason }) => Some(reason),
                _ => None,
            }
        }

        fn has_evicted_experts(&self) -> bool {
            self.evicted_cells > 0
        }

        fn would_reclaim_for_demand(&self, deficit_bytes: u64, _prefill_active: bool) -> bool {
            deficit_bytes > 0 && self.evicted_cells < self.evict_max_cells
        }

        fn assess_reclaim_for_demand(
            &self,
            deficit_bytes: u64,
            protected_commitments: u64,
            prefill_active: bool,
        ) -> crate::family::mem::moe_evict::ReclaimDisposition {
            self.last_assessed_protected
                .set(Some(protected_commitments));
            if let Some(disp) = self.reclaim_disposition_override {
                return disp;
            }
            use crate::family::mem::moe_evict::{
                EvictPlanReason, PlanFeasibilityReport, ReclaimDisposition,
            };
            if self.would_reclaim_for_demand(deficit_bytes, prefill_active) {
                ReclaimDisposition::Feasible(PlanFeasibilityReport {
                    executable_layers: 1,
                    expected_net_vram_delta_bytes: deficit_bytes.min(i64::MAX as u64) as i64,
                    estimated_migration_bytes: 0,
                    additional_staging_vram_bytes: 0,
                    released_staging_vram_bytes: 0,
                    graph_invalidation_required: true,
                })
            } else {
                ReclaimDisposition::PolicyDeferred {
                    reason: EvictPlanReason::NoPressure,
                }
            }
        }

        fn would_restore_on_slack(&self, slack_bytes: u64, _prefill_active: bool) -> bool {
            self.evicted_cells > 0 && slack_bytes >= 1024
        }

        fn reclaim_experts_for_demand(
            &mut self,
            deficit_bytes: u64,
            _pool_free_cells: usize,
            _prefill_active: bool,
        ) -> Result<((usize, u64), Option<EngError>)> {
            let avail = self.evict_max_cells.saturating_sub(self.evicted_cells);
            let want = (deficit_bytes as usize).min(avail);
            self.evicted_cells += want;
            if want > 0 {
                self.running.graph_invalidations += 1;
            }
            Ok(((want, want as u64), None))
        }

        fn restore_experts_on_slack(
            &mut self,
            slack_bytes: u64,
            _prefill_active: bool,
        ) -> Result<((usize, u64), Option<EngError>)> {
            let give_back = (slack_bytes as usize).min(self.evicted_cells);
            self.evicted_cells -= give_back;
            if give_back > 0 {
                self.running.graph_invalidations += 1;
            }
            Ok(((give_back, give_back as u64), None))
        }

        fn progressive_kv(&self) -> Option<&StepProgressiveKvCoordinator> {
            self.progressive_kv.as_ref()
        }

        fn progressive_kv_mut(&mut self) -> Option<&mut StepProgressiveKvCoordinator> {
            self.progressive_kv.as_mut()
        }

        fn expert_resident_bytes(&self) -> u64 {
            self.expert_resident_bytes
        }

        fn enforce_expert_budget(
            &mut self,
            target_bytes: u64,
            protected_commitments: u64,
        ) -> Result<u64> {
            let call = self.expert_budget_enforcements.len();
            self.expert_budget_enforcements.push(target_bytes);
            self.expert_budget_protected.push(protected_commitments);
            if self.fail_expert_enforce_at == Some(call)
                || self
                    .fail_expert_enforce_from
                    .is_some_and(|from| call >= from)
            {
                return Err(EngError::MemoryPlan(format!(
                    "expert budget {target_bytes} B cannot be met"
                )));
            }
            let before = self.expert_resident_bytes;
            if before > target_bytes {
                self.expert_resident_bytes = target_bytes;
                Ok(before - target_bytes)
            } else {
                Ok(0)
            }
        }

        fn apply_progressive_kv_growth(&mut self, step: &KvGrowthStep) -> Result<()> {
            self.growth_log.push((
                step.new_physical_tokens,
                step.new_expert_budget_bytes,
                self.new_parts,
            ));
            if self.fail_progressive_growth {
                return Err(EngError::Backend {
                    operation: "fake_kv_growth",
                    message: "simulated growth apply failure".to_owned(),
                });
            }
            Ok(())
        }

        fn apply_progressive_kv_contraction(
            &mut self,
            _step: &crate::family::mem::phase_residency::KvContractionStep,
        ) -> Result<()> {
            if self.fail_kv_contraction {
                return Err(EngError::Backend {
                    operation: "fake_kv_contract",
                    message: "simulated contraction failure".to_owned(),
                });
            }
            Ok(())
        }

        fn apply_phase_residency_mode(&mut self, decision: &PhaseDecision) -> Result<()> {
            self.phase_log.push(decision.chosen_mode);
            Ok(())
        }

        fn dynamic_recurrent_backed_sessions(&self) -> Option<usize> {
            self.dynamic_recurrent_backed
        }

        fn new_part(&mut self, cells: usize) -> Result<FakePart> {
            self.new_parts += 1;
            Ok(FakePart {
                cells,
                fed: 0,
                graph_invalidations: 0,
            })
        }

        fn swap_part(&mut self, part: &mut FakePart) {
            if self.strict_h2d_swap {
                assert!(
                    self.active_h2d_owner.is_none(),
                    "an active H2D import must be aborted before its part swaps"
                );
            }
            std::mem::swap(&mut self.running, part);
        }

        fn swap_part_checked(&mut self, part: &mut FakePart) -> Result<()> {
            self.swap_checked_calls += 1;
            if self.refuse_swap_on == Some(self.swap_checked_calls) {
                self.refused_swap =
                    Some([self.running.cells, self.running.fed, part.cells, part.fed]);
                return Err(EngError::Backend {
                    operation: "fake swap",
                    message: "injected refused swap".into(),
                });
            }
            self.swap_part(part);
            Ok(())
        }

        fn shrink_part(&mut self, part: &mut FakePart, cells: usize) -> Result<u64> {
            if !self.linear_shrink {
                return Ok(0);
            }
            let target = cells.max(part.fed.max(1));
            if target >= part.cells {
                return Ok(0);
            }
            let freed = (part.cells - target) as u64 * self.per_cell_bytes;
            part.cells = target;
            Ok(freed)
        }

        fn shrink_resident_kv(&mut self, cells: usize, populated: usize) -> Result<u64> {
            if !self.linear_shrink {
                return Ok(0);
            }
            let target = cells.max(populated.max(1));
            if target >= self.running.cells {
                return Ok(0);
            }
            let freed = (self.running.cells - target) as u64 * self.per_cell_bytes;
            self.running.cells = target;
            Ok(freed)
        }

        fn grow_part(&mut self, part: &mut FakePart, cells: usize) -> Result<()> {
            if let Some(ledger) = &self.bound_ledger {
                let snap = ledger.snapshot();
                let dom = ledger.canonical_device_domain();
                let kv_t = snap
                    .category(
                        dom,
                        crate::family::mem::resource_ledger::ResourceCategory::GlobalKv,
                    )
                    .transient_peak_bytes;
                let rec_t = snap
                    .category(
                        dom,
                        crate::family::mem::resource_ledger::ResourceCategory::RecurrentState,
                    )
                    .transient_peak_bytes;
                self.observed_transient_peaks.push((kv_t, rec_t));
            }
            if self.fail_grow {
                return Err(EngError::MemoryPlan("the card has no room".to_owned()));
            }
            part.cells = cells;
            Ok(())
        }

        fn part_cells(part: &FakePart) -> usize {
            part.cells
        }

        fn part_fed(part: &FakePart) -> usize {
            part.fed
        }

        fn part_bytes_at(&self, cells: usize) -> u64 {
            self.per_session_fixed_bytes
                .saturating_add((cells as u64).saturating_mul(self.per_cell_bytes))
        }

        fn free_device_bytes(&self) -> Option<u64> {
            self.free_bytes
        }

        fn total_device_bytes(&self) -> Option<u64> {
            self.total_bytes
        }

        fn kv_backing_summary(
            &self,
        ) -> crate::family::mem::resource_ledger::PooledKvBackingSummary {
            self.kv_summary_override
                .unwrap_or_else(|| linear_kv_backing_summary(|c| self.part_bytes_at(c)))
        }

        fn for_each_resident_cow_block(&self, f: &mut dyn FnMut(u32)) {
            for &block in &self.resident_cow_blocks {
                f(block);
            }
        }

        fn for_each_part_cow_block(&self, _part: &FakePart, f: &mut dyn FnMut(u32)) {
            for &block in &self.part_cow_blocks {
                f(block);
            }
        }

        fn owned_kv_backing_summary(
            &self,
            active_blocks: &[u32],
            dormant_blocks: &[u32],
        ) -> crate::family::mem::resource_ledger::PooledKvBackingSummary {
            if let Some(probe) = &self.cow_owner_probe {
                *probe.borrow_mut() = (active_blocks.to_vec(), dormant_blocks.to_vec());
            }
            let mut summary = self.kv_backing_summary();
            if let crate::family::mem::resource_ledger::PooledKvBackingSummary::PagedCowPool {
                active_owner_blocks,
                dormant_owner_blocks,
                owner_live_blocks,
                cache_only_blocks,
                ..
            } = &mut summary
            {
                let mut active = active_blocks.to_vec();
                active.sort_unstable();
                active.dedup();
                let mut dormant = dormant_blocks.to_vec();
                dormant.sort_unstable();
                dormant.dedup();
                let mut union = active_blocks.to_vec();
                union.extend_from_slice(dormant_blocks);
                union.sort_unstable();
                union.dedup();
                *active_owner_blocks = Some(active.len());
                *dormant_owner_blocks = Some(dormant.len());
                *owner_live_blocks = Some(union.len());
                *cache_only_blocks = Some(0);
            }
            summary
        }

        fn expert_residency_ledger_input(
            &self,
        ) -> Option<crate::family::mem::resource_ledger::ExpertResidencyLedgerInput> {
            self.expert_ledger_input
        }

        fn resident_fed(&self) -> Option<usize> {
            Some(self.running.fed)
        }

        fn resource_ledger_arc(
            &self,
        ) -> Option<Arc<crate::family::mem::resource_ledger::ResourceLedger>> {
            self.bound_ledger.as_ref().map(Arc::clone)
        }

        fn adopt_initial_ledger(
            &self,
            ledger: &Arc<crate::family::mem::resource_ledger::ResourceLedger>,
        ) {
            self.adopt_calls.set(self.adopt_calls.get() + 1);
            let dom = ledger.canonical_device_domain();
            let total = self.part_bytes_at(self.running.cells);
            let fixed = self.per_session_fixed_bytes;
            let kv = total.saturating_sub(fixed);
            ledger.adopt_preallocated_categories(dom, kv, 0, fixed);
        }

        fn bind_resource_ledger(
            &mut self,
            ledger: &Arc<crate::family::mem::resource_ledger::ResourceLedger>,
        ) {
            self.bound_ledger = Some(Arc::clone(ledger));
        }

        fn finish_save(&mut self) -> Result<()> {
            self.assert_save_on_its_part();
            self.saves += 1;
            self.staged = false;
            if self.fail_save_on == Some(self.saves) {
                return Err(EngError::Backend {
                    operation: "fake",
                    message: "the staged save failed".to_owned(),
                });
            }
            Ok(())
        }

        fn discard_save(&mut self) {
            self.assert_save_on_its_part();
            if self.staged {
                self.discards += 1;
                self.staged = false;
            }
        }

        fn eos_ids(&self) -> Arc<[u32]> {
            Arc::from(vec![EOS])
        }

        fn sampler_vocab(&self) -> usize {
            VOCAB
        }

        fn embedding_rows(&self) -> usize {
            VOCAB
        }

        fn batched(&self) -> bool {
            true
        }

        fn direct_window_rows(&self) -> usize {
            self.direct_rows
        }

        fn step_parts_drawn(
            &mut self,
            parts: &mut [&mut FakePart],
            tokens: &[u32],
            samplers: &[&Sampler],
        ) -> Result<Vec<u32>> {
            assert_eq!(samplers.len(), parts.len());
            self.batches
                .push(parts.iter().map(|part| part.cells).collect());
            for part in parts.iter_mut() {
                part.fed += 1;
            }
            Ok(tokens.iter().map(|&token| next_of(token)).collect())
        }

        fn session_parking_armed(&self) -> bool {
            self.parking_armed
        }

        fn cow_pool_block_headroom(&self) -> Option<(usize, usize, usize)> {
            self.cow_block_headroom
        }

        fn semantic_anchors_armed(&self) -> bool {
            self.anchoring_armed
        }

        fn pressure_demote_armed(&self) -> bool {
            self.pressure_demote_armed
        }

        fn save_semantic_anchor(
            &mut self,
            _st: &DecodeSession,
            key: &[u32],
            kind: AnchorKind,
            cancel: &AtomicBool,
        ) -> Result<bool> {
            let hint = self
                .telemetry
                .as_ref()
                .map(|t| t.take_save_hint())
                .unwrap_or_default();
            self.anchor_save_first_tokens
                .push(key.first().copied().unwrap_or(u32::MAX));
            if self.fail_anchor_plan {
                return Err(EngError::MemoryPlan("simulated park storage full".into()));
            }
            if self.fail_anchor_backend {
                return Err(EngError::Backend {
                    operation: "fake anchor save",
                    message: "simulated device fault".to_owned(),
                });
            }
            if self.anchor_not_saved {
                return Ok(false);
            }
            if cancel.load(std::sync::atomic::Ordering::Relaxed) || key.len() < 2 {
                return Ok(false);
            }
            if let (Some(first), Some(refused)) =
                (key.first().copied(), self.anchor_not_saved_first_token)
                && first == refused
            {
                return Ok(false);
            }
            if let (Some(first), Some(failing)) =
                (key.first().copied(), self.fail_anchor_plan_first_token)
                && first == failing
            {
                return Err(EngError::MemoryPlan("simulated park storage full".into()));
            }
            if let SaveHint::MaterializeBlocksOnly { .. } = hint {
                if let Some(tel) = &self.telemetry {
                    let meta = self
                        .anchors
                        .iter()
                        .map(|(k, _)| {
                            crate::family::session_park::AnchorSlotMeta::untagged(
                                Arc::from(k.as_slice()),
                                (k.len() - 1) / BLOCK_TOKENS,
                                None,
                            )
                        })
                        .collect();
                    tel.set_anchor_meta(meta);
                }
                return Ok(true);
            }
            let owner = match (hint, kind) {
                (SaveHint::DeferBlocks { slot_id }, AnchorKind::TurnPreThink) => Some(slot_id),
                _ => None,
            };
            self.anchors.retain(|(existing, _)| existing != key);
            self.anchors.push((key.to_vec(), kind));
            if let Some(tel) = &self.telemetry {
                tel.set_anchor_gauges(self.anchors.len() as u64, (key.len() * 64) as u64);
                let meta = self
                    .anchors
                    .iter()
                    .map(|(k, _)| {
                        crate::family::session_park::AnchorSlotMeta::untagged(
                            Arc::from(k.as_slice()),
                            (k.len() - 1) / BLOCK_TOKENS,
                            if k.as_slice() == key { owner } else { None },
                        )
                    })
                    .collect();
                tel.set_anchor_meta(meta);
            }
            Ok(true)
        }

        fn peek_semantic_anchor_len(&self, prompt: &[u32], limit: usize) -> usize {
            self.anchors
                .iter()
                .filter(|(key, _)| {
                    key.len() <= limit && key.len() < prompt.len() && prompt.starts_with(key)
                })
                .map(|(key, _)| key.len())
                .max()
                .unwrap_or(0)
        }

        fn restore_semantic_anchor(
            &mut self,
            st: &mut DecodeSession,
            prompt: &[u32],
            limit: usize,
        ) -> Result<usize> {
            let best = self
                .anchors
                .iter()
                .filter(|(key, _)| {
                    key.len() <= limit && key.len() < prompt.len() && prompt.starts_with(key)
                })
                .max_by_key(|(key, _)| key.len())
                .map(|(key, kind)| (key.clone(), *kind));
            let Some((key, kind)) = best else {
                return Ok(0);
            };
            if let Some(tel) = &self.telemetry {
                tel.record_anchor_hit(kind);
            }
            self.running.fed = key.len() - 1;
            st.apply_restored_prefix(&key);
            Ok(key.len())
        }

        fn session_park_telemetry(&self) -> Option<&Arc<SessionParkTelemetry>> {
            self.telemetry.as_ref()
        }

        fn sync_for_reclaim(&mut self) -> Result<()> {
            self.sync_reclaim_calls += 1;
            if self.fail_sync_for_reclaim {
                return Err(EngError::Backend {
                    operation: "fake_sync_for_reclaim",
                    message: "simulated reader/transfer fence failure".into(),
                });
            }
            if let Some((avail, target, bt)) = self.cow_block_headroom {
                self.cow_block_headroom = Some((
                    avail.saturating_add(self.cow_blocks_freed_per_reclaim),
                    target,
                    bt,
                ));
            }
            Ok(())
        }

        fn prefix_store_match_len(&self, prompt: &[u32]) -> usize {
            self.saved_keys
                .iter()
                .filter(|(scope, key)| {
                    *scope == self.tenant_scope
                        && !key.is_empty()
                        && key.len() < prompt.len()
                        && prompt.starts_with(key)
                })
                .map(|(_, key)| key.len())
                .max()
                .unwrap_or(0)
        }

        fn begin_part_h2d_restore(
            &mut self,
            part: &mut FakePart,
            st: &mut DecodeSession,
            prompt: &[u32],
            part_id: u64,
        ) -> Result<Option<usize>> {
            if self.async_h2d_report.is_none()
                || self.active_h2d_owner.is_some()
                || prompt.len() < 2
            {
                return Ok(None);
            }
            let covered = self
                .prefix_store_match_len(prompt)
                .max(if self.saved_keys.is_empty() {
                    prompt.len() - 1
                } else {
                    0
                });
            if covered == 0 {
                return Ok(None);
            }
            assert!(
                part.cells >= covered,
                "begin_part_h2d_restore requires part.cells ({}) >= covered ({covered})",
                part.cells
            );
            part.fed = covered - 1;
            st.apply_restored_prefix(&prompt[..covered]);
            self.aborted_h2d_owner = None;
            self.active_h2d_owner = Some(part_id);
            Ok(Some(covered))
        }

        fn abort_part_h2d_restore(
            &mut self,
            part: &mut FakePart,
            st: &mut DecodeSession,
            part_id: u64,
        ) {
            self.abort_active_h2d_import(part_id, part);
            *st = DecodeSession::default();
        }

        fn step_part_h2d_restore(
            &mut self,
            _part: &mut FakePart,
            _max_chunks: usize,
            _blocking: bool,
        ) -> Result<bool> {
            self.active_h2d_owner = None;
            Ok(true)
        }

        fn active_h2d_owner(&self) -> Option<u64> {
            self.active_h2d_owner
        }

        fn abort_active_h2d_import(&mut self, part_id: u64, part: &mut FakePart) {
            if self.active_h2d_owner == Some(part_id) {
                self.abort_h2d_calls += 1;
                self.active_h2d_owner = None;
                self.aborted_h2d_owner = Some(part_id);
                part.fed = 0;
            }
        }

        fn h2d_aborted_owner(&self) -> Option<u64> {
            self.aborted_h2d_owner
        }

        fn clear_h2d_aborted_owner(&mut self) {
            self.aborted_h2d_owner = None;
        }
    }

    const POOL: usize = 110 * 1024;

    type Engine = PooledSessions<Fake>;
    type Session = PooledSession<FakePart>;

    fn engine(max_seqs: usize) -> (Engine, Session) {
        PooledSessions::new(Fake::new(false), DecodeSession::default(), max_seqs, false)
            .expect("sessions")
    }

    fn refusing(max_seqs: usize, allow_single: bool) -> Result<(Engine, Session)> {
        PooledSessions::new(
            Fake::new(true),
            DecodeSession::default(),
            max_seqs,
            allow_single,
        )
    }

    /// A session of the engine that has consumed `prompt`, leaving its last token pending.
    fn prefilled(engine: &mut Engine, mut session: Session, prompt: &[u32]) -> Session {
        engine
            .reset_for_request(&mut session, prompt.len(), None, false)
            .expect("admitted");
        engine.prefill(&mut session, prompt).expect("prefill");
        session
    }

    fn next_session(engine: &mut Engine, prompt: &[u32]) -> Session {
        let session = engine.new_session().expect("a session");
        prefilled(engine, session, prompt)
    }

    /// Runs one window of the live sessions and returns each row's result.
    fn window(
        engine: &mut Engine,
        sessions: &mut [&mut Session],
        generations: &mut [&mut GenerationState],
    ) -> Vec<Result<DecodeBatch>> {
        decode_window(engine, sessions, generations).expect("window")
    }

    #[test]
    fn pooled_accounting_publishes_complete_pool_backing_and_separates_live_from_retained() {
        use crate::family::mem::resource_ledger::{PhysicalMemoryDomain, ResourceCategory};
        let dom = PhysicalMemoryDomain::DiscreteDevice;
        let mut host = Fake::new(false).with_pooled_accounting();
        host.category_hooks = true;
        let (mut engine, first) =
            PooledSessions::new(host, DecodeSession::default(), 2, false).expect("engine");
        let slot = ExecutorOps::accounting_slot(&engine).expect("slot");

        // Without a worker identity no snapshot is published; the pending facts stay dirty.
        assert!(slot.latest().is_none());
        assert!(!engine.publish_pooled_accounting());
        assert!(slot.latest().is_none());

        slot.set_worker_instance("pooled-accounting-test");
        slot.set_reservation("reservation-a", 1);
        let s1 = prefilled(&mut engine, first, &[1, 2, 3, 4, 5]);
        let s2 = next_session(&mut engine, &[6, 7, 8, 9]);

        // Backing changes publish through the owner slot without waiting for a manual call.
        let report = slot.latest().expect("backing change published a report");
        assert!(report.invariant_holds(), "report: {report:?}");
        let global = report
            .row(dom, ResourceCategory::GlobalKv)
            .expect("global row");
        let sliding = report
            .row(dom, ResourceCategory::SlidingWindowKv)
            .expect("sliding row");
        let recurrent = report
            .row(dom, ResourceCategory::RecurrentState)
            .expect("recurrent row");

        // Resident, swapped session part and the spare idle part are each counted exactly once.
        assert!(global.backed_bytes > 0);
        assert_eq!(global.backed_bytes, sliding.backed_bytes.saturating_mul(10));
        assert_eq!(recurrent.backed_bytes, 3 * 4_096);
        assert!(
            global
                .occupied_bytes
                .is_some_and(|v| v <= global.backed_bytes)
        );
        assert!(
            sliding
                .occupied_bytes
                .is_some_and(|v| v <= sliding.backed_bytes)
        );
        // Both sessions are live (one resident, one active swapped part): nothing retained.
        assert_eq!(global.live_bytes, global.occupied_bytes);
        assert_eq!(sliding.live_bytes, sliding.occupied_bytes);
        assert_eq!(global.retained_bytes, Some(0));
        assert!(global.is_complete() && sliding.is_complete());
        // Per-category planned requirement for the pool is the parent's own commitment fact.
        assert_eq!(global.finalized_requirement_bytes, None);
        assert_eq!(sliding.finalized_requirement_bytes, None);

        // The turn boundary publishes the settled occupancy once; an unchanged boundary then
        // republishes nothing and keeps the same generation.
        let _ = engine.publish_pooled_accounting();
        let generation = slot.published_generation().expect("generation");
        assert!(!engine.publish_pooled_accounting());
        assert_eq!(slot.published_generation(), Some(generation));

        // Dropping a session removes its physical backing from the next publication instead of
        // leaving stale bytes in the published report.
        let backed_before = global.backed_bytes;
        drop(s1);
        drop(s2);
        engine.reclaim();
        let _ = engine.publish_pooled_accounting();
        let after = slot.latest().expect("republished report");
        let global_after = after
            .row(dom, ResourceCategory::GlobalKv)
            .expect("global row");
        assert!(
            global_after.backed_bytes < backed_before,
            "stale backing survived reclamation: before={backed_before}, after={global_after:?}"
        );
        assert!(after.invariant_holds());
    }

    #[test]
    fn pooled_accounting_fallback_keeps_unproven_categories_absent() {
        use crate::family::mem::resource_ledger::{PhysicalMemoryDomain, ResourceCategory};
        let dom = PhysicalMemoryDomain::DiscreteDevice;
        let host = Fake::new(false).with_pooled_accounting();
        let (mut engine, first) =
            PooledSessions::new(host, DecodeSession::default(), 2, false).expect("engine");
        let slot = ExecutorOps::accounting_slot(&engine).expect("slot");
        let _s1 = prefilled(&mut engine, first, &[1, 2, 3, 4, 5]);
        let _s2 = next_session(&mut engine, &[6, 7, 8, 9]);
        slot.set_worker_instance("pooled-fallback-test");
        slot.set_reservation("reservation-b", 1);
        assert!(engine.publish_pooled_accounting());
        let report = slot.latest().expect("published report");
        assert!(report.invariant_holds(), "report: {report:?}");
        let global = report
            .row(dom, ResourceCategory::GlobalKv)
            .expect("global row");
        assert!(global.backed_bytes > 0);
        // The linear summary cannot separate sliding-window backing, so it must stay absent
        // rather than reporting the category as zero and authorizing its release.
        assert!(report.row(dom, ResourceCategory::SlidingWindowKv).is_none());
        assert!(global.occupied_bytes.is_some() && global.live_bytes.is_some());
    }

    #[test]
    fn pooled_accounting_publishes_verified_shared_cow_liveness_from_owner_blocks() {
        use crate::family::mem::resource_ledger::{
            PhysicalMemoryDomain, PooledKvBackingSummary, ResourceCategory,
        };
        let dom = PhysicalMemoryDomain::DiscreteDevice;
        let probe = Rc::new(std::cell::RefCell::new((Vec::new(), Vec::new())));
        let mut host = Fake::new(false).with_pooled_accounting();
        host.kv_summary_override = Some(PooledKvBackingSummary::PagedCowPool {
            fixed_bytes_per_part: 64,
            bytes_per_block: 10,
            block_tokens: 4,
            slab_backed_bytes: 100,
            usable_blocks: 10,
            in_use_blocks: 5,
            shared_blocks: 1,
            logical_ref_blocks: 6,
            evictable_blocks: 1,
            pending_unpin_blocks: 0,
            reserved_private_blocks: 0,
            transient_cow_blocks: 0,
            active_owner_blocks: None,
            dormant_owner_blocks: None,
            owner_live_blocks: None,
            cache_only_blocks: None,
        });
        let host = host.with_cow_owners(vec![1, 2, 3], vec![2, 3, 4], Rc::clone(&probe));
        let (mut engine, first) =
            PooledSessions::new(host, DecodeSession::default(), 2, false).expect("engine");
        let slot = ExecutorOps::accounting_slot(&engine).expect("slot");
        slot.set_worker_instance("pooled-cow-owner-test");
        slot.set_reservation("reservation-cow", 1);
        let _s1 = prefilled(&mut engine, first, &[1, 2, 3, 4, 5]);
        let _s2 = next_session(&mut engine, &[6, 7, 8, 9]);
        assert!(engine.publish_pooled_accounting());
        let report = slot.latest().expect("published report");
        assert!(report.invariant_holds(), "report: {report:?}");
        let global = report
            .row(dom, ResourceCategory::GlobalKv)
            .expect("global row");
        assert_eq!(global.backed_bytes, 100);
        assert_eq!(global.occupied_bytes, Some(50));
        // Shared blocks (2, 3) are counted once across the active handle and every dormant part.
        assert_eq!(global.live_bytes, Some(40));
        assert_eq!(global.retained_bytes, Some(10));
        assert!(global.is_complete());
        let (active, dormant) = &*probe.borrow();
        assert_eq!(active, &vec![1, 2, 3]);
        assert!(dormant.contains(&2) && dormant.contains(&3) && dormant.contains(&4));
        assert!(
            !dormant.contains(&1),
            "resident-only block reported dormant"
        );
        // Every retained/reclaimable block stays covered by the lifecycle invariant.
        assert!(global.live_bytes.unwrap() <= global.occupied_bytes.unwrap());
    }

    #[test]
    fn pooled_progressive_sync_publishes_joint_kv_and_expert_without_clobbering_owner_liveness() {
        use crate::family::mem::resource_ledger::{
            ExpertResidencyLedgerInput, PhysicalMemoryDomain, PooledKvBackingSummary,
            ResourceCategory, ResourceLedger,
        };
        let dom = PhysicalMemoryDomain::DiscreteDevice;
        let ledger = Arc::new(ResourceLedger::discrete(24 << 30, 64 << 30));
        let probe = Rc::new(std::cell::RefCell::new((Vec::new(), Vec::new())));
        let mut host = fake_with_progressive_kv(65_536, false).with_pooled_accounting();
        host.bound_ledger = Some(Arc::clone(&ledger));
        host.kv_summary_override = Some(PooledKvBackingSummary::PagedCowPool {
            fixed_bytes_per_part: 64,
            bytes_per_block: 10,
            block_tokens: 4,
            slab_backed_bytes: 100,
            usable_blocks: 10,
            in_use_blocks: 5,
            shared_blocks: 1,
            logical_ref_blocks: 6,
            evictable_blocks: 1,
            pending_unpin_blocks: 0,
            reserved_private_blocks: 0,
            transient_cow_blocks: 0,
            active_owner_blocks: None,
            dormant_owner_blocks: None,
            owner_live_blocks: None,
            cache_only_blocks: None,
        });
        host.expert_ledger_input = Some(ExpertResidencyLedgerInput {
            logical_expert_bytes: 2 << 30,
            occupancy: crate::expert_tier::LayerOccupancySnapshot {
                resident_bytes: 400,
                staging_bytes: 20,
                reclaimable_bytes: 100,
                pinned_live_bytes: 300,
                resident_blocks: 4,
                ..crate::expert_tier::LayerOccupancySnapshot::default()
            },
            device_staging_bytes: 0,
            device_staging_reclaimable_bytes: 0,
            host_pinned_expert_bytes: 50,
            host_pinned_staging_bytes: 4,
            host_pageable_staging_bytes: 0,
            transient_migration_bytes: 0,
            adopt_preallocated: false,
        });
        let host = host.with_cow_owners(vec![1, 2, 3], vec![2, 3, 4], Rc::clone(&probe));
        let (mut engine, first) =
            PooledSessions::new(host, DecodeSession::default(), 2, false).expect("engine");
        let _s1 = prefilled(&mut engine, first, &[1, 2, 3, 4, 5]);
        engine.sync_allocated_cells();
        let snap = ledger.snapshot();
        let kv = snap.category(dom, ResourceCategory::GlobalKv);
        assert_eq!(kv.backed_bytes, 100);
        assert_eq!(kv.occupied_bytes, 50);
        assert_eq!(
            kv.live_bytes, 40,
            "verified CoW owner liveness must survive coordinator sync"
        );
        assert_eq!(kv.reclaimable_bytes, 10);
        assert_eq!(
            kv.shared_bytes, 10,
            "shared-block metrics must not be clobbered"
        );
        let experts = snap.category(dom, ResourceCategory::ExpertWeights);
        assert_eq!(experts.backed_bytes, 400);
        assert_eq!(experts.live_bytes, 300);
        assert!(
            experts.logical_bytes >= 2 << 30,
            "model logical expert total comes from the shared arbitrator geometry"
        );
        assert_eq!(
            snap.category(dom, ResourceCategory::StagingBuffers)
                .backed_bytes,
            20
        );
        assert_eq!(
            snap.category(
                PhysicalMemoryDomain::HostRam,
                ResourceCategory::ExpertWeights
            )
            .pinned_bytes,
            50
        );
        let recurrent = snap
            .category(dom, ResourceCategory::RecurrentState)
            .backed_bytes;
        assert!(recurrent > 0);
        let total_expected = 100 + recurrent + 400 + 20;
        assert_eq!(
            snap.domain(dom).committed_physical_bytes(),
            total_expected,
            "coordinated publication charges actual KV and expert backing once each"
        );
    }

    #[test]
    fn pooled_linear_contraction_reclaims_backed_bytes_and_preserves_materialized_rows() {
        let mut fake = Fake::new(false);
        fake.running.cells = 32_768;
        fake.running.fed = 20_000;
        fake.per_cell_bytes = 4_096;
        fake.linear_shrink = true;
        let (mut engine, _first) =
            PooledSessions::new(fake, DecodeSession::default(), 1, false).expect("engine");
        // No session is resident: the spare state is contracted toward the rung, clamped above
        // its materialized rows.
        engine.step.running.cells = 32_768;
        engine.step.running.fed = 20_000;
        let before = engine.step.running.cells;
        let freed = engine.contract_linear_parts(16_384).expect("contract");
        assert_eq!(engine.step.running.cells, 20_000);
        assert_eq!(before - engine.step.running.cells, 12_768);
        assert_eq!(freed, 12_768 * 4_096);
        // A second call at the same target is a no-op and reports no reclaimed bytes.
        assert_eq!(engine.contract_linear_parts(16_384).expect("noop"), 0);
        assert_eq!(engine.step.running.cells, 20_000);
    }

    #[test]
    fn pooled_progressive_growth_records_actual_kv_backing_without_billing_expert_plan() {
        use crate::family::mem::resource_ledger::ResourceCategory;
        let mut fake = fake_with_progressive_kv(65_536, false);
        fake.per_cell_bytes = 1_024;
        let (mut engine, first) =
            PooledSessions::new(fake, DecodeSession::default(), 2, false).expect("engine");
        let _s1 = prefilled(&mut engine, first, &[1, 2, 3]);
        let snapshot = engine.ledger.snapshot();
        let dom = engine.ledger.canonical_device_domain();
        let kv = snapshot.category(dom, ResourceCategory::GlobalKv);
        let experts = snapshot.category(dom, ResourceCategory::ExpertWeights);
        let coord = engine.step.progressive_kv().expect("coordinator");
        // The actual pooled part backing (cells * stride), not the much larger rung geometry.
        assert!(kv.backed_bytes > 0);
        assert!(
            kv.backed_bytes < coord.current_kv_bytes(),
            "actual backing {} must stay below rung geometry {}",
            kv.backed_bytes,
            coord.current_kv_bytes()
        );
        // The coordinator records the config's full logical reservation (fixed base plus
        // logical-max positions at the configured stride), distinct from actual backing.
        assert_eq!(kv.logical_bytes, 64 * 1024 * 1024 + 65_536 * 10_880);
        // The arbitrator's expert plan is a budget, not physical backing; the real expert
        // store owns ExpertWeights, so the coordinator must not bill the plan here.
        assert_eq!(experts.backed_bytes, 0);
        assert!(kv.reclaimable_bytes <= kv.backed_bytes);
        assert_eq!(kv.live_bytes, kv.occupied_bytes);
    }

    /// The tokens one prompt generates alone on a one-session engine.
    fn solo(prompt: &[u32], limit: u32) -> Vec<u32> {
        let (mut engine, first) = engine(1);
        let mut session = prefilled(&mut engine, first, prompt);
        let mut generation = generation(limit);
        let mut tokens = Vec::new();
        loop {
            let batch = engine
                .decode(&mut session, &mut generation)
                .expect("decode");
            tokens.extend(&batch.tokens);
            if batch.finish.is_some() {
                return tokens;
            }
        }
    }

    #[test]
    fn a_session_dropped_after_a_failed_setup_gives_its_cells_back() {
        let (mut sessions, mut first) = engine(8);
        sessions
            .reset_for_request(&mut first, 100_000, None, false)
            .expect("the first request holds its prompt");
        assert!(sessions.pool.free() < POOL / 8);
        // The worker drops a session whose setup failed; its part still runs in the step.
        drop(first);
        assert!(
            sessions.can_admit_session(),
            "the dropped session's cells are reclaimable"
        );
        let mut second = sessions
            .new_session()
            .expect("the next request is admitted");
        assert_eq!(sessions.pool.free(), POOL - INITIAL_CELLS);
        sessions
            .reset_for_request(&mut second, 100_000, None, false)
            .expect("and holds the same prompt");
    }

    #[test]
    fn a_dropped_session_discards_its_staged_save_instead_of_publishing_it() {
        let (mut sessions, mut first) = engine(8);
        sessions
            .reset_for_request(&mut first, 4, None, false)
            .expect("the first request holds its prompt");
        assert!(
            sessions
                .save_prefix(&first, &[7, 7], crate::family::session::SaveKind::Tip)
                .expect("the save is staged over the resident part")
        );
        drop(first);
        let mut second = sessions
            .new_session()
            .expect("the next request is admitted over the reclaimed part");
        sessions
            .reset_for_request(&mut second, 4, None, false)
            .expect("and holds the same prompt");
        assert_eq!(
            (sessions.step.discards, sessions.step.staged),
            (1, false),
            "the orphan's staged save was discarded, not left for a later finish"
        );
    }

    /// Resizing a peer while the session that staged a save is resident finishes that save on
    /// the owner's part first: the step changes places only after it.
    #[test]
    fn resizing_a_peer_finishes_the_live_owners_staged_save() {
        let (mut sessions, mut first) = engine(2);
        sessions
            .reset_for_request(&mut first, 100, None, false)
            .expect("sized");
        sessions.prefill(&mut first, &[1, 2, 3]).expect("prefill");
        assert!(
            sessions
                .save_prefix(&first, &[1, 2, 3], crate::family::session::SaveKind::Tip)
                .expect("staged")
        );
        assert!(sessions.step.staged);
        let mut peer = sessions.new_session().expect("admit a peer");
        let saves = sessions.step.saves;
        sessions.resize(&mut peer, 4_000).expect("resize the peer");
        assert!(
            !sessions.step.staged,
            "the owner's save finished before the step changed places"
        );
        assert_eq!(sessions.step.saves, saves + 1);
        assert_eq!(sessions.step.discards, 0);
    }

    #[test]
    fn a_dropped_session_does_not_refuse_a_long_prompt_on_an_empty_pool() {
        let (mut sessions, mut first) = engine(2);
        sessions
            .reset_for_request(&mut first, 100, None, false)
            .expect("the first request holds its prompt and a little room");
        assert_eq!(sessions.step.context_cells(), 2 * INITIAL_CELLS);
        drop(first);
        let mut lone = sessions.new_session().expect("admitted");
        sessions
            .reset_for_request(&mut lone, 70_000, None, false)
            .expect("a long prompt is served while the pool is empty");
        assert!(sessions.step.context_cells() >= 70_000);
    }

    #[test]
    fn a_live_session_keeps_its_cells() {
        let (mut sessions, mut first) = engine(8);
        sessions
            .reset_for_request(&mut first, 112_000, None, false)
            .expect("the first request holds the pool");
        assert!(!sessions.orphaned());
        assert_eq!(sessions.pool.free(), 0);
        assert!(matches!(
            sessions.new_session(),
            Err(EngError::MemoryPlan(_))
        ));
    }

    #[test]
    fn a_session_grows_with_its_prompt_and_keeps_where_it_was() {
        let (mut sessions, _first) = engine(4);
        let mut grower = sessions.new_session().expect("a session");
        assert_eq!(sessions.held_cells(&grower), INITIAL_CELLS);
        let prompt = vec![1u32; 3000];
        sessions
            .prefill(&mut grower, &prompt[..1000])
            .expect("fits");
        assert_eq!(sessions.held_cells(&grower), INITIAL_CELLS);
        sessions
            .prefill(&mut grower, &prompt[1000..])
            .expect("grows");
        let held = sessions.held_cells(&grower);
        assert!(held > 3000 && held % INITIAL_CELLS == 0, "{held}");
        assert_eq!(sessions.pool.free(), POOL - INITIAL_CELLS - held);
        // The sequence went on where it was: it consumed all but the pending token.
        sessions.deactivate().expect("the part goes to its slot");
        let part = grower.slot.inner.borrow().part.expect("part");
        assert_eq!(part.fed, 2999);
    }

    #[test]
    fn a_window_of_rows_equals_each_row_alone_through_one_batched_step() {
        let (mut engine, first) = engine(4);
        let mut a = prefilled(&mut engine, first, &[1, 2]);
        let mut b = next_session(&mut engine, &[5]);
        let mut c = next_session(&mut engine, &[0, 3, 4]);
        let (mut ga, mut gb, mut gc) = (generation(12), generation(12), generation(12));
        let mut got = [Vec::new(), Vec::new(), Vec::new()];
        let mut live = vec![0usize, 1, 2];
        while !live.is_empty() {
            let batches = {
                let mut rows: Vec<&mut Session> = Vec::new();
                let mut gens: Vec<&mut GenerationState> = Vec::new();
                for (index, (session, generation)) in
                    [(&mut a, &mut ga), (&mut b, &mut gb), (&mut c, &mut gc)]
                        .into_iter()
                        .enumerate()
                {
                    if live.contains(&index) {
                        rows.push(session);
                        gens.push(generation);
                    }
                }
                window(&mut engine, &mut rows, &mut gens)
            };
            let mut finished = Vec::new();
            for (&index, batch) in live.iter().zip(batches) {
                let batch = batch.expect("row");
                got[index].extend(&batch.tokens);
                if batch.finish.is_some() {
                    finished.push(index);
                }
            }
            live.retain(|index| !finished.contains(index));
        }
        assert_eq!(got[0], solo(&[1, 2], 12));
        assert_eq!(got[1], solo(&[5], 12));
        assert_eq!(got[2], solo(&[0, 3, 4], 12));
        // The prompt [5] runs into EOS (9) mid-window: 6, 7, 8, 9.
        assert_eq!(got[1].last(), Some(&EOS));
        assert!(!engine.step.batches.is_empty(), "the rows were batched");
    }

    #[test]
    fn pooled_window_uses_the_host_runtime_direct_width() {
        let (mut engine, first) = engine(5);
        engine.step.direct_rows = 3;
        let prompts = [1u32, 2, 3, 4, 5];
        let mut sessions = vec![prefilled(&mut engine, first, &[prompts[0]])];
        for &token in &prompts[1..] {
            sessions.push(next_session(&mut engine, &[token]));
        }
        let mut generations: Vec<_> = (0..prompts.len()).map(|_| generation(2)).collect();
        let mut rows: Vec<_> = sessions.iter_mut().collect();
        let mut gens: Vec<_> = generations.iter_mut().collect();
        let batches = window(&mut engine, &mut rows, &mut gens);
        assert_eq!(batches.len(), prompts.len());
        let widths: Vec<usize> = engine.step.batches.iter().map(Vec::len).collect();
        assert_eq!(widths, vec![3, 2]);
        for (batch, &token) in batches.iter().zip(&prompts) {
            assert_eq!(batch.as_ref().unwrap().tokens, vec![next_of(token)]);
        }
    }

    #[test]
    fn a_row_that_reaches_its_limit_ends_alone() {
        let (mut engine, first) = engine(2);
        let mut a = prefilled(&mut engine, first, &[1]);
        let mut b = next_session(&mut engine, &[2]);
        let (mut ga, mut gb) = (generation(2), generation(8));
        let first_window = window(&mut engine, &mut [&mut a, &mut b], &mut [&mut ga, &mut gb]);
        assert!(
            first_window
                .iter()
                .all(|row| row.as_ref().is_ok_and(|b| b.finish.is_none()))
        );
        let second = window(&mut engine, &mut [&mut a, &mut b], &mut [&mut ga, &mut gb]);
        let ended = second[0].as_ref().expect("row a");
        assert!(
            matches!(ended.finish, Some(DecodeFinish::Length)),
            "{ended:?}"
        );
        let alive = second[1].as_ref().expect("row b");
        assert!(alive.finish.is_none());
        assert!(!alive.tokens.is_empty());
    }

    #[test]
    fn a_row_with_a_recording_request_takes_the_logits_rows_and_the_others_still_serve() {
        let (mut engine, first) = engine(2);
        let mut a = prefilled(&mut engine, first, &[1, 2]);
        let mut b = next_session(&mut engine, &[5]);
        let (mut ga, mut gb) = (generation(4), generation(4));
        let _capture = gb.sampler.arm_capture(8);
        let results = window(&mut engine, &mut [&mut a, &mut b], &mut [&mut ga, &mut gb]);
        let (ra, rb) = (
            results[0].as_ref().expect("a"),
            results[1].as_ref().expect("b"),
        );
        assert_eq!(ra.tokens, vec![next_of(2)]);
        assert_eq!(rb.tokens, vec![next_of(5)]);
        assert!(
            engine.step.batches.is_empty(),
            "the window took the host walk"
        );
        // Once the recording request is gone, the same sessions batch again.
        let (mut gc, mut gd) = (generation(4), generation(4));
        let again = window(&mut engine, &mut [&mut a, &mut b], &mut [&mut gc, &mut gd]);
        assert_eq!(again.len(), 2);
        assert_eq!(engine.step.batches.len(), 1);
    }

    #[test]
    fn a_row_that_cannot_be_brought_to_the_step_is_refused_alone() {
        let (mut engine, first) = engine(3);
        let mut a = prefilled(&mut engine, first, &[1, 2]);
        let mut b = next_session(&mut engine, &[5]);
        let mut c = next_session(&mut engine, &[0, 3]);
        let (mut ga, mut gb, mut gc) = (generation(4), generation(4), generation(4));
        // The finish of the staged save fails when the window first brings the second row.
        engine.step.fail_save_on = Some(engine.step.saves + 2);
        let results = window(
            &mut engine,
            &mut [&mut a, &mut b, &mut c],
            &mut [&mut ga, &mut gb, &mut gc],
        );
        assert!(results[0].is_ok(), "row a serves");
        assert!(results[1].is_err(), "row b is refused alone");
        assert!(results[2].is_ok(), "row c serves");
        // The refusal belongs to that window: the next one serves every row.
        let next = window(
            &mut engine,
            &mut [&mut a, &mut b, &mut c],
            &mut [&mut ga, &mut gb, &mut gc],
        );
        assert!(next.iter().all(Result::is_ok));
    }

    #[test]
    fn a_row_that_fills_its_cells_grows_and_goes_on() {
        let (mut engine, first) = engine(2);
        let prompt = vec![1u32; INITIAL_CELLS - 1];
        let mut a = engine.new_session().expect("a");
        engine.prefill(&mut a, &prompt).expect("prefill a");
        let mut b = first;
        engine.prefill(&mut b, &prompt).expect("prefill b");
        let (mut ga, mut gb) = (generation(8), generation(8));
        for _ in 0..3 {
            let step = window(&mut engine, &mut [&mut a, &mut b], &mut [&mut ga, &mut gb]);
            assert!(step.iter().all(Result::is_ok), "{step:?}");
        }
        // Past 1024 positions each row holds more cells, and its tokens are those of a lone run.
        assert!(engine.held_cells(&a) > INITIAL_CELLS);
        assert!(engine.held_cells(&b) > INITIAL_CELLS);
    }

    #[test]
    fn a_row_the_pool_cannot_grow_is_refused_alone_and_no_neighbour_is_touched() {
        let (mut engine, first) = engine(3);
        let prompt = vec![1u32; INITIAL_CELLS - 1];
        let mut small = first;
        engine.prefill(&mut small, &prompt).expect("prefill");
        let mut big = engine.new_session().expect("big");
        engine
            .reset_for_request(&mut big, 111_000, None, false)
            .expect("the second request takes the rest of the pool");
        assert_eq!(engine.pool.free(), 0);
        let big_prompt = vec![2u32; 111_000];
        engine.prefill(&mut big, &big_prompt).expect("prefill big");
        let (mut gs, mut gb) = (generation(8), generation(8));
        let before = engine.held_cells(&big);
        let mut refused = false;
        for _ in 0..4 {
            let step = window(
                &mut engine,
                &mut [&mut small, &mut big],
                &mut [&mut gs, &mut gb],
            );
            assert!(step[1].is_ok(), "the neighbour goes on: {step:?}");
            if let Err(error) = &step[0] {
                assert!(matches!(error, EngError::MemoryPlan(_)), "{error:?}");
                refused = true;
                break;
            }
        }
        assert!(refused, "the row that cannot grow is refused");
        assert_eq!(
            engine.held_cells(&small),
            INITIAL_CELLS,
            "it keeps its planes"
        );
        assert_eq!(
            engine.held_cells(&big),
            before,
            "the neighbour's cells are untouched"
        );
    }

    #[test]
    fn a_growth_that_fails_on_the_card_leaves_the_session_as_it_was() {
        let (mut engine, first) = engine(2);
        let mut a = first;
        engine
            .prefill(&mut a, &vec![1u32; INITIAL_CELLS - 1])
            .expect("fits");
        engine.step.fail_grow = true;
        let free = engine.pool.free();
        let result = engine.prefill(&mut a, &[1, 2, 3]);
        assert!(matches!(result, Err(EngError::MemoryPlan(_))), "{result:?}");
        assert_eq!(engine.held_cells(&a), INITIAL_CELLS);
        assert_eq!(engine.pool.free(), free, "the lease follows the planes");
    }

    /// A start that named no session count and whose step cannot host sessions (tiered experts)
    /// serves its one session over the step's own planes: the executor builds, serves one request
    /// with the whole pool, and says busy to a second one.
    #[test]
    fn a_step_that_cannot_host_sessions_serves_one_for_a_start_that_named_no_count() {
        let (mut sessions, mut first) = refusing(8, true).expect("one session");
        assert_eq!(sessions.max_seqs(), 1);
        sessions
            .reset_for_request(&mut first, 100, None, false)
            .expect("the one session takes the pool");
        assert_eq!(sessions.step.context_cells(), POOL);
        assert!(!sessions.can_admit_session());
        assert!(matches!(
            sessions.new_session(),
            Err(EngError::MemoryPlan(_))
        ));
    }

    /// The worker drops a session whose setup failed and asks for another: the planes pass on.
    #[test]
    fn a_dropped_one_session_hands_its_planes_to_the_next() {
        let (mut sessions, first) = refusing(8, true).expect("one session");
        drop(first);
        assert!(sessions.can_admit_session());
        let mut next = sessions.new_session().expect("the planes pass on");
        sessions
            .reset_for_request(&mut next, 100, None, false)
            .expect("and serve a request");
        assert_eq!(sessions.step.context_cells(), POOL);
        assert_eq!(sessions.pool.free(), POOL - 2 * INITIAL_CELLS);
    }

    /// The one session of a step that cannot host more holds the cells of its tokens too: its
    /// lease grows through the shared rule as it decodes, the step's own planes stay as they are,
    /// and a growth the pool cannot fund refuses that session alone with its cells unchanged.
    #[test]
    fn the_one_session_of_a_single_step_grows_its_cells_as_it_decodes() {
        let (mut sessions, mut one) = refusing(8, true).expect("one session");
        sessions
            .reset_for_request(&mut one, 100, None, false)
            .expect("sized to the prompt and a little room");
        assert_eq!(sessions.held_cells(&one), 2 * INITIAL_CELLS);
        assert_eq!(sessions.pool.free(), POOL - 2 * INITIAL_CELLS);
        sessions
            .prefill(&mut one, &vec![1u32; 3000])
            .expect("the prompt grows the lease");
        let held = sessions.held_cells(&one);
        assert!(held > 3000 && held % INITIAL_CELLS == 0, "{held}");
        assert_eq!(sessions.pool.free(), POOL - held);
        assert_eq!(
            sessions.step.context_cells(),
            POOL,
            "the planes are the step's own"
        );
        // A pool that cannot fund the next growth refuses it and leaves the lease as it was.
        let rest = sessions.pool.free();
        let hold = sessions
            .pool
            .lease_for(rest, sessions.ceiling)
            .expect("the rest of the pool");
        let result = sessions.prefill(&mut one, &vec![2u32; held]);
        assert!(matches!(result, Err(EngError::MemoryPlan(_))), "{result:?}");
        assert_eq!(sessions.held_cells(&one), held);
        drop(hold);
    }

    /// A failed `new_session` after the dropped session was reclaimed leaves the step with no
    /// resident session: the next request must still be admitted.
    #[test]
    fn a_failed_new_session_does_not_lock_the_one_session_step() {
        let (mut sessions, first) = refusing(8, true).expect("one session");
        drop(first);
        // The reclaim in `new_session` frees the planes; a pool that cannot lease fails the call.
        sessions.reclaim();
        assert!(sessions.resident.is_none());
        let hold = sessions
            .pool
            .lease_for(sessions.ceiling, sessions.ceiling)
            .expect("the pool is whole");
        assert!(matches!(
            sessions.new_session(),
            Err(EngError::MemoryPlan(_))
        ));
        assert!(
            sessions.can_admit_session(),
            "no resident session means the step is free"
        );
        drop(hold);
        let mut second = sessions
            .new_session()
            .expect("the second request is admitted");
        sessions
            .reset_for_request(&mut second, 100, None, false)
            .expect("and served");
    }

    /// A start that named more than one session asked for what the step cannot do: it is refused.
    #[test]
    fn a_named_session_count_on_a_step_that_cannot_host_sessions_is_refused() {
        assert!(matches!(refusing(4, false), Err(EngError::BadRequest(_))));
    }

    /// A session grown from a small start sits below the ceiling: the prefix store still takes its
    /// entry, and a second session restores it.
    #[test]
    fn a_session_below_the_ceiling_saves_and_a_second_restores_the_entry() {
        let (mut engine, mut a) = engine(4);
        engine
            .reset_for_request(&mut a, 100, None, false)
            .expect("a is sized to its prompt");
        engine.prefill(&mut a, &[1, 2, 3, 4]).expect("prefill");
        assert!(engine.held_cells(&a) < POOL);
        let saved = engine
            .save_prefix(&a, &[1, 2, 3, 4], crate::family::session::SaveKind::Tip)
            .expect("save");
        assert!(saved, "a session below the ceiling saves");
        assert_eq!(engine.step.saved, vec![2 * INITIAL_CELLS]);
        let mut b = engine.new_session().expect("b");
        engine
            .reset_for_request(&mut b, 100, None, false)
            .expect("b is sized to its prompt");
        let covered = engine
            .restore_prefix(&mut b, &[1, 2, 3, 4, 5])
            .expect("restore");
        assert_eq!(covered, 4);
        assert_eq!(engine.step.restored, vec![2 * INITIAL_CELLS]);
    }

    /// A growth between a staged save and its finish completes the save first: the staged copy
    /// names the lineage of the part that is leaving the step.
    #[test]
    fn a_session_grown_after_a_staged_save_completes_the_save_first() {
        let (mut engine, mut a) = engine(2);
        engine
            .reset_for_request(&mut a, 100, None, false)
            .expect("sized");
        engine.prefill(&mut a, &[1, 2, 3]).expect("prefill");
        assert!(
            engine
                .save_prefix(&a, &[1, 2, 3], crate::family::session::SaveKind::Tip)
                .expect("staged")
        );
        assert!(engine.step.staged);
        let before = engine.step.saves;
        engine
            .prefill(&mut a, &vec![1u32; 3000])
            .expect("grows past its cells");
        assert!(
            !engine.step.staged,
            "the save finished before the planes moved"
        );
        assert!(engine.step.saves > before);
    }

    /// A staged save that cannot finish refuses the growth, and the session keeps its cells.
    #[test]
    fn a_growth_whose_staged_save_cannot_finish_leaves_the_session_as_it_was() {
        let (mut engine, mut a) = engine(2);
        engine
            .reset_for_request(&mut a, 100, None, false)
            .expect("sized");
        engine.prefill(&mut a, &[1, 2, 3]).expect("prefill");
        assert!(
            engine
                .save_prefix(&a, &[1, 2, 3], crate::family::session::SaveKind::Tip)
                .expect("staged")
        );
        engine.step.fail_save_on = Some(engine.step.saves + 1);
        let held = engine.held_cells(&a);
        let free = engine.pool.free();
        assert!(engine.prefill(&mut a, &vec![1u32; 3000]).is_err());
        assert_eq!(engine.held_cells(&a), held);
        assert_eq!(engine.pool.free(), free, "the lease follows the planes");
    }

    /// The old planes stay until the copy ends, so a card with room for the new planes alone is
    /// too short: the session retries at exactly the cells it needs, and a card short of that
    /// refuses it, naming the session and the bytes.
    #[test]
    fn a_growth_the_card_cannot_hold_beside_the_old_planes_retries_at_the_need_and_then_refuses() {
        let (mut engine, mut a) = engine(2);
        let mut b = engine.new_session().expect("b");
        // Room for 1500 cells of planes but not for the 2048 the rule asks for.
        engine.step.free_bytes = Some(1600);
        engine
            .prefill(&mut b, &vec![1u32; 1500])
            .expect("grows to exactly its need");
        assert_eq!(engine.held_cells(&b), 1501);
        // Room for less than the need: refused, the session as it was.
        engine.step.free_bytes = Some(1200);
        let held = engine.held_cells(&a);
        let free = engine.pool.free();
        let result = engine.prefill(&mut a, &vec![1u32; 3000]);
        let Err(EngError::MemoryPlan(message)) = result else {
            panic!("a memory-plan refusal, got {result:?}");
        };
        assert!(message.contains("session"), "{message}");
        assert!(message.contains("1200 B"), "{message}");
        assert_eq!(engine.held_cells(&a), held);
        assert_eq!(engine.pool.free(), free);
    }

    /// An oversize prompt gets the structured error the server compacts to, not the pool's text.
    #[test]
    fn a_prompt_above_the_ceiling_is_refused_with_the_structured_error() {
        let (mut engine, mut a) = engine(2);
        let result = engine.prefill(&mut a, &vec![1u32; POOL]);
        assert!(
            matches!(
                result,
                Err(EngError::PromptTooLong {
                    limit_tokens,
                    ..
                }) if limit_tokens == (POOL - 1) as u64
            ),
            "{result:?}"
        );
    }

    /// A refusal to grow names the session and the shortfall.
    #[test]
    fn a_refusal_to_grow_names_the_session_and_the_cells_it_lacks() {
        let (mut engine, first) = engine(3);
        let mut small = first;
        engine
            .prefill(&mut small, &vec![1u32; INITIAL_CELLS - 1])
            .expect("fits");
        let mut big = engine.new_session().expect("big");
        engine
            .reset_for_request(&mut big, 111_000, None, false)
            .expect("takes the rest");
        let result = engine.prefill(&mut small, &vec![1u32; INITIAL_CELLS + 5]);
        let Err(EngError::MemoryPlan(message)) = result else {
            panic!("a memory-plan refusal, got {result:?}");
        };
        assert!(
            message.contains(&format!("session {}", small.serial)),
            "{message}"
        );
        assert!(message.contains("more cells"), "{message}");
    }

    #[test]
    fn parking_seed_and_idle_turn_end_reclaim_part_and_cells_and_restore_turn() {
        let mut step = Fake::new(false);
        step.parking_armed = true;
        step.anchoring_armed = true;
        step.telemetry = Some(Arc::new(SessionParkTelemetry::default()));
        let (mut engine, mut seed) =
            PooledSessions::new(step, DecodeSession::default(), 4, false).expect("engine");
        assert!(!engine.session_has_part(&seed));
        assert_eq!(engine.session_lease_cells(&seed), 0);
        assert_eq!(engine.pool.free(), POOL);

        engine
            .reset_for_request(&mut seed, 8, Some(4), false)
            .expect("reset");
        assert!(engine.session_has_part(&seed));
        assert!(engine.session_lease_cells(&seed) > 0);
        engine.prefill(&mut seed, &[1, 2, 3, 4]).expect("prefill");

        let cancel = AtomicBool::new(false);
        let parked = engine
            .park_idle_session_impl(&mut seed, ParkReason::IdleTurnEnd, &cancel)
            .expect("park");
        assert!(parked);
        assert!(!engine.session_has_part(&seed));
        assert_eq!(engine.session_lease_cells(&seed), 0);
        assert_eq!(engine.pool.free(), POOL);

        // Next turn re-allocates and restores the saved semantic anchor.
        engine
            .reset_for_request(&mut seed, 6, Some(4), false)
            .expect("reset2");
        let restored = engine
            .restore_prefix_under(&mut seed, &[1, 2, 3, 4, 5, 6], 5)
            .expect("restore");
        assert_eq!(restored, 4);
        assert_eq!(engine.history(&seed), &[1, 2, 3, 4]);

        let snap = engine.session_park_telemetry_arc().expect("tel").snapshot();
        assert!(snap.armed);
        assert_eq!(snap.park_seed_idle, 1);
        assert_eq!(snap.park_idle_turn_end, 1);
        assert!(snap.reclaimed_cells_total >= INITIAL_CELLS as u64);
    }

    #[test]
    fn memory_pressure_reclaims_unparked_idle_slot_and_preserves_active_session() {
        let mut step = Fake::new(false);
        step.parking_armed = true;
        let (mut engine, mut a) =
            PooledSessions::new(step, DecodeSession::default(), 4, false).expect("engine");
        engine
            .reset_for_request(&mut a, 100, None, false)
            .expect("a");
        let mut b = engine.new_session().expect("b");
        engine
            .reset_for_request(&mut b, 200, None, false)
            .expect("b");
        // Mark `a` idle without dropping its part yet, then trigger pressure on `new_session`.
        a.slot.inner.borrow_mut().idle = true;
        engine.track_idle_slot(&a.slot);
        let b_cells_before = engine.session_lease_cells(&b);
        let c = engine.new_session().expect("c triggers reclaim");
        assert!(!engine.session_has_part(&a));
        assert_eq!(engine.session_lease_cells(&a), 0);
        assert!(engine.session_has_part(&b));
        assert_eq!(engine.session_lease_cells(&b), b_cells_before);
        assert!(engine.session_has_part(&c));
        let snap = engine.session_park_telemetry_arc().expect("tel").snapshot();
        assert_eq!(snap.park_memory_pressure, 1);
    }

    #[test]
    fn cancelled_parking_reclaims_resources_without_saving_anchor() {
        let mut step = Fake::new(false);
        step.parking_armed = true;
        step.anchoring_armed = true;
        let (mut engine, mut s) =
            PooledSessions::new(step, DecodeSession::default(), 2, false).expect("engine");
        engine
            .reset_for_request(&mut s, 10, None, false)
            .expect("reset");
        engine.prefill(&mut s, &[1, 2, 3]).expect("prefill");
        let cancel = AtomicBool::new(true);
        let parked = engine
            .park_idle_session_impl(&mut s, ParkReason::Cancelled, &cancel)
            .expect("park cancelled");
        assert!(parked);
        assert!(!engine.session_has_part(&s));
        assert_eq!(engine.session_lease_cells(&s), 0);
        assert!(engine.step.anchors.is_empty());
        let snap = engine.session_park_telemetry_arc().expect("tel").snapshot();
        assert_eq!(snap.park_cancelled, 1);
        assert_eq!(snap.live_allocated_cells, 0);
        assert!(snap.peak_allocated_cells >= INITIAL_CELLS as u64);
        assert!(snap.reclaim_count_total >= 2);
    }

    #[test]
    fn coding_100_turns_and_four_subagents_stay_bounded_with_zero_deferrals() {
        let mut step = Fake::new(false);
        step.parking_armed = true;
        step.anchoring_armed = true;
        let (mut engine, mut parent) =
            PooledSessions::new(step, DecodeSession::default(), 5, false).expect("engine");
        let repo_root: Vec<u32> = (1..=32u32).collect();
        let cancel = AtomicBool::new(false);

        // Turn 0 saves Root once.
        engine
            .reset_for_request(&mut parent, repo_root.len() + 32, Some(8), true)
            .expect("reset");
        engine
            .prefill(&mut parent, &repo_root)
            .expect("root prefill");
        assert!(
            engine
                .save_semantic_anchor(&parent, &repo_root, AnchorKind::Root, &cancel)
                .expect("save root")
        );

        let mut prompt = repo_root.clone();
        for turn in 1..=100u32 {
            // User turn + pre-think save point.
            let user_turn = vec![(turn % 7) + 100, (turn % 5) + 110, 120, 121];
            prompt.extend_from_slice(&user_turn);
            let pre_think_len = prompt.len();

            engine
                .reset_for_request(&mut parent, prompt.len() + 8, Some(4), true)
                .expect("parent reset");
            let restored = engine
                .restore_prefix_under(&mut parent, &prompt, pre_think_len - 1)
                .expect("parent restore");
            if turn == 1 {
                assert_eq!(restored, repo_root.len());
            } else {
                assert!(restored >= repo_root.len());
            }
            let suffix = &prompt[restored..];
            engine.prefill(&mut parent, suffix).expect("parent prefill");
            assert!(
                engine
                    .save_semantic_anchor(&parent, &prompt, AnchorKind::TurnPreThink, &cancel)
                    .expect("save TurnPreThink")
            );
            // Simulate <think> + assistant decode before tool-wait pause.
            let mut g = generation(2);
            let batch = engine.decode(&mut parent, &mut g).expect("decode");
            assert!(!batch.tokens.is_empty());
            engine
                .park_idle_session(&mut parent, ParkReason::IdleTurnEnd, &cancel)
                .expect("park tool wait");
            assert_eq!(engine.session_lease_cells(&parent), 0);

            // Every 25 turns spawn 4 concurrent subagents sharing repo_root while parent is parked.
            if turn % 25 == 0 {
                let mut subs = Vec::new();
                for branch in 0..4u32 {
                    let mut sub = engine.new_session().expect("subagent session");
                    let mut sub_prompt = repo_root.clone();
                    sub_prompt.extend_from_slice(&[200 + branch, 210 + branch, 220 + branch]);
                    engine
                        .reset_for_request(&mut sub, sub_prompt.len() + 4, Some(4), true)
                        .expect("sub reset");
                    let sub_restored = engine
                        .restore_prefix(&mut sub, &sub_prompt)
                        .expect("sub restore root");
                    assert!(sub_restored >= repo_root.len());
                    engine
                        .prefill(&mut sub, &sub_prompt[sub_restored..])
                        .expect("sub prefill");
                    subs.push(sub);
                }
                for mut sub in subs {
                    engine
                        .park_idle_session(&mut sub, ParkReason::IdleTurnEnd, &cancel)
                        .expect("park sub");
                }
            }

            // Strip <think> and decoded token on next turn by keeping `pre_think_len` prefix.
            prompt.truncate(pre_think_len);
        }

        let snap = engine.session_park_telemetry_arc().expect("tel").snapshot();
        assert_eq!(snap.alloc_deferrals_total, 0);
        assert_eq!(snap.live_allocated_cells, 0);
        assert!(snap.peak_allocated_cells <= POOL as u64);
        assert_eq!(snap.park_idle_turn_end, 116);
    }

    #[test]
    fn park_idle_reclaims_gpu_when_save_errors_and_restore_respects_tip_and_dynamic_drop() {
        let mut step = Fake::new(false);
        step.parking_armed = true;
        step.anchoring_armed = true;
        step.fail_anchor_plan = true;
        step.telemetry = Some(Arc::new(SessionParkTelemetry::default()));
        let (mut engine, mut s1) =
            PooledSessions::new(step, DecodeSession::default(), 4, false).expect("engine");
        engine
            .reset_for_request(&mut s1, 16, Some(4), false)
            .expect("reset");
        engine
            .prefill(&mut s1, &[1, 2, 3, 4, 5, 6])
            .expect("prefill");
        assert!(engine.session_lease_cells(&s1) > 0);
        let tel = engine.session_park_telemetry_arc().expect("tel");
        assert!(tel.snapshot().live_allocated_cells > 0);

        let cancel = AtomicBool::new(false);
        let err = engine
            .park_idle_session_impl(&mut s1, ParkReason::IdleTurnEnd, &cancel)
            .expect_err("storage error propagates");
        assert!(matches!(err, EngError::MemoryPlan(_)));
        // GPU part and cells were still reclaimed on storage error!
        assert_eq!(engine.session_lease_cells(&s1), 0);
        assert!(!engine.session_has_part(&s1));
        assert_eq!(tel.snapshot().live_allocated_cells, 0);

        // Verify tip_limit clamping + dynamic live_allocated_cells on Drop.
        engine.step.fail_anchor_plan = false;
        engine
            .reset_for_request(&mut s1, 16, Some(4), false)
            .expect("reset2");
        engine
            .prefill(&mut s1, &[10, 11, 12, 13, 14, 15, 16])
            .expect("prefill2");
        engine
            .save_semantic_anchor(
                &s1,
                &[10, 11, 12, 13, 14, 15],
                AnchorKind::PostDecode,
                &cancel,
            )
            .expect("save6");
        engine
            .save_semantic_anchor(&s1, &[10, 11, 12], AnchorKind::Root, &cancel)
            .expect("save3");
        engine
            .reset_for_request(&mut s1, 16, Some(4), false)
            .expect("reset3");
        let restored = engine
            .restore_prefix_under(&mut s1, &[10, 11, 12, 13, 14, 15, 16, 17], 4)
            .expect("restore under tip=4");
        assert_eq!(restored, 3);
        assert!(tel.snapshot().live_allocated_cells > 0);
        engine.deactivate().expect("deactivate");
        drop(s1);
        assert_eq!(tel.snapshot().live_allocated_cells, 0);
    }

    #[test]
    fn a_failed_forward_takes_the_sizing_and_reset_of_any_other_turn() {
        let tel = Arc::new(SessionParkTelemetry::default());
        tel.set_policy(crate::family::session_park::SessionParkPolicy {
            mode: Some(SessionParkMode::Auto),
            low_watermark_pct: 70,
            high_watermark_pct: 85,
            idle_timeout_ms: 20,
        });
        let mut step = fake_with_progressive_kv(262_144, false);
        step.parking_armed = true;
        step.anchoring_armed = true;
        step.telemetry = Some(Arc::clone(&tel));
        let (mut engine, mut s1) =
            PooledSessions::new(step, DecodeSession::default(), 4, false).expect("engine");
        let cancel = AtomicBool::new(false);
        let prompt: Vec<u32> = (0..66_000).map(|i| (i % 7) + 1).collect();
        engine
            .reset_for_request(&mut s1, prompt.len() + 16, Some(4), true)
            .expect("first turn");
        engine.prefill(&mut s1, &prompt).expect("prefill");
        let mut g1 = generation(2);
        engine.decode(&mut s1, &mut g1).expect("decode");
        let history = engine.history(&s1).to_vec();
        engine
            .park_idle_session(&mut s1, ParkReason::IdleTurnEnd, &cancel)
            .expect("park warm");
        assert_eq!(engine.warm_idle.len(), 1);

        // A warm turn keeps the step as it is: no reset, the cells stay pending.
        let resets = engine.step.resets;
        let mut warm = engine.new_session().expect("warm turn");
        engine
            .reset_for_request(&mut warm, history.len() + 8, Some(4), true)
            .expect("warm turn sizing");
        assert_eq!(engine.step.resets, resets);
        assert!(warm.slot.inner.borrow().pending_target_cells.is_some());

        // The step reports a failed forward. The next turn with a boundary takes the sizing and
        // the reset of any other turn, so the step does not keep the marker of the failure (#662).
        engine.step.forward_failed = true;
        let mut after = engine.new_session().expect("turn after the failure");
        engine
            .reset_for_request(&mut after, history.len() + 8, Some(4), true)
            .expect("turn after the failure");
        assert_eq!(engine.step.resets, resets + 1);
        assert!(!engine.step.forward_failed);
        assert!(after.slot.inner.borrow().pending_target_cells.is_none());
    }

    #[test]
    fn failed_forward_progressive_turn_sizes_full_cells_and_reclaims_warm_idle() {
        let make_parked = || {
            let tel = Arc::new(SessionParkTelemetry::default());
            tel.set_policy(crate::family::session_park::SessionParkPolicy {
                mode: Some(SessionParkMode::Auto),
                low_watermark_pct: 70,
                high_watermark_pct: 85,
                idle_timeout_ms: 20,
            });
            let mut step = fake_with_progressive_kv(262_144, false);
            step.parking_armed = true;
            step.anchoring_armed = true;
            step.telemetry = Some(Arc::clone(&tel));
            let (mut engine, mut s1) =
                PooledSessions::new(step, DecodeSession::default(), 4, false).expect("engine");
            let cancel = AtomicBool::new(false);
            let prompt: Vec<u32> = (0..66_000).map(|i| (i % 7) + 1).collect();
            engine
                .reset_for_request(&mut s1, prompt.len() + 16, Some(4), true)
                .expect("first turn");
            engine.prefill(&mut s1, &prompt).expect("prefill");
            let mut g1 = generation(2);
            engine.decode(&mut s1, &mut g1).expect("decode");
            let history = engine.history(&s1).to_vec();
            engine
                .park_idle_session(&mut s1, ParkReason::IdleTurnEnd, &cancel)
                .expect("park warm");
            (engine, history)
        };
        fn coord(engine: &Engine) -> &StepProgressiveKvCoordinator {
            engine.step.progressive_kv().expect("coordinator")
        }

        // Part A: a healthy warm turn skips full cell credit and stays on the 131,072-token rung.
        // A failed forward sizes full cells through prepare_progressive_turn_for_reset (#708).
        let (mut engine, history) = make_parked();
        assert_eq!(engine.warm_idle.len(), 1);
        assert_eq!(coord(&engine).physical_tokens(), 131_072);
        let resets = engine.step.resets;
        let mut warm = engine.new_session().expect("warm turn");
        engine
            .reset_for_request(&mut warm, history.len() + 8, Some(4), true)
            .expect("warm turn sizing");
        assert_eq!(coord(&engine).physical_tokens(), 131_072);
        assert_eq!(engine.warm_idle.len(), 1);
        assert!(warm.slot.inner.borrow().pending_target_cells.is_some());
        assert_eq!(engine.step.resets, resets);

        engine.step.forward_failed = true;
        let mut after = engine.new_session().expect("failed turn");
        engine
            .reset_for_request(&mut after, history.len() + 8, Some(4), true)
            .expect("failed turn sizing");
        assert_eq!(coord(&engine).physical_tokens(), 262_144);
        assert!(after.slot.inner.borrow().lease.cells() >= history.len() + 8);
        assert!(after.slot.inner.borrow().pending_target_cells.is_none());
        assert!(!engine.step.forward_failed);
        assert_eq!(engine.step.resets, resets + 1);

        // Part B: under tight free VRAM, a healthy warm turn keeps warm_idle intact, while a
        // failed forward reclaims warm_idle inside prepare_progressive_turn_for_reset (#708).
        let (mut tight, tight_history) = make_parked();
        let mut tight_warm = tight.new_session().expect("tight warm turn");
        let mut tight_after = tight.new_session().expect("tight failed turn");
        tight.step.free_bytes = Some(crate::family::mem::DEVICE.runtime_overhead_floor / 2);
        assert_eq!(tight.warm_idle.len(), 1);
        let tight_resets = tight.step.resets;
        tight
            .reset_for_request(&mut tight_warm, tight_history.len() + 8, Some(4), true)
            .expect("tight warm turn keeps warm_idle");
        assert_eq!(tight.warm_idle.len(), 1);
        assert_eq!(coord(&tight).physical_tokens(), 131_072);
        assert!(
            tight_warm
                .slot
                .inner
                .borrow()
                .pending_target_cells
                .is_some()
        );
        assert_eq!(tight.step.resets, tight_resets);

        tight.step.forward_failed = true;
        tight
            .reset_for_request(&mut tight_after, tight_history.len() + 8, Some(4), true)
            .expect("tight failed turn reclaims warm_idle");
        assert_eq!(tight.warm_idle.len(), 0);
        assert!(
            tight_after
                .slot
                .inner
                .borrow()
                .pending_target_cells
                .is_none()
        );
        assert!(!tight.step.forward_failed);
        assert_eq!(tight.step.resets, tight_resets + 1);
    }

    #[test]
    fn a_warm_session_is_not_counted_twice_when_the_next_turn_is_sized_to_adopt_it() {
        let tel = Arc::new(SessionParkTelemetry::default());
        tel.set_policy(crate::family::session_park::SessionParkPolicy {
            mode: Some(SessionParkMode::Auto),
            low_watermark_pct: 70,
            high_watermark_pct: 85,
            idle_timeout_ms: 20,
        });
        let mut step = fake_with_progressive_kv(262_144, false);
        step.parking_armed = true;
        step.anchoring_armed = true;
        step.telemetry = Some(Arc::clone(&tel));
        let (mut engine, mut s1) =
            PooledSessions::new(step, DecodeSession::default(), 4, false).expect("engine");
        let cancel = AtomicBool::new(false);
        fn coord(engine: &Engine) -> &StepProgressiveKvCoordinator {
            engine.step.progressive_kv().expect("coordinator")
        }
        let rung = |engine: &Engine| coord(engine).physical_tokens();

        // Turn 0: a 66,000-token prompt on the 131,072-token rung, then parked warm.
        let prompt: Vec<u32> = (0..66_000).map(|i| (i % 7) + 1).collect();
        engine
            .reset_for_request(&mut s1, prompt.len() + 16, Some(4), true)
            .expect("first turn");
        engine.prefill(&mut s1, &prompt).expect("prefill");
        let mut g1 = generation(2);
        engine.decode(&mut s1, &mut g1).expect("decode");
        let first_turn_history = engine.history(&s1).to_vec();
        engine
            .park_idle_session(&mut s1, ParkReason::IdleTurnEnd, &cancel)
            .expect("park warm");
        assert_eq!(engine.warm_idle.len(), 1);
        assert_eq!(rung(&engine), 131_072);
        assert_eq!(coord(&engine).populated_tokens(), first_turn_history.len());

        // Turn 1: a continuation, sized for adoption. Its own 66K credit plus the warm session's
        // 66,0xx tokens exceeds the rung; the placeholder holds only its own lease until it adopts
        // the entry, whose lease target covers those tokens, so sizing must not grow the pool.
        let mut continuation = first_turn_history.clone();
        continuation.extend_from_slice(&[3, 4]);
        let mut s2 = engine.new_session().expect("s2");
        engine
            .reset_for_request(&mut s2, continuation.len() + 8, Some(4), true)
            .expect("second turn sizing");
        assert_eq!(rung(&engine), 131_072);
        assert_eq!(engine.warm_idle.len(), 1);
        let (placeholder_credit, placeholder_lease) = {
            let inner = s2.slot.inner.borrow();
            (inner.credit_id, inner.lease.cells())
        };
        assert_eq!(
            coord(&engine).session_state(placeholder_credit),
            (0, placeholder_lease)
        );
        assert_eq!(coord(&engine).populated_tokens(), first_turn_history.len());
        assert_eq!(coord(&engine).committed_turn_credits(), placeholder_lease);

        // Adoption takes the warm entry, and the real total (the lease target) still fits.
        let restored = engine
            .restore_prefix_under(&mut s2, &continuation, continuation.len() - 1)
            .expect("adopt the warm entry");
        assert_eq!(restored, first_turn_history.len());
        assert_eq!(engine.warm_idle.len(), 0);
        engine
            .prefill(&mut s2, &continuation[restored..])
            .expect("prefill the tail");
        assert_eq!(rung(&engine), 131_072);
        let after = coord(&engine);
        assert_eq!(after.populated_tokens(), continuation.len());
        assert_eq!(
            after.outstanding_credits(),
            after.populated_tokens() + after.committed_turn_credits()
        );
        assert!(after.outstanding_credits() <= 131_072);
        assert!(after.outstanding_credits() <= s2.slot.inner.borrow().lease.cells());
    }

    #[test]
    fn a_reasoning_effort_on_a_warm_session_waits_for_the_part_it_adopts() {
        let tel = Arc::new(SessionParkTelemetry::default());
        tel.set_policy(crate::family::session_park::SessionParkPolicy {
            mode: Some(SessionParkMode::Auto),
            low_watermark_pct: 70,
            high_watermark_pct: 85,
            idle_timeout_ms: 20,
        });
        let mut step = fake_with_progressive_kv(262_144, false);
        step.parking_armed = true;
        step.anchoring_armed = true;
        step.telemetry = Some(Arc::clone(&tel));
        let (mut engine, mut s1) =
            PooledSessions::new(step, DecodeSession::default(), 4, false).expect("engine");
        let cancel = AtomicBool::new(false);

        // Turn 0 runs, then parks warm: its part moves into the warm entry and the slot holds none.
        let prompt: Vec<u32> = (0..66_000).map(|i| (i % 7) + 1).collect();
        engine
            .reset_for_request(&mut s1, prompt.len() + 16, Some(4), true)
            .expect("first turn");
        engine.prefill(&mut s1, &prompt).expect("prefill");
        let mut g1 = generation(2);
        engine.decode(&mut s1, &mut g1).expect("decode");
        let first_turn_history = engine.history(&s1).to_vec();
        engine
            .park_idle_session(&mut s1, ParkReason::IdleTurnEnd, &cancel)
            .expect("park warm");
        assert!(s1.slot.inner.borrow().part.is_none());
        assert!(engine.step.forward_steer_efforts.is_empty());

        let effort = Some(crate::tokenizer::ReasoningEffort::Low);
        let mut continuation = first_turn_history.clone();
        continuation.extend_from_slice(&[3, 4]);
        engine
            .reset_for_request(&mut s1, continuation.len() + 8, Some(4), true)
            .expect("second turn sizing");
        // The worker applies the request's effort once the turn is sized. A slot without a part
        // has nothing to apply it to: the effort waits, and the adoption applies it once.
        engine
            .set_reasoning_effort(&mut s1, effort)
            .expect("effort on a warm session");
        assert!(engine.step.forward_steer_efforts.is_empty());
        let restored = engine
            .restore_prefix_under(&mut s1, &continuation, continuation.len() - 1)
            .expect("adopt the warm entry");
        assert_eq!(restored, first_turn_history.len());
        assert_eq!(engine.warm_idle.len(), 0);
        assert_eq!(engine.step.forward_steer_efforts, [effort]);
        // The tail prefill swaps no part in, so nothing applies again: the adopted part is the
        // one the step holds.
        engine
            .prefill(&mut s1, &continuation[restored..])
            .expect("prefill the tail");
        assert_eq!(engine.step.forward_steer_efforts, [effort]);

        // An effort on a session whose part is running applies at once.
        let next = Some(crate::tokenizer::ReasoningEffort::High);
        engine
            .set_reasoning_effort(&mut s1, next)
            .expect("effort while running");
        assert_eq!(engine.step.forward_steer_efforts, [effort, next]);
    }

    #[test]
    fn a_reasoning_effort_applies_to_the_part_a_resize_gives_a_warm_session() {
        let tel = Arc::new(SessionParkTelemetry::default());
        tel.set_policy(crate::family::session_park::SessionParkPolicy {
            mode: Some(SessionParkMode::Auto),
            low_watermark_pct: 70,
            high_watermark_pct: 85,
            idle_timeout_ms: 20,
        });
        let mut step = Fake::new(false);
        step.parking_armed = true;
        step.anchoring_armed = true;
        step.telemetry = Some(Arc::clone(&tel));
        let (mut engine, mut s1) =
            PooledSessions::new(step, DecodeSession::default(), 4, false).expect("engine");
        let cancel = AtomicBool::new(false);

        // A turn runs and parks warm: its part waits in the warm list and the slot holds none.
        let prompt: Vec<u32> = (1..=32u32).collect();
        engine
            .reset_for_request(&mut s1, prompt.len() + 16, Some(4), true)
            .expect("first turn");
        engine.prefill(&mut s1, &prompt).expect("prefill");
        let mut generation = generation(2);
        engine.decode(&mut s1, &mut generation).expect("decode");
        engine
            .park_idle_session(&mut s1, ParkReason::IdleTurnEnd, &cancel)
            .expect("park warm");
        assert_eq!(engine.warm_idle.len(), 1);
        assert!(s1.slot.inner.borrow().part.is_none());

        // A turn with no prefix to preserve sizes the slot with a new part. The worker applies
        // the request's effort once the turn is sized: the new part carries it at once.
        engine
            .reset_for_request(&mut s1, prompt.len() + 8, Some(4), false)
            .expect("second turn sizing");
        assert!(engine.session_has_part(&s1));
        let effort = Some(crate::tokenizer::ReasoningEffort::Low);
        engine
            .set_reasoning_effort(&mut s1, effort)
            .expect("effort on the resized slot");
        assert_eq!(engine.step.forward_steer_efforts, [effort]);
    }

    #[test]
    fn an_effort_applied_at_once_survives_the_part_an_adoption_replaces() {
        let tel = Arc::new(SessionParkTelemetry::default());
        tel.set_policy(crate::family::session_park::SessionParkPolicy {
            mode: Some(SessionParkMode::Auto),
            low_watermark_pct: 70,
            high_watermark_pct: 85,
            idle_timeout_ms: 20,
        });
        let mut step = Fake::new(false);
        step.parking_armed = true;
        step.anchoring_armed = true;
        step.telemetry = Some(Arc::clone(&tel));
        let (mut engine, mut s1) =
            PooledSessions::new(step, DecodeSession::default(), 4, false).expect("engine");
        let mut s2 = engine.new_session().expect("a second session");
        let cancel = AtomicBool::new(false);

        // Both sessions run the same turn. The second parks warm: its part waits in the warm
        // list and its slot keeps none. The first keeps its own part in its slot.
        let prompt: Vec<u32> = (1..=32u32).collect();
        let mut history = Vec::new();
        for session in [&mut s1, &mut s2] {
            engine
                .reset_for_request(session, prompt.len() + 16, Some(4), true)
                .expect("first turn");
            engine.prefill(session, &prompt).expect("prefill");
            let mut generation = generation(2);
            engine.decode(session, &mut generation).expect("decode");
            history = engine.history(session).to_vec();
        }
        engine
            .park_idle_session(&mut s2, ParkReason::IdleTurnEnd, &cancel)
            .expect("park warm");
        assert_eq!(engine.warm_idle.len(), 1);
        assert!(s2.slot.inner.borrow().part.is_none());
        assert!(s1.slot.inner.borrow().part.is_some());

        // The first session's next turn keeps its part, so its effort applies at once.
        let mut continuation = history.clone();
        continuation.extend_from_slice(&[3, 4]);
        engine
            .reset_for_request(&mut s1, continuation.len() + 8, Some(4), true)
            .expect("second turn sizing");
        let effort = Some(crate::tokenizer::ReasoningEffort::Low);
        engine
            .set_reasoning_effort(&mut s1, effort)
            .expect("effort while the slot has a part");
        assert_eq!(engine.step.forward_steer_efforts, [effort]);

        // The adoption replaces that part with the warm one. The replaced part carried the
        // effort, so the adopted part must carry it as well.
        let restored = engine
            .restore_prefix_under(&mut s1, &continuation, continuation.len() - 1)
            .expect("adopt the warm entry");
        assert_eq!(restored, history.len());
        assert_eq!(engine.warm_idle.len(), 0);
        assert_eq!(engine.step.forward_steer_efforts, [effort, effort]);

        // The next turn starts with no effort of its own, and its activations apply none.
        engine
            .reset_for_request(&mut s1, continuation.len() + 8, Some(4), true)
            .expect("third turn sizing");
        assert!(s1.slot.inner.borrow().turn_forward_steer.is_none());
        engine
            .restore_prefix_under(&mut s1, &continuation, continuation.len() - 1)
            .expect("restore without an effort");
        assert_eq!(engine.step.forward_steer_efforts, [effort, effort]);

        // A parked session carries no effort into the next turn.
        engine
            .set_reasoning_effort(&mut s1, effort)
            .expect("effort before parking");
        assert_eq!(engine.step.forward_steer_efforts, [effort, effort, effort]);
        engine
            .park_idle_session(&mut s1, ParkReason::IdleTurnEnd, &cancel)
            .expect("park warm");
        assert!(s1.slot.inner.borrow().turn_forward_steer.is_none());
    }

    #[test]
    fn a_growth_step_that_cannot_be_enforced_evicts_a_warm_session_before_refusing() {
        let tel = Arc::new(SessionParkTelemetry::default());
        tel.set_policy(crate::family::session_park::SessionParkPolicy {
            mode: Some(SessionParkMode::Auto),
            low_watermark_pct: 70,
            high_watermark_pct: 85,
            idle_timeout_ms: 20,
        });
        let mut step = fake_with_progressive_kv(262_144, false);
        step.parking_armed = true;
        step.anchoring_armed = true;
        step.telemetry = Some(Arc::clone(&tel));
        // Turn 0 grows to the 131,072-token rung (enforcement 0); the growth to the
        // 262,144-token rung in turn 1 is enforcement 1, which the expert owner cannot meet.
        step.fail_expert_enforce_at = Some(1);
        let (mut engine, mut s1) =
            PooledSessions::new(step, DecodeSession::default(), 4, false).expect("engine");
        let cancel = AtomicBool::new(false);

        // Turn 0: a 66,000-token prompt on the 131,072-token rung, then parked warm.
        let prompt: Vec<u32> = (0..66_000).map(|i| (i % 7) + 1).collect();
        engine
            .reset_for_request(&mut s1, prompt.len() + 16, Some(4), true)
            .expect("first turn");
        engine.prefill(&mut s1, &prompt).expect("prefill");
        let mut g1 = generation(2);
        engine.decode(&mut s1, &mut g1).expect("decode");
        let first_turn_history = engine.history(&s1).to_vec();
        engine
            .park_idle_session(&mut s1, ParkReason::IdleTurnEnd, &cancel)
            .expect("park warm");
        assert_eq!(engine.warm_idle.len(), 1);
        assert_eq!(engine.step.expert_budget_enforcements.len(), 1);

        // Turn 1 never adopts the warm entry, so prefill applies the placeholder's pending target
        // beside the warm session: that needs the 262,144-token rung, whose expert budget cannot
        // be enforced. The warm session gives its KV back and the turn runs on the
        // 131,072-token rung instead of being refused.
        let mut continuation = first_turn_history.clone();
        continuation.extend_from_slice(&[3, 4]);
        let mut s2 = engine.new_session().expect("s2");
        engine
            .reset_for_request(&mut s2, continuation.len() + 8, Some(4), true)
            .expect("second turn sizing");
        engine
            .prefill(&mut s2, &continuation)
            .expect("prefill after the warm session is evicted");
        assert!(engine.warm_idle.is_empty());
        assert_eq!(engine.step.expert_budget_enforcements.len(), 2);
        let coord = engine.step.progressive_kv().expect("coordinator");
        assert_eq!(coord.physical_tokens(), 131_072);
        assert_eq!(coord.populated_tokens(), continuation.len());
        assert!(coord.outstanding_credits() <= s2.slot.inner.borrow().lease.cells());
    }

    /// Runs `run` under a subscriber that keeps every `progressive_kv_*` event as its operation,
    /// outcome and stage (#252).
    fn capture_progressive_kv_events(run: impl FnOnce()) -> Vec<(String, String, String)> {
        use std::sync::Mutex;
        use tracing::field::{Field, Visit};
        use tracing_subscriber::layer::{Context, Layer, SubscriberExt};

        #[derive(Default)]
        struct StageLayer {
            events: Arc<Mutex<Vec<(String, String, String)>>>,
        }

        struct StageVisitor {
            op: String,
            outcome: String,
            stage: String,
        }

        impl StageVisitor {
            fn record(&mut self, name: &str, value: &str) {
                match name {
                    "operation" => self.op = value.to_string(),
                    "outcome" => self.outcome = value.to_string(),
                    "stage" => self.stage = value.to_string(),
                    _ => {}
                }
            }
        }

        impl Visit for StageVisitor {
            fn record_debug(&mut self, field: &Field, value: &dyn std::fmt::Debug) {
                let text = format!("{value:?}").trim_matches('"').to_string();
                self.record(field.name(), &text);
            }

            fn record_str(&mut self, field: &Field, value: &str) {
                self.record(field.name(), value);
            }
        }

        impl<S: tracing::Subscriber> Layer<S> for StageLayer {
            fn on_event(&self, event: &tracing::Event<'_>, _ctx: Context<'_, S>) {
                let mut v = StageVisitor {
                    op: String::new(),
                    outcome: String::new(),
                    stage: String::new(),
                };
                event.record(&mut v);
                if v.op.starts_with("progressive_kv_") {
                    self.events.lock().unwrap().push((v.op, v.outcome, v.stage));
                }
            }
        }

        let layer = StageLayer::default();
        let captured = Arc::clone(&layer.events);
        let subscriber = tracing_subscriber::registry().with(layer);
        // A second live `Dispatch` keeps `has_just_one` false, so a parallel test thread cannot
        // cache `Interest::never()` for a callsite while this subscriber is active.
        let _keep_multi_dispatch = tracing::Dispatch::new(tracing_subscriber::registry());
        let dispatch = tracing::Dispatch::new(subscriber);

        tracing::dispatcher::with_default(&dispatch, || {
            tracing::callsite::rebuild_interest_cache();
            run();
        });
        let events = captured.lock().unwrap();
        events.clone()
    }

    /// The stages of #252: a growth step the expert budget refuses names its stage, the reclaim
    /// loop names the reclaim that follows, and the turn's ask is granted after them.
    #[test]
    fn the_refused_growth_step_the_reclaim_and_the_fallback_ask_are_traced() {
        let events = capture_progressive_kv_events(|| {
            let tel = Arc::new(SessionParkTelemetry::default());
            tel.set_policy(crate::family::session_park::SessionParkPolicy {
                mode: Some(SessionParkMode::Auto),
                low_watermark_pct: 70,
                high_watermark_pct: 85,
                idle_timeout_ms: 20,
            });
            let mut step = fake_with_progressive_kv(262_144, false);
            step.parking_armed = true;
            step.anchoring_armed = true;
            step.telemetry = Some(Arc::clone(&tel));
            step.fail_expert_enforce_at = Some(1);
            let (mut engine, mut s1) =
                PooledSessions::new(step, DecodeSession::default(), 4, false).expect("engine");
            let cancel = AtomicBool::new(false);

            let prompt: Vec<u32> = (0..66_000).map(|i| (i % 7) + 1).collect();
            engine
                .reset_for_request(&mut s1, prompt.len() + 16, Some(4), true)
                .expect("first turn");
            engine.prefill(&mut s1, &prompt).expect("prefill");
            let mut g1 = generation(2);
            engine.decode(&mut s1, &mut g1).expect("decode");
            let first_turn_history = engine.history(&s1).to_vec();
            engine
                .park_idle_session(&mut s1, ParkReason::IdleTurnEnd, &cancel)
                .expect("park warm");

            // The growth step of the second turn cannot be enforced; the warm session gives its
            // KV back and the turn runs on its own cells.
            let mut continuation = first_turn_history;
            continuation.extend_from_slice(&[3, 4]);
            let mut s2 = engine.new_session().expect("s2");
            engine
                .reset_for_request(&mut s2, continuation.len() + 8, Some(4), true)
                .expect("second turn sizing");
            engine
                .prefill(&mut s2, &continuation)
                .expect("prefill after the warm session is evicted");
            assert!(engine.warm_idle.is_empty());
        });

        // The first turn's growth and asks come first; each stage is read after the one before it,
        // and the turn's ask is granted after them.
        let after = |from: usize, op: &str, outcome: &str| {
            events[from..]
                .iter()
                .position(|(o, oc, _)| o == op && oc == outcome)
                .map(|i| from + i)
        };
        let refused = after(0, "progressive_kv_growth_step", "refused")
            .unwrap_or_else(|| panic!("no refusal in {events:?}"));
        assert_eq!(events[refused].2, "expert_budget", "{events:?}");
        let reclaimed = after(refused, "progressive_kv_reclaim_loop", "reclaimed_one")
            .unwrap_or_else(|| panic!("no reclaim after the refusal in {events:?}"));
        let applied = after(reclaimed, "progressive_kv_reclaim_loop", "applied")
            .unwrap_or_else(|| panic!("no applied ask after the reclaim in {events:?}"));
        let granted = after(applied, "progressive_kv_lease_target_ask", "granted")
            .unwrap_or_else(|| panic!("no granted ask after the applied ask in {events:?}"));
        // One ask of the turn's lease target traces the four events and nothing between them:
        // the growth-step refusal with its stage, the reclaim, the applied ask, the grant.
        assert!(
            reclaimed == refused + 1 && applied == reclaimed + 1 && granted == applied + 1,
            "the refusal, the reclaim, the applied ask and the grant are not consecutive: {events:?}"
        );
    }

    /// A lease target the coordinator grants but the card cannot fund must not end the turn
    /// while the turn's own cells fit after an idle or warm session gives its KV back.
    #[test]
    fn a_lease_target_the_card_cannot_fund_falls_back_to_the_turn_cells() {
        let tel = Arc::new(SessionParkTelemetry::default());
        tel.set_policy(crate::family::session_park::SessionParkPolicy {
            mode: Some(SessionParkMode::Auto),
            low_watermark_pct: 70,
            high_watermark_pct: 85,
            idle_timeout_ms: 20,
        });
        let mut step = fake_with_progressive_kv(262_144, false);
        step.parking_armed = true;
        step.anchoring_armed = true;
        step.telemetry = Some(Arc::clone(&tel));
        // Turn 0 grows to the 131,072-token rung (enforcement 0). Every later enforcement is
        // one the expert owner cannot meet: the card cannot fund the 262,144-token rung.
        step.fail_expert_enforce_from = Some(1);
        let (mut engine, mut s1) =
            PooledSessions::new(step, DecodeSession::default(), 4, false).expect("engine");
        let cancel = AtomicBool::new(false);

        let prompt: Vec<u32> = (0..66_000).map(|i| (i % 7) + 1).collect();
        engine
            .reset_for_request(&mut s1, prompt.len() + 16, Some(4), true)
            .expect("first turn");
        engine.prefill(&mut s1, &prompt).expect("prefill");
        let mut g1 = generation(2);
        engine.decode(&mut s1, &mut g1).expect("decode");
        engine
            .park_idle_session(&mut s1, ParkReason::IdleTurnEnd, &cancel)
            .expect("park warm");
        assert_eq!(engine.warm_idle.len(), 1);
        assert_eq!(engine.step.expert_budget_enforcements.len(), 1);

        // A second turn sizes for 66,560 cells beside the warm session and then asks for a
        // 99,840-cell lease. The coordinator grants that target under the logical maximum, the
        // card cannot fund its growth, and the turn's own cells fit the 131,072-token rung once
        // the warm session gives its KV back.
        let mut s2 = engine.new_session().expect("s2");
        engine
            .reset_for_request(&mut s2, 66_560, Some(4), true)
            .expect("second turn sizing");
        let credit_id = s2.slot.inner.borrow().credit_id;
        engine
            .ensure_progressive_lease_target(credit_id, 99_840, 66_560)
            .expect("the turn's own cells after the warm session gives its KV back");

        assert!(engine.warm_idle.is_empty());
        let coord = engine.step.progressive_kv().expect("coordinator");
        assert_eq!(coord.physical_tokens(), 131_072);
        assert_eq!(coord.outstanding_credits(), 66_560);
        // The growth step for the target and the first one for the turn's own cells were both
        // refused; the warm session's KV then made room without a third growth step.
        assert_eq!(engine.step.expert_budget_enforcements.len(), 3);
    }

    /// With no session that can give its KV back, a turn whose own cells need the rung the card
    /// cannot fund is refused as before.
    #[test]
    fn a_lease_target_the_card_cannot_fund_is_refused_when_nothing_can_be_reclaimed() {
        let tel = Arc::new(SessionParkTelemetry::default());
        tel.set_policy(crate::family::session_park::SessionParkPolicy {
            mode: Some(SessionParkMode::Auto),
            low_watermark_pct: 70,
            high_watermark_pct: 85,
            idle_timeout_ms: 20,
        });
        let mut step = fake_with_progressive_kv(262_144, false);
        step.parking_armed = true;
        step.anchoring_armed = true;
        step.telemetry = Some(Arc::clone(&tel));
        step.fail_expert_enforce_from = Some(1);
        let (mut engine, mut s1) =
            PooledSessions::new(step, DecodeSession::default(), 4, false).expect("engine");

        let prompt: Vec<u32> = (0..66_000).map(|i| (i % 7) + 1).collect();
        engine
            .reset_for_request(&mut s1, prompt.len() + 16, Some(4), true)
            .expect("first turn");
        engine.prefill(&mut s1, &prompt).expect("prefill");
        let mut g1 = generation(2);
        engine.decode(&mut s1, &mut g1).expect("decode");

        // The first session is still active, so nothing can be reclaimed: 90,000 cells of the
        // second turn's own beside its 66,000 need the rung the card cannot fund.
        let mut s2 = engine.new_session().expect("s2");
        engine
            .reset_for_request(&mut s2, 1_024, Some(4), true)
            .expect("second turn sizing");
        let credit_id = s2.slot.inner.borrow().credit_id;
        let before = engine.step.progressive_kv().cloned().expect("coordinator");
        let result = engine.ensure_progressive_lease_target(credit_id, 99_840, 90_000);
        let Err(EngError::MemoryPlan(_)) = result else {
            panic!("a memory-plan refusal, got {result:?}");
        };
        assert!(engine.warm_idle.is_empty());
        assert!(engine.session_has_part(&s1));
        // The refusal left the coordinator as it was.
        let coord = engine.step.progressive_kv().expect("coordinator");
        assert_eq!(coord.physical_tokens(), before.physical_tokens());
        assert_eq!(coord.outstanding_credits(), before.outstanding_credits());
    }

    /// How the fake host tier answers an anchor save.
    #[derive(Clone, Copy)]
    enum FakeAnchorSave {
        Saved,
        CapacityRefused,
        NotSaved,
        BackendFault,
    }

    /// An idle session with parking and semantic anchors off: the turn that needs the larger
    /// rung cannot enforce it, so admission pressure has to deal with the idle slot.
    fn demote_only_engine(save: FakeAnchorSave) -> (Engine, PooledSession<FakePart>) {
        let tel = Arc::new(SessionParkTelemetry::default());
        tel.set_policy(crate::family::session_park::SessionParkPolicy {
            mode: Some(SessionParkMode::Off),
            low_watermark_pct: 70,
            high_watermark_pct: 85,
            idle_timeout_ms: 20,
        });
        let mut step = fake_with_progressive_kv(262_144, false);
        step.pressure_demote_armed = true;
        step.fail_anchor_plan = matches!(save, FakeAnchorSave::CapacityRefused);
        step.fail_anchor_backend = matches!(save, FakeAnchorSave::BackendFault);
        step.anchor_not_saved = matches!(save, FakeAnchorSave::NotSaved);
        step.telemetry = Some(Arc::clone(&tel));
        // Turn 0 grows to the 131,072-token rung (enforcement 0); the growth to the
        // 262,144-token rung in turn 1 is enforcement 1, which the expert owner cannot meet.
        step.fail_expert_enforce_at = Some(1);
        PooledSessions::new(step, DecodeSession::default(), 4, false).expect("engine")
    }

    #[test]
    fn pressure_demotes_an_idle_slot_to_the_host_tier_instead_of_dropping_its_kv() {
        let (mut engine, mut s1) = demote_only_engine(FakeAnchorSave::Saved);
        let cancel = AtomicBool::new(false);

        let prompt: Vec<u32> = (0..66_000).map(|i| (i % 7) + 1).collect();
        engine
            .reset_for_request(&mut s1, prompt.len() + 16, Some(4), true)
            .expect("first turn");
        engine.prefill(&mut s1, &prompt).expect("prefill");
        let mut g1 = generation(2);
        engine.decode(&mut s1, &mut g1).expect("decode");
        let first_turn_history = engine.history(&s1).to_vec();
        engine
            .park_idle_session(&mut s1, ParkReason::IdleTurnEnd, &cancel)
            .expect("idle");
        assert!(engine.warm_idle.is_empty());
        assert!(engine.session_has_part(&s1));

        let mut continuation = first_turn_history.clone();
        continuation.extend_from_slice(&[3, 4]);
        let mut s2 = engine.new_session().expect("s2");
        engine
            .reset_for_request(&mut s2, continuation.len() + 8, Some(4), true)
            .expect("second turn sizing");
        engine
            .prefill(&mut s2, &continuation)
            .expect("prefill after the idle slot is demoted");

        // The idle session's KV went to the host tier, not to the floor.
        assert_eq!(engine.step.anchors.len(), 1);
        assert_eq!(engine.step.anchors[0].0, first_turn_history);
        assert!(!engine.session_has_part(&s1));
        let coord = engine.step.progressive_kv().expect("coordinator");
        assert_eq!(coord.physical_tokens(), 131_072);
    }

    #[test]
    fn pressure_refuses_and_keeps_the_idle_kv_when_the_host_tier_cannot_take_it() {
        let (mut engine, mut s1) = demote_only_engine(FakeAnchorSave::CapacityRefused);
        let cancel = AtomicBool::new(false);

        let prompt: Vec<u32> = (0..66_000).map(|i| (i % 7) + 1).collect();
        engine
            .reset_for_request(&mut s1, prompt.len() + 16, Some(4), true)
            .expect("first turn");
        engine.prefill(&mut s1, &prompt).expect("prefill");
        let mut g1 = generation(2);
        engine.decode(&mut s1, &mut g1).expect("decode");
        let first_turn_history = engine.history(&s1).to_vec();
        engine
            .park_idle_session(&mut s1, ParkReason::IdleTurnEnd, &cancel)
            .expect("idle");

        let mut continuation = first_turn_history.clone();
        continuation.extend_from_slice(&[3, 4]);
        let mut s2 = engine.new_session().expect("s2");
        // Sizing is where the larger rung is asked for, so that is where the refusal comes from.
        let err = engine
            .reset_for_request(&mut s2, continuation.len() + 8, Some(4), true)
            .expect_err("refused because the host tier cannot take the idle KV");
        assert!(matches!(err, EngError::MemoryPlan(_)));
        assert!(engine.step.anchors.is_empty());
        assert!(engine.session_has_part(&s1));
    }

    #[test]
    fn pressure_refuses_and_keeps_the_idle_kv_when_the_host_tier_writes_no_anchor() {
        let (mut engine, mut s1) = demote_only_engine(FakeAnchorSave::NotSaved);
        let cancel = AtomicBool::new(false);

        let prompt: Vec<u32> = (0..66_000).map(|i| (i % 7) + 1).collect();
        engine
            .reset_for_request(&mut s1, prompt.len() + 16, Some(4), true)
            .expect("first turn");
        engine.prefill(&mut s1, &prompt).expect("prefill");
        let mut g1 = generation(2);
        engine.decode(&mut s1, &mut g1).expect("decode");
        let first_turn_history = engine.history(&s1).to_vec();
        engine
            .park_idle_session(&mut s1, ParkReason::IdleTurnEnd, &cancel)
            .expect("idle");

        let mut continuation = first_turn_history.clone();
        continuation.extend_from_slice(&[3, 4]);
        let mut s2 = engine.new_session().expect("s2");
        engine
            .reset_for_request(&mut s2, continuation.len() + 8, Some(4), true)
            .expect_err("refused because the host tier wrote no anchor for the idle KV");
        assert!(engine.step.anchors.is_empty());
        assert!(engine.session_has_part(&s1));
    }

    #[test]
    fn a_demoted_idle_session_restores_its_prefix_from_the_host_tier() {
        let (mut engine, mut s1) = demote_only_engine(FakeAnchorSave::Saved);
        let cancel = AtomicBool::new(false);

        let prompt: Vec<u32> = (0..66_000).map(|i| (i % 7) + 1).collect();
        engine
            .reset_for_request(&mut s1, prompt.len() + 16, Some(4), true)
            .expect("first turn");
        engine.prefill(&mut s1, &prompt).expect("prefill");
        let mut g1 = generation(2);
        engine.decode(&mut s1, &mut g1).expect("decode");
        let first_turn_history = engine.history(&s1).to_vec();
        engine
            .park_idle_session(&mut s1, ParkReason::IdleTurnEnd, &cancel)
            .expect("idle");

        let mut continuation = first_turn_history.clone();
        continuation.extend_from_slice(&[3, 4]);
        let mut s2 = engine.new_session().expect("s2");
        engine
            .reset_for_request(&mut s2, continuation.len() + 8, Some(4), true)
            .expect("second turn sizing demotes the idle slot");
        assert!(!engine.session_has_part(&s1));
        assert_eq!(engine.step.anchors.len(), 1);

        // The returning session takes its prefix from the host tier, not from a fresh prefill.
        engine
            .reset_for_request(&mut s1, continuation.len() + 8, Some(4), true)
            .expect("sizing for the returning session");
        let restored = engine
            .restore_prefix_under(&mut s1, &continuation, continuation.len() - 1)
            .expect("restore");
        assert_eq!(restored, first_turn_history.len());
        engine
            .prefill(&mut s1, &continuation[restored..])
            .expect("prefill tail");
    }

    /// Auto-mode parking with one warm entry whose PostDecode anchor save takes `save`.
    fn auto_mode_warm_entry_under_pressure(
        pressure_demote_armed: bool,
        save: FakeAnchorSave,
    ) -> (Engine, PooledSession<FakePart>) {
        let tel = Arc::new(SessionParkTelemetry::default());
        tel.set_policy(crate::family::session_park::SessionParkPolicy {
            mode: Some(SessionParkMode::Auto),
            low_watermark_pct: 70,
            high_watermark_pct: 85,
            idle_timeout_ms: 20,
        });
        let mut step = Fake::new(false);
        step.parking_armed = true;
        step.anchoring_armed = true;
        step.pressure_demote_armed = pressure_demote_armed;
        step.fail_anchor_plan = matches!(save, FakeAnchorSave::CapacityRefused);
        step.fail_anchor_backend = matches!(save, FakeAnchorSave::BackendFault);
        step.anchor_not_saved = matches!(save, FakeAnchorSave::NotSaved);
        step.telemetry = Some(Arc::clone(&tel));
        let (mut engine, mut s1) =
            PooledSessions::new(step, DecodeSession::default(), 4, false).expect("engine");
        let cancel = AtomicBool::new(false);
        engine
            .reset_for_request(&mut s1, 50_000, Some(4), false)
            .expect("grow s1");
        engine.prefill(&mut s1, &[1, 2, 3, 4]).expect("prefill");
        engine
            .park_idle_session(&mut s1, ParkReason::IdleTurnEnd, &cancel)
            .expect("stash");
        assert_eq!(engine.warm_idle.len(), 1);
        (engine, s1)
    }

    // The parked fixture holds no resident session, so `deactivate` inside an eviction swaps
    // nothing and the eviction's own two swaps are the next two calls of the step.
    #[test]
    fn a_refused_swap_back_leaves_the_warm_entry_crossed_and_exchanges_nothing() {
        let (mut engine, _s1) = auto_mode_warm_entry_under_pressure(true, FakeAnchorSave::NotSaved);
        let calls_before = engine.step.swap_checked_calls;
        let running_cells = engine.step.running.cells;
        let entry_cells = engine.warm_idle[0].part.cells;
        let idle_cells = engine.idle.as_ref().map(|part| part.cells);
        // The entry's own swap runs; the swap-back that follows it is refused.
        engine.step.refuse_swap_on = Some(calls_before + 2);
        let err = engine
            .evict_one_warm_idle(0, ParkReason::MemoryPressure)
            .expect_err("the refused swap-back surfaces");
        assert!(
            matches!(err, EngError::Backend { .. }),
            "{}",
            err.describe()
        );
        assert_eq!(engine.warm_idle.len(), 1, "the entry stays in warm_idle");
        assert!(
            engine.warm_idle[0].crossed,
            "the entry keeps the crossed mark"
        );
        assert_eq!(
            engine.step.swap_checked_calls,
            calls_before + 2,
            "no swap was attempted after the refusal"
        );
        assert_eq!(
            engine.step.running.cells, entry_cells,
            "the step runs the entry's own part"
        );
        assert_eq!(
            engine.warm_idle[0].part.cells, running_cells,
            "the entry holds the part that was under the step"
        );
        assert_eq!(
            [
                engine.step.running.cells,
                engine.step.running.fed,
                engine.warm_idle[0].part.cells,
                engine.warm_idle[0].part.fed,
            ],
            engine.step.refused_swap.expect("the refusal was recorded"),
            "the refusal exchanged nothing"
        );
        assert_eq!(
            engine.idle.as_ref().map(|part| part.cells),
            idle_cells,
            "no idle part was written"
        );
        assert!(
            engine.step.anchors.is_empty(),
            "the refused path wrote no anchor"
        );
    }

    #[test]
    fn a_crossed_entry_is_repaired_before_the_next_swap_and_a_refused_repair_stops_it() {
        let (mut engine, _s1) = auto_mode_warm_entry_under_pressure(true, FakeAnchorSave::NotSaved);
        let calls_before = engine.step.swap_checked_calls;
        // The entry's own part, and the part that runs under the step while no session does.
        let own = (engine.warm_idle[0].part.cells, engine.warm_idle[0].part.fed);
        let under = (engine.step.running.cells, engine.step.running.fed);
        engine.step.refuse_swap_on = Some(calls_before + 2);
        engine
            .evict_one_warm_idle(0, ParkReason::MemoryPressure)
            .expect_err("the swap-back is refused");
        assert!(engine.warm_idle[0].crossed, "the entry is crossed");
        assert_eq!(
            (engine.step.running.cells, engine.step.running.fed),
            own,
            "the step runs the entry's own part"
        );
        // The next operation repairs first, and the repair is the only swap it attempts while
        // the step keeps refusing it.
        engine.step.refuse_swap_on = Some(calls_before + 3);
        let err = engine
            .evict_one_warm_idle(0, ParkReason::MemoryPressure)
            .expect_err("the refused repair stops the operation");
        assert!(
            matches!(err, EngError::Backend { .. }),
            "{}",
            err.describe()
        );
        assert_eq!(
            engine.step.swap_checked_calls,
            calls_before + 3,
            "the repair was the only swap attempted"
        );
        assert_eq!(engine.warm_idle.len(), 1, "no entry was adopted or evicted");
        assert!(
            engine.warm_idle[0].crossed,
            "the entry stays crossed while the repair is refused"
        );
        assert_eq!(
            (engine.warm_idle[0].part.cells, engine.warm_idle[0].part.fed),
            under,
            "the refused repair left the entry with the part that was under the step"
        );
        assert_eq!(
            (engine.step.running.cells, engine.step.running.fed),
            own,
            "the refused repair left the step on the entry's own part"
        );
        // The step stops refusing: the repair puts the entry's own part back under it, and only
        // then does the operation run its own swaps.
        engine.step.refuse_swap_on = None;
        let calls = engine.step.swap_checked_calls;
        engine.repair_crossed().expect("the repair ran");
        assert_eq!(
            engine.step.swap_checked_calls,
            calls + 1,
            "the repair is one swap"
        );
        assert!(
            !engine.warm_idle[0].crossed,
            "the entry is no longer crossed"
        );
        assert!(!engine.crossed_any, "no crossing is recorded");
        assert_eq!(
            (engine.warm_idle[0].part.cells, engine.warm_idle[0].part.fed),
            own,
            "the entry holds its own part again"
        );
        assert_eq!(
            (engine.step.running.cells, engine.step.running.fed),
            under,
            "the step runs the part that was under it again"
        );
        let calls = engine.step.swap_checked_calls;
        engine
            .evict_one_warm_idle(0, ParkReason::MemoryPressure)
            .expect("the operation proceeds after the repair");
        assert_eq!(
            engine.step.swap_checked_calls,
            calls + 2,
            "the operation's own two swaps ran, and no further repair"
        );
        assert!(
            engine.warm_idle.iter().all(|entry| !entry.crossed),
            "no entry stays crossed"
        );
    }

    /// A parked fixture with a second session whose slot holds a part and a key of two tokens
    /// or more, ready for `save_slot_pressure_anchor`.
    fn pressure_anchor_slot_engine() -> (Engine, PooledSession<FakePart>) {
        let (mut engine, _s1) = auto_mode_warm_entry_under_pressure(true, FakeAnchorSave::NotSaved);
        let s2 = engine.new_session().expect("s2");
        s2.slot.inner.borrow_mut().valid_prefix = Arc::from(&[1u32, 2, 3, 4][..]);
        (engine, s2)
    }

    /// The number of swaps a clean run of `save_slot_pressure_anchor` makes on that fixture. A
    /// test refuses the last of them, the swap-back.
    fn anchor_swaps_of_a_clean_run() -> usize {
        let (mut engine, s2) = pressure_anchor_slot_engine();
        let before = engine.step.swap_checked_calls;
        engine
            .save_slot_pressure_anchor(&s2.slot)
            .expect("the clean run saves its anchor");
        engine.step.swap_checked_calls - before
    }

    #[test]
    fn a_refused_anchor_swap_back_leaves_the_slot_crossed_and_activate_repairs_it_first() {
        let (mut engine, s2) = pressure_anchor_slot_engine();
        let calls_before = engine.step.swap_checked_calls;
        let lease_before = s2.slot.inner.borrow().lease.cells();
        // The clean run ends with the swap-back, so its swap count names the call this run
        // refuses.
        let back_index = calls_before + anchor_swaps_of_a_clean_run();
        engine.step.refuse_swap_on = Some(back_index);
        let err = engine
            .save_slot_pressure_anchor(&s2.slot)
            .expect_err("the refused swap-back surfaces");
        assert!(
            matches!(err, EngError::Backend { .. }),
            "{}",
            err.describe()
        );
        assert_eq!(
            engine.step.swap_checked_calls, back_index,
            "no swap was attempted after the refusal"
        );
        {
            let inner = s2.slot.inner.borrow();
            assert!(inner.crossed, "the slot keeps the crossed mark");
            assert_eq!(
                inner.lease.cells(),
                lease_before,
                "the crossed slot released no lease"
            );
        }
        // The refused call was the swap-back, so the record holds the slot's own part under the
        // step and the part that was under the step in the caller's hand.
        let refused = engine.step.refused_swap.expect("the refusal was recorded");
        let inner = s2.slot.inner.borrow();
        assert_eq!(
            [
                engine.step.running.cells,
                engine.step.running.fed,
                inner.part.as_ref().map_or(0, |part| part.cells),
                inner.part.as_ref().map_or(0, |part| part.fed),
            ],
            refused,
            "the refusal exchanged nothing"
        );
        drop(inner);
        // The slot is not resident, so the next activation repairs it and then swaps once.
        engine.step.refuse_swap_on = None;
        let calls = engine.step.swap_checked_calls;
        engine
            .activate(&s2.slot)
            .expect("the repair and the activation run");
        assert_eq!(
            engine.step.swap_checked_calls,
            calls + 2,
            "the repair is one swap before the activation's own"
        );
        assert!(
            !s2.slot.inner.borrow().crossed,
            "the repair cleared the mark"
        );
    }

    /// A crossed slot holds the part that was under the step, which may be a large live part.
    /// No contraction may shrink it, because no container describes its cells while the step
    /// runs another part, and a later fix would swap the shrunken part back under the step. The
    /// contraction also leaves the part under the step, which is the slot's own part.
    #[test]
    fn a_crossed_slot_is_not_contracted_and_the_contraction_swaps_nothing() {
        let (mut engine, s2) = pressure_anchor_slot_engine();
        let calls_before = engine.step.swap_checked_calls;
        let back_index = calls_before + anchor_swaps_of_a_clean_run();
        engine.step.refuse_swap_on = Some(back_index);
        engine
            .save_slot_pressure_anchor(&s2.slot)
            .expect_err("the refused swap-back surfaces");
        assert!(s2.slot.inner.borrow().crossed, "the slot is crossed");
        engine.step.linear_shrink = true;
        {
            let mut inner = s2.slot.inner.borrow_mut();
            let part = inner.part.as_mut().expect("the crossed slot holds a part");
            engine
                .step
                .grow_part(part, 4096)
                .expect("the crossed part grows");
        }
        let running_before = engine.step.running.cells;
        engine
            .contract_linear_parts(1)
            .expect("the contraction runs");
        let inner = s2.slot.inner.borrow();
        assert!(inner.crossed, "the contraction repaired nothing");
        assert_eq!(
            inner.part.as_ref().map_or(0, |part| part.cells),
            4096,
            "the crossed slot's part kept its cells"
        );
        drop(inner);
        assert_eq!(
            engine.step.running.cells, running_before,
            "the part under the step kept its cells"
        );
        assert_eq!(
            engine.step.swap_checked_calls, back_index,
            "the contraction attempted no swap"
        );
    }

    /// A slot that fell idle is in both registries, `live_slots` and `idle_slots`. One crossed
    /// slot seen twice is one crossing, so the repair swaps once and clears the mark.
    #[test]
    fn a_crossed_slot_registered_in_both_lists_is_one_crossing_and_is_repaired() {
        let (mut engine, s2) = pressure_anchor_slot_engine();
        let calls_before = engine.step.swap_checked_calls;
        let back_index = calls_before + anchor_swaps_of_a_clean_run();
        engine.step.refuse_swap_on = Some(back_index);
        engine
            .save_slot_pressure_anchor(&s2.slot)
            .expect_err("the refused swap-back surfaces");
        assert!(s2.slot.inner.borrow().crossed, "the slot is crossed");
        s2.slot.inner.borrow_mut().idle = true;
        engine.track_idle_slot(&s2.slot);
        let in_live = engine
            .live_slots
            .iter()
            .filter_map(|weak| weak.upgrade())
            .any(|slot| Rc::ptr_eq(&slot, &s2.slot));
        let in_idle = engine
            .idle_slots
            .iter()
            .filter_map(|weak| weak.upgrade())
            .any(|slot| Rc::ptr_eq(&slot, &s2.slot));
        assert!(in_live && in_idle, "the slot is in both registries");
        let calls = engine.step.swap_checked_calls;
        engine
            .repair_crossed()
            .expect("one crossing, registered twice, is repaired");
        assert_eq!(
            engine.step.swap_checked_calls,
            calls + 1,
            "the repair is one swap"
        );
        assert!(!s2.slot.inner.borrow().crossed, "the mark is cleared");
        assert!(!engine.crossed_any, "the crossing is cleared");
    }

    /// Growth resizes the part under the step. While a container is crossed that part is the
    /// crossed slot's own part, so the repair runs first and a refused repair stops the growth.
    #[test]
    fn progressive_growth_repairs_a_crossed_slot_before_it_resizes_the_step() {
        let (mut engine, s2) = pressure_anchor_slot_engine();
        let calls_before = engine.step.swap_checked_calls;
        let back_index = calls_before + anchor_swaps_of_a_clean_run();
        engine.step.refuse_swap_on = Some(back_index);
        engine
            .save_slot_pressure_anchor(&s2.slot)
            .expect_err("the refused swap-back surfaces");
        assert!(s2.slot.inner.borrow().crossed, "the slot is crossed");
        let ceiling_before = engine.ceiling;
        let pool_before = engine.pool.total();
        let growth = move || KvGrowthStep {
            old_physical_tokens: ceiling_before,
            new_physical_tokens: ceiling_before.saturating_add(1),
            new_kv_bytes: 0,
            added_kv_bytes: 0,
            new_expert_budget_bytes: u64::MAX,
            saved_vs_fixed_bytes: 0,
            cache_slots_reclaimed: 0,
            whole_layers_demoted: 0,
        };
        // The repair is refused too: the growth never starts.
        engine.step.refuse_swap_on = Some(back_index + 1);
        let err = engine
            .apply_progressive_growth_step(Some(growth()))
            .expect_err("the refused repair stops the growth");
        assert!(
            matches!(&err, EngError::Backend { operation, .. } if *operation == "fake swap"),
            "the refused swap surfaces, not the crossed invariant: {}",
            err.describe()
        );
        assert_eq!(
            engine.step.swap_checked_calls,
            back_index + 1,
            "the repair was the only swap attempted"
        );
        assert!(s2.slot.inner.borrow().crossed, "the slot stays crossed");
        assert_eq!(engine.ceiling, ceiling_before, "the ceiling did not move");
        assert_eq!(engine.pool.total(), pool_before, "the pool did not grow");
        // The step stops refusing: the repair runs first, and the growth follows it.
        engine.step.refuse_swap_on = None;
        let calls = engine.step.swap_checked_calls;
        engine
            .apply_progressive_growth_step(Some(growth()))
            .expect("the growth follows the repair");
        assert_eq!(
            engine.step.swap_checked_calls,
            calls + 1,
            "the repair is the only swap"
        );
        assert!(!s2.slot.inner.borrow().crossed, "the mark is cleared");
    }

    /// The ledger books a crossed slot's lease against the part the step runs, because that is
    /// the part the lease describes. The same state with the mark cleared books it against the
    /// part the slot holds, so the two pending totals differ by the two parts' cell counts.
    #[test]
    fn a_crossed_slot_books_its_lease_against_the_part_the_step_runs() {
        let (mut engine, s2) = pressure_anchor_slot_engine();
        let calls_before = engine.step.swap_checked_calls;
        let back_index = calls_before + anchor_swaps_of_a_clean_run();
        engine.step.refuse_swap_on = Some(back_index);
        engine
            .save_slot_pressure_anchor(&s2.slot)
            .expect_err("the refused swap-back surfaces");
        assert!(s2.slot.inner.borrow().crossed, "the slot is crossed");
        engine.step.per_cell_bytes = 16;
        let step_cells = engine.step.context_cells();
        let held_cells = {
            let mut inner = s2.slot.inner.borrow_mut();
            let target = step_cells.max(inner.lease.cells()) + 8;
            inner.pending_target_cells = Some(target);
            let held = inner.part.as_mut().expect("the crossed slot holds a part");
            // The held part gets three more cells than the part under the step, so the two
            // bases differ. A fed count equal to its cell count keeps the coordinator's net
            // term out of the difference, and the lease target above both parts keeps the
            // row's subtraction from saturating.
            held.cells = step_cells + 3;
            held.fed = held.cells;
            held.cells
        };
        let measure = |engine: &Engine, slot: &Rc<SeqSlot<FakePart>>| {
            let pending = engine
                .collect_pooled_kv_ledger_stats(
                    engine.ledger.canonical_device_domain(),
                    engine.owned_kv_backing_summary(),
                )
                .7;
            (pending, engine.recorded_kv_credit_bytes_for_slot(slot))
        };
        let (crossed_pending, crossed_bytes) = measure(&engine, &s2.slot);
        // Clearing the mark on the same state gives the row the treatment of a slot that is
        // not crossed. A swap-back that had succeeded would have exchanged the parts, so this
        // compares the two treatments of one row. The engine's flag goes with the mark to keep
        // the engine consistent; the measured functions read the mark.
        s2.slot.inner.borrow_mut().crossed = false;
        engine.crossed_any = false;
        let (uncrossed_pending, uncrossed_bytes) = measure(&engine, &s2.slot);
        let cells_delta = held_cells as i64 - step_cells as i64;
        assert_eq!(
            crossed_pending as i64 - uncrossed_pending as i64,
            cells_delta,
            "the crossed row books the lease against the part the step runs"
        );
        assert_eq!(
            crossed_bytes as i64 - uncrossed_bytes as i64,
            cells_delta * 16,
            "the per-slot helper books the same cells"
        );
    }

    /// A crossed slot's held part is not active until the repair runs, so it adds no slack to
    /// the total the ledger's coordinator term uses.
    #[test]
    fn a_crossed_slot_keeps_its_held_part_out_of_the_active_slack() {
        let (mut engine, s2) = pressure_anchor_slot_engine();
        let calls_before = engine.step.swap_checked_calls;
        let back_index = calls_before + anchor_swaps_of_a_clean_run();
        engine.step.refuse_swap_on = Some(back_index);
        engine
            .save_slot_pressure_anchor(&s2.slot)
            .expect_err("the refused swap-back surfaces");
        assert!(s2.slot.inner.borrow().crossed, "the slot is crossed");
        let held_slack = {
            let mut inner = s2.slot.inner.borrow_mut();
            let held = inner.part.as_mut().expect("the crossed slot holds a part");
            held.fed = held.cells.saturating_sub(2);
            held.cells - held.fed
        };
        assert!(held_slack > 0, "the fixture's held part has slack");
        let crossed_slack = engine.backed_active_slack_cells();
        // The same state with the mark cleared counts the held part as active. The engine's
        // flag goes with the mark; the helper reads the mark.
        s2.slot.inner.borrow_mut().crossed = false;
        engine.crossed_any = false;
        let uncrossed_slack = engine.backed_active_slack_cells();
        assert_eq!(
            uncrossed_slack - crossed_slack,
            held_slack,
            "the crossed slot's held part adds no active slack"
        );
    }

    /// `make_room` grows a session's part and resizes its lease. A crossed slot holds the part
    /// that was under the step, and its lease describes the part the step runs, so the repair
    /// runs first. While the repair is refused, nothing is grown.
    #[test]
    fn make_room_repairs_a_crossed_slot_before_it_grows_anything() {
        let (mut engine, s2) = pressure_anchor_slot_engine();
        let calls_before = engine.step.swap_checked_calls;
        let back_index = calls_before + anchor_swaps_of_a_clean_run();
        engine.step.refuse_swap_on = Some(back_index);
        engine
            .save_slot_pressure_anchor(&s2.slot)
            .expect_err("the refused swap-back surfaces");
        // The refusal record holds the slot's own part under the step, and the part that was
        // under the step in the slot.
        let refused = engine.step.refused_swap.expect("the refusal was recorded");
        let own = (refused[0], refused[1]);
        let under = (refused[2], refused[3]);
        let lease_before = s2.slot.inner.borrow().lease.cells();
        // The repair is refused too: the growth never starts.
        engine.step.refuse_swap_on = Some(back_index + 1);
        let err = engine
            .make_room(&s2, 1 << 20)
            .expect_err("the refused repair stops the growth");
        assert!(
            matches!(err, EngError::Backend { .. }),
            "{}",
            err.describe()
        );
        assert_eq!(
            engine.step.swap_checked_calls,
            back_index + 1,
            "the repair was the only swap attempted"
        );
        {
            let inner = s2.slot.inner.borrow();
            assert!(inner.crossed, "the slot stays crossed");
            assert_eq!(
                inner.lease.cells(),
                lease_before,
                "the lease kept its cells"
            );
            let part = inner.part.as_ref().expect("the slot holds a part");
            assert_eq!(
                (part.cells, part.fed),
                under,
                "the slot still holds the part that was under the step"
            );
        }
        // The step stops refusing: the repair puts the slot's own part back before anything else
        // runs. The part already holds the positions asked for, so no growth follows.
        engine.step.refuse_swap_on = None;
        let calls = engine.step.swap_checked_calls;
        engine
            .make_room(&s2, own.0)
            .expect("the repair runs and the room its part already has is enough");
        assert_eq!(
            engine.step.swap_checked_calls,
            calls + 1,
            "the repair is the only swap"
        );
        let inner = s2.slot.inner.borrow();
        assert!(!inner.crossed, "the slot is no longer crossed");
        let part = inner.part.as_ref().expect("the slot holds its own part");
        assert_eq!(
            (part.cells, part.fed),
            own,
            "the slot holds its own part again"
        );
        assert_eq!(
            (engine.step.running.cells, engine.step.running.fed),
            under,
            "the step runs the part that was under it again"
        );
    }

    /// `repair_crossed` reports a state that no refused swap can produce, and swaps nothing.
    fn assert_crossed_invariant_reported(engine: &mut Engine, what: &str) {
        let calls = engine.step.swap_checked_calls;
        // The report repeats: a second call reports the same state and swaps nothing.
        for _ in 0..2 {
            let err = engine.repair_crossed().expect_err(what);
            assert!(
                matches!(err, EngError::Backend { .. }),
                "{}",
                err.describe()
            );
            assert_eq!(
                engine.step.swap_checked_calls, calls,
                "nothing was swapped: {what}"
            );
            assert!(engine.crossed_any, "the crossing stays recorded: {what}");
        }
    }

    /// No refused swap can produce two crossed containers, or a crossed slot without a part. The
    /// states are set directly to pin the rule that `repair_crossed` reports them and swaps
    /// nothing.
    #[test]
    fn a_crossed_state_no_refused_swap_can_produce_is_reported_and_nothing_is_swapped() {
        // Two warm entries.
        let (mut engine, _s1) = auto_mode_warm_entry_under_pressure(true, FakeAnchorSave::NotSaved);
        let mut s2 = engine.new_session().expect("s2");
        let cancel = AtomicBool::new(false);
        engine
            .reset_for_request(&mut s2, 4096, Some(4), false)
            .expect("grow s2");
        engine.prefill(&mut s2, &[1, 2, 3, 4]).expect("prefill s2");
        engine
            .park_idle_session(&mut s2, ParkReason::IdleTurnEnd, &cancel)
            .expect("stash s2");
        assert_eq!(engine.warm_idle.len(), 2, "two warm entries");
        engine.warm_idle[0].crossed = true;
        engine.warm_idle[1].crossed = true;
        engine.crossed_any = true;
        assert_crossed_invariant_reported(&mut engine, "two crossed warm entries are reported");
        assert!(
            engine.warm_idle.iter().all(|entry| entry.crossed),
            "both entries stay crossed"
        );

        // A warm entry and a slot.
        let (mut engine, s2) = pressure_anchor_slot_engine();
        engine.warm_idle[0].crossed = true;
        s2.slot.inner.borrow_mut().crossed = true;
        engine.crossed_any = true;
        assert_crossed_invariant_reported(
            &mut engine,
            "a crossed entry and a crossed slot are reported",
        );

        // Two slots.
        let (mut engine, s2) = pressure_anchor_slot_engine();
        let s3 = engine.new_session().expect("s3");
        s2.slot.inner.borrow_mut().crossed = true;
        s3.slot.inner.borrow_mut().crossed = true;
        engine.crossed_any = true;
        assert_crossed_invariant_reported(&mut engine, "two crossed slots are reported");

        // A crossed slot without a part.
        let (mut engine, s2) = pressure_anchor_slot_engine();
        {
            let mut inner = s2.slot.inner.borrow_mut();
            inner.crossed = true;
            inner.part = None;
        }
        engine.crossed_any = true;
        assert_crossed_invariant_reported(&mut engine, "a crossed slot without a part is reported");
    }

    #[test]
    fn a_crossed_slot_is_no_idle_candidate_for_a_slot_consumer() {
        let (mut engine, s2) = pressure_anchor_slot_engine();
        let calls_before = engine.step.swap_checked_calls;
        let back_index = calls_before + anchor_swaps_of_a_clean_run();
        engine.step.refuse_swap_on = Some(back_index);
        engine
            .save_slot_pressure_anchor(&s2.slot)
            .expect_err("the swap-back is refused");
        assert!(s2.slot.inner.borrow().crossed, "the slot is crossed");
        s2.slot.inner.borrow_mut().idle = true;
        engine.track_idle_slot(&s2.slot);
        assert!(
            engine.collect_live_idle_slots().is_empty(),
            "a crossed slot is no idle candidate"
        );
        // The same slot, not crossed, is a candidate.
        let (mut twin, twin_s2) = pressure_anchor_slot_engine();
        twin_s2.slot.inner.borrow_mut().idle = true;
        twin.track_idle_slot(&twin_s2.slot);
        assert_eq!(
            twin.collect_live_idle_slots().len(),
            1,
            "the uncrossed slot is an idle candidate"
        );
    }

    #[test]
    fn a_crossed_entry_is_not_selected_by_the_exact_match_or_the_owner_lookup() {
        let (mut engine, s1) = auto_mode_warm_entry_under_pressure(true, FakeAnchorSave::NotSaved);
        let calls_before = engine.step.swap_checked_calls;
        // The parked fixture holds no resident session, so the eviction's own two swaps are the
        // next two calls of the step and the second is the swap-back.
        engine.step.refuse_swap_on = Some(calls_before + 2);
        engine
            .evict_one_warm_idle(0, ParkReason::MemoryPressure)
            .expect_err("the swap-back is refused");
        assert!(engine.warm_idle[0].crossed, "the entry is crossed");
        let owner = engine.warm_idle[0].part_id;
        // The parked session's slot carries the same part id, and it is dropped so that only
        // the warm entry can answer the owner lookup.
        drop(s1);
        assert!(
            engine
                .find_warm_exact_match(&[1, 2, 3, 4, 5, 6, 7, 8], 8)
                .is_none(),
            "a crossed entry is no exact match"
        );
        let calls = engine.step.swap_checked_calls;
        engine
            .materialize_owner_anywhere(owner)
            .expect("the owner lookup finds no crossed entry");
        assert_eq!(
            engine.step.swap_checked_calls, calls,
            "the owner lookup swapped nothing"
        );
        assert_eq!(engine.warm_idle.len(), 1, "the crossed entry stayed");
        assert!(
            engine.warm_idle[0].crossed,
            "the owner lookup left the entry crossed"
        );
        // The same entry, not crossed, is the exact match the lookup would take.
        let (twin, _twin_s1) = auto_mode_warm_entry_under_pressure(true, FakeAnchorSave::NotSaved);
        assert!(
            twin.find_warm_exact_match(&[1, 2, 3, 4, 5, 6, 7, 8], 8)
                .is_some(),
            "the uncrossed entry is an exact match"
        );
    }

    #[test]
    fn a_crossed_entry_is_not_swept_by_the_idle_timeout() {
        let (mut engine, _s1) = auto_mode_warm_entry_under_pressure(true, FakeAnchorSave::NotSaved);
        let calls_before = engine.step.swap_checked_calls;
        engine.step.refuse_swap_on = Some(calls_before + 2);
        engine
            .evict_one_warm_idle(0, ParkReason::MemoryPressure)
            .expect_err("the swap-back is refused");
        assert!(engine.warm_idle[0].crossed, "the entry is crossed");
        engine.idle_timeout = std::time::Duration::ZERO;
        assert!(
            !engine.has_expired_warm_idle(std::time::Instant::now()),
            "a crossed entry has not expired"
        );
        let calls = engine.step.swap_checked_calls;
        engine.background_step_phase(crate::family::executor::BackgroundPhase::Idle);
        assert_eq!(
            engine.step.swap_checked_calls, calls,
            "the sweep started no eviction"
        );
        assert_eq!(
            engine.warm_idle.len(),
            1,
            "the crossed entry was not evicted"
        );
        assert!(
            engine.warm_idle[0].crossed,
            "the sweep left the entry crossed"
        );
        // The same entry, not crossed, expires and is swept.
        let (mut twin, _twin_s1) =
            auto_mode_warm_entry_under_pressure(true, FakeAnchorSave::NotSaved);
        twin.idle_timeout = std::time::Duration::ZERO;
        assert!(
            twin.has_expired_warm_idle(std::time::Instant::now()),
            "the uncrossed entry has expired"
        );
        twin.background_step_phase(crate::family::executor::BackgroundPhase::Idle);
        assert_eq!(twin.warm_idle.len(), 0, "the uncrossed entry was swept");
    }

    #[test]
    fn a_crossed_warm_entry_keeps_its_lease_and_its_credit() {
        let (mut engine, _s1) = auto_mode_warm_entry_under_pressure(true, FakeAnchorSave::NotSaved);
        let calls_before = engine.step.swap_checked_calls;
        let lease_cells = engine.warm_idle[0].lease.cells();
        let credit_cells = engine.warm_idle[0].recurrent_credit_cells();
        let pool_free = engine.pool.free();
        engine.step.refuse_swap_on = Some(calls_before + 2);
        engine
            .evict_one_warm_idle(0, ParkReason::MemoryPressure)
            .expect_err("the swap-back is refused");
        assert!(engine.warm_idle[0].crossed, "the entry is crossed");
        assert_eq!(
            engine.warm_idle[0].lease.cells(),
            lease_cells,
            "the crossed entry released no lease"
        );
        assert_eq!(
            engine.warm_idle[0].recurrent_credit_cells(),
            credit_cells,
            "the crossed entry released no credit"
        );
        assert_eq!(
            engine.pool.free(),
            pool_free,
            "the pool gained no cells from the crossed entry"
        );
    }

    #[test]
    fn pressure_drops_a_warm_entry_after_a_failed_save_when_the_switch_is_off() {
        let (mut engine, _s1) =
            auto_mode_warm_entry_under_pressure(false, FakeAnchorSave::CapacityRefused);
        let mut s2 = engine.new_session().expect("s2");
        // 80,000 cells fit the 112,640-cell pool only after the warm entry's 50,000 are dropped.
        engine
            .reset_for_request(&mut s2, 80_000, Some(4), false)
            .expect("the request succeeds by dropping the warm KV, as before");
        assert_eq!(engine.warm_idle.len(), 0);
    }

    #[test]
    // TODO(park-pressure-test-gaps): the part-less and short-key branches, and the =0 parse,
    // have no test.
    fn pressure_keeps_a_warm_entry_the_host_tier_refuses_when_the_switch_is_on() {
        let (mut engine, _s1) =
            auto_mode_warm_entry_under_pressure(true, FakeAnchorSave::CapacityRefused);
        let mut s2 = engine.new_session().expect("s2");
        let err = engine
            .reset_for_request(&mut s2, 80_000, Some(4), false)
            .expect_err("refused because the host tier cannot take the warm KV");
        assert!(matches!(err, EngError::MemoryPlan(_)), "{}", err.describe());
        assert!(engine.step.anchors.is_empty(), "no anchor was saved");
        assert_eq!(engine.warm_idle.len(), 1);
    }

    #[test]
    fn pressure_keeps_a_warm_entry_the_host_tier_wrote_no_anchor_for() {
        let (mut engine, _s1) = auto_mode_warm_entry_under_pressure(true, FakeAnchorSave::NotSaved);
        let mut s2 = engine.new_session().expect("s2");
        let err = engine
            .reset_for_request(&mut s2, 80_000, Some(4), false)
            .expect_err("refused because the host tier wrote no anchor for the warm KV");
        assert!(matches!(err, EngError::MemoryPlan(_)), "{}", err.describe());
        assert!(engine.step.anchors.is_empty(), "no anchor was saved");
        assert_eq!(engine.warm_idle.len(), 1);
    }

    /// Auto-mode parking with two warm entries: the first keyed `[1, 2, 3, 4]` with 50,000
    /// cells, the second keyed `[5, 6, 7, 8]` with 20,000. The switch is armed and the host
    /// tier writes no anchor for the first key.
    fn two_warm_entries_one_refusing() -> (Engine, PooledSession<FakePart>, PooledSession<FakePart>)
    {
        let tel = Arc::new(SessionParkTelemetry::default());
        tel.set_policy(crate::family::session_park::SessionParkPolicy {
            mode: Some(SessionParkMode::Auto),
            low_watermark_pct: 70,
            high_watermark_pct: 85,
            idle_timeout_ms: 20,
        });
        let mut step = Fake::new(false);
        step.parking_armed = true;
        step.anchoring_armed = true;
        step.pressure_demote_armed = true;
        step.anchor_not_saved_first_token = Some(1);
        step.telemetry = Some(Arc::clone(&tel));
        let (mut engine, mut s1) =
            PooledSessions::new(step, DecodeSession::default(), 4, false).expect("engine");
        engine.pressure_refusal_cooldown = Duration::from_secs(3600);
        let cancel = AtomicBool::new(false);
        let mut s1b = engine.new_session().expect("s1b");
        for (session, prompt, cells) in [
            (&mut s1, [1u32, 2, 3, 4], 50_000),
            (&mut s1b, [5, 6, 7, 8], 20_000),
        ] {
            engine
                .reset_for_request(session, cells, Some(4), false)
                .expect("grow");
            engine.prefill(session, &prompt).expect("prefill");
            engine
                .park_idle_session(session, ParkReason::IdleTurnEnd, &cancel)
                .expect("stash");
        }
        assert_eq!(engine.warm_idle.len(), 2);
        (engine, s1, s1b)
    }

    #[test]
    fn a_refusing_warm_entry_does_not_shadow_the_next_reclaimable_warm_entry() {
        let (mut engine, _s1, _s1b) = two_warm_entries_one_refusing();
        let mut s2 = engine.new_session().expect("s2");
        // The pool holds 112,640 cells: 42,640 are free with both entries, 62,640 with the
        // 50,000-cell entry alone, and 70,000 needs both.
        let err = engine
            .reset_for_request(&mut s2, 70_000, Some(4), false)
            .expect_err("refused: the refusing entry alone is not enough");
        assert!(matches!(err, EngError::MemoryPlan(_)), "{}", err.describe());
        assert_eq!(engine.warm_idle.len(), 1, "the next entry was demoted");
        assert_eq!(engine.step.anchors.len(), 1);
        assert_eq!(engine.step.anchors[0].0, vec![5, 6, 7, 8]);
        assert_eq!(
            engine
                .step
                .anchor_save_first_tokens
                .iter()
                .filter(|&&first| first == 1)
                .count(),
            1,
            "the refusing entry was asked once"
        );
    }

    #[test]
    fn a_refusing_warm_entry_does_not_shadow_the_next_entry_in_the_auto_park_loop() {
        let (mut engine, _s1, _s1b) = two_warm_entries_one_refusing();
        let cancel = AtomicBool::new(false);
        let mut s3 = engine.new_session().expect("s3");
        engine
            .reset_for_request(&mut s3, 20_000, Some(4), false)
            .expect("grow s3");
        engine.prefill(&mut s3, &[9, 10, 11, 12]).expect("prefill");
        // Sizing the third session puts 90,000 of 112,640 cells to use, below the 85%
        // watermark, so it reclaims nothing. A pressure park then reclaims warm entries: it
        // still holds 70,000 cells after the 20,000-cell entry is demoted, so the third
        // session is anchored and reclaimed itself.
        engine
            .park_idle_session(&mut s3, ParkReason::MemoryPressure, &cancel)
            .expect("park s3");
        assert_eq!(engine.warm_idle.len(), 1, "only the refusing entry remains");
        assert_eq!(
            engine
                .step
                .anchors
                .iter()
                .map(|(key, _)| key.clone())
                .collect::<Vec<_>>(),
            vec![vec![5, 6, 7, 8], vec![9, 10, 11, 12]],
            "the next entry and the third session went to the host tier"
        );
        assert_eq!(
            engine
                .step
                .anchor_save_first_tokens
                .iter()
                .filter(|&&first| first == 1)
                .count(),
            1,
            "the refusing entry was asked once"
        );
    }

    #[test]
    fn pressure_keeps_a_warm_entry_and_surfaces_a_device_fault() {
        let (mut engine, _s1) =
            auto_mode_warm_entry_under_pressure(true, FakeAnchorSave::BackendFault);
        let mut s2 = engine.new_session().expect("s2");
        let err = engine
            .reset_for_request(&mut s2, 80_000, Some(4), false)
            .expect_err("the device fault surfaces");
        assert!(
            matches!(err, EngError::Backend { .. }),
            "{}",
            err.describe()
        );
        assert!(engine.step.anchors.is_empty(), "no anchor was saved");
        assert_eq!(engine.warm_idle.len(), 1);
    }

    #[test]
    fn pressure_keeps_an_idle_slot_and_surfaces_a_device_fault() {
        let (mut engine, mut s1) = demote_only_engine(FakeAnchorSave::BackendFault);
        let cancel = AtomicBool::new(false);

        let prompt: Vec<u32> = (0..66_000).map(|i| (i % 7) + 1).collect();
        engine
            .reset_for_request(&mut s1, prompt.len() + 16, Some(4), true)
            .expect("first turn");
        engine.prefill(&mut s1, &prompt).expect("prefill");
        let mut g1 = generation(2);
        engine.decode(&mut s1, &mut g1).expect("decode");
        let first_turn_history = engine.history(&s1).to_vec();
        engine
            .park_idle_session(&mut s1, ParkReason::IdleTurnEnd, &cancel)
            .expect("idle");

        let mut continuation = first_turn_history.clone();
        continuation.extend_from_slice(&[3, 4]);
        let mut s2 = engine.new_session().expect("s2");
        let err = engine
            .reset_for_request(&mut s2, continuation.len() + 8, Some(4), true)
            .expect_err("the device fault surfaces");
        assert!(
            matches!(err, EngError::Backend { .. }),
            "{}",
            err.describe()
        );
        assert!(engine.step.anchors.is_empty());
        assert!(engine.session_has_part(&s1));
    }

    /// The demotion-only configuration on the plain fake: session parking and semantic anchors
    /// are off and the switch is armed. Session `s1` is idle with a 50,000-cell device part
    /// keyed `[1, 2, 3, 4]`. With `refuse` the host tier writes no anchor for that key.
    fn idle_slot_under_pressure_demotion(refuse: bool) -> (Engine, PooledSession<FakePart>) {
        let mut step = Fake::new(false);
        step.pressure_demote_armed = true;
        step.anchor_not_saved_first_token = refuse.then_some(1);
        let (mut engine, mut s1) =
            PooledSessions::new(step, DecodeSession::default(), 4, false).expect("engine");
        engine.pressure_refusal_cooldown = Duration::from_secs(3600);
        let cancel = AtomicBool::new(false);
        engine
            .reset_for_request(&mut s1, 50_000, Some(4), false)
            .expect("grow s1");
        engine.prefill(&mut s1, &[1, 2, 3, 4]).expect("prefill");
        engine
            .park_idle_session(&mut s1, ParkReason::IdleTurnEnd, &cancel)
            .expect("idle");
        assert!(engine.session_has_part(&s1));
        (engine, s1)
    }

    #[test]
    fn demand_demotes_an_idle_slot_through_the_host_tier_when_the_switch_is_on() {
        let (mut engine, s1) = idle_slot_under_pressure_demotion(false);
        let mut s2 = engine.new_session().expect("s2");
        // 80,000 cells fit the 112,640-cell pool only after the idle slot's 50,000 are demoted.
        engine
            .reset_for_request(&mut s2, 80_000, Some(4), false)
            .expect("the request succeeds by demoting the idle KV");
        assert_eq!(engine.step.anchors.len(), 1);
        assert_eq!(engine.step.anchors[0].0, vec![1, 2, 3, 4]);
        assert!(!engine.session_has_part(&s1));
    }

    #[test]
    fn demand_keeps_an_idle_slot_the_host_tier_refuses_when_the_switch_is_on() {
        let (mut engine, s1) = idle_slot_under_pressure_demotion(true);
        let mut s2 = engine.new_session().expect("s2");
        let err = engine
            .reset_for_request(&mut s2, 80_000, Some(4), false)
            .expect_err("refused because the host tier wrote no anchor for the idle KV");
        assert!(matches!(err, EngError::MemoryPlan(_)), "{}", err.describe());
        assert!(engine.step.anchors.is_empty(), "no anchor was saved");
        assert!(engine.session_has_part(&s1), "the idle slot keeps its KV");
        assert_eq!(
            engine.step.anchor_save_first_tokens,
            vec![1],
            "the refusing slot was asked once"
        );
    }

    #[test]
    fn a_pressure_park_demotes_through_the_host_tier_and_keeps_the_kv_on_a_refusal() {
        let cancel = AtomicBool::new(false);
        let (mut engine, mut s1) = idle_slot_under_pressure_demotion(false);
        engine
            .park_idle_session(&mut s1, ParkReason::MemoryPressure, &cancel)
            .expect("pressure park");
        assert_eq!(engine.step.anchors.len(), 1, "the KV went to the host tier");
        assert!(!engine.session_has_part(&s1));

        let (mut engine, mut s1) = idle_slot_under_pressure_demotion(true);
        engine
            .park_idle_session(&mut s1, ParkReason::MemoryPressure, &cancel)
            .expect("pressure park");
        assert!(engine.step.anchors.is_empty(), "no anchor was saved");
        assert!(
            engine.session_has_part(&s1),
            "the refused slot keeps its KV"
        );
    }

    /// Two idle slots that hold device parts under the armed switch: `a` keyed `[1, 2, 3]` and
    /// `b` keyed `[4, 5, 6]`. With `not_saved` the host tier writes no anchor for `a`'s key;
    /// otherwise it fails that save with a capacity error.
    fn two_idle_slots_under_pressure(
        not_saved: bool,
    ) -> (Engine, PooledSession<FakePart>, PooledSession<FakePart>) {
        let mut step = Fake::new(false);
        step.pressure_demote_armed = true;
        if not_saved {
            step.anchor_not_saved_first_token = Some(1);
        } else {
            step.fail_anchor_plan_first_token = Some(1);
        }
        let (mut engine, mut a) =
            PooledSessions::new(step, DecodeSession::default(), 4, false).expect("engine");
        engine
            .reset_for_request(&mut a, 100, None, false)
            .expect("a");
        let mut b = engine.new_session().expect("b");
        engine
            .reset_for_request(&mut b, 100, None, false)
            .expect("b");
        for (session, key) in [(&a, [1u32, 2, 3]), (&b, [4, 5, 6])] {
            {
                let mut inner = session.slot.inner.borrow_mut();
                inner.idle = true;
                inner.valid_prefix = Arc::from(key);
            }
            engine.track_idle_slot(&session.slot);
        }
        (engine, a, b)
    }

    #[test]
    fn a_refusing_idle_slot_does_not_shadow_the_next_reclaimable_slot() {
        let (mut engine, a, b) = two_idle_slots_under_pressure(true);
        engine.pressure_refusal_cooldown = Duration::from_secs(3600);
        assert!(
            engine
                .reclaim_one_idle_or_warm_for_pressure()
                .expect("reclaim")
        );
        assert!(
            engine.session_has_part(&a),
            "the refusing slot keeps its KV"
        );
        assert!(!engine.session_has_part(&b), "the next slot was demoted");
        assert_eq!(engine.step.anchors.len(), 1);
        assert_eq!(engine.step.anchors[0].0, vec![4, 5, 6]);
        // The refusing slot is left alone for its cooldown: the next sweep does not ask again.
        assert!(
            !engine
                .reclaim_one_idle_or_warm_for_pressure()
                .expect("second reclaim")
        );
        assert_eq!(
            engine.step.anchor_save_first_tokens,
            vec![1, 4],
            "the refusing slot was asked once"
        );
    }

    #[test]
    fn a_failing_idle_slot_does_not_shadow_the_next_reclaimable_slot() {
        let (mut engine, a, b) = two_idle_slots_under_pressure(false);
        engine.pressure_refusal_cooldown = Duration::from_secs(3600);
        assert!(
            engine
                .reclaim_one_idle_or_warm_for_pressure()
                .expect("reclaim")
        );
        assert!(engine.session_has_part(&a), "the failing slot keeps its KV");
        assert!(!engine.session_has_part(&b), "the next slot was demoted");
        assert_eq!(engine.step.anchors.len(), 1);
        assert_eq!(engine.step.anchors[0].0, vec![4, 5, 6]);
        // The failing slot is left alone for its cooldown: the next sweep does not ask again.
        assert!(
            !engine
                .reclaim_one_idle_or_warm_for_pressure()
                .expect("second reclaim")
        );
        assert_eq!(
            engine.step.anchor_save_first_tokens,
            vec![1, 4],
            "the failing slot was asked once"
        );
    }

    #[test]
    fn auto_mode_retains_warm_vram_below_watermark_and_reclaims_on_pressure_timeout_and_cancel() {
        let tel = Arc::new(SessionParkTelemetry::default());
        tel.set_policy(crate::family::session_park::SessionParkPolicy {
            mode: Some(SessionParkMode::Auto),
            low_watermark_pct: 70,
            high_watermark_pct: 85,
            idle_timeout_ms: 20,
        });
        let mut step = Fake::new(false);
        step.parking_armed = true;
        step.anchoring_armed = true;
        step.telemetry = Some(Arc::clone(&tel));
        let (mut engine, mut s1) =
            PooledSessions::new(step, DecodeSession::default(), 4, false).expect("engine");
        let cancel = AtomicBool::new(false);

        // 1. SeedIdle in Auto mode keeps initial part warm without tearing down GPU buffers.
        assert_eq!(tel.snapshot().park_seed_idle, 0);
        assert!(engine.session_has_part(&s1));

        // 2. Turn 1 (< 70% utilization): prefill 260 tokens, save TurnPreThink, decode 2, IdleTurnEnd.
        let mut t1_prompt: Vec<u32> = (0..260).map(|i| (i % 7) + 1).collect();
        engine
            .reset_for_request(&mut s1, t1_prompt.len() + 16, Some(4), true)
            .expect("reset1");
        engine.prefill(&mut s1, &t1_prompt).expect("prefill1");
        assert!(
            engine
                .save_semantic_anchor(&s1, &t1_prompt, AnchorKind::TurnPreThink, &cancel)
                .expect("save pre_think")
        );
        let mut g1 = generation(2);
        let b1 = engine.decode(&mut s1, &mut g1).expect("decode1");
        assert!(!b1.tokens.is_empty());
        let full_hist = engine.history(&s1).to_vec();
        engine
            .park_idle_session(&mut s1, ParkReason::IdleTurnEnd, &cancel)
            .expect("auto park warm");
        // Slot stays warm in `warm_idle` with 0 reclaimed cells and 0 PostDecode D2H saves!
        assert_eq!(engine.warm_idle.len(), 1);
        assert_eq!(tel.snapshot().reclaimed_cells_total, 0);
        assert!(
            !engine
                .step
                .anchors
                .iter()
                .any(|(_, k)| *k == AnchorKind::PostDecode)
        );

        // 3. Exact prefix continuation adopts warm VRAM slot in O(1) (`PrefixSource::Device`).
        let mut exact_cont = full_hist.clone();
        exact_cont.extend_from_slice(&[3, 4]);
        engine
            .reset_for_request(&mut s1, exact_cont.len() + 8, Some(4), true)
            .expect("reset exact");
        let r_exact = engine
            .restore_prefix_under(&mut s1, &exact_cont, exact_cont.len() - 1)
            .expect("restore exact");
        assert_eq!(r_exact, full_hist.len());
        assert_eq!(engine.warm_idle.len(), 0);
        assert_eq!(
            engine.prefix_report().expect("report").tier.source,
            crate::sched::job::PrefixSource::Device
        );
        engine
            .prefill(&mut s1, &exact_cont[r_exact..])
            .expect("prefill exact tail");
        engine
            .park_idle_session(&mut s1, ParkReason::IdleTurnEnd, &cancel)
            .expect("stash again");
        assert_eq!(engine.warm_idle.len(), 1);

        // 4. <think>-stripped continuation rewinds to `t1_prompt` while reusing the warm part!
        t1_prompt.extend_from_slice(&[5, 6, 7]);
        engine
            .reset_for_request(&mut s1, t1_prompt.len() + 8, Some(4), true)
            .expect("reset strip");
        let r_strip = engine
            .restore_prefix_under(&mut s1, &t1_prompt, t1_prompt.len() - 1)
            .expect("restore strip");
        assert_eq!(r_strip, 260);
        assert_eq!(engine.warm_idle.len(), 0);
        engine
            .prefill(&mut s1, &t1_prompt[r_strip..])
            .expect("prefill strip");

        // 5. High-utilization request (>= 85% of POOL = 110 Ki cells) triggers pressure eviction
        // of warm_idle down to <= 70%, materializing PostDecode into cold store first!
        engine
            .reset_for_request(&mut s1, 50_000, Some(4), false)
            .expect("grow s1 to ~51K");
        engine
            .prefill(&mut s1, &[1, 2, 3, 4])
            .expect("prefill big1");
        engine
            .park_idle_session(&mut s1, ParkReason::IdleTurnEnd, &cancel)
            .expect("stash ~51K (<85%)");
        assert_eq!(engine.warm_idle.len(), 1);
        assert_eq!(tel.snapshot().reclaimed_cells_total, 0);

        let mut s2 = engine.new_session().expect("s2");
        engine
            .reset_for_request(&mut s2, 50_000, Some(4), false)
            .expect("s2 pushes total > 85% -> evicts s1 warm_idle");
        assert_eq!(engine.warm_idle.len(), 0);
        assert!(tel.snapshot().park_memory_pressure >= 1);
        assert!(tel.snapshot().reclaimed_cells_total >= 50_000);
        assert!(
            engine
                .step
                .anchors
                .iter()
                .any(|(_, k)| *k == AnchorKind::PostDecode),
            "pressure eviction must materialize PostDecode anchor before dropping warm part"
        );

        // 6. Idle timeout expiration via `background_step()` parks and reclaims expired warm slot.
        engine.prefill(&mut s2, &[2, 3, 4]).expect("prefill s2");
        // Shrink s2 below 70% first so IdleTurnEnd stashes it warm.
        engine
            .reset_for_request(&mut s2, 64, Some(4), false)
            .expect("shrink s2");
        engine.prefill(&mut s2, &[2, 3, 4]).expect("prefill small");
        engine
            .park_idle_session(&mut s2, ParkReason::IdleTurnEnd, &cancel)
            .expect("stash s2 warm");
        assert_eq!(engine.warm_idle.len(), 1);
        assert!(ExecutorOps::next_background_wait(&engine).is_some());
        std::thread::sleep(Duration::from_millis(25));
        assert!(ExecutorOps::background_pending(&engine));
        ExecutorOps::background_step(&mut engine);
        assert_eq!(engine.warm_idle.len(), 0);
        assert_eq!(tel.snapshot().park_idle_turn_end, 1);

        // 7. Mid-stream cancellation in Auto mode leaves 0 stranded cells.
        engine
            .reset_for_request(&mut s2, 128, Some(4), false)
            .expect("reset cancel");
        engine.prefill(&mut s2, &[1, 2, 3]).expect("prefill cancel");
        let c_flag = AtomicBool::new(true);
        engine
            .park_idle_session(&mut s2, ParkReason::Cancelled, &c_flag)
            .expect("cancel reclaim");
        assert_eq!(engine.warm_idle.len(), 0);
        assert_eq!(tel.snapshot().park_cancelled, 1);
        assert_eq!(tel.snapshot().live_allocated_cells, 0);
    }

    struct VramPart {
        cells: usize,
        fed: usize,
        last_tok: u32,
        used: Arc<std::sync::atomic::AtomicU64>,
    }

    impl Drop for VramPart {
        fn drop(&mut self) {
            self.used
                .fetch_sub(self.cells as u64, std::sync::atomic::Ordering::SeqCst);
        }
    }

    struct VramHost {
        ceiling: usize,
        running: VramPart,
        used: Arc<std::sync::atomic::AtomicU64>,
        budget: Arc<std::sync::atomic::AtomicU64>,
        tel: Arc<SessionParkTelemetry>,
    }

    impl VramHost {
        fn new(ceiling: usize, budget: u64) -> Self {
            let used = Arc::new(std::sync::atomic::AtomicU64::new(ceiling as u64));
            let budget = Arc::new(std::sync::atomic::AtomicU64::new(budget));
            Self {
                ceiling,
                running: VramPart {
                    cells: ceiling,
                    fed: 0,
                    last_tok: 0,
                    used: Arc::clone(&used),
                },
                used,
                budget,
                tel: Arc::new(SessionParkTelemetry::default()),
            }
        }

        fn alloc(&self, cells: usize) -> Result<VramPart> {
            let need = cells as u64;
            let cur = self.used.load(std::sync::atomic::Ordering::SeqCst);
            let cap = self.budget.load(std::sync::atomic::Ordering::SeqCst);
            if cur.saturating_add(need) > cap {
                return Err(EngError::MemoryPlan(format!(
                    "vram exhausted: used {cur} + need {need} > budget {cap}"
                )));
            }
            self.used
                .fetch_add(need, std::sync::atomic::Ordering::SeqCst);
            Ok(VramPart {
                cells,
                fed: 0,
                last_tok: 0,
                used: Arc::clone(&self.used),
            })
        }
    }

    impl TokenStepper for VramHost {
        const OPERATION: &'static str = "vram_host";

        fn feed(&mut self, token: u32) -> Result<()> {
            self.running.fed += 1;
            self.running.last_tok = self.running.last_tok.wrapping_add(token).wrapping_add(1);
            Ok(())
        }

        fn logits(&mut self, token: u32) -> Result<Vec<f32>> {
            self.feed(token)?;
            let pick = ((self.running.last_tok as usize) % (VOCAB - 1)).max(1);
            let pick = if pick == EOS as usize { 1 } else { pick };
            let mut row = vec![0.0; VOCAB];
            row[pick] = 4.0;
            Ok(row)
        }

        fn fed(&self) -> usize {
            self.running.fed
        }

        fn reset(&mut self) -> Result<()> {
            self.running.fed = 0;
            self.running.last_tok = 0;
            Ok(())
        }
    }

    impl ExecutorOps for VramHost {
        type Session = DecodeSession;

        fn history<'s>(&self, st: &'s DecodeSession) -> &'s [u32] {
            st.history()
        }

        fn reset(&mut self, st: &mut DecodeSession) -> Result<()> {
            st.reset(self)
        }

        fn prefill(&mut self, st: &mut DecodeSession, toks: &[u32]) -> Result<()> {
            let cells = self.running.cells;
            st.prefill(self, toks, cells)
        }

        fn decode(
            &mut self,
            st: &mut DecodeSession,
            generation: &mut GenerationState,
        ) -> Result<DecodeBatch> {
            let limits = Limits {
                eos: &[EOS],
                sampler_vocab: VOCAB,
                context_limit: self.running.cells,
            };
            st.decode(self, generation, &limits)
        }

        fn boundary(&mut self, _st: &mut DecodeSession) {}
    }

    impl PartHost for VramHost {
        type Part = VramPart;
        const LABEL: &'static str = "vram_host";

        fn check_sessions(&self) -> Result<()> {
            Ok(())
        }

        fn context_cells(&self) -> usize {
            self.running.cells
        }

        fn ceiling_cells(&self) -> usize {
            self.ceiling
        }

        fn new_part(&mut self, cells: usize) -> Result<VramPart> {
            self.alloc(cells)
        }

        fn swap_part(&mut self, part: &mut VramPart) {
            std::mem::swap(&mut self.running, part);
        }

        fn grow_part(&mut self, part: &mut VramPart, cells: usize) -> Result<()> {
            let mut bigger = self.alloc(cells)?;
            bigger.fed = part.fed;
            bigger.last_tok = part.last_tok;
            *part = bigger;
            Ok(())
        }

        fn part_cells(part: &VramPart) -> usize {
            part.cells
        }

        fn part_fed(part: &VramPart) -> usize {
            part.fed
        }

        fn part_bytes_at(&self, cells: usize) -> u64 {
            cells as u64
        }

        fn free_device_bytes(&self) -> Option<u64> {
            let cap = self.budget.load(std::sync::atomic::Ordering::SeqCst);
            let cur = self.used.load(std::sync::atomic::Ordering::SeqCst);
            Some(cap.saturating_sub(cur))
        }

        fn eos_ids(&self) -> Arc<[u32]> {
            Arc::from([EOS])
        }

        fn sampler_vocab(&self) -> usize {
            VOCAB
        }

        fn embedding_rows(&self) -> usize {
            VOCAB
        }

        fn session_parking_armed(&self) -> bool {
            false
        }

        fn semantic_anchors_armed(&self) -> bool {
            false
        }

        fn session_park_telemetry(&self) -> Option<&Arc<SessionParkTelemetry>> {
            Some(&self.tel)
        }
    }

    #[test]
    fn off_mode_three_idle_sessions_reclaim_on_demand_and_unsatisfiable_resize_leaves_no_leaks() {
        // Solo reference run to verify exact token parity for surviving decoders.
        let active_prompt: Vec<u32> = (0..5_000).map(|i| ((i % 7) + 1) as u32).collect();
        let ref_tokens = {
            let host = VramHost::new(16_384, 32_768);
            let (mut ref_eng, mut ref_s) =
                PooledSessions::new(host, DecodeSession::default(), 4, false).expect("ref");
            ref_eng
                .reset_for_request(&mut ref_s, active_prompt.len(), Some(6), false)
                .expect("ref reset");
            ref_eng
                .prefill(&mut ref_s, &active_prompt)
                .expect("ref prefill");
            let mut g = generation(6);
            let mut out = Vec::new();
            while out.len() < 6 {
                let b = ref_eng.decode(&mut ref_s, &mut g).expect("ref decode");
                out.extend(b.tokens);
                if b.finish.is_some() {
                    break;
                }
            }
            out
        };
        assert_eq!(ref_tokens.len(), 6);

        // Budget = 15,360 B (1,024 idle holder + up to 14,336 single-session cells; pool = 16,384).
        let host = VramHost::new(16_384, 32_768);
        let budget = Arc::clone(&host.budget);
        let tel = Arc::clone(&host.tel);
        let (mut engine, mut s1) =
            PooledSessions::new(host, DecodeSession::default(), 4, false).expect("engine");
        budget.store(15_360, std::sync::atomic::Ordering::SeqCst);
        assert_eq!(
            engine.session_capacity_bounds(),
            Some(SessionCapacityBounds {
                total_cells: 16_384,
                max_session_cells: 14_336,
            })
        );

        let mut s2 = engine.new_session().expect("s2");
        let mut s3 = engine.new_session().expect("s3");
        let cancel = AtomicBool::new(false);
        let wave0_prompt: Vec<u32> = (0..3_200).map(|i| ((i % 5) + 1) as u32).collect();

        // 1. Leave three idle sessions occupying GPU cells with Honeycomb parking disabled (`Off`).
        for s in [&mut s1, &mut s2, &mut s3] {
            engine
                .reset_for_request(s, wave0_prompt.len(), Some(4), false)
                .expect("wave0 reset");
            engine.prefill(s, &wave0_prompt).expect("wave0 prefill");
            let mut g = generation(2);
            let b = engine.decode(s, &mut g).expect("wave0 decode");
            assert!(!b.tokens.is_empty());
            engine
                .park_idle_session(s, ParkReason::IdleTurnEnd, &cancel)
                .expect("off idle mark");
        }
        assert!(engine.session_has_part(&s1) && engine.session_lease_cells(&s1) >= 3_204);
        assert!(engine.session_has_part(&s2) && engine.session_lease_cells(&s2) >= 3_204);
        assert!(engine.session_has_part(&s3) && engine.session_lease_cells(&s3) >= 3_204);
        assert_eq!(tel.snapshot().reclaim_count_total, 0);

        // 2. Active decoder `s4` arrives needing >= 5,006 cells; `Off` mode reclaims only the
        //    idle sessions needed to fund `s4` without recording Honeycomb park events.
        let mut s4 = engine.new_session().expect("s4");
        engine
            .reset_for_request(&mut s4, active_prompt.len(), Some(6), false)
            .expect("s4 reclaims idle sessions on demand");
        engine.prefill(&mut s4, &active_prompt).expect("s4 prefill");
        let mut g4 = generation(6);
        let mut s4_tokens = Vec::new();
        let first_b = engine.decode(&mut s4, &mut g4).expect("s4 first token");
        s4_tokens.extend(first_b.tokens);
        assert_eq!(tel.snapshot().reclaim_count_total, 0);

        // 3. Force the condition where `PooledSessions::resize` cannot obtain requested capacity
        //    (`9,500` tokens while `s4` holds ~6,144 cells out of 14,336 usable VRAM).
        let err = engine
            .reset_for_request(&mut s1, 9_500, Some(8), false)
            .expect_err("resize must refuse when active decoder holds remaining capacity");
        assert!(matches!(err, EngError::MemoryPlan(_)), "{err:?}");
        // Rejected request leaves zero leaked cells or session state!
        assert_eq!(engine.session_lease_cells(&s1), 0);
        assert!(!engine.session_has_part(&s1));
        assert_eq!(engine.session_lease_cells(&s2), 0);
        assert_eq!(engine.session_lease_cells(&s3), 0);
        assert_eq!(
            engine.pool.free(),
            16_384 - engine.session_lease_cells(&s4),
            "only active decoder s4 may hold cells after failed resize"
        );

        // 4. Existing decoder `s4` continues operating with exact output parity.
        while s4_tokens.len() < 6 {
            let b = engine.decode(&mut s4, &mut g4).expect("s4 decode cont");
            s4_tokens.extend(b.tokens);
            if b.finish.is_some() {
                break;
            }
        }
        assert_eq!(s4_tokens, ref_tokens);

        // 5. Cancellation in `Off` mode immediately releases all leased session cells and VRAM.
        engine
            .park_idle_session(&mut s4, ParkReason::IdleTurnEnd, &cancel)
            .expect("s4 idle");
        engine
            .reset_for_request(&mut s2, 2_000, Some(4), false)
            .expect("s2 resize");
        assert!(engine.session_lease_cells(&s2) >= 2_004);
        let c_true = AtomicBool::new(true);
        engine
            .park_idle_session(&mut s2, ParkReason::Cancelled, &c_true)
            .expect("s2 cancel");
        assert_eq!(engine.session_lease_cells(&s2), 0);
        assert!(!engine.session_has_part(&s2));
    }

    #[test]
    fn elastic_moe_eviction_grows_pool_invalidates_graphs_and_restores_on_slack() {
        let mut step = Fake::new(false);
        step.evict_max_cells = 32_768;
        step.evict_trained_ceiling = Some(POOL + 32_768);
        let (mut engine, mut s1) =
            PooledSessions::new(step, DecodeSession::default(), 4, false).expect("engine");
        let base_total = engine.pool.total();
        assert_eq!(base_total, POOL);
        assert_eq!(engine.step.evicted_cells, 0);

        // 1. Comfortable demand within base pool -> 0 experts evicted (strictly demand-driven).
        engine
            .reset_for_request(&mut s1, 40_000, Some(4), false)
            .expect("s1 fits base");
        let mut s2 = engine.new_session().expect("s2 admitted");
        engine
            .reset_for_request(&mut s2, 20_000, Some(4), false)
            .expect("s2 fits base (s1 now inactive in live_slots, s2 resident in step)");
        assert_eq!(engine.step.evicted_cells, 0);
        assert_eq!(engine.pool.total(), base_total);

        // 2. Concurrent s3 pushes total demand past base pool -> triggers expert eviction,
        // invalidates BOTH inactive s1 (in live_slots) AND resident s2 (in step), and grows CellPool!
        let mut s3 = engine.new_session().expect("s3 admitted");
        engine
            .reset_for_request(&mut s3, 70_000, Some(4), false)
            .expect("s3 triggers elastic pool growth via expert eviction");
        assert!(
            engine.step.evicted_cells > 0,
            "pressure above base pool must trigger physical expert eviction"
        );
        assert!(
            engine.pool.total() > base_total,
            "CellPool total must expand after expert eviction"
        );
        // Inactive s1 (in live_slots) AND formerly-resident s2 (swapped out when s3 activated)
        // both had their captured graphs invalidated before bank compaction.
        let s1_inval = s1
            .slot
            .inner
            .borrow()
            .part
            .as_ref()
            .expect("s1 inactive part")
            .graph_invalidations;
        let s2_inval = s2
            .slot
            .inner
            .borrow()
            .part
            .as_ref()
            .expect("s2 inactive part")
            .graph_invalidations;
        assert!(
            s1_inval >= 1 && s2_inval >= 1,
            "both inactive and active session part graphs must be invalidated before bank mutation (s1={s1_inval}, s2={s2_inval})"
        );

        // 3. Calm-watermark + continuous cooldown + backoff anti-spin checks:
        // While s1+s2+s3 remain active (>60% of base_total), even ZERO cooldown must NOT restore!
        engine.set_moe_restore_cooldown(Duration::ZERO);
        ExecutorOps::background_step(&mut engine);
        assert!(
            engine.step.evicted_cells > 0,
            "calm watermark (>60% live cells) must block restoration even with zero cooldown"
        );
        // Restore default 15s cooldown, then drop s3 (live drops below 60%): cooldown holds!
        engine.set_moe_restore_cooldown(Duration::from_secs(15));
        drop(s3);
        engine.reclaim();
        assert!(
            !ExecutorOps::background_pending(&engine),
            "within sustained-calm cooldown, background_pending must stay false"
        );
        assert!(
            ExecutorOps::next_background_wait(&engine).is_some_and(|w| !w.is_zero()),
            "next_background_wait must report remaining calm cooldown"
        );
        ExecutorOps::background_step(&mut engine);
        assert!(
            engine.step.evicted_cells > 0,
            "anti-thrash cooldown must prevent immediate ping-pong restore right after eviction"
        );
        // Once sustained calm cooldown elapses, background slack restoration shrinks pool back to base!
        engine.set_moe_restore_cooldown(Duration::ZERO);
        ExecutorOps::background_step(&mut engine);
        assert_eq!(
            engine.step.evicted_cells, 0,
            "slack restoration must restore evicted experts once burst finishes"
        );
        assert_eq!(
            engine.pool.total(),
            base_total,
            "CellPool total must contract back to base after full restoration"
        );
    }

    #[test]
    fn elastic_moe_eviction_with_real_controller_and_staging_reserve_restores_to_zero() {
        use crate::family::mem::moe_evict::{
            DEFAULT_STAGING_RESERVE_BYTES as STAGING_RESERVE, MemoryPressureDemand, MoeEvictConfig,
            MoeEvictController,
        };
        use crate::family::mem::moe_heat::{
            MoeHeatConfig, MoeHeatEpochTracker, MoeHeatGeometry, MoeHeatMode,
        };

        const KV_PER_CELL: u64 = 10_880;
        const LAYERS: usize = 8;
        const EXPERTS: usize = 64;
        const TOP_K: usize = 8;
        const EXPERT_BYTES: u64 = 2 << 20; // 2 MiB/expert -> 1024 MiB total experts

        struct RealControllerHost {
            running: FakePart,
            controller: MoeEvictController,
            heat: MoeHeatEpochTracker,
            live_parts_cells: Rc<std::cell::Cell<usize>>,
            base_vram_free_at_zero_kv: u64,
            trained_ceiling: usize,
        }

        impl RealControllerHost {
            fn live_staging_bytes(&self) -> u64 {
                if self.controller.has_evicted() {
                    STAGING_RESERVE
                } else {
                    0
                }
            }
        }

        impl TokenStepper for RealControllerHost {
            const OPERATION: &'static str = "real_evict_fake";
            fn feed(&mut self, _token: u32) -> Result<()> {
                self.running.fed += 1;
                Ok(())
            }
            fn logits(&mut self, token: u32) -> Result<Vec<f32>> {
                self.running.fed += 1;
                let mut row = vec![0.0; VOCAB];
                row[next_of(token) as usize] = 4.0;
                Ok(row)
            }
            fn fed(&self) -> usize {
                self.running.fed
            }
            fn reset(&mut self) -> Result<()> {
                self.running.fed = 0;
                Ok(())
            }
        }

        impl ExecutorOps for RealControllerHost {
            type Session = DecodeSession;
            fn history<'s>(&self, st: &'s DecodeSession) -> &'s [u32] {
                st.history()
            }
            fn reset(&mut self, st: &mut DecodeSession) -> Result<()> {
                st.reset(self)
            }
            fn prefill(&mut self, st: &mut DecodeSession, toks: &[u32]) -> Result<()> {
                let cells = self.running.cells;
                st.prefill(self, toks, cells)
            }
            fn decode(
                &mut self,
                st: &mut DecodeSession,
                generation: &mut GenerationState,
            ) -> Result<DecodeBatch> {
                let limits = Limits {
                    eos: &[EOS],
                    sampler_vocab: VOCAB,
                    context_limit: self.running.cells,
                };
                st.decode(self, generation, &limits)
            }
            fn boundary(&mut self, _st: &mut DecodeSession) {}
            fn save_prefix(
                &mut self,
                _st: &DecodeSession,
                _key: &[u32],
                _kind: SaveKind,
            ) -> Result<bool> {
                Ok(false)
            }
            fn restore_prefix(
                &mut self,
                _st: &mut DecodeSession,
                _prompt: &[u32],
            ) -> Result<usize> {
                Ok(0)
            }
        }

        struct TrackedPart {
            cells: usize,
            fed: usize,
            tracker: Rc<std::cell::Cell<usize>>,
        }

        impl TrackedPart {
            fn new(cells: usize, tracker: Rc<std::cell::Cell<usize>>) -> Self {
                tracker.set(tracker.get().saturating_add(cells));
                Self {
                    cells,
                    fed: 0,
                    tracker,
                }
            }
        }

        impl Drop for TrackedPart {
            fn drop(&mut self) {
                self.tracker
                    .set(self.tracker.get().saturating_sub(self.cells));
            }
        }

        impl PartHost for RealControllerHost {
            type Part = TrackedPart;
            const LABEL: &'static str = "real_evict_fake";

            fn check_sessions(&self) -> Result<()> {
                Ok(())
            }
            fn context_cells(&self) -> usize {
                self.running.cells
            }
            fn trained_ceiling_cells(&self) -> usize {
                self.trained_ceiling
            }
            fn moe_evict_reclaimable(&self) -> (usize, u64) {
                (
                    self.controller.potential_extra_kv_cells(),
                    self.controller.potential_reclaimable_bytes(),
                )
            }
            fn has_evicted_experts(&self) -> bool {
                self.controller.has_evicted()
            }
            fn moe_evict_staging_bytes(&self) -> u64 {
                self.live_staging_bytes()
            }
            fn would_reclaim_for_demand(&self, deficit_bytes: u64, prefill_active: bool) -> bool {
                let plan = self.controller.plan(
                    &self.heat,
                    MemoryPressureDemand {
                        deficit_bytes,
                        prefill_active,
                        ..Default::default()
                    },
                );
                !plan.is_noop()
            }
            fn would_restore_on_slack(&self, slack_bytes: u64, prefill_active: bool) -> bool {
                let plan = self.controller.plan(
                    &self.heat,
                    MemoryPressureDemand {
                        slack_bytes,
                        prefill_active,
                        ..Default::default()
                    },
                );
                !plan.is_noop()
            }
            fn reclaim_experts_for_demand(
                &mut self,
                deficit_bytes: u64,
                pool_free_cells: usize,
                prefill_active: bool,
            ) -> Result<((usize, u64), Option<EngError>)> {
                let before = self.controller.report();
                let plan = self.controller.plan(
                    &self.heat,
                    MemoryPressureDemand {
                        deficit_bytes,
                        prefill_active,
                        ..Default::default()
                    },
                );
                if plan.is_noop() {
                    return Ok(((0, 0), None));
                }
                self.controller
                    .commit_plan_with_heat(&plan, &self.heat, 512);
                let after = self.controller.report();
                let raw_delta = (after.net_extra_kv_cells as usize)
                    .saturating_sub(before.net_extra_kv_cells as usize);
                let floor = crate::family::mem::DEVICE.runtime_overhead_floor;
                let avail = self
                    .free_device_bytes()
                    .unwrap_or(0)
                    .saturating_sub(floor)
                    .saturating_sub((pool_free_cells as u64).saturating_mul(KV_PER_CELL));
                let vram_backed = usize::try_from(avail / KV_PER_CELL).unwrap_or(usize::MAX);
                let unlocked = raw_delta.min(vram_backed);
                Ok((
                    (
                        unlocked,
                        after
                            .net_reclaimed_bytes
                            .saturating_sub(before.net_reclaimed_bytes),
                    ),
                    None,
                ))
            }
            fn restore_experts_on_slack(
                &mut self,
                slack_bytes: u64,
                prefill_active: bool,
            ) -> Result<((usize, u64), Option<EngError>)> {
                let before = self.controller.report();
                let plan = self.controller.plan(
                    &self.heat,
                    MemoryPressureDemand {
                        slack_bytes,
                        prefill_active,
                        ..Default::default()
                    },
                );
                if plan.is_noop() {
                    return Ok(((0, 0), None));
                }
                self.controller
                    .commit_plan_with_heat(&plan, &self.heat, 512);
                let after = self.controller.report();
                let shrink = (before.net_extra_kv_cells as usize)
                    .saturating_sub(after.net_extra_kv_cells as usize);
                let restored = before
                    .net_reclaimed_bytes
                    .saturating_sub(after.net_reclaimed_bytes);
                Ok(((shrink, restored), None))
            }
            fn new_part(&mut self, cells: usize) -> Result<TrackedPart> {
                Ok(TrackedPart::new(cells, Rc::clone(&self.live_parts_cells)))
            }
            fn swap_part(&mut self, part: &mut TrackedPart) {
                std::mem::swap(&mut self.running.cells, &mut part.cells);
                std::mem::swap(&mut self.running.fed, &mut part.fed);
            }
            fn grow_part(&mut self, part: &mut TrackedPart, cells: usize) -> Result<()> {
                let cur = self.live_parts_cells.get();
                self.live_parts_cells
                    .set(cur.saturating_sub(part.cells).saturating_add(cells));
                part.cells = cells;
                Ok(())
            }
            fn part_cells(part: &TrackedPart) -> usize {
                part.cells
            }
            fn part_fed(part: &TrackedPart) -> usize {
                part.fed
            }
            fn part_bytes_at(&self, cells: usize) -> u64 {
                (cells as u64).saturating_mul(KV_PER_CELL)
            }
            fn free_device_bytes(&self) -> Option<u64> {
                let allocated_kv = (self.live_parts_cells.get() as u64).saturating_mul(KV_PER_CELL);
                let gross_evicted = self.controller.report().gross_evicted_bytes;
                let staging = self.live_staging_bytes();
                Some(
                    self.base_vram_free_at_zero_kv
                        .saturating_sub(allocated_kv)
                        .saturating_add(gross_evicted)
                        .saturating_sub(staging),
                )
            }
            fn eos_ids(&self) -> Arc<[u32]> {
                Arc::from([EOS])
            }
            fn sampler_vocab(&self) -> usize {
                VOCAB
            }
            fn embedding_rows(&self) -> usize {
                VOCAB
            }
        }

        let geom = MoeHeatGeometry::with_default_granule(
            LAYERS,
            EXPERTS,
            TOP_K,
            EXPERT_BYTES,
            KV_PER_CELL,
        );
        let mut heat = MoeHeatEpochTracker::new(
            geom,
            MoeHeatConfig {
                mode: MoeHeatMode::Gpu,
                staging_reserve_bytes: STAGING_RESERVE,
                ..MoeHeatConfig::default()
            },
        )
        .expect("heat");
        // Make experts 0..16 hot and 16..64 cold across all 8 layers.
        let mut dec = vec![0u32; LAYERS * EXPERTS];
        for l in 0..LAYERS {
            dec[l * EXPERTS..l * EXPERTS + 16].fill(100);
        }
        heat.ingest_epoch_deltas(&dec, &[0u32; LAYERS * EXPERTS]);

        // Use real production defaults: `staging_reserve_bytes = 64 MiB`, `restore_headroom_ratio = 1.5`!
        // Override `max_evicted_layers_pct = 100` for this synthetic 8-layer model (2 MiB/expert ->
        // 32 MiB/layer evictable; 25% = 2 layers = 64 MiB gross would just equal the staging reserve).
        let cfg = MoeEvictConfig {
            enabled: true,
            staging_reserve_bytes: STAGING_RESERVE,
            restore_headroom_ratio: 1.5,
            min_epochs_before_evict: 1,
            min_evict_dwell_epochs: 0,
            min_resident_dwell_epochs: 0,
            max_evict_pct: 25,
            max_evicted_layers_pct: 100,
            ..MoeEvictConfig::default()
        };
        let controller = MoeEvictController::new(geom, cfg).expect("controller");
        // Exact tight-VRAM budget: `floor + (POOL + INITIAL_CELLS) * KV_PER_CELL` (base pool +
        // the step's idle part, zero spare VRAM above base!).
        let base_vram_free = crate::family::mem::DEVICE
            .runtime_overhead_floor
            .saturating_add(((POOL + INITIAL_CELLS) as u64).saturating_mul(KV_PER_CELL));
        let host = RealControllerHost {
            running: FakePart {
                cells: POOL,
                fed: 0,
                graph_invalidations: 0,
            },
            controller,
            heat,
            live_parts_cells: Rc::new(std::cell::Cell::new(0)),
            base_vram_free_at_zero_kv: base_vram_free,
            trained_ceiling: POOL + 32_768,
        };
        let (mut engine, mut s1) =
            PooledSessions::new(host, DecodeSession::default(), 4, false).expect("engine");
        let base_total = engine.pool.total();

        // Trigger demand-driven eviction with real 64 MiB staging reserve.
        engine
            .reset_for_request(&mut s1, 50_000, Some(4), false)
            .expect("s1 fits base");
        let mut s2 = engine.new_session().expect("s2");
        engine
            .reset_for_request(&mut s2, 70_000, Some(4), false)
            .expect("s2 triggers real controller eviction");
        let rep_evicted = engine.step.controller.report();
        assert!(
            rep_evicted.evicted_experts > 0
                && rep_evicted.gross_evicted_bytes > STAGING_RESERVE
                && engine.pool.total() > base_total,
            "pressure above base pool must evict >64 MiB and expand CellPool (rep={rep_evicted:?})"
        );

        // Drop s2 so all extra cells are free -> once calm cooldown elapses, slack restoration
        // MUST reach 0 evicted experts and shrink CellPool back to `base_total` without stranding!
        drop(s2);
        engine.set_moe_restore_cooldown(Duration::ZERO);
        engine.reclaim();
        ExecutorOps::background_step(&mut engine);
        let rep_restored = engine.step.controller.report();
        assert_eq!(
            rep_restored.evicted_experts, 0,
            "all evicted experts must restore cleanly to Full (0 evicted) once burst ends; got {rep_restored:?}"
        );
        assert_eq!(
            engine.step.live_staging_bytes(),
            0,
            "cold staging VRAM must be released once all layers are Full"
        );
        assert_eq!(
            engine.pool.total(),
            base_total,
            "CellPool total must return exactly to base_total after full restoration"
        );
    }

    #[test]
    fn async_h2d_disk_restore_reports_disk_prefix_source_when_session_parking_is_armed() {
        let mut fake = Fake::new(false);
        fake.parking_armed = true;
        fake.anchoring_armed = true;
        fake.disk_tier = true;
        fake.telemetry = Some(Arc::new(SessionParkTelemetry::default()));
        fake.async_h2d_report = Some(crate::sched::job::PrefixReport {
            entries: 1,
            bytes: 109_427_200,
            hit: crate::sched::job::PrefixHit::Tip,
            uncached_shared: 0,
            tier: crate::sched::job::PrefixTier {
                source: crate::sched::job::PrefixSource::Disk,
                disk_bytes: 109_427_200,
                disk_ms: 156,
                ..crate::sched::job::PrefixTier::default()
            },
            ..crate::sched::job::PrefixReport::default()
        });

        let (mut engine, mut session) =
            PooledSessions::new(fake, DecodeSession::default(), 4, false).expect("engine");
        let prompt = [10u32, 11, 12, 13, 14];
        engine
            .reset_for_request(&mut session, prompt.len(), Some(4), true)
            .expect("reset");
        let covered = engine
            .begin_async_h2d_restore(&mut session, &prompt, Some(prompt.len() - 1))
            .expect("async h2d restore")
            .expect("disk restore starts async h2d");
        assert_eq!(covered, prompt.len() - 1);

        let report = engine
            .prefix_report()
            .expect("prefix report after async h2d disk restore");
        assert_eq!(report.tier.source, crate::sched::job::PrefixSource::Disk);
        assert_eq!(report.tier.disk_bytes, 109_427_200);
        assert_eq!(report.tier.disk_ms, 156);
        assert_eq!(report.hit, crate::sched::job::PrefixHit::Tip);
    }

    #[test]
    fn auto_parking_with_disk_tier_uses_ram_anchor_then_falls_back_to_disk_then_cold() {
        let mut fake = Fake::new(false);
        fake.parking_armed = true;
        fake.anchoring_armed = true;
        fake.disk_tier = true;
        let tel = Arc::new(SessionParkTelemetry::default());
        tel.set_policy(crate::family::session_park::SessionParkPolicy {
            mode: Some(SessionParkMode::Auto),
            ..Default::default()
        });
        fake.telemetry = Some(Arc::clone(&tel));
        let (mut engine, mut s1) =
            PooledSessions::new(fake, DecodeSession::default(), 2, false).expect("engine");
        assert!(engine.session_parking_armed());
        assert!(engine.semantic_anchors_armed());
        assert!(engine.has_disk_tier());

        // Turn 1: prefill 6 tokens, save BOTH durable prefix (NVMe) and RAM semantic anchor.
        let p1 = vec![10u32, 11, 12, 13, 14, 15];
        let save_key = &p1[..5];
        engine
            .reset_for_request(&mut s1, p1.len(), Some(4), true)
            .expect("reset s1");
        engine.prefill(&mut s1, &p1).expect("prefill s1");
        assert!(
            engine
                .save_prefix(&s1, save_key, SaveKind::Tip)
                .expect("durable save"),
            "Auto parking with disk tier must allow durable save_prefix"
        );
        assert!(
            engine
                .save_semantic_anchor(
                    &s1,
                    save_key,
                    AnchorKind::TurnPreThink,
                    &AtomicBool::new(false)
                )
                .expect("semantic anchor"),
            "Auto parking with disk tier must also keep semantic anchor saves operational"
        );
        assert_eq!(engine.step.disk_entries.len(), 1);
        assert_eq!(engine.step.anchors.len(), 1);

        // Turn 2 (RAM anchor hit): matching prompt restores from RAM anchor without hitting disk.
        let restored_before = engine.step.restored.len();
        let mut s2 = engine.new_session().expect("s2");
        let p2 = vec![10u32, 11, 12, 13, 14, 20];
        engine
            .reset_for_request(&mut s2, p2.len(), Some(4), true)
            .expect("reset s2");
        let hit_ram = engine
            .restore_prefix_under(&mut s2, &p2, save_key.len())
            .expect("ram hit");
        assert_eq!(
            hit_ram,
            save_key.len(),
            "RAM anchor hit must restore prefix"
        );
        assert_eq!(
            engine.step.restored.len(),
            restored_before,
            "RAM anchor hit must not fall through to disk restore"
        );

        // Turn 3 (cold restart: RAM anchors cleared, NVMe disk entry remains): falls back to disk!
        engine.step.anchors.clear();
        let mut s3 = engine.new_session().expect("s3");
        engine
            .reset_for_request(&mut s3, p2.len(), Some(4), true)
            .expect("reset s3");
        let hit_disk = engine
            .restore_prefix_under(&mut s3, &p2, save_key.len())
            .expect("disk fallback");
        assert_eq!(
            hit_disk,
            save_key.len(),
            "RAM anchor miss with disk tier must fall back to NVMe disk restore"
        );
        assert_eq!(
            engine.step.restored.len(),
            restored_before + 1,
            "disk fallback must invoke ExecutorOps::restore_prefix"
        );

        // Turn 4 (both RAM anchor miss and NVMe disk miss): falls back cleanly to cold prefill (0).
        let unmatched = vec![99u32, 98, 97, 96, 95, 94];
        engine
            .reset_for_request(&mut s3, unmatched.len(), Some(4), true)
            .expect("reset unmatched");
        let cold = engine
            .restore_prefix_under(&mut s3, &unmatched, 5)
            .expect("cold fallback");
        assert_eq!(
            cold, 0,
            "miss in both RAM and disk must fall back to cold prefill"
        );
    }

    #[test]
    fn deferred_save_prefix_activates_non_resident_session_instead_of_dropping() {
        let mut fake = Fake::new(false);
        fake.disk_tier = true;
        let (mut engine, mut a) =
            PooledSessions::new(fake, DecodeSession::default(), 2, false).expect("engine");
        let mut b = engine.new_session().expect("b");

        // Session B prefills to a save point (resident = B).
        let prompt_b = vec![1u32, 2, 3, 4];
        engine
            .reset_for_request(&mut b, prompt_b.len(), Some(4), true)
            .expect("reset b");
        engine.prefill(&mut b, &prompt_b).expect("prefill b");

        // Session A decodes on the same tick, swapping B out of `resident` (resident = A).
        let prompt_a = vec![5u32, 6, 7];
        engine
            .reset_for_request(&mut a, prompt_a.len(), Some(4), false)
            .expect("reset a");
        engine.prefill(&mut a, &prompt_a).expect("prefill a");
        let mut ga = generation(1);
        let _ = engine.decode(&mut a, &mut ga).expect("decode a");

        // Next tick flushes Session B's deferred save point: must activate B and persist!
        assert!(
            engine
                .save_prefix(&b, &prompt_b[..3], SaveKind::Tip)
                .expect("deferred save b"),
            "deferred save_prefix on non-resident session B must activate B and save"
        );
        assert_eq!(engine.step.disk_entries, vec![vec![1u32, 2, 3]]);
    }

    #[test]
    fn honeycomb_auto_with_disk_tier_composes_warm_ram_and_nvme_restore_sources() {
        use crate::family::executor::AsyncDiskPromoteStart;
        use crate::family::session_park::{ParkReason, SessionParkPolicy};
        use crate::sched::job::{PrefixHit, PrefixSource, PrefixTier};
        use std::sync::atomic::AtomicBool;

        struct AutoDiskHost {
            running: FakePart,
            has_disk: bool,
            ram_store_len: usize,
            disk_len: usize,
            sem_len: usize,
            disk_promote_calls: usize,
            legacy_restore_calls: usize,
            async_h2d_calls: usize,
            last_leg_report: PrefixReport,
            telemetry: Arc<SessionParkTelemetry>,
        }

        impl AutoDiskHost {
            fn new(has_disk: bool) -> Self {
                let telemetry = Arc::new(SessionParkTelemetry::default());
                telemetry.set_policy(SessionParkPolicy {
                    mode: Some(SessionParkMode::Auto),
                    low_watermark_pct: 70,
                    high_watermark_pct: 85,
                    idle_timeout_ms: 60_000,
                });
                Self {
                    running: FakePart {
                        cells: POOL,
                        fed: 0,
                        graph_invalidations: 0,
                    },
                    has_disk,
                    ram_store_len: 0,
                    disk_len: 0,
                    sem_len: 0,
                    disk_promote_calls: 0,
                    legacy_restore_calls: 0,
                    async_h2d_calls: 0,
                    last_leg_report: PrefixReport::default(),
                    telemetry,
                }
            }
        }

        impl TokenStepper for AutoDiskHost {
            const OPERATION: &'static str = "auto_disk_fake";
            fn feed(&mut self, _token: u32) -> Result<()> {
                self.running.fed += 1;
                Ok(())
            }
            fn logits(&mut self, token: u32) -> Result<Vec<f32>> {
                self.running.fed += 1;
                let mut row = vec![0.0; VOCAB];
                row[next_of(token) as usize] = 4.0;
                Ok(row)
            }
            fn fed(&self) -> usize {
                self.running.fed
            }
            fn reset(&mut self) -> Result<()> {
                self.running.fed = 0;
                Ok(())
            }
        }

        impl ExecutorOps for AutoDiskHost {
            type Session = DecodeSession;
            fn history<'s>(&self, st: &'s DecodeSession) -> &'s [u32] {
                st.history()
            }
            fn reset(&mut self, st: &mut DecodeSession) -> Result<()> {
                st.reset(self)
            }
            fn prefill(&mut self, st: &mut DecodeSession, toks: &[u32]) -> Result<()> {
                let cells = self.running.cells;
                st.prefill(self, toks, cells)
            }
            fn decode(
                &mut self,
                st: &mut DecodeSession,
                generation: &mut GenerationState,
            ) -> Result<DecodeBatch> {
                let eos = [EOS];
                let limits = Limits {
                    eos: &eos,
                    sampler_vocab: VOCAB,
                    context_limit: self.running.cells,
                };
                st.decode(self, generation, &limits)
            }
            fn boundary(&mut self, _st: &mut DecodeSession) {}
            fn has_disk_tier(&self) -> bool {
                self.has_disk
            }
            fn prefix_limits(&self) -> StoreLimits {
                StoreLimits {
                    roots: 2,
                    entries: 6,
                }
            }
            fn prefix_report(&self) -> Option<PrefixReport> {
                Some(self.last_leg_report)
            }
            fn start_async_disk_promote(
                &mut self,
                prompt: &[u32],
                tip: Option<usize>,
                _cancel: Arc<AtomicBool>,
            ) -> AsyncDiskPromoteStart {
                self.disk_promote_calls += 1;
                let limit = prompt
                    .len()
                    .saturating_sub(1)
                    .min(tip.unwrap_or(usize::MAX));
                let cand = self.disk_len.min(limit);
                if self.has_disk && cand > self.ram_store_len {
                    AsyncDiskPromoteStart::Started(1)
                } else {
                    AsyncDiskPromoteStart::NotNeeded
                }
            }
            fn restore_prefix(&mut self, st: &mut DecodeSession, prompt: &[u32]) -> Result<usize> {
                self.legacy_restore_calls += 1;
                let limit = prompt.len().saturating_sub(1);
                let ram = self.ram_store_len.min(limit);
                let disk = if self.has_disk {
                    self.disk_len.min(limit)
                } else {
                    0
                };
                if disk > ram {
                    self.running.fed = disk.saturating_sub(1);
                    st.apply_restored_prefix(&prompt[..disk]);
                    self.last_leg_report = PrefixReport {
                        entries: 1,
                        bytes: 4096,
                        hit: PrefixHit::Tip,
                        tier: PrefixTier {
                            source: PrefixSource::Disk,
                            disk_bytes: 4096,
                            disk_ms: 7,
                            disk_written_entries: 1,
                            disk_written_bytes: 4096,
                            ..Default::default()
                        },
                        ..Default::default()
                    };
                    Ok(disk)
                } else if ram > 0 {
                    self.running.fed = ram.saturating_sub(1);
                    st.apply_restored_prefix(&prompt[..ram]);
                    self.last_leg_report = PrefixReport {
                        entries: 1,
                        bytes: 4096,
                        hit: PrefixHit::Tip,
                        tier: PrefixTier {
                            source: PrefixSource::Pinned,
                            ..Default::default()
                        },
                        ..Default::default()
                    };
                    Ok(ram)
                } else {
                    self.last_leg_report = PrefixReport {
                        hit: PrefixHit::Miss,
                        tier: PrefixTier {
                            source: PrefixSource::None,
                            ..Default::default()
                        },
                        ..Default::default()
                    };
                    Ok(0)
                }
            }
        }

        impl PartHost for AutoDiskHost {
            type Part = FakePart;
            const LABEL: &'static str = "auto_disk_fake";
            fn check_sessions(&self) -> Result<()> {
                Ok(())
            }
            fn context_cells(&self) -> usize {
                self.running.cells
            }
            fn ceiling_cells(&self) -> usize {
                POOL
            }
            fn new_part(&mut self, cells: usize) -> Result<FakePart> {
                Ok(FakePart {
                    cells,
                    fed: 0,
                    graph_invalidations: 0,
                })
            }
            fn swap_part(&mut self, part: &mut FakePart) {
                std::mem::swap(&mut self.running, part);
            }
            fn grow_part(&mut self, part: &mut FakePart, cells: usize) -> Result<()> {
                part.cells = cells;
                Ok(())
            }
            fn part_cells(part: &FakePart) -> usize {
                part.cells
            }
            fn part_fed(part: &FakePart) -> usize {
                part.fed
            }
            fn part_bytes_at(&self, cells: usize) -> u64 {
                cells as u64
            }
            fn free_device_bytes(&self) -> Option<u64> {
                None
            }
            fn eos_ids(&self) -> Arc<[u32]> {
                Arc::from([EOS])
            }
            fn sampler_vocab(&self) -> usize {
                VOCAB
            }
            fn embedding_rows(&self) -> usize {
                VOCAB
            }
            fn session_parking_armed(&self) -> bool {
                true
            }
            fn semantic_anchors_armed(&self) -> bool {
                true
            }
            fn prefix_store_match_len(&self, prompt: &[u32]) -> usize {
                self.ram_store_len.min(prompt.len().saturating_sub(1))
            }
            fn disk_match_len(&self, prompt: &[u32]) -> usize {
                if self.has_disk {
                    self.disk_len.min(prompt.len().saturating_sub(1))
                } else {
                    0
                }
            }
            fn peek_semantic_anchor_len(&self, prompt: &[u32], limit: usize) -> usize {
                self.sem_len.min(limit).min(prompt.len().saturating_sub(1))
            }
            fn restore_semantic_anchor(
                &mut self,
                st: &mut DecodeSession,
                prompt: &[u32],
                limit: usize,
            ) -> Result<usize> {
                let n = self.sem_len.min(limit).min(prompt.len().saturating_sub(1));
                if n > 0 {
                    self.running.fed = n.saturating_sub(1);
                    st.apply_restored_prefix(&prompt[..n]);
                    self.telemetry
                        .set_last_restore(PrefixHit::Tip, PrefixSource::Pinned, 0, 0);
                } else {
                    self.telemetry
                        .set_last_restore(PrefixHit::Miss, PrefixSource::None, 0, 0);
                }
                Ok(n)
            }
            fn session_park_telemetry(&self) -> Option<&Arc<SessionParkTelemetry>> {
                Some(&self.telemetry)
            }
            fn begin_part_h2d_restore(
                &mut self,
                part: &mut FakePart,
                st: &mut DecodeSession,
                prompt: &[u32],
                _part_id: u64,
            ) -> Result<Option<usize>> {
                self.async_h2d_calls += 1;
                let limit = prompt.len().saturating_sub(1);
                let ram = self.ram_store_len.min(limit);
                if ram == 0 {
                    return Ok(None);
                }
                part.fed = ram.saturating_sub(1);
                st.apply_restored_prefix(&prompt[..ram]);
                self.last_leg_report = PrefixReport {
                    entries: 1,
                    bytes: 4096,
                    hit: PrefixHit::Tip,
                    tier: PrefixTier {
                        source: PrefixSource::Disk,
                        disk_bytes: 4096,
                        disk_ms: 5,
                        disk_written_entries: 1,
                        disk_written_bytes: 4096,
                        ..Default::default()
                    },
                    ..Default::default()
                };
                Ok(Some(ram))
            }
        }

        let prompt: Vec<u32> = (1..=32).collect();
        let cancel = Arc::new(AtomicBool::new(false));

        // 1. Empty RAM store + NVMe checkpoint exists -> sync fallback promotes & reports Disk.
        let mut host = AutoDiskHost::new(true);
        host.disk_len = 24;
        let (mut engine, mut s1) =
            PooledSessions::new(host, DecodeSession::default(), 4, false).expect("engine");
        assert!(engine.has_disk_tier());
        engine
            .reset_for_request(&mut s1, prompt.len(), Some(4), true)
            .expect("reset");
        let n = engine
            .restore_prefix_under(&mut s1, &prompt, 24)
            .expect("sync disk restore");
        assert_eq!(n, 24);
        assert_eq!(engine.step.legacy_restore_calls, 1);
        let rep = engine.prefix_report().expect("report");
        assert_eq!(rep.tier.source, PrefixSource::Disk);
        assert_eq!(rep.tier.disk_bytes, 4096);

        // 2. Empty RAM + async NVMe promote + async H2D restore -> must reset last_restore_semantic
        //    so prefix_report() immediately attributes the restore to PrefixSource::Disk!
        let mut host = AutoDiskHost::new(true);
        host.disk_len = 24;
        let (mut engine, mut s1) =
            PooledSessions::new(host, DecodeSession::default(), 4, false).expect("engine");
        let start = engine.start_async_disk_promote(&prompt, Some(24), Arc::clone(&cancel));
        assert_eq!(start, AsyncDiskPromoteStart::Started(1));
        assert_eq!(engine.step.disk_promote_calls, 1);
        // Simulate completed background NVMe promotion into host PrefixStore:
        engine.step.ram_store_len = 24;
        engine
            .reset_for_request(&mut s1, prompt.len(), Some(4), true)
            .expect("reset");
        let async_n = engine
            .begin_async_h2d_restore(&mut s1, &prompt, Some(24))
            .expect("begin async h2d");
        assert_eq!(async_n, Some(24));
        assert_eq!(engine.step.async_h2d_calls, 1);
        let rep = engine.prefix_report().expect("report after async h2d");
        assert_eq!(
            rep.tier.source,
            PrefixSource::Disk,
            "async H2D restore of promoted disk entry must report PrefixSource::Disk"
        );
        assert_eq!(rep.tier.disk_bytes, 4096);

        // 3. RAM semantic anchor hit (>= disk_len) -> NO unnecessary NVMe reads!
        let mut host = AutoDiskHost::new(true);
        host.disk_len = 24;
        host.sem_len = 24;
        let (mut engine, mut s1) =
            PooledSessions::new(host, DecodeSession::default(), 4, false).expect("engine");
        assert_eq!(
            engine.start_async_disk_promote(&prompt, Some(24), Arc::clone(&cancel)),
            AsyncDiskPromoteStart::NotNeeded,
            "RAM semantic hit must bypass async NVMe promote"
        );
        assert_eq!(engine.step.disk_promote_calls, 0);
        engine
            .reset_for_request(&mut s1, prompt.len(), Some(4), true)
            .expect("reset");
        let n = engine
            .restore_prefix_under(&mut s1, &prompt, 24)
            .expect("sem restore");
        assert_eq!(n, 24);
        assert_eq!(
            engine.step.legacy_restore_calls, 0,
            "must not touch disk tier on RAM hit"
        );
        let rep = engine.prefix_report().expect("report");
        assert_eq!(rep.tier.source, PrefixSource::Pinned);
        assert_eq!(rep.tier.disk_bytes, 0);

        // 4. Warm VRAM idle hit (>= disk_len) -> restores from Device with ZERO NVMe reads!
        let mut host = AutoDiskHost::new(true);
        host.disk_len = 24;
        let (mut engine, mut s1) =
            PooledSessions::new(host, DecodeSession::default(), 4, false).expect("engine");
        engine
            .reset_for_request(&mut s1, prompt.len(), Some(4), false)
            .expect("reset");
        engine.prefill(&mut s1, &prompt[..24]).expect("prefill");
        engine
            .park_idle_session(&mut s1, ParkReason::IdleTurnEnd, &cancel)
            .expect("park warm idle");
        assert_eq!(
            engine.start_async_disk_promote(&prompt, Some(24), Arc::clone(&cancel)),
            AsyncDiskPromoteStart::NotNeeded,
            "warm VRAM idle hit must bypass async NVMe promote"
        );
        assert_eq!(engine.step.disk_promote_calls, 0);
        engine
            .reset_for_request(&mut s1, prompt.len(), Some(4), true)
            .expect("reset 2");
        let n = engine
            .restore_prefix_under(&mut s1, &prompt, 24)
            .expect("warm restore");
        assert_eq!(n, 24);
        assert_eq!(engine.step.legacy_restore_calls, 0);
        let rep = engine.prefix_report().expect("report");
        assert_eq!(rep.tier.source, PrefixSource::Device);
        assert_eq!(rep.tier.disk_bytes, 0);

        // 5. Shorter RAM semantic anchor + longer NVMe checkpoint -> promotes & restores NVMe!
        let mut host = AutoDiskHost::new(true);
        host.sem_len = 8;
        host.disk_len = 24;
        let (mut engine, mut s1) =
            PooledSessions::new(host, DecodeSession::default(), 4, false).expect("engine");
        assert_eq!(
            engine.start_async_disk_promote(&prompt, Some(24), Arc::clone(&cancel)),
            AsyncDiskPromoteStart::Started(1),
            "longer NVMe checkpoint must not be shadowed by shorter RAM anchor"
        );
        engine
            .reset_for_request(&mut s1, prompt.len(), Some(4), true)
            .expect("reset");
        let n = engine
            .restore_prefix_under(&mut s1, &prompt, 24)
            .expect("longer disk restore");
        assert_eq!(n, 24);
        assert_eq!(engine.step.legacy_restore_calls, 1);
        assert_eq!(
            engine.prefix_report().expect("report").tier.source,
            PrefixSource::Disk
        );

        // 6. Cold miss (empty RAM + empty NVMe) with Auto + disk enabled -> Ok(0), PrefixSource::None.
        let host = AutoDiskHost::new(true);
        let (mut engine, mut s1) =
            PooledSessions::new(host, DecodeSession::default(), 4, false).expect("engine");
        engine
            .reset_for_request(&mut s1, prompt.len(), Some(4), true)
            .expect("reset");
        let n = engine
            .restore_prefix_under(&mut s1, &prompt, 24)
            .expect("cold miss");
        assert_eq!(n, 0);
        assert_eq!(
            engine.prefix_report().expect("report").tier.source,
            PrefixSource::None
        );

        // 7. Auto parking + disk disabled -> unchanged memory-only parking (no legacy restore).
        let mut host = AutoDiskHost::new(false);
        host.disk_len = 24; // ignored because has_disk == false
        let (mut engine, mut s1) =
            PooledSessions::new(host, DecodeSession::default(), 4, false).expect("engine");
        assert!(!engine.has_disk_tier());
        engine
            .reset_for_request(&mut s1, prompt.len(), Some(4), true)
            .expect("reset");
        let n = engine
            .restore_prefix_under(&mut s1, &prompt, 24)
            .expect("mem-only miss");
        assert_eq!(n, 0);
        assert_eq!(
            engine.step.legacy_restore_calls, 0,
            "memory-only parking must not fall through to legacy restore when disk is disabled"
        );
    }

    #[test]
    fn r4_graph_invalidation_precedes_every_part_drop_and_post_decode_restores_without_r5() {
        use crate::family::session_park::SessionParkPolicy;
        use std::collections::HashMap;

        #[derive(Clone, Debug, PartialEq, Eq)]
        enum LifecycleEvent {
            Sync,
            InvalidateGraphs(usize),
            DropPart(usize),
        }

        struct SharedLog {
            events: Vec<LifecycleEvent>,
            synced_since_step: bool,
            next_id: usize,
        }

        struct GraphCheckedPart {
            id: usize,
            cells: usize,
            fed: usize,
            graphs_invalidated: bool,
            log: Rc<RefCell<SharedLog>>,
        }

        impl Drop for GraphCheckedPart {
            fn drop(&mut self) {
                let mut log = self.log.borrow_mut();
                assert!(
                    self.graphs_invalidated,
                    "Part {} dropped without prior invalidate_part_graphs! events={:?}",
                    self.id, log.events
                );
                assert!(
                    log.synced_since_step,
                    "Part {} dropped without prior sync_for_reclaim! events={:?}",
                    self.id, log.events
                );
                log.events.push(LifecycleEvent::DropPart(self.id));
            }
        }

        struct R4FakeHost {
            running: GraphCheckedPart,
            ceiling: usize,
            log: Rc<RefCell<SharedLog>>,
            tel: Arc<SessionParkTelemetry>,
            saved_post_decode: HashMap<Vec<u32>, usize>,
        }

        impl Drop for R4FakeHost {
            fn drop(&mut self) {
                let _ = self.sync_for_reclaim();
                Self::invalidate_part_graphs(&mut self.running);
            }
        }

        impl TokenStepper for R4FakeHost {
            const OPERATION: &'static str = "r4_fake";
            fn feed(&mut self, _token: u32) -> Result<()> {
                self.log.borrow_mut().synced_since_step = false;
                self.running.graphs_invalidated = false;
                self.running.fed += 1;
                Ok(())
            }
            fn logits(&mut self, token: u32) -> Result<Vec<f32>> {
                self.log.borrow_mut().synced_since_step = false;
                self.running.graphs_invalidated = false;
                self.running.fed += 1;
                let mut row = vec![0.0; VOCAB];
                row[next_of(token) as usize] = 4.0;
                Ok(row)
            }
            fn fed(&self) -> usize {
                self.running.fed
            }
            fn reset(&mut self) -> Result<()> {
                self.running.fed = 0;
                Ok(())
            }
        }

        impl ExecutorOps for R4FakeHost {
            type Session = DecodeSession;
            fn history<'s>(&self, st: &'s DecodeSession) -> &'s [u32] {
                st.history()
            }
            fn reset(&mut self, st: &mut DecodeSession) -> Result<()> {
                st.reset(self)
            }
            fn prefill(&mut self, st: &mut DecodeSession, toks: &[u32]) -> Result<()> {
                let cells = self.running.cells;
                st.prefill(self, toks, cells)
            }
            fn decode(
                &mut self,
                st: &mut DecodeSession,
                generation: &mut GenerationState,
            ) -> Result<DecodeBatch> {
                let limits = Limits {
                    eos: &[EOS],
                    sampler_vocab: VOCAB,
                    context_limit: self.running.cells,
                };
                st.decode(self, generation, &limits)
            }
            fn boundary(&mut self, _st: &mut DecodeSession) {}
            fn save_prefix(
                &mut self,
                _st: &DecodeSession,
                _key: &[u32],
                _kind: SaveKind,
            ) -> Result<bool> {
                Ok(false)
            }
            fn restore_prefix(
                &mut self,
                _st: &mut DecodeSession,
                _prompt: &[u32],
            ) -> Result<usize> {
                Ok(0)
            }
        }

        impl PartHost for R4FakeHost {
            type Part = GraphCheckedPart;
            const LABEL: &'static str = "r4_fake";
            fn check_sessions(&self) -> Result<()> {
                Ok(())
            }
            fn context_cells(&self) -> usize {
                self.running.cells
            }
            fn ceiling_cells(&self) -> usize {
                self.ceiling
            }
            fn invalidate_part_graphs(part: &mut Self::Part) {
                part.graphs_invalidated = true;
                part.log
                    .borrow_mut()
                    .events
                    .push(LifecycleEvent::InvalidateGraphs(part.id));
            }
            fn new_part(&mut self, cells: usize) -> Result<Self::Part> {
                let id = {
                    let mut log = self.log.borrow_mut();
                    let id = log.next_id;
                    log.next_id += 1;
                    id
                };
                Ok(GraphCheckedPart {
                    id,
                    cells,
                    fed: 0,
                    graphs_invalidated: true,
                    log: Rc::clone(&self.log),
                })
            }
            fn swap_part(&mut self, part: &mut Self::Part) {
                std::mem::swap(&mut self.running, part);
            }
            fn grow_part(&mut self, part: &mut Self::Part, cells: usize) -> Result<()> {
                Self::invalidate_part_graphs(part);
                part.cells = cells;
                Ok(())
            }
            fn part_cells(part: &Self::Part) -> usize {
                part.cells
            }
            fn part_fed(part: &Self::Part) -> usize {
                part.fed
            }
            fn part_bytes_at(&self, cells: usize) -> u64 {
                50_503_680 + (cells as u64) * 8_064
            }
            fn free_device_bytes(&self) -> Option<u64> {
                None
            }
            fn sync_for_reclaim(&mut self) -> Result<()> {
                let mut log = self.log.borrow_mut();
                log.synced_since_step = true;
                log.events.push(LifecycleEvent::Sync);
                Ok(())
            }
            fn eos_ids(&self) -> Arc<[u32]> {
                Arc::from([EOS])
            }
            fn sampler_vocab(&self) -> usize {
                VOCAB
            }
            fn embedding_rows(&self) -> usize {
                VOCAB
            }
            fn session_parking_armed(&self) -> bool {
                true
            }
            fn semantic_anchors_armed(&self) -> bool {
                false
            }
            fn session_park_telemetry(&self) -> Option<&Arc<SessionParkTelemetry>> {
                Some(&self.tel)
            }
            fn save_semantic_anchor(
                &mut self,
                _st: &DecodeSession,
                key: &[u32],
                kind: AnchorKind,
                _cancel: &AtomicBool,
            ) -> Result<bool> {
                assert_eq!(
                    kind,
                    AnchorKind::PostDecode,
                    "R4 must never arm non-PostDecode anchors when semantic_anchors_armed == false"
                );
                let _ = self.tel.take_save_hint();
                self.saved_post_decode
                    .insert(key.to_vec(), self.running.fed);
                Ok(true)
            }
            fn peek_semantic_anchor_len(&self, prompt: &[u32], limit: usize) -> usize {
                self.saved_post_decode
                    .keys()
                    .filter(|k| k.len() <= limit && prompt.starts_with(k))
                    .map(Vec::len)
                    .max()
                    .unwrap_or(0)
            }
            fn restore_semantic_anchor(
                &mut self,
                st: &mut DecodeSession,
                prompt: &[u32],
                limit: usize,
            ) -> Result<usize> {
                let _ = self.tel.take_restore_skip_blocks();
                let best = self
                    .saved_post_decode
                    .iter()
                    .filter(|(k, _)| k.len() <= limit && prompt.starts_with(k))
                    .max_by_key(|(k, _)| k.len())
                    .map(|(k, &fed)| (k.clone(), fed));
                let Some((key, fed)) = best else {
                    return Ok(0);
                };
                self.running.fed = fed;
                st.apply_restored_prefix(&key);
                Ok(key.len())
            }
        }

        let log = Rc::new(RefCell::new(SharedLog {
            events: Vec::new(),
            synced_since_step: true,
            next_id: 1,
        }));
        let tel = Arc::new(SessionParkTelemetry::default());
        tel.set_policy(SessionParkPolicy {
            mode: Some(SessionParkMode::Auto),
            low_watermark_pct: 70,
            high_watermark_pct: 85,
            idle_timeout_ms: 60_000,
        });
        let ceiling = 5 * INITIAL_CELLS; // 5120 cells
        let host = R4FakeHost {
            running: GraphCheckedPart {
                id: 0,
                cells: ceiling,
                fed: 0,
                graphs_invalidated: true,
                log: Rc::clone(&log),
            },
            ceiling,
            log: Rc::clone(&log),
            tel: Arc::clone(&tel),
            saved_post_decode: HashMap::new(),
        };

        {
            let (mut engine, mut s_a) =
                PooledSessions::new(host, DecodeSession::default(), 4, false).expect("engine");
            let cancel = AtomicBool::new(false);

            // Session A (2048 cells) + Session B (2048 cells) -> 4096 / 5120 = 80% (stay warm!).
            let prompt_a: Vec<u32> = (0..1400).map(|i| (i % 7) as u32).collect();
            engine
                .reset_for_request(&mut s_a, prompt_a.len(), Some(4), false)
                .unwrap();
            ExecutorOps::prefill(&mut engine, &mut s_a, &prompt_a).unwrap();
            let mut ga = generation(1);
            let ba = ExecutorOps::decode(&mut engine, &mut s_a, &mut ga).unwrap();
            assert_eq!(ba.tokens.len(), 1);
            let hist_a = ExecutorOps::history(&engine, &s_a).to_vec();
            engine
                .park_idle_session(&mut s_a, ParkReason::IdleTurnEnd, &cancel)
                .unwrap();

            let mut s_b = engine.new_session().unwrap();
            let prompt_b: Vec<u32> = (0..1500).map(|i| ((i + 3) % 7) as u32).collect();
            engine
                .reset_for_request(&mut s_b, prompt_b.len(), Some(4), false)
                .unwrap();
            ExecutorOps::prefill(&mut engine, &mut s_b, &prompt_b).unwrap();
            let mut gb = generation(1);
            let bb = ExecutorOps::decode(&mut engine, &mut s_b, &mut gb).unwrap();
            assert_eq!(bb.tokens.len(), 1);
            engine
                .park_idle_session(&mut s_b, ParkReason::IdleTurnEnd, &cancel)
                .unwrap();
            assert_eq!(engine.warm_idle_len(), 2);

            // Cancelled Session D (1024 cells) -> exercises reclaim_slot_resources graph invalidation.
            let mut s_d = engine.new_session().unwrap();
            engine
                .reset_for_request(&mut s_d, 64, Some(4), false)
                .unwrap();
            ExecutorOps::prefill(&mut engine, &mut s_d, &[1, 2, 3, 4]).unwrap();
            engine
                .park_idle_session(&mut s_d, ParkReason::Cancelled, &AtomicBool::new(true))
                .unwrap();

            // Orphaned active Session E -> exercises force_deactivate graph invalidation on drop.
            {
                let mut s_e = engine.new_session().unwrap();
                engine
                    .reset_for_request(&mut s_e, 64, Some(4), false)
                    .unwrap();
                ExecutorOps::prefill(&mut engine, &mut s_e, &[2, 3, 4, 5]).unwrap();
            }

            // Session C (3072 cells) exceeds remaining free cells -> forces physical eviction
            // of warm_idle (`evict_one_warm_idle`), saving PostDecode and invalidating graphs!
            let mut s_c = engine.new_session().unwrap();
            let prompt_c: Vec<u32> = (0..2500).map(|i| ((i + 5) % 7) as u32).collect();
            engine
                .reset_for_request(&mut s_c, prompt_c.len(), Some(4), false)
                .unwrap();
            assert_eq!(engine.warm_idle_len(), 0);
            ExecutorOps::prefill(&mut engine, &mut s_c, &prompt_c).unwrap();
            engine
                .park_idle_session(&mut s_c, ParkReason::IdleTurnEnd, &cancel)
                .unwrap();

            // Resume evicted Session A on Turn 2: restores exact PostDecode history with R5 off!
            let mut turn2_a = hist_a.clone();
            turn2_a.extend([1, 2, 3, 4, 5, 6]);
            engine
                .reset_for_request(&mut s_a, turn2_a.len(), Some(4), true)
                .unwrap();
            let restored =
                ExecutorOps::restore_prefix_under(&mut engine, &mut s_a, &turn2_a, hist_a.len())
                    .unwrap();
            assert_eq!(restored, hist_a.len());
            ExecutorOps::prefill(&mut engine, &mut s_a, &turn2_a[restored..]).unwrap();
            engine
                .park_idle_session(&mut s_a, ParkReason::Cancelled, &AtomicBool::new(true))
                .unwrap();
            engine
                .park_idle_session(&mut s_c, ParkReason::Cancelled, &AtomicBool::new(true))
                .unwrap();

            // Unbounded `restore_prefix` (`has_prefix_boundary == false`) adopting a smaller
            // 1024-cell `warm_idle` entry for a 2200-token prompt must preserve the 3072-cell target!
            let small_prompt: Vec<u32> = (0..128).map(|i| (i % 7) as u32).collect();
            engine
                .reset_for_request(&mut s_b, small_prompt.len(), Some(4), false)
                .unwrap();
            ExecutorOps::prefill(&mut engine, &mut s_b, &small_prompt).unwrap();
            let mut gs = generation(1);
            let _ = ExecutorOps::decode(&mut engine, &mut s_b, &mut gs).unwrap();
            let small_hist = ExecutorOps::history(&engine, &s_b).to_vec();
            engine
                .park_idle_session(&mut s_b, ParkReason::IdleTurnEnd, &cancel)
                .unwrap();
            assert_eq!(engine.warm_idle_len(), 1);

            let mut long_unbounded = small_hist.clone();
            long_unbounded.extend((0..2100).map(|i| ((i + 1) % 7) as u32));
            engine
                .reset_for_request(&mut s_a, long_unbounded.len(), Some(4), false)
                .unwrap();
            let ub_restored =
                ExecutorOps::restore_prefix(&mut engine, &mut s_a, &long_unbounded).unwrap();
            assert_eq!(ub_restored, small_hist.len());
            assert!(
                engine.held_cells(&s_a) >= 3 * INITIAL_CELLS,
                "unbounded warm_idle adoption must grow adopted 1024-cell part to request target; got {}",
                engine.held_cells(&s_a)
            );
            ExecutorOps::prefill(&mut engine, &mut s_a, &long_unbounded[ub_restored..]).unwrap();
        }

        // Verify every DropPart(id) in the event log was preceded by InvalidateGraphs(id) and Sync!
        let events = &log.borrow().events;
        let drops: Vec<usize> = events
            .iter()
            .filter_map(|e| match *e {
                LifecycleEvent::DropPart(id) => Some(id),
                _ => None,
            })
            .collect();
        assert!(
            drops.len() >= 6,
            "expected >= 6 Part drops across init, resize, cancel, orphan, evict, and shutdown; got {events:?}"
        );
        for (idx, ev) in events.iter().enumerate() {
            if let LifecycleEvent::DropPart(id) = *ev {
                assert!(
                    events[..idx].contains(&LifecycleEvent::InvalidateGraphs(id)),
                    "DropPart({id}) lacked prior InvalidateGraphs({id}): {events:?}"
                );
            }
        }
    }

    #[test]
    fn allow_single_with_one_session_reuses_full_planes_but_preserves_on_demand_growth() {
        // 1. Full-context host (`context_cells == ceiling_cells`) stepped down to 1 session with
        //    `allow_single = true` enters `single = true` and allocates zero extra/idle parts.
        let (full_engine, _s1) =
            PooledSessions::new(Fake::new(false), DecodeSession::default(), 1, true)
                .expect("full-context single fallback");
        assert!(full_engine.single);
        assert_eq!(full_engine.step.new_parts, 0);
        assert_eq!(full_engine.max_seqs, 1);

        // 2. On-demand host (`context_cells < ceiling_cells`, e.g. QwenResidentStep on-demand or
        //    Raon1Device) stays `!single` even at `max_seqs = 1, allow_single = true` so a prompt
        //    larger than `INITIAL_CELLS` grows its physical planes past `INITIAL_CELLS`.
        let mut on_demand = Fake::new(false);
        on_demand.running.cells = INITIAL_CELLS;
        on_demand.ceiling_override = Some(8 * INITIAL_CELLS);
        let (mut od_engine, mut s2) =
            PooledSessions::new(on_demand, DecodeSession::default(), 1, true)
                .expect("on-demand single session");
        assert!(!od_engine.single);
        assert!(od_engine.step.new_parts > 0);
        let long_prompt: Vec<u32> = (0..(3 * INITIAL_CELLS) as u32).map(|i| i % 32).collect();
        od_engine
            .reset_for_request(&mut s2, long_prompt.len(), None, false)
            .expect("admit long prompt");
        od_engine.prefill(&mut s2, &long_prompt).expect("prefill");
        assert!(
            od_engine.step.context_cells() >= 3 * INITIAL_CELLS,
            "on-demand host must grow physical planes past INITIAL_CELLS; got {}",
            od_engine.step.context_cells()
        );
    }

    #[test]
    fn shadow_mode_kv_expert_arbitrage_observes_without_altering_eviction() {
        let cancel = AtomicBool::new(false);
        let run_scenario = |evict_max_cells: usize| {
            let tel = Arc::new(SessionParkTelemetry::default());
            tel.set_policy(crate::family::session_park::SessionParkPolicy {
                mode: Some(SessionParkMode::Auto),
                low_watermark_pct: 70,
                high_watermark_pct: 85,
                idle_timeout_ms: 60_000,
            });
            let mut host = Fake::new(false);
            host.running.cells = INITIAL_CELLS;
            host.ceiling_override = Some(3 * INITIAL_CELLS);
            host.parking_armed = true;
            host.anchoring_armed = true;
            host.telemetry = Some(Arc::clone(&tel));
            host.evict_max_cells = evict_max_cells;
            host.evict_trained_ceiling = Some(4 * INITIAL_CELLS);
            let (mut engine, mut s1) =
                PooledSessions::new(host, DecodeSession::default(), 2, false).unwrap();
            let mut s2 = engine.new_session().unwrap();
            engine
                .reset_for_request(&mut s1, 260 + 16, Some(4), true)
                .unwrap();
            let prompt: Vec<u32> = (0..260).map(|i| (i % 7) + 1).collect();
            engine.prefill(&mut s1, &prompt).unwrap();
            let mut g = generation(1);
            let _ = engine.decode(&mut s1, &mut g).unwrap();
            engine
                .park_idle_session(&mut s1, ParkReason::IdleTurnEnd, &cancel)
                .unwrap();
            assert_eq!(engine.warm_idle_len(), 1);

            // Request needing 3 * INITIAL_CELLS triggers warm-idle pressure eviction on prefill.
            let p2: Vec<u32> = (0..(3 * INITIAL_CELLS - 16) as u32)
                .map(|i| (i % 13) + 10)
                .collect();
            engine
                .reset_for_request(&mut s2, p2.len(), Some(8), true)
                .unwrap();
            engine.prefill(&mut s2, &p2).unwrap();
            (
                engine.warm_idle_len(),
                tel.snapshot(),
                engine.step.evicted_cells,
            )
        };

        let (warm_no_moe, snap_no_moe, evicted_no_moe) = run_scenario(0);
        let (warm_with_moe, snap_with_moe, evicted_with_moe) = run_scenario(2 * INITIAL_CELLS);

        // Identical live eviction outcome (shadow mode must not alter live decisions).
        assert_eq!(warm_no_moe, 0);
        assert_eq!(warm_with_moe, 0);
        assert_eq!(evicted_no_moe, 0);
        assert_eq!(evicted_with_moe, 0);
        assert_eq!(
            snap_no_moe.park_memory_pressure,
            snap_with_moe.park_memory_pressure
        );

        // Shadow counters stay zero when MoE eviction is absent, and fire when available.
        assert_eq!(
            snap_no_moe.arbitrage_shadow_park_kv
                + snap_no_moe.arbitrage_shadow_evict_expert
                + snap_no_moe.arbitrage_shadow_tie,
            0
        );
        assert!(
            snap_with_moe.arbitrage_shadow_park_kv
                + snap_with_moe.arbitrage_shadow_evict_expert
                + snap_with_moe.arbitrage_shadow_tie
                >= 1,
            "expected shadow arbitrage observation when MoE reclaimable > 0: {snap_with_moe:?}"
        );
    }

    fn fake_with_progressive_kv(logical_max_tokens: usize, phase_enabled: bool) -> Fake {
        use crate::family::mem::phase_residency::{
            DEFAULT_DECODE_CACHE_FRACTION, PhaseResidencyConfig, ResidencyGeometry,
        };
        use crate::family::step::progressive_kv::{PhaseResidencySpec, StepProgressiveKvEnv};

        let mut visits = vec![1usize; 24];
        for v in visits.iter_mut().take(18).skip(6) {
            *v = 3;
        }
        let geom = ResidencyGeometry::new(
            vec![256 * 1024 * 1024; 24],
            visits,
            128,
            3_000 * 1024 * 1024,
        )
        .expect("geometry");
        let env = StepProgressiveKvEnv {
            override_enabled: Some(true),
            phase_override_enabled: Some(phase_enabled),
            initial_physical_tokens: 16_384,
            block_tokens: 128,
            growth_headroom_tokens: 512,
            growth_step_tokens: None,
            cache_fraction: DEFAULT_DECODE_CACHE_FRACTION,
            phase_residency: PhaseResidencyConfig {
                enabled: phase_enabled,
                ..PhaseResidencyConfig::default()
            },
        };
        let cfg = env
            .build_kv_config(
                logical_max_tokens,
                64 * 1024 * 1024,
                10_880,
                5_120 * 1024 * 1024,
            )
            .expect("kv config");
        let coord = StepProgressiveKvCoordinator::new(
            cfg,
            geom,
            env.cache_fraction,
            Some(PhaseResidencySpec {
                config: env.resolved_phase_config(false),
                ..PhaseResidencySpec::default()
            }),
        )
        .expect("coordinator");
        let mut fake = Fake::new(false);
        fake.running.cells = 16_384;
        fake.progressive_kv = Some(coord);
        fake
    }

    #[test]
    fn pooled_sessions_progressive_kv_contracts_experts_before_cell_commit_and_rolls_back_on_cancel()
     {
        use crate::family::mem::phase_residency::ResidencyMode;

        let fake = fake_with_progressive_kv(131_072, true);
        let (mut engine, mut s1) =
            PooledSessions::new(fake, DecodeSession::default(), 4, false).expect("engine");
        // Starts at 16K physical pool under a 128K logical ceiling!
        assert_eq!(engine.pool.total(), 16_384);
        assert_eq!(engine.ceiling, 16_384);
        assert_eq!(engine.max_pool_ceiling, 131_072);
        ExecutorOps::check_prompt(&engine, 100_000).expect("logical ceiling admits 100K check");

        // 1. Session 1 admits a 10,000-token repo ingest turn (no completion cap -> 11,024 cells):
        //    fits inside initial 16K rung; phase controller transitions to PrefillWholeLayer!
        engine
            .reset_for_request(&mut s1, 10_000, Some(256), false)
            .expect("s1 admitted on 16K rung");
        assert_eq!(engine.pool.total(), 16_384);
        assert!(engine.step.growth_log.is_empty());
        assert_eq!(
            engine.step.phase_log.last().copied(),
            Some(ResidencyMode::PrefillWholeLayer)
        );
        let prompt_10k: Vec<u32> = (0..10_000u32).map(|i| i % 8).collect();
        engine.prefill(&mut s1, &prompt_10k).expect("s1 prefill");
        let snap1 = engine.progressive_kv_snapshot().unwrap();
        assert_eq!(snap1.populated_tokens, 10_000);
        assert!(snap1.committed_turn_credits > 0);
        assert_eq!(snap1.outstanding_credits, engine.session_lease_cells(&s1));

        // 2. Concurrent Session 2 admits an 8,000-token turn -> 11,264 + 8,192 = 19,456 > 16,384!
        //    Expert contraction (`apply_progressive_kv_growth`) MUST execute BEFORE `s2`'s resized
        //    part (`new_part`) is allocated!
        let mut s2 = engine.new_session().expect("s2 admitted");
        let parts_before_s2_req = engine.step.new_parts;
        engine
            .reset_for_request(&mut s2, 8_000, Some(128), false)
            .expect("s2 triggers 16K -> 32K progressive rung");
        assert_eq!(engine.pool.total(), 32_768);
        assert_eq!(engine.ceiling, 32_768);
        assert_eq!(engine.step.growth_log.len(), 1);
        let (new_rung, new_expert_budget, parts_at_contraction) = engine.step.growth_log[0];
        assert_eq!(new_rung, 32_768);
        assert_eq!(
            parts_at_contraction, parts_before_s2_req,
            "expert cache contraction must fire BEFORE allocating s2's expanded KV planes"
        );
        let snap2 = engine.progressive_kv_snapshot().unwrap();
        assert_eq!(
            snap2.current_kv_bytes + new_expert_budget,
            snap2.total_arbitrable_bytes
        );

        // 3. Cancel Session 2 mid-turn -> reservation credit rolls back immediately to s1 alone!
        let cancel = AtomicBool::new(true);
        engine
            .park_idle_session(&mut s2, ParkReason::Cancelled, &cancel)
            .expect("cancel s2");
        let snap_after_cancel = engine.progressive_kv_snapshot().unwrap();
        assert_eq!(
            snap_after_cancel.outstanding_credits, snap1.outstanding_credits,
            "cancelled turn must release all committed credits cleanly"
        );

        // 4. Turn boundary on s1 releases unused turn credit, leaving exact populated_tokens;
        //    subsequent long decode phase transitions back to DecodeAdaptiveCache!
        ExecutorOps::boundary(&mut engine, &mut s1);
        let snap_boundary = engine.progressive_kv_snapshot().unwrap();
        assert_eq!(snap_boundary.committed_turn_credits, 0);
        assert_eq!(snap_boundary.populated_tokens, 10_000);
        let preview = engine
            .evaluate_phase_turn(WorkloadTurn {
                fresh_prefill_tokens: 0,
                decode_tokens: 2_048,
                cold_storage: false,
            })
            .expect("phase preview");
        assert!(preview.switched);
        let dec_back = engine
            .step_phase_turn(WorkloadTurn {
                fresh_prefill_tokens: 0,
                decode_tokens: 2_048,
                cold_storage: false,
            })
            .expect("phase step")
            .expect("controller attached");
        assert!(dec_back.switched);
        assert_eq!(dec_back.chosen_mode, ResidencyMode::DecodeAdaptiveCache);

        // 5. Dropping s1 releases all remaining populated credits on next reclaim.
        drop(s1);
        engine.reclaim();
        assert_eq!(
            engine
                .progressive_kv_snapshot()
                .unwrap()
                .outstanding_credits,
            0
        );
    }

    #[test]
    fn pooled_sessions_advertise_the_logical_ceiling_under_progressive_kv() {
        // A serve site announces this value as the context: the logical capacity under progressive KV, which
        // is above the physical cells, and the ceiling otherwise.
        let fake = fake_with_progressive_kv(131_072, true);
        let (engine, _session) =
            PooledSessions::new(fake, DecodeSession::default(), 4, false).expect("engine");
        assert_eq!(engine.pool.total(), 16_384);
        assert_eq!(engine.advertised_cells(), 131_072);

        let fake = Fake::new(false);
        let (engine, _session) =
            PooledSessions::new(fake, DecodeSession::default(), 4, false).expect("engine");
        assert!(engine.step.progressive_kv().is_none());
        assert_eq!(engine.advertised_cells(), engine.ceiling);
    }

    #[test]
    fn progressive_kv_growth_enforces_expert_budget_before_expanding_kv() {
        use crate::family::mem::ResourceOwnerKind;
        use crate::family::mem::resource_ledger::ResourceCategory;
        let mut fake = fake_with_progressive_kv(131_072, true);
        // Above the shared arbitrable budget so KV growth must contract the expert owner.
        fake.expert_resident_bytes = 6 * 1024 * 1024 * 1024;
        fake.bound_ledger = Some(std::sync::Arc::new(
            crate::family::mem::resource_ledger::ResourceLedger::from_current_host(
                16 << 30,
                16 << 30,
                0,
            ),
        ));
        let (mut engine, mut s1) =
            PooledSessions::new(fake, DecodeSession::default(), 4, false).expect("engine");
        let dom = engine.ledger.canonical_device_domain();
        let owner = engine
            .ledger
            .register_owner(ResourceOwnerKind::Staging, "peer_growth_stage");
        let peer_res = engine
            .ledger
            .try_reserve(owner, dom, ResourceCategory::ExecutionWorkspace, 32 << 20)
            .expect("reserve a peer device commitment");
        engine
            .reset_for_request(&mut s1, 10_000, Some(256), false)
            .expect("s1 admitted");
        let mut s2 = engine.new_session().expect("s2 admitted");
        engine
            .reset_for_request(&mut s2, 8_000, Some(128), false)
            .expect("s2 triggers growth");
        let expected_budget = engine.step.growth_log[0].1;
        assert_eq!(
            engine.step.expert_budget_enforcements,
            vec![expected_budget],
            "growth must enforce the new expert budget on the physical expert owner"
        );
        assert!(
            engine
                .step
                .expert_budget_protected
                .iter()
                .all(|&protected| protected >= 32 << 20),
            "growth enforcement must protect unrelated outstanding device commitments"
        );
        assert_eq!(
            engine.step.expert_resident_bytes, expected_budget,
            "resident routed experts are contracted to the shared arbitrable budget"
        );
        drop(peer_res);
    }

    #[test]
    fn failed_progressive_growth_restores_the_coordinator_snapshot() {
        let mut fake = fake_with_progressive_kv(131_072, false);
        fake.fail_progressive_growth = true;
        let (mut engine, s1) =
            PooledSessions::new(fake, DecodeSession::default(), 4, false).expect("engine");
        let cid = s1.slot.inner.borrow().credit_id;
        let before = engine.progressive_kv_snapshot().expect("coordinator");
        let before_state = engine
            .step
            .progressive_kv()
            .expect("coordinator")
            .session_state(cid);
        let err = engine
            .reserve_progressive_turn(cid, 0, 32_768)
            .expect_err("growth application must fail");
        assert!(
            matches!(err, EngError::Backend { .. }),
            "unexpected error: {err:?}"
        );
        let after = engine.progressive_kv_snapshot().expect("coordinator");
        assert_eq!(after.physical_tokens, before.physical_tokens);
        assert_eq!(after.outstanding_credits, before.outstanding_credits);
        assert_eq!(after.rung_transitions, before.rung_transitions);
        assert_eq!(
            engine
                .step
                .progressive_kv()
                .expect("coordinator")
                .session_state(cid),
            before_state,
            "a failed growth must not leave the session credit committed"
        );
        assert_eq!(engine.step.expert_budget_enforcements.len(), 1);
    }

    #[test]
    fn pooled_sessions_bidirectional_kv_contraction_and_warm_idle_expert_restore() {
        let tel = Arc::new(SessionParkTelemetry::default());
        tel.set_policy(crate::family::session_park::SessionParkPolicy {
            mode: Some(SessionParkMode::Auto),
            low_watermark_pct: 70,
            high_watermark_pct: 85,
            idle_timeout_ms: 60_000,
        });
        let mut fake = fake_with_progressive_kv(131_072, false);
        fake.parking_armed = true;
        fake.telemetry = Some(tel);
        fake.evict_max_cells = 32_768;
        fake.evicted_cells = 16_384;
        fake.dynamic_recurrent_backed = Some(1);
        fake.per_session_fixed_bytes = 64 << 20;
        fake.per_cell_bytes = 10_880;
        let (mut engine, mut s1) =
            PooledSessions::new(fake, DecodeSession::default(), 4, false).expect("engine");
        let base_total = engine.pool.total();
        assert_eq!(base_total, 16_384);

        // 1. Expand progressive KV to 65,536 via three concurrent turns (admit `s1` first so
        //    progressive KV expands `CellPool` to 65,536 before `s2`/`s3` claim dynamic recurrent
        //    credits exceeding 60% of `base_pool_total` on their own) and park all finished turns
        //    in `warm_idle`.
        engine
            .reset_for_request(&mut s1, 34_000, Some(64), false)
            .expect("admit 34K burst");
        let mut s2 = ExecutorOps::new_session(&mut engine).expect("s2");
        let mut s3 = ExecutorOps::new_session(&mut engine).expect("s3");
        engine
            .reset_for_request(&mut s2, 2_048, Some(64), false)
            .expect("admit second session with recurrent credit");
        engine
            .reset_for_request(&mut s3, 2_048, Some(64), false)
            .expect("admit third session with recurrent credit");
        assert_eq!(engine.pool.total(), 65_536);
        assert_eq!(
            engine.progressive_kv_snapshot().unwrap().physical_tokens,
            65_536
        );
        let cancel = AtomicBool::new(false);
        engine
            .park_idle_session(&mut s1, ParkReason::IdleTurnEnd, &cancel)
            .expect("park finished burst turn into warm_idle");
        engine
            .park_idle_session(&mut s2, ParkReason::IdleTurnEnd, &cancel)
            .expect("park second turn with recurrent credit into warm_idle");
        engine
            .park_idle_session(&mut s3, ParkReason::IdleTurnEnd, &cancel)
            .expect("park third turn with recurrent credit into warm_idle");
        assert_eq!(
            engine.warm_idle_len(),
            3,
            "Auto parking keeps finished burst sessions warm in warm_idle"
        );
        let warm_rec_cells: usize = engine
            .warm_idle
            .iter()
            .map(WarmIdleEntry::recurrent_credit_cells)
            .sum();
        assert!(
            warm_rec_cells.saturating_mul(100) > base_total.saturating_mul(60),
            "regression precondition: warm_idle recurrent credits ({warm_rec_cells}) must exceed 60% of base_pool_total ({base_total})"
        );
        assert_eq!(
            engine.active_non_idle_cells(),
            0,
            "active_non_idle_cells must exclude both warm_idle KV leases and recurrent credit cells"
        );

        // 2. Even while finished 50K session sits in `warm_idle`, `moe_restore_calm_now` MUST see
        //    0 active non-idle cells and immediately arm the calm cooldown (no 15s + 15s stacking!).
        assert!(
            engine.moe_restore_calm_now(),
            "reclaimable warm_idle cells must not block post-burst calm detection"
        );
        assert!(
            ExecutorOps::next_background_wait(&engine).is_some(),
            "next_background_wait must schedule calm restoration"
        );

        // 3. Once calm cooldown elapses, `background_step` MUST:
        //    (a) reclaim `warm_idle` GPU parts to Honeycomb host RAM,
        //    (b) restore evicted experts back to 0, and
        //    (c) bidirectionally contract progressive KV + CellPool back to `base_total` (16,384)!
        engine.set_moe_restore_cooldown(Duration::ZERO);
        ExecutorOps::background_step(&mut engine);
        assert_eq!(
            engine.warm_idle_len(),
            0,
            "warm_idle GPU part must be parked to Honeycomb before expert restoration"
        );
        assert_eq!(
            engine.step.evicted_cells, 0,
            "evicted experts must restore to 0 once post-burst calm elapses"
        );
        assert_eq!(
            engine.pool.total(),
            base_total,
            "CellPool total must contract back to base_total (16,384)"
        );
        assert_eq!(
            engine.progressive_kv_snapshot().unwrap().physical_tokens,
            16_384,
            "StepProgressiveKvCoordinator physical_tokens must contract back to initial rung"
        );
        assert_eq!(
            engine
                .progressive_kv_snapshot()
                .unwrap()
                .outstanding_credits,
            0
        );
    }

    #[test]
    fn pooled_sessions_cost_aware_arbitration_avoids_expert_eviction_when_free_vram_and_honeycomb_suffice()
     {
        let tel = Arc::new(SessionParkTelemetry::default());
        tel.set_policy(crate::family::session_park::SessionParkPolicy {
            mode: Some(SessionParkMode::Auto),
            low_watermark_pct: 70,
            high_watermark_pct: 85,
            idle_timeout_ms: 60_000,
        });
        let mut fake = fake_with_progressive_kv(131_072, false);
        fake.parking_armed = true;
        fake.telemetry = Some(tel);
        fake.evict_max_cells = 32_768;
        fake.total_bytes = Some(24 << 30);
        fake.free_bytes = Some(2 << 30);
        let (mut engine, mut s1) =
            PooledSessions::new(fake, DecodeSession::default(), 4, false).expect("engine");
        assert_eq!(engine.pool.total(), 16_384);

        // 1. 50K prompt exceeds `base_pool_total` (16,384) but fits inside free VRAM + progressive KV:
        //    must expand progressive KV cleanly with ZERO unnecessary MoE expert eviction!
        engine
            .reset_for_request(&mut s1, 50_000, Some(64), false)
            .expect("admit 50K with progressive KV");
        assert_eq!(
            engine.step.evicted_cells, 0,
            "burst absorbed by progressive KV + free VRAM must avoid unnecessary expert eviction"
        );
        assert_eq!(engine.pool.total(), 65_536);

        // 2. Park s1 in warm_idle; Request #2 reclaims cheaper warm_idle GPU part to Honeycomb
        //    BEFORE checking expert eviction, keeping 0 experts evicted!
        let cancel = AtomicBool::new(false);
        engine
            .park_idle_session(&mut s1, ParkReason::IdleTurnEnd, &cancel)
            .expect("park s1");
        assert_eq!(engine.warm_idle_len(), 1);
        let mut s2 = engine.new_session().expect("s2");
        engine
            .reset_for_request(&mut s2, 50_000, Some(64), false)
            .expect("admit s2");
        assert_eq!(
            engine.step.evicted_cells, 0,
            "sequential burst absorbed by Honeycomb + progressive KV must keep 0 experts evicted"
        );

        // 3. Unrelated `ResourceLedger` device commitments AND independent concurrent `GlobalKv`
        //    commitments MUST remain protected in BOTH Honeycomb-first parking and MoE demand
        //    calculation, excluding ONLY the current caller's own already-recorded credit.
        use crate::family::mem::resource_ledger::{ResourceCategory, ResourceOwnerKind};
        let dom = engine.ledger.canonical_device_domain();
        let ws_owner = engine
            .ledger
            .register_owner(ResourceOwnerKind::Staging, "unrelated_transfer");
        let peer_kv_owner = engine
            .ledger
            .register_owner(ResourceOwnerKind::PagedKv, "independent_concurrent_kv");
        let floor = crate::family::mem::DEVICE.runtime_overhead_floor;
        engine.step.free_bytes = Some(floor.saturating_add(64 << 20));
        // Park s2 into warm_idle, then hold a 48 MiB unrelated ExecutionWorkspace commitment so
        // `free - floor - protected = 16 MiB < 32 MiB needed_bytes`: Honeycomb MUST park warm_idle
        // FIRST before touching experts.
        engine
            .park_idle_session(&mut s2, ParkReason::IdleTurnEnd, &cancel)
            .expect("park s2");
        assert_eq!(engine.warm_idle_len(), 1);
        let ws_res = engine
            .ledger
            .try_reserve(
                ws_owner,
                dom,
                ResourceCategory::ExecutionWorkspace,
                48 << 20,
            )
            .expect("reserve unrelated workspace");
        assert_eq!(
            engine.protected_device_outstanding_commitments(32 << 20, 0),
            48 << 20
        );
        // Honeycomb parking runs first when `free < needed_bytes + floor + protected`.
        engine
            .reclaim_idle_kv_only(0, 32 << 20)
            .expect("honeycomb-first reclaim");
        assert_eq!(
            engine.warm_idle_len(),
            0,
            "unrelated ResourceLedger commitment must trigger Honeycomb-first warm_idle parking"
        );
        // With warm_idle now empty, the remaining genuine physical deficit (`32 - 16 = 16 MiB`)
        // under the unrelated ResourceLedger commitment MUST trigger MoE eviction (not disregard it).
        engine
            .reclaim_idle_for_demand(0, 32 << 20)
            .expect("respect unrelated commitment");
        assert!(
            engine.step.evicted_cells > 0,
            "unrelated ResourceLedger commitment must not be disregarded when warm_idle is empty"
        );
        drop(ws_res);

        // 4. Independent concurrent `GlobalKv` commitment (48 MiB from another owner) MUST stay
        //    protected even when current demand is 32 MiB (already_recorded=0 -> protected=48 MiB),
        //    while if the caller already recorded 16 MiB of its own credit (total GlobalKv=64 MiB),
        //    ONLY those 16 MiB are excluded and the peer's 48 MiB remain protected.
        let peer_kv_res = engine
            .ledger
            .try_reserve(peer_kv_owner, dom, ResourceCategory::GlobalKv, 48 << 20)
            .expect("reserve independent concurrent GlobalKv");
        assert_eq!(
            engine.protected_device_outstanding_commitments(32 << 20, 0),
            48 << 20,
            "independent concurrent GlobalKv reservation must remain 100% protected when caller has 0 recorded credit"
        );
        let caller_kv_res = engine
            .ledger
            .try_reserve(ws_owner, dom, ResourceCategory::GlobalKv, 16 << 20)
            .expect("reserve caller own GlobalKv credit");
        assert_eq!(
            engine.protected_device_outstanding_commitments(32 << 20, 16 << 20),
            48 << 20,
            "only caller's own already-recorded 16 MiB credit may be excluded; peer's 48 MiB GlobalKv commitment must stay protected"
        );
        drop(caller_kv_res);
        drop(peer_kv_res);

        // 5. Active backed slot with unused slack (`part_cells=16_384`, `part_fed=1_000`,
        //    `prog_turn_cells=15_384`) contributes 0 to `ResourceLedger` `GlobalKv.outstanding_credits`
        //    because `collect_pooled_kv_ledger_stats` subtracts `backed_active_slack`. Therefore
        //    `recorded_kv_credit_bytes_for_slot` MUST return 0 and MUST NOT deduct an independent
        //    concurrent `48 MiB` `GlobalKv` reservation when that slot checks `make_room`.
        let mut fake_prog = fake_with_progressive_kv(65_536, false);
        fake_prog.per_cell_bytes = 10_880;
        fake_prog.running.cells = 16_384;
        fake_prog.running.fed = 1_000;
        fake_prog.parking_armed = true;
        fake_prog.total_bytes = Some(8 << 30);
        fake_prog.free_bytes = Some(floor.saturating_add(512 << 20));
        let (mut peng, mut ps1) =
            PooledSessions::new(fake_prog, DecodeSession::default(), 4, false).expect("prog eng");
        ExecutorOps::reset_for_request(&mut peng, &mut ps1, 1_000, Some(15_384), false)
            .expect("reset ps1");
        // Set the active backed part state directly (`part_cells=16_384, part_fed=1_000`) and
        // confirm the progressive turn credit (`15_384`) is fully covered by `backed_active_slack`.
        let ps1_cid = ps1.slot.inner.borrow().credit_id;
        peng.activate(&ps1.slot).expect("activate ps1");
        peng.step.running.cells = 16_384;
        peng.step.running.fed = 1_000;
        ps1.slot.inner.borrow_mut().pending_target_cells = None;
        peng.step
            .progressive_kv_mut()
            .unwrap()
            .reserve_turn(ps1_cid, 1_000, 15_384)
            .expect("reserve 15_384 turn credit");
        peng.sync_allocated_cells();
        let peer_prog_owner = peng
            .ledger
            .register_owner(ResourceOwnerKind::PagedKv, "peer_concurrent_kv");
        let peer_prog_res = peng
            .ledger
            .try_reserve(peer_prog_owner, dom, ResourceCategory::GlobalKv, 48 << 20)
            .expect("peer 48 MiB GlobalKv reservation");
        let recorded = peng.recorded_kv_credit_bytes_for_slot(&ps1.slot);
        assert_eq!(
            recorded, 0,
            "active backed slot whose turn credit is covered by backed_active_slack booked 0 into ResourceLedger"
        );
        assert_eq!(
            peng.protected_device_outstanding_commitments(64 << 20, recorded),
            48 << 20,
            "independent concurrent 48 MiB GlobalKv reservation must remain 100% protected"
        );
        drop(peer_prog_res);
    }

    #[test]
    fn progressive_kv_contraction_avoids_busy_spin_during_evict_cooldown_and_error_backoff() {
        let mut fake = fake_with_progressive_kv(65_536, false);
        fake.evict_max_cells = 16_384;
        fake.evicted_cells = 4_096;
        fake.running.cells = 16_384;
        let (mut engine, s1) =
            PooledSessions::new(fake, DecodeSession::default(), 4, false).expect("engine");
        engine.set_moe_restore_cooldown(Duration::from_secs(15));
        let cid = s1.slot.inner.borrow().credit_id;
        let growth = engine
            .step
            .progressive_kv_mut()
            .unwrap()
            .reserve_turn(cid, 0, 32_768)
            .expect("grow to 64K rung");
        engine
            .apply_progressive_growth_step(growth)
            .expect("apply growth");
        assert!(engine.step.progressive_kv().unwrap().physical_tokens() > 16_384);
        // Release active demand while experts remain evicted and `warm_idle` is empty.
        engine.release_progressive_credit(cid);
        engine.step.evicted_cells = 4_096;
        engine.moe_calm_since.set(Some(Instant::now()));
        assert!(engine.warm_idle.is_empty());
        assert!(
            !ExecutorOps::background_pending(&engine),
            "background_pending must stay false while experts are evicted in cooldown (no busy-spin)"
        );
        assert!(
            ExecutorOps::next_background_wait(&engine).is_some_and(|w| w > Duration::ZERO),
            "next_background_wait must wait for restore cooldown instead of Duration::ZERO"
        );

        // Once experts are restored, verify exact `would_contract` match when active demand sits
        // inside the `growth_headroom_tokens` band (cannot contract yet -> no busy-spin).
        engine.step.evicted_cells = 0;
        engine.moe_calm_since.set(None);
        let cur = engine.step.progressive_kv().unwrap().physical_tokens();
        assert!(cur >= 32_768);
        // Reserve a non-zero credit that fits 75% of (cur/2) but fails `target_rung` because of
        // `growth_headroom_tokens` (e.g., 15_000 + 2_048 = 17_048 > 16_384 -> target_rung = 32_768).
        let _ = engine
            .step
            .progressive_kv_mut()
            .unwrap()
            .reserve_turn(cid, 0, 15_000);
        if !engine.step.progressive_kv().unwrap().would_contract(0) {
            assert!(
                !ExecutorOps::background_pending(&engine),
                "background_pending must match StepProgressiveKvCoordinator::would_contract exactly"
            );
        }

        // Release all demand, simulate a contraction failure, and verify backoff prevents
        // immediate `Duration::ZERO` re-arming.
        engine.release_progressive_credit(cid);
        engine.step.fail_kv_contraction = true;
        assert!(ExecutorOps::background_pending(&engine));
        ExecutorOps::background_step(&mut engine);
        assert!(
            !ExecutorOps::background_pending(&engine),
            "contraction failure must arm backoff instead of busy-spinning"
        );
        assert!(
            ExecutorOps::next_background_wait(&engine).is_some_and(|w| w > Duration::ZERO),
            "next_background_wait must return positive backoff after contraction error"
        );
        // Clearing failure and backoff allows contraction to complete cleanly.
        engine.step.fail_kv_contraction = false;
        engine.kv_contraction_backoff_until.set(None);
        assert!(ExecutorOps::background_pending(&engine));
        ExecutorOps::background_step(&mut engine);
        assert_eq!(
            engine.step.progressive_kv().unwrap().physical_tokens(),
            16_384
        );
        assert!(!ExecutorOps::background_pending(&engine));
        drop(s1);
    }

    #[test]
    fn reset_for_request_applies_runtime_overhead_floor_once_and_guards_protected_commitments() {
        if !crate::test_support::enter_without_host_ledger(
            "family::pooled_sessions::tests::reset_for_request_applies_runtime_overhead_floor_once_and_guards_protected_commitments",
        ) {
            return;
        }
        use crate::family::mem::resource_ledger::{ResourceCategory, ResourceOwnerKind};

        let tel = Arc::new(SessionParkTelemetry::default());
        tel.set_policy(crate::family::session_park::SessionParkPolicy {
            mode: Some(SessionParkMode::Auto),
            low_watermark_pct: 70,
            high_watermark_pct: 85,
            idle_timeout_ms: 60_000,
        });
        let mut fake = fake_with_progressive_kv(65_536, false);
        fake.parking_armed = true;
        fake.telemetry = Some(tel);
        fake.evict_max_cells = 16_384;
        fake.per_cell_bytes = 10_880;
        fake.per_session_fixed_bytes = 16 << 20;
        fake.running.cells = 16_384;
        fake.total_bytes = Some(8 << 30);
        let floor = crate::family::mem::DEVICE.runtime_overhead_floor;
        let (mut engine, mut s1) =
            PooledSessions::new(fake, DecodeSession::default(), 4, false).expect("engine");
        let mut s2 = engine.new_session().expect("s2");
        let prompt_a: Vec<u32> = (0..128u32).map(|i| (i % 17) + 3).collect();
        ExecutorOps::reset_for_request(&mut engine, &mut s1, prompt_a.len(), Some(32), false)
            .expect("reset s1");
        ExecutorOps::prefill(&mut engine, &mut s1, &prompt_a).expect("prefill s1");
        let cancel = AtomicBool::new(false);
        engine
            .park_idle_session(&mut s1, ParkReason::IdleTurnEnd, &cancel)
            .expect("park s1 into warm_idle");
        assert_eq!(engine.warm_idle_len(), 1);

        // 1. Free VRAM = `part_bytes + 1 * floor + 32 MiB`: plenty of room under single `floor`
        //    (would have been falsely short under double `2 * floor`). `warm_idle` MUST survive.
        let req_cells = 1024usize;
        let part_bytes = engine.step.part_bytes_at(req_cells);
        engine.step.free_bytes = Some(part_bytes.saturating_add(floor).saturating_add(32 << 20));
        ExecutorOps::reset_for_request(&mut engine, &mut s2, 64, Some(32), false)
            .expect("reset s2 with single floor margin");
        assert_eq!(
            engine.warm_idle_len(),
            1,
            "reset_for_request must not double-add runtime_overhead_floor and prematurely evict warm_idle"
        );

        // 2. Now add an unrelated 64 MiB `ResourceLedger` commitment so
        //    `free = part_bytes + floor + 32 MiB < part_bytes + floor + 64 MiB`.
        //    `reset_for_request` MUST detect the protected shortfall and reclaim `warm_idle` first.
        let dom = engine.ledger.canonical_device_domain();
        let owner = engine
            .ledger
            .register_owner(ResourceOwnerKind::Staging, "peer_stage");
        let peer_res = engine
            .ledger
            .try_reserve(owner, dom, ResourceCategory::ExecutionWorkspace, 64 << 20)
            .expect("reserve 64 MiB peer workspace");
        let mut s3 = engine.new_session().expect("s3");
        ExecutorOps::reset_for_request(&mut engine, &mut s3, 64, Some(32), false)
            .expect("reset s3 under protected commitment");
        assert_eq!(
            engine.warm_idle_len(),
            0,
            "reset_for_request must honor protected_device_outstanding_commitments in its pre-reclaim guard"
        );
        drop(peer_res);
    }

    #[test]
    fn dynamic_recurrent_reserve_config_tri_state_override_and_qwen36_unlock_math() {
        // 1. Default tri-state override (`None`) honors `qualified_default`.
        let def = DynamicRecurrentReserveConfig::from_pairs(None, None).unwrap();
        assert_eq!(def.override_enabled, None);
        assert_eq!(def.min_active_sessions, 1);
        assert!(!def.is_enabled(QUALIFIED_DEFAULT_DYNAMIC_RECURRENT_RESERVE));
        assert!(def.is_enabled(true));

        // 2. Explicit force-on (`=1`) and explicit rollback (`=0`) override `qualified_default`.
        let forced_on = DynamicRecurrentReserveConfig::from_pairs(Some("1"), Some("2")).unwrap();
        assert_eq!(forced_on.override_enabled, Some(true));
        assert_eq!(forced_on.min_active_sessions, 2);
        assert!(forced_on.is_enabled(false));

        let rollback_off = DynamicRecurrentReserveConfig::from_pairs(Some("0"), None).unwrap();
        assert_eq!(rollback_off.override_enabled, Some(false));
        assert!(!rollback_off.is_enabled(true));

        // 3. Invalid inputs fail with BadRequest.
        assert!(matches!(
            DynamicRecurrentReserveConfig::from_pairs(Some("maybe"), None),
            Err(EngError::BadRequest(_))
        ));
        assert!(matches!(
            DynamicRecurrentReserveConfig::from_pairs(Some("1"), Some("0")),
            Err(EngError::BadRequest(_))
        ));

        // 4. Qwen3.6 geometry (`per_session_fixed = 65,863,680 B`, `max_seqs = 8`, `idle_kv = 1024 * 10_880`):
        //    static reserve charges 8 fixed states (`502.50 MiB`) + slack + idle KV;
        //    dynamic (`min_active_sessions = 1`) charges 1 warm/staging fixed state (`62.81 MiB`),
        //    unlocking `7 * 65,863,680 = 461,045,760 B` (`439.69 MiB`) for single-session KV/experts!
        let per_session_fixed = 65_863_680u64;
        let idle_kv = (INITIAL_CELLS as u64) * 10_880;
        let static_plan = def
            .plan_reserve_bytes(per_session_fixed, idle_kv, 8, false)
            .expect("static plan");
        assert_eq!(static_plan.backed_active_sessions, 8);
        assert_eq!(static_plan.dynamic_credit_sessions, 0);
        assert_eq!(static_plan.unlocked_bytes, 0);
        assert_eq!(
            static_plan.reserve_bytes,
            8 * per_session_fixed + crate::family::card_fit::SESSION_PLAN_SLACK_BYTES + idle_kv
        );

        let dyn_cfg = DynamicRecurrentReserveConfig::from_pairs(Some("1"), Some("1")).unwrap();
        let dyn_plan = dyn_cfg
            .plan_reserve_bytes(per_session_fixed, idle_kv, 8, false)
            .expect("dynamic plan");
        assert_eq!(dyn_plan.backed_active_sessions, 1);
        assert_eq!(dyn_plan.dynamic_credit_sessions, 7);
        assert_eq!(dyn_plan.unlocked_bytes, 7 * per_session_fixed);
        assert_eq!(
            dyn_plan.reserve_bytes + dyn_plan.unlocked_bytes,
            static_plan.reserve_bytes
        );
        // Single-session serving always reserves 0 additional bytes.
        let single_plan = dyn_cfg
            .plan_reserve_bytes(per_session_fixed, idle_kv, 1, false)
            .expect("single plan");
        assert_eq!(single_plan.reserve_bytes, 0);
        assert_eq!(single_plan.unlocked_bytes, 0);
    }

    #[test]
    fn pooled_sessions_dynamic_recurrent_credits_unlock_single_session_and_defer_on_exhaustion() {
        // Qwen3.6 byte rates: 65,863,680 B fixed recurrent state, 10,880 B/token KV ->
        // ceil(65,863,680 / 10,880) = 6,054 cells per unbacked concurrent session!
        let mut fake = Fake::new(false);
        fake.running.cells = 32_768;
        fake.per_session_fixed_bytes = 65_863_680;
        fake.per_cell_bytes = 10_880;
        fake.dynamic_recurrent_backed = Some(1);
        fake.parking_armed = true;
        let telem = Arc::new(SessionParkTelemetry::default());
        fake.telemetry = Some(Arc::clone(&telem));

        let (mut engine, mut s1) =
            PooledSessions::new(fake, DecodeSession::default(), 8, false).expect("engine");
        // Seed session parked at startup (`parking_armed = true`), leaving 1 free backed slot and
        // all 32,768 cells free!
        let snap0 = engine.recurrent_reserve_snapshot().expect("dynamic active");
        assert_eq!(snap0.backed_sessions, 1);
        assert_eq!(snap0.free_backed_sessions, 1);
        assert_eq!(snap0.cells_per_unbacked_session, 6_054);
        assert_eq!(snap0.active_cell_slack_sessions, 0);
        assert_eq!(engine.pool.free(), 32_768);

        // 1. Single active session (`s1`) claims the 1 startup-backed recurrent slot at ZERO cell
        //    cost and can use nearly the entire 32,768-cell pool (e.g., 28,000 prompt + room = 29,696 cells)!
        engine
            .reset_for_request(&mut s1, 28_000, Some(512), false)
            .expect("s1 uses full unlocked pool");
        let snap1 = engine.recurrent_reserve_snapshot().unwrap();
        assert_eq!(snap1.free_backed_sessions, 0);
        assert_eq!(snap1.active_cell_slack_sessions, 0);
        assert_eq!(snap1.held_cell_slack_cells, 0);
        assert!(engine.pool.free() < 6_054 + INITIAL_CELLS);

        // 2. While `s1` holds long-context KV (`free < 6,054 + 1,024 = 7,078`), a 2nd concurrent
        //    session CANNOT over-commit VRAM: `can_admit_session()` returns `false` and
        //    `new_session()` cleanly defers with `EngError::MemoryPlan`!
        assert!(!engine.can_admit_session());
        let defer_before = telem.snapshot().alloc_deferrals_total;
        let err = match engine.new_session() {
            Ok(_) => panic!("s2 must defer when s1 occupies dynamic recurrent slack"),
            Err(e) => e,
        };
        assert!(matches!(err, EngError::MemoryPlan(_)), "got {err:?}");
        assert!(telem.snapshot().alloc_deferrals_total > defer_before);

        // 3. Resize `s1` down to a short turn (2,000 tokens -> 3,072 cells): now `CellPool` has
        //    plenty of slack (`29,696` free cells), so `s2` and `s3` dynamically claim `6,054`
        //    cells each from `CellPool` slack!
        engine
            .reset_for_request(&mut s1, 2_000, Some(256), false)
            .expect("s1 short turn");
        let free_after_s1_short = engine.pool.free();
        assert!(engine.can_admit_session());
        let s2 = engine.new_session().expect("s2 claims cell slack");
        let s3 = engine.new_session().expect("s3 claims cell slack");
        let snap_multi = engine.recurrent_reserve_snapshot().unwrap();
        assert_eq!(snap_multi.free_backed_sessions, 0);
        assert_eq!(snap_multi.active_cell_slack_sessions, 2);
        assert_eq!(snap_multi.held_cell_slack_cells, 2 * 6_054);
        assert_eq!(
            engine.pool.free(),
            free_after_s1_short - 2 * (6_054 + INITIAL_CELLS)
        );

        // 4. Parking `s1` (which held the `Backed` slot) promotes `s2` from `CellSlack` -> `Backed`,
        //    immediately returning `6,054` recurrent-credit cells + `s1`'s KV cells to `CellPool`!
        let cancel = AtomicBool::new(false);
        engine
            .park_idle_session(&mut s1, ParkReason::IdleTurnEnd, &cancel)
            .expect("park s1");
        // Force pressure park (`Cancelled`) so `s1` drops its device part rather than staying warm-idle.
        let cancel_true = AtomicBool::new(true);
        engine
            .park_idle_session(&mut s1, ParkReason::Cancelled, &cancel_true)
            .expect("drop s1 part");
        let snap_promoted = engine.recurrent_reserve_snapshot().unwrap();
        assert_eq!(snap_promoted.free_backed_sessions, 0);
        assert_eq!(snap_promoted.active_cell_slack_sessions, 1);
        assert_eq!(snap_promoted.held_cell_slack_cells, 6_054);

        // 5. Dropping `s2` and `s3` returns all KV cells and recurrent credits cleanly!
        drop(s2);
        drop(s3);
        engine.reclaim();
        let snap_end = engine.recurrent_reserve_snapshot().unwrap();
        assert_eq!(snap_end.free_backed_sessions, 1);
        assert_eq!(snap_end.active_cell_slack_sessions, 0);
        assert_eq!(snap_end.held_cell_slack_cells, 0);
        assert_eq!(engine.pool.free(), 32_768);
    }

    #[test]
    fn honeycomb_anchor_restore_grows_progressive_kv_and_contracts_experts_before_write() {
        let mut fake = fake_with_progressive_kv(131_072, false);
        fake.parking_armed = true;
        fake.anchoring_armed = true;
        let anchor_24k: Vec<u32> = (0..24_000u32).map(|i| (i % 19) + 1).collect();
        fake.anchors
            .push((anchor_24k.clone(), AnchorKind::PostDecode));

        let (mut engine, mut s1) =
            PooledSessions::new(fake, DecodeSession::default(), 4, false).expect("engine");
        assert_eq!(engine.pool.total(), 16_384);

        // Even before `reset_for_request` knows the prompt exceeds 16K, restoring a 24K Honeycomb
        // anchor transactionally triggers 16K -> 32K progressive KV growth (contracting experts
        // BEFORE CellPool & Part growth) and leaves the resident part sized >= 24_001!
        let mut prompt_24k = anchor_24k.clone();
        prompt_24k.extend((0..64u32).map(|i| (i % 13) + 20));
        let restored = ExecutorOps::restore_prefix(&mut engine, &mut s1, &prompt_24k)
            .expect("restore 24K Honeycomb anchor");
        assert_eq!(restored, 24_000);
        assert_eq!(engine.pool.total(), 32_768);
        assert!(
            engine.step.running.cells >= 24_001,
            "resident part must grow to cover restored Honeycomb anchor BEFORE write; got {}",
            engine.step.running.cells
        );
        assert_eq!(engine.step.growth_log.last().map(|s| s.0), Some(32_768));
        let snap1 = engine.progressive_kv_snapshot().unwrap();
        assert_eq!(snap1.physical_tokens, 32_768);
        assert_eq!(snap1.populated_tokens, 24_000);
        // Settling s1's turn releases unused grow headroom credit, leaving 24_000 exact tokens.
        ExecutorOps::boundary(&mut engine, &mut s1);
        assert_eq!(
            engine
                .progressive_kv_snapshot()
                .unwrap()
                .committed_turn_credits,
            0
        );

        // Next: a 40K Honeycomb anchor (past 32K) triggers 32K -> 64K growth cleanly on s2
        // (24_000 + 40_960 lease + 512 headroom = 65_472 <= 65_536).
        let anchor_40k: Vec<u32> = (0..40_000u32).map(|i| (i % 23) + 3).collect();
        engine
            .step
            .anchors
            .push((anchor_40k.clone(), AnchorKind::PostDecode));
        let mut s2 = engine.new_session().expect("s2");
        let mut prompt_40k = anchor_40k.clone();
        prompt_40k.extend((0..32u32).map(|i| (i % 11) + 30));
        let restored2 = ExecutorOps::restore_prefix(&mut engine, &mut s2, &prompt_40k)
            .expect("restore 40K Honeycomb anchor");
        assert_eq!(restored2, 40_000);
        assert_eq!(engine.pool.total(), 65_536);
        assert!(engine.step.running.cells >= 40_001);
        let snap2 = engine.progressive_kv_snapshot().unwrap();
        assert_eq!(snap2.physical_tokens, 65_536);
        assert_eq!(snap2.populated_tokens, 64_000);

        // Dropping s1 + s2 releases all populated tokens and turn credits cleanly.
        drop(s1);
        drop(s2);
        engine.reclaim();
        assert_eq!(
            engine
                .progressive_kv_snapshot()
                .unwrap()
                .outstanding_credits,
            0
        );
    }

    #[test]
    fn warm_idle_entries_reclaim_before_progressive_kv_refusal() {
        let tel = Arc::new(SessionParkTelemetry::default());
        tel.set_policy(crate::family::session_park::SessionParkPolicy {
            mode: Some(SessionParkMode::Auto),
            low_watermark_pct: 90,
            high_watermark_pct: 95,
            idle_timeout_ms: 60_000,
        });
        let mut fake = fake_with_progressive_kv(65_536, false);
        fake.parking_armed = true;
        fake.telemetry = Some(Arc::clone(&tel));
        let (mut engine, mut s1) =
            PooledSessions::new(fake, DecodeSession::default(), 4, false).expect("engine");

        let p18a: Vec<u32> = (0..18_000u32).map(|i| (i % 17) + 1).collect();
        ExecutorOps::reset_for_request(&mut engine, &mut s1, p18a.len(), Some(32), true)
            .expect("reset p18a");
        ExecutorOps::prefill(&mut engine, &mut s1, &p18a).expect("prefill p18a");
        ExecutorOps::boundary(&mut engine, &mut s1);
        engine
            .park_idle_session(&mut s1, ParkReason::IdleTurnEnd, &AtomicBool::new(false))
            .expect("stash warm_idle 1");

        let mut s2 = engine.new_session().expect("s2");
        let p18b: Vec<u32> = (0..18_000u32).map(|i| (i % 19) + 3).collect();
        ExecutorOps::reset_for_request(&mut engine, &mut s2, p18b.len(), Some(32), true)
            .expect("reset p18b");
        ExecutorOps::prefill(&mut engine, &mut s2, &p18b).expect("prefill p18b");
        ExecutorOps::boundary(&mut engine, &mut s2);
        engine
            .park_idle_session(&mut s2, ParkReason::IdleTurnEnd, &AtomicBool::new(false))
            .expect("stash warm_idle 2");
        assert_eq!(engine.warm_idle_len(), 2);

        // Cumulative warm_idle credits = 36_000; a 34_000-token request needs 70_000 > 65_536.
        // Sizing reserves only the placeholder's lease; the lease target then reclaims a
        // warm_idle entry instead of returning MemoryPlan.
        let mut s3 = engine.new_session().expect("s3");
        let p34: Vec<u32> = (0..34_000u32).map(|i| (i % 23) + 5).collect();
        ExecutorOps::reset_for_request(&mut engine, &mut s3, p34.len(), Some(32), true)
            .expect("34K request must size without a refusal");
        ExecutorOps::prefill(&mut engine, &mut s3, &p34).expect("prefill p34");
        ExecutorOps::boundary(&mut engine, &mut s3);
        // Evicting one warm_idle entry leaves 18_000 + 34_000 = 52_000 <= 65_536.
        assert_eq!(engine.warm_idle_len(), 1);
        drop(s1);
        drop(s3);
        engine.reclaim();
        assert_eq!(
            engine
                .progressive_kv_snapshot()
                .unwrap()
                .outstanding_credits,
            18_000,
            "surviving warm_idle entry still owns its 18K KV cells until evicted"
        );

        // A 50K request exceeds 65_536 - 18_000 and must reclaim the final warm_idle entry.
        let mut s4 = engine.new_session().expect("s4");
        let p50: Vec<u32> = (0..50_000u32).map(|i| (i % 29) + 7).collect();
        ExecutorOps::reset_for_request(&mut engine, &mut s4, p50.len(), Some(32), true)
            .expect("50K request must reclaim final warm_idle entry");
        ExecutorOps::prefill(&mut engine, &mut s4, &p50).expect("prefill p50");
        ExecutorOps::boundary(&mut engine, &mut s4);
        assert_eq!(engine.warm_idle_len(), 0);
        drop(s2);
        drop(s4);
        engine.reclaim();
        assert_eq!(
            engine
                .progressive_kv_snapshot()
                .unwrap()
                .outstanding_credits,
            0
        );
    }

    #[test]
    fn pooled_sessions_coalesce_default_tracks_multi_session_admission_independently_of_parking() {
        // Qualified multi-session host propagates `true` even with parking disabled.
        let mut host = Fake::new(false);
        host.coalesce_qualified = true;
        host.parking_armed = false;
        let (engine, _) = PooledSessions::new(host, DecodeSession::default(), 4, false).unwrap();
        assert!(ExecutorOps::coalesce_qualified_default(&engine));

        // Stepping down to a single session (`max_seqs == 1` or `single == true`) suppresses
        // automatic coalescing even if the underlying host reported structural qualification.
        let mut single_host = Fake::new(false);
        single_host.coalesce_qualified = true;
        let (single_engine, _) =
            PooledSessions::new(single_host, DecodeSession::default(), 1, true).unwrap();
        assert!(!ExecutorOps::coalesce_qualified_default(&single_engine));

        // Unqualified host stays `false` even when multi-session pooling and parking are active.
        let mut unqual_host = Fake::new(false);
        unqual_host.coalesce_qualified = false;
        unqual_host.parking_armed = true;
        let (unqual_engine, _) =
            PooledSessions::new(unqual_host, DecodeSession::default(), 4, false).unwrap();
        assert!(!ExecutorOps::coalesce_qualified_default(&unqual_engine));
    }

    #[test]
    fn progressive_kv_and_coalesce_async_h2d_grow_fence_isolate_tails_and_release_on_abort() {
        // Simultaneous progressive KV + Honeycomb coalescing:
        // 1. Coalescing qualification remains active alongside progressive KV (never silently disabled).
        // 2. session_capacity_bounds advertises logical_max_tokens (not initial physical rung).
        // 3. Leader crosses initial 16K rung -> grows to 32K -> saves checkpoint.
        // 4. Follower restores via async H2D -> grows progressive KV to 64K + resizes part before
        //    copy -> step_async_h2d_restore advances populated tokens -> divergent tails stay isolated.
        // 5. Cancelled follower aborting async H2D immediately releases progressive credits.
        let mut fake = fake_with_progressive_kv(131_072, false);
        fake.coalesce_qualified = true;
        fake.async_h2d_report = Some(crate::sched::job::PrefixReport {
            entries: 1,
            bytes: 16 * 1024 * 1024,
            hit: crate::sched::job::PrefixHit::Tip,
            uncached_shared: 0,
            tier: crate::sched::job::PrefixTier::default(),
            ..crate::sched::job::PrefixReport::default()
        });
        let (mut engine, mut leader) =
            PooledSessions::new(fake, DecodeSession::default(), 4, false).expect("engine");
        assert!(
            ExecutorOps::coalesce_qualified_default(&engine),
            "progressive KV must not silently disable qualified automatic coalescing"
        );
        let bounds = ExecutorOps::session_capacity_bounds(&engine).expect("capacity bounds");
        assert_eq!(bounds.total_cells, 131_072);
        assert_eq!(bounds.max_session_cells, 131_072);

        let shared_20k: Vec<u32> = (0..20_000u32).map(|i| (i % 31) + 10).collect();
        let mut leader_prompt = shared_20k.clone();
        leader_prompt.extend_from_slice(&[901, 902, 903, 904]);
        let mut follower_prompt = shared_20k.clone();
        follower_prompt.extend_from_slice(&[801, 802, 803, 804]);

        ExecutorOps::reset_for_request(
            &mut engine,
            &mut leader,
            leader_prompt.len(),
            Some(32),
            true,
        )
        .expect("leader reset");
        ExecutorOps::prefill(&mut engine, &mut leader, &shared_20k).expect("leader shared prefill");
        let snap_after_leader = engine.progressive_kv_snapshot().unwrap();
        assert_eq!(snap_after_leader.physical_tokens, 32_768);
        assert!(
            ExecutorOps::save_prefix(
                &mut engine,
                &leader,
                &shared_20k,
                crate::family::session::SaveKind::Tip,
            )
            .expect("leader coalesce save")
        );

        // Follower wakes from coalesce_ready and restores the 20K shared prefix via async H2D
        // while leader still holds 20K cells (20K + 20K > 32K -> must expand physical KV to 64K).
        let mut follower = engine.new_session().expect("follower slot");
        let covered = ExecutorOps::begin_async_h2d_restore(
            &mut engine,
            &mut follower,
            &follower_prompt,
            Some(shared_20k.len()),
        )
        .expect("begin async h2d")
        .expect("coalesced prefix must match");
        assert_eq!(covered, shared_20k.len());
        assert!(
            ExecutorOps::step_async_h2d_restore(&mut engine, &mut follower, usize::MAX, true)
                .expect("step async h2d")
        );
        let snap_after_follower = engine.progressive_kv_snapshot().unwrap();
        assert_eq!(snap_after_follower.physical_tokens, 65_536);
        assert!(
            snap_after_follower.outstanding_credits >= 40_000,
            "both leader and restored follower credits must be tracked: {snap_after_follower:?}"
        );

        // Divergent tails prefill independently with strict session isolation.
        ExecutorOps::prefill(&mut engine, &mut leader, &[901, 902, 903, 904]).expect("leader tail");
        ExecutorOps::prefill(&mut engine, &mut follower, &[801, 802, 803, 804])
            .expect("follower tail");
        assert_eq!(
            &ExecutorOps::history(&engine, &leader)[shared_20k.len()..],
            &[901, 902, 903, 904]
        );
        assert_eq!(
            &ExecutorOps::history(&engine, &follower)[shared_20k.len()..],
            &[801, 802, 803, 804]
        );

        // A third coalesced follower that aborts mid-async-H2D must fence (`abort_part_h2d_restore`
        // + `sync_for_reclaim`), physically drop its backing part + CellPool lease, and only then
        // release its logical progressive credit so a competing request can immediately reuse it.
        let credits_before_s3 = engine
            .progressive_kv_snapshot()
            .unwrap()
            .outstanding_credits;
        let free_cells_before_s3 = engine.pool.free();
        let syncs_before_abort = engine.step.sync_reclaim_calls;
        let aborts_before = engine.step.abort_h2d_calls;
        let mut cancelled = engine.new_session().expect("cancelled follower");
        let covered3 = ExecutorOps::begin_async_h2d_restore(
            &mut engine,
            &mut cancelled,
            &follower_prompt,
            Some(shared_20k.len()),
        )
        .expect("s3 begin async h2d")
        .expect("s3 match");
        assert_eq!(covered3, shared_20k.len());
        // While transfer is outstanding, physical backing is still held and cannot be reclaimed.
        assert!(engine.pool.free() < free_cells_before_s3);
        assert!(engine.session_has_part(&cancelled));
        assert!(
            !engine.reclaim_one_idle_or_warm_for_pressure().unwrap(),
            "outstanding async H2D transfer slot must not be reclaimed while active"
        );

        // If the reader/transfer fence fails, neither physical backing nor logical credit may be
        // released prematurely (fail-closed separation of logical credit vs physical reclamation).
        engine.step.fail_sync_for_reclaim = true;
        ExecutorOps::abort_async_h2d_restore(&mut engine, &mut cancelled);
        assert!(engine.step.abort_h2d_calls > aborts_before);
        assert!(engine.step.sync_reclaim_calls > syncs_before_abort);
        assert!(
            engine.session_has_part(&cancelled),
            "physical backing must stay retained if sync_for_reclaim fence fails"
        );
        assert!(
            engine
                .progressive_kv_snapshot()
                .unwrap()
                .outstanding_credits
                > credits_before_s3,
            "logical credit must not be released while physical backing remains unfenced"
        );

        // Once the fence succeeds, abort_async_h2d_restore fences, drops physical backing + lease,
        // and releases logical credit so an immediate competing admission reuses the backing.
        engine.step.fail_sync_for_reclaim = false;
        ExecutorOps::abort_async_h2d_restore(&mut engine, &mut cancelled);
        assert!(!engine.session_has_part(&cancelled));
        assert_eq!(engine.held_cells(&cancelled), 0);
        assert_eq!(
            engine
                .progressive_kv_snapshot()
                .unwrap()
                .outstanding_credits,
            credits_before_s3,
            "fenced abort_async_h2d_restore must release logical credit after backing drop"
        );

        // Immediate competing admission reusing the reclaimed backing cells while `cancelled`
        // shell is still alive (as in `SessionPool::give`).
        let mut competitor = engine.new_session().expect("competing follower");
        let comp_covered = ExecutorOps::begin_async_h2d_restore(
            &mut engine,
            &mut competitor,
            &follower_prompt,
            Some(shared_20k.len()),
        )
        .expect("competing begin async h2d")
        .expect("competing match");
        assert_eq!(comp_covered, shared_20k.len());
        assert!(
            ExecutorOps::step_async_h2d_restore(&mut engine, &mut competitor, usize::MAX, true)
                .expect("competing step async h2d")
        );
        drop(cancelled);
        drop(competitor);
        drop(leader);
        drop(follower);
        engine.reclaim();
        assert_eq!(
            engine
                .progressive_kv_snapshot()
                .unwrap()
                .outstanding_credits,
            0
        );
    }

    #[test]
    fn progressive_kv_bounds_reject_speculative_evict_and_survive_repeated_cycles_and_pressure() {
        // 1. Authoritative physical admission: `max_single_session_cells` must NOT treat
        //    speculative `moe_evict_reclaimable` bytes as guaranteed free VRAM.
        let mut fake = fake_with_progressive_kv(65_536, false);
        fake.coalesce_qualified = true;
        fake.evict_max_cells = 32_768; // 32K speculative reclaimable expert bytes (per_cell_bytes=1)
        fake.free_bytes = Some(4_096); // only 4K + running held cells actually free on device
        fake.running.cells = 16_384;
        fake.async_h2d_report = Some(crate::sched::job::PrefixReport {
            entries: 1,
            bytes: 8 * 1024 * 1024,
            hit: crate::sched::job::PrefixHit::Tip,
            uncached_shared: 0,
            tier: crate::sched::job::PrefixTier::default(),
            ..crate::sched::job::PrefixReport::default()
        });
        let (mut engine, mut s_init) =
            PooledSessions::new(fake, DecodeSession::default(), 4, false).expect("engine");
        let bounds = ExecutorOps::session_capacity_bounds(&engine).expect("bounds");
        assert_eq!(bounds.total_cells, 65_536);
        assert!(
            bounds.max_session_cells <= 20_480,
            "speculative moe_evict_reclaimable must not inflate max_session_cells beyond real free+held VRAM: {bounds:?}"
        );

        // 2. Repeated growth -> save -> async H2D restore -> abort -> reclaim cycles (10x):
        //    zero credit leaks, zero stale references, zero cumulative CellPool loss.
        let shared_20k: Vec<u32> = (0..20_000u32).map(|i| (i % 29) + 5).collect();
        let mut full_p = shared_20k.clone();
        full_p.extend_from_slice(&[501, 502]);
        engine.step.free_bytes = None; // unblock physical growth for cycle stress
        ExecutorOps::reset_for_request(&mut engine, &mut s_init, full_p.len(), Some(16), true)
            .expect("seed reset");
        ExecutorOps::prefill(&mut engine, &mut s_init, &shared_20k).expect("seed prefill");
        assert!(
            ExecutorOps::save_prefix(
                &mut engine,
                &s_init,
                &shared_20k,
                crate::family::session::SaveKind::Tip,
            )
            .expect("seed save")
        );
        drop(s_init);
        engine.reclaim();

        let baseline_pool_total = engine.pool.total();
        for cycle in 0..10usize {
            let mut f_ok = engine.new_session().expect("cycle f_ok");
            let c1 = ExecutorOps::begin_async_h2d_restore(
                &mut engine,
                &mut f_ok,
                &full_p,
                Some(shared_20k.len()),
            )
            .expect("cycle begin ok")
            .expect("cycle match ok");
            assert_eq!(c1, shared_20k.len());
            assert!(
                ExecutorOps::step_async_h2d_restore(&mut engine, &mut f_ok, usize::MAX, true)
                    .expect("cycle step ok")
            );

            let mut f_abort = engine.new_session().expect("cycle f_abort");
            let c2 = ExecutorOps::begin_async_h2d_restore(
                &mut engine,
                &mut f_abort,
                &full_p,
                Some(shared_20k.len()),
            )
            .expect("cycle begin abort")
            .expect("cycle match abort");
            assert_eq!(c2, shared_20k.len());
            ExecutorOps::abort_async_h2d_restore(&mut engine, &mut f_abort);
            assert!(!engine.session_has_part(&f_abort), "cycle {cycle}");
            drop(f_abort);
            drop(f_ok);
            engine.reclaim();
            assert_eq!(
                engine
                    .progressive_kv_snapshot()
                    .unwrap()
                    .outstanding_credits,
                0,
                "credit leak on cycle {cycle}"
            );
            assert_eq!(
                engine.pool.free(),
                engine.pool.total(),
                "CellPool cell leak on cycle {cycle}"
            );
        }
        assert!(engine.pool.total() >= baseline_pool_total);

        // 3. Real memory-pressure exhaustion: two active 30K sessions consume 60K/65.5K logical
        //    capacity; a third 20K request must fail cleanly with MemoryPlan (never over-admit)
        //    and succeed immediately once one active session drops.
        let p30: Vec<u32> = (0..30_000u32).map(|i| (i % 13) + 2).collect();
        let mut a = engine.new_session().expect("pressure a");
        ExecutorOps::reset_for_request(&mut engine, &mut a, p30.len(), Some(16), true).expect("a");
        ExecutorOps::prefill(&mut engine, &mut a, &p30).expect("prefill a");
        let mut b = engine.new_session().expect("pressure b");
        ExecutorOps::reset_for_request(&mut engine, &mut b, p30.len(), Some(16), true).expect("b");
        ExecutorOps::prefill(&mut engine, &mut b, &p30).expect("prefill b");
        let mut c = engine.new_session().expect("pressure c");
        let err = ExecutorOps::reset_for_request(&mut engine, &mut c, full_p.len(), Some(16), true)
            .expect_err("exhausted progressive logical capacity must return MemoryPlan");
        assert!(matches!(err, EngError::MemoryPlan(_)), "got {err:?}");
        drop(c);
        drop(b);
        engine.reclaim();
        let mut c2 = engine.new_session().expect("pressure c retry");
        ExecutorOps::reset_for_request(&mut engine, &mut c2, full_p.len(), Some(16), true)
            .expect("retry after active session drop must succeed");
        drop(a);
        drop(c2);
        engine.reclaim();
        assert_eq!(
            engine
                .progressive_kv_snapshot()
                .unwrap()
                .outstanding_credits,
            0
        );
    }

    #[test]
    fn progressive_kv_and_coalesce_enforce_tenant_isolation_across_transitions() {
        let mut fake = fake_with_progressive_kv(131_072, false);
        fake.coalesce_qualified = true;
        fake.async_h2d_report = Some(crate::sched::job::PrefixReport {
            entries: 1,
            bytes: 16 * 1024 * 1024,
            hit: crate::sched::job::PrefixHit::Tip,
            uncached_shared: 0,
            tier: crate::sched::job::PrefixTier::default(),
            ..crate::sched::job::PrefixReport::default()
        });
        let (mut engine, mut tenant_a_leader) =
            PooledSessions::new(fake, DecodeSession::default(), 4, false).expect("engine");
        let shared_20k: Vec<u32> = (0..20_000u32).map(|i| (i % 37) + 11).collect();
        let mut full_prompt = shared_20k.clone();
        full_prompt.extend_from_slice(&[777, 778]);

        // Tenant A grows progressive KV across 16K rung and saves its prefix checkpoint.
        ExecutorOps::set_tenant_scope(&mut engine, Some("tenant-a"));
        ExecutorOps::reset_for_request(
            &mut engine,
            &mut tenant_a_leader,
            full_prompt.len(),
            Some(16),
            true,
        )
        .expect("tenant-a reset");
        ExecutorOps::prefill(&mut engine, &mut tenant_a_leader, &shared_20k)
            .expect("tenant-a prefill");
        assert!(
            ExecutorOps::save_prefix(
                &mut engine,
                &tenant_a_leader,
                &shared_20k,
                crate::family::session::SaveKind::Tip,
            )
            .expect("tenant-a save")
        );

        // Tenant B presenting the exact same tokens must NOT match or restore Tenant A's prefix.
        ExecutorOps::set_tenant_scope(&mut engine, Some("tenant-b"));
        let mut tenant_b = engine.new_session().expect("tenant-b slot");
        assert_eq!(
            ExecutorOps::begin_async_h2d_restore(
                &mut engine,
                &mut tenant_b,
                &full_prompt,
                Some(shared_20k.len()),
            )
            .expect("tenant-b begin async h2d"),
            None,
            "cross-tenant async H2D restore must be strictly isolated"
        );
        drop(tenant_b);

        // Tenant A's own follower matches and restores cleanly across the same rung transition.
        ExecutorOps::set_tenant_scope(&mut engine, Some("tenant-a"));
        let mut tenant_a_follower = engine.new_session().expect("tenant-a follower");
        let covered = ExecutorOps::begin_async_h2d_restore(
            &mut engine,
            &mut tenant_a_follower,
            &full_prompt,
            Some(shared_20k.len()),
        )
        .expect("tenant-a follower begin async h2d")
        .expect("same-tenant follower must restore");
        assert_eq!(covered, shared_20k.len());
        assert!(
            ExecutorOps::step_async_h2d_restore(
                &mut engine,
                &mut tenant_a_follower,
                usize::MAX,
                true,
            )
            .expect("tenant-a follower step async h2d")
        );
        drop(tenant_a_follower);
        drop(tenant_a_leader);
        engine.reclaim();
        assert_eq!(
            engine
                .progressive_kv_snapshot()
                .unwrap()
                .outstanding_credits,
            0
        );
    }

    #[test]
    fn pooled_sessions_adopts_initial_device_backing_without_double_counting_or_cow_blowup() {
        if !crate::test_support::enter_without_host_ledger(
            "family::pooled_sessions::tests::pooled_sessions_adopts_initial_device_backing_without_double_counting_or_cow_blowup",
        ) {
            return;
        }
        use crate::family::mem::HostFacts;
        use crate::family::mem::resource_ledger::{
            PhysicalMemoryDomain, ProductionLedgerTopology, ResourceCategory, ResourceLedger,
        };

        const MIB: u64 = 1 << 20;
        const GIB: u64 = 1 << 30;
        let cap = 24 * GIB;

        // 1. Constant CoW-like host (`part_bytes_at(cells) == 64 MiB` independent of `cells`) with
        //    pre-allocated device snapshot (10 GiB used -> 14 GiB free of 24 GiB) must NEVER compute
        //    `64 MiB * ceiling` in GlobalKv and must adopt startup step state out of external_usage.
        let mut fake = Fake::new(false);
        fake.total_bytes = Some(cap);
        fake.free_bytes = Some(14 * GIB);
        fake.per_session_fixed_bytes = 64 * MIB;
        fake.per_cell_bytes = 0;

        let (mut engine, s0) =
            PooledSessions::new(fake, DecodeSession::default(), 4, false).expect("cow pooled");
        assert_eq!(engine.step.adopt_calls.get(), 1);
        let dom = engine.ledger.canonical_device_domain();
        let snap = engine.ledger.snapshot();
        let kv = snap.category(dom, ResourceCategory::GlobalKv);
        let rec = snap.category(dom, ResourceCategory::RecurrentState);
        let dev = snap.domain(dom);
        assert_eq!(
            kv.backed_bytes, 0,
            "CoW-constant part_bytes_at must report 0 linear GlobalKv backed_bytes (no ceiling blow-up): {kv:?}"
        );
        assert_eq!(kv.logical_bytes, 0);
        // 2 parts active on startup (`idle` + `slot0`), each 64 MiB fixed recurrent.
        assert_eq!(rec.backed_bytes, 2 * 64 * MIB);
        match dom {
            PhysicalMemoryDomain::DiscreteDevice => {
                assert!(
                    dev.committed_physical_bytes() <= cap,
                    "adopted startup backing must conserve domain capacity: {dev:?}"
                );
                // Reclassifying 64 MiB from snapshot_unattributed_external left external strictly below initial 10 GiB.
                assert_eq!(dev.external_usage_bytes, 10 * GIB - 64 * MIB);
            }
            PhysicalMemoryDomain::UnifiedMemory => {
                assert!(
                    dev.committed_physical_bytes() <= snap.topology.total_physical_capacity_bytes(),
                    "adopted startup backing must conserve unified physical capacity: {dev:?}"
                );
                assert!(
                    snap.topology.accelerator_budget_bytes() <= cap,
                    "unified working-set ceiling must honor reported accelerator budget: {:?}",
                    snap.topology
                );
            }
            _ => unreachable!("unexpected canonical device domain: {dom:?}"),
        }

        // 2. When `DeviceStepper` shares an existing ledger into `PooledSessions`, initial adoption
        //    happens once without double-counting across the wrapper boundary.
        let mut fake_dev = Fake::new(false);
        fake_dev.total_bytes = Some(cap);
        fake_dev.free_bytes = Some(12 * GIB);
        fake_dev.per_session_fixed_bytes = 16 * MIB;
        fake_dev.per_cell_bytes = 4 * 1024;
        let existing_ledger = Arc::new(ResourceLedger::discrete_with_device_snapshot(
            cap,
            12 * GIB,
            0,
            64 * GIB,
        ));
        fake_dev.adopt_initial_ledger(&existing_ledger);
        PartHost::bind_resource_ledger(&mut fake_dev, &existing_ledger);
        let adopt_before = fake_dev.adopt_calls.get();
        let ext_after_adopt = existing_ledger
            .snapshot()
            .domain(PhysicalMemoryDomain::DiscreteDevice)
            .external_usage_bytes;
        assert_eq!(
            existing_ledger
                .snapshot()
                .domain(PhysicalMemoryDomain::DiscreteDevice)
                .committed_physical_bytes(),
            12 * GIB,
            "adopt_initial_ledger must preserve initial 12 GiB used snapshot"
        );
        let (engine2, s_shared) = PooledSessions::new(fake_dev, DecodeSession::default(), 4, false)
            .expect("shared ledger");
        assert!(Arc::ptr_eq(&engine2.ledger, &existing_ledger));
        assert_eq!(
            engine2.step.adopt_calls.get(),
            adopt_before,
            "PooledSessions must not re-run adopt_initial_ledger when host already owns a ledger"
        );
        assert_eq!(
            engine2
                .ledger
                .snapshot()
                .domain(PhysicalMemoryDomain::DiscreteDevice)
                .external_usage_bytes,
            ext_after_adopt
        );

        // 3. Deterministic unified-memory shared ledger (runs on both discrete and unified hosts):
        //    adopting 64 MiB reclassifies out of external_usage without double-counting.
        let u_facts = HostFacts::from_unified(36 * GIB).with_process_resident(2 * GIB);
        let u_ledger = Arc::new(ResourceLedger::from_production_topology(
            ProductionLedgerTopology::Unified {
                facts: &u_facts,
                dynamic_available_bytes: Some(24 * GIB),
                working_set_ceiling_bytes: Some(cap),
                accelerator_static_reserve_bytes: 0,
            },
        ));
        let u_before = u_ledger
            .snapshot()
            .domain(PhysicalMemoryDomain::UnifiedMemory);
        assert_eq!(u_before.external_usage_bytes, 10 * GIB);
        let base_committed = u_before.committed_physical_bytes();

        let mut fake_u = Fake::new(false);
        fake_u.total_bytes = Some(cap);
        fake_u.free_bytes = Some(14 * GIB);
        fake_u.per_session_fixed_bytes = 64 * MIB;
        fake_u.per_cell_bytes = 0;
        fake_u.adopt_initial_ledger(&u_ledger);
        PartHost::bind_resource_ledger(&mut fake_u, &u_ledger);
        let u_after = u_ledger
            .snapshot()
            .domain(PhysicalMemoryDomain::UnifiedMemory);
        assert_eq!(u_after.external_usage_bytes, 10 * GIB - 64 * MIB);
        assert_eq!(
            u_after.committed_physical_bytes(),
            base_committed,
            "unified adopt_initial_ledger must not double-count shared physical RAM"
        );

        let (mut engine3, s_unified) =
            PooledSessions::new(fake_u, DecodeSession::default(), 4, false)
                .expect("unified shared ledger");
        assert!(Arc::ptr_eq(&engine3.ledger, &u_ledger));
        assert_eq!(engine3.step.adopt_calls.get(), 1);
        let u_snap = engine3.ledger.snapshot();
        let u_kv = u_snap.category(
            PhysicalMemoryDomain::UnifiedMemory,
            ResourceCategory::GlobalKv,
        );
        let u_rec = u_snap.category(
            PhysicalMemoryDomain::UnifiedMemory,
            ResourceCategory::RecurrentState,
        );
        let u_dev = u_snap.domain(PhysicalMemoryDomain::UnifiedMemory);
        assert_eq!(u_kv.backed_bytes, 0);
        assert_eq!(u_rec.backed_bytes, 2 * 64 * MIB);
        assert_eq!(u_dev.external_usage_bytes, 10 * GIB - 64 * MIB);
        assert!(
            u_dev.committed_physical_bytes() <= 36 * GIB,
            "unified pooled startup backing must stay within physical capacity: {u_dev:?}"
        );

        drop(s_unified);
        engine3.reclaim();
        drop(s_shared);
        drop(s0);
        engine.reclaim();
    }

    #[test]
    fn pooled_sessions_progressive_linear_growth_and_failure_fencing_preserve_conservation() {
        use crate::family::mem::resource_ledger::ResourceCategory;

        // 1. Linear progressive host separates logical ceiling > backed > occupied, tracks
        //    transient peak strictly during `grow_part`, and resets peak to 0 after return.
        let mut fake = fake_with_progressive_kv(65_536, false);
        fake.total_bytes = Some(24 * 1024 * 1024 * 1024);
        fake.free_bytes = Some(20 * 1024 * 1024 * 1024);
        fake.per_session_fixed_bytes = 64 * 1024;
        fake.per_cell_bytes = 256;
        let (mut engine, mut s0) =
            PooledSessions::new(fake, DecodeSession::default(), 4, false).expect("prog");
        let dom = engine.ledger.canonical_device_domain();
        let kv_start = engine
            .ledger
            .snapshot()
            .category(dom, ResourceCategory::GlobalKv);
        assert!(
            kv_start.backed_bytes < kv_start.logical_bytes,
            "initial 512-cell backing must stay below 64K logical ceiling: {kv_start:?}"
        );
        assert_eq!(kv_start.occupied_bytes, 0);
        assert_eq!(kv_start.transient_peak_bytes, 0);

        let prompt: Vec<u32> = (0..1_200u32).map(|i| (i % 19) + 3).collect();
        ExecutorOps::reset_for_request(&mut engine, &mut s0, prompt.len(), Some(8), true)
            .expect("reset");
        let kv_reset = engine
            .ledger
            .snapshot()
            .category(dom, ResourceCategory::GlobalKv);
        assert!(
            kv_reset.backed_bytes > kv_start.backed_bytes
                && kv_reset.backed_bytes < kv_reset.logical_bytes,
            "reset materialized progressive backing below logical ceiling: {kv_reset:?}"
        );
        assert_eq!(kv_reset.occupied_bytes, 0);
        ExecutorOps::prefill(&mut engine, &mut s0, &prompt).expect("prefill");
        let kv_grown = engine
            .ledger
            .snapshot()
            .category(dom, ResourceCategory::GlobalKv);
        assert!(kv_grown.occupied_bytes > 0 && kv_grown.occupied_bytes < kv_grown.backed_bytes);
        assert!(kv_grown.backed_bytes < kv_grown.logical_bytes);
        assert_eq!(kv_grown.transient_peak_bytes, 0);
        engine.make_room(&s0, 3_072).expect("grow_part succeeds");
        assert!(
            engine
                .step
                .observed_transient_peaks
                .iter()
                .any(|&(kv_peak, _)| kv_peak > 0),
            "TransientResizeGuard must report non-zero KV peak while grow_part executes"
        );
        assert_eq!(
            engine
                .ledger
                .snapshot()
                .category(dom, ResourceCategory::GlobalKv)
                .transient_peak_bytes,
            0
        );

        // 2. Failed grow_part + failed sync_for_reclaim fence rollback: transient_peak clears back
        //    to 0 on failed grow, and warm_idle/part backing stays retained until fence succeeds.
        let prev_peaks = engine.step.observed_transient_peaks.len();
        let backed_before_fail_grow = engine
            .ledger
            .snapshot()
            .category(dom, ResourceCategory::GlobalKv)
            .backed_bytes;
        engine.step.fail_grow = true;
        assert!(engine.make_room(&s0, 4_000).is_err());
        assert!(
            engine.step.observed_transient_peaks.len() > prev_peaks
                && engine
                    .step
                    .observed_transient_peaks
                    .last()
                    .is_some_and(|&(kv_p, _)| kv_p > 0),
            "failed grow_part must have elevated transient_peak_bytes while attempting allocation"
        );
        let after_fail = engine
            .ledger
            .snapshot()
            .category(dom, ResourceCategory::GlobalKv);
        assert_eq!(
            after_fail.transient_peak_bytes, 0,
            "failed grow_part must clear transient_peak_bytes via RAII Drop"
        );
        assert_eq!(after_fail.backed_bytes, backed_before_fail_grow);
        engine.step.fail_grow = false;

        // Fence failure on async H2D abort retains backing in GlobalKv until sync_for_reclaim passes.
        let mut fake2 = fake_with_progressive_kv(65_536, false);
        fake2.coalesce_qualified = true;
        fake2.per_session_fixed_bytes = 64 * 1024;
        fake2.per_cell_bytes = 256;
        let tel = Arc::new(SessionParkTelemetry::default());
        tel.set_policy(crate::family::session_park::SessionParkPolicy {
            mode: Some(crate::family::session_park::SessionParkMode::Auto),
            low_watermark_pct: 70,
            high_watermark_pct: 85,
            idle_timeout_ms: 60_000,
        });
        fake2.parking_armed = true;
        fake2.telemetry = Some(tel);
        fake2.async_h2d_report = Some(crate::sched::job::PrefixReport {
            entries: 1,
            bytes: 16 * 1024 * 1024,
            hit: crate::sched::job::PrefixHit::Tip,
            uncached_shared: 0,
            tier: crate::sched::job::PrefixTier::default(),
            ..crate::sched::job::PrefixReport::default()
        });
        let (mut eng2, mut lead) =
            PooledSessions::new(fake2, DecodeSession::default(), 4, false).expect("eng2");
        let dom2 = eng2.ledger.canonical_device_domain();
        let p2k: Vec<u32> = (0..1_024u32).map(|i| (i % 23) + 5).collect();
        ExecutorOps::reset_for_request(&mut eng2, &mut lead, p2k.len() + 8, Some(8), true).unwrap();
        ExecutorOps::prefill(&mut eng2, &mut lead, &p2k).unwrap();
        assert!(
            ExecutorOps::save_prefix(
                &mut eng2,
                &lead,
                &p2k,
                crate::family::session::SaveKind::Tip
            )
            .unwrap()
        );
        let mut follower = eng2.new_session().unwrap();
        let mut full = p2k.clone();
        full.push(999);
        assert!(
            ExecutorOps::begin_async_h2d_restore(&mut eng2, &mut follower, &full, Some(p2k.len()))
                .unwrap()
                .is_some()
        );
        let backed_while_active = eng2
            .ledger
            .snapshot()
            .category(dom2, ResourceCategory::GlobalKv)
            .backed_bytes;
        eng2.step.fail_sync_for_reclaim = true;
        ExecutorOps::abort_async_h2d_restore(&mut eng2, &mut follower);
        assert_eq!(
            eng2.ledger
                .snapshot()
                .category(dom2, ResourceCategory::GlobalKv)
                .backed_bytes,
            backed_while_active,
            "physical backing in GlobalKv must remain accounted while sync_for_reclaim fence fails"
        );
        eng2.step.fail_sync_for_reclaim = false;
        ExecutorOps::abort_async_h2d_restore(&mut eng2, &mut follower);
        let backed_after_fence = eng2
            .ledger
            .snapshot()
            .category(dom2, ResourceCategory::GlobalKv)
            .backed_bytes;
        assert!(
            backed_after_fence < backed_while_active,
            "physical backing must release once transfer/reader fence succeeds"
        );
        let mut parked = eng2.new_session().unwrap();
        let park_prompt: Vec<u32> = (0..640u32).map(|i| (i % 17) + 11).collect();
        ExecutorOps::reset_for_request(&mut eng2, &mut parked, park_prompt.len(), Some(8), false)
            .unwrap();
        ExecutorOps::prefill(&mut eng2, &mut parked, &park_prompt).unwrap();
        eng2.park_idle_session(
            &mut parked,
            crate::family::session_park::ParkReason::IdleTurnEnd,
            &std::sync::atomic::AtomicBool::new(false),
        )
        .unwrap();
        assert!(eng2.warm_idle_len() > 0);
        let idle_m = eng2
            .ledger
            .snapshot()
            .category(dom2, ResourceCategory::GlobalKv);
        assert!(idle_m.reclaimable_bytes > 0);
        let mut deferred = eng2.new_session().unwrap();
        ExecutorOps::reset_for_request(&mut eng2, &mut deferred, 1_200, Some(8), true).unwrap();
        let pending_m = eng2
            .ledger
            .snapshot()
            .category(dom2, ResourceCategory::GlobalKv);
        assert!(pending_m.outstanding_credits > 0);
        drop(deferred);
        drop(parked);
        drop(follower);
        drop(lead);
        drop(s0);
        eng2.reclaim();
        engine.reclaim();
    }

    #[test]
    fn slice2b_lifecycle_trace_events_emit_only_allowlisted_fields() {
        use std::sync::{Arc, Mutex};
        use tracing::field::{Field, Visit};
        use tracing_subscriber::layer::{Context, Layer, SubscriberExt};

        const ALLOWLIST: &[&str] = &[
            "message",
            "operation",
            "family",
            "resource",
            "strategy",
            "cells",
            "bytes",
            "outcome",
            "reason",
            "stage",
            "attempt",
            "held_cells",
            "missing_part",
            "elapsed_us",
            "expert_us",
            "idle_kv_us",
            "kv_us",
            "ask_us",
            "reclaim_us",
        ];

        type CapturedEvents = Arc<Mutex<Vec<(String, Vec<String>)>>>;

        #[derive(Clone, Default)]
        struct CaptureLayer {
            events: CapturedEvents,
        }

        struct FieldCollector {
            op: String,
            keys: Vec<String>,
        }

        impl Visit for FieldCollector {
            fn record_debug(&mut self, field: &Field, value: &dyn std::fmt::Debug) {
                if field.name() == "operation" {
                    self.op = format!("{value:?}").trim_matches('"').to_string();
                }
                self.keys.push(field.name().to_string());
            }

            fn record_str(&mut self, field: &Field, value: &str) {
                if field.name() == "operation" {
                    self.op = value.to_string();
                }
                self.keys.push(field.name().to_string());
            }
        }

        impl<S: tracing::Subscriber> Layer<S> for CaptureLayer {
            fn on_event(&self, event: &tracing::Event<'_>, _ctx: Context<'_, S>) {
                let mut collector = FieldCollector {
                    op: String::new(),
                    keys: Vec::new(),
                };
                event.record(&mut collector);
                if !collector.op.is_empty() {
                    self.events
                        .lock()
                        .unwrap()
                        .push((collector.op, collector.keys));
                }
            }
        }

        let layer = CaptureLayer::default();
        let captured = Arc::clone(&layer.events);
        let subscriber = tracing_subscriber::registry().with(layer);
        // Keep a second live `Dispatch` so `tracing_core`'s `Dispatchers::has_just_one` stays
        // `false`; otherwise parallel test threads running under `NoSubscriber` can register a
        // callsite via `Rebuilder::JustOne` and cache `Interest::never()` while this scoped
        // subscriber is active.
        let _keep_multi_dispatch = tracing::Dispatch::new(tracing_subscriber::registry());
        let dispatch = tracing::Dispatch::new(subscriber);

        tracing::dispatcher::with_default(&dispatch, || {
            tracing::callsite::rebuild_interest_cache();
            // 1. Fixed-pool demand eviction + calm restore.
            let mut fake = Fake::new(false);
            fake.running.cells = 4096;
            fake.evict_max_cells = 4096;
            let (mut engine, mut s0) =
                PooledSessions::new(fake, DecodeSession::default(), 2, false).expect("engine");
            let mut s1 = ExecutorOps::new_session(&mut engine).unwrap();
            ExecutorOps::reset_for_request(&mut engine, &mut s0, 2048, Some(1024), false).unwrap();
            ExecutorOps::reset_for_request(&mut engine, &mut s1, 2048, Some(1024), false).unwrap();
            assert!(
                engine.step.evicted_cells > 0,
                "fixed-pool overflow must trigger demand-driven expert eviction"
            );
            drop(s0);
            drop(s1);
            engine.reclaim();
            engine.set_moe_restore_cooldown(Duration::ZERO);
            engine.moe_calm_since.set(Some(Instant::now()));
            engine.maybe_restore_experts_on_slack();
            assert_eq!(engine.step.evicted_cells, 0);

            // 2. Progressive KV expansion + bidirectional physical contraction.
            let mut pfake = fake_with_progressive_kv(131_072, false);
            pfake.evict_max_cells = 32_768;
            let (mut peng, mut ps0) =
                PooledSessions::new(pfake, DecodeSession::default(), 4, false).expect("pengine");
            ExecutorOps::reset_for_request(&mut peng, &mut ps0, 50_000, Some(64), false).unwrap();
            drop(ps0);
            peng.reclaim();
            ExecutorOps::background_step(&mut peng);
        });

        let events = captured.lock().unwrap();
        assert!(
            events.iter().any(|(op, _)| op == "moe_expert_evict"),
            "expected moe_expert_evict trace event, saw {events:?}"
        );
        assert!(
            events.iter().any(|(op, _)| op == "moe_expert_restore"),
            "expected moe_expert_restore trace event, saw {events:?}"
        );
        assert!(
            events.iter().any(|(op, _)| op == "progressive_kv_contract"),
            "expected progressive_kv_contract trace event, saw {events:?}"
        );
        for (op, keys) in events.iter() {
            for key in keys {
                assert!(
                    ALLOWLIST.contains(&key.as_str()),
                    "trace event {op} emitted non-allowlisted field {key:?}"
                );
            }
        }
    }

    #[test]
    fn infeasible_policy_deferred_and_resource_constrained_reclaim_avoid_graph_invalidation() {
        if !crate::test_support::enter_without_host_ledger(
            "family::pooled_sessions::tests::infeasible_policy_deferred_and_resource_constrained_reclaim_avoid_graph_invalidation",
        ) {
            return;
        }
        use crate::family::mem::moe_evict::{
            EvictPlanReason, MigrationInfeasibility, ReclaimDisposition,
        };
        use crate::family::mem::resource_ledger::{
            PhysicalMemoryDomain, ResourceCategory, ResourceOwnerKind,
        };
        use std::sync::{Arc, Mutex};
        use tracing::field::{Field, Visit};
        use tracing_subscriber::layer::{Context, Layer, SubscriberExt};

        #[derive(Clone, Default)]
        struct OutcomeLayer {
            events: Arc<Mutex<Vec<(String, String, String)>>>,
        }

        struct OutcomeVisitor {
            op: String,
            outcome: String,
            reason: String,
        }

        impl Visit for OutcomeVisitor {
            fn record_debug(&mut self, field: &Field, value: &dyn std::fmt::Debug) {
                let text = format!("{value:?}").trim_matches('"').to_string();
                match field.name() {
                    "operation" => self.op = text,
                    "outcome" => self.outcome = text,
                    "reason" => self.reason = text,
                    _ => {}
                }
            }

            fn record_str(&mut self, field: &Field, value: &str) {
                match field.name() {
                    "operation" => self.op = value.to_string(),
                    "outcome" => self.outcome = value.to_string(),
                    "reason" => self.reason = value.to_string(),
                    _ => {}
                }
            }
        }

        impl<S: tracing::Subscriber> Layer<S> for OutcomeLayer {
            fn on_event(&self, event: &tracing::Event<'_>, _ctx: Context<'_, S>) {
                let mut v = OutcomeVisitor {
                    op: String::new(),
                    outcome: String::new(),
                    reason: String::new(),
                };
                event.record(&mut v);
                if v.op == "moe_expert_evict" {
                    self.events
                        .lock()
                        .unwrap()
                        .push((v.op, v.outcome, v.reason));
                }
            }
        }

        let layer = OutcomeLayer::default();
        let captured = Arc::clone(&layer.events);
        let subscriber = tracing_subscriber::registry().with(layer);
        let _keep_multi_dispatch = tracing::Dispatch::new(tracing_subscriber::registry());
        let dispatch = tracing::Dispatch::new(subscriber);

        tracing::dispatcher::with_default(&dispatch, || {
            tracing::callsite::rebuild_interest_cache();
            let mut fake = fake_with_progressive_kv(131_072, false);
            fake.total_bytes = Some(8 << 30);
            fake.free_bytes = Some(420 << 20);
            fake.evict_max_cells = 32_768;
            fake.per_cell_bytes = 10_880;
            let (mut eng, s0) =
                PooledSessions::new(fake, DecodeSession::default(), 4, false).expect("engine");
            // Reserve 48 MiB under an unrelated peer owner to verify protected commitments flow
            // straight into `assess_reclaim_for_demand`.
            let peer = eng.ledger.register_owner(ResourceOwnerKind::Engine, "peer");
            let _peer_res = eng
                .ledger
                .try_reserve(
                    peer,
                    PhysicalMemoryDomain::DiscreteDevice,
                    ResourceCategory::ExecutionWorkspace,
                    48 << 20,
                )
                .expect("peer reserve");

            let before_inv = eng.step.running.graph_invalidations;

            // 1. Infeasible reclamation -> zero graph invalidation, distinct outcome/reason.
            eng.step.reclaim_disposition_override = Some(ReclaimDisposition::InfeasibleReclaim(
                MigrationInfeasibility::LowVramShrinkDisabled {
                    layer: 0,
                    available_bytes: 360 << 20,
                    fast_d2d_required_bytes: 388 << 20,
                },
            ));
            eng.reclaim_idle_for_demand_with_credit(32_768, 350 << 20, 0)
                .expect("infeasible reclaim must not error");
            assert_eq!(
                eng.step.running.graph_invalidations, before_inv,
                "infeasible reclaim must NEVER invalidate CUDA graphs"
            );
            assert_eq!(
                eng.step.last_assessed_protected.get(),
                Some(48 << 20),
                "protected ResourceLedger commitments must be forwarded into feasibility assessment"
            );

            // 2. Policy-selected deferral (WarmupHold) -> zero graph invalidation.
            eng.step.reclaim_disposition_override = Some(ReclaimDisposition::PolicyDeferred {
                reason: EvictPlanReason::WarmupHold,
            });
            eng.reclaim_idle_for_demand_with_credit(32_768, 350 << 20, 0)
                .expect("policy deferral must not error");
            assert_eq!(eng.step.running.graph_invalidations, before_inv);

            // 3. Resource-constrained admission (0 reclaimable experts) -> zero graph invalidation.
            eng.step.reclaim_disposition_override = None;
            eng.step.evict_max_cells = 0;
            eng.reclaim_idle_for_demand_with_credit(32_768, 350 << 20, 0)
                .expect("exhausted reclaimable capacity must not error");
            assert_eq!(eng.step.running.graph_invalidations, before_inv);

            // 4. Zero capacity from quarantine must retain its specific reason before planning.
            eng.step.last_assessed_protected.set(None);
            eng.step.reclaim_disposition_override = Some(ReclaimDisposition::ResourceConstrained {
                reason: MigrationInfeasibility::BackingQuarantined.reason_str(),
            });
            eng.reclaim_idle_for_demand_with_credit(32_768, 350 << 20, 0)
                .expect("quarantined capacity must not error");
            assert_eq!(eng.step.last_assessed_protected.get(), None);
            assert_eq!(eng.step.running.graph_invalidations, before_inv);

            drop(s0);
        });

        let events = captured.lock().unwrap();
        assert!(
            events.iter().any(|(_, out, reason)| {
                out == "infeasible_reclaim" && reason == "low_vram_shrink_disabled"
            }),
            "expected infeasible_reclaim/low_vram_shrink_disabled trace event, saw {events:?}"
        );
        assert!(
            events
                .iter()
                .any(|(_, out, reason)| out == "policy_deferred" && reason == "warmup_hold"),
            "expected policy_deferred/warmup_hold trace event, saw {events:?}"
        );
        assert!(
            events.iter().any(|(_, out, reason)| {
                out == "resource_constrained" && reason == "no_reclaimable_experts"
            }),
            "expected resource_constrained/no_reclaimable_experts trace event, saw {events:?}"
        );
        assert!(
            events.iter().any(|(_, out, reason)| {
                out == "resource_constrained" && reason == "expert_backing_quarantined"
            }),
            "expected resource_constrained/expert_backing_quarantined trace event, saw {events:?}"
        );
    }

    #[test]
    fn resize_for_request_failure_rolls_back_recurrent_credit_without_refcell_panic() {
        // Regression for RefCell temporary-lifetime double-borrow when `lease.resize_for` fails
        // while `needs_recurrent_credit == true` (observed under concurrent non-CoW pressure).
        let mut fake = Fake::new(false);
        fake.running.cells = 32_768;
        fake.per_session_fixed_bytes = 65_863_680;
        fake.per_cell_bytes = 10_880;
        fake.dynamic_recurrent_backed = Some(1);
        let (mut eng, mut s0) =
            PooledSessions::new(fake, DecodeSession::default(), 4, false).expect("engine");
        // Hold half the pool in s0 so a second concurrent session can be created, acquire a
        // dynamic recurrent credit (6,054 cells), and then fail `lease.resize_for` on a request
        // larger than remaining free cells (hitting the rollback path at resize_for_request).
        eng.resize_for_request(&mut s0, 16_384, 16_384)
            .expect("s0 holds 16384 of 32768 cells");
        let mut s1 = eng.new_session().expect("s1 admitted");
        {
            let mut inner = s1.slot.inner.borrow_mut();
            inner.part = None;
            inner.recurrent_credit = None;
            inner.lease.resize(0);
        }
        eng.rebalance_recurrent_credits();
        let err = eng
            .resize_for_request(&mut s1, 20_480, 20_480)
            .expect_err("oversized concurrent request must return Err cleanly without panic");
        assert!(
            matches!(err, EngError::MemoryPlan(_)),
            "expected MemoryPlan error, got {err:?}"
        );
        assert!(
            s1.slot.inner.borrow().recurrent_credit.is_none(),
            "failed resize_for_request must release acquired recurrent_credit cleanly"
        );
    }

    #[test]
    fn warm_idle_reclaims_for_cow_block_shortage_even_with_plentiful_cells_and_vram() {
        let tel = Arc::new(SessionParkTelemetry::default());
        tel.set_policy(crate::family::session_park::SessionParkPolicy {
            mode: Some(SessionParkMode::Auto),
            low_watermark_pct: 70,
            high_watermark_pct: 85,
            idle_timeout_ms: 60_000,
        });
        let mut fake = Fake::new(false);
        fake.running.cells = 16_384;
        fake.free_bytes = Some(4 << 30);
        fake.parking_armed = true;
        fake.anchoring_armed = true;
        fake.telemetry = Some(Arc::clone(&tel));
        let (mut eng, mut s0) =
            PooledSessions::new(fake, DecodeSession::default(), 4, false).expect("engine");
        let mut s1 = eng.new_session().expect("s1");
        let s2 = eng.new_session().expect("s2");
        let cancel = AtomicBool::new(false);
        eng.park_idle_session(&mut s0, ParkReason::IdleTurnEnd, &cancel)
            .expect("park s0 into warm_idle");
        eng.park_idle_session(&mut s1, ParkReason::IdleTurnEnd, &cancel)
            .expect("park s1 into warm_idle");
        assert_eq!(eng.warm_idle.len(), 2);

        // Simulate a 20-block unified CoW+dormant pool (target=10 hot blocks/session, bt=128)
        // where the two warm_idle sessions hold 13 blocks (leaving only 7 available < 8 needed
        // for a 1024-token prefill piece), even though logical cells and VRAM are abundant.
        eng.step.cow_block_headroom = Some((7, 10, 128));
        eng.step.cow_blocks_freed_per_reclaim = 6;

        // Requesting 1024 tokens (8 blocks) when avail=7 must evict exactly ONE warm_idle
        // session (freeing 6 blocks -> avail=13 >= 8) and preserve the newer warm_idle session.
        eng.reclaim_idle_for_cow_tokens(1024, 0)
            .expect("reclaim for CoW block shortage");
        assert_eq!(
            eng.step.cow_block_headroom,
            Some((13, 10, 128)),
            "reclaim must free physical CoW blocks until avail >= need"
        );
        assert_eq!(
            eng.warm_idle.len(),
            1,
            "must stop evicting warm_idle once CoW block headroom is satisfied"
        );

        // Calling again when avail=13 >= target=10 must NOT over-evict the remaining warm_idle.
        eng.reclaim_idle_for_cow_tokens(4096, 0)
            .expect("sufficient CoW headroom must be a no-op");
        assert_eq!(eng.warm_idle.len(), 1);
        drop(s2);
    }

    #[test]
    fn cow_block_reclaim_does_not_over_evict_warm_idle_when_logical_pool_free_is_zero() {
        let tel = Arc::new(SessionParkTelemetry::default());
        tel.set_policy(crate::family::session_park::SessionParkPolicy {
            mode: Some(SessionParkMode::Auto),
            low_watermark_pct: 70,
            high_watermark_pct: 85,
            idle_timeout_ms: 60_000,
        });
        let total_cells = INITIAL_CELLS * 3;
        let mut fake = Fake::new(false);
        fake.running.cells = total_cells;
        fake.free_bytes = Some(4 << 30);
        fake.parking_armed = true;
        fake.anchoring_armed = true;
        fake.telemetry = Some(Arc::clone(&tel));
        let (mut eng, s0) =
            PooledSessions::new(fake, DecodeSession::default(), 4, false).expect("engine");
        drop(s0);
        // Park s1 and s2 while utilization is 66.7% (< 85% high watermark) so both stay warm_idle.
        let mut s1 = eng.new_session().expect("s1");
        let mut s2 = eng.new_session().expect("s2");
        let cancel = AtomicBool::new(false);
        eng.park_idle_session(&mut s1, ParkReason::IdleTurnEnd, &cancel)
            .expect("park s1 into warm_idle");
        eng.park_idle_session(&mut s2, ParkReason::IdleTurnEnd, &cancel)
            .expect("park s2 into warm_idle");
        // Occupy all remaining free logical cells (`pool.free() == 0`, 100% > high_watermark_pct).
        let free_now = eng.pool.free();
        assert!(free_now > 0);
        let active_lease = eng
            .pool
            .lease_for(free_now, total_cells)
            .expect("lease remaining pool cells");
        assert_eq!(eng.pool.free(), 0);
        assert_eq!(eng.warm_idle.len(), 2);

        // CoW block shortage (avail=7 < 8): must evict ONLY 1 warm_idle session (avail -> 13),
        // NOT drain the second warm_idle session due to `pool.free() == 0` or `pressure_gate`.
        eng.step.cow_block_headroom = Some((7, 10, 128));
        eng.step.cow_blocks_freed_per_reclaim = 6;
        eng.reclaim_idle_for_cow_tokens(1024, 0)
            .expect("CoW-only reclaim with pool.free() == 0");
        assert_eq!(eng.step.cow_block_headroom, Some((13, 10, 128)));
        assert_eq!(
            eng.warm_idle.len(),
            1,
            "CoW-only reclaim must not over-evict warm_idle due to logical pool.free()==0 or pressure_gate"
        );
        drop(active_lease);
    }

    #[test]
    fn pooled_cell_pool_total_uses_backed_cow_slab_capacity() {
        use crate::family::mem::resource_ledger::PooledKvBackingSummary;

        let linear = PooledKvBackingSummary::LinearPerPart {
            fixed_bytes_per_part: 64,
            bytes_per_cell: 1024,
        };
        assert_eq!(pooled_cell_pool_total(32_768, &linear), 32_768);

        let cow_unbacked = PooledKvBackingSummary::PagedCowPool {
            fixed_bytes_per_part: 64,
            bytes_per_block: 1024,
            block_tokens: 128,
            slab_backed_bytes: 0,
            usable_blocks: 1024,
            in_use_blocks: 0,
            shared_blocks: 0,
            logical_ref_blocks: 0,
            evictable_blocks: 0,
            pending_unpin_blocks: 0,
            reserved_private_blocks: 0,
            transient_cow_blocks: 0,
            active_owner_blocks: None,
            dormant_owner_blocks: None,
            owner_live_blocks: None,
            cache_only_blocks: None,
        };
        assert_eq!(pooled_cell_pool_total(32_768, &cow_unbacked), 32_768);

        let cow_backed = PooledKvBackingSummary::PagedCowPool {
            fixed_bytes_per_part: 64,
            bytes_per_block: 1_392_640,
            block_tokens: 128,
            slab_backed_bytes: 1_427_456_000,
            usable_blocks: 1024,
            in_use_blocks: 193,
            shared_blocks: 189,
            logical_ref_blocks: 760,
            evictable_blocks: 0,
            pending_unpin_blocks: 0,
            reserved_private_blocks: 0,
            transient_cow_blocks: 0,
            active_owner_blocks: None,
            dormant_owner_blocks: None,
            owner_live_blocks: None,
            cache_only_blocks: None,
        };
        assert_eq!(pooled_cell_pool_total(32_768, &cow_backed), 131_072);
        assert_eq!(pooled_cell_pool_total(262_144, &cow_backed), 262_144);
    }

    #[test]
    fn progressive_growth_and_contraction_update_ceiling_when_cow_pool_is_larger() {
        let mut fake = fake_with_progressive_kv(65_536, false);
        fake.kv_summary_override = Some(
            crate::family::mem::resource_ledger::PooledKvBackingSummary::PagedCowPool {
                fixed_bytes_per_part: 64,
                bytes_per_block: 1_392_640,
                block_tokens: 128,
                slab_backed_bytes: 1_427_456_000,
                usable_blocks: 1024,
                in_use_blocks: 0,
                shared_blocks: 0,
                logical_ref_blocks: 0,
                evictable_blocks: 0,
                pending_unpin_blocks: 0,
                reserved_private_blocks: 0,
                transient_cow_blocks: 0,
                active_owner_blocks: None,
                dormant_owner_blocks: None,
                owner_live_blocks: None,
                cache_only_blocks: None,
            },
        );
        let (mut eng, _s0) =
            PooledSessions::new(fake, DecodeSession::default(), 2, false).expect("engine");
        assert_eq!(eng.pool.total(), 131_072);
        let initial_ceiling = eng.ceiling;
        let growth = KvGrowthStep {
            old_physical_tokens: initial_ceiling,
            new_physical_tokens: 32_768,
            new_kv_bytes: 0,
            added_kv_bytes: 0,
            new_expert_budget_bytes: u64::MAX,
            saved_vs_fixed_bytes: 0,
            cache_slots_reclaimed: 0,
            whole_layers_demoted: 0,
        };
        eng.apply_progressive_growth_step(Some(growth))
            .expect("grow ceiling inside larger CoW pool");
        assert_eq!(eng.pool.total(), 131_072);
        assert_eq!(eng.ceiling, 32_768.max(initial_ceiling));
    }

    #[test]
    fn pooled_sessions_and_row_step_forward_prefill_piece_and_prefix_store_active() {
        let mut fake = Fake::new(false);
        fake.stepper_prefill_piece_override = Some(1024);
        fake.prefix_store_active_override = Some(false);
        assert_eq!(RowStep(&mut fake).stepper_prefill_piece(), Some(1024));
        let (mut eng, _s0) =
            PooledSessions::new(fake, DecodeSession::default(), 2, false).expect("engine");
        assert!(!eng.prefix_store_active());
        eng.step.prefix_store_active_override = Some(true);
        assert!(eng.prefix_store_active());
        assert_eq!(RowStep(&mut eng.step).stepper_prefill_piece(), Some(1024));
    }

    #[test]
    fn pooled_sessions_refusal_reports_dflash2_and_env_disable_reasons() {
        assert_eq!(
            pooled_sessions_refusal(Some(8), true, true),
            Some(PooledSessionsRefusal::Dflash2Active)
        );
        assert_eq!(
            pooled_sessions_refusal(Some(8), false, true),
            Some(PooledSessionsRefusal::Dflash2Active)
        );
        assert_eq!(
            pooled_sessions_refusal(Some(8), false, false),
            Some(PooledSessionsRefusal::EnvDisabled)
        );
        assert_eq!(pooled_sessions_refusal(Some(8), true, false), None);
        assert_eq!(pooled_sessions_refusal(Some(1), false, true), None);
        assert_eq!(pooled_sessions_refusal(None, false, true), None);
        assert!(
            PooledSessionsRefusal::Dflash2Active
                .reason()
                .contains("dflash2")
        );
        assert!(
            PooledSessionsRefusal::EnvDisabled
                .reason()
                .contains("FIFI_STEP_POOLED_SESSIONS")
        );
        assert_eq!(
            resolve_pooled_sessions_with_notice(Some(8), true, false),
            Some(8)
        );
        assert_eq!(
            resolve_pooled_sessions_with_notice(Some(8), true, true),
            None
        );
        assert_eq!(
            resolve_pooled_sessions_with_notice(Some(8), false, false),
            None
        );
        assert_eq!(
            resolve_pooled_sessions_with_notice(Some(1), true, false),
            None
        );
        assert_eq!(resolve_pooled_sessions_with_notice(None, true, true), None);
    }

    #[test]
    fn pooled_sessions_refusal_notice_formats_unbounded_and_explicit_targets() {
        let auto_pooled = format_pooled_sessions_refusal_notice(
            Some(crate::family::seq_plan::GLOBAL_SESSION_TARGET),
            PooledSessionsRefusal::Dflash2Active,
        )
        .expect("auto-pooled DFlash-2 refusal emits notice");
        assert!(auto_pooled.contains("pooling=auto"));
        assert!(!auto_pooled.contains("requested max_seqs="));
        assert!(auto_pooled.contains("dflash2"));

        let explicit =
            format_pooled_sessions_refusal_notice(Some(8), PooledSessionsRefusal::Dflash2Active)
                .expect("explicit DFlash-2 refusal emits notice");
        assert!(explicit.contains("requested max_seqs=8"));
        assert!(explicit.contains("dflash2"));

        for inactive in [Some(0), Some(1), None] {
            assert_eq!(
                format_pooled_sessions_refusal_notice(
                    inactive,
                    PooledSessionsRefusal::Dflash2Active
                ),
                None
            );
        }
        assert_eq!(
            format_pooled_sessions_refusal_notice(Some(8), PooledSessionsRefusal::EnvDisabled),
            None
        );
        assert_eq!(
            resolve_pooled_sessions_with_notice(Some(0), true, false),
            None
        );
        assert_eq!(
            resolve_pooled_sessions_with_notice(Some(8), false, true),
            None
        );
    }

    #[test]
    fn pooled_sessions_speculation_refusal_formats_and_resolves() {
        assert_eq!(
            PooledSessionsRefusal::SpeculationActive.reason(),
            "speculative decoding is active"
        );
        let msg = format_pooled_sessions_refusal_notice(
            Some(crate::family::seq_plan::GLOBAL_SESSION_TARGET),
            PooledSessionsRefusal::SpeculationActive,
        )
        .expect("auto-pooled speculation refusal emits notice");
        assert!(msg.contains("pooling=auto"));
        assert!(!msg.contains("requested max_seqs="));
        assert!(msg.contains("reason=speculative decoding is active"));
        assert!(msg.contains("Running single-session executor."));

        for inactive in [Some(0), Some(1), None] {
            assert_eq!(
                format_pooled_sessions_refusal_notice(
                    inactive,
                    PooledSessionsRefusal::SpeculationActive
                ),
                None
            );
        }

        assert!(!resolve_pooled_with_speculation_notice(true, true));
        assert!(resolve_pooled_with_speculation_notice(true, false));
        assert!(!resolve_pooled_with_speculation_notice(false, true));
        assert!(!resolve_pooled_with_speculation_notice(false, false));
    }

    #[test]
    fn row_step_forwards_embed_rows() {
        let mut fake = Fake::new(false);
        assert!(!RowStep(&mut fake).supports_embed_rows());
        assert!(matches!(
            RowStep(&mut fake).feed_embed_rows(&[1.0, 2.0], 2),
            Err(EngError::BadRequest(_))
        ));
        fake.embed_rows_supported = true;
        assert!(RowStep(&mut fake).supports_embed_rows());
        RowStep(&mut fake)
            .feed_embed_rows(&[1.0, 2.0, 3.0, 4.0], 2)
            .expect("RowStep feed_embed_rows");
        assert_eq!(fake.embed_row_calls, vec![(4, 2)]);
        assert_eq!(fake.running.fed, 2);
    }

    #[test]
    fn pooled_sessions_forwards_residency_and_report_metadata() {
        let mut fake = Fake::new(false);
        let bank = crate::sched::job::PrefillBankReport {
            passes: 4,
            misses: 2,
            ..Default::default()
        };
        let visits = crate::sched::job::LayerVisitReport {
            passes: 3,
            logical_visits: 12,
            ..Default::default()
        };
        fake.residency_degradation_override = Some("pooled-degraded".to_owned());
        fake.prefill_bank_report_override = Some(bank.clone());
        fake.layer_visit_report_override = Some(visits);
        let (pooled, _s0) =
            PooledSessions::new(fake, DecodeSession::default(), 2, true).expect("open pooled");
        assert_eq!(
            ExecutorOps::residency_degradation(&pooled).as_deref(),
            Some("pooled-degraded")
        );
        assert_eq!(
            ExecutorOps::prefill_bank_report(&pooled).as_ref(),
            Some(&bank)
        );
        assert_eq!(ExecutorOps::layer_visit_report(&pooled), Some(visits));
    }

    #[test]
    fn a_crossed_slot_aborts_its_in_flight_h2d_import_before_the_part_swaps() {
        let mut fake = Fake::new(false);
        fake.strict_h2d_swap = true;
        fake.async_h2d_report = Some(crate::sched::job::PrefixReport {
            entries: 1,
            bytes: 4096,
            hit: crate::sched::job::PrefixHit::Tip,
            uncached_shared: 0,
            tier: crate::sched::job::PrefixTier::default(),
            ..crate::sched::job::PrefixReport::default()
        });
        let (mut engine, mut leader) =
            PooledSessions::new(fake, DecodeSession::default(), 4, false).expect("engine");
        let prompt: Vec<u32> = (1..=8).collect();
        ExecutorOps::reset_for_request(&mut engine, &mut leader, prompt.len(), Some(128), true)
            .expect("leader reset");
        let mut follower = engine.new_session().expect("follower");
        let covered =
            ExecutorOps::begin_async_h2d_restore(&mut engine, &mut follower, &prompt, None)
                .expect("begin async h2d")
                .expect("covered");
        assert_eq!(covered, 7);
        assert_eq!(
            engine.step.active_h2d_owner(),
            Some(follower.slot.inner.borrow().part_id)
        );

        // A pressure demotion or park crosses the follower's slot, taking its part under the step.
        engine.activate(&follower.slot).expect("cross slot");
        assert_eq!(
            engine.step.abort_h2d_calls, 1,
            "the import must be aborted before its part crosses under the step"
        );
        assert_eq!(engine.step.active_h2d_owner(), None);
        assert!(
            matches!(
                ExecutorOps::step_async_h2d_restore(&mut engine, &mut follower, usize::MAX, true),
                Err(EngError::BadRequest(_))
            ),
            "a crossing-aborted restore must fail the step, not report done"
        );
        ExecutorOps::abort_async_h2d_restore(&mut engine, &mut follower);

        // The cancelled session no longer strands the host's single import slot.
        let mut third = engine.new_session().expect("third");
        assert!(
            ExecutorOps::begin_async_h2d_restore(&mut engine, &mut third, &prompt, None)
                .expect("third begin")
                .is_some(),
            "a later restore must not be blocked by the crossed session's import"
        );
    }
}
