//! Shared progressive KV runtime coordinator for `family::step` and `PooledSessions`.
//!
//! Connects [`ProgressiveKvArbitrator`] and [`PhaseResidencyController`] from
//! `family::mem::phase_residency` directly to shared step admission and pooled-session cell
//! leasing without introducing a duplicate planner:
//! - Startup initializes physical KV capacity at `initial_physical_tokens` (clamped to
//!   `logical_max_tokens`) so a long-context logical ceiling (`64K`, `128K`, `262K`) starts with
//!   the same expert residency budget as a short-context configuration.
//! - Reservation credits track in-flight turns and prefill chunks
//!   (`outstanding_credits = populated_tokens + committed_turn_credits`), running
//!   [`ProgressiveKvArbitrator::ensure_capacity`] before `CellPool` commits cells so expert cache
//!   contraction completes before physical KV bytes can exceed `total_arbitrable_bytes`.
//! - Optional turn-boundary hooks delegate breakeven-gated `DecodeAdaptiveCache` vs
//!   `PrefillWholeLayer` transitions to [`PhaseResidencyController`] while keeping phase budgets
//!   synchronized whenever progressive KV advances to a higher rung.

use std::collections::BTreeMap;

use crate::EngError;
#[cfg(test)]
use crate::family::mem::phase_residency::ResidencyAllocation;
use crate::family::mem::phase_residency::{
    DEFAULT_DECODE_CACHE_FRACTION, KvGrowthStep, PhaseDecision, PhaseResidencyConfig,
    PhaseResidencyController, PhaseThroughput, ProgressiveKvArbitrator, ProgressiveKvConfig,
    ResidencyGeometry, ResidencyMode, TransitionCostModel, WorkloadTurn,
};
use crate::family::mem::residency_transition::PhaseTransitionRuntime;

/// Shared expert-residency action dispatched from [`super::pooled_host::PooledStepHost`] to
/// [`super::pooled_host::PooledDeviceStep`] without exposing CUDA-only types in host traits.
#[derive(Clone, Debug)]
pub(crate) enum ExpertResidencyOp<'a> {
    EvictWholeLayers {
        deficit_bytes: u64,
    },
    PromoteWholeLayers {
        headroom_bytes: u64,
    },
    EvictSpecificLayers {
        layers: &'a [u32],
    },
    RefillCache {
        slack_bytes: u64,
    },
    ReclaimDemand {
        deficit_bytes: u64,
        pool_free_cells: usize,
        protected_commitments: u64,
        prefill_active: bool,
    },
    RestoreSlack {
        slack_bytes: u64,
        prefill_active: bool,
    },
}

/// Result returned by [`super::pooled_host::PooledDeviceStep::run_expert_residency_op`].
#[derive(Debug, Default)]
pub(crate) struct ExpertResidencyOpResult {
    pub(crate) layers: Vec<u32>,
    pub(crate) promotion: crate::family::mem::residency_transition::WholeLayerPromotionOutcome,
    pub(crate) bytes: u64,
    pub(crate) restored_slots: usize,
    pub(crate) partial_err: Option<EngError>,
}

/// Opt-in environment switch enabling progressive KV arbitration on shared `family::step` hosts.
pub(crate) const ENV_STEP_PROGRESSIVE_KV: &str = "FIFI_STEP_PROGRESSIVE_KV";
/// Optional override for initial physical KV token capacity when progressive KV is enabled.
pub(crate) const ENV_STEP_PROGRESSIVE_INITIAL_TOKENS: &str = "FIFI_STEP_PROGRESSIVE_INITIAL_TOKENS";

/// Default initial physical KV token rung (`16K` tokens, clamped to `logical_max_tokens`).
pub(crate) const DEFAULT_INITIAL_PHYSICAL_TOKENS: usize = 16_384;
/// Default physical block alignment matching 128-token block-table KV8 slabs.
pub(crate) const DEFAULT_PROGRESSIVE_BLOCK_TOKENS: usize = 128;
/// Default free-token headroom before triggering the next power-of-two KV rung.
pub(crate) const DEFAULT_GROWTH_HEADROOM_TOKENS: usize = 512;
/// Qualified host/generic fallback default for progressive KV arbitration (`false`; discrete CUDA
/// resolves automatically via [`qualified_default_step_progressive_kv_for_cuda`]).
pub(crate) const QUALIFIED_DEFAULT_STEP_PROGRESSIVE_KV: bool = false;
/// Qualified host/generic fallback default for phase residency transitions (`false`; discrete CUDA
/// with non-full-fit compacted experts resolves automatically via
/// [`qualified_default_phase_residency_for_cuda`]).
pub(crate) const QUALIFIED_DEFAULT_PHASE_RESIDENCY: bool = false;

/// Capability-driven qualified default for shared `FIFI_STEP_PROGRESSIVE_KV` on CUDA.
///
/// Discrete CUDA devices (`!integrated`) enable progressive KV automatically; integrated /
/// unified-memory CUDA remains default-off (and explicit `=1` stays fail-closed until unified
/// physical-domain `ResourceLedger` + `HostLedger` accounting is qualified).
pub(crate) const fn qualified_default_step_progressive_kv_for_cuda(integrated: bool) -> bool {
    !integrated
}

/// Capability-driven qualified default for shared `FIFI_PHASE_RESIDENCY` on CUDA.
///
/// Discrete CUDA pooled hosts with a compacted routed-expert store whose experts do not all fit
/// simultaneously (`!full_expert_fit`) enable phase-aware residency automatically. Full-fit models
/// retain direct resident execution with zero migration overhead, and integrated / unified-memory
/// CUDA remains default-off.
pub(crate) const fn qualified_default_phase_residency_for_cuda(
    integrated: bool,
    has_expert_store: bool,
    full_expert_fit: bool,
) -> bool {
    !integrated && has_expert_store && !full_expert_fit
}

fn bad_request(msg: impl Into<String>) -> EngError {
    EngError::BadRequest(format!("step_progressive_kv: {}", msg.into()))
}

const fn gcd_usize(mut a: usize, mut b: usize) -> usize {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a
}

pub(crate) fn parse_tristate_switch(
    var_name: &str,
    raw: Option<&str>,
) -> Result<Option<bool>, EngError> {
    crate::env_switch::parse_tri_state_bool(var_name, raw, true).map_err(bad_request)
}

/// Environment-parsed runtime policy for shared `family::step` progressive KV arbitration.
///
/// Uses tri-state `Option<bool>` overrides (`Some(true)` force on, `Some(false)` force off
/// rollback, `None` -> `qualified_default`) starting `false` until qualified on target hardware.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct StepProgressiveKvEnv {
    pub(crate) override_enabled: Option<bool>,
    pub(crate) phase_override_enabled: Option<bool>,
    pub(crate) initial_physical_tokens: usize,
    pub(crate) block_tokens: usize,
    pub(crate) growth_headroom_tokens: usize,
    /// Additive rung increment in tokens (`FIFI_PROGRESSIVE_KV_STEP_TOKENS`). `None` doubles the
    /// rung.
    pub(crate) growth_step_tokens: Option<usize>,
    pub(crate) cache_fraction: f64,
    pub(crate) phase_residency: PhaseResidencyConfig,
}

impl Default for StepProgressiveKvEnv {
    fn default() -> Self {
        Self {
            override_enabled: None,
            phase_override_enabled: None,
            initial_physical_tokens: DEFAULT_INITIAL_PHYSICAL_TOKENS,
            block_tokens: DEFAULT_PROGRESSIVE_BLOCK_TOKENS,
            growth_headroom_tokens: DEFAULT_GROWTH_HEADROOM_TOKENS,
            growth_step_tokens: None,
            cache_fraction: DEFAULT_DECODE_CACHE_FRACTION,
            phase_residency: PhaseResidencyConfig::default(),
        }
    }
}

impl StepProgressiveKvEnv {
    /// Returns `"explicit-env"` when `FIFI_STEP_PROGRESSIVE_KV` is set in the environment, or
    /// `"qualified-default"` when unset.
    pub(crate) fn activation_label_from_env() -> &'static str {
        if std::env::var(ENV_STEP_PROGRESSIVE_KV)
            .ok()
            .is_some_and(|v| !v.trim().is_empty())
        {
            "explicit-env"
        } else {
            "qualified-default"
        }
    }

    /// Resolves whether progressive KV is active given `qualified_default` for the execution path.
    pub(crate) const fn is_enabled(&self, qualified_default: bool) -> bool {
        match self.override_enabled {
            Some(v) => v,
            None => qualified_default,
        }
    }

    /// Resolves whether progressive KV is active under the current default (`false` until qualified).
    #[cfg(test)]
    pub(crate) const fn enabled(&self) -> bool {
        self.is_enabled(QUALIFIED_DEFAULT_STEP_PROGRESSIVE_KV)
    }

    /// Resolves whether phase residency switching is active given `qualified_default`.
    pub(crate) const fn is_phase_enabled(&self, qualified_default: bool) -> bool {
        match self.phase_override_enabled {
            Some(v) => v,
            None => qualified_default || self.phase_residency.enabled,
        }
    }

    /// Resolves [`PhaseResidencyConfig`] honoring tri-state rollback over `qualified_default`.
    pub(crate) const fn resolved_phase_config(
        &self,
        qualified_default: bool,
    ) -> PhaseResidencyConfig {
        let mut cfg = self.phase_residency;
        cfg.enabled = self.is_phase_enabled(qualified_default);
        cfg
    }

    /// Reads opt-in progressive KV and phase-residency settings from environment variables.
    /// Defaults to `None` (`false` until qualified on target hardware/execution paths).
    pub(crate) fn from_env() -> Result<Self, EngError> {
        let read = |name: &str| {
            crate::env_switch::read_env_opt(name, std::env::var(name)).map_err(bad_request)
        };
        let phase_raw = read("FIFI_PHASE_RESIDENCY")?;
        let phase_override = parse_tristate_switch("FIFI_PHASE_RESIDENCY", phase_raw.as_deref())?;
        let phase_residency = PhaseResidencyConfig::from_env()?;
        let mut out = Self::parse_env(
            read(ENV_STEP_PROGRESSIVE_KV)?.as_deref(),
            read(ENV_STEP_PROGRESSIVE_INITIAL_TOKENS)?.as_deref(),
            phase_residency,
        )?;
        out.phase_override_enabled = phase_override.or(phase_residency.env_override);
        // TODO(progressive-kv-step-reader): share one parse with phase_residency.rs.
        if let Some(raw) =
            read(crate::family::mem::phase_residency::ENV_PROGRESSIVE_KV_STEP_TOKENS)?
        {
            let v: usize = raw.trim().parse().map_err(|_| {
                bad_request(format!(
                    "{}={raw:?} is not a non-negative integer",
                    crate::family::mem::phase_residency::ENV_PROGRESSIVE_KV_STEP_TOKENS
                ))
            })?;
            out.growth_step_tokens = (v > 0).then_some(v);
        }
        Ok(out)
    }

    pub(crate) fn parse_env(
        enable: Option<&str>,
        initial_tokens: Option<&str>,
        phase_residency: PhaseResidencyConfig,
    ) -> Result<Self, EngError> {
        let override_enabled = parse_tristate_switch(ENV_STEP_PROGRESSIVE_KV, enable)?;
        let phase_override_enabled = phase_residency
            .env_override
            .or_else(|| phase_residency.enabled.then_some(true));
        let mut out = Self {
            override_enabled,
            phase_override_enabled,
            phase_residency,
            ..Self::default()
        };
        if let Some(raw) = initial_tokens {
            let v: usize = raw.trim().parse().map_err(|_| {
                bad_request(format!(
                    "{ENV_STEP_PROGRESSIVE_INITIAL_TOKENS}={raw:?} is not a positive integer"
                ))
            })?;
            if v == 0 {
                return Err(bad_request(format!(
                    "{ENV_STEP_PROGRESSIVE_INITIAL_TOKENS} must be >= 1"
                )));
            }
            out.initial_physical_tokens = v;
        }
        Ok(out)
    }

    /// Initial physical token target clamped and aligned for `logical_max_tokens`.
    pub(crate) fn effective_initial_tokens(&self, logical_max_tokens: usize) -> usize {
        if logical_max_tokens == 0 {
            return 0;
        }
        let block = gcd_usize(logical_max_tokens, self.block_tokens.max(1)).max(1);
        let clamped = self.initial_physical_tokens.min(logical_max_tokens).max(1);
        clamped
            .div_ceil(block)
            .saturating_mul(block)
            .min(logical_max_tokens)
    }

    /// Constructs the underlying [`ProgressiveKvConfig`] for a concrete KV byte budget.
    pub(crate) fn build_kv_config(
        &self,
        logical_max_tokens: usize,
        fixed_kv_base_bytes: u64,
        kv_bytes_per_token: u64,
        total_arbitrable_bytes: u64,
    ) -> Result<ProgressiveKvConfig, EngError> {
        if logical_max_tokens == 0 {
            return Err(bad_request("logical_max_tokens must be >= 1"));
        }
        let block_tokens = gcd_usize(logical_max_tokens, self.block_tokens.max(1)).max(1);
        let initial_physical_tokens = self.effective_initial_tokens(logical_max_tokens);
        let max_headroom = (initial_physical_tokens / 4).max(1);
        let growth_headroom_tokens = if initial_physical_tokens >= logical_max_tokens {
            0
        } else {
            self.growth_headroom_tokens.min(max_headroom)
        };
        Ok(ProgressiveKvConfig {
            logical_max_tokens,
            fixed_kv_base_bytes,
            kv_bytes_per_token,
            total_arbitrable_bytes,
            initial_physical_tokens,
            block_tokens,
            growth_headroom_tokens,
            growth_step_tokens: self.growth_step_tokens,
        })
    }
}

/// Optional phase-residency calibration bundle attached to [`StepProgressiveKvCoordinator`].
#[derive(Clone, Debug)]
pub(crate) struct PhaseResidencySpec {
    pub(crate) config: PhaseResidencyConfig,
    pub(crate) cost_model: TransitionCostModel,
    pub(crate) decode_mode_perf: PhaseThroughput,
    pub(crate) prefill_mode_perf: PhaseThroughput,
    pub(crate) initial_mode: ResidencyMode,
}

impl Default for PhaseResidencySpec {
    fn default() -> Self {
        Self {
            config: PhaseResidencyConfig::default(),
            cost_model: TransitionCostModel::default(),
            decode_mode_perf: PhaseThroughput {
                prefill_tok_s: 16.0,
                decode_tok_s: 12.0,
            },
            prefill_mode_perf: PhaseThroughput {
                prefill_tok_s: 32.0,
                decode_tok_s: 6.0,
            },
            initial_mode: ResidencyMode::DecodeAdaptiveCache,
        }
    }
}

#[derive(Clone, Debug)]
struct ManagedPhaseController {
    geometry_template: ResidencyGeometry,
    spec: PhaseResidencySpec,
    runtime: PhaseTransitionRuntime,
    cumulative_transitions: u64,
    cumulative_migrated_bytes: u64,
}

impl ManagedPhaseController {
    fn new(mut geometry: ResidencyGeometry, expert_budget: u64, spec: PhaseResidencySpec) -> Self {
        geometry.expert_budget_bytes = expert_budget;
        let controller = PhaseResidencyController::new(
            geometry.clone(),
            spec.config,
            spec.cost_model,
            spec.decode_mode_perf,
            spec.prefill_mode_perf,
            spec.initial_mode,
        );
        Self {
            geometry_template: geometry,
            spec,
            runtime: PhaseTransitionRuntime::new(controller),
            cumulative_transitions: 0,
            cumulative_migrated_bytes: 0,
        }
    }

    fn sync_expert_budget(&mut self, new_expert_budget: u64) {
        let mode = self.runtime.controller.current_mode();
        let decode_perf = self
            .runtime
            .controller
            .throughput_for(ResidencyMode::DecodeAdaptiveCache);
        let prefill_perf = self
            .runtime
            .controller
            .throughput_for(ResidencyMode::PrefillWholeLayer);
        let promoted = std::mem::take(&mut self.runtime.promoted_layers);
        self.geometry_template.expert_budget_bytes = new_expert_budget;
        self.runtime = PhaseTransitionRuntime::new(PhaseResidencyController::new(
            self.geometry_template.clone(),
            self.spec.config,
            self.spec.cost_model,
            decode_perf,
            prefill_perf,
            mode,
        ));
        self.runtime.promoted_layers = promoted;
    }

    fn step_turn(&mut self, turn: WorkloadTurn, free_vram_bytes: u64) -> PhaseDecision {
        let dec = self.runtime.controller.step_turn(turn, free_vram_bytes);
        if dec.switched {
            self.cumulative_transitions = self.cumulative_transitions.saturating_add(1);
            self.cumulative_migrated_bytes = self
                .cumulative_migrated_bytes
                .saturating_add(dec.transition_cost.bytes_migrated);
        }
        dec
    }
}

/// Telemetry snapshot of progressive KV arbitration and phase residency transitions.
#[cfg(test)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ProgressiveKvSnapshot {
    pub(crate) logical_max_tokens: usize,
    pub(crate) physical_tokens: usize,
    pub(crate) populated_tokens: usize,
    pub(crate) committed_turn_credits: usize,
    pub(crate) outstanding_credits: usize,
    pub(crate) current_kv_bytes: u64,
    pub(crate) current_expert_budget_bytes: u64,
    pub(crate) total_arbitrable_bytes: u64,
    pub(crate) saved_vs_fixed_bytes: u64,
    pub(crate) rung_transitions: u64,
    pub(crate) cache_slots_reclaimed: usize,
    pub(crate) whole_layers_demoted: usize,
    pub(crate) phase_transitions: u64,
    pub(crate) phase_migrated_bytes: u64,
}

/// Shared runtime coordinator coupling [`ProgressiveKvArbitrator`], per-session reservation-credit
/// accounting, and optional [`PhaseResidencyController`] turn-boundary evaluation.
#[derive(Clone, Debug)]
pub(crate) struct StepProgressiveKvCoordinator {
    cfg: ProgressiveKvConfig,
    arbitrator: ProgressiveKvArbitrator,
    session_populated: BTreeMap<u64, usize>,
    turn_credits: BTreeMap<u64, usize>,
    populated_tokens: usize,
    committed_turn_credits: usize,
    rung_transitions: u64,
    total_cache_slots_reclaimed: usize,
    total_whole_layers_demoted: usize,
    #[cfg(test)]
    last_growth: Option<KvGrowthStep>,
    phase: Option<ManagedPhaseController>,
}

impl StepProgressiveKvCoordinator {
    /// Creates a progressive KV runtime coordinator initialized at the startup physical rung.
    pub(crate) fn new(
        cfg: ProgressiveKvConfig,
        geometry: ResidencyGeometry,
        cache_fraction: f64,
        phase_spec: Option<PhaseResidencySpec>,
    ) -> Result<Self, EngError> {
        let arbitrator =
            ProgressiveKvArbitrator::new(cfg.clone(), geometry.clone(), cache_fraction)?;
        let initial_expert_budget = cfg.expert_budget_for(arbitrator.physical_tokens());
        let phase = phase_spec
            .map(|spec| ManagedPhaseController::new(geometry, initial_expert_budget, spec));
        Ok(Self {
            cfg,
            arbitrator,
            session_populated: BTreeMap::new(),
            turn_credits: BTreeMap::new(),
            populated_tokens: 0,
            committed_turn_credits: 0,
            rung_transitions: 0,
            total_cache_slots_reclaimed: 0,
            total_whole_layers_demoted: 0,
            #[cfg(test)]
            last_growth: None,
            phase,
        })
    }

    #[cfg(test)]
    pub(crate) fn config(&self) -> &ProgressiveKvConfig {
        &self.cfg
    }

    pub(crate) fn logical_max_tokens(&self) -> usize {
        self.cfg.logical_max_tokens
    }

    pub(crate) fn physical_tokens(&self) -> usize {
        self.arbitrator.physical_tokens()
    }

    pub(crate) fn initial_physical_tokens(&self) -> usize {
        self.cfg.initial_physical_tokens
    }

    #[cfg(test)]
    pub(crate) fn populated_tokens(&self) -> usize {
        self.populated_tokens
    }

    pub(crate) fn committed_turn_credits(&self) -> usize {
        self.committed_turn_credits
    }

    /// Total physical KV positions accounted across populated prefixes and admitted turn credits.
    pub(crate) fn outstanding_credits(&self) -> usize {
        self.populated_tokens
            .saturating_add(self.committed_turn_credits)
    }

    pub(crate) fn session_state(&self, session_id: u64) -> (usize, usize) {
        (
            self.session_populated
                .get(&session_id)
                .copied()
                .unwrap_or(0),
            self.turn_credits.get(&session_id).copied().unwrap_or(0),
        )
    }

    #[cfg(test)]
    pub(crate) fn current_allocation(&self) -> &ResidencyAllocation {
        self.arbitrator.current_allocation()
    }

    #[cfg(test)]
    pub(crate) fn active_residency_allocation(&self) -> &ResidencyAllocation {
        if let Some(p) = &self.phase
            && p.spec.config.enabled
        {
            return p
                .runtime
                .controller
                .allocation_for(p.runtime.controller.current_mode());
        }
        self.arbitrator.current_allocation()
    }

    /// Records actual pooled KV backing/reclaimability and actual routed-expert residency as one
    /// coordinated `ResourceLedger` transaction under this arbitrator's budget. The pooled KV
    /// summary stays authoritative for physical bytes, shared-block metrics and liveness; the
    /// coordinator contributes the logical ceiling and expert model total only, so no planned
    /// budget is billed as physical backing and no category is written twice.
    pub(crate) fn record_resource_ledger(
        &self,
        ledger: &crate::family::mem::resource_ledger::ResourceLedger,
        owner: Option<crate::family::mem::resource_ledger::ResourceOwnerId>,
        pooled_kv: crate::family::mem::resource_ledger::PooledKvLedgerInput<'_>,
        expert: Option<(
            Option<crate::family::mem::resource_ledger::ResourceOwnerId>,
            crate::family::mem::resource_ledger::ExpertResidencyLedgerInput,
        )>,
    ) {
        let (expert_owner, expert) = match expert {
            Some((expert_owner, input)) => (expert_owner, Some(input)),
            None => (None, None),
        };
        ledger.record_coordinated_expert_kv(
            crate::family::mem::resource_ledger::CoordinatedExpertKvLedgerInput {
                owner,
                pooled_kv,
                arbitrator: &self.arbitrator,
                config: &self.cfg,
                populated_tokens: self.populated_tokens,
                expert,
                expert_owner,
            },
        );
    }

    pub(crate) fn current_kv_bytes(&self) -> u64 {
        self.cfg.kv_bytes_for(self.arbitrator.physical_tokens())
    }

    pub(crate) fn current_expert_budget_bytes(&self) -> u64 {
        self.cfg
            .expert_budget_for(self.arbitrator.physical_tokens())
    }

    #[cfg(test)]
    pub(crate) fn total_arbitrable_bytes(&self) -> u64 {
        self.cfg.total_arbitrable_bytes
    }

    #[cfg(test)]
    pub(crate) fn saved_vs_fixed_bytes(&self) -> u64 {
        self.arbitrator.saved_vs_fixed_bytes()
    }

    #[cfg(test)]
    pub(crate) fn last_growth(&self) -> Option<&KvGrowthStep> {
        self.last_growth.as_ref()
    }

    #[cfg(test)]
    pub(crate) fn snapshot(&self) -> ProgressiveKvSnapshot {
        let (phase_transitions, phase_migrated_bytes) = self.phase.as_ref().map_or((0, 0), |p| {
            (p.cumulative_transitions, p.cumulative_migrated_bytes)
        });
        ProgressiveKvSnapshot {
            logical_max_tokens: self.cfg.logical_max_tokens,
            physical_tokens: self.physical_tokens(),
            populated_tokens: self.populated_tokens,
            committed_turn_credits: self.committed_turn_credits,
            outstanding_credits: self.outstanding_credits(),
            current_kv_bytes: self.current_kv_bytes(),
            current_expert_budget_bytes: self.current_expert_budget_bytes(),
            total_arbitrable_bytes: self.cfg.total_arbitrable_bytes,
            saved_vs_fixed_bytes: self.saved_vs_fixed_bytes(),
            rung_transitions: self.rung_transitions,
            cache_slots_reclaimed: self.total_cache_slots_reclaimed,
            whole_layers_demoted: self.total_whole_layers_demoted,
            phase_transitions,
            phase_migrated_bytes,
        }
    }

    fn record_growth(&mut self, step: &KvGrowthStep) {
        self.rung_transitions = self.rung_transitions.saturating_add(1);
        self.total_cache_slots_reclaimed = self
            .total_cache_slots_reclaimed
            .saturating_add(step.cache_slots_reclaimed);
        self.total_whole_layers_demoted = self
            .total_whole_layers_demoted
            .saturating_add(step.whole_layers_demoted);
        if let Some(p) = self.phase.as_mut() {
            p.sync_expert_budget(step.new_expert_budget_bytes);
        }
        #[cfg(test)]
        {
            self.last_growth = Some(step.clone());
        }
        #[cfg(not(test))]
        let _ = step;
    }

    fn prospective_totals(
        &self,
        session_id: u64,
        next_populated: usize,
        next_credit: usize,
    ) -> Result<(usize, usize, usize), EngError> {
        let old_pop = self
            .session_populated
            .get(&session_id)
            .copied()
            .unwrap_or(0);
        let old_cred = self.turn_credits.get(&session_id).copied().unwrap_or(0);
        let new_pop_total = self
            .populated_tokens
            .saturating_sub(old_pop)
            .checked_add(next_populated)
            .ok_or_else(|| {
                EngError::MemoryPlan("progressive KV populated token overflow".into())
            })?;
        let new_cred_total = self
            .committed_turn_credits
            .saturating_sub(old_cred)
            .checked_add(next_credit)
            .ok_or_else(|| EngError::MemoryPlan("progressive KV turn credit overflow".into()))?;
        let required = new_pop_total
            .checked_add(new_cred_total)
            .ok_or_else(|| EngError::MemoryPlan("progressive KV credit total overflow".into()))?;
        Ok((new_pop_total, new_cred_total, required))
    }

    fn commit_session_entry(
        &mut self,
        session_id: u64,
        next_populated: usize,
        next_credit: usize,
        new_pop_total: usize,
        new_cred_total: usize,
    ) {
        if next_populated == 0 {
            self.session_populated.remove(&session_id);
        } else {
            self.session_populated.insert(session_id, next_populated);
        }
        if next_credit == 0 {
            self.turn_credits.remove(&session_id);
        } else {
            self.turn_credits.insert(session_id, next_credit);
        }
        self.populated_tokens = new_pop_total;
        self.committed_turn_credits = new_cred_total;
    }

    fn map_capacity_err(&self, required: usize, err: EngError) -> EngError {
        let target = self.cfg.target_rung(required);
        let needed = self.cfg.kv_bytes_for(target);
        if needed > self.cfg.total_arbitrable_bytes {
            EngError::MemoryPlan(format!(
                "progressive KV target ({target} tokens = {needed} B) exceeds arbitrable VRAM budget ({} B)",
                self.cfg.total_arbitrable_bytes
            ))
        } else {
            err
        }
    }

    pub(crate) fn would_contract(&self, active_required_tokens: usize) -> bool {
        let effective = active_required_tokens.max(self.outstanding_credits());
        self.arbitrator.would_contract(effective)
    }

    pub(crate) fn maybe_contract(
        &mut self,
        active_required_tokens: usize,
    ) -> Result<Option<crate::family::mem::phase_residency::KvContractionStep>, EngError> {
        let effective = active_required_tokens.max(self.outstanding_credits());
        let step = self.arbitrator.maybe_contract(effective)?;
        if let Some(ref c) = step {
            self.rung_transitions = self.rung_transitions.saturating_add(1);
            if let Some(p) = self.phase.as_mut() {
                p.sync_expert_budget(c.new_expert_budget_bytes);
            }
        }
        Ok(step)
    }

    fn apply_capacity_and_commit(
        &mut self,
        session_id: u64,
        next_populated: usize,
        next_credit: usize,
        new_pop_total: usize,
        new_cred_total: usize,
        required: usize,
    ) -> Result<Option<KvGrowthStep>, EngError> {
        let growth = self
            .arbitrator
            .ensure_capacity(required)
            .map_err(|err| self.map_capacity_err(required, err))?;
        if let Some(step) = &growth {
            self.record_growth(step);
        }
        self.commit_session_entry(
            session_id,
            next_populated,
            next_credit,
            new_pop_total,
            new_cred_total,
        );
        Ok(growth)
    }

    /// Atomically reserves `turn_credit_tokens` above `base_populated` for `session_id`,
    /// running [`ProgressiveKvArbitrator::ensure_capacity`] on `populated_tokens + committed_turn_credits`
    /// BEFORE committing the reservation credit. Leaves state untouched on error.
    pub(crate) fn reserve_turn(
        &mut self,
        session_id: u64,
        base_populated: usize,
        turn_credit_tokens: usize,
    ) -> Result<Option<KvGrowthStep>, EngError> {
        let (new_pop_total, new_cred_total, required) =
            self.prospective_totals(session_id, base_populated, turn_credit_tokens)?;
        if required > self.cfg.logical_max_tokens {
            return Err(EngError::MemoryPlan(format!(
                "progressive KV reservation ({required} tokens) exceeds logical ceiling ({})",
                self.cfg.logical_max_tokens
            )));
        }
        self.apply_capacity_and_commit(
            session_id,
            base_populated,
            turn_credit_tokens,
            new_pop_total,
            new_cred_total,
            required,
        )
    }

    /// Materializes populated tokens for `session_id` (consuming any outstanding turn credit first)
    /// and ensures physical KV capacity covers any growth beyond the initial credit.
    pub(crate) fn advance_populated(
        &mut self,
        session_id: u64,
        populated: usize,
    ) -> Result<Option<KvGrowthStep>, EngError> {
        let (old_pop, old_cred) = self.session_state(session_id);
        let added = populated.saturating_sub(old_pop);
        let next_cred = old_cred.saturating_sub(added);
        let (new_pop_total, new_cred_total, required) =
            self.prospective_totals(session_id, populated, next_cred)?;
        if required > self.cfg.logical_max_tokens {
            return Err(EngError::ContextLimit(format!(
                "progressive KV required tokens ({required}) exceed logical ceiling ({})",
                self.cfg.logical_max_tokens
            )));
        }
        self.apply_capacity_and_commit(
            session_id,
            populated,
            next_cred,
            new_pop_total,
            new_cred_total,
            required,
        )
    }

    /// Ensures physical KV capacity for a cell lease growth target on `session_id` before
    /// `CellPool` commits additional cells.
    pub(crate) fn ensure_lease_target(
        &mut self,
        session_id: u64,
        lease_target_tokens: usize,
    ) -> Result<Option<KvGrowthStep>, EngError> {
        let (cur_pop, cur_cred) = self.session_state(session_id);
        let cur_covered = cur_pop.saturating_add(cur_cred);
        if lease_target_tokens <= cur_covered {
            return Ok(None);
        }
        let next_cred = lease_target_tokens - cur_pop;
        let (new_pop_total, new_cred_total, required) =
            self.prospective_totals(session_id, cur_pop, next_cred)?;
        if required > self.cfg.logical_max_tokens {
            return Err(EngError::MemoryPlan(format!(
                "progressive KV lease target ({required} tokens) exceeds logical ceiling ({})",
                self.cfg.logical_max_tokens
            )));
        }
        self.apply_capacity_and_commit(
            session_id,
            cur_pop,
            next_cred,
            new_pop_total,
            new_cred_total,
            required,
        )
    }

    /// Settles `session_id` at turn completion: records `final_populated` and releases any unused
    /// remainder of its turn reservation credit.
    pub(crate) fn finish_turn(
        &mut self,
        session_id: u64,
        final_populated: usize,
    ) -> Result<Option<KvGrowthStep>, EngError> {
        let (new_pop_total, new_cred_total, required) =
            self.prospective_totals(session_id, final_populated, 0)?;
        self.apply_capacity_and_commit(
            session_id,
            final_populated,
            0,
            new_pop_total,
            new_cred_total,
            required,
        )
    }

    /// Rolls back an in-flight turn on cancellation or admission failure, releasing its committed
    /// turn credit and restoring `session_id`'s populated count to `rollback_populated`.
    pub(crate) fn cancel_turn(&mut self, session_id: u64, rollback_populated: usize) {
        let old_pop = self
            .session_populated
            .get(&session_id)
            .copied()
            .unwrap_or(0);
        let old_cred = self.turn_credits.remove(&session_id).unwrap_or(0);
        self.committed_turn_credits = self.committed_turn_credits.saturating_sub(old_cred);
        let base = self.populated_tokens.saturating_sub(old_pop);
        if rollback_populated == 0 {
            self.session_populated.remove(&session_id);
            self.populated_tokens = base;
        } else {
            self.session_populated
                .insert(session_id, rollback_populated);
            self.populated_tokens = base.saturating_add(rollback_populated);
        }
    }

    /// Releases all populated tokens and turn credits owned by `session_id` (on park, eviction, or drop).
    pub(crate) fn release_session(&mut self, session_id: u64) {
        self.cancel_turn(session_id, 0);
    }

    /// Current phase residency mode when a [`PhaseTransitionRuntime`] is attached.
    #[cfg(test)]
    pub(crate) fn current_residency_mode(&self) -> Option<ResidencyMode> {
        self.phase.as_ref().map(|p| p.runtime.current_mode())
    }

    /// Mutable handle to the shared [`PhaseTransitionRuntime`], when phase residency is active.
    pub(crate) fn phase_runtime_mut(&mut self) -> Option<&mut PhaseTransitionRuntime> {
        self.phase.as_mut().map(|p| &mut p.runtime)
    }

    /// Read-only breakeven evaluation for `turn` via [`PhaseResidencyController::evaluate_turn`].
    #[cfg(test)]
    pub(crate) fn evaluate_turn(
        &self,
        turn: WorkloadTurn,
        free_vram_bytes: u64,
    ) -> Option<PhaseDecision> {
        self.phase
            .as_ref()
            .map(|p| p.runtime.controller.evaluate_turn(turn, free_vram_bytes))
    }

    /// Evaluates and commits a turn-boundary residency decision via [`PhaseResidencyController::step_turn`].
    pub(crate) fn step_turn(
        &mut self,
        turn: WorkloadTurn,
        free_vram_bytes: u64,
    ) -> Option<PhaseDecision> {
        self.phase
            .as_mut()
            .map(|p| p.step_turn(turn, free_vram_bytes))
    }

    /// Records observed migration bytes from an executed phase transition when phase residency is active.
    pub(crate) fn record_phase_transition_bytes(&mut self, bytes: u64) {
        if let Some(p) = self.phase.as_mut()
            && bytes > 0
        {
            p.cumulative_migrated_bytes = p.cumulative_migrated_bytes.saturating_add(bytes);
        }
    }

    /// Feeds observed prefill/decode token rates into the phase residency EWMA calibrator.
    #[cfg(test)]
    pub(crate) fn observe_throughput(
        &mut self,
        mode: ResidencyMode,
        prefill_tok_s: Option<f64>,
        decode_tok_s: Option<f64>,
    ) {
        if let Some(p) = self.phase.as_mut() {
            p.runtime
                .controller
                .observe_throughput(mode, prefill_tok_s, decode_tok_s);
        }
    }

    /// Feeds observed weight migration bandwidth into the phase residency cost model.
    #[cfg(test)]
    pub(crate) fn observe_migration_bandwidth(
        &mut self,
        bytes: u64,
        elapsed_ms: f64,
        cold_storage: bool,
    ) {
        if let Some(p) = self.phase.as_mut() {
            p.runtime
                .controller
                .observe_migration_bandwidth(bytes, elapsed_ms, cold_storage);
        }
    }
}

/// Derives `(fixed_kv_base_bytes, kv_bytes_per_token)` from canonical shared [`super::layout::StepStateLayout`] descriptors.
pub(crate) fn step_state_layout_kv_rates(
    mut make_layout: impl FnMut(usize) -> Result<super::layout::StepStateLayout, EngError>,
    family: &str,
) -> Result<(u64, u64), EngError> {
    let s1 = make_layout(1)?.standalone_bytes()?;
    let s2 = make_layout(2)?.standalone_bytes()?;
    let per_tok = s2.checked_sub(s1).ok_or_else(|| {
        EngError::MemoryPlan(format!(
            "{family}: canonical state layout byte count was non-monotonic ({s1} -> {s2})"
        ))
    })?;
    let fixed = s1.checked_sub(per_tok).ok_or_else(|| {
        EngError::MemoryPlan(format!(
            "{family}: canonical state layout fixed-byte underflow ({s1} < {per_tok})"
        ))
    })?;
    Ok((fixed, per_tok))
}

/// Builds a [`StepProgressiveKvCoordinator`] from layout-derived byte rates, MoE geometry, and
/// explicit capability-derived defaults for progressive KV and phase residency.
#[allow(clippy::too_many_arguments)]
pub(crate) fn build_step_progressive_kv_from_rates_with_defaults(
    fixed_kv_base_bytes: u64,
    kv_bytes_per_token: u64,
    logical_max_tokens: usize,
    total_arbitrable_bytes: u64,
    geometry: ResidencyGeometry,
    env: &StepProgressiveKvEnv,
    qualified_default_kv: bool,
    qualified_default_phase: bool,
    phase_spec: Option<PhaseResidencySpec>,
) -> Result<Option<StepProgressiveKvCoordinator>, EngError> {
    if !env.is_enabled(qualified_default_kv) {
        return Ok(None);
    }
    let cfg = env.build_kv_config(
        logical_max_tokens,
        fixed_kv_base_bytes,
        kv_bytes_per_token,
        total_arbitrable_bytes,
    )?;
    let phase_cfg = env.resolved_phase_config(qualified_default_phase);
    let resolved_phase = phase_spec.or_else(|| {
        phase_cfg.enabled.then(|| PhaseResidencySpec {
            config: phase_cfg,
            ..PhaseResidencySpec::default()
        })
    });
    let coord =
        StepProgressiveKvCoordinator::new(cfg, geometry, env.cache_fraction, resolved_phase)?;
    Ok(Some(coord))
}

/// Builds a [`StepProgressiveKvCoordinator`] from layout-derived byte rates and MoE geometry
/// using the host/generic fallback defaults.
pub(crate) fn build_step_progressive_kv_from_rates(
    fixed_kv_base_bytes: u64,
    kv_bytes_per_token: u64,
    logical_max_tokens: usize,
    total_arbitrable_bytes: u64,
    geometry: ResidencyGeometry,
    env: &StepProgressiveKvEnv,
    phase_spec: Option<PhaseResidencySpec>,
) -> Result<Option<StepProgressiveKvCoordinator>, EngError> {
    build_step_progressive_kv_from_rates_with_defaults(
        fixed_kv_base_bytes,
        kv_bytes_per_token,
        logical_max_tokens,
        total_arbitrable_bytes,
        geometry,
        env,
        QUALIFIED_DEFAULT_STEP_PROGRESSIVE_KV,
        QUALIFIED_DEFAULT_PHASE_RESIDENCY,
        phase_spec,
    )
}

/// Builds a shared progressive KV coordinator directly from a CUDA step device's shared state
/// descriptor rates, routed layer recipe, free device headroom, and optional compacted expert store.
#[cfg(feature = "native-cuda")]
#[allow(clippy::too_many_arguments)]
pub(crate) fn open_cuda_step_progressive_kv_from_env(
    family: &str,
    make_layout: impl FnMut(usize) -> Result<super::layout::StepStateLayout, EngError>,
    layers: &[super::recipe::Layer],
    experts_per_layer: usize,
    mut stack_bytes: impl FnMut(&str) -> Result<u64, EngError>,
    expert_store: Option<&super::expert_store::CompactedExpertStore>,
    logical_max_tokens: usize,
    free_device_bytes: Option<u64>,
    runtime_floor_bytes: u64,
) -> Result<Option<StepProgressiveKvCoordinator>, EngError> {
    let env = StepProgressiveKvEnv::from_env()?;
    let integrated = crate::kernels::cuda::device_is_integrated()?;
    let kv_default = qualified_default_step_progressive_kv_for_cuda(integrated);
    let kv_activation = if env.override_enabled.is_some() {
        "explicit-env"
    } else {
        "qualified-default"
    };
    if !env.is_enabled(kv_default) {
        eprintln!(
            "{family}: progressive_kv active=false activation={kv_activation} discrete_cuda={} logical_max={logical_max_tokens}",
            !integrated,
        );
        return Ok(None);
    }
    check_explicit_progressive_kv_hardware_eligibility(integrated)?;
    let (fixed_kv_base_bytes, kv_bytes_per_token) =
        step_state_layout_kv_rates(make_layout, family)?;
    let initial_tokens = env.effective_initial_tokens(logical_max_tokens);
    let initial_kv_cfg = env.build_kv_config(
        logical_max_tokens,
        fixed_kv_base_bytes,
        kv_bytes_per_token,
        u64::MAX,
    )?;
    let initial_kv_bytes = initial_kv_cfg.kv_bytes_for(initial_tokens);
    let free_headroom = free_device_bytes
        .unwrap_or(0)
        .saturating_sub(runtime_floor_bytes);

    let (visit_to_routed, entries) = super::expert_store::routed_visit_entries(layers);
    let geometry = if let Some(store) = expert_store
        && !entries.is_empty()
        && experts_per_layer > 0
    {
        let mut layer_bytes = Vec::with_capacity(entries.len());
        for stacks in &entries {
            let mut sum = 0u64;
            for name in stacks {
                sum = sum.saturating_add(stack_bytes(name)?);
            }
            layer_bytes.push(sum);
        }
        let mut visit_counts = vec![0usize; entries.len()];
        for idx in visit_to_routed.into_iter().flatten() {
            visit_counts[idx] = visit_counts[idx].saturating_add(1);
        }
        let gross_evicted = store.report().gross_evicted_bytes;
        let total_routed: u64 = layer_bytes.iter().copied().sum();
        let resident_experts = total_routed.saturating_sub(gross_evicted);
        let budget = free_headroom.saturating_add(resident_experts);
        ResidencyGeometry::new(layer_bytes, visit_counts, experts_per_layer, budget)?
    } else {
        ResidencyGeometry::uniform(1, 1, 0, free_headroom)?
    };
    let full_expert_fit = geometry.full_expert_fit();
    let phase_default = qualified_default_phase_residency_for_cuda(
        integrated,
        expert_store.is_some(),
        full_expert_fit,
    );
    let phase_cfg = env.resolved_phase_config(phase_default);
    let phase_activation = if env.phase_override_enabled.is_some() {
        "explicit-env"
    } else {
        "qualified-default"
    };
    let total_arbitrable_bytes = initial_kv_bytes
        .saturating_add(geometry.expert_budget_bytes)
        .max(initial_kv_bytes);
    let coord = build_step_progressive_kv_from_rates_with_defaults(
        fixed_kv_base_bytes,
        kv_bytes_per_token,
        logical_max_tokens,
        total_arbitrable_bytes,
        geometry,
        &env,
        kv_default,
        phase_default,
        None,
    )?;
    eprintln!(
        "{family}: progressive_kv active=true activation={kv_activation} discrete_cuda={} initial_tokens={initial_tokens} logical_max={logical_max_tokens}; phase_residency active={} activation={phase_activation} expert_store={} full_expert_fit={full_expert_fit}",
        !integrated,
        phase_cfg.enabled,
        expert_store.is_some(),
    );
    Ok(coord)
}

/// Fail-closed hardware eligibility guard for explicit `FIFI_STEP_PROGRESSIVE_KV=1` on unified /
/// integrated-memory CUDA devices until physical-domain accounting spans weights, KV, Honeycomb RAM
/// parking, and host commitments via shared `ResourceLedger` / `HostLedger` / `TierPlan` contracts.
pub(crate) fn check_explicit_progressive_kv_hardware_eligibility(
    integrated: bool,
) -> Result<(), EngError> {
    if integrated {
        return Err(bad_request(
            "FIFI_STEP_PROGRESSIVE_KV=1 is blocked on integrated/unified-memory CUDA hardware \
             until unified physical-domain ResourceLedger and HostLedger accounting is qualified; \
             unset FIFI_STEP_PROGRESSIVE_KV or set =0",
        ));
    }
    Ok(())
}

/// Pure policy resolver returning `(prog_active, plan_trained, plan_requested)` for startup
/// physical KV planning.
///
/// When progressive KV is active and `requested` is unset or larger than `effective_initial_tokens`,
/// caps `plan_trained` at the initial physical rung and leaves `plan_requested = None` so tight-VRAM
/// GPUs still admit `min(initial_rung, affordable)` cells cleanly instead of failing `MemoryPlan`,
/// while preserving invalid `requested` (`0` or `> trained`) for `plan_context`'s `BadRequest` check.
pub(crate) fn initial_budget_for_progressive_kv_policy(
    requested: Option<usize>,
    trained: usize,
    env: &StepProgressiveKvEnv,
    integrated: bool,
) -> Result<(bool, usize, Option<usize>), EngError> {
    let kv_default = qualified_default_step_progressive_kv_for_cuda(integrated);
    let active = env.is_enabled(kv_default);
    if !active {
        return Ok((false, trained, requested));
    }
    check_explicit_progressive_kv_hardware_eligibility(integrated)?;
    match requested {
        Some(0) => Ok((true, trained, requested)),
        Some(req) if req > trained => Ok((true, trained, requested)),
        Some(req) => {
            let initial = env.effective_initial_tokens(req);
            if req <= initial {
                Ok((true, trained, Some(req)))
            } else {
                Ok((true, initial, None))
            }
        }
        None => {
            let initial = env.effective_initial_tokens(trained);
            Ok((true, initial, None))
        }
    }
}

/// Resolves `(prog_active, plan_trained, plan_requested)` for startup physical allocation on CUDA
/// using capability-driven discrete-CUDA automatic enablement (`!device_is_integrated()`).
#[cfg(feature = "native-cuda")]
pub(crate) fn initial_budget_for_progressive_kv(
    requested: Option<usize>,
    trained: usize,
) -> Result<(bool, usize, Option<usize>), EngError> {
    let env = StepProgressiveKvEnv::from_env()?;
    let integrated = crate::kernels::cuda::device_is_integrated()?;
    initial_budget_for_progressive_kv_policy(requested, trained, &env, integrated)
}

#[cfg(feature = "native-cuda")]
pub(crate) fn advertised_context_cells(
    ceiling: usize,
    trained_ceiling: usize,
    is_pooled: bool,
) -> Result<usize, EngError> {
    let env = StepProgressiveKvEnv::from_env()?;
    let integrated = crate::kernels::cuda::device_is_integrated()?;
    let prog = env.is_enabled(qualified_default_step_progressive_kv_for_cuda(integrated));
    if prog {
        check_explicit_progressive_kv_hardware_eligibility(integrated)?;
    }
    Ok(if is_pooled && prog {
        trained_ceiling
    } else {
        ceiling
    })
}

#[cfg(feature = "native-cuda")]
#[allow(clippy::too_many_arguments)]
fn moe_assess_demand_plan(
    store: Option<&super::expert_store::CompactedExpertStore>,
    heat: Option<&super::moe_heat_gpu::StepMoeHeat>,
    ctx: &crate::kernels::cuda::CudaContext,
    deficit_bytes: Option<u64>,
    slack_restore: Option<(u64, bool)>,
    protected_commitments: Option<u64>,
    prefill_active: bool,
    prefill_chunk_tokens: usize,
) -> (
    Option<crate::family::mem::moe_evict::EvictPlan>,
    crate::family::mem::moe_evict::ReclaimDisposition,
) {
    use crate::family::mem::moe_evict::{EvictPlanReason, ReclaimDisposition};

    let live_free = ctx.memory_info().ok().map(|m| m.free as u64);
    let ph = store
        .and_then(super::expert_store::CompactedExpertStore::resource_ledger)
        .map(|l| l.pressure_headroom(live_free, 0, 1));
    let host_avail = ph.as_ref().and_then(|p| p.host_available_bytes);
    let host_pinned = ph.as_ref().map_or(0, |p| p.host_pinned_bytes);
    let outstanding = ph.as_ref().map_or(0, |p| p.outstanding_commitment_bytes);
    let protected = protected_commitments.unwrap_or(outstanding);
    let demand = match (deficit_bytes, slack_restore) {
        (Some(deficit), None) if deficit > 0 => {
            if let Some(ref p) = ph {
                let host_in = host_avail.map(|avail| {
                    crate::family::mem::resource_cost::MemoryHeadroomInput {
                        capacity_bytes: avail.saturating_add(host_pinned),
                        committed_physical_bytes: host_pinned,
                        ..Default::default()
                    }
                });
                let mut d =
                    crate::family::mem::moe_evict::MemoryPressureDemand::from_shared_headroom(
                        p.device,
                        host_in,
                        deficit,
                        0,
                        0,
                        0,
                        host_pinned,
                        prefill_active,
                        prefill_chunk_tokens,
                    );
                // Caller already computed the net physical deficit; preserve it without double-
                // adding `outstanding` while keeping authoritative host & ledger telemetry attached.
                d.deficit_bytes = deficit;
                d.slack_bytes = 0;
                d.outstanding_commitment_bytes = protected;
                d
            } else {
                crate::family::mem::moe_evict::MemoryPressureDemand {
                    deficit_bytes: deficit,
                    slack_bytes: 0,
                    prefill_active,
                    prefill_chunk_tokens,
                    allow_cold_boot: false,
                    force_restore_all: false,
                    ..Default::default()
                }
            }
        }
        (None, Some((slack, _)))
            if slack > 0
                && store.is_some_and(super::expert_store::CompactedExpertStore::has_evicted) =>
        {
            // Caller (`PooledSessions::maybe_restore_experts_on_slack`) already subtracted
            // `ledger_outstanding` from `slack`; attach ledger fields without double-subtracting.
            crate::family::mem::moe_evict::MemoryPressureDemand {
                deficit_bytes: 0,
                slack_bytes: slack,
                prefill_active,
                prefill_chunk_tokens,
                allow_cold_boot: false,
                force_restore_all: false,
                outstanding_commitment_bytes: protected,
                host_available_bytes: host_avail,
                host_pinned_bytes: host_pinned,
                idle_calm: !prefill_active,
                ..Default::default()
            }
        }
        _ => {
            return (
                None,
                ReclaimDisposition::PolicyDeferred {
                    reason: EvictPlanReason::NoPressure,
                },
            );
        }
    };
    let check_ctx = match slack_restore {
        Some((_, false)) => None,
        _ => Some(ctx),
    };
    super::expert_store::CompactedExpertStore::assess_demand(
        store, heat, check_ctx, demand, protected,
    )
}

#[cfg(feature = "native-cuda")]
#[allow(clippy::too_many_arguments)]
pub(crate) fn moe_assess_demand(
    store: Option<&super::expert_store::CompactedExpertStore>,
    heat: Option<&super::moe_heat_gpu::StepMoeHeat>,
    ctx: &crate::kernels::cuda::CudaContext,
    deficit_bytes: Option<u64>,
    slack_restore: Option<(u64, bool)>,
    protected_commitments: Option<u64>,
    prefill_active: bool,
    prefill_chunk_tokens: usize,
) -> crate::family::mem::moe_evict::ReclaimDisposition {
    moe_assess_demand_plan(
        store,
        heat,
        ctx,
        deficit_bytes,
        slack_restore,
        protected_commitments,
        prefill_active,
        prefill_chunk_tokens,
    )
    .1
}

#[cfg(feature = "native-cuda")]
#[allow(clippy::too_many_arguments)]
pub(crate) fn moe_would_demand(
    store: Option<&super::expert_store::CompactedExpertStore>,
    heat: Option<&super::moe_heat_gpu::StepMoeHeat>,
    ctx: &crate::kernels::cuda::CudaContext,
    deficit_bytes: Option<u64>,
    slack_restore: Option<(u64, bool)>,
    prefill_active: bool,
    prefill_chunk_tokens: usize,
) -> bool {
    moe_assess_demand(
        store,
        heat,
        ctx,
        deficit_bytes,
        slack_restore,
        None,
        prefill_active,
        prefill_chunk_tokens,
    )
    .is_feasible()
}

#[cfg(feature = "native-cuda")]
#[allow(clippy::too_many_arguments)]
pub(crate) fn moe_run_demand(
    store: &mut Option<super::expert_store::CompactedExpertStore>,
    heat: Option<&super::moe_heat_gpu::StepMoeHeat>,
    ctx: &crate::kernels::cuda::CudaContext,
    stream: &crate::kernels::cuda::DeviceStream,
    family: &str,
    deficit_bytes: Option<(u64, usize)>,
    slack_restore: Option<(u64, bool)>,
    protected_commitments: Option<u64>,
    prefill_active: bool,
    prefill_chunk_tokens: usize,
    invalidate: impl FnOnce(),
) -> Result<((usize, u64), Option<EngError>), EngError> {
    let (Some(planned), _) = moe_assess_demand_plan(
        store.as_ref(),
        heat,
        ctx,
        deficit_bytes.map(|(d, _)| d),
        slack_restore,
        protected_commitments,
        prefill_active,
        prefill_chunk_tokens,
    ) else {
        return Ok(((0, 0), None));
    };
    let live_free = ctx.memory_info().ok().map(|m| m.free as u64);
    let protected = protected_commitments.unwrap_or_else(|| {
        store
            .as_ref()
            .and_then(super::expert_store::CompactedExpertStore::resource_ledger)
            .map_or(0, |l| {
                l.pressure_headroom(live_free, 0, 1)
                    .outstanding_commitment_bytes
            })
    });
    invalidate();
    stream.synchronize()?;
    if let Some((_, pool_free_cells)) = deficit_bytes {
        super::expert_store::CompactedExpertStore::apply_reclaim(
            store.as_mut(),
            heat,
            ctx,
            stream,
            &planned,
            family,
            pool_free_cells,
            protected,
        )
    } else {
        super::expert_store::CompactedExpertStore::apply_restore(
            store.as_mut(),
            heat,
            ctx,
            stream,
            &planned,
            family,
            protected,
        )
    }
}

/// Summarizes routed expert VRAM across optional [`super::expert_store::CompactedExpertStore`]:
/// `(total_vram_bytes, compacted_vram_bytes, full_layer_count)`.
#[cfg(feature = "native-cuda")]
pub(crate) fn moe_expert_residency_snapshot(
    store: Option<&super::expert_store::CompactedExpertStore>,
) -> (u64, u64, usize) {
    store.map_or((0, 0, 0), |s| {
        (
            s.total_vram_bytes(),
            s.compacted_vram_bytes(),
            s.full_layer_count(),
        )
    })
}

/// Shared CUDA helper compacting whole routed layers for `deficit_bytes` of headroom.
#[cfg(feature = "native-cuda")]
pub(crate) fn moe_evict_whole_layers(
    store: Option<&mut super::expert_store::CompactedExpertStore>,
    heat: Option<&super::moe_heat_gpu::StepMoeHeat>,
    ctx: &crate::kernels::cuda::CudaContext,
    stream: &crate::kernels::cuda::DeviceStream,
    deficit_bytes: u64,
    invalidate: impl FnOnce(),
) -> Result<Vec<u32>, EngError> {
    let (Some(store), Some(heat)) = (store, heat) else {
        return Ok(Vec::new());
    };
    heat.with_epoch_tracker(|tracker| {
        store.evict_whole_layers_for_headroom(ctx, stream, tracker, deficit_bytes, invalidate)
    })
    .transpose()
    .map(Option::unwrap_or_default)
}

/// Shared CUDA helper promoting compacted routed layers back to full residency under `headroom_bytes`.
#[cfg(feature = "native-cuda")]
pub(crate) fn moe_promote_whole_layers(
    store: Option<&mut super::expert_store::CompactedExpertStore>,
    heat: Option<&super::moe_heat_gpu::StepMoeHeat>,
    ctx: &crate::kernels::cuda::CudaContext,
    stream: &crate::kernels::cuda::DeviceStream,
    headroom_bytes: u64,
    invalidate: impl FnOnce(),
) -> Result<
    crate::family::mem::residency_transition::WholeLayerPromotionOutcome,
    (Vec<u32>, EngError),
> {
    let (Some(store), Some(heat)) = (store, heat) else {
        return Ok(Default::default());
    };
    match heat.with_epoch_tracker(|tracker| {
        store.promote_whole_layers_for_headroom(ctx, stream, tracker, headroom_bytes, invalidate)
    }) {
        Some(res) => res,
        None => Ok(Default::default()),
    }
}

/// Executes an [`ExpertResidencyOp`] against a step device's shared
/// [`super::expert_store::CompactedExpertStore`] and [`super::moe_heat_gpu::StepMoeHeat`],
/// preserving atomic invalidation and rollback semantics across families.
#[cfg(feature = "native-cuda")]
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_cuda_expert_residency_op(
    store: &mut Option<super::expert_store::CompactedExpertStore>,
    heat: Option<&super::moe_heat_gpu::StepMoeHeat>,
    ctx: &crate::kernels::cuda::CudaContext,
    stream: &crate::kernels::cuda::DeviceStream,
    family: &str,
    prefill_chunk_tokens: usize,
    cold_boot_reserved_bytes: u64,
    prefer_prefill_restore: bool,
    op: ExpertResidencyOp<'_>,
    mut invalidate: impl FnMut(),
) -> Result<ExpertResidencyOpResult, (Vec<u32>, EngError)> {
    match op {
        ExpertResidencyOp::EvictWholeLayers { deficit_bytes } => {
            let layers = moe_evict_whole_layers(
                store.as_mut(),
                heat,
                ctx,
                stream,
                deficit_bytes,
                &mut invalidate,
            )
            .map_err(|err| (Vec::new(), err))?;
            Ok(ExpertResidencyOpResult {
                layers,
                ..ExpertResidencyOpResult::default()
            })
        }
        ExpertResidencyOp::PromoteWholeLayers { headroom_bytes } => {
            let promotion = moe_promote_whole_layers(
                store.as_mut(),
                heat,
                ctx,
                stream,
                headroom_bytes.saturating_add(cold_boot_reserved_bytes),
                invalidate,
            )?;
            Ok(ExpertResidencyOpResult {
                bytes: promotion.bytes_migrated,
                promotion,
                ..ExpertResidencyOpResult::default()
            })
        }
        ExpertResidencyOp::EvictSpecificLayers { layers } => {
            let bytes =
                moe_evict_specific_layers(store.as_mut(), heat, ctx, stream, layers, invalidate);
            Ok(ExpertResidencyOpResult {
                bytes,
                ..ExpertResidencyOpResult::default()
            })
        }
        ExpertResidencyOp::RefillCache { slack_bytes } => {
            let usable = slack_bytes.saturating_sub(cold_boot_reserved_bytes);
            if usable == 0 {
                return Ok(ExpertResidencyOpResult::default());
            }
            let ((slots, bytes), partial_err) = moe_run_demand(
                store,
                heat,
                ctx,
                stream,
                family,
                None,
                Some((usable, prefer_prefill_restore)),
                None,
                false,
                prefill_chunk_tokens,
                invalidate,
            )
            .map_err(|err| (Vec::new(), err))?;
            if let Some(err) = partial_err {
                return Err((Vec::new(), err));
            }
            Ok(ExpertResidencyOpResult {
                bytes,
                restored_slots: slots,
                ..ExpertResidencyOpResult::default()
            })
        }
        ExpertResidencyOp::ReclaimDemand {
            deficit_bytes,
            pool_free_cells,
            protected_commitments,
            prefill_active,
        } => {
            let ((slots, bytes), partial_err) = moe_run_demand(
                store,
                heat,
                ctx,
                stream,
                family,
                Some((deficit_bytes, pool_free_cells)),
                None,
                Some(protected_commitments),
                prefill_active,
                prefill_chunk_tokens,
                invalidate,
            )
            .map_err(|err| (Vec::new(), err))?;
            Ok(ExpertResidencyOpResult {
                bytes,
                restored_slots: slots,
                partial_err,
                ..ExpertResidencyOpResult::default()
            })
        }
        ExpertResidencyOp::RestoreSlack {
            slack_bytes,
            prefill_active,
        } => {
            let usable = slack_bytes.saturating_sub(cold_boot_reserved_bytes);
            let ((slots, bytes), partial_err) = moe_run_demand(
                store,
                heat,
                ctx,
                stream,
                family,
                None,
                Some((usable, prefer_prefill_restore)),
                None,
                prefill_active,
                prefill_chunk_tokens,
                invalidate,
            )
            .map_err(|err| (Vec::new(), err))?;
            Ok(ExpertResidencyOpResult {
                bytes,
                restored_slots: slots,
                partial_err,
                ..ExpertResidencyOpResult::default()
            })
        }
    }
}

/// Shared CUDA helper demoting explicit `layers` back toward compacted residency.
#[cfg(feature = "native-cuda")]
pub(crate) fn moe_evict_specific_layers(
    store: Option<&mut super::expert_store::CompactedExpertStore>,
    heat: Option<&super::moe_heat_gpu::StepMoeHeat>,
    ctx: &crate::kernels::cuda::CudaContext,
    stream: &crate::kernels::cuda::DeviceStream,
    layers: &[u32],
    invalidate: impl FnOnce(),
) -> u64 {
    let (Some(store), Some(heat)) = (store, heat) else {
        return 0;
    };
    heat.with_epoch_tracker(|tracker| {
        store.evict_specific_layers(ctx, stream, tracker, layers, invalidate)
    })
    .unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_moe_geometry() -> ResidencyGeometry {
        // 24 physical MoE layers (core layers 6..18 visited 3x/token, outer layers 1x/token),
        // 128 experts/layer, 192 MiB/layer (total 4,608 MiB expert weights).
        let mut visits = vec![1usize; 24];
        for v in visits.iter_mut().take(18).skip(6) {
            *v = 3;
        }
        let layer_bytes = vec![192 * 1024 * 1024; 24];
        ResidencyGeometry::new(layer_bytes, visits, 128, 3_000 * 1024 * 1024).expect("geometry")
    }

    fn build_coordinator_at_ceiling(
        logical_max_tokens: usize,
        phase_enabled: bool,
    ) -> StepProgressiveKvCoordinator {
        build_coordinator_with_step(logical_max_tokens, phase_enabled, None)
    }

    fn build_coordinator_with_step(
        logical_max_tokens: usize,
        phase_enabled: bool,
        step_tokens: Option<usize>,
    ) -> StepProgressiveKvCoordinator {
        // Arbitrable VRAM: 5,120 MiB shared between KV and routed experts.
        // KV rate: 10,880 B/tok + 64 MiB fixed base (262K KV = ~2,784 MiB, leaving >2.3 GiB experts).
        let env = StepProgressiveKvEnv {
            override_enabled: Some(true),
            phase_override_enabled: Some(phase_enabled),
            initial_physical_tokens: 16_384,
            block_tokens: 128,
            growth_headroom_tokens: 512,
            growth_step_tokens: step_tokens,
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
        let phase_spec = PhaseResidencySpec {
            config: env.resolved_phase_config(QUALIFIED_DEFAULT_PHASE_RESIDENCY),
            ..PhaseResidencySpec::default()
        };
        StepProgressiveKvCoordinator::new(
            cfg,
            sample_moe_geometry(),
            env.cache_fraction,
            Some(phase_spec),
        )
        .expect("coordinator")
    }

    #[test]
    fn token_zero_expert_budget_is_identical_across_64k_128k_and_262k_ceilings() {
        let c16 = build_coordinator_at_ceiling(16_384, false);
        let c64 = build_coordinator_at_ceiling(65_536, false);
        let c128 = build_coordinator_at_ceiling(131_072, false);
        let c262 = build_coordinator_at_ceiling(262_144, false);

        for c in [&c64, &c128, &c262] {
            assert_eq!(c.physical_tokens(), 16_384);
            assert_eq!(c.current_kv_bytes(), c16.current_kv_bytes());
            assert_eq!(
                c.current_expert_budget_bytes(),
                c16.current_expert_budget_bytes(),
                "token-0 expert budget at {} ceiling must equal 16K short-context budget",
                c.logical_max_tokens()
            );
            assert_eq!(
                c.current_allocation(),
                c16.current_allocation(),
                "token-0 ResidencyAllocation must be identical across ceilings"
            );
        }

        // Savings relative to static upfront ceiling reservation grow monotonically with ceiling.
        assert_eq!(c16.saved_vs_fixed_bytes(), 0);
        assert!(c64.saved_vs_fixed_bytes() > 500 * 1024 * 1024);
        assert!(c128.saved_vs_fixed_bytes() > c64.saved_vs_fixed_bytes());
        assert!(c262.saved_vs_fixed_bytes() > c128.saved_vs_fixed_bytes());
    }

    #[test]
    fn rung_growth_16k_to_262k_strictly_honors_arbitrable_vram_invariant() {
        let mut coord = build_coordinator_at_ceiling(262_144, true);
        let cap = coord.total_arbitrable_bytes();
        assert_eq!(coord.physical_tokens(), 16_384);
        assert!(coord.current_kv_bytes() + coord.current_allocation().total_bytes() <= cap);

        // Staying well below 16K triggers zero growth steps.
        assert!(coord.reserve_turn(1, 0, 12_000).unwrap().is_none());
        assert_eq!(coord.physical_tokens(), 16_384);
        coord.finish_turn(1, 12_000).unwrap();

        // Cross each rung boundary: 16K -> 32K -> 64K -> 128K -> 262K.
        let expected_rungs = [
            (16_000usize, 32_768usize),
            (32_400, 65_536),
            (65_200, 131_072),
            (130_800, 262_144),
        ];
        let mut prev_expert_budget = coord.current_expert_budget_bytes();
        for (req_tokens, expected_rung) in expected_rungs {
            let cur_pop = coord.session_state(1).0;
            let turn_credit = req_tokens - cur_pop;
            let step = coord
                .reserve_turn(1, cur_pop, turn_credit)
                .unwrap()
                .expect("expected rung transition");
            assert_eq!(step.new_physical_tokens, expected_rung);
            assert!(step.new_expert_budget_bytes < prev_expert_budget);
            assert_eq!(step.new_kv_bytes + step.new_expert_budget_bytes, cap);
            assert!(
                step.new_kv_bytes + coord.current_allocation().total_bytes() <= cap,
                "decode residency allocation exceeded arbitrable cap at rung {expected_rung}"
            );
            // Switch into PrefillWholeLayer and verify prefill allocation also stays within cap.
            let dec = coord
                .step_turn(
                    WorkloadTurn {
                        fresh_prefill_tokens: 8_192,
                        decode_tokens: 0,
                        cold_storage: false,
                    },
                    512 * 1024 * 1024,
                )
                .expect("phase controller attached");
            assert!(
                step.new_kv_bytes + coord.active_residency_allocation().total_bytes() <= cap,
                "active phase allocation ({:?}) exceeded arbitrable cap at rung {expected_rung}",
                dec.chosen_mode
            );
            prev_expert_budget = step.new_expert_budget_bytes;
            coord.finish_turn(1, req_tokens).unwrap();
        }

        assert_eq!(coord.physical_tokens(), 262_144);
        assert_eq!(coord.saved_vs_fixed_bytes(), 0);
        assert_eq!(coord.snapshot().rung_transitions, 4);
        assert_eq!(coord.config().logical_max_tokens, 262_144);
        assert_eq!(
            coord.last_growth().map(|g| g.new_physical_tokens),
            Some(262_144)
        );
        assert!(coord.current_residency_mode().is_some());
        coord.observe_throughput(ResidencyMode::DecodeAdaptiveCache, Some(18.0), Some(14.0));
        coord.observe_migration_bandwidth(256 << 20, 25.0, false);
    }

    #[test]
    fn additive_growth_step_reaches_ceiling_in_small_steps_within_arbitrable_vram() {
        let mut coord = build_coordinator_with_step(262_144, false, Some(16_384));
        let cap = coord.total_arbitrable_bytes();
        assert_eq!(coord.physical_tokens(), 16_384);
        assert_eq!(coord.config().growth_step_tokens, Some(16_384));

        // Each turn crosses one 16K boundary, so every rung grows by 16K instead of doubling.
        let requests = [
            16_000usize,
            32_400,
            48_800,
            65_200,
            81_600,
            98_000,
            114_400,
            130_800,
            147_200,
            163_600,
            180_000,
            196_400,
            212_800,
            229_200,
            245_600,
        ];
        let mut expected_rung = 32_768usize;
        for req_tokens in requests {
            let cur_pop = coord.session_state(1).0;
            let step = coord
                .reserve_turn(1, cur_pop, req_tokens - cur_pop)
                .unwrap()
                .expect("expected rung transition");
            assert_eq!(step.new_physical_tokens, expected_rung);
            assert_eq!(step.new_kv_bytes + step.new_expert_budget_bytes, cap);
            assert!(
                step.new_kv_bytes + coord.current_allocation().total_bytes() <= cap,
                "decode residency allocation exceeded arbitrable cap at rung {expected_rung}"
            );
            coord.finish_turn(1, req_tokens).unwrap();
            expected_rung += 16_384;
        }

        assert_eq!(coord.physical_tokens(), 262_144);
        assert_eq!(coord.snapshot().rung_transitions, requests.len() as u64);
        assert_eq!(coord.saved_vs_fixed_bytes(), 0);
    }

    #[test]
    fn additive_growth_step_reserves_less_than_the_doubling_for_a_small_overshoot() {
        let mut additive = build_coordinator_with_step(262_144, false, Some(16_384));
        let mut doubling = build_coordinator_at_ceiling(262_144, false);
        for coord in [&mut additive, &mut doubling] {
            coord.reserve_turn(1, 0, 12_000).unwrap();
            coord.finish_turn(1, 12_000).unwrap();
            let cur_pop = coord.session_state(1).0;
            coord.reserve_turn(1, cur_pop, 130_500 - cur_pop).unwrap();
            coord.finish_turn(1, 130_500).unwrap();
        }
        assert_eq!(additive.physical_tokens(), 131_072);
        assert_eq!(doubling.physical_tokens(), 131_072);

        // 134,028 tokens: a 3% overshoot of the 131,072 rung.
        let step_additive = additive.reserve_turn(1, 130_500, 3_528).unwrap().unwrap();
        let step_doubling = doubling.reserve_turn(1, 130_500, 3_528).unwrap().unwrap();
        assert_eq!(step_additive.new_physical_tokens, 147_456);
        assert_eq!(step_doubling.new_physical_tokens, 262_144);
        assert!(step_additive.added_kv_bytes < step_doubling.added_kv_bytes / 4);
    }

    #[test]
    fn reservation_credits_preserve_invariants_across_concurrency_and_cancellation() {
        let mut coord = build_coordinator_at_ceiling(131_072, true);
        assert_eq!(coord.physical_tokens(), 16_384);

        // Session 1 reserves 10,000 tokens -> fits inside 16K rung.
        assert!(coord.reserve_turn(1, 0, 10_000).unwrap().is_none());
        assert_eq!(coord.populated_tokens(), 0);
        assert_eq!(coord.committed_turn_credits(), 10_000);
        assert_eq!(coord.outstanding_credits(), 10_000);

        // Session 1 populates 6,000 tokens during chunked prefill -> 4,000 turn credit remains,
        // total outstanding stays 10,000.
        assert!(coord.advance_populated(1, 6_000).unwrap().is_none());
        assert_eq!(coord.session_state(1), (6_000, 4_000));
        assert_eq!(coord.outstanding_credits(), 10_000);

        // Concurrent Session 2 admits a turn with 8,000 credit -> 10,000 + 8,000 = 18,000 > 16K!
        // Arbitrator contracts expert budget BEFORE Session 2's credit commits.
        let growth = coord
            .reserve_turn(2, 0, 8_000)
            .unwrap()
            .expect("concurrent turn credit must trigger 16K -> 32K rung");
        assert_eq!(growth.old_physical_tokens, 16_384);
        assert_eq!(growth.new_physical_tokens, 32_768);
        assert_eq!(coord.populated_tokens(), 6_000);
        assert_eq!(coord.committed_turn_credits(), 12_000);
        assert_eq!(coord.outstanding_credits(), 18_000);

        // Session 3 attempts an over-ceiling reservation (120,000 tokens -> 138,000 > 131,072):
        // rejected atomically without mutating Session 1 or Session 2 credits!
        assert!(coord.reserve_turn(3, 0, 120_000).is_err());
        assert_eq!(coord.outstanding_credits(), 18_000);
        assert_eq!(coord.session_state(3), (0, 0));

        // Session 2 prefills 3,000 tokens and is then cancelled mid-turn, rolling back to 0!
        assert!(coord.advance_populated(2, 3_000).unwrap().is_none());
        assert_eq!(coord.session_state(2), (3_000, 5_000));
        coord.cancel_turn(2, 0);
        assert_eq!(coord.session_state(2), (0, 0));
        assert_eq!(coord.populated_tokens(), 6_000);
        assert_eq!(coord.committed_turn_credits(), 4_000);
        assert_eq!(coord.outstanding_credits(), 10_000);

        // Session 1 completes its turn early at 7,500 tokens -> unused 2,500 credit is released!
        coord.finish_turn(1, 7_500).unwrap();
        assert_eq!(coord.session_state(1), (7_500, 0));
        assert_eq!(coord.populated_tokens(), 7_500);
        assert_eq!(coord.committed_turn_credits(), 0);
        assert_eq!(coord.outstanding_credits(), 7_500);

        // Releasing Session 1 returns coordinator to zero outstanding credits.
        coord.release_session(1);
        assert_eq!(coord.outstanding_credits(), 0);
    }

    #[test]
    fn env_parsing_defaults_off_and_clamps_non_power_of_two_ceilings() {
        let live_env = StepProgressiveKvEnv::from_env().expect("read process env");
        assert!(live_env.initial_physical_tokens >= 1);
        let def =
            StepProgressiveKvEnv::parse_env(None, None, PhaseResidencyConfig::default()).unwrap();
        assert_eq!(def.override_enabled, None);
        assert!(!def.enabled());
        assert!(!def.is_enabled(false));
        assert!(
            def.is_enabled(true),
            "None override follows qualified path default"
        );
        assert_eq!(def.initial_physical_tokens, DEFAULT_INITIAL_PHYSICAL_TOKENS);

        // Explicit 0 acts as a rollback override even on a qualified-default-on path.
        let forced_off =
            StepProgressiveKvEnv::parse_env(Some("0"), None, PhaseResidencyConfig::default())
                .unwrap();
        assert_eq!(forced_off.override_enabled, Some(false));
        assert!(!forced_off.is_enabled(true));

        let on = StepProgressiveKvEnv::parse_env(
            Some("1"),
            Some("8192"),
            PhaseResidencyConfig {
                enabled: true,
                ..PhaseResidencyConfig::default()
            },
        )
        .unwrap();
        assert_eq!(on.override_enabled, Some(true));
        assert!(on.enabled());
        assert!(on.is_enabled(false));
        assert_eq!(on.initial_physical_tokens, 8_192);
        // Short logical ceiling below 8,192 clamps cleanly to logical_max_tokens.
        assert_eq!(on.effective_initial_tokens(4_096), 4_096);
        let short_cfg = on
            .build_kv_config(10_000, 0, 1024, 64 * 1024 * 1024)
            .unwrap();
        let mut short_arb = ProgressiveKvArbitrator::new(
            short_cfg,
            sample_moe_geometry(),
            DEFAULT_DECODE_CACHE_FRACTION,
        )
        .unwrap();
        let s = short_arb.ensure_capacity(10_000).unwrap().unwrap();
        assert_eq!(s.new_physical_tokens, 10_000);

        assert!(
            StepProgressiveKvEnv::parse_env(Some("invalid"), None, PhaseResidencyConfig::default())
                .is_err()
        );
        assert!(
            StepProgressiveKvEnv::parse_env(Some("1"), Some("0"), PhaseResidencyConfig::default())
                .is_err()
        );
    }

    #[test]
    fn explicit_progressive_kv_fails_closed_on_integrated_hardware_only() {
        check_explicit_progressive_kv_hardware_eligibility(false)
            .expect("discrete hardware stays eligible for explicit opt-in");
        let err = check_explicit_progressive_kv_hardware_eligibility(true)
            .expect_err("integrated hardware must fail closed until unified ledger qualifies");
        assert!(
            matches!(err, EngError::BadRequest(ref msg) if msg.contains("integrated/unified-memory")),
            "expected BadRequest naming integrated guard, got {err:?}"
        );
    }

    #[test]
    fn discrete_cuda_auto_enables_progressive_kv_and_phase_residency_with_rollback() {
        assert!(qualified_default_step_progressive_kv_for_cuda(false));
        assert!(!qualified_default_step_progressive_kv_for_cuda(true));
        assert!(qualified_default_phase_residency_for_cuda(
            false, true, false
        ));
        assert!(
            !qualified_default_phase_residency_for_cuda(false, true, true),
            "full-fit models must retain direct resident execution"
        );
        assert!(!qualified_default_phase_residency_for_cuda(
            false, false, false
        ));
        assert!(!qualified_default_phase_residency_for_cuda(
            true, true, false
        ));

        // Unset env automatically activates progressive KV on discrete CUDA and gracefully caps
        // plan_trained to initial_physical_tokens while leaving plan_requested = None.
        let unset = StepProgressiveKvEnv::default();
        assert_eq!(
            initial_budget_for_progressive_kv_policy(None, 131_072, &unset, false).unwrap(),
            (true, DEFAULT_INITIAL_PHYSICAL_TOKENS, None)
        );
        assert_eq!(
            initial_budget_for_progressive_kv_policy(Some(65_536), 131_072, &unset, false).unwrap(),
            (true, DEFAULT_INITIAL_PHYSICAL_TOKENS, None)
        );
        assert_eq!(
            initial_budget_for_progressive_kv_policy(Some(8_192), 131_072, &unset, false).unwrap(),
            (true, 131_072, Some(8_192))
        );
        // Invalid requests remain untouched so plan_context returns BadRequest.
        assert_eq!(
            initial_budget_for_progressive_kv_policy(Some(0), 131_072, &unset, false).unwrap(),
            (true, 131_072, Some(0))
        );
        assert_eq!(
            initial_budget_for_progressive_kv_policy(Some(200_000), 131_072, &unset, false)
                .unwrap(),
            (true, 131_072, Some(200_000))
        );
        // Integrated CUDA stays silently off when unset, and fails closed on explicit =1.
        assert_eq!(
            initial_budget_for_progressive_kv_policy(None, 131_072, &unset, true).unwrap(),
            (false, 131_072, None)
        );
        let forced_on =
            StepProgressiveKvEnv::parse_env(Some("1"), None, PhaseResidencyConfig::default())
                .unwrap();
        assert!(initial_budget_for_progressive_kv_policy(None, 131_072, &forced_on, true).is_err());

        // Explicit =0 rollback disables progressive KV even on discrete CUDA.
        let forced_off =
            StepProgressiveKvEnv::parse_env(Some("0"), None, PhaseResidencyConfig::default())
                .unwrap();
        assert_eq!(
            initial_budget_for_progressive_kv_policy(None, 131_072, &forced_off, false).unwrap(),
            (false, 131_072, None)
        );

        // Non-full-fit discrete CUDA activates BOTH progressive KV and phase residency with env unset.
        let geom = sample_moe_geometry();
        assert!(!geom.full_expert_fit());
        let coord = build_step_progressive_kv_from_rates_with_defaults(
            0,
            1024,
            131_072,
            geom.expert_budget_bytes + 32 * 1024 * 1024,
            geom.clone(),
            &unset,
            qualified_default_step_progressive_kv_for_cuda(false),
            qualified_default_phase_residency_for_cuda(false, true, geom.full_expert_fit()),
            None,
        )
        .unwrap()
        .expect("discrete CUDA auto-enables progressive KV with env unset");
        assert!(
            coord.current_residency_mode().is_some(),
            "discrete CUDA non-full-fit compacted store must auto-enable phase residency with env unset"
        );

        // Explicit FIFI_PHASE_RESIDENCY=0 rolls back phase residency while progressive KV stays on.
        let phase_off = StepProgressiveKvEnv::parse_env(
            None,
            None,
            PhaseResidencyConfig::parse_env(Some("0"), None, None, None).unwrap(),
        )
        .unwrap();
        let coord_phase_off = build_step_progressive_kv_from_rates_with_defaults(
            0,
            1024,
            131_072,
            geom.expert_budget_bytes + 32 * 1024 * 1024,
            geom.clone(),
            &phase_off,
            qualified_default_step_progressive_kv_for_cuda(false),
            qualified_default_phase_residency_for_cuda(false, true, geom.full_expert_fit()),
            None,
        )
        .unwrap()
        .expect("progressive KV stays active when only phase residency is rolled back");
        assert!(
            coord_phase_off.current_residency_mode().is_none(),
            "FIFI_PHASE_RESIDENCY=0 must roll back automatic phase residency"
        );
    }
}
