//! Shared multi-session [`PartHost`] adapter over [`MetalStepRunner`] and [`MetalTokenStepper`].
//!
//! Keeps weights, compute pipelines, scratch allocations, and the single [`MetalContext`] adapter
//! lease shared across sessions. Gives each session its own [`MetalPart`] (`State`, cursor,
//! streaming restore slot, and optional `MetalNgramState`). All execution stays inside `fifi` library code with zero server
//! dependencies. Multi-row batched decode stays off by default behind `FIFI_METAL_BATCHED_WINDOW`.

use std::sync::{Arc, atomic::AtomicBool};

use super::metal_runner::{MetalNgramState, MetalStepRunner, MetalTokenStepper};
use super::state::State;
use super::state_disk::{HostSnapshotReuse, RowStreamingReassembler};
use crate::EngError;
use crate::family::executor::{
    AsyncDiskPromoteStart, BackgroundPhase, ExecutorOps, GenerationState, PrefillPairOutcome,
    SerialDecode, SessionCapacityBounds,
};
use crate::family::kv_disk::SharedDiskBudget;
use crate::family::mem::resource_ledger::ResourceLedger;
use crate::family::pooled_sessions::{PartHost, PooledSession, PooledSessions};
use crate::family::sampler::Sampler;
use crate::family::scoring::{CompactRow, ScoreOutput, ScoreRequest};
use crate::family::session::{DecodeSession, Kept, SaveKind, StoreLimits, TokenStepper};
use crate::family::session_park::{AnchorKind, SessionParkStore, SessionParkTelemetry};
use crate::kernels::metal::DeviceBuffer as MetalBuffer;
use crate::sched::job::{DormantReport, PrefixReport};
use crate::sched::slo::PrefixCatalogEntry;
use crate::tokenizer::DecodeBatch;

type Result<T, E = EngError> = std::result::Result<T, E>;

pub(crate) use super::metal_serve::METAL_POOLED_SESSIONS_ENV;

/// Parses `FIFI_METAL_POOLED_SESSIONS` (`0`/unset/empty => off, `1` => `Some(2)`, integer `N >= 2`
/// => `Some(N)`).
pub(crate) fn parse_metal_pooled_sessions(raw: Option<&str>) -> Result<Option<usize>, EngError> {
    match raw.map(str::trim) {
        None | Some("") | Some("0") => Ok(None),
        Some("1") => Ok(Some(2)),
        Some(s) if !s.starts_with('0') && s.bytes().all(|b| b.is_ascii_digit()) => {
            match s.parse::<usize>() {
                Ok(n) if n >= 2 => Ok(Some(n)),
                _ => Err(EngError::BadRequest(format!(
                    "engine config: {METAL_POOLED_SESSIONS_ENV} must be 0, 1, or an integer >= 2, got {s:?}"
                ))),
            }
        }
        Some(other) => Err(EngError::BadRequest(format!(
            "engine config: {METAL_POOLED_SESSIONS_ENV} must be 0, 1, or an integer >= 2, got {other:?}"
        ))),
    }
}

/// Reads `FIFI_METAL_POOLED_SESSIONS` from the process environment.
pub(crate) fn metal_pooled_sessions_from_env() -> Result<Option<usize>, EngError> {
    metal_pooled_sessions_env(std::env::var(METAL_POOLED_SESSIONS_ENV))
}

/// The environment read of `METAL_POOLED_SESSIONS_ENV`. The value is a parameter, so a value that
/// is not Unicode has a test.
fn metal_pooled_sessions_env(
    value: Result<String, std::env::VarError>,
) -> Result<Option<usize>, EngError> {
    let read = crate::env_switch::read_env_opt(METAL_POOLED_SESSIONS_ENV, value)
        .map_err(EngError::BadRequest)?;
    match read {
        Some(val) => parse_metal_pooled_sessions(Some(&val)),
        None => Ok(None),
    }
}

/// One sequence's carried device state on a shared [`MetalStepRunner`].
pub(crate) struct MetalPart {
    state: State<MetalBuffer>,
    fed: usize,
    failed: bool,
    generation: u64,
    forward_steer_scale: Option<f32>,
    streaming_restore: Option<RowStreamingReassembler>,
    ngram: Option<MetalNgramState>,
}

/// Host-backed [`SessionParkStore`] paired with the chunk size it was opened under.
pub(crate) struct MetalSessionPark {
    pub(crate) store: SessionParkStore,
    pub(crate) block_tokens: usize,
}

/// Shared [`PartHost`] over [`SerialDecode<MetalTokenStepper>`] using one [`MetalContext`] lease.
pub(crate) struct MetalPartHost {
    serial: SerialDecode<MetalTokenStepper>,
    ceiling_cells: usize,
    eos: Arc<[u32]>,
    sampler_vocab: usize,
    ledger: Arc<ResourceLedger>,
    batched_window: bool,
    reuse: Option<HostSnapshotReuse>,
    park: Option<MetalSessionPark>,
}

impl MetalPartHost {
    /// Wraps a warmed `serial` executor and its authoritative `ledger` for pooled Metal serving.
    pub(crate) fn new(
        serial: SerialDecode<MetalTokenStepper>,
        eos: Vec<u32>,
        sampler_vocab: usize,
        ceiling_cells: usize,
        ledger: Arc<ResourceLedger>,
    ) -> Self {
        Self {
            serial,
            ceiling_cells,
            eos: Arc::from(eos),
            sampler_vocab,
            ledger,
            batched_window: false,
            reuse: None,
            park: None,
        }
    }

    /// Opts this pooled host into multi-row batched Metal decode windows.
    pub(crate) fn with_batched_window(mut self, enabled: bool) -> Self {
        self.batched_window = enabled;
        self
    }

    /// Attaches a full-KV [`HostSnapshotReuse`] store for pooled Metal prefix reuse.
    pub(crate) fn with_snapshot_reuse(mut self, reuse: HostSnapshotReuse) -> Self {
        self.reuse = Some(reuse);
        self
    }

    /// Attaches a Honeycomb [`MetalSessionPark`] store for pooled Metal session parking.
    pub(crate) fn with_session_park(mut self, park: MetalSessionPark) -> Self {
        self.park = Some(park);
        self
    }

    pub(crate) fn runner(&self) -> &MetalStepRunner {
        self.serial.step().runner()
    }

    fn finish_cassette_swap(
        &mut self,
        outcome: super::cassette::CassetteApplyOutcome,
    ) -> super::cassette::CassetteApplyOutcome {
        if outcome.invalidated {
            if let Some(reuse) = self.reuse.as_mut() {
                reuse.on_cassette_swap(outcome.active_after);
            }
            if let Some(park) = self.park.as_mut() {
                park.store.clear_all_anchors();
            }
        }
        outcome
    }
}

/// Opens a standalone pooled Metal executor and its initial session without any server wrapper.
pub(crate) fn open_metal_pooled_sessions(
    mut host: MetalPartHost,
    max_seqs: usize,
    allow_single: bool,
) -> Result<(PooledSessions<MetalPartHost>, PooledSession<MetalPart>), EngError> {
    if !host.batched_window && super::metal_window::metal_batched_window_from_env()? {
        host.batched_window = true;
    }
    PooledSessions::new(host, DecodeSession::default(), max_seqs, allow_single)
}

impl ExecutorOps for MetalPartHost {
    type Session = DecodeSession;

    fn accounting_slot(&self) -> Option<crate::family::mem::accounting_report::AccountingSlot> {
        self.serial.accounting_slot()
    }

    fn enforces_output_constraints(&self) -> bool {
        self.serial.enforces_output_constraints()
    }

    fn numerical_terms(&self) -> Option<crate::family::execution_identity::NumericalTerms> {
        self.serial.numerical_terms()
    }

    fn residency_degradation(&self) -> Option<String> {
        self.serial.residency_degradation()
    }

    fn prefill_bank_report(&self) -> Option<crate::sched::job::PrefillBankReport> {
        self.serial.prefill_bank_report()
    }

    fn layer_visit_report(&self) -> Option<crate::sched::job::LayerVisitReport> {
        self.serial.layer_visit_report()
    }

    fn moe_heat_report(&self) -> Option<crate::family::mem::moe_heat::MoeHeatReport> {
        self.serial.moe_heat_report()
    }

    fn moe_evict_report(&self) -> Option<crate::family::mem::moe_evict::MoeEvictReport> {
        self.serial.moe_evict_report()
    }

    fn check_prompt(&self, prompt_tokens: usize) -> Result<()> {
        self.serial.check_prompt(prompt_tokens)
    }

    fn history<'s>(&self, st: &'s Self::Session) -> &'s [u32] {
        self.serial.history(st)
    }

    fn state_positions(&self, st: &Self::Session) -> Option<(usize, Option<u32>)> {
        self.serial.state_positions(st)
    }

    fn reset(&mut self, st: &mut Self::Session) -> Result<()> {
        self.serial.reset(st)
    }

    fn reset_for_request(
        &mut self,
        st: &mut Self::Session,
        prompt_tokens: usize,
        completion_limit: Option<u32>,
        has_prefix_boundary: bool,
    ) -> Result<()> {
        self.serial
            .reset_for_request(st, prompt_tokens, completion_limit, has_prefix_boundary)
    }

    fn set_tenant_scope(&mut self, scope: Option<&str>) {
        self.serial.set_tenant_scope(scope);
        if let Some(reuse) = self.reuse.as_mut() {
            reuse.set_tenant_scope(scope);
        }
        if let Some(park) = self.park.as_mut() {
            park.store.set_tenant_scope(scope);
        }
    }

    fn apply_cassette(
        &mut self,
        op: &super::cassette::CassetteSelectOp,
    ) -> super::cassette::CassetteApplyOutcome {
        let outcome = ExecutorOps::apply_cassette(&mut self.serial, op);
        self.finish_cassette_swap(outcome)
    }

    fn resolve_forward_steer_effort(
        &self,
        effort: Option<crate::tokenizer::ReasoningEffort>,
    ) -> Result<Option<(f32, bool)>> {
        self.serial.resolve_forward_steer_effort(effort)
    }

    fn set_reasoning_effort(
        &mut self,
        st: &mut Self::Session,
        effort: Option<crate::tokenizer::ReasoningEffort>,
    ) -> Result<()> {
        self.serial.set_reasoning_effort(st, effort)
    }

    fn prefill(&mut self, st: &mut Self::Session, toks: &[u32]) -> Result<()> {
        self.serial.prefill(st, toks)
    }

    fn prefill_for_decode(&mut self, st: &mut Self::Session, toks: &[u32]) -> Result<()> {
        self.serial.prefill_for_decode(st, toks)
    }

    fn try_prefill_pair(
        &mut self,
        st: &mut Self::Session,
        tokens: &[u32],
        first_piece: usize,
        cancel: &AtomicBool,
    ) -> Result<PrefillPairOutcome> {
        self.serial
            .try_prefill_pair(st, tokens, first_piece, cancel)
    }

    fn decode(
        &mut self,
        st: &mut Self::Session,
        generation: &mut GenerationState,
    ) -> Result<DecodeBatch> {
        self.serial.decode(st, generation)
    }

    fn supports_score(&self) -> bool {
        self.serial.supports_score()
    }

    fn score(
        &mut self,
        st: &mut Self::Session,
        request: &ScoreRequest,
        cancel: &AtomicBool,
    ) -> Result<ScoreOutput> {
        self.serial.score(st, request, cancel)
    }

    fn after_emit(&mut self) -> Result<()> {
        if let Some(reuse) = self.reuse.as_mut() {
            reuse.after_emit();
        }
        Ok(())
    }

    fn moe_heat_counts(&self) -> Option<crate::family::mem::moe_heat::MoeHeatCountsSnapshot> {
        self.serial.moe_heat_counts()
    }

    fn boundary(&mut self, st: &mut Self::Session) {
        self.serial.boundary(st);
    }

    fn prefill_piece(&self) -> Option<usize> {
        self.serial.prefill_piece()
    }

    fn request_prefill_piece(&self, st: &Self::Session) -> Option<std::num::NonZeroUsize> {
        self.serial.request_prefill_piece(st)
    }

    fn prefix_limits(&self) -> StoreLimits {
        self.reuse
            .as_ref()
            .map_or(StoreLimits::NONE, HostSnapshotReuse::prefix_limits)
    }

    fn prefix_store_active(&self) -> bool {
        self.runner().supports_full_kv_snapshot()
            && self
                .reuse
                .as_ref()
                .is_some_and(HostSnapshotReuse::has_prefix)
    }

    fn prefix_block_spacing(&self) -> Option<usize> {
        self.prefix_store_active()
            .then(crate::family::session::prefix_block_spacing)
            .flatten()
    }

    fn save_prefix(&mut self, st: &Self::Session, key: &[u32], kind: SaveKind) -> Result<bool> {
        if !self.prefix_store_active() || self.serial.step().is_failed() {
            return Ok(false);
        }
        let Some(mut reuse) = self.reuse.take() else {
            return Ok(false);
        };
        let fed = self.serial.step().fed();
        let saved = reuse.save(st, fed, key, kind, MetalPartHost::LABEL, || {
            self.serial.step().runner().export_snapshot(fed)
        });
        self.reuse = Some(reuse);
        saved
    }

    fn restore_prefix(&mut self, st: &mut Self::Session, prompt: &[u32]) -> Result<usize> {
        if !self.prefix_store_active() {
            return Ok(0);
        }
        let Some(mut reuse) = self.reuse.take() else {
            return Ok(0);
        };
        let covered = reuse.restore(st, prompt, |snap| {
            let fed = snap.fed();
            if let Err(err) = self.serial.step_mut().runner_mut().import_snapshot(snap) {
                self.serial.step_mut().mark_failed_after_clear();
                return Err(err);
            }
            self.serial.step_mut().set_restored_pos(fed);
            Ok(())
        });
        self.reuse = Some(reuse);
        covered
    }

    fn restore_prefix_under(
        &mut self,
        st: &mut Self::Session,
        prompt: &[u32],
        tip: usize,
    ) -> Result<usize> {
        if !self.prefix_store_active() || tip == 0 {
            return Ok(0);
        }
        let Some(mut reuse) = self.reuse.take() else {
            return Ok(0);
        };
        let covered = reuse.restore_under(st, prompt, tip, |snap| {
            let fed = snap.fed();
            if let Err(err) = self.serial.step_mut().runner_mut().import_snapshot(snap) {
                self.serial.step_mut().mark_failed_after_clear();
                return Err(err);
            }
            self.serial.step_mut().set_restored_pos(fed);
            Ok(())
        });
        self.reuse = Some(reuse);
        covered
    }

    fn prefix_report(&self) -> Option<PrefixReport> {
        self.reuse
            .as_ref()
            .and_then(HostSnapshotReuse::prefix_report)
    }

    fn prefix_catalog(&self) -> Vec<PrefixCatalogEntry> {
        self.reuse
            .as_ref()
            .map_or_else(Vec::new, HostSnapshotReuse::prefix_catalog)
    }

    fn dormant_report(&self) -> Option<DormantReport> {
        self.serial.dormant_report()
    }

    fn kv_dtype_label(&self) -> Option<String> {
        self.serial.kv_dtype_label()
    }

    fn kv_transform(&self) -> crate::family::kv_format::KvTransformMeta {
        self.serial.kv_transform()
    }

    fn evict_one_prefix_entry(&mut self, protect: Option<u64>) -> Option<u64> {
        self.reuse
            .as_mut()
            .and_then(|reuse| reuse.evict_one_prefix_entry(protect))
    }

    fn restored_anchor_of(&self, _st: &Self::Session) -> Option<u64> {
        None
    }

    fn restore_candidate(&self, _prompt: &[u32]) -> Option<u64> {
        None
    }

    fn background_pending(&self) -> bool {
        self.reuse
            .as_ref()
            .is_some_and(HostSnapshotReuse::background_pending)
    }

    fn background_step(&mut self) {
        if let Some(reuse) = self.reuse.as_mut() {
            reuse.background_step();
        }
    }

    fn background_step_phase(&mut self, phase: BackgroundPhase) {
        if let Some(reuse) = self.reuse.as_mut() {
            reuse.background_step_phase(phase);
        }
    }

    fn background_drain(&mut self) {
        if let Some(reuse) = self.reuse.as_mut() {
            reuse.background_drain();
        }
    }

    fn has_disk_tier(&self) -> bool {
        self.runner().supports_full_kv_snapshot()
            && self
                .reuse
                .as_ref()
                .is_some_and(HostSnapshotReuse::has_disk_tier)
    }

    fn start_async_disk_promote(
        &mut self,
        prompt: &[u32],
        tip: Option<usize>,
        cancel: Arc<AtomicBool>,
    ) -> AsyncDiskPromoteStart {
        if !self.runner().supports_full_kv_snapshot() {
            return AsyncDiskPromoteStart::NotNeeded;
        }
        let Some(reuse) = self.reuse.as_mut() else {
            return AsyncDiskPromoteStart::NotNeeded;
        };
        let bounded = match tip {
            Some(0) => return AsyncDiskPromoteStart::NotNeeded,
            Some(t) => &prompt[..prompt.len().min(t.saturating_add(1))],
            None => prompt,
        };
        reuse.start_async_disk_promote(bounded, cancel)
    }

    fn poll_async_disk_promotes(&mut self) -> Vec<(u64, bool)> {
        self.reuse
            .as_mut()
            .map_or_else(Vec::new, HostSnapshotReuse::poll_async_disk_promotes)
    }

    fn cancel_async_disk_promote_id(&mut self, id: u64) {
        if let Some(reuse) = self.reuse.as_mut() {
            reuse.cancel_async_disk_promote_id(id);
        }
    }

    fn cancel_async_disk_promote(&mut self) {
        if let Some(reuse) = self.reuse.as_mut() {
            reuse.cancel_async_disk_promote();
        }
    }

    fn resource_ledger_arc(&self) -> Option<Arc<ResourceLedger>> {
        Some(Arc::clone(&self.ledger))
    }

    fn shared_disk_budget(&mut self) -> Option<Arc<SharedDiskBudget>> {
        self.reuse
            .as_mut()
            .and_then(HostSnapshotReuse::shared_disk_budget)
            .or_else(|| {
                self.park
                    .as_ref()
                    .and_then(|p| p.store.shared_disk_budget())
            })
    }

    fn session_capacity_bounds(&self) -> Option<SessionCapacityBounds> {
        self.serial.session_capacity_bounds()
    }
}

impl TokenStepper for MetalPartHost {
    const OPERATION: &'static str = "metal pooled step";

    fn enforces_output_constraints(&self) -> bool {
        self.serial.step().enforces_output_constraints()
    }

    fn feed(&mut self, token: u32) -> Result<(), EngError> {
        self.serial.step_mut().feed(token)
    }

    fn feed_rows(&mut self, tokens: &[u32]) -> Result<(), EngError> {
        self.serial.step_mut().feed_rows(tokens)
    }

    fn resolve_forward_steer_effort(
        &self,
        effort: Option<crate::tokenizer::ReasoningEffort>,
    ) -> Result<Option<(f32, bool)>, EngError> {
        self.serial.step().resolve_forward_steer_effort(effort)
    }

    fn set_forward_steer_effort(
        &mut self,
        effort: Option<crate::tokenizer::ReasoningEffort>,
    ) -> Result<(), EngError> {
        self.serial.step_mut().set_forward_steer_effort(effort)
    }

    fn set_request_budget(&mut self, prompt_tokens: usize, completion_limit: Option<u32>) {
        self.serial
            .step_mut()
            .set_request_budget(prompt_tokens, completion_limit);
    }

    fn supports_embed_rows(&self) -> bool {
        self.serial.step().supports_embed_rows()
    }

    fn feed_embed_rows(&mut self, rows: &[f32], row_width: usize) -> Result<(), EngError> {
        self.serial.step_mut().feed_embed_rows(rows, row_width)
    }

    fn logits(&mut self, token: u32) -> Result<Vec<f32>, EngError> {
        self.serial.step_mut().logits(token)
    }

    fn supports_compact_scoring(&self) -> bool {
        self.serial.step().supports_compact_scoring()
    }

    fn compact_batch_size(&self) -> usize {
        self.serial.step().compact_batch_size()
    }

    fn compact_rows_batch(
        &mut self,
        inputs: &[u32],
        selected: &[u32],
        sampler_vocab: usize,
    ) -> Result<Option<Vec<CompactRow>>, EngError> {
        self.serial
            .step_mut()
            .compact_rows_batch(inputs, selected, sampler_vocab)
    }

    fn compact_row(
        &mut self,
        token: u32,
        selected: u32,
        sampler_vocab: usize,
    ) -> Result<Option<CompactRow>, EngError> {
        self.serial
            .step_mut()
            .compact_row(token, selected, sampler_vocab)
    }

    fn next_token(
        &mut self,
        token: u32,
        sampler: &mut Sampler,
        sampler_vocab: usize,
    ) -> Result<u32, EngError> {
        self.serial
            .step_mut()
            .next_token(token, sampler, sampler_vocab)
    }

    fn fed(&self) -> usize {
        self.serial.step().fed()
    }

    fn stepper_prefill_piece(&self) -> Option<usize> {
        self.serial.step().stepper_prefill_piece()
    }

    fn reset(&mut self) -> Result<(), EngError> {
        self.serial.step_mut().reset()
    }

    fn kept_bytes(&self) -> Option<u64> {
        self.serial.step().kept_bytes()
    }

    fn keep(&mut self) -> Result<Kept, EngError> {
        self.serial.step_mut().keep()
    }

    fn put_back(&mut self, kept: &Kept) -> Result<(), EngError> {
        self.serial.step_mut().put_back(kept)
    }

    fn kept_generation(&self) -> u64 {
        self.serial.step().kept_generation()
    }

    fn kv_dtype_label(&self) -> Option<String> {
        self.serial.step().kv_dtype_label()
    }

    fn moe_heat_counts(&self) -> Option<crate::family::mem::moe_heat::MoeHeatCountsSnapshot> {
        self.serial.step().moe_heat_counts()
    }

    fn accounting_slot(&self) -> Option<crate::family::mem::accounting_report::AccountingSlot> {
        self.serial.step().accounting_slot()
    }

    fn numerical_terms(&self) -> Option<crate::family::execution_identity::NumericalTerms> {
        self.serial.step().numerical_terms()
    }

    fn residency_degradation(&self) -> Option<String> {
        self.serial.step().residency_degradation()
    }

    fn stepper_prefill_bank_report(&self) -> Option<crate::sched::job::PrefillBankReport> {
        self.serial.step().stepper_prefill_bank_report()
    }

    fn stepper_layer_visit_report(&self) -> Option<crate::sched::job::LayerVisitReport> {
        self.serial.step().stepper_layer_visit_report()
    }

    fn dormant_report(&self) -> Option<DormantReport> {
        self.serial.step().dormant_report()
    }

    fn moe_heat_report(&self) -> Option<crate::family::mem::moe_heat::MoeHeatReport> {
        self.serial.step().moe_heat_report()
    }

    fn moe_evict_report(&self) -> Option<crate::family::mem::moe_evict::MoeEvictReport> {
        self.serial.step().moe_evict_report()
    }

    fn kv_transform(&self) -> crate::family::kv_format::KvTransformMeta {
        self.serial.step().kv_transform()
    }

    fn apply_cassette_op(
        &mut self,
        op: &super::cassette::CassetteSelectOp,
    ) -> super::cassette::CassetteApplyOutcome {
        let outcome = ExecutorOps::apply_cassette(&mut self.serial, op);
        self.finish_cassette_swap(outcome)
    }

    fn on_turn_end(&mut self, aborted: bool) {
        self.serial.step_mut().on_turn_end(aborted);
    }
}

impl PartHost for MetalPartHost {
    type Part = MetalPart;
    const LABEL: &'static str = "metal step";

    fn forward_failed(&self) -> bool {
        self.serial.step().is_failed()
    }

    fn check_sessions(&self) -> Result<(), EngError> {
        if self.runner().is_derived_enabled() {
            return Err(EngError::BadRequest(
                "pooled Metal sessions do not yet support FIFI_KVQ_DERIVED_STATE=1".to_owned(),
            ));
        }
        Ok(())
    }

    fn context_cells(&self) -> usize {
        self.runner().cache_rows()
    }

    fn ceiling_cells(&self) -> usize {
        self.ceiling_cells
    }

    fn new_part(&mut self, cells: usize) -> Result<Self::Part, EngError> {
        let (state, ngram) = self.serial.step().runner().allocate_part_for_cells(cells)?;
        Ok(MetalPart {
            state,
            fed: 0,
            failed: false,
            generation: 0,
            forward_steer_scale: self.runner().default_forward_steer_scale(),
            streaming_restore: None,
            ngram,
        })
    }

    fn swap_part(&mut self, part: &mut Self::Part) {
        if let Err(err) = self.serial.step_mut().swap_part_state(
            &mut part.state,
            &mut part.streaming_restore,
            &mut part.ngram,
            &mut part.fed,
            &mut part.generation,
            &mut part.failed,
        ) {
            eprintln!("metal pooled: swap_part failed: {}", err.describe());
            return;
        }
        self.serial
            .step_mut()
            .runner_mut()
            .swap_forward_steer_scale(&mut part.forward_steer_scale);
    }

    fn grow_part(&mut self, part: &mut Self::Part, cells: usize) -> Result<(), EngError> {
        let grown = self.serial.step_mut().runner_mut().grow_state_for_cells(
            &part.state,
            cells,
            part.fed,
        )?;
        part.state = grown;
        Ok(())
    }

    fn part_cells(part: &Self::Part) -> usize {
        part.state.rows()
    }

    fn part_fed(part: &Self::Part) -> usize {
        part.fed
    }

    fn part_bytes_at(&self, cells: usize) -> u64 {
        self.runner().part_bytes_at(cells)
    }

    fn free_device_bytes(&self) -> Option<u64> {
        let ws = self.runner().recommended_max_working_set_size().ok()? as u64;
        Some(ws.saturating_sub(self.runner().live_bytes() as u64))
    }

    fn total_device_bytes(&self) -> Option<u64> {
        self.runner()
            .recommended_max_working_set_size()
            .ok()
            .map(|b| b as u64)
    }

    fn sync_for_reclaim(&mut self) -> Result<(), EngError> {
        self.serial.step().runner().sync_for_reclaim()
    }

    fn eos_ids(&self) -> Arc<[u32]> {
        Arc::clone(&self.eos)
    }

    fn sampler_vocab(&self) -> usize {
        self.sampler_vocab
    }

    fn embedding_rows(&self) -> usize {
        self.runner().vocab()
    }

    fn batched(&self) -> bool {
        self.batched_window && self.runner().supports_batched_window()
    }

    fn parts_can_batch_together(&self, parts: &[&Self::Part], includes_active: bool) -> bool {
        self.runner().parts_share_forward_steer(
            parts.iter().map(|part| part.forward_steer_scale),
            includes_active,
        )
    }

    fn draws_on_device(&self) -> bool {
        false
    }

    fn direct_window_rows(&self) -> usize {
        self.runner().direct_window_rows()
    }

    fn prefix_store_match_len(&self, prompt: &[u32]) -> usize {
        if !self.runner().supports_full_kv_snapshot() {
            return 0;
        }
        self.reuse
            .as_ref()
            .map_or(0, |reuse| reuse.prefix_store_match_len(prompt))
    }

    fn disk_match_len(&self, prompt: &[u32]) -> usize {
        if !self.runner().supports_full_kv_snapshot() {
            return 0;
        }
        self.reuse
            .as_ref()
            .map_or(0, |reuse| reuse.disk_match_len(prompt))
    }

    fn shared_disk_budget(&mut self) -> Option<Arc<SharedDiskBudget>> {
        self.reuse
            .as_mut()
            .and_then(HostSnapshotReuse::shared_disk_budget)
            .or_else(|| {
                self.park
                    .as_ref()
                    .and_then(|p| p.store.shared_disk_budget())
            })
    }

    fn session_parking_armed(&self) -> bool {
        self.park
            .as_ref()
            .is_some_and(|p| p.store.session_parking_armed())
    }

    fn semantic_anchors_armed(&self) -> bool {
        self.park
            .as_ref()
            .is_some_and(|p| p.store.semantic_anchors_armed())
    }

    fn pressure_demote_armed(&self) -> bool {
        self.park
            .as_ref()
            .is_some_and(|p| p.store.pressure_demote_armed())
    }

    fn peek_semantic_anchor_len(&self, prompt: &[u32], limit: usize) -> usize {
        self.park
            .as_ref()
            .map_or(0, |p| p.store.longest_match_len(prompt, limit))
    }

    fn save_semantic_anchor(
        &mut self,
        _st: &DecodeSession,
        key: &[u32],
        kind: AnchorKind,
        cancel: &AtomicBool,
    ) -> Result<bool, EngError> {
        if self.serial.step().is_failed() {
            return Err(EngError::BadRequest(
                "cannot save semantic anchor on failed pooled Metal session".to_owned(),
            ));
        }
        let Some(mut park) = self.park.take() else {
            return Ok(false);
        };
        let fed = self.serial.step().fed();
        let saved = if fed + 1 != key.len() {
            let _ = park.store.telemetry_arc().take_save_hint();
            Ok(false)
        } else {
            self.serial.step().runner().save_session_park_anchor(
                &mut park.store,
                park.block_tokens,
                fed,
                key,
                kind,
                cancel,
            )
        };
        self.park = Some(park);
        saved
    }

    fn restore_semantic_anchor(
        &mut self,
        st: &mut DecodeSession,
        prompt: &[u32],
        limit: usize,
    ) -> Result<usize, EngError> {
        let Some(mut park) = self.park.take() else {
            return Ok(0);
        };
        let res = self
            .serial
            .step_mut()
            .runner_mut()
            .restore_session_park_anchor(&mut park.store, park.block_tokens, prompt, limit);
        self.park = Some(park);
        let n = res.inspect_err(|_| {
            let _ = self.serial.step_mut().reset();
        })?;
        if n > 0 {
            self.serial.step_mut().set_restored_pos(n - 1);
            st.apply_restored_prefix(&prompt[..n]);
        }
        Ok(n)
    }

    fn session_park_telemetry(&self) -> Option<&Arc<SessionParkTelemetry>> {
        self.park.as_ref().map(|p| p.store.telemetry_arc())
    }

    fn step_parts_logits(
        &mut self,
        parts: &mut [&mut Self::Part],
        tokens: &[u32],
    ) -> Result<Vec<Vec<f32>>> {
        if !self.batched_window {
            return Err(EngError::BadRequest(
                "metal batched window is disabled".to_owned(),
            ));
        }
        if parts.len() != tokens.len() {
            return Err(EngError::BadRequest(
                "metal batched window needs one token per part".to_owned(),
            ));
        }
        for (slot, part) in parts.iter().enumerate() {
            if part.failed {
                return Err(EngError::BadRequest(format!(
                    "metal batched window slot {slot} requires reset"
                )));
            }
            if part.streaming_restore.is_some() {
                return Err(EngError::BadRequest(format!(
                    "metal batched window slot {slot} has an active restore"
                )));
            }
            if part.fed >= part.state.rows() {
                return Err(EngError::ContextLimit(format!(
                    "metal batched window slot {slot} position {} reaches {}",
                    part.fed,
                    part.state.rows()
                )));
            }
        }
        let has_ngram = self.runner().has_ngram();
        let mut states: Vec<&State<MetalBuffer>> = Vec::with_capacity(parts.len());
        let mut positions: Vec<usize> = Vec::with_capacity(parts.len());
        let mut part_scales: Vec<Option<f32>> = Vec::with_capacity(parts.len());
        let mut ngrams: Option<Vec<&mut MetalNgramState>> =
            has_ngram.then(|| Vec::with_capacity(parts.len()));
        for (slot, part) in parts.iter_mut().enumerate() {
            states.push(&part.state);
            positions.push(part.fed);
            part_scales.push(part.forward_steer_scale);
            if let Some(ref mut list) = ngrams {
                let ng = part.ngram.as_mut().ok_or_else(|| {
                    EngError::BadRequest(format!(
                        "metal batched window slot {slot} is missing n-gram PLE state"
                    ))
                })?;
                list.push(ng);
            } else if part.ngram.is_some() {
                return Err(EngError::BadRequest(format!(
                    "metal batched window slot {slot} carries unexpected n-gram PLE state"
                )));
            }
        }
        let prev_steer = self
            .serial
            .step_mut()
            .runner_mut()
            .begin_window_forward_steer(&part_scales)?;
        let result = self.serial.step_mut().runner_mut().step_window_logits(
            &states,
            &positions,
            tokens,
            ngrams.as_deref_mut(),
        );
        self.serial
            .step_mut()
            .runner_mut()
            .restore_forward_steer_scale(prev_steer);
        match result {
            Ok(rows) => {
                for part in parts.iter_mut() {
                    if part.fed == 0 {
                        part.generation = part.generation.saturating_add(1);
                    }
                    part.fed += 1;
                }
                Ok(rows)
            }
            Err(err) => {
                for part in parts.iter_mut() {
                    part.failed = true;
                }
                Err(err)
            }
        }
    }

    fn resource_ledger_arc(&self) -> Option<Arc<ResourceLedger>> {
        Some(Arc::clone(&self.ledger))
    }
}

/// Device-state contract enabling a [`TokenStepper`] wrapped in [`SerialDecode`] to run under
/// shared [`PooledSessions`] via [`SerialPartHost`].
pub(crate) trait SerialPartStepper: TokenStepper + 'static {
    type Part;
    const LABEL: &'static str;

    fn context_cells(&self) -> usize;
    fn new_part(&mut self, cells: usize) -> Result<Self::Part>;
    fn swap_part(&mut self, part: &mut Self::Part);
    fn grow_part(&mut self, part: &mut Self::Part, cells: usize) -> Result<()>;
    fn part_cells(part: &Self::Part) -> usize;
    fn part_fed(part: &Self::Part) -> usize;
    fn part_bytes_at(&self, cells: usize) -> u64;
    fn live_device_bytes(&self) -> u64;
    fn vocab_rows(&self) -> usize;

    /// Reports whether the stepper's last forward failed and invalidated state.
    fn forward_failed(&self) -> bool {
        false
    }

    /// Reports whether this stepper supports batched multi-part decode windows.
    fn batched(&self) -> bool {
        false
    }

    /// Maximum rows passed to one `step_parts_logits` call.
    fn direct_window_rows(&self) -> usize {
        2
    }

    /// Computes next-token logits for `parts` and `tokens` in one batched step.
    ///
    /// Implementers reject mismatched lengths, fewer than two parts, failed parts,
    /// and parts at or past `part_cells` before mutating device state.
    /// Sync host state for parts with unsynced device caches.
    /// Advance part positions only after the step succeeds.
    /// Mark affected parts failed after mid-step backend errors.
    fn step_parts_logits(
        &mut self,
        _parts: &mut [&mut Self::Part],
        _tokens: &[u32],
    ) -> Result<Vec<Vec<f32>>> {
        Err(EngError::BadRequest(
            "serial pooled stepper has no batched logits step".to_owned(),
        ))
    }
}

/// Shared [`PartHost`] + [`ExecutorOps`] adapter over any `SerialDecode<S: SerialPartStepper>`.
pub(crate) struct SerialPartHost<S: SerialPartStepper> {
    serial: SerialDecode<S>,
    eos: Arc<[u32]>,
    sampler_vocab: usize,
    working_set_bytes: u64,
    ledger: Arc<ResourceLedger>,
    batched_window: bool,
}

impl<S: SerialPartStepper> SerialPartHost<S> {
    /// Wraps an already-warmed `serial` executor and its authoritative `ledger`.
    pub(crate) fn new(
        serial: SerialDecode<S>,
        eos: Vec<u32>,
        sampler_vocab: usize,
        working_set_bytes: u64,
        ledger: Arc<ResourceLedger>,
    ) -> Self {
        Self {
            serial,
            eos: Arc::from(eos),
            sampler_vocab,
            working_set_bytes,
            ledger,
            batched_window: false,
        }
    }

    /// Enables multi-row batched decode windows for steppers with `batched() == true`.
    pub(crate) fn with_batched_window(mut self, enabled: bool) -> Self {
        self.batched_window = enabled;
        self
    }
}

/// Return pair of a pooled [`SerialPartHost`] executor and its initial session.
pub(crate) type SerialPooledPair<S> = (
    PooledSessions<SerialPartHost<S>>,
    PooledSession<<S as SerialPartStepper>::Part>,
);

/// Opens a shared [`PooledSessions`] executor over a [`SerialPartHost`].
pub(crate) fn open_serial_pooled_sessions<S: SerialPartStepper>(
    mut host: SerialPartHost<S>,
    max_seqs: usize,
    allow_single: bool,
) -> Result<SerialPooledPair<S>> {
    if !host.batched_window && super::metal_window::metal_batched_window_from_env()? {
        host.batched_window = true;
    }
    PooledSessions::new(host, DecodeSession::default(), max_seqs, allow_single)
}

impl<S: SerialPartStepper> ExecutorOps for SerialPartHost<S> {
    type Session = DecodeSession;

    fn accounting_slot(&self) -> Option<crate::family::mem::accounting_report::AccountingSlot> {
        self.serial.accounting_slot()
    }

    fn enforces_output_constraints(&self) -> bool {
        self.serial.enforces_output_constraints()
    }

    fn residency_degradation(&self) -> Option<String> {
        self.serial.residency_degradation()
    }

    fn numerical_terms(&self) -> Option<crate::family::execution_identity::NumericalTerms> {
        self.serial.numerical_terms()
    }

    fn prefill_bank_report(&self) -> Option<crate::sched::job::PrefillBankReport> {
        self.serial.prefill_bank_report()
    }

    fn layer_visit_report(&self) -> Option<crate::sched::job::LayerVisitReport> {
        self.serial.layer_visit_report()
    }

    fn moe_heat_report(&self) -> Option<crate::family::mem::moe_heat::MoeHeatReport> {
        self.serial.moe_heat_report()
    }

    fn moe_evict_report(&self) -> Option<crate::family::mem::moe_evict::MoeEvictReport> {
        self.serial.moe_evict_report()
    }

    fn check_prompt(&self, prompt_tokens: usize) -> Result<()> {
        self.serial.check_prompt(prompt_tokens)
    }

    fn history<'s>(&self, st: &'s Self::Session) -> &'s [u32] {
        self.serial.history(st)
    }

    fn state_positions(&self, st: &Self::Session) -> Option<(usize, Option<u32>)> {
        self.serial.state_positions(st)
    }

    fn reset(&mut self, st: &mut Self::Session) -> Result<()> {
        self.serial.reset(st)
    }

    fn reset_for_request(
        &mut self,
        st: &mut Self::Session,
        prompt_tokens: usize,
        completion_limit: Option<u32>,
        has_prefix_boundary: bool,
    ) -> Result<()> {
        self.serial
            .reset_for_request(st, prompt_tokens, completion_limit, has_prefix_boundary)
    }

    fn set_tenant_scope(&mut self, scope: Option<&str>) {
        self.serial.set_tenant_scope(scope);
    }

    fn apply_cassette(
        &mut self,
        op: &super::cassette::CassetteSelectOp,
    ) -> super::cassette::CassetteApplyOutcome {
        ExecutorOps::apply_cassette(&mut self.serial, op)
    }

    fn resolve_forward_steer_effort(
        &self,
        effort: Option<crate::tokenizer::ReasoningEffort>,
    ) -> Result<Option<(f32, bool)>> {
        self.serial.resolve_forward_steer_effort(effort)
    }

    fn set_reasoning_effort(
        &mut self,
        st: &mut Self::Session,
        effort: Option<crate::tokenizer::ReasoningEffort>,
    ) -> Result<()> {
        self.serial.set_reasoning_effort(st, effort)
    }

    fn prefill(&mut self, st: &mut Self::Session, toks: &[u32]) -> Result<()> {
        self.serial.prefill(st, toks)
    }

    fn prefill_for_decode(&mut self, st: &mut Self::Session, toks: &[u32]) -> Result<()> {
        self.serial.prefill_for_decode(st, toks)
    }

    fn try_prefill_pair(
        &mut self,
        st: &mut Self::Session,
        tokens: &[u32],
        first_piece: usize,
        cancel: &AtomicBool,
    ) -> Result<PrefillPairOutcome> {
        self.serial
            .try_prefill_pair(st, tokens, first_piece, cancel)
    }

    fn decode(
        &mut self,
        st: &mut Self::Session,
        generation: &mut GenerationState,
    ) -> Result<DecodeBatch> {
        self.serial.decode(st, generation)
    }

    fn supports_score(&self) -> bool {
        self.serial.supports_score()
    }

    fn score(
        &mut self,
        st: &mut Self::Session,
        request: &ScoreRequest,
        cancel: &AtomicBool,
    ) -> Result<ScoreOutput> {
        self.serial.score(st, request, cancel)
    }

    fn after_emit(&mut self) -> Result<()> {
        self.serial.after_emit()
    }

    fn boundary(&mut self, st: &mut Self::Session) {
        self.serial.boundary(st);
    }

    fn prefill_piece(&self) -> Option<usize> {
        self.serial.prefill_piece()
    }

    fn request_prefill_piece(&self, st: &Self::Session) -> Option<std::num::NonZeroUsize> {
        self.serial.request_prefill_piece(st)
    }

    fn aligned_tip_checkpoint_piece(&self) -> Option<usize> {
        self.serial.aligned_tip_checkpoint_piece()
    }

    fn prefix_lattice_piece(&self) -> Option<usize> {
        self.serial.prefix_lattice_piece()
    }

    fn prefix_limits(&self) -> StoreLimits {
        self.serial.prefix_limits()
    }

    fn prefix_store_active(&self) -> bool {
        self.serial.prefix_store_active()
    }

    fn prefix_block_spacing(&self) -> Option<usize> {
        self.serial.prefix_block_spacing()
    }

    fn save_prefix(&mut self, st: &Self::Session, key: &[u32], kind: SaveKind) -> Result<bool> {
        self.serial.save_prefix(st, key, kind)
    }

    fn restore_prefix(&mut self, st: &mut Self::Session, prompt: &[u32]) -> Result<usize> {
        self.serial.restore_prefix(st, prompt)
    }

    fn restore_prefix_under(
        &mut self,
        st: &mut Self::Session,
        prompt: &[u32],
        tip: usize,
    ) -> Result<usize> {
        self.serial.restore_prefix_under(st, prompt, tip)
    }

    fn prefix_report(&self) -> Option<PrefixReport> {
        self.serial.prefix_report()
    }

    fn prefix_catalog(&self) -> Vec<PrefixCatalogEntry> {
        self.serial.prefix_catalog()
    }

    fn dormant_report(&self) -> Option<DormantReport> {
        self.serial.dormant_report()
    }

    fn kv_dtype_label(&self) -> Option<String> {
        self.serial.kv_dtype_label()
    }

    fn moe_heat_counts(&self) -> Option<crate::family::mem::moe_heat::MoeHeatCountsSnapshot> {
        self.serial.moe_heat_counts()
    }

    fn kv_transform(&self) -> crate::family::kv_format::KvTransformMeta {
        self.serial.kv_transform()
    }

    fn background_pending(&self) -> bool {
        self.serial.background_pending()
    }

    fn background_step(&mut self) {
        self.serial.background_step();
    }

    fn background_step_phase(&mut self, phase: BackgroundPhase) {
        self.serial.background_step_phase(phase);
    }

    fn background_drain(&mut self) {
        self.serial.background_drain();
    }

    fn has_disk_tier(&self) -> bool {
        self.serial.has_disk_tier()
    }

    fn resource_ledger_arc(&self) -> Option<Arc<ResourceLedger>> {
        Some(Arc::clone(&self.ledger))
    }

    fn shared_disk_budget(&mut self) -> Option<Arc<SharedDiskBudget>> {
        self.serial.shared_disk_budget()
    }

    fn session_capacity_bounds(&self) -> Option<SessionCapacityBounds> {
        self.serial.session_capacity_bounds()
    }
}

impl<S: SerialPartStepper> TokenStepper for SerialPartHost<S> {
    const OPERATION: &'static str = "serial pooled step";

    fn enforces_output_constraints(&self) -> bool {
        self.serial.step().enforces_output_constraints()
    }

    fn feed(&mut self, token: u32) -> Result<(), EngError> {
        self.serial.step_mut().feed(token)
    }

    fn feed_rows(&mut self, tokens: &[u32]) -> Result<(), EngError> {
        self.serial.step_mut().feed_rows(tokens)
    }

    fn resolve_forward_steer_effort(
        &self,
        effort: Option<crate::tokenizer::ReasoningEffort>,
    ) -> Result<Option<(f32, bool)>, EngError> {
        self.serial.step().resolve_forward_steer_effort(effort)
    }

    fn set_forward_steer_effort(
        &mut self,
        effort: Option<crate::tokenizer::ReasoningEffort>,
    ) -> Result<(), EngError> {
        self.serial.step_mut().set_forward_steer_effort(effort)
    }

    fn set_request_budget(&mut self, prompt_tokens: usize, completion_limit: Option<u32>) {
        self.serial
            .step_mut()
            .set_request_budget(prompt_tokens, completion_limit);
    }

    fn supports_embed_rows(&self) -> bool {
        self.serial.step().supports_embed_rows()
    }

    fn feed_embed_rows(&mut self, rows: &[f32], row_width: usize) -> Result<(), EngError> {
        self.serial.step_mut().feed_embed_rows(rows, row_width)
    }

    fn logits(&mut self, token: u32) -> Result<Vec<f32>, EngError> {
        self.serial.step_mut().logits(token)
    }

    fn supports_compact_scoring(&self) -> bool {
        self.serial.step().supports_compact_scoring()
    }

    fn compact_batch_size(&self) -> usize {
        self.serial.step().compact_batch_size()
    }

    fn compact_rows_batch(
        &mut self,
        inputs: &[u32],
        selected: &[u32],
        sampler_vocab: usize,
    ) -> Result<Option<Vec<CompactRow>>, EngError> {
        self.serial
            .step_mut()
            .compact_rows_batch(inputs, selected, sampler_vocab)
    }

    fn compact_row(
        &mut self,
        token: u32,
        selected: u32,
        sampler_vocab: usize,
    ) -> Result<Option<CompactRow>, EngError> {
        self.serial
            .step_mut()
            .compact_row(token, selected, sampler_vocab)
    }

    fn next_token(
        &mut self,
        token: u32,
        sampler: &mut Sampler,
        sampler_vocab: usize,
    ) -> Result<u32, EngError> {
        self.serial
            .step_mut()
            .next_token(token, sampler, sampler_vocab)
    }

    fn fed(&self) -> usize {
        self.serial.step().fed()
    }

    fn stepper_prefill_piece(&self) -> Option<usize> {
        self.serial.step().stepper_prefill_piece()
    }

    fn reset(&mut self) -> Result<(), EngError> {
        self.serial.step_mut().reset()
    }

    fn kept_bytes(&self) -> Option<u64> {
        self.serial.step().kept_bytes()
    }

    fn keep(&mut self) -> Result<Kept, EngError> {
        self.serial.step_mut().keep()
    }

    fn put_back(&mut self, kept: &Kept) -> Result<(), EngError> {
        self.serial.step_mut().put_back(kept)
    }

    fn kept_generation(&self) -> u64 {
        self.serial.step().kept_generation()
    }

    fn kv_dtype_label(&self) -> Option<String> {
        self.serial.step().kv_dtype_label()
    }

    fn moe_heat_counts(&self) -> Option<crate::family::mem::moe_heat::MoeHeatCountsSnapshot> {
        self.serial.step().moe_heat_counts()
    }

    fn accounting_slot(&self) -> Option<crate::family::mem::accounting_report::AccountingSlot> {
        self.serial.step().accounting_slot()
    }

    fn numerical_terms(&self) -> Option<crate::family::execution_identity::NumericalTerms> {
        self.serial.step().numerical_terms()
    }

    fn residency_degradation(&self) -> Option<String> {
        self.serial.step().residency_degradation()
    }

    fn stepper_prefill_bank_report(&self) -> Option<crate::sched::job::PrefillBankReport> {
        self.serial.step().stepper_prefill_bank_report()
    }

    fn stepper_layer_visit_report(&self) -> Option<crate::sched::job::LayerVisitReport> {
        self.serial.step().stepper_layer_visit_report()
    }

    fn dormant_report(&self) -> Option<DormantReport> {
        self.serial.step().dormant_report()
    }

    fn moe_heat_report(&self) -> Option<crate::family::mem::moe_heat::MoeHeatReport> {
        self.serial.step().moe_heat_report()
    }

    fn moe_evict_report(&self) -> Option<crate::family::mem::moe_evict::MoeEvictReport> {
        self.serial.step().moe_evict_report()
    }

    fn kv_transform(&self) -> crate::family::kv_format::KvTransformMeta {
        self.serial.step().kv_transform()
    }

    fn apply_cassette_op(
        &mut self,
        op: &super::cassette::CassetteSelectOp,
    ) -> super::cassette::CassetteApplyOutcome {
        ExecutorOps::apply_cassette(&mut self.serial, op)
    }

    fn on_turn_end(&mut self, aborted: bool) {
        self.serial.step_mut().on_turn_end(aborted);
    }
}

impl<S: SerialPartStepper> PartHost for SerialPartHost<S> {
    type Part = S::Part;
    const LABEL: &'static str = S::LABEL;

    fn forward_failed(&self) -> bool {
        self.serial.step().forward_failed()
    }

    fn check_sessions(&self) -> Result<()> {
        Ok(())
    }

    fn context_cells(&self) -> usize {
        self.serial.step().context_cells()
    }

    fn ceiling_cells(&self) -> usize {
        self.serial.step().context_cells()
    }

    fn new_part(&mut self, cells: usize) -> Result<Self::Part> {
        self.serial.step_mut().new_part(cells)
    }

    fn swap_part(&mut self, part: &mut Self::Part) {
        self.serial.step_mut().swap_part(part);
    }

    fn grow_part(&mut self, part: &mut Self::Part, cells: usize) -> Result<()> {
        self.serial.step_mut().grow_part(part, cells)
    }

    fn part_cells(part: &Self::Part) -> usize {
        S::part_cells(part)
    }

    fn part_fed(part: &Self::Part) -> usize {
        S::part_fed(part)
    }

    fn part_bytes_at(&self, cells: usize) -> u64 {
        self.serial.step().part_bytes_at(cells)
    }

    fn free_device_bytes(&self) -> Option<u64> {
        (self.working_set_bytes > 0).then(|| {
            self.working_set_bytes
                .saturating_sub(self.serial.step().live_device_bytes())
        })
    }

    fn total_device_bytes(&self) -> Option<u64> {
        (self.working_set_bytes > 0).then_some(self.working_set_bytes)
    }

    fn eos_ids(&self) -> Arc<[u32]> {
        Arc::clone(&self.eos)
    }

    fn sampler_vocab(&self) -> usize {
        self.sampler_vocab
    }

    fn embedding_rows(&self) -> usize {
        self.serial.step().vocab_rows()
    }

    fn batched(&self) -> bool {
        self.batched_window && self.serial.step().batched()
    }

    fn draws_on_device(&self) -> bool {
        false
    }

    fn direct_window_rows(&self) -> usize {
        self.serial.step().direct_window_rows()
    }

    fn step_parts_logits(
        &mut self,
        parts: &mut [&mut Self::Part],
        tokens: &[u32],
    ) -> Result<Vec<Vec<f32>>> {
        if !self.batched_window || !self.serial.step().batched() {
            return Err(EngError::BadRequest(
                "serial pooled batched window is disabled".to_owned(),
            ));
        }
        if parts.len() != tokens.len() {
            return Err(EngError::BadRequest(
                "serial pooled batched window needs one token per part".to_owned(),
            ));
        }
        if parts.len() < 2 {
            return Err(EngError::BadRequest(
                "serial pooled batched window needs at least two parts".to_owned(),
            ));
        }
        for part in parts.iter() {
            if S::part_fed(part) >= S::part_cells(part) {
                return Err(EngError::BadRequest(
                    "serial pooled batched window part is at context ceiling".to_owned(),
                ));
            }
        }
        self.serial.step_mut().step_parts_logits(parts, tokens)
    }

    fn shared_disk_budget(&mut self) -> Option<Arc<SharedDiskBudget>> {
        self.serial.shared_disk_budget()
    }

    fn resource_ledger_arc(&self) -> Option<Arc<ResourceLedger>> {
        Some(Arc::clone(&self.ledger))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::family::cell_pool::INITIAL_CELLS;
    use crate::family::kv_format::KvFormat;
    use crate::family::step::layout::KV_INT8_G32;
    use crate::family::step::metal_runner::tests::{
        open_synthetic_gated_sparse_runner, open_synthetic_gated_sparse_runner_with_ngram_layer,
        open_synthetic_mixed_latent_runner, open_synthetic_mixed_latent_runner_with_steer,
        write_synthetic_flint_gguf_with_ctx, write_synthetic_mellum_gguf_with_arch_and_ctx,
        write_synthetic_mixed_latent_gguf, write_synthetic_muse_gguf_with_ctx,
        write_synthetic_qwen35moe_gguf_with_ctx,
    };
    use crate::family::step::metal_serve::resolve_metal_pooled_max_seqs;
    use crate::tokenizer::{IncrementalDecoder, Tokenizer};

    #[test]
    fn pooled_sessions_env_refuses_a_value_that_is_not_unicode() {
        use std::env::VarError;
        let error = metal_pooled_sessions_env(Err(VarError::NotUnicode("invalid".into())))
            .expect_err("a value that is not Unicode is refused");
        let EngError::BadRequest(message) = error else {
            panic!("expected BadRequest, got {error:?}");
        };
        assert!(message.contains(METAL_POOLED_SESSIONS_ENV), "{message}");
        assert_eq!(metal_pooled_sessions_env(Ok("1".into())), Ok(Some(2)));
        assert_eq!(
            metal_pooled_sessions_env(Err(VarError::NotPresent)),
            Ok(None)
        );
    }

    fn test_tokenizer(vocab: usize) -> Tokenizer {
        let entries: Vec<String> = (0..vocab).map(|id| format!("\"t{id}\":{id}")).collect();
        let json = format!(
            r#"{{"version":"1.0","truncation":null,"padding":null,"added_tokens":[],"normalizer":null,"pre_tokenizer":{{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":false,"use_regex":false}},"post_processor":{{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":false,"use_regex":false}},"decoder":{{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":false,"use_regex":false}},"model":{{"type":"BPE","dropout":null,"unk_token":null,"continuing_subword_prefix":null,"end_of_word_suffix":null,"fuse_unk":false,"byte_fallback":false,"ignore_merges":false,"vocab":{{{}}},"merges":[]}}}}"#,
            entries.join(",")
        );
        Tokenizer::from_bytes(json.as_bytes()).expect("synthetic tokenizer")
    }

    fn argmax(logits: &[f32]) -> u32 {
        logits
            .iter()
            .enumerate()
            .max_by(|(ia, a), (ib, b)| {
                a.partial_cmp(b)
                    .unwrap_or(std::cmp::Ordering::Equal)
                    .then_with(|| ib.cmp(ia))
            })
            .map(|(i, _)| i as u32)
            .unwrap_or(0)
    }

    fn wrap_runner(runner: MetalStepRunner, ctx: usize) -> MetalPartHost {
        let vocab = runner.vocab();
        let live = runner.live_bytes() as u64;
        let ws = runner.recommended_max_working_set_size().unwrap_or(0) as u64;
        let ledger =
            ResourceLedger::from_current_mac((ws > 0).then_some(ws), live, None, false, 0, 0)
                .expect("mac ledger");
        let serial = SerialDecode::new(MetalTokenStepper::new(runner), vec![], vocab, ctx)
            .with_resource_ledger(Arc::clone(&ledger));
        MetalPartHost::new(serial, vec![], vocab, ctx, ledger)
    }

    fn make_host(path: &std::path::Path, ctx: usize, fmt: KvFormat) -> MetalPartHost {
        let runner = MetalStepRunner::open_gguf_muse_with_kv_format(path, ctx, 16, fmt)
            .expect("open synthetic muse");
        wrap_runner(runner, ctx)
    }

    fn make_qwen_host(
        path: &std::path::Path,
        ctx: usize,
        max_chunk: usize,
        fmt: KvFormat,
    ) -> MetalPartHost {
        let runner = MetalStepRunner::open_gguf_qwen_with_kv_format(path, ctx, max_chunk, fmt)
            .expect("open synthetic qwen35moe");
        wrap_runner(runner, ctx)
    }

    fn make_mellum_host(
        path: &std::path::Path,
        ctx: usize,
        max_chunk: usize,
        fmt: KvFormat,
    ) -> MetalPartHost {
        let runner = MetalStepRunner::open_gguf_mellum_with_kv_format(path, ctx, max_chunk, fmt)
            .expect("open synthetic mellum");
        wrap_runner(runner, ctx)
    }

    #[test]
    fn metal_pooled_sessions_opt_in_parser_defaults_off() {
        assert_eq!(parse_metal_pooled_sessions(None).expect("none"), None);
        assert_eq!(parse_metal_pooled_sessions(Some("")).expect("empty"), None);
        assert_eq!(parse_metal_pooled_sessions(Some("   ")).expect("ws"), None);
        assert_eq!(parse_metal_pooled_sessions(Some("0")).expect("zero"), None);
        assert_eq!(
            parse_metal_pooled_sessions(Some("1")).expect("one"),
            Some(2)
        );
        assert_eq!(
            parse_metal_pooled_sessions(Some("2")).expect("two"),
            Some(2)
        );
        assert_eq!(
            parse_metal_pooled_sessions(Some("4")).expect("four"),
            Some(4)
        );
        assert_eq!(
            parse_metal_pooled_sessions(Some(" 8 ")).expect("eight"),
            Some(8)
        );
        let max_str = usize::MAX.to_string();
        assert_eq!(
            parse_metal_pooled_sessions(Some(&max_str)).expect("usize max"),
            Some(usize::MAX)
        );
        let overflow_str = (u128::try_from(usize::MAX).unwrap() + 1).to_string();
        assert!(
            parse_metal_pooled_sessions(Some(&overflow_str)).is_err(),
            "expected overflow error for {overflow_str:?}"
        );
        for bad in [
            "yes",
            "-1",
            "+4",
            "00",
            "01",
            "02",
            "2.5",
            "99999999999999999999999999",
        ] {
            assert!(
                parse_metal_pooled_sessions(Some(bad)).is_err(),
                "expected error for {bad:?}"
            );
        }
        assert_eq!(resolve_metal_pooled_max_seqs(None, 1), None);
        assert_eq!(resolve_metal_pooled_max_seqs(None, 4), None);
        assert_eq!(resolve_metal_pooled_max_seqs(Some(2), 1), Some(2));
        assert_eq!(resolve_metal_pooled_max_seqs(Some(2), 2), Some(2));
        assert_eq!(resolve_metal_pooled_max_seqs(Some(2), 4), Some(4));
        assert_eq!(resolve_metal_pooled_max_seqs(Some(2), 8), Some(8));
        assert_eq!(resolve_metal_pooled_max_seqs(Some(4), 1), Some(4));
        assert_eq!(resolve_metal_pooled_max_seqs(Some(4), 2), Some(4));
        assert_eq!(resolve_metal_pooled_max_seqs(Some(4), 4), Some(4));
        assert_eq!(resolve_metal_pooled_max_seqs(Some(4), 8), Some(8));
    }

    #[test]
    fn metal_pooled_sessions_match_single_session_and_grow_across_initial_cells() {
        // Two live sessions need ceiling >= 2 * INITIAL_CELLS.
        let ctx = 2 * INITIAL_CELLS;
        let dir = tempfile::tempdir().expect("tempdir");
        let model = dir.path().join("muse-pooled.gguf");
        write_synthetic_muse_gguf_with_ctx(&model, ctx as u32);

        let prompt_a: Vec<u32> = (0..18).map(|i| ((i * 5 + 1) % 30) as u32).collect();
        let prompt_b: Vec<u32> = (0..14).map(|i| ((i * 7 + 3) % 30) as u32).collect();
        let tok = test_tokenizer(32);

        for fmt in [KvFormat::F16, KV_INT8_G32] {
            // 1. Reference single-session decode for A and B.
            let mut ref_a = make_host(&model, ctx, fmt);
            ref_a
                .feed_rows(&prompt_a[..prompt_a.len() - 1])
                .expect("feed ref a");
            let ref_logits_a = ref_a
                .logits(*prompt_a.last().unwrap())
                .expect("logits ref a");
            let ref_tok_a = argmax(&ref_logits_a);
            drop(ref_a);

            let mut ref_b = make_host(&model, ctx, fmt);
            ref_b
                .feed_rows(&prompt_b[..prompt_b.len() - 1])
                .expect("feed ref b");
            let ref_logits_b = ref_b
                .logits(*prompt_b.last().unwrap())
                .expect("logits ref b");
            let ref_tok_b = argmax(&ref_logits_b);
            drop(ref_b);

            // 2. Interleaved two-session PooledSessions on a single MetalContext lease.
            let host = make_host(&model, ctx, fmt);
            assert!(
                !host.batched(),
                "Metal pooled host stays honestly unbatched"
            );
            let (mut pooled, mut sess_a) =
                open_metal_pooled_sessions(host, 2, false).expect("open pooled");
            let mut sess_b = pooled.new_session().expect("sess b");

            pooled.reset(&mut sess_a).expect("reset a");
            pooled.reset(&mut sess_b).expect("reset b");
            pooled.prefill(&mut sess_a, &prompt_a).expect("pf a");
            pooled.prefill(&mut sess_b, &prompt_b).expect("pf b");

            let mut gen_a =
                GenerationState::non_sampling(IncrementalDecoder::new(&tok)).with_max_tokens(1);
            let mut gen_b =
                GenerationState::non_sampling(IncrementalDecoder::new(&tok)).with_max_tokens(1);
            let _ = pooled.decode(&mut sess_a, &mut gen_a).expect("dec a");
            let _ = pooled.decode(&mut sess_b, &mut gen_b).expect("dec b");
            assert_eq!(
                pooled.history(&sess_a).last().copied(),
                Some(ref_tok_a),
                "session A mismatch on {fmt:?}"
            );
            assert_eq!(
                pooled.history(&sess_b).last().copied(),
                Some(ref_tok_b),
                "session B mismatch on {fmt:?}"
            );

            // 3. Direct grow_part across INITIAL_CELLS boundary preserves exact logits.
            let mut part_host = make_host(&model, ctx, fmt);
            let mut part = part_host.new_part(INITIAL_CELLS).expect("new part");
            part_host.swap_part(&mut part);
            part_host
                .feed_rows(&prompt_a[..prompt_a.len() - 1])
                .expect("feed part");
            part_host.swap_part(&mut part);
            assert_eq!(MetalPartHost::part_cells(&part), INITIAL_CELLS);
            part_host.grow_part(&mut part, ctx).expect("grow part");
            assert_eq!(MetalPartHost::part_cells(&part), ctx);
            assert_eq!(MetalPartHost::part_fed(&part), prompt_a.len() - 1);
            part_host.swap_part(&mut part);
            let grown_logits = part_host
                .logits(*prompt_a.last().unwrap())
                .expect("grown logits");
            let max_abs = ref_logits_a
                .iter()
                .zip(&grown_logits)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert_eq!(max_abs, 0.0, "grow_part altered logits on {fmt:?}");
            part_host.sync_for_reclaim().expect("sync reclaim");
            drop(part);
            drop(part_host);
        }
    }

    #[test]
    fn metal_batched_window_opt_in_parser_defaults_off() {
        use super::super::metal_window::{direct_window_rows, parse_metal_batched_window};
        assert!(!parse_metal_batched_window(None).expect("none"));
        assert!(!parse_metal_batched_window(Some("")).expect("empty"));
        assert!(!parse_metal_batched_window(Some("0")).expect("zero"));
        assert!(parse_metal_batched_window(Some("1")).expect("one"));
        assert!(parse_metal_batched_window(Some("yes")).is_err());
        assert!(parse_metal_batched_window(Some("2")).is_err());
        assert_eq!(
            direct_window_rows(16),
            crate::family::step::EXACT_BATCH_ROWS
        );
        assert_eq!(direct_window_rows(4), 4);
    }

    #[test]
    fn metal_batched_window_matches_single_session_f16_and_int8() {
        let ctx = 3 * INITIAL_CELLS;
        let dir = tempfile::tempdir().expect("tempdir");
        let model = dir.path().join("muse-window.gguf");
        write_synthetic_muse_gguf_with_ctx(&model, ctx as u32);
        let tok = test_tokenizer(32);
        // Prompts exceed Muse's physical ring (sliding_window=8 + slack=16 = 24) at distinct residues.
        let prompts: [Vec<u32>; 3] = [
            (0..27).map(|i| ((i * 5 + 1) % 30) as u32).collect(),
            (0..31).map(|i| ((i * 7 + 3) % 30) as u32).collect(),
            (0..35).map(|i| ((i * 3 + 2) % 30) as u32).collect(),
        ];

        for fmt in [KvFormat::F16, KV_INT8_G32] {
            // 1. Solo greedy reference sequence (3 steps per prompt).
            let mut solo_toks = Vec::with_capacity(3);
            let mut solo_first_logits = Vec::with_capacity(3);
            for prompt in &prompts {
                let mut r = make_host(&model, ctx, fmt);
                assert!(!r.batched(), "default MetalPartHost stays unbatched");
                r.feed_rows(&prompt[..prompt.len() - 1]).expect("solo feed");
                let mut next = *prompt.last().unwrap();
                let mut emitted = Vec::with_capacity(3);
                for step_i in 0..3 {
                    let logits = r.logits(next).expect("solo logits");
                    if step_i == 0 {
                        solo_first_logits.push(logits.clone());
                    }
                    next = argmax(&logits);
                    emitted.push(next);
                }
                solo_toks.push(emitted);
                drop(r);
            }

            // 2. Direct step_parts_logits check across 2 sessions at distinct positions.
            let mut host = make_host(&model, ctx, fmt).with_batched_window(true);
            assert!(host.batched(), "opted-in MetalPartHost must report batched");
            assert!(!host.draws_on_device(), "M1 returns unified-RAM logits");
            let mut p0 = host.new_part(INITIAL_CELLS).expect("p0");
            let mut p1 = host.new_part(INITIAL_CELLS).expect("p1");
            let swa_cache = p0
                .state
                .cache_for::<super::super::rows::Metal>(0)
                .expect("muse swa cache");
            assert_eq!(swa_cache.window, Some(8));
            assert!(
                swa_cache.ring > 0 && prompts.iter().all(|p| p.len() > swa_cache.ring),
                "muse prompts must wrap physical ring {}",
                swa_cache.ring
            );
            for (p, prompt) in [(&mut p0, &prompts[0]), (&mut p1, &prompts[1])] {
                host.swap_part(p);
                host.feed_rows(&prompt[..prompt.len() - 1])
                    .expect("batched prefill");
                host.swap_part(p);
            }
            let got = host
                .step_parts_logits(
                    &mut [&mut p0, &mut p1],
                    &[*prompts[0].last().unwrap(), *prompts[1].last().unwrap()],
                )
                .expect("step_parts_logits");
            assert_eq!(got.len(), 2);
            for (row_idx, (g, w)) in got.iter().zip(&solo_first_logits[..2]).enumerate() {
                let max_abs = g
                    .iter()
                    .zip(w)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                eprintln!("metal_batched_window fmt={fmt:?} row={row_idx} max_abs={max_abs:.4e}");
                assert!(
                    max_abs <= 1e-2,
                    "fmt={fmt:?} row={row_idx} diverged from solo logits: max_abs={max_abs:.4e}"
                );
                assert_eq!(
                    argmax(g),
                    solo_toks[row_idx][0],
                    "fmt={fmt:?} row={row_idx}"
                );
            }
            assert_eq!(p0.fed, prompts[0].len());
            assert_eq!(p1.fed, prompts[1].len());
            host.sync_for_reclaim().expect("sync reclaim");
            drop((p0, p1, host));

            // 3. End-to-end 3-session PooledSessions::decode_window over 3 consecutive steps.
            let win_host = make_host(&model, ctx, fmt).with_batched_window(true);
            let (mut pooled, mut s0) =
                open_metal_pooled_sessions(win_host, 3, false).expect("open pooled 3");
            let mut s1 = pooled.new_session().expect("s1");
            let mut s2 = pooled.new_session().expect("s2");
            let mut sessions = [&mut s0, &mut s1, &mut s2];
            for (s, prompt) in sessions.iter_mut().zip(&prompts) {
                pooled.reset(s).expect("reset");
                pooled.prefill(s, prompt).expect("prefill");
            }
            let mut g0 =
                GenerationState::non_sampling(IncrementalDecoder::new(&tok)).with_max_tokens(3);
            let mut g1 =
                GenerationState::non_sampling(IncrementalDecoder::new(&tok)).with_max_tokens(3);
            let mut g2 =
                GenerationState::non_sampling(IncrementalDecoder::new(&tok)).with_max_tokens(3);
            let expected_steps: Vec<[u32; 3]> = (0..3)
                .map(|s| [solo_toks[0][s], solo_toks[1][s], solo_toks[2][s]])
                .collect();
            for (step_i, expected_row) in expected_steps.iter().enumerate() {
                let mut gens = [&mut g0, &mut g1, &mut g2];
                let out = pooled
                    .decode_window(&mut sessions, &mut gens)
                    .expect("decode_window");
                assert_eq!(out.len(), 3);
                for (row_idx, (row, &expected_tok)) in out.into_iter().zip(expected_row).enumerate()
                {
                    let batch = row.expect("window row ok");
                    assert_eq!(
                        batch.tokens,
                        vec![expected_tok],
                        "fmt={fmt:?} step={step_i} row={row_idx}"
                    );
                }
            }
        }
    }

    #[test]
    fn metal_batched_window_refuses_invalid_inputs_without_advancing_fed() {
        let ctx = 2 * INITIAL_CELLS;
        let dir = tempfile::tempdir().expect("tempdir");
        let model = dir.path().join("muse-window-neg.gguf");
        write_synthetic_muse_gguf_with_ctx(&model, ctx as u32);
        let mut host = make_host(&model, ctx, KvFormat::F16).with_batched_window(true);
        let mut p0 = host.new_part(INITIAL_CELLS).expect("p0");
        let mut p1 = host.new_part(INITIAL_CELLS).expect("p1");

        // Mismatched token count leaves fed untouched.
        assert!(
            host.step_parts_logits(&mut [&mut p0, &mut p1], &[1])
                .is_err()
        );
        assert_eq!((p0.fed, p1.fed), (0, 0));

        // Single-part window fails closed.
        assert!(host.step_parts_logits(&mut [&mut p0], &[1]).is_err());
        assert_eq!(p0.fed, 0);

        // Out-of-range token fails closed before GPU dispatch.
        let bad_tok = host.runner().vocab() as u32;
        assert!(
            host.step_parts_logits(&mut [&mut p0, &mut p1], &[1, bad_tok])
                .is_err()
        );
        assert_eq!((p0.fed, p1.fed), (0, 0));

        // Failed part fails closed without advancing either slot.
        p1.failed = true;
        assert!(
            host.step_parts_logits(&mut [&mut p0, &mut p1], &[1, 2])
                .is_err()
        );
        assert_eq!((p0.fed, p1.fed), (0, 0));
        p1.failed = false;

        // Position at state.rows() fails closed before GPU dispatch.
        p1.fed = p1.state.rows();
        assert!(
            host.step_parts_logits(&mut [&mut p0, &mut p1], &[1, 2])
                .is_err()
        );
        assert_eq!(p0.fed, 0);
        assert_eq!(p1.fed, p1.state.rows());

        host.sync_for_reclaim().expect("sync reclaim");
        drop((p0, p1, host));
    }

    #[test]
    fn metal_batched_window_qwen35moe_deltanet_and_moe_parity() {
        let ctx = 3 * INITIAL_CELLS;
        let dir = tempfile::tempdir().expect("tempdir");
        let model = dir.path().join("qwen35moe-window.gguf");
        write_synthetic_qwen35moe_gguf_with_ctx(&model, ctx as u32);
        let tok = test_tokenizer(64);
        let prompts: [Vec<u32>; 3] = [
            (0..10).map(|i| ((i * 5 + 3) % 60) as u32).collect(),
            (0..14).map(|i| ((i * 7 + 1) % 60) as u32).collect(),
            (0..18).map(|i| ((i * 3 + 5) % 60) as u32).collect(),
        ];

        for fmt in [KvFormat::F16, KV_INT8_G32] {
            let mut solo_toks = Vec::with_capacity(3);
            let mut solo_first_logits = Vec::with_capacity(3);
            for prompt in &prompts {
                let mut r = make_qwen_host(&model, ctx, 16, fmt);
                assert!(!r.batched(), "default qwen35moe host stays unbatched");
                r.feed_rows(&prompt[..prompt.len() - 1]).expect("solo feed");
                let mut next = *prompt.last().unwrap();
                let mut emitted = Vec::with_capacity(3);
                for step_i in 0..3 {
                    let logits = r.logits(next).expect("solo logits");
                    if step_i == 0 {
                        solo_first_logits.push(logits.clone());
                    }
                    next = argmax(&logits);
                    emitted.push(next);
                }
                solo_toks.push(emitted);
                drop(r);
            }

            let mut host = make_qwen_host(&model, ctx, 16, fmt).with_batched_window(true);
            assert!(host.batched(), "qwen35moe host must report batched");
            assert!(!host.draws_on_device(), "M1 returns unified-RAM logits");
            let mut p0 = host.new_part(INITIAL_CELLS).expect("p0");
            let mut p1 = host.new_part(INITIAL_CELLS).expect("p1");
            for (p, prompt) in [(&mut p0, &prompts[0]), (&mut p1, &prompts[1])] {
                host.swap_part(p);
                host.feed_rows(&prompt[..prompt.len() - 1])
                    .expect("batched prefill");
                host.swap_part(p);
            }
            let got = host
                .step_parts_logits(
                    &mut [&mut p0, &mut p1],
                    &[*prompts[0].last().unwrap(), *prompts[1].last().unwrap()],
                )
                .expect("step_parts_logits");
            assert_eq!(got.len(), 2);
            for (row_idx, (g, w)) in got.iter().zip(&solo_first_logits[..2]).enumerate() {
                let max_abs = g
                    .iter()
                    .zip(w)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                eprintln!(
                    "metal_batched_window_qwen35moe fmt={fmt:?} row={row_idx} max_abs={max_abs:.4e}"
                );
                assert!(
                    max_abs <= 1e-2,
                    "qwen35moe fmt={fmt:?} row={row_idx} diverged: max_abs={max_abs:.4e}"
                );
                assert_eq!(
                    argmax(g),
                    solo_toks[row_idx][0],
                    "qwen35moe fmt={fmt:?} row={row_idx}"
                );
            }
            assert_eq!(p0.fed, prompts[0].len());
            assert_eq!(p1.fed, prompts[1].len());
            host.sync_for_reclaim().expect("sync reclaim");
            drop((p0, p1, host));

            let win_host = make_qwen_host(&model, ctx, 16, fmt).with_batched_window(true);
            let (mut pooled, mut s0) =
                open_metal_pooled_sessions(win_host, 3, false).expect("open pooled 3");
            let mut s1 = pooled.new_session().expect("s1");
            let mut s2 = pooled.new_session().expect("s2");
            let mut sessions = [&mut s0, &mut s1, &mut s2];
            for (s, prompt) in sessions.iter_mut().zip(&prompts) {
                pooled.reset(s).expect("reset");
                pooled.prefill(s, prompt).expect("prefill");
            }
            let mut g0 =
                GenerationState::non_sampling(IncrementalDecoder::new(&tok)).with_max_tokens(3);
            let mut g1 =
                GenerationState::non_sampling(IncrementalDecoder::new(&tok)).with_max_tokens(3);
            let mut g2 =
                GenerationState::non_sampling(IncrementalDecoder::new(&tok)).with_max_tokens(3);
            let expected_steps: Vec<[u32; 3]> = (0..3)
                .map(|s| [solo_toks[0][s], solo_toks[1][s], solo_toks[2][s]])
                .collect();
            for (step_i, expected_row) in expected_steps.iter().enumerate() {
                let mut gens = [&mut g0, &mut g1, &mut g2];
                let out = pooled
                    .decode_window(&mut sessions, &mut gens)
                    .expect("decode_window");
                assert_eq!(out.len(), 3);
                for (row_idx, (row, &expected_tok)) in out.into_iter().zip(expected_row).enumerate()
                {
                    let batch = row.expect("window row ok");
                    assert_eq!(
                        batch.tokens,
                        vec![expected_tok],
                        "qwen35moe fmt={fmt:?} step={step_i} row={row_idx}"
                    );
                }
            }
        }
    }

    #[test]
    fn metal_batched_window_mellum_swa_and_moe_parity() {
        let ctx = 3 * INITIAL_CELLS;
        let dir = tempfile::tempdir().expect("tempdir");
        let model = dir.path().join("mellum-window.gguf");
        write_synthetic_mellum_gguf_with_arch_and_ctx(&model, Some("mellum"), ctx as u32);
        let tok = test_tokenizer(64);
        // `open_gguf_mellum_with_kv_format` uses linear masked SWA (`window=3`, `ring=0`).
        // Distinct residues mod 3 cover every offset past the window.
        let prompts: [Vec<u32>; 3] = [
            (0..6).map(|i| ((i * 5 + 2) % 60) as u32).collect(),
            (0..10).map(|i| ((i * 7 + 4) % 60) as u32).collect(),
            (0..14).map(|i| ((i * 3 + 7) % 60) as u32).collect(),
        ];

        for fmt in [KvFormat::F16, KV_INT8_G32] {
            let mut solo_toks = Vec::with_capacity(3);
            let mut solo_first_logits = Vec::with_capacity(3);
            for prompt in &prompts {
                let mut r = make_mellum_host(&model, ctx, 16, fmt);
                assert!(!r.batched(), "default mellum host stays unbatched");
                r.feed_rows(&prompt[..prompt.len() - 1]).expect("solo feed");
                let mut next = *prompt.last().unwrap();
                let mut emitted = Vec::with_capacity(3);
                for step_i in 0..3 {
                    let logits = r.logits(next).expect("solo logits");
                    if step_i == 0 {
                        solo_first_logits.push(logits.clone());
                    }
                    next = argmax(&logits);
                    emitted.push(next);
                }
                solo_toks.push(emitted);
                drop(r);
            }

            let mut host = make_mellum_host(&model, ctx, 16, fmt).with_batched_window(true);
            assert!(host.batched(), "mellum host must report batched");
            assert!(!host.draws_on_device(), "M1 returns unified-RAM logits");
            let mut p0 = host.new_part(INITIAL_CELLS).expect("p0");
            let mut p1 = host.new_part(INITIAL_CELLS).expect("p1");
            let swa_cache = p0
                .state
                .cache_for::<super::super::rows::Metal>(0)
                .expect("mellum swa cache");
            assert_eq!(swa_cache.ring, 0);
            assert_eq!(
                crate::family::step::recipe::Model::attend_window(host.runner(), 0),
                Some(3)
            );
            for (p, prompt) in [(&mut p0, &prompts[0]), (&mut p1, &prompts[1])] {
                host.swap_part(p);
                host.feed_rows(&prompt[..prompt.len() - 1])
                    .expect("batched prefill");
                host.swap_part(p);
            }
            let got = host
                .step_parts_logits(
                    &mut [&mut p0, &mut p1],
                    &[*prompts[0].last().unwrap(), *prompts[1].last().unwrap()],
                )
                .expect("step_parts_logits");
            assert_eq!(got.len(), 2);
            for (row_idx, (g, w)) in got.iter().zip(&solo_first_logits[..2]).enumerate() {
                let max_abs = g
                    .iter()
                    .zip(w)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                eprintln!(
                    "metal_batched_window_mellum fmt={fmt:?} row={row_idx} max_abs={max_abs:.4e}"
                );
                assert!(
                    max_abs <= 1e-2,
                    "mellum fmt={fmt:?} row={row_idx} diverged: max_abs={max_abs:.4e}"
                );
                assert_eq!(
                    argmax(g),
                    solo_toks[row_idx][0],
                    "mellum fmt={fmt:?} row={row_idx}"
                );
            }
            assert_eq!(p0.fed, prompts[0].len());
            assert_eq!(p1.fed, prompts[1].len());
            host.sync_for_reclaim().expect("sync reclaim");
            drop((p0, p1, host));

            let win_host = make_mellum_host(&model, ctx, 16, fmt).with_batched_window(true);
            let (mut pooled, mut s0) =
                open_metal_pooled_sessions(win_host, 3, false).expect("open pooled 3");
            let mut s1 = pooled.new_session().expect("s1");
            let mut s2 = pooled.new_session().expect("s2");
            let mut sessions = [&mut s0, &mut s1, &mut s2];
            for (s, prompt) in sessions.iter_mut().zip(&prompts) {
                pooled.reset(s).expect("reset");
                pooled.prefill(s, prompt).expect("prefill");
            }
            let mut g0 =
                GenerationState::non_sampling(IncrementalDecoder::new(&tok)).with_max_tokens(3);
            let mut g1 =
                GenerationState::non_sampling(IncrementalDecoder::new(&tok)).with_max_tokens(3);
            let mut g2 =
                GenerationState::non_sampling(IncrementalDecoder::new(&tok)).with_max_tokens(3);
            let expected_steps: Vec<[u32; 3]> = (0..3)
                .map(|s| [solo_toks[0][s], solo_toks[1][s], solo_toks[2][s]])
                .collect();
            for (step_i, expected_row) in expected_steps.iter().enumerate() {
                let mut gens = [&mut g0, &mut g1, &mut g2];
                let out = pooled
                    .decode_window(&mut sessions, &mut gens)
                    .expect("decode_window");
                assert_eq!(out.len(), 3);
                for (row_idx, (row, &expected_tok)) in out.into_iter().zip(expected_row).enumerate()
                {
                    let batch = row.expect("window row ok");
                    assert_eq!(
                        batch.tokens,
                        vec![expected_tok],
                        "mellum fmt={fmt:?} step={step_i} row={row_idx}"
                    );
                }
            }
        }
    }

    #[test]
    fn metal_batched_window_four_sessions_match_solo_on_f16_and_int8() {
        let ctx = 4 * INITIAL_CELLS;
        let dir = tempfile::tempdir().expect("tempdir");
        let model = dir.path().join("muse-window-4sess.gguf");
        write_synthetic_muse_gguf_with_ctx(&model, ctx as u32);
        let tok = test_tokenizer(32);
        let prompts: [Vec<u32>; 4] = [
            (0..6).map(|i| ((i * 5 + 1) % 30) as u32).collect(),
            (0..9).map(|i| ((i * 7 + 3) % 30) as u32).collect(),
            (0..12).map(|i| ((i * 3 + 5) % 30) as u32).collect(),
            (0..15).map(|i| ((i * 11 + 2) % 30) as u32).collect(),
        ];

        for fmt in [KvFormat::F16, KV_INT8_G32] {
            let mut solo_toks = Vec::with_capacity(4);
            for prompt in &prompts {
                let mut r = make_host(&model, ctx, fmt);
                r.feed_rows(&prompt[..prompt.len() - 1]).expect("solo feed");
                let mut next = *prompt.last().unwrap();
                let mut emitted = Vec::with_capacity(3);
                for _ in 0..3 {
                    let logits = r.logits(next).expect("solo logits");
                    next = argmax(&logits);
                    emitted.push(next);
                }
                solo_toks.push(emitted);
                drop(r);
            }

            let cap =
                resolve_metal_pooled_max_seqs(parse_metal_pooled_sessions(Some("4")).unwrap(), 1)
                    .expect("four sessions cap");
            assert_eq!(cap, 4);
            let win_host = make_host(&model, ctx, fmt).with_batched_window(true);
            assert!(
                win_host.batched(),
                "muse 4-session host must report batched"
            );
            let (mut pooled, mut s0) =
                open_metal_pooled_sessions(win_host, cap, false).expect("open pooled 4");
            assert_eq!(pooled.max_seqs(), 4);
            let mut s1 = pooled.new_session().expect("s1");
            let mut s2 = pooled.new_session().expect("s2");
            let mut s3 = pooled.new_session().expect("s3");
            let mut sessions = [&mut s0, &mut s1, &mut s2, &mut s3];
            for (s, prompt) in sessions.iter_mut().zip(&prompts) {
                pooled.reset(s).expect("reset");
                pooled.prefill(s, prompt).expect("prefill");
            }
            let mut g0 =
                GenerationState::non_sampling(IncrementalDecoder::new(&tok)).with_max_tokens(3);
            let mut g1 =
                GenerationState::non_sampling(IncrementalDecoder::new(&tok)).with_max_tokens(3);
            let mut g2 =
                GenerationState::non_sampling(IncrementalDecoder::new(&tok)).with_max_tokens(3);
            let mut g3 =
                GenerationState::non_sampling(IncrementalDecoder::new(&tok)).with_max_tokens(3);
            let expected_steps: Vec<[u32; 4]> = (0..3)
                .map(|s| {
                    [
                        solo_toks[0][s],
                        solo_toks[1][s],
                        solo_toks[2][s],
                        solo_toks[3][s],
                    ]
                })
                .collect();
            for (step_i, expected_row) in expected_steps.iter().enumerate() {
                let mut gens = [&mut g0, &mut g1, &mut g2, &mut g3];
                let out = pooled
                    .decode_window(&mut sessions, &mut gens)
                    .expect("decode_window m=4");
                assert_eq!(out.len(), 4);
                for (row_idx, (row, &expected_tok)) in out.into_iter().zip(expected_row).enumerate()
                {
                    let batch = row.expect("window row ok");
                    assert_eq!(
                        batch.tokens,
                        vec![expected_tok],
                        "muse m=4 fmt={fmt:?} step={step_i} row={row_idx}"
                    );
                }
            }
        }
    }

    #[test]
    fn metal_batched_window_supports_matrix_fails_closed() {
        use super::super::metal_window::supports_batched_window;
        use crate::family::spec::IndexerGeometry;
        use crate::family::step::attend::{dsa, latent};
        use crate::family::step::delta::{DeltaNames, RuleNames};
        use crate::family::step::indexer::{Indexer, IndexerNames};
        use crate::family::step::moe;
        use crate::family::step::recipe::{
            Forward, Layer, MambaNames, Mixer, Repeat, Scoring, Site,
        };

        let s = |v: &str| v.to_owned();
        let rotary = || Mixer::Attend {
            scoring: Scoring::rotary(s("blk.0"), None, true),
            slot: 0,
        };
        let dense = || Forward::Dense([s("g"), s("u"), s("d")]);
        let routed = || {
            Forward::Routed(moe::Names {
                router: s("r"),
                rule: moe::Router::SoftmaxOnly,
                stacks: [s("ge"), s("ue"), s("de")],
                shared: [s("gs"), s("us"), s("ds")],
            })
        };
        let delta_names = |rule: RuleNames| Mixer::Delta {
            names: Box::new(DeltaNames {
                rule,
                out: s("o"),
                conv: s("c"),
                a: s("a"),
                dt_bias: s("dt"),
                norm: s("n"),
            }),
            slot: 0,
        };
        let layer = |site: Site, mixer: Mixer, forward: Forward| Layer {
            norms: [None, None],
            site,
            mixer,
            forward,
        };

        // Eligible combinations.
        let eligible = [
            layer(Site::Plain, rotary(), dense()),
            layer(
                Site::PostNorm {
                    post: [s("p0"), s("p1")],
                    scale: None,
                    eps: None,
                },
                delta_names(RuleNames::Heads {
                    inputs: vec![s("qkv"), s("gate"), s("beta"), s("alpha")],
                }),
                routed(),
            ),
            layer(
                Site::Plain,
                Mixer::None,
                Forward::DenseUngated {
                    up: s("u"),
                    down: s("d"),
                    clamp: 1.0,
                },
            ),
            layer(Site::Plain, rotary(), Forward::None),
            layer(
                Site::Mixed {
                    halves: [[s("a"), s("b"), s("c")], [s("d"), s("e"), s("f")]],
                },
                delta_names(RuleNames::Channels {
                    inputs: [s("q"), s("k"), s("v"), s("g")],
                    decay_a: s("da"),
                    decay_b: s("db"),
                    rank: 4,
                    beta: s("b"),
                    delta: s("d"),
                    lower_bound: -4.0,
                    norm_eps: 1e-5,
                }),
                dense(),
            ),
            layer(
                Site::Mixed {
                    halves: [[s("a"), s("b"), s("c")], [s("d"), s("e"), s("f")]],
                },
                Mixer::Attend {
                    scoring: Scoring::Latent(Box::new(latent::Names {
                        query_low: s("ql"),
                        query_norm: s("qn"),
                        query: s("q"),
                        latent: s("l"),
                        latent_norm: s("ln"),
                        gate: s("g"),
                        out: s("o"),
                    })),
                    slot: 0,
                },
                routed(),
            ),
            layer(
                Site::Gated {
                    halves: [
                        [s("a"), s("b"), s("c"), s("d")],
                        [s("e"), s("f"), s("g"), s("h")],
                    ],
                },
                Mixer::Attend {
                    scoring: Scoring::Sparse {
                        attend: Box::new(Scoring::rotary(s("blk.0"), None, true)),
                        indexer: Box::new(Indexer {
                            names: IndexerNames {
                                query: s("iq"),
                                key: s("ik"),
                                q_norm: s("iqn"),
                                k_norm: s("ikn"),
                            },
                            geometry: IndexerGeometry {
                                heads: 2,
                                key_heads: 1,
                                head_dim: 64,
                                ratio: 4,
                                budget: 8,
                            },
                        }),
                    },
                    slot: 0,
                },
                routed(),
            ),
        ];
        assert!(supports_batched_window(4, false, true, &eligible));

        // Top-level admission gates.
        assert!(!supports_batched_window(0, false, true, &eligible));
        assert!(!supports_batched_window(1, false, true, &eligible));
        assert!(!supports_batched_window(4, true, true, &eligible));
        assert!(!supports_batched_window(4, false, false, &eligible));
        assert!(!supports_batched_window(4, false, true, &[]));

        // Unsupported sites (covers every remaining `Site` variant).
        let refused_sites = [
            Site::PostNorm {
                post: [s("p0"), s("p1")],
                scale: Some(s("sc")),
                eps: None,
            },
            Site::DepthAttention {
                queries: [Some(s("q0")), None],
                seal: false,
                repeat: Repeat::Step,
            },
            #[cfg(feature = "native-cuda")]
            Site::Routed {
                routers: [[s("r0w"), s("r0b")], [s("r1w"), s("r1b")]],
                fork: false,
            },
            #[cfg(feature = "native-cuda")]
            Site::StaticHyper {
                halves: [
                    [s("a"), s("b"), s("c"), s("d")],
                    [s("e"), s("f"), s("g"), s("h")],
                ],
            },
        ];
        for site in refused_sites {
            assert!(!supports_batched_window(
                4,
                false,
                true,
                &[layer(site, rotary(), dense())]
            ));
        }

        // Unsupported mixers.
        let refused_mixers = [
            Mixer::Mamba {
                names: Box::new(MambaNames {
                    in_proj: s("in"),
                    out_proj: s("out"),
                    conv_weight: s("cw"),
                    conv_bias: s("cb"),
                    dt_bias: s("dt"),
                    a: s("a"),
                    d: s("d"),
                    norm: s("n"),
                }),
                slot: 0,
            },
            delta_names(RuleNames::Householder {
                inputs: [s("q"), s("k"), s("v"), s("g"), s("a"), s("b")],
                householders: 2,
                eps: 1e-5,
                decay_min: None,
            }),
            Mixer::Attend {
                scoring: Scoring::Relative,
                slot: 0,
            },
            Mixer::Attend {
                scoring: Scoring::Dsa(Box::new(dsa::Names {
                    q: s("q"),
                    k: s("k"),
                    v: s("v"),
                    out: s("o"),
                    idx_k: s("ik"),
                    idx_q_b: s("iqb"),
                    idx_proj: s("ip"),
                    idx_q_norm_w: s("iqnw"),
                    idx_q_norm_b: s("iqnb"),
                    idx_k_norm_w: s("iknw"),
                    idx_k_norm_b: s("iknb"),
                })),
                slot: 0,
            },
            Mixer::Attend {
                scoring: Scoring::Sparse {
                    attend: Box::new(Scoring::Relative),
                    indexer: Box::new(Indexer {
                        names: IndexerNames {
                            query: s("iq"),
                            key: s("ik"),
                            q_norm: s("iqn"),
                            k_norm: s("ikn"),
                        },
                        geometry: IndexerGeometry {
                            heads: 2,
                            key_heads: 1,
                            head_dim: 64,
                            ratio: 4,
                            budget: 8,
                        },
                    }),
                },
                slot: 0,
            },
            #[cfg(feature = "native-cuda")]
            Mixer::Attend {
                scoring: Scoring::QkNorm {
                    stem: s("blk.0"),
                    rope_table: None,
                    shared_values: false,
                    shared_kv: false,
                },
                slot: 0,
            },
        ];
        for mixer in refused_mixers {
            assert!(!supports_batched_window(
                4,
                false,
                true,
                &[layer(Site::Plain, mixer, dense())]
            ));
        }

        // Unsupported forwards.
        let refused_forwards = [
            Forward::RoutedUngated {
                router: s("r"),
                bias: None,
                stacks: [s("u"), s("d")],
                shared: None,
            },
            Forward::StackedRouted,
        ];
        for forward in refused_forwards {
            assert!(!supports_batched_window(
                4,
                false,
                true,
                &[layer(Site::Plain, rotary(), forward)]
            ));
        }
    }

    #[test]
    fn metal_batched_window_refuses_unsupported_runner_configs_and_preserves_default_off() {
        use super::super::metal_window::parse_metal_batched_window;
        assert!(!parse_metal_batched_window(None).expect("unset"));
        assert!(!parse_metal_batched_window(Some("0")).expect("zero"));

        let ctx = 2 * INITIAL_CELLS;
        let dir = tempfile::tempdir().expect("tempdir");
        let qwen_model = dir.path().join("qwen-c1.gguf");
        write_synthetic_qwen35moe_gguf_with_ctx(&qwen_model, ctx as u32);
        let mut qwen_host =
            make_qwen_host(&qwen_model, ctx, 1, KvFormat::F16).with_batched_window(true);
        assert!(
            !qwen_host.batched(),
            "max_chunk=1 runner must fail closed even with opt-in"
        );
        let mut p0 = qwen_host.new_part(INITIAL_CELLS).expect("q p0");
        let mut p1 = qwen_host.new_part(INITIAL_CELLS).expect("q p1");
        let err = qwen_host
            .step_parts_logits(&mut [&mut p0, &mut p1], &[1, 2])
            .expect_err("max_chunk=1 must refuse step_parts_logits");
        assert!(
            matches!(err, EngError::BadRequest(_)),
            "unexpected err: {err:?}"
        );
        assert_eq!((p0.fed, p1.fed), (0, 0));
        qwen_host.sync_for_reclaim().expect("q sync");
        drop((p0, p1, qwen_host));

        let mellum_model = dir.path().join("mellum-off.gguf");
        write_synthetic_mellum_gguf_with_arch_and_ctx(&mellum_model, Some("mellum"), ctx as u32);
        let mut mellum_host = make_mellum_host(&mellum_model, ctx, 16, KvFormat::F16);
        assert!(
            !mellum_host.batched(),
            "default mellum host must stay unbatched"
        );
        let mut m0 = mellum_host.new_part(INITIAL_CELLS).expect("m p0");
        let mut m1 = mellum_host.new_part(INITIAL_CELLS).expect("m p1");
        let err = mellum_host
            .step_parts_logits(&mut [&mut m0, &mut m1], &[1, 2])
            .expect_err("default-off runner must refuse step_parts_logits");
        assert!(
            matches!(err, EngError::BadRequest(_)),
            "unexpected err: {err:?}"
        );
        assert_eq!((m0.fed, m1.fed), (0, 0));
        mellum_host.sync_for_reclaim().expect("m sync");
        drop((m0, m1, mellum_host));
    }

    #[test]
    fn metal_pooled_sessions_clamps_excess_cap_and_refuses_derived_state() {
        let ctx = 4 * INITIAL_CELLS;
        let dir = tempfile::tempdir().expect("tempdir");
        let model = dir.path().join("muse-hardening.gguf");
        write_synthetic_muse_gguf_with_ctx(&model, ctx as u32);

        let host = make_host(&model, ctx, KvFormat::F16);
        let (pooled, seed) =
            open_metal_pooled_sessions(host, 100, false).expect("clamped pooled open");
        assert_eq!(pooled.max_seqs(), 4);
        drop((seed, pooled));

        let mut derived_host = make_host(&model, ctx, KvFormat::F16);
        derived_host
            .serial
            .step_mut()
            .runner_mut()
            .set_derived_ring_rows_for_test(Some(16));
        let err = match open_metal_pooled_sessions(derived_host, 2, false) {
            Ok(_) => panic!("derived state must fail closed with allow_single=false"),
            Err(err) => err,
        };
        assert!(
            matches!(err, EngError::BadRequest(ref msg) if msg.contains("FIFI_KVQ_DERIVED_STATE=1")),
            "unexpected error: {err:?}"
        );
    }

    #[test]
    fn metal_pooled_sessions_disable_kvless_serial_prefix_reuse() {
        use crate::family::executor::KEPT_LIMITS;
        use crate::family::step::metal_serve::admit_metal_kept;

        let ctx = 2 * INITIAL_CELLS;
        let dir = tempfile::tempdir().expect("tempdir");
        let model = dir.path().join("muse-no-kvless-reuse.gguf");
        write_synthetic_muse_gguf_with_ctx(&model, ctx as u32);
        let runner = MetalStepRunner::open_gguf_muse_with_kv_format(&model, ctx, 16, KvFormat::F16)
            .expect("open synthetic muse");
        let vocab = runner.vocab();
        let live = runner.live_bytes() as u64;
        let ws = runner.recommended_max_working_set_size().unwrap_or(0) as u64;
        let ledger =
            ResourceLedger::from_current_mac((ws > 0).then_some(ws), live, None, false, 0, 0)
                .expect("mac ledger");
        let serial = SerialDecode::new(MetalTokenStepper::new(runner), vec![], vocab, ctx)
            .with_resource_ledger(Arc::clone(&ledger))
            .with_reuse_limits(16, Some(1 << 20), admit_metal_kept, KEPT_LIMITS);
        assert!(
            serial.prefix_store_active(),
            "single-session SerialDecode keeps prefix reuse armed"
        );
        let host = MetalPartHost::new(serial, vec![], vocab, ctx, ledger);
        let (mut pooled, mut s0) = open_metal_pooled_sessions(host, 2, false).expect("open pooled");
        let mut s1 = pooled.new_session().expect("s1");
        assert!(!pooled.prefix_store_active());
        assert_eq!(pooled.prefix_limits(), StoreLimits::NONE);
        assert_eq!(pooled.prefix_block_spacing(), None);
        assert!(!pooled.has_disk_tier());
        assert!(pooled.prefix_report().is_none());

        let prompt_a: Vec<u32> = (0..20).map(|i| ((i * 5 + 1) % 30) as u32).collect();
        let prompt_b: Vec<u32> = (0..20).map(|i| ((i * 7 + 3) % 30) as u32).collect();
        let mut ref_a = make_host(&model, ctx, KvFormat::F16);
        ref_a
            .feed_rows(&prompt_a[..prompt_a.len() - 1])
            .expect("ref a");
        let ref_tok_a = argmax(
            &ref_a
                .logits(*prompt_a.last().unwrap())
                .expect("ref a logits"),
        );
        drop(ref_a);
        let mut ref_b = make_host(&model, ctx, KvFormat::F16);
        ref_b
            .feed_rows(&prompt_b[..prompt_b.len() - 1])
            .expect("ref b");
        let ref_tok_b = argmax(
            &ref_b
                .logits(*prompt_b.last().unwrap())
                .expect("ref b logits"),
        );
        drop(ref_b);

        let tok = test_tokenizer(32);
        pooled.reset(&mut s0).expect("reset s0");
        pooled.prefill(&mut s0, &prompt_a).expect("prefill s0");
        assert!(
            !pooled
                .save_prefix(&s0, &prompt_a[..16], SaveKind::Periodic)
                .expect("save_prefix")
        );
        assert_eq!(
            pooled.restore_prefix(&mut s1, &prompt_a).expect("restore"),
            0
        );
        assert_eq!(
            pooled
                .restore_prefix_under(&mut s1, &prompt_a, 16)
                .expect("restore_under"),
            0
        );
        assert!(matches!(
            pooled.start_async_disk_promote(&prompt_a, Some(16), Arc::new(AtomicBool::new(false))),
            AsyncDiskPromoteStart::NotNeeded
        ));
        pooled.reset(&mut s1).expect("reset s1");
        pooled.prefill(&mut s1, &prompt_b).expect("prefill s1");

        let mut g0 =
            GenerationState::non_sampling(IncrementalDecoder::new(&tok)).with_max_tokens(1);
        let mut g1 =
            GenerationState::non_sampling(IncrementalDecoder::new(&tok)).with_max_tokens(1);
        let _ = pooled.decode(&mut s0, &mut g0).expect("decode s0");
        let _ = pooled.decode(&mut s1, &mut g1).expect("decode s1");
        assert_eq!(pooled.history(&s0).last().copied(), Some(ref_tok_a));
        assert_eq!(pooled.history(&s1).last().copied(), Some(ref_tok_b));
    }

    fn verify_full_kv_prefix_reuse_case(
        name: &str,
        runner: MetalStepRunner,
        ref_host: &mut MetalPartHost,
        ctx: usize,
    ) {
        let shape = runner.snapshot_shape().clone();
        let reuse = HostSnapshotReuse::new(
            StoreLimits {
                roots: 4,
                entries: 8,
            },
            None,
            shape,
            ctx,
        );
        let host = wrap_runner(runner, ctx).with_snapshot_reuse(reuse);
        let (mut pooled, mut s0) = open_metal_pooled_sessions(host, 2, false).expect("open pooled");
        let mut s1 = pooled.new_session().expect("s1");
        assert!(pooled.prefix_store_active(), "{name}: prefix store active");
        assert!(
            pooled.prefix_limits().entries >= 8,
            "{name}: prefix limits active"
        );
        assert_eq!(
            pooled.prefix_block_spacing(),
            crate::family::session::prefix_block_spacing(),
            "{name}: prefix_block_spacing forwarded"
        );
        assert!(!pooled.has_disk_tier(), "{name}: disk tier off");

        let prompt_a_prefix: Vec<u32> = (0..17).map(|i| ((i * 5 + 1) % 30) as u32).collect();
        let mut prompt_a_ext = prompt_a_prefix.clone();
        prompt_a_ext.extend_from_slice(&[9, 14, 3, 21]);
        let prompt_b: Vec<u32> = (0..20).map(|i| ((i * 7 + 3) % 30) as u32).collect();

        let ref_fed = prompt_a_ext.len() - 1;
        ref_host
            .feed_rows(&prompt_a_ext[..ref_fed])
            .expect("ref prefill");
        let snap1 = ref_host
            .runner()
            .export_snapshot(ref_fed)
            .expect("export snap1");
        ref_host
            .serial
            .step_mut()
            .runner_mut()
            .import_snapshot(&snap1)
            .expect("import snap1");
        let snap2 = ref_host
            .runner()
            .export_snapshot(ref_fed)
            .expect("export snap2");
        assert_eq!(
            snap1.buffer(),
            snap2.buffer(),
            "{name}: export->import->export snapshot bytes must match exactly"
        );
        let ref_tok = argmax(
            &ref_host
                .logits(*prompt_a_ext.last().unwrap())
                .expect("ref logits"),
        );

        let tok = test_tokenizer(32);
        pooled.set_tenant_scope(Some("tenant-a"));
        pooled.reset(&mut s0).expect("reset s0");
        pooled
            .prefill(&mut s0, &prompt_a_prefix)
            .expect("prefill s0 prefix");
        assert!(
            pooled
                .save_prefix(&s0, &prompt_a_prefix, SaveKind::Periodic)
                .expect("save_prefix"),
            "{name}: expected snapshot save"
        );
        assert_eq!(
            pooled.prefix_report().expect("report").entries,
            1,
            "{name}: expected 1 entry"
        );
        pooled.after_emit().expect("after_emit");

        // Verify restore_prefix_under respects tip < saved_len (miss) and tip == saved_len (hit).
        pooled.reset(&mut s1).expect("reset s1 poison");
        pooled
            .prefill(&mut s1, &prompt_b)
            .expect("prefill s1 poison");
        pooled.reset(&mut s1).expect("reset s1 tip miss");
        assert_eq!(
            pooled
                .restore_prefix_under(&mut s1, &prompt_a_ext, prompt_a_prefix.len() - 1)
                .expect("restore under short tip"),
            0,
            "{name}: tip below saved prefix must miss"
        );
        pooled.reset(&mut s1).expect("reset s1 restore");
        let covered = pooled
            .restore_prefix_under(&mut s1, &prompt_a_ext, prompt_a_prefix.len())
            .expect("restore s1");
        assert_eq!(covered, prompt_a_prefix.len(), "{name}: expected full hit");
        pooled
            .prefill(&mut s1, &prompt_a_ext[covered..])
            .expect("prefill s1 tail");
        let mut g1 =
            GenerationState::non_sampling(IncrementalDecoder::new(&tok)).with_max_tokens(1);
        let _ = pooled.decode(&mut s1, &mut g1).expect("decode s1");
        assert_eq!(
            pooled.history(&s1).last().copied(),
            Some(ref_tok),
            "{name}: restored full-KV output must match solo reference"
        );

        // Cross-tenant isolation: tenant-b must miss tenant-a's saved prefix; tenant-a still hits.
        pooled.set_tenant_scope(Some("tenant-b"));
        pooled.reset(&mut s1).expect("reset s1 tenant-b");
        assert_eq!(
            pooled
                .restore_prefix(&mut s1, &prompt_a_ext)
                .expect("restore tenant-b"),
            0,
            "{name}: tenant-b must not see tenant-a prefix"
        );
        pooled.set_tenant_scope(Some("tenant-a"));
        pooled.reset(&mut s1).expect("reset s1 tenant-a");
        assert_eq!(
            pooled
                .restore_prefix(&mut s1, &prompt_a_ext)
                .expect("restore tenant-a"),
            prompt_a_prefix.len(),
            "{name}: tenant-a must still hit"
        );
        assert!(
            pooled.evict_one_prefix_entry(None).is_some(),
            "{name}: evict should free saved entry"
        );
        assert_eq!(
            pooled.prefix_report().expect("report after evict").entries,
            0,
            "{name}: store should be empty after eviction"
        );
    }

    #[test]
    fn metal_pooled_sessions_full_kv_prefix_reuse_isolates_parts_and_tenants() {
        let ctx = 2 * INITIAL_CELLS;
        let dir = tempfile::tempdir().expect("tempdir");

        // 1. Muse F16
        let muse_path = dir.path().join("muse-fkv.gguf");
        write_synthetic_muse_gguf_with_ctx(&muse_path, ctx as u32);
        let runner =
            MetalStepRunner::open_gguf_muse_with_kv_format(&muse_path, ctx, 16, KvFormat::F16)
                .expect("open muse f16");
        let mut ref_host = make_host(&muse_path, ctx, KvFormat::F16);
        verify_full_kv_prefix_reuse_case("muse_f16", runner, &mut ref_host, ctx);
        drop(ref_host);

        // 2. Muse KV_INT8_G32
        let runner =
            MetalStepRunner::open_gguf_muse_with_kv_format(&muse_path, ctx, 16, KV_INT8_G32)
                .expect("open muse int8");
        let mut ref_host = make_host(&muse_path, ctx, KV_INT8_G32);
        verify_full_kv_prefix_reuse_case("muse_int8", runner, &mut ref_host, ctx);
        drop(ref_host);

        // 3. Mellum SWA + MoE F16
        let mellum_path = dir.path().join("mellum-fkv.gguf");
        write_synthetic_mellum_gguf_with_arch_and_ctx(&mellum_path, Some("mellum"), ctx as u32);
        let runner =
            MetalStepRunner::open_gguf_mellum_with_kv_format(&mellum_path, ctx, 16, KvFormat::F16)
                .expect("open mellum f16");
        let mut ref_host = make_mellum_host(&mellum_path, ctx, 16, KvFormat::F16);
        verify_full_kv_prefix_reuse_case("mellum_f16", runner, &mut ref_host, ctx);
        drop(ref_host);

        // 4. Mellum SWA + MoE KV_INT8_G32 (multi-head interleaved <-> split-plane transpose)
        let runner =
            MetalStepRunner::open_gguf_mellum_with_kv_format(&mellum_path, ctx, 16, KV_INT8_G32)
                .expect("open mellum int8");
        let mut ref_host = make_mellum_host(&mellum_path, ctx, 16, KV_INT8_G32);
        verify_full_kv_prefix_reuse_case("mellum_int8", runner, &mut ref_host, ctx);
        drop(ref_host);

        // 5. Qwen35MoE DeltaNet + MoE F16
        let qwen_path = dir.path().join("qwen-fkv.gguf");
        write_synthetic_qwen35moe_gguf_with_ctx(&qwen_path, ctx as u32);
        let runner =
            MetalStepRunner::open_gguf_qwen_with_kv_format(&qwen_path, ctx, 16, KvFormat::F16)
                .expect("open qwen f16");
        let mut ref_host = make_qwen_host(&qwen_path, ctx, 16, KvFormat::F16);
        verify_full_kv_prefix_reuse_case("qwen_f16", runner, &mut ref_host, ctx);
        drop(ref_host);

        // 6. Qwen35MoE DeltaNet + MoE KV_INT8_G32
        let runner =
            MetalStepRunner::open_gguf_qwen_with_kv_format(&qwen_path, ctx, 16, KV_INT8_G32)
                .expect("open qwen int8");
        let mut ref_host = make_qwen_host(&qwen_path, ctx, 16, KV_INT8_G32);
        verify_full_kv_prefix_reuse_case("qwen_int8", runner, &mut ref_host, ctx);
        drop(ref_host);

        // 7. Mixed-latent (Site::Mixed + Rule::Channels DeltaNet + Scoring::Latent MLA) F16
        assert!(State::<MetalBuffer>::metal_visit_formats_supported(
            KvFormat::F16,
            Some(KvFormat::F16)
        ));
        assert!(State::<MetalBuffer>::metal_visit_formats_supported(
            KvFormat::F16,
            Some(KV_INT8_G32)
        ));
        assert!(State::<MetalBuffer>::metal_visit_formats_supported(
            KV_INT8_G32,
            Some(KvFormat::F16)
        ));
        assert!(State::<MetalBuffer>::metal_visit_formats_supported(
            KV_INT8_G32,
            Some(KV_INT8_G32)
        ));
        assert!(State::<MetalBuffer>::metal_visit_formats_supported(
            KvFormat::F16,
            None
        ));
        assert!(!State::<MetalBuffer>::metal_visit_formats_supported(
            KV_INT8_G32,
            None
        ));
        assert!(!State::<MetalBuffer>::metal_visit_formats_supported(
            KvFormat::F32,
            None
        ));
        let ml_path = dir.path().join("mixed-latent-fkv.gguf");
        write_synthetic_mixed_latent_gguf(&ml_path);
        let runner = open_synthetic_mixed_latent_runner(&ml_path, ctx, 4).expect("open ml f16");
        assert!(runner.supports_full_kv_snapshot());
        let mut ref_host = wrap_runner(
            open_synthetic_mixed_latent_runner(&ml_path, ctx, 4).expect("open ml f16 ref"),
            ctx,
        );
        verify_full_kv_prefix_reuse_case("mixed_latent_f16", runner, &mut ref_host, ctx);
    }

    #[test]
    fn metal_pooled_mixed_latent_disk_tier_restart_and_batched_window_parity() {
        let ctx = 4 * INITIAL_CELLS;
        let dir = tempfile::tempdir().expect("tempdir");
        let ml_path = dir.path().join("mixed-latent-disk.gguf");
        write_synthetic_mixed_latent_gguf(&ml_path);
        // Leave `disk_dir` uncreated so `HostStoreDisk` creates it owner-only (0o700).
        let disk_dir = dir.path().join("kv-disk");
        let kv_cfg = crate::family::kv_disk::KvCacheSettings {
            enabled: Some(true),
            dir: Some(disk_dir.clone()),
            quota_bytes: Some(1 << 30),
        };
        let text_id = crate::tokenizer::TokenizerIdentity {
            tokenizer_json: [1u8; 32],
            tokenizer_config_json: [2u8; 32],
            chat_template_jinja: [3u8; 32],
            generation_config_json: [4u8; 32],
        };
        let weights_hex = "deadbeef".repeat(8);
        let limits = StoreLimits {
            roots: 4,
            entries: 34,
        };
        let prefix_len = crate::family::kv_disk::MIN_POSITIONS + 16;
        let prompt_a_prefix: Vec<u32> =
            (0..prefix_len).map(|i| ((i * 5 + 1) % 30) as u32).collect();
        let mut prompt_a_ext = prompt_a_prefix.clone();
        prompt_a_ext.extend_from_slice(&[9, 14, 3, 21]);
        let prompt_b: Vec<u32> = (0..12).map(|i| ((i * 7 + 3) % 30) as u32).collect();
        let prompt_c: Vec<u32> = (0..8).map(|i| ((i * 3 + 5) % 30) as u32).collect();
        let prompts = [&prompt_a_ext, &prompt_b, &prompt_c];

        // Compute solo reference greedy tokens across 3 decode steps for all 3 prompts.
        let mut solo_toks = Vec::with_capacity(3);
        for prompt in prompts {
            let mut r = open_synthetic_mixed_latent_runner(&ml_path, ctx, 4).expect("open solo");
            r.feed_tokens(&prompt[..prompt.len() - 1], 0)
                .expect("solo feed");
            let mut next = *prompt.last().unwrap();
            let mut emitted = Vec::with_capacity(3);
            for step_i in 0..3 {
                let logits = r
                    .decode_logits(next, prompt.len() - 1 + step_i)
                    .expect("solo logits");
                next = argmax(&logits);
                emitted.push(next);
            }
            solo_toks.push(emitted);
            drop(r);
        }

        let open_reuse = |layout: &crate::family::step::layout::StepStateLayout| {
            crate::family::kv_disk::with_test_probe_rate(
                crate::family::kv_disk::HEALTHY_TEST_PROBE_RATE_BPS,
                || {
                    HostSnapshotReuse::open_explicit_with_min_disk_entries(
                        "mixed_latent_disk_test",
                        "raon1",
                        "step.raon1.metal",
                        "metal",
                        Some(&kv_cfg),
                        true,
                        weights_hex.clone(),
                        &text_id,
                        layout,
                        "mixed-latent-f16".into(),
                        limits,
                        34,
                    )
                },
            )
            .expect("open disk reuse")
        };

        // First process: save prefix under tenant-a and flush `SaveKind::Tip` to disk tier.
        {
            let runner = open_synthetic_mixed_latent_runner(&ml_path, ctx, 4).expect("open writer");
            assert!(runner.supports_full_kv_snapshot());
            let reuse = open_reuse(runner.state_layout());
            assert!(reuse.has_disk_tier(), "disk tier must be active");
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                let mode = std::fs::metadata(&disk_dir)
                    .expect("stat kv-disk")
                    .permissions()
                    .mode()
                    & 0o777;
                assert_eq!(mode, 0o700, "kv-disk must be owner-only");
            }
            let host = wrap_runner(runner, ctx).with_snapshot_reuse(reuse);
            let (mut pooled, mut s0) = open_metal_pooled_sessions(host, 2, false).expect("writer");
            assert!(pooled.has_disk_tier());
            pooled.set_tenant_scope(Some("tenant-a"));
            pooled.reset(&mut s0).expect("reset writer");
            pooled.prefill(&mut s0, &prompt_a_prefix).expect("prefill");
            assert!(
                pooled
                    .save_prefix(&s0, &prompt_a_prefix, SaveKind::Tip)
                    .expect("save tip"),
                "expected disk-backed tip snapshot save"
            );
            pooled.background_drain();
            assert!(
                !pooled.background_pending(),
                "disk tier flush must complete before restart"
            );
        }
        let persisted_files = std::fs::read_dir(&disk_dir)
            .expect("read kv-disk")
            .filter_map(std::result::Result::ok)
            .filter(|entry| entry.file_name() != "LOCK")
            .count();
        assert!(
            persisted_files > 0,
            "kv-disk directory must contain persisted manifest or object files beyond LOCK"
        );

        // Fresh process: restore from disk under tenant isolation and decode in batched window.
        let tok = test_tokenizer(32);
        let runner = open_synthetic_mixed_latent_runner(&ml_path, ctx, 4).expect("open reader");
        let reuse = open_reuse(runner.state_layout());
        assert!(reuse.has_disk_tier());
        let host = wrap_runner(runner, ctx)
            .with_snapshot_reuse(reuse)
            .with_batched_window(true);
        assert!(host.batched());
        let (mut pooled, mut s0) = open_metal_pooled_sessions(host, 3, false).expect("reader");
        let mut s1 = pooled.new_session().expect("s1");
        let mut s2 = pooled.new_session().expect("s2");

        pooled.set_tenant_scope(Some("tenant-b"));
        pooled.reset(&mut s0).expect("reset tenant-b");
        assert_eq!(
            pooled
                .restore_prefix(&mut s0, &prompt_a_ext)
                .expect("tenant-b restore"),
            0,
            "tenant-b must miss tenant-a disk prefix"
        );

        pooled.set_tenant_scope(Some("tenant-a"));
        pooled.reset(&mut s0).expect("reset tenant-a");
        let covered = pooled
            .restore_prefix(&mut s0, &prompt_a_ext)
            .expect("tenant-a disk restore");
        assert_eq!(
            covered,
            prompt_a_prefix.len(),
            "tenant-a must restore saved mixed-latent prefix from disk"
        );
        assert_eq!(
            pooled.prefix_report().expect("report").tier.source,
            crate::sched::job::PrefixSource::Disk,
            "restored prefix after full restart must come from disk tier"
        );
        pooled
            .prefill(&mut s0, &prompt_a_ext[covered..])
            .expect("prefill s0 tail");
        pooled.reset(&mut s1).expect("reset s1");
        pooled.prefill(&mut s1, &prompt_b).expect("prefill s1");
        pooled.reset(&mut s2).expect("reset s2");
        pooled.prefill(&mut s2, &prompt_c).expect("prefill s2");

        let mut g0 =
            GenerationState::non_sampling(IncrementalDecoder::new(&tok)).with_max_tokens(3);
        let mut g1 =
            GenerationState::non_sampling(IncrementalDecoder::new(&tok)).with_max_tokens(3);
        let mut g2 =
            GenerationState::non_sampling(IncrementalDecoder::new(&tok)).with_max_tokens(3);
        let expected_steps: Vec<[u32; 3]> = (0..3)
            .map(|s| [solo_toks[0][s], solo_toks[1][s], solo_toks[2][s]])
            .collect();
        let mut sessions = [&mut s0, &mut s1, &mut s2];
        for (step_i, expected_row) in expected_steps.iter().enumerate() {
            let mut gens = [&mut g0, &mut g1, &mut g2];
            let out = pooled
                .decode_window(&mut sessions, &mut gens)
                .expect("decode_window after disk restore");
            assert_eq!(out.len(), 3);
            for (row_idx, (row, &expected_tok)) in out.into_iter().zip(expected_row).enumerate() {
                let batch = row.expect("window row ok");
                assert_eq!(
                    batch.tokens,
                    vec![expected_tok],
                    "mixed-latent disk+window step={step_i} row={row_idx}"
                );
            }
        }
    }

    #[test]
    fn metal_batched_window_matches_solo_mixed_latent_channel_delta_and_mla() {
        let ctx = 3 * INITIAL_CELLS;
        let dir = tempfile::tempdir().expect("tempdir");
        let model = dir.path().join("mixed-latent-window.gguf");
        write_synthetic_mixed_latent_gguf(&model);
        let tok = test_tokenizer(32);
        let prompts: [Vec<u32>; 3] = [vec![3, 11], vec![5, 9, 17, 2], vec![1, 14, 7, 23, 6, 19]];

        let mut c1_host = wrap_runner(
            open_synthetic_mixed_latent_runner(&model, ctx, 1).expect("open mixed-latent c1"),
            ctx,
        )
        .with_batched_window(true);
        assert!(
            !c1_host.batched(),
            "mixed-latent max_chunk=1 runner must fail closed"
        );
        c1_host.sync_for_reclaim().expect("c1 sync");
        drop(c1_host);

        let mut off_host = wrap_runner(
            open_synthetic_mixed_latent_runner(&model, ctx, 4).expect("open mixed-latent off"),
            ctx,
        );
        assert!(
            !off_host.batched(),
            "mixed-latent default-off host must stay unbatched"
        );
        let mut o0 = off_host.new_part(INITIAL_CELLS).expect("o0");
        let mut o1 = off_host.new_part(INITIAL_CELLS).expect("o1");
        let err = off_host
            .step_parts_logits(&mut [&mut o0, &mut o1], &[1, 2])
            .expect_err("default-off mixed-latent must refuse step_parts_logits");
        assert!(
            matches!(err, EngError::BadRequest(_)),
            "unexpected err: {err:?}"
        );
        off_host.sync_for_reclaim().expect("off sync");
        drop((o0, o1, off_host));

        // Verify single-plane MLA grow_state_for_cells copies latent KV rows faithfully.
        let mut solo_grow_ref =
            open_synthetic_mixed_latent_runner(&model, ctx, 4).expect("open solo grow ref");
        solo_grow_ref
            .feed_tokens(&prompts[1][..prompts[1].len() - 1], 0)
            .expect("solo grow feed");
        let solo_grow_logits = solo_grow_ref
            .decode_logits(*prompts[1].last().unwrap(), prompts[1].len() - 1)
            .expect("solo grow logits");
        drop(solo_grow_ref);

        let mut grow_host = wrap_runner(
            open_synthetic_mixed_latent_runner(&model, ctx, 4).expect("open mixed-latent grow"),
            ctx,
        );
        let mut gp = grow_host.new_part(INITIAL_CELLS).expect("gp");
        grow_host.swap_part(&mut gp);
        grow_host
            .feed_rows(&prompts[1][..prompts[1].len() - 1])
            .expect("grow prefill");
        grow_host.swap_part(&mut gp);
        grow_host
            .grow_part(&mut gp, INITIAL_CELLS + 8)
            .expect("single-plane MLA grow_part");
        assert_eq!(MetalPartHost::part_cells(&gp), INITIAL_CELLS + 8);
        grow_host.swap_part(&mut gp);
        let grown_logits = grow_host
            .logits(*prompts[1].last().unwrap())
            .expect("grown logits");
        let grow_max_abs = grown_logits
            .iter()
            .zip(&solo_grow_logits)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        eprintln!("metal_mixed_latent_grow_part max_abs={grow_max_abs:.4e}");
        assert!(
            grow_max_abs <= 1e-3,
            "mixed-latent grow_part diverged: max_abs={grow_max_abs:.4e}"
        );
        assert_eq!(argmax(&grown_logits), argmax(&solo_grow_logits));
        grow_host.swap_part(&mut gp);
        grow_host.sync_for_reclaim().expect("grow sync");
        drop((gp, grow_host));

        let mut solo_toks = Vec::with_capacity(3);
        let mut solo_first_logits = Vec::with_capacity(3);
        for prompt in &prompts {
            let mut r = open_synthetic_mixed_latent_runner(&model, ctx, 4).expect("open solo");
            r.feed_tokens(&prompt[..prompt.len() - 1], 0)
                .expect("solo feed");
            let mut next = *prompt.last().unwrap();
            let mut emitted = Vec::with_capacity(3);
            for step_i in 0..3 {
                let pos = prompt.len() - 1 + step_i;
                let logits = r.decode_logits(next, pos).expect("solo decode_logits");
                if step_i == 0 {
                    solo_first_logits.push(logits.clone());
                }
                next = argmax(&logits);
                emitted.push(next);
            }
            solo_toks.push(emitted);
            drop(r);
        }

        let mut host = wrap_runner(
            open_synthetic_mixed_latent_runner(&model, ctx, 4).expect("open mixed-latent logits"),
            ctx,
        )
        .with_batched_window(true);
        assert!(host.batched(), "mixed-latent host must report batched");
        assert!(!host.draws_on_device());
        let mut p0 = host.new_part(INITIAL_CELLS).expect("p0");
        let mut p1 = host.new_part(INITIAL_CELLS).expect("p1");
        let mut p2 = host.new_part(INITIAL_CELLS).expect("p2");
        for (p, prompt) in [
            (&mut p0, &prompts[0]),
            (&mut p1, &prompts[1]),
            (&mut p2, &prompts[2]),
        ] {
            host.swap_part(p);
            host.feed_rows(&prompt[..prompt.len() - 1])
                .expect("mixed-latent prefill");
            host.swap_part(p);
        }
        let got = host
            .step_parts_logits(
                &mut [&mut p0, &mut p1, &mut p2],
                &[
                    *prompts[0].last().unwrap(),
                    *prompts[1].last().unwrap(),
                    *prompts[2].last().unwrap(),
                ],
            )
            .expect("mixed-latent step_parts_logits");
        assert_eq!(got.len(), 3);
        for (row_idx, (g, w)) in got.iter().zip(&solo_first_logits).enumerate() {
            let max_abs = g
                .iter()
                .zip(w)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            eprintln!("metal_batched_window_mixed_latent row={row_idx} max_abs={max_abs:.4e}");
            assert!(
                max_abs <= 1e-3,
                "mixed-latent row={row_idx} diverged: max_abs={max_abs:.4e}"
            );
            assert_eq!(
                argmax(g),
                solo_toks[row_idx][0],
                "mixed-latent row={row_idx}"
            );
        }
        assert_eq!(p0.fed, prompts[0].len());
        assert_eq!(p1.fed, prompts[1].len());
        assert_eq!(p2.fed, prompts[2].len());
        host.sync_for_reclaim().expect("sync reclaim");
        drop((p0, p1, p2, host));

        let expected_steps: Vec<[u32; 3]> = (0..3)
            .map(|s| [solo_toks[0][s], solo_toks[1][s], solo_toks[2][s]])
            .collect();
        for batched in [false, true] {
            let mode_host = wrap_runner(
                open_synthetic_mixed_latent_runner(&model, ctx, 4).expect("open pooled mode"),
                ctx,
            )
            .with_batched_window(batched);
            assert_eq!(mode_host.batched(), batched);
            let (mut pooled, mut s0) =
                open_metal_pooled_sessions(mode_host, 3, false).expect("open pooled 3");
            let mut s1 = pooled.new_session().expect("s1");
            let mut s2 = pooled.new_session().expect("s2");
            let mut sessions = [&mut s0, &mut s1, &mut s2];
            for (s, prompt) in sessions.iter_mut().zip(&prompts) {
                pooled.reset(s).expect("reset");
                pooled.prefill(s, prompt).expect("prefill");
            }
            let mut g0 =
                GenerationState::non_sampling(IncrementalDecoder::new(&tok)).with_max_tokens(3);
            let mut g1 =
                GenerationState::non_sampling(IncrementalDecoder::new(&tok)).with_max_tokens(3);
            let mut g2 =
                GenerationState::non_sampling(IncrementalDecoder::new(&tok)).with_max_tokens(3);
            for (step_i, expected_row) in expected_steps.iter().enumerate() {
                let mut gens = [&mut g0, &mut g1, &mut g2];
                let out = pooled
                    .decode_window(&mut sessions, &mut gens)
                    .expect("decode_window");
                assert_eq!(out.len(), 3);
                for (row_idx, (row, &expected_tok)) in out.into_iter().zip(expected_row).enumerate()
                {
                    let batch = row.expect("window row ok");
                    assert_eq!(
                        batch.tokens,
                        vec![expected_tok],
                        "mixed-latent batched={batched} step={step_i} row={row_idx}"
                    );
                }
            }
        }
    }

    fn prefill_three_parts(host: &mut MetalPartHost, prompts: &[Vec<u32>; 3]) -> [MetalPart; 3] {
        let mut p0 = host.new_part(INITIAL_CELLS).expect("p0");
        let mut p1 = host.new_part(INITIAL_CELLS).expect("p1");
        let mut p2 = host.new_part(INITIAL_CELLS).expect("p2");
        for (p, prompt) in [
            (&mut p0, &prompts[0]),
            (&mut p1, &prompts[1]),
            (&mut p2, &prompts[2]),
        ] {
            host.swap_part(p);
            host.feed_rows(&prompt[..prompt.len() - 1])
                .expect("tile prefill");
            host.swap_part(p);
        }
        [p0, p1, p2]
    }

    fn assert_logits_close(label: &str, got: &[Vec<f32>], want: &[Vec<f32>], tol: f32) {
        assert_eq!(got.len(), want.len(), "{label}: row count mismatch");
        for (row_idx, (g, w)) in got.iter().zip(want).enumerate() {
            let max_abs = g
                .iter()
                .zip(w)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            eprintln!("{label} row={row_idx} max_abs={max_abs:.4e}");
            assert!(
                max_abs <= tol,
                "{label} row={row_idx} diverged: max_abs={max_abs:.4e} > {tol:.4e}"
            );
            assert_eq!(argmax(g), argmax(w), "{label} row={row_idx} argmax");
        }
    }

    fn collect_solo_three(
        mut open: impl FnMut() -> MetalStepRunner,
        prompts: &[Vec<u32>; 3],
        steps: usize,
    ) -> (Vec<Vec<f32>>, Vec<[u32; 3]>) {
        let mut first_logits = Vec::with_capacity(3);
        let mut toks = Vec::with_capacity(3);
        for prompt in prompts {
            let mut r = open();
            r.feed_tokens(&prompt[..prompt.len() - 1], 0)
                .expect("solo feed");
            let mut next = *prompt.last().expect("prompt last");
            let mut emitted = Vec::with_capacity(steps);
            for step_i in 0..steps {
                let logits = r
                    .decode_logits(next, prompt.len() - 1 + step_i)
                    .expect("solo decode_logits");
                if step_i == 0 {
                    first_logits.push(logits.clone());
                }
                next = argmax(&logits);
                emitted.push(next);
            }
            toks.push(emitted);
        }
        let by_step = (0..steps)
            .map(|s| [toks[0][s], toks[1][s], toks[2][s]])
            .collect();
        (first_logits, by_step)
    }

    #[test]
    fn metal_batched_window_multitile_offset_mixed_and_postnorm_softcap_parity() {
        let ctx = 3 * INITIAL_CELLS;
        let dir = tempfile::tempdir().expect("tempdir");
        let mixed_model = dir.path().join("mixed-multitile.gguf");
        let muse_model = dir.path().join("muse-multitile.gguf");
        write_synthetic_mixed_latent_gguf(&mixed_model);
        write_synthetic_muse_gguf_with_ctx(&muse_model, ctx as u32);
        let tok = test_tokenizer(32);
        let prompts: [Vec<u32>; 3] = [vec![3, 11], vec![5, 9, 17, 2], vec![1, 14, 7, 23, 6, 19]];
        let tokens = [
            *prompts[0].last().expect("p0 last"),
            *prompts[1].last().expect("p1 last"),
            *prompts[2].last().expect("p2 last"),
        ];

        // Part A: Site::Mixed + RuleNames::Channels + Scoring::Latent multi-tile offset > 0.
        let (mixed_solo, _) = collect_solo_three(
            || open_synthetic_mixed_latent_runner(&mixed_model, ctx, 4).expect("open mixed solo"),
            &prompts,
            1,
        );
        let mut mixed_untiled: Option<Vec<Vec<f32>>> = None;
        for cap in [3usize, 2, 1] {
            let mut host = wrap_runner(
                open_synthetic_mixed_latent_runner(&mixed_model, ctx, 4).expect("open mixed tile"),
                ctx,
            )
            .with_batched_window(true);
            let [p0, p1, p2] = prefill_three_parts(&mut host, &prompts);
            let fed_before = [p0.fed, p1.fed, p2.fed];
            let states = [&p0.state, &p1.state, &p2.state];
            if cap == 3 {
                let err = host
                    .serial
                    .step_mut()
                    .runner_mut()
                    .step_window_logits_with_tile_cap(&states, &fed_before, &tokens, None, 0)
                    .expect_err("tile_cap=0 must refuse");
                assert!(
                    matches!(err, EngError::BadRequest(_)),
                    "unexpected: {err:?}"
                );
                assert_eq!([p0.fed, p1.fed, p2.fed], fed_before);
            }
            let got = host
                .serial
                .step_mut()
                .runner_mut()
                .step_window_logits_with_tile_cap(&states, &fed_before, &tokens, None, cap)
                .expect("mixed tiled step_window_logits");
            assert_logits_close(&format!("mixed_tile{cap}_vs_solo"), &got, &mixed_solo, 1e-3);
            if let Some(ref base) = mixed_untiled {
                assert_logits_close(&format!("mixed_tile{cap}_vs_tile3"), &got, base, 1e-5);
            } else {
                mixed_untiled = Some(got);
            }
            host.sync_for_reclaim().expect("mixed tile sync");
        }

        // Part B: Site::PostNorm + final_softcap=1.0 multi-tile offset > 0 in F16 and KV_INT8_G32.
        for (fmt_label, fmt) in [("f16", KvFormat::F16), ("int8_g32", KV_INT8_G32)] {
            let (solo_logits, expected_steps) = collect_solo_three(
                || {
                    MetalStepRunner::open_gguf_muse_with_kv_format(&muse_model, ctx, 4, fmt)
                        .expect("open muse solo")
                },
                &prompts,
                3,
            );
            let mut muse_untiled: Option<Vec<Vec<f32>>> = None;
            for cap in [3usize, 2, 1] {
                let mut host = wrap_runner(
                    MetalStepRunner::open_gguf_muse_with_kv_format(&muse_model, ctx, 4, fmt)
                        .expect("open muse tile"),
                    ctx,
                )
                .with_batched_window(true);
                let [p0, p1, p2] = prefill_three_parts(&mut host, &prompts);
                let fed_before = [p0.fed, p1.fed, p2.fed];
                let states = [&p0.state, &p1.state, &p2.state];
                let got = host
                    .serial
                    .step_mut()
                    .runner_mut()
                    .step_window_logits_with_tile_cap(&states, &fed_before, &tokens, None, cap)
                    .expect("muse tiled step_window_logits");
                for (row_idx, row) in got.iter().enumerate() {
                    for &logit in row {
                        assert!(
                            logit.abs() <= 1.0 + 1e-4,
                            "muse_{fmt_label}_tile{cap} row={row_idx} softcap missed: {logit}"
                        );
                    }
                }
                assert_logits_close(
                    &format!("muse_{fmt_label}_tile{cap}_vs_solo"),
                    &got,
                    &solo_logits,
                    1e-3,
                );
                if let Some(ref base) = muse_untiled {
                    assert_logits_close(
                        &format!("muse_{fmt_label}_tile{cap}_vs_tile3"),
                        &got,
                        base,
                        1e-5,
                    );
                } else {
                    muse_untiled = Some(got);
                }
                host.sync_for_reclaim().expect("muse tile sync");
            }

            for batched in [false, true] {
                let mode_host = wrap_runner(
                    MetalStepRunner::open_gguf_muse_with_kv_format(&muse_model, ctx, 4, fmt)
                        .expect("open muse pooled"),
                    ctx,
                )
                .with_batched_window(batched);
                assert_eq!(mode_host.batched(), batched);
                let (mut pooled, mut s0) =
                    open_metal_pooled_sessions(mode_host, 3, false).expect("open muse pooled 3");
                let mut s1 = pooled.new_session().expect("s1");
                let mut s2 = pooled.new_session().expect("s2");
                let mut sessions = [&mut s0, &mut s1, &mut s2];
                for (s, prompt) in sessions.iter_mut().zip(&prompts) {
                    pooled.reset(s).expect("reset");
                    pooled.prefill(s, prompt).expect("prefill");
                }
                let mut g0 =
                    GenerationState::non_sampling(IncrementalDecoder::new(&tok)).with_max_tokens(3);
                let mut g1 =
                    GenerationState::non_sampling(IncrementalDecoder::new(&tok)).with_max_tokens(3);
                let mut g2 =
                    GenerationState::non_sampling(IncrementalDecoder::new(&tok)).with_max_tokens(3);
                for (step_i, expected_row) in expected_steps.iter().enumerate() {
                    let mut gens = [&mut g0, &mut g1, &mut g2];
                    let out = pooled
                        .decode_window(&mut sessions, &mut gens)
                        .expect("muse decode_window");
                    assert_eq!(out.len(), 3);
                    for (row_idx, (row, &expected_tok)) in
                        out.into_iter().zip(expected_row).enumerate()
                    {
                        let batch = row.expect("muse window row ok");
                        assert_eq!(
                            batch.tokens,
                            vec![expected_tok],
                            "muse_{fmt_label} batched={batched} step={step_i} row={row_idx}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn metal_batched_window_multitile_swa_ring_wrap_and_grow_part_parity() {
        let ctx = 3 * INITIAL_CELLS;
        let dir = tempfile::tempdir().expect("tempdir");
        let muse_model = dir.path().join("muse-swa-wrap-multitile.gguf");
        write_synthetic_muse_gguf_with_ctx(&muse_model, ctx as u32);
        let tok = test_tokenizer(32);
        // Distinct residues (3, 7, 11) past Muse's physical ring (sliding_window=8 + slack=16 = 24).
        let prompts: [Vec<u32>; 3] = [
            (0..27).map(|i| ((i * 5 + 1) % 30) as u32).collect(),
            (0..31).map(|i| ((i * 7 + 3) % 30) as u32).collect(),
            (0..35).map(|i| ((i * 3 + 2) % 30) as u32).collect(),
        ];
        let tokens = [
            *prompts[0].last().expect("p0 last"),
            *prompts[1].last().expect("p1 last"),
            *prompts[2].last().expect("p2 last"),
        ];

        for (fmt_label, fmt) in [("f16", KvFormat::F16), ("int8_g32", KV_INT8_G32)] {
            let (solo_logits, expected_steps) = collect_solo_three(
                || {
                    MetalStepRunner::open_gguf_muse_with_kv_format(&muse_model, ctx, 4, fmt)
                        .expect("open muse wrap solo")
                },
                &prompts,
                3,
            );
            let mut muse_untiled: Option<Vec<Vec<f32>>> = None;
            for cap in [3usize, 2, 1] {
                let mut host = wrap_runner(
                    MetalStepRunner::open_gguf_muse_with_kv_format(&muse_model, ctx, 4, fmt)
                        .expect("open muse wrap tile"),
                    ctx,
                )
                .with_batched_window(true);
                let [p0, mut p1, mut p2] = prefill_three_parts(&mut host, &prompts);
                let swa_cache = p0
                    .state
                    .cache_for::<super::super::rows::Metal>(0)
                    .expect("muse swa cache");
                assert_eq!(swa_cache.window, Some(8));
                assert!(
                    swa_cache.ring > 0 && prompts.iter().all(|p| p.len() > swa_cache.ring),
                    "muse prompts must wrap physical ring {}",
                    swa_cache.ring
                );
                host.grow_part(&mut p1, INITIAL_CELLS + 128)
                    .expect("grow p1");
                host.grow_part(&mut p2, INITIAL_CELLS + 256)
                    .expect("grow p2");
                assert_eq!(
                    [
                        MetalPartHost::part_cells(&p0),
                        MetalPartHost::part_cells(&p1),
                        MetalPartHost::part_cells(&p2),
                    ],
                    [INITIAL_CELLS, INITIAL_CELLS + 128, INITIAL_CELLS + 256]
                );
                let fed_before = [p0.fed, p1.fed, p2.fed];
                let states = [&p0.state, &p1.state, &p2.state];
                let got = host
                    .serial
                    .step_mut()
                    .runner_mut()
                    .step_window_logits_with_tile_cap(&states, &fed_before, &tokens, None, cap)
                    .expect("muse wrap tiled step_window_logits");
                for (row_idx, row) in got.iter().enumerate() {
                    for &logit in row {
                        assert!(
                            logit.abs() <= 1.0 + 1e-4,
                            "muse_wrap_{fmt_label}_tile{cap} row={row_idx} softcap missed: {logit}"
                        );
                    }
                }
                assert_logits_close(
                    &format!("muse_wrap_{fmt_label}_tile{cap}_vs_solo"),
                    &got,
                    &solo_logits,
                    1e-3,
                );
                if let Some(ref base) = muse_untiled {
                    assert_logits_close(
                        &format!("muse_wrap_{fmt_label}_tile{cap}_vs_tile3"),
                        &got,
                        base,
                        1e-5,
                    );
                } else {
                    muse_untiled = Some(got);
                }
                host.sync_for_reclaim().expect("muse swa wrap sync");
            }

            for batched in [false, true] {
                let mode_host = wrap_runner(
                    MetalStepRunner::open_gguf_muse_with_kv_format(&muse_model, ctx, 4, fmt)
                        .expect("open muse wrap pooled"),
                    ctx,
                )
                .with_batched_window(batched);
                assert_eq!(mode_host.batched(), batched);
                let (mut pooled, mut s0) =
                    open_metal_pooled_sessions(mode_host, 3, false).expect("open muse wrap 3");
                let mut s1 = pooled.new_session().expect("s1");
                let mut s2 = pooled.new_session().expect("s2");
                let mut sessions = [&mut s0, &mut s1, &mut s2];
                for (s, prompt) in sessions.iter_mut().zip(&prompts) {
                    pooled.reset(s).expect("reset");
                    pooled.prefill(s, prompt).expect("prefill");
                }
                let mut g0 =
                    GenerationState::non_sampling(IncrementalDecoder::new(&tok)).with_max_tokens(3);
                let mut g1 =
                    GenerationState::non_sampling(IncrementalDecoder::new(&tok)).with_max_tokens(3);
                let mut g2 =
                    GenerationState::non_sampling(IncrementalDecoder::new(&tok)).with_max_tokens(3);
                for (step_i, expected_row) in expected_steps.iter().enumerate() {
                    let mut gens = [&mut g0, &mut g1, &mut g2];
                    let out = pooled
                        .decode_window(&mut sessions, &mut gens)
                        .expect("muse wrap decode_window");
                    assert_eq!(out.len(), 3);
                    for (row_idx, (row, &expected_tok)) in
                        out.into_iter().zip(expected_row).enumerate()
                    {
                        let batch = row.expect("muse wrap window row ok");
                        assert_eq!(
                            batch.tokens,
                            vec![expected_tok],
                            "muse_wrap_{fmt_label} batched={batched} step={step_i} row={row_idx}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn metal_batched_window_multitile_deltanet_routed_moe_parity() {
        let ctx = 3 * INITIAL_CELLS;
        let dir = tempfile::tempdir().expect("tempdir");
        let model = dir.path().join("qwen35moe-multitile.gguf");
        write_synthetic_qwen35moe_gguf_with_ctx(&model, ctx as u32);
        let tok = test_tokenizer(64);
        let prompts: [Vec<u32>; 3] = [
            (0..10).map(|i| ((i * 5 + 3) % 60) as u32).collect(),
            (0..14).map(|i| ((i * 7 + 1) % 60) as u32).collect(),
            (0..18).map(|i| ((i * 3 + 5) % 60) as u32).collect(),
        ];
        let tokens = [
            *prompts[0].last().expect("p0 last"),
            *prompts[1].last().expect("p1 last"),
            *prompts[2].last().expect("p2 last"),
        ];

        for (fmt_label, fmt) in [("f16", KvFormat::F16), ("int8_g32", KV_INT8_G32)] {
            let (solo_logits, expected_steps) = collect_solo_three(
                || {
                    MetalStepRunner::open_gguf_qwen_with_kv_format(&model, ctx, 16, fmt)
                        .expect("open qwen35moe solo")
                },
                &prompts,
                3,
            );
            let mut untiled: Option<Vec<Vec<f32>>> = None;
            for cap in [3usize, 2, 1] {
                let mut host = make_qwen_host(&model, ctx, 16, fmt).with_batched_window(true);
                let [p0, mut p1, mut p2] = prefill_three_parts(&mut host, &prompts);
                host.grow_part(&mut p1, INITIAL_CELLS + 128)
                    .expect("grow p1");
                host.grow_part(&mut p2, INITIAL_CELLS + 256)
                    .expect("grow p2");
                assert_eq!(
                    [
                        MetalPartHost::part_cells(&p0),
                        MetalPartHost::part_cells(&p1),
                        MetalPartHost::part_cells(&p2),
                    ],
                    [INITIAL_CELLS, INITIAL_CELLS + 128, INITIAL_CELLS + 256]
                );
                let fed_before = [p0.fed, p1.fed, p2.fed];
                let states = [&p0.state, &p1.state, &p2.state];
                let got = host
                    .serial
                    .step_mut()
                    .runner_mut()
                    .step_window_logits_with_tile_cap(&states, &fed_before, &tokens, None, cap)
                    .expect("qwen35moe tiled step_window_logits");
                assert_logits_close(
                    &format!("qwen35moe_tile_{fmt_label}_cap{cap}_vs_solo"),
                    &got,
                    &solo_logits,
                    1e-2,
                );
                if let Some(ref base) = untiled {
                    assert_logits_close(
                        &format!("qwen35moe_tile_{fmt_label}_cap{cap}_vs_cap3"),
                        &got,
                        base,
                        1e-5,
                    );
                } else {
                    untiled = Some(got);
                }
                host.sync_for_reclaim().expect("qwen35moe sync");
            }

            for batched in [false, true] {
                let mode_host = make_qwen_host(&model, ctx, 16, fmt).with_batched_window(batched);
                assert_eq!(mode_host.batched(), batched);
                let (mut pooled, mut s0) =
                    open_metal_pooled_sessions(mode_host, 3, false).expect("open qwen35moe 3");
                let mut s1 = pooled.new_session().expect("s1");
                let mut s2 = pooled.new_session().expect("s2");
                let mut sessions = [&mut s0, &mut s1, &mut s2];
                for (s, prompt) in sessions.iter_mut().zip(&prompts) {
                    pooled.reset(s).expect("reset");
                    pooled.prefill(s, prompt).expect("prefill");
                }
                let mut g0 =
                    GenerationState::non_sampling(IncrementalDecoder::new(&tok)).with_max_tokens(3);
                let mut g1 =
                    GenerationState::non_sampling(IncrementalDecoder::new(&tok)).with_max_tokens(3);
                let mut g2 =
                    GenerationState::non_sampling(IncrementalDecoder::new(&tok)).with_max_tokens(3);
                for (step_i, expected_row) in expected_steps.iter().enumerate() {
                    let mut gens = [&mut g0, &mut g1, &mut g2];
                    let out = pooled
                        .decode_window(&mut sessions, &mut gens)
                        .expect("qwen35moe decode_window");
                    assert_eq!(out.len(), 3);
                    for (row_idx, (row, &expected_tok)) in
                        out.into_iter().zip(expected_row).enumerate()
                    {
                        let batch = row.expect("qwen35moe window row ok");
                        assert_eq!(
                            batch.tokens,
                            vec![expected_tok],
                            "qwen35moe_tile_{fmt_label} batched={batched} step={step_i} row={row_idx}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn metal_batched_window_multitile_mellum_swa_and_grow_part_parity() {
        let ctx = 3 * INITIAL_CELLS;
        let dir = tempfile::tempdir().expect("tempdir");
        let model = dir.path().join("mellum-multitile.gguf");
        write_synthetic_mellum_gguf_with_arch_and_ctx(&model, Some("mellum"), ctx as u32);
        let tok = test_tokenizer(64);
        // `open_gguf_mellum_with_kv_format` uses linear masked SWA (`window=3`, `ring=0`).
        let prompts: [Vec<u32>; 3] = [
            (0..6).map(|i| ((i * 5 + 2) % 60) as u32).collect(),
            (0..10).map(|i| ((i * 7 + 4) % 60) as u32).collect(),
            (0..14).map(|i| ((i * 3 + 7) % 60) as u32).collect(),
        ];
        let tokens = [
            *prompts[0].last().expect("p0 last"),
            *prompts[1].last().expect("p1 last"),
            *prompts[2].last().expect("p2 last"),
        ];

        for (fmt_label, fmt) in [("f16", KvFormat::F16), ("int8_g32", KV_INT8_G32)] {
            let (solo_logits, expected_steps) = collect_solo_three(
                || {
                    MetalStepRunner::open_gguf_mellum_with_kv_format(&model, ctx, 16, fmt)
                        .expect("open mellum solo")
                },
                &prompts,
                3,
            );
            let mut untiled: Option<Vec<Vec<f32>>> = None;
            for cap in [3usize, 2, 1] {
                let mut host = make_mellum_host(&model, ctx, 16, fmt).with_batched_window(true);
                let [p0, mut p1, mut p2] = prefill_three_parts(&mut host, &prompts);
                let swa_cache = p0
                    .state
                    .cache_for::<super::super::rows::Metal>(0)
                    .expect("mellum swa cache");
                assert_eq!(swa_cache.ring, 0);
                assert_eq!(
                    crate::family::step::recipe::Model::attend_window(host.runner(), 0),
                    Some(3)
                );
                host.grow_part(&mut p1, INITIAL_CELLS + 128)
                    .expect("grow p1");
                host.grow_part(&mut p2, INITIAL_CELLS + 256)
                    .expect("grow p2");
                assert_eq!(
                    [
                        MetalPartHost::part_cells(&p0),
                        MetalPartHost::part_cells(&p1),
                        MetalPartHost::part_cells(&p2),
                    ],
                    [INITIAL_CELLS, INITIAL_CELLS + 128, INITIAL_CELLS + 256]
                );
                let fed_before = [p0.fed, p1.fed, p2.fed];
                let states = [&p0.state, &p1.state, &p2.state];
                let got = host
                    .serial
                    .step_mut()
                    .runner_mut()
                    .step_window_logits_with_tile_cap(&states, &fed_before, &tokens, None, cap)
                    .expect("mellum tiled step_window_logits");
                assert_logits_close(
                    &format!("mellum_tile_{fmt_label}_cap{cap}_vs_solo"),
                    &got,
                    &solo_logits,
                    1e-2,
                );
                if let Some(ref base) = untiled {
                    assert_logits_close(
                        &format!("mellum_tile_{fmt_label}_cap{cap}_vs_cap3"),
                        &got,
                        base,
                        1e-5,
                    );
                } else {
                    untiled = Some(got);
                }
                host.sync_for_reclaim().expect("mellum sync");
            }

            for batched in [false, true] {
                let mode_host = make_mellum_host(&model, ctx, 16, fmt).with_batched_window(batched);
                assert_eq!(mode_host.batched(), batched);
                let (mut pooled, mut s0) =
                    open_metal_pooled_sessions(mode_host, 3, false).expect("open mellum 3");
                let mut s1 = pooled.new_session().expect("s1");
                let mut s2 = pooled.new_session().expect("s2");
                let mut sessions = [&mut s0, &mut s1, &mut s2];
                for (s, prompt) in sessions.iter_mut().zip(&prompts) {
                    pooled.reset(s).expect("reset");
                    pooled.prefill(s, prompt).expect("prefill");
                }
                let mut g0 =
                    GenerationState::non_sampling(IncrementalDecoder::new(&tok)).with_max_tokens(3);
                let mut g1 =
                    GenerationState::non_sampling(IncrementalDecoder::new(&tok)).with_max_tokens(3);
                let mut g2 =
                    GenerationState::non_sampling(IncrementalDecoder::new(&tok)).with_max_tokens(3);
                for (step_i, expected_row) in expected_steps.iter().enumerate() {
                    let mut gens = [&mut g0, &mut g1, &mut g2];
                    let out = pooled
                        .decode_window(&mut sessions, &mut gens)
                        .expect("mellum decode_window");
                    assert_eq!(out.len(), 3);
                    for (row_idx, (row, &expected_tok)) in
                        out.into_iter().zip(expected_row).enumerate()
                    {
                        let batch = row.expect("mellum window row ok");
                        assert_eq!(
                            batch.tokens,
                            vec![expected_tok],
                            "mellum_tile_{fmt_label} batched={batched} step={step_i} row={row_idx}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn serial_part_host_forwards_constraints_and_isolates_swapped_parts() {
        struct FakePart {
            tag: u32,
            fed: usize,
        }

        struct FakeStepper {
            active_tag: u32,
            next_tag: u32,
            fed: usize,
        }

        impl TokenStepper for FakeStepper {
            const OPERATION: &'static str = "fake serial part step";

            fn enforces_output_constraints(&self) -> bool {
                false
            }

            fn residency_degradation(&self) -> Option<String> {
                Some("fake_degraded".to_owned())
            }

            fn feed(&mut self, _token: u32) -> Result<()> {
                self.fed += 1;
                Ok(())
            }

            fn logits(&mut self, _token: u32) -> Result<Vec<f32>> {
                self.fed += 1;
                let mut out = vec![0.0f32; 8];
                out[(self.active_tag as usize) % 8] = 1.0;
                Ok(out)
            }

            fn fed(&self) -> usize {
                self.fed
            }

            fn reset(&mut self) -> Result<()> {
                self.fed = 0;
                Ok(())
            }
        }

        impl SerialPartStepper for FakeStepper {
            type Part = FakePart;
            const LABEL: &'static str = "fake_serial_part";

            fn context_cells(&self) -> usize {
                4096
            }

            fn new_part(&mut self, _cells: usize) -> Result<Self::Part> {
                let tag = self.next_tag;
                self.next_tag += 1;
                Ok(FakePart { tag, fed: 0 })
            }

            fn swap_part(&mut self, part: &mut Self::Part) {
                std::mem::swap(&mut self.active_tag, &mut part.tag);
                std::mem::swap(&mut self.fed, &mut part.fed);
            }

            fn grow_part(&mut self, _part: &mut Self::Part, cells: usize) -> Result<()> {
                if cells <= 4096 {
                    Ok(())
                } else {
                    Err(EngError::BadRequest("overflow".to_owned()))
                }
            }

            fn part_cells(_part: &Self::Part) -> usize {
                4096
            }

            fn part_fed(part: &Self::Part) -> usize {
                part.fed
            }

            fn part_bytes_at(&self, _cells: usize) -> u64 {
                1024
            }

            fn live_device_bytes(&self) -> u64 {
                0
            }

            fn vocab_rows(&self) -> usize {
                8
            }
        }

        let ledger = ResourceLedger::from_current_mac(Some(1 << 30), 0, None, false, 0, 0)
            .expect("mac ledger");
        let serial = SerialDecode::new(
            FakeStepper {
                active_tag: 0,
                next_tag: 1,
                fed: 0,
            },
            vec![0],
            8,
            4096,
        )
        .with_resource_ledger(Arc::clone(&ledger));
        let host = SerialPartHost::new(serial, vec![0], 8, 1 << 30, ledger);

        assert!(!ExecutorOps::enforces_output_constraints(&host));
        assert!(!host.batched());
        assert!(!host.draws_on_device());
        assert_eq!(
            ExecutorOps::residency_degradation(&host).as_deref(),
            Some("fake_degraded")
        );
        assert!(ExecutorOps::accounting_slot(&host).is_none());

        let mut host = host.with_batched_window(true);
        assert!(!host.batched());

        let mut p1 = host.new_part(4096).expect("p1");
        let mut p2 = host.new_part(4096).expect("p2");
        assert!(
            host.step_parts_logits(&mut [&mut p1, &mut p2], &[1, 2])
                .is_err()
        );
        host.swap_part(&mut p1);
        TokenStepper::feed(&mut host, 1).expect("feed p1a");
        TokenStepper::feed(&mut host, 2).expect("feed p1b");
        host.swap_part(&mut p1);
        assert_eq!(p1.tag, 1);
        assert_eq!(p1.fed, 2);

        host.swap_part(&mut p2);
        TokenStepper::feed(&mut host, 3).expect("feed p2");
        host.swap_part(&mut p2);
        assert_eq!(p2.tag, 2);
        assert_eq!(p2.fed, 1);

        let (mut pooled, _s0) = open_serial_pooled_sessions(host, 2, true).expect("open pooled");
        assert!(!ExecutorOps::enforces_output_constraints(&pooled));
        assert_eq!(ExecutorOps::max_seqs(&pooled), 2);
        let _s1 = pooled.new_session().expect("second session");
    }

    #[test]
    fn serial_part_host_forwards_cassette_budget_turn_end_and_embed_rows() {
        use crate::family::execution_identity::NumericalTerms;
        use crate::family::kv_format::KvTransformMeta;
        use crate::family::mem::accounting_report::AccountingSlot;
        use crate::family::mem::moe_evict::MoeEvictReport;
        use crate::family::mem::moe_heat::MoeHeatReport;
        use crate::family::step::cassette::{
            CassetteApplyOutcome, CassetteRegistry, CassetteSelectOp, CassetteSelectReply,
        };
        use crate::sched::job::{LayerVisitReport, PrefillBankReport};
        use std::sync::Mutex;

        struct RecordingStepper {
            fed: usize,
            budget: Option<(usize, Option<u32>)>,
            turn_ends: Vec<bool>,
            embed_calls: usize,
            cassette_calls: usize,
            slot: AccountingSlot,
            terms: NumericalTerms,
            bank: PrefillBankReport,
            visits: LayerVisitReport,
            dormant: DormantReport,
            heat: MoeHeatReport,
            evict: MoeEvictReport,
        }

        impl TokenStepper for RecordingStepper {
            const OPERATION: &'static str = "recording serial step";

            fn accounting_slot(&self) -> Option<AccountingSlot> {
                Some(self.slot.clone())
            }

            fn numerical_terms(&self) -> Option<NumericalTerms> {
                Some(self.terms.clone())
            }

            fn residency_degradation(&self) -> Option<String> {
                Some("recording-degraded".to_owned())
            }

            fn stepper_prefill_bank_report(&self) -> Option<PrefillBankReport> {
                Some(self.bank.clone())
            }

            fn stepper_layer_visit_report(&self) -> Option<LayerVisitReport> {
                Some(self.visits)
            }

            fn dormant_report(&self) -> Option<DormantReport> {
                Some(self.dormant)
            }

            fn moe_heat_report(&self) -> Option<MoeHeatReport> {
                Some(self.heat)
            }

            fn moe_evict_report(&self) -> Option<MoeEvictReport> {
                Some(self.evict)
            }

            fn kv_transform(&self) -> KvTransformMeta {
                KvTransformMeta::FWHT_Q8_D256
            }

            fn feed(&mut self, _token: u32) -> Result<()> {
                self.fed += 1;
                Ok(())
            }

            fn set_request_budget(&mut self, prompt_tokens: usize, completion_limit: Option<u32>) {
                self.budget = Some((prompt_tokens, completion_limit));
            }

            fn supports_embed_rows(&self) -> bool {
                true
            }

            fn feed_embed_rows(&mut self, rows: &[f32], row_width: usize) -> Result<()> {
                assert_eq!(row_width, 2);
                self.embed_calls += 1;
                self.fed += rows.len() / row_width;
                Ok(())
            }

            fn logits(&mut self, _token: u32) -> Result<Vec<f32>> {
                self.fed += 1;
                Ok(vec![0.0; 8])
            }

            fn fed(&self) -> usize {
                self.fed
            }

            fn reset(&mut self) -> Result<()> {
                self.fed = 0;
                Ok(())
            }

            fn kept_bytes(&self) -> Option<u64> {
                Some(4)
            }

            fn keep(&mut self) -> Result<Kept> {
                Ok(Kept {
                    rows: self.fed,
                    parts: vec![vec![1, 2, 3, 4]],
                })
            }

            fn put_back(&mut self, kept: &Kept) -> Result<()> {
                self.fed = kept.rows;
                Ok(())
            }

            fn on_turn_end(&mut self, aborted: bool) {
                self.turn_ends.push(aborted);
            }

            fn apply_cassette_op(&mut self, _op: &CassetteSelectOp) -> CassetteApplyOutcome {
                self.cassette_calls += 1;
                CassetteApplyOutcome {
                    result: Ok(CassetteSelectReply {
                        active_id: Some("c1".to_owned()),
                        generation: self.cassette_calls as u64,
                        snapshot_bytes: 0,
                    }),
                    invalidated: true,
                    active_after: true,
                    generation_after: self.cassette_calls as u64,
                }
            }
        }

        impl SerialPartStepper for RecordingStepper {
            type Part = usize;
            const LABEL: &'static str = "recording_serial";

            fn context_cells(&self) -> usize {
                4096
            }

            fn new_part(&mut self, _cells: usize) -> Result<Self::Part> {
                Ok(0)
            }

            fn swap_part(&mut self, part: &mut Self::Part) {
                std::mem::swap(&mut self.fed, part);
            }

            fn grow_part(&mut self, _part: &mut Self::Part, _cells: usize) -> Result<()> {
                Ok(())
            }

            fn part_cells(_part: &Self::Part) -> usize {
                4096
            }

            fn part_fed(part: &Self::Part) -> usize {
                *part
            }

            fn part_bytes_at(&self, _cells: usize) -> u64 {
                1024
            }

            fn live_device_bytes(&self) -> u64 {
                0
            }

            fn vocab_rows(&self) -> usize {
                8
            }
        }

        let slot = AccountingSlot::new();
        let terms = NumericalTerms {
            weights: Some("recording-weights".to_owned()),
            ..Default::default()
        };
        let bank = PrefillBankReport {
            passes: 3,
            misses: 7,
            ..Default::default()
        };
        let visits = LayerVisitReport {
            passes: 2,
            logical_visits: 16,
            ..Default::default()
        };
        let dormant = DormantReport {
            mode: "recording",
            blocks_demoted: 4,
            ..Default::default()
        };
        let heat = MoeHeatReport {
            decode_tokens: 9,
            ..Default::default()
        };
        let evict = MoeEvictReport {
            enabled: true,
            evicted_experts: 5,
            ..Default::default()
        };
        let ledger = ResourceLedger::from_current_mac(Some(1 << 30), 0, None, false, 0, 0)
            .expect("mac ledger");
        let serial = SerialDecode::new(
            RecordingStepper {
                fed: 0,
                budget: None,
                turn_ends: Vec::new(),
                embed_calls: 0,
                cassette_calls: 0,
                slot: slot.clone(),
                terms: terms.clone(),
                bank: bank.clone(),
                visits,
                dormant,
                heat,
                evict,
            },
            vec![0],
            8,
            4096,
        )
        .with_resource_ledger(Arc::clone(&ledger))
        .with_reuse_limits(
            2,
            Some(1024),
            |_| Ok(()),
            StoreLimits {
                roots: 1,
                entries: 2,
            },
        );
        let mut host = SerialPartHost::new(serial, vec![0], 8, 1 << 30, ledger);

        TokenStepper::set_request_budget(&mut host, 12, Some(34));
        assert_eq!(host.serial.step().budget, Some((12, Some(34))));
        assert!(TokenStepper::supports_embed_rows(&host));
        TokenStepper::feed_embed_rows(&mut host, &[1.0, 2.0, 3.0, 4.0], 2)
            .expect("feed_embed_rows");
        assert_eq!(host.serial.step().embed_calls, 1);
        assert_eq!(TokenStepper::fed(&host), 2);
        TokenStepper::on_turn_end(&mut host, true);
        assert_eq!(host.serial.step().turn_ends, vec![true]);

        slot.mark_dirty();
        assert!(
            TokenStepper::accounting_slot(&host)
                .expect("token accounting_slot")
                .take_dirty()
        );
        assert!(!slot.take_dirty());
        slot.mark_dirty();
        assert!(
            ExecutorOps::accounting_slot(&host)
                .expect("exec accounting_slot")
                .take_dirty()
        );
        assert!(!slot.take_dirty());
        assert_eq!(TokenStepper::numerical_terms(&host).as_ref(), Some(&terms));
        assert_eq!(ExecutorOps::numerical_terms(&host).as_ref(), Some(&terms));
        assert_eq!(
            TokenStepper::residency_degradation(&host).as_deref(),
            Some("recording-degraded")
        );
        assert_eq!(
            ExecutorOps::residency_degradation(&host).as_deref(),
            Some("recording-degraded")
        );
        assert_eq!(
            TokenStepper::stepper_prefill_bank_report(&host).as_ref(),
            Some(&bank)
        );
        assert_eq!(
            ExecutorOps::prefill_bank_report(&host).as_ref(),
            Some(&bank)
        );
        assert_eq!(
            TokenStepper::stepper_layer_visit_report(&host),
            Some(visits)
        );
        assert_eq!(ExecutorOps::layer_visit_report(&host), Some(visits));
        assert_eq!(TokenStepper::dormant_report(&host), Some(dormant));
        assert_eq!(ExecutorOps::dormant_report(&host), Some(dormant));
        assert_eq!(TokenStepper::moe_heat_report(&host), Some(heat));
        assert_eq!(ExecutorOps::moe_heat_report(&host), Some(heat));
        assert_eq!(TokenStepper::moe_evict_report(&host), Some(evict));
        assert_eq!(ExecutorOps::moe_evict_report(&host), Some(evict));
        assert_eq!(
            TokenStepper::kv_transform(&host),
            KvTransformMeta::FWHT_Q8_D256
        );
        assert_eq!(
            ExecutorOps::kv_transform(&host),
            KvTransformMeta::FWHT_Q8_D256
        );

        let op = CassetteSelectOp {
            registry: Arc::new(Mutex::new(CassetteRegistry::new())),
            target_id: None,
        };
        let mut st = DecodeSession::default();
        <SerialPartHost<RecordingStepper> as ExecutorOps>::reset(&mut host, &mut st)
            .expect("reset");
        assert!(
            ExecutorOps::request_prefill_piece(&host, &st).is_none(),
            "default request_prefill_piece forwarded"
        );
        assert!(
            ExecutorOps::session_capacity_bounds(&host).is_none(),
            "default session_capacity_bounds forwarded"
        );
        assert!(matches!(
            ExecutorOps::try_prefill_pair(&mut host, &mut st, &[1, 2], 1, &AtomicBool::new(false)),
            Ok(PrefillPairOutcome::Declined)
        ));
        ExecutorOps::prefill_for_decode(&mut host, &mut st, &[1, 2]).expect("prefill_for_decode");
        assert!(
            ExecutorOps::save_prefix(&mut host, &st, &[1, 2], SaveKind::Periodic)
                .expect("save prefix"),
            "expected SerialDecode reuse entry before cassette swap"
        );
        <SerialPartHost<RecordingStepper> as ExecutorOps>::reset(&mut host, &mut st)
            .expect("reset before restore");
        assert_eq!(
            ExecutorOps::restore_prefix(&mut host, &mut st, &[1, 2, 3])
                .expect("restore prefix before swap"),
            2,
            "SerialDecode reuse must hit before cassette swap"
        );
        let direct_token_op = TokenStepper::apply_cassette_op(&mut host, &op);
        assert!(direct_token_op.invalidated);
        assert_eq!(direct_token_op.generation_after, 1);
        <SerialPartHost<RecordingStepper> as ExecutorOps>::reset(&mut host, &mut st)
            .expect("reset after swap");
        assert_eq!(
            ExecutorOps::restore_prefix(&mut host, &mut st, &[1, 2, 3])
                .expect("restore prefix after TokenStepper::apply_cassette_op"),
            0,
            "TokenStepper::apply_cassette_op must clear SerialDecode reuse"
        );
        let direct_exec_op = ExecutorOps::apply_cassette(&mut host, &op);
        assert!(direct_exec_op.invalidated);
        assert_eq!(direct_exec_op.generation_after, 2);

        let (mut pooled, _s0) = open_serial_pooled_sessions(host, 2, true).expect("open pooled");
        assert_eq!(ExecutorOps::numerical_terms(&pooled).as_ref(), Some(&terms));
        assert_eq!(
            ExecutorOps::residency_degradation(&pooled).as_deref(),
            Some("recording-degraded")
        );
        assert_eq!(
            ExecutorOps::prefill_bank_report(&pooled).as_ref(),
            Some(&bank)
        );
        assert_eq!(ExecutorOps::layer_visit_report(&pooled), Some(visits));
        assert_eq!(ExecutorOps::dormant_report(&pooled), Some(dormant));
        assert_eq!(ExecutorOps::moe_heat_report(&pooled), Some(heat));
        assert_eq!(ExecutorOps::moe_evict_report(&pooled), Some(evict));
        let pooled_op = ExecutorOps::apply_cassette(&mut pooled, &op);
        assert!(pooled_op.invalidated);
        assert!(pooled_op.active_after);
        assert_eq!(pooled_op.generation_after, 3);
    }

    struct FakeBatchedPart {
        seed: u32,
        fed: usize,
    }

    struct FakeBatchedStepper {
        active_seed: u32,
        next_seed: u32,
        fed: usize,
        batched_calls: Arc<std::sync::atomic::AtomicUsize>,
    }

    impl FakeBatchedStepper {
        fn new(batched_calls: Arc<std::sync::atomic::AtomicUsize>) -> Self {
            Self {
                active_seed: 0,
                next_seed: 1,
                fed: 0,
                batched_calls,
            }
        }

        fn row_logits(seed: u32, fed: usize, token: u32) -> Vec<f32> {
            let pick = ((seed as usize + fed + token as usize) % 8) as u32;
            (0..8u32)
                .map(|i| if i == pick { 4.0 } else { 0.0 })
                .collect()
        }
    }

    impl TokenStepper for FakeBatchedStepper {
        const OPERATION: &'static str = "fake batched serial step";

        fn feed(&mut self, _token: u32) -> Result<()> {
            self.fed += 1;
            Ok(())
        }

        fn logits(&mut self, token: u32) -> Result<Vec<f32>> {
            let out = Self::row_logits(self.active_seed, self.fed, token);
            self.fed += 1;
            Ok(out)
        }

        fn fed(&self) -> usize {
            self.fed
        }

        fn reset(&mut self) -> Result<()> {
            self.fed = 0;
            Ok(())
        }
    }

    impl SerialPartStepper for FakeBatchedStepper {
        type Part = FakeBatchedPart;
        const LABEL: &'static str = "fake_batched_serial";

        fn context_cells(&self) -> usize {
            4096
        }

        fn new_part(&mut self, _cells: usize) -> Result<Self::Part> {
            let seed = self.next_seed;
            self.next_seed += 1;
            Ok(FakeBatchedPart { seed, fed: 0 })
        }

        fn swap_part(&mut self, part: &mut Self::Part) {
            std::mem::swap(&mut self.active_seed, &mut part.seed);
            std::mem::swap(&mut self.fed, &mut part.fed);
        }

        fn grow_part(&mut self, _part: &mut Self::Part, cells: usize) -> Result<()> {
            if cells <= 4096 {
                Ok(())
            } else {
                Err(EngError::BadRequest("overflow".to_owned()))
            }
        }

        fn part_cells(_part: &Self::Part) -> usize {
            4096
        }

        fn part_fed(part: &Self::Part) -> usize {
            part.fed
        }

        fn part_bytes_at(&self, _cells: usize) -> u64 {
            1024
        }

        fn live_device_bytes(&self) -> u64 {
            0
        }

        fn vocab_rows(&self) -> usize {
            8
        }

        fn batched(&self) -> bool {
            true
        }

        fn direct_window_rows(&self) -> usize {
            4
        }

        fn step_parts_logits(
            &mut self,
            parts: &mut [&mut Self::Part],
            tokens: &[u32],
        ) -> Result<Vec<Vec<f32>>> {
            self.batched_calls
                .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            let mut rows = Vec::with_capacity(parts.len());
            for (part, &token) in parts.iter_mut().zip(tokens) {
                rows.push(Self::row_logits(part.seed, part.fed, token));
                part.fed += 1;
            }
            Ok(rows)
        }
    }

    fn run_fake_batched_two_steps(enabled: bool) -> (usize, Vec<Vec<u32>>) {
        let calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let ledger = ResourceLedger::from_current_mac(Some(1 << 30), 0, None, false, 0, 0)
            .expect("mac ledger");
        let serial =
            SerialDecode::new(FakeBatchedStepper::new(Arc::clone(&calls)), vec![], 8, 4096)
                .with_resource_ledger(Arc::clone(&ledger));
        let mut host =
            SerialPartHost::new(serial, vec![], 8, 1 << 30, ledger).with_batched_window(enabled);
        assert_eq!(host.batched(), enabled);
        assert_eq!(host.direct_window_rows(), 4);
        if !enabled {
            let mut p0 = host.new_part(4096).expect("p0");
            let mut p1 = host.new_part(4096).expect("p1");
            assert!(
                host.step_parts_logits(&mut [&mut p0, &mut p1], &[1, 2])
                    .is_err()
            );
        } else {
            let mut p0 = host.new_part(4096).expect("p0");
            let mut p1 = host.new_part(4096).expect("p1");
            assert!(host.step_parts_logits(&mut [&mut p0], &[1, 2]).is_err());
            assert!(host.step_parts_logits(&mut [&mut p0], &[1]).is_err());
            p0.fed = 4096;
            assert!(
                host.step_parts_logits(&mut [&mut p0, &mut p1], &[1, 2])
                    .is_err()
            );
        }

        let tok = test_tokenizer(8);
        let (mut pooled, mut s0) = open_serial_pooled_sessions(host, 2, true).expect("open pooled");
        let mut s1 = pooled.new_session().expect("s1");
        pooled.reset(&mut s0).expect("reset s0");
        pooled.reset(&mut s1).expect("reset s1");
        pooled.prefill(&mut s0, &[1, 2, 3]).expect("prefill s0");
        pooled.prefill(&mut s1, &[5, 6]).expect("prefill s1");

        let mut g0 =
            GenerationState::non_sampling(IncrementalDecoder::new(&tok)).with_max_tokens(2);
        let mut g1 =
            GenerationState::non_sampling(IncrementalDecoder::new(&tok)).with_max_tokens(2);
        let mut emitted = vec![Vec::new(), Vec::new()];
        for _ in 0..2 {
            let mut sessions = [&mut s0, &mut s1];
            let mut gens = [&mut g0, &mut g1];
            let out = pooled
                .decode_window(&mut sessions, &mut gens)
                .expect("decode_window");
            assert_eq!(out.len(), 2);
            for (idx, row) in out.into_iter().enumerate() {
                emitted[idx].extend(row.expect("row ok").tokens);
            }
        }
        (calls.load(std::sync::atomic::Ordering::SeqCst), emitted)
    }

    #[test]
    fn metal_batched_window_matches_solo_gated_sparse() {
        use crate::family::session_park::SessionParkConfig;

        let ctx = 3 * INITIAL_CELLS;
        let dir = tempfile::tempdir().expect("tempdir");
        let model = dir.path().join("gated-sparse-window.gguf");

        let (off_runner, vocab) = open_synthetic_gated_sparse_runner(&model, ctx, 4, false, false);
        assert!(
            off_runner.supports_full_kv_snapshot(),
            "QSA sparse runner must support full-KV snapshots"
        );
        assert!(
            !off_runner.supports_session_park(),
            "QSA sparse runner must keep session park disabled"
        );
        assert!(
            off_runner
                .open_session_park_store(SessionParkConfig::default(), None, None)
                .is_err(),
            "QSA sparse runner must refuse SessionParkStore"
        );
        let mut off_host = wrap_runner(off_runner, ctx);
        assert!(!off_host.batched(), "default-off host must stay unbatched");
        let mut o0 = off_host.new_part(INITIAL_CELLS).expect("o0");
        let mut o1 = off_host.new_part(INITIAL_CELLS).expect("o1");
        let err = off_host
            .step_parts_logits(&mut [&mut o0, &mut o1], &[1, 2])
            .expect_err("default-off gated-sparse must refuse step_parts_logits");
        assert!(matches!(err, EngError::BadRequest(_)));
        assert_eq!((o0.fed, o1.fed), (0, 0));
        off_host.sync_for_reclaim().expect("off sync");
        drop((o0, o1, off_host));

        // Verify grow_part across INITIAL_CELLS carries both closed index_keys and open raw_rings.
        let grow_prompt: Vec<u32> = (0..INITIAL_CELLS + 6)
            .map(|i| ((i % (vocab - 2)) + 1) as u32)
            .collect();
        let (mut solo_grow, _) = open_synthetic_gated_sparse_runner(&model, ctx, 4, false, false);
        solo_grow
            .feed_tokens(&grow_prompt[..grow_prompt.len() - 1], 0)
            .expect("solo grow feed");
        let solo_grow_logits = solo_grow
            .decode_logits(*grow_prompt.last().unwrap(), grow_prompt.len() - 1)
            .expect("solo grow logits");
        drop(solo_grow);

        let (grow_runner, _) = open_synthetic_gated_sparse_runner(&model, ctx, 4, false, false);
        let mut grow_host = wrap_runner(grow_runner, ctx);
        let mut gp = grow_host.new_part(INITIAL_CELLS).expect("gp");
        grow_host.swap_part(&mut gp);
        grow_host
            .feed_rows(&grow_prompt[..INITIAL_CELLS - 1])
            .expect("grow initial prefill");
        grow_host.swap_part(&mut gp);
        let shrink_err = grow_host
            .grow_part(&mut gp, INITIAL_CELLS)
            .expect_err("non-increasing grow_part must fail closed");
        assert!(
            matches!(shrink_err, EngError::BadRequest(_)),
            "unexpected shrink err: {shrink_err:?}"
        );
        assert_eq!(MetalPartHost::part_cells(&gp), INITIAL_CELLS);
        grow_host
            .grow_part(&mut gp, INITIAL_CELLS + 16)
            .expect("gated-sparse grow_part");
        assert_eq!(MetalPartHost::part_cells(&gp), INITIAL_CELLS + 16);
        grow_host.swap_part(&mut gp);
        grow_host
            .feed_rows(&grow_prompt[INITIAL_CELLS - 1..grow_prompt.len() - 1])
            .expect("grow tail prefill");
        let grown_logits = grow_host
            .logits(*grow_prompt.last().unwrap())
            .expect("grown logits");
        let grow_max_abs = grown_logits
            .iter()
            .zip(&solo_grow_logits)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        eprintln!("METAL_GATED_SPARSE_GROW max_abs={grow_max_abs:.6e}");
        assert!(
            grow_max_abs <= 1e-5,
            "gated-sparse grow_part diverged: max_abs={grow_max_abs:.6e}"
        );
        assert_eq!(argmax(&grown_logits), argmax(&solo_grow_logits));
        grow_host.swap_part(&mut gp);
        grow_host.sync_for_reclaim().expect("grow sync");
        drop((gp, grow_host));

        // 3-session parity straddling ratio=4 QSA block boundaries across 4 steps.
        let tok = test_tokenizer(vocab);
        let prompts: [Vec<u32>; 3] = [
            vec![1, 4, 7],
            vec![2, 5, 8, 11, 14, 17],
            vec![3, 6, 9, 12, 15, 18, 21, 24, 27],
        ];
        let mut solo_toks = Vec::with_capacity(3);
        let mut solo_steps_logits: Vec<Vec<Vec<f32>>> = Vec::with_capacity(4);
        for _ in 0..4 {
            solo_steps_logits.push(Vec::with_capacity(3));
        }
        for prompt in &prompts {
            let (mut r, _) = open_synthetic_gated_sparse_runner(&model, ctx, 4, false, false);
            r.feed_tokens(&prompt[..prompt.len() - 1], 0)
                .expect("solo feed");
            let mut next = *prompt.last().unwrap();
            let mut emitted = Vec::with_capacity(4);
            for (step_i, step_logits) in solo_steps_logits.iter_mut().enumerate() {
                let pos = prompt.len() - 1 + step_i;
                let logits = r.decode_logits(next, pos).expect("solo decode_logits");
                step_logits.push(logits.clone());
                next = argmax(&logits);
                emitted.push(next);
            }
            solo_toks.push(emitted);
            drop(r);
        }

        let (batched_runner, _) = open_synthetic_gated_sparse_runner(&model, ctx, 4, false, false);
        let mut host = wrap_runner(batched_runner, ctx).with_batched_window(true);
        assert!(host.batched(), "gated-sparse host must report batched");
        assert!(!host.draws_on_device());
        let mut p0 = host.new_part(INITIAL_CELLS).expect("p0");
        let mut p1 = host.new_part(INITIAL_CELLS).expect("p1");
        let mut p2 = host.new_part(INITIAL_CELLS).expect("p2");
        for (p, prompt) in [
            (&mut p0, &prompts[0]),
            (&mut p1, &prompts[1]),
            (&mut p2, &prompts[2]),
        ] {
            host.swap_part(p);
            host.feed_rows(&prompt[..prompt.len() - 1])
                .expect("gated-sparse prefill");
            host.swap_part(p);
        }
        let mut next_toks = [
            *prompts[0].last().unwrap(),
            *prompts[1].last().unwrap(),
            *prompts[2].last().unwrap(),
        ];
        let mut worst_abs = 0.0f32;
        for (step_i, expected_logits) in solo_steps_logits.iter().enumerate() {
            let got = host
                .step_parts_logits(&mut [&mut p0, &mut p1, &mut p2], &next_toks)
                .expect("gated-sparse step_parts_logits");
            assert_eq!(got.len(), 3);
            for (row_idx, (g, w)) in got.iter().zip(expected_logits).enumerate() {
                let max_abs = g
                    .iter()
                    .zip(w)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                worst_abs = worst_abs.max(max_abs);
                assert!(
                    max_abs <= 1e-4,
                    "gated-sparse step={step_i} row={row_idx} max_abs={max_abs:.6e}"
                );
                let pred = argmax(g);
                assert_eq!(pred, solo_toks[row_idx][step_i]);
                next_toks[row_idx] = pred;
            }
        }
        eprintln!("METAL_GATED_SPARSE_PARITY steps=4 sessions=3 max_abs={worst_abs:.6e}");
        assert_eq!(p0.fed, prompts[0].len() + 3);
        assert_eq!(p1.fed, prompts[1].len() + 3);
        assert_eq!(p2.fed, prompts[2].len() + 3);
        host.sync_for_reclaim().expect("sync reclaim");
        drop((p0, p1, p2, host));

        let expected_steps: Vec<[u32; 3]> = (0..4)
            .map(|s| [solo_toks[0][s], solo_toks[1][s], solo_toks[2][s]])
            .collect();
        for batched in [false, true] {
            let (mode_runner, _) = open_synthetic_gated_sparse_runner(&model, ctx, 4, false, false);
            let mode_host = wrap_runner(mode_runner, ctx).with_batched_window(batched);
            assert_eq!(mode_host.batched(), batched);
            let (mut pooled, mut s0) =
                open_metal_pooled_sessions(mode_host, 3, false).expect("open pooled 3");
            let mut s1 = pooled.new_session().expect("s1");
            let mut s2 = pooled.new_session().expect("s2");
            let mut sessions = [&mut s0, &mut s1, &mut s2];
            for (s, prompt) in sessions.iter_mut().zip(&prompts) {
                pooled.reset(s).expect("reset");
                pooled.prefill(s, prompt).expect("prefill");
            }
            let mut g0 =
                GenerationState::non_sampling(IncrementalDecoder::new(&tok)).with_max_tokens(4);
            let mut g1 =
                GenerationState::non_sampling(IncrementalDecoder::new(&tok)).with_max_tokens(4);
            let mut g2 =
                GenerationState::non_sampling(IncrementalDecoder::new(&tok)).with_max_tokens(4);
            for (step_i, expected_row) in expected_steps.iter().enumerate() {
                let mut gens = [&mut g0, &mut g1, &mut g2];
                let out = pooled
                    .decode_window(&mut sessions, &mut gens)
                    .expect("decode_window");
                assert_eq!(out.len(), 3);
                for (row_idx, (row, &expected_tok)) in out.into_iter().zip(expected_row).enumerate()
                {
                    let batch = row.expect("window row ok");
                    assert_eq!(
                        batch.tokens,
                        vec![expected_tok],
                        "gated-sparse batched={batched} step={step_i} row={row_idx}"
                    );
                }
            }
        }
    }

    #[test]
    fn metal_batched_window_matches_solo_gated_sparse_ngram_ple() {
        let ctx = 3 * INITIAL_CELLS;
        let dir = tempfile::tempdir().expect("tempdir");
        let model = dir.path().join("gated-sparse-ngram-window.gguf");

        let (plain_runner, _) = open_synthetic_gated_sparse_runner(&model, ctx, 4, false, false);
        let plain_bytes = plain_runner.part_bytes_at(INITIAL_CELLS);
        drop(plain_runner);

        let (ngram_runner, vocab) = open_synthetic_gated_sparse_runner(&model, ctx, 4, false, true);
        assert!(ngram_runner.has_ngram());
        assert!(ngram_runner.supports_batched_window());
        assert!(ngram_runner.supports_full_kv_snapshot());
        assert!(!ngram_runner.supports_session_park());
        assert!(
            ngram_runner
                .open_session_park_store(
                    crate::family::session_park::SessionParkConfig::default(),
                    None,
                    None,
                )
                .is_err(),
            "QSA + n-gram PLE runner must refuse SessionParkStore"
        );
        assert!(!ngram_runner.supports_embed_rows());
        assert!(ngram_runner.export_snapshot(0).is_ok());
        assert!(ngram_runner.keep(0).is_ok());
        assert!(
            ngram_runner.part_bytes_at(INITIAL_CELLS) > plain_bytes,
            "part_bytes_at must account for per-session n-gram ring"
        );
        let mut off_host = wrap_runner(ngram_runner, ctx);
        assert!(!off_host.batched(), "default-off host must stay unbatched");
        assert!(matches!(
            off_host.serial.step_mut().runner_mut().put_back(&Kept {
                rows: 0,
                parts: Vec::new(),
            }),
            Err(EngError::BadRequest(_))
        ));
        let mut o0 = off_host.new_part(INITIAL_CELLS).expect("o0");
        let mut o1 = off_host.new_part(INITIAL_CELLS).expect("o1");
        assert!(o0.ngram.is_some() && o1.ngram.is_some());
        let err = off_host
            .step_parts_logits(&mut [&mut o0, &mut o1], &[1, 2])
            .expect_err("default-off ngram must refuse step_parts_logits");
        assert!(matches!(err, EngError::BadRequest(_)));
        assert_eq!((o0.fed, o1.fed), (0, 0));
        // Missing per-session n-gram state must fail closed before running the walk.
        let missing_err = off_host
            .serial
            .step_mut()
            .runner_mut()
            .step_window_logits(&[&o0.state, &o1.state], &[0, 0], &[1, 2], None)
            .expect_err("missing n-gram slices must fail closed");
        assert!(matches!(missing_err, EngError::BadRequest(_)));
        let one_ng = o0.ngram.as_mut().expect("o0 ngram");
        let count_err = off_host
            .serial
            .step_mut()
            .runner_mut()
            .step_window_logits(
                &[&o0.state, &o1.state],
                &[0, 0],
                &[1, 2],
                Some(&mut [one_ng]),
            )
            .expect_err("mismatched n-gram slice count must fail closed");
        assert!(matches!(count_err, EngError::BadRequest(_)));
        off_host.sync_for_reclaim().expect("off sync");
        drop((o0, o1, off_host));

        // Verify grow_part across INITIAL_CELLS preserves per-session n-gram ring and history.
        let grow_prompt: Vec<u32> = (0..INITIAL_CELLS + 6)
            .map(|i| ((i % (vocab - 2)) + 1) as u32)
            .collect();
        let (mut solo_grow, _) = open_synthetic_gated_sparse_runner(&model, ctx, 4, false, true);
        solo_grow
            .feed_tokens(&grow_prompt[..grow_prompt.len() - 1], 0)
            .expect("solo ngram grow feed");
        let solo_grow_logits = solo_grow
            .decode_logits(*grow_prompt.last().unwrap(), grow_prompt.len() - 1)
            .expect("solo ngram grow logits");
        drop(solo_grow);

        let (grow_runner, _) = open_synthetic_gated_sparse_runner(&model, ctx, 4, false, true);
        let mut grow_host = wrap_runner(grow_runner, ctx);
        let mut gp = grow_host.new_part(INITIAL_CELLS).expect("gp");
        grow_host.swap_part(&mut gp);
        grow_host
            .feed_rows(&grow_prompt[..INITIAL_CELLS - 1])
            .expect("grow ngram initial prefill");
        grow_host.swap_part(&mut gp);
        grow_host
            .grow_part(&mut gp, INITIAL_CELLS + 16)
            .expect("gated-sparse ngram grow_part");
        assert_eq!(MetalPartHost::part_cells(&gp), INITIAL_CELLS + 16);
        grow_host.swap_part(&mut gp);
        grow_host
            .feed_rows(&grow_prompt[INITIAL_CELLS - 1..grow_prompt.len() - 1])
            .expect("grow ngram tail prefill");
        let grown_logits = grow_host
            .logits(*grow_prompt.last().unwrap())
            .expect("grown ngram logits");
        let grow_max_abs = grown_logits
            .iter()
            .zip(&solo_grow_logits)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        eprintln!("METAL_GATED_SPARSE_NGRAM_GROW max_abs={grow_max_abs:.6e}");
        assert!(
            grow_max_abs <= 1e-5,
            "gated-sparse ngram grow_part diverged: max_abs={grow_max_abs:.6e}"
        );
        assert_eq!(argmax(&grown_logits), argmax(&solo_grow_logits));
        grow_host.swap_part(&mut gp);
        grow_host.sync_for_reclaim().expect("grow sync");
        drop((gp, grow_host));

        // 3-session parity with distinct token histories and conv rings across 4 steps.
        let tok = test_tokenizer(vocab);
        let prompts: [Vec<u32>; 3] = [
            vec![1, 4, 7],
            vec![2, 5, 8, 11, 14, 17],
            vec![3, 6, 9, 12, 15, 18, 21, 24, 27],
        ];
        let mut solo_toks = Vec::with_capacity(3);
        let mut solo_steps_logits: Vec<Vec<Vec<f32>>> = Vec::with_capacity(4);
        for _ in 0..4 {
            solo_steps_logits.push(Vec::with_capacity(3));
        }
        for prompt in &prompts {
            let (mut r, _) = open_synthetic_gated_sparse_runner(&model, ctx, 4, false, true);
            r.feed_tokens(&prompt[..prompt.len() - 1], 0)
                .expect("solo ngram feed");
            let mut next = *prompt.last().unwrap();
            let mut emitted = Vec::with_capacity(4);
            for (step_i, step_logits) in solo_steps_logits.iter_mut().enumerate() {
                let pos = prompt.len() - 1 + step_i;
                let logits = r.decode_logits(next, pos).expect("solo ngram logits");
                step_logits.push(logits.clone());
                next = argmax(&logits);
                emitted.push(next);
            }
            solo_toks.push(emitted);
            drop(r);
        }

        let (batched_runner, _) = open_synthetic_gated_sparse_runner(&model, ctx, 4, false, true);
        let mut host = wrap_runner(batched_runner, ctx).with_batched_window(true);
        assert!(
            host.batched(),
            "ngram gated-sparse host must report batched"
        );
        let mut p0 = host.new_part(INITIAL_CELLS).expect("p0");
        let mut p1 = host.new_part(INITIAL_CELLS).expect("p1");
        let mut p2 = host.new_part(INITIAL_CELLS).expect("p2");
        for (p, prompt) in [
            (&mut p0, &prompts[0]),
            (&mut p1, &prompts[1]),
            (&mut p2, &prompts[2]),
        ] {
            host.swap_part(p);
            host.feed_rows(&prompt[..prompt.len() - 1])
                .expect("ngram prefill");
            host.swap_part(p);
        }
        let mut next_toks = [
            *prompts[0].last().unwrap(),
            *prompts[1].last().unwrap(),
            *prompts[2].last().unwrap(),
        ];
        let mut worst_abs = 0.0f32;
        for (step_i, expected_logits) in solo_steps_logits.iter().enumerate() {
            let got = host
                .step_parts_logits(&mut [&mut p0, &mut p1, &mut p2], &next_toks)
                .expect("ngram step_parts_logits");
            assert_eq!(got.len(), 3);
            for (row_idx, (g, w)) in got.iter().zip(expected_logits).enumerate() {
                let max_abs = g
                    .iter()
                    .zip(w)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                worst_abs = worst_abs.max(max_abs);
                assert!(
                    max_abs <= 1e-4,
                    "gated-sparse ngram step={step_i} row={row_idx} max_abs={max_abs:.6e}"
                );
                let pred = argmax(g);
                assert_eq!(pred, solo_toks[row_idx][step_i]);
                next_toks[row_idx] = pred;
            }
        }
        eprintln!("METAL_GATED_SPARSE_NGRAM_PARITY steps=4 sessions=3 max_abs={worst_abs:.6e}");
        assert_eq!(p0.fed, prompts[0].len() + 3);
        assert_eq!(p1.fed, prompts[1].len() + 3);
        assert_eq!(p2.fed, prompts[2].len() + 3);
        host.sync_for_reclaim().expect("sync reclaim");
        drop((p0, p1, p2, host));

        let expected_steps: Vec<[u32; 3]> = (0..4)
            .map(|s| [solo_toks[0][s], solo_toks[1][s], solo_toks[2][s]])
            .collect();
        for batched in [false, true] {
            let (mode_runner, _) = open_synthetic_gated_sparse_runner(&model, ctx, 4, false, true);
            let mode_host = wrap_runner(mode_runner, ctx).with_batched_window(batched);
            assert_eq!(mode_host.batched(), batched);
            let (mut pooled, mut s0) =
                open_metal_pooled_sessions(mode_host, 3, false).expect("open ngram pooled 3");
            let mut s1 = pooled.new_session().expect("s1");
            let mut s2 = pooled.new_session().expect("s2");
            let mut sessions = [&mut s0, &mut s1, &mut s2];
            for (s, prompt) in sessions.iter_mut().zip(&prompts) {
                pooled.reset(s).expect("reset");
                pooled.prefill(s, prompt).expect("prefill");
            }
            let mut g0 =
                GenerationState::non_sampling(IncrementalDecoder::new(&tok)).with_max_tokens(4);
            let mut g1 =
                GenerationState::non_sampling(IncrementalDecoder::new(&tok)).with_max_tokens(4);
            let mut g2 =
                GenerationState::non_sampling(IncrementalDecoder::new(&tok)).with_max_tokens(4);
            for (step_i, expected_row) in expected_steps.iter().enumerate() {
                let mut gens = [&mut g0, &mut g1, &mut g2];
                let out = pooled
                    .decode_window(&mut sessions, &mut gens)
                    .expect("ngram decode_window");
                assert_eq!(out.len(), 3);
                for (row_idx, (row, &expected_tok)) in out.into_iter().zip(expected_row).enumerate()
                {
                    let batch = row.expect("window row ok");
                    assert_eq!(
                        batch.tokens,
                        vec![expected_tok],
                        "gated-sparse ngram batched={batched} step={step_i} row={row_idx}"
                    );
                }
            }
        }
    }

    #[test]
    fn serial_part_host_batched_window_stays_default_off_and_falls_back_to_serial() {
        let (calls, emitted) = run_fake_batched_two_steps(false);
        assert_eq!(calls, 0);
        assert_eq!(emitted[0].len(), 2);
        assert_eq!(emitted[1].len(), 2);
    }

    #[test]
    fn serial_part_host_batched_window_routes_decode_window_and_matches_solo() {
        let (_, serial_emitted) = run_fake_batched_two_steps(false);
        let (calls, batched_emitted) = run_fake_batched_two_steps(true);
        assert_eq!(calls, 2);
        assert_eq!(batched_emitted, serial_emitted);
    }

    fn verify_gated_multitile_bf16_arm(
        model: &std::path::Path,
        ctx: usize,
        prompts: &[Vec<u32>; 3],
        ngram_layer: Option<usize>,
    ) {
        let has_ngram = ngram_layer.is_some();
        let (solo_logits, _) = collect_solo_three(
            || {
                open_synthetic_gated_sparse_runner_with_ngram_layer(
                    model,
                    ctx,
                    4,
                    true,
                    ngram_layer,
                )
                .0
            },
            prompts,
            1,
        );
        let tokens = [
            *prompts[0].last().expect("p0 last"),
            *prompts[1].last().expect("p1 last"),
            *prompts[2].last().expect("p2 last"),
        ];
        let mut baseline: Option<Vec<Vec<f32>>> = None;
        for cap in [3usize, 2, 1] {
            let (runner, _) = open_synthetic_gated_sparse_runner_with_ngram_layer(
                model,
                ctx,
                4,
                true,
                ngram_layer,
            );
            let mut host = wrap_runner(runner, ctx).with_batched_window(true);
            let mut parts = prefill_three_parts(&mut host, prompts);
            let fed_before = [parts[0].fed, parts[1].fed, parts[2].fed];
            let (p0, rest) = parts.split_first_mut().expect("p0");
            let (p1, rest) = rest.split_first_mut().expect("p1");
            let p2 = &mut rest[0];
            let states = [&p0.state, &p1.state, &p2.state];
            if cap == 3 {
                let mut zero_ngs = has_ngram.then(|| {
                    vec![
                        p0.ngram.as_mut().expect("p0 ng"),
                        p1.ngram.as_mut().expect("p1 ng"),
                        p2.ngram.as_mut().expect("p2 ng"),
                    ]
                });
                let err = host
                    .serial
                    .step_mut()
                    .runner_mut()
                    .step_window_logits_with_tile_cap(
                        &states,
                        &fed_before,
                        &tokens,
                        zero_ngs.as_deref_mut(),
                        0,
                    )
                    .expect_err("tile_cap=0 must fail closed");
                assert!(matches!(err, EngError::BadRequest(_)));
                assert_eq!([p0.fed, p1.fed, p2.fed], fed_before);
            }
            let mut ngs = has_ngram.then(|| {
                vec![
                    p0.ngram.as_mut().expect("p0 ng"),
                    p1.ngram.as_mut().expect("p1 ng"),
                    p2.ngram.as_mut().expect("p2 ng"),
                ]
            });
            let got = host
                .serial
                .step_mut()
                .runner_mut()
                .step_window_logits_with_tile_cap(
                    &states,
                    &fed_before,
                    &tokens,
                    ngs.as_deref_mut(),
                    cap,
                )
                .expect("bf16 multitile step_window_logits");
            let worst = got
                .iter()
                .zip(&solo_logits)
                .flat_map(|(g, w)| g.iter().zip(w).map(|(a, b)| (a - b).abs()))
                .fold(0.0f32, f32::max);
            eprintln!("METAL_GATED_MULTITILE_BF16 ngram={has_ngram} cap={cap} max_abs={worst:.6e}");
            assert_logits_close(
                &format!("bf16_ngram_{has_ngram}_cap{cap}_vs_solo"),
                &got,
                &solo_logits,
                1e-4,
            );
            if let Some(ref base) = baseline {
                assert_logits_close(
                    &format!("bf16_ngram_{has_ngram}_cap{cap}_vs_cap3"),
                    &got,
                    base,
                    1e-5,
                );
            } else {
                baseline = Some(got);
            }
            host.sync_for_reclaim().expect("sync reclaim");
        }
    }

    fn verify_gated_ngram_boundary_layer(
        model: &std::path::Path,
        ctx: usize,
        prompts: &[Vec<u32>; 3],
        tok: &Tokenizer,
        layer: usize,
    ) {
        let mut solo_by_step: [Vec<Vec<f32>>; 3] = [Vec::new(), Vec::new(), Vec::new()];
        let mut expected_steps = [[0u32; 3]; 3];
        for (slot, prompt) in prompts.iter().enumerate() {
            let (mut r, _) = open_synthetic_gated_sparse_runner_with_ngram_layer(
                model,
                ctx,
                4,
                false,
                Some(layer),
            );
            r.feed_tokens(&prompt[..prompt.len() - 1], 0)
                .expect("solo feed");
            let mut t = *prompt.last().expect("prompt last");
            for (step_i, (step_logits, exp_row)) in
                solo_by_step.iter_mut().zip(&mut expected_steps).enumerate()
            {
                let logits = r
                    .decode_logits(t, prompt.len() - 1 + step_i)
                    .expect("solo logits");
                t = argmax(&logits);
                exp_row[slot] = t;
                step_logits.push(logits);
            }
        }
        let (runner, _) =
            open_synthetic_gated_sparse_runner_with_ngram_layer(model, ctx, 4, false, Some(layer));
        let mut host = wrap_runner(runner, ctx).with_batched_window(true);
        let [mut p0, mut p1, mut p2] = prefill_three_parts(&mut host, prompts);
        let mut next_toks = [
            *prompts[0].last().expect("p0 last"),
            *prompts[1].last().expect("p1 last"),
            *prompts[2].last().expect("p2 last"),
        ];
        let mut worst = 0.0f32;
        for (step_i, (solo_rows, expected_row)) in
            solo_by_step.iter().zip(&expected_steps).enumerate()
        {
            let fed_before = [p0.fed, p1.fed, p2.fed];
            let states = [&p0.state, &p1.state, &p2.state];
            let mut ngs = [
                p0.ngram.as_mut().expect("p0 ng"),
                p1.ngram.as_mut().expect("p1 ng"),
                p2.ngram.as_mut().expect("p2 ng"),
            ];
            let got = host
                .serial
                .step_mut()
                .runner_mut()
                .step_window_logits_with_tile_cap(
                    &states,
                    &fed_before,
                    &next_toks,
                    Some(&mut ngs),
                    1,
                )
                .expect("boundary layer tile_cap=1");
            assert_logits_close(
                &format!("gated_ngram_layer{layer}_step{step_i}"),
                &got,
                solo_rows,
                1e-4,
            );
            for (row_idx, (g, w)) in got.iter().zip(solo_rows).enumerate() {
                let max_abs = g
                    .iter()
                    .zip(w)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                worst = worst.max(max_abs);
                assert_eq!(argmax(g), expected_row[row_idx]);
                next_toks[row_idx] = expected_row[row_idx];
            }
            p0.fed += 1;
            p1.fed += 1;
            p2.fed += 1;
        }
        eprintln!("METAL_GATED_NGRAM_LAYER layer={layer} max_abs={worst:.6e}");
        host.sync_for_reclaim().expect("sync reclaim");
        drop((p0, p1, p2, host));

        let (mode_runner, _) =
            open_synthetic_gated_sparse_runner_with_ngram_layer(model, ctx, 4, false, Some(layer));
        let mode_host = wrap_runner(mode_runner, ctx).with_batched_window(true);
        let (mut pooled, mut s0) =
            open_metal_pooled_sessions(mode_host, 3, false).expect("open pooled");
        let mut s1 = pooled.new_session().expect("s1");
        let mut s2 = pooled.new_session().expect("s2");
        let mut sessions = [&mut s0, &mut s1, &mut s2];
        for (s, prompt) in sessions.iter_mut().zip(prompts) {
            pooled.reset(s).expect("reset");
            pooled.prefill(s, prompt).expect("prefill");
        }
        let mut g0 = GenerationState::non_sampling(IncrementalDecoder::new(tok)).with_max_tokens(3);
        let mut g1 = GenerationState::non_sampling(IncrementalDecoder::new(tok)).with_max_tokens(3);
        let mut g2 = GenerationState::non_sampling(IncrementalDecoder::new(tok)).with_max_tokens(3);
        for (step_i, expected_row) in expected_steps.iter().enumerate() {
            let mut gens = [&mut g0, &mut g1, &mut g2];
            let out = pooled
                .decode_window(&mut sessions, &mut gens)
                .expect("decode_window");
            for (row_idx, (row, &want)) in out.into_iter().zip(expected_row).enumerate() {
                assert_eq!(
                    row.expect("row ok").tokens,
                    vec![want],
                    "layer={layer} step={step_i} row={row_idx}"
                );
            }
        }
    }

    #[test]
    fn metal_batched_window_multitile_gated_sparse_bf16_and_ngram_layers() {
        let ctx = 3 * INITIAL_CELLS;
        let dir = tempfile::tempdir().expect("tempdir");
        let model = dir.path().join("gated-sparse-multitile.gguf");
        let prompts: [Vec<u32>; 3] = [
            vec![1, 4, 7],
            vec![2, 5, 8, 11, 14, 17],
            vec![3, 6, 9, 12, 15, 18, 21, 24, 27],
        ];
        // Part A: offset > 0 multi-tile Gated::read_at with HyperDtype::Bf16 (non-ngram and ngram).
        verify_gated_multitile_bf16_arm(&model, ctx, &prompts, None);
        verify_gated_multitile_bf16_arm(&model, ctx, &prompts, Some(1));

        // Part B: boundary n-gram PLE hooks (layer == 0 post-begin, layer == layers.len() post-walk).
        let (_, vocab) =
            open_synthetic_gated_sparse_runner_with_ngram_layer(&model, ctx, 4, false, Some(0));
        let tok = test_tokenizer(vocab);
        verify_gated_ngram_boundary_layer(&model, ctx, &prompts, &tok, 0);
        verify_gated_ngram_boundary_layer(&model, ctx, &prompts, &tok, 2);

        // Part C: negative fail-closed guards (unexpected n-gram, swap mismatch, prefix_store_active).
        let (ng_runner, _) =
            open_synthetic_gated_sparse_runner_with_ngram_layer(&model, ctx, 4, false, Some(1));
        let mut ng_host = wrap_runner(ng_runner, ctx).with_batched_window(true);
        let mut ng_part = ng_host.new_part(INITIAL_CELLS).expect("ng part");
        let ng_shape = ng_host.runner().snapshot_shape().clone();
        let ng_reuse = HostSnapshotReuse::new(
            StoreLimits {
                roots: 4,
                entries: 8,
            },
            None,
            ng_shape,
            ctx,
        );
        ng_host = ng_host.with_snapshot_reuse(ng_reuse);
        assert!(
            ng_host.prefix_store_active(),
            "prefix_store_active must be true when supports_full_kv_snapshot() holds"
        );
        ng_host
            .serial
            .step_mut()
            .runner_mut()
            .set_derived_ring_rows_for_test(Some(16));
        assert!(!ng_host.runner().supports_full_kv_snapshot());
        assert!(
            !ng_host.prefix_store_active(),
            "prefix_store_active must stay false when supports_full_kv_snapshot() is false"
        );
        ng_host
            .serial
            .step_mut()
            .runner_mut()
            .set_derived_ring_rows_for_test(None);
        let mut stolen_ng = ng_part.ngram.take().expect("take ng");
        ng_host.sync_for_reclaim().expect("ng sync");
        drop(ng_part);

        let (plain_runner, _) =
            open_synthetic_gated_sparse_runner_with_ngram_layer(&model, ctx, 4, false, None);
        let mut plain_host = wrap_runner(plain_runner, ctx).with_batched_window(true);
        let mut p0 = plain_host.new_part(INITIAL_CELLS).expect("p0");
        let p1 = plain_host.new_part(INITIAL_CELLS).expect("p1");
        let unexpected_err = plain_host
            .serial
            .step_mut()
            .runner_mut()
            .step_window_logits(
                &[&p0.state, &p1.state],
                &[0, 0],
                &[1, 2],
                Some(&mut [&mut stolen_ng]),
            )
            .expect_err("unexpected n-gram state must fail closed");
        assert!(matches!(unexpected_err, EngError::BadRequest(_)));
        let mut mismatch_ng = Some(stolen_ng);
        let swap_err = plain_host
            .serial
            .step_mut()
            .swap_part_state(
                &mut p0.state,
                &mut p0.streaming_restore,
                &mut mismatch_ng,
                &mut p0.fed,
                &mut p0.generation,
                &mut p0.failed,
            )
            .expect_err("mismatched swap_part_state must fail closed");
        assert!(matches!(swap_err, EngError::BadRequest(_)));
        assert!(p0.failed && plain_host.serial.step().is_failed() && mismatch_ng.is_some());
        plain_host.sync_for_reclaim().expect("plain sync");
        drop((p0, p1, mismatch_ng, plain_host, ng_host));
    }

    fn verify_flint_batched_arm(
        model: &std::path::Path,
        no_sinks_model: &std::path::Path,
        ctx: usize,
        prompts: &[Vec<u32>; 3],
        tok: &Tokenizer,
        fmt_label: &str,
        fmt: KvFormat,
    ) {
        let tokens = [
            *prompts[0].last().expect("p0 last"),
            *prompts[1].last().expect("p1 last"),
            *prompts[2].last().expect("p2 last"),
        ];
        let (solo_logits, expected_steps) = collect_solo_three(
            || {
                MetalStepRunner::open_gguf_flint_with_kv_format(model, ctx, 4, fmt)
                    .expect("open flint solo")
            },
            prompts,
            3,
        );
        let mut untiled: Option<Vec<Vec<f32>>> = None;
        for cap in [3usize, 2, 1] {
            let mut host = wrap_runner(
                MetalStepRunner::open_gguf_flint_with_kv_format(model, ctx, 4, fmt)
                    .expect("open flint tile"),
                ctx,
            )
            .with_batched_window(true);
            let [p0, p1, p2] = prefill_three_parts(&mut host, prompts);
            let fed_before = [p0.fed, p1.fed, p2.fed];
            let states = [&p0.state, &p1.state, &p2.state];
            let got = host
                .serial
                .step_mut()
                .runner_mut()
                .step_window_logits_with_tile_cap(&states, &fed_before, &tokens, None, cap)
                .expect("flint tiled step_window_logits");
            assert_logits_close(
                &format!("flint_{fmt_label}_tile{cap}_vs_solo"),
                &got,
                &solo_logits,
                1e-3,
            );
            let worst = got
                .iter()
                .zip(&solo_logits)
                .flat_map(|(g, w)| g.iter().zip(w).map(|(a, b)| (a - b).abs()))
                .fold(0.0f32, f32::max);
            eprintln!("METAL_FLINT_SINKS fmt={fmt_label} cap={cap} max_abs={worst:.6e}");
            if let Some(ref base) = untiled {
                assert_logits_close(
                    &format!("flint_{fmt_label}_tile{cap}_vs_tile3"),
                    &got,
                    base,
                    1e-5,
                );
            } else {
                untiled = Some(got);
            }
            host.sync_for_reclaim().expect("flint tile sync");
            drop((p0, p1, p2, host));
        }

        // Verify learned attn_sinks actively affect attention logits vs omitted sinks.
        let with_sinks = untiled.expect("cap=3 flint logits");
        let mut ns_host = wrap_runner(
            MetalStepRunner::open_gguf_flint_with_kv_format(no_sinks_model, ctx, 4, fmt)
                .expect("open flint no-sinks"),
            ctx,
        )
        .with_batched_window(true);
        let [np0, np1, np2] = prefill_three_parts(&mut ns_host, prompts);
        let ns_fed = [np0.fed, np1.fed, np2.fed];
        let ns_states = [&np0.state, &np1.state, &np2.state];
        let without_sinks = ns_host
            .serial
            .step_mut()
            .runner_mut()
            .step_window_logits(&ns_states, &ns_fed, &tokens, None)
            .expect("flint no-sinks step_window_logits");
        let sink_delta = with_sinks
            .iter()
            .zip(&without_sinks)
            .flat_map(|(a, b)| a.iter().zip(b).map(|(x, y)| (x - y).abs()))
            .fold(0.0f32, f32::max);
        eprintln!("METAL_FLINT_SINKS_SENSITIVITY fmt={fmt_label} max_abs_delta={sink_delta:.6e}");
        assert!(
            sink_delta > 1e-3,
            "flint_{fmt_label}: attn_sinks had negligible effect ({sink_delta:.6e})"
        );
        ns_host.sync_for_reclaim().expect("flint no-sinks sync");
        drop((np0, np1, np2, ns_host));

        // Verify PooledSessions::decode_window parity for both batched=false and batched=true.
        for batched in [false, true] {
            let mode_host = wrap_runner(
                MetalStepRunner::open_gguf_flint_with_kv_format(model, ctx, 4, fmt)
                    .expect("open flint pooled"),
                ctx,
            )
            .with_batched_window(batched);
            assert_eq!(mode_host.batched(), batched);
            let (mut pooled, mut s0) =
                open_metal_pooled_sessions(mode_host, 3, false).expect("open flint pooled 3");
            let mut s1 = pooled.new_session().expect("s1");
            let mut s2 = pooled.new_session().expect("s2");
            let mut sessions = [&mut s0, &mut s1, &mut s2];
            for (s, prompt) in sessions.iter_mut().zip(prompts) {
                pooled.reset(s).expect("reset");
                pooled.prefill(s, prompt).expect("prefill");
            }
            let mut g0 =
                GenerationState::non_sampling(IncrementalDecoder::new(tok)).with_max_tokens(3);
            let mut g1 =
                GenerationState::non_sampling(IncrementalDecoder::new(tok)).with_max_tokens(3);
            let mut g2 =
                GenerationState::non_sampling(IncrementalDecoder::new(tok)).with_max_tokens(3);
            for (step_i, expected_row) in expected_steps.iter().enumerate() {
                let mut gens = [&mut g0, &mut g1, &mut g2];
                let out = pooled
                    .decode_window(&mut sessions, &mut gens)
                    .expect("flint decode_window");
                assert_eq!(out.len(), 3);
                for (row_idx, (row, &expected_tok)) in out.into_iter().zip(expected_row).enumerate()
                {
                    assert_eq!(
                        row.expect("flint window row ok").tokens,
                        vec![expected_tok],
                        "flint_{fmt_label} batched={batched} step={step_i} row={row_idx}"
                    );
                }
            }
        }
    }

    #[test]
    fn metal_batched_window_flint_sinks_swa_and_sigmoid_moe() {
        let ctx = 3 * INITIAL_CELLS;
        let dir = tempfile::tempdir().expect("tempdir");
        let model = dir.path().join("flint-sinks.gguf");
        let no_sinks_model = dir.path().join("flint-no-sinks.gguf");
        write_synthetic_flint_gguf_with_ctx(&model, ctx as u32, Some([3.0, -1.5]));
        write_synthetic_flint_gguf_with_ctx(&no_sinks_model, ctx as u32, None);
        let tok = test_tokenizer(32);
        // Distinct fed_before positions (26, 30, 34 -> residues 2, 6, 10) past ring 8 + 16 = 24.
        let prompts: [Vec<u32>; 3] = [
            (0..27).map(|i| ((i * 5 + 1) % 30) as u32).collect(),
            (0..31).map(|i| ((i * 7 + 3) % 30) as u32).collect(),
            (0..35).map(|i| ((i * 11 + 2) % 30) as u32).collect(),
        ];
        for (fmt_label, fmt) in [("f16", KvFormat::F16), ("int8_g32", KV_INT8_G32)] {
            verify_flint_batched_arm(&model, &no_sinks_model, ctx, &prompts, &tok, fmt_label, fmt);
        }

        // Fail-closed checks: default-off host refuses step_parts_logits; max_chunk=1 disables window.
        let mut disabled_host = wrap_runner(
            MetalStepRunner::open_gguf_flint_with_kv_format(&model, ctx, 4, KvFormat::F16)
                .expect("open flint disabled"),
            ctx,
        );
        assert!(!disabled_host.batched());
        let [mut p0, mut p1, p2] = prefill_three_parts(&mut disabled_host, &prompts);
        let disabled_err = disabled_host
            .step_parts_logits(
                &mut [&mut p0, &mut p1],
                &[*prompts[0].last().unwrap(), *prompts[1].last().unwrap()],
            )
            .expect_err("batched_window=false must refuse step_parts_logits");
        assert!(matches!(disabled_err, EngError::BadRequest(_)));
        disabled_host.sync_for_reclaim().expect("disabled sync");
        drop((p0, p1, p2, disabled_host));

        let one_runner =
            MetalStepRunner::open_gguf_flint_with_kv_format(&model, ctx, 1, KvFormat::F16)
                .expect("open flint chunk=1");
        assert!(!one_runner.supports_batched_window());
    }

    fn verify_metal_session_park_round_trip(name: &str, fmt: KvFormat, ctx: usize) {
        use crate::family::session_park::{ParkReason, SessionParkConfig};

        let dir = tempfile::tempdir().expect("tempdir");
        let muse_path = dir.path().join("muse-park.gguf");
        write_synthetic_muse_gguf_with_ctx(&muse_path, ctx as u32);
        let runner = MetalStepRunner::open_gguf_muse_with_kv_format(&muse_path, ctx, 16, fmt)
            .expect("open muse");
        let mut ref_host = make_host(&muse_path, ctx, fmt);
        let cfg = SessionParkConfig {
            session_park: true,
            semantic_anchors: true,
            max_entries: 8,
            block_tokens: 16,
            gdn_budget_bytes: 4 * 1024 * 1024,
            park_budget_bytes: 16 * 1024 * 1024,
            nvme_dir: None,
            ..SessionParkConfig::default()
        };
        let (store, block_tokens) = runner
            .open_session_park_store(cfg, None, Some("metal.test"))
            .expect("open park store");
        let tel = Arc::clone(store.telemetry_arc());
        let host = wrap_runner(runner, ctx).with_session_park(MetalSessionPark {
            store,
            block_tokens,
        });
        let (mut pooled, mut s1) = open_metal_pooled_sessions(host, 2, false).expect("pooled 2");

        // 42 tokens in vocab 0..30 => fed=41 (2 full 16-token Global blocks + 9 tail + SWA wrap).
        let prefix: Vec<u32> = (0..42).map(|i| ((i * 5 + 1) % 30) as u32).collect();
        let next_tok = 7u32;
        let mut full_prompt = prefix.clone();
        full_prompt.push(next_tok);
        let ref_fed = full_prompt.len() - 1;
        ref_host
            .feed_rows(&full_prompt[..ref_fed])
            .expect("ref prefill");
        let ref_tok = argmax(
            &ref_host
                .logits(*full_prompt.last().unwrap())
                .expect("ref logits"),
        );

        pooled
            .reset_for_request(&mut s1, full_prompt.len(), Some(1), false)
            .expect("reset s1");
        pooled.prefill(&mut s1, &prefix).expect("prefill s1");
        let cancel = AtomicBool::new(false);
        pooled
            .park_idle_session(&mut s1, ParkReason::IdleTurnEnd, &cancel)
            .expect("park s1");
        let snap_parked = tel.snapshot();
        assert!(snap_parked.armed, "{name}: expected telemetry armed");
        assert_eq!(
            snap_parked.park_idle_turn_end, 1,
            "{name}: expected idle turn-end park"
        );
        assert!(
            snap_parked.reclaimed_cells_total > 0,
            "{name}: expected cell reclamation on park"
        );

        // Fresh session 2 restores prefix (strictly shorter than full prompt).
        let mut s2 = pooled.new_session().expect("new session s2");
        pooled
            .reset_for_request(&mut s2, full_prompt.len(), Some(1), false)
            .expect("reset s2");
        let restored = pooled
            .restore_prefix_under(&mut s2, &full_prompt, prefix.len())
            .expect("restore s2");
        assert_eq!(restored, prefix.len(), "{name}: expected full anchor hit");
        let snap_restored = tel.snapshot();
        assert!(
            snap_restored.anchor_hits_post_decode > 0
                || snap_restored.anchor_hits_turn_pre_think > 0
                || snap_restored.anchor_hits_root > 0,
            "{name}: expected park hit telemetry, got {snap_restored:?}"
        );
        pooled
            .prefill(&mut s2, &full_prompt[restored..])
            .expect("prefill s2 tail");
        let tok = test_tokenizer(32);
        let mut g2 =
            GenerationState::non_sampling(IncrementalDecoder::new(&tok)).with_max_tokens(1);
        let _ = pooled.decode(&mut s2, &mut g2).expect("decode s2");
        assert_eq!(
            pooled.history(&s2).last().copied(),
            Some(ref_tok),
            "{name}: restored session-park output must match solo reference"
        );
    }

    #[test]
    fn metal_pooled_session_park_f16_and_int8_hybrid_swa_round_trip_match_logits() {
        let ctx = 2 * INITIAL_CELLS;
        verify_metal_session_park_round_trip("muse_f16", KvFormat::F16, ctx);
        verify_metal_session_park_round_trip("muse_int8_g32", KV_INT8_G32, ctx);
    }

    #[test]
    fn metal_session_park_rejects_recurrent_and_derived_states_fail_closed() {
        use crate::family::session_park::SessionParkConfig;

        let ctx = INITIAL_CELLS;
        let dir = tempfile::tempdir().expect("tempdir");
        let cfg = SessionParkConfig {
            session_park: true,
            semantic_anchors: true,
            max_entries: 4,
            block_tokens: 16,
            gdn_budget_bytes: 4 * 1024 * 1024,
            park_budget_bytes: 1024 * 1024,
            nvme_dir: None,
            ..SessionParkConfig::default()
        };

        let qwen_path = dir.path().join("qwen-park.gguf");
        write_synthetic_qwen35moe_gguf_with_ctx(&qwen_path, ctx as u32);
        let qwen =
            MetalStepRunner::open_gguf_qwen_with_kv_format(&qwen_path, ctx, 16, KvFormat::F16)
                .expect("open qwen");
        assert!(!qwen.supports_session_park());
        assert!(
            qwen.open_session_park_store(cfg.clone(), None, None)
                .is_err()
        );

        let muse_path = dir.path().join("muse-park-derived.gguf");
        write_synthetic_muse_gguf_with_ctx(&muse_path, ctx as u32);
        let mut muse =
            MetalStepRunner::open_gguf_muse_with_kv_format(&muse_path, ctx, 16, KvFormat::F16)
                .expect("open muse");
        muse.set_derived_ring_rows_for_test(Some(16));
        assert!(!muse.supports_session_park());
        assert!(muse.open_session_park_store(cfg, None, None).is_err());
    }

    #[test]
    fn metal_session_park_binds_tokenizer_and_adapter_identity() {
        use crate::family::session_park::SessionParkConfig;
        let dir = tempfile::tempdir().expect("tempdir");
        let muse_path = dir.path().join("muse-park-ident.gguf");
        write_synthetic_muse_gguf_with_ctx(&muse_path, 64);
        let runner =
            MetalStepRunner::open_gguf_muse_with_kv_format(&muse_path, 64, 16, KvFormat::F16)
                .expect("open muse");
        let cfg = SessionParkConfig {
            session_park: true,
            semantic_anchors: true,
            max_entries: 4,
            block_tokens: 16,
            gdn_budget_bytes: 4 * 1024 * 1024,
            park_budget_bytes: 4 * 1024 * 1024,
            nvme_dir: None,
            ..SessionParkConfig::default()
        };
        let id_a = crate::tokenizer::TokenizerIdentity {
            tokenizer_json: [1u8; 32],
            tokenizer_config_json: [2u8; 32],
            chat_template_jinja: [3u8; 32],
            generation_config_json: [4u8; 32],
        };
        let id_b = crate::tokenizer::TokenizerIdentity {
            tokenizer_json: [9u8; 32],
            ..id_a
        };
        let (store_a, _) = runner
            .open_session_park_store(cfg.clone(), Some(&id_a), Some("muse_glimmer.metal"))
            .expect("open store_a");
        let (store_b, _) = runner
            .open_session_park_store(cfg.clone(), Some(&id_b), Some("muse_glimmer.metal"))
            .expect("open store_b");
        let (store_c, _) = runner
            .open_session_park_store(cfg.clone(), Some(&id_a), Some("other.metal"))
            .expect("open store_c");
        let id_d = crate::tokenizer::TokenizerIdentity {
            chat_template_jinja: [7u8; 32],
            ..id_a
        };
        let (store_d, _) = runner
            .open_session_park_store(cfg, Some(&id_d), Some("muse_glimmer.metal"))
            .expect("open store_d");
        assert_ne!(store_a.active_namespace(), store_b.active_namespace());
        assert_ne!(store_a.active_namespace(), store_c.active_namespace());
        assert_ne!(store_a.active_namespace(), store_d.active_namespace());
    }

    #[test]
    fn metal_pooled_gated_sparse_ngram_ple_full_kv_disk_restart_and_batched_window_parity() {
        use crate::family::step::snapshot::SnapshotShape;

        let ctx = 4 * INITIAL_CELLS;
        let dir = tempfile::tempdir().expect("tempdir");
        let model = dir.path().join("gated-sparse-ngram-disk.gguf");
        let disk_dir = dir.path().join("kv-disk");
        let kv_cfg = crate::family::kv_disk::KvCacheSettings {
            enabled: Some(true),
            dir: Some(disk_dir.clone()),
            quota_bytes: Some(1 << 30),
        };
        let text_id = crate::tokenizer::TokenizerIdentity {
            tokenizer_json: [1u8; 32],
            tokenizer_config_json: [2u8; 32],
            chat_template_jinja: [3u8; 32],
            generation_config_json: [4u8; 32],
        };
        let weights_hex = "cafebabe".repeat(8);
        let limits = StoreLimits {
            roots: 4,
            entries: 34,
        };
        let prefix_len = crate::family::kv_disk::MIN_POSITIONS + 16;

        let (probe_runner, vocab) = open_synthetic_gated_sparse_runner(&model, ctx, 4, false, true);
        assert!(probe_runner.supports_full_kv_snapshot());
        assert!(!probe_runner.supports_session_park());
        assert!(probe_runner.snapshot_shape().extra_fixed.is_some());
        let bare_shape =
            SnapshotShape::from_layout(probe_runner.state_layout(), 0).expect("bare shape");
        assert!(
            probe_runner.snapshot_shape().extra_fixed.unwrap_or(0)
                > bare_shape.extra_fixed.unwrap_or(0),
            "snapshot_shape must include n-gram PLE trailer beyond state_layout extra_fixed"
        );
        drop(probe_runner);

        let prompt_a_prefix: Vec<u32> = (0..prefix_len)
            .map(|i| ((i * 5 + 1) % (vocab - 2) + 1) as u32)
            .collect();
        let mut prompt_a_ext = prompt_a_prefix.clone();
        prompt_a_ext.extend_from_slice(&[3, 7, 11, 15]);
        let prompt_b: Vec<u32> = (0..12)
            .map(|i| ((i * 7 + 3) % (vocab - 2) + 1) as u32)
            .collect();
        let prompt_c: Vec<u32> = (0..8)
            .map(|i| ((i * 3 + 5) % (vocab - 2) + 1) as u32)
            .collect();
        let prompts = [&prompt_a_ext, &prompt_b, &prompt_c];

        let mut solo_toks = Vec::with_capacity(3);
        for prompt in prompts {
            let (mut r, _) = open_synthetic_gated_sparse_runner(&model, ctx, 4, false, true);
            r.feed_tokens(&prompt[..prompt.len() - 1], 0)
                .expect("solo feed");
            let mut next = *prompt.last().unwrap();
            let mut emitted = Vec::with_capacity(3);
            for step_i in 0..3 {
                let logits = r
                    .decode_logits(next, prompt.len() - 1 + step_i)
                    .expect("solo logits");
                next = argmax(&logits);
                emitted.push(next);
            }
            solo_toks.push(emitted);
        }

        let open_reuse = |shape: SnapshotShape, longest: usize| {
            crate::family::kv_disk::with_test_probe_rate(
                crate::family::kv_disk::HEALTHY_TEST_PROBE_RATE_BPS,
                || {
                    HostSnapshotReuse::open_explicit_with_shape_and_min_disk_entries(
                        "gated_sparse_ngram_disk_test",
                        "flash_next",
                        "step.flash_next.metal",
                        "metal",
                        Some(&kv_cfg),
                        true,
                        weights_hex.clone(),
                        &text_id,
                        shape,
                        longest,
                        "gated-sparse-ngram-f16".into(),
                        limits,
                        34,
                    )
                },
            )
            .expect("open disk reuse")
        };

        {
            let (runner, _) = open_synthetic_gated_sparse_runner(&model, ctx, 4, false, true);
            let reuse = open_reuse(
                runner.snapshot_shape().clone(),
                runner.state_layout().rows(),
            );
            assert!(reuse.has_disk_tier(), "disk tier must be active");
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                let mode = std::fs::metadata(&disk_dir)
                    .expect("stat kv-disk")
                    .permissions()
                    .mode()
                    & 0o777;
                assert_eq!(mode, 0o700, "kv-disk must be owner-only");
            }
            let host = wrap_runner(runner, ctx).with_snapshot_reuse(reuse);
            let (mut pooled, mut s0) = open_metal_pooled_sessions(host, 2, false).expect("writer");
            assert!(pooled.has_disk_tier());
            pooled.set_tenant_scope(Some("tenant-a"));
            pooled.reset(&mut s0).expect("reset writer");
            pooled.prefill(&mut s0, &prompt_a_prefix).expect("prefill");
            assert!(
                pooled
                    .save_prefix(&s0, &prompt_a_prefix, SaveKind::Tip)
                    .expect("save tip"),
                "expected disk-backed QSA+PLE tip snapshot save"
            );
            pooled.background_drain();
            assert!(!pooled.background_pending());
        }
        let persisted_files = std::fs::read_dir(&disk_dir)
            .expect("read kv-disk")
            .filter_map(std::result::Result::ok)
            .filter(|entry| entry.file_name() != "LOCK")
            .count();
        assert!(persisted_files > 0, "kv-disk must hold persisted files");

        let tok = test_tokenizer(vocab);
        let (runner, _) = open_synthetic_gated_sparse_runner(&model, ctx, 4, false, true);
        let reuse = open_reuse(
            runner.snapshot_shape().clone(),
            runner.state_layout().rows(),
        );
        assert!(reuse.has_disk_tier());
        let host = wrap_runner(runner, ctx)
            .with_snapshot_reuse(reuse)
            .with_batched_window(true);
        assert!(host.batched());
        let (mut pooled, mut s0) = open_metal_pooled_sessions(host, 3, false).expect("reader");
        let mut s1 = pooled.new_session().expect("s1");
        let mut s2 = pooled.new_session().expect("s2");

        pooled.set_tenant_scope(Some("tenant-b"));
        pooled.reset(&mut s0).expect("reset tenant-b");
        assert_eq!(
            pooled
                .restore_prefix(&mut s0, &prompt_a_ext)
                .expect("tenant-b restore"),
            0,
            "tenant-b must miss tenant-a disk prefix"
        );

        pooled.set_tenant_scope(Some("tenant-a"));
        pooled.reset(&mut s0).expect("reset tenant-a");
        let covered = pooled
            .restore_prefix(&mut s0, &prompt_a_ext)
            .expect("tenant-a disk restore");
        assert_eq!(covered, prompt_a_prefix.len());
        assert_eq!(
            pooled.prefix_report().expect("report").tier.source,
            crate::sched::job::PrefixSource::Disk
        );
        pooled
            .prefill(&mut s0, &prompt_a_ext[covered..])
            .expect("prefill s0 tail");
        pooled.reset(&mut s1).expect("reset s1");
        pooled.prefill(&mut s1, &prompt_b).expect("prefill s1");
        pooled.reset(&mut s2).expect("reset s2");
        pooled.prefill(&mut s2, &prompt_c).expect("prefill s2");

        let mut g0 =
            GenerationState::non_sampling(IncrementalDecoder::new(&tok)).with_max_tokens(3);
        let mut g1 =
            GenerationState::non_sampling(IncrementalDecoder::new(&tok)).with_max_tokens(3);
        let mut g2 =
            GenerationState::non_sampling(IncrementalDecoder::new(&tok)).with_max_tokens(3);
        let expected_steps: Vec<[u32; 3]> = (0..3)
            .map(|s| [solo_toks[0][s], solo_toks[1][s], solo_toks[2][s]])
            .collect();
        let mut sessions = [&mut s0, &mut s1, &mut s2];
        for (step_i, expected_row) in expected_steps.iter().enumerate() {
            let mut gens = [&mut g0, &mut g1, &mut g2];
            let out = pooled
                .decode_window(&mut sessions, &mut gens)
                .expect("decode_window after QSA+PLE disk restore");
            assert_eq!(out.len(), 3);
            for (row_idx, (row, &expected_tok)) in out.into_iter().zip(expected_row).enumerate() {
                assert_eq!(
                    row.expect("window row ok").tokens,
                    vec![expected_tok],
                    "gated-sparse ngram disk+window step={step_i} row={row_idx}"
                );
            }
        }
    }

    #[test]
    fn metal_pooled_cassette_invalidation_clears_session_park_anchors() {
        use crate::family::session_park::{AnchorKind, SessionParkConfig};
        use crate::family::step::cassette::{CassetteApplyOutcome, CassetteSelectReply};

        let ctx = 2 * INITIAL_CELLS;
        let dir = tempfile::tempdir().expect("tempdir");
        let muse_path = dir.path().join("muse-park-cassette.gguf");
        write_synthetic_muse_gguf_with_ctx(&muse_path, ctx as u32);
        let runner =
            MetalStepRunner::open_gguf_muse_with_kv_format(&muse_path, ctx, 16, KvFormat::F16)
                .expect("open muse");
        let cfg = SessionParkConfig {
            session_park: true,
            semantic_anchors: true,
            max_entries: 4,
            block_tokens: 16,
            gdn_budget_bytes: 4 * 1024 * 1024,
            park_budget_bytes: 16 * 1024 * 1024,
            nvme_dir: None,
            ..SessionParkConfig::default()
        };
        let (store, block_tokens) = runner
            .open_session_park_store(cfg, None, None)
            .expect("open park store");
        let shape = runner.snapshot_shape().clone();
        let reuse = HostSnapshotReuse::new(
            StoreLimits {
                roots: 4,
                entries: 8,
            },
            None,
            shape,
            ctx,
        );
        let mut host = wrap_runner(runner, ctx)
            .with_snapshot_reuse(reuse)
            .with_session_park(MetalSessionPark {
                store,
                block_tokens,
            });
        let mut st = DecodeSession::default();
        let prompt: Vec<u32> = (0..24).map(|i| ((i * 5 + 1) % 30) as u32).collect();
        let mut full_prompt = prompt.clone();
        full_prompt.push(9);
        <MetalPartHost as ExecutorOps>::reset(&mut host, &mut st).expect("reset");
        TokenStepper::set_request_budget(&mut host, 24, Some(8));
        host.prefill(&mut st, &prompt).expect("prefill");
        TokenStepper::on_turn_end(&mut host, false);
        assert!(
            <MetalPartHost as ExecutorOps>::save_prefix(
                &mut host,
                &st,
                &prompt,
                SaveKind::Periodic
            )
            .expect("save prefix"),
            "expected prefix snapshot save"
        );
        assert_eq!(
            host.prefix_report().expect("prefix report").entries,
            1,
            "prefix entry must be saved before cassette swap"
        );
        let cancel = AtomicBool::new(false);
        assert!(
            <MetalPartHost as PartHost>::save_semantic_anchor(
                &mut host,
                &st,
                &prompt,
                AnchorKind::Root,
                &cancel,
            )
            .expect("save root anchor"),
            "expected semantic anchor save"
        );
        assert!(
            host.peek_semantic_anchor_len(&full_prompt, prompt.len()) > 0,
            "anchor must be visible before cassette swap"
        );

        let unchanged = host.finish_cassette_swap(CassetteApplyOutcome {
            result: Ok(CassetteSelectReply {
                active_id: None,
                generation: 0,
                snapshot_bytes: 0,
            }),
            invalidated: false,
            active_after: false,
            generation_after: 0,
        });
        assert!(!unchanged.invalidated);
        assert_eq!(
            host.prefix_report()
                .expect("prefix report unchanged")
                .entries,
            1,
            "non-invalidating cassette op must keep prefix reuse"
        );
        assert!(
            host.peek_semantic_anchor_len(&full_prompt, prompt.len()) > 0,
            "non-invalidating cassette op must keep anchors"
        );

        let swapped = host.finish_cassette_swap(CassetteApplyOutcome {
            result: Ok(CassetteSelectReply {
                active_id: Some("c1".to_owned()),
                generation: 1,
                snapshot_bytes: 0,
            }),
            invalidated: true,
            active_after: true,
            generation_after: 1,
        });
        assert!(swapped.invalidated);
        assert_eq!(
            host.prefix_report().expect("prefix report swapped").entries,
            0,
            "invalidating cassette swap must clear prefix reuse"
        );
        assert_eq!(
            host.peek_semantic_anchor_len(&full_prompt, prompt.len()),
            0,
            "invalidating cassette swap must clear parked anchors"
        );
        <MetalPartHost as ExecutorOps>::reset(&mut host, &mut st).expect("reset post-swap");
        assert_eq!(
            host.restore_prefix(&mut st, &full_prompt)
                .expect("restore prefix post-swap"),
            0,
            "post-swap prefix restore must miss cleared reuse"
        );
        assert_eq!(
            host.restore_semantic_anchor(&mut st, &full_prompt, prompt.len())
                .expect("restore post-swap"),
            0,
            "post-swap restore must miss cleared anchors"
        );

        let expected_terms = TokenStepper::numerical_terms(&host);
        assert!(
            expected_terms.is_some(),
            "MetalTokenStepper emits numerical_terms"
        );
        assert!(!ExecutorOps::enforces_output_constraints(&host));
        assert_eq!(ExecutorOps::numerical_terms(&host), expected_terms);
        let (pooled, _s0) =
            PooledSessions::new(host, DecodeSession::default(), 1, true).expect("open pooled");
        assert!(!ExecutorOps::enforces_output_constraints(&pooled));
        assert_eq!(ExecutorOps::numerical_terms(&pooled), expected_terms);
    }

    #[test]
    fn metal_part_host_reports_forward_failed_from_stepper_latch() {
        use crate::family::session_park::{
            ParkReason, SessionParkConfig, SessionParkMode, SessionParkPolicy,
        };

        let ctx = 2 * INITIAL_CELLS;
        let dir = tempfile::tempdir().expect("tempdir");
        let muse_path = dir.path().join("muse-forward-failed.gguf");
        write_synthetic_muse_gguf_with_ctx(&muse_path, ctx as u32);
        let runner =
            MetalStepRunner::open_gguf_muse_with_kv_format(&muse_path, ctx, 16, KvFormat::F16)
                .expect("open muse");
        let cfg = SessionParkConfig {
            session_park: true,
            semantic_anchors: true,
            max_entries: 4,
            block_tokens: 16,
            gdn_budget_bytes: 4 * 1024 * 1024,
            park_budget_bytes: 16 * 1024 * 1024,
            nvme_dir: None,
            ..SessionParkConfig::default()
        };
        let (store, block_tokens) = runner
            .open_session_park_store(cfg, None, Some("metal.test"))
            .expect("open park store");
        let tel = Arc::clone(store.telemetry_arc());
        tel.set_policy(SessionParkPolicy {
            mode: Some(SessionParkMode::Auto),
            low_watermark_pct: 70,
            high_watermark_pct: 85,
            idle_timeout_ms: 20,
        });
        let mut host = wrap_runner(runner, ctx).with_session_park(MetalSessionPark {
            store,
            block_tokens,
        });
        let mut st = DecodeSession::default();
        assert!(!PartHost::forward_failed(&host));
        host.serial.step_mut().mark_failed_after_clear();
        assert!(PartHost::forward_failed(&host));
        <MetalPartHost as ExecutorOps>::reset(&mut host, &mut st).expect("reset clears latch");
        assert!(!PartHost::forward_failed(&host));

        // Inside PooledSessions with a warm idle entry, a failed stepper latch must decline
        // the warm branch of reset_for_request and run the reset that clears the latch (#708).
        let (mut pooled, mut s1) = open_metal_pooled_sessions(host, 2, false).expect("pooled 2");
        let prompt: Vec<u32> = (0..24).map(|i| ((i * 5 + 1) % 30) as u32).collect();
        pooled
            .reset_for_request(&mut s1, prompt.len() + 8, Some(1), true)
            .expect("reset s1");
        pooled.prefill(&mut s1, &prompt).expect("prefill s1");
        let cancel = AtomicBool::new(false);
        pooled
            .park_idle_session(&mut s1, ParkReason::IdleTurnEnd, &cancel)
            .expect("park s1");
        assert_eq!(pooled.warm_idle_len(), 1);

        pooled
            .step_mut()
            .serial
            .step_mut()
            .mark_failed_after_clear();
        assert!(PartHost::forward_failed(pooled.step_ref()));
        let mut s2 = pooled.new_session().expect("s2");
        pooled
            .reset_for_request(&mut s2, prompt.len() + 8, Some(1), true)
            .expect("reset after failure");
        assert!(!PartHost::forward_failed(pooled.step_ref()));
    }

    #[test]
    fn serial_part_host_forwards_forward_failed_and_clears_on_reset() {
        struct LatchPart {
            fed: usize,
        }

        struct LatchStepper {
            fed: usize,
            failed: bool,
        }

        impl TokenStepper for LatchStepper {
            const OPERATION: &'static str = "latch serial part step";

            fn feed(&mut self, _token: u32) -> Result<()> {
                self.fed += 1;
                Ok(())
            }

            fn logits(&mut self, _token: u32) -> Result<Vec<f32>> {
                self.fed += 1;
                Ok(vec![0.0f32; 8])
            }

            fn fed(&self) -> usize {
                self.fed
            }

            fn reset(&mut self) -> Result<()> {
                self.fed = 0;
                self.failed = false;
                Ok(())
            }
        }

        impl SerialPartStepper for LatchStepper {
            type Part = LatchPart;
            const LABEL: &'static str = "latch_serial_part";

            fn context_cells(&self) -> usize {
                4096
            }

            fn new_part(&mut self, _cells: usize) -> Result<Self::Part> {
                Ok(LatchPart { fed: 0 })
            }

            fn swap_part(&mut self, part: &mut Self::Part) {
                std::mem::swap(&mut self.fed, &mut part.fed);
            }

            fn grow_part(&mut self, _part: &mut Self::Part, cells: usize) -> Result<()> {
                if cells <= 4096 {
                    Ok(())
                } else {
                    Err(EngError::BadRequest("overflow".to_owned()))
                }
            }

            fn part_cells(_part: &Self::Part) -> usize {
                4096
            }

            fn part_fed(part: &Self::Part) -> usize {
                part.fed
            }

            fn part_bytes_at(&self, _cells: usize) -> u64 {
                1024
            }

            fn live_device_bytes(&self) -> u64 {
                0
            }

            fn vocab_rows(&self) -> usize {
                8
            }

            fn forward_failed(&self) -> bool {
                self.failed
            }
        }

        let ledger = ResourceLedger::from_current_mac(Some(1 << 30), 0, None, false, 0, 0)
            .expect("mac ledger");
        let serial = SerialDecode::new(
            LatchStepper {
                fed: 0,
                failed: false,
            },
            vec![0],
            8,
            4096,
        )
        .with_resource_ledger(Arc::clone(&ledger));
        let mut host = SerialPartHost::new(serial, vec![0], 8, 1 << 30, ledger);
        let mut st = DecodeSession::default();
        assert!(!PartHost::forward_failed(&host));
        host.serial.step_mut().failed = true;
        assert!(PartHost::forward_failed(&host));
        <SerialPartHost<LatchStepper> as ExecutorOps>::reset(&mut host, &mut st)
            .expect("reset clears latch");
        assert!(!PartHost::forward_failed(&host));

        host.serial.step_mut().failed = true;
        let (mut pooled, mut s0) = open_serial_pooled_sessions(host, 2, true).expect("open pooled");
        assert!(PartHost::forward_failed(pooled.step_ref()));
        pooled.reset(&mut s0).expect("pooled reset clears latch");
        assert!(!PartHost::forward_failed(pooled.step_ref()));
    }

    #[test]
    fn metal_batched_window_mixed_latent_forward_steer_parity_and_mixed_effort_fallback() {
        use crate::family::step::recipe::ForwardSteerConfig;
        use crate::tokenizer::ReasoningEffort;

        let ctx = 3 * INITIAL_CELLS;
        let dir = tempfile::tempdir().expect("tempdir");
        let model = dir.path().join("mixed-latent-steer.gguf");
        write_synthetic_mixed_latent_gguf(&model);
        let tok = test_tokenizer(32);
        let steer = || {
            ForwardSteerConfig::with_presets(
                vec![Some("blk.0.ffn_norm.weight".into()), None],
                0.5,
                vec![
                    ("low".into(), 0.0),
                    ("medium".into(), 0.5),
                    ("high".into(), 2.0),
                ],
            )
        };
        let prompts: [Vec<u32>; 3] = [vec![3, 11], vec![5, 9, 17, 2], vec![1, 14, 7, 23, 6, 19]];

        let solo_run = |prompt: &[u32], effort: ReasoningEffort| {
            let mut r =
                open_synthetic_mixed_latent_runner_with_steer(&model, ctx, 4, Some(steer()))
                    .expect("open steer solo");
            r.set_forward_steer_effort(Some(effort))
                .expect("set effort");
            r.feed_tokens(&prompt[..prompt.len() - 1], 0)
                .expect("solo feed");
            let mut next = *prompt.last().unwrap();
            let mut logits_steps = Vec::with_capacity(3);
            let mut tokens_steps = Vec::with_capacity(3);
            for step_i in 0..3 {
                let logits = r
                    .decode_logits(next, prompt.len() - 1 + step_i)
                    .expect("solo logits");
                next = argmax(&logits);
                logits_steps.push(logits);
                tokens_steps.push(next);
            }
            (logits_steps, tokens_steps)
        };
        let high_solo: Vec<_> = prompts
            .iter()
            .map(|p| solo_run(p, ReasoningEffort::High))
            .collect();
        let low_solo_1 = solo_run(&prompts[1], ReasoningEffort::Low);
        let steer_sens = high_solo[1].0[0]
            .iter()
            .zip(&low_solo_1.0[0])
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        eprintln!("METAL_MIXED_LATENT_STEER_SENSITIVITY max_abs={steer_sens:.6e}");
        assert!(
            steer_sens > 1e-3,
            "forward_steer must change logits: max_abs={steer_sens:.6e}"
        );

        // Direct equal-effort (high=2.0) parity + mismatched-scale fail-closed refusal.
        let r = open_synthetic_mixed_latent_runner_with_steer(&model, ctx, 4, Some(steer()))
            .expect("open steer direct");
        assert!(r.supports_batched_window());
        let mut host = wrap_runner(r, ctx).with_batched_window(true);
        let mut p0 = host.new_part(INITIAL_CELLS).expect("p0");
        let mut p1 = host.new_part(INITIAL_CELLS).expect("p1");
        let mut p2 = host.new_part(INITIAL_CELLS).expect("p2");
        for (p, prompt) in [
            (&mut p0, &prompts[0]),
            (&mut p1, &prompts[1]),
            (&mut p2, &prompts[2]),
        ] {
            p.forward_steer_scale = Some(2.0);
            host.swap_part(p);
            host.feed_rows(&prompt[..prompt.len() - 1])
                .expect("steer prefill");
            host.swap_part(p);
        }
        assert!(host.parts_can_batch_together(&[&p0, &p1, &p2], false));
        p1.forward_steer_scale = Some(0.0);
        assert!(!host.parts_can_batch_together(&[&p0, &p1, &p2], false));
        let fed_before = (p0.fed, p1.fed, p2.fed);
        let mismatch_err = host
            .step_parts_logits(
                &mut [&mut p0, &mut p1, &mut p2],
                &[
                    *prompts[0].last().unwrap(),
                    *prompts[1].last().unwrap(),
                    *prompts[2].last().unwrap(),
                ],
            )
            .expect_err("mismatched forward_steer scales must fail closed");
        assert!(matches!(mismatch_err, EngError::BadRequest(_)));
        assert_eq!((p0.fed, p1.fed, p2.fed), fed_before);
        assert!(!p0.failed && !p1.failed && !p2.failed);
        assert_eq!(host.runner().active_forward_steer_scale(), Some(0.5));
        p1.forward_steer_scale = Some(2.0);

        let mut next_toks = [
            *prompts[0].last().unwrap(),
            *prompts[1].last().unwrap(),
            *prompts[2].last().unwrap(),
        ];
        for step_i in 0..3 {
            let got = host
                .step_parts_logits(&mut [&mut p0, &mut p1, &mut p2], &next_toks)
                .expect("equal-steer step_parts_logits");
            assert_eq!(host.runner().active_forward_steer_scale(), Some(0.5));
            assert_eq!(got.len(), 3);
            for (row_idx, logits) in got.iter().enumerate() {
                let max_abs = logits
                    .iter()
                    .zip(&high_solo[row_idx].0[step_i])
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                assert!(
                    max_abs <= 1e-4,
                    "steer step={step_i} row={row_idx} max_abs={max_abs:.6e}"
                );
                let pred = argmax(logits);
                assert_eq!(pred, high_solo[row_idx].1[step_i]);
                next_toks[row_idx] = pred;
            }
        }
        host.sync_for_reclaim().expect("direct sync");
        drop((p0, p1, p2, host));

        // Pooled equal-effort (all high) and mixed-effort (high, low, high) decode_window parity.
        for (label, efforts, expected) in [
            (
                "equal_high",
                [
                    ReasoningEffort::High,
                    ReasoningEffort::High,
                    ReasoningEffort::High,
                ],
                [&high_solo[0].1, &high_solo[1].1, &high_solo[2].1],
            ),
            (
                "mixed_high_low_high",
                [
                    ReasoningEffort::High,
                    ReasoningEffort::Low,
                    ReasoningEffort::High,
                ],
                [&high_solo[0].1, &low_solo_1.1, &high_solo[2].1],
            ),
        ] {
            let mode_runner =
                open_synthetic_mixed_latent_runner_with_steer(&model, ctx, 4, Some(steer()))
                    .expect("open steer pooled");
            let mode_host = wrap_runner(mode_runner, ctx).with_batched_window(true);
            let (mut pooled, mut s0) =
                open_metal_pooled_sessions(mode_host, 3, false).expect("open pooled");
            assert_eq!(
                pooled
                    .resolve_forward_steer_effort(Some(ReasoningEffort::High))
                    .expect("resolve high"),
                Some((2.0, false))
            );
            assert_eq!(
                pooled
                    .resolve_forward_steer_effort(Some(ReasoningEffort::Low))
                    .expect("resolve low"),
                Some((0.0, false))
            );
            let mut s1 = pooled.new_session().expect("s1");
            let mut s2 = pooled.new_session().expect("s2");
            let mut sessions = [&mut s0, &mut s1, &mut s2];
            for ((s, prompt), effort) in sessions.iter_mut().zip(&prompts).zip(efforts) {
                pooled.reset(s).expect("reset");
                pooled
                    .set_reasoning_effort(s, Some(effort))
                    .expect("set_reasoning_effort");
                pooled.prefill(s, prompt).expect("prefill");
            }
            let mut g0 =
                GenerationState::non_sampling(IncrementalDecoder::new(&tok)).with_max_tokens(3);
            let mut g1 =
                GenerationState::non_sampling(IncrementalDecoder::new(&tok)).with_max_tokens(3);
            let mut g2 =
                GenerationState::non_sampling(IncrementalDecoder::new(&tok)).with_max_tokens(3);
            let expected_steps: Vec<[u32; 3]> = (0..3)
                .map(|s| [expected[0][s], expected[1][s], expected[2][s]])
                .collect();
            for (step_i, expected_step) in expected_steps.into_iter().enumerate() {
                let mut gens = [&mut g0, &mut g1, &mut g2];
                let out = pooled
                    .decode_window(&mut sessions, &mut gens)
                    .expect("steer decode_window");
                assert_eq!(out.len(), 3);
                for (row_idx, (row, exp_tok)) in out.into_iter().zip(expected_step).enumerate() {
                    assert_eq!(
                        row.expect("window row ok").tokens,
                        vec![exp_tok],
                        "{label} step={step_i} row={row_idx}"
                    );
                }
            }
        }
    }
}
