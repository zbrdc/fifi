//! Forwarding transparency of the shared contract's two-variant executor.
//!
//! [`EitherExecutor`] is the shared dispatcher's forwarder. The Qwen CUDA and Inkling2 serve
//! paths hand the worker a serial or a speculative arm through it. The property is caller
//! equivalence. For any operation sequence, the arm behind the forwarder must answer exactly
//! as the same arm answers directly. It must also receive exactly the same calls in the same
//! order. The reference model is independent of both. It is a plain record of the calls the
//! contract says an arm receives and of the answers a [`Probe`] gives.
//!
//! What is production here is the forwarder. The arm is a host probe that overrides every
//! method the forwarder claims to forward. A dropped, duplicated or redirected call
//! therefore shows as a log or answer difference. This is host-side implementation testing
//! of the wrapper's routing. It establishes nothing about the device arms' numerics.

use std::cell::{Cell, RefCell};
use std::rc::Rc;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use proptest::prelude::*;
use proptest::test_runner::{Config, RngSeed, TestCaseError, TestError, TestRunner};

use crate::EngError;
use crate::family::executor::{
    BackgroundPhase, EitherExecutor, ExecutorOps, GenerationState, SessionCapacityBounds,
};
use crate::family::expert_placement::ExpertPlacement;
use crate::family::kv_format::KvTransformMeta;
use crate::family::mem::moe_evict::MoeEvictReport;
use crate::family::mem::moe_heat::MoeHeatReport;
use crate::family::mem::resource_ledger::ResourceLedger;
use crate::family::scoring::{ScoreOutput, ScoreRequest};
use crate::family::session::{DecodeSession, SaveKind, StoreLimits};
use crate::family::session_park::{AnchorKind, ParkReason, SessionParkTelemetry};
use crate::sched::job::{DormantReport, LayerVisitReport, PrefillBankReport, PrefixReport};
use crate::sched::slo::PrefixCatalogEntry;
use crate::tokenizer::{DecodeBatch, IncrementalDecoder, Tokenizer};

use super::digest::SequenceDigest;
use super::model::{SequenceModel, run_sequence};
use super::report::{
    PropertyRun, bounded_cases, extended_cases, replay_hint, rotating_seed, rotating_seed_count,
    seed_for, started,
};
use super::shrink::{assert_one_minimal, ddmin};

/// The probe's context. A prompt longer than this is refused and a decode at it is refused.
const CAP: usize = 48;

const TOKENIZER_JSON: &str = r#"{"version":"1.0","truncation":null,"padding":null,"added_tokens":[],"normalizer":null,"pre_tokenizer":{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":false,"use_regex":false},"post_processor":{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":false,"use_regex":false},"decoder":{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":false,"use_regex":false},"model":{"type":"BPE","dropout":null,"unk_token":null,"continuing_subword_prefix":null,"end_of_word_suffix":null,"fuse_unk":false,"byte_fallback":false,"ignore_merges":false,"vocab":{"a":0},"merges":[]}}"#;

fn bad(message: &str) -> EngError {
    EngError::BadRequest(message.to_string())
}

/// A result as the comparisons see it: the value, or the error's debug form.
fn shown<T: std::fmt::Debug>(result: &Result<T, EngError>) -> String {
    match result {
        Ok(value) => format!("Ok({value:?})"),
        Err(error) => format!("Err({error:?})"),
    }
}

fn presence<T>(value: &Option<T>) -> String {
    if value.is_some() { "Some" } else { "None" }.to_string()
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Arm {
    Plain,
    Spec,
}

impl Arm {
    const ALL: [Arm; 2] = [Arm::Plain, Arm::Spec];

    fn index(self) -> usize {
        usize::from(self == Arm::Spec)
    }

    fn tag(self) -> u32 {
        self.index() as u32
    }

    fn name(self) -> &'static str {
        if self == Arm::Plain { "plain" } else { "spec" }
    }

    fn is_spec(self) -> bool {
        self == Arm::Spec
    }
}

/// What an arm did, as the comparisons see it.
#[derive(Debug, Default, PartialEq, Eq)]
struct ProbeState {
    log: Vec<String>,
    resets: u32,
    boundaries: u32,
    after_emits: u32,
    saves: u32,
    restores: u32,
    decodes: u32,
    background_steps: u32,
    tenant: Option<String>,
}

/// A defect injected into an arm, for the negative controls only.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Defect {
    None,
    /// `decode` answers with a token it does not commit to the history.
    DecodeSkipsCommit,
    /// `decode` commits a token other than the one it answers with.
    DecodeWrongToken,
}

/// One host arm of the shared contract. Every method the forwarder claims to forward is
/// overridden with an answer that names the arm, and every call is recorded.
struct Probe {
    arm: Arm,
    defect: Defect,
    state: Rc<RefCell<ProbeState>>,
}

impl Probe {
    fn new(arm: Arm, defect: Defect) -> (Self, Rc<RefCell<ProbeState>>) {
        let state = Rc::new(RefCell::new(ProbeState::default()));
        (
            Self {
                arm,
                defect,
                state: Rc::clone(&state),
            },
            state,
        )
    }

    fn note(&self, entry: impl FnOnce() -> String) {
        self.state.borrow_mut().log.push(entry());
    }
}

impl ExecutorOps for Probe {
    type Session = DecodeSession;

    fn history<'s>(&self, st: &'s DecodeSession) -> &'s [u32] {
        st.history()
    }

    fn reset(&mut self, st: &mut DecodeSession) -> Result<(), EngError> {
        self.note(|| "reset".to_string());
        self.state.borrow_mut().resets += 1;
        *st = DecodeSession::default();
        Ok(())
    }

    fn prefill(&mut self, st: &mut DecodeSession, toks: &[u32]) -> Result<(), EngError> {
        self.note(|| format!("prefill {toks:?}"));
        if toks.is_empty() {
            return Err(bad("probe: empty prefill chunk"));
        }
        if st.history().len() + toks.len() > CAP {
            return Err(bad("probe: prompt too long"));
        }
        let mut history = st.history().to_vec();
        history.extend_from_slice(toks);
        st.apply_restored_prefix(&history);
        Ok(())
    }

    fn decode(
        &mut self,
        st: &mut DecodeSession,
        _generation: &mut GenerationState,
    ) -> Result<DecodeBatch, EngError> {
        self.note(|| "decode".to_string());
        self.state.borrow_mut().decodes += 1;
        let len = st.history().len();
        if len == 0 {
            return Err(bad("probe: decode before prefill"));
        }
        if len >= CAP {
            return Err(bad("probe: context full"));
        }
        let mut token = (len as u32).wrapping_mul(7).wrapping_add(self.arm.tag()) % 997;
        if self.defect == Defect::DecodeWrongToken {
            token = token.wrapping_add(1) % 997;
        }
        if self.defect != Defect::DecodeSkipsCommit {
            let mut history = st.history().to_vec();
            history.push(token);
            st.apply_restored_prefix(&history);
        }
        Ok(DecodeBatch {
            tokens: vec![token],
            text: String::new(),
            finish: None,
        })
    }

    fn boundary(&mut self, _st: &mut DecodeSession) {
        self.note(|| "boundary".to_string());
        self.state.borrow_mut().boundaries += 1;
    }

    fn reset_for_request(
        &mut self,
        st: &mut DecodeSession,
        prompt_tokens: usize,
        completion_limit: Option<u32>,
        has_prefix_boundary: bool,
    ) -> Result<(), EngError> {
        self.note(|| {
            format!("reset_for_request {prompt_tokens} {completion_limit:?} {has_prefix_boundary}")
        });
        self.state.borrow_mut().resets += 1;
        *st = DecodeSession::default();
        Ok(())
    }

    fn after_emit(&mut self) -> Result<(), EngError> {
        self.note(|| "after_emit".to_string());
        self.state.borrow_mut().after_emits += 1;
        Ok(())
    }

    fn enforces_output_constraints(&self) -> bool {
        self.note(|| "enforces_output_constraints".to_string());
        !self.arm.is_spec()
    }

    fn supports_score(&self) -> bool {
        self.note(|| "supports_score".to_string());
        self.arm.is_spec()
    }

    fn score(
        &mut self,
        _st: &mut DecodeSession,
        request: &ScoreRequest,
        cancel: &AtomicBool,
    ) -> Result<ScoreOutput, EngError> {
        self.note(|| {
            format!(
                "score {:?} {:?} {}",
                request.prompt,
                request.continuation,
                cancel.load(Ordering::SeqCst)
            )
        });
        if cancel.load(Ordering::SeqCst) {
            return Err(bad("probe: cancelled"));
        }
        if request.continuation.is_empty() {
            return Err(bad("probe: empty continuation"));
        }
        Ok(ScoreOutput {
            prompt_tokens: request.prompt.len(),
            continuation_tokens: request.continuation.len(),
            prompt: Vec::new(),
            continuation: Vec::new(),
            nll: Some(f64::from(self.arm.tag())),
            mean_logprob: None,
            perplexity: None,
            entropy: None,
            continuation_bytes: 0,
            bits: None,
            bpb: None,
            reused_tokens: 0,
            prefix: None,
        })
    }

    fn check_prompt(&self, prompt_tokens: usize) -> Result<(), EngError> {
        self.note(|| format!("check_prompt {prompt_tokens}"));
        if prompt_tokens > CAP {
            return Err(bad("probe: prompt too long"));
        }
        Ok(())
    }

    fn residency_degradation(&self) -> Option<String> {
        self.note(|| "residency_degradation".to_string());
        Some(format!("probe-{}", self.arm.name()))
    }

    fn numerical_terms(&self) -> Option<crate::family::execution_identity::NumericalTerms> {
        self.note(|| "numerical_terms".to_string());
        Some(crate::family::execution_identity::NumericalTerms {
            weights: Some(format!("probe-{}", self.arm.name())),
            ..Default::default()
        })
    }

    fn state_positions(&self, st: &DecodeSession) -> Option<(usize, Option<u32>)> {
        self.note(|| "state_positions".to_string());
        Some((st.history().len(), Some(self.arm.tag())))
    }

    fn prefill_piece(&self) -> Option<usize> {
        self.note(|| "prefill_piece".to_string());
        Some(8 + self.arm.index())
    }

    fn prefill_bank_report(&self) -> Option<PrefillBankReport> {
        self.note(|| "prefill_bank_report".to_string());
        None
    }

    fn background_pending(&self) -> bool {
        self.note(|| "background_pending".to_string());
        self.state.borrow().after_emits % 2 == 1
    }

    fn next_background_wait(&self) -> Option<Duration> {
        self.note(|| "next_background_wait".to_string());
        Some(Duration::from_millis(1 + self.arm.index() as u64))
    }

    fn background_step(&mut self) {
        self.note(|| "background_step".to_string());
        self.state.borrow_mut().background_steps += 1;
    }

    fn background_step_phase(&mut self, phase: BackgroundPhase) {
        self.note(|| format!("background_step_phase {phase:?}"));
        self.state.borrow_mut().background_steps += 1;
    }

    fn background_drain(&mut self) {
        self.note(|| "background_drain".to_string());
        self.state.borrow_mut().background_steps += 1;
    }

    fn has_disk_tier(&self) -> bool {
        self.note(|| "has_disk_tier".to_string());
        self.arm.is_spec()
    }

    fn aligned_tip_checkpoint_piece(&self) -> Option<usize> {
        self.note(|| "aligned_tip_checkpoint_piece".to_string());
        Some(16 + self.arm.index())
    }

    fn prefix_lattice_piece(&self) -> Option<usize> {
        self.note(|| "prefix_lattice_piece".to_string());
        Some(32 + self.arm.index())
    }

    fn score_prefix_fed_align(&self) -> Option<usize> {
        self.note(|| "score_prefix_fed_align".to_string());
        Some(48 + self.arm.index())
    }

    fn prefix_limits(&self) -> StoreLimits {
        self.note(|| "prefix_limits".to_string());
        StoreLimits {
            roots: 1 + self.arm.index(),
            entries: 2 + self.arm.index(),
        }
    }

    fn prefix_store_active(&self) -> bool {
        self.note(|| "prefix_store_active".to_string());
        !self.arm.is_spec()
    }

    fn save_prefix(
        &mut self,
        st: &DecodeSession,
        key: &[u32],
        kind: SaveKind,
    ) -> Result<bool, EngError> {
        self.note(|| format!("save_prefix {key:?} {kind:?}"));
        if key.is_empty() {
            return Ok(false);
        }
        if key.len() > st.history().len() {
            return Err(bad("probe: key longer than the history"));
        }
        self.state.borrow_mut().saves += 1;
        Ok(true)
    }

    fn restore_prefix(
        &mut self,
        st: &mut DecodeSession,
        prompt: &[u32],
    ) -> Result<usize, EngError> {
        self.note(|| format!("restore_prefix {prompt:?}"));
        if prompt.is_empty() {
            return Ok(0);
        }
        let covered = prompt
            .iter()
            .zip(st.history())
            .take_while(|(wanted, held)| wanted == held)
            .count();
        st.apply_restored_prefix(prompt);
        self.state.borrow_mut().restores += 1;
        Ok(covered)
    }

    fn restore_prefix_under(
        &mut self,
        st: &mut DecodeSession,
        prompt: &[u32],
        tip: usize,
    ) -> Result<usize, EngError> {
        self.note(|| format!("restore_prefix_under {prompt:?} {tip}"));
        if prompt.is_empty() {
            return Ok(0);
        }
        let covered = prompt
            .iter()
            .zip(st.history())
            .take_while(|(wanted, held)| wanted == held)
            .count()
            .min(tip);
        st.apply_restored_prefix(&prompt[..tip.min(prompt.len())]);
        self.state.borrow_mut().restores += 1;
        Ok(covered)
    }

    fn prefix_catalog(&self) -> Vec<PrefixCatalogEntry> {
        self.note(|| "prefix_catalog".to_string());
        Vec::new()
    }

    fn dormant_report(&self) -> Option<DormantReport> {
        self.note(|| "dormant_report".to_string());
        None
    }

    fn moe_heat_report(&self) -> Option<MoeHeatReport> {
        self.note(|| "moe_heat_report".to_string());
        None
    }

    fn moe_evict_report(&self) -> Option<MoeEvictReport> {
        self.note(|| "moe_evict_report".to_string());
        None
    }

    fn kv_dtype_label(&self) -> Option<String> {
        self.note(|| "kv_dtype_label".to_string());
        None
    }

    fn kv_transform(&self) -> KvTransformMeta {
        self.note(|| "kv_transform".to_string());
        KvTransformMeta::default()
    }

    fn prefix_report(&self) -> Option<PrefixReport> {
        self.note(|| "prefix_report".to_string());
        None
    }

    fn session_parking_armed(&self) -> bool {
        self.note(|| "session_parking_armed".to_string());
        !self.arm.is_spec()
    }

    fn semantic_anchors_armed(&self) -> bool {
        self.note(|| "semantic_anchors_armed".to_string());
        self.arm.is_spec()
    }

    fn supports_exact_length_anchor_swap(&self) -> bool {
        self.note(|| "supports_exact_length_anchor_swap".to_string());
        self.arm.is_spec()
    }

    fn restore_prefix_exact_or_under(
        &mut self,
        st: &mut DecodeSession,
        prompt: &[u32],
    ) -> Result<usize, EngError> {
        self.note(|| format!("restore_prefix_exact_or_under {prompt:?}"));
        if prompt.is_empty() {
            return Ok(0);
        }
        let covered = prompt
            .iter()
            .zip(st.history())
            .take_while(|(wanted, held)| wanted == held)
            .count();
        st.apply_restored_prefix(prompt);
        self.state.borrow_mut().restores += 1;
        Ok(covered)
    }

    fn save_semantic_anchor(
        &mut self,
        _st: &DecodeSession,
        key: &[u32],
        kind: AnchorKind,
        cancel: &AtomicBool,
    ) -> Result<bool, EngError> {
        self.note(|| {
            format!(
                "save_semantic_anchor {key:?} {kind:?} {}",
                cancel.load(Ordering::SeqCst)
            )
        });
        if cancel.load(Ordering::SeqCst) {
            return Err(bad("probe: cancelled"));
        }
        Ok(!key.is_empty())
    }

    fn park_idle_session(
        &mut self,
        _st: &mut DecodeSession,
        reason: ParkReason,
        cancel: &AtomicBool,
    ) -> Result<(), EngError> {
        self.note(|| {
            format!(
                "park_idle_session {reason:?} {}",
                cancel.load(Ordering::SeqCst)
            )
        });
        if cancel.load(Ordering::SeqCst) {
            return Err(bad("probe: cancelled"));
        }
        Ok(())
    }

    fn session_park_telemetry_arc(&self) -> Option<Arc<SessionParkTelemetry>> {
        self.note(|| "session_park_telemetry_arc".to_string());
        None
    }

    fn resource_ledger_arc(&self) -> Option<Arc<ResourceLedger>> {
        self.note(|| "resource_ledger_arc".to_string());
        None
    }

    fn accounting_slot(&self) -> Option<crate::family::mem::accounting_report::AccountingSlot> {
        self.note(|| "accounting_slot".to_string());
        None
    }

    fn session_capacity_bounds(&self) -> Option<SessionCapacityBounds> {
        self.note(|| "session_capacity_bounds".to_string());
        Some(SessionCapacityBounds {
            total_cells: 100 + self.arm.index(),
            max_session_cells: 50 + self.arm.index(),
        })
    }

    fn set_tenant_scope(&mut self, scope: Option<&str>) {
        self.note(|| format!("set_tenant_scope {scope:?}"));
        self.state.borrow_mut().tenant = scope.map(str::to_owned);
    }

    fn coalesce_qualified_default(&self) -> bool {
        self.note(|| "coalesce_qualified_default".to_string());
        self.arm.is_spec()
    }

    // The forwarder does not forward these three. The probe overrides them so the gap is
    // observable: a call through the forwarder leaves no entry in the arm's log.
    fn layer_visit_report(&self) -> Option<LayerVisitReport> {
        self.note(|| "layer_visit_report".to_string());
        None
    }

    fn expert_placement(&self) -> Option<&ExpertPlacement> {
        self.note(|| "expert_placement".to_string());
        None
    }

    fn prefix_block_spacing(&self) -> Option<usize> {
        self.note(|| "prefix_block_spacing".to_string());
        Some(4 + self.arm.index())
    }
}

#[derive(Clone, Debug)]
enum Op {
    Prefill {
        arm: Arm,
        toks: Vec<u32>,
    },
    Decode {
        arm: Arm,
    },
    Reset {
        arm: Arm,
    },
    ResetForRequest {
        arm: Arm,
        prompt_tokens: usize,
        completion_limit: Option<u32>,
        has_prefix_boundary: bool,
    },
    Boundary {
        arm: Arm,
    },
    AfterEmit {
        arm: Arm,
    },
    CheckPrompt {
        arm: Arm,
        tokens: usize,
    },
    Score {
        arm: Arm,
        prompt: Vec<u32>,
        continuation: Vec<u32>,
        cancel: bool,
    },
    SavePrefix {
        arm: Arm,
        key: Vec<u32>,
        kind: SaveKind,
    },
    RestorePrefix {
        arm: Arm,
        prompt: Vec<u32>,
    },
    RestorePrefixUnder {
        arm: Arm,
        prompt: Vec<u32>,
        tip: usize,
    },
    RestorePrefixExactOrUnder {
        arm: Arm,
        prompt: Vec<u32>,
    },
    SaveSemanticAnchor {
        arm: Arm,
        key: Vec<u32>,
        kind: AnchorKind,
        cancel: bool,
    },
    ParkIdleSession {
        arm: Arm,
        reason: ParkReason,
        cancel: bool,
    },
    SetTenantScope {
        arm: Arm,
        scope: Option<String>,
    },
    BackgroundStep {
        arm: Arm,
    },
    BackgroundStepPhase {
        arm: Arm,
        phase: BackgroundPhase,
    },
    BackgroundDrain {
        arm: Arm,
    },
    Query {
        arm: Arm,
        which: Query,
    },
}

const OP_COUNT: usize = 19;
const OP_NAMES: [&str; OP_COUNT] = [
    "prefill",
    "decode",
    "reset",
    "reset_for_request",
    "boundary",
    "after_emit",
    "check_prompt",
    "score",
    "save_prefix",
    "restore_prefix",
    "restore_prefix_under",
    "restore_prefix_exact_or_under",
    "save_semantic_anchor",
    "park_idle_session",
    "set_tenant_scope",
    "background_step",
    "background_step_phase",
    "background_drain",
    "query",
];

impl Op {
    fn arm(&self) -> Arm {
        match *self {
            Op::Prefill { arm, .. }
            | Op::Decode { arm }
            | Op::Reset { arm }
            | Op::ResetForRequest { arm, .. }
            | Op::Boundary { arm }
            | Op::AfterEmit { arm }
            | Op::CheckPrompt { arm, .. }
            | Op::Score { arm, .. }
            | Op::SavePrefix { arm, .. }
            | Op::RestorePrefix { arm, .. }
            | Op::RestorePrefixUnder { arm, .. }
            | Op::RestorePrefixExactOrUnder { arm, .. }
            | Op::SaveSemanticAnchor { arm, .. }
            | Op::ParkIdleSession { arm, .. }
            | Op::SetTenantScope { arm, .. }
            | Op::BackgroundStep { arm }
            | Op::BackgroundStepPhase { arm, .. }
            | Op::BackgroundDrain { arm }
            | Op::Query { arm, .. } => arm,
        }
    }

    fn cancel(&self) -> bool {
        match *self {
            Op::Score { cancel, .. }
            | Op::SaveSemanticAnchor { cancel, .. }
            | Op::ParkIdleSession { cancel, .. } => cancel,
            _ => false,
        }
    }

    fn index(&self) -> usize {
        match self {
            Op::Prefill { .. } => 0,
            Op::Decode { .. } => 1,
            Op::Reset { .. } => 2,
            Op::ResetForRequest { .. } => 3,
            Op::Boundary { .. } => 4,
            Op::AfterEmit { .. } => 5,
            Op::CheckPrompt { .. } => 6,
            Op::Score { .. } => 7,
            Op::SavePrefix { .. } => 8,
            Op::RestorePrefix { .. } => 9,
            Op::RestorePrefixUnder { .. } => 10,
            Op::RestorePrefixExactOrUnder { .. } => 11,
            Op::SaveSemanticAnchor { .. } => 12,
            Op::ParkIdleSession { .. } => 13,
            Op::SetTenantScope { .. } => 14,
            Op::BackgroundStep { .. } => 15,
            Op::BackgroundStepPhase { .. } => 16,
            Op::BackgroundDrain { .. } => 17,
            Op::Query { .. } => 18,
        }
    }
}

/// The read-only answers the forwarder claims to take from the running arm.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Query {
    EnforcesOutputConstraints,
    SupportsScore,
    ResidencyDegradation,
    NumericalTerms,
    StatePositions,
    PrefillPiece,
    PrefillBankReport,
    BackgroundPending,
    NextBackgroundWait,
    HasDiskTier,
    AlignedTipCheckpointPiece,
    PrefixLatticePiece,
    ScorePrefixFedAlign,
    PrefixLimits,
    PrefixStoreActive,
    PrefixCatalog,
    DormantReport,
    MoeHeatReport,
    MoeEvictReport,
    KvDtypeLabel,
    KvTransform,
    PrefixReport,
    SessionParkingArmed,
    SemanticAnchorsArmed,
    SupportsExactLengthAnchorSwap,
    SessionParkTelemetry,
    ResourceLedger,
    AccountingSlot,
    SessionCapacityBounds,
    CoalesceQualifiedDefault,
}

const QUERY_COUNT: usize = 30;

impl Query {
    const ALL: [Query; QUERY_COUNT] = [
        Query::EnforcesOutputConstraints,
        Query::SupportsScore,
        Query::ResidencyDegradation,
        Query::NumericalTerms,
        Query::StatePositions,
        Query::PrefillPiece,
        Query::PrefillBankReport,
        Query::BackgroundPending,
        Query::NextBackgroundWait,
        Query::HasDiskTier,
        Query::AlignedTipCheckpointPiece,
        Query::PrefixLatticePiece,
        Query::ScorePrefixFedAlign,
        Query::PrefixLimits,
        Query::PrefixStoreActive,
        Query::PrefixCatalog,
        Query::DormantReport,
        Query::MoeHeatReport,
        Query::MoeEvictReport,
        Query::KvDtypeLabel,
        Query::KvTransform,
        Query::PrefixReport,
        Query::SessionParkingArmed,
        Query::SemanticAnchorsArmed,
        Query::SupportsExactLengthAnchorSwap,
        Query::SessionParkTelemetry,
        Query::ResourceLedger,
        Query::AccountingSlot,
        Query::SessionCapacityBounds,
        Query::CoalesceQualifiedDefault,
    ];

    fn index(self) -> usize {
        self as usize
    }

    fn method(self) -> &'static str {
        match self {
            Query::EnforcesOutputConstraints => "enforces_output_constraints",
            Query::SupportsScore => "supports_score",
            Query::ResidencyDegradation => "residency_degradation",
            Query::NumericalTerms => "numerical_terms",
            Query::StatePositions => "state_positions",
            Query::PrefillPiece => "prefill_piece",
            Query::PrefillBankReport => "prefill_bank_report",
            Query::BackgroundPending => "background_pending",
            Query::NextBackgroundWait => "next_background_wait",
            Query::HasDiskTier => "has_disk_tier",
            Query::AlignedTipCheckpointPiece => "aligned_tip_checkpoint_piece",
            Query::PrefixLatticePiece => "prefix_lattice_piece",
            Query::ScorePrefixFedAlign => "score_prefix_fed_align",
            Query::PrefixLimits => "prefix_limits",
            Query::PrefixStoreActive => "prefix_store_active",
            Query::PrefixCatalog => "prefix_catalog",
            Query::DormantReport => "dormant_report",
            Query::MoeHeatReport => "moe_heat_report",
            Query::MoeEvictReport => "moe_evict_report",
            Query::KvDtypeLabel => "kv_dtype_label",
            Query::KvTransform => "kv_transform",
            Query::PrefixReport => "prefix_report",
            Query::SessionParkingArmed => "session_parking_armed",
            Query::SemanticAnchorsArmed => "semantic_anchors_armed",
            Query::SupportsExactLengthAnchorSwap => "supports_exact_length_anchor_swap",
            Query::SessionParkTelemetry => "session_park_telemetry_arc",
            Query::ResourceLedger => "resource_ledger_arc",
            Query::AccountingSlot => "accounting_slot",
            Query::SessionCapacityBounds => "session_capacity_bounds",
            Query::CoalesceQualifiedDefault => "coalesce_qualified_default",
        }
    }
}

fn arm_strategy() -> impl Strategy<Value = Arm> {
    prop_oneof![Just(Arm::Plain), Just(Arm::Spec)]
}

fn toks_strategy() -> impl Strategy<Value = Vec<u32>> {
    prop::collection::vec(0u32..64, 0..=10)
}

fn scope_strategy() -> impl Strategy<Value = Option<String>> {
    prop::option::of(prop::collection::vec(0u8..3, 1..=3).prop_map(|bytes| {
        bytes
            .into_iter()
            .map(|byte| (b'a' + byte) as char)
            .collect::<String>()
    }))
}

fn save_kind_strategy() -> impl Strategy<Value = SaveKind> {
    prop_oneof![
        Just(SaveKind::Root),
        Just(SaveKind::Periodic),
        Just(SaveKind::Tip)
    ]
}

fn anchor_kind_strategy() -> impl Strategy<Value = AnchorKind> {
    prop_oneof![
        Just(AnchorKind::Root),
        Just(AnchorKind::TurnPreThink),
        Just(AnchorKind::PostDecode)
    ]
}

fn park_reason_strategy() -> impl Strategy<Value = ParkReason> {
    prop_oneof![
        Just(ParkReason::IdleTurnEnd),
        Just(ParkReason::Cancelled),
        Just(ParkReason::MemoryPressure),
        Just(ParkReason::SeedIdle)
    ]
}

fn phase_strategy() -> impl Strategy<Value = BackgroundPhase> {
    prop_oneof![
        Just(BackgroundPhase::Decode),
        Just(BackgroundPhase::Prefill),
        Just(BackgroundPhase::Idle)
    ]
}

fn query_strategy() -> impl Strategy<Value = Query> {
    (0usize..QUERY_COUNT).prop_map(|index| Query::ALL[index])
}

fn op_strategy() -> impl Strategy<Value = Op> {
    prop_oneof![
        10 => (arm_strategy(), toks_strategy()).prop_map(|(arm, toks)| Op::Prefill { arm, toks }),
        8 => arm_strategy().prop_map(|arm| Op::Decode { arm }),
        3 => arm_strategy().prop_map(|arm| Op::Reset { arm }),
        3 => (arm_strategy(), 0usize..80, proptest::option::of(0u32..8), any::<bool>()).prop_map(
            |(arm, prompt_tokens, completion_limit, has_prefix_boundary)| Op::ResetForRequest {
                arm,
                prompt_tokens,
                completion_limit,
                has_prefix_boundary,
            }
        ),
        3 => arm_strategy().prop_map(|arm| Op::Boundary { arm }),
        3 => arm_strategy().prop_map(|arm| Op::AfterEmit { arm }),
        2 => (arm_strategy(), 0usize..80).prop_map(|(arm, tokens)| Op::CheckPrompt { arm, tokens }),
        2 => (arm_strategy(), toks_strategy(), toks_strategy(), any::<bool>()).prop_map(
            |(arm, prompt, continuation, cancel)| Op::Score { arm, prompt, continuation, cancel }
        ),
        3 => (arm_strategy(), toks_strategy(), save_kind_strategy())
            .prop_map(|(arm, key, kind)| Op::SavePrefix { arm, key, kind }),
        3 => (arm_strategy(), toks_strategy())
            .prop_map(|(arm, prompt)| Op::RestorePrefix { arm, prompt }),
        2 => (arm_strategy(), toks_strategy(), 0usize..12).prop_map(|(arm, prompt, tip)| {
            Op::RestorePrefixUnder { arm, prompt, tip }
        }),
        2 => (arm_strategy(), toks_strategy())
            .prop_map(|(arm, prompt)| Op::RestorePrefixExactOrUnder { arm, prompt }),
        2 => (arm_strategy(), toks_strategy(), anchor_kind_strategy(), any::<bool>()).prop_map(
            |(arm, key, kind, cancel)| Op::SaveSemanticAnchor { arm, key, kind, cancel }
        ),
        2 => (arm_strategy(), park_reason_strategy(), any::<bool>())
            .prop_map(|(arm, reason, cancel)| Op::ParkIdleSession { arm, reason, cancel }),
        2 => (arm_strategy(), scope_strategy())
            .prop_map(|(arm, scope)| Op::SetTenantScope { arm, scope }),
        1 => arm_strategy().prop_map(|arm| Op::BackgroundStep { arm }),
        1 => (arm_strategy(), phase_strategy())
            .prop_map(|(arm, phase)| Op::BackgroundStepPhase { arm, phase }),
        1 => arm_strategy().prop_map(|arm| Op::BackgroundDrain { arm }),
        12 => (arm_strategy(), query_strategy()).prop_map(|(arm, which)| Op::Query { arm, which }),
    ]
}

/// The operations a mutant forwarder delegates, so a routing defect is the only difference.
fn core_op_strategy() -> impl Strategy<Value = Op> {
    prop_oneof![
        6 => (arm_strategy(), toks_strategy()).prop_map(|(arm, toks)| Op::Prefill { arm, toks }),
        5 => arm_strategy().prop_map(|arm| Op::Decode { arm }),
        2 => arm_strategy().prop_map(|arm| Op::Reset { arm }),
        3 => arm_strategy().prop_map(|arm| Op::Boundary { arm }),
    ]
}

fn refused(message: &str) -> String {
    format!("Err(BadRequest({message:?}))")
}

/// The reference: what the arm's contract says each call does and answers, kept apart from
/// the probe's own code.
#[derive(Debug, Default)]
struct RefState {
    log: Vec<String>,
    history: Vec<u32>,
    resets: u32,
    boundaries: u32,
    after_emits: u32,
    saves: u32,
    restores: u32,
    decodes: u32,
    background_steps: u32,
    tenant: Option<String>,
}

impl RefState {
    /// The covered length of `prompt` in the held history: the longest shared head.
    fn covered(&self, prompt: &[u32]) -> usize {
        let mut index = 0;
        while index < prompt.len() && index < self.history.len() {
            if prompt[index] != self.history[index] {
                break;
            }
            index += 1;
        }
        index
    }

    /// Applies `op` to the reference and returns the answer the arm must give.
    fn expect(&mut self, arm: Arm, op: &Op) -> String {
        let index = arm.index();
        let tag = arm.tag();
        match op {
            Op::Prefill { toks, .. } => {
                self.log.push(format!("prefill {toks:?}"));
                if toks.is_empty() {
                    return refused("probe: empty prefill chunk");
                }
                if self.history.len() + toks.len() > CAP {
                    return refused("probe: prompt too long");
                }
                for token in toks {
                    self.history.push(*token);
                }
                "Ok(())".to_string()
            }
            Op::Decode { .. } => {
                self.log.push("decode".to_string());
                self.decodes += 1;
                let len = self.history.len();
                if len == 0 {
                    return refused("probe: decode before prefill");
                }
                if len >= CAP {
                    return refused("probe: context full");
                }
                let token = (len as u32 * 7 + tag) % 997;
                self.history.push(token);
                format!("Ok(tokens=[{token}] text=\"\" finish=None)")
            }
            Op::Reset { .. } => {
                self.log.push("reset".to_string());
                self.resets += 1;
                self.history.clear();
                "Ok(())".to_string()
            }
            Op::ResetForRequest {
                prompt_tokens,
                completion_limit,
                has_prefix_boundary,
                ..
            } => {
                self.log.push(format!(
                    "reset_for_request {prompt_tokens} {completion_limit:?} {has_prefix_boundary}"
                ));
                self.resets += 1;
                self.history.clear();
                "Ok(())".to_string()
            }
            Op::Boundary { .. } => {
                self.log.push("boundary".to_string());
                self.boundaries += 1;
                "()".to_string()
            }
            Op::AfterEmit { .. } => {
                self.log.push("after_emit".to_string());
                self.after_emits += 1;
                "Ok(())".to_string()
            }
            Op::CheckPrompt { tokens, .. } => {
                self.log.push(format!("check_prompt {tokens}"));
                if *tokens > CAP {
                    return refused("probe: prompt too long");
                }
                "Ok(())".to_string()
            }
            Op::Score {
                prompt,
                continuation,
                cancel,
                ..
            } => {
                self.log
                    .push(format!("score {prompt:?} {continuation:?} {cancel}"));
                if *cancel {
                    return refused("probe: cancelled");
                }
                if continuation.is_empty() {
                    return refused("probe: empty continuation");
                }
                format!(
                    "Ok(prompt_tokens={} continuation_tokens={} nll={:?})",
                    prompt.len(),
                    continuation.len(),
                    Some(f64::from(tag))
                )
            }
            Op::SavePrefix { key, kind, .. } => {
                self.log.push(format!("save_prefix {key:?} {kind:?}"));
                if key.is_empty() {
                    return "Ok(false)".to_string();
                }
                if key.len() > self.history.len() {
                    return refused("probe: key longer than the history");
                }
                self.saves += 1;
                "Ok(true)".to_string()
            }
            Op::RestorePrefix { prompt, .. } => {
                self.log.push(format!("restore_prefix {prompt:?}"));
                if prompt.is_empty() {
                    return "Ok(0)".to_string();
                }
                let covered = self.covered(prompt);
                self.history = prompt.clone();
                self.restores += 1;
                format!("Ok({covered})")
            }
            Op::RestorePrefixUnder { prompt, tip, .. } => {
                self.log
                    .push(format!("restore_prefix_under {prompt:?} {tip}"));
                if prompt.is_empty() {
                    return "Ok(0)".to_string();
                }
                let covered = self.covered(prompt).min(*tip);
                let kept = (*tip).min(prompt.len());
                if kept > 0 {
                    self.history = prompt[..kept].to_vec();
                }
                self.restores += 1;
                format!("Ok({covered})")
            }
            Op::RestorePrefixExactOrUnder { prompt, .. } => {
                self.log
                    .push(format!("restore_prefix_exact_or_under {prompt:?}"));
                if prompt.is_empty() {
                    return "Ok(0)".to_string();
                }
                let covered = self.covered(prompt);
                self.history = prompt.clone();
                self.restores += 1;
                format!("Ok({covered})")
            }
            Op::SaveSemanticAnchor {
                key, kind, cancel, ..
            } => {
                self.log
                    .push(format!("save_semantic_anchor {key:?} {kind:?} {cancel}"));
                if *cancel {
                    return refused("probe: cancelled");
                }
                format!("Ok({})", !key.is_empty())
            }
            Op::ParkIdleSession { reason, cancel, .. } => {
                self.log
                    .push(format!("park_idle_session {reason:?} {cancel}"));
                if *cancel {
                    return refused("probe: cancelled");
                }
                "Ok(())".to_string()
            }
            Op::SetTenantScope { scope, .. } => {
                self.log.push(format!("set_tenant_scope {scope:?}"));
                self.tenant = scope.clone();
                "()".to_string()
            }
            Op::BackgroundStep { .. } => {
                self.log.push("background_step".to_string());
                self.background_steps += 1;
                "()".to_string()
            }
            Op::BackgroundStepPhase { phase, .. } => {
                self.log.push(format!("background_step_phase {phase:?}"));
                self.background_steps += 1;
                "()".to_string()
            }
            Op::BackgroundDrain { .. } => {
                self.log.push("background_drain".to_string());
                self.background_steps += 1;
                "()".to_string()
            }
            Op::Query { which, .. } => {
                self.log.push(which.method().to_string());
                match which {
                    Query::EnforcesOutputConstraints => format!("{}", !arm.is_spec()),
                    Query::SupportsScore => format!("{}", arm.is_spec()),
                    Query::ResidencyDegradation => {
                        format!("Some({:?})", format!("probe-{}", arm.name()))
                    }
                    Query::NumericalTerms => {
                        format!(
                            "Some({:?})",
                            crate::family::execution_identity::NumericalTerms {
                                weights: Some(format!("probe-{}", arm.name())),
                                ..Default::default()
                            }
                        )
                    }
                    Query::StatePositions => {
                        format!("Some(({}, Some({tag})))", self.history.len())
                    }
                    Query::PrefillPiece => format!("Some({})", 8 + index),
                    Query::PrefillBankReport => "None".to_string(),
                    Query::BackgroundPending => format!("{}", self.after_emits % 2 == 1),
                    Query::NextBackgroundWait => {
                        format!("Some({:?})", Duration::from_millis(1 + index as u64))
                    }
                    Query::HasDiskTier => format!("{}", arm.is_spec()),
                    Query::AlignedTipCheckpointPiece => format!("Some({})", 16 + index),
                    Query::PrefixLatticePiece => format!("Some({})", 32 + index),
                    Query::ScorePrefixFedAlign => format!("Some({})", 48 + index),
                    Query::PrefixLimits => format!(
                        "{:?}",
                        StoreLimits {
                            roots: 1 + index,
                            entries: 2 + index,
                        }
                    ),
                    Query::PrefixStoreActive => format!("{}", !arm.is_spec()),
                    Query::PrefixCatalog => "[]".to_string(),
                    Query::DormantReport
                    | Query::MoeHeatReport
                    | Query::MoeEvictReport
                    | Query::KvDtypeLabel
                    | Query::PrefixReport
                    | Query::SessionParkTelemetry
                    | Query::ResourceLedger
                    | Query::AccountingSlot => "None".to_string(),
                    Query::KvTransform => format!("{:?}", KvTransformMeta::default()),
                    Query::SessionParkingArmed => format!("{}", !arm.is_spec()),
                    Query::SemanticAnchorsArmed => format!("{}", arm.is_spec()),
                    Query::SupportsExactLengthAnchorSwap => format!("{}", arm.is_spec()),
                    Query::SessionCapacityBounds => format!(
                        "Some({:?})",
                        SessionCapacityBounds {
                            total_cells: 100 + index,
                            max_session_cells: 50 + index,
                        }
                    ),
                    Query::CoalesceQualifiedDefault => format!("{}", arm.is_spec()),
                }
            }
        }
    }
}

fn shown_batch(result: &Result<DecodeBatch, EngError>) -> String {
    match result {
        Ok(batch) => format!(
            "Ok(tokens={:?} text={:?} finish={:?})",
            batch.tokens, batch.text, batch.finish
        ),
        Err(error) => format!("Err({error:?})"),
    }
}

fn shown_score(result: &Result<ScoreOutput, EngError>) -> String {
    match result {
        Ok(output) => format!(
            "Ok(prompt_tokens={} continuation_tokens={} nll={:?})",
            output.prompt_tokens, output.continuation_tokens, output.nll
        ),
        Err(error) => format!("Err({error:?})"),
    }
}

/// The same call on the arm behind the forwarder and on the direct arm.
macro_rules! both {
    ($world:ident, $index:ident, |$ex:ident, $st:ident| $call:expr) => {{
        let $ex = &mut $world.forward[$index];
        let $st = &mut $world.sessions[$index];
        let forwarded = $call;
        let $ex = &mut $world.twin[$index];
        let $st = &mut $world.twin_sessions[$index];
        let direct = $call;
        (forwarded, direct)
    }};
}

/// The same read-only question on the arm behind the forwarder and on the direct arm.
macro_rules! ask {
    ($f:ident, $d:ident, $method:ident $(, $arg:expr)*) => {
        (
            format!("{:?}", $f.$method($($arg),*)),
            format!("{:?}", $d.$method($($arg),*)),
        )
    };
}

/// Two forwarder slots, each beside the same arm answering directly and beside the reference.
struct ForwardWorld<F> {
    forward: [F; 2],
    inner: [Rc<RefCell<ProbeState>>; 2],
    twin: [Probe; 2],
    direct: [Rc<RefCell<ProbeState>>; 2],
    reference: [RefState; 2],
    sessions: [DecodeSession; 2],
    twin_sessions: [DecodeSession; 2],
    generations: [GenerationState; 2],
    twin_generations: [GenerationState; 2],
    last: Option<(usize, String, String, String)>,
}

impl<F: ExecutorOps<Session = DecodeSession>> ForwardWorld<F> {
    fn new(build: impl Fn(Arm, Probe) -> F, inner_defect: Defect, twin_defect: Defect) -> Self {
        let (plain, plain_state) = Probe::new(Arm::Plain, inner_defect);
        let (spec, spec_state) = Probe::new(Arm::Spec, inner_defect);
        let (twin_plain, twin_plain_state) = Probe::new(Arm::Plain, twin_defect);
        let (twin_spec, twin_spec_state) = Probe::new(Arm::Spec, twin_defect);
        let tokenizer = Tokenizer::from_bytes(TOKENIZER_JSON.as_bytes()).expect("parse tokenizer");
        let generation = || GenerationState::new(IncrementalDecoder::new(&tokenizer));
        Self {
            forward: [build(Arm::Plain, plain), build(Arm::Spec, spec)],
            inner: [plain_state, spec_state],
            twin: [twin_plain, twin_spec],
            direct: [twin_plain_state, twin_spec_state],
            reference: [RefState::default(), RefState::default()],
            sessions: [DecodeSession::default(), DecodeSession::default()],
            twin_sessions: [DecodeSession::default(), DecodeSession::default()],
            generations: [generation(), generation()],
            twin_generations: [generation(), generation()],
            last: None,
        }
    }
}

impl<F: ExecutorOps<Session = DecodeSession>> SequenceModel for ForwardWorld<F> {
    type Op = Op;

    fn apply(&mut self, op: &Op) -> Result<(), String> {
        let arm = op.arm();
        let index = arm.index();
        let cancel = AtomicBool::new(op.cancel());
        let (forwarded, direct) = match op {
            Op::Prefill { toks, .. } => {
                both!(self, index, |ex, st| shown(&ex.prefill(st, toks)))
            }
            Op::Decode { .. } => {
                let forward = self.forward[index]
                    .decode(&mut self.sessions[index], &mut self.generations[index]);
                let direct = self.twin[index].decode(
                    &mut self.twin_sessions[index],
                    &mut self.twin_generations[index],
                );
                (shown_batch(&forward), shown_batch(&direct))
            }
            Op::Reset { .. } => both!(self, index, |ex, st| shown(&ex.reset(st))),
            Op::ResetForRequest {
                prompt_tokens,
                completion_limit,
                has_prefix_boundary,
                ..
            } => both!(self, index, |ex, st| shown(&ex.reset_for_request(
                st,
                *prompt_tokens,
                *completion_limit,
                *has_prefix_boundary
            ))),
            Op::Boundary { .. } => both!(self, index, |ex, st| format!("{:?}", ex.boundary(st))),
            Op::AfterEmit { .. } => both!(self, index, |ex, _st| shown(&ex.after_emit())),
            Op::CheckPrompt { tokens, .. } => {
                let forward = self.forward[index].check_prompt(*tokens);
                let direct = self.twin[index].check_prompt(*tokens);
                (shown(&forward), shown(&direct))
            }
            Op::Score {
                prompt,
                continuation,
                ..
            } => {
                let request = ScoreRequest {
                    prompt: prompt.clone(),
                    continuation: continuation.clone(),
                    top_n: 0,
                    include_prompt_logprobs: false,
                };
                let forward =
                    self.forward[index].score(&mut self.sessions[index], &request, &cancel);
                let direct =
                    self.twin[index].score(&mut self.twin_sessions[index], &request, &cancel);
                (shown_score(&forward), shown_score(&direct))
            }
            Op::SavePrefix { key, kind, .. } => {
                both!(self, index, |ex, st| shown(&ex.save_prefix(st, key, *kind)))
            }
            Op::RestorePrefix { prompt, .. } => {
                both!(self, index, |ex, st| shown(&ex.restore_prefix(st, prompt)))
            }
            Op::RestorePrefixUnder { prompt, tip, .. } => {
                both!(self, index, |ex, st| shown(
                    &ex.restore_prefix_under(st, prompt, *tip)
                ))
            }
            Op::RestorePrefixExactOrUnder { prompt, .. } => {
                both!(self, index, |ex, st| shown(
                    &ex.restore_prefix_exact_or_under(st, prompt)
                ))
            }
            Op::SaveSemanticAnchor { key, kind, .. } => {
                both!(self, index, |ex, st| shown(
                    &ex.save_semantic_anchor(st, key, *kind, &cancel)
                ))
            }
            Op::ParkIdleSession { reason, .. } => {
                both!(self, index, |ex, st| shown(
                    &ex.park_idle_session(st, *reason, &cancel)
                ))
            }
            Op::SetTenantScope { scope, .. } => both!(self, index, |ex, _st| format!(
                "{:?}",
                ex.set_tenant_scope(scope.as_deref())
            )),
            Op::BackgroundStep { .. } => {
                both!(self, index, |ex, _st| format!("{:?}", ex.background_step()))
            }
            Op::BackgroundStepPhase { phase, .. } => both!(self, index, |ex, _st| format!(
                "{:?}",
                ex.background_step_phase(*phase)
            )),
            Op::BackgroundDrain { .. } => {
                both!(self, index, |ex, _st| format!(
                    "{:?}",
                    ex.background_drain()
                ))
            }
            Op::Query { which, .. } => {
                let f = &self.forward[index];
                let d = &self.twin[index];
                let session = &self.sessions[index];
                let twin_session = &self.twin_sessions[index];
                match which {
                    Query::EnforcesOutputConstraints => {
                        ask!(f, d, enforces_output_constraints)
                    }
                    Query::SupportsScore => ask!(f, d, supports_score),
                    Query::ResidencyDegradation => ask!(f, d, residency_degradation),
                    Query::NumericalTerms => ask!(f, d, numerical_terms),
                    Query::StatePositions => (
                        format!("{:?}", f.state_positions(session)),
                        format!("{:?}", d.state_positions(twin_session)),
                    ),
                    Query::PrefillPiece => ask!(f, d, prefill_piece),
                    Query::PrefillBankReport => (
                        presence(&f.prefill_bank_report()),
                        presence(&d.prefill_bank_report()),
                    ),
                    Query::BackgroundPending => ask!(f, d, background_pending),
                    Query::NextBackgroundWait => ask!(f, d, next_background_wait),
                    Query::HasDiskTier => ask!(f, d, has_disk_tier),
                    Query::AlignedTipCheckpointPiece => ask!(f, d, aligned_tip_checkpoint_piece),
                    Query::PrefixLatticePiece => ask!(f, d, prefix_lattice_piece),
                    Query::ScorePrefixFedAlign => ask!(f, d, score_prefix_fed_align),
                    Query::PrefixLimits => ask!(f, d, prefix_limits),
                    Query::PrefixStoreActive => ask!(f, d, prefix_store_active),
                    Query::PrefixCatalog => ask!(f, d, prefix_catalog),
                    Query::DormantReport => {
                        (presence(&f.dormant_report()), presence(&d.dormant_report()))
                    }
                    Query::MoeHeatReport => (
                        presence(&f.moe_heat_report()),
                        presence(&d.moe_heat_report()),
                    ),
                    Query::MoeEvictReport => (
                        presence(&f.moe_evict_report()),
                        presence(&d.moe_evict_report()),
                    ),
                    Query::KvDtypeLabel => ask!(f, d, kv_dtype_label),
                    Query::KvTransform => ask!(f, d, kv_transform),
                    Query::PrefixReport => {
                        (presence(&f.prefix_report()), presence(&d.prefix_report()))
                    }
                    Query::SessionParkingArmed => ask!(f, d, session_parking_armed),
                    Query::SemanticAnchorsArmed => ask!(f, d, semantic_anchors_armed),
                    Query::SupportsExactLengthAnchorSwap => {
                        ask!(f, d, supports_exact_length_anchor_swap)
                    }
                    Query::SessionParkTelemetry => (
                        presence(&f.session_park_telemetry_arc()),
                        presence(&d.session_park_telemetry_arc()),
                    ),
                    Query::ResourceLedger => (
                        presence(&f.resource_ledger_arc()),
                        presence(&d.resource_ledger_arc()),
                    ),
                    Query::AccountingSlot => (
                        presence(&f.accounting_slot()),
                        presence(&d.accounting_slot()),
                    ),
                    Query::SessionCapacityBounds => ask!(f, d, session_capacity_bounds),
                    Query::CoalesceQualifiedDefault => ask!(f, d, coalesce_qualified_default),
                }
            }
        };
        let expected = self.reference[index].expect(arm, op);
        self.last = Some((index, forwarded, direct, expected));
        Ok(())
    }

    fn check(&self) -> Result<(), String> {
        // An empty sequence has nothing to compare: the world is still in its initial state.
        let Some((index, forwarded, direct, expected)) = self.last.as_ref() else {
            return Ok(());
        };
        let index = *index;
        if forwarded != direct {
            return Err(format!(
                "the forwarder answered {forwarded} where the arm answers {direct}"
            ));
        }
        if direct != expected {
            return Err(format!(
                "the arm answered {direct} where the reference expects {expected}"
            ));
        }
        let inner = self.inner[index].borrow();
        let direct_state = self.direct[index].borrow();
        let reference = &self.reference[index];
        if inner.log != direct_state.log {
            return Err(format!(
                "the arm behind the forwarder received {:?}; the direct arm received {:?}",
                inner.log, direct_state.log
            ));
        }
        if direct_state.log != reference.log {
            return Err(format!(
                "the direct arm received {:?}; the reference expects {:?}",
                direct_state.log, reference.log
            ));
        }
        let counters = |state: &ProbeState| {
            (
                state.resets,
                state.boundaries,
                state.after_emits,
                state.saves,
                state.restores,
                state.decodes,
                state.background_steps,
                state.tenant.clone(),
            )
        };
        let expected_counters = (
            reference.resets,
            reference.boundaries,
            reference.after_emits,
            reference.saves,
            reference.restores,
            reference.decodes,
            reference.background_steps,
            reference.tenant.clone(),
        );
        if counters(&inner) != counters(&direct_state) {
            return Err(format!(
                "the arm behind the forwarder holds {:?}; the direct arm holds {:?}",
                counters(&inner),
                counters(&direct_state)
            ));
        }
        if counters(&direct_state) != expected_counters {
            return Err(format!(
                "the direct arm holds {:?}; the reference expects {:?}",
                counters(&direct_state),
                expected_counters
            ));
        }
        let forwarded_history = self.forward[index].history(&self.sessions[index]);
        let direct_history = self.twin[index].history(&self.twin_sessions[index]);
        if forwarded_history != direct_history {
            return Err(format!(
                "the forwarder shows history {forwarded_history:?} where the arm shows {direct_history:?}"
            ));
        }
        if direct_history != reference.history.as_slice() {
            return Err(format!(
                "the arm's history {direct_history:?} differs from the reference history {:?}",
                reference.history
            ));
        }
        Ok(())
    }
}

/// A routing defect in a forwarder, for the negative controls only.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Routing {
    Correct,
    /// `boundary` never reaches the arm.
    BoundaryDropped,
    /// `decode` reaches the arm twice.
    DecodeDuplicated,
}

struct Mutant {
    inner: EitherExecutor<Probe, Probe>,
    routing: Routing,
}

impl ExecutorOps for Mutant {
    type Session = DecodeSession;

    fn history<'s>(&self, st: &'s DecodeSession) -> &'s [u32] {
        self.inner.history(st)
    }

    fn reset(&mut self, st: &mut DecodeSession) -> Result<(), EngError> {
        self.inner.reset(st)
    }

    fn prefill(&mut self, st: &mut DecodeSession, toks: &[u32]) -> Result<(), EngError> {
        self.inner.prefill(st, toks)
    }

    fn decode(
        &mut self,
        st: &mut DecodeSession,
        generation: &mut GenerationState,
    ) -> Result<DecodeBatch, EngError> {
        let first = self.inner.decode(st, generation)?;
        if self.routing == Routing::DecodeDuplicated {
            let _ = self.inner.decode(st, generation);
        }
        Ok(first)
    }

    fn boundary(&mut self, st: &mut DecodeSession) {
        if self.routing != Routing::BoundaryDropped {
            self.inner.boundary(st);
        }
    }
}

fn production_world() -> ForwardWorld<EitherExecutor<Probe, Probe>> {
    production_world_with(Defect::None, Defect::None)
}

fn production_world_with(
    inner: Defect,
    twin: Defect,
) -> ForwardWorld<EitherExecutor<Probe, Probe>> {
    ForwardWorld::new(
        |arm, probe| match arm {
            Arm::Plain => EitherExecutor::Plain(probe),
            Arm::Spec => EitherExecutor::Spec(probe),
        },
        inner,
        twin,
    )
}

fn mutant_world(routing: Routing) -> ForwardWorld<Mutant> {
    ForwardWorld::new(
        |arm, probe| Mutant {
            inner: match arm {
                Arm::Plain => EitherExecutor::Plain(probe),
                Arm::Spec => EitherExecutor::Spec(probe),
            },
            routing,
        },
        Defect::None,
        Defect::None,
    )
}

struct CampaignOutcome {
    coverage: [u64; OP_COUNT],
    queries: [u64; QUERY_COUNT],
    digest: String,
}

fn run_campaign_with_seed(name: &'static str, cases: u32, seed: u64) -> CampaignOutcome {
    let started = started();
    let config = Config {
        cases,
        rng_seed: RngSeed::Fixed(seed),
        failure_persistence: None,
        max_shrink_iters: 4096,
        ..Config::default()
    };
    let mut runner = TestRunner::new(config);
    let coverage = Cell::new([0u64; OP_COUNT]);
    let queries = Cell::new([0u64; QUERY_COUNT]);
    let digest = RefCell::new(SequenceDigest::new());
    let result = runner.run(&prop::collection::vec(op_strategy(), 0..=40), |ops| {
        for op in &ops {
            let mut counts = coverage.get();
            counts[op.index()] += 1;
            coverage.set(counts);
            if let Op::Query { which, .. } = op {
                let mut asked = queries.get();
                asked[which.index()] += 1;
                queries.set(asked);
            }
        }
        digest.borrow_mut().add(&ops);
        let mut world = production_world();
        match run_sequence(&mut world, &ops) {
            Ok(()) => Ok(()),
            Err(reason) => Err(TestCaseError::fail(reason)),
        }
    });
    let elapsed = started.elapsed();
    let counts = coverage.get();
    let asked = queries.get();
    let digest = digest.into_inner().finish();
    let run = PropertyRun {
        name,
        seed,
        cases,
        elapsed,
        coverage: OP_NAMES
            .iter()
            .zip(counts.iter())
            .map(|(name, count)| (*name, *count))
            .collect(),
        transitions: Vec::new(),
        categories: Query::ALL
            .iter()
            .zip(asked.iter())
            .map(|(which, count)| (which.method().to_string(), *count))
            .collect(),
        rejections: Vec::new(),
        sequence_digest: digest.clone(),
        shrink: None,
        result: if result.is_ok() { "ok" } else { "fail" },
    };
    run.finish();
    match result {
        Ok(()) => CampaignOutcome {
            coverage: counts,
            queries: asked,
            digest,
        },
        Err(TestError::Abort(reason)) => panic!("property {name} aborted: {reason}"),
        Err(TestError::Fail(reason, minimal)) => {
            let shrunk = ddmin(&minimal, |candidate| {
                let mut world = production_world();
                run_sequence(&mut world, candidate).is_err()
            });
            let still_fails = {
                let mut world = production_world();
                run_sequence(&mut world, &shrunk.value).err()
            };
            panic!(
                "property {name} failed: {reason}\nproptest minimal: {minimal:#?}\n\
                 ddmin minimal ({} attempts): {:?}\nstill fails: {still_fails:?}\n\
                 digest: {digest}\n{}",
                shrunk.attempts,
                shrunk.value,
                replay_hint(name, seed, &shrunk.value)
            );
        }
    }
}

fn assert_everything_generated(outcome: &CampaignOutcome) {
    for (index, name) in OP_NAMES.iter().enumerate() {
        assert!(
            outcome.coverage[index] > 0,
            "operation {name} was never generated"
        );
    }
    for which in Query::ALL {
        assert!(
            outcome.queries[which.index()] > 0,
            "question {} was never generated",
            which.method()
        );
    }
}

#[test]
fn forwarded_arms_answer_exactly_as_the_direct_arms() {
    let outcome = run_campaign_with_seed(
        "executor_forwarding.bounded",
        bounded_cases(),
        seed_for("executor_forwarding.bounded"),
    );
    assert_everything_generated(&outcome);
}

#[test]
fn extended_forwarding_campaign_is_opt_in() {
    if std::env::var_os("FIFI_PROPERTY_EXTENDED").is_none() {
        return;
    }
    let outcome = run_campaign_with_seed(
        "executor_forwarding.extended",
        extended_cases(),
        seed_for("executor_forwarding.extended"),
    );
    assert_everything_generated(&outcome);
}

#[test]
fn fixed_seed_replay_reproduces_operation_digest() {
    let outcome = run_campaign_with_seed("executor_forwarding.bounded", 256, 1);
    assert_eq!(
        outcome.digest, "6bdc708f63e2c6bf15a7ad9b853b74725a947bd1f5e8bd07fed1dac13c0d52bf",
        "a fixed seed must reproduce the exact generated operation-sequence digest"
    );
}

#[test]
fn rotating_seed_exploration_is_opt_in() {
    let count = rotating_seed_count();
    if count == 0 {
        return;
    }
    for index in 0..u64::from(count) {
        let name = "executor_forwarding.rotating";
        let outcome = run_campaign_with_seed(name, bounded_cases(), rotating_seed(name, index));
        assert_everything_generated(&outcome);
    }
}

/// The methods of the contract `EitherExecutor` forwards. `history` is compared after every
/// operation. The other 48 are the 18 mutating operations and the 30 questions above.
const FORWARDED: usize = 49;

/// The methods of the contract `EitherExecutor` does not forward: the wrapper answers the
/// trait default for them whatever the running arm overrides.
const NOT_FORWARDED: [&str; 25] = [
    "max_seqs",
    "new_session",
    "decode_window",
    "can_admit_session",
    "eviction_frees_session_memory",
    "batch_policy",
    "prompt_rows_per_tick",
    "prefill_for_decode",
    "try_prefill_pair",
    "request_prefill_piece",
    "mlx_execution_plan",
    "expert_placement",
    "prefix_block_spacing",
    "layer_visit_report",
    "evict_one_prefix_entry",
    "restored_anchor_of",
    "restore_candidate",
    "start_async_disk_promote",
    "poll_async_disk_promotes",
    "cancel_async_disk_promote_id",
    "cancel_async_disk_promote",
    "begin_async_h2d_restore",
    "step_async_h2d_restore",
    "abort_async_h2d_restore",
    "pool_prompt_ceiling",
];

/// The two production arms (`SerialDecode`, `SpeculativeDecode`) override these methods,
/// and the forwarder does not forward them. Through the wrapper, those answers therefore
/// fall back to the trait default. No production caller observes a difference today because
/// both arms answer the default on the wrapped serve paths. The gap is latent, not active.
const LATENT_GAPS: [&str; 2] = ["expert_placement", "layer_visit_report"];

fn directed_mutations(arm: Arm) -> Vec<Op> {
    vec![
        Op::Prefill {
            arm,
            toks: vec![1, 2],
        },
        Op::Decode { arm },
        Op::Reset { arm },
        Op::ResetForRequest {
            arm,
            prompt_tokens: 3,
            completion_limit: Some(2),
            has_prefix_boundary: true,
        },
        Op::Boundary { arm },
        Op::AfterEmit { arm },
        Op::CheckPrompt { arm, tokens: 4 },
        Op::Score {
            arm,
            prompt: vec![1],
            continuation: vec![2],
            cancel: false,
        },
        Op::SavePrefix {
            arm,
            key: vec![1],
            kind: SaveKind::Tip,
        },
        Op::RestorePrefix {
            arm,
            prompt: vec![1, 2],
        },
        Op::RestorePrefixUnder {
            arm,
            prompt: vec![1, 2],
            tip: 1,
        },
        Op::RestorePrefixExactOrUnder {
            arm,
            prompt: vec![1, 2],
        },
        Op::SaveSemanticAnchor {
            arm,
            key: vec![1],
            kind: AnchorKind::Root,
            cancel: false,
        },
        Op::ParkIdleSession {
            arm,
            reason: ParkReason::IdleTurnEnd,
            cancel: false,
        },
        Op::SetTenantScope {
            arm,
            scope: Some("a".to_string()),
        },
        Op::BackgroundStep { arm },
        Op::BackgroundStepPhase {
            arm,
            phase: BackgroundPhase::Idle,
        },
        Op::BackgroundDrain { arm },
    ]
}

#[test]
fn every_forwarded_method_reaches_its_arm() {
    assert_eq!(
        Query::ALL.len() + directed_mutations(Arm::Plain).len() + 1,
        FORWARDED,
        "the directed table must name every forwarded method"
    );
    for arm in Arm::ALL {
        for which in Query::ALL {
            let mut world = production_world();
            run_sequence(&mut world, &[Op::Query { arm, which }])
                .unwrap_or_else(|reason| panic!("{arm:?} {}: {reason}", which.method()));
            assert_eq!(
                world.inner[arm.index()].borrow().log,
                [which.method().to_string()],
                "{} must reach the arm",
                which.method()
            );
        }
        for op in directed_mutations(arm) {
            let mut world = production_world();
            run_sequence(&mut world, std::slice::from_ref(&op))
                .unwrap_or_else(|reason| panic!("{arm:?} {op:?}: {reason}"));
            assert_eq!(
                world.inner[arm.index()].borrow().log.len(),
                1,
                "{op:?} must reach the arm once"
            );
        }
        let mut world = production_world();
        let op = Op::Prefill {
            arm,
            toks: vec![1, 2],
        };
        run_sequence(&mut world, std::slice::from_ref(&op)).expect("prefill");
        assert_eq!(
            world.forward[arm.index()].history(&world.sessions[arm.index()]),
            &[1, 2],
            "history must come from the arm"
        );
    }
}

#[test]
fn the_methods_the_forwarder_does_not_forward_are_pinned() {
    assert_eq!(
        FORWARDED + NOT_FORWARDED.len(),
        74,
        "the contract's five required and sixty-nine default methods"
    );
    for which in Query::ALL {
        assert!(
            !NOT_FORWARDED.contains(&which.method()),
            "{} is forwarded",
            which.method()
        );
    }
    for gap in LATENT_GAPS {
        assert!(NOT_FORWARDED.contains(&gap), "{gap} is not forwarded");
    }
    for arm in Arm::ALL {
        let world = production_world();
        let forward = &world.forward[arm.index()];
        assert!(forward.layer_visit_report().is_none());
        assert!(forward.expert_placement().is_none());
        let _ = forward.prefix_block_spacing();
        assert!(
            world.inner[arm.index()].borrow().log.is_empty(),
            "a method the forwarder does not forward must not reach the arm"
        );
    }
}

#[test]
fn directed_boundaries_are_covered() {
    let ops = vec![
        Op::Decode { arm: Arm::Plain },
        Op::Prefill {
            arm: Arm::Plain,
            toks: vec![],
        },
        Op::Prefill {
            arm: Arm::Plain,
            toks: (0..CAP as u32).collect(),
        },
        Op::Prefill {
            arm: Arm::Plain,
            toks: vec![1],
        },
        Op::Decode { arm: Arm::Plain },
        Op::CheckPrompt {
            arm: Arm::Plain,
            tokens: CAP,
        },
        Op::CheckPrompt {
            arm: Arm::Plain,
            tokens: CAP + 1,
        },
        Op::SavePrefix {
            arm: Arm::Plain,
            key: vec![],
            kind: SaveKind::Tip,
        },
        Op::SavePrefix {
            arm: Arm::Plain,
            key: vec![0; CAP + 1],
            kind: SaveKind::Tip,
        },
        Op::SavePrefix {
            arm: Arm::Plain,
            key: vec![0; CAP],
            kind: SaveKind::Tip,
        },
        Op::RestorePrefix {
            arm: Arm::Plain,
            prompt: vec![],
        },
        Op::RestorePrefixUnder {
            arm: Arm::Plain,
            prompt: vec![0; 5],
            tip: 0,
        },
        Op::Decode { arm: Arm::Plain },
        Op::RestorePrefixUnder {
            arm: Arm::Plain,
            prompt: vec![1, 2, 3],
            tip: 2,
        },
        Op::Decode { arm: Arm::Plain },
        Op::Score {
            arm: Arm::Plain,
            prompt: vec![1],
            continuation: vec![],
            cancel: false,
        },
        Op::Score {
            arm: Arm::Plain,
            prompt: vec![1],
            continuation: vec![2],
            cancel: true,
        },
        Op::Score {
            arm: Arm::Spec,
            prompt: vec![1],
            continuation: vec![2],
            cancel: false,
        },
        Op::SetTenantScope {
            arm: Arm::Spec,
            scope: None,
        },
        Op::SetTenantScope {
            arm: Arm::Spec,
            scope: Some("abc".to_string()),
        },
        Op::Reset { arm: Arm::Spec },
        Op::AfterEmit { arm: Arm::Spec },
        Op::Query {
            arm: Arm::Spec,
            which: Query::BackgroundPending,
        },
    ];
    let mut world = production_world();
    run_sequence(&mut world, &ops).expect("every boundary holds on both sides of the forwarder");
    assert_eq!(
        world.forward[Arm::Plain.index()].history(&world.sessions[Arm::Plain.index()]),
        &[1, 2, 14]
    );
    assert!(
        world.forward[Arm::Spec.index()]
            .history(&world.sessions[Arm::Spec.index()])
            .is_empty()
    );
    assert_eq!(
        world.direct[Arm::Spec.index()].borrow().tenant,
        Some("abc".to_string())
    );
}

/// One generated sequence of the operations a mutant forwarder delegates.
fn generated_core_sequence(seed: u64, len: usize) -> Vec<Op> {
    let config = Config {
        cases: 1,
        rng_seed: RngSeed::Fixed(seed),
        failure_persistence: None,
        ..Config::default()
    };
    let mut runner = TestRunner::new(config);
    let captured: RefCell<Vec<Op>> = RefCell::new(Vec::new());
    runner
        .run(
            &prop::collection::vec(core_op_strategy(), len..=len),
            |ops| {
                *captured.borrow_mut() = ops;
                Ok(())
            },
        )
        .expect("the generator produces a sequence");
    captured.into_inner()
}

fn mutant_fails(routing: Routing, ops: &[Op]) -> bool {
    let mut world = mutant_world(routing);
    run_sequence(&mut world, ops).is_err()
}

#[test]
fn a_dropped_boundary_is_detected_and_shrunk() {
    let ops = generated_core_sequence(0x0bad_c0de, 24);
    let mut clean = mutant_world(Routing::Correct);
    run_sequence(&mut clean, &ops).expect("the correct routing passes the generated sequence");
    assert!(
        mutant_fails(Routing::BoundaryDropped, &ops),
        "a dropped boundary must be detected"
    );
    let shrunk = ddmin(&ops, |candidate| {
        mutant_fails(Routing::BoundaryDropped, candidate)
    });
    assert!(
        shrunk
            .value
            .iter()
            .any(|op| matches!(op, Op::Boundary { .. })),
        "the minimal sequence keeps the dropped call: {:?}",
        shrunk.value
    );
    assert_one_minimal(&shrunk.value, |candidate| {
        mutant_fails(Routing::BoundaryDropped, candidate)
    });
}

#[test]
fn a_duplicated_decode_is_detected_and_shrunk() {
    let ops = generated_core_sequence(0x0bad_c0de, 24);
    assert!(
        mutant_fails(Routing::DecodeDuplicated, &ops),
        "a duplicated decode must be detected"
    );
    let shrunk = ddmin(&ops, |candidate| {
        mutant_fails(Routing::DecodeDuplicated, candidate)
    });
    assert_eq!(
        shrunk.value.len(),
        2,
        "the minimal sequence is a prompt and a decode: {:?}",
        shrunk.value
    );
    assert!(
        matches!(shrunk.value[0], Op::Prefill { ref toks, .. } if !toks.is_empty()),
        "{:?}",
        shrunk.value
    );
    assert!(
        matches!(shrunk.value[1], Op::Decode { .. }),
        "{:?}",
        shrunk.value
    );
    assert_one_minimal(&shrunk.value, |candidate| {
        mutant_fails(Routing::DecodeDuplicated, candidate)
    });
}

#[test]
fn a_wrong_token_in_both_arms_is_caught_by_the_reference_model() {
    let ops = vec![
        Op::Prefill {
            arm: Arm::Plain,
            toks: vec![3, 4],
        },
        Op::Decode { arm: Arm::Plain },
    ];
    let mut world = production_world_with(Defect::DecodeWrongToken, Defect::DecodeWrongToken);
    let reason = run_sequence(&mut world, &ops)
        .expect_err("the reference model must catch a wrong token in both arms");
    assert!(reason.contains("where the reference expects"), "{reason}");
}

#[test]
fn a_skipped_commit_behind_the_forwarder_differs_from_the_direct_arm() {
    let ops = vec![
        Op::Prefill {
            arm: Arm::Spec,
            toks: vec![9],
        },
        Op::Decode { arm: Arm::Spec },
    ];
    let mut world = production_world_with(Defect::DecodeSkipsCommit, Defect::None);
    let reason = run_sequence(&mut world, &ops)
        .expect_err("an arm that behaves differently behind the forwarder must be detected");
    assert!(reason.contains("where the arm shows"), "{reason}");
    let mut both = production_world_with(Defect::DecodeSkipsCommit, Defect::DecodeSkipsCommit);
    let reason = run_sequence(&mut both, &ops)
        .expect_err("the reference model must catch a skipped commit in both arms");
    assert!(
        reason.contains("differs from the reference history"),
        "{reason}"
    );
}
