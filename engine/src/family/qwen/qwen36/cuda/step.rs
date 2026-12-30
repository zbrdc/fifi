//! `QwenResidentStep`: the resident Qwen3.6 decode step on the CUDA backend. One token queues the
//! op list of `step_ops.rs` on ONE owned stream. The list holds `step_begin`, the embedding, the 40
//! layers (mixer block then MoE block), the final norm, the `lm_head` projection, `argmax`,
//! and `step_advance`. Then the host reads the result pair with ONE blocking wait. On request, it
//! also reads the 993 KB logits row with that wait.
//!
//! # Structure of a token
//!
//! 1. A host start-block write (`write_start`: one blocking host-to-device copy).
//! 2. The private `run_body`, which only queues ops and the section marks' event records. Its doc
//!    states the contract.
//! 3. The read-back, the event and ONE blocking wait (`read_back`).
//!
//! The body of a token runs in one of three modes under the pure `next_mode` rule of
//! `family::graph_state`. The modes are eager (warm-up token, every fallback, every plain session),
//! captured (one capture, then replays), and eager-after-refusal. A refused capture is STICKY for
//! the whole step construction. Later tokens stay eager and keep reporting `RefusedFellBackToEager`
//! across `reset_state` and `import_state`. Those two are `ResidentState` methods and cannot touch
//! the step's own flags.
//!
//! # Call order and errors
//!
//! Per token: `write_step_params`, `enqueue_rows`, the body (`run_block` for each layer), then
//! `commit_step(accepted, status)` with the pair's status. A failure of the first op of the body
//! takes the step back (`cancel_enqueue`). Any later failure, any read-back error, and any non-zero
//! status bit poisons the state. Only `reset` or a full reset-equivalent `import_state` leaves the
//! poisoned state.
//!
//! One row only: `m = 1` everywhere (the MoE block takes one row).
//!
//! Drop order: first the captured graph (it keeps its capture holds and covers the state buffers by
//! drop order). Then drop the borrowed weights and views, the state, the pinned word, the event,
//! and the stream. `Drop` synchronizes the stream first.

use std::sync::Arc;

use crate::family::decode_step::launch::{Launch, MoeDims, RouteBufs};
use crate::family::session_park::rebind_disk_and_park_ledger;

use super::{
    dims::{KvMode, StepOptions},
    mixer::{BlockIo, MixerParts, MixerViews, Mixers},
    mixer_weights::MixerWeights,
    moe::{
        ExpertBufs, MoeBuffers, MoeLayerWeights, MoeOp, Packs, StackWeights, run_moe_block_marked,
        tiered::TieredScratch,
    },
    prefill_driver::{
        AdmitFacts, FIXED_ADMISSION_MARGIN, FULL_STAGE_TIER_ROWS, Kv8StagingPlan, LedgerFigures,
        PrefillArena, PrefillBudget, admit_fixed_direct, admit_fixed_staged, admit_guard,
        admit_with_staging, fixed_chunk_rows, fixed_staging_rows, ledger_line, needs_arena,
        stage_label, wide_stage_candidate,
    },
    prefill_plan::{PART_CHARGE, SPARE_MIN, chunk_costs, state_bytes},
    prefix::{CudaPrefillPath, CudaSavedPrefix, PendingPrefix},
    readback::{
        ReadbackPlan, SHORTLIST_VAR, SYNC_EACH_VAR, captured_report, check_mode,
        device_open_supported, device_sampling_supported, device_shortlist_enabled, eager_report,
        parse_sync_each, refused_report, with_host_syncs,
    },
    resources::{
        EmbedWeight, GlobalSpecs, GlobalWeights, HeadWeight, MoeSpecs, STEP_ROWS, StepResources,
        check_paged_modes, f32_bytes, moe_dims, moe_layer_parts, moe_layer_weights,
    },
    rules::{QwenRules, StepWidths, check_token_id, validate_step_inputs},
    run_report::{CaptureOutcome, HostSyncs, PrefillReport, RunReport, StepKind, StepRecord},
    section_timing::{FineSplit, MarkedGroup, SectionPlan, SectionTimes, section_plan},
    state::{ResidentState, StepField, export::ExportedState},
    step_ops::{StepOp, final_resid, resid_in, resid_out, token_ops},
    step_plan::Slot,
    tiered_step::{LayerParts, TieredRuntime},
    verdict::{
        Decision, FailureAction, action_for, bad_token_error, decide, entered_after_failed_sync,
    },
};
use crate::family::decode_step::{
    hadamard::set_specialist_kv_transform, state_layout::StateLayout,
    window::check_window_kv_transform_unarmed,
};
use crate::family::kv_format::KvTransformMeta;
use crate::family::state_words::Word;
use crate::{
    EngError,
    family::project::cuda::{CudaWeight, CudaWeights, WeightLayout},
    family::qwen::qwen36::settings::DEFAULT_CUDA_PREFILL_CHUNK,
    family::qwen::qwen36::tiered::{host::TieredHost, report::TokenReport},
    family::session::{PrefixIdentity, PrefixSlot},
    family::{AttentionKind, gguf_model::Role, sampler::Sampler},
    kernels::cuda::{
        CapturePlan, CudaContext, DeviceBuffer, DeviceEvent, DeviceRange, DeviceStream, ExpertBank,
        GraphExec, MatmulIo, PinnedWord, Projection, TimingEvent,
        resident::{
            add_norm_pack::AddNormCall,
            add_rmsnorm_q8::AddNormQ8Call,
            embed::{EmbedCall, EmbedNativeCall},
            sample::{SampleShortlistCall, ShortlistDraw},
            shortlist::{self, ShortlistCall, ShortlistMassCall},
            step_params::{ArgmaxCall, ResultPair, StepParams, StepStatus},
        },
    },
};

#[cfg(feature = "research-activation")]
#[path = "step_activation.rs"]
mod activation;

const F32: usize = size_of::<f32>();

#[cfg(all(test, feature = "native-cuda"))]
#[path = "prefill_kv8_target_device_tests.rs"]
mod kv8_target;

/// Capture settings of the step. Distinct from `dims::StepOptions` (the dimensions options
/// of `new`).
pub(crate) struct CaptureConfig {
    pub(crate) capture: bool,
    /// Whether the step records in-graph section-timing marks: a timing-event pair per section of
    /// the token body. The step records them with the external-record flag so a capture turns them
    /// into event-record nodes that every replay re-fires. Off by default. The default path queues
    /// nothing extra.
    pub(crate) section_marks: bool,
}

/// The timing events of the section marks, created by `set_capture_config` before the
/// first token. Early creation keeps their addresses stable across the capture and every
/// replay. Pairs cover the whole token, the embedding, one per marked run of identical
/// layers (`section_timing::section_plan`), and the tail. The tail's end is the whole
/// token's end, so the last two share one event. The section algebra and the DeepInfer
/// citation live in `section_timing`.
struct SectionMarks {
    plan: SectionPlan,
    whole_start: TimingEvent,
    embed_start: TimingEvent,
    embed_end: TimingEvent,
    groups: Vec<(TimingEvent, TimingEvent)>,
    /// The finer split (`FineSplit`): one event per marked group. The step records events at the
    /// `Moe` start (= the mixer half's end) and at the `LmHead` pair. It also records the
    /// attention-core pair inside the mixer half (the `Conv`/`AttnPrep` start to the
    /// `Delta`/`AttnDecode` end).
    mixer_end: Vec<TimingEvent>,
    core: Vec<(TimingEvent, TimingEvent)>,
    /// The finer MoE split: one event per marked group at the `Router` end and one at the
    /// `ExpertDownQ` end. The step records them through `run_moe_block_marked`'s hook. Armed only
    /// for the native resident path (`moe_subs`). Other layouts never record these events, and a
    /// never-recorded event must never be queried.
    router_end: Vec<TimingEvent>,
    experts_end: Vec<TimingEvent>,
    moe_subs: bool,
    core_marks_on: bool,
    logged_tokens: u64,
    head_start: TimingEvent,
    head_end: TimingEvent,
    tail_start: TimingEvent,
    end: TimingEvent,
    /// Whether the last token's marks were all recorded and its read-back completed. The elapsed
    /// queries are legal only then. A query on unfinished or never-recorded events fails with
    /// 600/400 and latches the backend terminal. So `section_times` refuses by this host flag
    /// before any native call. Every write happens under `&mut self`.
    readable: bool,
}

impl SectionMarks {
    fn new(
        context: &CudaContext,
        kinds: &[AttentionKind],
        moe_subs: bool,
    ) -> Result<Self, EngError> {
        let plan = section_plan(kinds);
        let mut groups = Vec::with_capacity(plan.groups.len());
        let mut mixer_end = Vec::with_capacity(plan.groups.len());
        let mut core = Vec::with_capacity(plan.groups.len());
        let mut router_end = Vec::with_capacity(plan.groups.len());
        let mut experts_end = Vec::with_capacity(plan.groups.len());
        for _ in &plan.groups {
            groups.push((context.event_timing()?, context.event_timing()?));
            mixer_end.push(context.event_timing()?);
            core.push((context.event_timing()?, context.event_timing()?));
            router_end.push(context.event_timing()?);
            experts_end.push(context.event_timing()?);
        }
        Ok(Self {
            whole_start: context.event_timing()?,
            embed_start: context.event_timing()?,
            embed_end: context.event_timing()?,
            groups,
            mixer_end,
            core,
            router_end,
            experts_end,
            moe_subs,
            core_marks_on: super::super::section_core_marks(),
            logged_tokens: 0,
            head_start: context.event_timing()?,
            head_end: context.event_timing()?,
            tail_start: context.event_timing()?,
            end: context.event_timing()?,
            plan,
            readable: false,
        })
    }

    /// Records the opening event of any section that `op` starts. Inside a capture window, the
    /// external record becomes an event-record node. Outside a capture window, it records eagerly.
    /// The eager fallback of a refused capture runs the same body.
    fn record_before(&self, op: StepOp, stream: &DeviceStream) -> Result<(), EngError> {
        let event = match op {
            StepOp::Begin => &self.whole_start,
            StepOp::Embed => &self.embed_start,
            StepOp::Mixer(layer) => {
                return match self.group_index(layer) {
                    Some(at) => stream.record_timing(&self.groups[at].0),
                    None => Ok(()),
                };
            }
            StepOp::FinalNorm => &self.tail_start,
            StepOp::LmHead => &self.head_start,
            StepOp::Moe(layer) => {
                // The MoE half starts where the mixer half ends: one extra event per marked
                // group splits the pair (see `FineSplit`).
                if let Some(at) = self.group_index(layer) {
                    stream.record_timing(&self.mixer_end[at])?;
                }
                return Ok(());
            }
            StepOp::Argmax | StepOp::Advance => return Ok(()),
        };
        stream.record_timing(event)
    }

    fn record_after(&self, op: StepOp, stream: &DeviceStream) -> Result<(), EngError> {
        let event = match op {
            StepOp::Embed => &self.embed_end,
            StepOp::Moe(layer) => {
                return match self.group_index(layer) {
                    Some(at) => stream.record_timing(&self.groups[at].1),
                    None => Ok(()),
                };
            }
            StepOp::Advance => &self.end,
            StepOp::LmHead => return stream.record_timing(&self.head_end),
            StepOp::Begin | StepOp::Mixer(_) | StepOp::FinalNorm | StepOp::Argmax => return Ok(()),
        };
        stream.record_timing(event)
    }

    fn group_index(&self, layer: usize) -> Option<usize> {
        self.plan
            .groups
            .iter()
            .position(|group| group.layer == layer)
    }

    /// Records the MoE sub-split events of the marked group `at`: the `Router` end and the
    /// `ExpertDownQ` end, fired after those ops inside `run_moe_block_marked`.
    fn record_moe_sub(&self, op: MoeOp, at: usize, stream: &DeviceStream) -> Result<(), EngError> {
        match op {
            MoeOp::Router => stream.record_timing(&self.router_end[at]),
            MoeOp::ExpertDownQ => stream.record_timing(&self.experts_end[at]),
            _ => Ok(()),
        }
    }
}

use crate::family::graph_state::{Mode, next_mode};

/// The pure part of `capture_once`: handles the result of the capture attempt. `Ok(Some(graph))`:
/// the capture succeeded, and the caller stores and replays the graph. `Ok(None)`: the device
/// refused the capture. That path discards the attempt's op count (`entered` back to 0) so the
/// failure rule judges the rerun alone. It also sets the sticky refusal (`refused`), and the caller
/// reruns the body eagerly. `Err`: any other error returns unchanged, with `entered` and `refused`
/// untouched, for the caller to fail on.
pub(super) fn fold_capture<G>(
    attempt: Result<(G, ()), EngError>,
    is_refusal: fn(&EngError) -> bool,
    entered: &mut usize,
    refused: &mut bool,
) -> Result<Option<G>, EngError> {
    match attempt {
        Ok((graph, ())) => Ok(Some(graph)),
        Err(error) if is_refusal(&error) => {
            *entered = 0;
            *refused = true;
            Ok(None)
        }
        Err(error) => Err(error),
    }
}

#[derive(Debug, Clone, Copy)]
pub(super) enum HowRan {
    Eager,
    Captured,
    Refused,
}

/// The outcome one token reports. After a refusal, every later token keeps reporting the fallback
/// (sticky outcome). So the one-read gate FAILs the silent fallback with no new field.
pub(super) fn reported_outcome(ran: HowRan, refused: bool) -> CaptureOutcome {
    match ran {
        HowRan::Eager if refused => CaptureOutcome::RefusedFellBackToEager,
        HowRan::Eager => CaptureOutcome::Eager,
        HowRan::Captured => CaptureOutcome::Captured,
        HowRan::Refused => CaptureOutcome::RefusedFellBackToEager,
    }
}

/// The one typed refusal of a layout mismatch: the step runs the layout of the loaded weights
/// and the options must agree with it. Pure, so the CPU tests pin it directly.
pub(super) fn agree_layout(weights: WeightLayout, options: WeightLayout) -> Result<(), EngError> {
    if weights != options {
        return Err(EngError::Checkpoint(format!(
            "the step options run {options:?} over {weights:?} weights: the layout follows the \
             loaded model"
        )));
    }
    Ok(())
}

/// The tiered mode is eager only: it waits for the host inside every layer, which a captured graph
/// cannot do. Pure, so the CPU tests pin it.
pub(super) fn tiered_capture_refusal(tiered_mode: bool, capture: bool) -> Result<(), EngError> {
    if tiered_mode && capture {
        return Err(EngError::BadRequest(
            "step: the tiered mode is eager only: it waits for the host inside every layer, \
             which a captured graph cannot do"
                .to_owned(),
        ));
    }
    Ok(())
}

fn sync_each_from_env() -> Result<bool, EngError> {
    match std::env::var(SYNC_EACH_VAR) {
        Ok(value) => parse_sync_each(Some(&value)),
        Err(std::env::VarError::NotPresent) => parse_sync_each(None),
        Err(std::env::VarError::NotUnicode(_)) => Err(EngError::BadRequest(format!(
            "{SYNC_EACH_VAR} is not valid text"
        ))),
    }
}

pub(crate) struct QwenResidentStep<'a> {
    // Declaration order is drop order: the graph first, then the borrows, the stream last.
    /// The leaked pin slice of the weights and the arena slot: one leaked slice per new step (one
    /// step per session). The graph bakes their addresses in.
    pins: &'a [&'a DeviceBuffer],
    /// The replayable body after a capture succeeds. Declared BEFORE the state field: the graph
    /// (which keeps the arena holds and borrows the pin slice) drops first. That drop order covers
    /// the state buffers. Those buffers live inside the step and never move after construction,
    /// so the pin list need not name them.
    graph: Option<GraphExec<'a>>,
    #[cfg(feature = "research-activation")]
    activation: std::cell::RefCell<Option<super::super::activation::Capture>>,
    /// The section-timing marks: `None` without a request from the capture config. Declared
    /// after the graph (which drops first, synchronizing the device) and before the stream: the
    /// timing events drop while the stream is still alive.
    marks: Option<SectionMarks>,
    context: &'a CudaContext,
    res: &'a StepResources,
    mixers: Mixers<'a>,
    moe: Vec<MoeLayerWeights<'a>>,
    /// The tiered mode: the options asked for it. In tiered mode, the routed expert stacks are
    /// not loaded, `moe` is empty, and every layer's MoE block runs through `tiered`. Cost: each
    /// layer of each token syncs with the host. Measured cost is about 0.8 ms per token over the
    /// plain step with every expert resident (3090, 256 slots). Measured cost is about 18 ms per
    /// step with most picks on the CPU (slots 40 with preload). A prompt takes the chunked tiered
    /// prefill by default (`Q36_TIERED_CHUNK`). `0` keeps one token per step.
    tiered_mode: bool,
    /// The tiered session takes the chunked prefill arm (`tiered_load::tiered_chunk_arm`).
    tiered_chunk: bool,
    /// The router and shared weights of each layer, held until `attach_tiered` builds the runtime.
    tiered_parts: Option<Vec<LayerParts<'a>>>,
    /// The tiered runtime. It uses interior mutability because the token body takes `&self`.
    tiered: Option<std::cell::RefCell<TieredRuntime<'a>>>,
    tiered_report: TokenReport,
    /// The sessions the card-short planner funded beside the banks. `None` on every other start.
    sessions_funded: Option<usize>,
    /// The most cells a session may grow to for a step whose state is smaller than the context. The
    /// state grows on demand. `None` for a step whose state is the context.
    ceiling_cells: Option<usize>,
    /// The least free VRAM seen while serving: the first prefill, the first decode, and every later
    /// new low. The headroom constants can be judged against what the engine measured.
    free_marks: crate::family::mem::fill::FreeMarks,
    globals: GlobalWeights<'a>,
    /// The layout the step runs: the loaded weights' own layout, checked against the options at
    /// construction.
    layout: WeightLayout,
    moe_dims: MoeDims,
    /// Reusable device scratch for batched multi-sequence decode windows. The step allocates it
    /// lazily on the first multi-sequence window, with zero overhead for one stream.
    window: Option<crate::family::decode_step::window::WindowScratch>,
    batched_window: bool,
    /// The prefill arena of the session: admitted ONCE by `admit_prefill` after the step is built
    /// and the cap is set. Only a session whose pre-arena verdict passes (`needs_arena`) admits
    /// one. Declared BEFORE the state: the arena drops before the state's buffers by drop order.
    prefill: Option<PrefillArena>,
    pub(super) state: ResidentState,
    word: PinnedWord,
    event: DeviceEvent,
    stream: DeviceStream,
    sync_each: bool,
    /// Set after a token passes the host checks (token id, read-back plan) and is about to write
    /// its start block. Succeeded or not, the capture mode is fixed from then on. A token the host
    /// refuses before that has no device effect and does not freeze the mode.
    started: bool,
    /// Set only at the end of a fully successful eager token. A failed first token does not warm,
    /// so the warm-up retries.
    warmed: bool,
    capture_on: bool,
    /// The sticky refusal flag: set only by a refused capture, never cleared -- `reset_state`
    /// and `import_state` are `ResidentState` methods and cannot touch it.
    refused: bool,
    pub(super) rules: QwenRules,
    /// The sampler widths the step wires in (see `rules::StepWidths`): the argmax `n` and the
    /// verdict width, both the sampler vocabulary, never the padded head width.
    widths: StepWidths,
    /// The cap of `M_sess`, set by `set_m_sess_cap`. The value is the no-cap default until a later
    /// change wires the config member `qwen36.prefill_chunk` into it.
    m_sess_cap: u32,
    kv8_chunked_prefill: bool,
    #[cfg(test)]
    chunk_kernel_class: super::prefill::ChunkKernelClass,
    /// The bytes of the last logits row read back (little-endian f32).
    logits_bytes: Vec<u8>,
    shortlist_on: bool,
    /// The env flag of the capture-preserving stage (Q36_ROUTE_STAGE=1): when on, the plain-MoE
    /// layers' router picks are D2D-staged inside the step's enqueued work (graph-capture legal)
    /// and read back once per token. EXL3 and tiered layouts are refused at step time.
    route_stage_on: bool,
    /// The stage itself, allocated for the plain layout when `route_stage_on` (see `RouteStage`).
    route_stage: Option<RouteStage>,
    shortlist_bytes: [u8; shortlist::RESULT_BYTES],
    /// The f64 partials of the last softmax mass read back (little-endian).
    mass_bytes: [u8; shortlist::MASS_PARTS * 8],
    /// One over the temperature of the open-vocabulary draw the next token reads back for, or
    /// `None` for every other read-back.
    open_mass: Option<f32>,
    /// The settings of a token drawn on the device from the ranked shortlist, set around one run.
    draw: Option<ShortlistDraw>,
    masked_draw: crate::family::decode_step::draw::LazyMaskedDraw,
    report: RunReport,
    prefill_report: PrefillReport,
    /// The engine's one host-backed prefix entry.
    /// The pinned pool keeps its backing alive across entry eviction.
    pub(super) prefix: PrefixSlot<CudaSavedPrefix, (CudaPrefillPath, PrefixIdentity)>,
    /// The weights, tokenizer, and template digests of this load: the identity half of every prefix
    /// key. Empty until `set_prefix_identity`. An entry persists only with no empty digest.
    prefix_identity: PrefixIdentity,
    prefix_pins: Option<super::state::pinned::PrefixPinPool>,
    /// The disk tier behind the pinned entries, present for an opened cache directory.
    pub(super) disk: Option<crate::family::kv_disk::HostStoreDisk>,
    /// The time of the last logged background failure (see `note_background_error`).
    background_error_at: Option<std::time::Instant>,
    /// The tier of the last restore from memory, taken at report construction.
    restore_source: Option<crate::sched::job::PrefixSource>,
    device_tip: Option<super::state::device_tip::DeviceTip>,
    /// The options asked for experts on branch streams. Stage 1 refuses that at resource creation.
    /// Arming the device rollback also refuses it. The rollback orders its copies on one stream.
    forked_experts: bool,
    pending_prefix: Option<PendingPrefix>,
    pub(super) park: Option<crate::family::session_park::SessionParkStore>,
    pub(super) ledger: Arc<crate::family::mem::resource_ledger::ResourceLedger>,
    /// This step's owner accounting publication point. See [`AccountingSlot`].
    accounting: crate::family::mem::accounting_report::AccountingSlot,
}

pub(super) use crate::family::decode_step::ChunkVerdict;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct ChunkFacts {
    pub(super) layout: WeightLayout,
    pub(super) kv_mode: KvMode,
    pub(super) kv8_chunked_prefill: bool,
    pub(super) tiered: bool,
    /// The cap of `M_sess` (`qwen36.prefill_chunk` on the CUDA arm). It stays beside the
    /// admitted size: the run report needs both.
    pub(super) m_sess_cap: u32,
    /// The admitted `M_sess` of the prefill arena (`PrefillArena::m_sess`). `None`
    /// until `admit_prefill` admits one, so the gate answers `NoArena`.
    pub(super) arena: Option<usize>,
}

/// The chunk gate itself, in this order: a Native or EXL3 layout first, then Fp16 KV, then the
/// tier flag, then the admitted arena. The first refusal wins, so a session that fails more than
/// one condition reports the earliest one, and the accept verdict carries the ADMITTED size. No
/// weight type refuses: every native type has a chunk kernel, which the type-table test pins.
pub(super) fn chunk_verdict(facts: &ChunkFacts) -> ChunkVerdict {
    if facts.layout == WeightLayout::Tiled {
        return ChunkVerdict::TiledLayout;
    }
    if facts.kv_mode == KvMode::Int8G32 && !facts.kv8_chunked_prefill {
        return ChunkVerdict::Kv8;
    }
    if facts.tiered {
        return ChunkVerdict::Tiered;
    }
    let Some(m_sess) = facts.arena else {
        return ChunkVerdict::NoArena;
    };
    let m_sess = if facts.kv_mode == KvMode::Int8G32
        && facts.kv8_chunked_prefill
        && facts.m_sess_cap == 16
    {
        m_sess.min(16)
    } else {
        m_sess
    };
    ChunkVerdict::Ready { m_sess }
}

/// The capture-preserving routing stage (`Q36_ROUTE_STAGE`, `route_stage`): a staging buffer beside
/// the arena whose address a captured graph bakes in. The per-layer D2D copies that fill it —
/// enqueue-only, queued in the plain-MoE arm — become graph nodes a replay refreshes every step.
/// The host reads it back once per token, after the step's own read-back. The stream is drained by
/// then, so the copy rides that sync. Leaked like `pins`: the buffer is pinned for the graph's
/// life, 40 layers x 68 bytes, once per engine.
struct RouteStage {
    buffer: &'static DeviceBuffer,
    /// Bytes per layer: ids `[top_k]` i32, weights `[top_k]` f32, gate f32.
    stride: usize,
    top_k: usize,
    /// Host scratch of the whole buffer, refilled by the per-token readback.
    bytes: Vec<u8>,
}

/// The tiled-experts hybrid must be uniform: one packs kind serves every layer, so a mixed
/// override (tiled stacks in some layers, native in others) refuses. Pure so the CPU tests pin
/// the refusal without loaded weights.
pub(super) fn moe_override_uniform(tiled: &[bool]) -> Result<bool, EngError> {
    let Some(&first) = tiled.first() else {
        return Ok(false);
    };
    if tiled.iter().any(|&t| t != first) {
        return Err(EngError::Checkpoint(
            "step weights: the INFERENCE_CUDA_TILED_HEAD override must cover the expert \
             stacks of every layer, not some"
                .to_owned(),
        ));
    }
    Ok(first)
}

fn new_route_stage(
    context: &CudaContext,
    layers: usize,
    top_k: usize,
) -> Result<RouteStage, EngError> {
    let stride = (2 * top_k + 1) * size_of::<f32>();
    let buffer = context.allocate(stride * layers)?;
    Ok(RouteStage {
        buffer: Box::leak(Box::new(buffer)),
        stride,
        top_k,
        bytes: vec![0; stride * layers],
    })
}

/// The staging copies of one layer: three enqueue-only D2D copies from the layer's router ranges.
/// They write into the stage at `layer * stride` (ids, then weights, then gate). Inside a capture
/// window each becomes a memcpy node of the graph.
fn stage_route_layer(
    ctx: &CudaContext,
    stream: &DeviceStream,
    stage: &RouteStage,
    layer: usize,
    route: &RouteBufs<'_>,
) -> Result<(), EngError> {
    let at = layer * stage.stride;
    let ids = stage.buffer.range(at, stage.top_k * size_of::<i32>())?;
    let weights = stage.buffer.range(
        at + stage.top_k * size_of::<f32>(),
        stage.top_k * size_of::<f32>(),
    )?;
    let shared_gate = stage
        .buffer
        .range(at + 2 * stage.top_k * size_of::<f32>(), size_of::<f32>())?;
    ctx.copy_device_pinned(stream, route.ids, ids)?;
    ctx.copy_device_pinned(stream, route.weights, weights)?;
    ctx.copy_device_pinned(stream, route.shared_gate, shared_gate)
}

/// The per-token host readback of the whole stage, decoded into one `LayerPicks` per layer in
/// enqueue order. The caller runs it after the step's own read-back, so the single `read_at` is hot
/// (the stream is already drained).
fn read_staged_route(
    stage: &mut RouteStage,
    stream: &DeviceStream,
) -> Result<Vec<crate::family::route_stage::LayerPicks>, EngError> {
    stage.buffer.read_at(stream, 0, &mut stage.bytes)?;
    let layer = stage.bytes.chunks(stage.stride).map(|row| {
        let word = |at: usize| {
            u32::from_le_bytes(row[4 * at..4 * at + 4].try_into().expect("stage row word"))
        };
        crate::family::route_stage::LayerPicks {
            ids: (0..stage.top_k).map(|i| word(i) as i32).collect(),
            weights: (0..stage.top_k)
                .map(|i| f32::from_bits(word(stage.top_k + i)))
                .collect(),
            shared_gate: f32::from_bits(word(2 * stage.top_k)),
        }
    });
    Ok(layer.collect())
}

struct NormRowArgs<'a> {
    h: DeviceRange<'a>,
    norm_out: DeviceRange<'a>,
}

impl<'a> QwenResidentStep<'a> {
    /// Builds the step: stream, event, pinned word, resident state, and every weight lookup. All
    /// allocation of a session happens here.
    ///
    /// Lifetime. The step borrows the context, the resources, and the weights. `spawn_engine` needs
    /// an executor without a lifetime. Stage 1 takes the pattern of the Flash-Next executor
    /// (`flash_next/resident/executor.rs`). The engine thread leaks what the step borrows
    /// (`Box::leak` of the projector, the loaded weights, and the resources) inside the `make`
    /// closure. Its documented limit applies unchanged: every engine open leaks one handle,
    /// so every reload leaks one more. An owning `Arc` of the three is the clean fix. The types
    /// allow it (nothing here needs a borrow longer than the step), and a later change holds
    /// that work.
    ///
    /// The pin slice of the graph is built here too, beside that limit. It leaks one slice of the
    /// weight buffers and the arena slot per new step (one step per session). That slice lasts for
    /// the whole life of the step and of any graph it captures.
    pub(crate) fn new(
        context: &'a CudaContext,
        res: &'a StepResources,
        weights: &'a CudaWeights,
        options: &StepOptions,
        rules: QwenRules,
    ) -> Result<Self, EngError> {
        Self::build(context, res, weights, options, rules)
    }

    fn build(
        context: &'a CudaContext,
        res: &'a StepResources,
        weights: &'a CudaWeights,
        options: &StepOptions,
        rules: QwenRules,
    ) -> Result<Self, EngError> {
        let widths = validate_step_inputs(options, res.dims.shape.vocab, &rules)?;
        // The mode follows the loaded weights: the options carry the same layout, derived from
        // `CudaWeights::layout()` by every production caller, and a mismatch is a typed error
        // before any context work.
        agree_layout(weights.layout()?, options.layout)?;
        if let Some(paged) = &res.paged
            && paged.options != *options
        {
            return Err(EngError::BadRequest(
                "paged resources and step options differ".into(),
            ));
        }
        let sync_each = sync_each_from_env()?;
        let stream = context.stream()?;
        let state = match &res.paged {
            Some(paged) => ResidentState::allocate_from_plan(context, &stream, &paged.state)?,
            None => ResidentState::allocate(context, &stream, &res.dims, options)?,
        };
        let ledger = crate::family::mem::resource_ledger::ResourceLedger::cuda_arc(context)?;
        state.bind_resource_ledger(&ledger);
        let (event, word) = (context.host_sync_event()?, context.pinned_word()?);
        let layers: Vec<usize> = (0..res.table.len()).collect();
        // The tiled-experts hybrid: layer 0's gate stack loaded as tiles beside the native
        // session flips the MoE epilogue to the fp16 pack form. Uniformity across layers is
        // enforced when the MoE weights resolve below; layer 0 is enough to pick the op list.
        let moe_tiled = options.layout == WeightLayout::Native
            && res
                .table
                .name(0, Role::FfnGateExps)
                .ok()
                .and_then(|name| weights.get(name))
                .is_some_and(|weight| matches!(weight, CudaWeight::Tiled { .. }));
        let parts = MixerParts {
            geometry: res.geometry,
            table: &res.table,
            weights: MixerWeights::new(
                &res.geometry,
                &res.table,
                weights,
                &layers,
                options.layout,
            )?,
            views: MixerViews::new(
                &res.plan,
                &res.arena,
                &res.geometry,
                options.layout,
                options.kv_mode,
                moe_tiled,
            )?,
            layout: options.layout,
            kv_mode: options.kv_mode,
            moe_tiled,
            paged: res.paged.as_ref(),
            sparse: res.sparse.as_ref(),
        };
        let specs = MoeSpecs::new(&res.dims)?;
        let tiered_mode = options.tiered.is_some();
        let (moe, tiered_parts) = if tiered_mode {
            let parts = layers
                .iter()
                .map(|&layer| moe_layer_parts(&res.table, weights, &specs, layer, options.layout))
                .collect::<Result<Vec<_>, _>>()?;
            (Vec::new(), Some(parts))
        } else {
            let moe = layers
                .iter()
                .map(|&layer| moe_layer_weights(&res.table, weights, &specs, layer, options.layout))
                .collect::<Result<Vec<_>, _>>()?;
            // The tiled-experts hybrid must be uniform: one packs kind serves every layer, so a
            // mixed override (tiled stacks in some layers, native in others) refuses here
            // instead of failing per layer inside the block's own check. Only the refusal
            // matters; the uniform value itself is the layer weights' own kind.
            moe_override_uniform(
                &moe.iter()
                    .map(|w| matches!(w.gate, StackWeights::Tiled(_)))
                    .collect::<Vec<_>>(),
            )?;
            (moe, None)
        };
        let vocab = res.dims.shape.vocab;
        let route_stage_on = crate::family::route_stage::enabled(
            std::env::var(crate::family::route_stage::VAR)
                .ok()
                .as_deref(),
        );
        // Tiered is refused at step time (its MoE arm is not staged); the stage is not even
        // allocated for it.
        let route_stage = if route_stage_on && !tiered_mode {
            let dims = moe_dims(&res.dims);
            let stage = new_route_stage(context, layers.len(), dims.top_k)?;
            crate::family::route_stage::set_facts(layers.len(), dims.top_k, dims.n_expert);
            Some(stage)
        } else {
            None
        };
        let mut pinned: Vec<&'a DeviceBuffer> = weights.device_buffers().collect();
        pinned.push(res.arena.buffer());
        if let Some(inv_freq) = &res.inv_freq {
            pinned.push(inv_freq);
        }
        if let Some(stage) = &route_stage {
            pinned.push(stage.buffer);
        }
        let pins: &'a [&'a DeviceBuffer] = Box::leak(pinned.into_boxed_slice());
        let park = crate::family::session_park::SessionParkStore::from_qwen36_env(
            context,
            state.layout(),
            res.dims.shape.attn.rotary_dim,
            res.dims.shape.attn.theta,
            &PrefixIdentity::default(),
        )?;
        let mut step = Self {
            pins,
            graph: None,
            #[cfg(feature = "research-activation")]
            activation: std::cell::RefCell::new(None),
            context,
            res,
            mixers: Mixers::new(context, parts)?.with_inv_freq(res.inv_freq.as_ref()),
            moe,
            tiered_mode,
            tiered_chunk: false,
            tiered_parts,
            tiered: None,
            tiered_report: TokenReport::default(),
            sessions_funded: None,
            ceiling_cells: None,
            free_marks: crate::family::mem::fill::FreeMarks::default(),
            globals: GlobalWeights::new(
                &res.names,
                &GlobalSpecs::new(&res.dims),
                weights,
                options.layout,
            )?,
            layout: options.layout,
            moe_dims: moe_dims(&res.dims),
            window: None,
            batched_window: crate::family::decode_step::window::batched_window_enabled(
                std::env::var(crate::family::decode_step::window::BATCHED_WINDOW_VAR)
                    .ok()
                    .as_deref(),
            ),
            prefill: None,
            #[cfg(test)]
            chunk_kernel_class: super::prefill::ChunkKernelClass::Production,
            state,
            word,
            event,
            stream,
            sync_each,
            started: false,
            warmed: false,
            capture_on: false,
            refused: false,
            marks: None,
            rules,
            widths,
            kv8_chunked_prefill: false,
            m_sess_cap: DEFAULT_CUDA_PREFILL_CHUNK,
            logits_bytes: vec![0; f32_bytes(vocab)?],
            shortlist_on: device_shortlist_enabled(std::env::var(SHORTLIST_VAR).ok().as_deref()),
            route_stage_on,
            route_stage,
            shortlist_bytes: [0; shortlist::RESULT_BYTES],
            mass_bytes: [0; shortlist::MASS_PARTS * 8],
            open_mass: None,
            draw: None,
            masked_draw: crate::family::decode_step::draw::LazyMaskedDraw::default(),
            report: RunReport::default(),
            prefill_report: PrefillReport::default(),
            prefix: PrefixSlot::default(),
            prefix_identity: PrefixIdentity::default(),
            prefix_pins: None,
            disk: None,
            background_error_at: None,
            restore_source: None,
            device_tip: None,
            forked_experts: options.forked_experts,
            pending_prefix: None,
            park,
            ledger,
            accounting: crate::family::mem::accounting_report::AccountingSlot::new(),
        };
        rebind_disk_and_park_ledger(None, step.park.as_ref(), &step.ledger);
        step.refill_prefill_report();
        Ok(step)
    }

    /// Sets the capture settings. It refuses after the first token and refuses
    /// `INFERENCE_CUDA_SYNC_EACH=1` together with a capture (`check_mode`'s first caller).
    pub(crate) fn set_capture_config(&mut self, config: CaptureConfig) -> Result<(), EngError> {
        check_mode(self.sync_each, config.capture)?;
        tiered_capture_refusal(self.tiered_mode, config.capture)?;
        check_paged_modes(
            self.res.paged.is_some(),
            config.capture,
            self.kv8_chunked_prefill,
        )?;
        if self.started {
            return Err(EngError::BadRequest(
                "step: the capture mode is fixed once the session runs".to_owned(),
            ));
        }
        // B2: the sparse chain clears and reads its status word with blocking, stream-
        // ordered copies — a captured body forbids both. While sparse is admitted the
        // session stays EAGER, so the chain is never silently absent from a replay graph.
        if config.capture && self.res.sparse.is_some() {
            eprintln!("q36 cuda: capture off — the sparse attention chain is admitted");
        }
        self.capture_on = config.capture && self.res.sparse.is_none();
        // Created here, before the first token: the events must exist before the capture that
        // records them, and their addresses stay stable for the session's life.
        self.marks = if config.section_marks {
            // The MoE sub-split exists only on the native resident path: the tiered arm never
            // runs `run_moe_block_marked`, so its sub events would never record.
            Some(SectionMarks::new(
                self.context,
                &self.res.dims.shape.kinds,
                self.layout == WeightLayout::Native && !self.tiered_mode,
            )?)
        } else {
            None
        };
        Ok(())
    }

    /// Sets the cap of `M_sess` (one of 128, 256, 512, 1,024 and 2,048 after the config is wired).
    /// The serve start calls this once at session build, beside `set_capture_config`. Until the
    /// CUDA arm accepts `qwen36.prefill_chunk` (it ignores the key), the call passes the no-cap
    /// default. `chunk_ready` carries the cap only in its accept verdict.
    pub(crate) fn set_m_sess_cap(&mut self, m_sess_cap: u32) {
        self.m_sess_cap = if self.kv8_chunked_prefill {
            // The KV8 chunk domain (KV8_BULK_ROWS in prefill.rs); raising the env's
            // accepted rows past this needs that domain extended first.
            m_sess_cap.min(2048)
        } else {
            m_sess_cap
        };
    }

    pub(super) fn set_kv8_chunked_prefill(&mut self, enabled: bool) -> Result<(), EngError> {
        admit_guard(self.started, self.prefill.is_some())?;
        check_paged_modes(self.res.paged.is_some(), self.capture_on, enabled)?;
        self.kv8_chunked_prefill = enabled;
        if enabled {
            self.m_sess_cap = self.m_sess_cap.min(512);
        }
        Ok(())
    }

    pub(super) fn set_kv_transform(&mut self, tx: KvTransformMeta) -> Result<(), EngError> {
        let a = &self.res.dims.shape.attn;
        set_specialist_kv_transform(
            &mut self.state,
            self.disk.is_some(),
            self.park.as_mut(),
            a.rotary_dim,
            a.theta,
            &self.prefix_identity,
            tx,
        )
    }

    /// Admits the session's prefill arena. It runs the two guards first (before the first token, at
    /// most once — `admit_guard`). Then it checks the pre-arena verdict. A session whose layout, KV
    /// mode, or tier flag refuses the chunk path gets its refusal verdict back. That refusal
    /// allocates NOTHING and queries no device fact. Otherwise it gathers the MMQ device facts
    /// and the ladder costs, then calls [`admit_m_sess`] with the REAL state term. An admitted `M`
    /// allocates the [`PrefillArena`], and the whole-arena zero fill runs here, ONCE per session.
    /// `None` allocates nothing. Both outcomes return `chunk_ready()`: `Ready` with the admitted
    /// `M_sess`, or `NoArena`.
    ///
    /// A `MemoryPlan` from `PrefillArena::allocate` after a passing admission fails the start.
    /// That means the budget snapshot is stale (another process took VRAM between the load
    /// and here). Failing loud matches the free-after-load floor of `make`. The partly built arena
    /// drops before the error returns. `allocate` fills the arena before it takes `part`,
    /// and nothing of it survives a refusal.
    ///
    /// The tiered attach of `make` never meets an arena: `needs_arena` is false for a
    /// tiered session, so the refusal returns before any allocation.
    pub(crate) fn admit_prefill(
        &mut self,
        budget: PrefillBudget,
        context_staging: bool,
        fixed_admission: bool,
        wide_stage: bool,
    ) -> Result<ChunkVerdict, EngError> {
        admit_guard(self.started, self.prefill.is_some())?;
        let layout = self.state.layout();
        let kv8 = layout.kv.mode == KvMode::Int8G32 && self.kv8_chunked_prefill;
        let fixed = fixed_admission && context_staging && kv8;
        if !needs_arena(
            self.layout,
            layout.kv.mode,
            self.tiered_mode && !self.tiered_chunk,
            self.kv8_chunked_prefill,
        ) {
            if fixed {
                return Err(EngError::BadRequest(
                    "fixed prefill admission: this step cannot use a chunk arena".into(),
                ));
            }
            return Ok(self.chunk_ready());
        }
        let mut admit = AdmitFacts {
            budget: budget.device_free,
            decode_arena: self.res.arena.bytes(),
            state_planned: state_bytes(
                &self.res.dims,
                layout.kv.mode,
                layout.kv.capacity,
                layout.delta.slots,
            )?,
            state_allocated: layout.bytes()?,
            // shortcut: 16-row KV8 dispatch uses the minimum 128-row arena; specialize if its VRAM cost matters.
            cap: if kv8 && self.m_sess_cap == 16 {
                128
            } else {
                self.m_sess_cap as usize
            },
        };
        admit.cap = super::prefill_driver::tiered_large_cap(
            std::env::var_os("Q36_TIERED_PREFILL_4096").as_deref(),
            self.tiered_mode && self.layout == WeightLayout::Native && kv8 && !fixed,
            admit.cap,
        )?;
        if fixed {
            admit.cap = fixed_chunk_rows(layout.kv.capacity, admit.cap);
        }
        let nsm = self.context.device_multiprocessors()?;
        let mut costs = chunk_costs(&self.res.dims, nsm)?;
        if admit.cap == 4096 {
            costs.insert(
                0,
                super::prefill_driver::tiered_large_cost(&self.res.dims, nsm)?,
            );
        }
        let direct_kv8 =
            kv8 && super::prefill::kv8_direct_prefill_active(self.context, &self.res.geometry)?;
        let want_stage = kv8 && !direct_kv8;
        let staging =
            self.plan_kv8_staging(want_stage, layout.kv.capacity, context_staging, fixed)?;
        let (admitted, staging) = if fixed && direct_kv8 {
            let free = self.context.memory_info()?.free;
            let cost = admit_fixed_direct(&admit, &budget.extras, &costs, free)?;
            eprintln!(
                "q36 cuda: fixed KV8 direct admission, {} rows, 0 stage bytes, {} B margin, {} B live free",
                cost.m, FIXED_ADMISSION_MARGIN, free
            );
            (Some(cost.m), None)
        } else if fixed {
            self.admit_fixed_kv8_staged(&budget, &admit, &costs, staging, wide_stage)?
        } else {
            // The unfixed admission's figures, so a start that keeps one token per step can be
            // closed by subtraction: which charge left no room.
            let smallest = costs.last().map_or((0, 0), |cost| (cost.arena, cost.part));
            eprintln!(
                "q36 cuda: prefill admission ledger: budget={} decode_arena={} state={} cap={} \
                 smallest_arena={} smallest_part={} part_charge={PART_CHARGE} spare_min={SPARE_MIN} \
                 extras_fixed={}",
                admit.budget,
                admit.decode_arena,
                admit.state_planned,
                admit.cap,
                smallest.0,
                smallest.1,
                budget.extras.iter().map(|extra| extra.fixed).sum::<usize>(),
            );
            admit_with_staging(&admit, &budget.extras, &costs, staging)?
        };
        if admit.cap == 4096 {
            eprintln!(
                "tiered-prefill-4096: admitted {} rows",
                admitted.unwrap_or(0)
            );
        }
        let Some(m) = admitted else {
            if kv8 {
                eprintln!("q36 cuda: KV8 per-token prefill (no chunk arena admitted)");
            }
            return Ok(self.chunk_ready());
        };
        let mut arena = PrefillArena::allocate(
            self.context,
            &self.stream,
            &self.res.dims,
            m,
            nsm,
            budget.device_free,
        )?;
        if let Some(plan) = staging {
            arena.attach_kv8_staging(self.context, plan, fixed)?;
            eprintln!(
                "q36 cuda: KV8 FP16 attention staging: {} rows, {} bytes",
                plan.capacity, plan.bytes
            );
        } else if direct_kv8 {
            eprintln!("q36 cuda: KV8 direct tensor-core attention (no FP16 staging buffer)");
        } else if kv8 {
            eprintln!("q36 cuda: KV8 16-row attention (staging not admitted)");
        }
        self.prefill = Some(arena);
        // The report static fields come from the arena: refill them now, because the arena did not
        // exist when the step was built. The session has no steps yet, so the refill cannot drop a
        // record.
        self.refill_prefill_report();
        Ok(self.chunk_ready())
    }

    /// Plans optional KV8 FP16 staging for a prefill session.
    fn plan_kv8_staging(
        &self,
        enabled: bool,
        cap: usize,
        context_staging: bool,
        fixed: bool,
    ) -> Result<Option<Kv8StagingPlan>, EngError> {
        let a = &self.res.geometry.attn;
        let rows = if fixed { fixed_staging_rows(cap) } else { cap };
        match (enabled, fixed || context_staging) {
            (false, _) => Ok(None),
            (true, true) => Kv8StagingPlan::for_context(rows, a.heads_kv, a.head_dim).map(Some),
            (true, false) => Kv8StagingPlan::new(rows, a.heads_kv, a.head_dim).map(Some),
        }
    }

    /// Runs fixed-admission KV8 staging selection, boot-ledger logging, and segment validation.
    fn admit_fixed_kv8_staged(
        &self,
        budget: &PrefillBudget,
        admit: &AdmitFacts,
        costs: &[crate::family::prefill::admission::ChunkCost],
        staging: Option<Kv8StagingPlan>,
        wide_stage: bool,
    ) -> Result<(Option<usize>, Option<Kv8StagingPlan>), EngError> {
        let kv_cap = self.state.layout().kv.capacity;
        let plan = staging.ok_or_else(|| {
            EngError::MemoryPlan("fixed prefill admission: staging is absent".into())
        })?;
        // The wide flag offers the FULL_STAGE_TIER_ROWS full-split candidate; it is
        // only a candidate where it is actually wider than today's stage.
        let wide_ok = wide_stage_candidate(kv_cap, wide_stage);
        if std::env::var_os(super::start::WIDE_STAGE_VAR).is_some() && wide_stage && !wide_ok {
            eprintln!(
                "q36 cuda: wide CPF stage flag has no effect at {} context rows (needs more than {})",
                kv_cap, FULL_STAGE_TIER_ROWS
            );
        }
        let wide = wide_ok
            .then(|| {
                let a = &self.res.geometry.attn;
                Kv8StagingPlan::for_context(FULL_STAGE_TIER_ROWS, a.heads_kv, a.head_dim)
            })
            .transpose()?;
        // The plan construction above runs BEFORE the selector, so a MemoryPlan
        // from it would refuse the boot rather than fall back — unreachable in
        // practice: the tier geometry is fixed and bounded, so the constructor
        // cannot overflow; only the selector's budget checks can refuse.
        // One live snapshot gates BOTH candidates inside the selection, so a wide
        // plan can never refuse a boot the default stage would have kept.
        let free = self.context.memory_info()?.free;
        // Boot ledger: the first attempt's exact admission inputs, so a
        // refusal can be closed by subtraction (which charge grew) instead
        // of guessed from the outside.
        let ledger_cost = costs.iter().find(|cost| cost.m == admit.cap);
        // Every figure the admission gates actually charge: the part term is
        // the max of the flat charge and the chunk's own, the budget is the
        // post-margin device free, and the staging figures are named per
        // candidate. The spare minimum is the last owed charge.
        eprintln!(
            "{}",
            ledger_line(&LedgerFigures {
                budget_post_margin: budget.device_free,
                live_free: free,
                state_allocated: admit.state_allocated,
                decode_arena: admit.decode_arena,
                chunk_rows: admit.cap,
                part: ledger_cost.map_or(0, |cost| cost.part),
                arena: ledger_cost.map_or(0, |cost| cost.arena),
                extras: &budget.extras,
                staging: &plan,
                wide: wide.as_ref(),
            })
        );
        let full_capacity = plan.capacity;
        let (cost, plan, choice) =
            admit_fixed_staged(admit, &budget.extras, costs, plan, wide, free, kv_cap)?;
        // A tight live snapshot degrades the stage rung by rung instead of
        // refusing the boot. Above 131,072 rows the ladder adds up to 48 MiB
        // (64 MiB stage -> 16 MiB floor) of headroom over the 32,768-row default
        // stage, plus 192 MiB when a wide stage was offered and refused; at or
        // below 131,072 rows it runs from the full-context stage down to the
        // floor instead. A snapshot too tight for every rung down to the floor
        // still refuses, with the original full-stage error.
        if plan.capacity < full_capacity {
            eprintln!(
                "q36 cuda: fixed admission refused at {full_capacity} stage rows, shrank stage to {} stage rows",
                plan.capacity
            );
        }
        super::prefill::kv8_segment_query_rows(
            super::prefill::chunk_attn_geometry(&self.res.geometry, cost.m),
            kv_cap.div_ceil(plan.capacity),
        )?;
        let label = stage_label(choice, plan.capacity, full_capacity);
        eprintln!(
            "q36 cuda: fixed KV8 admission, {} rows, {} stage rows ({}), {} B margin, {} B live free; segmented attention enabled",
            cost.m, plan.capacity, label, FIXED_ADMISSION_MARGIN, free
        );
        Ok((Some(cost.m), Some(plan)))
    }

    /// The chunk-gate verdict of this session: whether `feed_rows` may run the chunk path. The
    /// conditions, in order, are the Native layout, `Fp16` KV, a non-tiered session, and an
    /// ADMITTED prefill arena. Until `admit_prefill` admits one, an otherwise-ready session answers
    /// `NoArena` and keeps the per-token path. The accept verdict carries the admitted `M_sess` of
    /// the arena, never the raw cap.
    pub(super) fn chunk_ready(&self) -> ChunkVerdict {
        chunk_verdict(&ChunkFacts {
            layout: self.layout,
            kv_mode: self.state.layout().kv.mode,
            kv8_chunked_prefill: self.kv8_chunked_prefill,
            tiered: self.tiered_mode && !self.tiered_chunk,
            m_sess_cap: self.m_sess_cap,
            arena: self.prefill.as_ref().map(PrefillArena::m_sess),
        })
    }

    /// The report of the last SUCCESSFUL token: after a failed token it still holds the previous
    /// token's numbers.
    pub(crate) fn last_report(&self) -> RunReport {
        self.report
    }

    /// The resident state of the step, for direct writes and reads in device tests (the poison NaN
    /// through `delta_rec`, the stale word through `word`). The production surface keeps the state
    /// private, so the rows reach it through this test-only borrow. Test builds only.
    #[cfg(test)]
    pub(super) fn state_for_tests(&self) -> &ResidentState {
        &self.state
    }

    /// The step own stream, for the device tests direct writes (the stale word). Test builds only.
    #[cfg(test)]
    pub(super) fn stream_for_tests(&self) -> &DeviceStream {
        &self.stream
    }

    /// The attached KV8 staging plan, for the device tests' stage-provenance pins. Test
    /// builds only.
    #[cfg(test)]
    pub(super) fn kv8_staging_plan_for_tests(&self) -> Option<Kv8StagingPlan> {
        Some(self.prefill.as_ref()?.kv8_staging().ok()??.plan)
    }

    /// Builds the tiered runtime of a step made with `StepOptions.tiered`: one bank per layer,
    /// the host and the optional cold staging bank of the chunked prefill. Refuses a plain
    /// step, a second attach and a bank count other than the layer count. The scratch buffers
    /// are allocated here.
    pub(crate) fn attach_tiered(
        &mut self,
        banks: Vec<ExpertBank>,
        host: TieredHost,
        cold: super::tiered_step::ColdSet,
    ) -> Result<(), EngError> {
        let parts = self.tiered_parts.take().ok_or_else(|| {
            EngError::BadRequest(
                "step: no tiered weights to attach to (not a tiered step, or already attached)"
                    .to_owned(),
            )
        })?;
        let moe = &self.moe_dims;
        let scratch = TieredScratch::new(self.context, moe.hidden, moe.top_k)?;
        let fills = super::tiered_step::FillQueue::new(self.context)?;
        let mut rt = TieredRuntime::new(parts, banks, scratch, host, fills, cold)?;
        rt.attach_ledger(&self.ledger);
        self.tiered = Some(std::cell::RefCell::new(rt));
        Ok(())
    }

    /// Fills the tiered banks before the first token and returns the number of fills. Refuses a
    /// step without an attached tiered runtime.
    pub(crate) fn preload_tiered(&mut self) -> Result<usize, EngError> {
        let runtime = self.tiered.as_ref().ok_or_else(|| {
            EngError::BadRequest("step: the tiered runtime is not attached".to_owned())
        })?;
        runtime.borrow_mut().preload()
    }

    /// The counters of the last token's tiered boundary (all zero on a plain step).
    /// Records the sessions the planner funded beside the banks: the sessions executor caps itself
    /// at them.
    pub(crate) fn set_ceiling_cells(&mut self, cells: usize) {
        self.ceiling_cells = Some(cells);
    }

    pub(crate) fn set_sessions_funded(&mut self, sessions: usize) {
        self.sessions_funded = Some(sessions);
    }

    /// The free VRAM now, or `None` for an unreadable card. A read during graph capture refuses,
    /// and a failed read is not worth failing a token over.
    fn read_free_vram(context: &CudaContext) -> Option<u64> {
        context
            .memory_info()
            .ok()
            .map(|info| u64::try_from(info.free).unwrap_or(0))
    }

    /// Records a reading already in hand (the load's own) as the point `label`.
    pub(crate) fn record_free_vram(&mut self, label: &str, free: u64) {
        if let Some(line) = self.free_marks.record(label, free) {
            eprintln!("q36 cuda: {line}");
        }
    }

    /// A throttled reading at `label`: on first reach, then at most every few seconds. Thus a
    /// decode loop pays a clock read per token.
    pub(crate) fn mark_free_vram(&mut self, label: &str) {
        let context = &self.context;
        if let Some(line) = self
            .free_marks
            .sample(label, std::time::Instant::now(), || {
                Self::read_free_vram(context)
            })
        {
            eprintln!("q36 cuda: {line}");
        }
    }

    /// A reading after a prefill piece of `rows` rows, taken at once for the largest piece yet.
    pub(crate) fn mark_prefill_vram(&mut self, rows: usize) {
        let context = &self.context;
        if let Some(line) = self
            .free_marks
            .sample_prefill(rows, std::time::Instant::now(), || {
                Self::read_free_vram(context)
            })
        {
            eprintln!("q36 cuda: {line}");
        }
    }

    /// The host bytes the tiered runtime pins (the staging ring and the route scratch). Zero
    /// without a tiered runtime.
    pub(crate) fn tiered_pinned_bytes(&self) -> u64 {
        self.tiered
            .as_ref()
            .map_or(0, |runtime| runtime.borrow().pinned_bytes())
    }

    pub(crate) fn last_tiered_report(&self) -> TokenReport {
        self.tiered_report
    }

    pub(crate) fn context_limit(&self) -> usize {
        self.state.layout().kv.capacity
    }

    /// This step's accounting publication point.
    pub(crate) fn accounting_slot(&self) -> crate::family::mem::accounting_report::AccountingSlot {
        self.accounting.clone()
    }

    /// Publishes what this step can prove from its private resident state at a turn boundary:
    /// physical backing, materialized occupancy, and liveness. Shared/paged states state backing
    /// absent. Figures no owner tracks stay absent rather than zero.
    pub(crate) fn publish_accounting_if_dirty(&self) -> bool {
        use crate::family::mem::accounting_report::{AccountingReport, CategoryAccounting};
        use crate::family::mem::resource_ledger::{PhysicalMemoryDomain, ResourceCategory};
        use std::hash::{Hash, Hasher};
        let Some((global, sliding, recurrent)) = self.state.category_backed_bytes() else {
            return false;
        };
        let occupied = self.state.category_occupied_bytes(self.state.tokens());
        let domain = PhysicalMemoryDomain::DiscreteDevice;
        let row =
            |category, backed_bytes: u64, occupied_bytes: Option<u64>| -> CategoryAccounting {
                CategoryAccounting {
                    domain,
                    category,
                    finalized_requirement_bytes: None,
                    backed_bytes,
                    occupied_bytes,
                    live_bytes: occupied_bytes,
                    retained_bytes: None,
                    sidecar_bytes: None,
                    outstanding_credit_bytes: None,
                }
            };
        let (global_occ, slider_occ) = occupied.map_or((None, None), |(g, s)| (Some(g), Some(s)));
        let categories = vec![
            row(ResourceCategory::GlobalKv, global, global_occ),
            row(ResourceCategory::SlidingWindowKv, sliding, slider_occ),
            row(ResourceCategory::RecurrentState, recurrent, None),
        ];
        let mut report =
            AccountingReport::from_worker_categories(0, categories, Some(&self.ledger));
        let mut hasher = std::collections::hash_map::DefaultHasher::new();
        report.categories.hash(&mut hasher);
        let mut generation = hasher.finish();
        if generation == u64::MAX {
            generation = 0;
        }
        if !self.accounting.take_dirty()
            && self.accounting.published_generation() == Some(generation)
        {
            return false;
        }
        report.allocation_generation = generation;
        if self.accounting.publish_at(generation, report) {
            true
        } else {
            self.accounting.mark_dirty();
            false
        }
    }

    pub(crate) fn tokens(&self) -> usize {
        self.state.tokens()
    }

    /// Feeds prompt rows through the chunk plan: a multi-row step runs as one chunk, and a one-row
    /// step runs through the per-token feed. The chunk protocol records its own step. This closure
    /// records only the feed steps. start_rows is taken at the first chunked call of a reset
    /// or import epoch.
    pub(super) fn feed_rows_chunked(
        &mut self,
        tokens: &[u32],
        m_sess: usize,
    ) -> Result<(), EngError> {
        use super::prefill_driver::drive_chunks;
        use crate::family::prefill::arena::PrefillStep;
        use crate::family::session::TokenStepper;

        let start = self.tokens();
        self.prefill_report.note_chunked_epoch_start(start);
        let sm_count = self.prefill_sm_count();
        let run = |step, rows: &[u32]| match step {
            PrefillStep::Chunk { p0, .. } => self.run_chunk(p0, rows),
            PrefillStep::Feed { p0 } => {
                let [token] = rows else {
                    return Err(EngError::BadRequest(
                        "prefill chunk: a feed step needs exactly one row".to_owned(),
                    ));
                };
                let opened = std::time::Instant::now();
                TokenStepper::feed(self, *token)?;
                let ns = u64::try_from(opened.elapsed().as_nanos()).unwrap_or(u64::MAX);
                self.record_feed(p0, ns);
                Ok(())
            }
        };
        drive_chunks(start, tokens, (m_sess, sm_count), run).map(|_| ())
    }

    /// The multiprocessors the prefill arena was admitted on, 0 before there is one.
    pub(super) fn prefill_sm_count(&self) -> usize {
        self.prefill.as_ref().map_or(0, |arena| arena.nsm)
    }

    pub(super) fn record_feed(&mut self, p0: usize, ns: u64) {
        self.prefill_report.push_step(StepRecord {
            p0,
            rows: 1,
            kind: StepKind::Feed,
            ns,
            status: 0,
        });
    }

    /// Runs one prefill chunk at p0: open, clear, body, status-read, record and publish. The final
    /// status read gates publication. KV8 also uses blocking causal-length writes before each
    /// attention tile. Every error after the chunk opens poisons the state.
    pub(super) fn run_chunk(&mut self, p0: usize, rows: &[u32]) -> Result<(), EngError> {
        use super::prefill::{
            ChunkBufs, ChunkModel, ChunkRows, ChunkSparse, ChunkViews, ChunkWeights,
        };
        use super::prefill_driver::{Q36ChunkCtx, Q36ChunkFamily, check_chunk_start, chunk_ids};
        use super::prefill_plan::ChunkSlot;
        use crate::family::prefill::chunk_loop::{ChunkOrder, StatusClear, drive_chunk};

        #[cfg(test)]
        let kernel_class = self.chunk_kernel_class;
        let Self {
            state,
            prefill,
            mixers,
            moe,
            globals,
            context,
            stream,
            res,
            widths,
            prefill_report,
            started,
            ..
        } = self;
        // 1. Host checks. Nothing touches the device before all of them pass.
        check_chunk_start(p0, state.tokens())?;
        let arena = prefill
            .as_ref()
            .ok_or_else(|| EngError::BadRequest("prefill chunk: no prefill arena".to_owned()))?;
        let m = rows.len();
        let chunk_rows = ChunkRows::new(p0, m, state.layout().kv.capacity, arena.m_sess())?;
        let ids = chunk_ids(rows, widths.verdict)?;
        let shared_types: Vec<super::prefill::TieredTypes> = self
            .tiered
            .as_ref()
            .map(|runtime| runtime.borrow().types())
            .unwrap_or_default();
        let weights = match globals.embed {
            super::resources::GlobalWeight::Native(embed) => {
                ChunkWeights::new(mixers.weights(), moe, embed).with_shared(&shared_types)
            }
            super::resources::GlobalWeight::Tiled(_) => {
                return Err(EngError::BadRequest(
                    "prefill chunk: the embedding is not a native table".to_owned(),
                ));
            }
        };
        // 2. The chunk parts, still before any device state change: a refusal leaves the state
        //    untouched.
        let views = ChunkViews::new(arena.list(), arena.arena())?;
        let ids_range = views.get(ChunkSlot::IdsTok)?;
        let bufs = ChunkBufs::new(
            views,
            arena.part().range(0, arena.part_bytes())?,
            arena.nsm(),
            arena.m_sess(),
        )?
        .with_kv8_staging(arena.kv8_staging()?);
        let model = ChunkModel::new(&res.table, &res.geometry, &res.dims, weights)?
            .with_inv_freq(res.inv_freq.as_ref());
        // 3. From here every error poisons.
        *started = true;
        let opened = std::time::Instant::now();
        // The sparse projection is a preflight product too (built from `res` before the window).
        let sparse = res
            .sparse
            .as_ref()
            .map(|sp| ChunkSparse::new(sp, &res.dims.shape.kinds));
        // The tiered chunk arm runs for a session whose start asked for it and whose file it can
        // read (`tiered_load::tiered_chunk_arm`).
        let tiered_chunk = self.tiered.as_ref().filter(|_| self.tiered_chunk);
        let mut fam = Q36ChunkFamily::new(
            tiered_chunk,
            #[cfg(test)]
            kernel_class,
        );
        let mut ctx = Q36ChunkCtx {
            state,
            launch: Launch {
                ctx: context,
                stream,
            },
            ids: &ids,
            ids_range,
            model: &model,
            bufs: &bufs,
            chunk_rows,
            sparse,
        };
        // Qwen3.6 opens and commits per chunk, clearing status before staging ids; the shared
        // chunk loop runs the calls and this step reports from its hooks.
        let order = ChunkOrder {
            open_window: true,
            clear_status: StatusClear::BeforeInputs,
        };
        let mut parts = 0usize;
        let outcome = drive_chunk(
            &mut fam,
            &mut ctx,
            (p0, m),
            order,
            |_, _| Ok(()),
            |fam, _| {
                parts = fam.segmented_parts;
                Ok(())
            },
            |status| {
                // The status read completed the stream, so the serve-phase marks (if armed) are
                // readable now; nothing prints when the knob is off. The elapsed read comes
                // first so the recorded step time excludes the share line's queries and print.
                let ns = u64::try_from(opened.elapsed().as_nanos()).unwrap_or(u64::MAX);
                super::prefill::phase_timing::serve::end()?;
                prefill_report.push_step(StepRecord {
                    p0,
                    rows: m,
                    kind: StepKind::Chunk,
                    ns,
                    status,
                });
                Ok(())
            },
        );
        prefill_report.note_segmented_parts(parts);
        outcome.inspect_err(|_| {
            ctx.state.poison();
            super::prefill::phase_timing::serve::discard();
        })?;
        if std::env::var_os("Q36_TIERED_TRACE").is_some_and(|v| v == "1") {
            eprintln!(
                "chunk-close p0={p0} m={m}: {:.0} ms",
                opened.elapsed().as_secs_f64() * 1e3
            );
        }
        // R3: the chunk committed [p0, p0 + m) and its sketch cells are queued; the
        // selection-eligible prefix grows with it, but only when this chunk continues
        // it exactly (interrupted or gapped prefill keeps the smaller prefix).
        if let Some(sp) = res.sparse.as_ref() {
            sp.note_prefill(p0, m);
        }
        Ok(())
    }

    /// Turns the chunked prefill arm of a tiered session on or off. The start sets it before the
    /// arena is admitted.
    pub(crate) fn set_tiered_chunk(&mut self, on: bool) {
        self.tiered_chunk = on;
    }

    /// Whether the step runs the tiered MoE path, whose prefix reuse is experimental.
    pub(super) fn is_tiered(&self) -> bool {
        self.tiered_mode
    }

    pub(crate) fn last_prefill_report(&self) -> &PrefillReport {
        &self.prefill_report
    }

    /// The session's admitted prefill arena (test-only). The golden arms read `m_sess` and the
    /// built table through it to assert that the verdict and the real arena agree.
    #[cfg(test)]
    pub(super) fn test_prefill_arena(&self) -> Option<&PrefillArena> {
        self.prefill.as_ref()
    }

    pub(super) fn note_feed_rows(&mut self, verdict: &ChunkVerdict, rows: usize) {
        self.prefill_report.note_feed_rows(verdict, rows);
    }

    pub(super) fn take_job_line(&mut self) -> Option<String> {
        self.prefill_report.take_job_line()
    }

    pub(super) fn record_prefill_piece(&mut self, tokens: usize, began: std::time::Instant) {
        let ns = u64::try_from(began.elapsed().as_nanos()).unwrap_or(u64::MAX);
        self.prefill_report.record_piece(tokens, ns);
    }

    fn refill_prefill_report(&mut self) {
        let (arena_bytes, part_bytes, budget_bytes) = match self.prefill.as_ref() {
            Some(arena) => (arena.bytes(), arena.part_bytes(), arena.budget()),
            None => (0, 0, 0),
        };
        self.prefill_report.refill(
            usize::try_from(self.m_sess_cap).unwrap_or(usize::MAX),
            arena_bytes,
            part_bytes,
            budget_bytes,
            self.state.layout().kv.mode,
            self.layout,
            self.capture_on,
        );
    }

    /// The state layout, for the entry-byte charge of a prefix save.
    pub(super) fn state_layout(&self) -> &StateLayout {
        self.state.layout()
    }

    /// Load-time numerical terms derived from the bound weights, canonical per-visit layout,
    /// transform metadata, RoPE/YaRN parameters, and kernel switches. They do not depend on KV
    /// capacity, disk/park tiers, or pinned pools. An empty weights identity returns `None`.
    pub(super) fn numerical_terms(
        &self,
    ) -> Option<crate::family::execution_identity::NumericalTerms> {
        let attn = &self.res.dims.shape.attn;
        qwen36_load_numerical_terms(
            &self.prefix_identity.weights,
            self.state.layout(),
            self.state.kv_transform(),
            (attn.rotary_dim, attn.theta, attn.head_dim),
            self.res.yarn.as_ref(),
            self.context,
            vec![
                format!("kv8_chunked={}", self.kv8_chunked_prefill),
                format!("weight_layout={:?}", self.layout),
                format!("sparse={}", self.res.sparse.is_some()),
            ],
        )
    }

    /// Zeroes the session state (see `ResidentState::reset`) and leaves it `Valid`. Only a device
    /// write that failed in the middle of the reset leaves it `Poisoned`.
    pub(crate) fn reset_state(&mut self) -> Result<(), EngError> {
        // Exempt from `state_usable`: the one recovery of a failed commit must not be refused by
        // the state it recovers.
        self.state.reset(&self.stream)?;
        // R3: the position restarts at zero; the sketch-valid prefix follows (the
        // re-appends rewrite every consumed cell, but the binding stays honest).
        if let Some(sp) = self.res.sparse.as_ref() {
            sp.note_restore(0);
        }
        if let Some(pool) = self.prefix_pins.as_mut() {
            pool.invalidate()?;
        }
        self.refill_prefill_report();
        Ok(())
    }

    /// Poisons the state as a failed step does. Test builds only: the fault injection of the
    /// eager window uses it.
    #[cfg(test)]
    pub(super) fn poison_state(&mut self) {
        self.state.poison();
    }

    /// The committed state as a host value, for the checkpoint store.
    pub(crate) fn export_state(&self) -> Result<ExportedState, EngError> {
        self.state.export_state(&self.stream)
    }

    /// Replaces the committed state with `exported`: every restore goes through here.
    pub(crate) fn import_state(&mut self, exported: &ExportedState) -> Result<(), EngError> {
        self.state.import_state(&self.stream, exported)?;
        // R3: the checkpoint restored the KV planes and the position, but NOT the
        // sparse sketch (it belongs to this session's SparseExec): the sketch-valid
        // prefix rewinds with it, so a stale sketch cell is never selectable.
        if let Some(sp) = self.res.sparse.as_ref() {
            sp.note_restore(exported.tokens);
        }
        if let Some(pool) = self.prefix_pins.as_mut() {
            pool.invalidate()?;
        }
        self.refill_prefill_report();
        Ok(())
    }

    /// Whether this load overrode the head to tiles (the decode-only hybrid). With that override,
    /// the final norm emits the tiled pack and the vendored head matmul reads it.
    fn head_is_tiled(&self) -> bool {
        matches!(self.globals.head, HeadWeight::Tiled(_))
    }

    fn view(&self, slot: Slot) -> Result<DeviceRange<'a>, EngError> {
        let res: &'a StepResources = self.res;
        let index = res
            .plan
            .index(slot)
            .ok_or_else(|| EngError::BadRequest(format!("step: the plan has no slot {slot:?}")))?;
        res.arena.tensor(index)
    }

    /// The routing ranges of the MoE block of the layers whose residual input is buffer `parity`
    /// (0 is `ResidA`, 1 is `ResidB`).
    fn route_bufs(&self, parity: usize) -> Result<RouteBufs<'_>, EngError> {
        let view = |slot| self.view(slot);
        Ok(RouteBufs {
            resid_in: view(resid_in(parity))?,
            resid_out: view(resid_out(parity))?,
            norm_row: view(Slot::NormRow)?,
            logits: view(Slot::RouterLogits)?,
            ids: view(Slot::TopkId)?,
            weights: view(Slot::TopkWeight)?,
            shared_gate: view(Slot::SharedGate)?,
            status: self.state.step_status()?,
        })
    }

    /// Whether this load overrode the expert stacks to tiles (the tiled-experts hybrid). With
    /// that override, the MoE blocks run the Tiled per-slot form over the plan's fp16 packs.
    fn moe_is_tiled(&self) -> bool {
        self.moe
            .first()
            .is_some_and(|w| matches!(w.gate, StackWeights::Tiled(_)))
    }

    /// The buffers of the MoE block of the layers whose residual input is buffer `parity` (0 is
    /// `ResidA`, 1 is `ResidB`).
    fn moe_buffers(&self, parity: usize) -> Result<MoeBuffers<'_>, EngError> {
        let view = |slot| self.view(slot);
        Ok(MoeBuffers {
            route: self.route_bufs(parity)?,
            expert: ExpertBufs {
                // The packs follow the plan: the fp16 packs of the Tiled plan, the padded q8_1
                // packs of the Native plan - or, in the tiled-experts hybrid, the plan's dead
                // fp16 slots beside the native ones, because the overridden stacks read them.
                packs: if self.res.plan.index(Slot::Q8Moe).is_some() && !self.moe_is_tiled() {
                    Packs::Q8 {
                        moe: view(Slot::Q8Moe)?,
                        down: view(Slot::Q8Down)?,
                        shared: view(Slot::Q8Shared)?,
                    }
                } else {
                    Packs::Xf {
                        moe: view(Slot::XfMoe)?,
                        down: view(Slot::XfDown(0))?,
                        shared: view(Slot::XfShared)?,
                    }
                },
                expert_gu: view(Slot::ExpertGu)?,
                expert_down: view(Slot::ExpertDown)?,
                shared_gu: view(Slot::SharedGu)?,
                shared_out: view(Slot::SharedOut)?,
            },
        })
    }

    /// Runs one token: feeds `token` at the next position, optionally reads the logits row back,
    /// and returns the device argmax token. With `want_logits` true, the row is in
    /// [`Self::row_bytes`] afterwards. The call refuses a `token` outside the sampler vocabulary (a
    /// padding row of the padded head) before any device write, so the state stays idle.
    pub(crate) fn run_token(&mut self, token: u32, want_logits: bool) -> Result<u32, EngError> {
        self.run_token_output(token, want_logits, false)
    }

    /// Feeds `token` without reading the row back and scores the device row for `selected` through
    /// the shared compact row-score kernel. One 60-byte readback and one synchronization, the same
    /// contract as every other compact stepper. The vocabulary row stays on the card. Refuses a
    /// sampler width outside `2..=vocab` before the token has any device effect.
    pub(super) fn compact_score_row(
        &mut self,
        token: u32,
        selected: u32,
        sampler_vocab: usize,
    ) -> Result<Option<crate::family::scoring::CompactRow>, EngError> {
        let vocab = self.res.dims.shape.vocab;
        if !(2..=vocab).contains(&sampler_vocab) {
            return Err(EngError::BadRequest(format!(
                "score: sampler vocabulary {sampler_vocab} is outside 2..={vocab}"
            )));
        }
        self.run_token(token, false)?;
        let row = self.view(Slot::Logits)?;
        crate::family::step::stepper::compact_row_from_device_range(
            self.context,
            &self.stream,
            row,
            vocab,
            sampler_vocab,
            selected,
        )
        .map(Some)
    }

    fn run_token_output(
        &mut self,
        token: u32,
        want_logits: bool,
        want_shortlist: bool,
    ) -> Result<u32, EngError> {
        let ran = self.run_token_inner(token, want_logits, want_shortlist);
        if ran.is_err() {
            self.abort_tiered_token();
        }
        ran
    }

    /// Drops what a failed token left in the tiered host (a layer that never reached its
    /// `finish_layer` would refuse every later token). A plain step has no runtime: nothing to do.
    fn abort_tiered_token(&self) {
        if let Some(runtime) = self.tiered.as_ref() {
            runtime.borrow_mut().abort_token();
        }
    }

    /// The host waits the tiered runtime made in the token that just ended (none on a plain step).
    fn take_tiered_syncs(&self) -> HostSyncs {
        self.tiered
            .as_ref()
            .map_or_else(HostSyncs::default, |runtime| {
                runtime.borrow_mut().take_syncs()
            })
    }

    /// The token of [`Self::run_token`], whose failure the caller cleans up after.
    fn run_token_inner(
        &mut self,
        token: u32,
        want_logits: bool,
        want_shortlist: bool,
    ) -> Result<u32, EngError> {
        check_token_id(token, self.widths.verdict)?;
        if self.tiered_mode && self.tiered.is_none() {
            return Err(EngError::BadRequest(
                "step: a tiered step needs attach_tiered before its first token".to_owned(),
            ));
        }
        // The stage instruments the plain gguf MoE arm only, so it refuses the layouts it
        // cannot record (silently partial picks would poison the measurement).
        if self.route_stage_on && self.tiered_mode {
            return Err(EngError::BadRequest(
                "step: Q36_ROUTE_STAGE covers the plain MoE arm only, not tiered".to_owned(),
            ));
        }
        let plan = self.resolve_token_readback_plan(want_logits, want_shortlist)?;
        // The start block is written at a committed boundary (the state is idle), then the step
        // is admitted; a refused write queues nothing. The marks stop reading meanwhile: the
        // elapsed queries are legal only after this token's read-back.
        self.started = true;
        if let Some(marks) = self.marks.as_mut() {
            marks.readable = false;
        }
        self.write_start(token)?;
        let admitted = self.state.enqueue_rows(STEP_ROWS)?;
        let mut entered = 0;
        // The layer trace needs per-layer readbacks, which cannot live inside a captured
        // graph: a traced run stays EAGER and claims one step index for its layers.
        let trace_step = if super::super::trace::trace_enabled() {
            super::super::trace::begin_step()
        } else {
            None
        };
        let mode = if trace_step.is_some() {
            Mode::Eager
        } else {
            next_mode(
                self.graph.is_some(),
                self.warmed,
                self.capture_on,
                self.refused,
            )
        };
        let ran = match mode {
            Mode::Replay => self.replay().map(|()| HowRan::Captured),
            Mode::Capture => self.capture_once(admitted.admit_pos, &mut entered),
            Mode::Eager => self
                .run_body(admitted.admit_pos, &mut entered, trace_step)
                .map(|()| HowRan::Eager),
        };
        let how = match ran {
            Ok(how) => how,
            Err(error) => return Err(self.fail(entered, error)),
        };
        let pair = self.read_back(&plan).inspect_err(|_| self.state.poison())?;
        self.record_route_stage()?;
        if let Some(marks) = self.marks.as_mut() {
            marks.readable = true;
            marks.logged_tokens = marks.logged_tokens.saturating_add(1);
        }
        let should_log = self
            .marks
            .as_ref()
            .is_some_and(|m| m.logged_tokens <= 4 || m.logged_tokens.is_multiple_of(32));
        if should_log && let Some(times) = self.section_times()? {
            eprintln!(
                "q36 section_timing whole_ms={:.4} sum_ms={:.4} ratio={:.4} embed_ms={:.4} tail_ms={:.4}",
                times.whole_ms(),
                times.extrapolated_ms(),
                times.whole_ratio(),
                times.embed_ms(),
                times.tail_ms()
            );
        }
        // The post-read-back decision is `decide`'s: a flagged row keeps a filler token and
        // hands its exact status to `commit_step`, a clean row commits and yields its token,
        // and a clean row with a token outside the sampler vocabulary poisons.
        let token = match decide(pair, self.widths.verdict) {
            Decision::BadToken(token) => {
                self.state.poison();
                return Err(bad_token_error(token));
            }
            Decision::Commit { token, status } => {
                // A non-zero status is refused here and poisons the state; the error has the
                // class of the wrapper (4, 8, 1, 2 in that order).
                self.state.commit_step(STEP_ROWS, status)?;
                token
            }
        };
        if matches!(how, HowRan::Eager) {
            self.warmed = true;
        }
        if self.tiered_mode {
            self.end_tiered_token()?;
        }
        let report = match reported_outcome(how, self.refused) {
            CaptureOutcome::Eager => eager_report(&plan),
            CaptureOutcome::Captured => captured_report(&plan),
            CaptureOutcome::RefusedFellBackToEager => refused_report(&plan),
        };
        self.report = with_host_syncs(report, self.take_tiered_syncs());
        Ok(token)
    }

    /// The token boundary of the tiered mode, after the token committed: policy P, the bank
    /// fills, the counters. A failure poisons the state: the bank and the policy may disagree.
    fn end_tiered_token(&mut self) -> Result<(), EngError> {
        let ended = match self.tiered.as_ref() {
            Some(runtime) => runtime.borrow_mut().end_token(),
            None => Err(EngError::BadRequest(
                "step: the tiered runtime is not attached".to_owned(),
            )),
        };
        match ended {
            Ok(report) => {
                self.tiered_report = report;
                Ok(())
            }
            Err(error) => {
                self.state.poison();
                Err(error)
            }
        }
    }

    /// Resolves the read-back plan for a token, preserving the logits-width validation order.
    fn resolve_token_readback_plan(
        &self,
        want_logits: bool,
        want_shortlist: bool,
    ) -> Result<ReadbackPlan, EngError> {
        let plan = self.readback_plan(want_logits)?;
        if !want_shortlist {
            return Ok(plan);
        }
        let v = self.res.dims.shape.vocab;
        match (self.open_mass.is_some(), self.draw.is_some()) {
            (true, _) => ReadbackPlan::open_shortlist(v),
            (false, true) => ReadbackPlan::drawn_shortlist(v),
            (false, false) => ReadbackPlan::shortlist(v),
        }
    }

    /// Reads and stores one token's staged MoE routes for an active `Q36_ROUTE_STAGE`.
    fn record_route_stage(&mut self) -> Result<(), EngError> {
        let Some(stage) = self.route_stage.as_mut() else {
            return Ok(());
        };
        // The one host readback of the stage (see `RouteStage`): the stream is drained by
        // `read_back`, so this single `read_at` rides that sync and adds no wait of its own.
        // A failure poisons like `read_back`'s own does, and the step index is claimed only
        // after a successful read so the ring never shows a gap.
        let picks = read_staged_route(stage, &self.stream).inspect_err(|_| self.state.poison())?;
        let step = crate::family::route_stage::begin_step();
        if step < 2 {
            let first = picks.first().expect("stage readback has layer 0");
            let last = picks.last().expect("stage readback has the last layer");
            eprintln!(
                "q36 route stage: step {step}: {} layers; layer 0 ids {:?} weights {:?} \
                 gate {:.4}; layer {} ids {:?}",
                picks.len(),
                first.ids,
                first.weights,
                first.shared_gate,
                picks.len() - 1,
                last.ids
            );
        }
        crate::family::route_stage::store(step, picks);
        Ok(())
    }

    /// The read-back plan of one token. The row buffer is head-wide (the `lm_head` writes the
    /// padded head), so the plan takes the head width, not the sampler width of the verdict.
    fn readback_plan(&self, want_logits: bool) -> Result<ReadbackPlan, EngError> {
        ReadbackPlan::new(self.res.dims.shape.vocab, want_logits)
    }

    /// The marked groups of the section plan, for the report lines of the device rows. Empty for a
    /// step without marks.
    pub(super) fn marked_groups(&self) -> &[MarkedGroup] {
        self.marks
            .as_ref()
            .map(|marks| marks.plan.groups.as_slice())
            .unwrap_or(&[])
    }

    /// The section readings of the last completed token, or `None` for a step without marks. Valid
    /// after a token's read-back completes. The replay (or the eager body) that recorded the timing
    /// events has then finished, so the elapsed queries find completed records.
    pub(super) fn section_times(&self) -> Result<Option<SectionTimes>, EngError> {
        let Some(marks) = &self.marks else {
            return Ok(None);
        };
        if !marks.readable {
            // Refused by host state, not by a native query: a query on unfinished or
            // never-recorded events (600/400) would latch the backend terminal.
            return Err(EngError::BadRequest(
                "section timing: no completed marked token to read".to_owned(),
            ));
        }
        let embed = marks.embed_start.elapsed_ms_since(&marks.embed_end)?;
        let tail = marks.tail_start.elapsed_ms_since(&marks.end)?;
        let whole = marks.whole_start.elapsed_ms_since(&marks.end)?;
        let groups = marks
            .groups
            .iter()
            .map(|(start, end)| start.elapsed_ms_since(end))
            .collect::<Result<Vec<_>, _>>()?;
        let mixer_ms = marks
            .groups
            .iter()
            .zip(&marks.mixer_end)
            .map(|((start, _), mixer_end)| start.elapsed_ms_since(mixer_end))
            .collect::<Result<Vec<_>, _>>()?;
        let core_ms = if marks.core_marks_on {
            marks
                .core
                .iter()
                .map(|(start, end)| start.elapsed_ms_since(end))
                .collect::<Result<Vec<_>, _>>()?
        } else {
            // The core pair was never recorded: zeros keep the readings shaped (the split is
            // an opt-in attribution run; a never-recorded event must never be queried).
            vec![0.0; marks.core.len()]
        };
        let head_ms = marks.head_start.elapsed_ms_since(&marks.head_end)?;
        let (router_ms, experts_ms) = if marks.moe_subs {
            (
                marks
                    .mixer_end
                    .iter()
                    .zip(&marks.router_end)
                    .map(|(moe_start, router_end)| moe_start.elapsed_ms_since(router_end))
                    .collect::<Result<Vec<_>, _>>()?,
                marks
                    .router_end
                    .iter()
                    .zip(&marks.experts_end)
                    .map(|(router_end, experts_end)| router_end.elapsed_ms_since(experts_end))
                    .collect::<Result<Vec<_>, _>>()?,
            )
        } else {
            // The MoE sub-split was not armed: empty readings (a never-recorded event must
            // never be queried).
            (Vec::new(), Vec::new())
        };
        marks
            .plan
            .reconcile(
                embed,
                tail,
                &groups,
                FineSplit {
                    mixer_ms,
                    core_ms,
                    head_ms,
                    router_ms,
                    experts_ms,
                },
                whole,
            )
            .map(Some)
    }

    /// The start block of the step: the token, at the position of the committed rows. A token
    /// outside the sampler vocabulary is refused before `write_step_params`, so nothing is
    /// written and the state is not poisoned by the refusal.
    fn write_start(&mut self, token: u32) -> Result<(), EngError> {
        check_token_id(token, self.widths.verdict)?;
        let too_big = |what| EngError::BadRequest(format!("step: the {what} does not fit an i32"));
        let token = i32::try_from(token).map_err(|_| too_big("token"))?;
        let pos = i32::try_from(self.state.tokens()).map_err(|_| too_big("position"))?;
        self.state
            .write_step_params(&self.stream, &StepParams::new(token, pos)?)
    }

    /// Applies the failure rule of `verdict.rs`: take the step back, or poison.
    fn fail(&mut self, entered: usize, error: EngError) -> EngError {
        match action_for(entered) {
            FailureAction::Cancel => match self.state.cancel_enqueue() {
                Ok(()) => error,
                Err(cancel) => cancel,
            },
            FailureAction::Poison => {
                self.state.poison();
                error
            }
        }
    }

    /// The body of a token. CONTRACT: it only ENQUEUES ops of `step_ops::token_ops` on the owned
    /// stream, through the enqueue-only wrappers. It makes no device allocation, copies nothing to
    /// or from the host, reads no device word, and waits for nothing. It does allocate on the HOST:
    /// each call builds the op list and the two sets of views. Those host allocations do not touch
    /// the stream and stay uncaptured. One named exception is the `INFERENCE_CUDA_SYNC_EACH`
    /// branch, an eager debug mode. `readback::check_mode` refuses that mode together with a
    /// capture. Another named exception is the section marks. `record_timing` and its
    /// `is_capturing` query run in the body. Inside a capture window, the record becomes an
    /// event-record node of the graph. Outside a capture window, it becomes an eager record. The
    /// start block is written before the
    /// body, and the read-back follows it. `entered` counts the ops entered, the failing one
    /// included. Opt-in research activation capture is another eager-only exception: one
    /// synchronous read after Moe(19), before arena reuse. The capture-preserving stage
    /// (`Q36_ROUTE_STAGE`, `route_stage`) is enqueue-only like the rest of the body. Its per-layer
    /// D2D staging copies enqueue on the owned stream and become memcpy nodes of a captured graph.
    /// The host readback runs after the body, beside `read_back`. Thus it does NOT force eager
    /// and is the production shape.
    fn run_body(
        &self,
        admit_pos: usize,
        entered: &mut usize,
        trace_step: Option<u32>,
    ) -> Result<(), EngError> {
        let bufs = Some([self.moe_buffers(0)?, self.moe_buffers(1)?]);
        let params = self.state.word(Word::StepParams)?;
        for op in token_ops(self.res.table.len()) {
            *entered += 1;
            // The mark record comes after the count, so a failed record counts as the op it
            // precedes (only the first op's failure still finds nothing launched, which a
            // count of one reports as cancelable).
            if let Some(marks) = &self.marks {
                marks.record_before(op, &self.stream)?;
            }
            self.run_op(op, admit_pos, bufs.as_ref(), params, trace_step)?;
            #[cfg(feature = "research-activation")]
            if let StepOp::Moe(super::super::activation::LAYER) = op {
                self.capture_activation(admit_pos)?;
            }
            if let Some(marks) = &self.marks {
                marks.record_after(op, &self.stream)?;
            }
            if self.sync_each
                && let Err(error) = self.stream.synchronize()
            {
                // The op was queued and the sync error is a device fault, not a refused
                // launch: `entered == 1` here would make `fail` treat the step as "nothing
                // ran" and take it back, so the failed sync counts as having entered the
                // next op and the failure rule poisons instead.
                *entered = entered_after_failed_sync(*entered);
                return Err(error);
            }
        }
        Ok(())
    }

    /// Attempts the one capture of the body. The holds are a local here: the returned graph keeps
    /// them for its life, and eager tokens hold nothing. The body runs inside the window through
    /// the enqueue-only wrappers. A succeeded capture stores the graph and replays it in the same
    /// token, because a capture records but does not run. A refused capture (the one non-terminal
    /// refusal of the device capture) discards the attempt's op count. It also reruns the body
    /// eagerly in the same token (re-recording any events) and sets the sticky refusal. Every other
    /// error goes back to the caller to fail on.
    fn capture_once(&mut self, admit_pos: usize, entered: &mut usize) -> Result<HowRan, EngError> {
        self.context.ensure_iq_expert_tables()?;
        let holds = vec![self.res.arena.hold(), self.context.workspace_hold()?];
        crate::family::mem::alloc_sampler::sample_once("q36_graph_before");
        let attempt = self.context.capture(
            &self.stream,
            CapturePlan {
                pins: self.pins,
                holds,
            },
            || self.run_body(admit_pos, entered, None),
        );
        crate::family::mem::alloc_sampler::sample_once("q36_graph_after");
        match fold_capture(
            attempt,
            crate::kernels::cuda::is_capture_refusal,
            entered,
            &mut self.refused,
        )? {
            Some(graph) => {
                self.graph = Some(graph);
                self.replay()?;
                Ok(HowRan::Captured)
            }
            None => {
                self.run_body(admit_pos, entered, None)?;
                Ok(HowRan::Refused)
            }
        }
    }

    /// Replays the stored graph on the owned stream (the graph is borrowed in its own scope).
    fn replay(&mut self) -> Result<(), EngError> {
        let Self { graph, stream, .. } = self;
        match graph {
            Some(graph) => graph.launch(stream),
            None => Err(EngError::BadRequest("step: no graph to replay".to_owned())),
        }
    }

    /// The trace dump of one decode layer: the post-mixer, pre-MoE residual row (`resid_in` of the
    /// MoE buffers, f32 `[hidden]`) as `step{S}_layer{L}.f32`. It runs only under
    /// `Q36_LAYER_TRACE_DIR` (the caller holds the `Option`). `read_at` orders the copy on the
    /// stream, so the row is final on return.
    fn trace_moe_row(
        &self,
        launch: &Launch<'_>,
        bufs: &MoeBuffers<'_>,
        step: u32,
        layer: usize,
    ) -> Result<(), EngError> {
        self.trace_row(launch, &bufs.route.resid_in, step, layer)
    }

    fn trace_row(
        &self,
        launch: &Launch<'_>,
        resid: &DeviceRange<'_>,
        step: u32,
        layer: usize,
    ) -> Result<(), EngError> {
        let row = super::trace::f32_range(launch, resid)?;
        super::super::trace::write_step_row(step, layer, &row)
    }

    fn run_op(
        &self,
        op: StepOp,
        admit_pos: usize,
        bufs: Option<&[MoeBuffers<'_>; 2]>,
        params: DeviceRange<'_>,
        trace_step: Option<u32>,
    ) -> Result<(), EngError> {
        let (ctx, s) = (self.context, &self.stream);
        let packs = || {
            bufs.ok_or_else(|| {
                EngError::BadRequest("step: the plan holds no pack buffers".to_owned())
            })
        };
        match op {
            StepOp::Begin => {
                ctx.step_begin(s, params)?;
                Ok(())
            }
            StepOp::Embed => {
                let ids = self.state.step_field(StepField::TokenId)?;
                let x = self.view(resid_in(0))?;
                let status = self.state.step_status()?;
                match self.globals.embed {
                    EmbedWeight::Tiled(weight) => ctx.embed(
                        s,
                        EmbedCall {
                            weight,
                            ids,
                            x,
                            status,
                            m: STEP_ROWS,
                        },
                    ),
                    EmbedWeight::Native(weight) => ctx.embed_native(
                        s,
                        EmbedNativeCall {
                            weight,
                            ids,
                            x,
                            status,
                            m: STEP_ROWS,
                        },
                    ),
                }
            }
            StepOp::Mixer(layer) => {
                let io = BlockIo {
                    resid: self.view(resid_in(layer))?,
                    admit_pos,
                };
                // The attention-core pair of the finer split: `None` on unmarked layers (the
                // pair is one extra event node per marked group per replay). Opt-in via
                // `Q36_SECTION_CORE_MARKS=1`: an event node BETWEEN the block's dependent
                // kernels costs real replay time on small GPUs (measured +30ms on the Xavier
                // over 20 groups), unlike the boundary events, so the default rig stays clean
                // and the core/proj split is an explicit attribution run.
                let core_marks = self.marks.as_ref().and_then(|marks| {
                    if !marks.core_marks_on {
                        return None;
                    }
                    marks
                        .group_index(layer)
                        .map(|at| (&marks.core[at].0, &marks.core[at].1))
                });
                self.mixers.run_block(s, &self.state, layer, io, core_marks)
            }
            StepOp::Moe(layer) if self.tiered_mode => {
                let runtime = self.tiered.as_ref().ok_or_else(|| {
                    EngError::BadRequest("step: the tiered runtime is not attached".to_owned())
                })?;
                let launch = Launch { ctx, stream: s };
                let bufs = &packs()?[layer % 2];
                if let Some(step) = trace_step {
                    self.trace_moe_row(&launch, bufs, step, layer)?;
                }
                runtime
                    .borrow_mut()
                    .run_layer(&launch, layer, bufs, &self.moe_dims)
            }
            StepOp::Moe(layer) => {
                let weights = self.moe.get(layer).ok_or_else(|| {
                    EngError::BadRequest(format!("step: layer {layer} has no MoE weights"))
                })?;
                let launch = Launch { ctx, stream: s };
                let bufs = &packs()?[layer % 2];
                if let Some(step) = trace_step {
                    self.trace_moe_row(&launch, bufs, step, layer)?;
                }
                let sub = self
                    .marks
                    .as_ref()
                    .filter(|m| m.moe_subs)
                    .and_then(|m| m.group_index(layer).map(|at| (m, at)));
                let block =
                    run_moe_block_marked(&launch, weights, bufs, &self.moe_dims, |op| match &sub {
                        Some((m, at)) => m.record_moe_sub(op, *at, s),
                        None => Ok(()),
                    });
                if block.is_ok()
                    && let Some(stage) = &self.route_stage
                {
                    stage_route_layer(ctx, s, stage, layer, &bufs.route)?;
                }
                block
            }
            StepOp::FinalNorm => self.final_norm(),
            StepOp::LmHead => self.lm_head(),
            StepOp::Argmax => {
                // The logits row of a traced step feeds the top-2 margin check (the near-tie
                // question of the chunk-split diagnostic); `read_at` orders on the stream.
                if let Some(step) = trace_step {
                    let launch = Launch { ctx, stream: s };
                    let row = super::trace::f32_range(&launch, &self.view(Slot::Logits)?)?;
                    super::super::trace::write_step_logits(step, &row)?;
                }
                ctx.argmax(
                    s,
                    ArgmaxCall {
                        n: self.widths.argmax_n,
                        logits: self.view(Slot::Logits)?,
                        part: self.view(Slot::ArgmaxPart)?,
                        params,
                        result: Some(self.state.word(Word::ResultPair)?),
                    },
                )
            }
            StepOp::Advance => ctx.step_advance(s, params, STEP_ROWS as u32),
        }
    }

    fn final_norm(&self) -> Result<(), EngError> {
        self.norm_row_with(NormRowArgs {
            h: self.view(final_resid(self.res.table.len()))?,
            norm_out: self.view(Slot::FinalNormRow)?,
        })
    }

    fn norm_row_with(&self, args: NormRowArgs<'_>) -> Result<(), EngError> {
        let NormRowArgs { h, norm_out } = args;
        let norm = self.globals.output_norm;
        let weight = norm.range(0, norm.bytes())?;
        match self.layout {
            WeightLayout::Tiled => self.context.add_norm_pack(
                &self.stream,
                AddNormCall {
                    m: STEP_ROWS,
                    n: self.res.geometry.hidden,
                    eps: self.res.geometry.eps,
                    h,
                    delta: None,
                    weight,
                    xf: self.view(Slot::XfFinal)?,
                    norm_out: None,
                },
            ),
            // The fused producer must write an f32 row beside the pack: the native plan's OWN
            // FinalNormRow slot. Writing NormRow here would have broken no lifetime (its native
            // lifetime covers FINAL_NORM and live slots never share bytes) - it silently repurposed
            // the router-input value slot as scratch, a latent bug the moment NormRow's lifetime
            // tightens to its true need.
            //
            // The decode-only tiled-head hybrid: when the load overrode the head to tiles, the
            // final norm emits the tiled pack beside the f32 row (the vendored head matmul reads
            // the pack, not the row), the same producer shape as the tiled layout.
            WeightLayout::Native if self.head_is_tiled() => self.context.add_norm_pack(
                &self.stream,
                AddNormCall {
                    m: STEP_ROWS,
                    n: self.res.geometry.hidden,
                    eps: self.res.geometry.eps,
                    h,
                    delta: None,
                    weight,
                    xf: self.view(Slot::XfFinal)?,
                    norm_out: Some(norm_out),
                },
            ),
            WeightLayout::Native => self.context.add_rmsnorm_q8(
                &self.stream,
                AddNormQ8Call {
                    rows: 1,
                    n: self.res.geometry.hidden,
                    eps: self.res.geometry.eps,
                    h,
                    delta: None,
                    weight,
                    norm_out,
                    q8: self.view(Slot::Q8Final)?,
                },
            ),
        }
    }

    fn lm_head(&self) -> Result<(), EngError> {
        // The pack slot is resolved INSIDE each arm: the plain native plan's xf slot is dead
        // bytes (the matvec head never reads it), and a lookup before the match is only needed
        // by the arms that use it.
        let y = self.view(Slot::Logits)?;
        match self.globals.head {
            HeadWeight::Tiled(head) => self.context.matmul(
                &self.stream,
                Projection {
                    weight: head,
                    first_row: 0,
                    rows: head.n_rows(),
                },
                MatmulIo {
                    xf: self.view(Slot::XfFinal)?,
                    y,
                    m: STEP_ROWS,
                },
            ),
            HeadWeight::Native(head) => self.context.matvec_native(
                &self.stream,
                head,
                self.view(Slot::Q8Final)?,
                y,
                STEP_ROWS,
            ),
        }
    }

    /// The defined read-back point: queue the pair copy and its event. Read the logits row on
    /// request (this call waits for the stream). Then read the pair (its event is complete).
    fn read_back(&mut self, plan: &ReadbackPlan) -> Result<ResultPair, EngError> {
        if plan.shortlist {
            self.context.shortlist(
                &self.stream,
                ShortlistCall {
                    k: shortlist::K,
                    logits: self.view(Slot::Logits)?,
                    scratch: self.view(Slot::ArgmaxPart)?,
                    n: self.widths.verdict,
                },
            )?;
        }
        if let (true, Some(inv_temperature)) = (plan.mass, self.open_mass) {
            self.context.shortlist_mass(
                &self.stream,
                ShortlistMassCall {
                    k: shortlist::K,
                    logits: self.view(Slot::Logits)?,
                    scratch: self.view(Slot::ArgmaxPart)?,
                    n: self.widths.verdict,
                    inv_temperature,
                },
            )?;
        }
        if let (true, Some(draw)) = (plan.draw, self.draw) {
            self.queue_draw(draw)?;
        }
        let pair_range = self.state.word(Word::ResultPair)?;
        self.context
            .copy_word_to_host(&self.stream, pair_range, &self.word)?;
        self.stream.record(&self.event)?;
        if let Some(bytes) = plan.logits_bytes {
            let row = self.view(Slot::Logits)?;
            let out = &mut self.logits_bytes[..bytes];
            row.buffer().read_at(&self.stream, row.offset(), out)?;
        }
        if plan.shortlist {
            let part = self.view(Slot::ArgmaxPart)?;
            let offset = part
                .offset()
                .checked_add(shortlist::RESULT_OFFSET)
                .ok_or_else(|| {
                    EngError::MemoryPlan("shortlist readback offset overflows".to_owned())
                })?;
            part.buffer()
                .read_at(&self.stream, offset, &mut self.shortlist_bytes)?;
        }
        if plan.mass {
            let part = self.view(Slot::ArgmaxPart)?;
            let offset = part
                .offset()
                .checked_add(shortlist::MASS_OFFSET)
                .ok_or_else(|| EngError::MemoryPlan("mass readback offset overflows".to_owned()))?;
            part.buffer()
                .read_at(&self.stream, offset, &mut self.mass_bytes)?;
        }
        let value = self.word.read_after(&self.event)?;
        Ok(ResultPair {
            token: value.token,
            status: StepStatus(value.status),
        })
    }

    /// Queues the draw from the ranked shortlist into the result pair. The drawn id replaces the
    /// argmax in the pair's token word. The status bits are OR-ed into its status word. The log
    /// probability goes to the four spare bytes after the mass partials of the scratch.
    fn queue_draw(&mut self, draw: ShortlistDraw) -> Result<(), EngError> {
        let pair = self.state.word(Word::ResultPair)?;
        let part = self.view(Slot::ArgmaxPart)?;
        let record = part
            .offset()
            .checked_add(shortlist::RESULT_OFFSET)
            .ok_or_else(|| EngError::MemoryPlan("shortlist record offset overflows".to_owned()))?;
        let spare = part
            .offset()
            .checked_add(shortlist::MASS_SCRATCH_BYTES)
            .ok_or_else(|| EngError::MemoryPlan("shortlist spare offset overflows".to_owned()))?;
        let entries = shortlist::K;
        let call = SampleShortlistCall {
            token: pair.buffer().range(pair.offset(), 4)?,
            status: pair.buffer().range(pair.offset() + 4, 4)?,
            logprob: part.buffer().range(spare, 4)?,
            entries: part.buffer().range(record, entries * 8)?,
            flag: part.buffer().range(record + entries * 8, 4)?,
            count: entries.min(self.widths.verdict),
            draw,
        };
        self.context.sample_shortlist(&self.stream, call)
    }

    /// Returns None before any step for a request that needs the full host sampler.
    pub(super) fn try_device_shortlist_token(
        &mut self,
        token: u32,
        sampler: &mut Sampler,
        sampler_vocab: usize,
    ) -> Result<Option<u32>, EngError> {
        let vocab_matches = sampler_vocab == self.widths.verdict;
        if !self.shortlist_on {
            return Ok(None);
        }
        if !self.sync_each
            && vocab_matches
            && let Some(d) = crate::family::decode_step::draw::try_draw_masked_opt(
                sampler,
                sampler_vocab,
                |mask, s| {
                    let _ = self.run_token_output(token, false, false)?;
                    let logits = self.view(Slot::Logits)?;
                    self.masked_draw
                        .draw_range(self.context, &self.stream, logits, mask, s, sampler_vocab)
                        .map(Some)
                },
            )?
        {
            return Ok(Some(d));
        }
        if sampler.blocks_unmasked_device_draw() {
            return Ok(None);
        }
        // A zero `top_p` keeps the top token alone, as on the host.
        let kept = crate::family::decode_step::draw::kept_params(sampler.params(), sampler_vocab);
        if !device_sampling_supported(kept, self.sync_each, vocab_matches) {
            if sampler.open_unconstrained_draw_on_device()
                && device_open_supported(sampler.params(), self.sync_each, vocab_matches)
            {
                return self
                    .open_device_token(token, sampler, sampler_vocab)
                    .map(Some);
            }
            return Ok(None);
        }
        if sampler.can_take_device_greedy(false, true) {
            let selected = self.run_token(token, false)?;
            sampler.accept_device_greedy(selected)?;
            return Ok(Some(selected));
        }
        if sampler.capture_armed() {
            // Only the host walk records the candidates of a draw.
            return Ok(None);
        }
        self.draw = Some(ShortlistDraw {
            temperature: kept.temperature() as f32,
            top_k: kept.top_k() as usize,
            top_p: kept.top_p() as f32,
            seed: sampler.seed(),
            position: self.state.tokens() as u64,
        });
        let drawn = self.run_token_output(token, false, true);
        self.draw = None;
        let drawn = drawn?;
        sampler.accept_device_draw(drawn)?;
        Ok(Some(drawn))
    }

    /// One open-vocabulary token: the device ranks the top twenty and adds the softmax mass of the
    /// row. The sampler draws from them. It reads the full logits row only for a draw its
    /// certificate cannot settle.
    fn open_device_token(
        &mut self,
        token: u32,
        sampler: &mut Sampler,
        sampler_vocab: usize,
    ) -> Result<u32, EngError> {
        let temperature = sampler.params().temperature();
        self.open_mass = Some((1.0 / temperature) as f32);
        let ran = self.run_token_output(token, false, true);
        self.open_mass = None;
        ran?;
        let candidates = crate::family::step::tail::decode_shortlist(
            &self.shortlist_bytes,
            self.widths.verdict,
        )?;
        let mass: f64 = self
            .mass_bytes
            .as_chunks::<8>()
            .0
            .iter()
            .map(|part| f64::from_le_bytes(*part))
            .sum();
        sampler.sample_open_shortlist(&candidates, sampler_vocab, mass, || {
            let row = self.view(Slot::Logits)?;
            let bytes = f32_bytes(sampler_vocab)?;
            let out = &mut self.logits_bytes[..bytes];
            row.buffer().read_at(&self.stream, row.offset(), out)?;
            // The padded head rows beyond the sampler vocabulary are not candidates.
            let mut values = self.logits_values();
            values.truncate(sampler_vocab);
            Ok(values)
        })
    }

    pub(super) fn compact_rows_device(
        &mut self,
        inputs: &[u32],
        selected: &[u32],
        sampler_vocab: usize,
    ) -> Result<Option<Vec<crate::family::scoring::CompactRow>>, EngError> {
        use crate::family::step::stepper;
        let Some(limit) =
            super::executor::piece_of(&self.chunk_ready(), self.tokens(), self.prefill_sm_count())
        else {
            return Ok(None);
        };
        let vocab = self.res.dims.shape.vocab;
        if !stepper::check_compact_batch(inputs.len(), selected.len(), vocab, sampler_vocab, limit)?
        {
            return Ok(None);
        }
        self.run_chunk(self.tokens(), inputs)?;
        let arena = self.prefill.as_ref().expect("chunked arena checked");
        let hidden = super::prefill::ChunkViews::new(arena.list(), arena.arena())?
            .get(super::prefill_plan::ChunkSlot::Hidden)?;
        let (d, eps) = (self.res.geometry.hidden, self.res.geometry.eps);
        let io = (self.context, &self.stream, arena.arena());
        if let HeadWeight::Native(head) = self.globals.head
            && let Some(rows) = stepper::score_arena_native_head_rows(
                io,
                hidden,
                (d, eps),
                (self.globals.output_norm, head),
                (selected, sampler_vocab),
            )?
        {
            return Ok(Some(rows));
        }
        let stride = d * F32;
        stepper::score_chunk_rows(self.context, &self.stream, selected, sampler_vocab, |row| {
            self.norm_row_with(NormRowArgs {
                h: hidden.slice(row * stride, stride)?,
                norm_out: self.view(Slot::FinalNormRow)?,
            })?;
            self.lm_head()?;
            self.view(Slot::Logits)
        })
        .map(Some)
    }
    /// The last logits row as values (a new vector). Needs a run with `want_logits`, or it holds
    /// the bytes of an earlier run.
    pub(super) fn logits_values(&self) -> Vec<f32> {
        let (values, _) = self.logits_bytes.as_chunks::<F32>();
        values
            .iter()
            .map(|bytes| f32::from_le_bytes(*bytes))
            .collect()
    }

    /// The last logits row as little-endian f32 bytes, for hashing without a conversion.
    pub(crate) fn row_bytes(&self) -> &[u8] {
        &self.logits_bytes
    }

    /// The direct width admitted by this step's prefill arena, capped at the currently
    /// qualified composed trunk width. Larger caller windows are chunked exactly by the host.
    pub(super) fn direct_window_rows(&self) -> usize {
        self.prefill.as_ref().map_or(1, |arena| {
            crate::family::step::qualified_direct_rows(arena.m_sess())
        })
    }

    /// Whether this step can run batched multi-sequence decode windows. Enabled by default, with
    /// opt-out via `Q36_BATCHED_WINDOW=0`/`false`/`off`/`no`.
    pub(super) fn can_batch_window(&self) -> bool {
        #[cfg(feature = "research-activation")]
        if self.activation.borrow().is_some() {
            return false;
        }
        self.batched_window
            && self.direct_window_rows() >= 2
            && self.layout == WeightLayout::Native
            && matches!(
                self.globals.embed,
                super::resources::GlobalWeight::Native(_)
            )
            && !self.tiered_mode
            && self.res.paged.is_none()
            && self.res.sparse.is_none()
            && check_window_kv_transform_unarmed(self.state.kv_transform(), []).is_ok()
            && !self.head_is_tiled()
            && !self.moe_is_tiled()
            && self.shortlist_on
            && self.marks.is_none()
            && !self.sync_each
            && !self.route_stage_on
            && !super::super::trace::trace_enabled()
    }

    /// Steps two or more sequence parts together in exact chunks at the runtime direct width. Draws
    /// each sequence's next token on the device from its own sampler.
    pub(super) fn step_parts_drawn_impl(
        &mut self,
        parts: &mut [&mut seq_part::SeqPart<'a>],
        tokens: &[u32],
        samplers: &[&Sampler],
    ) -> Result<Vec<u32>, EngError> {
        use crate::family::decode_step::window::{WindowScratch, window_chunk_ranges};

        let total = parts.len();
        if total < 2 || total != tokens.len() || total != samplers.len() {
            return Err(EngError::BadRequest(
                "window decode requires at least 2 parts with matching tokens and samplers"
                    .to_owned(),
            ));
        }
        let kv_mode = self.state.layout().kv.mode;
        let HeadWeight::Native(head) = self.globals.head else {
            return Err(EngError::BadRequest(
                "window decode requires a native head weight".to_owned(),
            ));
        };
        let super::resources::GlobalWeight::Native(embed) = self.globals.embed else {
            return Err(EngError::BadRequest(
                "window decode requires a native embedding table".to_owned(),
            ));
        };
        if self.prefill.is_none() {
            return Err(EngError::BadRequest(
                "window decode requires an admitted prefill arena".to_owned(),
            ));
        }
        check_window_kv_transform_unarmed(
            self.state.kv_transform(),
            parts.iter().map(|p| p.state.kv_transform()),
        )?;
        // Pre-validate every part and ensure WindowScratch once across the whole window before
        // launching chunk 0, so a late-chunk validation or OOM failure never leaves an earlier
        // chunk committed.
        let mut positions = Vec::with_capacity(total);
        let mut ids_i32 = Vec::with_capacity(total);
        let mut step_params = Vec::with_capacity(total);
        for (part, &tok) in parts.iter().zip(tokens) {
            check_token_id(tok, self.widths.verdict)?;
            part.state.check_block(&self.stream)?;
            if part.state.layout().kv.mode != kv_mode {
                return Err(EngError::BadRequest(
                    "window decode: part KV mode differs from step".to_owned(),
                ));
            }
            let pos = part.state.tokens();
            if pos >= part.cells() {
                return Err(EngError::ContextLimit(format!(
                    "window decode: position {pos} reaches {} cells",
                    part.cells()
                )));
            }
            let tok_i = i32::try_from(tok).map_err(|_| {
                EngError::BadRequest(format!("window decode: token {tok} overflows i32"))
            })?;
            let pos_i = i32::try_from(pos).map_err(|_| {
                EngError::BadRequest(format!("window decode: position {pos} overflows i32"))
            })?;
            step_params.push(StepParams::new(tok_i, pos_i)?);
            positions.push(pos);
            ids_i32.push(tok_i);
        }
        let delta_layers = self.state.layout().delta.layers;
        let attn_layers = self.state.layout().kv.layers;
        let direct = self.direct_window_rows();
        if direct < 2 {
            return Err(EngError::BadRequest(
                "a batched window needs a direct width of at least two rows".into(),
            ));
        }
        WindowScratch::ensure(
            &mut self.window,
            self.context,
            total.min(direct),
            self.rules.sampler_vocab,
            head.n_rows(),
            delta_layers,
            attn_layers,
        )?;
        let mut drawn = Vec::with_capacity(total);
        for (start, len) in window_chunk_ranges(total, direct) {
            let chunk = self.step_window_sub(
                &mut parts[start..start + len],
                &ids_i32[start..start + len],
                &positions[start..start + len],
                &step_params[start..start + len],
                &samplers[start..start + len],
                head,
                embed,
                kv_mode,
            )?;
            drawn.extend(chunk);
        }
        Ok(drawn)
    }

    #[allow(clippy::too_many_arguments)]
    fn step_window_sub(
        &mut self,
        parts: &mut [&mut seq_part::SeqPart<'a>],
        ids_i32: &[i32],
        positions: &[usize],
        step_params: &[StepParams],
        samplers: &[&Sampler],
        head: &'a crate::kernels::cuda::NativeWeight,
        embed: &'a crate::kernels::cuda::NativeWeight,
        kv_mode: KvMode,
    ) -> Result<Vec<u32>, EngError> {
        use super::prefill::{
            ChunkBufs, ChunkModel, ChunkRows, ChunkRun, ChunkViews, ChunkWeights, WindowTables,
            run_window_body,
        };
        use super::prefill_plan::ChunkSlot;
        use crate::family::decode_step::{draw::route, state_layout::Plane};
        use crate::kernels::cuda::resident::multi_row::KvRow;

        let m = parts.len();
        let delta_layers = self.state.layout().delta.layers;
        let attn_layers = self.state.layout().kv.layers;
        let arena = self.prefill.as_ref().expect("checked in caller");
        let window = self.window.as_ref().expect("ensured in caller");
        let views = ChunkViews::new(arena.list(), arena.arena())?;
        let ids_range = views.get(ChunkSlot::IdsTok)?;
        let bufs = ChunkBufs::new(
            views,
            arena.part().range(0, arena.part_bytes())?,
            arena.nsm(),
            arena.m_sess(),
        )?;
        let weights = ChunkWeights::new(self.mixers.weights(), &self.moe, embed);
        let model = ChunkModel::new(&self.res.table, &self.res.geometry, &self.res.dims, weights)?
            .with_inv_freq(self.res.inv_freq.as_ref());
        let chunk_rows = ChunkRows::new(0, m, m, arena.m_sess())?;
        let run = ChunkRun::new(&self.state, &model, &bufs, chunk_rows)?;

        // Enqueue every sequence's StepParams and state book entry; any failure from here poisons
        // every part in the window.
        self.started = true;
        for (enqueued, (part, params)) in parts.iter_mut().zip(step_params).enumerate() {
            if let Err(err) = part
                .state
                .write_step_params_enqueue(&self.stream, params)
                .and_then(|()| part.state.enqueue_rows(STEP_ROWS).map(|_| ()))
            {
                for p in parts.iter_mut().take(enqueued + 1) {
                    p.state.poison();
                }
                return Err(err);
            }
        }

        let outcome: Result<(Vec<u32>, Option<i32>), EngError> = (|| {
            window.status.write_at_enqueue(&self.stream, 0, &[0u8; 4])?;
            let id_bytes: Vec<u8> = ids_i32.iter().flat_map(|id| id.to_le_bytes()).collect();
            ids_range
                .buffer()
                .write_at_enqueue(&self.stream, ids_range.offset(), &id_bytes)?;

            let mut state_layers = Vec::with_capacity(delta_layers * 2);
            for ord in 0..delta_layers {
                let mut row_ranges = Vec::with_capacity(m);
                for part in parts.iter() {
                    row_ranges.push(part.state.delta_conv(0, ord)?);
                }
                state_layers.push(row_ranges);
            }
            for ord in 0..delta_layers {
                let mut row_ranges = Vec::with_capacity(m);
                for part in parts.iter() {
                    row_ranges.push(part.state.delta_rec(0, ord)?);
                }
                state_layers.push(row_ranges);
            }
            let mut state_built =
                window.state_rows_layers(self.context, &self.stream, &state_layers)?;
            let rec = state_built.split_off(delta_layers);
            let conv = state_built;

            let mut kv_layers = Vec::with_capacity(attn_layers);
            for ord in 0..attn_layers {
                let mut rows = Vec::with_capacity(m);
                for part in parts.iter() {
                    let k_codes = part.state.kv_plane(ord, Plane::K)?;
                    let v_codes = part.state.kv_plane(ord, Plane::V)?;
                    let (k_scales, v_scales) = match kv_mode {
                        KvMode::Int8G32 => (
                            part.state.kv_plane(ord, Plane::KScales)?,
                            part.state.kv_plane(ord, Plane::VScales)?,
                        ),
                        KvMode::Fp16 => (k_codes, v_codes),
                    };
                    rows.push(KvRow {
                        k_codes,
                        k_scales,
                        v_codes,
                        v_scales,
                        step: part.state.word(Word::StepParams)?,
                        cells: part.cells(),
                    });
                }
                kv_layers.push(rows);
            }
            let kv = window.kv_rows_layers(self.context, &self.stream, &kv_layers)?;

            let tables = WindowTables {
                conv,
                rec,
                kv,
                kv_mode,
            };
            let launch = Launch {
                ctx: self.context,
                stream: &self.stream,
            };
            let status_range = window.status.range(0, size_of::<i32>())?;
            run_window_body(&launch, &run, status_range, &tables)?;

            let norm_w = self
                .globals
                .output_norm
                .range(0, self.globals.output_norm.bytes())?;
            self.context.add_rmsnorm_q8(
                &self.stream,
                AddNormQ8Call {
                    rows: m,
                    n: self.res.geometry.hidden,
                    eps: self.res.geometry.eps,
                    h: run.views().get(ChunkSlot::Hidden)?,
                    delta: None,
                    weight: norm_w,
                    norm_out: run.views().get(ChunkSlot::X)?,
                    q8: run.views().get(ChunkSlot::Q8X)?,
                },
            )?;
            let logits_range = window.logits.range(0, m * window.head_rows * F32)?;
            self.context.matvec_native_invariant(
                &self.stream,
                head,
                run.views().get(ChunkSlot::Q8X)?,
                logits_range,
                m,
            )?;
            let routes: Vec<_> = positions
                .iter()
                .zip(samplers)
                .map(|(&pos, sampler)| {
                    route(
                        sampler,
                        pos as u64,
                        shortlist::WIDE_K,
                        self.rules.sampler_vocab,
                    )
                })
                .collect();
            let mut status_ranges = Vec::with_capacity(1 + m);
            status_ranges.push(window.status.range(0, size_of::<i32>())?);
            for part in parts.iter() {
                status_ranges.push(part.state.step_status_range()?);
            }
            window.draw.draw_checking_statuses(
                self.context,
                &self.stream,
                &window.logits,
                &routes,
                &status_ranges,
            )
        })();

        match outcome {
            Ok((drawn, fault)) => {
                if let Some(fault) = fault {
                    for part in parts.iter_mut() {
                        part.state.poison();
                    }
                    return Err(crate::family::graph_state::book::status_error(fault));
                }
                for part in parts.iter_mut() {
                    part.state.commit_step(STEP_ROWS, 0)?;
                }
                Ok(drawn)
            }
            Err(err) => {
                for part in parts.iter_mut() {
                    part.state.poison();
                }
                Err(err)
            }
        }
    }
}

#[cfg(test)]
#[path = "shortlist_bench.rs"]
mod shortlist_bench;

#[path = "prefix_disk.rs"]
mod prefix_disk;
#[path = "prefix_runtime.rs"]
mod prefix_runtime;

#[path = "seq_part.rs"]
pub(super) mod seq_part;

#[cfg(test)]
#[path = "prefix_quality_device_tests.rs"]
mod prefix_quality;

impl Drop for QwenResidentStep<'_> {
    fn drop(&mut self) {
        // Work may still be queued behind the last token. A failed synchronize latches the backend,
        // and every owner below checks the latch before it frees, so the error needs no other
        // handling here and `drop` must not panic.
        let _synced = self.stream.synchronize();
    }
}

/// Shared load-time numerical identity for single-card [`QwenResidentStep`] and multi-card
/// [`super::card_session::CardSession`] loads. An empty `weights` string returns `None`.
pub(super) fn qwen36_load_numerical_terms(
    weights: &str,
    layout: &StateLayout,
    kv_transform: KvTransformMeta,
    attn_rope: (usize, f32, usize),
    yarn: Option<&crate::family::yarn_policy::YarnPolicy>,
    ctx: &CudaContext,
    mut switches: Vec<String>,
) -> Option<crate::family::execution_identity::NumericalTerms> {
    use crate::family::execution_identity::{push_cuda_delta_switches, push_cuda_gemm_switches};
    use crate::family::step::snapshot::{SnapshotShape, StepEncoding};
    if weights.is_empty() {
        return None;
    }
    let step_layout = layout.canonical_step_layout().ok()?;
    let shape = SnapshotShape::from_layout(&step_layout, 0)
        .ok()?
        .with_visit_transforms(vec![kv_transform; layout.kv.layers])
        .ok()?;
    let (rotary_dim, theta, head_dim) = attn_rope;
    let rope_digest =
        crate::family::yarn_policy::YarnPolicy::rope_digest(rotary_dim, theta, head_dim, yarn);
    let mut unproven = Vec::new();
    push_cuda_gemm_switches(&mut switches, ctx);
    if layout.delta.layers > 0 {
        push_cuda_delta_switches(&mut switches, &mut unproven);
    }
    let mut terms = shape.numerical_terms(
        weights.to_string(),
        super::prefix::qwen36_numeric_path(layout, kv_transform),
        StepEncoding::Cuda { rope_digest },
        switches,
    );
    terms.unproven = unproven;
    Some(terms)
}
