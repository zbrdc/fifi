//! The trunk executor of the lineage runs on the device. It steps a chunk of token rows through a
//! model's layer-list visits (56 for the looped model, 40 for the routed-expert model). The walk
//! and the chunk mixers live in [`prefill`]. This module holds the step, its state, and the one-row
//! mixers for a decode step (a chunk of one row).
//!
//! For the looped model, the trunk matches the CPU reference
//! (`crate::family::qwen::sensenova::step::token`) visit for visit. mHC visits keep both streams,
//! route twice (attn, ffn) through the router table, and end with `cur = 0.5 * (a + b)`. A visit
//! whose physical layer first enters the mHC range resets the streams from `cur`. A loop revisit of
//! that physical layer resets the streams again, as the vendor graph does. Plain visits
//! residual-add the branch (fused into the post norm) and the FFN output. The FFN addition
//! uses a two-buffer rotation because `row_add` writes a distinct `out`.
//!
//! A loop revisit shares the same physical weights but owns its own state. So the GDN recurrent
//! state, conv rings, and attention caches are per-VISIT and sized once in [`open`]. The caller
//! gathers the embedding row (the Flash-Next pattern: the table stays on the host). It passes
//! that row to [`LoopStep::decode`] with the position. The logits row stays on the device.
//!
//! The executor allocates every buffer once in [`LoopStep::open`]. A decode step works in the first
//! row of the chunk's scratch. A step queues its kernel list and returns without synchronizing (the
//! caller drains via [`LoopStep::stream`]). Thus a later capture slice replays that same list.

use std::cell::{Cell, RefCell};
use std::rc::Rc;
use std::sync::Arc;

use crate::EngError;
use crate::family::mem::moe_evict::MoeEvictReport;
use crate::family::mem::moe_heat::MoeHeatReport;
use crate::family::mem::resource_ledger::{
    PooledKvVmmTelemetryInput, ResourceLedger, VmmAdmission,
};
use crate::family::project::cuda::CudaWeights;
pub(crate) use crate::family::project::cuda::WeightsBacking;
use crate::family::session::Kept;
use crate::family::step::derived_attention::cuda_runtime as drv_rt;
use crate::family::step::expert_store::{self, CompactedExpertStore};
use crate::family::step::moe_heat_gpu::{StepMoeHeat, routed_visit_map_and_expert_bytes};
use crate::family::step::progressive_kv::{self as prog_kv, StepProgressiveKvCoordinator};
#[cfg(test)]
use crate::family::step::recipe::Forward;
use crate::family::step::recipe::{Layer, Mixer};
use crate::family::step::rows::Map;
use crate::family::step::spec_host::VerifySpecState;
use crate::family::step::state::{AsyncStageOwner, State, VisitStateSpec};
use crate::family::step::stepper::{
    WholeStackExpertResidency, ensure_whole_stack_experts_exclusive,
    validate_whole_stack_host_mapped_bytes, whole_stack_routed_expert_residency,
};
use crate::family::step::tail::Tail;
use crate::family::step::{attend, delta, input_rows, keep, mamba};
use crate::kernels::cuda::resident::embed::EmbedTable;
#[cfg(test)]
use crate::kernels::cuda::resident::quantize_q8_1::q8_1_bytes;
use crate::kernels::cuda::resident::step_params::{
    OFFSET_KV_LEN, OFFSET_POS, OFFSET_STATUS, STEP_PARAMS_BYTES, StepParams, ensure_rows,
};
use crate::kernels::cuda::{CudaContext, DeviceBuffer, DeviceRange, DeviceStream, NativeWeight};
use crate::kernels::vmm_core::VmmSwitchConfig;

use crate::family::step::cow_kv::{
    StepCowAttend, StepCowPart, StepCowPool, after_decode_cow_dormant_opt, bind_step_gguf_identity,
    cow_prog_kv, ensure_cow_writable_opt, open_step_state_cow_or_dormant,
    put_back_with_cow_dormant, seal_prefill_cow_dormant_opt, step_can_capture_graph,
};
use crate::family::step::dormant_exec::{
    self, DormantExecConfig, DormantMode, DormantPhysicalPlan, DormantSessionGuard,
    StepDormantExecutor, StepPlanSpec, plan_step_rows_with_ledger,
};
#[cfg(test)]
use crate::family::step::dormant_exec::{DormantStepReport, step_bytes_per_position};
use crate::family::step::loop_shape::{LoopShape, RopePlan, yarn_inv_freq};
use crate::family::step::moe;
use crate::family::step::trunk_recipe::{Blocks, Model, Visit, layers};
use crate::family::yarn_policy::YarnPolicy;

#[cfg(all(test, target_os = "linux"))]
pub(crate) mod dense_window;
#[cfg(all(test, feature = "native-cuda"))]
mod dsa_step_tests;
#[cfg(all(test, feature = "native-cuda"))]
mod gated_ngram_tests;
#[cfg(all(test, feature = "native-cuda", target_os = "linux"))]
mod latent_mixed_tests;
#[cfg(all(test, feature = "native-cuda"))]
pub(crate) mod paired;
mod prefill;
mod sessions;
#[cfg(all(test, feature = "native-cuda"))]
mod ungated_latent_tests;

#[cfg(test)]
pub(crate) use prefill::PREFILL_ROWS;
pub(crate) use sessions::{LoopPart, LoopPrefixPath, step_pooled_sessions_from_env};

const F32: usize = size_of::<f32>();
pub(crate) const MAX_SPLITS: usize = 128;

/// A piece of the trunk's carried state for the parity rigs. The visit index names a row of their
/// tables through the derived `Debug` alone.
#[cfg(all(test, feature = "native-cuda"))]
#[expect(
    dead_code,
    reason = "read by the derived Debug, which dead code analysis ignores"
)]
#[derive(Debug)]
pub(crate) enum Carried {
    Hidden,
    K(usize),
    V(usize),
    Rec(usize),
    Ring(usize),
}

#[cfg(test)]
type StageTrace = Vec<(String, Vec<f32>)>;

#[cfg(all(test, target_os = "linux"))]
pub(crate) enum DenseStageEnd {
    Transfer,
    CacheOnly,
    Logits,
}

/// The trunk executor: the resolved weights, the per-visit state, and the scratch rows. Built
/// once per engine. [`Self::reset`] starts a new session on the same buffers, and `decode` runs
/// one token.
pub(crate) struct LoopStep<'a> {
    /// Recorded decode whole-step, token-tail, and per-layer trunk graphs (`tail_vocab` coupled).
    /// Declared first so graphs drop before the buffers and stream they use.
    pub(super) graphs: crate::family::step::replay::StepGraphCache<
        crate::family::step::replay::DecodeReplayBuckets,
    >,
    /// Opt-in multi-sequence decode window CUDA graph cache (`FIFI_STEP_WINDOW_GRAPH`), keyed by
    /// row count, table capacities, cascade prefix, and KV format. Dropped before buffers/stream.
    window_replays: crate::family::step::replay::ReplaySlot<
        crate::family::decode_step::window::WindowGraphKey,
        usize,
    >,
    /// Opt-in two-bank in-graph whole-step timing marks (`FIFI_STEP_SECTION_TIMING=1`). Declared
    /// after `graphs` so captured graphs drop before their timing events.
    section_marks: Option<RefCell<crate::family::step::section_timing::StepSectionMarks>>,
    /// The token tail for an embedding table held on the device.
    tail: Option<Tail>,
    /// Active single-token decode position during capture/execution for bucketed split-KV sizing.
    decode_pos_override: Cell<Option<usize>>,
    decode_trunk_graph: Cell<bool>,
    /// Opt-in multi-layout CUDA graph cache, per-row recurrent checkpoints, device-staged taps,
    /// and GPU argmax state for speculative verification (dropped before buffers).
    verify_spec: Option<VerifySpecState>,
    verify_window_active: Cell<bool>,
    trace_active: Cell<bool>,
    ctx: Rc<CudaContext>,
    stream: DeviceStream,
    weights: WeightsBacking<'a>,
    /// One layer per trunk visit: a loop revisit names the tensors of its physical layer again
    /// and carries its own state.
    layers: Vec<Layer>,
    delta_dims: delta::Dims,
    attn_dims: attend::Dims,
    attn_slot_dims: Vec<attend::Dims>,
    attn_slot_window: Vec<Option<usize>>,
    dense_ff: usize,
    shared_ff: usize,
    has_gate: bool,
    head_index: usize,
    output_norm_index: Option<usize>,
    gated_site: Option<crate::family::step::site::GatedSpec>,
    ungated: crate::family::step::moe_ungated::UngatedStepState,
    gdn_form: delta::GdnHeadsForm,
    ngram: Option<crate::family::step::input_rows::LoopStepNgramRuntime>,
    softcap: Option<f32>,
    embed_norm_eps: Option<f32>,
    shape: LoopShape,
    streams: usize,
    mixed_site: Option<MixedSiteConfig>,
    latent: Option<attend::latent::LatentExtension>,
    ffn_join: crate::family::step::ffn::Join,
    forward_steer: Option<crate::family::step::recipe::ForwardSteerConfig>,
    derived_weights: Option<CudaWeights>,
    recurrence: Option<(crate::family::kv_disk::RecurrenceDescriptor, usize)>,
    default_session_park_mode: crate::family::session_park::SessionParkMode,
    headroom_bytes: u64,
    #[cfg(test)]
    stage_trace: RefCell<Option<StageTrace>>,
    #[cfg(test)]
    trace_rows: Cell<usize>,
    family: &'static str,
    routing: Routing,
    /// The widths and the rows of a routed feed-forward, for a model that has one.
    moe: Option<(moe::Dims, moe::Scratch)>,
    /// Optional Mamba-2 mixer geometry and single-row scan output buffer (`OFFSET_STATUS` is the
    /// shared step-scoped nonfinite word, cleared once per step by `step_begin`).
    mamba_dims: Option<mamba::MambaDims>,
    mamba_scan: Option<DeviceBuffer>,
    mamba_ssd: Option<DeviceBuffer>,
    dsa_dims: Option<attend::dsa::Dims>,
    /// Optional sigmoid routing rule for `Forward::RoutedUngated` 2-matrix ReLU² MoE layers.
    ungated_moe_rule: Option<moe::SigmoidRule>,
    spec: StepPlanSpec,
    cache_rows: usize,
    ceiling_cells: usize,
    /// Upper bound for elastic KV pool growth (model trained context or explicit `--context-limit`).
    trained_ceiling_cells: usize,
    /// Session count funded by `open_planned_with_experts`, if planned (`None` for direct opens).
    funded_sessions: Option<usize>,
    /// Monotonic generation bumped whenever `expert_store` reallocates or compacts any bank,
    /// forcing stale graphs on inactive [`LoopPart`]s to invalidate on swap.
    expert_generation: u64,
    /// Last observed `StepCowPool::backing_generation()` for strict CUDA Graph invalidation.
    cow_backing_generation: u64,
    /// Last observed `State::backing_generation()` for strict CUDA Graph invalidation.
    state_backing_generation: u64,
    /// The execution owner's accounting publication point; see `AccountingSlot`.
    accounting: crate::family::mem::accounting_report::AccountingSlot,
    /// Last published shared-CoW slab accounting signature, so occupancy/liveness changes that
    /// leave the backing generation unchanged still republish at the owner boundary.
    cow_accounting_signature: Cell<Option<u64>>,
    /// Physical tier placement admitted for this step (`None` for direct opens or dormant recall,
    /// whose existing [`DormantPhysicalPlan`] remains authoritative).
    planned_tier_plan: Option<dormant_exec::StepKvTierPlan>,
    /// Planned per-category requirement at admission for `(GlobalKv, SlidingWindowKv,
    /// RecurrentState)`, published as `finalized_requirement_bytes` at the owner boundary.
    planned_categories: Option<(u64, u64, u64)>,
    /// Shared authoritative [`ResourceLedger`] created at open when `FIFI_CUDA_VMM=1` is opted in,
    /// reused by [`DeviceStepper`] and [`PooledSessions`] so VMM hooks never split accounting.
    vmm_ledger: Option<VmmAdmission>,
    /// Whole-stack host-mapped routed expert residency recorded by [`DeviceStepper`] onto its
    /// shared ledger when neither a tiered expert store nor VMM owns the same bytes.
    whole_stack_expert_residency: Option<WholeStackExpertResidency>,
    /// Shared ledger bound by [`DeviceStepper`], read by the accounting emitter when whole-stack
    /// host-mapped experts make the ledger's non-device rows authoritative for this step.
    accounting_ledger: RefCell<Option<Arc<ResourceLedger>>>,
    /// Resolved `FIFI_CUDA_VMM` tri-state configuration (strictly default-off until qualified).
    vmm_switch_cfg: VmmSwitchConfig,
    /// Whether attention layers carry `Int8G32` KV caches (`FIFI_STEP_KV_FORMAT=q8`).
    q8_kv: bool,
    /// Authoritative KV basis, sign diagonal, sink policy, and stored representation.
    kv_transform: crate::family::kv_format::KvTransformMeta,
    /// Whether batched multi-sequence decode windows are enabled (`FIFI_STEP_BATCHED_WINDOW`).
    batched_window: bool,
    /// Opt-in gate for unnormed dense rotary layers in batched windows
    /// (`FIFI_STEP_BATCHED_WINDOW_UNNORMED`, default off).
    batched_window_unnormed: bool,
    /// Whether multi-sequence decode window CUDA Graph capture/replay is enabled
    /// (`FIFI_STEP_WINDOW_GRAPH`, default off pending qualification).
    window_graph_enabled: bool,
    /// Whether single-pass short-context KV8 decode (`attn_q8_short_k`) is enabled
    /// (`FIFI_STEP_SHORT_Q8_DIRECT`, auto-on for discrete `sm_80+` CUDA).
    short_direct_q8: bool,
    /// High-water byte size of `cow_pool.window_rows_buf` seen by `window_replays` so orphaned
    /// graphs are reclaimed immediately on table-buffer growth.
    window_cow_buf_bytes: Cell<usize>,
    /// Reusable device scratch for batched multi-sequence decode windows (allocated lazily).
    window: Option<crate::family::decode_step::window::WindowScratch>,
    /// Scratch f32 k/v row buffers for F16 batched windows when `rows.kv_q8` is absent.
    window_kv_scratch: Option<(DeviceBuffer, DeviceBuffer)>,
    /// Bounded double-buffered pinned host stage, dedicated copy stream, and handoff fence for
    /// async snapshot DMA (`FIFI_STEP_PINNED_STAGE`, default ON).
    stage_owner: AsyncStageOwner,
    dormant: Option<Rc<StepDormantExecutor>>,
    derived: drv_rt::StepDerived,
    active_dormant_session: Option<DormantSessionGuard>,
    cow_pool: Option<StepCowPool>,
    active_cow: Option<StepCowPart>,
    /// Opt-in routed-MoE working-set heat observer (`FIFI_MOE_HEAT_TELEMETRY=exact|gpu|compare`).
    moe_heat: Option<StepMoeHeat>,
    /// Opt-in physical compacted-expert store (`FIFI_MOE_EVICT=1`). Declared after `graphs`
    /// and `verify_spec` so all recorded graphs drop before expert banks.
    expert_store: Option<CompactedExpertStore>,
    /// Maps trunk visit index -> dense routed-layer index `[0..routed_layers)` for `moe_heat`.
    visit_to_routed: Vec<Option<usize>>,
    /// Maps dense routed-layer index -> physical GGUF block index for `moe_heat_counts`.
    routed_layer_map: Vec<usize>,
    /// True while inside single-sequence or batched-window decode so `moe_heat` separates decode
    /// from prefill heat cleanly.
    moe_heat_is_decode: Cell<bool>,
    /// The projections' route: the f32 decode matvec over f32 rows, or the matvec over q8_1.
    dq: bool,
    /// The same choice for chunks of several rows.
    exact_chunks: bool,
    /// GDN state and conv rings, one slot per trunk visit (an attention visit's slot is
    /// unused; direct visit indexing keeps the mapping arithmetic-free).
    state: State,
    // scratch rows
    params: DeviceBuffer,
    ones_router: DeviceBuffer,
    inv_freq: DeviceBuffer,
    /// The scratch rows of a chunk, sized for the admitted prefill piece; a decode step works
    /// in the first row of each.
    rows: prefill::Rows,
}

/// How the two-stream range of a model mixes its streams.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Routing {
    pub(crate) pre_scale: f32,
    pub(crate) iterations: usize,
    pub(crate) fixed_identity: bool,
}

impl Routing {
    pub(crate) const PLAIN: Self = Self {
        pre_scale: 1.0,
        iterations: 1,
        fixed_identity: true,
    };
}

/// Parameters for a four-stream [`crate::family::step::recipe::Site::Mixed`] residual site.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct MixedSiteConfig {
    pub(crate) eps: f32,
    pub(crate) magnitude: f32,
}

/// Optional capability-driven trunk extensions shared across model families in [`LoopStep`].
pub(crate) struct StepExtensions {
    pub(crate) streams: usize,
    pub(crate) mixed_site: Option<MixedSiteConfig>,
    pub(crate) gated_site: Option<crate::family::step::site::GatedSpec>,
    pub(crate) static_hyper: Option<crate::family::step::site::StaticHyperSpec>,
    pub(crate) latent_ungated: Option<crate::family::step::moe_ungated::LatentUngatedConfig>,
    pub(crate) ungated_expert_store:
        Option<crate::family::step::expert_store_ungated::UngatedExpertStore>,
    pub(crate) gdn_form: delta::GdnHeadsForm,
    pub(crate) ngram: Option<crate::family::step::input_rows::LoopStepNgramSpec>,
    pub(crate) ffn_join: crate::family::step::ffn::Join,
    pub(crate) channel_delta: Option<crate::family::step::scratch::ChannelDeltaScratchSpec>,
    pub(crate) dsa_dims: Option<attend::dsa::Dims>,
    pub(crate) latent: Option<attend::latent::LatentExtension>,
    pub(crate) derived_weights: Option<CudaWeights>,
    pub(crate) forward_steer: Option<crate::family::step::recipe::ForwardSteerConfig>,
    pub(crate) recurrence: Option<(crate::family::kv_disk::RecurrenceDescriptor, usize)>,
}

impl Default for StepExtensions {
    fn default() -> Self {
        Self {
            streams: 1,
            mixed_site: None,
            gated_site: None,
            static_hyper: None,
            latent_ungated: None,
            ungated_expert_store: None,
            gdn_form: delta::GdnHeadsForm::default(),
            ngram: None,
            ffn_join: crate::family::step::ffn::Join::Swiglu,
            channel_delta: None,
            dsa_dims: None,
            latent: None,
            derived_weights: None,
            forward_steer: None,
            recurrence: None,
        }
    }
}

impl StepExtensions {
    pub(crate) fn validate(&self, family: &str) -> Result<(), EngError> {
        if self.streams == 0 {
            return Err(EngError::BadRequest(format!(
                "{family}: LoopStep streams must be at least 1"
            )));
        }
        if let Some(cfg) = self.mixed_site {
            if self.streams != crate::family::step::site::MIXED {
                return Err(EngError::BadRequest(format!(
                    "{family}: Site::Mixed requires {} streams, got {}",
                    crate::family::step::site::MIXED,
                    self.streams
                )));
            }
            if !cfg.eps.is_finite()
                || cfg.eps <= 0.0
                || !cfg.magnitude.is_finite()
                || cfg.magnitude <= 0.0
            {
                return Err(EngError::BadRequest(format!(
                    "{family}: Site::Mixed eps and magnitude must be finite and positive"
                )));
            }
        }
        if let Some(g) = &self.gated_site {
            if self.mixed_site.is_some() {
                return Err(EngError::BadRequest(format!(
                    "{family}: Site::Gated cannot be combined with Site::Mixed"
                )));
            }
            if self.streams != g.branches {
                return Err(EngError::BadRequest(format!(
                    "{family}: Site::Gated requires {} streams, got {}",
                    g.branches, self.streams
                )));
            }
        }
        if self.mixed_site.is_some() && self.ngram.is_some() {
            return Err(EngError::BadRequest(format!(
                "{family}: n-gram PLE rows cannot be combined with Site::Mixed"
            )));
        }
        if let Some(d) = self.channel_delta
            && (d.time_step_rank == 0 || d.heads == 0 || d.width == 0)
        {
            return Err(EngError::BadRequest(format!(
                "{family}: channel_delta dims must all be non-zero"
            )));
        }
        if let Some(d) = self.dsa_dims {
            attend::dsa::check_dims(family, d, 1, 0)?;
        }
        match self.ffn_join {
            crate::family::step::ffn::Join::ClampedRelu2 { .. } => {
                return Err(EngError::BadRequest(format!(
                    "{family}: ffn_join ClampedRelu2 is ungated and must use Forward::RoutedUngated"
                )));
            }
            crate::family::step::ffn::Join::Situ { beta, linear_beta }
                if !beta.is_finite() || !linear_beta.is_finite() =>
            {
                return Err(EngError::BadRequest(format!(
                    "{family}: ffn_join Situ betas must be finite"
                )));
            }
            _ => {}
        }
        if let Some(lat) = &self.latent {
            lat.validate(family)?;
        }
        crate::family::step::moe_ungated::validate_extensions(
            family,
            self.streams,
            self.mixed_site.is_some(),
            self.gated_site.is_some(),
            self.ngram.is_some(),
            self.static_hyper.as_ref(),
            self.latent_ungated,
        )?;
        Ok(())
    }
}

fn upload_inv_freq(
    ctx: &CudaContext,
    family: &str,
    layers: &[Layer],
    attn_slot_dims: &[attend::Dims],
    rot_dims: usize,
    inv_freq_host: &[f32],
) -> Result<DeviceBuffer, EngError> {
    if !inv_freq_host.is_empty() {
        return ctx.upload(&le_f32(inv_freq_host));
    }
    let needs_table = layers.iter().any(|layer| {
        matches!(
            &layer.mixer,
            Mixer::Attend { scoring, slot }
                if !matches!(scoring, attend::Scoring::Latent(_))
                    && attn_slot_dims.get(*slot).map_or(rot_dims, |d| d.rot_dims) > 0
        )
    });
    if needs_table {
        return Err(EngError::BadRequest(format!(
            "{family}: empty inv_freq with non-latent rotary attention"
        )));
    }
    ctx.upload(&le_f32(&[0.0]))
}

fn validate_step_extensions_for_layers(
    family: &str,
    layers: &[Layer],
    delta_dims: delta::Dims,
    spec: &StepPlanSpec,
    q8_kv: bool,
    ext: &StepExtensions,
) -> Result<(), EngError> {
    if ext.streams > 1
        && ext.mixed_site.is_none()
        && ext.gated_site.is_none()
        && ext.static_hyper.is_none()
    {
        return Err(EngError::BadRequest(format!(
            "{family}: streams > 1 requires mixed_site, gated_site, or static_hyper"
        )));
    }
    let delta_width = delta_dims
        .value_heads
        .checked_mul(delta_dims.value_dim)
        .ok_or_else(|| EngError::BadRequest(format!("{family}: delta width overflows")))?;
    if let Some(fs) = &ext.forward_steer {
        fs.validate(family, layers.len())?;
        fs.validate_for_layers(family, layers)?;
    }
    for (idx, layer) in layers.iter().enumerate() {
        if matches!(layer.site, crate::family::step::recipe::Site::Mixed { .. })
            && ext.mixed_site.is_none()
        {
            return Err(EngError::BadRequest(format!(
                "{family}: layer {idx} uses Site::Mixed without extensions.mixed_site"
            )));
        }
        match &layer.mixer {
            Mixer::Delta { names, .. }
                if matches!(names.rule, delta::RuleNames::Channels { .. }) =>
            {
                let Some(cd) = ext.channel_delta else {
                    return Err(EngError::BadRequest(format!(
                        "{family}: layer {idx} uses channel-decay DeltaNet without extensions.channel_delta"
                    )));
                };
                if cd.heads != delta_dims.value_heads || cd.width != delta_width {
                    return Err(EngError::BadRequest(format!(
                        "{family}: channel_delta ({}, {}) does not match delta_dims ({}, {})",
                        cd.heads, cd.width, delta_dims.value_heads, delta_width
                    )));
                }
            }
            Mixer::Attend {
                slot,
                scoring: attend::Scoring::Latent(_),
                ..
            } => {
                let Some(lat) = &ext.latent else {
                    return Err(EngError::BadRequest(format!(
                        "{family}: layer {idx} uses Scoring::Latent without extensions.latent"
                    )));
                };
                if *slot >= lat.slot_to_factor.len() {
                    return Err(EngError::BadRequest(format!(
                        "{family}: latent slot {slot} exceeds slot_to_factor len {}",
                        lat.slot_to_factor.len()
                    )));
                }
                let expected_row =
                    lat.dims
                        .rank
                        .checked_add(lat.dims.rot_dims)
                        .ok_or_else(|| {
                            EngError::BadRequest(format!("{family}: latent row width overflows"))
                        })?;
                if !spec.single_plane_kv
                    || q8_kv
                    || spec.heads_kv != 1
                    || spec.head_dim != expected_row
                {
                    return Err(EngError::BadRequest(format!(
                        "{family}: Scoring::Latent requires single_plane_kv, f16 KV, heads_kv=1, head_dim={expected_row}"
                    )));
                }
            }
            _ => {}
        }
    }
    Ok(())
}

fn step_derived_eligible(
    spec: &StepPlanSpec,
    q8_kv: bool,
    has_dormant: bool,
    has_cow: bool,
) -> bool {
    !q8_kv
        && !spec.single_plane_kv
        && spec.kv_transform.is_none()
        && !has_dormant
        && !has_cow
        && spec.indexer.is_none()
        && drv_rt::eligible_geometry(spec.heads_q, spec.heads_kv, spec.head_dim)
}

fn resolve_step_kv_pair_and_transform(
    ctx: &CudaContext,
    spec: &StepPlanSpec,
    shape: &LoopShape,
    q8_kv: bool,
    has_dormant: bool,
    has_gate: bool,
    explicit_kv_transform: Option<crate::family::kv_format::KvTransformMeta>,
) -> Result<
    (
        crate::family::kv_format::KvPlanePair,
        bool,
        crate::family::kv_format::KvTransformMeta,
    ),
    EngError,
> {
    let discrete_ampere_or_newer = ctx.is_ampere().unwrap_or(false)
        && !crate::kernels::cuda::device_is_integrated_on(ctx.device()).unwrap_or(true);
    let kv_pair = if let Some(pair) = spec.kv_pair {
        pair
    } else if q8_kv {
        let resolved = spec.resolved_kv_pair()?;
        if !resolved.k.is_float() {
            resolved
        } else {
            crate::family::kv_format::KvPlanePair::INT8_G32
        }
    } else {
        crate::family::kv_format::KvPlanePair::F16
    };
    let is_packed = crate::family::step::is_packed_kv_pair(kv_pair);
    let kv_transform = attend::resolve_step_kv_transform_for_pair(
        explicit_kv_transform,
        discrete_ampere_or_newer,
        kv_pair,
        shape.heads_q,
        shape.heads_kv,
        shape.head_dim,
        spec.indexer.is_some(),
        has_dormant,
        has_gate,
    )?;
    Ok((kv_pair, is_packed, kv_transform))
}

fn step_moe_heat_kv_bytes(
    spec: &StepPlanSpec,
    layers: &[Layer],
    attn_slot_window: &[Option<usize>],
    kv_pair: crate::family::kv_format::KvPlanePair,
) -> Result<u64, EngError> {
    if spec.single_plane_kv {
        return spec.state_layout(1, false)?.kv_bytes_per_position();
    }
    let full_attend_slots = if attn_slot_window.is_empty() {
        spec.attend_slots
    } else {
        layers
            .iter()
            .filter(|layer| {
                matches!(
                    layer.mixer,
                    Mixer::Attend { slot, .. }
                        if attn_slot_window.get(slot).copied().flatten().is_none()
                )
            })
            .count()
    };
    attend::kv_pair_bytes_per_cell(full_attend_slots, spec.heads_kv, spec.head_dim, kv_pair)
}

pub(super) struct DecodeHeatGuard<'b>(&'b Cell<bool>);
impl Drop for DecodeHeatGuard<'_> {
    fn drop(&mut self) {
        self.0.set(false);
    }
}

fn native<'a>(
    weights: &'a CudaWeights,
    family: &'static str,
    name: &str,
) -> Result<&'a NativeWeight, EngError> {
    crate::family::step::rows::native(weights, family, name)
}

fn resolve_step_whole_stack_residency(
    family: &'static str,
    weights: &CudaWeights,
    layers: &[Layer],
    tiered_experts: bool,
) -> Result<Option<WholeStackExpertResidency>, EngError> {
    ensure_whole_stack_experts_exclusive(
        family,
        tiered_experts,
        weights.host_mapped_bytes() as u64,
    )?;
    if tiered_experts {
        return Ok(None);
    }
    let residency = whole_stack_routed_expert_residency(layers, |name| {
        let weight = native(weights, family, name)?;
        Ok((
            weight.bytes() as u64,
            weight.buffer().physical_device_bytes() as u64,
            weight.buffer().host_mapped_bytes() as u64,
        ))
    })?;
    validate_whole_stack_host_mapped_bytes(
        family,
        weights.host_mapped_bytes() as u64,
        residency.host_mapped_bytes,
    )?;
    Ok((residency.host_mapped_bytes > 0).then_some(residency))
}

pub(super) use crate::family::step::dormant_exec::{bytes_range, floats, le_f32};

#[cfg(all(test, feature = "native-cuda"))]
fn q8_row(k: usize) -> Result<usize, EngError> {
    q8_1_bytes(k, 1).ok_or_else(|| EngError::BadRequest("a q8 row size overflows".to_owned()))
}

/// `FIFI_SENSENOVA_DECODE_GEMM=dq` puts the step's projections through the f32 decode matvec
/// (`CudaContext::matvec_dq_native`) over the f32 rows. That route decodes every weight per value
/// with no q8_1 step. The default keeps the matvec over the q8_1 rows. The route is opt-in
/// and default-off. A weight outside Q4_K and Q6_K, or a `k` that is not a multiple of 256, stops
/// the step with the matvec's `BadRequest`. Nothing runs in its place. Read once so projection
/// calls do not take an env lock on every call.
fn decode_dq() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("FIFI_SENSENOVA_DECODE_GEMM").is_ok_and(|v| v == "dq"))
}

/// One weight shape's sweep at one column: its description, then the microseconds of each group
/// on the matvec route and on the dq route.
#[cfg(all(test, feature = "native-cuda"))]
type ShapeSweep = (String, Vec<f64>, Vec<f64>);

/// The looped model of the lineage: `visits` over dense blocks with fused delta
/// inputs.
pub(crate) fn looped(
    shape: &LoopShape,
    visits: Vec<Visit>,
    rope: &RopePlan,
    identity: crate::family::kv_format::policy::CheckpointIdentity,
) -> Model {
    Model {
        family: "sensenova",
        identity,
        shape: *shape,
        visits,
        blocks: Blocks {
            split_delta_inputs: false,
            experts: false,
        },
        experts: None,
        rope: rope.clone(),
    }
}

/// Shared model description consumed by [`LoopStep`] for both Qwen/SenseNova and Flint.
pub(crate) struct StepSpec {
    pub(crate) family: &'static str,
    pub(crate) shape: LoopShape,
    pub(crate) routing: Routing,
    pub(crate) layers: Vec<Layer>,
    pub(crate) experts: Option<(usize, usize)>,
    pub(crate) gated_shared: bool,
    pub(crate) dense_ff: usize,
    pub(crate) shared_ff: usize,
    pub(crate) has_gate: bool,
    pub(crate) delta_dims: delta::Dims,
    pub(crate) attn_dims: attend::Dims,
    pub(crate) attn_slot_dims: Vec<attend::Dims>,
    pub(crate) attn_slot_window: Vec<Option<usize>>,
    pub(crate) inv_freq: Vec<f32>,
    pub(crate) softcap: Option<f32>,
    /// Parameter-free embedding RMSNorm epsilon (`NormedEmbedding`), or `None` for models
    /// that embed directly.
    pub(crate) embed_norm_eps: Option<f32>,
    /// Optional Mamba-2 mixer geometry (drives `family::step::mamba::mix_cuda_checkpointed` and
    /// `LoopArena` scratch sizing).
    pub(crate) mamba_dims: Option<mamba::MambaDims>,
    /// Optional sigmoid routing rule for `Forward::RoutedUngated` 2-matrix ReLU² MoE layers.
    pub(crate) ungated_moe_rule: Option<moe::SigmoidRule>,
    pub(crate) extensions: StepExtensions,
    pub(crate) plan_spec: StepPlanSpec,
}

impl StepSpec {
    /// Exact packed `LoopArena` scratch bytes required to open this `StepSpec` for
    /// `prefill_rows` with KV quantization `q8_kv` and context ceiling `max_rows`.
    #[cfg(all(feature = "native-cuda", target_os = "linux"))]
    pub(crate) fn plan_scratch_bytes(
        &self,
        ctx: &CudaContext,
        prefill_rows: usize,
        max_rows: usize,
        q8_kv: bool,
    ) -> Result<u64, EngError> {
        let moe_dims = self.experts.map(|(experts, used)| moe::Dims {
            hidden: self.shape.hidden,
            inner: self.shape.feed_forward,
            experts,
            used,
            gated_shared: self.gated_shared,
        });
        let gated_dims = self.extensions.gated_site.as_ref().map(|g| {
            crate::family::step::scratch::LoopStepGatedDims {
                branches: g.branches,
                rank: g.rank,
            }
        });
        let ngram_dims = self.extensions.ngram.as_ref().map(|n| {
            crate::family::step::scratch::LoopStepNgramDims {
                branches: n.branches,
                embed: n.embed,
                rows_per_token: n.rows_per_token,
                row_bytes: n.row_bytes,
            }
        });
        let ungated_moe_dims =
            crate::family::step::moe_ungated::LoopStepUngatedMoeDims::from_layers(
                &self.layers,
                self.extensions.latent_ungated,
                self.extensions.ungated_expert_store.as_ref(),
            );
        let cache_rows = self.shape.context.max(1);
        let ceiling = max_rows.max(cache_rows);
        prefill::plan_rows_and_moe_bytes(
            &self.shape,
            self.delta_dims,
            delta::max_householders(&self.layers),
            self.dense_ff,
            self.shared_ff,
            self.has_gate,
            &self.layers,
            ctx.device_multiprocessors()?,
            q8_kv,
            prefill_rows,
            prefill::indexer_scratch(&self.layers, cache_rows, ceiling),
            crate::family::step::scratch::LoopStepDsaDims::from_dsa(
                self.extensions.dsa_dims,
                cache_rows,
            ),
            moe_dims,
            self.mamba_dims,
            &self.extensions,
            gated_dims,
            ngram_dims,
            ungated_moe_dims,
        )
    }

    pub(crate) fn trunk(model: &Model, routing: Routing, q8_kv: bool) -> Result<Self, EngError> {
        let (shape, rope, family) = (&model.shape, &model.rope, model.family);
        let (layers, _) = layers(&model.visits, model.blocks);
        let row_splits = if q8_kv {
            crate::kernels::cuda::resident::attn_decode::AttnSplit::Q8.max_splits
        } else {
            MAX_SPLITS
        };
        let attn_dims = attend::Dims {
            heads: shape.heads_q,
            kv_heads: shape.heads_kv,
            head_dim: shape.head_dim,
            scale: 1.0 / (shape.head_dim as f32).sqrt(),
            eps: shape.eps,
            rot_dims: rope.dims,
            freq_base: rope.freq_base,
            row_splits,
        };
        let delta_dims = delta::Dims {
            key_heads: shape.delta_key_heads,
            key_dim: shape.delta_key_dim,
            value_heads: shape.delta_value_heads,
            value_dim: shape.delta_value_dim,
            conv_kernel: shape.conv_kernel,
            conv_dim: shape.conv_dim(),
        };
        let plan_spec = LoopStep::plan_spec(model, q8_kv)?;
        Ok(Self {
            family,
            shape: *shape,
            routing,
            layers,
            experts: model.experts,
            gated_shared: true,
            dense_ff: shape.feed_forward,
            shared_ff: shape.feed_forward,
            has_gate: true,
            delta_dims,
            attn_dims,
            attn_slot_dims: Vec::new(),
            attn_slot_window: Vec::new(),
            inv_freq: yarn_inv_freq(rope),
            softcap: None,
            embed_norm_eps: None,
            mamba_dims: None,
            ungated_moe_rule: None,
            extensions: StepExtensions::default(),
            plan_spec,
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn from_pure_attn(
        family: &'static str,
        shape: LoopShape,
        layers: Vec<Layer>,
        experts: Option<(usize, usize)>,
        dense_ff: usize,
        shared_ff: usize,
        has_gate: bool,
        attn_slot_dims: Vec<attend::Dims>,
        attn_slot_window: Vec<Option<usize>>,
        rot_dims: usize,
        freq_base: f32,
        context: usize,
        softcap: Option<f32>,
        embed_norm_eps: Option<f32>,
        plan_spec: StepPlanSpec,
    ) -> Result<Self, EngError> {
        let attn_dims = attn_slot_dims.first().copied().ok_or_else(|| {
            EngError::Checkpoint(format!("{family}: block_count must be positive"))
        })?;
        let delta_dims = delta::Dims {
            key_heads: 0,
            key_dim: 0,
            value_heads: 0,
            value_dim: 0,
            conv_kernel: 1,
            conv_dim: 0,
        };
        let rope_policy = YarnPolicy::unscaled(family, rot_dims, f64::from(freq_base), context)?;
        Ok(Self {
            family,
            shape,
            routing: Routing::PLAIN,
            layers,
            experts,
            gated_shared: false,
            dense_ff,
            shared_ff,
            has_gate,
            delta_dims,
            attn_dims,
            attn_slot_dims,
            attn_slot_window,
            inv_freq: rope_policy.inv_freqs_f32(),
            softcap,
            embed_norm_eps,
            mamba_dims: None,
            ungated_moe_rule: None,
            extensions: StepExtensions::default(),
            plan_spec,
        })
    }

    pub(crate) fn pure_attn_row_splits(q8_kv: bool) -> usize {
        if q8_kv {
            crate::kernels::cuda::resident::attn_decode::AttnSplit::Q8.max_splits
        } else {
            MAX_SPLITS
        }
    }
}

/// Returns whether a step configuration can back its attention planes with a shared CoW pool.
fn cow_eligible_for(
    cache_rows: usize,
    is_packed: bool,
    single_plane_kv: bool,
    attn_slot_window: &[Option<usize>],
    has_indexer: bool,
    has_gated: bool,
    has_ngram: bool,
) -> bool {
    cache_rows > 1
        && !is_packed
        && !single_plane_kv
        && !attn_slot_window.iter().any(Option::is_some)
        && !has_indexer
        && !has_gated
        && !has_ngram
}

/// Whether the active state's materialized rows belong entirely to the running execution. Parked,
/// dormant, copy-on-write, and shared-block states withhold liveness. Planned funded capacity for
/// future sessions does not change the ownership of rows already materialized here.
pub(crate) fn accounting_live_scope(
    active_dormant_session: bool,
    dormant: bool,
    cow_pool: bool,
    active_cow: bool,
    shares_blocks: bool,
) -> bool {
    !active_dormant_session && !dormant && !cow_pool && !active_cow && !shares_blocks
}

/// The KV report for what a step opened and backed. It lets callers reconcile a reservation planned
/// for another representation against the authoritative decision.
#[derive(Debug, Clone, PartialEq, Eq)]
#[allow(
    dead_code,
    reason = "the worker report seam; consumed once the engine row carries it"
)]
pub(crate) struct KvAccounting {
    /// The ledger category this backing is charged to, so a report is never applied to the wrong
    /// reservation.
    pub(crate) category: crate::family::mem::resource_ledger::ResourceCategory,
    /// The plane pair and transform this step opened with.
    pub(crate) representation: String,
    /// Bumped on every reallocation of this step's state backing. This prevents applying a report
    /// to backing that it no longer describes.
    pub(crate) allocation_generation: u64,
    /// The KV bytes this step has backed, before physical granularity rounding.
    pub(crate) backed_bytes: u64,
}

/// The KV representation a step resolved: the authoritative plane pair and the transform attached
/// to it. Reported by the start. It selects nothing.
pub(crate) type ResolvedKv = (
    crate::family::kv_format::KvPlanePair,
    crate::family::kv_format::KvTransformMeta,
);

impl<'a> LoopStep<'a> {
    /// The step's `Int8G32` answer: conservative while no device is selected, and resolved through
    /// the shared precision policy after device selection. An explicit `FIFI_STEP_KV_FORMAT` keeps
    /// its precedence over the automatic answer in both stages. The authoritative KV accounting for
    /// reconciliation: the representation opened, the backing generation, and the backed bytes of
    /// the step's state. The step owns these facts. Nothing here re-derives them from a plan.
    #[allow(
        dead_code,
        reason = "the worker report seam; consumed once the engine row carries it"
    )]
    pub(crate) fn kv_accounting(&self) -> KvAccounting {
        let (global_kv_backed, _, _) = self.state.category_backed_bytes();
        KvAccounting {
            category: crate::family::mem::resource_ledger::ResourceCategory::GlobalKv,
            representation: format!("{}:{}", self.kv_format_label(), self.kv_transform_label()),
            allocation_generation: self.state.backing_generation(),
            backed_bytes: global_kv_backed,
        }
    }

    /// The one precision-policy resolution for this model on this target. Startup and admission
    /// consume this resolution and its effective pair. Neither re-decides precision.
    pub(crate) fn kv_precision_resolution(
        ctx: Option<&CudaContext>,
        model: &Model,
        request: crate::family::kv_format::policy::KvStepRequest,
    ) -> Result<crate::family::kv_format::policy::KvPrecisionResolution, EngError> {
        let (_, slots) = layers(&model.visits, model.blocks);
        crate::family::kv_format::policy::step_kv_resolution(
            "step.kv_precision",
            &model.shape,
            &model.identity,
            model.experts,
            ctx.and_then(|ctx| ctx.device_ref().ok()),
            slots.attend,
            0,
            request,
            crate::family::step::step_kv_experimental_opt_in(),
        )
    }

    fn q8_from_resolution(
        resolution: &crate::family::kv_format::policy::KvPrecisionResolution,
    ) -> bool {
        resolution.effective == crate::family::kv_format::KvPlanePair::INT8_G32
    }

    fn step_kv_request_from_raw(
        raw: Option<&str>,
    ) -> Result<crate::family::kv_format::policy::KvStepRequest, EngError> {
        use crate::family::kv_format::KvFormat;
        use crate::family::kv_format::policy::KvStepRequest;
        let Some(pair) = crate::family::step::parse_step_kv_plane_pair(raw)? else {
            return Ok(KvStepRequest::Automatic);
        };
        if pair.k == crate::family::step::layout::KV_INT8_G32
            && pair.v == crate::family::step::layout::KV_INT8_G32
        {
            return Ok(KvStepRequest::ExplicitInt8G32);
        }
        if pair.k == KvFormat::F16 && pair.v == KvFormat::F16 {
            return Ok(KvStepRequest::ExplicitReference);
        }
        if let Some(request) = KvStepRequest::explicit_packed(pair)? {
            return Ok(request);
        }
        Err(EngError::BadRequest(format!(
            "FIFI_STEP_KV_FORMAT={} is not supported by the Qwen LoopStep precision policy (supported: f16, q8)",
            pair.canonical_label()
        )))
    }

    fn env_step_kv_request() -> Result<crate::family::kv_format::policy::KvStepRequest, EngError> {
        let raw = crate::env_switch::read_env_opt(
            "FIFI_STEP_KV_FORMAT",
            std::env::var("FIFI_STEP_KV_FORMAT"),
        )
        .map_err(EngError::BadRequest)?;
        Self::step_kv_request_from_raw(raw.as_deref())
    }

    /// Only the test helpers plan with it. Production callers use `planned_spec`, which carries
    /// the resolved pair.
    #[cfg(test)]
    pub(crate) fn q8_kv(ctx: Option<&CudaContext>, model: &Model) -> Result<bool, EngError> {
        let resolution = Self::kv_precision_resolution(ctx, model, Self::env_step_kv_request()?)?;
        Ok(Self::q8_from_resolution(&resolution))
    }

    /// [`Self::q8_kv`] for a caller that already knows which form it asks for.
    #[cfg(all(test, feature = "native-cuda", target_os = "linux"))]
    pub(crate) fn q8_kv_requested(
        ctx: Option<&CudaContext>,
        model: &Model,
        request: crate::family::kv_format::policy::KvStepRequest,
    ) -> Result<bool, EngError> {
        let resolution = Self::kv_precision_resolution(ctx, model, request)?;
        Ok(Self::q8_from_resolution(&resolution))
    }

    /// The tier placement admitted for this step on the planned entrypoint path.
    #[allow(
        dead_code,
        reason = "admission receipt consumed by later physical-backing and qualification steps"
    )]
    pub(crate) fn planned_tier_plan(&self) -> Option<dormant_exec::StepKvTierPlan> {
        self.planned_tier_plan
    }

    /// Private resident state category backing
    /// `(GlobalKv, SlidingWindowKv, RecurrentState)`. Returns `None` for blocks shared with
    /// a CoW or external pool whose own summary is authoritative.
    pub(crate) fn resident_category_backed_bytes(&self) -> Option<(u64, u64, u64)> {
        if self.active_cow.is_some() || self.cow_pool.is_some() || self.state.is_external_kv() {
            return None;
        }
        Some(self.state.category_backed_bytes())
    }

    /// Materialized `(GlobalKv, SlidingWindowKv)` bytes of the resident state at `materialized_rows`.
    pub(crate) fn resident_category_occupied_bytes(
        &self,
        materialized_rows: usize,
    ) -> Option<(u64, u64)> {
        if self.active_cow.is_some() || self.cow_pool.is_some() || self.state.is_external_kv() {
            return None;
        }
        Some((
            self.state.global_kv_occupied_bytes(materialized_rows)?,
            self.state.sliding_kv_occupied_bytes(materialized_rows)?,
        ))
    }

    /// Visits every physical GPU block pinned by the resident active CoW sequence handle.
    pub(crate) fn for_each_active_cow_block(&self, f: &mut dyn FnMut(u32)) {
        if let Some(cow) = self.active_cow.as_ref() {
            cow.for_each_pinned_block(f);
        }
    }

    /// Visits every physical GPU block pinned by one pooled sequence part's CoW handle.
    pub(crate) fn for_each_part_cow_block(part: &LoopPart, f: &mut dyn FnMut(u32)) {
        part.for_each_cow_block(f);
    }

    /// Owner-aware shared-slab backing summary naming the active and dormant CoW handles that
    /// pin its physical blocks. Non-CoW steps keep their existing summary unchanged.
    pub(crate) fn owned_kv_backing_summary(
        &self,
        active_blocks: &[u32],
        dormant_blocks: &[u32],
    ) -> crate::family::mem::resource_ledger::PooledKvBackingSummary {
        let (_, _, recurrent) = self.state.category_backed_bytes();
        if let Some(cow) = self.cow_pool.as_ref() {
            return cow.ledger_summary_with_owner_blocks(recurrent, active_blocks, dormant_blocks);
        }
        self.kv_backing_summary()
    }

    /// Installs the admission plan and its planned per-category requirements before returning the
    /// step to its owner. The next owner boundary publishes them through the existing slot.
    pub(crate) fn set_planned_admission(
        &mut self,
        planned: &dormant_exec::PlannedStepRows,
    ) -> Result<(), EngError> {
        let categories = dormant_exec::step_planned_categories_if(
            &self.spec,
            planned.rows,
            planned.q8_kv,
            planned.tier_plan.is_some(),
        )?;
        self.funded_sessions = Some(planned.funded_sessions);
        self.planned_tier_plan = planned.tier_plan;
        self.planned_categories = categories;
        if planned.tier_plan.is_some() || categories.is_some() {
            self.accounting.mark_dirty();
        }
        Ok(())
    }

    /// This step's accounting publication point, for the owner thread to publish into.
    pub(crate) fn accounting_slot(&self) -> crate::family::mem::accounting_report::AccountingSlot {
        self.accounting.clone()
    }

    /// Assemble and publish the authoritative snapshot for the categories this step owns, at an
    /// owner-thread lifecycle boundary.
    ///
    /// The boundary publishes after an owner marks a committed transition or after the state's own
    /// backing generation moves. Otherwise it reads two atomics and takes no lock. Thus an ordinary
    /// decode pays nothing: cache rows grow every token and change no reported figure.
    ///
    /// Only figures an owner tracks are carried. This step's state does not track occupancy,
    /// liveness, retention, sidecars, or outstanding credit per category today. Thus this method
    /// reports those absent. The parent keeps its conservative commitment for them rather
    /// than reading an absent figure as zero. Backed bytes and the backing generation are the
    /// state's own facts and are never re-derived from a plan.
    pub(crate) fn publish_accounting_if_dirty(&self) -> bool {
        use crate::family::mem::accounting_report::{AccountingReport, CategoryAccounting};
        use crate::family::mem::resource_ledger::{PooledKvBackingSummary, ResourceCategory};
        // Live is stated only when this step can show that every materialized row of the active
        // state belongs to the running execution: no parked session, no copy-on-write part, no
        // dormant backing and no shared block pool. Planned funded capacity (`funded_sessions`)
        // only reserves room for future sessions; it does not make this state's materialized
        // rows unavailable to the running execution. Parked, COW, dormant and shared states still
        // report live absent so the parent keeps their commitment.
        let protected = accounting_live_scope(
            self.active_dormant_session.is_some(),
            self.dormant.is_some(),
            self.cow_pool.is_some(),
            self.active_cow.is_some(),
            self.state.shares_blocks(),
        );
        // A shared CoW slab is owned through its pool and active handle. Refresh the verified
        // owner-liveness accounting signature first so reference changes republish even when the
        // backing generation did not move.
        let cow_summary = if self.cow_pool.is_some() {
            let mut active_blocks = Vec::new();
            self.for_each_active_cow_block(&mut |block| active_blocks.push(block));
            let summary = self.owned_kv_backing_summary(&active_blocks, &[]);
            use std::hash::{Hash, Hasher};
            let mut hasher = std::collections::hash_map::DefaultHasher::new();
            summary.hash(&mut hasher);
            let signature = hasher.finish();
            if self.cow_accounting_signature.get() != Some(signature) {
                self.cow_accounting_signature.set(Some(signature));
                self.accounting.mark_dirty();
            }
            Some(summary)
        } else {
            None
        };
        // A change in what this step can prove invalidates the published snapshot: parking moves
        // rows out of the running execution and restoration moves them back, and neither changes
        // the backing generation.
        if cow_summary.is_none() {
            let published_protected = self
                .accounting
                .latest()
                .is_some_and(|report| report.categories.iter().any(|row| row.live_bytes.is_some()));
            if published_protected != protected {
                self.accounting.mark_dirty();
            }
        }
        let generation = self.cow_pool.as_ref().map_or(
            self.state.backing_generation(),
            StepCowPool::backing_generation,
        );
        if !self.accounting.take_dirty()
            && self.accounting.published_generation() == Some(generation)
        {
            return false;
        }
        let (state_global, sliding_window_kv, state_recurrent) = self.state.category_backed_bytes();
        let materialized = self.cache_rows();
        let global_occupied = self.state.global_kv_occupied_bytes(materialized);
        let sliding_occupied = self.state.sliding_kv_occupied_bytes(materialized);
        // Live follows the same conservative scope check as above; an unavailable occupancy
        // figure stays absent and withholds authorization for that category.
        let planned = self.planned_categories;
        let finalized = |index: usize, bytes: u64| -> Option<u64> {
            let planned = planned?;
            let planned_bytes = match index {
                0 => planned.0,
                1 => planned.1,
                _ => planned.2,
            };
            (planned_bytes > 0 && bytes > 0).then_some(planned_bytes)
        };
        let row = |index,
                   category,
                   backed_bytes,
                   occupied_bytes,
                   live_bytes: Option<u64>,
                   retained_bytes: Option<u64>| CategoryAccounting {
            domain: crate::family::mem::resource_ledger::PhysicalMemoryDomain::DiscreteDevice,
            category,
            finalized_requirement_bytes: finalized(index, backed_bytes),
            backed_bytes,
            occupied_bytes,
            live_bytes,
            retained_bytes,
            sidecar_bytes: None,
            outstanding_credit_bytes: None,
        };
        let (global_backed, global_occupied, global_live, global_retained, recurrent_state) =
            if let Some(cow) = cow_summary {
                match cow {
                    PooledKvBackingSummary::PagedCowPool {
                        bytes_per_block,
                        slab_backed_bytes,
                        in_use_blocks,
                        evictable_blocks,
                        owner_live_blocks,
                        fixed_bytes_per_part,
                        ..
                    } => {
                        let occupied = (in_use_blocks as u64)
                            .saturating_mul(bytes_per_block)
                            .min(slab_backed_bytes);
                        let live = owner_live_blocks.map(|blocks| {
                            (blocks as u64)
                                .saturating_mul(bytes_per_block)
                                .min(occupied)
                        });
                        let retained = Some(
                            (evictable_blocks as u64)
                                .saturating_mul(bytes_per_block)
                                .min(occupied),
                        );
                        (
                            slab_backed_bytes,
                            Some(occupied),
                            live,
                            retained,
                            fixed_bytes_per_part,
                        )
                    }
                    PooledKvBackingSummary::LinearPerPart {
                        fixed_bytes_per_part,
                        ..
                    } => (
                        state_global,
                        global_occupied,
                        protected.then_some(global_occupied).flatten(),
                        None,
                        fixed_bytes_per_part,
                    ),
                }
            } else {
                (
                    state_global,
                    global_occupied,
                    protected.then_some(global_occupied).flatten(),
                    None,
                    state_recurrent,
                )
            };
        let bound_accounting = self.accounting_ledger.borrow();
        let accounting_ledger =
            if self.whole_stack_expert_residency.is_some() && bound_accounting.is_some() {
                bound_accounting.as_deref()
            } else {
                self.vmm_ledger.as_ref().map(|a| a.ledger.as_ref())
            };
        self.accounting.publish_at(
            generation,
            AccountingReport::from_worker_categories(
                generation,
                vec![
                    row(
                        0,
                        ResourceCategory::GlobalKv,
                        global_backed,
                        global_occupied,
                        global_live,
                        global_retained,
                    ),
                    row(
                        1,
                        ResourceCategory::SlidingWindowKv,
                        sliding_window_kv,
                        sliding_occupied,
                        protected.then_some(sliding_occupied).flatten(),
                        None,
                    ),
                    row(
                        2,
                        ResourceCategory::RecurrentState,
                        recurrent_state,
                        None,
                        None,
                        None,
                    ),
                ],
                accounting_ledger,
            ),
        )
    }

    pub(crate) fn kv_format_label(&self) -> &'static str {
        self.spec.kv_format_label(self.q8_kv)
    }

    pub(crate) fn kv_transform(&self) -> crate::family::kv_format::KvTransformMeta {
        self.kv_transform
    }

    pub(crate) fn kv_transform_label(&self) -> String {
        self.kv_transform.tag()
    }

    /// The KV representation this step runs, as the ready line reports it. It includes the
    /// transform and the plane pair from the plan spec (or from the `q8_kv` flag for a spec without
    /// one). Reporting only. It selects nothing.
    pub(crate) fn resolved_kv_identity(&self) -> ResolvedKv {
        let pair = self.spec.kv_pair.unwrap_or(if self.q8_kv {
            crate::family::kv_format::KvPlanePair::INT8_G32
        } else {
            crate::family::kv_format::KvPlanePair::F16
        });
        (pair, self.kv_transform)
    }

    /// KV bytes per full-attention cell for a mixed sliding/full GGUF spec.
    pub(crate) fn swa_kv_bytes_per_cell_for(
        is_swa: &[bool],
        heads_q: usize,
        heads_kv: usize,
        head_dim: usize,
    ) -> Result<u64, EngError> {
        let full_slots = is_swa.iter().filter(|&&swa| !swa).count();
        let pair = crate::family::step::step_kv_plane_pair_with_default(
            heads_q, heads_kv, head_dim, false,
        )?;
        Ok(attend::kv_pair_bytes_per_cell(full_slots, heads_kv, head_dim, pair)?.max(1))
    }

    /// Plans the cache bytes per cell for this model on this target. The device record is required,
    /// not optional. An explicit compact request is refused without authoritative device facts. A
    /// planner that passed none refused every served card-step load under the explicit form (review
    /// finding N1). Callers that hold no context cannot plan here.
    pub(crate) fn kv_bytes_per_cell_for(ctx: &CudaContext, model: &Model) -> Result<u64, EngError> {
        let spec = Self::planned_spec(Some(ctx), model)?;
        let pair = spec.resolved_kv_pair()?;
        attend::kv_pair_bytes_per_cell(spec.attend_slots, spec.heads_kv, spec.head_dim, pair)
    }

    /// The plan spec for this model on this target, carrying the pair the precision policy
    /// resolved. Admission, the startup reserve and the executor all read the pair from here.
    pub(crate) fn planned_spec(
        ctx: Option<&CudaContext>,
        model: &Model,
    ) -> Result<StepPlanSpec, EngError> {
        Self::trunk_plan_spec(ctx, model).map(|(spec, _)| spec)
    }

    pub(crate) fn plan_spec(model: &Model, q8: bool) -> Result<StepPlanSpec, EngError> {
        let (s, r) = (&model.shape, &model.rope);
        let (layers, sl) = layers(&model.visits, model.blocks);
        let oc = r.original_context;
        let rp = (r.dims, r.sections, r.freq_base, r.factor, oc);
        let rec = s.delta_value_heads * s.delta_key_dim * s.delta_value_dim;
        let a = [sl.delta, s.conv_dim() * (s.conv_kernel - 1), rec, sl.attend];
        StepPlanSpec::from_parts(model.family, a, [s.heads_q, s.heads_kv, s.head_dim], q8, rp)
            .with_layers_of(&layers)
    }

    pub(crate) fn configure_dormant_identity(
        &mut self,
        h: &crate::weights::GgufHeader,
        card: bool,
    ) -> Result<(), EngError> {
        let (p, d, sp, sh) = (
            self.cow_pool.as_ref(),
            self.dormant.as_deref(),
            &mut self.spec,
            self.shape,
        );
        let (rs, dq, ec) = (self.attn_dims.row_splits, self.dq, self.exact_chunks);
        bind_step_gguf_identity(p, d, sp, sh.hidden, sh.vocab, h, rs, dq, ec, card)
    }

    pub(crate) fn set_cow_tenant_scope(&self, scope: Option<&str>) {
        if let Some(cow) = &self.cow_pool {
            cow.set_tenant_scope(scope);
        }
        self.derived.set_tenant_scope(scope);
    }

    pub(crate) fn publish_cow_prefix(&self, tokens: &[u32]) {
        if let Some(cow) = &self.active_cow {
            let _ = cow.publish_full_blocks(tokens);
        }
    }

    pub(super) fn ensure_cow_writable(&mut self, start: usize, end: usize) -> Result<(), EngError> {
        let (p, c, d) = (
            self.cow_pool.as_ref(),
            self.active_cow.as_mut(),
            self.dormant.as_deref(),
        );
        if ensure_cow_writable_opt(p, c, &self.ctx, &self.stream, start, end, d)? {
            self.forget_records();
        }
        Ok(())
    }

    /// The device bytes each cached position of `model` takes: the key and value planes of its
    /// attention visits.
    #[cfg(test)]
    pub(crate) fn bytes_per_position(model: &Model) -> Result<u64, EngError> {
        step_bytes_per_position(&Self::plan_spec(model, Self::q8_kv(None, model)?)?)
    }

    /// The executor with the deepest cache the device admits, up to `trained` (or an explicit
    /// `requested` limit).
    #[cfg(test)]
    pub(crate) fn open_planned(
        ctx: Rc<CudaContext>,
        weights: impl Into<WeightsBacking<'a>>,
        model: &Model,
        routing: Routing,
        trained: usize,
        requested: Option<usize>,
        keep_free: u64,
    ) -> Result<Self, EngError> {
        let mut none_store = None;
        Self::open_planned_with_experts(
            ctx,
            weights,
            model,
            routing,
            trained,
            requested,
            keep_free,
            1,
            true,
            &mut none_store,
            Self::test_prefill_rows(model.shape.hidden),
        )
    }

    /// Like [`Self::open_planned`], this method optionally attaches an already-loaded
    /// [`CompactedExpertStore`] so `open_planned` probes free VRAM accurately with the store
    /// resident. On success, this method moves the store into the final step. `sessions` is the
    /// target concurrent session count hosted in
    /// [`crate::family::pooled_sessions::PooledSessions`] (`1` for single-session serving). For
    /// `exact_sessions` set to `false` (`allow_single = true`), admission steps down to the largest
    /// session count funded by the card and context limit.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn open_planned_with_experts(
        ctx: Rc<CudaContext>,
        weights: impl Into<WeightsBacking<'a>>,
        model: &Model,
        routing: Routing,
        trained: usize,
        requested: Option<usize>,
        keep_free: u64,
        sessions: usize,
        exact_sessions: bool,
        expert_store: &mut Option<CompactedExpertStore>,
        prefill_rows: usize,
    ) -> Result<Self, EngError> {
        let (spec, resolution) = Self::trunk_plan_spec(Some(&ctx), model)?;
        Self::open_spec_planned(
            ctx,
            weights,
            spec,
            trained,
            requested,
            keep_free,
            sessions,
            exact_sessions,
            expert_store,
            prefill_rows,
            |q8| Self::trunk_probe_spec(model, routing, &resolution, q8),
        )
    }

    /// The plan spec the trunk planner opens, with the precision resolution it is bound to.
    fn trunk_plan_spec(
        ctx: Option<&CudaContext>,
        model: &Model,
    ) -> Result<
        (
            StepPlanSpec,
            crate::family::kv_format::policy::KvPrecisionResolution,
        ),
        EngError,
    > {
        let resolution = Self::kv_precision_resolution(ctx, model, Self::env_step_kv_request()?)?;
        let spec = Self::plan_spec(model, Self::q8_from_resolution(&resolution))?
            .with_resolved_pair(&resolution)?;
        Ok((spec, resolution))
    }

    /// The spec the trunk planner's planning probe opens: the trunk spec carrying the KV pair the
    /// precision policy resolved. The executor reads the pair, not the q8 flag alone, so a packed
    /// request reaches the kernels that implement it.
    fn trunk_probe_spec(
        model: &Model,
        routing: Routing,
        resolution: &crate::family::kv_format::policy::KvPrecisionResolution,
        q8: bool,
    ) -> Result<StepSpec, EngError> {
        let mut desc = StepSpec::trunk(model, routing, q8)?;
        desc.plan_spec = desc.plan_spec.with_resolved_pair(resolution)?;
        Ok(desc)
    }

    /// Device bytes the trunk planner's planning probe holds while alive, measured with the
    /// planner's own probe builder and its own q8 decision. An expert store that sizes itself
    /// before the planner runs reserves this much beside the step floor. The planner's device
    /// budget is then not short by the probe.
    ///
    /// The parameters are the planner's own. They are the context and the weights it probes with,
    /// the model and its routing, and the planner's `trained`, `requested` and `prefill_rows`.
    pub(crate) fn trunk_planning_probe_footprint(
        ctx: &Rc<CudaContext>,
        weights: &'a CudaWeights,
        model: &Model,
        routing: Routing,
        trained: usize,
        requested: Option<usize>,
        prefill_rows: usize,
    ) -> Result<u64, EngError> {
        let (spec, resolution) = Self::trunk_plan_spec(Some(ctx), model)?;
        // The planner probes with `q8_kv` of the plan spec it opens, not with the resolved flag.
        let q8 = spec.q8_kv()?;
        let max_ceiling = requested.map_or(trained, |req| req.min(trained));
        Self::planning_probe_device_footprint(ctx.as_ref(), || {
            let (probe, _) = Self::open_planning_probe(
                Rc::clone(ctx),
                WeightsBacking::Borrowed(weights),
                &|q8| Self::trunk_probe_spec(model, routing, &resolution, q8),
                q8,
                true,
                max_ceiling,
                prefill_rows,
            )?;
            Ok(probe)
        })
    }

    /// Opens the transient planning probe: one cache row, no dormant plan, no expert store.
    ///
    /// The step planner holds this probe alive while it measures free VRAM, so the probe's device
    /// footprint is part of the planner's device budget.
    /// [`Self::planning_probe_device_footprint`] measures that footprint for a store that sizes
    /// itself before the planner runs.
    pub(crate) fn open_planning_probe(
        ctx: Rc<CudaContext>,
        weights: WeightsBacking<'a>,
        build_spec: &impl Fn(bool) -> Result<StepSpec, EngError>,
        q8: bool,
        external_routed: bool,
        max_ceiling: usize,
        prefill_rows: usize,
    ) -> Result<(Self, bool), EngError> {
        let mut probe_none = None;
        let desc = build_spec(q8)?;
        let probe = Self::open_spec_with(
            ctx,
            weights,
            desc,
            1,
            q8,
            None,
            &mut probe_none,
            external_routed,
            max_ceiling,
            prefill_rows,
            None,
            (1, 0),
        )?;
        let supports_sessions = probe.check_sessions().is_ok();
        Ok((probe, supports_sessions))
    }

    /// Device bytes the planning probe holds while alive, measured by opening and dropping it.
    ///
    /// Free VRAM that grows while the probe is open means something else changed on the device.
    /// The footprint then cannot be measured, and this function returns an error.
    /// A caller that budgets on the result would otherwise accept a plan that leaves too little free.
    /// The failure would surface later as a planner refusal that does not name this measurement.
    pub(crate) fn planning_probe_device_footprint(
        ctx: &CudaContext,
        open: impl FnOnce() -> Result<Self, EngError>,
    ) -> Result<u64, EngError> {
        let before = u64::try_from(ctx.memory_info()?.free).unwrap_or(0);
        let probe = open()?;
        let during = u64::try_from(ctx.memory_info()?.free).unwrap_or(0);
        drop(probe);
        if during > before {
            return Err(EngError::MemoryPlan(format!(
                "step: the planning probe's device footprint could not be measured: free VRAM grew from {before} B to {during} B while the probe was open"
            )));
        }
        Ok(before - during)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn open_spec_planned(
        ctx: Rc<CudaContext>,
        weights: impl Into<WeightsBacking<'a>>,
        plan_spec: StepPlanSpec,
        trained: usize,
        requested: Option<usize>,
        keep_free: u64,
        sessions: usize,
        exact_sessions: bool,
        expert_store: &mut Option<CompactedExpertStore>,
        prefill_rows: usize,
        build_spec: impl Fn(bool) -> Result<StepSpec, EngError>,
    ) -> Result<Self, EngError> {
        let weights: WeightsBacking<'a> = weights.into();
        let has_external_routed = expert_store.is_some();
        let max_ceiling = requested.map_or(trained, |req| req.min(trained));
        // The plan answers to the expert store's ledger, or to the grant a supervisor issued this
        // load. Either way the planner cuts live free VRAM to that ledger's headroom. The free
        // bytes come from the reading the ledger was built from.
        let (ledger, free_now) = dormant_exec::step_plan_ledger(&ctx, expert_store.as_ref())?;
        let dormant_bypass_prog = dormant_exec::dormant_should_bypass_progressive_kv(
            &plan_spec,
            trained,
            requested,
            sessions,
            exact_sessions,
            prefill_rows,
            free_now,
            keep_free,
        )?;
        let (prog_active, plan_trained, plan_requested) =
            if (exact_sessions && sessions == 1) || dormant_bypass_prog {
                (false, trained, requested)
            } else {
                prog_kv::initial_budget_for_progressive_kv(requested, trained)?
            };
        let floor = plan_requested.unwrap_or(plan_trained).min(prefill_rows);
        let planned = plan_step_rows_with_ledger(
            &ctx,
            &plan_spec,
            plan_trained,
            plan_requested,
            keep_free,
            floor,
            prefill_rows,
            sessions,
            exact_sessions,
            ledger.as_deref(),
            prog_active.then_some((trained, requested)),
            |q8| {
                Self::open_planning_probe(
                    Rc::clone(&ctx),
                    weights.clone(),
                    &build_spec,
                    q8,
                    has_external_routed,
                    max_ceiling,
                    prefill_rows,
                )
            },
        )?;
        let desc = build_spec(planned.q8_kv)?;
        let mut step = Self::open_spec_with_dormant_plan(
            ctx,
            weights,
            desc,
            planned.rows,
            planned.q8_kv,
            planned.dormant.clone(),
            (planned.dormant_plan, planned.tier_plan),
            expert_store,
            has_external_routed,
            max_ceiling,
            prefill_rows,
            None,
            (planned.funded_sessions, keep_free),
        )?;
        step.set_planned_admission(&planned)?;
        step.emit_fallback_telemetry();
        Ok(step)
    }

    /// Optional session count funded by [`Self::open_planned_with_experts`].
    pub(crate) fn funded_sessions(&self) -> Option<usize> {
        self.funded_sessions
    }

    /// Canonical additional device bytes that must remain free for `sessions` concurrent pooled
    /// sessions (`0` for single-session serving).
    pub(crate) fn pooled_session_reserve(&self, sessions: usize) -> Result<u64, EngError> {
        dormant_exec::step_pooled_session_reserve_for_cuda(&self.spec, self.q8_kv, sessions)
    }

    /// Parameter-free embedding RMSNorm epsilon (`NormedEmbedding`), or `None` for embeddings
    /// that enter the trunk as looked up.
    pub(crate) fn embed_norm_eps(&self) -> Option<f32> {
        self.embed_norm_eps
    }

    /// Model hidden width (per stream).
    pub(crate) fn hidden(&self) -> usize {
        self.shape.hidden
    }

    /// Reports whether this step accepts an on-device embedding table.
    pub(crate) fn supports_device_embedding(&self) -> bool {
        self.embed_norm_eps.is_none()
            && self.gated_site.is_none()
            && !self.ungated.has_static_hyper()
            && self.ngram.is_none()
    }

    /// The positions the step's cache holds.
    pub(crate) fn cache_rows(&self) -> usize {
        self.cache_rows
    }

    /// Rows of one prefill piece: the admitted geometry the scratch holds.
    pub(crate) fn prefill_rows(&self) -> usize {
        self.rows.piece_rows
    }

    /// The piece rows a test opens its step with, read from `Q36_CUDA_CHUNK_ROWS` as the served
    /// start reads it. It uses the shared parser and capacity rule, and an absent value gives the
    /// default piece. This lets the routed-expert rows harness and the reuse tests run at another
    /// piece under the served flag. Tests that feed default-size pieces expect that piece. Run them
    /// without the flag.
    #[cfg(test)]
    pub(crate) fn test_prefill_rows(hidden: usize) -> usize {
        const FLAG: &str = "Q36_CUDA_CHUNK_ROWS";
        let value = std::env::var_os(FLAG);
        let rows = crate::family::step::prefill_geometry::rows_flag(FLAG, value.as_deref())
            .unwrap_or_else(|err| panic!("{FLAG}: {err:?}")) as usize;
        let geometry = crate::family::step::prefill_geometry::PrefillGeometry {
            piece_rows: rows,
            flag: FLAG,
        };
        geometry
            .check_capacity(hidden)
            .unwrap_or_else(|err| panic!("{FLAG}: {err:?}"));
        rows
    }

    /// The executor of any model of the lineage over a completed device load.
    #[cfg(test)]
    pub(crate) fn open_model(
        ctx: Rc<CudaContext>,
        weights: impl Into<WeightsBacking<'a>>,
        model: &Model,
        routing: Routing,
        cache_rows: usize,
    ) -> Result<Self, EngError> {
        let mut none_store = None;
        let q8_kv = Self::q8_kv(Some(&ctx), model)?;
        Self::open_model_with_config(
            ctx,
            weights,
            model,
            routing,
            cache_rows,
            q8_kv,
            DormantExecConfig::from_env()?,
            &mut none_store,
            false,
            cache_rows,
            Self::test_prefill_rows(model.shape.hidden),
            None,
            (1, 0),
        )
    }

    // TODO(packed-nonplanned-open): opens with the dormant config without the LoopStep planning
    // path, so a packed pair is not refused here.
    /// Like [`Self::open_model`] with an explicit KV cache format selection (`q8_kv = false`
    /// keeps exact `KVQ_EXACT` reference runs on `F16` regardless of the served default).
    #[cfg(test)]
    pub(crate) fn open_model_with_kv(
        ctx: Rc<CudaContext>,
        weights: impl Into<WeightsBacking<'a>>,
        model: &Model,
        routing: Routing,
        cache_rows: usize,
        q8_kv: bool,
    ) -> Result<Self, EngError> {
        let dormant = if q8_kv {
            DormantExecConfig::from_env()?
        } else {
            None
        };
        let mut none_store = None;
        Self::open_model_with_config(
            ctx,
            weights,
            model,
            routing,
            cache_rows,
            q8_kv,
            dormant,
            &mut none_store,
            false,
            cache_rows,
            Self::test_prefill_rows(model.shape.hidden),
            Some(crate::family::kv_format::KvTransformMeta::NONE),
            (1, 0),
        )
    }

    #[cfg(test)]
    pub(crate) fn open_model_with_kv_pair(
        ctx: Rc<CudaContext>,
        weights: impl Into<WeightsBacking<'a>>,
        model: &Model,
        routing: Routing,
        cache_rows: usize,
        kv_pair: crate::family::kv_format::KvPlanePair,
        kv_transform: crate::family::kv_format::KvTransformMeta,
    ) -> Result<Self, EngError> {
        let q8_kv = !kv_pair.k.is_float();
        let mut desc = StepSpec::trunk(model, routing, q8_kv)?;
        desc.plan_spec = desc.plan_spec.with_kv_pair(kv_pair);
        let mut none_store = None;
        Self::open_spec_with(
            ctx,
            weights,
            desc,
            cache_rows,
            q8_kv,
            None,
            &mut none_store,
            false,
            cache_rows,
            Self::test_prefill_rows(model.shape.hidden),
            Some(kv_transform),
            (1, 0),
        )
    }

    // TODO(packed-nonplanned-open): opens with the dormant config without the LoopStep planning
    // path, so a packed pair is not refused here.
    #[cfg(test)]
    pub(crate) fn open_model_with_kv_transform(
        ctx: Rc<CudaContext>,
        weights: impl Into<WeightsBacking<'a>>,
        model: &Model,
        routing: Routing,
        cache_rows: usize,
        q8_kv: bool,
        kv_transform: crate::family::kv_format::KvTransformMeta,
    ) -> Result<Self, EngError> {
        let mut none_store = None;
        Self::open_model_with_config(
            ctx,
            weights,
            model,
            routing,
            cache_rows,
            q8_kv,
            DormantExecConfig::from_env()?,
            &mut none_store,
            false,
            cache_rows,
            Self::test_prefill_rows(model.shape.hidden),
            Some(kv_transform),
            (1, 0),
        )
    }

    #[cfg(test)]
    pub(crate) fn open_model_with_dormant(
        ctx: Rc<CudaContext>,
        weights: impl Into<WeightsBacking<'a>>,
        model: &Model,
        routing: Routing,
        cache_rows: usize,
        q8_kv: bool,
        dormant: Option<DormantExecConfig>,
    ) -> Result<Self, EngError> {
        let mut none_store = None;
        Self::open_model_with_config(
            ctx,
            weights,
            model,
            routing,
            cache_rows,
            q8_kv,
            dormant,
            &mut none_store,
            false,
            cache_rows,
            Self::test_prefill_rows(model.shape.hidden),
            None,
            (1, 0),
        )
    }

    /// Opens a model with a dormant executor whose physical plan the caller names. A fixture that
    /// has to install a bounded hot pool cannot reach it through [`Self::open_model_with_dormant`],
    /// which passes no plan.
    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn open_model_with_dormant_plan(
        ctx: Rc<CudaContext>,
        weights: impl Into<WeightsBacking<'a>>,
        model: &Model,
        routing: Routing,
        cache_rows: usize,
        q8_kv: bool,
        dormant: Option<DormantExecConfig>,
        plan: DormantPhysicalPlan,
    ) -> Result<Self, EngError> {
        let mut none_store = None;
        let desc = StepSpec::trunk(model, routing, q8_kv)?;
        Self::open_spec_with_dormant_plan(
            ctx,
            weights,
            desc,
            cache_rows,
            q8_kv,
            dormant,
            (Some(plan), None),
            &mut none_store,
            false,
            cache_rows,
            Self::test_prefill_rows(model.shape.hidden),
            None,
            (1, 0),
        )
    }

    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    fn open_model_with_config(
        ctx: Rc<CudaContext>,
        weights: impl Into<WeightsBacking<'a>>,
        model: &Model,
        routing: Routing,
        cache_rows: usize,
        q8_kv: bool,
        dormant_cfg: Option<DormantExecConfig>,
        expert_store: &mut Option<CompactedExpertStore>,
        external_routed: bool,
        trained_ceiling_cells: usize,
        prefill_rows: usize,
        explicit_kv_transform: Option<crate::family::kv_format::KvTransformMeta>,
        (cow_sessions, cow_keep_free): (usize, u64),
    ) -> Result<Self, EngError> {
        let desc = StepSpec::trunk(model, routing, q8_kv)?;
        Self::open_spec_with(
            ctx,
            weights,
            desc,
            cache_rows,
            q8_kv,
            dormant_cfg,
            expert_store,
            external_routed,
            trained_ceiling_cells,
            prefill_rows,
            explicit_kv_transform,
            (cow_sessions, cow_keep_free),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn open_spec_with(
        ctx: Rc<CudaContext>,
        weights: impl Into<WeightsBacking<'a>>,
        desc: StepSpec,
        cache_rows: usize,
        q8_kv: bool,
        dormant_cfg: Option<DormantExecConfig>,
        expert_store: &mut Option<CompactedExpertStore>,
        external_routed: bool,
        trained_ceiling_cells: usize,
        prefill_rows: usize,
        explicit_kv_transform: Option<crate::family::kv_format::KvTransformMeta>,
        (cow_sessions, cow_keep_free): (usize, u64),
    ) -> Result<Self, EngError> {
        Self::open_spec_with_dormant_plan(
            ctx,
            weights,
            desc,
            cache_rows,
            q8_kv,
            dormant_cfg,
            (None, None),
            expert_store,
            external_routed,
            trained_ceiling_cells,
            prefill_rows,
            explicit_kv_transform,
            (cow_sessions, cow_keep_free),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn open_spec_with_dormant_plan(
        ctx: Rc<CudaContext>,
        weights: impl Into<WeightsBacking<'a>>,
        desc: StepSpec,
        cache_rows: usize,
        q8_kv: bool,
        dormant_cfg: Option<DormantExecConfig>,
        (dormant_plan, planned_tier_plan): (
            Option<DormantPhysicalPlan>,
            Option<dormant_exec::StepKvTierPlan>,
        ),
        expert_store: &mut Option<CompactedExpertStore>,
        external_routed: bool,
        trained_ceiling_cells: usize,
        prefill_rows: usize,
        explicit_kv_transform: Option<crate::family::kv_format::KvTransformMeta>,
        (cow_sessions, cow_keep_free): (usize, u64),
    ) -> Result<Self, EngError> {
        let weights: WeightsBacking<'a> = weights.into();
        let weights_ref: &CudaWeights = &weights;
        let StepSpec {
            family,
            shape,
            routing,
            layers,
            experts,
            gated_shared,
            dense_ff,
            shared_ff,
            has_gate,
            delta_dims,
            attn_dims,
            attn_slot_dims,
            attn_slot_window,
            inv_freq: inv_freq_host,
            softcap,
            embed_norm_eps,
            mamba_dims,
            ungated_moe_rule,
            mut extensions,
            plan_spec: mut spec,
        } = desc;
        extensions.validate(family)?;
        validate_step_extensions_for_layers(
            family,
            &layers,
            delta_dims,
            &spec,
            q8_kv,
            &extensions,
        )?;
        let h = shape.hidden;
        let map: Map<'_> = Map {
            family,
            weights: weights_ref,
            derived: extensions.derived_weights.as_ref(),
        };
        crate::family::step::recipe::validate_forward_steer_bytes(
            family,
            h,
            extensions.forward_steer.as_ref(),
            |name| Ok(map.raw(name)?.bytes()),
        )?;
        let moe_dims = experts.map(|(experts, used)| moe::Dims {
            hidden: h,
            inner: shape.feed_forward,
            experts,
            used,
            gated_shared,
        });
        let (ungated, ungated_moe_dims) =
            crate::family::step::moe_ungated::UngatedStepState::open_and_validate(
                &map,
                &layers,
                h,
                dense_ff,
                extensions.streams,
                prefill_rows,
                extensions.static_hyper.clone(),
                extensions.latent_ungated,
                extensions.ungated_expert_store.take(),
            )?;
        let ext_routed = ungated.external_routed(external_routed);
        for (slot, layer) in layers.iter().enumerate() {
            let slot_attn = attn_slot_dims.get(slot).copied().unwrap_or(attn_dims);
            layer.check_with_external_routed(&map, delta_dims, Some(slot_attn), ext_routed)?;
        }
        let tiered_experts = ext_routed || expert_store.is_some();
        let whole_stack_expert_residency =
            resolve_step_whole_stack_residency(family, weights_ref, &layers, tiered_experts)?;
        let (kv_pair, is_packed, kv_transform) = resolve_step_kv_pair_and_transform(
            &ctx,
            &spec,
            &shape,
            q8_kv,
            dormant_cfg.is_some(),
            has_gate,
            explicit_kv_transform,
        )?;
        spec = spec.with_kv_pair(kv_pair).with_kv_transform(kv_transform);
        attend::dsa::validate_step(
            [shape.hidden, shape.heads_q, shape.heads_kv, shape.head_dim],
            &layers,
            &map,
            (
                spec.kv_pair,
                spec.visit_kv_pairs.as_deref(),
                spec.kv_transform,
                spec.indexer,
            ),
            extensions.dsa_dims,
            cache_rows,
            dormant_cfg.is_some(),
        )?;
        let stream = ctx.stream()?;
        let params = ctx.upload(&[0u8; STEP_PARAMS_BYTES])?;
        let (d, a, ff) = (delta_dims, attn_dims, shape.feed_forward);
        let dg = [d.key_dim, d.value_dim, d.conv_kernel, h, ff, a.row_splits];
        let cow_eligible = cow_eligible_for(
            cache_rows,
            is_packed,
            spec.single_plane_kv,
            &attn_slot_window,
            spec.indexer.is_some(),
            extensions.gated_site.is_some(),
            extensions.ngram.is_some(),
        );
        let derived_ring_rows = (crate::family::step::derived_state::enabled()
            && !is_packed
            && step_derived_eligible(&spec, q8_kv, dormant_cfg.is_some(), false)
            && layers.iter().any(|l| {
                matches!(
                    l.mixer,
                    Mixer::Attend { slot, .. }
                        if attn_slot_window.get(slot).copied().flatten().is_none()
                )
            }))
        .then(|| drv_rt::ring_rows_for_prefill(prefill_rows))
        .filter(|&r| cache_rows > r);
        let (vmm_switch_cfg, vmm_ledger) = dormant_exec::resolve_vmm_ledger_and_validate_tier(
            &ctx,
            cache_rows > 1,
            expert_store.as_ref(),
            planned_tier_plan.as_ref(),
        )?;
        let (state, dormant, cow_pool, active_cow, ceiling_cells) = open_step_state_cow_or_dormant(
            &ctx,
            &stream,
            &params,
            &spec,
            dg,
            (cache_rows, trained_ceiling_cells),
            q8_kv,
            dormant_cfg,
            dormant_plan,
            (cow_sessions, cow_keep_free),
            cow_eligible,
            derived_ring_rows,
            vmm_ledger.as_ref().map(|a| &a.ledger),
            vmm_switch_cfg,
        )?;
        let cache_rows = state.rows();
        let kv_vmm = cow_pool.as_ref().is_some_and(StepCowPool::is_vmm) || state.is_vmm_f16();
        let vmm_ledger =
            expert_store::retain_active_vmm_ledger(vmm_ledger, kv_vmm, expert_store.as_ref());
        let cow_backing_generation = cow_pool.as_ref().map_or(0, StepCowPool::backing_generation);
        let state_backing_generation = state.backing_generation();
        let (dormant, active_dormant_session) =
            StepDormantExecutor::bind_dormant_init(dormant, vmm_ledger.as_ref().map(|a| &a.ledger));
        let routed_layer_map = crate::family::step::moe_heat_gpu::routed_layer_map(&layers);
        let experts_per_layer = moe_dims.map_or(1, |d| d.experts);
        let (visit_to_routed, routed_count, expert_bytes) = if external_routed {
            let (map_v, entries) = expert_store::routed_visit_entries(&layers);
            let e_bytes = expert_store
                .as_ref()
                .map_or(1, CompactedExpertStore::mean_expert_bytes);
            (map_v, entries.len(), e_bytes)
        } else {
            routed_visit_map_and_expert_bytes(&layers, experts_per_layer, |name| {
                Ok(native(weights_ref, family, name)?.bytes() as u64)
            })?
        };
        // Skip the `cache_rows == 1` VRAM probe inside `open_planned` so telemetry initializes
        // and logs once for the served step.
        let moe_heat = match moe_dims {
            Some(moe_dims) if routed_count > 0 && cache_rows > 1 => {
                let kv_bytes_per_cell =
                    step_moe_heat_kv_bytes(&spec, &layers, &attn_slot_window, kv_pair)?;
                StepMoeHeat::open_with_default_granule(
                    &ctx,
                    family,
                    routed_count,
                    moe_dims.experts,
                    moe_dims.used,
                    expert_bytes,
                    kv_bytes_per_cell,
                    expert_store.is_some(),
                )?
            }
            None if cache_rows > 1 => match ungated.store() {
                Some(store) => {
                    let kv_bytes_per_cell =
                        step_moe_heat_kv_bytes(&spec, &layers, &attn_slot_window, kv_pair)?;
                    store
                        .borrow()
                        .open_moe_heat(&ctx, family, kv_bytes_per_cell)?
                }
                None => None,
            },
            _ => None,
        };
        // Take `expert_store` ONLY after every fallible allocation above succeeded so callers
        // (such as `serve.rs`'s `table > 0` fallback retry) retain it across `MemoryPlan` retries.
        let _head = native(weights_ref, family, "output.weight")?;
        let head_index = weights_ref.index_of_required(family, "output.weight")?;
        let (output_norm_present, ngram_rt, gated_dims, ngram_dims) = {
            let (output_norm, ngram_rt, gated_dims, ngram_dims) = input_rows::open_head_and_ngram(
                &ctx,
                &stream,
                weights_ref,
                &map,
                (h, layers.len()),
                extensions.gated_site.as_ref(),
                extensions.ngram.clone(),
            )?;
            (output_norm.is_some(), ngram_rt, gated_dims, ngram_dims)
        };
        let output_norm_index = output_norm_present
            .then(|| weights_ref.index_of_required(family, "output_norm.weight"))
            .transpose()?;
        let ones_router = ctx.upload(&le_f32(&vec![1.0; 2 * h]))?;
        let inv_freq = upload_inv_freq(
            &ctx,
            family,
            &layers,
            &attn_slot_dims,
            attn_dims.rot_dims,
            &inv_freq_host,
        )?;
        let (rows, moe) = prefill::open_rows_and_moe(
            &ctx,
            weights.step_admission(vmm_ledger.as_ref()).as_ref(),
            &shape,
            delta_dims,
            delta::max_householders(&layers),
            dense_ff,
            shared_ff,
            has_gate,
            &layers,
            ctx.device_multiprocessors()?,
            q8_kv || state.has_quantized_visit(),
            prefill_rows,
            prefill::indexer_scratch(
                &layers,
                cache_rows,
                trained_ceiling_cells.max(ceiling_cells).max(cache_rows),
            ),
            crate::family::step::scratch::LoopStepDsaDims::from_dsa(
                extensions.dsa_dims,
                cache_rows,
            ),
            moe_dims,
            mamba_dims,
            &extensions,
            gated_dims,
            ngram_dims,
            ungated_moe_dims,
        )?;
        let mamba_scan = mamba::open_scan_scratch(&ctx, family, mamba_dims, prefill_rows)?;
        let mamba_ssd = mamba::open_ssd_scratch(&ctx, family, mamba_dims, prefill_rows)?;
        let kv_transform = spec.kv_transform;
        let eligible = step_derived_eligible(
            &spec,
            q8_kv || state.has_quantized_visit(),
            dormant.is_some(),
            active_cow.is_some(),
        );
        let derived = drv_rt::StepDerived::open(
            &ctx,
            &layers,
            &attn_slot_window,
            spec.heads_kv,
            spec.head_dim,
            cache_rows,
            eligible,
            state
                .is_derived_ring()
                .then_some(derived_ring_rows)
                .flatten(),
        )?;
        let section_marks =
            crate::family::step::section_timing::StepSectionMarks::from_env_for_kinds(
                &ctx,
                layers.iter().filter_map(|layer| match layer.mixer {
                    Mixer::Attend { .. } => Some(crate::family::AttentionKind::Full),
                    Mixer::Delta { .. } => Some(crate::family::AttentionKind::DeltaNet),
                    Mixer::Mamba { .. } | Mixer::None => None,
                }),
                family,
            )?
            .map(RefCell::new);
        let integrated = ctx.is_integrated().unwrap_or(true);
        let cc = ctx
            .device_attributes_cached()
            .ok()
            .map(|attrs| attrs.compute_capability);
        let short_direct_q8 = resolve_short_direct_q8(
            std::env::var_os(STEP_SHORT_Q8_DIRECT_VAR).as_deref(),
            integrated,
            cc,
        );
        ctx.ensure_aux_lane()?;
        Ok(Self {
            accounting: crate::family::mem::accounting_report::AccountingSlot::new(),
            cow_accounting_signature: Cell::new(None),
            planned_tier_plan,
            planned_categories: None,
            stream,
            layers,
            delta_dims,
            attn_dims,
            attn_slot_dims,
            attn_slot_window,
            dense_ff,
            shared_ff,
            has_gate,
            head_index,
            output_norm_index,
            gated_site: extensions.gated_site,
            ungated,
            gdn_form: extensions.gdn_form,
            ngram: ngram_rt,
            softcap,
            embed_norm_eps,
            state,
            params,
            ones_router,
            inv_freq,
            graphs: crate::family::step::replay::StepGraphCache::from_step_env(true),
            window_replays: crate::family::step::replay::ReplaySlot::new(
                crate::family::decode_step::window::WINDOW_GRAPH_BUDGET_BYTES,
            ),
            section_marks,
            tail: None,
            decode_pos_override: Cell::new(None),
            decode_trunk_graph: Cell::new(false),
            verify_spec: None,
            verify_window_active: Cell::new(false),
            trace_active: Cell::new(false),
            rows,
            shape,
            streams: extensions.streams,
            mixed_site: extensions.mixed_site,
            latent: extensions.latent,
            ffn_join: extensions.ffn_join,
            derived_weights: extensions.derived_weights,
            forward_steer: extensions.forward_steer,
            recurrence: extensions.recurrence,
            default_session_park_mode: crate::family::session_park::SessionParkMode::Off,
            headroom_bytes: crate::family::mem::DEVICE.runtime_overhead_floor,
            #[cfg(test)]
            stage_trace: RefCell::new(None),
            #[cfg(test)]
            trace_rows: Cell::new(0),
            family,
            routing,
            moe,
            mamba_dims,
            mamba_scan,
            mamba_ssd,
            dsa_dims: extensions.dsa_dims,
            ungated_moe_rule,
            spec,
            cache_rows,
            ceiling_cells,
            trained_ceiling_cells: trained_ceiling_cells.max(cache_rows),
            funded_sessions: None,
            expert_generation: 0,
            cow_backing_generation,
            state_backing_generation,
            vmm_ledger,
            whole_stack_expert_residency,
            accounting_ledger: RefCell::new(None),
            vmm_switch_cfg,
            q8_kv,
            kv_transform,
            batched_window: sessions::step_batched_window_from_env(),
            batched_window_unnormed: crate::family::decode_step::window::unnormed_from_env()?,
            window_graph_enabled: crate::family::decode_step::window::step_window_graph_from_env()?,
            short_direct_q8,
            window_cow_buf_bytes: Cell::new(0),
            window: None,
            window_kv_scratch: None,
            stage_owner: AsyncStageOwner::from_env(),
            dormant,
            derived,
            active_dormant_session,
            cow_pool,
            active_cow,
            moe_heat,
            expert_store: expert_store.take(),
            visit_to_routed,
            routed_layer_map,
            moe_heat_is_decode: Cell::new(false),
            dq: decode_dq(),
            exact_chunks: prefill::exact_gemm(),
            ctx,
            weights,
        })
    }

    /// One token: `embed_row` is the gathered embedding row of the drawn token at `pos`.
    /// Enqueues the trunk and the head; the caller drains and reads [`Self::logits_row`].
    pub(crate) fn decode(&mut self, embed_row: &[f32], pos: usize) -> Result<(), EngError> {
        self.decode_inner(embed_row, pos, None, None)
    }

    /// One decode step with an explicit token ID for steps carrying n-gram PLE input rows.
    #[cfg_attr(
        not(test),
        allow(dead_code, reason = "consumed by Slice 4B qwen4exp GGUF opener")
    )]
    pub(crate) fn decode_with_ngram_token(
        &mut self,
        embed_row: &[f32],
        pos: usize,
        token: u32,
    ) -> Result<(), EngError> {
        self.decode_inner(embed_row, pos, Some(token), None)
    }

    pub(crate) fn note_dormant_tokens(&mut self, p0: usize, toks: &[u32]) -> Result<(), EngError> {
        self.dormant.as_ref().map_or(Ok(()), |d| {
            d.note_tokens(&self.ctx, &self.stream, &mut self.state, p0, toks)
        })
    }

    fn record_tok(&mut self, pos: usize, tok: Option<u32>, row: &[f32]) -> Result<(), EngError> {
        self.dormant.as_ref().map_or(Ok(()), |d| {
            d.record_decode_token(&self.ctx, &self.stream, &mut self.state, pos, tok, row)
        })
    }

    /// Only the stage boundary needs a host copy. Cache-only chunks still run every visit.
    #[cfg(all(test, target_os = "linux"))]
    pub(crate) fn run_dense_stage(
        &mut self,
        input: &[u8],
        pos: usize,
        end: DenseStageEnd,
    ) -> Result<Vec<u8>, EngError> {
        let width = self.shape.hidden * size_of::<f32>();
        let n = input.len() / width;
        if n == 0 || n > self.prefill_piece_rows()? || !input.len().is_multiple_of(width) {
            return Err(EngError::BadRequest("invalid dense stage input".into()));
        }
        ensure_rows(pos, n, self.cache_rows)?;
        self.walk(input, n, pos, None)?;
        match end {
            DenseStageEnd::Transfer => {}
            DenseStageEnd::CacheOnly => return Ok(Vec::new()),
            DenseStageEnd::Logits => {
                self.head(n - 1, n == 1 && self.dq)?;
                return Ok(Vec::new());
            }
        }
        let core = &self.rows.core;
        if core.pending_forward_delta.get() {
            return Err(EngError::BadRequest("unfinished stage residual".into()));
        }
        let mut transfer = vec![0; input.len()];
        core.resid[core.cur.get()].read_at(&self.stream, 0, &mut transfer)?;
        Ok(transfer)
    }

    /// Unconstrained greedy audit after the dense head, independent of where embeddings live.
    #[cfg(all(test, target_os = "linux"))]
    pub(crate) fn dense_stage_pick(&self) -> Result<u32, EngError> {
        use crate::kernels::cuda::resident::argmax_rows::{ArgmaxRowsCall, argmax_rows_part_bytes};
        use crate::kernels::cuda::resident::step_params::{RESULT_PAIR_BYTES, ResultPair};
        let core = &self.rows.core;
        let n = self.shape.vocab;
        // Mixer output and shortlist scratch are idle after the head on this stream.
        self.ctx.argmax_rows(
            &self.stream,
            ArgmaxRowsCall {
                m: 1,
                n,
                ld: n,
                logits: core.logits.range(0, n * size_of::<f32>())?,
                part: core.mix_out.range(0, argmax_rows_part_bytes(1))?,
                result: core.shortlist.range(0, RESULT_PAIR_BYTES)?,
            },
        )?;
        let mut pair = [0; RESULT_PAIR_BYTES];
        core.shortlist.read_at(&self.stream, 0, &mut pair)?;
        let id = ResultPair::from_bytes(pair).into_token()?;
        if id < 0 || id as usize >= n {
            return Err(EngError::Backend {
                operation: "dense_stage_pick",
                message: format!("invalid greedy id {id} for vocabulary {n}"),
            });
        }
        Ok(id as u32)
    }

    /// The parity rig's twin: also snapshots the residual row after every visit.
    #[cfg(all(test, feature = "native-cuda"))]
    pub(crate) fn decode_traced(
        &mut self,
        embed_row: &[f32],
        pos: usize,
        trace: &mut Vec<Vec<f32>>,
    ) -> Result<(), EngError> {
        self.decode_inner(embed_row, pos, None, Some(trace))
    }

    pub(super) fn decode_heat_guard(&self) -> DecodeHeatGuard<'_> {
        self.moe_heat_is_decode.set(true);
        DecodeHeatGuard(&self.moe_heat_is_decode)
    }

    fn graph_disablers(&self) -> (bool, bool) {
        (
            self.moe_heat
                .as_ref()
                .is_some_and(StepMoeHeat::disables_graph),
            self.expert_store
                .as_ref()
                .is_some_and(CompactedExpertStore::disables_graph)
                || self.ungated.has_store(),
        )
    }

    pub(super) fn moe_heat_disables_graph(&self) -> bool {
        let (h, s) = self.graph_disablers();
        h || s
    }

    pub(crate) fn finish_moe_evict_mailbox_if_armed(&self) -> Result<(), EngError> {
        let Some(store) = &self.expert_store else {
            return Ok(());
        };
        if store.is_mailbox_armed() {
            store.finish_decode_after_sync(&self.ctx, &self.stream)?;
        }
        Ok(())
    }

    pub(super) fn finish_moe_heat_step(&self, is_prefill: bool) -> Result<(), EngError> {
        let Some(heat) = self.moe_heat.as_ref() else {
            return Ok(());
        };
        heat.on_step_end(&self.ctx, &self.stream, is_prefill)?;
        if let Some(store) = self.expert_store.as_ref()
            && store.adaptive_rebalance_enabled()
            && let Some(res) = heat.with_epoch_tracker(|tracker| {
                store.maybe_rebalance_in_place(
                    &self.ctx,
                    &self.stream,
                    tracker,
                    is_prefill,
                    self.rows.piece_rows,
                )
            })
        {
            res?;
        }
        Ok(())
    }

    pub(super) fn sync_vmm_graph_generations(&mut self) {
        let cur_cow_gen = self
            .cow_pool
            .as_ref()
            .map_or(0, StepCowPool::backing_generation);
        let cur_state_gen = self.state.backing_generation();
        if cur_cow_gen != self.cow_backing_generation
            || cur_state_gen != self.state_backing_generation
        {
            // Strict generation-based CUDA Graph invalidation: stable virtual addresses alone
            // never establish safe graph replay across VMM backing changes.
            self.forget_records();
            self.cow_backing_generation = cur_cow_gen;
            self.state_backing_generation = cur_state_gen;
        }
    }

    pub(super) fn record_vmm_graph_fences(&self) -> Result<(), EngError> {
        let (cow, exp) = (self.cow_pool.as_ref(), self.expert_store.as_ref());
        CompactedExpertStore::fence_step_vmm(&self.ctx, &self.stream, cow, exp, &self.state)
    }

    /// Whether this step's single-row decode runs the short direct Q8 kernel below 256 keys.
    /// The switch is on and the carrier is plain Int8G32 with more than 16 splits. `head_dim`
    /// is 128 or 256. The verify window and dormant recall are both off.
    pub(super) fn short_direct_q8_eligible(&self) -> bool {
        if !self.short_direct_q8
            || !self.q8_kv
            || !self.kv_transform.is_none()
            || self.verify_window_active.get()
            || self.dormant.is_some()
            || self.attn_dims.row_splits <= 16
        {
            return false;
        }
        let hd = self.attn_dims.head_dim;
        hd == 128 || hd == 256
    }

    fn decode_bucket_for(&self, pos: usize) -> usize {
        if self.short_direct_q8_eligible() {
            if pos < 256 {
                0
            } else if pos < 512 {
                1
            } else if pos < 2048 {
                2
            } else {
                3
            }
        } else {
            3
        }
    }

    /// The row splits of one slot's single-row decode. A slot whose row path is the Int8 Q8 row
    /// takes the short kernel's plan below 256 keys. Every other slot keeps `base_splits`: fp16
    /// rows (no short kernel), a packed KV pair and a CoW part. The fp16 plan of one split is a
    /// different reduction from the base plan: 49 visible keys give one partial, not two. An
    /// override there only moved the single-row decode away from the window. The graph bucket is
    /// per position.
    pub(super) fn decode_row_splits(
        &self,
        base_splits: usize,
        slot: usize,
        spec_opt: Option<VisitStateSpec>,
    ) -> usize {
        if !self.short_direct_q8_eligible() || base_splits <= 16 {
            return base_splits;
        }
        let Some(pos) = self.decode_pos_override.get() else {
            return base_splits;
        };
        let slot_window = self.attn_slot_window.get(slot).copied().flatten();
        let ring = self.state.cache(slot).map_or(0, |cache| cache.ring);
        let dims = self
            .attn_slot_dims
            .get(slot)
            .copied()
            .unwrap_or(self.attn_dims);
        if !short_direct_q8_slot(
            self.short_direct_q8_slot_rows(spec_opt),
            slot_window,
            ring,
            dims.heads * dims.head_dim,
        ) {
            return base_splits;
        }
        short_direct_q8_split_limit(pos, base_splits)
    }

    /// Whether the slot's rows carry quantized planes (`attend_slot`'s `rows.q8`).
    fn slot_rows_quantized(&self, spec_opt: Option<VisitStateSpec>) -> bool {
        self.rows.kv_q8.is_some() && spec_opt.map_or(self.q8_kv, |spec| spec.is_quantized())
    }

    /// Whether the slot's single-row decode runs the Int8 Q8 row (`short_direct_q8_row_path`).
    /// A slot without a visit spec takes the step's transform on Int8G32 planes, as
    /// `Q8Attend::from_visit_spec` does.
    fn short_direct_q8_slot_rows(&self, spec_opt: Option<VisitStateSpec>) -> bool {
        let pair = spec_opt.map_or(
            crate::family::kv_format::KvPlanePair::asymmetric(
                crate::family::step::layout::KV_INT8_G32,
                crate::family::step::layout::KV_INT8_G32,
                self.kv_transform,
            ),
            |spec| {
                crate::family::kv_format::KvPlanePair::asymmetric(
                    spec.k_format,
                    spec.v_format.unwrap_or(spec.k_format),
                    spec.transform,
                )
            },
        );
        short_direct_q8_row_path(
            self.slot_rows_quantized(spec_opt),
            self.active_cow.is_some(),
            pair,
        )
    }

    pub(super) fn reset_section_marks(&self) {
        if let Some(marks) = &self.section_marks {
            marks.borrow_mut().reset();
        }
    }

    fn can_capture_decode_graph(&self, eval_active: bool, drv_seal: bool, pos: usize) -> bool {
        !eval_active
            && !drv_seal
            && !self.has_stage_trace()
            && self.gated_site.is_none()
            && !self.ungated.has_static_hyper()
            && self.ngram.is_none()
            && self.dsa_dims.is_none()
            && self.gdn_form.allows_graph_capture()
            && self.latent_graph_ok()
            && step_can_capture_graph(self.dormant.as_deref(), self.active_cow.as_ref(), pos)
    }

    fn exec_decode_step(
        &mut self,
        pos: usize,
        use_tail: bool,
        mut body: impl FnMut(&Self) -> Result<(), EngError>,
    ) -> Result<(), EngError> {
        if let Some(store) = &self.expert_store {
            store.prepare_decode_step();
        }
        self.sync_vmm_graph_generations();
        let bucket = self.decode_bucket_for(pos);
        self.decode_pos_override.set(Some(pos));
        #[cfg(all(test, feature = "native-cuda"))]
        let eval_active = crate::family::step::derived_attention::cuda_eval::is_active();
        #[cfg(not(all(test, feature = "native-cuda")))]
        let eval_active = false;
        let (drv_seal, drv_forget, _drv_scope) = self.derived.decode_prepare(eval_active, pos);
        if drv_forget {
            self.forget_records();
        }
        let can_capture = self.can_capture_decode_graph(eval_active, drv_seal, pos);
        let (heat_disables, store_disables) = self.graph_disablers();
        let use_graph = can_capture && !(heat_disables || store_disables);
        let use_trunk = can_capture && heat_disables && !store_disables;
        self.decode_trunk_graph.set(use_trunk);
        let marks_ref = use_tail.then_some(self.section_marks.as_ref()).flatten();
        if use_graph {
            let slot = if use_tail {
                &mut self.graphs.paired.tail
            } else {
                &mut self.graphs.paired.trunk
            };
            let mut replay = std::mem::take(slot.bucket_mut(bucket));
            let was_recorded = replay.recorded();
            let left = {
                let _guard = self.decode_heat_guard();
                replay.run_before_launch(
                    &self.ctx,
                    &self.stream,
                    |graph| {
                        crate::family::step::section_timing::StepSectionMarks::prepare_replay_opt(
                            marks_ref, graph,
                        )
                    },
                    || {
                        crate::family::step::section_timing::StepSectionMarks::run_marked_opt(
                            marks_ref,
                            &self.stream,
                            || body(self),
                        )?;
                        Ok(self.rows.core.cur.get())
                    },
                )
            };
            let now_recorded = replay.recorded();
            *if use_tail {
                self.graphs.paired.tail.bucket_mut(bucket)
            } else {
                self.graphs.paired.trunk.bucket_mut(bucket)
            } = replay;
            self.decode_pos_override.set(None);
            let left = crate::family::step::section_timing::StepSectionMarks::finish_result_opt(
                marks_ref,
                was_recorded,
                left,
            )?;
            self.rows.core.cur.set(left);
            if now_recorded {
                // Both capture+first-launch (`Warm -> Recorded`, where capture skipped per-launch
                // fences while `graph::window_open()` was true and `Replay::run` then launched
                // the graph on hardware) and subsequent replays require reusable per-stream VMM
                // reader fences so any subsequent unmap/shrink drains the launched graph first.
                self.record_vmm_graph_fences()?;
            }
            if let Some(h) = &self.moe_heat {
                h.record_graph_step(!was_recorded && now_recorded, was_recorded && now_recorded);
            }
        } else {
            self.graphs.invalidate_whole();
            self.window_replays.clear_mut();
            if let Some(spec) = self.verify_spec.as_mut() {
                spec.clear_graphs();
            }
            if !use_trunk {
                self.graphs.trunk.borrow_mut().clear();
            }
            let _guard = self.decode_heat_guard();
            let res = crate::family::step::section_timing::StepSectionMarks::run_marked_opt(
                marks_ref,
                &self.stream,
                || body(self),
            );
            self.decode_trunk_graph.set(false);
            self.decode_pos_override.set(None);
            crate::family::step::section_timing::StepSectionMarks::finish_result_opt(
                marks_ref, false, res,
            )?;
        }
        self.derived.sync();
        drop(_drv_scope);
        self.finish_moe_heat_step(false)?;
        let (c, d) = (self.active_cow.as_mut(), self.dormant.as_deref());
        if after_decode_cow_dormant_opt(c, d, &self.ctx, &self.stream, &mut self.state, pos)? {
            self.forget_records();
        }
        Ok(())
    }

    fn decode_inner(
        &mut self,
        embed_row: &[f32],
        pos: usize,
        ngram_token: Option<u32>,
        trace: Option<&mut Vec<Vec<f32>>>,
    ) -> Result<(), EngError> {
        let w = self.stream_width();
        if embed_row.len() != w {
            return Err(EngError::BadRequest(format!(
                "the embed row length {} is not stream width {w}",
                embed_row.len()
            )));
        }
        input_rows::stage_decode_ngram(self.family, self.ngram.as_ref(), ngram_token)?;
        ensure_rows(pos, 1, self.cache_rows).inspect_err(|_| self.clear_ngram())?;
        self.ensure_cow_writable(pos, pos + 1)
            .inspect_err(|_| self.clear_ngram())?;
        self.record_tok(pos, ngram_token, embed_row)
            .inspect_err(|_| self.clear_ngram())?;
        if trace.is_some() {
            let _drv = self.derived.scope(true, Some(pos + 1));
            self.walk(&le_f32(embed_row), 1, pos, trace)
                .inspect_err(|_| self.clear_ngram())?;
            self.head(0, self.dq)?;
            if self.derived.sync_changed() {
                self.forget_records();
            }
            if let Some(d) = &self.dormant {
                d.after_decode_step(&self.ctx, &self.stream, &mut self.state, pos)?;
            }
            return Ok(());
        }
        self.feed(&le_f32(embed_row), 1, pos)
            .inspect_err(|_| self.clear_ngram())?;
        self.exec_decode_step(pos, false, |s| {
            s.visits(1, pos, None)?;
            s.head(0, s.dq)
        })
        .inspect_err(|_| self.clear_ngram())
    }

    /// Drops the recorded steps: the next steps record again.
    pub(super) fn forget_records(&mut self) {
        self.reset_section_marks();
        self.graphs.invalidate();
        self.window_replays.clear_mut();
        if let Some(spec) = self.verify_spec.as_mut() {
            spec.clear_graphs();
        }
    }

    /// Applies a step-boundary MoE cassette selection through the shared CUDA cassette backend.
    /// Drops captured graphs and bumps the GPU CoW namespace for every weight change.
    pub(crate) fn apply_cassette_op(
        &mut self,
        op: &crate::family::step::cassette::CassetteSelectOp,
    ) -> crate::family::step::cassette::CassetteApplyOutcome {
        let outcome = if let Some(store) = self.ungated.store() {
            crate::family::step::expert_store_ungated::execute_ungated_cuda_cassette_op(
                &self.ctx,
                &self.stream,
                &self.weights,
                &mut store.borrow_mut(),
                op,
            )
        } else {
            crate::family::step::cassette::execute_cuda_cassette_op(
                &self.ctx,
                &self.stream,
                &self.weights,
                self.expert_store.as_ref(),
                crate::family::step::cassette::CassetteTargetMetadata::new(
                    None,
                    self.moe.as_ref().map(|(d, _)| d.experts),
                ),
                op,
            )
        };
        if outcome.invalidated {
            self.forget_records();
            self.expert_generation = self.expert_generation.wrapping_add(1);
            if let Some(pool) = self.cow_pool.as_ref() {
                pool.set_cassette_generation(outcome.generation_after);
            }
        }
        outcome
    }

    /// Gives the step the embedding table of the file on the device. A decode step can then take a
    /// token id and leave the id of the largest logit. Prefill chunks can gather rows on the device
    /// via [`Self::prefill_tokens`].
    pub(super) fn latent_graph_ok(&self) -> bool {
        self.latent.as_ref().is_none_or(|l| {
            !self.dq
                && (crate::kernels::cuda::resident::block_ops::MLA_GROUP..=256)
                    .contains(&l.dims.heads)
        })
    }

    pub(super) fn reject_unsupported_verify(&self, op: &str) -> Result<(), EngError> {
        self.reject_gated_or_ngram(op)?;
        if self.mixed_site.is_some() || self.latent.is_some() {
            return Err(EngError::BadRequest(format!(
                "{}: {op} is unsupported on mixed-site or latent-attention steps",
                self.family
            )));
        }
        Ok(())
    }

    pub(super) fn reject_gated_or_ngram(&self, op: &str) -> Result<(), EngError> {
        if self.gated_site.is_some() || self.ngram.is_some() {
            return Err(EngError::BadRequest(format!(
                "{}: {op} is unsupported on gated/n-gram steps",
                self.family
            )));
        }
        Ok(())
    }

    pub(crate) fn set_embedding(&mut self, table: EmbedTable) -> Result<(), EngError> {
        self.reject_gated_or_ngram("device embedding tail")?;
        if self.ungated.has_static_hyper() {
            return Err(EngError::BadRequest(format!(
                "{}: device embedding tail is unsupported on static-hyper steps",
                self.family
            )));
        }
        let cap = self.rows.piece_rows.max(1);
        let tail = Tail::from_shared_chunks(&self.ctx, Rc::new(table), self.shape.vocab, cap)?;
        self.tail = Some(tail);
        self.graphs.paired.invalidate_tail();
        Ok(())
    }

    /// Whether [`Self::prefill_tokens`] can gather chunk embeddings directly on the device.
    pub(crate) fn takes_token_chunks(&self) -> bool {
        self.dormant.is_none()
            && self.embed_norm_eps.is_none()
            && self.gated_site.is_none()
            && !self.ungated.has_static_hyper()
            && self.ngram.is_none()
            && self.tail.as_ref().is_some_and(|t| t.chunk_capacity() > 0)
    }

    /// The context the step runs on.
    pub(crate) fn context(&self) -> &CudaContext {
        &self.ctx
    }

    /// The resident vocabulary head weight.
    pub(super) fn head_weight(&self) -> &NativeWeight {
        self.weights
            .native_at(self.head_index)
            .expect("validated output.weight native index")
    }

    pub(super) fn output_norm_buf(&self) -> Option<&DeviceBuffer> {
        self.output_norm_index.map(|index| {
            self.weights
                .raw_at(index)
                .expect("validated output_norm.weight raw index")
        })
    }

    /// Number of logical trunk visits in this step.
    pub(crate) fn visit_count(&self) -> usize {
        self.layers.len()
    }

    /// Allocates multi-layout CUDA verify graphs, on-device per-row recurrent checkpoints,
    /// device tap staging, and batched verify logits/argmax scratch up to `max_drafts + 1` rows.
    pub(crate) fn enable_verify_spec(&mut self, max_drafts: usize) -> Result<(), EngError> {
        self.reject_unsupported_verify("speculative verify")?;
        if self.dsa_dims.is_some() || self.ungated.has_static_hyper() || self.ungated.has_store() {
            return Err(EngError::BadRequest(format!(
                "{}: speculative verify is unsupported on DSA, static-hyper, or ungated-store steps",
                self.family
            )));
        }
        if !self.gdn_form.allows_graph_capture() {
            return Err(EngError::BadRequest(format!(
                "{}: speculative verify is unsupported on the add-epsilon sigmoid head form",
                self.family
            )));
        }
        let s = &self.shape;
        let v = VerifySpecState::allocate(&self.ctx, &self.state, max_drafts, s.hidden, s.vocab)?;
        self.verify_spec = Some(v);
        Ok(())
    }

    /// Whether [`Self::decode_token`] is available.
    pub(crate) fn takes_tokens(&self) -> bool {
        self.tail.is_some()
    }

    /// Stream count, whether a gated site is active, and whether n-gram rows are active.
    pub(crate) fn stream_shape(&self) -> (usize, bool, bool) {
        let g = self.gated_site.is_some();
        (self.streams, g, self.ngram.is_some())
    }

    /// Runs one decode step from a token id at `pos` wholly on the device. The device gathers the
    /// embedding row and runs the step. The host reads the id of the largest of the first `vocab`
    /// logits, and a tie goes to the lower id. The logits row stays on the device
    /// as after [`Self::decode`].
    pub(crate) fn decode_token(
        &mut self,
        token: u32,
        pos: usize,
        vocab: usize,
    ) -> Result<u32, EngError> {
        let h = self.shape.hidden;
        if token as usize >= self.shape.vocab || vocab == 0 || vocab > self.shape.vocab {
            return Err(EngError::BadRequest(format!(
                "{}: token {token} or a pick over {vocab} ids is outside the vocabulary of {}",
                self.family, self.shape.vocab
            )));
        }
        ensure_rows(pos, 1, self.cache_rows)?;
        self.ensure_cow_writable(pos, pos + 1)?;
        self.tail.as_ref().ok_or_else(|| {
            EngError::BadRequest(format!("{}: no device embedding table", self.family))
        })?;
        let params = StepParams::new(token as i32, pos as i32)?;
        self.params
            .write_at_enqueue(&self.stream, 0, &params.to_bytes())?;
        self.graphs.sync_tail_vocab(vocab);
        self.record_tok(pos, Some(token), &[])?;
        let exec_res = self.exec_decode_step(pos, true, |s| {
            let tail = s.tail.as_ref().expect("checked tail");
            if let Some(ms) = &s.rows.mixed_site {
                tail.gather_step_streams(
                    &s.ctx,
                    &s.stream,
                    &s.params,
                    (s.streams, h),
                    &ms.branch,
                    &s.rows.core.resid[0],
                )?;
            } else {
                let row = s.rows.core.resid[0].range(0, h * 4)?;
                tail.gather(&s.ctx, &s.stream, &s.params, row)?;
            }
            s.visits(1, pos, None)?;
            s.head(0, s.dq)?;
            tail.pick(&s.ctx, &s.stream, &s.rows.core.logits, vocab, &s.params)
        });
        if exec_res.is_err() {
            let _ = self.finish_moe_evict_mailbox_if_armed();
            exec_res?;
        }
        let picked_res = self
            .tail
            .as_ref()
            .expect("checked tail")
            .picked(&self.stream);
        let post = match (&picked_res, &self.expert_store) {
            (Ok(_), Some(store)) if store.is_mailbox_armed() => {
                store.finish_decode_after_sync(&self.ctx, &self.stream)
            }
            (Err(_), _) => self.finish_moe_evict_mailbox_if_armed(),
            _ => Ok(()),
        };
        if picked_res.is_err() || post.is_err() {
            self.reset_section_marks();
        }
        let picked = picked_res?;
        post?;
        if let Some(marks) = &self.section_marks {
            let _ = marks.borrow_mut().complete_and_read()?;
        }
        Ok(picked)
    }

    /// Machine-readable fallback reasons classifying any active production fallback on this
    /// `LoopStep` (`operation`, `reason`, `source`), aligned with bounded tracing fields.
    pub(crate) fn fallback_reasons(&self) -> Vec<(&'static str, &'static str, &'static str)> {
        let mut out = Vec::new();
        if !self.q8_kv {
            let env = crate::env_switch::read_env_opt(
                "FIFI_STEP_KV_FORMAT",
                std::env::var("FIFI_STEP_KV_FORMAT"),
            );
            let explicit = matches!(env, Ok(Some(_)));
            let reason = if env.is_err() || self.spec.resolved_kv_pair().is_err() {
                "invalid_override"
            } else if !attend::q8_kv_geometry_ok(
                self.shape.heads_q,
                self.shape.heads_kv,
                self.shape.head_dim,
            ) {
                "unsupported_geometry"
            } else if explicit {
                "operator_override"
            } else {
                "missing_qualification"
            };
            out.push(("kv_format", reason, "FIFI_STEP_KV_FORMAT"));
        } else if self.kv_transform.is_none() {
            let reason = if std::env::var_os(attend::KV_HADAMARD_VAR).is_some() {
                "operator_override"
            } else if self.dormant.is_some() {
                "resource_constraint"
            } else if self.shape.head_dim != 256 || self.shape.heads_q != 8 * self.shape.heads_kv {
                "unsupported_geometry"
            } else {
                "missing_qualification"
            };
            out.push(("kv_transform", reason, attend::KV_HADAMARD_VAR));
        }
        if self.exact_chunks {
            out.push((
                "prefill_gemm",
                "operator_override",
                "FIFI_SENSENOVA_PREFILL_GEMM",
            ));
        }
        if self.dq {
            out.push((
                "decode_gemm",
                "operator_override",
                "FIFI_SENSENOVA_DECODE_GEMM",
            ));
        }
        if self.moe_heat_disables_graph() {
            out.push(("decode_cuda_graph", "resource_constraint", "FIFI_MOE_EVICT"));
        }
        if self.funded_sessions.unwrap_or(1) > 1 && !self.can_batch_window() {
            let reason = if !self.batched_window {
                "operator_override"
            } else {
                "unsupported_geometry"
            };
            out.push((
                "batched_decode_window",
                reason,
                sessions::STEP_BATCHED_WINDOW_VAR,
            ));
        }
        out
    }

    fn emit_fallback_telemetry(&self) {
        for (operation, reason, switch) in self.fallback_reasons() {
            tracing::info!(
                target: "family::step",
                family = self.family,
                operation = operation,
                reason = reason,
                switch = switch,
                mode = "fallback",
                "step fallback selection"
            );
        }
    }

    /// Reads and clears any pending GPU router fault word recorded by the routed MoE kernel.
    #[cfg(test)]
    pub(crate) fn take_router_fault(&self) -> Result<(), EngError> {
        self.moe.as_ref().map_or(Ok(()), |(_, scratch)| {
            scratch.take_router_fault(&self.stream)
        })
    }

    /// Whether the last step from a token id replayed its recorded step.
    #[cfg(test)]
    pub(crate) fn token_step_replayed(&self) -> bool {
        self.graphs.paired.tail.recorded()
    }

    /// Whether the last decode step replayed the recorded step.
    #[cfg(test)]
    pub(crate) fn replayed(&self) -> bool {
        self.graphs.paired.trunk.recorded()
    }

    /// Puts every projection of this card on the decoding routes or back on the quantized ones. The
    /// anatomy test compares the routes from one carried state.
    #[cfg(all(test, feature = "native-cuda"))]
    pub(crate) fn set_exact(&mut self, on: bool) {
        self.set_exact_routes(on, on);
    }

    /// The decoding routes for one-row steps and for chunks, each on its own. An accuracy run tells
    /// which of the two causes a distance from the reference.
    #[cfg(all(test, feature = "native-cuda"))]
    pub(crate) fn set_exact_routes(&mut self, rows: bool, chunks: bool) {
        (self.dq, self.exact_chunks) = (rows, chunks);
        self.forget_records();
    }

    /// One chunk at `p0` with row 0 of every visit's mixer output and residual pushed to `trace`.
    #[cfg(all(test, feature = "native-cuda"))]
    pub(crate) fn chunk_traced(
        &mut self,
        embed_rows: &[f32],
        p0: usize,
        trace: &mut Vec<Vec<f32>>,
    ) -> Result<(), EngError> {
        let m = embed_rows.len() / self.stream_width();
        self.forget_records();
        self.walk(&le_f32(embed_rows), m, p0, Some(trace))
    }

    /// Queues the head on row `row` of the chunk just walked. Uses the decoding route matching
    /// the one-row step's setting. The accuracy probe reads every row of a chunk this way.
    #[cfg(all(test, feature = "native-cuda"))]
    pub(crate) fn head_of_row(&self, row: usize) -> Result<(), EngError> {
        self.head(row, self.dq)
    }

    /// The logits row (device floats). Valid after the stream drained.
    #[cfg(test)]
    pub(crate) fn logits_row(&self) -> &DeviceBuffer {
        &self.rows.core.logits
    }

    /// The logits rows the last pooled window pass left in its scratch, `rows` of them in part
    /// order, each cut to the vocabulary. A call that takes more than one pass leaves its last
    /// pass's rows. Device tests compare them with the parts' one-row decodes.
    #[cfg(all(test, feature = "native-cuda"))]
    pub(crate) fn window_logits_rows(&self, rows: usize) -> Result<Vec<Vec<f32>>, EngError> {
        let window = self.window.as_ref().ok_or_else(|| EngError::Backend {
            operation: "window logits rows",
            message: "no pooled window ran on this step".to_owned(),
        })?;
        let stride = window.head_rows * F32;
        let mut bytes = vec![0u8; rows * stride];
        window.logits.read_at(&self.stream, 0, &mut bytes)?;
        let vocab = self.shape.vocab * F32;
        Ok(bytes
            .chunks_exact(stride)
            .map(|row| crate::family::step::tail::f32_values(&row[..vocab]))
            .collect())
    }

    /// Device buffers for logits readback and host-equal shortlist sampling.
    pub(crate) fn shortlist_io(&self) -> crate::family::step::stepper::ShortlistIo<'_> {
        self.rows
            .core
            .shortlist_io(&self.ctx, &self.stream, self.shape.vocab)
    }

    pub(crate) fn dormant_production_report(&self) -> Option<crate::sched::job::DormantReport> {
        self.dormant
            .as_ref()
            .map(|d| d.production_report(&self.state))
    }

    pub(crate) fn moe_heat_report(&self) -> Option<MoeHeatReport> {
        self.moe_heat.as_ref().map(StepMoeHeat::report)
    }

    pub(crate) fn moe_heat_counts(
        &self,
    ) -> Option<crate::family::mem::moe_heat::MoeHeatCountsSnapshot> {
        let ungated_map = self.ungated.store().map(|s| s.borrow().layer_map());
        let layer_map = ungated_map.as_deref().unwrap_or(&self.routed_layer_map);
        crate::family::step::moe_heat_gpu::moe_heat_counts_from_map(
            self.moe_heat.as_ref(),
            &self.ctx,
            &self.stream,
            layer_map,
        )
    }

    pub(crate) fn moe_evict_report(&self) -> Option<MoeEvictReport> {
        self.expert_store.as_ref().map(CompactedExpertStore::report)
    }

    pub(crate) fn trained_ceiling_cells(&self) -> usize {
        self.trained_ceiling_cells
    }

    pub(crate) fn compacted_expert_store(&self) -> Option<&CompactedExpertStore> {
        self.expert_store.as_ref()
    }

    #[cfg_attr(
        not(all(test, feature = "native-cuda")),
        allow(dead_code, reason = "consumed by Slice 2.3 NemoChonk LoopStep recipe")
    )]
    pub(crate) fn ungated_expert_store(
        &self,
    ) -> Option<&RefCell<crate::family::step::expert_store_ungated::UngatedExpertStore>> {
        self.ungated.store()
    }

    pub(crate) fn whole_stack_host_mapped_experts(&self) -> Option<WholeStackExpertResidency> {
        if self.expert_store.is_some() {
            return None;
        }
        self.whole_stack_expert_residency
    }

    pub(crate) fn configure_pooled_admission(
        &mut self,
        ceiling: usize,
        trained_ceiling: usize,
        auto_park_qualified: bool,
        headroom_bytes: u64,
    ) {
        self.ceiling_cells = ceiling;
        self.trained_ceiling_cells = trained_ceiling.max(ceiling).max(self.cache_rows);
        self.default_session_park_mode = if auto_park_qualified {
            crate::family::session_park::SessionParkMode::Auto
        } else {
            crate::family::session_park::SessionParkMode::Off
        };
        self.headroom_bytes = headroom_bytes;
    }

    pub(crate) fn default_session_park_mode(&self) -> crate::family::session_park::SessionParkMode {
        self.default_session_park_mode
    }

    pub(crate) fn is_single_plane_kv(&self) -> bool {
        self.spec.single_plane_kv
    }

    pub(crate) fn is_exact_or_traced(&self) -> bool {
        self.dq || self.exact_chunks || self.has_stage_trace()
    }

    pub(super) fn has_stage_trace(&self) -> bool {
        #[cfg(test)]
        {
            self.stage_trace.borrow().is_some()
        }
        #[cfg(not(test))]
        {
            false
        }
    }

    pub(crate) fn layer_visit_report(&self) -> Option<crate::sched::job::LayerVisitReport> {
        let (rec, physical_layers) = self.recurrence.as_ref()?;
        let kv_per_visit = if self.spec.single_plane_kv {
            self.spec.heads_kv as u64 * self.spec.head_dim as u64 * 2
        } else {
            self.spec
                .state_layout(1, self.q8_kv)
                .ok()?
                .kv_bytes_per_position()
                .ok()?
                / self.spec.attend_slots.max(1) as u64
        };
        let recurrent = (self.spec.delta_slots > 0).then_some((
            self.spec.recurrent_kind,
            self.spec.ring_floats,
            self.spec.record_floats,
        ));
        let single_plane = self.spec.single_plane_kv;
        let kv_row = crate::family::kv_format::KvRowShape {
            heads_kv: self.spec.heads_kv as u64,
            head_dim: self.spec.head_dim as u64,
        };
        let kv_fmt = if self.q8_kv {
            crate::family::step::layout::KV_INT8_G32
        } else {
            crate::family::kv_format::KvFormat::F16
        };
        crate::family::step::recipe::layer_visit_report(
            &self.layers,
            rec,
            *physical_layers,
            self.cache_rows,
            kv_per_visit,
            |visits| {
                let layout = crate::family::step::layout::StepStateLayout::from_step_slice(
                    0,
                    visits,
                    recurrent,
                    |_, _| {
                        Ok(if single_plane {
                            crate::family::step::layout::AttentionSpec::single_plane(
                                crate::family::kv_format::KvFormat::F16,
                                kv_row,
                                None,
                            )
                        } else {
                            crate::family::step::layout::AttentionSpec::uniform(
                                kv_fmt, kv_row, None,
                            )
                        })
                    },
                )
                .ok()?;
                let plan = crate::family::step::scratch::Count::default();
                State::from_layout(&plan, &layout).ok()?;
                Some(plan.total())
            },
        )
    }

    pub(crate) fn open_progressive_kv_from_env(
        &self,
        hdr: &crate::weights::GgufHeader,
    ) -> Result<Option<StepProgressiveKvCoordinator>, EngError> {
        let epl = self.moe.as_ref().map_or(0, |(d, _)| d.experts);
        let r = (
            &self.layers[..],
            self.expert_store.as_ref(),
            self.free_device_bytes(),
            self.headroom_bytes,
        );
        cow_prog_kv(
            (self.family, self.cow_pool.as_ref(), self.dormant.is_some()),
            (self.trained_ceiling_cells, epl, hdr),
            |c| self.state_layout_for(c),
            r,
        )
    }

    pub(crate) fn set_progressive_kv_ceiling(
        &mut self,
        target_tokens: usize,
    ) -> Result<(), EngError> {
        // Strictly lazy ceiling update: physical VMM chunks map on demand in
        // `GpuKvBlockPool::ensure_available_blocks` and contract via `contract_vmm_backing`.
        self.ceiling_cells = target_tokens.min(self.trained_ceiling_cells);
        Ok(())
    }

    pub(crate) fn existing_resource_ledger(&self) -> Option<VmmAdmission> {
        self.weights.step_admission(self.vmm_ledger.as_ref())
    }

    pub(crate) fn dormant_executor(&self) -> Option<&StepDormantExecutor> {
        self.dormant.as_deref()
    }

    pub(crate) fn bind_accounting_ledger(&self, ledger: &Arc<ResourceLedger>) {
        *self.accounting_ledger.borrow_mut() = Some(Arc::clone(ledger));
        self.ungated.bind_accounting_ledger(ledger);
    }

    pub(crate) fn vmm_kv_telemetry_input(
        &self,
        total_parts: usize,
        reclaimable_parts: usize,
        logical_parts_ceiling: usize,
    ) -> Option<PooledKvVmmTelemetryInput> {
        let (_, _, recurrent_per_part) = self.state.category_backed_bytes();
        if let Some(cow) = &self.cow_pool
            && cow.is_vmm()
        {
            let fixed = recurrent_per_part
                .saturating_add(cow.per_part_overhead_bytes())
                .saturating_add(STEP_PARAMS_BYTES as u64);
            return cow.vmm_telemetry_input(
                fixed.saturating_mul(total_parts as u64),
                fixed.saturating_mul(logical_parts_ceiling.max(total_parts) as u64),
                fixed.saturating_mul(reclaimable_parts as u64),
            );
        }
        if self.state.is_vmm_f16()
            && let Some(VmmAdmission { ledger, .. }) = &self.vmm_ledger
        {
            let (global_phys, _, _) = self.state.category_backed_bytes();
            let bpc = self.state.global_kv_bytes_per_position();
            let logical_ceiling = (self.state.vmm_f16_max_rows() as u64)
                .saturating_mul(bpc)
                .saturating_mul(logical_parts_ceiling.max(total_parts) as u64);
            let dense_mapped = (self.state.rows() as u64).saturating_mul(bpc);
            let stranded = global_phys.saturating_sub(dense_mapped);
            let fixed = recurrent_per_part.saturating_add(STEP_PARAMS_BYTES as u64);
            return Some(PooledKvVmmTelemetryInput {
                domain: ledger.canonical_device_domain(),
                owner: self.state.vmm_f16_owner(),
                logical_ceiling_bytes: logical_ceiling,
                occupied_bytes: dense_mapped.saturating_mul(total_parts as u64),
                sidecar_bytes: 0,
                padding_bytes: stranded.saturating_mul(total_parts as u64),
                shared_bytes: 0,
                reclaimable_bytes: 0,
                live_bytes: None,
                transient_peak_bytes: 0,
                recurrent_backed_bytes: fixed.saturating_mul(total_parts as u64),
                recurrent_logical_bytes: fixed
                    .saturating_mul(logical_parts_ceiling.max(total_parts) as u64),
                recurrent_reclaimable_bytes: fixed.saturating_mul(reclaimable_parts as u64),
            });
        }
        None
    }

    pub(crate) fn assess_reclaim_for_demand(
        &self,
        deficit_bytes: u64,
        protected_commitments: u64,
        prefill_active: bool,
    ) -> crate::family::mem::moe_evict::ReclaimDisposition {
        prog_kv::moe_assess_demand(
            self.expert_store.as_ref(),
            self.moe_heat.as_ref(),
            &self.ctx,
            Some(deficit_bytes),
            None,
            Some(protected_commitments),
            prefill_active,
            self.rows.piece_rows,
        )
    }

    pub(crate) fn would_restore_on_slack(&self, slack_bytes: u64, prefill_active: bool) -> bool {
        prog_kv::moe_would_demand(
            self.expert_store.as_ref(),
            self.moe_heat.as_ref(),
            &self.ctx,
            None,
            Some((slack_bytes, true)),
            prefill_active,
            self.rows.piece_rows,
        )
    }

    pub(crate) fn total_device_bytes(&self) -> Option<u64> {
        self.ctx
            .memory_info()
            .ok()
            .and_then(|i| u64::try_from(i.total).ok())
    }

    pub(crate) fn expert_residency_vram(&self) -> (u64, u64, usize) {
        prog_kv::moe_expert_residency_snapshot(self.expert_store.as_ref())
    }

    pub(crate) fn run_expert_residency_op(
        &mut self,
        op: prog_kv::ExpertResidencyOp<'_>,
    ) -> Result<prog_kv::ExpertResidencyOpResult, (Vec<u32>, EngError)> {
        let piece_rows = self.rows.piece_rows;
        let (graphs, window_replays, vs, eg) = (
            &mut self.graphs,
            &mut self.window_replays,
            &mut self.verify_spec,
            &mut self.expert_generation,
        );
        prog_kv::run_cuda_expert_residency_op(
            &mut self.expert_store,
            self.moe_heat.as_ref(),
            &self.ctx,
            &self.stream,
            self.family,
            piece_rows,
            true,
            op,
            || {
                graphs.invalidate();
                window_replays.clear_mut();
                if let Some(spec) = vs.as_mut() {
                    spec.clear_graphs();
                }
                *eg = eg.wrapping_add(1);
            },
        )
    }

    #[cfg(test)]
    pub(crate) fn dormant_report(&self) -> Option<DormantStepReport> {
        self.dormant.as_ref().map(|d| d.report(&self.state))
    }

    /// Clears the carried state for a new session on the same card. The GDN state, conv rings,
    /// and attention planes return to the zeros of [`LoopStep::open`]. Clearing the planes too
    /// ensures a session ending on a non-finite value leaves nothing for a masked read. The
    /// residual cursor returns to its start. Only the carried state is cleared because a step
    /// overwrites every scratch row before its first read. The fills queue on the step's stream,
    /// behind a step still in flight.
    pub(crate) fn reset(&mut self) -> Result<(), EngError> {
        self.reset_section_marks();
        self.finish_moe_evict_mailbox_if_armed()?;
        if self.derived.reset() {
            self.forget_records();
        }
        if let Some(d) = &self.dormant {
            d.reset(&self.ctx, &self.stream, &mut self.state)?;
            self.forget_records();
        }
        if let (Some(pool), Some(cow)) = (&self.cow_pool, &mut self.active_cow) {
            cow.reset_in_place(&self.stream, pool.active_namespace())?;
        }
        self.state.reset(&self.stream)?;
        if let Some(ng) = &self.ngram {
            ng.reset(&self.stream)?;
        }
        self.rows.core.cur.set(0);
        Ok(())
    }

    /// Starts a new sequence on the rows the planes hold. The GDN state and conv rings return to
    /// zeros, and the planes stay. A step reads no cache row at or above its position. Thus the new
    /// sequence matches the bits after [`Self::reset`]. A sequence returning to a kept state finds
    /// its rows below that position.
    pub(crate) fn reset_running(&mut self) -> Result<(), EngError> {
        self.reset_section_marks();
        self.finish_moe_evict_mailbox_if_armed()?;
        if self.derived.reset() {
            self.forget_records();
        }
        if let Some(d) = &self.dormant {
            d.reset_running()?;
            self.forget_records();
        }
        if let (Some(pool), Some(cow)) = (&self.cow_pool, &mut self.active_cow) {
            cow.reset_in_place(&self.stream, pool.active_namespace())?;
        }
        let base_res = keep::reset_running(&self.state, &self.stream);
        let ng_res = self
            .ngram
            .as_ref()
            .map_or(Ok(()), |n| n.reset(&self.stream));
        base_res.and(ng_res)?;
        self.rows.core.cur.set(0);
        Ok(())
    }

    /// The bytes of one [`Kept`] of this step.
    pub(crate) fn kept_bytes(&self) -> u64 {
        keep::bytes_with_ngram(&self.state, self.ngram.as_ref())
    }

    /// The GDN state and the conv rings after `rows` positions, after the queued steps ran.
    pub(crate) fn keep(&self, rows: usize) -> Result<Kept, EngError> {
        keep::keep_with_ngram(&self.state, &self.stream, rows, self.ngram.as_ref())
    }

    /// Returns to a kept state. The copies land in the buffers the recorded steps name, so both
    /// records stay valid: the next decode step replays.
    pub(crate) fn put_back(&mut self, kept: &Kept) -> Result<(), EngError> {
        let prepared = keep::prepare_put_back(&self.state, kept, self.ngram.as_ref(), self.family)?;
        if self.derived.reset() {
            self.forget_records();
        }
        let (c, d) = (self.active_cow.as_mut(), self.dormant.as_deref());
        if put_back_with_cow_dormant(c, d, &self.ctx, &self.stream, &mut self.state, kept.rows)? {
            self.forget_records();
        }
        let (s, st, ng) = (&self.state, &self.stream, self.ngram.as_ref());
        let res = keep::write_put_back(s, st, kept.rows, prepared, ng);
        if res.is_err() && self.ngram.is_some() {
            let _ = self.reset_running();
        }
        res?;
        self.rows.core.cur.set(0);
        Ok(())
    }

    /// Fills every cache plane from row `from` onward with the two bytes `word`. Supports the test
    /// showing a step reads no row at or above its position.
    #[cfg(all(test, feature = "native-cuda"))]
    pub(crate) fn fill_planes(&self, from: usize, word: [u8; 2]) -> Result<(), EngError> {
        let row = self.shape.heads_kv * self.shape.head_dim * 2;
        let fill: Vec<u8> = word.repeat((self.cache_rows - from) * row / 2);
        for buffer in self.state.buffers().skip(self.state.running().count()) {
            buffer.write_at(&self.stream, from * row, &fill)?;
        }
        Ok(())
    }

    /// The stored block and head weight bytes one decode step reads: every visit's dense
    /// weights (the loop layers once per revisit) and the head.
    #[cfg(all(test, feature = "native-cuda"))]
    pub(crate) fn step_weight_bytes(&self) -> usize {
        let trunk: usize = self.sweep_weights().iter().map(|w| w.bytes()).sum();
        trunk
    }

    /// Device microbenchmark, not a gate. Runs every matvec of the decode walk at `ncols`
    /// activation columns, reading weights once for `ncols` tokens as a batched step would. Returns
    /// the microseconds of one sweep for each of `groups` groups. Each group queues `sweeps` sweeps
    /// (about 1,825 host calls for five), synchronizes once, and divides elapsed time by `sweeps`.
    /// The first group warms the card up and is dropped. The inputs are zero, and the outputs are
    /// never read. The figure excludes the step's drain points, norm kernels, and mHC glue kernels.
    /// It includes any device idle where the host submission stream falls behind inside a group,
    /// most likely for small matrices. Above four columns, `matvec_native` takes the vendored MMVQ
    /// geometry that single-column decode never takes. With `dq`, every weight goes through the f32
    /// decode matvec over one f32 row regardless of `ncols`. That is the same call the step issues
    /// on its dq route.
    #[cfg(all(test, feature = "native-cuda"))]
    pub(crate) fn sweep_micros(
        &self,
        ncols: usize,
        sweeps: usize,
        groups: usize,
        dq: bool,
    ) -> Result<Vec<f64>, EngError> {
        self.sweep_list_micros(&self.sweep_weights(), ncols, sweeps, groups, dq)
    }

    /// Runs the same sweep for each distinct weight shape (k, rows, quant) at one column on both
    /// routes. Returns the shape and the microseconds of each group on the matvec route and on the
    /// dq route.
    #[cfg(all(test, feature = "native-cuda"))]
    pub(crate) fn sweep_shape_micros(
        &self,
        sweeps: usize,
        groups: usize,
    ) -> Result<Vec<ShapeSweep>, EngError> {
        use crate::kernels::cuda::resident::matvec_q::QuantType;
        let mut shapes: Vec<(usize, usize, QuantType, Vec<&NativeWeight>)> = Vec::new();
        for w in self.sweep_weights() {
            let key = (w.k(), w.n_rows(), w.quant());
            match shapes.iter_mut().find(|s| (s.0, s.1, s.2) == key) {
                Some(s) => s.3.push(w),
                None => shapes.push((key.0, key.1, key.2, vec![w])),
            }
        }
        let mut out = Vec::with_capacity(shapes.len());
        for (k, rows, quant, weights) in shapes {
            let shape = format!("k {k} rows {rows} {quant:?}, {} weights", weights.len());
            let matvec = self.sweep_list_micros(&weights, 1, sweeps, groups, false)?;
            let dq = self.sweep_list_micros(&weights, 1, sweeps, groups, true)?;
            out.push((shape, matvec, dq));
        }
        Ok(out)
    }

    /// Every weight the decode walk's projections read, in walk order.
    #[cfg(all(test, feature = "native-cuda"))]
    fn sweep_weights(&self) -> Vec<&NativeWeight> {
        let map = Map {
            family: self.family,
            weights: &*self.weights,
            derived: None,
        };
        let mut weights = Vec::new();
        for layer in &self.layers {
            match &layer.mixer {
                Mixer::Delta { names, .. } => {
                    let resolved = names.resolve(&map, self.delta_dims).expect("a delta layer");
                    weights.extend(resolved.projections());
                }
                Mixer::Attend {
                    scoring:
                        attend::Scoring::Rotary {
                            stem,
                            gate,
                            norms,
                            sinks,
                        },
                    ..
                } => {
                    let resolved = attend::resolve(
                        &map,
                        stem,
                        self.attn_dims,
                        gate.is_some(),
                        *norms,
                        sinks.as_deref(),
                    )
                    .expect("a layer");
                    weights.extend(resolved.projections());
                }
                Mixer::Attend { .. } | Mixer::Mamba { .. } | Mixer::None => {}
            }
            match &layer.forward {
                Forward::Dense(names) => {
                    weights.extend(names.iter().map(|n| map.native(n).expect("a projection")));
                }
                Forward::DenseUngated { up, down, .. } => {
                    weights.push(map.native(up).expect("a projection"));
                    weights.push(map.native(down).expect("a projection"));
                }
                _ => {}
            }
        }
        weights.push(self.head_weight());
        weights
    }

    #[cfg(all(test, feature = "native-cuda"))]
    fn sweep_list_micros(
        &self,
        weights: &[&NativeWeight],
        ncols: usize,
        sweeps: usize,
        groups: usize,
        dq: bool,
    ) -> Result<Vec<f64>, EngError> {
        let (k_max, rows_max) = weights
            .iter()
            .fold((0, 0), |(k, n), w| (k.max(w.k()), n.max(w.n_rows())));
        let x = self.ctx.upload(&vec![0u8; ncols * q8_row(k_max)?])?;
        let x_f32 = self.ctx.upload(&le_f32(&vec![0.0; k_max]))?;
        let y = self.ctx.upload(&le_f32(&vec![0.0; ncols * rows_max]))?;
        let mut out = Vec::with_capacity(groups);
        for _ in 0..=groups {
            let t0 = std::time::Instant::now();
            for _ in 0..sweeps {
                for w in weights {
                    let y_w = y.range(0, ncols * w.n_rows() * F32)?;
                    if dq {
                        self.ctx.matvec_dq_native(
                            &self.stream,
                            w,
                            x_f32.range(0, w.k() * F32)?,
                            y_w,
                        )?;
                    } else {
                        let x_w = x.range(0, ncols * q8_row(w.k())?)?;
                        self.ctx.matvec_native(&self.stream, w, x_w, y_w, ncols)?;
                    }
                }
            }
            self.stream.synchronize()?;
            out.push(t0.elapsed().as_secs_f64() * 1e6 / sweeps as f64);
        }
        out.remove(0);
        Ok(out)
    }

    /// The carried state for the parity rigs as (piece, buffer, byte offset, byte length). Includes
    /// the hidden row and every attention visit's K and V planes over the first `rows` rows (fp16).
    /// Also includes every GDN visit's record and conv ring (f32).
    #[cfg(all(test, feature = "native-cuda"))]
    pub(crate) fn carried(
        &self,
        rows: usize,
    ) -> Result<Vec<(Carried, &DeviceBuffer, usize, usize)>, EngError> {
        let shape = &self.shape;
        let mut out = Vec::new();
        for (il, layer) in self.layers.iter().enumerate() {
            match &layer.mixer {
                Mixer::Attend { slot, .. } => {
                    let plane = rows * shape.heads_kv * shape.head_dim * 2;
                    let cache = self.state.cache(*slot)?;
                    out.push((Carried::K(il), cache.k, 0, plane));
                    out.push((Carried::V(il), cache.v, 0, plane));
                }
                Mixer::Delta { slot, .. } => {
                    let rec = shape.delta_value_heads * shape.delta_key_dim * shape.delta_value_dim;
                    let ring = self.delta_dims.conv_dim * (shape.conv_kernel - 1);
                    let (rings, records) = self.state.delta_buffers()?;
                    out.push((Carried::Rec(il), records, *slot * rec * 4, rec * 4));
                    out.push((Carried::Ring(il), rings, *slot * ring * 4, ring * 4));
                }
                Mixer::Mamba { .. } | Mixer::None => {}
            }
        }
        out.push((
            Carried::Hidden,
            &self.rows.core.resid[self.rows.core.cur.get()],
            0,
            shape.hidden * 4,
        ));
        Ok(out)
    }

    /// The step's stream: a read enqueued on it lands behind the step's kernels.
    #[cfg(test)]
    pub(crate) fn stream(&self) -> &DeviceStream {
        &self.stream
    }

    /// The resolved plan specification of this loaded step.
    pub(crate) fn resolved_spec(&self) -> &StepPlanSpec {
        &self.spec
    }

    #[cfg(test)]
    pub(crate) fn state_for_test(&self) -> &crate::family::step::state::State {
        &self.state
    }

    #[cfg(test)]
    pub(crate) fn grow_active_state_for_test(
        &mut self,
        cells: usize,
        fed: usize,
    ) -> Result<(), EngError> {
        self.stream.synchronize()?;
        let layout = self.state_layout_for(cells)?;
        let grown = self
            .state
            .grow_cuda(&self.ctx, &self.stream, &layout, fed)?;
        self.graphs.invalidate();
        self.window_replays.clear_mut();
        self.derived.reset();
        self.state = grown;
        self.state_backing_generation = self.state.backing_generation();
        self.cache_rows = cells;
        self.rows.core.cur.set(0);
        Ok(())
    }

    #[cfg(test)]
    pub(crate) fn trace_next_feed(&self) {
        *self.stage_trace.borrow_mut() = Some(Vec::new());
    }

    #[cfg(test)]
    pub(crate) fn take_trace(&self) -> Vec<(String, Vec<f32>)> {
        self.stage_trace.borrow_mut().take().unwrap_or_default()
    }

    #[cfg(test)]
    pub(crate) fn grow_cells(&mut self, new_cells: usize, fed: usize) -> Result<(), EngError> {
        if new_cells < fed || new_cells == 0 {
            return Err(EngError::BadRequest(format!(
                "{}: grow_cells target {new_cells} invalid for fed={fed}",
                self.family
            )));
        }
        self.grow_active_state_for_test(new_cells, fed)?;
        self.stream.synchronize()
    }

    #[cfg(test)]
    pub(crate) fn time_latent_scores(
        &self,
        n: usize,
        p0: usize,
        rounds: usize,
    ) -> Result<f64, EngError> {
        let slots = self
            .latent
            .as_ref()
            .map_or(0, |ext| ext.slot_to_factor.len());
        self.stream.synchronize()?;
        let start = std::time::Instant::now();
        for _ in 0..rounds {
            for slot in 0..slots {
                let (dims, rows) =
                    <Self as crate::family::step::recipe::Model>::latent(self, slot, n)?;
                let exact = <Self as crate::family::step::recipe::Model>::exact(self, n);
                attend::latent::attend(&self.io(exact), dims, &rows, n, p0)?;
            }
        }
        self.stream.synchronize()?;
        Ok(start.elapsed().as_secs_f64() / rounds as f64)
    }

    #[cfg(test)]
    pub(crate) fn delta_slots(&self) -> Vec<(usize, usize)> {
        self.layers
            .iter()
            .filter_map(|layer| match &layer.mixer {
                Mixer::Delta { names, slot } => {
                    let block = names
                        .conv
                        .strip_prefix("blk.")
                        .and_then(|rest| rest.split('.').next())
                        .and_then(|b| b.parse().ok())
                        .unwrap_or(usize::MAX);
                    Some((block, *slot))
                }
                Mixer::Attend { .. } | Mixer::Mamba { .. } | Mixer::None => None,
            })
            .collect()
    }

    #[cfg(test)]
    pub(crate) fn loop_account(&self) -> Option<serde_json::Value> {
        let report = self.layer_visit_report()?;
        let memory = self.ctx.memory_info().ok()?;
        let layout = self.state_layout_for(0).ok()?;
        let plan = crate::family::step::scratch::Count::default();
        State::from_layout(&plan, &layout).ok()?;
        let derived_bytes = self
            .derived_weights
            .as_ref()
            .map_or(0, |w| w.device_bytes() as u64);
        let kv_per_pos = self
            .state_layout_for(1)
            .ok()?
            .kv_bytes_per_position()
            .ok()?;
        Some(serde_json::json!({
            "passes": report.passes,
            "core_layers": report.core_layers,
            "physical_layers": report.physical_layers,
            "logical_visits": report.logical_visits,
            "replay_visits": report.replay_visits,
            "replay_state_bytes": report.replay_state_bytes,
            "cells": self.cache_rows,
            "resident_bytes": memory.total - memory.free,
            "device_total_bytes": memory.total,
            "state_bytes": plan.total() + derived_bytes,
            "kv_bytes_per_position": kv_per_pos,
        }))
    }

    #[cfg(test)]
    pub(crate) fn chunk_last_logits_bytes(&self, row: usize) -> Result<Vec<u8>, EngError> {
        self.head(row, self.dq)?;
        let mut bytes = vec![0u8; self.shape.vocab * F32];
        self.rows.core.logits.read_at(&self.stream, 0, &mut bytes)?;
        Ok(bytes)
    }

    #[cfg(test)]
    pub(crate) fn fill_latent_cache(&self, from: usize, word: [u8; 2]) -> Result<(), EngError> {
        if !self.spec.single_plane_kv || from >= self.cache_rows {
            return Ok(());
        }
        let row_bytes = self.spec.heads_kv * self.spec.head_dim * 2;
        let fill: Vec<u8> = word.repeat((self.cache_rows - from) * (row_bytes / 2));
        for slot in 0..self.spec.attend_slots {
            self.state
                .key_buffer(slot)?
                .write_at(&self.stream, from * row_bytes, &fill)?;
        }
        Ok(())
    }

    fn params_word(&self, offset: usize) -> Result<DeviceRange<'_>, EngError> {
        self.params.range(offset, 4)
    }
}

impl Drop for LoopStep<'_> {
    fn drop(&mut self) {
        StepCowPool::clear_l2_window_opt(self.cow_pool.as_ref(), &self.stream);
        // Drain pending GPU work before owned weights and buffers release.
        let _ = self.stream.synchronize();
        // A cancelled or terminated step must not leave an actionable report behind.
        self.accounting.invalidate();
    }
}

#[cfg(test)]
mod kv_request_tests {
    use super::LoopStep;
    use crate::family::kv_format::KvPlanePair;
    use crate::family::kv_format::policy::KvStepRequest;

    #[test]
    fn a_compiled_packed_pair_becomes_an_explicit_packed_request() {
        let pair = KvPlanePair::parse_spec("k8v4_sym").unwrap();
        assert_eq!(
            LoopStep::step_kv_request_from_raw(Some("k8v4_sym")).unwrap(),
            KvStepRequest::ExplicitPacked(pair)
        );
    }

    #[test]
    fn an_uncompiled_packed_pair_is_refused() {
        let err = LoopStep::step_kv_request_from_raw(Some("k:int6-g32,v:int5-g32")).unwrap_err();
        assert!(
            err.describe().contains("packed LoopStep attention kernels"),
            "{}",
            err.describe()
        );
    }

    #[test]
    fn the_legacy_forms_keep_their_requests() {
        assert_eq!(
            LoopStep::step_kv_request_from_raw(None).unwrap(),
            KvStepRequest::Automatic
        );
        assert_eq!(
            LoopStep::step_kv_request_from_raw(Some("q8")).unwrap(),
            KvStepRequest::ExplicitInt8G32
        );
        assert_eq!(
            LoopStep::step_kv_request_from_raw(Some("f16")).unwrap(),
            KvStepRequest::ExplicitReference
        );
    }

    #[test]
    fn short_direct_q8_switch_honors_capability_default_and_rollback() {
        use super::resolve_short_direct_q8;
        use std::ffi::OsStr;

        assert!(resolve_short_direct_q8(None, false, Some((8, 6))));
        assert!(!resolve_short_direct_q8(None, true, Some((8, 6))));
        assert!(!resolve_short_direct_q8(None, false, Some((7, 5))));
        assert!(!resolve_short_direct_q8(None, false, None));
        for off in ["0", "false", "off", "no", "", "yes", "bogus"] {
            assert!(
                !resolve_short_direct_q8(Some(OsStr::new(off)), false, Some((8, 6))),
                "{off:?} must disable discrete sm_86 default"
            );
        }
        for on in ["1", "true", "on"] {
            assert!(
                resolve_short_direct_q8(Some(OsStr::new(on)), true, Some((8, 6))),
                "{on:?} must opt in on integrated sm_86"
            );
            assert!(
                resolve_short_direct_q8(Some(OsStr::new(on)), false, Some((7, 5))),
                "{on:?} must opt in on discrete sm_75"
            );
        }
        assert!(!resolve_short_direct_q8(
            Some(OsStr::new("0")),
            true,
            Some((8, 6))
        ));
        assert!(!resolve_short_direct_q8(
            Some(OsStr::new("bogus")),
            true,
            Some((8, 6))
        ));
    }
}

/// Capability-scoped switch for single-pass short-context KV8 decode (`attn_q8_short_k`).
/// Defaults on for discrete `sm_80+` CUDA. Set `0`, `false`, `off`, or `no` to roll back.
pub(crate) const STEP_SHORT_Q8_DIRECT_VAR: &str = "FIFI_STEP_SHORT_Q8_DIRECT";

/// The split limit of a decode at `effective_pos` under the short direct rule. Below 256 the
/// limit is one split (the short kernel), then 16 below 512 and 32 below 2048. From 2048 the
/// limit is the base limit. The many-rows entry applies the same rule to each row at run time.
/// A pin test ties the two copies.
pub(crate) fn short_direct_q8_split_limit(effective_pos: usize, base_splits: usize) -> usize {
    if effective_pos < 256 {
        1.min(base_splits)
    } else if effective_pos < 512 {
        16.min(base_splits)
    } else if effective_pos < 2048 {
        32.min(base_splits)
    } else {
        base_splits
    }
}

/// Whether a slot's single-row decode runs the Int8 Q8 row, the only row path that takes the
/// short kernel. `rotary_row_q8` sends a CoW-backed step or a packed KV pair to its other rows
/// first, and each of those plans with `dims.row_splits`. `short_direct_q8_eligible` turns the
/// rule off for a dormant executor.
pub(crate) fn short_direct_q8_row_path(
    quantized: bool,
    cow: bool,
    pair: crate::family::kv_format::KvPlanePair,
) -> bool {
    quantized && !cow && !crate::family::step::is_packed_kv_pair(pair)
}

/// Whether a slot's single-row decode runs the short Q8 kernel. The slot's rows take the Int8
/// Q8 row (`quantized`, see `short_direct_q8_row_path`). The slot is plain and linear (no
/// window, no ring). The width takes the packed q8 output. A slot that fails one condition keeps
/// its base plan. The other conditions of that path are the same for every slot. The output
/// projection reads q8, and no family passes attention sinks.
pub(crate) fn short_direct_q8_slot(
    quantized: bool,
    window: Option<usize>,
    ring: usize,
    width: usize,
) -> bool {
    quantized && window.is_none() && ring == 0 && width.is_multiple_of(512)
}

#[cfg(test)]
mod short_direct_q8_slot_tests {
    use super::{short_direct_q8_row_path, short_direct_q8_slot};
    use crate::family::kv_format::{KvFormat, KvPlanePair, KvTransformMeta};
    use crate::family::step::layout::KV_INT8_G32;

    #[test]
    fn only_a_quantized_linear_slot_of_a_packed_width_takes_the_short_plan() {
        // Muse Glimmer: 32 heads x 128 = 4096 wide. The 13 full NoPE layers keep quantized
        // planes; the 39 sliding layers run the fp16 kernels on a window and a ring.
        assert!(short_direct_q8_slot(true, None, 0, 4096));
        assert!(!short_direct_q8_slot(false, Some(2063), 2063, 4096));
        assert!(!short_direct_q8_slot(true, Some(2063), 2063, 4096));
        assert!(!short_direct_q8_slot(false, None, 0, 4096));
        assert!(!short_direct_q8_slot(true, None, 0, 2 * 128));
        assert!(short_direct_q8_slot(true, None, 0, 4 * 128));
    }

    #[test]
    fn a_packed_pair_or_a_cow_part_keeps_the_base_plan() {
        let plain = KvPlanePair::asymmetric(KV_INT8_G32, KV_INT8_G32, KvTransformMeta::NONE);
        assert!(short_direct_q8_row_path(true, false, plain));
        assert!(!short_direct_q8_row_path(false, false, plain));
        assert!(!short_direct_q8_row_path(true, true, plain));
        // An FIFI_STEP_KV_FORMAT pair with a low-bit plane: the row function takes
        // rotary_row_packed, which plans with dims.row_splits.
        let int4_v = KvPlanePair::asymmetric(
            KV_INT8_G32,
            KvFormat::Int4 {
                group: 32,
                scale_bytes: 2,
            },
            KvTransformMeta::NONE,
        );
        assert!(!short_direct_q8_row_path(true, false, int4_v));
        let int4_k = KvPlanePair::asymmetric(
            KvFormat::Int4Asym {
                group: 32,
                param_bytes: 4,
            },
            KV_INT8_G32,
            KvTransformMeta::NONE,
        );
        assert!(!short_direct_q8_row_path(true, false, int4_k));
    }
}

fn resolve_short_direct_q8(
    raw: Option<&std::ffi::OsStr>,
    integrated: bool,
    cc: Option<(u32, u32)>,
) -> bool {
    let qualified_default = !integrated && cc.is_some_and(|(major, _)| major >= 8);
    crate::env_switch::eval_scoped_switch(STEP_SHORT_Q8_DIRECT_VAR, raw, qualified_default)
}

#[cfg(test)]
mod step_extensions_tests {
    use super::{MixedSiteConfig, StepExtensions};
    use crate::EngError;
    use crate::family::step::ffn::Join;
    use crate::family::step::scratch::ChannelDeltaScratchSpec;

    #[test]
    fn default_and_valid_mixed_situ_channel_delta_extensions_validate() {
        let def = StepExtensions::default();
        assert_eq!(def.streams, 1);
        assert_eq!(def.mixed_site, None);
        assert_eq!(def.ffn_join, Join::Swiglu);
        assert_eq!(def.channel_delta, None);
        assert!(def.derived_weights.is_none());
        def.validate("test").expect("default extensions valid");

        let ext = StepExtensions {
            streams: crate::family::step::site::MIXED,
            mixed_site: Some(MixedSiteConfig {
                eps: 1e-6,
                magnitude: 1.0,
            }),
            ffn_join: Join::Situ {
                beta: 4.0,
                linear_beta: 25.0,
            },
            channel_delta: Some(ChannelDeltaScratchSpec {
                time_step_rank: 128,
                heads: 40,
                width: 5120,
            }),
            ..StepExtensions::default()
        };
        ext.validate("test")
            .expect("mixed+situ+channel_delta valid");
    }

    #[test]
    fn invalid_step_extensions_fail_closed() {
        let cases = [
            StepExtensions {
                streams: 0,
                ..StepExtensions::default()
            },
            StepExtensions {
                streams: 2,
                mixed_site: Some(MixedSiteConfig {
                    eps: 1e-6,
                    magnitude: 1.0,
                }),
                ..StepExtensions::default()
            },
            StepExtensions {
                streams: crate::family::step::site::MIXED,
                mixed_site: Some(MixedSiteConfig {
                    eps: f32::NAN,
                    magnitude: 1.0,
                }),
                ..StepExtensions::default()
            },
            StepExtensions {
                streams: crate::family::step::site::MIXED,
                mixed_site: Some(MixedSiteConfig {
                    eps: 1e-6,
                    magnitude: 0.0,
                }),
                ..StepExtensions::default()
            },
            StepExtensions {
                channel_delta: Some(ChannelDeltaScratchSpec {
                    time_step_rank: 0,
                    heads: 4,
                    width: 128,
                }),
                ..StepExtensions::default()
            },
            StepExtensions {
                channel_delta: Some(ChannelDeltaScratchSpec {
                    time_step_rank: 8,
                    heads: 0,
                    width: 128,
                }),
                ..StepExtensions::default()
            },
            StepExtensions {
                channel_delta: Some(ChannelDeltaScratchSpec {
                    time_step_rank: 8,
                    heads: 4,
                    width: 0,
                }),
                ..StepExtensions::default()
            },
            StepExtensions {
                ffn_join: Join::ClampedRelu2 { clamp: 1.0 },
                ..StepExtensions::default()
            },
            StepExtensions {
                ffn_join: Join::Situ {
                    beta: f32::NAN,
                    linear_beta: 25.0,
                },
                ..StepExtensions::default()
            },
            StepExtensions {
                ffn_join: Join::Situ {
                    beta: 4.0,
                    linear_beta: f32::INFINITY,
                },
                ..StepExtensions::default()
            },
        ];
        for ext in cases {
            assert!(
                matches!(ext.validate("test"), Err(EngError::BadRequest(_))),
                "expected BadRequest for invalid StepExtensions"
            );
        }
    }

    #[test]
    fn validate_step_extensions_for_layers_checks_mixed_channel_and_latent() {
        use super::validate_step_extensions_for_layers;
        use crate::family::step::dormant_exec::StepPlanSpec;
        use crate::family::step::recipe::{Forward, Layer, Mixer, Scoring, Site};
        use crate::family::step::{attend, delta};

        let delta_dims = delta::Dims {
            key_heads: 8,
            key_dim: 128,
            value_heads: 8,
            value_dim: 128,
            conv_kernel: 4,
            conv_dim: 3072,
        };
        let make_mixed = || Layer {
            norms: [Some("a".into()), Some("b".into())],
            site: Site::Mixed {
                halves: [
                    ["h0".into(), "h1".into(), "h2".into()],
                    ["h3".into(), "h4".into(), "h5".into()],
                ],
            },
            mixer: Mixer::Delta {
                slot: 0,
                names: Box::new(delta::DeltaNames {
                    rule: delta::RuleNames::Channels {
                        inputs: ["q".into(), "k".into(), "v".into(), "g".into()],
                        decay_a: "da".into(),
                        decay_b: "db".into(),
                        rank: 64,
                        beta: "be".into(),
                        delta: "de".into(),
                        lower_bound: -5.0,
                        norm_eps: 1e-6,
                    },
                    out: "o".into(),
                    conv: "c".into(),
                    a: "sa".into(),
                    dt_bias: "dt".into(),
                    norm: "sn".into(),
                }),
            },
            forward: Forward::Dense(["fg".into(), "fu".into(), "fd".into()]),
        };
        let make_latent = || Layer {
            norms: [Some("a".into()), Some("b".into())],
            site: Site::Plain,
            mixer: Mixer::Attend {
                slot: 0,
                scoring: Scoring::Latent(Box::new(attend::latent::Names {
                    query_low: "ql".into(),
                    query_norm: "qn".into(),
                    query: "q".into(),
                    latent: "l".into(),
                    latent_norm: "ln".into(),
                    gate: "g".into(),
                    out: "o".into(),
                })),
            },
            forward: Forward::Dense(["fg".into(), "fu".into(), "fd".into()]),
        };
        let single_spec = StepPlanSpec::from_parts(
            "t",
            [1, 1, 1, 1],
            [8, 1, 576],
            false,
            (64, [0; 4], 1e4, 1.0, 64),
        )
        .with_single_plane_kv();
        let bad_cases = [
            (
                vec![],
                single_spec.clone(),
                false,
                StepExtensions {
                    streams: 4,
                    ..StepExtensions::default()
                },
            ),
            (
                vec![make_mixed()],
                single_spec.clone(),
                false,
                StepExtensions::default(),
            ),
            (
                vec![make_mixed()],
                single_spec.clone(),
                false,
                StepExtensions {
                    streams: 4,
                    mixed_site: Some(MixedSiteConfig {
                        eps: 1e-6,
                        magnitude: 1.0,
                    }),
                    ..StepExtensions::default()
                },
            ),
            (
                vec![make_mixed()],
                single_spec.clone(),
                false,
                StepExtensions {
                    streams: 4,
                    mixed_site: Some(MixedSiteConfig {
                        eps: 1e-6,
                        magnitude: 1.0,
                    }),
                    channel_delta: Some(ChannelDeltaScratchSpec {
                        time_step_rank: 64,
                        heads: 4,
                        width: 1024,
                    }),
                    ..StepExtensions::default()
                },
            ),
            (
                vec![make_latent()],
                single_spec.clone(),
                false,
                StepExtensions::default(),
            ),
            (
                vec![],
                single_spec.clone(),
                false,
                StepExtensions {
                    streams: 3,
                    ..StepExtensions::default()
                },
            ),
        ];
        for (layers, spec, q8, ext) in bad_cases {
            assert!(
                matches!(
                    validate_step_extensions_for_layers("t", &layers, delta_dims, &spec, q8, &ext),
                    Err(EngError::BadRequest(_))
                ),
                "expected BadRequest for mismatched extensions/layers"
            );
        }
        let static_hyper_ext = StepExtensions {
            streams: 3,
            static_hyper: Some(crate::family::step::site::StaticHyperSpec {
                branches: 3,
                head_read: "hc_head_read.weight".into(),
            }),
            ..StepExtensions::default()
        };
        assert!(
            validate_step_extensions_for_layers(
                "t",
                &[],
                delta_dims,
                &single_spec,
                false,
                &static_hyper_ext,
            )
            .is_ok(),
            "streams > 1 with static_hyper must pass validate_step_extensions_for_layers"
        );
        let non_latent = StepPlanSpec::from_parts(
            "t",
            [0, 0, 0, 1],
            [8, 1, 576],
            false,
            (64, [0; 4], 1e4, 1.0, 64),
        );
        assert!(!crate::family::step::cow_kv::step_can_batch_window_caps(
            &non_latent,
            &[make_latent()],
            [8, 1, 576, 0, 0],
            [false, true, false, false, true, false],
            crate::family::kv_format::KvTransformMeta::NONE,
            None,
            None,
        ));
    }
}
