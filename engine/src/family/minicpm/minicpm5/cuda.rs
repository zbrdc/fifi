//! MiniCPM5-15B-A2.5B CUDA serving and `LoopStep` precision policy over the shared
//! [`CardDevice`] and [`PooledSessions`] host (`family::step::card_device`).
//!
//! Extracted from `family::step::card_device` so shared step infrastructure carries zero
//! MiniCPM5-specific constants, qualification ceilings, or startup policy.

use std::{
    path::{Path, PathBuf},
    rc::Rc,
    sync::Arc,
    time::Instant,
};

use super::{ARCHITECTURE as MINICPM5_ARCH, MiniCPM5Spec, open_minicpm5_15b_a2b5};
use crate::EngError;
#[cfg(test)]
use crate::family::step::{card_device::CardStep, stepper::DeviceStepper};
use crate::family::{
    engine_announce::{bounded_context, spawn_planned_engine},
    hardware_capability::record_refusal,
    kv_format::{
        KvCandidateCapability, KvCapabilityTriad, KvFallbackReason, KvFormat, KvPlanePair,
        KvPrecisionPolicy, KvPrecisionPreset, KvPrecisionResolution, KvQualificationScope,
        KvTransformMeta,
    },
    project::cuda::served_admission,
    step::attend,
    step::card_device::{CardDevice, embed_table_keep_free},
    step::delta,
    step::dormant_exec::StepPlanSpec,
    step::expert_store::CompactedExpertStore,
    step::loop_shape::LoopShape,
    step::loop_step::step::{
        LoopStep, MAX_SPLITS, Routing, StepSpec, step_pooled_sessions_from_env,
    },
    step::pooled_host::pooled_reuse_gguf_disk,
    step::prefill_geometry::PrefillGeometry,
    step::recipe::{dense_tensors, gate_fuses},
    yarn_policy::YarnPolicy,
};
use crate::kernels::cuda::CudaContext;
use crate::sched::worker::{Engine, ReadyNote};
use crate::weights::{GgufLimits, GgufWeights};

const MINICPM5_FAMILY: &str = "minicpm5";
/// Measured discrete RTX 3090 (`sm_86`) `Int8G32` context ceiling: `128K` + `512` headroom =
/// `131,584` tokens. At this ceiling all three needle depths passed parity. `256K` recovered 2/3,
/// while `F16` recovered 3/3. `Int8G32` at that context therefore requires
/// explicit opt-in via `FIFI_STEP_KV_FORMAT=q8` and `FIFI_STEP_KV_EXPERIMENTAL=1`.
const MINICPM5_Q8_QUALIFIED_MAX_CONTEXT: usize = 131_584;

fn minicpm5_q8_policy_with(
    spec: MiniCPM5Spec,
    cc: Option<(u32, u32)>,
    integrated: bool,
    context_tokens: usize,
    explicit_override: Option<bool>,
    experimental: bool,
) -> Result<(bool, KvPrecisionResolution), EngError> {
    let heads_q = spec.heads as usize;
    let heads_kv = spec.kv_heads as usize;
    let head_dim = spec.head_dim as usize;
    let routed_experts = spec.leading_dense < spec.layers && spec.experts > 0;
    let structural_match = MINICPM5_FAMILY == "minicpm5"
        && MINICPM5_ARCH == "minicpm5_moe"
        && heads_q == 32
        && heads_kv == 2
        && head_dim == 128
        && routed_experts;
    let runnable = crate::family::step::q8_kv_geometry_ok(heads_q, heads_kv, head_dim);
    let discrete_sm86 = !integrated && cc == Some((8, 6));
    let context_ok = context_tokens <= MINICPM5_Q8_QUALIFIED_MAX_CONTEXT;

    let (q8_scope, q8_reason) = if !runnable || !structural_match {
        (
            if runnable {
                KvQualificationScope::Experimental
            } else {
                KvQualificationScope::Unsupported
            },
            if runnable {
                KvFallbackReason::MissingQualification
            } else {
                KvFallbackReason::UnsupportedGeometry
            },
        )
    } else if discrete_sm86 && context_ok {
        (
            KvQualificationScope::QualifiedAutomatic,
            KvFallbackReason::None,
        )
    } else {
        (
            KvQualificationScope::Experimental,
            KvFallbackReason::MissingQualification,
        )
    };

    let f16_pair = KvPlanePair::uniform(KvFormat::F16, KvTransformMeta::NONE);
    let q8_pair = KvPlanePair::uniform(KvFormat::INT8_G32, KvTransformMeta::NONE);
    let f16_bytes = attend::kv_pair_bytes_per_cell(spec.layers, heads_kv, head_dim, f16_pair)?;
    let q8_bytes = attend::kv_pair_bytes_per_cell(spec.layers, heads_kv, head_dim, q8_pair)?;
    let candidates = [
        KvCandidateCapability {
            pair: f16_pair,
            caps: KvCapabilityTriad {
                can_store: true,
                can_convert_and_consume: true,
                has_native_arithmetic: true,
            },
            qualification: KvQualificationScope::Reference,
            bytes_per_position: f16_bytes,
            perf_rank: 1,
            quality_rank: 0,
            unavailable_reason: KvFallbackReason::None,
        },
        KvCandidateCapability {
            pair: q8_pair,
            caps: KvCapabilityTriad {
                can_store: true,
                can_convert_and_consume: runnable,
                has_native_arithmetic: false,
            },
            qualification: q8_scope,
            bytes_per_position: q8_bytes,
            perf_rank: 0,
            quality_rank: 1,
            unavailable_reason: q8_reason,
        },
    ];
    let policy = match explicit_override {
        Some(true) => KvPrecisionPolicy::explicit_pinned(q8_pair),
        Some(false) => KvPrecisionPolicy::explicit_pinned(f16_pair),
        None => KvPrecisionPolicy::from_preset(KvPrecisionPreset::Balanced),
    };
    let resolution = policy.resolve(&candidates, context_tokens as u64, None, experimental)?;
    // The flag reports the resolved pair, which an explicit override can pin; it is not a claim
    // that the automatic default selected q8.
    let q8_default_on = resolution.effective == q8_pair;
    if !q8_default_on && explicit_override.is_none() {
        let refusal = if !runnable {
            format!(
                "{MINICPM5_ARCH}: geometry ({heads_q}/{heads_kv}/{head_dim}) is not supported by Int8G32 step kernels"
            )
        } else if !structural_match {
            format!(
                "{MINICPM5_ARCH}: no Int8G32 KV receipt covers ({heads_q}/{heads_kv}/{head_dim}, routed_experts={routed_experts})"
            )
        } else if !discrete_sm86 {
            let cc_label = cc.map_or_else(
                || "unknown".to_owned(),
                |(maj, min)| format!("sm_{maj}{min}"),
            );
            format!(
                "{MINICPM5_ARCH}: Int8G32 auto-enablement requires measured discrete sm_86 hardware (got {cc_label}, integrated={integrated}); set FIFI_STEP_KV_FORMAT=q8 and FIFI_STEP_KV_EXPERIMENTAL=1 to opt in"
            )
        } else {
            format!(
                "{MINICPM5_ARCH}: context {context_tokens} exceeds measured sm_86 Int8G32 qualification ceiling {MINICPM5_Q8_QUALIFIED_MAX_CONTEXT}; using F16 Reference (set FIFI_STEP_KV_FORMAT=q8 and FIFI_STEP_KV_EXPERIMENTAL=1 to opt in)"
            )
        };
        record_refusal("kv.int8_g32", &refusal);
    }
    Ok((q8_default_on, resolution))
}

/// Resolves the explicit `FIFI_STEP_KV_FORMAT` override to the policy boolean. MiniCPM5 step KV
/// serves only uniform f16 (Reference) and int8_g32. Any other packed pair is refused rather
/// than silently folded to F16 (U-03, matches the Qwen LoopStep precision policy). `None` (unset)
/// leaves the qualified default.
fn minicpm5_step_kv_override(pair: Option<KvPlanePair>) -> Result<Option<bool>, EngError> {
    let Some(pair) = pair else {
        return Ok(None);
    };
    if pair.k == crate::family::step::layout::KV_INT8_G32
        && pair.v == crate::family::step::layout::KV_INT8_G32
    {
        return Ok(Some(true));
    }
    if pair.k == KvFormat::F16 && pair.v == KvFormat::F16 {
        return Ok(Some(false));
    }
    Err(EngError::BadRequest(format!(
        "FIFI_STEP_KV_FORMAT={} is not supported by the {MINICPM5_ARCH} LoopStep precision policy (supported: f16, q8)",
        pair.canonical_label()
    )))
}

fn minicpm5_q8_policy(
    ctx: &CudaContext,
    spec: MiniCPM5Spec,
    context_tokens: usize,
) -> Result<(bool, KvPrecisionResolution), EngError> {
    let cc = ctx
        .device_attributes_cached()
        .ok()
        .map(|a| a.compute_capability);
    let integrated = crate::kernels::cuda::device_is_integrated_on(ctx.device()).unwrap_or(true);
    // One typed reader. An unrecognized non-empty word is refused here instead of
    // being treated as an unset override; the policy only needs the resolved boolean.
    let raw = crate::env_switch::read_env_opt(
        "FIFI_STEP_KV_FORMAT",
        std::env::var("FIFI_STEP_KV_FORMAT"),
    )
    .map_err(EngError::BadRequest)?;
    let explicit_override = minicpm5_step_kv_override(
        crate::family::step::parse_step_kv_plane_pair(raw.as_deref())?,
    )?;
    minicpm5_q8_policy_with(
        spec,
        cc,
        integrated,
        context_tokens,
        explicit_override,
        crate::family::step::step_kv_experimental_opt_in(),
    )
}

fn minicpm5_q8_default_on(
    ctx: &CudaContext,
    spec: MiniCPM5Spec,
    context_tokens: usize,
) -> Result<bool, EngError> {
    let (q8_default_on, _resolution) = minicpm5_q8_policy(ctx, spec, context_tokens)?;
    Ok(q8_default_on)
}

pub(super) fn minicpm5_step_spec(
    spec: MiniCPM5Spec,
    q8_kv: bool,
    q8_default_on: bool,
) -> Result<StepSpec, EngError> {
    let h = spec.hidden as usize;
    let hq = spec.heads as usize;
    let hkv = spec.kv_heads as usize;
    let hd = spec.head_dim as usize;
    let shape = LoopShape {
        hidden: h,
        feed_forward: spec.moe_inter as usize,
        heads_q: hq,
        heads_kv: hkv,
        head_dim: hd,
        delta_key_heads: 0,
        delta_key_dim: 0,
        delta_value_heads: 0,
        delta_value_dim: 0,
        conv_kernel: 1,
        vocab: spec.vocab as usize,
        context: spec.context as usize,
        eps: spec.rms_eps,
    };
    let layers = crate::family::minicpm::minicpm5::recipe::layers(spec);
    let row_splits = if q8_kv {
        crate::kernels::cuda::resident::attn_decode::AttnSplit::Q8.max_splits
    } else {
        MAX_SPLITS
    };
    let attn_dims = attend::Dims {
        heads: hq,
        kv_heads: hkv,
        head_dim: hd,
        scale: 1.0 / (hd as f32).sqrt(),
        eps: spec.rms_eps,
        rot_dims: hd,
        freq_base: spec.rope_theta,
        row_splits,
    };
    let delta_dims = delta::Dims {
        key_heads: 0,
        key_dim: 0,
        value_heads: 0,
        value_dim: 0,
        conv_kernel: 1,
        conv_dim: 0,
    };
    let rope_policy = YarnPolicy::unscaled(
        MINICPM5_FAMILY,
        hd,
        f64::from(spec.rope_theta),
        spec.context as usize,
    )?;
    let plan_spec = StepPlanSpec::from_parts(
        MINICPM5_FAMILY,
        [0, 0, 0, spec.layers],
        [hq, hkv, hd],
        q8_default_on,
        (
            hd,
            [0, 0, 0, 0],
            spec.rope_theta,
            1.0,
            spec.context as usize,
        ),
    )
    .with_layers_of(&layers)?;
    Ok(StepSpec {
        family: MINICPM5_FAMILY,
        shape,
        routing: Routing::PLAIN,
        layers,
        experts: (spec.leading_dense < spec.layers)
            .then_some((spec.experts as usize, spec.experts_used as usize)),
        gated_shared: false,
        dense_ff: spec.dense_inter as usize,
        shared_ff: spec.shared_inter() as usize,
        has_gate: true,
        delta_dims,
        attn_dims,
        attn_slot_dims: Vec::new(),
        attn_slot_window: Vec::new(),
        inv_freq: rope_policy.inv_freqs_f32(),
        softcap: None,
        embed_norm_eps: None,
        mamba_dims: None,
        ungated_moe_rule: None,
        extensions: Default::default(),
        plan_spec,
    })
}

fn minicpm5_kv_plan(
    ctx: &CudaContext,
    spec: MiniCPM5Spec,
    context_tokens: usize,
) -> Result<(u64, StepPlanSpec), EngError> {
    let q8_default_on = minicpm5_q8_default_on(ctx, spec, context_tokens)?;
    let plan = minicpm5_step_spec(spec, false, q8_default_on)?.plan_spec;
    let pair = plan.resolved_kv_pair()?;
    let bytes =
        attend::kv_pair_bytes_per_cell(plan.attend_slots, plan.heads_kv, plan.head_dim, pair)?;
    Ok((bytes, plan))
}

/// The MiniCPM5 plan spec with the KV precision resolution attached, and the q8 default its step
/// spec builder takes. The step planner and the startup measurement both read the plan from here,
/// so a `FIFI_STEP_KV_FORMAT` override cannot make their probe footprints differ.
fn minicpm5_resolved_plan(
    ctx: &CudaContext,
    spec: MiniCPM5Spec,
    context_tokens: usize,
) -> Result<(bool, StepPlanSpec), EngError> {
    let (q8_default_on, resolution) = minicpm5_q8_policy(ctx, spec, context_tokens)?;
    let init = minicpm5_step_spec(spec, false, q8_default_on)?;
    Ok((
        q8_default_on,
        init.plan_spec.with_precision_resolution(&resolution),
    ))
}

#[cfg(test)]
pub(crate) fn minicpm5_kv_bytes_per_cell_for(
    ctx: &CudaContext,
    spec: MiniCPM5Spec,
    context_tokens: usize,
) -> Result<u64, EngError> {
    Ok(minicpm5_kv_plan(ctx, spec, context_tokens)?.0)
}

#[allow(clippy::too_many_arguments)]
fn open_minicpm5_planned_with_experts<'a>(
    ctx: Rc<CudaContext>,
    weights: impl Into<crate::family::step::loop_step::step::WeightsBacking<'a>>,
    spec: MiniCPM5Spec,
    trained: usize,
    requested: Option<usize>,
    keep_free: u64,
    sessions: usize,
    exact_sessions: bool,
    expert_store: &mut Option<CompactedExpertStore>,
    prefill_rows: usize,
) -> Result<LoopStep<'a>, EngError> {
    // TODO(minicpm-resolved-pair-attach): the indexer rule for a resolved pair is Qwen-scoped.
    // MiniCPM5 plans carry no indexer, so the rule has no effect here.
    let (q8_default_on, plan_spec) =
        minicpm5_resolved_plan(&ctx, spec, requested.unwrap_or(trained))?;
    LoopStep::open_spec_planned(
        ctx,
        weights,
        plan_spec,
        trained,
        requested,
        keep_free,
        sessions,
        exact_sessions,
        expert_store,
        prefill_rows,
        |q8| minicpm5_step_spec(spec, q8, q8_default_on),
    )
}

#[cfg(test)]
use crate::family::project::cuda::CudaWeights;

#[cfg(test)]
pub(crate) fn open_minicpm5_model<'a>(
    ctx: Rc<CudaContext>,
    weights: &'a CudaWeights,
    spec: MiniCPM5Spec,
    cache_rows: usize,
    q8_kv: bool,
    prefill_rows: usize,
) -> Result<LoopStep<'a>, EngError> {
    let desc = minicpm5_step_spec(spec, q8_kv, q8_kv)?;
    let mut none_store = None;
    LoopStep::open_spec_with(
        ctx,
        weights,
        desc,
        cache_rows,
        q8_kv,
        None,
        &mut none_store,
        false,
        cache_rows,
        prefill_rows,
        Some(crate::family::kv_format::KvTransformMeta::NONE),
        (1, 0),
    )
}

/// Opens a shared [`LoopStep`]-backed [`CardStep`] for a loaded MiniCPM5 GGUF checkpoint
/// in unit/parity device tests.
#[cfg(test)]
pub(crate) fn open_minicpm5_device_step(
    ctx: Rc<CudaContext>,
    path: &Path,
    file: &GgufWeights,
    spec: MiniCPM5Spec,
    cells: usize,
) -> Result<CardStep, EngError> {
    let model_layers = crate::family::minicpm::minicpm5::recipe::layers(spec);
    let mut names: Vec<String> = model_layers
        .iter()
        .flat_map(crate::family::step::recipe::Layer::tensors)
        .collect();
    names.extend(["output_norm.weight".to_owned(), "output.weight".to_owned()]);
    let dense = dense_tensors(&model_layers, Some("output.weight"));
    let fuses = gate_fuses(&model_layers, spec.head_dim as usize);
    let kv_per_cell = minicpm5_kv_bytes_per_cell_for(&ctx, spec, cells)?;
    let (loaded, _plan) = crate::family::step::expert_store::load_planned_native_dense(
        MINICPM5_FAMILY,
        &ctx,
        file,
        &model_layers,
        &names,
        &dense,
        &fuses,
        kv_per_cell.saturating_mul(u64::try_from(cells).unwrap_or(1)),
        &["FIFI_HOST_EXPERT_BYTES"],
    )?;
    let loaded = Rc::new(loaded);
    let piece = PrefillGeometry::default().piece_rows;
    let step = open_minicpm5_planned_with_experts(
        ctx,
        loaded,
        spec,
        cells,
        Some(cells),
        crate::family::mem::DEVICE.runtime_overhead_floor,
        1,
        true,
        &mut None,
        piece,
    )?;
    let gguf = Arc::new(GgufWeights::open_any_type(
        path,
        GgufLimits {
            max_header_bytes: 100_000_000,
            max_tensor_bytes: 1 << 30,
        },
        None,
    )?);
    DeviceStepper::over(CardDevice::new_for_shape(
        step,
        &gguf,
        spec.vocab as usize,
        spec.hidden as usize,
        0,
    )?)
}

fn load_minicpm5_step(
    path: &Path,
    spec: MiniCPM5Spec,
    requested: Option<usize>,
    piece: usize,
    sessions_target: usize,
    evict_cfg: crate::family::mem::moe_evict::MoeEvictConfig,
) -> Result<(Rc<CudaContext>, Arc<GgufWeights>, LoopStep<'static>), EngError> {
    let ctx = Rc::new(CudaContext::with_admission(&served_admission())?);
    let limits = GgufLimits {
        max_header_bytes: 100_000_000,
        max_tensor_bytes: 1 << 30,
    };
    let gguf = Arc::new(GgufWeights::open_any_type(path, limits, None)?);
    let model_layers = crate::family::minicpm::minicpm5::recipe::layers(spec);
    let mut all_names: Vec<String> = model_layers
        .iter()
        .flat_map(crate::family::step::recipe::Layer::tensors)
        .collect();
    all_names.extend(["output_norm.weight".to_owned(), "output.weight".to_owned()]);
    let (keep_free, _) = embed_table_keep_free(&gguf, true);
    let full_target_kv = requested.unwrap_or(spec.context as usize);
    let target_kv = requested.unwrap_or_else(|| full_target_kv.min(32_768));
    let (kv_per_cell, plan_spec) = minicpm5_kv_plan(&ctx, spec, full_target_kv)?;
    let reserve_bytes = crate::family::step::dormant_exec::dormant_startup_gpu_reserve_bytes(
        &plan_spec,
        keep_free,
        kv_per_cell,
        full_target_kv,
        target_kv,
        sessions_target,
        false,
        piece,
    )?;
    let (loaded, mut expert_store) = if spec.leading_dense < spec.layers && evict_cfg.enabled {
        let moe_dims = crate::family::step::moe::Dims {
            hidden: spec.hidden as usize,
            inner: spec.moe_inter as usize,
            experts: spec.experts as usize,
            used: spec.experts_used as usize,
            gated_shared: false,
        };
        let (loaded, store) =
            crate::family::step::expert_store::open_evict_store_without_routed_budgeted_swiglu(
                &ctx,
                &gguf,
                Some(path),
                &model_layers,
                spec.head_dim as usize,
                moe_dims,
                piece,
                kv_per_cell,
                evict_cfg,
                reserve_bytes,
                |weights: &crate::family::project::cuda::CudaWeights| {
                    // The step planner measures free VRAM while its planning probe is alive, so
                    // the store must leave that probe's device footprint free beside the step
                    // floor. Measure it with the planner's own probe builder.
                    let trained = spec.context as usize;
                    let max_ceiling = requested.map_or(trained, |req| req.min(trained));
                    let (q8_default_on, resolved) =
                        minicpm5_resolved_plan(&ctx, spec, full_target_kv)?;
                    let q8 = resolved.q8_kv()?;
                    LoopStep::planning_probe_device_footprint(&ctx, || {
                        let (probe, _) = LoopStep::open_planning_probe(
                            Rc::clone(&ctx),
                            crate::family::project::cuda::WeightsBacking::Borrowed(weights),
                            &|q8| minicpm5_step_spec(spec, q8, q8_default_on),
                            q8,
                            true,
                            max_ceiling,
                            piece,
                        )?;
                        Ok(probe)
                    })
                },
            )?;
        (loaded, Some(store))
    } else {
        let dense = dense_tensors(&model_layers, Some("output.weight"));
        let fuses = gate_fuses(&model_layers, spec.head_dim as usize);
        let (loaded, _plan) = crate::family::step::expert_store::load_planned_native_dense(
            MINICPM5_FAMILY,
            &ctx,
            &gguf,
            &model_layers,
            &all_names,
            &dense,
            &fuses,
            reserve_bytes,
            &["FIFI_HOST_EXPERT_BYTES"],
        )?;
        (loaded, None)
    };
    let loaded = Rc::new(loaded);
    let mut step = open_minicpm5_planned_with_experts(
        Rc::clone(&ctx),
        loaded,
        spec,
        spec.context as usize,
        requested,
        keep_free,
        sessions_target,
        sessions_target == 1,
        &mut expert_store,
        piece,
    )?;
    step.configure_dormant_identity(gguf.header(), true)?;
    Ok((ctx, gguf, step))
}

fn minicpm5_fallback_list(step: &LoopStep<'_>) -> Vec<String> {
    step.fallback_reasons()
        .into_iter()
        .map(|(op, reason, sw)| format!("{op}={reason}({sw})"))
        .collect()
}

/// Starts a MiniCPM5 GGUF engine on CUDA through the shared [`LoopStep`], [`CardDevice`],
/// [`PooledSessions`] (`PooledStepHost` + Honeycomb prefix reuse + `SessionParkStore` + NVMe
/// `HostStoreDisk` + `ProgressiveKv` + `TierPlan`/`ResourceLedger`),
/// or `serial_reuse_gguf_disk` for `FIFI_STEP_POOLED_SESSIONS=0`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn start_minicpm5(
    path: PathBuf,
    ready_note: ReadyNote,
    eos: Vec<u32>,
    vocab: usize,
    text_identity: crate::tokenizer::TokenizerIdentity,
    kv_cache: Option<crate::family::kv_disk::KvCacheSettings>,
    context_limit: Option<u32>,
    prefix_reuse: bool,
) -> Result<(Engine, u32), EngError> {
    let chunk_raw = std::env::var_os("Q36_CUDA_CHUNK_ROWS");
    let piece_rows = crate::family::step::prefill_geometry::rows_flag(
        "Q36_CUDA_CHUNK_ROWS",
        chunk_raw.as_deref(),
    )? as usize;
    let geometry = PrefillGeometry {
        piece_rows,
        flag: "Q36_CUDA_CHUNK_ROWS",
    };
    let preview = open_minicpm5_15b_a2b5(&path, None)?;
    let spec = preview.spec();
    drop(preview);
    let trained = u32::try_from(spec.context).unwrap_or(u32::MAX);
    bounded_context("card", context_limit, trained)?;
    geometry.check_capacity(spec.hidden as usize)?;
    let evict_cfg = crate::family::mem::moe_evict::MoeEvictConfig::from_env()?;
    let requested = context_limit.map(|v| v as usize);
    let piece = geometry.piece_rows;
    let pooled_sessions = step_pooled_sessions_from_env();
    let pos_enc = crate::family::step::layout::PositionEncoding::rotary(
        spec.head_dim as usize,
        spec.rope_theta,
        1.0,
        spec.context as usize,
        [0, 0, 0],
        None,
    );
    let gqa_group = spec.heads / spec.kv_heads.max(1);
    let head_dim = spec.head_dim;

    if pooled_sessions {
        return spawn_planned_engine(piece, ready_note, "the card", move |_, announce| {
            let began = Instant::now();
            let (_ctx, gguf, step) = load_minicpm5_step(
                &path,
                spec,
                requested,
                piece,
                crate::family::seq_plan::GLOBAL_SESSION_TARGET,
                evict_cfg,
            )?;
            let rows = step.cache_rows();
            let (kv_fmt, kv_tx) = (step.kv_format_label(), step.kv_transform_label());
            let numeric_path = step.numeric_path();
            let fallbacks = minicpm5_fallback_list(&step);
            let funded = step
                .funded_sessions()
                .unwrap_or(crate::family::seq_plan::GLOBAL_SESSION_TARGET);
            let session_reserve = step.pooled_session_reserve(funded)?;
            let card = CardDevice::new_for_shape(
                step,
                &gguf,
                vocab,
                spec.hidden as usize,
                session_reserve,
            )?;
            let (pooled, session) = pooled_reuse_gguf_disk(
                card,
                eos,
                vocab,
                piece,
                funded,
                true,
                MINICPM5_FAMILY,
                "step.minicpm5",
                kv_cache.as_ref(),
                prefix_reuse,
                &path,
                gguf.header(),
                &text_identity,
                &pos_enc,
                numeric_path,
            )?;
            let admitted_seqs = crate::family::executor::ExecutorOps::max_seqs(&pooled);
            let advertised = pooled.advertised_cells().max(rows);
            announce(u32::try_from(advertised).unwrap_or(u32::MAX));
            eprintln!(
                "{MINICPM5_ARCH} cuda: ready in {:.1} s; kv={kv_fmt} tx={kv_tx} gqa_group={gqa_group} head_dim={head_dim} piece_rows={piece} (up to {admitted_seqs} sessions, prefix_reuse={prefix_reuse}) fallbacks=[{}] serves {rows} positions",
                began.elapsed().as_secs_f64(),
                fallbacks.join(", "),
            );
            Ok((pooled, session))
        });
    }

    spawn_planned_engine(piece, ready_note, "the card", move |_, announce| {
        let began = Instant::now();
        let (_ctx, gguf, step) = load_minicpm5_step(&path, spec, requested, piece, 1, evict_cfg)?;
        let rows = step.cache_rows();
        let (kv_fmt, kv_tx) = (step.kv_format_label(), step.kv_transform_label());
        let numeric_path = step.numeric_path();
        let fallbacks = minicpm5_fallback_list(&step);
        let card = CardDevice::new_for_shape(step, &gguf, vocab, spec.hidden as usize, 0)?;
        announce(u32::try_from(rows).unwrap_or(u32::MAX));
        let (plain, session) = crate::family::step::stepper::serial_reuse_gguf_disk(
            card,
            eos,
            vocab,
            rows,
            piece,
            MINICPM5_FAMILY,
            "step.minicpm5",
            kv_cache.as_ref(),
            prefix_reuse,
            &path,
            gguf.header(),
            &text_identity,
            &pos_enc,
            numeric_path,
        )?;
        eprintln!(
            "{MINICPM5_ARCH} cuda: ready in {:.1} s; kv={kv_fmt} tx={kv_tx} gqa_group={gqa_group} head_dim={head_dim} piece_rows={piece} (serial, prefix_reuse={prefix_reuse}) fallbacks=[{}] serves {rows} positions",
            began.elapsed().as_secs_f64(),
            fallbacks.join(", "),
        );
        Ok((plain, session))
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn minicpm5_two_query_shards_reassemble_the_gated_projection() {
        use crate::family::mem::tp_placement::AttentionGeometry;
        use crate::family::minicpm::minicpm5::{MINICPM5_15B_A2B5, recipe};
        use crate::kernels::cuda::plan::{assemble_slice, native_device_bytes, plan_slice};
        use crate::weights::query_gate::merge_per_head;

        let spec = MINICPM5_15B_A2B5;
        let inventory = spec.inventory();
        let tensor = |name: &str| inventory.iter().find(|t| t.name == name).unwrap();
        let dim = spec.head_dim as usize;
        let fuse = &gate_fuses(&recipe::layers(spec), dim)[0];
        let query = tensor(&fuse.query);
        let gate = tensor(&fuse.gate);
        let bytes = native_device_bytes(&query.name, query.ty, &query.dims).unwrap();
        let row_bytes = (bytes / spec.q_width()) as usize;
        let q: Vec<_> = (0..bytes).map(|i| (i % 251) as u8).collect();
        let g: Vec<_> = q.iter().map(|b| !b).collect();
        let whole = merge_per_head(&q, &g, row_bytes, fuse.head_dim).unwrap();
        let geometry =
            AttentionGeometry::new(spec.heads as usize, spec.kv_heads as usize, dim).unwrap();
        let mut rebuilt = Vec::new();
        for run in [0..16, 16..32] {
            let (cols, kv) = geometry.projection_ranges(run).unwrap();
            let rows = cols.start as u64..cols.end as u64;
            let cut = |t: &crate::family::gguf_inventory::Expected, source: &[u8]| {
                let slice =
                    plan_slice(&t.name, t.ty, &t.dims, 0..spec.hidden, rows.clone()).unwrap();
                assemble_slice(source, &slice).unwrap()
            };
            let local_q = cut(query, &q);
            let local_gate = cut(gate, &g);
            rebuilt
                .extend(merge_per_head(&local_q, &local_gate, row_bytes, fuse.head_dim).unwrap());

            // The same cut must be legal for O columns and both published K/V formats.
            let o = tensor("blk.0.attn_output.weight");
            plan_slice(&o.name, o.ty, &o.dims, rows, 0..spec.hidden).unwrap();
            for name in ["blk.0.attn_k.weight", "blk.0.attn_v.weight"] {
                let t = tensor(name);
                let rows = kv.start as u64..kv.end as u64;
                let slice = plan_slice(name, t.ty, &t.dims, 0..spec.hidden, rows).unwrap();
                assert_eq!(slice.dims, [spec.hidden, spec.head_dim]);
            }
        }
        assert!(rebuilt == whole);
    }

    #[test]
    fn kv_precision_policy_bounds_auto_q8_and_pins_explicit_overrides() {
        let spec = crate::family::minicpm::minicpm5::MINICPM5_15B_A2B5;
        let (ok, res) = minicpm5_q8_policy_with(spec, Some((8, 6)), false, 131_584, None, false)
            .expect("sm_86 128K");
        assert!(ok);
        assert_eq!(res.effective.k, KvFormat::INT8_G32);
        assert_eq!(res.qualification, KvQualificationScope::QualifiedAutomatic);

        let (over_ctx, res_256k) =
            minicpm5_q8_policy_with(spec, Some((8, 6)), false, 262_400, None, false)
                .expect("sm_86 256K falls back to f16");
        assert!(!over_ctx);
        assert_eq!(res_256k.effective.k, KvFormat::F16);
        assert_eq!(res_256k.qualification, KvQualificationScope::Reference);

        let (other_sm, res_sm89) =
            minicpm5_q8_policy_with(spec, Some((8, 9)), false, 8_192, None, false)
                .expect("non-sm86 falls back to f16");
        assert!(!other_sm);
        assert_eq!(res_sm89.effective.k, KvFormat::F16);

        let opt_in = |experimental| {
            minicpm5_q8_policy_with(spec, Some((8, 9)), false, 262_144, Some(true), experimental)
        };
        assert!(opt_in(false).is_err());
        let (enabled, pinned) = opt_in(true).expect("4050 explicit experimental q8");
        assert!(enabled);
        assert_eq!(pinned.effective, KvPlanePair::INT8_G32);
        assert_eq!(pinned.qualification, KvQualificationScope::Experimental);
        let (enabled, rollback) =
            minicpm5_q8_policy_with(spec, Some((8, 6)), false, 8192, Some(false), false)
                .expect("explicit reference on qualified hardware");
        assert!(!enabled);
        assert_eq!(rollback.effective.k, KvFormat::F16);

        // Inside the measured scope the pair is qualified, so an explicit q8 needs no opt-in.
        let (enabled, qualified) =
            minicpm5_q8_policy_with(spec, Some((8, 6)), false, 131_584, Some(true), false)
                .expect("explicit q8 inside the measured scope");
        assert!(enabled);
        assert_eq!(qualified.effective, KvPlanePair::INT8_G32);

        // Above the measured ceiling the same hardware still needs the experimental opt-in.
        let over_ceiling = |experimental| {
            minicpm5_q8_policy_with(spec, Some((8, 6)), false, 262_144, Some(true), experimental)
        };
        assert!(over_ceiling(false).is_err());
        assert!(over_ceiling(true).is_ok());

        // The opt-in alone never moves the automatic default.
        let (opted_in_auto, res_opted_in_auto) =
            minicpm5_q8_policy_with(spec, Some((8, 9)), false, 8_192, None, true)
                .expect("experimental opt-in without an override");
        assert!(!opted_in_auto);
        assert_eq!(res_opted_in_auto.effective.k, KvFormat::F16);

        let (uma, res_uma) = minicpm5_q8_policy_with(spec, Some((8, 6)), true, 8_192, None, false)
            .expect("integrated gpu falls back to f16");
        assert!(!uma);
        assert_eq!(res_uma.effective.k, KvFormat::F16);
    }

    #[test]
    fn minicpm5_refuses_unsupported_packed_kv_but_keeps_f16_and_q8() {
        use crate::family::step::parse_step_kv_plane_pair;
        // f16 and q8 are honored; an unsupported packed format is refused, not
        // silently folded to F16 (U-03). Unset leaves the qualified default.
        let f16 = parse_step_kv_plane_pair(Some("f16")).expect("f16 parses");
        assert_eq!(minicpm5_step_kv_override(f16).unwrap(), Some(false));
        let q8 = parse_step_kv_plane_pair(Some("q8")).expect("q8 parses");
        assert_eq!(minicpm5_step_kv_override(q8).unwrap(), Some(true));
        assert_eq!(minicpm5_step_kv_override(None).unwrap(), None);
        let needle = format!("is not supported by the {MINICPM5_ARCH} LoopStep precision policy");
        let int4 = parse_step_kv_plane_pair(Some("int4_g32")).expect("int4_g32 parses");
        let refused = minicpm5_step_kv_override(int4).expect_err("unsupported packed format");
        assert!(refused.describe().contains(&needle), "{refused:?}");
        // An asymmetric mixed-k/v pair is refused too, not folded (U-03).
        let mixed = parse_step_kv_plane_pair(Some("k8v4_sym")).expect("k8v4_sym parses");
        let refused = minicpm5_step_kv_override(mixed).expect_err("asymmetric packed format");
        assert!(refused.describe().contains(&needle), "{refused:?}");
    }
}
