//! Serves a model of the lineage from the card step: a stepper over [`LoopStep`] for the shared
//! serial decode session. The file's header says which model it is; the layer list, the device
//! load and the step follow from that, so every model of the lineage starts here.
//!
//! The engine thread builds everything CUDA inside the worker's `make`. A request's prompt rows
//! take the prefill in pieces of the admitted geometry's rows ([`PrefillGeometry`]); the pending
//! token and every drawn token take one decode step, and the head's row is read back for the
//! host sampler. The embedding row is gathered on the host: the table is not part of the device
//! load.
//!
//! Lifetime: the worker needs an executor without a lifetime and the step borrows the device
//! load, so the load is `Box::leak`ed once per engine. ONE card engine is built per process: a
//! guard takes the flag before the first leak, and a retry in the same process is refused.

use std::{path::PathBuf, rc::Rc, sync::Arc, time::Instant};

use super::step::{LoopStep, Routing, looped};
use crate::EngError;
pub(crate) use crate::family::step::card_device::CardStep;
use crate::family::{
    engine_announce::{bounded_context, spawn_planned_either, spawn_planned_engine},
    executor::{EitherExecutor, SerialDecode},
    flint::recipe::{ARCH as FLINT_ARCH, FlintGgufSpec},
    mem::moe_evict::{MoeEvictQualificationEnvelope, MoeEvictStructuralProfile},
    muse_glimmer::{ARCH as MUSE_GLIMMER_ARCH, MuseGlimmerGgufSpec},
    project::cuda::{CudaWeights, served_admission},
    qwen::recipe::{Model, ROUTED_EXPERTS, layers, routed_experts, tensors},
    session::{DecodeSession, StoreLimits},
    session_park::SingleEngineGuard,
    step::card_device::{CardDevice, acquire_card_guard, embed_table_keep_free, open_card_disk},
    step::dense_blocks::{DenseWeightRegistry, log_card_load_profile, open_dense_card_weights},
    step::expert_store,
    step::pooled_host::{PooledDeviceStep, finish_pooled_step_host, pooled_reuse_gguf_disk},
    step::prefill_geometry::PrefillGeometry,
    step::recipe::{dense_tensors, gate_fuses},
    step::state_disk::{DiskPlan, TIER_LABEL},
};
use crate::kernels::cuda::CudaContext;
use crate::sched::worker::{Engine, ReadyNote};
use crate::weights::{GgufLimits, GgufWeights};

/// The model of the lineage a file holds and the routing of its two-stream range: the
/// routed-expert model by its architecture name, the looped model otherwise (its own reader
/// refuses a header that is neither).
pub(crate) fn model_of(file: &Arc<GgufWeights>) -> Result<(Model, Routing), EngError> {
    if file.header().meta("general.architecture")
        == Some(&crate::weights::MetaValue::String(
            ROUTED_EXPERTS.to_owned(),
        ))
    {
        return Ok((
            routed_experts(file.header())?,
            Routing {
                pre_scale: 1.0,
                iterations: 1,
                fixed_identity: true,
            },
        ));
    }
    let host = crate::family::qwen::sensenova::weights::LoopWeights::open(Arc::clone(file))?;
    let identity = crate::family::kv_format::policy::checkpoint_identity(file.header())?;
    Ok((
        looped(host.shape(), host.plan(), host.rope(), identity),
        host.plan().routing(),
    ))
}

/// The device load of `model`: every tensor its layers name, in the blocks of the file, with dense
/// plain-float (`F32`/`F16`/`BF16`) projections encoded to `Q8_0` blocks through the shared loader.
#[cfg(test)]
pub(crate) fn load_model(
    ctx: &Rc<CudaContext>,
    file: &GgufWeights,
    model: &Model,
) -> Result<CudaWeights, EngError> {
    crate::family::step::dense_blocks::load_native_cuda_model(ctx, file, model)
}

type CardLoadBundle = (
    Rc<CudaContext>,
    Arc<GgufWeights>,
    Model,
    LoopStep<'static>,
    Option<DenseWeightRegistry>,
);

#[allow(clippy::too_many_arguments)]
/// The device load of the served step. The window-parity device test opens the same step
/// through it, on the evict store or fully resident as the environment resolves.
pub(crate) fn load_card_step(
    file: &std::path::Path,
    limits: GgufLimits,
    effective_trained: u32,
    requested: Option<usize>,
    dflash2: bool,
    sessions: usize,
    exact_sessions: bool,
    guard: &mut SingleEngineGuard,
    geometry: PrefillGeometry,
) -> Result<CardLoadBundle, EngError> {
    let profile_on = std::env::var("FIFI_LOAD_PROFILE").as_deref() == Ok("1");
    let t_start = Instant::now();
    let evict_cfg = crate::family::mem::moe_evict::MoeEvictConfig::from_env()?;
    let t_ctx = Instant::now();
    let ctx = Rc::new(CudaContext::with_admission(&served_admission())?);
    let sampler_binding = crate::family::mem::alloc_sampler::bind_context(&ctx);
    crate::family::mem::alloc_sampler::sample("q36_context");
    let cuda_ctx_ms = t_ctx.elapsed().as_secs_f64() * 1e3;
    let t_open = Instant::now();
    let gguf = Arc::new(GgufWeights::open_any_type(file, limits, None)?);
    let (model, routing) = model_of(&gguf)?;
    geometry.check_capacity(model.shape.hidden)?;
    let gguf_open_ms = t_open.elapsed().as_secs_f64() * 1e3;
    let (keep_base, table) = embed_table_keep_free(&gguf, !dflash2);
    let keep_with_table = keep_base
        .checked_add(if dflash2 { 2 << 30 } else { 0 })
        .ok_or_else(|| {
            EngError::MemoryPlan(format!("{}: startup reserve overflow", model.family))
        })?;
    let t_weights = Instant::now();
    let (loaded, mut expert_store, dense_blocks) = if let Some((experts, used)) = model.experts {
        let (model_layers, _) = layers(&model.visits, model.blocks);
        let all_names = tensors(&model_layers);
        let dense = dense_tensors(&model_layers, Some("output.weight"));
        let target_kv = requested.unwrap_or_else(|| geometry.piece_rows.max(2048));
        let kv_per_cell = LoopStep::kv_bytes_per_cell_for(ctx.as_ref(), &model)?;
        let plan_spec = LoopStep::plan_spec(&model, LoopStep::q8_kv(Some(ctx.as_ref()), &model)?)?;
        let reserve = if let Some(dormant_plan) =
            crate::family::step::dormant_exec::dormant_startup_gpu_reserve_plan(
                &plan_spec,
                target_kv,
                sessions,
                exact_sessions,
                geometry.piece_rows,
            )? {
            keep_with_table
                .checked_add(dormant_plan.gpu_total_bytes)
                .ok_or_else(|| {
                    EngError::MemoryPlan(format!(
                        "{}: bounded dormant startup reserve overflow",
                        model.family
                    ))
                })?
        } else {
            crate::family::step::expert_store::kv_device_reserve(
                model.family,
                keep_with_table,
                kv_per_cell,
                u64::try_from(target_kv).unwrap_or(u64::MAX),
            )?
        };
        let name_refs: Vec<&str> = all_names.iter().map(String::as_str).collect();
        let dense_refs: Vec<&str> = dense.iter().map(String::as_str).collect();
        let total_weight_bytes = crate::family::project::cuda::native_load_bytes_with_dense(
            &gguf,
            &name_refs,
            &dense_refs,
        )?;
        let free_vram = u64::try_from(ctx.memory_info()?.free).unwrap_or(0);
        let fits_boot = total_weight_bytes.saturating_add(reserve) <= free_vram;
        // Resolve adaptive MoE residency through the shared path descriptor (consuming DeviceRef,
        // structural routed layout, staging backend, progressive-KV state, and audited pooled
        // qualification envelope). Explicit FIFI_MOE_EVICT=0 and FIFI_MOE_EVICT_POLICY=static
        // rollbacks always take precedence.
        let routed = expert_store::routed_visit_entries(&model_layers).1.len();
        let path_struct =
            MoeEvictStructuralProfile::qwen_routed_step(routed, experts, used, sessions > 1);
        let evict_cfg = evict_cfg.resolve_for_cuda_path(
            &ctx,
            path_struct,
            MoeEvictQualificationEnvelope::PooledSwigluCompactedQualified,
            fits_boot,
            dflash2,
        )?;
        if evict_cfg.enabled && !dflash2 {
            let moe_dims = crate::family::step::moe::Dims {
                hidden: model.shape.hidden,
                inner: model.shape.feed_forward,
                experts,
                used,
                gated_shared: true,
            };
            let (loaded, store) =
                crate::family::step::expert_store::open_evict_store_without_routed(
                    &ctx,
                    &gguf,
                    Some(file),
                    &model_layers,
                    model.shape.head_dim,
                    moe_dims,
                    geometry.piece_rows,
                    kv_per_cell,
                    evict_cfg,
                )?;
            eprintln!(
                "{} cuda: moe_evict armed (source={}, policy={} [{}], async_stage={}, layers={}, decode_budget={:.0} us/tok, prefill_budget={} MiB/1K, max_pct={}%, max_layers_pct={}%)",
                model.family,
                evict_cfg.resolution_source(),
                evict_cfg.policy.as_str(),
                evict_cfg.policy_resolution_source(),
                evict_cfg.async_cold_staging,
                store.routed_layer_count(),
                evict_cfg.decode_reload_budget_us_per_token,
                evict_cfg.prefill_pcie_budget_bytes_per_k_tokens >> 20,
                evict_cfg.max_evict_pct,
                evict_cfg.max_evicted_layers_pct,
            );
            (loaded, Some(store), None)
        } else {
            let fuses = gate_fuses(&model_layers, model.shape.head_dim);
            let (loaded, _plan) = crate::family::step::expert_store::load_planned_native_dense(
                "qwen cuda",
                &ctx,
                &gguf,
                &model_layers,
                &all_names,
                &dense,
                &fuses,
                reserve,
                &["FIFI_HOST_EXPERT_BYTES"],
            )?;
            (loaded, None, None)
        }
    } else {
        let (loaded, dense_blocks) = open_dense_card_weights(&ctx, &gguf, &model)?;
        (loaded, None, dense_blocks)
    };
    guard.commit();
    let weights_upload_ms = t_weights.elapsed().as_secs_f64() * 1e3;
    crate::family::mem::alloc_sampler::sample("q36_weights");
    let t_step = Instant::now();
    let loaded: &'static CudaWeights = Box::leak(Box::new(loaded));
    let trained = (effective_trained as usize).min(model.shape.context);
    let mut step = match LoopStep::open_planned_with_experts(
        Rc::clone(&ctx),
        loaded,
        &model,
        routing,
        trained,
        requested,
        keep_with_table,
        sessions,
        exact_sessions,
        &mut expert_store,
        geometry.piece_rows,
    ) {
        Ok(step) => step,
        Err(EngError::MemoryPlan(_)) if table > 0 => LoopStep::open_planned_with_experts(
            Rc::clone(&ctx),
            loaded,
            &model,
            routing,
            trained,
            requested,
            crate::family::mem::DEVICE.runtime_overhead_floor,
            sessions,
            exact_sessions,
            &mut expert_store,
            geometry.piece_rows,
        )?,
        Err(error) => return Err(error),
    };
    step.configure_dormant_identity(gguf.header(), true)?;
    crate::family::mem::alloc_sampler::sample("q36_step_resources");
    let step_init_ms = t_step.elapsed().as_secs_f64() * 1e3;
    let total_ms = t_start.elapsed().as_secs_f64() * 1e3;
    log_card_load_profile(
        profile_on,
        [
            cuda_ctx_ms,
            gguf_open_ms,
            weights_upload_ms,
            step_init_ms,
            total_ms,
        ],
        dense_blocks.as_ref(),
    );
    drop(sampler_binding);
    Ok((ctx, gguf, model, step, dense_blocks))
}

/// Starts the card engine of one GGUF file and returns it with the context it serves: the
/// model's `trained` context (or explicit `context_limit`), cut to the positions the device
/// admits once the weights and the step's scratch are on it.
#[allow(clippy::too_many_arguments)]
pub(crate) fn start(
    file: PathBuf,
    limits: GgufLimits,
    ready_note: ReadyNote,
    eos: Vec<u32>,
    sampler_vocab: usize,
    trained: u32,
    context_limit: Option<u32>,
    prefix_reuse: bool,
) -> Result<(Engine, u32), EngError> {
    let (prefix_limits, plain_reuse) = reuse_limits(prefix_reuse);
    start_with_sessions(
        file,
        limits,
        ready_note,
        eos,
        sampler_vocab,
        trained,
        context_limit,
        Some(crate::family::seq_plan::GLOBAL_SESSION_TARGET),
        true,
        prefix_limits,
        plain_reuse,
        None,
        PrefillGeometry::default(),
    )
}

/// The prefix-store admission the resolved `prefix_reuse` decision selects for both session
/// paths: the kept limits when reuse is on, and no store at all when it is off (audit U-05).
fn reuse_limits(prefix_reuse: bool) -> (StoreLimits, Option<StoreLimits>) {
    let kept = crate::family::executor::KEPT_LIMITS;
    if prefix_reuse {
        (kept, Some(kept))
    } else {
        (StoreLimits::NONE, None)
    }
}

/// Whether a card start of `max_seqs` sessions hosts them in [`PooledSessions`]: more than one
/// session, `FIFI_STEP_POOLED_SESSIONS` not off, and no DFlash2 speculation, which runs the
/// single-session executor.
pub(crate) fn pools_sessions(max_seqs: Option<usize>, dflash2: bool) -> bool {
    if !dflash2 && super::step::step_pooled_sessions_from_env() && max_seqs.is_some_and(|n| n > 1) {
        return true;
    }
    false
}

/// Like [`start`], optionally hosting up to `max_seqs` concurrent sessions through
/// [`PooledSessions`] with batched multi-sequence decode windows and a host [`PrefixStore`]
/// bounded by `prefix_limits`, with the disk tier of `disk` behind it. The single-session card
/// executor keeps prompt states under `plain_reuse`, or keeps none when it is `None` (prefix
/// reuse off), and keeps none on disk.
#[allow(clippy::too_many_arguments)]
pub(crate) fn start_with_sessions(
    file: PathBuf,
    limits: GgufLimits,
    ready_note: ReadyNote,
    eos: Vec<u32>,
    sampler_vocab: usize,
    trained: u32,
    context_limit: Option<u32>,
    max_seqs: Option<usize>,
    allow_single: bool,
    prefix_limits: StoreLimits,
    plain_reuse: Option<StoreLimits>,
    disk: Option<DiskPlan>,
    geometry: PrefillGeometry,
) -> Result<(Engine, u32), EngError> {
    let yarn_override = crate::family::yarn_policy::env_scale_override()?;
    crate::family::yarn_policy::validate_routed_yarn_override(
        &file,
        limits.max_header_bytes,
        ROUTED_EXPERTS,
        yarn_override.is_some(),
    )?;
    let effective_trained =
        crate::family::yarn_policy::scaled_context_ceiling(trained, yarn_override);
    bounded_context("card", context_limit, effective_trained)?;
    let dflash2 = crate::family::step::spec_host::Dflash2ServeOptions::from_env()?;
    let mut guard = acquire_card_guard()?;
    let requested = context_limit.map(|limit| limit as usize);
    let pooled_seqs = max_seqs.filter(|_| pools_sessions(max_seqs, dflash2.is_some()));
    let piece = geometry.piece_rows;
    if let Some(seqs) = pooled_seqs {
        return spawn_planned_engine(piece, ready_note, "the card", move |stages, announce| {
            let began = Instant::now();
            crate::family::mem::alloc_sampler::phase("load");
            let (ctx, gguf, model, step, dense_blocks) = load_card_step(
                &file,
                limits,
                effective_trained,
                requested,
                false,
                seqs,
                !allow_single,
                &mut guard,
                geometry,
            )?;
            // Bound again for the rest of the load: the closure ends before serving begins.
            let _sampler_binding = crate::family::mem::alloc_sampler::bind_context(&ctx);
            let rows = step.cache_rows();
            let funded = step.funded_sessions().unwrap_or(seqs);
            let (kv_fmt, kv_tx) = (step.kv_format_label(), step.kv_transform_label());
            let (kv_pair, kv_tx_id) = step.resolved_kv_identity();
            stages.publish_kv_identity(kv_pair, kv_tx_id);
            let gqa_group = model.shape.heads_q / model.shape.heads_kv.max(1);
            let head_dim = model.shape.head_dim;
            let t_card = Instant::now();
            crate::family::mem::alloc_sampler::sample("q36_card_before");
            let (park, shared_disk) = step.open_session_park(disk.as_ref().map(|p| &p.resolved))?;
            let session_reserve = step.pooled_session_reserve(funded)?;
            let card = CardDevice::new_with_reserve(step, &gguf, &model, session_reserve)?
                .with_dense_blocks(dense_blocks);
            let card_step_ms = t_card.elapsed().as_secs_f64() * 1e3;
            crate::family::mem::alloc_sampler::sample("q36_card");
            let batched = card.batched();
            let shape = card.snapshot_shape();
            let t_disk = Instant::now();
            let disk = disk.as_ref().and_then(|plan| {
                open_card_disk(
                    &card.step,
                    prefix_limits,
                    plan,
                    shared_disk.as_ref(),
                    &model.rope,
                    &shape,
                )
            });
            let kv_disk_open_ms = t_disk.elapsed().as_secs_f64() * 1e3;
            let t_pool = Instant::now();
            let (pooled, session) = finish_pooled_step_host(
                card,
                eos,
                sampler_vocab,
                piece,
                funded,
                allow_single,
                shape,
                prefix_limits,
                disk,
                park,
            )?;
            let pooled_init_ms = t_pool.elapsed().as_secs_f64() * 1e3;
            crate::family::mem::alloc_sampler::sample("q36_pooled_sessions");
            if std::env::var("FIFI_LOAD_PROFILE").as_deref() == Ok("1") {
                let r = |v: f64| (v * 10.0).round() / 10.0;
                eprintln!(
                    "fifi: load_profile {}",
                    serde_json::json!({
                        "family": "qwen36",
                        "phase": "serve_ready",
                        "card_step_ms": r(card_step_ms),
                        "kv_disk_open_ms": r(kv_disk_open_ms),
                        "pooled_init_ms": r(pooled_init_ms),
                        "total_ms": r(began.elapsed().as_secs_f64() * 1e3),
                    })
                );
            }
            let admitted_seqs = crate::family::executor::ExecutorOps::max_seqs(&pooled);
            let advertised = pooled.advertised_cells().max(rows);
            announce(u32::try_from(advertised).unwrap_or(u32::MAX));
            eprintln!(
                "{} cuda: ready in {:.1} s; kv={kv_fmt} tx={kv_tx} gqa_group={gqa_group} head_dim={head_dim}; pooled card step (up to {admitted_seqs} sessions, batched_window={batched}, prefix_store={}/{}) serves {rows} positions in prefill pieces of {} rows",
                model.family,
                began.elapsed().as_secs_f64(),
                prefix_limits.roots,
                prefix_limits.entries,
                piece,
            );
            Ok((pooled, session))
        });
    }
    spawn_planned_engine(piece, ready_note, "the card", move |stages, announce| {
        let began = Instant::now();
        crate::family::mem::alloc_sampler::phase("load");
        let (ctx, gguf, model, mut step, dense_blocks) = load_card_step(
            &file,
            limits,
            effective_trained,
            requested,
            dflash2.is_some(),
            1,
            true,
            &mut guard,
            geometry,
        )?;
        let rows = step.cache_rows();
        let (kv_fmt, kv_tx) = (step.kv_format_label(), step.kv_transform_label());
        let (kv_pair, kv_tx_id) = step.resolved_kv_identity();
        stages.publish_kv_identity(kv_pair, kv_tx_id);
        let gqa_group = model.shape.heads_q / model.shape.heads_kv.max(1);
        let head_dim = model.shape.head_dim;
        if disk.is_some() {
            eprintln!(
                "{TIER_LABEL}: kv disk tier off: the single-session card step keeps its prompt states in host memory only"
            );
        }
        if let Some(opts) = &dflash2 {
            // Model-specific default cap (k=4) trims ~360 MiB of unused GDN checkpoint VRAM on
            // SenseNova while explicit `FIFI_SENSENOVA_DFLASH2_MAX_DRAFTS` still allows up to 7.
            let max_drafts = opts.max_drafts.unwrap_or(4).clamp(1, 7);
            let mut effective_opts = opts.clone();
            effective_opts.max_drafts = Some(max_drafts);
            step.enable_verify_spec(max_drafts)?;
            let (head, visits) = (step.head_weight(), step.visit_count());
            let (mut spec, active_k) = crate::family::step::spec_host::open_dflash2_executor(
                step,
                Rc::clone(&ctx),
                head,
                &gguf,
                model.shape.vocab,
                model.shape.hidden,
                visits,
                eos,
                sampler_vocab,
                rows,
                &effective_opts,
            )?;
            let prefix_line = match plain_reuse {
                Some(kept) => {
                    let budget = crate::family::mem::host_store_budget(
                        crate::family::mem::process_resident_bytes(),
                    );
                    spec = spec.with_reuse_limits(
                        piece,
                        budget,
                        crate::family::step::keep::admit,
                        kept,
                    );
                    format!(", prefix_store={}/{}", kept.roots, kept.entries)
                }
                None => String::new(),
            };
            announce(u32::try_from(rows).unwrap_or(u32::MAX));
            eprintln!(
                "{} cuda: ready in {:.1} s; kv={kv_fmt} tx={kv_tx} gqa_group={gqa_group} head_dim={head_dim}; DFlash2 opt-in (k={active_k}, adaptive={}, tap={:?}{prefix_line}) serves {rows} positions",
                model.family,
                began.elapsed().as_secs_f64(),
                opts.adaptive,
                opts.tap_mode
            );
            return Ok((EitherExecutor::Spec(spec), DecodeSession::default()));
        }
        let card = CardStep::over(
            CardDevice::new_with_reserve(step, &gguf, &model, 0)?.with_dense_blocks(dense_blocks),
        )?;
        announce(u32::try_from(rows).unwrap_or(u32::MAX));
        let (prefix_line, plain, session) = match plain_reuse {
            Some(kept) => {
                let msg = format!("prefix_store={}/{}", kept.roots, kept.entries);
                let (p, s) = crate::family::step::stepper::serial_reuse_limits(
                    card,
                    eos,
                    sampler_vocab,
                    rows,
                    piece,
                    kept,
                );
                (msg, p, s)
            }
            None => (
                "prefix reuse off".to_owned(),
                SerialDecode::new(card, eos, sampler_vocab, rows),
                DecodeSession::default(),
            ),
        };
        eprintln!(
            "{} cuda: ready in {:.1} s; kv={kv_fmt} tx={kv_tx} gqa_group={gqa_group} head_dim={head_dim}; the card step ({prefix_line}) serves {rows} positions",
            model.family,
            began.elapsed().as_secs_f64()
        );
        Ok((EitherExecutor::Plain(plain), session))
    })
}

/// Starts a Flint GGUF engine on CUDA through the shared [`LoopStep`], [`CardStep`], and
/// [`StepDiskTier`] execution contract, automatically overflowing trailing routed expert stacks
/// to pinned host memory (or using `CompactedExpertStore` when `FIFI_MOE_EVICT=1`) when free
/// VRAM cannot hold all experts plus target KV caches.
#[allow(clippy::too_many_arguments)]
pub(crate) fn start_flint(
    file: PathBuf,
    limits: GgufLimits,
    ready_note: ReadyNote,
    eos: Vec<u32>,
    sampler_vocab: usize,
    text_identity: crate::tokenizer::TokenizerIdentity,
    kv_cache: Option<crate::family::kv_disk::KvCacheSettings>,
    context_limit: Option<u32>,
    prefix_reuse: bool,
    geometry: PrefillGeometry,
) -> Result<(Engine, u32), EngError> {
    let evict_cfg = crate::family::mem::moe_evict::MoeEvictConfig::from_env()?;
    let header = crate::weights::shared_header(&file, limits.max_header_bytes)?;
    let gguf_preview = crate::weights::GgufWeights::open_any_type(&file, limits, None)?;
    let flint = FlintGgufSpec::from_weights(&gguf_preview)?;
    drop(gguf_preview);
    let trained = u32::try_from(flint.context).unwrap_or(u32::MAX);
    bounded_context("card", context_limit, trained)?;
    geometry.check_capacity(flint.hidden)?;
    let mut guard = acquire_card_guard()?;
    let requested = context_limit.map(|v| v as usize);
    let piece = geometry.piece_rows;
    let slack = piece.max(16);
    let pos_enc = flint.position_encoding();
    let vocab = flint.vocab;
    let hidden = flint.hidden;
    let pooled_requested = super::step::step_pooled_sessions_from_env();
    let sessions_target = if pooled_requested {
        crate::family::seq_plan::GLOBAL_SESSION_TARGET
    } else {
        1
    };
    let exact_sessions = !pooled_requested;

    spawn_planned_either(piece, ready_note, "the card", move |stages, announce| {
        let began = Instant::now();
        let ctx = Rc::new(CudaContext::with_admission(&served_admission())?);
        let gguf = Arc::new(GgufWeights::open_any_type(&file, limits, None)?);
        let model_layers = flint.layers();
        let all_names = tensors(&model_layers);
        let (keep_free, _) = embed_table_keep_free(&gguf, true);
        let kv_per_cell = LoopStep::flint_kv_bytes_per_cell_for(&flint, slack)?;
        let (loaded, mut expert_store) = if evict_cfg.enabled {
            let moe_dims = crate::family::step::moe::Dims {
                hidden: flint.hidden,
                inner: flint.expert_ff,
                experts: flint.experts,
                used: flint.experts_used,
                gated_shared: false,
            };
            let (loaded, store) =
                crate::family::step::expert_store::open_evict_store_without_routed(
                    &ctx,
                    &gguf,
                    Some(&file),
                    &model_layers,
                    flint.head_dim,
                    moe_dims,
                    piece,
                    kv_per_cell,
                    evict_cfg,
                )?;
            (loaded, Some(store))
        } else {
            let dense = dense_tensors(&model_layers, Some("output.weight"));
            let fuses = gate_fuses(&model_layers, flint.head_dim);
            let target_kv = requested.unwrap_or_else(|| flint.context.min(32_768));
            let swa_layers = flint.is_swa.iter().filter(|&&swa| swa).count();
            let reserve_bytes = crate::family::step::expert_store::swa_kv_device_reserve(
                "flint",
                keep_free,
                swa_layers,
                flint.sliding_window,
                slack,
                flint.heads_kv,
                flint.head_dim,
                kv_per_cell,
                u64::try_from(target_kv).unwrap_or(u64::MAX),
            )?;
            let (loaded, _plan) = crate::family::step::expert_store::load_planned_native_dense(
                "flint",
                &ctx,
                &gguf,
                &model_layers,
                &all_names,
                &dense,
                &fuses,
                reserve_bytes,
                &["FIFI_HOST_EXPERT_BYTES", "FIFI_FLINT_HOST_EXPERT_BYTES"],
            )?;
            (loaded, None)
        };
        guard.commit();
        let loaded: &'static CudaWeights = Box::leak(Box::new(loaded));
        let mut step = LoopStep::open_flint_planned_with_experts(
            Rc::clone(&ctx),
            loaded,
            &flint,
            flint.context,
            requested,
            keep_free,
            sessions_target,
            exact_sessions,
            &mut expert_store,
            piece,
        )?;
        step.configure_dormant_identity(gguf.header(), true)?;
        let numeric_path = step.numeric_path();
        let rows = step.cache_rows();
        let kv_fmt = step.kv_format_label();
        let (kv_pair, kv_tx_id) = step.resolved_kv_identity();
        stages.publish_kv_identity(kv_pair, kv_tx_id);
        let gqa_group = flint.heads_q / flint.heads_kv.max(1);
        let head_dim = flint.head_dim;
        let pooled_ok = pooled_requested && step.check_sessions().is_ok();
        if pooled_ok {
            let funded = step
                .funded_sessions()
                .unwrap_or(crate::family::seq_plan::GLOBAL_SESSION_TARGET);
            let session_reserve = step.pooled_session_reserve(funded)?;
            let card = CardDevice::new_for_shape(step, &gguf, vocab, hidden, session_reserve)?;
            announce(u32::try_from(rows).unwrap_or(u32::MAX));
            let (pooled, session) = pooled_reuse_gguf_disk(
                card,
                eos,
                sampler_vocab,
                piece,
                funded,
                true,
                crate::family::flint::FAMILY,
                "step.flint",
                kv_cache.as_ref(),
                prefix_reuse,
                &file,
                &header,
                &text_identity,
                &pos_enc,
                numeric_path,
            )?;
            eprintln!(
                "{FLINT_ARCH} cuda: ready in {:.1} s; kv={kv_fmt} gqa_group={gqa_group} head_dim={head_dim}; pooled card step (up to {funded} sessions, prefix_reuse={prefix_reuse}) serves {rows} positions",
                began.elapsed().as_secs_f64(),
            );
            return Ok(crate::sched::worker::BuiltExecutor::Second(pooled, session));
        }
        let device = CardDevice::new_for_shape(step, &gguf, vocab, hidden, 0)?;
        announce(u32::try_from(rows).unwrap_or(u32::MAX));
        let (plain, session) = crate::family::step::stepper::serial_reuse_gguf_disk(
            device,
            eos,
            sampler_vocab,
            rows,
            piece,
            crate::family::flint::FAMILY,
            "step.flint",
            kv_cache.as_ref(),
            prefix_reuse,
            &file,
            &header,
            &text_identity,
            &pos_enc,
            numeric_path,
        )?;
        eprintln!(
            "{FLINT_ARCH} cuda: ready in {:.1} s; kv={kv_fmt} gqa_group={gqa_group} head_dim={head_dim} (prefix_reuse={prefix_reuse}) serves {rows} positions",
            began.elapsed().as_secs_f64(),
        );
        Ok(crate::sched::worker::BuiltExecutor::First(plain, session))
    })
}

/// Starts a dense Muse Glimmer 1.5 GGUF engine on CUDA through the shared [`LoopStep`] and
/// [`CardDevice`] path: gated rotary/NoPE attention with QK-norm, unscaled sandwich post-norms,
/// `logit_scale` folded into `output_norm.weight`, and `final_logit_softcapping`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn start_muse_glimmer(
    file: PathBuf,
    limits: GgufLimits,
    ready_note: ReadyNote,
    eos: Vec<u32>,
    sampler_vocab: usize,
    text_identity: crate::tokenizer::TokenizerIdentity,
    kv_cache: Option<crate::family::kv_disk::KvCacheSettings>,
    context_limit: Option<u32>,
    prefix_reuse: bool,
    geometry: PrefillGeometry,
) -> Result<(Engine, u32), EngError> {
    let header = crate::weights::shared_header(&file, limits.max_header_bytes)?;
    let gguf_preview = crate::weights::GgufWeights::open_any_type(&file, limits, None)?;
    let spec = MuseGlimmerGgufSpec::from_weights(&gguf_preview)?;
    drop(gguf_preview);
    let trained = u32::try_from(spec.context).unwrap_or(u32::MAX);
    bounded_context("card", context_limit, trained)?;
    geometry.check_capacity(spec.hidden)?;
    let mut guard = acquire_card_guard()?;
    let requested = context_limit.map(|v| v as usize);
    let piece = geometry.piece_rows;
    let slack = piece.max(16);
    let pos_enc = spec.position_encoding();
    let vocab = spec.vocab;
    let hidden = spec.hidden;
    let dflash2 = crate::family::step::spec_host::Dflash2ServeOptions::from_env()?;
    let pooled_requested = super::step::step_pooled_sessions_from_env() && dflash2.is_none();
    let sessions_target = if pooled_requested {
        crate::family::seq_plan::GLOBAL_SESSION_TARGET
    } else {
        1
    };
    let exact_sessions = !pooled_requested;

    spawn_planned_either(piece, ready_note, "the card", move |stages, announce| {
        let began = Instant::now();
        let ctx = Rc::new(CudaContext::with_admission(&served_admission())?);
        let gguf = Arc::new(GgufWeights::open_any_type(&file, limits, None)?);
        let model_layers = spec.layers();
        let all_names = tensors(&model_layers);
        let dense = dense_tensors(&model_layers, Some("output.weight"));
        let fuses = gate_fuses(&model_layers, spec.head_dim);
        let (keep_base, _) = embed_table_keep_free(&gguf, !dflash2.is_some());
        let keep_free = keep_base.saturating_add(if dflash2.is_some() { 2 << 30 } else { 0 });
        let kv_per_cell = LoopStep::swa_kv_bytes_per_cell_for(
            &spec.is_swa,
            spec.heads_q,
            spec.heads_kv,
            spec.head_dim,
        )?;
        let target_kv = requested.unwrap_or_else(|| spec.context.min(32_768));
        let swa_layers = spec.is_swa.iter().filter(|&&swa| swa).count();
        let reserve_bytes = crate::family::step::expert_store::swa_kv_device_reserve(
            MUSE_GLIMMER_ARCH,
            keep_free,
            swa_layers,
            spec.sliding_window,
            slack,
            spec.heads_kv,
            spec.head_dim,
            kv_per_cell,
            u64::try_from(target_kv).unwrap_or(u64::MAX),
        )?;
        let (mut loaded, _plan) =
            crate::family::step::expert_store::load_planned_native_dense_uninterleave_qk(
                MUSE_GLIMMER_ARCH,
                &ctx,
                &gguf,
                &model_layers,
                &all_names,
                &dense,
                &fuses,
                reserve_bytes,
                &["FIFI_HOST_EXPERT_BYTES"],
                spec.head_dim,
            )?;
        if let Some(scale) = spec.logit_scale
            && (scale - 1.0).abs() > f32::EPSILON
        {
            loaded.scale_raw_f32(&ctx, "output_norm.weight", scale)?;
        }
        guard.commit();
        let loaded: &'static CudaWeights = Box::leak(Box::new(loaded));
        let mut step = LoopStep::open_muse_glimmer_planned(
            Rc::clone(&ctx),
            loaded,
            &spec,
            spec.context,
            requested,
            keep_free,
            sessions_target,
            exact_sessions,
            piece,
        )?;
        step.configure_dormant_identity(gguf.header(), true)?;
        let explicit_batched =
            std::env::var("FIFI_STEP_BATCHED_WINDOW")
                .ok()
                .is_some_and(|value| {
                    matches!(
                        value.trim().to_ascii_lowercase().as_str(),
                        "1" | "true" | "on" | "yes"
                    )
                });
        step.set_batched_window(explicit_batched);
        let numeric_path = step.numeric_path();
        let rows = step.cache_rows();
        let kv_fmt = step.kv_format_label();
        let (kv_pair, kv_tx_id) = step.resolved_kv_identity();
        stages.publish_kv_identity(kv_pair, kv_tx_id);
        let gqa_group = spec.heads_q / spec.heads_kv.max(1);
        let head_dim = spec.head_dim;
        if let Some(opts) = &dflash2 {
            let max_drafts = opts.max_drafts.unwrap_or(4).clamp(1, 7);
            let mut effective_opts = opts.clone();
            effective_opts.max_drafts = Some(max_drafts);
            step.enable_verify_spec(max_drafts)?;
            let (head, visits) = (step.head_weight(), step.visit_count());
            let (mut dflash_exec, active_k) =
                crate::family::step::spec_host::open_dflash2_executor(
                    step,
                    Rc::clone(&ctx),
                    head,
                    &gguf,
                    vocab,
                    hidden,
                    visits,
                    eos,
                    sampler_vocab,
                    rows,
                    &effective_opts,
                )?;
            let prefix_line = if prefix_reuse {
                let budget = crate::family::mem::host_store_budget(
                    crate::family::mem::process_resident_bytes(),
                );
                dflash_exec = dflash_exec.with_reuse_limits(
                    1,
                    budget,
                    crate::family::step::keep::admit,
                    crate::family::executor::KEPT_LIMITS,
                );
                format!(
                    ", prefix_store={}/{}",
                    crate::family::executor::KEPT_LIMITS.roots,
                    crate::family::executor::KEPT_LIMITS.entries
                )
            } else {
                String::new()
            };
            announce(u32::try_from(rows).unwrap_or(u32::MAX));
            eprintln!(
                "{MUSE_GLIMMER_ARCH} cuda: ready in {:.1} s; kv={kv_fmt} gqa_group={gqa_group} head_dim={head_dim} softcap={:?} logit_scale={:?}; DFlash2 opt-in (k={active_k}, adaptive={}, tap={:?}{prefix_line}) serves {rows} positions",
                began.elapsed().as_secs_f64(),
                spec.final_logit_softcapping,
                spec.logit_scale,
                opts.adaptive,
                opts.tap_mode,
            );
            return Ok(crate::sched::worker::BuiltExecutor::First(
                EitherExecutor::Spec(dflash_exec),
                DecodeSession::default(),
            ));
        }
        let pooled_ok = pooled_requested && step.check_sessions().is_ok();
        if pooled_ok {
            let funded = step
                .funded_sessions()
                .unwrap_or(crate::family::seq_plan::GLOBAL_SESSION_TARGET);
            let session_reserve = step.pooled_session_reserve(funded)?;
            let batched_window = step.can_batch_window();
            let card = CardDevice::new_for_shape(step, &gguf, vocab, hidden, session_reserve)?;
            announce(u32::try_from(rows).unwrap_or(u32::MAX));
            let (pooled, session) = pooled_reuse_gguf_disk(
                card,
                eos,
                sampler_vocab,
                piece,
                funded,
                true,
                crate::family::muse_glimmer::FAMILY,
                "step.muse_glimmer",
                kv_cache.as_ref(),
                prefix_reuse,
                &file,
                &header,
                &text_identity,
                &pos_enc,
                numeric_path,
            )?;
            eprintln!(
                "{MUSE_GLIMMER_ARCH} cuda: ready in {:.1} s; kv={kv_fmt} gqa_group={gqa_group} head_dim={head_dim} softcap={:?} logit_scale={:?} pooled card step (up to {funded} sessions, batched_window={batched_window}, prefix_reuse={prefix_reuse}) serves {rows} positions",
                began.elapsed().as_secs_f64(),
                spec.final_logit_softcapping,
                spec.logit_scale,
            );
            return Ok(crate::sched::worker::BuiltExecutor::Second(pooled, session));
        }
        let device = CardDevice::new_for_shape(step, &gguf, vocab, hidden, 0)?;
        announce(u32::try_from(rows).unwrap_or(u32::MAX));
        let (plain, session) = crate::family::step::stepper::serial_reuse_gguf_disk_with_lattice(
            device,
            eos,
            sampler_vocab,
            rows,
            piece,
            1,
            crate::family::muse_glimmer::FAMILY,
            "step.muse_glimmer",
            kv_cache.as_ref(),
            prefix_reuse,
            &file,
            &header,
            &text_identity,
            &pos_enc,
            numeric_path,
        )?;
        eprintln!(
            "{MUSE_GLIMMER_ARCH} cuda: ready in {:.1} s; kv={kv_fmt} gqa_group={gqa_group} head_dim={head_dim} softcap={:?} logit_scale={:?} (serial, prefix_reuse={prefix_reuse}) serves {rows} positions",
            began.elapsed().as_secs_f64(),
            spec.final_logit_softcapping,
            spec.logit_scale,
        );
        Ok(crate::sched::worker::BuiltExecutor::First(
            EitherExecutor::Plain(plain),
            session,
        ))
    })
}

impl CardDevice {
    fn new_with_reserve(
        step: LoopStep<'static>,
        file: &Arc<GgufWeights>,
        model: &Model,
        extra_reserve: u64,
    ) -> Result<Self, EngError> {
        Self::new_for_shape(
            step,
            file,
            model.shape.vocab,
            model.shape.hidden,
            extra_reserve,
        )
    }
}

impl CardStep {
    #[cfg(test)]
    pub(crate) fn new(
        step: LoopStep<'static>,
        file: &Arc<GgufWeights>,
        model: &Model,
    ) -> Result<Self, EngError> {
        Self::over(CardDevice::new_with_reserve(step, file, model, 0)?)
    }

    #[cfg(test)]
    pub(crate) fn new_for_shape(
        step: LoopStep<'static>,
        file: &Arc<GgufWeights>,
        vocab: usize,
        hidden: usize,
        extra_reserve: u64,
    ) -> Result<Self, EngError> {
        Self::over(CardDevice::new_for_shape(
            step,
            file,
            vocab,
            hidden,
            extra_reserve,
        )?)
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn reuse_limits_honor_the_prefix_reuse_decision() {
        use super::reuse_limits;
        use crate::family::executor::KEPT_LIMITS;
        use crate::family::session::StoreLimits;
        let (limits, plain) = reuse_limits(true);
        assert_eq!(limits, KEPT_LIMITS);
        assert_eq!(plain, Some(KEPT_LIMITS));
        let (limits, plain) = reuse_limits(false);
        assert_eq!(limits, StoreLimits::NONE);
        assert_eq!(plain, None);
    }

    /// N1 regression: on a qualified checkpoint and device, the served card-step startup plans
    /// and opens the compact KV form an explicit `FIFI_STEP_KV_FORMAT=q8` asks for.
    ///
    /// Run with the receipted Qwen3.6 Q4_K_M checkpoint and the explicit form:
    /// `LINEAGE_STEP_GGUF=<...> FIFI_STEP_KV_FORMAT=q8 <test binary> --exact
    /// family::qwen::cuda::serve::tests::the_served_startup_gets_the_explicit_compact_form`.
    /// Before the correction `load_card_step` asked the shared policy with no device record, so
    /// this load refused for want of device facts. The same request without a device record still
    /// refuses.
    #[test]
    fn the_served_startup_gets_the_explicit_compact_form() {
        use super::{LoopStep, load_card_step, model_of};
        use crate::family::step::card_device::acquire_card_guard;
        use crate::family::step::prefill_geometry::PrefillGeometry;
        use crate::weights::{GgufLimits, GgufWeights};
        use std::path::Path;
        use std::sync::Arc;

        if !crate::kernels::cuda::device_present("the served startup compact form") {
            return;
        }
        if std::env::var("FIFI_STEP_KV_FORMAT").as_deref() != Ok("q8") {
            eprintln!(
                "skipped: run with FIFI_STEP_KV_FORMAT=q8 and LINEAGE_STEP_GGUF set to the receipted checkpoint"
            );
            return;
        }
        let Ok(path) = std::env::var("LINEAGE_STEP_GGUF") else {
            eprintln!("skipped: set LINEAGE_STEP_GGUF to the receipted Qwen3.6 checkpoint");
            return;
        };
        let limits = || GgufLimits {
            max_header_bytes: 32 << 20,
            max_tensor_bytes: 8 << 30,
        };

        // Without a device record the same explicit request still refuses.
        let (identity, refused) = {
            let file = Arc::new(
                GgufWeights::open_any_type(Path::new(&path), limits(), None)
                    .expect("open the checkpoint"),
            );
            let (model, _routing) = model_of(&file).expect("model_of");
            (model.identity.clone(), LoopStep::q8_kv(None, &model))
        };
        assert_eq!(
            (identity.architecture.as_str(), identity.weight_file_type),
            ("qwen35moe", 15),
            "the checkpoint must be the receipted Qwen3.6 Q4_K_M target"
        );
        assert!(
            refused.is_err(),
            "an explicit compact request cannot be answered without an authoritative device record: {refused:?}"
        );

        // The served startup holds the device record: it plans the cell and opens the compact
        // form under the explicit override.
        let mut guard = acquire_card_guard().expect("the card guard");
        let (_ctx, _gguf, model, step, _dense) = load_card_step(
            Path::new(&path),
            limits(),
            512,
            Some(512),
            false,
            1,
            true,
            &mut guard,
            PrefillGeometry::default(),
        )
        .expect("the served startup loads the explicit compact form");
        assert_eq!(
            step.kv_format_label(),
            "int8-g32",
            "FIFI_STEP_KV_FORMAT=q8 gets the compact form on the qualified checkpoint and device"
        );
        let accounting = step.kv_accounting();
        assert!(
            accounting.representation.starts_with("int8-g32:"),
            "the step accounts for the form it actually opened: {:?}",
            accounting.representation
        );
        eprintln!(
            "served startup: architecture={} file_type={} experts={:?} -> kv={} backed_bytes={}",
            model.identity.architecture,
            model.identity.weight_file_type,
            model.experts,
            step.kv_format_label(),
            accounting.backed_bytes
        );
    }

    /// The served planned step keeps its materialized rows live even when it funds future
    /// sessions; parked, dormant, copy-on-write and shared-block states each withhold liveness.
    #[test]
    fn the_accounting_live_scope_keeps_planned_sessions_live_and_withholds_shared_states() {
        assert!(super::super::step::accounting_live_scope(
            false, false, false, false, false
        ));
        for flags in [
            (true, false, false, false, false),
            (false, true, false, false, false),
            (false, false, true, false, false),
            (false, false, false, true, false),
            (false, false, false, false, true),
        ] {
            assert!(
                !super::super::step::accounting_live_scope(
                    flags.0, flags.1, flags.2, flags.3, flags.4
                ),
                "a protected state must withhold live bytes: {flags:?}"
            );
        }
    }

    #[test]
    fn shared_spill_planner_sizes_routed_qwen_and_flint_recipes_uniformly() {
        use crate::family::step::expert_placement::{
            DevicePlacementBudget, HostPlacementBudget, PlacementTopology, RoutedWeightRole,
            RoutedWeightSummary, plan_routed_host_spill,
        };
        const GIB: u64 = 1 << 30;
        let summary = RoutedWeightSummary::from_entries([
            (RoutedWeightRole::NonRouted, 3 * GIB),
            (RoutedWeightRole::RoutedSpillable, 6 * GIB),
            (RoutedWeightRole::RoutedSpillable, 6 * GIB),
            (RoutedWeightRole::RoutedSpillable, 6 * GIB),
        ])
        .unwrap();
        let reserve = crate::family::step::expert_store::kv_device_reserve(
            "flint",
            crate::family::mem::DEVICE.runtime_overhead_floor + (768 << 20),
            65_536,
            32_768,
        )
        .unwrap();
        assert_eq!(
            reserve,
            crate::family::mem::DEVICE.runtime_overhead_floor + (768 << 20) + 2_147_483_648
        );
        let plan = plan_routed_host_spill(
            "flint",
            &summary,
            DevicePlacementBudget {
                free_device_bytes: 20 * GIB,
                device_reserve_bytes: 4 * GIB,
                outstanding_reservations_bytes: 0,
                temporary_staging_bytes: 0,
                topology: PlacementTopology::Discrete,
            },
            HostPlacementBudget::with_headroom(32 * GIB, crate::family::mem::HOST_HEADROOM_BYTES),
            None,
        )
        .unwrap();
        assert_eq!(plan.planned_host_bytes, 6 * GIB);
        assert_eq!(plan.resident_device_bytes, 15 * GIB);
    }
}
