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

use std::{
    path::PathBuf,
    rc::Rc,
    sync::{Arc, atomic::AtomicBool},
    time::Instant,
};

use super::step::{
    LoopPart, LoopPrefixPath, LoopStep, Routing, looped, step_pooled_sessions_from_env,
};
use crate::EngError;
use crate::family::{
    engine_announce::{bounded_context, spawn_planned_engine},
    executor::{EitherExecutor, SerialDecode},
    flint::recipe::{ARCH as FLINT_ARCH, FlintGgufSpec},
    mem::moe_evict::{MoeEvictQualificationEnvelope, MoeEvictStructuralProfile},
    mem::resource_ledger::{PooledKvBackingSummary, ResourceLedger},
    project::Projector,
    project::cuda::{BorrowedLoader, CudaWeights, served_admission},
    qwen::recipe::{Model, ROUTED_EXPERTS, layers, routed_experts, tensors},
    qwen::sensenova::RopePlan,
    sampler::Sampler,
    session::{DecodeSession, Kept, StoreLimits},
    session_park::SingleEngineGuard,
    step::expert_store,
    step::pooled_host::{PooledDeviceStep, finish_pooled_step_host},
    step::prefill_geometry::PrefillGeometry,
    step::progressive_kv::StepProgressiveKvCoordinator,
    step::recipe::{dense_tensors, gate_fuses},
    step::state::{SnapshotShape, StateSnapshot},
    step::state_disk::{DiskPlan, TIER_LABEL},
    step::stepper::{DeviceStep, DeviceStepper, ShortlistIo},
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
    Ok((
        looped(host.shape(), host.plan(), host.rope()),
        host.plan().routing(),
    ))
}

/// The device load of `model`: every tensor its layers name, in the blocks of the file, with dense
/// plain-float (`F32`/`F16`/`BF16`) projections encoded to `Q8_0` blocks through the shared loader.
pub(crate) fn load_model(
    ctx: &Rc<CudaContext>,
    file: &GgufWeights,
    model: &Model,
) -> Result<CudaWeights, EngError> {
    let (model_layers, _) = layers(&model.visits, model.blocks);
    let dense = crate::family::step::recipe::dense_tensors(&model_layers, Some("output.weight"));
    let fuses = crate::family::step::recipe::gate_fuses(&model_layers, model.shape.head_dim);
    BorrowedLoader::load_native_dense(ctx, file, &tensors(&model_layers), &dense, &fuses)
}

#[allow(clippy::too_many_arguments)]
fn load_card_step(
    file: &std::path::Path,
    limits: GgufLimits,
    effective_trained: u32,
    requested: Option<usize>,
    dflash2: bool,
    sessions: usize,
    exact_sessions: bool,
    guard: &mut SingleEngineGuard,
    geometry: PrefillGeometry,
) -> Result<(Rc<CudaContext>, Arc<GgufWeights>, Model, LoopStep<'static>), EngError> {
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
    let (loaded, mut expert_store) = if let Some((experts, used)) = model.experts {
        let (model_layers, _) = layers(&model.visits, model.blocks);
        let all_names = tensors(&model_layers);
        let dense = dense_tensors(&model_layers, Some("output.weight"));
        let target_kv = requested.unwrap_or_else(|| geometry.piece_rows.max(2048));
        let kv_per_cell = LoopStep::kv_bytes_per_cell_for(&model)?;
        let reserve = crate::family::step::expert_store::kv_device_reserve(
            model.family,
            keep_with_table,
            kv_per_cell,
            u64::try_from(target_kv).unwrap_or(u64::MAX),
        )?;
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
            (loaded, Some(store))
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
            (loaded, None)
        }
    } else {
        (load_model(&ctx, &gguf, &model)?, None)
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
    if profile_on {
        let step_init_ms = t_step.elapsed().as_secs_f64() * 1e3;
        let r = |v: f64| (v * 10.0).round() / 10.0;
        eprintln!(
            "fifi: load_profile {}",
            serde_json::json!({
                "family": "qwen36",
                "phase": "load_card_step",
                "cuda_ctx_ms": r(cuda_ctx_ms),
                "gguf_open_ms": r(gguf_open_ms),
                "weights_upload_ms": r(weights_upload_ms),
                "step_init_ms": r(step_init_ms),
                "total_ms": r(t_start.elapsed().as_secs_f64() * 1e3),
            })
        );
    }
    drop(sampler_binding);
    Ok((ctx, gguf, model, step))
}

/// Starts the card engine of one GGUF file and returns it with the context it serves: the
/// model's `trained` context (or explicit `context_limit`), cut to the positions the device
/// admits once the weights and the step's scratch are on it.
pub(crate) fn start(
    file: PathBuf,
    limits: GgufLimits,
    ready_note: ReadyNote,
    eos: Vec<u32>,
    sampler_vocab: usize,
    trained: u32,
    context_limit: Option<u32>,
) -> Result<(Engine, u32), EngError> {
    let none_limits = StoreLimits {
        roots: 0,
        entries: 0,
    };
    start_with_sessions(
        file,
        limits,
        ready_note,
        eos,
        sampler_vocab,
        trained,
        context_limit,
        None,
        true,
        none_limits,
        Some(crate::family::executor::KEPT_LIMITS),
        None,
        PrefillGeometry::default(),
    )
}

/// Whether a card start of `max_seqs` sessions hosts them in [`PooledSessions`]: more than one
/// session, `FIFI_STEP_POOLED_SESSIONS` not off, and no DFlash2 speculation, which runs the
/// single-session executor.
pub(crate) fn pools_sessions(max_seqs: Option<usize>, dflash2: bool) -> bool {
    !dflash2 && step_pooled_sessions_from_env() && max_seqs.is_some_and(|n| n > 1)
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
        return spawn_planned_engine(piece, ready_note, "the card", move |_, announce| {
            let began = Instant::now();
            crate::family::mem::alloc_sampler::phase("load");
            let (ctx, gguf, model, step) = load_card_step(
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
            let gqa_group = model.shape.heads_q / model.shape.heads_kv.max(1);
            let head_dim = model.shape.head_dim;
            let t_card = Instant::now();
            crate::family::mem::alloc_sampler::sample("q36_card_before");
            let (park, shared_disk) = step.open_session_park(disk.as_ref().map(|p| &p.resolved))?;
            let session_reserve = step.pooled_session_reserve(funded)?;
            let card = CardDevice::new_with_reserve(step, &gguf, &model, session_reserve)?;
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
    spawn_planned_engine(piece, ready_note, "the card", move |_, announce| {
        let began = Instant::now();
        crate::family::mem::alloc_sampler::phase("load");
        let (ctx, gguf, model, mut step) = load_card_step(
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
        let card = CardStep::new(step, &gguf, &model)?;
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

    spawn_planned_engine(piece, ready_note, "the card", move |_, announce| {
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
            1,
            true,
            &mut expert_store,
            piece,
        )?;
        step.configure_dormant_identity(gguf.header(), true)?;
        let numeric_path = step.numeric_path();
        let rows = step.cache_rows();
        let kv_fmt = step.kv_format_label();
        let gqa_group = flint.heads_q / flint.heads_kv.max(1);
        let head_dim = flint.head_dim;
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
        Ok((plain, session))
    })
}

fn embed_table_keep_free(gguf: &GgufWeights, include_table: bool) -> (u64, u64) {
    let dev = crate::family::mem::DEVICE;
    let table = include_table
        .then(|| gguf.header().tensor("token_embd.weight"))
        .flatten()
        .filter(|t| crate::kernels::cuda::resident::embed::EmbedTable::gathers(t.ggml_type()))
        .map_or(0, |t| t.byte_len());
    (
        dev.runtime_overhead_floor
            .max(dev.embedding_table_reserve)
            .saturating_add(table),
        table,
    )
}

fn open_card_disk(
    step: &LoopStep<'static>,
    prefix_limits: StoreLimits,
    plan: &DiskPlan,
    shared: Option<&(
        crate::family::kv_disk::Resolved,
        std::sync::Arc<crate::family::kv_disk::SharedDiskBudget>,
    )>,
    rope: &RopePlan,
    shape: &SnapshotShape,
) -> Option<crate::family::kv_disk::HostStoreDisk> {
    crate::family::session_park::open_card_disk(
        prefix_limits,
        &plan.identity,
        step.dormant_recall(),
        shape,
        &plan.resolved,
        shared,
        plan.origin,
        &step.numeric_path(),
        step.can_batch_window(),
        &crate::family::step::layout::PositionEncoding::rotary(
            rope.dims,
            rope.freq_base,
            rope.factor,
            rope.original_context,
            [
                rope.sections[0] as u32,
                rope.sections[1] as u32,
                rope.sections[2] as u32,
            ],
            None,
        ),
    )
}

macro_rules! fwd_field {
    ($field:ident => $(fn $name:ident(&mut self $(, $arg:ident : $ty:ty)*) -> $ret:ty;)*) => {
        $(fn $name(&mut self $(, $arg: $ty)*) -> $ret { self.$field.$name($($arg),*) })*
    };
    (ref $field:ident => $(fn $name:ident(&self $(, $arg:ident : $ty:ty)*) -> $ret:ty;)*) => {
        $(fn $name(&self $(, $arg: $ty)*) -> $ret { self.$field.$name($($arg),*) })*
    };
}

/// The model side of one session: the card step over the leaked load and the file's embedding
/// table (it feeds the rows from the host when no device table is resident).
pub(crate) struct CardDevice {
    step: LoopStep<'static>,
    gguf: Arc<GgufWeights>,
    embd: crate::family::project::gguf::GgufMatrix,
    projector: crate::family::project::gguf::GgufProjector,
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

    fn new_for_shape(
        mut step: LoopStep<'static>,
        file: &Arc<GgufWeights>,
        vocab: usize,
        hidden: usize,
        extra_reserve: u64,
    ) -> Result<Self, EngError> {
        // With the table on the device a greedy step picks its token there and the host reads
        // eight bytes; without it the host gathers the row and reads the logits.
        if let Some(table) = crate::family::step::tail::device_table_with_reserve(
            step.context(),
            file,
            "token_embd.weight",
            (vocab, hidden),
            extra_reserve,
        )? {
            step.set_embedding(table)?;
        }
        Ok(Self {
            step,
            gguf: Arc::clone(file),
            embd: crate::family::project::gguf::GgufMatrix::new(
                file.header(),
                "token_embd.weight",
                vocab,
                hidden,
            )?,
            projector: crate::family::project::gguf::GgufProjector::new(Arc::clone(file)),
        })
    }
}

/// The served stepper of the Qwen lineage: shared position/generation/failure tracking over
/// [`CardDevice`].
pub(crate) type CardStep = DeviceStepper<CardDevice>;

impl CardStep {
    pub(crate) fn new(
        step: LoopStep<'static>,
        file: &Arc<GgufWeights>,
        model: &Model,
    ) -> Result<Self, EngError> {
        Ok(DeviceStepper::over(CardDevice::new_with_reserve(
            step, file, model, 0,
        )?))
    }

    /// The logits row the last step left on the device.
    #[cfg(test)]
    pub(crate) fn last_logits(&self) -> Result<Vec<u8>, EngError> {
        let logits = self.device().step.logits_row();
        let mut bytes = vec![0u8; logits.bytes()];
        logits.read_at(self.device().step.stream(), 0, &mut bytes)?;
        Ok(bytes)
    }

    /// Whether a greedy token of this stepper is picked on the device.
    #[cfg(test)]
    pub(crate) fn picks_on_device(&self) -> bool {
        self.device().step.takes_tokens()
    }

    /// Whether the on-device greedy token step replayed its CUDA graph.
    #[cfg(test)]
    pub(crate) fn token_step_replayed(&self) -> bool {
        self.device().step.token_step_replayed()
    }

    /// Underlying [`LoopStep`] for CUDA device tests exercising snapshot/part APIs directly.
    #[cfg(test)]
    pub(crate) fn loop_step(&self) -> &LoopStep<'static> {
        &self.device().step
    }

    /// Mutable underlying [`LoopStep`] for CUDA device tests exercising snapshot/part APIs directly.
    #[cfg(test)]
    pub(crate) fn loop_step_mut(&mut self) -> &mut LoopStep<'static> {
        &mut self.device_mut().step
    }
}

impl PooledDeviceStep for CardDevice {
    type Part = LoopPart;
    type PrefixPath = LoopPrefixPath;
    const LABEL: &'static str = "qwen cuda";

    fn prefix_path(&self) -> LoopPrefixPath {
        self.step.prefix_path()
    }

    fn check_sessions(&self) -> Result<(), EngError> {
        self.step.check_sessions()
    }

    fn funded_sessions(&self) -> Option<usize> {
        self.step.funded_sessions()
    }

    fn context_cells(&self) -> usize {
        self.step.cache_rows()
    }

    fn ceiling_cells(&self) -> usize {
        self.step.ceiling_cells()
    }

    fn trained_ceiling_cells(&self) -> usize {
        self.step.trained_ceiling_cells()
    }

    fn invalidate_part_graphs(part: &mut LoopPart) {
        part.invalidate_graphs();
    }

    fn assess_reclaim_for_demand(
        &self,
        deficit_bytes: u64,
        protected_commitments: u64,
        prefill_active: bool,
    ) -> crate::family::mem::moe_evict::ReclaimDisposition {
        self.step
            .assess_reclaim_for_demand(deficit_bytes, protected_commitments, prefill_active)
    }

    fn would_restore_on_slack(&self, slack_bytes: u64, prefill_active: bool) -> bool {
        self.step
            .would_restore_on_slack(slack_bytes, prefill_active)
    }

    fn open_progressive_kv_from_env(
        &self,
    ) -> Result<Option<StepProgressiveKvCoordinator>, EngError> {
        self.step.open_progressive_kv_from_env(self.gguf.header())
    }

    fn set_progressive_kv_ceiling(&mut self, target_tokens: usize) -> Result<(), EngError> {
        self.step.set_progressive_kv_ceiling(target_tokens)
    }

    fn vocab_rows(&self) -> usize {
        self.step.vocab()
    }

    fn new_part(&mut self, cells: usize) -> Result<LoopPart, EngError> {
        self.step.new_part(cells)
    }

    fn swap_part(&mut self, part: &mut LoopPart) {
        self.step.swap_part(part);
    }

    fn grow_part(&mut self, part: &mut LoopPart, cells: usize) -> Result<(), EngError> {
        self.step.grow_part(part, cells)
    }

    fn part_cells(part: &LoopPart) -> usize {
        part.cells()
    }

    fn part_fed(part: &LoopPart) -> usize {
        part.fed()
    }

    fn part_cursor_mut(part: &mut LoopPart) -> (&mut usize, &mut bool) {
        (&mut part.fed, &mut part.failed)
    }

    fn part_bytes_at(&self, cells: usize) -> u64 {
        self.step.part_bytes_at(cells)
    }

    fn free_device_bytes(&self) -> Option<u64> {
        self.step.free_device_bytes()
    }

    fn total_device_bytes(&self) -> Option<u64> {
        self.step.total_device_bytes()
    }

    fn kv_backing_summary(&self) -> Option<PooledKvBackingSummary> {
        Some(self.step.kv_backing_summary())
    }

    fn vmm_kv_telemetry_input(
        &self,
        total_parts: usize,
        reclaimable_parts: usize,
        logical_parts_ceiling: usize,
    ) -> Option<crate::family::mem::resource_ledger::PooledKvVmmTelemetryInput> {
        self.step
            .vmm_kv_telemetry_input(total_parts, reclaimable_parts, logical_parts_ceiling)
    }

    fn contract_vmm_backing(
        &mut self,
        target_tokens: usize,
        live_parts: &mut [&mut Self::Part],
    ) -> Result<u64, EngError> {
        self.step.contract_vmm_backing(target_tokens, live_parts)
    }

    fn expert_residency_vram(&self) -> (u64, u64, usize) {
        self.step.expert_residency_vram()
    }

    fn run_expert_residency_op(
        &mut self,
        op: crate::family::step::progressive_kv::ExpertResidencyOp<'_>,
    ) -> Result<crate::family::step::progressive_kv::ExpertResidencyOpResult, (Vec<u32>, EngError)>
    {
        self.step.run_expert_residency_op(op)
    }

    fn sync_for_reclaim(&mut self) -> Result<(), EngError> {
        self.step.sync_for_reclaim()
    }

    fn snapshot_shape(&self) -> SnapshotShape {
        self.step.snapshot_shape()
    }

    fn snapshot_bytes(&self, fed: usize) -> Result<usize, EngError> {
        self.step.snapshot_bytes(fed)
    }

    fn ensure_async_h2d_ready(&self) -> Result<bool, EngError> {
        self.step.ensure_async_h2d_ready()
    }

    fn begin_part_h2d_restore(
        &self,
        part: &LoopPart,
        snap: &StateSnapshot,
    ) -> Result<crate::family::step::state::AsyncSnapshotImport, EngError> {
        self.step.begin_part_h2d_restore(part, snap)
    }

    fn step_part_h2d_restore(
        &self,
        part: &mut LoopPart,
        imp: &mut crate::family::step::state::AsyncSnapshotImport,
        max_chunks: usize,
        blocking: bool,
    ) -> Result<bool, EngError> {
        self.step
            .step_part_h2d_restore(part, imp, max_chunks, blocking)
    }

    fn abort_part_h2d_restore(
        &self,
        part: &mut LoopPart,
        imp: &mut crate::family::step::state::AsyncSnapshotImport,
    ) {
        self.step.abort_part_h2d_restore(part, imp);
    }

    fn batched(&self) -> bool {
        self.step.can_batch_window()
    }

    fn has_hot_resident_state(&self) -> bool {
        self.step.has_hot_resident_state()
    }

    fn publish_prefix_tokens(&mut self, tokens: &[u32]) {
        self.step.publish_cow_prefix(tokens);
    }

    fn set_cow_tenant_scope(&mut self, scope: Option<&str>) {
        self.step.set_cow_tenant_scope(scope);
    }

    fn save_mixed_semantic_anchor(
        &mut self,
        park: &mut crate::family::session_park::SessionParkStore,
        key: &[u32],
        kind: crate::family::session_park::AnchorKind,
        cancel: &std::sync::atomic::AtomicBool,
    ) -> Result<bool, EngError> {
        self.step.save_cow_park_anchor(park, key, kind, cancel)
    }

    fn restore_mixed_semantic_anchor(
        &mut self,
        park: &mut crate::family::session_park::SessionParkStore,
        prompt: &[u32],
        limit: usize,
    ) -> Result<usize, EngError> {
        self.step.restore_cow_park_anchor(park, prompt, limit)
    }

    fn step_parts_drawn(
        &mut self,
        parts: &mut [&mut LoopPart],
        tokens: &[u32],
        samplers: &[&Sampler],
        sampler_vocab: usize,
    ) -> Result<Vec<u32>, EngError> {
        let (embd, proj) = (&self.embd, &mut self.projector);
        self.step
            .step_parts_drawn(parts, tokens, samplers, sampler_vocab, |toks| {
                proj.rows(embd, toks)
            })
    }
}

impl DeviceStep for CardDevice {
    const OPERATION: &'static str = "lineage_logits";

    fn feed_rows(&mut self, tokens: &[u32], pos: usize) -> Result<(), EngError> {
        let mut cursor = pos;
        for chunk in tokens.chunks(self.step.prefill_rows()) {
            let rows = self.projector.rows(&self.embd, chunk)?;
            self.step.note_dormant_tokens(cursor, chunk)?;
            self.step.prefill(&rows, cursor)?;
            cursor = cursor.saturating_add(chunk.len());
        }
        Ok(())
    }

    fn decode_to_logits(&mut self, token: u32, pos: usize) -> Result<(), EngError> {
        let row = self.projector.rows(&self.embd, &[token])?;
        self.step.note_dormant_tokens(pos, &[token])?;
        self.step.decode(&row, pos)
    }

    fn shortlist_io(&self) -> Option<ShortlistIo<'_>> {
        Some(self.step.shortlist_io())
    }
    fn step_state(
        &self,
    ) -> Option<(
        &crate::family::step::state::State,
        &crate::kernels::cuda::DeviceStream,
    )> {
        self.step.step_state_if_hot()
    }
    fn after_state_import(&mut self) {
        self.step.clear_cursor();
    }
    fn export_snapshot(&self, rows: usize) -> Result<Option<StateSnapshot>, EngError> {
        self.step.export_snapshot(rows).map(Some)
    }
    fn import_snapshot(&mut self, snap: &StateSnapshot) -> Result<(), EngError> {
        self.step.import_snapshot(snap, None)
    }
    fn import_snapshot_with_tokens(
        &mut self,
        snap: &StateSnapshot,
        tokens: Option<&[u32]>,
    ) -> Result<(), EngError> {
        self.step.import_snapshot(snap, tokens)
    }
    fn dormant_report(&self) -> Option<crate::sched::job::DormantReport> {
        self.step.dormant_production_report()
    }
    fn moe_heat_report(&self) -> Option<crate::family::mem::moe_heat::MoeHeatReport> {
        self.step.moe_heat_report()
    }
    fn moe_evict_report(&self) -> Option<crate::family::mem::moe_evict::MoeEvictReport> {
        self.step.moe_evict_report()
    }
    fn kv_transform(&self) -> crate::family::kv_format::KvTransformMeta {
        self.step.kv_transform()
    }
    fn after_decode_sync(&self) -> Result<(), EngError> {
        self.step.finish_moe_evict_mailbox_if_armed()
    }
    fwd_field!(step =>
        fn decode_token(&mut self, token: u32, pos: usize, sampler_vocab: usize) -> Result<u32, EngError>;
        fn reset(&mut self) -> Result<(), EngError>;
        fn reset_running(&mut self) -> Result<(), EngError>;
        fn put_back(&mut self, kept: &Kept) -> Result<(), EngError>;
    );
    fwd_field!(ref step =>
        fn takes_tokens(&self) -> bool;
        fn kept_bytes(&self) -> u64;
        fn keep(&self, rows: usize) -> Result<Kept, EngError>;
        fn existing_resource_ledger(&self) -> Option<Arc<ResourceLedger>>;
        fn adopt_initial_ledger(&self, ledger: &Arc<ResourceLedger>) -> ();
        fn compacted_expert_store(&self) -> Option<&crate::family::step::expert_store::CompactedExpertStore>;
    );
}

static CARD_ENGINE_BUILT: AtomicBool = AtomicBool::new(false);

fn acquire_card_guard() -> Result<SingleEngineGuard, EngError> {
    SingleEngineGuard::acquire(
        &CARD_ENGINE_BUILT,
        "engine config: the card step of this lineage builds one engine per process: its weights are leaked for the process lifetime; configure a single entry served by it and restart the process to reload",
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The flag belongs to this test alone: the other tests of the crate do not start the card
    /// engine, and the store puts it back for the rest of the run.
    #[test]
    fn a_committed_guard_keeps_the_flag_and_an_uncommitted_one_releases_it() {
        use std::sync::atomic::Ordering;
        assert!(!CARD_ENGINE_BUILT.load(Ordering::Acquire));
        let uncommitted = acquire_card_guard().expect("the first build takes the flag");
        let refused = acquire_card_guard().expect_err("a second build in one process");
        assert!(
            refused.describe().contains("one engine per process"),
            "{refused:?}"
        );
        drop(uncommitted);
        assert!(!CARD_ENGINE_BUILT.load(Ordering::Acquire));

        let mut committed = acquire_card_guard().expect("the flag was released");
        committed.commit();
        drop(committed);
        assert!(CARD_ENGINE_BUILT.load(Ordering::Acquire));
        CARD_ENGINE_BUILT.store(false, Ordering::Release);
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
