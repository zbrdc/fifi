//! Serves a model of the lineage from the card step: a stepper over [`LoopStep`] for the shared
//! serial decode session. The file's header says which model it is; the layer list, the device
//! load and the step follow from that, so every model of the lineage starts here.
//!
//! The engine thread builds everything CUDA inside the worker's `make`. A request's prompt rows
//! take the prefill in pieces of up to [`PREFILL_ROWS`] rows; the pending token and every drawn
//! token take one decode step, and the head's row is read back for the host sampler. The
//! embedding row is gathered on the host: the table is not part of the device load.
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
    LoopPart, LoopPrefixPath, LoopStep, PREFILL_ROWS, Routing, looped,
    step_pooled_sessions_from_env,
};
use crate::EngError;
use crate::family::{
    decode_step::run_report::prefix_lookup,
    engine_announce::{bounded_context, spawn_planned_engine},
    executor::{EitherExecutor, ExecutorOps, GenerationState, SerialDecode},
    kv_disk::{DiskOwner, DiskParts, HostStoreDisk, PUMP_EMIT_BYTES},
    pooled_sessions::{PartHost, PooledSessions},
    project::Projector,
    project::cuda::{BorrowedLoader, CudaWeights, served_admission},
    qwen::recipe::{Model, ROUTED_EXPERTS, layers, routed_experts, tensors},
    qwen::sensenova::RopePlan,
    sampler::Sampler,
    session::{
        DecodeSession, Kept, Limits, PrefixStore, SaveKind, StoreLimits, TokenStepper,
        shadow_block_lcp_enabled,
    },
    session_park::{AnchorKind, SessionParkStore, SessionParkTelemetry, SingleEngineGuard},
    step::state::{SnapshotShape, StateSnapshot},
    step::state_disk::{DiskPlan, StateFamily, TIER_LABEL},
    step::stepper::{DeviceStep, DeviceStepper, ShortlistIo},
};
use crate::kernels::cuda::CudaContext;
use crate::sched::{
    job::{PrefixReport, PrefixTier},
    worker::{Engine, ReadyNote},
};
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
    BorrowedLoader::load_native_dense(ctx, file, &tensors(&model_layers), &dense)
}

/// Like [`load_model`], omitting 3D routed expert stacks (`Forward::Routed::stacks`) when they are
/// owned by a mutable [`crate::family::step::expert_store::CompactedExpertStore`] (`FIFI_MOE_EVICT=1`).
fn load_model_without_routed(
    ctx: &Rc<CudaContext>,
    file: &GgufWeights,
    model: &Model,
) -> Result<CudaWeights, EngError> {
    let (model_layers, _) = layers(&model.visits, model.blocks);
    let dense = crate::family::step::recipe::dense_tensors(&model_layers, Some("output.weight"));
    let routed_stacks: std::collections::HashSet<&str> = model_layers
        .iter()
        .filter_map(|layer| match &layer.forward {
            crate::family::step::recipe::Forward::Routed(names) => Some(names.stacks.iter()),
            _ => None,
        })
        .flatten()
        .map(String::as_str)
        .collect();
    let names: Vec<String> = tensors(&model_layers)
        .into_iter()
        .filter(|name| !routed_stacks.contains(name.as_str()))
        .collect();
    BorrowedLoader::load_native_dense(ctx, file, &names, &dense)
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
) -> Result<(Rc<CudaContext>, Arc<GgufWeights>, Model, LoopStep<'static>), EngError> {
    let profile_on = std::env::var("FIFI_LOAD_PROFILE").as_deref() == Ok("1");
    let t_start = Instant::now();
    let evict_cfg = crate::family::mem::moe_evict::MoeEvictConfig::from_env()?;
    let t_ctx = Instant::now();
    let ctx = Rc::new(CudaContext::with_admission(&served_admission())?);
    let cuda_ctx_ms = t_ctx.elapsed().as_secs_f64() * 1e3;
    let t_open = Instant::now();
    let gguf = Arc::new(GgufWeights::open_any_type(file, limits, None)?);
    let (model, routing) = model_of(&gguf)?;
    let gguf_open_ms = t_open.elapsed().as_secs_f64() * 1e3;
    let t_weights = Instant::now();
    let (loaded, mut expert_store) = if evict_cfg.enabled
        && !dflash2
        && let Some((experts, used)) = model.experts
    {
        let loaded = load_model_without_routed(&ctx, &gguf, &model)?;
        let (model_layers, _) = layers(&model.visits, model.blocks);
        let moe_dims = crate::family::step::moe::Dims {
            hidden: model.shape.hidden,
            inner: model.shape.feed_forward,
            experts,
            used,
            gated_shared: true,
        };
        let kv_per_cell = LoopStep::kv_bytes_per_cell_for(&model);
        let store = crate::family::step::expert_store::CompactedExpertStore::from_gguf(
            &ctx,
            Arc::clone(&gguf),
            Some(file),
            &model_layers,
            moe_dims,
            PREFILL_ROWS,
            kv_per_cell,
            evict_cfg,
        )?;
        eprintln!(
            "{} cuda: moe_evict armed (FIFI_MOE_EVICT=1, layers={}, decode_budget={:.0} us/tok, prefill_budget={} MiB/1K, max_pct={}%, max_layers_pct={}%)",
            model.family,
            store.routed_layer_count(),
            evict_cfg.decode_reload_budget_us_per_token,
            evict_cfg.prefill_pcie_budget_bytes_per_k_tokens >> 20,
            evict_cfg.max_evict_pct,
            evict_cfg.max_evicted_layers_pct,
        );
        (loaded, Some(store))
    } else {
        (load_model(&ctx, &gguf, &model)?, None)
    };
    guard.commit();
    let weights_upload_ms = t_weights.elapsed().as_secs_f64() * 1e3;
    let t_step = Instant::now();
    let loaded: &'static CudaWeights = Box::leak(Box::new(loaded));
    let table = (!dflash2)
        .then(|| gguf.header().tensor("token_embd.weight"))
        .flatten()
        .filter(|t| crate::kernels::cuda::resident::embed::EmbedTable::gathers(t.ggml_type()))
        .map_or(0, |t| t.byte_len());
    let dev_mem = crate::family::mem::DEVICE;
    let base_free = dev_mem
        .runtime_overhead_floor
        .max(dev_mem.embedding_table_reserve)
        .checked_add(if dflash2 { 2 << 30 } else { 0 })
        .ok_or_else(|| EngError::MemoryPlan(format!("{}: base reserve overflow", model.family)))?;
    let keep_with_table = base_free.checked_add(table).ok_or_else(|| {
        EngError::MemoryPlan(format!(
            "{}: startup reserve overflow ({base_free} + {table})",
            model.family
        ))
    })?;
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
    ) {
        Ok(step) => step,
        Err(EngError::MemoryPlan(_)) if table > 0 => LoopStep::open_planned_with_experts(
            Rc::clone(&ctx),
            loaded,
            &model,
            routing,
            trained,
            requested,
            dev_mem.runtime_overhead_floor,
            sessions,
            exact_sessions,
            &mut expert_store,
        )?,
        Err(error) => return Err(error),
    };
    step.configure_dormant_identity(gguf.header(), true)?;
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
    if let Some(seqs) = pooled_seqs {
        return spawn_planned_engine(PREFILL_ROWS, ready_note, "the card", move |_, announce| {
            let began = Instant::now();
            let (_ctx, gguf, model, step) = load_card_step(
                &file,
                limits,
                effective_trained,
                requested,
                false,
                seqs,
                !allow_single,
                &mut guard,
            )?;
            let rows = step.cache_rows();
            let funded = step.funded_sessions().unwrap_or(seqs);
            let kv_fmt = step.kv_format_label();
            let gqa_group = model.shape.heads_q / model.shape.heads_kv.max(1);
            let head_dim = model.shape.head_dim;
            let t_card = Instant::now();
            let park = step.open_session_park()?;
            let session_reserve = step.pooled_session_reserve(funded)?;
            let card = CardStep::new_with_reserve(step, &gguf, &model, session_reserve)?;
            let card_step_ms = t_card.elapsed().as_secs_f64() * 1e3;
            let batched = card.device().step.can_batch_window();
            let shape = card.device().step.snapshot_shape();
            let mut host = CardHost {
                stepper: card,
                eos: Arc::from(eos),
                sampler_vocab,
                prefill_piece: PREFILL_ROWS,
                prefix: PrefixStore::with_limits(prefix_limits).with_recent_longer_protection(),
                prefix_lookup: PrefixReport::default(),
                shape,
                disk: None,
                prefix_tier: PrefixTier::default(),
                park,
                active_h2d: None,
            };
            let t_disk = Instant::now();
            if let Some(plan) = &disk {
                host.open_disk(plan, &model.rope);
            }
            let kv_disk_open_ms = t_disk.elapsed().as_secs_f64() * 1e3;
            let t_pool = Instant::now();
            let (pooled, session) =
                PooledSessions::new(host, DecodeSession::default(), funded, allow_single)?;
            let pooled_init_ms = t_pool.elapsed().as_secs_f64() * 1e3;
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
            announce(u32::try_from(rows).unwrap_or(u32::MAX));
            eprintln!(
                "{} cuda: ready in {:.1} s; kv={kv_fmt} gqa_group={gqa_group} head_dim={head_dim}; pooled card step (up to {admitted_seqs} sessions, batched_window={batched}, prefix_store={}/{}) serves {rows} positions",
                model.family,
                began.elapsed().as_secs_f64(),
                prefix_limits.roots,
                prefix_limits.entries,
            );
            Ok((pooled, session))
        });
    }
    spawn_planned_engine(PREFILL_ROWS, ready_note, "the card", move |_, announce| {
        let began = Instant::now();
        let (ctx, gguf, model, mut step) = load_card_step(
            &file,
            limits,
            effective_trained,
            requested,
            dflash2.is_some(),
            1,
            true,
            &mut guard,
        )?;
        let rows = step.cache_rows();
        let kv_fmt = step.kv_format_label();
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
                        PREFILL_ROWS,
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
                "{} cuda: ready in {:.1} s; kv={kv_fmt} gqa_group={gqa_group} head_dim={head_dim}; DFlash2 opt-in (k={active_k}, adaptive={}, tap={:?}{prefix_line}) serves {rows} positions",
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
                    PREFILL_ROWS,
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
            "{} cuda: ready in {:.1} s; kv={kv_fmt} gqa_group={gqa_group} head_dim={head_dim}; the card step ({prefix_line}) serves {rows} positions",
            model.family,
            began.elapsed().as_secs_f64()
        );
        Ok((EitherExecutor::Plain(plain), session))
    })
}

/// Multi-session [`PartHost`] adapter around [`CardStep`].
struct CardHost {
    stepper: CardStep,
    eos: Arc<[u32]>,
    sampler_vocab: usize,
    prefill_piece: usize,
    prefix: PrefixStore<StateSnapshot, LoopPrefixPath>,
    prefix_lookup: PrefixReport,
    shape: SnapshotShape,
    disk: Option<HostStoreDisk>,
    prefix_tier: PrefixTier,
    park: Option<SessionParkStore>,
    active_h2d: Option<crate::family::step::state::AsyncSnapshotImport>,
}

macro_rules! fwd_field {
    ($field:ident => $(fn $name:ident(&mut self $(, $arg:ident : $ty:ty)*) -> $ret:ty;)*) => {
        $(fn $name(&mut self $(, $arg: $ty)*) -> $ret { self.$field.$name($($arg),*) })*
    };
    (ref $field:ident => $(fn $name:ident(&self $(, $arg:ident : $ty:ty)*) -> $ret:ty;)*) => {
        $(fn $name(&self $(, $arg: $ty)*) -> $ret { self.$field.$name($($arg),*) })*
    };
    (step_ref => $(fn $name:ident(&self $(, $arg:ident : $ty:ty)*) -> $ret:ty => $target:ident;)*) => {
        $(fn $name(&self $(, $arg: $ty)*) -> $ret { self.stepper.device().step.$target($($arg),*) })*
    };
    (step_mut => $(fn $name:ident(&mut self $(, $arg:ident : $ty:ty)*) -> $ret:ty => $target:ident;)*) => {
        $(fn $name(&mut self $(, $arg: $ty)*) -> $ret { self.stepper.device_mut().step.$target($($arg),*) })*
    };
}

impl CardHost {
    fn open_disk(&mut self, plan: &DiskPlan, rope: &RopePlan) {
        let step = &self.stepper.device().step;
        self.disk = crate::family::session_park::open_card_disk(
            self.prefix.limits(),
            &plan.identity,
            step.dormant_recall(),
            &self.shape,
            &plan.resolved,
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
        );
        self.log_host_budget();
    }

    fn step(&self) -> &LoopStep<'static> {
        &self.stepper.device().step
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
}

impl DiskOwner for CardHost {
    type Snapshot = StateSnapshot;
    type Path = LoopPrefixPath;
    type Family<'a> = StateFamily<'a, LoopPrefixPath>;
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
    ) -> Option<DiskParts<'_, StateFamily<'_, LoopPrefixPath>>> {
        let longest = self.stepper.device().step.ceiling_cells();
        let disk = self.disk.as_mut()?;
        Some(DiskParts {
            disk,
            family: StateFamily::new(&self.shape, longest),
            store: &mut self.prefix,
        })
    }
    fn restore_path(&self) -> LoopPrefixPath {
        self.stepper.device().step.prefix_path()
    }
}

impl TokenStepper for CardHost {
    const OPERATION: &'static str = <CardStep as TokenStepper>::OPERATION;
    fwd_field!(stepper =>
        fn feed(&mut self, token: u32) -> Result<(), EngError>;
        fn feed_rows(&mut self, tokens: &[u32]) -> Result<(), EngError>;
        fn logits(&mut self, token: u32) -> Result<Vec<f32>, EngError>;
        fn next_token(&mut self, token: u32, sampler: &mut Sampler, sampler_vocab: usize) -> Result<u32, EngError>;
        fn reset(&mut self) -> Result<(), EngError>;
        fn keep(&mut self) -> Result<Kept, EngError>;
        fn put_back(&mut self, kept: &Kept) -> Result<(), EngError>;
    );
    fwd_field!(ref stepper =>
        fn fed(&self) -> usize;
        fn kept_bytes(&self) -> Option<u64>;
        fn kept_generation(&self) -> u64;
    );
}

impl CardHost {
    fn has_prefix(&self) -> bool {
        let l = self.prefix.limits();
        l.entries > 0 || l.roots > 0
    }
}

impl ExecutorOps for CardHost {
    type Session = DecodeSession;

    fn check_prompt(&self, prompt_tokens: usize) -> Result<(), EngError> {
        crate::family::session::check_prompt(
            prompt_tokens,
            self.stepper.device().step.ceiling_cells(),
        )
    }

    fn history<'s>(&self, st: &'s DecodeSession) -> &'s [u32] {
        st.history()
    }
    fn reset(&mut self, st: &mut DecodeSession) -> Result<(), EngError> {
        st.reset(self)
    }
    fn prefill(&mut self, st: &mut DecodeSession, toks: &[u32]) -> Result<(), EngError> {
        st.prefill(self, toks, self.stepper.device().step.cache_rows())
    }
    fn prefill_piece(&self) -> Option<usize> {
        Some(self.prefill_piece)
    }

    fn decode(
        &mut self,
        st: &mut DecodeSession,
        generation: &mut GenerationState,
    ) -> Result<crate::tokenizer::DecodeBatch, EngError> {
        let eos = Arc::clone(&self.eos);
        let limits = Limits {
            eos: &eos,
            sampler_vocab: self.sampler_vocab,
            context_limit: self.stepper.device().step.cache_rows(),
        };
        st.decode(self, generation, &limits)
    }

    fn boundary(&mut self, _st: &mut DecodeSession) {}

    fn prefix_limits(&self) -> StoreLimits {
        self.prefix.limits()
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

    fn prefix_catalog(&self) -> Vec<crate::sched::slo::PrefixCatalogEntry> {
        let mut out = if self.has_prefix() {
            let mut entries = self
                .prefix
                .catalog_for_path_with_bytes(&self.stepper.device().step.prefix_path(), |snap| {
                    (None, snap.payload_bytes())
                });
            if let Some(disk) = &self.disk {
                // Advertise only validated, namespace-matched disk entries that fit this load's
                // session ceiling and are not already resident in host RAM. `restore_ms_hint`
                // carries calibrated wall NVMe+landing time; `restore_bytes` lets SloTracker add
                // calibrated solo or concurrent-paced H2D transfer time at admission time.
                let max_positions = self.stepper.device().step.ceiling_cells();
                for (key, bytes) in disk.verified_catalog_entries(max_positions) {
                    if entries.iter().any(|ram| ram.key.as_ref() == key.as_ref()) {
                        continue;
                    }
                    let nvme_ms = disk.estimate_read_ms(bytes);
                    entries.push(crate::sched::slo::PrefixCatalogEntry {
                        key,
                        pinned: false,
                        restore_ms_hint: Some(nvme_ms),
                        restore_bytes: bytes,
                    });
                }
            }
            entries
        } else {
            Vec::new()
        };
        crate::family::session_park::merge_park_catalog(&mut out, self.park.as_ref());
        out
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
            "qwen_cuda_prefix",
            "cannot save prefix from a failed card session",
        )?;
        let fed = self.stepper.fed();
        let path = self.step().prefix_path();
        let bytes = self.step().snapshot_bytes(fed)?;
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
                    "qwen cuda: prefix save skipped ({fed} positions, {bytes} B): {}",
                    err.describe()
                );
                return Err(err);
            }
            self.step().export_snapshot(fed)
        });
        if matches!(saved, Ok(false))
            && !logged_refusal
            && let Some(spare) = live_spare
        {
            // The store refused before the guard ran. Above the whole budget the snapshot alone
            // is too large; below it the entries the store may retire cannot make room.
            let why = if (bytes as u64) > live_budget {
                ""
            } else {
                "; the entries it may retire cannot make room"
            };
            eprintln!(
                "qwen cuda: prefix save skipped ({fed} positions, {bytes} B): live budget {live_budget} B ({held_bytes} B held + {spare} B spare){why}"
            );
        }
        self.prefix = slot;
        if matches!(saved, Ok(true)) {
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
        let path = self.step().prefix_path();
        let mut slot = std::mem::take(&mut self.prefix);
        let covered = st.restore_prefix(&mut slot, prompt, path, |saved| {
            let fed = saved.fed();
            self.stepper
                .device_mut()
                .step
                .import_snapshot(saved, prompt.get(..fed))?;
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

    /// Whether the disk tier has saves the engine thread should advance while it waits.
    fn background_pending(&self) -> bool {
        DiskOwner::disk_pending(self)
    }

    /// Copies a bounded part of the pending saves to the writer: a few MiB per call, which the
    /// pooled worker makes between ticks and while idle.
    fn background_step(&mut self) {
        self.pump_disk(PUMP_EMIT_BYTES);
    }

    /// A graceful stop: writes the tips that exist only in memory, within the tier's bound.
    fn background_drain(&mut self) {
        if let Some(disk) = self.disk.as_mut() {
            disk.cancel_async_promote();
        }
        self.drain_disk();
    }

    fn has_disk_tier(&self) -> bool {
        self.disk.is_some()
    }

    fn start_async_disk_promote(
        &mut self,
        prompt: &[u32],
        _tip: Option<usize>,
        cancel: Arc<AtomicBool>,
    ) -> crate::family::executor::AsyncDiskPromoteStart {
        use crate::family::kv_disk::AsyncDiskOwner;
        if !self.has_prefix() {
            return crate::family::executor::AsyncDiskPromoteStart::NotNeeded;
        }
        self.start_async_disk_promote_owner((), prompt, cancel)
    }

    fn poll_async_disk_promotes(&mut self) -> Vec<(u64, bool)> {
        use crate::family::kv_disk::AsyncDiskOwner;
        self.poll_async_disk_promotes_owner(())
    }

    fn cancel_async_disk_promote_id(&mut self, id: u64) {
        use crate::family::kv_disk::AsyncDiskOwner;
        self.cancel_async_disk_promote_owner(Some(id));
    }

    fn cancel_async_disk_promote(&mut self) {
        use crate::family::kv_disk::AsyncDiskOwner;
        self.cancel_async_disk_promote_owner(None);
    }

    fn dormant_report(&self) -> Option<crate::sched::job::DormantReport> {
        self.stepper.device().step.dormant_production_report()
    }

    fn moe_heat_report(&self) -> Option<crate::family::mem::moe_heat::MoeHeatReport> {
        self.stepper.device().step.moe_heat_report()
    }

    fn moe_evict_report(&self) -> Option<crate::family::mem::moe_evict::MoeEvictReport> {
        self.stepper.device().step.moe_evict_report()
    }
}

impl PartHost for CardHost {
    type Part = LoopPart;
    const LABEL: &'static str = "qwen cuda";
    fwd_field!(step_ref =>
        fn check_sessions(&self) -> Result<(), EngError> => check_sessions;
        fn funded_sessions(&self) -> Option<usize> => funded_sessions;
        fn context_cells(&self) -> usize => cache_rows;
        fn ceiling_cells(&self) -> usize => ceiling_cells;
        fn trained_ceiling_cells(&self) -> usize => trained_ceiling_cells;
        fn part_bytes_at(&self, cells: usize) -> u64 => part_bytes_at;
        fn free_device_bytes(&self) -> Option<u64> => free_device_bytes;
        fn embedding_rows(&self) -> usize => vocab;
        fn batched(&self) -> bool => can_batch_window;
        fn moe_evict_reclaimable(&self) -> (usize, u64) => moe_evict_reclaimable;
        fn has_evicted_experts(&self) -> bool => has_evicted_experts;
        fn moe_evict_staging_bytes(&self) -> u64 => moe_evict_staging_bytes;
        fn would_reclaim_for_demand(&self, deficit_bytes: u64, prefill_active: bool) -> bool => would_reclaim_for_demand;
        fn would_restore_on_slack(&self, slack_bytes: u64, prefill_active: bool) -> bool => would_restore_on_slack;
    );
    fwd_field!(step_mut =>
        fn new_part(&mut self, cells: usize) -> Result<Self::Part, EngError> => new_part;
        fn sync_for_reclaim(&mut self) -> Result<(), EngError> => sync_for_reclaim;
        fn reclaim_experts_for_demand(&mut self, deficit_bytes: u64, pool_free_cells: usize, prefill_active: bool) -> Result<((usize, u64), Option<EngError>), EngError> => reclaim_experts_for_demand;
        fn restore_experts_on_slack(&mut self, slack_bytes: u64, prefill_active: bool) -> Result<((usize, u64), Option<EngError>), EngError> => restore_experts_on_slack;
    );

    fn invalidate_part_graphs(part: &mut Self::Part) {
        part.invalidate_graphs();
    }

    fn swap_part(&mut self, part: &mut Self::Part) {
        self.stepper
            .swap_part_cursor(&mut part.fed, &mut part.failed);
        self.stepper.device_mut().step.swap_part(part);
    }

    fn grow_part(&mut self, part: &mut Self::Part, cells: usize) -> Result<(), EngError> {
        self.stepper.device_mut().step.grow_part(part, cells)
    }

    fn part_cells(part: &Self::Part) -> usize {
        part.cells()
    }

    fn part_fed(part: &Self::Part) -> usize {
        part.fed()
    }

    fn eos_ids(&self) -> Arc<[u32]> {
        Arc::clone(&self.eos)
    }

    fn sampler_vocab(&self) -> usize {
        self.sampler_vocab
    }

    fn step_parts_drawn(
        &mut self,
        parts: &mut [&mut Self::Part],
        tokens: &[u32],
        samplers: &[&Sampler],
    ) -> Result<Vec<u32>, EngError> {
        let vocab = self.sampler_vocab;
        let dev = self.stepper.device_mut();
        let (embd, proj) = (&dev.embd, &mut dev.projector);
        dev.step
            .step_parts_drawn(parts, tokens, samplers, vocab, |toks| proj.rows(embd, toks))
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
        self.require_healthy("qwen_cuda_park", "cannot save anchor on failed card")?;
        match self.park.as_mut() {
            Some(park) if self.stepper.fed() + 1 == key.len() => self
                .stepper
                .device()
                .step
                .park_save_anchor(park, key, kind, cancel),
            _ => Ok(false),
        }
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
        let n = self
            .stepper
            .device_mut()
            .step
            .park_restore_anchor(park, prompt, limit)
            .inspect_err(|_| {
                let _ = self.stepper.reset();
            })?;
        if n > 0 {
            self.stepper.set_restored_pos(n - 1);
            st.apply_restored_prefix(&prompt[..n]);
        }
        Ok(n)
    }

    fn prefix_store_match_len(&self, prompt: &[u32]) -> usize {
        self.prefix
            .longest_candidate_len(prompt, &self.stepper.device().step.prefix_path())
            .unwrap_or(0)
    }

    fn disk_match_len(&self, prompt: &[u32]) -> usize {
        self.disk
            .as_ref()
            .map_or(0, |d| d.longest_disk_candidate_len(prompt))
    }

    fn session_park_telemetry(&self) -> Option<&Arc<SessionParkTelemetry>> {
        self.park.as_ref().map(SessionParkStore::telemetry_arc)
    }

    fn begin_part_h2d_restore(
        &mut self,
        part: &mut LoopPart,
        st: &mut DecodeSession,
        prompt: &[u32],
    ) -> Result<Option<usize>, EngError> {
        if !crate::family::executor::async_disk_promote_enabled()
            || !self.has_prefix()
            || self.active_h2d.is_some()
        {
            return Ok(None);
        }
        if !self.stepper.device().step.ensure_async_h2d_ready()? {
            return Ok(None);
        }
        self.prefix.set_shadow_enabled(shadow_block_lcp_enabled());
        let path = self.step().prefix_path();
        let mut slot = std::mem::take(&mut self.prefix);
        let mut started: Option<crate::family::step::state::AsyncSnapshotImport> = None;
        let covered = st.restore_prefix(&mut slot, prompt, path, |saved| {
            let imp = self
                .stepper
                .device()
                .step
                .begin_part_h2d_restore(part, saved)?;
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
        part: &mut LoopPart,
        max_chunks: usize,
        blocking: bool,
    ) -> Result<bool, EngError> {
        let Some(mut imp) = self.active_h2d.take() else {
            return Ok(true);
        };
        let done = self
            .stepper
            .device()
            .step
            .step_part_h2d_restore(part, &mut imp, max_chunks, blocking)?;
        if !done {
            self.active_h2d = Some(imp);
        }
        Ok(done)
    }

    fn abort_part_h2d_restore(&mut self, part: &mut LoopPart, st: &mut DecodeSession) {
        if let Some(mut imp) = self.active_h2d.take() {
            self.stepper
                .device()
                .step
                .abort_part_h2d_restore(part, &mut imp);
        }
        *st = DecodeSession::default();
    }
}

/// The model side of one session: the card step over the leaked load and the file's embedding
/// table (it feeds the rows from the host when no device table is resident).
pub(crate) struct CardDevice {
    step: LoopStep<'static>,
    embd: crate::family::project::gguf::GgufMatrix,
    projector: crate::family::project::gguf::GgufProjector,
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
        Self::new_with_reserve(step, file, model, 0)
    }

    pub(crate) fn new_with_reserve(
        mut step: LoopStep<'static>,
        file: &Arc<GgufWeights>,
        model: &Model,
        extra_reserve: u64,
    ) -> Result<Self, EngError> {
        let (vocab, hidden) = (model.shape.vocab, model.shape.hidden);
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
        Ok(DeviceStepper::over(CardDevice {
            step,
            embd: crate::family::project::gguf::GgufMatrix::new(
                file.header(),
                "token_embd.weight",
                vocab,
                hidden,
            )?,
            projector: crate::family::project::gguf::GgufProjector::new(Arc::clone(file)),
        }))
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

impl DeviceStep for CardDevice {
    const OPERATION: &'static str = "lineage_logits";

    fn feed_rows(&mut self, tokens: &[u32], pos: usize) -> Result<(), EngError> {
        let mut cursor = pos;
        for chunk in tokens.chunks(PREFILL_ROWS) {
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
    fn dormant_report(&self) -> Option<crate::sched::job::DormantReport> {
        self.step.dormant_production_report()
    }
    fn moe_heat_report(&self) -> Option<crate::family::mem::moe_heat::MoeHeatReport> {
        self.step.moe_heat_report()
    }
    fn moe_evict_report(&self) -> Option<crate::family::mem::moe_evict::MoeEvictReport> {
        self.step.moe_evict_report()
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
}
