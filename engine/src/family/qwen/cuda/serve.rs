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
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    time::Instant,
};

use super::step::{
    LoopPart, LoopPrefixPath, LoopStep, PREFILL_ROWS, Routing, looped,
    step_pooled_sessions_from_env,
};
use crate::EngError;
use crate::family::decode_step::run_report::prefix_lookup;
use crate::family::engine_announce::{bounded_context, spawn_planned_engine};
use crate::family::executor::{EitherExecutor, ExecutorOps, GenerationState, SerialDecode};
use crate::family::kv_disk::{DiskOwner, DiskParts, HostStoreDisk, PUMP_EMIT_BYTES, Resolved};
use crate::family::mem::DEVICE;
use crate::family::pooled_sessions::{PartHost, PooledSessions};
use crate::family::project::Projector;
use crate::family::project::cuda::{
    BorrowedLoader, CudaWeights, LoadOptions, WeightLayout, served_admission,
};
use crate::family::project::gguf::{GgufMatrix, GgufProjector};
use crate::family::qwen::recipe::{Model, ROUTED_EXPERTS, layers, routed_experts, tensors};
use crate::family::qwen::sensenova::RopePlan;
use crate::family::qwen::sensenova::weights::LoopWeights;
use crate::family::sampler::Sampler;
use crate::family::session::{
    DecodeSession, Kept, Limits, PrefixIdentity, PrefixStore, SaveKind, StoreLimits, TokenStepper,
    check_prompt, shadow_block_lcp_enabled,
};
use crate::family::step::spec_host::{Dflash2ServeOptions, open_dflash2_executor};
use crate::family::step::state::{SnapshotShape, StateSnapshot};
use crate::family::step::state_disk::{self, StateFamily, TIER_LABEL};
use crate::family::step::stepper::{DeviceStep, DeviceStepper, ShortlistIo, serial_reuse_limits};
use crate::family::step::tail::device_table;
use crate::kernels::cuda::CudaContext;
use crate::kernels::cuda::resident::embed::EmbedTable;
use crate::sched::job::{PrefixReport, PrefixTier};
use crate::sched::worker::{Engine, ReadyNote};
use crate::tokenizer::DecodeBatch;
use crate::weights::{GgufLimits, GgufWeights, MetaValue};

/// The model of the lineage a file holds and the routing of its two-stream range: the
/// routed-expert model by its architecture name, the looped model otherwise (its own reader
/// refuses a header that is neither).
pub(crate) fn model_of(file: &Arc<GgufWeights>) -> Result<(Model, Routing), EngError> {
    let routed = MetaValue::String(ROUTED_EXPERTS.to_owned());
    if file.header().meta("general.architecture") == Some(&routed) {
        // One residual stream: the routing of a two-stream range is unused.
        let routing = Routing {
            pre_scale: 1.0,
            iterations: 1,
            fixed_identity: true,
        };
        return Ok((routed_experts(file.header())?, routing));
    }
    let host = LoopWeights::open(Arc::clone(file))?;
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
    let (names, dense) = (
        tensors(&model_layers),
        crate::family::step::recipe::dense_tensors(&model_layers, Some("output.weight")),
    );
    let refs: Vec<&str> = names.iter().map(String::as_str).collect();
    let dense_refs: Vec<&str> = dense.iter().map(String::as_str).collect();
    let opts = LoadOptions {
        layout: WeightLayout::Native,
        ..LoadOptions::default()
    };
    BorrowedLoader::new(ctx)?.load_sliced_dense(file, &refs, &dense_refs, opts, &[], 0)
}

#[allow(clippy::too_many_arguments)]
fn load_card_step(
    file: &std::path::Path,
    limits: GgufLimits,
    effective_trained: u32,
    requested: Option<usize>,
    dflash2: bool,
    guard: &mut BuildGuard,
) -> Result<(Rc<CudaContext>, Arc<GgufWeights>, Model, LoopStep<'static>), EngError> {
    let ctx = Rc::new(CudaContext::with_admission(&served_admission())?);
    let gguf = Arc::new(GgufWeights::open_any_type(file, limits, None)?);
    let (model, routing) = model_of(&gguf)?;
    let planned_trained = (effective_trained as usize).min(model.shape.context);
    let loaded = load_model(&ctx, &gguf, &model)?;
    // Past this point the load is the process's: see the module note.
    guard.commit();
    let loaded: &'static CudaWeights = Box::leak(Box::new(loaded));
    // What the step still takes after its cache is sized: the embedding table of the
    // token tail (when the device gather reads its stored type) and the allocations a
    // serving process makes after it measures. If keeping room for the table leaves too
    // little cache, fall back to host embeddings rather than refusing to start.
    let table = if dflash2 {
        0
    } else {
        gguf.header()
            .tensor("token_embd.weight")
            .filter(|tensor| EmbedTable::gathers(tensor.ggml_type()))
            .map_or(0, |tensor| tensor.byte_len())
    };
    let spec_reserve: u64 = if dflash2 { 2 * 1024 * 1024 * 1024 } else { 0 };
    let base_free = DEVICE
        .runtime_overhead_floor
        .max(DEVICE.embedding_table_reserve)
        .saturating_add(spec_reserve);
    let mut step = match LoopStep::open_planned(
        Rc::clone(&ctx),
        loaded,
        &model,
        routing,
        planned_trained,
        requested,
        base_free.saturating_add(table),
    ) {
        Ok(step) => step,
        Err(EngError::MemoryPlan(_)) if table > 0 => LoopStep::open_planned(
            Rc::clone(&ctx),
            loaded,
            &model,
            routing,
            planned_trained,
            requested,
            DEVICE.runtime_overhead_floor,
        )?,
        Err(error) => return Err(error),
    };
    step.configure_dormant_identity(gguf.header(), true)?;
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
        StoreLimits {
            roots: 0,
            entries: 0,
        },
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

/// What a pooled card start needs to keep its saved prefixes on disk: the tier's directory and
/// bounds, why it is on, and the checkpoint, tokenizer and template digests its entries are named
/// by.
pub(crate) struct CardDisk {
    pub(crate) resolved: Resolved,
    pub(crate) origin: &'static str,
    pub(crate) identity: PrefixIdentity,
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
    disk: Option<CardDisk>,
) -> Result<(Engine, u32), EngError> {
    let yarn_override = crate::family::yarn_policy::env_scale_override()?;
    if yarn_override.is_some() {
        let header = crate::weights::shared_header(&file, limits.max_header_bytes)?;
        let is_routed = header.meta("general.architecture")
            == Some(&MetaValue::String(ROUTED_EXPERTS.to_owned()));
        let has_yarn = matches!(
            header.meta(&format!("{ROUTED_EXPERTS}.rope.scaling.type")),
            Some(MetaValue::String(kind)) if kind == "yarn"
        );
        if !is_routed || has_yarn {
            return Err(EngError::BadRequest(
                "FIFI_STEP_YARN_FACTOR applies only to unscaled qwen35moe checkpoints".into(),
            ));
        }
    }
    let effective_trained =
        crate::family::yarn_policy::scaled_context_ceiling(trained, yarn_override);
    bounded_context("card", context_limit, effective_trained)?;
    let dflash2 = Dflash2ServeOptions::from_env()?;
    let mut guard = BuildGuard::acquire()?;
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
                &mut guard,
            )?;
            let rows = step.cache_rows();
            let card = CardStep::new(step, &gguf, &model)?;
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
            };
            if let Some(plan) = &disk {
                host.open_disk(plan, &model.rope);
            }
            let (pooled, session) =
                PooledSessions::new(host, DecodeSession::default(), seqs, allow_single)?;
            announce(u32::try_from(rows).unwrap_or(u32::MAX));
            eprintln!(
                "{} cuda: ready in {:.1} s; pooled card step (up to {seqs} sessions, batched_window={batched}, prefix_store={}/{}) serves {rows} positions",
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
            &mut guard,
        )?;
        let rows = step.cache_rows();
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
            let head = step.head_weight();
            let visits = step.visit_count();
            let (spec, active_k) = open_dflash2_executor(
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
            announce(u32::try_from(rows).unwrap_or(u32::MAX));
            eprintln!(
                "{} cuda: ready in {:.1} s; DFlash2 opt-in (k={active_k}, adaptive={}, tap={:?}) serves {rows} positions",
                model.family,
                began.elapsed().as_secs_f64(),
                opts.adaptive,
                opts.tap_mode,
            );
            return Ok((EitherExecutor::Spec(spec), DecodeSession::default()));
        }
        let card = CardStep::new(step, &gguf, &model)?;
        announce(u32::try_from(rows).unwrap_or(u32::MAX));
        let prefix_line = match plain_reuse {
            Some(kept) => format!("prefix_store={}/{}", kept.roots, kept.entries),
            None => "prefix reuse off".to_owned(),
        };
        eprintln!(
            "{} cuda: ready in {:.1} s; the card step ({prefix_line}) serves {rows} positions",
            model.family,
            began.elapsed().as_secs_f64()
        );
        let (plain, session) = match plain_reuse {
            Some(kept) => serial_reuse_limits(card, eos, sampler_vocab, rows, PREFILL_ROWS, kept),
            None => (
                SerialDecode::new(card, eos, sampler_vocab, rows),
                DecodeSession::default(),
            ),
        };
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
    /// The parts of this step's prefix snapshots, as the disk tier lays them out.
    shape: SnapshotShape,
    /// The disk tier behind the prefix store, when it is on.
    disk: Option<HostStoreDisk>,
    /// Where the last restore came from and what a disk read cost.
    prefix_tier: PrefixTier,
}

impl CardHost {
    /// Opens the disk tier behind the prefix store, or logs why it stays off. A directory that
    /// cannot be used never fails the start.
    fn open_disk(&mut self, plan: &CardDisk, rope: &RopePlan) {
        let limits = self.prefix.limits();
        let step = &self.stepper.device().step;
        let off = if limits.entries == 0 && limits.roots == 0 {
            Some("prefix reuse is off")
        } else if !plan.identity.is_persistable() {
            Some("the load has no weights, tokenizer and template digest to name its entries")
        } else if step.dormant_recall() {
            Some("dormant KV recall keeps part of the cache outside a prefix snapshot")
        } else {
            None
        };
        if let Some(reason) = off {
            eprintln!("{TIER_LABEL}: kv disk tier off: {reason}");
            return;
        }
        let load = state_disk::load_identity(&plan.identity, &self.shape, numeric_path(step, rope));
        self.disk = HostStoreDisk::open(
            TIER_LABEL,
            &plan.resolved,
            plan.origin,
            &load,
            (limits.roots + limits.entries).max(1),
        );
        self.log_host_budget();
    }
}

/// What names the numbers a card load computes: the step's own choices, the rotary plan, whether
/// decode rows run in batched windows, the prefill GEMM routes and the kernel switches of this
/// process. Two loads that differ in any of them never read each other's entries.
fn numeric_path(step: &LoopStep<'_>, rope: &RopePlan) -> String {
    format!(
        "card step: {}; rope {rope:?}; batched window {}; prefill float gemm tf32 {}; prefill codebook gemm_q {}; {}",
        step.numeric_path(),
        step.can_batch_window(),
        crate::kernels::cuda::resident::dense_gemv::fp_tc_enabled(),
        crate::kernels::cuda::prefill::gemm_q::codebook_prefill_enabled(),
        crate::kernels::cuda::numeric_switches(),
    )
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
        // The most positions any session can reach, not the cells of the part in the step now:
        // a write or a stop runs while another session's (shorter) part is resident.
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

    fn feed(&mut self, token: u32) -> Result<(), EngError> {
        self.stepper.feed(token)
    }

    fn feed_rows(&mut self, tokens: &[u32]) -> Result<(), EngError> {
        self.stepper.feed_rows(tokens)
    }

    fn logits(&mut self, token: u32) -> Result<Vec<f32>, EngError> {
        self.stepper.logits(token)
    }

    fn next_token(
        &mut self,
        token: u32,
        sampler: &mut Sampler,
        sampler_vocab: usize,
    ) -> Result<u32, EngError> {
        self.stepper.next_token(token, sampler, sampler_vocab)
    }

    fn fed(&self) -> usize {
        self.stepper.fed()
    }

    fn reset(&mut self) -> Result<(), EngError> {
        self.stepper.reset()
    }

    fn kept_bytes(&self) -> Option<u64> {
        self.stepper.kept_bytes()
    }

    fn keep(&mut self) -> Result<Kept, EngError> {
        self.stepper.keep()
    }

    fn put_back(&mut self, kept: &Kept) -> Result<(), EngError> {
        self.stepper.put_back(kept)
    }

    fn kept_generation(&self) -> u64 {
        self.stepper.kept_generation()
    }
}

impl ExecutorOps for CardHost {
    type Session = DecodeSession;

    fn check_prompt(&self, prompt_tokens: usize) -> Result<(), EngError> {
        check_prompt(prompt_tokens, self.stepper.device().step.ceiling_cells())
    }

    fn history<'s>(&self, st: &'s DecodeSession) -> &'s [u32] {
        st.history()
    }

    fn reset(&mut self, st: &mut DecodeSession) -> Result<(), EngError> {
        st.reset(self)
    }

    fn prefill(&mut self, st: &mut DecodeSession, toks: &[u32]) -> Result<(), EngError> {
        let context_limit = self.stepper.device().step.cache_rows();
        st.prefill(self, toks, context_limit)
    }

    fn prefill_piece(&self) -> Option<usize> {
        Some(self.prefill_piece)
    }

    fn decode(
        &mut self,
        st: &mut DecodeSession,
        generation: &mut GenerationState,
    ) -> Result<DecodeBatch, EngError> {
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
        let limits = self.prefix.limits();
        (limits.entries > 0 || limits.roots > 0).then(|| PrefixReport {
            entries: u32::try_from(
                self.prefix
                    .entries_len()
                    .saturating_add(self.prefix.roots_len()),
            )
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
        let limits = self.prefix.limits();
        if limits.entries == 0 && limits.roots == 0 {
            return Vec::new();
        }
        let path = self.stepper.device().step.prefix_path();
        self.prefix.catalog_for_path(&path, |_| None)
    }

    fn save_prefix(
        &mut self,
        st: &DecodeSession,
        key: &[u32],
        kind: SaveKind,
    ) -> Result<bool, EngError> {
        let limits = self.prefix.limits();
        if limits.entries == 0 && limits.roots == 0 {
            return Ok(false);
        }
        if self.stepper.is_failed() {
            return Err(EngError::Backend {
                operation: "qwen_cuda_prefix",
                message: "cannot save prefix from a failed card session".into(),
            });
        }
        let fed = self.stepper.fed();
        let path = self.stepper.device().step.prefix_path();
        let mut slot = std::mem::take(&mut self.prefix);
        let admit = || -> Result<bool, EngError> {
            let Ok(bytes) = self.stepper.device().step.snapshot_bytes(fed) else {
                return Ok(false);
            };
            Ok(crate::family::step::keep::admit(bytes).is_ok())
        };
        let saved = st.save_prefix_if(&mut slot, key, path, fed, kind, Some(&admit), || {
            self.stepper.device().step.export_snapshot(fed)
        });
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
        let limits = self.prefix.limits();
        if limits.entries == 0 && limits.roots == 0 {
            return Ok(0);
        }
        self.prefix.set_shadow_enabled(shadow_block_lcp_enabled());
        // The host store missed or holds a shorter prefix: the disk may hold a longer one.
        self.promote_from_disk((), prompt);
        let path = self.stepper.device().step.prefix_path();
        let mut slot = std::mem::take(&mut self.prefix);
        let covered = st.restore_prefix(&mut slot, prompt, path, |saved| {
            let fed = saved.fed();
            let restored_tokens = prompt.get(..fed);
            self.stepper
                .device_mut()
                .step
                .import_snapshot(saved, restored_tokens)?;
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

    /// A graceful stop: writes the tips that exist only in host memory, within the tier's bound.
    fn background_drain(&mut self) {
        self.drain_disk();
    }

    fn dormant_report(&self) -> Option<crate::sched::job::DormantReport> {
        self.stepper.device().step.dormant_production_report()
    }
}

impl PartHost for CardHost {
    type Part = LoopPart;
    const LABEL: &'static str = "qwen cuda";

    fn check_sessions(&self) -> Result<(), EngError> {
        self.stepper.device().step.check_sessions()
    }

    fn context_cells(&self) -> usize {
        self.stepper.device().step.cache_rows()
    }

    fn ceiling_cells(&self) -> usize {
        self.stepper.device().step.ceiling_cells()
    }

    fn new_part(&mut self, cells: usize) -> Result<Self::Part, EngError> {
        self.stepper.device().step.new_part(cells)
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

    fn part_bytes_at(&self, cells: usize) -> u64 {
        self.stepper.device().step.part_bytes_at(cells)
    }

    fn free_device_bytes(&self) -> Option<u64> {
        self.stepper.device().step.free_device_bytes()
    }

    fn finish_save(&mut self) -> Result<(), EngError> {
        Ok(())
    }

    fn discard_save(&mut self) {}

    fn eos_ids(&self) -> Arc<[u32]> {
        Arc::clone(&self.eos)
    }

    fn sampler_vocab(&self) -> usize {
        self.sampler_vocab
    }

    fn embedding_rows(&self) -> usize {
        self.stepper.device().step.vocab()
    }

    fn batched(&self) -> bool {
        self.stepper.device().step.can_batch_window()
    }

    fn step_parts_drawn(
        &mut self,
        parts: &mut [&mut Self::Part],
        tokens: &[u32],
        samplers: &[&Sampler],
    ) -> Result<Vec<u32>, EngError> {
        let vocab = self.sampler_vocab;
        let dev = self.stepper.device_mut();
        let embd = &dev.embd;
        let projector = &mut dev.projector;
        dev.step
            .step_parts_drawn(parts, tokens, samplers, vocab, |toks| {
                projector.rows(embd, toks)
            })
    }
}

/// The model side of one session: the card step over the leaked load and the file's embedding
/// table (it feeds the rows from the host when no device table is resident).
pub(crate) struct CardDevice {
    step: LoopStep<'static>,
    embd: GgufMatrix,
    projector: GgufProjector,
}

/// The served stepper of the Qwen lineage: shared position/generation/failure tracking over
/// [`CardDevice`].
pub(crate) type CardStep = DeviceStepper<CardDevice>;

impl CardStep {
    pub(crate) fn new(
        mut step: LoopStep<'static>,
        file: &Arc<GgufWeights>,
        model: &Model,
    ) -> Result<Self, EngError> {
        let (vocab, hidden) = (model.shape.vocab, model.shape.hidden);
        // With the table on the device a greedy step picks its token there and the host reads
        // eight bytes; without it the host gathers the row and reads the logits.
        if let Some(table) =
            device_table(step.context(), file, "token_embd.weight", (vocab, hidden))?
        {
            step.set_embedding(table)?;
        }
        Ok(DeviceStepper::over(CardDevice {
            step,
            embd: GgufMatrix::new(file.header(), "token_embd.weight", vocab, hidden)?,
            projector: GgufProjector::new(Arc::clone(file)),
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

    fn takes_tokens(&self) -> bool {
        self.step.takes_tokens()
    }

    fn decode_token(
        &mut self,
        token: u32,
        pos: usize,
        sampler_vocab: usize,
    ) -> Result<u32, EngError> {
        self.step.decode_token(token, pos, sampler_vocab)
    }

    fn reset(&mut self) -> Result<(), EngError> {
        self.step.reset()
    }

    fn reset_running(&mut self) -> Result<(), EngError> {
        self.step.reset_running()
    }

    fn kept_bytes(&self) -> u64 {
        self.step.kept_bytes()
    }

    fn keep(&self, rows: usize) -> Result<Kept, EngError> {
        self.step.keep(rows)
    }

    fn put_back(&mut self, kept: &Kept) -> Result<(), EngError> {
        self.step.put_back(kept)
    }
}

static CARD_ENGINE_BUILT: AtomicBool = AtomicBool::new(false);

/// Takes the one-engine flag; released on drop unless committed (a failure before the first
/// leak owns nothing on the card).
#[derive(Debug)]
struct BuildGuard {
    committed: bool,
}

impl BuildGuard {
    fn acquire() -> Result<Self, EngError> {
        CARD_ENGINE_BUILT
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .map_err(|_| {
                EngError::BadRequest(
                    "engine config: the card step of this lineage builds one engine per process: its weights are leaked for the process lifetime; configure a single entry served by it and restart the process to reload"
                        .to_string(),
                )
            })?;
        Ok(Self { committed: false })
    }

    fn commit(&mut self) {
        self.committed = true;
    }
}

impl Drop for BuildGuard {
    fn drop(&mut self) {
        if !self.committed {
            CARD_ENGINE_BUILT.store(false, Ordering::Release);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The flag belongs to this test alone: the other tests of the crate do not start the card
    /// engine, and the store puts it back for the rest of the run.
    #[test]
    fn a_committed_guard_keeps_the_flag_and_an_uncommitted_one_releases_it() {
        assert!(!CARD_ENGINE_BUILT.load(Ordering::Acquire));
        let uncommitted = BuildGuard::acquire().expect("the first build takes the flag");
        let refused = BuildGuard::acquire().expect_err("a second build in one process");
        assert!(
            refused.describe().contains("one engine per process"),
            "{refused:?}"
        );
        drop(uncommitted);
        assert!(!CARD_ENGINE_BUILT.load(Ordering::Acquire));

        let mut committed = BuildGuard::acquire().expect("the flag was released");
        committed.commit();
        drop(committed);
        assert!(CARD_ENGINE_BUILT.load(Ordering::Acquire));
        CARD_ENGINE_BUILT.store(false, Ordering::Release);
    }
}
