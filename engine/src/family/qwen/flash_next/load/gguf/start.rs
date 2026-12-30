//! The CUDA start of a Flash-Next GGUF. It opens the card, plans the memory, and prints the plan.
//! It refuses to serve while a tensor type of the file has no decode kernel. It serves a model
//! whose routed experts all fit on the card.
//!
//! Order: the CUDA context (for the card's free memory), the host admission snapshot, and the
//! context the plan chooses for an unset entry. Then come the plan line, the kernel check, the
//! tokenizer, and the engine thread. The engine thread uploads the weights and builds the decode
//! step. The plan runs first so that an operator whose model is refused still sees the tiers the
//! start would use after the kernels exist.
//!
//! A second start is opt-in (`INFERENCE_FLASH_NEXT_GGUF_SERVE`, `settings.rs`). With the switch on,
//! the factory calls [`start_staged`], which serves the file in place through the GGUF decode
//! modules (`cuda/gguf_start.rs`). That path is not qualified. Its plan is preliminary and reserves
//! the decode arena for explicit banks, not all scratch buffers. It keeps the pack's tokenizer rule:
//! an artifact manifest, found by the pack's own lookup, pins the tokenizer files. A GGUF directory
//! with no manifest is refused by that lookup's own message.

use std::{path::Path, sync::Arc, time::Instant};

use crate::digest::FastSha256;

use super::{
    GgufModel, LIMITS,
    admission::{
        check_cuda_decode, check_opt_in, check_slots, observed_pin, tokenizer_digest,
        weights_digest,
    },
    placement::{ExpertSetup, cache_plan, layer_stacks},
    plan::Card,
};
use crate::{
    EngError,
    family::{
        decode_step::flash_runtime::{BuildGuard, ple_threads},
        engine_announce::spawn_planned_engine,
        expert_bank::bank_tier::TierChoice,
        kv_disk::KvCacheSettings,
        mem::Facts,
        project::cuda::CudaProjector,
        qwen::flash_next::{
            artifact::tokenizer_pin,
            cuda::{
                executor::{CudaRules, FlashCudaExecutor},
                gguf_device::gguf_driver_with_index,
                gguf_start,
            },
            host_plan::{HOST_LABELS, HostMemory},
            moe::load_plan::FlashLoadPlan,
            settings::{
                CudaSettings, DEFAULT_CUDA_CONTEXT, DEFAULT_PREFILL_CHUNK, FlashEnv, FlashOptions,
                GgufStartSettings, MAX_CUDA_CONTEXT, cuda_settings, default_context,
                ring_budget_bytes,
            },
        },
        session::PrefixIdentity,
    },
    sched::worker::{Engine, ReadyNote},
    tokenizer::{TokenizerBundle, TokenizerPin},
    weights::{GgufHeader, gguf_identity_digest, sha256_hex},
};

/// Host bytes one native tensor read holds while a tensor is uploaded.
const UPLOAD_CHUNK_BYTES: usize = 64 << 20;

/// What the factory hands a GGUF start besides the opened model.
pub(in crate::family::qwen::flash_next) struct StartInput<'a> {
    /// The entry's `model_dir`: where the manifest lookup looks before the tokenizer directory.
    pub(in crate::family::qwen::flash_next) model_dir: &'a Path,
    pub(in crate::family::qwen::flash_next) tokenizer_dir: &'a Path,
    pub(in crate::family::qwen::flash_next) options: Option<&'a FlashOptions>,
    /// The captured environment: the switch and the manifest fallback are read here.
    pub(in crate::family::qwen::flash_next) env: &'a FlashEnv,
    pub(in crate::family::qwen::flash_next) prefix_reuse: bool,
    pub(in crate::family::qwen::flash_next) kv_cache: Option<&'a KvCacheSettings>,
    pub(in crate::family::qwen::flash_next) ready_note: ReadyNote,
}

/// Plans the model on this machine, prints the plan, and serves it. Returns the engine, its
/// tokenizer bundle, and the context the caches hold. The factory calls it as `start_staged` only
/// with the switch on. A mis-set switch is refused there before the card is opened. [`start`] is
/// the path without the switch. A type without a decode kernel refuses here as it does there.
pub(in crate::family::qwen::flash_next) fn start_staged(
    model: GgufModel,
    input: StartInput<'_>,
) -> Result<(Engine, TokenizerBundle, u32), EngError> {
    let (context, load, slots) = plan(&model, input.options)?;
    let gaps = model.kernel_gaps();
    if !gaps.is_empty() {
        return Err(model.kernel_refusal(&gaps));
    }
    serve_gguf(model, context, load, slots, input)
}

/// Both loaders choose the same context and bank floor. The staged loader builds
/// exactly that floor. The other loader uses the plan's full capacity.
fn bank_geometry(
    model: &GgufModel,
    options: &FlashOptions,
    cuda: &CudaSettings,
    plan: &FlashLoadPlan,
    facts: &Facts,
) -> Result<(u32, usize), EngError> {
    let kv = cuda.kv_format.format();
    let floor = model.expert_slot_floor(cuda.slots);
    let context = if options.context.is_some() {
        cuda.context
    } else {
        let yarn_ov = crate::family::yarn_policy::env_scale_override()?;
        let cap = crate::family::yarn_policy::scaled_context_ceiling(
            model.config().max_positions.min(MAX_CUDA_CONTEXT),
            yarn_ov,
        );
        let slots_at = |context: u32| {
            plan.at_context_with_facts(u64::from(context), kv, floor, facts)
                .ok()
                .map(|load| load.context.plan.slots_per_layer())
        };
        match default_context(&slots_at, floor, cap) {
            Some(chosen) => {
                eprintln!(
                    "flash-next gguf: context {} chosen from the memory plan: {} expert slots \
                     per layer at {}, {} at {DEFAULT_CUDA_CONTEXT}; set flash_next.context to \
                     override",
                    chosen.context, chosen.slots, chosen.context, chosen.baseline_slots
                );
                chosen.context
            }
            None => cuda.context,
        }
    };
    Ok((context, floor))
}

/// Opens the card for its free memory and chooses the context. Returns the context with the settled
/// [`LoadPlan`](crate::family::mem::moe_context::LoadPlan) for `gguf_start::make`.
fn plan(
    model: &GgufModel,
    options: Option<&FlashOptions>,
) -> Result<(u32, crate::family::mem::moe_context::LoadPlan, usize), EngError> {
    let mut options = options.cloned().unwrap_or_default();
    if options.cuda_decode == Some(false) {
        return Err(EngError::BadRequest(
            "engine config: the Flash-Next CUDA decoder is off; set flash_next.cuda_decode to true to serve on a card"
                .to_string(),
        ));
    }
    options.cuda_decode = Some(true);
    let cuda = cuda_settings(&options)?.ok_or_else(|| {
        EngError::BadRequest("engine config: the CUDA decoder is not enabled".to_string())
    })?;
    eprintln!("{}", model.summary());

    let projector = CudaProjector::new()?;
    let facts = Facts::read_card(HOST_LABELS, projector.card_bytes())?;
    let ring_budget = ring_budget_bytes(
        std::env::var("INFERENCE_FLASH_NEXT_RING_BUDGET")
            .ok()
            .as_deref(),
    )?;
    let card = Card {
        free_vram: facts.card_free(),
        host: HostMemory::of(&facts.host),
        ring_budget,
    };
    let kv = cuda.kv_format.format();
    let index_format = crate::family::step::layout::QsaIndexFormat::from_env()?;
    let plan = model
        .load_plan_staged(card)?
        .with_index_format(index_format);
    let (context, floor) = bank_geometry(model, &options, &cuda, &plan, &facts)?;
    // An explicit expansion must also leave room for the real decode workspace.
    let plan = if cuda.slots.is_some() {
        let rows =
            crate::family::step::qualified_direct_rows(options.max_seqs.unwrap_or(1) as usize);
        let sms = projector.context().device_multiprocessors()? as u32;
        let (sized, _) =
            model.load_plan_with_decode_arena_rows(card, context as usize, sms, rows)?;
        sized.with_index_format(index_format)
    } else {
        plan
    };
    let load = plan.at_context_with_facts(u64::from(context), kv, floor, &facts)?;
    verify_expert_stack_budget(model, floor)?;
    eprintln!(
        "{load}; staged bank {floor} slots per layer; expert tier: {}; {}",
        tier_line(&load),
        facts.host.provenance_note()
    );
    Ok((context, load, floor))
}

/// The serving half is the pack's `start` (`cuda/start.rs`) over the GGUF modules. The calling
/// thread prepares the tokenizer pin, the bundle, the rules, and the identity. Then the engine
/// thread builds everything CUDA inside `gguf_start::make`. The plan chose the context before the
/// spawn, so the shared planned-start helper announces that value after the executor is built.
fn serve_gguf(
    model: GgufModel,
    context: u32,
    load: crate::family::mem::moe_context::LoadPlan,
    slots: usize,
    input: StartInput<'_>,
) -> Result<(Engine, TokenizerBundle, u32), EngError> {
    let settings = GgufStartSettings::new(
        input.model_dir,
        input.tokenizer_dir,
        input.options,
        input.env,
    )?;
    let pin = load_pin(&settings.manifest, settings.tokenizer_vocab_size)?;
    let protocol = crate::family::qwen::identity::protocol_of_dims(&model.config().dims)?;
    let bundle = TokenizerBundle::load_for(input.tokenizer_dir, &pin, protocol)?;
    let head_vocab = model.config().model_shape()?.vocab;
    let rules = gguf_start::cuda_rules(&bundle, head_vocab)?;
    let identity = gguf_identity(&model, &pin)?;
    let weights_hex = gguf_weights_hex(&model)?;
    let text_identity = *bundle.identity();
    let prefill_chunk = usize::try_from(settings.prefill_chunk)
        .map_err(|_| EngError::BadRequest("engine config: prefill_chunk exceeds usize".into()))?;
    let positions = usize::try_from(context)
        .map_err(|_| EngError::BadRequest("engine config: context exceeds usize".into()))?;
    let guard = BuildGuard::acquire()?;
    let began = Instant::now();
    // The engine thread builds the executor inside `cuda`, so no executor type leaves that module.
    let (engine, context_limit) = gguf_start::spawn(
        gguf_start::PlannedStart {
            slots,
            model,
            positions,
            rules,
            identity,
            weights_hex,
            text_identity,
            load,
            max_seqs: settings.max_seqs,
            prefix_reuse: input.prefix_reuse,
            kv_cache: input.kv_cache.cloned(),
        },
        prefill_chunk,
        input.ready_note,
        guard,
    )?;
    eprintln!(
        "flash-next gguf cuda: engine thread started at {:.1} s",
        began.elapsed().as_secs_f64()
    );
    Ok((engine, bundle, context_limit))
}

/// The tokenizer pin of the artifact manifest, as the pack's start reads it.
fn load_pin(manifest: &Path, vocab_size: u32) -> Result<TokenizerPin, EngError> {
    let manifest = std::fs::read(manifest).map_err(|error| {
        EngError::Checkpoint(format!(
            "the manifest {} cannot be read: {error}",
            manifest.display()
        ))
    })?;
    tokenizer_pin(&manifest, vocab_size)
}

/// The load identity of a GGUF checkpoint for the prefix paths. It folds the identity digest of
/// every shard (`weights::gguf_identity_digest`) into one digest. Each shard digest covers the
/// header, a sample of every tensor's bytes, the file length, and its modification time. This
/// family pins no full-file digest. It also adds the pinned tokenizer and chat-template digests of
/// the artifact manifest. It is constant for one loaded checkpoint, as the pack's identity is for
/// one pack.
fn gguf_weights_hex(model: &GgufModel) -> Result<String, EngError> {
    let mut hasher = FastSha256::new();
    for path in model.weights.paths() {
        hasher.update(&shard_identity(path)?);
    }
    let weights = hasher.finalize();
    Ok(sha256_hex(&weights))
}

fn gguf_identity(model: &GgufModel, pin: &TokenizerPin) -> Result<PrefixIdentity, EngError> {
    Ok(PrefixIdentity::pinned(
        gguf_weights_hex(model)?,
        sha256_hex(&pin.tokenizer_json),
        sha256_hex(&pin.chat_template_jinja),
    ))
}

/// The identity digest of one shard: its own header, read again with the loader's bounds.
fn shard_identity(path: &Path) -> Result<[u8; 32], EngError> {
    let bad = |error: std::io::Error| {
        EngError::Checkpoint(format!("prefix identity: {}: {error}", path.display()))
    };
    let mut file = std::fs::File::open(path).map_err(bad)?;
    let len = file.metadata().map_err(bad)?.len();
    let max_header = LIMITS.max_header_bytes;
    let header = GgufHeader::parse(&mut file, len, max_header)?;
    gguf_identity_digest(&header, path, None).map_err(bad)
}

/// Check the actual part-major stack bytes against the planner's conservative charge.
/// This covers expert buffers only, not CUDA allocation overhead or other buffers.
fn verify_expert_stack_budget(model: &GgufModel, slots: usize) -> Result<(), EngError> {
    use super::{expert_layout::ExpertAllocation, plan::stack_alignment_reserve};
    let sizes = model.staged_sizes()?;
    let actual = ExpertAllocation::for_model(model, slots)?.device_bytes;
    let charge = sizes
        .shape
        .expert_bytes
        .checked_mul(sizes.shape.layers as u64)
        .and_then(|bytes| bytes.checked_mul(slots as u64))
        .and_then(|bytes| bytes.checked_add(stack_alignment_reserve(sizes.shape.layers).ok()?))
        .ok_or_else(|| EngError::MemoryPlan("GGUF expert stack budget overflows".into()))?;
    if u64::try_from(actual)
        .map_err(|_| EngError::MemoryPlan("GGUF expert allocation overflows".into()))?
        > charge
    {
        return Err(EngError::MemoryPlan(
            "GGUF expert stacks exceed planned budget".into(),
        ));
    }
    Ok(())
}

/// Plans the model on this machine, prints the plan, and starts the engine. Starting requires a
/// decode kernel for every matrix type, and all routed experts must fit on the card. The tokenizer
/// files are read from `tokenizer_dir`. `opt_in` is the `FIFI_FLASH_NEXT_GGUF` switch, read by the
/// caller. Without that switch, the start refuses where it refused before it read GGUF weights.
pub(in crate::family::qwen::flash_next) fn start(
    owned: GgufModel,
    options: Option<&FlashOptions>,
    opt_in: bool,
    tokenizer_dir: &Path,
    prefix_reuse: bool,
    kv_cache: Option<&KvCacheSettings>,
    ready_note: ReadyNote,
) -> Result<(Engine, TokenizerBundle, u32), EngError> {
    let model = &owned;
    // The start exists only on a build with the CUDA decoder, where an unset `cuda_decode` is the
    // card, as it is for a pack start.
    let options = options
        .cloned()
        .unwrap_or_default()
        .card_default(cfg!(all(feature = "native-cuda", target_os = "linux")));
    check_cuda_decode(options.cuda_decode)?;
    let cuda = cuda_settings(&options)?.ok_or_else(|| {
        EngError::BadRequest("engine config: the CUDA decoder is not enabled".to_string())
    })?;
    eprintln!("{}", model.summary());

    // The measuring projector is one of the two card leases a process holds: it is dropped here,
    // before the engine thread takes its own, so a third holder in the process cannot fail it.
    let facts = {
        let projector = CudaProjector::new()?;
        Facts::read_card(HOST_LABELS, projector.card_bytes())?
    };
    let ring_budget = ring_budget_bytes(
        std::env::var("INFERENCE_FLASH_NEXT_RING_BUDGET")
            .ok()
            .as_deref(),
    )?;
    let card = Card {
        free_vram: facts.card_free(),
        host: HostMemory::of(&facts.host),
        ring_budget,
    };
    let kv = cuda.kv_format.format();
    let index_format = crate::family::step::layout::QsaIndexFormat::from_env()?;
    let plan = model.load_plan(card)?.with_index_format(index_format);
    let (context, floor) = bank_geometry(model, &options, &cuda, &plan, &facts)?;
    let load = plan.at_context_with_facts(u64::from(context), kv, floor, &facts)?;
    eprintln!(
        "{load}; serving {} slots per layer; expert tier: {}; {}",
        load.context.plan.slots_per_layer(),
        tier_line(&load),
        facts.host.provenance_note()
    );

    let gaps = model.kernel_gaps();
    if !gaps.is_empty() {
        return Err(model.kernel_refusal(&gaps));
    }
    check_opt_in(opt_in, model.first_path())?;
    // The routed experts that do not all fit beside the trunk and the K/V are cached: the memory
    // plan's slot count per layer sits on the card, and each layer's experts are read from pinned
    // host memory or from the file on a miss.
    let experts = model.config().experts();
    let tier = load.context.plan;
    let setup = if tier.slots_per_layer() >= experts {
        ExpertSetup::Resident
    } else {
        check_slots(tier.slots_per_layer(), model.config().top_k())?;
        let host_bytes = match tier.store_tier() {
            TierChoice::Disk | TierChoice::CardDisk { .. } => tier.host_spare_bytes(),
            _ => tier.cold_bytes() + tier.host_spare_bytes(),
        };
        ExpertSetup::Cached(cache_plan(
            &layer_stacks(model)?,
            model.config().top_k(),
            tier.slots_per_layer(),
            host_bytes,
        ))
    };
    match &setup {
        ExpertSetup::Resident => eprintln!("flash-next gguf: routed experts: all on the card"),
        ExpertSetup::Cached(plan) => eprintln!("flash-next gguf: routed experts: {plan}"),
    }

    let vocab = model.config().model_shape()?.vocab;
    let vocab_u32 = u32::try_from(vocab).map_err(|_| refuse("the vocabulary overflows u32"))?;
    let pin = observed_pin(tokenizer_dir, vocab_u32)?;
    let protocol = crate::family::qwen::identity::protocol_of_dims(&model.config().dims)?;
    let bundle = TokenizerBundle::load_for(tokenizer_dir, &pin, protocol)?;
    let sampler_vocab = usize::try_from(bundle.vocab_size())
        .map_err(|_| refuse("the tokenizer vocabulary overflows usize"))?;
    if sampler_vocab == 0 || sampler_vocab > vocab {
        return Err(refuse(format!(
            "the tokenizer has {sampler_vocab} ids and the model head {vocab}"
        )));
    }
    let rules = CudaRules {
        eos: Arc::from(bundle.eos_token_ids()),
        sampler_vocab,
    };
    let weights_digest = weights_digest(model)?;
    let tokenizer_digest = tokenizer_digest(tokenizer_dir)?;
    let identity = PrefixIdentity {
        weights: crate::weights::sha256_hex(&weights_digest).into(),
        tokenizer: crate::weights::sha256_hex(&tokenizer_digest).into(),
        ..PrefixIdentity::default()
    };
    let kv_cache = kv_cache.cloned();
    let prefill_chunk = options.prefill_chunk.unwrap_or(DEFAULT_PREFILL_CHUNK) as usize;
    let (engine, context_limit) = spawn_planned_engine(
        prefill_chunk,
        ready_note,
        "the card",
        move |stages, announce| {
            stages.begin("initializing CUDA");
            let projector = CudaProjector::new()?;
            stages.begin("uploading the weights and building the decode step");
            let driver = gguf_driver_with_index(
                owned,
                projector,
                UPLOAD_CHUNK_BYTES,
                context as usize,
                ple_threads(),
                setup,
                load.context.index_format,
            )?;
            let ledger = Arc::clone(&driver.device().ledger);
            let (exec, sess) = FlashCudaExecutor::open_with_server_disk(
                driver,
                rules,
                identity,
                prefix_reuse,
                kv_cache.as_ref(),
            )?;
            announce(context);
            Ok((exec.with_resource_ledger(ledger), sess))
        },
    )?;
    Ok((engine, bundle, context_limit))
}

fn refuse(detail: impl AsRef<str>) -> EngError {
    EngError::Checkpoint(format!("Flash-Next GGUF start: {}", detail.as_ref()))
}

fn tier_line(load: &crate::family::qwen::flash_next::moe::load_plan::LoadPlan) -> String {
    let (name, speed) = load.context.plan.store_tier().describe();
    format!("{name} ({speed}); the experts are read from the GGUF files in place")
}

#[cfg(test)]
mod tests {
    use super::super::testkit::{Spec, write_flash};
    use super::*;

    #[test]
    fn expert_stack_budget_checks_slot_limits_and_valid_plans() {
        let fixture = write_flash(&Spec::default());
        let model = GgufModel::open(&fixture.first).unwrap().unwrap();
        assert!(verify_expert_stack_budget(&model, 0).is_err());
        assert!(
            verify_expert_stack_budget(&model, model.config().dims.experts as usize + 1).is_err()
        );
        for slots in [1, 11, model.config().dims.experts as usize] {
            verify_expert_stack_budget(&model, slots).unwrap();
        }
    }

    /// The factory routes a GGUF checkpoint to this start, and a mis-set switch is refused there
    /// before the card is opened (`plan` is the first call that needs one). Host-only: the
    /// fixture is a synthetic file and no CUDA context is made.
    #[test]
    fn the_factory_refuses_a_mis_set_switch_before_any_card_is_opened() {
        use std::path::Path;
        let fixture = write_flash(&Spec::default());
        let env = FlashEnv {
            gguf_serve: Some("yes".into()),
            ..FlashEnv::default()
        };
        let error = match crate::family::qwen::flash_next::factory::start_engine_resolved(
            &fixture.first,
            Path::new("/unused-tokenizer-dir"),
            None,
            &env,
            false,
            None,
            None,
        ) {
            Err(error) => error,
            Ok(_) => panic!("a mis-set switch must refuse the start"),
        };
        let text = error.describe();
        assert!(
            text.contains("INFERENCE_FLASH_NEXT_GGUF_SERVE") && text.contains("\"yes\""),
            "{text}"
        );
    }

    /// The tokenizer manifest sits where the pack's lookup finds it (the tokenizer directory
    /// here), and that lookup would keep the pack's start. The factory must still route the
    /// checkpoint to this start: the pack's start cannot serve a GGUF directory. The witness is
    /// the first refusal of `plan`, which comes before any card is opened; the pack's start
    /// answers the same entry with other text.
    #[test]
    fn the_factory_routes_the_checkpoint_to_this_start_beside_a_manifest() {
        let fixture = write_flash(&Spec::default());
        let tokenizer_dir = tempfile::tempdir().unwrap();
        std::fs::write(tokenizer_dir.path().join("download-manifest.json"), "{}").unwrap();
        let env = FlashEnv {
            gguf_serve: Some("1".into()),
            ..FlashEnv::default()
        };
        let options = FlashOptions {
            cuda_decode: Some(false),
            ..FlashOptions::default()
        };
        let error = match crate::family::qwen::flash_next::factory::start_engine_resolved(
            &fixture.first,
            tokenizer_dir.path(),
            Some(&options),
            &env,
            false,
            None,
            None,
        ) {
            Err(error) => error,
            Ok(_) => panic!("a CUDA decoder switched off must refuse the start"),
        };
        assert_eq!(
            error.describe(),
            "engine config: the Flash-Next CUDA decoder is off; set flash_next.cuda_decode to \
             true to serve on a card"
        );
    }

    #[test]
    fn serve_gguf_error_before_spawn_leaves_build_guard_unacquired() {
        use super::super::staged_budget::{routed_budget, staged_load_args};
        use crate::family::{
            mem::{
                HostFacts, PhysicalMemoryDomain, ResourceCategory, ResourceLedger,
                resource_ledger::TierPlanAdoption,
            },
            qwen::flash_next::moe::context_budget::KvFormat,
            step::layout::QsaIndexFormat,
        };

        let fixture = write_flash(&Spec::default());
        let model = GgufModel::open(&fixture.first).unwrap().unwrap();
        let layers = model.config().layers();
        let slots = model.config().top_k() + 1;
        let routed = routed_budget(&model, 0..layers, slots).unwrap();
        let facts = HostFacts::from_meminfo(
            "staged-gguf-ledger-start",
            "MemTotal: 134217728 kB\nMemAvailable: 100663296 kB\n",
            None,
        )
        .unwrap();
        let load = model
            .load_plan_staged(Card {
                free_vram: 48 << 30,
                host: HostMemory::of(&facts),
                ring_budget: 0,
            })
            .unwrap()
            .with_index_format(QsaIndexFormat::Int8G32)
            .at_context(8192, KvFormat::F16, slots)
            .unwrap();

        let (adopted, (dev_experts, dev_staging), (host_experts, host_staging)) = staged_load_args(
            &load,
            load.kv_bytes,
            routed.stacks as u64,
            routed.pinned_records as u64,
        );
        assert_eq!(dev_experts, Some(routed.stacks as u64));
        assert_eq!(dev_staging, 0);
        assert_eq!(host_experts, 0);
        assert_eq!(host_staging, routed.pinned_records as u64);

        let total_vram = 64u64 << 30;
        let used = adopted.trunk_bytes + adopted.kv_bytes + routed.stacks as u64 + (512 << 20);
        let ledger = ResourceLedger::from_host_facts(&facts, total_vram, total_vram - used, 0);
        ledger.adopt_tier_plan(TierPlanAdoption {
            plan: &adopted.context.plan,
            dense_bytes: adopted.trunk_bytes,
            kv_bytes: adopted.kv_bytes,
            device_staging_bytes: dev_staging,
            device_expert_bytes: dev_experts,
            host_expert_bytes: Some(host_experts),
            host_staging_bytes: host_staging,
        });
        assert_eq!(
            ledger
                .snapshot()
                .category(
                    PhysicalMemoryDomain::DiscreteDevice,
                    ResourceCategory::GlobalKv
                )
                .backed_bytes,
            load.kv_bytes
        );

        let missing_dir = tempfile::tempdir().unwrap();
        let env = FlashEnv {
            gguf_serve: Some("1".into()),
            ..FlashEnv::default()
        };
        let res = serve_gguf(
            model,
            8192,
            load,
            slots,
            StartInput {
                model_dir: missing_dir.path(),
                tokenizer_dir: missing_dir.path(),
                options: None,
                env: &env,
                prefix_reuse: true,
                kv_cache: None,
                ready_note: None,
            },
        );
        assert!(
            res.is_err(),
            "missing manifest must refuse cleanly before BuildGuard::acquire"
        );
        let guard =
            BuildGuard::acquire().expect("BuildGuard must remain free after serve_gguf failure");
        drop(guard);
        let reacquired =
            BuildGuard::acquire().expect("dropping uncommitted BuildGuard resets flag");
        drop(reacquired);
    }
}

/// The whole-step profile of the staged GGUF path on this card. [`super::gguf_start`] builds the
/// executor over the model at `FIFI_FLASH_GGUF`, planned by [`plan`] as the start plans it. It
/// reads token ids from the model's own tokenizer in the metadata of the shard that carries it. No
/// other tokenizer stands in. `FIFI_FLASH_PROFILE_STEPS` sets sampled tokens in a measured window
/// (256). `FIFI_FLASH_PROFILE_CONTEXT` sets cached positions (4096). `FIFI_FLASH_PROFILE_PROMPT`
/// sets a text file to prefill (a fixed paragraph otherwise).
///
/// Four windows run in one process: the first as the page cache and the expert bank are found,
/// and then a warm-up. Next come a first passage and a repeat of the same prompt. The repeat
/// differs from the first passage by the cold-bank misses alone. Each `reset` makes the device
/// print the phase clock's report of the window that ended (`INFERENCE_FLASH_NEXT_PROFILE=1`)
/// and the expert bank's counters. Without the switch, the same run gives the unprofiled wall
/// times, so the clock's own cost is the difference.
#[cfg(all(test, feature = "native-cuda", target_os = "linux"))]
mod profile_tests {
    use super::*;
    use crate::{
        family::{
            executor::{ExecutorOps, GenerationState},
            qwen::flash_next::cuda::gguf_start::{PlannedStart, build_for_test},
            sampler::Sampler,
            session::PrefixIdentity,
        },
        test_paths,
        tokenizer::IncrementalDecoder,
    };

    const PROMPT: &str = "The engine serves a mixture-of-experts model from a quantized file on one \
        graphics card. Each decoded token runs every layer in turn: a small router chooses a few \
        experts per layer, their weights are copied into a bank of slots on the card when they are \
        not already there, and the layer combines their outputs with a shared expert. Between the \
        attention layers an n-gram table reads rows of the file for the token, so the residual \
        stream makes one round trip to the host per token. The step is launched eagerly: kernels \
        are queued one after another, and the host waits three kinds of times, at the n-gram \
        layer, for the picks of every router, and for the logits row. A profile that splits each \
       phase into the time the device spent working and the time the host spent waiting shows \
        which of the three bounds the step.";

    /// Plans, builds and times the executor over the real artifact, window by window, and prints
    /// what each window measured.
    #[test]
    #[ignore = "needs a GPU and the model at FIFI_FLASH_GGUF"]
    fn the_whole_decode_step_of_the_staged_gguf_path_is_timed_by_phase() {
        let Some(dir) = test_paths::or_skip("FIFI_FLASH_GGUF") else {
            return;
        };
        let steps = number(std::env::var("FIFI_FLASH_PROFILE_STEPS")).unwrap_or(256);
        let options = FlashOptions {
            context: Some(number(std::env::var("FIFI_FLASH_PROFILE_CONTEXT")).unwrap_or(4096)),
            ..Default::default()
        };
        let model = GgufModel::open(&dir)
            .expect("the model opens")
            .expect("a GGUF model");
        let head_vocab = model
            .config()
            .model_shape()
            .expect("the model's shape")
            .vocab;
        let (context, load, slots) = plan(&model, Some(&options)).expect("the plan on this card");
        let protocol = crate::family::qwen::identity::protocol_of_dims(&model.config().dims)
            .expect("the chat protocol of the model's dimensions");
        // The model's own tokenizer, from the metadata of the shard that carries it, and the
        // sampler rules of the start over it: no other tokenizer stands in.
        let vocabulary = crate::tokenizer::gguf::vocabulary_gguf(&dir)
            .expect("the shards are read")
            .expect("a shard of the model carries the tokenizer");
        let bundle = crate::tokenizer::gguf::bundle_from_gguf_for(&vocabulary, protocol)
            .expect("the tokenizer bundle of the model");
        let tok = bundle.tokenizer();
        let mut rules =
            gguf_start::cuda_rules(&bundle, head_vocab).expect("the sampler rules of the start");
        let stop_ids = rules.eos.clone();
        let sampler_vocab = rules.sampler_vocab;
        // The start's sampler vocabulary, and no stop id: a window is measured for its whole
        // budget of steps, and a stop id ends a generation where the model emits one. The ids
        // are printed with the first sampled ids of every window, for the record.
        rules.eos = Arc::from([]);
        let text = std::env::var("FIFI_FLASH_PROFILE_PROMPT")
            .ok()
            .and_then(|file| std::fs::read_to_string(file).ok())
            .unwrap_or_else(|| PROMPT.to_owned());
        let prompt: Vec<u32> = tok
            .encode_ordinary(&text)
            .expect("the prompt encodes")
            .into_iter()
            .filter(|&id| (id as usize) < sampler_vocab)
            .collect();
        eprintln!(
            "gguf profile: the prompt is {} tokens of the model's own tokenizer ({} of the \
             vocabulary); {} cached positions; {} sampled tokens in a measured window",
            prompt.len(),
            sampler_vocab,
            context,
            steps
        );
        let (mut exec, mut st) = build_for_test(PlannedStart {
            slots,
            model,
            positions: context as usize,
            rules,
            identity: PrefixIdentity::pinned(
                "gguf-profile-weights",
                "gguf-profile-tok",
                "gguf-profile-tmpl",
            ),
            weights_hex: "gguf-profile-weights".to_string(),
            text_identity: crate::tokenizer::TokenizerIdentity {
                tokenizer_json: [0; 32],
                tokenizer_config_json: [0; 32],
                chat_template_jinja: [0; 32],
                generation_config_json: [0; 32],
            },
            load,
            max_seqs: 1,
            prefix_reuse: false,
            kv_cache: None,
        })
        .expect("the start builds the executor");
        let switch = std::env::var("INFERENCE_FLASH_NEXT_PROFILE").unwrap_or_default();
        // The last window repeats the prompt: the bank then holds every expert the text routes
        // to, so the two differ by the cold-bank misses alone.
        for (name, decode) in [
            ("as found", 1),
            ("warm-up", (steps / 4).max(1)),
            ("first passage", steps),
            ("repeat", steps),
        ] {
            // The reset of a window prints the phase report of the one before it. The lines
            // below stamp the window's start and the end of its prefill on the host's clock, so
            // the power samples of the card can be split at them.
            exec.reset(&mut st).expect("the reset");
            eprintln!("gguf profile: window '{name}' begins");
            let io_before = io_counters();
            let began = Instant::now();
            exec.prefill(&mut st, &prompt).expect("the prefill");
            let prefill = began.elapsed().as_secs_f64() * 1e3;
            eprintln!(
                "gguf profile: window '{name}': prefill of {} ids done in {prefill:.1} ms",
                prompt.len()
            );
            let mut generation =
                GenerationState::with_sampler(IncrementalDecoder::new(tok), Sampler::greedy())
                    .with_max_tokens(decode);
            let mut latencies = Vec::with_capacity(decode as usize);
            let mut tokens = 0usize;
            loop {
                let at = Instant::now();
                let batch = exec.decode(&mut st, &mut generation).expect("the decode");
                if batch.tokens.is_empty() && batch.finish.is_none() {
                    break;
                }
                tokens += batch.tokens.len();
                latencies.push(at.elapsed().as_secs_f64() * 1e3 / batch.tokens.len() as f64);
                if latencies.len() == 1 {
                    eprintln!(
                        "gguf profile: window '{name}': the first sampled ids are {:?}; the start's stop ids are {:?}",
                        batch.tokens, stop_ids
                    );
                }
                if batch.finish.is_some() {
                    break;
                }
            }
            let io_after = io_counters();
            let first = latencies.first().copied().unwrap_or(0.0);
            let order = latencies.clone();
            latencies.sort_unstable_by(f64::total_cmp);
            let total: f64 = latencies.iter().sum();
            let at = |quantile: f64| {
                latencies
                    .get(((latencies.len() as f64 - 1.0) * quantile) as usize)
                    .copied()
                    .unwrap_or(0.0)
            };
            let ratio = |ms: f64, n: usize| if n == 0 { 0.0 } else { ms / n as f64 };
            let rate = |n: usize, ms: f64| if n == 0 { 0.0 } else { 1e3 * n as f64 / ms };
            eprintln!(
                "gguf profile: window '{name}', INFERENCE_FLASH_NEXT_PROFILE={switch:?}: {} prompt \
                 ids prefilled in {prefill:.1} ms ({:.3} ms per id); {tokens} tokens sampled in \
                 {total:.1} ms, {:.2} ms per token ({:.1} tok/s); first token {first:.2} ms after \
                 the prefill; per-token ms: fastest {:.2}, median {:.2}, p95 {:.2}, max {:.2}",
                prompt.len(),
                ratio(prefill, prompt.len()),
                ratio(total, tokens),
                rate(tokens, total),
                at(0.0),
                at(0.5),
                at(0.95),
                at(1.0),
            );
            // The first tokens apart from the rest: a window that still warms up shows it here.
            let block = 16;
            let first: Vec<String> = order.iter().take(8).map(|ms| format!("{ms:.1}")).collect();
            let rest: Vec<String> = (1..order.len() / block)
                .map(|at| {
                    let mean: f64 =
                        order[at * block..(at + 1) * block].iter().sum::<f64>() / block as f64;
                    format!("{mean:.1}")
                })
                .collect();
            eprintln!(
                "gguf profile: window '{name}': per-token ms, the first eight then the mean of \
                 each block of {block}: {} | {}",
                first.join(" "),
                rest.join(" ")
            );
            if let Some(((read, stored), (read_now, stored_now))) = io_before.zip(io_after) {
                eprintln!(
                    "gguf profile: window '{name}': the process read {:.1} MiB through read \
                     calls; the storage returned {:.1} MiB for it",
                    (read_now - read) as f64 / 1_048_576.0,
                    (stored_now - stored) as f64 / 1_048_576.0
                );
            }
        }
        // The reset after the last window prints its report.
        exec.reset(&mut st).expect("the last reset");
    }

    /// A whole number set through the environment.
    fn number(value: Result<String, std::env::VarError>) -> Option<u32> {
        value.ok().and_then(|value| value.parse().ok())
    }

    /// The bytes the process passed through read calls and the bytes the kernel fetched from
    /// storage for it, from `/proc/self/io`; `None` without the file.
    fn io_counters() -> Option<(u64, u64)> {
        let text = std::fs::read_to_string("/proc/self/io").ok()?;
        let counter = |name: &str| {
            text.lines()
                .find_map(|line| line.strip_prefix(name)?.trim().parse::<u64>().ok())
        };
        Some((counter("rchar:")?, counter("read_bytes:")?))
    }
}
