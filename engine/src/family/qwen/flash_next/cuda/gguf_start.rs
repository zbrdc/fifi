//! Builds the executor of the opt-in Flash-Next GGUF serving path (`INFERENCE_FLASH_NEXT_GGUF_SERVE`,
//! `load/gguf/start.rs`) on the engine thread: the GGUF counterpart of `start.rs::make`.
//!
//! Stages run in this order, each announced to the engine state. First, the CUDA context and its
//! stream. Second, the GGUF trunk (every layer and the final mixer and head), uploaded from the one
//! open model (`GgufTrunk::upload_with_final`). Third, the single-token decode step over the
//! planned context. Fourth, the routed-expert owner (the admitted bank, including a filler slot).
//! Fifth, the host feeds (the embedding row and the PLE block). Last, the token driver over
//! [`GgufCardDevice`] and the executor on top of it, built with prefix resume off.
//!
//! Lifetime: `spawn_engine` needs an executor without a lifetime, and the step borrows its owners.
//! So the context, stream, model, trunk, and n-gram rows are `Box::leak`ed once per engine,
//! matching the pack's convention (`start.rs`). From the first leak, a failure leaves the card
//! loaded, so the one-engine flag is committed there.

use std::{sync::Arc, time::Instant};

use super::{
    driver::{DriverShape, FlashDeviceStep, TokenDriver},
    executor::CudaRules,
    feeds::StartShape,
    phases,
    staged_device::GgufCardDevice,
    staged_moe::{GgufMoeOwner, GgufStep},
};
use crate::family::decode_step::flash_runtime::{BuildGuard, ple_threads};
use crate::{
    EngError,
    family::{
        engine_announce::spawn_planned_engine,
        executor::ExecutorOps,
        kv_disk::{HostStoreDisk, KvCacheSettings},
        mem::{ResourceLedger, moe_context::LoadPlan},
        pooled_sessions::{PartHost, PooledSession, PooledSessions},
        project::cuda::CudaProjector,
        qwen::flash_next::{
            load::gguf::{
                GgufModel, staged_budget, staged_trunk::GgufTrunk, token_feed::GgufTokenFeeds,
            },
            step::ModelShape,
        },
        session::{PrefixIdentity, StoreLimits},
        step::{
            layout::PositionEncoding,
            pooled_host::{
                POOLED_PREFIX_LIMITS, PooledDeviceStep, PooledStepHost,
                finish_pooled_step_host_with_ledger,
            },
            snapshot::SnapshotShape,
            state_disk::open_host_store_disk,
        },
    },
    kernels::cuda::{CudaContext, DeviceStream},
    sched::worker::{Engine, ReadyNote},
    tokenizer::{TokenizerBundle, TokenizerIdentity},
};

/// The shared-device adapter over the Flash-Next token driver.
type GgufDevice = FlashDeviceStep<GgufCardDevice<'static>, GgufTokenFeeds<'static>>;

/// The host of one Flash-Next GGUF card executor: the shared pooled host over the adapter.
type GgufHost = PooledStepHost<GgufDevice>;

/// The pooled executor of one Flash-Next GGUF on a card. A single session runs on the step's
/// resident state. A named `max_seqs` above one swaps per-session state parts through the
/// shared device.
pub(in crate::family::qwen::flash_next) type GgufExecutor = PooledSessions<GgufHost>;

/// The sequence part and session handle paired with a pooled GGUF executor.
type GgufPart = <GgufHost as PartHost>::Part;
pub(in crate::family::qwen::flash_next) type GgufSession = PooledSession<GgufPart>;

/// Values the calling thread hands the engine thread: the model it planned from, the context the
/// caches hold, and the tokenizer's limits. It also hands the store identity and the settled memory
/// plan (`LoadPlan`). Each is read once, on that thread, so they travel as one value.
pub(in super::super) struct PlannedStart {
    pub(in super::super) model: GgufModel,
    pub(in super::super) positions: usize,
    pub(in super::super) rules: CudaRules,
    pub(in super::super) identity: PrefixIdentity,
    pub(in super::super) weights_hex: String,
    pub(in super::super) text_identity: TokenizerIdentity,
    pub(in super::super) load: LoadPlan,
    pub(in super::super) slots: usize,
    pub(in super::super) max_seqs: usize,
    pub(in super::super) prefix_reuse: bool,
    pub(in super::super) kv_cache: Option<KvCacheSettings>,
}

fn staged_disk_config(
    prefix_reuse: bool,
    resume_on: bool,
    kv_cache: Option<&KvCacheSettings>,
    weights_hex: String,
    text_identity: &TokenizerIdentity,
    shape: &SnapshotShape,
) -> Result<(StoreLimits, Option<HostStoreDisk>, bool), EngError> {
    let armed = prefix_reuse && resume_on;
    if !armed {
        return Ok((StoreLimits::NONE, None, false));
    }
    let pos_enc = shape
        .position_encoding
        .clone()
        .unwrap_or(PositionEncoding::None);
    let slots = POOLED_PREFIX_LIMITS.roots + POOLED_PREFIX_LIMITS.entries;
    let disk = open_host_store_disk(
        "flash-next",
        "flash_next",
        "step.flash_next",
        "cuda.single-card",
        kv_cache,
        true,
        weights_hex,
        text_identity,
        shape,
        &pos_enc,
        "flash-next-cuda-qsa".to_string(),
        slots,
        false,
    )?;
    Ok((POOLED_PREFIX_LIMITS, disk, true))
}

/// The sizes the driver checks and splits the layers by, for the GGUF step. The pack's rule
/// applies: the sampler vocabulary is the tokenizer's, while the stream and the PLE embedding are
/// the model's.
fn driver_shape(
    shape: &ModelShape,
    layers: usize,
    positions: usize,
    sampler_vocab: usize,
) -> DriverShape {
    DriverShape {
        layers,
        ple_layer: shape.ple_layer,
        positions,
        start: StartShape {
            sampler_vocab,
            stream: shape.hyper.branches() * shape.hyper.hidden(),
            ple_embed: shape.ple.embed(),
        },
    }
}

/// The limits the executor reads from the tokenizer bundle, as the pack's start builds them.
/// This function checks the sampler vocabulary against the width of the model head. The head is
/// wider (padded ids above the tokenizer's vocabulary), and those ids have no text.
pub(in super::super) fn cuda_rules(
    bundle: &TokenizerBundle,
    head_vocab: usize,
) -> Result<CudaRules, EngError> {
    let sampler_vocab = usize::try_from(bundle.vocab_size())
        .map_err(|_| EngError::Checkpoint("tokenizer vocabulary exceeds usize".to_string()))?;
    if sampler_vocab == 0 || sampler_vocab > head_vocab {
        return Err(EngError::Checkpoint(format!(
            "sampler vocabulary {sampler_vocab} is outside 1..={head_vocab}, the width of the model head"
        )));
    }
    Ok(CudaRules {
        eos: Arc::from(bundle.eos_token_ids()),
        sampler_vocab,
    })
}

/// Builds the executor and its first session over the leaked GGUF owners. No CUDA value crosses
/// a thread boundary: the model is the one the calling thread planned from, moved in.
fn make(
    stage: &dyn Fn(&'static str),
    planned: PlannedStart,
    mut guard: BuildGuard,
) -> Result<(GgufExecutor, GgufSession), EngError> {
    let PlannedStart {
        model,
        positions,
        rules,
        identity: _identity,
        weights_hex,
        text_identity,
        load,
        slots,
        max_seqs,
        prefix_reuse,
        kv_cache,
    } = planned;
    let planned_slots = load.context.plan.slots_per_layer();
    let index_format = load.context.index_format;
    let began = Instant::now();
    stage("the CUDA context");
    let projector = CudaProjector::new()?;
    let stream = projector.context().stream()?;
    // LEAK: the owners are leaked for the process lifetime, giving the step `'static` borrows.
    // From the first leak a failure leaves the card loaded, so the one-engine flag is pinned here.
    guard.commit();
    let projector: &'static CudaProjector = Box::leak(Box::new(projector));
    let stream: &'static DeviceStream = Box::leak(Box::new(stream));
    let ctx: &'static CudaContext = projector.context();
    let model: &'static GgufModel = Box::leak(Box::new(model));
    let shape = model.config().model_shape()?;
    let layers = model.config().layers();
    stage("the GGUF trunk");
    let trunk: &'static GgufTrunk<'static> = Box::leak(Box::new(GgufTrunk::upload_with_final(
        model,
        ctx,
        stream,
        0..layers,
    )?));
    stage("the decode step");
    let step_rows = crate::family::step::qualified_direct_rows(max_seqs);
    let mut step =
        GgufStep::new_with_rows_index(ctx, stream, trunk, positions, step_rows, index_format)?;
    step.step_mut().set_phase_clock(phases::clock(ctx, layers)?);
    let step_context_bytes = u64::try_from(step.step().state_plan.bytes()?.context_bytes())
        .map_err(|_| EngError::MemoryPlan("GGUF state context bytes overflow".into()))?;
    let mut owner = GgufMoeOwner::new(&step, slots)?;
    owner.set_phase_clock(step.step().clock.clone());
    let (device_expert_bytes, host_expert_bytes, host_staging_bytes) =
        owner.bank_and_staging_bytes();
    eprintln!(
        "flash-next gguf cuda: {slots} expert slots per layer built (an LRU bank; a \
         routed expert outside it is refilled from the files at the step); the memory plan sized \
         {planned_slots}"
    );
    let (adopted, dev, _) = staged_budget::staged_load_args(
        &load,
        step_context_bytes,
        device_expert_bytes,
        host_staging_bytes,
    );
    let ledger = ResourceLedger::adopt_cuda_load(
        ctx,
        &adopted,
        dev,
        (host_expert_bytes, host_staging_bytes),
    )?;
    owner.bind_resource_ledger(&ledger);
    stage("the host feeds");
    let ngram = Box::leak(Box::new(model.ngram()?));
    let feeds = GgufTokenFeeds::new(model, ngram, ple_threads())?;
    if rules.sampler_vocab == 0 {
        return Err(EngError::Checkpoint(
            "Flash-Next CUDA: the sampler vocabulary must be above 0".to_string(),
        ));
    }
    let rope_digest = step.step().rope_digest();
    let card = GgufCardDevice::new(step, owner);
    let share_disk = prefix_reuse && super::resume::on();
    let park = card.open_mixed_park(&weights_hex, &text_identity, kv_cache.as_ref(), share_disk)?;
    let driver = TokenDriver::new(
        card,
        feeds,
        driver_shape(&shape, layers, positions, rules.sampler_vocab),
    )?;
    let device = FlashDeviceStep::new(driver)?.with_load_identity(
        weights_hex.clone(),
        index_format,
        rope_digest,
    );
    let shape = device.snapshot_shape();
    let (prefix_limits, disk, armed) = staged_disk_config(
        prefix_reuse,
        super::resume::on(),
        kv_cache.as_ref(),
        weights_hex,
        &text_identity,
        &shape,
    )?;
    let has_disk = disk.is_some();
    let (executor, session) = finish_pooled_step_host_with_ledger(
        device,
        rules.eos.to_vec(),
        rules.sampler_vocab,
        1,
        max_seqs,
        true,
        shape,
        prefix_limits,
        disk,
        park,
        ledger,
    )?;
    eprintln!(
        "flash-next gguf cuda: ready in {:.1} s, {positions} positions, {max_seqs} named \
         session(s), prefix reuse {} (disk {}, store limits {:?})",
        began.elapsed().as_secs_f64(),
        if armed { "on" } else { "off" },
        if has_disk { "on" } else { "off" },
        executor.prefix_limits()
    );
    Ok((executor, session))
}

/// The profiling test's build: [`make`] on the calling thread, behind the one-engine guard.
#[cfg(all(test, feature = "native-cuda", target_os = "linux"))]
pub(in crate::family::qwen::flash_next) fn build_for_test(
    planned: PlannedStart,
) -> Result<(GgufExecutor, GgufSession), EngError> {
    make(&|_| {}, planned, BuildGuard::acquire()?)
}

/// Starts the engine thread, which builds the executor ([`make`]) and its first session there.
/// Thus no executor type leaves this module: the pack's start spawns from its own module the same
/// way. The planned values move in, and no CUDA value crosses the boundary.
pub(in super::super) fn spawn(
    planned: PlannedStart,
    prefill_chunk: usize,
    ready_note: ReadyNote,
    guard: BuildGuard,
) -> Result<(Engine, u32), EngError> {
    let positions = planned.positions;
    let (engine, context_limit) = spawn_planned_engine::<GgufExecutor, _>(
        prefill_chunk,
        ready_note,
        "the card",
        move |stages, announce| {
            let (executor, session) = make(&|name| stages.begin(name), planned, guard)?;
            announce(u32::try_from(positions).unwrap_or(u32::MAX));
            Ok((executor, session))
        },
    )?;
    Ok((engine, context_limit))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::family::{
        mem::{HostMemory, PhysicalMemoryDomain, ResourceCategory},
        qwen::flash_next::{
            load::gguf::{plan::Card, smallmodel::write_small, staged_budget::routed_budget},
            moe::context_budget::KvFormat,
        },
        step::layout::QsaIndexFormat,
    };

    #[test]
    #[ignore = "needs a GPU (about 2 GiB)"]
    fn staged_gguf_executor_adopts_ledger_with_single_counted_index_keys() {
        check_ledger(None);
    }

    #[test]
    #[ignore = "needs a GPU in a separate process (about 2 GiB)"]
    fn staged_gguf_executor_accounts_requested_slots() {
        check_ledger(Some(14));
    }

    fn check_ledger(requested: Option<u32>) {
        let small = write_small(7);
        let model = GgufModel::open(&small.first).unwrap().unwrap();
        let layers = model.config().layers();
        let slots = model.expert_slot_floor(requested);
        assert_eq!(
            slots,
            requested.map_or(model.config().top_k() + 1, |n| n as usize)
        );
        let positions = 128usize;
        let routed = routed_budget(&model, 0..layers, slots).unwrap();
        let max_rec = (0..layers)
            .map(|l| {
                crate::family::qwen::flash_next::load::gguf::expert_layout::ExpertLayout::for_layer(
                    &model, l,
                )
                .unwrap()
                .bytes
            })
            .max()
            .unwrap();
        let expected_staging =
            crate::family::expert_bank::pinned_region::pinned_stage_and_id_bytes(
                model.config().top_k(),
                max_rec,
            )
            .unwrap();
        let index_format = QsaIndexFormat::from_env().unwrap();
        let load = model
            .load_plan_staged(Card {
                free_vram: 8 << 30,
                host: HostMemory::from_pair(32 << 30, 24 << 30),
                ring_budget: 0,
            })
            .unwrap()
            .with_index_format(index_format)
            .at_context(positions as u64, KvFormat::F16, slots)
            .unwrap();
        let guard = BuildGuard::acquire().unwrap();
        let (executor, _session) = make(
            &|_| {},
            PlannedStart {
                slots,
                model,
                positions,
                rules: CudaRules {
                    eos: Arc::from([]),
                    sampler_vocab: 8,
                },
                identity: PrefixIdentity::default(),
                weights_hex: String::new(),
                text_identity: TokenizerIdentity {
                    tokenizer_json: [0; 32],
                    tokenizer_config_json: [0; 32],
                    chat_template_jinja: [0; 32],
                    generation_config_json: [0; 32],
                },
                load,
                max_seqs: 1,
                prefix_reuse: false,
                kv_cache: None,
            },
            guard,
        )
        .unwrap();
        let ledger = executor
            .resource_ledger_arc()
            .expect("staged GGUF executor ledger must be populated");
        let snap = ledger.snapshot();
        assert_eq!(
            snap.category(
                PhysicalMemoryDomain::DiscreteDevice,
                ResourceCategory::GlobalKv
            )
            .backed_bytes,
            load.kv_bytes
        );
        assert_eq!(
            snap.category(
                PhysicalMemoryDomain::DiscreteDevice,
                ResourceCategory::DenseWeights
            )
            .backed_bytes,
            load.trunk_bytes
        );
        assert_eq!(
            snap.category(
                PhysicalMemoryDomain::DiscreteDevice,
                ResourceCategory::ExpertWeights
            )
            .backed_bytes,
            routed.stacks as u64
        );
        assert_eq!(
            snap.category(
                PhysicalMemoryDomain::HostRam,
                ResourceCategory::StagingBuffers
            )
            .pinned_bytes,
            expected_staging as u64
        );
        assert_eq!(
            snap.category(
                PhysicalMemoryDomain::HostRam,
                ResourceCategory::ExpertWeights
            )
            .pinned_bytes,
            0
        );
    }
}
/// The executor [`make`] builds, on a card, with and without the feed's read-ahead hint.
///
/// The staged start binds the tokenizer to the protocol of a model of the family. The small model's
/// geometry does not match that protocol, so no test reaches [`make`] through the factory. The
/// hinted executor is [`make`]'s own, built as the ledger test above builds it. The unhinted one
/// cannot be: `make` takes no hint, and its build guard pins one engine to a process. So this test
/// builds it owner for owner from `make`'s body, without the guard. It also omits the ledger the
/// start adopts, which counts memory and feeds no token.
#[cfg(all(test, feature = "native-cuda", target_os = "linux"))]
mod feed_tests {
    use super::*;
    use crate::{
        family::{
            executor::GenerationState,
            mem::HostMemory,
            qwen::flash_next::{
                load::gguf::{plan::Card, smallmodel::write_small},
                moe::context_budget::KvFormat,
            },
            sampler::Sampler,
            step::layout::QsaIndexFormat,
        },
        tokenizer::{IncrementalDecoder, Tokenizer},
    };

    const POSITIONS: usize = 1024;
    const STEPS: u32 = 16;
    /// The eight-byte byte-level tokenizer of the GGUF device tests.
    const TOKENIZER_JSON: &str = r#"{"version":"1.0","truncation":null,"padding":null,"added_tokens":[],"normalizer":null,"pre_tokenizer":{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":false,"use_regex":false},"post_processor":{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":false,"use_regex":false},"decoder":{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":false,"use_regex":false},"model":{"type":"BPE","dropout":null,"unk_token":null,"continuing_subword_prefix":null,"end_of_word_suffix":null,"fuse_unk":false,"byte_fallback":false,"ignore_merges":false,"vocab":{"a":0,"b":1,"c":2,"d":3,"e":4,"f":5,"g":6,"h":7},"merges":[]}}"#;

    fn rules() -> CudaRules {
        CudaRules {
            eos: Arc::from(vec![7u32]),
            sampler_vocab: 8,
        }
    }

    fn identity() -> PrefixIdentity {
        PrefixIdentity::pinned("gguf-start-weights", "gguf-start-tok", "gguf-start-tmpl")
    }

    fn zero_text_identity() -> TokenizerIdentity {
        TokenizerIdentity {
            tokenizer_json: [0; 32],
            tokenizer_config_json: [0; 32],
            chat_template_jinja: [0; 32],
            generation_config_json: [0; 32],
        }
    }

    #[test]
    fn staged_disk_config_respects_prefix_reuse_and_opens_host_store_with_kv_cache() {
        let dir = tempfile::tempdir().expect("temp dir");
        let shape = SnapshotShape::from_visits(
            None,
            None,
            vec![crate::family::step::snapshot::VisitSnapshotShape {
                row_shape: crate::family::kv_format::KvRowShape {
                    heads_kv: 2,
                    head_dim: 64,
                },
                k_format: crate::family::kv_format::KvFormat::F16,
                v_format: Some(crate::family::kv_format::KvFormat::F16),
                window: None,
                indexer: None,
            }],
        );
        let kv = KvCacheSettings {
            enabled: Some(true),
            dir: Some(dir.path().join("kv")),
            quota_bytes: Some(256 << 20),
        };
        let text_id = zero_text_identity();
        let (limits_off, disk_off, armed_off) = staged_disk_config(
            false,
            true,
            Some(&kv),
            "weights-a".to_string(),
            &text_id,
            &shape,
        )
        .expect("disabled prefix_reuse");
        assert_eq!(limits_off, StoreLimits::NONE);
        assert!(disk_off.is_none());
        assert!(!armed_off);

        let (limits_switch_off, disk_switch_off, armed_switch_off) = staged_disk_config(
            true,
            false,
            Some(&kv),
            "weights-a".to_string(),
            &text_id,
            &shape,
        )
        .expect("disabled resume switch");
        assert_eq!(limits_switch_off, StoreLimits::NONE);
        assert!(disk_switch_off.is_none());
        assert!(!armed_switch_off);

        let (limits_on, disk_on, armed_on) = staged_disk_config(
            true,
            true,
            Some(&kv),
            "weights-a".to_string(),
            &text_id,
            &shape,
        )
        .expect("armed with kv_cache");
        assert_eq!(limits_on, POOLED_PREFIX_LIMITS);
        assert!(
            disk_on.is_some(),
            "expected HostStoreDisk under kv_cache.dir"
        );
        assert!(armed_on);
    }

    /// The settled memory plan the start hands [`make`], as the ledger test above builds one.
    fn load_plan(model: &GgufModel, positions: usize) -> LoadPlan {
        let slots = model.config().top_k() + 1;
        model
            .load_plan_staged(Card {
                free_vram: 8 << 30,
                host: HostMemory::from_pair(32 << 30, 24 << 30),
                ring_budget: 0,
            })
            .expect("the staged plan")
            .with_index_format(QsaIndexFormat::from_env().expect("the index format"))
            .at_context(positions as u64, KvFormat::F16, slots)
            .expect("the plan at the context")
    }

    /// [`make`]'s build, owner for owner, with the one difference the test reads: the feed does
    /// not ask for its rows ahead of reading them. No build guard is taken, so this can follow
    /// [`make`] in one process; the ledger `make` adopts at the end is not part of the build.
    fn build_unhinted(
        model: GgufModel,
        index_format: QsaIndexFormat,
    ) -> (GgufExecutor, GgufSession) {
        build_unhinted_at(model, index_format, POSITIONS, 1)
    }

    fn build_unhinted_at(
        model: GgufModel,
        index_format: QsaIndexFormat,
        positions: usize,
        max_seqs: usize,
    ) -> (GgufExecutor, GgufSession) {
        let projector: &'static CudaProjector =
            Box::leak(Box::new(CudaProjector::new().expect("the card")));
        let ctx = projector.context();
        let stream: &'static DeviceStream = Box::leak(Box::new(ctx.stream().expect("a stream")));
        let model: &'static GgufModel = Box::leak(Box::new(model));
        let shape = model.config().model_shape().expect("the model's shape");
        let layers = model.config().layers();
        let trunk: &'static GgufTrunk<'static> = Box::leak(Box::new(
            GgufTrunk::upload_with_final(model, ctx, stream, 0..layers).expect("the trunk"),
        ));
        let step_rows = crate::family::step::qualified_direct_rows(max_seqs);
        let step =
            GgufStep::new_with_rows_index(ctx, stream, trunk, positions, step_rows, index_format)
                .expect("the decode step");
        let owner = GgufMoeOwner::new(&step, shape.moe.top_k() + 1).expect("the expert owner");
        let ngram = Box::leak(Box::new(model.ngram().expect("the n-gram table")));
        let feeds = GgufTokenFeeds::without_read_ahead(model, ngram, ple_threads())
            .expect("the token feed");
        let driver = TokenDriver::new(
            GgufCardDevice::new(step, owner),
            feeds,
            driver_shape(&shape, layers, positions, rules().sampler_vocab),
        )
        .expect("the token driver");
        let device = FlashDeviceStep::new(driver).expect("the pooled device adapter");
        let shape = device.snapshot_shape();
        crate::family::step::pooled_host::finish_pooled_step_host(
            device,
            rules().eos.to_vec(),
            rules().sampler_vocab,
            1,
            max_seqs,
            true,
            shape,
            StoreLimits::NONE,
            None,
            None,
        )
        .expect("the executor")
    }

    #[test]
    #[ignore = "needs a GPU (about 2 GiB)"]
    fn the_executor_the_start_builds_serves_the_same_greedy_tokens_with_and_without_the_read_ahead_hint()
     {
        let small = write_small(7);
        let index_format = QsaIndexFormat::from_env().expect("the index format");
        let tok = Tokenizer::from_bytes(TOKENIZER_JSON.as_bytes()).expect("tokenizer");
        let open = || {
            GgufModel::open(&small.first)
                .expect("the small model opens")
                .expect("a GGUF model")
        };
        // Tokens of the eight-byte vocabulary: none is the stop id 7 the rules name.
        let prompt: Vec<u32> = (0..96u32).map(|i| i % 7).collect();
        let run = |exec: &mut GgufExecutor, st: &mut GgufSession| -> Vec<u32> {
            exec.reset(st).expect("reset");
            exec.prefill(st, &prompt).expect("prefill");
            let mut g =
                GenerationState::with_sampler(IncrementalDecoder::new(&tok), Sampler::greedy())
                    .with_max_tokens(STEPS);
            let mut out = Vec::with_capacity(STEPS as usize);
            loop {
                let batch = exec.decode(st, &mut g).expect("decode");
                out.extend(batch.tokens);
                if batch.finish.is_some() {
                    break;
                }
            }
            out
        };

        let positions = POSITIONS;
        let model = open();
        let (mut hinted_exec, mut hinted_st) = make(
            &|_| {},
            PlannedStart {
                slots: model.expert_slot_floor(None),
                model,
                positions,
                rules: rules(),
                identity: identity(),
                weights_hex: "gguf-start-weights".to_string(),
                text_identity: zero_text_identity(),
                load: load_plan(&open(), positions),
                max_seqs: 1,
                prefix_reuse: false,
                kv_cache: None,
            },
            BuildGuard::acquire().expect("the build guard"),
        )
        .expect("the start builds the executor");
        let hinted = run(&mut hinted_exec, &mut hinted_st);

        let (mut unhinted_exec, mut unhinted_st) = build_unhinted(open(), index_format);
        let unhinted = run(&mut unhinted_exec, &mut unhinted_st);

        assert!(
            !hinted.is_empty(),
            "the executor decodes at least one token"
        );
        assert_eq!(
            hinted, unhinted,
            "the hint changes no greedy token of the executor the start builds"
        );
        eprintln!(
            "gguf start: the executor `make` builds over the small model serves {} greedy tokens, \
             the same without the read-ahead hint: {:?}",
            hinted.len(),
            hinted
        );
    }

    /// Two pooled sessions swapped through one Flash-Next device produce the same greedy
    /// continuations as two serial runs of the same prompts.
    #[test]
    #[ignore = "needs a GPU (about 2 GiB) and two CUDA adapter leases"]
    fn pooled_sessions_swap_independent_flash_next_state() {
        use crate::family::executor::ExecutorOps;

        let small = write_small(7);
        let index_format = QsaIndexFormat::from_env().expect("the index format");
        let tok = Tokenizer::from_bytes(TOKENIZER_JSON.as_bytes()).expect("tokenizer");
        let open = || {
            GgufModel::open(&small.first)
                .expect("the small model opens")
                .expect("a GGUF model")
        };
        let prompt_a: Vec<u32> = (0..24u32).map(|i| (i * 3 + 1) % 7).collect();
        let prompt_b: Vec<u32> = (0..20u32).map(|i| (i * 5 + 2) % 7).collect();
        let decode_steps = 8u32;

        let run_serial = |exec: &mut GgufExecutor, st: &mut GgufSession, prompt: &[u32]| {
            exec.reset(st).expect("reset");
            exec.prefill(st, prompt).expect("prefill");
            let mut g =
                GenerationState::with_sampler(IncrementalDecoder::new(&tok), Sampler::greedy())
                    .with_max_tokens(decode_steps);
            let mut out = Vec::new();
            loop {
                let batch = exec.decode(st, &mut g).expect("decode");
                out.extend(batch.tokens);
                if batch.finish.is_some() {
                    break;
                }
            }
            out
        };

        let (mut serial_exec, mut serial_st) = build_unhinted_at(open(), index_format, 4096, 1);
        let serial_a = run_serial(&mut serial_exec, &mut serial_st, &prompt_a);
        let serial_b = run_serial(&mut serial_exec, &mut serial_st, &prompt_b);

        let (mut pooled_exec, mut first) = build_unhinted_at(open(), index_format, 4096, 2);
        let mut second = pooled_exec.new_session().expect("second pooled session");
        pooled_exec.reset(&mut first).expect("reset a");
        pooled_exec.reset(&mut second).expect("reset b");
        pooled_exec
            .prefill(&mut first, &prompt_a)
            .expect("prefill a");
        pooled_exec
            .prefill(&mut second, &prompt_b)
            .expect("prefill b");
        let mut ga =
            GenerationState::with_sampler(IncrementalDecoder::new(&tok), Sampler::greedy())
                .with_max_tokens(decode_steps);
        let mut gb =
            GenerationState::with_sampler(IncrementalDecoder::new(&tok), Sampler::greedy())
                .with_max_tokens(decode_steps);
        let mut pooled_a = Vec::new();
        let mut pooled_b = Vec::new();
        loop {
            let a = pooled_exec.decode(&mut first, &mut ga).expect("decode a");
            pooled_a.extend(a.tokens);
            let b = pooled_exec.decode(&mut second, &mut gb).expect("decode b");
            pooled_b.extend(b.tokens);
            if a.finish.is_some() && b.finish.is_some() {
                break;
            }
            if (a.finish.is_some() && pooled_a.is_empty())
                || (b.finish.is_some() && pooled_b.is_empty())
            {
                break;
            }
        }
        assert_eq!(
            pooled_a, serial_a,
            "pooled session A diverged from its serial run"
        );
        assert_eq!(
            pooled_b, serial_b,
            "pooled session B diverged from its serial run"
        );
    }

    /// The exact batched window (`decode_window`) over two pooled sessions matches the
    /// single-row serial runs token for token, including rows at different positions.
    #[test]
    #[ignore = "needs a GPU (about 2 GiB) and two CUDA adapter leases"]
    fn batched_decode_window_matches_solo_rows_exactly() {
        use crate::family::executor::ExecutorOps;

        let small = write_small(7);
        let index_format = QsaIndexFormat::from_env().expect("the index format");
        let tok = Tokenizer::from_bytes(TOKENIZER_JSON.as_bytes()).expect("tokenizer");
        let open = || {
            GgufModel::open(&small.first)
                .expect("the small model opens")
                .expect("a GGUF model")
        };
        let prompt_a: Vec<u32> = (0..24u32).map(|i| (i * 3 + 1) % 7).collect();
        let prompt_b: Vec<u32> = (0..20u32).map(|i| (i * 5 + 2) % 7).collect();
        let decode_steps = 6u32;
        let max_tokens = 64u32;
        let mk_gen = || {
            GenerationState::with_sampler(IncrementalDecoder::new(&tok), Sampler::greedy())
                .with_max_tokens(max_tokens)
        };
        let run_solo =
            |exec: &mut GgufExecutor, st: &mut GgufSession, prompt: &[u32]| -> Vec<u32> {
                exec.reset(st).expect("reset");
                exec.prefill(st, prompt).expect("prefill");
                let mut g = mk_gen();
                let mut out = Vec::new();
                for _ in 0..decode_steps {
                    let batch = exec.decode(st, &mut g).expect("decode");
                    out.extend(batch.tokens);
                    if batch.finish.is_some() {
                        break;
                    }
                }
                out
            };

        let (mut serial_exec, mut serial_st) = build_unhinted_at(open(), index_format, 4096, 1);
        let serial_a = run_solo(&mut serial_exec, &mut serial_st, &prompt_a);
        let serial_b = run_solo(&mut serial_exec, &mut serial_st, &prompt_b);

        let (mut pooled_exec, first) = build_unhinted_at(open(), index_format, 4096, 2);
        let second = pooled_exec.new_session().expect("second pooled session");
        let mut sessions = [first, second];
        for (session, prompt) in sessions.iter_mut().zip([&prompt_a, &prompt_b]) {
            pooled_exec.reset(session).expect("reset");
            pooled_exec.prefill(session, prompt).expect("prefill");
        }
        let mut gens = [mk_gen(), mk_gen()];
        let mut pooled = [Vec::new(), Vec::new()];
        let mut active = vec![0usize, 1usize];
        for _ in 0..decode_steps {
            if active.is_empty() {
                break;
            }
            let mut taken_sessions: Vec<Option<&mut GgufSession>> =
                sessions.iter_mut().map(Some).collect();
            let mut taken_gens: Vec<Option<&mut GenerationState>> =
                gens.iter_mut().map(Some).collect();
            let mut row_sessions: Vec<&mut GgufSession> = Vec::with_capacity(active.len());
            let mut row_gens: Vec<&mut GenerationState> = Vec::with_capacity(active.len());
            for &i in &active {
                row_sessions.push(taken_sessions[i].take().expect("active session"));
                row_gens.push(taken_gens[i].take().expect("active generation"));
            }
            drop(taken_sessions);
            drop(taken_gens);
            let rows = pooled_exec
                .decode_window(&mut row_sessions, &mut row_gens)
                .expect("batched window");
            assert_eq!(
                rows.len(),
                active.len(),
                "the window returns one result per row"
            );
            let mut finished = Vec::new();
            for (row, &index) in rows.into_iter().zip(active.iter()) {
                let batch = row.expect("window row decode");
                pooled[index].extend(batch.tokens);
                if batch.finish.is_some() {
                    finished.push(index);
                }
            }
            active.retain(|index| !finished.contains(index));
        }
        let pooled_a = std::mem::take(&mut pooled[0]);
        let pooled_b = std::mem::take(&mut pooled[1]);
        assert_eq!(
            pooled_a, serial_a,
            "batched window row A diverged from its solo run"
        );
        assert_eq!(
            pooled_b, serial_b,
            "batched window row B diverged from its solo run"
        );
        eprintln!(
            "flash-next gguf exact window: rows A={:?} B={:?} match solo",
            pooled_a, pooled_b
        );
    }

    /// A ten-session window chunks at the runtime qualified direct width and every row matches
    /// its single-row serial run token for token over several rounds.
    #[test]
    #[ignore = "needs a GPU (about 3 GiB) and two CUDA adapter leases"]
    fn batched_decode_window_chunks_ten_sessions_and_matches_solo() {
        use super::super::resume;
        use crate::family::executor::ExecutorOps;

        let small = write_small(7);
        let index_format = QsaIndexFormat::from_env().expect("the index format");
        assert!(
            resume::on(),
            "fresh-state parity execution requires default-on prefix resume"
        );
        let tok = Tokenizer::from_bytes(TOKENIZER_JSON.as_bytes()).expect("tokenizer");
        let open = || {
            GgufModel::open(&small.first)
                .expect("the small model opens")
                .expect("a GGUF model")
        };
        let count = 10usize;
        let positions = 32768usize;
        let prompts: Vec<Vec<u32>> = (0..count)
            .map(|s| {
                let len = 16 + (s % 7);
                (0..len as u32)
                    .map(|i| (i * (s as u32 + 3) + s as u32) % 7)
                    .collect()
            })
            .collect();
        let decode_steps = 4u32;
        let max_tokens = 64u32;
        let mk_gen = || {
            GenerationState::with_sampler(IncrementalDecoder::new(&tok), Sampler::greedy())
                .with_max_tokens(max_tokens)
        };
        // Both references start from the full-zero reset; the reason is on
        // `resume::reset_full_zero`, and default-on resume is restored before any execution.
        let reset_fresh = |exec: &mut GgufExecutor, st: &mut GgufSession| {
            resume::reset_full_zero(exec, st).expect("full-zero fresh reset");
        };
        let run_solo =
            |exec: &mut GgufExecutor, st: &mut GgufSession, prompt: &[u32]| -> Vec<u32> {
                reset_fresh(exec, st);
                exec.prefill(st, prompt).expect("prefill");
                let mut g = mk_gen();
                let mut out = Vec::new();
                for _ in 0..decode_steps {
                    let batch = exec.decode(st, &mut g).expect("decode");
                    out.extend(batch.tokens);
                    if batch.finish.is_some() {
                        break;
                    }
                }
                out
            };

        let (mut serial_exec, mut serial_st) =
            build_unhinted_at(open(), index_format, positions, 1);
        let mut serial_states = Vec::with_capacity(count);
        let serial: Vec<Vec<u32>> = prompts
            .iter()
            .map(|prompt| {
                let out = run_solo(&mut serial_exec, &mut serial_st, prompt);
                let state = serial_exec
                    .export_session_snapshot(&mut serial_st)
                    .expect("export serial state")
                    .expect("Flash-Next supports full snapshots");
                let repeat = serial_exec
                    .export_session_snapshot(&mut serial_st)
                    .expect("repeat serial state export")
                    .expect("Flash-Next supports full snapshots");
                assert!(
                    repeat.buffer() == state.buffer(),
                    "serial row {} complete snapshot export changed bytes",
                    serial_states.len()
                );
                serial_states.push(state);
                out
            })
            .collect();

        let (mut pooled_exec, first) = build_unhinted_at(open(), index_format, positions, count);
        let mut sessions = vec![first];
        for _ in 1..count {
            sessions.push(pooled_exec.new_session().expect("another pooled session"));
        }
        for (session, prompt) in sessions.iter_mut().zip(&prompts) {
            reset_fresh(&mut pooled_exec, session);
            pooled_exec.prefill(session, prompt).expect("prefill");
        }
        let mut gens: Vec<GenerationState> = (0..count).map(|_| mk_gen()).collect();
        let mut pooled: Vec<Vec<u32>> = vec![Vec::new(); count];
        let mut active: Vec<usize> = (0..count).collect();
        for _ in 0..decode_steps {
            if active.is_empty() {
                break;
            }
            let mut taken_sessions: Vec<Option<&mut GgufSession>> =
                sessions.iter_mut().map(Some).collect();
            let mut taken_gens: Vec<Option<&mut GenerationState>> =
                gens.iter_mut().map(Some).collect();
            let mut row_sessions: Vec<&mut GgufSession> = Vec::with_capacity(active.len());
            let mut row_gens: Vec<&mut GenerationState> = Vec::with_capacity(active.len());
            for &i in &active {
                row_sessions.push(taken_sessions[i].take().expect("active session"));
                row_gens.push(taken_gens[i].take().expect("active generation"));
            }
            drop(taken_sessions);
            drop(taken_gens);
            let rows = pooled_exec
                .decode_window(&mut row_sessions, &mut row_gens)
                .expect("batched window");
            assert_eq!(
                rows.len(),
                active.len(),
                "the window returns one result per row"
            );
            let mut finished = Vec::new();
            for (row, &index) in rows.into_iter().zip(active.iter()) {
                let batch = row.expect("window row decode");
                pooled[index].extend(batch.tokens);
                if batch.finish.is_some() {
                    finished.push(index);
                }
            }
            active.retain(|index| !finished.contains(index));
        }
        for (index, (got, want)) in pooled.iter().zip(&serial).enumerate() {
            assert_eq!(
                got, want,
                "batched window row {index} diverged from its solo run"
            );
        }
        for (index, session) in sessions.iter_mut().enumerate() {
            let got_state = pooled_exec
                .export_session_snapshot(session)
                .expect("export pooled state")
                .expect("Flash-Next supports full snapshots");
            let repeat = pooled_exec
                .export_session_snapshot(session)
                .expect("repeat pooled state export")
                .expect("Flash-Next supports full snapshots");
            assert!(
                repeat.buffer() == got_state.buffer(),
                "pooled row {index} complete snapshot export changed bytes"
            );
            let want_state = &serial_states[index];
            assert_eq!(
                got_state.fed(),
                want_state.fed(),
                "row {index} fed position"
            );
            assert_eq!(
                got_state.first_stored_rows(),
                want_state.first_stored_rows(),
                "row {index} attention-row metadata"
            );
            assert!(
                got_state.shape().same_layout(want_state.shape()),
                "row {index} snapshot layout differs"
            );
            if got_state.buffer() != want_state.buffer() {
                assert_eq!(
                    got_state.buffer().len(),
                    want_state.buffer().len(),
                    "row {index} snapshot byte length"
                );
                let offset = got_state
                    .buffer()
                    .iter()
                    .zip(want_state.buffer())
                    .position(|(got, want)| got != want)
                    .expect("different snapshot bytes have a first difference");
                let mut start = 0usize;
                let mut region = None;
                for part in got_state
                    .shape()
                    .parts(got_state.fed())
                    .expect("snapshot region layout")
                {
                    let end = start + part.bytes;
                    if (start..end).contains(&offset) {
                        region = Some((part.kind, start, end));
                        break;
                    }
                    start = end;
                }
                let diag_dir = std::env::var_os("FIFI_FLASH_COMPOSED_DIAG_DIR")
                    .map(std::path::PathBuf::from)
                    .unwrap_or_else(std::env::temp_dir);
                std::fs::create_dir_all(&diag_dir).expect("create snapshot diagnostic directory");
                let stem = diag_dir.join(format!(
                    "flash-next-full-state-row{index}-pid{}",
                    std::process::id()
                ));
                std::fs::write(stem.with_extension("got.bin"), got_state.buffer())
                    .expect("write got snapshot diagnostic");
                std::fs::write(stem.with_extension("want.bin"), want_state.buffer())
                    .expect("write want snapshot diagnostic");
                std::fs::write(
                    stem.with_extension("shape.txt"),
                    format!("{:#?}", got_state.shape()),
                )
                .expect("write snapshot shape diagnostic");
                eprintln!(
                    "row {index} complete-state first difference: offset={offset} region={region:?} got={:02x} want={:02x} dumps={stem:?}",
                    got_state.buffer()[offset],
                    want_state.buffer()[offset]
                );
            }
            assert!(
                got_state.buffer() == want_state.buffer(),
                "row {index} complete state payload differs ({} bytes)",
                got_state.payload_bytes()
            );
        }
        eprintln!(
            "flash-next gguf exact window: {} rows (chunked at the runtime direct width) match solo tokens and complete state",
            count
        );
    }

    #[test]
    #[ignore = "needs a GPU (about 2 GiB)"]
    fn the_pooled_gguf_executor_scores_compact_rows_identically_to_logits() {
        use crate::family::scoring::ScoreRequest;
        let small = write_small(7);
        let index_format = QsaIndexFormat::from_env().expect("index format");
        let open = || {
            GgufModel::open(&small.first)
                .expect("small model opens")
                .expect("a GGUF model")
        };
        let prompt = vec![0u32, 1, 2, 3];
        let continuation = vec![4u32, 5, 6];
        let req = ScoreRequest {
            prompt: prompt.clone(),
            continuation: continuation.clone(),
            top_n: 5,
            include_prompt_logprobs: false,
        };
        let (mut exec, mut sess) = build_unhinted_at(open(), index_format, POSITIONS, 1);
        assert!(
            exec.step_supports_compact_scoring(),
            "Flash-Next GGUF pooled executor must activate compact scoring"
        );
        let compact = exec
            .score(&mut sess, &req, &std::sync::atomic::AtomicBool::new(false))
            .expect("compact score");
        let compact_prompt_req = ScoreRequest {
            include_prompt_logprobs: true,
            ..req.clone()
        };
        let compact_prompt = exec
            .score(
                &mut sess,
                &compact_prompt_req,
                &std::sync::atomic::AtomicBool::new(false),
            )
            .expect("compact prompt score");
        // `top_n: 6` forces the full-logits reference path (outside compact `top_n <= 5`).
        let full_prompt_req = ScoreRequest {
            top_n: 6,
            include_prompt_logprobs: true,
            ..req
        };
        let mut reference = exec
            .score(
                &mut sess,
                &full_prompt_req,
                &std::sync::atomic::AtomicBool::new(false),
            )
            .expect("full logits score");
        for row in reference.prompt.iter_mut().flatten() {
            row.top_logprobs.truncate(req.top_n);
        }
        for row in &mut reference.continuation {
            row.top_logprobs.truncate(req.top_n);
        }
        assert!(compact_prompt.prompt[0].is_none());
        let got_prompt: Vec<_> = compact_prompt.prompt[1..]
            .iter()
            .map(|r| r.clone().expect("compact prompt row"))
            .collect();
        let ref_prompt: Vec<_> = reference.prompt[1..]
            .iter()
            .map(|r| r.clone().expect("full prompt row"))
            .collect();
        crate::family::scoring::assert_token_scores_close(&got_prompt, &ref_prompt);
        crate::family::scoring::assert_token_scores_close(
            &compact_prompt.continuation,
            &reference.continuation,
        );
        crate::family::scoring::assert_token_scores_close(
            &compact.continuation,
            &reference.continuation,
        );
    }
}

#[cfg(all(test, feature = "native-cuda", target_os = "linux"))]
mod composed_real_tests;
