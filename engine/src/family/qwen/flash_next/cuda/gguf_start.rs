//! Builds the executor of the opt-in Flash-Next GGUF serving path (`INFERENCE_FLASH_NEXT_GGUF_SERVE`,
//! `load/gguf/start.rs`) on the engine thread: the GGUF counterpart of `start.rs::make`.
//!
//! Order, each stage announced to the engine state: the CUDA context and its stream; the GGUF
//! trunk, every layer and the final mixer and head, uploaded from the one open model
//! (`GgufTrunk::upload_with_final`); the single-token decode step over the planned context; the
//! routed-expert owner (`top_k + 1` slots: the ten picks and the filler slot); the host feeds
//! (the embedding row and the PLE block); then the token driver over [`GgufCardDevice`] and the
//! executor on top of it, built with prefix resume off.
//!
//! Lifetime: `spawn_engine` needs an executor without a lifetime and the step borrows its owners,
//! so the context, the stream, the model, the trunk and the n-gram rows are `Box::leak`ed once
//! per engine, the pack's convention (`start.rs`). From the first leak a failure leaves the card
//! loaded, so the one-engine flag is committed there.

use std::{sync::Arc, time::Instant};

use super::{
    driver::{DriverShape, TokenDriver},
    executor::{CudaRules, FlashCudaExecutor},
    feeds::StartShape,
    phases,
    staged_device::GgufCardDevice,
    staged_moe::{GgufMoeOwner, GgufStep},
    start::{BuildGuard, ple_threads, register_served_kernels},
};
use crate::{
    EngError,
    family::{
        executor::ExecutorOps,
        mem::{ResourceLedger, moe_context::LoadPlan},
        project::cuda::CudaProjector,
        qwen::flash_next::{
            load::gguf::{
                GgufModel, staged_budget, staged_trunk::GgufTrunk, token_feed::GgufTokenFeeds,
            },
            step::ModelShape,
        },
        session::{DecodeSession, PrefixIdentity},
    },
    kernels::cuda::{CudaContext, DeviceStream},
    sched::worker::{Engine, ReadyNote, spawn_engine_noted},
    tokenizer::TokenizerBundle,
};

/// The executor of one Flash-Next GGUF on a card: the token driver over the GGUF device.
pub(in crate::family::qwen::flash_next) type GgufExecutor =
    FlashCudaExecutor<TokenDriver<GgufCardDevice<'static>, GgufTokenFeeds<'static>>>;

/// What the calling thread hands the engine thread: the model it planned from, the context the
/// caches hold, the tokenizer's limits, the store identity and the settled memory plan (`LoadPlan`).
/// Each is read once, on that thread, so they travel as one value.
pub(in super::super) struct PlannedStart {
    pub(in super::super) model: GgufModel,
    pub(in super::super) positions: usize,
    pub(in super::super) rules: CudaRules,
    pub(in super::super) identity: PrefixIdentity,
    pub(in super::super) load: LoadPlan,
}

/// The sizes the driver checks and splits the layers by, for the GGUF step (the pack's rule:
/// the sampler vocabulary is the tokenizer's, the stream and the PLE embedding the model's).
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

/// The limits the executor reads from the tokenizer bundle, as the pack's start builds them,
/// with the sampler vocabulary checked against the width of the model head: the head is wider
/// (padded ids above the tokenizer's vocabulary) and those ids have no text.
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
) -> Result<(GgufExecutor, DecodeSession), EngError> {
    let PlannedStart {
        model,
        positions,
        rules,
        identity,
        load,
    } = planned;
    let planned_slots = load.context.plan.slots_per_layer();
    let index_format = load.context.index_format;
    let began = Instant::now();
    stage("the CUDA context");
    // The served admission and the Flash-Next kernel registry: how the pack's start opens its card.
    let projector = CudaProjector::new()?;
    register_served_kernels(projector.context())?;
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
    let mut step = GgufStep::new_with_index(ctx, stream, trunk, positions, index_format)?;
    step.step_mut().set_phase_clock(phases::clock(ctx, layers)?);
    let step_context_bytes = u64::try_from(step.step().state_plan.bytes()?.context_bytes())
        .map_err(|_| EngError::MemoryPlan("GGUF state context bytes overflow".into()))?;
    let slots = shape.moe.top_k() + 1;
    let mut owner = GgufMoeOwner::new(&step, slots)?;
    owner.set_phase_clock(step.step().clock.clone());
    let (device_expert_bytes, host_staging_bytes) = owner.bank_and_staging_bytes();
    // The memory plan the calling thread printed sized `planned_slots` experts per layer; this
    // executor builds fewer: an LRU bank of `slots`, refilled from the files on a miss.
    eprintln!(
        "flash-next gguf cuda: {slots} expert slots per layer built (top_k + 1, an LRU bank; a \
         routed expert outside it is refilled from the files at the step); the memory plan sized \
         {planned_slots}"
    );
    stage("the host feeds");
    let ngram = Box::leak(Box::new(model.ngram()?));
    let feeds = GgufTokenFeeds::new(model, ngram, ple_threads())?;
    let driver = TokenDriver::new(
        GgufCardDevice::new(step, owner),
        feeds,
        driver_shape(&shape, layers, positions, rules.sampler_vocab),
    )?;
    let (executor, session) = FlashCudaExecutor::without_prefix_resume(driver, rules, identity)?;
    let (adopted, dev, host) = staged_budget::staged_load_args(
        &load,
        step_context_bytes,
        device_expert_bytes,
        host_staging_bytes,
    );
    let ledger = ResourceLedger::adopt_cuda_load(ctx, &adopted, dev, host);
    let executor = executor.with_resource_ledger(ledger);
    eprintln!(
        "flash-next gguf cuda: ready in {:.1} s, {positions} positions, prefix resume off \
         (store limits {:?})",
        began.elapsed().as_secs_f64(),
        executor.prefix_limits()
    );
    Ok((executor, session))
}

/// The profiling test's build: [`make`] on the calling thread, behind the one-engine guard.
#[cfg(all(test, feature = "native-cuda", target_os = "linux"))]
pub(in crate::family::qwen::flash_next) fn build_for_test(
    planned: PlannedStart,
) -> Result<(GgufExecutor, DecodeSession), EngError> {
    make(&|_| {}, planned, BuildGuard::acquire()?)
}

/// Starts the engine thread, which builds the executor ([`make`]) and its first session there,
/// so no executor type leaves this module: the pack's start spawns from its own module the same
/// way. The planned values move in, and no CUDA value crosses the boundary.
pub(in super::super) fn spawn(
    planned: PlannedStart,
    prefill_chunk: usize,
    ready_note: ReadyNote,
    guard: BuildGuard,
) -> Result<Engine, EngError> {
    spawn_engine_noted(prefill_chunk, ready_note, move |stages| {
        make(&|name| stages.begin(name), planned, guard)
    })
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
        let small = write_small(7);
        let model = GgufModel::open(&small.first).unwrap().unwrap();
        let layers = model.config().layers();
        let slots = model.config().top_k() + 1;
        let positions = 128usize;
        let routed = routed_budget(&model, 0..layers, slots).unwrap();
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
                model,
                positions,
                rules: CudaRules {
                    eos: Arc::from([]),
                    sampler_vocab: 8,
                },
                identity: PrefixIdentity::default(),
                load,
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
            routed.pinned_records as u64
        );
    }
}
/// The executor [`make`] builds, on a card, with and without the feed's read-ahead hint.
///
/// The staged start binds the tokenizer to the protocol of a model of the family, which the small
/// model's geometry is not, so no test reaches [`make`] through the factory. The hinted executor
/// is [`make`]'s own, built as the ledger test above builds it. The unhinted one cannot be:
/// `make` takes no hint, and its build guard pins one engine to a process. So it is built here
/// owner for owner from `make`'s body, without the guard and without the ledger the start
/// adopts, which counts memory and feeds no token.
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
    ) -> (GgufExecutor, DecodeSession) {
        let projector: &'static CudaProjector =
            Box::leak(Box::new(CudaProjector::new().expect("the card")));
        register_served_kernels(projector.context()).expect("the served kernels");
        let ctx = projector.context();
        let stream: &'static DeviceStream = Box::leak(Box::new(ctx.stream().expect("a stream")));
        let model: &'static GgufModel = Box::leak(Box::new(model));
        let shape = model.config().model_shape().expect("the model's shape");
        let layers = model.config().layers();
        let trunk: &'static GgufTrunk<'static> = Box::leak(Box::new(
            GgufTrunk::upload_with_final(model, ctx, stream, 0..layers).expect("the trunk"),
        ));
        let step = GgufStep::new_with_index(ctx, stream, trunk, POSITIONS, index_format)
            .expect("the decode step");
        let owner = GgufMoeOwner::new(&step, shape.moe.top_k() + 1).expect("the expert owner");
        let ngram = Box::leak(Box::new(model.ngram().expect("the n-gram table")));
        let feeds = GgufTokenFeeds::without_read_ahead(model, ngram, ple_threads())
            .expect("the token feed");
        let driver = TokenDriver::new(
            GgufCardDevice::new(step, owner),
            feeds,
            driver_shape(&shape, layers, POSITIONS, rules().sampler_vocab),
        )
        .expect("the token driver");
        FlashCudaExecutor::without_prefix_resume(driver, rules(), identity()).expect("the executor")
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
        let run = |exec: &mut GgufExecutor, st: &mut DecodeSession| -> Vec<u32> {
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
        let (mut hinted_exec, mut hinted_st) = make(
            &|_| {},
            PlannedStart {
                model: open(),
                positions,
                rules: rules(),
                identity: identity(),
                load: load_plan(&open(), positions),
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
}
