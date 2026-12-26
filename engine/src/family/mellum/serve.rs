//! Native Metal serving launcher for Mellum 2.1 (`mellum2_1`) over the shared
//! `crate::family::step::metal_runner::MetalStepRunner` and
//! `crate::family::step::metal_serve::warm_and_build_metal_step_executor`.

use std::path::Path;
#[cfg(all(feature = "native-metal", target_os = "macos", target_arch = "aarch64"))]
use std::time::Instant;

use super::check_mellum_backend;
use crate::EngError;
use crate::family::kv_disk::KvCacheSettings;
use crate::sched::worker::{Engine, ReadyNote};
use crate::tokenizer::TokenizerBundle;

/// Starts a Mellum 2.1 routed-expert GGUF engine on native Metal (`MetalStepRunner` + shared
/// `SerialDecode` with optional warm prefix reuse).
#[cfg(all(feature = "native-metal", target_os = "macos", target_arch = "aarch64"))]
pub(crate) fn start_mellum_entry(
    model_dir: &Path,
    tokenizer_dir: &Path,
    context_limit: Option<u32>,
    prefix_reuse: bool,
    kv_cache: Option<KvCacheSettings>,
    ready_note: ReadyNote,
) -> Result<(Engine, TokenizerBundle, u32), EngError> {
    use super::{ARCH, DEFAULT_CONTEXT_LIMIT, MAX_CONTEXT_LIMIT};
    use crate::family::engine_announce::spawn_planned_engine;
    use crate::family::executor::KEPT_LIMITS;
    use crate::family::session::DecodeSession;
    use crate::family::step::metal_runner::MetalStepRunner;
    use crate::family::step::metal_serve::{
        MetalDiskTierSpec, resolve_metal_prefill_chunk, select_gguf_for_arch,
        warm_and_build_metal_step_executor,
    };

    let selection = check_mellum_backend(context_limit)?;
    let selection_label = selection.label(super::METAL_ENV, None);
    let gguf_path = select_gguf_for_arch(model_dir, ARCH, "Mellum 2.1 Metal model")?;
    let context_limit = context_limit.unwrap_or(DEFAULT_CONTEXT_LIMIT);
    if !(2..=MAX_CONTEXT_LIMIT).contains(&context_limit) {
        return Err(EngError::BadRequest(format!(
            "engine config: mellum2_1 context_limit must be between 2 and {MAX_CONTEXT_LIMIT}, found {context_limit}"
        )));
    }
    let env_chunk = std::env::var("FIFI_METAL_PREFILL_CHUNK").ok();
    let (max_chunk, chunk_source) =
        resolve_metal_prefill_chunk(env_chunk.as_deref(), None, context_limit)?;

    // Mellum 2.1 GGUF carries its complete byte-level BPE tokenizer and ChatML/think/tool-call
    // template in the header.
    let _ = tokenizer_dir;
    let bundle = crate::tokenizer::gguf::bundle_from_lone_gguf_for(
        &gguf_path,
        crate::family::MELLUM_PROTOCOL,
    )?;
    let text_identity = *bundle.identity();
    let eos = bundle.eos_token_ids().to_vec();
    let sampler_vocab = usize::try_from(bundle.vocab_size())
        .map_err(|_| EngError::Checkpoint("tokenizer vocabulary exceeds usize".to_owned()))?;
    let reuse_limits = prefix_reuse.then_some(KEPT_LIMITS);

    let cache_rows = (context_limit as usize).saturating_add(1);
    let gguf_for_worker = gguf_path.clone();
    let (engine, context_limit) = spawn_planned_engine(
        max_chunk,
        ready_note,
        "mellum2_1 metal",
        move |stages, announce| {
            stages.begin("opening Mellum 2.1 Metal GGUF");
            let t0 = Instant::now();
            let runner =
                MetalStepRunner::open_gguf_mellum(&gguf_for_worker, cache_rows, max_chunk)?;
            stages.begin("warming Metal pipelines");
            let (exec, live_bytes, prefix_note) = warm_and_build_metal_step_executor(
                runner,
                eos,
                sampler_vocab,
                context_limit,
                max_chunk,
                reuse_limits,
                MetalDiskTierSpec {
                    label: "mellum2_1 metal",
                    family_dir: "mellum2_1",
                    adapter: "mellum2_1.metal",
                    kv_cache: kv_cache.as_ref(),
                    text_identity: &text_identity,
                    numeric_path: format!("metal;kv=f16;prefill={max_chunk}"),
                    default_on: false,
                },
            )?;
            let load_s = t0.elapsed().as_secs_f64();
            eprintln!(
                "mellum2_1 metal: loaded {} in {load_s:.2}s (selection={selection_label}, context_limit={context_limit}, prefill_chunk={max_chunk} [{chunk_source}], metal_live_mib={:.1}{prefix_note})",
                gguf_for_worker.display(),
                live_bytes as f64 / (1024.0 * 1024.0),
            );
            announce(context_limit);
            Ok((exec, DecodeSession::default()))
        },
    )?;

    Ok((engine, bundle, context_limit))
}

#[cfg(not(all(feature = "native-metal", target_os = "macos", target_arch = "aarch64")))]
pub(crate) fn start_mellum_entry(
    _model_dir: &Path,
    _tokenizer_dir: &Path,
    context_limit: Option<u32>,
    _prefix_reuse: bool,
    _kv_cache: Option<KvCacheSettings>,
    _ready_note: ReadyNote,
) -> Result<(Engine, TokenizerBundle, u32), EngError> {
    check_mellum_backend(context_limit)?;
    unreachable!("non-Metal mellum2_1 start is rejected by check_mellum_backend")
}
