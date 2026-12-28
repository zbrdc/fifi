//! Native Metal serving launcher for Mellum 2.1 (`mellum2_1`) over the shared
//! `crate::family::step::metal_runner::MetalStepRunner` and
//! `crate::family::step::metal_serve::spawn_metal_step_engine`.

use std::path::Path;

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
    use crate::family::executor::KEPT_LIMITS;
    use crate::family::step::metal_runner::MetalStepRunner;
    use crate::family::step::metal_serve::{
        MetalLaunchSpec, resolve_metal_prefill_chunk_from_env, select_gguf_for_arch,
        spawn_metal_step_engine,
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
    let (max_chunk, chunk_source) = resolve_metal_prefill_chunk_from_env(None, context_limit)?;

    // Mellum 2.1 GGUF carries its complete byte-level BPE tokenizer and ChatML/think/tool-call
    // template in the header.
    let _ = tokenizer_dir;
    let bundle = crate::tokenizer::gguf::bundle_from_lone_gguf_for(
        &gguf_path,
        crate::family::MELLUM_PROTOCOL,
    )?;
    let (engine, context_limit) = spawn_metal_step_engine(
        MetalLaunchSpec {
            label: "mellum2_1 metal",
            open_stage: "opening Mellum 2.1 Metal GGUF",
            family_dir: "mellum2_1",
            adapter: "mellum2_1.metal",
            selection_note: format!("selection={selection_label}"),
            gguf_path,
            context_limit,
            max_chunk,
            max_seqs: 1,
            chunk_source,
            bundle: &bundle,
            kv_cache,
            reuse_limits: prefix_reuse.then_some(KEPT_LIMITS),
            numeric_path: format!("metal;kv=f16;prefill={max_chunk}"),
            default_on: false,
            ready_note,
        },
        MetalStepRunner::open_gguf_mellum,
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
