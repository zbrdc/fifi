//! Native Metal serving launcher and backend gate for Muse Glimmer 1.5 (`muse_glimmer`) over
//! the shared `crate::family::step::metal_runner::MetalStepRunner` and
//! `crate::family::step::metal_serve::spawn_metal_step_engine`.

use std::path::Path;

use crate::EngError;
use crate::family::kv_disk::KvCacheSettings;
use crate::family::step::metal_profile::{MetalSelectionPolicy, probe_metal_backend};
use crate::sched::worker::{Engine, ReadyNote};
use crate::tokenizer::TokenizerBundle;

/// Default context limit for the opt-in Muse Glimmer native Metal launcher.
pub(crate) const DEFAULT_CONTEXT_LIMIT: u32 = 32_768;

/// Maximum native context limit admitted by the opt-in Muse Glimmer native Metal launcher.
pub(crate) const MAX_CONTEXT_LIMIT: u32 = 262_144;

const METAL_ENV: &str = "FIFI_MUSE_METAL";

const METAL_POLICY: MetalSelectionPolicy = MetalSelectionPolicy::opt_in_only(
    METAL_ENV,
    "engine config: Muse Glimmer 1.5 Metal serving requires --features native-metal on Apple Silicon",
    "engine config: Muse Glimmer 1.5 native Metal serving requires FIFI_MUSE_METAL=1 until Mac qualification completes",
    "engine config: Muse Glimmer 1.5 native Metal serving disabled by FIFI_MUSE_METAL=0",
);

/// Validates that Muse Glimmer native Metal serving is available on this build and opted in.
/// Native Metal qualification is pending on Apple Silicon, so `FIFI_MUSE_METAL=1` is required.
pub(crate) fn check_muse_metal_backend(context_limit: Option<u32>) -> Result<(), EngError> {
    if cfg!(all(
        feature = "native-metal",
        target_os = "macos",
        target_arch = "aarch64"
    )) {
        let context = context_limit.unwrap_or(DEFAULT_CONTEXT_LIMIT);
        if !(2..=MAX_CONTEXT_LIMIT).contains(&context) {
            return Err(EngError::BadRequest(format!(
                "engine config: Muse Glimmer Metal context_limit must be between 2 and {MAX_CONTEXT_LIMIT}, found {context}"
            )));
        }
    }
    let env = std::env::var(METAL_ENV).ok();
    probe_metal_backend(
        &METAL_POLICY,
        env.as_deref(),
        context_limit,
        DEFAULT_CONTEXT_LIMIT,
    )
    .map(|_| ())
}

/// Starts a Muse Glimmer 1.5 GGUF engine on native Metal (`MetalStepRunner` + shared
/// `SerialDecode` with optional prefix reuse and NVMe persistence).
#[cfg(all(feature = "native-metal", target_os = "macos", target_arch = "aarch64"))]
pub(crate) fn start_muse_entry(
    model_dir: &Path,
    tokenizer_dir: &Path,
    context_limit: Option<u32>,
    prefix_reuse: bool,
    kv_cache: Option<KvCacheSettings>,
    ready_note: ReadyNote,
) -> Result<(Engine, TokenizerBundle, u32), EngError> {
    use super::ARCH;
    use crate::family::MUSE_GLIMMER_PROTOCOL;
    use crate::family::executor::KEPT_LIMITS;
    use crate::family::step::metal_runner::MetalStepRunner;
    use crate::family::step::metal_serve::{
        MetalLaunchSpec, resolve_metal_prefill_chunk_from_env, select_gguf_for_arch,
        spawn_metal_step_engine,
    };

    check_muse_metal_backend(context_limit)?;
    let gguf_path = select_gguf_for_arch(model_dir, ARCH, "Muse Glimmer Metal model")?;
    let context_limit = context_limit.unwrap_or(DEFAULT_CONTEXT_LIMIT);
    let (max_chunk, chunk_source) = resolve_metal_prefill_chunk_from_env(None, context_limit)?;
    let bundle = TokenizerBundle::load_observed_for(tokenizer_dir, MUSE_GLIMMER_PROTOCOL)?;
    let (engine, context_limit) = spawn_metal_step_engine(
        MetalLaunchSpec {
            label: "muse_glimmer metal",
            open_stage: "opening Muse Glimmer Metal GGUF",
            family_dir: "muse_glimmer",
            adapter: "muse_glimmer.metal",
            selection_note: "selection=FIFI_MUSE_METAL=1".to_owned(),
            gguf_path,
            context_limit,
            max_chunk,
            chunk_source,
            bundle: &bundle,
            kv_cache,
            reuse_limits: prefix_reuse.then_some(KEPT_LIMITS),
            numeric_path: format!("metal;kv=f16;prefill={max_chunk}"),
            default_on: false,
            ready_note,
        },
        |path, cache_rows, max_chunk| {
            MetalStepRunner::open_gguf_hybrid(path, cache_rows, max_chunk, hybrid_spec_from_mapped)
        },
    )?;
    Ok((engine, bundle, context_limit))
}

#[cfg(all(feature = "native-metal", target_os = "macos", target_arch = "aarch64"))]
pub(crate) fn hybrid_spec_from_mapped(
    header: &crate::weights::GgufHeader,
    file_bytes: &[u8],
    row_splits: usize,
    slack: usize,
) -> Result<crate::family::step::metal_runner::HybridMetalSpec, EngError> {
    use super::{ARCH, MuseGlimmerGgufSpec};
    use crate::family::step::metal_runner::HybridMetalSpec;
    let spec = MuseGlimmerGgufSpec::from_mapped_bytes(header, file_bytes)?;
    let attn_slot_dims = spec.slot_dims(row_splits);
    let attn_slot_window = spec.slot_windows();
    let layers = spec.layers();
    let sliding_slots = spec.sliding_per_slot(slack)?;
    let position_encoding = spec.position_encoding();
    Ok(HybridMetalSpec {
        family: ARCH,
        context: spec.context,
        block_count: spec.block_count,
        hidden: spec.hidden,
        vocab: spec.vocab,
        eps: spec.eps,
        heads_q: spec.heads_q,
        heads_kv: spec.heads_kv,
        head_dim: spec.head_dim,
        rot_dims: spec.rot_dims,
        freq_base: spec.freq_base,
        freq_base_swa: Some(spec.freq_base_swa),
        gated_queries: true,
        uninterleave_qk: true,
        logit_scale: spec.logit_scale,
        embed_norm_eps: Some(spec.eps),
        final_softcap: spec.final_logit_softcapping,
        moe: None,
        dense_ff: Some(spec.ffn),
        shared_ff: None,
        max_ff: spec.ffn,
        layers,
        attn_slot_dims,
        attn_slot_window,
        attn_slot_swa: spec.is_swa,
        sliding_slots,
        position_encoding,
    })
}

#[cfg(not(all(feature = "native-metal", target_os = "macos", target_arch = "aarch64")))]
pub(crate) fn start_muse_entry(
    _model_dir: &Path,
    _tokenizer_dir: &Path,
    context_limit: Option<u32>,
    _prefix_reuse: bool,
    _kv_cache: Option<KvCacheSettings>,
    _ready_note: ReadyNote,
) -> Result<(Engine, TokenizerBundle, u32), EngError> {
    check_muse_metal_backend(context_limit)?;
    unreachable!("non-Metal Muse Glimmer start is rejected by check_muse_metal_backend")
}

#[cfg(test)]
mod tests {
    use super::{DEFAULT_CONTEXT_LIMIT, MAX_CONTEXT_LIMIT};

    #[test]
    fn metal_context_limits_match_documented_ceiling() {
        assert_eq!(DEFAULT_CONTEXT_LIMIT, 32_768);
        assert_eq!(MAX_CONTEXT_LIMIT, 262_144);
    }
}
