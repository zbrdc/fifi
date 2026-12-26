//! Native Metal serving launcher and backend gate for Muse Glimmer 1.5 (`muse_glimmer`) over
//! the shared `crate::family::step::metal_runner::MetalStepRunner` and
//! `crate::family::step::metal_serve::warm_and_build_metal_step_executor`.

use std::path::Path;
#[cfg(all(feature = "native-metal", target_os = "macos", target_arch = "aarch64"))]
use std::time::Instant;

use crate::EngError;
use crate::family::kv_disk::KvCacheSettings;
use crate::family::step::metal_profile::{MetalSelectionPolicy, probe_metal_backend};
use crate::sched::worker::{Engine, ReadyNote};
use crate::tokenizer::TokenizerBundle;

/// Default context limit for the opt-in Muse Glimmer native Metal launcher.
pub(crate) const DEFAULT_CONTEXT_LIMIT: u32 = 32_768;

/// Maximum native context limit admitted by the opt-in Muse Glimmer native Metal launcher.
pub(crate) const MAX_CONTEXT_LIMIT: u32 = 131_072;

const METAL_ENV: &str = "FIFI_MUSE_METAL";

const METAL_POLICY: MetalSelectionPolicy = MetalSelectionPolicy {
    env_var: METAL_ENV,
    qualified_default_context: 0,
    require_native_for_opt_in: false,
    non_metal: "engine config: Muse Glimmer 1.5 Metal serving requires --features native-metal on Apple Silicon",
    over_context: "engine config: Muse Glimmer 1.5 native Metal serving requires FIFI_MUSE_METAL=1 until Mac qualification completes",
    no_device: "engine config: Muse Glimmer 1.5 native Metal serving requires FIFI_MUSE_METAL=1 until Mac qualification completes",
    outside_profile: "engine config: Muse Glimmer 1.5 native Metal serving requires FIFI_MUSE_METAL=1 until Mac qualification completes",
    rollback: "engine config: Muse Glimmer 1.5 native Metal serving disabled by FIFI_MUSE_METAL=0",
};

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
    let raw = std::env::var(METAL_ENV).ok();
    probe_metal_backend(
        &METAL_POLICY,
        raw.as_deref(),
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
    use crate::family::engine_announce::spawn_planned_engine;
    use crate::family::executor::KEPT_LIMITS;
    use crate::family::session::DecodeSession;
    use crate::family::step::metal_runner::MetalStepRunner;
    use crate::family::step::metal_serve::{
        MetalDiskTierSpec, resolve_metal_prefill_chunk, select_gguf_for_arch,
        warm_and_build_metal_step_executor,
    };

    check_muse_metal_backend(context_limit)?;
    let gguf_path = select_gguf_for_arch(model_dir, ARCH, "Muse Glimmer Metal model")?;
    let context_limit = context_limit.unwrap_or(DEFAULT_CONTEXT_LIMIT);
    let env_chunk = std::env::var("FIFI_METAL_PREFILL_CHUNK").ok();
    let (max_chunk, chunk_source) =
        resolve_metal_prefill_chunk(env_chunk.as_deref(), None, context_limit)?;
    let bundle = TokenizerBundle::load_observed_for(tokenizer_dir, MUSE_GLIMMER_PROTOCOL)?;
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
        "muse_glimmer metal",
        move |stages, announce| {
            stages.begin("opening Muse Glimmer Metal GGUF");
            let t0 = Instant::now();
            let runner = MetalStepRunner::open_gguf_hybrid(
                &gguf_for_worker,
                cache_rows,
                max_chunk,
                hybrid_spec_from_mapped,
            )?;
            stages.begin("warming Metal pipelines");
            let (exec, live_bytes, prefix_note) = warm_and_build_metal_step_executor(
                runner,
                eos,
                sampler_vocab,
                context_limit,
                max_chunk,
                reuse_limits,
                MetalDiskTierSpec {
                    label: "muse_glimmer metal",
                    family_dir: "muse_glimmer",
                    adapter: "muse_glimmer.metal",
                    kv_cache: kv_cache.as_ref(),
                    text_identity: &text_identity,
                    numeric_path: format!("metal;kv=f16;prefill={max_chunk}"),
                    default_on: false,
                },
            )?;
            let load_s = t0.elapsed().as_secs_f64();
            eprintln!(
                "muse_glimmer metal: loaded {} in {load_s:.2}s (selection=FIFI_MUSE_METAL=1, context_limit={context_limit}, prefill_chunk={max_chunk} [{chunk_source}], metal_live_mib={:.1}{prefix_note})",
                gguf_for_worker.display(),
                live_bytes as f64 / (1024.0 * 1024.0),
            );
            announce(context_limit);
            Ok((exec, DecodeSession::default()))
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
