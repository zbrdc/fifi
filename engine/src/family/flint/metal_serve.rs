//! Native Metal serving launcher and backend selection policy for Flint (`flint`) GGUF over the
//! shared `crate::family::step::metal_runner::MetalStepRunner` and
//! `crate::family::step::metal_serve::spawn_metal_step_engine`.

use std::path::Path;

use crate::EngError;
use crate::family::kv_disk::KvCacheSettings;
use crate::family::step::metal_profile::{
    MetalSelection, MetalSelectionPolicy, probe_metal_backend,
};
#[cfg(test)]
use crate::family::step::metal_profile::{check_metal_selection, resolve_metal_selection};
use crate::sched::worker::{Engine, ReadyNote};
use crate::tokenizer::TokenizerBundle;

/// Default context limit for serving Flint GGUF via native Metal without an explicit config value.
pub(crate) const DEFAULT_CONTEXT_LIMIT: u32 = 32_768;

/// Current qualification boundary for default-on Flint GGUF native Metal serving on Apple M4 Max
/// (`>= 28 GiB` working set, not a permanent architectural limit). Contexts above `131_072` up to
/// [`MAX_CONTEXT_LIMIT`] remain explicit opt-in via `FIFI_FLINT_METAL=1` until larger
/// unified-memory Apple Silicon hosts are qualified. `FIFI_FLINT_METAL=0` always disables.
pub(crate) const QUALIFIED_DEFAULT_CONTEXT_LIMIT: u32 = 131_072;

/// Maximum native context limit admitted by the Flint GGUF native Metal serving launcher.
pub(crate) const MAX_CONTEXT_LIMIT: u32 = 262_144;

const METAL_ENV: &str = "FIFI_FLINT_METAL";

const METAL_POLICY: MetalSelectionPolicy = MetalSelectionPolicy {
    env_var: METAL_ENV,
    qualified_default_context: QUALIFIED_DEFAULT_CONTEXT_LIMIT,
    require_native_for_opt_in: false,
    non_metal: "flint GGUF native Metal serving requires --features native-metal on Apple Silicon (or set FIFI_FLINT_METAL=1 on a native-metal build)",
    over_context: "flint GGUF native Metal serving requires FIFI_FLINT_METAL=1 until qualified for this context limit",
    no_device: "flint GGUF native Metal serving requires FIFI_FLINT_METAL=1 (Metal device unavailable)",
    outside_profile: "flint GGUF native Metal serving requires FIFI_FLINT_METAL=1 outside the qualified M4 Max >= 28 GiB profile",
    rollback: "flint native Metal serving disabled by FIFI_FLINT_METAL=0; unset FIFI_FLINT_METAL after qualification or set FIFI_FLINT_METAL=1 to enable",
};

/// Pure backend selection policy for Flint GGUF native Metal serving:
/// - The policy refuses Non-Metal builds, except for `--features native-mlx` serving MLX
///   safetensors instead.
/// - `FIFI_FLINT_METAL=1`: explicit opt-in on any Apple Silicon `native-metal` build/context.
/// - `FIFI_FLINT_METAL=0`: explicit rollback/disable on all hardware and contexts.
/// - Unset/empty: enables automatically on qualified M4 Max (`>= 28 GiB` working set) through
///   [`QUALIFIED_DEFAULT_CONTEXT_LIMIT`] (`131_072`). Higher contexts and other Apple Silicon SKUs
///   stay explicit opt-in via `FIFI_FLINT_METAL=1`.
#[cfg(test)]
pub(crate) fn resolve_flint_metal_selection(
    native_metal: bool,
    env_flag: Option<&str>,
    effective_context_limit: u32,
    device_profile: Option<(&str, usize)>,
) -> Result<MetalSelection, EngError> {
    resolve_metal_selection(
        &METAL_POLICY,
        native_metal,
        env_flag,
        effective_context_limit,
        None,
        device_profile,
    )
}

#[cfg(test)]
pub(crate) fn check_flint_selection(selection: MetalSelection) -> Result<MetalSelection, EngError> {
    check_metal_selection(selection, METAL_POLICY.rollback)
}

/// Validates that Flint GGUF native Metal serving is available on this build and permitted by
/// `FIFI_FLINT_METAL` or the qualified M4 Max default ceiling.
pub(crate) fn check_flint_backend(context_limit: Option<u32>) -> Result<MetalSelection, EngError> {
    let raw = std::env::var(METAL_ENV).ok();
    probe_metal_backend(
        &METAL_POLICY,
        raw.as_deref(),
        context_limit,
        DEFAULT_CONTEXT_LIMIT,
    )
}

/// Starts a Flint GGUF engine on native Metal (`MetalStepRunner` + shared `SerialDecode` with
/// optional warm prefix reuse and framed streaming NVMe persistence).
#[cfg(all(feature = "native-metal", target_os = "macos", target_arch = "aarch64"))]
pub(crate) fn start_flint_entry(
    model_dir: &Path,
    tokenizer_dir: &Path,
    context_limit: Option<u32>,
    prefix_reuse: bool,
    kv_cache: Option<KvCacheSettings>,
    ready_note: ReadyNote,
) -> Result<(Engine, TokenizerBundle, u32), EngError> {
    use crate::family::FLINT_PROTOCOL;
    use crate::family::executor::KEPT_LIMITS;
    use crate::family::step::metal_runner::MetalStepRunner;
    use crate::family::step::metal_serve::{
        MetalLaunchSpec, resolve_metal_prefill_chunk_from_env, select_gguf_for_arch,
        spawn_metal_step_engine,
    };

    let selection = check_flint_backend(context_limit)?;
    let selection_label = selection.label(METAL_ENV, None);
    let gguf_path = select_gguf_for_arch(model_dir, "flint", "Flint Metal model")?;
    let context_limit = context_limit.unwrap_or(DEFAULT_CONTEXT_LIMIT);
    if !(2..=MAX_CONTEXT_LIMIT).contains(&context_limit) {
        return Err(EngError::BadRequest(format!(
            "engine config: flint context_limit must be between 2 and {MAX_CONTEXT_LIMIT}, found {context_limit}"
        )));
    }
    let (max_chunk, chunk_source) = resolve_metal_prefill_chunk_from_env(None, context_limit)?;

    let bundle = if !tokenizer_dir.as_os_str().is_empty()
        && tokenizer_dir.join("tokenizer.json").is_file()
    {
        TokenizerBundle::load_for(
            tokenizer_dir,
            &super::factory::tokenizer_pin(),
            FLINT_PROTOCOL,
        )?
    } else {
        crate::tokenizer::gguf::bundle_from_lone_gguf_for(&gguf_path, FLINT_PROTOCOL)?
    };
    let (engine, context_limit) = spawn_metal_step_engine(
        MetalLaunchSpec {
            label: "flint metal",
            open_stage: "opening Flint Metal GGUF",
            family_dir: "flint",
            adapter: "flint.metal",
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
    use super::recipe::{ARCH, FlintGgufSpec};
    use crate::family::step::{metal_runner::HybridMetalSpec, moe};
    let spec = FlintGgufSpec::from_mapped_bytes(header, file_bytes)?;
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
        freq_base_swa: None,
        gated_queries: false,
        uninterleave_qk: false,
        logit_scale: None,
        embed_norm_eps: None,
        final_softcap: None,
        moe: Some(moe::Dims {
            hidden: spec.hidden,
            inner: spec.expert_ff,
            experts: spec.experts,
            used: spec.experts_used,
            gated_shared: false,
        }),
        dense_ff: (spec.leading_dense > 0).then_some(spec.dense_ff),
        shared_ff: (spec.shared_ff > 0).then_some(spec.shared_ff),
        max_ff: spec.dense_ff.max(spec.shared_ff),
        layers,
        attn_slot_dims,
        attn_slot_window,
        attn_slot_swa: spec.is_swa,
        sliding_slots,
        position_encoding,
    })
}

#[cfg(not(all(feature = "native-metal", target_os = "macos", target_arch = "aarch64")))]
pub(crate) fn start_flint_entry(
    _model_dir: &Path,
    _tokenizer_dir: &Path,
    context_limit: Option<u32>,
    _prefix_reuse: bool,
    _kv_cache: Option<KvCacheSettings>,
    _ready_note: ReadyNote,
) -> Result<(Engine, TokenizerBundle, u32), EngError> {
    check_flint_backend(context_limit)?;
    unreachable!("non-Metal flint GGUF start is rejected by check_flint_backend")
}
