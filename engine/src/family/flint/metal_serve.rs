//! Native Metal serving launcher and backend selection policy for Flint (`flint`) GGUF over the
//! shared `crate::family::step::metal_runner::MetalStepRunner` and
//! `crate::family::step::metal_serve::warm_and_build_metal_step_executor`.

use std::path::Path;
#[cfg(all(feature = "native-metal", target_os = "macos", target_arch = "aarch64"))]
use std::time::Instant;

use crate::EngError;
use crate::family::kv_disk::KvCacheSettings;
use crate::family::step::metal_profile::{is_qualified_m4_max_profile, probe_metal_device_profile};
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

/// Backend selection outcome for Flint (`flint`) GGUF native Metal serving.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum FlintMetalSelection {
    /// Explicit `FIFI_FLINT_METAL=1` opt-in.
    ExplicitOptIn,
    /// Automatic default-on for qualified M4 Max configurations within the qualified ceiling.
    QualifiedM4MaxDefault,
    /// Explicit `FIFI_FLINT_METAL=0` rollback/disable.
    ExplicitRollback,
    /// Native Metal unavailable or outside the qualified automatic envelope.
    RequiresOptIn(&'static str),
}

impl FlintMetalSelection {
    #[cfg(all(feature = "native-metal", target_os = "macos", target_arch = "aarch64"))]
    fn label(self) -> &'static str {
        match self {
            Self::ExplicitOptIn => "explicit FIFI_FLINT_METAL=1",
            Self::QualifiedM4MaxDefault => {
                "default-on [qualified M4 Max; set FIFI_FLINT_METAL=0 to disable]"
            }
            Self::ExplicitRollback => "disabled FIFI_FLINT_METAL=0",
            Self::RequiresOptIn(why) => why,
        }
    }
}

/// Pure backend selection policy for Flint GGUF native Metal serving:
/// - The policy refuses Non-Metal builds, except for `--features native-mlx` serving MLX
///   safetensors instead.
/// - `FIFI_FLINT_METAL=1`: explicit opt-in on any Apple Silicon `native-metal` build/context.
/// - `FIFI_FLINT_METAL=0`: explicit rollback/disable on all hardware and contexts.
/// - Unset/empty: enables automatically on qualified M4 Max (`>= 28 GiB` working set) through
///   [`QUALIFIED_DEFAULT_CONTEXT_LIMIT`] (`131_072`). Higher contexts and other Apple Silicon SKUs
///   stay explicit opt-in via `FIFI_FLINT_METAL=1`.
pub(crate) fn resolve_flint_metal_selection(
    native_metal: bool,
    env_flag: Option<&str>,
    effective_context_limit: u32,
    device_profile: Option<(&str, usize)>,
) -> Result<FlintMetalSelection, EngError> {
    if !native_metal {
        return Ok(FlintMetalSelection::RequiresOptIn(
            "flint GGUF native Metal serving requires --features native-metal on Apple Silicon (or set FIFI_FLINT_METAL=1 on a native-metal build)",
        ));
    }
    match env_flag.map(str::trim) {
        Some("1") => Ok(FlintMetalSelection::ExplicitOptIn),
        Some("0") => Ok(FlintMetalSelection::ExplicitRollback),
        None | Some("") => {
            if QUALIFIED_DEFAULT_CONTEXT_LIMIT == 0
                || effective_context_limit > QUALIFIED_DEFAULT_CONTEXT_LIMIT
            {
                return Ok(FlintMetalSelection::RequiresOptIn(
                    "flint GGUF native Metal serving requires FIFI_FLINT_METAL=1 until qualified for this context limit",
                ));
            }
            let Some((device_name, working_set_bytes)) = device_profile else {
                return Ok(FlintMetalSelection::RequiresOptIn(
                    "flint GGUF native Metal serving requires FIFI_FLINT_METAL=1 (Metal device unavailable)",
                ));
            };
            if is_qualified_m4_max_profile(device_name, working_set_bytes) {
                Ok(FlintMetalSelection::QualifiedM4MaxDefault)
            } else {
                Ok(FlintMetalSelection::RequiresOptIn(
                    "flint GGUF native Metal serving requires FIFI_FLINT_METAL=1 outside the qualified M4 Max >= 28 GiB profile",
                ))
            }
        }
        Some(other) => Err(EngError::BadRequest(format!(
            "engine config: FIFI_FLINT_METAL must be 0 or 1, got {other:?}"
        ))),
    }
}

pub(crate) fn check_flint_selection(
    selection: FlintMetalSelection,
) -> Result<FlintMetalSelection, EngError> {
    match selection {
        FlintMetalSelection::ExplicitOptIn | FlintMetalSelection::QualifiedM4MaxDefault => {
            Ok(selection)
        }
        FlintMetalSelection::ExplicitRollback => Err(EngError::BadRequest(
            "flint native Metal serving disabled by FIFI_FLINT_METAL=0; unset FIFI_FLINT_METAL after qualification or set FIFI_FLINT_METAL=1 to enable".to_owned(),
        )),
        FlintMetalSelection::RequiresOptIn(msg) => Err(EngError::BadRequest(msg.to_owned())),
    }
}

/// Validates that Flint GGUF native Metal serving is available on this build and permitted by
/// `FIFI_FLINT_METAL` or the qualified M4 Max default ceiling.
pub(crate) fn check_flint_backend(
    context_limit: Option<u32>,
) -> Result<FlintMetalSelection, EngError> {
    let native_metal = cfg!(all(
        feature = "native-metal",
        target_os = "macos",
        target_arch = "aarch64"
    ));
    let raw = std::env::var("FIFI_FLINT_METAL").ok();
    let effective_context = context_limit.unwrap_or(DEFAULT_CONTEXT_LIMIT);
    let trimmed = raw.as_deref().map(str::trim).filter(|s| !s.is_empty());
    if !native_metal
        || trimmed.is_some()
        || QUALIFIED_DEFAULT_CONTEXT_LIMIT == 0
        || effective_context > QUALIFIED_DEFAULT_CONTEXT_LIMIT
    {
        return check_flint_selection(resolve_flint_metal_selection(
            native_metal,
            trimmed,
            effective_context,
            None,
        )?);
    }
    let profile = probe_metal_device_profile();
    let selection = resolve_flint_metal_selection(
        native_metal,
        None,
        effective_context,
        profile.as_ref().map(|(n, w)| (n.as_str(), *w)),
    )?;
    check_flint_selection(selection)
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
    use crate::family::engine_announce::spawn_planned_engine;
    use crate::family::executor::KEPT_LIMITS;
    use crate::family::session::DecodeSession;
    use crate::family::step::metal_runner::MetalStepRunner;
    use crate::family::step::metal_serve::{
        MetalDiskTierSpec, resolve_metal_prefill_chunk, select_gguf_for_arch,
        warm_and_build_metal_step_executor,
    };

    let selection = check_flint_backend(context_limit)?;
    let selection_label = selection.label();
    let gguf_path = select_gguf_for_arch(model_dir, "flint", "Flint Metal model")?;
    let context_limit = context_limit.unwrap_or(DEFAULT_CONTEXT_LIMIT);
    if !(2..=MAX_CONTEXT_LIMIT).contains(&context_limit) {
        return Err(EngError::BadRequest(format!(
            "engine config: flint context_limit must be between 2 and {MAX_CONTEXT_LIMIT}, found {context_limit}"
        )));
    }
    let env_chunk = std::env::var("FIFI_METAL_PREFILL_CHUNK").ok();
    let (max_chunk, chunk_source) =
        resolve_metal_prefill_chunk(env_chunk.as_deref(), None, context_limit)?;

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
        "flint metal",
        move |stages, announce| {
            stages.begin("opening Flint Metal GGUF");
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
                    label: "flint metal",
                    family_dir: "flint",
                    adapter: "flint.metal",
                    kv_cache: kv_cache.as_ref(),
                    text_identity: &text_identity,
                    numeric_path: format!("metal;kv=f16;prefill={max_chunk}"),
                    default_on: false,
                },
            )?;
            let load_s = t0.elapsed().as_secs_f64();
            eprintln!(
                "flint metal: loaded {} in {load_s:.2}s (selection={selection_label}, context_limit={context_limit}, prefill_chunk={max_chunk} [{chunk_source}], metal_live_mib={:.1}{prefix_note})",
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
fn hybrid_spec_from_mapped(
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
