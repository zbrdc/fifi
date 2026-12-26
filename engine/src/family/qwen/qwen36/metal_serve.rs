//! Qwen3.6-35B-A3B native Metal backend selection policy, YaRN context ceiling, and serving
//! launcher.
//!
//! Shared Metal admission, prefill-chunk, GGUF selection, and runner-warming helpers remain in
//! `crate::family::step::metal_serve`.

#[cfg(all(feature = "native-metal", target_os = "macos", target_arch = "aarch64"))]
use std::path::Path;
#[cfg(all(feature = "native-metal", target_os = "macos", target_arch = "aarch64"))]
use std::time::Instant;

use crate::EngError;
use crate::family::step::metal_profile::is_qualified_m4_max_profile;
#[cfg(all(feature = "native-metal", target_os = "macos", target_arch = "aarch64"))]
use crate::family::step::metal_profile::probe_metal_device_profile;
#[cfg(all(feature = "native-metal", target_os = "macos", target_arch = "aarch64"))]
use crate::family::step::metal_serve::{
    MetalDiskTierSpec, resolve_metal_prefill_chunk, select_gguf_for_arch,
    warm_and_build_metal_step_executor,
};
use crate::family::yarn_policy::{RopeScaleOverride, scaled_context_ceiling};

/// Default context limit when serving Qwen3.6 via native Metal without an explicit config value.
/// 32,768 positions of FP16 KV across Qwen3.6's 10 attention layers take ~640 MiB.
pub(crate) const METAL_Q36_DEFAULT_CONTEXT_LIMIT: u32 = 32_768;

/// Native (unscaled) maximum context limit admitted by the Qwen3.6 native Metal serving launcher.
/// Opt-in `FIFI_STEP_YARN_FACTOR` extends this ceiling up to `1_048_576` (524,288 at `2.0`).
pub(crate) const METAL_Q36_MAX_CONTEXT_LIMIT: u32 = 262_144;

/// Resolves the maximum admitted context limit for Qwen3.6 on native Metal, extending the native
/// `262_144` ceiling when opt-in YaRN scaling (`FIFI_STEP_YARN_FACTOR`) is configured.
pub(crate) fn resolve_metal_q36_max_context_limit(yarn_override: Option<RopeScaleOverride>) -> u32 {
    scaled_context_ceiling(METAL_Q36_MAX_CONTEXT_LIMIT, yarn_override)
}

/// Backend selection outcome for a Qwen3.6 entry on Apple Silicon builds with `native-metal`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Q36MetalSelection {
    /// Explicit `FIFI_Q36_METAL=1` opt-in.
    ExplicitOptIn,
    /// Automatic default-on for qualified M4 Max GGUF configurations through 256K.
    QualifiedM4MaxDefault,
    /// Explicit `FIFI_Q36_METAL=0` rollback to MLX.
    ExplicitRollback,
    /// Retain MLX default because one or more qualified conditions were not met.
    FallbackMlx(&'static str),
}

impl Q36MetalSelection {
    #[cfg(all(feature = "native-metal", target_os = "macos", target_arch = "aarch64"))]
    fn label(self) -> &'static str {
        match self {
            Self::ExplicitOptIn => "explicit FIFI_Q36_METAL=1",
            Self::QualifiedM4MaxDefault => {
                "default-on [qualified M4 Max; set FIFI_Q36_METAL=0 to roll back to MLX]"
            }
            Self::ExplicitRollback => "rollback FIFI_Q36_METAL=0",
            Self::FallbackMlx(why) => why,
        }
    }
}

/// Pure backend selection policy for Qwen3.6 on Apple Silicon with `native-metal`:
/// - `FIFI_Q36_METAL=1`: force native Metal (routed MoE only).
/// - `FIFI_Q36_METAL=0`: explicit rollback to MLX on all hardware and contexts.
/// - Unset/empty: promote to native Metal only when the entry is routed MoE (`!is_dense`),
///   carries `qwen35moe` GGUF weights, stays within the qualified native context ceiling
///   (`<= 262_144` with no YaRN override), and runs on a qualified Apple M4 Max (`>= 28 GiB`
///   Metal `recommendedMaxWorkingSetSize`). All other configurations retain MLX by default.
pub(crate) fn resolve_q36_metal_selection(
    env_flag: Option<&str>,
    is_dense: bool,
    family_name: &str,
    has_gguf_qwen35moe: bool,
    effective_context_limit: u32,
    has_yarn_override: bool,
    device_profile: Option<(&str, usize)>,
) -> Result<Q36MetalSelection, EngError> {
    match env_flag.map(str::trim) {
        Some("1") => {
            if is_dense {
                return Err(EngError::BadRequest(format!(
                    "engine config: FIFI_Q36_METAL=1 supports routed MoE Qwen3.6 only, not dense {family_name}"
                )));
            }
            Ok(Q36MetalSelection::ExplicitOptIn)
        }
        Some("0") => Ok(Q36MetalSelection::ExplicitRollback),
        None | Some("") => {
            if is_dense {
                return Ok(Q36MetalSelection::FallbackMlx("dense family"));
            }
            if effective_context_limit > METAL_Q36_MAX_CONTEXT_LIMIT || has_yarn_override {
                return Ok(Q36MetalSelection::FallbackMlx(
                    "context above 262,144 or YaRN override requires explicit FIFI_Q36_METAL=1",
                ));
            }
            if !has_gguf_qwen35moe {
                return Ok(Q36MetalSelection::FallbackMlx(
                    "model has no qwen35moe GGUF weights",
                ));
            }
            let Some((device_name, working_set_bytes)) = device_profile else {
                return Ok(Q36MetalSelection::FallbackMlx("Metal device unavailable"));
            };
            if is_qualified_m4_max_profile(device_name, working_set_bytes) {
                Ok(Q36MetalSelection::QualifiedM4MaxDefault)
            } else {
                Ok(Q36MetalSelection::FallbackMlx(
                    "device outside qualified M4 Max >= 28 GiB profile",
                ))
            }
        }
        Some(other) => Err(EngError::BadRequest(format!(
            "engine config: FIFI_Q36_METAL must be 0 or 1, got {other:?}"
        ))),
    }
}

/// Evaluates the Qwen3.6 native Metal selection policy for the live process and model path.
#[cfg(all(feature = "native-metal", target_os = "macos", target_arch = "aarch64"))]
pub(crate) fn q36_metal_selection(
    model_dir: &Path,
    options: Option<&super::settings::Q36Options>,
    spec: crate::family::FamilySpec,
) -> Result<Q36MetalSelection, EngError> {
    let raw = std::env::var("FIFI_Q36_METAL").ok();
    let is_dense = spec.feed_forward.is_some();
    // Fast-path explicit env overrides (`1`, `0`, or invalid value) without probing disk or Metal.
    if let Some(trimmed) = raw.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
        return resolve_q36_metal_selection(
            Some(trimmed),
            is_dense,
            spec.name,
            false,
            0,
            false,
            None,
        );
    }
    if is_dense {
        return Ok(Q36MetalSelection::FallbackMlx("dense family"));
    }
    let effective_context = options
        .and_then(|o| o.context_limit)
        .unwrap_or(METAL_Q36_DEFAULT_CONTEXT_LIMIT);
    let has_yarn_override = crate::family::yarn_policy::env_scale_override()?.is_some();
    if effective_context > METAL_Q36_MAX_CONTEXT_LIMIT || has_yarn_override {
        return resolve_q36_metal_selection(
            None,
            false,
            spec.name,
            false,
            effective_context,
            has_yarn_override,
            None,
        );
    }
    let has_gguf = select_gguf_for_arch(model_dir, "qwen35moe", "Qwen3.6 Metal model").is_ok();
    if !has_gguf {
        return resolve_q36_metal_selection(
            None,
            false,
            spec.name,
            false,
            effective_context,
            false,
            None,
        );
    }
    let profile = probe_metal_device_profile();
    resolve_q36_metal_selection(
        None,
        false,
        spec.name,
        true,
        effective_context,
        false,
        profile.as_ref().map(|(n, w)| (n.as_str(), *w)),
    )
}

/// Starts a Qwen3.6-35B-A3B engine on native Metal (`MetalStepRunner` + shared `SerialDecode`).
#[cfg(all(feature = "native-metal", target_os = "macos", target_arch = "aarch64"))]
pub(crate) fn start_qwen36_entry(
    model_dir: &Path,
    tokenizer_dir: &Path,
    options: Option<&super::settings::Q36Options>,
    prefix_reuse: bool,
    spec: crate::family::FamilySpec,
    selection: Q36MetalSelection,
    ready_note: crate::sched::worker::ReadyNote,
) -> Result<
    (
        crate::family::executor::StartedEngine,
        super::settings::Q36Settings,
    ),
    EngError,
> {
    use super::settings::{
        Backend, Q36Env, Q36Options, Q36Settings, plain_prefix_limits_of, tokenizer_pin,
    };
    use crate::family::engine_announce::spawn_planned_engine;
    use crate::family::executor::StartedEngine;
    use crate::family::session::DecodeSession;
    use crate::family::step::metal_runner::MetalStepRunner;
    use crate::tokenizer::TokenizerBundle;

    let gguf_path = select_gguf_for_arch(model_dir, "qwen35moe", "Qwen3.6 Metal model")?;
    let yarn_override = crate::family::yarn_policy::env_scale_override()?;
    let max_context_limit = resolve_metal_q36_max_context_limit(yarn_override);
    let context_limit = options
        .and_then(|o| o.context_limit)
        .unwrap_or(METAL_Q36_DEFAULT_CONTEXT_LIMIT);
    if !(2..=max_context_limit).contains(&context_limit) {
        let hint = if context_limit > METAL_Q36_MAX_CONTEXT_LIMIT && yarn_override.is_none() {
            "; set FIFI_STEP_YARN_FACTOR (e.g. 2.0 for 524288) to opt into YaRN context extension"
        } else {
            ""
        };
        return Err(EngError::BadRequest(format!(
            "engine config: context_limit must be between 2 and {max_context_limit}, found {context_limit}{hint}"
        )));
    }
    let env_chunk = std::env::var("FIFI_METAL_PREFILL_CHUNK").ok();
    let (max_chunk, chunk_source) = resolve_metal_prefill_chunk(
        env_chunk.as_deref(),
        options.and_then(|o| o.prefill_chunk),
        context_limit,
    )?;

    let bundle = if tokenizer_dir.as_os_str().is_empty() {
        crate::tokenizer::gguf::bundle_from_lone_gguf_for(&gguf_path, crate::family::QWEN_PROTOCOL)?
    } else {
        TokenizerBundle::load_for(
            tokenizer_dir,
            &tokenizer_pin()?,
            crate::family::QWEN_PROTOCOL,
        )?
    };
    let eos = bundle.eos_token_ids().to_vec();
    let sampler_vocab = usize::try_from(bundle.vocab_size())
        .map_err(|_| EngError::Checkpoint("tokenizer vocabulary exceeds usize".to_owned()))?;

    // Construct a minimal validated Q36Settings for server startup / effective-config reporting.
    let mut effective_opts = options.cloned().unwrap_or_else(Q36Options::default);
    effective_opts.context_limit = Some(context_limit);
    if effective_opts.cache_limit_bytes.is_none() {
        effective_opts.cache_limit_bytes = Some(1);
    }
    let mut settings = Q36Settings::new_for_family(
        &gguf_path,
        tokenizer_dir,
        Some(&effective_opts),
        &Q36Env::default(),
        Backend::Mlx,
        spec,
    )?;
    settings.prefix_reuse = prefix_reuse;
    let reuse_limits =
        plain_prefix_limits_of(prefix_reuse, options.and_then(|o| o.prefix_store_entries));

    let cache_rows = (context_limit as usize).saturating_add(1);
    let gguf_for_worker = gguf_path.clone();
    let text_identity = *bundle.identity();
    let kv_cache = settings.kv_cache.clone();
    let yarn_factor = yarn_override.map_or(1.0, |ov| ov.factor);
    let (engine, context_limit) = spawn_planned_engine(
        max_chunk,
        ready_note,
        "q36 metal",
        move |stages, announce| {
            stages.begin("opening Qwen3.6 Metal GGUF");
            let t0 = Instant::now();
            let runner = MetalStepRunner::open_gguf_routed(
                &gguf_for_worker,
                cache_rows,
                max_chunk,
                crate::family::qwen::recipe::ROUTED_EXPERTS,
                crate::family::qwen::recipe::routed_experts_with_override,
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
                    label: "q36 metal",
                    family_dir: "qwen36",
                    adapter: "qwen36.metal",
                    kv_cache: kv_cache.as_ref(),
                    text_identity: &text_identity,
                    numeric_path: format!("metal;kv=f16;yarn={yarn_factor:.4};prefill={max_chunk}"),
                    default_on: false,
                },
            )?;
            let load_s = t0.elapsed().as_secs_f64();
            eprintln!(
                "q36 metal: loaded {} in {load_s:.2}s (selection={}, context_limit={context_limit}, yarn_factor={yarn_factor:.2}, prefill_chunk={max_chunk} [{chunk_source}], metal_live_mib={:.1}{prefix_note})",
                gguf_for_worker.display(),
                selection.label(),
                live_bytes as f64 / (1024.0 * 1024.0),
            );
            announce(context_limit);
            Ok((exec, DecodeSession::default()))
        },
    )?;

    Ok((
        StartedEngine {
            engine,
            bundle,
            context_limit,
        },
        settings,
    ))
}
