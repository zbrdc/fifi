//! Qwen3.6-35B-A3B native Metal backend selection policy, YaRN context ceiling, and serving
//! launcher.
//!
//! Shared Metal admission, prefill-chunk, GGUF selection, and runner-warming helpers remain in
//! `crate::family::step::metal_serve`.

use std::path::Path;

use crate::EngError;
#[cfg(all(feature = "native-metal", target_os = "macos", target_arch = "aarch64"))]
use crate::family::step::metal_profile::probe_metal_device_profile;
use crate::family::step::metal_profile::{
    MetalSelection, MetalSelectionPolicy, resolve_metal_selection,
};
#[cfg(all(feature = "native-metal", target_os = "macos", target_arch = "aarch64"))]
use crate::family::step::metal_serve::{
    MetalLaunchSpec, resolve_metal_prefill_chunk_from_env, select_gguf_for_arch,
    spawn_metal_step_engine,
};
use crate::family::yarn_policy::{RopeScaleOverride, scaled_context_ceiling};

/// Default context limit for serving Qwen3.6 via native Metal without an explicit config value.
/// 32,768 positions of FP16 KV across Qwen3.6's 10 attention layers take ~640 MiB.
pub(crate) const METAL_Q36_DEFAULT_CONTEXT_LIMIT: u32 = 32_768;

/// Native (unscaled) maximum context limit admitted by the Qwen3.6 native Metal serving launcher.
/// Opt-in `FIFI_STEP_YARN_FACTOR` extends this ceiling up to `1_048_576` (524,288 at `2.0`).
pub(crate) const METAL_Q36_MAX_CONTEXT_LIMIT: u32 = 262_144;

/// Resolves the maximum admitted context limit for Qwen3.6 on native Metal. Configured opt-in YaRN
/// scaling (`FIFI_STEP_YARN_FACTOR`) extends the native `262_144` ceiling.
pub(crate) fn resolve_metal_q36_max_context_limit(yarn_override: Option<RopeScaleOverride>) -> u32 {
    scaled_context_ceiling(METAL_Q36_MAX_CONTEXT_LIMIT, yarn_override)
}

const METAL_ENV: &str = "FIFI_Q36_METAL";

const METAL_POLICY: MetalSelectionPolicy = MetalSelectionPolicy {
    env_var: METAL_ENV,
    qualified_default_context: METAL_Q36_MAX_CONTEXT_LIMIT,
    require_native_for_opt_in: false,
    non_metal: "native-metal feature not compiled",
    over_context: "context above 262,144 or YaRN override requires explicit FIFI_Q36_METAL=1",
    no_device: "Metal device unavailable",
    outside_profile: "device outside qualified M4 Max >= 28 GiB profile",
    rollback: "FIFI_Q36_METAL=0 explicit rollback; using MLX backend",
};

/// Pure backend selection policy for Qwen3.6 on Apple Silicon with `native-metal`:
/// - `FIFI_Q36_METAL=1`: force native Metal (routed MoE only).
/// - `FIFI_Q36_METAL=0`: explicit rollback to MLX on all hardware and contexts.
/// - Unset/empty: promote to native Metal only for a routed MoE entry (`!is_dense`) that carries
///   `qwen35moe` GGUF weights. Promotion also requires the qualified native context ceiling
///   (`<= 262_144` with no YaRN override). It also requires a qualified Apple M4 Max (`>= 28 GiB`
///   Metal `recommendedMaxWorkingSetSize`). All other configurations retain MLX by default.
pub(crate) fn resolve_q36_metal_selection(
    env_flag: Option<&str>,
    is_dense: bool,
    family_name: &str,
    has_gguf_qwen35moe: bool,
    effective_context_limit: u32,
    has_yarn_override: bool,
    device_profile: Option<(&str, usize)>,
) -> Result<MetalSelection, EngError> {
    let trimmed = env_flag.map(str::trim);
    if is_dense && trimmed == Some("1") {
        return Err(EngError::BadRequest(format!(
            "engine config: FIFI_Q36_METAL=1 supports routed MoE Qwen3.6 only, not dense {family_name}"
        )));
    }
    if is_dense && matches!(trimmed, None | Some("")) {
        return Ok(MetalSelection::Unavailable("dense family"));
    }
    let blocker = has_yarn_override
        .then_some(METAL_POLICY.over_context)
        .or_else(|| (!has_gguf_qwen35moe).then_some("model has no qwen35moe GGUF weights"));
    resolve_metal_selection(
        &METAL_POLICY,
        true,
        env_flag,
        effective_context_limit,
        blocker,
        device_profile,
    )
}

/// Evaluates the Qwen3.6 native Metal selection policy for the live process and model path.
#[cfg(all(feature = "native-metal", target_os = "macos", target_arch = "aarch64"))]
pub(crate) fn q36_metal_selection(
    model_dir: &Path,
    options: Option<&super::settings::Q36Options>,
    spec: crate::family::FamilySpec,
) -> Result<MetalSelection, EngError> {
    let raw = std::env::var(METAL_ENV).ok();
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
        return Ok(MetalSelection::Unavailable("dense family"));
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

/// Builds effective Qwen3.6 settings for native Metal without MLX-only `max_seqs` checks.
pub(crate) fn metal_effective_settings(
    gguf_path: &Path,
    tokenizer_dir: &Path,
    options: Option<&super::settings::Q36Options>,
    context_limit: u32,
    prefix_reuse: bool,
    spec: crate::family::FamilySpec,
) -> Result<super::settings::Q36Settings, EngError> {
    use super::settings::{Backend, Q36Env, Q36Options, Q36Settings};
    let mut opts = options.cloned().unwrap_or_else(Q36Options::default);
    let (max_seqs_set, max_seqs) = (opts.max_seqs.is_some(), opts.max_seqs.unwrap_or(1));
    if max_seqs == 0 {
        return Err(EngError::BadRequest(
            "engine config: max_seqs must be at least 1".to_owned(),
        ));
    }
    if max_seqs > 1 && spec.feed_forward.is_some() {
        return Err(EngError::BadRequest("engine config: max_seqs above 1 requires MoE device routing; the dense family runs one sequence at a time".to_owned()));
    }
    opts.context_limit = Some(context_limit);
    opts.max_seqs = Some(1);
    opts.cache_limit_bytes.get_or_insert(1);
    let mut settings = Q36Settings::new_for_family(
        gguf_path,
        tokenizer_dir,
        Some(&opts),
        &Q36Env::default(),
        Backend::Mlx,
        spec,
    )?;
    settings.prefix_reuse = prefix_reuse;
    settings.max_seqs = max_seqs;
    settings.max_seqs_set = max_seqs_set;
    Ok(settings)
}

/// Starts a Qwen3.6-35B-A3B engine on native Metal (`MetalStepRunner` + shared `SerialDecode`).
#[cfg(all(feature = "native-metal", target_os = "macos", target_arch = "aarch64"))]
pub(crate) fn start_qwen36_entry(
    model_dir: &Path,
    tokenizer_dir: &Path,
    options: Option<&super::settings::Q36Options>,
    prefix_reuse: bool,
    spec: crate::family::FamilySpec,
    selection: MetalSelection,
    ready_note: crate::sched::worker::ReadyNote,
) -> Result<
    (
        crate::family::executor::StartedEngine,
        super::settings::Q36Settings,
    ),
    EngError,
> {
    use super::settings::{plain_prefix_limits_of, tokenizer_pin};
    use crate::family::executor::StartedEngine;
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
    let (max_chunk, chunk_source) =
        resolve_metal_prefill_chunk_from_env(options.and_then(|o| o.prefill_chunk), context_limit)?;

    let bundle = if tokenizer_dir.as_os_str().is_empty() {
        crate::tokenizer::gguf::bundle_from_lone_gguf_for(&gguf_path, crate::family::QWEN_PROTOCOL)?
    } else {
        TokenizerBundle::load_for(
            tokenizer_dir,
            &tokenizer_pin()?,
            crate::family::QWEN_PROTOCOL,
        )?
    };

    let settings = metal_effective_settings(
        &gguf_path,
        tokenizer_dir,
        options,
        context_limit,
        prefix_reuse,
        spec,
    )?;
    let reuse_limits =
        plain_prefix_limits_of(prefix_reuse, options.and_then(|o| o.prefix_store_entries));

    let kv_cache = settings.kv_cache.clone();
    let yarn_factor = yarn_override.map_or(1.0, |ov| ov.factor);
    let (engine, context_limit) = spawn_metal_step_engine(
        MetalLaunchSpec {
            label: "q36 metal",
            open_stage: "opening Qwen3.6 Metal GGUF",
            family_dir: "qwen36",
            adapter: "qwen36.metal",
            selection_note: format!(
                "selection={}, yarn_factor={yarn_factor:.2}",
                selection.label(METAL_ENV, Some("MLX")),
            ),
            gguf_path,
            context_limit,
            max_chunk,
            max_seqs: settings.max_seqs,
            chunk_source,
            bundle: &bundle,
            kv_cache,
            reuse_limits,
            numeric_path: format!("metal;kv=f16;yarn={yarn_factor:.4};prefill={max_chunk}"),
            default_on: false,
            ready_note,
        },
        |path, cache_rows, max_chunk| {
            MetalStepRunner::open_gguf_routed(
                path,
                cache_rows,
                max_chunk,
                crate::family::qwen::recipe::ROUTED_EXPERTS,
                crate::family::qwen::recipe::routed_experts_with_override,
            )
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
