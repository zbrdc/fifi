//! Opt-in native Metal serving launchers over [`super::metal_runner::MetalStepRunner`] and the
//! shared [`crate::family::executor::SerialDecode`] executor.
//!
//! Strictly default-OFF behind per-family environment gates (`FIFI_Q36_METAL=1`) while existing
//! MLX serving remains the default fallback until live HTTP serving qualification completes.

use crate::EngError;
#[cfg(all(feature = "native-metal", target_os = "macos", target_arch = "aarch64"))]
use std::path::{Path, PathBuf};
#[cfg(all(feature = "native-metal", target_os = "macos", target_arch = "aarch64"))]
use std::time::Instant;

/// Default context limit when serving Qwen3.6 via native Metal without an explicit config value.
/// 32,768 positions of FP16 KV across Qwen3.6's 10 attention layers take ~640 MiB.
pub(crate) const METAL_Q36_DEFAULT_CONTEXT_LIMIT: u32 = 32_768;

/// Maximum context limit admitted by the Qwen3.6 native Metal serving launcher.
pub(crate) const METAL_Q36_MAX_CONTEXT_LIMIT: u32 = 262_144;

/// Default prefill chunk size (amortizes Qwen3.6's 256-expert logical weight reuse for +12.2%
/// 4K prefill throughput and -9.8% GPU / -10.9% total mJ/tok vs 256 at +64 MiB scratch while
/// keeping mid-prefill cancellation recovery at ~0.69s).
pub(crate) const METAL_Q36_DEFAULT_PREFILL_CHUNK: usize = 512;

/// Maximum prefill chunk size admitted by the native Metal serving launcher.
pub(crate) const METAL_MAX_PREFILL_CHUNK: usize = 1024;

/// Maximum GGUF header size admitted when selecting a model file for native Metal serving.
#[cfg(all(feature = "native-metal", target_os = "macos", target_arch = "aarch64"))]
const GGUF_MAX_HEADER_BYTES: u64 = 128 << 20;

/// Parses an opt-in boolean environment variable (`0`/unset/empty => false, `1` => true).
pub(crate) fn parse_opt_in_flag(name: &str, raw: Option<&str>) -> Result<bool, EngError> {
    match raw.map(str::trim) {
        None | Some("") | Some("0") => Ok(false),
        Some("1") => Ok(true),
        Some(other) => Err(EngError::BadRequest(format!(
            "engine config: {name} must be 0 or 1, got {other:?}"
        ))),
    }
}

/// Parses an optional `FIFI_METAL_PREFILL_CHUNK` override (`1..=METAL_MAX_PREFILL_CHUNK`).
pub(crate) fn resolve_metal_prefill_chunk(
    env_override: Option<&str>,
    config_chunk: Option<u32>,
) -> Result<usize, EngError> {
    let chunk = match env_override.map(str::trim).filter(|s| !s.is_empty()) {
        Some(raw) => raw.parse::<usize>().map_err(|_| {
            EngError::BadRequest(format!(
                "engine config: FIFI_METAL_PREFILL_CHUNK must be an integer between 1 and {METAL_MAX_PREFILL_CHUNK}, got {raw:?}"
            ))
        })?,
        None => config_chunk
            .map(|v| (v as usize).min(METAL_MAX_PREFILL_CHUNK))
            .unwrap_or(METAL_Q36_DEFAULT_PREFILL_CHUNK),
    };
    if chunk == 0 || chunk > METAL_MAX_PREFILL_CHUNK {
        return Err(EngError::BadRequest(format!(
            "engine config: Metal prefill chunk must be between 1 and {METAL_MAX_PREFILL_CHUNK}, got {chunk}"
        )));
    }
    Ok(chunk)
}

/// Returns `true` when `FIFI_Q36_METAL=1` opts into native Metal serving for `spec`.
/// Strictly default-OFF (`false`) when unset or `0`.
#[cfg(all(feature = "native-metal", target_os = "macos", target_arch = "aarch64"))]
pub(crate) fn q36_metal_selected_from_env(
    spec: crate::family::FamilySpec,
) -> Result<bool, EngError> {
    let raw = std::env::var("FIFI_Q36_METAL").ok();
    let enabled = parse_opt_in_flag("FIFI_Q36_METAL", raw.as_deref())?;
    if enabled && spec.feed_forward.is_some() {
        return Err(EngError::BadRequest(format!(
            "engine config: FIFI_Q36_METAL=1 supports routed MoE Qwen3.6 only, not dense {}",
            spec.name
        )));
    }
    Ok(enabled)
}

/// Selects the GGUF file matching `expected_arch` from a direct file path or model directory.
#[cfg(all(feature = "native-metal", target_os = "macos", target_arch = "aarch64"))]
pub(crate) fn select_gguf_for_arch(
    model: &Path,
    expected_arch: &str,
    label: &str,
) -> Result<PathBuf, EngError> {
    crate::storage_guard::require_local(model, label)?;
    let (_, files) = crate::family::gguf_select::candidates(model)?;
    let single = files.len() == 1;
    for file in files {
        let header = crate::storage_guard::require_local(&file.path, label)
            .and_then(|()| crate::weights::shared_header(&file.path, GGUF_MAX_HEADER_BYTES));
        match header {
            Ok(header)
                if matches!(
                    header.meta("general.architecture"),
                    Some(crate::weights::MetaValue::String(s)) if s == expected_arch
                ) =>
            {
                return Ok(file.path);
            }
            Err(error) if single => return Err(error),
            _ => {}
        }
    }
    Err(EngError::Checkpoint(format!(
        "{} has no {expected_arch} GGUF weights",
        model.display()
    )))
}

/// Starts a Qwen3.6-35B-A3B engine on native Metal (`MetalStepRunner` + shared `SerialDecode`).
#[cfg(all(feature = "native-metal", target_os = "macos", target_arch = "aarch64"))]
pub(crate) fn start_qwen36_entry(
    model_dir: &Path,
    tokenizer_dir: &Path,
    options: Option<&crate::family::qwen::qwen36::settings::Q36Options>,
    spec: crate::family::FamilySpec,
    ready_note: crate::sched::worker::ReadyNote,
) -> Result<
    (
        crate::family::qwen::flash_next::factory::StartedEngine,
        crate::family::qwen::qwen36::settings::Q36Settings,
    ),
    EngError,
> {
    use super::metal_runner::{MetalStepRunner, MetalTokenStepper};
    use crate::family::executor::SerialDecode;
    use crate::family::qwen::flash_next::factory::StartedEngine;
    use crate::family::qwen::qwen36::settings::{
        Backend, Q36Env, Q36Options, Q36Settings, tokenizer_pin,
    };
    use crate::family::session::DecodeSession;
    use crate::sched::worker::spawn_engine_noted;
    use crate::tokenizer::TokenizerBundle;

    let gguf_path = select_gguf_for_arch(model_dir, "qwen35moe", "Qwen3.6 Metal model")?;
    let context_limit = options
        .and_then(|o| o.context_limit)
        .unwrap_or(METAL_Q36_DEFAULT_CONTEXT_LIMIT);
    if !(2..=METAL_Q36_MAX_CONTEXT_LIMIT).contains(&context_limit) {
        return Err(EngError::BadRequest(format!(
            "engine config: context_limit must be between 2 and {METAL_Q36_MAX_CONTEXT_LIMIT}, found {context_limit}"
        )));
    }
    let env_chunk = std::env::var("FIFI_METAL_PREFILL_CHUNK").ok();
    let max_chunk =
        resolve_metal_prefill_chunk(env_chunk.as_deref(), options.and_then(|o| o.prefill_chunk))?;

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
    let settings = Q36Settings::new_for_family(
        &gguf_path,
        tokenizer_dir,
        Some(&effective_opts),
        &Q36Env::default(),
        Backend::Mlx,
        spec,
    )?;

    let cache_rows = (context_limit as usize).saturating_add(1);
    let gguf_for_worker = gguf_path.clone();
    let engine = spawn_engine_noted(max_chunk, ready_note, move |stages| {
        stages.begin("opening Qwen3.6 Metal GGUF");
        let t0 = Instant::now();
        let mut runner = MetalStepRunner::open_gguf_qwen(&gguf_for_worker, cache_rows, max_chunk)?;
        stages.begin("warming Metal pipelines");
        let warm_n = max_chunk.min(8);
        if warm_n > 1 {
            runner.feed_tokens(&vec![0u32; warm_n], 0)?;
            runner.reset()?;
        }
        let _ = runner.decode_greedy(0, 0)?;
        runner.reset()?;
        let load_s = t0.elapsed().as_secs_f64();
        eprintln!(
            "q36 metal: loaded {} in {load_s:.2}s (context_limit={context_limit}, prefill_chunk={max_chunk}, metal_live_mib={:.1}, buffers={})",
            gguf_for_worker.display(),
            runner.live_bytes() as f64 / (1024.0 * 1024.0),
            runner.live_buffers(),
        );
        let exec = SerialDecode::new(
            MetalTokenStepper::new(runner),
            eos,
            sampler_vocab,
            context_limit as usize,
        );
        Ok((exec, DecodeSession::default()))
    })?;

    Ok((
        StartedEngine {
            engine,
            bundle,
            context_limit,
        },
        settings,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn opt_in_flag_defaults_off_and_rejects_invalid_values() {
        assert!(!parse_opt_in_flag("FIFI_Q36_METAL", None).expect("none"));
        assert!(!parse_opt_in_flag("FIFI_Q36_METAL", Some("")).expect("empty"));
        assert!(!parse_opt_in_flag("FIFI_Q36_METAL", Some("0")).expect("zero"));
        assert!(parse_opt_in_flag("FIFI_Q36_METAL", Some("1")).expect("one"));
        assert!(parse_opt_in_flag("FIFI_Q36_METAL", Some("true")).is_err());
        assert!(parse_opt_in_flag("FIFI_Q36_METAL", Some("2")).is_err());
    }

    #[test]
    fn metal_prefill_chunk_resolution_defaults_and_bounds() {
        assert_eq!(
            resolve_metal_prefill_chunk(None, None).expect("default"),
            METAL_Q36_DEFAULT_PREFILL_CHUNK
        );
        assert_eq!(
            resolve_metal_prefill_chunk(None, Some(128)).expect("config"),
            128
        );
        assert_eq!(
            resolve_metal_prefill_chunk(None, Some(2048)).expect("clamped config"),
            METAL_MAX_PREFILL_CHUNK
        );
        assert_eq!(
            resolve_metal_prefill_chunk(Some("32"), Some(128)).expect("env override"),
            32
        );
        assert_eq!(
            resolve_metal_prefill_chunk(Some("512"), None).expect("env 512"),
            512
        );
        assert!(resolve_metal_prefill_chunk(Some("0"), None).is_err());
        assert!(resolve_metal_prefill_chunk(Some("1025"), None).is_err());
        assert!(resolve_metal_prefill_chunk(Some("abc"), None).is_err());
    }
}
