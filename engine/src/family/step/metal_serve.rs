//! Opt-in native Metal serving launchers over [`super::metal_runner::MetalStepRunner`],
//! [`crate::family::inkling2::CpuForward`], and the shared [`crate::family::executor::SerialDecode`]
//! executor.
//!
//! Strictly default-OFF behind per-family environment gates (`FIFI_Q36_METAL=1`,
//! `FIFI_MELLUM_METAL=1`, `FIFI_INKLING2_MINI_METAL=1`) while existing MLX serving remains the
//! default fallback until live HTTP serving qualification completes.

use crate::EngError;
use crate::family::yarn_policy::{RopeScaleOverride, scaled_context_ceiling};
use crate::sched::worker::{Engine, ReadyNote};
use crate::tokenizer::TokenizerBundle;
use std::path::Path;
#[cfg(all(feature = "native-metal", target_os = "macos", target_arch = "aarch64"))]
use std::path::PathBuf;
#[cfg(all(feature = "native-metal", target_os = "macos", target_arch = "aarch64"))]
use std::time::Instant;

/// Registered family name for Mellum 2.1 native Metal serving.
pub(crate) const MELLUM_FAMILY: &str = "mellum2_1";

/// Default context limit when serving Mellum 2.1 via native Metal without an explicit config value.
pub(crate) const METAL_MELLUM_DEFAULT_CONTEXT_LIMIT: u32 = 32_768;

/// Maximum native context limit admitted by the Mellum 2.1 native Metal serving launcher.
pub(crate) const METAL_MELLUM_MAX_CONTEXT_LIMIT: u32 = 131_072;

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

/// Validates that the estimated Metal working set (mapped weights + KV cache + recurrent/scratch
/// buffers + [`crate::family::mem::DEVICE`]'s `admission_margin`) fits within the device's
/// `recommendedMaxWorkingSetSize` before allocating multi-GiB KV caches.
pub(crate) fn check_metal_working_set_admission(
    family: &str,
    weights_bytes: usize,
    kv_bytes: usize,
    state_and_scratch_bytes: usize,
    cache_rows: usize,
    working_set_bytes: usize,
) -> Result<(), EngError> {
    if working_set_bytes == 0 {
        return Ok(());
    }
    let runtime_margin = crate::family::mem::DEVICE.admission_margin as usize;
    let required = weights_bytes
        .saturating_add(kv_bytes)
        .saturating_add(state_and_scratch_bytes)
        .saturating_add(runtime_margin);
    if required > working_set_bytes {
        let to_gib = |b: usize| b as f64 / (1024.0 * 1024.0 * 1024.0);
        return Err(EngError::MemoryPlan(format!(
            "{family} metal: requested cache_rows={cache_rows} requires {:.2} GiB (weights {:.2} GiB + KV {:.2} GiB + state/scratch {:.2} GiB + {:.2} GiB headroom), exceeding Metal recommendedMaxWorkingSetSize of {:.2} GiB; lower context_limit or use a host with more unified memory",
            to_gib(required),
            to_gib(weights_bytes),
            to_gib(kv_bytes),
            to_gib(state_and_scratch_bytes),
            to_gib(runtime_margin),
            to_gib(working_set_bytes),
        )));
    }
    Ok(())
}

/// Computes the host byte budget available for kept prefix running states on Metal, bounded by the
/// device's `recommendedMaxWorkingSetSize` headroom beyond already-resident weights, KV caches,
/// and [`crate::family::mem::DEVICE`]'s `admission_margin`.
pub(crate) fn metal_prefix_reuse_budget(
    working_set_bytes: usize,
    live_bytes: usize,
) -> Option<u64> {
    if working_set_bytes == 0 {
        return crate::family::mem::host_store_budget(live_bytes as u64);
    }
    let margin = crate::family::mem::DEVICE.admission_margin as usize;
    let headroom = working_set_bytes
        .saturating_sub(live_bytes)
        .saturating_sub(margin);
    Some(headroom as u64)
}

/// Host admission check for one kept Metal running-state snapshot.
#[cfg(all(feature = "native-metal", target_os = "macos", target_arch = "aarch64"))]
fn admit_metal_kept(bytes: usize) -> Result<(), EngError> {
    const WHAT: &str = "a kept step state";
    match crate::family::mem::HostFacts::read(WHAT, WHAT) {
        Ok(facts) => facts.admit_payload(bytes as u64, WHAT),
        Err(error) => {
            eprintln!(
                "{WHAT}: host facts unavailable ({}); proceeding without the check",
                error.describe()
            );
            Ok(())
        }
    }
}

/// Preferred automatic prefill chunk size for qualified contexts (`<= 262_144`).
/// Qualified on M4 Max Qwen3.6 live HTTP serving (192/192 greedy parity, 1,146–1,218 tok/s 4K
/// prefill, -2.4% prefill energy, -218 ms queued short-request TTFT, 0.436s mid-prefill abort
/// recovery, 12.92/12.99/13.00 ms decode ITL p50/p95/p99).
pub(crate) const METAL_Q36_AUTO_CHUNK_PREFERRED: usize = 1024;

/// Compact automatic prefill chunk size selected above [`METAL_Q36_COMPACT_CHUNK_CONTEXT_THRESHOLD`]
/// to conserve ~151 MiB of Metal scratch when long-context KV caches tighten wired headroom.
pub(crate) const METAL_Q36_AUTO_CHUNK_COMPACT: usize = 512;

/// Context-limit threshold above which automatic chunk selection steps down from 1024 to 512.
pub(crate) const METAL_Q36_COMPACT_CHUNK_CONTEXT_THRESHOLD: u32 = 262_144;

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

/// Selects the automatic Metal prefill chunk size from `context_limit`: prefers `1024` for
/// qualified contexts up to `262_144`, steps down to `512` above `262_144` to preserve wired
/// memory headroom, and clamps to `context_limit` for tiny contexts.
pub(crate) fn auto_metal_prefill_chunk(context_limit: u32) -> usize {
    let preferred = if context_limit > METAL_Q36_COMPACT_CHUNK_CONTEXT_THRESHOLD {
        METAL_Q36_AUTO_CHUNK_COMPACT
    } else {
        METAL_Q36_AUTO_CHUNK_PREFERRED
    };
    preferred.min((context_limit as usize).max(1))
}

/// Resolves the Metal prefill chunk size from an explicit `FIFI_METAL_PREFILL_CHUNK` env override,
/// an explicit config value, or [`auto_metal_prefill_chunk`] when neither is set.
pub(crate) fn resolve_metal_prefill_chunk(
    env_override: Option<&str>,
    config_chunk: Option<u32>,
    context_limit: u32,
) -> Result<(usize, &'static str), EngError> {
    let (chunk, source) = match env_override.map(str::trim).filter(|s| !s.is_empty()) {
        Some(raw) => {
            let parsed = raw.parse::<usize>().map_err(|_| {
                EngError::BadRequest(format!(
                    "engine config: FIFI_METAL_PREFILL_CHUNK must be an integer between 1 and {METAL_MAX_PREFILL_CHUNK}, got {raw:?}"
                ))
            })?;
            (parsed, "env")
        }
        None => match config_chunk {
            Some(v) => ((v as usize).min(METAL_MAX_PREFILL_CHUNK), "config"),
            None => (auto_metal_prefill_chunk(context_limit), "auto"),
        },
    };
    if chunk == 0 || chunk > METAL_MAX_PREFILL_CHUNK {
        return Err(EngError::BadRequest(format!(
            "engine config: Metal prefill chunk must be between 1 and {METAL_MAX_PREFILL_CHUNK}, got {chunk}"
        )));
    }
    Ok((chunk, source))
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
    prefix_reuse: bool,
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
        Backend, Q36Env, Q36Options, Q36Settings, plain_prefix_limits_of, tokenizer_pin,
    };
    use crate::family::session::DecodeSession;
    use crate::sched::worker::spawn_engine_noted;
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
    let reuse_limits = plain_prefix_limits_of(
        prefix_reuse,
        options.and_then(|o| o.prefix_store_entries),
    );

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
        let yarn_factor = yarn_override.map_or(1.0, |ov| ov.factor);
        let live_bytes = runner.live_bytes();
        let working_set = runner.recommended_max_working_set_size().unwrap_or(0);
        let kept_mib = runner.kept_bytes() as f64 / (1024.0 * 1024.0);
        let mut exec = SerialDecode::new(
            MetalTokenStepper::new(runner),
            eos,
            sampler_vocab,
            context_limit as usize,
        );
        let prefix_note = match reuse_limits {
            Some(limits) => {
                let budget = metal_prefix_reuse_budget(working_set, live_bytes);
                let budget_mib = budget.map_or(0.0, |b| b as f64 / (1024.0 * 1024.0));
                exec = exec.with_reuse_limits(max_chunk, budget, admit_metal_kept, limits);
                format!(
                    ", prefix_reuse=true (entries={}, kept_mib={kept_mib:.1}, budget_mib={budget_mib:.1})",
                    limits.entries
                )
            }
            None => ", prefix_reuse=false".to_owned(),
        };
        eprintln!(
            "q36 metal: loaded {} in {load_s:.2}s (context_limit={context_limit}, yarn_factor={yarn_factor:.2}, prefill_chunk={max_chunk} [{chunk_source}], metal_live_mib={:.1}{prefix_note})",
            gguf_for_worker.display(),
            live_bytes as f64 / (1024.0 * 1024.0),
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

/// Returns `true` when `FIFI_MELLUM_METAL=1` opts into native Metal serving for Mellum 2.1.
/// Strictly default-OFF (`false`) when unset or `0`.
pub(crate) fn mellum_metal_selected_from_env() -> Result<bool, EngError> {
    let raw = std::env::var("FIFI_MELLUM_METAL").ok();
    parse_opt_in_flag("FIFI_MELLUM_METAL", raw.as_deref())
}

/// Validates that Mellum 2.1 native Metal serving is available on this build and opted in via
/// `FIFI_MELLUM_METAL=1`.
pub(crate) fn check_mellum_backend() -> Result<(), EngError> {
    let enabled = mellum_metal_selected_from_env()?;
    check_mellum_backend_with(
        cfg!(all(
            feature = "native-metal",
            target_os = "macos",
            target_arch = "aarch64"
        )),
        enabled,
    )
}

fn check_mellum_backend_with(native_metal: bool, enabled: bool) -> Result<(), EngError> {
    if !native_metal {
        return Err(EngError::BadRequest(
            "mellum2_1 serving requires --features native-metal on Apple Silicon with FIFI_MELLUM_METAL=1".to_owned(),
        ));
    }
    if !enabled {
        return Err(EngError::BadRequest(
            "mellum2_1 native Metal serving is opt-in and default-off; set FIFI_MELLUM_METAL=1 to enable".to_owned(),
        ));
    }
    Ok(())
}

/// Returns `true` when `FIFI_INKLING2_MINI_METAL=1` opts into native Metal serving for Inkling 2
/// Mini. Strictly default-OFF (`false`) when unset or `0`.
pub(crate) fn inkling2_mini_metal_selected_from_env() -> Result<bool, EngError> {
    let raw = std::env::var("FIFI_INKLING2_MINI_METAL").ok();
    parse_opt_in_flag("FIFI_INKLING2_MINI_METAL", raw.as_deref())
}

/// Validates that this build supports opt-in native Metal serving for Inkling 2 Mini.
pub(crate) fn check_inkling2_mini_metal_backend() -> Result<(), EngError> {
    check_inkling2_mini_metal_backend_with(cfg!(all(
        feature = "native-metal",
        target_os = "macos",
        target_arch = "aarch64"
    )))
}

fn check_inkling2_mini_metal_backend_with(native_metal: bool) -> Result<(), EngError> {
    if !native_metal {
        return Err(EngError::BadRequest(
            "Inkling 2 Mini Metal serving (FIFI_INKLING2_MINI_METAL=1) requires --features native-metal on Apple Silicon".to_owned(),
        ));
    }
    Ok(())
}

/// Starts a Mellum 2.1 routed-expert GGUF engine on native Metal (`MetalStepRunner` + shared
/// `SerialDecode` with optional warm prefix reuse).
#[cfg(all(feature = "native-metal", target_os = "macos", target_arch = "aarch64"))]
pub(crate) fn start_mellum_entry(
    model_dir: &Path,
    tokenizer_dir: &Path,
    context_limit: Option<u32>,
    prefix_reuse: bool,
    ready_note: ReadyNote,
) -> Result<(Engine, TokenizerBundle, u32), EngError> {
    use super::metal_runner::{MetalStepRunner, MetalTokenStepper};
    use crate::family::executor::{KEPT_LIMITS, SerialDecode};
    use crate::family::session::DecodeSession;
    use crate::sched::worker::spawn_engine_noted;

    check_mellum_backend()?;
    let gguf_path = select_gguf_for_arch(model_dir, "mellum", "Mellum 2.1 Metal model")?;
    let context_limit = context_limit.unwrap_or(METAL_MELLUM_DEFAULT_CONTEXT_LIMIT);
    if !(2..=METAL_MELLUM_MAX_CONTEXT_LIMIT).contains(&context_limit) {
        return Err(EngError::BadRequest(format!(
            "engine config: mellum2_1 context_limit must be between 2 and {METAL_MELLUM_MAX_CONTEXT_LIMIT}, found {context_limit}"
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
    let eos = bundle.eos_token_ids().to_vec();
    let sampler_vocab = usize::try_from(bundle.vocab_size())
        .map_err(|_| EngError::Checkpoint("tokenizer vocabulary exceeds usize".to_owned()))?;
    let reuse_limits = prefix_reuse.then_some(KEPT_LIMITS);

    let cache_rows = (context_limit as usize).saturating_add(1);
    let gguf_for_worker = gguf_path.clone();
    let engine = spawn_engine_noted(max_chunk, ready_note, move |stages| {
        stages.begin("opening Mellum 2.1 Metal GGUF");
        let t0 = Instant::now();
        let mut runner = MetalStepRunner::open_gguf_mellum(&gguf_for_worker, cache_rows, max_chunk)?;
        stages.begin("warming Metal pipelines");
        let warm_n = max_chunk.min(8);
        if warm_n > 1 {
            runner.feed_tokens(&vec![0u32; warm_n], 0)?;
            runner.reset()?;
        }
        let _ = runner.decode_greedy(0, 0)?;
        runner.reset()?;
        let load_s = t0.elapsed().as_secs_f64();
        let live_bytes = runner.live_bytes();
        let working_set = runner.recommended_max_working_set_size().unwrap_or(0);
        let kept_mib = runner.kept_bytes() as f64 / (1024.0 * 1024.0);
        let mut exec = SerialDecode::new(
            MetalTokenStepper::new(runner),
            eos,
            sampler_vocab,
            context_limit as usize,
        );
        let prefix_note = match reuse_limits {
            Some(limits) => {
                let budget = metal_prefix_reuse_budget(working_set, live_bytes);
                let budget_mib = budget.map_or(0.0, |b| b as f64 / (1024.0 * 1024.0));
                exec = exec.with_reuse_limits(max_chunk, budget, admit_metal_kept, limits);
                format!(
                    ", prefix_reuse=true (entries={}, kept_mib={kept_mib:.1}, budget_mib={budget_mib:.1})",
                    limits.entries
                )
            }
            None => ", prefix_reuse=false".to_owned(),
        };
        eprintln!(
            "mellum2_1 metal: loaded {} in {load_s:.2}s (context_limit={context_limit}, prefill_chunk={max_chunk} [{chunk_source}], metal_live_mib={:.1}{prefix_note})",
            gguf_for_worker.display(),
            live_bytes as f64 / (1024.0 * 1024.0),
        );
        Ok((exec, DecodeSession::default()))
    })?;

    Ok((engine, bundle, context_limit))
}

#[cfg(not(all(feature = "native-metal", target_os = "macos", target_arch = "aarch64")))]
pub(crate) fn start_mellum_entry(
    _model_dir: &Path,
    _tokenizer_dir: &Path,
    _context_limit: Option<u32>,
    _prefix_reuse: bool,
    _ready_note: ReadyNote,
) -> Result<(Engine, TokenizerBundle, u32), EngError> {
    check_mellum_backend()?;
    unreachable!("non-Metal mellum2_1 start is rejected by check_mellum_backend")
}

/// Starts an Inkling 2 Mini safetensors engine on native Metal (`CpuForward::enable_metal` +
/// shared `SerialDecode`).
#[cfg(all(feature = "native-metal", target_os = "macos", target_arch = "aarch64"))]
pub(crate) fn start_inkling2_mini_entry(
    model_dir: &Path,
    tokenizer_dir: &Path,
    context: u32,
    ready_note: ReadyNote,
) -> Result<(Engine, TokenizerBundle, u32), EngError> {
    use crate::family::executor::SerialDecode;
    use crate::family::inkling2::CpuForward;
    use crate::family::session::{DecodeSession, TokenStepper};
    use crate::sched::worker::spawn_engine_noted;

    check_inkling2_mini_metal_backend()?;
    let bundle = crate::family::inkling2_mini::factory::load_tokenizer(tokenizer_dir)?;
    let eos = bundle.eos_token_ids().to_vec();
    let vocab_size = bundle.vocab_size();
    let root = model_dir.to_path_buf();

    let engine = spawn_engine_noted(1, ready_note, move |stages| {
        stages.begin("opening Inkling 2 Mini Metal weights");
        let t0 = Instant::now();
        let mut forward = CpuForward::open(&root, context as usize)?;
        forward.validate_tokenizer(vocab_size, &eos)?;
        forward.enable_metal()?;
        stages.begin("warming Metal pipelines");
        let _ = forward.logits(0)?;
        forward.reset()?;
        let load_s = t0.elapsed().as_secs_f64();
        let (live_bytes, live_buffers) = forward.metal_stats();
        let sampler_vocab = forward.vocab_size() as usize;
        eprintln!(
            "inkling2_mini metal: loaded {} in {load_s:.2}s (context_limit={context}, metal_live_mib={:.1}, metal_buffers={live_buffers})",
            root.display(),
            live_bytes as f64 / (1024.0 * 1024.0),
        );
        Ok((
            SerialDecode::new(forward, eos, sampler_vocab, context as usize),
            DecodeSession::default(),
        ))
    })?;

    Ok((engine, bundle, context))
}

#[cfg(not(all(feature = "native-metal", target_os = "macos", target_arch = "aarch64")))]
pub(crate) fn start_inkling2_mini_entry(
    _model_dir: &Path,
    _tokenizer_dir: &Path,
    _context: u32,
    _ready_note: ReadyNote,
) -> Result<(Engine, TokenizerBundle, u32), EngError> {
    check_inkling2_mini_metal_backend()?;
    unreachable!("non-Metal inkling2_mini Metal start is rejected by check_inkling2_mini_metal_backend")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn opt_in_flag_defaults_off_and_rejects_invalid_values() {
        for name in [
            "FIFI_Q36_METAL",
            "FIFI_MELLUM_METAL",
            "FIFI_INKLING2_MINI_METAL",
        ] {
            assert!(!parse_opt_in_flag(name, None).expect("none"));
            assert!(!parse_opt_in_flag(name, Some("")).expect("empty"));
            assert!(!parse_opt_in_flag(name, Some("0")).expect("zero"));
            assert!(parse_opt_in_flag(name, Some("1")).expect("one"));
            assert!(parse_opt_in_flag(name, Some("true")).is_err());
            assert!(parse_opt_in_flag(name, Some("2")).is_err());
        }
    }

    #[test]
    fn mellum_and_inkling_metal_backend_gates_require_metal_and_opt_in() {
        assert!(check_mellum_backend_with(false, false).is_err());
        assert!(check_mellum_backend_with(false, true).is_err());
        assert!(check_mellum_backend_with(true, false).is_err());
        assert!(check_mellum_backend_with(true, true).is_ok());

        assert!(check_inkling2_mini_metal_backend_with(false).is_err());
        assert!(check_inkling2_mini_metal_backend_with(true).is_ok());
    }

    #[test]
    fn metal_prefill_chunk_resolution_defaults_and_bounds() {
        assert_eq!(
            resolve_metal_prefill_chunk(None, None, METAL_Q36_DEFAULT_CONTEXT_LIMIT)
                .expect("auto 32k"),
            (METAL_Q36_AUTO_CHUNK_PREFERRED, "auto")
        );
        assert_eq!(
            resolve_metal_prefill_chunk(None, None, 262_144).expect("auto 256k"),
            (METAL_Q36_AUTO_CHUNK_PREFERRED, "auto")
        );
        assert_eq!(
            resolve_metal_prefill_chunk(None, None, 524_288).expect("auto 512k"),
            (METAL_Q36_AUTO_CHUNK_COMPACT, "auto")
        );
        assert_eq!(
            resolve_metal_prefill_chunk(None, None, 256).expect("auto tiny context"),
            (256, "auto")
        );
        assert_eq!(
            resolve_metal_prefill_chunk(None, Some(128), 32_768).expect("config"),
            (128, "config")
        );
        assert_eq!(
            resolve_metal_prefill_chunk(None, Some(2048), 32_768).expect("clamped config"),
            (METAL_MAX_PREFILL_CHUNK, "config")
        );
        assert_eq!(
            resolve_metal_prefill_chunk(Some("32"), Some(128), 32_768).expect("env override"),
            (32, "env")
        );
        assert_eq!(
            resolve_metal_prefill_chunk(Some("512"), None, 32_768).expect("env 512"),
            (512, "env")
        );
        assert!(resolve_metal_prefill_chunk(None, Some(0), 32_768).is_err());
        assert!(resolve_metal_prefill_chunk(Some("0"), None, 32_768).is_err());
        assert!(resolve_metal_prefill_chunk(Some("1025"), None, 32_768).is_err());
        assert!(resolve_metal_prefill_chunk(Some("abc"), None, 32_768).is_err());
    }

    #[test]
    fn metal_q36_context_ceiling_scales_with_opt_in_yarn() {
        assert_eq!(resolve_metal_q36_max_context_limit(None), 262_144);
        assert_eq!(
            resolve_metal_q36_max_context_limit(Some(RopeScaleOverride::with_factor(2.0))),
            524_288
        );
        assert_eq!(
            resolve_metal_q36_max_context_limit(Some(RopeScaleOverride::with_factor(4.0))),
            1_048_576
        );
    }

    #[test]
    fn metal_working_set_admission_admits_512k_and_refuses_1m_on_31gib_device() {
        let m4_max_31gib = 31usize << 30;
        let weights = 19_038usize << 20; // ~18.59 GiB Q4_K_M GGUF
        let state_scratch = 800usize << 20; // ~0.78 GiB DeltaNet + chunk=512 scratch
        let kv_256k = 10 * 2 * 262_145 * 2 * 256 * 2; // ~5.00 GiB
        let kv_512k = 10 * 2 * 524_289 * 2 * 256 * 2; // ~10.00 GiB
        let kv_1m = 10 * 2 * 1_048_577 * 2 * 256 * 2; // ~20.00 GiB

        check_metal_working_set_admission(
            "qwen",
            weights,
            kv_256k,
            state_scratch,
            262_145,
            m4_max_31gib,
        )
        .expect("256K fits comfortably in 31 GiB working set");
        check_metal_working_set_admission(
            "qwen",
            weights,
            kv_512k,
            state_scratch,
            524_289,
            m4_max_31gib,
        )
        .expect("512K fits in 31 GiB working set");
        let err = check_metal_working_set_admission(
            "qwen",
            weights,
            kv_1m,
            state_scratch,
            1_048_577,
            m4_max_31gib,
        )
        .expect_err("1M exceeds 31 GiB working set");
        assert!(
            matches!(err, EngError::MemoryPlan(ref msg) if msg.contains("recommendedMaxWorkingSetSize")),
            "unexpected error: {err:?}"
        );
    }

    #[test]
    fn metal_prefix_reuse_budget_reflects_remaining_working_set_headroom() {
        let m4_max_31gib = 31usize << 30;
        let margin = crate::family::mem::DEVICE.admission_margin as usize;
        // 32K live (~20.8 GiB) leaves ~9.95 GiB for kept DeltaNet states.
        let live_32k = 21_300usize << 20;
        let b_32k = metal_prefix_reuse_budget(m4_max_31gib, live_32k).expect("32k budget");
        assert_eq!(b_32k as usize, m4_max_31gib - live_32k - margin);
        assert!(b_32k > 8u64 << 30);

        // 512K live (~29.93 GiB) still leaves ~836 MiB (> 126 MiB for 2 kept Qwen3.6 states).
        let live_512k = 30_650usize << 20;
        let b_512k = metal_prefix_reuse_budget(m4_max_31gib, live_512k).expect("512k budget");
        assert_eq!(b_512k as usize, m4_max_31gib - live_512k - margin);
        assert!(b_512k > 500u64 << 20);

        // Saturated working set clamps cleanly to 0 without underflow.
        assert_eq!(
            metal_prefix_reuse_budget(m4_max_31gib, m4_max_31gib),
            Some(0)
        );
    }
}
