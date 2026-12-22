//! Native Metal serving launchers over [`super::metal_runner::MetalStepRunner`],
//! [`crate::family::inkling::inkling2::CpuForward`], and the shared [`crate::family::executor::SerialDecode`]
//! executor.
//!
//! Qwen3.6-35B-A3B (`qwen3_6_35b_a3b`) GGUF workloads through 256K (`<= 262_144`), Mellum 2.1
//! (`mellum2_1`, launcher in `family::mellum::serve`) GGUF workloads through 32K (`<= 32_768`),
//! and qualified Inkling 2 Mini
//! (`inkling2_mini`, launcher in `family::inkling::inkling2_mini::metal_serve`) safetensors workloads through 256K (`<= 262_144`, F16 KV) promote to native
//! Metal by default on the qualified Apple M4 Max profile (`>= 28 GiB` Metal working set), with
//! explicit rollback via `FIFI_Q36_METAL=0` / `FIFI_MELLUM_METAL=0` / `FIFI_INKLING2_MINI_METAL=0`.
//! Qwen3.6 512K YaRN (`FIFI_STEP_YARN_FACTOR`), Mellum 2.1 above 32K, Inkling 2 Mini above 256K
//! (including 512K Int8 via `FIFI_METAL_INKLING_KV_FORMAT=int8|auto`), non-M4-Max Apple Silicon
//! hardware, and unsupported checkpoint formats or geometries remain opt-in while MLX stays the
//! default fallback.

use crate::EngError;
use crate::family::yarn_policy::{RopeScaleOverride, scaled_context_ceiling};
use std::path::Path;
#[cfg(all(feature = "native-metal", target_os = "macos", target_arch = "aarch64"))]
use std::path::PathBuf;
#[cfg(all(feature = "native-metal", target_os = "macos", target_arch = "aarch64"))]
use std::time::Instant;

#[cfg(test)]
use super::metal_profile::METAL_QUALIFIED_M4_MAX_MIN_WORKING_SET_BYTES;
use super::metal_profile::{is_qualified_m4_max_profile, probe_metal_device_profile};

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
pub(crate) fn admit_metal_kept(bytes: usize) -> Result<(), EngError> {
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

/// Warms a [`super::metal_runner::MetalStepRunner`], wraps it in the shared
/// [`crate::family::executor::SerialDecode`] executor, and arms shared prefix reuse bounded by
/// Per-family identity and policy metadata for opening the shared streaming NVMe disk tier in
/// [`warm_and_build_metal_step_executor`].
#[cfg(all(feature = "native-metal", target_os = "macos", target_arch = "aarch64"))]
pub(crate) struct MetalDiskTierSpec<'a> {
    pub(crate) label: &'static str,
    pub(crate) family_dir: &'static str,
    pub(crate) adapter: &'static str,
    pub(crate) kv_cache: Option<&'a crate::family::kv_disk::KvCacheSettings>,
    pub(crate) text_identity: &'a crate::tokenizer::TokenizerIdentity,
    pub(crate) numeric_path: String,
    pub(crate) default_on: bool,
}

/// Warms a [`MetalStepRunner`]'s Metal compute pipelines (prefill and decode), wraps it in
/// [`SerialDecode`], and optionally attaches bounded warm prefix reuse and framed streaming NVMe
/// persistence using [`metal_prefix_reuse_budget`] and [`admit_metal_kept`].
#[cfg(all(feature = "native-metal", target_os = "macos", target_arch = "aarch64"))]
pub(crate) fn warm_and_build_metal_step_executor(
    mut runner: super::metal_runner::MetalStepRunner,
    eos: Vec<u32>,
    sampler_vocab: usize,
    context_limit: u32,
    max_chunk: usize,
    reuse_limits: Option<crate::family::session::StoreLimits>,
    disk_spec: MetalDiskTierSpec<'_>,
) -> Result<
    (
        crate::family::executor::SerialDecode<super::metal_runner::MetalTokenStepper>,
        usize,
        String,
    ),
    EngError,
> {
    use super::metal_runner::MetalTokenStepper;
    use super::state_disk::{framed_layout_rows, open_serial_disk_tier_framed_row_major};
    use crate::family::executor::SerialDecode;

    let warm_n = max_chunk.min(8);
    if warm_n > 1 {
        runner.feed_tokens(&vec![0u32; warm_n], 0)?;
        runner.reset()?;
    }
    let _ = runner.decode_greedy(0, 0)?;
    runner.reset()?;

    let mut disk_tier_note = String::new();
    let disk_tier = if reuse_limits.is_some() {
        let frame_rows = framed_layout_rows(runner.snapshot_shape(), context_limit as usize)?;
        let opened = open_serial_disk_tier_framed_row_major(
            disk_spec.label,
            disk_spec.family_dir,
            disk_spec.adapter,
            "metal.apple-silicon",
            disk_spec.kv_cache,
            true,
            runner.weights_hex().to_owned(),
            disk_spec.text_identity,
            runner.snapshot_shape(),
            context_limit as usize,
            runner.position_encoding(),
            max_chunk,
            disk_spec.numeric_path,
            frame_rows,
            disk_spec.default_on,
        )?;
        if opened.is_some() {
            let mode = if disk_spec.default_on && disk_spec.kv_cache.is_none() {
                ", auto"
            } else {
                ""
            };
            disk_tier_note = format!(", disk_tier=on (frame_rows={frame_rows}{mode})");
        }
        opened
    } else {
        None
    };

    let live_bytes = runner.live_bytes();
    let working_set = runner.recommended_max_working_set_size().unwrap_or(0);
    let kept_bytes = runner.kept_bytes();
    let kept_mib = kept_bytes as f64 / (1024.0 * 1024.0);
    let ledger = crate::family::mem::resource_ledger::ResourceLedger::from_current_mac(
        (working_set > 0).then_some(working_set as u64),
        (live_bytes as u64).saturating_sub(kept_bytes),
        None,
        false,
        kept_bytes,
        0,
    );
    let mut exec = SerialDecode::new(
        MetalTokenStepper::new(runner),
        eos,
        sampler_vocab,
        context_limit as usize,
    )
    .with_resource_ledger(ledger);
    let prefix_note = match reuse_limits {
        Some(mut limits) => {
            let budget = metal_prefix_reuse_budget(working_set, live_bytes);
            let budget_mib = budget.map_or(0.0, |b| b as f64 / (1024.0 * 1024.0));
            if disk_tier.is_some() {
                limits.entries = limits.entries.max(34);
            }
            exec = exec
                .with_reuse_limits(max_chunk, budget, admit_metal_kept, limits)
                .with_blocks_per_lineage();
            if let Some(tier) = disk_tier {
                exec = exec.with_disk_tier(tier);
            }
            format!(
                ", prefix_reuse=true (entries={}, kept_mib={kept_mib:.1}, budget_mib={budget_mib:.1}{disk_tier_note})",
                limits.entries
            )
        }
        None => ", prefix_reuse=false".to_owned(),
    };
    Ok((exec, live_bytes, prefix_note))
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
    options: Option<&crate::family::qwen::qwen36::settings::Q36Options>,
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
    selection: Q36MetalSelection,
    ready_note: crate::sched::worker::ReadyNote,
) -> Result<
    (
        crate::family::executor::StartedEngine,
        crate::family::qwen::qwen36::settings::Q36Settings,
    ),
    EngError,
> {
    use super::metal_runner::MetalStepRunner;
    use crate::family::engine_announce::spawn_planned_engine;
    use crate::family::executor::StartedEngine;
    use crate::family::qwen::qwen36::settings::{
        Backend, Q36Env, Q36Options, Q36Settings, plain_prefix_limits_of, tokenizer_pin,
    };
    use crate::family::session::DecodeSession;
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
            let runner = MetalStepRunner::open_gguf_qwen(&gguf_for_worker, cache_rows, max_chunk)?;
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::family::flint::metal_serve::{
        FlintMetalSelection, check_flint_selection, resolve_flint_metal_selection,
    };
    use crate::family::inkling::inkling2_mini::metal_serve::{
        InklingMetalKvFormat, InklingMetalSelection, check_inkling2_mini_metal_backend_with,
        inkling2_mini_metal_working_set_estimate, inkling2_mini_metal_working_set_estimate_for,
        is_qualified_inkling2_mini_safetensors, resolve_inkling_metal_disk_tier_default,
        resolve_inkling_metal_global_kv_format, resolve_inkling2_mini_metal_prefix_reuse,
        resolve_inkling2_mini_metal_selection,
    };
    use crate::family::mellum::{
        MellumMetalSelection, check_mellum_selection, resolve_mellum_metal_selection,
    };

    #[test]
    fn opt_in_flag_defaults_off_and_rejects_invalid_values() {
        for name in [
            "FIFI_Q36_METAL",
            "FIFI_MELLUM_METAL",
            "FIFI_INKLING2_MINI_METAL",
            "FIFI_INKLING2_MINI_METAL_PREFIX_REUSE",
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
    fn mellum_and_inkling_metal_backend_gates_policy_and_rollback() {
        let m4_max = Some(("Apple M4 Max", 31usize << 30));
        let m4_max_low_mem = Some(("Apple M4 Max", 24usize << 30));
        let m4_mini = Some(("Apple M4", 16usize << 30));
        let m3_max = Some(("Apple M3 Max", 36usize << 30));

        // Non-Metal builds always refuse regardless of env flag.
        assert!(
            check_mellum_selection(
                resolve_mellum_metal_selection(false, None, 32_768, m4_max)
                    .expect("non-metal none")
            )
            .is_err()
        );
        assert!(
            check_mellum_selection(
                resolve_mellum_metal_selection(false, Some("1"), 32_768, m4_max)
                    .expect("non-metal opt-in")
            )
            .is_err()
        );

        // Qualified M4 Max <= 32,768 promotes to default-on when unset or empty.
        assert_eq!(
            resolve_mellum_metal_selection(true, None, 32_768, m4_max).expect("m4 max 32k"),
            MellumMetalSelection::QualifiedM4MaxDefault
        );
        assert_eq!(
            resolve_mellum_metal_selection(true, Some(""), 4_096, m4_max).expect("m4 max 4k"),
            MellumMetalSelection::QualifiedM4MaxDefault
        );
        assert!(check_mellum_selection(MellumMetalSelection::QualifiedM4MaxDefault).is_ok());

        // Explicit FIFI_MELLUM_METAL=0 rollback disables Metal even on qualified M4 Max.
        let rollback =
            resolve_mellum_metal_selection(true, Some("0"), 32_768, m4_max).expect("rollback");
        assert_eq!(rollback, MellumMetalSelection::ExplicitRollback);
        let rollback_err = check_mellum_selection(rollback).expect_err("rollback refuses");
        assert!(rollback_err.describe().contains("FIFI_MELLUM_METAL=0"));

        // Explicit FIFI_MELLUM_METAL=1 opts in on >32K contexts and other Apple Silicon SKUs.
        assert_eq!(
            resolve_mellum_metal_selection(true, Some("1"), 65_536, m4_mini).expect("opt-in"),
            MellumMetalSelection::ExplicitOptIn
        );
        assert!(check_mellum_selection(MellumMetalSelection::ExplicitOptIn).is_ok());

        // Invalid flag value is rejected.
        assert!(resolve_mellum_metal_selection(true, Some("yes"), 32_768, m4_max).is_err());

        // Contexts above 32,768 and non-qualified SKUs stay opt-in when unset.
        for (label, ctx, dev) in [
            ("64K on M4 Max", 65_536, m4_max),
            ("128K on M4 Max", 131_072, m4_max),
            ("M4 mini 32K", 32_768, m4_mini),
            ("M3 Max 32K", 32_768, m3_max),
            ("M4 Max low working set", 32_768, m4_max_low_mem),
            ("no Metal device", 32_768, None),
        ] {
            let sel = resolve_mellum_metal_selection(true, None, ctx, dev).expect(label);
            assert!(
                matches!(sel, MellumMetalSelection::RequiresOptIn(_)),
                "expected RequiresOptIn for {label}, got {sel:?}"
            );
            assert!(
                check_mellum_selection(sel).is_err(),
                "expected refusal for {label}"
            );
        }

        assert!(check_inkling2_mini_metal_backend_with(false).is_err());
        assert!(check_inkling2_mini_metal_backend_with(true).is_ok());

        // Flint GGUF Metal selection: qualified automatic default-on on M4 Max >= 28 GiB through
        // 128K, explicit =0 rollback, explicit =1 opt-in above 128K or on other Apple Silicon
        // SKUs, and non-Metal refused.
        assert!(
            check_flint_selection(
                resolve_flint_metal_selection(false, Some("1"), 32_768, m4_max).expect("non-metal")
            )
            .is_err()
        );
        for (label, flag, ctx) in [
            ("unset 32K M4 Max", None, 32_768),
            ("empty 64K M4 Max", Some(""), 65_536),
            ("unset 128K M4 Max", None, 131_072),
        ] {
            let sel = resolve_flint_metal_selection(true, flag, ctx, m4_max).expect(label);
            assert_eq!(sel, FlintMetalSelection::QualifiedM4MaxDefault, "{label}");
            assert!(check_flint_selection(sel).is_ok(), "{label}");
        }
        assert_eq!(
            resolve_flint_metal_selection(true, Some("1"), 262_144, m4_mini).expect("opt-in"),
            FlintMetalSelection::ExplicitOptIn
        );
        for (label, ctx, dev) in [
            ("256K on M4 Max", 262_144, m4_max),
            ("M4 mini 32K", 32_768, m4_mini),
            ("M3 Max 32K", 32_768, m3_max),
            ("M4 Max low working set", 32_768, m4_max_low_mem),
            ("no Metal device", 32_768, None),
        ] {
            let sel = resolve_flint_metal_selection(true, None, ctx, dev).expect(label);
            assert!(
                matches!(sel, FlintMetalSelection::RequiresOptIn(_)),
                "expected RequiresOptIn for {label}, got {sel:?}"
            );
            assert!(check_flint_selection(sel).is_err(), "{label}");
        }
        let flint_rollback =
            resolve_flint_metal_selection(true, Some("0"), 32_768, m4_max).expect("rollback");
        assert_eq!(flint_rollback, FlintMetalSelection::ExplicitRollback);
        assert!(
            check_flint_selection(flint_rollback)
                .expect_err("rollback")
                .describe()
                .contains("FIFI_FLINT_METAL=0")
        );
        assert!(resolve_flint_metal_selection(true, Some("yes"), 32_768, m4_max).is_err());
    }

    #[test]
    fn inkling_metal_default_selection_policy_and_rollback() {
        let m4_max = Some(("Apple M4 Max", 31usize << 30));
        let m4_max_28g = Some(("Apple M4 Max", 28usize << 30));
        let m4_max_low_mem = Some(("Apple M4 Max", 27usize << 30));
        let m4_pro = Some(("Apple M4 Pro", 36usize << 30));
        let m4_mini = Some(("Apple M4", 16usize << 30));
        let m3_max = Some(("Apple M3 Max", 36usize << 30));

        // 1. Qualified safetensors + M4 Max >= 28 GiB + context <= 262,144 -> default-on when unset/empty.
        for (label, flag, ctx, dev) in [
            ("unset 1K M4 Max 31G", None, 1_024, m4_max),
            ("empty 32K M4 Max 31G", Some(""), 32_768, m4_max),
            ("unset 64K M4 Max 31G", None, 65_536, m4_max),
            ("unset 128K M4 Max 31G", None, 131_072, m4_max),
            ("unset 256K M4 Max 31G", None, 262_144, m4_max),
            ("unset 256K M4 Max 28G", None, 262_144, m4_max_28g),
        ] {
            let sel =
                resolve_inkling2_mini_metal_selection(true, flag, true, ctx, dev).expect(label);
            assert_eq!(sel, InklingMetalSelection::QualifiedM4MaxDefault, "{label}");
            assert!(sel.use_metal(), "{label}");
        }

        // 2. Explicit FIFI_INKLING2_MINI_METAL=0 rolls back to MLX on all profiles and builds.
        for (native, ctx, dev) in [
            (true, 262_144, m4_max),
            (true, 32_768, m4_max),
            (true, 1_024, m4_max),
            (false, 32_768, None),
        ] {
            let sel = resolve_inkling2_mini_metal_selection(native, Some("0"), true, ctx, dev)
                .expect("rollback");
            assert_eq!(sel, InklingMetalSelection::ExplicitRollback);
            assert!(!sel.use_metal());
        }

        // 3. Explicit FIFI_INKLING2_MINI_METAL=1 opts in on supported native-metal builds (incl. >256K / other SKUs),
        //    and refuses when native-metal is not compiled.
        assert_eq!(
            resolve_inkling2_mini_metal_selection(true, Some("1"), true, 524_288, m4_max)
                .expect("opt-in 512K"),
            InklingMetalSelection::ExplicitOptIn
        );
        assert_eq!(
            resolve_inkling2_mini_metal_selection(true, Some("1"), true, 65_536, m4_mini)
                .expect("opt-in 64K non-M4-Max"),
            InklingMetalSelection::ExplicitOptIn
        );
        assert_eq!(
            resolve_inkling2_mini_metal_selection(true, Some("1"), false, 32_768, m3_max)
                .expect("opt-in explicit"),
            InklingMetalSelection::ExplicitOptIn
        );
        assert!(
            resolve_inkling2_mini_metal_selection(false, Some("1"), true, 32_768, None).is_err()
        );

        // 4. Invalid env flag is rejected.
        assert!(
            resolve_inkling2_mini_metal_selection(true, Some("yes"), true, 32_768, m4_max).is_err()
        );

        // 5. Guardrails: non-Metal build, context > 262,144, unsupported format/geometry,
        //    working set < 28 GiB, non-M4-Max SKU, or missing device retain existing MLX default.
        for (label, native, qualified_sf, ctx, dev) in [
            ("non-metal build", false, true, 32_768, m4_max),
            ("context 262,145", true, true, 262_145, m4_max),
            ("context 524,288", true, true, 524_288, m4_max),
            (
                "unsupported format or geometry",
                true,
                false,
                32_768,
                m4_max,
            ),
            ("M4 Max < 28 GiB", true, true, 32_768, m4_max_low_mem),
            ("M4 Pro 36 GiB", true, true, 32_768, m4_pro),
            ("M4 16 GiB", true, true, 32_768, m4_mini),
            ("M3 Max 36 GiB", true, true, 32_768, m3_max),
            ("Metal device unavailable", true, true, 32_768, None),
        ] {
            let sel = resolve_inkling2_mini_metal_selection(native, None, qualified_sf, ctx, dev)
                .expect(label);
            assert!(
                matches!(sel, InklingMetalSelection::FallbackMlx(_)),
                "expected FallbackMlx for {label}, got {sel:?}"
            );
            assert!(!sel.use_metal(), "{label}");
        }
    }

    #[test]
    fn inkling_metal_format_and_geometry_qualification_check() {
        let base = std::env::temp_dir().join(format!(
            "fifi_inkling_qual_fmt_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap_or_default()
                .as_nanos()
        ));
        let valid_cfg = serde_json::json!({
            "model_type": "inkling2_loop",
            "architectures": ["Inkling2LoopForConditionalGeneration"],
            "text_config": {
                "model_type": "inkling2_loop_text",
                "hidden_size": 2304,
                "num_hidden_layers": 24,
                "num_attention_heads": 24,
                "num_key_value_heads": 8,
                "head_dim": 128,
                "swa_num_attention_heads": 24,
                "swa_num_key_value_heads": 8,
                "swa_head_dim": 128,
                "d_rel": 16,
                "rel_extent": 1024,
                "sliding_window_size": 1024,
                "sconv_kernel_size": 4,
                "n_routed_experts": 128,
                "num_experts_per_tok": 8,
                "intermediate_size": 1152,
                "loop_config": {
                    "core_start": 6,
                    "core_end": 18,
                    "num_passes": 3,
                    "is_varloop": false
                }
            }
        });

        // Qualified safetensors directory passes.
        let ok_dir = base.join("valid_sf");
        std::fs::create_dir_all(&ok_dir).expect("mkdir valid_sf");
        std::fs::write(ok_dir.join("config.json"), valid_cfg.to_string()).expect("write cfg");
        std::fs::write(ok_dir.join("model-00001-of-00001.safetensors"), b"").expect("write shard");
        assert!(is_qualified_inkling2_mini_safetensors(&ok_dir));

        // Direct GGUF file is rejected.
        let gguf_file = base.join("inkling.gguf");
        std::fs::write(&gguf_file, b"GGUF").expect("write gguf");
        assert!(!is_qualified_inkling2_mini_safetensors(&gguf_file));

        // Directory containing a GGUF file is rejected even with valid config.json + shard.
        let gguf_dir = base.join("gguf_dir");
        std::fs::create_dir_all(&gguf_dir).expect("mkdir gguf_dir");
        std::fs::write(gguf_dir.join("config.json"), valid_cfg.to_string()).expect("write cfg");
        std::fs::write(gguf_dir.join("model-00001-of-00001.safetensors"), b"")
            .expect("write shard");
        std::fs::write(gguf_dir.join("model.gguf"), b"GGUF").expect("write gguf");
        assert!(!is_qualified_inkling2_mini_safetensors(&gguf_dir));

        // Missing safetensors shard is rejected.
        let no_shard = base.join("no_shard");
        std::fs::create_dir_all(&no_shard).expect("mkdir no_shard");
        std::fs::write(no_shard.join("config.json"), valid_cfg.to_string()).expect("write cfg");
        assert!(!is_qualified_inkling2_mini_safetensors(&no_shard));

        // Unsupported geometry (head_dim != 128) is rejected.
        let bad_hd = base.join("bad_head_dim");
        std::fs::create_dir_all(&bad_hd).expect("mkdir bad_hd");
        let mut cfg_bad_hd = valid_cfg.clone();
        cfg_bad_hd["text_config"]["head_dim"] = serde_json::json!(64);
        std::fs::write(bad_hd.join("config.json"), cfg_bad_hd.to_string()).expect("write cfg");
        std::fs::write(bad_hd.join("model-00001-of-00001.safetensors"), b"").expect("write shard");
        assert!(!is_qualified_inkling2_mini_safetensors(&bad_hd));

        // Variable-loop architecture (is_varloop = true) is rejected.
        let varloop = base.join("varloop");
        std::fs::create_dir_all(&varloop).expect("mkdir varloop");
        let mut cfg_varloop = valid_cfg.clone();
        cfg_varloop["text_config"]["loop_config"]["is_varloop"] = serde_json::json!(true);
        std::fs::write(varloop.join("config.json"), cfg_varloop.to_string()).expect("write cfg");
        std::fs::write(varloop.join("model-00001-of-00001.safetensors"), b"").expect("write shard");
        assert!(!is_qualified_inkling2_mini_safetensors(&varloop));

        // Wrong model_type is rejected.
        let wrong_type = base.join("wrong_type");
        std::fs::create_dir_all(&wrong_type).expect("mkdir wrong_type");
        let mut cfg_wrong = valid_cfg;
        cfg_wrong["model_type"] = serde_json::json!("qwen35moe");
        std::fs::write(wrong_type.join("config.json"), cfg_wrong.to_string()).expect("write cfg");
        std::fs::write(wrong_type.join("model-00001-of-00001.safetensors"), b"")
            .expect("write shard");
        assert!(!is_qualified_inkling2_mini_safetensors(&wrong_type));

        let _ = std::fs::remove_dir_all(&base);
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
    fn inkling_metal_kv_format_selection_and_working_set_math() {
        let m4_max_31gib = 31usize << 30;
        let weights = 19_562_897_408usize; // ~18.22 GiB safetensors shard

        // Unset/empty/f16/fp16 stay F16 during qualification.
        for raw in [None, Some(""), Some("f16"), Some("FP16")] {
            assert_eq!(
                resolve_inkling_metal_global_kv_format(raw, 262_144, weights, m4_max_31gib)
                    .expect("f16"),
                InklingMetalKvFormat::F16
            );
        }
        // Explicit int8/q8 opts into Int8 global KV.
        for raw in [Some("int8"), Some("Q8")] {
            assert_eq!(
                resolve_inkling_metal_global_kv_format(raw, 65_536, weights, m4_max_31gib)
                    .expect("int8"),
                InklingMetalKvFormat::Int8
            );
        }
        // Invalid values fail closed.
        assert!(
            resolve_inkling_metal_global_kv_format(Some("fp8"), 65_536, weights, m4_max_31gib)
                .is_err()
        );

        // `auto` selects F16 through 256K on 31 GiB working set, and steps down to Int8 at 512K.
        assert_eq!(
            resolve_inkling_metal_global_kv_format(Some("auto"), 262_144, weights, m4_max_31gib)
                .expect("auto 256K"),
            InklingMetalKvFormat::F16
        );
        assert_eq!(
            resolve_inkling_metal_global_kv_format(Some("auto"), 524_288, weights, m4_max_31gib)
                .expect("auto 512K"),
            InklingMetalKvFormat::Int8
        );

        // Admission math: 64K/128K/256K F16 fit in 31 GiB; 512K F16 is refused; 512K Int8 fits.
        for ctx in [65_536u32, 131_072, 262_144] {
            let (kv, scratch) =
                inkling2_mini_metal_working_set_estimate_for(ctx, InklingMetalKvFormat::F16);
            check_metal_working_set_admission(
                "inkling2_mini",
                weights,
                kv,
                scratch,
                ctx as usize,
                m4_max_31gib,
            )
            .unwrap_or_else(|e| panic!("F16 ctx={ctx} should fit in 31 GiB: {e:?}"));
        }
        let (kv_512k_f16, scratch) =
            inkling2_mini_metal_working_set_estimate_for(524_288, InklingMetalKvFormat::F16);
        assert!(
            check_metal_working_set_admission(
                "inkling2_mini",
                weights,
                kv_512k_f16,
                scratch,
                524_288,
                m4_max_31gib,
            )
            .is_err(),
            "512K F16 must exceed 31 GiB working set"
        );
        let (kv_512k_int8, scratch_int8) =
            inkling2_mini_metal_working_set_estimate_for(524_288, InklingMetalKvFormat::Int8);
        // 40 * 1024 * 4096 (160 MiB) + 8 * 524288 * 2176 (8.50 GiB)
        assert_eq!(kv_512k_int8, 40 * 1024 * 4096 + 8 * 524_288 * (8 * 136 * 2));
        check_metal_working_set_admission(
            "inkling2_mini",
            weights,
            kv_512k_int8,
            scratch_int8,
            524_288,
            m4_max_31gib,
        )
        .expect("512K Int8 must fit within 31 GiB working set");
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

    #[test]
    fn q36_metal_default_promotes_only_qualified_m4_max_through_256k_and_honors_mlx_rollback() {
        let m4_max = Some(("Apple M4 Max", 31usize << 30));
        let m4_mini = Some(("Apple M4", 12usize << 30));
        let m3_max = Some(("Apple M3 Max", 36usize << 30));
        let m4_max_low_mem = Some(("Apple M4 Max", 24usize << 30));

        // Unset on qualified M4 Max + GGUF + <= 262,144 promotes to native Metal by default.
        assert_eq!(
            resolve_q36_metal_selection(
                None,
                false,
                "qwen3_6_35b_a3b",
                true,
                32_768,
                false,
                m4_max,
            )
            .expect("default 32K"),
            Q36MetalSelection::QualifiedM4MaxDefault
        );
        assert_eq!(
            resolve_q36_metal_selection(
                Some(""),
                false,
                "qwen3_6_35b_a3b",
                true,
                262_144,
                false,
                m4_max,
            )
            .expect("default 256K"),
            Q36MetalSelection::QualifiedM4MaxDefault
        );

        // Explicit rollback `FIFI_Q36_METAL=0` always stays on MLX even on qualified M4 Max.
        assert_eq!(
            resolve_q36_metal_selection(
                Some("0"),
                false,
                "qwen3_6_35b_a3b",
                true,
                32_768,
                false,
                m4_max,
            )
            .expect("rollback"),
            Q36MetalSelection::ExplicitRollback
        );

        // Explicit opt-in `FIFI_Q36_METAL=1` forces Metal (even for 512K / non-M4-Max),
        // while still rejecting dense Qwen3.8.
        assert_eq!(
            resolve_q36_metal_selection(
                Some("1"),
                false,
                "qwen3_6_35b_a3b",
                true,
                524_288,
                true,
                m4_mini,
            )
            .expect("explicit opt-in"),
            Q36MetalSelection::ExplicitOptIn
        );
        assert!(
            resolve_q36_metal_selection(
                Some("1"),
                true,
                "qwen3_8_27b_dense",
                true,
                32_768,
                false,
                m4_max,
            )
            .is_err()
        );
        assert!(
            resolve_q36_metal_selection(
                Some("yes"),
                false,
                "qwen3_6_35b_a3b",
                true,
                32_768,
                false,
                m4_max,
            )
            .is_err()
        );

        // 512K / YaRN override remains explicit opt-in (falls back when unset).
        assert!(matches!(
            resolve_q36_metal_selection(
                None,
                false,
                "qwen3_6_35b_a3b",
                true,
                524_288,
                false,
                m4_max,
            )
            .expect("512k unset"),
            Q36MetalSelection::FallbackMlx(_)
        ));
        assert!(matches!(
            resolve_q36_metal_selection(
                None,
                false,
                "qwen3_6_35b_a3b",
                true,
                262_144,
                true,
                m4_max,
            )
            .expect("yarn unset"),
            Q36MetalSelection::FallbackMlx(_)
        ));

        // Non-GGUF MLX checkpoints, dense Qwen3.8, and other Apple Silicon SKUs retain MLX default.
        for (label, dense, has_gguf, dev) in [
            ("mlx-only dir", false, false, m4_max),
            ("dense qwen3.8", true, true, m4_max),
            ("M4 mini", false, true, m4_mini),
            ("M3 Max", false, true, m3_max),
            ("M4 Max low working set", false, true, m4_max_low_mem),
            ("no Metal device", false, true, None),
        ] {
            assert!(
                matches!(
                    resolve_q36_metal_selection(
                        None,
                        dense,
                        "qwen3_6_35b_a3b",
                        has_gguf,
                        32_768,
                        false,
                        dev,
                    )
                    .expect(label),
                    Q36MetalSelection::FallbackMlx(_)
                ),
                "expected MLX fallback for {label}"
            );
        }
    }

    #[test]
    fn shared_m4_max_profile_and_inkling_working_set_admission() {
        assert!(is_qualified_m4_max_profile("Apple M4 Max", 31usize << 30));
        assert!(is_qualified_m4_max_profile(
            "Apple M4 Max",
            METAL_QUALIFIED_M4_MAX_MIN_WORKING_SET_BYTES
        ));
        assert!(!is_qualified_m4_max_profile(
            "Apple M4 Max",
            METAL_QUALIFIED_M4_MAX_MIN_WORKING_SET_BYTES - 1
        ));
        assert!(!is_qualified_m4_max_profile("Apple M4 Pro", 36usize << 30));
        assert!(!is_qualified_m4_max_profile("Apple M3 Max", 36usize << 30));

        // Verify Inkling KV ring sizing matches 40 local (capped at 1024) + 8 global F16 visits.
        let (kv_4k, scratch) = inkling2_mini_metal_working_set_estimate(4_096);
        let (kv_32k, _) = inkling2_mini_metal_working_set_estimate(32_768);
        assert_eq!(kv_4k, 288usize << 20);
        assert_eq!(kv_32k, 1_184usize << 20);
        assert_eq!(kv_32k - kv_4k, 896usize << 20);

        let shard_bytes = 19_520_000_000usize; // ~18.18 GiB safetensors shard
        let m4_max_ws = 31usize << 30;
        let mac_16g_ws = 12usize << 30;

        // 4K, 32K, and 256K fit within M4 Max 31 GiB working set; 512K and 16 GiB Mac refuse cleanly.
        check_metal_working_set_admission(
            "inkling2_mini",
            shard_bytes,
            kv_4k,
            scratch,
            4_096,
            m4_max_ws,
        )
        .expect("4K fits M4 Max");
        check_metal_working_set_admission(
            "inkling2_mini",
            shard_bytes,
            kv_32k,
            scratch,
            32_768,
            m4_max_ws,
        )
        .expect("32K fits M4 Max");
        let (kv_256k, _) = inkling2_mini_metal_working_set_estimate(262_144);
        check_metal_working_set_admission(
            "inkling2_mini",
            shard_bytes,
            kv_256k,
            scratch,
            262_144,
            m4_max_ws,
        )
        .expect("256K fits M4 Max");

        let (kv_512k, _) = inkling2_mini_metal_working_set_estimate(524_288);
        let err_512k = check_metal_working_set_admission(
            "inkling2_mini",
            shard_bytes,
            kv_512k,
            scratch,
            524_288,
            m4_max_ws,
        )
        .expect_err("512K exceeds M4 Max 31 GiB working set");
        assert!(
            matches!(err_512k, EngError::MemoryPlan(_)),
            "expected MemoryPlan, got {err_512k:?}"
        );

        let err_16g = check_metal_working_set_admission(
            "inkling2_mini",
            shard_bytes,
            kv_4k,
            scratch,
            4_096,
            mac_16g_ws,
        )
        .expect_err("4K exceeds 16 GiB Mac working set");
        assert!(
            matches!(err_16g, EngError::MemoryPlan(_)),
            "expected MemoryPlan, got {err_16g:?}"
        );
    }

    #[test]
    fn inkling_metal_prefix_reuse_policy_table() {
        let m4_max = Some(("Apple M4 Max", 31usize << 30));
        let m4_max_small = Some(("Apple M4 Max", 24usize << 30));
        let m3_max = Some(("Apple M3 Max", 36usize << 30));

        // Qualified M4 Max + <= 256K + env unset/empty -> default-ON when prefix_reuse: true.
        assert!(
            resolve_inkling2_mini_metal_prefix_reuse(true, None, 32_768, m4_max).unwrap(),
            "qualified M4 Max <= 32K defaults ON"
        );
        assert!(
            resolve_inkling2_mini_metal_prefix_reuse(true, None, 262_144, m4_max).unwrap(),
            "qualified M4 Max <= 256K defaults ON"
        );
        assert!(
            resolve_inkling2_mini_metal_prefix_reuse(true, Some(""), 4_096, m4_max).unwrap(),
            "empty env treated as unset -> default-ON inside qualified envelope"
        );

        // Explicit rollback (env=0) disables even inside qualified envelope.
        assert!(
            !resolve_inkling2_mini_metal_prefix_reuse(true, Some("0"), 262_144, m4_max).unwrap(),
            "FIFI_INKLING2_MINI_METAL_PREFIX_REUSE=0 must disable"
        );

        // Explicit opt-in (env=1) enables whenever Metal is selected (including > 256K or other SKUs).
        assert!(
            resolve_inkling2_mini_metal_prefix_reuse(true, Some("1"), 524_288, m4_max).unwrap(),
            "env=1 opts in above 256K"
        );
        assert!(
            resolve_inkling2_mini_metal_prefix_reuse(true, Some("1"), 32_768, m3_max).unwrap(),
            "env=1 opts in on non-M4-Max SKU"
        );

        // Outside qualified envelope (context > 256K, < 28 GiB working set, or other SKU) + unset -> disabled.
        assert!(
            !resolve_inkling2_mini_metal_prefix_reuse(true, None, 262_145, m4_max).unwrap(),
            "above 256K context stays opt-in when env unset"
        );
        assert!(
            !resolve_inkling2_mini_metal_prefix_reuse(true, None, 32_768, m4_max_small).unwrap(),
            "working set < 28 GiB stays opt-in when env unset"
        );
        assert!(
            !resolve_inkling2_mini_metal_prefix_reuse(true, None, 32_768, m3_max).unwrap(),
            "non-M4-Max SKU stays opt-in when env unset"
        );
        assert!(
            !resolve_inkling2_mini_metal_prefix_reuse(true, None, 32_768, None).unwrap(),
            "missing Metal profile stays opt-in when env unset"
        );

        // Non-Metal backend (e.g., MLX fallback or non-Metal build) -> always disabled.
        assert!(
            !resolve_inkling2_mini_metal_prefix_reuse(false, None, 32_768, m4_max).unwrap(),
            "non-Metal backend must not enable Metal prefix reuse"
        );
        assert!(
            !resolve_inkling2_mini_metal_prefix_reuse(false, Some("1"), 32_768, m4_max).unwrap(),
            "non-Metal backend stays disabled even with env=1"
        );

        // Invalid env value fails cleanly with BadRequest.
        let err = resolve_inkling2_mini_metal_prefix_reuse(true, Some("yes"), 32_768, m4_max)
            .expect_err("invalid env value must fail");
        assert!(
            matches!(err, EngError::BadRequest(ref msg) if msg.contains("FIFI_INKLING2_MINI_METAL_PREFIX_REUSE")),
            "unexpected error: {err:?}"
        );
    }

    #[test]
    fn inkling_metal_disk_tier_default_promotes_qualified_m4_max_f16_through_256k() {
        let m4_max = Some(("Apple M4 Max", 31usize << 30));
        let m4_max_low_mem = Some(("Apple M4 Max", 24usize << 30));
        let m3_max = Some(("Apple M3 Max", 36usize << 30));

        // Qualified M4 Max (>= 28 GiB) + F16 + context <= 256K -> automatic default-on.
        assert!(resolve_inkling_metal_disk_tier_default(
            32_768,
            InklingMetalKvFormat::F16,
            m4_max
        ));
        assert!(resolve_inkling_metal_disk_tier_default(
            65_536,
            InklingMetalKvFormat::F16,
            m4_max
        ));
        assert!(resolve_inkling_metal_disk_tier_default(
            262_144,
            InklingMetalKvFormat::F16,
            m4_max
        ));

        // Int8 global KV, >256K context, low working set, and other SKUs remain explicit opt-in.
        assert!(!resolve_inkling_metal_disk_tier_default(
            65_536,
            InklingMetalKvFormat::Int8,
            m4_max
        ));
        assert!(!resolve_inkling_metal_disk_tier_default(
            524_288,
            InklingMetalKvFormat::Int8,
            m4_max
        ));
        assert!(!resolve_inkling_metal_disk_tier_default(
            262_145,
            InklingMetalKvFormat::F16,
            m4_max
        ));
        assert!(!resolve_inkling_metal_disk_tier_default(
            65_536,
            InklingMetalKvFormat::F16,
            m4_max_low_mem
        ));
        assert!(!resolve_inkling_metal_disk_tier_default(
            65_536,
            InklingMetalKvFormat::F16,
            m3_max
        ));
        assert!(!resolve_inkling_metal_disk_tier_default(
            65_536,
            InklingMetalKvFormat::F16,
            None
        ));
    }
}
