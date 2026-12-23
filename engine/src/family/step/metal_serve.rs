//! Shared native Metal serving helpers over `super::metal_runner::MetalStepRunner` and
//! [`crate::family::executor::SerialDecode`].
//!
//! Per-family selection policies and launchers live in their family trees:
//! `family::qwen::qwen36::metal_serve`, `family::mellum::serve`, `family::flint::metal_serve`,
//! `family::muse_glimmer::metal_serve`, `family::raon::raon1::serve`,
//! `family::qwen::flash_next::metal_serve`, and `family::inkling::inkling2_mini::metal_serve`. The
//! following four profiles promote to native Metal by default on the qualified Apple M4 Max
//! hardware (`>= 28 GiB` Metal working set). They are Qwen3.6-35B-A3B GGUF (`<= 262_144`),
//! Mellum 2.1 GGUF (`<= 32_768`), Flint v1.1 GGUF (`<= 128_000`), and Inkling 2 Mini safetensors
//! (`<= 262_144`, F16 KV). Explicit rollback uses `FIFI_Q36_METAL=0` / `FIFI_MELLUM_METAL=0` /
//! `FIFI_FLINT_METAL=0` / `FIFI_INKLING2_MINI_METAL=0`. These configurations remain opt-in:
//! Qwen3.6 512K YaRN (`FIFI_STEP_YARN_FACTOR`), Mellum 2.1 above 32K, and Inkling 2 Mini above
//! 256K (including 512K Int8 via `FIFI_METAL_INKLING_KV_FORMAT=int8|auto`). Non-M4-Max Apple
//! Silicon hardware and unsupported checkpoint formats or geometries also remain opt-in. MLX stays
//! the default fallback.

use crate::EngError;
#[cfg(all(feature = "native-metal", target_os = "macos", target_arch = "aarch64"))]
use std::path::{Path, PathBuf};

#[cfg(test)]
use super::metal_profile::METAL_QUALIFIED_M4_MAX_MIN_WORKING_SET_BYTES;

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

/// Host admission gate for one kept Metal running-state snapshot.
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

/// Preferred automatic prefill chunk size for qualified contexts (`<= 262_144`). Qualified on M4
/// Max Qwen3.6 live HTTP serving: 192/192 greedy parity, 1,146–1,218 tok/s 4K prefill, and -2.4%
/// prefill energy. It also measured -218 ms queued short-request TTFT, 0.436s mid-prefill abort
/// recovery, and 12.92/12.99/13.00 ms decode ITL p50/p95/p99.
pub(crate) const METAL_AUTO_CHUNK_PREFERRED: usize = 1024;

/// Compact automatic prefill chunk size selected above [`METAL_COMPACT_CHUNK_CONTEXT_THRESHOLD`].
/// This size conserves ~151 MiB of Metal scratch under tightened wired headroom from long-context
/// KV caches.
pub(crate) const METAL_AUTO_CHUNK_COMPACT: usize = 512;

/// Context-limit threshold above which automatic chunk selection steps down from 1024 to 512.
pub(crate) const METAL_COMPACT_CHUNK_CONTEXT_THRESHOLD: u32 = 262_144;

/// Maximum prefill chunk size admitted by the native Metal serving launcher.
pub(crate) const METAL_MAX_PREFILL_CHUNK: usize = 1024;

/// Maximum GGUF header size admitted to select a model file for native Metal serving.
#[cfg(all(feature = "native-metal", target_os = "macos", target_arch = "aarch64"))]
const GGUF_MAX_HEADER_BYTES: u64 = 128 << 20;

/// Opt-in environment switch for multi-session [`crate::family::pooled_sessions::PooledSessions`] on shared Metal runners.
pub(crate) const METAL_POOLED_SESSIONS_ENV: &str = "FIFI_METAL_POOLED_SESSIONS";

/// Opt-in environment switch for multi-row batched Metal decode windows.
pub(crate) const METAL_BATCHED_WINDOW_ENV: &str = "FIFI_METAL_BATCHED_WINDOW";

/// Parses `FIFI_METAL_BATCHED_WINDOW` (`0`, empty, or unset returns `false`, `1` returns `true`).
pub(crate) fn parse_metal_batched_window(raw: Option<&str>) -> Result<bool, EngError> {
    parse_opt_in_flag(METAL_BATCHED_WINDOW_ENV, raw)
}

/// Reads [`METAL_BATCHED_WINDOW_ENV`] through the shared reader. The value is a parameter, so a
/// value that is not Unicode has a test.
fn read_metal_batched_window_env(
    value: Result<String, std::env::VarError>,
) -> Result<Option<String>, EngError> {
    crate::env_switch::read_env_opt(METAL_BATCHED_WINDOW_ENV, value).map_err(EngError::BadRequest)
}

/// Reads `FIFI_METAL_BATCHED_WINDOW` from the process environment.
pub(crate) fn metal_batched_window_from_env() -> Result<bool, EngError> {
    parse_metal_batched_window(
        read_metal_batched_window_env(std::env::var(METAL_BATCHED_WINDOW_ENV))?.as_deref(),
    )
}

/// Validates `FIFI_METAL_BATCHED_WINDOW` before weight load and emits a notice for `=1` without an active pool.
pub(crate) fn resolve_metal_batched_window_policy(
    label: &str,
    raw: Option<&str>,
    pooled_active: bool,
) -> Result<(bool, Option<String>), EngError> {
    let enabled = parse_metal_batched_window(raw)?;
    if enabled && !pooled_active {
        return Ok((
            false,
            Some(format!(
                "{label}: {METAL_BATCHED_WINDOW_ENV}=1 ignored because pooled Metal serving is inactive"
            )),
        ));
    }
    Ok((enabled, None))
}

/// Reads `FIFI_METAL_BATCHED_WINDOW` early and prints a notice for inactive `=1`.
pub(crate) fn resolve_metal_batched_window_from_env(
    label: &str,
    pooled_active: bool,
) -> Result<bool, EngError> {
    let raw = read_metal_batched_window_env(std::env::var(METAL_BATCHED_WINDOW_ENV))?;
    let (enabled, notice) =
        resolve_metal_batched_window_policy(label, raw.as_deref(), pooled_active)?;
    if let Some(line) = notice {
        eprintln!("{line}");
    }
    Ok(enabled)
}

/// Resolves both `FIFI_METAL_POOLED_SESSIONS` and `FIFI_METAL_BATCHED_WINDOW` before weight load.
#[cfg(all(feature = "native-metal", target_os = "macos", target_arch = "aarch64"))]
pub(crate) fn resolve_metal_pooled_and_window(
    label: &str,
    requested_max_seqs: usize,
    dflash2_active: bool,
) -> Result<(Option<usize>, bool), EngError> {
    let pooled_cap = super::metal_pooled::metal_pooled_sessions_from_env()?;
    let pooled_max_seqs =
        resolve_metal_pooled_dflash2_policy(label, pooled_cap, requested_max_seqs, dflash2_active)?;
    let batched_window = resolve_metal_batched_window_from_env(label, pooled_max_seqs.is_some())?;
    Ok((pooled_max_seqs, batched_window))
}

/// Prints the inactive batched-window notice after a pooled fallback to serial decode.
#[cfg(all(feature = "native-metal", target_os = "macos", target_arch = "aarch64"))]
pub(crate) fn note_metal_batched_window_inactive(label: &str, requested: bool) {
    if let Ok((_, Some(line))) =
        resolve_metal_batched_window_policy(label, requested.then_some("1"), false)
    {
        eprintln!("{line}");
    }
}

/// Formats the effective runtime batched-window status of a pooled Metal executor.
#[cfg(all(feature = "native-metal", target_os = "macos", target_arch = "aarch64"))]
pub(crate) fn metal_batched_window_status_note<H: crate::family::pooled_sessions::PartHost>(
    pooled: &crate::family::pooled_sessions::PooledSessions<H>,
) -> &'static str {
    if pooled.is_batched() {
        ", batched_window=on"
    } else {
        ", batched_window=off"
    }
}

/// Returns the pooled session cap for `env_cap` and `requested_max_seqs`.
pub(crate) fn resolve_metal_pooled_max_seqs(
    env_cap: Option<usize>,
    requested_max_seqs: usize,
) -> Option<usize> {
    env_cap.map(|cap| requested_max_seqs.max(cap).max(2))
}

/// Resolves the pooled Metal session cap and refuses multi-session starts with DFlash2.
pub(crate) fn resolve_metal_pooled_dflash2_policy(
    label: &str,
    pooled_cap: Option<usize>,
    requested_max_seqs: usize,
    dflash2_active: bool,
) -> Result<Option<usize>, EngError> {
    if dflash2_active {
        if pooled_cap.is_some() {
            return Err(EngError::BadRequest(format!(
                "{label}: {METAL_POOLED_SESSIONS_ENV} cannot be combined with FIFI_DFLASH2_GGUF"
            )));
        }
        if requested_max_seqs > 1 {
            return Err(EngError::BadRequest(format!(
                "{label}: max_seqs={requested_max_seqs} cannot be combined with FIFI_DFLASH2_GGUF"
            )));
        }
        return Ok(None);
    }
    Ok(resolve_metal_pooled_max_seqs(
        pooled_cap,
        requested_max_seqs,
    ))
}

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

/// Selects the automatic Metal prefill chunk size from `context_limit`. It prefers `1024` for
/// qualified contexts up to `262_144` and steps down to `512` above `262_144` to preserve wired
/// memory headroom. For tiny contexts, it clamps the chunk size to `context_limit`.
pub(crate) fn auto_metal_prefill_chunk(context_limit: u32) -> usize {
    let preferred = if context_limit > METAL_COMPACT_CHUNK_CONTEXT_THRESHOLD {
        METAL_AUTO_CHUNK_COMPACT
    } else {
        METAL_AUTO_CHUNK_PREFERRED
    };
    preferred.min((context_limit as usize).max(1))
}

/// Resolves the Metal prefill chunk size from an explicit `FIFI_METAL_PREFILL_CHUNK` env override
/// or an explicit config value. With neither value set, it uses [`auto_metal_prefill_chunk`].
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

/// Keep the deployed disk key spelling. The runner fixes FP16 KV. The full
/// position encoding remains part of the disk family contract.
#[cfg(any(
    test,
    all(feature = "native-metal", target_os = "macos", target_arch = "aarch64")
))]
fn metal_numeric_path(max_chunk: usize, yarn_factor: Option<f64>) -> String {
    match yarn_factor {
        Some(factor) => format!("metal;kv=f16;yarn={factor:.4};prefill={max_chunk}"),
        None => format!("metal;kv=f16;prefill={max_chunk}"),
    }
}

/// Use the runner's canonical per-visit shape (including RoPE), not the
/// tenant-bound pool namespace or a disk key that may never be opened.
#[cfg(any(
    test,
    all(feature = "native-metal", target_os = "macos", target_arch = "aarch64")
))]
pub(crate) fn metal_numerical_terms(
    weights: &str,
    shape: &super::snapshot::SnapshotShape,
    max_chunk: usize,
    mma: bool,
    dense_gemm_mma: bool,
    scalar: bool,
    gdn_tiled: Option<bool>,
) -> crate::family::execution_identity::NumericalTerms {
    // The vector widths share one reduction order; scalar does not.
    let mode = if scalar { "scalar" } else { "vector" };
    let mut switches = vec![
        format!("prefill_mma={mma}"),
        format!("dense_gemm_mma={dense_gemm_mma}"),
        format!("matvec={mode}"),
    ];
    if let Some(tiled) = gdn_tiled {
        switches.push(format!("gdn_tiled={tiled}"));
    }
    shape.numerical_terms(
        weights.to_owned(),
        metal_numeric_path(max_chunk, None),
        super::snapshot::StepEncoding::Metal,
        switches,
    )
}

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

/// Rewrites `numeric_path` so disk-tier cache keys isolate distinct Metal KV cache formats.
#[cfg_attr(
    not(any(
        test,
        all(feature = "native-metal", target_os = "macos", target_arch = "aarch64")
    )),
    allow(
        dead_code,
        reason = "used by warm_and_build_metal_step_executor on macOS"
    )
)]
fn metal_numeric_path_with_kv(base: &str, kv_tag: &str) -> String {
    if kv_tag == "f16" {
        return base.to_owned();
    }
    if base.contains("kv=f16") {
        return base.replace("kv=f16", &format!("kv={kv_tag}"));
    }
    let tag = format!("kv={kv_tag}");
    if base.contains(&tag) {
        return base.to_owned();
    }
    format!("{base};{tag}")
}

/// Warms the prefill and decode Metal compute pipelines of a
/// [`super::metal_runner::MetalStepRunner`] and wraps the runner in
/// [`crate::family::executor::SerialDecode`]. This function optionally attaches bounded warm
/// prefix reuse and framed streaming NVMe persistence using [`metal_prefix_reuse_budget`]
/// and [`admit_metal_kept`].
#[cfg(all(feature = "native-metal", target_os = "macos", target_arch = "aarch64"))]
fn warm_metal_runner(
    runner: &mut super::metal_runner::MetalStepRunner,
    max_chunk: usize,
) -> Result<(), EngError> {
    let warm_n = max_chunk.min(8);
    if warm_n > 1 {
        runner.feed_tokens(&vec![0u32; warm_n], 0)?;
        runner.reset()?;
    }
    let _ = runner.decode_greedy(0, 0)?;
    runner.reset()
}

#[cfg(all(feature = "native-metal", target_os = "macos", target_arch = "aarch64"))]
fn open_metal_disk_tier(
    runner: &super::metal_runner::MetalStepRunner,
    context_limit: u32,
    max_chunk: usize,
    reuse_limits: Option<crate::family::session::StoreLimits>,
    disk_spec: &MetalDiskTierSpec<'_>,
) -> Result<(Option<super::state_disk::StepDiskTier>, String), EngError> {
    use super::state_disk::{
        framed_layout_rows, open_serial_disk_tier, open_serial_disk_tier_framed_row_major,
    };

    if reuse_limits.is_none() || !runner.supports_full_kv_snapshot() {
        return Ok((None, String::new()));
    }
    let kv_tag = runner.kv_format_tag();
    let shape = runner.snapshot_shape();
    let numeric_path = metal_numeric_path_with_kv(&disk_spec.numeric_path, kv_tag);
    if shape.extra_fixed.is_some() || shape.visits.iter().any(|v| v.indexer.is_some()) {
        let opened = open_serial_disk_tier(
            disk_spec.label,
            disk_spec.family_dir,
            disk_spec.adapter,
            "metal.apple-silicon",
            disk_spec.kv_cache,
            true,
            runner.weights_hex().to_owned(),
            disk_spec.text_identity,
            shape,
            context_limit as usize,
            runner.position_encoding(),
            max_chunk,
            numeric_path,
            disk_spec.default_on,
        )?;
        let note = if opened.is_some() {
            let mode = if disk_spec.default_on && disk_spec.kv_cache.is_none() {
                ", auto"
            } else {
                ""
            };
            format!(", disk_tier=on (full_snapshot{mode})")
        } else {
            String::new()
        };
        return Ok((opened, note));
    }
    let frame_rows = framed_layout_rows(shape, context_limit as usize)?;
    let opened = open_serial_disk_tier_framed_row_major(
        disk_spec.label,
        disk_spec.family_dir,
        disk_spec.adapter,
        "metal.apple-silicon",
        disk_spec.kv_cache,
        true,
        runner.weights_hex().to_owned(),
        disk_spec.text_identity,
        shape,
        context_limit as usize,
        runner.position_encoding(),
        max_chunk,
        numeric_path,
        frame_rows,
        disk_spec.default_on,
    )?;
    let note = if opened.is_some() {
        let mode = if disk_spec.default_on && disk_spec.kv_cache.is_none() {
            ", auto"
        } else {
            ""
        };
        format!(", disk_tier=on (frame_rows={frame_rows}{mode})")
    } else {
        String::new()
    };
    Ok((opened, note))
}

#[cfg(all(feature = "native-metal", target_os = "macos", target_arch = "aarch64"))]
fn build_metal_ledger(
    working_set: usize,
    live_bytes: usize,
    kept_bytes: u64,
) -> Result<std::sync::Arc<crate::family::mem::resource_ledger::ResourceLedger>, EngError> {
    crate::family::mem::resource_ledger::ResourceLedger::from_current_mac(
        (working_set > 0).then_some(working_set as u64),
        (live_bytes as u64).saturating_sub(kept_bytes),
        None,
        false,
        kept_bytes,
        0,
    )
}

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
    use crate::family::executor::SerialDecode;

    warm_metal_runner(&mut runner, max_chunk)?;
    let (disk_tier, disk_tier_note) =
        open_metal_disk_tier(&runner, context_limit, max_chunk, reuse_limits, &disk_spec)?;

    let live_bytes = runner.live_bytes();
    let working_set = runner.recommended_max_working_set_size().unwrap_or(0);
    let kept_bytes = runner.kept_bytes();
    let kept_mib = kept_bytes as f64 / (1024.0 * 1024.0);
    let ledger = build_metal_ledger(working_set, live_bytes, kept_bytes)?;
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

/// Resolves the Metal prefill chunk size from `FIFI_METAL_PREFILL_CHUNK`, an explicit config
/// value, or [`auto_metal_prefill_chunk`].
#[cfg(all(feature = "native-metal", target_os = "macos", target_arch = "aarch64"))]
pub(crate) fn resolve_metal_prefill_chunk_from_env(
    config_chunk: Option<u32>,
    context_limit: u32,
) -> Result<(usize, &'static str), EngError> {
    let env_chunk = std::env::var("FIFI_METAL_PREFILL_CHUNK").ok();
    resolve_metal_prefill_chunk(env_chunk.as_deref(), config_chunk, context_limit)
}

/// Family parameters for [`spawn_metal_step_engine`].
#[cfg(all(feature = "native-metal", target_os = "macos", target_arch = "aarch64"))]
pub(crate) struct MetalLaunchSpec<'a> {
    pub(crate) label: &'static str,
    pub(crate) open_stage: &'static str,
    pub(crate) family_dir: &'static str,
    pub(crate) adapter: &'static str,
    pub(crate) selection_note: String,
    pub(crate) gguf_path: PathBuf,
    pub(crate) context_limit: u32,
    pub(crate) max_chunk: usize,
    pub(crate) max_seqs: usize,
    pub(crate) chunk_source: &'static str,
    pub(crate) bundle: &'a crate::tokenizer::TokenizerBundle,
    pub(crate) kv_cache: Option<crate::family::kv_disk::KvCacheSettings>,
    pub(crate) reuse_limits: Option<crate::family::session::StoreLimits>,
    pub(crate) numeric_path: String,
    pub(crate) default_on: bool,
    pub(crate) ready_note: crate::sched::worker::ReadyNote,
}

/// Opens a [`super::metal_runner::MetalStepRunner`] on the worker thread and warms its pipelines.
/// It then attaches optional prefix reuse and disk persistence, logs the load summary, and
/// announces readiness.
#[cfg(all(feature = "native-metal", target_os = "macos", target_arch = "aarch64"))]
pub(crate) fn spawn_metal_step_engine<F>(
    spec: MetalLaunchSpec<'_>,
    open_runner: F,
) -> Result<(crate::sched::worker::Engine, u32), EngError>
where
    F: FnOnce(&Path, usize, usize) -> Result<super::metal_runner::MetalStepRunner, EngError>
        + Send
        + 'static,
{
    use crate::family::engine_announce::spawn_planned_either;
    use crate::family::executor::ExecutorOps;
    use crate::family::session::DecodeSession;
    use crate::family::step::metal_pooled::{MetalPartHost, open_metal_pooled_sessions};
    use std::sync::Arc;

    let MetalLaunchSpec {
        label,
        open_stage,
        family_dir,
        adapter,
        selection_note,
        gguf_path,
        context_limit,
        max_chunk,
        max_seqs,
        chunk_source,
        bundle,
        kv_cache,
        reuse_limits,
        numeric_path,
        default_on,
        ready_note,
    } = spec;
    let dflash2 = super::tapped_spec::Dflash2ServeOptions::from_env()?;
    let (pooled_max_seqs, batched_window) =
        resolve_metal_pooled_and_window(label, max_seqs, dflash2.is_some())?;
    let text_identity = *bundle.identity();
    let eos = bundle.eos_token_ids().to_vec();
    let sampler_vocab = usize::try_from(bundle.vocab_size())
        .map_err(|_| EngError::Checkpoint("tokenizer vocabulary exceeds usize".to_owned()))?;
    let cache_rows = (context_limit as usize).saturating_add(1);
    if let Some(dflash2_opts) = dflash2 {
        return crate::family::engine_announce::spawn_planned_engine(
            max_chunk,
            ready_note,
            label,
            move |stages, announce| {
                stages.begin(open_stage);
                let t0 = std::time::Instant::now();
                let mut runner = open_runner(&gguf_path, cache_rows, max_chunk)?;
                stages.begin("warming Metal pipelines");
                warm_metal_runner(&mut runner, max_chunk)?;
                let (disk_tier, disk_tier_note) = open_metal_disk_tier(
                    &runner,
                    context_limit,
                    max_chunk,
                    reuse_limits,
                    &MetalDiskTierSpec {
                        label,
                        family_dir,
                        adapter,
                        kv_cache: kv_cache.as_ref(),
                        text_identity: &text_identity,
                        numeric_path,
                        default_on,
                    },
                )?;
                let live_bytes = runner.live_bytes();
                let working_set = runner.recommended_max_working_set_size().unwrap_or(0);
                let kept_bytes = runner.kept_bytes();
                let kv_tag = runner.kv_format_tag().to_owned();
                let trunk_visits = runner.trunk_visits();
                let (mut exec, active_k) = super::tapped_spec::open_tapped_dflash2_executor(
                    runner,
                    None,
                    trunk_visits,
                    eos,
                    sampler_vocab,
                    context_limit as usize,
                    &dflash2_opts,
                    |_| Ok(()),
                    |step, _drafter, max_drafts| step.metal_head_output(max_drafts),
                )?;
                let prefix_note = match reuse_limits {
                    Some(mut limits) => {
                        let budget = metal_prefix_reuse_budget(working_set, live_bytes);
                        let budget_mib = budget.map_or(0.0, |b| b as f64 / (1024.0 * 1024.0));
                        let kept_mib = kept_bytes as f64 / (1024.0 * 1024.0);
                        if disk_tier.is_some() {
                            limits.entries = limits.entries.max(34);
                        }
                        exec = exec.with_reuse_limits(max_chunk, budget, admit_metal_kept, limits);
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
                let load_s = t0.elapsed().as_secs_f64();
                eprintln!(
                    "{label}: loaded {} in {load_s:.2}s ({selection_note}, kv={kv_tag}, DFlash2 opt-in k={active_k} adaptive={} tap={:?}, context_limit={context_limit}, prefill_chunk={max_chunk} [{chunk_source}], metal_live_mib={:.1}{prefix_note})",
                    gguf_path.display(),
                    dflash2_opts.adaptive,
                    dflash2_opts.tap_mode,
                    live_bytes as f64 / (1024.0 * 1024.0),
                );
                announce(context_limit);
                Ok((exec, DecodeSession::default()))
            },
        );
    }
    spawn_planned_either(max_chunk, ready_note, label, move |stages, announce| {
        stages.begin(open_stage);
        let t0 = std::time::Instant::now();
        let runner = open_runner(&gguf_path, cache_rows, max_chunk)?;
        stages.begin("warming Metal pipelines");
        let pooled_meta = pooled_max_seqs.map(|_| {
            (
                runner.snapshot_shape().clone(),
                runner.state_layout().rows(),
                runner.weights_hex().to_owned(),
                runner.kv_format_tag(),
                runner.supports_full_kv_snapshot(),
            )
        });
        let serial_reuse_limits = if pooled_max_seqs.is_some() {
            None
        } else {
            reuse_limits
        };
        let (exec, live_bytes, mut prefix_note) = warm_and_build_metal_step_executor(
            runner,
            eos.clone(),
            sampler_vocab,
            context_limit,
            max_chunk,
            serial_reuse_limits,
            MetalDiskTierSpec {
                label,
                family_dir,
                adapter,
                kv_cache: kv_cache.as_ref(),
                text_identity: &text_identity,
                numeric_path: numeric_path.clone(),
                default_on,
            },
        )?;
        let load_s = t0.elapsed().as_secs_f64();
        let kv_tag = match exec.kv_dtype_label() {
            Some(label) => label,
            None => "f16".to_owned(),
        };
        if let Some(pooled_max_seqs) = pooled_max_seqs {
            let ledger = exec.resource_ledger_arc().ok_or_else(|| {
                EngError::BadRequest(format!(
                    "{label}: pooled Metal executor requires an authoritative ResourceLedger"
                ))
            })?;
            let mut host =
                MetalPartHost::new(exec, eos, sampler_vocab, cache_rows, Arc::clone(&ledger))
                    .with_batched_window(batched_window);
            if let Some(limits) = reuse_limits
                && let Some((snapshot_shape, state_rows, weights_hex, kv_fmt_tag, supports_full_kv)) =
                    pooled_meta
                && supports_full_kv
            {
                let full_numeric = metal_numeric_path_with_kv(&numeric_path, kv_fmt_tag);
                let mut reuse = crate::family::step::state_disk::HostSnapshotReuse::open_explicit_with_shape_and_min_disk_entries(
                    label,
                    family_dir,
                    adapter,
                    "metal",
                    kv_cache.as_ref(),
                    true,
                    weights_hex,
                    &text_identity,
                    snapshot_shape,
                    state_rows,
                    full_numeric,
                    limits,
                    34,
                )?;
                reuse.attach_resource_ledger(&ledger);
                prefix_note = if reuse.has_disk_tier() {
                    ", prefix_reuse=true (full-kv+disk)".to_owned()
                } else {
                    ", prefix_reuse=true (full-kv)".to_owned()
                };
                host = host.with_snapshot_reuse(reuse);
            }
            let park_cfg = crate::family::session_park::SessionParkConfig::from_env_with_options(
                crate::family::session_park::SessionParkMode::Off,
                false,
            )?;
            if park_cfg.any_armed() {
                if !host.runner().supports_session_park() {
                    return Err(EngError::BadRequest(format!(
                        "{label}: FIFI_HONEYCOMB_SESSION_PARK/FIFI_SEMANTIC_GDN_ANCHORS is not supported on this Metal runner topology"
                    )));
                }
                let (store, block_tokens) = host.runner().open_session_park_store(
                    park_cfg,
                    Some(&text_identity),
                    Some(adapter),
                )?;
                prefix_note.push_str(", session_park=true");
                host =
                    host.with_session_park(crate::family::step::metal_pooled::MetalSessionPark {
                        store,
                        block_tokens,
                    });
            }
            let (pooled, seed) = open_metal_pooled_sessions(host, pooled_max_seqs, false)?;
            let batched_note = metal_batched_window_status_note(&pooled);
            eprintln!(
                "{label}: loaded {} in {load_s:.2}s ({selection_note}, kv={kv_tag}, pooled_max_seqs={}, context_limit={context_limit}, prefill_chunk={max_chunk} [{chunk_source}], metal_live_mib={:.1}{batched_note}{prefix_note})",
                gguf_path.display(),
                pooled.max_seqs(),
                live_bytes as f64 / (1024.0 * 1024.0),
            );
            announce(context_limit);
            return Ok(crate::sched::worker::BuiltExecutor::Second(pooled, seed));
        }
        eprintln!(
            "{label}: loaded {} in {load_s:.2}s ({selection_note}, kv={kv_tag}, context_limit={context_limit}, prefill_chunk={max_chunk} [{chunk_source}], metal_live_mib={:.1}{prefix_note})",
            gguf_path.display(),
            live_bytes as f64 / (1024.0 * 1024.0),
        );
        announce(context_limit);
        Ok(crate::sched::worker::BuiltExecutor::First(
            exec,
            DecodeSession::default(),
        ))
    })
}

/// Selects the GGUF file matching `expected_arch` from a direct file path or model directory.
#[cfg(all(feature = "native-metal", target_os = "macos", target_arch = "aarch64"))]
pub(crate) fn select_gguf_for_arch(
    model: &Path,
    expected_arch: &str,
    label: &str,
) -> Result<PathBuf, EngError> {
    crate::family::gguf_select::select_by_architecture(
        model,
        expected_arch,
        label,
        label,
        GGUF_MAX_HEADER_BYTES,
        expected_arch,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::family::step::metal_profile::match_qualified_metal_profile;

    #[test]
    fn metal_batched_window_env_refuses_a_value_that_is_not_unicode() {
        use std::env::VarError;
        let error = read_metal_batched_window_env(Err(VarError::NotUnicode("invalid".into())))
            .expect_err("a value that is not Unicode is refused");
        let EngError::BadRequest(message) = error else {
            panic!("expected BadRequest, got {error:?}");
        };
        assert!(message.contains(METAL_BATCHED_WINDOW_ENV), "{message}");
        assert_eq!(
            read_metal_batched_window_env(Ok("1".into())),
            Ok(Some("1".into()))
        );
        assert_eq!(
            read_metal_batched_window_env(Err(VarError::NotPresent)),
            Ok(None)
        );
    }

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
    fn metal_load_digest_tracks_the_recipe_without_a_disk_tier() {
        use crate::family::execution_identity::EngineNumericalIdentity;
        use crate::family::step::layout::PositionEncoding;
        use crate::family::step::snapshot::SnapshotShape;

        let shape = SnapshotShape::for_test(None, None, vec![true], 4, 128, false);
        let with_rope = |theta| {
            let mut s = shape.clone();
            s.position_encoding = Some(PositionEncoding::rotary(64, theta, 1.0, 0, [0; 3], None));
            s
        };
        let digest = |w, s: &SnapshotShape, chunk, mma, dense_mma, scalar, gdn| {
            EngineNumericalIdentity::new(super::metal_numerical_terms(
                w, s, chunk, mma, dense_mma, scalar, gdn,
            ))
            .digest
        };
        let base_shape = with_rope(10_000.0);
        let base = digest("weights", &base_shape, 64, true, true, false, Some(true));
        assert_eq!(
            base,
            digest("weights", &base_shape, 64, true, true, false, Some(true))
        );
        assert_ne!(
            base,
            digest("weights", &base_shape, 64, true, false, false, Some(true))
        );
        assert_ne!(
            base,
            digest("other", &base_shape, 64, true, true, false, Some(true))
        );
        assert_ne!(
            base,
            digest(
                "weights",
                &with_rope(1_000_000.0),
                64,
                true,
                true,
                false,
                Some(true)
            )
        );
        assert_ne!(
            base,
            digest("weights", &base_shape, 128, true, true, false, Some(true))
        );
        assert_ne!(
            base,
            digest("weights", &base_shape, 64, false, true, false, Some(true))
        );
        assert_ne!(
            base,
            digest("weights", &base_shape, 64, true, true, true, Some(true))
        );
        assert_ne!(
            base,
            digest("weights", &base_shape, 64, true, true, false, Some(false))
        );
        assert_eq!(
            super::metal_numeric_path(64, None),
            "metal;kv=f16;prefill=64"
        );
        assert_eq!(
            super::metal_numeric_path(64, Some(1.0)),
            "metal;kv=f16;yarn=1.0000;prefill=64"
        );
        assert_eq!(
            super::metal_numeric_path(128, Some(2.0)),
            "metal;kv=f16;yarn=2.0000;prefill=128"
        );
    }

    #[test]
    fn metal_prefill_chunk_resolution_defaults_and_bounds() {
        assert_eq!(
            resolve_metal_prefill_chunk(None, None, 262_144).expect("auto 256k"),
            (METAL_AUTO_CHUNK_PREFERRED, "auto")
        );
        assert_eq!(
            resolve_metal_prefill_chunk(None, None, 524_288).expect("auto 512k"),
            (METAL_AUTO_CHUNK_COMPACT, "auto")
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

    #[test]
    fn shared_m4_max_profile_qualification() {
        assert_eq!(
            match_qualified_metal_profile("Apple M4 Max", 31usize << 30).map(|p| p.label),
            Some("M4 Max")
        );
        assert_eq!(
            match_qualified_metal_profile(
                "Apple M4 Max",
                METAL_QUALIFIED_M4_MAX_MIN_WORKING_SET_BYTES
            )
            .map(|p| p.label),
            Some("M4 Max")
        );
        assert!(
            match_qualified_metal_profile(
                "Apple M4 Max",
                METAL_QUALIFIED_M4_MAX_MIN_WORKING_SET_BYTES - 1
            )
            .is_none()
        );
        assert!(match_qualified_metal_profile("Apple M4 Pro", 36usize << 30).is_none());
        assert!(match_qualified_metal_profile("Apple M3 Max", 36usize << 30).is_none());
    }

    #[test]
    fn metal_numeric_path_isolates_kv_formats() {
        assert_eq!(
            metal_numeric_path_with_kv("metal;kv=f16;prefill=1024", "f16"),
            "metal;kv=f16;prefill=1024"
        );
        assert_eq!(
            metal_numeric_path_with_kv("metal;kv=f16;prefill=1024", "int8-g32"),
            "metal;kv=int8-g32;prefill=1024"
        );
        assert_eq!(
            metal_numeric_path_with_kv("metal;kv=f16;yarn=2.0000;prefill=512", "int8-g32"),
            "metal;kv=int8-g32;yarn=2.0000;prefill=512"
        );
        assert_eq!(
            metal_numeric_path_with_kv("metal;prefill=1024", "int8-g32"),
            "metal;prefill=1024;kv=int8-g32"
        );
        assert_eq!(
            metal_numeric_path_with_kv("metal;prefill=1024;kv=int8-g32", "int8-g32"),
            "metal;prefill=1024;kv=int8-g32"
        );
    }

    #[test]
    fn metal_pooled_dflash2_policy_refuses_multi_session_and_resolves_caps() {
        let err_env = resolve_metal_pooled_dflash2_policy("q36 metal", Some(2), 1, true)
            .expect_err("dflash2 + pooled env must fail");
        assert!(matches!(err_env, EngError::BadRequest(_)), "{err_env:?}");
        let msg_env = err_env.describe();
        assert!(msg_env.contains("q36 metal"), "{msg_env}");
        assert!(msg_env.contains(METAL_POOLED_SESSIONS_ENV), "{msg_env}");
        assert!(msg_env.contains("FIFI_DFLASH2_GGUF"), "{msg_env}");

        let err_both = resolve_metal_pooled_dflash2_policy("q36 metal", Some(4), 8, true)
            .expect_err("dflash2 + pooled env + max_seqs>1 must fail");
        assert!(matches!(err_both, EngError::BadRequest(_)), "{err_both:?}");
        let msg_both = err_both.describe();
        assert!(msg_both.contains(METAL_POOLED_SESSIONS_ENV), "{msg_both}");
        assert!(msg_both.contains("FIFI_DFLASH2_GGUF"), "{msg_both}");

        let err_seqs = resolve_metal_pooled_dflash2_policy("q36 metal", None, 4, true)
            .expect_err("dflash2 + max_seqs>1 must fail");
        assert!(matches!(err_seqs, EngError::BadRequest(_)), "{err_seqs:?}");
        let msg_seqs = err_seqs.describe();
        assert!(msg_seqs.contains("q36 metal"), "{msg_seqs}");
        assert!(msg_seqs.contains("max_seqs=4"), "{msg_seqs}");
        assert!(msg_seqs.contains("FIFI_DFLASH2_GGUF"), "{msg_seqs}");

        assert_eq!(
            resolve_metal_pooled_dflash2_policy("q36 metal", None, 1, true).expect("solo"),
            None
        );
        assert_eq!(
            resolve_metal_pooled_dflash2_policy("q36 metal", None, 0, true).expect("zero"),
            None
        );
        assert_eq!(
            resolve_metal_pooled_dflash2_policy("q36 metal", None, 1, false).expect("off solo"),
            None
        );
        assert_eq!(
            resolve_metal_pooled_dflash2_policy("q36 metal", None, 4, false).expect("env unset"),
            None
        );
        assert_eq!(
            resolve_metal_pooled_dflash2_policy("q36 metal", Some(2), 1, false).expect("env 2"),
            Some(2)
        );
        assert_eq!(
            resolve_metal_pooled_dflash2_policy("q36 metal", Some(2), 6, false).expect("max 6"),
            Some(6)
        );
        assert_eq!(
            resolve_metal_pooled_dflash2_policy("q36 metal", Some(4), 2, false).expect("max 4"),
            Some(4)
        );
        assert_eq!(
            resolve_metal_pooled_dflash2_policy("q36 metal", Some(1), 1, false).expect("floor 2"),
            Some(2)
        );
    }

    #[test]
    fn metal_batched_window_policy_validates_early_and_warns_when_non_pooled() {
        for off in [None, Some(""), Some("0"), Some(" 0 ")] {
            assert_eq!(
                resolve_metal_batched_window_policy("q36 metal", off, false).expect("off serial"),
                (false, None)
            );
            assert_eq!(
                resolve_metal_batched_window_policy("q36 metal", off, true).expect("off pooled"),
                (false, None)
            );
        }
        for on in [Some("1"), Some(" 1 ")] {
            assert_eq!(
                resolve_metal_batched_window_policy("q36 metal", on, true).expect("on pooled"),
                (true, None)
            );
            let (active, notice) =
                resolve_metal_batched_window_policy("q36 metal", on, false).expect("on serial");
            assert!(!active);
            let msg = notice.expect("non-pooled =1 must emit notice");
            assert!(msg.contains("q36 metal"), "{msg}");
            assert!(msg.contains(METAL_BATCHED_WINDOW_ENV), "{msg}");
        }

        for bad in ["bogus", "2", "yes", "true", "on", "-1"] {
            for pooled in [false, true] {
                let err = resolve_metal_batched_window_policy("q36 metal", Some(bad), pooled)
                    .expect_err("invalid value must fail closed");
                assert!(matches!(err, EngError::BadRequest(_)), "{err:?}");
                assert!(err.describe().contains(METAL_BATCHED_WINDOW_ENV));
            }
        }
    }
}
