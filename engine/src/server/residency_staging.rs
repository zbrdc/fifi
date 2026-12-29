//! Pressure-aware page-cache retention, advisory residency probes, worker storage-traffic
//! telemetry, and opt-in in-process asynchronous predictive staging for [`super::residency`].
//!
//! All cached weight bytes managed here live strictly in the kernel's reclaimable OS page
//! cache. Advisory readahead and warming are explicitly distinguished from guaranteed
//! residency and committed physical allocations. No persistent host weight cache or second
//! memory authority is created. Mandatory host/cgroup limits continue to be read exclusively
//! through [`crate::family::mem::HostFacts`].
//!
//! `FIFI_RESIDENCY_PREDICTIVE_STAGE` follows tri-state resolution
//! (`env_override.unwrap_or(qualified_default)` with `qualified_default = false` until qualified on
//! device model-switch campaigns). Explicit `0`/`false`/`off`/`no` retains rollback.

use std::fs::File;
use std::io::Read;
use std::path::{Path, PathBuf};
#[cfg(target_os = "linux")]
use std::process::Command;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread::JoinHandle;
use std::time::Instant;

use serde::Serialize;

use crate::family::mem::{HOST_MARGIN_BYTES, HostFacts, Provenance};

/// Chunk size read per loop iteration during advisory warming (keeps transient buffer RSS <= 4 MiB).
const STAGE_READ_CHUNK_BYTES: usize = 4 * 1024 * 1024;

/// Advisory kernel readahead lookahead issued ahead of the sequential streaming buffer.
#[cfg(target_os = "linux")]
const STAGE_WILLNEED_WINDOW_BYTES: u64 = 64 * 1024 * 1024;

/// Bytes warmed between mid-flight host/cgroup pressure re-checks.
const STAGE_PRESSURE_RECHECK_BYTES: u64 = 64 * 1024 * 1024;

/// Residency threshold (percent) at or above which a checkpoint is already warm in OS page cache.
const ALREADY_WARM_PCT: f64 = 98.0;

pub(crate) use crate::family::mem::unified::is_integrated_uma_host;

/// Capability-scoped runtime policy resolution for `FIFI_RESIDENCY_PREDICTIVE_STAGE`, carrying
/// both the effective boolean state and a structured telemetry reason.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct PredictiveStageSelection {
    pub(crate) enabled: bool,
    pub(crate) selection_reason: &'static str,
}

fn apply_predictive_stage_override(
    override_val: crate::env_switch::RollbackOverride,
    is_linux: bool,
    is_integrated_uma: bool,
) -> PredictiveStageSelection {
    match override_val {
        crate::env_switch::RollbackOverride::Unset => {
            predictive_stage_qualified_default_for_host(is_linux, is_integrated_uma)
        }
        crate::env_switch::RollbackOverride::Explicit(flag) => PredictiveStageSelection {
            enabled: flag,
            selection_reason: if flag {
                "explicit_env_on"
            } else {
                "explicit_env_off_rollback"
            },
        },
        crate::env_switch::RollbackOverride::InvalidFailClosed { warning } => {
            eprintln!("residency: {warning}");
            PredictiveStageSelection {
                enabled: false,
                selection_reason: "invalid_env_fail_closed",
            }
        }
    }
}

/// Evaluates an optional raw env value for `FIFI_RESIDENCY_PREDICTIVE_STAGE` against
/// `qualified_default`, failing closed on malformed or non-UTF-8 rollback values.
#[cfg(test)]
pub(crate) fn resolve_predictive_stage_os(
    env_value: Option<&std::ffi::OsStr>,
    qualified_default: bool,
) -> bool {
    match crate::env_switch::eval_rollback_override_os(
        "FIFI_RESIDENCY_PREDICTIVE_STAGE",
        env_value,
        true,
    ) {
        crate::env_switch::RollbackOverride::Unset => qualified_default,
        crate::env_switch::RollbackOverride::Explicit(flag) => flag,
        crate::env_switch::RollbackOverride::InvalidFailClosed { warning } => {
            eprintln!("residency: {warning}");
            false
        }
    }
}

/// Evaluates `FIFI_RESIDENCY_PREDICTIVE_STAGE` against host capabilities (`is_linux`,
/// `is_integrated_uma`) and returns both the effective state and telemetry selection reason.
///
/// Qualified automatic scope: discrete Linux hosts (`is_linux && !is_integrated_uma`) where
/// per-switch local-storage (`storage_guard`) and verified `HostFacts` headroom admission still
/// gate every warming job. Explicit `0`/`false`/`off`/`no` (and malformed/non-UTF-8 set values)
/// fail closed to disabled for rollback.
#[cfg(test)]
pub(crate) fn resolve_predictive_stage_policy_os(
    env_value: Option<&std::ffi::OsStr>,
    is_linux: bool,
    is_integrated_uma: bool,
) -> PredictiveStageSelection {
    apply_predictive_stage_override(
        crate::env_switch::eval_rollback_override_os(
            "FIFI_RESIDENCY_PREDICTIVE_STAGE",
            env_value,
            true,
        ),
        is_linux,
        is_integrated_uma,
    )
}

/// Qualified capability-scoped default for predictive staging.
pub(crate) const fn predictive_stage_qualified_default_for_host(
    is_linux: bool,
    is_integrated_uma: bool,
) -> PredictiveStageSelection {
    if !is_linux {
        PredictiveStageSelection {
            enabled: false,
            selection_reason: "default_off_non_linux",
        }
    } else if is_integrated_uma {
        PredictiveStageSelection {
            enabled: false,
            selection_reason: "default_off_integrated_uma",
        }
    } else {
        PredictiveStageSelection {
            enabled: true,
            selection_reason: "qualified_auto_discrete_linux",
        }
    }
}

/// Qualified default for predictive staging on the current host.
#[cfg(test)]
pub(crate) fn predictive_stage_qualified_default() -> bool {
    predictive_stage_qualified_default_for_host(cfg!(target_os = "linux"), is_integrated_uma_host())
        .enabled
}

/// Tri-state resolution for predictive staging (`env_override.unwrap_or(qualified_default)`).
#[cfg(test)]
pub(crate) fn resolve_predictive_stage(env_override: Option<bool>) -> bool {
    env_override.unwrap_or_else(predictive_stage_qualified_default)
}

/// Effective runtime state and telemetry reason for `FIFI_RESIDENCY_PREDICTIVE_STAGE`.
pub(crate) fn predictive_stage_selection() -> PredictiveStageSelection {
    apply_predictive_stage_override(
        crate::env_switch::read_rollback_override("FIFI_RESIDENCY_PREDICTIVE_STAGE", true),
        cfg!(target_os = "linux"),
        is_integrated_uma_host(),
    )
}

/// Effective runtime state of `FIFI_RESIDENCY_PREDICTIVE_STAGE`.
#[cfg(test)]
pub(crate) fn predictive_stage_enabled() -> bool {
    predictive_stage_selection().enabled
}

/// Advisory OS page-cache residency snapshot for a model's immutable local weight files.
///
/// `advisory_only` is always `true`: OS page cache is reclaimable by the kernel at any time and
/// never counts as guaranteed residency or committed physical backing.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub(crate) struct PageCacheResidency {
    pub(crate) advisory_only: bool,
    pub(crate) file_count: usize,
    pub(crate) total_bytes: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) resident_bytes: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) resident_pct: Option<f64>,
}

/// Actual physical storage traffic and host RSS high-water telemetry captured from a worker.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub(crate) struct WorkerIoReceipt {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) logical_read_bytes: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) physical_storage_read_bytes: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) peak_rss_bytes: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) current_rss_bytes: Option<u64>,
}

/// Inputs to the pressure-aware victim page-cache retention decision.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct VictimPageCacheInput {
    pub(crate) victim_weight_bytes: u64,
    pub(crate) target_weight_bytes: u64,
    pub(crate) cgroup_payload_room: Option<u64>,
    pub(crate) host_spare: u64,
}

/// Outcome of the pressure-aware victim page-cache policy.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PageCacheDisposition {
    Retain(&'static str),
    Reclaim(&'static str),
}

/// Structured receipt recording why an unloaded victim's OS page cache was retained or reclaimed.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub(crate) struct VictimPageCacheReceipt {
    pub(crate) action: &'static str,
    pub(crate) reason: &'static str,
    pub(crate) advisory_only: bool,
    pub(crate) cgroup_bounded: bool,
    pub(crate) files_advised: usize,
    pub(crate) victim_weight_bytes: u64,
    pub(crate) target_weight_bytes: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) host_spare_bytes: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) cgroup_payload_room_bytes: Option<u64>,
}

/// Telemetry receipt for advisory predictive staging during or ahead of a model switch.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub(crate) struct PredictiveStageReceipt {
    pub(crate) enabled: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) selection_reason: Option<&'static str>,
    pub(crate) advisory_only: bool,
    pub(crate) mode: &'static str,
    pub(crate) target_weight_bytes: u64,
    pub(crate) bytes_warmed: u64,
    pub(crate) files_touched: usize,
    pub(crate) elapsed_ms: f64,
    pub(crate) overlapped_with_drain_ms: f64,
    pub(crate) aborted_pressure: bool,
    pub(crate) canceled_for_load: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) physical_storage_read_bytes: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) skip_reason: Option<&'static str>,
}

/// Lists immutable regular model weight files (`*.gguf`, `*.safetensors`, `*.bin`) deterministically,
/// following symlinks (e.g. HuggingFace hub snapshot symlinks into `blobs/`).
pub(crate) fn model_weight_files(model_path: &Path) -> Vec<(PathBuf, u64)> {
    if model_path.is_file() {
        let len = std::fs::metadata(model_path).map_or(0, |m| m.len());
        return vec![(model_path.to_path_buf(), len)];
    }
    let Ok(entries) = std::fs::read_dir(model_path) else {
        return Vec::new();
    };
    let mut files = Vec::new();
    for entry in entries.flatten() {
        let path = entry.path();
        let Ok(meta) = std::fs::metadata(&path) else {
            continue;
        };
        if !meta.is_file() {
            continue;
        }
        let is_weight = path
            .extension()
            .and_then(|ext| ext.to_str())
            .is_some_and(|ext| {
                ext.eq_ignore_ascii_case("gguf")
                    || ext.eq_ignore_ascii_case("safetensors")
                    || ext.eq_ignore_ascii_case("bin")
            });
        if is_weight {
            files.push((path, meta.len()));
        }
    }
    files.sort_by(|a, b| a.0.cmp(&b.0));
    files
}

/// Lists immutable model weight files only after checking both `model_path` and every resolved
/// weight file reside on local storage (`storage_guard::LocalGuard`).
pub(crate) fn local_model_weight_files(
    model_path: &Path,
) -> Result<Vec<(PathBuf, u64)>, &'static str> {
    if !model_path.exists() {
        return Ok(Vec::new());
    }
    let guard = crate::storage_guard::LocalGuard::new().map_err(|_| "non_local_storage")?;
    guard
        .check(model_path, "model weights")
        .map_err(|_| "non_local_storage")?;
    let files = model_weight_files(model_path);
    for (path, _) in &files {
        guard
            .check(path, "model weights")
            .map_err(|_| "non_local_storage")?;
    }
    Ok(files)
}

/// Total size in bytes of immutable local weight files under `model_path`.
pub(crate) fn model_weight_bytes(model_path: &Path) -> u64 {
    model_weight_files(model_path)
        .into_iter()
        .map(|(_, len)| len)
        .fold(0u64, u64::saturating_add)
}

/// Parses `fincore --bytes --noheadings --output RES,SIZE` output into summed `(resident, total)`.
#[cfg(any(test, target_os = "linux"))]
pub(crate) fn parse_fincore_output(stdout: &str) -> Option<(u64, u64)> {
    let mut saw_row = false;
    let mut resident = 0u64;
    let mut total = 0u64;
    for line in stdout.lines() {
        let mut fields = line.split_whitespace();
        let Some(res_str) = fields.next() else {
            continue;
        };
        let size_str = fields.next()?;
        let res = res_str.parse::<u64>().ok()?;
        let size = size_str.parse::<u64>().ok()?;
        resident = resident.saturating_add(res.min(size));
        total = total.saturating_add(size);
        saw_row = true;
    }
    saw_row.then_some((resident, total))
}

/// Observes read-only OS page-cache residency of `model_path`'s local weight files via `fincore`.
///
/// Returns `None` for a `model_path` that contains no regular weight files or resides on non-local
/// storage (refused by `storage_guard` before invoking `fincore`).
pub(crate) fn probe_model_page_cache(model_path: &Path) -> Option<PageCacheResidency> {
    let files = local_model_weight_files(model_path).ok()?;
    if files.is_empty() {
        return None;
    }
    let file_count = files.len();
    let total_bytes: u64 = files
        .iter()
        .map(|(_, len)| *len)
        .fold(0u64, u64::saturating_add);
    let resident_bytes = probe_files_fincore(&files).map(|res| res.min(total_bytes));
    let resident_pct = resident_bytes.and_then(|res| {
        (total_bytes > 0).then(|| round2((res as f64 / total_bytes as f64) * 100.0))
    });
    Some(PageCacheResidency {
        advisory_only: true,
        file_count,
        total_bytes,
        resident_bytes,
        resident_pct,
    })
}

#[cfg(target_os = "linux")]
fn probe_files_fincore(files: &[(PathBuf, u64)]) -> Option<u64> {
    let mut cmd = Command::new("fincore");
    cmd.args(["--bytes", "--noheadings", "--output", "RES,SIZE", "--"]);
    for (path, _) in files {
        cmd.arg(path);
    }
    let output = cmd.output().ok()?;
    if !output.status.success() {
        return None;
    }
    let stdout = String::from_utf8(output.stdout).ok()?;
    let (resident, _) = parse_fincore_output(&stdout)?;
    Some(resident)
}

#[cfg(not(target_os = "linux"))]
fn probe_files_fincore(_files: &[(PathBuf, u64)]) -> Option<u64> {
    None
}

/// Parses Linux `/proc/<pid>/io` into `(rchar, read_bytes)`.
#[cfg(any(test, target_os = "linux"))]
pub(crate) fn parse_proc_io(text: &str) -> (Option<u64>, Option<u64>) {
    let mut rchar = None;
    let mut read_bytes = None;
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix("rchar:") {
            rchar = rest.trim().parse::<u64>().ok();
        } else if let Some(rest) = line.strip_prefix("read_bytes:") {
            read_bytes = rest.trim().parse::<u64>().ok();
        }
    }
    (rchar, read_bytes)
}

/// Parses Linux `/proc/<pid>/status` into `(VmHWM bytes, VmRSS bytes)`.
#[cfg(any(test, target_os = "linux"))]
pub(crate) fn parse_proc_status_rss(text: &str) -> (Option<u64>, Option<u64>) {
    let parse_kib = |rest: &str| -> Option<u64> {
        let mut fields = rest.split_whitespace();
        let kib = fields.next()?.parse::<u64>().ok()?;
        (fields.next() == Some("kB")).then(|| kib.saturating_mul(1024))
    };
    let mut hwm = None;
    let mut rss = None;
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix("VmHWM:") {
            hwm = parse_kib(rest);
        } else if let Some(rest) = line.strip_prefix("VmRSS:") {
            rss = parse_kib(rest);
        }
    }
    (hwm, rss)
}

/// Reads physical/logical read traffic and peak/current host RSS for a live worker pid on Linux.
#[cfg(target_os = "linux")]
pub(crate) fn probe_worker_io_and_rss(pid: u32) -> Option<WorkerIoReceipt> {
    let (logical_read_bytes, physical_storage_read_bytes) =
        std::fs::read_to_string(format!("/proc/{pid}/io"))
            .ok()
            .map_or((None, None), |text| parse_proc_io(&text));
    let (peak_rss_bytes, current_rss_bytes) =
        std::fs::read_to_string(format!("/proc/{pid}/status"))
            .ok()
            .map_or((None, None), |text| parse_proc_status_rss(&text));
    if logical_read_bytes.is_none()
        && physical_storage_read_bytes.is_none()
        && peak_rss_bytes.is_none()
        && current_rss_bytes.is_none()
    {
        return None;
    }
    Some(WorkerIoReceipt {
        logical_read_bytes,
        physical_storage_read_bytes,
        peak_rss_bytes,
        current_rss_bytes,
    })
}

#[cfg(not(target_os = "linux"))]
pub(crate) fn probe_worker_io_and_rss(_pid: u32) -> Option<WorkerIoReceipt> {
    None
}

#[cfg(target_os = "linux")]
pub(crate) fn thread_physical_read_bytes() -> Option<u64> {
    // Strictly read thread-local I/O counters so coordinator or sibling threads never pollute
    // staging telemetry if per-thread accounting is unavailable.
    let text = std::fs::read_to_string("/proc/thread-self/io").ok()?;
    parse_proc_io(&text).1
}

#[cfg(not(target_os = "linux"))]
pub(crate) fn thread_physical_read_bytes() -> Option<u64> {
    None
}

/// Breakdown of a storage read window separating physical block-device I/O from OS page-cache hits.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct PhysicalVsPageCacheReadBytes {
    /// Bytes satisfied by underlying storage I/O (`None` for unavailable thread I/O counters).
    pub(crate) physical_storage_read_bytes: Option<u64>,
    /// Requested bytes satisfied without physical storage I/O (`requested - physical`, or `0` for `O_DIRECT`).
    #[cfg_attr(
        not(test),
        allow(
            dead_code,
            reason = "consumed by unified KV persistent storage read windows alongside physical_storage_read_bytes"
        )
    )]
    pub(crate) os_page_cache_read_bytes: Option<u64>,
}

/// Splits thread-level `read_bytes` deltas against `requested_bytes` and `direct_io` mode.
pub(crate) fn split_physical_vs_page_cache(
    before_read_bytes: Option<u64>,
    after_read_bytes: Option<u64>,
    requested_bytes: u64,
    direct_io: bool,
) -> PhysicalVsPageCacheReadBytes {
    let physical = match (before_read_bytes, after_read_bytes) {
        (Some(before), Some(after)) => Some(after.saturating_sub(before)),
        _ => None,
    };
    let page_cache = if direct_io {
        Some(0)
    } else {
        physical.map(|phys| requested_bytes.saturating_sub(phys))
    };
    PhysicalVsPageCacheReadBytes {
        physical_storage_read_bytes: physical,
        os_page_cache_read_bytes: page_cache,
    }
}

/// Captures thread-local physical storage read counters at the start of an I/O window so storage
/// paths (`residency_staging`, `kv_disk`, `session_park`, `dormant_stage`) share one OS-cache vs
/// physical-read attribution mechanism.
#[derive(Clone, Copy, Debug)]
pub(crate) struct ThreadStorageReadWindow {
    before_read_bytes: Option<u64>,
}

impl ThreadStorageReadWindow {
    pub(crate) fn start() -> Self {
        Self {
            before_read_bytes: thread_physical_read_bytes(),
        }
    }

    pub(crate) fn finish(
        self,
        requested_bytes: u64,
        direct_io: bool,
    ) -> PhysicalVsPageCacheReadBytes {
        split_physical_vs_page_cache(
            self.before_read_bytes,
            thread_physical_read_bytes(),
            requested_bytes,
            direct_io,
        )
    }
}

/// Decides whether an unloaded victim model's OS page cache should be retained or reclaimed.
///
/// This decision is unlike an unconditional discard on bounded cgroups. Clean immutable checkpoint
/// pages are retained for positive host payload spare headroom and enclosing cgroup payload room,
/// both fitting the incoming target model's uncached bytes. The retention avoids cold NVMe re-reads
/// on back-and-forth switches. Zero headroom always reclaims so stale victim `active_file` pages
/// never block the next worker's admission even for an already warm target checkpoint.
pub(crate) fn decide_victim_page_cache(input: VictimPageCacheInput) -> PageCacheDisposition {
    if input.victim_weight_bytes == 0 {
        return PageCacheDisposition::Retain("no_victim_weight_files");
    }
    if let Some(cgroup_room) = input.cgroup_payload_room {
        if cgroup_room == 0 || cgroup_room < input.target_weight_bytes {
            return PageCacheDisposition::Reclaim("bounded_cgroup_pressure");
        }
        if input.host_spare == 0 || input.host_spare < input.target_weight_bytes {
            return PageCacheDisposition::Reclaim("host_spare_pressure_in_bounded_cgroup");
        }
        return PageCacheDisposition::Retain("bounded_cgroup_headroom_fits_target");
    }
    if input.host_spare > 0 && input.host_spare >= input.target_weight_bytes {
        PageCacheDisposition::Retain("uncapped_host_headroom_fits_target")
    } else {
        PageCacheDisposition::Reclaim("host_spare_pressure")
    }
}

/// Evaluates pressure-aware retention via [`HostFacts`] and advises `POSIX_FADV_DONTNEED` only for
/// headroom pressure that requires releasing the unloaded victim's clean file cache.
pub(crate) fn apply_victim_page_cache_policy(
    victim_dir: &Path,
    target_dir: &Path,
    target_already_resident_bytes: Option<u64>,
) -> VictimPageCacheReceipt {
    let victim_weight_bytes = model_weight_bytes(victim_dir);
    let target_weight_bytes = model_weight_bytes(target_dir);
    let target_uncached_bytes = target_weight_bytes.saturating_sub(
        target_already_resident_bytes
            .unwrap_or(0)
            .min(target_weight_bytes),
    );
    if victim_weight_bytes == 0 {
        return VictimPageCacheReceipt {
            action: "retained",
            reason: "no_victim_weight_files",
            advisory_only: true,
            cgroup_bounded: false,
            files_advised: 0,
            victim_weight_bytes,
            target_weight_bytes,
            host_spare_bytes: None,
            cgroup_payload_room_bytes: None,
        };
    }
    let Ok(host) = HostFacts::read("the residency manager", "residency") else {
        let files_advised = reclaim_model_file_page_cache(victim_dir);
        return VictimPageCacheReceipt {
            action: "reclaimed",
            reason: "host_facts_unavailable",
            advisory_only: true,
            cgroup_bounded: false,
            files_advised,
            victim_weight_bytes,
            target_weight_bytes,
            host_spare_bytes: None,
            cgroup_payload_room_bytes: None,
        };
    };
    let cgroup_room = host.cgroup_payload_room();
    let host_spare = host.payload_spare();
    let disposition =
        decide_victim_page_cache_with_facts(&host, victim_weight_bytes, target_uncached_bytes);
    match disposition {
        PageCacheDisposition::Retain(reason) => VictimPageCacheReceipt {
            action: "retained",
            reason,
            advisory_only: true,
            cgroup_bounded: cgroup_room.is_some(),
            files_advised: 0,
            victim_weight_bytes,
            target_weight_bytes,
            host_spare_bytes: Some(host_spare),
            cgroup_payload_room_bytes: cgroup_room,
        },
        PageCacheDisposition::Reclaim(reason) => {
            let files_advised = reclaim_model_file_page_cache(victim_dir);
            VictimPageCacheReceipt {
                action: "reclaimed",
                reason,
                advisory_only: true,
                cgroup_bounded: cgroup_room.is_some(),
                files_advised,
                victim_weight_bytes,
                target_weight_bytes,
                host_spare_bytes: Some(host_spare),
                cgroup_payload_room_bytes: cgroup_room,
            }
        }
    }
}

/// Advises the kernel to evict clean file page cache for the unloaded model's weight file(s).
/// Returns the number of files advised.
#[cfg(target_os = "linux")]
pub(crate) fn reclaim_model_file_page_cache(model_path: &Path) -> usize {
    let files = model_weight_files(model_path);
    let mut count = 0usize;
    for (path, _) in files {
        let Ok(file) = File::open(&path) else {
            continue;
        };
        if rustix::fs::fadvise(&file, 0, None, rustix::fs::Advice::DontNeed).is_ok() {
            count += 1;
        }
    }
    count
}

#[cfg(not(target_os = "linux"))]
pub(crate) fn reclaim_model_file_page_cache(_model_path: &Path) -> usize {
    0
}

/// Checks whether advisory page-cache warming is safe under current host and cgroup headroom.
pub(crate) fn admit_predictive_staging(
    remaining_bytes: u64,
    cgroup_payload_room: Option<u64>,
    host_payload_spare: u64,
    host_safety_margin: u64,
) -> Result<(), &'static str> {
    if let Some(cgroup_room) = cgroup_payload_room
        && (cgroup_room == 0 || cgroup_room < remaining_bytes)
    {
        return Err("cgroup_room_insufficient");
    }
    if host_payload_spare < host_safety_margin {
        return Err("host_spare_below_margin");
    }
    if host_payload_spare < remaining_bytes {
        return Err("host_spare_insufficient_for_target");
    }
    Ok(())
}

/// Internal outcome produced by a background predictive-staging worker thread.
#[derive(Debug)]
struct StageThreadOutcome {
    bytes_warmed: u64,
    files_touched: usize,
    elapsed_ms: f64,
    aborted_pressure: bool,
    canceled_for_load: bool,
    physical_storage_read_bytes: Option<u64>,
}

/// Handle to one in-process cancellable advisory predictive-staging job.
pub(crate) struct ActiveStageJob {
    target_id: String,
    mode: &'static str,
    target_weight_bytes: u64,
    cancel: Arc<AtomicBool>,
    started_at: Instant,
    handle: Option<JoinHandle<StageThreadOutcome>>,
    immediate_receipt: Option<PredictiveStageReceipt>,
}

impl ActiveStageJob {
    /// Starts an in-process cancellable advisory staging job for `target_id` / `model_dir`.
    ///
    /// Never fails serving: skips cleanly for a non-local checkpoint, one already warm in OS page
    /// cache, or host/cgroup headroom that does not admit warming.
    pub(crate) fn start(target_id: String, model_dir: PathBuf, mode: &'static str) -> Self {
        Self::start_with_probe(target_id, model_dir, mode, None)
    }

    /// Starts an in-process advisory staging job reusing an optional pre-existing `fincore` probe.
    pub(crate) fn start_with_probe(
        target_id: String,
        model_dir: PathBuf,
        mode: &'static str,
        pre_probe: Option<&PageCacheResidency>,
    ) -> Self {
        let started_at = Instant::now();
        let files = match local_model_weight_files(&model_dir) {
            Ok(files) => files,
            Err(reason) => return Self::skipped(target_id, 0, reason),
        };
        let target_weight_bytes: u64 = files
            .iter()
            .map(|(_, len)| *len)
            .fold(0u64, u64::saturating_add);
        if files.is_empty() || target_weight_bytes == 0 {
            return Self::skipped(target_id, target_weight_bytes, "no_weight_files");
        }
        let owned_probe;
        let probe = match pre_probe {
            Some(existing) => Some(existing),
            None => {
                owned_probe = probe_model_page_cache(&model_dir);
                owned_probe.as_ref()
            }
        };
        let mut already_resident_bytes = 0u64;
        if let Some(probe) = probe {
            if probe
                .resident_pct
                .is_some_and(|pct| pct >= ALREADY_WARM_PCT)
            {
                return Self::skipped(target_id, target_weight_bytes, "already_warm");
            }
            already_resident_bytes = probe.resident_bytes.unwrap_or(0);
        }
        let uncached_bytes = target_weight_bytes.saturating_sub(already_resident_bytes);
        if let Err(reason) = admit_host_predictive_staging(uncached_bytes) {
            return Self::skipped(target_id, target_weight_bytes, reason);
        }

        let cancel = Arc::new(AtomicBool::new(false));
        let cancel_worker = Arc::clone(&cancel);
        let safe_id: String = target_id
            .chars()
            .map(|c| if c == '\0' { '_' } else { c })
            .take(48)
            .collect();
        let thread_name = format!("residency-stage-{safe_id}");
        let spawned = std::thread::Builder::new()
            .name(thread_name)
            .spawn(move || warm_files_advisory(files, uncached_bytes, cancel_worker));
        match spawned {
            Ok(handle) => Self {
                target_id,
                mode,
                target_weight_bytes,
                cancel,
                started_at,
                handle: Some(handle),
                immediate_receipt: None,
            },
            Err(_) => Self::skipped(target_id, target_weight_bytes, "thread_spawn_failed"),
        }
    }

    fn skipped(target_id: String, target_weight_bytes: u64, reason: &'static str) -> Self {
        let mode = match reason {
            "already_warm" => "skipped_already_warm",
            "non_local_storage" => "skipped_non_local",
            "cgroup_room_insufficient"
            | "host_spare_below_margin"
            | "host_spare_insufficient_for_target" => "skipped_pressure",
            _ => "skipped",
        };
        Self {
            target_id,
            mode,
            target_weight_bytes,
            cancel: Arc::new(AtomicBool::new(true)),
            started_at: Instant::now(),
            handle: None,
            immediate_receipt: Some(PredictiveStageReceipt {
                enabled: true,
                selection_reason: None,
                advisory_only: true,
                mode,
                target_weight_bytes,
                bytes_warmed: 0,
                files_touched: 0,
                elapsed_ms: 0.0,
                overlapped_with_drain_ms: 0.0,
                aborted_pressure: false,
                canceled_for_load: false,
                physical_storage_read_bytes: None,
                skip_reason: Some(reason),
            }),
        }
    }

    pub(crate) fn target_id(&self) -> &str {
        &self.target_id
    }

    /// Signals cancellation, joins the background warmer thread cleanly, and builds its receipt.
    pub(crate) fn finish_for_load(self, overlapped_with_drain_ms: f64) -> PredictiveStageReceipt {
        self.finalize(overlapped_with_drain_ms, false)
    }

    /// Cancels and joins the warmer on shutdown or target replacement, returning its receipt so
    /// wasted speculative staging bytes and physical reads are accounted explicitly.
    pub(crate) fn cancel_and_join(self) -> PredictiveStageReceipt {
        self.finalize(0.0, true)
    }

    fn finalize(
        mut self,
        overlapped_with_drain_ms: f64,
        force_canceled: bool,
    ) -> PredictiveStageReceipt {
        if let Some(receipt) = self.immediate_receipt.take() {
            return receipt;
        }
        self.cancel.store(true, Ordering::Release);
        let outcome = self
            .handle
            .take()
            .and_then(|h| h.join().ok())
            .unwrap_or_else(|| StageThreadOutcome {
                bytes_warmed: 0,
                files_touched: 0,
                elapsed_ms: self.started_at.elapsed().as_secs_f64() * 1000.0,
                aborted_pressure: false,
                canceled_for_load: true,
                physical_storage_read_bytes: None,
            });
        PredictiveStageReceipt {
            enabled: true,
            selection_reason: None,
            advisory_only: true,
            mode: self.mode,
            target_weight_bytes: self.target_weight_bytes,
            bytes_warmed: outcome.bytes_warmed,
            files_touched: outcome.files_touched,
            elapsed_ms: round2(outcome.elapsed_ms),
            overlapped_with_drain_ms: round2(overlapped_with_drain_ms),
            aborted_pressure: outcome.aborted_pressure,
            canceled_for_load: force_canceled || outcome.canceled_for_load,
            physical_storage_read_bytes: outcome.physical_storage_read_bytes,
            skip_reason: None,
        }
    }
}

impl Drop for ActiveStageJob {
    fn drop(&mut self) {
        self.cancel.store(true, Ordering::Release);
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

fn decide_victim_page_cache_with_facts(
    host: &HostFacts,
    victim_weight_bytes: u64,
    target_uncached_bytes: u64,
) -> PageCacheDisposition {
    if matches!(host.provenance(), Provenance::Bare(_)) {
        return PageCacheDisposition::Reclaim("unverified_cgroup_provenance");
    }
    decide_victim_page_cache(VictimPageCacheInput {
        victim_weight_bytes,
        target_weight_bytes: target_uncached_bytes,
        cgroup_payload_room: host.cgroup_payload_room(),
        host_spare: host.payload_spare(),
    })
}

fn admit_predictive_staging_with_facts(
    host: &HostFacts,
    remaining_bytes: u64,
) -> Result<(), &'static str> {
    if matches!(host.provenance(), Provenance::Bare(_)) {
        return Err("unverified_cgroup_provenance");
    }
    admit_predictive_staging(
        remaining_bytes,
        host.cgroup_payload_room(),
        host.payload_spare(),
        HOST_MARGIN_BYTES,
    )
}

fn admit_host_predictive_staging(remaining_bytes: u64) -> Result<(), &'static str> {
    let host = HostFacts::read("residency predictive stage", "residency")
        .map_err(|_| "host_facts_unavailable")?;
    admit_predictive_staging_with_facts(&host, remaining_bytes)
}

fn warm_files_advisory(
    files: Vec<(PathBuf, u64)>,
    uncached_target_bytes: u64,
    cancel: Arc<AtomicBool>,
) -> StageThreadOutcome {
    warm_files_with_pressure_check(
        files,
        uncached_target_bytes,
        cancel,
        STAGE_READ_CHUNK_BYTES,
        STAGE_PRESSURE_RECHECK_BYTES,
        |remaining| admit_host_predictive_staging(remaining).is_ok(),
    )
}

struct WarmConfig<'a> {
    uncached_target_bytes: u64,
    pressure_recheck_bytes: u64,
    cancel: &'a AtomicBool,
}

#[derive(Default)]
struct WarmProgress {
    bytes_warmed: u64,
    since_check: u64,
    files_touched: usize,
    aborted_pressure: bool,
    canceled_for_load: bool,
}

enum FileWarmStop {
    Finished,
    Canceled,
    PressureAborted,
}

struct FileReadahead {
    #[cfg(target_os = "linux")]
    file_len: u64,
    #[cfg(target_os = "linux")]
    file_offset: u64,
    #[cfg(target_os = "linux")]
    next_willneed_offset: u64,
}

impl FileReadahead {
    fn open(file: &File, file_len: u64) -> Self {
        #[cfg(target_os = "linux")]
        {
            let _ = rustix::fs::fadvise(file, 0, None, rustix::fs::Advice::Sequential);
            let initial_window = file_len.min(STAGE_WILLNEED_WINDOW_BYTES);
            if initial_window > 0 {
                let _ = rustix::fs::fadvise(
                    file,
                    0,
                    std::num::NonZeroU64::new(initial_window),
                    rustix::fs::Advice::WillNeed,
                );
            }
            Self {
                file_len,
                file_offset: 0,
                next_willneed_offset: STAGE_WILLNEED_WINDOW_BYTES,
            }
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = (file, file_len);
            Self {}
        }
    }

    fn advance(&mut self, file: &File, bytes_read: u64) {
        #[cfg(target_os = "linux")]
        {
            self.file_offset = self.file_offset.saturating_add(bytes_read);
            if self.file_offset >= self.file_len || self.file_offset < self.next_willneed_offset {
                return;
            }
            let ahead = (self.file_len - self.file_offset).min(STAGE_WILLNEED_WINDOW_BYTES);
            if let Some(len) = std::num::NonZeroU64::new(ahead) {
                let _ = rustix::fs::fadvise(
                    file,
                    self.file_offset,
                    Some(len),
                    rustix::fs::Advice::WillNeed,
                );
            }
            self.next_willneed_offset =
                self.file_offset.saturating_add(STAGE_WILLNEED_WINDOW_BYTES);
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = (file, bytes_read);
        }
    }
}

fn warm_one_file(
    file: &mut File,
    file_len: u64,
    buf: &mut [u8],
    config: &WarmConfig<'_>,
    progress: &mut WarmProgress,
    pressure_ok_fn: &mut impl FnMut(u64) -> bool,
) -> FileWarmStop {
    let mut readahead = FileReadahead::open(file, file_len);
    let mut touched_this_file = false;
    loop {
        if config.cancel.load(Ordering::Acquire) {
            return FileWarmStop::Canceled;
        }
        let n = match file.read(buf) {
            Ok(0) => return FileWarmStop::Finished,
            Ok(n) => n,
            Err(err) if err.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(_) => return FileWarmStop::Finished,
        };
        if !touched_this_file {
            touched_this_file = true;
            progress.files_touched += 1;
        }
        let n_u64 = n as u64;
        progress.bytes_warmed = progress.bytes_warmed.saturating_add(n_u64);
        progress.since_check = progress.since_check.saturating_add(n_u64);
        readahead.advance(file, n_u64);

        if progress.since_check >= config.pressure_recheck_bytes {
            progress.since_check = 0;
            let remaining = config
                .uncached_target_bytes
                .saturating_sub(progress.bytes_warmed);
            if !pressure_ok_fn(remaining) {
                return FileWarmStop::PressureAborted;
            }
        }
    }
}

fn warm_files_with_pressure_check(
    files: Vec<(PathBuf, u64)>,
    uncached_target_bytes: u64,
    cancel: Arc<AtomicBool>,
    chunk_bytes: usize,
    pressure_recheck_bytes: u64,
    mut pressure_ok_fn: impl FnMut(u64) -> bool,
) -> StageThreadOutcome {
    let began = Instant::now();
    let read_window = ThreadStorageReadWindow::start();
    let mut buf = vec![0u8; chunk_bytes.max(4096)];
    let config = WarmConfig {
        uncached_target_bytes,
        pressure_recheck_bytes,
        cancel: &cancel,
    };
    let mut progress = WarmProgress::default();

    for (path, file_len) in files {
        if cancel.load(Ordering::Acquire) {
            progress.canceled_for_load = true;
            break;
        }
        let Ok(mut file) = File::open(&path) else {
            continue;
        };
        match warm_one_file(
            &mut file,
            file_len,
            &mut buf,
            &config,
            &mut progress,
            &mut pressure_ok_fn,
        ) {
            FileWarmStop::Finished => {}
            FileWarmStop::Canceled => {
                progress.canceled_for_load = true;
                break;
            }
            FileWarmStop::PressureAborted => {
                progress.aborted_pressure = true;
                break;
            }
        }
    }

    let physical_storage_read_bytes = read_window
        .finish(progress.bytes_warmed, false)
        .physical_storage_read_bytes;

    StageThreadOutcome {
        bytes_warmed: progress.bytes_warmed,
        files_touched: progress.files_touched,
        elapsed_ms: began.elapsed().as_secs_f64() * 1000.0,
        aborted_pressure: progress.aborted_pressure,
        canceled_for_load: progress.canceled_for_load,
        physical_storage_read_bytes,
    }
}

pub(super) fn round2(val: f64) -> f64 {
    (val * 100.0).round() / 100.0
}

#[cfg(test)]
mod tests {
    use super::*;

    const GIB: u64 = 1 << 30;

    #[test]
    fn predictive_stage_switch_resolves_tri_state_with_capability_auto_and_rollback() {
        let discrete_linux = predictive_stage_qualified_default_for_host(true, false);
        assert_eq!(
            discrete_linux,
            PredictiveStageSelection {
                enabled: true,
                selection_reason: "qualified_auto_discrete_linux",
            }
        );
        let uma_linux = predictive_stage_qualified_default_for_host(true, true);
        assert_eq!(
            uma_linux,
            PredictiveStageSelection {
                enabled: false,
                selection_reason: "default_off_integrated_uma",
            }
        );
        let non_linux = predictive_stage_qualified_default_for_host(false, true);
        assert_eq!(
            non_linux,
            PredictiveStageSelection {
                enabled: false,
                selection_reason: "default_off_non_linux",
            }
        );
        let host_default = predictive_stage_qualified_default();
        assert_eq!(resolve_predictive_stage(None), host_default);
        assert!(resolve_predictive_stage(Some(true)));
        assert!(!resolve_predictive_stage(Some(false)));
        use crate::env_switch::parse_bool_word_yes_no;
        assert_eq!(parse_bool_word_yes_no("1"), Some(true));
        assert_eq!(parse_bool_word_yes_no(" true "), Some(true));
        assert_eq!(parse_bool_word_yes_no("ON"), Some(true));
        assert_eq!(parse_bool_word_yes_no("yes"), Some(true));
        assert_eq!(parse_bool_word_yes_no("0"), Some(false));
        assert_eq!(parse_bool_word_yes_no("false"), Some(false));
        assert_eq!(parse_bool_word_yes_no("off"), Some(false));
        assert_eq!(parse_bool_word_yes_no("no"), Some(false));
        assert_eq!(parse_bool_word_yes_no(""), None);
        assert_eq!(parse_bool_word_yes_no("maybe"), None);

        // Policy selection reasons cover unset, explicit on/off, and fail-closed invalid/non-UTF-8.
        assert_eq!(
            resolve_predictive_stage_policy_os(None, true, false),
            discrete_linux
        );
        assert_eq!(
            resolve_predictive_stage_policy_os(Some(std::ffi::OsStr::new("1")), false, true),
            PredictiveStageSelection {
                enabled: true,
                selection_reason: "explicit_env_on",
            }
        );
        assert_eq!(
            resolve_predictive_stage_policy_os(Some(std::ffi::OsStr::new("0")), true, false),
            PredictiveStageSelection {
                enabled: false,
                selection_reason: "explicit_env_off_rollback",
            }
        );
        assert_eq!(
            resolve_predictive_stage_policy_os(Some(std::ffi::OsStr::new("maybe")), true, false),
            PredictiveStageSelection {
                enabled: false,
                selection_reason: "invalid_env_fail_closed",
            }
        );
        assert!(resolve_predictive_stage_os(None, true));
        assert!(!resolve_predictive_stage_os(None, false));
        assert!(resolve_predictive_stage_os(
            Some(std::ffi::OsStr::new("yes")),
            false
        ));
        assert!(!resolve_predictive_stage_os(
            Some(std::ffi::OsStr::new("maybe")),
            true
        ));
        #[cfg(unix)]
        {
            use std::os::unix::ffi::OsStrExt;
            assert_eq!(
                resolve_predictive_stage_policy_os(
                    Some(std::ffi::OsStr::from_bytes(b"\xff")),
                    true,
                    false
                ),
                PredictiveStageSelection {
                    enabled: false,
                    selection_reason: "invalid_env_fail_closed",
                }
            );
            assert!(!resolve_predictive_stage_os(
                Some(std::ffi::OsStr::from_bytes(b"\xff")),
                true
            ));
        }

        // Exercise real process environment resolution (unset, "1", "0", "invalid") via child.
        if std::env::var_os("FIFI_TEST_PREDICTIVE_STAGE_CHILD").is_some() {
            return;
        }
        let exe = std::env::current_exe().expect("current_exe");
        let run_child = |val: Option<&str>, expect_enabled: bool, expect_reason: &str| {
            let mut cmd = std::process::Command::new(&exe);
            cmd.arg("--exact")
                .arg("server::residency_staging::tests::predictive_stage_switch_child_probe")
                .env("FIFI_TEST_PREDICTIVE_STAGE_CHILD", "1")
                .env(
                    "FIFI_TEST_PREDICTIVE_STAGE_EXPECT",
                    if expect_enabled { "1" } else { "0" },
                )
                .env("FIFI_TEST_PREDICTIVE_STAGE_REASON", expect_reason);
            match val {
                Some(v) => cmd.env("FIFI_RESIDENCY_PREDICTIVE_STAGE", v),
                None => cmd.env_remove("FIFI_RESIDENCY_PREDICTIVE_STAGE"),
            };
            let out = cmd.output().expect("spawn child test");
            assert!(
                out.status.success(),
                "child probe failed for {val:?}: stdout={} stderr={}",
                String::from_utf8_lossy(&out.stdout),
                String::from_utf8_lossy(&out.stderr)
            );
        };
        let host_sel = predictive_stage_qualified_default_for_host(
            cfg!(target_os = "linux"),
            is_integrated_uma_host(),
        );
        run_child(None, host_sel.enabled, host_sel.selection_reason);
        run_child(Some("1"), true, "explicit_env_on");
        run_child(Some("0"), false, "explicit_env_off_rollback");
        run_child(Some("invalid"), false, "invalid_env_fail_closed");
    }

    #[test]
    fn predictive_stage_switch_child_probe() {
        let Some(expect) = std::env::var_os("FIFI_TEST_PREDICTIVE_STAGE_EXPECT") else {
            return;
        };
        let sel = predictive_stage_selection();
        assert_eq!(sel.enabled, expect == "1");
        assert_eq!(predictive_stage_enabled(), expect == "1");
        if let Some(reason) = std::env::var_os("FIFI_TEST_PREDICTIVE_STAGE_REASON") {
            assert_eq!(sel.selection_reason, reason.to_string_lossy());
        }
    }

    #[test]
    fn victim_page_cache_policy_retains_when_headroom_fits_and_reclaims_only_under_pressure() {
        // Bounded cgroup with ample room for the incoming target retains victim cache instead
        // of unconditionally discarding warm checkpoint pages.
        assert_eq!(
            decide_victim_page_cache(VictimPageCacheInput {
                victim_weight_bytes: 16 * GIB,
                target_weight_bytes: 12 * GIB,
                cgroup_payload_room: Some(20 * GIB),
                host_spare: 32 * GIB,
            }),
            PageCacheDisposition::Retain("bounded_cgroup_headroom_fits_target")
        );

        // Tight bounded cgroup where incoming target exceeds cgroup payload room reclaims.
        assert_eq!(
            decide_victim_page_cache(VictimPageCacheInput {
                victim_weight_bytes: 16 * GIB,
                target_weight_bytes: 12 * GIB,
                cgroup_payload_room: Some(8 * GIB),
                host_spare: 32 * GIB,
            }),
            PageCacheDisposition::Reclaim("bounded_cgroup_pressure")
        );

        // Roomy cgroup but tight host spare still reclaims cleanly.
        assert_eq!(
            decide_victim_page_cache(VictimPageCacheInput {
                victim_weight_bytes: 16 * GIB,
                target_weight_bytes: 12 * GIB,
                cgroup_payload_room: Some(20 * GIB),
                host_spare: 6 * GIB,
            }),
            PageCacheDisposition::Reclaim("host_spare_pressure_in_bounded_cgroup")
        );

        // Uncapped host with spare >= target retains warm victim cache.
        assert_eq!(
            decide_victim_page_cache(VictimPageCacheInput {
                victim_weight_bytes: 16 * GIB,
                target_weight_bytes: 12 * GIB,
                cgroup_payload_room: None,
                host_spare: 24 * GIB,
            }),
            PageCacheDisposition::Retain("uncapped_host_headroom_fits_target")
        );

        // Uncapped host under host memory pressure reclaims victim cache.
        assert_eq!(
            decide_victim_page_cache(VictimPageCacheInput {
                victim_weight_bytes: 16 * GIB,
                target_weight_bytes: 12 * GIB,
                cgroup_payload_room: None,
                host_spare: 8 * GIB,
            }),
            PageCacheDisposition::Reclaim("host_spare_pressure")
        );

        // Zero cgroup room or zero host spare must reclaim stale victim active_file even when
        // the incoming target is already warm (target_weight_bytes == 0 uncached).
        assert_eq!(
            decide_victim_page_cache(VictimPageCacheInput {
                victim_weight_bytes: 16 * GIB,
                target_weight_bytes: 0,
                cgroup_payload_room: Some(0),
                host_spare: 16 * GIB,
            }),
            PageCacheDisposition::Reclaim("bounded_cgroup_pressure")
        );
        assert_eq!(
            decide_victim_page_cache(VictimPageCacheInput {
                victim_weight_bytes: 16 * GIB,
                target_weight_bytes: 0,
                cgroup_payload_room: None,
                host_spare: 0,
            }),
            PageCacheDisposition::Reclaim("host_spare_pressure")
        );

        // No victim weight files is always a no-op retain.
        assert_eq!(
            decide_victim_page_cache(VictimPageCacheInput {
                victim_weight_bytes: 0,
                target_weight_bytes: 12 * GIB,
                cgroup_payload_room: Some(0),
                host_spare: 0,
            }),
            PageCacheDisposition::Retain("no_victim_weight_files")
        );
    }

    #[test]
    fn predictive_staging_admission_enforces_cgroup_room_and_host_margin() {
        assert_eq!(
            admit_predictive_staging(10 * GIB, None, 16 * GIB, HOST_MARGIN_BYTES),
            Ok(())
        );
        assert_eq!(
            admit_predictive_staging(10 * GIB, Some(12 * GIB), 16 * GIB, HOST_MARGIN_BYTES),
            Ok(())
        );
        assert_eq!(
            admit_predictive_staging(10 * GIB, Some(8 * GIB), 16 * GIB, HOST_MARGIN_BYTES),
            Err("cgroup_room_insufficient")
        );
        assert_eq!(
            admit_predictive_staging(0, Some(0), 16 * GIB, HOST_MARGIN_BYTES),
            Err("cgroup_room_insufficient")
        );
        assert_eq!(
            admit_predictive_staging(10 * GIB, None, HOST_MARGIN_BYTES - 1, HOST_MARGIN_BYTES),
            Err("host_spare_below_margin")
        );
        // Uncapped host above HOST_MARGIN_BYTES but below remaining target size must refuse.
        assert_eq!(
            admit_predictive_staging(20 * GIB, None, 4 * GIB, HOST_MARGIN_BYTES),
            Err("host_spare_insufficient_for_target")
        );
    }

    #[test]
    fn parses_fincore_proc_io_and_proc_status_cleanly() {
        let fincore_out = "4096 8192\n16384 16384\n";
        assert_eq!(parse_fincore_output(fincore_out), Some((20480, 24576)));
        assert_eq!(parse_fincore_output(""), None);
        assert_eq!(parse_fincore_output("bad line\n"), None);

        let proc_io = "rchar: 123456\nwchar: 789\nread_bytes: 65536\nwrite_bytes: 0\n";
        assert_eq!(parse_proc_io(proc_io), (Some(123_456), Some(65_536)));

        let proc_status = "Name:\tfifisrv\nVmHWM:\t  4096 kB\nVmRSS:\t  2048 kB\n";
        assert_eq!(
            parse_proc_status_rss(proc_status),
            (Some(4096 * 1024), Some(2048 * 1024))
        );
    }

    #[test]
    fn active_stage_job_warms_local_weight_file_and_reports_advisory_receipt() {
        let dir = tempfile::tempdir().expect("tempdir");
        let weight = dir.path().join("model.gguf");
        let payload = vec![0x5au8; 2 * 1024 * 1024];
        std::fs::write(&weight, &payload).expect("write weight");
        let file = File::open(&weight).expect("open");
        file.sync_all().expect("sync");
        drop(file);
        // Evict clean cache so predictive stage actually warms the file (on non-tmpfs local FS).
        let _ = reclaim_model_file_page_cache(dir.path());

        let job = ActiveStageJob::start(
            "target-a".to_string(),
            dir.path().to_path_buf(),
            "in_process_overlapped",
        );
        // Wait briefly for the 2 MiB local fixture read to complete before joining.
        std::thread::sleep(std::time::Duration::from_millis(50));
        let receipt = job.finish_for_load(12.345);
        assert!(receipt.enabled);
        assert!(receipt.advisory_only);
        assert_eq!(receipt.target_weight_bytes, payload.len() as u64);
        if receipt.skip_reason.is_some() {
            assert_eq!(receipt.overlapped_with_drain_ms, 0.0);
        } else {
            assert_eq!(receipt.overlapped_with_drain_ms, 12.35);
        }
        // On tmpfs / already-cached FS, fincore may report already_warm; on block FS it warms 2 MiB;
        // on non-Linux hosts under cfg(test), `/proc/meminfo` is absent.
        assert!(
            receipt.bytes_warmed == payload.len() as u64
                || receipt.skip_reason == Some("already_warm")
                || receipt.skip_reason == Some("cgroup_room_insufficient")
                || receipt.skip_reason == Some("host_spare_below_margin")
                || receipt.skip_reason == Some("host_spare_insufficient_for_target")
                || receipt.skip_reason == Some("unverified_cgroup_provenance")
                || (!cfg!(target_os = "linux")
                    && receipt.skip_reason == Some("host_facts_unavailable")),
            "{receipt:?}"
        );
    }

    #[test]
    #[cfg(target_os = "linux")]
    fn active_stage_job_refuses_non_local_nfs_storage_and_symlinked_nfs_shards() {
        let dir = tempfile::tempdir().expect("tempdir");
        let weight = dir.path().join("model.gguf");
        std::fs::write(&weight, vec![0x11u8; 8192]).expect("write weight");
        let receipt = crate::storage_guard::seam::with_nfs_at(dir.path(), || {
            assert_eq!(probe_model_page_cache(dir.path()), None);
            let job = ActiveStageJob::start(
                "nfs-model".to_string(),
                dir.path().to_path_buf(),
                "in_process_overlapped",
            );
            job.finish_for_load(0.0)
        });
        assert_eq!(receipt.mode, "skipped_non_local");
        assert_eq!(receipt.skip_reason, Some("non_local_storage"));
        assert_eq!(receipt.bytes_warmed, 0);
        assert_eq!(receipt.overlapped_with_drain_ms, 0.0);
        assert!(receipt.advisory_only);

        // A local directory containing a shard symlinked into an NFS mount must also be refused.
        let local_dir = tempfile::tempdir().expect("local dir");
        let nfs_dir = tempfile::tempdir().expect("nfs dir");
        let nfs_blob = nfs_dir.path().join("blob.gguf");
        std::fs::write(&nfs_blob, vec![0x22u8; 8192]).expect("write blob");
        std::os::unix::fs::symlink(&nfs_blob, local_dir.path().join("shard.gguf"))
            .expect("symlink to nfs");
        let receipt = crate::storage_guard::seam::with_nfs_at(nfs_dir.path(), || {
            assert_eq!(probe_model_page_cache(local_dir.path()), None);
            let job = ActiveStageJob::start(
                "nfs-symlink-model".to_string(),
                local_dir.path().to_path_buf(),
                "in_process_overlapped",
            );
            job.finish_for_load(10.0)
        });
        assert_eq!(receipt.mode, "skipped_non_local");
        assert_eq!(receipt.skip_reason, Some("non_local_storage"));
        assert_eq!(receipt.overlapped_with_drain_ms, 0.0);
    }

    #[test]
    #[cfg(unix)]
    fn model_weight_files_follows_local_huggingface_hub_symlinks() {
        let dir = tempfile::tempdir().expect("tempdir");
        let blobs = dir.path().join("blobs");
        let snap = dir.path().join("snapshots/rev1");
        std::fs::create_dir_all(&blobs).expect("blobs");
        std::fs::create_dir_all(&snap).expect("snap");
        let blob = blobs.join("sha256-deadbeef");
        std::fs::write(&blob, vec![0x42u8; 12288]).expect("write blob");
        let link = snap.join("model.gguf");
        std::os::unix::fs::symlink(&blob, &link).expect("symlink");

        let found = model_weight_files(&snap);
        assert_eq!(found.len(), 1);
        assert_eq!(found[0].0, link);
        assert_eq!(found[0].1, 12288);
        let probe = probe_model_page_cache(&snap).expect("probe symlinked snapshot");
        assert!(probe.advisory_only);
        assert_eq!(probe.file_count, 1);
        assert_eq!(probe.total_bytes, 12288);
    }

    #[test]
    fn warm_files_aborts_mid_flight_when_pressure_check_fails() {
        let dir = tempfile::tempdir().expect("tempdir");
        let weight = dir.path().join("big.gguf");
        let len = 64 * 1024u64;
        std::fs::write(&weight, vec![0x77u8; len as usize]).expect("write");
        let mut checks = 0usize;
        let outcome = warm_files_with_pressure_check(
            vec![(weight, len)],
            len,
            Arc::new(AtomicBool::new(false)),
            8 * 1024,
            16 * 1024,
            |remaining| {
                checks += 1;
                remaining > len / 2
            },
        );
        assert!(outcome.aborted_pressure, "{outcome:?}");
        assert!(!outcome.canceled_for_load);
        assert_eq!(outcome.files_touched, 1);
        assert!(checks >= 2);
        assert!(outcome.bytes_warmed < len);

        // Mid-file cancellation must also report `canceled_for_load` and `files_touched == 1`.
        let cancel_flag = Arc::new(AtomicBool::new(false));
        let cancel_trigger = Arc::clone(&cancel_flag);
        let canceled = warm_files_with_pressure_check(
            vec![(dir.path().join("big.gguf"), len)],
            len,
            cancel_flag,
            8 * 1024,
            8 * 1024,
            move |_| {
                cancel_trigger.store(true, Ordering::Release);
                true
            },
        );
        assert!(canceled.canceled_for_load, "{canceled:?}");
        assert!(!canceled.aborted_pressure);
        assert_eq!(canceled.files_touched, 1);
        assert!(canceled.bytes_warmed > 0 && canceled.bytes_warmed < len);

        // Partially warm checkpoint (`uncached_target_bytes = 32 KiB < 64 KiB file_len`)
        // checks against remaining uncached bytes rather than full checkpoint size.
        let uncached_half = len / 2;
        let partial = warm_files_with_pressure_check(
            vec![(dir.path().join("big.gguf"), len)],
            uncached_half,
            Arc::new(AtomicBool::new(false)),
            8 * 1024,
            16 * 1024,
            |remaining| remaining <= uncached_half,
        );
        assert!(!partial.aborted_pressure, "{partial:?}");
        assert_eq!(partial.files_touched, 1);
        assert_eq!(partial.bytes_warmed, len);
    }

    #[test]
    fn provenance_bare_fails_closed_for_victim_reclaim_and_staging_admission() {
        let meminfo = "MemTotal:       67108864 kB\nMemAvailable:   50331648 kB\n";
        let refusal = crate::EngError::MemoryPlan("simulated cgroup v1 probe failure".into());
        let bare = HostFacts::bare("test residency", "residency", &refusal, meminfo)
            .expect("construct bare host facts");
        assert!(matches!(bare.provenance(), Provenance::Bare(_)));
        assert_eq!(
            decide_victim_page_cache_with_facts(&bare, 16 * GIB, 16 * GIB),
            PageCacheDisposition::Reclaim("unverified_cgroup_provenance")
        );
        assert_eq!(
            admit_predictive_staging_with_facts(&bare, 16 * GIB),
            Err("unverified_cgroup_provenance")
        );
    }

    #[test]
    fn probe_model_page_cache_marks_advisory_only_and_handles_missing_dir() {
        let dir = tempfile::tempdir().expect("tempdir");
        assert_eq!(probe_model_page_cache(dir.path()), None);
        let weight = dir.path().join("weights.safetensors");
        std::fs::write(&weight, vec![0x22u8; 16384]).expect("write");
        let probe = probe_model_page_cache(dir.path()).expect("probe");
        assert!(probe.advisory_only);
        assert_eq!(probe.file_count, 1);
        assert_eq!(probe.total_bytes, 16384);
        if let Some(res) = probe.resident_bytes {
            assert!(res <= 16384);
        }
    }

    #[test]
    fn apply_victim_page_cache_policy_accounts_for_already_resident_target_bytes() {
        let dir = tempfile::tempdir().expect("tempdir");
        let victim = dir.path().join("victim");
        let target = dir.path().join("target");
        std::fs::create_dir_all(&victim).expect("victim dir");
        std::fs::create_dir_all(&target).expect("target dir");
        std::fs::write(victim.join("v.gguf"), vec![0x33u8; 4096]).expect("write victim");
        std::fs::write(target.join("t.gguf"), vec![0x44u8; 8192]).expect("write target");

        let receipt = apply_victim_page_cache_policy(&victim, &target, Some(8192));
        assert!(receipt.advisory_only);
        assert_eq!(receipt.victim_weight_bytes, 4096);
        assert_eq!(receipt.target_weight_bytes, 8192);
        assert!(
            receipt.action == "retained"
                || receipt.reason == "unverified_cgroup_provenance"
                || (!cfg!(target_os = "linux") && receipt.reason == "host_facts_unavailable"),
            "{receipt:?}"
        );
        if receipt.action == "retained" {
            assert_eq!(receipt.files_advised, 0);
        }
    }

    #[test]
    fn split_physical_vs_page_cache_separates_hits_amplification_direct_and_unknown() {
        let warm_hit =
            split_physical_vs_page_cache(Some(1_000_000), Some(1_000_000), 139_264, false);
        assert_eq!(warm_hit.physical_storage_read_bytes, Some(0));
        assert_eq!(warm_hit.os_page_cache_read_bytes, Some(139_264));

        let partial = split_physical_vs_page_cache(Some(1_000), Some(66_536), 139_264, false);
        assert_eq!(partial.physical_storage_read_bytes, Some(65_536));
        assert_eq!(partial.os_page_cache_read_bytes, Some(73_728));

        let read_ahead = split_physical_vs_page_cache(Some(1_000), Some(263_144), 139_264, false);
        assert_eq!(read_ahead.physical_storage_read_bytes, Some(262_144));
        assert_eq!(read_ahead.os_page_cache_read_bytes, Some(0));

        let direct = split_physical_vs_page_cache(Some(1_000), Some(140_264), 139_264, true);
        assert_eq!(direct.physical_storage_read_bytes, Some(139_264));
        assert_eq!(direct.os_page_cache_read_bytes, Some(0));

        let direct_fallback = split_physical_vs_page_cache(None, None, 139_264, true);
        assert_eq!(direct_fallback.physical_storage_read_bytes, None);
        assert_eq!(direct_fallback.os_page_cache_read_bytes, Some(0));

        let unavailable = split_physical_vs_page_cache(None, None, 139_264, false);
        assert_eq!(unavailable.physical_storage_read_bytes, None);
        assert_eq!(unavailable.os_page_cache_read_bytes, None);
    }
}
