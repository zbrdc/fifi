//! A default-off device-allocation stage sampler (`FIFI_ALLOC_SAMPLER=<path>`).
//!
//! With the variable unset every entry point here returns before it allocates, queries the
//! device or starts a thread, so a normal start is unchanged. With it set to a file path, each
//! [`sample`] appends one JSON line, [`phase`] marks a phase change and emits the peak of the
//! phase that just ended, and a poller started lazily by the first sample tracks the maximum
//! used bytes every 20 ms.
//!
//! The used/free pair comes from the RAW `cudaMemGetInfo` (`inference_cuda_memory_info`, the
//! symbol behind `kernels::cuda::native::memory_info`), never from `CudaContext::memory_info`,
//! which adds allocation-cache idle bytes back into `free` and would hide them. Every query
//! error is ignored: the raw call legitimately fails inside a CUDA graph capture window.

#![allow(unsafe_code)]

use std::collections::HashSet;
use std::ffi::c_int;
use std::fs::{File, OpenOptions};
use std::io::Write;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicPtr, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

use crate::kernels::cuda::CudaContext;

/// The gate: a file path that receives one JSON line per sample.
const ENV: &str = "FIFI_ALLOC_SAMPLER";
/// The poller's period.
const POLL: Duration = Duration::from_millis(20);
/// Linux `USER_HZ`; the value every glibc build of this engine reports.
const CLOCK_TICKS_PER_SEC: u64 = 100;

unsafe extern "C" {
    /// The raw `cudaMemGetInfo` adapter; `0` on success. Declared here because
    /// `kernels::cuda::native::memory_info` is private to the CUDA module and
    /// `kernels::cuda::memory_info_first_device` latches the backend terminal on a failure,
    /// which a diagnostic sampler must never do.
    fn inference_cuda_memory_info(out_free: *mut usize, out_total: *mut usize) -> c_int;
}

/// The context whose cache-adjusted `memory_info` supplies `free_ctx` and `idle`.
static CONTEXT: AtomicPtr<CudaContext> = AtomicPtr::new(std::ptr::null_mut());
/// Whether the poller thread has been started.
static POLLER_STARTED: AtomicBool = AtomicBool::new(false);

/// The mutable sampler state, guarded by one lock so a sample and the poller agree on the
/// stage and phase that a peak belongs to.
struct Sampler {
    file: File,
    start: Instant,
    /// Milliseconds from process start to the sampler's first sample.
    origin_ms: u64,
    stage: String,
    phase: String,
    peak_used: u64,
    peak_stage: String,
    /// Stage and phase names already emitted, for the once-only entry points.
    seen: HashSet<String>,
}

static SAMPLER: OnceLock<Option<Mutex<Sampler>>> = OnceLock::new();

/// Whether the gate is open. Resolved once; the unset path allocates nothing.
fn enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var_os(ENV).is_some())
}

/// The sampler, or `None` when the gate is closed or the file cannot be opened.
fn sampler() -> Option<&'static Mutex<Sampler>> {
    SAMPLER
        .get_or_init(|| {
            if !enabled() {
                return None;
            }
            let path = PathBuf::from(std::env::var_os(ENV)?);
            let file = OpenOptions::new()
                .create(true)
                .append(true)
                .open(path)
                .ok()?;
            Some(Mutex::new(Sampler {
                file,
                start: Instant::now(),
                origin_ms: process_start_offset_ms().unwrap_or(0),
                stage: String::new(),
                phase: String::new(),
                peak_used: 0,
                peak_stage: String::new(),
                seen: HashSet::new(),
            }))
        })
        .as_ref()
}

/// Milliseconds from process start to now, from `/proc/uptime` and field 22 of
/// `/proc/self/stat`. `None` when either file is unreadable.
fn process_start_offset_ms() -> Option<u64> {
    let uptime = std::fs::read_to_string("/proc/uptime").ok()?;
    let uptime_ms = (uptime.split_whitespace().next()?.parse::<f64>().ok()? * 1e3) as u64;
    let stat = std::fs::read_to_string("/proc/self/stat").ok()?;
    // The command name may contain spaces and parentheses; fields resume after the last `)`.
    let rest = &stat[stat.rfind(')')? + 1..];
    let start_ticks: u64 = rest.split_whitespace().nth(19)?.parse().ok()?;
    Some(uptime_ms.saturating_sub(start_ticks.saturating_mul(1000 / CLOCK_TICKS_PER_SEC)))
}

/// The raw `(free, total)` pair, or `None` on any query error.
fn raw_memory_info() -> Option<(usize, usize)> {
    let mut free = 0usize;
    let mut total = 0usize;
    // SAFETY: both pointers address live, writable `usize` values for the call, and the
    // adapter writes at most one value through each.
    let status = unsafe { inference_cuda_memory_info(&mut free, &mut total) };
    (status == 0).then_some((free, total))
}

/// The context-level `(free, total)`, or `None` when no context is bound or the call fails
/// (it refuses inside a graph capture window).
fn context_memory_info() -> Option<(usize, usize)> {
    let ptr = CONTEXT.load(Ordering::Acquire);
    if ptr.is_null() {
        return None;
    }
    // SAFETY: `bind_context` receives a context at a stable address, boxed by its owner, and
    // the owner clears the binding in its `Drop`, before the context is dropped.
    let info = unsafe { (*ptr).memory_info() }.ok()?;
    Some((info.free, info.total))
}

/// Binds the context whose `memory_info` supplies `free_ctx` and `idle`. `ctx` must sit at a
/// stable address until its owner calls [`unbind_context`] from its `Drop`; a local that is
/// returned by value leaves a dangling address here.
///
/// shortcut: one bound context, the latest bound; a per-engine table when two engines are
/// sampled in one process.
pub(crate) fn bind_context(ctx: &CudaContext) {
    if !enabled() {
        return;
    }
    CONTEXT.store(std::ptr::from_ref(ctx).cast_mut(), Ordering::Release);
}

/// Clears the binding when it is `ctx`'s; an owner calls it before `ctx` is dropped. A binding
/// that another engine's context replaced is left alone.
pub(crate) fn unbind_context(ctx: &CudaContext) {
    clear_if_bound(&CONTEXT, std::ptr::from_ref(ctx).cast_mut());
}

fn clear_if_bound(slot: &AtomicPtr<CudaContext>, ptr: *mut CudaContext) -> bool {
    slot.compare_exchange(
        ptr,
        std::ptr::null_mut(),
        Ordering::AcqRel,
        Ordering::Acquire,
    )
    .is_ok()
}

/// Records one sample at `stage`.
pub(crate) fn sample(stage: &str) {
    sample_with(stage, &[]);
}

/// Records one sample at `stage` with named declared byte counts.
pub(crate) fn sample_with(stage: &str, extras: &[(&str, i64)]) {
    let Some(sampler) = sampler() else {
        return;
    };
    start_poller();
    let mut guard = match sampler.lock() {
        Ok(guard) => guard,
        Err(poisoned) => poisoned.into_inner(),
    };
    guard.stage.clear();
    guard.stage.push_str(stage);
    write_record(&mut guard, extras, None);
}

/// Records one sample at `stage` the first time this stage is seen, and never again.
pub(crate) fn sample_once(stage: &str) {
    let Some(sampler) = sampler() else {
        return;
    };
    {
        let mut guard = match sampler.lock() {
            Ok(guard) => guard,
            Err(poisoned) => poisoned.into_inner(),
        };
        if !guard.seen.insert(stage.to_string()) {
            return;
        }
    }
    sample(stage);
}

/// Records a phase change the first time this phase is entered, and never again.
pub(crate) fn phase_once(name: &str) {
    let Some(sampler) = sampler() else {
        return;
    };
    {
        let mut guard = match sampler.lock() {
            Ok(guard) => guard,
            Err(poisoned) => poisoned.into_inner(),
        };
        if !guard.seen.insert(format!("phase:{name}")) {
            return;
        }
    }
    phase(name);
}

/// Records a phase change and emits the peak used bytes seen so far in the previous phase.
pub(crate) fn phase(name: &str) {
    let Some(sampler) = sampler() else {
        return;
    };
    start_poller();
    let mut guard = match sampler.lock() {
        Ok(guard) => guard,
        Err(poisoned) => poisoned.into_inner(),
    };
    let previous = std::mem::replace(&mut guard.phase, name.to_string());
    let peak = guard.peak_used;
    let peak_stage = std::mem::take(&mut guard.peak_stage);
    guard.peak_used = 0;
    guard.stage.clear();
    guard.stage.push_str("phase_peak");
    // The record belongs to the phase that just ended, so it carries the previous name.
    guard.phase = previous;
    write_record(&mut guard, &[], Some((peak, peak_stage)));
    guard.phase = name.to_string();
}

/// Starts the 20 ms poller once, on the first sample.
fn start_poller() {
    if POLLER_STARTED.swap(true, Ordering::AcqRel) {
        return;
    }
    let _ = std::thread::Builder::new()
        .name("fifi-alloc-sampler".to_string())
        .spawn(|| {
            loop {
                std::thread::sleep(POLL);
                let Some(sampler) = sampler() else {
                    return;
                };
                // The bound context's query serializes with the engine's dispatches and refuses
                // inside a graph capture window; the raw query does neither.
                let Some((free, total)) = context_memory_info() else {
                    continue;
                };
                let used = total.saturating_sub(free) as u64;
                let mut guard = match sampler.lock() {
                    Ok(guard) => guard,
                    Err(poisoned) => poisoned.into_inner(),
                };
                if used > guard.peak_used {
                    guard.peak_used = used;
                    guard.peak_stage = guard.stage.clone();
                }
            }
        });
}

/// Appends one JSON line. `peak` is `Some` on a phase-change record.
fn write_record(sampler: &mut Sampler, extras: &[(&str, i64)], peak: Option<(u64, String)>) {
    let live = crate::kernels::cuda::live_device_bytes() as u64;
    let raw = raw_memory_info();
    let ctx = context_memory_info();
    let mut record = serde_json::Map::new();
    let t_ms = sampler.origin_ms + sampler.start.elapsed().as_millis() as u64;
    record.insert("stage".into(), sampler.stage.clone().into());
    record.insert("phase".into(), sampler.phase.clone().into());
    record.insert("t_ms".into(), t_ms.into());
    match raw {
        Some((free, total)) => {
            let used = total.saturating_sub(free) as u64;
            record.insert("total".into(), (total as u64).into());
            record.insert("free_raw".into(), (free as u64).into());
            record.insert("used_raw".into(), used.into());
            record.insert("live".into(), live.into());
            record.insert("outside_alloc".into(), (used as i64 - live as i64).into());
            match ctx {
                Some((free_ctx, _)) => {
                    record.insert("free_ctx".into(), (free_ctx as u64).into());
                    record.insert("idle".into(), (free_ctx as i64 - free as i64).into());
                }
                None => {
                    record.insert("free_ctx".into(), serde_json::Value::Null);
                    record.insert("idle".into(), serde_json::Value::Null);
                }
            }
        }
        None => {
            for key in ["total", "free_raw", "used_raw", "outside_alloc"] {
                record.insert(key.into(), serde_json::Value::Null);
            }
            record.insert("live".into(), live.into());
            record.insert("free_ctx".into(), serde_json::Value::Null);
            record.insert("idle".into(), serde_json::Value::Null);
        }
    }
    // No production accessor exposes the live graph count (`live_owners` is `#[cfg(test)]`).
    record.insert("graphs".into(), serde_json::Value::Null);
    if let Some((peak_used, peak_stage)) = peak {
        record.insert("peak_used_bytes".into(), peak_used.into());
        record.insert("peak_stage".into(), peak_stage.into());
    }
    let mut map = serde_json::Map::new();
    for (name, bytes) in extras {
        map.insert((*name).to_string(), (*bytes).into());
    }
    record.insert("extras".into(), serde_json::Value::Object(map));
    if let Ok(line) = serde_json::to_string(&serde_json::Value::Object(record)) {
        let _ = writeln!(sampler.file, "{line}");
        let _ = sampler.file.flush();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sampler_to(path: &std::path::Path) -> Sampler {
        Sampler {
            file: OpenOptions::new()
                .create(true)
                .append(true)
                .open(path)
                .expect("temp record file"),
            start: Instant::now(),
            origin_ms: 0,
            stage: "load_weights".to_string(),
            phase: "weights".to_string(),
            peak_used: 0,
            peak_stage: String::new(),
            seen: HashSet::new(),
        }
    }

    #[test]
    fn record_carries_the_documented_keys() {
        let dir = std::env::temp_dir().join(format!("fifi-alloc-sampler-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("temp dir");
        let path = dir.join("records.jsonl");
        let mut sampler = sampler_to(&path);
        write_record(
            &mut sampler,
            &[("resident_bytes", 1234)],
            Some((99, "attn".to_string())),
        );
        let text = std::fs::read_to_string(&path).expect("record file");
        let value: serde_json::Value = serde_json::from_str(text.trim()).expect("one JSON line");
        for key in [
            "stage",
            "phase",
            "t_ms",
            "total",
            "free_raw",
            "used_raw",
            "live",
            "outside_alloc",
            "free_ctx",
            "idle",
            "graphs",
            "extras",
            "peak_used_bytes",
            "peak_stage",
        ] {
            assert!(value.get(key).is_some(), "missing {key}");
        }
        assert_eq!(value["stage"], "load_weights");
        assert_eq!(value["phase"], "weights");
        assert_eq!(value["extras"]["resident_bytes"], 1234);
        assert_eq!(value["peak_used_bytes"], 99);
        assert_eq!(value["peak_stage"], "attn");
        assert!(value["graphs"].is_null());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn process_start_offset_is_below_uptime() {
        let offset = process_start_offset_ms().expect("/proc must be readable");
        let uptime = std::fs::read_to_string("/proc/uptime").expect("/proc/uptime");
        let uptime_ms = (uptime
            .split_whitespace()
            .next()
            .unwrap()
            .parse::<f64>()
            .unwrap()
            * 1e3) as u64;
        assert!(
            offset <= uptime_ms,
            "offset {offset} above uptime {uptime_ms}"
        );
    }

    #[test]
    fn gate_is_closed_by_default() {
        assert!(!enabled());
        assert!(sampler().is_none());
        sample("ignored");
        sample_with("ignored", &[("bytes", 1)]);
        phase("ignored");
        sample_once("ignored");
        phase_once("ignored");
    }

    #[test]
    fn unbind_clears_only_the_owners_binding() {
        let owner = 1u8;
        let other = 2u8;
        let address = |value: &u8| std::ptr::from_ref(value).cast::<CudaContext>().cast_mut();
        let slot = AtomicPtr::new(address(&owner));
        assert!(!clear_if_bound(&slot, address(&other)));
        assert_eq!(slot.load(Ordering::Acquire), address(&owner));
        assert!(clear_if_bound(&slot, address(&owner)));
        assert!(slot.load(Ordering::Acquire).is_null());
    }
}
