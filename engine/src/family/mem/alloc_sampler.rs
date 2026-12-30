//! A default-off device-allocation stage sampler (`FIFI_ALLOC_SAMPLER=<path>`).
//!
//! With the variable unset, every entry point here returns before it allocates, queries the device,
//! or starts a thread. Thus a normal start does not change. With the variable set to a file path,
//! each [`sample`] appends one JSON line. [`phase`] marks a phase change and emits the peak of the
//! phase that just ended. The first sample starts a poller lazily, and that poller tracks the
//! maximum used and live bytes every 20 ms.
//!
//! A request runs the phases `prefill`, then `decode`, then `idle` again after its [`RequestScope`]
//! drops. That return happens on a finished answer, an error, or a cancellation alike. The
//! schedulers enter `prefill` and `decode` at their prefill and decode calls for every family
//! and route. A family's loader enters `load`. The serial worker holds one scope per job, and each
//! slot of the batch worker holds its own scope. Thus the phase ends at the end of the engine's
//! last open request. The record of an ended phase therefore carries the high-water marks of the
//! requests that ran in that phase. Those marks measure device-wide used bytes and the allocator's
//! live bytes. With concurrent requests, the phase follows the last step taken, so interleaved
//! slots write a record at each flip. Per-request peaks need a phase per slot. A route whose only
//! binding ends with its load, such as the shared card route, has no bound context during serving.
//! Its serving records therefore carry only the readings at the flip. `peak_used_bytes`,
//! `peak_stage`, and `peak_live_bytes` are 0 or empty there, and `free_ctx` and `idle` are null.
//! The peaks of those phases stay with the device-wide card series.
//!
//! A loader binds its context with [`bind_context`], which returns a [`Binding`]. Dropping
//! that binding unbinds the context, so a load that fails after the bind leaves no address for the
//! poller to read. A loader that hands the context to a longer-lived owner forgets the binding.
//! That owner's `Drop` calls [`unbind_context`] before the context drops.
//!
//! The used/free pair comes from the RAW `cudaMemGetInfo` (`inference_cuda_memory_info`, the symbol
//! behind `kernels::cuda::native::memory_info`). It never comes from `CudaContext::memory_info`,
//! which adds allocation-cache idle bytes back into `free` and would hide them. The bound context's
//! `memory_info` supplies the pair that includes those bytes, `free_ctx` and `idle`. Only the
//! engine thread queries the bound context. `peak_used_bytes` is the largest `used_raw` the poller
//! saw in the phase. The sampler ignores every query error because the raw call legitimately fails
//! inside a CUDA graph capture window.

#![allow(unsafe_code)]

use std::collections::HashSet;
use std::ffi::c_int;
use std::fs::{File, OpenOptions};
use std::io::Write;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicPtr, Ordering};
use std::sync::{Mutex, MutexGuard, OnceLock, RwLock};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use crate::kernels::cuda::CudaContext;

/// The gate: a file path that receives one JSON line per sample.
const ENV: &str = "FIFI_ALLOC_SAMPLER";
/// The poller's period.
const POLL: Duration = Duration::from_millis(20);
/// Linux `USER_HZ`. Every glibc build of this engine reports this value.
const CLOCK_TICKS_PER_SEC: u64 = 100;

unsafe extern "C" {
    /// The raw `cudaMemGetInfo` adapter. It returns `0` on success. This module declares the
    /// adapter because `kernels::cuda::native::memory_info` is private to the CUDA module. Also,
    /// `kernels::cuda::memory_info_first_device` latches the backend terminal on a failure, which a
    /// diagnostic sampler must never do.
    fn inference_cuda_memory_info(out_free: *mut usize, out_total: *mut usize) -> c_int;
}

/// The context whose cache-adjusted `memory_info` supplies `free_ctx` and `idle`.
static CONTEXT: AtomicPtr<CudaContext> = AtomicPtr::new(std::ptr::null_mut());
/// Every query of [`CONTEXT`] holds this lock for reading. A bind or an unbind holds this lock
/// for writing. An unbind is its owner's last act before the context drops. Thus the unbind returns
/// only after no query is in flight. A query that starts after the unbind finds the slot empty. A
/// reader admitted while the writer waits still addresses a live context. The writer cannot run
/// before that reader leaves, whichever side the lock prefers. The poller takes no part in this
/// lock. It reads the slot for a null check only, so its query never waits for the engine's
/// dispatch lock.
static CONTEXT_GUARD: RwLock<()> = RwLock::new(());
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
    /// The largest used bytes seen in the current phase, and the stage at that moment.
    peak_used: u64,
    peak_stage: String,
    /// The largest live allocator bytes seen in the current phase.
    peak_live: u64,
    /// Stage and phase names already emitted, for the once-only entry points.
    seen: HashSet<String>,
    /// Requests whose sampler lifetime is open. At a count of zero, the phase returns to `idle`.
    open_requests: usize,
}

static SAMPLER: OnceLock<Option<Mutex<Sampler>>> = OnceLock::new();

/// Whether the gate is open. Resolved once. The unset path allocates nothing.
fn enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var_os(ENV).is_some())
}

/// The sampler, or `None` with a closed gate or a file that fails to open.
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
                peak_live: 0,
                seen: HashSet::new(),
                open_requests: 0,
            }))
        })
        .as_ref()
}

/// The sampler's lock. A sample after a panic on another thread still has to be written.
fn lock(sampler: &Mutex<Sampler>) -> MutexGuard<'_, Sampler> {
    match sampler.lock() {
        Ok(guard) => guard,
        Err(poisoned) => poisoned.into_inner(),
    }
}

/// Milliseconds from process start to now, from `/proc/uptime` and field 22 of `/proc/self/stat`.
/// With either file unreadable, returns `None`.
fn process_start_offset_ms() -> Option<u64> {
    let uptime = std::fs::read_to_string("/proc/uptime").ok()?;
    let uptime_ms = (uptime.split_whitespace().next()?.parse::<f64>().ok()? * 1e3) as u64;
    let stat = std::fs::read_to_string("/proc/self/stat").ok()?;
    // The command name may contain spaces and parentheses; fields resume after the last `)`.
    let rest = &stat[stat.rfind(')')? + 1..];
    let start_ticks: u64 = rest.split_whitespace().nth(19)?.parse().ok()?;
    Some(uptime_ms.saturating_sub(start_ticks.saturating_mul(1000 / CLOCK_TICKS_PER_SEC)))
}

/// Milliseconds of the Unix epoch now, so a record can be placed beside the card series that
/// the measurement harness reads with `nvidia-smi`.
fn wall_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |since| since.as_millis() as u64)
}

/// The raw `(free, total)` pair, or `None` on any query error.
fn raw_memory_info() -> Option<(usize, usize)> {
    let mut free = 0usize;
    let mut total = 0usize;
    // SAFETY: both pointers address live, writable `usize` values for the call, and the
    // adapter writes only them.
    let status = unsafe { inference_cuda_memory_info(&mut free, &mut total) };
    (status == 0).then_some((free, total))
}

/// The context-level `(free, total)` of the bound context, or `None` without a bound context or on
/// a call failure. The call refuses on a thread with an open graph capture window. Only the engine
/// thread calls this function. The poller does not query the context.
fn context_memory_info() -> Option<(usize, usize)> {
    slot_memory_info(&CONTEXT_GUARD, &CONTEXT)
}

/// [`context_memory_info`] over an explicit guard and slot, so the protocol is testable
/// without a context.
fn slot_memory_info(guard: &RwLock<()>, slot: &AtomicPtr<CudaContext>) -> Option<(usize, usize)> {
    let _read = match guard.read() {
        Ok(read) => read,
        Err(poisoned) => poisoned.into_inner(),
    };
    let ptr = slot.load(Ordering::Acquire);
    if ptr.is_null() {
        return None;
    }
    // SAFETY: the context is thread-confined and this runs on its own thread, the engine's. The
    // address is stable for its owner's life (an Rc allocation or a box), and it is cleared under
    // the write guard before the context drops: by the binding's drop on a failed load, by the
    // owner's `Drop` otherwise. The read guard held here keeps that clear from completing while
    // the query runs.
    let info = unsafe { (*ptr).memory_info() }.ok()?;
    Some((info.free, info.total))
}

/// A loader's binding of its context, whose `memory_info` supplies `free_ctx` and `idle`. Dropping
/// the binding unbinds the context, so a load that fails after the bind leaves no address for the
/// poller. A loader that hands the context to a longer-lived owner forgets the binding.
/// That owner's `Drop` calls [`unbind_context`] before the context drops. The borrow keeps the
/// owner from moving while the binding lives.
///
/// shortcut: one bound context, the latest bound. Sampling two engines in one process needs a
/// per-engine table.
#[must_use = "its drop unbinds; forget it only once an owner that unbinds holds the context"]
pub(crate) struct Binding<'a> {
    context: &'a CudaContext,
    guard: &'static RwLock<()>,
    slot: &'static AtomicPtr<CudaContext>,
}

impl<'a> Binding<'a> {
    fn new(
        context: &'a CudaContext,
        guard: &'static RwLock<()>,
        slot: &'static AtomicPtr<CudaContext>,
    ) -> Self {
        Self {
            context,
            guard,
            slot,
        }
    }

    fn bind(self) -> Self {
        bind_slot(
            self.guard,
            self.slot,
            std::ptr::from_ref(self.context).cast_mut(),
        );
        self
    }
}

impl Drop for Binding<'_> {
    fn drop(&mut self) {
        clear_binding(
            self.guard,
            self.slot,
            std::ptr::from_ref(self.context).cast_mut(),
        );
    }
}

/// Binds `ctx`. See [`Binding`].
pub(crate) fn bind_context(ctx: &CudaContext) -> Binding<'_> {
    let binding = Binding::new(ctx, &CONTEXT_GUARD, &CONTEXT);
    if !enabled() {
        return binding;
    }
    binding.bind()
}

/// Clears the binding that belongs to `ctx`. An owner calls this function from its `Drop`,
/// before `ctx` drops. This function leaves alone a binding that another engine's
/// context replaced.
pub(crate) fn unbind_context(ctx: &CudaContext) {
    if !enabled() {
        return;
    }
    clear_binding(&CONTEXT_GUARD, &CONTEXT, std::ptr::from_ref(ctx).cast_mut());
}

fn bind_slot(guard: &RwLock<()>, slot: &AtomicPtr<CudaContext>, ptr: *mut CudaContext) {
    let _write = match guard.write() {
        Ok(write) => write,
        Err(poisoned) => poisoned.into_inner(),
    };
    slot.store(ptr, Ordering::Release);
}

/// Clears `slot` holding `ptr` after every query in flight finishes.
fn clear_binding(guard: &RwLock<()>, slot: &AtomicPtr<CudaContext>, ptr: *mut CudaContext) {
    let _write = match guard.write() {
        Ok(write) => write,
        Err(poisoned) => poisoned.into_inner(),
    };
    clear_if_bound(slot, ptr);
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
    let mut guard = lock(sampler);
    guard.stage.clear();
    guard.stage.push_str(stage);
    write_record(&mut guard, extras);
}

/// Records one sample at `stage` the first time this stage is seen, and never again.
pub(crate) fn sample_once(stage: &str) {
    let Some(sampler) = sampler() else {
        return;
    };
    {
        let mut guard = lock(sampler);
        if !guard.seen.insert(stage.to_string()) {
            return;
        }
    }
    sample(stage);
}

/// Records a phase change and emits the high-water marks of the phase that just ended. Returns
/// whether the phase changed: entering the phase already current writes nothing.
pub(crate) fn phase(name: &str) -> bool {
    let Some(sampler) = sampler() else {
        return false;
    };
    start_poller();
    let mut guard = lock(sampler);
    set_phase(&mut guard, name)
}

/// Moves the sampler to phase `name`. A change writes the record of the phase that ends, with
/// its peaks, and clears them for the phase that starts.
fn set_phase(sampler: &mut Sampler, name: &str) -> bool {
    if sampler.phase == name {
        return false;
    }
    let started = std::mem::replace(&mut sampler.phase, name.to_string());
    sampler.stage.clear();
    sampler.stage.push_str("phase_peak");
    // The record belongs to the phase that just ended, so it carries that name.
    let ended = std::mem::replace(&mut sampler.phase, started);
    write_record(sampler, &[]);
    sampler.phase = ended;
    sampler.peak_used = 0;
    sampler.peak_stage = String::new();
    sampler.peak_live = 0;
    true
}

/// Ends one open request. At the end of the last open request, the phase returns to `idle`. Thus a
/// batch keeps its `decode` phase until every request finishes.
fn request_ended(sampler: &mut Sampler) {
    sampler.open_requests = sampler.open_requests.saturating_sub(1);
    if sampler.open_requests == 0 {
        set_phase(sampler, "idle");
    }
}

/// A request's open sampler lifetime. Dropping the value ends the lifetime, whichever way the
/// request ended: a finished answer, an error, a cancellation, or the engine's shutdown.
#[must_use = "the scope ends its request when dropped; keep it for the request's life"]
pub(crate) struct RequestScope;

impl Drop for RequestScope {
    fn drop(&mut self) {
        let Some(sampler) = sampler() else {
            return;
        };
        request_ended(&mut lock(sampler));
    }
}

/// Opens a request's sampler lifetime. See [`RequestScope`].
pub(crate) fn request_scope() -> RequestScope {
    if let Some(sampler) = sampler() {
        lock(sampler).open_requests += 1;
    }
    RequestScope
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
                // The null check is the only look at the engine's thread-confined context, and the
                // raw query takes no dispatch lock: the poller neither dereferences that context
                // nor waits for the engine it measures.
                if CONTEXT.load(Ordering::Acquire).is_null() {
                    continue;
                }
                let Some((free, total)) = raw_memory_info() else {
                    continue;
                };
                let used = total.saturating_sub(free) as u64;
                let live = crate::kernels::cuda::live_device_bytes() as u64;
                let mut guard = lock(sampler);
                if used > guard.peak_used {
                    guard.peak_used = used;
                    guard.peak_stage = guard.stage.clone();
                }
                guard.peak_live = guard.peak_live.max(live);
            }
        });
}

/// Appends one JSON line with the memory readings now and the peaks of the current phase so far.
fn write_record(sampler: &mut Sampler, extras: &[(&str, i64)]) {
    let live = crate::kernels::cuda::live_device_bytes() as u64;
    let raw = raw_memory_info();
    let ctx = context_memory_info();
    let mut record = serde_json::Map::new();
    let t_ms = sampler.origin_ms + sampler.start.elapsed().as_millis() as u64;
    record.insert("stage".into(), sampler.stage.clone().into());
    record.insert("phase".into(), sampler.phase.clone().into());
    record.insert("t_ms".into(), t_ms.into());
    record.insert("wall_ms".into(), wall_ms().into());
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
    record.insert("peak_used_bytes".into(), sampler.peak_used.into());
    record.insert("peak_stage".into(), sampler.peak_stage.clone().into());
    record.insert("peak_live_bytes".into(), sampler.peak_live.into());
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
    use std::sync::Arc;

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
            peak_live: 0,
            seen: HashSet::new(),
            open_requests: 0,
        }
    }

    fn records(path: &std::path::Path) -> Vec<serde_json::Value> {
        std::fs::read_to_string(path)
            .expect("record file")
            .lines()
            .map(|line| serde_json::from_str(line).expect("one JSON line"))
            .collect()
    }

    fn address(value: &u8) -> *mut CudaContext {
        std::ptr::from_ref(value).cast::<CudaContext>().cast_mut()
    }

    #[test]
    fn record_carries_the_documented_keys() {
        let dir = std::env::temp_dir().join(format!("fifi-alloc-sampler-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("temp dir");
        let path = dir.join("records.jsonl");
        let mut sampler = sampler_to(&path);
        sampler.peak_used = 99;
        sampler.peak_stage = "attn".to_string();
        sampler.peak_live = 90;
        write_record(&mut sampler, &[("resident_bytes", 1234)]);
        let written = records(&path);
        let [value] = &written[..] else {
            panic!("one record, got {}", written.len());
        };
        for key in [
            "stage",
            "phase",
            "t_ms",
            "wall_ms",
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
            "peak_live_bytes",
        ] {
            assert!(value.get(key).is_some(), "missing {key}");
        }
        assert_eq!(value["stage"], "load_weights");
        assert_eq!(value["phase"], "weights");
        assert!(value["wall_ms"].as_u64().unwrap() > 1_700_000_000_000);
        assert_eq!(value["extras"]["resident_bytes"], 1234);
        assert_eq!(value["peak_used_bytes"], 99);
        assert_eq!(value["peak_stage"], "attn");
        assert_eq!(value["peak_live_bytes"], 90);
        // No context is bound in a host test, so the cache-adjusted pair is absent, not zero.
        assert!(value["free_ctx"].is_null());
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
        assert!(!phase("ignored"));
        sample_once("ignored");
        drop(request_scope());
    }

    #[test]
    fn unbind_clears_only_the_owners_binding() {
        let owner = 1u8;
        let other = 2u8;
        let slot = AtomicPtr::new(address(&owner));
        assert!(!clear_if_bound(&slot, address(&other)));
        assert_eq!(slot.load(Ordering::Acquire), address(&owner));
        assert!(clear_if_bound(&slot, address(&owner)));
        assert!(slot.load(Ordering::Acquire).is_null());
    }

    #[test]
    fn a_binding_unbinds_when_its_loader_drops_it() {
        let owner = Box::new(5u8);
        // SAFETY: the sampler only compares this address; nothing reads through it, and the
        // pointee is a `u8` standing at the context's address.
        let context = unsafe { &*address(&owner).cast_const() };
        let pair: &'static (RwLock<()>, AtomicPtr<CudaContext>) = Box::leak(Box::default());
        let binding = Binding::new(context, &pair.0, &pair.1).bind();
        assert_eq!(pair.1.load(Ordering::Acquire), address(&owner));
        drop(binding);
        assert!(pair.1.load(Ordering::Acquire).is_null());
    }

    #[test]
    fn a_later_binding_survives_the_earlier_owners_unbind() {
        let (guard, slot) = (RwLock::new(()), AtomicPtr::new(std::ptr::null_mut()));
        let first = Box::new(1u8);
        bind_slot(&guard, &slot, address(&first));
        // A boxed owner that moves keeps the address that was bound.
        let moved = [first];
        assert_eq!(slot.load(Ordering::Acquire), address(&moved[0]));
        let second = Box::new(2u8);
        bind_slot(&guard, &slot, address(&second));
        assert_eq!(slot.load(Ordering::Acquire), address(&second));
        clear_binding(&guard, &slot, address(&moved[0]));
        assert_eq!(slot.load(Ordering::Acquire), address(&second));
        clear_binding(&guard, &slot, address(&second));
        assert!(slot.load(Ordering::Acquire).is_null());
        assert!(slot_memory_info(&guard, &slot).is_none());
    }

    #[test]
    fn an_unbind_waits_for_the_query_in_flight() {
        let (guard, slot) = (
            Arc::new(RwLock::new(())),
            Arc::new(AtomicPtr::new(std::ptr::null_mut())),
        );
        let owner = Box::new(3u8);
        bind_slot(&guard, &slot, address(&owner));
        // The read guard stands for a poller query that is in flight.
        let read = guard.read().expect("read guard");
        let cleared = Arc::new(AtomicBool::new(false));
        let (their_guard, their_slot, their_flag) =
            (Arc::clone(&guard), Arc::clone(&slot), Arc::clone(&cleared));
        let unbinder = std::thread::spawn(move || {
            clear_binding(&their_guard, &their_slot, address(&owner));
            their_flag.store(true, Ordering::Release);
        });
        std::thread::sleep(Duration::from_millis(80));
        assert!(
            !cleared.load(Ordering::Acquire),
            "the unbind returned while a query was in flight"
        );
        drop(read);
        unbinder.join().expect("unbinder");
        assert!(cleared.load(Ordering::Acquire));
        assert!(slot.load(Ordering::Acquire).is_null());
    }

    #[test]
    fn the_phase_returns_to_idle_when_the_last_open_request_ends() {
        let dir =
            std::env::temp_dir().join(format!("fifi-alloc-sampler-idle-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("temp dir");
        let path = dir.join("records.jsonl");
        let mut sampler = sampler_to(&path);
        assert!(set_phase(&mut sampler, "decode"));
        // Two requests overlap; the first ends while the second is still in decode.
        sampler.open_requests = 2;
        request_ended(&mut sampler);
        assert_eq!(sampler.phase, "decode");
        // Entering `decode` ended the initial phase, which wrote its own record.
        let before = records(&path).len();
        request_ended(&mut sampler);
        assert_eq!(sampler.phase, "idle");
        let written = records(&path);
        assert_eq!(written.len(), before + 1);
        assert_eq!(written.last().unwrap()["phase"], "decode");
        // An exit that arrives with no request open, such as a shutdown after the last answer,
        // writes nothing more.
        request_ended(&mut sampler);
        assert_eq!(records(&path).len(), before + 1);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_phase_that_ends_carries_its_peaks_and_the_next_starts_empty() {
        let dir =
            std::env::temp_dir().join(format!("fifi-alloc-sampler-phase-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("temp dir");
        let path = dir.join("records.jsonl");
        let mut sampler = sampler_to(&path);
        assert!(set_phase(&mut sampler, "prefill"));
        sampler.peak_used = 100;
        sampler.peak_stage = "chunk".to_string();
        sampler.peak_live = 90;
        // Entering the phase already current writes nothing.
        assert!(!set_phase(&mut sampler, "prefill"));
        assert!(set_phase(&mut sampler, "decode"));
        let written = records(&path);
        // The load phase ends at the first prefill, so its record comes before the prefill's.
        let [_, prefill] = &written[..] else {
            panic!("two records, got {}", written.len());
        };
        assert_eq!(prefill["stage"], "phase_peak");
        assert_eq!(prefill["phase"], "prefill");
        assert_eq!(prefill["peak_used_bytes"], 100);
        assert_eq!(prefill["peak_stage"], "chunk");
        assert_eq!(prefill["peak_live_bytes"], 90);
        assert_eq!((sampler.peak_used, sampler.peak_live), (0, 0));
        assert!(sampler.peak_stage.is_empty());
        // A request cancelled in its decode: the decode's record is written all the same.
        sampler.peak_used = 130;
        assert!(set_phase(&mut sampler, "idle"));
        let written = records(&path);
        let [_, _, decode] = &written[..] else {
            panic!("three records, got {}", written.len());
        };
        assert_eq!(decode["phase"], "decode");
        assert_eq!(decode["peak_used_bytes"], 130);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
