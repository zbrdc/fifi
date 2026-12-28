//! Non-blocking streams and timing-free events of a CUDA context.
//!
//! A [`DeviceStream`] or [`DeviceEvent`] owns one native handle and shares the
//! lease of the context that made it, like a [`super::DeviceBuffer`]. Invariants:
//!
//! - Both are `!Send` and `!Sync` (`PhantomData<*const ()>`), so the creating
//!   thread is the only one that calls them.
//! - Every method reports a terminal backend first, then checks its arguments
//!   (an owner of another adapter is a `BadRequest`, except for the explicit
//!   cross-device event wait), then enters the dispatch guard and makes the
//!   one native call. The raw calls stay in `native::resident`; this module
//!   has none.
//! - Drop goes through [`release`]: after a terminal failure it makes
//!   no native call and leaves the owner counted; a failed destroy latches the
//!   backend. The native destroy of a stream synchronizes it first. Drop never
//!   panics.
//! - Inside a capture window ([`super::graph`]) only `record`, `wait`, and the section marks'
//!   `record_timing` with its `is_capturing` query of this module run: creating a stream or
//!   event and both synchronizes are refused with `BadRequest`, and a drop is deferred. An event
//!   records whether its last record was made inside a window (`captured`); a host wait on such
//!   an event is refused before any native call, because CUDA answers it with an unlisted CUDA
//!   error (status 1 on the 12.2 runtime; 907 is the documented one), which would latch the
//!   backend.
//! - Each stream counts the operations enqueued through the context. An event
//!   remembers the count at its last record, which lets [`super::pinned`]
//!   refuse to read memory before the event that follows its copy.
use std::{
    cell::Cell,
    marker::PhantomData,
    rc::Rc,
    sync::atomic::{AtomicUsize, Ordering},
};

#[cfg(test)]
use super::DESTROY_CALLS;
use super::graph::{self, ensure_closed, run_or_defer};
use super::{
    BLOCKING_CALLS, CudaContext, LIVE_EVENTS, LIVE_STREAMS, STREAM_IDS, device_error, enter_on,
    select_device,
};
use crate::EngError;
use crate::kernels::cuda::guard::{DispatchGuard, Lease};
use crate::kernels::cuda::native::DeviceFailure;
pub(crate) use crate::kernels::cuda::native::resident::l2_policy::L2AccessProperty;
use crate::kernels::cuda::native::resident::{
    self, RawEvent, RawStream,
    l2_policy::{self, L2PolicyCaps, L2WindowPlan},
};
use crate::kernels::cuda::{TERMINAL, ensure_usable};

/// One non-blocking CUDA stream owned by a [`CudaContext`].
pub(crate) struct DeviceStream {
    raw: Option<RawStream>,
    lease: Rc<Lease>,
    id: u64,
    /// Operations enqueued on this stream through the context so far.
    enqueued: Cell<u64>,
    /// Highest enqueue sequence proven complete by a successful [`Self::synchronize`].
    synced: Cell<u64>,
    _thread_confined: PhantomData<*const ()>,
}

/// One CUDA event with timing disabled, owned by a [`CudaContext`].
pub(crate) struct DeviceEvent {
    raw: Option<RawEvent>,
    lease: Rc<Lease>,
    /// Stream id and enqueue count at the last record, or `None` before one.
    mark: Cell<Option<(u64, u64)>>,
    /// Whether the last record was made inside a capture window, so the event has not run.
    captured: Cell<bool>,
    _thread_confined: PhantomData<*const ()>,
}

impl CudaContext {
    pub(crate) fn stream(&self) -> Result<DeviceStream, EngError> {
        self.ensure_usable()?;
        ensure_closed("a stream creation")?;
        let _dispatch = self.enter()?;
        // A second stream ends the one-stream guarantee the lazy cache return relies on.
        if let Some(cache) = &self.alloc_cache {
            cache.settle()?;
        }
        let raw = resident::stream_create().map_err(device_error)?;
        self.lease.note_stream();
        LIVE_STREAMS.fetch_add(1, Ordering::AcqRel);
        Ok(DeviceStream {
            raw: Some(raw),
            lease: Rc::clone(&self.lease),
            id: STREAM_IDS.fetch_add(1, Ordering::AcqRel) + 1,
            enqueued: Cell::new(0),
            synced: Cell::new(0),
            _thread_confined: PhantomData,
        })
    }

    pub(crate) fn event(&self) -> Result<DeviceEvent, EngError> {
        self.create_event(false)
    }

    /// Creates an event intended for host synchronization (`DeviceEvent::synchronize`).
    ///
    /// When `FIFI_CUDA_BLOCKING_SYNC=1` is active, attaches `cudaEventBlockingSync` so
    /// host waits yield instead of busy-waiting; when disabled, behaves identically to
    /// [`Self::event`]. GPU-side `DeviceStream::wait` and CUDA Graph edges are unchanged.
    pub(crate) fn host_sync_event(&self) -> Result<DeviceEvent, EngError> {
        self.create_event(crate::kernels::cuda::blocking_sync_enabled())
    }

    #[cfg(test)]
    pub(crate) fn blocking_event_for_test(&self) -> Result<DeviceEvent, EngError> {
        self.create_event(true)
    }

    fn create_event(&self, blocking: bool) -> Result<DeviceEvent, EngError> {
        self.ensure_usable()?;
        ensure_closed("an event creation")?;
        let _dispatch = self.enter()?;
        let raw = if blocking {
            resident::event_create_blocking()
        } else {
            resident::event_create()
        }
        .map_err(device_error)?;
        LIVE_EVENTS.fetch_add(1, Ordering::AcqRel);
        Ok(DeviceEvent {
            raw: Some(raw),
            lease: Rc::clone(&self.lease),
            mark: Cell::new(None),
            captured: Cell::new(false),
            _thread_confined: PhantomData,
        })
    }
}

impl DeviceStream {
    /// Records `event` behind the work queued on this stream so far. A later
    /// record of the same event replaces the earlier one.
    ///
    /// Returns `BadRequest` for an event of another adapter.
    pub(crate) fn record(&self, event: &DeviceEvent) -> Result<(), EngError> {
        ensure_usable(&TERMINAL)?;
        same_adapter(&self.lease, &event.lease, "event")?;
        let (stream_raw, event_raw) = (self.raw()?, event.raw()?);
        let _dispatch = enter_on(self.lease.device())?;
        resident::event_record(event_raw, stream_raw).map_err(device_error)?;
        event.mark.set(Some((self.id, self.enqueued.get())));
        event.captured.set(graph::window_open());
        self.note_enqueue();
        Ok(())
    }

    /// Makes the work queued on this stream later wait for the last record of
    /// `event` (fork and join).
    ///
    /// Returns `BadRequest` for an event of another adapter and for an event that
    /// was never recorded.
    pub(crate) fn wait(&self, event: &DeviceEvent) -> Result<(), EngError> {
        ensure_usable(&TERMINAL)?;
        same_adapter(&self.lease, &event.lease, "event")?;
        self.wait_recorded(event)
    }

    /// Makes this stream wait on a recorded event from another CUDA context.
    /// CUDA permits cross-device stream waits, but not cross-device event
    /// records. This path is explicitly unavailable during graph capture.
    pub(crate) fn wait_peer_event(&self, event: &DeviceEvent) -> Result<(), EngError> {
        ensure_usable(&TERMINAL)?;
        ensure_closed("a cross-device event wait")?;
        self.wait_recorded(event)
    }

    fn wait_recorded(&self, event: &DeviceEvent) -> Result<(), EngError> {
        // CUDA treats a wait on an event that was never recorded as a silent no-op,
        // so a fork and join built on it would lose its ordering without a sign.
        if event.mark().is_none() {
            return Err(EngError::BadRequest(
                "the CUDA event was never recorded, so a wait on it would order nothing".to_owned(),
            ));
        }
        // Outside a window a wait on a captured event would order behind work that never ran. Inside
        // one, CUDA decides: an event recorded outside the capture is status 905.
        if !graph::window_open() {
            event.ensure_host_waitable()?;
        }
        let (stream_raw, event_raw) = (self.raw()?, event.raw()?);
        let _dispatch = enter_on(self.lease.device())?;
        resident::stream_wait_event(stream_raw, event_raw).map_err(device_error)?;
        self.note_enqueue();
        Ok(())
    }

    /// Blocks until all work queued on this stream has finished. A fault in
    /// that work surfaces here and latches the backend.
    pub(crate) fn synchronize(&self) -> Result<(), EngError> {
        ensure_usable(&TERMINAL)?;
        ensure_closed("a stream synchronize")?;
        crate::kernels::sync_guard::check_host_sync("cuda.stream.synchronize")?;
        note_blocking();
        let raw = self.raw()?;
        let seq = self.enqueued.get();
        let _dispatch = enter_on(self.lease.device())?;
        resident::stream_synchronize(raw).map_err(device_error)?;
        self.synced.set(self.synced.get().max(seq));
        Ok(())
    }

    /// Whether the stream is capturing right now. Legal inside a window.
    pub(crate) fn is_capturing(&self) -> Result<bool, EngError> {
        ensure_usable(&TERMINAL)?;
        let raw = self.raw()?;
        let _dispatch = enter_on(self.lease.device())?;
        resident::graph::stream_is_capturing(raw).map_err(device_error)
    }

    /// Operations counted on this stream so far. Tests only: the sequence number
    /// that `note_enqueue` hands out is private to the pinned word and events.
    #[cfg(test)]
    pub(crate) fn enqueued(&self) -> u64 {
        self.enqueued.get()
    }

    /// The operations enqueued on this stream since it was created, the marks of a step phase
    /// clock among them.
    pub(crate) fn operations(&self) -> u64 {
        self.enqueued.get()
    }

    /// The host calls that blocked on the device since the process started.
    pub(crate) fn blocking_calls() -> u64 {
        BLOCKING_CALLS.load(Ordering::Relaxed)
    }

    /// The process-unique id of the stream, from 1.
    pub(crate) fn id(&self) -> u64 {
        self.id
    }

    pub(super) fn raw(&self) -> Result<&RawStream, EngError> {
        self.raw
            .as_ref()
            .ok_or_else(|| EngError::BadRequest("the CUDA stream was already destroyed".to_owned()))
    }

    pub(super) fn lease(&self) -> &Rc<Lease> {
        &self.lease
    }

    /// Reject exhaustion before DMA; an old saturated event must not cover a new copy.
    pub(super) fn next_enqueue(&self) -> Result<u64, EngError> {
        self.enqueued.get().checked_add(1).ok_or_else(|| {
            EngError::BadRequest("the CUDA stream enqueue sequence is exhausted".to_owned())
        })
    }

    /// Counts one operation enqueued on this stream and returns the new count,
    /// the sequence number of that operation.
    pub(super) fn note_enqueue(&self) -> u64 {
        let next = self.enqueued.get().saturating_add(1);
        self.enqueued.set(next);
        next
    }

    pub(super) fn synced(&self) -> u64 {
        self.synced.get()
    }

    /// Returns hardware L2 persistence caps (`l2_bytes`, `max_persist_bytes`, `max_window_bytes`).
    #[allow(
        dead_code,
        reason = "shared Ampere+ L2 residency API staged for opt-in callers"
    )]
    pub(crate) fn l2_policy_caps(&self) -> Result<L2PolicyCaps, EngError> {
        ensure_usable(&TERMINAL)?;
        ensure_closed("an L2 policy query")?;
        let _dispatch = enter_on(self.lease.device())?;
        l2_policy::l2_policy_query().map_err(|f| l2_policy::l2_policy_error("L2 policy query", f))
    }

    /// Sets the context-wide persisting-L2 carveout (clamped down to a 256-byte multiple
    /// `<= max_persist_bytes`) and returns the applied byte count.
    #[allow(
        dead_code,
        reason = "shared Ampere+ L2 residency API staged for opt-in callers"
    )]
    pub(crate) fn set_persisting_l2(&self, requested_bytes: usize) -> Result<usize, EngError> {
        ensure_usable(&TERMINAL)?;
        ensure_closed("a persisting-L2 limit change")?;
        if (1..256).contains(&requested_bytes) {
            return Err(EngError::BadRequest(
                "persisting-L2 limit change requires 0 or at least 256 bytes".to_owned(),
            ));
        }
        let _dispatch = enter_on(self.lease.device())?;
        l2_policy::l2_persist_set(requested_bytes)
            .map_err(|f| l2_policy::l2_policy_error("persisting-L2 limit change", f))
    }

    /// Resets persisting L2 lines and restores `cudaLimitPersistingL2CacheSize` to `0`.
    #[allow(
        dead_code,
        reason = "shared Ampere+ L2 residency API staged for opt-in callers"
    )]
    pub(crate) fn reset_persisting_l2(&self) -> Result<(), EngError> {
        ensure_usable(&TERMINAL)?;
        ensure_closed("a persisting-L2 reset")?;
        let _dispatch = enter_on(self.lease.device())?;
        l2_policy::l2_persist_reset()
            .map_err(|f| l2_policy::l2_policy_error("persisting-L2 reset", f))
    }

    /// Configures `cudaStreamAttributeAccessPolicyWindow` on this stream.
    #[allow(
        dead_code,
        reason = "shared Ampere+ L2 residency API staged for opt-in callers"
    )]
    pub(crate) fn set_l2_window(
        &self,
        ctx: &CudaContext,
        range: &super::DeviceRange<'_>,
        num_bytes: usize,
        hit_ratio: f32,
        hit_prop: L2AccessProperty,
        miss_prop: L2AccessProperty,
    ) -> Result<(), EngError> {
        ensure_usable(&TERMINAL)?;
        ensure_closed("an L2 access-policy window update")?;
        same_adapter(&self.lease, &ctx.lease, "context")?;
        let max_window_bytes = self.l2_policy_caps()?.max_window_bytes;
        self.set_l2_window_with_cap(
            ctx,
            range,
            num_bytes,
            max_window_bytes,
            hit_ratio,
            hit_prop,
            miss_prop,
        )
    }

    #[allow(
        dead_code,
        reason = "shared Ampere+ L2 residency API staged for opt-in callers"
    )]
    #[allow(clippy::too_many_arguments)]
    fn set_l2_window_with_cap(
        &self,
        ctx: &CudaContext,
        range: &super::DeviceRange<'_>,
        num_bytes: usize,
        max_window_bytes: usize,
        hit_ratio: f32,
        hit_prop: L2AccessProperty,
        miss_prop: L2AccessProperty,
    ) -> Result<(), EngError> {
        if !hit_ratio.is_finite() || !(0.0..=1.0).contains(&hit_ratio) {
            return Err(EngError::BadRequest(format!(
                "L2 access-policy hit_ratio {hit_ratio} is outside 0.0..=1.0"
            )));
        }
        if num_bytes > range.bytes() {
            return Err(EngError::BadRequest(format!(
                "L2 access-policy window {num_bytes} exceeds range length {}",
                range.bytes()
            )));
        }
        if max_window_bytes > 0 && num_bytes > max_window_bytes {
            return Err(EngError::BadRequest(format!(
                "L2 access-policy window {num_bytes} exceeds device max {max_window_bytes}"
            )));
        }
        let raw_stream = self.raw()?;
        let raw_range = ctx.raw_range(range)?;
        let _dispatch = enter_on(self.lease.device())?;
        l2_policy::stream_l2_window_set(
            raw_stream,
            &raw_range,
            num_bytes,
            max_window_bytes,
            hit_ratio,
            hit_prop,
            miss_prop,
        )
        .map_err(|f| l2_policy::l2_policy_error("L2 access-policy window update", f))
    }

    /// Clears `cudaStreamAttributeAccessPolicyWindow` on this stream (`num_bytes = 0`).
    #[allow(
        dead_code,
        reason = "shared Ampere+ L2 residency API staged for opt-in callers"
    )]
    pub(crate) fn clear_l2_window(&self) -> Result<(), EngError> {
        ensure_usable(&TERMINAL)?;
        ensure_closed("an L2 access-policy window clear")?;
        let raw_stream = self.raw()?;
        let _dispatch = enter_on(self.lease.device())?;
        l2_policy::stream_l2_window_clear(raw_stream)
            .map_err(|f| l2_policy::l2_policy_error("L2 access-policy window clear", f))
    }

    /// Updates this stream's L2 access-policy window for `kv` using `caps` without changing
    /// the context carveout. Returns `Ok(false)` off-mode, on unsupported devices, or during capture.
    pub(crate) fn set_kv_l2_window(
        &self,
        ctx: &CudaContext,
        kv: &super::DeviceRange<'_>,
        caps: L2PolicyCaps,
        miss_prop: L2AccessProperty,
    ) -> Result<bool, EngError> {
        if !l2_policy::persisting_l2_enabled() || graph::window_open() {
            return Ok(false);
        }
        ensure_usable(&TERMINAL)?;
        same_adapter(&self.lease, &ctx.lease, "context")?;
        if self.is_capturing()? {
            return Ok(false);
        }
        let Some(plan) = l2_policy::compute_kv_l2_window_plan(caps, kv.bytes()) else {
            return Ok(false);
        };
        self.set_l2_window_with_cap(
            ctx,
            kv,
            plan.window_bytes,
            caps.max_window_bytes,
            plan.hit_ratio,
            L2AccessProperty::Persisting,
            miss_prop,
        )?;
        Ok(true)
    }

    /// Clears this stream's L2 window outside capture windows. Returns `false` on skip or error.
    pub(crate) fn clear_l2_window_if_idle(&self) -> bool {
        if graph::window_open() || self.is_capturing().unwrap_or(true) {
            return false;
        }
        self.clear_l2_window().is_ok()
    }

    /// With `FIFI_CUDA_PERSISTING_L2=1` on a device that exposes Ampere+ L2 persistence,
    /// pins `kv` with clamped `carve_bytes` and `hit_ratio = min(1.0, carve / window)`.
    /// Uses `Persisting` for hits and `Streaming` for misses, and returns an RAII guard.
    /// The guard clears the stream window and resets the context limit on the last active guard.
    /// Returns `Ok(None)` while off or unsupported.
    ///
    /// Dropping [`L2WindowGuard`] inside a CUDA Graph capture defers cleanup via `run_or_defer`.
    #[allow(
        dead_code,
        reason = "shared Ampere+ L2 residency API staged for opt-in callers"
    )]
    pub(crate) fn pin_kv_l2_window<'a>(
        &'a self,
        ctx: &CudaContext,
        kv: &super::DeviceRange<'_>,
    ) -> Result<Option<L2WindowGuard<'a>>, EngError> {
        if !l2_policy::persisting_l2_enabled() {
            return Ok(None);
        }
        ensure_usable(&TERMINAL)?;
        ensure_closed("a persisting-L2 window pin")?;
        same_adapter(&self.lease, &ctx.lease, "context")?;
        let device = self.lease.device();
        let caps = self.l2_policy_caps()?;
        let Some(plan) = l2_policy::compute_kv_l2_window_plan(caps, kv.bytes()) else {
            return Ok(None);
        };
        persist_acquire_under_dispatch(device, plan.carve_bytes)?;
        if let Err(err) = self.set_l2_window_with_cap(
            ctx,
            kv,
            plan.window_bytes,
            caps.max_window_bytes,
            plan.hit_ratio,
            L2AccessProperty::Persisting,
            L2AccessProperty::Streaming,
        ) {
            let dispatch = enter_on(device);
            persist_release_locked(device, dispatch.is_ok());
            return Err(err);
        }
        Ok(Some(L2WindowGuard { stream: self, plan }))
    }
}

impl CudaContext {
    /// Acquires a context-wide persisting-L2 carveout for `buf_bytes` under
    /// `FIFI_CUDA_PERSISTING_L2`. Returns `Ok(None)` off-mode or on unsupported devices.
    /// Raising the carveout never shrinks an active guard on the same device.
    pub(crate) fn acquire_l2_persist_carveout(
        &self,
        buf_bytes: usize,
    ) -> Result<Option<L2PersistGuard>, EngError> {
        if !l2_policy::persisting_l2_enabled() {
            return Ok(None);
        }
        self.ensure_usable()?;
        ensure_closed("a persisting-L2 carveout acquire")?;
        let device = self.lease.device();
        let _dispatch = enter_on(device)?;
        let caps = l2_policy::l2_policy_query()
            .map_err(|f| l2_policy::l2_policy_error("L2 policy query", f))?;
        let Some(plan) = l2_policy::compute_kv_l2_window_plan(caps, buf_bytes) else {
            return Ok(None);
        };
        persist_acquire_locked(device, plan.carve_bytes)?;
        Ok(Some(L2PersistGuard {
            device,
            caps,
            plan,
            _thread_confined: PhantomData,
        }))
    }

    #[cfg(test)]
    pub(crate) fn l2_persist_guard_state(&self) -> Option<(usize, usize)> {
        let device = self.lease.device();
        persist_guards()
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(&device)
            .copied()
    }
}

type PersistGuardState = std::collections::BTreeMap<std::ffi::c_int, (usize, usize)>;

fn persist_guards() -> &'static std::sync::Mutex<PersistGuardState> {
    static GUARDS: std::sync::OnceLock<std::sync::Mutex<PersistGuardState>> =
        std::sync::OnceLock::new();
    GUARDS.get_or_init(|| std::sync::Mutex::new(PersistGuardState::new()))
}

fn persist_state_acquire_plan(
    map: &PersistGuardState,
    device: std::ffi::c_int,
    carve_bytes: usize,
) -> (bool, usize) {
    let (_, active_carve) = map.get(&device).copied().unwrap_or((0, 0));
    (carve_bytes > active_carve, active_carve)
}

fn persist_state_commit(map: &mut PersistGuardState, device: std::ffi::c_int, applied: usize) {
    let entry = map.entry(device).or_insert((0, 0));
    entry.0 += 1;
    entry.1 = entry.1.max(applied);
}

fn persist_state_release(map: &mut PersistGuardState, device: std::ffi::c_int) -> bool {
    let Some(entry) = map.get_mut(&device) else {
        return false;
    };
    entry.0 = entry.0.saturating_sub(1);
    if entry.0 == 0 {
        map.remove(&device);
        true
    } else {
        false
    }
}

fn persist_acquire_locked(device: std::ffi::c_int, carve_bytes: usize) -> Result<(), EngError> {
    let mut map = persist_guards().lock().unwrap_or_else(|e| e.into_inner());
    let (should_raise, _prev) = persist_state_acquire_plan(&map, device, carve_bytes);
    let applied = if should_raise {
        l2_policy::l2_persist_set(carve_bytes)
            .map_err(|f| l2_policy::l2_policy_error("persisting-L2 limit change", f))?
    } else {
        carve_bytes
    };
    persist_state_commit(&mut map, device, applied);
    Ok(())
}

#[allow(
    dead_code,
    reason = "shared Ampere+ L2 residency API staged for opt-in callers"
)]
fn persist_acquire_under_dispatch(
    device: std::ffi::c_int,
    carve_bytes: usize,
) -> Result<(), EngError> {
    let _dispatch = enter_on(device)?;
    persist_acquire_locked(device, carve_bytes)
}

fn persist_release_locked(device: std::ffi::c_int, can_cuda: bool) {
    let mut map = persist_guards().lock().unwrap_or_else(|e| e.into_inner());
    if persist_state_release(&mut map, device) && can_cuda {
        let _ = l2_policy::l2_persist_reset();
    }
}

/// Owned guard for the context-wide persisting-L2 carveout on one device.
/// Resets the device limit after the last active guard drops.
pub(crate) struct L2PersistGuard {
    device: std::ffi::c_int,
    caps: L2PolicyCaps,
    plan: L2WindowPlan,
    _thread_confined: PhantomData<*const ()>,
}

impl L2PersistGuard {
    pub(crate) fn caps(&self) -> L2PolicyCaps {
        self.caps
    }

    pub(crate) fn plan(&self) -> L2WindowPlan {
        self.plan
    }
}

impl Drop for L2PersistGuard {
    fn drop(&mut self) {
        let device = self.device;
        run_or_defer(move || {
            let _dispatch = DispatchGuard::enter(&TERMINAL);
            let can_cuda = select_device(device).is_ok() && !TERMINAL.load(Ordering::Acquire);
            persist_release_locked(device, can_cuda);
        });
    }
}

/// Clears the stream access-policy window on drop and resets the context persisting-L2 limit
/// on the last active guard for that device. Cleanup inside capture defers via `run_or_defer`.
#[allow(
    dead_code,
    reason = "shared Ampere+ L2 residency API staged for opt-in callers"
)]
pub(crate) struct L2WindowGuard<'a> {
    stream: &'a DeviceStream,
    plan: L2WindowPlan,
}

impl L2WindowGuard<'_> {
    #[allow(
        dead_code,
        reason = "shared Ampere+ L2 residency API staged for opt-in callers"
    )]
    pub(crate) fn plan(&self) -> L2WindowPlan {
        self.plan
    }
}

impl Drop for L2WindowGuard<'_> {
    fn drop(&mut self) {
        let device = self.stream.lease.device();
        let token = self.stream.raw.as_ref().map(l2_policy::capture_clear_token);
        run_or_defer(move || {
            let _dispatch = DispatchGuard::enter(&TERMINAL);
            let can_cuda = select_device(device).is_ok() && !TERMINAL.load(Ordering::Acquire);
            if let (true, Some(t)) = (can_cuda, token) {
                let _ = l2_policy::stream_l2_window_clear_token(t);
            }
            persist_release_locked(device, can_cuda);
        });
    }
}

impl DeviceEvent {
    /// Blocks the host until the last record of this event has completed.
    pub(crate) fn synchronize(&self) -> Result<(), EngError> {
        ensure_usable(&TERMINAL)?;
        ensure_closed("an event synchronize")?;
        crate::kernels::sync_guard::check_host_sync("cuda.event.synchronize")?;
        note_blocking();
        self.ensure_host_waitable()?;
        let raw = self.raw()?;
        let _dispatch = enter_on(self.lease.device())?;
        resident::event_synchronize(raw).map_err(device_error)
    }

    /// Asks the completion question without blocking: `true` once the last record's work is
    /// done, `false` while the stream is still behind it. An event that was never recorded
    /// would answer `true` (an unrecorded event is already complete), which is exactly the
    /// wrong answer for a fence, so a record is required here — the callers that need a
    /// record-then-query pairing cannot build the unrecorded case.
    pub(crate) fn query(&self) -> Result<bool, EngError> {
        ensure_usable(&TERMINAL)?;
        ensure_closed("an event query")?;
        self.ensure_host_waitable()?;
        if self.mark.get().is_none() {
            return Err(EngError::BadRequest(
                "the CUDA event was never recorded, so its completion cannot be asked".to_owned(),
            ));
        }
        let raw = self.raw()?;
        let _dispatch = enter_on(self.lease.device())?;
        resident::event_query(raw).map_err(device_error)
    }

    /// `BadRequest` when the last record was made inside a capture window: that record is a graph
    /// node that has not run, and a host wait (or a wait outside a window) on it is a CUDA error (status 1 on the
    /// 12.2 runtime) that latches the backend.
    fn ensure_host_waitable(&self) -> Result<(), EngError> {
        if self.captured.get() {
            return Err(EngError::BadRequest(
                "the CUDA event was last recorded inside a capture".to_owned(),
            ));
        }
        Ok(())
    }

    /// The stream id and the enqueue count of the last record, or `None` when
    /// the event was never recorded.
    pub(super) fn mark(&self) -> Option<(u64, u64)> {
        self.mark.get()
    }

    pub(super) fn lease(&self) -> &Rc<Lease> {
        &self.lease
    }

    fn raw(&self) -> Result<&RawEvent, EngError> {
        self.raw
            .as_ref()
            .ok_or_else(|| EngError::BadRequest("the CUDA event was already destroyed".to_owned()))
    }
}

/// One CUDA timing event of a captured graph's section marks. Timing is enabled,
/// so an elapsed query works; there is no ordering bookkeeping, because nothing waits on it.
/// Created before the capture that records it, so its address is stable across replays.
pub(crate) struct TimingEvent {
    raw: Option<RawEvent>,
    lease: Rc<Lease>,
    _thread_confined: PhantomData<*const ()>,
}

impl CudaContext {
    /// Creates a timing-enabled event. Refused inside a capture window, like an
    /// ordering event: the timer's events exist before the capture that records them.
    pub(crate) fn event_timing(&self) -> Result<TimingEvent, EngError> {
        self.ensure_usable()?;
        ensure_closed("a timing event creation")?;
        let _dispatch = self.enter()?;
        let raw = resident::event_create_timing().map_err(device_error)?;
        LIVE_EVENTS.fetch_add(1, Ordering::AcqRel);
        Ok(TimingEvent {
            raw: Some(raw),
            lease: Rc::clone(&self.lease),
            _thread_confined: PhantomData,
        })
    }
}

impl DeviceStream {
    /// Records the timing event after the work queued so far, as a mark of the graph timer.
    /// Inside a capture window the record carries the external-record flag and becomes an
    /// event-record node of the captured graph, so every replay re-records it; outside a
    /// window (the warm-up token, the eager fallback of a refused capture) a plain record
    /// runs, because `cudaEventRecordExternal` is valid only while capturing (CUDA 401,
    /// found by the device row).
    pub(crate) fn record_timing(&self, event: &TimingEvent) -> Result<(), EngError> {
        ensure_usable(&TERMINAL)?;
        same_adapter(&self.lease, &event.lease, "event")?;
        let (stream_raw, event_raw) = (self.raw()?, event.raw()?);
        let _dispatch = enter_on(self.lease.device())?;
        let status = if self.is_capturing()? {
            resident::event_record_external(event_raw, stream_raw)
        } else {
            resident::event_record(event_raw, stream_raw)
        };
        status.map_err(device_error)?;
        self.note_enqueue();
        Ok(())
    }
}

impl TimingEvent {
    /// The milliseconds from `self` (earlier) to `later`, after both records completed. A
    /// query on unfinished or never-recorded events fails (600 not-ready, 400 invalid
    /// handle), and every failure here propagates through `native_error` and LATCHES the
    /// backend terminal — so the step reads its sections only after the token's read-back,
    /// gated by its host-side readiness flag.
    pub(crate) fn elapsed_ms_since(&self, later: &TimingEvent) -> Result<f32, EngError> {
        ensure_usable(&TERMINAL)?;
        same_adapter(&self.lease, &later.lease, "event")?;
        let (start, end) = (self.raw()?, later.raw()?);
        let _dispatch = enter_on(self.lease.device())?;
        resident::event_elapsed_ms(start, end).map_err(device_error)
    }

    pub(super) fn raw(&self) -> Result<&RawEvent, EngError> {
        self.raw.as_ref().ok_or_else(|| {
            EngError::BadRequest("the CUDA timing event was already destroyed".to_owned())
        })
    }

    pub(super) fn lease(&self) -> &Rc<Lease> {
        &self.lease
    }

    pub(super) fn raw_addr(&self) -> Result<usize, EngError> {
        Ok(self.raw()?.as_addr())
    }
}

impl Drop for TimingEvent {
    fn drop(&mut self) {
        if let Some(raw) = self.raw.take() {
            let device = self.lease.device();
            run_or_defer(move || release(raw, resident::event_destroy, &LIVE_EVENTS, 1, device));
        }
    }
}

/// `BadRequest` unless both owners hold the lease of one adapter.
pub(super) fn same_adapter(
    ours: &Rc<Lease>,
    theirs: &Rc<Lease>,
    what: &str,
) -> Result<(), EngError> {
    if Rc::ptr_eq(ours, theirs) {
        return Ok(());
    }
    Err(EngError::BadRequest(format!(
        "the CUDA {what} belongs to another adapter"
    )))
}

/// Destroys one native owner, for `Drop`.
///
/// After a terminal failure nothing is destroyed and the owner stays counted in
/// `live`, because the memory or the handle is left to the process exit. A
/// failed destroy latches the backend and also leaves the count. `count` is
/// the owner's share of `live`.
pub(super) fn release<R>(
    raw: R,
    destroy: fn(R) -> Result<(), DeviceFailure>,
    live: &AtomicUsize,
    count: usize,
    device: std::ffi::c_int,
) {
    let _dispatch = DispatchGuard::enter(&TERMINAL);
    if select_device(device).is_err() {
        return;
    }
    if TERMINAL.load(Ordering::Acquire) {
        return;
    }
    #[cfg(test)]
    DESTROY_CALLS.fetch_add(1, Ordering::AcqRel);
    match destroy(raw) {
        Ok(()) => {
            live.fetch_sub(count, Ordering::AcqRel);
        }
        Err(_) => TERMINAL.store(true, Ordering::Release),
    }
}

impl Drop for DeviceStream {
    fn drop(&mut self) {
        if let Some(raw) = self.raw.take() {
            let device = self.lease.device();
            run_or_defer(move || release(raw, resident::stream_destroy, &LIVE_STREAMS, 1, device));
        }
    }
}

impl Drop for DeviceEvent {
    fn drop(&mut self) {
        if let Some(raw) = self.raw.take() {
            let device = self.lease.device();
            run_or_defer(move || release(raw, resident::event_destroy, &LIVE_EVENTS, 1, device));
        }
    }
}

#[cfg(test)]
mod tests;

/// Counts a host call that blocks on the device: one relaxed addition, read by the step phase
/// clock.
pub(super) fn note_blocking() {
    BLOCKING_CALLS.fetch_add(1, Ordering::Relaxed);
}
