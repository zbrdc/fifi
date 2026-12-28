//! Raw entries of `native/resident/graph.cu`: stream capture, instantiate, launch, and
//! event-record node swaps of executable graphs.
//!
//! Safety invariants this file relies on:
//! - A graph handle (`RawGraphExec`) is opaque. It is created once, by `capture_end`, and consumed
//!   once, by `exec_destroy`. It has no `Drop`: the owner in `context::graph` calls the destroy so
//!   that a failed destroy is reported and latches the backend.
//! - For captured graphs with external event-record nodes, `capture_end` returns an opaque
//!   `event_table` retaining the template `cudaGraph_t` and node handles alongside `initial_events`
//!   so `exec_set_events` can update nodes without re-capturing. Zero-event graphs destroy their
//!   template graph immediately in C and return `event_table = None`.
//! - A capture is begun and ended on one thread, on a stream that this thread owns, under the
//!   process dispatch guard; `capture_begin` uses thread-local capture mode, so the other threads
//!   of the process are unaffected. The guard of the caller keeps a window from interleaving with a
//!   native call of another thread.
//! - `graph_launch` only queues the replay and returns; a fault in the replay surfaces at the next
//!   synchronize. The executable graph and everything its nodes address stay alive until the
//!   replays finish because `exec_destroy` and `inference_cuda_free` synchronize the device first.
//! - No raw pointer and no unsafe function leaves this module; handles are opaque.
//!
//! `cudaGraphExecUpdate` (12.x form `(exec, graph, &resultInfo)`) is a possible future option and is
//! not declared here: what changes between replays is buffer content, never an address.

use std::ffi::{c_int, c_void};
use std::ptr::NonNull;

use super::{DeviceFailure, RawEvent, RawStream, STAGE_NONE, checked, invalid_argument};

/// Matches `INFERENCE_CUDA_STAGE_CAPTURE` in `graph.h`: the stage of a failure in begin or end of a
/// capture, or in instantiating it.
pub(in crate::kernels::cuda) const STAGE_CAPTURE: c_int = 5;

#[derive(Debug)]
#[must_use = "an executable graph must be passed to exec_destroy"]
pub(in crate::kernels::cuda) struct RawGraphExec {
    exec: NonNull<c_void>,
    event_table: Option<NonNull<c_void>>,
    initial_events: Vec<usize>,
}

impl RawGraphExec {
    pub(in crate::kernels::cuda) fn event_record_nodes(&self) -> usize {
        self.initial_events.len()
    }

    pub(in crate::kernels::cuda) fn initial_events(&self) -> &[usize] {
        &self.initial_events
    }
}

unsafe extern "C" {
    #[link_name = "inference_cuda_capture_begin"]
    fn capture_begin_raw(stream: *mut c_void, out_stage: *mut c_int) -> c_int;
    #[link_name = "inference_cuda_capture_end"]
    fn capture_end_raw(
        stream: *mut c_void,
        instantiate: c_int,
        out_exec: *mut *mut c_void,
        out_nodes: *mut usize,
        out_event_table: *mut *mut c_void,
        out_event_nodes: *mut usize,
        out_stage: *mut c_int,
    ) -> c_int;
    #[link_name = "inference_cuda_graph_event_table_initial_events"]
    fn graph_event_table_initial_events_raw(
        event_table: *mut c_void,
        out_events: *mut *mut c_void,
        capacity: usize,
        out_stage: *mut c_int,
    ) -> c_int;
    #[link_name = "inference_cuda_graph_exec_set_events"]
    fn graph_exec_set_events_raw(
        exec: *mut c_void,
        event_table: *mut c_void,
        orig_events: *const *mut c_void,
        new_events: *const *mut c_void,
        count: usize,
        out_stage: *mut c_int,
    ) -> c_int;
    #[link_name = "inference_cuda_stream_is_capturing"]
    fn stream_is_capturing_raw(
        stream: *mut c_void,
        out_capturing: *mut c_int,
        out_stage: *mut c_int,
    ) -> c_int;
    #[link_name = "inference_cuda_graph_launch"]
    fn graph_launch_raw(exec: *mut c_void, stream: *mut c_void, out_stage: *mut c_int) -> c_int;
    #[link_name = "inference_cuda_graph_exec_destroy"]
    fn graph_exec_destroy_raw(
        exec: *mut c_void,
        event_table: *mut c_void,
        out_stage: *mut c_int,
    ) -> c_int;
}

#[cfg(all(test, feature = "cuda-fault-qualification"))]
unsafe extern "C" {
    #[link_name = "inference_cuda_fault_null_write_launch"]
    fn fault_null_write_launch_raw(stream: *mut c_void, out_stage: *mut c_int) -> c_int;
    #[link_name = "inference_cuda_fault_null_write_warm"]
    fn fault_null_write_warm_raw(stream: *mut c_void, out_stage: *mut c_int) -> c_int;
}

/// Begins a thread-local capture on `stream`. Work queued on the stream is recorded, not run, until
/// [`capture_end`].
pub(in crate::kernels::cuda) fn capture_begin(stream: &RawStream) -> Result<(), DeviceFailure> {
    let mut stage = STAGE_NONE;
    // SAFETY: `stream` is a live handle for the whole call and `stage` is a live, writable c_int.
    let status = unsafe { capture_begin_raw(stream.0.as_ptr(), &mut stage) };
    checked(status, stage)
}

/// Ends the capture of `stream`. With `instantiate` the captured graph becomes an executable graph
/// and its node count is returned; without it nothing is kept and the result is `Ok(None)`.
/// After an `Ok` or an `Err` that is not an adapter failure the stream is no longer capturing.
pub(in crate::kernels::cuda) fn capture_end(
    stream: &RawStream,
    instantiate: bool,
) -> Result<Option<(RawGraphExec, usize)>, DeviceFailure> {
    let mut exec: *mut c_void = std::ptr::null_mut();
    let mut nodes = 0usize;
    let mut event_table: *mut c_void = std::ptr::null_mut();
    let mut event_nodes = 0usize;
    let mut stage = STAGE_NONE;
    // SAFETY: `stream` is a live handle for the whole call; all out pointers are live, writable
    // values. When `event_nodes == 0`, the adapter destroys the captured graph itself and writes
    // NULL to `event_table`.
    let status = unsafe {
        capture_end_raw(
            stream.0.as_ptr(),
            c_int::from(instantiate),
            &mut exec,
            &mut nodes,
            &mut event_table,
            &mut event_nodes,
            &mut stage,
        )
    };
    checked(status, stage)?;
    if !instantiate {
        return Ok(None);
    }
    let exec = NonNull::new(exec).ok_or_else(invalid_argument)?;
    let (event_table, initial_events) = if event_nodes == 0 {
        if !event_table.is_null() {
            let mut dstage = STAGE_NONE;
            // SAFETY: adapter returned an unexpected non-NULL table; consume it cleanly.
            let _ = unsafe { graph_exec_destroy_raw(exec.as_ptr(), event_table, &mut dstage) };
            return Err(invalid_argument());
        }
        (None, Vec::new())
    } else {
        let Some(table) = NonNull::new(event_table) else {
            let mut dstage = STAGE_NONE;
            // SAFETY: adapter returned inconsistent count/table; consume `exec` cleanly.
            let _ =
                unsafe { graph_exec_destroy_raw(exec.as_ptr(), std::ptr::null_mut(), &mut dstage) };
            return Err(invalid_argument());
        };
        let mut raw_events = vec![std::ptr::null_mut(); event_nodes];
        let mut estage = STAGE_NONE;
        // SAFETY: `table` is live from `capture_end` and `raw_events` holds `event_nodes` slots.
        let estatus = unsafe {
            graph_event_table_initial_events_raw(
                table.as_ptr(),
                raw_events.as_mut_ptr(),
                raw_events.len(),
                &mut estage,
            )
        };
        if let Err(err) = checked(estatus, estage) {
            let mut dstage = STAGE_NONE;
            // SAFETY: consume both handles on failure so nothing leaks.
            let _ = unsafe { graph_exec_destroy_raw(exec.as_ptr(), table.as_ptr(), &mut dstage) };
            return Err(err);
        }
        let initial_events = raw_events.into_iter().map(|ptr| ptr as usize).collect();
        (Some(table), initial_events)
    };
    Ok(Some((
        RawGraphExec {
            exec,
            event_table,
            initial_events,
        },
        nodes,
    )))
}

/// Replaces event-record nodes of `exec` matching `orig` (by initial captured event) with `next`
/// for future launches. Mirrors C validation rules before calling CUDA.
pub(in crate::kernels::cuda) fn exec_set_events(
    exec: &RawGraphExec,
    orig: &[&RawEvent],
    next: &[&RawEvent],
) -> Result<(), DeviceFailure> {
    let Some(table) = exec.event_table else {
        return Err(invalid_argument());
    };
    if orig.is_empty() || orig.len() != next.len() || orig.len() != exec.initial_events.len() {
        return Err(invalid_argument());
    }
    let orig_ptrs: Vec<*mut c_void> = orig.iter().map(|ev| ev.0.as_ptr()).collect();
    let next_ptrs: Vec<*mut c_void> = next.iter().map(|ev| ev.0.as_ptr()).collect();
    let mut stage = STAGE_NONE;
    // SAFETY: `exec`, `table`, and every event handle are live for the duration of this call;
    // `orig_ptrs` and `next_ptrs` are valid slices of equal length `orig_ptrs.len()`.
    let status = unsafe {
        graph_exec_set_events_raw(
            exec.exec.as_ptr(),
            table.as_ptr(),
            orig_ptrs.as_ptr(),
            next_ptrs.as_ptr(),
            orig_ptrs.len(),
            &mut stage,
        )
    };
    checked(status, stage)
}

pub(in crate::kernels::cuda) fn stream_is_capturing(
    stream: &RawStream,
) -> Result<bool, DeviceFailure> {
    let mut capturing: c_int = 0;
    let mut stage = STAGE_NONE;
    // SAFETY: `stream` is a live handle for the whole call; `capturing` and `stage` are live,
    // writable c_ints.
    let status = unsafe { stream_is_capturing_raw(stream.0.as_ptr(), &mut capturing, &mut stage) };
    checked(status, stage)?;
    Ok(capturing != 0)
}

pub(in crate::kernels::cuda) fn graph_launch(
    exec: &RawGraphExec,
    stream: &RawStream,
) -> Result<(), DeviceFailure> {
    let mut stage = STAGE_NONE;
    // SAFETY: both handles are live for the whole call and `stage` is a live, writable c_int. The
    // call only queues the replay.
    let status = unsafe { graph_launch_raw(exec.exec.as_ptr(), stream.0.as_ptr(), &mut stage) };
    checked(status, stage)
}

/// Waits for the device, then destroys `exec` and any retained event table. When the wait fails
/// nothing is destroyed and the failure is returned.
pub(in crate::kernels::cuda) fn exec_destroy(exec: RawGraphExec) -> Result<(), DeviceFailure> {
    let mut stage = STAGE_NONE;
    let table_ptr = exec
        .event_table
        .map_or(std::ptr::null_mut(), NonNull::as_ptr);
    // SAFETY: `exec` and `table_ptr` came from `capture_end` and are consumed here, so they are
    // destroyed at most once and no other handle refers to them afterwards. The adapter
    // synchronizes the device first, so no replay is still running.
    let status = unsafe { graph_exec_destroy_raw(exec.exec.as_ptr(), table_ptr, &mut stage) };
    checked(status, stage)
}

/// Queues a kernel that writes through a null pointer: the fault surfaces at the next synchronize.
#[cfg(all(test, feature = "cuda-fault-qualification"))]
pub(in crate::kernels::cuda) fn fault_null_write_launch(
    stream: &RawStream,
) -> Result<(), DeviceFailure> {
    let mut stage = STAGE_NONE;
    // SAFETY: `stream` is a live handle and `stage` a live, writable c_int. The fault happens on
    // the device; the host side touches no memory through the null pointer.
    let status = unsafe { fault_null_write_launch_raw(stream.0.as_ptr(), &mut stage) };
    checked(status, stage)
}

/// Queues the same kernel with the write disarmed, so its module is loaded before a capture.
#[cfg(all(test, feature = "cuda-fault-qualification"))]
pub(in crate::kernels::cuda) fn fault_null_write_warm(
    stream: &RawStream,
) -> Result<(), DeviceFailure> {
    let mut stage = STAGE_NONE;
    // SAFETY: `stream` is a live handle and `stage` a live, writable c_int; nothing is written.
    let status = unsafe { fault_null_write_warm_raw(stream.0.as_ptr(), &mut stage) };
    checked(status, stage)
}
