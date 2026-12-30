//! The capture window and executable graphs of a CUDA context.
//!
//! [`CudaContext::capture`] opens a window on one owned stream and runs a body that queues work
//! through the ordinary launch wrappers. It closes the window and turns the recorded work into a
//! [`GraphExec`] that replays that work. Invariants:
//!
//! - The wrappers are the only launch API. While a window is open, they behave
//!   as before and enqueue only through `launch_on`. Before any native call, the window refuses
//!   every call that is not launch-only with a `BadRequest` ([`ensure_closed`]). Refused calls
//!   cover synchronous copies, allocations, frees, synchronizes, the workspace grow, a nested
//!   capture, and a graph launch.
//! - The window lives on one thread (a `thread_local!` flag) and runs under the dispatch guard for
//!   its whole length, in `cudaStreamCaptureModeThreadLocal`. It is not reentrant.
//! - The window defers any drop inside it ([`run_or_defer`]). The free of a buffer, stream, event,
//!   pinned word, or graph synchronizes, which a capture forbids. At window close, the owner's own
//!   free path runs in order and applies the terminal-release rule itself. That rule returns on a
//!   terminal state and latches on a failed free. After a terminal failure inside the body, the
//!   window drops the deferred list without running it. The handles remain until process exit,
//!   and the counters stay. Cached buffers retain their backing owner and lease. A healthy close
//!   frees them without caching. Abandonment runs their terminal Drop to record quarantine, with no
//!   native call.
//! - The closed list of capture statuses (`mod.rs`, `is_capture_status`) is non-terminal. Any other
//!   status latches the backend. A capture that ends with an error leaves the stream out of capture
//!   mode. For any stream still in capture mode, the C entry checks that mode and reports an
//!   adapter failure.
//! - A [`GraphExec`] borrows the buffers named in `CapturePlan::pins`, which is a lifetime and not
//!   a check against the body. It also owns the [`ArenaHold`]s given to it. Thus, while the graph
//!   lives, no pinned buffer can drop and no held workspace can be replaced.
//! - Drop order of a resident step: graphs, then the arena and step state, then the pinned word,
//!   then the events, then the stream. The caller then drops the weights and the context.
//! - Graph update (`cudaGraphExecUpdate`, 12.x form `(exec, graph, &resultInfo)`) is not wrapped: a
//!   changed address means a new arena and new graphs. It would need a second capture and its own
//!   closed list of non-terminal statuses.

use std::cell::RefCell;
use std::marker::PhantomData;
use std::rc::Rc;
use std::sync::atomic::Ordering;

use super::stream::{DeviceStream, TimingEvent, release, same_adapter};
use super::{ArenaHold, CudaContext, DeviceBuffer, LIVE_GRAPHS, device_error, enter_on};
use crate::EngError;
use crate::kernels::cuda::guard::Lease;
use crate::kernels::cuda::native::resident::RawStream;
use crate::kernels::cuda::native::resident::graph::{self as raw, RawGraphExec};
use crate::kernels::cuda::native::{DeviceFailure, STAGE_NONE, STATUS_INVALID_ARGUMENT};
use crate::kernels::cuda::{
    CAPTURE_OPERATION, CAPTURE_STATUSES, TERMINAL, ensure_usable, stage_operation,
};

type Deferred = Box<dyn FnOnce()>;

/// Whether this thread has a capture window open, and the frees it keeps until the window closes.
struct Window {
    open: bool,
    deferred: Vec<Deferred>,
}

impl Window {
    const fn new() -> Self {
        Self {
            open: false,
            deferred: Vec::new(),
        }
    }
}

thread_local! {
    static WINDOW: RefCell<Window> = const { RefCell::new(Window::new()) };
}

pub(crate) fn window_open() -> bool {
    WINDOW.with(|window| window.borrow().open)
}

/// Runs `free` now outside an open window. Inside an open window, this defers the callback
/// until window close.
pub(super) fn run_or_defer(free: impl FnOnce() + 'static) {
    let kept = WINDOW.with(|window| {
        let mut window = window.borrow_mut();
        if window.open {
            window.deferred.push(Box::new(free));
            None
        } else {
            Some(free)
        }
    });
    if let Some(free) = kept {
        free();
    }
}

/// `BadRequest` while a window is open: `what` would block or allocate, which a capture forbids.
pub(super) fn ensure_closed(what: &str) -> Result<(), EngError> {
    if window_open() {
        return Err(EngError::BadRequest(format!(
            "cuda capture: {what} is not allowed inside a capture window"
        )));
    }
    Ok(())
}

/// `CAPTURE_OPERATION` for a status 900..=906 inside a window or at the capture stage, else the
/// operation of the failed stage.
pub(super) fn operation_of(failure: &DeviceFailure) -> &'static str {
    if window_open() && CAPTURE_STATUSES.contains(&failure.status) {
        return CAPTURE_OPERATION;
    }
    stage_operation(failure.stage)
}

/// Whether `error` is a capture refusal on the closed list: the non-terminal operation
/// `cuda capture`. After a refused capture, a caller falling back to eager records
/// `captured = false` on this answer without matching the operation string. A `cuda capture` error
/// that latched the backend (an unlisted status at the end of the capture) is not a refusal. A
/// window-policy `BadRequest` from `ensure_closed` is the same refusal. The body queued a blocking
/// or allocating op that a capture forbids. Thus the caller must degrade to eager instead of
/// failing the token (B2).
pub(crate) fn is_capture_refusal(error: &EngError) -> bool {
    if matches!(error, EngError::BadRequest(message) if message.starts_with("cuda capture:")) {
        return true;
    }
    matches!(
        error,
        EngError::Backend {
            operation: CAPTURE_OPERATION,
            ..
        }
    ) && ensure_usable(&TERMINAL).is_ok()
}

/// Frees kept by the open window, for the tests.
#[cfg(test)]
fn deferred_len() -> usize {
    WINDOW.with(|window| window.borrow().deferred.len())
}

/// Closes the window of this thread on every exit path, including an unwind.
struct WindowScope;

impl WindowScope {
    fn open() -> Self {
        WINDOW.with(|window| window.borrow_mut().open = true);
        Self
    }

    /// Marks the window closed and hands out the frees it kept.
    fn close(&self) -> Vec<Deferred> {
        WINDOW.with(|window| {
            let mut window = window.borrow_mut();
            window.open = false;
            std::mem::take(&mut window.deferred)
        })
    }
}

impl Drop for WindowScope {
    fn drop(&mut self) {
        // Reached with the window still open only by an unwind: a capture of unknown state may
        // still be open, so no native call is made and the backend latches.
        drop(self.close());
        if std::thread::panicking() {
            TERMINAL.store(true, Ordering::Release);
        }
    }
}

/// What a captured graph needs to stay valid.
pub(crate) struct CapturePlan<'p> {
    /// The weights and every buffer whose address the graph bakes in. The graph borrows them for
    /// its whole life. Nothing compares this list with the buffers the body uses. The caller lists
    /// all of them. This is a convention only - see doc/reference/cuda-conventions.md (rule 2).
    pub(crate) pins: &'p [&'p DeviceBuffer],
    /// Holds on the arenas the graph uses (`workspace_hold`, `DeviceArena::hold`). The graph owns
    /// those holds until its drop.
    pub(crate) holds: Vec<ArenaHold>,
}

/// One executable graph: a captured sequence of launches that replays on a stream.
pub(crate) struct GraphExec<'p> {
    raw: Option<RawGraphExec>,
    lease: Rc<Lease>,
    nodes: usize,
    /// Kept for their `Drop`: while a hold lives the arena it came from is not replaced.
    _holds: Vec<ArenaHold>,
    _pins: PhantomData<&'p [&'p DeviceBuffer]>,
    _thread_confined: PhantomData<*const ()>,
}

/// An open window on one stream, with what closing it needs.
struct OpenWindow<'s> {
    stream: &'s RawStream,
    lease: &'s Rc<Lease>,
    scope: WindowScope,
}

impl CudaContext {
    /// Refuses operations whose captured allocation ownership is not yet enforced.
    pub(crate) fn ensure_uncaptured(&self, what: &str) -> Result<(), EngError> {
        ensure_closed(what)
    }

    /// Runs `body` with a capture window open on `stream`. Returns the graph that replays the work
    /// queued on that stream and any forked streams, and the body's result.
    ///
    /// The body queues work only through the launch wrappers, `record`, and `wait`. Any other call
    /// returns a `BadRequest` (see the module doc). A native refusal from the capture API reports
    /// the non-terminal operation `cuda capture` for a status on the closed list. For a body
    /// returning an error, the call ends the capture without a graph. It returns that error
    /// unchanged, except where the end itself latched the backend. A window that fails to open
    /// returns the same error without running the body.
    ///
    /// A refused capture ([`is_capture_refusal`]) or a failing body leaves the queued work unrun
    /// with two side effects. First, an event recorded in the body stays marked as recorded inside
    /// a capture. Until an eager record clears that mark, a host wait or an outside-window wait on
    /// that event returns `BadRequest`. Second, the launches that never ran inflate the enqueue
    /// counts of the streams used. This call does not reset the mark because the event's last
    /// native record is a capture-time record. Until the caller records that event again, a host
    /// wait on it produces an unlisted CUDA error (status 1 on the 12.2 runtime). A fallback
    /// that reruns the body eagerly re-records its events and clears both side effects. The caller
    /// warms every kernel it captures first because a first launch loads its module, which a
    /// capture forbids.
    pub(crate) fn capture<'p, R>(
        &self,
        stream: &DeviceStream,
        plan: CapturePlan<'p>,
        body: impl FnOnce() -> Result<R, EngError>,
    ) -> Result<(GraphExec<'p>, R), EngError> {
        self.ensure_usable()?;
        same_adapter(&self.lease, stream.lease(), "stream")?;
        ensure_closed("a nested capture")?;
        for pin in plan.pins {
            if let Some(vmm) = pin.vmm() {
                same_adapter(&self.lease, &pin.lease, "buffer")?;
                if vmm.is_poisoned() || vmm.is_closed() {
                    return Err(EngError::BadRequest(
                        "cannot pin a poisoned or closed VMM buffer in a CUDA graph".to_owned(),
                    ));
                }
            } else if let Some((backing, _, _)) = pin.arena_slice_parts() {
                self.owned(backing)?;
            } else {
                self.owned(pin)?;
            }
        }
        let stream_raw = stream.raw()?;
        let _dispatch = self.enter()?;
        let open = begin_window(stream_raw, &self.lease)?;
        let outcome = body();
        finish_window(open, plan, outcome)
    }
}

/// Opens the native capture, then marks the window open.
fn begin_window<'s>(
    stream: &'s RawStream,
    lease: &'s Rc<Lease>,
) -> Result<OpenWindow<'s>, EngError> {
    raw::capture_begin(stream).map_err(device_error)?;
    Ok(OpenWindow {
        stream,
        lease,
        scope: WindowScope::open(),
    })
}

/// Ends the capture and closes the window. An `Ok` body gets a graph. An `Err` body gets its own
/// error back. A latch inside the body makes no native call at all.
fn finish_window<'p, R>(
    open: OpenWindow<'_>,
    plan: CapturePlan<'p>,
    body: Result<R, EngError>,
) -> Result<(GraphExec<'p>, R), EngError> {
    if let Err(terminal) = ensure_usable(&TERMINAL) {
        // After a terminal failure nothing more is touched; the stream is left to the process exit
        // and the deferred frees are dropped unrun.
        drop(open.scope.close());
        return Err(body.err().unwrap_or(terminal));
    }
    let end = raw::capture_end(open.stream, body.is_ok());
    let deferred = open.scope.close();
    let result = match (body, end) {
        (Ok(value), Ok(Some((exec, nodes)))) => Ok((exec, nodes, value)),
        (Ok(_), Ok(None)) => Err(device_error(DeviceFailure {
            status: STATUS_INVALID_ARGUMENT,
            stage: STAGE_NONE,
        })),
        (Err(error), Ok(_)) => Err(error),
        (Ok(_), Err(failure)) => Err(device_error(failure)),
        (Err(error), Err(failure)) => {
            let refusal = device_error(failure);
            Err(if ensure_usable(&TERMINAL).is_err() {
                refusal
            } else {
                error
            })
        }
    };
    let built = result.map(|(exec, nodes, value)| {
        LIVE_GRAPHS.fetch_add(1, Ordering::AcqRel);
        let graph = GraphExec {
            raw: Some(exec),
            lease: Rc::clone(open.lease),
            nodes,
            _holds: plan.holds,
            _pins: PhantomData,
            _thread_confined: PhantomData,
        };
        (graph, value)
    });
    for free in deferred {
        free();
    }
    // A deferred free that failed latched the backend; a graph must not be returned then. No
    // test reaches this: it needs a failed native destroy of a deferred owner.
    built.and_then(|made| ensure_usable(&TERMINAL).map(|()| made))
}

impl GraphExec<'_> {
    /// Queues one replay on `stream`. At return, the replay is still unfinished. A fault in the
    /// replay surfaces at the next synchronize of the stream and latches the backend there.
    ///
    /// Returns `BadRequest` inside a capture window and for a stream of another adapter.
    pub(crate) fn launch(&self, stream: &DeviceStream) -> Result<(), EngError> {
        ensure_usable(&TERMINAL)?;
        ensure_closed("a graph launch")?;
        same_adapter(&self.lease, stream.lease(), "stream")?;
        let (exec, stream_raw) = (self.raw()?, stream.raw()?);
        let _dispatch = enter_on(self.lease.device())?;
        raw::graph_launch(exec, stream_raw).map_err(device_error)?;
        stream.note_enqueue();
        Ok(())
    }

    /// Nodes of the captured graph. External event-record nodes count as nodes.
    pub(crate) fn nodes(&self) -> usize {
        self.nodes
    }

    /// Number of captured external event-record nodes whose target events can be swapped between
    /// replays without re-capturing.
    #[cfg(test)]
    pub(crate) fn event_record_nodes(&self) -> usize {
        self.raw
            .as_ref()
            .map_or(0, RawGraphExec::event_record_nodes)
    }

    /// Replaces the target events of every captured external event-record node for future
    /// launches, matching nodes by their initial captured events (`pair.0`). Checks every
    /// invariant in Rust before calling CUDA so invalid calls return `BadRequest` without
    /// latching the backend.
    pub(crate) fn swap_timing_events(
        &self,
        pairs: &[(&TimingEvent, &TimingEvent)],
    ) -> Result<(), EngError> {
        ensure_usable(&TERMINAL)?;
        ensure_closed("a graph event swap")?;
        let exec = self.raw()?;
        let expected = exec.event_record_nodes();
        if expected == 0 {
            return Err(EngError::BadRequest(
                "cuda graph event swap: graph has no swappable event-record nodes".to_owned(),
            ));
        }
        if pairs.is_empty() || pairs.len() != expected {
            return Err(EngError::BadRequest(format!(
                "cuda graph event swap: expected {expected} event pairs, got {}",
                pairs.len()
            )));
        }
        let initial = exec.initial_events();
        let mut orig_raw = Vec::with_capacity(pairs.len());
        let mut next_raw = Vec::with_capacity(pairs.len());
        let mut orig_addrs = Vec::with_capacity(pairs.len());
        let mut next_addrs = Vec::with_capacity(pairs.len());
        for (orig, next) in pairs {
            same_adapter(&self.lease, orig.lease(), "event")?;
            same_adapter(&self.lease, next.lease(), "event")?;
            let orig_addr = orig.raw_addr()?;
            let next_addr = next.raw_addr()?;
            if orig_addrs.contains(&orig_addr) {
                return Err(EngError::BadRequest(
                    "cuda graph event swap: duplicate initial event in pairs".to_owned(),
                ));
            }
            if next_addrs.contains(&next_addr) {
                return Err(EngError::BadRequest(
                    "cuda graph event swap: duplicate replacement event in pairs".to_owned(),
                ));
            }
            if !initial.contains(&orig_addr) {
                return Err(EngError::BadRequest(
                    "cuda graph event swap: initial event was not captured in this graph"
                        .to_owned(),
                ));
            }
            orig_addrs.push(orig_addr);
            next_addrs.push(next_addr);
            orig_raw.push(orig.raw()?);
            next_raw.push(next.raw()?);
        }
        let _dispatch = enter_on(self.lease.device())?;
        raw::exec_set_events(exec, &orig_raw, &next_raw).map_err(device_error)
    }

    fn raw(&self) -> Result<&RawGraphExec, EngError> {
        self.raw
            .as_ref()
            .ok_or_else(|| EngError::BadRequest("the CUDA graph was already destroyed".to_owned()))
    }
}

impl Drop for GraphExec<'_> {
    fn drop(&mut self) {
        if let Some(exec) = self.raw.take() {
            let device = self.lease.device();
            run_or_defer(move || release(exec, raw::exec_destroy, &LIVE_GRAPHS, 1, device));
        }
    }
}

#[cfg(test)]
mod tests;

/// What load-time capability gating decided for an automatic CUDA decode graph, and why.
///
/// Hardware qualification is a mandatory precondition. Automatic activation and explicit enable
/// (`1`/`true`/`on`) arm the graph only on a device matching `qualified`. Explicit disable
/// (`0`/`false`/`off`/`no`) always rolls back to eager. Malformed or non-UTF-8 values fail closed
/// with `EngError::BadRequest`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum CudaGraphDeviceGate {
    /// Automatic default armed on a physically qualified compute capability.
    On(u32, u32),
    /// Explicit environment enable (`1`/`true`/`on`) on a physically qualified device.
    EnvOn,
    /// Explicit environment rollback (`0`/`false`/`off`/`no`).
    EnvOff,
    /// Unqualified CUDA compute capability stayed eager (whether unset or explicitly requested).
    DeviceCannot {
        actual: (u32, u32),
        qualified: (u32, u32),
        explicit_request: bool,
    },
    /// Device capability query failed. Never enabled for any override setting.
    QueryFailed(String),
}

impl CudaGraphDeviceGate {
    pub(crate) fn is_on(&self) -> bool {
        matches!(self, Self::On(_, _) | Self::EnvOn)
    }

    pub(crate) fn is_explicit_on(&self) -> bool {
        matches!(self, Self::EnvOn)
    }

    /// One line for the startup log naming why the decode graph is armed or eager.
    pub(crate) fn describe(&self, env_var: &str) -> String {
        match self {
            Self::On(maj, min) => format!("on (qualified default on sm_{maj}{min})"),
            Self::EnvOn => format!("on ({env_var} explicitly enabled on qualified device)"),
            Self::EnvOff => format!("off ({env_var} turned it off)"),
            Self::DeviceCannot {
                actual,
                qualified,
                explicit_request: false,
            } => format!(
                "off (sm_{}{} is outside qualified scope sm_{}{})",
                actual.0, actual.1, qualified.0, qualified.1
            ),
            Self::DeviceCannot {
                actual,
                qualified,
                explicit_request: true,
            } => format!(
                "off ({env_var} requested graph, but sm_{}{} is outside qualified scope sm_{}{})",
                actual.0, actual.1, qualified.0, qualified.1
            ),
            Self::QueryFailed(why) => format!("off (the device query failed: {why})"),
        }
    }

    /// Applies a model- or workload-level auto-enable scope on top of the hardware gate.
    ///
    /// With `auto_eligible` set to `true`, this delegates directly to `is_on()`
    /// and `describe(env_var)`. With `auto_eligible` set to `false`, this requires an explicit
    /// environment enable on a qualified device and explains the scope restriction in the returned
    /// log line.
    #[allow(
        dead_code,
        reason = "adopted by shared step graph callers in subsequent slices"
    )]
    pub(crate) fn resolve_scoped(
        &self,
        env_var: &str,
        auto_eligible: bool,
        scope_label: &str,
    ) -> (bool, String) {
        if auto_eligible {
            return (self.is_on(), self.describe(env_var));
        }
        if self.is_explicit_on() {
            (true, format!("on (explicit {env_var})"))
        } else if self.is_on() {
            (
                false,
                format!("off (auto-enable scoped to {scope_label}; set {env_var}=1 to opt in)"),
            )
        } else {
            (false, self.describe(env_var))
        }
    }
}

/// Parses a strict tri-state graph override: `None` for unset,
/// `Some(true)` for `1`/`true`/`on`, and `Some(false)` for `0`/`false`/`off`/`no`. Any other token
/// fails closed with `EngError::BadRequest`.
pub(crate) fn parse_graph_override(
    value: Option<&str>,
    context: &str,
) -> Result<Option<bool>, EngError> {
    let Some(raw) = value else {
        return Ok(None);
    };
    crate::env_switch::parse_bool_word(raw, true)
        .map(Some)
        .ok_or_else(|| {
            EngError::BadRequest(format!(
                "{context} accepts 1, true, on, 0, false, off or no; got {raw:?}"
            ))
        })
}

/// Resolves a load-time CUDA graph gate from a parsed override, device compute capability, and
/// the physically qualified compute capability.
///
/// Explicit rollback (`Some(false)`) always wins. Hardware qualification (`actual == qualified`) is
/// a mandatory precondition for activation. Neither unset nor explicit `Some(true)` can arm on an
/// unqualified compute capability or after a failed capability query.
pub(crate) fn resolve_graph_device_gate(
    override_val: Option<bool>,
    cc: Result<(u32, u32), String>,
    qualified: (u32, u32),
) -> CudaGraphDeviceGate {
    match override_val {
        Some(false) => CudaGraphDeviceGate::EnvOff,
        Some(true) => match cc {
            Ok(actual) if actual == qualified => CudaGraphDeviceGate::EnvOn,
            Ok(actual) => CudaGraphDeviceGate::DeviceCannot {
                actual,
                qualified,
                explicit_request: true,
            },
            Err(why) => CudaGraphDeviceGate::QueryFailed(why),
        },
        None => match cc {
            Ok(actual) if actual == qualified => CudaGraphDeviceGate::On(actual.0, actual.1),
            Ok(actual) => CudaGraphDeviceGate::DeviceCannot {
                actual,
                qualified,
                explicit_request: false,
            },
            Err(why) => CudaGraphDeviceGate::QueryFailed(why),
        },
    }
}

/// Reads `var_name` from the environment once and resolves the load-time CUDA graph device gate.
pub(crate) fn resolve_graph_device_gate_env(
    var_name: &str,
    context: &str,
    cc: Result<(u32, u32), String>,
    qualified: (u32, u32),
) -> Result<CudaGraphDeviceGate, EngError> {
    let raw = match std::env::var_os(var_name) {
        None => None,
        Some(v) => Some(v.into_string().map_err(|_| {
            EngError::BadRequest(format!("{context}: invalid non-UTF-8 switch value"))
        })?),
    };
    let ov = parse_graph_override(raw.as_deref(), context)?;
    Ok(resolve_graph_device_gate(ov, cc, qualified))
}

#[cfg(test)]
mod graph_device_gate_tests {
    use super::*;

    #[test]
    fn automatic_activation_gates_strictly_to_qualified_cc_and_preserves_overrides() {
        let var = "FIFI_BOLT_DECODE_GRAPH";
        let ctx = "bolt decode graph: FIFI_BOLT_DECODE_GRAPH";
        let qualified = (8, 6);

        let sm86 = resolve_graph_device_gate(
            parse_graph_override(None, ctx).unwrap(),
            Ok((8, 6)),
            qualified,
        );
        assert_eq!(sm86, CudaGraphDeviceGate::On(8, 6));
        assert!(sm86.is_on());
        assert!(!sm86.is_explicit_on());
        assert!(sm86.describe(var).contains("sm_86"));

        for (major, minor) in [(7, 2), (7, 5), (8, 0), (8, 9), (9, 0)] {
            let gate = resolve_graph_device_gate(None, Ok((major, minor)), qualified);
            assert_eq!(
                gate,
                CudaGraphDeviceGate::DeviceCannot {
                    actual: (major, minor),
                    qualified,
                    explicit_request: false,
                }
            );
            assert!(!gate.is_on());
            let desc = gate.describe(var);
            assert!(desc.contains(&format!("sm_{major}{minor}")));
            assert!(desc.contains("sm_86"));
            assert!(
                !desc.contains("opt in"),
                "refusal line must not invite an override: {desc}"
            );
        }

        let qfail = resolve_graph_device_gate(None, Err("cuda error 999".to_owned()), qualified);
        assert!(!qfail.is_on());
        assert!(qfail.describe(var).contains("cuda error 999"));

        for off in ["0", "false", "off", "no"] {
            let gate = resolve_graph_device_gate(
                parse_graph_override(Some(off), ctx).unwrap(),
                Ok((8, 6)),
                qualified,
            );
            assert_eq!(gate, CudaGraphDeviceGate::EnvOff);
            assert!(!gate.is_on());
            assert!(!gate.is_explicit_on());
            assert!(gate.describe(var).contains(var));
        }

        // Explicit enable on the qualified capability preserves EnvOn.
        for on in ["1", "true", "on", " ON "] {
            let gate = resolve_graph_device_gate(
                parse_graph_override(Some(on), ctx).unwrap(),
                Ok((8, 6)),
                qualified,
            );
            assert_eq!(gate, CudaGraphDeviceGate::EnvOn);
            assert!(gate.is_on());
            assert!(gate.is_explicit_on());
            assert!(gate.describe(var).contains(var));
        }

        for bad in ["", "yes", "flase", "2"] {
            assert!(parse_graph_override(Some(bad), ctx).is_err());
        }
    }

    #[test]
    fn explicit_opt_in_cannot_bypass_unqualified_or_unqueryable_hardware() {
        let var = "FIFI_BOLT_DECODE_GRAPH";
        let qualified = (8, 6);

        let qfail = resolve_graph_device_gate(
            Some(true),
            Err("cudaDeviceGetAttribute failed".to_owned()),
            qualified,
        );
        assert!(matches!(qfail, CudaGraphDeviceGate::QueryFailed(_)));
        assert!(!qfail.is_on());
        assert!(!qfail.is_explicit_on());
        assert!(
            qfail
                .describe(var)
                .contains("cudaDeviceGetAttribute failed")
        );

        for (major, minor) in [(6, 1), (7, 5), (8, 0), (8, 9), (9, 0)] {
            let refused = resolve_graph_device_gate(Some(true), Ok((major, minor)), qualified);
            assert_eq!(
                refused,
                CudaGraphDeviceGate::DeviceCannot {
                    actual: (major, minor),
                    qualified,
                    explicit_request: true,
                }
            );
            assert!(!refused.is_on());
            assert!(!refused.is_explicit_on());
            let desc = refused.describe(var);
            assert!(desc.contains(var));
            assert!(desc.contains(&format!("sm_{major}{minor}")));
            assert!(desc.contains("sm_86"));
        }

        // Explicit disable on query failure still resolves cleanly to EnvOff (never enabled).
        let qfail_off = resolve_graph_device_gate(
            Some(false),
            Err("cudaDeviceGetAttribute failed".to_owned()),
            qualified,
        );
        assert_eq!(qfail_off, CudaGraphDeviceGate::EnvOff);
        assert!(!qfail_off.is_on());
    }

    #[test]
    fn resolve_scoped_requires_explicit_enable_outside_auto_scope() {
        let var = "FIFI_BOLT_DECODE_GRAPH";
        let scope = "Bolt PLE geometry";
        let auto_on = CudaGraphDeviceGate::On(8, 6);
        assert_eq!(
            auto_on.resolve_scoped(var, true, scope),
            (true, auto_on.describe(var))
        );
        let (scoped_on, scoped_msg) = auto_on.resolve_scoped(var, false, scope);
        assert!(!scoped_on);
        assert!(scoped_msg.contains(scope));
        assert!(scoped_msg.contains(var));

        let env_on = CudaGraphDeviceGate::EnvOn;
        assert_eq!(
            env_on.resolve_scoped(var, true, scope),
            (true, env_on.describe(var))
        );
        let (explicit_on, explicit_msg) = env_on.resolve_scoped(var, false, scope);
        assert!(explicit_on);
        assert!(explicit_msg.contains(var));

        let off = CudaGraphDeviceGate::EnvOff;
        for eligible in [false, true] {
            assert_eq!(
                off.resolve_scoped(var, eligible, scope),
                (false, off.describe(var))
            );
        }

        for gate in [
            CudaGraphDeviceGate::DeviceCannot {
                actual: (8, 9),
                qualified: (8, 6),
                explicit_request: false,
            },
            CudaGraphDeviceGate::DeviceCannot {
                actual: (8, 9),
                qualified: (8, 6),
                explicit_request: true,
            },
            CudaGraphDeviceGate::QueryFailed("query failed".to_owned()),
        ] {
            for eligible in [false, true] {
                let (on, msg) = gate.resolve_scoped(var, eligible, scope);
                assert!(!on);
                assert_eq!(msg, gate.describe(var));
                assert!(!msg.contains("opt in"));
            }
        }
    }
}
