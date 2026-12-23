//! Safe CUDA kernels for Linux hosts with an NVIDIA GPU.
//!
//! The parent module declares this module under
//! `#[cfg(all(feature = "native-cuda", target_os = "linux"))]`, the same gate
//! that `build.rs` and `tests/cuda_smoke.rs` use. The smoke operations are the
//! device count and an f32 vector add. Raw native calls live in `native` and its
//! child modules, the only Rust files here that contain `unsafe` or `extern "C"`.
//!
//! Failure rule: `cudaErrorMemoryAllocation` at the allocate stage is a `MemoryPlan` error on
//! successful cleanup. A failed smoke free is terminal, even after an allocation OOM. A host with
//! no device returns a non-terminal `Backend` error from kernel calls. Every other native failure,
//! including the allocation status at a later stage, is `Backend` and terminal for the process. The
//! reason is that a CUDA context may be poisoned and the failed call's completion is unknown. Later
//! calls then return `Backend` with the operation `execute` and make no native call.
//!
//! Operation names: `cuda initialize` names the runtime and device query. `cuda allocate`,
//! `cuda copy`, `cuda launch` and `cuda synchronize` name the stage of a device call that failed
//! first. `cuda adapter` names a failure inside the adapter itself (rejected argument, caught
//! C++ exception).
//!
//! `context` holds resident device memory and the tiled matmul. Each `CudaContext` holds one of two
//! process leases and stays on its creating thread. Every native call runs inside the process
//! dispatch guard of `guard`.
//!
//! Each `CudaContext` owns one activation workspace planned by
//! `arena::plan_arena`, so a linear call allocates no device memory.
//!
//! `context` also has non-blocking streams, timing-free events, a pinned result word, and the
//! launch-only `pack` and `matmul` entries on a stream. `native/resident.rs` holds their raw calls.
//! Nothing outside the tests calls them until the resident decode step. That step also takes the
//! arena planner (`plan_arena`) and the `xf` size rule (`xf_bytes`) re-exported here.
//!
//! `context` also has `allocate` and the stream-ordered ranged reads and writes of a buffer. It
//! also provides a generic `DeviceArena` with checked views and the `ArenaHold` that keeps the
//! workspace from replacement under a graph. The caller sizes the workspace with an `Admission`.
//! The model's numbers are not here.
//!
//! `context` also has the capture window, executable graphs (`GraphExec`), the refusal of every
//! non-capturable call inside a window and deferred drops. `native/resident/graph.rs` holds the raw
//! calls. The operation name `cuda capture` names a capture refusal on the closed list. That list
//! holds the seven `cudaErrorStreamCapture*` statuses 900 to 906 and an allocation failure during
//! capture instantiation. Such a refusal leaves the stream clean and the backend usable. Every
//! other status stays terminal.
//!
//! `resident` holds the safe wrappers of the resident-decode kernels, one file per kernel. Its
//! doc says how to add one.

mod context;
pub mod device_gate;
#[cfg(all(test, feature = "cuda-fault-qualification"))]
mod fault;
mod gdn_mutants;
mod gdn_switch;
#[cfg(all(test, feature = "cuda-fault-qualification"))]
pub(crate) use fault::{
    assert_child_finishes as assert_cuda_fault_child_finishes, test_inject_unmapped_fault,
};
mod guard;
pub(crate) mod load_policy;
mod native;
pub(crate) mod peer;
pub(crate) mod peer_ring;
pub(crate) mod plan;
pub(crate) mod prefill;
pub(crate) mod resident;
pub(crate) mod set_pool;
#[cfg(test)]
pub(crate) mod testkit;

/// The planner lives in [`crate::kernels::arena`]. This alias keeps the in-tree
/// `kernels::cuda::arena` paths of the resident step resolving, so the move touches no call site.
use crate::kernels::arena;

#[allow(
    unused_imports,
    reason = "experimental default-off CUDA VMM substrate staged for downstream KV and expert callers"
)]
pub(crate) use context::DeviceVmmBuffer;
#[cfg(all(test, feature = "native-cuda", target_os = "linux"))]
pub(crate) use context::allocation_probe;
pub(crate) use context::{
    Admission, ArenaBacking, BorrowedNativeWeight, BufferBacking, CHUNK_LIMIT, CardShard, CudaContext,
    DeviceBuffer, Growth, MemoryInfo, NativeBlocks, NativeWeight, Nvfp4WeightRange,
    PINNED_STAGE_LIMIT_BYTES, PinnedBuf, PinnedPingPong, PinnedUploader, QuantTensor, TiledWeight,
    WorkspaceShape, check_q5_0_scales, check_q6k_scales, check_q8_0_scales, drop_page_cache,
    host_register, host_unregister, live_device_bytes,
};
#[cfg_attr(
    not(test),
    expect(
        unused_imports,
        reason = "staged for the resident decode step, its first user"
    )
)]
pub(crate) use context::{
    ArenaHold, CapturePlan, Claim, CudaGraphDeviceGate, DeviceArena, DeviceEvent, DeviceRange,
    DeviceStream, ExpertBank, ExpertBankGeometry, GraphExec, L2AccessProperty, L2PersistGuard,
    Mailbox, MailboxPort, MatmulIo, PackCall, PinnedWord, Projection, TimingEvent, WordValue,
    graph_window_open, is_capture_refusal, parse_graph_override, require_apart, require_fit,
    resolve_graph_device_gate_env,
};
#[cfg(test)]
pub(crate) use context::{Nvfp4GroupedPlan, Nvfp4LaunchStatus, resolve_graph_device_gate};
pub(crate) use load_policy::{
    LoadMode, LoadPolicy, LoadRequirement, decide, evict_model, recover_files, retry_on_oom,
};
pub(crate) use {
    arena::{ArenaPlan, ArenaTensor, plan_arena},
    native::xf_bytes,
};

/// The expert-bank store's drop drains the device before unregistering its pinned pages. The native
/// tree stays private otherwise.
pub(crate) use native::device_synchronize;
/// The kernels' prefill status mask, re-exported for the family book. `status_error` maps it to
/// `prefill_chunk`, and its tests pin that mapping against this one const. The native tree stays
/// private. The mask is its public contract.
#[cfg_attr(
    not(test),
    expect(
        unused_imports,
        reason = "the book's tests read it today; the prefill driver will too"
    )
)]
pub(crate) use native::prefill::PREFILL_STATUS_BOUND_VIOLATION;

// The mamba step launch wrappers and the error mapper were removed with
// the decommissioned device-chain driver; the CUDA kernels themselves
// remain in native/mamba_step.cu.

/// The device gate and completion receipt helpers shared across crate unit tests and
/// `tests/cuda_smoke.rs`.
pub use device_gate::{
    DeviceGateReceipt, device_present, format_device_gate_receipt, record_device_test_passed,
};
#[cfg(test)]
pub(crate) use testkit::{lane_mix, lane_norm};

use std::ffi::c_int;
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU64, Ordering};

use crate::EngError;

/// Opt-in environment switch (`0` or `1`, default `0`) enabling CUDA blocking host
/// synchronization (`cudaDeviceScheduleBlockingSync` before primary context init and
/// `cudaEventBlockingSync` on host-synchronized events).
pub(crate) const BLOCKING_SYNC_VAR: &str = "FIFI_CUDA_BLOCKING_SYNC";

/// `cudaDeviceScheduleMask` and schedule mode values from `driver_types.h`.
const CUDA_DEVICE_SCHEDULE_MASK: u32 = 0x07;
const CUDA_DEVICE_SCHEDULE_AUTO: u32 = 0x00;
const CUDA_DEVICE_SCHEDULE_SPIN: u32 = 0x01;
const CUDA_DEVICE_SCHEDULE_YIELD: u32 = 0x02;
const CUDA_DEVICE_SCHEDULE_BLOCKING_SYNC: u32 = 0x04;

static BLOCKING_SYNC_ENABLED: AtomicBool = AtomicBool::new(false);
static BLOCKING_SYNC_CONFIGURED_DEVICES: AtomicU64 = AtomicU64::new(0);

/// Parses [`BLOCKING_SYNC_VAR`]. Unset or `"0"` keeps default CUDA scheduling. `"1"` opts into
/// blocking host synchronization. The parser rejects any other value with `BadRequest`. The
/// process-wide kernel switches change the numbers a decode row or a prefill chunk computes. In
/// words, those switches are the exact transcendental kernels, the rounded `q8_1` sums and the
/// decode projections that skip `q8_1`. They name a state kept outside the process, so a process
/// that computes otherwise never reads one. This function returns the shared CPU-side
/// activation quantization policy matching CUDA's active `block_q8_1` writer. It returns
/// `RoundedFp16Scale` by default (`FIFI_CUDA_Q8_1_ROUNDED=1` / unset) and `LegacyFp32Scale`
/// under rollback (`FIFI_CUDA_Q8_1_ROUNDED=0`).
pub(crate) fn q8_quant_policy() -> crate::kernels::expert_cpu_q8g::Q8QuantPolicy {
    if native::resident::rounded_q8_1() {
        crate::kernels::expert_cpu_q8g::Q8QuantPolicy::RoundedFp16Scale
    } else {
        crate::kernels::expert_cpu_q8g::Q8QuantPolicy::LegacyFp32Scale
    }
}

pub(crate) fn numeric_switches() -> String {
    let suffix = "";
    #[cfg(all(test, feature = "cuda-arms-qualification"))]
    let suffix = if native::prefill::gemm_q::full_k_requested() {
        "; prefill gemm_q full K"
    } else {
        suffix
    };
    format!(
        "exact transcendentals {}; rounded q8_1 sums {}; prefill q5k gemm_q {}; prefill codebook gemm_q {}; decode dq roles [{}]{suffix}",
        native::resident::exact_transcendentals(),
        native::resident::rounded_q8_1(),
        prefill::gemm_q::q5k_prefill_enabled(),
        prefill::gemm_q::codebook_prefill_enabled(),
        resident::matvec_dq::decode_dq_roles().join(","),
    )
}

pub(crate) fn parse_blocking_sync_env(raw: Option<&str>) -> Result<bool, EngError> {
    match raw {
        None | Some("0") => Ok(false),
        Some("1") => Ok(true),
        Some(other) => Err(EngError::BadRequest(format!(
            "{BLOCKING_SYNC_VAR} must be '0' or '1', got '{other}'"
        ))),
    }
}

/// Human-readable name of the CUDA device schedule bits in `cudaGetDeviceFlags`.
pub(crate) fn schedule_flag_label(flags: u32) -> &'static str {
    match flags & CUDA_DEVICE_SCHEDULE_MASK {
        CUDA_DEVICE_SCHEDULE_AUTO => "auto",
        CUDA_DEVICE_SCHEDULE_SPIN => "spin",
        CUDA_DEVICE_SCHEDULE_YIELD => "yield",
        CUDA_DEVICE_SCHEDULE_BLOCKING_SYNC => "blocking_sync",
        _ => "unknown",
    }
}

/// Whether blocking host synchronization has been activated for this process.
pub(crate) fn blocking_sync_enabled() -> bool {
    BLOCKING_SYNC_ENABLED.load(Ordering::Acquire)
}

fn read_blocking_sync_env() -> Result<bool, EngError> {
    match std::env::var(BLOCKING_SYNC_VAR) {
        Ok(value) => parse_blocking_sync_env(Some(&value)),
        Err(std::env::VarError::NotPresent) => Ok(false),
        Err(std::env::VarError::NotUnicode(_)) => Err(EngError::BadRequest(format!(
            "{BLOCKING_SYNC_VAR} must be valid UTF-8 ('0' or '1')"
        ))),
    }
}

/// Checks [`BLOCKING_SYNC_VAR`]. For value `"1"`, it requests `cudaDeviceScheduleBlockingSync` on
/// every visible CUDA device before any primary context initializes.
///
/// For unset or `"0"`, it leaves CUDA completely untouched so default behavior stays unchanged.
pub(crate) fn configure_blocking_sync_from_env() -> Result<(), EngError> {
    let enabled = read_blocking_sync_env()?;
    BLOCKING_SYNC_ENABLED.store(enabled, Ordering::Release);
    if !enabled {
        return Ok(());
    }
    let count = device_count()?;
    for device in 0..count {
        let Ok(ordinal) = c_int::try_from(device) else {
            break;
        };
        let (applied, flags) = apply_blocking_sync_to_device(ordinal)?;
        eprintln!(
            "cuda: {BLOCKING_SYNC_VAR}=1 device {ordinal} applied={applied} flags=0x{flags:02x} schedule={}",
            schedule_flag_label(flags)
        );
    }
    Ok(())
}

/// Ensures [`BLOCKING_SYNC_VAR`] is applied to `device` before `CudaContext::build_on` initializes
/// its primary context. The call is idempotent after application per device ordinal.
pub(super) fn ensure_blocking_sync_for_device(device: c_int) -> Result<(), EngError> {
    let enabled = read_blocking_sync_env()?;
    BLOCKING_SYNC_ENABLED.store(enabled, Ordering::Release);
    if !enabled {
        return Ok(());
    }
    ensure_usable(&TERMINAL)?;
    if let Ok(bit_idx) = u32::try_from(device)
        && bit_idx < 64
        && (BLOCKING_SYNC_CONFIGURED_DEVICES.load(Ordering::Acquire) & (1u64 << bit_idx)) != 0
    {
        return Ok(());
    }
    let _ = apply_blocking_sync_to_device(device)?;
    Ok(())
}

fn apply_blocking_sync_to_device(device: c_int) -> Result<(bool, u32), EngError> {
    ensure_usable(&TERMINAL)?;
    let _dispatch = guard::DispatchGuard::enter(&TERMINAL);
    ensure_usable(&TERMINAL)?;
    let (applied, flags) = native::set_device_blocking_sync(device)
        .map_err(|status| native_error(&TERMINAL, count_operation(status), status))?;
    if applied
        && let Ok(bit_idx) = u32::try_from(device)
        && bit_idx < 64
    {
        BLOCKING_SYNC_CONFIGURED_DEVICES.fetch_or(1u64 << bit_idx, Ordering::AcqRel);
    }
    Ok((applied, flags))
}

const INITIALIZE_OPERATION: &str = "cuda initialize";
const MEMORY_INFO_OPERATION: &str = "cuda memory info";
const ALLOCATE_OPERATION: &str = "cuda allocate";
const COPY_OPERATION: &str = "cuda copy";
const LAUNCH_OPERATION: &str = "cuda launch";
const SYNCHRONIZE_OPERATION: &str = "cuda synchronize";
const STICKY_PRIOR_OPERATION: &str = "cuda sticky-prior";
const ADAPTER_OPERATION: &str = "cuda adapter";
const CAPTURE_OPERATION: &str = "cuda capture";
const EXECUTE_OPERATION: &str = "execute";

/// `cudaErrorMemoryAllocation` from `cuda_runtime_api.h`.
const CUDA_ERROR_MEMORY_ALLOCATION: c_int = 2;

static TERMINAL: AtomicBool = AtomicBool::new(false);

/// The CUDA status of the first native failure that latched [`TERMINAL`], kept so a
/// later device probe can tell a no-device latch from a real failure. [`NO_LATCHED_STATUS`]
/// means the backend is usable or the latch carries no status (a panic-latch).
static TERMINAL_STATUS: AtomicI32 = AtomicI32::new(NO_LATCHED_STATUS);
const NO_LATCHED_STATUS: i32 = i32::MIN;

/// Clears the terminal latch and the lease slots before the next device test. Test-only: an assert
/// failure between native calls poisons the latch for the rest of the process. The first
/// `DeviceBuffer` drop during the unwind latches `TERMINAL`, and the lease stays reserved.
/// Thus every later device test fails at `CudaContext::new` with a failure it did not cause.
/// Serving code never calls this function. In serving code, the latch is load-bearing and stays set
/// for the process lifetime, exactly as before.
#[cfg(test)]
pub(crate) fn reset_terminal_latch_for_test() {
    TERMINAL.store(false, Ordering::Release);
    TERMINAL_STATUS.store(NO_LATCHED_STATUS, Ordering::Release);
    context::reset_lease_slots_for_test();
}

/// Returns the number of CUDA devices the runtime can use.
///
/// A host without a GPU returns `Ok(0)`. A host whose driver is missing, too
/// old for the runtime, or failing returns `EngError::Backend`.
pub fn device_count() -> Result<usize, EngError> {
    guarded_device_count(
        &TERMINAL,
        || guard::DispatchGuard::enter(&TERMINAL),
        native::device_count,
    )
}

fn guarded_device_count<'a>(
    terminal: &'a AtomicBool,
    enter: impl FnOnce() -> guard::DispatchGuard<'a>,
    query: impl FnOnce() -> Result<c_int, c_int>,
) -> Result<usize, EngError> {
    let _dispatch = enter();
    ensure_usable(terminal)?;
    let count =
        query().map_err(|status| native_error(terminal, count_operation(status), status))?;
    usable_device_count(count)
}

/// Whether the specified device shares memory with the host (a Jetson), from
/// `cudaDevAttrIntegrated`. Callers hold a context, so the device exists. A terminal backend
/// refuses the query like every other call.
pub(crate) fn device_is_integrated_on(device: usize) -> Result<bool, EngError> {
    ensure_usable(&TERMINAL)?;
    let _dispatch = guard::DispatchGuard::enter(&TERMINAL);
    ensure_usable(&TERMINAL)?;
    let ordinal = std::ffi::c_int::try_from(device).map_err(|_| {
        EngError::BadRequest(format!("cuda device ordinal {device} overflows c_int"))
    })?;
    context::select_device(ordinal)?;
    native::device_info::device_integrated()
        .map_err(|status| native_error(&TERMINAL, count_operation(status), status))
}

/// Whether the first device shares memory with the host (a Jetson), from `cudaDevAttrIntegrated`.
/// Callers hold a context, so a device exists. A terminal backend refuses the query like every
/// other call.
pub(crate) fn device_is_integrated() -> Result<bool, EngError> {
    device_is_integrated_on(0)
}

/// Whether the first CUDA device is a discrete (`!integrated`) Ampere-or-newer (`sm_80+`) GPU.
pub(crate) fn device_is_discrete_ampere_or_newer() -> Result<bool, EngError> {
    ensure_usable(&TERMINAL)?;
    let _dispatch = guard::DispatchGuard::enter(&TERMINAL);
    ensure_usable(&TERMINAL)?;
    context::select_device(0)?;
    let integrated = native::device_info::device_integrated()
        .map_err(|status| native_error(&TERMINAL, count_operation(status), status))?;
    if integrated {
        return Ok(false);
    }
    let attrs = native::device_info::device_attributes()
        .map_err(|status| native_error(&TERMINAL, count_operation(status), status))?;
    Ok(attrs.compute_capability.0 >= 8)
}

/// Non-latching compute capability query for device 0, used by configuration disclosure
/// (`GET /v1/system` effective settings) without acquiring an adapter lease.
pub(crate) fn first_device_compute_capability() -> Option<(u32, u32)> {
    native::device_info::device_attributes()
        .ok()
        .map(|attrs| attrs.compute_capability)
}

/// Free and total bytes of the first device, from `cudaMemGetInfo`, for short-lived diagnostic
/// processes (`fifisrv doctor` / `check`). Like every query here, a native failure latches the
/// backend terminal for the rest of the process. Thus a serving process must never call this
/// function. It reads memory through its context instead (`context::Context::memory_info`).
pub(crate) fn memory_info_first_device() -> Result<(usize, usize), EngError> {
    ensure_usable(&TERMINAL)?;
    let _dispatch = guard::DispatchGuard::enter(&TERMINAL);
    ensure_usable(&TERMINAL)?;
    context::select_device(0)?;
    native::memory_info()
        .map_err(|status| native_error(&TERMINAL, memory_info_operation(status), status))
}

/// Adds two `f32` slices element by element on the first CUDA device.
///
/// Returns `EngError::BadRequest` for differing lengths. Empty inputs return an empty vector
/// and skip the device call. Returns `EngError::MemoryPlan` for a host or device that cannot hold
/// the buffers. Returns `EngError::Backend` for a missing or failing device.
pub fn vector_add_f32(lhs: &[f32], rhs: &[f32]) -> Result<Vec<f32>, EngError> {
    if lhs.len() != rhs.len() {
        return Err(EngError::BadRequest(format!(
            "vector add lengths differ: {} and {}",
            lhs.len(),
            rhs.len()
        )));
    }
    if lhs.is_empty() {
        return Ok(Vec::new());
    }
    require_device(device_count()?)?;
    let mut out = Vec::new();
    out.try_reserve_exact(lhs.len()).map_err(|error| {
        EngError::MemoryPlan(format!(
            "{ALLOCATE_OPERATION}: host output of {} floats: {error}",
            lhs.len()
        ))
    })?;
    // The zero fill is host work a later change can avoid with an
    // uninitialized buffer. It keeps this smoke path free of extra unsafe.
    out.resize(lhs.len(), 0.0);
    let _dispatch = guard::DispatchGuard::enter(&TERMINAL);
    ensure_usable(&TERMINAL)?;
    context::select_device(0)?;
    native::vector_add_f32(lhs, rhs, &mut out)
        .map_err(|failure| smoke_error(&TERMINAL, failure))?;
    Ok(out)
}

/// Keeps cleanup failure terminal even with a recoverable first allocation OOM.
fn smoke_error(terminal: &AtomicBool, error: native::SmokeFailure) -> EngError {
    let failure = error.failure;
    let operation = stage_operation(failure.stage);
    if error.cleanup_status == native::STATUS_OK {
        return native_error(terminal, operation, failure.status);
    }
    terminal.store(true, Ordering::Release);
    EngError::Backend {
        operation,
        message: format!(
            "{} (status {}). Cleanup free failed: {} (status {})",
            native::status_message(failure.status),
            failure.status,
            native::status_message(error.cleanup_status),
            error.cleanup_status
        ),
    }
}

/// Names the failed stage of a device call. Adapter-level failures report no
/// stage.
fn stage_operation(stage: c_int) -> &'static str {
    match stage {
        native::STAGE_ALLOCATE => ALLOCATE_OPERATION,
        native::STAGE_COPY => COPY_OPERATION,
        native::STAGE_LAUNCH => LAUNCH_OPERATION,
        native::STAGE_SYNCHRONIZE => SYNCHRONIZE_OPERATION,
        native::STAGE_STICKY_PRIOR => STICKY_PRIOR_OPERATION,
        native::resident::graph::STAGE_CAPTURE => CAPTURE_OPERATION,
        _ => ADAPTER_OPERATION,
    }
}

/// Names a failed device query. Negative statuses come from the adapter, the
/// others from the runtime.
fn count_operation(status: c_int) -> &'static str {
    if status < 0 {
        ADAPTER_OPERATION
    } else {
        INITIALIZE_OPERATION
    }
}

/// Names a failed free-memory query: negative statuses come from the adapter,
/// the others from `cudaMemGetInfo`.
fn memory_info_operation(status: c_int) -> &'static str {
    if status < 0 {
        ADAPTER_OPERATION
    } else {
        MEMORY_INFO_OPERATION
    }
}

/// Converts the native count. The adapter never returns a negative count, so a
/// negative value means the runtime misbehaved and must not reach `usize`.
fn usable_device_count(count: c_int) -> Result<usize, EngError> {
    usize::try_from(count).map_err(|_| EngError::Backend {
        operation: INITIALIZE_OPERATION,
        message: format!("runtime reported negative device count {count}"),
    })
}

/// Stops before any kernel launch with no device present. The error is not terminal, because the
/// runtime itself reported no failure.
fn require_device(count: usize) -> Result<(), EngError> {
    if count == 0 {
        return Err(EngError::Backend {
            operation: INITIALIZE_OPERATION,
            message: "no CUDA device".to_owned(),
        });
    }
    Ok(())
}

fn terminal_refusal() -> EngError {
    EngError::Backend {
        operation: EXECUTE_OPERATION,
        message: "CUDA backend is terminal after an earlier native failure".to_owned(),
    }
}

fn ensure_usable(terminal: &AtomicBool) -> Result<(), EngError> {
    if terminal.load(Ordering::Acquire) {
        return Err(terminal_refusal());
    }
    Ok(())
}

/// Maps a native status to its error variant and latches terminal failures.
fn native_error(terminal: &AtomicBool, operation: &'static str, status: c_int) -> EngError {
    let message = format!("{} (status {status})", native::status_message(status));
    if operation == ALLOCATE_OPERATION && status == CUDA_ERROR_MEMORY_ALLOCATION {
        return EngError::MemoryPlan(format!("{operation}: {message}"));
    }
    if operation == CAPTURE_OPERATION && is_capture_status(status) {
        return EngError::Backend { operation, message };
    }
    // Keep the first failure's status with the global latch so a later probe can
    // classify a no-device latch (35/100) as Skip. Only the global TERMINAL carries a
    // cause; the local unit-test flags latch alone.
    latch_terminal(
        terminal,
        std::ptr::eq(terminal, &TERMINAL).then_some(&TERMINAL_STATUS),
        status,
    );
    EngError::Backend { operation, message }
}

/// Latches `terminal` on its first false-to-true transition. With `status_store` provided, it also
/// records that first cause there. Returns whether this call won the transition. Later callers
/// never overwrite the recorded cause.
fn latch_terminal(terminal: &AtomicBool, status_store: Option<&AtomicI32>, status: c_int) -> bool {
    let first = terminal
        .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
        .is_ok();
    if let Some(store) = status_store.filter(|_| first) {
        store.store(status, Ordering::Release);
    }
    first
}

/// Maps a native failure of a pure diagnostic query (the tuner's device-attributes read) to an
/// error WITHOUT latching the backend terminal. Exotic-but-supported callers (a multi-GPU slice, a
/// Jetson iGPU without a PCI bus, an old driver) must not turn a diagnostic into a refused startup.
/// A latched terminal fails every later `ensure_usable`.
// The production caller is the tuner line in the next commit; the tests
// here exercise only the native adapter below it.
#[allow(dead_code)]
fn diagnostic_backend_error(operation: &'static str, status: c_int) -> EngError {
    EngError::Backend {
        operation,
        message: format!("{} (status {status})", native::status_message(status)),
    }
}

/// The CUDA status of the first native failure that latched the global backend terminal. Returns
/// `None` for a usable backend or a latch with no status (a panic-latch). A device probe reads it
/// to classify an already-terminal backend like its first probe.
pub(crate) fn latched_status() -> Option<i32> {
    let status = TERMINAL_STATUS.load(Ordering::Acquire);
    (status != NO_LATCHED_STATUS).then_some(status)
}

/// The seven `cudaErrorStreamCapture*` statuses. The one definition
/// of the closed list: [`is_capture_status`] and the capture window both use it.
const CAPTURE_STATUSES: std::ops::RangeInclusive<c_int> = 900..=906;

/// The closed list of capture statuses that do not latch the backend: [`CAPTURE_STATUSES`], and an
/// allocation failure at the capture stage (instantiate).
fn is_capture_status(status: c_int) -> bool {
    CAPTURE_STATUSES.contains(&status) || status == CUDA_ERROR_MEMORY_ALLOCATION
}

/// Multiplies `factors` with overflow checking and returns `err()` on overflow.
pub(in crate::kernels::cuda) fn checked_product(
    factors: &[usize],
    err: impl FnOnce() -> EngError,
) -> Result<usize, EngError> {
    factors
        .iter()
        .try_fold(1usize, |acc, &f| acc.checked_mul(f))
        .ok_or_else(err)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_failed_diagnostic_query_leaves_the_backend_usable() {
        let error = diagnostic_backend_error("device attributes", 1);
        match error {
            EngError::Backend { operation, .. } => assert_eq!(operation, "device attributes"),
            other => panic!("expected a Backend error, got {other:?}"),
        }
        // The diagnostic must not touch the global terminal latch: a
        // start that logs hardware facts keeps serving after a refusal.
        assert!(!TERMINAL.load(Ordering::Acquire));
        assert_eq!(TERMINAL_STATUS.load(Ordering::Acquire), NO_LATCHED_STATUS);
    }

    #[test]
    fn the_latch_records_only_the_first_status_of_the_global_backend() {
        let terminal = AtomicBool::new(false);
        let status = AtomicI32::new(NO_LATCHED_STATUS);
        // 35 is cudaErrorInsufficientDriver: the no-device latch a probe must
        // classify as Skip.
        assert!(latch_terminal(&terminal, Some(&status), 35));
        assert_eq!(status.load(Ordering::Acquire), 35);
        // A later failure never overwrites the first recorded cause.
        assert!(!latch_terminal(&terminal, Some(&status), 999));
        assert_eq!(status.load(Ordering::Acquire), 35);
        // A local test flag latches without recording anything.
        let local = AtomicBool::new(false);
        assert!(latch_terminal(&local, None, 100));
    }

    #[test]
    fn terminal_device_query_does_not_call_native() {
        let terminal = AtomicBool::new(true);
        let queried = std::cell::Cell::new(false);
        let error = guarded_device_count(
            &terminal,
            || guard::DispatchGuard::enter(&terminal),
            || {
                queried.set(true);
                Ok(1)
            },
        )
        .expect_err("a terminal query must be refused");
        assert!(matches!(
            error,
            EngError::Backend {
                operation: EXECUTE_OPERATION,
                ..
            }
        ));
        assert!(!queried.get());
    }

    #[test]
    fn device_query_rechecks_terminal_after_waiting_for_dispatch() {
        let terminal = AtomicBool::new(false);
        let queried = std::sync::atomic::AtomicUsize::new(0);
        let (entered_tx, entered_rx) = std::sync::mpsc::channel();
        let dispatch = guard::DispatchGuard::enter(&terminal);
        let (entered, result) = std::thread::scope(|scope| {
            let terminal_ref = &terminal;
            let queried_ref = &queried;
            let worker = scope.spawn(move || {
                guarded_device_count(
                    terminal_ref,
                    move || {
                        entered_tx.send(()).expect("notify dispatch attempt");
                        guard::DispatchGuard::enter(terminal_ref)
                    },
                    || {
                        queried_ref.fetch_add(1, Ordering::Relaxed);
                        Ok(1)
                    },
                )
            });
            let entered = entered_rx
                .recv_timeout(std::time::Duration::from_secs(5))
                .is_ok();
            terminal.store(true, Ordering::Release);
            drop(dispatch);
            (entered, worker.join())
        });
        assert!(entered, "the query must attempt dispatch acquisition");
        let error = result
            .expect("query worker must not panic")
            .expect_err("terminal state must be checked after dispatch acquisition");
        assert!(matches!(
            error,
            EngError::Backend {
                operation: EXECUTE_OPERATION,
                ..
            }
        ));
        assert_eq!(queried.load(Ordering::Relaxed), 0);
    }

    #[test]
    fn device_query_failure_latches_local_terminal_state() {
        let terminal = AtomicBool::new(false);
        let error = guarded_device_count(
            &terminal,
            || guard::DispatchGuard::enter(&terminal),
            || Err(999),
        )
        .expect_err("a failed query must return its error");
        assert!(matches!(
            error,
            EngError::Backend {
                operation: INITIALIZE_OPERATION,
                ..
            }
        ));
        assert!(terminal.load(Ordering::Acquire));
    }

    #[test]
    fn non_negative_device_count_passes_through() {
        assert_eq!(usable_device_count(2).expect("two devices"), 2);
    }

    #[test]
    fn negative_device_count_is_a_backend_error() {
        let error = usable_device_count(-1).expect_err("negative count must fail");
        assert_eq!(
            error,
            EngError::Backend {
                operation: INITIALIZE_OPERATION,
                message: "runtime reported negative device count -1".to_owned(),
            }
        );
    }

    #[test]
    fn zero_devices_fail_before_any_kernel_launch() {
        let error = require_device(0).expect_err("zero devices must fail");
        assert_eq!(
            error,
            EngError::Backend {
                operation: INITIALIZE_OPERATION,
                message: "no CUDA device".to_owned(),
            }
        );
        require_device(1).expect("one device is enough");
    }

    #[test]
    fn stages_map_to_operation_names() {
        assert_eq!(stage_operation(native::STAGE_ALLOCATE), "cuda allocate");
        assert_eq!(stage_operation(native::STAGE_COPY), "cuda copy");
        assert_eq!(stage_operation(native::STAGE_LAUNCH), "cuda launch");
        assert_eq!(
            stage_operation(native::STAGE_SYNCHRONIZE),
            "cuda synchronize"
        );
        assert_eq!(
            stage_operation(native::STAGE_STICKY_PRIOR),
            "cuda sticky-prior"
        );
        assert_eq!(stage_operation(native::STAGE_NONE), "cuda adapter");
        assert_eq!(stage_operation(99), "cuda adapter");
    }

    /// A pending non-sticky error from an earlier call is reported and
    /// consumed at the next ABI entry, and the entry then succeeds normally:
    /// a one-shot status nobody read must not fail later work.
    #[test]
    #[ignore = "needs a CUDA device; run by name with the device suites"]
    fn sticky_prior_entry_reports_the_pending_error() {
        if !testkit::device_present("sticky_prior_entry_reports_the_pending_error") {
            return;
        }
        let planted = native::test_plant_sticky();
        assert_ne!(
            planted,
            native::STATUS_OK,
            "the planter must fail, got {planted}"
        );
        let before = native::sticky_prior_reports();
        let buffer = [0u8; 4096];
        host_register(&buffer)
            .expect("a non-sticky pending error is consumed and reported, not failed on");
        assert_eq!(
            native::sticky_prior_reports(),
            before + 1,
            "the entry must have reported and consumed the planted error"
        );
        host_unregister(&buffer).expect("the registration must release");
    }

    /// After a report the slot is clean, so a following entry sees no pending
    /// error and does not report again. A sticky (context-corrupting) error
    /// cannot be planted from host code without breaking the context, so the
    /// failing side of the rule is covered by the fault-qualification suites.
    #[test]
    #[ignore = "needs a CUDA device; run by name with the device suites"]
    fn sticky_prior_report_consumes_the_pending_error() {
        if !testkit::device_present("sticky_prior_report_consumes_the_pending_error") {
            return;
        }
        let buffer = [0u8; 4096];
        native::test_plant_sticky();
        let before = native::sticky_prior_reports();
        host_register(&buffer)
            .expect("the non-sticky pending error is consumed, so the entry succeeds");
        assert_eq!(native::sticky_prior_reports(), before + 1);
        host_unregister(&buffer).expect("the successful registration must release");
        let clean = native::sticky_prior_reports();
        host_register(&buffer).expect("a clean slot must not disturb the entry");
        assert_eq!(
            native::sticky_prior_reports(),
            clean,
            "a clean slot must not be reported"
        );
        host_unregister(&buffer).expect("the successful registration must release");
    }

    /// The setup entries that used to pre-clear the slot silently report the
    /// same way now; host_unregister is one of the converted entries.
    #[test]
    #[ignore = "needs a CUDA device; run by name with the device suites"]
    fn sticky_prior_setup_entry_reports_the_pending_error() {
        if !testkit::device_present("sticky_prior_setup_entry_reports_the_pending_error") {
            return;
        }
        let buffer = [0u8; 4096];
        host_register(&buffer).expect("the registration must take before the plant");
        let planted = native::test_plant_sticky();
        assert_ne!(
            planted,
            native::STATUS_OK,
            "the planter must fail, got {planted}"
        );
        let before = native::sticky_prior_reports();
        host_unregister(&buffer).expect("a non-sticky pending error is reported, not failed on");
        assert_eq!(
            native::sticky_prior_reports(),
            before + 1,
            "the converted setup entry must have reported the planted error"
        );
    }

    /// memory_info is a converted setup entry without an out_stage; the
    /// report goes to stderr only and the call still succeeds.
    #[test]
    #[ignore = "needs a CUDA device; run by name with the device suites"]
    fn sticky_prior_memory_info_reports_the_pending_error() {
        if !testkit::device_present("sticky_prior_memory_info_reports_the_pending_error") {
            return;
        }
        let planted = native::test_plant_sticky();
        assert_ne!(
            planted,
            native::STATUS_OK,
            "the planter must fail, got {planted}"
        );
        let before = native::sticky_prior_reports();
        native::memory_info().expect("a non-sticky pending error is reported, not failed on");
        assert_eq!(native::sticky_prior_reports(), before + 1);
    }

    #[test]
    fn device_query_failures_name_their_source() {
        assert_eq!(
            count_operation(native::STATUS_INVALID_ARGUMENT),
            "cuda adapter"
        );
        assert_eq!(count_operation(-2), "cuda adapter");
        assert_eq!(count_operation(35), "cuda initialize");
    }

    #[test]
    fn memory_info_failures_have_their_own_operation() {
        assert_eq!(
            memory_info_operation(native::STATUS_INVALID_ARGUMENT),
            "cuda adapter"
        );
        assert_eq!(memory_info_operation(2), "cuda memory info");
        assert_eq!(memory_info_operation(35), "cuda memory info");
    }

    #[test]
    fn native_failure_is_terminal_backend_error() {
        let terminal = AtomicBool::new(false);
        let error = native_error(&terminal, LAUNCH_OPERATION, native::STATUS_INVALID_ARGUMENT);
        assert_eq!(
            error,
            EngError::Backend {
                operation: LAUNCH_OPERATION,
                message: "invalid argument (status -1)".to_owned(),
            }
        );
        assert!(terminal.load(Ordering::Acquire));
        assert_eq!(
            ensure_usable(&terminal).expect_err("terminal backend refuses calls"),
            EngError::Backend {
                operation: EXECUTE_OPERATION,
                message: "CUDA backend is terminal after an earlier native failure".to_owned(),
            }
        );
    }

    #[test]
    fn device_allocation_failure_is_a_memory_plan_error() {
        let terminal = AtomicBool::new(false);
        let error = native_error(&terminal, ALLOCATE_OPERATION, CUDA_ERROR_MEMORY_ALLOCATION);
        let EngError::MemoryPlan(message) = error else {
            panic!("expected MemoryPlan, got {error:?}");
        };
        assert!(message.starts_with("cuda allocate: "), "{message}");
        assert!(message.ends_with("(status 2)"), "{message}");
        assert!(!terminal.load(Ordering::Acquire));
        ensure_usable(&terminal).expect("allocation failure is not terminal");
    }

    #[test]
    fn smoke_allocation_oom_with_successful_cleanup_remains_recoverable() {
        let terminal = AtomicBool::new(false);
        let error = smoke_error(
            &terminal,
            native::SmokeFailure {
                failure: native::DeviceFailure {
                    status: CUDA_ERROR_MEMORY_ALLOCATION,
                    stage: native::STAGE_ALLOCATE,
                },
                cleanup_status: native::STATUS_OK,
            },
        );
        assert!(matches!(error, EngError::MemoryPlan(_)), "{error:?}");
        assert!(!terminal.load(Ordering::Acquire));
        ensure_usable(&terminal).expect("successful cleanup permits allocation recovery");
    }

    #[test]
    fn smoke_allocation_oom_with_failed_cleanup_is_terminal() {
        for cleanup_status in [CUDA_ERROR_MEMORY_ALLOCATION, 999] {
            let terminal = AtomicBool::new(false);
            let error = smoke_error(
                &terminal,
                native::SmokeFailure {
                    failure: native::DeviceFailure {
                        status: CUDA_ERROR_MEMORY_ALLOCATION,
                        stage: native::STAGE_ALLOCATE,
                    },
                    cleanup_status,
                },
            );
            let EngError::Backend { operation, message } = error else {
                panic!("cleanup failure must be Backend, got {error:?}");
            };
            assert_eq!(operation, ALLOCATE_OPERATION);
            assert!(
                message.contains("(status 2). Cleanup free failed: "),
                "{message}"
            );
            assert!(
                message.ends_with(&format!("(status {cleanup_status})")),
                "{message}"
            );
            assert!(terminal.load(Ordering::Acquire));
            assert!(ensure_usable(&terminal).is_err());
        }
    }

    #[test]
    fn smoke_cleanup_failure_preserves_the_first_copy_cause() {
        let terminal = AtomicBool::new(false);
        let error = smoke_error(
            &terminal,
            native::SmokeFailure {
                failure: native::DeviceFailure {
                    status: 1,
                    stage: native::STAGE_COPY,
                },
                cleanup_status: 999,
            },
        );
        let EngError::Backend { operation, message } = error else {
            panic!("cleanup failure must be Backend, got {error:?}");
        };
        assert_eq!(operation, COPY_OPERATION);
        assert!(
            message.contains("(status 1). Cleanup free failed: "),
            "{message}"
        );
        assert!(message.ends_with("(status 999)"), "{message}");
        assert!(terminal.load(Ordering::Acquire));
    }

    #[test]
    fn allocation_status_after_the_allocate_stage_is_terminal() {
        let terminal = AtomicBool::new(false);
        let error = native_error(&terminal, COPY_OPERATION, CUDA_ERROR_MEMORY_ALLOCATION);
        assert!(
            matches!(
                error,
                EngError::Backend {
                    operation: COPY_OPERATION,
                    ..
                }
            ),
            "{error:?}"
        );
        assert!(terminal.load(Ordering::Acquire));
    }

    #[test]
    fn the_test_reset_clears_the_global_latch_and_leases() {
        TERMINAL.store(true, Ordering::Release);
        TERMINAL_STATUS.store(35, Ordering::Release);
        // A poisoned process refuses every later context; the reset must
        // return the backend to its fresh state before the next device test.
        reset_terminal_latch_for_test();
        assert!(!TERMINAL.load(Ordering::Acquire));
        assert_eq!(TERMINAL_STATUS.load(Ordering::Acquire), NO_LATCHED_STATUS);
    }

    #[test]
    fn parse_blocking_sync_env_accepts_unset_zero_one_and_rejects_invalid() {
        assert!(!parse_blocking_sync_env(None).expect("unset"));
        assert!(!parse_blocking_sync_env(Some("0")).expect("zero"));
        assert!(parse_blocking_sync_env(Some("1")).expect("one"));
        for bad in ["", "true", "false", "yes", "2", "blocking"] {
            assert!(
                parse_blocking_sync_env(Some(bad)).is_err(),
                "expected invalid env '{bad}' to be rejected"
            );
        }
    }

    #[test]
    fn schedule_flag_label_masks_non_schedule_bits() {
        assert_eq!(schedule_flag_label(0x00), "auto");
        assert_eq!(schedule_flag_label(0x01), "spin");
        assert_eq!(schedule_flag_label(0x02), "yield");
        assert_eq!(schedule_flag_label(0x04), "blocking_sync");
        // High bits such as cudaDeviceMapHost (0x08) must not disturb schedule decoding.
        assert_eq!(schedule_flag_label(0x08 | 0x04), "blocking_sync");
        assert_eq!(schedule_flag_label(0x08), "auto");
    }

    #[test]
    fn blocking_event_create_record_and_synchronize_leaves_zero_leaks() {
        if !device_present("blocking_event_create_record_and_synchronize_leaves_zero_leaks") {
            return;
        }
        let outcome = (|| -> Result<(u32, context::OwnerCounts, context::OwnerCounts, usize, usize), EngError> {
            let ctx = CudaContext::new()?;
            let before_destroys = ctx.destroy_calls();
            // The live-owner counters belong to the whole process, so the claim is about this
            // test's own owners: one stream and one event more while they live, the baseline
            // again once they are gone.
            let base = ctx.live_owners();
            let flags = {
                let stream = ctx.stream()?;
                let event = ctx.blocking_event_for_test()?;
                assert_eq!(ctx.live_owners().streams, base.streams + 1);
                assert_eq!(ctx.live_owners().events, base.events + 1);
                stream.record(&event)?;
                event.synchronize()?;
                let _dispatch = guard::DispatchGuard::enter(&TERMINAL);
                ensure_usable(&TERMINAL)?;
                native::get_device_flags(0)
                    .map_err(|status| native_error(&TERMINAL, count_operation(status), status))?
            };
            let after_owners = ctx.live_owners();
            let after_destroys = ctx.destroy_calls();
            Ok((flags, after_owners, base, before_destroys, after_destroys))
        })();
        let (flags, after_owners, base, before_destroys, after_destroys) =
            outcome.expect("blocking event round-trip");
        assert_ne!(schedule_flag_label(flags), "unknown");
        assert_eq!(after_owners.streams, base.streams);
        assert_eq!(after_owners.events, base.events);
        assert!(after_destroys >= before_destroys + 2);
        assert!(!TERMINAL.load(Ordering::Acquire));
    }

    #[test]
    fn set_device_blocking_sync_on_active_context_does_not_latch_backend() {
        if !device_present("set_device_blocking_sync_on_active_context_does_not_latch_backend") {
            return;
        }
        let outcome = (|| -> Result<(bool, u32), EngError> {
            // Initialize an active primary context first so cudaSetDeviceFlags observes
            // cudaErrorSetOnActiveProcess if not already set.
            let ctx = CudaContext::new()?;
            let _stream = ctx.stream()?;
            let res = apply_blocking_sync_to_device(0)?;
            // Context must remain completely usable after the call (no terminal latch or sticky error).
            let event = ctx.blocking_event_for_test()?;
            _stream.record(&event)?;
            event.synchronize()?;
            Ok(res)
        })();
        let (_applied, flags) = outcome.expect("active-context set_device_blocking_sync");
        assert_ne!(schedule_flag_label(flags), "unknown");
        assert!(!TERMINAL.load(Ordering::Acquire));
    }
}
