//! The private native adapter over the MLX C interface.
//!
//! This module and its children hold all `unsafe` code of the MLX adapter. The public
//! `MlxKernels` in the parent module validates input, then calls the `Context` methods here.
//!
//! | File | Responsibility |
//! |---|---|
//! | `ffi.rs` | Foreign declarations and the empty array handle. |
//! | `guard.rs` | Dispatch lock, terminal-failure flag, error capture, and the adapter lease. |
//! | `handles.rs` | Owning wrappers for devices, streams, and arrays, and the resident storage. |
//! | `transfer.rs` | Import of host tensors, readback of resident tensors, and the blocking and asynchronous evaluation of resident graphs. |
//! | `host.rs` | Completed-host operations that return host bytes. |
//! | `resident_ops.rs` | Resident `qmm`, `mm`, the elementwise methods, `rms_norm`, `rope`, the gated delta kernel, the consuming `kv_append`, the prefix attention, and the fused 8-bit KV decode attention. |
//! | `q8_decode_attention.metal` | The two kernel bodies of the fused 8-bit KV decode attention, split at the pass marker and compiled per call by the shim. |
//! | `attention.rs` | The resident dense-attention caller. |
//! | `pages.rs` | Caller-owned host pages and their in-place import. |
//!
//! Failure policy. See "Native failure policy" in the kernels design and `guard.rs`.

#![allow(unsafe_code)]

use std::{marker::PhantomData, rc::Rc};

mod attention;
#[cfg(test)]
pub(crate) mod attn_dispatch;
/// The `mlx_compile` seam. It holds the compiled DeltaNet and device-routed MoE decode steps behind
/// `qwen36.compile`, plus the test-only gated-delta probe. It also holds the teardown clear of the
/// calling thread's MLX compile cache. That cache is thread-local. The per-adapter program registry
/// lives in `State`.
pub(crate) mod compile;
mod ffi;
mod guard;

pub(super) fn recommended_working_set_bytes() -> u64 {
    // The bridge queries the default Metal device without creating an MLX adapter.
    unsafe { ffi::mlx_recommended_working_set() as u64 }
}

/// The calling thread's native-dispatch count (the `Q36_WINDOW_TAPS` probe).
pub(crate) fn dispatch_count() -> u64 {
    guard::dispatch_count()
}

/// Zeroes the calling thread's native-dispatch count (the parity oracle's op-count asserts).
#[cfg(test)]
pub(crate) fn reset_dispatch_count() {
    guard::reset_dispatch_count()
}
mod handles;
mod host;
mod pages;
mod resident_ops;
pub(crate) use resident_ops::q8_flash_envelope;
mod transfer;

use crate::{
    EngError,
    tensor::{Dtype, ExecutionTensor, OwnerKey},
};
use guard::{
    DispatchGuard, Lease, clear_message, has_failed, install_error_handler, mark_failed, next_owner,
};
use handles::{Device, RetireCore, Stream};

pub(crate) use handles::Resident;
pub use pages::HostPages;

/// Reads only a CPU counter, including after the process-wide native owner becomes terminal.
#[cfg(all(test, feature = "native-fault-qualification"))]
pub(crate) fn compiled_delta_rows_cleanup_count() -> u64 {
    unsafe { ffi::mlx_compile_delta_rows_cleanup_count() }
}

/// Per-operation-label build counts from `produce` (test builds only). The label-map
/// instrumentation exists for the qualification label report.
#[cfg(all(test, feature = "native-fault-qualification"))]
pub(crate) fn resident_ops_labels() -> Vec<(&'static str, u64)> {
    let counts = resident_ops::operation_label_counts();
    let counts = counts.lock().unwrap_or_else(|p| p.into_inner());
    counts.iter().map(|(k, v)| (*k, *v)).collect()
}

#[cfg(all(test, feature = "native-fault-qualification"))]
pub(crate) fn flint_layer_probe_body_entries() -> u64 {
    unsafe { ffi::mlx_compile_flint_layer_body_entries() }
}

/// Body-entry count of the compiled Flint decode tail: MLX runs the body only while tracing,
/// so steady cache-hit replays leave it unchanged. The flag-routing and bitwise tests read it
/// to prove the compiled arm replays from the cache (the Qwen-B1 re-trace failure mode).
#[cfg(test)]
pub(crate) fn flint_tail_body_entries() -> u64 {
    unsafe { ffi::mlx_compile_flint_tail_body_entries() }
}

pub(super) fn float_flash_staging_bytes(dtype: Dtype, d: u32) -> u64 {
    // BK=16, LD=D+8: K keeps the input dtype, while FLOAT V staging is F32.
    16 * (u64::from(d) + 8) * (dtype.byte_width() + 4)
}

/// The adapter state behind one `Context`.
///
/// Field order is drop order. The retire core drops first, so retired arrays free before the stream
/// and the device. Pending work drops next, and the lease drops after the stream and the device. At
/// most one pending field holds work, because each method tests readiness first.
struct State {
    retire: Rc<RetireCore>,
    pending_host: Option<host::HostWork>,
    pending_import: Option<transfer::PendingImport>,
    pending_imports: Option<Vec<transfer::PendingImport>>,
    pending_attention: Option<attention::PendingAttention>,
    stream: Stream,
    _device: Device,
    /// Held only for drop order: the adapter slot outlives the stream and the device.
    _lease: Rc<Lease>,
    owner: OwnerKey,
    /// Whether the resident float operations take BF16 operands. `false` until
    /// `Context::allow_bf16` sets it, so a caller that never calls it rejects BF16 exactly as before.
    allow_bf16: bool,
    max_threadgroup_memory: u64,
    /// The compiled-program registry of THIS adapter context. The MLX compile cache is thread-local
    /// and dies with its thread, so the registry lives and dies with the adapter. The compile seam
    /// admits every cache key here before any native call. A sixth distinct key of one adapter is a
    /// non-terminal `BadRequest`.
    programs: crate::kernels::compile_key::ProgramRegistry,
}

impl State {
    fn accepts_float(&self, dtype: Dtype) -> bool {
        dtype == Dtype::F32 || (dtype == Dtype::Bf16 && self.allow_bf16)
    }

    /// Wraps an output as a resident tensor that holds this adapter's retire core, which holds the lease.
    ///
    /// The output can still be lazy. `readback` evaluates it.
    fn resident(
        &self,
        array: handles::Array,
        dtype: Dtype,
        shape: Vec<u32>,
        byte_len: u64,
    ) -> ExecutionTensor {
        ExecutionTensor::new(Resident::new(
            array,
            dtype,
            shape,
            byte_len,
            self.owner,
            &self.retire,
        ))
    }
}

/// The contexts alive on this thread. The per-thread kernel choice in the native layer outlives
/// no thread's last context, and never a context that is still running.
mod live_contexts {
    use std::cell::Cell;

    thread_local! {
        static LIVE: Cell<usize> = const { Cell::new(0) };
    }

    pub(super) fn enter() {
        LIVE.with(|live| live.set(live.get() + 1));
    }

    /// Records one context gone. Returns true for the last context of the thread.
    pub(super) fn leave() -> bool {
        LIVE.with(|live| {
            let left = live.get().saturating_sub(1);
            live.set(left);
            left == 0
        })
    }
}

pub(super) struct Context {
    state: Option<State>,
    _thread: PhantomData<Rc<()>>,
}

impl Context {
    pub(super) fn owner_key(&self) -> OwnerKey {
        self.state.as_ref().unwrap().owner
    }

    #[cfg(feature = "native-fault-qualification")]
    pub(super) fn qualification_sync_count(&self) -> u64 {
        guard::qualification_sync_count()
    }

    #[cfg(feature = "native-fault-qualification")]
    pub(super) fn selected_operation_count(&self) -> u64 {
        guard::selected_operation_count()
    }

    #[cfg(feature = "native-fault-qualification")]
    pub(super) fn qualification_retire_stats(&self) -> (u64, u64) {
        handles::qualification_retire_stats()
    }

    #[cfg(feature = "native-fault-qualification")]
    pub(super) fn qualification_reset_retire_peak(&mut self) {
        handles::qualification_reset_retire_peak();
    }

    #[cfg(feature = "native-fault-qualification")]
    pub(super) fn qualification_flush_stats(&self) -> crate::kernels::QualificationFlushStats {
        handles::qualification_flush_stats()
    }

    #[cfg(feature = "native-fault-qualification")]
    pub(super) fn qualification_reset_flush_stats(&mut self) {
        handles::qualification_reset_flush_stats();
    }

    /// Lets the resident float operations take BF16 operands and return BF16 results. It makes
    /// no native call. Mixed F32 and BF16 operands promote to F32 in MLX.
    pub(super) fn allow_bf16(&mut self, allow: bool) {
        self.state.as_mut().unwrap().allow_bf16 = allow;
    }

    /// Reads the process-wide MLX allocator counters. A failure is reported and recoverable,
    /// because the query starts no device work.
    pub(super) fn memory_stats(&self) -> Result<(usize, usize, usize), EngError> {
        let _dispatch = DispatchGuard::enter();
        self.check_ready()?;
        let (mut active, mut cache, mut peak) = (0usize, 0usize, 0usize);
        let status = unsafe { ffi::mlx_memory_stats(&mut active, &mut cache, &mut peak) };
        if status != 0 {
            return Err(EngError::Backend {
                operation: "memory statistics",
                message: "native memory query failed".into(),
            });
        }
        Ok((active, cache, peak))
    }

    pub(super) fn reset_peak_memory(&mut self) -> Result<(), EngError> {
        let _dispatch = DispatchGuard::enter();
        self.check_ready()?;
        if unsafe { ffi::mlx_reset_peak_memory() } != 0 {
            return Err(EngError::Backend {
                operation: "memory statistics",
                message: "native peak reset failed".into(),
            });
        }
        Ok(())
    }

    #[cfg(test)]
    /// Whether this thread's one-row products take the tiled kernel a window of rows takes.
    pub(super) fn row_invariant_products(&self) -> bool {
        unsafe { ffi::mlx_row_invariant_products() }
    }

    /// Makes this thread's one-row products take the tiled kernel a window of rows takes.
    pub(super) fn set_row_invariant_products(&mut self, on: bool) -> Result<(), EngError> {
        let _dispatch = DispatchGuard::enter();
        self.check_ready()?;
        unsafe { ffi::mlx_set_row_invariant_products(on) };
        Ok(())
    }

    pub(super) fn set_cache_limit(&mut self, limit: usize) -> Result<usize, EngError> {
        let _dispatch = DispatchGuard::enter();
        self.check_ready()?;
        let mut previous = 0usize;
        if unsafe { ffi::mlx_set_cache_limit(&mut previous, limit) } != 0 {
            return Err(EngError::Backend {
                operation: "cache limit",
                message: "native cache limit update failed".into(),
            });
        }
        Ok(previous)
    }

    /// Sets the retire cap of this adapter and returns the previous cap.
    pub(super) fn set_retire_cap(&mut self, bytes: u64) -> Result<u64, EngError> {
        let _dispatch = DispatchGuard::enter();
        self.check_ready()?;
        let state = self.state.as_ref().ok_or_else(|| EngError::Backend {
            operation: "retire cap",
            message: "adapter state is gone".into(),
        })?;
        Ok(state.retire.set_cap(bytes))
    }

    pub(super) fn float_flash_fits(&self, dtype: Dtype, d: u32) -> Result<bool, EngError> {
        self.check_ready()?;
        Ok(float_flash_staging_bytes(dtype, d)
            <= self.state.as_ref().unwrap().max_threadgroup_memory)
    }

    pub(super) fn program_limit(&self) -> crate::kernels::compile_key::ProgramLimit {
        self.state
            .as_ref()
            .expect("live MLX adapter")
            .programs
            .limit()
    }

    pub(super) fn set_program_limit(
        &mut self,
        limit: crate::kernels::compile_key::ProgramLimit,
    ) -> Result<(), EngError> {
        self.check_ready()?;
        self.state
            .as_mut()
            .expect("live MLX adapter")
            .programs
            .set_limit(limit)
    }

    pub(super) fn try_new() -> Result<Self, EngError> {
        let _dispatch = DispatchGuard::enter();
        let lease = Lease::acquire()?;
        let retire = RetireCore::new(&lease);
        let owner = next_owner()?;
        install_error_handler();
        clear_message();
        let device = Device::try_new()?;
        let stream = Stream::for_device(&device)?;
        let max_threadgroup_memory = unsafe { ffi::mlx_max_threadgroup_memory() } as u64;
        if max_threadgroup_memory == 0 {
            return Err(EngError::Backend {
                operation: "initialize",
                message: "Metal threadgroup-memory limit is unavailable".into(),
            });
        }
        live_contexts::enter();
        Ok(Self {
            state: Some(State {
                retire,
                pending_host: None,
                pending_import: None,
                pending_imports: None,
                pending_attention: None,
                stream,
                _device: device,
                _lease: lease,
                owner,
                allow_bf16: false,
                max_threadgroup_memory,
                programs: crate::kernels::compile_key::ProgramRegistry::default(),
            }),
            _thread: PhantomData,
        })
    }

    pub(super) fn check_ready(&self) -> Result<(), EngError> {
        if has_failed() {
            return Err(EngError::Backend {
                operation: "execute",
                message: "the native resident owner has failed".into(),
            });
        }
        let state = self.state.as_ref().unwrap();
        if state.pending_host.is_some()
            || state.pending_import.is_some()
            || state.pending_imports.is_some()
            || state.pending_attention.is_some()
        {
            return Err(EngError::Backend {
                operation: "execute",
                message: "the native adapter has incomplete work".into(),
            });
        }
        Ok(())
    }
}

impl Drop for Context {
    fn drop(&mut self) {
        let _dispatch = DispatchGuard::enter();
        if let Some(state) = self.state.take() {
            if has_failed() || unsafe { ffi::mlx_synchronize(state.stream.0) } != 0 {
                mark_failed();
                // Failed completion retains arrays, staging, stream, device, and the process lease together.
                std::mem::forget(state);
                return;
            }
            state.retire.flush_after_sync();
            // The thread-local MLX compile cache outlives this adapter's compiled programs, so
            // the teardown clears it HERE: after the synchronize above completed every pending
            // evaluation and drained the retire list, and BEFORE `state` below releases the
            // stream and the device (field order is drop order). The clear empties the calling
            // thread's cache — MLX keeps one cache per thread — and is idempotent (emptying an
            // already empty cache changes nothing); a failure of it changes no completion state,
            // so it only drops the count.
            compile::teardown_clear();
        }
        // The tiled one-row products belong to the thread's contexts: the last one to go leaves
        // the ordinary kernels to the next context there, until its decoder asks otherwise.
        if live_contexts::leave() {
            unsafe { ffi::mlx_set_row_invariant_products(false) };
        }
    }
}

/// Process-attributed disk read bytes and physical footprint on this host.
#[cfg(feature = "native-fault-qualification")]
pub(crate) fn qualification_process_usage() -> Option<(u64, u64)> {
    let mut read_bytes = 0;
    let mut footprint_bytes = 0;
    let status = unsafe { ffi::mlx_process_usage(&mut read_bytes, &mut footprint_bytes) };
    (status == 0).then_some((read_bytes, footprint_bytes))
}

/// Starts one process-wide pressure observer without touching any native owner.
pub(crate) fn start_memory_pressure() -> bool {
    // The shim owns the source for the process lifetime and accepts no pointers.
    unsafe { ffi::mlx_start_memory_pressure() == 0 }
}

pub(crate) fn memory_pressure() -> u32 {
    // The shim reads only a process-wide atomic, with no stream or receiver state.
    unsafe { ffi::mlx_memory_pressure() }
}

/// Reads the macOS counters used in opt-in phase measurements.
pub(crate) fn process_io() -> Option<(u64, u64)> {
    let mut reads = 0;
    let mut peak = 0;
    // Both outputs are valid for the duration of this call and are written on success.
    (unsafe { ffi::mlx_process_io(&mut reads, &mut peak) } == 0).then_some((reads, peak))
}

#[cfg(test)]
pub(crate) fn process_rss_bytes() -> Result<u64, EngError> {
    let mut bytes = 0;
    let status = unsafe { ffi::mlx_process_rss_bytes(&mut bytes) };
    if status != 0 {
        return Err(EngError::Backend {
            operation: "process_rss",
            message: format!("native process RSS query failed with status {status}"),
        });
    }
    Ok(bytes)
}
