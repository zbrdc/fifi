//! Stock-driver CUDA Virtual Memory Management (VMM) binding (`kernels::cuda::context::vmm`).
//!
//! Bridges the portable transactional VMM state machine (`kernels::vmm_core`) onto `CudaContext`,
//! dynamic `native::vmm` driver entry points, `DeviceRef` / `is_integrated()` capability discovery,
//! hardware `DeviceEvent` reader fences, `LIVE_BYTES` conservative accounting, `BufferStorage::Vmm`,
//! and generation-based `GraphExec` invalidation.
//!
//! Remains strictly default-off (`FIFI_CUDA_VMM`, experimental) until downstream consumers and
//! combined-stack qualification promote a specific operating envelope.

#![allow(
    dead_code,
    reason = "experimental default-off CUDA VMM substrate staged ahead of downstream KV and expert callers"
)]

use std::cell::RefCell;
use std::collections::BTreeMap;
use std::ffi::c_int;
use std::marker::PhantomData;
use std::ops::Range;
use std::rc::Rc;
use std::sync::atomic::Ordering;

use super::graph::{self, ensure_closed};
use super::stream::{DeviceEvent, DeviceStream, same_adapter};
use super::{BufferStorage, CudaContext, DeviceBuffer, LIVE_BYTES, device_error, enter_on};
use crate::EngError;
use crate::family::hardware_capability;
use crate::family::mem::resource_ledger::ResourceLedgerVmmHooks;
use crate::kernels::cuda::guard::Lease;
use crate::kernels::cuda::native::vmm as raw_vmm;
use crate::kernels::cuda::{TERMINAL, ensure_usable};
use crate::kernels::vmm_core::{
    VmmBackingCore, VmmBackingLease, VmmBufferAccounting, VmmChunkState, VmmCreditSubdivider,
    VmmDeviceCapabilities, VmmDriverError, VmmDriverOps, VmmFallbackDecision, VmmFallbackReason,
    VmmGraphBinding, VmmProbeSnapshot, VmmRefusalReason, VmmSwitchConfig,
    decide_vmm_or_conventional, unknown_device_ref,
};

const VMM_CAPABILITY_GATE: &str = "cuda.vmm";

/// Concrete CUDA driver adapter implementing [`VmmDriverOps`] for one [`CudaContext`] lease.
///
/// Updates process-wide [`LIVE_BYTES`] immediately upon `cuMemCreate` and decrements it ONLY
/// after `cuMemRelease` positively returns `INFERENCE_CUDA_OK`. Any failed release or terminal
/// teardown retains conservative physical accounting.
pub(crate) struct LiveVmmDriver {
    lease: Rc<Lease>,
    sanitize_stream: DeviceStream,
    handle_sizes: RefCell<BTreeMap<u64, usize>>,
    fences: RefCell<BTreeMap<u64, DeviceEvent>>,
    /// Reusable per-stream fence slot (`stream.id() -> (fence_id, armed_in_pending_fences)`),
    /// eliminating per-launch `cudaEventCreate` churn and unbounded `pending_fences` growth on
    /// hot-path decode while preserving FIFO multi-stream quiescence.
    stream_fences: RefCell<BTreeMap<u64, (u64, bool)>>,
    next_fence_id: RefCell<u64>,
}

const MAX_REUSABLE_STREAM_FENCES: usize = 8;

impl LiveVmmDriver {
    fn new(ctx: &CudaContext) -> Result<Self, EngError> {
        let sanitize_stream = ctx.stream()?;
        Ok(Self {
            lease: Rc::clone(&ctx.lease),
            sanitize_stream,
            handle_sizes: RefCell::new(BTreeMap::new()),
            fences: RefCell::new(BTreeMap::new()),
            stream_fences: RefCell::new(BTreeMap::new()),
            next_fence_id: RefCell::new(0),
        })
    }

    fn record_stream_fence(
        &self,
        ctx: &CudaContext,
        stream: &DeviceStream,
    ) -> Result<(u64, bool), EngError> {
        let sid = stream.id();
        let cached = self.stream_fences.borrow().get(&sid).copied();
        if let Some((fence_id, armed)) = cached {
            let recorded = {
                let fences = self.fences.borrow();
                if let Some(event) = fences.get(&fence_id) {
                    stream.record(event)?;
                    true
                } else {
                    false
                }
            };
            if recorded {
                if !armed {
                    self.stream_fences
                        .borrow_mut()
                        .insert(sid, (fence_id, true));
                    return Ok((fence_id, true));
                }
                return Ok((fence_id, false));
            }
        }
        let event = ctx.host_sync_event()?;
        stream.record(&event)?;
        let mut next = self.next_fence_id.borrow_mut();
        *next = next.saturating_add(1);
        let fence_id = *next;
        self.fences.borrow_mut().insert(fence_id, event);
        self.stream_fences
            .borrow_mut()
            .insert(sid, (fence_id, true));
        Ok((fence_id, true))
    }

    fn map_raw_status(status: c_int) -> VmmDriverError {
        if status == raw_vmm::STATUS_OOM {
            VmmDriverError::OutOfMemory {
                message: raw_vmm::status_message(status),
            }
        } else if status == raw_vmm::STATUS_DRIVER_UNAVAILABLE {
            VmmDriverError::DriverUnavailable
        } else if status == crate::kernels::cuda::native::STATUS_INVALID_ARGUMENT {
            VmmDriverError::InvalidArgument(raw_vmm::status_message(status))
        } else {
            VmmDriverError::DeviceFailure {
                status,
                message: raw_vmm::status_message(status),
            }
        }
    }

    fn map_eng_err(err: EngError) -> VmmDriverError {
        match err {
            EngError::MemoryPlan(message) => VmmDriverError::OutOfMemory { message },
            EngError::BadRequest(message) => VmmDriverError::InvalidArgument(message),
            EngError::Backend { message, .. } => VmmDriverError::DeviceFailure {
                status: -1,
                message,
            },
            other => VmmDriverError::DeviceFailure {
                status: -1,
                message: other.describe(),
            },
        }
    }
}

impl VmmDriverOps for LiveVmmDriver {
    fn device_ordinal(&self) -> i32 {
        self.lease.device()
    }

    fn is_terminal(&self) -> bool {
        TERMINAL.load(Ordering::Acquire)
    }

    fn capture_window_open(&self) -> bool {
        graph::window_open()
    }

    fn reserve_va(&self, bytes: usize, alignment: usize) -> Result<u64, VmmDriverError> {
        let _dispatch = enter_on(self.lease.device()).map_err(Self::map_eng_err)?;
        raw_vmm::reserve(bytes, alignment).map_err(Self::map_raw_status)
    }

    fn free_va(&self, va: u64, bytes: usize) -> Result<(), VmmDriverError> {
        let _dispatch = enter_on(self.lease.device()).map_err(Self::map_eng_err)?;
        raw_vmm::free_va(va, bytes).map_err(Self::map_raw_status)
    }

    fn create_physical(&self, bytes: usize) -> Result<u64, VmmDriverError> {
        let _dispatch = enter_on(self.lease.device()).map_err(Self::map_eng_err)?;
        let handle = raw_vmm::create(self.lease.device(), bytes).map_err(Self::map_raw_status)?;
        self.handle_sizes.borrow_mut().insert(handle, bytes);
        LIVE_BYTES.fetch_add(bytes, Ordering::AcqRel);
        Ok(handle)
    }

    fn release_physical(&self, handle: u64) -> Result<(), VmmDriverError> {
        let _dispatch = enter_on(self.lease.device()).map_err(Self::map_eng_err)?;
        raw_vmm::release(handle).map_err(Self::map_raw_status)?;
        if let Some(bytes) = self.handle_sizes.borrow_mut().remove(&handle) {
            LIVE_BYTES.fetch_sub(bytes, Ordering::AcqRel);
        }
        Ok(())
    }

    fn map_chunk(&self, va: u64, bytes: usize, handle: u64) -> Result<(), VmmDriverError> {
        let _dispatch = enter_on(self.lease.device()).map_err(Self::map_eng_err)?;
        raw_vmm::map(va, bytes, handle).map_err(Self::map_raw_status)
    }

    fn set_access_rw(&self, va: u64, bytes: usize) -> Result<(), VmmDriverError> {
        let _dispatch = enter_on(self.lease.device()).map_err(Self::map_eng_err)?;
        raw_vmm::set_access_rw(va, bytes, self.lease.device()).map_err(Self::map_raw_status)
    }

    fn set_access_none(&self, va: u64, bytes: usize) -> Result<(), VmmDriverError> {
        let _dispatch = enter_on(self.lease.device()).map_err(Self::map_eng_err)?;
        raw_vmm::set_access_none(va, bytes, self.lease.device()).map_err(Self::map_raw_status)
    }

    fn unmap_chunk(&self, va: u64, bytes: usize) -> Result<(), VmmDriverError> {
        let _dispatch = enter_on(self.lease.device()).map_err(Self::map_eng_err)?;
        raw_vmm::unmap(va, bytes).map_err(Self::map_raw_status)
    }

    fn zero_and_fence(&self, va: u64, bytes: usize) -> Result<(), VmmDriverError> {
        let raw_stream = self.sanitize_stream.raw().map_err(Self::map_eng_err)?;
        {
            let _dispatch = enter_on(self.lease.device()).map_err(Self::map_eng_err)?;
            raw_vmm::zero_async(raw_stream, va, bytes)
                .map_err(|failure| Self::map_raw_status(failure.status))?;
        }
        self.sanitize_stream.note_enqueue();
        self.sanitize_stream
            .synchronize()
            .map_err(Self::map_eng_err)
    }

    fn wait_fence(&self, fence_id: u64) -> Result<(), VmmDriverError> {
        let sync_res = {
            let fences = self.fences.borrow();
            let Some(event) = fences.get(&fence_id) else {
                return Err(VmmDriverError::InvalidArgument(format!(
                    "unknown VMM fence id {fence_id}"
                )));
            };
            event.synchronize()
        };
        match sync_res {
            Ok(()) => {
                // Disarm ONLY after hardware completion is confirmed; retain up to
                // MAX_REUSABLE_STREAM_FENCES completed events per buffer for zero-alloc reuse.
                let mut stream_fences = self.stream_fences.borrow_mut();
                let evict = self.fences.borrow().len() > MAX_REUSABLE_STREAM_FENCES;
                let owner_sid = stream_fences
                    .iter()
                    .find_map(|(&sid, &(fid, _))| (fid == fence_id).then_some(sid));
                if evict {
                    if let Some(sid) = owner_sid {
                        stream_fences.remove(&sid);
                    }
                    let _ = self.fences.borrow_mut().remove(&fence_id);
                } else if let Some(sid) = owner_sid {
                    stream_fences.insert(sid, (fence_id, false));
                } else {
                    let _ = self.fences.borrow_mut().remove(&fence_id);
                }
                Ok(())
            }
            Err(err) => Err(Self::map_eng_err(err)),
        }
    }
}

/// Safe CUDA VMM buffer owning one reserved virtual address range, its transactional chunk state
/// machine, authoritative backing lifetime leases, non-bypassable [`ResourceLedgerVmmHooks`]
/// accounting, and capture/terminal-safe teardown.
pub(crate) struct DeviceVmmBuffer {
    core: Option<VmmBackingCore<LiveVmmDriver, ResourceLedgerVmmHooks>>,
    lease: Rc<Lease>,
    _thread_confined: PhantomData<*const ()>,
}

impl DeviceVmmBuffer {
    /// Reserves one virtual address range on `ctx`'s device using runtime-queried granularity and
    /// mandatory authoritative [`ResourceLedgerVmmHooks`] accounting. Allocates zero physical VRAM
    /// until [`Self::map_chunks`] succeeds.
    pub(crate) fn reserve(
        ctx: &CudaContext,
        hooks: ResourceLedgerVmmHooks,
        logical_bytes: usize,
        requested_chunk_bytes: Option<usize>,
    ) -> Result<Self, EngError> {
        ctx.ensure_usable()?;
        ensure_closed("a VMM reservation")?;
        let caps = ctx.probe_vmm();
        Self::reserve_with_caps(ctx, &caps, hooks, logical_bytes, requested_chunk_bytes)
    }

    fn reserve_with_caps(
        ctx: &CudaContext,
        caps: &VmmDeviceCapabilities,
        hooks: ResourceLedgerVmmHooks,
        logical_bytes: usize,
        requested_chunk_bytes: Option<usize>,
    ) -> Result<Self, EngError> {
        ctx.ensure_usable()?;
        ensure_closed("a VMM reservation")?;
        if !caps.supported {
            let reason = caps
                .refusal
                .unwrap_or(VmmRefusalReason::DeviceUnsupported)
                .as_str();
            return Err(EngError::Backend {
                operation: "cuda vmm reserve",
                message: format!("CUDA VMM unavailable on device ({reason})"),
            });
        }
        let driver = LiveVmmDriver::new(ctx)?;
        let core =
            VmmBackingCore::reserve(driver, hooks, caps, logical_bytes, requested_chunk_bytes)?;
        Ok(Self {
            core: Some(core),
            lease: Rc::clone(&ctx.lease),
            _thread_confined: PhantomData,
        })
    }

    fn core(&self) -> Result<&VmmBackingCore<LiveVmmDriver, ResourceLedgerVmmHooks>, EngError> {
        self.core
            .as_ref()
            .ok_or_else(|| EngError::BadRequest("CUDA VMM buffer is already closed".to_owned()))
    }

    fn core_mut(
        &mut self,
    ) -> Result<&mut VmmBackingCore<LiveVmmDriver, ResourceLedgerVmmHooks>, EngError> {
        self.core
            .as_mut()
            .ok_or_else(|| EngError::BadRequest("CUDA VMM buffer is already closed".to_owned()))
    }

    pub(crate) fn hooks(&self) -> Result<&ResourceLedgerVmmHooks, EngError> {
        Ok(self.core()?.hooks())
    }

    pub(crate) fn va_base(&self) -> u64 {
        self.core.as_ref().map_or(0, VmmBackingCore::va_base)
    }

    pub(crate) fn logical_bytes(&self) -> usize {
        self.core.as_ref().map_or(0, VmmBackingCore::logical_bytes)
    }

    pub(crate) fn reserved_va_bytes(&self) -> usize {
        self.core
            .as_ref()
            .map_or(0, VmmBackingCore::reserved_va_bytes)
    }

    pub(crate) fn chunk_bytes(&self) -> usize {
        self.core.as_ref().map_or(0, VmmBackingCore::chunk_bytes)
    }

    pub(crate) fn chunk_count(&self) -> usize {
        self.core.as_ref().map_or(0, VmmBackingCore::chunk_count)
    }

    pub(crate) fn backing_generation(&self) -> u64 {
        self.core
            .as_ref()
            .map_or(0, VmmBackingCore::backing_generation)
    }

    pub(crate) fn chunk_state(&self, idx: usize) -> Option<VmmChunkState> {
        self.core.as_ref().and_then(|c| c.chunk_state(idx))
    }

    pub(crate) fn accounting(&self) -> VmmBufferAccounting {
        self.core
            .as_ref()
            .map_or_else(VmmBufferAccounting::default, VmmBackingCore::accounting)
    }

    pub(crate) fn is_poisoned(&self) -> bool {
        self.core.as_ref().is_none_or(VmmBackingCore::is_poisoned)
    }

    pub(crate) fn map_chunks(
        &mut self,
        chunk_range: Range<usize>,
        tenant_epoch: u64,
        cancelled: &dyn Fn() -> bool,
    ) -> Result<u64, EngError> {
        ensure_usable(&TERMINAL)?;
        self.core_mut()?
            .map_chunks(chunk_range, tenant_epoch, cancelled)
    }

    pub(crate) fn map_chunks_pre_reserved(
        &mut self,
        chunk_range: Range<usize>,
        tenant_epoch: u64,
        subdivider: &mut VmmCreditSubdivider<'_, ResourceLedgerVmmHooks>,
        cancelled: &dyn Fn() -> bool,
    ) -> Result<u64, EngError> {
        ensure_usable(&TERMINAL)?;
        self.core_mut()?
            .map_chunks_pre_reserved(chunk_range, tenant_epoch, subdivider, cancelled)
    }

    pub(crate) fn map_chunk_list_pre_reserved(
        &mut self,
        chunk_indices: &[usize],
        tenant_epoch: u64,
        subdivider: &mut VmmCreditSubdivider<'_, ResourceLedgerVmmHooks>,
        cancelled: &dyn Fn() -> bool,
    ) -> Result<u64, EngError> {
        ensure_usable(&TERMINAL)?;
        self.core_mut()?.map_chunk_list_pre_reserved(
            chunk_indices,
            tenant_epoch,
            subdivider,
            cancelled,
        )
    }

    pub(crate) fn set_chunk_occupied_bytes(
        &mut self,
        chunk_idx: usize,
        occupied_bytes: u64,
    ) -> Result<(), EngError> {
        self.core_mut()?
            .set_chunk_occupied_bytes(chunk_idx, occupied_bytes)
    }

    pub(crate) fn pin_chunk(&mut self, chunk_idx: usize) -> Result<(), EngError> {
        self.core_mut()?.pin_chunk(chunk_idx)
    }

    pub(crate) fn unpin_chunk(&mut self, chunk_idx: usize) -> Result<(), EngError> {
        self.core_mut()?.unpin_chunk(chunk_idx)
    }

    pub(crate) fn acquire_external_handle_ref(&mut self, chunk_idx: usize) -> Result<(), EngError> {
        self.core_mut()?.acquire_external_handle_ref(chunk_idx)
    }

    pub(crate) fn release_external_handle_ref(&mut self, chunk_idx: usize) -> Result<(), EngError> {
        self.core_mut()?.release_external_handle_ref(chunk_idx)
    }

    pub(crate) fn is_closed(&self) -> bool {
        self.core.as_ref().is_none_or(|c| c.is_closed())
    }

    pub(crate) fn check_unmap_ready(&self) -> Result<(), EngError> {
        ensure_usable(&TERMINAL)?;
        ensure_closed("VMM unmap")?;
        self.core()?.check_unmap_ready()
    }

    #[cfg(test)]
    pub(crate) fn pending_fence_count(&self) -> usize {
        self.core.as_ref().map_or(0, |c| c.pending_fence_count())
    }

    pub(crate) fn unmap_chunks(
        &mut self,
        chunk_range: Range<usize>,
        cancelled: &dyn Fn() -> bool,
    ) -> Result<u64, EngError> {
        ensure_usable(&TERMINAL)?;
        self.core_mut()?.unmap_chunks(chunk_range, cancelled)
    }

    pub(crate) fn unmap_chunk_list(
        &mut self,
        chunk_indices: &[usize],
        cancelled: &dyn Fn() -> bool,
    ) -> Result<u64, EngError> {
        ensure_usable(&TERMINAL)?;
        self.core_mut()?.unmap_chunk_list(chunk_indices, cancelled)
    }

    pub(crate) fn acquire_lease(
        &self,
        byte_range: Range<usize>,
        expected_generation: u64,
    ) -> Result<VmmBackingLease, EngError> {
        ensure_usable(&TERMINAL)?;
        self.core()?.acquire_lease(byte_range, expected_generation)
    }

    pub(crate) fn acquire_strided_lease(
        &self,
        head_count: usize,
        head_stride_bytes: usize,
        mapped_bytes_per_head: usize,
        expected_generation: u64,
    ) -> Result<VmmBackingLease, EngError> {
        ensure_usable(&TERMINAL)?;
        self.core()?.acquire_strided_lease(
            head_count,
            head_stride_bytes,
            mapped_bytes_per_head,
            expected_generation,
        )
    }

    pub(crate) fn graph_binding(&self) -> Result<VmmGraphBinding, EngError> {
        ensure_usable(&TERMINAL)?;
        self.core()?.graph_binding()
    }

    pub(crate) fn acquire_graph_replay_lease(
        &self,
        binding: VmmGraphBinding,
        byte_range: Range<usize>,
    ) -> Result<VmmBackingLease, EngError> {
        ensure_usable(&TERMINAL)?;
        self.core()?.acquire_graph_replay_lease(binding, byte_range)
    }

    /// Records a real GPU [`DeviceEvent`] on `stream` and attaches it to `lease` so any
    /// subsequent structural mutation MUST drain `stream`'s queued work before unmapping.
    ///
    /// Permits active leases owned by this buffer's gate even after a concurrent exclusion attempt
    /// advanced `backing_generation`. Thus in-flight readers can always register their completion
    /// fence before releasing the lease.
    pub(crate) fn record_lease_fence(
        &self,
        ctx: &CudaContext,
        lease: &VmmBackingLease,
        stream: &DeviceStream,
    ) -> Result<u64, EngError> {
        ensure_usable(&TERMINAL)?;
        ensure_closed("a VMM fence registration")?;
        same_adapter(&self.lease, stream.lease(), "stream")?;
        let core = self.core()?;
        self.validate_active_lease(core, lease)?;
        let (fence_id, newly_armed) = core.driver().record_stream_fence(ctx, stream)?;
        if newly_armed {
            lease.attach_async_fence(fence_id);
        }
        Ok(fence_id)
    }

    /// Capture-aware variant of [`Self::record_lease_fence`]. During CUDA Graph capture, no kernels
    /// execute on hardware. Replay checks and fences the graph binding instead. Thus during capture
    /// this method checks adapter and lease ownership and returns `Ok(None)`. Outside capture, it
    /// records the reusable per-stream [`DeviceEvent`] fence.
    pub(crate) fn record_lease_fence_if_not_capturing(
        &self,
        ctx: &CudaContext,
        lease: &VmmBackingLease,
        stream: &DeviceStream,
    ) -> Result<Option<u64>, EngError> {
        ensure_usable(&TERMINAL)?;
        same_adapter(&self.lease, stream.lease(), "stream")?;
        let core = self.core()?;
        self.validate_active_lease(core, lease)?;
        if graph::window_open() {
            return Ok(None);
        }
        let (fence_id, newly_armed) = core.driver().record_stream_fence(ctx, stream)?;
        if newly_armed {
            lease.attach_async_fence(fence_id);
        }
        Ok(Some(fence_id))
    }

    /// Stream-ordered byte fill over a leased published range (capture-legal launch-only).
    pub(crate) fn fill_u8_on(
        &self,
        lease: &VmmBackingLease,
        stream: &DeviceStream,
        value: u8,
    ) -> Result<(), EngError> {
        ensure_usable(&TERMINAL)?;
        same_adapter(&self.lease, stream.lease(), "stream")?;
        let core = self.core()?;
        self.validate_submission_lease(core, lease)?;
        if lease.is_strided() {
            return Err(EngError::BadRequest(
                "linear VMM fill refused on strided head-major lease".to_owned(),
            ));
        }
        let stream_raw = stream.raw()?;
        let _dispatch = enter_on(self.lease.device())?;
        raw_vmm::fill_u8_async(stream_raw, lease.va(), lease.bytes(), value)
            .map_err(device_error)?;
        stream.note_enqueue();
        Ok(())
    }

    /// Synchronously reads bytes from a leased published range into `out`.
    pub(crate) fn read_bytes_on(
        &self,
        lease: &VmmBackingLease,
        stream: &DeviceStream,
        out: &mut [u8],
    ) -> Result<(), EngError> {
        ensure_usable(&TERMINAL)?;
        ensure_closed("a VMM byte read")?;
        same_adapter(&self.lease, stream.lease(), "stream")?;
        let core = self.core()?;
        self.validate_submission_lease(core, lease)?;
        if lease.is_strided() {
            return Err(EngError::BadRequest(
                "linear VMM read refused on strided head-major lease".to_owned(),
            ));
        }
        if out.is_empty() || out.len() > lease.bytes() {
            return Err(EngError::BadRequest(format!(
                "VMM read of {} bytes does not fit lease of {} bytes",
                out.len(),
                lease.bytes()
            )));
        }
        let stream_raw = stream.raw()?;
        let _dispatch = enter_on(self.lease.device())?;
        raw_vmm::read_bytes_sync(stream_raw, lease.va(), out).map_err(device_error)?;
        stream.note_enqueue();
        Ok(())
    }

    /// Launch-only kernel adding `addend` to every `u32` word in `lease` (capture-legal for
    /// independent CUDA graph capture and replay qualification).
    pub(crate) fn add_u32_on(
        &self,
        lease: &VmmBackingLease,
        stream: &DeviceStream,
        addend: u32,
    ) -> Result<(), EngError> {
        ensure_usable(&TERMINAL)?;
        same_adapter(&self.lease, stream.lease(), "stream")?;
        let core = self.core()?;
        self.validate_submission_lease(core, lease)?;
        if lease.is_strided() {
            return Err(EngError::BadRequest(
                "linear VMM add_u32 refused on strided head-major lease".to_owned(),
            ));
        }
        if !lease.va().is_multiple_of(4) || !lease.bytes().is_multiple_of(4) {
            return Err(EngError::BadRequest(
                "VMM add_u32 requires 4-byte aligned virtual address and byte length".to_owned(),
            ));
        }
        let stream_raw = stream.raw()?;
        let _dispatch = enter_on(self.lease.device())?;
        raw_vmm::add_u32_launch(stream_raw, lease.va(), lease.bytes() / 4, addend)
            .map_err(device_error)?;
        stream.note_enqueue();
        Ok(())
    }

    /// Synchronously reads `u32` words from a leased published range into `out`.
    pub(crate) fn read_u32_on(
        &self,
        lease: &VmmBackingLease,
        stream: &DeviceStream,
        out: &mut [u32],
    ) -> Result<(), EngError> {
        ensure_usable(&TERMINAL)?;
        ensure_closed("a VMM u32 read")?;
        same_adapter(&self.lease, stream.lease(), "stream")?;
        let core = self.core()?;
        self.validate_submission_lease(core, lease)?;
        let need_bytes = out.len().saturating_mul(4);
        if out.is_empty() || !lease.va().is_multiple_of(4) || need_bytes > lease.bytes() {
            return Err(EngError::BadRequest(
                "VMM read_u32 range exceeds or misaligns backing lease".to_owned(),
            ));
        }
        let stream_raw = stream.raw()?;
        let _dispatch = enter_on(self.lease.device())?;
        raw_vmm::read_u32_sync(stream_raw, lease.va(), out).map_err(device_error)?;
        stream.note_enqueue();
        Ok(())
    }

    /// Explicit ordered teardown: drains pending fences, unmaps and releases handles, and frees VA.
    pub(crate) fn close(&mut self) -> Result<(), EngError> {
        let Some(core) = self.core.as_mut() else {
            return Ok(());
        };
        core.close()
    }

    /// Checks that `lease` is active, belongs to this buffer's [`VmmLeaseGate`] (pointer identity),
    /// and covers a valid in-bounds virtual address range.
    fn validate_active_lease(
        &self,
        core: &VmmBackingCore<LiveVmmDriver, ResourceLedgerVmmHooks>,
        lease: &VmmBackingLease,
    ) -> Result<(), EngError> {
        if !lease.is_active() || !lease.belongs_to(core.lease_gate()) {
            return Err(EngError::BadRequest(
                "VMM backing lease is inactive or belongs to another buffer".to_owned(),
            ));
        }
        if core.is_closed() || core.is_poisoned() {
            return Err(EngError::BadRequest(
                "VMM backing is closed or poisoned fail-closed".to_owned(),
            ));
        }
        let end = lease
            .offset()
            .checked_add(lease.bytes())
            .ok_or_else(|| EngError::BadRequest("VMM lease range overflow".to_owned()))?;
        let expected_va = core.va_base().saturating_add(lease.offset() as u64);
        if lease.va() != expected_va || end > core.reserved_va_bytes() {
            return Err(EngError::BadRequest(
                "VMM backing lease range does not match this buffer".to_owned(),
            ));
        }
        Ok(())
    }

    /// Checks active lease gate ownership AND current `backing_generation` for a full submission.
    fn validate_submission_lease(
        &self,
        core: &VmmBackingCore<LiveVmmDriver, ResourceLedgerVmmHooks>,
        lease: &VmmBackingLease,
    ) -> Result<(), EngError> {
        self.validate_active_lease(core, lease)?;
        if lease.generation() != core.backing_generation() {
            return Err(EngError::BadRequest(format!(
                "stale VMM backing lease generation {} (current {})",
                lease.generation(),
                core.backing_generation()
            )));
        }
        Ok(())
    }

    /// Checks that `lease` is active, belongs to this buffer's gate, matches the current
    /// `backing_generation`, and completely covers `[offset .. offset + bytes)` (`bytes > 0`).
    pub(crate) fn validate_submission_range(
        &self,
        lease: &VmmBackingLease,
        offset: usize,
        bytes: usize,
    ) -> Result<(), EngError> {
        let core = self.core()?;
        self.validate_submission_lease(core, lease)?;
        let end = offset
            .checked_add(bytes)
            .ok_or_else(|| EngError::BadRequest("VMM leased range overflow".to_owned()))?;
        let lease_end = lease
            .offset()
            .checked_add(lease.bytes())
            .ok_or_else(|| EngError::BadRequest("VMM lease span overflow".to_owned()))?;
        if bytes == 0 || offset < lease.offset() || end > lease_end {
            return Err(EngError::BadRequest(format!(
                "VMM leased range [{offset}..{end}) lies outside lease [{}..{lease_end})",
                lease.offset()
            )));
        }
        Ok(())
    }
}

/// Deferred teardown owner stored inside `graph::run_or_defer`.
///
/// On a normal capture-window close, [`Self::run`] executes ordered `close()`. For a capture window
/// that abandons its deferred closures, [`Drop`] quarantines all live chunks with zero native
/// driver calls. Abandonment occurs, for example, on panic unwind before `TERMINAL` latches.
struct DeferredVmmClose(Option<VmmBackingCore<LiveVmmDriver, ResourceLedgerVmmHooks>>);

impl DeferredVmmClose {
    fn run(mut self) {
        if let Some(mut core) = self.0.take() {
            if TERMINAL.load(Ordering::Acquire) {
                core.quarantine_without_driver_calls("deferred_close_backend_terminal");
            } else if core.close().is_err() || !core.is_closed() {
                core.quarantine_without_driver_calls("deferred_close_incomplete");
            }
        }
    }
}

impl Drop for DeferredVmmClose {
    fn drop(&mut self) {
        if let Some(mut core) = self.0.take() {
            core.quarantine_without_driver_calls("abandoned_deferred_capture_drop");
        }
    }
}

impl Drop for DeviceVmmBuffer {
    fn drop(&mut self) {
        let Some(mut core) = self.core.take() else {
            return;
        };
        if core.is_closed() {
            return;
        }
        if TERMINAL.load(Ordering::Acquire) {
            core.quarantine_without_driver_calls("drop_backend_terminal");
            return;
        }
        if graph::window_open() {
            let deferred = DeferredVmmClose(Some(core));
            graph::run_or_defer(move || deferred.run());
            return;
        }
        if std::thread::panicking() {
            core.quarantine_without_driver_calls("drop_during_panic_unwind");
            return;
        }
        if core.close().is_err() || !core.is_closed() {
            core.quarantine_without_driver_calls("drop_close_incomplete");
        }
    }
}

impl DeviceBuffer {
    /// Wraps an owned [`DeviceVmmBuffer`] inside [`BufferStorage::Vmm`] with `alloc_cache: None`.
    /// Unleased raw pointer access via `raw_view()` stays refused. Consumers access VMM memory
    /// through [`Self::vmm`] and [`DeviceVmmBuffer::acquire_lease`].
    pub(crate) fn from_vmm(vmm: DeviceVmmBuffer) -> Self {
        let lease = Rc::clone(&vmm.lease);
        Self {
            storage: BufferStorage::Vmm(Box::new(vmm)),
            lease,
            _thread_confined: PhantomData,
            alloc_cache: None,
        }
    }

    pub(crate) fn vmm(&self) -> Option<&DeviceVmmBuffer> {
        match &self.storage {
            BufferStorage::Vmm(vmm) => Some(vmm),
            _ => None,
        }
    }

    pub(crate) fn vmm_mut(&mut self) -> Option<&mut DeviceVmmBuffer> {
        match &mut self.storage {
            BufferStorage::Vmm(vmm) => Some(vmm),
            _ => None,
        }
    }
}

impl CudaContext {
    /// Probes stock-driver CUDA VMM capabilities on this context's device using authoritative
    /// [`DeviceRef`] and `is_integrated()` queries plus dynamic driver symbol resolution.
    /// Records structured capability refusals via [`hardware_capability::record_refusal`] without
    /// latching the backend terminal.
    pub(crate) fn probe_vmm(&self) -> VmmDeviceCapabilities {
        let device = self.lease.device();
        let dev_ref = self
            .device_ref()
            .cloned()
            .unwrap_or_else(|_| unknown_device_ref());
        let integrated = match self.is_integrated() {
            Ok(flag) => flag,
            Err(err) => {
                hardware_capability::record_refusal(
                    VMM_CAPABILITY_GATE,
                    &format!("integrated-memory query failed: {}", err.describe()),
                );
                return VmmDeviceCapabilities::evaluate(
                    device,
                    &dev_ref,
                    false,
                    VmmProbeSnapshot {
                        supported: false,
                        min_granularity: 0,
                        recommended_granularity: 0,
                        refusal_hint: Some(VmmRefusalReason::DeviceQueryFailed),
                    },
                );
            }
        };
        if integrated {
            hardware_capability::record_refusal(
                VMM_CAPABILITY_GATE,
                "integrated/unified memory uses conventional or unified backing (scoped discrete CUDA VMM boundary)",
            );
            return VmmDeviceCapabilities::evaluate(
                device,
                &dev_ref,
                true,
                VmmProbeSnapshot {
                    supported: false,
                    min_granularity: 0,
                    recommended_granularity: 0,
                    refusal_hint: Some(VmmRefusalReason::IntegratedUnifiedMemory),
                },
            );
        }
        let mut detail_reason: Option<String> = None;
        let probe = match self.enter() {
            Ok(_dispatch) => match raw_vmm::probe(device) {
                Ok(raw) => {
                    let hint = match raw.reason_code {
                        raw_vmm::REASON_SUPPORTED => None,
                        raw_vmm::REASON_DRIVER_UNAVAILABLE => {
                            Some(VmmRefusalReason::DriverUnavailable)
                        }
                        raw_vmm::REASON_DEVICE_UNSUPPORTED => {
                            Some(VmmRefusalReason::DeviceUnsupported)
                        }
                        raw_vmm::REASON_INVALID_GRANULARITY => {
                            Some(VmmRefusalReason::InvalidGranularity)
                        }
                        _ => Some(VmmRefusalReason::DeviceQueryFailed),
                    };
                    VmmProbeSnapshot {
                        supported: raw.supported,
                        min_granularity: raw.min_granularity,
                        recommended_granularity: raw.recommended_granularity,
                        refusal_hint: hint,
                    }
                }
                Err(status) => {
                    detail_reason = Some(format!(
                        "driver VMM probe failed: {} (status {status})",
                        raw_vmm::status_message(status)
                    ));
                    VmmProbeSnapshot {
                        supported: false,
                        min_granularity: 0,
                        recommended_granularity: 0,
                        refusal_hint: Some(VmmRefusalReason::DeviceQueryFailed),
                    }
                }
            },
            Err(_) => VmmProbeSnapshot {
                supported: false,
                min_granularity: 0,
                recommended_granularity: 0,
                refusal_hint: Some(VmmRefusalReason::DeviceQueryFailed),
            },
        };
        let caps = VmmDeviceCapabilities::evaluate(device, &dev_ref, false, probe);
        if let Some(refusal) = caps.refusal {
            hardware_capability::record_refusal(
                VMM_CAPABILITY_GATE,
                detail_reason.as_deref().unwrap_or(refusal.as_str()),
            );
        }
        caps
    }

    /// Reserves a standalone [`DeviceVmmBuffer`] on this context's device backed by mandatory
    /// [`ResourceLedgerVmmHooks`].
    pub(crate) fn reserve_vmm(
        &self,
        hooks: ResourceLedgerVmmHooks,
        logical_bytes: usize,
        requested_chunk_bytes: Option<usize>,
    ) -> Result<DeviceVmmBuffer, EngError> {
        DeviceVmmBuffer::reserve(self, hooks, logical_bytes, requested_chunk_bytes)
    }

    /// Reserves a VMM-backed [`DeviceBuffer`] with zero initial physical backing (callers map
    /// chunks explicitly via `buf.vmm_mut()`).
    pub(crate) fn allocate_vmm_reserved(
        &self,
        hooks: ResourceLedgerVmmHooks,
        logical_bytes: usize,
        requested_chunk_bytes: Option<usize>,
    ) -> Result<DeviceBuffer, EngError> {
        let vmm = DeviceVmmBuffer::reserve(self, hooks, logical_bytes, requested_chunk_bytes)?;
        Ok(DeviceBuffer::from_vmm(vmm))
    }

    /// Allocates a VMM-backed [`DeviceBuffer`] bound to [`ResourceLedgerVmmHooks`]
    /// where `switch.enabled` is true and device capabilities allow it. Otherwise it falls back
    /// cleanly to a conventional [`DeviceBuffer`] with a machine-readable [`VmmFallbackDecision`].
    ///
    /// Short-circuits before probing the driver for a false `switch.enabled`. Thus disabled VMM
    /// paths never record spurious hardware capability refusals.
    pub(crate) fn allocate_vmm_or_conventional(
        &self,
        switch: VmmSwitchConfig,
        hooks: ResourceLedgerVmmHooks,
        logical_bytes: usize,
        requested_chunk_bytes: Option<usize>,
    ) -> Result<(DeviceBuffer, VmmFallbackDecision), EngError> {
        self.ensure_usable()?;
        if logical_bytes == 0 {
            return Err(EngError::BadRequest(
                "cuda allocate_vmm_or_conventional of zero bytes".to_owned(),
            ));
        }
        if !switch.enabled {
            let fallback = self.allocate(logical_bytes)?;
            return Ok((
                fallback,
                VmmFallbackDecision::UseConventional {
                    reason: VmmFallbackReason::CapabilityRefused(VmmRefusalReason::SwitchDisabled),
                },
            ));
        }
        let caps = self.probe_vmm();
        let decision =
            decide_vmm_or_conventional(switch, &caps, logical_bytes, requested_chunk_bytes);
        match decision {
            VmmFallbackDecision::UseVmm { .. } => {
                match DeviceVmmBuffer::reserve_with_caps(
                    self,
                    &caps,
                    hooks,
                    logical_bytes,
                    requested_chunk_bytes,
                ) {
                    Ok(vmm) => Ok((DeviceBuffer::from_vmm(vmm), decision)),
                    Err(EngError::MemoryPlan(_)) => {
                        let fallback = self.allocate(logical_bytes)?;
                        Ok((
                            fallback,
                            VmmFallbackDecision::UseConventional {
                                reason: VmmFallbackReason::VirtualReserveFailed,
                            },
                        ))
                    }
                    Err(err) => Err(err),
                }
            }
            VmmFallbackDecision::UseConventional { .. } => {
                let fallback = self.allocate(logical_bytes)?;
                Ok((fallback, decision))
            }
        }
    }
}

#[cfg(test)]
mod cuda_vmm_tests {
    use std::sync::Arc;
    use std::time::Instant;

    use super::*;
    use crate::family::mem::resource_ledger::{
        ResourceCategory, ResourceLedger, ResourceOwnerKind,
    };
    use crate::kernels::cuda::context::{BufferBacking, CapturePlan, live_device_bytes};
    use crate::kernels::cuda::device_present;

    fn test_vmm_hooks(ctx: &CudaContext) -> (Arc<ResourceLedger>, ResourceLedgerVmmHooks) {
        let ledger = ResourceLedger::cuda_arc(ctx).unwrap();
        let owner = ledger.register_owner(ResourceOwnerKind::PagedKv, "cuda_vmm_test");
        let hooks = ledger.device_vmm_hooks(owner, ResourceCategory::GlobalKv);
        (ledger, hooks)
    }

    #[test]
    fn device_buffer_size_does_not_regress_with_vmm_storage() {
        let db_size = std::mem::size_of::<DeviceBuffer>();
        let storage_size = std::mem::size_of::<BufferStorage>();
        // Pre-VMM DeviceBuffer was 56 bytes (Option<RawDevice> + Option<RawMapped> + lease + cache).
        assert!(
            db_size <= 56,
            "DeviceBuffer grew past 56 bytes: db_size={db_size}, storage_size={storage_size}"
        );
    }

    #[test]
    fn driverless_probe_is_clean_and_never_latches_terminal() {
        let probe = raw_vmm::probe(0).expect("probe must return Ok even without driver/device");
        if probe.supported {
            assert!(probe.min_granularity.is_power_of_two());
            assert!(probe.recommended_granularity >= probe.min_granularity);
            assert!(
                probe
                    .recommended_granularity
                    .is_multiple_of(probe.min_granularity)
            );
        }
        assert!(
            !TERMINAL.load(Ordering::Acquire),
            "VMM probe must never latch TERMINAL"
        );
    }

    #[test]
    fn live_vmm_probe_grow_shrink_fallback_and_conservation() {
        if !device_present("live_vmm_probe_grow_shrink_fallback_and_conservation") {
            return;
        }
        let ctx = CudaContext::new().expect("cuda context");
        let caps = ctx.probe_vmm();
        if !caps.supported {
            // Integrated or unsupported GPU must fall back cleanly to conventional allocation.
            let (_ledger, hooks) = test_vmm_hooks(&ctx);
            let (buf, decision) = ctx
                .allocate_vmm_or_conventional(
                    VmmSwitchConfig::resolve(Some("1")).unwrap(),
                    hooks,
                    64 << 10,
                    None,
                )
                .expect("conventional fallback");
            assert_eq!(buf.backing(), BufferBacking::Device);
            assert!(matches!(
                decision,
                VmmFallbackDecision::UseConventional { .. }
            ));
            return;
        }
        assert!(!caps.integrated);
        assert!(caps.min_granularity.is_power_of_two());
        assert!(caps.recommended_granularity >= caps.min_granularity);

        // Explicit rollback falls back cleanly to conventional DeviceBuffer.
        let (ledger, hooks) = test_vmm_hooks(&ctx);
        let (conv_buf, conv_dec) = ctx
            .allocate_vmm_or_conventional(
                VmmSwitchConfig::resolve(Some("0")).unwrap(),
                hooks.clone(),
                caps.recommended_granularity,
                None,
            )
            .expect("switch-off fallback");
        assert_eq!(conv_buf.backing(), BufferBacking::Device);
        assert_eq!(
            conv_dec,
            VmmFallbackDecision::UseConventional {
                reason: VmmFallbackReason::CapabilityRefused(VmmRefusalReason::SwitchDisabled),
            }
        );
        drop(conv_buf);

        let g = caps.recommended_granularity;
        let live_before = live_device_bytes();
        let cat_before = ledger
            .snapshot()
            .category(hooks.domain(), ResourceCategory::GlobalKv);
        let (mut vmm_db, vmm_dec) = ctx
            .allocate_vmm_or_conventional(
                VmmSwitchConfig::resolve(Some("1")).unwrap(),
                hooks.clone(),
                4 * g,
                Some(g),
            )
            .expect("vmm reserve");
        assert_eq!(vmm_db.backing(), BufferBacking::Vmm);
        assert_eq!(
            vmm_dec,
            VmmFallbackDecision::UseVmm {
                chunk_bytes: g,
                reserved_va_bytes: 4 * g,
            }
        );
        // Unleased raw access through DeviceBuffer::range MUST be refused.
        assert!(vmm_db.range(0, 64).is_err());
        assert_eq!(vmm_db.physical_device_bytes(), 0);
        assert_eq!(vmm_db.reserved_va_bytes(), 4 * g);
        assert_eq!(live_device_bytes(), live_before);
        let cat_reserved = ledger
            .snapshot()
            .category(hooks.domain(), ResourceCategory::GlobalKv);
        assert_eq!(
            cat_reserved.reserved_va_bytes - cat_before.reserved_va_bytes,
            (4 * g) as u64
        );
        assert_eq!(cat_reserved.backed_bytes, cat_before.backed_bytes);

        {
            let vmm = vmm_db.vmm_mut().expect("vmm storage");
            vmm.map_chunks(0..2, 1, &|| false).expect("grow 0..2");
            assert_eq!(vmm.accounting().committed_physical_bytes, (2 * g) as u64);
            assert_eq!(live_device_bytes(), live_before + 2 * g);
            assert_eq!(
                ledger
                    .snapshot()
                    .category(hooks.domain(), ResourceCategory::GlobalKv)
                    .backed_bytes
                    - cat_before.backed_bytes,
                (2 * g) as u64
            );

            vmm.map_chunks(2..4, 1, &|| false).expect("grow 2..4");
            assert_eq!(vmm.accounting().committed_physical_bytes, (4 * g) as u64);
            assert_eq!(live_device_bytes(), live_before + 4 * g);

            vmm.unmap_chunks(2..4, &|| false).expect("shrink 2..4");
            assert_eq!(vmm.accounting().committed_physical_bytes, (2 * g) as u64);
            assert_eq!(live_device_bytes(), live_before + 2 * g);

            vmm.close().expect("explicit close");
            assert_eq!(vmm.accounting().committed_physical_bytes, 0);
            assert_eq!(vmm.accounting().reserved_va_bytes, 0);
        }
        drop(vmm_db);
        assert_eq!(live_device_bytes(), live_before);
        let cat_after = ledger
            .snapshot()
            .category(hooks.domain(), ResourceCategory::GlobalKv);
        assert_eq!(cat_after.backed_bytes, cat_before.backed_bytes);
        assert_eq!(cat_after.reserved_va_bytes, cat_before.reserved_va_bytes);
    }

    #[test]
    fn live_vmm_cross_tenant_sanitization_zeroes_0xa5_before_publication() {
        if !device_present("live_vmm_cross_tenant_sanitization_zeroes_0xa5_before_publication") {
            return;
        }
        let ctx = CudaContext::new().expect("cuda context");
        let caps = ctx.probe_vmm();
        if !caps.supported {
            return;
        }
        let g = caps.min_granularity;
        let stream = ctx.stream().expect("stream");
        let (_ledger, hooks) = test_vmm_hooks(&ctx);
        let mut vmm = ctx.reserve_vmm(hooks, g, Some(g)).expect("reserve");
        let sample_len = g.min(64 * 1024);
        let mut host = vec![0u8; sample_len];

        for cycle in 1u64..=4 {
            let gen_a = vmm
                .map_chunks(0..1, cycle * 2 - 1, &|| false)
                .expect("map A");
            let lease_a = vmm.acquire_lease(0..g, gen_a).expect("lease A");
            // Newly mapped chunk MUST be byte-for-byte zeroed before Tenant A writes.
            vmm.read_bytes_on(&lease_a, &stream, &mut host)
                .expect("read zero head");
            assert!(
                host.iter().all(|&b| b == 0),
                "cycle {cycle}: pre-write head not zeroed"
            );
            // Tenant A fills full chunk with 0xA5 and verifies readback.
            vmm.fill_u8_on(&lease_a, &stream, 0xA5).expect("fill 0xA5");
            vmm.read_bytes_on(&lease_a, &stream, &mut host)
                .expect("read 0xA5");
            assert!(host.iter().all(|&b| b == 0xA5));
            vmm.record_lease_fence(&ctx, &lease_a, &stream)
                .expect("record fence");
            drop(lease_a);

            // Unmap and release Tenant A's physical chunk; Tenant B allocates next chunk.
            vmm.unmap_chunks(0..1, &|| false).expect("unmap A");
            let gen_b = vmm.map_chunks(0..1, cycle * 2, &|| false).expect("map B");
            let lease_b = vmm.acquire_lease(0..g, gen_b).expect("lease B");
            vmm.read_bytes_on(&lease_b, &stream, &mut host)
                .expect("read B head");
            assert!(
                host.iter().all(|&b| b == 0),
                "cycle {cycle}: Tenant B observed non-zero residue in head"
            );
            let tail_lease = vmm
                .acquire_lease((g - sample_len)..g, gen_b)
                .expect("lease B tail");
            vmm.read_bytes_on(&tail_lease, &stream, &mut host)
                .expect("read B tail");
            assert!(
                host.iter().all(|&b| b == 0),
                "cycle {cycle}: Tenant B observed non-zero residue in tail"
            );
            drop(tail_lease);
            drop(lease_b);
            vmm.unmap_chunks(0..1, &|| false).expect("unmap B");
        }
        vmm.close().expect("close");
    }

    #[test]
    fn live_vmm_multi_stream_fence_and_cuda_graph_recapture_qualification() {
        if !device_present("live_vmm_multi_stream_fence_and_cuda_graph_recapture_qualification") {
            return;
        }
        let ctx = CudaContext::new().expect("cuda context");
        let caps = ctx.probe_vmm();
        if !caps.supported {
            return;
        }
        let g = caps.min_granularity;
        let stream_a = ctx.stream().expect("stream A");
        let stream_b = ctx.stream().expect("stream B");
        let (_ledger, hooks) = test_vmm_hooks(&ctx);
        let mut vmm = ctx
            .reserve_vmm(hooks, 2 * g, Some(g))
            .expect("reserve 2 chunks");
        let gen1 = vmm.map_chunks(0..1, 1, &|| false).expect("map chunk 0");

        let words = (g / 4).min(4096);
        let range = 0..(words * 4);
        let mut out = vec![0u32; words];

        // Warm kernel eagerly before CUDA graph capture (graph.rs rule).
        {
            let warm_lease = vmm.acquire_lease(range.clone(), gen1).expect("warm lease");
            vmm.add_u32_on(&warm_lease, &stream_a, 1).expect("warm add");
            vmm.read_u32_on(&warm_lease, &stream_a, &mut out)
                .expect("warm read");
            assert!(out.iter().all(|&v| v == 1));
            vmm.fill_u8_on(&warm_lease, &stream_a, 0)
                .expect("reset warm");
            vmm.record_lease_fence(&ctx, &warm_lease, &stream_a)
                .expect("fence warm");
        }

        // Capture CUDA graph adding +7 to chunk 0 while holding a valid graph binding.
        let binding1 = vmm.graph_binding().expect("binding 1");
        let (graph1, ()) = {
            let cap_lease = vmm
                .acquire_graph_replay_lease(binding1, range.clone())
                .expect("capture lease");
            ctx.capture(
                &stream_a,
                CapturePlan {
                    pins: &[],
                    holds: Vec::new(),
                },
                || vmm.add_u32_on(&cap_lease, &stream_a, 7),
            )
            .expect("capture graph 1")
        };

        // Replay graph 3 times under valid generation lease and verify exact 21 on stream B.
        for _ in 0..3 {
            let replay_lease = vmm
                .acquire_graph_replay_lease(binding1, range.clone())
                .expect("replay lease");
            graph1.launch(&stream_a).expect("launch graph 1");
            vmm.record_lease_fence(&ctx, &replay_lease, &stream_a)
                .expect("fence replay");
        }
        stream_a.synchronize().expect("sync stream A");
        {
            let check_lease = vmm.acquire_lease(range.clone(), gen1).expect("check lease");
            vmm.read_u32_on(&check_lease, &stream_b, &mut out)
                .expect("read on stream B");
            assert!(out.iter().all(|&v| v == 21), "expected 21 after 3x +7");
            vmm.record_lease_fence(&ctx, &check_lease, &stream_b)
                .expect("fence stream B");
        }

        // Structural mutation: grow chunk 1, shrink chunk 1, then unmap+remap chunk 0.
        // Every structural mutation advances backing_generation and drains multi-stream fences.
        let gen_grown = vmm.map_chunks(1..2, 1, &|| false).expect("grow chunk 1");
        assert!(gen_grown > gen1);
        assert!(
            vmm.acquire_graph_replay_lease(binding1, range.clone())
                .is_err(),
            "stale graph binding must be rejected after grow without launching stale graph"
        );
        vmm.unmap_chunks(1..2, &|| false).expect("shrink chunk 1");
        vmm.unmap_chunks(0..1, &|| false).expect("unmap chunk 0");
        let gen_remapped = vmm.map_chunks(0..1, 2, &|| false).expect("remap chunk 0");
        assert!(gen_remapped > gen_grown);
        // Destroy stale graph explicitly before recapture.
        drop(graph1);

        // Recapture fresh graph on remapped, freshly sanitized chunk 0.
        let binding2 = vmm.graph_binding().expect("binding 2");
        assert_eq!(binding2.backing_generation, gen_remapped);
        let (graph2, ()) = {
            let cap_lease = vmm
                .acquire_graph_replay_lease(binding2, range.clone())
                .expect("recapture lease");
            ctx.capture(
                &stream_a,
                CapturePlan {
                    pins: &[],
                    holds: Vec::new(),
                },
                || vmm.add_u32_on(&cap_lease, &stream_a, 7),
            )
            .expect("recapture graph 2")
        };

        for _ in 0..2 {
            let replay_lease = vmm
                .acquire_graph_replay_lease(binding2, range.clone())
                .expect("replay 2");
            graph2.launch(&stream_a).expect("launch graph 2");
            vmm.record_lease_fence(&ctx, &replay_lease, &stream_a)
                .expect("fence replay 2");
        }
        stream_a
            .synchronize()
            .expect("sync stream A after replay 2");
        {
            let check_lease = vmm
                .acquire_lease(range.clone(), gen_remapped)
                .expect("check remapped");
            vmm.read_u32_on(&check_lease, &stream_b, &mut out)
                .expect("read remapped");
            assert!(
                out.iter().all(|&v| v == 14),
                "expected 14 on freshly sanitized remapped chunk after 2x +7"
            );
        }

        // Explicit teardown order: destroy graph first, then close VMM buffer.
        drop(graph2);
        vmm.close().expect("close vmm");
    }

    #[test]
    fn live_vmm_cross_buffer_lease_rejected_and_active_lease_fences_after_refused_unmap() {
        if !device_present(
            "live_vmm_cross_buffer_lease_rejected_and_active_lease_fences_after_refused_unmap",
        ) {
            return;
        }
        let ctx = CudaContext::new().expect("cuda context");
        let caps = ctx.probe_vmm();
        if !caps.supported {
            return;
        }
        let g = caps.min_granularity;
        let stream = ctx.stream().expect("stream");
        let (ledger, hooks_a) = test_vmm_hooks(&ctx);
        let owner_b = ledger.register_owner(ResourceOwnerKind::PagedKv, "cuda_vmm_test_b");
        let hooks_b = ledger.device_vmm_hooks(owner_b, ResourceCategory::GlobalKv);
        let mut buf_a = ctx.reserve_vmm(hooks_a, g, Some(g)).expect("reserve A");
        let mut buf_b = ctx.reserve_vmm(hooks_b, g, Some(g)).expect("reserve B");
        let gen_a = buf_a.map_chunks(0..1, 1, &|| false).expect("map A");
        let _gen_b = buf_b.map_chunks(0..1, 1, &|| false).expect("map B");

        // Lease from buffer A MUST be rejected by buffer B (Arc::ptr_eq gate identity).
        let lease_a = buf_a.acquire_lease(0..4096, gen_a).expect("lease A");
        assert!(buf_b.add_u32_on(&lease_a, &stream, 1).is_err());
        assert!(buf_b.record_lease_fence(&ctx, &lease_a, &stream).is_err());

        // Refused unmap_chunks advances backing_generation while lease_a is active; active
        // lease_a MUST still be able to attach its hardware completion fence before dropping!
        buf_a.add_u32_on(&lease_a, &stream, 3).expect("add on A");
        assert!(buf_a.unmap_chunks(0..1, &|| false).is_err());
        assert!(buf_a.backing_generation() > gen_a);
        buf_a
            .record_lease_fence(&ctx, &lease_a, &stream)
            .expect("active lease must attach fence even after refused exclusion bumped gen");
        drop(lease_a);

        // Now unmap_chunks drains the attached hardware fence and succeeds cleanly!
        buf_a
            .unmap_chunks(0..1, &|| false)
            .expect("unmap A after drain");
        buf_a.close().expect("close A");
        buf_b.close().expect("close B");
    }

    #[test]
    fn live_vmm_qualification_microbench_and_receipt() {
        if !device_present("live_vmm_qualification_microbench_and_receipt") {
            return;
        }
        let ctx = CudaContext::new().expect("cuda context");
        let caps = ctx.probe_vmm();
        if !caps.supported {
            return;
        }
        let g = caps.recommended_granularity;
        let stream = ctx.stream().expect("stream");
        let live_start = live_device_bytes();

        // 1. Conventional DeviceBuffer allocation/free latency check (100 iterations of `g` bytes).
        let conv_iters = 100usize;
        let mut conv_us = Vec::with_capacity(conv_iters);
        for _ in 0..conv_iters {
            let t0 = Instant::now();
            let buf = ctx.allocate(g).expect("conventional alloc");
            drop(buf);
            conv_us.push(t0.elapsed().as_secs_f64() * 1e6);
        }

        // 2. VMM map+sanitize, fence+drain, and unmap+release latency (16 iterations).
        let vmm_iters = 16usize;
        let mut map_us = Vec::with_capacity(vmm_iters);
        let mut drain_fence_us = Vec::with_capacity(vmm_iters);
        let mut unmap_us = Vec::with_capacity(vmm_iters);
        let (_ledger, hooks) = test_vmm_hooks(&ctx);
        let mut vmm = ctx.reserve_vmm(hooks, 2 * g, Some(g)).expect("reserve");
        for i in 0..vmm_iters {
            let t_map = Instant::now();
            let generation = vmm
                .map_chunks(0..1, (i + 1) as u64, &|| false)
                .expect("map");
            map_us.push(t_map.elapsed().as_secs_f64() * 1e6);

            let t_fence = Instant::now();
            let lease = vmm.acquire_lease(0..4096, generation).expect("lease");
            vmm.add_u32_on(&lease, &stream, 1).expect("add");
            vmm.record_lease_fence(&ctx, &lease, &stream)
                .expect("fence");
            drop(lease);
            drain_fence_us.push(t_fence.elapsed().as_secs_f64() * 1e6);

            let t_unmap = Instant::now();
            vmm.unmap_chunks(0..1, &|| false).expect("unmap");
            unmap_us.push(t_unmap.elapsed().as_secs_f64() * 1e6);
        }

        // 3. CUDA graph capture/recapture and replay latency (8 iterations).
        let generation = vmm.map_chunks(0..1, 99, &|| false).expect("map for graph");
        let range = 0..4096;
        // Warm kernel once eagerly.
        {
            let warm = vmm.acquire_lease(range.clone(), generation).expect("warm");
            vmm.add_u32_on(&warm, &stream, 1).expect("warm launch");
            stream.synchronize().expect("warm sync");
        }
        let mut recapture_us = Vec::with_capacity(8);
        let mut replay_us = Vec::with_capacity(8);
        for _ in 0..8 {
            let binding = vmm.graph_binding().expect("binding");
            let t_cap = Instant::now();
            let (graph, ()) = {
                let lease = vmm
                    .acquire_graph_replay_lease(binding, range.clone())
                    .expect("cap lease");
                ctx.capture(
                    &stream,
                    CapturePlan {
                        pins: &[],
                        holds: Vec::new(),
                    },
                    || vmm.add_u32_on(&lease, &stream, 1),
                )
                .expect("capture")
            };
            recapture_us.push(t_cap.elapsed().as_secs_f64() * 1e6);

            let t_rep = Instant::now();
            let lease = vmm
                .acquire_graph_replay_lease(binding, range.clone())
                .expect("rep lease");
            graph.launch(&stream).expect("replay");
            stream.synchronize().expect("sync replay");
            drop(lease);
            replay_us.push(t_rep.elapsed().as_secs_f64() * 1e6);
            drop(graph);
        }

        vmm.close().expect("close");
        drop(vmm);
        drop(stream);
        let live_end = live_device_bytes();
        assert_eq!(live_end, live_start, "LIVE_BYTES conservation violated");

        fn stats(mut xs: Vec<f64>) -> (f64, f64, f64) {
            xs.sort_by(|a, b| a.total_cmp(b));
            let p50 = xs[xs.len() / 2];
            let mean = xs.iter().sum::<f64>() / xs.len() as f64;
            let max = *xs.last().unwrap_or(&0.0);
            (p50, mean, max)
        }

        let (conv_p50, conv_mean, conv_max) = stats(conv_us);
        let (map_p50, map_mean, map_max) = stats(map_us);
        let (fence_p50, fence_mean, fence_max) = stats(drain_fence_us);
        let (unmap_p50, unmap_mean, unmap_max) = stats(unmap_us);
        let (cap_p50, cap_mean, cap_max) = stats(recapture_us);
        let (rep_p50, rep_mean, rep_max) = stats(replay_us);

        let receipt = serde_json::json!({
            "schema": "fifi.cuda_vmm_substrate_qual.v1",
            "device_ordinal": caps.device_ordinal,
            "compute_capability": caps.compute_capability,
            "sm_count": caps.sm_count,
            "integrated": caps.integrated,
            "min_granularity_bytes": caps.min_granularity,
            "recommended_granularity_bytes": caps.recommended_granularity,
            "size_of_device_buffer_bytes": std::mem::size_of::<DeviceBuffer>(),
            "size_of_buffer_storage_bytes": std::mem::size_of::<BufferStorage>(),
            "live_bytes_before": live_start,
            "live_bytes_after": live_end,
            "live_bytes_delta": live_end.saturating_sub(live_start),
            "conventional_alloc_free_us": { "iters": conv_iters, "bytes": g, "p50": conv_p50, "mean": conv_mean, "max": conv_max },
            "vmm_map_sanitize_us": { "iters": vmm_iters, "bytes": g, "p50": map_p50, "mean": map_mean, "max": map_max },
            "vmm_lease_fence_us": { "iters": vmm_iters, "p50": fence_p50, "mean": fence_mean, "max": fence_max },
            "vmm_unmap_release_us": { "iters": vmm_iters, "bytes": g, "p50": unmap_p50, "mean": unmap_mean, "max": unmap_max },
            "cuda_graph_recapture_us": { "iters": 8, "p50": cap_p50, "mean": cap_mean, "max": cap_max },
            "cuda_graph_replay_sync_us": { "iters": 8, "p50": rep_p50, "mean": rep_mean, "max": rep_max }
        });
        if let Ok(path) = std::env::var("FIFI_C1_VMM_RECEIPT_PATH") {
            let trimmed = path.trim();
            if !trimmed.is_empty() {
                std::fs::write(trimmed, serde_json::to_string_pretty(&receipt).unwrap())
                    .expect("write VMM qualification receipt");
            }
        }
        eprintln!("VMM_QUAL_RECEIPT={receipt}");
    }
}
