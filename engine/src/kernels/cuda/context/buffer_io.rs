//! The allocate entry and the stream-ordered ranged reads and writes of a device
//! buffer that the resident step uses.
//!
//! The resident step keeps its state in buffers it allocates itself and moves
//! bytes in and out of them between stream work. Invariants:
//!
//! - [`CudaContext::allocate`] makes an uninitialized allocation that shares the lease of the
//!   context and counts in the live bytes like every buffer.
//! - [`DeviceBuffer::read_at`] and [`DeviceBuffer::write_at`] take the stream that owns the work on
//!   the buffer. The copy is queued on that stream, so it runs after everything queued there
//!   earlier. The call synchronizes that stream before it returns. The order is part of the call,
//!   not a rule for the caller. A kernel queued on the stream that writes the buffer is finished
//!   before a `read_at` on the same stream returns its bytes. A `write_at` lands after the queued
//!   work that precedes it.
//! - Work queued on another stream is not waited for. A caller that moves bytes between streams
//!   joins them with events first ([`super::stream`]).
//! - Both calls are blocking, run inside the dispatch guard, and need no context. A buffer owns its
//!   lease, and the stream must hold the same one.
//! - Every range is proved in bounds here, before any native call. Thus a caller mistake is a
//!   `BadRequest` and never a terminal adapter failure. `native::resident` checks it again.
//! - Pageable copies use owned chunks of at most 64 MiB. A failed fence retains that storage
//!   until process exit. A failed D2H chunk never reaches the caller.
//! - [`DeviceBuffer::zero_at`] is the fill counterpart of `write_at` for known-zero bytes: one
//!   stream-ordered device-side memset, no host staging and no wait. It exists so the state clears
//!   never need pageable copies (or their syncs) at all.

use super::graph::ensure_closed;
use super::stream::{DeviceStream, same_adapter};
use super::{
    BufferStorage, CHUNK_LIMIT, CudaContext, DeviceBuffer, DeviceRange, device_error, enter_on,
};
use crate::EngError;
use crate::kernels::cuda::native::resident::{self, RawRange, RawStream};
use crate::kernels::cuda::native::{self, DeviceFailure};
use crate::kernels::cuda::{TERMINAL, ensure_usable};
use crate::kernels::vmm_core::VmmBackingLease;

/// Successful public allocation and ranged copy requests, not physical CUDA calls.
/// Uploads and other copy paths are outside this test-only observer.
#[cfg(test)]
#[derive(Clone, Debug, Default)]
pub(crate) struct BufferRequests {
    pub(crate) allocations: std::collections::BTreeMap<usize, usize>,
    pub(crate) ranged_h2d: std::collections::BTreeMap<usize, usize>,
    pub(crate) ranged_d2h: std::collections::BTreeMap<usize, usize>,
    /// Stream-ordered device-side fills ([`DeviceBuffer::zero_at`]), by size: the state
    /// clears must land here and leave `ranged_h2d` empty.
    pub(crate) memsets: std::collections::BTreeMap<usize, usize>,
}

#[cfg(test)]
thread_local! {
    static TEST_HEALTH_FAULT: std::cell::RefCell<std::collections::BTreeMap<usize, (usize, u32)>> =
        const { std::cell::RefCell::new(std::collections::BTreeMap::new()) };
    static SCALAR_READ_REQUESTS: std::cell::RefCell<std::collections::BTreeMap<usize, usize>> =
        const { std::cell::RefCell::new(std::collections::BTreeMap::new()) };
    static BUFFER_REQUESTS: std::cell::RefCell<std::collections::BTreeMap<usize, BufferRequests>> =
        const { std::cell::RefCell::new(std::collections::BTreeMap::new()) };
}

#[cfg(test)]
fn record_allocation(lease: usize, bytes: usize) {
    BUFFER_REQUESTS.with_borrow_mut(|counts| {
        *counts
            .entry(lease)
            .or_default()
            .allocations
            .entry(bytes)
            .or_default() += 1;
    });
}

#[cfg(test)]
fn record_ranged_h2d(lease: usize, bytes: usize) {
    BUFFER_REQUESTS.with_borrow_mut(|counts| {
        *counts
            .entry(lease)
            .or_default()
            .ranged_h2d
            .entry(bytes)
            .or_default() += 1;
    });
}

#[cfg(test)]
fn record_memset(lease: usize, bytes: usize) {
    BUFFER_REQUESTS.with_borrow_mut(|counts| {
        *counts
            .entry(lease)
            .or_default()
            .memsets
            .entry(bytes)
            .or_default() += 1;
    });
}

#[cfg(test)]
fn take_health_fault(lease: usize, reads: usize) -> Option<(usize, u32)> {
    let current =
        SCALAR_READ_REQUESTS.with_borrow(|counts| counts.get(&lease).copied().unwrap_or(0));
    TEST_HEALTH_FAULT.with_borrow_mut(|faults| {
        let &(target, status) = faults.get(&lease)?;
        let distance = target.checked_sub(current)?;
        if distance == 0 || distance > reads {
            return None;
        }
        faults.remove(&lease);
        Some((distance - 1, status))
    })
}

impl CudaContext {
    #[cfg(all(test, feature = "native-cuda", target_os = "linux"))]
    pub(crate) fn buffer_requests(&self) -> BufferRequests {
        BUFFER_REQUESTS.with_borrow(|counts| {
            counts
                .get(&(std::rc::Rc::as_ptr(&self.lease) as usize))
                .cloned()
                .unwrap_or_default()
        })
    }

    #[cfg(test)]
    pub(crate) fn scalar_read_requests(&self) -> usize {
        SCALAR_READ_REQUESTS.with_borrow(|counts| {
            counts
                .get(&(std::rc::Rc::as_ptr(&self.lease) as usize))
                .copied()
                .unwrap_or(0)
        })
    }

    /// Queues equal byte ranges between distinct allocations, without waiting or capturing.
    pub(crate) fn copy_device(
        &self,
        stream: &DeviceStream,
        source: DeviceRange<'_>,
        destination: DeviceRange<'_>,
    ) -> Result<(), EngError> {
        self.ensure_usable()?;
        ensure_closed("a device copy")?;
        if source.bytes() != destination.bytes() {
            return Err(EngError::BadRequest(
                "device copies need equal byte ranges".into(),
            ));
        }
        let same_buf = std::ptr::eq(source.buffer(), destination.buffer());
        if same_buf
            && !(source.is_arena_slice()
                && destination.is_arena_slice()
                && !source.overlaps(&destination))
        {
            return Err(EngError::BadRequest(
                "device copies need distinct allocations".into(),
            ));
        }
        let source = self.raw_range(&source)?;
        let destination = self.raw_range(&destination)?;
        self.launch_on(stream, |raw| {
            if same_buf {
                resident::copy_d2d_nonoverlapping_async(source, destination, raw)
            } else {
                resident::copy_d2d_async(source, destination, raw)
            }
        })
    }

    /// Queues an asynchronous device-to-device copy between two strictly non-overlapping byte
    /// ranges inside the same allocation (or distinct allocations). The call enforces active VMM
    /// backing leases for either range that targets a VMM-backed buffer.
    pub(crate) fn copy_device_nonoverlapping(
        &self,
        stream: &DeviceStream,
        source: DeviceRange<'_>,
        destination: DeviceRange<'_>,
    ) -> Result<(), EngError> {
        self.ensure_usable()?;
        ensure_closed("a device copy")?;
        if source.bytes() != destination.bytes() {
            return Err(EngError::BadRequest(
                "device copies need equal byte ranges".into(),
            ));
        }
        if source.overlaps(&destination) {
            return Err(EngError::BadRequest(
                "in-place device copies require strictly non-overlapping byte ranges".into(),
            ));
        }
        let source = self.raw_range(&source)?;
        let destination = self.raw_range(&destination)?;
        self.launch_on(stream, |raw| {
            resident::copy_d2d_nonoverlapping_async(source, destination, raw)
        })
    }

    /// The capture-legal form of [`Self::copy_device`]: the same launch-only D2D enqueue, allowed
    /// inside an open capture window, where it becomes a memcpy node of the graph. CONTRACT: the
    /// caller pins both allocations for the whole life of any graph that records the copy (a graph
    /// bakes their addresses in). Thus the ordinary [`Self::copy_device`] stays closed to capture,
    /// and only callers that own their pinning use this form.
    pub(crate) fn copy_device_pinned(
        &self,
        stream: &DeviceStream,
        source: DeviceRange<'_>,
        destination: DeviceRange<'_>,
    ) -> Result<(), EngError> {
        self.ensure_usable()?;
        if source.bytes() != destination.bytes() {
            return Err(EngError::BadRequest(
                "device copies need equal byte ranges".into(),
            ));
        }
        if source.overlaps(&destination) {
            return Err(EngError::BadRequest(
                "device copies need non-overlapping ranges".into(),
            ));
        }
        let source = self.raw_range(&source)?;
        let destination = self.raw_range(&destination)?;
        self.launch_on(stream, |raw| {
            resident::copy_d2d_nonoverlapping_async(source, destination, raw)
        })
    }

    /// Queues an asynchronous cross-context peer copy between `self` and `peer_ctx` on `stream`
    /// (closed during CUDA graph capture). Supports both `self -> peer_ctx` and `peer_ctx -> self`.
    #[cfg_attr(
        not(test),
        allow(
            dead_code,
            reason = "bidirectional cross-context peer copy helper; peer_tier uses directional copy_to_peer and copy_from_peer"
        )
    )]
    pub(crate) fn copy_peer_device(
        &self,
        peer_ctx: &CudaContext,
        stream: &DeviceStream,
        source: DeviceRange<'_>,
        destination: DeviceRange<'_>,
    ) -> Result<(), EngError> {
        if std::rc::Rc::ptr_eq(&self.lease, &source.buffer().lease) {
            self.enqueue_peer_copy(peer_ctx, self, peer_ctx, stream, source, destination)
        } else if std::rc::Rc::ptr_eq(&peer_ctx.lease, &source.buffer().lease) {
            self.enqueue_peer_copy(peer_ctx, peer_ctx, self, stream, source, destination)
        } else {
            Err(EngError::BadRequest(
                "the CUDA source buffer belongs to another adapter".to_owned(),
            ))
        }
    }

    /// Queues an asynchronous peer copy from `source` (owned by `self`) into `destination`
    /// (owned by `peer_ctx`) on `stream`.
    pub(crate) fn copy_to_peer(
        &self,
        peer_ctx: &CudaContext,
        stream: &DeviceStream,
        source: DeviceRange<'_>,
        destination: DeviceRange<'_>,
    ) -> Result<(), EngError> {
        self.enqueue_peer_copy(peer_ctx, self, peer_ctx, stream, source, destination)
    }

    /// Queues an asynchronous peer copy from `source` (owned by `peer_ctx`) into `destination`
    /// (owned by `self`) on `stream`.
    pub(crate) fn copy_from_peer(
        &self,
        peer_ctx: &CudaContext,
        stream: &DeviceStream,
        source: DeviceRange<'_>,
        destination: DeviceRange<'_>,
    ) -> Result<(), EngError> {
        self.enqueue_peer_copy(peer_ctx, peer_ctx, self, stream, source, destination)
    }

    fn enqueue_peer_copy(
        &self,
        peer_ctx: &CudaContext,
        src_ctx: &CudaContext,
        dst_ctx: &CudaContext,
        stream: &DeviceStream,
        source: DeviceRange<'_>,
        destination: DeviceRange<'_>,
    ) -> Result<(), EngError> {
        self.ensure_usable()?;
        peer_ctx.ensure_usable()?;
        ensure_closed("a peer device copy")?;
        if source.bytes() == 0 || source.bytes() != destination.bytes() {
            return Err(EngError::BadRequest(
                "peer device copies need equal non-zero byte ranges".into(),
            ));
        }
        if std::ptr::eq(source.buffer(), destination.buffer()) {
            return Err(EngError::BadRequest(
                "peer device copies need distinct allocations".into(),
            ));
        }
        if !std::rc::Rc::ptr_eq(&self.lease, stream.lease())
            && !std::rc::Rc::ptr_eq(&peer_ctx.lease, stream.lease())
        {
            return Err(EngError::BadRequest(
                "the CUDA stream belongs to another adapter".to_owned(),
            ));
        }
        let src_raw = src_ctx.raw_range(&source)?;
        let dst_raw = dst_ctx.raw_range(&destination)?;
        stream.next_enqueue()?;
        let stream_raw = stream.raw()?;
        let _dispatch = enter_on(stream.lease().device())?;
        native::peer_probe::copy_peer_async(
            dst_raw,
            dst_ctx.lease.device(),
            src_raw,
            src_ctx.lease.device(),
            stream_raw,
        )
        .map_err(|status| {
            let stage = if status < 0 {
                native::STAGE_NONE
            } else {
                native::STAGE_COPY
            };
            device_error(DeviceFailure { status, stage })
        })?;
        stream.note_enqueue();
        Ok(())
    }

    /// Allocates `bytes` of uninitialized device memory that shares this context's lease.
    ///
    /// Returns `BadRequest` for zero bytes (the adapter would reject it with a status that latches
    /// the backend). Returns `MemoryPlan` for bytes that the device cannot hold.
    pub(crate) fn allocate(&self, bytes: usize) -> Result<DeviceBuffer, EngError> {
        self.ensure_usable()?;
        if bytes == 0 {
            return Err(EngError::BadRequest(
                "cuda allocate of zero bytes".to_owned(),
            ));
        }
        let buffer = self.alloc(bytes)?;
        #[cfg(test)]
        record_allocation(std::rc::Rc::as_ptr(&self.lease) as usize, bytes);
        Ok(buffer)
    }

    /// Allocates and device-zeroes one buffer without staging host zeros.
    pub(crate) fn allocate_zeroed(&self, bytes: usize) -> Result<DeviceBuffer, EngError> {
        let [buf] = self.allocate_zeroed_array([bytes])?;
        Ok(buf)
    }

    /// Allocates and zeroes a fixed-count batch on one temporary stream without host zero vectors,
    /// synchronizing even on partial error so no buffer drops or recycles while memset is in
    /// flight.
    pub(crate) fn allocate_zeroed_array<const N: usize>(
        &self,
        sizes: [usize; N],
    ) -> Result<[DeviceBuffer; N], EngError> {
        let zeroed = self.allocate_zeroed_batch(&sizes)?;
        Ok(zeroed
            .try_into()
            .unwrap_or_else(|_| unreachable!("zeroed batch preserves requested length")))
    }

    fn allocate_zeroed_batch(&self, sizes: &[usize]) -> Result<Vec<DeviceBuffer>, EngError> {
        self.ensure_usable()?;
        if !validate_zeroed_batch_sizes(sizes)? {
            return Ok(Vec::new());
        }
        let stream = self.stream()?;
        let mut zeroed = Vec::with_capacity(sizes.len());
        let zero_res = (|| -> Result<(), EngError> {
            for &bytes in sizes {
                let buf = self.allocate(bytes)?;
                buf.zero_at(&stream, 0, bytes)?;
                zeroed.push(buf);
            }
            Ok(())
        })();
        let sync_res = stream.synchronize();
        zero_res?;
        sync_res?;
        Ok(zeroed)
    }

    /// An allocation-free buffer of this context: the mixed profile's
    /// placeholder for a plane that carries nothing ("q8k" has no V scale
    /// plane). Distinct from [`Self::allocate`], which refuses zero bytes.
    #[cfg(all(feature = "native-cuda", target_os = "linux"))]
    #[cfg_attr(
        not(test),
        allow(
            dead_code,
            reason = "launched by the staged Flint GGUF frame and tests only"
        )
    )]
    pub(crate) fn empty_buffer(&self) -> Result<DeviceBuffer, EngError> {
        self.ensure_usable()?;
        Ok(DeviceBuffer::empty(&self.lease))
    }
}

impl DeviceBuffer {
    /// Copies `out.len()` bytes from byte `offset` of the buffer into `out`, behind the work queued
    /// on `stream`. The call returns after `out` holds them. On failure, only fully completed
    /// chunks may have been written to `out`.
    ///
    /// Returns `BadRequest` for an empty `out`, a range past the buffer, a
    /// stream of another adapter or a buffer that was already freed.
    pub(crate) fn read_at(
        &self,
        stream: &DeviceStream,
        offset: usize,
        out: &mut [u8],
    ) -> Result<(), EngError> {
        let vmm_lease = self.acquire_sync_vmm_lease(stream, "read", offset, out.len())?;
        self.io_range_with_lease(stream, "read", offset, out.len(), vmm_lease.as_ref())?;
        crate::kernels::sync_guard::check_host_sync("cuda.buffer.read_at")?;
        super::stream::note_blocking();
        #[cfg(test)]
        if out.len() == 4
            && let Some((_, status)) =
                take_health_fault(std::rc::Rc::as_ptr(&self.lease) as usize, 1)
        {
            self.write_at(stream, offset, &status.to_ne_bytes())?;
        }
        let mut staging = pageable_staging(out.len())?;
        for (index, chunk) in out.chunks_mut(CHUNK_LIMIT).enumerate() {
            staging.resize(chunk.len(), 0);
            let range = self.io_range_with_lease(
                stream,
                "read",
                offset + index * CHUNK_LIMIT,
                chunk.len(),
                vmm_lease.as_ref(),
            )?;
            staging = run_ordered(stream, |raw| {
                resident::copy_d2h_pageable(range, staging, raw)
            })?;
            chunk.copy_from_slice(&staging);
        }
        drop(vmm_lease);
        #[cfg(test)]
        BUFFER_REQUESTS.with_borrow_mut(|counts| {
            *counts
                .entry(std::rc::Rc::as_ptr(&self.lease) as usize)
                .or_default()
                .ranged_d2h
                .entry(out.len())
                .or_default() += 1;
        });
        #[cfg(test)]
        if out.len() == 4 {
            SCALAR_READ_REQUESTS.with_borrow_mut(|counts| {
                *counts
                    .entry(std::rc::Rc::as_ptr(&self.lease) as usize)
                    .or_default() += 1;
            });
        }
        Ok(())
    }

    /// Copies `bytes` into the buffer at byte `offset`, behind the work queued on `stream`,
    /// and returns after the copy finished.
    ///
    /// Returns `BadRequest` for the conditions of [`Self::read_at`].
    pub(crate) fn write_at(
        &self,
        stream: &DeviceStream,
        offset: usize,
        bytes: &[u8],
    ) -> Result<(), EngError> {
        let vmm_lease = self.acquire_sync_vmm_lease(stream, "write", offset, bytes.len())?;
        self.io_range_with_lease(stream, "write", offset, bytes.len(), vmm_lease.as_ref())?;
        crate::kernels::sync_guard::check_host_sync("cuda.buffer.write_at")?;
        super::stream::note_blocking();
        let mut staging = pageable_staging(bytes.len())?;
        for (index, chunk) in bytes.chunks(CHUNK_LIMIT).enumerate() {
            staging.clear();
            staging.extend_from_slice(chunk);
            let range = self.io_range_with_lease(
                stream,
                "write",
                offset + index * CHUNK_LIMIT,
                chunk.len(),
                vmm_lease.as_ref(),
            )?;
            staging = run_ordered(stream, |raw| {
                resident::copy_h2d_pageable(range, staging, raw)
            })?;
        }
        drop(vmm_lease);
        #[cfg(test)]
        record_ranged_h2d(std::rc::Rc::as_ptr(&self.lease) as usize, bytes.len());
        Ok(())
    }

    /// Enqueues `bytes` into the buffer at byte `offset` behind the work queued on `stream`
    /// and returns without waiting for the copy. The next work on the stream sees it. The caller's
    /// bytes must stay valid and unchanged until `stream` completes the copy. `cudaMemcpyAsync` on
    /// a **pageable** source is fully consumed before this returns (reuse/drop is then fine).
    /// However, a **pinned** source is re-read by the DMA engine after return. The pinned source
    /// may not be freed, moved or written until the stream's next synchronization point. The
    /// expert-bank refills rely on this: they enqueue the store's pinned record slices. The store
    /// is immutable and process-long-lived (leaked by the server), while tests end on readbacks
    /// that drain the stream. That immutability is enforced, not just conventional:
    /// `PartStore::pin` seals the store and its writers refuse afterwards.
    ///
    /// Returns `BadRequest` for the conditions of [`Self::read_at`].
    pub(crate) fn write_at_enqueue(
        &self,
        stream: &DeviceStream,
        offset: usize,
        bytes: &[u8],
    ) -> Result<(), EngError> {
        let range = self.io_range(stream, "write", offset, bytes.len())?;
        let raw = stream.raw()?;
        let _dispatch = enter_on(stream.lease().device())?;
        resident::copy_h2d_enqueue(range, bytes, raw).map_err(device_error)?;
        stream.note_enqueue();
        #[cfg(test)]
        record_ranged_h2d(std::rc::Rc::as_ptr(&self.lease) as usize, bytes.len());
        Ok(())
    }

    /// Enqueues a device-side zero fill of `bytes` at byte `offset`, behind the work queued on
    /// `stream`, and returns without waiting. The next work on the stream sees the zeros. The state
    /// clears of `family::qwen::qwen36` ride this, so a boot or reset never pages host zeros
    /// through `copy_h2d_pageable` and its blocking per-chunk sync.
    ///
    /// Returns `BadRequest` for the conditions of [`Self::read_at`]. A rejected enqueue from the
    /// adapter is terminal like every native failure.
    pub(crate) fn zero_at(
        &self,
        stream: &DeviceStream,
        offset: usize,
        bytes: usize,
    ) -> Result<(), EngError> {
        let range = self.io_range(stream, "write", offset, bytes)?;
        let raw = stream.raw()?;
        let _dispatch = enter_on(stream.lease().device())?;
        resident::memset_async(range, 0, raw).map_err(device_error)?;
        stream.note_enqueue();
        #[cfg(test)]
        record_memset(std::rc::Rc::as_ptr(&self.lease) as usize, bytes);
        Ok(())
    }

    /// Enqueues a device-side zero fill over a leased VMM range (or a conventional buffer for a
    /// `None` `lease`). Caller MUST record a completion fence onto `lease` before releasing it.
    pub(crate) fn zero_at_leased(
        &self,
        stream: &DeviceStream,
        offset: usize,
        bytes: usize,
        lease: Option<&VmmBackingLease>,
    ) -> Result<(), EngError> {
        let range = self.io_range_with_lease(stream, "write", offset, bytes, lease)?;
        let raw = stream.raw()?;
        let _dispatch = enter_on(stream.lease().device())?;
        resident::memset_async(range, 0, raw).map_err(device_error)?;
        stream.note_enqueue();
        #[cfg(test)]
        record_memset(std::rc::Rc::as_ptr(&self.lease) as usize, bytes);
        Ok(())
    }

    fn acquire_sync_vmm_lease(
        &self,
        stream: &DeviceStream,
        what: &str,
        offset: usize,
        len: usize,
    ) -> Result<Option<VmmBackingLease>, EngError> {
        let BufferStorage::Vmm(vmm) = &self.storage else {
            return Ok(None);
        };
        ensure_usable(&TERMINAL)?;
        ensure_closed("a ranged copy")?;
        same_adapter(&self.lease, stream.lease(), "stream")?;
        if len == 0 {
            return Err(EngError::BadRequest(format!(
                "the CUDA {what} of an empty slice"
            )));
        }
        let end = offset.checked_add(len).ok_or_else(|| {
            EngError::BadRequest(format!(
                "the CUDA {what} of {len} bytes at offset {offset} overflows usize"
            ))
        })?;
        vmm.acquire_lease(offset..end, vmm.backing_generation())
            .map(Some)
    }

    /// The checks both calls share, then the native view of the range.
    fn io_range(
        &self,
        stream: &DeviceStream,
        what: &str,
        offset: usize,
        len: usize,
    ) -> Result<RawRange<'_>, EngError> {
        self.io_range_with_lease(stream, what, offset, len, None)
    }

    fn io_range_with_lease<'b>(
        &'b self,
        stream: &DeviceStream,
        what: &str,
        offset: usize,
        len: usize,
        lease: Option<&'b VmmBackingLease>,
    ) -> Result<RawRange<'b>, EngError> {
        if let Some((backing, base_offset, slice_len)) = self.arena_slice_parts() {
            ensure_usable(&TERMINAL)?;
            ensure_closed("a ranged copy")?;
            same_adapter(&self.lease, stream.lease(), "stream")?;
            if len == 0 {
                return Err(EngError::BadRequest(format!(
                    "the CUDA {what} of an empty slice"
                )));
            }
            if offset.checked_add(len).is_none_or(|end| end > slice_len) {
                return Err(EngError::BadRequest(format!(
                    "the CUDA {what} of {len} bytes at offset {offset} lies outside a buffer of {slice_len} bytes"
                )));
            }
            return backing.io_range_with_lease(stream, what, base_offset + offset, len, None);
        }
        ensure_usable(&TERMINAL)?;
        ensure_closed("a ranged copy")?;
        same_adapter(&self.lease, stream.lease(), "stream")?;
        if len == 0 {
            return Err(EngError::BadRequest(format!(
                "the CUDA {what} of an empty slice"
            )));
        }
        if let BufferStorage::Vmm(vmm) = &self.storage {
            let lease = lease.ok_or_else(|| {
                EngError::BadRequest(
                    "VMM-backed CUDA buffers require an active VmmBackingLease".to_owned(),
                )
            })?;
            if lease.is_strided() {
                return Err(EngError::BadRequest(
                    "linear CUDA transfer refused on strided VMM lease".to_owned(),
                ));
            }
            vmm.validate_submission_range(lease, offset, len)?;
            return RawRange::new_leased_vmm(vmm.va_base(), vmm.reserved_va_bytes(), offset, len)
                .ok_or_else(|| {
                    EngError::BadRequest(format!(
                        "the CUDA {what} of {len} bytes at offset {offset} lies outside a VMM buffer of {} bytes",
                        vmm.reserved_va_bytes()
                    ))
                });
        }
        let device = self
            .raw_view()
            .ok_or_else(|| EngError::BadRequest("the CUDA buffer was already freed".to_owned()))?;
        // `RawRange::new` refuses a range past the end, including an offset sum
        // that overflows; `len` is not 0 here, so `None` means "outside".
        RawRange::new(device, offset, len).ok_or_else(|| {
            EngError::BadRequest(format!(
                "the CUDA {what} of {len} bytes at offset {offset} lies outside a buffer of {} bytes",
                device.bytes()
            ))
        })
    }
}

/// Two adapter leases need at most 128 MiB of staging, including retained storage.
/// Allocation is fallible, and caller-borrowed host pointers never reach CUDA.
fn pageable_staging(bytes: usize) -> Result<Vec<u8>, EngError> {
    crate::alloc_zeroed_bytes(
        "cuda allocate: pageable copy staging",
        bytes.min(CHUNK_LIMIT),
    )
}

/// The native Rust wrapper owns the bytes through copy and fence, even on error.
fn run_ordered(
    stream: &DeviceStream,
    copy: impl FnOnce(&RawStream) -> Result<Vec<u8>, DeviceFailure>,
) -> Result<Vec<u8>, EngError> {
    let raw = stream.raw()?;
    let _dispatch = enter_on(stream.lease().device())?;
    let completed = copy(raw).map_err(device_error)?;
    stream.note_enqueue();
    Ok(completed)
}

fn validate_zeroed_batch_sizes(sizes: &[usize]) -> Result<bool, EngError> {
    if sizes.is_empty() {
        return Ok(false);
    }
    if sizes.contains(&0) {
        return Err(EngError::BadRequest(
            "cuda allocate of zero bytes".to_owned(),
        ));
    }
    Ok(true)
}

#[cfg(test)]
mod tests;
