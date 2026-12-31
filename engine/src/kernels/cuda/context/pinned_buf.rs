//! Owned page-locked storage for stream-ordered device/host transfers.
//!
//! WHAT: [`PinnedBuf`] generalises [`super::pinned::PinnedWord`] from 8 bytes to any size. It also
//! generalises from one copy to several copies into disjoint ranges before one event. WHY: the
//! tiered step reads the normed row, router ids, and router weights of every layer back to the host
//! (about 8 KB). It must do so without a caller convention that makes a safe API unsound.
//!
//! Soundness is enforced, not documented. Both pinned copy entries take `&mut PinnedBuf` and record
//! the stream id and sequence of the LAST transfer. Host reads and writes refuse while a transfer
//! is outstanding. [`PinnedBuf::wait`] clears the outstanding state only for an event recorded on
//! that stream at or after the last copy, after synchronizing it. All copies in flight must share
//! one stream (a copy on another stream is refused), so one event proves them all. Dropping the
//! buffer goes through [`super::stream::release`]. The native free waits for the whole device
//! first. On a failed wait, nothing is freed (the pages are leaked) and the backend latches
//! terminal, exactly as for the pinned word.
//!
//! The memory is zeroed at allocation, so a read of an untouched range returns zeros
//! rather than indeterminate bytes. Inside a capture window the buffer can neither be allocated
//! nor copied into. The buffer is `!Send` and `!Sync`.

use std::{marker::PhantomData, rc::Rc, sync::atomic::Ordering};

use super::graph::{ensure_closed, run_or_defer};
use super::stream::{DeviceEvent, DeviceStream, release, same_adapter};
use super::{CudaContext, DeviceRange, LIVE_PINNED, device_error};
use crate::EngError;
use crate::kernels::cuda::guard::Lease;
#[cfg(test)]
use crate::kernels::cuda::native::resident::RawRange;
use crate::kernels::cuda::native::resident::{self, RawPinned};
use crate::kernels::cuda::{TERMINAL, ensure_usable, terminal_refusal};

/// Page-locked host memory of `bytes` bytes owned by a [`CudaContext`].
pub(crate) struct PinnedBuf {
    raw: Option<RawPinned>,
    lease: Rc<Lease>,
    bytes: usize,
    /// Stream id and sequence of the last transfer that no waited event has covered yet.
    pending: Option<(u64, u64)>,
    /// Whether a device-to-host copy ever targeted this buffer. The host can view a buffer that the
    /// device only reads while host-to-device copies are in flight.
    device_written: bool,
    _thread_confined: PhantomData<*const ()>,
}

fn refuse(what: impl Into<String>) -> EngError {
    EngError::BadRequest(what.into())
}

impl CudaContext {
    /// Allocates `bytes` (at least one) of zeroed page-locked host memory.
    pub(crate) fn pinned_buf(&self, bytes: usize) -> Result<PinnedBuf, EngError> {
        self.ensure_usable()?;
        ensure_closed("a pinned buffer allocation")?;
        if bytes == 0 {
            return Err(refuse("the CUDA pinned buffer needs at least one byte"));
        }
        let _dispatch = self.enter()?;
        let raw = resident::pinned_alloc(bytes).map_err(device_error)?;
        resident::pinned_zero(&raw);
        LIVE_PINNED.fetch_add(bytes, Ordering::AcqRel);
        Ok(PinnedBuf {
            raw: Some(raw),
            lease: Rc::clone(&self.lease),
            bytes,
            pending: None,
            device_written: false,
            _thread_confined: PhantomData,
        })
    }

    /// Queues a copy of `src` into `dst` at byte `dst_offset` on `stream`, behind the work queued
    /// earlier on it. The copy has not finished on return.
    ///
    /// Returns `BadRequest` for an empty `src`, a range that ends past `dst`, or a call inside a
    /// capture window. It also returns that error for a stream, buffer, or pinned buffer of another
    /// adapter. It also refuses a copy while an earlier copy into `dst` is outstanding on ANOTHER
    /// stream (one event could not cover both).
    pub(crate) fn copy_to_pinned(
        &self,
        stream: &DeviceStream,
        src: DeviceRange<'_>,
        dst: &mut PinnedBuf,
        dst_offset: usize,
    ) -> Result<(), EngError> {
        self.ensure_usable()?;
        // The bookkeeping below (`pending`) would advance for a copy that did not run.
        ensure_closed("a pinned copy")?;
        same_adapter(&self.lease, &dst.lease, "pinned buffer")?;
        same_adapter(&self.lease, stream.lease(), "stream")?;
        let fits = dst_offset
            .checked_add(src.bytes())
            .is_some_and(|end| end <= dst.bytes);
        if src.bytes() == 0 || !fits {
            return Err(refuse(format!(
                "the CUDA pinned copy of {} bytes at offset {dst_offset} lies outside a pinned buffer of {} bytes",
                src.bytes(),
                dst.bytes
            )));
        }
        if dst.pending.is_some_and(|(id, _)| id != stream.id()) {
            return Err(refuse(
                "the CUDA pinned buffer has a copy outstanding on another stream",
            ));
        }
        let range = self.raw_range(&src)?;
        stream.next_enqueue()?;
        let (stream_raw, dst_raw) = (stream.raw()?, dst.raw()?);
        let _dispatch = self.enter()?;
        resident::copy_d2h_async_at(dst_raw, dst_offset, range, stream_raw)
            .map_err(device_error)?;
        dst.pending = Some((stream.id(), stream.note_enqueue()));
        dst.device_written = true;
        Ok(())
    }

    /// Queues pinned-host bytes into a device range. A waited event must cover the transfer.
    pub(crate) fn copy_from_pinned(
        &self,
        stream: &DeviceStream,
        src: &mut PinnedBuf,
        src_offset: usize,
        dst: DeviceRange<'_>,
    ) -> Result<(), EngError> {
        self.ensure_usable()?;
        ensure_closed("a pinned copy")?;
        same_adapter(&self.lease, &src.lease, "pinned buffer")?;
        same_adapter(&self.lease, stream.lease(), "stream")?;
        let fits = src_offset
            .checked_add(dst.bytes())
            .is_some_and(|end| end <= src.bytes);
        if dst.bytes() == 0 || !fits {
            return Err(refuse(
                "the CUDA pinned import range lies outside the host buffer",
            ));
        }
        if src.pending.is_some_and(|(id, _)| id != stream.id()) {
            return Err(refuse(
                "the CUDA pinned buffer has a copy outstanding on another stream",
            ));
        }
        let range = self.raw_range(&dst)?;
        stream.next_enqueue()?;
        let _dispatch = self.enter()?;
        resident::copy_h2d_async_at(range, src.raw()?, src_offset, stream.raw()?)
            .map_err(device_error)?;
        src.pending = Some((stream.id(), stream.note_enqueue()));
        Ok(())
    }
}

impl PinnedBuf {
    /// Writes host bytes only while no transfer can still access this storage.
    pub(crate) fn write(&mut self, offset: usize, bytes: &[u8]) -> Result<(), EngError> {
        ensure_usable(&TERMINAL)?;
        ensure_closed("a pinned write")?;
        if self.pending.is_some() {
            return Err(refuse(
                "the CUDA pinned buffer has a copy outstanding: wait for an event recorded behind it first",
            ));
        }
        if bytes.is_empty() {
            return Err(refuse("the CUDA pinned write of an empty slice"));
        }
        resident::pinned_write_from(self.raw()?, offset, bytes).map_err(|_| {
            refuse(format!(
                "the CUDA pinned write of {} bytes at offset {offset} lies outside a pinned buffer of {} bytes",
                bytes.len(),
                self.bytes
            ))
        })
    }

    /// Lets `fill` write the first `len` bytes in place, for a read straight from a file into
    /// page-locked memory. Refuses while a copy is outstanding or a device copy ever wrote the
    /// buffer, as `write` does.
    pub(crate) fn fill(
        &mut self,
        len: usize,
        fill: impl FnOnce(&mut [u8]) -> Result<(), EngError>,
    ) -> Result<(), EngError> {
        self.fill_range(0, len, fill)
    }

    /// Lets `fill` write `len` bytes starting at `offset` in place, enforcing the same pending
    /// transfer and bounds invariants as [`Self::fill`].
    pub(crate) fn fill_range(
        &mut self,
        offset: usize,
        len: usize,
        fill: impl FnOnce(&mut [u8]) -> Result<(), EngError>,
    ) -> Result<(), EngError> {
        ensure_usable(&TERMINAL)?;
        ensure_closed("a pinned fill")?;
        if self.pending.is_some() {
            return Err(refuse(
                "the CUDA pinned buffer has a copy outstanding: wait for an event recorded behind it first",
            ));
        }
        let end = offset.checked_add(len).filter(|&end| end <= self.bytes);
        if len == 0 || end.is_none() {
            return Err(refuse(format!(
                "the CUDA pinned fill of {len} bytes at offset {offset} lies outside a pinned buffer of {} bytes",
                self.bytes
            )));
        }
        let raw = self
            .raw
            .as_mut()
            .ok_or_else(|| refuse("the CUDA pinned buffer was already freed"))?;
        fill(&mut resident::pinned_view_mut(raw)[offset..offset + len])
    }

    pub(crate) fn len(&self) -> usize {
        self.bytes
    }

    /// The id of the stream holding this buffer's outstanding copy, or none. Read-only.
    pub(crate) fn pending_stream(&self) -> Option<u64> {
        self.pending.map(|(id, _)| id)
    }

    /// Whether a transfer is outstanding (not yet covered by a waited event). Tests only: the
    /// production paths learn the same from the refusals of `read` and `wait`.
    #[cfg(test)]
    pub(crate) fn is_pending(&self) -> bool {
        self.pending.is_some()
    }

    /// Proves completion on the copy's owning stream, including with no pending copy. A failed
    /// synchronization leaves the obligation intact. This does not forge an event mark.
    pub(crate) fn synchronize(&mut self, stream: &DeviceStream) -> Result<(), EngError> {
        ensure_usable(&TERMINAL)?;
        ensure_closed("a pinned synchronize")?;
        same_adapter(&self.lease, stream.lease(), "stream")?;
        if self.pending.is_some_and(|pending| pending.0 != stream.id()) {
            return Err(refuse("the pinned copy belongs to another stream"));
        }
        stream.synchronize()?;
        self.pending = None;
        Ok(())
    }

    /// Marks any outstanding copy on `stream` complete. It synchronizes `stream` only for a stream
    /// not already synchronized at or after that copy's enqueue sequence.
    pub(crate) fn complete(&mut self, stream: &DeviceStream) -> Result<(), EngError> {
        ensure_usable(&TERMINAL)?;
        ensure_closed("a pinned synchronize")?;
        same_adapter(&self.lease, stream.lease(), "stream")?;
        if self.pending.is_some_and(|pending| pending.0 != stream.id()) {
            return Err(refuse("the pinned copy belongs to another stream"));
        }
        if let Some((_, seq)) = self.pending {
            if stream.synced() < seq {
                stream.synchronize()?;
            }
            self.pending = None;
        }
        Ok(())
    }

    /// Fence even a partial enqueue. A fence failure normally takes precedence, but
    /// a terminal guard refusal adds no fence result and must not mask the enqueue
    /// error. In that case pending copies remain pending and terminal owners are leaked.
    pub(crate) fn synchronize_after_enqueue(
        &mut self,
        stream: &DeviceStream,
        queued: Result<(), EngError>,
    ) -> Result<(), EngError> {
        after_enqueue(queued, self.synchronize(stream))
    }

    /// Waits for `event` and marks every transfer of the buffer as finished.
    ///
    /// Returns `BadRequest` with no outstanding copy or for an event of another adapter. It also
    /// returns that error for an `event` not last recorded on the copy's stream at or after the
    /// last copy enqueue. A refusal leaves the copy outstanding, so a correct event can still
    /// release it.
    pub(crate) fn wait(&mut self, event: &DeviceEvent) -> Result<(), EngError> {
        self.check_event(event)?;
        event.synchronize()?;
        self.pending = None;
        Ok(())
    }

    /// Non-blocking completion check: releases the pinned buffer and returns `Ok(true)`
    /// after `event` (covering the buffer's pending transfer) completes. Returns `Ok(false)`
    /// while the transfer is still in flight.
    pub(crate) fn try_wait(&mut self, event: &DeviceEvent) -> Result<bool, EngError> {
        self.check_event(event)?;
        if event.query()? {
            self.pending = None;
            Ok(true)
        } else {
            Ok(false)
        }
    }

    /// Checks every outstanding transfer before one fence releases the whole group.
    pub(crate) fn wait_all(buffers: &mut [&mut Self], event: &DeviceEvent) -> Result<(), EngError> {
        ensure_usable(&TERMINAL)?;
        for buffer in buffers.iter().filter(|buffer| buffer.pending.is_some()) {
            buffer.check_event(event)?;
        }
        if buffers.iter().all(|buffer| buffer.pending.is_none()) {
            return Err(refuse("the CUDA pinned buffers hold no copy to wait for"));
        }
        event.synchronize()?;
        for buffer in buffers {
            buffer.pending = None;
        }
        Ok(())
    }

    fn check_event(&self, event: &DeviceEvent) -> Result<(), EngError> {
        ensure_usable(&TERMINAL)?;
        same_adapter(&self.lease, event.lease(), "event")?;
        let pending = self
            .pending
            .ok_or_else(|| refuse("the CUDA pinned buffer holds no copy to wait for"))?;
        let mark = event
            .mark()
            .ok_or_else(|| refuse("the CUDA event was never recorded"))?;
        if mark.0 != pending.0 {
            return Err(refuse(
                "the CUDA event was recorded on another stream than the pinned copy",
            ));
        }
        if mark.1 < pending.1 {
            return Err(refuse(
                "the CUDA event was recorded before the pinned copy was enqueued",
            ));
        }
        Ok(())
    }

    /// Copies `out.len()` bytes at `offset` into `out`.
    ///
    /// Returns `BadRequest` while a copy is outstanding (call [`PinnedBuf::wait`] first), for an
    /// empty `out` and for a range outside the buffer. Never reads memory a copy may be writing.
    pub(crate) fn read(&self, offset: usize, out: &mut [u8]) -> Result<(), EngError> {
        ensure_usable(&TERMINAL)?;
        if self.pending.is_some() {
            return Err(refuse(
                "the CUDA pinned buffer has a copy outstanding: wait for an event recorded behind it first",
            ));
        }
        if out.is_empty() {
            return Err(refuse("the CUDA pinned read of an empty slice"));
        }
        resident::pinned_read_into(self.raw()?, offset, out).map_err(|_| {
            refuse(format!(
                "the CUDA pinned read of {} bytes at offset {offset} lies outside a pinned buffer of {} bytes",
                out.len(),
                self.bytes
            ))
        })
    }

    /// Copies `out.len()` f32 words at byte `offset` (a multiple of 4) into `out` —
    /// the f32 twin of [`PinnedBuf::read`], without the per-byte pass and the
    /// per-value `from_le_bytes` round trip. Same refusals as `read`.
    pub(crate) fn read_f32(&self, offset: usize, out: &mut [f32]) -> Result<(), EngError> {
        ensure_usable(&TERMINAL)?;
        if self.pending.is_some() {
            return Err(refuse(
                "the CUDA pinned buffer has a copy outstanding: wait for an event recorded behind it first",
            ));
        }
        if out.is_empty() {
            return Err(refuse("the CUDA pinned f32 read of an empty slice"));
        }
        resident::pinned_read_f32_into(self.raw()?, offset, out).map_err(|_| {
            refuse(format!(
                "the CUDA pinned f32 read of {} words at offset {offset} lies outside a pinned buffer of {} bytes",
                out.len(),
                self.bytes
            ))
        })
    }

    /// Copies `bytes` directly from `self` at `src_offset` into `dst` at `dst_offset`
    /// without routing through an intermediate pageable bounce buffer.
    pub(crate) fn copy_to(
        &self,
        src_offset: usize,
        dst: &mut Self,
        dst_offset: usize,
        bytes: usize,
    ) -> Result<(), EngError> {
        ensure_usable(&TERMINAL)?;
        ensure_closed("a pinned copy")?;
        if self.pending.is_some() || dst.pending.is_some() {
            return Err(refuse(
                "the CUDA pinned buffer has a copy outstanding: wait for an event recorded behind it first",
            ));
        }
        if bytes == 0 {
            return Err(refuse("the CUDA pinned copy of an empty slice"));
        }
        let src_end = src_offset
            .checked_add(bytes)
            .filter(|&end| end <= self.bytes)
            .ok_or_else(|| {
                refuse(format!(
                    "the CUDA pinned source read of {bytes} bytes at offset {src_offset} lies outside a pinned buffer of {} bytes",
                    self.bytes
                ))
            })?;
        let dst_end = dst_offset
            .checked_add(bytes)
            .filter(|&end| end <= dst.bytes)
            .ok_or_else(|| {
                refuse(format!(
                    "the CUDA pinned destination write of {bytes} bytes at offset {dst_offset} lies outside a pinned buffer of {} bytes",
                    dst.bytes
                ))
            })?;
        let src_raw = self.raw()?;
        let dst_raw = dst
            .raw
            .as_mut()
            .ok_or_else(|| refuse("the CUDA pinned buffer was already freed"))?;
        resident::pinned_view_mut(dst_raw)[dst_offset..dst_end]
            .copy_from_slice(&resident::pinned_view(src_raw)[src_offset..src_end]);
        Ok(())
    }

    pub(in crate::kernels::cuda) fn raw(&self) -> Result<&RawPinned, EngError> {
        self.raw
            .as_ref()
            .ok_or_else(|| refuse("the CUDA pinned buffer was already freed"))
    }
}

pub(super) fn after_enqueue<T>(
    queued: Result<T, EngError>,
    fence: Result<(), EngError>,
) -> Result<T, EngError> {
    match (queued, fence) {
        (Err(queued), Err(fence)) if fence == terminal_refusal() => Err(queued),
        (queued, fence) => fence.and(queued),
    }
}

impl Drop for PinnedBuf {
    fn drop(&mut self) {
        let bytes = self.bytes;
        if let Some(raw) = self.raw.take() {
            let device = self.lease.device();
            run_or_defer(move || release(raw, resident::pinned_free, &LIVE_PINNED, bytes, device));
        }
    }
}

/// Reusable double-buffered page-locked storage (`2 × slot_bytes` + two host-sync [`DeviceEvent`]s)
/// shared by host-to-device bulk uploads and peer-ring host-staged transfers.
pub(crate) struct PinnedPingPong {
    bufs: [PinnedBuf; 2],
    events: [DeviceEvent; 2],
    host_waits: u64,
    host_wait_ns: u64,
}

impl PinnedPingPong {
    /// Allocates two `slot_bytes` page-locked buffers and paired host-sync events on `ctx`.
    pub(crate) fn new(ctx: &CudaContext, slot_bytes: usize) -> Result<Self, EngError> {
        if slot_bytes == 0 {
            return Err(refuse("pinned ping-pong slot size must be positive"));
        }
        let b0 = ctx.pinned_buf(slot_bytes)?;
        let b1 = ctx.pinned_buf(slot_bytes)?;
        let e0 = ctx.host_sync_event()?;
        let e1 = ctx.host_sync_event()?;
        Ok(Self {
            bufs: [b0, b1],
            events: [e0, e1],
            host_waits: 0,
            host_wait_ns: 0,
        })
    }

    /// Total CUDA page-locked host RAM bytes held across both slots.
    pub(crate) fn pinned_bytes(&self) -> u64 {
        (self.bufs[0].len() as u64).saturating_add(self.bufs[1].len() as u64)
    }

    /// Mutable reference to the `(PinnedBuf, DeviceEvent)` pair for `slot & 1`.
    pub(crate) fn slot_pair_mut(&mut self, slot: usize) -> (&mut PinnedBuf, &DeviceEvent) {
        let idx = slot & 1;
        (&mut self.bufs[idx], &self.events[idx])
    }

    /// Waits for `events[slot & 1]` for an outstanding transfer on `bufs[slot & 1]`.
    pub(crate) fn wait_if_pending(&mut self, slot: usize) -> Result<(), EngError> {
        let idx = slot & 1;
        if self.bufs[idx].pending_stream().is_some() {
            let t0 = std::time::Instant::now();
            self.bufs[idx].wait(&self.events[idx])?;
            self.host_waits += 1;
            self.host_wait_ns += t0.elapsed().as_nanos() as u64;
        }
        Ok(())
    }

    /// Returns the `(count, nanoseconds)` of host-blocking waits taken on slot transfers since
    /// the previous call, and resets both.
    pub(crate) fn take_host_wait_stats(&mut self) -> (u64, u64) {
        let stats = (self.host_waits, self.host_wait_ns);
        self.host_waits = 0;
        self.host_wait_ns = 0;
        stats
    }

    /// Drains any pending transfers on both slots and returns the first fence error, or succeeds
    /// with none.
    pub(crate) fn drain_pending(&mut self) -> Result<(), EngError> {
        let mut first_err: Option<EngError> = None;
        for slot in 0..2 {
            if let Err(err) = self.wait_if_pending(slot)
                && first_err.is_none()
            {
                first_err = Some(err);
            }
        }
        match first_err {
            Some(err) => Err(err),
            None => Ok(()),
        }
    }
}

/// Reusable double-buffered page-locked host-to-device bulk uploader (`2 × chunk_bytes` pinned
/// host staging on a dedicated non-blocking [`DeviceStream`]).
///
/// Overlaps host `memcpy` from pageable/mmap slices with asynchronous PCIe DMA. Multi-gigabyte
/// expert promotions and hot-expert pre-seeds thus transfer at full pinned PCIe bandwidth without
/// permanently locking gigabytes of host RAM.
pub(crate) struct PinnedUploader {
    stream: DeviceStream,
    ping_pong: PinnedPingPong,
    in_flight: [bool; 2],
    next_slot: usize,
    chunk_bytes: usize,
}

impl PinnedUploader {
    /// Default per-buffer chunk size (`8 MiB`, `16 MiB` total page-locked staging).
    pub(crate) const DEFAULT_CHUNK_BYTES: usize = 8 << 20;

    /// Allocates a double-buffered pinned uploader with two `chunk_bytes` page-locked buffers.
    pub(crate) fn new(ctx: &CudaContext, chunk_bytes: usize) -> Result<Self, EngError> {
        if chunk_bytes == 0 {
            return Err(refuse("pinned uploader chunk size must be positive"));
        }
        let stream = ctx.stream()?;
        let ping_pong = PinnedPingPong::new(ctx, chunk_bytes)?;
        Ok(Self {
            stream,
            ping_pong,
            in_flight: [false, false],
            next_slot: 0,
            chunk_bytes,
        })
    }

    /// Returns the per-slot chunk capacity in bytes.
    pub(crate) fn chunk_bytes(&self) -> usize {
        self.chunk_bytes
    }

    /// Total CUDA page-locked host RAM bytes held by both staging buffers (`ResourceLedger`
    /// software `pinned_bytes`).
    #[allow(dead_code)]
    pub(crate) fn pinned_bytes(&self) -> u64 {
        self.ping_pong.pinned_bytes()
    }

    /// Streams `bytes` into `dst` starting at byte `offset` through the double-buffered pinned
    /// pipeline. Returns as soon as the final chunk is enqueued. Call [`Self::finish`]
    /// before reading `dst` from another stream or the default stream.
    pub(crate) fn upload(
        &mut self,
        ctx: &CudaContext,
        dst: &super::DeviceBuffer,
        offset: usize,
        bytes: &[u8],
    ) -> Result<(), EngError> {
        self.upload_with(ctx, dst, offset, bytes.len(), |src_off, buf| {
            buf.copy_from_slice(&bytes[src_off..src_off + buf.len()]);
            Ok(())
        })
    }

    /// Streams `total_len` bytes into `dst` starting at byte `offset`, invoking `fill_chunk`
    /// with `(source_offset, pinned_slice)` to populate each ping-pong pinned slot directly
    /// without an intermediate host copy.
    pub(crate) fn upload_with(
        &mut self,
        ctx: &CudaContext,
        dst: &super::DeviceBuffer,
        offset: usize,
        total_len: usize,
        mut fill_chunk: impl FnMut(usize, &mut [u8]) -> Result<(), EngError>,
    ) -> Result<(), EngError> {
        if total_len == 0 {
            return Ok(());
        }
        let end = offset
            .checked_add(total_len)
            .ok_or_else(|| refuse("pinned upload offset overflow"))?;
        if end > dst.bytes() {
            return Err(refuse(format!(
                "pinned upload of {total_len} bytes at offset {offset} exceeds device buffer of {} bytes",
                dst.bytes()
            )));
        }
        let vmm_lease = match dst.vmm() {
            Some(vmm) => Some(vmm.acquire_lease(offset..end, vmm.backing_generation())?),
            None => None,
        };
        let mut src_off = 0usize;
        let mut queued_any = false;
        let loop_res = (|| -> Result<(), EngError> {
            while src_off < total_len {
                let take = (total_len - src_off).min(self.chunk_bytes);
                let slot = self.next_slot & 1;
                if self.in_flight[slot] {
                    let (buf, event) = self.ping_pong.slot_pair_mut(slot);
                    buf.wait(event)?;
                    self.in_flight[slot] = false;
                }
                {
                    let (buf, event) = self.ping_pong.slot_pair_mut(slot);
                    buf.fill(take, |dst_slice| fill_chunk(src_off, dst_slice))?;
                    let range = dst.range_or_leased(vmm_lease.as_ref(), offset + src_off, take)?;
                    ctx.copy_from_pinned(&self.stream, buf, 0, range)?;
                    queued_any = true;
                    self.stream.record(event)?;
                }
                self.in_flight[slot] = true;
                self.next_slot = slot ^ 1;
                src_off += take;
            }
            Ok(())
        })();
        let fence_res = if queued_any {
            match (dst.vmm(), vmm_lease.as_ref()) {
                (Some(vmm), Some(lease)) => {
                    vmm.record_lease_fence_if_not_capturing(ctx, lease, &self.stream)
                }
                _ => Ok(None),
            }
        } else {
            Ok(None)
        };
        drop(vmm_lease);
        loop_res?;
        fence_res?;
        Ok(())
    }

    /// Waits for every queued asynchronous transfer to complete on the GPU and releases both
    /// staging slots for reuse.
    pub(crate) fn finish(&mut self) -> Result<(), EngError> {
        let mut first_err: Option<EngError> = None;
        for slot in 0..2 {
            if self.in_flight[slot] {
                let (buf, event) = self.ping_pong.slot_pair_mut(slot);
                let res = buf.wait(event);
                self.in_flight[slot] = false;
                if let Err(err) = res
                    && first_err.is_none()
                {
                    first_err = Some(err);
                }
            }
        }
        if let Some(err) = first_err {
            return Err(err);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::cuda::CapturePlan;
    use crate::kernels::cuda::resident::matvec_q::tests::assert_bad_request;
    use crate::kernels::cuda::resident::quantize_q8_1::{QuantizeCall, q8_1_bytes};
    use crate::kernels::cuda::testkit;

    #[test]
    fn fence_after_enqueue_preserves_the_cause_of_a_terminal_refusal() {
        use crate::kernels::cuda::EXECUTE_OPERATION;
        use std::sync::atomic::AtomicBool;

        let enqueue_error = EngError::Backend {
            operation: EXECUTE_OPERATION,
            message: "invalid argument (status 1)".to_owned(),
        };
        let sync_error = EngError::Backend {
            operation: EXECUTE_OPERATION,
            message: "illegal memory access (status 700)".to_owned(),
        };
        let terminal = || ensure_usable(&AtomicBool::new(true));
        let failed_enqueue = || Err::<(), _>(enqueue_error.clone());
        assert_eq!(
            after_enqueue(failed_enqueue(), terminal()),
            failed_enqueue()
        );
        assert_eq!(after_enqueue(Ok(()), terminal()), terminal());
        assert_eq!(after_enqueue(failed_enqueue(), Ok(())), failed_enqueue());
        assert_eq!(
            after_enqueue(failed_enqueue(), Err(sync_error.clone())),
            Err(sync_error)
        );
        assert_eq!(after_enqueue(Ok(()), Ok(())), Ok(()));
    }

    #[test]
    #[ignore = "requires native CUDA; run explicitly under the GPU lease"]
    fn pinned_buf_import_roundtrip_has_one_stream_fence() {
        assert!(testkit::device_present(
            "pinned_buf_import_roundtrip_has_one_stream_fence"
        ));
        let ctx = CudaContext::new().expect("context");
        let stream = ctx.stream().expect("stream");
        let side = ctx.stream().expect("side stream");
        let (early, done) = (ctx.event().expect("early"), ctx.event().expect("done"));
        let data = pattern(64, 19);
        let device = testkit::upload_bytes(&ctx, &data);
        let output = ctx.allocate(64).expect("output");
        let mut host = ctx.pinned_buf(72).expect("pinned");
        ctx.copy_to_pinned(&stream, device.range(0, 64).expect("source"), &mut host, 8)
            .expect("D2H");
        stream.record(&early).expect("early record");
        assert_bad_request(
            ctx.copy_from_pinned(&side, &mut host, 8, output.range(0, 32).expect("range")),
            "cross-stream import",
            "another stream",
        );
        for offset in [0, 32] {
            ctx.copy_from_pinned(
                &stream,
                &mut host,
                8 + offset,
                output.range(offset, 32).expect("range"),
            )
            .expect("H2D");
        }
        assert_bad_request(host.wait(&early), "early event", "before the pinned copy");
        stream.record(&done).expect("record all copies");
        host.wait(&done).expect("one fence");
        let mut got = vec![0u8; 64];
        output.read_at(&stream, 0, &mut got).expect("read output");
        assert_eq!(got, data);
        println!("PINNED_IMPORT_ROUNDTRIP_PASS");
    }

    #[test]
    #[ignore = "requires native CUDA; run explicitly under the GPU lease"]
    fn pinned_read_returns_the_device_bytes_and_reports_its_rate() {
        assert!(testkit::device_present(
            "pinned_read_returns_the_device_bytes_and_reports_its_rate"
        ));
        let ctx = CudaContext::new().expect("context");
        let stream = ctx.stream().expect("stream");
        let event = ctx.event().expect("event");
        let len = 128usize << 20;
        let data = pattern(len, 41);
        let device = testkit::upload_bytes(&ctx, &data);
        let mut host = ctx.pinned_buf(len).expect("pinned");
        ctx.copy_to_pinned(&stream, device.range(0, len).expect("source"), &mut host, 0)
            .expect("D2H");
        stream.record(&event).expect("record");
        host.wait(&event).expect("wait");
        let mut out = vec![0u8; len];
        let began = std::time::Instant::now();
        host.read(0, &mut out).expect("read");
        let seconds = began.elapsed().as_secs_f64();
        assert!(out == data, "the read returns the bytes the device wrote");
        // An unaligned inner range and the edges of the allocation.
        let mut part = vec![0u8; 4099];
        host.read(len - 4099, &mut part).expect("tail");
        assert_eq!(part[..], data[len - 4099..]);
        host.read(3, &mut part).expect("unaligned head");
        assert_eq!(part[..], data[3..3 + 4099]);
        println!(
            "PINNED_READ_RATE {:.0} MB/s over {} MiB",
            len as f64 / 1e6 / seconds,
            len >> 20
        );
    }

    fn pattern(len: usize, seed: u8) -> Vec<u8> {
        (0..len)
            .map(|i| (i as u8).wrapping_mul(31).wrapping_add(seed))
            .collect()
    }

    struct OwnedPinnedRoundTrip {
        expected: Vec<u8>,
        got: Vec<u8>,
        pending_after_queue: bool,
        pending_after_wait: bool,
        read_during_copy: Result<(), EngError>,
        write_during_copy: Result<(), EngError>,
        leading: [u8; 8],
        trailing: [u8; 8],
    }

    fn owned_pinned_round_trip() -> Result<OwnedPinnedRoundTrip, EngError> {
        let data = pattern(4096 + 64 + 32, 19);
        let zeros = vec![0u8; data.len()];
        let ctx = CudaContext::new()?;
        let stream = ctx.stream()?;
        let event = ctx.event()?;
        let device = ctx.allocate(data.len())?;
        let mut buf = ctx.pinned_buf(data.len() + 16)?;
        eprintln!("PKV_PINNED_H2D_REAL_DEVICE_READY bytes={}", buf.len());
        buf.write(8, &data)?;
        let dst = device.range(0, data.len())?;
        ctx.copy_from_pinned(&stream, &mut buf, 8, dst)?;
        let pending_after_queue = buf.is_pending();
        let mut sample = [0u8; 16];
        let read_during_copy = buf.read(8, &mut sample);
        let write_during_copy = buf.write(8, &zeros);
        stream.record(&event)?;
        buf.wait(&event)?;
        let pending_after_wait = buf.is_pending();
        buf.write(8, &zeros)?;
        let src = device.range(0, data.len())?;
        ctx.copy_to_pinned(&stream, src, &mut buf, 8)?;
        stream.record(&event)?;
        buf.wait(&event)?;
        let mut got = vec![0u8; data.len()];
        buf.read(8, &mut got)?;
        let mut leading = [0xFFu8; 8];
        let mut trailing = [0xFFu8; 8];
        buf.read(0, &mut leading)?;
        buf.read(data.len() + 8, &mut trailing)?;
        Ok(OwnedPinnedRoundTrip {
            expected: data,
            got,
            pending_after_queue,
            pending_after_wait,
            read_during_copy,
            write_during_copy,
            leading,
            trailing,
        })
    }

    #[test]
    fn owned_pinned_h2d_waits_before_host_reuse_and_round_trips() {
        if !testkit::device_present("owned_pinned_h2d_waits_before_host_reuse_and_round_trips") {
            return;
        }
        let observed = owned_pinned_round_trip().expect("owned pinned roundtrip device phase");
        assert!(observed.pending_after_queue);
        assert_bad_request(observed.read_during_copy, "read during H2D", "outstanding");
        assert_bad_request(
            observed.write_during_copy,
            "write during H2D",
            "outstanding",
        );
        assert!(!observed.pending_after_wait);
        assert_eq!(
            observed.got, observed.expected,
            "host reuse cannot change the device payload"
        );
        assert_eq!(observed.leading, [0u8; 8]);
        assert_eq!(observed.trailing, [0u8; 8]);
    }

    #[test]
    fn pinned_buf_round_trips_a_device_pattern() {
        if !testkit::device_present("pinned_buf_round_trips_a_device_pattern") {
            return;
        }
        let ctx = CudaContext::new().expect("context");
        let (stream, event) = (ctx.stream().expect("stream"), ctx.event().expect("event"));
        let data = pattern(4096 + 64 + 32, 7);
        let device = testkit::upload_bytes(&ctx, &data);
        let mut buf = ctx.pinned_buf(data.len() + 8).expect("pinned buffer");
        // Three copies into disjoint ranges, one event after all of them.
        for (from, len) in [(0usize, 4096usize), (4096, 64), (4160, 32)] {
            let src = device.range(from, len).expect("source range");
            ctx.copy_to_pinned(&stream, src, &mut buf, from)
                .expect("queue the copy");
        }
        assert!(buf.is_pending());
        stream.record(&event).expect("record behind the copies");
        buf.wait(&event).expect("the event covers the copies");
        assert!(!buf.is_pending());
        let mut got = vec![0u8; data.len()];
        buf.read(0, &mut got).expect("read the whole pattern");
        assert_eq!(got, data);
        let mut slack = [0xFFu8; 8];
        buf.read(data.len(), &mut slack).expect("read the slack");
        assert_eq!(slack, [0u8; 8], "memory no copy filled stays zeroed");
    }

    #[test]
    fn a_read_while_a_copy_is_outstanding_is_refused() {
        if !testkit::device_present("a_read_while_a_copy_is_outstanding_is_refused") {
            return;
        }
        let ctx = CudaContext::new().expect("context");
        let stream = ctx.stream().expect("stream");
        let (early, late, never) = (
            ctx.event().expect("early"),
            ctx.event().expect("late"),
            ctx.event().expect("never recorded"),
        );
        let device = testkit::upload_bytes(&ctx, &pattern(256, 3));
        let mut buf = ctx.pinned_buf(256).expect("pinned buffer");
        let mut out = [0u8; 16];
        stream.record(&early).expect("record before the copy");
        let src = device.range(0, 256).expect("source");
        ctx.copy_to_pinned(&stream, src, &mut buf, 0).expect("copy");
        assert_bad_request(buf.read(0, &mut out), "a read during a copy", "outstanding");
        assert_bad_request(
            buf.wait(&early),
            "an event before the copy",
            "before the pinned copy",
        );
        assert_bad_request(
            buf.wait(&never),
            "an event never recorded",
            "never recorded",
        );
        assert!(buf.is_pending(), "the refusals left the copy outstanding");
        stream.record(&late).expect("record behind the copy");
        buf.wait(&late).expect("the late event releases the buffer");
        buf.read(0, &mut out).expect("the read after the wait");
        assert_eq!(out.to_vec(), pattern(256, 3)[..16].to_vec());
        assert_bad_request(
            buf.wait(&late),
            "a wait with nothing outstanding",
            "no copy to wait for",
        );
    }

    /// The stream guard of `wait`: an event recorded on ANOTHER stream
    /// proves nothing about a copy queued on this one, however many launches the other stream has seen,
    /// so it is refused and the copy stays outstanding; so is an event of another context. The event of
    /// the other stream is recorded five times so that its sequence number is past the copy's: without
    /// the stream check the sequence check would let it through, and the test would see a release.
    #[test]
    fn a_wait_on_an_event_of_another_stream_or_context_is_refused_and_keeps_the_copy_outstanding() {
        if !testkit::device_present(
            "a_wait_on_an_event_of_another_stream_or_context_is_refused_and_keeps_the_copy_outstanding",
        ) {
            return;
        }
        let ctx = CudaContext::new().expect("context");
        let other = CudaContext::new().expect("second context");
        let (copy_stream, side_stream) =
            (ctx.stream().expect("stream"), ctx.stream().expect("side"));
        let (on_side, on_copy) = (
            ctx.event().expect("side event"),
            ctx.event().expect("copy event"),
        );
        let foreign = other.event().expect("event of the other context");
        let foreign_stream = other.stream().expect("stream of the other context");
        let device = testkit::upload_bytes(&ctx, &pattern(256, 5));
        let mut buf = ctx.pinned_buf(256).expect("pinned buffer");
        let src = device.range(0, 256).expect("source");
        ctx.copy_to_pinned(&copy_stream, src, &mut buf, 0)
            .expect("copy");
        for _ in 0..5 {
            side_stream
                .record(&on_side)
                .expect("record on the side stream");
        }
        foreign_stream
            .record(&foreign)
            .expect("record on the foreign stream");
        assert!(
            on_side.mark().expect("recorded").1 > 1,
            "the side event's sequence is past the copy's, so only the stream check can refuse it"
        );
        assert_bad_request(
            buf.wait(&on_side),
            "an event of another stream",
            "another stream than the pinned copy",
        );
        assert_bad_request(
            buf.wait(&foreign),
            "an event of another context",
            "belongs to another",
        );
        assert!(buf.is_pending(), "both refusals left the copy outstanding");
        copy_stream
            .record(&on_copy)
            .expect("record behind the copy");
        buf.wait(&on_copy)
            .expect("the event of the copy's own stream releases the buffer");
        let mut out = [0u8; 16];
        buf.read(0, &mut out).expect("the read after the wait");
        assert_eq!(out.to_vec(), pattern(256, 5)[..16].to_vec());
    }

    #[test]
    fn pinned_buf_refuses_ranges_outside_either_buffer() {
        if !testkit::device_present("pinned_buf_refuses_ranges_outside_either_buffer") {
            return;
        }
        let ctx = CudaContext::new().expect("context");
        let (stream, other) = (ctx.stream().expect("stream"), ctx.stream().expect("other"));
        let device = testkit::upload_bytes(&ctx, &pattern(128, 1));
        let mut buf = ctx.pinned_buf(64).expect("pinned buffer");
        assert_bad_request(
            ctx.pinned_buf(0).map(|_| ()),
            "an empty buffer",
            "at least one byte",
        );
        let big = device.range(0, 65).expect("65 bytes");
        assert_bad_request(
            ctx.copy_to_pinned(&stream, big, &mut buf, 0),
            "a copy past the end",
            "lies outside",
        );
        let past = device.range(0, 64).expect("64 bytes");
        assert_bad_request(
            ctx.copy_to_pinned(&stream, past, &mut buf, 1),
            "a copy at a late offset",
            "lies outside",
        );
        assert_bad_request(
            buf.read(60, &mut [0u8; 8]),
            "a read past the end",
            "lies outside",
        );
        assert_bad_request(buf.read(0, &mut []), "an empty read", "empty slice");
        assert!(!buf.is_pending(), "no refusal queued anything");
        // One event covers one stream: a second stream cannot join an outstanding copy.
        let first = device.range(0, 32).expect("first");
        ctx.copy_to_pinned(&stream, first, &mut buf, 0)
            .expect("copy on the first stream");
        let second = device.range(32, 32).expect("second");
        assert_bad_request(
            ctx.copy_to_pinned(&other, second, &mut buf, 32),
            "a copy on another stream",
            "another stream",
        );
        stream.synchronize().expect("drain");
    }

    #[test]
    fn pinned_buf_copy_and_allocation_are_refused_inside_a_capture_window() {
        if !testkit::device_present(
            "pinned_buf_copy_and_allocation_are_refused_inside_a_capture_window",
        ) {
            return;
        }
        let ctx = CudaContext::new().expect("context");
        let stream = ctx.stream().expect("stream");
        let mut buf = ctx.pinned_buf(64).expect("pinned buffer");
        let src = testkit::upload_bytes(&ctx, &pattern(64, 5));
        let x = testkit::upload_f32(&ctx, &[0.5f32; 256]);
        let q8_bytes = q8_1_bytes(256, 1).expect("size");
        let q8 = testkit::upload_filled(&ctx, 0, q8_bytes);
        let quantize = || {
            let call = QuantizeCall {
                x: x.range(0, 1024).expect("x"),
                y: q8.range(0, q8_bytes).expect("y"),
                k: 256,
                ncols: 1,
            };
            ctx.quantize_q8_1(&stream, call)
        };
        quantize().expect("warm the kernel: a first launch loads its module");
        stream.synchronize().expect("drain");
        let answers = std::cell::RefCell::new(Vec::new());
        let plan = CapturePlan {
            pins: &[],
            holds: Vec::new(),
        };
        let captured = ctx.capture(&stream, plan, || {
            quantize()?;
            let mut log = answers.borrow_mut();
            let copy = ctx.copy_to_pinned(&stream, src.range(0, 64)?, &mut buf, 0);
            log.push(format!("{copy:?}"));
            log.push(format!("{:?}", ctx.pinned_buf(8).map(|_| ())));
            Ok(())
        });
        captured.expect("the capture itself succeeds");
        for answer in answers.into_inner() {
            assert!(
                answer.contains("not allowed inside a capture window"),
                "{answer}"
            );
        }
        assert!(!buf.is_pending(), "the refused copy advanced nothing");
    }

    #[test]
    fn dropping_a_buffer_with_a_copy_in_flight_is_clean() {
        if !testkit::device_present("dropping_a_buffer_with_a_copy_in_flight_is_clean") {
            return;
        }
        let ctx = CudaContext::new().expect("context");
        let stream = ctx.stream().expect("stream");
        let big = 32 << 20;
        let device = testkit::upload_filled(&ctx, 0x5A, big);
        let before = ctx.live_owners();
        let mut buf = ctx.pinned_buf(big).expect("pinned buffer");
        let src = device.range(0, big).expect("source");
        ctx.copy_to_pinned(&stream, src, &mut buf, 0)
            .expect("queue the big copy");
        // The native free waits for the whole device first, so the drop cannot free memory
        // the copy is still writing; a compute-sanitizer run of this test checks that.
        drop(buf);
        assert_eq!(
            ctx.live_owners().pinned,
            before.pinned,
            "the bytes were released"
        );
        stream.synchronize().expect("the context is still usable");
        assert!(ctx.pinned_buf(8).is_ok(), "and still allocates");
    }

    #[test]
    fn pinned_buf_is_released_on_drop() {
        if !testkit::device_present("pinned_buf_is_released_on_drop") {
            return;
        }
        let ctx = CudaContext::new().expect("context");
        let (before, destroys) = (ctx.live_owners(), ctx.destroy_calls());
        let buf = ctx.pinned_buf(1000).expect("pinned buffer");
        assert_eq!(ctx.live_owners().pinned, before.pinned + 1000);
        assert_eq!(buf.len(), 1000);
        drop(buf);
        assert_eq!(ctx.live_owners(), before, "the owner released its count");
        assert_eq!(ctx.destroy_calls(), destroys + 1, "one native free");
    }

    #[test]
    fn pinned_uploader_streams_multi_chunk_payload_bit_exact() {
        if !testkit::device_present("pinned_uploader_streams_multi_chunk_payload_bit_exact") {
            return;
        }
        let ctx = CudaContext::new().expect("context");
        // 5 chunks + uneven tail across the 2-slot double buffer.
        let chunk = 64 * 1024;
        let len = chunk * 5 + 137;
        let payload: Vec<u8> = (0..len)
            .map(|i: usize| ((i.wrapping_mul(31) ^ (i >> 7)) & 0xFF) as u8)
            .collect();
        let dst = ctx.allocate(len + 256).expect("device buffer");
        let mut uploader = PinnedUploader::new(&ctx, chunk).expect("uploader");
        uploader
            .upload(&ctx, &dst, 128, &payload)
            .expect("queued upload");
        uploader.finish().expect("finish upload");
        let mut got = vec![0u8; len];
        let stream = ctx.stream().expect("readback stream");
        let mut back = ctx.pinned_buf(len).expect("readback pinned");
        let ev = ctx.host_sync_event().expect("readback event");
        ctx.copy_to_pinned(&stream, dst.range(128, len).expect("range"), &mut back, 0)
            .expect("copy_to_pinned");
        stream.record(&ev).expect("record");
        back.wait(&ev).expect("wait");
        back.read(0, &mut got).expect("read");
        assert_eq!(
            got, payload,
            "double-buffered pinned upload must be bit-exact"
        );
    }

    #[test]
    fn pinned_uploader_upload_with_fills_directly_and_stops_cleanly_on_error() {
        if !testkit::device_present(
            "pinned_uploader_upload_with_fills_directly_and_stops_cleanly_on_error",
        ) {
            return;
        }
        let ctx = CudaContext::new().expect("context");
        let chunk = 32 * 1024;
        let len = chunk * 3 + 99;
        let dst = ctx.allocate(len).expect("device buffer");
        let mut uploader = PinnedUploader::new(&ctx, chunk).expect("uploader");
        uploader
            .upload_with(&ctx, &dst, 0, len, |src_off, dst_slice| {
                for (i, b) in dst_slice.iter_mut().enumerate() {
                    let pos = src_off + i;
                    *b = ((pos.wrapping_mul(17) ^ (pos >> 5)) & 0xFF) as u8;
                }
                Ok(())
            })
            .expect("upload_with succeeds");
        uploader.finish().expect("finish upload_with");

        let mut got = vec![0u8; len];
        let stream = ctx.stream().expect("readback stream");
        let mut back = ctx.pinned_buf(len).expect("readback pinned");
        let ev = ctx.host_sync_event().expect("readback event");
        ctx.copy_to_pinned(&stream, dst.range(0, len).expect("range"), &mut back, 0)
            .expect("copy_to_pinned");
        stream.record(&ev).expect("record");
        back.wait(&ev).expect("wait");
        back.read(0, &mut got).expect("read");
        let expected: Vec<u8> = (0..len)
            .map(|pos| ((pos.wrapping_mul(17) ^ (pos >> 5)) & 0xFF) as u8)
            .collect();
        assert_eq!(got, expected);

        let err = uploader
            .upload_with(&ctx, &dst, 0, len, |src_off, _buf| {
                if src_off > 0 {
                    return Err(EngError::BadRequest("injected reader abort".into()));
                }
                Ok(())
            })
            .unwrap_err();
        assert!(format!("{err:?}").contains("injected reader abort"));
        uploader
            .finish()
            .expect("drain prior in-flight slot cleanly after error");
    }

    #[test]
    fn pinned_buf_copy_to_enforces_bounds_pending_and_cross_context_parity() {
        if !testkit::device_present(
            "pinned_buf_copy_to_enforces_bounds_pending_and_cross_context_parity",
        ) {
            return;
        }
        let ctx0 = CudaContext::new().expect("ctx0");
        let ctx1 = CudaContext::new().expect("ctx1");
        let s0 = ctx0.stream().expect("s0");
        let s1 = ctx1.stream().expect("s1");
        let mut src = ctx0.pinned_buf(64).expect("src");
        let mut dst = ctx1.pinned_buf(64).expect("dst");
        let payload: Vec<u8> = (0..32u8)
            .map(|i| i.wrapping_mul(7).wrapping_add(3))
            .collect();
        src.write(16, &payload).expect("seed src");

        assert!(
            src.copy_to(0, &mut dst, 0, 0).is_err(),
            "empty copy refused"
        );
        assert!(src.copy_to(40, &mut dst, 0, 32).is_err(), "src OOB refused");
        assert!(
            src.copy_to(16, &mut dst, 40, 32).is_err(),
            "dst OOB refused"
        );

        // Cross-context zero-bounce copy at nonzero offsets.
        src.copy_to(16, &mut dst, 8, 32).expect("copy_to");
        let mut got = vec![0u8; 32];
        dst.read(8, &mut got).expect("read dst");
        assert_eq!(got, payload);

        // Refuse while destination has an outstanding async H2D transfer.
        let dev1 = ctx1.allocate(64).expect("dev1");
        let ev1 = ctx1.host_sync_event().expect("ev1");
        ctx1.copy_from_pinned(&s1, &mut dst, 0, dev1.range(0, 64).unwrap())
            .expect("h2d");
        assert!(
            src.copy_to(16, &mut dst, 8, 32).is_err(),
            "pending dst transfer refused"
        );
        s1.record(&ev1).expect("rec1");
        dst.wait(&ev1).expect("wait1");

        // Refuse while source has an outstanding async D2H transfer.
        let dev0 = ctx0.allocate(64).expect("dev0");
        let ev0 = ctx0.host_sync_event().expect("ev0");
        ctx0.copy_to_pinned(&s0, dev0.range(0, 64).unwrap(), &mut src, 0)
            .expect("d2h");
        assert!(
            src.copy_to(0, &mut dst, 0, 32).is_err(),
            "pending src transfer refused"
        );
        s0.record(&ev0).expect("rec0");
        src.wait(&ev0).expect("wait0");
        src.copy_to(0, &mut dst, 0, 32)
            .expect("copy succeeds once fenced");
    }
}

#[cfg(all(test, feature = "native-cuda"))]
mod h2d_tests;
#[cfg(all(test, feature = "native-cuda"))]
mod sync_tests;
#[cfg(all(test, feature = "native-cuda"))]
mod transfer_bench;
