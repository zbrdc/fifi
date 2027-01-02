//! Weights in the GGUF file's own block layout, resident on the device.
//! [`CudaContext::upload_native`] reads a tensor of any type with a native kernel
//! (`QuantType::from_gguf`) through a [`BlockReader`] in chunks of WHOLE ROWS. It uploads each
//! chunk at its byte offset into ONE device allocation made up front. No repack runs. The bytes
//! land as row-major blocks as the file holds them. The quantized matvec kernels (`matvec_q`,
//! `matvec_expert`) and the native embedding gather read them there.
//!
//! A chunk holds as many rows as fit `chunk_limit` bytes and at least one row. Thus a row wider
//! than the limit is its own chunk, and the last chunk may be short. Staging uses the shared ring
//! or one pageable chunk. Rows
//! may be ANY count from one up. The 8-row group rule is a tile rule, not a property of the file.
//! The fp16 scale scans of the tiled path do not apply because a native block keeps its exact
//! scales. Those scans exist for tile dequantisation, so `upload_native` runs none. A failed read
//! or upload drops the device owner, as a failed tiled upload does. Cleanup is skipped
//! after terminal failure. Admission behaviour is the tiled path's.

use crate::EngError;
use crate::family::mem::resource_ledger::{
    ResourceCategory, ResourceLedger, ResourceLedgerVmmHooks, worker_set::WorkerBacking,
};
use crate::kernels::cuda::native;
use crate::kernels::cuda::resident::matvec_q::QuantType;
use crate::kernels::vmm_core::{VmmBackingLease, VmmChunkState};
use std::{marker::PhantomData, rc::Rc, sync::atomic::Ordering};

use super::{
    BlockReader, CudaContext, DeviceBuffer, DeviceEvent, DeviceRange, DeviceStream,
    DeviceVmmBuffer, PinnedBuf, QuantTensor, host_source,
};

/// Two page-locked staging buffers, a stream, and one event per buffer. The file read of the next
/// chunk runs while the DMA copy of the previous chunk is in flight. The copy reads page-locked
/// memory, at about twice the rate of a copy from pageable memory.
pub(super) struct UploadRing {
    stream: DeviceStream,
    slots: [RingSlot; 2],
    next: usize,
    capacity: usize,
    funding: Option<WorkerBacking>,
}

fn finish_worker_upload<R>(
    result: Result<R, EngError>,
    fence: Result<(), EngError>,
    ring: impl Sized,
    terminal: &std::sync::atomic::AtomicBool,
) -> Result<R, EngError> {
    if fence.is_err() {
        std::mem::forget(ring);
    } else {
        drop(ring);
    }
    // Native destruction can latch the backend even after a successful fence.
    super::pinned_buf::after_enqueue(
        result,
        fence.and_then(|_| crate::kernels::cuda::ensure_usable(terminal)),
    )
}

struct RingSlot {
    buffer: PinnedBuf,
    copied: DeviceEvent,
    in_flight: bool,
}

impl UploadRing {
    fn new(context: &CudaContext, capacity: usize) -> Result<Self, EngError> {
        let slot = || -> Result<RingSlot, EngError> {
            Ok(RingSlot {
                buffer: context.pinned_buf(capacity)?,
                copied: context.host_sync_event()?,
                in_flight: false,
            })
        };
        Ok(Self {
            stream: context.stream()?,
            slots: [slot()?, slot()?],
            next: 0,
            capacity,
            funding: None,
        })
    }

    /// Waits for every copy still in flight. The buffers are free for the host afterwards.
    fn drain(&mut self) -> Result<(), EngError> {
        let mut result = Ok(());
        for slot in &mut self.slots {
            if slot.in_flight {
                slot.in_flight = false;
                if let Err(error) = slot.buffer.wait(&slot.copied) {
                    result = result.and(Err(error));
                }
            }
        }
        result
    }
}

/// A quantized weight in the GGUF file's own block layout, resident on the device. It is one
/// allocation of `n_rows` rows of `k / block_size` blocks each. `experts` is the stack depth of a
/// rank-3 tensor (`None` for a plain matrix). The `matvec_q`/`matvec_expert` kernels, the f32
/// decode matvec, and the native `embed` read it. The tiled readers refuse it with a typed error.
pub(crate) struct NativeWeight {
    buffer: DeviceBuffer,
    quant: QuantType,
    k: usize,
    n_rows: usize,
    experts: Option<usize>,
}

/// How a native upload splits into chunks of whole rows: `per_chunk` rows, at least one and as many
/// as fit `chunk_limit` bytes of source. No chunk splits a row. The last chunk may be short.
#[derive(Clone, Copy)]
struct RowChunkPlan {
    rows: usize,
    row_bytes: usize,
    per_chunk: usize,
}

impl RowChunkPlan {
    fn new(rows: usize, row_bytes: usize, chunk_limit: usize) -> Self {
        Self {
            rows,
            row_bytes,
            per_chunk: (chunk_limit / row_bytes).clamp(1, rows),
        }
    }

    fn chunk_bytes(self) -> usize {
        self.per_chunk * self.row_bytes
    }

    /// Rows of the chunk that starts at row `first` (at least one).
    fn count_of(&self, first: usize) -> usize {
        self.per_chunk.min(self.rows - first)
    }
}

/// Scopes a multi-tensor upload so `with_upload_ring` keeps copies pipelined across tensors. It
/// drains the upload ring once on [`Self::finish`], or unconditionally on [`Drop`] after an early
/// error or unwind exit. Declare after the owning weight container so `Drop` drains before any
/// uploaded [`DeviceBuffer`] is freed.
#[must_use = "call finish() to surface ring drain errors before reading uploaded weights"]
pub(crate) struct UploadRingBatch<'a> {
    ctx: &'a CudaContext,
    prev: bool,
    finished: bool,
}

impl UploadRingBatch<'_> {
    /// Drains any in-flight copies on the upload ring and ends the batch scope.
    pub(crate) fn finish(mut self) -> Result<(), EngError> {
        self.finished = true;
        self.ctx.upload_ring_batched.set(self.prev);
        if !self.prev {
            self.ctx.drain_upload_ring()?;
        }
        Ok(())
    }
}

impl Drop for UploadRingBatch<'_> {
    fn drop(&mut self) {
        if !self.finished {
            self.ctx.upload_ring_batched.set(self.prev);
            if !self.prev {
                let _ = self.ctx.drain_upload_ring();
            }
        }
    }
}

impl CudaContext {
    /// Opens a batched upload scope that defers per-tensor upload-ring drains
    /// until [`UploadRingBatch::finish`] (or drop).
    pub(crate) fn begin_upload_ring_batch(&self) -> UploadRingBatch<'_> {
        let prev = self.upload_ring_batched.replace(true);
        UploadRingBatch {
            ctx: self,
            prev,
            finished: false,
        }
    }

    /// Waits for every in-flight copy currently queued on the upload ring.
    pub(crate) fn drain_upload_ring(&self) -> Result<(), EngError> {
        let profile = std::env::var("FIFI_LOAD_PROFILE").as_deref() == Ok("1");
        let mut held = self.upload_ring.borrow_mut();
        let Some(ring) = held.as_mut() else {
            return Ok(());
        };
        if !ring.slots.iter().any(|s| s.in_flight) {
            return Ok(());
        }
        let t_drain = profile.then(std::time::Instant::now);
        let res = ring.drain();
        if let Some(t_drain) = t_drain {
            let mut p = self.native_upload_profile.get();
            p.drains += 1;
            p.drain_ns = p
                .drain_ns
                .saturating_add(t_drain.elapsed().as_nanos() as u64);
            self.native_upload_profile.set(p);
        }
        res
    }

    /// Upload immutable native blocks into host pages mapped to this device.
    /// The mapping remains private to the initializer until all reads succeed.
    pub(crate) fn upload_native_mapped(
        &self,
        tensor: QuantTensor<'_>,
        chunk_limit: usize,
        read: BlockReader<'_>,
    ) -> Result<NativeWeight, EngError> {
        self.ensure_usable()?;
        super::graph::ensure_closed("a mapped native upload")?;
        let quant = checked_native(tensor)?;
        let row_bytes = quant.weight_bytes(1, tensor.k).ok_or_else(|| {
            EngError::Checkpoint(format!("tensor {} has an invalid row", tensor.name))
        })?;
        let plan = RowChunkPlan::new(tensor.n_rows, row_bytes, chunk_limit);
        let raw = {
            let _dispatch = self.enter()?;
            native::resident::mailbox::UnpublishedMapped::allocate(tensor.source_len)
                .map_err(super::device_error)?
        };
        super::LIVE_PINNED.fetch_add(tensor.source_len, Ordering::AcqRel);
        let mut staging = MappedStaging {
            raw: Some(raw),
            lease: Rc::clone(&self.lease),
            bytes: tensor.source_len,
        };
        staging.raw.as_mut().expect("mapping").initialize(|host| {
            for first in (0..plan.rows).step_by(plan.per_chunk) {
                let at = first * row_bytes;
                let len = plan.count_of(first) * row_bytes;
                read(at, &mut host[at..at + len])?;
            }
            Ok::<(), EngError>(())
        })?;
        let buffer = DeviceBuffer {
            storage: super::BufferStorage::HostMapped(
                staging.raw.take().expect("mapping").publish(),
            ),
            lease: Rc::clone(&self.lease),
            _thread_confined: PhantomData,
            alloc_cache: None,
        };
        NativeWeight::from_buffer(buffer, quant, tensor.k, tensor.n_rows, None)
    }

    pub(crate) fn native_slot_bytes(rows: usize, row_bytes: usize, limit: usize) -> usize {
        RowChunkPlan::new(rows, row_bytes, limit).chunk_bytes()
    }

    pub(crate) fn check_worker_upload(&self) -> Result<(), EngError> {
        self.ensure_uncaptured("worker weight load")?;
        self.require_uncached_backing()?;
        if self.upload_ring_batched.get() || self.upload_ring.borrow().is_some() {
            return Err(EngError::MemoryPlan(
                "worker requires an idle upload context".into(),
            ));
        }
        Ok(())
    }

    /// A set load owns a bounded ring for this transfer only. A failed pin must
    /// not fall through to uncharged pageable scratch.
    pub(crate) fn with_worker_upload<R>(
        &self,
        mut funding: WorkerBacking,
        capacity: usize,
        run: impl FnOnce() -> Result<R, EngError>,
    ) -> Result<(R, WorkerBacking), EngError> {
        self.check_worker_upload()?;
        let mut ring = UploadRing::new(self, capacity)?;
        funding.commit(ring.slots.iter().map(|s| s.buffer.len() as u64).sum())?;
        ring.funding = Some(funding);
        *self.upload_ring.borrow_mut() = Some(ring);
        let result = run();
        let mut ring = self
            .upload_ring
            .borrow_mut()
            .take()
            .expect("scoped upload ring");
        // Event recording can fail after a copy was enqueued but before in_flight is set.
        let fence = ring.stream.synchronize();
        // Failed fences retain the charge in the abandoned ring.
        let funding = if fence.is_ok() {
            ring.funding.take()
        } else {
            None
        };
        let value = finish_worker_upload(result, fence, ring, &super::TERMINAL)?;
        Ok((value, funding.expect("successfully retired worker ring")))
    }

    pub(crate) fn upload_worker_raw(
        &self,
        bytes: usize,
        limit: usize,
        read: BlockReader<'_>,
    ) -> Result<DeviceBuffer, EngError> {
        if bytes == 0
            || !self
                .upload_ring
                .borrow()
                .as_ref()
                .is_some_and(|r| r.funding.is_some())
        {
            return Err(EngError::MemoryPlan(
                "raw worker upload needs funded slots".into(),
            ));
        }
        let plan = RowChunkPlan::new(bytes, 1, limit);
        let buffer = self.alloc(bytes)?;
        if !self.upload_through_ring(&buffer, plan, read)? {
            return Err(EngError::MemoryPlan("missing worker upload ring".into()));
        }
        Ok(buffer)
    }

    /// Runs `run` on the page-locked ring, created or widened to hold `capacity` bytes, and drains
    /// the ring afterwards. At return, no copy still reads a staging buffer or writes the device
    /// allocation. Returns `Ok(None)` without calling `run` on hosts lacking page-locked memory.
    pub(super) fn with_upload_ring<R>(
        &self,
        capacity: usize,
        run: impl FnOnce(&mut UploadRing) -> Result<R, EngError>,
    ) -> Result<Option<R>, EngError> {
        let profile = std::env::var("FIFI_LOAD_PROFILE").as_deref() == Ok("1");
        let mut held = self.upload_ring.borrow_mut();
        if held.as_ref().is_some_and(|ring| ring.capacity < capacity) {
            if held.as_ref().is_some_and(|ring| ring.funding.is_some()) {
                return Err(EngError::MemoryPlan(
                    "worker upload exceeds reserved slot".into(),
                ));
            }
            // A wider chunk than the ring was made for: the old ring goes first.
            if let Some(mut old) = held.take() {
                old.drain()?;
            }
        }
        if held.is_none() {
            let t0 = profile.then(std::time::Instant::now);
            match UploadRing::new(self, capacity) {
                Ok(ring) => {
                    if let Some(t0) = t0 {
                        let mut p = self.native_upload_profile.get();
                        p.ring_init_ns = p
                            .ring_init_ns
                            .saturating_add(t0.elapsed().as_nanos() as u64);
                        self.native_upload_profile.set(p);
                    }
                    *held = Some(ring);
                }
                Err(EngError::MemoryPlan(_)) => return Ok(None),
                Err(error) => return Err(error),
            }
        }
        let Some(ring) = held.as_mut() else {
            return Ok(None);
        };
        let result = run(ring);
        // Always drain on error so a caller dropping a partially uploaded buffer never frees a
        // destination with DMA in flight. On Ok inside an active UploadRingBatch, keep the ring
        // pipelined across consecutive tensors until the batch drains once at the end.
        let must_drain = result.is_err() || !self.upload_ring_batched.get();
        let drained = if must_drain {
            let t_drain = profile.then(std::time::Instant::now);
            let d = ring.drain();
            if let Some(t_drain) = t_drain {
                let mut p = self.native_upload_profile.get();
                p.drains += 1;
                p.drain_ns = p
                    .drain_ns
                    .saturating_add(t_drain.elapsed().as_nanos() as u64);
                self.native_upload_profile.set(p);
            }
            d
        } else {
            Ok(())
        };
        result.and_then(|value| drained.map(|()| Some(value)))
    }

    /// Uploads the chunks of `plan` into `buffer` through the page-locked ring, reading chunk
    /// n + 1 from the file while chunk n is copied. Returns `Ok(false)` with nothing written on
    /// hosts where page-locked memory is not available.
    fn upload_through_ring(
        &self,
        buffer: &DeviceBuffer,
        plan: RowChunkPlan,
        read: BlockReader<'_>,
    ) -> Result<bool, EngError> {
        let row_bytes = plan.row_bytes;
        let total_bytes = plan.rows.checked_mul(row_bytes).ok_or_else(|| {
            EngError::BadRequest("native upload ring byte length overflows usize".into())
        })?;
        let uploaded = self.with_upload_ring(plan.chunk_bytes(), |ring| {
            let vmm_lease = match buffer.vmm() {
                Some(vmm) => Some(vmm.acquire_lease(0..total_bytes, vmm.backing_generation())?),
                None => None,
            };
            let mut queued_any = false;
            let loop_res = (|| -> Result<(), EngError> {
                for first in (0..plan.rows).step_by(plan.per_chunk) {
                    let bytes = plan.count_of(first) * row_bytes;
                    let offset = first * row_bytes;
                    self.stage_chunk_leased(
                        ring,
                        buffer,
                        offset,
                        bytes,
                        vmm_lease.as_ref(),
                        |part| read(offset, part),
                    )?;
                    queued_any = true;
                }
                Ok(())
            })();
            let fence_res = if queued_any {
                match (buffer.vmm(), vmm_lease.as_ref()) {
                    (Some(vmm), Some(lease)) => {
                        vmm.record_lease_fence_if_not_capturing(self, lease, &ring.stream)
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
        })?;
        Ok(uploaded.is_some())
    }

    /// Fills the next staging buffer of `ring` through `fill` after its previous copy finishes
    /// and queues its copy to `buffer` at `offset`.
    pub(super) fn stage_chunk(
        &self,
        ring: &mut UploadRing,
        buffer: &DeviceBuffer,
        offset: usize,
        bytes: usize,
        fill: impl FnOnce(&mut [u8]) -> Result<(), EngError>,
    ) -> Result<(), EngError> {
        self.stage_chunk_leased(ring, buffer, offset, bytes, None, fill)
    }

    fn stage_chunk_leased(
        &self,
        ring: &mut UploadRing,
        buffer: &DeviceBuffer,
        offset: usize,
        bytes: usize,
        vmm_lease: Option<&VmmBackingLease>,
        fill: impl FnOnce(&mut [u8]) -> Result<(), EngError>,
    ) -> Result<(), EngError> {
        let profile = std::env::var("FIFI_LOAD_PROFILE").as_deref() == Ok("1");
        let slot = &mut ring.slots[ring.next];
        ring.next ^= 1;
        if slot.in_flight {
            slot.in_flight = false;
            let t_wait = profile.then(std::time::Instant::now);
            slot.buffer.wait(&slot.copied)?;
            if let Some(t_wait) = t_wait {
                let mut p = self.native_upload_profile.get();
                p.wait_ns = p.wait_ns.saturating_add(t_wait.elapsed().as_nanos() as u64);
                self.native_upload_profile.set(p);
            }
        }
        let t_read = profile.then(std::time::Instant::now);
        slot.buffer.fill(bytes, fill)?;
        if let Some(t_read) = t_read {
            let mut p = self.native_upload_profile.get();
            p.read_ns = p.read_ns.saturating_add(t_read.elapsed().as_nanos() as u64);
            p.chunks += 1;
            self.native_upload_profile.set(p);
        }
        if let Some(cache) = &buffer.alloc_cache {
            cache.settle()?;
        }
        let t_h2d = profile.then(std::time::Instant::now);
        self.copy_from_pinned(
            &ring.stream,
            &mut slot.buffer,
            0,
            buffer.range_or_leased(vmm_lease, offset, bytes)?,
        )?;
        ring.stream.record(&slot.copied)?;
        if let Some(t_h2d) = t_h2d {
            let mut p = self.native_upload_profile.get();
            p.h2d_ns = p.h2d_ns.saturating_add(t_h2d.elapsed().as_nanos() as u64);
            self.native_upload_profile.set(p);
        }
        slot.in_flight = true;
        Ok(())
    }

    /// A standalone dense matrix has no enclosing load plan. Reserve the
    /// destination before the first read, and keep the credit on the weight.
    pub(crate) fn upload_matrix(
        &self,
        tensor: QuantTensor<'_>,
        chunk_limit: usize,
        read: BlockReader<'_>,
    ) -> Result<NativeWeight, EngError> {
        self.ensure_usable()?;
        let quant = checked_native(tensor)?;
        let buffer = self.upload_weight_blocks(
            tensor.name,
            tensor.source_len,
            tensor.source_len / tensor.n_rows,
            chunk_limit,
            read,
        )?;
        NativeWeight::from_buffer(buffer, quant, tensor.k, tensor.n_rows, None)
    }

    /// Stream a standalone weight in its final encoding. A block is a native
    /// row or one dense scalar. Reserve the destination and worker slots before reading.
    pub(crate) fn upload_weight_blocks(
        &self,
        name: &str,
        bytes: usize,
        block_bytes: usize,
        chunk_limit: usize,
        read: BlockReader<'_>,
    ) -> Result<DeviceBuffer, EngError> {
        self.ensure_usable()?;
        let plan = block_plan(name, bytes, block_bytes, chunk_limit)?;
        let worker = ResourceLedger::cuda_worker_set_arc(std::slice::from_ref(self))?;
        let mut credit =
            self.fixed_credit(ResourceCategory::DenseWeights, bytes, worker.as_ref(), true)?;
        let mut upload = || self.upload_blocks(name, bytes, plan, read);
        let mut buffer = if let Some(ledger) = worker {
            let slot = plan.chunk_bytes();
            let slots = WorkerBacking::upload_slots(&ledger, slot)?;
            self.with_worker_upload(slots, slot, upload)?.0
        } else {
            upload()?
        };
        buffer.commit_weight(&mut credit)?;
        Ok(buffer)
    }

    /// Streams a raw weight for a caller that already holds destination credit.
    /// Refuses zero or misaligned lengths before reading or allocating.
    pub(crate) fn upload_raw_blocks(
        &self,
        name: &str,
        bytes: usize,
        block_bytes: usize,
        chunk_limit: usize,
        read: BlockReader<'_>,
    ) -> Result<DeviceBuffer, EngError> {
        self.ensure_usable()?;
        super::graph::ensure_closed("a raw block upload")?;
        let plan = block_plan(name, bytes, block_bytes, chunk_limit)?;
        self.upload_blocks(name, bytes, plan, read)
    }

    /// Streams `stripes` row-interleaved native matrices from one sequential source
    /// (`[k, stripes, n_rows]` in file order) into separate resident [`NativeWeight`]s.
    /// Reserves all destinations (and worker ring slots) before reading or allocating.
    pub(crate) fn upload_native_stripes(
        &self,
        tensor: QuantTensor<'_>,
        stripes: usize,
        chunk_limit: usize,
        read: BlockReader<'_>,
    ) -> Result<Vec<NativeWeight>, EngError> {
        self.ensure_usable()?;
        super::graph::ensure_closed("a striped native upload")?;
        if stripes == 0 {
            return Err(EngError::Checkpoint(format!(
                "tensor {} has zero interleaved stripes",
                tensor.name
            )));
        }
        let quant = checked_native(tensor)?;
        let row_bytes = tensor.source_len / tensor.n_rows;
        let stride = row_bytes.checked_mul(stripes).ok_or_else(|| {
            EngError::MemoryPlan(format!("tensor {} stripe stride overflows", tensor.name))
        })?;
        stride.checked_mul(tensor.n_rows).ok_or_else(|| {
            EngError::MemoryPlan(format!("tensor {} striped length overflows", tensor.name))
        })?;
        let worker = ResourceLedger::cuda_worker_set_arc(std::slice::from_ref(self))?;
        let mut credits: Vec<Option<WorkerBacking>> = (0..stripes)
            .map(|_| {
                self.fixed_credit(
                    ResourceCategory::DenseWeights,
                    tensor.source_len,
                    worker.as_ref(),
                    true,
                )
            })
            .collect::<Result<_, _>>()?;
        let plan = RowChunkPlan::new(tensor.n_rows, stride, chunk_limit);
        let stripe_chunk_bytes = plan.per_chunk * row_bytes;
        let has_worker = worker.is_some();
        let mut upload = || -> Result<Vec<DeviceBuffer>, EngError> {
            let mut merged = host_source(tensor.name, plan.chunk_bytes())?;
            let mut buffers = Vec::with_capacity(stripes);
            for credit in &mut credits {
                let mut buffer = self.alloc(tensor.source_len)?;
                buffer.commit_weight(credit)?;
                buffers.push(buffer);
            }
            let uploaded = self.with_upload_ring(stripe_chunk_bytes, |ring| {
                for first in (0..plan.rows).step_by(plan.per_chunk) {
                    let count = plan.count_of(first);
                    let stripe_bytes = count * row_bytes;
                    let chunk = &mut merged[..count * stride];
                    read(first * stride, chunk)?;
                    for (stripe, buffer) in buffers.iter().enumerate() {
                        self.stage_chunk(ring, buffer, first * row_bytes, stripe_bytes, |part| {
                            gather_stripe_rows(chunk, part, count, row_bytes, stride, stripe)
                        })?;
                    }
                }
                Ok::<(), EngError>(())
            })?;
            if uploaded.is_none() {
                if has_worker {
                    return Err(EngError::MemoryPlan("missing worker upload ring".into()));
                }
                let mut staging = host_source(tensor.name, stripe_chunk_bytes)?;
                for first in (0..plan.rows).step_by(plan.per_chunk) {
                    let count = plan.count_of(first);
                    let stripe_bytes = count * row_bytes;
                    let chunk = &mut merged[..count * stride];
                    read(first * stride, chunk)?;
                    for (stripe, buffer) in buffers.iter().enumerate() {
                        let raw = self.owned(buffer)?;
                        let part = &mut staging[..stripe_bytes];
                        gather_stripe_rows(chunk, part, count, row_bytes, stride, stripe)?;
                        super::host_write(buffer, raw, first * row_bytes, part)?;
                    }
                }
            }
            Ok(buffers)
        };
        let buffers = if let Some(ledger) = worker {
            let slots = WorkerBacking::upload_slots(&ledger, stripe_chunk_bytes)?;
            self.with_worker_upload(slots, stripe_chunk_bytes, upload)?
                .0
        } else {
            upload()?
        };
        buffers
            .into_iter()
            .map(|buffer| NativeWeight::from_buffer(buffer, quant, tensor.k, tensor.n_rows, None))
            .collect()
    }

    pub(crate) fn upload_matrix_bytes(
        &self,
        name: &str,
        ty: crate::weights::GgufType,
        k: usize,
        n_rows: usize,
        bytes: &[u8],
    ) -> Result<NativeWeight, EngError> {
        let tensor = QuantTensor {
            name,
            ty,
            k,
            n_rows,
            source_len: bytes.len(),
        };
        self.upload_matrix(tensor, super::CHUNK_LIMIT, &mut |at, dst| {
            let chunk = bytes.get(at..at + dst.len()).ok_or_else(|| {
                EngError::BadRequest(format!("a chunk of {name} escapes the tensor"))
            })?;
            dst.copy_from_slice(chunk);
            Ok(())
        })
    }

    /// Use the final encoded byte count, not the checkpoint's source length.
    pub(super) fn dense_credit(&self, bytes: usize) -> Result<Option<WorkerBacking>, EngError> {
        let worker = ResourceLedger::cuda_worker_set_arc(std::slice::from_ref(self))?;
        self.fixed_credit(ResourceCategory::DenseWeights, bytes, worker.as_ref(), true)
    }

    fn weight_buffer(
        &self,
        bytes: usize,
        create: impl FnOnce() -> Result<DeviceBuffer, EngError>,
    ) -> Result<DeviceBuffer, EngError> {
        let mut credit = self.dense_credit(bytes)?;
        let mut buffer = create()?;
        buffer.commit_weight(&mut credit)?;
        Ok(buffer)
    }

    pub(crate) fn upload_weight(&self, bytes: &[u8]) -> Result<DeviceBuffer, EngError> {
        self.weight_buffer(bytes.len(), || self.upload(bytes))
    }

    /// A planned load retains its group charge. A standalone replacement
    /// needs a durable charge of its own. Both pay for the overlap.
    pub(crate) fn replace_weight(
        &self,
        dst: &mut DeviceBuffer,
        bytes: &[u8],
    ) -> Result<(), EngError> {
        if dst.bytes() != bytes.len() {
            return Err(EngError::BadRequest(
                "replacement changed weight size".into(),
            ));
        }
        if matches!(dst.storage, super::BufferStorage::Device(_, Some(_))) {
            *dst = self.upload_weight(bytes)?;
        } else {
            let replacement =
                super::ArenaBacking::materialize(self.dense_credit(bytes.len())?, || {
                    self.upload(bytes)
                })?;
            *dst = replacement.buffer;
        }
        Ok(())
    }

    pub(crate) fn allocate_weight(&self, bytes: usize) -> Result<DeviceBuffer, EngError> {
        self.weight_buffer(bytes, || self.allocate(bytes))
    }

    /// Reads a tensor of any type with a native kernel (`QuantType::from_gguf`) through `read`
    /// in chunks of whole rows. Uploads the file's own blocks into one device allocation made
    /// up front.
    ///
    /// A chunk holds as many whole rows as fit `chunk_limit` bytes and at least one, however wide
    /// the row. The last chunk may be short. Returns `Checkpoint` naming the tensor for another
    /// type, or for a `k` off the type's block grid or above the matvec limit. Returns the same
    /// error for a zero row count or a wrong source length. Returns `MemoryPlan` on insufficient
    /// device space for the blocks or insufficient host space for the chunk. An error from `read`
    /// is returned unchanged. A failed read or upload drops the device owner. Cleanup is skipped
    /// after terminal failure.
    pub(crate) fn upload_native(
        &self,
        tensor: QuantTensor<'_>,
        chunk_limit: usize,
        read: BlockReader<'_>,
    ) -> Result<NativeWeight, EngError> {
        self.ensure_usable()?;
        super::graph::ensure_closed("a native upload")?;
        let quant = checked_native(tensor)?;
        let rows = tensor.n_rows;
        let plan = RowChunkPlan::new(rows, tensor.source_len / rows, chunk_limit);
        let buffer = self.upload_blocks(tensor.name, tensor.source_len, plan, read)?;
        NativeWeight::from_buffer(buffer, quant, tensor.k, rows, None)
    }

    fn upload_blocks(
        &self,
        name: &str,
        bytes: usize,
        plan: RowChunkPlan,
        read: BlockReader<'_>,
    ) -> Result<DeviceBuffer, EngError> {
        let row_bytes = plan.row_bytes;
        let profile = std::env::var("FIFI_LOAD_PROFILE").as_deref() == Ok("1");
        let t_alloc = profile.then(std::time::Instant::now);
        let buffer = self.alloc(bytes)?;
        if let Some(t_alloc) = t_alloc {
            let mut p = self.native_upload_profile.get();
            p.tensors += 1;
            p.bytes = p.bytes.saturating_add(bytes as u64);
            p.alloc_ns = p
                .alloc_ns
                .saturating_add(t_alloc.elapsed().as_nanos() as u64);
            self.native_upload_profile.set(p);
        }
        let raw = self.owned(&buffer)?;
        if !self.upload_through_ring(&buffer, plan, read)? {
            // No page-locked memory to be had: the chunks go through one pageable buffer.
            let mut source = host_source(name, plan.chunk_bytes())?;
            for first in (0..plan.rows).step_by(plan.per_chunk) {
                let part = &mut source[..plan.count_of(first) * row_bytes];
                read(first * row_bytes, part)?;
                let _dispatch = self.enter()?;
                super::host_write(&buffer, raw, first * row_bytes, part)?;
            }
        }
        Ok(buffer)
    }

    /// Uploads a native quantized weight tensor into an elastic stock-driver CUDA VMM buffer bound
    /// to authoritative [`ResourceLedgerVmmHooks`]. Reserves stable virtual address space for the
    /// full tensor and maps physical granules at runtime-queried granularity. Uploads rows through
    /// the shared pinned ring (or pageable fallback) and records exact per-chunk occupancy.
    ///
    /// Shared by routed expert stacks and elastic dense weights.
    pub(crate) fn upload_native_vmm(
        &self,
        tensor: QuantTensor<'_>,
        chunk_limit: usize,
        hooks: ResourceLedgerVmmHooks,
        read: BlockReader<'_>,
    ) -> Result<NativeWeight, EngError> {
        self.upload_native_vmm_with_reserve(tensor, chunk_limit, hooks, None, read)
    }

    /// Uploads a compacted expert-stack prefix into a VMM buffer whose virtual address range
    /// spans `reserve_bytes`, the full stack. The upload maps and publishes only chunks covering
    /// `tensor.source_len`. Full-stack VA reservation leaves the tail `Unallocated` on stable
    /// virtual addresses for in-place VMM growth and full restore.
    pub(crate) fn upload_native_vmm_prefix(
        &self,
        tensor: QuantTensor<'_>,
        chunk_limit: usize,
        hooks: ResourceLedgerVmmHooks,
        reserve_bytes: usize,
        read: BlockReader<'_>,
    ) -> Result<NativeWeight, EngError> {
        if reserve_bytes < tensor.source_len {
            return Err(EngError::BadRequest(format!(
                "tensor {} VMM prefix reserve {reserve_bytes} bytes is smaller than its {} byte prefix",
                tensor.name, tensor.source_len
            )));
        }
        self.upload_native_vmm_with_reserve(tensor, chunk_limit, hooks, Some(reserve_bytes), read)
    }

    fn upload_native_vmm_with_reserve(
        &self,
        tensor: QuantTensor<'_>,
        chunk_limit: usize,
        hooks: ResourceLedgerVmmHooks,
        reserve_bytes: Option<usize>,
        read: BlockReader<'_>,
    ) -> Result<NativeWeight, EngError> {
        self.ensure_usable()?;
        super::graph::ensure_closed("a VMM native upload")?;
        let quant = checked_native(tensor)?;
        let name = tensor.name;
        let row_bytes = quant.weight_bytes(1, tensor.k).ok_or_else(|| {
            EngError::Checkpoint(format!(
                "tensor {name} has {} values, which the native block grid cannot hold",
                tensor.k
            ))
        })?;
        let reserve_bytes = reserve_bytes.unwrap_or(tensor.source_len);
        if !reserve_bytes.is_multiple_of(row_bytes) {
            return Err(EngError::BadRequest(format!(
                "tensor {name} VMM reserve {reserve_bytes} bytes is not a whole row of {row_bytes} bytes"
            )));
        }
        let reserve_rows = reserve_bytes / row_bytes;
        let plan = RowChunkPlan::new(tensor.n_rows, row_bytes, chunk_limit);
        let mut vmm = self.reserve_vmm(hooks, reserve_bytes, None)?;
        let map_chunks = if reserve_bytes == tensor.source_len {
            vmm.chunk_count()
        } else {
            tensor.source_len.div_ceil(vmm.chunk_bytes())
        };
        vmm.map_chunks(0..map_chunks, 0, &|| false)?;
        sync_vmm_occupied_bytes(&mut vmm, tensor.source_len)?;
        let buffer = DeviceBuffer::from_vmm(vmm);
        self.populate_vmm_buffer(&buffer, plan, name, read)?;
        let mut weight = NativeWeight::from_buffer(buffer, quant, tensor.k, reserve_rows, None)?;
        // The VA spans the full stack, while only the uploaded prefix rows are active.
        weight.n_rows = tensor.n_rows;
        Ok(weight)
    }

    fn populate_vmm_buffer(
        &self,
        buffer: &DeviceBuffer,
        plan: RowChunkPlan,
        name: &str,
        read: BlockReader<'_>,
    ) -> Result<(), EngError> {
        let row_bytes = plan.row_bytes;
        if !self.upload_through_ring(buffer, plan, read)? {
            let mut source = host_source(name, plan.chunk_bytes())?;
            let stream = self.stream()?;
            for first in (0..plan.rows).step_by(plan.per_chunk) {
                let part = &mut source[..plan.count_of(first) * row_bytes];
                read(first * row_bytes, part)?;
                buffer.write_at(&stream, first * row_bytes, part)?;
            }
            stream.synchronize()?;
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum VmmResidentPlan {
    Resident,
    Evicted,
    Invalid(Option<VmmChunkState>),
}

/// Classifies the chunk state of a standalone whole-weight VMM buffer so
/// surrender and restore refuse quarantined or partially mapped layouts.
pub(super) fn classify_whole_weight_chunks(states: &[VmmChunkState]) -> VmmResidentPlan {
    if states.is_empty() {
        return VmmResidentPlan::Invalid(None);
    }
    if states.iter().all(|&s| s == VmmChunkState::Published) {
        return VmmResidentPlan::Resident;
    }
    if states
        .iter()
        .all(|&s| matches!(s, VmmChunkState::Unallocated | VmmChunkState::Released))
    {
        return VmmResidentPlan::Evicted;
    }
    let bad = states
        .iter()
        .copied()
        .find(|&s| {
            !matches!(
                s,
                VmmChunkState::Published | VmmChunkState::Unallocated | VmmChunkState::Released
            )
        })
        .unwrap_or(states[0]);
    VmmResidentPlan::Invalid(Some(bad))
}

fn chunk_states(vmm: &DeviceVmmBuffer) -> Vec<VmmChunkState> {
    (0..vmm.chunk_count())
        .filter_map(|idx| vmm.chunk_state(idx))
        .collect()
}

/// Synchronizes per-chunk `occupied_bytes` across all `Published` chunks of `vmm` to match the
/// active logical prefix `active_bytes` so `ResourceLedger` distinguishes occupied payload from
/// trailing partial-granule stranding.
pub(crate) fn sync_vmm_occupied_bytes(
    vmm: &mut DeviceVmmBuffer,
    active_bytes: usize,
) -> Result<(), EngError> {
    let chunk_bytes = vmm.chunk_bytes();
    let chunk_count = vmm.chunk_count();
    let mut remaining = active_bytes;
    for idx in 0..chunk_count {
        let take = remaining.min(chunk_bytes);
        remaining = remaining.saturating_sub(take);
        if vmm.chunk_state(idx) == Some(VmmChunkState::Published) {
            vmm.set_chunk_occupied_bytes(idx, take as u64)?;
        }
    }
    Ok(())
}

/// Frees a mapping on read failure without ever exposing its device pointer.
struct MappedStaging {
    raw: Option<native::resident::mailbox::UnpublishedMapped>,
    lease: Rc<super::Lease>,
    bytes: usize,
}

impl Drop for MappedStaging {
    fn drop(&mut self) {
        if let Some(raw) = self.raw.take() {
            let lease = Rc::clone(&self.lease);
            let bytes = self.bytes;
            super::graph::run_or_defer(move || {
                let device = lease.device();
                let _lease = lease;
                super::stream::release(
                    raw.publish(),
                    native::resident::mailbox::mapped_free,
                    &super::LIVE_PINNED,
                    bytes,
                    device,
                );
            });
        }
    }
}

impl DeviceBuffer {
    // Caller keeps the pending credit until after the buffer drops on error.
    fn commit_weight(&mut self, credit: &mut Option<WorkerBacking>) -> Result<(), EngError> {
        if let Some(charge) = credit {
            let super::BufferStorage::Device(raw, slot @ None) = &mut self.storage else {
                return Err(EngError::MemoryPlan(
                    "expected fresh device weight backing".into(),
                ));
            };
            charge.commit(raw.bytes() as u64)?;
            *slot = credit.take().map(Box::new);
        }
        Ok(())
    }
}

impl NativeWeight {
    /// A weight over a device buffer that the caller fills with the file's native blocks. This
    /// supports a stack staged into the buffer after the weight exists. The buffer must hold
    /// exactly the bytes of `n_rows` rows of `k` values.
    pub(crate) fn from_buffer(
        buffer: DeviceBuffer,
        quant: QuantType,
        k: usize,
        n_rows: usize,
        experts: Option<usize>,
    ) -> Result<Self, EngError> {
        let want = quant.weight_bytes(n_rows, k);
        if want != Some(buffer.bytes()) {
            return Err(EngError::BadRequest(format!(
                "a native weight of {n_rows} rows of {k} values holds {want:?} bytes, the buffer has {}",
                buffer.bytes()
            )));
        }
        Ok(Self {
            buffer,
            quant,
            k,
            n_rows,
            experts,
        })
    }

    /// Rows (output values per token) of the weight, as the TOTAL row count. For a rank-3 stack,
    /// the weight holds `experts` consecutive matrices of `n_rows / experts` rows each (the depth
    /// rides `experts()`).
    pub(crate) fn n_rows(&self) -> usize {
        self.n_rows
    }

    pub(crate) fn k(&self) -> usize {
        self.k
    }

    /// The stack depth of a rank-3 tensor, `None` for a plain matrix. Read by the resident
    /// step's native stack lookups.
    pub(crate) fn experts(&self) -> Option<usize> {
        self.experts
    }

    pub(crate) fn quant(&self) -> QuantType {
        self.quant
    }

    /// The device blocks, for kernel invocations and parity checks.
    pub(crate) fn buffer(&self) -> &DeviceBuffer {
        &self.buffer
    }

    /// The stored bytes of the weight's underlying allocation (reserved VA ceiling for VMM).
    #[cfg(feature = "native-cuda")]
    pub(crate) fn bytes(&self) -> usize {
        self.buffer.bytes()
    }

    /// Active logical byte span covered by `self.n_rows` rows of `self.k` values (`<= bytes()`).
    pub(crate) fn active_bytes(&self) -> usize {
        self.quant
            .weight_bytes(self.n_rows, self.k)
            .unwrap_or_else(|| self.buffer.bytes())
    }

    /// Returns `true` for a weight backed by an elastic [`DeviceVmmBuffer`].
    pub(crate) fn is_vmm(&self) -> bool {
        self.buffer.vmm().is_some()
    }

    /// Borrows the underlying [`DeviceVmmBuffer`] for a VMM-backed weight.
    pub(crate) fn vmm(&self) -> Option<&DeviceVmmBuffer> {
        self.buffer.vmm()
    }

    /// Returns `true` for a weight with full resident backing. Conventional and
    /// host-mapped weights always return `true`. VMM weights require every
    /// chunk in state `Published`.
    #[cfg_attr(
        not(test),
        allow(
            dead_code,
            reason = "elastic dense-weight residency contract staged ahead of production callers"
        )
    )]
    pub(crate) fn vmm_resident(&self) -> bool {
        let Some(vmm) = self.buffer.vmm() else {
            return true;
        };
        classify_whole_weight_chunks(&chunk_states(vmm)) == VmmResidentPlan::Resident
    }

    /// Releases all physical granules of a standalone VMM-backed dense weight.
    /// Preserves its virtual address reservation and bumps generation to
    /// invalidate stale graphs. Returns released physical bytes, or `0` for an
    /// already surrendered weight.
    #[cfg_attr(
        not(test),
        allow(
            dead_code,
            reason = "elastic dense-weight residency contract staged ahead of production callers"
        )
    )]
    pub(crate) fn surrender_vmm_backing(
        &mut self,
        ctx: &CudaContext,
        cancelled: &dyn Fn() -> bool,
    ) -> Result<u64, EngError> {
        ctx.ensure_usable()?;
        super::graph::ensure_closed("surrendering VMM weight backing")?;
        if self.experts.is_some() {
            return Err(EngError::MemoryPlan(
                "dense_vmm_expert_stack: use CompactedExpertStore for rank-3 expert stacks".into(),
            ));
        }
        let Some(vmm) = self.buffer.vmm_mut() else {
            return Err(EngError::MemoryPlan(
                "dense_vmm_not_backed: weight has conventional or host-mapped backing".into(),
            ));
        };
        vmm.check_unmap_ready()?;
        let states = chunk_states(vmm);
        let before_bytes = vmm.accounting().published_physical_bytes;
        match classify_whole_weight_chunks(&states) {
            VmmResidentPlan::Evicted => Ok(0),
            VmmResidentPlan::Resident => {
                vmm.unmap_chunks(0..states.len(), cancelled)?;
                Ok(before_bytes.saturating_sub(vmm.accounting().published_physical_bytes))
            }
            VmmResidentPlan::Invalid(state) => Err(EngError::MemoryPlan(format!(
                "dense_vmm_chunk_state: cannot surrender chunk in state {state:?}"
            ))),
        }
    }

    /// Remaps physical backing into the preserved VA range of a surrendered
    /// standalone dense weight and repopulates it via `read`. Returns newly
    /// mapped physical bytes, or `0` for an already resident weight. On any
    /// failure after mapping, unmaps the chunks to return credit while keeping
    /// the VA.
    #[cfg_attr(
        not(test),
        allow(
            dead_code,
            reason = "elastic dense-weight residency contract staged ahead of production callers"
        )
    )]
    pub(crate) fn restore_vmm_backing(
        &mut self,
        ctx: &CudaContext,
        chunk_limit: usize,
        read: BlockReader<'_>,
        cancelled: &dyn Fn() -> bool,
    ) -> Result<u64, EngError> {
        ctx.ensure_usable()?;
        super::graph::ensure_closed("restoring VMM weight backing")?;
        if self.experts.is_some() {
            return Err(EngError::MemoryPlan(
                "dense_vmm_expert_stack: use CompactedExpertStore for rank-3 expert stacks".into(),
            ));
        }
        let row_bytes = self.quant.weight_bytes(1, self.k).ok_or_else(|| {
            EngError::Checkpoint(format!(
                "vmm weight has {} values, which the native block grid cannot hold",
                self.k
            ))
        })?;
        let active = self.active_bytes();
        let plan = RowChunkPlan::new(self.n_rows, row_bytes, chunk_limit);
        let Some(vmm) = self.buffer.vmm_mut() else {
            return Err(EngError::MemoryPlan(
                "dense_vmm_not_backed: weight has conventional or host-mapped backing".into(),
            ));
        };
        let states = chunk_states(vmm);
        let chunk_count = states.len();
        match classify_whole_weight_chunks(&states) {
            VmmResidentPlan::Resident => return Ok(0),
            VmmResidentPlan::Evicted => {}
            VmmResidentPlan::Invalid(state) => {
                return Err(EngError::MemoryPlan(format!(
                    "dense_vmm_chunk_state: cannot restore chunk in state {state:?}"
                )));
            }
        }
        let before_bytes = vmm.accounting().published_physical_bytes;
        let _gen = vmm.map_chunks(0..chunk_count, 0, cancelled)?;
        let mapped_bytes = vmm
            .accounting()
            .published_physical_bytes
            .saturating_sub(before_bytes);
        let sync_res = sync_vmm_occupied_bytes(vmm, active);
        let res = sync_res
            .and_then(|()| ctx.populate_vmm_buffer(&self.buffer, plan, "vmm weight restore", read));
        if let Err(err) = res {
            if let Some(vmm) = self.buffer.vmm_mut() {
                let _ = vmm.unmap_chunks(0..chunk_count, &|| false);
            }
            return Err(err);
        }
        Ok(mapped_bytes)
    }

    /// Mutably borrows the underlying [`DeviceVmmBuffer`] for a VMM-backed weight.
    pub(crate) fn vmm_mut(&mut self) -> Option<&mut DeviceVmmBuffer> {
        self.buffer.vmm_mut()
    }

    /// Updates the active expert count and row span of a VMM-backed expert stack after an in-place
    /// shrink or restore. Checks mapped physical coverage and refreshes per-chunk occupancy.
    pub(crate) fn set_active_experts(
        &mut self,
        experts: usize,
        rows_per_expert: usize,
    ) -> Result<(), EngError> {
        if experts == 0 {
            return Err(EngError::BadRequest(
                "native weight: active expert count must be non-zero".to_owned(),
            ));
        }
        let n_rows = experts.checked_mul(rows_per_expert).ok_or_else(|| {
            EngError::BadRequest(format!(
                "native weight: {experts} experts of {rows_per_expert} rows overflow"
            ))
        })?;
        let active = self.quant.weight_bytes(n_rows, self.k).ok_or_else(|| {
            EngError::BadRequest(format!(
                "native weight: {n_rows} rows of {} values overflow",
                self.k
            ))
        })?;
        if active > self.buffer.bytes() {
            return Err(EngError::BadRequest(format!(
                "native weight: active span {active} exceeds allocation {}",
                self.buffer.bytes()
            )));
        }
        if let Some(vmm) = self.buffer.vmm_mut() {
            let chunk_bytes = vmm.chunk_bytes().max(1);
            let required_chunks = active.div_ceil(chunk_bytes);
            for idx in 0..required_chunks {
                if vmm.chunk_state(idx) != Some(VmmChunkState::Published) {
                    return Err(EngError::BadRequest(format!(
                        "native weight: active span {active} requires published prefix chunk {idx}"
                    )));
                }
            }
            sync_vmm_occupied_bytes(vmm, active)?;
        }
        self.experts = Some(experts);
        self.n_rows = n_rows;
        Ok(())
    }

    /// Acquires an authoritative VMM backing lease covering `0..self.active_bytes()` for a
    /// VMM-backed weight. Returns `Ok(None)` for conventional or host-mapped weights.
    pub(crate) fn acquire_active_vmm_lease(&self) -> Result<Option<VmmBackingLease>, EngError> {
        let Some(vmm) = self.buffer.vmm() else {
            return Ok(None);
        };
        let len = self.active_bytes();
        vmm.acquire_lease(0..len, vmm.backing_generation())
            .map(Some)
    }

    /// Returns the active [`DeviceRange`] (`0..self.active_bytes()`), attaching `lease` for a
    /// VMM weight.
    pub(crate) fn active_range<'a>(
        &'a self,
        lease: Option<&'a VmmBackingLease>,
    ) -> Result<DeviceRange<'a>, EngError> {
        self.buffer.range_or_leased(lease, 0, self.active_bytes())
    }

    /// Records the asynchronous stream completion fence for `lease` before dropping it.
    pub(crate) fn finish_vmm_lease(
        &self,
        ctx: &CudaContext,
        stream: &DeviceStream,
        lease: Option<VmmBackingLease>,
    ) -> Result<(), EngError> {
        let fence = match (self.buffer.vmm(), lease.as_ref()) {
            (Some(vmm), Some(l)) => vmm.record_lease_fence_if_not_capturing(ctx, l, stream),
            _ => Ok(None),
        };
        drop(lease);
        fence.map(|_| ())
    }

    /// Records the stack depth of a rank-3 tensor (`None` for a plain matrix). The upload
    /// reads only the tensor's flattened shape, so the loader writes the depth it read from
    /// the GGUF dims here.
    pub(crate) fn with_experts(mut self, experts: Option<usize>) -> Self {
        self.experts = experts;
        self
    }
}

/// A weight held as the file's native blocks: what the native GEMMs read of it.
pub(crate) trait NativeBlocks {
    fn quant(&self) -> QuantType;
    /// Values per row.
    fn k(&self) -> usize;
    /// Rows: output values per token.
    fn n_rows(&self) -> usize;
    /// The buffer of the device blocks, row after row from [`Self::offset`].
    fn buffer(&self) -> &DeviceBuffer;
    /// The byte offset of the first row in [`Self::buffer`].
    fn offset(&self) -> usize {
        0
    }
    /// Column-invariant quantized matvec over this weight's native blocks.
    fn matvec_invariant(
        &self,
        ctx: &CudaContext,
        stream: &DeviceStream,
        x_q8: DeviceRange<'_>,
        y: DeviceRange<'_>,
        ncols: usize,
    ) -> Result<(), EngError> {
        ctx.matvec_blocks_invariant(stream, self, x_q8, y, ncols)
    }
}

impl<W: NativeBlocks + ?Sized> NativeBlocks for &W {
    fn quant(&self) -> QuantType {
        (**self).quant()
    }
    fn k(&self) -> usize {
        (**self).k()
    }
    fn n_rows(&self) -> usize {
        (**self).n_rows()
    }
    fn buffer(&self) -> &DeviceBuffer {
        (**self).buffer()
    }
    fn offset(&self) -> usize {
        (**self).offset()
    }
    fn matvec_invariant(
        &self,
        ctx: &CudaContext,
        stream: &DeviceStream,
        x_q8: DeviceRange<'_>,
        y: DeviceRange<'_>,
        ncols: usize,
    ) -> Result<(), EngError> {
        (**self).matvec_invariant(ctx, stream, x_q8, y, ncols)
    }
}

impl NativeBlocks for NativeWeight {
    fn quant(&self) -> QuantType {
        self.quant
    }
    fn k(&self) -> usize {
        self.k
    }
    fn n_rows(&self) -> usize {
        self.n_rows
    }
    fn buffer(&self) -> &DeviceBuffer {
        &self.buffer
    }
    fn matvec_invariant(
        &self,
        ctx: &CudaContext,
        stream: &DeviceStream,
        x_q8: DeviceRange<'_>,
        y: DeviceRange<'_>,
        ncols: usize,
    ) -> Result<(), EngError> {
        ctx.matvec_native_invariant(stream, self, x_q8, y, ncols)
    }
}

/// Native blocks in a buffer another owner keeps, for a family whose weights rest in its own
/// device buffers.
#[derive(Clone, Copy)]
pub(crate) struct BorrowedNativeWeight<'a> {
    buffer: &'a DeviceBuffer,
    offset: usize,
    quant: QuantType,
    k: usize,
    n_rows: usize,
}

impl<'a> BorrowedNativeWeight<'a> {
    /// The first `n_rows` rows of `k` values of `quant` at the start of `codes`, which must hold
    /// at least their bytes.
    pub(crate) fn new(
        codes: DeviceRange<'a>,
        quant: QuantType,
        k: usize,
        n_rows: usize,
    ) -> Result<Self, EngError> {
        match quant.weight_bytes(n_rows, k) {
            Some(want) if want <= codes.bytes() => Ok(Self {
                buffer: codes.buffer(),
                offset: codes.offset(),
                quant,
                k,
                n_rows,
            }),
            want => Err(EngError::BadRequest(format!(
                "a native weight of {n_rows} rows of {k} values holds {want:?} bytes, the range has {}",
                codes.bytes()
            ))),
        }
    }
}

impl NativeBlocks for BorrowedNativeWeight<'_> {
    fn quant(&self) -> QuantType {
        self.quant
    }
    fn k(&self) -> usize {
        self.k
    }
    fn n_rows(&self) -> usize {
        self.n_rows
    }
    fn buffer(&self) -> &DeviceBuffer {
        self.buffer
    }
    fn offset(&self) -> usize {
        self.offset
    }
}

fn block_plan(
    name: &str,
    bytes: usize,
    block_bytes: usize,
    chunk_limit: usize,
) -> Result<RowChunkPlan, EngError> {
    if block_bytes == 0 || bytes == 0 || !bytes.is_multiple_of(block_bytes) {
        return Err(EngError::Checkpoint(format!(
            "tensor {name} cannot form whole {block_bytes}-byte blocks from {bytes} bytes"
        )));
    }
    Ok(RowChunkPlan::new(
        bytes / block_bytes,
        block_bytes,
        chunk_limit,
    ))
}

/// Checks the tensor of a native upload. The type must have a native kernel
/// (`QuantType::from_gguf`). `k` must be a positive multiple of the type's block size up to
/// `native::MAX_DIM`. `n_rows` must be at least one, with any count (no 8-row rule). The source
/// length must equal the native byte count.
fn checked_native(tensor: QuantTensor<'_>) -> Result<QuantType, EngError> {
    let Some(quant) = QuantType::from_gguf(tensor.ty) else {
        return Err(EngError::Checkpoint(format!(
            "tensor {} has type {:?}, which the CUDA native weights do not take",
            tensor.name, tensor.ty
        )));
    };
    let shape = |why: &str| {
        EngError::Checkpoint(format!(
            "tensor {} has {} rows of {} values, which the native layout cannot hold: {why}",
            tensor.name, tensor.n_rows, tensor.k
        ))
    };
    if tensor.n_rows == 0 {
        return Err(shape("the row count is zero"));
    }
    if tensor.k == 0 || !tensor.k.is_multiple_of(quant.block_size()) {
        return Err(shape("k is off the type's block grid"));
    }
    if tensor.k > native::MAX_DIM {
        return Err(shape("k is above the matvec limit"));
    }
    if quant.weight_bytes(tensor.n_rows, tensor.k) != Some(tensor.source_len) {
        return Err(EngError::Checkpoint(format!(
            "tensor {} has {} bytes of blocks for {} rows of {} values",
            tensor.name, tensor.source_len, tensor.n_rows, tensor.k
        )));
    }
    Ok(quant)
}

/// Copies one stripe's contiguous row blocks out of a row-interleaved chunk.
pub(super) fn gather_stripe_rows(
    src: &[u8],
    dst: &mut [u8],
    rows: usize,
    row_bytes: usize,
    stride: usize,
    stripe: usize,
) -> Result<(), EngError> {
    let offset = stripe
        .checked_mul(row_bytes)
        .ok_or_else(|| EngError::BadRequest("striped upload offset overflows".into()))?;
    let need_src = rows
        .checked_mul(stride)
        .ok_or_else(|| EngError::BadRequest("striped upload source length overflows".into()))?;
    let need_dst = rows
        .checked_mul(row_bytes)
        .ok_or_else(|| EngError::BadRequest("striped upload target length overflows".into()))?;
    if src.len() != need_src
        || dst.len() != need_dst
        || offset.checked_add(row_bytes) > Some(stride)
    {
        return Err(EngError::BadRequest(format!(
            "striped upload mismatch: src={} (want {need_src}), dst={} (want {need_dst}), offset={offset}, row={row_bytes}, stride={stride}",
            src.len(),
            dst.len()
        )));
    }
    for row in 0..rows {
        let from = row * stride + offset;
        let to = row * row_bytes;
        dst[to..to + row_bytes].copy_from_slice(&src[from..from + row_bytes]);
    }
    Ok(())
}

#[cfg(test)]
mod tests;
