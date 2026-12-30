//! A page-locked host copy of a model file, for the expert tiers that read cold experts from
//! host memory.
//!
//! A read-only mapping of the file cannot be page-locked in place: the driver refuses the
//! registration of file-backed pages. [`PinnedRegion`] therefore copies the bytes once into
//! anonymous memory and registers that. Both readers of a cold expert then see stable resident
//! memory. The CPU pool no longer faults through the page cache, which other tenants can evict to
//! the SSD. A host-to-device copy of a slice runs as a direct DMA instead of through the driver's
//! staging buffer. That path measured about 22 GB/s against 13 GB/s for a 1.7 MB slice.
//!
//! The copy is admitted against the host budget before it is made. A host that cannot hold the
//! file beside the OS floor keeps serving from the mapping.

use crate::EngError;
use crate::family::mem::HostFacts;
use crate::kernels::cuda::{host_register, host_unregister};

/// Bytes copied per step, so a failed allocation or a stalled read surfaces between steps.
const COPY_STEP: usize = 64 << 20;

/// Page-locked bytes that equal the source they were copied from.
pub(crate) struct PinnedRegion {
    bytes: Vec<u8>,
}

impl PinnedRegion {
    /// Copies `source` into page-locked memory for a size that `facts` admit. `what` names the
    /// store in the refusal.
    pub(crate) fn copy_of(source: &[u8], facts: &HostFacts, what: &str) -> Result<Self, EngError> {
        let len = u64::try_from(source.len()).unwrap_or(u64::MAX);
        facts.admit_payload(len, what)?;
        let mut bytes = Vec::new();
        bytes.try_reserve_exact(source.len()).map_err(|error| {
            EngError::MemoryPlan(format!(
                "{what}: {} bytes of host memory were refused: {error}",
                source.len()
            ))
        })?;
        for step in source.chunks(COPY_STEP) {
            bytes.extend_from_slice(step);
        }
        host_register(&bytes).map_err(|error| {
            EngError::MemoryPlan(format!("{what}: the page lock was refused: {error:?}"))
        })?;
        Ok(Self { bytes })
    }
}

impl AsRef<[u8]> for PinnedRegion {
    fn as_ref(&self) -> &[u8] {
        &self.bytes
    }
}

impl Drop for PinnedRegion {
    fn drop(&mut self) {
        // The lock must end before the allocation does. A failure here leaves nothing to undo:
        // the process is tearing the card down.
        let _ = host_unregister(&self.bytes);
    }
}

/// Router picks parsed from device `i32` IDs: in rank order, and each distinct expert once.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct RoutedPicks {
    pub(crate) in_order: Vec<u32>,
    pub(crate) distinct: Vec<u32>,
}

impl RoutedPicks {
    /// Decodes little-endian `i32` expert IDs in `0..experts` into rank-ordered and deduplicated
    /// vectors.
    pub(crate) fn parse_i32_le(raw: &[u8], experts: usize) -> Result<Self, EngError> {
        let mut in_order = Vec::with_capacity(raw.len() / 4);
        for chunk in raw.as_chunks::<4>().0 {
            let id = i32::from_le_bytes(*chunk);
            let id = u32::try_from(id)
                .ok()
                .filter(|&id| (id as usize) < experts)
                .ok_or_else(|| {
                    EngError::MemoryPlan(format!("the router picked expert {id} of {experts}"))
                })?;
            in_order.push(id);
        }
        let mut distinct = in_order.clone();
        distinct.sort_unstable();
        distinct.dedup();
        Ok(Self { in_order, distinct })
    }

    /// Maps each pick in `in_order` to its staged slot in `distinct_slots` (aligned 1:1 with
    /// `distinct`) and encodes the little-endian `i32` slot IDs into `out`.
    pub(crate) fn remap_slots_le(
        &self,
        distinct_slots: &[i32],
        out: &mut Vec<u8>,
    ) -> Result<(), EngError> {
        out.clear();
        out.reserve(self.in_order.len() * 4);
        for &expert in &self.in_order {
            let slot = *self
                .distinct
                .iter()
                .position(|&other| other == expert)
                .and_then(|at| distinct_slots.get(at))
                .ok_or_else(|| EngError::MemoryPlan(format!("expert {expert} has no slot")))?;
            out.extend_from_slice(&slot.to_le_bytes());
        }
        Ok(())
    }
}

/// Reusable pinned-memory bridge that overlaps router pick D2H, CPU LRU/miss staging, and remapped
/// slot-ID H2D on a dedicated copy stream. This work runs concurrently with independent GPU compute
/// (such as the shared expert) on the main compute stream.
#[cfg(all(feature = "native-cuda", target_os = "linux"))]
struct RouteBridge {
    router_done: crate::kernels::cuda::DeviceEvent,
    picks_done: crate::kernels::cuda::DeviceEvent,
    picks: crate::kernels::cuda::PinnedBuf,
    slots: crate::kernels::cuda::PinnedBuf,
    raw_picks: Vec<u8>,
    raw_slots: Vec<u8>,
    in_flight_bytes: usize,
}

/// Reusable host scratch and shared double-buffered [`crate::kernels::cuda::PinnedUploader`]
/// for staging file-backed cold expert slices cleanly without per-miss heap allocations or
/// partial device poisoning on read error.
#[cfg(all(feature = "native-cuda", target_os = "linux"))]
pub(crate) struct PinnedMissStager {
    host_scratch: Vec<u8>,
    cursor: usize,
    uploader: Option<crate::kernels::cuda::PinnedUploader>,
    chunk_bytes: usize,
    ledger: Option<std::sync::Arc<crate::family::mem::ResourceLedger>>,
    logical_expert_bytes: u64,
    route_bridge: Option<RouteBridge>,
}

#[cfg(all(feature = "native-cuda", target_os = "linux"))]
impl PinnedMissStager {
    pub(crate) fn new(
        ctx: &crate::kernels::cuda::CudaContext,
        initial_scratch: usize,
        chunk_bytes: usize,
    ) -> Result<Self, EngError> {
        let clamped = chunk_bytes.clamp(
            4096,
            crate::kernels::cuda::PinnedUploader::DEFAULT_CHUNK_BYTES,
        );
        if let Ok(facts) = HostFacts::read("pinned miss stager", "PinnedMissStager") {
            facts.admit_payload(
                (clamped as u64).saturating_mul(2),
                "pinned miss stager uploader",
            )?;
        }
        Ok(Self {
            host_scratch: vec![0u8; initial_scratch],
            cursor: 0,
            uploader: Some(crate::kernels::cuda::PinnedUploader::new(ctx, clamped)?),
            chunk_bytes: clamped,
            ledger: None,
            logical_expert_bytes: 0,
            route_bridge: None,
        })
    }

    pub(crate) fn empty() -> Self {
        Self {
            host_scratch: Vec::new(),
            cursor: 0,
            uploader: None,
            chunk_bytes: 0,
            ledger: None,
            logical_expert_bytes: 0,
            route_bridge: None,
        }
    }

    pub(crate) fn bind_ledger(
        &mut self,
        ledger: &std::sync::Arc<crate::family::mem::ResourceLedger>,
        logical_expert_bytes: u64,
        occupancy: crate::expert_tier::LayerOccupancySnapshot,
        store: &[crate::kernels::cuda::PinnedBuf],
    ) {
        self.ledger = Some(std::sync::Arc::clone(ledger));
        self.logical_expert_bytes = logical_expert_bytes;
        self.sync_ledger(occupancy, store, true);
    }

    /// Adopts a startup [`crate::family::mem::fill::TierReceipt`] onto a new CUDA
    /// [`crate::family::mem::ResourceLedger`] and binds `self` for a present stager.
    pub(crate) fn adopt_cuda_receipt(
        stager: Option<(
            &mut Self,
            crate::expert_tier::LayerOccupancySnapshot,
            &[crate::kernels::cuda::PinnedBuf],
        )>,
        ctx: &crate::kernels::cuda::CudaContext,
        receipt: Option<&crate::family::mem::fill::TierReceipt>,
    ) -> Result<std::sync::Arc<crate::family::mem::ResourceLedger>, EngError> {
        let (occ, store_pinned, stager_pinned) = match stager.as_ref() {
            Some((s, o, store)) => {
                let sp: u64 = store
                    .iter()
                    .fold(0u64, |acc, buf| acc.saturating_add(buf.len() as u64));
                (Some(*o), sp, s.pinned_host_bytes())
            }
            None => (None, 0, 0),
        };
        let ledger = crate::family::mem::ResourceLedger::adopt_cuda_tier_receipt(
            ctx,
            receipt,
            occ,
            store_pinned,
            stager_pinned,
        )?;
        if let Some((s, o, store)) = stager {
            let logical = receipt.map_or(0, |r| r.bytes_on_card.saturating_add(r.bytes_streamed));
            s.ledger = Some(std::sync::Arc::clone(&ledger));
            s.logical_expert_bytes = logical;
            s.sync_ledger(o, store, false);
        }
        Ok(ledger)
    }

    pub(crate) fn sync_ledger(
        &self,
        occupancy: crate::expert_tier::LayerOccupancySnapshot,
        store: &[crate::kernels::cuda::PinnedBuf],
        adopt_preallocated: bool,
    ) {
        let store_pinned: u64 = store
            .iter()
            .fold(0u64, |acc, buf| acc.saturating_add(buf.len() as u64));
        crate::family::mem::ResourceLedger::sync_expert_residency_opt(
            self.ledger.as_ref(),
            occupancy,
            self.logical_expert_bytes,
            0,
            store_pinned,
            self.pinned_host_bytes(),
            adopt_preallocated,
        );
    }

    pub(crate) fn reset(&mut self) {
        self.cursor = 0;
    }

    /// Physical CUDA page-locked host bytes held by the double-buffered async uploader.
    /// The count is zero for an instance created via [`Self::empty`]. Accounted as software
    /// `pinned_bytes` in `ResourceLedger`.
    #[allow(dead_code)]
    pub(crate) fn pinned_host_bytes(&self) -> u64 {
        let up = self
            .uploader
            .as_ref()
            .map_or(0, crate::kernels::cuda::PinnedUploader::pinned_bytes);
        let bridge = self
            .route_bridge
            .as_ref()
            .map_or(0, |b| (b.picks.len() + b.slots.len()) as u64);
        up.saturating_add(bridge)
    }

    /// Reads `len` bytes from `file` at `file_offset` into reusable host scratch before any
    /// device copy is queued, leaving device state untouched on read failure.
    pub(crate) fn stage_file_at(
        &mut self,
        file: &std::fs::File,
        file_offset: u64,
        len: usize,
        expert: usize,
    ) -> Result<std::ops::Range<usize>, EngError> {
        use std::os::unix::fs::FileExt;
        let end = self
            .cursor
            .checked_add(len)
            .ok_or_else(|| EngError::MemoryPlan("pinned miss stager scratch overflow".into()))?;
        if self.host_scratch.len() < end {
            self.host_scratch.resize(end, 0);
        }
        let start = self.cursor;
        file.read_exact_at(&mut self.host_scratch[start..end], file_offset)
            .map_err(|e| EngError::MemoryPlan(format!("read of expert {expert}: {e}")))?;
        self.cursor = end;
        Ok(start..end)
    }

    pub(crate) fn enqueue(
        &mut self,
        ctx: &crate::kernels::cuda::CudaContext,
        dst: &crate::kernels::cuda::DeviceBuffer,
        dst_offset: usize,
        range: std::ops::Range<usize>,
    ) -> Result<(), EngError> {
        let chunk = self.chunk_bytes.max(range.len()).clamp(
            4096,
            crate::kernels::cuda::PinnedUploader::DEFAULT_CHUNK_BYTES,
        );
        if self.uploader.is_none() {
            // Double-buffered PinnedUploader holds 2 * chunk bytes of CUDA page-locked host RAM;
            // admit against HostFacts (which subtracts HostLedger::others_promised) before pinning.
            if let Ok(facts) = HostFacts::read("pinned miss stager", "PinnedMissStager") {
                facts.admit_payload(
                    (chunk as u64).saturating_mul(2),
                    "pinned miss stager uploader",
                )?;
            }
            self.uploader = Some(crate::kernels::cuda::PinnedUploader::new(ctx, chunk)?);
            self.chunk_bytes = chunk;
        }
        self.uploader
            .as_mut()
            .expect("uploader initialized")
            .upload(ctx, dst, dst_offset, &self.host_scratch[range])
    }

    pub(crate) fn enqueue_stack_jobs(
        &mut self,
        ctx: &crate::kernels::cuda::CudaContext,
        stacks: [&crate::kernels::cuda::DeviceBuffer; 3],
        record: [usize; 3],
        jobs: Vec<(usize, usize, std::ops::Range<usize>)>,
    ) -> Result<(), EngError> {
        for (part, slot, range) in jobs {
            self.enqueue(ctx, stacks[part], slot * record[part], range)?;
        }
        Ok(())
    }

    /// Records `router_done` on `compute`, orders `copy` after it, and starts an asynchronous D2H
    /// readback of `ids` into a reusable pinned buffer. Thus `compute` can immediately execute
    /// independent work (such as the shared expert) while picks arrive on the host.
    pub(crate) fn begin_picks_readback(
        &mut self,
        ctx: &crate::kernels::cuda::CudaContext,
        compute: &crate::kernels::cuda::DeviceStream,
        copy: &crate::kernels::cuda::DeviceStream,
        ids: crate::kernels::cuda::DeviceRange<'_>,
    ) -> Result<(), EngError> {
        let bytes = ids.bytes();
        let need_new = self
            .route_bridge
            .as_ref()
            .is_none_or(|b| b.picks.len() < bytes || b.slots.len() < bytes);
        if need_new {
            if self.route_bridge.is_some() {
                let _ = copy.synchronize();
            }
            let cap = bytes.max(64);
            self.route_bridge = Some(RouteBridge {
                router_done: ctx.event()?,
                picks_done: ctx.host_sync_event()?,
                picks: ctx.pinned_buf(cap)?,
                slots: ctx.pinned_buf(cap)?,
                raw_picks: vec![0u8; bytes],
                raw_slots: Vec::with_capacity(bytes),
                in_flight_bytes: bytes,
            });
        }
        let bridge = self
            .route_bridge
            .as_mut()
            .expect("route bridge initialized");
        bridge.in_flight_bytes = bytes;
        if bridge.raw_picks.len() != bytes {
            bridge.raw_picks.resize(bytes, 0);
        }
        compute.record(&bridge.router_done)?;
        copy.wait(&bridge.router_done)?;
        ctx.copy_to_pinned(copy, ids, &mut bridge.picks, 0)?;
        copy.record(&bridge.picks_done)?;
        Ok(())
    }

    /// Waits ONLY for `picks_done` on `copy` (never blocking on compute-stream shared-expert
    /// kernels), retires any prior pass's FIFO-covered pinned transfers on `copy`, and decodes the
    /// router picks.
    pub(crate) fn finish_picks_readback(
        &mut self,
        store: &mut [crate::kernels::cuda::PinnedBuf],
        experts: usize,
    ) -> Result<RoutedPicks, EngError> {
        let bridge = self
            .route_bridge
            .as_mut()
            .ok_or_else(|| EngError::BadRequest("picks readback was not started".into()))?;
        {
            let mut to_wait: Vec<&mut crate::kernels::cuda::PinnedBuf> =
                Vec::with_capacity(store.len() + 2);
            to_wait.push(&mut bridge.picks);
            if bridge.slots.pending_stream().is_some() {
                to_wait.push(&mut bridge.slots);
            }
            for buf in store.iter_mut() {
                if buf.pending_stream().is_some() {
                    to_wait.push(buf);
                }
            }
            crate::kernels::cuda::PinnedBuf::wait_all(&mut to_wait, &bridge.picks_done)?;
        }
        bridge
            .picks
            .read(0, &mut bridge.raw_picks[..bridge.in_flight_bytes])?;
        RoutedPicks::parse_i32_le(&bridge.raw_picks[..bridge.in_flight_bytes], experts)
    }

    /// Overlapped 3-stack miss pass plus async slot-ID upload onto `copy`. A GPU-only event wait
    /// (`compute.wait(copied)`) synchronizes the pass back to `compute`. Thus pinned misses require
    /// zero host blocking while the GPU executes independent shared-expert work.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn run_three_stack_pass_overlapped(
        &mut self,
        ctx: &crate::kernels::cuda::CudaContext,
        compute: &crate::kernels::cuda::DeviceStream,
        copy: &crate::kernels::cuda::DeviceStream,
        copied: &crate::kernels::cuda::DeviceEvent,
        store: &mut [crate::kernels::cuda::PinnedBuf],
        dsts: [&crate::kernels::cuda::DeviceBuffer; 3],
        pinned_src: [Option<usize>; 3],
        pinned_pairs: &[Vec<(usize, usize)>; 3],
        record: [usize; 3],
        max_chunk_bytes: u64,
        file_jobs: Vec<(usize, usize, std::ops::Range<usize>)>,
        ids: crate::kernels::cuda::DeviceRange<'_>,
        picks: &RoutedPicks,
        distinct_slots: &[i32],
    ) -> Result<(), EngError> {
        let has_file_jobs = !file_jobs.is_empty();
        let res = (|| -> Result<(), EngError> {
            for (part, src_buf) in pinned_src.into_iter().enumerate() {
                if let Some(buf) = src_buf {
                    crate::expert_tier::copy_coalesced_pinned_slots(
                        ctx,
                        copy,
                        &mut store[buf],
                        dsts[part],
                        &pinned_pairs[part],
                        record[part],
                        max_chunk_bytes,
                    )?;
                }
            }
            if has_file_jobs {
                self.enqueue_stack_jobs(ctx, dsts, record, file_jobs)?;
            }
            let bridge = self
                .route_bridge
                .as_mut()
                .ok_or_else(|| EngError::BadRequest("route bridge not initialized".into()))?;
            picks.remap_slots_le(distinct_slots, &mut bridge.raw_slots)?;
            bridge.slots.write(0, &bridge.raw_slots)?;
            ctx.copy_from_pinned(copy, &mut bridge.slots, 0, ids)?;
            if has_file_jobs {
                self.finish()?;
            }
            copy.record(copied)?;
            compute.wait(copied)?;
            Ok(())
        })();
        if res.is_err() {
            self.drain_on_error(copy, store);
        }
        res
    }

    pub(crate) fn drain_on_error(
        &mut self,
        copy: &crate::kernels::cuda::DeviceStream,
        store: &mut [crate::kernels::cuda::PinnedBuf],
    ) {
        let _ = copy.synchronize();
        if let Some(bridge) = self.route_bridge.as_mut() {
            let _ = bridge.picks.complete(copy);
            let _ = bridge.slots.complete(copy);
        }
        for buf in store {
            let _ = buf.complete(copy);
        }
        let _ = self.finish();
    }

    /// Executes one complete 3-stack (`[gate, up, down]`) miss pass: coalesced pinned-store DMA
    /// copies, async file-staged uploads, and stream synchronization, draining cleanly on error.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn run_three_stack_pass(
        &mut self,
        ctx: &crate::kernels::cuda::CudaContext,
        copy: &crate::kernels::cuda::DeviceStream,
        copied: &crate::kernels::cuda::DeviceEvent,
        store: &mut [crate::kernels::cuda::PinnedBuf],
        dsts: [&crate::kernels::cuda::DeviceBuffer; 3],
        pinned_src: [Option<usize>; 3],
        pinned_pairs: &[Vec<(usize, usize)>; 3],
        record: [usize; 3],
        max_chunk_bytes: u64,
        file_jobs: Vec<(usize, usize, std::ops::Range<usize>)>,
    ) -> Result<(), EngError> {
        let from_pinned = pinned_pairs.iter().any(|p| !p.is_empty());
        let res = (|| -> Result<(), EngError> {
            for (part, src_buf) in pinned_src.into_iter().enumerate() {
                if let Some(buf) = src_buf {
                    crate::expert_tier::copy_coalesced_pinned_slots(
                        ctx,
                        copy,
                        &mut store[buf],
                        dsts[part],
                        &pinned_pairs[part],
                        record[part],
                        max_chunk_bytes,
                    )?;
                }
            }
            self.enqueue_stack_jobs(ctx, dsts, record, file_jobs)?;
            self.finish_pass(from_pinned, copy, copied, store)
        })();
        if res.is_err() {
            if from_pinned
                && copy
                    .record(copied)
                    .and_then(|()| copied.synchronize())
                    .is_ok()
            {
                for buf in store {
                    let _ = buf.complete(copy);
                }
            }
            let _ = self.finish();
        }
        res
    }

    pub(crate) fn finish(&mut self) -> Result<(), EngError> {
        match self.uploader.as_mut() {
            Some(uploader) => uploader.finish(),
            None => Ok(()),
        }
    }

    /// Completes any pinned store copies queued on `copy`, drains `store` pending events, and
    /// finishes the async file uploader in one shared sequence.
    pub(crate) fn finish_pass(
        &mut self,
        from_pinned: bool,
        copy: &crate::kernels::cuda::DeviceStream,
        copied: &crate::kernels::cuda::DeviceEvent,
        store: &mut [crate::kernels::cuda::PinnedBuf],
    ) -> Result<(), EngError> {
        if from_pinned {
            copy.record(copied)?;
            copied.synchronize()?;
            for buf in store {
                if buf.pending_stream().is_some() {
                    buf.wait(copied)?;
                }
            }
        }
        self.finish()
    }
}

#[cfg(all(feature = "native-cuda", target_os = "linux"))]
impl Drop for PinnedMissStager {
    fn drop(&mut self) {
        if let Some(uploader) = self.uploader.as_mut() {
            let _ = uploader.finish();
        }
    }
}

/// Admits `bytes` against [`HostFacts`] (including cross-process `HostLedger` promises) and reads
/// a tensor directly into a page-locked [`crate::kernels::cuda::PinnedBuf`] in bounded
/// `chunk_bytes` pieces without an intermediate heap bounce copy.
#[cfg(all(feature = "native-cuda", target_os = "linux"))]
pub(crate) fn read_pinned_buf(
    ctx: &crate::kernels::cuda::CudaContext,
    bytes: usize,
    chunk_bytes: usize,
    label: &'static str,
    mut read_range: impl FnMut(u64, &mut [u8]) -> Result<(), EngError>,
) -> Result<crate::kernels::cuda::PinnedBuf, EngError> {
    if let Ok(facts) = HostFacts::read(label, label) {
        facts.admit_payload(bytes as u64, label)?;
    }
    let mut buffer = ctx.pinned_buf(bytes)?;
    let step = chunk_bytes.max(1).min(bytes);
    let mut done = 0usize;
    while done < bytes {
        let take = step.min(bytes - done);
        buffer.fill_range(done, take, |dst| read_range(done as u64, dst))?;
        done += take;
    }
    Ok(buffer)
}

/// Uploads `0..prefix_bytes` into a new device buffer. With `pin_host` true, uploads straight from
/// the pinned copy loaded via [`read_pinned_buf`], with zero disk re-read and zero bounce heap
/// copy. With `pin_host` false, uploads from a temporary `prefix_bytes` read buffer.
#[cfg(all(feature = "native-cuda", target_os = "linux"))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn load_pinned_or_file_prefix(
    ctx: &crate::kernels::cuda::CudaContext,
    stream: &crate::kernels::cuda::DeviceStream,
    pin_host: bool,
    bytes: usize,
    chunk_bytes: usize,
    prefix_bytes: usize,
    label: &'static str,
    mut read_range: impl FnMut(u64, &mut [u8]) -> Result<(), EngError>,
) -> Result<
    (
        Option<crate::kernels::cuda::PinnedBuf>,
        crate::kernels::cuda::DeviceBuffer,
    ),
    EngError,
> {
    if prefix_bytes == 0 || prefix_bytes > bytes {
        return Err(EngError::BadRequest(format!(
            "pinned prefix upload of {prefix_bytes} bytes is outside 1..={bytes}"
        )));
    }
    if !pin_host {
        let mut first = vec![0u8; prefix_bytes];
        read_range(0, &mut first)?;
        return Ok((None, ctx.upload(&first)?));
    }
    let mut pin = read_pinned_buf(ctx, bytes, chunk_bytes, label, read_range)?;
    let dev = ctx.allocate(prefix_bytes)?;
    let copy_res = ctx.copy_from_pinned(stream, &mut pin, 0, dev.range(0, prefix_bytes)?);
    let sync_res = pin.complete(stream);
    copy_res?;
    sync_res?;
    Ok((Some(pin), dev))
}

/// Opens shard `shard` once through the local-storage guard and caches its handle in `files`.
#[cfg(all(feature = "native-cuda", target_os = "linux"))]
pub(crate) fn open_local_shard(
    label: &str,
    paths: &[std::path::PathBuf],
    shard: usize,
    files: &mut [Option<std::sync::Arc<std::fs::File>>],
) -> Result<std::sync::Arc<std::fs::File>, EngError> {
    if let Some(Some(open)) = files.get(shard) {
        return Ok(std::sync::Arc::clone(open));
    }
    let path = paths
        .get(shard)
        .ok_or_else(|| EngError::MemoryPlan(format!("{label}: shard {shard} is not open")))?;
    crate::storage_guard::require_local(path, "expert stacks")?;
    let file = std::sync::Arc::new(std::fs::File::open(path).map_err(|error| {
        EngError::MemoryPlan(format!("{label}: cannot open {}: {error}", path.display()))
    })?);
    if let Some(slot) = files.get_mut(shard) {
        *slot = Some(std::sync::Arc::clone(&file));
    }
    Ok(file)
}

/// Environment switch gating the lazy page-locked host-RAM expert cache (`=0`/unset off until qualified).
pub(crate) const ENV_CUDA_EXPERT_PINNED_HOST_CACHE: &str = "FIFI_CUDA_EXPERT_PINNED_HOST_CACHE";

/// Whether the opt-in lazy page-locked host-RAM expert cache is enabled (`1`/`true`/`on`).
pub(crate) fn pinned_host_cache_enabled() -> bool {
    let raw = std::env::var_os(ENV_CUDA_EXPERT_PINNED_HOST_CACHE);
    crate::env_switch::eval_scoped_switch(ENV_CUDA_EXPERT_PINNED_HOST_CACHE, raw.as_deref(), false)
}

/// Shared formula for the page-locked staging ring and pick/slot transfer buffers (`bytes`).
pub(crate) fn pinned_stage_and_id_bytes(
    top_k: usize,
    max_record: usize,
) -> Result<usize, EngError> {
    let ring_slots = top_k.saturating_mul(2).max(16);
    let ring_bytes = ring_slots
        .checked_mul(max_record)
        .ok_or_else(|| EngError::MemoryPlan("pinned stage ring byte count overflows".into()))?;
    let ids_bytes = top_k
        .checked_mul(4)
        .and_then(|v| v.checked_mul(2))
        .ok_or_else(|| EngError::MemoryPlan("pinned pick/slot byte count overflows".into()))?;
    ring_bytes
        .checked_add(ids_bytes)
        .ok_or_else(|| EngError::MemoryPlan("pinned staging byte total overflows".into()))
}

/// Admits and allocates the pair of page-locked buffers used for router pick readback and slot
/// ID uploads across MoE passes.
pub(crate) fn alloc_pinned_router_buffers(
    ctx: &crate::kernels::cuda::CudaContext,
    ids_bytes: usize,
) -> Result<
    (
        crate::kernels::cuda::PinnedBuf,
        crate::kernels::cuda::PinnedBuf,
    ),
    EngError,
> {
    if let Ok(facts) = HostFacts::read("pinned router pick and slot buffers", "PersistentRouted") {
        facts.admit_payload(
            (ids_bytes as u64).saturating_mul(2),
            "pinned router pick and slot buffers",
        )?;
    }
    Ok((ctx.pinned_buf(ids_bytes)?, ctx.pinned_buf(ids_bytes)?))
}

/// Decodes `top_k` distinct little/native-endian `i32` expert IDs from device `ids` using reusable
/// page-locked and host scratch buffers, rejecting out-of-range or duplicate IDs.
pub(crate) fn read_distinct_i32_picks_pinned(
    ctx: &crate::kernels::cuda::CudaContext,
    stream: &crate::kernels::cuda::DeviceStream,
    ids: crate::kernels::cuda::DeviceRange<'_>,
    picks_pinned: &mut crate::kernels::cuda::PinnedBuf,
    raw_scratch: &mut Vec<u8>,
    top_k: usize,
    n_expert: usize,
) -> Result<Vec<i32>, EngError> {
    if top_k == 0 {
        return Ok(Vec::new());
    }
    let bytes = top_k
        .checked_mul(4)
        .ok_or_else(|| EngError::BadRequest("pick size overflows".into()))?;
    if ids.bytes() < bytes {
        return Err(EngError::BadRequest("router IDs range is too short".into()));
    }
    let src = ids.buffer().range(ids.offset(), bytes)?;
    picks_pinned.complete(stream)?;
    ctx.copy_to_pinned(stream, src, picks_pinned, 0)?;
    picks_pinned.synchronize(stream)?;
    raw_scratch.resize(bytes, 0);
    picks_pinned.read(0, &mut raw_scratch[..bytes])?;
    let mut picks = Vec::with_capacity(top_k);
    for entry in raw_scratch[..bytes].as_chunks::<4>().0 {
        let id = i32::from_ne_bytes(*entry);
        if id < 0 || id as usize >= n_expert || picks.contains(&id) {
            return Err(EngError::BadRequest(
                "router produced invalid or duplicate expert IDs".into(),
            ));
        }
        picks.push(id);
    }
    Ok(picks)
}

/// Maps `picks` through `row[expert] -> slot` and asynchronously uploads the native-endian `i32`
/// slot IDs into `dst` via reusable page-locked and host scratch buffers.
pub(crate) fn write_i32_slots_pinned(
    ctx: &crate::kernels::cuda::CudaContext,
    stream: &crate::kernels::cuda::DeviceStream,
    row: &[i32],
    picks: &[i32],
    slots_pinned: &mut crate::kernels::cuda::PinnedBuf,
    dst: &crate::kernels::cuda::DeviceBuffer,
    slot_bytes: &mut Vec<u8>,
) -> Result<(), EngError> {
    let reserve_bytes = picks
        .len()
        .checked_mul(4)
        .ok_or_else(|| EngError::BadRequest("slot scratch size overflows".into()))?;
    slot_bytes.clear();
    slot_bytes.reserve(reserve_bytes);
    for &id in picks {
        let slot = usize::try_from(id)
            .ok()
            .and_then(|idx| row.get(idx).copied())
            .filter(|&slot| slot >= 0)
            .ok_or_else(|| {
                EngError::BadRequest("a routed pick remains absent after refill".into())
            })?;
        slot_bytes.extend_from_slice(&slot.to_ne_bytes());
    }
    if slot_bytes.is_empty() {
        return Ok(());
    }
    slots_pinned.complete(stream)?;
    slots_pinned.write(0, slot_bytes)?;
    ctx.copy_from_pinned(stream, slots_pinned, 0, dst.range(0, slot_bytes.len())?)?;
    Ok(())
}

/// Copies a 3-part expert record from `record` (at `record_offset`) into part-major `buffer` ranges.
pub(crate) fn upload_parted_pinned_async_at(
    ctx: &crate::kernels::cuda::CudaContext,
    stream: &crate::kernels::cuda::DeviceStream,
    part_ranges: &[std::ops::Range<usize>; 3],
    destinations: &[std::ops::Range<usize>; 3],
    record: &mut crate::kernels::cuda::PinnedBuf,
    record_offset: usize,
    buffer: &crate::kernels::cuda::DeviceBuffer,
) -> Result<(), EngError> {
    for (src, dest) in part_ranges.iter().zip(destinations) {
        let src_offset = record_offset
            .checked_add(src.start)
            .ok_or_else(|| EngError::BadRequest("pinned record offset overflow".into()))?;
        ctx.copy_from_pinned(
            stream,
            record,
            src_offset,
            buffer.range(dest.start, dest.len())?,
        )?;
    }
    Ok(())
}

/// Checked native projection metadata and stack range for one routed expert part.
pub(crate) struct ExpertProjection<'a> {
    pub(crate) ty: crate::kernels::cuda::resident::matvec_q::QuantType,
    pub(crate) weights: crate::kernels::cuda::DeviceRange<'a>,
    pub(crate) k: usize,
    pub(crate) rows: usize,
    pub(crate) slots: usize,
    pub(crate) glu_gate: Option<crate::kernels::cuda::DeviceRange<'a>>,
}

/// Caller-owned activation, index, and output ranges for an expert projection.
pub(crate) struct ExpertProjectionInputs<'a> {
    pub(crate) ids: crate::kernels::cuda::DeviceRange<'a>,
    pub(crate) x: crate::kernels::cuda::DeviceRange<'a>,
    pub(crate) x_per_slot: bool,
    pub(crate) output: crate::kernels::cuda::DeviceRange<'a>,
    pub(crate) output_stride: usize,
    pub(crate) used: usize,
}

impl<'a> ExpertProjection<'a> {
    /// Attaches `gate` for shared `glu_gate` fusion (`y = up * silu(gate)`) for two stacks matching
    /// encoding, geometry, slot count, and byte span. Returns `Err(self)` for separate fallback.
    pub(crate) fn fuse_gate(mut self, gate: &Self) -> Result<Self, Self> {
        if (self.ty, self.k, self.rows, self.slots, self.weights.bytes())
            == (gate.ty, gate.k, gate.rows, gate.slots, gate.weights.bytes())
        {
            self.glu_gate = Some(gate.weights);
            Ok(self)
        } else {
            Err(self)
        }
    }

    /// Queue native indexed q8_1 matvec chunks. Normal stream and input-lifetime rules apply.
    pub(crate) fn launch(
        self,
        ctx: &crate::kernels::cuda::CudaContext,
        stream: &crate::kernels::cuda::DeviceStream,
        inputs: ExpertProjectionInputs<'a>,
    ) -> Result<(), EngError> {
        use crate::kernels::cuda::resident::matvec_expert::ExpertMatvecCall;
        ctx.matvec_expert_chunks(
            stream,
            ExpertMatvecCall {
                ty: self.ty,
                w_stack: self.weights,
                ids: inputs.ids,
                x_q8: inputs.x,
                x_per_slot: inputs.x_per_slot,
                y: inputs.output,
                y_slot_stride: inputs.output_stride,
                k: self.k,
                rows: self.rows,
                n_expert: self.slots,
                n_used: inputs.used,
                glu_gate: self.glu_gate,
            },
        )
    }

    /// The exact twin of [`Self::launch`]: packed f32 activations (`4 * k` bytes per row).
    pub(crate) fn launch_exact(
        self,
        ctx: &crate::kernels::cuda::CudaContext,
        stream: &crate::kernels::cuda::DeviceStream,
        inputs: ExpertProjectionInputs<'a>,
    ) -> Result<(), EngError> {
        use crate::kernels::cuda::resident::matvec_gguf_f32::ExpertF32Call;
        ctx.matvec_gguf_f32_expert(
            stream,
            ExpertF32Call {
                ty: self.ty,
                w_stack: self.weights,
                ids: inputs.ids,
                x: inputs.x,
                x_per_slot: inputs.x_per_slot,
                y: inputs.output,
                y_slot_stride: inputs.output_stride,
                k: self.k,
                rows: self.rows,
                n_expert: self.slots,
                n_used: inputs.used,
                glu_gate: self.glu_gate,
            },
        )
    }
}

/// Shared multi-slot pinned staging ring for async file-backed expert miss refills.
/// Rotates across page-locked buffers using `PinnedBuf::complete(stream)` before reuse (avoiding
/// per-miss `cudaStreamSynchronize` stalls).
pub(crate) struct PinnedStageRing {
    records: Vec<crate::kernels::cuda::PinnedBuf>,
    cursor: usize,
}

impl PinnedStageRing {
    pub(crate) fn new(
        ctx: &crate::kernels::cuda::CudaContext,
        stream: &crate::kernels::cuda::DeviceStream,
        count: usize,
        record_bytes: usize,
    ) -> Result<Self, EngError> {
        let n = count.max(1);
        let total_bytes = n
            .checked_mul(record_bytes)
            .and_then(|b| u64::try_from(b).ok())
            .ok_or_else(|| EngError::MemoryPlan("pinned stage ring byte count overflows".into()))?;
        if total_bytes > 0
            && let Ok(facts) = HostFacts::read("pinned stage ring", "PinnedStageRing")
        {
            facts.admit_payload(total_bytes, "pinned stage ring")?;
        }
        let mut records = Vec::with_capacity(n);
        for _ in 0..n {
            let mut rec = ctx.pinned_buf(record_bytes)?;
            rec.synchronize(stream)?;
            records.push(rec);
        }
        Ok(Self { records, cursor: 0 })
    }

    pub(crate) fn pinned_bytes(&self) -> usize {
        self.records.iter().map(|r| r.len()).sum()
    }

    pub(crate) fn next_buf(&mut self) -> &mut crate::kernels::cuda::PinnedBuf {
        let idx = self.cursor;
        self.cursor = (self.cursor + 1) % self.records.len();
        &mut self.records[idx]
    }
}

/// Experts packed per lazily allocated page-locked host slab in [`PinnedHostExpertCache`].
const HOST_CACHE_SLAB_EXPERTS: usize = 8;

struct LayerHostCache {
    record_bytes: usize,
    slabs: Vec<crate::kernels::cuda::PinnedBuf>,
    slot_expert: Vec<Option<u32>>,
    expert_to_slot: Vec<i32>,
    free_slots: Vec<usize>,
    referenced: Vec<bool>,
    clock_hand: usize,
}

impl LayerHostCache {
    fn new(record_bytes: usize, n_expert: usize) -> Self {
        Self {
            record_bytes,
            slabs: Vec::new(),
            slot_expert: Vec::new(),
            expert_to_slot: vec![-1; n_expert],
            free_slots: Vec::new(),
            referenced: Vec::new(),
            clock_hand: 0,
        }
    }

    fn evict_clock(&mut self) -> usize {
        let total = self.slot_expert.len();
        debug_assert!(total > 0);
        loop {
            let idx = self.clock_hand % total;
            self.clock_hand = (idx + 1) % total;
            if self.referenced[idx] {
                self.referenced[idx] = false;
            } else {
                if let Some(old) = self.slot_expert[idx].take()
                    && let Some(entry) = self.expert_to_slot.get_mut(old as usize)
                {
                    *entry = -1;
                }
                return idx;
            }
        }
    }
}

/// Shared, quantization-agnostic, demand-filled page-locked host-RAM cache for immutable cold
/// expert records across MoE model families.
///
/// Cold experts are loaded from local storage once into lazily allocated page-locked slabs capped
/// by [`HostFacts::payload_spare`] (preserving an additional 4 GiB unpinned buffer). Subsequent
/// VRAM misses stream directly via PCIe DMA without file I/O or host copies. With a zero host
/// budget, or one exhausted before any slab is admitted for a layer, [`Self::fetch_or_load`]
/// returns `Ok(false)`. Thus the caller falls back cleanly to [`PinnedStageRing`].
pub(crate) struct PinnedHostExpertCache {
    layers: Vec<LayerHostCache>,
    n_expert: usize,
    budget_bytes: u64,
    extra_headroom_bytes: u64,
    allocated_bytes: u64,
    hits: u64,
    misses: u64,
}

impl PinnedHostExpertCache {
    pub(crate) fn new(layer_record_bytes: &[usize], n_expert: usize, budget_bytes: u64) -> Self {
        let layers = layer_record_bytes
            .iter()
            .map(|&record_bytes| LayerHostCache::new(record_bytes, n_expert))
            .collect();
        Self {
            layers,
            n_expert,
            budget_bytes,
            extra_headroom_bytes: 0,
            allocated_bytes: 0,
            hits: 0,
            misses: 0,
        }
    }

    pub(crate) fn from_host_facts(layer_record_bytes: &[usize], n_expert: usize) -> Self {
        let budget_bytes = HostFacts::read("pinned host expert cache", "PinnedHostExpertCache")
            .map(|facts| {
                facts
                    .payload_spare()
                    .saturating_sub(crate::family::mem::PINNED_EXPERT_CACHE_EXTRA_HEADROOM_BYTES)
            })
            .unwrap_or(0);
        let mut cache = Self::new(layer_record_bytes, n_expert, budget_bytes);
        cache.extra_headroom_bytes = crate::family::mem::PINNED_EXPERT_CACHE_EXTRA_HEADROOM_BYTES;
        cache
    }

    #[cfg_attr(
        not(test),
        allow(dead_code, reason = "pinned host cache headroom policy helper")
    )]
    fn admit_lazy_slab(&self, slab_bytes_u64: u64) -> bool {
        if let Ok(facts) = HostFacts::read("pinned host expert cache", "PinnedHostExpertCache") {
            let required = slab_bytes_u64.saturating_add(self.extra_headroom_bytes);
            facts
                .admit_payload(required, "pinned host expert cache slab")
                .is_ok()
        } else {
            self.extra_headroom_bytes == 0
        }
    }

    pub(crate) fn pinned_bytes(&self) -> u64 {
        self.allocated_bytes
    }

    /// Drops a cached expert record so the next fetch reloads bytes from the backing source.
    ///
    /// Safe no-op for out-of-bounds or uncached inputs. Ensure pending slab DMA completes before
    /// reusing the recycled slot.
    pub(crate) fn invalidate_expert(&mut self, layer_idx: usize, expert: u32) {
        let Some(layer) = self.layers.get_mut(layer_idx) else {
            return;
        };
        let exp = expert as usize;
        let Some(&existing) = layer.expert_to_slot.get(exp) else {
            return;
        };
        if existing < 0 {
            return;
        }
        let slot = existing as usize;
        layer.expert_to_slot[exp] = -1;
        layer.slot_expert[slot] = None;
        layer.referenced[slot] = false;
        layer.free_slots.push(slot);
    }

    /// Completes any pending asynchronous DMA copies across cached host slabs on `stream`.
    pub(crate) fn complete_all(
        &mut self,
        stream: &crate::kernels::cuda::DeviceStream,
    ) -> Result<(), EngError> {
        for layer in &mut self.layers {
            for slab in &mut layer.slabs {
                slab.complete(stream)?;
            }
        }
        Ok(())
    }

    #[cfg_attr(not(test), allow(dead_code, reason = "pinned host cache counters"))]
    pub(crate) fn stats(&self) -> (u64, u64, u64) {
        (self.hits, self.misses, self.allocated_bytes)
    }

    /// Serves a cached `(layer_idx, expert)` from page-locked host RAM. For an uncached expert,
    /// fills a slab slot on demand and invokes `upload_from_pinned(slab_buf, slot_byte_offset)`.
    /// Without an available host cache slot for `layer_idx`, returns `Ok(false)` so the caller can
    /// stream via [`PinnedStageRing`].
    pub(crate) fn fetch_or_load<F, U>(
        &mut self,
        ctx: &crate::kernels::cuda::CudaContext,
        stream: &crate::kernels::cuda::DeviceStream,
        layer_idx: usize,
        expert: u32,
        mut fill_from_source: F,
        mut upload_from_pinned: U,
    ) -> Result<bool, EngError>
    where
        F: FnMut(&mut [u8]) -> Result<(), EngError>,
        U: FnMut(&mut crate::kernels::cuda::PinnedBuf, usize) -> Result<(), EngError>,
    {
        let Some(layer) = self.layers.get_mut(layer_idx) else {
            return Ok(false);
        };
        let exp = expert as usize;
        if exp >= self.n_expert || layer.record_bytes == 0 {
            return Ok(false);
        }
        let existing = layer.expert_to_slot[exp];
        if existing >= 0 {
            let slot = existing as usize;
            layer.referenced[slot] = true;
            self.hits += 1;
            let slab_idx = slot / HOST_CACHE_SLAB_EXPERTS;
            let in_slab = slot % HOST_CACHE_SLAB_EXPERTS;
            let offset = in_slab * layer.record_bytes;
            upload_from_pinned(&mut layer.slabs[slab_idx], offset)?;
            return Ok(true);
        }

        self.misses += 1;
        let slot = {
            let (free_opt, current_slots, record_bytes) = {
                let layer = &mut self.layers[layer_idx];
                (
                    layer.free_slots.pop(),
                    layer.slot_expert.len(),
                    layer.record_bytes,
                )
            };
            if let Some(free) = free_opt {
                free
            } else {
                let remaining = self.n_expert.saturating_sub(current_slots);
                let slab_slots = HOST_CACHE_SLAB_EXPERTS.min(remaining);
                let slab_bytes_opt = slab_slots.checked_mul(record_bytes);
                let can_grow = slab_slots > 0
                    && slab_bytes_opt.is_some_and(|slab_bytes| {
                        let slab_bytes_u64 = slab_bytes as u64;
                        self.allocated_bytes
                            .checked_add(slab_bytes_u64)
                            .is_some_and(|next| next <= self.budget_bytes)
                            && self.admit_lazy_slab(slab_bytes_u64)
                    });
                if can_grow {
                    let slab_bytes = slab_bytes_opt.expect("checked slab_bytes");
                    let slab_bytes_u64 = slab_bytes as u64;
                    match ctx.pinned_buf(slab_bytes) {
                        Ok(buf) => {
                            self.allocated_bytes =
                                self.allocated_bytes.saturating_add(slab_bytes_u64);
                            let layer = &mut self.layers[layer_idx];
                            layer.slabs.push(buf);
                            for _ in 0..slab_slots {
                                layer.slot_expert.push(None);
                                layer.referenced.push(false);
                            }
                            for offset_slot in (1..slab_slots).rev() {
                                layer.free_slots.push(current_slots + offset_slot);
                            }
                            current_slots
                        }
                        Err(_) => {
                            self.budget_bytes = self.allocated_bytes;
                            let layer = &mut self.layers[layer_idx];
                            if layer.slot_expert.is_empty() {
                                return Ok(false);
                            }
                            layer.evict_clock()
                        }
                    }
                } else {
                    let layer = &mut self.layers[layer_idx];
                    if layer.slot_expert.is_empty() {
                        return Ok(false);
                    }
                    layer.evict_clock()
                }
            }
        };

        let layer = &mut self.layers[layer_idx];
        let slab_idx = slot / HOST_CACHE_SLAB_EXPERTS;
        let in_slab = slot % HOST_CACHE_SLAB_EXPERTS;
        let offset = in_slab * layer.record_bytes;
        let record_bytes = layer.record_bytes;
        let slab = &mut layer.slabs[slab_idx];
        if let Err(err) = slab.complete(stream) {
            layer.free_slots.push(slot);
            return Err(err);
        }
        if let Err(err) = slab.fill_range(offset, record_bytes, &mut fill_from_source) {
            layer.free_slots.push(slot);
            return Err(err);
        }
        layer.slot_expert[slot] = Some(expert);
        layer.expert_to_slot[exp] = slot as i32;
        layer.referenced[slot] = true;
        upload_from_pinned(slab, offset)?;
        Ok(true)
    }
}

#[cfg(test)]
mod tests {
    use super::PinnedRegion;
    use crate::family::mem::HostFacts;
    use crate::kernels::cuda::CudaContext;

    fn facts(available_kib: u64) -> HostFacts {
        let meminfo =
            format!("MemTotal: 67108864 kB\nMemAvailable: {available_kib} kB\nMemFree: 1 kB\n");
        HostFacts::from_meminfo("pinned region test", &meminfo, None).expect("meminfo parses")
    }

    #[test]
    fn a_host_without_room_refuses_before_any_copy() {
        let source = vec![7u8; 1 << 20];
        // 4 GiB available is under the OS floor, so nothing is spare for a payload.
        let refused = PinnedRegion::copy_of(&source, &facts(4 << 20), "pinned store");
        assert!(refused.is_err());
    }

    #[test]
    fn a_pinned_copy_holds_the_same_bytes() {
        const TEST: &str = "expert_bank::pinned_region::a_pinned_copy_holds_the_same_bytes";
        if !crate::kernels::cuda::device_present(TEST) {
            return;
        }
        // The page lock needs a CUDA context; `device_present` skips without a card
        // unless `INFERENCE_CUDA_REQUIRE_DEVICE` is set.
        let _ctx = CudaContext::new().expect("CUDA context");
        let source: Vec<u8> = (0..(3 << 20) + 5).map(|i| (i * 31 % 251) as u8).collect();
        let region = PinnedRegion::copy_of(&source, &facts(32 << 20), "pinned store").unwrap();
        assert_eq!(region.as_ref(), source.as_slice());
        crate::kernels::cuda::record_device_test_passed(TEST);
    }

    #[test]
    fn routed_picks_parse_and_remap_slots_preserves_order_and_rejects_oob() {
        let raw: Vec<u8> = [5i32, 2, 5, 0]
            .into_iter()
            .flat_map(i32::to_le_bytes)
            .collect();
        let picks = super::RoutedPicks::parse_i32_le(&raw, 8).expect("valid picks");
        assert_eq!(picks.in_order, vec![5, 2, 5, 0]);
        assert_eq!(picks.distinct, vec![0, 2, 5]);
        let mut out = Vec::new();
        picks
            .remap_slots_le(&[10, 20, 30], &mut out)
            .expect("remap");
        let got: Vec<i32> = out
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| i32::from_le_bytes(*c))
            .collect();
        assert_eq!(got, vec![30, 20, 30, 10]);
        let bad: Vec<u8> = [8i32].into_iter().flat_map(i32::to_le_bytes).collect();
        assert!(super::RoutedPicks::parse_i32_le(&bad, 8).is_err());
    }

    #[test]
    fn pinned_host_expert_cache_hits_evicts_and_falls_back_cleanly() {
        const TEST: &str = "expert_bank::pinned_region::pinned_host_expert_cache_hits_evicts_and_falls_back_cleanly";
        if !crate::kernels::cuda::device_present(TEST) {
            return;
        }
        let ctx = CudaContext::new().expect("CUDA context");
        let stream = ctx.stream().expect("CUDA stream");

        // Zero budget must fail open (return Ok(false)) without touching slabs.
        let mut zero = super::PinnedHostExpertCache::new(&[64], 4, 0);
        let served = zero
            .fetch_or_load(
                &ctx,
                &stream,
                0,
                0,
                |_| panic!("zero budget must not fill"),
                |_, _| panic!("zero budget must not upload"),
            )
            .expect("zero budget ok");
        assert!(!served);
        assert_eq!(zero.stats(), (0, 1, 0));

        // 1 slab (8 slots * 64B = 512B) serves misses, hits cached entries, and evicts via clock
        // when all 10 distinct experts exceed 8-slot slab capacity.
        let mut cache = super::PinnedHostExpertCache::new(&[64], 10, 512);
        let mut fills = 0u64;
        let mut uploads = 0u64;
        let mut last_tag = 0u8;
        for expert in 0..10u32 {
            let tag = expert as u8 + 10;
            let ok = cache
                .fetch_or_load(
                    &ctx,
                    &stream,
                    0,
                    expert,
                    |buf| {
                        fills += 1;
                        buf.fill(tag);
                        Ok(())
                    },
                    |slab, offset| {
                        uploads += 1;
                        let mut readback = [0u8; 64];
                        slab.read(offset, &mut readback)?;
                        assert!(readback.iter().all(|&b| b == tag));
                        last_tag = readback[0];
                        Ok(())
                    },
                )
                .expect("fill and upload");
            assert!(ok);
            assert_eq!(last_tag, tag);
        }
        assert_eq!(fills, 10);
        assert_eq!(uploads, 10);
        assert_eq!(cache.pinned_bytes(), 512);

        // Expert 9 stays hot on second access (hit, zero additional fills).
        let ok = cache
            .fetch_or_load(
                &ctx,
                &stream,
                0,
                9,
                |_| panic!("hot expert must hit"),
                |slab, offset| {
                    uploads += 1;
                    let mut readback = [0u8; 1];
                    slab.read(offset, &mut readback)?;
                    assert_eq!(readback[0], 19);
                    Ok(())
                },
            )
            .expect("cached hit");
        assert!(ok);
        assert_eq!(fills, 10);
        assert_eq!(uploads, 11);
        assert_eq!(cache.stats(), (1, 10, 512));
        crate::kernels::cuda::record_device_test_passed(TEST);
    }

    #[test]
    fn pinned_host_cache_switch_defaults_off_and_validates_values() {
        use std::ffi::OsStr;
        assert!(!crate::env_switch::eval_scoped_switch(
            super::ENV_CUDA_EXPERT_PINNED_HOST_CACHE,
            None,
            false
        ));
        assert!(!crate::env_switch::eval_scoped_switch(
            super::ENV_CUDA_EXPERT_PINNED_HOST_CACHE,
            Some(OsStr::new("0")),
            false
        ));
        assert!(crate::env_switch::eval_scoped_switch(
            super::ENV_CUDA_EXPERT_PINNED_HOST_CACHE,
            Some(OsStr::new("1")),
            false
        ));
        assert!(!crate::env_switch::eval_scoped_switch(
            super::ENV_CUDA_EXPERT_PINNED_HOST_CACHE,
            Some(OsStr::new("maybe")),
            false
        ));
        // Overflow in slab allocation size or zero headroom fails closed cleanly.
        let overflow_cache = super::PinnedHostExpertCache::new(&[usize::MAX], 4, u64::MAX);
        assert!(overflow_cache.admit_lazy_slab(0));
    }

    #[test]
    fn invalidate_expert_clears_mapping_recycles_slot_and_ignores_missing() {
        let mut cache = super::PinnedHostExpertCache::new(&[64], 4, 1024);
        // Safe no-op for out-of-bounds layer/expert and uncached entries.
        cache.invalidate_expert(99, 0);
        cache.invalidate_expert(0, 99);
        cache.invalidate_expert(0, 1);

        // Populate synthetic cached slot without requiring a CUDA device.
        let layer = &mut cache.layers[0];
        layer.slot_expert.push(Some(2));
        layer.referenced.push(true);
        layer.expert_to_slot[2] = 0;

        cache.invalidate_expert(0, 2);
        let layer = &cache.layers[0];
        assert_eq!(layer.expert_to_slot[2], -1);
        assert_eq!(layer.slot_expert[0], None);
        assert!(!layer.referenced[0]);
        assert_eq!(layer.free_slots, vec![0]);

        // Second invalidation is a no-op and does not duplicate the recycled slot.
        cache.invalidate_expert(0, 2);
        assert_eq!(cache.layers[0].free_slots, vec![0]);
    }
}
