//! A page-locked host copy of a model file, for the expert tiers that read cold experts from
//! host memory.
//!
//! A read-only mapping of the file cannot be page-locked in place: the driver refuses the
//! registration of file-backed pages. [`PinnedRegion`] therefore copies the bytes once into
//! anonymous memory and registers that. Both readers of a cold expert then see stable resident
//! memory: the CPU pool no longer faults through the page cache, which other tenants can evict
//! to the SSD, and a host-to-device copy of a slice runs as a direct DMA instead of through the
//! driver's staging buffer (about 22 GB/s against 13 GB/s for a 1.7 MB slice, measured).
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
    /// Copies `source` into page-locked memory when `facts` admit its size. `what` names the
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

/// Reusable pinned-memory bridge for overlapping router pick D2H, CPU LRU/miss staging, and
/// remapped slot-ID H2D on a dedicated copy stream concurrently with independent GPU compute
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
    /// [`crate::family::mem::ResourceLedger`] and binds `self` when present.
    pub(crate) fn adopt_cuda_receipt(
        stager: Option<(
            &mut Self,
            crate::expert_tier::LayerOccupancySnapshot,
            &[crate::kernels::cuda::PinnedBuf],
        )>,
        ctx: &crate::kernels::cuda::CudaContext,
        receipt: Option<&crate::family::mem::fill::TierReceipt>,
    ) -> std::sync::Arc<crate::family::mem::ResourceLedger> {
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
        );
        if let Some((s, o, store)) = stager {
            let logical = receipt.map_or(0, |r| r.bytes_on_card.saturating_add(r.bytes_streamed));
            s.ledger = Some(std::sync::Arc::clone(&ledger));
            s.logical_expert_bytes = logical;
            s.sync_ledger(o, store, false);
        }
        ledger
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

    /// Physical CUDA page-locked host bytes held by the double-buffered async uploader (zero when
    /// created via [`Self::empty`]). Accounted as software `pinned_bytes` in `ResourceLedger`.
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

    /// Total CUDA page-locked host RAM bytes held by `store` plus this miss stager.
    #[allow(dead_code)]
    pub(crate) fn pinned_host_bytes_with(&self, store: &[crate::kernels::cuda::PinnedBuf]) -> u64 {
        store.iter().fold(self.pinned_host_bytes(), |acc, buf| {
            acc.saturating_add(buf.len() as u64)
        })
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
    /// readback of `ids` into a reusable pinned buffer so `compute` can immediately execute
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

    /// Overlapped 3-stack miss pass plus async slot-ID upload onto `copy`, synchronized back to
    /// `compute` via a GPU-only event wait (`compute.wait(copied)`) so pinned misses require zero
    /// host blocking while the GPU executes independent shared-expert work.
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
/// a tensor into a page-locked [`crate::kernels::cuda::PinnedBuf`] in bounded `chunk_bytes` pieces.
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
    let mut chunk = vec![0u8; chunk_bytes.max(1).min(bytes.max(1))];
    let mut done = 0usize;
    while done < bytes {
        let take = chunk.len().min(bytes - done);
        read_range(done as u64, &mut chunk[..take])?;
        buffer.write(done, &chunk[..take])?;
        done += take;
    }
    Ok(buffer)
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
}
