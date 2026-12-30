//! Stack-major CUDA staging for a chunk's channel-ordered expert slices.
//! The caller owns placement and supplies the mapped bytes. The staging bank
//! owns its buffers and the events that guard reuse of each pinned slot.
use super::ChunkColdStage;
use crate::EngError;
use crate::kernels::cuda::{
    CudaContext, DeviceBuffer, DeviceEvent, DeviceStream, ExpertBank, ExpertBankGeometry,
    NativeWeight, PinnedBuf,
};
use std::ops::Range;

/// The cold staging bank of the chunked tiered prefill: ONE zero-initialised [`ExpertBank`] of
/// `cap` slots reused by every layer. The misses of the layer's hottest `cap` distinct cold experts
/// are gathered from the checkpoint mapping into a pinned ring. They are then DMA'd in stack-major
/// and served by the same grouped MMQ launches as the banks. The result is numerically identical to
/// a hit. It is strictly closer than the CPU partial. Zero-filled at attach, so an unstaged slot a
/// bug could still address yields a finite zero row (the `0 * Inf` argument of the dummy slot).
///
/// The chunk path reassigns the whole staging every layer (the channels travel in the plan's
/// `cold_ids`). A decode-side reuse would add an expert→slot directory on top.
pub(crate) struct ColdStaging {
    bank: ExpertBank,
    cap: usize,
    ring: Vec<RingSlot>,
}

/// One slot of the pinned staging ring: a slice-sized page-locked buffer and the event recorded
/// behind its last DMA. It also tracks whether a transfer is still outstanding. The host gather
/// (mmap → pinned) runs ahead of the device inside the ring. Thus the ~9 ms/layer of memcpy hides
/// under the ~12 ms/layer of DMA.
struct RingSlot {
    buf: PinnedBuf,
    event: DeviceEvent,
    pending: bool,
}

/// Ring depth: eight batch-sized slots (~18.9 MiB at the Qwen slice of 589,824 B and batches of
/// four). That gives enough ahead-runs to keep the DMA fed while one slot waits its event.
const COLD_RING_DEPTH: usize = 8;

impl ColdStaging {
    /// Builds the zero-filled staging bank of `cap` slots plus its ring. Refuses before
    /// any allocation for a cap the bank geometry refuses (below `top_k`).
    pub(crate) fn new(
        ctx: &CudaContext,
        geometry: ExpertBankGeometry,
        cap: usize,
    ) -> Result<Self, EngError> {
        let bank = ExpertBank::new(ctx, geometry, cap)?;
        let slot_bytes = bank.slice_bytes()?.into_iter().max().unwrap_or(0) * Self::BATCH;
        let mut ring = Vec::with_capacity(COLD_RING_DEPTH);
        for _ in 0..COLD_RING_DEPTH {
            ring.push(RingSlot {
                buf: ctx.pinned_buf(slot_bytes)?,
                event: ctx.host_sync_event()?,
                pending: false,
            });
        }
        Ok(Self { bank, cap, ring })
    }

    pub(crate) fn cap(&self) -> usize {
        self.cap
    }

    /// The staged gate/up/down stacks for the cold grouped launches.
    pub(crate) fn weights(&self) -> (&NativeWeight, &NativeWeight, &NativeWeight) {
        (self.bank.gate(), self.bank.up(), self.bank.down())
    }

    pub(crate) fn pinned_bytes(&self) -> usize {
        self.ring.iter().map(|slot| slot.buf.len()).sum()
    }

    pub(crate) fn device_bytes(&self) -> u64 {
        self.bank.total_bytes()
    }

    /// Slices per ring batch: consecutive cold channels are contiguous in the staging stacks (the
    /// list is channel-ordered). Thus one pinned slot carries a batch as one wide DMA. A 590 KiB
    /// copy runs the link at a third of a 2.4 MiB one (measured 3.4 GB/s per-slice early layers).
    const BATCH: usize = 4;

    /// Stages one chunk layer's cold experts per stack (gate, up, down — stack-major). On the host,
    /// it gathers batches of [`Self::BATCH`] consecutive channels' slices from mapping → ring slot.
    /// It then queues ring slot → staging as one DMA on `stream`. That DMA is enqueue-only. The
    /// waits that recycle a ring slot synchronize only that slot's event. Launches queued behind
    /// this on the same stream read the staged bytes in order.
    pub(crate) fn stage(
        &mut self,
        ctx: &CudaContext,
        stream: &DeviceStream,
        cold: &[ChunkColdStage],
        bytes: &[u8],
    ) -> Result<(), EngError> {
        if cold.is_empty() {
            return Ok(());
        }
        let ColdStaging { bank, cap, ring } = self;
        let [gate_bytes, up_bytes, down_bytes] = bank.slice_bytes()?;
        type ColdStack<'a> = (
            &'a DeviceBuffer,
            usize,
            fn(&ChunkColdStage) -> &Range<usize>,
        );
        let stacks: [ColdStack<'_>; 3] = [
            (bank.gate().buffer(), gate_bytes, |c| &c.gate),
            (bank.up().buffer(), up_bytes, |c| &c.up),
            (bank.down().buffer(), down_bytes, |c| &c.down),
        ];
        let mut at = 0usize;
        for (stack, slice_bytes, range_of) in stacks {
            for batch in cold.chunks(Self::BATCH) {
                let first = usize::from(batch[0].channel);
                if first + batch.len() > *cap {
                    return Err(EngError::BadRequest(format!(
                        "tiered cold staging: channels {first}..{} of {cap}",
                        first + batch.len()
                    )));
                }
                // Consecutive channels, or the batched DMA would scramble slots.
                for (step, entry) in batch.iter().enumerate() {
                    if usize::from(entry.channel) != first + step {
                        return Err(EngError::BadRequest(format!(
                            "tiered cold staging: channel {} follows {} — the staging list is \
                             not channel-ordered",
                            entry.channel, first
                        )));
                    }
                }
                let at_slot = at % ring.len();
                at += 1;
                let slot = &mut ring[at_slot];
                if slot.pending {
                    slot.buf.wait(&slot.event)?;
                    slot.pending = false;
                }
                for (step, entry) in batch.iter().enumerate() {
                    let range = range_of(entry);
                    let slice = bytes.get(range.clone()).ok_or_else(|| {
                        EngError::Checkpoint(format!(
                            "tiered cold staging: expert {} range {range:?} is outside the mapping",
                            entry.expert
                        ))
                    })?;
                    if slice.len() != slice_bytes {
                        return Err(EngError::Checkpoint(format!(
                            "tiered cold staging: expert {} slice holds {} bytes, a slot holds {slice_bytes}",
                            entry.expert,
                            slice.len()
                        )));
                    }
                    slot.buf.write(step * slice_bytes, slice)?;
                }
                let dst = stack.range(first * slice_bytes, batch.len() * slice_bytes)?;
                ctx.copy_from_pinned(stream, &mut slot.buf, 0, dst)?;
                stream.record(&slot.event)?;
                slot.pending = true;
            }
        }
        Ok(())
    }
}
