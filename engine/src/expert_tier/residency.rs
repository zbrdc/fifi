//! Which routed experts are device-resident, and how a layer's picks split.

use std::collections::BTreeMap;

use super::ExpertId;
use crate::EngError;

/// Category of a logical weight or state block tracked independently of physical backing.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum LogicalBlockKind {
    RoutedExpert,
    DenseWeight,
    AttentionProj,
    SharedExpert,
    KvShard,
}

/// Stable logical identity of an independently manageable model block, decoupled from its
/// current physical tier or device slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct LogicalBlockId {
    pub model_digest: [u8; 8],
    pub kind: LogicalBlockKind,
    pub layer: u32,
    pub block: u32,
}

impl LogicalBlockId {
    pub const fn new(
        model_digest: [u8; 8],
        kind: LogicalBlockKind,
        layer: u32,
        block: u32,
    ) -> Self {
        Self {
            model_digest,
            kind,
            layer,
            block,
        }
    }

    pub const fn routed_expert(model_digest: [u8; 8], layer: u32, expert: u32) -> Self {
        Self::new(model_digest, LogicalBlockKind::RoutedExpert, layer, expert)
    }

    pub const fn expert_id(&self) -> Option<ExpertId> {
        match self.kind {
            LogicalBlockKind::RoutedExpert => Some(ExpertId {
                layer: self.layer,
                expert: self.block,
            }),
            _ => None,
        }
    }
}

/// Physical backing location of a logical block across heterogeneous devices, host RAM, and NVMe.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BlockBacking {
    /// Direct zero-indirection device residency (full-layer or static resident weights).
    DeviceDirect { device_id: u32 },
    /// Independently migratable slot inside a compacted or indexed device bank.
    DeviceSlot {
        device_id: u32,
        slot: u32,
        generation: u64,
    },
    /// Pinned host memory staged for fast DMA upload.
    HostPinned,
    /// Pageable/mmap host RAM view (warm OS page cache or CPU tier).
    HostMapped,
    /// Cold local NVMe file-backed weight slice.
    LocalNvme,
    /// Not yet bound to a physical location.
    Unassigned,
}

impl BlockBacking {
    pub const fn is_device_resident(&self) -> bool {
        matches!(self, Self::DeviceDirect { .. } | Self::DeviceSlot { .. })
    }

    pub const fn to_placement(&self) -> Placement {
        match self {
            Self::DeviceDirect { .. } | Self::DeviceSlot { .. } => Placement::Gpu,
            Self::HostPinned | Self::HostMapped => Placement::Cpu,
            Self::LocalNvme | Self::Unassigned => Placement::Nvme,
        }
    }

    pub const fn from_placement(placement: Placement, device_id: u32) -> Self {
        match placement {
            Placement::Gpu => Self::DeviceDirect { device_id },
            Placement::Cpu => Self::HostMapped,
            Placement::Nvme => Self::LocalNvme,
        }
    }
}

/// Lifecycle state of one indexed device residency slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BlockSlotState {
    Free,
    Staging,
    Ready,
    Resident,
    Draining,
    Poisoned,
}

/// Class of active reader pinning a resident or draining block slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BlockReaderKind {
    /// Compute kernel or CPU expert job executing against the slot's bytes.
    Compute,
    /// Device or host copy engine reading the slot as a transfer source.
    CopySource,
}

/// Decoupled sizing dimensions for a block-managed layer so logical block identity, physical
/// backing alignment, DMA transfer chunking, and compute tiling can be tuned independently.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BlockGranularity {
    /// Payload size of one independently addressable logical block.
    pub logical_block_bytes: u64,
    /// Physical backing allocation stride or alignment granule.
    pub backing_granule_bytes: u64,
    /// Preferred maximum contiguous DMA transfer chunk size for coalescing adjacent spans.
    pub transfer_chunk_bytes: u64,
    /// Compute kernel tile or row-block granularity.
    pub compute_tile_bytes: u64,
}

impl BlockGranularity {
    pub fn new(
        logical_block_bytes: u64,
        backing_granule_bytes: u64,
        transfer_chunk_bytes: u64,
        compute_tile_bytes: u64,
    ) -> Result<Self, EngError> {
        if logical_block_bytes == 0
            || backing_granule_bytes == 0
            || transfer_chunk_bytes == 0
            || compute_tile_bytes == 0
        {
            return Err(EngError::BadRequest(
                "BlockGranularity dimensions must all be non-zero".into(),
            ));
        }
        Ok(Self {
            logical_block_bytes,
            backing_granule_bytes,
            transfer_chunk_bytes,
            compute_tile_bytes,
        })
    }

    pub fn uniform(logical_block_bytes: u64) -> Result<Self, EngError> {
        Self::new(
            logical_block_bytes,
            logical_block_bytes,
            logical_block_bytes,
            logical_block_bytes,
        )
    }

    /// Standard GPU block granularity with 256-byte backing/compute alignment and bounded transfer
    /// coalescing chunks. Returns `None` for `logical_block_bytes == 0`.
    pub fn for_transfer_chunk(logical_block_bytes: u64, max_chunk_bytes: u64) -> Option<Self> {
        if logical_block_bytes == 0 {
            return None;
        }
        Self::new(
            logical_block_bytes,
            256,
            max_chunk_bytes.max(logical_block_bytes),
            256,
        )
        .ok()
    }

    /// Rounds `raw_bytes` up to a whole multiple of `backing_granule_bytes`.
    pub const fn aligned_backing_bytes(&self, raw_bytes: u64) -> u64 {
        if raw_bytes == 0 || self.backing_granule_bytes <= 1 {
            return raw_bytes;
        }
        let g = self.backing_granule_bytes;
        let rem = raw_bytes % g;
        if rem == 0 {
            raw_bytes
        } else {
            raw_bytes.saturating_add(g - rem)
        }
    }

    /// Number of transfer chunks needed to move `span_bytes` at `transfer_chunk_bytes`.
    pub const fn transfer_chunks_for(&self, span_bytes: u64) -> u64 {
        if span_bytes == 0 || self.transfer_chunk_bytes == 0 {
            return 0;
        }
        span_bytes.div_ceil(self.transfer_chunk_bytes)
    }
}

/// One logical block transfer between disjoint source and destination byte address spaces.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TransferSpan {
    pub id: LogicalBlockId,
    pub src_offset: u64,
    pub dst_offset: u64,
    pub byte_len: u64,
}

/// One or more adjacent [`TransferSpan`]s merged into a single contiguous physical copy.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CoalescedTransfer {
    pub src_offset: u64,
    pub dst_offset: u64,
    pub byte_len: u64,
    pub block_count: usize,
}

/// Summary comparing logical block copy requests against emitted coalesced physical transfers.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CoalesceSummary {
    pub logical_spans: usize,
    pub physical_transfers: usize,
    pub total_bytes: u64,
    pub largest_transfer_bytes: u64,
}

/// Coalesces strictly contiguous `(src_offset, dst_offset)` logical block transfers into bounded
/// physical copies up to `max_chunk_bytes` (`0` = unbounded). Callers must ensure source and
/// destination regions do not overlap.
pub fn plan_coalesced_transfers(
    spans: &[TransferSpan],
    max_chunk_bytes: u64,
) -> (Vec<CoalescedTransfer>, CoalesceSummary) {
    let mut ordered: Vec<TransferSpan> = spans
        .iter()
        .copied()
        .filter(|span| span.byte_len > 0)
        .collect();
    if ordered.is_empty() {
        return (Vec::new(), CoalesceSummary::default());
    }
    ordered.sort_by_key(|span| (span.src_offset, span.dst_offset, span.id));
    let mut out: Vec<CoalescedTransfer> = Vec::with_capacity(ordered.len());
    for span in &ordered {
        let can_merge = out.last().is_some_and(|prev| {
            prev.src_offset.checked_add(prev.byte_len) == Some(span.src_offset)
                && prev.dst_offset.checked_add(prev.byte_len) == Some(span.dst_offset)
                && prev
                    .byte_len
                    .checked_add(span.byte_len)
                    .is_some_and(|merged| max_chunk_bytes == 0 || merged <= max_chunk_bytes)
        });
        if can_merge {
            let prev = out.last_mut().expect("checked above");
            prev.byte_len += span.byte_len;
            prev.block_count += 1;
        } else {
            out.push(CoalescedTransfer {
                src_offset: span.src_offset,
                dst_offset: span.dst_offset,
                byte_len: span.byte_len,
                block_count: 1,
            });
        }
    }
    let total_bytes = out
        .iter()
        .fold(0u64, |acc, t| acc.saturating_add(t.byte_len));
    let largest_transfer_bytes = out.iter().map(|t| t.byte_len).max().unwrap_or(0);
    let summary = CoalesceSummary {
        logical_spans: ordered.len(),
        physical_transfers: out.len(),
        total_bytes,
        largest_transfer_bytes,
    };
    (out, summary)
}

/// Coalesces uniform-stride `(src_slot, dst_slot)` block copies between disjoint buffers into
/// contiguous byte runs bounded by `max_chunk_bytes` (`0` = unbounded).
pub fn plan_coalesced_slot_copies(
    pairs: &[(usize, usize)],
    stride_bytes: usize,
    max_chunk_bytes: u64,
) -> Result<(Vec<CoalescedTransfer>, CoalesceSummary), EngError> {
    if pairs.is_empty() || stride_bytes == 0 {
        return Ok((Vec::new(), CoalesceSummary::default()));
    }
    let stride = stride_bytes as u64;
    let mut spans = Vec::with_capacity(pairs.len());
    for &(src_slot, dst_slot) in pairs {
        let src_offset = (src_slot as u64).checked_mul(stride).ok_or_else(|| {
            EngError::BadRequest("coalesced src slot byte offset overflow".into())
        })?;
        let dst_offset = (dst_slot as u64).checked_mul(stride).ok_or_else(|| {
            EngError::BadRequest("coalesced dst slot byte offset overflow".into())
        })?;
        src_offset
            .checked_add(stride)
            .ok_or_else(|| EngError::BadRequest("coalesced src slot end offset overflow".into()))?;
        dst_offset
            .checked_add(stride)
            .ok_or_else(|| EngError::BadRequest("coalesced dst slot end offset overflow".into()))?;
        spans.push(TransferSpan {
            id: LogicalBlockId::new([0; 8], LogicalBlockKind::RoutedExpert, 0, src_slot as u32),
            src_offset,
            dst_offset,
            byte_len: stride,
        });
    }
    Ok(plan_coalesced_transfers(&spans, max_chunk_bytes))
}

/// Conflict-free in-place slot compaction/resize plan for a fixed-VA VMM expert bank.
///
/// Surviving experts already residing in `[0..target_slots)` stay in place with zero device
/// copies. Surviving experts residing in tail slots `>= target_slots` evacuate into evicted holes
/// `< target_slots` via strictly disjoint `(src_slot, dst_slot)` D2D copies (`src_slot >=
/// target_slots` and `dst_slot < target_slots`). Kept experts not currently resident anywhere are
/// returned in `host_uploads` for H2D upload into remaining holes `< target_slots`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct InPlaceTailEvacuationPlan {
    /// Resulting resident expert ID at each slot `0..target_slots`.
    pub new_slot_to_expert: Vec<u16>,
    /// Resulting expert-to-slot table of length `n_experts` (`-1` for evicted experts).
    pub new_expert_to_slot: Vec<i32>,
    /// Strictly disjoint `(src_slot, dst_slot)` tail-to-hole D2D copies sorted by `src_slot`.
    pub d2d_copies: Vec<(usize, usize)>,
    /// Missing kept experts `(expert_id, dst_slot)` to upload from host backing into holes.
    pub host_uploads: Vec<(u16, usize)>,
    /// Surviving experts preserved in their current slot without copying.
    pub kept_in_place: usize,
}

/// Indexes current resident experts by ID after validating each slot entry.
fn index_resident_experts(
    n_experts: usize,
    old_slot_to_expert: &[Option<u16>],
) -> Result<Vec<Option<usize>>, EngError> {
    let mut old_pos: Vec<Option<usize>> = vec![None; n_experts];
    for (slot, &occ) in old_slot_to_expert.iter().enumerate() {
        let Some(e_u16) = occ else {
            continue;
        };
        let e = usize::from(e_u16);
        if e >= n_experts {
            return Err(EngError::BadRequest(format!(
                "in_place_tail_evacuation: old slot {slot} expert {e} >= n_experts {n_experts}"
            )));
        }
        if let Some(prev) = old_pos[e] {
            return Err(EngError::BadRequest(format!(
                "in_place_tail_evacuation: duplicate resident expert {e} in slots {prev} and {slot}"
            )));
        }
        old_pos[e] = Some(slot);
    }
    Ok(old_pos)
}

/// Builds a boolean mask of wanted expert IDs after validating uniqueness and bounds.
fn build_wanted_expert_mask(n_experts: usize, target_kept: &[u16]) -> Result<Vec<bool>, EngError> {
    let mut want = vec![false; n_experts];
    for &e_u16 in target_kept {
        let e = usize::from(e_u16);
        if e >= n_experts {
            return Err(EngError::BadRequest(format!(
                "in_place_tail_evacuation: target expert {e} >= n_experts {n_experts}"
            )));
        }
        if want[e] {
            return Err(EngError::BadRequest(format!(
                "in_place_tail_evacuation: duplicate target expert {e}"
            )));
        }
        want[e] = true;
    }
    Ok(want)
}

struct TailEvacuationPartitions {
    assigned: Vec<Option<u16>>,
    free_holes: Vec<usize>,
    kept_in_place: usize,
    tail_sources: Vec<(usize, u16)>,
    missing_experts: Vec<u16>,
}

/// Partitions target slots into in-place survivors and holes, and lists tail moves and uploads.
fn collect_tail_evacuation_sources(
    old_slot_to_expert: &[Option<u16>],
    old_pos: &[Option<usize>],
    want: &[bool],
    target_slots: usize,
) -> TailEvacuationPartitions {
    let mut assigned: Vec<Option<u16>> = vec![None; target_slots];
    let mut free_holes: Vec<usize> = Vec::new();
    let mut kept_in_place = 0usize;

    for (slot, dest) in assigned.iter_mut().enumerate() {
        if let Some(Some(e_u16)) = old_slot_to_expert.get(slot).copied()
            && want[usize::from(e_u16)]
        {
            *dest = Some(e_u16);
            kept_in_place += 1;
        } else {
            free_holes.push(slot);
        }
    }

    let mut tail_sources: Vec<(usize, u16)> = Vec::new();
    for (tail_slot, &occ) in old_slot_to_expert.iter().enumerate().skip(target_slots) {
        if let Some(e_u16) = occ
            && want[usize::from(e_u16)]
        {
            tail_sources.push((tail_slot, e_u16));
        }
    }

    let mut missing_experts: Vec<u16> = Vec::new();
    for (e, &is_wanted) in want.iter().enumerate() {
        if is_wanted && old_pos[e].is_none() {
            missing_experts.push(e as u16);
        }
    }

    debug_assert_eq!(tail_sources.len() + missing_experts.len(), free_holes.len());

    TailEvacuationPartitions {
        assigned,
        free_holes,
        kept_in_place,
        tail_sources,
        missing_experts,
    }
}

/// Computes a zero-replacement-bank, conflict-free in-place compaction or resize plan for a
/// uniform-stride expert bank (`Group C C4`).
///
/// `old_slot_to_expert` describes the current occupant of each physical slot `0..old_slots` (pass
/// identity `[Some(0), Some(1), ..., Some(n_experts - 1)]` for compacting a `Full` layer).
/// `target_kept` lists the unique expert IDs that must remain resident in `[0..target_kept.len())`.
pub fn plan_in_place_tail_evacuation(
    n_experts: usize,
    old_slot_to_expert: &[Option<u16>],
    target_kept: &[u16],
) -> Result<InPlaceTailEvacuationPlan, EngError> {
    if n_experts > usize::from(u16::MAX) + 1 {
        return Err(EngError::BadRequest(format!(
            "in_place_tail_evacuation: n_experts {n_experts} exceeds u16 domain"
        )));
    }
    if old_slot_to_expert.len() > n_experts {
        return Err(EngError::BadRequest(format!(
            "in_place_tail_evacuation: old_slots {} > n_experts {n_experts}",
            old_slot_to_expert.len()
        )));
    }
    if target_kept.len() > n_experts {
        return Err(EngError::BadRequest(format!(
            "in_place_tail_evacuation: target_kept {} > n_experts {n_experts}",
            target_kept.len()
        )));
    }

    let old_pos = index_resident_experts(n_experts, old_slot_to_expert)?;
    let want = build_wanted_expert_mask(n_experts, target_kept)?;

    let target_slots = target_kept.len();
    let TailEvacuationPartitions {
        mut assigned,
        free_holes,
        kept_in_place,
        tail_sources,
        missing_experts,
    } = collect_tail_evacuation_sources(old_slot_to_expert, &old_pos, &want, target_slots);

    let mut d2d_copies = Vec::with_capacity(tail_sources.len());
    for ((src_slot, e_u16), &dst_slot) in tail_sources.iter().copied().zip(free_holes.iter()) {
        d2d_copies.push((src_slot, dst_slot));
        assigned[dst_slot] = Some(e_u16);
    }

    let mut host_uploads = Vec::with_capacity(missing_experts.len());
    for (e_u16, &dst_slot) in missing_experts
        .iter()
        .copied()
        .zip(free_holes.iter().skip(tail_sources.len()))
    {
        host_uploads.push((e_u16, dst_slot));
        assigned[dst_slot] = Some(e_u16);
    }

    let mut new_slot_to_expert = Vec::with_capacity(target_slots);
    let mut new_expert_to_slot = vec![-1i32; n_experts];
    for (slot, occ) in assigned.into_iter().enumerate() {
        let e_u16 = occ.ok_or_else(|| {
            EngError::BadRequest(format!(
                "in_place_tail_evacuation: internal unassigned slot {slot}"
            ))
        })?;
        new_slot_to_expert.push(e_u16);
        new_expert_to_slot[usize::from(e_u16)] = slot as i32;
    }

    Ok(InPlaceTailEvacuationPlan {
        new_slot_to_expert,
        new_expert_to_slot,
        d2d_copies,
        host_uploads,
        kept_in_place,
    })
}

/// One sequential D2D step in an [`InPlaceIdentityPlan`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InPlaceIdentityStep {
    /// Non-overlapping single-slot D2D move inside the fixed-VA bank.
    SlotToSlot { src_slot: usize, dst_slot: usize },
    /// Save `src_slot` into an external 1-expert scratch buffer (used only for a non-identity
    /// permutation with all `n_experts` simultaneously resident and zero evicted slots).
    SaveToScratch { src_slot: usize },
    /// Restore the external 1-expert scratch buffer into `dst_slot`.
    RestoreFromScratch { dst_slot: usize },
}

/// Complete in-place identity restoration plan mapping every resident expert back to `slot ==
/// expert_id` without allocating a replacement bank (`Group C C4`).
///
/// Open chains unwind in reverse with zero scratch. With at least one expert evicted, directed
/// cycles reuse an evicted in-bank slot as zero-VRAM temporary scratch. This case always holds for
/// the restoration of any compacted bank with `old_slots < n_experts`. The reuse comes
/// before `host_uploads` populate evicted experts into their identity slots.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct InPlaceIdentityPlan {
    /// Ordered D2D copy steps bringing every currently resident expert to its identity slot.
    pub steps: Vec<InPlaceIdentityStep>,
    /// Evicted experts to upload from host backing into their identity slots after `steps`.
    pub host_uploads: Vec<u16>,
    /// Resident experts already located at `slot == expert_id` (zero copies).
    pub already_in_place: usize,
    /// Number of directed cycles broken during in-place permutation.
    pub cycle_count: usize,
    /// Evicted in-bank slot reused as zero-VRAM cycle-breaking scratch in a plan with cycles.
    pub in_bank_scratch_slot: Option<usize>,
    /// `true` iff `SaveToScratch`/`RestoreFromScratch` steps require a 1-expert external buffer.
    pub needs_external_scratch: bool,
}

/// Computes an in-place permutation plan restoring a compacted or permuted bank to identity layout
/// (`slot e == expert e` for all `0..n_experts`).
pub fn plan_in_place_identity_cycles(
    n_experts: usize,
    old_slot_to_expert: &[Option<u16>],
) -> Result<InPlaceIdentityPlan, EngError> {
    if n_experts > usize::from(u16::MAX) + 1 {
        return Err(EngError::BadRequest(format!(
            "in_place_identity_cycles: n_experts {n_experts} exceeds u16 domain"
        )));
    }
    if old_slot_to_expert.len() > n_experts {
        return Err(EngError::BadRequest(format!(
            "in_place_identity_cycles: old_slots {} > n_experts {n_experts}",
            old_slot_to_expert.len()
        )));
    }

    let mut slot_occupant: Vec<Option<usize>> = vec![None; n_experts];
    let mut expert_pos: Vec<Option<usize>> = vec![None; n_experts];
    for (slot, &occ) in old_slot_to_expert.iter().enumerate() {
        let Some(e_u16) = occ else {
            continue;
        };
        let e = usize::from(e_u16);
        if e >= n_experts {
            return Err(EngError::BadRequest(format!(
                "in_place_identity_cycles: old slot {slot} expert {e} >= n_experts {n_experts}"
            )));
        }
        if let Some(prev) = expert_pos[e] {
            return Err(EngError::BadRequest(format!(
                "in_place_identity_cycles: duplicate resident expert {e} in slots {prev} and {slot}"
            )));
        }
        slot_occupant[slot] = Some(e);
        expert_pos[e] = Some(slot);
    }

    let mut host_uploads = Vec::new();
    let mut already_in_place = 0usize;
    for (e, &pos) in expert_pos.iter().enumerate() {
        match pos {
            None => host_uploads.push(e as u16),
            Some(slot) if slot == e => already_in_place += 1,
            Some(_) => {}
        }
    }

    let mut steps = Vec::new();

    // Phase 1: Unwind every open chain starting from every currently empty slot (`slot_occupant[v]
    // == None`). Walking backwards along `src = expert_pos[cur]` places every chain member directly
    // into its identity slot with zero scratch and leaves every evicted expert slot empty.
    for start in 0..n_experts {
        if slot_occupant[start].is_some() {
            continue;
        }
        let mut cur = start;
        while let Some(src) = expert_pos[cur] {
            debug_assert_ne!(src, cur);
            steps.push(InPlaceIdentityStep::SlotToSlot {
                src_slot: src,
                dst_slot: cur,
            });
            slot_occupant[cur] = Some(cur);
            expert_pos[cur] = Some(cur);
            slot_occupant[src] = None;
            cur = src;
        }
    }

    // Phase 2: Every remaining misplaced expert belongs to a pure directed cycle. Reuse the first
    // evicted expert slot (guaranteed empty after Phase 1 and untouched by any cycle) as zero-VRAM
    // scratch; only pure full-bank permutations with zero evicted slots need 1-expert external scratch.
    let candidate_scratch = host_uploads.first().map(|&e| usize::from(e));
    let mut cycle_count = 0usize;
    let mut used_in_bank_scratch = None;
    let mut needs_external_scratch = false;

    for start in 0..n_experts {
        let Some(exp_at_start) = slot_occupant[start] else {
            continue;
        };
        if exp_at_start == start {
            continue;
        }
        cycle_count += 1;
        if let Some(scratch) = candidate_scratch {
            debug_assert!(slot_occupant[scratch].is_none());
            steps.push(InPlaceIdentityStep::SlotToSlot {
                src_slot: start,
                dst_slot: scratch,
            });
            used_in_bank_scratch = Some(scratch);
        } else {
            steps.push(InPlaceIdentityStep::SaveToScratch { src_slot: start });
            needs_external_scratch = true;
        }
        slot_occupant[start] = None;

        let mut cur = start;
        while cur != exp_at_start {
            let src = expert_pos[cur].ok_or_else(|| {
                EngError::BadRequest(format!(
                    "in_place_identity_cycles: broken cycle predecessor for slot {cur}"
                ))
            })?;
            steps.push(InPlaceIdentityStep::SlotToSlot {
                src_slot: src,
                dst_slot: cur,
            });
            slot_occupant[cur] = Some(cur);
            expert_pos[cur] = Some(cur);
            slot_occupant[src] = None;
            cur = src;
        }

        if let Some(scratch) = candidate_scratch {
            steps.push(InPlaceIdentityStep::SlotToSlot {
                src_slot: scratch,
                dst_slot: cur,
            });
        } else {
            steps.push(InPlaceIdentityStep::RestoreFromScratch { dst_slot: cur });
        }
        slot_occupant[cur] = Some(exp_at_start);
        expert_pos[exp_at_start] = Some(cur);
    }

    Ok(InPlaceIdentityPlan {
        steps,
        host_uploads,
        already_in_place,
        cycle_count,
        in_bank_scratch_slot: used_in_bank_scratch,
        needs_external_scratch,
    })
}

/// Enqueues coalesced pinned-to-device DMA copies for uniform-stride `(src_slot, dst_slot)` pairs
/// bounded by `max_chunk_bytes`, returning the coalescing summary. Validates every run's source and
/// destination bounds before enqueuing the first transfer so validation errors never partially
/// overwrite `dst` or strand `src`'s pending stream state.
#[cfg(all(feature = "native-cuda", target_os = "linux"))]
pub(crate) fn copy_coalesced_pinned_slots(
    ctx: &crate::kernels::cuda::CudaContext,
    stream: &crate::kernels::cuda::DeviceStream,
    src: &mut crate::kernels::cuda::PinnedBuf,
    dst: &crate::kernels::cuda::DeviceBuffer,
    pairs: &[(usize, usize)],
    stride_bytes: usize,
    max_chunk_bytes: u64,
) -> Result<CoalesceSummary, EngError> {
    let (runs, summary) = plan_coalesced_slot_copies(pairs, stride_bytes, max_chunk_bytes)?;
    let src_len = src.len();
    let mut validated = Vec::with_capacity(runs.len());
    for run in &runs {
        let src_off = usize::try_from(run.src_offset).map_err(|_| {
            EngError::BadRequest("coalesced pinned src offset overflows usize".into())
        })?;
        let dst_off = usize::try_from(run.dst_offset).map_err(|_| {
            EngError::BadRequest("coalesced pinned dst offset overflows usize".into())
        })?;
        let len = usize::try_from(run.byte_len).map_err(|_| {
            EngError::BadRequest("coalesced pinned transfer length overflows usize".into())
        })?;
        if src_off.checked_add(len).is_none_or(|end| end > src_len) {
            return Err(EngError::BadRequest(format!(
                "coalesced pinned src range {src_off}..+{len} exceeds buffer len {src_len}"
            )));
        }
        let dst_range = dst.range(dst_off, len)?;
        validated.push((src_off, dst_range));
    }
    for (src_off, dst_range) in validated {
        ctx.copy_from_pinned(stream, src, src_off, dst_range)?;
    }
    Ok(summary)
}

/// Enqueues coalesced device-to-device copies across `N` parallel weight stacks (`[gate, up, down]`
/// or `[w13, w2]`) for uniform-stride `(src_slot, dst_slot)` pairs bounded by `max_chunk_bytes`.
/// Returns `true` with at least one D2D copy enqueued on `stream`.
#[cfg(all(feature = "native-cuda", target_os = "linux"))]
pub(crate) fn copy_coalesced_d2d_buffers<const N: usize>(
    ctx: &crate::kernels::cuda::CudaContext,
    stream: &crate::kernels::cuda::DeviceStream,
    pairs: &[(usize, usize)],
    strides: [usize; N],
    src_bufs: [&crate::kernels::cuda::DeviceBuffer; N],
    dst_bufs: [&crate::kernels::cuda::DeviceBuffer; N],
    max_chunk_bytes: u64,
) -> Result<bool, EngError> {
    if pairs.is_empty() {
        return Ok(false);
    }
    let mut queued = false;
    for which in 0..N {
        let (runs, _) = plan_coalesced_slot_copies(pairs, strides[which], max_chunk_bytes)?;
        for run in runs {
            ctx.copy_device(
                stream,
                src_bufs[which].range(run.src_offset as usize, run.byte_len as usize)?,
                dst_bufs[which].range(run.dst_offset as usize, run.byte_len as usize)?,
            )?;
            queued = true;
        }
    }
    Ok(queued)
}

/// Uploads coalesced host byte runs across `N` parallel mapped stacks into `dst_bufs`.
#[cfg(all(feature = "native-cuda", target_os = "linux"))]
pub(crate) fn upload_coalesced_host_buffers<const N: usize>(
    ctx: &crate::kernels::cuda::CudaContext,
    pairs: &[(usize, usize)],
    strides: [usize; N],
    src_slices: [&[u8]; N],
    dst_bufs: [&crate::kernels::cuda::DeviceBuffer; N],
    max_chunk_bytes: u64,
) -> Result<(), EngError> {
    for which in 0..N {
        let (runs, _) = plan_coalesced_slot_copies(pairs, strides[which], max_chunk_bytes)?;
        for run in runs {
            let src = &src_slices[which][run.src_offset as usize..][..run.byte_len as usize];
            ctx.upload_at(dst_bufs[which], run.dst_offset as usize, src)?;
        }
    }
    Ok(())
}

/// Pure read-only occupancy projection of one [`LayerBlockTable`] for authoritative resource
/// accounting (`ResourceLedger` binding) without duplicating allocation control.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LayerOccupancySnapshot {
    pub resident_bytes: u64,
    pub staging_bytes: u64,
    pub draining_bytes: u64,
    pub poisoned_bytes: u64,
    pub pinned_live_bytes: u64,
    pub reclaimable_bytes: u64,
    pub temporary_peak_bytes: u64,
    pub resident_blocks: usize,
    pub staging_blocks: usize,
    pub draining_blocks: usize,
    pub poisoned_blocks: usize,
}

impl LayerOccupancySnapshot {
    pub const fn saturating_add(self, rhs: Self) -> Self {
        Self {
            resident_bytes: self.resident_bytes.saturating_add(rhs.resident_bytes),
            staging_bytes: self.staging_bytes.saturating_add(rhs.staging_bytes),
            draining_bytes: self.draining_bytes.saturating_add(rhs.draining_bytes),
            poisoned_bytes: self.poisoned_bytes.saturating_add(rhs.poisoned_bytes),
            pinned_live_bytes: self.pinned_live_bytes.saturating_add(rhs.pinned_live_bytes),
            reclaimable_bytes: self.reclaimable_bytes.saturating_add(rhs.reclaimable_bytes),
            temporary_peak_bytes: self
                .temporary_peak_bytes
                .saturating_add(rhs.temporary_peak_bytes),
            resident_blocks: self.resident_blocks.saturating_add(rhs.resident_blocks),
            staging_blocks: self.staging_blocks.saturating_add(rhs.staging_blocks),
            draining_blocks: self.draining_blocks.saturating_add(rhs.draining_blocks),
            poisoned_blocks: self.poisoned_blocks.saturating_add(rhs.poisoned_blocks),
        }
    }
}

/// Pure-data descriptor binding one [`LogicalBlockId`] to its current physical backing,
/// authoritative byte size, typed reader pin counts, async staging metadata, and residency epoch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BlockDescriptor {
    pub id: LogicalBlockId,
    pub byte_len: u64,
    pub backing: BlockBacking,
    pub state: BlockSlotState,
    pub readers: u32,
    pub compute_readers: u32,
    pub copy_readers: u32,
    pub stage_event: Option<u64>,
    pub stage_deadline_ns: Option<u64>,
    pub last_access_epoch: u64,
}

impl BlockDescriptor {
    pub const fn is_evictable(&self) -> bool {
        matches!(self.state, BlockSlotState::Resident) && self.readers == 0
    }

    pub const fn is_owned(&self) -> bool {
        matches!(
            self.state,
            BlockSlotState::Staging | BlockSlotState::Ready | BlockSlotState::Resident
        )
    }
}

/// Per-layer residency layout preserving a single-branch zero-indirection fast path for a layer
/// with all blocks directly resident, and O(1) indexed block placement/migration otherwise.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum LayerBlockMode {
    /// All `block_count` blocks are directly resident on `device_id` with zero slot lookup.
    FullDirect { block_count: u32, device_id: u32 },
    /// Independently addressable blocks mapped into reusable physical slots.
    Indexed {
        block_to_slot: Vec<i32>,
        slots: Vec<Option<BlockDescriptor>>,
        /// Monotonic per-slot publication counter surviving Free/Draining/Poisoned transitions.
        slot_generations: Vec<u64>,
    },
}

/// Pure-data per-layer block residency table shared across model families without introducing a
/// second allocator or controller. Callers remain responsible for device buffer ownership and
/// authoritative `ResourceLedger` admission.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LayerBlockTable {
    model_digest: [u8; 8],
    kind: LogicalBlockKind,
    layer: u32,
    mode: LayerBlockMode,
    granularity: Option<BlockGranularity>,
    full_direct_bytes: u64,
    next_generation: u64,
}

impl LayerBlockTable {
    pub fn new_full_direct(
        model_digest: [u8; 8],
        kind: LogicalBlockKind,
        layer: u32,
        block_count: u32,
        device_id: u32,
    ) -> Self {
        Self {
            model_digest,
            kind,
            layer,
            mode: LayerBlockMode::FullDirect {
                block_count,
                device_id,
            },
            granularity: None,
            full_direct_bytes: 0,
            next_generation: 1,
        }
    }

    /// Constructs a `FullDirect` layer table with exact physical device byte footprint and
    /// coalescing granularity derived from per-block size and `transfer_chunk_bytes`.
    pub fn new_full_direct_chunked(
        model_digest: [u8; 8],
        kind: LogicalBlockKind,
        layer: u32,
        block_count: u32,
        device_id: u32,
        layer_total_bytes: u64,
        transfer_chunk_bytes: u64,
    ) -> Self {
        let mut table = Self::new_full_direct(model_digest, kind, layer, block_count, device_id)
            .with_full_direct_bytes(layer_total_bytes);
        if block_count > 0
            && let Some(gran) = BlockGranularity::for_transfer_chunk(
                layer_total_bytes / u64::from(block_count),
                transfer_chunk_bytes,
            )
        {
            table.set_granularity(gran);
        }
        table
    }

    pub fn new_indexed(
        model_digest: [u8; 8],
        kind: LogicalBlockKind,
        layer: u32,
        total_blocks: usize,
        slot_capacity: usize,
    ) -> Self {
        Self {
            model_digest,
            kind,
            layer,
            mode: LayerBlockMode::Indexed {
                block_to_slot: vec![-1; total_blocks],
                slots: vec![None; slot_capacity],
                slot_generations: vec![0; slot_capacity],
            },
            granularity: None,
            full_direct_bytes: 0,
            next_generation: 1,
        }
    }

    /// Constructs `layers` empty indexed routed-expert block tables (`0..layers`).
    pub fn new_indexed_layers(
        layers: usize,
        total_blocks: usize,
        slot_capacity: usize,
    ) -> Vec<Self> {
        (0..layers)
            .map(|layer| {
                Self::new_indexed(
                    [0; 8],
                    LogicalBlockKind::RoutedExpert,
                    layer as u32,
                    total_blocks,
                    slot_capacity,
                )
            })
            .collect()
    }

    /// Constructs an `Indexed` layer table pre-populated with `resident_blocks[slot]` published at
    /// `slot` (`0..resident_blocks.len()`).
    #[allow(clippy::too_many_arguments)]
    pub fn new_indexed_from_slots(
        model_digest: [u8; 8],
        kind: LogicalBlockKind,
        layer: u32,
        total_blocks: usize,
        resident_blocks: &[u32],
        block_byte_len: u64,
        device_id: u32,
        granularity: Option<BlockGranularity>,
    ) -> Result<Self, EngError> {
        let mut table = Self::new_indexed(
            model_digest,
            kind,
            layer,
            total_blocks,
            resident_blocks.len(),
        );
        table.granularity = granularity;
        for (slot, &block) in resident_blocks.iter().enumerate() {
            table.stage_block(slot, block, block_byte_len, device_id, 0)?;
            table.publish_block(slot)?;
        }
        Ok(table)
    }

    /// Constructs an `Indexed` table initialized with identity residency (`block i` in `slot i`
    /// for `0..slot_capacity`) and optional [`BlockGranularity`].
    pub fn new_identity_indexed(
        layer: u32,
        total_blocks: usize,
        slot_capacity: usize,
        block_byte_len: u64,
        device_id: u32,
        granularity: Option<BlockGranularity>,
    ) -> Result<Self, EngError> {
        let blocks: Vec<u32> = (0..slot_capacity as u32).collect();
        Self::new_indexed_from_slots(
            [0; 8],
            LogicalBlockKind::RoutedExpert,
            layer,
            total_blocks,
            &blocks,
            block_byte_len,
            device_id,
            granularity,
        )
    }

    /// Convenience constructor for GPU-indexed routed-expert layers pre-populated with
    /// `resident_blocks` and standard transfer-chunk granularity.
    pub fn new_indexed_gpu_chunked(
        layer: u32,
        total_blocks: usize,
        resident_blocks: &[u32],
        block_byte_len: u64,
        transfer_chunk_bytes: u64,
    ) -> Result<Self, EngError> {
        let gran = BlockGranularity::for_transfer_chunk(block_byte_len, transfer_chunk_bytes);
        Self::new_indexed_from_slots(
            [0; 8],
            LogicalBlockKind::RoutedExpert,
            layer,
            total_blocks,
            resident_blocks,
            block_byte_len,
            0,
            gran,
        )
    }

    /// Convenience constructor for GPU-indexed layers initialized with identity residency and
    /// standard 256-byte backing/compute alignment plus `transfer_chunk_bytes` coalescing.
    pub fn new_identity_gpu(
        layer: u32,
        total_blocks: usize,
        slot_capacity: usize,
        block_byte_len: u64,
        transfer_chunk_bytes: u64,
    ) -> Result<Self, EngError> {
        let gran = BlockGranularity::for_transfer_chunk(block_byte_len, transfer_chunk_bytes);
        Self::new_identity_indexed(layer, total_blocks, slot_capacity, block_byte_len, 0, gran)
    }

    pub const fn with_granularity(mut self, granularity: BlockGranularity) -> Self {
        self.granularity = Some(granularity);
        self
    }

    pub fn set_granularity(&mut self, granularity: BlockGranularity) {
        self.granularity = Some(granularity);
    }

    /// Sets the exact physical device byte footprint for a `FullDirect` layer (used for mixed
    /// quantization or uneven padding that makes `block_count * logical_block_bytes` approximate).
    pub const fn with_full_direct_bytes(mut self, bytes: u64) -> Self {
        self.full_direct_bytes = bytes;
        self
    }

    pub fn set_full_direct_bytes(&mut self, bytes: u64) {
        self.full_direct_bytes = bytes;
    }

    pub const fn granularity(&self) -> Option<BlockGranularity> {
        self.granularity
    }

    /// Logical byte span of all blocks in this layer with [`BlockGranularity`] configured.
    pub fn total_logical_bytes(&self) -> u64 {
        self.granularity.map_or(0, |g| {
            (self.total_blocks() as u64).saturating_mul(g.logical_block_bytes)
        })
    }

    /// Returns the slot currently owning `block` (`Staging`, `Ready`, or `Resident`). The
    /// function returns no slot for a block that no slot owns.
    pub fn find_owned_slot(&self, block: u32) -> Option<usize> {
        let LayerBlockMode::Indexed {
            block_to_slot,
            slots,
            ..
        } = &self.mode
        else {
            return None;
        };
        if let Some(slot) = block_to_slot
            .get(block as usize)
            .and_then(|&s| usize::try_from(s).ok())
        {
            return Some(slot);
        }
        slots
            .iter()
            .position(|entry| entry.is_some_and(|d| d.id.block == block && d.is_owned()))
    }

    /// Returns the lowest `Free` slot index of an indexed layer, or `None` for a full
    /// or direct layer.
    pub fn first_free_slot(&self) -> Option<usize> {
        let LayerBlockMode::Indexed { slots, .. } = &self.mode else {
            return None;
        };
        slots.iter().position(Option::is_none)
    }

    pub fn total_blocks(&self) -> usize {
        match &self.mode {
            LayerBlockMode::FullDirect { block_count, .. } => *block_count as usize,
            LayerBlockMode::Indexed { block_to_slot, .. } => block_to_slot.len(),
        }
    }

    pub fn slot_capacity(&self) -> usize {
        match &self.mode {
            LayerBlockMode::FullDirect { block_count, .. } => *block_count as usize,
            LayerBlockMode::Indexed { slots, .. } => slots.len(),
        }
    }

    /// O(1) read-only slice of the indexed `block_to_slot` map (`slot` or `-1`), suitable for
    /// zero-copy GPU `slot_row_dev` encoding. Returns `None` for `FullDirect` layers.
    pub fn block_to_slot(&self) -> Option<&[i32]> {
        match &self.mode {
            LayerBlockMode::FullDirect { .. } => None,
            LayerBlockMode::Indexed { block_to_slot, .. } => Some(block_to_slot.as_slice()),
        }
    }

    /// Zero-indirection hot-path predicate: for a `true` result, callers dispatch directly to
    /// resident contiguous device weights without consulting any slot index.
    pub const fn is_full_direct(&self) -> bool {
        matches!(self.mode, LayerBlockMode::FullDirect { .. })
    }

    pub const fn direct_device_id(&self) -> Option<u32> {
        match self.mode {
            LayerBlockMode::FullDirect { device_id, .. } => Some(device_id),
            LayerBlockMode::Indexed { .. } => None,
        }
    }

    pub const fn mode(&self) -> &LayerBlockMode {
        &self.mode
    }

    /// O(1) slot lookup for indexed layers. Returns `None` for a cold block or a layer in
    /// `FullDirect` mode (callers test `is_full_direct()` first on hot paths).
    pub fn slot_of(&self, block: u32) -> Option<usize> {
        match &self.mode {
            LayerBlockMode::FullDirect { .. } => None,
            LayerBlockMode::Indexed { block_to_slot, .. } => {
                let raw = *block_to_slot.get(block as usize)?;
                usize::try_from(raw).ok()
            }
        }
    }

    /// Returns `(slot, slot_publish_generation)` for a currently `Resident` block, or `None`.
    pub fn lookup_published(&self, block: u32) -> Option<(usize, u64)> {
        let slot = self.slot_of(block)?;
        match &self.mode {
            LayerBlockMode::FullDirect { .. } => None,
            LayerBlockMode::Indexed {
                slots,
                slot_generations,
                ..
            } => {
                let desc = slots.get(slot)?.as_ref()?;
                (desc.state == BlockSlotState::Resident).then_some((slot, slot_generations[slot]))
            }
        }
    }

    pub fn descriptor(&self, block: u32) -> Option<&BlockDescriptor> {
        let slot = self.slot_of(block)?;
        self.slot_descriptor(slot)
    }

    pub fn slot_descriptor(&self, slot: usize) -> Option<&BlockDescriptor> {
        match &self.mode {
            LayerBlockMode::FullDirect { .. } => None,
            LayerBlockMode::Indexed { slots, .. } => slots.get(slot)?.as_ref(),
        }
    }

    pub fn slot_state(&self, slot: usize) -> Result<BlockSlotState, EngError> {
        match &self.mode {
            LayerBlockMode::FullDirect { block_count, .. } => {
                if slot < *block_count as usize {
                    Ok(BlockSlotState::Resident)
                } else {
                    Err(EngError::BadRequest(format!(
                        "slot {slot} out of range for FullDirect count {block_count}"
                    )))
                }
            }
            LayerBlockMode::Indexed { slots, .. } => {
                let entry = slots
                    .get(slot)
                    .ok_or_else(|| EngError::BadRequest(format!("slot {slot} out of range")))?;
                Ok(entry.as_ref().map_or(BlockSlotState::Free, |d| d.state))
            }
        }
    }

    pub fn slot_publish_generation(&self, slot: usize) -> Result<u64, EngError> {
        match &self.mode {
            LayerBlockMode::FullDirect { block_count, .. } => {
                if slot < *block_count as usize {
                    Ok(1)
                } else {
                    Err(EngError::BadRequest(format!(
                        "slot {slot} out of range for FullDirect count {block_count}"
                    )))
                }
            }
            LayerBlockMode::Indexed {
                slot_generations, ..
            } => slot_generations
                .get(slot)
                .copied()
                .ok_or_else(|| EngError::BadRequest(format!("slot {slot} out of range"))),
        }
    }

    /// Reserves an empty indexed slot for asynchronous predictive staging of `block`, returning
    /// its monotonic backing generation tag.
    pub fn stage_block(
        &mut self,
        slot: usize,
        block: u32,
        byte_len: u64,
        device_id: u32,
        epoch: u64,
    ) -> Result<u64, EngError> {
        self.stage_block_inner(slot, block, byte_len, device_id, None, None, epoch)
    }

    /// Finds the lowest `Free` slot in an indexed layer and stages `block` under async `event` and
    /// `deadline_ns`, returning `(slot, backing_generation)`.
    #[allow(clippy::too_many_arguments)]
    pub fn stage_block_auto(
        &mut self,
        block: u32,
        byte_len: u64,
        device_id: u32,
        event: u64,
        deadline_ns: u64,
        epoch: u64,
    ) -> Result<(usize, u64), EngError> {
        let LayerBlockMode::Indexed {
            block_to_slot,
            slots,
            ..
        } = &self.mode
        else {
            return Err(EngError::BadRequest(
                "cannot stage into a FullDirect layer".into(),
            ));
        };
        let Some(&existing) = block_to_slot.get(block as usize) else {
            return Err(EngError::BadRequest(format!(
                "block {block} out of range for layer {} (len {})",
                self.layer,
                block_to_slot.len()
            )));
        };
        if existing >= 0
            || slots
                .iter()
                .flatten()
                .any(|desc| desc.id.block == block && desc.is_owned())
        {
            return Err(EngError::BadRequest(format!(
                "block {block} is already resident or staging in layer {}",
                self.layer
            )));
        }
        let Some(slot) = slots.iter().position(Option::is_none) else {
            return Err(EngError::BadRequest(format!(
                "no free slot in layer {}",
                self.layer
            )));
        };
        let generation = self.stage_block_inner(
            slot,
            block,
            byte_len,
            device_id,
            Some(event),
            Some(deadline_ns),
            epoch,
        )?;
        Ok((slot, generation))
    }

    #[allow(clippy::too_many_arguments)]
    fn stage_block_inner(
        &mut self,
        slot: usize,
        block: u32,
        byte_len: u64,
        device_id: u32,
        stage_event: Option<u64>,
        stage_deadline_ns: Option<u64>,
        epoch: u64,
    ) -> Result<u64, EngError> {
        let (model_digest, kind, layer) = (self.model_digest, self.kind, self.layer);
        let generation = self.next_generation;
        let LayerBlockMode::Indexed {
            block_to_slot,
            slots,
            ..
        } = &mut self.mode
        else {
            return Err(EngError::BadRequest(
                "cannot stage into a FullDirect layer".into(),
            ));
        };
        let Some(&existing) = block_to_slot.get(block as usize) else {
            return Err(EngError::BadRequest(format!(
                "block {block} out of range for layer {layer} (len {})",
                block_to_slot.len()
            )));
        };
        if existing >= 0 {
            return Err(EngError::BadRequest(format!(
                "block {block} is already resident at slot {existing}"
            )));
        }
        if slots
            .iter()
            .flatten()
            .any(|desc| desc.id.block == block && desc.is_owned())
        {
            return Err(EngError::BadRequest(format!(
                "block {block} is already occupied or staging in layer {layer}"
            )));
        }
        let slot_i32 = i32::try_from(slot)
            .map_err(|_| EngError::BadRequest(format!("slot {slot} exceeds i32")))?;
        let slot_u32 = slot_i32 as u32;
        let Some(entry) = slots.get_mut(slot) else {
            return Err(EngError::BadRequest(format!(
                "slot {slot} out of range for layer {layer} (capacity {})",
                slots.len()
            )));
        };
        if entry.is_some() {
            return Err(EngError::BadRequest(format!(
                "slot {slot} in layer {layer} is not free"
            )));
        }
        self.next_generation = self.next_generation.saturating_add(1);
        *entry = Some(BlockDescriptor {
            id: LogicalBlockId::new(model_digest, kind, layer, block),
            byte_len,
            backing: BlockBacking::DeviceSlot {
                device_id,
                slot: slot_u32,
                generation,
            },
            state: BlockSlotState::Staging,
            readers: 0,
            compute_readers: 0,
            copy_readers: 0,
            stage_event,
            stage_deadline_ns,
            last_access_epoch: epoch,
        });
        Ok(generation)
    }

    /// Completes the lowest `Staging` slot awaiting `event` (`Staging -> Ready`) and returns its
    /// slot index for a match.
    pub fn complete_stage_event(&mut self, event: u64) -> Option<usize> {
        let LayerBlockMode::Indexed { slots, .. } = &mut self.mode else {
            return None;
        };
        for (slot, entry) in slots.iter_mut().enumerate() {
            if let Some(desc) = entry.as_mut()
                && desc.state == BlockSlotState::Staging
                && desc.stage_event == Some(event)
            {
                desc.state = BlockSlotState::Ready;
                desc.stage_event = None;
                desc.stage_deadline_ns = None;
                return Some(slot);
            }
        }
        None
    }

    /// Transitions a specific `Staging` slot to `Ready` ahead of boundary publication.
    pub fn mark_staged_ready(&mut self, slot: usize) -> Result<(), EngError> {
        let LayerBlockMode::Indexed { slots, .. } = &mut self.mode else {
            return Err(EngError::BadRequest(
                "cannot mark ready in a FullDirect layer".into(),
            ));
        };
        let Some(Some(desc)) = slots.get_mut(slot) else {
            return Err(EngError::BadRequest(format!("slot {slot} is empty")));
        };
        if desc.state != BlockSlotState::Staging {
            return Err(EngError::BadRequest(format!(
                "slot {slot} is in state {:?}, expected Staging",
                desc.state
            )));
        }
        desc.state = BlockSlotState::Ready;
        desc.stage_event = None;
        desc.stage_deadline_ns = None;
        Ok(())
    }

    /// Cancels a `Staging` or `Ready` slot before publication (e.g. failed or aborted async DMA
    /// transfer), releasing the slot and returning its reserved byte size for accounting cleanup.
    pub fn abort_stage(&mut self, slot: usize) -> Result<u64, EngError> {
        let LayerBlockMode::Indexed { slots, .. } = &mut self.mode else {
            return Err(EngError::BadRequest(
                "cannot abort staging in a FullDirect layer".into(),
            ));
        };
        let Some(entry) = slots.get_mut(slot) else {
            return Err(EngError::BadRequest(format!("slot {slot} out of range")));
        };
        let Some(desc) = entry.as_ref() else {
            return Err(EngError::BadRequest(format!("slot {slot} is empty")));
        };
        if !matches!(desc.state, BlockSlotState::Staging | BlockSlotState::Ready) {
            return Err(EngError::BadRequest(format!(
                "slot {slot} is in state {:?}, expected Staging or Ready",
                desc.state
            )));
        }
        let bytes = desc.byte_len;
        *entry = None;
        Ok(bytes)
    }

    /// Publishes a previously `Staging` or `Ready` slot as `Resident` and exposes it in
    /// `block_to_slot`, incrementing its per-slot publication generation.
    pub fn publish_block(&mut self, slot: usize) -> Result<LogicalBlockId, EngError> {
        let LayerBlockMode::Indexed {
            block_to_slot,
            slots,
            slot_generations,
        } = &mut self.mode
        else {
            return Err(EngError::BadRequest(
                "cannot publish a slot in a FullDirect layer".into(),
            ));
        };
        let Some(Some(desc)) = slots.get_mut(slot) else {
            return Err(EngError::BadRequest(format!("slot {slot} is empty")));
        };
        if !matches!(desc.state, BlockSlotState::Staging | BlockSlotState::Ready) {
            return Err(EngError::BadRequest(format!(
                "slot {slot} is in state {:?}, expected Staging or Ready",
                desc.state
            )));
        }
        let block_idx = desc.id.block as usize;
        if block_to_slot.get(block_idx).copied().unwrap_or(-1) >= 0 {
            return Err(EngError::BadRequest(format!(
                "block {} is already published",
                desc.id.block
            )));
        }
        let slot_i32 = i32::try_from(slot)
            .map_err(|_| EngError::BadRequest(format!("slot {slot} exceeds i32")))?;
        desc.state = BlockSlotState::Resident;
        desc.stage_event = None;
        desc.stage_deadline_ns = None;
        slot_generations[slot] = slot_generations[slot].saturating_add(1);
        block_to_slot[block_idx] = slot_i32;
        Ok(desc.id)
    }

    /// Publishes every `Ready` slot in deterministic slot order (token-boundary publication),
    /// returning `(LogicalBlockId, slot, slot_publish_generation)` rows.
    pub fn publish_ready_blocks(&mut self) -> Vec<(LogicalBlockId, usize, u64)> {
        let LayerBlockMode::Indexed {
            block_to_slot,
            slots,
            slot_generations,
        } = &mut self.mode
        else {
            return Vec::new();
        };
        let mut published = Vec::new();
        for (slot, entry) in slots.iter_mut().enumerate() {
            let Some(desc) = entry.as_mut() else {
                continue;
            };
            if desc.state != BlockSlotState::Ready {
                continue;
            }
            let block_idx = desc.id.block as usize;
            if block_idx >= block_to_slot.len() || block_to_slot[block_idx] >= 0 {
                continue;
            }
            let Ok(slot_i32) = i32::try_from(slot) else {
                continue;
            };
            desc.state = BlockSlotState::Resident;
            desc.stage_event = None;
            desc.stage_deadline_ns = None;
            slot_generations[slot] = slot_generations[slot].saturating_add(1);
            block_to_slot[block_idx] = slot_i32;
            published.push((desc.id, slot, slot_generations[slot]));
        }
        published
    }

    /// Poisons every `Staging` slot whose deadline lies strictly before `now_ns`, returning the
    /// poisoned slot indices in deterministic slot order.
    pub fn expire_staging(&mut self, now_ns: u64) -> Vec<usize> {
        let LayerBlockMode::Indexed { slots, .. } = &mut self.mode else {
            return Vec::new();
        };
        let mut poisoned = Vec::new();
        for (slot, entry) in slots.iter_mut().enumerate() {
            if let Some(desc) = entry.as_mut()
                && desc.state == BlockSlotState::Staging
                && desc.stage_deadline_ns.is_some_and(|d| d < now_ns)
            {
                desc.state = BlockSlotState::Poisoned;
                desc.stage_event = None;
                desc.stage_deadline_ns = None;
                poisoned.push(slot);
            }
        }
        poisoned
    }

    /// Fail-closed poisons an occupied slot (e.g. after a torn partial-upload or DMA failure). For
    /// a slot that was `Resident`, the function unmaps it from `block_to_slot`, so readers never
    /// observe torn data.
    pub fn poison_slot(&mut self, slot: usize) -> Result<u64, EngError> {
        let LayerBlockMode::Indexed {
            block_to_slot,
            slots,
            ..
        } = &mut self.mode
        else {
            return Err(EngError::BadRequest(
                "cannot poison a slot in a FullDirect layer".into(),
            ));
        };
        let Some(Some(desc)) = slots.get_mut(slot) else {
            return Err(EngError::BadRequest(format!("slot {slot} is empty")));
        };
        if desc.state == BlockSlotState::Poisoned {
            return Err(EngError::BadRequest(format!(
                "slot {slot} is already Poisoned"
            )));
        }
        if desc.readers > 0 {
            return Err(EngError::BadRequest(format!(
                "cannot poison slot {slot} while {} active readers remain",
                desc.readers
            )));
        }
        if desc.state == BlockSlotState::Resident
            && let Some(mapped) = block_to_slot.get_mut(desc.id.block as usize)
            && *mapped == slot as i32
        {
            *mapped = -1;
        }
        desc.state = BlockSlotState::Poisoned;
        desc.stage_event = None;
        desc.stage_deadline_ns = None;
        Ok(desc.byte_len)
    }

    /// Poisons a sequence of indexed slots (best-effort fail-closed error path).
    pub fn poison_slots(&mut self, slots: impl IntoIterator<Item = usize>) {
        for slot in slots {
            let _ = self.poison_slot(slot);
        }
    }

    /// Explicitly frees a `Poisoned` slot and returns its reclaimed byte size.
    pub fn reclaim_poisoned(&mut self, slot: usize) -> Result<u64, EngError> {
        let LayerBlockMode::Indexed { slots, .. } = &mut self.mode else {
            return Err(EngError::BadRequest(
                "cannot reclaim a poisoned slot in a FullDirect layer".into(),
            ));
        };
        let Some(entry) = slots.get_mut(slot) else {
            return Err(EngError::BadRequest(format!("slot {slot} out of range")));
        };
        let Some(desc) = entry.as_ref() else {
            return Err(EngError::BadRequest(format!("slot {slot} is empty")));
        };
        if desc.state != BlockSlotState::Poisoned {
            return Err(EngError::BadRequest(format!(
                "slot {slot} is in state {:?}, expected Poisoned",
                desc.state
            )));
        }
        let bytes = desc.byte_len;
        *entry = None;
        Ok(bytes)
    }

    /// Convenience `Compute` reader acquisition by block id for callers that do not concurrently
    /// call [`Self::unpublish_block`]. Callers that retire published slots into `Draining` must
    /// use slot-addressed [`Self::acquire_slot_reader`] / [`Self::release_slot_reader`].
    pub fn acquire_reader(&mut self, block: u32, epoch: u64) -> Result<u32, EngError> {
        match &self.mode {
            LayerBlockMode::FullDirect { block_count, .. } => {
                if block >= *block_count {
                    return Err(EngError::BadRequest(format!(
                        "block {block} out of range for FullDirect count {block_count}"
                    )));
                }
                Ok(0)
            }
            LayerBlockMode::Indexed { .. } => {
                let slot = self.slot_of(block).ok_or_else(|| {
                    EngError::BadRequest(format!("block {block} is not resident"))
                })?;
                self.acquire_slot_reader(slot, BlockReaderKind::Compute, epoch)
            }
        }
    }

    /// Convenience `Compute` reader release matching [`Self::acquire_reader`]. Callers that retire
    /// published slots into `Draining` must use slot-addressed [`Self::release_slot_reader`].
    pub fn release_reader(&mut self, block: u32) -> Result<u32, EngError> {
        match &self.mode {
            LayerBlockMode::FullDirect { block_count, .. } => {
                if block >= *block_count {
                    return Err(EngError::BadRequest(format!(
                        "block {block} out of range for FullDirect count {block_count}"
                    )));
                }
                Ok(0)
            }
            LayerBlockMode::Indexed { .. } => {
                let slot = self.slot_of(block).ok_or_else(|| {
                    EngError::BadRequest(format!("block {block} is not resident"))
                })?;
                let (remaining, _) = self.release_slot_reader(slot, BlockReaderKind::Compute)?;
                Ok(remaining)
            }
        }
    }

    /// Acquires a typed reader (`Compute` or `CopySource`) on a `Resident` slot.
    pub fn acquire_slot_reader(
        &mut self,
        slot: usize,
        kind: BlockReaderKind,
        epoch: u64,
    ) -> Result<u32, EngError> {
        let LayerBlockMode::Indexed { slots, .. } = &mut self.mode else {
            return Err(EngError::BadRequest(
                "cannot acquire indexed slot reader on FullDirect layer".into(),
            ));
        };
        let entry = slots
            .get_mut(slot)
            .ok_or_else(|| EngError::BadRequest(format!("slot {slot} out of range")))?;
        let Some(desc) = entry.as_mut() else {
            return Err(EngError::BadRequest(format!("slot {slot} is Free")));
        };
        if desc.state != BlockSlotState::Resident {
            return Err(EngError::BadRequest(format!(
                "slot {slot} is not Resident ({:?})",
                desc.state
            )));
        }
        let next_total = desc
            .readers
            .checked_add(1)
            .ok_or_else(|| EngError::BadRequest(format!("slot {slot} reader count overflow")))?;
        match kind {
            BlockReaderKind::Compute => desc.compute_readers += 1,
            BlockReaderKind::CopySource => desc.copy_readers += 1,
        }
        desc.readers = next_total;
        desc.last_access_epoch = desc.last_access_epoch.max(epoch);
        Ok(desc.readers)
    }

    /// Releases a typed reader on a `Resident` or `Draining` slot. After the last reader leaves a
    /// `Draining` slot, the slot transitions to `Free` immediately and returns its reclaimed bytes.
    pub fn release_slot_reader(
        &mut self,
        slot: usize,
        kind: BlockReaderKind,
    ) -> Result<(u32, Option<u64>), EngError> {
        let LayerBlockMode::Indexed { slots, .. } = &mut self.mode else {
            return Err(EngError::BadRequest(
                "cannot release indexed slot reader on FullDirect layer".into(),
            ));
        };
        let entry = slots
            .get_mut(slot)
            .ok_or_else(|| EngError::BadRequest(format!("slot {slot} out of range")))?;
        let Some(desc) = entry.as_mut() else {
            return Err(EngError::BadRequest(format!("slot {slot} is Free")));
        };
        if !matches!(
            desc.state,
            BlockSlotState::Resident | BlockSlotState::Draining
        ) {
            return Err(EngError::BadRequest(format!(
                "slot {slot} is not Resident or Draining ({:?})",
                desc.state
            )));
        }
        let counter = match kind {
            BlockReaderKind::Compute => &mut desc.compute_readers,
            BlockReaderKind::CopySource => &mut desc.copy_readers,
        };
        if *counter == 0 {
            return Err(EngError::BadRequest(format!(
                "slot {slot} {kind:?} reader release underflow"
            )));
        }
        *counter -= 1;
        desc.readers = desc.compute_readers + desc.copy_readers;
        if desc.state == BlockSlotState::Draining && desc.readers == 0 {
            let reclaimed = desc.byte_len;
            *entry = None;
            return Ok((0, Some(reclaimed)));
        }
        Ok((desc.readers, None))
    }

    /// Total active compute + copy-source reader leases currently pinned on resident or draining
    /// slots of this layer (`0` on `FullDirect` layers).
    pub fn total_active_readers(&self) -> u32 {
        match &self.mode {
            LayerBlockMode::FullDirect { .. } => 0,
            LayerBlockMode::Indexed { slots, .. } => slots
                .iter()
                .flatten()
                .fold(0u32, |acc, d| acc.saturating_add(d.readers)),
        }
    }

    /// Unpublishes a `Resident` block immediately (so stale lookups miss at once). With active
    /// readers remaining, the slot enters `Draining` and stays accounted until the last reader
    /// calls [`Self::release_slot_reader`]. With zero readers remaining, the slot frees immediately
    /// and returns `Some(reclaimed_bytes)`.
    pub fn unpublish_block(&mut self, block: u32) -> Result<(usize, Option<u64>), EngError> {
        let LayerBlockMode::Indexed {
            block_to_slot,
            slots,
            ..
        } = &mut self.mode
        else {
            return Err(EngError::BadRequest(
                "cannot unpublish a single block from a FullDirect layer".into(),
            ));
        };
        let slot = block_to_slot
            .get(block as usize)
            .and_then(|&s| usize::try_from(s).ok())
            .ok_or_else(|| EngError::BadRequest(format!("block {block} is not published")))?;
        let entry = &mut slots[slot];
        let Some(desc) = entry.as_mut() else {
            return Err(EngError::BadRequest(format!(
                "slot {slot} missing descriptor"
            )));
        };
        if desc.state != BlockSlotState::Resident {
            return Err(EngError::BadRequest(format!(
                "block {block} is not published ({:?})",
                desc.state
            )));
        }
        block_to_slot[block as usize] = -1;
        if desc.readers == 0 {
            let reclaimed = desc.byte_len;
            *entry = None;
            Ok((slot, Some(reclaimed)))
        } else {
            desc.state = BlockSlotState::Draining;
            Ok((slot, None))
        }
    }

    /// Replaces `evict_block` in place with `promote_block` inside the exact same physical slot,
    /// returning `(slot, new_generation, signed_byte_delta)` for authoritative accounting.
    pub fn migrate_block_in_place(
        &mut self,
        evict_block: u32,
        promote_block: u32,
        promote_byte_len: u64,
        device_id: u32,
        epoch: u64,
    ) -> Result<(usize, u64, i64), EngError> {
        let (model_digest, kind, layer) = (self.model_digest, self.kind, self.layer);
        let generation = self.next_generation;
        let LayerBlockMode::Indexed {
            block_to_slot,
            slots,
            slot_generations,
        } = &mut self.mode
        else {
            return Err(EngError::BadRequest(
                "cannot in-place migrate inside a FullDirect layer".into(),
            ));
        };
        if evict_block == promote_block {
            return Err(EngError::BadRequest(
                "evict_block and promote_block must differ".into(),
            ));
        }
        let slot = block_to_slot
            .get(evict_block as usize)
            .and_then(|&s| usize::try_from(s).ok())
            .ok_or_else(|| {
                EngError::BadRequest(format!("evict_block {evict_block} is not resident"))
            })?;
        let Some(&promote_cur) = block_to_slot.get(promote_block as usize) else {
            return Err(EngError::BadRequest(format!(
                "promote_block {promote_block} out of range"
            )));
        };
        if promote_cur >= 0 {
            return Err(EngError::BadRequest(format!(
                "promote_block {promote_block} is already resident at slot {promote_cur}"
            )));
        }
        if slots
            .iter()
            .flatten()
            .any(|desc| desc.id.block == promote_block && desc.is_owned())
        {
            return Err(EngError::BadRequest(format!(
                "promote_block {promote_block} is already occupied or staging"
            )));
        }
        let slot_i32 = i32::try_from(slot)
            .map_err(|_| EngError::BadRequest(format!("slot {slot} exceeds i32")))?;
        let slot_u32 = slot_i32 as u32;
        let old = slots[slot]
            .as_ref()
            .ok_or_else(|| EngError::BadRequest(format!("slot {slot} missing descriptor")))?;
        if !old.is_evictable() {
            return Err(EngError::BadRequest(format!(
                "evict_block {evict_block} is not evictable (state={:?}, readers={})",
                old.state, old.readers
            )));
        }
        let delta_bytes = (promote_byte_len as i128 - old.byte_len as i128)
            .clamp(i64::MIN as i128, i64::MAX as i128) as i64;
        self.next_generation = self.next_generation.saturating_add(1);
        slot_generations[slot] = slot_generations[slot].saturating_add(1);
        block_to_slot[evict_block as usize] = -1;
        block_to_slot[promote_block as usize] = slot_i32;
        slots[slot] = Some(BlockDescriptor {
            id: LogicalBlockId::new(model_digest, kind, layer, promote_block),
            byte_len: promote_byte_len,
            backing: BlockBacking::DeviceSlot {
                device_id,
                slot: slot_u32,
                generation,
            },
            state: BlockSlotState::Resident,
            readers: 0,
            compute_readers: 0,
            copy_readers: 0,
            stage_event: None,
            stage_deadline_ns: None,
            last_access_epoch: epoch,
        });
        Ok((slot, generation, delta_bytes))
    }

    /// Atomically applies a batch of `(slot, outgoing_block, incoming_block)` slot replacements
    /// (e.g. a cache miss pass). On any validation error, `self` stays completely unchanged.
    pub fn apply_slot_moves(
        &mut self,
        moves: &[(usize, u32, u32)],
        block_byte_len: u64,
        device_id: u32,
        epoch: u64,
    ) -> Result<i64, EngError> {
        self.apply_slot_moves_iter(moves.iter().copied(), block_byte_len, device_id, epoch)
    }

    /// Iterator variant of [`Self::apply_slot_moves`] avoiding intermediate `Vec` allocation.
    pub fn apply_slot_moves_iter(
        &mut self,
        moves: impl IntoIterator<Item = (usize, u32, u32)>,
        block_byte_len: u64,
        device_id: u32,
        epoch: u64,
    ) -> Result<i64, EngError> {
        let mut iter = moves.into_iter().peekable();
        if iter.peek().is_none() {
            return Ok(0);
        }
        let mut candidate = self.clone();
        let mut total_delta: i128 = 0;
        for (expected_slot, outgoing, incoming) in iter {
            let (actual_slot, _, delta) = candidate.migrate_block_in_place(
                outgoing,
                incoming,
                block_byte_len,
                device_id,
                epoch,
            )?;
            if actual_slot != expected_slot {
                return Err(EngError::BadRequest(format!(
                    "slot mismatch for outgoing block {outgoing}: expected slot {expected_slot}, found {actual_slot}"
                )));
            }
            total_delta += i128::from(delta);
        }
        *self = candidate;
        Ok(total_delta.clamp(i64::MIN as i128, i64::MAX as i128) as i64)
    }

    /// Clones `self` and applies non-empty `moves` atomically. The function returns `Ok(None)` for
    /// empty `moves` without allocating a clone.
    pub fn clone_with_slot_moves(
        &self,
        moves: impl IntoIterator<Item = (usize, u32, u32)>,
        block_byte_len: u64,
        device_id: u32,
        epoch: u64,
    ) -> Result<Option<Self>, EngError> {
        let mut iter = moves.into_iter().peekable();
        if iter.peek().is_none() {
            return Ok(None);
        }
        let mut next = self.clone();
        next.apply_slot_moves_iter(iter, block_byte_len, device_id, epoch)?;
        Ok(Some(next))
    }

    /// Evicts a single unpinned resident block, freeing its slot and returning reclaimed bytes.
    pub fn evict_block(&mut self, block: u32) -> Result<u64, EngError> {
        let LayerBlockMode::Indexed {
            block_to_slot,
            slots,
            ..
        } = &mut self.mode
        else {
            return Err(EngError::BadRequest(
                "cannot evict a single block from a FullDirect layer".into(),
            ));
        };
        let slot = block_to_slot
            .get(block as usize)
            .and_then(|&s| usize::try_from(s).ok())
            .ok_or_else(|| EngError::BadRequest(format!("block {block} is not resident")))?;
        let old = slots[slot]
            .as_ref()
            .ok_or_else(|| EngError::BadRequest(format!("slot {slot} missing descriptor")))?;
        if !old.is_evictable() {
            return Err(EngError::BadRequest(format!(
                "block {block} cannot be evicted while pinned (state={:?}, readers={})",
                old.state, old.readers
            )));
        }
        let reclaimed = old.byte_len;
        block_to_slot[block as usize] = -1;
        slots[slot] = None;
        Ok(reclaimed)
    }

    /// Lists unpinned resident blocks eligible for pressure-aware reclamation, sorted oldest-used
    /// first (`(id, slot, byte_len)`).
    pub fn reclaimable_blocks(
        &self,
        max_last_access_epoch: u64,
    ) -> Vec<(LogicalBlockId, usize, u64)> {
        let LayerBlockMode::Indexed { slots, .. } = &self.mode else {
            return Vec::new();
        };
        let mut out: Vec<(u64, LogicalBlockId, usize, u64)> = slots
            .iter()
            .enumerate()
            .filter_map(|(slot, entry)| {
                let desc = entry.as_ref()?;
                if desc.is_evictable() && desc.last_access_epoch <= max_last_access_epoch {
                    Some((desc.last_access_epoch, desc.id, slot, desc.byte_len))
                } else {
                    None
                }
            })
            .collect();
        out.sort_by_key(|&(epoch, id, slot, _)| (epoch, id.block, slot));
        out.into_iter()
            .map(|(_, id, slot, bytes)| (id, slot, bytes))
            .collect()
    }

    /// Authoritative physical bytes currently occupied by all non-`Free` slots (`Resident`,
    /// `Staging`, `Ready`, `Draining`, and `Poisoned`) until explicitly evicted or reclaimed.
    pub fn occupied_slot_bytes(&self) -> u64 {
        let snap = self.occupancy_snapshot();
        snap.resident_bytes
            .saturating_add(snap.staging_bytes)
            .saturating_add(snap.draining_bytes)
            .saturating_add(snap.poisoned_bytes)
    }

    /// Pure read-only occupancy summary breaking out resident, staging/ready, draining, poisoned,
    /// pinned-live, reclaimable, and transient peak bytes for authoritative accounting.
    ///
    /// For `FullDirect` layers, reports exact `full_direct_bytes` (or derives physical backing
    /// bytes from `block_count * aligned_backing_bytes` with `granularity` set).
    pub fn occupancy_snapshot(&self) -> LayerOccupancySnapshot {
        let LayerBlockMode::Indexed { slots, .. } = &self.mode else {
            let LayerBlockMode::FullDirect { block_count, .. } = self.mode else {
                unreachable!()
            };
            let resident_bytes = if self.full_direct_bytes > 0 {
                self.full_direct_bytes
            } else {
                self.granularity.map_or(0, |g| {
                    u64::from(block_count)
                        .saturating_mul(g.aligned_backing_bytes(g.logical_block_bytes))
                })
            };
            return LayerOccupancySnapshot {
                resident_bytes,
                resident_blocks: block_count as usize,
                reclaimable_bytes: resident_bytes,
                ..LayerOccupancySnapshot::default()
            };
        };
        let mut snap = LayerOccupancySnapshot::default();
        for desc in slots.iter().flatten() {
            match desc.state {
                BlockSlotState::Free => {}
                BlockSlotState::Staging | BlockSlotState::Ready => {
                    snap.staging_bytes = snap.staging_bytes.saturating_add(desc.byte_len);
                    snap.staging_blocks += 1;
                }
                BlockSlotState::Resident => {
                    snap.resident_bytes = snap.resident_bytes.saturating_add(desc.byte_len);
                    snap.resident_blocks += 1;
                    if desc.readers > 0 {
                        snap.pinned_live_bytes =
                            snap.pinned_live_bytes.saturating_add(desc.byte_len);
                    } else {
                        snap.reclaimable_bytes =
                            snap.reclaimable_bytes.saturating_add(desc.byte_len);
                    }
                }
                BlockSlotState::Draining => {
                    snap.draining_bytes = snap.draining_bytes.saturating_add(desc.byte_len);
                    snap.draining_blocks += 1;
                    if desc.readers > 0 {
                        snap.pinned_live_bytes =
                            snap.pinned_live_bytes.saturating_add(desc.byte_len);
                    }
                }
                BlockSlotState::Poisoned => {
                    snap.poisoned_bytes = snap.poisoned_bytes.saturating_add(desc.byte_len);
                    snap.poisoned_blocks += 1;
                }
            }
        }
        snap.temporary_peak_bytes = snap.staging_bytes.saturating_add(snap.draining_bytes);
        snap
    }

    /// Validates structural and partition invariants of this layer's block table.
    pub fn check_invariants(&self) -> Result<(), String> {
        let LayerBlockMode::Indexed {
            block_to_slot,
            slots,
            slot_generations,
        } = &self.mode
        else {
            return Ok(());
        };
        if slots.len() != slot_generations.len() {
            return Err(format!(
                "layer {} slot_generations len {} != slots len {}",
                self.layer,
                slot_generations.len(),
                slots.len()
            ));
        }
        let mut owned_seen = vec![false; block_to_slot.len()];
        for (slot, entry) in slots.iter().enumerate() {
            let Some(desc) = entry else {
                continue;
            };
            check_slot_descriptor_invariants(
                self.layer,
                slot,
                desc,
                block_to_slot,
                &mut owned_seen,
            )?;
        }
        check_block_to_slot_invariants(self.layer, block_to_slot, slots)
    }
}

/// Validates slot state, reader counts, and staging fields on one occupied descriptor.
fn check_slot_state_invariants(place: &str, desc: &BlockDescriptor) -> Result<(), String> {
    if desc.state == BlockSlotState::Free {
        return Err(format!("{place} has a Free descriptor"));
    }
    if desc.readers != desc.compute_readers.saturating_add(desc.copy_readers) {
        return Err(format!("{place} reader total disagrees with typed counts"));
    }
    if desc.readers > 0
        && !matches!(
            desc.state,
            BlockSlotState::Resident | BlockSlotState::Draining
        )
    {
        return Err(format!("{place} holds readers in non-readable state"));
    }
    if desc.state == BlockSlotState::Draining && desc.readers == 0 {
        return Err(format!("{place} is Draining with zero readers"));
    }
    if desc.state != BlockSlotState::Staging
        && (desc.stage_event.is_some() || desc.stage_deadline_ns.is_some())
    {
        return Err(format!("{place} keeps a staging event/deadline"));
    }
    Ok(())
}

/// Validates one occupied slot descriptor and its ownership mapping.
fn check_slot_descriptor_invariants(
    layer: u32,
    slot: usize,
    desc: &BlockDescriptor,
    block_to_slot: &[i32],
    owned_seen: &mut [bool],
) -> Result<(), String> {
    let place = format!("layer {layer} slot {slot} ({:?})", desc.state);
    check_slot_state_invariants(&place, desc)?;
    let block_idx = desc.id.block as usize;
    if block_idx >= block_to_slot.len() {
        return Err(format!("{place} block {} out of range", desc.id.block));
    }
    if desc.is_owned() {
        if std::mem::replace(&mut owned_seen[block_idx], true) {
            return Err(format!("{place} duplicates owned block {}", desc.id.block));
        }
        if desc.state == BlockSlotState::Resident && block_to_slot[block_idx] != slot as i32 {
            return Err(format!("{place} missing from block_to_slot"));
        }
        if desc.state != BlockSlotState::Resident && block_to_slot[block_idx] == slot as i32 {
            return Err(format!("{place} exposed in block_to_slot before Resident"));
        }
    } else if block_to_slot[block_idx] == slot as i32 {
        return Err(format!("{place} leaked into block_to_slot"));
    }
    Ok(())
}

/// Validates every non-negative reverse mapping entry in `block_to_slot`.
fn check_block_to_slot_invariants(
    layer: u32,
    block_to_slot: &[i32],
    slots: &[Option<BlockDescriptor>],
) -> Result<(), String> {
    for (block, &mapped) in block_to_slot.iter().enumerate() {
        if mapped < 0 {
            continue;
        }
        let slot = mapped as usize;
        let Some(Some(desc)) = slots.get(slot) else {
            return Err(format!(
                "layer {layer} block {block} maps to empty/invalid slot {slot}"
            ));
        };
        if desc.state != BlockSlotState::Resident || desc.id.block as usize != block {
            return Err(format!(
                "layer {layer} block {block} is a stale block_to_slot entry"
            ));
        }
    }
    Ok(())
}

/// The persistent home of an expert, not a temporary streaming bank.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Placement {
    Gpu,
    Cpu,
    /// The read-only mapped tail, fetched on demand.
    Nvme,
}

/// How the picks of one layer split between the device and the host.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Coverage {
    /// Every pick is device-resident (also the answer for an empty selection).
    Device,
    /// No pick is device-resident: the whole layer call belongs to the CPU kernel.
    Host,
    /// Some picks are resident and some are cold. A per-expert hot set produces this.
    Mixed,
}

/// The single persistent placement map, keyed by layer and expert.
///
/// Legacy dispatch uses [`Self::coverage`] for GPU versus host. Streaming uses
/// [`Self::placement`] to leave CPU-owned experts in place. Temporary GPU banks do not change an
/// expert's persistent assignment.
#[derive(Debug, Default)]
pub struct Residency {
    layers: BTreeMap<u32, Vec<Placement>>,
}

impl Residency {
    /// Classifies a source-validated id. Unassigned experts belong to the mapped tail.
    pub fn placement(&self, id: ExpertId) -> Placement {
        self.layers
            .get(&id.layer)
            .and_then(|placements| placements.get(id.expert as usize))
            .copied()
            .unwrap_or(Placement::Nvme)
    }

    /// Records placement after the caller has moved the weights and released the old tier.
    pub fn set_placement(
        &mut self,
        id: ExpertId,
        experts: u32,
        placement: Placement,
    ) -> Result<(), EngError> {
        if experts == 0 || id.expert >= experts {
            return Err(EngError::BadRequest(format!(
                "expert {} is outside layer {} count {experts}",
                id.expert, id.layer
            )));
        }
        let placements = self
            .layers
            .entry(id.layer)
            .or_insert_with(|| vec![Placement::Nvme; experts as usize]);
        if placements.len() != experts as usize {
            return Err(EngError::BadRequest(format!(
                "layer {} has {} experts, not {experts}",
                id.layer,
                placements.len()
            )));
        }
        placements[id.expert as usize] = placement;
        Ok(())
    }

    pub fn mark_expert(&mut self, layer: u32, expert: u32, experts: u32) {
        let flags = self
            .layers
            .entry(layer)
            .or_insert_with(|| vec![Placement::Nvme; experts as usize]);
        if let Some(flag) = flags.get_mut(expert as usize) {
            *flag = Placement::Gpu;
        }
    }

    /// Marks every expert of `layer` as non-resident (`Placement::Nvme`) after the caller frees
    /// its device buffers.
    pub fn evict_layer(&mut self, layer: u32) {
        self.layers.remove(&layer);
    }

    pub fn coverage(&self, layer: u32, picks: &[u32]) -> Coverage {
        let resident = |expert: u32| self.placement(ExpertId { layer, expert }) == Placement::Gpu;
        let hot = picks.iter().filter(|&&expert| resident(expert)).count();
        match hot {
            _ if hot == picks.len() => Coverage::Device,
            0 => Coverage::Host,
            _ => Coverage::Mixed,
        }
    }

    /// Whether any expert of the layer is cold, so the CPU kernel needs the layer mapped.
    pub fn has_cold(&self, layer: u32) -> bool {
        self.layers
            .get(&layer)
            .is_none_or(|flags| flags.iter().any(|&placement| placement != Placement::Gpu))
    }

    /// Sizes disposable streaming banks from current assignments. Streams only
    /// mapped experts. GPU and CPU owners do not need a copy.
    #[cfg(any(test, all(feature = "native-cuda", target_os = "linux")))]
    pub(crate) fn stream_cache_slots(
        &self,
        budget: u64,
        layers: impl IntoIterator<Item = (u32, u64, usize)>,
    ) -> Vec<usize> {
        let layout = layers.into_iter().map(|(layer, bytes, experts)| {
            let owned = self.layers.get(&layer).map_or(0, |flags| {
                flags
                    .iter()
                    .take(experts)
                    .filter(|&&p| p != Placement::Nvme)
                    .count()
            });
            (bytes, experts - owned)
        });
        super::expert_cache_slots(budget, layout).0
    }

    /// Match the complete live plan, including empty slots. An unchanged
    /// slot count alone cannot rule out a change in expert ownership.
    /// Rejects duplicate layer entries in `expected`. Callers must ensure
    /// slot expert IDs are within layer bounds and bank byte geometry matches
    /// the plan (immutable after bank allocation).
    #[cfg(any(test, all(feature = "native-cuda", target_os = "linux")))]
    pub(crate) fn matches_stream_cache<I: ExactSizeIterator<Item = Option<u32>>>(
        &self,
        expected: impl IntoIterator<Item = (u32, usize)>,
        banks: impl IntoIterator<Item = (u32, I)>,
    ) -> bool {
        let mut seen = std::collections::BTreeSet::new();
        let mut required = std::collections::BTreeMap::new();
        for (layer, slots) in expected {
            if !seen.insert(layer) {
                return false;
            }
            if slots != 0 {
                required.insert(layer, slots);
            }
        }
        if required.is_empty() {
            return false;
        }
        for (layer, slots) in banks {
            if required.remove(&layer) != Some(slots.len())
                || slots
                    .flatten()
                    .any(|expert| self.placement(ExpertId { layer, expert }) != Placement::Nvme)
            {
                return false;
            }
        }
        required.is_empty()
    }

    pub fn full_layers(&self) -> Vec<u32> {
        self.layers
            .iter()
            .filter(|(_, flags)| flags.iter().all(|&placement| placement == Placement::Gpu))
            .map(|(layer, _)| *layer)
            .collect()
    }

    pub fn resident_experts(&self) -> usize {
        self.layers
            .values()
            .map(|flags| {
                flags
                    .iter()
                    .filter(|&&placement| placement == Placement::Gpu)
                    .count()
            })
            .sum()
    }

    /// Maps an expert's persistent assignment into the shared [`BlockBacking`] descriptor.
    pub fn block_backing(&self, id: ExpertId, device_id: u32) -> BlockBacking {
        BlockBacking::from_placement(self.placement(id), device_id)
    }

    /// Records a block-level backing transition onto the persistent placement map.
    pub fn apply_block_backing(
        &mut self,
        id: ExpertId,
        experts: u32,
        backing: BlockBacking,
    ) -> Result<(), EngError> {
        self.set_placement(id, experts, backing.to_placement())
    }

    /// Synchronizes one layer's persistent expert placement map directly from a [`LayerBlockTable`].
    pub fn sync_layer_from_table(&mut self, table: &LayerBlockTable) -> Result<(), EngError> {
        let layer = table.layer;
        self.evict_layer(layer);
        match &table.mode {
            LayerBlockMode::FullDirect {
                block_count,
                device_id,
            } => {
                let backing = BlockBacking::DeviceDirect {
                    device_id: *device_id,
                };
                for expert in 0..*block_count {
                    self.apply_block_backing(ExpertId { layer, expert }, *block_count, backing)?;
                }
            }
            LayerBlockMode::Indexed {
                block_to_slot,
                slots,
                ..
            } => {
                let experts = u32::try_from(block_to_slot.len()).map_err(|_| {
                    EngError::BadRequest(format!(
                        "layer {layer} block count {} overflows u32",
                        block_to_slot.len()
                    ))
                })?;
                for desc in slots.iter().flatten() {
                    if desc.state == BlockSlotState::Resident {
                        self.apply_block_backing(
                            ExpertId {
                                layer,
                                expert: desc.id.block,
                            },
                            experts,
                            desc.backing,
                        )?;
                    }
                }
            }
        }
        Ok(())
    }

    /// Records an in-place slot swap (evicted expert -> `LocalNvme`, promoted expert -> `DeviceSlot`).
    #[allow(clippy::too_many_arguments)]
    pub fn apply_swap_backings(
        &mut self,
        layer: u32,
        experts: u32,
        evict_expert: u32,
        promote_expert: u32,
        slot: u32,
        generation: u64,
        device_id: u32,
    ) -> Result<(), EngError> {
        self.apply_block_backing(
            ExpertId {
                layer,
                expert: evict_expert,
            },
            experts,
            BlockBacking::LocalNvme,
        )?;
        self.apply_block_backing(
            ExpertId {
                layer,
                expert: promote_expert,
            },
            experts,
            BlockBacking::DeviceSlot {
                device_id,
                slot,
                generation,
            },
        )
    }
}

/// Sums occupancy snapshots across a collection of per-layer block tables (`FullDirect` + `Indexed`).
pub fn sum_occupancy_snapshots<'a>(
    tables: impl IntoIterator<Item = &'a LayerBlockTable>,
) -> LayerOccupancySnapshot {
    tables
        .into_iter()
        .fold(LayerOccupancySnapshot::default(), |acc, t| {
            acc.saturating_add(t.occupancy_snapshot())
        })
}

/// Sums occupancy snapshots across only `Indexed` (compacted/cached) layer block tables.
pub fn sum_indexed_occupancy_snapshots<'a>(
    tables: impl IntoIterator<Item = &'a LayerBlockTable>,
) -> LayerOccupancySnapshot {
    tables
        .into_iter()
        .filter(|t| !t.is_full_direct())
        .fold(LayerOccupancySnapshot::default(), |acc, t| {
            acc.saturating_add(t.occupancy_snapshot())
        })
}

/// Publishes every `Ready` slot across `tables` in layer and slot order, returning
/// `(layer, block_id, slot, generation)`.
pub fn publish_all_ready(tables: &mut [LayerBlockTable]) -> Vec<(usize, u16, usize, u64)> {
    let mut published = Vec::new();
    for (layer, table) in tables.iter_mut().enumerate() {
        for (id, slot, generation) in table.publish_ready_blocks() {
            published.push((layer, id.block as u16, slot, generation));
        }
    }
    published
}

/// Expires every timed-out `Staging` slot across `tables` in layer and slot order.
pub fn expire_all_staging(tables: &mut [LayerBlockTable], now_ns: u64) -> Vec<(usize, usize)> {
    let mut poisoned = Vec::new();
    for (layer, table) in tables.iter_mut().enumerate() {
        for slot in table.expire_staging(now_ns) {
            poisoned.push((layer, slot));
        }
    }
    poisoned
}

/// Validates partition and staging-event invariants across every table in `tables`.
pub fn check_all_invariants(
    tables: &[LayerBlockTable],
    slots_per_layer: usize,
) -> Result<(), String> {
    for (layer, table) in tables.iter().enumerate() {
        table.check_invariants()?;
        for slot in 0..slots_per_layer {
            if let Some(desc) = table.slot_descriptor(slot)
                && desc.state == BlockSlotState::Staging
                && (desc.stage_event.is_none() || desc.stage_deadline_ns.is_none())
            {
                return Err(format!(
                    "layer {layer} slot {slot} (Filling) lost its fill event"
                ));
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod replacement_properties;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::EngError;
    use crate::expert_tier::{ExpertId, Placement};

    #[test]
    fn stream_cache_follows_promotion_compaction_and_eviction() {
        let slots = |map: &Residency| map.stream_cache_slots(12, [(6, 3, 3), (0, 2, 4)]);
        let mut map = Residency::default();
        assert_eq!(slots(&map), [2, 3]);
        let banks = || [(6, [Some(0), None].into_iter())];
        assert!(map.matches_stream_cache([(6, 2), (0, 0)], banks()));
        for layout in [
            vec![],
            vec![(6, 1)],
            vec![(6, 2), (0, 1)],
            vec![(0, 2)],
            vec![(6, 2), (6, 2)],
            vec![(6, 0), (6, 2)],
        ] {
            assert!(!map.matches_stream_cache(layout, banks()));
        }
        for expert in 0..3 {
            map.mark_expert(6, expert, 3);
        }
        assert_eq!(slots(&map), [0, 4]);
        assert!(!map.matches_stream_cache([(6, 2)], banks()));
        map.mark_expert(0, 0, 4);
        map.set_placement(
            ExpertId {
                layer: 0,
                expert: 1,
            },
            4,
            Placement::Cpu,
        )
        .unwrap();
        assert_eq!(slots(&map), [0, 2]);
        map.evict_layer(6);
        assert_eq!(slots(&map), [2, 2]);
        map.evict_layer(0);
        assert_eq!(slots(&map), [2, 3]);
    }

    #[test]
    fn placement_distinguishes_cpu_tail_and_gpu() {
        let mut residency = Residency::default();
        let id = ExpertId {
            layer: 7,
            expert: 1,
        };
        assert_eq!(residency.placement(id), Placement::Nvme);
        residency.set_placement(id, 4, Placement::Cpu).unwrap();
        assert_eq!(residency.placement(id), Placement::Cpu);
        assert_eq!(residency.coverage(7, &[1]), Coverage::Host);
        residency.mark_expert(7, 2, 4);
        assert_eq!(residency.coverage(7, &[1, 2]), Coverage::Mixed);
        residency.set_placement(id, 4, Placement::Gpu).unwrap();
        assert_eq!(residency.resident_experts(), 2);
        assert_eq!(residency.coverage(7, &[1, 2]), Coverage::Device);
        residency.set_placement(id, 4, Placement::Nvme).unwrap();
        assert_eq!(residency.placement(id), Placement::Nvme);
        assert_eq!(residency.resident_experts(), 1);
    }

    #[test]
    fn invalid_placement_preserves_the_existing_assignment() {
        let mut residency = Residency::default();
        let id = ExpertId {
            layer: 7,
            expert: 1,
        };
        residency.set_placement(id, 4, Placement::Cpu).unwrap();
        for (candidate, count) in [
            (
                ExpertId {
                    layer: 7,
                    expert: 4,
                },
                4,
            ),
            (id, 0),
            (id, 3),
        ] {
            assert!(matches!(
                residency.set_placement(candidate, count, Placement::Gpu),
                Err(EngError::BadRequest(_))
            ));
            assert_eq!(residency.placement(id), Placement::Cpu);
            assert_eq!(residency.resident_experts(), 0);
        }
    }

    #[test]
    fn residency_answers_per_expert_and_per_layer() {
        let mut residency = Residency::default();
        // Layer 4 whole, layer 7 only experts 1 and 2 (a hot set), layer 9 nothing.
        for expert in 0..4 {
            residency.mark_expert(4, expert, 4);
        }
        residency.mark_expert(7, 1, 4);
        residency.mark_expert(7, 2, 4);
        assert_eq!(residency.coverage(4, &[0, 3]), Coverage::Device);
        assert_eq!(residency.coverage(7, &[1, 2]), Coverage::Device);
        assert_eq!(residency.coverage(7, &[0, 3]), Coverage::Host);
        assert_eq!(residency.coverage(7, &[1, 3]), Coverage::Mixed);
        assert_eq!(residency.coverage(9, &[0]), Coverage::Host);
        assert_eq!(residency.coverage(9, &[]), Coverage::Device);
        assert!(!residency.has_cold(4));
        assert!(residency.has_cold(7) && residency.has_cold(9));
        assert_eq!(residency.full_layers(), vec![4]);
        assert_eq!(residency.resident_experts(), 6);

        residency.evict_layer(4);
        assert!(residency.has_cold(4));
        assert!(residency.full_layers().is_empty());
        assert_eq!(
            residency.placement(ExpertId {
                layer: 4,
                expert: 0
            }),
            Placement::Nvme
        );
        assert_eq!(residency.resident_experts(), 2);
    }

    #[test]
    fn layer_block_table_preserves_logical_identity_direct_fastpath_and_pin_safety() {
        let digest = [0x12, 0x34, 0x56, 0x78, 0x9a, 0xbc, 0xde, 0xf0];
        let direct =
            LayerBlockTable::new_full_direct(digest, LogicalBlockKind::RoutedExpert, 3, 16, 0);
        assert!(direct.is_full_direct());
        assert_eq!(direct.direct_device_id(), Some(0));
        assert_eq!(direct.slot_of(0), None);

        let mut indexed =
            LayerBlockTable::new_indexed(digest, LogicalBlockKind::RoutedExpert, 3, 8, 2);
        assert!(!indexed.is_full_direct());
        assert_eq!(indexed.direct_device_id(), None);

        let gen0 = indexed.stage_block(0, 2, 4 << 20, 0, 10).unwrap();
        // Double-staging the same block into another free slot must be rejected.
        assert!(indexed.stage_block(1, 2, 4 << 20, 0, 11).is_err());
        let gen1 = indexed.stage_block(1, 5, 4 << 20, 0, 12).unwrap();
        assert!(gen1 > gen0);
        // Staged-but-unpublished blocks are not yet visible to readers.
        assert_eq!(indexed.slot_of(2), None);
        assert_eq!(indexed.occupied_slot_bytes(), 8 << 20);

        // Aborting a staging slot releases it and its accounted bytes cleanly.
        assert_eq!(indexed.abort_stage(1).unwrap(), 4 << 20);
        assert_eq!(indexed.occupied_slot_bytes(), 4 << 20);
        let gen1 = indexed.stage_block(1, 5, 4 << 20, 0, 12).unwrap();
        assert!(gen1 > gen0);

        let id2 = indexed.publish_block(0).unwrap();
        // Cannot migrate_block_in_place to promote block 5 while block 5 is already Staging in slot 1.
        assert!(
            indexed
                .migrate_block_in_place(2, 5, 4 << 20, 0, 13)
                .is_err()
        );
        let id5 = indexed.publish_block(1).unwrap();
        assert_eq!(id2, LogicalBlockId::routed_expert(digest, 3, 2));
        assert_eq!(
            id2.expert_id(),
            Some(ExpertId {
                layer: 3,
                expert: 2
            })
        );
        assert_eq!(indexed.slot_of(2), Some(0));
        assert_eq!(indexed.slot_of(5), Some(1));

        // Active reader pin blocks both eviction and in-place migration.
        assert_eq!(indexed.acquire_reader(2, 15).unwrap(), 1);
        assert!(indexed.evict_block(2).is_err());
        assert!(
            indexed
                .migrate_block_in_place(2, 7, 4 << 20, 0, 16)
                .is_err()
        );
        // Pressure-aware reclamation excludes pinned block 2 and yields unpinned block 5.
        let reclaim = indexed.reclaimable_blocks(20);
        assert_eq!(reclaim, vec![(id5, 1, 4 << 20)]);

        // Releasing reader enables zero-net-VRAM in-place swap with monotonic generation.
        assert_eq!(indexed.release_reader(2).unwrap(), 0);
        let (slot, gen2, delta) = indexed
            .migrate_block_in_place(2, 7, 4 << 20, 0, 20)
            .unwrap();
        assert_eq!(slot, 0);
        assert!(gen2 > gen1);
        assert_eq!(delta, 0);
        assert_eq!(indexed.slot_of(2), None);
        assert_eq!(indexed.slot_of(7), Some(0));
        assert_eq!(
            indexed.descriptor(7).unwrap().id,
            LogicalBlockId::routed_expert(digest, 3, 7)
        );
        assert_eq!(
            indexed.descriptor(7).unwrap().backing,
            BlockBacking::DeviceSlot {
                device_id: 0,
                slot: 0,
                generation: gen2,
            }
        );

        let reclaimed = indexed.evict_block(7).unwrap();
        assert_eq!(reclaimed, 4 << 20);
        assert_eq!(indexed.occupied_slot_bytes(), 4 << 20);

        // Persistent Residency bridge tracks physical backing across NVMe/Host/Device tiers.
        let mut res = Residency::default();
        let eid = id2.expert_id().unwrap();
        assert_eq!(res.block_backing(eid, 0), BlockBacking::LocalNvme);
        res.apply_block_backing(eid, 8, BlockBacking::HostPinned)
            .unwrap();
        assert_eq!(res.placement(eid), Placement::Cpu);
        res.apply_block_backing(
            eid,
            8,
            BlockBacking::DeviceSlot {
                device_id: 0,
                slot: 0,
                generation: gen2,
            },
        )
        .unwrap();
        assert_eq!(res.placement(eid), Placement::Gpu);
    }

    #[test]
    fn block_granularity_and_transfer_coalescing_prevent_small_copy_amplification() {
        assert!(BlockGranularity::new(0, 256, 4096, 256).is_err());
        assert!(BlockGranularity::new(1024, 0, 4096, 256).is_err());
        let gran = BlockGranularity::new(512 * 1024, 4096, 2 * 1024 * 1024, 16 * 1024).unwrap();
        assert_eq!(gran.aligned_backing_bytes(5000), 8192);
        assert_eq!(gran.aligned_backing_bytes(4096), 4096);
        assert_eq!(gran.transfer_chunks_for(5 * 1024 * 1024), 3);
        assert_eq!(gran.transfer_chunks_for(0), 0);

        // Out-of-order slot pairs with two contiguous runs: [0..6) -> [0..6) and [10..13) -> [6..9),
        // plus one isolated block (20 -> 9). With 2 MiB max_chunk and 512 KiB blocks (4 blocks/chunk),
        // the 6-block run splits cleanly into 4 + 2 (zero byte amplification), 3-block run merges to 1,
        // and isolated block stays 1 -> 10 logical blocks become 4 physical transfers.
        let pairs = vec![
            (11, 7),
            (2, 2),
            (0, 0),
            (20, 9),
            (1, 1),
            (10, 6),
            (4, 4),
            (3, 3),
            (12, 8),
            (5, 5),
        ];
        let stride = 512 * 1024;
        let (runs, summary) =
            plan_coalesced_slot_copies(&pairs, stride, gran.transfer_chunk_bytes).unwrap();
        assert_eq!(summary.logical_spans, 10);
        assert_eq!(summary.physical_transfers, 4);
        assert_eq!(summary.total_bytes, 10 * stride as u64);
        assert_eq!(summary.largest_transfer_bytes, 4 * stride as u64);
        assert_eq!(runs[0].block_count, 4);
        assert_eq!(runs[0].src_offset, 0);
        assert_eq!(runs[0].dst_offset, 0);
        assert_eq!(runs[1].block_count, 2);
        assert_eq!(runs[1].src_offset, 4 * stride as u64);
        assert_eq!(runs[1].dst_offset, 4 * stride as u64);
        assert_eq!(runs[2].block_count, 3);
        assert_eq!(runs[2].src_offset, 10 * stride as u64);
        assert_eq!(runs[2].dst_offset, 6 * stride as u64);
        assert_eq!(runs[3].block_count, 1);
        assert_eq!(runs[3].src_offset, 20 * stride as u64);
        assert_eq!(runs[3].dst_offset, 9 * stride as u64);
    }

    #[test]
    fn dual_reader_fencing_draining_expiry_poisoning_and_atomic_rollback() {
        let digest = [0xaa; 8];
        let block_bytes = 2 << 20;
        let gran = BlockGranularity::new(block_bytes, 4096, 16 << 20, 4096).unwrap();
        let mut table =
            LayerBlockTable::new_indexed(digest, LogicalBlockKind::RoutedExpert, 1, 8, 2)
                .with_granularity(gran);
        assert_eq!(table.total_logical_bytes(), 8 * block_bytes);

        // Stage two blocks under async events with deadlines; full slot capacity rejects a 3rd.
        let (s0, _) = table
            .stage_block_auto(1, block_bytes, 0, 101, 500, 1)
            .unwrap();
        let (s1, _) = table
            .stage_block_auto(4, block_bytes, 0, 102, 100, 1)
            .unwrap();
        assert_eq!((s0, s1), (0, 1));
        assert!(
            table
                .stage_block_auto(6, block_bytes, 0, 103, 500, 1)
                .is_err()
        );

        // Temporary peak accounts both Staging slots before publication.
        let snap = table.occupancy_snapshot();
        assert_eq!(snap.staging_bytes, 2 * block_bytes);
        assert_eq!(snap.temporary_peak_bytes, 2 * block_bytes);
        assert_eq!(snap.resident_bytes, 0);

        // Complete slot 0, expire slot 1 (deadline 100 < now 200 -> Poisoned).
        assert_eq!(table.complete_stage_event(101), Some(0));
        assert_eq!(table.expire_staging(200), vec![1]);
        assert_eq!(table.slot_state(1).unwrap(), BlockSlotState::Poisoned);
        assert_eq!(table.complete_stage_event(102), None);
        assert_eq!(table.occupancy_snapshot().poisoned_bytes, block_bytes);

        // Publish Ready blocks at token boundary -> only slot 0 publishes, gen becomes 1.
        let published = table.publish_ready_blocks();
        assert_eq!(published.len(), 1);
        assert_eq!(published[0].1, 0);
        assert_eq!(published[0].2, 1);
        assert_eq!(table.lookup_published(1), Some((0, 1)));

        // Reclaim poisoned slot 1 explicitly, stage & abort slot 1 (cancellation path).
        assert_eq!(table.reclaim_poisoned(1).unwrap(), block_bytes);
        let (s1_again, _) = table
            .stage_block_auto(5, block_bytes, 0, 104, 900, 2)
            .unwrap();
        assert_eq!(s1_again, 1);
        table.mark_staged_ready(1).unwrap();
        assert_eq!(table.abort_stage(1).unwrap(), block_bytes);
        assert_eq!(table.slot_state(1).unwrap(), BlockSlotState::Free);

        // Dual-reader fencing: acquire both Compute and CopySource readers on slot 0, then unpublish.
        table
            .acquire_slot_reader(0, BlockReaderKind::Compute, 3)
            .unwrap();
        table
            .acquire_slot_reader(0, BlockReaderKind::CopySource, 3)
            .unwrap();
        let (retired_slot, freed_now) = table.unpublish_block(1).unwrap();
        assert_eq!((retired_slot, freed_now), (0, None));
        assert_eq!(table.lookup_published(1), None);
        assert_eq!(table.slot_state(0).unwrap(), BlockSlotState::Draining);
        // Draining slot stays accounted in draining_bytes & pinned_live_bytes and blocks reuse.
        let drain_snap = table.occupancy_snapshot();
        assert_eq!(drain_snap.draining_bytes, block_bytes);
        assert_eq!(drain_snap.pinned_live_bytes, block_bytes);
        assert_eq!(drain_snap.temporary_peak_bytes, block_bytes);
        assert!(
            table
                .acquire_slot_reader(0, BlockReaderKind::Compute, 4)
                .is_err()
        );

        // Releasing first reader keeps Draining; releasing final reader frees slot immediately.
        assert_eq!(
            table
                .release_slot_reader(0, BlockReaderKind::Compute)
                .unwrap(),
            (1, None)
        );
        assert_eq!(table.slot_state(0).unwrap(), BlockSlotState::Draining);
        assert_eq!(
            table
                .release_slot_reader(0, BlockReaderKind::CopySource)
                .unwrap(),
            (0, Some(block_bytes))
        );
        assert_eq!(table.slot_state(0).unwrap(), BlockSlotState::Free);
        assert_eq!(table.occupied_slot_bytes(), 0);

        // Atomic batch move rollback: populate slots 0 and 1, then feed a batch with a bad 2nd move.
        table.stage_block(0, 2, block_bytes, 0, 5).unwrap();
        table.publish_block(0).unwrap();
        table.stage_block(1, 3, block_bytes, 0, 5).unwrap();
        table.publish_block(1).unwrap();
        let before = table.clone();
        // Move 1 valid (slot 0: 2 -> 6), Move 2 invalid (slot 0 mismatch for outgoing 3 in slot 1).
        assert!(
            table
                .apply_slot_moves(&[(0, 2, 6), (0, 3, 7)], block_bytes, 0, 6)
                .is_err()
        );
        assert_eq!(table, before, "failed batch move must roll back atomically");
        // Valid batch move commits both atomically.
        assert_eq!(
            table
                .apply_slot_moves(&[(0, 2, 6), (1, 3, 7)], block_bytes, 0, 6)
                .unwrap(),
            0
        );
        assert_eq!(table.slot_of(6), Some(0));
        assert_eq!(table.slot_of(7), Some(1));
        assert_eq!(table.slot_of(2), None);
        assert_eq!(table.slot_of(3), None);

        // Active reader pin blocks fail-closed poison until readers release; once released,
        // poisoning a Resident slot unmaps it immediately.
        table
            .acquire_slot_reader(0, BlockReaderKind::Compute, 7)
            .unwrap();
        assert!(table.poison_slot(0).is_err());
        assert_eq!(table.slot_of(6), Some(0));
        table
            .release_slot_reader(0, BlockReaderKind::Compute)
            .unwrap();
        let occupied_before_poison = table.occupied_slot_bytes();
        assert_eq!(table.poison_slot(0).unwrap(), block_bytes);
        assert_eq!(table.slot_of(6), None);
        assert_eq!(table.slot_state(0).unwrap(), BlockSlotState::Poisoned);
        assert_eq!(table.occupied_slot_bytes(), occupied_before_poison);
        assert_eq!(table.reclaim_poisoned(0).unwrap(), block_bytes);
        assert_eq!(
            table.occupied_slot_bytes(),
            occupied_before_poison - block_bytes
        );
        table.check_invariants().unwrap();
    }

    #[test]
    fn full_direct_occupancy_snapshot_accounts_exact_and_granularity_bytes() {
        // 1. Granularity-derived FullDirect backing bytes (aligned to 256B).
        let gran = BlockGranularity::new(1000, 256, 1 << 20, 256).unwrap();
        let gran_table =
            LayerBlockTable::new_full_direct([0; 8], LogicalBlockKind::RoutedExpert, 0, 16, 0)
                .with_granularity(gran);
        let snap_gran = gran_table.occupancy_snapshot();
        assert_eq!(snap_gran.resident_blocks, 16);
        assert_eq!(snap_gran.resident_bytes, 16 * 1024);
        assert_eq!(snap_gran.reclaimable_bytes, 16 * 1024);
        assert_eq!(gran_table.occupied_slot_bytes(), 16 * 1024);

        // 2. Explicit exact mixed-quant FullDirect backing bytes override granularity approximation.
        let exact_bytes = 256 * 1_769_472;
        let full_table =
            LayerBlockTable::new_full_direct([0; 8], LogicalBlockKind::RoutedExpert, 1, 256, 0)
                .with_granularity(gran)
                .with_full_direct_bytes(exact_bytes);
        let indexed_table =
            LayerBlockTable::new_identity_indexed(2, 16, 4, 512 * 1024, 0, None).unwrap();

        let total = sum_occupancy_snapshots([&full_table, &indexed_table]);
        assert_eq!(total.resident_blocks, 260);
        assert_eq!(total.resident_bytes, exact_bytes + 4 * 512 * 1024);
        assert_eq!(total.reclaimable_bytes, exact_bytes + 4 * 512 * 1024);

        let indexed_only = sum_indexed_occupancy_snapshots([&full_table, &indexed_table]);
        assert_eq!(indexed_only.resident_blocks, 4);
        assert_eq!(indexed_only.resident_bytes, 4 * 512 * 1024);
    }

    fn simulate_tail_evacuation(
        n_experts: usize,
        initial: &[Option<u16>],
        plan: &InPlaceTailEvacuationPlan,
    ) -> Vec<u16> {
        let target_slots = plan.new_slot_to_expert.len();
        let mut bank: Vec<Option<u16>> = vec![None; initial.len().max(target_slots)];
        bank[..initial.len()].copy_from_slice(initial);
        // Verify all d2d_copies are strictly disjoint tail -> hole moves.
        let mut srcs = std::collections::BTreeSet::new();
        let mut dsts = std::collections::BTreeSet::new();
        for &(src, dst) in &plan.d2d_copies {
            assert!(
                src >= target_slots,
                "src {src} must be in tail >= {target_slots}"
            );
            assert!(
                dst < target_slots,
                "dst {dst} must be in prefix < {target_slots}"
            );
            assert!(srcs.insert(src), "duplicate d2d src {src}");
            assert!(dsts.insert(dst), "duplicate d2d dst {dst}");
            bank[dst] = bank[src];
        }
        for &(expert, dst) in &plan.host_uploads {
            assert!(
                dst < target_slots,
                "upload dst {dst} must be < {target_slots}"
            );
            assert!(
                dsts.insert(dst),
                "host upload collided with d2d/upload dst {dst}"
            );
            bank[dst] = Some(expert);
        }
        bank.truncate(target_slots);
        let result: Vec<u16> = bank.into_iter().map(|o| o.expect("slot filled")).collect();
        assert_eq!(result, plan.new_slot_to_expert);
        for (e, &slot) in plan.new_expert_to_slot.iter().enumerate() {
            if slot >= 0 {
                assert_eq!(result[slot as usize], e as u16);
            }
        }
        assert_eq!(
            plan.new_expert_to_slot.iter().filter(|&&s| s >= 0).count(),
            target_slots
        );
        assert_eq!(plan.new_expert_to_slot.len(), n_experts);
        result
    }

    fn simulate_identity_restore(
        n_experts: usize,
        initial: &[Option<u16>],
        plan: &InPlaceIdentityPlan,
    ) {
        let mut bank: Vec<Option<u16>> = vec![None; n_experts];
        bank[..initial.len()].copy_from_slice(initial);
        let mut scratch: Option<u16> = None;
        for &step in &plan.steps {
            match step {
                InPlaceIdentityStep::SlotToSlot { src_slot, dst_slot } => {
                    assert_ne!(src_slot, dst_slot);
                    let val = bank[src_slot].take().expect("SlotToSlot src occupied");
                    assert!(
                        bank[dst_slot].is_none(),
                        "SlotToSlot dst {dst_slot} must be empty before write"
                    );
                    bank[dst_slot] = Some(val);
                }
                InPlaceIdentityStep::SaveToScratch { src_slot } => {
                    assert!(scratch.is_none(), "external scratch already occupied");
                    scratch = Some(bank[src_slot].take().expect("SaveToScratch src occupied"));
                }
                InPlaceIdentityStep::RestoreFromScratch { dst_slot } => {
                    assert!(bank[dst_slot].is_none(), "RestoreFromScratch dst occupied");
                    bank[dst_slot] = Some(scratch.take().expect("external scratch empty"));
                }
            }
        }
        assert!(scratch.is_none(), "external scratch must be empty at end");
        for &e in &plan.host_uploads {
            let idx = usize::from(e);
            assert!(bank[idx].is_none(), "upload slot {idx} already occupied");
            bank[idx] = Some(e);
        }
        for (e, occ) in bank.into_iter().enumerate() {
            assert_eq!(occ, Some(e as u16), "slot {e} failed identity restore");
        }
    }

    #[test]
    fn c4_in_place_tail_evacuation_and_identity_cycles_edge_cases_and_fuzz() {
        // 1. Qwen3.6 256 -> 232 -> 256 round-trip: evict 24 experts, move <= 24 tail experts,
        //    restore with zero cycles and zero external scratch.
        let full_256: Vec<Option<u16>> = (0..256u16).map(Some).collect();
        let evicted_24: std::collections::BTreeSet<u16> = (0..24u16).map(|i| i * 10).collect();
        let kept_232: Vec<u16> = (0..256u16).filter(|e| !evicted_24.contains(e)).collect();
        let evac = plan_in_place_tail_evacuation(256, &full_256, &kept_232).expect("evac 256->232");
        assert_eq!(evac.host_uploads.len(), 0);
        assert!(evac.d2d_copies.len() <= 24, "at most 24 tail moves");
        assert!(evac.kept_in_place >= 208);
        let after_232 = simulate_tail_evacuation(256, &full_256, &evac);
        let after_232_opt: Vec<Option<u16>> = after_232.iter().copied().map(Some).collect();

        let restore = plan_in_place_identity_cycles(256, &after_232_opt).expect("restore 232->256");
        assert_eq!(restore.cycle_count, 0);
        assert!(!restore.needs_external_scratch);
        assert_eq!(restore.in_bank_scratch_slot, None);
        assert_eq!(restore.host_uploads.len(), 24);
        assert_eq!(restore.steps.len(), evac.d2d_copies.len());
        simulate_identity_restore(256, &after_232_opt, &restore);

        // 2. Multi-step shrink -> partial grow -> full restore (`256 -> 192 -> 216 -> 256`).
        let kept_192: Vec<u16> = (0..256u16).filter(|e| e % 4 != 1).collect();
        let p1 = plan_in_place_tail_evacuation(256, &full_256, &kept_192).expect("256->192");
        let s1: Vec<Option<u16>> = simulate_tail_evacuation(256, &full_256, &p1)
            .into_iter()
            .map(Some)
            .collect();
        let kept_216: Vec<u16> = (0..256u16).filter(|e| e % 4 != 1 || *e < 96).collect();
        assert_eq!(kept_216.len(), 216);
        let p2 = plan_in_place_tail_evacuation(256, &s1, &kept_216).expect("192->216");
        assert_eq!(
            p2.d2d_copies.len(),
            0,
            "pure growth needs zero tail evacuations"
        );
        assert_eq!(p2.host_uploads.len(), 24);
        let s2: Vec<Option<u16>> = simulate_tail_evacuation(256, &s1, &p2)
            .into_iter()
            .map(Some)
            .collect();
        let p3 = plan_in_place_identity_cycles(256, &s2).expect("216->256");
        assert!(!p3.needs_external_scratch);
        simulate_identity_restore(256, &s2, &p3);

        // 3. Explicit cycle + chain mixed bank with 1 evicted expert -> zero external scratch!
        let mixed = [Some(1u16), Some(0u16), Some(3u16)];
        let mixed_plan = plan_in_place_identity_cycles(4, &mixed).expect("mixed 4");
        assert_eq!(mixed_plan.cycle_count, 1);
        assert_eq!(mixed_plan.in_bank_scratch_slot, Some(2));
        assert!(!mixed_plan.needs_external_scratch);
        assert_eq!(mixed_plan.host_uploads, vec![2]);
        simulate_identity_restore(4, &mixed, &mixed_plan);

        // 4. Full derangement with zero evicted experts -> uses external 1-expert scratch.
        let deranged = [Some(1u16), Some(2u16), Some(0u16), Some(4u16), Some(3u16)];
        let der_plan = plan_in_place_identity_cycles(5, &deranged).expect("deranged 5");
        assert_eq!(der_plan.cycle_count, 2);
        assert_eq!(der_plan.in_bank_scratch_slot, None);
        assert!(der_plan.needs_external_scratch);
        assert!(der_plan.host_uploads.is_empty());
        simulate_identity_restore(5, &deranged, &der_plan);

        // 5. Boundary edge cases: n=0, n=1, all evicted, validation errors.
        let empty = plan_in_place_identity_cycles(0, &[]).expect("n=0");
        assert!(empty.steps.is_empty() && empty.host_uploads.is_empty());
        let one_evicted = plan_in_place_identity_cycles(1, &[]).expect("n=1 empty");
        simulate_identity_restore(1, &[], &one_evicted);
        assert!(plan_in_place_tail_evacuation(4, &[Some(0), Some(0)], &[0]).is_err());
        assert!(plan_in_place_tail_evacuation(4, &[Some(4)], &[0]).is_err());
        assert!(plan_in_place_tail_evacuation(4, &[Some(0)], &[1, 1]).is_err());
        assert!(plan_in_place_tail_evacuation(4, &[Some(0)], &[4]).is_err());
        assert!(
            plan_in_place_tail_evacuation(4, &[Some(0), Some(1), Some(2), Some(3), None], &[0])
                .is_err()
        );
        assert!(plan_in_place_tail_evacuation(4, &[Some(0)], &[0, 1, 2, 3, 4]).is_err());
        let empty_evac = plan_in_place_tail_evacuation(0, &[], &[]).expect("n_experts == 0 evac");
        assert!(empty_evac.d2d_copies.is_empty());
        assert!(empty_evac.host_uploads.is_empty());
        assert!(empty_evac.new_slot_to_expert.is_empty());
        let max_u16_n = usize::from(u16::MAX) + 1;
        assert!(plan_in_place_tail_evacuation(max_u16_n, &[], &[]).is_ok());
        assert!(plan_in_place_tail_evacuation(max_u16_n + 1, &[], &[]).is_err());
        assert!(plan_in_place_identity_cycles(max_u16_n, &[]).is_ok());
        assert!(plan_in_place_identity_cycles(max_u16_n + 1, &[]).is_err());
        assert!(plan_in_place_identity_cycles(4, &[Some(2), Some(2)]).is_err());
        assert!(
            plan_in_place_identity_cycles(4, &[Some(0), Some(1), Some(2), Some(3), Some(0)])
                .is_err()
        );

        // 6. Deterministic PRNG fuzz across 1,024 random permutations, multi-resizes, and restores.
        let mut seed = 0x51a7_c4e2_9b3d_1047u64;
        let mut next_u64 = || {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            seed
        };
        for case in 0..1024usize {
            let n = 1 + (next_u64() as usize % 48);
            let mut perm: Vec<u16> = (0..n as u16).collect();
            for i in (1..n).rev() {
                let j = next_u64() as usize % (i + 1);
                perm.swap(i, j);
            }
            let old_len = next_u64() as usize % (n + 1);
            let mut old: Vec<Option<u16>> = Vec::with_capacity(old_len);
            for &e in perm.iter().take(old_len) {
                if case % 5 == 0 && next_u64() % 4 == 0 {
                    old.push(None);
                } else {
                    old.push(Some(e));
                }
            }
            let id_plan = plan_in_place_identity_cycles(n, &old).expect("fuzz identity");
            if old.iter().filter(|o| o.is_some()).count() < n {
                assert!(!id_plan.needs_external_scratch);
            }
            simulate_identity_restore(n, &old, &id_plan);

            let mut target_pool: Vec<u16> = (0..n as u16).collect();
            for i in (1..n).rev() {
                let j = next_u64() as usize % (i + 1);
                target_pool.swap(i, j);
            }
            let target_len = next_u64() as usize % (n + 1);
            let target = &target_pool[..target_len];
            let evac_plan = plan_in_place_tail_evacuation(n, &old, target).expect("fuzz evac");
            let post_evac = simulate_tail_evacuation(n, &old, &evac_plan);
            let post_opt: Vec<Option<u16>> = post_evac.into_iter().map(Some).collect();
            let post_id = plan_in_place_identity_cycles(n, &post_opt).expect("fuzz post-evac id");
            simulate_identity_restore(n, &post_opt, &post_id);
        }
    }
}
