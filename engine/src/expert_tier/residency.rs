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
    Resident,
    Draining,
    Poisoned,
}

/// Pure-data descriptor binding one [`LogicalBlockId`] to its current physical backing,
/// authoritative byte size, active reader pin count, and residency epoch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BlockDescriptor {
    pub id: LogicalBlockId,
    pub byte_len: u64,
    pub backing: BlockBacking,
    pub state: BlockSlotState,
    pub readers: u32,
    pub last_access_epoch: u64,
}

impl BlockDescriptor {
    pub const fn is_evictable(&self) -> bool {
        matches!(self.state, BlockSlotState::Resident) && self.readers == 0
    }
}

/// Per-layer residency layout preserving a single-branch zero-indirection fast path when all
/// blocks of a layer are directly resident, and O(1) indexed block placement/migration otherwise.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum LayerBlockMode {
    /// All `block_count` blocks are directly resident on `device_id` with zero slot lookup.
    FullDirect { block_count: u32, device_id: u32 },
    /// Independently addressable blocks mapped into reusable physical slots.
    Indexed {
        block_to_slot: Vec<i32>,
        slots: Vec<Option<BlockDescriptor>>,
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
            next_generation: 1,
        }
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
            },
            next_generation: 1,
        }
    }

    /// Zero-indirection hot-path predicate: when `true`, callers dispatch directly to resident
    /// contiguous device weights without consulting any slot index.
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

    /// O(1) slot lookup for indexed layers; returns `None` when the block is cold or the layer is
    /// in `FullDirect` mode (callers check `is_full_direct()` first on hot paths).
    pub fn slot_of(&self, block: u32) -> Option<usize> {
        match &self.mode {
            LayerBlockMode::FullDirect { .. } => None,
            LayerBlockMode::Indexed { block_to_slot, .. } => {
                let raw = *block_to_slot.get(block as usize)?;
                usize::try_from(raw).ok()
            }
        }
    }

    pub fn descriptor(&self, block: u32) -> Option<&BlockDescriptor> {
        let slot = self.slot_of(block)?;
        match &self.mode {
            LayerBlockMode::FullDirect { .. } => None,
            LayerBlockMode::Indexed { slots, .. } => slots.get(slot)?.as_ref(),
        }
    }

    /// Reserves an empty indexed slot for asynchronous predictive staging of `block`, returning
    /// its monotonic generation tag.
    pub fn stage_block(
        &mut self,
        slot: usize,
        block: u32,
        byte_len: u64,
        device_id: u32,
        epoch: u64,
    ) -> Result<u64, EngError> {
        let (model_digest, kind, layer) = (self.model_digest, self.kind, self.layer);
        let generation = self.next_generation;
        let LayerBlockMode::Indexed {
            block_to_slot,
            slots,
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
        if slots.iter().flatten().any(|desc| desc.id.block == block) {
            return Err(EngError::BadRequest(format!(
                "block {block} is already occupied or staging in layer {layer}"
            )));
        }
        let slot_u32 = u32::try_from(slot)
            .map_err(|_| EngError::BadRequest(format!("slot {slot} exceeds u32")))?;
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
            last_access_epoch: epoch,
        });
        Ok(generation)
    }

    /// Cancels a `Staging` slot (e.g. failed or aborted async DMA transfer), releasing the slot
    /// and returning its reserved byte size for authoritative accounting cleanup.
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
        if desc.state != BlockSlotState::Staging {
            return Err(EngError::BadRequest(format!(
                "slot {slot} is in state {:?}, expected Staging",
                desc.state
            )));
        }
        let bytes = desc.byte_len;
        *entry = None;
        Ok(bytes)
    }

    /// Publishes a previously staged slot as resident and exposes it in `block_to_slot`.
    pub fn publish_block(&mut self, slot: usize) -> Result<LogicalBlockId, EngError> {
        let LayerBlockMode::Indexed {
            block_to_slot,
            slots,
        } = &mut self.mode
        else {
            return Err(EngError::BadRequest(
                "cannot publish a slot in a FullDirect layer".into(),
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
        block_to_slot[block_idx] = slot_i32;
        Ok(desc.id)
    }

    pub fn acquire_reader(&mut self, block: u32, epoch: u64) -> Result<u32, EngError> {
        match &mut self.mode {
            LayerBlockMode::FullDirect { block_count, .. } => {
                if block >= *block_count {
                    return Err(EngError::BadRequest(format!(
                        "block {block} out of range for FullDirect count {block_count}"
                    )));
                }
                Ok(0)
            }
            LayerBlockMode::Indexed {
                block_to_slot,
                slots,
            } => {
                let slot = block_to_slot
                    .get(block as usize)
                    .and_then(|&s| usize::try_from(s).ok())
                    .ok_or_else(|| {
                        EngError::BadRequest(format!("block {block} is not resident"))
                    })?;
                let desc = slots[slot].as_mut().ok_or_else(|| {
                    EngError::BadRequest(format!("slot {slot} missing descriptor"))
                })?;
                if desc.state != BlockSlotState::Resident {
                    return Err(EngError::BadRequest(format!(
                        "block {block} is not Resident ({:?})",
                        desc.state
                    )));
                }
                desc.readers = desc.readers.checked_add(1).ok_or_else(|| {
                    EngError::BadRequest(format!("block {block} reader count overflow"))
                })?;
                desc.last_access_epoch = desc.last_access_epoch.max(epoch);
                Ok(desc.readers)
            }
        }
    }

    pub fn release_reader(&mut self, block: u32) -> Result<u32, EngError> {
        match &mut self.mode {
            LayerBlockMode::FullDirect { block_count, .. } => {
                if block >= *block_count {
                    return Err(EngError::BadRequest(format!(
                        "block {block} out of range for FullDirect count {block_count}"
                    )));
                }
                Ok(0)
            }
            LayerBlockMode::Indexed {
                block_to_slot,
                slots,
            } => {
                let slot = block_to_slot
                    .get(block as usize)
                    .and_then(|&s| usize::try_from(s).ok())
                    .ok_or_else(|| {
                        EngError::BadRequest(format!("block {block} is not resident"))
                    })?;
                let desc = slots[slot].as_mut().ok_or_else(|| {
                    EngError::BadRequest(format!("slot {slot} missing descriptor"))
                })?;
                if desc.readers == 0 {
                    return Err(EngError::BadRequest(format!(
                        "block {block} reader release underflow"
                    )));
                }
                desc.readers -= 1;
                Ok(desc.readers)
            }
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
            .any(|desc| desc.id.block == promote_block)
        {
            return Err(EngError::BadRequest(format!(
                "promote_block {promote_block} is already occupied or staging"
            )));
        }
        let slot_i32 = i32::try_from(slot)
            .map_err(|_| EngError::BadRequest(format!("slot {slot} exceeds i32")))?;
        let slot_u32 = u32::try_from(slot)
            .map_err(|_| EngError::BadRequest(format!("slot {slot} exceeds u32")))?;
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
            last_access_epoch: epoch,
        });
        Ok((slot, generation, delta_bytes))
    }

    /// Evicts a single unpinned resident block, freeing its slot and returning reclaimed bytes.
    pub fn evict_block(&mut self, block: u32) -> Result<u64, EngError> {
        let LayerBlockMode::Indexed {
            block_to_slot,
            slots,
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

    /// Authoritative physical bytes currently occupied by Resident, Staging, or Draining slots.
    pub fn occupied_slot_bytes(&self) -> u64 {
        match &self.mode {
            LayerBlockMode::FullDirect { .. } => 0,
            LayerBlockMode::Indexed { slots, .. } => slots
                .iter()
                .flatten()
                .filter(|d| {
                    matches!(
                        d.state,
                        BlockSlotState::Resident
                            | BlockSlotState::Staging
                            | BlockSlotState::Draining
                    )
                })
                .fold(0u64, |acc, d| acc.saturating_add(d.byte_len)),
        }
    }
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
/// Legacy dispatch uses [`Self::coverage`] for GPU versus host; streaming uses
/// [`Self::placement`] to leave CPU-owned experts in place. Temporary GPU banks do
/// not change an expert's persistent assignment.
#[derive(Debug, Default)]
pub struct Residency {
    layers: BTreeMap<u32, Vec<Placement>>,
}

impl Residency {
    /// Classifies a source-validated id; unassigned experts belong to the mapped tail.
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
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::EngError;
    use crate::expert_tier::{ExpertId, Placement};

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
}
