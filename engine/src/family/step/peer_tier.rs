//! Secondary-GPU PCIe peer KV-cache tier (`PeerKvTier`) over [`BlockPlaneLayout`].
//!
//! Provides the second tier in the KV hierarchy
//! (`Hot GPU -> Peer GPU VRAM -> System RAM -> Local NVMe`). It stores fixed-size slabs on a
//! secondary CUDA device with O(1) `ChunkId` indexing. It supports LRU victim eviction with
//! optional host spillover, and cross-context stream/event ordering via `cudaMemcpyPeerAsync`
//! and `wait_peer_event`.
//!
//! Host builds compile and test [`PeerTierConfig`], [`PeerTierTelemetry`], and [`PeerSlotIndex`].
//! Under `native-cuda`, [`PeerKvTier`] allocates the secondary slab and performs zero-host-bounce
//! peer transfers between primary and peer contexts.

use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

#[cfg(feature = "native-cuda")]
use std::cell::RefCell;
#[cfg(feature = "native-cuda")]
use std::rc::{Rc, Weak};

#[cfg(feature = "native-cuda")]
use super::dormant_stage::BlockSlice;
use super::dormant_stage::{BlockPlaneLayout, ChunkId};
use crate::EngError;
#[cfg(feature = "native-cuda")]
use crate::kernels::cuda::{CudaContext, DeviceBuffer, DeviceEvent, DeviceStream, PinnedBuf, peer};

/// Default secondary-GPU KV slab budget in MiB with `FIFI_KV_DORMANT_PEER_DEVICE` set
/// and `FIFI_KV_DORMANT_PEER_MIB` unset.
pub(crate) const DEFAULT_PEER_BUDGET_MIB: u64 = 4096;

fn bad_request(detail: impl Into<String>) -> EngError {
    EngError::BadRequest(format!("peer_tier: {}", detail.into()))
}

/// Opt-in configuration for the secondary peer GPU KV-cache tier.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct PeerTierConfig {
    pub(crate) device: usize,
    pub(crate) budget_mib: u64,
}

impl PeerTierConfig {
    /// Reads `FIFI_KV_DORMANT_PEER_DEVICE` and `FIFI_KV_DORMANT_PEER_MIB` from the environment.
    ///
    /// Returns `Ok(None)` for unset `FIFI_KV_DORMANT_PEER_DEVICE` (default off). Fails closed with
    /// `EngError::BadRequest` on malformed values.
    pub(crate) fn from_env() -> Result<Option<Self>, EngError> {
        let dev_os = std::env::var_os("FIFI_KV_DORMANT_PEER_DEVICE");
        let Some(dev_str) =
            crate::env_switch::parse_opt_utf8("FIFI_KV_DORMANT_PEER_DEVICE", dev_os.as_deref())
                .map_err(bad_request)?
        else {
            return Ok(None);
        };
        let mib_os = std::env::var_os("FIFI_KV_DORMANT_PEER_MIB");
        let mib_str =
            crate::env_switch::parse_opt_utf8("FIFI_KV_DORMANT_PEER_MIB", mib_os.as_deref())
                .map_err(bad_request)?;
        Self::from_raw(Some(dev_str), mib_str)
    }

    /// Parses explicit optional environment strings into [`PeerTierConfig`].
    pub(crate) fn from_raw(
        device_raw: Option<&str>,
        mib_raw: Option<&str>,
    ) -> Result<Option<Self>, EngError> {
        let Some(raw_dev) = device_raw else {
            return Ok(None);
        };
        let trimmed_dev = raw_dev.trim();
        let device = trimmed_dev.parse::<usize>().map_err(|_| {
            bad_request(format!(
                "FIFI_KV_DORMANT_PEER_DEVICE={raw_dev:?} must be a non-negative integer device ordinal"
            ))
        })?;
        if i32::try_from(device).is_err() {
            return Err(bad_request(format!(
                "FIFI_KV_DORMANT_PEER_DEVICE={device} exceeds CUDA device ordinal bounds"
            )));
        }
        let budget_mib = match mib_raw {
            None => DEFAULT_PEER_BUDGET_MIB,
            Some(raw_mib) => {
                let mib = raw_mib.trim().parse::<u64>().map_err(|_| {
                    bad_request(format!(
                        "FIFI_KV_DORMANT_PEER_MIB={raw_mib:?} must be a positive integer MiB budget"
                    ))
                })?;
                if mib == 0 {
                    return Err(bad_request(
                        "FIFI_KV_DORMANT_PEER_MIB must be greater than zero",
                    ));
                }
                mib
            }
        };
        let config = Self { device, budget_mib };
        let _ = config.budget_bytes()?;
        Ok(Some(config))
    }

    /// Exact byte budget derived from `budget_mib`, checking for `usize` overflow.
    pub(crate) fn budget_bytes(&self) -> Result<usize, EngError> {
        self.budget_mib
            .checked_mul(1024 * 1024)
            .and_then(|bytes| usize::try_from(bytes).ok())
            .ok_or_else(|| {
                bad_request(format!(
                    "FIFI_KV_DORMANT_PEER_MIB={} overflows byte capacity",
                    self.budget_mib
                ))
            })
    }
}

/// Telemetry counters accumulated by [`PeerKvTier`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct PeerTierTelemetry {
    pub(crate) blocks_parked_peer: u64,
    pub(crate) blocks_recalled_peer: u64,
    pub(crate) blocks_spilled_from_peer: u64,
    pub(crate) bytes_h2p: u64,
    pub(crate) bytes_p2h: u64,
    pub(crate) bytes_spilled_from_peer: u64,
}

/// Metadata for a resident slot in the peer KV slab.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct SlotHandle {
    pub(crate) slot_idx: usize,
    pub(crate) byte_offset: usize,
    pub(crate) valid_tokens: usize,
    pub(crate) payload_bytes: usize,
}

/// Metadata for an LRU victim evicted from the peer KV slab.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct EvictedSlot {
    pub(crate) chunk_id: ChunkId,
    pub(crate) slot_idx: usize,
    pub(crate) byte_offset: usize,
    pub(crate) valid_tokens: usize,
    pub(crate) payload_bytes: usize,
}

#[derive(Clone, Copy, Debug, Default)]
struct SlotNode {
    chunk_id: ChunkId,
    valid_tokens: usize,
    payload_bytes: usize,
    occupied: bool,
    prev: Option<usize>,
    next: Option<usize>,
}

/// Fixed-capacity O(1) slot allocator and intrusive LRU index keyed by [`ChunkId`].
pub(crate) struct PeerSlotIndex {
    slot_stride_bytes: usize,
    nodes: Vec<SlotNode>,
    head: Option<usize>,
    tail: Option<usize>,
    by_chunk: HashMap<ChunkId, usize>,
    free_slots: Vec<usize>,
}

impl PeerSlotIndex {
    /// Computes `(capacity_slots, slot_stride_bytes)` for a byte budget over `layout`.
    pub(crate) fn plan_capacity(
        layout: &BlockPlaneLayout,
        budget_bytes: usize,
    ) -> Result<(usize, usize), EngError> {
        if budget_bytes == 0 {
            return Err(bad_request("peer tier budget_bytes must be nonzero"));
        }
        let slot_stride_bytes = layout.block_payload_bytes(layout.block_tokens())?;
        if slot_stride_bytes == 0 {
            return Err(bad_request("layout slot_stride_bytes must be nonzero"));
        }
        let capacity_slots = budget_bytes / slot_stride_bytes;
        if capacity_slots == 0 {
            return Err(EngError::MemoryPlan(format!(
                "peer_tier: budget ({budget_bytes} B) cannot hold one full KV block ({slot_stride_bytes} B)"
            )));
        }
        Ok((capacity_slots, slot_stride_bytes))
    }

    /// Creates an empty O(1) LRU index for `capacity_slots` uniform slots of `slot_stride_bytes`.
    pub(crate) fn new(capacity_slots: usize, slot_stride_bytes: usize) -> Result<Self, EngError> {
        if capacity_slots == 0 || slot_stride_bytes == 0 {
            return Err(bad_request(
                "capacity_slots and slot_stride_bytes must both be nonzero",
            ));
        }
        let _ = capacity_slots
            .checked_mul(slot_stride_bytes)
            .ok_or_else(|| bad_request("peer slab total byte size overflows usize"))?;
        Ok(Self {
            slot_stride_bytes,
            nodes: vec![SlotNode::default(); capacity_slots],
            head: None,
            tail: None,
            by_chunk: HashMap::with_capacity(capacity_slots),
            free_slots: (0..capacity_slots).rev().collect(),
        })
    }

    pub(crate) fn capacity_slots(&self) -> usize {
        self.nodes.len()
    }

    pub(crate) fn slot_stride_bytes(&self) -> usize {
        self.slot_stride_bytes
    }

    pub(crate) fn slab_bytes(&self) -> usize {
        self.nodes.len() * self.slot_stride_bytes
    }

    pub(crate) fn len(&self) -> usize {
        self.by_chunk.len()
    }

    pub(crate) fn is_full(&self) -> bool {
        self.free_slots.is_empty()
    }

    /// Looks up `chunk_id` without modifying LRU order.
    pub(crate) fn peek(&self, chunk_id: &ChunkId) -> Option<SlotHandle> {
        let &slot_idx = self.by_chunk.get(chunk_id)?;
        Some(self.handle_of(slot_idx))
    }

    /// Looks up `chunk_id` and promotes it to most-recently-used in O(1).
    pub(crate) fn touch(&mut self, chunk_id: &ChunkId) -> Option<SlotHandle> {
        let &slot_idx = self.by_chunk.get(chunk_id)?;
        self.move_to_front(slot_idx);
        Some(self.handle_of(slot_idx))
    }

    /// Looks up the current LRU tail entry without modifying order.
    #[cfg_attr(not(feature = "native-cuda"), allow(dead_code))]
    pub(crate) fn peek_lru_chunk(&self) -> Option<(ChunkId, SlotHandle)> {
        let slot_idx = self.tail?;
        Some((self.nodes[slot_idx].chunk_id, self.handle_of(slot_idx)))
    }

    /// Pops the least-recently-used resident entry and returns its slot to the free list in O(1).
    pub(crate) fn pop_lru(&mut self) -> Option<EvictedSlot> {
        let slot_idx = self.tail?;
        Some(self.evict_slot(slot_idx))
    }

    /// Restores an evicted slot back to the LRU tail on error rollback.
    #[cfg_attr(not(feature = "native-cuda"), allow(dead_code))]
    pub(crate) fn restore_evicted(&mut self, evicted: EvictedSlot) -> Result<(), EngError> {
        if evicted.slot_idx >= self.nodes.len() {
            return Err(bad_request("restore_evicted slot_idx out of bounds"));
        }
        if self.nodes[evicted.slot_idx].occupied || self.by_chunk.contains_key(&evicted.chunk_id) {
            return Err(bad_request(
                "restore_evicted target slot or chunk_id already occupied",
            ));
        }
        if let Some(pos) = self.free_slots.iter().position(|&s| s == evicted.slot_idx) {
            self.free_slots.swap_remove(pos);
        } else {
            return Err(bad_request("restore_evicted slot_idx not on free list"));
        }
        let node = &mut self.nodes[evicted.slot_idx];
        node.chunk_id = evicted.chunk_id;
        node.valid_tokens = evicted.valid_tokens;
        node.payload_bytes = evicted.payload_bytes;
        node.occupied = true;
        self.by_chunk.insert(evicted.chunk_id, evicted.slot_idx);
        self.push_tail(evicted.slot_idx);
        Ok(())
    }

    /// Removes `chunk_id` and returns its slot to the free list in O(1). Returns false
    /// for a non-resident entry.
    pub(crate) fn remove(&mut self, chunk_id: &ChunkId) -> bool {
        let Some(&slot_idx) = self.by_chunk.get(chunk_id) else {
            return false;
        };
        let _ = self.evict_slot(slot_idx);
        true
    }

    /// Clears all resident entries, LRU links, and resets the free-slot stack.
    pub(crate) fn clear(&mut self) {
        self.head = None;
        self.tail = None;
        self.by_chunk.clear();
        self.nodes.fill(SlotNode::default());
        self.free_slots.clear();
        self.free_slots.extend((0..self.nodes.len()).rev());
    }

    fn evict_slot(&mut self, slot_idx: usize) -> EvictedSlot {
        self.unlink(slot_idx);
        let node = &mut self.nodes[slot_idx];
        node.occupied = false;
        let chunk_id = node.chunk_id;
        let valid_tokens = node.valid_tokens;
        let payload_bytes = node.payload_bytes;
        self.by_chunk.remove(&chunk_id);
        self.free_slots.push(slot_idx);
        EvictedSlot {
            chunk_id,
            slot_idx,
            byte_offset: slot_idx * self.slot_stride_bytes,
            valid_tokens,
            payload_bytes,
        }
    }

    /// Reserves a free slot index in O(1) without committing metadata yet.
    pub(crate) fn reserve_free_slot(&mut self) -> Option<usize> {
        self.free_slots.pop()
    }

    /// Returns an unused reserved slot index back to the free list.
    pub(crate) fn release_reserved_slot(&mut self, slot_idx: usize) {
        debug_assert!(!self.nodes[slot_idx].occupied);
        self.free_slots.push(slot_idx);
    }

    /// Commits a previously reserved slot as MRU for `chunk_id`.
    pub(crate) fn commit_slot(
        &mut self,
        slot_idx: usize,
        chunk_id: ChunkId,
        valid_tokens: usize,
        payload_bytes: usize,
    ) -> Result<SlotHandle, EngError> {
        if slot_idx >= self.nodes.len() {
            return Err(bad_request(format!(
                "slot_idx ({slot_idx}) out of bounds for capacity {}",
                self.nodes.len()
            )));
        }
        if self.by_chunk.contains_key(&chunk_id) {
            return Err(bad_request("chunk_id is already resident in PeerSlotIndex"));
        }
        if payload_bytes == 0 || payload_bytes > self.slot_stride_bytes {
            return Err(bad_request(format!(
                "payload_bytes ({payload_bytes}) out of bounds for slot stride {}",
                self.slot_stride_bytes
            )));
        }
        let node = &mut self.nodes[slot_idx];
        if node.occupied {
            return Err(bad_request(format!("slot {slot_idx} is already occupied")));
        }
        node.chunk_id = chunk_id;
        node.valid_tokens = valid_tokens;
        node.payload_bytes = payload_bytes;
        node.occupied = true;
        self.by_chunk.insert(chunk_id, slot_idx);
        self.push_front(slot_idx);
        Ok(self.handle_of(slot_idx))
    }

    fn handle_of(&self, slot_idx: usize) -> SlotHandle {
        let node = &self.nodes[slot_idx];
        SlotHandle {
            slot_idx,
            byte_offset: slot_idx * self.slot_stride_bytes,
            valid_tokens: node.valid_tokens,
            payload_bytes: node.payload_bytes,
        }
    }

    fn unlink(&mut self, idx: usize) {
        let prev = self.nodes[idx].prev;
        let next = self.nodes[idx].next;
        match prev {
            Some(p) => self.nodes[p].next = next,
            None => self.head = next,
        }
        match next {
            Some(n) => self.nodes[n].prev = prev,
            None => self.tail = prev,
        }
        self.nodes[idx].prev = None;
        self.nodes[idx].next = None;
    }

    fn push_front(&mut self, idx: usize) {
        self.nodes[idx].prev = None;
        self.nodes[idx].next = self.head;
        if let Some(old_head) = self.head {
            self.nodes[old_head].prev = Some(idx);
        } else {
            self.tail = Some(idx);
        }
        self.head = Some(idx);
    }

    fn push_tail(&mut self, idx: usize) {
        self.nodes[idx].next = None;
        self.nodes[idx].prev = self.tail;
        if let Some(old_tail) = self.tail {
            self.nodes[old_tail].next = Some(idx);
        } else {
            self.head = Some(idx);
        }
        self.tail = Some(idx);
    }

    fn move_to_front(&mut self, idx: usize) {
        if self.head == Some(idx) {
            return;
        }
        self.unlink(idx);
        self.push_front(idx);
    }
}

/// Computes `(capacity_slots, slot_stride_bytes)` per stage by partitioning
/// `config.budget_bytes()` evenly across `layouts`. Fails closed before allocation for any stage
/// that cannot hold one block.
pub(crate) fn plan_partitioned_capacities(
    layouts: &[BlockPlaneLayout],
    config: &PeerTierConfig,
) -> Result<Vec<(usize, usize)>, EngError> {
    plan_partitioned_capacities_for_bytes(layouts, config.budget_bytes()?)
}

fn plan_partitioned_capacities_for_bytes(
    layouts: &[BlockPlaneLayout],
    total_budget_bytes: usize,
) -> Result<Vec<(usize, usize)>, EngError> {
    if layouts.is_empty() {
        return Err(bad_request("layouts must be non-empty"));
    }
    let per_stage_budget = total_budget_bytes / layouts.len();
    let mut plans = Vec::with_capacity(layouts.len());
    for layout in layouts {
        plans.push(PeerSlotIndex::plan_capacity(layout, per_stage_budget)?);
    }
    Ok(plans)
}

/// RAII byte reservation against a [`SharedPeerBudget`]. Releases its reserved bytes on `Drop`.
#[derive(Debug)]
pub(crate) struct PeerBudgetReservation {
    allocated_bytes: Arc<AtomicUsize>,
    bytes: usize,
}

impl PeerBudgetReservation {
    #[cfg_attr(not(any(test, feature = "native-cuda")), allow(dead_code))]
    pub(crate) fn bytes(&self) -> usize {
        self.bytes
    }

    fn split(mut self, parts: &[usize]) -> Result<Vec<Self>, EngError> {
        let sum: usize = parts
            .iter()
            .try_fold(0usize, |acc, &p| acc.checked_add(p))
            .ok_or_else(|| bad_request("split reservation bytes overflow usize"))?;
        if sum != self.bytes {
            return Err(bad_request(format!(
                "split reservation sum ({sum}) does not match reserved ({})",
                self.bytes
            )));
        }
        let shared = Arc::clone(&self.allocated_bytes);
        self.bytes = 0;
        Ok(parts
            .iter()
            .map(|&bytes| Self {
                allocated_bytes: Arc::clone(&shared),
                bytes,
            })
            .collect())
    }
}

impl Drop for PeerBudgetReservation {
    fn drop(&mut self) {
        if self.bytes > 0 {
            self.allocated_bytes.fetch_sub(self.bytes, Ordering::AcqRel);
        }
    }
}

/// Shared aggregate byte budget across all layers and sessions targeting one peer CUDA device.
#[derive(Clone, Debug)]
pub(crate) struct SharedPeerBudget {
    device: usize,
    total_budget_bytes: usize,
    allocated_bytes: Arc<AtomicUsize>,
}

impl SharedPeerBudget {
    pub(crate) fn new(config: &PeerTierConfig) -> Result<Self, EngError> {
        let total_budget_bytes = config.budget_bytes()?;
        Ok(Self {
            device: config.device,
            total_budget_bytes,
            allocated_bytes: Arc::new(AtomicUsize::new(0)),
        })
    }

    pub(crate) fn device(&self) -> usize {
        self.device
    }

    pub(crate) fn total_budget_bytes(&self) -> usize {
        self.total_budget_bytes
    }

    pub(crate) fn allocated_bytes(&self) -> usize {
        self.allocated_bytes.load(Ordering::Acquire)
    }

    #[cfg_attr(not(any(test, feature = "native-cuda")), allow(dead_code))]
    pub(crate) fn remaining_bytes(&self) -> usize {
        self.total_budget_bytes
            .saturating_sub(self.allocated_bytes())
    }

    /// Atomically reserves `bytes` from the shared peer budget. Fails closed with `MemoryPlan` for
    /// an aggregate allocation that would exceed `total_budget_bytes`.
    pub(crate) fn try_reserve(&self, bytes: usize) -> Result<PeerBudgetReservation, EngError> {
        if bytes == 0 {
            return Err(bad_request("peer budget reservation bytes must be nonzero"));
        }
        let mut cur = self.allocated_bytes.load(Ordering::Acquire);
        loop {
            let next = cur
                .checked_add(bytes)
                .filter(|&n| n <= self.total_budget_bytes)
                .ok_or_else(|| {
                    EngError::MemoryPlan(format!(
                        "peer_tier: aggregate peer budget exhausted (requested {bytes} B, remaining {} B of {} B on device {})",
                        self.total_budget_bytes.saturating_sub(cur),
                        self.total_budget_bytes,
                        self.device,
                    ))
                })?;
            match self.allocated_bytes.compare_exchange_weak(
                cur,
                next,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => {
                    return Ok(PeerBudgetReservation {
                        allocated_bytes: Arc::clone(&self.allocated_bytes),
                        bytes,
                    });
                }
                Err(observed) => cur = observed,
            }
        }
    }
}

/// Partitioned per-stage `(slab_slots, slot_stride_bytes)` plans and budget reservations.
pub(crate) type PartitionedReservations = (Vec<(usize, usize)>, Vec<PeerBudgetReservation>);

impl SharedPeerBudget {
    /// Partitions `session_cap_bytes` (or full `total_budget_bytes` for `None`) across `layouts`
    /// and atomically reserves the aggregate slab bytes from this shared budget.
    pub(crate) fn reserve_partitioned_with_cap(
        &self,
        layouts: &[BlockPlaneLayout],
        session_cap_bytes: Option<usize>,
    ) -> Result<PartitionedReservations, EngError> {
        let budget_for_session = session_cap_bytes.unwrap_or(self.total_budget_bytes);
        let plans = plan_partitioned_capacities_for_bytes(layouts, budget_for_session)?;
        let part_bytes: Vec<usize> = plans
            .iter()
            .map(|&(slots, stride)| {
                slots
                    .checked_mul(stride)
                    .ok_or_else(|| bad_request("peer slab byte size overflows usize"))
            })
            .collect::<Result<Vec<_>, _>>()?;
        let total_bytes: usize = part_bytes
            .iter()
            .try_fold(0usize, |acc, &b| acc.checked_add(b))
            .ok_or_else(|| bad_request("total peer slab bytes overflow usize"))?;
        let reservation = self.try_reserve(total_bytes)?;
        let per_stage = reservation.split(&part_bytes)?;
        Ok((plans, per_stage))
    }

    #[cfg_attr(not(any(test, feature = "native-cuda")), allow(dead_code))]
    pub(crate) fn reserve_partitioned(
        &self,
        layouts: &[BlockPlaneLayout],
    ) -> Result<PartitionedReservations, EngError> {
        self.reserve_partitioned_with_cap(layouts, None)
    }
}

/// Host-staged payload of an LRU victim spilled out of the peer GPU slab.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct SpilledPeerBlock {
    pub(crate) chunk_id: ChunkId,
    pub(crate) valid_tokens: usize,
    pub(crate) payload: Vec<u8>,
}

/// Result of parking a hot KV block into [`PeerKvTier`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct ParkOutcome {
    pub(crate) slot_idx: usize,
    pub(crate) already_cached: bool,
    pub(crate) spilled: Option<SpilledPeerBlock>,
}

/// Shared peer-device pool owning a single [`CudaContext`] and aggregate [`SharedPeerBudget`]
/// across all attention stages and sessions.
#[cfg(feature = "native-cuda")]
pub(crate) struct SharedPeerPool {
    peer_ctx: Rc<CudaContext>,
    budget: SharedPeerBudget,
}

#[cfg(feature = "native-cuda")]
thread_local! {
    // Keyed by `(primary_device, peer_device)` so concurrent sessions on the same card share one
    // peer adapter lease (respecting `MAX_LEASES = 2`) and one aggregate peer budget.
    static PEER_POOLS: RefCell<HashMap<(usize, usize), Weak<SharedPeerPool>>> =
        RefCell::new(HashMap::new());
}

#[cfg(feature = "native-cuda")]
impl SharedPeerPool {
    /// Opens one peer [`CudaContext`] on `config.device` and initializes the shared aggregate
    /// [`SharedPeerBudget`].
    pub(crate) fn new(config: &PeerTierConfig) -> Result<Self, EngError> {
        let budget = SharedPeerBudget::new(config)?;
        let peer_ctx = Rc::new(CudaContext::peer_storage_on(config.device)?);
        Ok(Self { peer_ctx, budget })
    }

    /// Reuses an existing active [`SharedPeerPool`] for `(primary_device, config.device)` on the
    /// current thread. Otherwise, it opens and registers a new pool.
    pub(crate) fn get_or_open(
        primary_device: usize,
        config: &PeerTierConfig,
    ) -> Result<Rc<Self>, EngError> {
        let requested_bytes = config.budget_bytes()?;
        let key = (primary_device, config.device);
        let existing = PEER_POOLS.with(|map| {
            let mut map = map.borrow_mut();
            if let Some(weak) = map.get(&key) {
                if let Some(pool) = weak.upgrade() {
                    return Some(pool);
                }
                map.remove(&key);
            }
            None
        });
        if let Some(pool) = existing {
            if pool.budget().total_budget_bytes() != requested_bytes {
                return Err(bad_request(format!(
                    "conflicting active peer tier budget on ({primary_device}, {}): active {} B != requested {requested_bytes} B",
                    config.device,
                    pool.budget().total_budget_bytes()
                )));
            }
            return Ok(pool);
        }
        let pool = Rc::new(Self::new(config)?);
        PEER_POOLS.with(|map| {
            map.borrow_mut().insert(key, Rc::downgrade(&pool));
        });
        Ok(pool)
    }

    #[cfg(test)]
    pub(crate) fn from_existing_ctx(
        peer_ctx: Rc<CudaContext>,
        config: &PeerTierConfig,
    ) -> Result<Rc<Self>, EngError> {
        let budget = SharedPeerBudget::new(config)?;
        Ok(Rc::new(Self { peer_ctx, budget }))
    }

    pub(crate) fn peer_ctx(&self) -> &Rc<CudaContext> {
        &self.peer_ctx
    }

    pub(crate) fn budget(&self) -> &SharedPeerBudget {
        &self.budget
    }

    /// Allocates partitioned [`PeerKvTier`] instances for `layouts` charged against this pool's
    /// shared aggregate budget, retaining a pool handle so all active sessions keep sharing it.
    pub(crate) fn allocate_shared_tiers(
        self: &Rc<Self>,
        primary_ctx: &CudaContext,
        layouts: &[BlockPlaneLayout],
        session_cap_bytes: Option<usize>,
    ) -> Result<Vec<PeerKvTier>, EngError> {
        self.allocate_tiers_mode(primary_ctx, layouts, session_cap_bytes, false, Some(self))
    }

    #[cfg(test)]
    pub(crate) fn allocate_shared_tiers_loopback(
        self: &Rc<Self>,
        primary_ctx: &CudaContext,
        layouts: &[BlockPlaneLayout],
        session_cap_bytes: Option<usize>,
    ) -> Result<Vec<PeerKvTier>, EngError> {
        self.allocate_tiers_mode(primary_ctx, layouts, session_cap_bytes, true, Some(self))
    }

    #[cfg(test)]
    pub(crate) fn allocate_tiers(
        &self,
        primary_ctx: &CudaContext,
        layouts: &[BlockPlaneLayout],
        session_cap_bytes: Option<usize>,
    ) -> Result<Vec<PeerKvTier>, EngError> {
        self.allocate_tiers_mode(primary_ctx, layouts, session_cap_bytes, false, None)
    }

    #[cfg(test)]
    pub(crate) fn allocate_tiers_loopback(
        &self,
        primary_ctx: &CudaContext,
        layouts: &[BlockPlaneLayout],
        session_cap_bytes: Option<usize>,
    ) -> Result<Vec<PeerKvTier>, EngError> {
        self.allocate_tiers_mode(primary_ctx, layouts, session_cap_bytes, true, None)
    }

    fn allocate_tiers_mode(
        &self,
        primary_ctx: &CudaContext,
        layouts: &[BlockPlaneLayout],
        session_cap_bytes: Option<usize>,
        allow_same_device_loopback: bool,
        pool_ref: Option<&Rc<Self>>,
    ) -> Result<Vec<PeerKvTier>, EngError> {
        let (plans, reservations) = self
            .budget
            .reserve_partitioned_with_cap(layouts, session_cap_bytes)?;
        let mut tiers = Vec::with_capacity(layouts.len());
        for ((layout, (capacity_slots, _)), reservation) in
            layouts.iter().zip(plans).zip(reservations)
        {
            let mut tier = PeerKvTier::with_slots_mode(
                primary_ctx,
                &self.peer_ctx,
                layout.clone(),
                capacity_slots,
                allow_same_device_loopback,
            )?;
            tier.reservation = Some(reservation);
            tier._pool = pool_ref.map(Rc::clone);
            tiers.push(tier);
        }
        Ok(tiers)
    }
}

/// Secondary-GPU KV block cache backed by a fixed slab `DeviceBuffer` on `peer_ctx`.
#[cfg(feature = "native-cuda")]
pub(crate) struct PeerKvTier {
    layout: BlockPlaneLayout,
    index: PeerSlotIndex,
    slab: DeviceBuffer,
    peer_stream: DeviceStream,
    peer_done_event: DeviceEvent,
    primary_ready_event: DeviceEvent,
    spill_pinned: PinnedBuf,
    telemetry: PeerTierTelemetry,
    primary_device: usize,
    peer_device: usize,
    reservation: Option<PeerBudgetReservation>,
    _pool: Option<Rc<SharedPeerPool>>,
}

#[cfg(feature = "native-cuda")]
impl PeerKvTier {
    /// Opens a peer KV tier between distinct `primary_ctx` and `peer_ctx`, checking and enabling
    /// bidirectional CUDA P2P access. Fails closed for unsupported P2P or matching devices.
    pub(crate) fn new(
        primary_ctx: &CudaContext,
        peer_ctx: &CudaContext,
        layout: BlockPlaneLayout,
        budget_bytes: usize,
    ) -> Result<Self, EngError> {
        let (capacity_slots, _) = PeerSlotIndex::plan_capacity(&layout, budget_bytes)?;
        Self::with_slots_mode(primary_ctx, peer_ctx, layout, capacity_slots, false)
    }

    /// Opens a peer KV tier sized to `capacity_slots` full blocks.
    pub(crate) fn with_slots(
        primary_ctx: &CudaContext,
        peer_ctx: &CudaContext,
        layout: BlockPlaneLayout,
        capacity_slots: usize,
    ) -> Result<Self, EngError> {
        Self::with_slots_mode(primary_ctx, peer_ctx, layout, capacity_slots, false)
    }

    /// Reuses (or opens) ONE shared [`SharedPeerPool`] for `(primary_ctx.device(), config.device)`
    /// and partitions `config.budget_bytes()` across `layouts`.
    pub(crate) fn open_shared_partitioned(
        primary_ctx: &CudaContext,
        layouts: &[BlockPlaneLayout],
        config: &PeerTierConfig,
    ) -> Result<(Rc<CudaContext>, Vec<Self>), EngError> {
        let _ = plan_partitioned_capacities(layouts, config)?;
        let pool = SharedPeerPool::get_or_open(primary_ctx.device(), config)?;
        let tiers = pool.allocate_shared_tiers(primary_ctx, layouts, None)?;
        Ok((Rc::clone(pool.peer_ctx()), tiers))
    }

    /// Opens a lightweight peer context from `config` and constructs a [`PeerKvTier`] on it.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn open_from_config(
        primary_ctx: &CudaContext,
        layout: BlockPlaneLayout,
        config: &PeerTierConfig,
    ) -> Result<(CudaContext, Self), EngError> {
        let peer_ctx = CudaContext::peer_storage_on(config.device)?;
        let tier = Self::new(primary_ctx, &peer_ctx, layout, config.budget_bytes()?)?;
        Ok((peer_ctx, tier))
    }

    /// Test-only constructor allowing two distinct contexts on the same CUDA device in loopback
    /// mode (single-GPU hosts). Production [`Self::new`] fails closed for matching devices.
    #[cfg(test)]
    pub(crate) fn with_slots_loopback(
        primary_ctx: &CudaContext,
        peer_ctx: &CudaContext,
        layout: BlockPlaneLayout,
        capacity_slots: usize,
    ) -> Result<Self, EngError> {
        Self::with_slots_mode(primary_ctx, peer_ctx, layout, capacity_slots, true)
    }

    fn with_slots_mode(
        primary_ctx: &CudaContext,
        peer_ctx: &CudaContext,
        layout: BlockPlaneLayout,
        capacity_slots: usize,
        allow_same_device_loopback: bool,
    ) -> Result<Self, EngError> {
        primary_ctx.ensure_usable()?;
        peer_ctx.ensure_usable()?;
        let primary_device = primary_ctx.device();
        let peer_device = peer_ctx.device();
        if primary_device == peer_device {
            if !allow_same_device_loopback {
                return Err(bad_request(format!(
                    "primary and peer contexts share CUDA device {primary_device}; distinct P2P devices are required"
                )));
            }
        } else {
            let pair = if primary_device < peer_device {
                [primary_device, peer_device]
            } else {
                [peer_device, primary_device]
            };
            let facts = peer::probe_device_set(&pair)?;
            let policy = peer::PeerTopologyPolicy {
                allow_host_staged_fallback: false,
                ..peer::PeerTopologyPolicy::from_env()
            };
            let link_profiles = peer::probe_peer_link_profiles(&facts);
            let exec_plan =
                peer::plan_peer_execution_with_links(&facts, policy, &link_profiles).map_err(
                    |refusal| {
                        bad_request(format!(
                            "bidirectional CUDA P2P access is unsupported between devices {primary_device} and {peer_device}: {refusal}"
                        ))
                    },
                )?;
            if exec_plan.has_direct_p2p() {
                peer::enable_qualified_peer_links(&facts, &exec_plan)?;
            }
        }

        let slot_stride_bytes = layout.block_payload_bytes(layout.block_tokens())?;
        let index = PeerSlotIndex::new(capacity_slots, slot_stride_bytes)?;
        let slab = peer_ctx.allocate(index.slab_bytes())?;
        let peer_stream = peer_ctx.stream()?;
        let peer_done_event = peer_ctx.event()?;
        let primary_ready_event = primary_ctx.event()?;
        let spill_pinned = peer_ctx.pinned_buf(slot_stride_bytes)?;

        Ok(Self {
            layout,
            index,
            slab,
            peer_stream,
            peer_done_event,
            primary_ready_event,
            spill_pinned,
            telemetry: PeerTierTelemetry::default(),
            primary_device,
            peer_device,
            reservation: None,
            _pool: None,
        })
    }

    pub(crate) fn is_full(&self) -> bool {
        self.index.is_full()
    }

    pub(crate) fn layout(&self) -> &BlockPlaneLayout {
        &self.layout
    }

    pub(crate) fn capacity_slots(&self) -> usize {
        self.index.capacity_slots()
    }

    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn slab_bytes(&self) -> usize {
        self.index.slab_bytes()
    }

    pub(crate) fn len(&self) -> usize {
        self.index.len()
    }

    pub(crate) fn contains(&self, chunk_id: &ChunkId) -> bool {
        self.index.peek(chunk_id).is_some()
    }

    /// Marks `chunk_id` as most-recently-used in the peer slab. Returns false
    /// for a non-resident entry.
    pub(crate) fn touch(&mut self, chunk_id: &ChunkId) -> bool {
        self.index.touch(chunk_id).is_some()
    }

    /// Removes `chunk_id` from the peer slab index and frees its slot. Returns false
    /// for an absent entry.
    pub(crate) fn remove(&mut self, chunk_id: &ChunkId) -> bool {
        self.index.remove(chunk_id)
    }

    /// Synchronizes `peer_stream`, clears all resident slots, and resets telemetry.
    pub(crate) fn clear(&mut self) {
        let _ = self.peer_stream.synchronize();
        self.index.clear();
        self.telemetry = PeerTierTelemetry::default();
    }

    pub(crate) fn telemetry(&self) -> PeerTierTelemetry {
        self.telemetry
    }

    pub(crate) fn primary_device(&self) -> usize {
        self.primary_device
    }

    pub(crate) fn peer_device(&self) -> usize {
        self.peer_device
    }

    pub(crate) fn peer_done_event(&self) -> &DeviceEvent {
        &self.peer_done_event
    }

    /// Makes `compute_stream` wait on `peer_done_event` (e.g., before overwriting or zeroing an
    /// evicted hot KV block on the primary GPU).
    pub(crate) fn sync_compute_to_peer_done(
        &self,
        compute_stream: &DeviceStream,
    ) -> Result<(), EngError> {
        compute_stream.wait_peer_event(&self.peer_done_event)
    }

    /// Asynchronously evicts one KV block (`block_idx`, `valid_tokens`) from primary GPU `planes`
    /// into the peer GPU slab without host memory bounce.
    ///
    /// For a full peer slab, the tier evicts the LRU victim first. For `capture_spill` equal to
    /// `true`, it stages the victim's contiguous block payload via `spill_pinned` into
    /// `ParkOutcome::spilled` so the caller can demote it to host RAM or NVMe.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn evict_from_primary(
        &mut self,
        primary_ctx: &CudaContext,
        peer_ctx: &CudaContext,
        compute_stream: &DeviceStream,
        planes: &[&DeviceBuffer],
        block_idx: usize,
        valid_tokens: usize,
        chunk_id: ChunkId,
        capture_spill: bool,
    ) -> Result<ParkOutcome, EngError> {
        let based: Vec<(&DeviceBuffer, usize)> = planes.iter().map(|&b| (b, 0)).collect();
        self.evict_from_primary_at(
            primary_ctx,
            peer_ctx,
            compute_stream,
            &based,
            self.layout.capacity(),
            block_idx,
            valid_tokens,
            chunk_id,
            capture_spill,
        )
    }

    /// Offset- and compacted-capacity variant of [`Self::evict_from_primary`].
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn evict_from_primary_at(
        &mut self,
        primary_ctx: &CudaContext,
        peer_ctx: &CudaContext,
        compute_stream: &DeviceStream,
        planes: &[(&DeviceBuffer, usize)],
        device_capacity: usize,
        phys_block_idx: usize,
        valid_tokens: usize,
        chunk_id: ChunkId,
        capture_spill: bool,
    ) -> Result<ParkOutcome, EngError> {
        let dev_layout = self.layout.with_capacity(device_capacity)?;
        self.validate_primary_io_at(primary_ctx, peer_ctx, compute_stream, &dev_layout, planes)?;
        let slices = dev_layout.slice_ranges(phys_block_idx, valid_tokens)?;
        let total_bytes = self.layout.block_payload_bytes(valid_tokens)?;

        if let Some(existing) = self.index.peek(&chunk_id) {
            if existing.valid_tokens != valid_tokens || existing.payload_bytes != total_bytes {
                return Err(bad_request(format!(
                    "chunk already parked with {} tokens ({} B), cannot re-park with {valid_tokens} tokens ({total_bytes} B)",
                    existing.valid_tokens, existing.payload_bytes
                )));
            }
            let touched = self.index.touch(&chunk_id).expect("checked resident");
            return Ok(ParkOutcome {
                slot_idx: touched.slot_idx,
                already_cached: true,
                spilled: None,
            });
        }

        for slice in &slices {
            let (buf, base) = planes[slice.plane_idx];
            let off = base
                .checked_add(slice.byte_offset)
                .ok_or_else(|| bad_request("plane base + slice byte_offset overflows usize"))?;
            let _ = buf.range(off, slice.byte_len)?;
        }

        // Order peer_stream behind primary compute BEFORE mutating LRU state or spilling any
        // victim, so capture-window or stream-wait errors fail atomically with zero state loss.
        compute_stream.record(&self.primary_ready_event)?;
        self.peer_stream
            .wait_peer_event(&self.primary_ready_event)?;

        let mut spilled_victim_bytes = 0usize;
        let mut evicted_victim = None;
        let spilled = if self.index.is_full() {
            let captured = if capture_spill {
                let (victim_chunk_id, victim_slot) = self
                    .index
                    .peek_lru_chunk()
                    .expect("full index has LRU tail");
                spilled_victim_bytes = victim_slot.payload_bytes;
                Some(self.capture_slot_spill(peer_ctx, victim_chunk_id, victim_slot)?)
            } else {
                None
            };
            evicted_victim = self.index.pop_lru();
            captured
        } else {
            None
        };

        let Some(slot_idx) = self.index.reserve_free_slot() else {
            if let Some(victim) = evicted_victim {
                let _ = self.index.restore_evicted(victim);
            }
            return Err(bad_request(
                "no free peer slot available after LRU eviction",
            ));
        };
        let slot_offset = slot_idx * self.index.slot_stride_bytes();

        if let Err(err) =
            self.enqueue_h2p_slices_at(primary_ctx, peer_ctx, planes, &slices, slot_offset)
        {
            self.index.release_reserved_slot(slot_idx);
            if let Some(victim) = evicted_victim {
                let _ = self.index.restore_evicted(victim);
            }
            return Err(err);
        }

        if let Err(err) = self
            .index
            .commit_slot(slot_idx, chunk_id, valid_tokens, total_bytes)
        {
            self.index.release_reserved_slot(slot_idx);
            if let Some(victim) = evicted_victim {
                let _ = self.index.restore_evicted(victim);
            }
            return Err(err);
        }
        let did_spill = evicted_victim.is_some();
        if did_spill {
            self.telemetry.blocks_spilled_from_peer += 1;
            self.telemetry.bytes_spilled_from_peer += spilled_victim_bytes as u64;
        }
        self.telemetry.blocks_parked_peer += 1;
        self.telemetry.bytes_h2p += total_bytes as u64;

        Ok(ParkOutcome {
            slot_idx,
            already_cached: false,
            spilled,
        })
    }

    /// Reads the current LRU tail victim into host staging without removing it from the peer index.
    pub(crate) fn peek_and_capture_lru_spill(
        &mut self,
        peer_ctx: &CudaContext,
    ) -> Result<Option<SpilledPeerBlock>, EngError> {
        let Some((victim_chunk_id, victim_slot)) = self.index.peek_lru_chunk() else {
            return Ok(None);
        };
        self.capture_slot_spill(peer_ctx, victim_chunk_id, victim_slot)
            .map(Some)
    }

    fn capture_slot_spill(
        &mut self,
        peer_ctx: &CudaContext,
        chunk_id: ChunkId,
        victim: SlotHandle,
    ) -> Result<SpilledPeerBlock, EngError> {
        let src = self.slab.range(victim.byte_offset, victim.payload_bytes)?;
        let mut payload =
            crate::alloc_zeroed_bytes("peer_tier capture_slot_spill", victim.payload_bytes)?;
        peer_ctx.copy_to_pinned(&self.peer_stream, src, &mut self.spill_pinned, 0)?;
        self.peer_stream.record(&self.peer_done_event)?;
        self.spill_pinned.wait(&self.peer_done_event)?;
        self.spill_pinned.read(0, &mut payload)?;
        Ok(SpilledPeerBlock {
            chunk_id,
            valid_tokens: victim.valid_tokens,
            payload,
        })
    }

    /// Asynchronously recalls `chunk_id` from the peer GPU slab directly into `dst_block_idx`
    /// of the primary GPU `planes`, ordering `peer_stream` behind `primary_ready_event` and
    /// `compute_stream` behind `peer_done_event`.
    pub(crate) fn recall_to_primary(
        &mut self,
        primary_ctx: &CudaContext,
        peer_ctx: &CudaContext,
        compute_stream: &DeviceStream,
        planes: &[&DeviceBuffer],
        dst_block_idx: usize,
        chunk_id: ChunkId,
    ) -> Result<usize, EngError> {
        let based: Vec<(&DeviceBuffer, usize)> = planes.iter().map(|&b| (b, 0)).collect();
        self.recall_to_primary_at(
            primary_ctx,
            peer_ctx,
            compute_stream,
            &based,
            self.layout.capacity(),
            dst_block_idx,
            chunk_id,
        )
    }

    /// Offset- and compacted-capacity variant of [`Self::recall_to_primary`].
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn recall_to_primary_at(
        &mut self,
        primary_ctx: &CudaContext,
        peer_ctx: &CudaContext,
        compute_stream: &DeviceStream,
        planes: &[(&DeviceBuffer, usize)],
        device_capacity: usize,
        dst_phys_block_idx: usize,
        chunk_id: ChunkId,
    ) -> Result<usize, EngError> {
        let dev_layout = self.layout.with_capacity(device_capacity)?;
        self.validate_primary_io_at(primary_ctx, peer_ctx, compute_stream, &dev_layout, planes)?;
        let slot = self.index.peek(&chunk_id).ok_or_else(|| {
            EngError::Checkpoint(
                "peer_tier: requested chunk_id is not resident in PeerKvTier".into(),
            )
        })?;
        let slices = dev_layout.slice_ranges(dst_phys_block_idx, slot.valid_tokens)?;

        let mut check_src_off = 0usize;
        for slice in &slices {
            let src_off = slot.byte_offset.checked_add(check_src_off).ok_or_else(|| {
                bad_request("peer slot byte_offset + slice offset overflows usize")
            })?;
            let _ = self.slab.range(src_off, slice.byte_len)?;
            let (buf, base) = planes[slice.plane_idx];
            let dst_off = base
                .checked_add(slice.byte_offset)
                .ok_or_else(|| bad_request("plane base + slice byte_offset overflows usize"))?;
            let _ = buf.range(dst_off, slice.byte_len)?;
            check_src_off += slice.byte_len;
        }

        compute_stream.record(&self.primary_ready_event)?;
        self.peer_stream
            .wait_peer_event(&self.primary_ready_event)?;

        let mut src_off = 0usize;
        for slice in &slices {
            let src = self
                .slab
                .range(slot.byte_offset + src_off, slice.byte_len)?;
            let (buf, base) = planes[slice.plane_idx];
            let dst = buf.range(base + slice.byte_offset, slice.byte_len)?;
            primary_ctx.copy_from_peer(peer_ctx, &self.peer_stream, src, dst)?;
            src_off += slice.byte_len;
        }
        self.peer_stream.record(&self.peer_done_event)?;
        compute_stream.wait_peer_event(&self.peer_done_event)?;

        let _ = self.index.touch(&chunk_id);
        self.telemetry.blocks_recalled_peer += 1;
        self.telemetry.bytes_p2h += slot.payload_bytes as u64;
        Ok(slot.valid_tokens)
    }

    fn enqueue_h2p_slices_at(
        &self,
        primary_ctx: &CudaContext,
        peer_ctx: &CudaContext,
        planes: &[(&DeviceBuffer, usize)],
        slices: &[BlockSlice],
        slot_offset: usize,
    ) -> Result<(), EngError> {
        let mut dst_off = 0usize;
        for slice in slices {
            let (buf, base) = planes[slice.plane_idx];
            let src_off = base
                .checked_add(slice.byte_offset)
                .ok_or_else(|| bad_request("plane base + slice byte_offset overflows usize"))?;
            let src = buf.range(src_off, slice.byte_len)?;
            let dst = self.slab.range(slot_offset + dst_off, slice.byte_len)?;
            primary_ctx.copy_to_peer(peer_ctx, &self.peer_stream, src, dst)?;
            dst_off += slice.byte_len;
        }
        self.peer_stream.record(&self.peer_done_event)?;
        Ok(())
    }

    fn validate_primary_io_at(
        &self,
        primary_ctx: &CudaContext,
        peer_ctx: &CudaContext,
        compute_stream: &DeviceStream,
        dev_layout: &BlockPlaneLayout,
        planes: &[(&DeviceBuffer, usize)],
    ) -> Result<(), EngError> {
        if primary_ctx.device() != self.primary_device || peer_ctx.device() != self.peer_device {
            return Err(bad_request(
                "context device ordinals do not match PeerKvTier",
            ));
        }
        primary_ctx.check_launch_stream(compute_stream)?;
        if planes.len() != dev_layout.num_planes() {
            return Err(bad_request(format!(
                "expected {} device planes, got {}",
                dev_layout.num_planes(),
                planes.len()
            )));
        }
        for (idx, (&(buf, base), spec)) in planes.iter().zip(dev_layout.planes()).enumerate() {
            primary_ctx.owned(buf)?;
            let need = base
                .checked_add(spec.total_bytes)
                .ok_or_else(|| bad_request("plane base + total_bytes overflows usize"))?;
            if buf.bytes() < need {
                return Err(bad_request(format!(
                    "device plane {idx} has {} B, below required {} B (base {base})",
                    buf.bytes(),
                    need
                )));
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::family::kv_format::{KvFormat, KvRowShape};

    fn shape() -> KvRowShape {
        KvRowShape {
            heads_kv: 2,
            head_dim: 256,
        }
    }

    fn chunk_id(n: u8) -> ChunkId {
        let mut id = [0u8; 32];
        id[0] = n;
        id[31] = n.wrapping_mul(17);
        id
    }

    #[test]
    fn env_config_is_default_off_and_rejects_invalid_values() {
        assert_eq!(
            std::env::var("FIFI_KV_DORMANT_PEER_DEVICE"),
            Err(std::env::VarError::NotPresent)
        );
        assert_eq!(PeerTierConfig::from_env().unwrap(), None);
        assert_eq!(PeerTierConfig::from_raw(None, Some("2048")).unwrap(), None);

        let default_mib = PeerTierConfig::from_raw(Some("1"), None)
            .unwrap()
            .expect("device 1 enabled");
        assert_eq!(default_mib.device, 1);
        assert_eq!(default_mib.budget_mib, DEFAULT_PEER_BUDGET_MIB);
        assert_eq!(
            default_mib.budget_bytes().unwrap(),
            (DEFAULT_PEER_BUDGET_MIB as usize) * 1024 * 1024
        );

        let custom = PeerTierConfig::from_raw(Some(" 0 "), Some(" 512 "))
            .unwrap()
            .expect("custom MiB");
        assert_eq!(custom.device, 0);
        assert_eq!(custom.budget_mib, 512);
        assert_eq!(custom.budget_bytes().unwrap(), 512 * 1024 * 1024);

        for (dev, mib) in [
            (Some(""), None),
            (Some("-1"), None),
            (Some("gpu0"), None),
            (Some("99999999999999"), None),
            (Some("0"), Some("")),
            (Some("0"), Some("0")),
            (Some("0"), Some("-128")),
            (Some("0"), Some("four_gig")),
            (Some("0"), Some("18446744073709551615")),
        ] {
            assert!(
                matches!(
                    PeerTierConfig::from_raw(dev, mib),
                    Err(EngError::BadRequest(_))
                ),
                "expected BadRequest for ({dev:?}, {mib:?})"
            );
        }
    }

    #[test]
    fn slot_index_lru_eviction_and_touch_order() {
        let mut index = PeerSlotIndex::new(3, 4096).unwrap();
        assert_eq!(index.capacity_slots(), 3);
        assert_eq!(index.slab_bytes(), 3 * 4096);
        assert!(!index.is_full());

        let s0 = index.reserve_free_slot().unwrap();
        let h0 = index.commit_slot(s0, chunk_id(1), 128, 4096).unwrap();
        assert_eq!(h0.slot_idx, 0);
        assert_eq!(h0.byte_offset, 0);

        let s1 = index.reserve_free_slot().unwrap();
        // Duplicate chunk_id and out-of-bounds slot_idx fail closed without corrupting state.
        assert!(index.commit_slot(99, chunk_id(2), 128, 4096).is_err());
        assert!(index.commit_slot(s1, chunk_id(1), 128, 4096).is_err());
        assert_eq!(index.len(), 1);
        let h1 = index.commit_slot(s1, chunk_id(2), 128, 4096).unwrap();
        assert_eq!(h1.slot_idx, 1);

        let s2 = index.reserve_free_slot().unwrap();
        let h2 = index.commit_slot(s2, chunk_id(3), 64, 2048).unwrap();
        assert_eq!(h2.slot_idx, 2);
        assert!(index.is_full());
        assert_eq!(index.len(), 3);

        // Touch chunk 1 -> order MRU..LRU becomes [1, 3, 2], so chunk 2 is victim.
        assert_eq!(index.touch(&chunk_id(1)).unwrap().slot_idx, 0);
        let evicted = index.pop_lru().unwrap();
        assert_eq!(evicted.chunk_id, chunk_id(2));
        assert_eq!(evicted.slot_idx, 1);
        assert_eq!(evicted.byte_offset, 4096);
        assert!(!index.is_full());
        assert!(index.peek(&chunk_id(2)).is_none());

        // Re-insert chunk 4 into freed slot 1; MRU..LRU becomes [4, 1, 3], so chunk 3 is next.
        let s4 = index.reserve_free_slot().unwrap();
        assert_eq!(s4, 1);
        index.commit_slot(s4, chunk_id(4), 128, 4096).unwrap();
        assert_eq!(index.pop_lru().unwrap().chunk_id, chunk_id(3));
        assert_eq!(index.pop_lru().unwrap().chunk_id, chunk_id(1));
        assert_eq!(index.pop_lru().unwrap().chunk_id, chunk_id(4));
        assert_eq!(index.len(), 0);
        assert!(index.pop_lru().is_none());
    }

    #[test]
    fn slot_index_clear_and_remove_reset_lru_and_free_slots() {
        let mut index = PeerSlotIndex::new(3, 4096).unwrap();
        for i in 1..=3u8 {
            let s = index.reserve_free_slot().unwrap();
            index.commit_slot(s, chunk_id(i), 128, 4096).unwrap();
        }
        assert!(index.is_full());
        assert!(index.remove(&chunk_id(2)));
        assert!(!index.remove(&chunk_id(2)));
        assert_eq!(index.len(), 2);
        assert!(!index.is_full());
        assert!(index.peek(&chunk_id(2)).is_none());

        let s_new = index.reserve_free_slot().unwrap();
        index.commit_slot(s_new, chunk_id(4), 128, 4096).unwrap();
        assert!(index.is_full());

        index.clear();
        assert_eq!(index.len(), 0);
        assert!(!index.is_full());
        assert!(index.peek(&chunk_id(1)).is_none());
        assert!(index.peek(&chunk_id(3)).is_none());
        assert!(index.peek(&chunk_id(4)).is_none());
        assert!(index.pop_lru().is_none());

        for i in 10..13u8 {
            let s = index.reserve_free_slot().unwrap();
            index.commit_slot(s, chunk_id(i), 128, 4096).unwrap();
        }
        assert!(index.is_full());
        assert_eq!(index.pop_lru().unwrap().chunk_id, chunk_id(10));
    }

    #[test]
    fn slot_index_restore_evicted_preserves_lru_tail() {
        let mut index = PeerSlotIndex::new(2, 4096).unwrap();
        let s0 = index.reserve_free_slot().unwrap();
        index.commit_slot(s0, chunk_id(1), 128, 4096).unwrap();
        let s1 = index.reserve_free_slot().unwrap();
        index.commit_slot(s1, chunk_id(2), 128, 4096).unwrap();
        assert_eq!(index.peek_lru_chunk().unwrap().0, chunk_id(1));

        let evicted = index.pop_lru().unwrap();
        assert_eq!(evicted.chunk_id, chunk_id(1));
        index.restore_evicted(evicted).unwrap();
        assert!(index.is_full());
        assert_eq!(index.peek_lru_chunk().unwrap().0, chunk_id(1));
        assert_eq!(index.pop_lru().unwrap().chunk_id, chunk_id(1));
        assert_eq!(index.pop_lru().unwrap().chunk_id, chunk_id(2));
    }

    #[test]
    fn layout_byte_accounting_across_int8_and_asymmetric_layouts() {
        let int8_g32 = KvFormat::Int8 {
            group: 32,
            scale_bytes: 2,
        };
        let q8 = BlockPlaneLayout::symmetric(int8_g32, shape(), 1024, 128).unwrap();
        // Per token: 2 * (256 + 16 + 256 + 16) = 1088 B; 128 tokens = 139,264 B.
        let (slots, stride) = PeerSlotIndex::plan_capacity(&q8, 512 * 1024).unwrap();
        assert_eq!(stride, 139_264);
        assert_eq!(slots, 3);

        let asym = BlockPlaneLayout::new(KvFormat::F16, int8_g32, shape(), 1024, 128).unwrap();
        // Per token: 2 * (512 + 256 + 16) = 1568 B; 128 tokens = 200,704 B.
        let (asym_slots, asym_stride) = PeerSlotIndex::plan_capacity(&asym, 1024 * 1024).unwrap();
        assert_eq!(asym_stride, 200_704);
        assert_eq!(asym_slots, 5);

        assert!(matches!(
            PeerSlotIndex::plan_capacity(&q8, 0),
            Err(EngError::BadRequest(_))
        ));
        assert!(matches!(
            PeerSlotIndex::plan_capacity(&q8, stride - 1),
            Err(EngError::MemoryPlan(_))
        ));
    }

    #[test]
    fn shared_peer_budget_caps_10_layers_and_multiple_sessions_under_64_mib() {
        let int8_g32 = KvFormat::Int8 {
            group: 32,
            scale_bytes: 2,
        };
        let layout = BlockPlaneLayout::symmetric(int8_g32, shape(), 4096, 128).unwrap();
        let layouts = vec![layout.clone(); 10];
        let cfg = PeerTierConfig {
            device: 0,
            budget_mib: 64,
        };
        let budget_bytes = cfg.budget_bytes().unwrap();
        assert_eq!(budget_bytes, 64 * 1024 * 1024);

        // Single 10-layer allocation caps aggregate slab bytes at <= 64 MiB (never 10 * 64 MiB).
        let plans = plan_partitioned_capacities(&layouts, &cfg).unwrap();
        let total_slab_bytes: usize = plans.iter().map(|&(slots, stride)| slots * stride).sum();
        assert!(total_slab_bytes <= budget_bytes);
        assert!(total_slab_bytes > 0);

        // Fail closed before allocating when total budget cannot fund 1 block per stage.
        let tiny_cfg = PeerTierConfig {
            device: 0,
            budget_mib: 1,
        };
        assert!(matches!(
            plan_partitioned_capacities(&layouts, &tiny_cfg),
            Err(EngError::MemoryPlan(_))
        ));

        // Multi-session aggregate enforcement on one SharedPeerBudget:
        let shared = SharedPeerBudget::new(&cfg).unwrap();
        let (s1_plans, s1_res) = shared
            .reserve_partitioned_with_cap(&layouts, Some(32 * 1024 * 1024))
            .unwrap();
        let s1_bytes: usize = s1_plans.iter().map(|&(s, st)| s * st).sum();
        assert!(s1_bytes <= 32 * 1024 * 1024);
        assert_eq!(shared.allocated_bytes(), s1_bytes);

        let (s2_plans, _s2_res) = shared
            .reserve_partitioned_with_cap(&layouts, Some(32 * 1024 * 1024))
            .unwrap();
        let s2_bytes: usize = s2_plans.iter().map(|&(s, st)| s * st).sum();
        assert!(s1_bytes + s2_bytes <= budget_bytes);
        assert_eq!(shared.allocated_bytes(), s1_bytes + s2_bytes);

        // Session 3 requesting another 32 MiB must fail closed with MemoryPlan.
        assert!(matches!(
            shared.reserve_partitioned_with_cap(&layouts, Some(32 * 1024 * 1024)),
            Err(EngError::MemoryPlan(_))
        ));

        // Dropping Session 1 releases its aggregate reservation for Session 3.
        drop(s1_res);
        assert_eq!(shared.allocated_bytes(), s2_bytes);
        let (_s3_plans, _s3_res) = shared
            .reserve_partitioned_with_cap(&layouts, Some(32 * 1024 * 1024))
            .unwrap();
        assert!(shared.allocated_bytes() <= budget_bytes);
    }
}

#[cfg(all(test, feature = "native-cuda"))]
mod cuda_tests {
    use super::*;
    use crate::family::kv_format::{KvFormat, KvRowShape};
    use crate::family::parking::{
        PARK_FORMAT_VERSION, ParkIdentity, ParkKey, ParkProfile, ParkStore, ParkedPayload,
    };
    use crate::kernels::cuda::{device_count, device_present};

    fn int8_g32_layout(capacity: usize, block_tokens: usize) -> BlockPlaneLayout {
        let fmt = KvFormat::Int8 {
            group: 32,
            scale_bytes: 2,
        };
        let shape = KvRowShape {
            heads_kv: 2,
            head_dim: 256,
        };
        BlockPlaneLayout::symmetric(fmt, shape, capacity, block_tokens).unwrap()
    }

    fn open_primary_and_peer_tier(
        layout: BlockPlaneLayout,
        capacity_slots: usize,
    ) -> (CudaContext, CudaContext, PeerKvTier, &'static str) {
        let primary = CudaContext::new().expect("primary CUDA context");
        let count = device_count().expect("device count");
        if count >= 2 {
            let facts = peer::probe_device_set(&[0, 1]).expect("probe [0, 1]");
            if facts[0].can_access[1] && facts[1].can_access[0] {
                let peer_ctx = CudaContext::peer_storage_on(1).expect("peer context on device 1");
                let tier = PeerKvTier::with_slots(&primary, &peer_ctx, layout, capacity_slots)
                    .expect("multi-GPU PeerKvTier on [0, 1]");
                return (primary, peer_ctx, tier, "p2p-device-0-1");
            }
        }
        eprintln!(
            "peer_tier: device_count={count} has no P2P pair; exercising two-context loopback on device 0"
        );
        let peer_ctx = CudaContext::peer_storage_on(0).expect("loopback peer context on device 0");
        let tier = PeerKvTier::with_slots_loopback(&primary, &peer_ctx, layout, capacity_slots)
            .expect("loopback PeerKvTier on device 0");
        (primary, peer_ctx, tier, "loopback-device-0")
    }

    fn alloc_planes(ctx: &CudaContext, layout: &BlockPlaneLayout) -> Vec<DeviceBuffer> {
        layout
            .planes()
            .iter()
            .map(|spec| ctx.allocate(spec.total_bytes).expect("allocate KV plane"))
            .collect()
    }

    fn pattern_bytes(len: usize, seed: u8) -> Vec<u8> {
        (0..len)
            .map(|i| {
                ((i as u64).wrapping_mul(131).wrapping_add(u64::from(seed)) ^ ((i >> 8) as u64))
                    as u8
            })
            .collect()
    }

    fn write_block_pattern(
        layout: &BlockPlaneLayout,
        stream: &DeviceStream,
        planes: &[&DeviceBuffer],
        block_idx: usize,
        valid_tokens: usize,
        seed: u8,
    ) -> Vec<Vec<u8>> {
        let slices = layout.slice_ranges(block_idx, valid_tokens).unwrap();
        let mut expected = Vec::with_capacity(slices.len());
        for (idx, slice) in slices.iter().enumerate() {
            let bytes = pattern_bytes(slice.byte_len, seed.wrapping_add((idx as u8) * 19));
            planes[slice.plane_idx]
                .write_at(stream, slice.byte_offset, &bytes)
                .unwrap();
            expected.push(bytes);
        }
        expected
    }

    fn read_block_slices(
        layout: &BlockPlaneLayout,
        stream: &DeviceStream,
        planes: &[&DeviceBuffer],
        block_idx: usize,
        valid_tokens: usize,
    ) -> Vec<Vec<u8>> {
        let slices = layout.slice_ranges(block_idx, valid_tokens).unwrap();
        slices
            .iter()
            .map(|slice| {
                let mut buf = vec![0u8; slice.byte_len];
                planes[slice.plane_idx]
                    .read_at(stream, slice.byte_offset, &mut buf)
                    .unwrap();
                buf
            })
            .collect()
    }

    fn zero_block(
        layout: &BlockPlaneLayout,
        stream: &DeviceStream,
        planes: &[&DeviceBuffer],
        block_idx: usize,
        valid_tokens: usize,
    ) {
        for slice in layout.slice_ranges(block_idx, valid_tokens).unwrap() {
            planes[slice.plane_idx]
                .zero_at(stream, slice.byte_offset, slice.byte_len)
                .unwrap();
        }
    }

    fn chunk_id_for(tag: u8) -> ChunkId {
        let mut id = [0u8; 32];
        id[0] = tag;
        id[15] = 0xA5;
        id[31] = tag.wrapping_mul(37);
        id
    }

    #[test]
    fn production_constructor_refuses_same_device_fail_closed() {
        if !device_present("peer_tier::production_constructor_refuses_same_device_fail_closed") {
            return;
        }
        let layout = int8_g32_layout(512, 128);
        let primary = CudaContext::new().expect("primary context");
        let peer_ctx = CudaContext::peer_storage_on(0).expect("peer context on device 0");
        let err = PeerKvTier::with_slots(&primary, &peer_ctx, layout, 2)
            .err()
            .expect("same-device production PeerKvTier must refuse");
        assert!(
            matches!(err, EngError::BadRequest(ref msg) if msg.contains("distinct P2P devices")),
            "unexpected error: {err:?}"
        );
    }

    #[test]
    fn peer_tier_evicts_zeros_and_recalls_int8g32_bit_exact() {
        if !device_present("peer_tier::peer_tier_evicts_zeros_and_recalls_int8g32_bit_exact") {
            return;
        }
        let layout = int8_g32_layout(512, 128);
        let (primary, peer_ctx, mut tier, mode) = open_primary_and_peer_tier(layout.clone(), 2);
        let compute_stream = primary.stream().expect("compute stream");
        let plane_bufs = alloc_planes(&primary, &layout);
        let planes: Vec<&DeviceBuffer> = plane_bufs.iter().collect();

        let cid0 = chunk_id_for(10);
        let expected0 = write_block_pattern(&layout, &compute_stream, &planes, 1, 128, 0x11);
        let park = tier
            .evict_from_primary(
                &primary,
                &peer_ctx,
                &compute_stream,
                &planes,
                1,
                128,
                cid0,
                true,
            )
            .expect("evict block 1 to peer tier");
        assert!(!park.already_cached);
        assert!(park.spilled.is_none());

        // Order primary compute stream behind peer copy before zeroing primary block 1.
        tier.sync_compute_to_peer_done(&compute_stream)
            .expect("sync compute behind peer copy");
        zero_block(&layout, &compute_stream, &planes, 1, 128);
        let zeroed = read_block_slices(&layout, &compute_stream, &planes, 1, 128);
        for slice in &zeroed {
            assert!(slice.iter().all(|&b| b == 0), "block must be zeroed");
        }

        // Recall back into a different hot block slot (block 2) and verify bit-exact match.
        let recalled_tokens = tier
            .recall_to_primary(&primary, &peer_ctx, &compute_stream, &planes, 2, cid0)
            .expect("recall from peer tier");
        assert_eq!(recalled_tokens, 128);
        let got = read_block_slices(&layout, &compute_stream, &planes, 2, 128);
        assert_eq!(got, expected0, "{mode}: recalled slices must be bit-exact");

        let stats = tier.telemetry();
        let block_bytes = layout.block_payload_bytes(128).unwrap() as u64;
        assert_eq!(stats.blocks_parked_peer, 1);
        assert_eq!(stats.blocks_recalled_peer, 1);
        assert_eq!(stats.blocks_spilled_from_peer, 0);
        assert_eq!(stats.bytes_h2p, block_bytes);
        assert_eq!(stats.bytes_p2h, block_bytes);
        eprintln!("PEER_TIER_ROUNDTRIP_PASS mode={mode} bytes={block_bytes}");
    }

    #[test]
    fn peer_tier_capacity_overflow_spills_lru_victim_and_recalls_both_bit_exact() {
        if !device_present(
            "peer_tier::peer_tier_capacity_overflow_spills_lru_victim_and_recalls_both_bit_exact",
        ) {
            return;
        }
        let layout = int8_g32_layout(512, 128);
        let (primary, peer_ctx, mut tier, mode) = open_primary_and_peer_tier(layout.clone(), 2);
        let compute_stream = primary.stream().expect("compute stream");
        let plane_bufs = alloc_planes(&primary, &layout);
        let planes: Vec<&DeviceBuffer> = plane_bufs.iter().collect();

        let cid0 = chunk_id_for(1);
        let cid1 = chunk_id_for(2);
        let cid2 = chunk_id_for(3);

        let expected0 = write_block_pattern(&layout, &compute_stream, &planes, 0, 128, 0x21);
        let expected1 = write_block_pattern(&layout, &compute_stream, &planes, 1, 128, 0x43);
        let expected2 = write_block_pattern(&layout, &compute_stream, &planes, 2, 96, 0x65);

        // Park block 0 and block 1 (peer tier capacity = 2).
        tier.evict_from_primary(
            &primary,
            &peer_ctx,
            &compute_stream,
            &planes,
            0,
            128,
            cid0,
            true,
        )
        .unwrap();
        tier.evict_from_primary(
            &primary,
            &peer_ctx,
            &compute_stream,
            &planes,
            1,
            128,
            cid1,
            true,
        )
        .unwrap();

        // Touch block 0 via recall so block 1 becomes the LRU victim.
        tier.sync_compute_to_peer_done(&compute_stream).unwrap();
        zero_block(&layout, &compute_stream, &planes, 0, 128);
        tier.recall_to_primary(&primary, &peer_ctx, &compute_stream, &planes, 0, cid0)
            .unwrap();

        // Park block 2 (partial 96 tokens): overflows capacity and must spill block 1 (LRU).
        let park2 = tier
            .evict_from_primary(
                &primary,
                &peer_ctx,
                &compute_stream,
                &planes,
                2,
                96,
                cid2,
                true,
            )
            .unwrap();
        assert!(!park2.already_cached);
        let spilled = park2
            .spilled
            .expect("LRU victim block 1 must spill to host");
        assert_eq!(spilled.chunk_id, cid1);
        assert_eq!(spilled.valid_tokens, 128);
        assert!(!tier.contains(&cid1));
        assert!(tier.contains(&cid0));
        assert!(tier.contains(&cid2));

        // Park spilled victim payload in ParkStore, restore it, and verify bit-exact unpack.
        let payload_bytes = spilled.payload.len();
        let mut store = ParkStore::new((payload_bytes * 2) as u64);
        let key = ParkKey {
            identity: ParkIdentity {
                model: cid1,
                template: [0x11; 32],
                cache_config: [0x22; 32],
                format: PARK_FORMAT_VERSION,
                profile: ParkProfile::Q8,
                images: Vec::new(),
            },
            tokens: vec![1],
        };
        assert!(store.park(
            key.clone(),
            ParkedPayload {
                state: Vec::new(),
                kv_rows: spilled.payload,
            }
        ));
        let (_, restored) = store.restore(&key.tokens, &key.identity).unwrap();
        let unpacked = layout.unpack_block_slices(128, &restored.kv_rows).unwrap();
        for (idx, (_, _, slice_bytes)) in unpacked.iter().enumerate() {
            assert_eq!(*slice_bytes, expected1[idx].as_slice());
        }

        // Zero primary blocks 0 and 2 and recall both from PeerKvTier bit-exact.
        tier.sync_compute_to_peer_done(&compute_stream).unwrap();
        zero_block(&layout, &compute_stream, &planes, 0, 128);
        zero_block(&layout, &compute_stream, &planes, 2, 96);

        assert_eq!(
            tier.recall_to_primary(&primary, &peer_ctx, &compute_stream, &planes, 0, cid0)
                .unwrap(),
            128
        );
        assert_eq!(
            tier.recall_to_primary(&primary, &peer_ctx, &compute_stream, &planes, 2, cid2)
                .unwrap(),
            96
        );
        assert_eq!(
            read_block_slices(&layout, &compute_stream, &planes, 0, 128),
            expected0
        );
        assert_eq!(
            read_block_slices(&layout, &compute_stream, &planes, 2, 96),
            expected2
        );

        let stats = tier.telemetry();
        let full_bytes = layout.block_payload_bytes(128).unwrap() as u64;
        let partial_bytes = layout.block_payload_bytes(96).unwrap() as u64;
        assert_eq!(stats.blocks_parked_peer, 3);
        assert_eq!(stats.blocks_recalled_peer, 3);
        assert_eq!(stats.blocks_spilled_from_peer, 1);
        assert_eq!(stats.bytes_h2p, 2 * full_bytes + partial_bytes);
        assert_eq!(stats.bytes_p2h, 2 * full_bytes + partial_bytes);
        assert_eq!(stats.bytes_spilled_from_peer, full_bytes);
        eprintln!("PEER_TIER_SPILLOVER_PASS mode={mode} spilled_bytes={full_bytes}");
    }

    #[test]
    fn peer_tier_offset_compacted_planes_and_clear_bit_exact() {
        if !device_present("peer_tier::peer_tier_offset_compacted_planes_and_clear_bit_exact") {
            return;
        }
        // Full layout has capacity 512, while compacted primary device buffers hold capacity 256
        // with K codes+scales packed in one buffer and V codes+scales packed in one buffer.
        let full_layout = int8_g32_layout(512, 128);
        let compact_cap = 256usize;
        let compact_layout = full_layout.with_capacity(compact_cap).unwrap();
        let (primary, peer_ctx, mut tier, mode) =
            open_primary_and_peer_tier(full_layout.clone(), 2);
        let compute_stream = primary.stream().expect("compute stream");

        let code_bytes = compact_layout.planes()[0].total_bytes;
        let scale_bytes = compact_layout.planes()[1].total_bytes;
        let k_buf = primary.allocate(code_bytes + scale_bytes).unwrap();
        let v_buf = primary.allocate(code_bytes + scale_bytes).unwrap();
        let offset_planes = [
            (&k_buf, 0usize),
            (&k_buf, code_bytes),
            (&v_buf, 0usize),
            (&v_buf, code_bytes),
        ];

        let slices = compact_layout.slice_ranges(0, 128).unwrap();
        let mut expected = Vec::with_capacity(slices.len());
        for (idx, slice) in slices.iter().enumerate() {
            let bytes = pattern_bytes(slice.byte_len, 0x71_u8.wrapping_add((idx as u8) * 13));
            let (buf, base) = offset_planes[slice.plane_idx];
            buf.write_at(&compute_stream, base + slice.byte_offset, &bytes)
                .unwrap();
            expected.push(bytes);
        }

        let cid = chunk_id_for(44);
        let park = tier
            .evict_from_primary_at(
                &primary,
                &peer_ctx,
                &compute_stream,
                &offset_planes,
                compact_cap,
                0,
                128,
                cid,
                true,
            )
            .unwrap();
        assert!(!park.already_cached);
        tier.sync_compute_to_peer_done(&compute_stream).unwrap();
        for slice in &slices {
            let (buf, base) = offset_planes[slice.plane_idx];
            buf.zero_at(&compute_stream, base + slice.byte_offset, slice.byte_len)
                .unwrap();
        }

        // Recall into compacted physical block 1.
        let recalled = tier
            .recall_to_primary_at(
                &primary,
                &peer_ctx,
                &compute_stream,
                &offset_planes,
                compact_cap,
                1,
                cid,
            )
            .unwrap();
        assert_eq!(recalled, 128);
        let dst_slices = compact_layout.slice_ranges(1, 128).unwrap();
        for (idx, slice) in dst_slices.iter().enumerate() {
            let (buf, base) = offset_planes[slice.plane_idx];
            let mut got = vec![0u8; slice.byte_len];
            buf.read_at(&compute_stream, base + slice.byte_offset, &mut got)
                .unwrap();
            assert_eq!(
                got, expected[idx],
                "{mode}: compacted offset recall mismatch"
            );
        }

        tier.clear();
        assert_eq!(tier.len(), 0);
        assert!(!tier.contains(&cid));
        assert_eq!(tier.telemetry(), PeerTierTelemetry::default());
    }

    #[test]
    fn shared_peer_pool_partitions_10_layers_and_multiple_sessions_under_aggregate_budget() {
        if !device_present(
            "peer_tier::shared_peer_pool_partitions_10_layers_and_multiple_sessions_under_aggregate_budget",
        ) {
            return;
        }
        let primary = CudaContext::new().expect("primary context");
        let count = device_count().expect("device count");
        let use_p2p = if count >= 2 {
            let facts = peer::probe_device_set(&[0, 1]).expect("probe [0, 1]");
            facts[0].can_access[1] && facts[1].can_access[0]
        } else {
            false
        };
        let cfg = PeerTierConfig {
            device: if use_p2p { 1 } else { 0 },
            budget_mib: 64,
        };
        let budget_bytes = cfg.budget_bytes().unwrap();
        let layout = int8_g32_layout(512, 128);
        let layouts = vec![layout; 10];
        let pool = SharedPeerPool::get_or_open(primary.device(), &cfg).expect("shared peer pool");
        let pool_again =
            SharedPeerPool::get_or_open(primary.device(), &cfg).expect("shared peer pool reuse");
        assert!(
            Rc::ptr_eq(&pool, &pool_again),
            "second session on same device pair must reuse one SharedPeerPool (respecting MAX_LEASES=2)"
        );

        let s1_tiers = if use_p2p {
            pool.allocate_shared_tiers(&primary, &layouts, Some(32 * 1024 * 1024))
                .unwrap()
        } else {
            pool.allocate_shared_tiers_loopback(&primary, &layouts, Some(32 * 1024 * 1024))
                .unwrap()
        };
        let s1_total: usize = s1_tiers.iter().map(PeerKvTier::slab_bytes).sum();
        assert!(s1_total <= 32 * 1024 * 1024);
        assert_eq!(pool.budget().allocated_bytes(), s1_total);

        let s2_tiers = if use_p2p {
            pool_again
                .allocate_shared_tiers(&primary, &layouts, Some(32 * 1024 * 1024))
                .unwrap()
        } else {
            pool_again
                .allocate_shared_tiers_loopback(&primary, &layouts, Some(32 * 1024 * 1024))
                .unwrap()
        };
        let s2_total: usize = s2_tiers.iter().map(PeerKvTier::slab_bytes).sum();
        assert!(s1_total + s2_total <= budget_bytes);
        assert_eq!(pool.budget().allocated_bytes(), s1_total + s2_total);

        let overflow = if use_p2p {
            pool_again.allocate_shared_tiers(&primary, &layouts, Some(32 * 1024 * 1024))
        } else {
            pool_again.allocate_shared_tiers_loopback(&primary, &layouts, Some(32 * 1024 * 1024))
        };
        assert!(matches!(overflow, Err(EngError::MemoryPlan(_))));

        drop(s1_tiers);
        assert_eq!(pool.budget().allocated_bytes(), s2_total);
        drop(s2_tiers);
        assert_eq!(pool.budget().allocated_bytes(), 0);
    }
}
