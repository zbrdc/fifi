//! The residency tables of the expert bank slots.
//!
//! WHAT: the generation/ledger protocol of the per-layer VRAM banks. A slot walks
//! `Free -> Filling -> Ready -> Published -> Draining -> Free`, with `Poisoned` as
//! the dead end of a fill that missed its deadline. WHY: the GPU fill and the CPU
//! serve run asynchronously, and a stale read of a swapped expert corrupts the
//! decode; the per-slot generations make every lookup self-verifying. Events are
//! plain ids and time arrives as a parameter. Driven by `TieredHost`.

use super::TieredConfig;
use crate::expert_tier::{
    BlockReaderKind, BlockSlotState, LayerBlockTable, LayerOccupancySnapshot, LogicalBlockKind,
    sum_occupancy_snapshots,
};

/// The id of one asynchronous fill event; the caller assigns them (a device
/// stream id or a plain counter) and completes them in `event_complete`.
pub type EventId = u64;

/// Why a reader holds a slot; the kinds count separately, so a drain can wait
/// for exactly the readers it must.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReaderKind {
    /// A device-side copy reading the slot as its source; short-lived.
    CopySource,
    /// A CPU expert job computing on its bytes; lives to the end of the step.
    CpuJob,
}

impl From<ReaderKind> for BlockReaderKind {
    fn from(kind: ReaderKind) -> Self {
        match kind {
            ReaderKind::CopySource => Self::CopySource,
            ReaderKind::CpuJob => Self::Compute,
        }
    }
}

/// The lifecycle state of one bank slot. `Free` is the declared default so a
/// zeroed `Slot` is a valid empty slot.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SlotState {
    #[default]
    Free,
    Filling,
    Ready,
    Published,
    Draining,
    Poisoned,
}

impl From<BlockSlotState> for SlotState {
    fn from(state: BlockSlotState) -> Self {
        match state {
            BlockSlotState::Free => Self::Free,
            BlockSlotState::Staging => Self::Filling,
            BlockSlotState::Ready => Self::Ready,
            BlockSlotState::Resident => Self::Published,
            BlockSlotState::Draining => Self::Draining,
            BlockSlotState::Poisoned => Self::Poisoned,
        }
    }
}

/// Why a residency operation failed. Every error leaves the table unchanged.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ResidencyError {
    /// `begin_fill` found no Free slot in `layer`; a victim must first be
    /// unpublished and drained.
    NoFreeSlot {
        layer: usize,
    },
    /// The expert already owns a slot of `layer` (filling, ready or published).
    AlreadyResident {
        layer: usize,
        expert: u16,
    },
    NotPublished {
        layer: usize,
        expert: u16,
    },
    BadLayer {
        layer: usize,
    },
    BadSlot {
        layer: usize,
        slot: usize,
    },
    BadExpert {
        layer: usize,
        expert: u16,
    },
    BadState {
        layer: usize,
        slot: usize,
        state: SlotState,
    },
    ReaderUnderflow {
        layer: usize,
        slot: usize,
        kind: ReaderKind,
    },
    UnknownEvent(EventId),
    Partition(String),
}

/// The residency ledger: one shared [`LayerBlockTable`] of `bank_slots_per_layer`
/// slots per layer. All scans run in layer and slot order, so every decision is
/// deterministic.
#[derive(Clone, Debug, PartialEq)]
pub struct ResidencyTable {
    cfg: TieredConfig,
    expert_bytes: u64,
    tables: Vec<LayerBlockTable>,
}

impl ResidencyTable {
    /// `cfg` should have passed `check`.
    pub fn new(cfg: &TieredConfig) -> Self {
        Self::new_with_expert_bytes(cfg, 0)
    }

    /// Constructs a residency ledger carrying real `expert_bytes` per staged/published slot for
    /// authoritative [`LayerOccupancySnapshot`] accounting.
    pub fn new_with_expert_bytes(cfg: &TieredConfig, expert_bytes: u64) -> Self {
        let tables = (0..cfg.layers)
            .map(|layer| {
                LayerBlockTable::new_indexed(
                    [0; 8],
                    LogicalBlockKind::RoutedExpert,
                    layer as u32,
                    cfg.experts,
                    cfg.bank_slots_per_layer,
                )
            })
            .collect();
        Self {
            cfg: cfg.clone(),
            expert_bytes,
            tables,
        }
    }

    /// Aggregate occupancy snapshot across all layer banks (resident, staging, draining, poisoned,
    /// pinned live, reclaimable, and transient peak bytes).
    pub fn occupancy_summary(&self) -> LayerOccupancySnapshot {
        sum_occupancy_snapshots(&self.tables)
    }

    /// Takes the lowest Free slot of `layer` for `expert` and starts a fill under
    /// `event` with the absolute deadline `deadline_ns` (nanoseconds of the
    /// injected clock). WHY: the reservation runs before the copy, so two experts
    /// can never share one slot.
    pub fn begin_fill(
        &mut self,
        layer: usize,
        expert: u16,
        event: EventId,
        deadline_ns: u64,
    ) -> Result<usize, ResidencyError> {
        self.check_layer(layer)?;
        if usize::from(expert) >= self.cfg.experts {
            return Err(ResidencyError::BadExpert { layer, expert });
        }
        let table = &mut self.tables[layer];
        if table.find_owned_slot(u32::from(expert)).is_some() {
            return Err(ResidencyError::AlreadyResident { layer, expert });
        }
        if table.first_free_slot().is_none() {
            return Err(ResidencyError::NoFreeSlot { layer });
        }
        let (slot, _) = table
            .stage_block_auto(
                u32::from(expert),
                self.expert_bytes,
                0,
                event,
                deadline_ns,
                0,
            )
            .map_err(|_| ResidencyError::NoFreeSlot { layer })?;
        Ok(slot)
    }

    /// Completes the fill that waits on `event`: Filling -> Ready. An event no
    /// filling slot waits on (unknown, completed, or poisoned) is refused without
    /// touching the table; with duplicate ids the lowest `(layer, slot)` wins.
    pub fn event_complete(&mut self, event: EventId) -> Result<(), ResidencyError> {
        for table in &mut self.tables {
            if table.complete_stage_event(event).is_some() {
                return Ok(());
            }
        }
        Err(ResidencyError::UnknownEvent(event))
    }

    /// Publishes every Ready slot (token boundary only): Published, generation
    /// raised by one. Returns the `(layer, expert, slot, generation)` rows in
    /// layer and slot order. WHY: readers must only see experts a whole boundary
    /// agreed on.
    pub fn publish_ready(&mut self) -> Vec<(usize, u16, usize, u64)> {
        let mut published = Vec::new();
        for (layer, table) in self.tables.iter_mut().enumerate() {
            for (id, slot, generation) in table.publish_ready_blocks() {
                published.push((layer, id.block as u16, slot, generation));
            }
        }
        published
    }

    /// Unpublishes the published slot of `expert`: the index entry is gone at
    /// once, so stale lookups miss immediately. The slot Drains until its readers
    /// release it, and is Free the moment the last one does.
    pub fn unpublish(&mut self, layer: usize, expert: u16) -> Result<(), ResidencyError> {
        self.check_layer(layer)?;
        self.tables[layer]
            .unpublish_block(u32::from(expert))
            .map(|_| ())
            .map_err(|_| ResidencyError::NotPublished { layer, expert })
    }

    /// The `(slot, generation)` of a published `expert` of `layer`; `None` for an
    /// unknown, unpinned or unpublished expert. A generation older than the
    /// returned one can never be a valid read again.
    pub fn lookup(&self, layer: usize, expert: u16) -> Option<(usize, u64)> {
        self.tables.get(layer)?.lookup_published(u32::from(expert))
    }

    /// Registers a reader of `kind` on a Published slot. Only a published slot
    /// can be read: a filling or ready slot may still change hands, and a drained
    /// slot may already hold the bytes of the next expert.
    pub fn acquire(
        &mut self,
        layer: usize,
        slot: usize,
        kind: ReaderKind,
    ) -> Result<(), ResidencyError> {
        let state = self.slot_state(layer, slot)?;
        if state != SlotState::Published {
            return Err(ResidencyError::BadState { layer, slot, state });
        }
        self.tables[layer]
            .acquire_slot_reader(slot, kind.into(), 0)
            .map(|_| ())
            .map_err(|_| ResidencyError::BadState { layer, slot, state })
    }

    /// Drops one reader of `kind`; a Draining slot with no readers left is freed
    /// right here, which is what ends a drain without a timer.
    pub fn release(
        &mut self,
        layer: usize,
        slot: usize,
        kind: ReaderKind,
    ) -> Result<(), ResidencyError> {
        let state = self.slot_state(layer, slot)?;
        if !matches!(state, SlotState::Published | SlotState::Draining) {
            return Err(ResidencyError::BadState { layer, slot, state });
        }
        self.tables[layer]
            .release_slot_reader(slot, kind.into())
            .map(|_| ())
            .map_err(|_| ResidencyError::ReaderUnderflow { layer, slot, kind })
    }

    /// Poisons every Filling slot whose deadline lies before `now_ns` and returns
    /// the `(layer, slot)` rows in layer and slot order. WHY: a fill that missed
    /// its deadline must stop blocking its slot and must never publish stale
    /// bytes; the poison drops the index entry at once and only
    /// `reclaim_poisoned` frees the slot.
    pub fn expire(&mut self, now_ns: u64) -> Vec<(usize, usize)> {
        let mut poisoned = Vec::new();
        for (layer, table) in self.tables.iter_mut().enumerate() {
            for slot in table.expire_staging(now_ns) {
                poisoned.push((layer, slot));
            }
        }
        poisoned
    }

    /// Frees a Poisoned slot. WHY: the reclamation is an explicit caller decision,
    /// never a timeout of its own, so a late fill event cannot race it.
    pub fn reclaim_poisoned(&mut self, layer: usize, slot: usize) -> Result<(), ResidencyError> {
        let state = self.slot_state(layer, slot)?;
        if state != SlotState::Poisoned {
            return Err(ResidencyError::BadState { layer, slot, state });
        }
        self.tables[layer]
            .reclaim_poisoned(slot)
            .map(|_| ())
            .map_err(|_| ResidencyError::BadState { layer, slot, state })
    }

    /// Verifies the shared [`LayerBlockTable`] partition invariants across all layers.
    pub fn check_partition(&self) -> Result<(), ResidencyError> {
        for (layer, table) in self.tables.iter().enumerate() {
            table
                .check_invariants()
                .map_err(ResidencyError::Partition)?;
            for slot in 0..self.cfg.bank_slots_per_layer {
                if let Some(desc) = table.slot_descriptor(slot)
                    && desc.state == BlockSlotState::Staging
                    && (desc.stage_event.is_none() || desc.stage_deadline_ns.is_none())
                {
                    return Err(ResidencyError::Partition(format!(
                        "layer {layer} slot {slot} (Filling) lost its fill event"
                    )));
                }
            }
        }
        Ok(())
    }

    /// The state of one slot, for the integration wiring and the tests.
    pub fn slot_state(&self, layer: usize, slot: usize) -> Result<SlotState, ResidencyError> {
        self.check_layer(layer)?;
        if slot >= self.cfg.bank_slots_per_layer {
            return Err(ResidencyError::BadSlot { layer, slot });
        }
        self.tables[layer]
            .slot_state(slot)
            .map(SlotState::from)
            .map_err(|_| ResidencyError::BadSlot { layer, slot })
    }

    /// Direct read-only view of layer's shared [`LayerBlockTable`].
    pub fn layer_table(&self, layer: usize) -> Option<&LayerBlockTable> {
        self.tables.get(layer)
    }

    fn check_layer(&self, layer: usize) -> Result<(), ResidencyError> {
        if layer < self.cfg.layers {
            Ok(())
        } else {
            Err(ResidencyError::BadLayer { layer })
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::PolicyMode;
    use super::{
        LayerOccupancySnapshot, ReaderKind, ResidencyError, ResidencyTable, SlotState, TieredConfig,
    };

    fn table(slots: usize) -> ResidencyTable {
        let mut cfg = TieredConfig::qwen36(slots, PolicyMode::Adaptive);
        cfg.layers = 2;
        cfg.experts = 6;
        ResidencyTable::new(&cfg)
    }

    fn publish(table: &mut ResidencyTable, layer: usize, expert: u16, event: u64) -> usize {
        let slot = table.begin_fill(layer, expert, event, u64::MAX).unwrap();
        table.event_complete(event).unwrap();
        table.publish_ready();
        slot
    }

    #[test]
    fn publish_happens_only_at_the_boundary() {
        let mut table = table(2);
        table.begin_fill(0, 3, 1, u64::MAX).unwrap();
        table.event_complete(1).unwrap();
        assert_eq!(table.lookup(0, 3), None);
        assert_eq!(table.publish_ready(), &[(0, 3, 0, 1)]);
        assert_eq!(table.lookup(0, 3), Some((0, 1)));
        assert!(table.publish_ready().is_empty(), "nothing ready is left");
    }

    #[test]
    fn generations_increase_on_every_publication_of_a_slot() {
        let mut table = table(1);
        for (round, expert) in [2u16, 5, 1].into_iter().enumerate() {
            publish(&mut table, 0, expert, round as u64 + 1);
            assert_eq!(table.lookup(0, expert), Some((0, round as u64 + 1)));
            table.unpublish(0, expert).unwrap();
            assert_eq!(table.slot_state(0, 0).unwrap(), SlotState::Free);
        }
    }

    #[test]
    fn a_slot_is_not_reused_while_a_cpu_job_reads_it() {
        let mut table = table(1);
        publish(&mut table, 0, 2, 1);
        table.acquire(0, 0, ReaderKind::CpuJob).unwrap();
        table.unpublish(0, 2).unwrap();
        assert_eq!(table.slot_state(0, 0).unwrap(), SlotState::Draining);
        assert_eq!(
            table.begin_fill(0, 3, 2, u64::MAX),
            Err(ResidencyError::NoFreeSlot { layer: 0 })
        );
        table.release(0, 0, ReaderKind::CpuJob).unwrap();
        assert_eq!(table.slot_state(0, 0).unwrap(), SlotState::Free);
        assert_eq!(table.begin_fill(0, 3, 2, u64::MAX), Ok(0));
    }

    #[test]
    fn only_a_published_slot_can_be_acquired() {
        let mut table = table(1);
        table.begin_fill(0, 1, 1, u64::MAX).unwrap();
        assert_eq!(
            table.acquire(0, 0, ReaderKind::CopySource),
            Err(ResidencyError::BadState {
                layer: 0,
                slot: 0,
                state: SlotState::Filling
            })
        );
        table.event_complete(1).unwrap();
        assert_eq!(
            table.acquire(0, 0, ReaderKind::CopySource),
            Err(ResidencyError::BadState {
                layer: 0,
                slot: 0,
                state: SlotState::Ready
            })
        );
        table.publish_ready();
        table.acquire(0, 0, ReaderKind::CopySource).unwrap();
        table.unpublish(0, 1).unwrap();
        assert_eq!(
            table.acquire(0, 0, ReaderKind::CpuJob),
            Err(ResidencyError::BadState {
                layer: 0,
                slot: 0,
                state: SlotState::Draining
            })
        );
    }

    #[test]
    fn a_late_fill_poisons_the_slot_and_never_hangs() {
        let mut table = table(1);
        table.begin_fill(0, 4, 9, 100).unwrap();
        assert_eq!(table.expire(101), &[(0, 0)]);
        assert_eq!(table.slot_state(0, 0).unwrap(), SlotState::Poisoned);
        assert!(table.publish_ready().is_empty());
        assert_eq!(table.lookup(0, 4), None);
        assert_eq!(
            table.event_complete(9),
            Err(ResidencyError::UnknownEvent(9))
        );
        table.reclaim_poisoned(0, 0).unwrap();
        assert_eq!(table.slot_state(0, 0).unwrap(), SlotState::Free);
        assert_eq!(table.begin_fill(0, 5, 10, u64::MAX), Ok(0));
    }

    #[test]
    fn a_stale_lookup_is_impossible_after_unpublish() {
        let mut table = table(2);
        publish(&mut table, 1, 4, 1);
        table.acquire(1, 0, ReaderKind::CopySource).unwrap();
        assert_eq!(table.lookup(1, 4), Some((0, 1)));
        table.unpublish(1, 4).unwrap();
        assert_eq!(table.lookup(1, 4), None);
        assert_eq!(table.slot_state(1, 0).unwrap(), SlotState::Draining);
        table.release(1, 0, ReaderKind::CopySource).unwrap();
        assert_eq!(table.lookup(1, 4), None);
        assert_eq!(table.slot_state(1, 0).unwrap(), SlotState::Free);
    }

    /// The tiny deterministic LCG of the offline tests (rule 5): fixed seeds, no
    /// OS randomness.
    struct Lcg(u32);
    impl Lcg {
        fn below(&mut self, n: u32) -> u32 {
            self.0 = self.0.wrapping_mul(1_103_515_245).wrapping_add(12_345);
            (self.0 >> 8) % n
        }
    }

    #[test]
    fn partition_holds_after_every_operation() {
        let mut cfg = TieredConfig::qwen36(4, PolicyMode::Adaptive);
        cfg.layers = 3;
        cfg.experts = 16;
        let mut table = ResidencyTable::new(&cfg);
        let mut rng = Lcg(0xC0FFEE);
        let (mut now, mut next_event) = (0u64, 1u64);
        for _ in 0..5_000 {
            let before = table.clone();
            let kind = |i: u32| {
                if i.is_multiple_of(2) {
                    ReaderKind::CopySource
                } else {
                    ReaderKind::CpuJob
                }
            };
            let result = match rng.below(7) {
                0 => {
                    next_event += 1;
                    table
                        .begin_fill(
                            rng.below(4) as usize,
                            rng.below(18) as u16,
                            next_event,
                            now + u64::from(rng.below(50)),
                        )
                        .map(|_| ())
                }
                1 => table
                    .event_complete(u64::from(1 + rng.below(next_event as u32)))
                    .map(|_| ()),
                2 => {
                    for &(layer, expert, slot, generation) in &table.publish_ready() {
                        assert_eq!(
                            before.slot_state(layer, slot).unwrap(),
                            SlotState::Ready,
                            "publishes a Ready slot"
                        );
                        let desc = before
                            .layer_table(layer)
                            .unwrap()
                            .slot_descriptor(slot)
                            .unwrap();
                        assert_eq!(desc.id.block as u16, expert);
                        let prev_gen = before
                            .layer_table(layer)
                            .unwrap()
                            .slot_publish_generation(slot)
                            .unwrap();
                        assert_eq!(generation, prev_gen + 1);
                    }
                    Ok(())
                }
                3 => table.unpublish(rng.below(4) as usize, rng.below(18) as u16),
                4 => table.acquire(
                    rng.below(4) as usize,
                    rng.below(5) as usize,
                    kind(rng.below(2)),
                ),
                5 => table.release(
                    rng.below(4) as usize,
                    rng.below(5) as usize,
                    kind(rng.below(2)),
                ),
                _ => {
                    now += 40;
                    for (layer, slot) in table.expire(now) {
                        assert_eq!(table.slot_state(layer, slot).unwrap(), SlotState::Poisoned);
                    }
                    Ok(())
                }
            };
            if let Err(error) = &result {
                assert_eq!(
                    table, before,
                    "an illegal operation changed state: {error:?}"
                );
            }
            table.check_partition().unwrap();
        }
    }

    #[test]
    fn occupancy_summary_tracks_real_expert_bytes_across_lifecycle() {
        let cfg = TieredConfig {
            layers: 2,
            experts: 8,
            top_k: 2,
            bank_slots_per_layer: 3,
            mode: PolicyMode::Adaptive,
            swaps_per_token: 1.0,
            decay: 0.99,
        };
        let expert_bytes = 1_769_472u64;
        let mut table = ResidencyTable::new_with_expert_bytes(&cfg, expert_bytes);
        assert_eq!(table.occupancy_summary(), LayerOccupancySnapshot::default());

        let s0 = table.begin_fill(0, 2, 10, 100).unwrap();
        let s1 = table.begin_fill(1, 5, 11, 50).unwrap();
        let stag = table.occupancy_summary();
        assert_eq!(stag.staging_blocks, 2);
        assert_eq!(stag.staging_bytes, 2 * expert_bytes);
        assert_eq!(stag.temporary_peak_bytes, 2 * expert_bytes);

        table.event_complete(10).unwrap();
        let published = table.publish_ready();
        assert_eq!(published.len(), 1);
        let pub_snap = table.occupancy_summary();
        assert_eq!(pub_snap.resident_bytes, expert_bytes);
        assert_eq!(pub_snap.reclaimable_bytes, expert_bytes);
        assert_eq!(pub_snap.staging_bytes, expert_bytes);

        table.acquire(0, s0, ReaderKind::CpuJob).unwrap();
        let pinned = table.occupancy_summary();
        assert_eq!(pinned.pinned_live_bytes, expert_bytes);
        assert_eq!(pinned.reclaimable_bytes, 0);

        table.unpublish(0, 2).unwrap();
        let draining = table.occupancy_summary();
        assert_eq!(draining.draining_bytes, expert_bytes);
        assert_eq!(draining.pinned_live_bytes, expert_bytes);

        let expired = table.expire(60);
        assert_eq!(expired, vec![(1, s1)]);
        let poisoned = table.occupancy_summary();
        assert_eq!(poisoned.poisoned_bytes, expert_bytes);
        assert_eq!(poisoned.staging_bytes, 0);

        table.release(0, s0, ReaderKind::CpuJob).unwrap();
        let after_drain = table.occupancy_summary();
        assert_eq!(after_drain.draining_bytes, 0);
        assert_eq!(after_drain.pinned_live_bytes, 0);
        assert_eq!(after_drain.poisoned_bytes, expert_bytes);
    }
}
