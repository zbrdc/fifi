//! The cell geometry of a sliding-window layer's KV cache. A layer that attends to the last
//! `window` positions needs `window + rows - 1` cells, not the whole context. Position `p` lives in
//! cell `p % ring`. A layer without a window keeps `cell = position`. The kernels take the same
//! `ring` number (`kv8_append`, `attn_decode_gemma`). The host side (plane sizes, the cells a
//! snapshot copies) reads the number from here, so a family states its window once.

// The snapshot and append rules below are read by the CUDA Bolt executor; portable builds keep
// them for the unit tests.
#![cfg_attr(
    not(any(test, all(feature = "native-cuda", target_os = "linux"))),
    allow(
        dead_code,
        reason = "only the CUDA Bolt executor reads the ring geometry"
    )
)]

use std::ops::Range;

use super::spec::{AttentionKind, FamilySpec};

/// The cells a sliding layer needs for at most `rows` tokens in one append. The count is the window
/// plus the rows, less the one position both count. An overflowing sum yields `None`. This is the
/// one formula of the ring size and of the admission check below.
pub(crate) fn ring_cells(window: usize, rows: usize) -> Option<usize> {
    window.checked_add(rows.max(1))?.checked_sub(1)
}

/// Whether a ring of `ring` cells over a plane of `cells` holds a window of `window` positions
/// while `rows` are appended at once. Ring 0 is a linear plane and always fits. The attention
/// kernels and the host share this rule.
#[cfg_attr(not(feature = "native-cuda"), allow(dead_code))]
pub(crate) fn ring_admits(ring: usize, window: usize, rows: usize, cells: usize) -> bool {
    ring == 0
        || (window > 0
            && ring <= cells
            && ring_cells(window, rows).is_some_and(|need| ring >= need))
}

/// The cache geometry of one layer kind.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct KvRing {
    /// Positions a query can reach, or 0 for a layer that reaches the whole context.
    window: usize,
    /// Cells a sliding layer keeps: `window + rows - 1`, or 0 for a `window` of 0.
    ring: usize,
}

/// A contiguous piece of one plane head's cells.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct CellRun {
    /// First cell of the run.
    pub(crate) cell: usize,
    /// Cells in the run.
    pub(crate) rows: usize,
}

impl KvRing {
    /// A layer that attends to every position.
    pub(crate) const LINEAR: Self = Self { window: 0, ring: 0 };

    /// A layer that attends to the last `window` positions and is fed at most `rows` tokens at a
    /// time (the widest decode step or prefill chunk). `window` 0 is the linear layer.
    pub(crate) fn sliding(window: usize, rows: usize) -> Self {
        if window == 0 {
            return Self::LINEAR;
        }
        Self {
            window,
            ring: ring_cells(window, rows).expect("a window and a row count that fit in memory"),
        }
    }

    /// Whether one append of `rows` tokens keeps the whole window of every query readable. A linear
    /// plane takes any count. A ring takes at most [`Self::widest_append`].
    pub(crate) fn admits(self, rows: usize) -> bool {
        self.ring == 0 || ring_admits(self.ring, self.window, rows, self.ring)
    }

    /// The most tokens one append may write: the ring's cells beyond the window, plus one.
    /// `usize::MAX` for a linear plane.
    pub(crate) fn widest_append(self) -> usize {
        if self.ring == 0 {
            usize::MAX
        } else {
            self.ring - self.window + 1
        }
    }

    /// The positions a query reaches, or 0 for a linear layer.
    pub(crate) fn window(self) -> usize {
        self.window
    }

    /// The bytes a plane of `kv_heads` heads holds for the kept positions of a snapshot.
    #[cfg(test)]
    pub(crate) fn kept_bytes(self, fed: usize, kv_heads: usize, unit: usize) -> usize {
        self.kept(fed).len() * kv_heads * unit
    }

    /// Whether a cache for `context` positions is smaller as a ring than as a linear plane.
    pub(crate) fn is_ring(self, context: usize) -> bool {
        self.window > 0 && self.ring < context
    }

    /// The `ring` argument of the kernels: the cell count of a ring, 0 for a linear plane.
    #[cfg_attr(not(feature = "native-cuda"), allow(dead_code))]
    pub(crate) fn kernel_ring(self, context: usize) -> usize {
        if self.is_ring(context) { self.ring } else { 0 }
    }

    /// The cells of one head's plane for `context` positions.
    pub(crate) fn cells(self, context: usize) -> usize {
        if self.is_ring(context) {
            self.ring
        } else {
            context
        }
    }

    /// The positions a snapshot of a sequence fed `fed` tokens must keep: the last `window` (all
    /// of them for a linear layer). A ring layer can only be restored at exactly `fed`, because
    /// older positions are overwritten.
    pub(crate) fn kept(self, fed: usize) -> Range<usize> {
        if self.window == 0 {
            0..fed
        } else {
            fed.saturating_sub(self.window)..fed
        }
    }

    /// The cell runs that hold the kept positions of one head, in position order. There is one run
    /// for a linear plane or a ring that has not wrapped over the positions. Wrapped positions
    /// produce two runs.
    pub(crate) fn runs(self, context: usize, fed: usize) -> Vec<CellRun> {
        let kept = self.kept(fed);
        if kept.is_empty() {
            return Vec::new();
        }
        if !self.is_ring(context) {
            return vec![CellRun {
                cell: kept.start,
                rows: kept.len(),
            }];
        }
        let first = kept.start % self.ring;
        let head = kept.len().min(self.ring - first);
        let mut runs = vec![CellRun {
            cell: first,
            rows: head,
        }];
        if head < kept.len() {
            runs.push(CellRun {
                cell: 0,
                rows: kept.len() - head,
            });
        }
        runs
    }

    /// The `(byte offset, bytes)` ranges of every kv head's kept cells in a plane laid out
    /// `[kv head][cell][unit]`, head by head, each head's runs in position order.
    pub(crate) fn plane_ranges(
        self,
        context: usize,
        fed: usize,
        kv_heads: usize,
        unit: usize,
    ) -> Vec<(usize, usize)> {
        let cells = self.cells(context);
        let runs = self.runs(context, fed);
        (0..kv_heads)
            .flat_map(|head| {
                runs.iter()
                    .map(move |run| ((head * cells + run.cell) * unit, run.rows * unit))
            })
            .collect()
    }
}

impl FamilySpec {
    /// The cache geometry of a layer of `kind` that takes at most `rows` tokens at a time.
    /// A sliding layer reaches `sliding_window` positions. Every other kind reaches the
    /// whole context.
    pub(crate) fn kv_ring(&self, kind: AttentionKind, rows: usize) -> KvRing {
        match kind {
            AttentionKind::Sliding => KvRing::sliding(self.sliding_window as usize, rows),
            _ => KvRing::LINEAR,
        }
    }
}

/// Physical KV management domain of one logical attention slot.
#[cfg_attr(
    not(test),
    allow(
        dead_code,
        reason = "staged: #171 Slice 1 SWA/global KV partition contract"
    )
)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SlotDomain {
    /// Global attention slot backed by a dense index in the managed CoW or dormant pool.
    Global { dense_index: usize },
    /// Sliding-window attention slot backed by a fixed per-session ring buffer.
    Sliding { ring: KvRing },
}

/// Partition of logical attention slots into managed global slots and fixed SWA ring slots.
///
/// The bijection maps every global slot index in `[0, total_slots)` to a dense index in
/// `[0, global_slot_count)` and maps sliding-window slots to `None`.
#[cfg_attr(
    not(test),
    allow(
        dead_code,
        reason = "staged: #171 Slice 1 SWA/global KV partition contract"
    )
)]
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct HybridSlotPartition {
    domains: Vec<SlotDomain>,
    global_slots: Vec<usize>,
    sliding_slots: Vec<usize>,
    logical_to_global: Vec<Option<usize>>,
}

#[cfg_attr(
    not(test),
    allow(
        dead_code,
        reason = "staged: #171 Slice 1 SWA/global KV partition contract"
    )
)]
impl HybridSlotPartition {
    /// Builds a partition from per-slot [`KvRing`] descriptors.
    pub(crate) fn from_rings(rings: &[KvRing]) -> Self {
        let mut domains = Vec::with_capacity(rings.len());
        let mut global_slots = Vec::new();
        let mut sliding_slots = Vec::new();
        let mut logical_to_global = Vec::with_capacity(rings.len());
        for (slot, &ring) in rings.iter().enumerate() {
            if ring.window() == 0 {
                let dense_index = global_slots.len();
                global_slots.push(slot);
                domains.push(SlotDomain::Global { dense_index });
                logical_to_global.push(Some(dense_index));
            } else {
                sliding_slots.push(slot);
                domains.push(SlotDomain::Sliding { ring });
                logical_to_global.push(None);
            }
        }
        Self {
            domains,
            global_slots,
            sliding_slots,
            logical_to_global,
        }
    }

    /// Builds a partition from optional per-slot sliding windows and the widest append width.
    pub(crate) fn from_windows(
        windows: &[Option<usize>],
        piece_rows: usize,
    ) -> Result<Self, crate::EngError> {
        if piece_rows == 0 {
            return Err(crate::EngError::BadRequest(
                "hybrid slot partition piece_rows must be positive".to_owned(),
            ));
        }
        let mut rings = Vec::with_capacity(windows.len());
        for (slot, window) in windows.iter().copied().enumerate() {
            match window {
                None => rings.push(KvRing::LINEAR),
                Some(0) => {
                    return Err(crate::EngError::BadRequest(format!(
                        "hybrid slot partition slot {slot} sliding window must be positive"
                    )));
                }
                Some(w) => {
                    ring_cells(w, piece_rows).ok_or_else(|| {
                        crate::EngError::BadRequest(format!(
                            "hybrid slot partition slot {slot} ring size overflows"
                        ))
                    })?;
                    rings.push(KvRing::sliding(w, piece_rows));
                }
            }
        }
        Ok(Self::from_rings(&rings))
    }

    /// Returns the total logical attention slot count.
    pub(crate) fn total_slots(&self) -> usize {
        self.domains.len()
    }

    /// Returns the count of global attention slots managed in CoW or dormant pools.
    pub(crate) fn global_slot_count(&self) -> usize {
        self.global_slots.len()
    }

    /// Returns the count of sliding-window slots kept in fixed per-session rings.
    pub(crate) fn sliding_slot_count(&self) -> usize {
        self.sliding_slots.len()
    }

    /// Returns logical slot indices assigned to the global domain in ascending order.
    pub(crate) fn global_slots(&self) -> &[usize] {
        &self.global_slots
    }

    /// Returns logical slot indices assigned to the sliding-window domain in ascending order.
    pub(crate) fn sliding_slots(&self) -> &[usize] {
        &self.sliding_slots
    }

    /// Returns the domain assigned to `logical_slot`.
    pub(crate) fn domain(&self, logical_slot: usize) -> Option<SlotDomain> {
        self.domains.get(logical_slot).copied()
    }

    /// Maps `logical_slot` to its dense global pool index, returning `None` for sliding slots.
    pub(crate) fn logical_to_global(&self, logical_slot: usize) -> Option<usize> {
        self.logical_to_global.get(logical_slot).copied().flatten()
    }

    /// Maps a dense global pool index back to its logical attention slot.
    pub(crate) fn global_to_logical(&self, dense_global_idx: usize) -> Option<usize> {
        self.global_slots.get(dense_global_idx).copied()
    }

    /// Reports whether at least one global slot exists.
    pub(crate) fn has_global_slots(&self) -> bool {
        !self.global_slots.is_empty()
    }

    /// Reports whether at least one sliding-window slot exists.
    pub(crate) fn has_sliding_slots(&self) -> bool {
        !self.sliding_slots.is_empty()
    }

    /// Reports whether global and sliding-window slots coexist in this partition.
    pub(crate) fn is_hybrid(&self) -> bool {
        self.has_global_slots() && self.has_sliding_slots()
    }

    /// Reports whether this topology supports global CoW or dormant KV recall management.
    pub(crate) fn supports_global_cow_and_dormant(&self) -> bool {
        self.has_global_slots()
    }

    /// Computes total managed global KV bytes per position using checked multiplication.
    pub(crate) fn global_kv_bytes_per_cell(
        &self,
        cell_bytes_per_slot: u64,
    ) -> Result<u64, crate::EngError> {
        u64::try_from(self.global_slots.len())
            .ok()
            .and_then(|n| n.checked_mul(cell_bytes_per_slot))
            .ok_or_else(|| {
                crate::EngError::BadRequest(
                    "hybrid slot partition global KV bytes per cell overflows".to_owned(),
                )
            })
    }

    /// Computes total fixed sliding-window KV bytes across all sliding slots for `context`.
    pub(crate) fn sliding_fixed_kv_bytes(
        &self,
        context: usize,
        cell_bytes_per_slot: u64,
    ) -> Result<u64, crate::EngError> {
        let mut total = 0u64;
        for &slot in &self.sliding_slots {
            let SlotDomain::Sliding { ring } = self.domains[slot] else {
                continue;
            };
            let cells = u64::try_from(ring.cells(context)).map_err(|_| {
                crate::EngError::BadRequest(
                    "hybrid slot partition sliding cells overflows u64".to_owned(),
                )
            })?;
            let bytes = cells.checked_mul(cell_bytes_per_slot).ok_or_else(|| {
                crate::EngError::BadRequest(
                    "hybrid slot partition sliding KV bytes overflows".to_owned(),
                )
            })?;
            total = total.checked_add(bytes).ok_or_else(|| {
                crate::EngError::BadRequest(
                    "hybrid slot partition total sliding KV bytes overflows".to_owned(),
                )
            })?;
        }
        Ok(total)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::family::spec::NEMOTRON_BOLT_E4B;

    #[test]
    fn a_ring_keeps_the_window_plus_the_widest_step() {
        let ring = KvRing::sliding(512, 16);
        assert_eq!(ring.cells(30_464), 527);
        assert_eq!(ring.kernel_ring(30_464), 527);
        // A context no larger than the ring is a linear plane.
        assert_eq!(ring.cells(500), 500);
        assert_eq!(ring.kernel_ring(500), 0);
        assert_eq!(KvRing::LINEAR.cells(30_464), 30_464);
        assert_eq!(KvRing::LINEAR.kernel_ring(30_464), 0);
        assert_eq!(KvRing::sliding(0, 16), KvRing::LINEAR);
    }

    #[test]
    fn one_formula_sizes_the_ring_and_admits_the_append() {
        // The ring a family builds is exactly the one its widest append needs.
        let ring = KvRing::sliding(512, 8);
        assert_eq!(ring.widest_append(), 8);
        assert!(ring.admits(1) && ring.admits(8));
        // A chunk one row wider than the margin is refused, never silently wrapped.
        assert!(!ring.admits(9));
        assert!(!ring.admits(1024));
        assert_eq!(KvRing::LINEAR.widest_append(), usize::MAX);
        assert!(KvRing::LINEAR.admits(1 << 20));
        // The kernel-side rule is the same function: size, window and rows, up to the cells.
        assert!(ring_admits(519, 512, 8, 519));
        assert!(!ring_admits(518, 512, 8, 600));
        assert!(!ring_admits(601, 512, 8, 600));
        assert!(!ring_admits(600, 0, 1, 1000), "a ring needs a window");
        // Sums that overflow are a refusal, not a wrap.
        assert_eq!(ring_cells(usize::MAX, 2), None);
        assert!(!ring_admits(usize::MAX, usize::MAX, usize::MAX, usize::MAX));
        // A window past an int still sizes in usize; the kernel's long long check admits it only
        // while the ring and the cells are as large.
        assert_eq!(ring_cells((1 << 31) + 8, 1), Some((1 << 31) + 8));
        assert!(!ring_admits(1 << 20, (1 << 31) + 8, 1, 1 << 20));
    }

    #[test]
    fn the_kept_positions_are_the_last_window() {
        let ring = KvRing::sliding(512, 1);
        assert_eq!(ring.kept(100), 0..100);
        assert_eq!(ring.kept(512), 0..512);
        assert_eq!(ring.kept(5_000), 4_488..5_000);
        assert_eq!(KvRing::LINEAR.kept(5_000), 0..5_000);
    }

    #[test]
    fn runs_split_where_the_ring_wraps_and_cover_the_kept_positions_in_order() {
        let ring = KvRing::sliding(8, 3); // 10 cells
        assert_eq!(ring.cells(100), 10);
        // Unwrapped: positions 0..5 sit in cells 0..5.
        assert_eq!(ring.runs(100, 5), vec![CellRun { cell: 0, rows: 5 }]);
        // fed 12: kept 4..12, cells 4..10 then 0..2.
        assert_eq!(
            ring.runs(100, 12),
            vec![CellRun { cell: 4, rows: 6 }, CellRun { cell: 0, rows: 2 }]
        );
        // A restore of every kept position reads each cell exactly once.
        for fed in 0..200 {
            let mut seen = [0u32; 10];
            let mut position = ring.kept(fed).start;
            for run in ring.runs(100, fed) {
                for row in 0..run.rows {
                    assert_eq!(run.cell + row, position % 10, "fed {fed}");
                    seen[run.cell + row] += 1;
                    position += 1;
                }
            }
            assert_eq!(position, fed.max(ring.kept(fed).start), "fed {fed}");
            assert!(seen.iter().all(|&count| count <= 1), "fed {fed}");
        }
    }

    #[test]
    fn a_linear_plane_keeps_the_whole_prefix_and_the_ranges_match_the_old_layout() {
        // [kv head][cell][unit] with 2 heads, 100 cells, 4 bytes a cell, 30 positions.
        let ranges = KvRing::LINEAR.plane_ranges(100, 30, 2, 4);
        assert_eq!(ranges, vec![(0, 120), (400, 120)]);
        assert_eq!(KvRing::LINEAR.kept_bytes(30, 2, 4), 240);
    }

    #[test]
    fn ring_ranges_stay_inside_the_ring_plane_and_total_the_kept_bytes() {
        let ring = KvRing::sliding(8, 3);
        let ranges = ring.plane_ranges(100, 12, 2, 4);
        // Head 1 starts 10 cells * 4 bytes in; each head has two runs.
        assert_eq!(ranges, vec![(16, 24), (0, 8), (56, 24), (40, 8)]);
        let plane_bytes = 2 * ring.cells(100) * 4;
        assert!(ranges.iter().all(|&(at, len)| at + len <= plane_bytes));
        assert_eq!(
            ranges.iter().map(|range| range.1).sum::<usize>(),
            ring.kept_bytes(12, 2, 4)
        );
    }

    #[test]
    fn the_spec_declares_the_window_and_only_sliding_layers_ring() {
        let spec = NEMOTRON_BOLT_E4B;
        let sliding = spec.kv_ring(AttentionKind::Sliding, 1);
        assert_eq!(sliding.window(), 512);
        assert_eq!(sliding.cells(30_464), 512);
        assert_eq!(spec.kv_ring(AttentionKind::Full, 1), KvRing::LINEAR);
    }

    #[test]
    fn pure_global_partition_is_identity_and_has_zero_fixed_sliding_bytes() {
        let windows = vec![None; 16];
        let part = HybridSlotPartition::from_windows(&windows, 16).expect("pure global");
        assert_eq!(part.total_slots(), 16);
        assert_eq!(part.global_slot_count(), 16);
        assert_eq!(part.sliding_slot_count(), 0);
        assert!(!part.is_hybrid());
        assert!(part.has_global_slots());
        assert!(!part.has_sliding_slots());
        assert!(part.supports_global_cow_and_dormant());
        for s in 0..16 {
            assert_eq!(part.logical_to_global(s), Some(s));
            assert_eq!(part.global_to_logical(s), Some(s));
            assert_eq!(part.domain(s), Some(SlotDomain::Global { dense_index: s }));
        }
        assert_eq!(part.sliding_fixed_kv_bytes(4096, 1024).unwrap(), 0);
        assert_eq!(part.global_kv_bytes_per_cell(1024).unwrap(), 16 * 1024);
    }

    #[test]
    fn pure_sliding_partition_disables_global_cow_and_dormant() {
        let windows = vec![Some(512); 8];
        let part = HybridSlotPartition::from_windows(&windows, 16).expect("pure sliding");
        assert_eq!(part.total_slots(), 8);
        assert_eq!(part.global_slot_count(), 0);
        assert_eq!(part.sliding_slot_count(), 8);
        assert!(!part.is_hybrid());
        assert!(!part.supports_global_cow_and_dormant());
        assert_eq!(part.global_kv_bytes_per_cell(1024).unwrap(), 0);
        assert_eq!(part.logical_to_global(0), None);
        assert_eq!(part.global_to_logical(0), None);
    }

    #[test]
    fn hybrid_muse_and_flint_partitions_preserve_global_bijection_and_budgets() {
        let muse_windows: Vec<Option<usize>> = (0..52)
            .map(|i| if (i + 1) % 4 == 0 { None } else { Some(512) })
            .collect();
        let muse = HybridSlotPartition::from_windows(&muse_windows, 16).expect("muse partition");
        assert_eq!(muse.total_slots(), 52);
        assert_eq!(muse.sliding_slot_count(), 39);
        assert_eq!(muse.global_slot_count(), 13);
        assert!(muse.is_hybrid());
        assert!(muse.supports_global_cow_and_dormant());
        assert_eq!(muse.global_slots().len(), 13);
        assert_eq!(muse.sliding_slots().len(), 39);
        assert!(muse.global_slots().windows(2).all(|w| w[0] < w[1]));
        assert!(muse.sliding_slots().windows(2).all(|w| w[0] < w[1]));
        assert_eq!(
            muse.global_slots().first().copied(),
            Some(3),
            "first global slot in muse layout"
        );
        for (slot, win) in muse_windows.iter().enumerate() {
            match win {
                None => {
                    let dense = muse.logical_to_global(slot).expect("global dense idx");
                    assert_eq!(muse.global_to_logical(dense), Some(slot));
                }
                Some(_) => assert_eq!(muse.logical_to_global(slot), None),
            }
        }
        assert_eq!(muse.global_kv_bytes_per_cell(1024).unwrap(), 13_312);
        assert_eq!(muse.sliding_fixed_kv_bytes(4096, 1024).unwrap(), 21_046_272);

        let flint_windows: Vec<Option<usize>> = (0..49)
            .map(|i| if i < 35 { Some(128) } else { None })
            .collect();
        let flint = HybridSlotPartition::from_windows(&flint_windows, 16).expect("flint partition");
        assert_eq!(flint.total_slots(), 49);
        assert_eq!(flint.sliding_slot_count(), 35);
        assert_eq!(flint.global_slot_count(), 14);
        assert!(flint.is_hybrid());
        assert_eq!(flint.global_kv_bytes_per_cell(1024).unwrap(), 14_336);
        assert_eq!(flint.sliding_fixed_kv_bytes(4096, 1024).unwrap(), 5_125_120);
    }

    #[test]
    fn hybrid_partition_rejects_invalid_windows_piece_rows_and_overflow() {
        assert!(HybridSlotPartition::from_windows(&[None], 0).is_err());
        assert!(HybridSlotPartition::from_windows(&[Some(0)], 16).is_err());
        assert!(HybridSlotPartition::from_windows(&[Some(usize::MAX)], 2).is_err());
        let part = HybridSlotPartition::from_windows(&[Some(512), None], 16).unwrap();
        assert!(part.sliding_fixed_kv_bytes(4096, u64::MAX).is_err());
    }

    #[test]
    fn sliding_fixed_budget_uses_context_when_smaller_than_ring() {
        let muse_windows: Vec<Option<usize>> = (0..52)
            .map(|i| if (i + 1) % 4 == 0 { None } else { Some(512) })
            .collect();
        let muse = HybridSlotPartition::from_windows(&muse_windows, 16).unwrap();
        assert_eq!(muse.sliding_fixed_kv_bytes(100, 1024).unwrap(), 3_993_600);
    }
}
