//! Shared `family::step` persistent prefix adapter for the host-store disk tier.
//!
//! Bridges any model described by a validated [`StepStateLayout`] to [`HostFamily`] and
//! [`HostStoreDisk`]:
//! - [`StepDiskSnapshot`] owns a compact packed host byte buffer covering the exact active runs of
//!   `layout.slab_layout(positions)` alongside its [`PoisonChecksum`] and optional
//!   [`CheckpointPlan`] metadata.
//! - [`StepHostFamily`] implements [`HostFamily`] directly over [`StepStateLayout::slab_layout`],
//!   translating between slab byte offsets and packed host storage with zero payload copies on
//!   write and poison-filled full-coverage verification on read.
//! - [`StepPrefixPolicy`] layers checkpoint-aware evict-and-shorten promotion under bounded host
//!   memory admission and on-disk index consistency verification on top of [`HostStoreDisk`].

#![cfg_attr(not(test), allow(dead_code))]

use std::{marker::PhantomData, rc::Rc, time::Instant};

use crate::{
    EngError,
    family::{
        kv_disk::{
            Candidate, Capture, DiskTier, Held, Hit, HostFamily, HostStoreDisk,
            IndexConsistencyReport, MIN_POSITIONS, ObjectRole, PUMP_IDLE_BYTES, Reason, SlabLayout,
            SlotBytes, SnapshotView, default_host_budget, drain_bound,
        },
        session::{Kept, PrefixStore, SaveKind},
        step::layout::{
            CheckpointPlan, FIXED_STATE_KIND, POISON_BYTE, PoisonChecksum, StepStateLayout,
        },
    },
};

/// Default fixed-state role name accepted by the on-disk record envelope for recurrent slabs.
pub(crate) const DISK_FIXED_STATE_KIND: &str = "deltanet";

/// Fixed-state role names accepted by the on-disk manifest validator.
const ENVELOPE_FIXED_STATE_KINDS: &[&str] = &["deltanet", "mamba", "convolution", "adapter"];

/// One contiguous slab run mapped to its offset in a packed host buffer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct RunEntry {
    slab_start: usize,
    packed_start: usize,
    len: usize,
}

/// Non-overlapping mapping between slab offsets from [`StepStateLayout::slab_layout`] and compact
/// packed payload offsets in object order.
#[derive(Debug, Clone)]
struct RunMap {
    /// Sorted by `slab_start` for logarithmic lookup.
    by_slab: Vec<RunEntry>,
    total_bytes: usize,
}

impl RunMap {
    fn from_slab_layout(layout: &SlabLayout) -> Result<Self, EngError> {
        let mut by_slab = Vec::new();
        let mut packed_cursor = 0usize;
        for runs in &layout.objects {
            for run in runs {
                if run.bytes == 0 {
                    continue;
                }
                let _ = run.slab.checked_add(run.bytes).ok_or_else(|| {
                    EngError::MemoryPlan("step disk adapter: slab run overflows usize".to_owned())
                })?;
                let next_packed = packed_cursor.checked_add(run.bytes).ok_or_else(|| {
                    EngError::MemoryPlan(
                        "step disk adapter: packed payload length overflows usize".to_owned(),
                    )
                })?;
                by_slab.push(RunEntry {
                    slab_start: run.slab,
                    packed_start: packed_cursor,
                    len: run.bytes,
                });
                packed_cursor = next_packed;
            }
        }
        by_slab.sort_by_key(|entry| entry.slab_start);
        for pair in by_slab.windows(2) {
            if pair[0].slab_start + pair[0].len > pair[1].slab_start {
                return Err(EngError::MemoryPlan(
                    "step disk adapter: slab layout contains overlapping runs".to_owned(),
                ));
            }
        }
        Ok(Self {
            by_slab,
            total_bytes: packed_cursor,
        })
    }

    /// Translates `(slab_at, len)` inside a single run into `(entry_index, offset_in_run, packed_at)`.
    fn locate(&self, slab_at: usize, len: usize) -> Result<(usize, usize, usize), EngError> {
        let end = slab_at.checked_add(len).ok_or_else(|| {
            EngError::BadRequest("step disk adapter: slab access overflows usize".to_owned())
        })?;
        let idx = self
            .by_slab
            .partition_point(|entry| entry.slab_start <= slab_at);
        let Some(entry_idx) = idx.checked_sub(1) else {
            return Err(EngError::BadRequest(format!(
                "step disk adapter: slab offset {slab_at} precedes all active runs"
            )));
        };
        let entry = self.by_slab[entry_idx];
        let run_end = entry.slab_start + entry.len;
        if end > run_end {
            return Err(EngError::BadRequest(format!(
                "step disk adapter: slab range {slab_at}..{end} exceeds active run {}..{run_end}",
                entry.slab_start
            )));
        }
        let within = slab_at - entry.slab_start;
        Ok((entry_idx, within, entry.packed_start + within))
    }
}

/// Zero-copy [`SlotBytes`] reader translating slab offsets into a packed `Rc<Vec<u8>>`.
struct PackedSlotView {
    bytes: Rc<Vec<u8>>,
    run_map: RunMap,
}

impl SlotBytes for PackedSlotView {
    fn read(&self, at: usize, out: &mut [u8]) -> Result<(), EngError> {
        if out.is_empty() {
            return Ok(());
        }
        let (_, _, packed_at) = self.run_map.locate(at, out.len())?;
        let packed_end = packed_at + out.len();
        if packed_end > self.bytes.len() {
            return Err(EngError::BadRequest(
                "step disk adapter: packed snapshot shorter than layout run".to_owned(),
            ));
        }
        out.copy_from_slice(&self.bytes[packed_at..packed_end]);
        Ok(())
    }
}

/// Exact sum of all object byte lengths in `layout`.
pub(crate) fn exact_payload_bytes(layout: &SlabLayout) -> Result<usize, EngError> {
    let mut total = 0usize;
    for bytes in layout.object_bytes() {
        let chunk = usize::try_from(bytes).map_err(|_| {
            EngError::MemoryPlan("step disk adapter: object length overflows usize".to_owned())
        })?;
        total = total.checked_add(chunk).ok_or_else(|| {
            EngError::MemoryPlan("step disk adapter: payload length overflows usize".to_owned())
        })?;
    }
    Ok(total)
}

/// Slices `packed` into per-object byte slices matching `shape.object_bytes()`.
fn slice_objects<'a>(shape: &SlabLayout, packed: &'a [u8]) -> Result<Vec<&'a [u8]>, EngError> {
    let expected = exact_payload_bytes(shape)?;
    if packed.len() != expected {
        return Err(EngError::Checkpoint(format!(
            "step disk adapter: packed payload length {} does not match layout total {expected}",
            packed.len()
        )));
    }
    let mut parts = Vec::with_capacity(shape.objects.len());
    let mut cursor = 0usize;
    for obj_len in shape.object_bytes() {
        let len = usize::try_from(obj_len).map_err(|_| {
            EngError::MemoryPlan("step disk adapter: object length overflows usize".to_owned())
        })?;
        let end = cursor + len;
        parts.push(&packed[cursor..end]);
        cursor = end;
    }
    Ok(parts)
}

/// Slices `packed` into contiguous sub-slices matching `lengths`, failing closed on any overflow
/// or total length mismatch.
fn slice_by_lengths<'a>(packed: &'a [u8], lengths: &[usize]) -> Result<Vec<&'a [u8]>, EngError> {
    let mut expected = 0usize;
    for &len in lengths {
        expected = expected.checked_add(len).ok_or_else(|| {
            EngError::MemoryPlan("step disk adapter: slice lengths overflow usize".to_owned())
        })?;
    }
    if packed.len() != expected {
        return Err(EngError::Checkpoint(format!(
            "step disk adapter: packed payload length {} does not match expected {expected}",
            packed.len()
        )));
    }
    let mut parts = Vec::with_capacity(lengths.len());
    let mut cursor = 0usize;
    for &len in lengths {
        let end = cursor + len;
        parts.push(&packed[cursor..end]);
        cursor = end;
    }
    Ok(parts)
}

/// Returns true when a non-empty buffer consists solely of [`POISON_BYTE`].
fn is_all_poisoned(bytes: &[u8]) -> bool {
    !bytes.is_empty() && bytes.iter().all(|&byte| byte == POISON_BYTE)
}

/// Packed host snapshot for any model described by [`StepStateLayout`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct StepDiskSnapshot {
    positions: usize,
    bytes: Rc<Vec<u8>>,
    object_lengths: Vec<usize>,
    checksum: PoisonChecksum,
    checkpoint_plan: Option<CheckpointPlan>,
}

impl StepDiskSnapshot {
    /// Builds a validated snapshot from an already-packed payload buffer whose length matches
    /// `layout.slab_layout(positions)`.
    pub(crate) fn from_packed(
        layout: &StepStateLayout,
        positions: usize,
        bytes: Vec<u8>,
        checkpoint_plan: Option<CheckpointPlan>,
    ) -> Result<Self, EngError> {
        let shape = layout.slab_layout(positions)?;
        let parts = slice_objects(&shape, &bytes)?;
        if is_all_poisoned(&bytes) {
            return Err(EngError::Checkpoint(
                "step disk adapter: payload consists solely of poison sentinel bytes".to_owned(),
            ));
        }
        let object_lengths: Vec<usize> = parts.iter().map(|part| part.len()).collect();
        let checksum = PoisonChecksum::compute(positions, &parts);
        Ok(Self {
            positions,
            bytes: Rc::new(bytes),
            object_lengths,
            checksum,
            checkpoint_plan,
        })
    }

    /// Attaches [`CheckpointPlan`] metadata to an existing snapshot.
    pub(crate) fn with_checkpoint_plan(mut self, plan: CheckpointPlan) -> Self {
        self.checkpoint_plan = Some(plan);
        self
    }

    /// Packs a [`Kept`] snapshot (fixed recurrent buffers plus optional attention planes) into a
    /// checksummed [`StepDiskSnapshot`], validating `kept.rows` and total/per-part byte lengths
    /// against `layout.slab_layout(kept.rows)`.
    ///
    /// Supports both recurrent-only snapshots (when `layout.attention().is_empty()`) and full slab
    /// snapshots covering fixed state plus every attention visit.
    pub(crate) fn from_kept(layout: &StepStateLayout, kept: &Kept) -> Result<Self, EngError> {
        Self::from_kept_with_plan(layout, kept, None)
    }

    /// Like [`Self::from_kept`], attaching optional [`CheckpointPlan`] metadata.
    pub(crate) fn from_kept_with_plan(
        layout: &StepStateLayout,
        kept: &Kept,
        checkpoint_plan: Option<CheckpointPlan>,
    ) -> Result<Self, EngError> {
        let shape = layout.slab_layout(kept.rows)?;
        let expected_objects = shape.object_bytes();
        let expected_total = exact_payload_bytes(&shape)?;

        let mut total = 0usize;
        for part in &kept.parts {
            total = total.checked_add(part.len()).ok_or_else(|| {
                EngError::MemoryPlan("step disk adapter: kept payload overflows usize".to_owned())
            })?;
        }
        if total != expected_total {
            return Err(EngError::Checkpoint(format!(
                "step disk adapter: kept payload length {total} B does not match layout total {expected_total} B for {} rows",
                kept.rows
            )));
        }

        let attn_count = layout.attention().len();
        if attn_count > 0 {
            if kept.parts.len() == expected_objects.len() {
                for (idx, (part, &want)) in kept.parts.iter().zip(&expected_objects).enumerate() {
                    if part.len() as u64 != want {
                        return Err(EngError::Checkpoint(format!(
                            "step disk adapter: kept object {idx} length {} B differs from layout {want} B",
                            part.len()
                        )));
                    }
                }
            } else if layout.has_recurrent() && kept.parts.len() > expected_objects.len() {
                let fixed_parts = kept.parts.len() - attn_count;
                let fixed_len: usize = kept.parts[..fixed_parts].iter().map(Vec::len).sum();
                if fixed_len as u64 != expected_objects[0] {
                    return Err(EngError::Checkpoint(format!(
                        "step disk adapter: kept recurrent prefix length {fixed_len} B differs from layout {} B",
                        expected_objects[0]
                    )));
                }
                for (idx, (part, &want)) in kept.parts[fixed_parts..]
                    .iter()
                    .zip(&expected_objects[1..])
                    .enumerate()
                {
                    if part.len() as u64 != want {
                        return Err(EngError::Checkpoint(format!(
                            "step disk adapter: kept attention object {idx} length {} B differs from layout {want} B",
                            part.len()
                        )));
                    }
                }
            } else {
                return Err(EngError::Checkpoint(format!(
                    "step disk adapter: expected at least {} kept parts for {} rows, got {}",
                    expected_objects.len(),
                    kept.rows,
                    kept.parts.len()
                )));
            }
        }

        let mut packed = Vec::new();
        packed.try_reserve_exact(total).map_err(|_| {
            EngError::MemoryPlan(format!(
                "step disk adapter: packed kept snapshot of {total} B does not fit in host memory"
            ))
        })?;
        for part in &kept.parts {
            packed.extend_from_slice(part);
        }
        Self::from_packed(layout, kept.rows, packed, checkpoint_plan)
    }

    /// Verifies [`PoisonChecksum`] first and splits the verified bytes cleanly into
    /// `Kept { rows, parts }` matching `part_lengths`. Fails closed on any bit flip, poison-only
    /// payload, or length mismatch.
    pub(crate) fn to_kept(&self, part_lengths: &[usize]) -> Result<Kept, EngError> {
        if is_all_poisoned(&self.bytes) {
            return Err(EngError::Checkpoint(
                "step disk adapter: snapshot payload consists solely of poison sentinel bytes"
                    .to_owned(),
            ));
        }
        let obj_slices = slice_by_lengths(&self.bytes, &self.object_lengths)?;
        self.checksum.verify(self.positions, &obj_slices)?;

        let mut requested_total = 0usize;
        for &len in part_lengths {
            requested_total = requested_total.checked_add(len).ok_or_else(|| {
                EngError::MemoryPlan(
                    "step disk adapter: requested kept part lengths overflow usize".to_owned(),
                )
            })?;
        }
        if requested_total != self.bytes.len() {
            return Err(EngError::Checkpoint(format!(
                "step disk adapter: requested kept part total {requested_total} B differs from snapshot {} B",
                self.bytes.len()
            )));
        }

        let mut parts = Vec::with_capacity(part_lengths.len());
        let mut cursor = 0usize;
        for &len in part_lengths {
            let end = cursor + len;
            parts.push(self.bytes[cursor..end].to_vec());
            cursor = end;
        }
        Ok(Kept {
            rows: self.positions,
            parts,
        })
    }

    /// Consumes this snapshot after verifying [`PoisonChecksum`] and splits the verified bytes
    /// cleanly into `Kept { rows, parts }` matching `part_lengths`.
    pub(crate) fn into_kept(self, part_lengths: &[usize]) -> Result<Kept, EngError> {
        self.to_kept(part_lengths)
    }

    /// Extracts the active object runs for `positions` from a unified slab buffer (`slab`) into a
    /// compact packed snapshot.
    pub(crate) fn from_slab(
        layout: &StepStateLayout,
        positions: usize,
        slab: &[u8],
        checkpoint_plan: Option<CheckpointPlan>,
    ) -> Result<Self, EngError> {
        let shape = layout.slab_layout(positions)?;
        let total = exact_payload_bytes(&shape)?;
        let mut packed = Vec::new();
        packed.try_reserve_exact(total).map_err(|_| {
            EngError::MemoryPlan(format!(
                "step disk adapter: packed snapshot of {total} B does not fit in host memory"
            ))
        })?;
        for run in shape.flat() {
            let end = run.slab.checked_add(run.bytes).ok_or_else(|| {
                EngError::BadRequest("step disk adapter: slab run overflows usize".to_owned())
            })?;
            if end > slab.len() {
                return Err(EngError::BadRequest(format!(
                    "step disk adapter: slab length {} is shorter than run end {end}",
                    slab.len()
                )));
            }
            packed.extend_from_slice(&slab[run.slab..end]);
        }
        Self::from_packed(layout, positions, packed, checkpoint_plan)
    }

    /// Packs per-object byte slices (in `layout.slab_layout(positions)` object order) into a
    /// validated snapshot.
    pub(crate) fn from_parts(
        layout: &StepStateLayout,
        positions: usize,
        parts: &[&[u8]],
        checkpoint_plan: Option<CheckpointPlan>,
    ) -> Result<Self, EngError> {
        let shape = layout.slab_layout(positions)?;
        let expected_sizes = shape.object_bytes();
        if parts.len() != expected_sizes.len() {
            return Err(EngError::BadRequest(format!(
                "step disk adapter: expected {} objects for {positions} positions, got {}",
                expected_sizes.len(),
                parts.len()
            )));
        }
        let mut total = 0usize;
        for (idx, (part, &want)) in parts.iter().zip(&expected_sizes).enumerate() {
            if part.len() as u64 != want {
                return Err(EngError::BadRequest(format!(
                    "step disk adapter: object {idx} length {} differs from layout {want}",
                    part.len()
                )));
            }
            total = total.checked_add(part.len()).ok_or_else(|| {
                EngError::MemoryPlan("step disk adapter: payload length overflows usize".to_owned())
            })?;
        }
        let mut packed = Vec::new();
        packed.try_reserve_exact(total).map_err(|_| {
            EngError::MemoryPlan(format!(
                "step disk adapter: packed snapshot of {total} B does not fit in host memory"
            ))
        })?;
        for part in parts {
            packed.extend_from_slice(part);
        }
        Self::from_packed(layout, positions, packed, checkpoint_plan)
    }

    /// Committed positions covered by this snapshot.
    pub(crate) fn positions(&self) -> usize {
        self.positions
    }

    /// Compact packed payload bytes in object order.
    pub(crate) fn bytes(&self) -> &[u8] {
        &self.bytes
    }

    /// Byte footprint of the packed payload.
    pub(crate) fn byte_len(&self) -> u64 {
        self.bytes.len() as u64
    }

    /// Content checksum recorded when the snapshot was built.
    pub(crate) fn checksum(&self) -> PoisonChecksum {
        self.checksum
    }

    /// Optional checkpoint cadence metadata attached to this snapshot.
    pub(crate) fn checkpoint_plan(&self) -> Option<CheckpointPlan> {
        self.checkpoint_plan
    }

    /// Zero-copy per-object views in `layout.slab_layout(self.positions)` order.
    pub(crate) fn object_slices(&self, layout: &StepStateLayout) -> Result<Vec<&[u8]>, EngError> {
        let shape = layout.slab_layout(self.positions)?;
        slice_objects(&shape, &self.bytes)
    }

    /// Recomputes and verifies [`PoisonChecksum`] against `layout`.
    pub(crate) fn verify(&self, layout: &StepStateLayout) -> Result<(), EngError> {
        let parts = self.object_slices(layout)?;
        self.checksum.verify(self.positions, &parts)
    }

    /// Scatters the packed payload back into a unified `StepStateLayout` slab buffer.
    pub(crate) fn scatter_into_slab(
        &self,
        layout: &StepStateLayout,
        dst_slab: &mut [u8],
    ) -> Result<(), EngError> {
        let shape = layout.slab_layout(self.positions)?;
        let parts = slice_objects(&shape, &self.bytes)?;
        self.checksum.verify(self.positions, &parts)?;
        for (obj_idx, payload) in parts.iter().enumerate() {
            shape.scatter(obj_idx, 0, payload, &mut |offset, chunk| {
                let end = offset.checked_add(chunk.len()).ok_or_else(|| {
                    EngError::BadRequest("step disk adapter: slab write overflows usize".to_owned())
                })?;
                if end > dst_slab.len() {
                    return Err(EngError::BadRequest(format!(
                        "step disk adapter: destination slab {} B is smaller than write end {end}",
                        dst_slab.len()
                    )));
                }
                dst_slab[offset..end].copy_from_slice(chunk);
                Ok(())
            })?;
        }
        Ok(())
    }
}

/// Poison-filled landing buffer that verifies 100% non-overlapping coverage of every active run
/// before constructing a [`StepDiskSnapshot`].
pub(crate) struct StepLanding {
    positions: usize,
    buf: Vec<u8>,
    run_map: RunMap,
    /// Disjoint, sorted covered intervals `[lo, hi)` within each run in `run_map.by_slab`.
    covered: Vec<Vec<(usize, usize)>>,
}

impl StepLanding {
    fn new(positions: usize, layout: &SlabLayout, buf: Vec<u8>) -> Result<Self, EngError> {
        let run_map = RunMap::from_slab_layout(layout)?;
        if buf.len() != run_map.total_bytes {
            return Err(EngError::MemoryPlan(format!(
                "step disk adapter: landing buffer {} B != expected {} B",
                buf.len(),
                run_map.total_bytes
            )));
        }
        let covered = vec![Vec::new(); run_map.by_slab.len()];
        Ok(Self {
            positions,
            buf,
            run_map,
            covered,
        })
    }

    fn place(&mut self, slab_at: usize, part: &[u8]) -> Result<(), EngError> {
        if part.is_empty() {
            return Ok(());
        }
        let (entry_idx, within, packed_at) = self.run_map.locate(slab_at, part.len())?;
        let lo = within;
        let hi = within + part.len();
        record_disjoint_interval(&mut self.covered[entry_idx], lo, hi)?;
        self.buf[packed_at..packed_at + part.len()].copy_from_slice(part);
        Ok(())
    }

    fn verify_complete(&self, positions: usize) -> Result<(), EngError> {
        if self.positions != positions {
            return Err(EngError::Checkpoint(format!(
                "step disk adapter: landing positions {} != requested {positions}",
                self.positions
            )));
        }
        for (idx, (entry, intervals)) in self.run_map.by_slab.iter().zip(&self.covered).enumerate()
        {
            if intervals.as_slice() != [(0, entry.len)] {
                return Err(EngError::Checkpoint(format!(
                    "step disk adapter: incomplete landing on run {idx} (expected 0..{}, got {intervals:?})",
                    entry.len
                )));
            }
        }
        Ok(())
    }
}

/// Inserts `[lo, hi)` into a sorted disjoint interval list, merging touching endpoints and
/// failing closed on any overlap.
fn record_disjoint_interval(
    intervals: &mut Vec<(usize, usize)>,
    lo: usize,
    hi: usize,
) -> Result<(), EngError> {
    let pos = intervals.partition_point(|&(start, _)| start < lo);
    if pos > 0 && intervals[pos - 1].1 > lo {
        return Err(EngError::Checkpoint(format!(
            "step disk adapter: overlapping landing write {lo}..{hi} against {:?}",
            intervals[pos - 1]
        )));
    }
    if pos < intervals.len() && hi > intervals[pos].0 {
        return Err(EngError::Checkpoint(format!(
            "step disk adapter: overlapping landing write {lo}..{hi} against {:?}",
            intervals[pos]
        )));
    }
    let merge_prev = pos > 0 && intervals[pos - 1].1 == lo;
    let merge_next = pos < intervals.len() && hi == intervals[pos].0;
    match (merge_prev, merge_next) {
        (true, true) => {
            let next_hi = intervals.remove(pos).1;
            intervals[pos - 1].1 = next_hi;
        }
        (true, false) => intervals[pos - 1].1 = hi,
        (false, true) => intervals[pos].0 = lo,
        (false, false) => intervals.insert(pos, (lo, hi)),
    }
    Ok(())
}

/// [`HostFamily`] implementation for any model described by a validated [`StepStateLayout`].
pub(crate) struct StepHostFamily<P = u8> {
    label: &'static str,
    layout: StepStateLayout,
    checkpoint_plan: Option<CheckpointPlan>,
    fixed_state_kind: &'static str,
    available_override: Option<u64>,
    budget_override: Option<u64>,
    _path: PhantomData<P>,
}

impl<P> StepHostFamily<P> {
    /// Creates an adapter for `layout`, re-verifying layout invariants up front.
    pub(crate) fn new(label: &'static str, layout: StepStateLayout) -> Result<Self, EngError> {
        layout.verify_layout()?;
        Ok(Self {
            label,
            layout,
            checkpoint_plan: None,
            fixed_state_kind: DISK_FIXED_STATE_KIND,
            available_override: None,
            budget_override: None,
            _path: PhantomData,
        })
    }

    /// Attaches [`CheckpointPlan`] metadata to snapshots rebuilt by this family.
    pub(crate) fn with_checkpoint_plan(mut self, plan: CheckpointPlan) -> Self {
        self.checkpoint_plan = Some(plan);
        self
    }

    /// Sets the fixed-state kind recorded in disk manifests (must be one accepted by the disk
    /// record envelope).
    pub(crate) fn with_fixed_state_kind(mut self, kind: &'static str) -> Result<Self, EngError> {
        if !ENVELOPE_FIXED_STATE_KINDS.contains(&kind) {
            return Err(EngError::BadRequest(format!(
                "step disk adapter: fixed-state kind {kind:?} is not supported by the disk envelope"
            )));
        }
        self.fixed_state_kind = kind;
        Ok(self)
    }

    /// Overrides the host memory availability check used during landing allocation.
    pub(crate) fn with_available_override(mut self, available: Option<u64>) -> Self {
        self.available_override = available;
        self
    }

    /// Overrides the host prefix store byte budget reported to the disk tier.
    pub(crate) fn with_budget_override(mut self, budget: Option<u64>) -> Self {
        self.budget_override = budget;
        self
    }

    /// The validated [`StepStateLayout`] owned by this family.
    pub(crate) fn state_layout(&self) -> &StepStateLayout {
        &self.layout
    }

    /// Optional [`CheckpointPlan`] attached to this family.
    pub(crate) fn checkpoint_plan(&self) -> Option<CheckpointPlan> {
        self.checkpoint_plan
    }

    /// Delegates directly to [`StepStateLayout::slab_layout`] and normalizes the fixed-state role
    /// tag to the kind accepted by the disk record envelope.
    pub(crate) fn disk_slab_layout(&self, positions: usize) -> Result<SlabLayout, EngError> {
        let mut slab = self.layout.slab_layout(positions)?;
        for role in &mut slab.roles {
            if let ObjectRole::FixedState { kind } = role
                && *kind == FIXED_STATE_KIND
            {
                *kind = self.fixed_state_kind;
            }
        }
        Ok(slab)
    }

    /// Verifies `bytes` against `layout.slab_layout(positions)`, computes and verifies
    /// [`PoisonChecksum`], and reconstructs a [`StepDiskSnapshot`]. Fails closed on truncated,
    /// oversized, or poison-only buffers.
    pub(crate) fn rebuild(
        &self,
        positions: usize,
        bytes: Vec<u8>,
    ) -> Result<StepDiskSnapshot, EngError> {
        StepDiskSnapshot::from_packed(&self.layout, positions, bytes, self.checkpoint_plan)
    }

    /// Like [`Self::rebuild`], additionally asserting exact equality against `expected_checksum`.
    pub(crate) fn rebuild_verified(
        &self,
        positions: usize,
        bytes: Vec<u8>,
        expected_checksum: PoisonChecksum,
    ) -> Result<StepDiskSnapshot, EngError> {
        let snapshot = self.rebuild(positions, bytes)?;
        let parts = snapshot.object_slices(&self.layout)?;
        expected_checksum.verify(positions, &parts)?;
        Ok(snapshot)
    }
}

impl<P: PartialEq + Clone> HostFamily for StepHostFamily<P> {
    type Snapshot = StepDiskSnapshot;
    type Path = P;
    type Landing = StepLanding;

    fn view(&self, snapshot: &StepDiskSnapshot) -> Option<SnapshotView> {
        let shape = self.disk_slab_layout(snapshot.positions).ok()?;
        let expected = exact_payload_bytes(&shape).ok()?;
        if snapshot.bytes.len() != expected || snapshot.verify(&self.layout).is_err() {
            return None;
        }
        let run_map = RunMap::from_slab_layout(&shape).ok()?;
        let slot: Rc<dyn SlotBytes> = Rc::new(PackedSlotView {
            bytes: Rc::clone(&snapshot.bytes),
            run_map,
        });
        Some(SnapshotView {
            positions: snapshot.positions,
            bytes: expected as u64,
            slot,
        })
    }

    fn host_available(&self) -> Option<u64> {
        self.available_override
            .or_else(|| crate::family::mem::entry_room_bytes(self.label))
    }

    fn host_budget(&self) -> Option<u64> {
        self.budget_override
            .or_else(|| default_host_budget(self.resident_bytes()))
    }

    fn layout(&self, positions: usize) -> Result<SlabLayout, EngError> {
        self.disk_slab_layout(positions)
    }

    fn begin_landing(
        &mut self,
        _tier: &mut DiskTier,
        positions: usize,
        layout: &SlabLayout,
    ) -> Result<StepLanding, EngError> {
        if positions > self.layout.rows() {
            return Err(EngError::ContextLimit(format!(
                "{}: {positions} positions exceed layout capacity {}",
                self.label,
                self.layout.rows()
            )));
        }
        let total = exact_payload_bytes(layout)?;
        if let Some(room) = self.host_available().filter(|&room| total as u64 > room) {
            return Err(EngError::MemoryPlan(format!(
                "{}: an entry of {total} B for {positions} positions is over the {room} B of room \
                 the host has for one",
                self.label
            )));
        }
        let mut buf = Vec::new();
        buf.try_reserve_exact(total).map_err(|_| {
            EngError::MemoryPlan(format!(
                "{}: {total} B do not fit in host memory",
                self.label
            ))
        })?;
        buf.resize(total, POISON_BYTE);
        PoisonChecksum::poison_fill(&mut buf);
        StepLanding::new(positions, layout, buf)
    }

    fn place(&self, landing: &mut StepLanding, slab: usize, part: &[u8]) -> Result<(), EngError> {
        landing.place(slab, part)
    }

    fn finish_landing(
        &mut self,
        landing: StepLanding,
        positions: usize,
    ) -> Result<StepDiskSnapshot, EngError> {
        landing.verify_complete(positions)?;
        self.rebuild(positions, landing.buf)
    }
}

/// Outcome of a bounded-budget [`StepPrefixPolicy::promote_with_evict_and_shorten`] attempt.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PromoteOutcome {
    /// Host RAM already holds a prefix at least as long as any admissible disk candidate.
    RamCovers { key_len: usize },
    /// A disk checkpoint was verified and admitted into the host store.
    Promoted {
        positions: usize,
        key_len: usize,
        bytes: u64,
        evicted_entries: usize,
        /// When reservation denied a longer hit and fell back to a shorter valid checkpoint,
        /// records the longest denied candidate's committed positions.
        shortened_from: Option<usize>,
    },
    /// No admissible checkpoint could be promoted.
    Miss {
        evicted_entries: usize,
        shortened_attempts: usize,
    },
}

fn save_kind_of(capture: Capture) -> SaveKind {
    match capture {
        Capture::Tip => SaveKind::Tip,
        Capture::Periodic => SaveKind::Periodic,
    }
}

/// Checkpoint-aware promotion and startup index verification policy over [`HostStoreDisk`] and
/// [`StepHostFamily`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct StepPrefixPolicy {
    plan: CheckpointPlan,
}

impl StepPrefixPolicy {
    /// Wraps a validated [`CheckpointPlan`].
    pub(crate) fn new(plan: CheckpointPlan) -> Self {
        Self { plan }
    }

    /// Underlying checkpoint plan.
    pub(crate) fn plan(&self) -> CheckpointPlan {
        self.plan
    }

    /// Filters disk candidates for `prompt` against `CheckpointPlan` rules (`leave_tail` and, for
    /// recurrent models, exact state checkpoint validity), preserving descending `key_len` order.
    pub(crate) fn admissible_candidates(
        &self,
        candidates: &[Candidate],
        prompt_len: usize,
    ) -> Vec<Candidate> {
        let max_positions = prompt_len.saturating_sub(self.plan.leave_tail);
        if max_positions == 0 {
            return Vec::new();
        }
        let available_positions: Vec<usize> = candidates
            .iter()
            .filter_map(|candidate| {
                let positions = candidate.key_len.checked_sub(1)?;
                (positions > 0 && candidate.key_len < prompt_len).then_some(positions)
            })
            .collect();
        let mut filtered: Vec<Candidate> = candidates
            .iter()
            .filter(|candidate| {
                let Some(positions) = candidate.key_len.checked_sub(1) else {
                    return false;
                };
                if positions == 0 || candidate.key_len >= prompt_len || positions > max_positions {
                    return false;
                }
                self.plan
                    .valid_hit(positions, &available_positions, prompt_len)
                    == positions
            })
            .cloned()
            .collect();
        filtered.sort_by_key(|candidate| std::cmp::Reverse(candidate.key_len));
        filtered
    }

    /// Promotes the longest admissible disk prefix for `prompt` that fits within
    /// `host_budget_bytes`.
    ///
    /// When a full-length candidate exceeds the remaining host budget:
    /// 1. If the candidate alone cannot fit beside pinned roots, evicts nothing and falls back to
    ///    the nearest shorter valid checkpoint instead of dropping the hit to zero.
    /// 2. If evicting LRU entries from `store` frees enough budget for the candidate, evicts in
    ///    radix-LRU order until it fits, then promotes.
    /// 3. If landing allocation or integrity verification still refuses a candidate, continues to
    ///    the next shorter valid checkpoint.
    pub(crate) fn promote_with_evict_and_shorten<P: PartialEq + Clone>(
        &self,
        disk: &mut HostStoreDisk,
        family: &mut StepHostFamily<P>,
        store: &mut PrefixStore<StepDiskSnapshot, P>,
        path: &P,
        prompt: &[u32],
        host_budget_bytes: u64,
    ) -> PromoteOutcome {
        self.promote_with_evict_and_shorten_into(
            disk,
            family,
            store,
            path,
            prompt,
            host_budget_bytes,
            |_| true,
            StepDiskSnapshot::byte_len,
            |_| Ok(()),
            Ok,
        )
        .map_or(
            PromoteOutcome::Miss {
                evicted_entries: 0,
                shortened_attempts: 0,
            },
            |(outcome, _)| outcome,
        )
    }

    /// Core checkpoint-aware evict-and-shorten promotion loop parameterized over the host store's
    /// snapshot representation `S`, its byte-sizing function, host admission hook, and verified
    /// snapshot conversion. Returns `(outcome, corrupt_rejects)`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn promote_with_evict_and_shorten_into<S, P: PartialEq + Clone>(
        &self,
        disk: &mut HostStoreDisk,
        family: &mut StepHostFamily<P>,
        store: &mut PrefixStore<S, P>,
        path: &P,
        prompt: &[u32],
        host_budget_bytes: u64,
        key_len_allowed: impl Fn(usize) -> bool,
        size_of: impl Fn(&S) -> u64,
        admit: impl Fn(usize) -> Result<(), EngError>,
        convert: impl Fn(StepDiskSnapshot) -> Result<S, EngError>,
    ) -> Result<(PromoteOutcome, u64), EngError> {
        disk.tier.hit = None;
        let ram_best = store.longest_candidate_len(prompt, path).unwrap_or(0);
        let raw_candidates = disk.tier.cache.lookup_all(prompt);
        let candidates = self.admissible_candidates(&raw_candidates, prompt.len());
        let mut evicted_entries = 0usize;
        let mut shortened_attempts = 0usize;
        let mut shortened_from: Option<usize> = None;
        let mut corrupt_rejects = 0u64;

        'candidates: for candidate in candidates {
            if !key_len_allowed(candidate.key_len) {
                continue;
            }
            if ram_best >= candidate.key_len {
                return Ok((
                    PromoteOutcome::RamCovers { key_len: ram_best },
                    corrupt_rejects,
                ));
            }
            let positions = candidate.key_len - 1;
            let shape = match family.layout(positions) {
                Ok(shape) => shape,
                Err(_) => {
                    shortened_attempts += 1;
                    shortened_from.get_or_insert(positions);
                    continue;
                }
            };
            let need_bytes = match exact_payload_bytes(&shape) {
                Ok(bytes) => bytes as u64,
                Err(_) => {
                    shortened_attempts += 1;
                    shortened_from.get_or_insert(positions);
                    continue;
                }
            };

            let pinned_root_bytes: u64 = store
                .entries_lru()
                .filter(|(_, kind, _)| *kind == SaveKind::Root)
                .map(|(_, _, snap)| size_of(snap))
                .sum();
            let evictable_cap = host_budget_bytes.saturating_sub(pinned_root_bytes);
            if need_bytes > evictable_cap {
                shortened_attempts += 1;
                shortened_from.get_or_insert(positions);
                continue;
            }

            // Evict least-valuable LRU entries until `need_bytes` fits inside `host_budget_bytes`.
            let mut ram_bytes: u64 = store.snapshots().map(&size_of).sum();
            while ram_bytes.saturating_add(need_bytes) > host_budget_bytes
                && store.entries_len() > 0
            {
                if !store.evict_lru_one(None) {
                    break;
                }
                evicted_entries += 1;
                ram_bytes = store.snapshots().map(&size_of).sum();
            }
            if ram_bytes.saturating_add(need_bytes) > host_budget_bytes {
                shortened_attempts += 1;
                shortened_from.get_or_insert(positions);
                continue;
            }

            // Consult live host admission; evict LRU entries on MemoryPlan before shortening.
            let need_usize = usize::try_from(need_bytes).unwrap_or(usize::MAX);
            loop {
                match admit(need_usize) {
                    Ok(()) => break,
                    Err(EngError::MemoryPlan(_)) => {
                        if store.entries_len() > 0 && store.evict_lru_one(None) {
                            evicted_entries += 1;
                            continue;
                        }
                        shortened_attempts += 1;
                        shortened_from.get_or_insert(positions);
                        continue 'candidates;
                    }
                    Err(error) => return Err(error),
                }
            }

            let mut landing = match family.begin_landing(&mut disk.tier, positions, &shape) {
                Ok(landing) => landing,
                Err(EngError::MemoryPlan(_)) => {
                    shortened_attempts += 1;
                    shortened_from.get_or_insert(positions);
                    continue;
                }
                Err(_) => {
                    disk.tier.counters.missed += 1;
                    return Ok((
                        PromoteOutcome::Miss {
                            evicted_entries,
                            shortened_attempts,
                        },
                        corrupt_rejects,
                    ));
                }
            };

            let began = Instant::now();
            let stats = match disk
                .tier
                .read_into(&candidate, prompt, &shape, &mut |slab, part| {
                    family.place(&mut landing, slab, part)
                }) {
                Ok(stats) => stats,
                Err(removed) => {
                    if removed {
                        corrupt_rejects += 1;
                    }
                    shortened_attempts += 1;
                    shortened_from.get_or_insert(positions);
                    continue;
                }
            };

            let snapshot = match family.finish_landing(landing, positions) {
                Ok(snapshot) => snapshot,
                Err(_) => {
                    corrupt_rejects += 1;
                    disk.tier.counters.missed += 1;
                    shortened_attempts += 1;
                    shortened_from.get_or_insert(positions);
                    continue;
                }
            };

            if snapshot.verify(family.state_layout()).is_err() {
                corrupt_rejects += 1;
                disk.tier.counters.missed += 1;
                shortened_attempts += 1;
                shortened_from.get_or_insert(positions);
                continue;
            }

            let converted = match convert(snapshot) {
                Ok(converted) => converted,
                Err(_) => {
                    corrupt_rejects += 1;
                    disk.tier.counters.missed += 1;
                    shortened_attempts += 1;
                    shortened_from.get_or_insert(positions);
                    continue;
                }
            };

            let Some(&pending) = prompt[..candidate.key_len].last() else {
                continue;
            };
            match store.save_loaded(
                &prompt[..candidate.key_len],
                pending,
                path.clone(),
                save_kind_of(candidate.capture),
                converted,
            ) {
                Ok(true) => {
                    disk.tier.counters.restored += 1;
                    disk.tier.hit = Some(Hit {
                        key_len: candidate.key_len,
                        bytes: stats.bytes,
                        ms: stats.ms.max(began.elapsed().as_secs_f64() * 1000.0),
                    });
                    return Ok((
                        PromoteOutcome::Promoted {
                            positions,
                            key_len: candidate.key_len,
                            bytes: stats.bytes,
                            evicted_entries,
                            shortened_from,
                        },
                        corrupt_rejects,
                    ));
                }
                Ok(false) | Err(_) => {
                    disk.tier.counters.missed += 1;
                    shortened_attempts += 1;
                    shortened_from.get_or_insert(positions);
                }
            }
        }

        if ram_best > 0 {
            Ok((
                PromoteOutcome::RamCovers { key_len: ram_best },
                corrupt_rejects,
            ))
        } else {
            Ok((
                PromoteOutcome::Miss {
                    evicted_entries,
                    shortened_attempts,
                },
                corrupt_rejects,
            ))
        }
    }

    /// Startup and runtime disk-index consistency check: verifies every indexed manifest's
    /// referenced objects exist on disk with expected byte lengths and removes stale entries and
    /// unreferenced orphan objects cleanly.
    pub(crate) fn verify_disk_index(
        &self,
        disk: &HostStoreDisk,
    ) -> Result<IndexConsistencyReport, EngError> {
        disk.tier
            .cache
            .verify_index_consistency()
            .map_err(EngError::Checkpoint)
    }
}

/// Diagnostics counters exposed by [`StepDiskTier`].
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub(crate) struct StepDiskStats {
    pub(crate) spills: u64,
    pub(crate) promotions: u64,
    pub(crate) shortened_promotions: u64,
    pub(crate) corrupt_rejects: u64,
}

/// Computes the expected [`Kept::parts`] byte lengths for `positions`, combining any configured
/// fixed recurrent part split with per-visit attention object lengths from `layout`.
fn resolve_part_lengths(
    layout: &StepStateLayout,
    configured: &[usize],
    positions: usize,
) -> Result<Vec<usize>, EngError> {
    let shape = layout.slab_layout(positions)?;
    let object_bytes = shape.object_bytes();
    let expected_total = exact_payload_bytes(&shape)?;
    if configured.is_empty() {
        return object_bytes
            .into_iter()
            .map(|len| {
                usize::try_from(len).map_err(|_| {
                    EngError::MemoryPlan(
                        "step disk adapter: object length overflows usize".to_owned(),
                    )
                })
            })
            .collect();
    }
    let configured_sum = configured.iter().try_fold(0usize, |acc, &len| {
        acc.checked_add(len).ok_or_else(|| {
            EngError::MemoryPlan("step disk adapter: part lengths overflow usize".to_owned())
        })
    })?;
    if configured_sum == expected_total {
        return Ok(configured.to_vec());
    }
    if layout.has_recurrent()
        && !layout.attention().is_empty()
        && configured_sum == layout.recurrent_exact_bytes()
    {
        let mut parts = Vec::with_capacity(configured.len() + layout.attention().len());
        parts.extend_from_slice(configured);
        for &len in &object_bytes[1..] {
            let bytes = usize::try_from(len).map_err(|_| {
                EngError::MemoryPlan("step disk adapter: object length overflows usize".to_owned())
            })?;
            parts.push(bytes);
        }
        return Ok(parts);
    }
    Err(EngError::Checkpoint(format!(
        "step disk adapter: configured part lengths sum to {configured_sum} B, incompatible with layout total {expected_total} B for {positions} positions"
    )))
}

/// Opt-in persistent disk tier for [`crate::family::executor::SerialDecode`].
///
/// Wraps [`HostStoreDisk`], [`StepHostFamily`], [`StepPrefixPolicy`], [`StepStateLayout`], and
/// expected `Kept::parts` lengths so any `family::step` model running through `SerialDecode` gains
/// persistent NVMe prefix spill/restore, checkpoint-aware evict-and-shorten promotion, and startup
/// disk-index consistency cleanup.
pub(crate) struct StepDiskTier {
    disk: HostStoreDisk,
    family: StepHostFamily<(u64, usize)>,
    policy: StepPrefixPolicy,
    layout: StepStateLayout,
    part_lengths: Vec<usize>,
    min_positions: usize,
    host_budget_bytes: Option<u64>,
    stats: StepDiskStats,
}

impl StepDiskTier {
    /// Builds a validated [`StepDiskTier`] around an opened [`HostStoreDisk`],
    /// [`StepHostFamily`], and [`StepPrefixPolicy`].
    ///
    /// `part_lengths` specifies how packed snapshot bytes split into [`Kept::parts`]:
    /// - pass `Vec::new()` to derive part lengths dynamically from `layout.slab_layout(positions)`;
    /// - for recurrent-only layouts (`layout.attention().is_empty()`), pass the fixed part lengths
    ///   summing to `layout.recurrent_exact_bytes()`;
    /// - for hybrid layouts, pass either `Vec::new()` (one part per slab object) or the fixed
    ///   recurrent part split (summing to `layout.recurrent_exact_bytes()`), to which dynamic
    ///   attention object lengths are appended at each position count.
    pub(crate) fn new(
        disk: HostStoreDisk,
        family: StepHostFamily<(u64, usize)>,
        policy: StepPrefixPolicy,
        part_lengths: Vec<usize>,
    ) -> Result<Self, EngError> {
        let layout = family.state_layout().clone();
        layout.verify_layout()?;
        if !part_lengths.is_empty() {
            let sum = part_lengths.iter().try_fold(0usize, |acc, &len| {
                acc.checked_add(len).ok_or_else(|| {
                    EngError::MemoryPlan("step disk tier: part lengths overflow usize".to_owned())
                })
            })?;
            if layout.attention().is_empty() {
                if sum != layout.recurrent_exact_bytes() {
                    return Err(EngError::BadRequest(format!(
                        "step disk tier: part lengths sum to {sum} B, expected recurrent {} B",
                        layout.recurrent_exact_bytes()
                    )));
                }
            } else if layout.has_recurrent() {
                if sum != layout.recurrent_exact_bytes() {
                    return Err(EngError::BadRequest(format!(
                        "step disk tier: fixed part lengths sum to {sum} B, expected recurrent {} B",
                        layout.recurrent_exact_bytes()
                    )));
                }
            } else {
                return Err(EngError::BadRequest(
                    "step disk tier: pure-attention layouts derive per-position part lengths; pass empty part_lengths".to_owned(),
                ));
            }
        }
        Ok(Self {
            disk,
            family,
            policy,
            layout,
            part_lengths,
            min_positions: MIN_POSITIONS,
            host_budget_bytes: None,
            stats: StepDiskStats::default(),
        })
    }

    /// Sets the minimum committed position count required before spilling an entry to disk
    /// (clamped below at [`MIN_POSITIONS`], which the disk writer enforces).
    pub(crate) fn with_min_positions(mut self, min_positions: usize) -> Self {
        self.min_positions = min_positions.max(MIN_POSITIONS);
        self
    }

    /// Overrides the host RAM byte budget enforced during disk promotion.
    pub(crate) fn with_host_budget(mut self, budget: Option<u64>) -> Self {
        self.host_budget_bytes = budget;
        self
    }

    fn effective_host_budget(&self) -> Option<u64> {
        self.host_budget_bytes
            .or(self.disk.host_bytes)
            .or_else(|| self.family.host_budget())
    }

    /// Runs startup/runtime disk-index consistency cleanup, dropping stale manifests whose
    /// objects are missing or wrong-sized and removing unreferenced orphan objects.
    pub(crate) fn verify_startup_index(&mut self) -> Result<IndexConsistencyReport, EngError> {
        self.policy.verify_disk_index(&self.disk)
    }

    /// Converts `kept` to a verified [`StepDiskSnapshot`] and enqueues it for background disk
    /// spill when `kept.rows >= min_positions` and the disk tier admits it. Returns `Ok(false)`
    /// (non-fatal) when skipped due to minimum positions, duplicate key, paused writer, or quota.
    pub(crate) fn spill_if_eligible(
        &mut self,
        store: &PrefixStore<Kept, (u64, usize)>,
        key: &[u32],
        _path: (u64, usize),
        kind: SaveKind,
        kept: &Kept,
    ) -> Result<bool, EngError> {
        if kept.rows < self.min_positions || key.len() != kept.rows + 1 {
            return Ok(false);
        }
        if self.disk.tier.has(key) || self.disk.tier.paused(Instant::now()) {
            return Ok(false);
        }
        let snapshot =
            StepDiskSnapshot::from_kept_with_plan(&self.layout, kept, Some(self.policy.plan()))?;
        let Some(view) = self.family.view(&snapshot) else {
            return Ok(false);
        };
        if view.bytes > self.disk.tier.cache.quota_bytes() {
            return Ok(false);
        }
        let capture = match kind {
            SaveKind::Tip => Capture::Tip,
            SaveKind::Root | SaveKind::Periodic | SaveKind::Block => Capture::Periodic,
        };
        let store_bytes: u64 = store.snapshots().map(Kept::bytes).sum();
        let reason = match self.effective_host_budget() {
            Some(budget) if store_bytes > budget => Reason::Budget,
            _ => Reason::Watermark,
        };
        self.disk.tier.enqueue(Held {
            reason,
            slot: view.slot,
            key: key.to_vec(),
            capture,
            positions: view.positions,
            bytes: view.bytes,
        });
        self.stats.spills += 1;
        Ok(true)
    }

    /// Promotes the longest admissible disk prefix strictly shorter than `prompt_below`,
    /// running checkpoint-aware evict-and-shorten under the tier's host budget and `admit`,
    /// verifying [`PoisonChecksum`] before converting to [`Kept`], and inserting the promoted
    /// entry into `store`.
    pub(crate) fn promote_prefix(
        &mut self,
        store: &mut PrefixStore<Kept, (u64, usize)>,
        prompt_below: &[u32],
        path: (u64, usize),
        admit: impl Fn(usize) -> Result<(), EngError>,
    ) -> Result<Option<(usize, Kept)>, EngError> {
        self.promote_prefix_budgeted(store, prompt_below, path, u64::MAX, admit)
    }

    /// Like [`Self::promote_prefix`], additionally clamping the host RAM budget by `budget_limit`.
    pub(crate) fn promote_prefix_budgeted(
        &mut self,
        store: &mut PrefixStore<Kept, (u64, usize)>,
        prompt_below: &[u32],
        path: (u64, usize),
        budget_limit: u64,
        admit: impl Fn(usize) -> Result<(), EngError>,
    ) -> Result<Option<(usize, Kept)>, EngError> {
        let effective_budget = self
            .effective_host_budget()
            .map_or(budget_limit, |budget| budget.min(budget_limit));
        let layout = self.layout.clone();
        let configured_parts = self.part_lengths.clone();
        let piece = path.1;
        let (outcome, corrupt_rejects) = self.policy.promote_with_evict_and_shorten_into(
            &mut self.disk,
            &mut self.family,
            store,
            &path,
            prompt_below,
            effective_budget,
            |key_len| piece <= 1 || key_len.is_multiple_of(piece),
            Kept::bytes,
            admit,
            |snapshot| {
                let lengths =
                    resolve_part_lengths(&layout, &configured_parts, snapshot.positions())?;
                snapshot.into_kept(&lengths)
            },
        )?;
        self.stats.corrupt_rejects += corrupt_rejects;
        if let PromoteOutcome::Promoted {
            key_len,
            shortened_from,
            ..
        } = outcome
        {
            self.stats.promotions += 1;
            if shortened_from.is_some() {
                self.stats.shortened_promotions += 1;
            }
            let promoted = store
                .entries_lru()
                .find(|(stored_key, _, _)| *stored_key == &prompt_below[..key_len])
                .map(|(_, _, kept)| Kept {
                    rows: kept.rows,
                    parts: kept.parts.clone(),
                });
            return Ok(promoted.map(|kept| (key_len, kept)));
        }
        Ok(None)
    }

    /// Advances queued disk writes by at most `budget_bytes` without blocking decode.
    pub(crate) fn pump_background(&mut self, budget_bytes: usize) {
        self.disk.pump_with(&self.family, budget_bytes);
    }

    /// Whether queued or in-flight disk writes remain pending.
    pub(crate) fn pending(&self) -> bool {
        self.disk.pending()
    }

    /// Drains pending disk writes within the tier's stop bound before shutdown.
    pub(crate) fn drain_pending(&mut self) {
        if !self.disk.pending() {
            return;
        }
        let (rate, _) = self.disk.tier.cache.write_rate();
        let bound = drain_bound(u64::MAX, Some(rate));
        let began = Instant::now();
        while self.disk.pending() && began.elapsed() < bound {
            self.disk.pump_with(&self.family, PUMP_IDLE_BYTES);
            std::thread::sleep(std::time::Duration::from_millis(2));
        }
    }

    /// Diagnostics counters accumulated by this disk tier.
    pub(crate) fn disk_stats(&self) -> StepDiskStats {
        self.stats
    }

    /// Number of entries currently indexed for this load on disk.
    pub(crate) fn entry_count(&self) -> usize {
        self.disk.tier.cache.entry_count()
    }

    /// Whether an entry with exact `key` tokens is persisted on disk.
    pub(crate) fn has_exact(&self, key: &[u32]) -> bool {
        self.disk.tier.cache.has_exact(key)
    }
}

/// Verifies that every active slab run in `layout` has non-overlapping positive spans.
#[cfg(test)]
fn verify_runs_disjoint(layout: &SlabLayout) {
    let map = RunMap::from_slab_layout(layout).expect("disjoint run map");
    let total: u64 = layout.object_bytes().iter().sum();
    assert_eq!(map.total_bytes as u64, total);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::family::{
        kv_disk::{FamilyContract, KvDisk, LoadIdentity, Resolved},
        kv_format::{KvFormat, KvRowShape},
        session::StoreLimits,
        step::layout::{KV_INT8_G32, SlidingWindow},
    };
    use std::path::Path;

    const PATIENT: fn(u64, Option<f64>) -> std::time::Duration =
        |_, _| std::time::Duration::from_secs(300);

    fn small_row_shape() -> KvRowShape {
        KvRowShape {
            heads_kv: 2,
            head_dim: 64,
        }
    }

    fn hybrid_layout(format: KvFormat, rows: usize) -> StepStateLayout {
        StepStateLayout::builder(rows)
            .recurrent(2, 64, 256)
            .attention_uniform(2, format, small_row_shape(), None)
            .finalize()
            .unwrap()
    }

    fn pure_attention_layout(format: KvFormat, rows: usize) -> StepStateLayout {
        StepStateLayout::builder(rows)
            .attention_uniform(3, format, small_row_shape(), None)
            .finalize()
            .unwrap()
    }

    fn load_identity(tag: &str) -> LoadIdentity {
        LoadIdentity {
            weights: format!("weights-{tag}"),
            tokenizer: format!("tok-{tag}"),
            template: format!("tpl-{tag}"),
            numeric_path: format!("step-{tag}"),
            layout: format!("layout-{tag}"),
            family: FamilyContract {
                adapter: "step-host",
                backend: "host",
                snapshot_schema: "step.state.v1",
                payload_abi: "step.payload.v1",
                position_policy: "absolute",
                render_mode: "chat",
            },
        }
    }

    fn open_disk(dir: &Path, retained: usize, tag: &str) -> HostStoreDisk {
        let resolved = Resolved {
            dir: dir.join("cache"),
            quota_bytes: 1 << 30,
            host_bytes: None,
        };
        let mut disk = HostStoreDisk::open(
            "step-test",
            &resolved,
            "test",
            &load_identity(tag),
            retained,
        )
        .expect("disk tier opens");
        disk.tier.cache.set_min_free(0);
        disk
    }

    fn make_key(positions: usize, seed: u32) -> Vec<u32> {
        (0..=(positions as u32))
            .map(|i| i.wrapping_mul(37).wrapping_add(seed))
            .collect()
    }

    fn make_deterministic_slab(layout: &StepStateLayout, seed: u8) -> Vec<u8> {
        let seed_mix = u64::from(seed).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        (0..layout.total_slab_bytes())
            .map(|idx| {
                let mut x = (idx as u64).wrapping_add(seed_mix);
                x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
                x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
                let raw = (x ^ (x >> 31)) as u8;
                if raw == POISON_BYTE { raw ^ 0x11 } else { raw }
            })
            .collect()
    }

    fn pump_until_idle<P: PartialEq + Clone>(disk: &mut HostStoreDisk, family: &StepHostFamily<P>) {
        let began = Instant::now();
        while disk.pending() {
            disk.pump(family);
            assert!(began.elapsed().as_secs() < 120, "writer stalled");
            std::thread::sleep(std::time::Duration::from_millis(2));
        }
    }

    #[test]
    fn hybrid_f16_and_int8_g32_spill_evict_and_promote_roundtrip_matches_checksum_and_bytes() {
        for (tag, format) in [("hybrid-f16", KvFormat::F16), ("hybrid-q8", KV_INT8_G32)] {
            let dir = tempfile::tempdir().unwrap();
            let layout = hybrid_layout(format, 4_096);
            let plan = CheckpointPlan::for_layout(&layout, 256, 2, Some(64)).unwrap();
            let mut family = StepHostFamily::<u8>::new("step-test", layout.clone())
                .unwrap()
                .with_checkpoint_plan(plan);

            let positions = 1_536;
            verify_runs_disjoint(&family.layout(positions).unwrap());

            let src_slab = make_deterministic_slab(&layout, 17);
            let original =
                StepDiskSnapshot::from_slab(&layout, positions, &src_slab, Some(plan)).unwrap();
            assert_eq!(original.positions(), positions);
            assert_eq!(original.checkpoint_plan(), Some(plan));
            original.verify(&layout).unwrap();

            let key = make_key(positions, 101);
            let pending = *key.last().unwrap();

            // Spill from RAM to disk, then drop RAM store completely.
            {
                let mut disk = open_disk(dir.path(), 2, tag);
                let mut store = PrefixStore::with_limits(StoreLimits {
                    roots: 0,
                    entries: 2,
                });
                assert!(
                    store
                        .save_loaded(&key, pending, 0u8, SaveKind::Periodic, original.clone())
                        .unwrap()
                );
                let second_key = make_key(1_280, 202);
                let second_snap = StepDiskSnapshot::from_slab(
                    &layout,
                    1_280,
                    &make_deterministic_slab(&layout, 33),
                    Some(plan),
                )
                .unwrap();
                assert!(
                    store
                        .save_loaded(
                            &second_key,
                            *second_key.last().unwrap(),
                            0u8,
                            SaveKind::Periodic,
                            second_snap,
                        )
                        .unwrap()
                );

                // Spill oldest entry (our 1,536-position snapshot) over watermark.
                disk.spill_over_watermark(&family, &store, true);
                pump_until_idle(&mut disk, &family);
                assert!(disk.tier.cache.has_exact(&key));

                // Evict from RAM store explicitly and confirm RAM is empty.
                while store.evict_lru_one(None) {}
                assert_eq!(store.entries_len(), 0);
            }

            // Reopen after restart with empty RAM store and promote from disk.
            let mut disk = open_disk(dir.path(), 2, tag);
            let mut store = PrefixStore::with_limits(StoreLimits {
                roots: 0,
                entries: 2,
            });
            let mut prompt = key.clone();
            prompt.extend_from_slice(&[9_001, 9_002, 9_003]);

            disk.promote(&mut family, &mut store, &0u8, &prompt);
            assert_eq!(disk.tier.counters.restored, 1, "{tag}: expected disk hit");

            let restored = store.snapshots().next().expect("promoted snapshot in RAM");
            assert_eq!(restored.positions(), original.positions());
            assert_eq!(restored.checksum(), original.checksum());
            assert_eq!(restored.bytes(), original.bytes());
            assert_eq!(restored.checkpoint_plan(), Some(plan));
            restored.verify(&layout).unwrap();

            // Scatter back into a poison-filled destination slab and verify exact active runs.
            let mut dst_slab = vec![POISON_BYTE; layout.total_slab_bytes()];
            restored.scatter_into_slab(&layout, &mut dst_slab).unwrap();
            let roundtripped =
                StepDiskSnapshot::from_slab(&layout, positions, &dst_slab, Some(plan)).unwrap();
            assert_eq!(roundtripped.checksum(), original.checksum());
            assert_eq!(roundtripped.bytes(), original.bytes());
        }
    }

    #[test]
    fn pure_attention_layout_roundtrips_without_fixed_state_object() {
        let dir = tempfile::tempdir().unwrap();
        let layout = pure_attention_layout(KV_INT8_G32, 4_096);
        let plan = CheckpointPlan::for_layout(&layout, 256, 0, Some(64)).unwrap();
        let mut family = StepHostFamily::<u8>::new("step-attn", layout.clone())
            .unwrap()
            .with_checkpoint_plan(plan);

        let positions = 1_280;
        let shape = family.layout(positions).unwrap();
        assert_eq!(
            shape.roles,
            vec![ObjectRole::Pages, ObjectRole::Pages, ObjectRole::Pages]
        );

        let src_slab = make_deterministic_slab(&layout, 55);
        let original =
            StepDiskSnapshot::from_slab(&layout, positions, &src_slab, Some(plan)).unwrap();
        let key = make_key(positions, 55);

        {
            let mut disk = open_disk(dir.path(), 2, "pure-attn");
            let mut store = PrefixStore::with_limits(StoreLimits {
                roots: 0,
                entries: 2,
            });
            assert!(
                store
                    .save_loaded(
                        &key,
                        *key.last().unwrap(),
                        0u8,
                        SaveKind::Tip,
                        original.clone()
                    )
                    .unwrap()
            );
            disk.drain_within(&family, &store, &PATIENT);
            assert_eq!(disk.tier.cache.entry_count(), 1);
        }

        let mut disk = open_disk(dir.path(), 2, "pure-attn");
        let mut store = PrefixStore::with_limits(StoreLimits {
            roots: 0,
            entries: 2,
        });
        let mut prompt = key.clone();
        prompt.extend_from_slice(&[777, 778]);
        disk.promote(&mut family, &mut store, &0u8, &prompt);
        assert_eq!(disk.tier.counters.restored, 1);

        let restored = store.snapshots().next().expect("promoted pure-attn entry");
        assert_eq!(restored.checksum(), original.checksum());
        assert_eq!(restored.bytes(), original.bytes());
    }

    #[test]
    fn corrupted_disk_object_is_rejected_as_clean_miss_and_rebuild_fails_closed() {
        let dir = tempfile::tempdir().unwrap();
        let layout = hybrid_layout(KvFormat::F16, 4_096);
        let mut family = StepHostFamily::<u8>::new("step-corrupt", layout.clone()).unwrap();
        let positions = 1_280;
        let src_slab = make_deterministic_slab(&layout, 9);
        let original = StepDiskSnapshot::from_slab(&layout, positions, &src_slab, None).unwrap();
        let key = make_key(positions, 9);

        // Direct rebuild checks: truncated, all-poisoned, and single-bit corruption fail closed.
        let truncated = original.bytes()[..original.bytes().len() - 1].to_vec();
        assert!(matches!(
            family.rebuild(positions, truncated),
            Err(EngError::Checkpoint(_))
        ));
        let all_poison = vec![POISON_BYTE; original.bytes().len()];
        assert!(matches!(
            family.rebuild(positions, all_poison),
            Err(EngError::Checkpoint(_))
        ));
        let mut flipped = original.bytes().to_vec();
        flipped[128] ^= 0x01;
        assert!(matches!(
            family.rebuild_verified(positions, flipped, original.checksum()),
            Err(EngError::Checkpoint(_))
        ));

        // Write valid entry to disk, then flip a byte in one object file on disk.
        {
            let mut disk = open_disk(dir.path(), 2, "corrupt");
            let mut store = PrefixStore::with_limits(StoreLimits {
                roots: 0,
                entries: 2,
            });
            assert!(
                store
                    .save_loaded(&key, *key.last().unwrap(), 0u8, SaveKind::Tip, original)
                    .unwrap()
            );
            disk.drain_within(&family, &store, &PATIENT);
            assert_eq!(disk.tier.cache.entry_count(), 1);
        }

        let objects_dir = dir.path().join("cache").join("objects");
        let mut object_files: Vec<_> = std::fs::read_dir(&objects_dir)
            .unwrap()
            .flatten()
            .map(|entry| entry.path())
            .collect();
        object_files.sort();
        let victim = object_files.last().expect("at least one object file");
        let mut raw = std::fs::read(victim).unwrap();
        let mid = raw.len() / 2;
        raw[mid] ^= 0x80;
        std::fs::write(victim, raw).unwrap();

        let mut disk = open_disk(dir.path(), 2, "corrupt");
        let mut store = PrefixStore::with_limits(StoreLimits {
            roots: 0,
            entries: 2,
        });
        let mut prompt = key.clone();
        prompt.extend_from_slice(&[11, 12, 13]);
        disk.promote(&mut family, &mut store, &0u8, &prompt);

        assert_eq!(disk.tier.counters.restored, 0);
        assert!(disk.tier.counters.missed >= 1);
        assert!(store.snapshots().next().is_none());
        assert_eq!(disk.tier.cache.entry_count(), 0);
    }

    #[test]
    fn evict_and_shorten_falls_back_to_shorter_valid_checkpoint_under_bounded_budget() {
        let dir = tempfile::tempdir().unwrap();
        let layout = hybrid_layout(KvFormat::F16, 8_192);
        let plan = CheckpointPlan::for_layout(&layout, 512, 2, None).unwrap();
        let policy = StepPrefixPolicy::new(plan);
        let mut family = StepHostFamily::<u8>::new("step-shorten", layout.clone())
            .unwrap()
            .with_checkpoint_plan(plan);

        // Two checkpoints on the same prompt lineage: short (1,024) and long (3,072).
        let short_pos = 1_024;
        let long_pos = 3_072;
        let full_prompt = make_key(3_500, 42);
        let short_key = full_prompt[..=short_pos].to_vec();
        let long_key = full_prompt[..=long_pos].to_vec();

        let short_snap = StepDiskSnapshot::from_slab(
            &layout,
            short_pos,
            &make_deterministic_slab(&layout, 12),
            Some(plan),
        )
        .unwrap();
        let long_snap = StepDiskSnapshot::from_slab(
            &layout,
            long_pos,
            &make_deterministic_slab(&layout, 34),
            Some(plan),
        )
        .unwrap();
        assert!(short_snap.byte_len() < long_snap.byte_len());

        // Persist both checkpoints on disk.
        {
            let mut disk = open_disk(dir.path(), 4, "shorten");
            let mut store = PrefixStore::with_limits(StoreLimits {
                roots: 0,
                entries: 4,
            });
            assert!(
                store
                    .save_loaded(
                        &short_key,
                        *short_key.last().unwrap(),
                        0u8,
                        SaveKind::Periodic,
                        short_snap.clone(),
                    )
                    .unwrap()
            );
            assert!(
                store
                    .save_loaded(
                        &long_key,
                        *long_key.last().unwrap(),
                        0u8,
                        SaveKind::Periodic,
                        long_snap.clone(),
                    )
                    .unwrap()
            );
            disk.host_bytes = Some(0);
            disk.spill_over_budget(&family, &store);
            pump_until_idle(&mut disk, &family);
            assert!(disk.tier.cache.has_exact(&short_key));
            assert!(disk.tier.cache.has_exact(&long_key));
        }

        // Reopen with an unrelated warm entry in RAM and a tight budget that fits `short_snap`
        // (after evicting the unrelated entry) but CANNOT fit `long_snap`.
        let mut disk = open_disk(dir.path(), 4, "shorten");
        let mut store = PrefixStore::with_limits(StoreLimits {
            roots: 0,
            entries: 4,
        });
        let unrelated_key = make_key(1_024, 999);
        let unrelated_snap = StepDiskSnapshot::from_slab(
            &layout,
            1_024,
            &make_deterministic_slab(&layout, 99),
            Some(plan),
        )
        .unwrap();
        assert!(
            store
                .save_loaded(
                    &unrelated_key,
                    *unrelated_key.last().unwrap(),
                    0u8,
                    SaveKind::Periodic,
                    unrelated_snap,
                )
                .unwrap()
        );

        let budget = short_snap.byte_len() + 1_024;
        assert!(budget < long_snap.byte_len());

        let outcome = policy.promote_with_evict_and_shorten(
            &mut disk,
            &mut family,
            &mut store,
            &0u8,
            &full_prompt,
            budget,
        );
        assert_eq!(
            outcome,
            PromoteOutcome::Promoted {
                positions: short_pos,
                key_len: short_key.len(),
                bytes: short_snap.byte_len(),
                evicted_entries: 1,
                shortened_from: Some(long_pos),
            }
        );
        let promoted = store.snapshots().next().expect("shortened checkpoint");
        assert_eq!(promoted.positions(), short_pos);
        assert_eq!(promoted.checksum(), short_snap.checksum());
        assert_eq!(promoted.bytes(), short_snap.bytes());

        // Calling again with the same tight budget sees RAM already covers `short_pos`.
        let second = policy.promote_with_evict_and_shorten(
            &mut disk,
            &mut family,
            &mut store,
            &0u8,
            &full_prompt,
            budget,
        );
        assert_eq!(
            second,
            PromoteOutcome::RamCovers {
                key_len: short_key.len()
            }
        );

        // Zero budget cannot admit any disk checkpoint into an empty store -> Miss.
        let mut empty_store = PrefixStore::with_limits(StoreLimits {
            roots: 0,
            entries: 4,
        });
        let miss = policy.promote_with_evict_and_shorten(
            &mut disk,
            &mut family,
            &mut empty_store,
            &0u8,
            &full_prompt,
            0,
        );
        assert!(matches!(
            miss,
            PromoteOutcome::Miss {
                evicted_entries: 0,
                shortened_attempts: 2
            }
        ));
    }

    #[test]
    fn family_builders_from_parts_and_partial_landing_fail_closed() {
        let layout = hybrid_layout(KvFormat::F16, 2_048);
        let plan = CheckpointPlan::for_layout(&layout, 256, 2, Some(64)).unwrap();
        let policy = StepPrefixPolicy::new(plan);
        assert_eq!(policy.plan(), plan);

        // Invalid fixed-state kind is refused; envelope-accepted kind works.
        assert!(
            StepHostFamily::<u8>::new("step-cfg", layout.clone())
                .unwrap()
                .with_fixed_state_kind("unknown-kind")
                .is_err()
        );
        let mut family = StepHostFamily::<u8>::new("step-cfg", layout.clone())
            .unwrap()
            .with_checkpoint_plan(plan)
            .with_fixed_state_kind("mamba")
            .unwrap()
            .with_available_override(Some(16 << 20))
            .with_budget_override(Some(32 << 20));
        assert_eq!(family.state_layout(), &layout);
        assert_eq!(family.checkpoint_plan(), Some(plan));
        assert_eq!(family.host_available(), Some(16 << 20));
        assert_eq!(family.host_budget(), Some(32 << 20));

        let positions = 1_024;
        let shape = family.layout(positions).unwrap();
        assert_eq!(shape.roles[0], ObjectRole::FixedState { kind: "mamba" });

        // `from_parts` produces identical checksum and bytes to `from_slab`.
        let slab = make_deterministic_slab(&layout, 61);
        let from_slab = StepDiskSnapshot::from_slab(&layout, positions, &slab, Some(plan)).unwrap();
        let parts = from_slab.object_slices(&layout).unwrap();
        let from_parts =
            StepDiskSnapshot::from_parts(&layout, positions, &parts, Some(plan)).unwrap();
        assert_eq!(from_parts.checksum(), from_slab.checksum());
        assert_eq!(from_parts.bytes(), from_slab.bytes());
        assert!(StepDiskSnapshot::from_parts(&layout, positions, &parts[..1], Some(plan)).is_err());

        // Partial landing (leaving untouched poison bytes) or overlapping writes fail closed.
        let total = exact_payload_bytes(&shape).unwrap();
        let mut landing = StepLanding::new(positions, &shape, vec![POISON_BYTE; total]).unwrap();
        let first_run = shape.flat()[0];
        landing.place(first_run.slab, &[1u8; 16]).unwrap();
        assert!(matches!(
            landing.place(first_run.slab + 8, &[2u8; 16]),
            Err(EngError::Checkpoint(_))
        ));
        assert!(matches!(
            family.finish_landing(landing, positions),
            Err(EngError::Checkpoint(_))
        ));
    }

    #[test]
    fn missing_object_stale_manifest_is_cleaned_up_on_restart_and_consistency_check() {
        let dir = tempfile::tempdir().unwrap();
        let layout = hybrid_layout(KV_INT8_G32, 4_096);
        let plan = CheckpointPlan::for_layout(&layout, 256, 2, None).unwrap();
        let policy = StepPrefixPolicy::new(plan);
        let family = StepHostFamily::<u8>::new("step-stale", layout.clone()).unwrap();

        let key_a = make_key(1_280, 1);
        let key_b = make_key(1_536, 2);
        let snap_a = StepDiskSnapshot::from_slab(
            &layout,
            1_280,
            &make_deterministic_slab(&layout, 1),
            Some(plan),
        )
        .unwrap();
        let snap_b = StepDiskSnapshot::from_slab(
            &layout,
            1_536,
            &make_deterministic_slab(&layout, 2),
            Some(plan),
        )
        .unwrap();

        let mut disk = open_disk(dir.path(), 4, "stale");
        let mut store = PrefixStore::with_limits(StoreLimits {
            roots: 0,
            entries: 4,
        });
        assert!(
            store
                .save_loaded(
                    &key_a,
                    *key_a.last().unwrap(),
                    0u8,
                    SaveKind::Periodic,
                    snap_a
                )
                .unwrap()
        );
        assert!(
            store
                .save_loaded(
                    &key_b,
                    *key_b.last().unwrap(),
                    0u8,
                    SaveKind::Periodic,
                    snap_b
                )
                .unwrap()
        );
        disk.host_bytes = Some(0);
        disk.spill_over_budget(&family, &store);
        pump_until_idle(&mut disk, &family);
        assert_eq!(disk.tier.cache.entry_count(), 2);

        // Remove one object file on disk while live and verify runtime consistency check drops
        // the affected entry cleanly without touching the intact one.
        let objects_dir = dir.path().join("cache").join("objects");
        let mut objects: Vec<_> = std::fs::read_dir(&objects_dir)
            .unwrap()
            .flatten()
            .map(|entry| entry.path())
            .collect();
        objects.sort();
        let removed_one = objects.remove(0);
        std::fs::remove_file(&removed_one).unwrap();

        let report = policy.verify_disk_index(&disk).unwrap();
        assert_eq!(report.dropped_stale_entries, 1);
        assert_eq!(report.verified_entries, 1);
        assert!(report.missing_objects >= 1);
        assert_eq!(disk.tier.cache.entry_count(), 1);
        drop(disk);

        // Now remove one object of the surviving entry and reopen: startup open drops it cleanly.
        let remaining_objects: Vec<_> = std::fs::read_dir(&objects_dir)
            .unwrap()
            .flatten()
            .map(|entry| entry.path())
            .collect();
        assert!(!remaining_objects.is_empty());
        std::fs::remove_file(&remaining_objects[0]).unwrap();

        let (reopened, open_report) =
            KvDisk::open(&dir.path().join("cache"), 1 << 30, &load_identity("stale"))
                .expect("reopen succeeds");
        assert_eq!(open_report.dropped, 1);
        assert_eq!(open_report.entries, 0);
        assert_eq!(reopened.entry_count(), 0);
    }

    #[test]
    fn sliding_window_layout_respects_leave_tail_and_roundtrips_wrapped_ring() {
        let swa = SlidingWindow::new(512, 16, 528).unwrap();
        let layout = StepStateLayout::builder(4_096)
            .attention_uniform(1, KV_INT8_G32, small_row_shape(), Some(swa))
            .finalize()
            .unwrap();
        let plan = CheckpointPlan::for_layout(&layout, 128, 0, None).unwrap();
        assert_eq!(plan.leave_tail, 528);

        let positions = 1_200;
        let src_slab = make_deterministic_slab(&layout, 77);
        let snap = StepDiskSnapshot::from_slab(&layout, positions, &src_slab, Some(plan)).unwrap();
        let mut dst_slab = vec![POISON_BYTE; layout.total_slab_bytes()];
        snap.scatter_into_slab(&layout, &mut dst_slab).unwrap();
        let back = StepDiskSnapshot::from_slab(&layout, positions, &dst_slab, Some(plan)).unwrap();
        assert_eq!(back.checksum(), snap.checksum());
        assert_eq!(back.bytes(), snap.bytes());
    }

    #[test]
    fn kept_roundtrip_through_step_disk_snapshot_preserves_bytes_and_rejects_corruption() {
        // Case 1: recurrent-only layout (attention slots == 0) with multi-part Kept [rings, records].
        let rec_layout = StepStateLayout::builder(4_096)
            .recurrent(2, 64, 256)
            .finalize()
            .unwrap();
        assert!(rec_layout.attention().is_empty());
        let rings_len = rec_layout.recurrent().rings.bytes;
        let records_len = rec_layout.recurrent().records.bytes;
        let rec_part_lengths = [rings_len, records_len];
        let rec_kept = Kept {
            rows: 1_279,
            parts: vec![
                (0..rings_len).map(|i| ((i * 7 + 3) % 251) as u8).collect(),
                (0..records_len)
                    .map(|i| ((i * 13 + 11) % 251) as u8)
                    .collect(),
            ],
        };
        let rec_snap = StepDiskSnapshot::from_kept(&rec_layout, &rec_kept).unwrap();
        assert_eq!(rec_snap.positions(), rec_kept.rows);
        let rec_back = rec_snap.to_kept(&rec_part_lengths).unwrap();
        assert_eq!(rec_back.rows, rec_kept.rows);
        assert_eq!(rec_back.parts, rec_kept.parts);

        // Wrong part split length fails closed.
        assert!(matches!(
            rec_snap.to_kept(&[rings_len + 1, records_len]),
            Err(EngError::Checkpoint(_))
        ));

        // 1-bit flip in the snapshot bytes fails closed via PoisonChecksum before returning Kept.
        let mut corrupted_rec = rec_snap.clone();
        Rc::make_mut(&mut corrupted_rec.bytes)[17] ^= 0x01;
        assert!(matches!(
            corrupted_rec.into_kept(&rec_part_lengths),
            Err(EngError::Checkpoint(_))
        ));
        let rec_owned = rec_snap.into_kept(&rec_part_lengths).unwrap();
        assert_eq!(rec_owned.parts, rec_kept.parts);

        // Case 2: hybrid layout (fixed recurrent state + attention objects).
        let hybrid = hybrid_layout(KV_INT8_G32, 4_096);
        let positions = 1_279;
        let shape = hybrid.slab_layout(positions).unwrap();
        let obj_lengths: Vec<usize> = shape
            .object_bytes()
            .into_iter()
            .map(|b| usize::try_from(b).unwrap())
            .collect();
        let slab = make_deterministic_slab(&hybrid, 41);
        let from_slab = StepDiskSnapshot::from_slab(&hybrid, positions, &slab, None).unwrap();
        let kept_parts: Vec<Vec<u8>> = from_slab
            .object_slices(&hybrid)
            .unwrap()
            .into_iter()
            .map(ToOwned::to_owned)
            .collect();
        let hybrid_kept = Kept {
            rows: positions,
            parts: kept_parts,
        };
        let hybrid_snap = StepDiskSnapshot::from_kept(&hybrid, &hybrid_kept).unwrap();
        assert_eq!(hybrid_snap.checksum(), from_slab.checksum());
        let hybrid_back = hybrid_snap.to_kept(&obj_lengths).unwrap();
        assert_eq!(hybrid_back.rows, hybrid_kept.rows);
        assert_eq!(hybrid_back.parts, hybrid_kept.parts);

        // Per-part length mismatch on hybrid layout fails closed on from_kept.
        let mut skewed = Kept {
            rows: positions,
            parts: hybrid_kept.parts.clone(),
        };
        let moved = skewed.parts[1].pop().unwrap();
        skewed.parts[2].push(moved);
        assert!(matches!(
            StepDiskSnapshot::from_kept(&hybrid, &skewed),
            Err(EngError::Checkpoint(_))
        ));

        // 1-bit flip in hybrid snapshot fails closed via PoisonChecksum before returning Kept.
        let mut corrupted_hybrid = hybrid_snap.clone();
        let mid = corrupted_hybrid.bytes.len() / 2;
        Rc::make_mut(&mut corrupted_hybrid.bytes)[mid] ^= 0x80;
        assert!(matches!(
            corrupted_hybrid.into_kept(&obj_lengths),
            Err(EngError::Checkpoint(_))
        ));
        let hybrid_owned = hybrid_snap.into_kept(&obj_lengths).unwrap();
        assert_eq!(hybrid_owned.parts, hybrid_kept.parts);
    }
}
