//! Portable host-backed recurrent and attention KV state over canonical [`StepStateLayout`].
//!
//! Owns F32 recurrent convolution rings (`RecurrentKind::DeltaNet`, `RecurrentKind::Mamba`, or
//! `RecurrentKind::Conv`), recurrent state records, and per-visit F32 attention key and optional
//! value planes (including single-plane latent MLA visits where `v_format` is `None` and sliding
//! window rings). Exports and imports self-contained [`StateSnapshot`] payloads under the shared
//! `step-state-v2` layout contract with zero device types.

use super::layout::{
    AttentionSpec, PositionEncoding, RecurrentKind, StepStateLayout, ring_cell_runs,
};
use super::snapshot::{SnapshotShape, StateSnapshot};
use crate::EngError;
use crate::family::kv_format::{KvFormat, KvRowShape};

/// Builds a validated canonical [`StepStateLayout`] for `RecurrentKind::Mamba` slots and uniform
/// two-plane F32 NoPE (`PositionEncoding::None`) attention visits.
pub(crate) fn mamba_f32_layout(
    rows: usize,
    mamba_slots: usize,
    ring_floats: usize,
    record_floats: usize,
    attn_visits: usize,
    heads_kv: u64,
    head_dim: u64,
) -> Result<StepStateLayout, EngError> {
    let mut builder = StepStateLayout::builder(rows).position_encoding(PositionEncoding::None);
    if mamba_slots > 0 {
        builder = builder.recurrent_with_kind(
            RecurrentKind::Mamba,
            mamba_slots,
            ring_floats,
            record_floats,
        );
    }
    if attn_visits > 0 {
        builder = builder.attention_uniform(
            attn_visits,
            KvFormat::F32,
            KvRowShape { heads_kv, head_dim },
            None,
        );
    }
    let layout = builder.finalize()?;
    if layout.standalone_bytes()? > isize::MAX as u64 {
        return Err(EngError::MemoryPlan(
            "host step state: session allocation exceeds host limits".into(),
        ));
    }
    Ok(layout)
}

/// Builds a validated canonical [`StepStateLayout`] for `RecurrentKind::DeltaNet` slots and
/// single-plane F32 NoPE (`PositionEncoding::None`) latent MLA visits.
pub(crate) fn deltanet_single_plane_f32_layout(
    rows: usize,
    rda_slots: usize,
    ring_floats: usize,
    record_floats: usize,
    mla_visits: usize,
    kv_a_width: u64,
) -> Result<StepStateLayout, EngError> {
    if rows == 0 {
        return Err(EngError::BadRequest(
            "host step state: state capacity must be at least 1".into(),
        ));
    }
    let mut builder = StepStateLayout::builder(rows).position_encoding(PositionEncoding::None);
    if rda_slots > 0 {
        builder = builder.recurrent_with_kind(
            RecurrentKind::DeltaNet,
            rda_slots,
            ring_floats,
            record_floats,
        );
    }
    for _ in 0..mla_visits {
        builder = builder.push_attention(AttentionSpec::single_plane(
            KvFormat::F32,
            KvRowShape {
                heads_kv: 1,
                head_dim: kv_a_width,
            },
            None,
        ));
    }
    builder.finalize()
}

#[derive(Clone, Debug, PartialEq)]
struct HostVisitPlanes {
    row_floats: usize,
    physical_rows: usize,
    keys: Vec<f32>,
    values: Option<Vec<f32>>,
}

/// Portable F32 host backing for a [`StepStateLayout`], shared by CPU and host-stateful model
/// families (such as Nemotron Mamba+Attention and Raon-1 RDA+MLA).
#[derive(Clone, Debug)]
pub(crate) struct HostStepState {
    layout: StepStateLayout,
    shape: SnapshotShape,
    fed: usize,
    rings: Vec<Vec<f32>>,
    records: Vec<Vec<f32>>,
    visits: Vec<HostVisitPlanes>,
}

fn alloc_zeroed_f32(len: usize, what: &str) -> Result<Vec<f32>, EngError> {
    let mut out = Vec::new();
    out.try_reserve_exact(len).map_err(|err| {
        EngError::MemoryPlan(format!(
            "host step state: cannot allocate {len} floats for {what}: {err}"
        ))
    })?;
    out.resize(len, 0.0);
    Ok(out)
}

fn append_f32_le(dst: &mut Vec<u8>, values: &[f32], what: &str) -> Result<(), EngError> {
    for &v in values {
        if !v.is_finite() {
            return Err(EngError::Checkpoint(format!(
                "host step state: non-finite float encountered while exporting {what}"
            )));
        }
        dst.extend_from_slice(&v.to_le_bytes());
    }
    Ok(())
}

fn read_f32_le_into(
    src: &[u8],
    cursor: &mut usize,
    dst: &mut [f32],
    what: &str,
) -> Result<(), EngError> {
    let need = dst
        .len()
        .checked_mul(size_of::<f32>())
        .ok_or_else(|| EngError::MemoryPlan("host step state byte span overflows".into()))?;
    let end = cursor
        .checked_add(need)
        .filter(|&end| end <= src.len())
        .ok_or_else(|| {
            EngError::Checkpoint(format!(
                "host step state: snapshot truncated reading {what} ({need} B at {})",
                *cursor
            ))
        })?;
    for (slot, chunk) in dst.iter_mut().zip(src[*cursor..end].as_chunks::<4>().0) {
        let val = f32::from_le_bytes(*chunk);
        if !val.is_finite() {
            return Err(EngError::Checkpoint(format!(
                "host step state: non-finite float in snapshot {what}"
            )));
        }
        *slot = val;
    }
    *cursor = end;
    Ok(())
}

impl HostStepState {
    /// Allocates zero-initialized F32 recurrent slots and per-visit KV planes for `layout`.
    pub(crate) fn new(layout: StepStateLayout) -> Result<Self, EngError> {
        let shape = SnapshotShape::from_layout(&layout, 0)?;
        if layout.extra_fixed().bytes > 0 || layout.qsa_raw_rings_bytes() > 0 {
            return Err(EngError::BadRequest(
                "host step state: auxiliary device fixed rings are unsupported".into(),
            ));
        }
        let rec = layout.recurrent();
        let mut rings = Vec::new();
        rings.try_reserve_exact(rec.slots).map_err(|_| {
            EngError::MemoryPlan("host step state: cannot allocate recurrent ring table".into())
        })?;
        let mut records = Vec::new();
        records.try_reserve_exact(rec.slots).map_err(|_| {
            EngError::MemoryPlan("host step state: cannot allocate recurrent record table".into())
        })?;
        for _ in 0..rec.slots {
            rings.push(alloc_zeroed_f32(rec.ring_floats, "recurrent ring")?);
            records.push(alloc_zeroed_f32(rec.record_floats, "recurrent record")?);
        }

        let mut visits = Vec::new();
        visits
            .try_reserve_exact(layout.attention().len())
            .map_err(|_| {
                EngError::MemoryPlan("host step state: cannot allocate visit table".into())
            })?;
        for (idx, visit) in layout.attention().iter().enumerate() {
            if visit.k_format != KvFormat::F32
                || visit.v_format.is_some_and(|vf| vf != KvFormat::F32)
                || visit.indexer.is_some()
            {
                return Err(EngError::BadRequest(format!(
                    "host step state: visit {idx} requires F32 planes without sparse indexer"
                )));
            }
            let row_floats = usize::try_from(visit.row_shape.heads_kv)
                .ok()
                .and_then(|h| {
                    usize::try_from(visit.row_shape.head_dim)
                        .ok()
                        .and_then(|d| h.checked_mul(d))
                })
                .ok_or_else(|| {
                    EngError::MemoryPlan("host step state row floats overflow".into())
                })?;
            let plane_floats = visit.physical_rows.checked_mul(row_floats).ok_or_else(|| {
                EngError::MemoryPlan("host step state plane floats overflow".into())
            })?;
            let keys = alloc_zeroed_f32(plane_floats, "attention keys")?;
            let values = match visit.v_format {
                Some(_) => Some(alloc_zeroed_f32(plane_floats, "attention values")?),
                None => None,
            };
            visits.push(HostVisitPlanes {
                row_floats,
                physical_rows: visit.physical_rows,
                keys,
                values,
            });
        }

        Ok(Self {
            layout,
            shape,
            fed: 0,
            rings,
            records,
            visits,
        })
    }

    pub(crate) fn layout(&self) -> &StepStateLayout {
        &self.layout
    }

    pub(crate) fn snapshot_shape(&self) -> &SnapshotShape {
        &self.shape
    }

    pub(crate) fn standalone_bytes(&self) -> Result<u64, EngError> {
        self.layout.standalone_bytes()
    }

    pub(crate) fn capacity(&self) -> usize {
        self.layout.rows()
    }

    pub(crate) fn fed(&self) -> usize {
        self.fed
    }

    pub(crate) fn set_fed(&mut self, fed: usize) -> Result<(), EngError> {
        if fed > self.layout.rows() {
            return Err(EngError::ContextLimit(format!(
                "host step state: position {fed} exceeds capacity {}",
                self.layout.rows()
            )));
        }
        self.fed = fed;
        Ok(())
    }

    pub(crate) fn advance(&mut self, rows: usize) -> Result<usize, EngError> {
        let next = self
            .fed
            .checked_add(rows)
            .filter(|&n| n <= self.layout.rows())
            .ok_or_else(|| {
                EngError::ContextLimit(format!(
                    "host step state: advancing {} by {rows} exceeds capacity {}",
                    self.fed,
                    self.layout.rows()
                ))
            })?;
        self.fed = next;
        Ok(next)
    }

    pub(crate) fn reset(&mut self) {
        self.fed = 0;
        for ring in &mut self.rings {
            ring.fill(0.0);
        }
        for record in &mut self.records {
            record.fill(0.0);
        }
        for visit in &mut self.visits {
            visit.keys.fill(0.0);
            if let Some(values) = visit.values.as_mut() {
                values.fill(0.0);
            }
        }
    }

    pub(crate) fn recurrent_slot(&self, slot: usize) -> Option<(&[f32], &[f32])> {
        Some((
            self.rings.get(slot)?.as_slice(),
            self.records.get(slot)?.as_slice(),
        ))
    }

    pub(crate) fn recurrent_slot_mut(&mut self, slot: usize) -> Option<(&mut [f32], &mut [f32])> {
        let ring = self.rings.get_mut(slot)?.as_mut_slice();
        let record = self.records.get_mut(slot)?.as_mut_slice();
        Some((ring, record))
    }

    pub(crate) fn visit_keys(&self, visit: usize) -> Option<&[f32]> {
        Some(self.visits.get(visit)?.keys.as_slice())
    }

    pub(crate) fn visit_keys_mut(&mut self, visit: usize) -> Option<&mut [f32]> {
        Some(self.visits.get_mut(visit)?.keys.as_mut_slice())
    }

    pub(crate) fn visit_kv_mut(
        &mut self,
        visit: usize,
    ) -> Option<(&mut [f32], Option<&mut [f32]>)> {
        let plane = self.visits.get_mut(visit)?;
        Some((plane.keys.as_mut_slice(), plane.values.as_deref_mut()))
    }

    /// Exports a canonical `step-state-v2` [`StateSnapshot`] at [`Self::fed`].
    pub(crate) fn export_snapshot(&self) -> Result<StateSnapshot, EngError> {
        let total = self.shape.bytes(self.fed)?;
        let mut data = Vec::new();
        data.try_reserve_exact(total).map_err(|_| {
            EngError::MemoryPlan(format!(
                "host step state: cannot allocate {total} B snapshot buffer"
            ))
        })?;

        if self.shape.ring.is_some() {
            for ring in &self.rings {
                append_f32_le(&mut data, ring, "recurrent ring")?;
            }
        }
        if self.shape.record.is_some() {
            for record in &self.records {
                append_f32_le(&mut data, record, "recurrent record")?;
            }
        }

        for (visit_idx, (visit_layout, plane)) in
            self.layout.attention().iter().zip(&self.visits).enumerate()
        {
            let runs = match visit_layout.sliding {
                Some(sw) => sw.cell_runs(self.fed),
                None => {
                    if self.fed == 0 {
                        Vec::new()
                    } else {
                        vec![(0, self.fed)]
                    }
                }
            };
            for &(start_cell, row_count) in &runs {
                let first = start_cell * plane.row_floats;
                let end = first + row_count * plane.row_floats;
                append_f32_le(&mut data, &plane.keys[first..end], "visit keys")?;
            }
            if let Some(values) = plane.values.as_ref() {
                for &(start_cell, row_count) in &runs {
                    let first = start_cell * plane.row_floats;
                    let end = first + row_count * plane.row_floats;
                    append_f32_le(&mut data, &values[first..end], "visit values")?;
                }
            } else {
                debug_assert!(
                    visit_layout.is_single_plane(),
                    "visit {visit_idx} missing values buffer"
                );
            }
        }

        StateSnapshot::from_parts(self.shape.clone(), self.fed, data)
    }

    /// Atomically imports a canonical `step-state-v2` [`StateSnapshot`], failing closed without
    /// mutating `self` on shape, capacity, length, or finiteness violations.
    pub(crate) fn import_snapshot(&mut self, snap: &StateSnapshot) -> Result<(), EngError> {
        if snap.shape() != &self.shape {
            return Err(EngError::Checkpoint(format!(
                "host step state: snapshot shape ({}) does not match target ({})",
                snap.shape().describe_canonical(),
                self.shape.describe_canonical()
            )));
        }
        let fed = snap.fed();
        if fed > self.layout.rows() {
            return Err(EngError::ContextLimit(format!(
                "host step state: snapshot fed={fed} exceeds capacity {}",
                self.layout.rows()
            )));
        }
        let buf = snap.buffer();
        let expected = self.shape.bytes(fed)?;
        if buf.len() != expected {
            return Err(EngError::Checkpoint(format!(
                "host step state: snapshot buffer holds {} B, expected {expected} B",
                buf.len()
            )));
        }

        let mut next = self.clone();
        next.reset();
        let mut cursor = 0usize;

        if self.shape.ring.is_some() {
            for ring in &mut next.rings {
                read_f32_le_into(buf, &mut cursor, ring, "recurrent ring")?;
            }
        }
        if self.shape.record.is_some() {
            for record in &mut next.records {
                read_f32_le_into(buf, &mut cursor, record, "recurrent record")?;
            }
        }

        for (visit_layout, plane) in self.layout.attention().iter().zip(&mut next.visits) {
            let runs = match visit_layout.sliding {
                Some(sw) => {
                    let range = sw.stored_range(fed, 0)?;
                    ring_cell_runs(range.start, range.len(), plane.physical_rows)
                }
                None => {
                    if fed == 0 {
                        Vec::new()
                    } else {
                        vec![(0, fed)]
                    }
                }
            };
            for &(start_cell, row_count) in &runs {
                let first = start_cell * plane.row_floats;
                let end = first + row_count * plane.row_floats;
                read_f32_le_into(buf, &mut cursor, &mut plane.keys[first..end], "visit keys")?;
            }
            if let Some(values) = plane.values.as_mut() {
                for &(start_cell, row_count) in &runs {
                    let first = start_cell * plane.row_floats;
                    let end = first + row_count * plane.row_floats;
                    read_f32_le_into(buf, &mut cursor, &mut values[first..end], "visit values")?;
                }
            }
        }

        if cursor != buf.len() {
            return Err(EngError::Checkpoint(format!(
                "host step state: trailing {} B left unread in snapshot",
                buf.len() - cursor
            )));
        }
        next.fed = fed;
        *self = next;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::family::kv_format::KvRowShape;
    use crate::family::step::layout::{AttentionSpec, PositionEncoding, RecurrentKind};
    use crate::family::step::state_disk::entry_layout;

    #[test]
    fn mamba_two_plane_host_state_roundtrips_and_fails_closed_on_nan() {
        let layout = StepStateLayout::builder(16)
            .position_encoding(PositionEncoding::None)
            .recurrent_with_kind(RecurrentKind::Mamba, 2, 12, 8)
            .attention_uniform(
                1,
                KvFormat::F32,
                KvRowShape {
                    heads_kv: 2,
                    head_dim: 4,
                },
                None,
            )
            .finalize()
            .expect("valid Mamba+Attention layout");

        let mut st = HostStepState::new(layout.clone()).expect("alloc");
        assert_eq!(
            st.standalone_bytes().unwrap(),
            (2 * (12 + 8) + 2 * 16 * 8) as u64 * 4
        );
        for slot in 0..2 {
            let (ring, rec) = st.recurrent_slot_mut(slot).unwrap();
            for (i, v) in ring.iter_mut().enumerate() {
                *v = (slot * 100 + i + 1) as f32 * 0.25;
            }
            for (i, v) in rec.iter_mut().enumerate() {
                *v = -((slot * 50 + i + 1) as f32) * 0.125;
            }
        }
        {
            let (keys, Some(vals)) = st.visit_kv_mut(0).unwrap() else {
                panic!("expected two-plane visit");
            };
            for i in 0..(5 * 8) {
                keys[i] = (i + 1) as f32 * 0.5;
                vals[i] = -((i + 1) as f32) * 0.75;
            }
        }
        st.set_fed(5).unwrap();

        let snap = st.export_snapshot().expect("export");
        assert_eq!(snap.shape().ring_role_kind(), "convolution");
        assert_eq!(snap.shape().record_role_kind(), "mamba");
        assert_eq!(
            snap.shape().payload_abi(),
            "recurrent.kv-planes-by-visit.v2"
        );
        let slab = entry_layout(snap.shape(), 5).expect("disk slab layout");
        assert_eq!(slab.objects.len(), 4);

        let mut restored = HostStepState::new(layout).expect("fresh");
        restored.import_snapshot(&snap).expect("import");
        assert_eq!(restored.fed(), 5);
        assert_eq!(restored.recurrent_slot(0), st.recurrent_slot(0));
        assert_eq!(restored.recurrent_slot(1), st.recurrent_slot(1));
        assert_eq!(restored.visit_keys(0), st.visit_keys(0));

        // Corrupt one float inside the snapshot to NaN: import must fail closed without mutating!
        let mut bad_bytes = snap.buffer().to_vec();
        bad_bytes[0..4].copy_from_slice(&f32::NAN.to_le_bytes());
        let bad_snap = StateSnapshot::from_parts(snap.shape().clone(), 5, bad_bytes).unwrap();
        assert!(restored.import_snapshot(&bad_snap).is_err());
        assert_eq!(restored.fed(), 5);
        assert_eq!(restored.recurrent_slot(0), st.recurrent_slot(0));
    }

    #[test]
    fn raon_deltanet_single_plane_mla_host_state_roundtrips() {
        let layout = StepStateLayout::builder(12)
            .position_encoding(PositionEncoding::None)
            .recurrent_with_kind(RecurrentKind::DeltaNet, 2, 18, 16)
            .push_attention(AttentionSpec::single_plane(
                KvFormat::F32,
                KvRowShape {
                    heads_kv: 1,
                    head_dim: 10,
                },
                None,
            ))
            .finalize()
            .expect("valid DeltaNet + single-plane MLA layout");

        let mut st = HostStepState::new(layout.clone()).expect("alloc");
        assert_eq!(
            st.standalone_bytes().unwrap(),
            (2 * (18 + 16) + 12 * 10) as u64 * 4
        );
        {
            let (ring, rec) = st.recurrent_slot_mut(1).unwrap();
            ring[3] = 3.25;
            rec[7] = -1.5;
            let (keys, vals) = st.visit_kv_mut(0).unwrap();
            assert!(vals.is_none(), "single-plane MLA has no V buffer");
            for (i, slot) in keys[..30].iter_mut().enumerate() {
                *slot = (i as f32 + 1.0) * 0.125;
            }
        }
        st.set_fed(3).unwrap();

        let snap = st.export_snapshot().expect("export");
        assert_eq!(snap.shape().record_role_kind(), "deltanet");
        let slab = entry_layout(snap.shape(), 3).expect("disk slab");
        assert_eq!(slab.objects.len(), 3, "ring + record + single K plane");

        let mut dst = HostStepState::new(layout).expect("dst");
        dst.import_snapshot(&snap).expect("import");
        assert_eq!(dst.fed(), 3);
        assert_eq!(dst.recurrent_slot(1), st.recurrent_slot(1));
        assert_eq!(dst.visit_keys(0), st.visit_keys(0));
    }
}
