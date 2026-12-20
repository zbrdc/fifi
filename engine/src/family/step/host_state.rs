//! Portable host-backed recurrent and attention KV state over canonical [`StepStateLayout`].
//!
//! Owns F32 recurrent convolution rings (`RecurrentKind::DeltaNet`, `RecurrentKind::Mamba`, or
//! `RecurrentKind::Conv`), recurrent state records, and per-visit F32 attention key and optional
//! value planes (including single-plane latent MLA visits where `v_format` is `None` and sliding
//! window rings). Exports and imports self-contained [`StateSnapshot`] payloads under the shared
//! `step-state-v2` layout contract with zero device types.

use std::sync::{Arc, OnceLock};

use super::chunk_identity::optional_tenant_scope_digest;
use super::derived_state::{CodecConfig, DerivedStore, PageKey, Plane, PlaneView};
use super::layout::{
    AttentionSpec, PositionEncoding, RecurrentKind, StepStateLayout, ring_cell_runs,
};
use super::snapshot::{SnapshotShape, StateSnapshot};
use crate::EngError;
use crate::family::kv_format::{KvFormat, KvRowShape};
use crate::family::mem::quota::Quota;
use crate::family::mem::resource_ledger::{
    CommittedAllocation, PhysicalMemoryDomain, ResourceCategory, ResourceLedger, ResourceOwnerKind,
};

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

#[derive(Debug)]
struct HostStepLedgerHold {
    ledger: Arc<ResourceLedger>,
    domain: PhysicalMemoryDomain,
    _recurrent: Option<CommittedAllocation>,
    _kv: Option<CommittedAllocation>,
}

/// Portable F32 host backing for a [`StepStateLayout`], shared by CPU and host-stateful model
/// families (such as Nemotron Mamba+Attention and Raon-1 RDA+MLA).
#[derive(Debug)]
pub(crate) struct HostStepState {
    layout: StepStateLayout,
    shape: SnapshotShape,
    fed: usize,
    rings: Vec<Vec<f32>>,
    records: Vec<Vec<f32>>,
    visits: Vec<HostVisitPlanes>,
    /// KVQ code pages of the sealed rows, present only when the switch or a builder asks.
    derived: Option<DerivedStore>,
    ledger_hold: OnceLock<HostStepLedgerHold>,
}

impl Clone for HostStepState {
    fn clone(&self) -> Self {
        let cloned = Self {
            layout: self.layout.clone(),
            shape: self.shape.clone(),
            fed: self.fed,
            rings: self.rings.clone(),
            records: self.records.clone(),
            visits: self.visits.clone(),
            derived: self.derived.clone(),
            ledger_hold: OnceLock::new(),
        };
        if let Some(hold) = self.ledger_hold.get() {
            cloned.bind_post_allocation_ledger(Arc::clone(&hold.ledger), hold.domain);
        }
        cloned
    }
}

/// The unweighted metric of the reference fit: identity over one head dimension.
fn identity_metric(width: usize) -> Vec<f64> {
    let mut m = vec![0.0; width * width];
    for i in 0..width {
        m[i * width + i] = 1.0;
    }
    m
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

fn append_f32_bytes_le(
    dst: &mut Vec<u8>,
    src_bytes: &[u8],
    expected_bytes: usize,
    what: &str,
) -> Result<(), EngError> {
    if src_bytes.len() != expected_bytes {
        return Err(EngError::Checkpoint(format!(
            "host step state: {what} holds {} B, expected {expected_bytes} B",
            src_bytes.len()
        )));
    }
    for chunk in src_bytes.as_chunks::<4>().0 {
        if !f32::from_le_bytes(*chunk).is_finite() {
            return Err(EngError::Checkpoint(format!(
                "host step state: non-finite float encountered while exporting {what}"
            )));
        }
    }
    dst.extend_from_slice(src_bytes);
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
    /// Allocates zero-initialized F32 recurrent slots and per-visit KV planes for `layout`,
    /// failing closed via [`ResourceLedger::try_reserve`] when physical headroom cannot cover
    /// the standalone host buffers.
    pub(crate) fn try_new_with_ledger(
        layout: StepStateLayout,
        ledger: &Arc<ResourceLedger>,
        domain: PhysicalMemoryDomain,
    ) -> Result<Self, EngError> {
        let total = layout.standalone_bytes()?;
        let recurrent_bytes = (layout.recurrent().total_bytes as u64).min(total);
        let kv_bytes = total.saturating_sub(recurrent_bytes);
        let owner = ledger.register_owner(ResourceOwnerKind::HostStepState, "host_step_state");
        let rec_res = if recurrent_bytes > 0 {
            Some(
                ledger
                    .try_reserve(
                        owner,
                        domain,
                        ResourceCategory::RecurrentState,
                        recurrent_bytes,
                    )
                    .map_err(|err| {
                        EngError::MemoryPlan(format!(
                            "host step state recurrent allocation denied: {err}"
                        ))
                    })?,
            )
        } else {
            None
        };
        let kv_res = if kv_bytes > 0 {
            Some(
                ledger
                    .try_reserve(owner, domain, ResourceCategory::SessionState, kv_bytes)
                    .map_err(|err| {
                        EngError::MemoryPlan(format!("host step state KV allocation denied: {err}"))
                    })?,
            )
        } else {
            None
        };
        let state = Self::new(layout)?;
        if let Some(derived) = &state.derived {
            derived.bind_resource_ledger(Arc::clone(ledger), domain);
        }
        let _ = state.ledger_hold.set(HostStepLedgerHold {
            ledger: Arc::clone(ledger),
            domain,
            _recurrent: rec_res.map(|r| r.commit()),
            _kv: kv_res.map(|r| r.commit()),
        });
        Ok(state)
    }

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
            if !visit.transform.is_none() {
                return Err(EngError::BadRequest(format!(
                    "host step state: visit {idx} transform {} is not supported on F32 host state",
                    visit.transform.tag()
                )));
            }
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

        // FIFI_KVQ_DERIVED_STATE: pages are charged against the exact state's own budget.
        let derived = if super::derived_state::enabled() {
            let limit = usize::try_from(layout.standalone_bytes()?).map_err(|_| {
                EngError::MemoryPlan("host step state: derived quota exceeds host limits".into())
            })?;
            Some(DerivedStore::new(
                Arc::new(Quota::new(0, limit)),
                optional_tenant_scope_digest(None),
                CodecConfig::k2v1(),
            ))
        } else {
            None
        };

        Ok(Self {
            layout,
            shape,
            fed: 0,
            rings,
            records,
            visits,
            derived,
            ledger_hold: OnceLock::new(),
        })
    }

    pub(crate) fn layout(&self) -> &StepStateLayout {
        &self.layout
    }

    /// Attaches a derived-page store charged against `quota` and owned by `tenant`.
    pub(crate) fn with_derived(
        mut self,
        quota: Arc<Quota>,
        tenant: [u8; 32],
        config: CodecConfig,
    ) -> Self {
        self.derived = Some(DerivedStore::new(quota, tenant, config));
        self
    }

    pub(crate) fn derived(&self) -> Option<&DerivedStore> {
        self.derived.as_ref()
    }

    pub(crate) fn bind_resource_ledger(
        &self,
        ledger: Arc<crate::family::mem::resource_ledger::ResourceLedger>,
        domain: crate::family::mem::resource_ledger::PhysicalMemoryDomain,
    ) {
        self.bind_resource_ledger_with(ledger, domain, true);
    }

    pub(crate) fn bind_post_allocation_ledger(
        &self,
        ledger: Arc<crate::family::mem::resource_ledger::ResourceLedger>,
        domain: crate::family::mem::resource_ledger::PhysicalMemoryDomain,
    ) {
        self.bind_resource_ledger_with(ledger, domain, false);
    }

    fn bind_resource_ledger_with(
        &self,
        ledger: Arc<crate::family::mem::resource_ledger::ResourceLedger>,
        domain: crate::family::mem::resource_ledger::PhysicalMemoryDomain,
        adopt_preallocated: bool,
    ) {
        if let Some(derived) = &self.derived {
            derived.bind_resource_ledger(Arc::clone(&ledger), domain);
        }
        let _ = self.ledger_hold.get_or_init(|| {
            let total = self.layout.standalone_bytes().unwrap_or(0);
            let recurrent_bytes = (self.layout.recurrent().total_bytes as u64).min(total);
            let kv_bytes = total.saturating_sub(recurrent_bytes);
            let owner = ledger.register_owner(ResourceOwnerKind::HostStepState, "host_step_state");
            let record = |category, bytes| {
                if adopt_preallocated {
                    ledger.adopt_preallocated(owner, domain, category, bytes)
                } else {
                    ledger.record_committed(owner, domain, category, bytes)
                }
            };
            let rec_alloc = (recurrent_bytes > 0)
                .then(|| record(ResourceCategory::RecurrentState, recurrent_bytes));
            let kv_alloc = (kv_bytes > 0).then(|| record(ResourceCategory::SessionState, kv_bytes));
            HostStepLedgerHold {
                ledger: Arc::clone(&ledger),
                domain,
                _recurrent: rec_alloc,
                _kv: kv_alloc,
            }
        });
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
        if let Some(derived) = self.derived.as_mut() {
            derived.truncate(fed);
        }
        self.fit_derived_pages();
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
        self.fit_derived_pages();
        Ok(next)
    }

    /// Fits the derived pages of every full-history visit over the chunks sealed since the
    /// last call. Sliding-window visits hold ring cells, not logical rows, and are not
    /// derived. A refused fit is counted in the store; the exact state is untouched.
    fn fit_derived_pages(&mut self) {
        let Self {
            derived,
            visits,
            layout,
            fed,
            ..
        } = self;
        let Some(derived) = derived.as_mut() else {
            return;
        };
        let chunk = derived.config().chunk_rows;
        let sealed = *fed / chunk * chunk;
        for first in (derived.offered_rows()..sealed).step_by(chunk) {
            for (visit, (spec, plane)) in layout.attention().iter().zip(visits.iter()).enumerate() {
                if spec.sliding.is_some() {
                    continue;
                }
                let width = usize::try_from(spec.row_shape.head_dim).unwrap_or(0);
                let heads = usize::try_from(spec.row_shape.heads_kv).unwrap_or(0);
                let metric = identity_metric(width);
                for head in 0..heads {
                    let base = PageKey {
                        tenant: [0; 32],
                        slot: 0,
                        visit,
                        kv_head: head,
                        plane: Plane::Key,
                        first_row: first as u64,
                        rows: chunk,
                    };
                    let keys = PlaneView {
                        floats: &plane.keys,
                        stride: plane.row_floats,
                        row_width: width,
                    };
                    let _ = derived.fit(base, keys, *fed, &metric);
                    if let Some(values) = plane.values.as_ref() {
                        let _ = derived.fit(
                            PageKey {
                                plane: Plane::Value,
                                ..base
                            },
                            PlaneView {
                                floats: values,
                                ..keys
                            },
                            *fed,
                            &metric,
                        );
                    }
                }
            }
        }
        derived.set_offered_rows(sealed);
    }

    pub(crate) fn reset(&mut self) {
        self.fed = 0;
        if let Some(derived) = self.derived.as_mut() {
            derived.clear();
        }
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
        self.export_snapshot_at(self.fed, None, None)
    }

    /// Exports a canonical `step-state-v2` [`StateSnapshot`] at `fed`, optionally sourcing
    /// little-endian F32 recurrent ring and record bytes directly from caller slices without an
    /// intermediate copy into `self.rings` / `self.records`.
    pub(crate) fn export_snapshot_at(
        &self,
        fed: usize,
        rings_override: Option<&[&[u8]]>,
        records_override: Option<&[&[u8]]>,
    ) -> Result<StateSnapshot, EngError> {
        let total = self.shape.bytes(fed)?;
        let mut data = Vec::new();
        data.try_reserve_exact(total).map_err(|_| {
            EngError::MemoryPlan(format!(
                "host step state: cannot allocate {total} B snapshot buffer"
            ))
        })?;

        if self.shape.ring.is_some() {
            if let Some(slices) = rings_override {
                if slices.len() != self.rings.len() {
                    return Err(EngError::Checkpoint(format!(
                        "host step state: recurrent ring slot count {} != {}",
                        slices.len(),
                        self.rings.len()
                    )));
                }
                for (ring, target) in slices.iter().zip(&self.rings) {
                    append_f32_bytes_le(
                        &mut data,
                        ring,
                        target.len() * std::mem::size_of::<f32>(),
                        "recurrent ring",
                    )?;
                }
            } else {
                for ring in &self.rings {
                    append_f32_le(&mut data, ring, "recurrent ring")?;
                }
            }
        }
        if self.shape.record.is_some() {
            if let Some(slices) = records_override {
                if slices.len() != self.records.len() {
                    return Err(EngError::Checkpoint(format!(
                        "host step state: recurrent record slot count {} != {}",
                        slices.len(),
                        self.records.len()
                    )));
                }
                for (record, target) in slices.iter().zip(&self.records) {
                    append_f32_bytes_le(
                        &mut data,
                        record,
                        target.len() * std::mem::size_of::<f32>(),
                        "recurrent record",
                    )?;
                }
            } else {
                for record in &self.records {
                    append_f32_le(&mut data, record, "recurrent record")?;
                }
            }
        }

        for (visit_idx, (visit_layout, plane)) in
            self.layout.attention().iter().zip(&self.visits).enumerate()
        {
            let runs = match visit_layout.sliding {
                Some(sw) => sw.cell_runs(fed),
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

        StateSnapshot::from_parts(self.shape.clone(), fed, data)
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
        // the exact rows were replaced: refit what the imported length seals
        self.fit_derived_pages();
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

    /// Two attention visits of 2 KV heads x 16: deterministic rows for `from..to`.
    fn fill_kv(state: &mut HostStepState, from: usize, to: usize) {
        for visit in 0..2 {
            let (keys, mut values) = state.visit_kv_mut(visit).unwrap();
            for row in from..to {
                for plane in [&mut *keys, values.as_deref_mut().unwrap()] {
                    for i in 0..32 {
                        plane[row * 32 + i] =
                            ((row * 131 + visit * 29 + i * 7) % 97) as f32 / 32.0 - 1.5;
                    }
                }
            }
        }
    }

    fn expect_same_exact_state(a: &HostStepState, b: &HostStepState) {
        assert_eq!(a.fed(), b.fed());
        assert_eq!(
            a.export_snapshot().unwrap().buffer(),
            b.export_snapshot().unwrap().buffer()
        );
    }

    fn derived_kv_state(quota: &Arc<Quota>) -> HostStepState {
        HostStepState::new(mamba_f32_layout(96, 0, 0, 0, 2, 2, 16).unwrap())
            .unwrap()
            .with_derived(
                Arc::clone(quota),
                [3; 32],
                CodecConfig {
                    chunk_rows: 32,
                    ..CodecConfig::k2v1()
                },
            )
    }

    #[test]
    fn derived_pages_follow_sealed_chunks_and_leave_the_exact_state_untouched() {
        use super::super::derived_state::Plane;

        let plain = HostStepState::new(mamba_f32_layout(96, 0, 0, 0, 2, 2, 16).unwrap()).unwrap();
        assert!(plain.derived().is_none(), "off unless asked");
        let mut derived = derived_kv_state(&Arc::new(Quota::new(0, 1 << 20)));
        let mut plain = plain;

        for (from, to) in [(0, 40), (40, 96)] {
            for state in [&mut plain, &mut derived] {
                fill_kv(state, from, to);
                state.advance(to - from).unwrap();
            }
        }
        let store = derived.derived().unwrap();
        // 3 sealed chunks x 2 visits x 2 KV heads x 2 planes, 16 floats wide, tenant-owned
        assert_eq!(
            (store.len(), store.failures(), store.offered_rows()),
            (24, 0, 96)
        );
        assert!(store.pages().all(|p| {
            let k = p.inputs().key;
            k.rows == 32 && k.tenant == [3; 32] && p.inputs().row_width == 16
        }));
        let keys = |store: &super::super::derived_state::DerivedStore| {
            store
                .pages()
                .filter(|p| p.inputs().key.plane == Plane::Key)
                .map(|p| p.identity())
                .collect::<Vec<_>>()
        };
        let first_keys = keys(store);
        assert_eq!(first_keys.len(), 12);
        expect_same_exact_state(&plain, &derived);

        // rollback to 40 rows keeps the first chunk; re-advancing fits the same pages again
        derived.set_fed(40).unwrap();
        let store = derived.derived().unwrap();
        assert_eq!((store.len(), store.offered_rows()), (8, 32));
        derived.advance(56).unwrap();
        assert_eq!(keys(derived.derived().unwrap()), first_keys);
        expect_same_exact_state(&plain, &derived);
    }

    #[test]
    fn derived_pages_follow_an_imported_snapshot_and_reset_with_the_state() {
        let mut derived = derived_kv_state(&Arc::new(Quota::new(0, 1 << 20)));
        let mut plain = HostStepState::new(derived.layout().clone()).unwrap();
        for state in [&mut plain, &mut derived] {
            fill_kv(state, 0, 96);
            state.advance(96).unwrap();
        }
        let store = derived.derived().unwrap();
        assert_eq!((store.len(), store.failures()), (24, 0));
        let before: Vec<_> = store.pages().map(|p| p.identity()).collect();

        // rows 90..96 change in the exact state of `plain` only: chunk 2 gives new pages
        for visit in 0..2 {
            let (keys, mut values) = plain.visit_kv_mut(visit).unwrap();
            for row in 90..96 {
                for i in 0..32 {
                    keys[row * 32 + i] += 0.25;
                    values.as_mut().unwrap()[row * 32 + i] -= 0.25;
                }
            }
        }
        derived
            .import_snapshot(&plain.export_snapshot().unwrap())
            .unwrap();
        let after: Vec<_> = derived
            .derived()
            .unwrap()
            .pages()
            .map(|p| p.identity())
            .collect();
        assert_eq!(after.len(), 24);
        assert_eq!(after.iter().filter(|id| before.contains(id)).count(), 16);
        expect_same_exact_state(&plain, &derived);

        plain.reset();
        derived.reset();
        let store = derived.derived().unwrap();
        assert_eq!(
            (store.len(), store.bytes(), store.offered_rows()),
            (0, 0, 0)
        );
        expect_same_exact_state(&plain, &derived);
    }

    #[test]
    fn host_step_state_derived_quota_tracks_through_bound_resource_ledger() {
        use crate::family::mem::resource_ledger::{
            PhysicalMemoryDomain, ResourceCategory, ResourceLedger,
        };

        let ledger = Arc::new(ResourceLedger::discrete(0, 1 << 20));
        let mut derived = derived_kv_state(&Arc::new(Quota::new(0, 1 << 20)));
        derived.bind_resource_ledger(Arc::clone(&ledger), PhysicalMemoryDomain::HostRam);
        fill_kv(&mut derived, 0, 64);
        derived.advance(64).unwrap();
        let bytes = derived.derived().unwrap().bytes();
        assert!(bytes > 0);
        let snap = ledger.snapshot();
        assert!(
            snap.category(PhysicalMemoryDomain::HostRam, ResourceCategory::GlobalKv)
                .backed_bytes
                >= bytes as u64
        );
        derived.reset();
        let snap_reset = ledger.snapshot();
        assert_eq!(
            snap_reset
                .category(PhysicalMemoryDomain::HostRam, ResourceCategory::GlobalKv)
                .backed_bytes,
            0
        );
    }

    #[test]
    fn host_step_state_try_new_with_ledger_enforces_budget_clone_and_drop_reclamation() {
        let layout = mamba_f32_layout(64, 2, 16, 32, 2, 2, 16).unwrap();
        let total = layout.standalone_bytes().unwrap();
        let rec_bytes = layout.recurrent().total_bytes as u64;
        let kv_bytes = total.saturating_sub(rec_bytes);
        assert!(rec_bytes > 0 && kv_bytes > 0);

        // Exhausted headroom fails closed BEFORE allocating buffers.
        let tight = Arc::new(ResourceLedger::discrete(0, total - 1));
        assert!(matches!(
            HostStepState::try_new_with_ledger(
                layout.clone(),
                &tight,
                PhysicalMemoryDomain::HostRam,
            ),
            Err(EngError::MemoryPlan(_))
        ));
        assert_eq!(
            tight
                .snapshot()
                .domain(PhysicalMemoryDomain::HostRam)
                .backed_bytes,
            0
        );

        // Sufficient room admits 2 copies cleanly (`clone` simulates `import_snapshot` transient).
        let ledger = Arc::new(ResourceLedger::discrete(0, total * 3));
        {
            let st =
                HostStepState::try_new_with_ledger(layout, &ledger, PhysicalMemoryDomain::HostRam)
                    .expect("admitted within host budget");
            let snap1 = ledger.snapshot();
            assert_eq!(
                snap1
                    .category(
                        PhysicalMemoryDomain::HostRam,
                        ResourceCategory::RecurrentState
                    )
                    .backed_bytes,
                rec_bytes
            );
            assert_eq!(
                snap1
                    .category(
                        PhysicalMemoryDomain::HostRam,
                        ResourceCategory::SessionState
                    )
                    .backed_bytes,
                kv_bytes
            );

            let cloned = st.clone();
            let snap2 = ledger.snapshot();
            assert_eq!(
                snap2.domain(PhysicalMemoryDomain::HostRam).backed_bytes,
                total * 2
            );
            drop(cloned);
            assert_eq!(
                ledger
                    .snapshot()
                    .domain(PhysicalMemoryDomain::HostRam)
                    .backed_bytes,
                total
            );
        }
        assert_eq!(
            ledger
                .snapshot()
                .domain(PhysicalMemoryDomain::HostRam)
                .backed_bytes,
            0
        );
    }
}
