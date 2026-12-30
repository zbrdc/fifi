//! Portable host-backed recurrent and attention KV state over canonical [`StepStateLayout`].
//!
//! Owns F32 recurrent convolution rings (`RecurrentKind::DeltaNet`, `RecurrentKind::Mamba`,
//! or `RecurrentKind::Conv`) and recurrent state records. It also owns per-visit F32 attention key
//! and optional value planes. Those planes include sliding window rings and single-plane latent MLA
//! visits where `v_format` is `None`. Exports and imports self-contained [`StateSnapshot`] payloads
//! under the shared `step-state-v2` layout contract with zero device types.

use std::sync::{Arc, OnceLock};

use super::chunk_identity::optional_tenant_scope_digest;
use super::derived_state::{CodecConfig, DerivedStore, PageKey, Plane, PlaneView};
use super::layout::{
    AttentionSpec, AttentionVisitLayout, PositionEncoding, QsaIndexFormat, RecurrentKind,
    StepStateLayout, ring_cell_runs,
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
enum HostIndexKeys {
    F32(Vec<f32>),
    Int8G32(Vec<u8>),
}

#[derive(Clone, Debug, PartialEq)]
struct HostVisitPlanes {
    row_floats: usize,
    physical_rows: usize,
    keys: Vec<f32>,
    values: Option<Vec<f32>>,
    raw_ring: Vec<f32>,
    index_keys: Option<HostIndexKeys>,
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
    /// KVQ code pages of the sealed rows. They are present only on request from the switch
    /// or a builder.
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

fn alloc_zeroed_u8(len: usize, what: &str) -> Result<Vec<u8>, EngError> {
    let mut out = Vec::new();
    out.try_reserve_exact(len).map_err(|err| {
        EngError::MemoryPlan(format!(
            "host step state: cannot allocate {len} bytes for {what}: {err}"
        ))
    })?;
    out.resize(len, 0);
    Ok(out)
}

fn alloc_visit_indexer(
    visit: &AttentionVisitLayout,
) -> Result<(Vec<f32>, Option<HostIndexKeys>), EngError> {
    let Some(indexer) = visit.indexer else {
        return Ok((Vec::new(), None));
    };
    let raw_bytes = indexer.raw_ring_bytes()?;
    if !raw_bytes.is_multiple_of(size_of::<f32>()) {
        return Err(EngError::BadRequest(format!(
            "host step state: QSA raw ring bytes {raw_bytes} is not a multiple of 4"
        )));
    }
    let raw_ring = if raw_bytes == 0 {
        Vec::new()
    } else {
        alloc_zeroed_f32(raw_bytes / size_of::<f32>(), "qsa raw ring")?
    };
    let idx_bytes = indexer.index_key_bytes(visit.physical_rows)?;
    let index_keys = match indexer.format {
        QsaIndexFormat::F32 => {
            if !idx_bytes.is_multiple_of(size_of::<f32>()) {
                return Err(EngError::BadRequest(format!(
                    "host step state: QSA F32 index key bytes {idx_bytes} is not a multiple of 4"
                )));
            }
            HostIndexKeys::F32(alloc_zeroed_f32(
                idx_bytes / size_of::<f32>(),
                "qsa index keys",
            )?)
        }
        QsaIndexFormat::Int8G32 => {
            HostIndexKeys::Int8G32(alloc_zeroed_u8(idx_bytes, "qsa index keys")?)
        }
    };
    Ok((raw_ring, Some(index_keys)))
}

fn host_state_ledger_split(layout: &StepStateLayout) -> Result<(u64, u64), EngError> {
    let total = layout.standalone_bytes()?;
    let recurrent_bytes = (layout.recurrent().total_bytes as u64)
        .saturating_add(layout.qsa_raw_rings_bytes() as u64)
        .min(total);
    let kv_bytes = total.saturating_sub(recurrent_bytes);
    Ok((recurrent_bytes, kv_bytes))
}

fn export_visit_index_keys(
    dst: &mut Vec<u8>,
    visit: &AttentionVisitLayout,
    plane: &HostVisitPlanes,
    fed: usize,
) -> Result<(), EngError> {
    let Some(indexer) = visit.indexer else {
        return Ok(());
    };
    let idx_bytes = indexer.index_key_bytes(fed)?;
    match &plane.index_keys {
        Some(HostIndexKeys::F32(vals)) => {
            debug_assert!(idx_bytes.is_multiple_of(size_of::<f32>()));
            let count = idx_bytes / size_of::<f32>();
            let slice = vals.get(..count).ok_or_else(|| {
                EngError::Checkpoint("host step state: QSA F32 index keys truncated".into())
            })?;
            append_f32_le(dst, slice, "qsa index keys")
        }
        Some(HostIndexKeys::Int8G32(bytes)) => {
            let slice = bytes.get(..idx_bytes).ok_or_else(|| {
                EngError::Checkpoint("host step state: QSA Int8G32 index keys truncated".into())
            })?;
            dst.extend_from_slice(slice);
            Ok(())
        }
        None => Err(EngError::Checkpoint(
            "host step state: missing QSA index keys buffer".into(),
        )),
    }
}

fn import_visit_index_keys(
    src: &[u8],
    cursor: &mut usize,
    visit: &AttentionVisitLayout,
    plane: &mut HostVisitPlanes,
    fed: usize,
) -> Result<(), EngError> {
    let Some(indexer) = visit.indexer else {
        return Ok(());
    };
    let idx_bytes = indexer.index_key_bytes(fed)?;
    match &mut plane.index_keys {
        Some(HostIndexKeys::F32(vals)) => {
            debug_assert!(idx_bytes.is_multiple_of(size_of::<f32>()));
            let count = idx_bytes / size_of::<f32>();
            let dst = vals.get_mut(..count).ok_or_else(|| {
                EngError::Checkpoint("host step state: QSA F32 index keys truncated".into())
            })?;
            read_f32_le_into(src, cursor, dst, "qsa index keys")
        }
        Some(HostIndexKeys::Int8G32(bytes)) => {
            let end = cursor
                .checked_add(idx_bytes)
                .filter(|&e| e <= src.len())
                .ok_or_else(|| {
                    EngError::Checkpoint(format!(
                        "host step state: snapshot truncated reading qsa index keys ({idx_bytes} B at {})",
                        *cursor
                    ))
                })?;
            let dst = bytes.get_mut(..idx_bytes).ok_or_else(|| {
                EngError::Checkpoint("host step state: QSA Int8G32 index keys truncated".into())
            })?;
            dst.copy_from_slice(&src[*cursor..end]);
            *cursor = end;
            Ok(())
        }
        None => Err(EngError::Checkpoint(
            "host step state: missing QSA index keys buffer".into(),
        )),
    }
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
    /// Allocates zero-initialized F32 recurrent slots and per-visit KV planes for `layout`.
    /// Without enough physical headroom for the standalone host buffers, it fails closed
    /// via [`ResourceLedger::try_reserve`].
    pub(crate) fn try_new_with_ledger(
        layout: StepStateLayout,
        ledger: &Arc<ResourceLedger>,
        domain: PhysicalMemoryDomain,
    ) -> Result<Self, EngError> {
        let (recurrent_bytes, kv_bytes) = host_state_ledger_split(&layout)?;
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
        if layout.extra_fixed().bytes > 0 {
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
            {
                return Err(EngError::BadRequest(format!(
                    "host step state: visit {idx} requires F32 KV planes"
                )));
            }
            if visit.sliding.is_some() && visit.indexer.is_some() {
                return Err(EngError::BadRequest(format!(
                    "host step state: visit {idx} cannot combine sliding window and sparse indexer"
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
            let (raw_ring, index_keys) = alloc_visit_indexer(visit)?;
            visits.push(HostVisitPlanes {
                row_floats,
                physical_rows: visit.physical_rows,
                keys,
                values,
                raw_ring,
                index_keys,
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
            let (recurrent_bytes, kv_bytes) =
                host_state_ledger_split(&self.layout).unwrap_or((0, 0));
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

    /// Fits the derived pages of every full-history visit over the chunks sealed since the last
    /// call. Sliding-window visits hold ring cells, not logical rows, and are not derived. The
    /// store counts a refused fit. The exact state stays untouched.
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
            visit.raw_ring.fill(0.0);
            match &mut visit.index_keys {
                Some(HostIndexKeys::F32(vals)) => vals.fill(0.0),
                Some(HostIndexKeys::Int8G32(bytes)) => bytes.fill(0),
                None => {}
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

    #[cfg(test)]
    pub(crate) fn visit_qsa_raw_ring(&self, visit: usize) -> Option<&[f32]> {
        Some(self.visits.get(visit)?.raw_ring.as_slice())
    }

    #[cfg(test)]
    pub(crate) fn visit_qsa_raw_ring_mut(&mut self, visit: usize) -> Option<&mut [f32]> {
        Some(self.visits.get_mut(visit)?.raw_ring.as_mut_slice())
    }

    #[cfg(test)]
    pub(crate) fn visit_index_keys_f32(&self, visit: usize) -> Option<&[f32]> {
        match self.visits.get(visit)?.index_keys.as_ref()? {
            HostIndexKeys::F32(vals) => Some(vals.as_slice()),
            HostIndexKeys::Int8G32(_) => None,
        }
    }

    #[cfg(test)]
    pub(crate) fn visit_index_keys_f32_mut(&mut self, visit: usize) -> Option<&mut [f32]> {
        match self.visits.get_mut(visit)?.index_keys.as_mut()? {
            HostIndexKeys::F32(vals) => Some(vals.as_mut_slice()),
            HostIndexKeys::Int8G32(_) => None,
        }
    }

    #[cfg(test)]
    pub(crate) fn visit_index_keys_int8(&self, visit: usize) -> Option<&[u8]> {
        match self.visits.get(visit)?.index_keys.as_ref()? {
            HostIndexKeys::Int8G32(bytes) => Some(bytes.as_slice()),
            HostIndexKeys::F32(_) => None,
        }
    }

    #[cfg(test)]
    pub(crate) fn visit_index_keys_int8_mut(&mut self, visit: usize) -> Option<&mut [u8]> {
        match self.visits.get_mut(visit)?.index_keys.as_mut()? {
            HostIndexKeys::Int8G32(bytes) => Some(bytes.as_mut_slice()),
            HostIndexKeys::F32(_) => None,
        }
    }

    fn export_qsa_raw_rings(&self, dst: &mut Vec<u8>) -> Result<(), EngError> {
        let Some(extra_bytes) = self.shape.extra_fixed else {
            return Ok(());
        };
        let start = dst.len();
        for plane in &self.visits {
            if !plane.raw_ring.is_empty() {
                append_f32_le(dst, &plane.raw_ring, "qsa raw ring")?;
            }
        }
        let written = dst.len() - start;
        if written != extra_bytes {
            return Err(EngError::Checkpoint(format!(
                "host step state: QSA raw ring export wrote {written} B, expected {extra_bytes} B"
            )));
        }
        Ok(())
    }

    fn import_qsa_raw_rings(
        &self,
        buf: &[u8],
        cursor: &mut usize,
        visits: &mut [HostVisitPlanes],
    ) -> Result<(), EngError> {
        let Some(extra_bytes) = self.shape.extra_fixed else {
            return Ok(());
        };
        let start = *cursor;
        for plane in visits {
            if !plane.raw_ring.is_empty() {
                read_f32_le_into(buf, cursor, &mut plane.raw_ring, "qsa raw ring")?;
            }
        }
        let read = *cursor - start;
        if read != extra_bytes {
            return Err(EngError::Checkpoint(format!(
                "host step state: QSA raw ring import read {read} B, expected {extra_bytes} B"
            )));
        }
        Ok(())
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

        self.export_qsa_raw_rings(&mut data)?;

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
            export_visit_index_keys(&mut data, visit_layout, plane, fed)?;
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

        self.import_qsa_raw_rings(buf, &mut cursor, &mut next.visits)?;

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
            import_visit_index_keys(buf, &mut cursor, visit_layout, plane, fed)?;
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

    fn qsa_layout(
        rows: usize,
        ratio: u32,
        idx_dim: u32,
        format: QsaIndexFormat,
    ) -> StepStateLayout {
        use crate::family::step::layout::QsaIndexerSpec;
        let indexer = QsaIndexerSpec::with_format(ratio, idx_dim, format).expect("indexer spec");
        let mut spec = AttentionSpec::uniform(
            KvFormat::F32,
            KvRowShape {
                heads_kv: 1,
                head_dim: 4,
            },
            None,
        );
        spec.indexer = Some(indexer);
        StepStateLayout::builder(rows)
            .position_encoding(PositionEncoding::None)
            .push_attention(spec)
            .finalize()
            .expect("valid QSA layout")
    }

    #[test]
    fn qsa_f32_host_state_roundtrips_resets_and_rejects_nan_and_extra_fixed() {
        let layout = qsa_layout(8, 4, 32, QsaIndexFormat::F32);
        let total = layout.standalone_bytes().unwrap();
        let ledger = Arc::new(ResourceLedger::discrete(0, total));
        let mut st = HostStepState::try_new_with_ledger(
            layout.clone(),
            &ledger,
            PhysicalMemoryDomain::HostRam,
        )
        .expect("QSA F32 host state admitted");
        assert_eq!(
            ledger
                .snapshot()
                .domain(PhysicalMemoryDomain::HostRam)
                .backed_bytes,
            total
        );
        assert_eq!(
            ledger
                .snapshot()
                .category(
                    PhysicalMemoryDomain::HostRam,
                    ResourceCategory::RecurrentState
                )
                .backed_bytes,
            512
        );
        assert_eq!(
            ledger
                .snapshot()
                .category(
                    PhysicalMemoryDomain::HostRam,
                    ResourceCategory::SessionState
                )
                .backed_bytes,
            total - 512
        );
        assert_eq!(st.visit_qsa_raw_ring(0).unwrap().len(), 128);
        assert_eq!(st.visit_index_keys_f32(0).unwrap().len(), 64);
        assert!(st.visit_index_keys_int8(0).is_none());
        assert_eq!(st.snapshot_shape().extra_fixed, Some(512));

        // fed = 0 round-trip preserves raw_ring (ExtraFixed) with zero IndexKeys bytes.
        st.visit_qsa_raw_ring_mut(0).unwrap()[3] = 2.75;
        let snap0 = st.export_snapshot().expect("export fed=0");
        assert_eq!(snap0.buffer().len(), 512);
        let mut dst0 = HostStepState::new(layout.clone()).expect("dst0");
        dst0.import_snapshot(&snap0).expect("import fed=0");
        assert_eq!(dst0.visit_qsa_raw_ring(0).unwrap()[3], 2.75);

        // Fill KV, raw_ring, and two pooled blocks for fed = 5 (partial open block: cap_blocks(5) == 2).
        for (i, v) in st.visit_qsa_raw_ring_mut(0).unwrap().iter_mut().enumerate() {
            *v = (i as f32 + 1.0) * 0.125;
        }
        for (i, v) in st
            .visit_index_keys_f32_mut(0)
            .unwrap()
            .iter_mut()
            .enumerate()
        {
            *v = -((i as f32 + 1.0) * 0.25);
        }
        {
            let (keys, Some(vals)) = st.visit_kv_mut(0).unwrap() else {
                panic!("expected two-plane visit");
            };
            for i in 0..(8 * 4) {
                keys[i] = i as f32 * 0.5;
                vals[i] = -(i as f32) * 0.5;
            }
        }
        for fed in [5, 8] {
            st.set_fed(fed).unwrap();
            let snap = st.export_snapshot().expect("export QSA F32");
            let mut restored = HostStepState::new(layout.clone()).expect("restored");
            restored.import_snapshot(&snap).expect("import QSA F32");
            assert_eq!(restored.fed(), fed);
            assert_eq!(restored.visit_qsa_raw_ring(0), st.visit_qsa_raw_ring(0));
            assert_eq!(restored.visit_index_keys_f32(0), st.visit_index_keys_f32(0));
            assert_eq!(
                &restored.visit_keys(0).unwrap()[..fed * 4],
                &st.visit_keys(0).unwrap()[..fed * 4]
            );
            assert!(
                restored.visit_keys(0).unwrap()[fed * 4..]
                    .iter()
                    .all(|&v| v == 0.0)
            );
        }

        // Corrupt raw_ring (offset 0) and F32 index_keys (trailing 256 B) with NaN: both fail closed.
        st.set_fed(5).unwrap();
        let snap5 = st.export_snapshot().expect("export fed=5");
        let mut restored = HostStepState::new(layout.clone()).expect("restored");
        restored.import_snapshot(&snap5).expect("seed restored");
        let before_raw = restored.visit_qsa_raw_ring(0).unwrap().to_vec();
        let before_idx = restored.visit_index_keys_f32(0).unwrap().to_vec();

        let mut bad_ring = snap5.buffer().to_vec();
        bad_ring[0..4].copy_from_slice(&f32::NAN.to_le_bytes());
        let bad_ring_snap = StateSnapshot::from_parts(snap5.shape().clone(), 5, bad_ring).unwrap();
        assert!(restored.import_snapshot(&bad_ring_snap).is_err());
        assert_eq!(
            restored.visit_qsa_raw_ring(0).unwrap(),
            before_raw.as_slice()
        );

        let mut bad_idx = snap5.buffer().to_vec();
        let idx_off = bad_idx.len() - 256;
        bad_idx[idx_off..idx_off + 4].copy_from_slice(&f32::NAN.to_le_bytes());
        let bad_idx_snap = StateSnapshot::from_parts(snap5.shape().clone(), 5, bad_idx).unwrap();
        assert!(restored.import_snapshot(&bad_idx_snap).is_err());
        assert_eq!(
            restored.visit_index_keys_f32(0).unwrap(),
            before_idx.as_slice()
        );

        st.reset();
        assert!(st.visit_qsa_raw_ring(0).unwrap().iter().all(|&v| v == 0.0));
        assert!(
            st.visit_index_keys_f32(0)
                .unwrap()
                .iter()
                .all(|&v| v == 0.0)
        );

        // Arbitrary device extra_fixed bytes remain rejected.
        let extra = StepStateLayout::builder(8)
            .position_encoding(PositionEncoding::None)
            .extra_fixed_bytes(16)
            .finalize()
            .expect("extra fixed layout");
        assert!(matches!(
            HostStepState::new(extra),
            Err(EngError::BadRequest(_))
        ));
    }

    #[test]
    fn qsa_int8g32_host_state_roundtrips_partial_and_full_blocks() {
        let layout = qsa_layout(8, 4, 32, QsaIndexFormat::Int8G32);
        let mut st = HostStepState::new(layout.clone()).expect("QSA Int8G32 host state");
        assert_eq!(st.visit_index_keys_int8(0).unwrap().len(), 68);
        assert!(st.visit_index_keys_f32(0).is_none());
        assert_eq!(st.visit_qsa_raw_ring(0).unwrap().len(), 128);

        for (i, b) in st
            .visit_index_keys_int8_mut(0)
            .unwrap()
            .iter_mut()
            .enumerate()
        {
            *b = (i as u8).wrapping_mul(7).wrapping_add(3);
        }
        st.visit_qsa_raw_ring_mut(0).unwrap()[127] = -4.5;
        st.set_fed(5).unwrap();

        let snap = st.export_snapshot().expect("export Int8G32");
        let idx_part = snap.shape().parts(5).unwrap().pop().unwrap();
        assert_eq!(idx_part.bytes, 68);
        let mut restored = HostStepState::new(layout).expect("restored");
        restored.import_snapshot(&snap).expect("import Int8G32");
        assert_eq!(
            restored.visit_index_keys_int8(0),
            st.visit_index_keys_int8(0)
        );
        assert_eq!(restored.visit_qsa_raw_ring(0), st.visit_qsa_raw_ring(0));

        // Direct truncation check: 67 B < required 68 B for fed = 5 fails without mutating.
        let before_int8 = restored.visit_index_keys_int8(0).unwrap().to_vec();
        let mut cursor = 0usize;
        let err = import_visit_index_keys(
            &[0u8; 67],
            &mut cursor,
            &restored.layout.attention()[0],
            &mut restored.visits[0],
            5,
        )
        .expect_err("truncated Int8G32 index keys must fail closed");
        assert!(matches!(err, EngError::Checkpoint(_)));
        assert_eq!(cursor, 0);
        assert_eq!(
            restored.visit_index_keys_int8(0).unwrap(),
            before_int8.as_slice()
        );

        st.reset();
        assert!(st.visit_index_keys_int8(0).unwrap().iter().all(|&b| b == 0));
    }

    #[test]
    fn qsa_ratio_one_host_state_uses_zero_raw_ring() {
        let layout = qsa_layout(8, 1, 32, QsaIndexFormat::F32);
        let mut st = HostStepState::new(layout.clone()).expect("QSA ratio=1 host state");
        assert!(st.visit_qsa_raw_ring(0).unwrap().is_empty());
        assert_eq!(st.snapshot_shape().extra_fixed, None);
        assert_eq!(st.visit_index_keys_f32(0).unwrap().len(), 8 * 32);

        for (i, v) in st
            .visit_index_keys_f32_mut(0)
            .unwrap()
            .iter_mut()
            .enumerate()
        {
            *v = (i as f32 + 1.0) * 0.5;
        }
        st.set_fed(5).unwrap();
        let snap = st.export_snapshot().expect("export ratio=1");
        let mut restored = HostStepState::new(layout).expect("restored");
        restored.import_snapshot(&snap).expect("import ratio=1");
        assert_eq!(
            &restored.visit_index_keys_f32(0).unwrap()[..5 * 32],
            &st.visit_index_keys_f32(0).unwrap()[..5 * 32]
        );
        assert!(
            restored.visit_index_keys_f32(0).unwrap()[5 * 32..]
                .iter()
                .all(|&v| v == 0.0)
        );
    }

    #[test]
    fn qsa_mixed_multi_visit_host_state_roundtrips_and_splits_ledger_categories() {
        use crate::family::step::layout::QsaIndexerSpec;

        let make_visit = |indexer: Option<QsaIndexerSpec>| {
            let mut spec = AttentionSpec::uniform(
                KvFormat::F32,
                KvRowShape {
                    heads_kv: 1,
                    head_dim: 4,
                },
                None,
            );
            spec.indexer = indexer;
            spec
        };
        let layout = StepStateLayout::builder(8)
            .position_encoding(PositionEncoding::None)
            .push_attention(make_visit(None))
            .push_attention(make_visit(Some(
                QsaIndexerSpec::with_format(4, 32, QsaIndexFormat::F32).unwrap(),
            )))
            .push_attention(make_visit(Some(
                QsaIndexerSpec::with_format(1, 32, QsaIndexFormat::F32).unwrap(),
            )))
            .push_attention(make_visit(Some(
                QsaIndexerSpec::with_format(8, 32, QsaIndexFormat::Int8G32).unwrap(),
            )))
            .finalize()
            .expect("valid mixed multi-visit layout");

        let total = layout.standalone_bytes().unwrap();
        let ledger = Arc::new(ResourceLedger::discrete(0, total));
        let mut st = HostStepState::try_new_with_ledger(
            layout.clone(),
            &ledger,
            PhysicalMemoryDomain::HostRam,
        )
        .expect("mixed host state admitted");
        // Visit 1 raw ring (512 B) + visit 3 raw ring (1024 B) = 1536 B; visit 2 has ratio=1 (0 B).
        assert_eq!(st.snapshot_shape().extra_fixed, Some(1536));
        let snap_ledger = ledger.snapshot();
        assert_eq!(
            snap_ledger
                .category(
                    PhysicalMemoryDomain::HostRam,
                    ResourceCategory::RecurrentState
                )
                .backed_bytes,
            1536
        );
        assert_eq!(
            snap_ledger
                .category(
                    PhysicalMemoryDomain::HostRam,
                    ResourceCategory::SessionState
                )
                .backed_bytes,
            total - 1536
        );

        for visit in 0..4 {
            let (keys, Some(vals)) = st.visit_kv_mut(visit).unwrap() else {
                panic!("expected two-plane visit {visit}");
            };
            for i in 0..(8 * 4) {
                keys[i] = (visit * 100 + i + 1) as f32 * 0.25;
                vals[i] = -((visit * 100 + i + 1) as f32) * 0.125;
            }
        }
        assert!(st.visit_qsa_raw_ring(0).unwrap().is_empty());
        assert!(st.visit_qsa_raw_ring(2).unwrap().is_empty());
        for (i, v) in st.visit_qsa_raw_ring_mut(1).unwrap().iter_mut().enumerate() {
            *v = (i as f32 + 1.0) * 0.5;
        }
        for (i, v) in st.visit_qsa_raw_ring_mut(3).unwrap().iter_mut().enumerate() {
            *v = -((i as f32 + 1.0) * 0.25);
        }
        for (i, v) in st
            .visit_index_keys_f32_mut(1)
            .unwrap()
            .iter_mut()
            .enumerate()
        {
            *v = (i as f32 + 10.0) * 0.125;
        }
        for (i, v) in st
            .visit_index_keys_f32_mut(2)
            .unwrap()
            .iter_mut()
            .enumerate()
        {
            *v = -((i as f32 + 20.0) * 0.125);
        }
        for (i, b) in st
            .visit_index_keys_int8_mut(3)
            .unwrap()
            .iter_mut()
            .enumerate()
        {
            *b = (i as u8).wrapping_mul(13).wrapping_add(5);
        }

        st.set_fed(5).unwrap();
        let snap = st.export_snapshot().expect("export mixed");
        let mut restored = HostStepState::new(layout).expect("restored");
        restored.import_snapshot(&snap).expect("import mixed");
        assert_eq!(restored.fed(), 5);
        for visit in 0..4 {
            assert_eq!(
                &restored.visit_keys(visit).unwrap()[..20],
                &st.visit_keys(visit).unwrap()[..20]
            );
            assert!(
                restored.visit_keys(visit).unwrap()[20..]
                    .iter()
                    .all(|&v| v == 0.0)
            );
            assert_eq!(
                restored.visit_qsa_raw_ring(visit),
                st.visit_qsa_raw_ring(visit)
            );
        }
        assert_eq!(restored.visit_index_keys_f32(1), st.visit_index_keys_f32(1));
        assert_eq!(
            &restored.visit_index_keys_f32(2).unwrap()[..5 * 32],
            &st.visit_index_keys_f32(2).unwrap()[..5 * 32]
        );
        assert!(
            restored.visit_index_keys_f32(2).unwrap()[5 * 32..]
                .iter()
                .all(|&v| v == 0.0)
        );
        assert_eq!(
            restored.visit_index_keys_int8(3),
            st.visit_index_keys_int8(3)
        );

        st.reset();
        for visit in 0..4 {
            assert!(st.visit_keys(visit).unwrap().iter().all(|&v| v == 0.0));
            assert!(
                st.visit_qsa_raw_ring(visit)
                    .unwrap()
                    .iter()
                    .all(|&v| v == 0.0)
            );
            if let Some(vals) = st.visit_index_keys_f32(visit) {
                assert!(vals.iter().all(|&v| v == 0.0));
            }
            if let Some(bytes) = st.visit_index_keys_int8(visit) {
                assert!(bytes.iter().all(|&b| b == 0));
            }
        }
    }
}
