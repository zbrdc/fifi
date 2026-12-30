//! Portable per-visit host snapshot representation for `family::step`.
//!
//! [`SnapshotShape`] describes the canonical byte order of a [`StateSnapshot`]. First come optional
//! recurrent convolution rings and state records (tagged by [`RecurrentKind`]). Each attention
//! visit's stored key plane and optional value plane follow in that visit's own [`KvRowShape`],
//! [`KvFormat`], and sliding-window policy.
//!
//! This module contains no CUDA or Metal types so host builds, disk-tier persistence, and device
//! runners share one snapshot contract.

use std::rc::Rc;

#[cfg(test)]
use super::layout::KV_INT8_G32;
use super::layout::{
    PositionEncoding, QsaIndexFormat, QsaIndexerSpec, RecurrentKind, StepStateLayout,
};
use crate::EngError;
use crate::family::kv_disk::RecurrenceDescriptor;
use crate::family::kv_format::{KvFormat, KvRowShape, KvTransformMeta};
use crate::family::session::Kept;

/// Canonical sliding-window policy carried inside [`VisitSnapshotShape`], independent of any
/// session's runtime ring capacity so snapshots restore across different ring capacities.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct WindowSnapshotSpec {
    pub(crate) window: usize,
    pub(crate) rollback_slack: usize,
}

impl WindowSnapshotSpec {
    /// Logical position range `[first_stored_row, fed)` stored in a snapshot at `fed`.
    pub(crate) fn stored_range(self, fed: usize) -> std::ops::Range<usize> {
        let keep = self.window.saturating_add(self.rollback_slack);
        fed.saturating_sub(keep)..fed
    }
}

/// Per-visit geometry carried inside [`SnapshotShape`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct VisitSnapshotShape {
    pub(crate) row_shape: KvRowShape,
    pub(crate) k_format: KvFormat,
    pub(crate) v_format: Option<KvFormat>,
    pub(crate) window: Option<WindowSnapshotSpec>,
    pub(crate) indexer: Option<QsaIndexerSpec>,
}

impl VisitSnapshotShape {
    /// Logical position range stored by this visit in a snapshot at `fed`.
    pub(crate) fn stored_range(self, fed: usize) -> std::ops::Range<usize> {
        match self.window {
            Some(win) => win.stored_range(fed),
            None => 0..fed,
        }
    }
}

/// What a [`StateSnapshot`] holds, in the order of its buffer. First are the recurrent ring
/// and record (present for states that carry them, each whole, tagged by [`RecurrentKind`]). Next
/// are optional auxiliary fixed rings (such as QSA open-block raw rings and PLE conv ring). Then,
/// for every attention visit, follow the stored positions of its key plane, optional value plane,
/// and optional pooled QSA indexer keys.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct SnapshotShape {
    pub(crate) recurrent_kind: Option<RecurrentKind>,
    pub(crate) ring: Option<usize>,
    pub(crate) record: Option<usize>,
    pub(crate) extra_fixed: Option<usize>,
    pub(crate) visits: Vec<VisitSnapshotShape>,
    /// Per-visit KV transform and stored representation metadata. Normalized to empty with every
    /// visit using [`KvTransformMeta::NONE`] so legacy unrotated shapes remain bit-equal.
    pub(crate) visit_transforms: Vec<KvTransformMeta>,
    pub(crate) position_encoding: Option<PositionEncoding>,
    /// The looped-depth walk the shape's visits list realizes (stock for a plain list). The
    /// per-visit list already names every visit. The descriptor adds the passes, the core and the
    /// adapter digest to the load identity.
    pub(crate) recurrence: RecurrenceDescriptor,
}

/// What one part of a [`StateSnapshot`]'s buffer holds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PartKind {
    /// The recurrent convolution rings: the same size at any length.
    Ring,
    /// The recurrent state records: the same size at any length.
    Record,
    /// Auxiliary non-position fixed rings (QSA raw-key rings, PLE conv ring).
    ExtraFixed,
    /// One full-attention visit's keys of positions `0..fed`.
    Keys,
    /// One full-attention visit's values of positions `0..fed`.
    Values,
    /// One sparse-attention visit's pooled indexer keys covering `0..fed` (`ceil(fed / ratio)`).
    IndexKeys,
    /// One sliding-window visit's keys of positions `first_stored_row..fed` in logical order.
    WindowKeys,
    /// One sliding-window visit's values of positions `first_stored_row..fed` in logical order.
    WindowValues,
}

/// One part of a [`StateSnapshot`]'s buffer and its bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct SnapshotPart {
    pub(crate) kind: PartKind,
    pub(crate) bytes: usize,
}

pub(crate) fn format_label(format: KvFormat) -> String {
    format.canonical_name()
}

pub(crate) fn check_snapshot_plane_format(
    format: KvFormat,
    row_shape: KvRowShape,
) -> Result<(), EngError> {
    if row_shape.heads_kv == 0 || row_shape.head_dim == 0 {
        return Err(EngError::BadRequest(
            "step state snapshot: zero kv heads or head_dim".into(),
        ));
    }
    match format {
        KvFormat::F16 | KvFormat::Bf16 | KvFormat::F32 => Ok(()),
        KvFormat::Int8 {
            group: 32,
            scale_bytes: 2,
        }
        | KvFormat::Int6 {
            group: 32,
            scale_bytes: 2,
        }
        | KvFormat::Int5 {
            group: 32,
            scale_bytes: 2,
        }
        | KvFormat::Int4 {
            group: 32,
            scale_bytes: 2,
        }
        | KvFormat::Int4Asym {
            group: 32,
            param_bytes: 2,
        } => {
            if !row_shape.head_dim.is_multiple_of(32) {
                return Err(EngError::BadRequest(format!(
                    "step state snapshot: g32 head_dim {} must be a multiple of 32",
                    row_shape.head_dim
                )));
            }
            Ok(())
        }
        KvFormat::Int8 {
            group: 64,
            scale_bytes: 2,
        }
        | KvFormat::Int4 {
            group: 64,
            scale_bytes: 2,
        } => {
            if !row_shape.head_dim.is_multiple_of(64) {
                return Err(EngError::BadRequest(format!(
                    "step state snapshot: g64 head_dim {} must be a multiple of 64",
                    row_shape.head_dim
                )));
            }
            Ok(())
        }
        KvFormat::Affine8 { group, param_bytes } => {
            if group == 0 || !row_shape.head_dim.is_multiple_of(u64::from(group)) {
                return Err(EngError::BadRequest(format!(
                    "step state snapshot: affine8 head_dim {} must be a nonzero multiple of group {group}",
                    row_shape.head_dim
                )));
            }
            if param_bytes == 0 {
                return Err(EngError::BadRequest(
                    "step state snapshot: affine8 param_bytes must be positive".into(),
                ));
            }
            Ok(())
        }
        other => Err(EngError::BadRequest(format!(
            "step state snapshot: unsupported KV format {other:?}"
        ))),
    }
}

pub(crate) fn snapshot_plane_bytes(
    rows: usize,
    row_shape: KvRowShape,
    format: KvFormat,
) -> Result<usize, EngError> {
    check_snapshot_plane_format(format, row_shape)?;
    if rows == 0 {
        return Ok(0);
    }
    let overflow = || EngError::MemoryPlan("step state snapshot plane size overflows".into());
    let per_pos =
        usize::try_from(format.plane_position_bytes(row_shape)?).map_err(|_| overflow())?;
    rows.checked_mul(per_pos).ok_or_else(overflow)
}

/// Snapshot byte size of one KV plane including any leading attention-sink sidecar declared by
/// `transform` (`PreserveF16` or `PreserveInt8`, via
/// [`KvSinkSidecarLayout::plane_bytes_for_policy`]). Identical to [`snapshot_plane_bytes`]
/// for `sink_tokens == 0`.
pub(crate) fn snapshot_plane_bytes_with_transform(
    rows: usize,
    row_shape: KvRowShape,
    format: KvFormat,
    transform: KvTransformMeta,
) -> Result<usize, EngError> {
    let base = snapshot_plane_bytes(rows, row_shape, format)?;
    if rows == 0 {
        return Ok(base);
    }
    let sink_bytes = crate::family::kv_format::KvSinkSidecarLayout::plane_bytes_for_policy(
        transform.sink,
        row_shape,
    )?;
    base.checked_add(sink_bytes)
        .ok_or_else(|| EngError::MemoryPlan("step state snapshot sink sidecar overflows".into()))
}

pub(crate) enum StepEncoding {
    #[cfg(any(test, feature = "native-metal"))]
    Metal,
    #[cfg(any(test, feature = "native-cuda"))]
    Cuda { rope_digest: [u8; 32] },
    /// Position encoding already lives inside [`SnapshotShape::describe_canonical`].
    Canonical,
}

impl SnapshotShape {
    /// Derives a canonical [`SnapshotShape`] directly from a validated [`StepStateLayout`].
    pub(crate) fn from_layout(
        layout: &StepStateLayout,
        rollback_slack: usize,
    ) -> Result<Self, EngError> {
        layout.verify_layout()?;
        let rec = layout.recurrent();
        let (recurrent_kind, ring, record) = if rec.slots > 0 {
            (
                Some(rec.kind),
                (rec.rings.bytes > 0).then_some(rec.rings.bytes),
                (rec.records.bytes > 0).then_some(rec.records.bytes),
            )
        } else {
            (None, None, None)
        };
        let extra_bytes = layout
            .extra_fixed()
            .bytes
            .checked_add(layout.qsa_raw_rings_bytes())
            .ok_or_else(|| {
                EngError::MemoryPlan("step state snapshot extra fixed overflows".into())
            })?;
        let extra_fixed = (extra_bytes > 0).then_some(extra_bytes);
        let mut visits = Vec::with_capacity(layout.attention().len());
        for (slot, visit) in layout.attention().iter().enumerate() {
            check_snapshot_plane_format(visit.k_format, visit.row_shape)?;
            if let Some(vf) = visit.v_format {
                check_snapshot_plane_format(vf, visit.row_shape)?;
            }
            if let Some(idx) = visit.indexer {
                idx.validate()?;
            }
            let window = match visit.sliding {
                Some(sw) => {
                    if rollback_slack > sw.slack {
                        return Err(EngError::BadRequest(format!(
                            "step state snapshot: visit {slot} rollback slack {rollback_slack} exceeds ring slack {}",
                            sw.slack
                        )));
                    }
                    Some(WindowSnapshotSpec {
                        window: sw.window,
                        rollback_slack,
                    })
                }
                None => None,
            };
            visits.push(VisitSnapshotShape {
                row_shape: visit.row_shape,
                k_format: visit.k_format,
                v_format: visit.v_format,
                window,
                indexer: visit.indexer,
            });
        }
        let visit_transforms = Self::normalize_visit_transforms(
            layout.attention().iter().map(|visit| visit.transform),
        );
        Ok(Self {
            recurrent_kind,
            ring,
            record,
            extra_fixed,
            visits,
            visit_transforms,
            position_encoding: layout.position_encoding().cloned(),
            recurrence: RecurrenceDescriptor::stock(),
        })
    }

    /// Normalizes per-visit transform metadata: returns an empty vector for all visits using
    /// [`KvTransformMeta::NONE`], preserving bit-equality with legacy unrotated shapes.
    pub(crate) fn normalize_visit_transforms(
        transforms: impl IntoIterator<Item = KvTransformMeta>,
    ) -> Vec<KvTransformMeta> {
        let collected: Vec<KvTransformMeta> = transforms.into_iter().collect();
        if collected.iter().any(|tx| !tx.is_none()) {
            collected
        } else {
            Vec::new()
        }
    }

    /// Returns the effective [`KvTransformMeta`] for attention visit `slot`.
    pub(crate) fn effective_visit_transform(&self, slot: usize) -> KvTransformMeta {
        self.visit_transforms
            .get(slot)
            .copied()
            .unwrap_or(KvTransformMeta::NONE)
    }

    /// True for any attention visit carrying a non-identity transform or carrier representation.
    #[cfg(test)]
    pub(crate) fn has_visit_transforms(&self) -> bool {
        self.visit_transforms.iter().any(|tx| !tx.is_none())
    }

    /// Attaches validated per-visit transforms (or clears them
    /// where all are [`KvTransformMeta::NONE`]).
    #[cfg(any(test, feature = "native-cuda"))]
    pub(crate) fn with_visit_transforms(
        mut self,
        transforms: Vec<KvTransformMeta>,
    ) -> Result<Self, EngError> {
        if !transforms.is_empty() && transforms.len() != self.visits.len() {
            return Err(EngError::BadRequest(format!(
                "step state snapshot: visit_transforms count {} does not match visits {}",
                transforms.len(),
                self.visits.len()
            )));
        }
        for (visit, &tx) in self.visits.iter().zip(&transforms) {
            tx.validate_for_formats(visit.k_format, visit.v_format, visit.row_shape.head_dim)?;
        }
        self.visit_transforms = Self::normalize_visit_transforms(transforms);
        Ok(self)
    }

    /// The same shape realized by `recurrence` (the stock walk for a family that leaves it unset).
    #[cfg_attr(
        not(feature = "native-cuda"),
        allow(dead_code, reason = "set by CUDA families")
    )]
    pub(crate) fn with_recurrence(mut self, recurrence: RecurrenceDescriptor) -> Self {
        self.recurrence = recurrence;
        self
    }

    /// Whether both shapes describe the same buffer: every field including canonical visit
    /// transforms, except the looped-depth walk's descriptor. A device export stamps the stock
    /// descriptor whatever the load, so the walk a snapshot was built under is the family's own,
    /// never the snapshot's.
    pub(crate) fn same_layout(&self, other: &SnapshotShape) -> bool {
        self.recurrent_kind == other.recurrent_kind
            && self.ring == other.ring
            && self.record == other.record
            && self.extra_fixed == other.extra_fixed
            && self.visits == other.visits
            && (self.visit_transforms.is_empty()
                || self.visit_transforms.len() == self.visits.len())
            && (other.visit_transforms.is_empty()
                || other.visit_transforms.len() == other.visits.len())
            && (0..self.visits.len())
                .all(|i| self.effective_visit_transform(i) == other.effective_visit_transform(i))
            && self.position_encoding == other.position_encoding
    }

    /// Uniform-visit constructor for tests of snapshot layout and disk persistence.
    #[cfg(test)]
    pub(crate) fn for_test(
        ring: Option<usize>,
        record: Option<usize>,
        values: Vec<bool>,
        kv_heads: usize,
        head_dim: usize,
        q8_kv: bool,
    ) -> Self {
        let fmt = if q8_kv { KV_INT8_G32 } else { KvFormat::F16 };
        let row_shape = KvRowShape {
            heads_kv: kv_heads as u64,
            head_dim: head_dim as u64,
        };
        Self {
            recurrent_kind: (ring.is_some() || record.is_some()).then_some(RecurrentKind::DeltaNet),
            ring,
            record,
            extra_fixed: None,
            visits: values
                .into_iter()
                .map(|has_v| VisitSnapshotShape {
                    row_shape,
                    k_format: fmt,
                    v_format: has_v.then_some(fmt),
                    window: None,
                    indexer: None,
                })
                .collect(),
            visit_transforms: Vec::new(),
            position_encoding: None,
            recurrence: RecurrenceDescriptor::stock(),
        }
    }

    /// Builds a shape directly from explicit per-visit descriptors.
    #[cfg(test)]
    pub(crate) fn from_visits(
        ring: Option<usize>,
        record: Option<usize>,
        visits: Vec<VisitSnapshotShape>,
    ) -> Self {
        Self {
            recurrent_kind: (ring.is_some() || record.is_some()).then_some(RecurrentKind::DeltaNet),
            ring,
            record,
            extra_fixed: None,
            visits,
            visit_transforms: Vec::new(),
            position_encoding: None,
            recurrence: RecurrenceDescriptor::stock(),
        }
    }

    /// Returns a copy with explicit `kind` for recurrent state.
    #[cfg(test)]
    pub(crate) fn with_recurrent_kind(mut self, kind: RecurrentKind) -> Self {
        self.recurrent_kind = Some(kind);
        self
    }

    /// Returns a copy with explicit `position_encoding`.
    pub(crate) fn with_position_encoding(mut self, encoding: PositionEncoding) -> Self {
        self.position_encoding = Some(encoding);
        self
    }

    /// Appends `tail_bytes` of host-carried fixed state (such as Flash-Next's host PLE history and
    /// ring mirror) onto [`Self::extra_fixed`].
    pub(crate) fn with_extra_fixed_tail(mut self, tail_bytes: usize) -> Result<Self, EngError> {
        if tail_bytes > 0 {
            let next = self
                .extra_fixed
                .unwrap_or(0)
                .checked_add(tail_bytes)
                .ok_or_else(|| {
                    EngError::MemoryPlan("step state snapshot extra fixed tail overflows".into())
                })?;
            self.extra_fixed = Some(next);
        }
        Ok(self)
    }

    /// Whether this shape carries any non-pageable recurrent or auxiliary fixed state.
    pub(crate) fn has_recurrent(&self) -> bool {
        self.ring.is_some() || self.record.is_some() || self.extra_fixed.is_some()
    }

    /// Whether any attention visit uses a sliding window.
    pub(crate) fn has_windowed(&self) -> bool {
        self.visits.iter().any(|visit| visit.window.is_some())
    }

    /// Disk manifest role tag for the convolution ring buffer.
    pub(crate) fn ring_role_kind(&self) -> &'static str {
        self.recurrent_kind
            .unwrap_or(RecurrentKind::DeltaNet)
            .ring_role_kind()
    }

    /// Disk manifest role tag for the recurrent state record buffer.
    pub(crate) fn record_role_kind(&self) -> &'static str {
        self.recurrent_kind
            .unwrap_or(RecurrentKind::DeltaNet)
            .record_role_kind()
    }

    /// Dynamic payload ABI string for the versioned disk contract, derived from the shape's
    /// recurrent and attention visit kinds.
    pub(crate) fn payload_abi(&self) -> &'static str {
        match (
            self.has_recurrent(),
            !self.visits.is_empty(),
            self.has_windowed(),
        ) {
            (true, true, true) => "recurrent.kv-planes-windowed-by-visit.v2",
            (true, true, false) => "recurrent.kv-planes-by-visit.v2",
            (true, false, _) => "recurrent-only.v2",
            (false, true, true) => "kv-planes-windowed-by-visit.v2",
            (false, true, false) => "kv-planes-by-visit.v2",
            (false, false, _) => "empty-step-state.v2",
        }
    }

    /// Expected `first_stored_row` for every visit in a snapshot at `fed`.
    pub(crate) fn expected_first_stored_rows(&self, fed: usize) -> Vec<usize> {
        self.visits
            .iter()
            .map(|visit| visit.stored_range(fed).start)
            .collect()
    }

    /// The parts of a snapshot of `fed` positions, in the order its buffer holds them.
    pub(crate) fn parts(&self, fed: usize) -> Result<Vec<SnapshotPart>, EngError> {
        let mut parts = Vec::with_capacity(3 + 3 * self.visits.len());
        let fixed = [
            (PartKind::Ring, self.ring),
            (PartKind::Record, self.record),
            (PartKind::ExtraFixed, self.extra_fixed),
        ];
        for (kind, bytes) in fixed {
            if let Some(bytes) = bytes {
                parts.push(SnapshotPart { kind, bytes });
            }
        }
        for (slot, visit) in self.visits.iter().enumerate() {
            let stored_rows = visit.stored_range(fed).len();
            let tx = self.effective_visit_transform(slot);
            let (k_kind, v_kind) = if visit.window.is_some() {
                (PartKind::WindowKeys, PartKind::WindowValues)
            } else {
                (PartKind::Keys, PartKind::Values)
            };
            let k_bytes = snapshot_plane_bytes_with_transform(
                stored_rows,
                visit.row_shape,
                visit.k_format,
                tx,
            )?;
            parts.push(SnapshotPart {
                kind: k_kind,
                bytes: k_bytes,
            });
            if let Some(v_format) = visit.v_format {
                let v_bytes = snapshot_plane_bytes_with_transform(
                    stored_rows,
                    visit.row_shape,
                    v_format,
                    tx,
                )?;
                parts.push(SnapshotPart {
                    kind: v_kind,
                    bytes: v_bytes,
                });
            }
            if let Some(indexer) = visit.indexer {
                let idx_bytes = indexer.index_key_bytes(stored_rows)?;
                parts.push(SnapshotPart {
                    kind: PartKind::IndexKeys,
                    bytes: idx_bytes,
                });
            }
        }
        Ok(parts)
    }

    /// The bytes of a snapshot of `fed` positions.
    pub(crate) fn bytes(&self, fed: usize) -> Result<usize, EngError> {
        self.parts(fed)?
            .iter()
            .try_fold(0usize, |total, part| total.checked_add(part.bytes))
            .ok_or_else(|| EngError::MemoryPlan("step state snapshot size overflows".into()))
    }

    /// Identity of a loaded step, independent of whether a disk tier is open.
    /// Metal embeds position encoding in the shape. CUDA's plan carries
    /// RoPE separately. Preserve the existing Metal digest stream.
    pub(crate) fn numerical_terms(
        &self,
        weights: String,
        numeric_path: String,
        encoding: StepEncoding,
        switches: Vec<String>,
    ) -> crate::family::execution_identity::NumericalTerms {
        use crate::family::execution_identity::{NumericalTerms, digest_of};
        let layout = self.describe_canonical();
        let kv = match encoding {
            #[cfg(any(test, feature = "native-cuda"))]
            StepEncoding::Cuda { rope_digest } => digest_of("cuda-kv-v1", &(rope_digest, layout)),
            #[cfg(any(test, feature = "native-metal"))]
            StepEncoding::Metal => digest_of("metal-kv-v1", &layout),
            StepEncoding::Canonical => digest_of("canonical-kv-v1", &layout),
        };
        NumericalTerms {
            weights: Some(weights),
            numeric_path: Some(numeric_path),
            kv: Some(kv),
            recurrence: Some(digest_of("recurrence-v1", &self.recurrence.describe())),
            switches,
            ..Default::default()
        }
    }

    /// Full per-visit canonical description for versioned disk load identities. It records
    /// recurrent mixer kind, fixed buffer sizes, every attention visit's geometry, K/V formats
    /// and sliding window policy, and the position encoding.
    pub(crate) fn describe_canonical(&self) -> String {
        let extra = match self.extra_fixed {
            Some(bytes) => format!("; extra {bytes} B"),
            None => String::new(),
        };
        let rec = match self.recurrent_kind {
            Some(kind) => format!(
                "kind={}; ring {:?} B; record {:?} B{extra}",
                kind.label(),
                self.ring,
                self.record
            ),
            None => format!(
                "kind=none; ring {:?} B; record {:?} B{extra}",
                self.ring, self.record
            ),
        };
        let visits: Vec<String> = self
            .visits
            .iter()
            .enumerate()
            .map(|(idx, v)| {
                let k = format_label(v.k_format);
                let vf = v
                    .v_format
                    .map(format_label)
                    .unwrap_or_else(|| "none".to_owned());
                let sw = match v.window {
                    Some(w) if w.rollback_slack > 0 => {
                        format!("swa(w={},rb={})", w.window, w.rollback_slack)
                    }
                    Some(w) => format!("swa(w={})", w.window),
                    None => "full".to_owned(),
                };
                let qsa = match v.indexer {
                    Some(q) if q.format == QsaIndexFormat::F32 => {
                        format!(",qsa(r={},d={})", q.ratio, q.idx_dim)
                    }
                    Some(q) => format!(
                        ",qsa(r={},d={},fmt={})",
                        q.ratio,
                        q.idx_dim,
                        q.format.label()
                    ),
                    None => String::new(),
                };
                let tx = self
                    .effective_visit_transform(idx)
                    .canonical_tag()
                    .map(|tag| format!(",tx={tag}"))
                    .unwrap_or_default();
                format!(
                    "{idx}:{}x{}(k={k},v={vf},{sw}{qsa}{tx})",
                    v.row_shape.heads_kv, v.row_shape.head_dim
                )
            })
            .collect();
        let pos = match &self.position_encoding {
            Some(enc) => enc.describe(),
            None => "unspecified".to_owned(),
        };
        format!("{rec}; visits [{}]; pos={pos}", visits.join(", "))
    }

    /// Compact shape description preserving legacy uniform-visit text. That legacy text applies
    /// where all visits share one non-sliding F16 or Int8G32 geometry with DeltaNet state and no
    /// explicit position encoding.
    #[cfg(test)]
    pub(crate) fn describe(&self) -> String {
        if self.position_encoding.is_none()
            && self.extra_fixed.is_none()
            && !self.has_visit_transforms()
            && self
                .recurrent_kind
                .is_none_or(|kind| kind == RecurrentKind::DeltaNet)
            && let Some(first) = self.visits.first()
        {
            let uniform_supported = first.window.is_none()
                && first.indexer.is_none()
                && (first.k_format == KvFormat::F16 || first.k_format == KV_INT8_G32)
                && self.visits.iter().all(|v| {
                    v.window.is_none()
                        && v.indexer.is_none()
                        && v.row_shape == first.row_shape
                        && v.k_format == first.k_format
                        && (v.v_format.is_none() || v.v_format == Some(first.k_format))
                });
            if uniform_supported {
                let visits: String = self
                    .visits
                    .iter()
                    .map(|v| if v.v_format.is_some() { 'b' } else { 'k' })
                    .collect();
                let planes = if first.k_format == KV_INT8_G32 {
                    "int8 codes of every head then f16 scales per 32 values"
                } else {
                    "f16 cell-major"
                };
                return format!(
                    "ring {:?} B; record {:?} B; attention visits {visits} (b keys and values, k keys only); {} kv heads of {} values, {planes}",
                    self.ring, self.record, first.row_shape.heads_kv, first.row_shape.head_dim
                );
            }
        }
        let visits: Vec<String> = self
            .visits
            .iter()
            .enumerate()
            .map(|(idx, v)| {
                let k = format_label(v.k_format);
                let vf = v
                    .v_format
                    .map(format_label)
                    .unwrap_or_else(|| "none".to_owned());
                let sw = match v.window {
                    Some(w) if w.rollback_slack > 0 => {
                        format!("swa(w={},rb={})", w.window, w.rollback_slack)
                    }
                    Some(w) => format!("swa(w={})", w.window),
                    None => "full".to_owned(),
                };
                let qsa = match v.indexer {
                    Some(q) if q.format == QsaIndexFormat::F32 => {
                        format!(",qsa(r={},d={})", q.ratio, q.idx_dim)
                    }
                    Some(q) => format!(
                        ",qsa(r={},d={},fmt={})",
                        q.ratio,
                        q.idx_dim,
                        q.format.label()
                    ),
                    None => String::new(),
                };
                format!(
                    "{idx}:{}x{}(k={k},v={vf},{sw}{qsa})",
                    v.row_shape.heads_kv, v.row_shape.head_dim
                )
            })
            .collect();
        let rec_tag = match self.recurrent_kind {
            Some(kind) if kind != RecurrentKind::DeltaNet => format!("kind={}; ", kind.label()),
            _ => String::new(),
        };
        let extra_tag = match self.extra_fixed {
            Some(bytes) => format!("; extra {bytes} B"),
            None => String::new(),
        };
        let pos_tag = match &self.position_encoding {
            Some(enc) => format!("; pos={}", enc.describe()),
            None => String::new(),
        };
        format!(
            "{rec_tag}ring {:?} B; record {:?} B{extra_tag}; visits [{}]{pos_tag}",
            self.ring,
            self.record,
            visits.join(", ")
        )
    }
}

/// Self-contained host snapshot of a step [`State`] at `fed` committed positions. One buffer holds
/// the recurrent buffers and the canonical kept positions of every attention key/value plane back
/// to back, in the order [`SnapshotShape`] names. Positions appear in logical position order
/// starting at `first_stored_rows[visit]`. The buffer has a second owner while the disk tier's
/// writer copies it out. Thus a spill reads it in place and a disk read becomes it whole.
#[derive(Clone)]
pub(crate) struct StateSnapshot {
    pub(crate) fed: usize,
    pub(crate) first_stored_rows: Vec<usize>,
    pub(crate) shape: SnapshotShape,
    pub(crate) data: Rc<Vec<u8>>,
}

impl StateSnapshot {
    /// The snapshot of `fed` positions whose buffer is `data`, laid out as `shape` says. Refuses a
    /// buffer of another length.
    pub(crate) fn from_parts(
        shape: SnapshotShape,
        fed: usize,
        data: Vec<u8>,
    ) -> Result<Self, EngError> {
        let first_stored_rows = shape.expected_first_stored_rows(fed);
        Self::from_parts_with_first_rows(shape, fed, first_stored_rows, data)
    }

    /// Constructs a validated snapshot with explicit per-visit `first_stored_rows` metadata,
    /// refusing any discrepancy with `(shape, fed)` or `data.len()`.
    pub(crate) fn from_parts_with_first_rows(
        shape: SnapshotShape,
        fed: usize,
        first_stored_rows: Vec<usize>,
        data: Vec<u8>,
    ) -> Result<Self, EngError> {
        let expected_first = shape.expected_first_stored_rows(fed);
        if first_stored_rows != expected_first {
            return Err(EngError::BadRequest(format!(
                "step state snapshot: first_stored_rows {first_stored_rows:?} do not match expected {expected_first:?} for fed={fed}"
            )));
        }
        let want = shape.bytes(fed)?;
        if data.len() != want {
            return Err(EngError::BadRequest(format!(
                "step state snapshot: {fed} positions hold {want} B, not {}",
                data.len()
            )));
        }
        Ok(Self {
            fed,
            first_stored_rows,
            shape,
            data: Rc::new(data),
        })
    }

    /// Packs a [`Kept`] snapshot's parts back-to-back into a validated [`StateSnapshot`] matching
    /// `shape` at `kept.rows`.
    pub(crate) fn from_kept(shape: SnapshotShape, kept: &Kept) -> Result<Self, EngError> {
        let want = shape.bytes(kept.rows)?;
        let total = kept.parts.iter().try_fold(0usize, |acc, part| {
            acc.checked_add(part.len())
                .ok_or_else(|| EngError::MemoryPlan("kept snapshot size overflows".into()))
        })?;
        if total != want {
            return Err(EngError::Checkpoint(format!(
                "step state snapshot: kept payload holds {total} B, expected {want} B for {} rows",
                kept.rows
            )));
        }
        let mut data = Vec::new();
        data.try_reserve_exact(total).map_err(|_| {
            EngError::MemoryPlan(format!(
                "the host cannot allocate {total} bytes for a prefix state snapshot"
            ))
        })?;
        for part in &kept.parts {
            data.extend_from_slice(part);
        }
        Self::from_parts(shape, kept.rows, data)
    }

    /// Splits this snapshot's buffer into a [`Kept`] according to `part_lengths` (or, for an empty
    /// slice, the non-empty part sizes of `self.shape.parts(self.fed)`).
    pub(crate) fn into_kept_with_lengths(self, part_lengths: &[usize]) -> Result<Kept, EngError> {
        let lengths: Vec<usize> = if part_lengths.is_empty() {
            self.shape
                .parts(self.fed)?
                .into_iter()
                .filter(|p| p.bytes > 0)
                .map(|p| p.bytes)
                .collect()
        } else {
            part_lengths.to_vec()
        };
        let expected = lengths.iter().try_fold(0usize, |acc, &len| {
            acc.checked_add(len)
                .ok_or_else(|| EngError::MemoryPlan("kept part lengths overflow".into()))
        })?;
        if expected != self.data.len() {
            return Err(EngError::Checkpoint(format!(
                "step state snapshot: kept part lengths sum to {expected} B, buffer holds {} B",
                self.data.len()
            )));
        }
        let mut parts = Vec::with_capacity(lengths.len());
        let mut cursor = 0usize;
        for len in lengths {
            let end = cursor + len;
            parts.push(self.data[cursor..end].to_vec());
            cursor = end;
        }
        Ok(Kept {
            rows: self.fed,
            parts,
        })
    }

    /// Extracts the `[ring, record, extra_fixed]` running-state [`Kept`] prefix from this
    /// snapshot's buffer (empty `parts` for pure-attention shapes), matching [`super::keep::keep`].
    pub(crate) fn recurrent_kept(&self) -> Kept {
        let mut parts = Vec::with_capacity(3);
        let mut cursor = 0usize;
        for bytes in [self.shape.ring, self.shape.record, self.shape.extra_fixed]
            .into_iter()
            .flatten()
        {
            if bytes > 0 {
                parts.push(self.data[cursor..cursor + bytes].to_vec());
                cursor += bytes;
            }
        }
        Kept {
            rows: self.fed,
            parts,
        }
    }

    /// Converts this snapshot's full buffer into a single-part [`Kept`]. It copies nothing under
    /// unique ownership.
    pub(crate) fn into_single_kept(self) -> Kept {
        let data = Rc::try_unwrap(self.data).unwrap_or_else(|rc| (*rc).clone());
        Kept {
            rows: self.fed,
            parts: vec![data],
        }
    }

    /// Committed sequence positions stored in this snapshot.
    pub(crate) fn fed(&self) -> usize {
        self.fed
    }

    /// Absolute position of the first stored row for each attention visit.
    pub(crate) fn first_stored_rows(&self) -> &[usize] {
        &self.first_stored_rows
    }

    /// Absolute position of the first stored row for attention visit `slot`.
    #[cfg_attr(
        not(any(
            all(test, feature = "native-cuda"),
            all(feature = "native-mlx", target_os = "macos", target_arch = "aarch64")
        )),
        expect(dead_code, reason = "window metadata accessor for restore and tests")
    )]
    pub(crate) fn first_stored_row(&self, slot: usize) -> Option<usize> {
        self.first_stored_rows.get(slot).copied()
    }

    /// Verifies that this snapshot's canonical [`SnapshotShape`] matches `expected`, failing
    /// closed on any format, geometry, sliding-window, indexer, or position-encoding mismatch.
    #[cfg_attr(
        not(any(
            test,
            all(feature = "native-mlx", target_os = "macos", target_arch = "aarch64")
        )),
        expect(
            dead_code,
            reason = "canonical shape guard for MLX/device restore and tests"
        )
    )]
    pub(crate) fn check_shape(&self, expected: &SnapshotShape) -> Result<(), EngError> {
        if !self.shape.same_layout(expected) {
            return Err(EngError::BadRequest(format!(
                "step state snapshot: shape mismatch (snapshot='{}', expected='{}')",
                self.shape.describe_canonical(),
                expected.describe_canonical()
            )));
        }
        Ok(())
    }

    /// How the buffer is laid out.
    pub(crate) fn shape(&self) -> &SnapshotShape {
        &self.shape
    }

    /// Total host payload bytes owned by this snapshot.
    pub(crate) fn payload_bytes(&self) -> u64 {
        self.data.len() as u64
    }

    /// A second owner of the buffer, for a writer that copies it out after the store lets go.
    pub(crate) fn hold(&self) -> Rc<Vec<u8>> {
        Rc::clone(&self.data)
    }

    /// The packed canonical payload buffer.
    pub(crate) fn buffer(&self) -> &[u8] {
        &self.data
    }
}

/// Inserts `tail` at the end of `extra_fixed` (`ring + record + extra_fixed`) and returns a
/// validated [`StateSnapshot`] with `extra_fixed` grown by `tail.len()`.
#[cfg_attr(
    not(any(
        test,
        feature = "native-cuda",
        all(feature = "native-metal", target_os = "macos", target_arch = "aarch64")
    )),
    allow(
        dead_code,
        reason = "shared snapshot trailer splicing helper for CUDA and Metal n-gram PLE state"
    )
)]
pub(crate) fn splice_extra_fixed_tail(
    snap: StateSnapshot,
    tail: &[u8],
) -> Result<StateSnapshot, EngError> {
    if tail.is_empty() {
        return Ok(snap);
    }
    let overflow =
        || EngError::MemoryPlan("step state snapshot extra_fixed splice overflows".into());
    let offset = snap
        .shape
        .ring
        .unwrap_or(0)
        .checked_add(snap.shape.record.unwrap_or(0))
        .and_then(|n| n.checked_add(snap.shape.extra_fixed.unwrap_or(0)))
        .ok_or_else(overflow)?;
    let (prefix, suffix) = snap.data.split_at_checked(offset).ok_or_else(|| {
        EngError::BadRequest(format!(
            "step state snapshot splice offset {offset} exceeds buffer len {}",
            snap.data.len()
        ))
    })?;
    let total = snap
        .data
        .len()
        .checked_add(tail.len())
        .ok_or_else(overflow)?;
    let mut data = Vec::new();
    data.try_reserve_exact(total).map_err(|_| {
        EngError::MemoryPlan(format!(
            "the host cannot allocate {total} bytes for a spliced snapshot"
        ))
    })?;
    data.extend_from_slice(prefix);
    data.extend_from_slice(tail);
    data.extend_from_slice(suffix);
    let shape = snap.shape.with_extra_fixed_tail(tail.len())?;
    StateSnapshot::from_parts_with_first_rows(shape, snap.fed, snap.first_stored_rows, data)
}

/// Removes the final `tail_len` bytes of `extra_fixed` from `snap`, returning a validated base
/// [`StateSnapshot`] and the borrowed trailer slice.
#[cfg_attr(
    not(any(
        test,
        feature = "native-cuda",
        all(feature = "native-metal", target_os = "macos", target_arch = "aarch64")
    )),
    allow(
        dead_code,
        reason = "shared snapshot trailer splitting helper for CUDA and Metal n-gram PLE state"
    )
)]
pub(crate) fn split_extra_fixed_tail(
    snap: &StateSnapshot,
    tail_len: usize,
) -> Result<(StateSnapshot, &[u8]), EngError> {
    if tail_len == 0 {
        return Ok((snap.clone(), &[]));
    }
    let extra = snap.shape.extra_fixed.ok_or_else(|| {
        EngError::BadRequest(format!(
            "step state restore: snapshot lacks extra_fixed trailer ({tail_len} B required)"
        ))
    })?;
    let base_extra = extra.checked_sub(tail_len).ok_or_else(|| {
        EngError::BadRequest(format!(
            "step state restore: extra_fixed holds {extra} B, fewer than required {tail_len} B trailer"
        ))
    })?;
    let overflow =
        || EngError::MemoryPlan("step state snapshot extra_fixed split overflows".into());
    let tail_start = snap
        .shape
        .ring
        .unwrap_or(0)
        .checked_add(snap.shape.record.unwrap_or(0))
        .and_then(|n| n.checked_add(base_extra))
        .ok_or_else(overflow)?;
    let tail_end = tail_start.checked_add(tail_len).ok_or_else(overflow)?;
    let tail = snap.data.get(tail_start..tail_end).ok_or_else(|| {
        EngError::BadRequest(format!(
            "step state restore: extra_fixed trailer [{tail_start}..{tail_end}) exceeds {} B",
            snap.data.len()
        ))
    })?;
    let mut base_shape = snap.shape.clone();
    base_shape.extra_fixed = (base_extra > 0).then_some(base_extra);
    let base_len = snap.data.len().checked_sub(tail_len).ok_or_else(overflow)?;
    let mut base_data = Vec::new();
    base_data.try_reserve_exact(base_len).map_err(|_| {
        EngError::MemoryPlan(format!(
            "the host cannot allocate {base_len} bytes for a base snapshot"
        ))
    })?;
    base_data.extend_from_slice(&snap.data[..tail_start]);
    base_data.extend_from_slice(&snap.data[tail_end..]);
    let base = StateSnapshot::from_parts_with_first_rows(
        base_shape,
        snap.fed,
        snap.first_stored_rows.clone(),
        base_data,
    )?;
    Ok((base, tail))
}

/// Maximum token history length carried by a 3-gram host PLE state (`ngram - 1`).
pub(crate) const HOST_PLE_MAX_HISTORY: usize = 2;

/// Fixed 12-byte header (`[len_u32_le, tok0_u32_le, tok1_u32_le]`) prepended before the host PLE
/// `f32` ring mirror inside [`SnapshotShape::extra_fixed`].
pub(crate) const HOST_PLE_HEADER_BYTES: usize = (1 + HOST_PLE_MAX_HISTORY) * 4;

/// Fixed byte length of a serialized host PLE `(history, ring)` trailer for `ring_len` `f32`s.
pub(crate) fn host_ple_tail_bytes(ring_len: usize) -> Result<usize, EngError> {
    ring_len
        .checked_mul(4)
        .and_then(|b| b.checked_add(HOST_PLE_HEADER_BYTES))
        .ok_or_else(|| EngError::MemoryPlan("host PLE snapshot trailer overflows".to_owned()))
}

/// Packs a host PLE `(history, ring)` pair into a fixed-length little-endian trailer.
pub(crate) fn pack_host_ple_tail(history: &[u32], ring: &[f32]) -> Result<Vec<u8>, EngError> {
    if history.len() > HOST_PLE_MAX_HISTORY {
        return Err(EngError::Checkpoint(format!(
            "host PLE history length {} exceeds maximum {}",
            history.len(),
            HOST_PLE_MAX_HISTORY
        )));
    }
    let total = host_ple_tail_bytes(ring.len())?;
    let mut out = Vec::with_capacity(total);
    out.extend_from_slice(&(history.len() as u32).to_le_bytes());
    for idx in 0..HOST_PLE_MAX_HISTORY {
        let tok = history.get(idx).copied().unwrap_or(0);
        out.extend_from_slice(&tok.to_le_bytes());
    }
    for &val in ring {
        out.extend_from_slice(&val.to_le_bytes());
    }
    debug_assert_eq!(out.len(), total);
    Ok(out)
}

/// Unpacks a host PLE `(history, ring)` trailer produced by [`pack_host_ple_tail`], rejecting
/// malformed lengths, out-of-range history counts, or non-finite ring values fail-closed.
pub(crate) fn unpack_host_ple_tail(
    bytes: &[u8],
    expected_ring_len: usize,
) -> Result<(Vec<u32>, Vec<f32>), EngError> {
    let want = host_ple_tail_bytes(expected_ring_len)?;
    if bytes.len() != want {
        return Err(EngError::Checkpoint(format!(
            "host PLE snapshot trailer holds {} B, expected {want} B",
            bytes.len()
        )));
    }
    let words = bytes.as_chunks::<4>().0;
    let hist_len = u32::from_le_bytes(words[0]) as usize;
    if hist_len > HOST_PLE_MAX_HISTORY {
        return Err(EngError::Checkpoint(format!(
            "host PLE snapshot history length {hist_len} exceeds {HOST_PLE_MAX_HISTORY}"
        )));
    }
    let history: Vec<u32> = words[1..1 + hist_len]
        .iter()
        .copied()
        .map(u32::from_le_bytes)
        .collect();
    let mut ring = Vec::with_capacity(expected_ring_len);
    for raw in &words[1 + HOST_PLE_MAX_HISTORY..] {
        let val = f32::from_le_bytes(*raw);
        if !val.is_finite() {
            return Err(EngError::Checkpoint(
                "host PLE snapshot ring contains non-finite f32".to_owned(),
            ));
        }
        ring.push(val);
    }
    Ok((history, ring))
}

/// Encodes in-memory `(history, ring)` PLE slices into raw little-endian `(Vec<u8>, Vec<u8>)`
/// parts with zero header overhead (`Kept::bytes() == ResumeSnapshot::host_bytes()`).
pub(crate) fn pack_resume_ple_parts(history: &[u32], ring: &[f32]) -> (Vec<u8>, Vec<u8>) {
    let mut hist_bytes = Vec::with_capacity(history.len() * 4);
    for &tok in history {
        hist_bytes.extend_from_slice(&tok.to_le_bytes());
    }
    let mut ring_bytes = Vec::with_capacity(ring.len() * 4);
    for &val in ring {
        ring_bytes.extend_from_slice(&val.to_le_bytes());
    }
    (hist_bytes, ring_bytes)
}

/// Decodes in-memory `(history, ring)` PLE parts encoded by [`pack_resume_ple_parts`].
pub(crate) fn unpack_resume_ple_parts(
    hist_raw: &[u8],
    ring_raw: &[u8],
) -> Result<(Vec<u32>, Vec<f32>), EngError> {
    if !hist_raw.len().is_multiple_of(4) || !ring_raw.len().is_multiple_of(4) {
        return Err(EngError::Checkpoint(
            "Flash-Next resume PLE buffers are not 4-byte aligned".to_string(),
        ));
    }
    let history = hist_raw
        .as_chunks::<4>()
        .0
        .iter()
        .copied()
        .map(u32::from_le_bytes)
        .collect();
    let ring = ring_raw
        .as_chunks::<4>()
        .0
        .iter()
        .copied()
        .map(f32::from_le_bytes)
        .collect();
    Ok((history, ring))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::family::step::layout::{AttentionSpec, KV_INT8_G32, SlidingWindow};

    #[test]
    fn cuda_load_terms_bind_rope_and_the_actual_visit_format() {
        let terms = |rope, q8| {
            SnapshotShape::for_test(None, None, vec![true], 4, 128, q8).numerical_terms(
                "weights".into(),
                "path".into(),
                StepEncoding::Cuda {
                    rope_digest: [rope; 32],
                },
                Vec::new(),
            )
        };
        let base = terms(1, false);
        assert_eq!(base, terms(1, false));
        assert_ne!(base.kv, terms(2, false).kv);
        assert_ne!(base.kv, terms(1, true).kv);
        assert_eq!(base.recurrence, terms(2, true).recurrence);
    }

    #[test]
    fn snapshot_formats_accept_bf16_and_affine8_and_refuse_invalid_affine8() {
        let row_shape = KvRowShape {
            heads_kv: 2,
            head_dim: 256,
        };
        assert!(check_snapshot_plane_format(KvFormat::Bf16, row_shape).is_ok());
        assert!(
            check_snapshot_plane_format(
                KvFormat::Affine8 {
                    group: 64,
                    param_bytes: 2,
                },
                row_shape,
            )
            .is_ok()
        );
        assert!(
            check_snapshot_plane_format(
                KvFormat::Affine8 {
                    group: 64,
                    param_bytes: 4,
                },
                row_shape,
            )
            .is_ok()
        );
        assert_eq!(
            snapshot_plane_bytes(4, row_shape, KvFormat::Bf16).unwrap(),
            4 * 2 * 256 * 2
        );
        // Affine8 (group=64, param_bytes=2): 1 byte/code + 2*2=4 param bytes per 64 values (scale+bias).
        // Per head per row: 256 + (256/64)*4 = 272 B; 2 heads * 4 rows = 2,176 B.
        assert_eq!(
            snapshot_plane_bytes(
                4,
                row_shape,
                KvFormat::Affine8 {
                    group: 64,
                    param_bytes: 2,
                },
            )
            .unwrap(),
            4 * 2 * (256 + 4 * 4)
        );
        assert!(matches!(
            check_snapshot_plane_format(
                KvFormat::Affine8 {
                    group: 0,
                    param_bytes: 2,
                },
                row_shape,
            ),
            Err(EngError::BadRequest(_))
        ));
        assert!(matches!(
            check_snapshot_plane_format(
                KvFormat::Affine8 {
                    group: 64,
                    param_bytes: 0,
                },
                row_shape,
            ),
            Err(EngError::BadRequest(_))
        ));
        assert!(matches!(
            check_snapshot_plane_format(
                KvFormat::Affine8 {
                    group: 96,
                    param_bytes: 2,
                },
                row_shape,
            ),
            Err(EngError::BadRequest(_))
        ));
    }

    #[test]
    fn check_shape_refuses_cross_backend_formats_indexers_and_position_encodings() {
        let row_shape = KvRowShape {
            heads_kv: 2,
            head_dim: 256,
        };
        let rope = PositionEncoding::rotary(64, 10_000_000.0, 1.0, 0, [0, 0, 0], None);

        // 1. CUDA Int8G32 vs MLX Affine8 (group=64, bf16 params).
        let cuda_q8_layout = StepStateLayout::builder(8)
            .position_encoding(rope.clone())
            .attention_uniform(1, KV_INT8_G32, row_shape, None)
            .finalize()
            .unwrap();
        let mlx_q8_layout = StepStateLayout::builder(8)
            .position_encoding(rope.clone())
            .attention_uniform(
                1,
                KvFormat::Affine8 {
                    group: 64,
                    param_bytes: 2,
                },
                row_shape,
                None,
            )
            .finalize()
            .unwrap();
        let cuda_q8_shape = SnapshotShape::from_layout(&cuda_q8_layout, 0).unwrap();
        let mlx_q8_shape = SnapshotShape::from_layout(&mlx_q8_layout, 0).unwrap();
        let cuda_q8_snap = StateSnapshot::from_parts(
            cuda_q8_shape.clone(),
            4,
            vec![0u8; cuda_q8_shape.bytes(4).unwrap()],
        )
        .unwrap();
        assert!(cuda_q8_snap.check_shape(&cuda_q8_shape).is_ok());
        assert!(matches!(
            cuda_q8_snap.check_shape(&mlx_q8_shape),
            Err(EngError::BadRequest(_))
        ));

        // 2. CUDA F16 vs MLX Bf16 sliding window.
        let swa = SlidingWindow::new(513, 0, 513).unwrap();
        let f16_layout = StepStateLayout::builder(513)
            .position_encoding(rope.clone())
            .attention_uniform(1, KvFormat::F16, row_shape, Some(swa))
            .finalize()
            .unwrap();
        let bf16_layout = StepStateLayout::builder(513)
            .position_encoding(rope.clone())
            .attention_uniform(1, KvFormat::Bf16, row_shape, Some(swa))
            .finalize()
            .unwrap();
        let f16_shape = SnapshotShape::from_layout(&f16_layout, 0).unwrap();
        let bf16_shape = SnapshotShape::from_layout(&bf16_layout, 0).unwrap();
        let f16_snap =
            StateSnapshot::from_parts(f16_shape, 4, vec![0u8; bf16_shape.bytes(4).unwrap()])
                .unwrap();
        assert!(matches!(
            f16_snap.check_shape(&bf16_shape),
            Err(EngError::BadRequest(_))
        ));

        // 3. CUDA QSA ratio=4 vs MLX QSA ratio=1.
        let cuda_qsa = StepStateLayout::builder(8)
            .position_encoding(rope.clone())
            .push_attention(
                AttentionSpec::uniform(KvFormat::F32, row_shape, None)
                    .with_indexer(QsaIndexerSpec::new(4, 128).unwrap()),
            )
            .finalize()
            .unwrap();
        let mlx_qsa = StepStateLayout::builder(8)
            .position_encoding(rope.clone())
            .push_attention(
                AttentionSpec::uniform(KvFormat::F32, row_shape, None)
                    .with_indexer(QsaIndexerSpec::new(1, 128).unwrap()),
            )
            .finalize()
            .unwrap();
        let cuda_qsa_shape = SnapshotShape::from_layout(&cuda_qsa, 0).unwrap();
        let mlx_qsa_shape = SnapshotShape::from_layout(&mlx_qsa, 0).unwrap();
        let cuda_qsa_snap = StateSnapshot::from_parts(
            cuda_qsa_shape.clone(),
            4,
            vec![0u8; cuda_qsa_shape.bytes(4).unwrap()],
        )
        .unwrap();
        assert!(matches!(
            cuda_qsa_snap.check_shape(&mlx_qsa_shape),
            Err(EngError::BadRequest(_))
        ));

        // 4. Mismatched PositionEncoding.
        let other_rope = PositionEncoding::rotary(64, 10_000.0, 1.0, 0, [0, 0, 0], None);
        let mut bad_pos = mlx_qsa_shape.clone();
        bad_pos.position_encoding = Some(other_rope);
        let mlx_qsa_snap =
            StateSnapshot::from_parts(mlx_qsa_shape, 4, vec![0u8; bad_pos.bytes(4).unwrap()])
                .unwrap();
        assert!(matches!(
            mlx_qsa_snap.check_shape(&bad_pos),
            Err(EngError::BadRequest(_))
        ));
    }

    #[test]
    fn honeycomb_snapshot_and_chunk_identity_fail_closed_across_kv_transforms() {
        use crate::family::kv_format::{KvBasis, KvSignPolicy, KvSinkPolicy, KvStoredRepr};
        use crate::family::step::chunk_identity::RopeAndLayoutSpec;

        let ink_row = KvRowShape {
            heads_kv: 8,
            head_dim: 128,
        };
        let int4_sym = KvFormat::Int4 {
            group: 32,
            scale_bytes: 2,
        };
        let int4_asym = KvFormat::Int4Asym {
            group: 32,
            param_bytes: 2,
        };

        let build = |fmt: KvFormat, row_shape: KvRowShape, tx: KvTransformMeta| {
            let layout = StepStateLayout::builder(64)
                .position_encoding(PositionEncoding::Relative)
                .push_attention(AttentionSpec::uniform(fmt, row_shape, None).with_transform(tx))
                .finalize()
                .unwrap();
            SnapshotShape::from_layout(&layout, 0).unwrap()
        };

        let s_plain_q8 = build(KV_INT8_G32, ink_row, KvTransformMeta::NONE);
        let s_dh128_q8 = s_plain_q8
            .clone()
            .with_visit_transforms(vec![KvTransformMeta::FWHT_Q8_D128])
            .expect("attach dh128 to plain q8 snapshot");
        assert!(
            s_plain_q8
                .clone()
                .with_visit_transforms(vec![
                    KvTransformMeta::FWHT_Q8_D128,
                    KvTransformMeta::FWHT_Q8_D128,
                ])
                .is_err(),
            "mismatched visit_transforms count must fail closed"
        );
        assert!(
            s_plain_q8
                .clone()
                .with_visit_transforms(vec![KvTransformMeta::FWHT_Q8_D256])
                .is_err(),
            "head_dim=128 snapshot must reject d=256 transform"
        );
        let s_plain_q4 = build(int4_sym, ink_row, KvTransformMeta::NONE);
        let s_h128_q4 = build(
            int4_sym,
            ink_row,
            KvTransformMeta {
                basis: KvBasis::SylvesterFwht128,
                sign: KvSignPolicy::None,
                sink: KvSinkPolicy::None,
                repr: KvStoredRepr::Native,
            },
        );
        let s_dh128_q4 = build(int4_sym, ink_row, KvTransformMeta::FWHT_Q8_D128);
        let s_dh128_alt_salt = build(
            int4_sym,
            ink_row,
            KvTransformMeta {
                basis: KvBasis::SylvesterFwht128,
                sign: KvSignPolicy::SplitMix64LayerV1 { salt: 0xdead_beef },
                sink: KvSinkPolicy::None,
                repr: KvStoredRepr::Native,
            },
        );
        let s_dh128_sink4_f16 = build(int4_sym, ink_row, KvTransformMeta::FWHT_Q8_D128_SINK4_F16);
        let s_dh128_sink4_q8 = build(
            int4_sym,
            ink_row,
            KvTransformMeta {
                basis: KvBasis::SylvesterFwht128,
                sign: KvSignPolicy::SplitMix64LayerV1 {
                    salt: KvSignPolicy::DEFAULT_SALT,
                },
                sink: KvSinkPolicy::PreserveInt8 { tokens: 4 },
                repr: KvStoredRepr::Native,
            },
        );
        let s_asym_h128_q4 = build(
            int4_asym,
            ink_row,
            KvTransformMeta {
                basis: KvBasis::SylvesterFwht128,
                sign: KvSignPolicy::None,
                sink: KvSinkPolicy::None,
                repr: KvStoredRepr::Native,
            },
        );
        let s_q4sym_carrier = build(
            KV_INT8_G32,
            KvRowShape {
                heads_kv: 2,
                head_dim: 256,
            },
            KvTransformMeta::RESEARCH_Q4_SYM_PLAIN,
        );
        let s_q8_256_plain = build(
            KV_INT8_G32,
            KvRowShape {
                heads_kv: 2,
                head_dim: 256,
            },
            KvTransformMeta::NONE,
        );

        // Legacy NONE description carries no `,tx=` suffix.
        assert!(!s_plain_q8.describe_canonical().contains(",tx="));
        assert!(s_dh128_q4.describe_canonical().contains(",tx=fwht128/"));
        assert!(
            s_q4sym_carrier
                .describe_canonical()
                .contains("q4sym-carrier")
        );

        let all = [
            &s_plain_q8,
            &s_dh128_q8,
            &s_plain_q4,
            &s_h128_q4,
            &s_dh128_q4,
            &s_dh128_alt_salt,
            &s_dh128_sink4_f16,
            &s_dh128_sink4_q8,
            &s_asym_h128_q4,
        ];
        for (i, a) in all.iter().enumerate() {
            let snap =
                StateSnapshot::from_parts((*a).clone(), 8, vec![0u8; a.bytes(8).unwrap()]).unwrap();
            assert!(snap.check_shape(a).is_ok());
            for (j, b) in all.iter().enumerate() {
                if i != j {
                    assert_ne!(
                        a.describe_canonical(),
                        b.describe_canonical(),
                        "canonical description collision between {i} and {j}"
                    );
                    assert!(
                        snap.check_shape(b).is_err(),
                        "snapshot {i} unexpectedly accepted incompatible shape {j}"
                    );
                }
            }
        }
        // Carrier encoding vs native plain Int8-G32 must never share even when basis=None.
        let carrier_snap = StateSnapshot::from_parts(
            s_q4sym_carrier.clone(),
            8,
            vec![0u8; s_q4sym_carrier.bytes(8).unwrap()],
        )
        .unwrap();
        assert!(carrier_snap.check_shape(&s_q8_256_plain).is_err());

        // Honeycomb CausalChunkNamespace digest preserves NONE byte-for-byte and separates every field.
        let spec_q4 = RopeAndLayoutSpec {
            k_format: int4_sym,
            v_format: int4_sym,
            heads_kv: 8,
            head_dim: 128,
            block_tokens: 64,
            attend_slots: 8,
            delta_slots: 0,
            rot_dims: 0,
            rope_sections: [0; 4],
            freq_base: 0.0,
            rope_factor: 1.0,
            original_context: 1_048_576,
        };
        assert_eq!(
            spec_q4.digest(),
            spec_q4.digest_with_transform(true, KvTransformMeta::NONE)
        );
        let d_none = spec_q4.digest_with_transform(true, KvTransformMeta::NONE);
        let d_dh = spec_q4.digest_with_transform(true, KvTransformMeta::FWHT_Q8_D128);
        let d_sink = spec_q4.digest_with_transform(true, KvTransformMeta::FWHT_Q8_D128_SINK4_F16);
        let d_carrier = spec_q4.digest_with_transform(true, KvTransformMeta::RESEARCH_Q4_SYM_PLAIN);
        let mut spec_asym = spec_q4;
        spec_asym.k_format = int4_asym;
        spec_asym.v_format = int4_asym;
        let d_asym = spec_asym.digest_with_transform(true, KvTransformMeta::FWHT_Q8_D128);
        assert_ne!(d_none, d_dh);
        assert_ne!(d_dh, d_sink);
        assert_ne!(d_dh, d_asym);
        assert_ne!(d_none, d_carrier);
    }

    #[test]
    fn splice_extra_fixed_tail_and_split_roundtrip_and_fail_closed() {
        let row_shape = KvRowShape {
            heads_kv: 2,
            head_dim: 4,
        };
        let visit = VisitSnapshotShape {
            row_shape,
            k_format: KvFormat::F16,
            v_format: Some(KvFormat::F16),
            window: Some(WindowSnapshotSpec {
                window: 4,
                rollback_slack: 0,
            }),
            indexer: None,
        };
        for base_extra in [None, Some(16usize)] {
            let base_shape = SnapshotShape {
                recurrent_kind: Some(RecurrentKind::DeltaNet),
                ring: Some(8),
                record: Some(12),
                extra_fixed: base_extra,
                visits: vec![visit],
                visit_transforms: Vec::new(),
                position_encoding: None,
                recurrence: crate::family::kv_disk::RecurrenceDescriptor::stock(),
            };
            let fed = 6;
            let base_len = base_shape.bytes(fed).expect("base len");
            let base_data: Vec<u8> = (0..base_len).map(|i| (i as u8).wrapping_mul(3)).collect();
            let base = StateSnapshot::from_parts(base_shape.clone(), fed, base_data.clone())
                .expect("base snap");
            let tail = pack_host_ple_tail(&[7, 42], &[1.0, -2.5]).expect("tail");
            let spliced = splice_extra_fixed_tail(base.clone(), &tail).expect("splice");
            assert_eq!(
                spliced.shape.extra_fixed,
                Some(base_extra.unwrap_or(0) + tail.len())
            );
            assert_eq!(spliced.first_stored_rows, vec![2]);
            let (got_base, got_tail) = split_extra_fixed_tail(&spliced, tail.len()).expect("split");
            assert_eq!(got_base.shape, base_shape);
            assert_eq!(got_base.first_stored_rows, vec![2]);
            assert_eq!(got_base.buffer(), base_data.as_slice());
            assert_eq!(got_tail, tail.as_slice());

            // tail_len == 0 is a no-op identity.
            let same = splice_extra_fixed_tail(base.clone(), &[]).expect("empty splice");
            assert_eq!(same.buffer(), base_data.as_slice());
            let (same_base, same_tail) = split_extra_fixed_tail(&base, 0).expect("empty split");
            assert_eq!(same_base.buffer(), base_data.as_slice());
            assert!(same_tail.is_empty());

            // Short or missing extra_fixed fails closed.
            let too_big = base_extra.unwrap_or(0) + tail.len() + 1;
            assert!(split_extra_fixed_tail(&spliced, too_big).is_err());
            if base_extra.is_none() {
                assert!(split_extra_fixed_tail(&base, tail.len()).is_err());
            }
        }
        // Truncated payload buffer fails closed.
        let bad_shape = SnapshotShape {
            recurrent_kind: None,
            ring: None,
            record: None,
            extra_fixed: Some(12),
            visits: Vec::new(),
            visit_transforms: Vec::new(),
            position_encoding: None,
            recurrence: crate::family::kv_disk::RecurrenceDescriptor::stock(),
        };
        let truncated = StateSnapshot {
            fed: 0,
            first_stored_rows: Vec::new(),
            shape: bad_shape,
            data: Rc::new(vec![0u8; 4]),
        };
        assert!(split_extra_fixed_tail(&truncated, 12).is_err());
    }
}
