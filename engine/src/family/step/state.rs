//! What a step carries from one token to the next.
//!
//! A delta-rule visit keeps a convolution ring and a record, an attention visit a plane of keys
//! and one of values. Each visit of a kind owns a slot. A new sequence starts from zeros.

use super::attend::Cache;
use super::delta::{Delta, DeltaState};
use super::layout::{KV_INT8_G32, SlidingWindow, StepStateLayout, standalone_plane_layout};
use super::rows::{DefaultBuffer, DefaultDevice, Device};
use super::scratch::Alloc;
use crate::EngError;
use crate::family::kv_format::{KvFormat, KvRowShape};

/// Per-visit KV geometry and scale offsets carried by [`State`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct VisitStateSpec {
    pub(crate) row_shape: KvRowShape,
    pub(crate) physical_rows: usize,
    pub(crate) k_format: KvFormat,
    pub(crate) v_format: Option<KvFormat>,
    pub(crate) k_scales_offset: usize,
    pub(crate) v_scales_offset: usize,
    pub(crate) sliding: Option<SlidingWindow>,
}

pub(crate) struct State<B = DefaultBuffer> {
    rows: usize,
    visit_meta: Vec<VisitStateSpec>,
    ring: Option<B>,
    record: Option<B>,
    keys: Vec<B>,
    values: Vec<Option<B>>,
}

impl<B> State<B> {
    fn missing(what: &str) -> EngError {
        EngError::BadRequest(format!("the step carries no {what} for this visit"))
    }

    /// Allocates the zeroed per-visit state described by a validated [`StepStateLayout`].
    /// Verifies layout invariants before allocating so planners and state buffers cannot drift.
    pub(crate) fn from_layout<A: Alloc<Buf = B>>(
        a: &A,
        layout: &StepStateLayout,
    ) -> Result<Self, EngError> {
        layout.verify_layout()?;
        let rec = layout.recurrent();
        let ring = if rec.slots == 0 {
            None
        } else {
            Some(a.zeroed(rec.rings.bytes)?)
        };
        let record = if rec.slots == 0 {
            None
        } else {
            Some(a.zeroed(rec.records.bytes)?)
        };

        let attention = layout.attention();
        let mut visit_meta = Vec::with_capacity(attention.len());
        let mut keys = Vec::with_capacity(attention.len());
        let mut values = Vec::with_capacity(attention.len());
        for visit in attention {
            visit_meta.push(VisitStateSpec {
                row_shape: visit.row_shape,
                physical_rows: visit.physical_rows,
                k_format: visit.k_format,
                v_format: visit.v_format,
                k_scales_offset: visit.k_plane_scales_offset,
                v_scales_offset: visit.v_plane_scales_offset,
                sliding: visit.sliding,
            });
            keys.push(a.zeroed(visit.k_plane_bytes)?);
            let value = if visit.v_format.is_some() {
                Some(a.zeroed(visit.v_plane_bytes)?)
            } else {
                None
            };
            values.push(value);
        }

        Ok(Self {
            rows: layout.rows(),
            visit_meta,
            ring,
            record,
            keys,
            values,
        })
    }

    /// The number of sequence positions the carried state supports.
    pub(crate) fn rows(&self) -> usize {
        self.rows
    }

    /// Per-visit metadata for attention slot `slot`.
    #[cfg_attr(
        not(any(test, feature = "native-cuda")),
        expect(
            dead_code,
            reason = "per-visit metadata accessor used on CUDA and tests"
        )
    )]
    pub(crate) fn visit_spec(&self, slot: usize) -> Result<VisitStateSpec, EngError> {
        self.visit_meta
            .get(slot)
            .copied()
            .ok_or_else(|| Self::missing("attention visit"))
    }

    /// Key plane buffer for attention slot `slot`.
    #[cfg_attr(
        not(any(test, feature = "native-cuda")),
        expect(dead_code, reason = "per-visit plane accessor used on CUDA and tests")
    )]
    pub(crate) fn key_buffer(&self, slot: usize) -> Result<&B, EngError> {
        self.keys
            .get(slot)
            .ok_or_else(|| Self::missing("attention key plane"))
    }

    /// Value plane buffer for attention slot `slot` (`None` for single-plane latent visits).
    #[cfg_attr(
        not(any(test, feature = "native-cuda")),
        expect(dead_code, reason = "per-visit plane accessor used on CUDA and tests")
    )]
    pub(crate) fn value_buffer(&self, slot: usize) -> Result<Option<&B>, EngError> {
        self.values
            .get(slot)
            .map(Option::as_ref)
            .ok_or_else(|| Self::missing("attention value plane"))
    }

    /// The buffers a sequence cannot cut back to an earlier position: the rings and the records.
    pub(crate) fn running(&self) -> impl Iterator<Item = &B> {
        self.ring.iter().chain(self.record.iter())
    }

    /// Every carried buffer.
    pub(crate) fn buffers(&self) -> impl Iterator<Item = &B> {
        let delta = self.ring.iter().chain(self.record.iter());
        delta
            .chain(self.keys.iter())
            .chain(self.values.iter().filter_map(Option::as_ref))
    }

    /// Queues the zeros of a new sequence on `stream` for device `D`.
    pub(crate) fn reset_on<D: Device<Buffer = B>>(
        &self,
        stream: &D::Stream,
    ) -> Result<(), EngError> {
        self.buffers()
            .try_for_each(|buffer| D::zero_buffer(buffer, stream))
    }

    /// The ring and the record of delta-rule slot `slot`, sized by `layer`, on device `D`.
    pub(crate) fn delta_for<D: Device<Buffer = B>>(
        &self,
        slot: usize,
        layer: &Delta<'_, D>,
    ) -> Result<DeltaState<'_, D>, EngError> {
        let (ring, record) = (layer.ring_floats() * 4, layer.record_floats() * 4);
        let (Some(rings), Some(records)) = (&self.ring, &self.record) else {
            return Err(Self::missing("delta-rule state"));
        };
        Ok(DeltaState {
            ring: D::buffer_range(rings, slot * ring, ring)?,
            record: D::buffer_range(records, slot * record, record)?,
            context: self.rows,
        })
    }

    /// The key and value planes of attention slot `slot`, on device `D`.
    pub(crate) fn cache_for<D: Device<Buffer = B>>(
        &self,
        slot: usize,
    ) -> Result<Cache<'_, D>, EngError> {
        let Some(meta) = self.visit_meta.get(slot) else {
            return Err(Self::missing("attention cache"));
        };
        match (
            self.keys.get(slot),
            self.values.get(slot).and_then(Option::as_ref),
        ) {
            (Some(k), Some(v)) => Ok(Cache {
                slot,
                k,
                v,
                rows: meta.physical_rows,
                window: meta.sliding.map(|s| s.window),
            }),
            (Some(_), None) => Err(Self::missing("attention value plane")),
            _ => Err(Self::missing("attention cache")),
        }
    }
}

impl State<DefaultBuffer> {
    /// Replaces the K/V plane buffers, physical row capacity, and scale offsets for attention
    /// slot `slot`, verifying that the replacement buffers match the visit's declared KV formats.
    #[cfg(feature = "native-cuda")]
    pub(crate) fn replace_attend_cache(
        &mut self,
        slot: usize,
        k: DefaultBuffer,
        v: DefaultBuffer,
        physical_rows: usize,
    ) -> Result<(), EngError> {
        let meta = self
            .visit_meta
            .get_mut(slot)
            .ok_or_else(|| Self::missing("attention cache"))?;
        let v_format = meta
            .v_format
            .ok_or_else(|| Self::missing("attention value plane"))?;
        let (k_so, k_bytes) =
            standalone_plane_layout(meta.k_format, meta.row_shape, physical_rows)?;
        let (v_so, v_bytes) = standalone_plane_layout(v_format, meta.row_shape, physical_rows)?;
        if k.bytes() != k_bytes || v.bytes() != v_bytes {
            return Err(EngError::BadRequest(format!(
                "replace_attend_cache slot {slot}: buffer bytes ({}, {}) do not match layout ({k_bytes}, {v_bytes}) for {physical_rows} rows",
                k.bytes(),
                v.bytes(),
            )));
        }
        let k_slot = self
            .keys
            .get_mut(slot)
            .ok_or_else(|| Self::missing("attention key plane"))?;
        let v_slot = self
            .values
            .get_mut(slot)
            .and_then(Option::as_mut)
            .ok_or_else(|| Self::missing("attention value plane"))?;
        *k_slot = k;
        *v_slot = v;
        meta.physical_rows = physical_rows;
        meta.k_scales_offset = k_so;
        meta.v_scales_offset = v_so;
        Ok(())
    }

    /// Queues the zeros of a new sequence on `stream`.
    pub(crate) fn reset(&self, stream: &<DefaultDevice as Device>::Stream) -> Result<(), EngError> {
        self.reset_on::<DefaultDevice>(stream)
    }

    /// The ring and the record of delta-rule slot `slot`, sized by `layer`.
    pub(crate) fn delta(
        &self,
        slot: usize,
        layer: &Delta<'_, DefaultDevice>,
    ) -> Result<DeltaState<'_, DefaultDevice>, EngError> {
        self.delta_for::<DefaultDevice>(slot, layer)
    }

    /// The key and value planes of attention slot `slot`.
    pub(crate) fn cache(&self, slot: usize) -> Result<Cache<'_, DefaultDevice>, EngError> {
        self.cache_for::<DefaultDevice>(slot)
    }

    /// The ring and record buffers of delta-rule visits, if the model has any.
    #[cfg(feature = "native-cuda")]
    pub(crate) fn delta_buffers_opt(&self) -> Option<(&DefaultBuffer, &DefaultBuffer)> {
        match (&self.ring, &self.record) {
            (Some(rings), Some(records)) => Some((rings, records)),
            _ => None,
        }
    }

    /// Reallocates the carried state to `layout`, preserving recurrent buffers and the first
    /// `fed` positions of every attention key/value plane according to each visit's declared
    /// format and geometry. Slack above `fed` is zeroed.
    #[cfg(feature = "native-cuda")]
    pub(crate) fn grow_cuda(
        &self,
        ctx: &crate::kernels::cuda::CudaContext,
        stream: &crate::kernels::cuda::DeviceStream,
        layout: &StepStateLayout,
        fed: usize,
    ) -> Result<Self, EngError> {
        let old_rows = self.rows;
        let new_rows = layout.rows();
        if fed > old_rows || fed > new_rows {
            return Err(EngError::BadRequest(format!(
                "step state grow: fed {fed} exceeds old {old_rows} or new {new_rows} rows"
            )));
        }
        let grown = Self::from_layout(
            &super::scratch::Zeroed(super::scratch::OnDevice(ctx)),
            layout,
        )?;
        if self.ring.as_ref().map(|b| b.bytes()) != grown.ring.as_ref().map(|b| b.bytes())
            || self.record.as_ref().map(|b| b.bytes()) != grown.record.as_ref().map(|b| b.bytes())
            || self.visit_meta.len() != grown.visit_meta.len()
        {
            return Err(EngError::BadRequest(
                "step state grow: target layout does not match source state structure".into(),
            ));
        }
        for (slot, (src_spec, dst_spec)) in
            self.visit_meta.iter().zip(&grown.visit_meta).enumerate()
        {
            if src_spec.row_shape != dst_spec.row_shape
                || src_spec.k_format != dst_spec.k_format
                || src_spec.v_format != dst_spec.v_format
                || src_spec.sliding != dst_spec.sliding
            {
                return Err(EngError::BadRequest(format!(
                    "step state grow: attention visit {slot} geometry mismatch"
                )));
            }
        }
        if let (Some(src), Some(dst)) = (&self.ring, &grown.ring) {
            ctx.copy_device(
                stream,
                src.range(0, src.bytes())?,
                dst.range(0, dst.bytes())?,
            )?;
        }
        if let (Some(src), Some(dst)) = (&self.record, &grown.record) {
            ctx.copy_device(
                stream,
                src.range(0, src.bytes())?,
                dst.range(0, dst.bytes())?,
            )?;
        }
        if fed == 0 {
            return Ok(grown);
        }
        for (slot, (src_spec, dst_spec)) in
            self.visit_meta.iter().zip(&grown.visit_meta).enumerate()
        {
            if src_spec.sliding.is_some() {
                // Sliding-window ring capacity stays fixed when logical context grows.
                ctx.copy_device(
                    stream,
                    self.keys[slot].range(0, self.keys[slot].bytes())?,
                    grown.keys[slot].range(0, grown.keys[slot].bytes())?,
                )?;
                if let (Some(sv), Some(dv)) = (&self.values[slot], &grown.values[slot]) {
                    ctx.copy_device(stream, sv.range(0, sv.bytes())?, dv.range(0, dv.bytes())?)?;
                }
                continue;
            }
            if fed > src_spec.physical_rows || fed > dst_spec.physical_rows {
                return Err(EngError::BadRequest(format!(
                    "step state grow: visit {slot} fed {fed} exceeds physical rows ({} -> {})",
                    src_spec.physical_rows, dst_spec.physical_rows
                )));
            }
            copy_plane_cuda(
                ctx,
                stream,
                &self.keys[slot],
                src_spec.physical_rows,
                src_spec.k_scales_offset,
                &grown.keys[slot],
                dst_spec.physical_rows,
                dst_spec.k_scales_offset,
                src_spec.row_shape,
                src_spec.k_format,
                fed,
            )?;
            if let (Some(sv), Some(dv), Some(vf)) =
                (&self.values[slot], &grown.values[slot], src_spec.v_format)
            {
                copy_plane_cuda(
                    ctx,
                    stream,
                    sv,
                    src_spec.physical_rows,
                    src_spec.v_scales_offset,
                    dv,
                    dst_spec.physical_rows,
                    dst_spec.v_scales_offset,
                    src_spec.row_shape,
                    vf,
                    fed,
                )?;
            }
        }
        Ok(grown)
    }

    /// The parts of a snapshot of this state, in the order its buffer holds them (see
    /// [`SnapshotShape`]).
    #[cfg(feature = "native-cuda")]
    pub(crate) fn snapshot_shape(&self) -> SnapshotShape {
        SnapshotShape {
            ring: self.ring.as_ref().map(|buffer| buffer.bytes()),
            record: self.record.as_ref().map(|buffer| buffer.bytes()),
            visits: self
                .visit_meta
                .iter()
                .map(|spec| VisitSnapshotShape {
                    row_shape: spec.row_shape,
                    k_format: spec.k_format,
                    v_format: spec.v_format,
                    sliding: spec.sliding,
                })
                .collect(),
        }
    }

    /// Refuses a snapshot of `fed` positions that this state cannot give: more positions than it
    /// holds, unsupported KV formats, or internal metadata/buffer drift.
    #[cfg(feature = "native-cuda")]
    fn check_snapshot(&self, fed: usize) -> Result<(), EngError> {
        if fed > self.rows {
            return Err(EngError::BadRequest(format!(
                "step state snapshot: fed {fed} exceeds capacity {} rows",
                self.rows
            )));
        }
        if self.keys.len() != self.values.len() || self.keys.len() != self.visit_meta.len() {
            return Err(EngError::BadRequest(
                "step state snapshot: attention visit count mismatch".into(),
            ));
        }
        for (slot, (spec, (k_buf, v_buf))) in self
            .visit_meta
            .iter()
            .zip(self.keys.iter().zip(&self.values))
            .enumerate()
        {
            check_snapshot_plane_format(spec.k_format, spec.row_shape)?;
            let (k_so, k_bytes) =
                standalone_plane_layout(spec.k_format, spec.row_shape, spec.physical_rows)?;
            if spec.k_scales_offset != k_so || k_buf.bytes() != k_bytes {
                return Err(EngError::BadRequest(format!(
                    "step state snapshot: visit {slot} key plane layout drift"
                )));
            }
            match (spec.v_format, v_buf) {
                (Some(vf), Some(vb)) => {
                    check_snapshot_plane_format(vf, spec.row_shape)?;
                    let (v_so, v_bytes) =
                        standalone_plane_layout(vf, spec.row_shape, spec.physical_rows)?;
                    if spec.v_scales_offset != v_so || vb.bytes() != v_bytes {
                        return Err(EngError::BadRequest(format!(
                            "step state snapshot: visit {slot} value plane layout drift"
                        )));
                    }
                }
                (None, None) => {}
                _ => {
                    return Err(EngError::BadRequest(format!(
                        "step state snapshot: visit {slot} value plane presence mismatch"
                    )));
                }
            }
            if fed > spec.physical_rows {
                return Err(EngError::BadRequest(format!(
                    "step state snapshot: visit {slot} fed {fed} exceeds physical capacity {} rows",
                    spec.physical_rows
                )));
            }
        }
        Ok(())
    }

    /// Exact host byte size of a full CUDA state snapshot (delta-rule buffers plus the first
    /// `fed` positions of every attention key/value plane).
    #[cfg(feature = "native-cuda")]
    pub(crate) fn snapshot_bytes(&self, fed: usize) -> Result<usize, EngError> {
        self.check_snapshot(fed)?;
        self.snapshot_shape().bytes(fed)
    }

    /// Exports the delta-rule buffers and the first `fed` positions of every attention key/value
    /// plane into a self-contained host [`StateSnapshot`], independent of `self.rows` so it can be
    /// restored into any pooled session whose capacity is at least `fed`. Every part is read into
    /// one allocation, in the order [`SnapshotShape`] names.
    #[cfg(feature = "native-cuda")]
    pub(crate) fn export_cuda_snapshot(
        &self,
        stream: &crate::kernels::cuda::DeviceStream,
        fed: usize,
    ) -> Result<StateSnapshot, EngError> {
        self.check_snapshot(fed)?;
        let shape = self.snapshot_shape();
        let mut data = try_alloc_zeroed(shape.bytes(fed)?)?;
        let spans = self.collect_snapshot_spans(fed)?;
        for span in &spans {
            span.buf.read_at(
                stream,
                span.dev_off,
                &mut data[span.host_off..span.host_off + span.len],
            )?;
        }
        StateSnapshot::from_parts(shape, fed, data)
    }

    /// Restores a host [`StateSnapshot`] into this device state on `stream`. Checks the
    /// snapshot's parts against this state's before enqueueing any device write, and zeroes the
    /// state if a write fails mid-way so partial bytes cannot be observed.
    #[cfg(feature = "native-cuda")]
    pub(crate) fn import_cuda_snapshot(
        &self,
        stream: &crate::kernels::cuda::DeviceStream,
        snap: &StateSnapshot,
    ) -> Result<(), EngError> {
        if snap.fed > self.rows {
            return Err(EngError::BadRequest(format!(
                "step state restore: snapshot fed {} exceeds session capacity {} rows",
                snap.fed, self.rows
            )));
        }
        self.check_snapshot(snap.fed)?;
        let expected_shape = self.snapshot_shape();
        if snap.shape != expected_shape {
            return Err(EngError::BadRequest(
                "step state restore: the snapshot's parts do not match the session's".into(),
            ));
        }
        let expected_bytes = expected_shape.bytes(snap.fed)?;
        if snap.data.len() != expected_bytes {
            return Err(EngError::BadRequest(format!(
                "step state restore: snapshot holds {} B, expected {expected_bytes} B",
                snap.data.len()
            )));
        }
        let spans = self.collect_snapshot_spans(snap.fed)?;
        let result = (|| -> Result<(), EngError> {
            for span in &spans {
                span.buf.write_at_enqueue(
                    stream,
                    span.dev_off,
                    &snap.data[span.host_off..span.host_off + span.len],
                )?;
            }
            Ok(())
        })();
        if result.is_err() {
            let _ = self.reset_on::<super::rows::Cuda>(stream);
        }
        result
    }

    /// The buffer of every ring and the buffer of every record.
    #[cfg(test)]
    pub(crate) fn delta_buffers(&self) -> Result<(&DefaultBuffer, &DefaultBuffer), EngError> {
        match (&self.ring, &self.record) {
            (Some(rings), Some(records)) => Ok((rings, records)),
            _ => Err(Self::missing("delta-rule state")),
        }
    }
}

/// Copies the first `fed` positions of one KV plane on CUDA according to its [`KvFormat`].
#[cfg(feature = "native-cuda")]
#[allow(clippy::too_many_arguments)]
fn copy_plane_cuda(
    ctx: &crate::kernels::cuda::CudaContext,
    stream: &crate::kernels::cuda::DeviceStream,
    src: &DefaultBuffer,
    old_rows: usize,
    old_scales_offset: usize,
    dst: &DefaultBuffer,
    new_rows: usize,
    new_scales_offset: usize,
    row_shape: KvRowShape,
    format: KvFormat,
    fed: usize,
) -> Result<(), EngError> {
    check_snapshot_plane_format(format, row_shape)?;
    let kv_heads = row_shape.heads_kv as usize;
    let head_dim = row_shape.head_dim as usize;
    match format {
        KvFormat::Int8 {
            group: 32,
            scale_bytes: 2,
        } => {
            let code_row = head_dim;
            let code_len = fed * code_row;
            let scale_row = (head_dim / 32) * size_of::<u16>();
            let scale_len = fed * scale_row;
            for h in 0..kv_heads {
                ctx.copy_device(
                    stream,
                    src.range(h * old_rows * code_row, code_len)?,
                    dst.range(h * new_rows * code_row, code_len)?,
                )?;
                ctx.copy_device(
                    stream,
                    src.range(old_scales_offset + h * old_rows * scale_row, scale_len)?,
                    dst.range(new_scales_offset + h * new_rows * scale_row, scale_len)?,
                )?;
            }
            Ok(())
        }
        KvFormat::F16 => {
            let f16_len = fed * kv_heads * head_dim * size_of::<u16>();
            ctx.copy_device(stream, src.range(0, f16_len)?, dst.range(0, f16_len)?)
        }
        other => Err(EngError::BadRequest(format!(
            "step state grow: unsupported KV format {other:?}"
        ))),
    }
}

/// Per-visit geometry carried inside [`SnapshotShape`].
#[cfg(feature = "native-cuda")]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct VisitSnapshotShape {
    pub(crate) row_shape: KvRowShape,
    pub(crate) k_format: KvFormat,
    pub(crate) v_format: Option<KvFormat>,
    pub(crate) sliding: Option<SlidingWindow>,
}

/// What a [`StateSnapshot`] holds, in the order of its buffer: the delta-rule ring and the record
/// (when the state carries them, each whole), then for every attention visit the stored positions
/// of its key plane and, when the visit keeps one apart, of its value plane, each encoded in that
/// visit's own [`KvRowShape`] and [`KvFormat`].
#[cfg(feature = "native-cuda")]
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct SnapshotShape {
    ring: Option<usize>,
    record: Option<usize>,
    visits: Vec<VisitSnapshotShape>,
}

/// What one part of a [`StateSnapshot`]'s buffer holds.
#[cfg(feature = "native-cuda")]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PartKind {
    /// The delta-rule convolution rings: the same size at any length.
    Ring,
    /// The delta-rule recurrent records: the same size at any length.
    Record,
    /// One attention visit's keys of the stored positions.
    Keys,
    /// One attention visit's values of the stored positions.
    Values,
}

/// One part of a [`StateSnapshot`]'s buffer and its bytes.
#[cfg(feature = "native-cuda")]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct SnapshotPart {
    pub(crate) kind: PartKind,
    pub(crate) bytes: usize,
}

#[cfg(feature = "native-cuda")]
fn format_label(format: KvFormat) -> String {
    match format {
        KvFormat::F16 => "f16".to_owned(),
        KvFormat::Bf16 => "bf16".to_owned(),
        KvFormat::F32 => "f32".to_owned(),
        KvFormat::Int8 {
            group: 32,
            scale_bytes: 2,
        } => "int8-g32".to_owned(),
        KvFormat::Int8 { group, scale_bytes } => format!("int8-g{group}-s{scale_bytes}"),
        KvFormat::Int4 { group, scale_bytes } => format!("int4-g{group}-s{scale_bytes}"),
        KvFormat::Affine8 { group, param_bytes } => format!("affine8-g{group}-p{param_bytes}"),
    }
}

#[cfg(feature = "native-cuda")]
impl SnapshotShape {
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
            ring,
            record,
            visits: values
                .into_iter()
                .map(|has_v| VisitSnapshotShape {
                    row_shape,
                    k_format: fmt,
                    v_format: has_v.then_some(fmt),
                    sliding: None,
                })
                .collect(),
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
            ring,
            record,
            visits,
        }
    }

    /// The parts of a snapshot of `fed` positions, in the order its buffer holds them.
    pub(crate) fn parts(&self, fed: usize) -> Result<Vec<SnapshotPart>, EngError> {
        let mut parts = Vec::with_capacity(2 + 2 * self.visits.len());
        let fixed = [(PartKind::Ring, self.ring), (PartKind::Record, self.record)];
        for (kind, bytes) in fixed {
            if let Some(bytes) = bytes {
                parts.push(SnapshotPart { kind, bytes });
            }
        }
        for visit in &self.visits {
            let k_bytes = snapshot_plane_bytes(fed, visit.row_shape, visit.k_format)?;
            parts.push(SnapshotPart {
                kind: PartKind::Keys,
                bytes: k_bytes,
            });
            if let Some(v_format) = visit.v_format {
                let v_bytes = snapshot_plane_bytes(fed, visit.row_shape, v_format)?;
                parts.push(SnapshotPart {
                    kind: PartKind::Values,
                    bytes: v_bytes,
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

    /// The shape in words, for the name of the entries a load keeps outside the process: two
    /// loads whose snapshots are laid out differently never share one.
    pub(crate) fn describe(&self) -> String {
        if let Some(first) = self.visits.first() {
            let uniform_supported = first.sliding.is_none()
                && (first.k_format == KvFormat::F16 || first.k_format == KV_INT8_G32)
                && self.visits.iter().all(|v| {
                    v.sliding.is_none()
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
                let sw = match v.sliding {
                    Some(s) => format!("swa(w={},s={},cap={})", s.window, s.slack, s.ring_capacity),
                    None => "full".to_owned(),
                };
                format!(
                    "{idx}:{}x{}(k={k},v={vf},{sw})",
                    v.row_shape.heads_kv, v.row_shape.head_dim
                )
            })
            .collect();
        format!(
            "ring {:?} B; record {:?} B; visits [{}]",
            self.ring,
            self.record,
            visits.join(", ")
        )
    }
}

/// Default per-slot page-locked staging size (8 MiB x 2 slots = 16 MiB total pinned host RAM)
/// for double-buffered async CUDA snapshot transfers.
#[cfg(feature = "native-cuda")]
pub(crate) const SNAPSHOT_STAGE_CHUNK_BYTES: usize = 8 * 1024 * 1024;

/// Bounded double-buffered page-locked host staging for stream-ordered CUDA snapshot transfers.
///
/// Uses two [`PinnedBuf`] slots paired with [`DeviceEvent`] fences so CPU memcpy overlaps with
/// PCIe DMA while strictly bounding pinned host memory (16 MiB total) regardless of context
/// length or session count. Dropping while a transfer is pending waits on the device via
/// [`PinnedBuf::drop`], preventing use-after-free or pinned leaks on cancellation/error.
#[cfg(feature = "native-cuda")]
pub(crate) struct SnapshotStage {
    slots: [crate::kernels::cuda::PinnedBuf; 2],
    done: [crate::kernels::cuda::DeviceEvent; 2],
    chunk_bytes: usize,
}

#[cfg(feature = "native-cuda")]
impl SnapshotStage {
    pub(crate) fn new(ctx: &crate::kernels::cuda::CudaContext) -> Result<Self, EngError> {
        Self::with_chunk_bytes(ctx, SNAPSHOT_STAGE_CHUNK_BYTES)
    }

    pub(crate) fn with_chunk_bytes(
        ctx: &crate::kernels::cuda::CudaContext,
        chunk_bytes: usize,
    ) -> Result<Self, EngError> {
        if chunk_bytes == 0 {
            return Err(EngError::BadRequest(
                "snapshot stage chunk_bytes must be positive".into(),
            ));
        }
        let s0 = ctx.pinned_buf(chunk_bytes)?;
        let s1 = ctx.pinned_buf(chunk_bytes)?;
        let e0 = ctx.host_sync_event()?;
        let e1 = ctx.host_sync_event()?;
        Ok(Self {
            slots: [s0, s1],
            done: [e0, e1],
            chunk_bytes,
        })
    }

    fn drain_on_error(&mut self, stream: &crate::kernels::cuda::DeviceStream) {
        for slot in &mut self.slots {
            if slot.pending_stream().is_some() {
                let _ = slot.synchronize(stream);
            }
        }
    }
}

/// One contiguous device<->host transfer slice within a [`StateSnapshot`].
#[cfg(feature = "native-cuda")]
struct SnapshotSpan<'a> {
    buf: &'a DefaultBuffer,
    dev_off: usize,
    host_off: usize,
    len: usize,
}

impl State {
    /// Collects the ordered `(device_buffer, dev_offset, host_offset, byte_len)` spans matching
    /// [`SnapshotShape`]'s exact buffer layout so sync and staged export/import walk identical
    /// byte ranges.
    #[cfg(feature = "native-cuda")]
    fn collect_snapshot_spans(&self, fed: usize) -> Result<Vec<SnapshotSpan<'_>>, EngError> {
        let mut spans = Vec::new();
        let mut host_off = 0usize;
        for buf in [&self.ring, &self.record].into_iter().flatten() {
            let len = buf.bytes();
            if len > 0 {
                spans.push(SnapshotSpan {
                    buf,
                    dev_off: 0,
                    host_off,
                    len,
                });
                host_off += len;
            }
        }
        for (spec, (k_buf, v_buf)) in self
            .visit_meta
            .iter()
            .zip(self.keys.iter().zip(&self.values))
        {
            push_plane_spans(
                k_buf,
                spec.physical_rows,
                spec.k_scales_offset,
                spec.row_shape,
                spec.k_format,
                fed,
                &mut host_off,
                &mut spans,
            )?;
            if let (Some(vb), Some(vf)) = (v_buf, spec.v_format) {
                push_plane_spans(
                    vb,
                    spec.physical_rows,
                    spec.v_scales_offset,
                    spec.row_shape,
                    vf,
                    fed,
                    &mut host_off,
                    &mut spans,
                )?;
            }
        }
        Ok(spans)
    }

    /// Exports this CUDA [`State`] into a host [`StateSnapshot`] using double-buffered page-locked
    /// async D2H staging (`ctx.copy_to_pinned` + per-chunk [`DeviceEvent`]), eliminating per-slice
    /// synchronous pageable readbacks while keeping pinned host RAM strictly bounded.
    #[cfg(feature = "native-cuda")]
    pub(crate) fn export_cuda_snapshot_staged(
        &self,
        ctx: &crate::kernels::cuda::CudaContext,
        stream: &crate::kernels::cuda::DeviceStream,
        stage: &mut SnapshotStage,
        fed: usize,
    ) -> Result<StateSnapshot, EngError> {
        self.check_snapshot(fed)?;
        let shape = self.snapshot_shape();
        let total_bytes = shape.bytes(fed)?;
        let mut data = try_alloc_zeroed(total_bytes)?;
        let spans = self.collect_snapshot_spans(fed)?;
        if spans.is_empty() {
            return StateSnapshot::from_parts(shape, fed, data);
        }

        let chunk_cap = stage.chunk_bytes;
        let mut pending: [Vec<(usize, usize, usize)>; 2] = [Vec::new(), Vec::new()];
        let mut cur = 0usize;
        let mut chunk_off = 0usize;

        let res = (|| -> Result<(), EngError> {
            let drain_slot = |slot_idx: usize,
                              stage: &mut SnapshotStage,
                              pending: &mut [Vec<(usize, usize, usize)>; 2],
                              data: &mut [u8]|
             -> Result<(), EngError> {
                if pending[slot_idx].is_empty() {
                    return Ok(());
                }
                stage.slots[slot_idx].wait(&stage.done[slot_idx])?;
                for &(st_off, h_off, len) in &pending[slot_idx] {
                    stage.slots[slot_idx].read(st_off, &mut data[h_off..h_off + len])?;
                }
                pending[slot_idx].clear();
                Ok(())
            };

            for span in &spans {
                let mut pos = 0usize;
                while pos < span.len {
                    if chunk_off == chunk_cap {
                        stream.record(&stage.done[cur])?;
                        cur ^= 1;
                        chunk_off = 0;
                        drain_slot(cur, stage, &mut pending, &mut data)?;
                    }
                    let take = (span.len - pos).min(chunk_cap - chunk_off);
                    let range = span.buf.range(span.dev_off + pos, take)?;
                    ctx.copy_to_pinned(stream, range, &mut stage.slots[cur], chunk_off)?;
                    pending[cur].push((chunk_off, span.host_off + pos, take));
                    chunk_off += take;
                    pos += take;
                }
            }
            if !pending[cur].is_empty() {
                stream.record(&stage.done[cur])?;
            }
            drain_slot(cur ^ 1, stage, &mut pending, &mut data)?;
            drain_slot(cur, stage, &mut pending, &mut data)?;
            Ok(())
        })();

        if res.is_err() {
            stage.drain_on_error(stream);
        }
        res?;
        StateSnapshot::from_parts(shape, fed, data)
    }

    /// Restores a host [`StateSnapshot`] into this CUDA [`State`] using double-buffered
    /// page-locked async H2D staging (`ctx.copy_from_pinned` + per-chunk [`DeviceEvent`]),
    /// pipelining host memcpy with PCIe DMA while resetting device state cleanly on error.
    #[cfg(feature = "native-cuda")]
    pub(crate) fn import_cuda_snapshot_staged(
        &self,
        ctx: &crate::kernels::cuda::CudaContext,
        stream: &crate::kernels::cuda::DeviceStream,
        stage: &mut SnapshotStage,
        snap: &StateSnapshot,
    ) -> Result<(), EngError> {
        if snap.fed > self.rows {
            return Err(EngError::BadRequest(format!(
                "step state restore: snapshot fed {} exceeds session capacity {} rows",
                snap.fed, self.rows
            )));
        }
        self.check_snapshot(snap.fed)?;
        let expected_shape = self.snapshot_shape();
        if snap.shape != expected_shape {
            return Err(EngError::BadRequest(
                "step state restore: the snapshot's parts do not match the session's".into(),
            ));
        }
        let expected_bytes = expected_shape.bytes(snap.fed)?;
        if snap.data.len() != expected_bytes {
            return Err(EngError::BadRequest(format!(
                "step state restore: snapshot holds {} B, expected {expected_bytes} B",
                snap.data.len()
            )));
        }
        let spans = self.collect_snapshot_spans(snap.fed)?;
        if spans.is_empty() {
            return Ok(());
        }

        let chunk_cap = stage.chunk_bytes;
        let host_bytes: &[u8] = &snap.data;
        let mut in_flight = [false; 2];
        let mut cur = 0usize;
        let mut batch: Vec<(&DefaultBuffer, usize, usize, usize)> = Vec::new();
        let mut batch_bytes = 0usize;

        let result = (|| -> Result<(), EngError> {
            let flush_batch = |slot_idx: usize,
                               batch: &mut Vec<(&DefaultBuffer, usize, usize, usize)>,
                               batch_bytes: &mut usize,
                               stage: &mut SnapshotStage,
                               in_flight: &mut [bool; 2]|
             -> Result<(), EngError> {
                if batch.is_empty() {
                    return Ok(());
                }
                if in_flight[slot_idx] {
                    stage.slots[slot_idx].wait(&stage.done[slot_idx])?;
                    in_flight[slot_idx] = false;
                }
                let total = *batch_bytes;
                stage.slots[slot_idx].fill(total, |dst| {
                    let mut off = 0usize;
                    for &(_, _, h_off, len) in batch.iter() {
                        dst[off..off + len].copy_from_slice(&host_bytes[h_off..h_off + len]);
                        off += len;
                    }
                    Ok(())
                })?;
                let mut off = 0usize;
                for &(buf, dev_off, _, len) in batch.iter() {
                    let range = buf.range(dev_off, len)?;
                    ctx.copy_from_pinned(stream, &mut stage.slots[slot_idx], off, range)?;
                    off += len;
                }
                stream.record(&stage.done[slot_idx])?;
                in_flight[slot_idx] = true;
                batch.clear();
                *batch_bytes = 0;
                Ok(())
            };

            for span in &spans {
                let mut pos = 0usize;
                while pos < span.len {
                    if batch_bytes == chunk_cap {
                        flush_batch(cur, &mut batch, &mut batch_bytes, stage, &mut in_flight)?;
                        cur ^= 1;
                    }
                    let take = (span.len - pos).min(chunk_cap - batch_bytes);
                    batch.push((span.buf, span.dev_off + pos, span.host_off + pos, take));
                    batch_bytes += take;
                    pos += take;
                }
            }
            flush_batch(cur, &mut batch, &mut batch_bytes, stage, &mut in_flight)?;
            for i in [cur ^ 1, cur] {
                if in_flight[i] {
                    stage.slots[i].wait(&stage.done[i])?;
                    in_flight[i] = false;
                }
            }
            Ok(())
        })();

        if result.is_err() {
            stage.drain_on_error(stream);
            let _ = self.reset_on::<super::rows::Cuda>(stream);
        }
        result
    }

    /// Starts an incremental, non-blocking H2D snapshot import into this CUDA [`State`],
    /// intended to run on a dedicated copy stream across decode ticks with [`SnapshotStage`].
    #[cfg(feature = "native-cuda")]
    pub(crate) fn begin_cuda_snapshot_import_async(
        &self,
        snap: &StateSnapshot,
    ) -> Result<AsyncSnapshotImport, EngError> {
        if snap.fed > self.rows {
            return Err(EngError::BadRequest(format!(
                "step state restore: snapshot fed {} exceeds session capacity {} rows",
                snap.fed, self.rows
            )));
        }
        self.check_snapshot(snap.fed)?;
        let expected_shape = self.snapshot_shape();
        if snap.shape != expected_shape {
            return Err(EngError::BadRequest(
                "step state restore: the snapshot's parts do not match the session's".into(),
            ));
        }
        let expected_bytes = expected_shape.bytes(snap.fed)?;
        if snap.data.len() != expected_bytes {
            return Err(EngError::BadRequest(format!(
                "step state restore: snapshot holds {} B, expected {expected_bytes} B",
                snap.data.len()
            )));
        }
        let mut spans = Vec::new();
        let mut host_off = 0usize;
        if let Some(buf) = &self.ring {
            let len = buf.bytes();
            if len > 0 {
                spans.push(OwnedSnapshotSpan {
                    target: SpanTarget::Ring,
                    dev_off: 0,
                    host_off,
                    len,
                });
                host_off += len;
            }
        }
        if let Some(buf) = &self.record {
            let len = buf.bytes();
            if len > 0 {
                spans.push(OwnedSnapshotSpan {
                    target: SpanTarget::Record,
                    dev_off: 0,
                    host_off,
                    len,
                });
                host_off += len;
            }
        }
        let mut push_plane = |target: SpanTarget,
                              physical_rows: usize,
                              scales_offset: usize,
                              row_shape: KvRowShape,
                              format: KvFormat|
         -> Result<(), EngError> {
            let plane_len = snapshot_plane_bytes(snap.fed, row_shape, format)?;
            if snap.fed == 0 {
                return Ok(());
            }
            let kv_heads = row_shape.heads_kv as usize;
            let head_dim = row_shape.head_dim as usize;
            if format == KV_INT8_G32 {
                let code_row = head_dim;
                let code_len = snap.fed * code_row;
                let codes_total = kv_heads * code_len;
                let scale_row = (head_dim / 32) * size_of::<u16>();
                let scale_len = snap.fed * scale_row;
                for h in 0..kv_heads {
                    spans.push(OwnedSnapshotSpan {
                        target,
                        dev_off: h * physical_rows * code_row,
                        host_off: host_off + h * code_len,
                        len: code_len,
                    });
                    spans.push(OwnedSnapshotSpan {
                        target,
                        dev_off: scales_offset + h * physical_rows * scale_row,
                        host_off: host_off + codes_total + h * scale_len,
                        len: scale_len,
                    });
                }
            } else {
                spans.push(OwnedSnapshotSpan {
                    target,
                    dev_off: 0,
                    host_off,
                    len: plane_len,
                });
            }
            host_off += plane_len;
            Ok(())
        };
        for (visit, spec) in self.visit_meta.iter().enumerate() {
            push_plane(
                SpanTarget::Key(visit),
                spec.physical_rows,
                spec.k_scales_offset,
                spec.row_shape,
                spec.k_format,
            )?;
            if let Some(vf) = spec.v_format {
                push_plane(
                    SpanTarget::Value(visit),
                    spec.physical_rows,
                    spec.v_scales_offset,
                    spec.row_shape,
                    vf,
                )?;
            }
        }
        Ok(AsyncSnapshotImport {
            data: std::rc::Rc::clone(&snap.data),
            fed: snap.fed,
            spans,
            span_idx: 0,
            span_pos: 0,
            in_flight: [false; 2],
            cur: 0,
        })
    }

    #[cfg(feature = "native-cuda")]
    fn span_buffer(&self, target: SpanTarget) -> Result<&DefaultBuffer, EngError> {
        match target {
            SpanTarget::Ring => self
                .ring
                .as_ref()
                .ok_or_else(|| EngError::BadRequest("step state restore: missing ring buffer".into())),
            SpanTarget::Record => self.record.as_ref().ok_or_else(|| {
                EngError::BadRequest("step state restore: missing record buffer".into())
            }),
            SpanTarget::Key(visit) => self.keys.get(visit).ok_or_else(|| {
                EngError::BadRequest(format!("step state restore: missing key plane {visit}"))
            }),
            SpanTarget::Value(visit) => self
                .values
                .get(visit)
                .and_then(|v| v.as_ref())
                .ok_or_else(|| {
                    EngError::BadRequest(format!("step state restore: missing value plane {visit}"))
                }),
        }
    }
}

#[cfg(feature = "native-cuda")]
#[derive(Clone, Copy)]
enum SpanTarget {
    Ring,
    Record,
    Key(usize),
    Value(usize),
}

#[cfg(feature = "native-cuda")]
struct OwnedSnapshotSpan {
    target: SpanTarget,
    dev_off: usize,
    host_off: usize,
    len: usize,
}

/// Incremental, stream-ordered H2D upload of a [`StateSnapshot`] using [`SnapshotStage`].
///
/// Advances in bounded `max_chunks` slices on a dedicated CUDA copy stream so active decode
/// streams on the compute stream proceed without blocking; records a [`DeviceEvent`] handoff
/// on completion and cleanly drains/resets on abort or error.
#[cfg(feature = "native-cuda")]
pub(crate) struct AsyncSnapshotImport {
    data: std::rc::Rc<Vec<u8>>,
    fed: usize,
    spans: Vec<OwnedSnapshotSpan>,
    span_idx: usize,
    span_pos: usize,
    in_flight: [bool; 2],
    cur: usize,
}

#[cfg(feature = "native-cuda")]
impl AsyncSnapshotImport {
    pub(crate) fn fed(&self) -> usize {
        self.fed
    }

    /// Advances the H2D upload by at most `max_chunks` pinned staging chunks on `copy_stream`.
    ///
    /// - When `blocking` is `false` (active concurrent decode): polls completion non-blockingly
    ///   with `PinnedBuf::try_wait` and submits only into already-free slots, never blocking the
    ///   host thread on DMA.
    /// - When `blocking` is `true` (solo uncontended restore): pumps all remaining chunks
    ///   back-to-back on `copy_stream` to completion without inter-tick latency.
    ///
    /// Returns `Ok(true)` once every span has been copied and both staging slots are released;
    /// callers must then fence the compute stream behind `copy_stream` via a [`DeviceEvent`].
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn step(
        &mut self,
        state: &State,
        ctx: &crate::kernels::cuda::CudaContext,
        copy_stream: &crate::kernels::cuda::DeviceStream,
        stage: &mut SnapshotStage,
        max_chunks: usize,
        blocking: bool,
    ) -> Result<bool, EngError> {
        let res = (|| -> Result<bool, EngError> {
            // 1. Reclaim any completed staging slots non-blockingly first.
            for slot_idx in 0..2 {
                if self.in_flight[slot_idx]
                    && stage.slots[slot_idx].try_wait(&stage.done[slot_idx])?
                {
                    self.in_flight[slot_idx] = false;
                }
            }

            let chunk_cap = stage.chunk_bytes;
            let host_bytes: &[u8] = &self.data;
            let mut submitted = 0usize;

            while self.span_idx < self.spans.len() && submitted < max_chunks {
                // Pick a free slot, or wait if in blocking mode.
                let slot_idx = if !self.in_flight[self.cur] {
                    self.cur
                } else if !self.in_flight[self.cur ^ 1] {
                    self.cur ^= 1;
                    self.cur
                } else if blocking {
                    stage.slots[self.cur].wait(&stage.done[self.cur])?;
                    self.in_flight[self.cur] = false;
                    self.cur
                } else {
                    break;
                };

                let mut batch: Vec<(SpanTarget, usize, usize, usize)> = Vec::new();
                let mut batch_bytes = 0usize;
                while self.span_idx < self.spans.len() && batch_bytes < chunk_cap {
                    let span = &self.spans[self.span_idx];
                    let take = (span.len - self.span_pos).min(chunk_cap - batch_bytes);
                    batch.push((
                        span.target,
                        span.dev_off + self.span_pos,
                        span.host_off + self.span_pos,
                        take,
                    ));
                    batch_bytes += take;
                    self.span_pos += take;
                    if self.span_pos >= span.len {
                        self.span_idx += 1;
                        self.span_pos = 0;
                    }
                }
                if batch.is_empty() {
                    break;
                }

                stage.slots[slot_idx].fill(batch_bytes, |dst| {
                    let mut off = 0usize;
                    for &(_, _, h_off, len) in &batch {
                        dst[off..off + len].copy_from_slice(&host_bytes[h_off..h_off + len]);
                        off += len;
                    }
                    Ok(())
                })?;
                let mut off = 0usize;
                for &(target, dev_off, _, len) in &batch {
                    let buf = state.span_buffer(target)?;
                    let range = buf.range(dev_off, len)?;
                    ctx.copy_from_pinned(copy_stream, &mut stage.slots[slot_idx], off, range)?;
                    off += len;
                }
                copy_stream.record(&stage.done[slot_idx])?;
                self.in_flight[slot_idx] = true;
                self.cur = slot_idx ^ 1;
                submitted += 1;
            }

            if self.span_idx >= self.spans.len() {
                if blocking {
                    for slot_idx in 0..2 {
                        if self.in_flight[slot_idx] {
                            stage.slots[slot_idx].wait(&stage.done[slot_idx])?;
                            self.in_flight[slot_idx] = false;
                        }
                    }
                } else {
                    for slot_idx in 0..2 {
                        if self.in_flight[slot_idx]
                            && stage.slots[slot_idx].try_wait(&stage.done[slot_idx])?
                        {
                            self.in_flight[slot_idx] = false;
                        }
                    }
                }
            }

            Ok(self.span_idx >= self.spans.len() && !self.in_flight[0] && !self.in_flight[1])
        })();

        if res.is_err() {
            stage.drain_on_error(copy_stream);
            self.in_flight = [false; 2];
        }
        res
    }

    /// Cancels an in-flight import safely: waits for any at-most-2 pending pinned chunks to finish
    /// on `copy_stream`, fences `compute_stream` behind `copy_stream`, and resets `state` so no
    /// partially written KV/DeltaNet data can be observed.
    pub(crate) fn abort(
        &mut self,
        state: &State,
        copy_stream: &crate::kernels::cuda::DeviceStream,
        compute_stream: &crate::kernels::cuda::DeviceStream,
        handoff: &crate::kernels::cuda::DeviceEvent,
        stage: &mut SnapshotStage,
    ) {
        stage.drain_on_error(copy_stream);
        self.in_flight = [false; 2];
        if copy_stream.record(handoff).is_ok() {
            let _ = compute_stream.wait(handoff);
        } else {
            let _ = copy_stream.synchronize();
        }
        let _ = state.reset_on::<super::rows::Cuda>(compute_stream);
    }
}

#[cfg(feature = "native-cuda")]
#[allow(clippy::too_many_arguments)]
fn push_plane_spans<'a>(
    buf: &'a DefaultBuffer,
    physical_rows: usize,
    scales_offset: usize,
    row_shape: KvRowShape,
    format: KvFormat,
    fed: usize,
    host_off: &mut usize,
    spans: &mut Vec<SnapshotSpan<'a>>,
) -> Result<(), EngError> {
    let plane_len = snapshot_plane_bytes(fed, row_shape, format)?;
    if fed == 0 {
        return Ok(());
    }
    let kv_heads = row_shape.heads_kv as usize;
    let head_dim = row_shape.head_dim as usize;
    match format {
        KvFormat::Int8 {
            group: 32,
            scale_bytes: 2,
        } => {
            let code_row = head_dim;
            let code_len = fed * code_row;
            let codes_total = kv_heads * code_len;
            let scale_row = (head_dim / 32) * size_of::<u16>();
            let scale_len = fed * scale_row;
            for h in 0..kv_heads {
                spans.push(SnapshotSpan {
                    buf,
                    dev_off: h * physical_rows * code_row,
                    host_off: *host_off + h * code_len,
                    len: code_len,
                });
                spans.push(SnapshotSpan {
                    buf,
                    dev_off: scales_offset + h * physical_rows * scale_row,
                    host_off: *host_off + codes_total + h * scale_len,
                    len: scale_len,
                });
            }
        }
        KvFormat::F16 => {
            spans.push(SnapshotSpan {
                buf,
                dev_off: 0,
                host_off: *host_off,
                len: plane_len,
            });
        }
        other => {
            return Err(EngError::BadRequest(format!(
                "step state snapshot: unsupported KV format {other:?}"
            )));
        }
    }
    *host_off += plane_len;
    Ok(())
}

/// Self-contained host snapshot of a CUDA [`State`] at `fed` committed positions: the delta-rule
/// buffers and the first `fed` positions of every attention key/value plane, back to back in one
/// buffer in the order [`SnapshotShape`] names. The buffer has a second owner while the disk
/// tier's writer copies it out, so a spill reads it in place and a disk read becomes it whole.
#[cfg(feature = "native-cuda")]
pub(crate) struct StateSnapshot {
    fed: usize,
    shape: SnapshotShape,
    data: std::rc::Rc<Vec<u8>>,
}

#[cfg(feature = "native-cuda")]
impl StateSnapshot {
    /// The snapshot of `fed` positions whose buffer is `data`, laid out as `shape` says; refuses
    /// a buffer of another length.
    pub(crate) fn from_parts(
        shape: SnapshotShape,
        fed: usize,
        data: Vec<u8>,
    ) -> Result<Self, EngError> {
        let want = shape.bytes(fed)?;
        if data.len() != want {
            return Err(EngError::BadRequest(format!(
                "step state snapshot: {fed} positions hold {want} B, not {}",
                data.len()
            )));
        }
        Ok(Self {
            fed,
            shape,
            data: std::rc::Rc::new(data),
        })
    }

    /// Committed sequence positions stored in this snapshot.
    pub(crate) fn fed(&self) -> usize {
        self.fed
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
    pub(crate) fn hold(&self) -> std::rc::Rc<Vec<u8>> {
        std::rc::Rc::clone(&self.data)
    }

    /// The buffer, for the tests of the code that writes and reads it.
    #[cfg(test)]
    pub(crate) fn buffer(&self) -> &[u8] {
        &self.data
    }
}

#[cfg(feature = "native-cuda")]
fn try_alloc_zeroed(len: usize) -> Result<Vec<u8>, EngError> {
    let mut out = Vec::new();
    out.try_reserve_exact(len).map_err(|_| {
        EngError::MemoryPlan(format!(
            "the host cannot allocate {len} bytes for a prefix state snapshot"
        ))
    })?;
    out.resize(len, 0);
    Ok(out)
}

#[cfg(feature = "native-cuda")]
fn check_snapshot_plane_format(format: KvFormat, row_shape: KvRowShape) -> Result<(), EngError> {
    if row_shape.heads_kv == 0 || row_shape.head_dim == 0 {
        return Err(EngError::BadRequest(
            "step state snapshot: zero kv heads or head_dim".into(),
        ));
    }
    match format {
        KvFormat::F16 => Ok(()),
        KvFormat::Int8 {
            group: 32,
            scale_bytes: 2,
        } => {
            if !row_shape.head_dim.is_multiple_of(32) {
                return Err(EngError::BadRequest(format!(
                    "step state snapshot: q8 head_dim {} must be a multiple of 32",
                    row_shape.head_dim
                )));
            }
            Ok(())
        }
        other => Err(EngError::BadRequest(format!(
            "step state snapshot: unsupported KV format {other:?}"
        ))),
    }
}

#[cfg(feature = "native-cuda")]
fn snapshot_plane_bytes(
    fed: usize,
    row_shape: KvRowShape,
    format: KvFormat,
) -> Result<usize, EngError> {
    check_snapshot_plane_format(format, row_shape)?;
    if fed == 0 {
        return Ok(0);
    }
    let overflow = || EngError::MemoryPlan("step state snapshot plane size overflows".into());
    let per_pos =
        usize::try_from(format.plane_position_bytes(row_shape)?).map_err(|_| overflow())?;
    fed.checked_mul(per_pos).ok_or_else(overflow)
}

/// On-device per-row recurrent checkpoints for multi-row speculative verification.
///
/// Stores `max_drafts` full copies of `State`'s delta-rule `ring` and `record` buffers in VRAM.
/// During an `m`-row verify walk (`m <= max_drafts + 1`), slot `r` (`0 <= r < m - 1`) snapshots
/// the recurrent state right after row `r`. On partial acceptance of `kept_rows < m`, restoring
/// `kept_rows - 1` is two async device-to-device copies with zero host roundtrip and zero trunk
/// replay.
#[cfg(feature = "native-cuda")]
pub(crate) struct DeltaCheckpoints {
    rings: Vec<crate::kernels::cuda::DeviceBuffer>,
    records: Vec<crate::kernels::cuda::DeviceBuffer>,
}

#[cfg(feature = "native-cuda")]
impl DeltaCheckpoints {
    /// Allocates `slots` device checkpoints sized to `state`'s delta-rule buffers. Returns `Ok(None)`
    /// when `slots == 0` or `state` carries no delta-rule buffers.
    pub(crate) fn allocate(
        ctx: &crate::kernels::cuda::CudaContext,
        state: &State,
        slots: usize,
    ) -> Result<Option<Self>, EngError> {
        let Some((ring_buf, record_buf)) = state.delta_buffers_opt() else {
            return Ok(None);
        };
        if slots == 0 {
            return Ok(None);
        }
        let mut rings = Vec::with_capacity(slots);
        let mut records = Vec::with_capacity(slots);
        for _ in 0..slots {
            rings.push(ctx.allocate(ring_buf.bytes())?);
            records.push(ctx.allocate(record_buf.bytes())?);
        }
        Ok(Some(Self { rings, records }))
    }

    /// Returns destination device ranges for visit `slot` in checkpoint row `row`.
    pub(crate) fn ranges_for(
        &self,
        row: usize,
        slot: usize,
        ring_bytes: usize,
        record_bytes: usize,
    ) -> Result<
        (
            crate::kernels::cuda::DeviceRange<'_>,
            crate::kernels::cuda::DeviceRange<'_>,
        ),
        EngError,
    > {
        let ring = self
            .rings
            .get(row)
            .ok_or_else(|| {
                EngError::BadRequest(format!(
                    "delta checkpoint row {row} exceeds capacity {}",
                    self.rings.len()
                ))
            })?
            .range(slot * ring_bytes, ring_bytes)?;
        let record = self
            .records
            .get(row)
            .ok_or_else(|| {
                EngError::BadRequest(format!(
                    "delta checkpoint row {row} exceeds capacity {}",
                    self.records.len()
                ))
            })?
            .range(slot * record_bytes, record_bytes)?;
        Ok((ring, record))
    }

    /// Restores checkpoint for `kept_rows` (`1 <= kept_rows <= slots`) back into `state` on `stream`.
    pub(crate) fn restore(
        &self,
        ctx: &crate::kernels::cuda::CudaContext,
        stream: &crate::kernels::cuda::DeviceStream,
        state: &State,
        kept_rows: usize,
    ) -> Result<(), EngError> {
        if kept_rows == 0 || kept_rows > self.rings.len() {
            return Err(EngError::BadRequest(format!(
                "cannot restore delta checkpoint for {kept_rows} kept rows (slots={})",
                self.rings.len()
            )));
        }
        let Some((dst_ring, dst_record)) = state.delta_buffers_opt() else {
            return Ok(());
        };
        let idx = kept_rows - 1;
        let src_ring = &self.rings[idx];
        let src_record = &self.records[idx];
        ctx.copy_device(
            stream,
            src_ring.range(0, src_ring.bytes())?,
            dst_ring.range(0, dst_ring.bytes())?,
        )?;
        ctx.copy_device(
            stream,
            src_record.range(0, src_record.bytes())?,
            dst_record.range(0, dst_record.bytes())?,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::family::kv_format::KvRowShape;
    use crate::family::step::layout::{AttentionSpec, KV_INT8_G32};
    use crate::family::step::scratch::Count;

    #[test]
    fn from_layout_matches_standalone_byte_totals() {
        let shape = KvRowShape {
            heads_kv: 2,
            head_dim: 256,
        };
        for format in [KvFormat::F16, KV_INT8_G32] {
            let layout = StepStateLayout::builder(1_024)
                .recurrent(8, 3 * 512, 16 * 64 * 64)
                .attention_uniform(4, format, shape, None)
                .finalize()
                .unwrap();
            let from_layout_count = Count::default();
            let state = State::from_layout(&from_layout_count, &layout).unwrap();

            assert_eq!(
                from_layout_count.total(),
                layout.standalone_bytes().unwrap()
            );
            let spec = state.visit_spec(0).unwrap();
            assert_eq!(spec.row_shape, shape);
            assert_eq!(spec.k_format, format);
            assert_eq!(spec.v_format, Some(format));
            assert_eq!(
                spec.k_scales_offset,
                layout.attention()[0].k_plane_scales_offset
            );
            assert_eq!(
                spec.v_scales_offset,
                layout.attention()[0].v_plane_scales_offset
            );
        }
    }

    #[test]
    fn from_layout_hybrid_full_and_sliding_saves_kv_bytes() {
        let shape = KvRowShape {
            heads_kv: 2,
            head_dim: 256,
        };
        let swa = SlidingWindow::new(512, 64, 576).unwrap();
        let layout = StepStateLayout::builder(32_768)
            .attention_uniform(4, KvFormat::F16, shape, None)
            .attention_uniform(20, KvFormat::F16, shape, Some(swa))
            .finalize()
            .unwrap();

        let count = Count::default();
        let state = State::from_layout(&count, &layout).unwrap();
        let row_plane_bytes = KvFormat::F16.plane_position_bytes(shape).unwrap();
        let expected_hybrid = (4 * 32_768 + 20 * 576) as u64 * 2 * row_plane_bytes;
        let uniform_full = 24 * 32_768 * 2 * row_plane_bytes;
        assert_eq!(count.total(), expected_hybrid);
        assert!(count.total() < uniform_full);
        assert_eq!(
            uniform_full - count.total(),
            20 * (32_768 - 576) * 2 * row_plane_bytes
        );
        assert_eq!(state.rows(), 32_768);
        assert_eq!(state.visit_spec(0).unwrap().physical_rows, 32_768);
        assert_eq!(state.visit_spec(4).unwrap().physical_rows, 576);
        assert_eq!(state.visit_spec(4).unwrap().sliding, Some(swa));
        assert_eq!(state.buffers().count(), 48);
    }

    #[test]
    fn from_layout_asymmetric_kv_formats() {
        let shape = KvRowShape {
            heads_kv: 2,
            head_dim: 256,
        };
        let layout = StepStateLayout::builder(1_024)
            .attention_asymmetric(1, KV_INT8_G32, KvFormat::F16, shape, None)
            .finalize()
            .unwrap();

        let count = Count::default();
        let state = State::from_layout(&count, &layout).unwrap();
        let visit = &layout.attention()[0];
        assert_eq!(
            count.total(),
            (visit.k_plane_bytes + visit.v_plane_bytes) as u64
        );
        let spec = state.visit_spec(0).unwrap();
        assert_eq!(spec.k_format, KV_INT8_G32);
        assert_eq!(spec.v_format, Some(KvFormat::F16));
        assert_eq!(spec.k_scales_offset, visit.k_plane_scales_offset);
        assert!(state.key_buffer(0).is_ok());
        assert!(state.value_buffer(0).unwrap().is_some());
        assert_eq!(state.buffers().count(), 2);
    }

    #[test]
    fn from_layout_single_plane_latent_allocates_keys_only() {
        let shape = KvRowShape {
            heads_kv: 1,
            head_dim: 576,
        };
        let layout = StepStateLayout::builder(2_048)
            .push_attention(AttentionSpec::single_plane(KvFormat::F16, shape, None))
            .finalize()
            .unwrap();

        let count = Count::default();
        let state = State::from_layout(&count, &layout).unwrap();
        assert_eq!(count.total(), 2_048 * 576 * 2);
        assert!(state.key_buffer(0).is_ok());
        assert!(state.value_buffer(0).unwrap().is_none());
        let spec = state.visit_spec(0).unwrap();
        assert_eq!(spec.k_format, KvFormat::F16);
        assert_eq!(spec.v_format, None);
        assert_eq!(state.buffers().count(), 1);
    }

    #[cfg(feature = "native-cuda")]
    #[test]
    fn snapshot_shape_describes_and_sizes_heterogeneous_visits() {
        let shape = SnapshotShape::from_visits(
            Some(128),
            Some(256),
            vec![
                VisitSnapshotShape {
                    row_shape: KvRowShape {
                        heads_kv: 2,
                        head_dim: 256,
                    },
                    k_format: KV_INT8_G32,
                    v_format: Some(KV_INT8_G32),
                    sliding: None,
                },
                VisitSnapshotShape {
                    row_shape: KvRowShape {
                        heads_kv: 2,
                        head_dim: 512,
                    },
                    k_format: KV_INT8_G32,
                    v_format: Some(KvFormat::F16),
                    sliding: None,
                },
                VisitSnapshotShape {
                    row_shape: KvRowShape {
                        heads_kv: 1,
                        head_dim: 576,
                    },
                    k_format: KvFormat::F16,
                    v_format: None,
                    sliding: None,
                },
            ],
        );
        assert_eq!(
            shape.describe(),
            "ring Some(128) B; record Some(256) B; visits [0:2x256(k=int8-g32,v=int8-g32,full), 1:2x512(k=int8-g32,v=f16,full), 2:1x576(k=f16,v=none,full)]"
        );
        let fed = 10usize;
        assert_eq!(
            shape.parts(fed).unwrap(),
            vec![
                SnapshotPart {
                    kind: PartKind::Ring,
                    bytes: 128
                },
                SnapshotPart {
                    kind: PartKind::Record,
                    bytes: 256
                },
                SnapshotPart {
                    kind: PartKind::Keys,
                    bytes: fed * 2 * (256 + 16)
                },
                SnapshotPart {
                    kind: PartKind::Values,
                    bytes: fed * 2 * (256 + 16)
                },
                SnapshotPart {
                    kind: PartKind::Keys,
                    bytes: fed * 2 * (512 + 32)
                },
                SnapshotPart {
                    kind: PartKind::Values,
                    bytes: fed * 2 * 512 * 2
                },
                SnapshotPart {
                    kind: PartKind::Keys,
                    bytes: fed * 576 * 2
                },
            ]
        );
    }

    #[cfg(feature = "native-cuda")]
    fn uniform_layout(
        delta: usize,
        ring: usize,
        record: usize,
        attend: usize,
        rows: usize,
        row_shape: KvRowShape,
        q8_kv: bool,
    ) -> StepStateLayout {
        let fmt = if q8_kv { KV_INT8_G32 } else { KvFormat::F16 };
        let mut b = StepStateLayout::builder(rows);
        if delta > 0 {
            b = b.recurrent(delta, ring, record);
        }
        b.attention_uniform(attend, fmt, row_shape, None)
            .finalize()
            .expect("uniform layout")
    }

    #[cfg(feature = "native-cuda")]
    #[test]
    fn grow_cuda_preserves_q8_and_f16_planes_and_delta_state() {
        let ctx = crate::kernels::cuda::CudaContext::new().expect("cuda ctx");
        let stream = ctx.stream().expect("stream");
        let (kv_heads, head_dim) = (2usize, 64usize);
        let row_shape = KvRowShape {
            heads_kv: kv_heads as u64,
            head_dim: head_dim as u64,
        };
        let (old_rows, new_rows, fed) = (8usize, 24usize, 5usize);
        for q8_kv in [false, true] {
            let old_plane =
                crate::family::step::attend::plane_bytes(old_rows, kv_heads, head_dim, q8_kv);
            let new_plane =
                crate::family::step::attend::plane_bytes(new_rows, kv_heads, head_dim, q8_kv);
            let old_layout = uniform_layout(1, 16, 32, 1, old_rows, row_shape, q8_kv);
            let new_layout = uniform_layout(1, 16, 32, 1, new_rows, row_shape, q8_kv);
            let state = State::from_layout(
                &crate::family::step::scratch::Zeroed(crate::family::step::scratch::OnDevice(&ctx)),
                &old_layout,
            )
            .expect("alloc old");
            let ring_bytes: Vec<u8> = (0..(16 * 4)).map(|i| ((i * 7 + 3) & 0xff) as u8).collect();
            let rec_bytes: Vec<u8> = (0..(32 * 4)).map(|i| ((i * 11 + 5) & 0xff) as u8).collect();
            let (ring_buf, rec_buf) = state.delta_buffers().expect("delta");
            ring_buf
                .write_at_enqueue(&stream, 0, &ring_bytes)
                .expect("write ring");
            rec_buf
                .write_at_enqueue(&stream, 0, &rec_bytes)
                .expect("write rec");
            let k_src: Vec<u8> = (0..old_plane)
                .map(|i| ((i * 13 + 1) & 0xff) as u8)
                .collect();
            let v_src: Vec<u8> = (0..old_plane)
                .map(|i| ((i * 17 + 2) & 0xff) as u8)
                .collect();
            let cache = state.cache(0).expect("cache");
            cache
                .k
                .write_at_enqueue(&stream, 0, &k_src)
                .expect("write k");
            cache
                .v
                .write_at_enqueue(&stream, 0, &v_src)
                .expect("write v");

            let grown = state
                .grow_cuda(&ctx, &stream, &new_layout, fed)
                .expect("grow_cuda");
            stream.synchronize().expect("sync");

            let (g_ring, g_rec) = grown.delta_buffers().expect("grown delta");
            let mut got_ring = vec![0u8; ring_bytes.len()];
            let mut got_rec = vec![0u8; rec_bytes.len()];
            ctx.download(g_ring, &mut got_ring).expect("dl ring");
            ctx.download(g_rec, &mut got_rec).expect("dl rec");
            assert_eq!(got_ring, ring_bytes);
            assert_eq!(got_rec, rec_bytes);

            let g_cache = grown.cache(0).expect("grown cache");
            let mut got_k = vec![0u8; new_plane];
            let mut got_v = vec![0u8; new_plane];
            ctx.download(g_cache.k, &mut got_k).expect("dl k");
            ctx.download(g_cache.v, &mut got_v).expect("dl v");
            if q8_kv {
                let old_so =
                    crate::family::step::attend::plane_scales_offset(old_rows, kv_heads, head_dim);
                let new_so =
                    crate::family::step::attend::plane_scales_offset(new_rows, kv_heads, head_dim);
                let srow = (head_dim / 32) * 2;
                for h in 0..kv_heads {
                    assert_eq!(
                        &got_k[h * new_rows * head_dim..h * new_rows * head_dim + fed * head_dim],
                        &k_src[h * old_rows * head_dim..h * old_rows * head_dim + fed * head_dim]
                    );
                    assert!(
                        got_k[h * new_rows * head_dim + fed * head_dim
                            ..(h + 1) * new_rows * head_dim]
                            .iter()
                            .all(|&b| b == 0)
                    );
                    assert_eq!(
                        &got_k[new_so + h * new_rows * srow
                            ..new_so + h * new_rows * srow + fed * srow],
                        &k_src[old_so + h * old_rows * srow
                            ..old_so + h * old_rows * srow + fed * srow]
                    );
                    assert_eq!(
                        &got_v[h * new_rows * head_dim..h * new_rows * head_dim + fed * head_dim],
                        &v_src[h * old_rows * head_dim..h * old_rows * head_dim + fed * head_dim]
                    );
                }
            } else {
                let f16_len = fed * kv_heads * head_dim * 2;
                assert_eq!(&got_k[..f16_len], &k_src[..f16_len]);
                assert!(got_k[f16_len..].iter().all(|&b| b == 0));
                assert_eq!(&got_v[..f16_len], &v_src[..f16_len]);
                assert!(got_v[f16_len..].iter().all(|&b| b == 0));
            }
        }
    }

    #[cfg(feature = "native-cuda")]
    #[test]
    fn snapshot_cuda_roundtrips_q8_and_f16_across_different_capacities() {
        let ctx = crate::kernels::cuda::CudaContext::new().expect("cuda ctx");
        let stream = ctx.stream().expect("stream");
        let (kv_heads, head_dim) = (2usize, 64usize);
        let row_shape = KvRowShape {
            heads_kv: kv_heads as u64,
            head_dim: head_dim as u64,
        };
        let (src_rows, fed) = (16usize, 5usize);
        for q8_kv in [false, true] {
            let src_plane =
                crate::family::step::attend::plane_bytes(src_rows, kv_heads, head_dim, q8_kv);
            let src_layout = uniform_layout(2, 16, 32, 2, src_rows, row_shape, q8_kv);
            let src = State::from_layout(
                &crate::family::step::scratch::Zeroed(crate::family::step::scratch::OnDevice(&ctx)),
                &src_layout,
            )
            .expect("alloc src");

            let ring_bytes: Vec<u8> = (0..(2 * 16 * 4))
                .map(|i| ((i * 7 + 3) & 0xff) as u8)
                .collect();
            let rec_bytes: Vec<u8> = (0..(2 * 32 * 4))
                .map(|i| ((i * 11 + 5) & 0xff) as u8)
                .collect();
            let (ring_buf, rec_buf) = src.delta_buffers().expect("delta");
            ring_buf
                .write_at_enqueue(&stream, 0, &ring_bytes)
                .expect("write ring");
            rec_buf
                .write_at_enqueue(&stream, 0, &rec_bytes)
                .expect("write rec");
            let mut k_srcs = Vec::new();
            let mut v_srcs = Vec::new();
            for visit in 0..2 {
                let k_src: Vec<u8> = (0..src_plane)
                    .map(|i| ((i * 13 + visit * 29 + 1) & 0xff) as u8)
                    .collect();
                let v_src: Vec<u8> = (0..src_plane)
                    .map(|i| ((i * 17 + visit * 31 + 2) & 0xff) as u8)
                    .collect();
                let cache = src.cache(visit).expect("cache");
                cache
                    .k
                    .write_at_enqueue(&stream, 0, &k_src)
                    .expect("write k");
                cache
                    .v
                    .write_at_enqueue(&stream, 0, &v_src)
                    .expect("write v");
                k_srcs.push(k_src);
                v_srcs.push(v_src);
            }

            let expected_bytes = src.snapshot_bytes(fed).expect("snapshot_bytes");
            let snap = src
                .export_cuda_snapshot(&stream, fed)
                .expect("export_cuda_snapshot");
            assert_eq!(snap.fed(), fed);
            assert_eq!(snap.payload_bytes(), expected_bytes as u64);

            // Restore into both a larger (24) and smaller (8) target capacity.
            for dst_rows in [24usize, 8usize] {
                let dst_plane =
                    crate::family::step::attend::plane_bytes(dst_rows, kv_heads, head_dim, q8_kv);
                let dst_layout = uniform_layout(2, 16, 32, 2, dst_rows, row_shape, q8_kv);
                let dst = State::from_layout(
                    &crate::family::step::scratch::Zeroed(crate::family::step::scratch::OnDevice(
                        &ctx,
                    )),
                    &dst_layout,
                )
                .expect("alloc dst");
                dst.import_cuda_snapshot(&stream, &snap)
                    .expect("import_cuda_snapshot");
                stream.synchronize().expect("sync");

                let (d_ring, d_rec) = dst.delta_buffers().expect("dst delta");
                let mut got_ring = vec![0u8; ring_bytes.len()];
                let mut got_rec = vec![0u8; rec_bytes.len()];
                ctx.download(d_ring, &mut got_ring).expect("dl ring");
                ctx.download(d_rec, &mut got_rec).expect("dl rec");
                assert_eq!(got_ring, ring_bytes);
                assert_eq!(got_rec, rec_bytes);

                for visit in 0..2 {
                    let d_cache = dst.cache(visit).expect("dst cache");
                    let mut got_k = vec![0u8; dst_plane];
                    let mut got_v = vec![0u8; dst_plane];
                    ctx.download(d_cache.k, &mut got_k).expect("dl k");
                    ctx.download(d_cache.v, &mut got_v).expect("dl v");
                    if q8_kv {
                        let src_so = crate::family::step::attend::plane_scales_offset(
                            src_rows, kv_heads, head_dim,
                        );
                        let dst_so = crate::family::step::attend::plane_scales_offset(
                            dst_rows, kv_heads, head_dim,
                        );
                        let srow = (head_dim / 32) * 2;
                        for h in 0..kv_heads {
                            assert_eq!(
                                &got_k[h * dst_rows * head_dim
                                    ..h * dst_rows * head_dim + fed * head_dim],
                                &k_srcs[visit][h * src_rows * head_dim
                                    ..h * src_rows * head_dim + fed * head_dim]
                            );
                            assert!(
                                got_k[h * dst_rows * head_dim + fed * head_dim
                                    ..(h + 1) * dst_rows * head_dim]
                                    .iter()
                                    .all(|&b| b == 0)
                            );
                            assert_eq!(
                                &got_k[dst_so + h * dst_rows * srow
                                    ..dst_so + h * dst_rows * srow + fed * srow],
                                &k_srcs[visit][src_so + h * src_rows * srow
                                    ..src_so + h * src_rows * srow + fed * srow]
                            );
                            assert_eq!(
                                &got_v[h * dst_rows * head_dim
                                    ..h * dst_rows * head_dim + fed * head_dim],
                                &v_srcs[visit][h * src_rows * head_dim
                                    ..h * src_rows * head_dim + fed * head_dim]
                            );
                            assert_eq!(
                                &got_v[dst_so + h * dst_rows * srow
                                    ..dst_so + h * dst_rows * srow + fed * srow],
                                &v_srcs[visit][src_so + h * src_rows * srow
                                    ..src_so + h * src_rows * srow + fed * srow]
                            );
                        }
                    } else {
                        let f16_len = fed * kv_heads * head_dim * 2;
                        assert_eq!(&got_k[..f16_len], &k_srcs[visit][..f16_len]);
                        assert!(got_k[f16_len..].iter().all(|&b| b == 0));
                        assert_eq!(&got_v[..f16_len], &v_srcs[visit][..f16_len]);
                        assert!(got_v[f16_len..].iter().all(|&b| b == 0));
                    }
                }
            }

            // Capacity below `fed` and mismatched KV format must be rejected cleanly.
            let tiny_layout = uniform_layout(2, 16, 32, 2, 4, row_shape, q8_kv);
            let tiny = State::from_layout(
                &crate::family::step::scratch::Zeroed(crate::family::step::scratch::OnDevice(&ctx)),
                &tiny_layout,
            )
            .expect("alloc tiny");
            assert!(tiny.import_cuda_snapshot(&stream, &snap).is_err());

            let other_fmt_layout = uniform_layout(2, 16, 32, 2, src_rows, row_shape, !q8_kv);
            let other_fmt = State::from_layout(
                &crate::family::step::scratch::Zeroed(crate::family::step::scratch::OnDevice(&ctx)),
                &other_fmt_layout,
            )
            .expect("alloc other_fmt");
            assert!(other_fmt.import_cuda_snapshot(&stream, &snap).is_err());
        }
    }

    #[cfg(feature = "native-cuda")]
    #[test]
    fn snapshot_cuda_staged_roundtrips_q8_and_f16_across_chunk_boundaries() {
        if !crate::kernels::cuda::device_present(
            "snapshot_cuda_staged_roundtrips_q8_and_f16_across_chunk_boundaries",
        ) {
            return;
        }
        let ctx = crate::kernels::cuda::CudaContext::new().expect("cuda ctx");
        let stream = ctx.stream().expect("cuda stream");
        // Small chunk size (4 KiB) forces multi-chunk double-buffering and sub-span splitting.
        let mut stage = SnapshotStage::with_chunk_bytes(&ctx, 4_096).expect("stage");

        let kv_heads = 2usize;
        let head_dim = 64usize;
        let row_shape = KvRowShape {
            heads_kv: kv_heads as u64,
            head_dim: head_dim as u64,
        };
        let src_rows = 16usize;
        let fed = 11usize;

        for q8_kv in [true, false] {
            let src_plane =
                crate::family::step::attend::plane_bytes(src_rows, kv_heads, head_dim, q8_kv);
            let src_layout = uniform_layout(2, 128, 2_048, 2, src_rows, row_shape, q8_kv);
            let src = State::from_layout(
                &crate::family::step::scratch::Zeroed(crate::family::step::scratch::OnDevice(&ctx)),
                &src_layout,
            )
            .expect("alloc src");

            let (ring_buf, rec_buf) = src.delta_buffers().expect("delta");
            let ring_bytes: Vec<u8> = (0..ring_buf.bytes())
                .map(|i| ((i * 29 + 3) & 0xff) as u8)
                .collect();
            let rec_bytes: Vec<u8> = (0..rec_buf.bytes())
                .map(|i| ((i * 53 + 11) & 0xff) as u8)
                .collect();
            ring_buf
                .write_at_enqueue(&stream, 0, &ring_bytes)
                .expect("write ring");
            rec_buf
                .write_at_enqueue(&stream, 0, &rec_bytes)
                .expect("write rec");
            for v in 0..2 {
                let cache = src.cache(v).expect("cache");
                let k_src: Vec<u8> = (0..src_plane)
                    .map(|i| ((i * 19 + v * 37 + 5) & 0xff) as u8)
                    .collect();
                let v_src: Vec<u8> = (0..src_plane)
                    .map(|i| ((i * 23 + v * 41 + 9) & 0xff) as u8)
                    .collect();
                cache
                    .k
                    .write_at_enqueue(&stream, 0, &k_src)
                    .expect("write k");
                cache
                    .v
                    .write_at_enqueue(&stream, 0, &v_src)
                    .expect("write v");
            }

            let pageable_snap = src
                .export_cuda_snapshot(&stream, fed)
                .expect("pageable export");
            let staged_snap = src
                .export_cuda_snapshot_staged(&ctx, &stream, &mut stage, fed)
                .expect("staged export");
            assert_eq!(
                staged_snap.buffer(),
                pageable_snap.buffer(),
                "staged export must be bit-exact with pageable export (q8_kv={q8_kv})"
            );

            let dst_rows = 24usize;
            let dst_layout = uniform_layout(2, 128, 2_048, 2, dst_rows, row_shape, q8_kv);
            let dst = State::from_layout(
                &crate::family::step::scratch::Zeroed(crate::family::step::scratch::OnDevice(&ctx)),
                &dst_layout,
            )
            .expect("alloc dst");
            dst.import_cuda_snapshot_staged(&ctx, &stream, &mut stage, &staged_snap)
                .expect("staged import");

            // Re-export from dst via pageable path and assert 100% bit-exact match.
            let roundtripped = dst
                .export_cuda_snapshot(&stream, fed)
                .expect("re-export dst");
            assert_eq!(
                roundtripped.buffer(),
                pageable_snap.buffer(),
                "staged import->export roundtrip must be bit-exact (q8_kv={q8_kv})"
            );

            // Verify refusal on capacity mismatch leaves stage clean (no pending transfers).
            let tiny_layout = uniform_layout(2, 128, 2_048, 2, 4, row_shape, q8_kv);
            let tiny = State::from_layout(
                &crate::family::step::scratch::Zeroed(crate::family::step::scratch::OnDevice(&ctx)),
                &tiny_layout,
            )
            .expect("alloc tiny");
            assert!(
                tiny.import_cuda_snapshot_staged(&ctx, &stream, &mut stage, &staged_snap)
                    .is_err()
            );
            assert!(!stage.slots[0].is_pending());
            assert!(!stage.slots[1].is_pending());
        }
    }

    #[cfg(feature = "native-cuda")]
    #[test]
    fn snapshot_cuda_async_copy_stream_import_roundtrips_and_aborts_cleanly() {
        if !crate::kernels::cuda::device_present(
            "snapshot_cuda_async_copy_stream_import_roundtrips_and_aborts_cleanly",
        ) {
            return;
        }
        let ctx = crate::kernels::cuda::CudaContext::new().expect("cuda ctx");
        let compute_stream = ctx.stream().expect("compute stream");
        let copy_stream = ctx.stream().expect("copy stream");
        let handoff = ctx.event().expect("handoff event");
        // Small 4 KiB chunk size forces many incremental non-blocking copy-stream ticks.
        let mut stage = SnapshotStage::with_chunk_bytes(&ctx, 4_096).expect("stage");

        let kv_heads = 2usize;
        let head_dim = 64usize;
        let rows = 16usize;
        let fed = 11usize;
        let row_shape = KvRowShape {
            heads_kv: kv_heads as u64,
            head_dim: head_dim as u64,
        };

        for q8_kv in [true, false] {
            let layout = uniform_layout(2, 128, 2_048, 2, rows, row_shape, q8_kv);
            let plane = crate::family::step::attend::plane_bytes(rows, kv_heads, head_dim, q8_kv);
            let src = State::from_layout(
                &crate::family::step::scratch::Zeroed(crate::family::step::scratch::OnDevice(&ctx)),
                &layout,
            )
            .expect("alloc src");
            let (ring_buf, rec_buf) = src.delta_buffers().expect("delta");
            let ring_bytes: Vec<u8> = (0..ring_buf.bytes())
                .map(|i| ((i * 37 + 5) & 0xff) as u8)
                .collect();
            let rec_bytes: Vec<u8> = (0..rec_buf.bytes())
                .map(|i| ((i * 59 + 13) & 0xff) as u8)
                .collect();
            ring_buf
                .write_at_enqueue(&compute_stream, 0, &ring_bytes)
                .expect("write ring");
            rec_buf
                .write_at_enqueue(&compute_stream, 0, &rec_bytes)
                .expect("write rec");
            for visit in 0..2 {
                let k_src: Vec<u8> = (0..plane)
                    .map(|i| ((i * 19 + visit * 23 + 7) & 0xff) as u8)
                    .collect();
                let v_src: Vec<u8> = (0..plane)
                    .map(|i| ((i * 41 + visit * 29 + 11) & 0xff) as u8)
                    .collect();
                let cache = src.cache(visit).expect("cache");
                cache
                    .k
                    .write_at_enqueue(&compute_stream, 0, &k_src)
                    .expect("write k");
                cache
                    .v
                    .write_at_enqueue(&compute_stream, 0, &v_src)
                    .expect("write v");
            }
            let snap = src
                .export_cuda_snapshot(&compute_stream, fed)
                .expect("export ref");

            // 1. Incremental non-blocking copy_stream upload (max 1 chunk per tick) + event handoff.
            let dst = State::from_layout(
                &crate::family::step::scratch::Zeroed(crate::family::step::scratch::OnDevice(&ctx)),
                &layout,
            )
            .expect("alloc dst");
            let mut imp = dst
                .begin_cuda_snapshot_import_async(&snap)
                .expect("begin async import");
            let mut ticks = 0usize;
            loop {
                let done = imp
                    .step(&dst, &ctx, &copy_stream, &mut stage, 1, false)
                    .expect("step");
                ticks += 1;
                if done {
                    break;
                }
                std::thread::yield_now();
                assert!(ticks < 10_000, "async import did not finish");
            }
            assert!(ticks > 2, "expected multi-tick incremental upload");
            copy_stream.record(&handoff).expect("record handoff");
            compute_stream.wait(&handoff).expect("compute wait handoff");

            let got = dst
                .export_cuda_snapshot(&compute_stream, fed)
                .expect("re-export");
            assert_eq!(
                got.buffer(),
                snap.buffer(),
                "async copy-stream import must be bit-exact (q8_kv={q8_kv})"
            );
            assert!(!stage.slots[0].is_pending());
            assert!(!stage.slots[1].is_pending());

            // 2. Mid-transfer cancellation/abort must leave stage idle and state zeroed.
            let aborted = State::from_layout(
                &crate::family::step::scratch::Zeroed(crate::family::step::scratch::OnDevice(&ctx)),
                &layout,
            )
            .expect("alloc aborted");
            let mut imp2 = aborted
                .begin_cuda_snapshot_import_async(&snap)
                .expect("begin async import 2");
            let done_early = imp2
                .step(&aborted, &ctx, &copy_stream, &mut stage, 1, false)
                .expect("step 1");
            assert!(!done_early, "single 4 KiB chunk should not finish snapshot");
            imp2.abort(&aborted, &copy_stream, &compute_stream, &handoff, &mut stage);
            assert!(!stage.slots[0].is_pending());
            assert!(!stage.slots[1].is_pending());
            let after_abort = aborted
                .export_cuda_snapshot(&compute_stream, fed)
                .expect("export aborted");
            assert!(
                after_abort.buffer().iter().all(|&b| b == 0),
                "aborted state must be fully reset to zero (q8_kv={q8_kv})"
            );
        }
    }

    #[cfg(feature = "native-cuda")]
    #[test]
    fn golden_qwen36_snapshot_digests() {
        use sha2::{Digest, Sha256};

        if !crate::kernels::cuda::device_present("golden_qwen36_snapshot_digests") {
            return;
        }
        fn seeded_bytes(len: usize, seed: u64) -> Vec<u8> {
            let mut out = vec![0u8; len];
            let mut s = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut i = 0;
            while i + 8 <= len {
                s = s.wrapping_add(0x9E37_79B9_7F4A_7C15);
                let mut z = s;
                z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
                z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
                z ^= z >> 31;
                out[i..i + 8].copy_from_slice(&z.to_le_bytes());
                i += 8;
            }
            if i < len {
                s = s.wrapping_add(0x9E37_79B9_7F4A_7C15);
                let tail = s.to_le_bytes();
                out[i..len].copy_from_slice(&tail[..len - i]);
            }
            out
        }

        let ctx = crate::kernels::cuda::CudaContext::new().expect("cuda ctx");
        let stream = ctx.stream().expect("stream");
        let mut stage = SnapshotStage::with_chunk_bytes(&ctx, 1 << 20).expect("stage");

        const CAP: usize = 4_160;
        const FEDS: [usize; 7] = [0, 1, 31, 32, 33, 4_096, 4_160];

        struct Case {
            name: &'static str,
            delta: usize,
            ring_floats: usize,
            record_floats: usize,
            visits_have_v: &'static [bool],
            q8_kv: bool,
            base_seed: u64,
            expected_describe: &'static str,
            expected_sha256: [&'static str; 7],
        }

        let cases = [
            Case {
                name: "qwen36_q8_all_kv",
                delta: 30,
                ring_floats: 3 * 8_192,
                record_floats: 32 * 128 * 128,
                visits_have_v: &[true; 10],
                q8_kv: true,
                base_seed: 100,
                expected_describe: "ring Some(2949120) B; record Some(62914560) B; attention visits bbbbbbbbbb (b keys and values, k keys only); 2 kv heads of 256 values, int8 codes of every head then f16 scales per 32 values",
                expected_sha256: [
                    "fe19d632bc8967ae045dbae187371645e6ccbfa61f48dc2561acf8442ec9f9c9",
                    "ced69d73025eba4f5dc881616fade46300657f73512b8032b474daccb8a3eeaf",
                    "9f1ee8ba5b93574cd6a4987a68483a6e1f796811e933fa5d277813f8e66b6659",
                    "df9828a9b3d6802a2ae0c4794f471866fe15b67c873ca9029e3912f2e4e7c196",
                    "59e94f8f91c2aed3e2e1f8df41ec2ef4011c3361f934c3aa13282640b58b58a4",
                    "d3106952fa7cd6617759e61580220a4881944bf872e7f4f9d7b43bcdf9754b6c",
                    "4278b76f44454b44df823414666c7d2835a4622324ba0305a5202a9129de8a69",
                ],
            },
            Case {
                name: "qwen36_f16_all_kv",
                delta: 30,
                ring_floats: 3 * 8_192,
                record_floats: 32 * 128 * 128,
                visits_have_v: &[true; 10],
                q8_kv: false,
                base_seed: 200,
                expected_describe: "ring Some(2949120) B; record Some(62914560) B; attention visits bbbbbbbbbb (b keys and values, k keys only); 2 kv heads of 256 values, f16 cell-major",
                expected_sha256: [
                    "da77c1cbbc18521260c494ad73af548b771a598538046d383160ba58c8bc17db",
                    "c7911f987410f7edf75859d9333d8192a6d5c0aeb5c7819c7c4bfd591513936f",
                    "c151def526853727cef7af94fffb38d453b34702d63b9ff6e3902c1015d7dcd5",
                    "2411758438e9df5f828715e785f74e9807cd2a30bffb4d924916d9fe0bcb13f4",
                    "710d096a73d9be41fd617c26f0c02d390cf0a2cf1440dfed3db927334b658d87",
                    "541e609fb1ab964f9477b379005f85a8ace0a05fc9eb952957f740f07faecd6f",
                    "4def2335492cd11c1452c7dabc5c3b9aadd205a2406004ac67a5375cd89572ce",
                ],
            },
            Case {
                name: "qwen36_q8_mixed_v",
                delta: 2,
                ring_floats: 256,
                record_floats: 1_024,
                visits_have_v: &[true, false, true],
                q8_kv: true,
                base_seed: 300,
                expected_describe: "ring Some(2048) B; record Some(8192) B; attention visits bkb (b keys and values, k keys only); 2 kv heads of 256 values, int8 codes of every head then f16 scales per 32 values",
                expected_sha256: [
                    "122d7848f57e12eb9a8c5e29f98080c69a7af983d32f33cefbc76fd7c8e87e5d",
                    "a791ba2a5802ae5b0b4dba29bbd75d3d67d6f89bc628b1c296e7156d617bf814",
                    "679d2e960f08218c37a58515754d6715b258dea40101b47e8b09f310a737ce97",
                    "1f7711c0f96460327c728d026a0b37a4e4d39399b095e5e5ae769f0eebb4fa3c",
                    "14ab461cf7ec62c16bdd700091d56df922e3b324972b73d5b3d28016163e7fc4",
                    "aaa3cfe2ebc251546e98858f8c209342921b08f9ebe550e7336d8ac0684b7136",
                    "905e58c537cbdabdc108c07b9c2ffe20472e696da404d90d0f83890e1671a6d9",
                ],
            },
            Case {
                name: "qwen36_f16_mixed_v",
                delta: 2,
                ring_floats: 256,
                record_floats: 1_024,
                visits_have_v: &[true, false, true],
                q8_kv: false,
                base_seed: 400,
                expected_describe: "ring Some(2048) B; record Some(8192) B; attention visits bkb (b keys and values, k keys only); 2 kv heads of 256 values, f16 cell-major",
                expected_sha256: [
                    "2c0e91172964e99549670112f283b19a7fa970c78f6ba455551a363b621b6b7e",
                    "85728039f9f1bac2affba761038bbfdeeba8b7352312780a8d460166c39b5293",
                    "5bc7ec14a462d3c404a556cd39a6009b5a5f9fb6dad9617da63789f9b975ebf2",
                    "a96df20bb992601f7c18ed50f3ea0ff8759e1bb7a1d14f68299ea4b3e9bbb4bb",
                    "6a87db57b880f92958d1a35b6c47a07ba7213ac749d493e5d15343f631ca66bb",
                    "f4b3d5a6314b68b905652a114e50b3d7183f5adee2631255140f4e79d997b17a",
                    "8b128782e8d69e1a7ca1398747cfdd595e1ec10436aecfeef5ed36ab7d07c854",
                ],
            },
        ];

        let row_shape = KvRowShape {
            heads_kv: 2,
            head_dim: 256,
        };
        for case in &cases {
            let fmt = if case.q8_kv {
                KV_INT8_G32
            } else {
                KvFormat::F16
            };
            let mut b = StepStateLayout::builder(CAP).recurrent(
                case.delta,
                case.ring_floats,
                case.record_floats,
            );
            for &has_v in case.visits_have_v {
                let spec = if has_v {
                    AttentionSpec::uniform(fmt, row_shape, None)
                } else {
                    AttentionSpec::single_plane(fmt, row_shape, None)
                };
                b = b.push_attention(spec);
            }
            let layout = b.finalize().expect("golden layout");
            let state = State::from_layout(
                &crate::family::step::scratch::Zeroed(crate::family::step::scratch::OnDevice(&ctx)),
                &layout,
            )
            .expect("alloc state");

            let (ring_buf, rec_buf) = state.delta_buffers().expect("delta");
            ring_buf
                .write_at_enqueue(&stream, 0, &seeded_bytes(ring_buf.bytes(), case.base_seed + 1))
                .expect("write ring");
            rec_buf
                .write_at_enqueue(&stream, 0, &seeded_bytes(rec_buf.bytes(), case.base_seed + 2))
                .expect("write rec");
            for (visit, &has_v) in case.visits_have_v.iter().enumerate() {
                let k_buf = state.key_buffer(visit).expect("k_buf");
                k_buf
                    .write_at_enqueue(
                        &stream,
                        0,
                        &seeded_bytes(k_buf.bytes(), case.base_seed + 10 + (visit as u64) * 2),
                    )
                    .expect("write k");
                if has_v {
                    let v_buf = state.value_buffer(visit).expect("v_buf").expect("has v");
                    v_buf
                        .write_at_enqueue(
                            &stream,
                            0,
                            &seeded_bytes(v_buf.bytes(), case.base_seed + 11 + (visit as u64) * 2),
                        )
                        .expect("write v");
                }
            }
            stream.synchronize().expect("sync writes");

            let shape = state.snapshot_shape();
            assert_eq!(
                shape.describe(),
                case.expected_describe,
                "describe for {}",
                case.name
            );

            for (&fed, &want_hex) in FEDS.iter().zip(&case.expected_sha256) {
                let sync = state
                    .export_cuda_snapshot(&stream, fed)
                    .expect("sync export");
                let staged = state
                    .export_cuda_snapshot_staged(&ctx, &stream, &mut stage, fed)
                    .expect("staged export");
                assert_eq!(
                    sync.buffer(),
                    staged.buffer(),
                    "sync != staged {} fed={fed}",
                    case.name
                );
                let digest = Sha256::digest(sync.buffer());
                let hex: String = digest.iter().map(|b| format!("{b:02x}")).collect();
                assert_eq!(hex, want_hex, "digest mismatch for {} fed={fed}", case.name);
            }
        }
    }

    #[cfg(feature = "native-cuda")]
    #[test]
    fn heterogeneous_asymmetric_and_single_plane_snapshot_roundtrip() {
        if !crate::kernels::cuda::device_present(
            "heterogeneous_asymmetric_and_single_plane_snapshot_roundtrip",
        ) {
            return;
        }
        let ctx = crate::kernels::cuda::CudaContext::new().expect("cuda ctx");
        let stream = ctx.stream().expect("stream");
        let mut stage = SnapshotStage::with_chunk_bytes(&ctx, 2_048).expect("stage");

        let build = |rows: usize| {
            StepStateLayout::builder(rows)
                .recurrent(1, 32, 64)
                .push_attention(AttentionSpec::uniform(
                    KV_INT8_G32,
                    KvRowShape {
                        heads_kv: 2,
                        head_dim: 256,
                    },
                    None,
                ))
                .push_attention(AttentionSpec::asymmetric(
                    KV_INT8_G32,
                    KvFormat::F16,
                    KvRowShape {
                        heads_kv: 2,
                        head_dim: 64,
                    },
                    None,
                ))
                .push_attention(AttentionSpec::single_plane(
                    KvFormat::F16,
                    KvRowShape {
                        heads_kv: 1,
                        head_dim: 128,
                    },
                    None,
                ))
                .finalize()
                .expect("heterogeneous layout")
        };

        let src_layout = build(16);
        let src = State::from_layout(
            &crate::family::step::scratch::Zeroed(crate::family::step::scratch::OnDevice(&ctx)),
            &src_layout,
        )
        .expect("alloc src");

        let (ring_buf, rec_buf) = src.delta_buffers().expect("delta");
        let ring_src: Vec<u8> = (0..ring_buf.bytes()).map(|i| (i * 7 + 1) as u8).collect();
        let rec_src: Vec<u8> = (0..rec_buf.bytes()).map(|i| (i * 11 + 3) as u8).collect();
        ring_buf
            .write_at_enqueue(&stream, 0, &ring_src)
            .expect("ring");
        rec_buf.write_at_enqueue(&stream, 0, &rec_src).expect("rec");
        for visit in 0..3 {
            let k = src.key_buffer(visit).expect("k");
            let kb: Vec<u8> = (0..k.bytes())
                .map(|i| ((i * 17 + visit * 31 + 5) & 0xff) as u8)
                .collect();
            k.write_at_enqueue(&stream, 0, &kb).expect("write k");
            if let Some(v) = src.value_buffer(visit).expect("v") {
                let vb: Vec<u8> = (0..v.bytes())
                    .map(|i| ((i * 23 + visit * 37 + 9) & 0xff) as u8)
                    .collect();
                v.write_at_enqueue(&stream, 0, &vb).expect("write v");
            }
        }
        stream.synchronize().expect("sync");

        let fed = 9;
        let shape = src.snapshot_shape();
        assert_eq!(
            shape.describe(),
            "ring Some(128) B; record Some(256) B; visits [0:2x256(k=int8-g32,v=int8-g32,full), 1:2x64(k=int8-g32,v=f16,full), 2:1x128(k=f16,v=none,full)]"
        );
        let parts = shape.parts(fed).expect("parts");
        assert_eq!(
            parts,
            vec![
                SnapshotPart {
                    kind: PartKind::Ring,
                    bytes: 128
                },
                SnapshotPart {
                    kind: PartKind::Record,
                    bytes: 256
                },
                SnapshotPart {
                    kind: PartKind::Keys,
                    bytes: fed * 2 * (256 + 16)
                },
                SnapshotPart {
                    kind: PartKind::Values,
                    bytes: fed * 2 * (256 + 16)
                },
                SnapshotPart {
                    kind: PartKind::Keys,
                    bytes: fed * 2 * (64 + 4)
                },
                SnapshotPart {
                    kind: PartKind::Values,
                    bytes: fed * 2 * 64 * 2
                },
                SnapshotPart {
                    kind: PartKind::Keys,
                    bytes: fed * 128 * 2
                },
            ]
        );

        let sync = src.export_cuda_snapshot(&stream, fed).expect("sync export");
        let staged = src
            .export_cuda_snapshot_staged(&ctx, &stream, &mut stage, fed)
            .expect("staged export");
        assert_eq!(sync.buffer(), staged.buffer());

        // Restore into a larger capacity (32) via both sync and staged paths and verify bit-identity.
        let dst_layout = build(32);
        let dst = State::from_layout(
            &crate::family::step::scratch::Zeroed(crate::family::step::scratch::OnDevice(&ctx)),
            &dst_layout,
        )
        .expect("alloc dst");
        dst.import_cuda_snapshot_staged(&ctx, &stream, &mut stage, &staged)
            .expect("staged import");
        let re_sync = dst.export_cuda_snapshot(&stream, fed).expect("re-export");
        assert_eq!(re_sync.buffer(), sync.buffer());

        // Also test grow_cuda on heterogeneous + asymmetric + single-plane layout.
        let grown = src
            .grow_cuda(&ctx, &stream, &dst_layout, fed)
            .expect("grow heterogeneous");
        let grown_snap = grown
            .export_cuda_snapshot(&stream, fed)
            .expect("grown export");
        assert_eq!(grown_snap.buffer(), sync.buffer());

        // Refusal when a visit's head_dim differs.
        let wrong_layout = StepStateLayout::builder(32)
            .recurrent(1, 32, 64)
            .push_attention(AttentionSpec::uniform(
                KV_INT8_G32,
                KvRowShape {
                    heads_kv: 2,
                    head_dim: 128,
                },
                None,
            ))
            .push_attention(AttentionSpec::asymmetric(
                KV_INT8_G32,
                KvFormat::F16,
                KvRowShape {
                    heads_kv: 2,
                    head_dim: 64,
                },
                None,
            ))
            .push_attention(AttentionSpec::single_plane(
                KvFormat::F16,
                KvRowShape {
                    heads_kv: 1,
                    head_dim: 128,
                },
                None,
            ))
            .finalize()
            .expect("wrong layout");
        let wrong = State::from_layout(
            &crate::family::step::scratch::Zeroed(crate::family::step::scratch::OnDevice(&ctx)),
            &wrong_layout,
        )
        .expect("alloc wrong");
        assert!(wrong.import_cuda_snapshot(&stream, &sync).is_err());
        assert!(
            wrong
                .import_cuda_snapshot_staged(&ctx, &stream, &mut stage, &staged)
                .is_err()
        );
    }
}
