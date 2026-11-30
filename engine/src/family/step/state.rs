//! What a step carries from one token to the next.
//!
//! A delta-rule visit keeps a convolution ring and a record, an attention visit a plane of keys
//! and one of values. Each visit of a kind owns a slot. A new sequence starts from zeros.

use super::attend::Cache;
use super::delta::{Delta, DeltaState};
pub(crate) use super::layout::Slots;
use super::layout::{SlidingWindow, StepStateLayout};
use super::rows::{DefaultBuffer, DefaultDevice, Device};
use super::scratch::Alloc;
use crate::EngError;
use crate::family::kv_format::KvFormat;

/// Per-visit KV geometry and scale offsets carried by [`State`].
#[allow(
    dead_code,
    reason = "staged heterogeneous and quantized visit accessors for step::attend"
)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct VisitStateSpec {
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

    /// The zeroed state of `slots`.
    pub(crate) fn new<A: Alloc<Buf = B>>(a: &A, slots: Slots) -> Result<Self, EngError> {
        let delta = |floats: usize| -> Result<Option<B>, EngError> {
            if slots.delta == 0 {
                return Ok(None);
            }
            a.zeroed(slots.delta * floats * 4).map(Some)
        };
        let visit_meta = vec![
            VisitStateSpec {
                physical_rows: slots.rows,
                k_format: KvFormat::F16,
                v_format: Some(KvFormat::F16),
                k_scales_offset: slots.plane,
                v_scales_offset: slots.plane,
                sliding: None,
            };
            slots.attend
        ];
        let keys = (0..slots.attend)
            .map(|_| a.zeroed(slots.plane))
            .collect::<Result<Vec<_>, _>>()?;
        let values = (0..slots.attend)
            .map(|_| a.zeroed(slots.plane).map(Some))
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Self {
            rows: slots.rows,
            visit_meta,
            ring: delta(slots.ring)?,
            record: delta(slots.record)?,
            keys,
            values,
        })
    }

    /// Allocates the zeroed per-visit state described by a validated [`StepStateLayout`].
    /// Verifies layout invariants before allocating so planners and state buffers cannot drift.
    #[allow(
        dead_code,
        reason = "shared layout constructor for families adopting StepStateLayout"
    )]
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
    #[allow(
        dead_code,
        reason = "staged heterogeneous and quantized visit accessors for step::attend"
    )]
    pub(crate) fn visit_spec(&self, slot: usize) -> Result<VisitStateSpec, EngError> {
        self.visit_meta
            .get(slot)
            .copied()
            .ok_or_else(|| Self::missing("attention visit"))
    }

    /// Key plane buffer for attention slot `slot`.
    #[allow(
        dead_code,
        reason = "staged heterogeneous and quantized visit accessors for step::attend"
    )]
    pub(crate) fn key_buffer(&self, slot: usize) -> Result<&B, EngError> {
        self.keys
            .get(slot)
            .ok_or_else(|| Self::missing("attention key plane"))
    }

    /// Value plane buffer for attention slot `slot` (`None` for single-plane latent visits).
    #[allow(
        dead_code,
        reason = "staged heterogeneous and quantized visit accessors for step::attend"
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

    /// Replaces the K/V plane buffers and physical row capacity for attention slot `slot`.
    #[cfg(feature = "native-cuda")]
    pub(crate) fn replace_attend_cache(
        &mut self,
        slot: usize,
        k: B,
        v: B,
        physical_rows: usize,
    ) -> Result<(), EngError> {
        let meta = self
            .visit_meta
            .get_mut(slot)
            .ok_or_else(|| Self::missing("attention cache"))?;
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
        Ok(())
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
                window: None,
            }),
            (Some(_), None) => Err(Self::missing("attention value plane")),
            _ => Err(Self::missing("attention cache")),
        }
    }
}

impl State<DefaultBuffer> {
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

    /// Reallocates the carried state to `slots.rows` positions (`>= fed`), preserving the
    /// delta-rule rings/records and the first `fed` positions of every attention key/value plane
    /// (both code and scale sub-planes when `q8_kv` is enabled). Slack above `fed` is zeroed.
    #[cfg(feature = "native-cuda")]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn grow_cuda(
        &self,
        ctx: &crate::kernels::cuda::CudaContext,
        stream: &crate::kernels::cuda::DeviceStream,
        slots: Slots,
        kv_heads: usize,
        head_dim: usize,
        q8_kv: bool,
        fed: usize,
    ) -> Result<Self, EngError> {
        let old_rows = self.rows;
        let new_rows = slots.rows;
        if fed > old_rows || fed > new_rows {
            return Err(EngError::BadRequest(format!(
                "step state grow: fed {fed} exceeds old {old_rows} or new {new_rows} rows"
            )));
        }
        let grown = Self::new(&super::scratch::Zeroed(super::scratch::OnDevice(ctx)), slots)?;
        if let (Some(src), Some(dst)) = (&self.ring, &grown.ring) {
            ctx.copy_device(stream, src.range(0, src.bytes())?, dst.range(0, dst.bytes())?)?;
        }
        if let (Some(src), Some(dst)) = (&self.record, &grown.record) {
            ctx.copy_device(stream, src.range(0, src.bytes())?, dst.range(0, dst.bytes())?)?;
        }
        if fed == 0 {
            return Ok(grown);
        }
        let copy_plane = |src: &DefaultBuffer, dst: &DefaultBuffer| -> Result<(), EngError> {
            if q8_kv {
                let code_row = head_dim;
                let code_len = fed * code_row;
                let old_so = super::attend::plane_scales_offset(old_rows, kv_heads, head_dim);
                let new_so = super::attend::plane_scales_offset(new_rows, kv_heads, head_dim);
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
                        src.range(old_so + h * old_rows * scale_row, scale_len)?,
                        dst.range(new_so + h * new_rows * scale_row, scale_len)?,
                    )?;
                }
            } else {
                // F16 KV planes are cell-major `[cache_rows][kv_heads][head_dim]`.
                let f16_len = fed * kv_heads * head_dim * size_of::<u16>();
                ctx.copy_device(stream, src.range(0, f16_len)?, dst.range(0, f16_len)?)?;
            }
            Ok(())
        };
        for (src_k, dst_k) in self.keys.iter().zip(&grown.keys) {
            copy_plane(src_k, dst_k)?;
        }
        for (src_v, dst_v) in self.values.iter().zip(&grown.values) {
            if let (Some(sv), Some(dv)) = (src_v, dst_v) {
                copy_plane(sv, dv)?;
            }
        }
        Ok(grown)
    }

    /// The parts of a snapshot of this state, in the order its buffer holds them (see
    /// [`SnapshotShape`]).
    #[cfg(feature = "native-cuda")]
    pub(crate) fn snapshot_shape(
        &self,
        kv_heads: usize,
        head_dim: usize,
        q8_kv: bool,
    ) -> SnapshotShape {
        SnapshotShape {
            ring: self.ring.as_ref().map(|buffer| buffer.bytes()),
            record: self.record.as_ref().map(|buffer| buffer.bytes()),
            values: self.values.iter().map(Option::is_some).collect(),
            kv_heads,
            head_dim,
            q8_kv,
        }
    }

    /// Refuses a snapshot of `fed` positions that this state cannot give: more positions than it
    /// holds, or an int8 cache whose head width the 32-value scale groups do not divide.
    #[cfg(feature = "native-cuda")]
    fn check_snapshot(&self, head_dim: usize, q8_kv: bool, fed: usize) -> Result<(), EngError> {
        if fed > self.rows {
            return Err(EngError::BadRequest(format!(
                "step state snapshot: fed {fed} exceeds capacity {} rows",
                self.rows
            )));
        }
        if q8_kv && !head_dim.is_multiple_of(32) {
            return Err(EngError::BadRequest(format!(
                "step state snapshot: q8 head_dim {head_dim} must be a multiple of 32"
            )));
        }
        if self.keys.len() != self.values.len() {
            return Err(EngError::BadRequest(
                "step state snapshot: attention visit count mismatch".into(),
            ));
        }
        Ok(())
    }

    /// Exact host byte size of a full CUDA state snapshot (delta-rule buffers plus the first
    /// `fed` positions of every attention key/value plane).
    #[cfg(feature = "native-cuda")]
    pub(crate) fn snapshot_bytes(
        &self,
        kv_heads: usize,
        head_dim: usize,
        q8_kv: bool,
        fed: usize,
    ) -> Result<usize, EngError> {
        self.check_snapshot(head_dim, q8_kv, fed)?;
        self.snapshot_shape(kv_heads, head_dim, q8_kv).bytes(fed)
    }

    /// Exports the delta-rule buffers and the first `fed` positions of every attention key/value
    /// plane into a self-contained host [`StateSnapshot`], independent of `self.rows` so it can be
    /// restored into any pooled session whose capacity is at least `fed`. Every part is read into
    /// one allocation, in the order [`SnapshotShape`] names.
    #[cfg(feature = "native-cuda")]
    pub(crate) fn export_cuda_snapshot(
        &self,
        stream: &crate::kernels::cuda::DeviceStream,
        kv_heads: usize,
        head_dim: usize,
        q8_kv: bool,
        fed: usize,
    ) -> Result<StateSnapshot, EngError> {
        self.check_snapshot(head_dim, q8_kv, fed)?;
        let shape = self.snapshot_shape(kv_heads, head_dim, q8_kv);
        let mut data = try_alloc_zeroed(shape.bytes(fed)?)?;
        let plane_len = snapshot_plane_bytes(fed, kv_heads, head_dim, q8_kv)?;
        let read_plane = |buf: &DefaultBuffer, out: &mut [u8]| -> Result<(), EngError> {
            if fed == 0 {
                return Ok(());
            }
            if q8_kv {
                let code_row = head_dim;
                let code_len = fed * code_row;
                let codes_total = kv_heads * code_len;
                let so = super::attend::plane_scales_offset(self.rows, kv_heads, head_dim);
                let scale_row = (head_dim / 32) * size_of::<u16>();
                let scale_len = fed * scale_row;
                for h in 0..kv_heads {
                    let c_dst = h * code_len;
                    buf.read_at(
                        stream,
                        h * self.rows * code_row,
                        &mut out[c_dst..c_dst + code_len],
                    )?;
                    let s_dst = codes_total + h * scale_len;
                    buf.read_at(
                        stream,
                        so + h * self.rows * scale_row,
                        &mut out[s_dst..s_dst + scale_len],
                    )?;
                }
            } else {
                buf.read_at(stream, 0, out)?;
            }
            Ok(())
        };
        let mut rest: &mut [u8] = &mut data;
        for buf in [&self.ring, &self.record].into_iter().flatten() {
            let out = take_front(&mut rest, buf.bytes())?;
            if !out.is_empty() {
                buf.read_at(stream, 0, out)?;
            }
        }
        for (k, v) in self.keys.iter().zip(&self.values) {
            read_plane(k, take_front(&mut rest, plane_len)?)?;
            if let Some(v) = v {
                read_plane(v, take_front(&mut rest, plane_len)?)?;
            }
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
        kv_heads: usize,
        head_dim: usize,
        q8_kv: bool,
        snap: &StateSnapshot,
    ) -> Result<(), EngError> {
        if snap.fed > self.rows {
            return Err(EngError::BadRequest(format!(
                "step state restore: snapshot fed {} exceeds session capacity {} rows",
                snap.fed, self.rows
            )));
        }
        self.check_snapshot(head_dim, q8_kv, snap.fed)?;
        if snap.shape != self.snapshot_shape(kv_heads, head_dim, q8_kv) {
            return Err(EngError::BadRequest(
                "step state restore: the snapshot's parts do not match the session's".into(),
            ));
        }
        let parts = snap.parts()?;

        let write_plane = |buf: &DefaultBuffer, src: &[u8]| -> Result<(), EngError> {
            if snap.fed == 0 {
                return Ok(());
            }
            if q8_kv {
                let code_row = head_dim;
                let code_len = snap.fed * code_row;
                let codes_total = kv_heads * code_len;
                let so = super::attend::plane_scales_offset(self.rows, kv_heads, head_dim);
                let scale_row = (head_dim / 32) * size_of::<u16>();
                let scale_len = snap.fed * scale_row;
                for h in 0..kv_heads {
                    let c_src = h * code_len;
                    buf.write_at_enqueue(
                        stream,
                        h * self.rows * code_row,
                        &src[c_src..c_src + code_len],
                    )?;
                    let s_src = codes_total + h * scale_len;
                    buf.write_at_enqueue(
                        stream,
                        so + h * self.rows * scale_row,
                        &src[s_src..s_src + scale_len],
                    )?;
                }
            } else {
                buf.write_at_enqueue(stream, 0, src)?;
            }
            Ok(())
        };

        let result = (|| -> Result<(), EngError> {
            for (dst, src) in [(&self.ring, parts.ring), (&self.record, parts.record)] {
                if let (Some(dst), Some(src)) = (dst, src)
                    && !src.is_empty()
                {
                    dst.write_at_enqueue(stream, 0, src)?;
                }
            }
            for ((k_dst, v_dst), (k_src, v_src)) in
                self.keys.iter().zip(&self.values).zip(&parts.planes)
            {
                write_plane(k_dst, k_src)?;
                if let (Some(vd), Some(vs)) = (v_dst, v_src) {
                    write_plane(vd, vs)?;
                }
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

/// What a [`StateSnapshot`] holds, in the order of its buffer: the delta-rule ring and the record
/// (when the state carries them, each whole), then for every attention visit the first `fed`
/// positions of its key plane and, when the visit keeps one apart, of its value plane. A plane of
/// `fed` positions is `fed * kv_heads * head_dim` f16 values cell-major, or for the int8 cache the
/// codes of every head (`fed * head_dim` each) followed by the f16 scales of every head (one per 32
/// values).
#[cfg(feature = "native-cuda")]
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct SnapshotShape {
    ring: Option<usize>,
    record: Option<usize>,
    /// One per attention visit: whether it keeps a value plane apart from its keys.
    values: Vec<bool>,
    kv_heads: usize,
    head_dim: usize,
    q8_kv: bool,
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
impl SnapshotShape {
    /// A shape of the given parts, for the tests of the code that lays snapshots out.
    #[cfg(test)]
    pub(crate) fn for_test(
        ring: Option<usize>,
        record: Option<usize>,
        values: Vec<bool>,
        kv_heads: usize,
        head_dim: usize,
        q8_kv: bool,
    ) -> Self {
        Self {
            ring,
            record,
            values,
            kv_heads,
            head_dim,
            q8_kv,
        }
    }

    /// The parts of a snapshot of `fed` positions, in the order its buffer holds them.
    pub(crate) fn parts(&self, fed: usize) -> Result<Vec<SnapshotPart>, EngError> {
        let plane = snapshot_plane_bytes(fed, self.kv_heads, self.head_dim, self.q8_kv)?;
        let mut parts = Vec::with_capacity(2 + 2 * self.values.len());
        let fixed = [(PartKind::Ring, self.ring), (PartKind::Record, self.record)];
        for (kind, bytes) in fixed {
            if let Some(bytes) = bytes {
                parts.push(SnapshotPart { kind, bytes });
            }
        }
        for &has_values in &self.values {
            parts.push(SnapshotPart {
                kind: PartKind::Keys,
                bytes: plane,
            });
            if has_values {
                parts.push(SnapshotPart {
                    kind: PartKind::Values,
                    bytes: plane,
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
        let visits: String = self
            .values
            .iter()
            .map(|&has_values| if has_values { 'b' } else { 'k' })
            .collect();
        let planes = if self.q8_kv {
            "int8 codes of every head then f16 scales per 32 values"
        } else {
            "f16 cell-major"
        };
        format!(
            "ring {:?} B; record {:?} B; attention visits {visits} (b keys and values, k keys only); {} kv heads of {} values, {planes}",
            self.ring, self.record, self.kv_heads, self.head_dim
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
    /// [`SnapshotShape`]'s exact buffer layout so export and import walk identical byte ranges.
    #[cfg(feature = "native-cuda")]
    fn collect_snapshot_spans<'a>(
        &'a self,
        kv_heads: usize,
        head_dim: usize,
        q8_kv: bool,
        fed: usize,
    ) -> Result<Vec<SnapshotSpan<'a>>, EngError> {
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
        let plane_len = snapshot_plane_bytes(fed, kv_heads, head_dim, q8_kv)?;
        let mut push_plane = |buf: &'a DefaultBuffer| {
            if fed == 0 {
                return;
            }
            if q8_kv {
                let code_row = head_dim;
                let code_len = fed * code_row;
                let codes_total = kv_heads * code_len;
                let so = super::attend::plane_scales_offset(self.rows, kv_heads, head_dim);
                let scale_row = (head_dim / 32) * size_of::<u16>();
                let scale_len = fed * scale_row;
                for h in 0..kv_heads {
                    spans.push(SnapshotSpan {
                        buf,
                        dev_off: h * self.rows * code_row,
                        host_off: host_off + h * code_len,
                        len: code_len,
                    });
                    spans.push(SnapshotSpan {
                        buf,
                        dev_off: so + h * self.rows * scale_row,
                        host_off: host_off + codes_total + h * scale_len,
                        len: scale_len,
                    });
                }
            } else {
                spans.push(SnapshotSpan {
                    buf,
                    dev_off: 0,
                    host_off,
                    len: plane_len,
                });
            }
            host_off += plane_len;
        };
        for (k, v) in self.keys.iter().zip(&self.values) {
            push_plane(k);
            if let Some(v) = v {
                push_plane(v);
            }
        }
        Ok(spans)
    }

    /// Exports this CUDA [`State`] into a host [`StateSnapshot`] using double-buffered page-locked
    /// async D2H staging (`ctx.copy_to_pinned` + per-chunk [`DeviceEvent`]), eliminating per-slice
    /// synchronous pageable readbacks while keeping pinned host RAM strictly bounded.
    #[cfg(feature = "native-cuda")]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn export_cuda_snapshot_staged(
        &self,
        ctx: &crate::kernels::cuda::CudaContext,
        stream: &crate::kernels::cuda::DeviceStream,
        stage: &mut SnapshotStage,
        kv_heads: usize,
        head_dim: usize,
        q8_kv: bool,
        fed: usize,
    ) -> Result<StateSnapshot, EngError> {
        self.check_snapshot(head_dim, q8_kv, fed)?;
        let shape = self.snapshot_shape(kv_heads, head_dim, q8_kv);
        let total_bytes = shape.bytes(fed)?;
        let mut data = try_alloc_zeroed(total_bytes)?;
        let spans = self.collect_snapshot_spans(kv_heads, head_dim, q8_kv, fed)?;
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
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn import_cuda_snapshot_staged(
        &self,
        ctx: &crate::kernels::cuda::CudaContext,
        stream: &crate::kernels::cuda::DeviceStream,
        stage: &mut SnapshotStage,
        kv_heads: usize,
        head_dim: usize,
        q8_kv: bool,
        snap: &StateSnapshot,
    ) -> Result<(), EngError> {
        if snap.fed > self.rows {
            return Err(EngError::BadRequest(format!(
                "step state restore: snapshot fed {} exceeds session capacity {} rows",
                snap.fed, self.rows
            )));
        }
        self.check_snapshot(head_dim, q8_kv, snap.fed)?;
        let expected_shape = self.snapshot_shape(kv_heads, head_dim, q8_kv);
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
        let spans = self.collect_snapshot_spans(kv_heads, head_dim, q8_kv, snap.fed)?;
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
        kv_heads: usize,
        head_dim: usize,
        q8_kv: bool,
        snap: &StateSnapshot,
    ) -> Result<AsyncSnapshotImport, EngError> {
        if snap.fed > self.rows {
            return Err(EngError::BadRequest(format!(
                "step state restore: snapshot fed {} exceeds session capacity {} rows",
                snap.fed, self.rows
            )));
        }
        self.check_snapshot(head_dim, q8_kv, snap.fed)?;
        let expected_shape = self.snapshot_shape(kv_heads, head_dim, q8_kv);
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
        let plane_len = snapshot_plane_bytes(snap.fed, kv_heads, head_dim, q8_kv)?;
        let mut push_plane = |target: SpanTarget| {
            if snap.fed == 0 {
                return;
            }
            if q8_kv {
                let code_row = head_dim;
                let code_len = snap.fed * code_row;
                let codes_total = kv_heads * code_len;
                let so = super::attend::plane_scales_offset(self.rows, kv_heads, head_dim);
                let scale_row = (head_dim / 32) * size_of::<u16>();
                let scale_len = snap.fed * scale_row;
                for h in 0..kv_heads {
                    spans.push(OwnedSnapshotSpan {
                        target,
                        dev_off: h * self.rows * code_row,
                        host_off: host_off + h * code_len,
                        len: code_len,
                    });
                    spans.push(OwnedSnapshotSpan {
                        target,
                        dev_off: so + h * self.rows * scale_row,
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
        };
        for (visit, (_, v)) in self.keys.iter().zip(&self.values).enumerate() {
            push_plane(SpanTarget::Key(visit));
            if v.is_some() {
                push_plane(SpanTarget::Value(visit));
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

/// The parts of a [`StateSnapshot`]'s buffer.
#[cfg(feature = "native-cuda")]
struct SnapshotParts<'a> {
    ring: Option<&'a [u8]>,
    record: Option<&'a [u8]>,
    planes: Vec<(&'a [u8], Option<&'a [u8]>)>,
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

    /// The buffer cut into its parts.
    fn parts(&self) -> Result<SnapshotParts<'_>, EngError> {
        let shape = &self.shape;
        let plane = snapshot_plane_bytes(self.fed, shape.kv_heads, shape.head_dim, shape.q8_kv)?;
        let mut rest: &[u8] = &self.data;
        let ring = shape
            .ring
            .map(|len| split_front(&mut rest, len))
            .transpose()?;
        let record = shape
            .record
            .map(|len| split_front(&mut rest, len))
            .transpose()?;
        let mut planes = Vec::with_capacity(shape.values.len());
        for &has_values in &shape.values {
            let keys = split_front(&mut rest, plane)?;
            let values = has_values
                .then(|| split_front(&mut rest, plane))
                .transpose()?;
            planes.push((keys, values));
        }
        if !rest.is_empty() {
            return Err(EngError::BadRequest(
                "step state snapshot: the buffer is longer than its parts".into(),
            ));
        }
        Ok(SnapshotParts {
            ring,
            record,
            planes,
        })
    }
}

/// The first `len` bytes of `rest`, which then starts after them.
#[cfg(feature = "native-cuda")]
fn take_front<'a>(rest: &mut &'a mut [u8], len: usize) -> Result<&'a mut [u8], EngError> {
    if len > rest.len() {
        return Err(EngError::BadRequest(
            "step state snapshot: a part runs past the buffer".into(),
        ));
    }
    let (front, back) = std::mem::take(rest).split_at_mut(len);
    *rest = back;
    Ok(front)
}

/// [`take_front`] of a buffer that is only read.
#[cfg(feature = "native-cuda")]
fn split_front<'a>(rest: &mut &'a [u8], len: usize) -> Result<&'a [u8], EngError> {
    if len > rest.len() {
        return Err(EngError::BadRequest(
            "step state snapshot: a part runs past the buffer".into(),
        ));
    }
    let (front, back) = std::mem::take(rest).split_at(len);
    *rest = back;
    Ok(front)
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
fn snapshot_plane_bytes(
    fed: usize,
    kv_heads: usize,
    head_dim: usize,
    q8_kv: bool,
) -> Result<usize, EngError> {
    if fed == 0 {
        return Ok(0);
    }
    let overflow = || EngError::MemoryPlan("step state snapshot plane size overflows".into());
    if q8_kv {
        let row_bytes = head_dim
            .checked_add((head_dim / 32) * size_of::<u16>())
            .ok_or_else(overflow)?;
        kv_heads
            .checked_mul(fed)
            .and_then(|n| n.checked_mul(row_bytes))
            .ok_or_else(overflow)
    } else {
        fed.checked_mul(kv_heads)
            .and_then(|n| n.checked_mul(head_dim))
            .and_then(|n| n.checked_mul(size_of::<u16>()))
            .ok_or_else(overflow)
    }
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
    fn from_layout_matches_new_and_layout_byte_totals() {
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
            let _ = State::from_layout(&from_layout_count, &layout).unwrap();

            let slots = layout.to_slots().unwrap();
            let from_slots_count = Count::default();
            let _ = State::new(&from_slots_count, slots).unwrap();

            assert_eq!(from_layout_count.total(), from_slots_count.total());
            let expected = layout.recurrent_exact_bytes() as u64
                + 2 * (slots.attend as u64) * (slots.plane as u64);
            assert_eq!(from_layout_count.total(), expected);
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
        assert!(matches!(layout.to_slots(), Err(EngError::BadRequest(_))));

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
        assert!(matches!(layout.to_slots(), Err(EngError::BadRequest(_))));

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
        assert!(matches!(layout.to_slots(), Err(EngError::BadRequest(_))));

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
    fn grow_cuda_preserves_q8_and_f16_planes_and_delta_state() {
        let ctx = crate::kernels::cuda::CudaContext::new().expect("cuda ctx");
        let stream = ctx.stream().expect("stream");
        let (kv_heads, head_dim) = (2usize, 64usize);
        let (old_rows, new_rows, fed) = (8usize, 24usize, 5usize);
        for q8_kv in [false, true] {
            let old_plane =
                crate::family::step::attend::plane_bytes(old_rows, kv_heads, head_dim, q8_kv);
            let new_plane =
                crate::family::step::attend::plane_bytes(new_rows, kv_heads, head_dim, q8_kv);
            let old_slots = Slots {
                delta: 1,
                ring: 16,
                record: 32,
                attend: 1,
                plane: old_plane,
                rows: old_rows,
            };
            let new_slots = Slots {
                plane: new_plane,
                rows: new_rows,
                ..old_slots
            };
            let state = State::new(
                &crate::family::step::scratch::Zeroed(crate::family::step::scratch::OnDevice(&ctx)),
                old_slots,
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
            let k_src: Vec<u8> = (0..old_plane).map(|i| ((i * 13 + 1) & 0xff) as u8).collect();
            let v_src: Vec<u8> = (0..old_plane).map(|i| ((i * 17 + 2) & 0xff) as u8).collect();
            let cache = state.cache(0).expect("cache");
            cache.k.write_at_enqueue(&stream, 0, &k_src).expect("write k");
            cache.v.write_at_enqueue(&stream, 0, &v_src).expect("write v");

            let grown = state
                .grow_cuda(&ctx, &stream, new_slots, kv_heads, head_dim, q8_kv, fed)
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
                        got_k[h * new_rows * head_dim + fed * head_dim..(h + 1) * new_rows * head_dim]
                            .iter()
                            .all(|&b| b == 0)
                    );
                    assert_eq!(
                        &got_k[new_so + h * new_rows * srow..new_so + h * new_rows * srow + fed * srow],
                        &k_src[old_so + h * old_rows * srow..old_so + h * old_rows * srow + fed * srow]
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
        let (src_rows, fed) = (16usize, 5usize);
        for q8_kv in [false, true] {
            let src_plane =
                crate::family::step::attend::plane_bytes(src_rows, kv_heads, head_dim, q8_kv);
            let src_slots = Slots {
                delta: 2,
                ring: 16,
                record: 32,
                attend: 2,
                plane: src_plane,
                rows: src_rows,
            };
            let src = State::new(
                &crate::family::step::scratch::Zeroed(crate::family::step::scratch::OnDevice(&ctx)),
                src_slots,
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
                cache.k.write_at_enqueue(&stream, 0, &k_src).expect("write k");
                cache.v.write_at_enqueue(&stream, 0, &v_src).expect("write v");
                k_srcs.push(k_src);
                v_srcs.push(v_src);
            }

            let expected_bytes = src
                .snapshot_bytes(kv_heads, head_dim, q8_kv, fed)
                .expect("snapshot_bytes");
            let snap = src
                .export_cuda_snapshot(&stream, kv_heads, head_dim, q8_kv, fed)
                .expect("export_cuda_snapshot");
            assert_eq!(snap.fed(), fed);
            assert_eq!(snap.payload_bytes(), expected_bytes as u64);

            // Restore into both a larger (24) and smaller (8) target capacity.
            for dst_rows in [24usize, 8usize] {
                let dst_plane =
                    crate::family::step::attend::plane_bytes(dst_rows, kv_heads, head_dim, q8_kv);
                let dst_slots = Slots {
                    plane: dst_plane,
                    rows: dst_rows,
                    ..src_slots
                };
                let dst = State::new(
                    &crate::family::step::scratch::Zeroed(crate::family::step::scratch::OnDevice(
                        &ctx,
                    )),
                    dst_slots,
                )
                .expect("alloc dst");
                dst.import_cuda_snapshot(&stream, kv_heads, head_dim, q8_kv, &snap)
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

            // Capacity below `fed` and mismatched `q8_kv` must be rejected cleanly.
            let tiny_plane =
                crate::family::step::attend::plane_bytes(4, kv_heads, head_dim, q8_kv);
            let tiny = State::new(
                &crate::family::step::scratch::Zeroed(crate::family::step::scratch::OnDevice(&ctx)),
                Slots {
                    plane: tiny_plane,
                    rows: 4,
                    ..src_slots
                },
            )
            .expect("alloc tiny");
            assert!(tiny
                .import_cuda_snapshot(&stream, kv_heads, head_dim, q8_kv, &snap)
                .is_err());
            assert!(src
                .import_cuda_snapshot(&stream, kv_heads, head_dim, !q8_kv, &snap)
                .is_err());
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
        let src_rows = 16usize;
        let fed = 11usize;

        for q8_kv in [true, false] {
            let src_plane =
                crate::family::step::attend::plane_bytes(src_rows, kv_heads, head_dim, q8_kv);
            let slots = Slots {
                delta: 2,
                ring: 128,
                record: 2_048,
                attend: 2,
                plane: src_plane,
                rows: src_rows,
            };
            let src = State::new(
                &crate::family::step::scratch::Zeroed(crate::family::step::scratch::OnDevice(&ctx)),
                slots,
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
            for v in 0..slots.attend {
                let cache = src.cache(v).expect("cache");
                let k_src: Vec<u8> = (0..src_plane)
                    .map(|i| ((i * 19 + v * 37 + 5) & 0xff) as u8)
                    .collect();
                let v_src: Vec<u8> = (0..src_plane)
                    .map(|i| ((i * 23 + v * 41 + 9) & 0xff) as u8)
                    .collect();
                cache.k.write_at_enqueue(&stream, 0, &k_src).expect("write k");
                cache.v.write_at_enqueue(&stream, 0, &v_src).expect("write v");
            }

            let pageable_snap = src
                .export_cuda_snapshot(&stream, kv_heads, head_dim, q8_kv, fed)
                .expect("pageable export");
            let staged_snap = src
                .export_cuda_snapshot_staged(&ctx, &stream, &mut stage, kv_heads, head_dim, q8_kv, fed)
                .expect("staged export");
            assert_eq!(
                staged_snap.buffer(),
                pageable_snap.buffer(),
                "staged export must be bit-exact with pageable export (q8_kv={q8_kv})"
            );

            let dst_rows = 24usize;
            let dst_plane =
                crate::family::step::attend::plane_bytes(dst_rows, kv_heads, head_dim, q8_kv);
            let dst = State::new(
                &crate::family::step::scratch::Zeroed(crate::family::step::scratch::OnDevice(&ctx)),
                Slots {
                    plane: dst_plane,
                    rows: dst_rows,
                    ..slots
                },
            )
            .expect("alloc dst");
            dst.import_cuda_snapshot_staged(
                &ctx,
                &stream,
                &mut stage,
                kv_heads,
                head_dim,
                q8_kv,
                &staged_snap,
            )
            .expect("staged import");

            // Re-export from dst via pageable path and assert 100% bit-exact match.
            let roundtripped = dst
                .export_cuda_snapshot(&stream, kv_heads, head_dim, q8_kv, fed)
                .expect("re-export dst");
            assert_eq!(
                roundtripped.buffer(),
                pageable_snap.buffer(),
                "staged import->export roundtrip must be bit-exact (q8_kv={q8_kv})"
            );

            // Verify refusal on capacity mismatch leaves stage clean (no pending transfers).
            let tiny_plane =
                crate::family::step::attend::plane_bytes(4, kv_heads, head_dim, q8_kv);
            let tiny = State::new(
                &crate::family::step::scratch::Zeroed(crate::family::step::scratch::OnDevice(&ctx)),
                Slots {
                    plane: tiny_plane,
                    rows: 4,
                    ..slots
                },
            )
            .expect("alloc tiny");
            assert!(
                tiny.import_cuda_snapshot_staged(
                    &ctx,
                    &stream,
                    &mut stage,
                    kv_heads,
                    head_dim,
                    q8_kv,
                    &staged_snap,
                )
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

        for q8_kv in [true, false] {
            let plane = crate::family::step::attend::plane_bytes(rows, kv_heads, head_dim, q8_kv);
            let slots = Slots {
                delta: 2,
                ring: 128,
                record: 2_048,
                attend: 2,
                plane,
                rows,
            };
            let src = State::new(
                &crate::family::step::scratch::Zeroed(crate::family::step::scratch::OnDevice(&ctx)),
                slots,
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
                .export_cuda_snapshot(&compute_stream, kv_heads, head_dim, q8_kv, fed)
                .expect("export ref");

            // 1. Incremental non-blocking copy_stream upload (max 1 chunk per tick) + event handoff.
            let dst = State::new(
                &crate::family::step::scratch::Zeroed(crate::family::step::scratch::OnDevice(&ctx)),
                slots,
            )
            .expect("alloc dst");
            let mut imp = dst
                .begin_cuda_snapshot_import_async(kv_heads, head_dim, q8_kv, &snap)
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
                .export_cuda_snapshot(&compute_stream, kv_heads, head_dim, q8_kv, fed)
                .expect("re-export");
            assert_eq!(
                got.buffer(),
                snap.buffer(),
                "async copy-stream import must be bit-exact (q8_kv={q8_kv})"
            );
            assert!(!stage.slots[0].is_pending());
            assert!(!stage.slots[1].is_pending());

            // 2. Mid-transfer cancellation/abort must leave stage idle and state zeroed.
            let aborted = State::new(
                &crate::family::step::scratch::Zeroed(crate::family::step::scratch::OnDevice(&ctx)),
                slots,
            )
            .expect("alloc aborted");
            let mut imp2 = aborted
                .begin_cuda_snapshot_import_async(kv_heads, head_dim, q8_kv, &snap)
                .expect("begin async import 2");
            let done_early = imp2
                .step(&aborted, &ctx, &copy_stream, &mut stage, 1, false)
                .expect("step 1");
            assert!(!done_early, "single 4 KiB chunk should not finish snapshot");
            imp2.abort(&aborted, &copy_stream, &compute_stream, &handoff, &mut stage);
            assert!(!stage.slots[0].is_pending());
            assert!(!stage.slots[1].is_pending());
            let after_abort = aborted
                .export_cuda_snapshot(&compute_stream, kv_heads, head_dim, q8_kv, fed)
                .expect("export aborted");
            assert!(
                after_abort.buffer().iter().all(|&b| b == 0),
                "aborted state must be fully reset to zero (q8_kv={q8_kv})"
            );
        }
    }
}
