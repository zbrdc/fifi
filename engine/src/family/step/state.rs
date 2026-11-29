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

    /// The buffer of every ring and the buffer of every record.
    #[cfg(test)]
    pub(crate) fn delta_buffers(&self) -> Result<(&DefaultBuffer, &DefaultBuffer), EngError> {
        match (&self.ring, &self.record) {
            (Some(rings), Some(records)) => Ok((rings, records)),
            _ => Err(Self::missing("delta-rule state")),
        }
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
}
