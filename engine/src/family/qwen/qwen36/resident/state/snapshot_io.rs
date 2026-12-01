//! A resident snapshot as bytes, for the disk tier: one object per layer, in model order.
//!
//! A DeltaNet layer is its recurrent state then its convolution ring, both F32. An attention
//! layer is its cache tensors in the order `KvCache::tensors` lists them (keys then values; in the
//! 8-bit form codes, scales, biases of each side), each cut to the valid positions: for every key
//! value head the first `len` rows. The capacity slack is not written; a snapshot read back gets
//! a capacity of the next growth quantum and zeroed slack, exactly what a state that had grown
//! to `len` holds.

use super::super::{
    attn::{KvBuffers, KvCache, Q8Tensor},
    kv_plan::next_capacity,
    ops::{dim, short_import},
    prefix_pages::{Page, allowance_pages},
    weights::{RMixer, ResidentWeights},
};
use super::{
    BUFFER_GENERATION, LayerState, ResidentSnapshot, ResidentState, fixed_bytes, kv_bytes,
};
use crate::{
    EngError,
    family::{
        kv_disk::{cut_rows, pad_rows},
        kv_format::KvRowShape,
        qwen::qwen36::settings::{Activation, KvDtype, Q8_GROUP},
        step::{
            layout::{PositionEncoding, RecurrentKind, StepStateLayout},
            snapshot::{SnapshotShape, StateSnapshot},
        },
    },
    kernels::MlxKernels,
    sched::SessionBudget,
    tensor::{Dtype, ExecutionTensor, Tensor},
};
use std::{
    cell::RefCell,
    rc::{Rc, Weak},
    sync::atomic::Ordering,
};

/// Builds the canonical [`StepStateLayout`] for a Qwen3.6 MLX model at `rows` logical positions.
///
/// Maps DeltaNet visits to [`RecurrentKind::DeltaNet`] slots, attention visits to the active
/// [`KvDtype`] + [`Activation`] [`crate::family::kv_format::KvFormat`], and binds the model's
/// rotary parameters into [`PositionEncoding`].
pub(in crate::family::qwen::qwen36::resident) fn step_state_layout(
    weights: &ResidentWeights,
    rows: usize,
) -> Result<StepStateLayout, EngError> {
    let activation = Activation::of_dtype(weights.consts.act).ok_or_else(|| EngError::Backend {
        operation: "qwen36",
        message: "the decoder holds no known activation dtype".into(),
    })?;
    let d = &weights.shape.delta;
    let a = &weights.shape.attn;
    let delta_layers = weights
        .layers
        .iter()
        .filter(|layer| matches!(layer.mixer, RMixer::Delta(_)))
        .count();
    let attn_layers = weights.layers.len() - delta_layers;
    let mut builder = StepStateLayout::builder(rows).position_encoding(PositionEncoding::rotary(
        a.rotary_dim,
        a.theta,
        1.0,
        0,
        [0, 0, 0],
        None,
    ));
    if delta_layers > 0 {
        let ring_floats = d
            .conv_dim()
            .checked_mul(d.conv_kernel.saturating_sub(1))
            .ok_or_else(|| EngError::MemoryPlan("q36 delta ring floats overflow".into()))?;
        let record_floats = d
            .value_heads
            .checked_mul(d.value_dim)
            .and_then(|v| v.checked_mul(d.key_dim))
            .ok_or_else(|| EngError::MemoryPlan("q36 delta record floats overflow".into()))?;
        builder = builder.recurrent_with_kind(
            RecurrentKind::DeltaNet,
            delta_layers,
            ring_floats,
            record_floats,
        );
    }
    if attn_layers > 0 {
        let row_shape = KvRowShape {
            heads_kv: u64::try_from(a.heads_kv)
                .map_err(|_| EngError::MemoryPlan("q36 kv heads overflow".into()))?,
            head_dim: u64::try_from(a.head_dim)
                .map_err(|_| EngError::MemoryPlan("q36 head dim overflow".into()))?,
        };
        builder =
            builder.attention_uniform(attn_layers, weights.kv.format(activation), row_shape, None);
    }
    builder.finalize()
}

/// Derives the canonical [`SnapshotShape`] for a Qwen3.6 MLX model from [`step_state_layout`].
pub(in crate::family::qwen::qwen36::resident) fn canonical_snapshot_shape(
    weights: &ResidentWeights,
) -> Result<SnapshotShape, EngError> {
    let layout = step_state_layout(weights, 1)?;
    SnapshotShape::from_layout(&layout, 0)
}

/// Losslessly converts a verified legacy `qwen36.resident-state.v1` contiguous payload
/// (`[per-layer Delta(rec, ring) or Attn(K, V)]`) into a canonical `step-state-v2`
/// [`StateSnapshot`] (`[all Delta rings, all Delta records, per-Attn-visit (K, V)]`) without any
/// device round-trip. Fails closed on any byte-length mismatch.
#[cfg_attr(
    not(test),
    allow(dead_code, reason = "validated v1-to-v2 byte migration converter")
)]
pub(in crate::family::qwen::qwen36::resident) fn v1_payload_to_canonical_snapshot(
    weights: &ResidentWeights,
    positions: usize,
    v1_payload: &[u8],
) -> Result<StateSnapshot, EngError> {
    let sizes = object_bytes(weights, positions)?;
    let expected_total: usize = sizes.iter().sum();
    if v1_payload.len() != expected_total {
        return Err(EngError::BadRequest(format!(
            "q36 v1 migration: payload holds {} B, expected {expected_total} B for {positions} positions",
            v1_payload.len()
        )));
    }
    let layout = step_state_layout(weights, positions)?;
    let rec_bytes = layout.recurrent().record_slot_bytes;
    let ring_bytes = layout.recurrent().ring_slot_bytes;
    let mut rings: Vec<&[u8]> = Vec::with_capacity(layout.recurrent().slots);
    let mut records: Vec<&[u8]> = Vec::with_capacity(layout.recurrent().slots);
    let mut attn: Vec<&[u8]> = Vec::with_capacity(layout.attention().len());

    let mut cursor = 0usize;
    for (layer, &obj_len) in weights.layers.iter().zip(&sizes) {
        let slice = &v1_payload[cursor..cursor + obj_len];
        cursor += obj_len;
        match layer.mixer {
            RMixer::Delta(_) => {
                if obj_len != rec_bytes + ring_bytes {
                    return Err(EngError::BadRequest(
                        "q36 v1 migration: DeltaNet object size mismatch".into(),
                    ));
                }
                records.push(&slice[..rec_bytes]);
                rings.push(&slice[rec_bytes..]);
            }
            RMixer::Attn(_) => attn.push(slice),
        }
    }

    let shape = canonical_snapshot_shape(weights)?;
    let total = shape.bytes(positions)?;
    let mut out = Vec::new();
    out.try_reserve_exact(total).map_err(|_| {
        EngError::MemoryPlan(format!(
            "q36 v1 migration: {total} B do not fit in host memory"
        ))
    })?;
    for ring in rings {
        out.extend_from_slice(ring);
    }
    for rec in records {
        out.extend_from_slice(rec);
    }
    for kv in attn {
        out.extend_from_slice(kv);
    }
    StateSnapshot::from_parts(shape, positions, out)
}

/// The width and element type of each tensor of one attention layer's cache, in the order
/// `KvCache::tensors` lists them.
fn kv_parts(weights: &ResidentWeights) -> Result<Vec<(u32, Dtype)>, EngError> {
    let width = dim(weights.shape.attn.head_dim)?;
    let act = weights.consts.act;
    Ok(match weights.kv {
        KvDtype::F32 => vec![(width, Dtype::F32); 2],
        KvDtype::Bf16 => vec![(width, Dtype::Bf16); 2],
        KvDtype::Q8 => {
            let side = [
                (width / 4, Dtype::U32),
                (width / Q8_GROUP, act),
                (width / Q8_GROUP, act),
            ];
            side.into_iter().chain(side).collect()
        }
    })
}

/// The bytes of the DeltaNet state and ring of one layer, derived from [`step_state_layout`].
fn delta_bytes(weights: &ResidentWeights) -> Result<usize, EngError> {
    let layout = step_state_layout(weights, 1)?;
    let rec = layout.recurrent();
    rec.record_slot_bytes
        .checked_add(rec.ring_slot_bytes)
        .ok_or_else(|| EngError::MemoryPlan("q36 delta slot bytes overflow".into()))
}

/// The bytes of each layer's object for a snapshot of `positions`, in model order, derived from
/// canonical [`step_state_layout`].
pub(in crate::family::qwen::qwen36::resident) fn object_bytes(
    weights: &ResidentWeights,
    positions: usize,
) -> Result<Vec<usize>, EngError> {
    let layout = step_state_layout(weights, positions)?;
    let rec = layout.recurrent();
    let delta = rec
        .record_slot_bytes
        .checked_add(rec.ring_slot_bytes)
        .ok_or_else(|| EngError::MemoryPlan("q36 delta slot bytes overflow".into()))?;
    let mut attn_visits = layout.attention().iter();
    let mut out = Vec::with_capacity(weights.layers.len());
    for layer in &weights.layers {
        match layer.mixer {
            RMixer::Delta(_) => out.push(delta),
            RMixer::Attn(_) => {
                let visit = attn_visits.next().ok_or_else(|| {
                    EngError::BadRequest("q36 layout missing attention visit".into())
                })?;
                out.push(visit.exact_layer_bytes);
            }
        }
    }
    Ok(out)
}

/// The host copy of one snapshot: its objects back to back in one buffer, read from the device
/// when the disk tier asks for it. The snapshot keeps no strong hold: the copy lives while a
/// queued write holds it, and its memory is back when the write ends.
#[derive(Default)]
pub(in crate::family::qwen::qwen36::resident) struct HostCopy(RefCell<Weak<Vec<u8>>>);

impl HostCopy {
    pub(in crate::family::qwen::qwen36::resident) fn get(&self) -> Option<Rc<Vec<u8>>> {
        self.0.borrow().upgrade()
    }

    fn set(&self, bytes: Vec<u8>) -> Rc<Vec<u8>> {
        self.set_rc(Rc::new(bytes))
    }

    fn set_rc(&self, bytes: Rc<Vec<u8>>) -> Rc<Vec<u8>> {
        *self.0.borrow_mut() = Rc::downgrade(&bytes);
        bytes
    }
}

fn tensor_bytes(kernels: &mut MlxKernels, tensor: &ExecutionTensor) -> Result<Tensor, EngError> {
    kernels.readback(tensor)
}

fn host(tensor: &Tensor) -> Result<&[u8], EngError> {
    tensor.host_bytes().ok_or_else(|| EngError::Backend {
        operation: "snapshot read-back",
        message: "the read-back tensor holds no host bytes".into(),
    })
}

impl ResidentSnapshot {
    /// The snapshot's canonical `StateSnapshot` host copy: the one a queued write already holds,
    /// or one exported on demand via [`Self::to_canonical_snapshot`]. Keeps only a weak handle so
    /// host memory is released as soon as the disk writer finishes streaming.
    pub(in crate::family::qwen::qwen36::resident) fn make_canonical_host_copy(
        &self,
        kernels: &mut MlxKernels,
        weights: &ResidentWeights,
    ) -> Result<Rc<Vec<u8>>, EngError> {
        if let Some(held) = self.host.get() {
            return Ok(held);
        }
        let snapshot = self.to_canonical_snapshot(kernels, weights)?;
        Ok(self.host.set_rc(snapshot.hold()))
    }

    /// The snapshot's host copy: the one a queued write already holds, or one read back from the
    /// device now into a single buffer sized by the layout the weights give a snapshot of this
    /// length. Reads every array back, so it synchronizes.
    pub(in crate::family::qwen::qwen36::resident) fn make_host_copy(
        &self,
        kernels: &mut MlxKernels,
        weights: &ResidentWeights,
    ) -> Result<Rc<Vec<u8>>, EngError> {
        if let Some(held) = self.host.get() {
            return Ok(held);
        }
        let sizes = object_bytes(weights, self.pos as usize)?;
        let total: usize = sizes.iter().sum();
        let mut bytes = Vec::new();
        bytes.try_reserve_exact(total).map_err(|_| {
            EngError::MemoryPlan(format!(
                "{total} B of a snapshot copy do not fit in host memory"
            ))
        })?;
        self.append_objects(kernels, &mut bytes)?;
        if bytes.len() != total {
            return Err(EngError::BadRequest(
                "a snapshot read back does not match the model layout".into(),
            ));
        }
        Ok(self.host.set(bytes))
    }

    /// The host copy a write holds, if there is one.
    pub(in crate::family::qwen::qwen36::resident) fn host_copy(&self) -> &HostCopy {
        &self.host
    }

    /// Exports this device-authoritative MLX snapshot into a canonical [`StateSnapshot`] ordered
    /// by [`SnapshotShape`] (`[all DeltaNet rings, all DeltaNet records, per-visit K/V planes]`).
    /// Reads arrays back on demand without retaining a permanent duplicate host copy.
    pub(in crate::family::qwen::qwen36::resident) fn to_canonical_snapshot(
        &self,
        kernels: &mut MlxKernels,
        weights: &ResidentWeights,
    ) -> Result<StateSnapshot, EngError> {
        let shape = canonical_snapshot_shape(weights)?;
        let fed = self.pos as usize;
        let total = shape.bytes(fed)?;
        let mut data = Vec::new();
        data.try_reserve_exact(total).map_err(|_| {
            EngError::MemoryPlan(format!(
                "{total} B of canonical Q36 snapshot do not fit in host memory"
            ))
        })?;
        // 1. All DeltaNet conv rings in layer order.
        for layer in &self.layers {
            if let LayerState::Delta { ring, .. } = layer {
                let read = tensor_bytes(kernels, ring)?;
                if read.dtype() != Dtype::F32 {
                    return Err(EngError::BadRequest(
                        "a DeltaNet conv ring array is not F32".into(),
                    ));
                }
                data.extend_from_slice(host(&read)?);
            }
        }
        // 2. All DeltaNet recurrent state records in layer order.
        for layer in &self.layers {
            if let LayerState::Delta { rec, .. } = layer {
                let read = tensor_bytes(kernels, rec)?;
                if read.dtype() != Dtype::F32 {
                    return Err(EngError::BadRequest(
                        "a DeltaNet state record array is not F32".into(),
                    ));
                }
                data.extend_from_slice(host(&read)?);
            }
        }
        // 3. Each attention visit's K then V planes cut to `0..fed`.
        for layer in &self.layers {
            if let LayerState::Attn(cache) = layer {
                if cache.len != fed {
                    return Err(EngError::BadRequest(
                        "attention cache length differs from snapshot position".into(),
                    ));
                }
                if fed == 0 {
                    continue;
                }
                for tensor in cache.tensors() {
                    let read = tensor_bytes(kernels, tensor)?;
                    let &[_, heads, cap, width] = read.shape() else {
                        return Err(EngError::BadRequest(
                            "an attention cache tensor is not [1, heads, cap, width]".into(),
                        ));
                    };
                    cut_rows(
                        &mut data,
                        host(&read)?,
                        heads as usize,
                        cap as usize,
                        cache.len,
                        width as usize * read.dtype().byte_width() as usize,
                    )?;
                }
            }
        }
        StateSnapshot::from_parts(shape, fed, data)
    }

    /// Appends the snapshot's layers to `out`, one object per layer in model order. Reads every
    /// array back, so it synchronizes.
    fn append_objects(&self, kernels: &mut MlxKernels, out: &mut Vec<u8>) -> Result<(), EngError> {
        for layer in &self.layers {
            match layer {
                LayerState::Delta { rec, ring } => {
                    for tensor in [rec, ring] {
                        let read = tensor_bytes(kernels, tensor)?;
                        if read.dtype() != Dtype::F32 {
                            return Err(EngError::BadRequest(
                                "a DeltaNet state array is not F32".into(),
                            ));
                        }
                        out.extend_from_slice(host(&read)?);
                    }
                }
                LayerState::Attn(cache) => {
                    for tensor in cache.tensors() {
                        let read = tensor_bytes(kernels, tensor)?;
                        let &[_, heads, cap, width] = read.shape() else {
                            return Err(EngError::BadRequest(
                                "an attention cache tensor is not [1, heads, cap, width]".into(),
                            ));
                        };
                        cut_rows(
                            out,
                            host(&read)?,
                            heads as usize,
                            cap as usize,
                            cache.len,
                            width as usize * read.dtype().byte_width() as usize,
                        )?;
                    }
                }
            }
        }
        Ok(())
    }
}

/// What a snapshot read back from disk needs of the live state it will restore into: how its
/// attention caches grow and what a position charges.
#[derive(Clone, Copy)]
pub(crate) struct LoadShape {
    kv_step: usize,
    kv_ceiling: usize,
    kv_growth_per_layer: u64,
}

impl ResidentState {
    /// The growth rules of this state, for a snapshot read back to match them.
    pub(in crate::family::qwen::qwen36::resident) fn load_shape(&self) -> LoadShape {
        LoadShape {
            kv_step: self.kv_step,
            kv_ceiling: self.kv_ceiling,
            kv_growth_per_layer: self.kv_growth_per_layer,
        }
    }
}

impl LoadShape {
    /// What `snapshot_from_objects` charges the session budget for a snapshot of `positions`
    /// (the fixed DeltaNet bytes, the page-table allowance and the cache bytes), derived from
    /// canonical [`step_state_layout`].
    pub(in crate::family::qwen::qwen36::resident) fn loaded_charge(
        &self,
        weights: &ResidentWeights,
        positions: usize,
    ) -> Result<u64, EngError> {
        let overflow = || EngError::MemoryPlan("snapshot bytes overflow u64".into());
        let pos = u32::try_from(positions)
            .map_err(|_| EngError::BadRequest("a stored snapshot is too long".into()))?;
        let positions_charged = if self.kv_ceiling > 0 {
            next_capacity(0, positions, 0, self.kv_step, self.kv_ceiling)?
        } else {
            positions
        };
        let layout = step_state_layout(weights, positions_charged)?;
        let fixed = layout.recurrent_exact_bytes() as u64;
        let kv = layout.kv_exact_bytes() as u64;
        fixed
            .checked_add(allowance_pages(pos) * std::mem::size_of::<Page>() as u64)
            .and_then(|n| n.checked_add(kv))
            .ok_or_else(overflow)
    }

    /// Imports a canonical [`StateSnapshot`] into a device-resident [`ResidentSnapshot`],
    /// rejecting any incompatible layout, format, or position encoding fail-closed.
    pub(in crate::family::qwen::qwen36::resident) fn snapshot_from_canonical(
        &self,
        kernels: &mut MlxKernels,
        weights: &ResidentWeights,
        budget: &mut SessionBudget,
        snapshot: &StateSnapshot,
    ) -> Result<ResidentSnapshot, EngError> {
        let expected = canonical_snapshot_shape(weights)?;
        snapshot.check_shape(&expected)?;
        let positions = snapshot.fed();
        let layout = step_state_layout(weights, positions)?;
        let rec_layout = layout.recurrent();
        let raw = snapshot.buffer();

        let mut cursor = 0usize;
        let rings_bytes = expected.ring.unwrap_or(0);
        let rings_all = raw
            .get(cursor..cursor + rings_bytes)
            .ok_or_else(|| EngError::BadRequest("canonical snapshot rings truncated".into()))?;
        cursor += rings_bytes;
        let records_bytes = expected.record.unwrap_or(0);
        let records_all = raw
            .get(cursor..cursor + records_bytes)
            .ok_or_else(|| EngError::BadRequest("canonical snapshot records truncated".into()))?;
        cursor += records_bytes;

        let mut owned_delta: Vec<Vec<u8>> = Vec::with_capacity(rec_layout.slots);
        for slot in 0..rec_layout.slots {
            let rec_off = rec_layout.record_slot_offset(slot)?;
            let ring_off = rec_layout.ring_slot_offset(slot)?;
            let mut obj = Vec::with_capacity(delta_bytes(weights)?);
            obj.extend_from_slice(&records_all[rec_off..rec_off + rec_layout.record_slot_bytes]);
            obj.extend_from_slice(&rings_all[ring_off..ring_off + rec_layout.ring_slot_bytes]);
            owned_delta.push(obj);
        }

        let mut attn_slices: Vec<&[u8]> = Vec::with_capacity(layout.attention().len());
        for visit in layout.attention() {
            let len = visit.exact_layer_bytes;
            let slice = raw.get(cursor..cursor + len).ok_or_else(|| {
                EngError::BadRequest("canonical snapshot kv plane truncated".into())
            })?;
            cursor += len;
            attn_slices.push(slice);
        }
        if cursor != raw.len() {
            return Err(EngError::BadRequest(
                "canonical snapshot contains unexpected trailing bytes".into(),
            ));
        }

        let mut delta_idx = 0usize;
        let mut attn_idx = 0usize;
        let mut objects: Vec<&[u8]> = Vec::with_capacity(weights.layers.len());
        for layer in &weights.layers {
            match layer.mixer {
                RMixer::Delta(_) => {
                    objects.push(&owned_delta[delta_idx]);
                    delta_idx += 1;
                }
                RMixer::Attn(_) => {
                    objects.push(attn_slices[attn_idx]);
                    attn_idx += 1;
                }
            }
        }
        self.snapshot_from_objects(kernels, weights, budget, positions, &objects)
    }

    /// A snapshot read from `objects` (the bytes `to_objects` wrote for `positions`), charged to
    /// `budget` like one taken from a live state. The caches get the capacity this state's growth
    /// rule gives `positions`; the slack is zero.
    pub(in crate::family::qwen::qwen36::resident) fn snapshot_from_objects(
        &self,
        kernels: &mut MlxKernels,
        weights: &ResidentWeights,
        budget: &mut SessionBudget,
        positions: usize,
        objects: &[&[u8]],
    ) -> Result<ResidentSnapshot, EngError> {
        let sizes = object_bytes(weights, positions)?;
        if objects.len() != sizes.len()
            || objects
                .iter()
                .zip(&sizes)
                .any(|(got, &want)| got.len() != want)
        {
            return Err(EngError::BadRequest(
                "a stored snapshot does not match the model layout".into(),
            ));
        }
        let d = &weights.shape.delta;
        let rec_shape = vec![dim(d.value_heads)?, dim(d.value_dim)?, dim(d.key_dim)?];
        let ring_shape = vec![dim(d.conv_dim())?, dim(d.conv_kernel - 1)?];
        let rec_bytes = 4 * rec_shape.iter().map(|&n| n as usize).product::<usize>();
        let heads = dim(weights.shape.attn.heads_kv)? as usize;
        let parts = kv_parts(weights)?;
        let cap = next_capacity(0, positions, 0, self.kv_step, self.kv_ceiling)?;
        let mut host_tensors: Vec<Tensor> = Vec::new();
        let mut plan: Vec<(usize, usize)> = Vec::new();
        for (object, layer) in objects.iter().zip(&weights.layers) {
            let first = host_tensors.len();
            match layer.mixer {
                RMixer::Delta(_) => {
                    host_tensors.push(Tensor::try_from_host(
                        Dtype::F32,
                        rec_shape.clone(),
                        object[..rec_bytes].to_vec(),
                    )?);
                    host_tensors.push(Tensor::try_from_host(
                        Dtype::F32,
                        ring_shape.clone(),
                        object[rec_bytes..].to_vec(),
                    )?);
                }
                RMixer::Attn(_) => {
                    if positions > 0 {
                        let mut at = 0usize;
                        for &(width, dtype) in &parts {
                            let row = width as usize * dtype.byte_width() as usize;
                            let cut = heads * positions * row;
                            let part = object.get(at..at + cut).ok_or_else(|| {
                                EngError::BadRequest("a stored snapshot is too short".into())
                            })?;
                            let padded = pad_rows(part, heads, positions, cap, row)?;
                            at += cut;
                            host_tensors.push(Tensor::try_from_host(
                                dtype,
                                vec![1, dim(heads)?, dim(cap)?, width],
                                padded,
                            )?);
                        }
                    }
                }
            }
            plan.push((first, host_tensors.len()));
        }
        let refs: Vec<&Tensor> = host_tensors.iter().collect();
        let mut imported = kernels.import_many(&refs)?.into_iter();
        let mut layers = Vec::with_capacity(plan.len());
        for (layer, &(first, last)) in weights.layers.iter().zip(&plan) {
            let mut take = |count: usize| -> Result<Vec<ExecutionTensor>, EngError> {
                (0..count)
                    .map(|_| imported.next().ok_or_else(short_import))
                    .collect()
            };
            layers.push(match layer.mixer {
                RMixer::Delta(_) => {
                    let mut two = take(last - first)?.into_iter();
                    LayerState::Delta {
                        rec: two.next().ok_or_else(short_import)?,
                        ring: two.next().ok_or_else(short_import)?,
                    }
                }
                RMixer::Attn(_) => {
                    let mut cache =
                        KvCache::with_form(weights.kv, self.kv_step).with_ceiling(self.kv_ceiling);
                    if positions > 0 {
                        let mut tensors = take(last - first)?.into_iter();
                        let mut next = || tensors.next().ok_or_else(short_import);
                        let buffers = match weights.kv {
                            KvDtype::F32 => KvBuffers::F32 {
                                k: next()?,
                                v: next()?,
                            },
                            KvDtype::Bf16 => KvBuffers::Bf16 {
                                k: next()?,
                                v: next()?,
                            },
                            KvDtype::Q8 => KvBuffers::Q8 {
                                k: Q8Tensor {
                                    codes: next()?,
                                    scales: next()?,
                                    biases: next()?,
                                },
                                v: Q8Tensor {
                                    codes: next()?,
                                    scales: next()?,
                                    biases: next()?,
                                },
                            },
                        };
                        cache.buffers = Some(buffers);
                        cache.len = positions;
                        cache.cap = cap;
                    }
                    LayerState::Attn(cache)
                }
            });
        }
        let pos = u32::try_from(positions)
            .map_err(|_| EngError::BadRequest("a stored snapshot is too long".into()))?;
        for (layer, state) in weights.layers.iter().zip(&layers) {
            if let (RMixer::Attn(_), LayerState::Attn(cache)) = (&layer.mixer, state) {
                cache.check_buffers(
                    dim(weights.shape.attn.heads_kv)?,
                    dim(weights.shape.attn.head_dim)?,
                    weights.kv,
                )?;
            }
        }
        let charge = budget.acquire_growth(
            fixed_bytes(&layers)?
                .checked_add(allowance_pages(pos) * std::mem::size_of::<Page>() as u64)
                .ok_or_else(|| EngError::MemoryPlan("snapshot bytes overflow u64".into()))?,
        )?;
        let kv = budget.acquire_growth(kv_bytes(
            &layers,
            self.kv_growth_per_layer,
            self.kv_ceiling > 0,
        ))?;
        Ok(ResidentSnapshot {
            layers,
            pos,
            charge,
            kv_permits: vec![kv],
            generation: BUFFER_GENERATION.fetch_add(1, Ordering::Relaxed),
            host: HostCopy::default(),
        })
    }
}
