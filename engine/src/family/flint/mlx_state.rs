//! Single-sequence Flint cache. Absolute positions own visibility. Slots own storage only.

use super::config::{FULL_LAYERS, LAYERS, PREFILL_FLASH_HEAD_DIM};
#[cfg(test)]
use super::{factory::context_limit, reference::ChunkWindow};
use crate::{
    EngError,
    family::{
        kv_format::{KvFormat, KvRowShape},
        step::{
            layout::{AttentionSpec, PositionEncoding, SlidingWindow, StepStateLayout},
            snapshot::SnapshotShape,
        },
    },
};
#[cfg(test)]
use std::ops::Range;

pub(crate) const WINDOW: u32 = 513;
const HEADS_KV: u64 = 4;
const HEAD_DIM: u64 = PREFILL_FLASH_HEAD_DIM as u64;
const ROPE_THETA: f32 = 10_000.0;

/// Builds the canonical [`StepStateLayout`] for Flint MLX at `full_capacity` full-attention rows.
///
/// The function maps all 49 layers in model order: the 14 [`FULL_LAYERS`] visits as full-context
/// BF16 caches. It also maps the 35 local attention visits as BF16 [`SlidingWindow`] rings
/// (`window = 513`, `ring_capacity = 513`, `slack = 0`). It binds Flint's local RoPE parameters
/// into [`PositionEncoding`].
#[cfg_attr(
    not(test),
    allow(
        dead_code,
        reason = "canonical MLX snapshot path pending default promotion"
    )
)]
pub(in crate::family::flint) fn mlx_step_state_layout(
    full_capacity: usize,
) -> Result<StepStateLayout, EngError> {
    if full_capacity > CONTEXT_CEILING as usize {
        return Err(EngError::BadRequest(format!(
            "Flint context limit {full_capacity} exceeds the model ceiling {CONTEXT_CEILING}"
        )));
    }
    let row_shape = KvRowShape {
        heads_kv: HEADS_KV,
        head_dim: HEAD_DIM,
    };
    let swa = SlidingWindow::new(WINDOW as usize, 0, WINDOW as usize)?;
    let mut builder = StepStateLayout::builder(full_capacity).position_encoding(
        PositionEncoding::rotary(HEAD_DIM as usize, ROPE_THETA, 1.0, 0, [0, 0, 0], None),
    );
    for layer in 0..LAYERS {
        let sliding = (!FULL_LAYERS.contains(&(layer as u64))).then_some(swa);
        builder =
            builder.push_attention(AttentionSpec::uniform(KvFormat::Bf16, row_shape, sliding));
    }
    builder.finalize()
}

/// Derives the canonical [`SnapshotShape`] for Flint MLX from [`mlx_step_state_layout`].
#[cfg_attr(
    not(test),
    allow(
        dead_code,
        reason = "canonical MLX snapshot path pending default promotion"
    )
)]
pub(in crate::family::flint) fn mlx_canonical_snapshot_shape() -> Result<SnapshotShape, EngError> {
    let layout = mlx_step_state_layout(WINDOW as usize)?;
    SnapshotShape::from_layout(&layout, 0)
}

/// KV-plane copy accounting (test builds only): every potentially-copying plane op records its site
/// and whether the layer is window-bounded (SWA). The op also records the rows it touches and the
/// prefix position. One recorded row of one plane is 4 heads x 128 x 2 bytes (BF16) = 1 KiB,
/// so sum_rows is KiB moved.
#[cfg(all(
    test,
    feature = "native-fault-qualification",
    target_os = "macos",
    target_arch = "aarch64"
))]
type PlaneCopySample = (&'static str, bool, u32, u32);

#[cfg(all(
    test,
    feature = "native-fault-qualification",
    target_os = "macos",
    target_arch = "aarch64"
))]
fn plane_copy_store() -> &'static std::sync::Mutex<Vec<PlaneCopySample>> {
    use std::sync::Mutex;
    static SAMPLES: std::sync::OnceLock<Mutex<Vec<PlaneCopySample>>> = std::sync::OnceLock::new();
    SAMPLES.get_or_init(|| Mutex::new(Vec::new()))
}

#[cfg(all(
    test,
    feature = "native-fault-qualification",
    target_os = "macos",
    target_arch = "aarch64"
))]
pub(in crate::family::flint) fn note_plane_copy(
    site: &'static str,
    windowed: bool,
    rows: u32,
    p0: u32,
) {
    if let Ok(mut samples) = plane_copy_store().lock() {
        samples.push((site, windowed, rows, p0));
    }
}

/// Snapshot of [`note_plane_copy`] samples for the qualification reports.
#[cfg(all(
    test,
    feature = "native-fault-qualification",
    target_os = "macos",
    target_arch = "aarch64"
))]
pub(in crate::family::flint) fn plane_copy_samples() -> Vec<PlaneCopySample> {
    plane_copy_store()
        .lock()
        .map(|s| s.clone())
        .unwrap_or_default()
}

/// The model-pinned context ceiling: no `with_limit` may exceed it, whatever the budget would allow
/// (for short memory, the budget check still refuses below it).
pub(crate) const CONTEXT_CEILING: u32 = 262_144;

#[derive(Clone, Debug)]
pub(super) struct CacheStep {
    #[cfg(all(
        test,
        feature = "native-mlx",
        target_os = "macos",
        target_arch = "aarch64"
    ))]
    pub(super) debug_layer: usize,
    pub(super) capacity: u32,
    #[cfg(test)]
    pub(super) slot: u32,
    #[cfg(test)]
    pub(super) first: Range<u32>,
    #[cfg(test)]
    pub(super) second: Range<u32>,
    pub(super) rope: Option<u32>,
}

impl CacheStep {
    #[cfg(test)]
    pub(super) fn new(layer: usize, pos: u32) -> Result<Self, EngError> {
        Self::with_limit(layer, pos, context_limit())
    }

    /// The context-limit seam: the same step at a raised full-layer capacity. The limit is a
    /// SESSION parameter (131,072 by default), set only after the factory/budget gates. `new` keeps
    /// the 8,192 default unchanged. The hard ceiling is the model's 262,144.
    #[cfg(test)]
    pub(super) fn with_limit(layer: usize, pos: u32, limit: u32) -> Result<Self, EngError> {
        if limit < WINDOW {
            return Err(EngError::BadRequest(format!(
                "Flint context limit {limit} is below the SWA window {WINDOW}"
            )));
        }
        Self::with_capacity(layer, pos, limit)
    }

    fn with_capacity(layer: usize, pos: u32, full_capacity: u32) -> Result<Self, EngError> {
        if full_capacity > CONTEXT_CEILING {
            return Err(EngError::BadRequest(format!(
                "Flint context limit {full_capacity} exceeds the model ceiling {CONTEXT_CEILING}"
            )));
        }
        if layer >= 49 {
            return Err(EngError::BadRequest("Flint layer is outside 0..49".into()));
        }
        if pos >= full_capacity {
            return Err(EngError::ContextLimit(format!(
                "Flint context exceeds {full_capacity} positions"
            )));
        }
        let full = FULL_LAYERS.contains(&(layer as u64));
        let capacity = if full { full_capacity } else { WINDOW };
        #[cfg(test)]
        let (slot, first, second) = {
            let range = ChunkWindow::new(capacity as usize, pos as usize, 1)?.live_range();
            let start = range.start as u32 % capacity;
            let length = range.len() as u32;
            let first_end = (start + length).min(capacity);
            (
                pos % capacity,
                start..first_end,
                0..length - (first_end - start),
            )
        };
        Ok(Self {
            #[cfg(all(
                test,
                feature = "native-mlx",
                target_os = "macos",
                target_arch = "aarch64"
            ))]
            debug_layer: layer,
            capacity,
            #[cfg(test)]
            slot,
            #[cfg(test)]
            first,
            #[cfg(test)]
            second,
            rope: (!full).then_some(pos),
        })
    }
}

/// The plan for one prefill chunk on one plane: the LAST row's step plus the chunk's
/// base position and row count. `p0` rides along because a full-plane `CacheStep`
/// carries no position (RoPE-less), yet the driver must know where the chunk begins.
#[derive(Clone, Debug)]
pub(super) struct ChunkCachePlan {
    pub(super) step: CacheStep,
    pub(super) p0: u32,
    pub(super) rows: u32,
}

impl ChunkCachePlan {
    /// Validates the serving bounds (1..=1024 rows, the whole chunk inside the
    /// full-attention capacity) and derives the last row's step. The driver builds one plan per
    /// (layer, chunk) and hands it to `Plane::prepare_chunk`.
    pub(super) fn new(
        layer: usize,
        p0: u32,
        rows: u32,
        full_capacity: u32,
    ) -> Result<Self, EngError> {
        if rows == 0 || rows > 1024 {
            return Err(EngError::BadRequest(format!(
                "Flint chunk carries 1..=1024 rows, not {rows}"
            )));
        }
        let last = p0
            .checked_add(rows - 1)
            .ok_or_else(|| EngError::ContextLimit("Flint chunk overflows the limit".into()))?;
        Ok(Self {
            step: CacheStep::with_capacity(layer, last, full_capacity)?,
            p0,
            rows,
        })
    }
}

#[cfg(all(feature = "native-mlx", target_os = "macos", target_arch = "aarch64"))]
mod native {
    use super::*;
    use crate::family::host_store::HostCopy;
    use crate::{
        family::{
            kv_disk::{SlotBytes, SparseCanonicalSlot, pad_rows},
            step::{layout::ring_cell_runs, snapshot::StateSnapshot},
        },
        kernels::MlxKernels,
        tensor::{Dtype, ExecutionTensor, Tensor},
    };
    use std::{rc::Rc, time::Instant};

    pub(in crate::family::flint) struct Plane {
        key: ExecutionTensor,
        value: ExecutionTensor,
    }

    pub(in crate::family::flint) struct State {
        pub(in crate::family::flint) planes: Vec<Option<Plane>>,
        pub(in crate::family::flint) pos: u32,
        pub(in crate::family::flint) valid: bool,
        /// Full-attention capacity used to allocate the first planes and track
        /// subsequent growth. Ring planes stay at WINDOW and never grow.
        pub(in crate::family::flint) full_capacity: u32,
    }

    impl State {
        pub(in crate::family::flint) fn new() -> Self {
            Self {
                planes: (0..49).map(|_| None).collect(),
                pos: 0,
                valid: true,
                full_capacity: 0,
            }
        }

        /// Grows the full-attention planes so `need_end` rows fit, keeping
        /// short prompts at a short-prompt allocation. Both growth policies
        /// stay within the context limit and keep the sliding window fixed.
        pub(in crate::family::flint) fn ensure_full_capacity(
            &mut self,
            k: &mut MlxKernels,
            need_end: u32,
        ) -> Result<(), EngError> {
            if need_end <= self.full_capacity {
                return Ok(());
            }
            let limit = crate::family::flint::factory::context_limit();
            if need_end > limit {
                return Err(EngError::ContextLimit(format!(
                    "Flint context {} exceeds the limit {}",
                    need_end, limit
                )));
            }
            let target = if super::compact_kv_flagged() {
                crate::family::mlx_kv::compact_capacity(need_end, limit)
            } else {
                super::capacity_target(need_end, self.full_capacity, limit)
            };
            for (layer, slot) in self.planes.iter_mut().enumerate() {
                if FULL_LAYERS.contains(&(layer as u64))
                    && let Some(plane) = slot.take()
                {
                    *slot = Some(plane.grow(k, target)?);
                }
            }
            self.full_capacity = target;
            Ok(())
        }

        pub(in crate::family::flint) fn reset(&mut self) {
            // Never reuse stale ring rows, a partial forward, or another request's arrays.
            *self = Self::new();
        }

        /// A frozen view of every plane for the prefix store. Every tensor is an Rc share.
        /// Thus `kv_append` in the live session cannot donate these buffers (the extra share keeps
        /// the refcount above one) and must allocate fresh ones instead. For that reason the
        /// snapshot stays exact for as long as the store holds it, at no copy cost.
        pub(in crate::family::flint) fn snapshot_prefix(&self) -> PrefixSnapshot {
            PrefixSnapshot {
                planes: share_planes(&self.planes),
                pos: self.pos,
                full_capacity: self.full_capacity,
                host: HostCopy::default(),
            }
        }

        /// Installs a snapshot as the live state, sharing again so the store's entry stays valid
        /// after this session continues. The WORKER hands over an already-reset session (it resets
        /// before invoking the executor restore). `valid` is true because the snapshot rows are
        /// exactly the rows the saved prefill produced.
        pub(in crate::family::flint) fn restore_prefix(&mut self, snapshot: &PrefixSnapshot) {
            self.planes = share_planes(&snapshot.planes);
            self.pos = snapshot.pos;
            self.valid = true;
            self.full_capacity = snapshot.full_capacity;
        }
    }

    /// The saved model state of a Flint prefix: every plane as storage shares plus the position
    /// bookkeeping. The position bookkeeping resumes growth and ring wrapping where the saved
    /// prefill stopped.
    pub(in crate::family::flint) struct PrefixSnapshot {
        planes: Vec<Option<Plane>>,
        pos: u32,
        full_capacity: u32,
        host: HostCopy,
    }

    /// The charged KV bytes of this snapshot for `prefix_report`: the
    /// ALLOCATED plane bytes (shape product x dtype width) of every plane
    /// it holds. Allocation, not `pos`, is what holds memory — a snapshot
    /// shares grown planes, so this is the number the ~2x-peak note in the
    /// design page reasons about.
    fn snapshot_charged_bytes(snapshot: &PrefixSnapshot) -> u64 {
        fn tensor_bytes(t: &crate::tensor::ExecutionTensor) -> u64 {
            t.shape().iter().map(|&d| d as u64).product::<u64>() * t.dtype().byte_width()
        }
        snapshot
            .planes
            .iter()
            .filter_map(|slot| slot.as_ref())
            .map(|plane| tensor_bytes(&plane.key) + tensor_bytes(&plane.value))
            .sum()
    }

    impl PrefixSnapshot {
        pub(in crate::family::flint) fn pos(&self) -> u32 {
            self.pos
        }

        pub(in crate::family::flint) fn charged_bytes(&self) -> u64 {
            snapshot_charged_bytes(self)
        }

        pub(in crate::family::flint) fn host_copy(&self) -> &HostCopy {
            &self.host
        }

        pub(in crate::family::flint) fn has_only_owners(&self, live: Option<&State>) -> bool {
            self.host.get().is_none()
                && crate::tensor::ExecutionTensor::all_plane_pairs_unshared(
                    &self.planes,
                    live.map(|s| s.planes.as_slice()),
                    |p| (&p.key, &p.value),
                    |p| (&p.key, &p.value),
                )
        }

        /// Exports a canonical `StateSnapshot` host buffer on demand for the disk writer without
        /// keeping a permanent strong duplicate host copy.
        pub(in crate::family::flint) fn make_canonical_host_copy(
            &self,
            k: &mut MlxKernels,
        ) -> Result<Rc<Vec<u8>>, EngError> {
            if let Some(held) = self.host.get() {
                return Ok(held);
            }
            let snapshot = self.to_canonical_snapshot(k)?;
            Ok(self.host.set_rc(snapshot.hold()))
        }

        /// Incremental canonical host copy: returns the full canonical host copy for
        /// `skip_prefix_rows == 0`. For `skip_prefix_rows > 0`, slices only rows
        /// `skip_prefix_rows..fed` for all 14 full-attention layers on device plus the small
        /// `WINDOW = 513` rings for the 35 sliding-window layers. The function thus skips the GPU
        /// readback and the host RAM for immutable persisted prefix frames. The function evaluates
        /// the slices and the rings in one Metal batch.
        pub(in crate::family::flint) fn make_incremental_canonical_host_copy(
            &self,
            k: &mut MlxKernels,
            skip_prefix_rows: usize,
        ) -> Result<Rc<dyn SlotBytes>, EngError> {
            const HEADS: usize = HEADS_KV as usize;
            const BF16_ROW_BYTES: usize = HEAD_DIM as usize * 2;

            let fed = self.pos as usize;
            if skip_prefix_rows == 0 || fed == 0 {
                return Ok(self.make_canonical_host_copy(k)?);
            }
            if skip_prefix_rows > fed {
                return Err(EngError::BadRequest(format!(
                    "Flint incremental readback skip_prefix_rows ({skip_prefix_rows}) exceeds fed ({fed})"
                )));
            }
            if self.planes.len() != LAYERS {
                return Err(EngError::BadRequest(format!(
                    "Flint incremental readback: expected {LAYERS} layer slots, got {}",
                    self.planes.len()
                )));
            }
            if fed > self.full_capacity as usize {
                return Err(EngError::BadRequest(format!(
                    "Flint incremental readback: pos {fed} exceeds full_capacity {}",
                    self.full_capacity
                )));
            }

            let began = Instant::now();
            let shape = super::mlx_canonical_snapshot_shape()?;
            let total_bytes = shape.bytes(fed)?;
            let dirty_rows = fed - skip_prefix_rows;
            let start_row = u32::try_from(skip_prefix_rows)
                .map_err(|_| EngError::BadRequest("Flint skip_prefix_rows overflows u32".into()))?;
            let stop_row = u32::try_from(fed)
                .map_err(|_| EngError::BadRequest("Flint fed overflows u32".into()))?;
            let swa_first = fed.saturating_sub(WINDOW as usize);
            let swa_len = fed - swa_first;
            let swa_runs = ring_cell_runs(swa_first, swa_len, WINDOW as usize);

            enum PendingPlane {
                FullDirty {
                    plane_base: usize,
                    sliced: ExecutionTensor,
                },
                SwaRing {
                    plane_base: usize,
                    tensor: ExecutionTensor,
                },
            }

            let mut pending: Vec<PendingPlane> = Vec::with_capacity(LAYERS * 2);
            let mut cursor = 0usize;
            for (layer, slot) in self.planes.iter().enumerate() {
                let Some(plane) = slot.as_ref() else {
                    return Err(EngError::BadRequest(format!(
                        "Flint incremental readback: missing plane for layer {layer} at pos {fed}"
                    )));
                };
                let full = FULL_LAYERS.contains(&(layer as u64));
                let expected_cap = if full { self.full_capacity } else { WINDOW };
                for tensor in [&plane.key, &plane.value] {
                    if tensor.dtype() != Dtype::Bf16
                        || tensor.shape() != [HEADS_KV as u32, expected_cap, HEAD_DIM as u32]
                    {
                        return Err(EngError::BadRequest(format!(
                            "Flint incremental readback: layer {layer} plane has dtype {:?} shape {:?}",
                            tensor.dtype(),
                            tensor.shape()
                        )));
                    }
                    if full {
                        let plane_bytes = HEADS * fed * BF16_ROW_BYTES;
                        if dirty_rows > 0 {
                            let sliced = k.slice(
                                tensor,
                                &[0, start_row, 0],
                                &[HEADS_KV as u32, stop_row, HEAD_DIM as u32],
                            )?;
                            pending.push(PendingPlane::FullDirty {
                                plane_base: cursor,
                                sliced,
                            });
                        }
                        cursor += plane_bytes;
                    } else {
                        let plane_bytes = HEADS * swa_len * BF16_ROW_BYTES;
                        pending.push(PendingPlane::SwaRing {
                            plane_base: cursor,
                            tensor: tensor.share(),
                        });
                        cursor += plane_bytes;
                    }
                }
            }
            if cursor != total_bytes {
                return Err(EngError::BadRequest(format!(
                    "Flint incremental readback cursor ({cursor}) differs from canonical bytes ({total_bytes})"
                )));
            }

            let eval_refs: Vec<&ExecutionTensor> = pending
                .iter()
                .map(|item| match item {
                    PendingPlane::FullDirty { sliced, .. } => sliced,
                    PendingPlane::SwaRing { tensor, .. } => tensor,
                })
                .collect();
            if !eval_refs.is_empty() {
                k.evaluate(&eval_refs)?;
            }

            let dirty_head_bytes = dirty_rows * BF16_ROW_BYTES;
            let mut segments: Vec<(usize, Vec<u8>)> = Vec::with_capacity(pending.len() * HEADS);
            for item in pending {
                match item {
                    PendingPlane::FullDirty { plane_base, sliced } => {
                        let host = k.readback(&sliced)?;
                        let bytes = host.host_bytes().ok_or_else(|| {
                            EngError::BadRequest(
                                "Flint incremental readback: full slice has no host bytes".into(),
                            )
                        })?;
                        if bytes.len() != HEADS * dirty_head_bytes {
                            return Err(EngError::BadRequest(
                                "Flint incremental readback: full slice byte length mismatch"
                                    .into(),
                            ));
                        }
                        for h in 0..HEADS {
                            let slab_off =
                                plane_base + (h * fed + skip_prefix_rows) * BF16_ROW_BYTES;
                            let src = h * dirty_head_bytes;
                            let mut seg = Vec::new();
                            seg.try_reserve_exact(dirty_head_bytes).map_err(|_| {
                                EngError::MemoryPlan(
                                    "Flint incremental full attention slice does not fit".into(),
                                )
                            })?;
                            seg.extend_from_slice(&bytes[src..src + dirty_head_bytes]);
                            segments.push((slab_off, seg));
                        }
                    }
                    PendingPlane::SwaRing { plane_base, tensor } => {
                        let host = k.readback(&tensor)?;
                        let bytes = host.host_bytes().ok_or_else(|| {
                            EngError::BadRequest(
                                "Flint incremental readback: SWA ring has no host bytes".into(),
                            )
                        })?;
                        let swa_plane_bytes = HEADS * swa_len * BF16_ROW_BYTES;
                        let mut seg = Vec::new();
                        seg.try_reserve_exact(swa_plane_bytes).map_err(|_| {
                            EngError::MemoryPlan("Flint incremental SWA plane does not fit".into())
                        })?;
                        for head in 0..HEADS {
                            for &(start_cell, row_count) in &swa_runs {
                                let off = (head * WINDOW as usize + start_cell) * BF16_ROW_BYTES;
                                let len = row_count * BF16_ROW_BYTES;
                                seg.extend_from_slice(&bytes[off..off + len]);
                            }
                        }
                        segments.push((plane_base, seg));
                    }
                }
            }

            let extracted_bytes: usize = segments.iter().map(|(_, v)| v.len()).sum();
            if fed >= 1_024 && total_bytes > 0 {
                let skipped_pct = total_bytes.saturating_sub(extracted_bytes) * 100 / total_bytes;
                eprintln!(
                    "flint mlx: incremental readback {fed} positions (skip_prefix_rows={skip_prefix_rows}): {extracted_bytes} B extracted of {total_bytes} B ({skipped_pct}% skipped), {:.1} ms",
                    began.elapsed().as_secs_f64() * 1000.0
                );
            }
            Ok(Rc::new(SparseCanonicalSlot::new(segments)?))
        }

        /// Exports this device-authoritative Flint MLX snapshot into a canonical [`StateSnapshot`]
        /// ordered by [`mlx_canonical_snapshot_shape`]. Full-attention layers slice `0..pos` on
        /// device (avoiding full-capacity slack readback) and sliding-window layers unwrap their
        /// circular `WINDOW = 513` rings into chronological order `first_stored_row..pos` via
        /// [`ring_cell_runs`], evaluated in one Metal batch. Reads device buffers on demand
        /// without retaining a permanent host copy.
        #[cfg_attr(
            not(test),
            allow(
                dead_code,
                reason = "canonical MLX snapshot path pending default promotion"
            )
        )]
        pub(in crate::family::flint) fn to_canonical_snapshot(
            &self,
            k: &mut MlxKernels,
        ) -> Result<StateSnapshot, EngError> {
            const HEADS: usize = HEADS_KV as usize;
            const BF16_ROW_BYTES: usize = HEAD_DIM as usize * 2;

            let shape = super::mlx_canonical_snapshot_shape()?;
            let fed = self.pos as usize;
            if fed == 0 {
                return StateSnapshot::from_parts(shape, 0, Vec::new());
            }
            if self.planes.len() != LAYERS {
                return Err(EngError::BadRequest(format!(
                    "Flint canonical snapshot: expected {LAYERS} layer slots, got {}",
                    self.planes.len()
                )));
            }
            if fed > self.full_capacity as usize {
                return Err(EngError::BadRequest(format!(
                    "Flint canonical snapshot: pos {fed} exceeds full_capacity {}",
                    self.full_capacity
                )));
            }

            let total = shape.bytes(fed)?;
            let mut data = Vec::new();
            data.try_reserve_exact(total).map_err(|_| {
                EngError::MemoryPlan(format!(
                    "{total} B of canonical Flint snapshot do not fit in host memory"
                ))
            })?;

            let stop_row = u32::try_from(fed)
                .map_err(|_| EngError::BadRequest("Flint pos overflows u32".into()))?;
            let swa_first = fed.saturating_sub(WINDOW as usize);
            let swa_len = fed - swa_first;
            let swa_runs = ring_cell_runs(swa_first, swa_len, WINDOW as usize);

            let mut prepared: Vec<(bool, ExecutionTensor)> = Vec::with_capacity(LAYERS * 2);
            for (layer, slot) in self.planes.iter().enumerate() {
                let Some(plane) = slot.as_ref() else {
                    return Err(EngError::BadRequest(format!(
                        "Flint canonical snapshot: missing plane for layer {layer} at pos {fed}"
                    )));
                };
                let full = FULL_LAYERS.contains(&(layer as u64));
                let expected_cap = if full { self.full_capacity } else { WINDOW };
                for tensor in [&plane.key, &plane.value] {
                    if tensor.dtype() != Dtype::Bf16
                        || tensor.shape() != [HEADS_KV as u32, expected_cap, HEAD_DIM as u32]
                    {
                        return Err(EngError::BadRequest(format!(
                            "Flint canonical snapshot: layer {layer} plane has dtype {:?} shape {:?}",
                            tensor.dtype(),
                            tensor.shape()
                        )));
                    }
                    let view = if full && self.full_capacity as usize != fed {
                        k.slice(
                            tensor,
                            &[0, 0, 0],
                            &[HEADS_KV as u32, stop_row, HEAD_DIM as u32],
                        )?
                    } else {
                        tensor.share()
                    };
                    prepared.push((full, view));
                }
            }
            let eval_refs: Vec<&ExecutionTensor> = prepared.iter().map(|(_, t)| t).collect();
            if !eval_refs.is_empty() {
                k.evaluate(&eval_refs)?;
            }
            for (full, tensor) in prepared {
                let host = k.readback(&tensor)?;
                let bytes = host.host_bytes().ok_or_else(|| {
                    EngError::BadRequest(
                        "Flint canonical snapshot: readback has no host bytes".into(),
                    )
                })?;
                if full {
                    data.extend_from_slice(bytes);
                } else {
                    for head in 0..HEADS {
                        for &(start_cell, row_count) in &swa_runs {
                            let off = (head * WINDOW as usize + start_cell) * BF16_ROW_BYTES;
                            let len = row_count * BF16_ROW_BYTES;
                            data.extend_from_slice(&bytes[off..off + len]);
                        }
                    }
                }
            }
            StateSnapshot::from_parts(shape, fed, data)
        }

        /// Imports a canonical [`StateSnapshot`] into a device-authoritative MLX [`PrefixSnapshot`]
        /// sized to `full_capacity` for full-attention layers and `WINDOW = 513` for sliding-window
        /// layers (rewrapping chronological SWA rows back to ring cells `p % 513`). Streams one
        /// layer at a time with parallel K/V `pad_rows` and immediate per-layer `import_many` so
        /// temporary host RAM stays bounded to a single layer. Fails closed on any shape, format,
        /// window, or position-encoding mismatch.
        #[cfg_attr(
            not(test),
            allow(
                dead_code,
                reason = "canonical MLX snapshot path pending default promotion"
            )
        )]
        pub(in crate::family::flint) fn from_canonical_snapshot(
            k: &mut MlxKernels,
            snapshot: &StateSnapshot,
            full_capacity: u32,
        ) -> Result<Self, EngError> {
            const HEADS: usize = HEADS_KV as usize;
            const BF16_ROW_BYTES: usize = HEAD_DIM as usize * 2;

            let expected = super::mlx_canonical_snapshot_shape()?;
            snapshot.check_shape(&expected)?;
            let fed = snapshot.fed();
            let pos = u32::try_from(fed).map_err(|_| {
                EngError::ContextLimit("Flint canonical snapshot position overflows u32".into())
            })?;
            if pos > CONTEXT_CEILING || full_capacity > CONTEXT_CEILING {
                return Err(EngError::ContextLimit(format!(
                    "Flint canonical snapshot pos {pos} / full_capacity {full_capacity} exceeds {CONTEXT_CEILING}"
                )));
            }
            if fed == 0 {
                return Ok(Self {
                    planes: (0..LAYERS).map(|_| None).collect(),
                    pos: 0,
                    full_capacity: 0,
                    host: HostCopy::default(),
                });
            }
            if full_capacity < pos {
                return Err(EngError::BadRequest(format!(
                    "Flint canonical snapshot: full_capacity {full_capacity} is below pos {pos}"
                )));
            }

            let restore_began = Instant::now();
            let mut pad_ms = 0.0f64;
            let mut swa_ms = 0.0f64;
            let mut import_ms = 0.0f64;

            let raw = snapshot.buffer();
            let mut cursor = 0usize;
            let mut planes = Vec::with_capacity(LAYERS);
            let short = || EngError::Backend {
                operation: "flint_snapshot_import",
                message: "import_many returned fewer tensors than expected".into(),
            };

            for layer in 0..LAYERS {
                let full = FULL_LAYERS.contains(&(layer as u64));
                let (k_tensor, v_tensor) = if full {
                    let cut_bytes = HEADS * fed * BF16_ROW_BYTES;
                    let k_part = raw.get(cursor..cursor + cut_bytes).ok_or_else(|| {
                        EngError::BadRequest(
                            "Flint canonical snapshot full K plane truncated".into(),
                        )
                    })?;
                    cursor += cut_bytes;
                    let v_part = raw.get(cursor..cursor + cut_bytes).ok_or_else(|| {
                        EngError::BadRequest(
                            "Flint canonical snapshot full V plane truncated".into(),
                        )
                    })?;
                    cursor += cut_bytes;
                    let t_pad = Instant::now();
                    let (k_padded, v_padded) = std::thread::scope(|scope| {
                        let k_job = scope.spawn(|| {
                            pad_rows(k_part, HEADS, fed, full_capacity as usize, BF16_ROW_BYTES)
                        });
                        let v_res =
                            pad_rows(v_part, HEADS, fed, full_capacity as usize, BF16_ROW_BYTES);
                        let k_res = k_job.join().map_err(|_| {
                            EngError::BadRequest("Flint full K pad worker panicked".into())
                        })?;
                        Ok::<_, EngError>((k_res?, v_res?))
                    })?;
                    pad_ms += t_pad.elapsed().as_secs_f64() * 1000.0;
                    (
                        Tensor::try_from_host(
                            Dtype::Bf16,
                            vec![HEADS_KV as u32, full_capacity, HEAD_DIM as u32],
                            k_padded,
                        )?,
                        Tensor::try_from_host(
                            Dtype::Bf16,
                            vec![HEADS_KV as u32, full_capacity, HEAD_DIM as u32],
                            v_padded,
                        )?,
                    )
                } else {
                    let first_row = snapshot.first_stored_row(layer).ok_or_else(|| {
                        EngError::BadRequest(format!(
                            "Flint canonical snapshot missing first_stored_row for layer {layer}"
                        ))
                    })?;
                    let kept_len = fed.checked_sub(first_row).ok_or_else(|| {
                        EngError::BadRequest(
                            "Flint canonical snapshot first_stored_row exceeds pos".into(),
                        )
                    })?;
                    let runs = ring_cell_runs(first_row, kept_len, WINDOW as usize);
                    let cut_bytes = HEADS * kept_len * BF16_ROW_BYTES;
                    let k_part = raw.get(cursor..cursor + cut_bytes).ok_or_else(|| {
                        EngError::BadRequest(
                            "Flint canonical snapshot SWA K plane truncated".into(),
                        )
                    })?;
                    cursor += cut_bytes;
                    let v_part = raw.get(cursor..cursor + cut_bytes).ok_or_else(|| {
                        EngError::BadRequest(
                            "Flint canonical snapshot SWA V plane truncated".into(),
                        )
                    })?;
                    cursor += cut_bytes;
                    let t_swa = Instant::now();
                    let rewrap = |part: &[u8]| -> Vec<u8> {
                        let mut ring = vec![0u8; HEADS * WINDOW as usize * BF16_ROW_BYTES];
                        let mut src = 0usize;
                        for head in 0..HEADS {
                            for &(start_cell, row_count) in &runs {
                                let len = row_count * BF16_ROW_BYTES;
                                let dst_off =
                                    (head * WINDOW as usize + start_cell) * BF16_ROW_BYTES;
                                ring[dst_off..dst_off + len].copy_from_slice(&part[src..src + len]);
                                src += len;
                            }
                        }
                        ring
                    };
                    let (k_ring, v_ring) = (rewrap(k_part), rewrap(v_part));
                    swa_ms += t_swa.elapsed().as_secs_f64() * 1000.0;
                    (
                        Tensor::try_from_host(
                            Dtype::Bf16,
                            vec![HEADS_KV as u32, WINDOW, HEAD_DIM as u32],
                            k_ring,
                        )?,
                        Tensor::try_from_host(
                            Dtype::Bf16,
                            vec![HEADS_KV as u32, WINDOW, HEAD_DIM as u32],
                            v_ring,
                        )?,
                    )
                };

                let t_imp = Instant::now();
                let mut imported = k.import_many(&[&k_tensor, &v_tensor])?.into_iter();
                import_ms += t_imp.elapsed().as_secs_f64() * 1000.0;
                planes.push(Some(Plane {
                    key: imported.next().ok_or_else(short)?,
                    value: imported.next().ok_or_else(short)?,
                }));
            }
            if cursor != raw.len() {
                return Err(EngError::BadRequest(
                    "Flint canonical snapshot contains unexpected trailing bytes".into(),
                ));
            }
            if fed >= 1_024 {
                let total_ms = restore_began.elapsed().as_secs_f64() * 1000.0;
                eprintln!(
                    "flint mlx: canonical restore {fed} positions: pad_ms={pad_ms:.1}, swa_ms={swa_ms:.1}, import_ms={import_ms:.1}, total_ms={total_ms:.1}"
                );
            }
            Ok(Self {
                planes,
                pos,
                full_capacity,
                host: HostCopy::default(),
            })
        }
    }

    fn share_planes(planes: &[Option<Plane>]) -> Vec<Option<Plane>> {
        planes
            .iter()
            .map(|slot| {
                slot.as_ref().map(|plane| Plane {
                    key: plane.key.share(),
                    value: plane.value.share(),
                })
            })
            .collect()
    }

    impl Plane {
        #[cfg(test)]
        pub(in crate::family::flint) fn snapshot(
            &self,
            k: &mut MlxKernels,
        ) -> Result<(Tensor, Tensor), EngError> {
            Ok((k.readback(&self.key)?, k.readback(&self.value)?))
        }

        fn new(k: &mut MlxKernels, capacity: u32) -> Result<Self, EngError> {
            // Device zeros - no host staging vector, no import copy, so a
            // full-capacity plane costs no host bandwidth.
            let key = k.kv_zeros(capacity)?;
            let value = k.kv_zeros(capacity)?;
            Ok(Self { key, value })
        }

        /// Moves a full-attention plane into a larger zero plane. The old rows sit entirely below
        /// the new capacity, so one head append moves them. The tail stays zero, exactly as a fresh
        /// allocation would be.
        pub(in crate::family::flint) fn grow(
            self,
            k: &mut MlxKernels,
            target: u32,
        ) -> Result<Self, EngError> {
            let mut grown = Self::new(k, target)?;
            grown.key = append_block(k, grown.key, &self.key, 0)?;
            grown.value = append_block(k, grown.value, &self.value, 0)?;
            k.evaluate(&[&grown.key, &grown.value])?;
            Ok(grown)
        }

        /// Append current K/V, then expose the complete chronological causal window.
        #[cfg(test)]
        pub(in crate::family::flint) fn append(
            k: &mut MlxKernels,
            held: &mut Option<Self>,
            plan: &CacheStep,
            pair: (&ExecutionTensor, &ExecutionTensor),
        ) -> Result<(ExecutionTensor, ExecutionTensor), EngError> {
            let plane = match held.take() {
                Some(plane) => plane,
                None => Self::new(k, plan.capacity)?,
            };
            let key = k.cast(pair.0, Dtype::Bf16)?;
            let value = k.cast(pair.1, Dtype::Bf16)?;
            let key = k.kv_append(plane.key, &key, &[0, plan.slot, 0])?;
            let value = k.kv_append(plane.value, &value, &[0, plan.slot, 0])?;
            // Complete the append before taking views, so no later write aliases attention input.
            k.evaluate(&[&key, &value])?;
            let keys = visible(k, &key, plan)?;
            let values = visible(k, &value, plan)?;
            *held = Some(Self { key, value });
            Ok((keys, values))
        }

        /// Stage what this chunk's attention will read. Two shapes: the default stages an immutable
        /// chronological union (no cache row is overwritten here). The ring-view route (full plane,
        /// unwrapped, one-row, chained commit, flag set) APPENDS the chunk into the plane in place
        /// and returns the whole capacity plane. This route is a write before the reader, not a
        /// write-free staging.
        pub(in crate::family::flint) fn prepare_chunk(
            k: &mut MlxKernels,
            held: &mut Option<Self>,
            plan: &ChunkCachePlan,
            k_rows: &ExecutionTensor,
            v_rows: &ExecutionTensor,
            // The commit that will consume the returned guard (the caller
            // owns this decision): only the chained commit can take the
            // ring-view route, because it alone knows the append already
            // happened when the guard reaches it.
            chained: bool,
        ) -> Result<(ExecutionTensor, ExecutionTensor, ChunkGuard), EngError> {
            for rows in [k_rows, v_rows] {
                if rows.shape() != [4, plan.rows, 128]
                    || !matches!(rows.dtype(), Dtype::F32 | Dtype::Bf16)
                {
                    return Err(EngError::BadRequest(
                        "Flint chunk KV must be floating [4,T,128]".into(),
                    ));
                }
            }
            if (plan.p0 > 0 && held.is_none())
                || held.as_ref().is_some_and(|plane| {
                    plane.key.shape() != [4, plan.step.capacity, 128]
                        || plane.value.shape() != [4, plan.step.capacity, 128]
                })
            {
                return Err(EngError::BadRequest(
                    "Flint chunk cache history/capacity differs".into(),
                ));
            }
            let new_keys = k.cast(k_rows, Dtype::Bf16)?;
            let new_values = k.cast(v_rows, Dtype::Bf16)?;
            let plane = match held.take() {
                Some(plane) => plane,
                None => Self::new(k, plan.step.capacity)?,
            };
            // Ring-view route (the shape of the Qwen3.6 KV path): a full-attention
            // plane whose chunk does not wrap the ring appends its rows in place
            // FIRST and hands attention the plane; shared_attention passes
            // len = p0+1 separately from the plane's row count, and rows at or
            // beyond len are masked or skipped, so retired ring rows are never
            // read. Safety is MLX functional semantics, not geometry alone:
            // kv_append donates in place only when the handle is unique (a copy
            // otherwise), rows at or beyond len are never read, and the async
            // chain's group-boundary roots still evaluate the plane each four
            // layers, so the next step's append finds the handle unique.
            //
            // When FIFI_FLINT_MLX_DECODE_ATTN arms for this process, attention
            // instead gets the PREFIX SLICE [0, len); flag off keeps the
            // whole-plane share bit for bit. The slice is a zero-copy view for
            // the vendor kernel (MLX vector-mode SDPA accepts batch-1,
            // D-stride-1 planes without copying, and the never-wrap invariant
            // makes rows [0, len) the valid chronological history), it turns
            // len into the handed plane's own row count so the existing
            // s <= kv_len guard admits the vendor route, and its bytes match
            // the ring-OFF union arm exactly. The flash kernel WOULD copy that
            // same slice (its metal_kernel API pins ensure_row_contiguous), so
            // the slice arms only with the vendor predicate.
            let capacity = plane.key.shape()[1];
            let routes = crate::family::flint::mlx_forward::ring_view_routes(
                crate::family::flint::mlx_forward::RingViewGeometry {
                    full: plan.step.rope.is_none(),
                    wrapped: plan.p0 + plan.rows > capacity,
                    one_row: plan.rows == 1,
                    chained,
                },
            );
            if routes {
                let key = append_block(k, plane.key, &new_keys, plan.p0)?;
                let value = append_block(k, plane.value, &new_values, plan.p0)?;
                let armed = crate::kernels::mlx::decode_attn_flagged();
                let (keys, values) =
                    match vendor_decode_slice_len(plan.p0, plan.rows, capacity, armed) {
                        Some(len) => (
                            k.slice(&key, &[0, 0, 0], &[4, len, 128])?,
                            k.slice(&value, &[0, 0, 0], &[4, len, 128])?,
                        ),
                        None => (key.share(), value.share()),
                    };
                return Ok((
                    keys,
                    values,
                    ChunkGuard {
                        plane: Plane { key, value },
                        new_keys,
                        new_values,
                        plan: plan.clone(),
                        prepended: true,
                    },
                ));
            }
            let keys = chunk_union(k, &plane.key, &new_keys, plan)?;
            let values = chunk_union(k, &plane.value, &new_values, plan)?;
            Ok((
                keys,
                values,
                ChunkGuard {
                    plane,
                    new_keys,
                    new_values,
                    plan: plan.clone(),
                    prepended: false,
                },
            ))
        }

        /// The tensors a group-boundary evaluate must root: the appended key
        /// and value planes (async chain).
        pub(in crate::family::flint) fn append_roots(&self) -> [&ExecutionTensor; 2] {
            [&self.key, &self.value]
        }

        /// Complete every query consumer before the first bulk cache write.
        pub(in crate::family::flint) fn commit_chunk(
            k: &mut MlxKernels,
            held: &mut Option<Self>,
            guard: ChunkGuard,
            consumed: &ExecutionTensor,
        ) -> Result<(), EngError> {
            if held.is_some() {
                return Err(EngError::BadRequest(
                    "Flint chunk guard has no vacant cache slot".into(),
                ));
            }
            if guard.prepended {
                return Err(EngError::BadRequest(
                    "ring-view chunk met the fenced commit".into(),
                ));
            }
            k.evaluate(&[consumed])?;
            let key = append_block(k, guard.plane.key, &guard.new_keys, guard.plan.p0)?;
            let value = append_block(k, guard.plane.value, &guard.new_values, guard.plan.p0)?;
            k.evaluate(&[&key, &value])?;
            *held = Some(Self { key, value });
            Ok(())
        }

        /// Async chain: the one-row commit with no host-ordered fences. Instead of the two
        /// evaluates above, each append carries a graph edge on this layer's union views
        /// (`depended_update`). Thus MLX orders the in-place plane write after every pending reader
        /// inside the graph. The forward loop roots the accumulated graph at each group boundary.
        /// The donate semantics of `kv_append` are unchanged.
        pub(in crate::family::flint) fn commit_chunk_chained(
            k: &mut MlxKernels,
            held: &mut Option<Self>,
            guard: ChunkGuard,
            union_keys: &ExecutionTensor,
            union_values: &ExecutionTensor,
        ) -> Result<(), EngError> {
            if held.is_some() {
                return Err(EngError::BadRequest(
                    "Flint chunk guard has no vacant cache slot".into(),
                ));
            }
            if guard.prepended {
                // The ring-view path appended inside `prepare_chunk`; the
                // depended-update ordering duty does not apply because the
                // append precedes every reader of this step's view (MLX
                // functional semantics), so only re-arm the held plane.
                *held = Some(guard.plane);
                return Ok(());
            }
            let new_keys = depended_update(k, &guard.new_keys, union_keys)?;
            let new_values = depended_update(k, &guard.new_values, union_values)?;
            let key = append_block(k, guard.plane.key, &new_keys, guard.plan.p0)?;
            let value = append_block(k, guard.plane.value, &new_values, guard.plan.p0)?;
            *held = Some(Self { key, value });
            Ok(())
        }
    }

    #[cfg(test)]
    fn visible(
        k: &mut MlxKernels,
        plane: &ExecutionTensor,
        plan: &CacheStep,
    ) -> Result<ExecutionTensor, EngError> {
        let first = k.slice(plane, &[0, plan.first.start, 0], &[4, plan.first.end, 128])?;
        if plan.second.is_empty() {
            return Ok(first);
        }
        let second = k.slice(plane, &[0, 0, 0], &[4, plan.second.end, 128])?;
        k.concatenate(&[&first, &second], 1)
    }

    // Retain the immutable union until its consumer completes before ring writes.
    pub(in crate::family::flint) struct ChunkGuard {
        plane: Plane,
        new_keys: ExecutionTensor,
        new_values: ExecutionTensor,
        plan: ChunkCachePlan,
        /// The ring-view path appended this chunk into the plane inside `prepare_chunk` (before the
        /// reader). The chained commit then only re-arms the held plane instead of appending again.
        prepended: bool,
    }

    fn chunk_union(
        k: &mut MlxKernels,
        old: &ExecutionTensor,
        new: &ExecutionTensor,
        plan: &ChunkCachePlan,
    ) -> Result<ExecutionTensor, EngError> {
        let origin = if plan.step.rope.is_some() {
            plan.p0.saturating_sub(WINDOW - 1)
        } else {
            0
        };
        let rows = plan.p0 - origin;
        if rows == 0 {
            return Ok(new.share());
        }
        let start = origin % plan.step.capacity;
        let first = rows.min(plan.step.capacity - start);
        let head = k.slice(old, &[0, start, 0], &[4, start + first, 128])?;
        let history = if first == rows {
            head
        } else {
            let tail = k.slice(old, &[0, 0, 0], &[4, rows - first, 128])?;
            k.concatenate(&[&head, &tail], 1)?
        };
        #[cfg(all(
            test,
            feature = "native-fault-qualification",
            target_os = "macos",
            target_arch = "aarch64"
        ))]
        note_plane_copy("union_head_tail", plan.step.rope.is_some(), rows, plan.p0);
        #[cfg(all(
            test,
            feature = "native-fault-qualification",
            target_os = "macos",
            target_arch = "aarch64"
        ))]
        note_plane_copy(
            "union_concat",
            plan.step.rope.is_some(),
            rows + plan.rows,
            plan.p0,
        );
        k.concatenate(&[&history, new], 1)
    }

    /// Graph-ordered dependency for the chained commit: route the update rows through a
    /// concatenate. The concatenate also names a real one-row slice of `reader` (the union view
    /// this layer's attention reads). Then slice the update rows back out. The pass-through
    /// concat+slice pair copies the update bytes verbatim (bitwise identity). However, every
    /// consumer of the result — the plane append — now waits for the reader's graph, which is
    /// what the two host-ordered fences in `commit_chunk` guaranteed. The adapter's slice validator
    /// rejects empty ranges, so the edge must name a real row. The union always has at least the
    /// update's own rows, so `end >= 1`.
    fn depended_update(
        k: &mut MlxKernels,
        rows: &ExecutionTensor,
        reader: &ExecutionTensor,
    ) -> Result<ExecutionTensor, EngError> {
        let total = rows.shape()[1];
        let end = reader.shape()[1];
        let last = k.slice(reader, &[0, end - 1, 0], &[4, end, 128])?;
        // window flag unknown here; the update rows are small either way.
        #[cfg(all(
            test,
            feature = "native-fault-qualification",
            target_os = "macos",
            target_arch = "aarch64"
        ))]
        crate::family::flint::mlx_state::note_plane_copy("depended_update", false, total + 1, 0);
        let joined = k.concatenate(&[rows, &last], 1)?;
        k.slice(&joined, &[0, 0, 0], &[4, total, 128])
    }

    fn append_block(
        k: &mut MlxKernels,
        target: ExecutionTensor,
        rows: &ExecutionTensor,
        start: u32,
    ) -> Result<ExecutionTensor, EngError> {
        let capacity = target.shape()[1];
        let total = rows.shape()[1];
        let count = total.min(capacity);
        let skip = total - count;
        let slot = (start + skip) % capacity;
        let first = count.min(capacity - slot);
        let head = k.slice(rows, &[0, skip, 0], &[4, skip + first, 128])?;
        #[cfg(all(
            test,
            feature = "native-fault-qualification",
            target_os = "macos",
            target_arch = "aarch64"
        ))]
        crate::family::flint::mlx_state::note_plane_copy("kv_append_head", false, first, start);
        let target = k.kv_append(target, &head, &[0, slot, 0])?;
        if first == count {
            return Ok(target);
        }
        let tail = k.slice(rows, &[0, skip + first, 0], &[4, total, 128])?;
        #[cfg(all(
            test,
            feature = "native-fault-qualification",
            target_os = "macos",
            target_arch = "aarch64"
        ))]
        crate::family::flint::mlx_state::note_plane_copy(
            "kv_append_tail",
            false,
            count - first,
            start,
        );
        k.kv_append(target, &tail, &[0, 0, 0])
    }
}

/// Capacity that satisfies `need_end` rows: the need rounded up to 4096 rows, at least a doubling
/// of `current`, capped at `limit`. Callers must reject `need_end > limit` before use.
/// `need_end <= current` never asks.
pub(in crate::family::flint) fn capacity_target(need_end: u32, current: u32, limit: u32) -> u32 {
    let rounded = need_end.div_ceil(4096) * 4096;
    rounded.max(current.max(1) * 2).min(limit)
}

/// Capacity for a fresh request with a known output limit. The final token is pending, so it enters
/// the KV planes only through a later request that feeds it.
pub(super) fn initial_request_capacity(
    prompt_tokens: usize,
    completion_limit: Option<u32>,
    context_limit: u32,
) -> u32 {
    let Some(completion_limit) = completion_limit else {
        return 0;
    };
    let prompt_tokens = u32::try_from(prompt_tokens).unwrap_or(u32::MAX);
    let rows = prompt_tokens
        .saturating_add(completion_limit)
        .saturating_sub(1);
    crate::family::mlx_kv::compact_capacity(rows, context_limit)
}

#[test]
fn request_capacity_covers_fed_rows_within_context() {
    assert_eq!(initial_request_capacity(1, Some(0), 32768), 0);
    assert_eq!(initial_request_capacity(256, None, 32768), 0);
    assert_eq!(initial_request_capacity(257, Some(0), 32768), 256);
    assert_eq!(initial_request_capacity(1017, Some(8), 32768), 1024);
    assert_eq!(initial_request_capacity(1017, Some(9), 32768), 2048);
    assert_eq!(initial_request_capacity(1017, Some(24), 32768), 2048);
    assert_eq!(initial_request_capacity(1017, Some(u32::MAX), 8192), 8192);
}

#[cfg(all(feature = "native-mlx", target_os = "macos", target_arch = "aarch64"))]
pub(super) fn compact_kv_flagged() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var_os("FIFI_FLINT_MLX_COMPACT_KV").is_some_and(|value| value == "1")
    })
}

/// The prefix-slice row count vendor decode reads instead of the whole ring-view plane. The count
/// is the visible length INCLUDING the row just appended (p0 + rows), or `None` to keep the
/// whole-plane share. The function also returns `None` for an exactly full plane (the slice would
/// be the plane itself). The function does the same for a process without an armed vendor flag. The
/// reason is that flash must never meet the strided slice: it copies what the vendor kernel takes
/// as a view. Pure so tests can pin the bounds without MLX arrays.
pub(in crate::family::flint) fn vendor_decode_slice_len(
    p0: u32,
    rows: u32,
    capacity: u32,
    armed: bool,
) -> Option<u32> {
    debug_assert!(
        p0 + rows <= capacity,
        "the ring-view arm only serves unwrapped chunks"
    );
    (armed && p0 + rows < capacity).then_some(p0 + rows)
}

#[cfg(all(feature = "native-mlx", target_os = "macos", target_arch = "aarch64"))]
pub(super) use native::{Plane, PrefixSnapshot, State};

#[cfg(all(
    test,
    feature = "native-mlx",
    target_os = "macos",
    target_arch = "aarch64"
))]
#[path = "mlx_state_tests.rs"]
mod native_tests;

#[cfg(all(
    test,
    feature = "native-mlx",
    target_os = "macos",
    target_arch = "aarch64"
))]
#[path = "mlx_chunk_cache_tests.rs"]
mod chunk_native_tests;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn capacity_target_rounds_to_4096_doubles_then_caps() {
        assert_eq!(capacity_target(1, 0, 32768), 4096);
        assert_eq!(capacity_target(4096, 0, 32768), 4096);
        assert_eq!(capacity_target(4097, 0, 32768), 8192);
        assert_eq!(capacity_target(8193, 8192, 32768), 16384);
        assert_eq!(capacity_target(8193, 8192, 8192), 8192);
        assert_eq!(capacity_target(30000, 16384, 32768), 32768);
        assert_eq!(capacity_target(32768, 0, 32768), 32768);
        assert_eq!(capacity_target(5000, 0, 8192), 8192);
    }

    #[test]
    fn vendor_decode_slice_len_bounds() {
        assert_eq!(vendor_decode_slice_len(4095, 1, 8192, true), Some(4096));
        assert_eq!(vendor_decode_slice_len(4096, 1, 8192, true), Some(4097));
        assert_eq!(vendor_decode_slice_len(8191, 1, 8192, true), None);
        assert_eq!(vendor_decode_slice_len(4095, 1, 8192, false), None);
    }

    #[test]
    fn local_cache_wraps_513_cells_and_keeps_current_token() {
        for (pos, slot, first, second) in [
            (0, 0, 0..1, 0..0),
            (512, 512, 0..513, 0..0),
            (513, 0, 1..513, 0..1),
            (514, 1, 2..513, 0..2),
            (1025, 512, 0..513, 0..0),
            (1026, 0, 1..513, 0..1),
        ] {
            let plan = CacheStep::new(2, pos).unwrap();
            assert_eq!(plan.capacity, 513);
            assert_eq!(plan.slot, slot);
            assert_eq!(plan.first, first);
            assert_eq!(plan.second, second);
            assert_eq!(plan.rope, Some(pos));
        }
    }

    #[test]
    fn full_layers_have_no_rope_and_keep_the_whole_prefix() {
        let limit = context_limit();
        for layer in [0, 1, 5, 9, 13, 17, 21, 25, 29, 33, 37, 41, 45, 48] {
            let plan = CacheStep::new(layer, limit - 1).unwrap();
            assert_eq!(plan.capacity, limit);
            assert_eq!(plan.slot, limit - 1);
            assert_eq!(plan.first, 0..limit);
            assert!(plan.second.is_empty());
            assert_eq!(plan.rope, None);
        }
        assert!(matches!(
            CacheStep::new(2, limit),
            Err(EngError::ContextLimit(_))
        ));
        assert!(matches!(
            CacheStep::new(49, 0),
            Err(EngError::BadRequest(_))
        ));
    }

    #[test]
    fn canonical_mlx_step_state_layout_prices_all_49_layers_and_rejects_foreign_shapes() {
        use crate::family::step::snapshot::StateSnapshot;

        let shape = mlx_canonical_snapshot_shape().unwrap();
        assert_eq!(shape.visits.len(), LAYERS);
        assert_eq!(shape.recurrent_kind, None);
        assert_eq!(
            shape.position_encoding,
            Some(PositionEncoding::rotary(
                128,
                10_000.0,
                1.0,
                0,
                [0, 0, 0],
                None
            ))
        );
        let full_count = shape.visits.iter().filter(|v| v.window.is_none()).count();
        let swa_count = shape.visits.iter().filter(|v| v.window.is_some()).count();
        assert_eq!(full_count, FULL_LAYERS.len());
        assert_eq!(swa_count, LAYERS - FULL_LAYERS.len());
        for (layer, visit) in shape.visits.iter().enumerate() {
            assert_eq!(visit.k_format, KvFormat::Bf16);
            assert_eq!(visit.v_format, Some(KvFormat::Bf16));
            assert_eq!(
                visit.row_shape,
                KvRowShape {
                    heads_kv: 4,
                    head_dim: 128,
                }
            );
            if FULL_LAYERS.contains(&(layer as u64)) {
                assert!(visit.window.is_none());
            } else {
                let win = visit.window.unwrap();
                assert_eq!(win.window, WINDOW as usize);
                assert_eq!(win.rollback_slack, 0);
            }
        }

        // Exact byte accounting across progressive 8K / 32K / 128K / 256K full-layer capacities.
        const LAYER_ROW_BYTES: u64 = 2 * 4 * 128 * 2; // K+V, 4 heads, dim 128, BF16 = 2,048 B/row
        for cap in [513usize, 8_192, 32_768, 131_072, 262_144] {
            let layout = mlx_step_state_layout(cap).unwrap();
            let expected =
                14 * cap as u64 * LAYER_ROW_BYTES + 35 * u64::from(WINDOW) * LAYER_ROW_BYTES;
            assert_eq!(layout.standalone_bytes().unwrap(), expected);
        }
        assert!(matches!(
            mlx_step_state_layout(CONTEXT_CEILING as usize + 1),
            Err(EngError::BadRequest(_))
        ));

        // Fail-closed cross-backend check: CUDA F16 Flint shape must be refused by MLX BF16 shape.
        let mut cuda_f16_shape = shape.clone();
        for visit in &mut cuda_f16_shape.visits {
            visit.k_format = KvFormat::F16;
            visit.v_format = Some(KvFormat::F16);
        }
        let f16_bytes = cuda_f16_shape.bytes(16).unwrap();
        let f16_snap = StateSnapshot::from_parts(cuda_f16_shape, 16, vec![0u8; f16_bytes]).unwrap();
        assert!(matches!(
            f16_snap.check_shape(&shape),
            Err(EngError::BadRequest(_))
        ));
    }
}

#[cfg(test)]
mod limit_tests {
    use super::*;

    #[test]
    fn with_limit_matches_the_default_limit() {
        let a = CacheStep::new(0, 4_000).unwrap();
        let b = CacheStep::with_limit(0, 4_000, context_limit()).unwrap();
        assert_eq!(a.capacity, b.capacity);
        assert_eq!(a.slot, b.slot);
        assert_eq!(a.first, b.first);
        assert_eq!(a.second, b.second);
        assert_eq!(a.rope, b.rope);
    }

    #[test]
    fn a_raised_limit_raises_only_the_full_layers() {
        let full = CacheStep::with_limit(0, 100_000, 131_072).unwrap();
        assert_eq!(full.capacity, 131_072);
        let swa_layer = (0..49)
            .find(|l| !FULL_LAYERS.contains(&(*l as u64)))
            .unwrap();
        let swa = CacheStep::with_limit(swa_layer, 100_000, 131_072).unwrap();
        assert_eq!(swa.capacity, WINDOW);
        assert!(swa.rope.is_some());
        assert!(full.rope.is_none());
    }

    #[test]
    fn the_ceiling_and_floor_refuse() {
        assert!(CacheStep::with_limit(0, 0, 262_145).is_err());
        assert!(CacheStep::with_limit(0, 0, 512).is_err());
        assert!(CacheStep::with_limit(0, 131_072, 131_072).is_err());
        assert!(CacheStep::with_limit(49, 0, 131_072).is_err());
    }

    #[test]
    fn a_chunk_plan_derives_its_last_row_step() {
        let plan = ChunkCachePlan::new(0, 4_000, 512, 8_192).unwrap();
        assert_eq!(plan.p0, 4_000);
        assert_eq!(plan.rows, 512);
        assert_eq!(plan.step.capacity, 8_192, "the full layer's capacity");
        let swa_layer = (0..49)
            .find(|l| !FULL_LAYERS.contains(&(*l as u64)))
            .unwrap();
        let plan = ChunkCachePlan::new(swa_layer, 4_000, 512, 8_192).unwrap();
        assert_eq!(plan.step.capacity, WINDOW, "the SWA layer keeps the ring");
    }

    #[test]
    fn a_chunk_plan_refuses_bad_bounds() {
        assert!(ChunkCachePlan::new(0, 0, 0, 8_192).is_err(), "zero rows");
        assert!(
            ChunkCachePlan::new(0, 0, 1_025, 8_192).is_err(),
            "beyond 1024"
        );
        assert!(
            ChunkCachePlan::new(0, 8_000, 512, 8_192).is_err(),
            "the chunk would pass the limit"
        );
    }
}
