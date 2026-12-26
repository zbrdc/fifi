//! Shared specialist arena state layout and stream-ordered device I/O projected from canonical
//! [`StepStateLayout`].
//!
//! Specialist single-allocation CUDA steps (such as QSA + DeltaNet + PLE hybrids) describe their
//! recurrent, sparse-attention, and auxiliary ring geometry once through [`StepStateLayout`], and
//! [`ArenaStatePlan`] packs the resulting slots end-to-end into a `CudaContext::arena` allocation
//! with checked tensor views, fixed-state boundary read/write, and canonical [`StateSnapshot`]
//! export/import (`step-state-v2`).

use crate::EngError;
#[cfg(all(feature = "native-cuda", target_os = "linux"))]
use crate::family::{
    AttentionKind,
    graph_state::book::StateBook,
    kv_disk::KvCacheSettings,
    session_park::{
        AnchorKind, AttentionVisitKind, DeviceRingPlaneLayout, DeviceRingVisit, RecurrentKind,
        SessionParkMode, SessionParkStore,
    },
    step::{
        layout::StepStateLayout,
        snapshot::{SnapshotShape, StateSnapshot},
    },
};
use crate::family::{
    kv_format::{KvFormat, KvRowShape},
    mem::moe_context::KvGeometry,
    state_words::{STATE_ALIGN, Word},
    step::layout::{AttentionSpec, QsaIndexFormat, QsaIndexerSpec},
};
#[cfg(all(feature = "native-cuda", target_os = "linux"))]
use crate::kernels::cuda::{
    ArenaPlan, ArenaTensor, CudaContext, DeviceArena, DeviceRange, DeviceStream, plan_arena,
    resident::step_params::POS_MAX,
};
#[cfg(all(feature = "native-cuda", target_os = "linux"))]
use crate::tokenizer::TokenizerIdentity;
#[cfg(all(feature = "native-cuda", target_os = "linux"))]
use std::sync::atomic::AtomicBool;

/// The words block: one 256-byte aligned slot per persistent control word.
pub(crate) const WORDS_BYTES: usize = Word::PrefillStatus.offset() + STATE_ALIGN;
pub(crate) const WORD_STEP_PARAMS: usize = Word::StepParams.offset();
pub(crate) const WORD_RESULT_PAIR: usize = Word::ResultPair.offset();
pub(crate) const WORD_PREFILL_STATUS: usize = Word::PrefillStatus.offset();

const _: () = assert!(WORDS_BYTES == 768);

pub(crate) use crate::family::step::layout::ArenaStateSlot;

/// Element storage width for sparse-attention K/V planes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum QsaCacheStorage {
    /// Standard fp16 storage (`attn_prep` -> `qsa_attn`).
    F16,
    /// Unrounded f32 storage (`attn_prep` -> `qsa_attn_exact`).
    F32,
}

impl QsaCacheStorage {
    /// Bytes per stored K or V element.
    pub(crate) const fn element_bytes(self) -> usize {
        match self {
            Self::F16 => 2,
            Self::F32 => 4,
        }
    }

    /// Canonical [`KvFormat`] corresponding to this storage mode.
    pub(crate) const fn kv_format(self) -> KvFormat {
        match self {
            Self::F16 => KvFormat::F16,
            Self::F32 => KvFormat::F32,
        }
    }
}

/// Shared QSA resident kernel capability limits (`qsa_index.h`, `qsa_attn.h`).
#[allow(dead_code, reason = "used by native-cuda QSA model consumers")]
pub(crate) const QSA_HEAD_DIM: usize = 256;
#[allow(dead_code, reason = "used by native-cuda QSA model consumers")]
pub(crate) const QSA_MAX_IDX_DIM: usize = 1024;
#[allow(dead_code, reason = "used by native-cuda QSA model consumers")]
pub(crate) const QSA_MAX_QUERY_FLOATS: usize = 8192;
#[allow(dead_code, reason = "used by native-cuda QSA model consumers")]
pub(crate) const QSA_MAX_RATIO: usize = 64;
#[allow(dead_code, reason = "used by native-cuda QSA model consumers")]
pub(crate) const QSA_MAX_GROUP: usize = 32;

/// Model-agnostic QSA sparse-attention and indexer geometry shared across planning, state layout,
/// and execution.
#[allow(dead_code, reason = "used by native-cuda QSA model consumers")]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct QsaGeometry {
    pub(crate) cached_layers: usize,
    pub(crate) heads_kv: usize,
    pub(crate) head_dim: usize,
    pub(crate) idx_dim: usize,
    pub(crate) ratio: usize,
    pub(crate) heads_q: usize,
    pub(crate) idx_heads: usize,
    pub(crate) budget: usize,
}

#[allow(dead_code, reason = "used by native-cuda QSA model consumers")]
impl QsaGeometry {
    /// Validates `self` against the shared QSA resident CUDA kernel capability limits.
    pub(crate) fn validate_kernel_limits(self, owner: &str) -> Result<Self, EngError> {
        let bad = |detail: String| EngError::BadRequest(format!("{owner}: {detail}"));
        if self.head_dim != QSA_HEAD_DIM {
            return Err(bad(format!(
                "the QSA attention takes heads of {QSA_HEAD_DIM} values, got {}",
                self.head_dim
            )));
        }
        if !(32..=QSA_MAX_IDX_DIM).contains(&self.idx_dim)
            || !self.idx_dim.is_multiple_of(32)
            || self.idx_heads.saturating_mul(self.idx_dim) > QSA_MAX_QUERY_FLOATS
            || !(1..=QSA_MAX_RATIO).contains(&self.ratio)
            || self.heads_kv == 0
            || self.heads_q / self.heads_kv > QSA_MAX_GROUP
        {
            return Err(bad(format!(
                "the QSA kernels take an indexer head of a multiple of 32 up to {QSA_MAX_IDX_DIM}, \
                 at most {QSA_MAX_QUERY_FLOATS} query values, a ratio of 1 to {QSA_MAX_RATIO} and \
                 at most {QSA_MAX_GROUP} query heads per kv head, got idx_dim {}, \
                 idx_heads {}, ratio {}, heads_q {}, heads_kv {}",
                self.idx_dim, self.idx_heads, self.ratio, self.heads_q, self.heads_kv
            )));
        }
        if self.ratio == 0 || !(self.idx_dim * size_of::<f32>()).is_multiple_of(self.ratio) {
            return Err(bad(format!(
                "the indexer key of {} f32 values does not divide over {} positions",
                self.idx_dim, self.ratio
            )));
        }
        Ok(self)
    }

    pub(crate) const fn q_width(&self) -> usize {
        self.heads_q * self.head_dim
    }

    pub(crate) const fn kv_width(&self) -> usize {
        self.heads_kv * self.head_dim
    }

    pub(crate) const fn idx_proj(&self) -> usize {
        (self.idx_heads + 1) * self.idx_dim
    }

    pub(crate) const fn proj_ld(&self) -> usize {
        2 * self.q_width() + 2 * self.kv_width() + self.idx_proj()
    }

    pub(crate) const fn budget_blocks(&self) -> usize {
        self.budget / self.ratio
    }

    pub(crate) const fn cap_blocks(&self, positions: usize) -> usize {
        positions.div_ceil(self.ratio)
    }

    pub(crate) fn kv_geometry(&self) -> Result<KvGeometry, EngError> {
        let wide = |value: usize| u64::try_from(value).map_err(|_| overflow());
        Ok(KvGeometry {
            cached_layers: wide(self.cached_layers)?,
            heads_kv: wide(self.heads_kv)?,
            head_dim: wide(self.head_dim)?,
            idx_dim: wide(self.idx_dim)?,
            ratio: wide(self.ratio)?,
        })
    }

    pub(crate) fn attention_spec(
        &self,
        qsa_cache: QsaCacheStorage,
        index_format: QsaIndexFormat,
    ) -> Result<AttentionSpec, EngError> {
        let indexer = QsaIndexerSpec::with_format(
            u32::try_from(self.ratio).map_err(|_| overflow())?,
            u32::try_from(self.idx_dim).map_err(|_| overflow())?,
            index_format,
        )?;
        Ok(AttentionSpec::uniform(
            qsa_cache.kv_format(),
            KvRowShape {
                heads_kv: u64::try_from(self.heads_kv).map_err(|_| overflow())?,
                head_dim: u64::try_from(self.head_dim).map_err(|_| overflow())?,
            },
            None,
        )
        .with_indexer(indexer))
    }
}

/// Fixed and context-dependent byte accounting of an [`ArenaStatePlan`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ArenaStateBytes {
    pub(crate) positions: usize,
    /// Indexer key blocks per QSA layer (`ceil(positions / ratio)`).
    pub(crate) cap_blocks: usize,
    /// Recurrent state and conv ring bytes across all DeltaNet layers.
    pub(crate) delta_state_bytes: usize,
    /// QSA raw-key rings, auxiliary PLE ring, and persistent words block.
    pub(crate) other_fixed_bytes: usize,
    /// K and V planes across all QSA layers.
    pub(crate) kv_bytes: usize,
    /// Pooled indexer keys across all QSA layers.
    pub(crate) index_key_bytes: usize,
    /// K/V plus pooled indexer bytes per logical position.
    pub(crate) bytes_per_position: usize,
    /// Total aligned arena allocation bytes.
    pub(crate) arena_bytes: usize,
}

impl ArenaStateBytes {
    /// Fixed session bytes independent of sequence length.
    pub(crate) const fn fixed_bytes(&self) -> usize {
        self.delta_state_bytes + self.other_fixed_bytes
    }

    /// Sequence-dependent session bytes (`kv_bytes + index_key_bytes`).
    pub(crate) const fn context_bytes(&self) -> usize {
        self.kv_bytes + self.index_key_bytes
    }
}

#[allow(
    dead_code,
    reason = "used by native-cuda ArenaStatePlan and host tests"
)]
fn overflow() -> EngError {
    EngError::MemoryPlan("arena state plan: a size overflows".to_owned())
}

#[allow(
    dead_code,
    reason = "used by native-cuda ArenaStatePlan and host tests"
)]
fn refuse(detail: String) -> EngError {
    EngError::BadRequest(format!("arena state plan: {detail}"))
}

#[allow(unused_imports)]
pub(crate) use crate::family::step::snapshot::{
    HOST_PLE_HEADER_BYTES, HOST_PLE_MAX_HISTORY, host_ple_tail_bytes, pack_host_ple_tail,
    pack_resume_ple_parts, unpack_host_ple_tail, unpack_resume_ple_parts,
};

/// Validated specialist arena state plan backed by canonical [`StepStateLayout`].
#[cfg(all(feature = "native-cuda", target_os = "linux"))]
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ArenaStatePlan {
    layout: StepStateLayout,
    layers: Vec<AttentionKind>,
    slots: Vec<(ArenaStateSlot, usize)>,
    arena: ArenaPlan,
}

#[cfg(all(feature = "native-cuda", target_os = "linux"))]
impl ArenaStatePlan {
    /// Projects a validated [`StepStateLayout`] and per-layer mixer list onto a single
    /// non-aliasing `DeviceArena` plan.
    pub(crate) fn from_layout(
        layout: StepStateLayout,
        layers: &[AttentionKind],
    ) -> Result<Self, EngError> {
        layout.verify_layout()?;
        let positions = layout.rows();
        if positions == 0 || positions > POS_MAX as usize {
            return Err(refuse(format!(
                "a context of {positions} positions is outside 1..={POS_MAX}"
            )));
        }
        let rec = layout.recurrent();
        let attn = layout.attention();
        let mut slots = Vec::with_capacity(rec.slots * 2 + attn.len() * 4 + 2);
        let mut delta_idx = 0usize;
        let mut attn_idx = 0usize;

        for (layer, kind) in layers.iter().enumerate() {
            match kind {
                AttentionKind::DeltaNet => {
                    if delta_idx >= rec.slots {
                        return Err(refuse(format!(
                            "layer {layer} exceeds {} recurrent slots in layout",
                            rec.slots
                        )));
                    }
                    slots.push((ArenaStateSlot::DeltaRec(layer), rec.record_slot_bytes));
                    slots.push((ArenaStateSlot::DeltaConv(layer), rec.ring_slot_bytes));
                    delta_idx += 1;
                }
                AttentionKind::Qsa => {
                    let visit = attn.get(attn_idx).ok_or_else(|| {
                        refuse(format!(
                            "layer {layer} exceeds {} attention visits in layout",
                            attn.len()
                        ))
                    })?;
                    if visit.indexer.is_none() {
                        return Err(refuse(format!(
                            "QSA layer {layer} visit {attn_idx} lacks QsaIndexerSpec in layout"
                        )));
                    }
                    slots.push((ArenaStateSlot::QsaK(layer), visit.k_plane_bytes));
                    slots.push((ArenaStateSlot::QsaV(layer), visit.v_plane_bytes));
                    slots.push((ArenaStateSlot::QsaIndexKeys(layer), visit.index_key_bytes));
                    slots.push((ArenaStateSlot::QsaRawRing(layer), visit.raw_ring_bytes));
                    attn_idx += 1;
                }
                AttentionKind::Full | AttentionKind::Sliding => {
                    return Err(refuse(format!(
                        "layer {layer} uses dense attention ({kind:?}), unsupported in QSA arena plan"
                    )));
                }
            }
        }
        if delta_idx != rec.slots || attn_idx != attn.len() {
            return Err(refuse(format!(
                "layer count mismatch: consumed {delta_idx}/{} recurrent and {attn_idx}/{} attention visits",
                rec.slots,
                attn.len()
            )));
        }
        if layout.extra_fixed().bytes > 0 {
            slots.push((ArenaStateSlot::PleRing, layout.extra_fixed().bytes));
        }
        slots.push((ArenaStateSlot::Words, WORDS_BYTES));
        let arena = plan_arena(&Self::arena_tensors_of(&slots))?;
        Ok(Self {
            layout,
            layers: layers.to_vec(),
            slots,
            arena,
        })
    }

    fn arena_tensors_of(slots: &[(ArenaStateSlot, usize)]) -> Vec<ArenaTensor> {
        slots
            .iter()
            .map(|&(_, bytes)| ArenaTensor {
                bytes,
                first: 0,
                last: 0,
            })
            .collect()
    }

    /// Canonical [`StepStateLayout`] backing this arena plan.
    pub(crate) fn layout(&self) -> &StepStateLayout {
        &self.layout
    }

    /// Storage format of the pooled QSA indexer keys carried by this state plan.
    pub(crate) fn qsa_index_format(&self) -> crate::family::step::layout::QsaIndexFormat {
        self.layout
            .attention()
            .iter()
            .find_map(|visit| visit.indexer.map(|spec| spec.format))
            .unwrap_or(crate::family::step::layout::QsaIndexFormat::F32)
    }

    /// Canonical [`SnapshotShape`] (`step-state-v2`) derived from [`Self::layout`].
    pub(crate) fn snapshot_shape(&self) -> Result<SnapshotShape, EngError> {
        SnapshotShape::from_layout(&self.layout, 0)
    }

    /// Canonical [`SnapshotShape`] (`step-state-v2`) extended with `tail_bytes` of host-carried
    /// fixed state (such as Flash-Next's host PLE history and ring mirror).
    pub(crate) fn snapshot_shape_with_tail(
        &self,
        tail_bytes: usize,
    ) -> Result<SnapshotShape, EngError> {
        self.snapshot_shape()?.with_extra_fixed_tail(tail_bytes)
    }

    /// Tensor descriptors for `CudaContext::arena`, in slot order.
    pub(crate) fn arena_tensors(&self) -> Vec<ArenaTensor> {
        Self::arena_tensors_of(&self.slots)
    }

    pub(crate) fn positions(&self) -> usize {
        self.layout.rows()
    }

    pub(crate) fn slots(&self) -> &[(ArenaStateSlot, usize)] {
        &self.slots
    }

    pub(crate) fn index(&self, slot: ArenaStateSlot) -> Option<usize> {
        self.slots.iter().position(|&(found, _)| found == slot)
    }

    pub(crate) const fn is_position_state(slot: ArenaStateSlot) -> bool {
        slot.is_position_state()
    }

    pub(crate) fn placement(&self, slot: ArenaStateSlot) -> Option<(usize, usize)> {
        let index = self.index(slot)?;
        Some((self.arena.offsets[index], self.slots[index].1))
    }

    pub(crate) fn arena_bytes(&self) -> usize {
        self.arena.total
    }

    /// Bookkeeping book starting `Poisoned` until the first reset.
    pub(in crate::family) fn new_book(&self, owner: u64) -> StateBook {
        StateBook::new(self.positions(), owner)
    }

    /// Component byte breakdown derived from the planned slots and canonical layout.
    pub(crate) fn bytes(&self) -> Result<ArenaStateBytes, EngError> {
        let (mut delta, mut other, mut kv, mut keys) = (0usize, 0usize, 0usize, 0usize);
        for &(slot, bytes) in &self.slots {
            let part = match slot {
                ArenaStateSlot::DeltaRec(_) | ArenaStateSlot::DeltaConv(_) => &mut delta,
                ArenaStateSlot::QsaK(_) | ArenaStateSlot::QsaV(_) => &mut kv,
                ArenaStateSlot::QsaIndexKeys(_) => &mut keys,
                ArenaStateSlot::QsaRawRing(_) | ArenaStateSlot::PleRing | ArenaStateSlot::Words => {
                    &mut other
                }
            };
            *part = part.checked_add(bytes).ok_or_else(overflow)?;
        }
        let cap_blocks = self
            .layout
            .attention()
            .first()
            .and_then(|v| v.indexer)
            .map_or(0, |idx| idx.cap_blocks(self.positions()));
        let per_position =
            usize::try_from(self.layout.kv_bytes_per_position()?).map_err(|_| overflow())?;
        Ok(ArenaStateBytes {
            positions: self.positions(),
            cap_blocks,
            delta_state_bytes: delta,
            other_fixed_bytes: other,
            kv_bytes: kv,
            index_key_bytes: keys,
            bytes_per_position: per_position,
            arena_bytes: self.arena.total,
        })
    }

    /// Checked view of `slot` inside `arena`.
    pub(crate) fn tensor_range<'a>(
        &self,
        arena: &'a DeviceArena,
        slot: ArenaStateSlot,
    ) -> Result<DeviceRange<'a>, EngError> {
        let index = self
            .index(slot)
            .ok_or_else(|| refuse(format!("the state has no slot {slot:?}")))?;
        arena.tensor(index)
    }

    /// Reads `slot` back as raw little-endian bytes behind queued work on `stream`.
    pub(crate) fn read_slot(
        &self,
        arena: &DeviceArena,
        stream: &DeviceStream,
        slot: ArenaStateSlot,
    ) -> Result<Vec<u8>, EngError> {
        let range = self.tensor_range(arena, slot)?;
        let (_, bytes) = self
            .placement(slot)
            .ok_or_else(|| refuse(format!("the state has no slot {slot:?}")))?;
        let mut out = crate::alloc_zeroed_bytes("arena_state read_slot", bytes)?;
        range.buffer().read_at(stream, range.offset(), &mut out)?;
        Ok(out)
    }

    /// Writes `slot` from raw little-endian bytes on `stream`, verifying exact byte length.
    pub(crate) fn write_slot(
        &self,
        arena: &DeviceArena,
        stream: &DeviceStream,
        slot: ArenaStateSlot,
        bytes: &[u8],
    ) -> Result<(), EngError> {
        let range = self.tensor_range(arena, slot)?;
        let (_, want) = self
            .placement(slot)
            .ok_or_else(|| refuse(format!("the state has no slot {slot:?}")))?;
        if bytes.len() != want {
            return Err(refuse(format!(
                "the state slot {slot:?} holds {want} bytes, not {}",
                bytes.len()
            )));
        }
        range.buffer().write_at(stream, range.offset(), bytes)
    }

    /// Total host byte charge of [`Self::read_fixed_state`].
    pub(crate) fn fixed_state_bytes(&self) -> u64 {
        self.slots
            .iter()
            .filter(|&&(slot, _)| !slot.is_position_state())
            .map(|&(_, bytes)| bytes as u64)
            .sum()
    }

    /// Reads every non-position fixed slot from `arena` on `stream`.
    pub(crate) fn read_fixed_state(
        &self,
        arena: &DeviceArena,
        stream: &DeviceStream,
    ) -> Result<Vec<(ArenaStateSlot, Vec<u8>)>, EngError> {
        self.slots
            .iter()
            .filter(|&&(slot, _)| !slot.is_position_state())
            .map(|&(slot, _)| Ok((slot, self.read_slot(arena, stream, slot)?)))
            .collect()
    }

    /// Installs non-position fixed slots into `arena` on `stream`.
    pub(crate) fn write_fixed_state(
        &self,
        arena: &DeviceArena,
        stream: &DeviceStream,
        parts: &[(ArenaStateSlot, Vec<u8>)],
    ) -> Result<(), EngError> {
        for (slot, bytes) in parts {
            self.write_slot(arena, stream, *slot, bytes)?;
        }
        Ok(())
    }

    /// Zeroes either only non-position fixed slots (`fixed_only = true`, leaving position planes in
    /// place under the valid length) or the entire arena (`fixed_only = false`) via coalesced
    /// stream-ordered device-side `cudaMemsetAsync` fills (`DeviceBuffer::zero_at`).
    pub(crate) fn reset_arena(
        &self,
        arena: &DeviceArena,
        stream: &DeviceStream,
        fixed_only: bool,
    ) -> Result<(), EngError> {
        let raw_ranges: Vec<(usize, usize)> = if fixed_only {
            self.slots
                .iter()
                .filter(|&&(slot, _)| !slot.is_position_state())
                .filter_map(|&(slot, _)| self.placement(slot))
                .collect()
        } else {
            vec![(0, arena.bytes())]
        };
        for (start, bytes) in coalesce_zero_ranges(raw_ranges)? {
            arena.buffer().zero_at(stream, start, bytes)?;
        }
        Ok(())
    }

    /// Exports a canonical [`StateSnapshot`] (`step-state-v2`) at `fed` committed positions from
    /// `arena` on `stream`.
    pub(crate) fn export_snapshot(
        &self,
        arena: &DeviceArena,
        stream: &DeviceStream,
        fed: usize,
    ) -> Result<StateSnapshot, EngError> {
        self.export_snapshot_with_tail(arena, stream, fed, &[])
    }

    /// Exports a canonical [`StateSnapshot`] (`step-state-v2`) at `fed` committed positions from
    /// `arena` on `stream`, appending `tail` at the end of `PartKind::ExtraFixed`.
    pub(crate) fn export_snapshot_with_tail(
        &self,
        arena: &DeviceArena,
        stream: &DeviceStream,
        fed: usize,
        tail: &[u8],
    ) -> Result<StateSnapshot, EngError> {
        if fed > self.positions() {
            return Err(refuse(format!(
                "snapshot fed {fed} exceeds capacity {}",
                self.positions()
            )));
        }
        let shape = self.snapshot_shape_with_tail(tail.len())?;
        let total = shape.bytes(fed)?;
        let mut buf = crate::alloc_zeroed_bytes("arena_state export_snapshot", total)?;
        let mut cursor = 0usize;

        // 1. DeltaConv rings in layer order (`PartKind::Ring`).
        for (layer, kind) in self.layers.iter().enumerate() {
            if *kind == AttentionKind::DeltaNet {
                let range = self.tensor_range(arena, ArenaStateSlot::DeltaConv(layer))?;
                let bytes = range.bytes();
                range
                    .buffer()
                    .read_at(stream, range.offset(), &mut buf[cursor..cursor + bytes])?;
                cursor += bytes;
            }
        }
        // 2. DeltaRec records in layer order (`PartKind::Record`).
        for (layer, kind) in self.layers.iter().enumerate() {
            if *kind == AttentionKind::DeltaNet {
                let range = self.tensor_range(arena, ArenaStateSlot::DeltaRec(layer))?;
                let bytes = range.bytes();
                range
                    .buffer()
                    .read_at(stream, range.offset(), &mut buf[cursor..cursor + bytes])?;
                cursor += bytes;
            }
        }
        // 3. Auxiliary fixed rings: QSA raw-key rings in layer order, device PleRing, then host tail (`PartKind::ExtraFixed`).
        for (layer, kind) in self.layers.iter().enumerate() {
            if *kind == AttentionKind::Qsa {
                let range = self.tensor_range(arena, ArenaStateSlot::QsaRawRing(layer))?;
                let bytes = range.bytes();
                range
                    .buffer()
                    .read_at(stream, range.offset(), &mut buf[cursor..cursor + bytes])?;
                cursor += bytes;
            }
        }
        if self.layout.extra_fixed().bytes > 0 {
            let range = self.tensor_range(arena, ArenaStateSlot::PleRing)?;
            let bytes = range.bytes();
            range
                .buffer()
                .read_at(stream, range.offset(), &mut buf[cursor..cursor + bytes])?;
            cursor += bytes;
        }
        if !tail.is_empty() {
            buf[cursor..cursor + tail.len()].copy_from_slice(tail);
            cursor += tail.len();
        }
        // 4. QSA position planes (`0..fed`) and pooled indexer keys (`0..ceil(fed / ratio)`).
        let mut attn_idx = 0usize;
        for (layer, kind) in self.layers.iter().enumerate() {
            if *kind == AttentionKind::Qsa {
                let visit = &self.layout.attention()[attn_idx];
                attn_idx += 1;
                let k_bytes = fed
                    .checked_mul(visit.k_payload_bytes_per_row)
                    .ok_or_else(overflow)?;
                if k_bytes > 0 {
                    let range = self.tensor_range(arena, ArenaStateSlot::QsaK(layer))?;
                    range.buffer().read_at(
                        stream,
                        range.offset(),
                        &mut buf[cursor..cursor + k_bytes],
                    )?;
                    cursor += k_bytes;
                }
                let v_bytes = fed
                    .checked_mul(visit.v_payload_bytes_per_row)
                    .ok_or_else(overflow)?;
                if v_bytes > 0 {
                    let range = self.tensor_range(arena, ArenaStateSlot::QsaV(layer))?;
                    range.buffer().read_at(
                        stream,
                        range.offset(),
                        &mut buf[cursor..cursor + v_bytes],
                    )?;
                    cursor += v_bytes;
                }
                let idx_bytes = visit
                    .indexer
                    .ok_or_else(|| refuse("missing QSA indexer".into()))?
                    .index_key_bytes(fed)?;
                if idx_bytes > 0 {
                    let range = self.tensor_range(arena, ArenaStateSlot::QsaIndexKeys(layer))?;
                    range.buffer().read_at(
                        stream,
                        range.offset(),
                        &mut buf[cursor..cursor + idx_bytes],
                    )?;
                    cursor += idx_bytes;
                }
            }
        }
        debug_assert_eq!(cursor, total);
        StateSnapshot::from_parts(shape, fed, buf)
    }

    /// Imports a canonical [`StateSnapshot`] (`step-state-v2`) into `arena` on `stream` and zeroes
    /// `Words`, returning the restored position count (`snap.fed()`).
    pub(crate) fn import_snapshot(
        &self,
        arena: &DeviceArena,
        stream: &DeviceStream,
        snap: &StateSnapshot,
    ) -> Result<usize, EngError> {
        self.import_snapshot_with_tail(arena, stream, snap, 0)
            .map(|(fed, _)| fed)
    }

    /// Imports a canonical [`StateSnapshot`] (`step-state-v2`) carrying `tail_bytes` of host fixed
    /// state into `arena` on `stream` and zeroes `Words`, returning `(snap.fed(), host_tail)`.
    pub(crate) fn import_snapshot_with_tail<'a>(
        &self,
        arena: &DeviceArena,
        stream: &DeviceStream,
        snap: &'a StateSnapshot,
        tail_bytes: usize,
    ) -> Result<(usize, &'a [u8]), EngError> {
        let expected_shape = self.snapshot_shape_with_tail(tail_bytes)?;
        if snap.shape() != &expected_shape {
            return Err(refuse(
                "snapshot shape does not match arena state layout".to_owned(),
            ));
        }
        let fed = snap.fed();
        if fed > self.positions() {
            return Err(refuse(format!(
                "snapshot fed {fed} exceeds capacity {}",
                self.positions()
            )));
        }
        let data = snap.buffer();
        let mut cursor = 0usize;

        for (layer, kind) in self.layers.iter().enumerate() {
            if *kind == AttentionKind::DeltaNet {
                let range = self.tensor_range(arena, ArenaStateSlot::DeltaConv(layer))?;
                let bytes = range.bytes();
                range
                    .buffer()
                    .write_at(stream, range.offset(), &data[cursor..cursor + bytes])?;
                cursor += bytes;
            }
        }
        for (layer, kind) in self.layers.iter().enumerate() {
            if *kind == AttentionKind::DeltaNet {
                let range = self.tensor_range(arena, ArenaStateSlot::DeltaRec(layer))?;
                let bytes = range.bytes();
                range
                    .buffer()
                    .write_at(stream, range.offset(), &data[cursor..cursor + bytes])?;
                cursor += bytes;
            }
        }
        for (layer, kind) in self.layers.iter().enumerate() {
            if *kind == AttentionKind::Qsa {
                let range = self.tensor_range(arena, ArenaStateSlot::QsaRawRing(layer))?;
                let bytes = range.bytes();
                range
                    .buffer()
                    .write_at(stream, range.offset(), &data[cursor..cursor + bytes])?;
                cursor += bytes;
            }
        }
        if self.layout.extra_fixed().bytes > 0 {
            let range = self.tensor_range(arena, ArenaStateSlot::PleRing)?;
            let bytes = range.bytes();
            range
                .buffer()
                .write_at(stream, range.offset(), &data[cursor..cursor + bytes])?;
            cursor += bytes;
        }
        let tail = &data[cursor..cursor + tail_bytes];
        cursor += tail_bytes;
        let mut attn_idx = 0usize;
        for (layer, kind) in self.layers.iter().enumerate() {
            if *kind == AttentionKind::Qsa {
                let visit = &self.layout.attention()[attn_idx];
                attn_idx += 1;
                let k_bytes = fed
                    .checked_mul(visit.k_payload_bytes_per_row)
                    .ok_or_else(overflow)?;
                if k_bytes > 0 {
                    let range = self.tensor_range(arena, ArenaStateSlot::QsaK(layer))?;
                    range.buffer().write_at(
                        stream,
                        range.offset(),
                        &data[cursor..cursor + k_bytes],
                    )?;
                    cursor += k_bytes;
                }
                let v_bytes = fed
                    .checked_mul(visit.v_payload_bytes_per_row)
                    .ok_or_else(overflow)?;
                if v_bytes > 0 {
                    let range = self.tensor_range(arena, ArenaStateSlot::QsaV(layer))?;
                    range.buffer().write_at(
                        stream,
                        range.offset(),
                        &data[cursor..cursor + v_bytes],
                    )?;
                    cursor += v_bytes;
                }
                let idx_bytes = visit
                    .indexer
                    .ok_or_else(|| refuse("missing QSA indexer".into()))?
                    .index_key_bytes(fed)?;
                if idx_bytes > 0 {
                    let range = self.tensor_range(arena, ArenaStateSlot::QsaIndexKeys(layer))?;
                    range.buffer().write_at(
                        stream,
                        range.offset(),
                        &data[cursor..cursor + idx_bytes],
                    )?;
                    cursor += idx_bytes;
                }
            }
        }
        debug_assert_eq!(cursor, data.len());
        self.write_slot(arena, stream, ArenaStateSlot::Words, &[0u8; WORDS_BYTES])?;
        Ok((fed, tail))
    }

    /// Builds direct `Global` two-plane [`DeviceRingVisit`] descriptors over `arena` for every
    /// `Qsa` layer so Honeycomb can transfer K/V blocks directly from GPU memory.
    pub(crate) fn mixed_ring_visits<'a>(
        &self,
        arena: &'a DeviceArena,
    ) -> Result<Vec<DeviceRingVisit<'a>>, EngError> {
        let mut visits = Vec::new();
        let mut attn_idx = 0usize;
        for (layer, kind) in self.layers.iter().enumerate() {
            if *kind != AttentionKind::Qsa {
                continue;
            }
            let visit = &self.layout.attention()[attn_idx];
            attn_idx += 1;
            let row_bytes = visit.k_payload_bytes_per_row;
            if row_bytes == 0 || row_bytes != visit.v_payload_bytes_per_row {
                return Err(refuse(format!(
                    "QSA layer {layer} requires equal non-zero K/V row bytes for Honeycomb rings"
                )));
            }
            let k = self.tensor_range(arena, ArenaStateSlot::QsaK(layer))?;
            let v = self.tensor_range(arena, ArenaStateSlot::QsaV(layer))?;
            visits.push(DeviceRingVisit {
                kind: AttentionVisitKind::Global,
                buf: arena.buffer(),
                k_base: k.offset(),
                v_base: v.offset(),
                capacity: self.positions(),
                layout: DeviceRingPlaneLayout::Contiguous { row_bytes },
            });
        }
        Ok(visits)
    }

    /// Opens a Honeycomb [`SessionParkStore`] backed directly by this plan's QSA K/V rings.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn open_honeycomb_park(
        &self,
        ctx: &CudaContext,
        arena: &DeviceArena,
        family: &'static str,
        context_label: &str,
        weights_hex: &str,
        text_identity: &TokenizerIdentity,
        numeric_path: &str,
        default_mode: SessionParkMode,
        kv_cache: Option<&KvCacheSettings>,
        share_with_kv_disk: bool,
    ) -> Result<Option<SessionParkStore>, EngError> {
        let rings = self.mixed_ring_visits(arena)?;
        let Some(first) = self.layout.attention().first() else {
            return Ok(None);
        };
        if self
            .layout
            .attention()
            .iter()
            .skip(1)
            .any(|v| v.k_format != first.k_format)
        {
            return Err(refuse(
                "QSA layers must share one K format for Honeycomb parking".into(),
            ));
        }
        let idx_tag = match self.qsa_index_format() {
            QsaIndexFormat::F32 => "f32",
            QsaIndexFormat::Int8G32 => "i8g32",
        };
        let kv_tag = format!("{:?}_idx_{idx_tag}", first.k_format);
        let eff_path = format!("{numeric_path}:kv={kv_tag}");
        SessionParkStore::open_mixed_for_rings(
            ctx,
            family,
            context_label,
            weights_hex,
            text_identity,
            &eff_path,
            &rings,
            RecurrentKind::DeltaNet,
            &kv_tag,
            default_mode,
            kv_cache,
            share_with_kv_disk,
            None,
        )
    }

    fn park_fixed_slots(&self) -> Vec<ArenaStateSlot> {
        let mut slots = Vec::new();
        for (layer, kind) in self.layers.iter().enumerate() {
            if *kind == AttentionKind::DeltaNet {
                slots.push(ArenaStateSlot::DeltaConv(layer));
                slots.push(ArenaStateSlot::DeltaRec(layer));
            }
        }
        for (layer, kind) in self.layers.iter().enumerate() {
            if *kind == AttentionKind::Qsa {
                slots.push(ArenaStateSlot::QsaRawRing(layer));
            }
        }
        if self.layout.extra_fixed().bytes > 0 {
            slots.push(ArenaStateSlot::PleRing);
        }
        slots
    }

    fn park_fixed_bytes(&self) -> Result<usize, EngError> {
        self.park_fixed_slots()
            .into_iter()
            .try_fold(0usize, |total, slot| {
                let (_, bytes) = self
                    .placement(slot)
                    .ok_or_else(|| refuse(format!("missing park fixed slot {slot:?}")))?;
                total.checked_add(bytes).ok_or_else(overflow)
            })
    }

    fn park_index_ranges<'a>(
        &self,
        arena: &'a DeviceArena,
        fed: usize,
    ) -> Result<(usize, Vec<(DeviceRange<'a>, usize)>), EngError> {
        let mut total = 0usize;
        let mut out = Vec::new();
        let mut attn_idx = 0usize;
        for (layer, kind) in self.layers.iter().enumerate() {
            if *kind != AttentionKind::Qsa {
                continue;
            }
            let visit = &self.layout.attention()[attn_idx];
            attn_idx += 1;
            let bytes = visit
                .indexer
                .ok_or_else(|| refuse("missing QSA indexer".into()))?
                .index_key_bytes(fed)?;
            total = total.checked_add(bytes).ok_or_else(overflow)?;
            if bytes > 0 {
                out.push((
                    self.tensor_range(arena, ArenaStateSlot::QsaIndexKeys(layer))?,
                    bytes,
                ));
            }
        }
        Ok((total, out))
    }

    /// Exports fixed recurrent slots, pooled QSA index keys, and host `tail` into an opaque blob.
    fn export_park_aux_blob(
        &self,
        arena: &DeviceArena,
        stream: &DeviceStream,
        fed: usize,
        tail: &[u8],
    ) -> Result<Vec<u8>, EngError> {
        let fixed_len = self.park_fixed_bytes()?;
        let (idx_len, idx_ranges) = self.park_index_ranges(arena, fed)?;
        let total = PARK_AUX_HEADER_BYTES
            .checked_add(fixed_len)
            .and_then(|t| t.checked_add(idx_len))
            .and_then(|t| t.checked_add(tail.len()))
            .ok_or_else(overflow)?;
        let mut out = crate::alloc_zeroed_bytes("arena_state export_park_aux_blob", total)?;
        out[..PARK_AUX_HEADER_BYTES].copy_from_slice(&park_aux_blob_header(
            fed,
            fixed_len,
            idx_len,
            tail.len(),
        ));
        let mut cur = PARK_AUX_HEADER_BYTES;
        for slot in self.park_fixed_slots() {
            let r = self.tensor_range(arena, slot)?;
            r.buffer()
                .read_at(stream, r.offset(), &mut out[cur..cur + r.bytes()])?;
            cur += r.bytes();
        }
        for (r, bytes) in idx_ranges {
            r.buffer()
                .read_at(stream, r.offset(), &mut out[cur..cur + bytes])?;
            cur += bytes;
        }
        out[cur..cur + tail.len()].copy_from_slice(tail);
        debug_assert_eq!(cur + tail.len(), total);
        Ok(out)
    }

    fn import_park_aux_blob(
        &self,
        arena: &DeviceArena,
        stream: &DeviceStream,
        fed: usize,
        blob: &[u8],
    ) -> Result<Vec<u8>, EngError> {
        let fixed_len = self.park_fixed_bytes()?;
        let (idx_len, idx_ranges) = self.park_index_ranges(arena, fed)?;
        let ParkAuxSections { fixed, idx, tail } =
            unpack_park_aux_blob(blob, fed, fixed_len, idx_len)?;
        let mut cur = 0usize;
        for slot in self.park_fixed_slots() {
            let r = self.tensor_range(arena, slot)?;
            r.buffer()
                .write_at(stream, r.offset(), &fixed[cur..cur + r.bytes()])?;
            cur += r.bytes();
        }
        debug_assert_eq!(cur, fixed_len);
        let mut icur = 0usize;
        for (r, bytes) in idx_ranges {
            r.buffer()
                .write_at(stream, r.offset(), &idx[icur..icur + bytes])?;
            icur += bytes;
        }
        debug_assert_eq!(icur, idx_len);
        self.write_slot(arena, stream, ArenaStateSlot::Words, &[0u8; WORDS_BYTES])?;
        Ok(tail.to_vec())
    }

    /// Saves a GPU-resident Honeycomb anchor directly from `arena` without host K/V copies.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn save_mixed_park_anchor(
        &self,
        ctx: &CudaContext,
        stream: &DeviceStream,
        arena: &DeviceArena,
        park: &mut SessionParkStore,
        key: &[u32],
        kind: AnchorKind,
        tail: &[u8],
        cancel: &AtomicBool,
    ) -> Result<bool, EngError> {
        if !park.accepts_anchor_kind(kind)
            || key.len() < 2
            || cancel.load(std::sync::atomic::Ordering::SeqCst)
        {
            return Ok(false);
        }
        let fed = key.len() - 1;
        if fed > self.positions() {
            return Err(refuse(format!(
                "park anchor fed {fed} exceeds capacity {}",
                self.positions()
            )));
        }
        let aux = self.export_park_aux_blob(arena, stream, fed, tail)?;
        let rings = self.mixed_ring_visits(arena)?;
        park.save_mixed_device_anchor(ctx, stream, &rings, key, kind, aux, cancel)
    }

    /// Restores the longest matching Honeycomb anchor into `arena`, returning `(key_len, tail)`.
    pub(crate) fn restore_mixed_park_anchor(
        &self,
        ctx: &CudaContext,
        stream: &DeviceStream,
        arena: &DeviceArena,
        park: &mut SessionParkStore,
        prompt: &[u32],
        limit: usize,
    ) -> Result<Option<(usize, Vec<u8>)>, EngError> {
        let rings = self.mixed_ring_visits(arena)?;
        let Some((restored_len, aux)) =
            park.restore_mixed_device_anchor(ctx, stream, &rings, prompt, limit)?
        else {
            return Ok(None);
        };
        let fed = restored_len
            .checked_sub(1)
            .ok_or_else(|| refuse("restored park anchor length is 0".into()))?;
        let tail = self.import_park_aux_blob(arena, stream, fed, &aux)?;
        Ok(Some((restored_len, tail)))
    }
}

const PARK_AUX_MAGIC: &[u8; 4] = b"ARNP";
const PARK_AUX_HEADER_BYTES: usize = 36;

#[cfg_attr(
    not(any(test, all(feature = "native-cuda", target_os = "linux"))),
    allow(dead_code)
)]
pub(crate) fn park_aux_blob_header(
    fed: usize,
    fixed_len: usize,
    idx_len: usize,
    tail_len: usize,
) -> [u8; PARK_AUX_HEADER_BYTES] {
    let mut h = [0u8; PARK_AUX_HEADER_BYTES];
    h[..4].copy_from_slice(PARK_AUX_MAGIC);
    h[4..12].copy_from_slice(&(fed as u64).to_le_bytes());
    h[12..20].copy_from_slice(&(fixed_len as u64).to_le_bytes());
    h[20..28].copy_from_slice(&(idx_len as u64).to_le_bytes());
    h[28..36].copy_from_slice(&(tail_len as u64).to_le_bytes());
    h
}

#[cfg_attr(
    not(any(test, all(feature = "native-cuda", target_os = "linux"))),
    allow(dead_code)
)]
pub(crate) struct ParkAuxSections<'a> {
    pub(crate) fixed: &'a [u8],
    pub(crate) idx: &'a [u8],
    pub(crate) tail: &'a [u8],
}

#[cfg_attr(
    not(any(test, all(feature = "native-cuda", target_os = "linux"))),
    allow(dead_code)
)]
pub(crate) fn unpack_park_aux_blob(
    blob: &[u8],
    expected_fed: usize,
    expected_fixed: usize,
    expected_idx: usize,
) -> Result<ParkAuxSections<'_>, EngError> {
    if blob.len() < PARK_AUX_HEADER_BYTES || &blob[..4] != PARK_AUX_MAGIC {
        return Err(refuse("invalid park aux blob header".into()));
    }
    let rd = |at: usize| u64::from_le_bytes(blob[at..at + 8].try_into().expect("8 bytes"));
    let (fed, fixed_len, idx_len, tail_len) = (rd(4), rd(12), rd(20), rd(28));
    if fed != expected_fed as u64
        || fixed_len != expected_fixed as u64
        || idx_len != expected_idx as u64
    {
        return Err(refuse("park aux blob dimensions do not match state".into()));
    }
    let tail_usize = usize::try_from(tail_len).map_err(|_| overflow())?;
    let total = PARK_AUX_HEADER_BYTES
        .checked_add(expected_fixed)
        .and_then(|t| t.checked_add(expected_idx))
        .and_then(|t| t.checked_add(tail_usize))
        .ok_or_else(overflow)?;
    if blob.len() != total {
        return Err(refuse(format!(
            "park aux blob length {} != expected {total}",
            blob.len()
        )));
    }
    let s0 = PARK_AUX_HEADER_BYTES;
    let s1 = s0 + expected_fixed;
    let s2 = s1 + expected_idx;
    Ok(ParkAuxSections {
        fixed: &blob[s0..s1],
        idx: &blob[s1..s2],
        tail: &blob[s2..total],
    })
}

fn coalesce_zero_ranges(
    ranges: impl IntoIterator<Item = (usize, usize)>,
) -> Result<Vec<(usize, usize)>, EngError> {
    let mut spans: Vec<(usize, usize)> = Vec::new();
    for (start, bytes) in ranges {
        if bytes == 0 {
            continue;
        }
        let end = start.checked_add(bytes).ok_or_else(overflow)?;
        spans.push((start, end));
    }
    spans.sort_unstable();
    let mut merged: Vec<(usize, usize)> = Vec::with_capacity(spans.len());
    for (start, end) in spans {
        if let Some(last) = merged.last_mut()
            && start <= last.1
        {
            last.1 = last.1.max(end);
        } else {
            merged.push((start, end));
        }
    }
    Ok(merged
        .into_iter()
        .map(|(start, end)| (start, end - start))
        .collect())
}

#[cfg(all(test, feature = "native-cuda"))]
mod int8g32_device_tests {
    use super::*;
    use crate::{
        family::{
            kv_format::{KvFormat as SharedKvFormat, KvRowShape},
            step::layout::{
                AttentionSpec, POISON_BYTE, QsaIndexFormat, QsaIndexerSpec, StepStateLayout,
            },
        },
        kernels::cuda::{CudaContext, device_present},
    };

    #[test]
    #[ignore = "needs a GPU (< 64 MiB)"]
    fn arena_state_plan_int8g32_snapshot_round_trip_and_cross_format_refusal() {
        assert!(
            device_present("ArenaStatePlan Int8G32 snapshot round-trip"),
            "a GPU is required"
        );
        let ctx = CudaContext::new().expect("context");
        let stream = ctx.stream().expect("stream");
        let layers = [
            AttentionKind::DeltaNet,
            AttentionKind::Qsa,
            AttentionKind::DeltaNet,
            AttentionKind::Qsa,
        ];
        let build_plan = |fmt: QsaIndexFormat| {
            let indexer = QsaIndexerSpec::with_format(4, 128, fmt).expect("indexer");
            let qsa = AttentionSpec::uniform(
                SharedKvFormat::F16,
                KvRowShape {
                    heads_kv: 2,
                    head_dim: 256,
                },
                None,
            )
            .with_indexer(indexer);
            let layout = StepStateLayout::builder(128)
                .recurrent(2, 3 * 512, 4 * 128 * 128)
                .extra_fixed_bytes(4_096)
                .push_attention(qsa)
                .push_attention(qsa)
                .finalize()
                .expect("layout");
            ArenaStatePlan::from_layout(layout, &layers).expect("arena plan")
        };

        let q8_plan = build_plan(QsaIndexFormat::Int8G32);
        let f32_plan = build_plan(QsaIndexFormat::F32);
        assert!(q8_plan.arena_bytes() < f32_plan.arena_bytes());

        let src = ctx.arena(&q8_plan.arena_tensors()).expect("src q8 arena");
        let dst = ctx.arena(&q8_plan.arena_tensors()).expect("dst q8 arena");
        let f32_dst = ctx.arena(&f32_plan.arena_tensors()).expect("dst f32 arena");

        for (idx, &(slot, bytes)) in q8_plan.slots().iter().enumerate() {
            let pattern: Vec<u8> = (0..bytes)
                .map(|at| ((at * 19 + idx * 37 + 11) & 0xFF) as u8)
                .collect();
            q8_plan
                .write_slot(&src, &stream, slot, &pattern)
                .expect("write src slot");
        }
        let poison = vec![POISON_BYTE; dst.bytes()];
        dst.buffer()
            .write_at(&stream, 0, &poison)
            .expect("poison dst");

        let snap = q8_plan.export_snapshot(&src, &stream, 97).expect("export");
        assert_eq!(
            q8_plan
                .import_snapshot(&dst, &stream, &snap)
                .expect("import"),
            97
        );
        let reexported = q8_plan
            .export_snapshot(&dst, &stream, 97)
            .expect("re-export");
        assert_eq!(reexported.buffer(), snap.buffer());
        assert_eq!(
            q8_plan
                .read_slot(&dst, &stream, ArenaStateSlot::Words)
                .expect("read words"),
            vec![0u8; WORDS_BYTES]
        );
        // Cross-format import (Int8G32 snapshot into F32 arena) must be refused fail-closed.
        assert!(
            f32_plan.import_snapshot(&f32_dst, &stream, &snap).is_err(),
            "Int8G32 snapshot must not import into an F32 arena"
        );
    }
}

#[cfg(test)]
mod zero_range_tests {
    use super::*;

    #[test]
    fn coalesce_zero_ranges_skips_empty_and_merges_contiguous_spans() {
        assert_eq!(coalesce_zero_ranges([]).expect("empty"), vec![]);
        assert_eq!(
            coalesce_zero_ranges([(8, 0), (0, 0)]).expect("zero-len"),
            vec![]
        );
        assert_eq!(
            coalesce_zero_ranges([(64, 16), (0, 32), (32, 32), (16, 8), (128, 12)])
                .expect("merged"),
            vec![(0, 80), (128, 12)]
        );
        assert_eq!(
            coalesce_zero_ranges([(16, 16), (16, 16)]).expect("duplicate"),
            vec![(16, 16)]
        );
        assert_eq!(
            coalesce_zero_ranges([(0, 16), (256, 16)]).expect("gapped"),
            vec![(0, 16), (256, 16)]
        );
        assert!(coalesce_zero_ranges([(usize::MAX - 4, 16)]).is_err());
        assert!(coalesce_zero_ranges([(usize::MAX, 1)]).is_err());
    }

    #[test]
    fn park_aux_blob_round_trips_and_rejects_bad_header_or_lengths() {
        let mut blob = park_aux_blob_header(129, 4, 3, 2).to_vec();
        blob.extend_from_slice(&[1, 2, 3, 4, 10, 11, 12, 99, 100]);
        let ParkAuxSections { fixed, idx, tail } =
            unpack_park_aux_blob(&blob, 129, 4, 3).expect("valid");
        assert_eq!(fixed, &[1, 2, 3, 4]);
        assert_eq!(idx, &[10, 11, 12]);
        assert_eq!(tail, &[99, 100]);

        assert!(unpack_park_aux_blob(&blob[..10], 129, 4, 3).is_err());
        let mut bad_magic = blob.clone();
        bad_magic[0] = b'X';
        assert!(unpack_park_aux_blob(&bad_magic, 129, 4, 3).is_err());
        assert!(unpack_park_aux_blob(&blob, 130, 4, 3).is_err());
        assert!(unpack_park_aux_blob(&blob, 129, 5, 3).is_err());
        assert!(unpack_park_aux_blob(&blob, 129, 4, 2).is_err());
        let mut extra = blob.clone();
        extra.push(0);
        assert!(unpack_park_aux_blob(&extra, 129, 4, 3).is_err());
    }
}
