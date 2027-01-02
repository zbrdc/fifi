//! What a step carries from one token to the next.
//!
//! A delta-rule visit keeps a convolution ring and a record, an attention visit a plane of keys
//! and one of values. Each visit of a kind owns a slot. A new sequence starts from zeros.

use super::attend::{Cache, IndexerCache};
use super::delta::{Delta, DeltaState};
#[cfg(all(test, feature = "native-cuda"))]
use super::layout::standalone_plane_layout;
use super::layout::{
    AttentionVisitLayout, PositionEncoding, QsaIndexerSpec, RecurrentKind, SlidingWindow,
    StepStateLayout, standalone_plane_subregions, visit_kv_bytes_per_position,
};
#[cfg(any(
    feature = "native-cuda",
    all(feature = "native-metal", target_os = "macos", target_arch = "aarch64")
))]
use super::layout::{CheckpointPlan, ring_cell_runs};
use super::rows::{DefaultBuffer, DefaultDevice, Device};
use super::scratch::Alloc;
#[cfg(all(test, feature = "native-cuda"))]
use super::snapshot::{PartKind, SnapshotPart};
#[cfg(any(
    feature = "native-cuda",
    all(feature = "native-metal", target_os = "macos", target_arch = "aarch64")
))]
pub(crate) use super::snapshot::{
    SnapshotShape, StateSnapshot, VisitSnapshotShape, WindowSnapshotSpec,
    check_snapshot_plane_format, snapshot_plane_bytes_with_transform,
};
use crate::EngError;
use crate::family::kv_format::{KvFormat, KvRowShape, KvTransformMeta};
#[cfg(feature = "native-cuda")]
use crate::kernels::cuda::resident::gpu_kv_pool::{SnapshotSink, run_slice};

/// Per-visit KV geometry and sub-region offsets carried by [`State`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct VisitStateSpec {
    pub(crate) row_shape: KvRowShape,
    pub(crate) physical_rows: usize,
    pub(crate) k_format: KvFormat,
    pub(crate) v_format: Option<KvFormat>,
    pub(crate) k_hi_offset: usize,
    pub(crate) k_scales_offset: usize,
    pub(crate) k_sink_offset: usize,
    pub(crate) v_hi_offset: usize,
    pub(crate) v_scales_offset: usize,
    pub(crate) v_sink_offset: usize,
    pub(crate) sliding: Option<SlidingWindow>,
    /// The pooled indexer keys a sparse-attention visit carries, `None` for a dense visit.
    pub(crate) indexer: Option<QsaIndexerSpec>,
    /// Authoritative KV basis, sign diagonal, sink policy, and stored representation.
    pub(crate) transform: KvTransformMeta,
}

impl VisitStateSpec {
    /// True for a visit whose key or value plane uses a quantized/packed representation rather
    /// than floating-point (`F16`/`BF16`/`F32`).
    pub(crate) const fn is_quantized(&self) -> bool {
        if !self.k_format.is_float() {
            return true;
        }
        match self.v_format {
            Some(vf) => !vf.is_float(),
            None => false,
        }
    }

    /// Derives the authoritative Contract B [`KvBlockReprDesc`] for this attention visit at
    /// `block_tokens` and `align_bytes`, preserving independent K/V planes, sliding-window vs
    /// linear topology, and transform metadata.
    #[cfg_attr(
        not(test),
        allow(
            dead_code,
            reason = "queried by CUDA tests and Group C backing bridges"
        )
    )]
    pub(crate) fn block_repr_desc(
        &self,
        block_tokens: usize,
        align_bytes: usize,
    ) -> Result<crate::family::kv_format::KvBlockReprDesc, EngError> {
        use crate::family::kv_format::{KvBlockReprDesc, KvPlanePair};
        match self.v_format {
            Some(vf) => {
                let pair = KvPlanePair::asymmetric(self.k_format, vf, self.transform);
                KvBlockReprDesc::derive(pair, self.row_shape, 1, block_tokens, align_bytes)
            }
            None => KvBlockReprDesc::derive_mla_latent(
                self.k_format,
                self.transform,
                self.row_shape,
                1,
                block_tokens,
                align_bytes,
            ),
        }
    }
}

pub(crate) struct State<B = DefaultBuffer> {
    rows: usize,
    /// Contract 4 session-state epoch. Every rewind, rollback, restore, or reset advances it
    /// through `State::lifecycle(StateTransition)`. Capacity growth and backing replacement never
    /// advance it. Checkpoints read it.
    epoch: std::sync::atomic::AtomicU64,
    /// Contract 4: the kind that last advanced the epoch (0 = untouched).
    last_transition: std::sync::atomic::AtomicU8,
    /// Contract 4 backing generation. Advances on replacement of the state's physical buffers (a
    /// capacity growth) while rows keep their computational identity and lifecycle epoch.
    backing: std::sync::atomic::AtomicU64,
    #[cfg_attr(
        not(any(test, feature = "native-cuda")),
        expect(
            dead_code,
            reason = "recurrent slot count used by CUDA session parking"
        )
    )]
    recurrent_slots: usize,
    #[cfg_attr(
        not(any(
            feature = "native-cuda",
            all(feature = "native-metal", target_os = "macos", target_arch = "aarch64")
        )),
        expect(
            dead_code,
            reason = "recurrent kind metadata used by CUDA and Metal snapshots"
        )
    )]
    recurrent_kind: Option<RecurrentKind>,
    #[cfg_attr(
        not(any(
            feature = "native-cuda",
            all(feature = "native-metal", target_os = "macos", target_arch = "aarch64")
        )),
        expect(
            dead_code,
            reason = "position encoding metadata used by CUDA and Metal snapshots"
        )
    )]
    position_encoding: Option<PositionEncoding>,
    visit_meta: Vec<VisitStateSpec>,
    ring: Option<B>,
    record: Option<B>,
    keys: Vec<B>,
    values: Vec<Option<B>>,
    /// Pooled indexer keys per attention slot (`f32 [cap_blocks][idx_dim]`, or `None` for
    /// dense layers).
    index_keys: Vec<Option<B>>,
    /// The open-block raw-key rings of every sparse visit, laid out in visit order.
    raw_rings: Option<B>,
    /// 16-byte sentinel buffer for attention KV planes living in an external
    /// shared [`GpuKvBlockPool`].
    external_kv: Option<B>,
    /// True for linear attention KV planes holding a physical ring buffer for derived attention
    /// (`meta.physical_rows < self.rows`, `Cache.window == None`,
    /// `Cache.ring == meta.physical_rows`).
    derived_ring: bool,
    /// Reserved logical row ceiling and authoritative `ResourceLedgerVmmHooks` for global F16 KV
    /// planes using elastic stock-driver CUDA VMM backing.
    #[cfg(feature = "native-cuda")]
    vmm_f16: Option<StateVmmF16Meta>,
}

#[cfg(feature = "native-cuda")]
struct StateVmmF16Meta {
    max_rows: usize,
    chunk_bytes: usize,
    hooks: crate::family::mem::resource_ledger::ResourceLedgerVmmHooks,
    avoided_copy_bytes: u64,
    grow_ops: u64,
    shrink_ops: u64,
}

#[cfg(feature = "native-cuda")]
impl Drop for StateVmmF16Meta {
    fn drop(&mut self) {
        self.hooks.ledger().remove_owner_overlay(self.hooks.owner());
    }
}

/// Receipt returned by [`State::resize_vmm_f16`] reporting exact physical delta, avoided D2D copy
/// volume, granularity stranding, and advanced R2c `backing_generation` (with `epoch` intact).
#[cfg(feature = "native-cuda")]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct VmmF16ResizeReport {
    pub(crate) old_rows: usize,
    pub(crate) new_rows: usize,
    pub(crate) old_physical_bytes: u64,
    pub(crate) new_physical_bytes: u64,
    pub(crate) avoided_copy_bytes: u64,
    pub(crate) stranded_bytes: u64,
    pub(crate) backing_generation: u64,
}

/// Per-visit chunk transition and target sub-region offsets for [`State::resize_vmm_f16`].
#[cfg(feature = "native-cuda")]
#[derive(Clone, Copy)]
struct VmmF16SlotPlan {
    slot: usize,
    old_chunks: usize,
    new_chunks: usize,
    new_sub: super::layout::StandalonePlaneSubregions,
}

/// Recurrent-state allocations shared by every standalone backing mode.
struct AllocatedRecurrent<B> {
    raw_rings: Option<B>,
    ring: Option<B>,
    record: Option<B>,
    slots: usize,
    kind: Option<RecurrentKind>,
}

/// Where a standalone [`State`] keeps its attention K/V planes.
enum StandaloneKvBacking {
    /// Allocate private per-visit K/V planes beside the recurrent and indexer state.
    Owned,
    /// Leave K/V planes in an external shared GPU block pool, guarded by a 16-byte sentinel.
    ExternalPool,
}

impl<B> State<B> {
    fn missing(what: &str) -> EngError {
        EngError::BadRequest(format!("the step carries no {what} for this visit"))
    }

    /// Validates that a layout is a standalone, self-contained step state.
    fn validate_standalone_layout(layout: &StepStateLayout) -> Result<(), EngError> {
        layout.verify_layout()?;
        if layout.extra_fixed().bytes > 0 {
            return Err(EngError::BadRequest(
                "standalone step::State does not allocate auxiliary fixed rings".to_owned(),
            ));
        }
        Ok(())
    }

    /// Projects one validated visit layout into the compact geometry carried by every state.
    fn visit_state_spec(visit: &AttentionVisitLayout) -> VisitStateSpec {
        VisitStateSpec {
            row_shape: visit.row_shape,
            physical_rows: visit.physical_rows,
            k_format: visit.k_format,
            v_format: visit.v_format,
            k_hi_offset: visit.k_plane_hi_offset,
            k_scales_offset: visit.k_plane_scales_offset,
            k_sink_offset: visit.k_plane_sink_offset,
            v_hi_offset: visit.v_plane_hi_offset,
            v_scales_offset: visit.v_plane_scales_offset,
            v_sink_offset: visit.v_plane_sink_offset,
            sliding: visit.sliding,
            indexer: visit.indexer,
            transform: visit.transform,
        }
    }

    /// Allocates the raw sparse-attention rings and recurrent rings/records shared by every
    /// standalone backing mode.
    fn allocate_recurrent_state<A: Alloc<Buf = B>>(
        a: &A,
        layout: &StepStateLayout,
    ) -> Result<AllocatedRecurrent<B>, EngError> {
        let raw_rings = if layout.qsa_raw_rings_bytes() == 0 {
            None
        } else {
            Some(a.zeroed(layout.qsa_raw_rings_bytes())?)
        };
        let rec = layout.recurrent();
        let recurrent_kind = (rec.slots > 0).then_some(rec.kind);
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
        Ok(AllocatedRecurrent {
            raw_rings,
            ring,
            record,
            slots: rec.slots,
            kind: recurrent_kind,
        })
    }

    /// Allocates recurrent and metadata state with linear attention KV planes physically bounded to
    /// `physical_rows` (`<= layout.rows()`). Separates logical context capacity (`self.rows`) from
    /// GPU hot-pool allocation without allocating a temporary dense full-context buffer.
    #[cfg_attr(not(feature = "native-cuda"), allow(dead_code))]
    pub(crate) fn from_layout_bounded_kv<A: Alloc<Buf = B>>(
        a: &A,
        layout: &StepStateLayout,
        physical_rows: usize,
    ) -> Result<Self, EngError> {
        Self::from_layout_bounded_kv_inner(a, layout, physical_rows, false)
    }

    /// Allocates recurrent and metadata state with linear attention KV planes backed by a fixed
    /// circular ring of `ring_rows` (`<= layout.rows()`) for `FIFI_KVQ_DERIVED_STATE=1`. Keeps
    /// `self.rows()` as the logical context capacity and `Cache.window == None`.
    #[cfg_attr(not(feature = "native-cuda"), allow(dead_code))]
    pub(crate) fn from_layout_derived_ring_kv<A: Alloc<Buf = B>>(
        a: &A,
        layout: &StepStateLayout,
        ring_rows: usize,
    ) -> Result<Self, EngError> {
        Self::from_layout_bounded_kv_inner(a, layout, ring_rows, true)
    }

    fn from_layout_bounded_kv_inner<A: Alloc<Buf = B>>(
        a: &A,
        layout: &StepStateLayout,
        physical_rows: usize,
        derived_ring: bool,
    ) -> Result<Self, EngError> {
        layout.verify_layout()?;
        if layout.extra_fixed().bytes > 0 {
            return Err(EngError::BadRequest(
                "standalone step::State does not allocate auxiliary fixed rings".to_owned(),
            ));
        }
        if physical_rows == 0 || physical_rows > layout.rows() {
            return Err(EngError::BadRequest(format!(
                "bounded KV physical_rows ({physical_rows}) must be in 1..={}",
                layout.rows()
            )));
        }
        let raw_rings = if layout.qsa_raw_rings_bytes() == 0 {
            None
        } else {
            Some(a.zeroed(layout.qsa_raw_rings_bytes())?)
        };
        let rec = layout.recurrent();
        let recurrent_kind = (rec.slots > 0).then_some(rec.kind);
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
        let mut index_keys = Vec::with_capacity(attention.len());
        for visit in attention {
            if visit.sliding.is_none() {
                let phys = physical_rows.min(visit.physical_rows);
                let k_sub = standalone_plane_subregions(
                    visit.k_format,
                    visit.transform,
                    visit.row_shape,
                    phys,
                )?;
                let v_sub = visit
                    .v_format
                    .map(|vf| {
                        standalone_plane_subregions(vf, visit.transform, visit.row_shape, phys)
                    })
                    .transpose()?;
                visit_meta.push(VisitStateSpec {
                    row_shape: visit.row_shape,
                    physical_rows: phys,
                    k_format: visit.k_format,
                    v_format: visit.v_format,
                    k_hi_offset: k_sub.hi_offset,
                    k_scales_offset: k_sub.scales_offset,
                    k_sink_offset: k_sub.sink_offset,
                    v_hi_offset: v_sub.as_ref().map_or(0, |s| s.hi_offset),
                    v_scales_offset: v_sub.as_ref().map_or(0, |s| s.scales_offset),
                    v_sink_offset: v_sub.as_ref().map_or(0, |s| s.sink_offset),
                    sliding: visit.sliding,
                    indexer: visit.indexer,
                    transform: visit.transform,
                });
                keys.push(a.zeroed(k_sub.total_bytes)?);
                values.push(v_sub.map(|s| a.zeroed(s.total_bytes)).transpose()?);
                let index_key = match visit.indexer {
                    Some(indexer) => Some(a.zeroed(indexer.index_key_bytes(phys)?)?),
                    None => None,
                };
                index_keys.push(index_key);
            } else {
                visit_meta.push(VisitStateSpec {
                    row_shape: visit.row_shape,
                    physical_rows: visit.physical_rows,
                    k_format: visit.k_format,
                    v_format: visit.v_format,
                    k_hi_offset: visit.k_plane_hi_offset,
                    k_scales_offset: visit.k_plane_scales_offset,
                    k_sink_offset: visit.k_plane_sink_offset,
                    v_hi_offset: visit.v_plane_hi_offset,
                    v_scales_offset: visit.v_plane_scales_offset,
                    v_sink_offset: visit.v_plane_sink_offset,
                    sliding: visit.sliding,
                    indexer: visit.indexer,
                    transform: visit.transform,
                });
                keys.push(a.zeroed(visit.k_plane_bytes)?);
                values.push(
                    visit
                        .v_format
                        .map(|_| a.zeroed(visit.v_plane_bytes))
                        .transpose()?,
                );
                let index_key = match visit.indexer {
                    Some(indexer) => Some(a.zeroed(indexer.index_key_bytes(visit.physical_rows)?)?),
                    None => None,
                };
                index_keys.push(index_key);
            }
        }

        Ok(Self {
            rows: layout.rows(),
            epoch: std::sync::atomic::AtomicU64::new(0),
            last_transition: std::sync::atomic::AtomicU8::new(0),
            backing: std::sync::atomic::AtomicU64::new(0),
            recurrent_slots: rec.slots,
            recurrent_kind,
            position_encoding: layout.position_encoding().cloned(),
            visit_meta,
            ring,
            record,
            keys,
            values,
            index_keys,
            raw_rings,
            external_kv: None,
            derived_ring,
            #[cfg(feature = "native-cuda")]
            vmm_f16: None,
        })
    }

    /// Allocates the zeroed per-visit state described by a validated [`StepStateLayout`]. Validates
    /// layout invariants before allocating so planners and state buffers cannot drift.
    pub(crate) fn from_layout<A: Alloc<Buf = B>>(
        a: &A,
        layout: &StepStateLayout,
    ) -> Result<Self, EngError> {
        Self::from_layout_with_kv_backing(a, layout, StandaloneKvBacking::Owned)
    }

    /// Allocates recurrent and metadata state with per-visit attention KV planes backed by an
    /// external shared physical block pool. Uses 0 bytes of per-session private KV allocation.
    #[cfg_attr(not(feature = "native-cuda"), allow(dead_code))]
    pub(crate) fn from_layout_external_kv<A: Alloc<Buf = B>>(
        a: &A,
        layout: &StepStateLayout,
    ) -> Result<Self, EngError> {
        Self::from_layout_with_kv_backing(a, layout, StandaloneKvBacking::ExternalPool)
    }

    /// Shared standalone-state construction for private owned KV planes and externally pooled KV
    /// planes. Both modes allocate the same validated recurrent state, visit metadata, indexer
    /// keys, and raw rings. Only private K/V planes and the external-pool guard differ.
    fn from_layout_with_kv_backing<A: Alloc<Buf = B>>(
        a: &A,
        layout: &StepStateLayout,
        kv_backing: StandaloneKvBacking,
    ) -> Result<Self, EngError> {
        Self::validate_standalone_layout(layout)?;
        let AllocatedRecurrent {
            raw_rings,
            ring,
            record,
            slots: recurrent_slots,
            kind: recurrent_kind,
        } = Self::allocate_recurrent_state(a, layout)?;
        let attention = layout.attention();
        let owns_private_planes = matches!(kv_backing, StandaloneKvBacking::Owned);
        let mut visit_meta = Vec::with_capacity(attention.len());
        let mut keys = Vec::with_capacity(if owns_private_planes {
            attention.len()
        } else {
            0
        });
        let mut values = Vec::with_capacity(if owns_private_planes {
            attention.len()
        } else {
            0
        });
        let mut index_keys = Vec::with_capacity(attention.len());
        for visit in attention {
            visit_meta.push(Self::visit_state_spec(visit));
            if owns_private_planes {
                keys.push(a.zeroed(visit.k_plane_bytes)?);
                let value = if visit.v_format.is_some() {
                    Some(a.zeroed(visit.v_plane_bytes)?)
                } else {
                    None
                };
                values.push(value);
            }
            let index_key = match visit.indexer {
                Some(indexer) => Some(a.zeroed(indexer.index_key_bytes(visit.physical_rows)?)?),
                None => None,
            };
            index_keys.push(index_key);
        }
        let external_kv = match kv_backing {
            StandaloneKvBacking::Owned => None,
            StandaloneKvBacking::ExternalPool => Some(a.zeroed(16)?),
        };
        Ok(Self {
            rows: layout.rows(),
            epoch: std::sync::atomic::AtomicU64::new(0),
            last_transition: std::sync::atomic::AtomicU8::new(0),
            backing: std::sync::atomic::AtomicU64::new(0),
            recurrent_slots,
            recurrent_kind,
            position_encoding: layout.position_encoding().cloned(),
            visit_meta,
            ring,
            record,
            keys,
            values,
            index_keys,
            raw_rings,
            external_kv,
            derived_ring: false,
            #[cfg(feature = "native-cuda")]
            vmm_f16: None,
        })
    }

    /// True for linear attention KV planes backing a fixed circular ring for derived attention.
    #[cfg_attr(not(any(test, feature = "native-cuda")), allow(dead_code))]
    pub(crate) fn is_derived_ring(&self) -> bool {
        self.derived_ring
    }

    /// Updates logical sequence capacity metadata in O(1) for fixed physical ring capacity.
    #[cfg_attr(not(any(test, feature = "native-cuda")), allow(dead_code))]
    pub(crate) fn set_logical_rows(&mut self, rows: usize) {
        self.rows = rows;
    }

    /// True for attention KV planes living in an external shared block pool rather
    /// than `self.keys`.
    #[cfg_attr(not(feature = "native-cuda"), allow(dead_code))]
    pub(crate) fn is_external_kv(&self) -> bool {
        self.external_kv.is_some()
    }

    /// Updates logical sequence capacity metadata in O(1) for externally pooled KV planes.
    #[cfg_attr(not(feature = "native-cuda"), allow(dead_code))]
    pub(crate) fn set_external_kv_rows(&mut self, rows: usize) {
        self.rows = rows;
        for meta in &mut self.visit_meta {
            if meta.sliding.is_none() {
                meta.physical_rows = rows;
            }
        }
    }

    /// The number of sequence positions the carried state supports.
    pub(crate) fn rows(&self) -> usize {
        self.rows
    }

    /// Physical rows of the linear attention KV planes that a bounded hot pool allocates below the
    /// logical capacity. `None` for a dense, derived-ring, or externally pooled state.
    #[cfg_attr(not(feature = "native-cuda"), allow(dead_code))]
    pub(crate) fn bounded_kv_rows(&self) -> Option<usize> {
        if self.derived_ring || self.external_kv.is_some() {
            return None;
        }
        let first = self.visit_meta.iter().find(|spec| spec.sliding.is_none())?;
        (first.physical_rows < self.rows).then_some(first.physical_rows)
    }

    /// The session-state epoch (contract 4): how many rewinds, restores and rollbacks the
    /// step's running state has taken.
    #[allow(
        dead_code,
        reason = "read at a checkpoint by the session-state identity's first production consumer"
    )]
    pub(crate) fn epoch(&self) -> u64 {
        self.epoch.load(std::sync::atomic::Ordering::Relaxed)
    }

    /// The transition that last advanced the epoch, or `None` while the state is untouched.
    #[allow(
        dead_code,
        reason = "read with the epoch at a checkpoint by the session-state identity's first production consumer"
    )]
    pub(crate) fn last_transition(&self) -> Option<StateTransition> {
        StateTransition::from_code(
            self.last_transition
                .load(std::sync::atomic::Ordering::Relaxed),
        )
    }
    /// Contract 4 lifecycle gate: the one place the session-state epoch advances. A rewind,
    /// rollback, restore, or reset passes here once as it starts to write. Thus a transition
    /// that fails part-way leaves a state no checkpoint of its origin can be equated with (S5). A
    /// transition rejected before it writes does not pass here. Capacity growth does not pass here
    /// either: it is computationally transparent and keeps the epoch.
    pub(crate) fn lifecycle(&self, transition: StateTransition) {
        self.last_transition
            .store(transition as u8, std::sync::atomic::Ordering::Relaxed);
        self.epoch
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
    /// The backing generation (contract 4): how many times the physical buffers behind the
    /// state were replaced since it was built.
    #[allow(
        dead_code,
        reason = "read by the async snapshot import with native-cuda; on the other builds it is read with the epoch at a checkpoint by the session-state identity's first production consumer"
    )]
    pub(crate) fn backing_generation(&self) -> u64 {
        self.backing.load(std::sync::atomic::Ordering::Relaxed)
    }
    /// Contract 4 backing change: the state moved to other physical buffers with its rows
    /// and lifecycle epoch intact: capacity growth ([`Self::grow_cuda`]) and an attend-cache
    /// replacement ([`Self::replace_attend_cache`]).
    fn rebacked(&self) {
        self.backing
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }

    /// Number of recurrent mixer slots carried by this state.
    #[cfg_attr(
        not(any(test, feature = "native-cuda")),
        expect(dead_code, reason = "slot count accessor used on CUDA and tests")
    )]
    pub(crate) fn recurrent_slots(&self) -> usize {
        self.recurrent_slots
    }

    /// Number of attention visit slots carried by this state.
    #[cfg_attr(
        not(any(
            test,
            feature = "native-cuda",
            all(feature = "native-metal", target_os = "macos", target_arch = "aarch64")
        )),
        expect(dead_code, reason = "slot count accessor used on CUDA/Metal and tests")
    )]
    pub(crate) fn attention_slots(&self) -> usize {
        self.visit_meta.len()
    }

    /// Per-visit metadata for attention slot `slot`.
    #[cfg_attr(
        not(any(
            test,
            feature = "native-cuda",
            all(feature = "native-metal", target_os = "macos", target_arch = "aarch64")
        )),
        expect(
            dead_code,
            reason = "per-visit metadata accessor used on CUDA/Metal and tests"
        )
    )]
    pub(crate) fn visit_spec(&self, slot: usize) -> Result<VisitStateSpec, EngError> {
        self.visit_meta
            .get(slot)
            .copied()
            .ok_or_else(|| Self::missing("attention visit"))
    }

    /// True for states with at least one attention visit carrying a quantized or packed KV plane.
    /// That requires f32 post-RoPE scratch rows even with other visits staying F16.
    #[cfg_attr(
        not(any(test, feature = "native-cuda")),
        allow(
            dead_code,
            reason = "checked by CUDA LoopStep heterogeneous visit allocation"
        )
    )]
    pub(crate) fn has_quantized_visit(&self) -> bool {
        self.visit_meta.iter().any(VisitStateSpec::is_quantized)
    }

    /// Key plane buffer for attention slot `slot`.
    #[cfg_attr(
        not(any(
            test,
            feature = "native-cuda",
            all(feature = "native-metal", target_os = "macos", target_arch = "aarch64")
        )),
        expect(
            dead_code,
            reason = "per-visit plane accessor used on CUDA/Metal and tests"
        )
    )]
    pub(crate) fn key_buffer(&self, slot: usize) -> Result<&B, EngError> {
        self.keys
            .get(slot)
            .ok_or_else(|| Self::missing("attention key plane"))
    }

    /// Value plane buffer for attention slot `slot` (`None` for single-plane latent visits).
    #[cfg_attr(
        not(any(
            test,
            feature = "native-cuda",
            all(feature = "native-metal", target_os = "macos", target_arch = "aarch64")
        )),
        expect(
            dead_code,
            reason = "per-visit plane accessor used on CUDA/Metal and tests"
        )
    )]
    pub(crate) fn value_buffer(&self, slot: usize) -> Result<Option<&B>, EngError> {
        self.values
            .get(slot)
            .map(Option::as_ref)
            .ok_or_else(|| Self::missing("attention value plane"))
    }

    /// The indexer state of attention slot `slot`: its pooled keys, the visits' raw rings and
    /// this visit's offset in them. Refused for a visit the layout gives no indexer.
    #[cfg_attr(
        not(any(
            test,
            feature = "native-cuda",
            all(feature = "native-metal", target_os = "macos", target_arch = "aarch64")
        )),
        expect(
            dead_code,
            reason = "indexer state accessor used on CUDA, Metal, and tests"
        )
    )]
    pub(crate) fn indexer_cache_for<D: Device<Buffer = B>>(
        &self,
        slot: usize,
    ) -> Result<IndexerCache<'_, D>, EngError> {
        let keys = self.indexer_key_plane(slot)?;
        let rings = self
            .raw_rings
            .as_ref()
            .ok_or_else(|| Self::missing("attention indexer raw ring"))?;
        let ring_off = self.indexer_ring(slot)?.start;
        Ok(IndexerCache {
            spec: self
                .visit_spec(slot)?
                .indexer
                .expect("checked with the plane"),
            keys,
            rings,
            ring_off,
        })
    }

    /// Optional recurrent convolution ring buffer for states carrying recurrent visits.
    #[cfg_attr(
        not(all(feature = "native-metal", target_os = "macos", target_arch = "aarch64")),
        allow(dead_code, reason = "used by streaming Metal persistence")
    )]
    pub(crate) fn ring_buffer(&self) -> Option<&B> {
        self.ring.as_ref()
    }

    /// Optional recurrent state record buffer for states carrying recurrent visits.
    #[cfg_attr(
        not(all(feature = "native-metal", target_os = "macos", target_arch = "aarch64")),
        allow(dead_code, reason = "used by streaming Metal persistence")
    )]
    pub(crate) fn record_buffer(&self) -> Option<&B> {
        self.record.as_ref()
    }

    /// Disjoint mutable access to the recurrent ring/record buffers and per-visit K/V planes
    /// for direct unified-memory streaming restore.
    #[cfg(all(feature = "native-metal", target_os = "macos", target_arch = "aarch64"))]
    #[allow(clippy::type_complexity)]
    pub(crate) fn streaming_buffers_mut(
        &mut self,
    ) -> (
        Option<&mut B>,
        Option<&mut B>,
        Vec<(&mut B, Option<&mut B>, VisitStateSpec)>,
    ) {
        let visits = self
            .keys
            .iter_mut()
            .zip(self.values.iter_mut())
            .zip(self.visit_meta.iter().copied())
            .map(|((k, v), spec)| (k, v.as_mut(), spec))
            .collect();
        (self.ring.as_mut(), self.record.as_mut(), visits)
    }

    /// The pooled keys of attention slot `slot`, `f32 [cap_blocks][head_dim]`.
    /// Refused for a visit the layout gives no indexer.
    #[cfg_attr(
        not(any(
            test,
            feature = "native-cuda",
            all(feature = "native-metal", target_os = "macos", target_arch = "aarch64")
        )),
        expect(
            dead_code,
            reason = "indexer state accessor used on CUDA, Metal, and tests"
        )
    )]
    pub(crate) fn indexer_key_plane(&self, slot: usize) -> Result<&B, EngError> {
        if self.visit_spec(slot)?.indexer.is_none() {
            return Err(Self::missing("attention indexer"));
        }
        self.index_keys
            .get(slot)
            .and_then(Option::as_ref)
            .ok_or_else(|| Self::missing("attention indexer key plane"))
    }

    /// The bytes of attention slot `slot` in the raw rings, `f32 [ratio][head_dim]` for the
    /// visits with an indexer in visit order.
    #[cfg_attr(
        not(any(
            test,
            feature = "native-cuda",
            all(feature = "native-metal", target_os = "macos", target_arch = "aarch64")
        )),
        expect(
            dead_code,
            reason = "indexer state accessor used on CUDA, Metal, and tests"
        )
    )]
    pub(crate) fn indexer_ring(&self, slot: usize) -> Result<std::ops::Range<usize>, EngError> {
        let indexer = self
            .visit_spec(slot)?
            .indexer
            .ok_or_else(|| Self::missing("attention indexer"))?;
        let mut ring_off = 0usize;
        for earlier in &self.visit_meta[..slot] {
            if let Some(indexer) = earlier.indexer {
                ring_off += indexer.raw_ring_bytes()?;
            }
        }
        Ok(ring_off..ring_off + indexer.raw_ring_bytes()?)
    }

    /// The buffers a sequence cannot cut back to an earlier position: the rings, the records,
    /// and the indexer's raw rings. The open block's keys are written before the block completes.
    pub(crate) fn running(&self) -> impl Iterator<Item = &B> {
        self.ring
            .iter()
            .chain(self.record.iter())
            .chain(self.raw_rings.iter())
    }

    /// Every carried buffer. The running ones come first, in `running()`'s order: callers reach
    /// the positional planes with `skip(running().count())`.
    pub(crate) fn buffers(&self) -> impl Iterator<Item = &B> {
        self.running()
            .chain(self.keys.iter())
            .chain(self.values.iter().filter_map(Option::as_ref))
            .chain(self.index_keys.iter().filter_map(Option::as_ref))
    }

    /// Queues the zeros of a new sequence on `stream` for device `D`.
    pub(crate) fn reset_on<D: Device<Buffer = B>>(
        &self,
        stream: &D::Stream,
    ) -> Result<(), EngError> {
        self.lifecycle(StateTransition::Reset);
        self.buffers()
            .try_for_each(|buffer| D::zero_buffer(buffer, stream))
    }

    /// Queues zeros for the carried running state alone, leaving position-addressed KV cache
    /// planes intact so a later request can restore a kept prefix.
    #[cfg_attr(
        not(all(feature = "native-metal", target_os = "macos", target_arch = "aarch64")),
        allow(dead_code, reason = "called by native Metal warm prefix restoration")
    )]
    pub(crate) fn reset_running_on<D: Device<Buffer = B>>(
        &self,
        stream: &D::Stream,
    ) -> Result<(), EngError> {
        self.lifecycle(StateTransition::ResetRunning);
        self.running()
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
        if let Some(sentinel) = &self.external_kv {
            return Ok(Cache {
                slot,
                k: sentinel,
                v: sentinel,
                rows: meta.physical_rows,
                window: meta.sliding.map(|s| s.window),
                ring: 0,
            });
        }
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
                ring: if meta.sliding.is_some() || self.derived_ring {
                    meta.physical_rows
                } else {
                    0
                },
            }),
            (Some(_), None) => Err(Self::missing("attention value plane")),
            _ => Err(Self::missing("attention cache")),
        }
    }
}

#[cfg(all(feature = "native-metal", target_os = "macos", target_arch = "aarch64"))]
impl State<crate::kernels::metal::DeviceBuffer> {
    pub(super) fn metal_visit_formats_supported(
        k_format: KvFormat,
        v_format: Option<KvFormat>,
    ) -> bool {
        let supported_kv = |f: KvFormat| f == KvFormat::F16 || f == super::layout::KV_INT8_G32;
        match v_format {
            Some(vf) => supported_kv(k_format) && supported_kv(vf),
            None => k_format == KvFormat::F16,
        }
    }

    fn validate_grow_metal(&self, layout: &StepStateLayout, fed: usize) -> Result<(), EngError> {
        let old_rows = self.rows;
        let new_rows = layout.rows();
        if fed > old_rows || fed > new_rows {
            return Err(EngError::BadRequest(format!(
                "metal step state grow: fed {fed} exceeds old {old_rows} or new {new_rows} rows"
            )));
        }
        if self.derived_ring {
            return Err(EngError::BadRequest(
                "metal step state grow: derived_ring KV backing is unsupported".to_owned(),
            ));
        }
        let target_visits = layout.attention();
        if self.visit_meta.len() != target_visits.len() {
            return Err(EngError::BadRequest(
                "metal step state grow: target layout does not match source state structure"
                    .to_owned(),
            ));
        }
        for (slot, (src_spec, dst_spec)) in self.visit_meta.iter().zip(target_visits).enumerate() {
            if src_spec.row_shape != dst_spec.row_shape
                || src_spec.k_format != dst_spec.k_format
                || src_spec.v_format != dst_spec.v_format
                || src_spec.sliding != dst_spec.sliding
                || src_spec.indexer != dst_spec.indexer
                || src_spec.transform != KvTransformMeta::NONE
                || dst_spec.transform != KvTransformMeta::NONE
                || !Self::metal_visit_formats_supported(src_spec.k_format, src_spec.v_format)
            {
                return Err(EngError::BadRequest(format!(
                    "metal step state grow: attention visit {slot} geometry mismatch or unsupported format"
                )));
            }
            if src_spec.sliding.is_none()
                && (fed > src_spec.physical_rows || fed > dst_spec.physical_rows)
            {
                return Err(EngError::BadRequest(format!(
                    "metal step state grow: visit {slot} fed {fed} exceeds physical rows ({} -> {})",
                    src_spec.physical_rows, dst_spec.physical_rows
                )));
            }
        }
        Ok(())
    }

    fn copy_metal_kv_planes(
        &self,
        f: &mut crate::kernels::metal::Frame,
        grown: &Self,
        fed: usize,
    ) -> Result<(), EngError> {
        let copy_all = |f: &mut crate::kernels::metal::Frame,
                        src: &crate::kernels::metal::DeviceBuffer,
                        dst: &crate::kernels::metal::DeviceBuffer|
         -> Result<(), EngError> {
            let len = src.bytes();
            if dst.bytes() != len {
                return Err(EngError::BadRequest(
                    "metal step state grow: fixed allocation byte mismatch".to_owned(),
                ));
            }
            if len == 0 {
                return Ok(());
            }
            f.copy(&src.range(0, len)?, &dst.range(0, len)?)
        };
        if let (Some(src), Some(dst)) = (&self.raw_rings, &grown.raw_rings) {
            copy_all(f, src, dst)?;
        }
        for (slot, src_spec) in self.visit_meta.iter().enumerate() {
            if self.index_keys[slot].is_some() != grown.index_keys[slot].is_some() {
                return Err(EngError::BadRequest(format!(
                    "metal step state grow: visit {slot} indexer plane presence mismatch"
                )));
            }
            if src_spec.sliding.is_some() {
                copy_all(f, &self.keys[slot], &grown.keys[slot])?;
                if let (Some(sv), Some(dv)) = (&self.values[slot], &grown.values[slot]) {
                    copy_all(f, sv, dv)?;
                }
                if let (Some(si), Some(di)) = (&self.index_keys[slot], &grown.index_keys[slot]) {
                    copy_all(f, si, di)?;
                }
                continue;
            }
            let k_row_bytes =
                usize::try_from(src_spec.k_format.plane_position_bytes(src_spec.row_shape)?)
                    .map_err(|_| EngError::MemoryPlan("metal grow k_row_bytes overflow".into()))?;
            let k_len = fed
                .checked_mul(k_row_bytes)
                .ok_or_else(|| EngError::MemoryPlan("metal grow k_len overflow".into()))?;
            if k_len > 0 {
                f.copy(
                    &self.keys[slot].range(0, k_len)?,
                    &grown.keys[slot].range(0, k_len)?,
                )?;
            }
            if let (Some(sv), Some(dv), Some(vf)) =
                (&self.values[slot], &grown.values[slot], src_spec.v_format)
            {
                let v_row_bytes = usize::try_from(vf.plane_position_bytes(src_spec.row_shape)?)
                    .map_err(|_| EngError::MemoryPlan("metal grow v_row_bytes overflow".into()))?;
                let v_len = fed
                    .checked_mul(v_row_bytes)
                    .ok_or_else(|| EngError::MemoryPlan("metal grow v_len overflow".into()))?;
                if v_len > 0 {
                    f.copy(&sv.range(0, v_len)?, &dv.range(0, v_len)?)?;
                }
            }
            if let (Some(si), Some(di), Some(indexer)) = (
                &self.index_keys[slot],
                &grown.index_keys[slot],
                src_spec.indexer,
            ) {
                let bytes = indexer.index_key_bytes(fed)?;
                if bytes > 0 {
                    f.copy(&si.range(0, bytes)?, &di.range(0, bytes)?)?;
                }
            }
        }
        Ok(())
    }

    /// Reallocates carried state on Metal unified memory to `layout`. Keeps recurrent slots, full
    /// sliding-window rings, and the first `fed` rows of each linear attention plane. Supported
    /// planes are `F16` or `Int8G32` K+V planes, and `F16` single-plane states, with no KV
    /// transform. Also carries matching QSA indexer key planes and open-block raw rings. Leaves
    /// slack above `fed` zeroed. Keeps the lifecycle epoch and advances the backing generation.
    pub(crate) fn grow_metal(
        &self,
        ctx: &crate::kernels::metal::MetalContext,
        frame: &mut crate::kernels::metal::MetalFrame,
        layout: &StepStateLayout,
        fed: usize,
    ) -> Result<Self, EngError> {
        self.validate_grow_metal(layout, fed)?;
        let grown = Self::from_layout(
            &super::scratch::Zeroed(super::scratch::OnMetal(ctx)),
            layout,
        )?;
        if self.ring.as_ref().map(|b| b.bytes()) != grown.ring.as_ref().map(|b| b.bytes())
            || self.record.as_ref().map(|b| b.bytes()) != grown.record.as_ref().map(|b| b.bytes())
            || self.raw_rings.as_ref().map(|b| b.bytes())
                != grown.raw_rings.as_ref().map(|b| b.bytes())
            || self.visit_meta.len() != grown.visit_meta.len()
            || self.index_keys.len() != grown.index_keys.len()
        {
            return Err(EngError::BadRequest(
                "metal step state grow: target layout does not match source state structure"
                    .to_owned(),
            ));
        }
        let mut f = frame.borrow_mut();
        let copy_all = |f: &mut crate::kernels::metal::Frame,
                        src: &crate::kernels::metal::DeviceBuffer,
                        dst: &crate::kernels::metal::DeviceBuffer|
         -> Result<(), EngError> {
            let len = src.bytes();
            if dst.bytes() != len {
                return Err(EngError::BadRequest(
                    "metal step state grow: fixed allocation byte mismatch".to_owned(),
                ));
            }
            if len == 0 {
                return Ok(());
            }
            f.copy(&src.range(0, len)?, &dst.range(0, len)?)
        };
        if let (Some(src), Some(dst)) = (&self.ring, &grown.ring) {
            copy_all(&mut f, src, dst)?;
        }
        if let (Some(src), Some(dst)) = (&self.record, &grown.record) {
            copy_all(&mut f, src, dst)?;
        }
        grown
            .epoch
            .store(self.epoch(), std::sync::atomic::Ordering::Relaxed);
        grown.last_transition.store(
            self.last_transition
                .load(std::sync::atomic::Ordering::Relaxed),
            std::sync::atomic::Ordering::Relaxed,
        );
        grown.backing.store(
            self.backing_generation(),
            std::sync::atomic::Ordering::Relaxed,
        );
        grown.rebacked();
        if fed > 0 {
            self.copy_metal_kv_planes(&mut f, &grown, fed)?;
        }
        f.drain()?;
        Ok(grown)
    }

    /// Reports whether this Metal state can round-trip canonical full-KV snapshots (`F16` and
    /// `KV_INT8_G32` K+V planes, `F16` single-plane states, and QSA index keys, without derived
    /// rings or KV transforms).
    pub(crate) fn supports_metal_snapshot(&self) -> bool {
        if self.derived_ring {
            return false;
        }
        self.visit_meta.iter().all(|spec| {
            spec.transform == KvTransformMeta::NONE
                && Self::metal_visit_formats_supported(spec.k_format, spec.v_format)
        })
    }

    /// Reports whether any attention visit carries a QSA sparse indexer.
    pub(crate) fn has_indexer(&self) -> bool {
        self.visit_meta.iter().any(|spec| spec.indexer.is_some())
    }

    #[allow(clippy::too_many_arguments)]
    fn export_metal_plane(
        buf: &crate::kernels::metal::DeviceBuffer,
        row_shape: KvRowShape,
        format: KvFormat,
        snap_rows: usize,
        src_row_skip: usize,
        runs: &[(usize, usize)],
        data: &mut [u8],
        plane_host_off: usize,
    ) -> Result<(), EngError> {
        if snap_rows == 0 {
            return Ok(());
        }
        let kv_heads = row_shape.heads_kv as usize;
        let head_dim = row_shape.head_dim as usize;
        if format == KvFormat::F16 {
            let row_bytes = kv_heads * head_dim * size_of::<u16>();
            let mut logical_off = src_row_skip;
            for &(cell_start, run_rows) in runs {
                if run_rows == 0 {
                    continue;
                }
                let bytes = buf.read(cell_start * row_bytes, run_rows * row_bytes)?;
                let dst = plane_host_off + logical_off * row_bytes;
                data[dst..dst + bytes.len()].copy_from_slice(&bytes);
                logical_off += run_rows;
            }
            return Ok(());
        }
        if format != super::layout::KV_INT8_G32 {
            return Err(EngError::BadRequest(format!(
                "metal step state snapshot: unsupported KV format {format:?}"
            )));
        }
        let single_head = KvRowShape {
            heads_kv: 1,
            head_dim: row_shape.head_dim,
        };
        let (lo_u64, hi_u64) = format.split_plane_bytes(single_head)?;
        let sc_u64 = format.scale_bytes(single_head)?;
        let (lo_row, hi_row, scale_row) = (lo_u64 as usize, hi_u64 as usize, sc_u64 as usize);
        if hi_row != 0 || scale_row == 0 {
            return Err(EngError::BadRequest(format!(
                "metal step state snapshot: unexpected KV_INT8_G32 geometry {row_shape:?}"
            )));
        }
        let head_bytes = lo_row + scale_row;
        let row_bytes = kv_heads * head_bytes;
        let lo_total = kv_heads * snap_rows * lo_row;
        let mut logical_row = src_row_skip;
        for &(cell_start, run_rows) in runs {
            if run_rows == 0 {
                continue;
            }
            let raw = buf.read(cell_start * row_bytes, run_rows * row_bytes)?;
            for r in 0..run_rows {
                let row_src = r * row_bytes;
                for h in 0..kv_heads {
                    let head_src = row_src + h * head_bytes;
                    let code_dst = plane_host_off + (h * snap_rows + logical_row + r) * lo_row;
                    let scale_dst =
                        plane_host_off + lo_total + (h * snap_rows + logical_row + r) * scale_row;
                    data[code_dst..code_dst + lo_row]
                        .copy_from_slice(&raw[head_src..head_src + lo_row]);
                    data[scale_dst..scale_dst + scale_row]
                        .copy_from_slice(&raw[head_src + lo_row..head_src + head_bytes]);
                }
            }
            logical_row += run_rows;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn import_metal_plane(
        buf: &crate::kernels::metal::DeviceBuffer,
        row_shape: KvRowShape,
        format: KvFormat,
        snap_rows: usize,
        src_row_skip: usize,
        runs: &[(usize, usize)],
        data: &[u8],
        plane_host_off: usize,
    ) -> Result<(), EngError> {
        if snap_rows == 0 {
            return Ok(());
        }
        let kv_heads = row_shape.heads_kv as usize;
        let head_dim = row_shape.head_dim as usize;
        if format == KvFormat::F16 {
            let row_bytes = kv_heads * head_dim * size_of::<u16>();
            let mut logical_off = src_row_skip;
            for &(cell_start, run_rows) in runs {
                if run_rows == 0 {
                    continue;
                }
                let len = run_rows * row_bytes;
                let src = plane_host_off + logical_off * row_bytes;
                buf.write(cell_start * row_bytes, &data[src..src + len])?;
                logical_off += run_rows;
            }
            return Ok(());
        }
        if format != super::layout::KV_INT8_G32 {
            return Err(EngError::BadRequest(format!(
                "metal step state restore: unsupported KV format {format:?}"
            )));
        }
        let single_head = KvRowShape {
            heads_kv: 1,
            head_dim: row_shape.head_dim,
        };
        let (lo_u64, hi_u64) = format.split_plane_bytes(single_head)?;
        let sc_u64 = format.scale_bytes(single_head)?;
        let (lo_row, hi_row, scale_row) = (lo_u64 as usize, hi_u64 as usize, sc_u64 as usize);
        if hi_row != 0 || scale_row == 0 {
            return Err(EngError::BadRequest(format!(
                "metal step state restore: unexpected KV_INT8_G32 geometry {row_shape:?}"
            )));
        }
        let head_bytes = lo_row + scale_row;
        let row_bytes = kv_heads * head_bytes;
        let lo_total = kv_heads * snap_rows * lo_row;
        let mut logical_row = src_row_skip;
        for &(cell_start, run_rows) in runs {
            if run_rows == 0 {
                continue;
            }
            let mut raw = try_alloc_zeroed(run_rows * row_bytes)?;
            for r in 0..run_rows {
                let row_dst = r * row_bytes;
                for h in 0..kv_heads {
                    let head_dst = row_dst + h * head_bytes;
                    let code_src = plane_host_off + (h * snap_rows + logical_row + r) * lo_row;
                    let scale_src =
                        plane_host_off + lo_total + (h * snap_rows + logical_row + r) * scale_row;
                    raw[head_dst..head_dst + lo_row]
                        .copy_from_slice(&data[code_src..code_src + lo_row]);
                    raw[head_dst + lo_row..head_dst + head_bytes]
                        .copy_from_slice(&data[scale_src..scale_src + scale_row]);
                }
            }
            buf.write(cell_start * row_bytes, &raw)?;
            logical_row += run_rows;
        }
        Ok(())
    }

    #[allow(clippy::type_complexity)]
    fn visit_runs_for_snapshot(
        spec: &VisitStateSpec,
        snap_v: &VisitSnapshotShape,
        snap_fed: usize,
        target_fed: usize,
    ) -> Result<(usize, usize, Vec<(usize, usize)>), EngError> {
        let snap_range = snap_v.stored_range(snap_fed);
        let snap_rows = snap_range.len();
        let (copy_start, runs) = match spec.sliding {
            Some(sw) => {
                let (start, len) = if target_fed == snap_fed {
                    (snap_range.start, snap_rows)
                } else {
                    let need_start = target_fed.saturating_sub(sw.window);
                    (need_start, target_fed - need_start)
                };
                (start, ring_cell_runs(start, len, sw.ring_capacity))
            }
            None => {
                let runs = if target_fed == 0 {
                    Vec::new()
                } else {
                    vec![(0, target_fed)]
                };
                (0, runs)
            }
        };
        let src_row_skip = copy_start.checked_sub(snap_range.start).ok_or_else(|| {
            EngError::BadRequest(format!(
                "step state snapshot: copy start {copy_start} precedes stored row {}",
                snap_range.start
            ))
        })?;
        Ok((snap_rows, src_row_skip, runs))
    }

    /// Exports carried recurrent buffers and the kept rows of every attention plane on Metal into
    /// a canonical host [`StateSnapshot`], draining pending GPU work before CPU reads. Translates
    /// Metal's interleaved position-major `KV_INT8_G32` rows into canonical split-plane layout.
    pub(crate) fn export_metal_snapshot(
        &self,
        frame: &crate::kernels::metal::MetalFrame,
        fed: usize,
    ) -> Result<StateSnapshot, EngError> {
        if !self.supports_metal_snapshot() {
            return Err(EngError::BadRequest(
                "metal step state snapshot: unsupported KV format, transform, or derived ring"
                    .into(),
            ));
        }
        self.check_snapshot(fed, 0)?;
        frame.drain()?;
        let shape = self.snapshot_shape();
        let mut data = try_alloc_zeroed(shape.bytes(fed)?)?;
        let mut host_off = 0usize;
        for buf in self.running() {
            let len = buf.bytes();
            if len > 0 {
                let bytes = buf.read(0, len)?;
                data[host_off..host_off + len].copy_from_slice(&bytes);
                host_off += len;
            }
        }
        for (slot, ((spec, snap_v), (k_buf, v_buf))) in self
            .visit_meta
            .iter()
            .zip(&shape.visits)
            .zip(self.keys.iter().zip(&self.values))
            .enumerate()
        {
            let (snap_rows, src_row_skip, runs) =
                Self::visit_runs_for_snapshot(spec, snap_v, fed, fed)?;
            Self::export_metal_plane(
                k_buf,
                spec.row_shape,
                spec.k_format,
                snap_rows,
                src_row_skip,
                &runs,
                &mut data,
                host_off,
            )?;
            host_off += snapshot_plane_bytes_with_transform(
                snap_rows,
                spec.row_shape,
                spec.k_format,
                spec.transform,
            )?;
            if let (Some(vb), Some(vf)) = (v_buf, spec.v_format) {
                Self::export_metal_plane(
                    vb,
                    spec.row_shape,
                    vf,
                    snap_rows,
                    src_row_skip,
                    &runs,
                    &mut data,
                    host_off,
                )?;
                host_off += snapshot_plane_bytes_with_transform(
                    snap_rows,
                    spec.row_shape,
                    vf,
                    spec.transform,
                )?;
            }
            if let (Some(indexer), Some(Some(ib))) = (spec.indexer, self.index_keys.get(slot)) {
                let len = indexer.index_key_bytes(snap_rows)?;
                if len > 0 {
                    let bytes = ib.read(0, len)?;
                    data[host_off..host_off + len].copy_from_slice(&bytes);
                    host_off += len;
                }
            }
        }
        StateSnapshot::from_parts(shape, fed, data)
    }

    /// Restores a canonical host [`StateSnapshot`] into this Metal state at `target_fed`
    /// (`<= snap.fed()`). Translates canonical split-plane `KV_INT8_G32` data into Metal's
    /// interleaved position-major layout, validates before writing, and clears state on error.
    pub(crate) fn import_metal_snapshot_at(
        &self,
        frame: &crate::kernels::metal::MetalFrame,
        snap: &StateSnapshot,
        target_fed: usize,
    ) -> Result<(), EngError> {
        if !self.supports_metal_snapshot() {
            return Err(EngError::BadRequest(
                "metal step state restore: unsupported KV format, transform, or derived ring"
                    .into(),
            ));
        }
        self.validate_import(snap, target_fed)?;
        frame.drain()?;
        self.lifecycle(StateTransition::Restore);
        let result = (|| -> Result<(), EngError> {
            let mut host_off = 0usize;
            for buf in self.running() {
                let len = buf.bytes();
                if len > 0 {
                    buf.write(0, &snap.data[host_off..host_off + len])?;
                    host_off += len;
                }
            }
            for (slot, ((spec, snap_v), (k_buf, v_buf))) in self
                .visit_meta
                .iter()
                .zip(&snap.shape.visits)
                .zip(self.keys.iter().zip(&self.values))
                .enumerate()
            {
                let (snap_rows, src_row_skip, runs) =
                    Self::visit_runs_for_snapshot(spec, snap_v, snap.fed, target_fed)?;
                Self::import_metal_plane(
                    k_buf,
                    spec.row_shape,
                    spec.k_format,
                    snap_rows,
                    src_row_skip,
                    &runs,
                    &snap.data,
                    host_off,
                )?;
                host_off += snapshot_plane_bytes_with_transform(
                    snap_rows,
                    spec.row_shape,
                    spec.k_format,
                    spec.transform,
                )?;
                if let (Some(vb), Some(vf)) = (v_buf, spec.v_format) {
                    Self::import_metal_plane(
                        vb,
                        spec.row_shape,
                        vf,
                        snap_rows,
                        src_row_skip,
                        &runs,
                        &snap.data,
                        host_off,
                    )?;
                    host_off += snapshot_plane_bytes_with_transform(
                        snap_rows,
                        spec.row_shape,
                        vf,
                        spec.transform,
                    )?;
                }
                if let (Some(indexer), Some(Some(ib))) = (spec.indexer, self.index_keys.get(slot)) {
                    let len = indexer.index_key_bytes(snap_rows)?;
                    if len > 0 {
                        ib.write(0, &snap.data[host_off..host_off + len])?;
                        host_off += len;
                    }
                }
            }
            Ok(())
        })();
        if result.is_err() {
            let _ = self.reset_on::<super::rows::Metal>(frame);
            let _ = frame.drain();
        }
        result
    }

    /// Validates that this Metal state holds pure-attention two-plane `F16` or `KV_INT8_G32`
    /// caches without recurrent buffers, derived rings, indexers, or KV transforms, and returns
    /// `(visit_meta, heads_kv, head_dim, q8_kv, full_block_bytes)` for `SessionParkStore`.
    pub(crate) fn metal_park_layout(
        &self,
        block_tokens: usize,
    ) -> Result<
        (
            Vec<crate::family::session_park::AttentionVisitMeta>,
            usize,
            usize,
            bool,
            usize,
        ),
        EngError,
    > {
        use crate::family::session_park::{
            AttentionVisitKind, AttentionVisitMeta, SessionParkStore,
        };
        if block_tokens == 0 {
            return Err(EngError::BadRequest(
                "metal session park: block_tokens must be positive".to_owned(),
            ));
        }
        if !self.supports_metal_snapshot() || self.has_indexer() {
            return Err(EngError::BadRequest(
                "metal session park: unsupported KV format, indexer, transform, or derived ring"
                    .to_owned(),
            ));
        }
        if self.running().next().is_some() {
            return Err(EngError::BadRequest(
                "metal session park: recurrent Metal states are not supported".to_owned(),
            ));
        }
        let Some(first) = self.visit_meta.first() else {
            return Err(EngError::BadRequest(
                "metal session park: model has no attention visits".to_owned(),
            ));
        };
        let fmt = first.k_format;
        let q8_kv = fmt == super::layout::KV_INT8_G32;
        if fmt != KvFormat::F16 && !q8_kv {
            return Err(EngError::BadRequest(format!(
                "metal session park: unsupported KV format {fmt:?}"
            )));
        }
        let mut visit_meta = Vec::with_capacity(self.visit_meta.len());
        let mut max_global_block_bytes = 0usize;
        let mut heads_kv = first.row_shape.heads_kv as usize;
        let mut head_dim = first.row_shape.head_dim as usize;
        let mut saw_global = false;
        for (slot, spec) in self.visit_meta.iter().enumerate() {
            if spec.k_format != fmt || spec.v_format != Some(fmt) {
                return Err(EngError::BadRequest(format!(
                    "metal session park: visit {slot} requires uniform two-plane {fmt:?} KV"
                )));
            }
            let row_bytes = snapshot_plane_bytes_with_transform(
                1,
                spec.row_shape,
                spec.k_format,
                spec.transform,
            )?;
            let kind = match spec.sliding {
                Some(sw) => AttentionVisitKind::LocalWindow {
                    window_rows: sw.window,
                },
                None => {
                    let h = spec.row_shape.heads_kv as usize;
                    let d = spec.row_shape.head_dim as usize;
                    if saw_global && (h != heads_kv || d != head_dim) {
                        return Err(EngError::BadRequest(format!(
                            "metal session park: visit {slot} global shape ({h}, {d}) differs from ({heads_kv}, {head_dim})"
                        )));
                    }
                    heads_kv = h;
                    head_dim = d;
                    saw_global = true;
                    let blk = SessionParkStore::compute_block_bytes(
                        block_tokens,
                        h,
                        d,
                        crate::family::session_park::ParkKvFormat::from_q8_kv(q8_kv),
                        false,
                    )?;
                    max_global_block_bytes = max_global_block_bytes.max(blk);
                    AttentionVisitKind::Global
                }
            };
            visit_meta.push(AttentionVisitMeta { kind, row_bytes });
        }
        let full_block_bytes = if saw_global {
            max_global_block_bytes
        } else {
            SessionParkStore::compute_block_bytes(
                block_tokens,
                heads_kv,
                head_dim,
                crate::family::session_park::ParkKvFormat::from_q8_kv(q8_kv),
                false,
            )?
        };
        Ok((visit_meta, heads_kv, head_dim, q8_kv, full_block_bytes))
    }

    fn metal_visit_runs_and_bytes(
        &self,
        visit_idx: usize,
        start_row: usize,
        count: usize,
    ) -> Result<MetalVisitTransferPlan, EngError> {
        let spec = *self.visit_meta.get(visit_idx).ok_or_else(|| {
            EngError::BadRequest(format!(
                "metal session park: visit index {visit_idx} out of range ({})",
                self.visit_meta.len()
            ))
        })?;
        let runs = match spec.sliding {
            Some(sw) => {
                if count > sw.window {
                    return Err(EngError::BadRequest(format!(
                        "metal session park: local visit {visit_idx} count {count} exceeds window {}",
                        sw.window
                    )));
                }
                ring_cell_runs(start_row, count, sw.ring_capacity)
            }
            None => {
                let end = start_row.checked_add(count).ok_or_else(|| {
                    EngError::BadRequest("metal session park: row range overflows".to_owned())
                })?;
                if end > self.rows() {
                    return Err(EngError::BadRequest(format!(
                        "metal session park: visit {visit_idx} range {start_row}..{end} exceeds capacity {}",
                        self.rows()
                    )));
                }
                if count == 0 {
                    Vec::new()
                } else {
                    vec![(start_row, count)]
                }
            }
        };
        let k_bytes = snapshot_plane_bytes_with_transform(
            count,
            spec.row_shape,
            spec.k_format,
            spec.transform,
        )?;
        let v_bytes = match spec.v_format {
            Some(vf) => {
                snapshot_plane_bytes_with_transform(count, spec.row_shape, vf, spec.transform)?
            }
            None => 0,
        };
        Ok(MetalVisitTransferPlan {
            spec,
            runs,
            k_bytes,
            v_bytes,
        })
    }

    /// Exports `count` logical rows starting at `start_row` for one Metal attention visit in
    /// canonical K+V split-plane layout. Caller must drain `frame` before invoking a batch.
    pub(crate) fn export_metal_visit_rows(
        &self,
        visit_idx: usize,
        start_row: usize,
        count: usize,
    ) -> Result<Vec<u8>, EngError> {
        if count == 0 {
            return Ok(Vec::new());
        }
        let plan = self.metal_visit_runs_and_bytes(visit_idx, start_row, count)?;
        let total = plan.k_bytes.checked_add(plan.v_bytes).ok_or_else(|| {
            EngError::BadRequest("metal session park: plane byte size overflows".to_owned())
        })?;
        let mut data = try_alloc_zeroed(total)?;
        Self::export_metal_plane(
            &self.keys[visit_idx],
            plan.spec.row_shape,
            plan.spec.k_format,
            count,
            0,
            &plan.runs,
            &mut data,
            0,
        )?;
        if let (Some(vb), Some(vf)) = (&self.values[visit_idx], plan.spec.v_format) {
            Self::export_metal_plane(
                vb,
                plan.spec.row_shape,
                vf,
                count,
                0,
                &plan.runs,
                &mut data,
                plan.k_bytes,
            )?;
        }
        Ok(data)
    }

    /// Restores `count` logical rows starting at `start_row` for one Metal attention visit from
    /// canonical K+V split-plane bytes. Caller must drain `frame` before invoking a batch.
    pub(crate) fn import_metal_visit_rows(
        &self,
        visit_idx: usize,
        start_row: usize,
        count: usize,
        data: &[u8],
    ) -> Result<(), EngError> {
        let plan = self.metal_visit_runs_and_bytes(visit_idx, start_row, count)?;
        let expected = plan.k_bytes.checked_add(plan.v_bytes).ok_or_else(|| {
            EngError::BadRequest("metal session park: plane byte size overflows".to_owned())
        })?;
        if data.len() != expected {
            return Err(EngError::BadRequest(format!(
                "metal session park: visit {visit_idx} payload {} bytes != expected {expected}",
                data.len()
            )));
        }
        if count == 0 {
            return Ok(());
        }
        Self::import_metal_plane(
            &self.keys[visit_idx],
            plan.spec.row_shape,
            plan.spec.k_format,
            count,
            0,
            &plan.runs,
            data,
            0,
        )?;
        if let (Some(vb), Some(vf)) = (&self.values[visit_idx], plan.spec.v_format) {
            Self::import_metal_plane(
                vb,
                plan.spec.row_shape,
                vf,
                count,
                0,
                &plan.runs,
                data,
                plan.k_bytes,
            )?;
        }
        Ok(())
    }
}

#[cfg(all(feature = "native-metal", target_os = "macos", target_arch = "aarch64"))]
struct MetalVisitTransferPlan {
    spec: VisitStateSpec,
    runs: Vec<(usize, usize)>,
    k_bytes: usize,
    v_bytes: usize,
}

#[cfg(any(
    feature = "native-cuda",
    all(feature = "native-metal", target_os = "macos", target_arch = "aarch64")
))]
pub(crate) trait SnapshotBuf {
    fn snapshot_bytes(&self) -> usize;
    fn snapshot_physical_bytes(&self) -> Option<usize> {
        None
    }
}

#[cfg(feature = "native-cuda")]
impl SnapshotBuf for DefaultBuffer {
    fn snapshot_bytes(&self) -> usize {
        self.bytes()
    }

    fn snapshot_physical_bytes(&self) -> Option<usize> {
        self.vmm().map(|_| self.physical_device_bytes())
    }
}

#[cfg(all(feature = "native-metal", target_os = "macos", target_arch = "aarch64"))]
impl SnapshotBuf for crate::kernels::metal::DeviceBuffer {
    fn snapshot_bytes(&self) -> usize {
        self.bytes()
    }
}

#[cfg(any(
    feature = "native-cuda",
    all(feature = "native-metal", target_os = "macos", target_arch = "aarch64")
))]
impl<B: SnapshotBuf> State<B> {
    /// The parts of a snapshot of this state, in the order its buffer holds them (see
    /// [`SnapshotShape`]), with zero rollback slack on windowed visits.
    pub(crate) fn snapshot_shape(&self) -> SnapshotShape {
        self.snapshot_shape_for_slack(0)
    }

    /// Snapshot shape carrying `rollback_slack` extra positions per windowed visit for shortened
    /// restores. Refuses `rollback_slack` exceeding any windowed visit's configured ring slack.
    #[cfg_attr(not(feature = "native-cuda"), allow(dead_code))]
    pub(crate) fn snapshot_shape_with_slack(
        &self,
        rollback_slack: usize,
    ) -> Result<SnapshotShape, EngError> {
        for (slot, spec) in self.visit_meta.iter().enumerate() {
            if let Some(sw) = spec.sliding
                && rollback_slack > sw.slack
            {
                return Err(EngError::BadRequest(format!(
                    "step state snapshot: visit {slot} rollback slack {rollback_slack} exceeds ring slack {}",
                    sw.slack
                )));
            }
        }
        Ok(self.snapshot_shape_for_slack(rollback_slack))
    }

    fn snapshot_shape_for_slack(&self, rollback_slack: usize) -> SnapshotShape {
        SnapshotShape {
            recurrent_kind: self.recurrent_kind,
            ring: self.ring.as_ref().map(SnapshotBuf::snapshot_bytes),
            record: self.record.as_ref().map(SnapshotBuf::snapshot_bytes),
            extra_fixed: self.raw_rings.as_ref().map(SnapshotBuf::snapshot_bytes),
            visits: self
                .visit_meta
                .iter()
                .map(|spec| VisitSnapshotShape {
                    row_shape: spec.row_shape,
                    k_format: spec.k_format,
                    v_format: spec.v_format,
                    window: spec.sliding.map(|sw| WindowSnapshotSpec {
                        window: sw.window,
                        rollback_slack,
                    }),
                    indexer: spec.indexer,
                })
                .collect(),
            visit_transforms: SnapshotShape::normalize_visit_transforms(
                self.visit_meta.iter().map(|spec| spec.transform),
            ),
            position_encoding: self.position_encoding.clone(),
            recurrence: crate::family::kv_disk::RecurrenceDescriptor::stock(),
        }
    }

    /// Refuses a snapshot of `fed` positions that this state cannot give. Rejected cases include
    /// derived-ring KV backing, counts above capacity, unsupported KV formats, invalid
    /// sliding-window slack, or internal metadata drift.
    fn check_snapshot(&self, fed: usize, rollback_slack: usize) -> Result<(), EngError> {
        if self.derived_ring {
            return Err(EngError::BadRequest(
                "step state snapshot: derived_ring KV backing is unsupported".into(),
            ));
        }
        if fed > self.rows {
            return Err(EngError::BadRequest(format!(
                "step state snapshot: fed {fed} exceeds capacity {} rows",
                self.rows
            )));
        }
        if self.keys.len() != self.values.len()
            || self.keys.len() != self.visit_meta.len()
            || self.keys.len() != self.index_keys.len()
        {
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
            check_snapshot_plane_layout(
                slot,
                "key",
                spec,
                spec.k_format,
                (spec.k_hi_offset, spec.k_scales_offset, spec.k_sink_offset),
                k_buf,
            )?;
            match (spec.v_format, v_buf) {
                (Some(vf), Some(vb)) => check_snapshot_plane_layout(
                    slot,
                    "value",
                    spec,
                    vf,
                    (spec.v_hi_offset, spec.v_scales_offset, spec.v_sink_offset),
                    vb,
                )?,
                (None, None) => {}
                _ => {
                    return Err(EngError::BadRequest(format!(
                        "step state snapshot: visit {slot} value plane presence mismatch"
                    )));
                }
            }
            match (spec.indexer, self.index_keys.get(slot)) {
                (Some(indexer), Some(Some(ib))) => {
                    let i_bytes = indexer.index_key_bytes(spec.physical_rows)?;
                    if ib.snapshot_bytes() != i_bytes {
                        return Err(EngError::BadRequest(format!(
                            "step state snapshot: visit {slot} indexer key plane layout drift"
                        )));
                    }
                }
                (None, None | Some(None)) => {}
                _ => {
                    return Err(EngError::BadRequest(format!(
                        "step state snapshot: visit {slot} indexer key plane presence mismatch"
                    )));
                }
            }
            if let Some(sw) = spec.sliding {
                sw.validate()?;
                if spec.physical_rows != sw.ring_capacity {
                    return Err(EngError::BadRequest(format!(
                        "step state snapshot: visit {slot} physical rows {} != ring capacity {}",
                        spec.physical_rows, sw.ring_capacity
                    )));
                }
                let _ = sw.stored_range(fed, rollback_slack)?;
            } else if fed > spec.physical_rows {
                return Err(EngError::BadRequest(format!(
                    "step state snapshot: visit {slot} fed {fed} exceeds physical capacity {} rows",
                    spec.physical_rows
                )));
            }
        }
        Ok(())
    }

    /// Validates that `snap` can be restored into `self` at `target_fed` (`<= snap.fed`). Refuses
    /// derived-ring KV backing and mismatches in recurrent kind, ring/record byte size, position
    /// encoding, or visit count. Also refuses mismatches in head geometry, KV format, window
    /// length, ring capacity, or uncovered shortened restore.
    fn validate_import(&self, snap: &StateSnapshot, target_fed: usize) -> Result<(), EngError> {
        if self.derived_ring {
            return Err(EngError::BadRequest(
                "step state restore: derived_ring KV backing is unsupported".into(),
            ));
        }
        if target_fed > snap.fed {
            return Err(EngError::BadRequest(format!(
                "step state restore: target fed {target_fed} exceeds snapshot fed {}",
                snap.fed
            )));
        }
        if target_fed > self.rows {
            return Err(EngError::BadRequest(format!(
                "step state restore: target fed {target_fed} exceeds session capacity {} rows",
                self.rows
            )));
        }
        if snap.first_stored_rows.len() != snap.shape.visits.len() {
            return Err(EngError::BadRequest(
                "step state restore: snapshot first_stored_rows count does not match visits".into(),
            ));
        }
        let has_recurrent = self.ring.is_some() || self.record.is_some();
        if snap.shape.recurrent_kind != self.recurrent_kind
            || snap.shape.ring != self.ring.as_ref().map(SnapshotBuf::snapshot_bytes)
            || snap.shape.record != self.record.as_ref().map(SnapshotBuf::snapshot_bytes)
        {
            return Err(EngError::BadRequest(
                "step state restore: recurrent state kind or size mismatch".into(),
            ));
        }
        if snap.shape.extra_fixed != self.raw_rings.as_ref().map(SnapshotBuf::snapshot_bytes) {
            return Err(EngError::BadRequest(
                "step state restore: auxiliary fixed rings mismatch".into(),
            ));
        }
        if target_fed < snap.fed && self.raw_rings.is_some() {
            return Err(EngError::BadRequest(format!(
                "step state restore: indexer keys require exact restore at {} (got {target_fed})",
                snap.fed
            )));
        }
        if snap.shape.position_encoding != self.position_encoding {
            return Err(EngError::BadRequest(
                "step state restore: position encoding mismatch".into(),
            ));
        }
        if snap.shape.visits.len() != self.visit_meta.len() {
            return Err(EngError::BadRequest(format!(
                "step state restore: attention visit count mismatch (snapshot {}, session {})",
                snap.shape.visits.len(),
                self.visit_meta.len()
            )));
        }
        if target_fed < snap.fed && has_recurrent {
            return Err(EngError::BadRequest(format!(
                "step state restore: recurrent state requires exact restore at {} (got {target_fed})",
                snap.fed
            )));
        }
        self.check_snapshot(target_fed, 0)?;

        for (slot, dst_spec) in self.visit_meta.iter().enumerate() {
            validate_import_visit(slot, snap, target_fed, has_recurrent, dst_spec)?;
        }
        let expected_bytes = snap.shape.bytes(snap.fed)?;
        if snap.data.len() != expected_bytes {
            return Err(EngError::BadRequest(format!(
                "step state restore: snapshot holds {} B, expected {expected_bytes} B",
                snap.data.len()
            )));
        }
        Ok(())
    }

    /// Collects the ordered `(buffer, dev_offset, host_offset, byte_len)` spans matching `shape`'s
    /// exact canonical buffer layout for `snap_fed` stored positions and `target_fed`
    /// (`<= snap_fed`) active positions.
    #[cfg(feature = "native-cuda")]
    fn collect_owned_snapshot_spans(
        &self,
        shape: &SnapshotShape,
        snap_fed: usize,
        target_fed: usize,
    ) -> Result<Vec<OwnedSnapshotSpan>, EngError> {
        let mut spans = Vec::new();
        let mut host_off = 0usize;
        if let Some(buf) = &self.ring {
            let len = buf.snapshot_bytes();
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
            let len = buf.snapshot_bytes();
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
        if let Some(buf) = &self.raw_rings
            && buf.snapshot_bytes() > 0
        {
            let len = buf.snapshot_bytes();
            spans.push(OwnedSnapshotSpan {
                target: SpanTarget::ExtraFixed,
                dev_off: 0,
                host_off,
                len,
            });
            host_off += len;
        }
        for (visit, ((spec, snap_v), (_, v_buf))) in self
            .visit_meta
            .iter()
            .zip(&shape.visits)
            .zip(self.keys.iter().zip(&self.values))
            .enumerate()
        {
            let snap_range = snap_v.stored_range(snap_fed);
            let snap_rows = snap_range.len();
            let (copy_start, copy_rows, runs) = match spec.sliding {
                Some(sw) => {
                    let (start, len) = if target_fed == snap_fed {
                        (snap_range.start, snap_rows)
                    } else {
                        let need_start = target_fed.saturating_sub(sw.window);
                        (need_start, target_fed - need_start)
                    };
                    (start, len, ring_cell_runs(start, len, sw.ring_capacity))
                }
                None => {
                    let runs = if target_fed == 0 {
                        Vec::new()
                    } else {
                        vec![(0, target_fed)]
                    };
                    (0, target_fed, runs)
                }
            };
            let src_row_skip = copy_start.checked_sub(snap_range.start).ok_or_else(|| {
                EngError::BadRequest(format!(
                    "step state snapshot: copy start {copy_start} precedes stored row {}",
                    snap_range.start
                ))
            })?;
            debug_assert!(src_row_skip + copy_rows <= snap_rows);
            push_plane_spans(
                SpanTarget::Key(visit),
                spec.physical_rows,
                (spec.k_hi_offset, spec.k_scales_offset, spec.k_sink_offset),
                spec.row_shape,
                spec.k_format,
                spec.transform,
                snap_rows,
                src_row_skip,
                &runs,
                &mut host_off,
                &mut spans,
            )?;
            if v_buf.is_some()
                && let Some(vf) = spec.v_format
            {
                push_plane_spans(
                    SpanTarget::Value(visit),
                    spec.physical_rows,
                    (spec.v_hi_offset, spec.v_scales_offset, spec.v_sink_offset),
                    spec.row_shape,
                    vf,
                    spec.transform,
                    snap_rows,
                    src_row_skip,
                    &runs,
                    &mut host_off,
                    &mut spans,
                )?;
            }
            if let Some(indexer) = spec.indexer {
                let len = indexer.index_key_bytes(target_fed)?;
                if len > 0 {
                    spans.push(OwnedSnapshotSpan {
                        target: SpanTarget::IndexKeys(visit),
                        dev_off: 0,
                        host_off,
                        len,
                    });
                }
                host_off += indexer.index_key_bytes(snap_rows)?;
            }
        }
        Ok(spans)
    }

    #[cfg(feature = "native-cuda")]
    fn span_buffer(&self, target: SpanTarget) -> Result<&B, EngError> {
        match target {
            SpanTarget::Ring => self.ring.as_ref().ok_or_else(|| {
                EngError::BadRequest("step state restore: missing ring buffer".into())
            }),
            SpanTarget::Record => self.record.as_ref().ok_or_else(|| {
                EngError::BadRequest("step state restore: missing record buffer".into())
            }),
            SpanTarget::ExtraFixed => self.raw_rings.as_ref().ok_or_else(|| {
                EngError::BadRequest("step state restore: missing auxiliary rings".into())
            }),
            SpanTarget::IndexKeys(visit) => self
                .index_keys
                .get(visit)
                .and_then(|keys| keys.as_ref())
                .ok_or_else(|| {
                    EngError::BadRequest(format!(
                        "step state restore: missing indexer key plane {visit}"
                    ))
                }),
            SpanTarget::Key(visit) => self.keys.get(visit).ok_or_else(|| {
                EngError::BadRequest(format!("step state restore: missing key plane {visit}"))
            }),
            SpanTarget::Value(visit) => {
                self.values
                    .get(visit)
                    .and_then(|v| v.as_ref())
                    .ok_or_else(|| {
                        EngError::BadRequest(format!(
                            "step state restore: missing value plane {visit}"
                        ))
                    })
            }
        }
    }
}

impl State<DefaultBuffer> {
    /// Replaces the K/V plane buffers, physical row capacity, and scale offsets for attention
    /// slot `slot`. Requires replacement buffers to match the visit's declared KV formats.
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
        let k_sub = standalone_plane_subregions(
            meta.k_format,
            meta.transform,
            meta.row_shape,
            physical_rows,
        )?;
        let v_sub =
            standalone_plane_subregions(v_format, meta.transform, meta.row_shape, physical_rows)?;
        if k.bytes() != k_sub.total_bytes || v.bytes() != v_sub.total_bytes {
            return Err(EngError::BadRequest(format!(
                "replace_attend_cache slot {slot}: buffer bytes ({}, {}) do not match layout ({}, {}) for {physical_rows} rows",
                k.bytes(),
                v.bytes(),
                k_sub.total_bytes,
                v_sub.total_bytes,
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
        meta.k_hi_offset = k_sub.hi_offset;
        meta.k_scales_offset = k_sub.scales_offset;
        meta.k_sink_offset = k_sub.sink_offset;
        meta.v_hi_offset = v_sub.hi_offset;
        meta.v_scales_offset = v_sub.scales_offset;
        meta.v_sink_offset = v_sub.sink_offset;
        // Contract 4: the rows and the lifecycle epoch are unchanged, but every device offset
        // planned against the old planes (an async import begun earlier) is stale from here on.
        self.rebacked();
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

    /// The indexer state of attention slot `slot`: its pooled keys, the visits' raw rings and
    /// this visit's offset in them. Refused for a visit the layout gives no indexer.
    pub(crate) fn indexer_cache(
        &self,
        slot: usize,
    ) -> Result<IndexerCache<'_, DefaultDevice>, EngError> {
        self.indexer_cache_for::<DefaultDevice>(slot)
    }

    /// The optional ring and record buffers of delta-rule or Mamba-2 visits.
    #[cfg(feature = "native-cuda")]
    pub(crate) fn delta_buffers_opt(&self) -> Option<(&DefaultBuffer, &DefaultBuffer)> {
        match (&self.ring, &self.record) {
            (Some(rings), Some(records)) => Some((rings, records)),
            _ => None,
        }
    }

    /// The optional raw indexer ring buffer of sparse-attention visits carried by the layout.
    #[cfg(feature = "native-cuda")]
    pub(crate) fn raw_rings_opt(&self) -> Option<&DefaultBuffer> {
        self.raw_rings.as_ref()
    }

    /// Recurrent mixer flavor carried by this state.
    #[cfg(feature = "native-cuda")]
    pub(crate) fn recurrent_kind(&self) -> Option<RecurrentKind> {
        self.recurrent_kind
    }

    /// Returns actual physical device bytes allocated across `(global_kv, sliding_window_kv, recurrent_state)`.
    #[cfg(feature = "native-cuda")]
    pub(crate) fn category_backed_bytes(&self) -> (u64, u64, u64) {
        let recurrent: u64 = self
            .running()
            .map(|b| b.physical_device_bytes() as u64)
            .sum::<u64>()
            .saturating_add(
                self.external_kv
                    .as_ref()
                    .map_or(0, |b| b.physical_device_bytes() as u64),
            );
        let mut global_kv = 0u64;
        let mut swa_kv = 0u64;
        for (slot, spec) in self.visit_meta.iter().enumerate() {
            let k = self
                .keys
                .get(slot)
                .map_or(0, |b| b.physical_device_bytes() as u64);
            let v = self
                .values
                .get(slot)
                .and_then(Option::as_ref)
                .map_or(0, |b| b.physical_device_bytes() as u64);
            let idx = self
                .index_keys
                .get(slot)
                .and_then(Option::as_ref)
                .map_or(0, |b| b.physical_device_bytes() as u64);
            let total = k.saturating_add(v).saturating_add(idx);
            if spec.sliding.is_some() {
                swa_kv = swa_kv.saturating_add(total);
            } else {
                global_kv = global_kv.saturating_add(total);
            }
        }
        (global_kv, swa_kv, recurrent)
    }

    /// True for states whose global F16 attention KV planes use elastic CUDA VMM backing.
    #[cfg(feature = "native-cuda")]
    pub(crate) fn is_vmm_f16(&self) -> bool {
        self.vmm_f16.is_some()
    }

    /// Reserved logical row ceiling for elastic VMM F16 backing (or current `rows` otherwise).
    #[cfg(feature = "native-cuda")]
    pub(crate) fn vmm_f16_max_rows(&self) -> usize {
        self.vmm_f16.as_ref().map_or(self.rows, |m| m.max_rows)
    }

    /// Authoritative `ResourceOwnerId` bound to this state's VMM F16 hooks for VMM-backed states.
    #[cfg(feature = "native-cuda")]
    pub(crate) fn vmm_f16_owner(
        &self,
    ) -> Option<crate::family::mem::resource_ledger::ResourceOwnerId> {
        self.vmm_f16.as_ref().map(|m| m.hooks.owner())
    }

    /// Cumulative D2D bytes avoided via zero-copy VMM F16 tail growth.
    #[cfg(all(test, feature = "native-cuda"))]
    pub(crate) fn vmm_f16_avoided_copy_bytes(&self) -> u64 {
        self.vmm_f16.as_ref().map_or(0, |m| m.avoided_copy_bytes)
    }

    /// Records reusable per-stream completion fences across all VMM-backed global F16 KV planes
    /// after a CUDA Graph replay on `stream` (no-op for conventional states).
    #[cfg(feature = "native-cuda")]
    pub(crate) fn record_vmm_f16_graph_replay_fences(
        &self,
        ctx: &crate::kernels::cuda::CudaContext,
        stream: &crate::kernels::cuda::DeviceStream,
    ) -> Result<(), EngError> {
        if !self.is_vmm_f16() {
            return Ok(());
        }
        for (slot, spec) in self.visit_meta.iter().enumerate() {
            if spec.sliding.is_some() {
                continue;
            }
            let plane_bytes = standalone_plane_subregions(
                KvFormat::F16,
                spec.transform,
                spec.row_shape,
                spec.physical_rows,
            )?
            .total_bytes;
            if let Some(k_vmm) = self.keys[slot].vmm() {
                let lease = k_vmm.acquire_lease(0..plane_bytes, k_vmm.backing_generation())?;
                let res = k_vmm.record_lease_fence_if_not_capturing(ctx, &lease, stream);
                drop(lease);
                res?;
            }
            if let Some(v_vmm) = self.values[slot].as_ref().and_then(|b| b.vmm()) {
                let lease = v_vmm.acquire_lease(0..plane_bytes, v_vmm.backing_generation())?;
                let res = v_vmm.record_lease_fence_if_not_capturing(ctx, &lease, stream);
                drop(lease);
                res?;
            }
        }
        Ok(())
    }

    /// Allocates a CUDA [`State`] whose global `F16` attention KV planes (`[pos][n_kv_head][D]`)
    /// use elastic stock-driver CUDA VMM backing bound to mandatory [`ResourceLedgerVmmHooks`].
    ///
    /// Probes runtime VMM capability and granularity. For `FIFI_CUDA_VMM` off, rolled back with
    /// `=0`, or unsupported on the active device, this method falls back cleanly to conventional
    /// `State::from_layout`. It also records the structured [`VmmFallbackDecision`].
    #[cfg(feature = "native-cuda")]
    pub(crate) fn from_layout_vmm_f16(
        ctx: &crate::kernels::cuda::CudaContext,
        hooks: crate::family::mem::resource_ledger::ResourceLedgerVmmHooks,
        initial_layout: &StepStateLayout,
        max_rows: usize,
        switch_cfg: crate::kernels::vmm_core::VmmSwitchConfig,
        tenant_epoch: u64,
    ) -> Result<(Self, crate::kernels::vmm_core::VmmFallbackDecision), EngError> {
        use crate::kernels::vmm_core::{
            VmmAccountingHooks, VmmCreditSubdivider, decide_vmm_or_conventional,
        };

        Self::validate_standalone_layout(initial_layout)?;
        if max_rows < initial_layout.rows() || initial_layout.rows() == 0 {
            return Err(EngError::BadRequest(format!(
                "vmm f16 state requires 1 <= initial_rows ({}) <= max_rows ({max_rows})",
                initial_layout.rows()
            )));
        }
        let caps = ctx.probe_vmm();
        let probe_logical = initial_layout
            .attention()
            .iter()
            .filter(|v| v.sliding.is_none())
            .filter_map(|v| {
                standalone_plane_subregions(KvFormat::F16, v.transform, v.row_shape, max_rows).ok()
            })
            .map(|sub| sub.total_bytes)
            .max()
            .unwrap_or(1);
        let decision = decide_vmm_or_conventional(switch_cfg, &caps, probe_logical, None);
        let eligible_visits = initial_layout.attention().iter().all(|v| {
            v.sliding.is_some()
                || (v.k_format == KvFormat::F16
                    && v.v_format == Some(KvFormat::F16)
                    && v.indexer.is_none()
                    && v.transform.sink_tokens() == 0)
        });
        let has_global_f16 = initial_layout
            .attention()
            .iter()
            .any(|v| v.sliding.is_none());
        if !decision.is_vmm() || !eligible_visits || !has_global_f16 {
            let conv = Self::from_layout(
                &super::scratch::Zeroed(super::scratch::OnDevice(ctx)),
                initial_layout,
            )?;
            return Ok((conv, decision));
        }

        let chunk_bytes = caps.recommended_granularity;
        let alloc = super::scratch::Zeroed(super::scratch::OnDevice(ctx));
        let AllocatedRecurrent {
            raw_rings,
            ring,
            record,
            slots: recurrent_slots,
            kind: recurrent_kind,
        } = Self::allocate_recurrent_state(&alloc, initial_layout)?;

        let attention = initial_layout.attention();
        let mut visit_meta = Vec::with_capacity(attention.len());
        let mut keys = Vec::with_capacity(attention.len());
        let mut values = Vec::with_capacity(attention.len());
        let mut index_keys = Vec::with_capacity(attention.len());
        let mut initial_map_plan: Vec<(usize, usize)> = Vec::new();
        let mut total_initial_vmm_bytes = 0u64;

        for (slot, visit) in attention.iter().enumerate() {
            visit_meta.push(Self::visit_state_spec(visit));
            if visit.sliding.is_some() {
                keys.push(alloc.zeroed(visit.k_plane_bytes)?);
                let value = if visit.v_format.is_some() {
                    Some(alloc.zeroed(visit.v_plane_bytes)?)
                } else {
                    None
                };
                values.push(value);
                let index_key = match visit.indexer {
                    Some(indexer) => {
                        Some(alloc.zeroed(indexer.index_key_bytes(visit.physical_rows)?)?)
                    }
                    None => None,
                };
                index_keys.push(index_key);
                continue;
            }
            let max_plane_bytes = standalone_plane_subregions(
                KvFormat::F16,
                visit.transform,
                visit.row_shape,
                max_rows,
            )?
            .total_bytes;
            let va_bytes = max_plane_bytes
                .checked_next_multiple_of(chunk_bytes)
                .ok_or_else(|| {
                    EngError::BadRequest("vmm f16 state VA reservation overflow".into())
                })?;
            let init_chunks = visit.k_plane_bytes.div_ceil(chunk_bytes);
            let plane_init_bytes = (init_chunks as u64)
                .checked_mul(chunk_bytes as u64)
                .and_then(|b| b.checked_mul(2))
                .ok_or_else(|| {
                    EngError::MemoryPlan("vmm f16 initial byte count overflow".into())
                })?;
            total_initial_vmm_bytes = total_initial_vmm_bytes
                .checked_add(plane_init_bytes)
                .ok_or_else(|| {
                    EngError::MemoryPlan("vmm f16 total initial byte count overflow".into())
                })?;
            keys.push(ctx.allocate_vmm_reserved(hooks.clone(), va_bytes, Some(chunk_bytes))?);
            values.push(Some(ctx.allocate_vmm_reserved(
                hooks.clone(),
                va_bytes,
                Some(chunk_bytes),
            )?));
            index_keys.push(None);
            initial_map_plan.push((slot, init_chunks));
        }

        let aggregate_credit = hooks.reserve_physical(total_initial_vmm_bytes)?;
        let mut subdivider = VmmCreditSubdivider::from_pre_reserved(&hooks, aggregate_credit);
        let never_cancel = || false;
        let mut mapped_ok: Vec<(usize, usize, bool, bool)> =
            Vec::with_capacity(initial_map_plan.len());
        for &(slot, init_chunks) in &initial_map_plan {
            let mut k_ok = false;
            let mut v_ok = false;
            let res: Result<(), EngError> = (|| {
                if init_chunks > 0 {
                    keys[slot]
                        .vmm_mut()
                        .expect("VMM k plane")
                        .map_chunks_pre_reserved(
                            0..init_chunks,
                            tenant_epoch,
                            &mut subdivider,
                            &never_cancel,
                        )?;
                    k_ok = true;
                    values[slot]
                        .as_mut()
                        .expect("VMM v plane")
                        .vmm_mut()
                        .expect("VMM v plane")
                        .map_chunks_pre_reserved(
                            0..init_chunks,
                            tenant_epoch,
                            &mut subdivider,
                            &never_cancel,
                        )?;
                    v_ok = true;
                }
                Ok(())
            })();
            if let Err(err) = res {
                if v_ok && let Some(vmm) = values[slot].as_mut().and_then(|b| b.vmm_mut()) {
                    let _ = vmm.unmap_chunks(0..init_chunks, &never_cancel);
                }
                if k_ok && let Some(vmm) = keys[slot].vmm_mut() {
                    let _ = vmm.unmap_chunks(0..init_chunks, &never_cancel);
                }
                for &(prev_slot, prev_chunks, pk, pv) in mapped_ok.iter().rev() {
                    if pv && let Some(vmm) = values[prev_slot].as_mut().and_then(|b| b.vmm_mut()) {
                        let _ = vmm.unmap_chunks(0..prev_chunks, &never_cancel);
                    }
                    if pk && let Some(vmm) = keys[prev_slot].vmm_mut() {
                        let _ = vmm.unmap_chunks(0..prev_chunks, &never_cancel);
                    }
                }
                return Err(err);
            }
            mapped_ok.push((slot, init_chunks, k_ok, v_ok));
        }
        drop(subdivider);

        Ok((
            Self {
                rows: initial_layout.rows(),
                epoch: std::sync::atomic::AtomicU64::new(0),
                last_transition: std::sync::atomic::AtomicU8::new(0),
                backing: std::sync::atomic::AtomicU64::new(0),
                recurrent_slots,
                recurrent_kind,
                position_encoding: initial_layout.position_encoding().cloned(),
                visit_meta,
                ring,
                record,
                keys,
                values,
                index_keys,
                raw_rings,
                external_kv: None,
                derived_ring: false,
                vmm_f16: Some(StateVmmF16Meta {
                    max_rows,
                    chunk_bytes,
                    hooks,
                    avoided_copy_bytes: 0,
                    grow_ops: 0,
                    shrink_ops: 0,
                }),
            },
            decision,
        ))
    }

    /// Elastically grows (zero-copy tail mapping) or contracts (physical tail unmap+release)
    /// VMM-backed global `F16` KV planes to `new_rows`, preserving all `0..fed` positions and
    /// `State::epoch()` while advancing `State::backing_generation()` (R2c Contract 4).
    #[cfg(feature = "native-cuda")]
    pub(crate) fn resize_vmm_f16(
        &mut self,
        new_rows: usize,
        fed: usize,
        tenant_epoch: u64,
        cancelled: &dyn Fn() -> bool,
    ) -> Result<VmmF16ResizeReport, EngError> {
        let Some(meta) = self.vmm_f16.as_ref() else {
            return Err(EngError::BadRequest(
                "step state resize_vmm_f16 requires VMM-backed F16 state".into(),
            ));
        };
        let max_rows = meta.max_rows;
        let chunk_bytes = meta.chunk_bytes;
        let hooks = meta.hooks.clone();
        let old_rows = self.rows;
        if new_rows == 0 || new_rows > max_rows || fed > old_rows || fed > new_rows {
            return Err(EngError::BadRequest(format!(
                "vmm f16 resize invalid bounds: old_rows={old_rows}, new_rows={new_rows}, fed={fed}, max_rows={max_rows}"
            )));
        }
        if cancelled() {
            return Err(crate::kernels::vmm_core::vmm_cancelled_error());
        }
        let (old_phys, _, _) = self.category_backed_bytes();
        if new_rows == old_rows {
            let dense = (old_rows as u64).saturating_mul(self.global_kv_bytes_per_position());
            return Ok(VmmF16ResizeReport {
                old_rows,
                new_rows,
                old_physical_bytes: old_phys,
                new_physical_bytes: old_phys,
                avoided_copy_bytes: 0,
                stranded_bytes: old_phys.saturating_sub(dense),
                backing_generation: self.backing_generation(),
            });
        }

        let plan = self.plan_vmm_f16_resize(new_rows, chunk_bytes)?;
        if new_rows > old_rows {
            self.map_vmm_f16_growth(&hooks, chunk_bytes, &plan, tenant_epoch, cancelled)?;
            self.apply_vmm_f16_layout(new_rows, &plan);
            let avoided = (fed as u64).saturating_mul(self.global_kv_bytes_per_position());
            if let Some(m) = self.vmm_f16.as_mut() {
                m.avoided_copy_bytes = m.avoided_copy_bytes.saturating_add(avoided);
                m.grow_ops = m.grow_ops.saturating_add(1);
            }
            self.rebacked();
            return Ok(self.vmm_f16_resize_report(old_rows, new_rows, old_phys, avoided));
        }

        self.shrink_vmm_f16(new_rows, &plan)?;
        Ok(self.vmm_f16_resize_report(old_rows, new_rows, old_phys, 0))
    }

    /// Computes old and target VMM chunk counts and sub-region offsets for non-sliding visits.
    #[cfg(feature = "native-cuda")]
    fn plan_vmm_f16_resize(
        &self,
        new_rows: usize,
        chunk_bytes: usize,
    ) -> Result<Vec<VmmF16SlotPlan>, EngError> {
        let mut plan = Vec::new();
        for (slot, spec) in self.visit_meta.iter().enumerate() {
            if spec.sliding.is_some() {
                continue;
            }
            let old_bytes = standalone_plane_subregions(
                KvFormat::F16,
                spec.transform,
                spec.row_shape,
                spec.physical_rows,
            )?
            .total_bytes;
            let new_sub = standalone_plane_subregions(
                KvFormat::F16,
                spec.transform,
                spec.row_shape,
                new_rows,
            )?;
            plan.push(VmmF16SlotPlan {
                slot,
                old_chunks: old_bytes.div_ceil(chunk_bytes),
                new_chunks: new_sub.total_bytes.div_ceil(chunk_bytes),
                new_sub,
            });
        }
        Ok(plan)
    }

    /// Maps additional VMM tail chunks across `plan` under one pre-reserved credit token.
    /// Rolls back mapped chunks and advances the backing generation on cancel or error.
    #[cfg(feature = "native-cuda")]
    fn map_vmm_f16_growth(
        &mut self,
        hooks: &crate::family::mem::resource_ledger::ResourceLedgerVmmHooks,
        chunk_bytes: usize,
        plan: &[VmmF16SlotPlan],
        tenant_epoch: u64,
        cancelled: &dyn Fn() -> bool,
    ) -> Result<(), EngError> {
        use crate::kernels::vmm_core::{VmmAccountingHooks, VmmCreditSubdivider};

        let total_add_bytes: u64 = plan
            .iter()
            .map(|entry| {
                (entry.new_chunks.saturating_sub(entry.old_chunks) as u64)
                    .saturating_mul(chunk_bytes as u64)
                    .saturating_mul(2)
            })
            .sum();
        if total_add_bytes == 0 {
            return Ok(());
        }
        let aggregate_credit = hooks.reserve_physical(total_add_bytes)?;
        let mut subdivider = VmmCreditSubdivider::from_pre_reserved(hooks, aggregate_credit);
        let mut mapped_ok: Vec<(usize, usize, usize)> = Vec::with_capacity(plan.len());
        for entry in plan {
            if entry.new_chunks <= entry.old_chunks {
                continue;
            }
            if cancelled() {
                self.rollback_vmm_f16_mapped(&mapped_ok);
                self.rebacked();
                return Err(crate::kernels::vmm_core::vmm_cancelled_error());
            }
            if let Err((err, k_ok)) = self.map_vmm_f16_slot(
                entry.slot,
                entry.old_chunks..entry.new_chunks,
                tenant_epoch,
                &mut subdivider,
                cancelled,
            ) {
                if k_ok && let Some(vmm) = self.keys[entry.slot].vmm_mut() {
                    let never_cancel = || false;
                    let _ = vmm.unmap_chunks(entry.old_chunks..entry.new_chunks, &never_cancel);
                }
                self.rollback_vmm_f16_mapped(&mapped_ok);
                self.rebacked();
                return Err(err);
            }
            mapped_ok.push((entry.slot, entry.old_chunks, entry.new_chunks));
        }
        Ok(())
    }

    /// Maps `range` on both K and V planes of `slot`. Returns whether the K plane mapped before
    /// an error so the caller unmaps only the plane that succeeded.
    #[cfg(feature = "native-cuda")]
    fn map_vmm_f16_slot(
        &mut self,
        slot: usize,
        range: std::ops::Range<usize>,
        tenant_epoch: u64,
        subdivider: &mut crate::kernels::vmm_core::VmmCreditSubdivider<
            '_,
            crate::family::mem::resource_ledger::ResourceLedgerVmmHooks,
        >,
        cancelled: &dyn Fn() -> bool,
    ) -> Result<(), (EngError, bool)> {
        if let Err(err) = self.keys[slot]
            .vmm_mut()
            .expect("VMM k plane")
            .map_chunks_pre_reserved(range.clone(), tenant_epoch, subdivider, cancelled)
        {
            return Err((err, false));
        }
        if let Err(err) = self.values[slot]
            .as_mut()
            .expect("VMM v plane")
            .vmm_mut()
            .expect("VMM v plane")
            .map_chunks_pre_reserved(range, tenant_epoch, subdivider, cancelled)
        {
            return Err((err, true));
        }
        Ok(())
    }

    /// Unmaps previously mapped VMM chunk ranges in reverse order, values before keys.
    #[cfg(feature = "native-cuda")]
    fn rollback_vmm_f16_mapped(&mut self, mapped_ok: &[(usize, usize, usize)]) {
        let never_cancel = || false;
        for &(ps, po, pn) in mapped_ok.iter().rev() {
            if let Some(vmm) = self.values[ps].as_mut().and_then(|b| b.vmm_mut()) {
                let _ = vmm.unmap_chunks(po..pn, &never_cancel);
            }
            if let Some(vmm) = self.keys[ps].vmm_mut() {
                let _ = vmm.unmap_chunks(po..pn, &never_cancel);
            }
        }
    }

    /// Commits logical row capacity and precomputed sub-region offsets for `plan`.
    #[cfg(feature = "native-cuda")]
    fn apply_vmm_f16_layout(&mut self, new_rows: usize, plan: &[VmmF16SlotPlan]) {
        self.rows = new_rows;
        for entry in plan {
            let spec = &mut self.visit_meta[entry.slot];
            let sub = entry.new_sub;
            spec.physical_rows = new_rows;
            spec.k_hi_offset = sub.hi_offset;
            spec.k_scales_offset = sub.scales_offset;
            spec.k_sink_offset = sub.sink_offset;
            spec.v_hi_offset = sub.hi_offset;
            spec.v_scales_offset = sub.scales_offset;
            spec.v_sink_offset = sub.sink_offset;
        }
    }

    /// Pre-validates, logically commits, and unmaps VMM tail chunks for contraction.
    #[cfg(feature = "native-cuda")]
    fn shrink_vmm_f16(&mut self, new_rows: usize, plan: &[VmmF16SlotPlan]) -> Result<(), EngError> {
        // Pre-validate every target VMM plane before mutating logical rows/subregions so refusal
        // under an active backing lease, capture window, poison, or terminal state leaves logical
        // capacity intact (B3).
        for entry in plan {
            if entry.old_chunks > entry.new_chunks {
                self.keys[entry.slot]
                    .vmm()
                    .expect("VMM k plane")
                    .check_unmap_ready()?;
                self.values[entry.slot]
                    .as_ref()
                    .expect("VMM v plane")
                    .vmm()
                    .expect("VMM v plane")
                    .check_unmap_ready()?;
            }
        }
        // Commit logical contraction and advance `backing_generation` BEFORE irreversible
        // multi-slot physical unmap/release, so any partial release failure leaves unresolved
        // handles conservatively quarantined without exposing unmapped rows to subsequent readers.
        self.apply_vmm_f16_layout(new_rows, plan);
        self.rebacked();

        let never_cancel = || false;
        let mut first_err: Option<EngError> = None;
        for entry in plan {
            if entry.old_chunks <= entry.new_chunks {
                continue;
            }
            if let Err(err) = self.keys[entry.slot]
                .vmm_mut()
                .expect("VMM k plane")
                .unmap_chunks(entry.new_chunks..entry.old_chunks, &never_cancel)
                && first_err.is_none()
            {
                first_err = Some(err);
            }
            if let Err(err) = self.values[entry.slot]
                .as_mut()
                .expect("VMM v plane")
                .vmm_mut()
                .expect("VMM v plane")
                .unmap_chunks(entry.new_chunks..entry.old_chunks, &never_cancel)
                && first_err.is_none()
            {
                first_err = Some(err);
            }
        }
        if let Some(err) = first_err {
            return Err(err);
        }
        if let Some(m) = self.vmm_f16.as_mut() {
            m.shrink_ops = m.shrink_ops.saturating_add(1);
        }
        Ok(())
    }

    /// Builds a resize receipt from live physical backing bytes and dense KV occupancy.
    #[cfg(feature = "native-cuda")]
    fn vmm_f16_resize_report(
        &self,
        old_rows: usize,
        new_rows: usize,
        old_phys: u64,
        avoided_copy_bytes: u64,
    ) -> VmmF16ResizeReport {
        let (new_phys, _, _) = self.category_backed_bytes();
        let dense = (new_rows as u64).saturating_mul(self.global_kv_bytes_per_position());
        VmmF16ResizeReport {
            old_rows,
            new_rows,
            old_physical_bytes: old_phys,
            new_physical_bytes: new_phys,
            avoided_copy_bytes,
            stranded_bytes: new_phys.saturating_sub(dense),
            backing_generation: self.backing_generation(),
        }
    }

    /// Returns exact global-attention KV plus QSA indexer key bytes per logical cell.
    #[cfg(feature = "native-cuda")]
    /// Whether any KV block is shared with another owner through the external block pool. In
    /// that case, physical bytes must be counted once and this state alone cannot state occupancy.
    pub(crate) fn shares_blocks(&self) -> bool {
        self.external_kv.is_some()
    }

    /// Bytes of global KV backing holding materialized state for `materialized_rows` positions from
    /// this state's own visit layout. Returns `None` for any unresolvable visit layout so an
    /// unknown figure stays unknown instead of becoming zero.
    pub(crate) fn global_kv_occupied_bytes(&self, materialized_rows: usize) -> Option<u64> {
        let mut total = 0u64;
        for spec in &self.visit_meta {
            if spec.sliding.is_some() {
                continue;
            }
            let rows = materialized_rows.min(spec.physical_rows) as u64;
            let bytes = visit_kv_bytes_per_position(
                spec.row_shape,
                spec.k_format,
                spec.v_format,
                spec.indexer,
            )
            .ok()?;
            total = total.checked_add(rows.checked_mul(bytes)?)?;
        }
        Some(total)
    }

    /// Bytes of sliding-window KV backing that hold materialized state. A ring holds at most its
    /// window of valid rows however long the session has run.
    pub(crate) fn sliding_kv_occupied_bytes(&self, materialized_rows: usize) -> Option<u64> {
        let mut total = 0u64;
        for spec in &self.visit_meta {
            let Some(sliding) = spec.sliding.as_ref() else {
                continue;
            };
            let rows = materialized_rows
                .min(sliding.window)
                .min(spec.physical_rows) as u64;
            let bytes = visit_kv_bytes_per_position(
                spec.row_shape,
                spec.k_format,
                spec.v_format,
                spec.indexer,
            )
            .ok()?;
            total = total.checked_add(rows.checked_mul(bytes)?)?;
        }
        Some(total)
    }

    pub(crate) fn global_kv_bytes_per_position(&self) -> u64 {
        let mut total = 0u64;
        for spec in &self.visit_meta {
            if spec.sliding.is_none()
                && let Ok(bytes) = visit_kv_bytes_per_position(
                    spec.row_shape,
                    spec.k_format,
                    spec.v_format,
                    spec.indexer,
                )
            {
                total = total.saturating_add(bytes);
            }
        }
        total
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
        self.validate_grow_layout(&grown)?;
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
        // Contract 4: growth is computationally transparent, with or without rows to carry. The
        // structure checks above have passed, so from here the grown state is the successor of
        // this one: it keeps the lifecycle epoch and the kind of the state it replaces and
        // records the next backing generation (monotonic across successive growths). A failed
        // copy below drops `grown` and leaves this state, epoch and generation as they were.
        grown
            .epoch
            .store(self.epoch(), std::sync::atomic::Ordering::Relaxed);
        grown.last_transition.store(
            self.last_transition
                .load(std::sync::atomic::Ordering::Relaxed),
            std::sync::atomic::Ordering::Relaxed,
        );
        grown.backing.store(
            self.backing_generation(),
            std::sync::atomic::Ordering::Relaxed,
        );
        grown.rebacked();
        if fed == 0 {
            return Ok(grown);
        }
        if let (Some(src), Some(dst)) = (&self.raw_rings, &grown.raw_rings) {
            ctx.copy_device(
                stream,
                src.range(0, src.bytes())?,
                dst.range(0, dst.bytes())?,
            )?;
        }
        for slot in 0..self.visit_meta.len() {
            self.copy_grown_visit_planes(ctx, stream, &grown, slot, fed)?;
        }
        Ok(grown)
    }

    /// Reallocates the carried state to `layout` with every linear attention KV plane bounded to
    /// `physical_rows`. The planes keep one size across growth, so this copies them whole. A copy
    /// of `fed` rows would read past the pool. It refuses a target whose physical rows differ from
    /// the source.
    #[cfg(feature = "native-cuda")]
    pub(crate) fn grow_cuda_bounded_kv(
        &self,
        ctx: &crate::kernels::cuda::CudaContext,
        stream: &crate::kernels::cuda::DeviceStream,
        layout: &StepStateLayout,
        fed: usize,
        physical_rows: usize,
    ) -> Result<Self, EngError> {
        let old_rows = self.rows;
        let new_rows = layout.rows();
        if fed > old_rows || fed > new_rows {
            return Err(EngError::BadRequest(format!(
                "step state bounded grow: fed {fed} exceeds old {old_rows} or new {new_rows} rows"
            )));
        }
        let grown = Self::from_layout_bounded_kv(
            &super::scratch::Zeroed(super::scratch::OnDevice(ctx)),
            layout,
            physical_rows,
        )?;
        self.validate_grow_layout(&grown)?;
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
        // Contract 4 keeps growth computationally transparent: the grown state keeps the epoch and
        // the kind of the state it replaces and records the next backing generation. A failed copy
        // below drops `grown` and leaves this state, epoch and generation as they were.
        grown
            .epoch
            .store(self.epoch(), std::sync::atomic::Ordering::Relaxed);
        grown.last_transition.store(
            self.last_transition
                .load(std::sync::atomic::Ordering::Relaxed),
            std::sync::atomic::Ordering::Relaxed,
        );
        grown.backing.store(
            self.backing_generation(),
            std::sync::atomic::Ordering::Relaxed,
        );
        grown.rebacked();
        if fed == 0 {
            return Ok(grown);
        }
        if let (Some(src), Some(dst)) = (&self.raw_rings, &grown.raw_rings) {
            ctx.copy_device(
                stream,
                src.range(0, src.bytes())?,
                dst.range(0, dst.bytes())?,
            )?;
        }
        for slot in 0..self.visit_meta.len() {
            self.copy_bounded_grown_visit_planes(ctx, stream, &grown, slot, fed)?;
        }
        Ok(grown)
    }

    /// Copies the whole physical planes of attention visit `slot` into a bounded `grown` state.
    #[cfg(feature = "native-cuda")]
    fn copy_bounded_grown_visit_planes(
        &self,
        ctx: &crate::kernels::cuda::CudaContext,
        stream: &crate::kernels::cuda::DeviceStream,
        grown: &Self,
        slot: usize,
        fed: usize,
    ) -> Result<(), EngError> {
        let src_spec = &self.visit_meta[slot];
        let dst_spec = &grown.visit_meta[slot];
        if src_spec.physical_rows != dst_spec.physical_rows {
            return Err(EngError::BadRequest(format!(
                "step state bounded grow: attention visit {slot} physical rows change ({} -> {})",
                src_spec.physical_rows, dst_spec.physical_rows
            )));
        }
        let src_k = &self.keys[slot];
        let dst_k = &grown.keys[slot];
        ctx.copy_device(
            stream,
            src_k.range(0, src_k.bytes())?,
            dst_k.range(0, dst_k.bytes())?,
        )?;
        if let (Some(sv), Some(dv)) = (&self.values[slot], &grown.values[slot]) {
            ctx.copy_device(stream, sv.range(0, sv.bytes())?, dv.range(0, dv.bytes())?)?;
        }
        // The pooled key buffer of a bounded visit covers its physical rows only, so a part that
        // fed more rows copies the rows the buffer holds.
        if let (Some(si), Some(di), Some(indexer)) = (
            &self.index_keys[slot],
            &grown.index_keys[slot],
            src_spec.indexer,
        ) {
            let bytes = indexer.index_key_bytes(fed.min(src_spec.physical_rows))?;
            ctx.copy_device(stream, si.range(0, bytes)?, di.range(0, bytes)?)?;
        }
        Ok(())
    }

    /// Validates that `grown` keeps the same fixed buffers and per-visit geometry as `self`.
    #[cfg(feature = "native-cuda")]
    fn validate_grow_layout(&self, grown: &Self) -> Result<(), EngError> {
        if self.ring.as_ref().map(|b| b.bytes()) != grown.ring.as_ref().map(|b| b.bytes())
            || self.record.as_ref().map(|b| b.bytes()) != grown.record.as_ref().map(|b| b.bytes())
            || self.raw_rings.as_ref().map(|b| b.bytes())
                != grown.raw_rings.as_ref().map(|b| b.bytes())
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
                || src_spec.indexer != dst_spec.indexer
                || src_spec.transform != dst_spec.transform
            {
                return Err(EngError::BadRequest(format!(
                    "step state grow: attention visit {slot} geometry mismatch"
                )));
            }
        }
        Ok(())
    }

    /// Copies the carried planes of attention visit `slot` into `grown`.
    #[cfg(feature = "native-cuda")]
    fn copy_grown_visit_planes(
        &self,
        ctx: &crate::kernels::cuda::CudaContext,
        stream: &crate::kernels::cuda::DeviceStream,
        grown: &Self,
        slot: usize,
        fed: usize,
    ) -> Result<(), EngError> {
        let src_spec = &self.visit_meta[slot];
        let dst_spec = &grown.visit_meta[slot];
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
            if let (Some(si), Some(di)) = (&self.index_keys[slot], &grown.index_keys[slot]) {
                ctx.copy_device(stream, si.range(0, si.bytes())?, di.range(0, di.bytes())?)?;
            }
            return Ok(());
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
            (
                src_spec.physical_rows,
                src_spec.k_hi_offset,
                src_spec.k_scales_offset,
                src_spec.k_sink_offset,
            ),
            &grown.keys[slot],
            (
                dst_spec.physical_rows,
                dst_spec.k_hi_offset,
                dst_spec.k_scales_offset,
                dst_spec.k_sink_offset,
            ),
            src_spec.row_shape,
            src_spec.k_format,
            src_spec.transform,
            fed,
        )?;
        if let (Some(sv), Some(dv), Some(vf)) =
            (&self.values[slot], &grown.values[slot], src_spec.v_format)
        {
            copy_plane_cuda(
                ctx,
                stream,
                sv,
                (
                    src_spec.physical_rows,
                    src_spec.v_hi_offset,
                    src_spec.v_scales_offset,
                    src_spec.v_sink_offset,
                ),
                dv,
                (
                    dst_spec.physical_rows,
                    dst_spec.v_hi_offset,
                    dst_spec.v_scales_offset,
                    dst_spec.v_sink_offset,
                ),
                src_spec.row_shape,
                vf,
                src_spec.transform,
                fed,
            )?;
        }
        // The open block's key is rewritten when the block completes, so the pooled keys of
        // the blocks covering `0..fed` carry over whole.
        if let (Some(si), Some(di), Some(indexer)) = (
            &self.index_keys[slot],
            &grown.index_keys[slot],
            src_spec.indexer,
        ) {
            let bytes = indexer.index_key_bytes(fed)?;
            ctx.copy_device(stream, si.range(0, bytes)?, di.range(0, bytes)?)?;
        }
        Ok(())
    }

    /// Exact host byte size of a full CUDA state snapshot (delta-rule buffers plus the kept
    /// positions of every attention key/value plane).
    #[cfg(feature = "native-cuda")]
    pub(crate) fn snapshot_bytes(&self, fed: usize) -> Result<usize, EngError> {
        if self.external_kv.is_some() {
            if fed > self.rows {
                return Err(EngError::BadRequest(format!(
                    "step state snapshot: fed {fed} exceeds capacity {} rows",
                    self.rows
                )));
            }
            for spec in &self.visit_meta {
                check_snapshot_plane_format(spec.k_format, spec.row_shape)?;
                if let Some(vf) = spec.v_format {
                    check_snapshot_plane_format(vf, spec.row_shape)?;
                }
            }
            return self.snapshot_shape().bytes(fed);
        }
        self.check_snapshot(fed, 0)?;
        self.snapshot_shape().bytes(fed)
    }

    /// Exports the recurrent buffers and the kept positions of every attention key/value plane
    /// into a self-contained host [`StateSnapshot`] (zero rollback slack on windowed visits).
    #[cfg(feature = "native-cuda")]
    pub(crate) fn export_cuda_snapshot(
        &self,
        stream: &crate::kernels::cuda::DeviceStream,
        fed: usize,
    ) -> Result<StateSnapshot, EngError> {
        self.export_cuda_snapshot_with_slack(stream, fed, 0)
    }

    /// Exports a canonical [`StateSnapshot`] keeping `rollback_slack` extra positions per windowed
    /// visit so later restores may shorten within that rollback slack.
    #[cfg(feature = "native-cuda")]
    pub(crate) fn export_cuda_snapshot_with_slack(
        &self,
        stream: &crate::kernels::cuda::DeviceStream,
        fed: usize,
        rollback_slack: usize,
    ) -> Result<StateSnapshot, EngError> {
        self.check_snapshot(fed, rollback_slack)?;
        let shape = self.snapshot_shape_with_slack(rollback_slack)?;
        let mut data = try_alloc_zeroed(shape.bytes(fed)?)?;
        let spans = self.collect_snapshot_spans(&shape, fed, fed)?;
        for span in &spans {
            span.buf.read_at(
                stream,
                span.dev_off,
                &mut data[span.host_off..span.host_off + span.len],
            )?;
        }
        StateSnapshot::from_parts(shape, fed, data)
    }

    /// Restores a host [`StateSnapshot`] into this device state on `stream` at `snap.fed()`.
    /// Validates layout compatibility before enqueueing any device write. On a mid-way write
    /// failure, zeroes the state so partial bytes cannot be observed.
    #[cfg(feature = "native-cuda")]
    pub(crate) fn import_cuda_snapshot(
        &self,
        stream: &crate::kernels::cuda::DeviceStream,
        snap: &StateSnapshot,
    ) -> Result<(), EngError> {
        self.import_cuda_snapshot_at(stream, snap, snap.fed)
    }

    /// Restores a host [`StateSnapshot`] at `target_fed` (`<= snap.fed()`), placing each windowed
    /// visit's position `p` at cell `p % dst_ring_capacity`. Refuses shortened restores on
    /// recurrent states or on windowed visits whose stored rows do not cover the shortened window.
    #[cfg(feature = "native-cuda")]
    pub(crate) fn import_cuda_snapshot_at(
        &self,
        stream: &crate::kernels::cuda::DeviceStream,
        snap: &StateSnapshot,
        target_fed: usize,
    ) -> Result<(), EngError> {
        self.validate_import(snap, target_fed)?;
        let spans = self.collect_snapshot_spans(&snap.shape, snap.fed, target_fed)?;
        self.lifecycle(StateTransition::Restore);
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

    /// Exports fixed recurrent buffers (`ring`, `record`, `raw_rings`) into `out`, returning
    /// the number of bytes written (matches the canonical [`StateSnapshot`] prefix layout).
    #[cfg(feature = "native-cuda")]
    pub(crate) fn export_cuda_fixed_into(
        &self,
        stream: &crate::kernels::cuda::DeviceStream,
        out: &mut [u8],
    ) -> Result<usize, EngError> {
        let mut at = 0usize;
        for span in self.fixed_snapshot_spans() {
            let end = span.host_off.checked_add(span.len).ok_or_else(|| {
                EngError::BadRequest("step: fixed snapshot offset overflow".into())
            })?;
            let out_len = out.len();
            let dst = out.get_mut(span.host_off..end).ok_or_else(|| {
                EngError::BadRequest(format!(
                    "step: fixed snapshot output len {out_len} < run end {end}"
                ))
            })?;
            span.buf.read_at(stream, span.dev_off, dst)?;
            at = end;
        }
        Ok(at)
    }

    /// [`Self::export_cuda_fixed_into`] as spans for [`SnapshotStage::export_spans`]: the
    /// running buffers in the same order, starting at host offset 0.
    #[cfg(feature = "native-cuda")]
    pub(crate) fn fixed_snapshot_spans(&self) -> Vec<SnapshotSpan<'_>> {
        let mut at = 0usize;
        let mut spans = Vec::new();
        for buf in self.running().filter(|buf| buf.bytes() > 0) {
            spans.push(SnapshotSpan::new(buf, 0, at, buf.bytes()));
            at += buf.bytes();
        }
        spans
    }

    /// Restores fixed recurrent buffers (`ring`, `record`, `raw_rings`) from `data`, returning
    /// the number of bytes consumed.
    #[cfg(feature = "native-cuda")]
    pub(crate) fn import_cuda_fixed_from(
        &self,
        stream: &crate::kernels::cuda::DeviceStream,
        data: &[u8],
    ) -> Result<usize, EngError> {
        self.lifecycle(StateTransition::Restore);
        let mut at = 0usize;
        for buf in self.running() {
            let len = buf.bytes();
            if len > 0 {
                buf.write_at_enqueue(stream, 0, &data[at..at + len])?;
                at += len;
            }
        }
        Ok(at)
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

/// Validates one KV plane buffer's format, sub-region offsets, and physical or logical byte size.
#[cfg(any(
    feature = "native-cuda",
    all(feature = "native-metal", target_os = "macos", target_arch = "aarch64")
))]
fn check_snapshot_plane_layout<B: SnapshotBuf>(
    slot: usize,
    label: &str,
    spec: &VisitStateSpec,
    format: KvFormat,
    offsets: (usize, usize, usize),
    buf: &B,
) -> Result<(), EngError> {
    check_snapshot_plane_format(format, spec.row_shape)?;
    let sub =
        standalone_plane_subregions(format, spec.transform, spec.row_shape, spec.physical_rows)?;
    let size_ok = match buf.snapshot_physical_bytes() {
        Some(phys) => buf.snapshot_bytes() >= sub.total_bytes && phys >= sub.total_bytes,
        None => buf.snapshot_bytes() == sub.total_bytes,
    };
    let (hi_offset, scales_offset, sink_offset) = offsets;
    if hi_offset != sub.hi_offset
        || scales_offset != sub.scales_offset
        || sink_offset != sub.sink_offset
        || !size_ok
    {
        return Err(EngError::BadRequest(format!(
            "step state snapshot: visit {slot} {label} plane layout drift"
        )));
    }
    Ok(())
}

/// Validates compatibility of one snapshot visit against `dst_spec` before restore.
#[cfg(any(
    feature = "native-cuda",
    all(feature = "native-metal", target_os = "macos", target_arch = "aarch64")
))]
fn validate_import_visit(
    slot: usize,
    snap: &StateSnapshot,
    target_fed: usize,
    has_recurrent: bool,
    dst_spec: &VisitStateSpec,
) -> Result<(), EngError> {
    let snap_v = &snap.shape.visits[slot];
    let first_row = snap.first_stored_rows[slot];
    let expected_first = snap_v.stored_range(snap.fed).start;
    if first_row != expected_first {
        return Err(EngError::BadRequest(format!(
            "step state restore: visit {slot} first_stored_row {first_row} != expected {expected_first}"
        )));
    }
    if snap_v.row_shape != dst_spec.row_shape {
        return Err(EngError::BadRequest(format!(
            "step state restore: visit {slot} head geometry mismatch (snapshot {:?}, session {:?})",
            snap_v.row_shape, dst_spec.row_shape
        )));
    }
    if snap_v.k_format != dst_spec.k_format || snap_v.v_format != dst_spec.v_format {
        return Err(EngError::BadRequest(format!(
            "step state restore: visit {slot} KV format mismatch"
        )));
    }
    if snap_v.indexer != dst_spec.indexer {
        return Err(EngError::BadRequest(format!(
            "step state restore: visit {slot} indexer geometry mismatch"
        )));
    }
    let snap_tx = snap.shape.effective_visit_transform(slot);
    if snap_tx != dst_spec.transform {
        return Err(EngError::BadRequest(format!(
            "step state restore: visit {slot} KV transform mismatch (snapshot={}, session={})",
            snap_tx.tag(),
            dst_spec.transform.tag(),
        )));
    }
    match (snap_v.window, dst_spec.sliding) {
        (None, None) => {
            if !CheckpointPlan::can_shorten_restore(
                first_row,
                snap.fed,
                target_fed,
                None,
                has_recurrent,
            ) {
                return Err(EngError::BadRequest(format!(
                    "step state restore: visit {slot} cannot shorten from {} to {target_fed}",
                    snap.fed
                )));
            }
        }
        (Some(win_snap), Some(sw_dst)) => {
            if win_snap.window != sw_dst.window {
                return Err(EngError::BadRequest(format!(
                    "step state restore: visit {slot} sliding window length mismatch (snapshot {}, session {})",
                    win_snap.window, sw_dst.window
                )));
            }
            let stored_len = snap.fed.saturating_sub(first_row);
            if target_fed == snap.fed && stored_len > sw_dst.ring_capacity {
                return Err(EngError::BadRequest(format!(
                    "step state restore: visit {slot} stored window rows {stored_len} exceed destination ring capacity {}",
                    sw_dst.ring_capacity
                )));
            }
            if !CheckpointPlan::can_shorten_restore(
                first_row,
                snap.fed,
                target_fed,
                Some(sw_dst.window),
                has_recurrent,
            ) {
                return Err(EngError::BadRequest(format!(
                    "step state restore: visit {slot} shortened restore to {target_fed} is not covered by stored rows {first_row}..{}",
                    snap.fed
                )));
            }
        }
        _ => {
            return Err(EngError::BadRequest(format!(
                "step state restore: visit {slot} sliding vs full attention mismatch"
            )));
        }
    }
    Ok(())
}

/// Copies the first `fed` positions of one KV plane on CUDA according to its [`KvFormat`].
#[cfg(feature = "native-cuda")]
#[allow(clippy::too_many_arguments)]
fn copy_plane_cuda(
    ctx: &crate::kernels::cuda::CudaContext,
    stream: &crate::kernels::cuda::DeviceStream,
    src: &DefaultBuffer,
    (old_rows, old_hi_off, old_scales_off, old_sink_off): (usize, usize, usize, usize),
    dst: &DefaultBuffer,
    (new_rows, new_hi_off, new_scales_off, new_sink_off): (usize, usize, usize, usize),
    row_shape: KvRowShape,
    format: KvFormat,
    transform: KvTransformMeta,
    fed: usize,
) -> Result<(), EngError> {
    let kv_heads = row_shape.heads_kv as usize;
    let head_dim = row_shape.head_dim as usize;
    if format == KvFormat::F16 {
        let f16_len = fed * kv_heads * head_dim * size_of::<u16>();
        return ctx.copy_device(stream, src.range(0, f16_len)?, dst.range(0, f16_len)?);
    }
    let single_head = KvRowShape {
        heads_kv: 1,
        head_dim: row_shape.head_dim,
    };
    let (lo_row_u64, hi_row_u64) = format.split_plane_bytes(single_head)?;
    let scale_row_u64 = format.scale_bytes(single_head)?;
    let (lo_row, hi_row, scale_row) = (
        lo_row_u64 as usize,
        hi_row_u64 as usize,
        scale_row_u64 as usize,
    );
    if scale_row == 0 {
        return Err(EngError::BadRequest(format!(
            "step state grow: unsupported KV format {format:?}"
        )));
    }
    for h in 0..kv_heads {
        let lo_len = fed * lo_row;
        ctx.copy_device(
            stream,
            src.range(h * old_rows * lo_row, lo_len)?,
            dst.range(h * new_rows * lo_row, lo_len)?,
        )?;
        if hi_row > 0 {
            let hi_len = fed * hi_row;
            ctx.copy_device(
                stream,
                src.range(old_hi_off + h * old_rows * hi_row, hi_len)?,
                dst.range(new_hi_off + h * new_rows * hi_row, hi_len)?,
            )?;
        }
        let scale_len = fed * scale_row;
        ctx.copy_device(
            stream,
            src.range(old_scales_off + h * old_rows * scale_row, scale_len)?,
            dst.range(new_scales_off + h * new_rows * scale_row, scale_len)?,
        )?;
    }
    let sink_bytes = crate::family::kv_format::KvSinkSidecarLayout::plane_bytes_for_policy(
        transform.sink,
        row_shape,
    )?;
    if sink_bytes > 0 {
        ctx.copy_device(
            stream,
            src.range(old_sink_off, sink_bytes)?,
            dst.range(new_sink_off, sink_bytes)?,
        )?;
    }
    Ok(())
}

/// Default per-slot page-locked staging size (8 MiB x 2 slots = 16 MiB total pinned host RAM)
/// for double-buffered async CUDA snapshot transfers.
#[cfg(feature = "native-cuda")]
pub(crate) const SNAPSHOT_STAGE_CHUNK_BYTES: usize = 8 * 1024 * 1024;

/// Bounded double-buffered page-locked host staging for stream-ordered CUDA snapshot transfers.
///
/// Uses two [`PinnedBuf`] slots paired with [`DeviceEvent`] fences so CPU memcpy overlaps with PCIe
/// DMA. Strictly bounds pinned host memory (16 MiB total) regardless of context length or session
/// count. Dropping during a pending transfer waits on the device via [`PinnedBuf::drop`],
/// preventing use-after-free or pinned leaks on cancellation or error.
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

    /// Copies `spans` in order into `data` through the two page-locked slots. A slot fills chunk by
    /// chunk behind the work queued on `stream`. At full capacity or at the end, the slot records
    /// its completion event. Its bytes move into `data` while the other slot fills.
    pub(crate) fn export_spans(
        &mut self,
        ctx: &crate::kernels::cuda::CudaContext,
        stream: &crate::kernels::cuda::DeviceStream,
        spans: &[SnapshotSpan<'_>],
        data: &mut [u8],
    ) -> Result<(), EngError> {
        for span in spans.iter() {
            let end = span.host_off.checked_add(span.len).ok_or_else(|| {
                EngError::BadRequest("step: snapshot span host offset overflow".into())
            })?;
            if end > data.len() {
                return Err(EngError::BadRequest(format!(
                    "step: snapshot output len {} < span end {end}",
                    data.len()
                )));
            }
        }
        let chunk_cap = self.chunk_bytes;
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

            for span in spans.iter() {
                let mut pos = 0usize;
                while pos < span.len {
                    if chunk_off == chunk_cap {
                        stream.record(&self.done[cur])?;
                        cur ^= 1;
                        chunk_off = 0;
                        drain_slot(cur, self, &mut pending, data)?;
                    }
                    let take = (span.len - pos).min(chunk_cap - chunk_off);
                    let dev_off = span.dev_off + pos;
                    let vmm_lease = span
                        .buf
                        .vmm()
                        .map(|vmm| {
                            vmm.acquire_lease(dev_off..dev_off + take, vmm.backing_generation())
                        })
                        .transpose()?;
                    let range = span
                        .buf
                        .range_or_leased(vmm_lease.as_ref(), dev_off, take)?;
                    let copy_res =
                        ctx.copy_to_pinned(stream, range, &mut self.slots[cur], chunk_off);
                    let fence_res = match (span.buf.vmm(), vmm_lease.as_ref()) {
                        (Some(vmm), Some(l)) => vmm.record_lease_fence(ctx, l, stream).map(|_| ()),
                        _ => Ok(()),
                    };
                    drop(vmm_lease);
                    copy_res?;
                    fence_res?;
                    pending[cur].push((chunk_off, span.host_off + pos, take));
                    chunk_off += take;
                    pos += take;
                }
            }
            if !pending[cur].is_empty() {
                stream.record(&self.done[cur])?;
            }
            drain_slot(cur ^ 1, self, &mut pending, data)?;
            drain_slot(cur, self, &mut pending, data)?;
            Ok(())
        })();

        if res.is_err() {
            self.drain_on_error(stream);
        }
        res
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
pub(crate) struct SnapshotSpan<'a> {
    buf: &'a DefaultBuffer,
    dev_off: usize,
    host_off: usize,
    len: usize,
}

#[cfg(feature = "native-cuda")]
impl<'a> SnapshotSpan<'a> {
    /// `len` bytes at `dev_off` of `buf`, placed at or read from `host_off` of the snapshot.
    pub(crate) fn new(buf: &'a DefaultBuffer, dev_off: usize, host_off: usize, len: usize) -> Self {
        Self {
            buf,
            dev_off,
            host_off,
            len,
        }
    }

    pub(crate) fn len(&self) -> usize {
        self.len
    }
}

/// [`SnapshotSink`] for a staged export: each device run becomes one [`SnapshotSpan`] for
/// [`SnapshotStage::export_spans`], and bytes already in host memory go straight into `data`.
#[cfg(feature = "native-cuda")]
pub(crate) struct SnapshotSpanSink<'a, 'b> {
    pub(crate) spans: &'a mut Vec<SnapshotSpan<'b>>,
    pub(crate) data: &'a mut [u8],
    /// Host offset of the first byte of the read: the reads count their destination from zero.
    pub(crate) base: usize,
}

#[cfg(feature = "native-cuda")]
impl<'b> SnapshotSink<'b> for SnapshotSpanSink<'_, 'b> {
    fn device_run(
        &mut self,
        buf: &'b DefaultBuffer,
        src_off: usize,
        dst: usize,
        bytes: usize,
    ) -> Result<(), EngError> {
        let host_off = self.base.checked_add(dst).ok_or_else(|| {
            EngError::BadRequest("gpu_kv_pool: snapshot host offset overflow".into())
        })?;
        let _ = run_slice(self.data, host_off, bytes)?;
        self.spans
            .push(SnapshotSpan::new(buf, src_off, host_off, bytes));
        Ok(())
    }

    fn host_run(&mut self, bytes: &[u8], dst: usize) -> Result<(), EngError> {
        let host_off = self.base.checked_add(dst).ok_or_else(|| {
            EngError::BadRequest("gpu_kv_pool: snapshot host offset overflow".into())
        })?;
        run_slice(self.data, host_off, bytes.len())?.copy_from_slice(bytes);
        Ok(())
    }
}

impl State {
    #[cfg(feature = "native-cuda")]
    fn collect_snapshot_spans(
        &self,
        shape: &SnapshotShape,
        snap_fed: usize,
        target_fed: usize,
    ) -> Result<Vec<SnapshotSpan<'_>>, EngError> {
        self.collect_owned_snapshot_spans(shape, snap_fed, target_fed)?
            .into_iter()
            .map(|span| {
                Ok(SnapshotSpan {
                    buf: self.span_buffer(span.target)?,
                    dev_off: span.dev_off,
                    host_off: span.host_off,
                    len: span.len,
                })
            })
            .collect()
    }

    /// Exports this CUDA [`State`] into a host [`StateSnapshot`] using double-buffered page-locked
    /// async D2H staging (zero rollback slack on windowed visits).
    #[cfg(feature = "native-cuda")]
    pub(crate) fn export_cuda_snapshot_staged(
        &self,
        ctx: &crate::kernels::cuda::CudaContext,
        stream: &crate::kernels::cuda::DeviceStream,
        stage: &mut SnapshotStage,
        fed: usize,
    ) -> Result<StateSnapshot, EngError> {
        self.export_cuda_snapshot_staged_with_slack(ctx, stream, stage, fed, 0)
    }

    /// Exports this CUDA [`State`] into a host [`StateSnapshot`] using double-buffered page-locked
    /// async D2H staging (`ctx.copy_to_pinned` + per-chunk [`DeviceEvent`]), preserving
    /// `rollback_slack` extra positions per windowed visit.
    #[cfg(feature = "native-cuda")]
    pub(crate) fn export_cuda_snapshot_staged_with_slack(
        &self,
        ctx: &crate::kernels::cuda::CudaContext,
        stream: &crate::kernels::cuda::DeviceStream,
        stage: &mut SnapshotStage,
        fed: usize,
        rollback_slack: usize,
    ) -> Result<StateSnapshot, EngError> {
        self.check_snapshot(fed, rollback_slack)?;
        let shape = self.snapshot_shape_with_slack(rollback_slack)?;
        let total_bytes = shape.bytes(fed)?;
        let mut data = try_alloc_zeroed(total_bytes)?;
        let spans = self.collect_snapshot_spans(&shape, fed, fed)?;
        if spans.is_empty() {
            return StateSnapshot::from_parts(shape, fed, data);
        }

        stage.export_spans(ctx, stream, &spans, &mut data)?;
        StateSnapshot::from_parts(shape, fed, data)
    }

    /// Restores a host [`StateSnapshot`] into this CUDA [`State`] at `snap.fed()` using
    /// double-buffered page-locked async H2D staging.
    #[cfg(feature = "native-cuda")]
    pub(crate) fn import_cuda_snapshot_staged(
        &self,
        ctx: &crate::kernels::cuda::CudaContext,
        stream: &crate::kernels::cuda::DeviceStream,
        stage: &mut SnapshotStage,
        snap: &StateSnapshot,
    ) -> Result<(), EngError> {
        self.import_cuda_snapshot_staged_at(ctx, stream, stage, snap, snap.fed)
    }

    /// Restores a host [`StateSnapshot`] into this CUDA [`State`] at `target_fed`
    /// (`<= snap.fed()`). Uses double-buffered page-locked async H2D staging
    /// (`ctx.copy_from_pinned` + per-chunk [`DeviceEvent`]). Pipelines host memcpy with PCIe DMA
    /// and resets device state cleanly on error.
    #[cfg(feature = "native-cuda")]
    pub(crate) fn import_cuda_snapshot_staged_at(
        &self,
        ctx: &crate::kernels::cuda::CudaContext,
        stream: &crate::kernels::cuda::DeviceStream,
        stage: &mut SnapshotStage,
        snap: &StateSnapshot,
        target_fed: usize,
    ) -> Result<(), EngError> {
        self.validate_import(snap, target_fed)?;
        let spans = self.collect_snapshot_spans(&snap.shape, snap.fed, target_fed)?;
        self.lifecycle(StateTransition::Restore);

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
                    let vmm_lease = buf
                        .vmm()
                        .map(|vmm| {
                            vmm.acquire_lease(dev_off..dev_off + len, vmm.backing_generation())
                        })
                        .transpose()?;
                    let range = buf.range_or_leased(vmm_lease.as_ref(), dev_off, len)?;
                    let copy_res =
                        ctx.copy_from_pinned(stream, &mut stage.slots[slot_idx], off, range);
                    let fence_res = match (buf.vmm(), vmm_lease.as_ref()) {
                        (Some(vmm), Some(l)) => vmm.record_lease_fence(ctx, l, stream).map(|_| ()),
                        _ => Ok(()),
                    };
                    drop(vmm_lease);
                    copy_res?;
                    fence_res?;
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
        self.validate_import(snap, snap.fed)?;
        let spans = self.collect_owned_snapshot_spans(&snap.shape, snap.fed, snap.fed)?;
        self.lifecycle(StateTransition::Restore);
        Ok(AsyncSnapshotImport {
            data: std::rc::Rc::clone(&snap.data),
            fed: snap.fed,
            spans,
            span_idx: 0,
            span_pos: 0,
            in_flight: [false; 2],
            cur: 0,
            backing: self.backing_generation(),
        })
    }
}

#[cfg(feature = "native-cuda")]
#[derive(Clone, Copy)]
enum SpanTarget {
    Ring,
    Record,
    ExtraFixed,
    IndexKeys(usize),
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
/// Advances in bounded `max_chunks` slices on a dedicated CUDA copy stream so active decode streams
/// on the compute stream proceed without blocking. Records a [`DeviceEvent`] handoff on completion.
/// Cleanly drains/resets on abort or error.
#[cfg(feature = "native-cuda")]
pub(crate) struct AsyncSnapshotImport {
    data: std::rc::Rc<Vec<u8>>,
    fed: usize,
    spans: Vec<OwnedSnapshotSpan>,
    span_idx: usize,
    span_pos: usize,
    in_flight: [bool; 2],
    cur: usize,
    /// Contract 4: the backing generation whose buffers the spans' device offsets were planned
    /// against. A state of another generation refuses every further step.
    backing: u64,
}

#[cfg(feature = "native-cuda")]
impl AsyncSnapshotImport {
    pub(crate) fn fed(&self) -> usize {
        self.fed
    }

    /// Whether staging slot `slot_idx` still holds a transfer this import must see finished. Covers
    /// transfers enqueued by this import or left behind by a dropped or refused import.
    fn busy(stage: &SnapshotStage, in_flight: &[bool; 2], slot_idx: usize) -> bool {
        in_flight[slot_idx] || stage.slots[slot_idx].pending_stream().is_some()
    }

    /// Advances the H2D upload by at most `max_chunks` pinned staging chunks on `copy_stream`.
    ///
    /// - For `blocking` set to `false` (active concurrent decode): polls non-blockingly with
    ///   `PinnedBuf::try_wait` and fills only already-free slots. Never blocks the host thread
    ///   on DMA.
    /// - For `blocking` set to `true` (solo uncontended restore): pumps all remaining chunks
    ///   back-to-back on `copy_stream` to completion without inter-tick latency.
    ///
    /// Returns `Ok(true)` after every span is copied and both staging slots are released. Callers
    /// must then fence the compute stream behind `copy_stream` via a [`DeviceEvent`].
    ///
    /// Contract 4: the spans carry device offsets planned against the buffers of one backing
    /// generation. After state growth or attend-cache replacement since the import started, every
    /// further [`Self::step`] fails closed with [`EngError::BadRequest`] before any DMA is
    /// enqueued. Chunks enqueued by earlier steps target the buffers they were planned for. The
    /// caller owns those buffers until its fence behind `copy_stream` has passed. So a consumer
    /// that may replace the backing finishes, cancels, or drops the import and fences first.
    /// Dropping needs no cleanup of the staging slots. The next import's [`Self::step`] reclaims
    /// any in-flight slot after the event recorded behind its chunk completes. It never writes into
    /// that slot before completion.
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
            // Contract 4: fail closed on a state of another backing before anything is enqueued.
            if state.backing_generation() != self.backing {
                return Err(EngError::BadRequest(format!(
                    "async snapshot import: the state is at backing generation {} and the import was planned for {}; begin a new import",
                    state.backing_generation(),
                    self.backing
                )));
            }
            // 1. Reclaim any completed staging slots non-blockingly first. The staging buffer is
            //    the record of a transfer in flight, not this import's flags: a slot an import
            //    that was dropped or refused left busy is reclaimed here the same way.
            for slot_idx in 0..2 {
                if Self::busy(stage, &self.in_flight, slot_idx)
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
                let slot_idx = if !Self::busy(stage, &self.in_flight, self.cur) {
                    self.cur
                } else if !Self::busy(stage, &self.in_flight, self.cur ^ 1) {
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
                    let vmm_lease = buf
                        .vmm()
                        .map(|vmm| {
                            vmm.acquire_lease(dev_off..dev_off + len, vmm.backing_generation())
                        })
                        .transpose()?;
                    let range = buf.range_or_leased(vmm_lease.as_ref(), dev_off, len)?;
                    let copy_res =
                        ctx.copy_from_pinned(copy_stream, &mut stage.slots[slot_idx], off, range);
                    let fence_res = match (buf.vmm(), vmm_lease.as_ref()) {
                        (Some(vmm), Some(l)) => {
                            vmm.record_lease_fence(ctx, l, copy_stream).map(|_| ())
                        }
                        _ => Ok(()),
                    };
                    drop(vmm_lease);
                    copy_res?;
                    fence_res?;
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
                        if Self::busy(stage, &self.in_flight, slot_idx) {
                            stage.slots[slot_idx].wait(&stage.done[slot_idx])?;
                            self.in_flight[slot_idx] = false;
                        }
                    }
                } else {
                    for slot_idx in 0..2 {
                        if Self::busy(stage, &self.in_flight, slot_idx)
                            && stage.slots[slot_idx].try_wait(&stage.done[slot_idx])?
                        {
                            self.in_flight[slot_idx] = false;
                        }
                    }
                }
            }

            // Both staging slots are released only when no transfer at all is in flight, a dropped
            // import's included: its chunk still reads a slot this caller may want to reuse.
            Ok(self.span_idx >= self.spans.len()
                && !Self::busy(stage, &self.in_flight, 0)
                && !Self::busy(stage, &self.in_flight, 1))
        })();

        if res.is_err() {
            stage.drain_on_error(copy_stream);
            self.in_flight = [false; 2];
        }
        res
    }

    /// Cancels an in-flight import safely. Waits for any at-most-2 pending pinned chunks to finish
    /// on `copy_stream`. Fences `compute_stream` behind `copy_stream` and resets `state` so no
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

/// Owns the lazily allocated double-buffered pinned snapshot stage, dedicated copy stream,
/// and handoff fence. CUDA device steps (`LoopStep`) use them to overlap snapshot DMA with compute
/// and prevent concurrent stage aliasing.
///
/// Field drop order places GPU fences/streams alongside the pinned stage. Callers must declare
/// `AsyncStageOwner` before `ctx: Rc<CudaContext>` so resources tear down before the context.
#[cfg(feature = "native-cuda")]
pub(crate) struct AsyncStageOwner {
    stage: std::cell::RefCell<Option<SnapshotStage>>,
    copy_stream: std::cell::RefCell<Option<crate::kernels::cuda::DeviceStream>>,
    copy_handoff: std::cell::RefCell<Option<crate::kernels::cuda::DeviceEvent>>,
    busy: std::cell::Cell<bool>,
    enabled: bool,
}

#[cfg(feature = "native-cuda")]
/// Opt-out switch for bounded double-buffered pinned host staging on shared snapshot
/// export/import. Pinned staging is enabled by default. Set `FIFI_STEP_PINNED_STAGE=0` for
/// pageable A/B.
pub(crate) const STEP_PINNED_STAGE_VAR: &str = "FIFI_STEP_PINNED_STAGE";

#[cfg(feature = "native-cuda")]
impl AsyncStageOwner {
    pub(crate) fn new(enabled: bool) -> Self {
        Self {
            stage: std::cell::RefCell::new(None),
            copy_stream: std::cell::RefCell::new(None),
            copy_handoff: std::cell::RefCell::new(None),
            busy: std::cell::Cell::new(false),
            enabled,
        }
    }

    pub(crate) fn from_env() -> Self {
        let enabled = crate::family::decode_step::window::batched_window_enabled(
            std::env::var(STEP_PINNED_STAGE_VAR).ok().as_deref(),
        );
        Self::new(enabled)
    }

    pub(crate) fn with_stage<T>(
        &self,
        ctx: &crate::kernels::cuda::CudaContext,
        f: impl FnOnce(&mut SnapshotStage) -> Result<T, EngError>,
    ) -> Option<Result<T, EngError>> {
        if !self.enabled || self.busy.get() {
            return None;
        }
        let mut slot = self.stage.borrow_mut();
        if slot.is_none() {
            match SnapshotStage::new(ctx) {
                Ok(stage) => *slot = Some(stage),
                Err(_) => return None,
            }
        }
        slot.as_mut().map(f)
    }

    pub(crate) fn ensure_ready(
        &self,
        ctx: &crate::kernels::cuda::CudaContext,
        eligible: bool,
    ) -> Result<bool, EngError> {
        if !self.enabled || self.busy.get() || !eligible {
            return Ok(false);
        }
        {
            let mut stage_slot = self.stage.borrow_mut();
            if stage_slot.is_none() {
                match SnapshotStage::new(ctx) {
                    Ok(stage) => *stage_slot = Some(stage),
                    Err(_) => return Ok(false),
                }
            }
        }
        {
            let mut cs = self.copy_stream.borrow_mut();
            if cs.is_none() {
                *cs = Some(ctx.stream()?);
            }
        }
        {
            let mut ev = self.copy_handoff.borrow_mut();
            if ev.is_none() {
                *ev = Some(ctx.event()?);
            }
        }
        Ok(true)
    }

    pub(crate) fn begin_part_h2d_restore(
        &self,
        part_state: &State,
        stream: &crate::kernels::cuda::DeviceStream,
        snap: &StateSnapshot,
    ) -> Result<AsyncSnapshotImport, EngError> {
        let imp = part_state.begin_cuda_snapshot_import_async(snap)?;
        if let (Some(copy_stream), Some(handoff)) = (
            self.copy_stream.borrow().as_ref(),
            self.copy_handoff.borrow().as_ref(),
        ) {
            stream.record(handoff)?;
            copy_stream.wait(handoff)?;
        }
        self.busy.set(true);
        Ok(imp)
    }

    pub(crate) fn step_part_h2d_restore(
        &self,
        (part_state, part_fed, part_failed): (&State, &mut usize, &mut bool),
        ctx: &crate::kernels::cuda::CudaContext,
        stream: &crate::kernels::cuda::DeviceStream,
        imp: &mut AsyncSnapshotImport,
        max_chunks: usize,
        blocking: bool,
    ) -> Result<bool, EngError> {
        let cs_ref = self.copy_stream.borrow();
        let ev_ref = self.copy_handoff.borrow();
        let mut stage_ref = self.stage.borrow_mut();
        let (Some(copy_stream), Some(handoff), Some(stage)) =
            (cs_ref.as_ref(), ev_ref.as_ref(), stage_ref.as_mut())
        else {
            self.busy.set(false);
            return Err(EngError::BadRequest(
                "async H2D restore stepped without initialized copy stream or stage".into(),
            ));
        };
        let done = match imp.step(part_state, ctx, copy_stream, stage, max_chunks, blocking) {
            Ok(done) => done,
            Err(err) => {
                imp.abort(part_state, copy_stream, stream, handoff, stage);
                *part_fed = 0;
                *part_failed = false;
                self.busy.set(false);
                return Err(err);
            }
        };
        if done {
            copy_stream.record(handoff)?;
            stream.wait(handoff)?;
            *part_fed = imp.fed();
            *part_failed = false;
            self.busy.set(false);
        }
        Ok(done)
    }

    pub(crate) fn abort_part_h2d_restore(
        &self,
        (part_state, part_fed, part_failed): (&State, &mut usize, &mut bool),
        stream: &crate::kernels::cuda::DeviceStream,
        imp: &mut AsyncSnapshotImport,
    ) {
        let cs_ref = self.copy_stream.borrow();
        let ev_ref = self.copy_handoff.borrow();
        let mut stage_ref = self.stage.borrow_mut();
        if let (Some(copy_stream), Some(handoff), Some(stage)) =
            (cs_ref.as_ref(), ev_ref.as_ref(), stage_ref.as_mut())
        {
            imp.abort(part_state, copy_stream, stream, handoff, stage);
        }
        *part_fed = 0;
        *part_failed = false;
        self.busy.set(false);
    }

    /// Synchronizes the compute stream and any in-flight async H2D `copy_stream` before VRAM
    /// reclamation, expert compaction, or progressive KV growth mutates resident device buffers.
    pub(crate) fn synchronize_for_reclaim(
        &self,
        compute_stream: &crate::kernels::cuda::DeviceStream,
    ) -> Result<(), EngError> {
        compute_stream.synchronize()?;
        self.synchronize_copy_stream()
    }

    /// Synchronizes an allocated dedicated async H2D `copy_stream`. Prevents VRAM reclamation,
    /// expert compaction, or progressive KV growth from racing against an active or recently
    /// aborted copy-stream transfer.
    pub(crate) fn synchronize_copy_stream(&self) -> Result<(), EngError> {
        if let Some(copy_stream) = self.copy_stream.borrow().as_ref() {
            copy_stream.synchronize()?;
        }
        Ok(())
    }
}

#[cfg(feature = "native-cuda")]
#[allow(clippy::too_many_arguments)]
fn push_plane_spans(
    target: SpanTarget,
    physical_rows: usize,
    (hi_offset, scales_offset, sink_offset): (usize, usize, usize),
    row_shape: KvRowShape,
    format: KvFormat,
    transform: KvTransformMeta,
    snap_rows: usize,
    src_row_skip: usize,
    runs: &[(usize, usize)],
    host_off: &mut usize,
    spans: &mut Vec<OwnedSnapshotSpan>,
) -> Result<(), EngError> {
    let plane_len = snapshot_plane_bytes_with_transform(snap_rows, row_shape, format, transform)?;
    if snap_rows == 0 {
        return Ok(());
    }
    let plane_host_off = *host_off;
    let kv_heads = row_shape.heads_kv as usize;
    let head_dim = row_shape.head_dim as usize;
    if format == KvFormat::F16 {
        let row_bytes = kv_heads * head_dim * size_of::<u16>();
        let mut logical_off = src_row_skip;
        for &(cell_start, run_rows) in runs {
            if run_rows == 0 {
                continue;
            }
            spans.push(OwnedSnapshotSpan {
                target,
                dev_off: cell_start * row_bytes,
                host_off: plane_host_off + logical_off * row_bytes,
                len: run_rows * row_bytes,
            });
            logical_off += run_rows;
        }
        *host_off += plane_len;
        return Ok(());
    }
    let single_head = KvRowShape {
        heads_kv: 1,
        head_dim: row_shape.head_dim,
    };
    let (lo_u64, hi_u64) = format.split_plane_bytes(single_head)?;
    let sc_u64 = format.scale_bytes(single_head)?;
    let (lo_row, hi_row, scale_row) = (lo_u64 as usize, hi_u64 as usize, sc_u64 as usize);
    if scale_row == 0 {
        return Err(EngError::BadRequest(format!(
            "step state snapshot: unsupported KV format {format:?}"
        )));
    }
    let lo_total = kv_heads * snap_rows * lo_row;
    let hi_total = kv_heads * snap_rows * hi_row;
    let sc_total = kv_heads * snap_rows * scale_row;
    for h in 0..kv_heads {
        let mut logical_off = src_row_skip;
        for &(cell_start, run_rows) in runs {
            if run_rows == 0 {
                continue;
            }
            spans.push(OwnedSnapshotSpan {
                target,
                dev_off: (h * physical_rows + cell_start) * lo_row,
                host_off: plane_host_off + (h * snap_rows + logical_off) * lo_row,
                len: run_rows * lo_row,
            });
            if hi_row > 0 {
                spans.push(OwnedSnapshotSpan {
                    target,
                    dev_off: hi_offset + (h * physical_rows + cell_start) * hi_row,
                    host_off: plane_host_off + lo_total + (h * snap_rows + logical_off) * hi_row,
                    len: run_rows * hi_row,
                });
            }
            spans.push(OwnedSnapshotSpan {
                target,
                dev_off: scales_offset + (h * physical_rows + cell_start) * scale_row,
                host_off: plane_host_off
                    + lo_total
                    + hi_total
                    + (h * snap_rows + logical_off) * scale_row,
                len: run_rows * scale_row,
            });
            logical_off += run_rows;
        }
    }
    let sink_bytes = crate::family::kv_format::KvSinkSidecarLayout::plane_bytes_for_policy(
        transform.sink,
        row_shape,
    )?;
    if sink_bytes > 0 {
        spans.push(OwnedSnapshotSpan {
            target,
            dev_off: sink_offset,
            host_off: plane_host_off + lo_total + hi_total + sc_total,
            len: sink_bytes,
        });
    }
    *host_off += plane_len;
    Ok(())
}

#[cfg(any(
    feature = "native-cuda",
    all(feature = "native-metal", target_os = "macos", target_arch = "aarch64")
))]
pub(crate) fn try_alloc_zeroed(len: usize) -> Result<Vec<u8>, EngError> {
    crate::alloc_zeroed_bytes("prefix state snapshot", len)
}

/// On-device per-row recurrent checkpoints for multi-row speculative verification.
///
/// Stores `max_drafts` full copies of `State`'s recurrent `ring` and `record` buffers in VRAM.
/// During an `m`-row verification walk (`m <= max_drafts + 1`), slot `r` (`0 <= r < m - 1`)
/// snapshots the recurrent state right after row `r` for DeltaNet, DeltaProduct (the Householder
/// rule) and Mamba-2 layers. On partial
/// acceptance of `kept_rows < m`, restoring `kept_rows - 1` is two async device-to-device copies
/// with zero host roundtrip and zero trunk replay. States carrying QSA `raw_rings` or recurrent
/// kinds without per-row checkpointing decline allocation so callers keep host snapshot replay.
#[cfg(feature = "native-cuda")]
pub(crate) struct RunningCheckpoints {
    rings: Vec<crate::kernels::cuda::DeviceBuffer>,
    records: Vec<crate::kernels::cuda::DeviceBuffer>,
    /// Contract 4: the backing generation this set was sized for, exposed for lifecycle validation
    /// and diagnostics. [`Self::restore`] enforces exact ring and record byte-size equality.
    backing: u64,
}

#[cfg(feature = "native-cuda")]
impl RunningCheckpoints {
    /// Allocates `slots` device checkpoints sized to `state`'s recurrent buffers. Returns
    /// `Ok(None)` for `slots == 0`, for states carrying QSA `raw_rings` (batched without per-row
    /// checkpoints), and for recurrent kinds without per-row checkpointing (`Conv`). Admission is
    /// by kind: `DeltaNet`, `Mamba` and `DeltaProduct` get rows. Writing is by rule: the heads and
    /// Householder rules snapshot `ring` and `record` after each row in
    /// `delta::mix_checkpointed_with_form`. The channel-decay rule has no writer and refuses.
    pub(crate) fn allocate(
        ctx: &crate::kernels::cuda::CudaContext,
        state: &State,
        slots: usize,
    ) -> Result<Option<Self>, EngError> {
        if slots == 0 || state.raw_rings_opt().is_some() {
            return Ok(None);
        }
        match state.recurrent_kind() {
            Some(RecurrentKind::DeltaNet | RecurrentKind::Mamba | RecurrentKind::DeltaProduct) => {}
            Some(RecurrentKind::Conv) | None => return Ok(None),
        }
        let Some((ring_buf, record_buf)) = state.delta_buffers_opt() else {
            return Ok(None);
        };
        let mut rings = Vec::with_capacity(slots);
        let mut records = Vec::with_capacity(slots);
        for _ in 0..slots {
            rings.push(ctx.allocate(ring_buf.bytes())?);
            records.push(ctx.allocate(record_buf.bytes())?);
        }
        Ok(Some(Self {
            rings,
            records,
            backing: state.backing_generation(),
        }))
    }

    /// Returns destination device ranges for visit `slot` in checkpoint row `row`.
    /// The backing generation this set was sized for (contract 4).
    #[allow(
        dead_code,
        reason = "read beside the state's generation by the lifecycle tests and diagnostics"
    )]
    pub(crate) fn backing_generation(&self) -> u64 {
        self.backing
    }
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
        let ring_off = slot.checked_mul(ring_bytes).ok_or_else(|| {
            EngError::BadRequest("running checkpoint ring offset overflow".to_owned())
        })?;
        let record_off = slot.checked_mul(record_bytes).ok_or_else(|| {
            EngError::BadRequest("running checkpoint record offset overflow".to_owned())
        })?;
        let ring = self
            .rings
            .get(row)
            .ok_or_else(|| {
                EngError::BadRequest(format!(
                    "running checkpoint row {row} exceeds capacity {}",
                    self.rings.len()
                ))
            })?
            .range(ring_off, ring_bytes)?;
        let record = self
            .records
            .get(row)
            .ok_or_else(|| {
                EngError::BadRequest(format!(
                    "running checkpoint row {row} exceeds capacity {}",
                    self.records.len()
                ))
            })?
            .range(record_off, record_bytes)?;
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
                "cannot restore running checkpoint for {kept_rows} kept rows (slots={})",
                self.rings.len()
            )));
        }
        let Some((dst_ring, dst_record)) = state.delta_buffers_opt() else {
            return Ok(());
        };
        let idx = kept_rows - 1;
        let src_ring = &self.rings[idx];
        let src_record = &self.records[idx];
        if src_ring.bytes() != dst_ring.bytes() || src_record.bytes() != dst_record.bytes() {
            return Err(EngError::BadRequest(format!(
                "running checkpoints sized for ring {} / record {} bytes do not fit this state's ring {} / record {} bytes",
                src_ring.bytes(),
                src_record.bytes(),
                dst_ring.bytes(),
                dst_record.bytes()
            )));
        }
        state.lifecycle(StateTransition::Rollback);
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

/// Contract 4 lifecycle transition: what changes the state's content. [`State::lifecycle`] records
/// the kind beside the epoch it advances. Thus a reader can tell which transition produced the
/// current state, not only that one occurred.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum StateTransition {
    /// Rows and running state go back to an earlier checkpoint (`step::keep::put_back`).
    Rewind = 1,
    /// A verification window's discarded rows roll back from a running-state checkpoint.
    Rollback = 2,
    /// Content comes in from a snapshot (a parked session, a copy-on-write fixed import, a
    /// staged or an asynchronous restore).
    Restore = 3,
    /// Every row is dropped (`State::reset_on`).
    Reset = 4,
    /// The running state is dropped and the rows stay (`State::reset_running_on`).
    ResetRunning = 5,
}

impl StateTransition {
    fn from_code(code: u8) -> Option<Self> {
        match code {
            1 => Some(Self::Rewind),
            2 => Some(Self::Rollback),
            3 => Some(Self::Restore),
            4 => Some(Self::Reset),
            5 => Some(Self::ResetRunning),
            _ => None,
        }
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

    #[test]
    fn from_layout_allocates_indexer_keys_and_the_raw_ring_beside_the_planes() {
        let shape = KvRowShape {
            heads_kv: 2,
            head_dim: 128,
        };
        let indexer = QsaIndexerSpec::new(4, 128).unwrap();
        let layout = StepStateLayout::builder(1_024)
            .push_attention(
                AttentionSpec::uniform(KvFormat::F16, shape, None).with_indexer(indexer),
            )
            .push_attention(AttentionSpec::uniform(KvFormat::F16, shape, None))
            .finalize()
            .unwrap();

        let count = Count::default();
        let state = State::from_layout(&count, &layout).unwrap();
        // Two f16 planes per visit, then the pooled keys of the sparse visit (256 blocks of
        // 128 f32) and one raw ring (4 x 128 f32).
        assert_eq!(
            count.total(),
            2 * 2 * 1_024 * 2 * 128 * 2 + 256 * 128 * 4 + 4 * 128 * 4
        );
        assert_eq!(state.visit_spec(0).unwrap().indexer, Some(indexer));
        assert_eq!(state.visit_spec(1).unwrap().indexer, None);
        assert_eq!(state.indexer_ring(0).unwrap(), 0..4 * 128 * 4);
        assert!(state.indexer_key_plane(1).is_err());
        assert!(state.indexer_ring(1).is_err());
        assert_eq!(state.buffers().count(), 6);
    }

    #[test]
    fn from_layout_derived_ring_kv_caps_linear_planes_and_preserves_sliding() {
        let shape = KvRowShape {
            heads_kv: 2,
            head_dim: 128,
        };
        let sw = crate::family::step::layout::SlidingWindow::new(256, 16, 272).unwrap();
        let layout = StepStateLayout::builder(16_384)
            .push_attention(AttentionSpec::uniform(KvFormat::F16, shape, None))
            .push_attention(AttentionSpec::uniform(KvFormat::F16, shape, Some(sw)))
            .finalize()
            .unwrap();
        let count = Count::default();
        let state = State::from_layout_derived_ring_kv(&count, &layout, 1_024).unwrap();
        assert!(state.is_derived_ring());
        assert_eq!(state.rows(), 16_384);
        assert_eq!(count.total(), 2 * (1_024 + 272) * 2 * 128 * 2);
        let lin = state.visit_spec(0).unwrap();
        assert_eq!(lin.physical_rows, 1_024);
        assert_eq!(lin.sliding, None);
        let win = state.visit_spec(1).unwrap();
        assert_eq!(win.physical_rows, 272);
        assert_eq!(win.sliding, Some(sw));
        assert_eq!(
            crate::family::step::layout::visit_kv_bytes_per_position(
                lin.row_shape,
                lin.k_format,
                lin.v_format,
                lin.indexer,
            )
            .unwrap()
                * lin.physical_rows as u64,
            2 * 1_024 * 2 * 128 * 2
        );
    }

    #[test]
    fn from_layout_external_kv_allocates_only_recurrent_and_indexer_metadata() {
        let shape = KvRowShape {
            heads_kv: 2,
            head_dim: 128,
        };
        let indexer = QsaIndexerSpec::new(4, 128).unwrap();
        let layout = StepStateLayout::builder(1_024)
            .recurrent(8, 3 * 512, 16 * 64 * 64)
            .push_attention(
                AttentionSpec::uniform(KvFormat::F16, shape, None).with_indexer(indexer),
            )
            .push_attention(AttentionSpec::single_plane(
                KvFormat::F16,
                KvRowShape {
                    heads_kv: 1,
                    head_dim: 576,
                },
                None,
            ))
            .finalize()
            .unwrap();
        let standalone_bytes = layout.standalone_bytes().unwrap();
        let private_kv_bytes: u64 = layout
            .attention()
            .iter()
            .map(|visit| (visit.k_plane_bytes + visit.v_plane_bytes) as u64)
            .sum();

        let owned_count = Count::default();
        let owned = State::from_layout(&owned_count, &layout).unwrap();
        assert_eq!(owned_count.total(), standalone_bytes);
        assert!(!owned.is_external_kv());

        let external_count = Count::default();
        let external = State::from_layout_external_kv(&external_count, &layout).unwrap();
        assert_eq!(
            external_count.total(),
            standalone_bytes - private_kv_bytes + 16,
            "external backing owns recurrent, raw-ring, indexer-key and guard bytes only"
        );
        assert!(external.is_external_kv());
        assert!(external.key_buffer(0).is_err());
        assert!(external.value_buffer(0).is_err());
        assert!(external.ring_buffer().is_some());
        assert!(external.record_buffer().is_some());
        assert!(external.indexer_key_plane(0).is_ok());
        assert!(external.indexer_ring(0).is_ok());
        assert_eq!(external.visit_spec(0).unwrap().indexer, Some(indexer));
        assert_eq!(external.visit_spec(1).unwrap().v_format, None);
        assert_eq!(
            external.buffers().count(),
            external.running().count() + 1,
            "only the indexer key plane is carried beside the running buffers"
        );
    }

    #[test]
    fn standalone_state_constructors_share_layout_validation() {
        let layout = StepStateLayout::builder(128)
            .attention_uniform(
                1,
                KvFormat::F16,
                KvRowShape {
                    heads_kv: 1,
                    head_dim: 64,
                },
                None,
            )
            .extra_fixed_bytes(8)
            .finalize()
            .unwrap();
        let owned_count = Count::default();
        assert!(State::from_layout(&owned_count, &layout).is_err());
        let external_count = Count::default();
        assert!(State::from_layout_external_kv(&external_count, &layout).is_err());
        assert_eq!(owned_count.total(), 0);
        assert_eq!(external_count.total(), 0);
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
                    window: None,
                    indexer: None,
                },
                VisitSnapshotShape {
                    row_shape: KvRowShape {
                        heads_kv: 2,
                        head_dim: 512,
                    },
                    k_format: KV_INT8_G32,
                    v_format: Some(KvFormat::F16),
                    window: None,
                    indexer: None,
                },
                VisitSnapshotShape {
                    row_shape: KvRowShape {
                        heads_kv: 1,
                        head_dim: 576,
                    },
                    k_format: KvFormat::F16,
                    v_format: None,
                    window: None,
                    indexer: None,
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
    fn bounded_grow_keeps_the_pool_geometry_and_copies_whole_planes() {
        if !crate::kernels::cuda::device_present(
            "bounded_grow_keeps_the_pool_geometry_and_copies_whole_planes",
        ) {
            return;
        }
        let ctx = crate::kernels::cuda::CudaContext::new().expect("cuda ctx");
        let stream = ctx.stream().expect("stream");
        let (kv_heads, head_dim) = (2usize, 64usize);
        let row_shape = KvRowShape {
            heads_kv: kv_heads as u64,
            head_dim: head_dim as u64,
        };
        let (old_rows, new_rows, fed, pool_rows) = (192usize, 384usize, 40usize, 64usize);
        let old_layout = uniform_layout(1, 16, 32, 1, old_rows, row_shape, true);
        let new_layout = uniform_layout(1, 16, 32, 1, new_rows, row_shape, true);
        let state = State::from_layout_bounded_kv(
            &crate::family::step::scratch::Zeroed(crate::family::step::scratch::OnDevice(&ctx)),
            &old_layout,
            pool_rows,
        )
        .expect("bounded alloc");
        assert_eq!(state.bounded_kv_rows(), Some(pool_rows));
        assert_eq!(state.rows(), old_rows);
        let plane = crate::family::step::attend::plane_bytes(pool_rows, kv_heads, head_dim, true);
        assert_eq!(
            state.visit_meta[0].k_scales_offset,
            crate::family::step::attend::plane_scales_offset(pool_rows, kv_heads, head_dim),
            "the plane's scale base is the one a compact slot of the pool computes"
        );
        let cache = state.cache(0).expect("cache");
        assert_eq!(cache.rows, pool_rows);
        assert_eq!(cache.k.bytes(), plane);
        let k_src: Vec<u8> = (0..plane).map(|i| ((i * 13 + 1) & 0xff) as u8).collect();
        cache
            .k
            .write_at_enqueue(&stream, 0, &k_src)
            .expect("write k");

        let grown = state
            .grow_cuda_bounded_kv(&ctx, &stream, &new_layout, fed, pool_rows)
            .expect("bounded grow");
        assert_eq!(grown.rows(), new_rows);
        assert_eq!(grown.bounded_kv_rows(), Some(pool_rows));
        let grown_cache = grown.cache(0).expect("grown cache");
        assert_eq!(grown_cache.rows, pool_rows);
        assert_eq!(grown_cache.k.bytes(), plane);
        stream.synchronize().expect("sync");
        let mut got_k = vec![0u8; plane];
        ctx.download(grown_cache.k, &mut got_k).expect("dl k");
        assert_eq!(got_k, k_src, "the whole physical plane carries over");

        let refused = state.grow_cuda_bounded_kv(&ctx, &stream, &new_layout, fed, pool_rows / 2);
        assert!(
            refused.is_err(),
            "a target of other physical rows is refused"
        );
    }

    /// A part whose cells sit below the pool's rows keeps the pool's physical planes over a dense
    /// prefix, which is the geometry `new_part` builds for it.
    #[cfg(feature = "native-cuda")]
    #[test]
    fn a_part_below_the_pool_rows_holds_the_pool_rows_dense_equivalent() {
        if !crate::kernels::cuda::device_present(
            "a_part_below_the_pool_rows_holds_the_pool_rows_dense_equivalent",
        ) {
            return;
        }
        let ctx = crate::kernels::cuda::CudaContext::new().expect("cuda ctx");
        let (kv_heads, head_dim) = (2usize, 64usize);
        let row_shape = KvRowShape {
            heads_kv: kv_heads as u64,
            head_dim: head_dim as u64,
        };
        let (cells, pool_rows) = (1024usize, 4096usize);
        // `new_part` builds the layout for the larger of the cells and the pool's rows and
        // allocates the state for the pool's rows.
        let layout = uniform_layout(1, 16, 32, 1, cells.max(pool_rows), row_shape, true);
        let state = State::from_layout_bounded_kv(
            &crate::family::step::scratch::Zeroed(crate::family::step::scratch::OnDevice(&ctx)),
            &layout,
            pool_rows,
        )
        .expect("bounded alloc");
        assert_eq!(state.rows(), cells.max(pool_rows));
        assert_eq!(
            state.bounded_kv_rows(),
            None,
            "a part whose physical rows equal its logical rows is dense-equivalent"
        );
        let cache = state.cache(0).expect("cache");
        assert_eq!(cache.rows, pool_rows, "the planes hold the pool's rows");
        assert_eq!(
            cache.k.bytes(),
            crate::family::step::attend::plane_bytes(pool_rows, kv_heads, head_dim, true)
        );
    }

    /// Growing a part that started below the pool's rows keeps the pool's physical planes while
    /// its logical rows rise, which is the geometry `grow_part` builds for the grown target.
    #[cfg(feature = "native-cuda")]
    #[test]
    fn growing_a_part_from_below_the_pool_rows_keeps_the_pool_rows() {
        if !crate::kernels::cuda::device_present(
            "growing_a_part_from_below_the_pool_rows_keeps_the_pool_rows",
        ) {
            return;
        }
        let ctx = crate::kernels::cuda::CudaContext::new().expect("cuda ctx");
        let stream = ctx.stream().expect("stream");
        let (kv_heads, head_dim) = (2usize, 64usize);
        let row_shape = KvRowShape {
            heads_kv: kv_heads as u64,
            head_dim: head_dim as u64,
        };
        let (cells, grown_cells, pool_rows) = (1024usize, 8192usize, 4096usize);
        let old_layout = uniform_layout(1, 16, 32, 1, cells.max(pool_rows), row_shape, true);
        let new_layout = uniform_layout(1, 16, 32, 1, grown_cells.max(pool_rows), row_shape, true);
        let state = State::from_layout_bounded_kv(
            &crate::family::step::scratch::Zeroed(crate::family::step::scratch::OnDevice(&ctx)),
            &old_layout,
            pool_rows,
        )
        .expect("bounded alloc");
        let plane = crate::family::step::attend::plane_bytes(pool_rows, kv_heads, head_dim, true);
        let cache = state.cache(0).expect("cache");
        assert_eq!(cache.k.bytes(), plane);

        let grown = state
            .grow_cuda_bounded_kv(&ctx, &stream, &new_layout, cells, pool_rows)
            .expect("bounded grow");
        assert_eq!(grown.rows(), grown_cells.max(pool_rows));
        assert_eq!(grown.bounded_kv_rows(), Some(pool_rows));
        let grown_cache = grown.cache(0).expect("grown cache");
        assert_eq!(grown_cache.rows, pool_rows);
        assert_eq!(grown_cache.k.bytes(), plane);
    }

    #[cfg(feature = "native-cuda")]
    #[test]
    fn grow_cuda_preserves_q8_and_f16_planes_and_delta_state() {
        if !crate::kernels::cuda::device_present(
            "grow_cuda_preserves_q8_and_f16_planes_and_delta_state",
        ) {
            return;
        }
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

            state.lifecycle(StateTransition::Restore);
            let (epoch, backing) = (state.epoch(), state.backing_generation());
            let grown = state
                .grow_cuda(&ctx, &stream, &new_layout, fed)
                .expect("grow_cuda");
            assert_eq!(grown.epoch(), epoch, "growth keeps the lifecycle epoch");
            assert_eq!(grown.last_transition(), Some(StateTransition::Restore));
            assert_eq!(
                grown.backing_generation(),
                backing + 1,
                "growth records a new backing generation"
            );
            let regrown = grown
                .grow_cuda(
                    &ctx,
                    &stream,
                    &uniform_layout(1, 16, 32, 1, 48, row_shape, q8_kv),
                    fed,
                )
                .expect("second growth");
            assert_eq!(regrown.epoch(), epoch, "a second growth keeps the epoch");
            assert_eq!(regrown.last_transition(), Some(StateTransition::Restore));
            assert_eq!(
                regrown.backing_generation(),
                backing + 2,
                "the backing generation advances monotonically"
            );
            let empty = regrown
                .grow_cuda(
                    &ctx,
                    &stream,
                    &uniform_layout(1, 16, 32, 1, 96, row_shape, q8_kv),
                    0,
                )
                .expect("growth without rows");
            assert_eq!(
                (
                    empty.epoch(),
                    empty.last_transition(),
                    empty.backing_generation()
                ),
                (epoch, Some(StateTransition::Restore), backing + 3),
                "a growth that carries no rows is as transparent as any other"
            );
            let refused = regrown.grow_cuda(
                &ctx,
                &stream,
                &uniform_layout(1, 32, 32, 1, 96, row_shape, q8_kv),
                fed,
            );
            assert!(refused.is_err(), "a layout of another structure is refused");
            assert_eq!(
                (regrown.epoch(), regrown.backing_generation()),
                (epoch, backing + 2),
                "a refused growth leaves the state, epoch and generation as they were"
            );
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
        if !crate::kernels::cuda::device_present(
            "snapshot_cuda_roundtrips_q8_and_f16_across_different_capacities",
        ) {
            return;
        }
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
            imp2.abort(
                &aborted,
                &copy_stream,
                &compute_stream,
                &handoff,
                &mut stage,
            );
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
                .write_at_enqueue(
                    &stream,
                    0,
                    &seeded_bytes(ring_buf.bytes(), case.base_seed + 1),
                )
                .expect("write ring");
            rec_buf
                .write_at_enqueue(
                    &stream,
                    0,
                    &seeded_bytes(rec_buf.bytes(), case.base_seed + 2),
                )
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

    #[cfg(feature = "native-cuda")]
    #[test]
    fn sliding_window_synthetic_all_cases_and_shortening() {
        if !crate::kernels::cuda::device_present(
            "sliding_window_synthetic_all_cases_and_shortening",
        ) {
            return;
        }
        let ctx = crate::kernels::cuda::CudaContext::new().expect("cuda ctx");
        let stream = ctx.stream().expect("stream");
        let mut stage = SnapshotStage::with_chunk_bytes(&ctx, 1_024).expect("stage");

        let shape = KvRowShape {
            heads_kv: 2,
            head_dim: 64,
        };
        let pos_enc = PositionEncoding::rotary(64, 1e6, 1.0, 4_096, [0, 0, 0], Some(1e4));
        let make_layout = |rows: usize,
                           fmt: KvFormat,
                           window: usize,
                           slack: usize,
                           ring_cap: usize,
                           enc: PositionEncoding| {
            let sw = SlidingWindow::new(window, slack, ring_cap).expect("sw");
            StepStateLayout::builder(rows)
                .push_attention(AttentionSpec::uniform(fmt, shape, None))
                .push_attention(AttentionSpec::uniform(fmt, shape, Some(sw)))
                .position_encoding(enc)
                .finalize()
                .expect("layout")
        };

        let tag_code = |pos: usize, head: usize, dim: usize, is_v: bool| -> u8 {
            ((pos
                .wrapping_mul(37)
                .wrapping_add(head.wrapping_mul(13))
                .wrapping_add(dim.wrapping_mul(7))
                .wrapping_add(if is_v { 101 } else { 19 }))
                & 0xff) as u8
        };
        let tag_scale = |pos: usize, head: usize, byte_idx: usize, is_v: bool| -> u8 {
            ((pos
                .wrapping_mul(53)
                .wrapping_add(head.wrapping_mul(29))
                .wrapping_add(byte_idx.wrapping_mul(11))
                .wrapping_add(if is_v { 211 } else { 71 }))
                & 0xff) as u8
        };

        let write_pos_ring = |buf: &mut [u8],
                              phys_rows: usize,
                              so: usize,
                              fmt: KvFormat,
                              pos: usize,
                              cell: usize,
                              is_v: bool| {
            let (hkv, hd) = (shape.heads_kv as usize, shape.head_dim as usize);
            match fmt {
                KvFormat::F16 => {
                    let row_b = hkv * hd * 2;
                    for h in 0..hkv {
                        for d in 0..hd {
                            let off = cell * row_b + (h * hd + d) * 2;
                            buf[off] = tag_code(pos, h, d, is_v);
                            buf[off + 1] = tag_scale(pos, h, d, is_v);
                        }
                    }
                }
                KvFormat::Int8 { .. } => {
                    let srow = (hd / 32) * 2;
                    for h in 0..hkv {
                        let c_off = (h * phys_rows + cell) * hd;
                        for d in 0..hd {
                            buf[c_off + d] = tag_code(pos, h, d, is_v);
                        }
                        let s_off = so + (h * phys_rows + cell) * srow;
                        for b in 0..srow {
                            buf[s_off + b] = tag_scale(pos, h, b, is_v);
                        }
                    }
                }
                _ => unreachable!(),
            }
        };

        let check_pos_ring = |buf: &[u8],
                              phys_rows: usize,
                              so: usize,
                              fmt: KvFormat,
                              pos: usize,
                              cell: usize,
                              is_v: bool| {
            let (hkv, hd) = (shape.heads_kv as usize, shape.head_dim as usize);
            match fmt {
                KvFormat::F16 => {
                    let row_b = hkv * hd * 2;
                    for h in 0..hkv {
                        for d in 0..hd {
                            let off = cell * row_b + (h * hd + d) * 2;
                            assert_eq!(
                                buf[off],
                                tag_code(pos, h, d, is_v),
                                "f16 pos={pos} cell={cell}"
                            );
                            assert_eq!(
                                buf[off + 1],
                                tag_scale(pos, h, d, is_v),
                                "f16 hi pos={pos} cell={cell}"
                            );
                        }
                    }
                }
                KvFormat::Int8 { .. } => {
                    let srow = (hd / 32) * 2;
                    for h in 0..hkv {
                        let c_off = (h * phys_rows + cell) * hd;
                        for d in 0..hd {
                            assert_eq!(
                                buf[c_off + d],
                                tag_code(pos, h, d, is_v),
                                "q8 code pos={pos} cell={cell}"
                            );
                        }
                        let s_off = so + (h * phys_rows + cell) * srow;
                        for b in 0..srow {
                            assert_eq!(
                                buf[s_off + b],
                                tag_scale(pos, h, b, is_v),
                                "q8 scale pos={pos} cell={cell}"
                            );
                        }
                    }
                }
                _ => unreachable!(),
            }
        };

        for fmt in [KV_INT8_G32, KvFormat::F16] {
            let src_layout = make_layout(64, fmt, 8, 4, 12, pos_enc.clone());
            let src = State::from_layout(
                &crate::family::step::scratch::Zeroed(crate::family::step::scratch::OnDevice(&ctx)),
                &src_layout,
            )
            .expect("alloc src");

            // Populate logical positions 0..29 sequentially (wrapping cap=12 more than twice).
            let full_spec = src.visit_spec(0).unwrap();
            let swa_spec = src.visit_spec(1).unwrap();
            for fed in [5usize, 8, 10, 29] {
                let mut fk = vec![0u8; src.key_buffer(0).unwrap().bytes()];
                let mut fv = vec![0u8; src.value_buffer(0).unwrap().unwrap().bytes()];
                let mut sk = vec![0u8; src.key_buffer(1).unwrap().bytes()];
                let mut sv = vec![0u8; src.value_buffer(1).unwrap().unwrap().bytes()];
                for pos in 0..fed {
                    write_pos_ring(
                        &mut fk,
                        full_spec.physical_rows,
                        full_spec.k_scales_offset,
                        fmt,
                        pos,
                        pos,
                        false,
                    );
                    write_pos_ring(
                        &mut fv,
                        full_spec.physical_rows,
                        full_spec.v_scales_offset,
                        fmt,
                        pos,
                        pos,
                        true,
                    );
                    let cell = pos % 12;
                    write_pos_ring(
                        &mut sk,
                        swa_spec.physical_rows,
                        swa_spec.k_scales_offset,
                        fmt,
                        pos,
                        cell,
                        false,
                    );
                    write_pos_ring(
                        &mut sv,
                        swa_spec.physical_rows,
                        swa_spec.v_scales_offset,
                        fmt,
                        pos,
                        cell,
                        true,
                    );
                }
                src.key_buffer(0)
                    .unwrap()
                    .write_at_enqueue(&stream, 0, &fk)
                    .unwrap();
                src.value_buffer(0)
                    .unwrap()
                    .unwrap()
                    .write_at_enqueue(&stream, 0, &fv)
                    .unwrap();
                src.key_buffer(1)
                    .unwrap()
                    .write_at_enqueue(&stream, 0, &sk)
                    .unwrap();
                src.value_buffer(1)
                    .unwrap()
                    .unwrap()
                    .write_at_enqueue(&stream, 0, &sv)
                    .unwrap();
                stream.synchronize().unwrap();

                let sync = src.export_cuda_snapshot(&stream, fed).expect("sync export");
                let staged = src
                    .export_cuda_snapshot_staged(&ctx, &stream, &mut stage, fed)
                    .expect("staged export");
                assert_eq!(sync.buffer(), staged.buffer());
                let want_first = fed.saturating_sub(8);
                assert_eq!(sync.first_stored_rows(), &[0, want_first]);

                // Restore into same ring capacity (12) and two different ring capacities (10, 17).
                for dst_cap in [12usize, 10, 17] {
                    let dst_layout = make_layout(64, fmt, 8, dst_cap - 8, dst_cap, pos_enc.clone());
                    let dst = State::from_layout(
                        &crate::family::step::scratch::Zeroed(
                            crate::family::step::scratch::OnDevice(&ctx),
                        ),
                        &dst_layout,
                    )
                    .expect("alloc dst");
                    dst.import_cuda_snapshot_staged(&ctx, &stream, &mut stage, &staged)
                        .expect("import across ring cap");
                    stream.synchronize().unwrap();

                    // Verify every logical position in [want_first..fed) landed at p % dst_cap.
                    let dst_swa = dst.visit_spec(1).unwrap();
                    let mut got_k = vec![0u8; dst.key_buffer(1).unwrap().bytes()];
                    let mut got_v = vec![0u8; dst.value_buffer(1).unwrap().unwrap().bytes()];
                    ctx.download(dst.key_buffer(1).unwrap(), &mut got_k)
                        .unwrap();
                    ctx.download(dst.value_buffer(1).unwrap().unwrap(), &mut got_v)
                        .unwrap();
                    for pos in want_first..fed {
                        let cell = pos % dst_cap;
                        check_pos_ring(
                            &got_k,
                            dst_swa.physical_rows,
                            dst_swa.k_scales_offset,
                            fmt,
                            pos,
                            cell,
                            false,
                        );
                        check_pos_ring(
                            &got_v,
                            dst_swa.physical_rows,
                            dst_swa.v_scales_offset,
                            fmt,
                            pos,
                            cell,
                            true,
                        );
                    }
                    // Re-exporting from different ring capacity must yield identical canonical bytes.
                    let re = dst.export_cuda_snapshot(&stream, fed).expect("re-export");
                    assert_eq!(
                        re.buffer(),
                        sync.buffer(),
                        "canonical bytes differ for dst_cap={dst_cap}"
                    );
                }
            }

            // Test rollback slack + CheckpointPlan-admitted shortened restore at fed=29.
            let snap_no_rb = src.export_cuda_snapshot(&stream, 29).unwrap();
            let snap_rb3 = src.export_cuda_snapshot_with_slack(&stream, 29, 3).unwrap();
            assert_eq!(snap_rb3.first_stored_rows(), &[0, 18]);

            let dst_layout = make_layout(64, fmt, 8, 5, 13, pos_enc.clone());
            let dst = State::from_layout(
                &crate::family::step::scratch::Zeroed(crate::family::step::scratch::OnDevice(&ctx)),
                &dst_layout,
            )
            .unwrap();
            // Without rollback slack, shortening 29 -> 28 must be refused.
            let epoch_before = dst.epoch();
            assert!(
                dst.import_cuda_snapshot_at(&stream, &snap_no_rb, 28)
                    .is_err()
            );
            assert_eq!(
                dst.epoch(),
                epoch_before,
                "a rejected import does not advance the epoch"
            );
            // With rollback slack 3 (stored 18..29), shortening to 26 (needs 18..26) succeeds!
            dst.import_cuda_snapshot_staged_at(&ctx, &stream, &mut stage, &snap_rb3, 26)
                .expect("shortened restore covered by rollback slack");
            assert_eq!(
                (dst.epoch(), dst.last_transition()),
                (epoch_before + 1, Some(StateTransition::Restore)),
                "a staged restore advances the epoch once"
            );
            stream.synchronize().unwrap();
            let dst_swa = dst.visit_spec(1).unwrap();
            let mut got_k = vec![0u8; dst.key_buffer(1).unwrap().bytes()];
            ctx.download(dst.key_buffer(1).unwrap(), &mut got_k)
                .unwrap();
            for pos in 18..26 {
                check_pos_ring(
                    &got_k,
                    dst_swa.physical_rows,
                    dst_swa.k_scales_offset,
                    fmt,
                    pos,
                    pos % 13,
                    false,
                );
            }
            // Shortening to 25 (needs 17..25, not covered by 18..29) must be refused!
            assert!(dst.import_cuda_snapshot_at(&stream, &snap_rb3, 25).is_err());
            assert_eq!(
                dst.epoch(),
                epoch_before + 1,
                "a rejected import keeps the epoch"
            );

            // Explicit refusals for every incompatible layout dimension:
            let wrong_window = State::from_layout(
                &crate::family::step::scratch::Zeroed(crate::family::step::scratch::OnDevice(&ctx)),
                &make_layout(64, fmt, 6, 4, 10, pos_enc.clone()),
            )
            .unwrap();
            assert!(
                wrong_window
                    .import_cuda_snapshot(&stream, &snap_no_rb)
                    .is_err()
            );

            let other_fmt = if fmt == KV_INT8_G32 {
                KvFormat::F16
            } else {
                KV_INT8_G32
            };
            let wrong_fmt = State::from_layout(
                &crate::family::step::scratch::Zeroed(crate::family::step::scratch::OnDevice(&ctx)),
                &make_layout(64, other_fmt, 8, 4, 12, pos_enc.clone()),
            )
            .unwrap();
            assert!(
                wrong_fmt
                    .import_cuda_snapshot(&stream, &snap_no_rb)
                    .is_err()
            );

            let wrong_pos = State::from_layout(
                &crate::family::step::scratch::Zeroed(crate::family::step::scratch::OnDevice(&ctx)),
                &make_layout(64, fmt, 8, 4, 12, PositionEncoding::Relative),
            )
            .unwrap();
            assert!(
                wrong_pos
                    .import_cuda_snapshot(&stream, &snap_no_rb)
                    .is_err()
            );
        }

        // Recurrent state kind mismatch (DeltaNet vs Mamba) and shortened restore on recurrent state
        // must both be explicitly refused.
        let delta_layout = StepStateLayout::builder(32)
            .recurrent_with_kind(RecurrentKind::DeltaNet, 2, 16, 32)
            .attention_uniform(1, KV_INT8_G32, shape, None)
            .finalize()
            .unwrap();
        let mamba_layout = StepStateLayout::builder(32)
            .recurrent_with_kind(RecurrentKind::Mamba, 2, 16, 32)
            .attention_uniform(1, KV_INT8_G32, shape, None)
            .finalize()
            .unwrap();
        let delta_state = State::from_layout(
            &crate::family::step::scratch::Zeroed(crate::family::step::scratch::OnDevice(&ctx)),
            &delta_layout,
        )
        .unwrap();
        let mamba_state = State::from_layout(
            &crate::family::step::scratch::Zeroed(crate::family::step::scratch::OnDevice(&ctx)),
            &mamba_layout,
        )
        .unwrap();
        let delta_snap = delta_state.export_cuda_snapshot(&stream, 10).unwrap();
        assert!(
            mamba_state
                .import_cuda_snapshot(&stream, &delta_snap)
                .is_err()
        );
        assert!(
            delta_state
                .import_cuda_snapshot_at(&stream, &delta_snap, 9)
                .is_err()
        );
    }

    #[cfg(feature = "native-cuda")]
    #[test]
    fn sliding_window_bolt_e4b_geometry_all_cases() {
        use crate::family::mem::hybrid_kv::spec_snapshot_kv8_bytes;
        use crate::family::recipe::Recipe;
        use crate::family::spec::NEMOTRON_BOLT_E4B;

        if !crate::kernels::cuda::device_present("sliding_window_bolt_e4b_geometry_all_cases") {
            return;
        }
        // Cross-check real checkpoint config.json when BOLT_MODEL_DIR is set.
        if let Ok(dir) = std::env::var("BOLT_MODEL_DIR") {
            let cfg_path = std::path::PathBuf::from(dir).join("config.json");
            if cfg_path.exists() {
                let raw = std::fs::read_to_string(&cfg_path).expect("read bolt config.json");
                let v: serde_json::Value =
                    serde_json::from_str(&raw).expect("parse bolt config.json");
                let tc = v.get("text_config").unwrap_or(&v);
                assert_eq!(
                    tc["sliding_window"].as_u64(),
                    Some(u64::from(NEMOTRON_BOLT_E4B.sliding_window))
                );
                assert_eq!(
                    tc["head_dim"].as_u64(),
                    Some(u64::from(NEMOTRON_BOLT_E4B.head_dim))
                );
                assert_eq!(
                    tc["global_head_dim"].as_u64(),
                    Some(u64::from(NEMOTRON_BOLT_E4B.global_head_dim))
                );
            }
        }

        let ctx = crate::kernels::cuda::CudaContext::new().expect("cuda ctx");
        let stream = ctx.stream().expect("stream");
        let mut stage = SnapshotStage::with_chunk_bytes(&ctx, 1 << 20).expect("stage");

        let recipe = Recipe::from_spec(&NEMOTRON_BOLT_E4B).expect("bolt recipe");
        // Two different ring capacities matching Bolt rows=8 (cap 519) vs rows=64 (cap 575).
        let src_layout =
            StepStateLayout::from_recipe(2_048, &recipe, &NEMOTRON_BOLT_E4B, KV_INT8_G32, 7)
                .expect("bolt src layout");
        let dst_layout =
            StepStateLayout::from_recipe(2_048, &recipe, &NEMOTRON_BOLT_E4B, KV_INT8_G32, 63)
                .expect("bolt dst layout");
        assert_eq!(src_layout.attention()[0].physical_rows, 519);
        assert_eq!(dst_layout.attention()[0].physical_rows, 575);

        let src = State::from_layout(
            &crate::family::step::scratch::Zeroed(crate::family::step::scratch::OnDevice(&ctx)),
            &src_layout,
        )
        .expect("alloc bolt src");
        let dst = State::from_layout(
            &crate::family::step::scratch::Zeroed(crate::family::step::scratch::OnDevice(&ctx)),
            &dst_layout,
        )
        .expect("alloc bolt dst");

        // Seed all 24 physical Bolt layers (4 full head_dim=512 + 20 sliding window=512 head_dim=256).
        for visit in 0..src_layout.attention().len() {
            let k = src.key_buffer(visit).unwrap();
            let v = src.value_buffer(visit).unwrap().unwrap();
            let kb: Vec<u8> = (0..k.bytes())
                .map(|i| ((i.wrapping_mul(13) ^ (visit * 41 + 3)) & 0xff) as u8)
                .collect();
            let vb: Vec<u8> = (0..v.bytes())
                .map(|i| ((i.wrapping_mul(19) ^ (visit * 53 + 7)) & 0xff) as u8)
                .collect();
            k.write_at_enqueue(&stream, 0, &kb).unwrap();
            v.write_at_enqueue(&stream, 0, &vb).unwrap();
        }
        stream.synchronize().unwrap();

        for fed in [100usize, 512, 600, 1_200] {
            let expected_bytes =
                spec_snapshot_kv8_bytes(&NEMOTRON_BOLT_E4B, fed).expect("bolt budget") as usize;
            assert_eq!(src.snapshot_bytes(fed).unwrap(), expected_bytes);
            let sync = src
                .export_cuda_snapshot(&stream, fed)
                .expect("bolt sync export");
            let staged = src
                .export_cuda_snapshot_staged(&ctx, &stream, &mut stage, fed)
                .expect("bolt staged export");
            assert_eq!(sync.payload_bytes() as usize, expected_bytes);
            assert_eq!(
                sync.buffer(),
                staged.buffer(),
                "bolt sync != staged at fed={fed}"
            );
            assert_eq!(sync.first_stored_row(0), Some(fed.saturating_sub(512)));
            assert_eq!(sync.first_stored_row(5), Some(0));

            // Cross-ring-capacity restore (519 -> 575) and canonical re-export parity.
            dst.import_cuda_snapshot_staged(&ctx, &stream, &mut stage, &staged)
                .expect("bolt import into cap=575");
            let re = dst
                .export_cuda_snapshot(&stream, fed)
                .expect("bolt re-export");
            assert_eq!(
                re.buffer(),
                sync.buffer(),
                "bolt cross-cap roundtrip mismatch at fed={fed}"
            );
        }
    }

    #[cfg(feature = "native-cuda")]
    #[test]
    #[ignore = "requires BOLT_Q8_FILE and a CUDA card; run with --ignored --nocapture --test-threads=1"]
    fn sliding_window_bolt_e4b_32_token_logits_same_and_different_ring_capacity() {
        use crate::family::cell_pool::CELL_GRANULE;
        use crate::family::gemma::gemma4::resident::bolt::{Bolt, BoltSeq};
        use crate::family::kv_ring::KvRing;
        use crate::family::mem::hybrid_kv::spec_snapshot_kv8_bytes;
        use crate::family::recipe::Recipe;
        use crate::family::spec::NEMOTRON_BOLT_E4B;

        let path = std::path::PathBuf::from(
            std::env::var("BOLT_Q8_FILE").expect("BOLT_Q8_FILE must point to Bolt GGUF"),
        );
        assert!(
            path.exists(),
            "missing Bolt checkpoint at {}",
            path.display()
        );

        let mut model =
            crate::family::gemma::gemma4::resident::bolt::load(&path).expect("load Bolt E4B");
        let recipe = Recipe::from_spec(&NEMOTRON_BOLT_E4B).expect("bolt recipe");
        let cells = 2 * CELL_GRANULE;
        let src_rows_slack = 7usize; // ring = 512 + 8 - 1 = 519
        let dst_rows_slack = 63usize; // ring = 512 + 64 - 1 = 575
        let src_ring = KvRing::sliding(
            NEMOTRON_BOLT_E4B.sliding_window as usize,
            src_rows_slack + 1,
        );
        let dst_ring = KvRing::sliding(
            NEMOTRON_BOLT_E4B.sliding_window as usize,
            dst_rows_slack + 1,
        );

        let src_layout = StepStateLayout::from_recipe(
            cells,
            &recipe,
            &NEMOTRON_BOLT_E4B,
            KV_INT8_G32,
            src_rows_slack,
        )
        .expect("src layout");
        let dst_layout = StepStateLayout::from_recipe(
            cells,
            &recipe,
            &NEMOTRON_BOLT_E4B,
            KV_INT8_G32,
            dst_rows_slack,
        )
        .expect("dst layout");
        let src_state = State::from_layout(
            &crate::family::step::scratch::Zeroed(crate::family::step::scratch::OnDevice(
                &model.ctx,
            )),
            &src_layout,
        )
        .expect("src state");
        let same_state = State::from_layout(
            &crate::family::step::scratch::Zeroed(crate::family::step::scratch::OnDevice(
                &model.ctx,
            )),
            &src_layout,
        )
        .expect("same state");
        let diff_state = State::from_layout(
            &crate::family::step::scratch::Zeroed(crate::family::step::scratch::OnDevice(
                &model.ctx,
            )),
            &dst_layout,
        )
        .expect("diff state");
        let mut stage = SnapshotStage::new(&model.ctx).expect("stage");

        let copy_bolt_to_state = |model: &Bolt, seq: &BoltSeq, st: &State| {
            let mut slot = 0usize;
            for kv in seq.kv.iter().flatten() {
                let spec = st.visit_spec(slot).expect("spec");
                let k = st.key_buffer(slot).expect("k");
                let v = st.value_buffer(slot).expect("v").expect("has v");
                model
                    .ctx
                    .copy_device(
                        &model.stream,
                        kv.k_codes.range(0, kv.k_codes.bytes()).unwrap(),
                        k.range(0, kv.k_codes.bytes()).unwrap(),
                    )
                    .unwrap();
                model
                    .ctx
                    .copy_device(
                        &model.stream,
                        kv.k_scales.range(0, kv.k_scales.bytes()).unwrap(),
                        k.range(spec.k_scales_offset, kv.k_scales.bytes()).unwrap(),
                    )
                    .unwrap();
                model
                    .ctx
                    .copy_device(
                        &model.stream,
                        kv.v_codes.range(0, kv.v_codes.bytes()).unwrap(),
                        v.range(0, kv.v_codes.bytes()).unwrap(),
                    )
                    .unwrap();
                model
                    .ctx
                    .copy_device(
                        &model.stream,
                        kv.v_scales.range(0, kv.v_scales.bytes()).unwrap(),
                        v.range(spec.v_scales_offset, kv.v_scales.bytes()).unwrap(),
                    )
                    .unwrap();
                slot += 1;
            }
            assert_eq!(slot, 24);
        };

        let copy_state_to_bolt = |model: &Bolt, st: &State, seq: &BoltSeq| {
            let mut slot = 0usize;
            for kv in seq.kv.iter().flatten() {
                let spec = st.visit_spec(slot).expect("spec");
                let k = st.key_buffer(slot).expect("k");
                let v = st.value_buffer(slot).expect("v").expect("has v");
                model
                    .ctx
                    .copy_device(
                        &model.stream,
                        k.range(0, kv.k_codes.bytes()).unwrap(),
                        kv.k_codes.range(0, kv.k_codes.bytes()).unwrap(),
                    )
                    .unwrap();
                model
                    .ctx
                    .copy_device(
                        &model.stream,
                        k.range(spec.k_scales_offset, kv.k_scales.bytes()).unwrap(),
                        kv.k_scales.range(0, kv.k_scales.bytes()).unwrap(),
                    )
                    .unwrap();
                model
                    .ctx
                    .copy_device(
                        &model.stream,
                        v.range(0, kv.v_codes.bytes()).unwrap(),
                        kv.v_codes.range(0, kv.v_codes.bytes()).unwrap(),
                    )
                    .unwrap();
                model
                    .ctx
                    .copy_device(
                        &model.stream,
                        v.range(spec.v_scales_offset, kv.v_scales.bytes()).unwrap(),
                        kv.v_scales.range(0, kv.v_scales.bytes()).unwrap(),
                    )
                    .unwrap();
                slot += 1;
            }
            assert_eq!(slot, 24);
        };

        let argmax = |logits: &[f32]| -> usize {
            logits
                .iter()
                .enumerate()
                .max_by(|(_, a), (_, b)| a.total_cmp(b))
                .map(|(i, _)| i)
                .unwrap()
        };

        let total = 1_200usize;
        let tokens: Vec<u32> = (0..total).map(|p| 2 + (p as u32 * 29) % 9_000).collect();

        model.local_ring = src_ring;
        let source = model.new_seq_cells(cells).expect("source");
        let target_same = model.new_seq_cells(cells).expect("target_same");
        model.local_ring = dst_ring;
        let target_diff = model.new_seq_cells(cells).expect("target_diff");

        let mut snapshots = Vec::new();
        for pos in 0..total {
            model
                .prefill_batch(&source, &tokens[pos..=pos], pos, false)
                .expect("feed source");
            let fed = pos + 1;
            if [100usize, 512, 600, 1_200].contains(&fed) {
                copy_bolt_to_state(&model, &source, &src_state);
                let sync = src_state
                    .export_cuda_snapshot(&model.stream, fed)
                    .expect("sync export");
                let staged = src_state
                    .export_cuda_snapshot_staged(&model.ctx, &model.stream, &mut stage, fed)
                    .expect("staged export");
                assert_eq!(sync.buffer(), staged.buffer());
                assert_eq!(
                    Some(sync.payload_bytes()),
                    spec_snapshot_kv8_bytes(&NEMOTRON_BOLT_E4B, fed),
                    "bolt snapshot bytes mismatch at fed={fed}"
                );
                snapshots.push((fed, staged));
            }
        }

        let mut global_max_diff = 0.0f32;
        for (fed, snap) in &snapshots {
            model.local_ring = src_ring;
            let probe = model.new_seq_cells(cells).expect("probe");
            for pos in 0..*fed {
                model
                    .prefill_batch(&probe, &tokens[pos..=pos], pos, false)
                    .expect("feed probe");
            }
            same_state
                .import_cuda_snapshot_staged(&model.ctx, &model.stream, &mut stage, snap)
                .expect("import same cap");
            copy_state_to_bolt(&model, &same_state, &target_same);

            diff_state
                .import_cuda_snapshot_staged(&model.ctx, &model.stream, &mut stage, snap)
                .expect("import diff cap");
            copy_state_to_bolt(&model, &diff_state, &target_diff);
            model.stream.synchronize().expect("sync copies");

            let mut case_max_diff = 0.0f32;
            let mut cur_tok = 5u32;
            for step in 0..32usize {
                model
                    .decode(&probe, cur_tok, fed + step)
                    .expect("probe decode");
                let ref_logits = model.capped_logits().expect("probe logits");
                let ref_bits: Vec<u32> = ref_logits.iter().map(|v| v.to_bits()).collect();
                let ref_top = argmax(&ref_logits);

                model
                    .decode(&target_same, cur_tok, fed + step)
                    .expect("same decode");
                let same_logits = model.capped_logits().expect("same logits");
                let same_bits: Vec<u32> = same_logits.iter().map(|v| v.to_bits()).collect();
                assert_eq!(
                    same_bits, ref_bits,
                    "same-capacity logits must be bit-identical at fed={fed} step={step}"
                );

                model
                    .decode(&target_diff, cur_tok, fed + step)
                    .expect("diff decode");
                let diff_logits = model.capped_logits().expect("diff logits");
                let diff_top = argmax(&diff_logits);
                assert_eq!(
                    diff_top, ref_top,
                    "different-capacity greedy token differed at fed={fed} step={step}"
                );
                for (&a, &b) in ref_logits.iter().zip(&diff_logits) {
                    let d = (a - b).abs();
                    if d > case_max_diff {
                        case_max_diff = d;
                    }
                }
                cur_tok = ref_top as u32;
            }
            if case_max_diff > global_max_diff {
                global_max_diff = case_max_diff;
            }
            println!(
                "BOLT_WINDOW_32TOK fed={fed} first_row={} same_cap=519_BIT_EXACT diff_cap=575_GREEDY_EXACT max_logit_diff={case_max_diff:.6e}",
                snap.first_stored_row(0).unwrap()
            );
        }
        println!("BOLT_WINDOW_32TOK_OVERALL max_logit_diff={global_max_diff:.6e}");
    }

    #[cfg(feature = "native-cuda")]
    #[test]
    #[ignore = "requires CUDA device via fifi-gpu-run"]
    fn step_state_snapshot_grow_and_import_preserve_and_enforce_kv_transforms() {
        use crate::family::kv_format::{
            KvBasis, KvSignPolicy, KvSinkPolicy, KvStoredRepr, KvTransformMeta,
        };
        use crate::family::step::layout::{AttentionSpec, KV_INT8_G32};
        use crate::family::step::scratch::{OnDevice, Zeroed};
        use crate::kernels::cuda::device_gate::{device_present, record_device_test_passed};

        const NAME: &str = "step_state_snapshot_grow_and_import_preserve_and_enforce_kv_transforms";
        if !device_present(NAME) {
            return;
        }
        let ctx = crate::kernels::cuda::CudaContext::new().expect("cuda ctx");
        let stream = ctx.stream().expect("stream");
        let row_shape = KvRowShape {
            heads_kv: 2,
            head_dim: 256,
        };
        let make_layout = |rows: usize, tx: KvTransformMeta| {
            StepStateLayout::builder(rows)
                .recurrent_with_kind(RecurrentKind::DeltaNet, 1, 256, 512)
                .push_attention(
                    AttentionSpec::uniform(KV_INT8_G32, row_shape, None).with_transform(tx),
                )
                .push_attention(
                    AttentionSpec::uniform(
                        KV_INT8_G32,
                        row_shape,
                        Some(SlidingWindow::new(8, 4, 12).unwrap()),
                    )
                    .with_transform(tx),
                )
                .position_encoding(PositionEncoding::Relative)
                .finalize()
                .unwrap()
        };

        let tx_rot = KvTransformMeta::FWHT_Q8_D256;
        let layout_rot = make_layout(16, tx_rot);
        let state_rot =
            State::from_layout(&Zeroed(OnDevice(&ctx)), &layout_rot).expect("alloc rot");

        // Verify snapshot_shape and snapshot_shape_with_slack preserve configured visit_transforms.
        assert_eq!(
            state_rot.snapshot_shape().visit_transforms,
            vec![tx_rot, tx_rot]
        );
        assert_eq!(
            state_rot
                .snapshot_shape_with_slack(3)
                .expect("slack shape")
                .visit_transforms,
            vec![tx_rot, tx_rot]
        );

        let snap = state_rot.export_cuda_snapshot(&stream, 6).expect("export");
        assert_eq!(snap.shape().visit_transforms, vec![tx_rot, tx_rot]);

        // Positive grow and import under matching transform.
        let layout_grown = make_layout(32, tx_rot);
        let grown = state_rot
            .grow_cuda(&ctx, &stream, &layout_grown, 6)
            .expect("matching grow");
        assert_eq!(
            grown.snapshot_shape().visit_transforms,
            vec![tx_rot, tx_rot]
        );

        let dst_match =
            State::from_layout(&Zeroed(OnDevice(&ctx)), &layout_rot).expect("dst match");
        dst_match
            .import_cuda_snapshot(&stream, &snap)
            .expect("matching import");
        assert_eq!(
            dst_match.export_cuda_snapshot(&stream, 6).unwrap().buffer(),
            snap.buffer()
        );

        // Negative grow and negative import across every transform axis.
        for bad_tx in [
            KvTransformMeta::NONE,
            KvTransformMeta {
                basis: KvBasis::SylvesterFwht256,
                sign: KvSignPolicy::SplitMix64LayerV1 { salt: 0xfeed },
                sink: KvSinkPolicy::None,
                repr: KvStoredRepr::Native,
            },
            KvTransformMeta::RESEARCH_Q4_SYM_DH256,
            KvTransformMeta::RESEARCH_Q4_SYM_DH256_SINK4,
        ] {
            let bad_layout = make_layout(32, bad_tx);
            assert!(
                state_rot.grow_cuda(&ctx, &stream, &bad_layout, 6).is_err(),
                "grow_cuda must refuse transform mismatch for {}",
                bad_tx.tag()
            );
            let bad_small = make_layout(16, bad_tx);
            let bad_dst = State::from_layout(&Zeroed(OnDevice(&ctx)), &bad_small).unwrap();
            assert!(
                bad_dst.import_cuda_snapshot(&stream, &snap).is_err(),
                "import_cuda_snapshot must refuse transform mismatch for {}",
                bad_tx.tag()
            );
        }
        record_device_test_passed(NAME);
    }
    #[cfg(feature = "native-cuda")]
    fn small_layout(rows: usize) -> StepStateLayout {
        uniform_layout(
            1,
            16,
            32,
            1,
            rows,
            KvRowShape {
                heads_kv: 2,
                head_dim: 64,
            },
            false,
        )
    }

    #[cfg(feature = "native-cuda")]
    #[test]
    fn every_restore_path_advances_the_epoch_once_and_names_itself() {
        if !crate::kernels::cuda::device_present(
            "every_restore_path_advances_the_epoch_once_and_names_itself",
        ) {
            return;
        }
        let ctx = crate::kernels::cuda::CudaContext::new().expect("cuda ctx");
        let stream = ctx.stream().expect("stream");
        let zeroed =
            crate::family::step::scratch::Zeroed(crate::family::step::scratch::OnDevice(&ctx));
        let src = State::from_layout(&zeroed, &small_layout(32)).expect("source");
        let dst = State::from_layout(&zeroed, &small_layout(64)).expect("destination");
        assert_eq!(
            (dst.epoch(), dst.last_transition(), dst.backing_generation()),
            (0, None, 0),
            "a new step starts untouched"
        );
        let snap = src.export_cuda_snapshot(&stream, 24).expect("export");
        assert!(
            dst.import_cuda_snapshot_at(&stream, &snap, snap.fed + 1)
                .is_err(),
            "a target past the snapshot's rows is rejected before anything is written"
        );
        assert_eq!(dst.epoch(), 0, "a rejected import keeps the epoch");
        dst.import_cuda_snapshot_at(&stream, &snap, 24)
            .expect("plain restore");
        assert_eq!(
            (dst.epoch(), dst.last_transition()),
            (1, Some(StateTransition::Restore))
        );
        let running: usize = dst.running().map(|buffer| buffer.bytes()).sum();
        let fixed = vec![0u8; running];
        dst.import_cuda_fixed_from(&stream, &fixed)
            .expect("fixed import");
        assert_eq!(
            (dst.epoch(), dst.last_transition()),
            (2, Some(StateTransition::Restore))
        );
        dst.begin_cuda_snapshot_import_async(&snap)
            .expect("async import begins");
        assert_eq!(
            (dst.epoch(), dst.last_transition()),
            (3, Some(StateTransition::Restore))
        );
        assert_eq!(
            dst.backing_generation(),
            0,
            "restores write the same buffers: no backing change"
        );
        dst.reset_on::<super::super::rows::Cuda>(&stream)
            .expect("reset");
        assert_eq!(
            (dst.epoch(), dst.last_transition()),
            (4, Some(StateTransition::Reset))
        );
        dst.reset_running_on::<super::super::rows::Cuda>(&stream)
            .expect("reset running");
        assert_eq!(
            (dst.epoch(), dst.last_transition()),
            (5, Some(StateTransition::ResetRunning))
        );
        stream.synchronize().expect("sync");
    }

    #[cfg(feature = "native-cuda")]
    #[test]
    fn a_delta_checkpoint_restore_advances_the_epoch_and_a_rejected_one_does_not() {
        if !crate::kernels::cuda::device_present(
            "a_delta_checkpoint_restore_advances_the_epoch_and_a_rejected_one_does_not",
        ) {
            return;
        }
        let ctx = crate::kernels::cuda::CudaContext::new().expect("cuda ctx");
        let stream = ctx.stream().expect("stream");
        let state = State::from_layout(
            &crate::family::step::scratch::Zeroed(crate::family::step::scratch::OnDevice(&ctx)),
            &small_layout(16),
        )
        .expect("state");
        let checkpoints = RunningCheckpoints::allocate(&ctx, &state, 8)
            .expect("allocate")
            .expect("the layout carries delta buffers");
        assert!(
            checkpoints.restore(&ctx, &stream, &state, 0).is_err(),
            "zero kept rows is rejected"
        );
        assert_eq!(state.epoch(), 0, "a rejected rollback keeps the epoch");
        checkpoints
            .restore(&ctx, &stream, &state, 3)
            .expect("rollback");
        assert_eq!(
            (state.epoch(), state.last_transition()),
            (1, Some(StateTransition::Rollback))
        );
        stream.synchronize().expect("sync");
    }

    #[cfg(feature = "native-cuda")]
    #[test]
    fn a_delta_checkpoint_set_of_another_backing_is_refused_without_advancing_the_epoch() {
        if !crate::kernels::cuda::device_present(
            "a_delta_checkpoint_set_of_another_backing_is_refused_without_advancing_the_epoch",
        ) {
            return;
        }
        let ctx = crate::kernels::cuda::CudaContext::new().expect("cuda ctx");
        let stream = ctx.stream().expect("stream");
        let zeroed =
            crate::family::step::scratch::Zeroed(crate::family::step::scratch::OnDevice(&ctx));
        let state = State::from_layout(&zeroed, &small_layout(16)).expect("state");
        let checkpoints = RunningCheckpoints::allocate(&ctx, &state, 8)
            .expect("allocate")
            .expect("the layout carries delta buffers");
        assert_eq!(checkpoints.backing_generation(), state.backing_generation());
        let other = State::from_layout(
            &zeroed,
            &uniform_layout(
                1,
                32,
                32,
                1,
                16,
                KvRowShape {
                    heads_kv: 2,
                    head_dim: 64,
                },
                false,
            ),
        )
        .expect("a state with other delta buffers");
        assert!(
            checkpoints.restore(&ctx, &stream, &other, 3).is_err(),
            "a set sized for another backing is refused"
        );
        assert_eq!(
            (other.epoch(), other.last_transition()),
            (0, None),
            "a refused rollback touches neither the state nor the epoch"
        );
        let grown = state
            .grow_cuda(&ctx, &stream, &small_layout(64), 12)
            .expect("growth");
        assert_eq!(
            grown.backing_generation(),
            checkpoints.backing_generation() + 1
        );
        checkpoints
            .restore(&ctx, &stream, &grown, 3)
            .expect("capacity growth keeps the delta buffers: the set is still valid");
        assert_eq!(
            (grown.epoch(), grown.last_transition()),
            (state.epoch() + 1, Some(StateTransition::Rollback))
        );
        stream.synchronize().expect("sync");
    }

    #[cfg(feature = "native-cuda")]
    #[test]
    fn running_checkpoints_allocate_and_restore_mamba_state() {
        if !crate::kernels::cuda::device_present(
            "running_checkpoints_allocate_and_restore_mamba_state",
        ) {
            return;
        }
        let ctx = crate::kernels::cuda::CudaContext::new().expect("cuda ctx");
        let stream = ctx.stream().expect("stream");
        let zeroed =
            crate::family::step::scratch::Zeroed(crate::family::step::scratch::OnDevice(&ctx));
        let layout = StepStateLayout::builder(16)
            .recurrent_with_kind(RecurrentKind::Mamba, 2, 16, 32)
            .attention_uniform(
                1,
                KvFormat::F16,
                KvRowShape {
                    heads_kv: 2,
                    head_dim: 64,
                },
                None,
            )
            .finalize()
            .expect("mamba layout");
        let state = State::from_layout(&zeroed, &layout).expect("mamba state");
        let ckpts = RunningCheckpoints::allocate(&ctx, &state, 4)
            .expect("allocate")
            .expect("mamba state allocates running checkpoints");
        let (ring_buf, rec_buf) = state.delta_buffers_opt().expect("mamba buffers");
        let ring_seed: Vec<u8> = (0..ring_buf.bytes())
            .map(|i| (i as u8).wrapping_add(3))
            .collect();
        let rec_seed: Vec<u8> = (0..rec_buf.bytes())
            .map(|i| (i as u8).wrapping_add(11))
            .collect();
        ring_buf
            .write_at(&stream, 0, &ring_seed)
            .expect("seed ring");
        rec_buf.write_at(&stream, 0, &rec_seed).expect("seed rec");
        let (ckpt_ring, ckpt_rec) = ckpts
            .ranges_for(1, 0, ring_buf.bytes(), rec_buf.bytes())
            .expect("ranges");
        ctx.copy_device_pinned(
            &stream,
            ring_buf.range(0, ring_buf.bytes()).expect("src r"),
            ckpt_ring,
        )
        .expect("copy ring");
        ctx.copy_device_pinned(
            &stream,
            rec_buf.range(0, rec_buf.bytes()).expect("src s"),
            ckpt_rec,
        )
        .expect("copy rec");
        let ring_dirty = vec![0xAAu8; ring_buf.bytes()];
        let rec_dirty = vec![0x55u8; rec_buf.bytes()];
        ring_buf
            .write_at(&stream, 0, &ring_dirty)
            .expect("dirty ring");
        rec_buf.write_at(&stream, 0, &rec_dirty).expect("dirty rec");
        ckpts
            .restore(&ctx, &stream, &state, 2)
            .expect("restore slot 1");
        let mut ring_out = vec![0u8; ring_buf.bytes()];
        let mut rec_out = vec![0u8; rec_buf.bytes()];
        ring_buf
            .read_at(&stream, 0, &mut ring_out)
            .expect("read ring");
        rec_buf.read_at(&stream, 0, &mut rec_out).expect("read rec");
        stream.synchronize().expect("sync");
        assert_eq!(ring_out, ring_seed);
        assert_eq!(rec_out, rec_seed);
        assert_eq!(state.last_transition(), Some(StateTransition::Rollback));
    }

    #[cfg(feature = "native-cuda")]
    #[test]
    fn running_checkpoints_returns_none_when_qsa_raw_rings_present() {
        if !crate::kernels::cuda::device_present(
            "running_checkpoints_returns_none_when_qsa_raw_rings_present",
        ) {
            return;
        }
        let ctx = crate::kernels::cuda::CudaContext::new().expect("cuda ctx");
        let zeroed =
            crate::family::step::scratch::Zeroed(crate::family::step::scratch::OnDevice(&ctx));
        let indexer = QsaIndexerSpec::new(4, 128).expect("indexer");
        assert!(indexer.raw_ring_bytes().expect("raw ring bytes") > 0);
        let layout = StepStateLayout::builder(64)
            .recurrent_with_kind(RecurrentKind::DeltaNet, 2, 16, 32)
            .push_attention(
                AttentionSpec::uniform(
                    KvFormat::F16,
                    KvRowShape {
                        heads_kv: 2,
                        head_dim: 64,
                    },
                    None,
                )
                .with_indexer(indexer),
            )
            .finalize()
            .expect("qsa layout");
        let state = State::from_layout(&zeroed, &layout).expect("qsa state");
        assert!(state.raw_rings_opt().is_some());
        assert!(
            RunningCheckpoints::allocate(&ctx, &state, 4)
                .expect("allocate")
                .is_none(),
            "states carrying QSA raw_rings must decline RunningCheckpoints fail-closed"
        );
        // Zero slots, Mamba + QSA raw_rings, pure attention and Conv decline; DeltaProduct allocates.
        let mamba_plain = State::from_layout(
            &zeroed,
            &StepStateLayout::builder(16)
                .recurrent_with_kind(RecurrentKind::Mamba, 1, 16, 32)
                .attention_uniform(
                    1,
                    KvFormat::F16,
                    KvRowShape {
                        heads_kv: 2,
                        head_dim: 64,
                    },
                    None,
                )
                .finalize()
                .expect("mamba plain"),
        )
        .expect("mamba plain state");
        assert!(
            RunningCheckpoints::allocate(&ctx, &mamba_plain, 0)
                .expect("slots=0")
                .is_none()
        );
        let mamba_qsa = State::from_layout(
            &zeroed,
            &StepStateLayout::builder(64)
                .recurrent_with_kind(RecurrentKind::Mamba, 2, 16, 32)
                .push_attention(
                    AttentionSpec::uniform(
                        KvFormat::F16,
                        KvRowShape {
                            heads_kv: 2,
                            head_dim: 64,
                        },
                        None,
                    )
                    .with_indexer(indexer),
                )
                .finalize()
                .expect("mamba qsa"),
        )
        .expect("mamba qsa state");
        assert!(
            RunningCheckpoints::allocate(&ctx, &mamba_qsa, 4)
                .expect("mamba qsa")
                .is_none()
        );
        let pure_attn = State::from_layout(
            &zeroed,
            &StepStateLayout::builder(16)
                .attention_uniform(
                    1,
                    KvFormat::F16,
                    KvRowShape {
                        heads_kv: 2,
                        head_dim: 64,
                    },
                    None,
                )
                .finalize()
                .expect("pure attn"),
        )
        .expect("pure attn state");
        assert!(
            RunningCheckpoints::allocate(&ctx, &pure_attn, 4)
                .expect("pure attn")
                .is_none()
        );
        // Conv has no per-row writer: it declines like the cases above.
        let conv = State::from_layout(
            &zeroed,
            &StepStateLayout::builder(16)
                .recurrent_with_kind(RecurrentKind::Conv, 1, 16, 32)
                .attention_uniform(
                    1,
                    KvFormat::F16,
                    KvRowShape {
                        heads_kv: 2,
                        head_dim: 64,
                    },
                    None,
                )
                .finalize()
                .expect("Conv"),
        )
        .expect("Conv state");
        assert!(
            RunningCheckpoints::allocate(&ctx, &conv, 4)
                .expect("Conv alloc")
                .is_none(),
            "Conv must decline RunningCheckpoints fail-closed"
        );
    }

    /// DeltaProduct's Householder walk snapshots `ring` and `record` after each row
    /// (`delta::mix_householder`). The kind allocates like DeltaNet.
    #[cfg(feature = "native-cuda")]
    #[test]
    fn running_checkpoints_allocates_for_delta_product() {
        if !crate::kernels::cuda::device_present("running_checkpoints_allocates_for_delta_product")
        {
            return;
        }
        let ctx = crate::kernels::cuda::CudaContext::new().expect("cuda ctx");
        let zeroed =
            crate::family::step::scratch::Zeroed(crate::family::step::scratch::OnDevice(&ctx));
        let gdp = State::from_layout(
            &zeroed,
            &StepStateLayout::builder(16)
                .recurrent_with_kind(RecurrentKind::DeltaProduct, 1, 16, 32)
                .attention_uniform(
                    1,
                    KvFormat::F16,
                    KvRowShape {
                        heads_kv: 2,
                        head_dim: 64,
                    },
                    None,
                )
                .finalize()
                .expect("DeltaProduct"),
        )
        .expect("DeltaProduct state");
        let checkpoints = RunningCheckpoints::allocate(&ctx, &gdp, 4).expect("DeltaProduct alloc");
        assert!(
            checkpoints.is_some(),
            "DeltaProduct allocates per-row checkpoints for its Householder writer"
        );
    }

    #[cfg(feature = "native-cuda")]
    #[test]
    fn replacing_the_attend_cache_advances_the_backing_generation_and_keeps_the_epoch() {
        if !crate::kernels::cuda::device_present(
            "replacing_the_attend_cache_advances_the_backing_generation_and_keeps_the_epoch",
        ) {
            return;
        }
        use crate::family::step::scratch::Alloc as _;
        let ctx = crate::kernels::cuda::CudaContext::new().expect("cuda ctx");
        let stream = ctx.stream().expect("stream");
        let zeroed =
            crate::family::step::scratch::Zeroed(crate::family::step::scratch::OnDevice(&ctx));
        let mut state = State::from_layout(&zeroed, &small_layout(16)).expect("state");
        let (epoch, backing) = (state.epoch(), state.backing_generation());
        let (shape, k_format, v_format) = {
            let meta = &state.visit_meta[0];
            (
                meta.row_shape,
                meta.k_format,
                meta.v_format.expect("value plane"),
            )
        };
        let planes = |rows: usize| {
            let (_, k) = standalone_plane_layout(k_format, shape, rows).expect("key layout");
            let (_, v) = standalone_plane_layout(v_format, shape, rows).expect("value layout");
            (
                zeroed.zeroed(k).expect("key plane"),
                zeroed.zeroed(v).expect("value plane"),
            )
        };
        let (short_key, short_value) = planes(16);
        assert!(
            state
                .replace_attend_cache(0, short_key, short_value, 32)
                .is_err(),
            "a plane of another size is refused"
        );
        assert_eq!(
            state.backing_generation(),
            backing,
            "a refused replacement keeps the backing"
        );
        for _ in 0..2 {
            let (k, v) = planes(32);
            state.replace_attend_cache(0, k, v, 32).expect("replace");
        }
        assert_eq!(
            (state.epoch(), state.last_transition()),
            (epoch, None),
            "a replacement is not a lifecycle transition"
        );
        assert_eq!(
            state.backing_generation(),
            backing + 2,
            "each replacement records the next backing"
        );
        let mut policy =
            crate::family::step::replay::GraphBudgetPolicy::<(usize, u64)>::with_bytes_per_node(
                100 * 1024,
                4096,
            )
            .expect("policy");
        // The policy starts at generation 0; a graph owner keys it on the state's backing.
        assert_eq!(
            policy
                .invalidate_if_key_changed(state.backing_generation())
                .len(),
            0
        );
        let _ = policy.admit((0, state.backing_generation()), 5);
        assert!(
            policy
                .invalidate_if_key_changed(state.backing_generation())
                .is_empty(),
            "the same backing keeps the captured graphs"
        );
        let (k, v) = planes(32);
        state.replace_attend_cache(0, k, v, 32).expect("replace");
        assert_eq!(
            policy.invalidate_if_key_changed(state.backing_generation()),
            vec![(0, backing + 2)],
            "a graph owner keyed on the backing generation drops what it captured before"
        );
        assert_eq!(state.backing_generation(), backing + 3);
        stream.synchronize().expect("sync");
    }

    #[cfg(feature = "native-cuda")]
    #[test]
    fn a_stale_async_import_fails_closed_and_a_cancelled_one_leaves_the_state_alone() {
        if !crate::kernels::cuda::device_present(
            "a_stale_async_import_fails_closed_and_a_cancelled_one_leaves_the_state_alone",
        ) {
            return;
        }
        use crate::family::step::scratch::Alloc as _;
        let ctx = crate::kernels::cuda::CudaContext::new().expect("cuda ctx");
        let stream = ctx.stream().expect("stream");
        let copy = ctx.stream().expect("copy stream");
        let mut stage = SnapshotStage::new(&ctx).expect("stage");
        let zeroed =
            crate::family::step::scratch::Zeroed(crate::family::step::scratch::OnDevice(&ctx));
        let src = State::from_layout(&zeroed, &small_layout(32)).expect("source");
        let mut dst = State::from_layout(&zeroed, &small_layout(64)).expect("destination");
        let ring_bytes: Vec<u8> = (0..64).map(|i| ((i * 7 + 3) & 0xff) as u8).collect();
        src.delta_buffers()
            .expect("source delta")
            .0
            .write_at_enqueue(&stream, 0, &ring_bytes)
            .expect("seed the source ring");
        stream.synchronize().expect("sync");
        let snap = src.export_cuda_snapshot(&stream, 24).expect("export");
        let ring_of = |state: &State| {
            let ring = state.delta_buffers().expect("delta buffers").0;
            let mut got = vec![0u8; ring.bytes()];
            ctx.download(ring, &mut got).expect("download");
            got
        };
        assert!(ring_of(&dst).iter().all(|&b| b == 0), "a new state is zero");

        // A capacity growth between begin and step: the import is refused and writes nothing.
        let mut import = dst.begin_cuda_snapshot_import_async(&snap).expect("begin");
        let grown = dst
            .grow_cuda(&ctx, &stream, &small_layout(96), 24)
            .expect("growth");
        let refused = import.step(&grown, &ctx, &copy, &mut stage, 8, true);
        assert!(
            matches!(refused, Err(EngError::BadRequest(_))),
            "an import planned for the previous backing fails closed: {refused:?}"
        );
        assert!(
            ring_of(&grown).iter().all(|&b| b == 0),
            "the refused step wrote nothing into the new backing"
        );
        assert_eq!(
            (
                grown.epoch(),
                grown.last_transition(),
                grown.backing_generation()
            ),
            (1, Some(StateTransition::Restore), 1),
            "begin recorded the restore once; the refusal recorded nothing more"
        );

        // An attend-cache replacement between begin and step, in place.
        let mut again = dst
            .begin_cuda_snapshot_import_async(&snap)
            .expect("begin again");
        let (shape, k_format, v_format) = {
            let meta = &dst.visit_meta[0];
            (
                meta.row_shape,
                meta.k_format,
                meta.v_format.expect("value plane"),
            )
        };
        let (_, k_bytes) = standalone_plane_layout(k_format, shape, 32).expect("key layout");
        let (_, v_bytes) = standalone_plane_layout(v_format, shape, 32).expect("value layout");
        dst.replace_attend_cache(
            0,
            zeroed.zeroed(k_bytes).expect("key plane"),
            zeroed.zeroed(v_bytes).expect("value plane"),
            32,
        )
        .expect("replace");
        let refused = again.step(&dst, &ctx, &copy, &mut stage, 8, true);
        assert!(
            matches!(refused, Err(EngError::BadRequest(_))),
            "an import planned for the replaced planes fails closed: {refused:?}"
        );
        assert!(
            ring_of(&dst).iter().all(|&b| b == 0),
            "the refused step wrote nothing into the replaced state"
        );
        assert_eq!(
            (dst.epoch(), dst.last_transition(), dst.backing_generation()),
            (2, Some(StateTransition::Restore), 1)
        );

        // An import begun after the replacement runs to completion on the same stage.
        let mut fresh = dst
            .begin_cuda_snapshot_import_async(&snap)
            .expect("fresh begin");
        while !fresh
            .step(&dst, &ctx, &copy, &mut stage, 8, true)
            .expect("fresh import")
        {}
        assert!(
            ring_of(&dst).iter().any(|&b| b != 0),
            "the fresh import landed"
        );
        assert_eq!(dst.epoch(), 3, "exactly one restore");

        // Cancelling = dropping an import that has not finished. The caller fences behind the
        // copy stream before it touches the state again, and nothing else is asked of it: the
        // staging slot the dropped import left in flight is reclaimed by the next import's own
        // step, from the buffer's record, once the event recorded behind that chunk completes.
        let mut cancelled = grown
            .begin_cuda_snapshot_import_async(&snap)
            .expect("begin to cancel");
        let _ = cancelled
            .step(&grown, &ctx, &copy, &mut stage, 1, false)
            .expect("one step");
        drop(cancelled);
        copy.synchronize().expect("the caller's fence");
        assert_eq!(grown.epoch(), 2, "cancelling records nothing more");
        let mut after = grown
            .begin_cuda_snapshot_import_async(&snap)
            .expect("begin after cancel");
        while !after
            .step(&grown, &ctx, &copy, &mut stage, 8, true)
            .expect("import after cancel")
        {}
        assert!(
            ring_of(&grown).iter().any(|&b| b != 0),
            "the import after cancel landed"
        );
        assert_eq!(grown.epoch(), 3);
    }

    #[cfg(feature = "native-cuda")]
    #[test]
    fn packed_kv_stale_async_import_backing_replacement_and_cancel_fail_closed() {
        if !crate::kernels::cuda::device_present(
            "packed_kv_stale_async_import_backing_replacement_and_cancel_fail_closed",
        ) {
            return;
        }
        use crate::family::kv_format::{KvFormat, KvTransformMeta};
        use crate::family::step::layout::{AttentionSpec, standalone_plane_subregions};
        use crate::family::step::scratch::Alloc as _;

        let ctx = crate::kernels::cuda::CudaContext::new().expect("cuda ctx");
        let stream = ctx.stream().expect("stream");
        let copy = ctx.stream().expect("copy stream");
        let mut stage = SnapshotStage::new(&ctx).expect("stage");
        let zeroed =
            crate::family::step::scratch::Zeroed(crate::family::step::scratch::OnDevice(&ctx));

        let row_shape = KvRowShape {
            heads_kv: 2,
            head_dim: 256,
        };
        let packed_layout = |fmt: KvFormat, tx: KvTransformMeta, rows: usize| {
            let mut spec = AttentionSpec::uniform(fmt, row_shape, None);
            spec.transform = tx;
            StepStateLayout::builder(rows)
                .recurrent(1, 16, 32)
                .push_attention(spec)
                .finalize()
                .expect("packed layout")
        };

        for (label, fmt, tx) in [
            (
                "int4_g32_dh_s4",
                KvFormat::INT4_G32,
                KvTransformMeta::FWHT_D256_SINK4_F16,
            ),
            (
                "int6_g32_dh",
                KvFormat::INT6_G32,
                KvTransformMeta::FWHT_Q8_D256,
            ),
        ] {
            let src_layout = packed_layout(fmt, tx, 32);
            let dst_layout = packed_layout(fmt, tx, 64);
            let grown_layout = packed_layout(fmt, tx, 96);
            let src = State::from_layout(&zeroed, &src_layout).expect("packed src");
            let mut dst = State::from_layout(&zeroed, &dst_layout).expect("packed dst");

            // Seed distinct non-zero bytes in lo, optional hi, scales, optional sink, and delta.
            let sub_src = standalone_plane_subregions(fmt, tx, row_shape, 32).expect("sub src");
            let mut k_seed = vec![0u8; sub_src.total_bytes];
            for (i, b) in k_seed.iter_mut().enumerate() {
                *b = ((i.wrapping_mul(13).wrapping_add(7)) & 0xff) as u8 | 1;
            }
            let mut v_seed = vec![0u8; sub_src.total_bytes];
            for (i, b) in v_seed.iter_mut().enumerate() {
                *b = ((i.wrapping_mul(17).wrapping_add(11)) & 0xff) as u8 | 1;
            }
            let cache = src.cache(0).expect("src cache");
            cache
                .k
                .write_at_enqueue(&stream, 0, &k_seed)
                .expect("seed src k");
            cache
                .v
                .write_at_enqueue(&stream, 0, &v_seed)
                .expect("seed src v");
            let ring_seed: Vec<u8> = (0..64).map(|i| ((i * 5 + 9) & 0xff) as u8 | 1).collect();
            src.delta_buffers()
                .expect("src delta")
                .0
                .write_at_enqueue(&stream, 0, &ring_seed)
                .expect("seed src delta");
            stream.synchronize().expect("sync seed");

            let snap = src
                .export_cuda_snapshot(&stream, 24)
                .expect("export packed");

            // 1. Stale async import after grow_cuda fails closed with zero mutation.
            let mut imp_grow = dst
                .begin_cuda_snapshot_import_async(&snap)
                .expect("begin before grow");
            let grown = dst
                .grow_cuda(&ctx, &stream, &grown_layout, 24)
                .expect("grow packed");
            assert_eq!(grown.backing_generation(), dst.backing_generation() + 1);
            let refused = imp_grow.step(&grown, &ctx, &copy, &mut stage, 8, true);
            assert!(
                matches!(refused, Err(EngError::BadRequest(_))),
                "{label}: stale packed async import after grow must fail closed: {refused:?}"
            );

            // 2. Wrong-size replace_attend_cache fails without advancing backing_generation;
            //    valid packed replacement advances backing_generation and invalidates in-flight import.
            let sub_wrong = standalone_plane_subregions(fmt, tx, row_shape, 32).expect("sub wrong");
            let sub_dst = standalone_plane_subregions(fmt, tx, row_shape, 64).expect("sub dst");
            let bg_before = dst.backing_generation();
            assert!(
                dst.replace_attend_cache(
                    0,
                    zeroed.zeroed(sub_wrong.total_bytes).expect("wrong k"),
                    zeroed.zeroed(sub_wrong.total_bytes).expect("wrong v"),
                    64,
                )
                .is_err(),
                "{label}: wrong-size packed attend replacement must fail"
            );
            assert_eq!(dst.backing_generation(), bg_before);

            let mut imp_rep = dst
                .begin_cuda_snapshot_import_async(&snap)
                .expect("begin before replace");
            dst.replace_attend_cache(
                0,
                zeroed.zeroed(sub_dst.total_bytes).expect("new k"),
                zeroed.zeroed(sub_dst.total_bytes).expect("new v"),
                64,
            )
            .expect("replace packed attend");
            assert_eq!(dst.backing_generation(), bg_before + 1);
            let refused_rep = imp_rep.step(&dst, &ctx, &copy, &mut stage, 8, true);
            assert!(
                matches!(refused_rep, Err(EngError::BadRequest(_))),
                "{label}: stale packed async import after replace must fail closed: {refused_rep:?}"
            );

            // 3. Cancellation mid-transfer followed by copy-stream fence allows a fresh async
            //    import to reclaim staging and land exact lo/hi/scales/sink bytes.
            let mut cancelled = dst
                .begin_cuda_snapshot_import_async(&snap)
                .expect("begin cancel");
            let _ = cancelled
                .step(&dst, &ctx, &copy, &mut stage, 1, false)
                .expect("one chunk");
            drop(cancelled);
            copy.synchronize().expect("fence after cancel");

            let mut fresh = dst
                .begin_cuda_snapshot_import_async(&snap)
                .expect("begin fresh");
            while !fresh
                .step(&dst, &ctx, &copy, &mut stage, 8, true)
                .expect("fresh packed import")
            {}
            copy.synchronize().expect("sync fresh");

            let reexported = dst
                .export_cuda_snapshot(&stream, 24)
                .expect("reexport packed");
            assert_eq!(
                reexported.data.as_slice(),
                snap.data.as_slice(),
                "{label}: packed async import after cancel must match source snapshot bit-for-bit"
            );

            // 4. Cross-format isolation: importing this packed snapshot into a different format fails closed.
            let other_fmt = if fmt == KvFormat::INT4_G32 {
                KvFormat::INT6_G32
            } else {
                KvFormat::INT4_G32
            };
            let other_tx = if fmt == KvFormat::INT4_G32 {
                KvTransformMeta::FWHT_Q8_D256
            } else {
                KvTransformMeta::FWHT_D256_SINK4_F16
            };
            let other = State::from_layout(&zeroed, &packed_layout(other_fmt, other_tx, 64))
                .expect("other");
            assert!(
                other.begin_cuda_snapshot_import_async(&snap).is_err(),
                "{label}: cross-format packed snapshot import must fail closed"
            );
            assert_eq!(other.epoch(), 0);
        }
    }

    #[cfg(feature = "native-cuda")]
    #[test]
    fn c2_vmm_f16_state_elastic_grow_shrink_parity_r2c_and_ledger() {
        if !crate::kernels::cuda::device_present(
            "c2_vmm_f16_state_elastic_grow_shrink_parity_r2c_and_ledger",
        ) {
            return;
        }
        use std::sync::Arc;

        use crate::family::mem::resource_ledger::{
            PhysicalMemoryDomain, ResourceCategory, ResourceLedger, ResourceOwnerKind,
        };
        use crate::family::step::layout::StepStateLayout;
        use crate::kernels::cuda::CudaContext;
        use crate::kernels::vmm_core::{
            VmmFallbackDecision, VmmFallbackReason, VmmRefusalReason, VmmSwitchConfig,
            is_vmm_cancelled,
        };

        let ctx = CudaContext::new().expect("cuda context");
        let caps = ctx.probe_vmm();
        if !caps.supported {
            return;
        }
        let stream = ctx.stream().expect("stream");
        // The replay's warm transition uploads the shared IQ lookup tables lazily and keeps
        // them for the context's lifetime. The teardown check below compares live device bytes
        // with this baseline, so the tables must be resident before the baseline is sampled.
        ctx.ensure_iq_expert_tables()
            .expect("IQ lookup tables resident before the baseline");
        let live_start = crate::kernels::cuda::live_device_bytes();

        let make_layout = |rows: usize| {
            let row_shape = KvRowShape {
                heads_kv: 2,
                head_dim: 256,
            };
            StepStateLayout::builder(rows)
                .attention_uniform(2, KvFormat::F16, row_shape, None)
                .finalize()
                .expect("f16 layout")
        };

        // 1. Default-off switch falls back cleanly to conventional F16 State.
        let ledger_off = Arc::new(ResourceLedger::discrete(4u64 << 30, 0));
        let owner_off = ledger_off.register_owner(ResourceOwnerKind::ProgressiveKv, "c2_f16_off");
        let hooks_off = ledger_off.vmm_hooks(
            owner_off,
            PhysicalMemoryDomain::DiscreteDevice,
            ResourceCategory::GlobalKv,
        );
        let (st_off, dec_off) = State::from_layout_vmm_f16(
            &ctx,
            hooks_off,
            &make_layout(256),
            4096,
            VmmSwitchConfig::disabled(),
            1,
        )
        .expect("fallback f16");
        assert!(!st_off.is_vmm_f16());
        assert_eq!(
            dec_off,
            VmmFallbackDecision::UseConventional {
                reason: VmmFallbackReason::CapabilityRefused(VmmRefusalReason::SwitchDisabled),
            }
        );
        drop(st_off);

        // 2. Elastic VMM F16 State: zero-copy grow 256 -> 2048 -> 8192 and shrink 8192 -> 512.
        // 1 row of F16 (2 heads * 256 dim * 2 B) = 1024 B/plane; 2048 rows = 2 MiB = 1 VMM chunk!
        let ledger = Arc::new(ResourceLedger::discrete(4u64 << 30, 0));
        let owner = ledger.register_owner(ResourceOwnerKind::ProgressiveKv, "c2_f16_vmm");
        let hooks = ledger.vmm_hooks(
            owner,
            PhysicalMemoryDomain::DiscreteDevice,
            ResourceCategory::GlobalKv,
        );
        let switch_on = VmmSwitchConfig::explicit_enabled();
        let (mut vmm_st, dec_on) =
            State::from_layout_vmm_f16(&ctx, hooks, &make_layout(256), 8192, switch_on, 1)
                .expect("vmm f16 state");
        assert!(dec_on.is_vmm());
        assert!(vmm_st.is_vmm_f16());
        assert_eq!(vmm_st.epoch(), 0);
        assert_eq!(vmm_st.backing_generation(), 0);

        let conv_st = State::from_layout(
            &super::super::scratch::Zeroed(super::super::scratch::OnDevice(&ctx)),
            &make_layout(256),
        )
        .expect("conv f16");

        // Write identical non-zero pattern into first `fed = 200` rows of both VMM and Conv states.
        let fed = 200usize;
        let row_bytes = 2 * 256 * 2;
        let pattern: Vec<u8> = (0..(fed * row_bytes))
            .map(|i| ((i.wrapping_mul(37) ^ (i >> 5)) & 0xff) as u8)
            .collect();
        for slot in 0..2 {
            vmm_st.keys[slot].write_at(&stream, 0, &pattern).unwrap();
            vmm_st.values[slot]
                .as_ref()
                .unwrap()
                .write_at(&stream, 0, &pattern)
                .unwrap();
            conv_st.keys[slot].write_at(&stream, 0, &pattern).unwrap();
            conv_st.values[slot]
                .as_ref()
                .unwrap()
                .write_at(&stream, 0, &pattern)
                .unwrap();
        }

        // Export direct + staged snapshots BEFORE growth and verify exact parity vs conventional.
        let mut stage = SnapshotStage::new(&ctx).expect("stage");
        let snap_conv = conv_st.export_cuda_snapshot(&stream, fed).unwrap();
        let snap_vmm_direct = vmm_st.export_cuda_snapshot(&stream, fed).unwrap();
        let snap_vmm_staged = vmm_st
            .export_cuda_snapshot_staged(&ctx, &stream, &mut stage, fed)
            .unwrap();
        assert_eq!(snap_vmm_direct.buffer(), snap_conv.buffer());
        assert_eq!(snap_vmm_staged.buffer(), snap_conv.buffer());

        // Start an R2c async snapshot import BEFORE resize; resize must advance backing_generation
        // (preserving epoch) and cause the stale import to fail closed cleanly!
        let mut stale_imp = vmm_st
            .begin_cuda_snapshot_import_async(&snap_conv)
            .expect("begin async import");
        let epoch_before_grow = vmm_st.epoch();
        let copy_stream = ctx.stream().expect("copy stream");

        // Pre-cancelled resize leaves state and physical bytes completely unchanged.
        let cancel_err = vmm_st
            .resize_vmm_f16(8192, fed, 1, &|| true)
            .expect_err("pre-cancelled resize must fail");
        assert!(is_vmm_cancelled(&cancel_err));
        assert_eq!(vmm_st.rows(), 256);

        // Zero-copy grow 256 -> 8192 rows (maps 3 more 2 MiB chunks per plane * 4 planes = +24 MiB).
        let grow_rep = vmm_st
            .resize_vmm_f16(8192, fed, 1, &|| false)
            .expect("vmm f16 grow");
        assert_eq!(vmm_st.rows(), 8192);
        assert_eq!(
            vmm_st.epoch(),
            epoch_before_grow,
            "R2c Contract 4: VMM grow must preserve lifecycle epoch"
        );
        assert_eq!(vmm_st.backing_generation(), 1);
        assert_eq!(grow_rep.avoided_copy_bytes, (fed * row_bytes * 4) as u64);
        assert_eq!(
            vmm_st.vmm_f16_avoided_copy_bytes(),
            grow_rep.avoided_copy_bytes
        );
        assert!(grow_rep.new_physical_bytes > grow_rep.old_physical_bytes);

        // Stale R2c async import begun before grow MUST fail closed!
        assert!(matches!(
            stale_imp.step(&vmm_st, &ctx, &copy_stream, &mut stage, 4, true),
            Err(EngError::BadRequest(_))
        ));
        drop(stale_imp);

        // Compare bit-exact parity of grown VMM state vs conventional `grow_cuda`!
        let conv_grown = conv_st
            .grow_cuda(&ctx, &stream, &make_layout(8192), fed)
            .expect("conv grow_cuda");
        let snap_after_grow = vmm_st.export_cuda_snapshot(&stream, fed).unwrap();
        let snap_conv_grown = conv_grown.export_cuda_snapshot(&stream, fed).unwrap();
        assert_eq!(snap_after_grow.buffer(), snap_conv_grown.buffer());

        // B3 regression: an active VMM backing lease MUST cause contraction to fail BEFORE mutating
        // logical rows or backing_generation, leaving subsequent contraction/growth cleanly usable.
        let gen_before_refused = vmm_st.backing_generation();
        {
            let k0 = vmm_st.key_buffer(0).expect("k0");
            let k0_vmm = k0.vmm().expect("k0 vmm");
            let hold_lease = k0_vmm
                .acquire_lease(0..row_bytes * fed, k0_vmm.backing_generation())
                .expect("hold lease");
            assert!(
                vmm_st.resize_vmm_f16(512, fed, 1, &|| false).is_err(),
                "B3: contraction must fail while a VMM backing lease is active"
            );
            assert_eq!(
                vmm_st.rows(),
                8192,
                "B3: refused contraction must preserve logical rows"
            );
            assert_eq!(
                vmm_st.backing_generation(),
                gen_before_refused,
                "B3: refused contraction must not advance backing_generation"
            );
            drop(hold_lease);
        }

        // B2 regression: PingPongStaging save (`read_into_chunked`) and async restore
        // (`write_device_chunked_async` + `write_contiguous_blocks_async`) MUST work on VMM F16
        // State buffers and arm VMM completion fences before returning.
        {
            let mut pp = crate::family::session_park::PingPongStaging::new(&ctx, 64 * 1024)
                .expect("ping pong staging");
            let cancel_off = std::sync::atomic::AtomicBool::new(false);
            let k0 = vmm_st.key_buffer(0).expect("k0");
            let probe_bytes = row_bytes * fed;
            let mut saved = vec![0u8; probe_bytes];
            assert!(
                pp.read_into_chunked(&ctx, &stream, k0, 0, &mut saved, &cancel_off)
                    .expect("B2: read_into_chunked on VMM F16 plane")
            );
            // Overwrite with mutated bytes via `write_device_chunked_async` and verify fence armed.
            let mutated: Vec<u8> = saved.iter().map(|b| b ^ 0x5Au8).collect();
            pp.write_device_chunked_async(&ctx, &stream, k0, 0, &mutated)
                .expect("B2: write_device_chunked_async on VMM F16 plane");
            assert!(
                k0.vmm().expect("k0 vmm").pending_fence_count() > 0,
                "B2: write_device_chunked_async must attach a VMM completion fence"
            );
            pp.drain_all(&stream).expect("drain mutated");
            let mut check_mut = vec![0u8; probe_bytes];
            assert!(
                pp.read_into_chunked(&ctx, &stream, k0, 0, &mut check_mut, &cancel_off)
                    .expect("read mutated")
            );
            assert_eq!(check_mut, mutated);
            // Restore original bytes via `write_contiguous_blocks_async` and verify exact parity.
            let blk = row_bytes * 8;
            let slices: Vec<&[u8]> = saved.chunks_exact(blk).collect();
            assert_eq!(slices.len() * blk, probe_bytes);
            pp.write_contiguous_blocks_async(&ctx, &stream, k0, 0, blk, &slices)
                .expect("B2: write_contiguous_blocks_async on VMM F16 plane");
            assert!(
                k0.vmm().expect("k0 vmm").pending_fence_count() > 0,
                "B2: write_contiguous_blocks_async must attach a VMM completion fence"
            );
            pp.drain_all(&stream).expect("drain restored");
            let mut check_orig = vec![0u8; probe_bytes];
            assert!(
                pp.read_into_chunked(&ctx, &stream, k0, 0, &mut check_orig, &cancel_off)
                    .expect("read restored")
            );
            assert_eq!(check_orig, saved);
        }

        // B1 regression: on the CUDA Graph capture+first-launch transition (`Warm -> Recorded`),
        // `now_recorded == true` MUST arm a VMM reader fence immediately (not only on replay).
        {
            let mut replay = super::super::replay::Replay::<usize>::default();
            let k0 = vmm_st.key_buffer(0).expect("k0");
            let k0_vmm = k0.vmm().expect("k0 vmm");
            // Step 1 (`Cold -> Warm`): warm launch.
            let _ = replay
                .run(&ctx, &stream, || {
                    let l =
                        k0_vmm.acquire_lease(0..row_bytes * fed, k0_vmm.backing_generation())?;
                    k0_vmm.record_lease_fence_if_not_capturing(&ctx, &l, &stream)?;
                    Ok(0usize)
                })
                .expect("warm");
            assert!(!replay.recorded());
            stream.synchronize().unwrap();
            // Step 2 (`Warm -> Recorded`): captures and immediately launches on hardware.
            let was_recorded = replay.recorded();
            let _ = replay
                .run(&ctx, &stream, || {
                    let l =
                        k0_vmm.acquire_lease(0..row_bytes * fed, k0_vmm.backing_generation())?;
                    // Inside capture window, `record_lease_fence_if_not_capturing` returns Ok(None).
                    let fenced = k0_vmm.record_lease_fence_if_not_capturing(&ctx, &l, &stream)?;
                    assert!(fenced.is_none());
                    Ok(0usize)
                })
                .expect("capture+first-launch");
            let now_recorded = replay.recorded();
            assert!(!was_recorded && now_recorded);
            if now_recorded {
                vmm_st
                    .record_vmm_f16_graph_replay_fences(&ctx, &stream)
                    .expect("B1: post-capture-launch VMM fence");
            }
            assert!(
                k0_vmm.pending_fence_count() > 0,
                "B1: VMM stream fence MUST be armed immediately after Warm -> Recorded capture+launch"
            );
            stream.synchronize().unwrap();
        }

        // Bidirectional physical tail contraction 8192 -> 512 rows reclaims physical VRAM while
        // preserving `0..fed` and `epoch()`, advancing `backing_generation()` to 2!
        let shrink_rep = vmm_st
            .resize_vmm_f16(512, fed, 1, &|| false)
            .expect("vmm f16 shrink");
        assert_eq!(vmm_st.rows(), 512);
        assert_eq!(vmm_st.epoch(), epoch_before_grow);
        assert_eq!(vmm_st.backing_generation(), 2);
        assert!(
            shrink_rep.new_physical_bytes < shrink_rep.old_physical_bytes,
            "shrink 8192->512 must release physical tail chunks"
        );
        let snap_after_shrink = vmm_st.export_cuda_snapshot(&stream, fed).unwrap();
        assert_eq!(snap_after_shrink.buffer(), snap_conv.buffer());

        // Fresh staged import after shrink succeeds cleanly.
        vmm_st
            .import_cuda_snapshot_staged(&ctx, &stream, &mut stage, &snap_conv)
            .expect("staged import into VMM f16");
        let snap_reimported = vmm_st.export_cuda_snapshot(&stream, fed).unwrap();
        assert_eq!(snap_reimported.buffer(), snap_conv.buffer());

        // Verify ResourceLedger GlobalKv backed_bytes matches exact physical device bytes.
        let (phys_kv, _, _) = vmm_st.category_backed_bytes();
        assert_eq!(
            ledger
                .snapshot()
                .category(
                    PhysicalMemoryDomain::DiscreteDevice,
                    ResourceCategory::GlobalKv
                )
                .backed_bytes,
            phys_kv
        );

        drop(stage);
        drop(copy_stream);
        drop(conv_grown);
        drop(conv_st);
        drop(vmm_st);
        stream.synchronize().unwrap();
        assert_eq!(crate::kernels::cuda::live_device_bytes(), live_start);
        assert_eq!(
            ledger
                .snapshot()
                .category(
                    PhysicalMemoryDomain::DiscreteDevice,
                    ResourceCategory::GlobalKv
                )
                .backed_bytes,
            0
        );
    }

    #[cfg(all(feature = "native-metal", target_os = "macos", target_arch = "aarch64"))]
    #[test]
    fn metal_grow_preserves_recurrent_sliding_and_linear_planes() {
        use crate::family::kv_format::{KvFormat, KvRowShape};
        use crate::family::step::layout::{
            AttentionSpec, KV_INT8_G32, RecurrentKind, SlidingWindow, StepStateLayout,
        };
        use crate::family::step::scratch::{OnMetal, Zeroed};
        use crate::kernels::metal::{MetalContext, MetalFrame};

        let ctx = MetalContext::new().expect("MetalContext");
        let mut frame = MetalFrame::new(ctx.frame());
        let row_shape = KvRowShape {
            heads_kv: 2,
            head_dim: 64,
        };
        let sliding = SlidingWindow::new(8, 2, 10).expect("sliding");
        let make_layout = |rows: usize, linear_fmt: KvFormat| {
            StepStateLayout::builder(rows)
                .recurrent_with_kind(RecurrentKind::DeltaNet, 2, 16, 32)
                .push_attention(AttentionSpec::asymmetric(
                    KvFormat::F16,
                    KvFormat::F16,
                    row_shape,
                    Some(sliding),
                ))
                .push_attention(AttentionSpec::asymmetric(
                    linear_fmt, linear_fmt, row_shape, None,
                ))
                .finalize()
                .expect("layout")
        };
        let old_layout = make_layout(16, KV_INT8_G32);
        let new_layout = make_layout(32, KV_INT8_G32);
        let bad_layout = make_layout(32, KvFormat::F16);
        let fed = 6usize;

        let src = State::from_layout(&Zeroed(OnMetal(&ctx)), &old_layout).expect("src state");
        let fill = |buf: &crate::kernels::metal::DeviceBuffer, seed: u8| {
            let bytes: Vec<u8> = (0..buf.bytes())
                .map(|i| seed.wrapping_add((i * 13 + 7) as u8))
                .collect();
            buf.write(0, &bytes).expect("write seed");
            bytes
        };
        let ring_src = fill(src.ring.as_ref().expect("ring"), 11);
        let record_src = fill(src.record.as_ref().expect("record"), 23);
        let swa_k_src = fill(&src.keys[0], 37);
        let swa_v_src = fill(src.values[0].as_ref().expect("swa v"), 41);
        let lin_k_src = fill(&src.keys[1], 53);
        let lin_v_src = fill(src.values[1].as_ref().expect("lin v"), 67);

        let epoch_before = src.epoch();
        let backing_before = src.backing_generation();
        assert!(
            src.grow_metal(&ctx, &mut frame, &bad_layout, fed).is_err(),
            "mismatched format must fail before returning grown state"
        );
        let grown = src
            .grow_metal(&ctx, &mut frame, &new_layout, fed)
            .expect("grow_metal");

        assert_eq!(grown.rows(), 32);
        assert_eq!(grown.epoch(), epoch_before);
        assert_eq!(grown.backing_generation(), backing_before + 1);
        assert_eq!(
            grown
                .ring
                .as_ref()
                .expect("grown ring")
                .read(0, ring_src.len())
                .expect("read ring"),
            ring_src
        );
        assert_eq!(
            grown
                .record
                .as_ref()
                .expect("grown record")
                .read(0, record_src.len())
                .expect("read record"),
            record_src
        );
        assert_eq!(
            grown.keys[0].read(0, swa_k_src.len()).expect("read swa k"),
            swa_k_src
        );
        assert_eq!(
            grown.values[0]
                .as_ref()
                .expect("grown swa v")
                .read(0, swa_v_src.len())
                .expect("read swa v"),
            swa_v_src
        );

        let row_bytes = usize::try_from(
            KV_INT8_G32
                .plane_position_bytes(row_shape)
                .expect("row bytes"),
        )
        .expect("usize");
        let keep = fed * row_bytes;
        let grown_k = grown.keys[1]
            .read(0, grown.keys[1].bytes())
            .expect("read grown lin k");
        let grown_v = grown.values[1]
            .as_ref()
            .expect("grown lin v")
            .read(0, grown.values[1].as_ref().expect("grown lin v").bytes())
            .expect("read grown lin v");
        assert_eq!(&grown_k[..keep], &lin_k_src[..keep]);
        assert_eq!(&grown_v[..keep], &lin_v_src[..keep]);
        assert!(grown_k[keep..].iter().all(|&b| b == 0));
        assert!(grown_v[keep..].iter().all(|&b| b == 0));
    }
}
