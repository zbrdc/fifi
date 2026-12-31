//! Shared state layout descriptors, checkpoint interval planning, content checksums and disk
//! slab layouts for models running on `family::step`.
//!
//! Pure host arithmetic with no device types. Host builds and CUDA builds validate the same byte
//! offsets, 32-bit index bounds, and sliding-window ring capacities. They also validate the same
//! recurrent checkpoint cadence and disk-tier object spans.

use sha2::{Digest, Sha256};

use crate::EngError;
use crate::family::kv_disk::{ObjectRole, Run, SlabLayout};
use crate::family::kv_format::{
    KvFormat, KvPlaneLayout, KvRowShape, KvSinkSidecarLayout, KvTransformMeta,
};
#[cfg(test)]
use crate::family::recipe::Recipe;
use crate::family::session::Kept;
use crate::family::spec::{AttentionKind, FamilySpec};

/// Default byte alignment for slab regions (matches CUDA device allocation alignment).
pub(crate) const STATE_ALIGN: usize = 256;

/// Byte alignment of the scale sub-plane inside a standalone quantized K/V plane buffer.
pub(crate) const PLANE_SCALES_ALIGN: usize = 16;

/// Packed 8-bit KV storage with one 2-byte fp16 scale per 32-element group.
pub(crate) const KV_INT8_G32: KvFormat = KvFormat::Int8 {
    group: 32,
    scale_bytes: 2,
};

/// Sentinel byte written into destination buffers before a poison-fill round-trip test. Any
/// unwritten or stale byte causes checksum and equality validation to fail.
pub(crate) const POISON_BYTE: u8 = 0xA5;

/// Fixed-state object role name for exporting recurrent buffers into [`SlabLayout`].
pub(crate) const FIXED_STATE_KIND: &str = "deltanet";

/// Recurrent mixer kind carried by a [`StepStateLayout`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum RecurrentKind {
    /// Gated DeltaNet with a short causal convolution ring (`"convolution"`) and per-head
    /// recurrent state matrix (`"deltanet"`).
    DeltaNet,
    /// Gated DeltaProduct recurrent mixer with a short causal convolution ring (`"convolution"`)
    /// and per-head Householder recurrent state matrix (`"deltaproduct"`).
    DeltaProduct,
    /// State-space mixer (e.g. Mamba-2) with a short causal convolution ring (`"convolution"`)
    /// and state-space matrix (`"mamba"`).
    Mamba,
    /// Convolution-only fixed state (e.g. per-visit short causal convolutions without a
    /// recurrent state matrix).
    Conv,
}

impl RecurrentKind {
    /// Disk manifest role tag for the convolution ring buffer.
    pub(crate) const fn ring_role_kind(self) -> &'static str {
        match self {
            Self::DeltaNet | Self::DeltaProduct | Self::Mamba | Self::Conv => "convolution",
        }
    }

    /// Disk manifest role tag for the recurrent state record buffer.
    pub(crate) const fn record_role_kind(self) -> &'static str {
        match self {
            Self::DeltaNet => FIXED_STATE_KIND,
            Self::DeltaProduct => "deltaproduct",
            Self::Mamba => "mamba",
            Self::Conv => "convolution",
        }
    }

    /// Canonical label for layout descriptions and diagnostics.
    pub(crate) const fn label(self) -> &'static str {
        match self {
            Self::DeltaNet => "deltanet",
            Self::DeltaProduct => "deltaproduct",
            Self::Mamba => "mamba",
            Self::Conv => "conv",
        }
    }
}

/// Lineage-neutral description of how a model encodes token positions in cached attention planes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum PositionEncoding {
    /// Rotary position embeddings from position 0 (including partial rotary, YaRN scaling,
    /// multi-axis sections, and optional per-visit local sliding RoPE base).
    Rotary {
        rot_dims: usize,
        freq_base_bits: u32,
        scaling_factor_bits: u32,
        original_context: usize,
        sections: [u32; 3],
        local_freq_base_bits: Option<u32>,
    },
    /// Learned or relative positional attention (e.g. Inkling 2).
    Relative,
    /// No positional encoding inside cached KV planes (e.g. latent/recurrent-only).
    None,
}

impl PositionEncoding {
    /// Constructs a rotary position encoding descriptor from floating-point frequencies and scale.
    pub(crate) fn rotary(
        rot_dims: usize,
        freq_base: f32,
        scaling_factor: f32,
        original_context: usize,
        sections: [u32; 3],
        local_freq_base: Option<f32>,
    ) -> Self {
        Self::Rotary {
            rot_dims,
            freq_base_bits: freq_base.to_bits(),
            scaling_factor_bits: scaling_factor.to_bits(),
            original_context,
            sections,
            local_freq_base_bits: local_freq_base.map(f32::to_bits),
        }
    }

    /// Short contract label identifying the position-encoding policy.
    pub(crate) const fn policy_name(&self) -> &'static str {
        match self {
            Self::Rotary {
                local_freq_base_bits: Some(_),
                ..
            } => "dual-rope-from-zero",
            Self::Rotary { .. } => "absolute-rope-from-zero",
            Self::Relative => "relative-position-bias",
            Self::None => "no-positional-kv",
        }
    }

    /// Canonical text description suitable for disk load-identity namespaces.
    pub(crate) fn describe(&self) -> String {
        match *self {
            Self::Rotary {
                rot_dims,
                freq_base_bits,
                scaling_factor_bits,
                original_context,
                sections,
                local_freq_base_bits,
            } => {
                let base = f32::from_bits(freq_base_bits);
                let factor = f32::from_bits(scaling_factor_bits);
                match local_freq_base_bits {
                    Some(local_bits) => format!(
                        "rope(dims={rot_dims},base={base},local_base={},scale={factor},orig={original_context},sections={sections:?})",
                        f32::from_bits(local_bits)
                    ),
                    None => format!(
                        "rope(dims={rot_dims},base={base},scale={factor},orig={original_context},sections={sections:?})"
                    ),
                }
            }
            Self::Relative => "relative".to_owned(),
            Self::None => "none".to_owned(),
        }
    }
}

const CHECKSUM_DOMAIN: &[u8] = b"fifi-step-state-checksum-v1\0";
const F32_BYTES: usize = size_of::<f32>();

/// Byte offsets and extents of sub-regions packed inside a single standalone K or V plane buffer:
/// `[lo (0..lo_bytes) | align16 | hi (optional, Int6/Int5) | align16 | scales | align16 |
///   block_global_scale (optional, NvFp4) | align16 | sink (optional PreserveF16 / PreserveInt8)]`.
///
/// For `F16` and `Int8G32` with `sink_tokens == 0`, `hi_bytes == 0`, `block_global_scale_bytes == 0`,
/// and `sink_bytes == 0`, making this layout bit-for-bit identical to `[codes | align16 | scales]`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct StandalonePlaneSubregions {
    pub(crate) lo_bytes: usize,
    pub(crate) hi_offset: usize,
    pub(crate) hi_bytes: usize,
    pub(crate) scales_offset: usize,
    pub(crate) scales_bytes: usize,
    pub(crate) block_global_scale_offset: usize,
    pub(crate) block_global_scale_bytes: usize,
    pub(crate) sink_offset: usize,
    pub(crate) sink_bytes: usize,
    pub(crate) total_bytes: usize,
}

/// Computes exact packed sub-region offsets and total device bytes for one standalone K or V plane
/// buffer. Delegates sub-plane geometry to authoritative [`KvPlaneLayout::build`]. Delegates sink
/// sidecar sizing to [`KvSinkSidecarLayout::plane_bytes_for_policy`] (Contract B, supporting
/// `PreserveF16`, `PreserveInt8` sinks, and `NvFp4` block-global scales).
pub(crate) fn standalone_plane_subregions(
    format: KvFormat,
    transform: KvTransformMeta,
    row_shape: KvRowShape,
    physical_rows: usize,
) -> Result<StandalonePlaneSubregions, EngError> {
    let (
        lo_bytes,
        hi_offset,
        hi_bytes,
        scales_offset,
        scales_bytes,
        block_global_scale_offset,
        block_global_scale_bytes,
        after_plane,
    ) = if physical_rows == 0 {
        format.split_plane_bytes(row_shape)?;
        format.scale_bytes(row_shape)?;
        (0, 0, 0, 0, 0, 0, 0, 0)
    } else {
        let plane = KvPlaneLayout::build(format, row_shape, physical_rows, PLANE_SCALES_ALIGN)?;
        (
            plane.primary_payload_bytes,
            plane.secondary_offset,
            plane.secondary_payload_bytes,
            plane.scale_offset,
            plane.scale_param_bytes,
            plane.block_global_scale_offset,
            plane.block_global_scale_bytes,
            plane.unaligned_tail_bytes,
        )
    };
    let sink_bytes = KvSinkSidecarLayout::plane_bytes_for_policy(transform.sink, row_shape)?;
    let sink_offset = if sink_bytes == 0 {
        after_plane
    } else {
        align_up(after_plane, PLANE_SCALES_ALIGN)?
    };
    let total_bytes = checked_add(sink_offset, sink_bytes, "standalone kv plane bytes")?;
    Ok(StandalonePlaneSubregions {
        lo_bytes,
        hi_offset,
        hi_bytes,
        scales_offset,
        scales_bytes,
        block_global_scale_offset,
        block_global_scale_bytes,
        sink_offset,
        sink_bytes,
        total_bytes,
    })
}

/// Computes `(scales_offset, plane_bytes)` for a standalone per-visit K or V plane buffer.
pub(crate) fn standalone_plane_layout(
    format: KvFormat,
    row_shape: KvRowShape,
    physical_rows: usize,
) -> Result<(usize, usize), EngError> {
    let sub = standalone_plane_subregions(format, KvTransformMeta::NONE, row_shape, physical_rows)?;
    Ok((sub.scales_offset, sub.total_bytes))
}

fn mem_overflow(what: &str) -> EngError {
    EngError::MemoryPlan(format!("step state layout: {what} overflows"))
}

fn checked_mul(a: usize, b: usize, what: &str) -> Result<usize, EngError> {
    a.checked_mul(b).ok_or_else(|| mem_overflow(what))
}

fn checked_add(a: usize, b: usize, what: &str) -> Result<usize, EngError> {
    a.checked_add(b).ok_or_else(|| mem_overflow(what))
}

/// Computes exact per-position KV plus QSA indexer key bytes for one attention visit.
pub(crate) fn visit_kv_bytes_per_position(
    row_shape: KvRowShape,
    k_format: KvFormat,
    v_format: Option<KvFormat>,
    indexer: Option<QsaIndexerSpec>,
) -> Result<u64, EngError> {
    let k_bytes = k_format.plane_position_bytes(row_shape)?;
    let v_bytes = match v_format {
        Some(vf) => vf.plane_position_bytes(row_shape)?,
        None => 0,
    };
    let idx_bytes = match indexer {
        Some(idx) => {
            idx.validate()?;
            let block_bytes = idx.block_bytes()? as u64;
            let ratio = u64::from(idx.ratio);
            if idx.format == QsaIndexFormat::F32 && !block_bytes.is_multiple_of(ratio) {
                return Err(EngError::BadRequest(format!(
                    "step state layout: QSA key bytes {block_bytes} do not divide by ratio {}",
                    idx.ratio
                )));
            }
            block_bytes.div_ceil(ratio)
        }
        None => 0,
    };
    k_bytes
        .checked_add(v_bytes)
        .and_then(|v| v.checked_add(idx_bytes))
        .ok_or_else(|| mem_overflow("kv bytes per position"))
}

/// Rounds `value` up to the next multiple of `align` (which must be a nonzero power of two).
pub(crate) fn align_up(value: usize, align: usize) -> Result<usize, EngError> {
    if align == 0 || !align.is_power_of_two() {
        return Err(EngError::BadRequest(format!(
            "step state layout: alignment {align} must be a nonzero power of two"
        )));
    }
    value
        .checked_next_multiple_of(align)
        .ok_or_else(|| mem_overflow("aligned offset"))
}

/// Validates that `slots * rows * stride` neither overflows `usize` nor exceeds `i32::MAX`,
/// guarding 32-bit signed offset arithmetic in device kernels.
pub(crate) fn check_i32_index_product(
    slots: usize,
    rows: usize,
    stride: usize,
    what: &str,
) -> Result<usize, EngError> {
    let product = checked_mul(checked_mul(slots, rows, what)?, stride, what)?;
    if product > i32::MAX as usize {
        return Err(EngError::MemoryPlan(format!(
            "step state layout: {what} index product ({slots} * {rows} * {stride} = {product}) exceeds i32::MAX ({})",
            i32::MAX
        )));
    }
    Ok(product)
}

/// One byte-aligned region inside a unified state slab.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ByteSpan {
    /// Start offset in bytes from the beginning of the slab.
    pub(crate) offset: usize,
    /// Exact payload length in bytes.
    pub(crate) bytes: usize,
    /// Alignment-rounded footprint in bytes (`aligned_bytes >= bytes`).
    pub(crate) aligned_bytes: usize,
}

impl ByteSpan {
    fn new(offset: usize, bytes: usize, align: usize) -> Result<Self, EngError> {
        let aligned_bytes = align_up(bytes, align)?;
        // Verify end offsets do not overflow.
        let _ = checked_add(offset, aligned_bytes, "region end")?;
        Ok(Self {
            offset,
            bytes,
            aligned_bytes,
        })
    }

    /// End offset of the alignment-rounded region.
    pub(crate) fn aligned_end(self) -> Result<usize, EngError> {
        checked_add(self.offset, self.aligned_bytes, "region aligned end")
    }
}

/// Sliding-window ring bounds for an attention visit.
///
/// A ring plane must hold at least `window + slack` rows. That allows a query to read its full
/// `window` while a chunk or backtrack window of `slack` rows writes into the ring.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct SlidingWindow {
    /// Attention window length in tokens (must be nonzero).
    pub(crate) window: usize,
    /// Backtrack or in-flight write slack in rows.
    pub(crate) slack: usize,
    /// Allocated ring capacity in rows (must satisfy `ring_capacity >= window + slack`).
    pub(crate) ring_capacity: usize,
}

impl SlidingWindow {
    /// Logical window per attention slot, in recipe order. Full attention
    /// slots carry `None`. The model default window applies only to local slots.
    pub(crate) fn slot_windows(
        sliding: &[bool],
        window: usize,
    ) -> impl Iterator<Item = Option<usize>> + '_ {
        sliding.iter().map(move |&local| local.then_some(window))
    }

    /// Size the physical rings from the same mask used by attention.
    /// Slack is additional storage, not an inclusive append width.
    pub(crate) fn per_slot(
        arch: &str,
        sliding: &[bool],
        window: usize,
        slack: usize,
    ) -> Result<Vec<Option<Self>>, EngError> {
        Self::slot_windows(sliding, window)
            .map(|slot| {
                let Some(rows) = slot else {
                    return Ok(None);
                };
                let capacity = rows.checked_add(slack).ok_or_else(|| {
                    EngError::Checkpoint(format!(
                        "{arch}: sliding window plus slack overflows usize"
                    ))
                })?;
                Self::new(rows, slack, capacity).map(Some)
            })
            .collect()
    }

    /// Constructs and validates sliding-window ring bounds.
    pub(crate) fn new(window: usize, slack: usize, ring_capacity: usize) -> Result<Self, EngError> {
        let spec = Self {
            window,
            slack,
            ring_capacity,
        };
        spec.validate()?;
        Ok(spec)
    }

    /// Minimum ring capacity required (`window + slack`).
    pub(crate) fn min_ring_capacity(self) -> Result<usize, EngError> {
        checked_add(self.window, self.slack, "sliding window plus slack")
    }

    /// Validates that `window > 0` and `ring_capacity >= window + slack`.
    pub(crate) fn validate(self) -> Result<(), EngError> {
        if self.window == 0 {
            return Err(EngError::BadRequest(
                "step state layout: sliding window must be at least 1".to_owned(),
            ));
        }
        let required = self.min_ring_capacity()?;
        if self.ring_capacity < required {
            return Err(EngError::BadRequest(format!(
                "step state layout: sliding ring capacity {} is below window {} + slack {} ({required})",
                self.ring_capacity, self.window, self.slack
            )));
        }
        Ok(())
    }

    /// Logical position range `[first_stored_row, committed_rows)` kept by a canonical window
    /// snapshot with `rollback_slack` additional rollback rows (`rollback_slack <= self.slack`).
    pub(crate) fn stored_range(
        self,
        committed_rows: usize,
        rollback_slack: usize,
    ) -> Result<std::ops::Range<usize>, EngError> {
        self.validate()?;
        if rollback_slack > self.slack {
            return Err(EngError::BadRequest(format!(
                "step state layout: rollback slack {rollback_slack} exceeds sliding window slack {}",
                self.slack
            )));
        }
        let keep = checked_add(self.window, rollback_slack, "sliding window plus rollback")?;
        let first = committed_rows.saturating_sub(keep);
        Ok(first..committed_rows)
    }

    /// Contiguous `(start_cell, row_count)` runs covering the kept positions at `committed_rows`
    /// in logical position order (0, 1, or 2 runs depending on wrap-around).
    pub(crate) fn cell_runs(self, committed_rows: usize) -> Vec<(usize, usize)> {
        let kept_start = committed_rows.saturating_sub(self.window);
        let kept_len = committed_rows - kept_start;
        ring_cell_runs(kept_start, kept_len, self.ring_capacity)
    }

    /// Returns `(first_stored_row, runs)` covering `stored_range(committed_rows, rollback_slack)`
    /// in logical position order.
    pub(crate) fn cell_runs_with_slack(
        self,
        committed_rows: usize,
        rollback_slack: usize,
    ) -> Result<(usize, Vec<(usize, usize)>), EngError> {
        let range = self.stored_range(committed_rows, rollback_slack)?;
        Ok((
            range.start,
            ring_cell_runs(range.start, range.len(), self.ring_capacity),
        ))
    }
}

/// Maps logical positions `start_pos .. start_pos + len` into 0, 1, or 2 contiguous
/// `(start_cell, row_count)` runs inside a circular ring of `ring_capacity` cells where position
/// `p` lives at cell `p % ring_capacity`.
pub(crate) fn ring_cell_runs(
    start_pos: usize,
    len: usize,
    ring_capacity: usize,
) -> Vec<(usize, usize)> {
    if len == 0 || ring_capacity == 0 {
        return Vec::new();
    }
    let first_cell = start_pos % ring_capacity;
    let head_rows = len.min(ring_capacity - first_cell);
    let mut runs = vec![(first_cell, head_rows)];
    if head_rows < len {
        runs.push((0, len - head_rows));
    }
    runs
}

/// Non-pageable recurrent state geometry (convolution rings and state records).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct RecurrentSpec {
    /// Mixer kind owning these fixed-state buffers.
    pub(crate) kind: RecurrentKind,
    /// Number of recurrent slots (0 for pure-attention models).
    pub(crate) slots: usize,
    /// Number of f32 elements per convolution ring.
    pub(crate) ring_floats: usize,
    /// Number of f32 elements per recurrent matrix record.
    pub(crate) record_floats: usize,
}

/// Resolved byte layout of the non-pageable recurrent state slab.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct RecurrentLayout {
    pub(crate) kind: RecurrentKind,
    pub(crate) slots: usize,
    pub(crate) ring_floats: usize,
    pub(crate) record_floats: usize,
    pub(crate) ring_slot_bytes: usize,
    pub(crate) record_slot_bytes: usize,
    /// Contiguous rings region inside the unified slab.
    pub(crate) rings: ByteSpan,
    /// Contiguous records region inside the unified slab.
    pub(crate) records: ByteSpan,
    /// Exact payload bytes across rings and records (`rings.bytes + records.bytes`).
    pub(crate) total_bytes: usize,
    /// Alignment-rounded footprint of the recurrent slab.
    pub(crate) aligned_total_bytes: usize,
}

impl RecurrentLayout {
    fn empty() -> Self {
        let zero = ByteSpan {
            offset: 0,
            bytes: 0,
            aligned_bytes: 0,
        };
        Self {
            kind: RecurrentKind::DeltaNet,
            slots: 0,
            ring_floats: 0,
            record_floats: 0,
            ring_slot_bytes: 0,
            record_slot_bytes: 0,
            rings: zero,
            records: zero,
            total_bytes: 0,
            aligned_total_bytes: 0,
        }
    }

    /// Byte offset of `slot` within the contiguous rings buffer.
    pub(crate) fn ring_slot_offset(&self, slot: usize) -> Result<usize, EngError> {
        if slot >= self.slots {
            return Err(EngError::BadRequest(format!(
                "step state layout: recurrent slot {slot} is outside {} slots",
                self.slots
            )));
        }
        checked_mul(slot, self.ring_slot_bytes, "ring slot offset")
    }

    /// Byte offset of `slot` within the contiguous records buffer.
    pub(crate) fn record_slot_offset(&self, slot: usize) -> Result<usize, EngError> {
        if slot >= self.slots {
            return Err(EngError::BadRequest(format!(
                "step state layout: recurrent slot {slot} is outside {} slots",
                self.slots
            )));
        }
        checked_mul(slot, self.record_slot_bytes, "record slot offset")
    }

    /// Byte offset of `slot`'s ring inside the unified state slab.
    pub(crate) fn slab_ring_slot_offset(&self, slot: usize) -> Result<usize, EngError> {
        checked_add(
            self.rings.offset,
            self.ring_slot_offset(slot)?,
            "slab ring slot offset",
        )
    }

    /// Byte offset of `slot`'s record inside the unified state slab.
    pub(crate) fn slab_record_slot_offset(&self, slot: usize) -> Result<usize, EngError> {
        checked_add(
            self.records.offset,
            self.record_slot_offset(slot)?,
            "slab record slot offset",
        )
    }
}

/// One persistent tensor slot inside a specialist session state arena. Layer indices name the
/// model layer index (`0..num_layers`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ArenaStateSlot {
    /// Recurrent state matrix of a DeltaNet layer.
    DeltaRec(usize),
    /// Causal convolution ring of a DeltaNet layer.
    DeltaConv(usize),
    /// Key cache plane of a sparse-attention (QSA) layer.
    QsaK(usize),
    /// Value cache plane of a sparse-attention (QSA) layer.
    QsaV(usize),
    /// Pooled block indexer keys of a sparse-attention (QSA) layer.
    QsaIndexKeys(usize),
    /// Open-block raw-key ring of a sparse-attention (QSA) layer.
    QsaRawRing(usize),
    /// Model-level auxiliary convolution ring (such as a PLE ring).
    PleRing,
    /// Persistent device control words (`StepParams`, `ResultPair`, `PrefillStatus`).
    Words,
}

impl ArenaStateSlot {
    /// Whether `self` holds position-indexed cache rows left in place under the valid length on
    /// in-memory boundary resume (`QsaK`, `QsaV`, `QsaIndexKeys`).
    pub(crate) const fn is_position_state(self) -> bool {
        matches!(self, Self::QsaK(_) | Self::QsaV(_) | Self::QsaIndexKeys(_))
    }
}

/// Storage representation of pooled QSA indexer keys (`PartKind::IndexKeys`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub(crate) enum QsaIndexFormat {
    /// Uncompressed `f32 [cap_blocks][idx_dim]`.
    #[default]
    F32,
    /// Packed `Int8G32`: `cap_blocks` contiguous records of `i8[idx_dim]` codes followed by
    /// `u16[idx_dim / 32]` fp16 group scales (`amax / 127`, stored-half policy).
    Int8G32,
}

impl QsaIndexFormat {
    /// Environment switch enabling opt-in `Int8G32` pooled QSA index key storage.
    pub(crate) const ENV_SWITCH: &str = "FIFI_QSA_INDEX_INT8";

    /// Qualified automatic default for `FIFI_QSA_INDEX_INT8` (opt-in until independently qualified).
    pub(crate) const fn qualified_default() -> bool {
        false
    }

    /// Resolves `FIFI_QSA_INDEX_INT8` via tri-state override (`env_override.unwrap_or(qualified_default)`),
    /// retaining `=0` / `false` / `off` for explicit rollback.
    pub(crate) fn from_env() -> Result<Self, EngError> {
        let raw =
            crate::env_switch::read_env_opt(Self::ENV_SWITCH, std::env::var(Self::ENV_SWITCH))
                .map_err(EngError::BadRequest)?;
        Self::parse_env(raw.as_deref())
    }

    /// Pure parser for [`Self::ENV_SWITCH`] testable without mutating process-global env.
    pub(crate) fn parse_env(raw: Option<&str>) -> Result<Self, EngError> {
        let env_override = crate::env_switch::parse_tri_state_bool(Self::ENV_SWITCH, raw, false)
            .map_err(EngError::BadRequest)?;
        let enabled = env_override.unwrap_or(Self::qualified_default());
        Ok(if enabled { Self::Int8G32 } else { Self::F32 })
    }

    /// Canonical [`KvFormat`] sharing byte arithmetic with KV caches.
    pub(crate) const fn kv_format(self) -> KvFormat {
        match self {
            Self::F32 => KvFormat::F32,
            Self::Int8G32 => KV_INT8_G32,
        }
    }

    /// Stable canonical format label for snapshot descriptions and `PlanDecision` text.
    pub(crate) const fn label(self) -> &'static str {
        match self {
            Self::F32 => "f32",
            Self::Int8G32 => "int8g32",
        }
    }

    /// Bytes of one stored pooled key block of width `idx_dim`.
    pub(crate) fn block_bytes(self, idx_dim: u32) -> Result<usize, EngError> {
        if idx_dim == 0 {
            return Err(EngError::BadRequest(
                "step state layout: QSA indexer idx_dim must be at least 1".to_owned(),
            ));
        }
        let row = KvRowShape {
            heads_kv: 1,
            head_dim: u64::from(idx_dim),
        };
        let bytes = self.kv_format().plane_position_bytes(row)?;
        usize::try_from(bytes).map_err(|_| {
            EngError::MemoryPlan("step state layout: qsa index block bytes overflow".to_owned())
        })
    }

    /// Maps onto the CUDA QSA indexer kernel representation.
    #[cfg(feature = "native-cuda")]
    pub(crate) const fn kernel_format(
        self,
    ) -> crate::kernels::cuda::resident::qsa_index::QsaIndexKeyFormat {
        match self {
            Self::F32 => crate::kernels::cuda::resident::qsa_index::QsaIndexKeyFormat::F32,
            Self::Int8G32 => crate::kernels::cuda::resident::qsa_index::QsaIndexKeyFormat::Int8G32,
        }
    }
}

/// Sparse-attention block indexer key cache geometry (pooled keys in `format` plus an
/// open-block raw-key ring `f32 [ratio][idx_dim]`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct QsaIndexerSpec {
    /// Positions pooled into one indexer key block (must be >= 1).
    pub(crate) ratio: u32,
    /// Element width of one pooled indexer key (must be >= 1, and a multiple of 32 for `Int8G32`).
    pub(crate) idx_dim: u32,
    /// Storage representation of the pooled indexer key cache.
    pub(crate) format: QsaIndexFormat,
}

impl QsaIndexerSpec {
    /// Constructs and validates sparse-attention indexer geometry in default `F32` storage.
    pub(crate) fn new(ratio: u32, idx_dim: u32) -> Result<Self, EngError> {
        Self::with_format(ratio, idx_dim, QsaIndexFormat::F32)
    }

    /// Constructs and validates sparse-attention indexer geometry with explicit `format`.
    pub(crate) fn with_format(
        ratio: u32,
        idx_dim: u32,
        format: QsaIndexFormat,
    ) -> Result<Self, EngError> {
        let spec = Self {
            ratio,
            idx_dim,
            format,
        };
        spec.validate()?;
        Ok(spec)
    }

    /// Validates that `ratio >= 1`, `idx_dim >= 1`, and `idx_dim` satisfies `format`'s group rule.
    pub(crate) fn validate(self) -> Result<(), EngError> {
        if self.ratio == 0 || self.idx_dim == 0 {
            return Err(EngError::BadRequest(
                "step state layout: QSA indexer ratio and idx_dim must be at least 1".to_owned(),
            ));
        }
        let _ = self.format.block_bytes(self.idx_dim)?;
        Ok(())
    }

    /// Bytes of one pooled indexer key block under `self.format`.
    pub(crate) fn block_bytes(self) -> Result<usize, EngError> {
        self.validate()?;
        self.format.block_bytes(self.idx_dim)
    }

    /// Indexer key blocks covering `positions` positions (`ceil(positions / ratio)`).
    pub(crate) fn cap_blocks(self, positions: usize) -> usize {
        if positions == 0 || self.ratio == 0 {
            0
        } else {
            positions.div_ceil(self.ratio as usize)
        }
    }

    /// The blocks one token's selection keeps: the budget in blocks, at most the cache's blocks. A
    /// context shorter than the budget completes fewer blocks. The selection kernel takes a budget
    /// of at most the cache's blocks, so both paths make the same selection.
    pub(crate) fn budget_blocks(self, budget: usize, positions: usize) -> usize {
        (budget / self.ratio as usize).min(self.cap_blocks(positions))
    }

    /// The planned decision a sparse visit embodies, in the shared [`PlanDecision`] row rendered by
    /// capability preflight and carried by the execution profile. The row is why a plan prices
    /// pooled keys at all. Without it a reader cannot distinguish an indexer-scored visit from a
    /// dense one, and the refused alternative is named with its cost.
    pub(crate) fn decision(
        self,
        attend_slots: usize,
    ) -> crate::family::plan_decision::PlanDecision {
        use crate::family::plan_decision::{
            PlanAlternative, PlanDecision, PlanFixity, PlanNumerics, PlanScope, PlanSource,
        };
        let block_bytes = self
            .format
            .block_bytes(self.idx_dim)
            .unwrap_or(self.idx_dim as usize * F32_BYTES) as u64;
        let pooled_per_position = block_bytes.div_ceil(self.ratio.max(1) as u64);
        let fmt_label = self.format.label();
        let env = match self.format {
            QsaIndexFormat::F32 => None,
            QsaIndexFormat::Int8G32 => Some(QsaIndexFormat::ENV_SWITCH.to_owned()),
        };
        PlanDecision {
            name: "attention scoring".to_owned(),
            chosen: format!(
                "indexer-scored sparse attention: {slots} visits, one pooled key each {ratio} positions at {dim} {fmt_label} ({pooled_per} B per position), f16 K/V",
                slots = attend_slots,
                ratio = self.ratio,
                dim = self.idx_dim,
                pooled_per = pooled_per_position,
            ),
            alternatives: vec![PlanAlternative {
                option: "dense rotary attention over the whole cache".to_owned(),
                verdict: "does not fit".to_owned(),
                reason: format!(
                    "a {dim}-wide {fmt_label} pooled key is {pooled_per} B per position per visit; a dense \
                     read prices no pooled key and the visit's selection has nothing to read",
                    dim = self.idx_dim,
                    pooled_per = pooled_per_position,
                ),
            }],
            fixed_at: PlanFixity::Load,
            scope: PlanScope::ShapeClass,
            source: PlanSource::Measured,
            env,
            numerics: PlanNumerics::Tolerance,
            // Per position, per visit: the amortized pooled key the rate carries.
            vram_bytes: Some(pooled_per_position.saturating_mul(attend_slots as u64)),
            tuning_ms: None,
        }
    }

    /// Bytes of the pooled indexer key cache for `positions` rows under `self.format`.
    pub(crate) fn index_key_bytes(self, positions: usize) -> Result<usize, EngError> {
        let block_bytes = self.block_bytes()?;
        checked_mul(
            self.cap_blocks(positions),
            block_bytes,
            "qsa index key bytes",
        )
    }

    /// Bytes of the open-block raw-key ring `f32 [ratio][idx_dim]`.
    ///
    /// With `ratio == 1`, every position is stored directly in `index_keys`. No partial open block
    /// exists, and the raw-key ring is empty (`0` bytes).
    pub(crate) fn raw_ring_bytes(self) -> Result<usize, EngError> {
        self.validate()?;
        if self.ratio == 1 {
            return Ok(0);
        }
        let floats = checked_mul(
            self.ratio as usize,
            self.idx_dim as usize,
            "qsa raw ring floats",
        )?;
        checked_mul(floats, F32_BYTES, "qsa raw ring bytes")
    }
}

/// Standalone K/V bytes of a donor/consumer KV topology at one capacity.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(
    not(test),
    allow(
        dead_code,
        reason = "staged donor topology accounting; the planners adopt it with the two-region executor"
    )
)]
pub(crate) struct KvDonorBytes {
    /// Physical rows every consumer keeps: `sink + window + slack`.
    pub(crate) consumer_rows: usize,
    /// Standalone bytes of all consumer layers at `consumer_rows`.
    pub(crate) consumer_bytes: u64,
    /// Number of consumer layers.
    pub(crate) consumers: usize,
    /// Standalone bytes of the donor and every other layer that is not a consumer. Each layer is
    /// priced at `rows`, or at its sliding ring.
    pub(crate) other_bytes: u64,
    /// `other_bytes + consumer_bytes`.
    pub(crate) total_bytes: u64,
}

/// Prices a donor/consumer KV topology at `rows` positions. Every consumer is priced at its
/// bounded rows. The donor and every other K/V layer are priced at `rows`, or at their sliding
/// ring. `slack` is the in-flight write slack a bounded region needs, as for a sliding ring. The
/// result is `None` for a family that declares no topology.
///
/// A shared-K/V layer stores no K/V of its own and is not priced. Validation failures surface as
/// `EngError::Checkpoint` and planning failures as `EngError::MemoryPlan`.
///
/// This prices bytes only. The cell mapping of a consumer's own region (pinned sinks plus a ring)
/// is not modelled by [`SlidingWindow`], so this builds no [`StepStateLayout`].
/// shortcut: one symmetric `format` prices both planes. Latent and asymmetric visits misprice.
/// Widen the signature to a K format and an optional V format at adoption.
#[cfg_attr(
    not(test),
    allow(
        dead_code,
        reason = "staged donor topology accounting; the planners adopt it with the two-region executor"
    )
)]
pub(crate) fn kv_donor_bytes(
    spec: &FamilySpec,
    format: KvFormat,
    index_format: QsaIndexFormat,
    rows: usize,
    slack: usize,
) -> Result<Option<KvDonorBytes>, EngError> {
    let Some(topology) = spec.kv_donor.as_ref() else {
        return Ok(None);
    };
    spec.validate_kv_donor()?;
    if spec.layers_attention.len() < spec.layers as usize {
        return Err(EngError::Checkpoint(format!(
            "family {} declares {} layers and {} attention kinds",
            spec.name,
            spec.layers,
            spec.layers_attention.len()
        )));
    }
    let bounded = checked_add(
        topology.sink as usize,
        topology.window as usize,
        "donor consumer rows",
    )?;
    let consumer_rows = checked_add(bounded, slack, "donor consumer rows")?;
    let indexer = match spec.indexer {
        Some(geometry) => Some(QsaIndexerSpec::with_format(
            geometry.ratio,
            geometry.head_dim,
            index_format,
        )?),
        None => None,
    };
    let mut plan = KvDonorBytes {
        consumer_rows,
        consumer_bytes: 0,
        consumers: 0,
        other_bytes: 0,
        total_bytes: 0,
    };
    let first_shared = spec.first_shared_layer();
    for (layer, kind) in spec
        .layers_attention
        .iter()
        .enumerate()
        .take(spec.layers as usize)
    {
        if layer as u32 >= first_shared {
            continue;
        }
        let is_consumer = spec.kv_donor_source(layer as u32).is_some();
        let Some(physical_rows) =
            kv_donor_layer_rows(spec, *kind, rows, slack, is_consumer, consumer_rows)?
        else {
            continue;
        };
        let bytes = kv_donor_layer_bytes(spec, *kind, format, indexer, physical_rows)?;
        if is_consumer {
            plan.consumers += 1;
            plan.consumer_bytes = plan
                .consumer_bytes
                .checked_add(bytes)
                .ok_or_else(|| mem_overflow("donor consumer bytes"))?;
        } else {
            plan.other_bytes = plan
                .other_bytes
                .checked_add(bytes)
                .ok_or_else(|| mem_overflow("donor other bytes"))?;
        }
    }
    plan.total_bytes = plan
        .other_bytes
        .checked_add(plan.consumer_bytes)
        .ok_or_else(|| mem_overflow("donor total bytes"))?;
    Ok(Some(plan))
}

/// Physical rows one donor-topology layer stores, or `None` for a layer with no K/V planes.
#[cfg_attr(
    not(test),
    allow(
        dead_code,
        reason = "staged donor topology accounting; the planners adopt it with the two-region executor"
    )
)]
fn kv_donor_layer_rows(
    spec: &FamilySpec,
    kind: AttentionKind,
    rows: usize,
    slack: usize,
    is_consumer: bool,
    consumer_rows: usize,
) -> Result<Option<usize>, EngError> {
    match kind {
        AttentionKind::DeltaNet => Ok(None),
        _ if is_consumer => Ok(Some(consumer_rows)),
        AttentionKind::Sliding => Ok(Some(checked_add(
            spec.sliding_window as usize,
            slack,
            "sliding ring capacity",
        )?)),
        _ => Ok(Some(rows)),
    }
}

/// Standalone K, V and indexer bytes of one donor-topology layer at `rows` physical rows.
#[cfg_attr(
    not(test),
    allow(
        dead_code,
        reason = "staged donor topology accounting; the planners adopt it with the two-region executor"
    )
)]
fn kv_donor_layer_bytes(
    spec: &FamilySpec,
    kind: AttentionKind,
    format: KvFormat,
    indexer: Option<QsaIndexerSpec>,
    rows: usize,
) -> Result<u64, EngError> {
    let (heads_kv, head_dim) = match kind {
        AttentionKind::Full => (spec.full_heads_kv(), spec.full_head_dim()),
        _ => (spec.heads_kv, spec.head_dim),
    };
    let row_shape = KvRowShape {
        heads_kv: u64::from(heads_kv),
        head_dim: u64::from(head_dim),
    };
    let k = PlaneMetrics::compute(
        format,
        KvTransformMeta::NONE,
        row_shape,
        rows,
        1,
        STATE_ALIGN,
        "donor k plane bytes",
    )?;
    let v = PlaneMetrics::compute(
        format,
        KvTransformMeta::NONE,
        row_shape,
        rows,
        1,
        STATE_ALIGN,
        "donor v plane bytes",
    )?;
    let mut total = checked_add(k.plane_bytes, v.plane_bytes, "donor plane bytes")?;
    if kind == AttentionKind::Qsa
        && let Some(indexer) = indexer
    {
        total = checked_add(total, indexer.index_key_bytes(rows)?, "donor index keys")?;
        total = checked_add(total, indexer.raw_ring_bytes()?, "donor raw ring")?;
    }
    u64::try_from(total).map_err(|_| mem_overflow("donor kv bytes"))
}

/// Geometry of one attention visit's KV planes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct AttentionSpec {
    pub(crate) k_format: KvFormat,
    /// `None` denotes a single-plane latent visit with zero V bytes.
    pub(crate) v_format: Option<KvFormat>,
    pub(crate) row_shape: KvRowShape,
    pub(crate) sliding: Option<SlidingWindow>,
    /// Optional sparse-attention pooled indexer keys and open-block raw-key ring (e.g. QSA).
    pub(crate) indexer: Option<QsaIndexerSpec>,
    /// Basis, sign-diagonal, sink policy, and stored representation (default [`KvTransformMeta::NONE`]).
    pub(crate) transform: KvTransformMeta,
}

impl AttentionSpec {
    /// Two-plane attention visit where keys and values share `format`.
    pub(crate) fn uniform(
        format: KvFormat,
        row_shape: KvRowShape,
        sliding: Option<SlidingWindow>,
    ) -> Self {
        Self {
            k_format: format,
            v_format: Some(format),
            row_shape,
            sliding,
            indexer: None,
            transform: KvTransformMeta::NONE,
        }
    }

    /// Two-plane attention visit with independent key and value formats.
    pub(crate) fn asymmetric(
        k_format: KvFormat,
        v_format: KvFormat,
        row_shape: KvRowShape,
        sliding: Option<SlidingWindow>,
    ) -> Self {
        Self {
            k_format: format_copy(k_format),
            v_format: Some(v_format),
            row_shape,
            sliding,
            indexer: None,
            transform: KvTransformMeta::NONE,
        }
    }

    /// Single-plane latent attention visit (K plane only, 0-byte V plane).
    pub(crate) fn single_plane(
        format: KvFormat,
        row_shape: KvRowShape,
        sliding: Option<SlidingWindow>,
    ) -> Self {
        Self {
            k_format: format,
            v_format: None,
            row_shape,
            sliding,
            indexer: None,
            transform: KvTransformMeta::NONE,
        }
    }

    /// Attaches sparse-attention pooled indexer geometry to this attention visit.
    pub(crate) const fn with_indexer(mut self, indexer: QsaIndexerSpec) -> Self {
        self.indexer = Some(indexer);
        self
    }

    /// Attaches basis, sign-diagonal, sink, and stored-representation metadata for snapshots and Honeycomb.
    #[allow(
        dead_code,
        reason = "used by Hadamard KV layouts, Inkling, and compatibility tests"
    )]
    pub(crate) const fn with_transform(mut self, transform: KvTransformMeta) -> Self {
        self.transform = transform;
        self
    }
}

#[inline]
const fn format_copy(fmt: KvFormat) -> KvFormat {
    fmt
}

#[derive(Debug, Clone, Copy)]
struct PlaneMetrics {
    payload_bytes_per_row: usize,
    scale_bytes_per_row: usize,
    codes_bytes: usize,
    scales_bytes: usize,
    codes_aligned: usize,
    scales_aligned: usize,
    plane_hi_offset: usize,
    plane_scales_offset: usize,
    plane_sink_offset: usize,
    plane_bytes: usize,
    exact_bytes: usize,
    slab_bytes: usize,
}

impl PlaneMetrics {
    fn empty() -> Self {
        Self {
            payload_bytes_per_row: 0,
            scale_bytes_per_row: 0,
            codes_bytes: 0,
            scales_bytes: 0,
            codes_aligned: 0,
            scales_aligned: 0,
            plane_hi_offset: 0,
            plane_scales_offset: 0,
            plane_sink_offset: 0,
            plane_bytes: 0,
            exact_bytes: 0,
            slab_bytes: 0,
        }
    }

    fn compute(
        format: KvFormat,
        transform: KvTransformMeta,
        row_shape: KvRowShape,
        physical_rows: usize,
        batch_slots: usize,
        align: usize,
        plane_label: &str,
    ) -> Result<Self, EngError> {
        let heads_kv =
            usize::try_from(row_shape.heads_kv).map_err(|_| mem_overflow("attention kv heads"))?;
        let head_dim =
            usize::try_from(row_shape.head_dim).map_err(|_| mem_overflow("attention head dim"))?;
        if heads_kv == 0 || head_dim == 0 {
            return Err(EngError::BadRequest(
                "step state layout: attention kv heads and head_dim must be nonzero".to_owned(),
            ));
        }
        let row_elements = checked_mul(heads_kv, head_dim, "attention row elements")?;
        let payload_bytes_per_row = usize::try_from(format.payload_bytes(row_shape)?)
            .map_err(|_| mem_overflow("kv payload bytes per row"))?;
        let scale_bytes_per_row = usize::try_from(format.scale_bytes(row_shape)?)
            .map_err(|_| mem_overflow("kv scale bytes per row"))?;
        let _ = format.plane_position_bytes(row_shape)?;

        if physical_rows > i32::MAX as usize || batch_slots > i32::MAX as usize {
            return Err(EngError::MemoryPlan(format!(
                "step state layout: kv plane rows ({physical_rows}) or batch_slots ({batch_slots}) exceeds i32::MAX ({})",
                i32::MAX
            )));
        }
        // Device KV kernels promote plane offsets to 64-bit size_t/uint64_t; verify usize fit.
        let _ = checked_mul(
            checked_mul(batch_slots, physical_rows, "kv plane elements")?,
            row_elements,
            "kv plane elements",
        )?;
        let _ = checked_mul(
            checked_mul(batch_slots, physical_rows, "kv plane payload bytes")?,
            payload_bytes_per_row,
            "kv plane payload bytes",
        )?;
        if scale_bytes_per_row > 0 {
            let _ = checked_mul(
                checked_mul(batch_slots, physical_rows, "kv plane scale bytes")?,
                scale_bytes_per_row,
                "kv plane scale bytes",
            )?;
        }

        let codes_bytes =
            checked_mul(physical_rows, payload_bytes_per_row, "kv plane codes bytes")?;
        let scales_bytes =
            checked_mul(physical_rows, scale_bytes_per_row, "kv plane scales bytes")?;
        let codes_aligned = align_up(codes_bytes, align)?;
        let scales_aligned = align_up(scales_bytes, align)?;
        let sub = standalone_plane_subregions(format, transform, row_shape, physical_rows)?;
        let _ = checked_mul(batch_slots, sub.total_bytes, plane_label)?;

        let exact_bytes = checked_add(codes_bytes, scales_bytes, "plane exact bytes")?;
        let slab_bytes = checked_add(codes_aligned, scales_aligned, "plane slab bytes")?;
        Ok(Self {
            payload_bytes_per_row,
            scale_bytes_per_row,
            codes_bytes,
            scales_bytes,
            codes_aligned,
            scales_aligned,
            plane_hi_offset: sub.hi_offset,
            plane_scales_offset: sub.scales_offset,
            plane_sink_offset: sub.sink_offset,
            plane_bytes: sub.total_bytes,
            exact_bytes,
            slab_bytes,
        })
    }
}

/// Resolved byte layout of one attention visit's K and V planes (plus optional QSA indexer).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct AttentionVisitLayout {
    pub(crate) k_format: KvFormat,
    /// `None` for single-plane latent visits with 0 V bytes.
    pub(crate) v_format: Option<KvFormat>,
    pub(crate) row_shape: KvRowShape,
    pub(crate) sliding: Option<SlidingWindow>,
    pub(crate) indexer: Option<QsaIndexerSpec>,
    pub(crate) transform: KvTransformMeta,
    /// Physical rows allocated in each plane (`ring_capacity` for sliding visits, else `rows`).
    pub(crate) physical_rows: usize,
    pub(crate) k_payload_bytes_per_row: usize,
    pub(crate) k_scale_bytes_per_row: usize,
    /// Offset of the split-plane high-bit sub-region inside a standalone K plane buffer (Int6/Int5).
    pub(crate) k_plane_hi_offset: usize,
    /// Offset of the scale sub-region inside a standalone K plane buffer.
    pub(crate) k_plane_scales_offset: usize,
    /// Offset of the optional FP16 sink sidecar sub-region inside a standalone K plane buffer.
    pub(crate) k_plane_sink_offset: usize,
    /// Byte size of one standalone K plane buffer.
    pub(crate) k_plane_bytes: usize,
    pub(crate) v_payload_bytes_per_row: usize,
    pub(crate) v_scale_bytes_per_row: usize,
    /// Offset of the split-plane high-bit sub-region inside a standalone V plane buffer (Int6/Int5).
    pub(crate) v_plane_hi_offset: usize,
    /// Offset of the scale sub-region inside a standalone V plane buffer (0 for single-plane).
    pub(crate) v_plane_scales_offset: usize,
    /// Offset of the optional FP16 sink sidecar sub-region inside a standalone V plane buffer.
    pub(crate) v_plane_sink_offset: usize,
    /// Byte size of one standalone V plane buffer (0 for single-plane).
    pub(crate) v_plane_bytes: usize,
    /// Byte size of pooled indexer keys for `physical_rows` (0 with `indexer` set to `None`).
    pub(crate) index_key_bytes: usize,
    /// Fixed byte size of the open-block raw-key ring (0 with `indexer` set to `None`).
    pub(crate) raw_ring_bytes: usize,
    /// Regions inside the unified state slab.
    pub(crate) k_codes: ByteSpan,
    pub(crate) k_scales: ByteSpan,
    pub(crate) v_codes: ByteSpan,
    pub(crate) v_scales: ByteSpan,
    pub(crate) index_keys: ByteSpan,
    /// Exact payload + scale + indexer-key bytes across this visit's position planes.
    pub(crate) exact_layer_bytes: usize,
    /// Alignment-rounded footprint of K, V, and indexer keys in the unified slab.
    pub(crate) slab_layer_bytes: usize,
}

#[derive(Clone, Copy)]
struct PlaneSlabSpec {
    format: KvFormat,
    codes_base: usize,
    scales_base: usize,
    payload_bytes_per_row: usize,
    scale_bytes_per_row: usize,
}

impl AttentionVisitLayout {
    /// Whether this visit allocates only a single K/latent plane (no V plane).
    pub(crate) fn is_single_plane(&self) -> bool {
        self.v_format.is_none()
    }

    /// Returns the shared format for existing K and V planes that use the same [`KvFormat`].
    pub(crate) fn uniform_format(&self) -> Option<KvFormat> {
        self.v_format.filter(|&vf| vf == self.k_format)
    }

    /// Whether the K plane stores quantized scales alongside code bytes.
    pub(crate) fn has_k_scales(&self) -> bool {
        self.k_scale_bytes_per_row > 0
    }

    /// Whether the V plane exists and stores quantized scales alongside code bytes.
    pub(crate) fn has_v_scales(&self) -> bool {
        self.v_scale_bytes_per_row > 0
    }

    /// Whether either K or V stores quantized scale planes alongside code planes.
    pub(crate) fn has_scales(&self) -> bool {
        self.has_k_scales() || self.has_v_scales()
    }

    /// Logical-order `(start_cell, row_count)` runs for `committed_rows`.
    fn cell_runs(&self, committed_rows: usize) -> Vec<(usize, usize)> {
        match self.sliding {
            Some(sliding) => sliding.cell_runs(committed_rows),
            None => {
                if committed_rows == 0 {
                    Vec::new()
                } else {
                    vec![(0, committed_rows)]
                }
            }
        }
    }

    fn append_plane_runs(
        &self,
        runs: &mut Vec<Run>,
        cell_runs: &[(usize, usize)],
        plane: PlaneSlabSpec,
    ) -> Result<(), EngError> {
        match plane.format {
            KvFormat::F16 | KvFormat::Bf16 | KvFormat::F32 => {
                for &(start_cell, row_count) in cell_runs {
                    let byte_off =
                        checked_mul(start_cell, plane.payload_bytes_per_row, "kv run offset")?;
                    let bytes =
                        checked_mul(row_count, plane.payload_bytes_per_row, "kv run bytes")?;
                    if bytes > 0 {
                        runs.push(Run {
                            slab: checked_add(plane.codes_base, byte_off, "kv slab run")?,
                            bytes,
                        });
                    }
                }
            }
            KvFormat::Int8 { .. }
            | KvFormat::Int6 { .. }
            | KvFormat::Int5 { .. }
            | KvFormat::Int4 { .. }
            | KvFormat::Int4Asym { .. }
            | KvFormat::Affine8 { .. }
            | KvFormat::Fp8E4m3 { .. }
            | KvFormat::MxFp8 { .. }
            | KvFormat::MxFp4 { .. }
            | KvFormat::NvFp4 { .. }
            | KvFormat::Int3Qjl { .. } => {
                let heads_kv = usize::try_from(self.row_shape.heads_kv)
                    .map_err(|_| mem_overflow("kv heads"))?;
                let code_per_head_row = plane
                    .payload_bytes_per_row
                    .checked_div(heads_kv)
                    .unwrap_or(0);
                let scale_per_head_row =
                    plane.scale_bytes_per_row.checked_div(heads_kv).unwrap_or(0);
                let head_code_stride =
                    checked_mul(self.physical_rows, code_per_head_row, "head code stride")?;
                let head_scale_stride =
                    checked_mul(self.physical_rows, scale_per_head_row, "head scale stride")?;
                for head in 0..heads_kv {
                    let head_base = checked_add(
                        plane.codes_base,
                        checked_mul(head, head_code_stride, "head code base")?,
                        "head code slab base",
                    )?;
                    for &(start_cell, row_count) in cell_runs {
                        let off = checked_mul(start_cell, code_per_head_row, "code cell offset")?;
                        let bytes = checked_mul(row_count, code_per_head_row, "code run bytes")?;
                        if bytes > 0 {
                            runs.push(Run {
                                slab: checked_add(head_base, off, "code slab run")?,
                                bytes,
                            });
                        }
                    }
                }
                if scale_per_head_row > 0 {
                    for head in 0..heads_kv {
                        let head_base = checked_add(
                            plane.scales_base,
                            checked_mul(head, head_scale_stride, "head scale base")?,
                            "head scale slab base",
                        )?;
                        for &(start_cell, row_count) in cell_runs {
                            let off =
                                checked_mul(start_cell, scale_per_head_row, "scale cell offset")?;
                            let bytes =
                                checked_mul(row_count, scale_per_head_row, "scale run bytes")?;
                            if bytes > 0 {
                                runs.push(Run {
                                    slab: checked_add(head_base, off, "scale slab run")?,
                                    bytes,
                                });
                            }
                        }
                    }
                }
            }
        }
        Ok(())
    }

    /// Slab [`Run`]s for one attention visit at `committed_rows` positions, in export order. Order
    /// is `K codes`, `K scales`, then `V codes` and `V scales` for `Some` `v_format`.
    ///
    /// Float formats store position-major `[position][kv_head][head_dim]`. 8-bit quantized formats
    /// store head-major `[kv_head][cell][head_dim]` codes and `[kv_head][cell][groups]` scales. In
    /// both cases the concatenated object byte length is independent of total capacity.
    fn slab_runs(&self, committed_rows: usize) -> Result<Vec<Run>, EngError> {
        let cell_runs = self.cell_runs(committed_rows);
        if cell_runs.is_empty() {
            return Ok(Vec::new());
        }
        let mut runs = Vec::new();
        self.append_plane_runs(
            &mut runs,
            &cell_runs,
            PlaneSlabSpec {
                format: self.k_format,
                codes_base: self.k_codes.offset,
                scales_base: self.k_scales.offset,
                payload_bytes_per_row: self.k_payload_bytes_per_row,
                scale_bytes_per_row: self.k_scale_bytes_per_row,
            },
        )?;
        if let Some(v_format) = self.v_format {
            self.append_plane_runs(
                &mut runs,
                &cell_runs,
                PlaneSlabSpec {
                    format: v_format,
                    codes_base: self.v_codes.offset,
                    scales_base: self.v_scales.offset,
                    payload_bytes_per_row: self.v_payload_bytes_per_row,
                    scale_bytes_per_row: self.v_scale_bytes_per_row,
                },
            )?;
        }
        if let Some(indexer) = self.indexer {
            let idx_bytes = indexer.index_key_bytes(committed_rows)?;
            if idx_bytes > 0 {
                runs.push(Run {
                    slab: self.index_keys.offset,
                    bytes: idx_bytes,
                });
            }
        }
        Ok(runs)
    }
}

/// Builder for a validated [`StepStateLayout`].
#[derive(Debug, Clone)]
pub(crate) struct StepStateLayoutBuilder {
    rows: usize,
    batch_slots: usize,
    align: usize,
    recurrent: Option<RecurrentSpec>,
    extra_fixed_bytes: usize,
    attention: Vec<AttentionSpec>,
    position_encoding: Option<PositionEncoding>,
}

impl StepStateLayoutBuilder {
    /// Sets the slab region byte alignment (defaults to [`STATE_ALIGN`]).
    pub(crate) fn align(mut self, align: usize) -> Self {
        self.align = align;
        self
    }

    /// Sets the batch slot multiplier guarded by 32-bit index-product validation (defaults to 1).
    pub(crate) fn batch_slots(mut self, batch_slots: usize) -> Self {
        self.batch_slots = batch_slots;
        self
    }

    /// Declares non-pageable DeltaNet recurrent state slabs (conv rings and records).
    pub(crate) fn recurrent(self, slots: usize, ring_floats: usize, record_floats: usize) -> Self {
        self.recurrent_with_kind(RecurrentKind::DeltaNet, slots, ring_floats, record_floats)
    }

    /// Declares non-pageable recurrent state slabs tagged with mixer `kind`.
    pub(crate) fn recurrent_with_kind(
        mut self,
        kind: RecurrentKind,
        slots: usize,
        ring_floats: usize,
        record_floats: usize,
    ) -> Self {
        self.recurrent = Some(RecurrentSpec {
            kind,
            slots,
            ring_floats,
            record_floats,
        });
        self
    }

    /// Appends `count` attention visits sharing one format, head geometry and sliding policy.
    pub(crate) fn attention_uniform(
        mut self,
        count: usize,
        format: KvFormat,
        row_shape: KvRowShape,
        sliding: Option<SlidingWindow>,
    ) -> Self {
        self.attention.reserve(count);
        let spec = AttentionSpec::uniform(format, row_shape, sliding);
        for _ in 0..count {
            self.attention.push(spec);
        }
        self
    }

    /// Appends `count` attention visits with independent key and value formats, head geometry and
    /// sliding policy.
    pub(crate) fn attention_asymmetric(
        mut self,
        count: usize,
        k_format: KvFormat,
        v_format: KvFormat,
        row_shape: KvRowShape,
        sliding: Option<SlidingWindow>,
    ) -> Self {
        self.attention.reserve(count);
        let spec = AttentionSpec::asymmetric(k_format, v_format, row_shape, sliding);
        for _ in 0..count {
            self.attention.push(spec);
        }
        self
    }

    /// Appends one attention visit specification.
    pub(crate) fn push_attention(mut self, spec: AttentionSpec) -> Self {
        self.attention.push(spec);
        self
    }

    /// Binds a lineage-neutral [`PositionEncoding`] to this layout so snapshots refuse restores
    /// across incompatible rotary or positional configurations.
    pub(crate) fn position_encoding(mut self, encoding: PositionEncoding) -> Self {
        self.position_encoding = Some(encoding);
        self
    }

    /// Declares model-level fixed non-position state bytes (such as a PLE convolution ring)
    /// carried alongside per-layer recurrent state.
    pub(crate) fn extra_fixed_bytes(mut self, bytes: usize) -> Self {
        self.extra_fixed_bytes = bytes;
        self
    }

    /// Validates geometry, 32-bit index bounds and sliding-window slack, accumulates slab offsets,
    /// and validates accumulated offsets against independently precomputed totals.
    pub(crate) fn finalize(self) -> Result<StepStateLayout, EngError> {
        if self.align == 0 || !self.align.is_power_of_two() {
            return Err(EngError::BadRequest(format!(
                "step state layout: alignment {} must be a nonzero power of two",
                self.align
            )));
        }
        if self.batch_slots == 0 {
            return Err(EngError::BadRequest(
                "step state layout: batch_slots must be at least 1".to_owned(),
            ));
        }

        // Pass 1: accumulate region offsets through a single slab cursor.
        let mut cursor = 0usize;
        let recurrent = match self.recurrent {
            Some(spec) if spec.slots > 0 => {
                let ring_slot_bytes = checked_mul(spec.ring_floats, F32_BYTES, "ring slot bytes")?;
                let record_slot_bytes =
                    checked_mul(spec.record_floats, F32_BYTES, "record slot bytes")?;
                // Guard 32-bit CUDA indexing across batch_slots * delta_slots * per_slot_bytes.
                let _ = check_i32_index_product(
                    self.batch_slots,
                    spec.slots,
                    spec.ring_floats,
                    "recurrent ring elements",
                )?;
                let _ = check_i32_index_product(
                    self.batch_slots,
                    spec.slots,
                    ring_slot_bytes,
                    "recurrent ring bytes",
                )?;
                let _ = check_i32_index_product(
                    self.batch_slots,
                    spec.slots,
                    spec.record_floats,
                    "recurrent record elements",
                )?;
                let _ = check_i32_index_product(
                    self.batch_slots,
                    spec.slots,
                    record_slot_bytes,
                    "recurrent record bytes",
                )?;
                let rings_bytes = checked_mul(spec.slots, ring_slot_bytes, "rings total bytes")?;
                let records_bytes =
                    checked_mul(spec.slots, record_slot_bytes, "records total bytes")?;
                let rings = ByteSpan::new(cursor, rings_bytes, self.align)?;
                cursor = rings.aligned_end()?;
                let records = ByteSpan::new(cursor, records_bytes, self.align)?;
                cursor = records.aligned_end()?;
                let total_bytes = checked_add(rings_bytes, records_bytes, "recurrent exact bytes")?;
                let aligned_total_bytes = checked_add(
                    rings.aligned_bytes,
                    records.aligned_bytes,
                    "recurrent aligned bytes",
                )?;
                RecurrentLayout {
                    kind: spec.kind,
                    slots: spec.slots,
                    ring_floats: spec.ring_floats,
                    record_floats: spec.record_floats,
                    ring_slot_bytes,
                    record_slot_bytes,
                    rings,
                    records,
                    total_bytes,
                    aligned_total_bytes,
                }
            }
            _ => RecurrentLayout::empty(),
        };
        let accumulated_recurrent_slab = cursor;
        let _ = checked_mul(
            self.batch_slots,
            self.extra_fixed_bytes,
            "extra fixed state bytes",
        )?;
        let extra_fixed = ByteSpan::new(cursor, self.extra_fixed_bytes, self.align)?;
        cursor = extra_fixed.aligned_end()?;

        let mut attention = Vec::with_capacity(self.attention.len());
        let mut accumulated_kv_exact = 0usize;
        let mut accumulated_kv_slab = 0usize;
        let mut qsa_raw_rings_bytes = 0usize;

        for spec in &self.attention {
            spec.transform.validate_for_formats(
                spec.k_format,
                spec.v_format,
                spec.row_shape.head_dim,
            )?;
            if let Some(sliding) = spec.sliding {
                sliding.validate()?;
            }
            if spec.sliding.is_some() && spec.indexer.is_some() {
                return Err(EngError::BadRequest(
                    "step state layout: sliding-window attention cannot carry a QSA block indexer"
                        .to_owned(),
                ));
            }
            let physical_rows = spec.sliding.map_or(self.rows, |s| s.ring_capacity);
            let k_metrics = PlaneMetrics::compute(
                spec.k_format,
                spec.transform,
                spec.row_shape,
                physical_rows,
                self.batch_slots,
                self.align,
                "k standalone plane bytes",
            )?;
            let v_metrics = match spec.v_format {
                Some(vf) => PlaneMetrics::compute(
                    vf,
                    spec.transform,
                    spec.row_shape,
                    physical_rows,
                    self.batch_slots,
                    self.align,
                    "v standalone plane bytes",
                )?,
                None => PlaneMetrics::empty(),
            };
            let (index_key_bytes, raw_ring_bytes) = match spec.indexer {
                Some(indexer) => {
                    let keys = indexer.index_key_bytes(physical_rows)?;
                    let raw = indexer.raw_ring_bytes()?;
                    let _ = checked_mul(self.batch_slots, keys, "qsa standalone index keys")?;
                    let _ = checked_mul(self.batch_slots, raw, "qsa standalone raw ring")?;
                    (keys, raw)
                }
                None => (0, 0),
            };

            let k_codes = ByteSpan::new(cursor, k_metrics.codes_bytes, self.align)?;
            cursor = k_codes.aligned_end()?;
            let k_scales = ByteSpan::new(cursor, k_metrics.scales_bytes, self.align)?;
            cursor = k_scales.aligned_end()?;
            let v_codes = ByteSpan::new(cursor, v_metrics.codes_bytes, self.align)?;
            cursor = v_codes.aligned_end()?;
            let v_scales = ByteSpan::new(cursor, v_metrics.scales_bytes, self.align)?;
            cursor = v_scales.aligned_end()?;
            let index_keys = ByteSpan::new(cursor, index_key_bytes, self.align)?;
            cursor = index_keys.aligned_end()?;

            let exact_layer_bytes = checked_add(
                checked_add(
                    k_metrics.exact_bytes,
                    v_metrics.exact_bytes,
                    "layer exact kv bytes",
                )?,
                index_key_bytes,
                "layer exact kv + index key bytes",
            )?;
            let slab_layer_bytes = checked_add(
                checked_add(
                    k_metrics.slab_bytes,
                    v_metrics.slab_bytes,
                    "layer slab bytes",
                )?,
                index_keys.aligned_bytes,
                "layer slab + index key bytes",
            )?;
            accumulated_kv_exact =
                checked_add(accumulated_kv_exact, exact_layer_bytes, "total kv exact")?;
            accumulated_kv_slab =
                checked_add(accumulated_kv_slab, slab_layer_bytes, "total kv slab")?;
            qsa_raw_rings_bytes = checked_add(
                qsa_raw_rings_bytes,
                raw_ring_bytes,
                "total qsa raw rings bytes",
            )?;

            attention.push(AttentionVisitLayout {
                k_format: spec.k_format,
                v_format: spec.v_format,
                row_shape: spec.row_shape,
                sliding: spec.sliding,
                indexer: spec.indexer,
                transform: spec.transform,
                physical_rows,
                k_payload_bytes_per_row: k_metrics.payload_bytes_per_row,
                k_scale_bytes_per_row: k_metrics.scale_bytes_per_row,
                k_plane_hi_offset: k_metrics.plane_hi_offset,
                k_plane_scales_offset: k_metrics.plane_scales_offset,
                k_plane_sink_offset: k_metrics.plane_sink_offset,
                k_plane_bytes: k_metrics.plane_bytes,
                v_payload_bytes_per_row: v_metrics.payload_bytes_per_row,
                v_scale_bytes_per_row: v_metrics.scale_bytes_per_row,
                v_plane_hi_offset: v_metrics.plane_hi_offset,
                v_plane_scales_offset: v_metrics.plane_scales_offset,
                v_plane_sink_offset: v_metrics.plane_sink_offset,
                v_plane_bytes: v_metrics.plane_bytes,
                index_key_bytes,
                raw_ring_bytes,
                k_codes,
                k_scales,
                v_codes,
                v_scales,
                index_keys,
                exact_layer_bytes,
                slab_layer_bytes,
            });
        }

        let layout = StepStateLayout {
            rows: self.rows,
            batch_slots: self.batch_slots,
            align: self.align,
            recurrent,
            extra_fixed,
            qsa_raw_rings_bytes,
            attention,
            position_encoding: self.position_encoding,
            kv_exact_bytes: accumulated_kv_exact,
            kv_slab_bytes: accumulated_kv_slab,
            total_slab_bytes: cursor,
        };

        // Pass 2: independently recompute totals and fail closed on any drift.
        if accumulated_recurrent_slab != layout.recurrent.aligned_total_bytes {
            return Err(EngError::MemoryPlan(format!(
                "step state layout: recurrent slab drift (cursor {accumulated_recurrent_slab} != aligned {})",
                layout.recurrent.aligned_total_bytes
            )));
        }
        layout.verify_layout()?;
        Ok(layout)
    }
}

/// Validated state geometry for a model running on `family::step`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct StepStateLayout {
    rows: usize,
    batch_slots: usize,
    align: usize,
    recurrent: RecurrentLayout,
    extra_fixed: ByteSpan,
    qsa_raw_rings_bytes: usize,
    attention: Vec<AttentionVisitLayout>,
    position_encoding: Option<PositionEncoding>,
    kv_exact_bytes: usize,
    kv_slab_bytes: usize,
    total_slab_bytes: usize,
}

impl StepStateLayout {
    /// Starts building a layout with logical sequence capacity `rows`.
    pub(crate) fn builder(rows: usize) -> StepStateLayoutBuilder {
        StepStateLayoutBuilder {
            rows,
            batch_slots: 1,
            align: STATE_ALIGN,
            recurrent: None,
            extra_fixed_bytes: 0,
            attention: Vec::new(),
            position_encoding: None,
        }
    }

    /// Empty state layout (no recurrent or attention buffers) with logical capacity `rows`.
    pub(crate) fn empty(rows: usize) -> Result<Self, EngError> {
        Self::builder(rows).finalize()
    }

    /// Builds a validated per-visit state layout from a model's [`Recipe`] and [`FamilySpec`].
    ///
    /// Maps every `DeltaNet` visit to a recurrent slot derived from `spec.linear`. Maps every
    /// physical attention visit (`Full` or `Sliding`) to its own [`AttentionSpec`], excluding
    /// trailing `kv_shared_layers` that alias earlier physical caches. Each spec carries per-visit
    /// KV head count, head width (full layers take `global_heads_kv` and `global_head_dim`), KV
    /// format, and sliding window.
    #[cfg(test)]
    pub(crate) fn from_recipe(
        rows: usize,
        recipe: &Recipe,
        spec: &FamilySpec,
        kv_format: KvFormat,
        sliding_slack: usize,
    ) -> Result<Self, EngError> {
        recipe.validate()?;
        let mut builder = Self::builder(rows);
        let mut delta_slots = 0usize;
        let physical_limit = recipe
            .visits
            .len()
            .saturating_sub(spec.kv_shared_layers as usize);
        for (idx, visit) in recipe.visits.iter().enumerate() {
            match visit.mixer {
                AttentionKind::DeltaNet => {
                    delta_slots += 1;
                }
                AttentionKind::Full | AttentionKind::Sliding => {
                    if idx >= physical_limit {
                        continue;
                    }
                    let is_sliding = visit.mixer == AttentionKind::Sliding;
                    let (kv_heads, head_dim) = if is_sliding {
                        (spec.heads_kv, spec.head_dim)
                    } else {
                        (spec.full_heads_kv(), spec.full_head_dim())
                    };
                    let row_shape = KvRowShape {
                        heads_kv: u64::from(kv_heads),
                        head_dim: u64::from(head_dim),
                    };
                    let sliding = if is_sliding {
                        let window = spec.sliding_window as usize;
                        let cap = checked_add(window, sliding_slack, "sliding ring capacity")?;
                        Some(SlidingWindow::new(window, sliding_slack, cap)?)
                    } else {
                        None
                    };
                    builder = builder
                        .push_attention(AttentionSpec::uniform(kv_format, row_shape, sliding));
                }
                other => {
                    return Err(EngError::BadRequest(format!(
                        "step state layout: recipe visit {idx} uses unsupported mixer {other:?}"
                    )));
                }
            }
        }
        if delta_slots > 0 {
            let linear = spec.linear.ok_or_else(|| {
                EngError::BadRequest(format!(
                    "step state layout: {} has {delta_slots} DeltaNet visits but no linear spec",
                    spec.name
                ))
            })?;
            let conv_dim = 2 * (linear.key_heads as usize) * (linear.key_head_dim as usize)
                + (linear.value_heads as usize) * (linear.value_head_dim as usize);
            let ring_floats = checked_mul(
                conv_dim,
                (linear.conv_kernel as usize).saturating_sub(1),
                "recipe ring floats",
            )?;
            let record_floats = checked_mul(
                checked_mul(
                    linear.value_heads as usize,
                    linear.key_head_dim as usize,
                    "recipe record floats",
                )?,
                linear.value_head_dim as usize,
                "recipe record floats",
            )?;
            builder = builder.recurrent_with_kind(
                RecurrentKind::DeltaNet,
                delta_slots,
                ring_floats,
                record_floats,
            );
        }
        builder.finalize()
    }

    /// Builds a validated per-visit state layout directly from a shared-step layer recipe.
    ///
    /// Validates sequential recurrent and attention slot assignment across `layers`. Configures
    /// recurrent buffers from `recurrent` for layers with delta visits, and asks `attend_spec`
    /// for each attention visit's `(slot, &Scoring)` geometry.
    #[cfg(any(
        feature = "native-cuda",
        feature = "native-vulkan",
        all(feature = "native-metal", target_os = "macos", target_arch = "aarch64")
    ))]
    pub(crate) fn from_step_layers(
        rows: usize,
        layers: &[super::recipe::Layer],
        recurrent: Option<(RecurrentKind, usize, usize)>,
        attend_spec: impl FnMut(usize, &super::recipe::Scoring) -> Result<AttentionSpec, EngError>,
    ) -> Result<Self, EngError> {
        Self::from_visits(rows, layers, recurrent, attend_spec, true, false)
    }

    /// Builds a validated state layout from a layer recipe. Later attention visits may reuse an
    /// earlier physical attention slot (`slot < attend_slots`, for cross-layer shared KV such
    /// as Bolt / Gemma 4). Forward references and gaps are still refused.
    #[cfg(any(
        feature = "native-cuda",
        feature = "native-vulkan",
        all(feature = "native-metal", target_os = "macos", target_arch = "aarch64")
    ))]
    pub(crate) fn from_step_layers_shared(
        rows: usize,
        layers: &[super::recipe::Layer],
        recurrent: Option<(RecurrentKind, usize, usize)>,
        attend_spec: impl FnMut(usize, &super::recipe::Scoring) -> Result<AttentionSpec, EngError>,
    ) -> Result<Self, EngError> {
        Self::from_visits(rows, layers, recurrent, attend_spec, true, true)
    }

    /// Builds the state layout of a walk slice whose slots are numbered within the whole walk (one
    /// pass of a looped core). Each visit takes its slice position as its slot, letting measurement
    /// run without copying or renumbering the recipe.
    #[cfg(any(
        feature = "native-cuda",
        feature = "native-vulkan",
        all(feature = "native-metal", target_os = "macos", target_arch = "aarch64")
    ))]
    pub(crate) fn from_step_slice(
        rows: usize,
        layers: &[super::recipe::Layer],
        recurrent: Option<(RecurrentKind, usize, usize)>,
        attend_spec: impl FnMut(usize, &super::recipe::Scoring) -> Result<AttentionSpec, EngError>,
    ) -> Result<Self, EngError> {
        Self::from_visits(rows, layers, recurrent, attend_spec, false, false)
    }

    #[cfg(any(
        feature = "native-cuda",
        feature = "native-vulkan",
        all(feature = "native-metal", target_os = "macos", target_arch = "aarch64")
    ))]
    fn from_visits(
        rows: usize,
        layers: &[super::recipe::Layer],
        recurrent: Option<(RecurrentKind, usize, usize)>,
        mut attend_spec: impl FnMut(usize, &super::recipe::Scoring) -> Result<AttentionSpec, EngError>,
        declared_slots: bool,
        allow_shared_attend: bool,
    ) -> Result<Self, EngError> {
        let mut builder = Self::builder(rows);
        let mut delta_slots = 0usize;
        let mut saw_delta = false;
        let mut saw_mamba = false;
        let mut attend_slots = 0usize;
        let mut attend_kinds: Vec<std::mem::Discriminant<super::recipe::Scoring>> = Vec::new();
        for (visit, layer) in layers.iter().enumerate() {
            match &layer.mixer {
                super::recipe::Mixer::Delta { slot, .. } => {
                    if saw_mamba {
                        return Err(EngError::BadRequest(format!(
                            "step state layout: visit {visit} mixes delta and mamba slots"
                        )));
                    }
                    if declared_slots && *slot != delta_slots {
                        return Err(EngError::BadRequest(format!(
                            "step state layout: visit {visit} declares delta slot {slot}, expected {delta_slots}"
                        )));
                    }
                    saw_delta = true;
                    delta_slots += 1;
                }
                super::recipe::Mixer::Attend { scoring, slot } => {
                    if declared_slots && allow_shared_attend && *slot < attend_slots {
                        if attend_kinds[*slot] != std::mem::discriminant(scoring) {
                            return Err(EngError::BadRequest(format!(
                                "step state layout: visit {visit} shares attention slot {slot} with a different scoring kind"
                            )));
                        }
                        #[cfg(feature = "native-cuda")]
                        if matches!(
                            scoring,
                            super::recipe::Scoring::QkNorm {
                                shared_kv: false,
                                ..
                            }
                        ) {
                            return Err(EngError::BadRequest(format!(
                                "step state layout: visit {visit} reuses attention slot {slot} without shared_kv=true"
                            )));
                        }
                        continue;
                    }
                    if declared_slots && *slot != attend_slots {
                        return Err(EngError::BadRequest(format!(
                            "step state layout: visit {visit} declares attention slot {slot}, expected {attend_slots}"
                        )));
                    }
                    let spec = attend_spec(attend_slots, scoring)?;
                    builder = builder.push_attention(spec);
                    attend_kinds.push(std::mem::discriminant(scoring));
                    attend_slots += 1;
                }
                super::recipe::Mixer::Mamba { slot, .. } => {
                    if saw_delta {
                        return Err(EngError::BadRequest(format!(
                            "step state layout: visit {visit} mixes mamba and delta slots"
                        )));
                    }
                    if declared_slots && *slot != delta_slots {
                        return Err(EngError::BadRequest(format!(
                            "step state layout: visit {visit} declares mamba slot {slot}, expected {delta_slots}"
                        )));
                    }
                    saw_mamba = true;
                    delta_slots += 1;
                }
                super::recipe::Mixer::None => {}
            }
        }
        if delta_slots > 0 {
            let (kind, ring_floats, record_floats) = recurrent.ok_or_else(|| {
                EngError::BadRequest(format!(
                    "step state layout: recipe has {delta_slots} recurrent visits but no recurrent geometry"
                ))
            })?;
            if saw_mamba && kind != RecurrentKind::Mamba {
                return Err(EngError::BadRequest(format!(
                    "step state layout: mamba recipe requires RecurrentKind::Mamba, got {kind:?}"
                )));
            }
            if saw_delta && kind == RecurrentKind::Mamba {
                return Err(EngError::BadRequest(
                    "step state layout: delta recipe cannot use RecurrentKind::Mamba".into(),
                ));
            }
            builder = builder.recurrent_with_kind(kind, delta_slots, ring_floats, record_floats);
        }
        builder.finalize()
    }

    /// Total device bytes allocated by standalone buffers (`State::from_layout`). Includes
    /// recurrent rings and records, extra fixed state, and QSA raw rings. Also includes every
    /// attention visit's standalone K, optional V, and optional QSA indexer key plane.
    pub(crate) fn standalone_bytes(&self) -> Result<u64, EngError> {
        let mut total = (self.recurrent.total_bytes as u64)
            .checked_add(self.extra_fixed.bytes as u64)
            .and_then(|v| v.checked_add(self.qsa_raw_rings_bytes as u64))
            .ok_or_else(|| mem_overflow("standalone state bytes"))?;
        for visit in &self.attention {
            let layer_bytes = (visit.k_plane_bytes as u64)
                .checked_add(visit.v_plane_bytes as u64)
                .and_then(|v| v.checked_add(visit.index_key_bytes as u64))
                .ok_or_else(|| mem_overflow("standalone state bytes"))?;
            total = total
                .checked_add(layer_bytes)
                .ok_or_else(|| mem_overflow("standalone state bytes"))?;
        }
        Ok(total)
    }

    /// Logical sequence capacity in rows.
    pub(crate) fn rows(&self) -> usize {
        self.rows
    }

    /// Slab region alignment in bytes.
    pub(crate) fn align(&self) -> usize {
        self.align
    }

    /// Guarded batch slot multiplier.
    pub(crate) fn batch_slots(&self) -> usize {
        self.batch_slots
    }

    /// Whether the model carries non-pageable recurrent or auxiliary fixed state.
    pub(crate) fn has_recurrent(&self) -> bool {
        self.recurrent.slots > 0 || self.extra_fixed.bytes > 0 || self.qsa_raw_rings_bytes > 0
    }

    /// Recurrent state slab descriptor.
    pub(crate) fn recurrent(&self) -> &RecurrentLayout {
        &self.recurrent
    }

    /// Model-level auxiliary fixed state span (such as a PLE convolution ring).
    pub(crate) fn extra_fixed(&self) -> ByteSpan {
        self.extra_fixed
    }

    /// Sum of fixed open-block raw-key ring bytes across all QSA visits.
    pub(crate) fn qsa_raw_rings_bytes(&self) -> usize {
        self.qsa_raw_rings_bytes
    }

    /// Per-visit attention KV plane descriptors.
    pub(crate) fn attention(&self) -> &[AttentionVisitLayout] {
        &self.attention
    }

    /// Optional lineage-neutral position encoding bound to this layout.
    pub(crate) fn position_encoding(&self) -> Option<&PositionEncoding> {
        self.position_encoding.as_ref()
    }

    /// Exact recurrent payload bytes (rings + records, without alignment padding).
    pub(crate) fn recurrent_exact_bytes(&self) -> usize {
        self.recurrent.total_bytes
    }

    /// Alignment-rounded footprint of the recurrent slab.
    pub(crate) fn recurrent_slab_bytes(&self) -> usize {
        self.recurrent.aligned_total_bytes
    }

    /// Exact KV payload bytes across all attention visits (without alignment padding).
    pub(crate) fn kv_exact_bytes(&self) -> usize {
        self.kv_exact_bytes
    }

    /// Alignment-rounded footprint of all KV planes in the unified slab.
    pub(crate) fn kv_slab_bytes(&self) -> usize {
        self.kv_slab_bytes
    }

    /// Total alignment-rounded footprint of the unified state slab (recurrent + KV).
    pub(crate) fn total_slab_bytes(&self) -> usize {
        self.total_slab_bytes
    }

    /// Exact KV (plus pooled QSA indexer key) bytes per logical position across all visits.
    pub(crate) fn kv_bytes_per_position(&self) -> Result<u64, EngError> {
        self.kv_bytes_per_position_filtered(true)
    }

    /// Exact marginal KV (plus pooled QSA indexer key) bytes per logical position across linear
    /// (non-sliding) global visits only, immune to fixed-ring and subregion alignment aliasing.
    pub(crate) fn global_kv_bytes_per_position(&self) -> Result<u64, EngError> {
        self.kv_bytes_per_position_filtered(false)
    }

    fn kv_bytes_per_position_filtered(&self, include_sliding: bool) -> Result<u64, EngError> {
        let mut total = 0u64;
        for visit in &self.attention {
            if !include_sliding && visit.sliding.is_some() {
                continue;
            }
            let per_layer = visit_kv_bytes_per_position(
                visit.row_shape,
                visit.k_format,
                visit.v_format,
                visit.indexer,
            )?;
            total = total
                .checked_add(per_layer)
                .ok_or_else(|| mem_overflow("kv bytes per position"))?;
        }
        Ok(total)
    }

    /// Minimum uncached prompt tail required by this layout: at least 1 token, or the widest
    /// sliding visit's `window + slack`.
    pub(crate) fn min_leave_tail(&self) -> usize {
        let mut leave = 1usize;
        for visit in &self.attention {
            if let Some(sliding) = visit.sliding {
                let need = sliding.window.saturating_add(sliding.slack);
                leave = leave.max(need);
            }
        }
        leave
    }

    /// Independently recomputes expected recurrent and KV totals from the stored specs. Validates
    /// every region's offset, alignment, continuity and sum, failing closed on any drift.
    pub(crate) fn verify_layout(&self) -> Result<(), EngError> {
        let mut cursor = 0usize;
        let expected_rec_slab = self.verify_recurrent_layout(&mut cursor)?;
        let expected_extra_aligned = self.verify_extra_fixed_layout(&mut cursor)?;

        // Independent KV precomputation across all visits.
        let mut expected_kv_exact = 0usize;
        let mut expected_kv_slab = 0usize;
        let mut expected_qsa_raw_rings = 0usize;
        for (idx, visit) in self.attention.iter().enumerate() {
            let (layer_exact, layer_slab, expected_raw_bytes) =
                self.verify_attention_visit(idx, visit, &mut cursor)?;
            expected_kv_exact = checked_add(expected_kv_exact, layer_exact, "verify kv exact")?;
            expected_kv_slab = checked_add(expected_kv_slab, layer_slab, "verify kv slab")?;
            expected_qsa_raw_rings = checked_add(
                expected_qsa_raw_rings,
                expected_raw_bytes,
                "verify qsa raw rings",
            )?;
        }

        let expected_fixed_slab = checked_add(
            expected_rec_slab,
            expected_extra_aligned,
            "verify fixed slab",
        )?;
        let expected_total =
            checked_add(expected_fixed_slab, expected_kv_slab, "verify total slab")?;
        if self.kv_exact_bytes != expected_kv_exact
            || self.kv_slab_bytes != expected_kv_slab
            || self.qsa_raw_rings_bytes != expected_qsa_raw_rings
            || self.total_slab_bytes != expected_total
            || cursor != expected_total
        {
            return Err(EngError::MemoryPlan(format!(
                "step state layout: total drift (cursor {cursor}, recorded {}, expected {expected_total})",
                self.total_slab_bytes
            )));
        }
        Ok(())
    }

    fn verify_recurrent_layout(&self, cursor: &mut usize) -> Result<usize, EngError> {
        let expected_ring_bytes = if self.recurrent.slots == 0 {
            0
        } else {
            checked_mul(
                self.recurrent.slots,
                checked_mul(self.recurrent.ring_floats, F32_BYTES, "verify ring slot")?,
                "verify rings total",
            )?
        };
        let expected_record_bytes = if self.recurrent.slots == 0 {
            0
        } else {
            checked_mul(
                self.recurrent.slots,
                checked_mul(
                    self.recurrent.record_floats,
                    F32_BYTES,
                    "verify record slot",
                )?,
                "verify records total",
            )?
        };
        let expected_rec_exact = checked_add(
            expected_ring_bytes,
            expected_record_bytes,
            "verify recurrent exact",
        )?;
        let expected_ring_aligned = align_up(expected_ring_bytes, self.align)?;
        let expected_record_aligned = align_up(expected_record_bytes, self.align)?;
        let expected_rec_slab = checked_add(
            expected_ring_aligned,
            expected_record_aligned,
            "verify recurrent slab",
        )?;

        if self.recurrent.rings.offset != *cursor
            || self.recurrent.rings.bytes != expected_ring_bytes
            || self.recurrent.rings.aligned_bytes != expected_ring_aligned
        {
            return Err(EngError::MemoryPlan(
                "step state layout: recurrent rings span drifted from expected bounds".to_owned(),
            ));
        }
        *cursor = self.recurrent.rings.aligned_end()?;
        if self.recurrent.records.offset != *cursor
            || self.recurrent.records.bytes != expected_record_bytes
            || self.recurrent.records.aligned_bytes != expected_record_aligned
        {
            return Err(EngError::MemoryPlan(
                "step state layout: recurrent records span drifted from expected bounds".to_owned(),
            ));
        }
        *cursor = self.recurrent.records.aligned_end()?;
        if self.recurrent.total_bytes != expected_rec_exact
            || self.recurrent.aligned_total_bytes != expected_rec_slab
            || *cursor != expected_rec_slab
        {
            return Err(EngError::MemoryPlan(format!(
                "step state layout: recurrent totals drifted (exact {} vs {}, slab {} vs {})",
                self.recurrent.total_bytes,
                expected_rec_exact,
                self.recurrent.aligned_total_bytes,
                expected_rec_slab
            )));
        }
        Ok(expected_rec_slab)
    }

    fn verify_extra_fixed_layout(&self, cursor: &mut usize) -> Result<usize, EngError> {
        let expected_extra_aligned = align_up(self.extra_fixed.bytes, self.align)?;
        if self.extra_fixed.offset != *cursor
            || self.extra_fixed.aligned_bytes != expected_extra_aligned
        {
            return Err(EngError::MemoryPlan(
                "step state layout: extra_fixed span drifted from expected bounds".to_owned(),
            ));
        }
        *cursor = self.extra_fixed.aligned_end()?;
        Ok(expected_extra_aligned)
    }

    fn verify_visit_rows(&self, idx: usize, visit: &AttentionVisitLayout) -> Result<(), EngError> {
        if let Some(sliding) = visit.sliding {
            sliding.validate()?;
            if visit.indexer.is_some() {
                return Err(EngError::BadRequest(format!(
                    "step state layout: sliding visit {idx} cannot carry a QSA block indexer"
                )));
            }
            if visit.physical_rows != sliding.ring_capacity {
                return Err(EngError::MemoryPlan(format!(
                    "step state layout: sliding visit {idx} rows {} != ring capacity {}",
                    visit.physical_rows, sliding.ring_capacity
                )));
            }
        } else if visit.physical_rows != self.rows {
            return Err(EngError::MemoryPlan(format!(
                "step state layout: linear visit {idx} rows {} != layout rows {}",
                visit.physical_rows, self.rows
            )));
        }
        Ok(())
    }

    fn verify_attention_visit(
        &self,
        idx: usize,
        visit: &AttentionVisitLayout,
        cursor: &mut usize,
    ) -> Result<(usize, usize, usize), EngError> {
        self.verify_visit_rows(idx, visit)?;

        let k = PlaneMetrics::compute(
            visit.k_format,
            visit.transform,
            visit.row_shape,
            visit.physical_rows,
            self.batch_slots,
            self.align,
            "verify k standalone plane bytes",
        )?;
        let v = match visit.v_format {
            Some(vf) => PlaneMetrics::compute(
                vf,
                visit.transform,
                visit.row_shape,
                visit.physical_rows,
                self.batch_slots,
                self.align,
                "verify v standalone plane bytes",
            )?,
            None => PlaneMetrics::empty(),
        };
        let (idx_bytes, raw_bytes) = match visit.indexer {
            Some(indexer) => (
                indexer.index_key_bytes(visit.physical_rows)?,
                indexer.raw_ring_bytes()?,
            ),
            None => (0, 0),
        };
        let idx_aligned = align_up(idx_bytes, self.align)?;
        let expected = ExpectedVisitMetrics {
            k,
            v,
            idx_bytes,
            idx_aligned,
            raw_bytes,
        };
        verify_visit_plane_metrics(idx, visit, &expected)?;
        let (layer_exact, layer_slab) = verify_visit_spans(idx, visit, &expected, cursor)?;
        Ok((layer_exact, layer_slab, expected.raw_bytes))
    }

    /// Converts `committed_rows` of this layout into a [`SlabLayout`] for `kv_disk::DiskTier`.
    /// Leading object(s) are `ObjectRole::FixedState` for recurrent and auxiliary fixed buffers.
    /// Present fixed buffers larger than `FIXED_STATE_STRIPE_BYTES` are balanced-striped
    /// while spare slots remain. Following objects are `ObjectRole::Pages` per attention visit
    /// covering K, V, and optional QSA indexer key byte spans. While spare slots remain, those page
    /// objects are prefix-striped at `FIXED_STATE_STRIPE_BYTES`.
    pub(crate) fn slab_layout(&self, committed_rows: usize) -> Result<SlabLayout, EngError> {
        let mut layout = self.slab_layout_unstriped(committed_rows)?;
        layout.stripe_large_objects();
        Ok(layout)
    }

    /// Like [`Self::slab_layout`], but leaves objects unstriped so callers that prepend fixed
    /// state (such as `StateLayout::entry_slab`) run [`SlabLayout::stripe_large_objects`] once
    /// against the final combined object list and dependency cap.
    pub(crate) fn slab_layout_unstriped(
        &self,
        committed_rows: usize,
    ) -> Result<SlabLayout, EngError> {
        if committed_rows > self.rows {
            return Err(EngError::ContextLimit(format!(
                "step state layout: {committed_rows} committed rows exceed capacity {}",
                self.rows
            )));
        }
        let has_fixed_slab = self.recurrent.slots > 0 || self.extra_fixed.bytes > 0;
        let capacity = usize::from(has_fixed_slab) + self.attention.len();
        let mut objects = Vec::with_capacity(capacity);
        let mut roles = Vec::with_capacity(capacity);

        if has_fixed_slab {
            let mut runs = Vec::new();
            if self.recurrent.rings.bytes > 0 {
                runs.push(Run {
                    slab: self.recurrent.rings.offset,
                    bytes: self.recurrent.rings.bytes,
                });
            }
            if self.recurrent.records.bytes > 0 {
                runs.push(Run {
                    slab: self.recurrent.records.offset,
                    bytes: self.recurrent.records.bytes,
                });
            }
            if self.extra_fixed.bytes > 0 {
                runs.push(Run {
                    slab: self.extra_fixed.offset,
                    bytes: self.extra_fixed.bytes,
                });
            }
            objects.push(runs);
            roles.push(ObjectRole::FixedState {
                kind: self.recurrent.kind.record_role_kind(),
            });
        }

        for visit in &self.attention {
            objects.push(visit.slab_runs(committed_rows)?);
            roles.push(ObjectRole::Pages);
        }

        Ok(SlabLayout { objects, roles })
    }
}

/// Separate KV-block and recurrent-state checkpoint cadence plus fine prompt-tail boundary.
///
/// Pure-attention models can resume at any matched KV prefix up to `prompt_len - leave_tail`.
/// Hybrid models with non-pageable recurrent state can only resume at positions with an exact
/// recurrent state snapshot. They back off to the nearest earlier snapshot for a KV match past the
/// latest available state snapshot.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct CheckpointPlan {
    /// Tokens per KV cache block (e.g. 128 or 1,600).
    pub(crate) kv_block_tokens: usize,
    /// Recurrent state snapshot cadence in multiples of `kv_block_tokens` (0 allowed only with
    /// `has_recurrent` false).
    pub(crate) state_interval_blocks: usize,
    /// Whether the model carries non-pageable recurrent state.
    pub(crate) has_recurrent: bool,
    /// Optional fine prompt-tail boundary (e.g. 64 tokens) for capturing a closer tail snapshot.
    pub(crate) tail_granule: Option<usize>,
    /// Minimum prompt tokens left uncached at the end (`>= 1`, or `window + slack` for sliding
    /// attention).
    pub(crate) leave_tail: usize,
}

impl CheckpointPlan {
    /// Validates and constructs a [`CheckpointPlan`].
    pub(crate) fn new(
        kv_block_tokens: usize,
        state_interval_blocks: usize,
        has_recurrent: bool,
        tail_granule: Option<usize>,
        leave_tail: usize,
    ) -> Result<Self, EngError> {
        if kv_block_tokens == 0 {
            return Err(EngError::BadRequest(
                "checkpoint plan: kv_block_tokens must be at least 1".to_owned(),
            ));
        }
        if has_recurrent {
            if state_interval_blocks == 0 {
                return Err(EngError::BadRequest(
                    "checkpoint plan: state_interval_blocks must be at least 1 for recurrent models"
                        .to_owned(),
                ));
            }
            let _ = checked_mul(
                kv_block_tokens,
                state_interval_blocks,
                "recurrent checkpoint interval",
            )?;
        }
        if let Some(granule) = tail_granule
            && granule == 0
        {
            return Err(EngError::BadRequest(
                "checkpoint plan: tail_granule must be at least 1".to_owned(),
            ));
        }
        if leave_tail == 0 {
            return Err(EngError::BadRequest(
                "checkpoint plan: leave_tail must be at least 1".to_owned(),
            ));
        }
        Ok(Self {
            kv_block_tokens,
            state_interval_blocks,
            has_recurrent,
            tail_granule,
            leave_tail,
        })
    }

    /// Builds a [`CheckpointPlan`] with `has_recurrent` and `leave_tail` derived from `layout`.
    pub(crate) fn for_layout(
        layout: &StepStateLayout,
        kv_block_tokens: usize,
        state_interval_blocks: usize,
        tail_granule: Option<usize>,
    ) -> Result<Self, EngError> {
        Self::new(
            kv_block_tokens,
            state_interval_blocks,
            layout.has_recurrent(),
            tail_granule,
            layout.min_leave_tail(),
        )
    }

    /// Tokens between periodic recurrent state snapshots, or `None` for pure-attention models.
    pub(crate) fn state_interval_tokens(&self) -> Option<usize> {
        if self.has_recurrent {
            self.kv_block_tokens.checked_mul(self.state_interval_blocks)
        } else {
            None
        }
    }

    /// Fine tail checkpoint position for a prompt of `prompt_len` tokens: the largest positive
    /// multiple of `tail_granule` that leaves at least `leave_tail` tokens uncached.
    pub(crate) fn fine_tail_cut(&self, prompt_len: usize) -> Option<usize> {
        let granule = self.tail_granule?;
        let usable = prompt_len.saturating_sub(self.leave_tail);
        let cut = (usable / granule) * granule;
        (cut > 0).then_some(cut)
    }

    /// All planned recurrent checkpoint positions for a prompt of `prompt_len` tokens (periodic
    /// intervals plus the optional fine tail boundary), in strictly increasing order.
    pub(crate) fn planned_state_checkpoints(&self, prompt_len: usize) -> Vec<usize> {
        if !self.has_recurrent {
            return Vec::new();
        }
        let usable = prompt_len.saturating_sub(self.leave_tail);
        let mut points = self.chunk_breaks(0, usable);
        if let Some(tail) = self.fine_tail_cut(prompt_len)
            && tail <= usable
            && points.last().copied() != Some(tail)
        {
            points.push(tail);
            points.sort_unstable();
            points.dedup();
        }
        points
    }

    /// Two-part prefix hit selection: largest valid resume position
    /// `<= min(kv_hit_tokens, prompt_len - leave_tail)`.
    ///
    /// Pure-attention models resume directly at `min(kv_hit_tokens, prompt_len - leave_tail)`.
    /// Models with recurrent layers resume at the largest position in `available_state_positions`
    /// at or below that ceiling. They back off to an earlier snapshot as needed, or to 0 with no
    /// fitting snapshot.
    pub(crate) fn valid_hit(
        &self,
        kv_hit_tokens: usize,
        available_state_positions: &[usize],
        prompt_len: usize,
    ) -> usize {
        let ceiling = kv_hit_tokens.min(prompt_len.saturating_sub(self.leave_tail));
        if ceiling == 0 {
            return 0;
        }
        if !self.has_recurrent {
            return ceiling;
        }
        available_state_positions
            .iter()
            .copied()
            .filter(|&pos| pos > 0 && pos <= ceiling)
            .max()
            .unwrap_or(0)
    }

    /// Forced chunk boundary positions in `(start_pos, end_pos]` aligned to periodic recurrent
    /// snapshot points. Cold prefill from 0 and cached prefill from any snapshot point thus take
    /// identical chunk cuts over their shared suffix.
    pub(crate) fn chunk_breaks(&self, start_pos: usize, end_pos: usize) -> Vec<usize> {
        let Some(stride) = self.state_interval_tokens() else {
            return Vec::new();
        };
        if end_pos <= start_pos {
            return Vec::new();
        }
        let mut breaks = Vec::new();
        let Some(next_multiple) = (start_pos / stride)
            .checked_add(1)
            .and_then(|k| k.checked_mul(stride))
        else {
            return breaks;
        };
        let mut pos = next_multiple;
        while pos <= end_pos {
            breaks.push(pos);
            match pos.checked_add(stride) {
                Some(next) => pos = next,
                None => break,
            }
        }
        breaks
    }

    /// Like [`Self::chunk_breaks`], also inserting the configured fine prompt-tail boundary
    /// strictly inside `(start_pos, end_pos]`.
    pub(crate) fn chunk_breaks_for_prompt(
        &self,
        start_pos: usize,
        end_pos: usize,
        prompt_len: usize,
    ) -> Vec<usize> {
        let mut breaks = self.chunk_breaks(start_pos, end_pos);
        if self.has_recurrent
            && let Some(tail) = self.fine_tail_cut(prompt_len)
            && tail > start_pos
            && tail <= end_pos
            && !breaks.contains(&tail)
        {
            breaks.push(tail);
            breaks.sort_unstable();
        }
        breaks
    }

    /// Splits `[start_pos, end_pos)` into `(lo, hi)` prefill chunks of at most `max_chunk_rows`
    /// tokens, forcing a chunk end at every position returned by [`Self::chunk_breaks`].
    pub(crate) fn chunk_ranges(
        &self,
        start_pos: usize,
        end_pos: usize,
        max_chunk_rows: usize,
    ) -> Result<Vec<(usize, usize)>, EngError> {
        if max_chunk_rows == 0 {
            return Err(EngError::BadRequest(
                "checkpoint plan: max_chunk_rows must be at least 1".to_owned(),
            ));
        }
        if end_pos <= start_pos {
            return Ok(Vec::new());
        }
        let mut stops = self.chunk_breaks(start_pos, end_pos);
        if stops.last().copied() != Some(end_pos) {
            stops.push(end_pos);
        }
        let mut ranges = Vec::new();
        let mut cursor = start_pos;
        for stop in stops {
            while cursor < stop {
                let next = cursor.saturating_add(max_chunk_rows).min(stop);
                ranges.push((cursor, next));
                cursor = next;
            }
        }
        Ok(ranges)
    }

    /// Whether a snapshot captured at `snap_fed` with its first stored row at `first_stored_row`
    /// can restore a visit at `target_fed` (`<= snap_fed`).
    ///
    /// Recurrent state is strictly exact-restore-only (`target_fed == snap_fed`). A windowed visit
    /// allows a shortened restore only while its stored range `[first_stored_row, snap_fed)` still
    /// covers the entire shortened window `[target_fed.saturating_sub(window), target_fed)`.
    pub(crate) fn can_shorten_restore(
        first_stored_row: usize,
        snap_fed: usize,
        target_fed: usize,
        window: Option<usize>,
        has_recurrent: bool,
    ) -> bool {
        if target_fed > snap_fed {
            return false;
        }
        if target_fed == snap_fed {
            return true;
        }
        if has_recurrent {
            return false;
        }
        match window {
            None => first_stored_row == 0,
            Some(w) => first_stored_row <= target_fed.saturating_sub(w),
        }
    }

    /// Instance method matching [`Self::can_shorten_restore`] with this plan's `has_recurrent`.
    pub(crate) fn allows_shortened_restore(
        &self,
        first_stored_row: usize,
        snap_fed: usize,
        target_fed: usize,
        window: Option<usize>,
    ) -> bool {
        Self::can_shorten_restore(
            first_stored_row,
            snap_fed,
            target_fed,
            window,
            self.has_recurrent,
        )
    }
}

/// Deterministic SHA-256 content checksum over a kept state's committed rows and byte parts.
///
/// Encodes domain tag, row count, part count, and each part's byte length with its content.
/// Boundary shifts, truncation, stale bytes, or partial writes thus always change the digest.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct PoisonChecksum {
    pub(crate) digest: [u8; 32],
    pub(crate) total_bytes: u64,
    pub(crate) rows: usize,
}

impl PoisonChecksum {
    /// Computes the checksum of `rows` and `parts`.
    pub(crate) fn compute(rows: usize, parts: &[&[u8]]) -> Self {
        let mut hasher = Sha256::new();
        hasher.update(CHECKSUM_DOMAIN);
        hasher.update((rows as u64).to_le_bytes());
        hasher.update((parts.len() as u64).to_le_bytes());
        let mut total_bytes = 0u64;
        for part in parts {
            let len = part.len() as u64;
            hasher.update(len.to_le_bytes());
            hasher.update(part);
            total_bytes = total_bytes.saturating_add(len);
        }
        Self {
            digest: hasher.finalize().into(),
            total_bytes,
            rows,
        }
    }

    /// Computes the checksum of a [`Kept`] running-state snapshot.
    pub(crate) fn compute_kept(kept: &Kept) -> Self {
        let slices: Vec<&[u8]> = kept.parts.iter().map(Vec::as_slice).collect();
        Self::compute(kept.rows, &slices)
    }

    /// Validates that `rows` and `parts` match this checksum.
    pub(crate) fn verify(&self, rows: usize, parts: &[&[u8]]) -> Result<(), EngError> {
        let actual = Self::compute(rows, parts);
        if actual != *self {
            return Err(EngError::Checkpoint(format!(
                "step state checksum mismatch: expected rows={} bytes={}, got rows={} bytes={}",
                self.rows, self.total_bytes, actual.rows, actual.total_bytes
            )));
        }
        Ok(())
    }

    /// Validates that `kept` matches this checksum.
    pub(crate) fn verify_kept(&self, kept: &Kept) -> Result<(), EngError> {
        let slices: Vec<&[u8]> = kept.parts.iter().map(Vec::as_slice).collect();
        self.verify(kept.rows, &slices)
    }

    /// Fills `buf` with [`POISON_BYTE`].
    pub(crate) fn poison_fill(buf: &mut [u8]) {
        buf.fill(POISON_BYTE);
    }

    /// Fills every buffer in `parts` with [`POISON_BYTE`].
    pub(crate) fn poison_fill_parts(parts: &mut [Vec<u8>]) {
        for part in parts {
            Self::poison_fill(part);
        }
    }

    /// Poison-fills fresh destination buffers matching `original`'s lengths and invokes `roundtrip`
    /// to populate them. Validates both SHA-256 checksum and byte-for-byte equality so zero stale
    /// or partial bytes survive unnoticed.
    pub(crate) fn verify_poison_roundtrip(
        rows: usize,
        original: &[&[u8]],
        mut roundtrip: impl FnMut(&mut [Vec<u8>]) -> Result<(), EngError>,
    ) -> Result<Self, EngError> {
        let expected = Self::compute(rows, original);
        let mut dst: Vec<Vec<u8>> = original
            .iter()
            .map(|part| vec![POISON_BYTE; part.len()])
            .collect();
        Self::poison_fill_parts(&mut dst);
        roundtrip(&mut dst)?;
        let slices: Vec<&[u8]> = dst.iter().map(Vec::as_slice).collect();
        expected.verify(rows, &slices)?;
        if slices.len() != original.len()
            || slices.iter().zip(original).any(|(got, want)| got != want)
        {
            return Err(EngError::Checkpoint(
                "step state poison round-trip bytes differed from original".to_owned(),
            ));
        }
        Ok(expected)
    }
}

struct ExpectedVisitMetrics {
    k: PlaneMetrics,
    v: PlaneMetrics,
    idx_bytes: usize,
    idx_aligned: usize,
    raw_bytes: usize,
}

fn verify_visit_plane_metrics(
    idx: usize,
    visit: &AttentionVisitLayout,
    expected: &ExpectedVisitMetrics,
) -> Result<(), EngError> {
    let k = &expected.k;
    let v = &expected.v;
    if visit.k_payload_bytes_per_row != k.payload_bytes_per_row
        || visit.k_scale_bytes_per_row != k.scale_bytes_per_row
        || visit.k_plane_scales_offset != k.plane_scales_offset
        || visit.k_plane_bytes != k.plane_bytes
        || visit.v_payload_bytes_per_row != v.payload_bytes_per_row
        || visit.v_scale_bytes_per_row != v.scale_bytes_per_row
        || visit.v_plane_scales_offset != v.plane_scales_offset
        || visit.v_plane_bytes != v.plane_bytes
        || visit.index_key_bytes != expected.idx_bytes
        || visit.raw_ring_bytes != expected.raw_bytes
    {
        return Err(EngError::MemoryPlan(format!(
            "step state layout: visit {idx} per-plane metrics drifted from specs"
        )));
    }
    Ok(())
}

fn verify_visit_spans(
    idx: usize,
    visit: &AttentionVisitLayout,
    expected: &ExpectedVisitMetrics,
    cursor: &mut usize,
) -> Result<(usize, usize), EngError> {
    let layer_exact = checked_add(
        checked_add(
            expected.k.exact_bytes,
            expected.v.exact_bytes,
            "verify layer exact",
        )?,
        expected.idx_bytes,
        "verify layer exact + idx",
    )?;
    let layer_slab = checked_add(
        checked_add(
            expected.k.slab_bytes,
            expected.v.slab_bytes,
            "verify layer slab",
        )?,
        expected.idx_aligned,
        "verify layer slab + idx",
    )?;

    for (span, expected_bytes, expected_aligned, name) in [
        (
            visit.k_codes,
            expected.k.codes_bytes,
            expected.k.codes_aligned,
            "k_codes",
        ),
        (
            visit.k_scales,
            expected.k.scales_bytes,
            expected.k.scales_aligned,
            "k_scales",
        ),
        (
            visit.v_codes,
            expected.v.codes_bytes,
            expected.v.codes_aligned,
            "v_codes",
        ),
        (
            visit.v_scales,
            expected.v.scales_bytes,
            expected.v.scales_aligned,
            "v_scales",
        ),
        (
            visit.index_keys,
            expected.idx_bytes,
            expected.idx_aligned,
            "index_keys",
        ),
    ] {
        if span.offset != *cursor
            || span.bytes != expected_bytes
            || span.aligned_bytes != expected_aligned
        {
            return Err(EngError::MemoryPlan(format!(
                "step state layout: visit {idx} {name} drifted (offset {} expected {}, bytes {} expected {expected_bytes})",
                span.offset, *cursor, span.bytes
            )));
        }
        *cursor = span.aligned_end()?;
    }
    if visit.exact_layer_bytes != layer_exact || visit.slab_layer_bytes != layer_slab {
        return Err(EngError::MemoryPlan(format!(
            "step state layout: visit {idx} totals drifted (exact {} vs {layer_exact}, slab {} vs {layer_slab})",
            visit.exact_layer_bytes, visit.slab_layer_bytes
        )));
    }
    Ok((layer_exact, layer_slab))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::family::spec::KvDonorTopology;

    fn hybrid_row() -> KvRowShape {
        KvRowShape {
            heads_kv: 2,
            head_dim: 256,
        }
    }

    /// d3, item 7: the row travels the shared contract end to end — into the profile, into the
    /// profile's digest, into the identity and into the per-request receipt. What this does *not*
    /// show is a production reporter: `process_identity()` (`family/execution_identity.rs`)
    /// builds its identity once from the hardware capability record with the refusals named by
    /// then, and no code fills the decisions in afterwards, so a served `/v1/system` block
    /// carries only a profile digest that reflects those refusals today. The contract carries the row; the reporting of a
    /// loaded executor is the missing piece, and it belongs to the execution-identity owner.
    #[test]
    fn the_sparse_decision_travels_the_execution_profile_identity_and_receipt() {
        use crate::family::execution_identity::{
            BuildIdentity, ExecutionIdentity, ExecutionProfile, PreparedTerms,
        };
        use crate::family::hardware_capability::StaticCapability;

        let row = QsaIndexerSpec::new(4, 128)
            .expect("the Qwen4 geometry")
            .decision(10);
        let build = BuildIdentity::of_this_build();
        let hardware = StaticCapability::of_this_process();
        let bare = ExecutionProfile::new(build.clone(), Vec::new(), hardware.clone());
        let with_row = ExecutionProfile::new(build, vec![row], hardware);
        assert_ne!(
            bare.digest, with_row.digest,
            "the row is part of the profile's identity digest"
        );

        let json = serde_json::to_value(&with_row).expect("a profile serializes");
        assert_eq!(json["decisions"][0]["name"], "attention scoring");
        assert_eq!(
            json["decisions"][0]["numerics"], "tolerance",
            "a tolerance decision contributes a numeric term"
        );
        assert_eq!(json["decisions"][0]["scope"], "shape_class");

        let identity = ExecutionIdentity::new(&with_row, &[], PreparedTerms::default());
        assert_eq!(identity.profile_digest, with_row.digest);
        let receipt = identity.receipt(serde_json::json!({}), PreparedTerms::default(), None);
        let receipt_json = serde_json::to_value(&receipt).expect("a receipt serializes");
        assert_eq!(
            receipt_json["identity"], identity.digest,
            "the request receipt names the identity that carries the row"
        );
    }

    /// d3: the sparse visit's planned decision is a shared row, and a plan without an indexer
    /// produces none — a dense visit has no indexer to decide about.
    #[test]
    fn a_sparse_visit_reports_its_planned_decision_as_a_shared_row() {
        use crate::family::plan_decision::{PlanFixity, PlanNumerics, PlanScope, PlanSource};

        let spec = QsaIndexerSpec::new(4, 128).expect("the Qwen4 geometry");
        let row = spec.decision(10);
        assert_eq!(row.name, "attention scoring");
        assert!(row.chosen.contains("10 visits"), "{}", row.chosen);
        assert!(row.chosen.contains("4 positions"), "{}", row.chosen);
        assert!(
            row.chosen.contains("128 f32"),
            "the pooled key's width is named: {}",
            row.chosen
        );
        // 128 f32 per pooled key, one key per four positions: 128 B per position per visit.
        assert_eq!(row.vram_bytes, Some(10 * 128));
        assert_eq!(row.fixed_at, PlanFixity::Load);
        assert_eq!(row.scope, PlanScope::ShapeClass);
        assert_eq!(row.source, PlanSource::Measured);
        assert_eq!(row.numerics, PlanNumerics::Tolerance);
        assert_eq!(row.alternatives.len(), 1);
        assert_eq!(row.alternatives[0].verdict, "does not fit");
        assert!(
            row.alternatives[0].reason.contains("128 B per position"),
            "the refused alternative carries its cost: {}",
            row.alternatives[0].reason
        );

        // A one-position block pools every position, so the row's own number follows the ratio.
        let unit = QsaIndexerSpec::new(1, 64).expect("a unit ratio");
        assert_eq!(unit.decision(1).vram_bytes, Some(64 * 4));
    }

    /// Item 2's block-rounding half, on the host: the pooled key plane is a whole number of
    /// `ratio`-position blocks, so positions inside an open block cost no extra backing and the
    /// plane never prices a partial key.
    #[test]
    fn the_pooled_key_plane_is_block_rounded_and_flat_inside_a_block() {
        let spec = QsaIndexerSpec::new(4, 128).expect("the Qwen4 geometry");
        for positions in [0usize, 1, 3, 4, 5, 4_096, 4_097, 4_100] {
            assert_eq!(
                spec.cap_blocks(positions),
                positions.div_ceil(4),
                "blocks cover {positions} positions"
            );
        }
        // Inside one open block the backing does not move: three positions cost what four do.
        assert_eq!(
            spec.index_key_bytes(4_097).unwrap(),
            spec.index_key_bytes(4_100).unwrap(),
            "an open block's partial rows cost no extra backing"
        );
        assert!(
            spec.index_key_bytes(4_101).unwrap() > spec.index_key_bytes(4_100).unwrap(),
            "the next block does cost another key"
        );
        // And one key is `idx_dim` f32 wide, so the plane is blocks x width.
        assert_eq!(
            spec.index_key_bytes(4).unwrap(),
            128 * 4,
            "one block of one key at the declared width"
        );
    }

    #[test]
    fn f16_and_int8_g32_layout_parity_and_standalone_bytes() {
        let rows = 4_096;
        let shape = hybrid_row();
        let f16 = StepStateLayout::builder(rows)
            .recurrent(24, 3 * 2048, 32 * 128 * 128)
            .attention_uniform(8, KvFormat::F16, shape, None)
            .finalize()
            .unwrap();
        let q8 = StepStateLayout::builder(rows)
            .recurrent(24, 3 * 2048, 32 * 128 * 128)
            .attention_uniform(8, KV_INT8_G32, shape, None)
            .finalize()
            .unwrap();

        // Recurrent slab is identical across KV formats.
        assert_eq!(f16.recurrent(), q8.recurrent());
        assert_eq!(
            f16.recurrent_exact_bytes(),
            24 * (3 * 2048 + 32 * 128 * 128) * 4
        );
        assert_eq!(
            f16.recurrent().ring_slot_offset(5).unwrap(),
            5 * 3 * 2048 * 4
        );
        assert_eq!(
            f16.recurrent().record_slot_offset(5).unwrap(),
            5 * 32 * 128 * 128 * 4
        );
        assert!(f16.recurrent().ring_slot_offset(24).is_err());

        // Per-position bytes match KvFormat single source of truth.
        assert_eq!(
            f16.kv_bytes_per_position().unwrap(),
            8 * KvFormat::F16.layer_position_bytes(shape).unwrap()
        );
        assert_eq!(
            q8.kv_bytes_per_position().unwrap(),
            8 * KV_INT8_G32.layer_position_bytes(shape).unwrap()
        );
        // F16: 2*256*2 = 1024 B/plane/row; Int8G32: 512 codes + 32 scales = 544 B/plane/row.
        assert_eq!(f16.attention()[0].uniform_format(), Some(KvFormat::F16));
        assert_eq!(f16.attention()[0].k_payload_bytes_per_row, 1_024);
        assert_eq!(f16.attention()[0].k_scale_bytes_per_row, 0);
        assert_eq!(f16.attention()[0].v_payload_bytes_per_row, 1_024);
        assert_eq!(q8.attention()[0].uniform_format(), Some(KV_INT8_G32));
        assert_eq!(q8.attention()[0].k_payload_bytes_per_row, 512);
        assert_eq!(q8.attention()[0].k_scale_bytes_per_row, 32);
        assert_eq!(q8.attention()[0].v_payload_bytes_per_row, 512);
        assert_eq!(q8.attention()[0].v_scale_bytes_per_row, 32);
        assert!(!f16.attention()[0].has_scales());
        assert!(!f16.attention()[0].has_k_scales());
        assert!(!f16.attention()[0].has_v_scales());
        assert!(q8.attention()[0].has_scales());
        assert!(q8.attention()[0].has_k_scales());
        assert!(q8.attention()[0].has_v_scales());

        // Standalone per-visit buffer sizing matches exact expected geometry for step::State.
        assert_eq!(f16.attention()[0].k_plane_bytes, rows * 2 * 256 * 2);
        assert_eq!(f16.attention()[0].v_plane_bytes, rows * 2 * 256 * 2);
        assert_eq!(
            f16.standalone_bytes().unwrap(),
            f16.recurrent_exact_bytes() as u64 + 8 * 2 * (rows * 2 * 256 * 2) as u64
        );
        // For 4096 rows, codes = 2 MiB and scales = 128 KiB.
        assert_eq!(q8.attention()[0].k_plane_bytes, rows * 512 + rows * 32);
        assert_eq!(q8.attention()[0].k_plane_scales_offset, rows * 512);
        assert_eq!(q8.attention()[0].v_plane_scales_offset, rows * 512);
        assert_eq!(
            q8.standalone_bytes().unwrap(),
            q8.recurrent_exact_bytes() as u64 + 8 * 2 * (rows * (512 + 32)) as u64
        );
    }

    #[test]
    fn standalone_plane_layout_matches_attend_at_all_row_counts() {
        for (heads_kv, head_dim) in [(2usize, 256usize), (2, 64), (4, 128), (1, 512)] {
            let shape = KvRowShape {
                heads_kv: heads_kv as u64,
                head_dim: head_dim as u64,
            };
            for rows in [0usize, 1, 2, 5, 8, 16, 31, 32, 33, 64, 4_096] {
                let (f16_so, f16_bytes) =
                    standalone_plane_layout(KvFormat::F16, shape, rows).unwrap();
                assert_eq!(f16_bytes, rows * heads_kv * head_dim * 2);
                assert_eq!(f16_so, f16_bytes);

                let (q8_so, q8_bytes) = standalone_plane_layout(KV_INT8_G32, shape, rows).unwrap();
                let want_q8_so = (rows * heads_kv * head_dim).next_multiple_of(16);
                let want_q8_bytes = want_q8_so + rows * heads_kv * (head_dim / 32) * 2;
                assert_eq!(q8_so, want_q8_so);
                assert_eq!(q8_bytes, want_q8_bytes);

                #[cfg(any(
                    feature = "native-cuda",
                    all(feature = "native-metal", target_os = "macos", target_arch = "aarch64")
                ))]
                {
                    assert_eq!(
                        f16_bytes,
                        super::super::attend::plane_bytes(rows, heads_kv, head_dim, false)
                    );
                    assert_eq!(
                        q8_so,
                        super::super::attend::plane_scales_offset(rows, heads_kv, head_dim)
                    );
                    assert_eq!(
                        q8_bytes,
                        super::super::attend::plane_bytes(rows, heads_kv, head_dim, true)
                    );
                }
            }
        }
    }

    #[test]
    fn from_recipe_derives_qwen36_and_bolt_e4b_layouts() {
        use crate::family::spec::{NEMOTRON_BOLT_E4B, QWEN3_6_35B_A3B};

        let qwen_recipe = Recipe::from_spec(&QWEN3_6_35B_A3B).unwrap();
        let qwen =
            StepStateLayout::from_recipe(4_096, &qwen_recipe, &QWEN3_6_35B_A3B, KV_INT8_G32, 0)
                .unwrap();
        assert_eq!(qwen.recurrent().kind, RecurrentKind::DeltaNet);
        assert_eq!(qwen.recurrent().slots, 30);
        assert_eq!(qwen.recurrent().rings.bytes, 2_949_120);
        assert_eq!(qwen.recurrent().records.bytes, 62_914_560);
        assert_eq!(qwen.attention().len(), 10);
        for visit in qwen.attention() {
            assert_eq!(visit.k_format, KV_INT8_G32);
            assert_eq!(visit.v_format, Some(KV_INT8_G32));
            assert_eq!(
                visit.row_shape,
                KvRowShape {
                    heads_kv: 2,
                    head_dim: 256
                }
            );
            assert_eq!(visit.sliding, None);
            assert_eq!(visit.physical_rows, 4_096);
        }

        let bolt_recipe = Recipe::from_spec(&NEMOTRON_BOLT_E4B).unwrap();
        let bolt =
            StepStateLayout::from_recipe(4_096, &bolt_recipe, &NEMOTRON_BOLT_E4B, KV_INT8_G32, 64)
                .unwrap();
        assert!(!bolt.has_recurrent());
        assert_eq!(bolt.attention().len(), 24);
        let full_count = bolt
            .attention()
            .iter()
            .filter(|v| v.sliding.is_none())
            .count();
        let swa_count = bolt
            .attention()
            .iter()
            .filter(|v| v.sliding.is_some())
            .count();
        assert_eq!(full_count, 4);
        assert_eq!(swa_count, 20);
        for visit in bolt.attention() {
            if let Some(sw) = visit.sliding {
                assert_eq!(
                    visit.row_shape,
                    KvRowShape {
                        heads_kv: 2,
                        head_dim: 256
                    }
                );
                assert_eq!(sw.window, 512);
                assert_eq!(sw.ring_capacity, 576);
                assert_eq!(visit.physical_rows, 576);
            } else {
                assert_eq!(
                    visit.row_shape,
                    KvRowShape {
                        heads_kv: 2,
                        head_dim: 512
                    }
                );
                assert_eq!(visit.physical_rows, 4_096);
            }
        }
    }

    #[test]
    fn from_recipe_gives_the_full_layers_their_own_kv_heads() {
        use crate::family::spec::GEMMA4_31B_IT;

        let recipe = Recipe::from_spec(&GEMMA4_31B_IT).unwrap();
        let layout =
            StepStateLayout::from_recipe(4_096, &recipe, &GEMMA4_31B_IT, KvFormat::F16, 64)
                .unwrap();
        assert!(!layout.has_recurrent());
        assert_eq!(layout.attention().len(), 60);
        let full = layout
            .attention()
            .iter()
            .filter(|visit| visit.sliding.is_none())
            .count();
        assert_eq!(full, 10);
        for visit in layout.attention() {
            let head_dim = if visit.sliding.is_none() { 512 } else { 256 };
            let heads_kv = if visit.sliding.is_none() { 4 } else { 16 };
            assert_eq!(visit.row_shape, KvRowShape { heads_kv, head_dim });
            if let Some(window) = &visit.sliding {
                assert_eq!(window.window, 1_024);
            } else {
                assert_eq!(visit.physical_rows, 4_096);
            }
        }
    }

    #[test]
    fn slot_rings_validate_only_local_layers_and_preserve_recipe_order() {
        let mask = [false, true, false, true];
        let rings = SlidingWindow::per_slot("test", &mask, 513, 15).unwrap();
        let local = Some(SlidingWindow::new(513, 15, 528).unwrap());
        assert_eq!(rings, [None, local, None, local]);
        assert_eq!(
            SlidingWindow::per_slot("test", &[false], 1, usize::MAX).unwrap(),
            [None]
        );
        assert!(matches!(
            SlidingWindow::per_slot("test", &mask, 0, 0),
            Err(EngError::BadRequest(_))
        ));
        assert!(matches!(
            SlidingWindow::per_slot("test", &mask, 1, usize::MAX),
            Err(EngError::Checkpoint(message))
                if message == "test: sliding window plus slack overflows usize"
        ));
    }

    #[test]
    fn swa_ring_capacity_slack_validation_enforces_window_plus_slack() {
        // Exact boundary W + B = 512 + 16 = 528 is accepted.
        let ok = SlidingWindow::new(512, 16, 528).unwrap();
        let layout = StepStateLayout::builder(32_768)
            .attention_uniform(4, KV_INT8_G32, hybrid_row(), Some(ok))
            .finalize()
            .unwrap();
        assert_eq!(layout.attention()[0].physical_rows, 528);
        assert_eq!(layout.rows(), 32_768);
        assert_eq!(layout.min_leave_tail(), 528);

        // One row short (527 < 512 + 16) is refused.
        let err = SlidingWindow::new(512, 16, 527).unwrap_err();
        assert!(matches!(err, EngError::BadRequest(_)));

        // Direct struct passed to builder is also refused by finalize().
        let bad = SlidingWindow {
            window: 512,
            slack: 16,
            ring_capacity: 527,
        };
        let err = StepStateLayout::builder(32_768)
            .attention_uniform(1, KvFormat::F16, hybrid_row(), Some(bad))
            .finalize()
            .unwrap_err();
        assert!(matches!(err, EngError::BadRequest(_)));

        // Zero window is refused.
        assert!(matches!(
            SlidingWindow::new(0, 8, 64),
            Err(EngError::BadRequest(_))
        ));
    }

    #[test]
    fn finalize_and_verify_layout_detect_drift_fail_closed() {
        let base = StepStateLayout::builder(1_024)
            .recurrent(4, 128, 1024)
            .attention_uniform(2, KV_INT8_G32, hybrid_row(), None)
            .finalize()
            .unwrap();
        assert!(base.verify_layout().is_ok());

        // Drift in total slab bytes.
        let mut drifted_total = base.clone();
        drifted_total.total_slab_bytes += STATE_ALIGN;
        assert!(matches!(
            drifted_total.verify_layout(),
            Err(EngError::MemoryPlan(_))
        ));

        // Drift in a KV plane offset.
        let mut drifted_kv = base.clone();
        drifted_kv.attention[1].v_codes.offset += STATE_ALIGN;
        assert!(matches!(
            drifted_kv.verify_layout(),
            Err(EngError::MemoryPlan(_))
        ));

        // Drift in recurrent records offset.
        let mut drifted_rec = base;
        drifted_rec.recurrent.records.offset += STATE_ALIGN;
        assert!(matches!(
            drifted_rec.verify_layout(),
            Err(EngError::MemoryPlan(_))
        ));
    }

    #[test]
    fn i32_index_product_overflow_is_refused() {
        // Direct guard check: 2^31 exceeds i32::MAX.
        assert!(matches!(
            check_i32_index_product(2, 1 << 20, 1 << 10, "test"),
            Err(EngError::MemoryPlan(_))
        ));
        // usize overflow is also refused.
        assert!(matches!(
            check_i32_index_product(usize::MAX, 2, 1, "test"),
            Err(EngError::MemoryPlan(_))
        ));

        // KV planes over 2 GiB (512K F32, 512K/1M batched F16/Int8) are admitted because device
        // KV kernels promote plane strides to 64-bit offsets; rows > i32::MAX are still refused.
        for (rows, slots, fmt) in [
            (524_288usize, 1usize, KvFormat::F32),
            (524_288, 4, KvFormat::F16),
            (
                524_288,
                8,
                KvFormat::Int8 {
                    group: 32,
                    scale_bytes: 2,
                },
            ),
            (1_048_576, 2, KvFormat::F16),
        ] {
            let layout = StepStateLayout::builder(rows)
                .batch_slots(slots)
                .attention_uniform(
                    1,
                    fmt,
                    KvRowShape {
                        heads_kv: 4,
                        head_dim: 256,
                    },
                    None,
                )
                .finalize();
            assert!(
                layout.is_ok(),
                "64-bit KV layout should admit rows={rows} slots={slots} fmt={fmt:?}: {layout:?}"
            );
        }
        let rows_over_i32 = StepStateLayout::builder((i32::MAX as usize) + 1)
            .attention_uniform(
                1,
                KvFormat::F16,
                KvRowShape {
                    heads_kv: 1,
                    head_dim: 64,
                },
                None,
            )
            .finalize();
        assert!(matches!(rows_over_i32, Err(EngError::MemoryPlan(_))));

        // Recurrent slab whose slots * record_bytes > i32::MAX is refused.
        let huge_rec = StepStateLayout::builder(1_024)
            .recurrent(4_096, 64, 262_144)
            .finalize();
        assert!(matches!(huge_rec, Err(EngError::MemoryPlan(_))));
    }

    #[test]
    fn checkpoint_plan_two_part_hit_rule_tail_and_chunk_breaks() {
        // Hybrid model: KV block = 128, state every 4 blocks (512), fine tail = 64, leave_tail = 1.
        let plan = CheckpointPlan::new(128, 4, true, Some(64), 1).unwrap();
        assert_eq!(plan.state_interval_tokens(), Some(512));
        assert_eq!(plan.fine_tail_cut(1_900), Some(1_856));
        assert_eq!(
            plan.planned_state_checkpoints(1_900),
            vec![512, 1_024, 1_536, 1_856]
        );

        // Two-part hit rule: KV hits 1,920, snapshots at [512, 1024, 1536, 1856].
        // Exact fine-tail snapshot 1856 <= min(1920, 1999) is selected.
        let snaps = [1_536, 512, 1_856, 1_024]; // unsorted input
        assert_eq!(plan.valid_hit(1_920, &snaps, 2_000), 1_856);

        // Backoff when state snapshot is missing at KV hit (only periodic snapshots exist).
        let periodic_only = [512, 1_024, 1_536];
        assert_eq!(plan.valid_hit(1_920, &periodic_only, 2_000), 1_536);

        // Respects prompt_len - leave_tail even when kv_hit_tokens == prompt_len.
        assert_eq!(plan.valid_hit(1_856, &snaps, 1_856), 1_536);

        // No available snapshot <= ceiling returns 0 (cold prefill).
        assert_eq!(plan.valid_hit(400, &snaps, 2_000), 0);
        assert_eq!(plan.valid_hit(1_920, &[], 2_000), 0);

        // SWA leave_tail = W + B: forces leaving at least W + B tokens uncached.
        let swa_plan = CheckpointPlan::new(128, 4, true, Some(64), 528).unwrap();
        // prompt_len 2000 -> ceiling = 2000 - 528 = 1472 -> backs off from 1536 to 1024.
        assert_eq!(swa_plan.valid_hit(1_900, &snaps, 2_000), 1_024);

        // Pure-attention model uses kv_hit_tokens directly up to prompt_len - leave_tail.
        let attn_only = CheckpointPlan::new(128, 0, false, Some(64), 1).unwrap();
        assert_eq!(attn_only.state_interval_tokens(), None);
        assert_eq!(attn_only.valid_hit(1_777, &[], 2_000), 1_777);
        assert_eq!(attn_only.valid_hit(2_000, &[], 2_000), 1_999);
        assert!(attn_only.chunk_breaks(0, 2_000).is_empty());

        // Forced chunk breaks align cold prefill and cached prefill on identical cuts.
        let cold_chunks = plan.chunk_ranges(0, 1_800, 256).unwrap();
        let cached_chunks = plan.chunk_ranges(512, 1_800, 256).unwrap();
        assert_eq!(plan.chunk_breaks(0, 1_800), vec![512, 1_024, 1_536]);
        assert_eq!(plan.chunk_breaks(512, 1_800), vec![1_024, 1_536]);
        let cold_suffix: Vec<(usize, usize)> = cold_chunks
            .into_iter()
            .filter(|&(lo, _)| lo >= 512)
            .collect();
        assert_eq!(cold_suffix, cached_chunks);

        // Prompt-aware breaks also include fine tail cut when inside (start, end].
        assert_eq!(
            plan.chunk_breaks_for_prompt(512, 1_899, 1_900),
            vec![1_024, 1_536, 1_856]
        );
    }

    #[test]
    fn slab_layout_exact_byte_accounting_and_capacity_independence() {
        let shape = hybrid_row();
        for format in [KvFormat::F16, KV_INT8_G32] {
            let small = StepStateLayout::builder(2_048)
                .recurrent(6, 384, 4_096)
                .attention_uniform(3, format, shape, None)
                .finalize()
                .unwrap();
            let large = StepStateLayout::builder(8_192)
                .recurrent(6, 384, 4_096)
                .attention_uniform(3, format, shape, None)
                .finalize()
                .unwrap();

            let committed = 1_500;
            let slab_small = small.slab_layout(committed).unwrap();
            let slab_large = large.slab_layout(committed).unwrap();

            // Roles: FixedState first, then one Pages object per attention visit.
            assert_eq!(
                slab_small.roles,
                vec![
                    ObjectRole::FixedState {
                        kind: FIXED_STATE_KIND
                    },
                    ObjectRole::Pages,
                    ObjectRole::Pages,
                    ObjectRole::Pages,
                ]
            );
            assert_eq!(slab_small.roles, slab_large.roles);

            // Object sizes are identical across capacities and match KvFormat exactly.
            assert_eq!(slab_small.object_bytes(), slab_large.object_bytes());
            let expected_layer_bytes =
                committed as u64 * format.layer_position_bytes(shape).unwrap();
            assert_eq!(
                slab_small.object_bytes(),
                vec![
                    small.recurrent_exact_bytes() as u64,
                    expected_layer_bytes,
                    expected_layer_bytes,
                    expected_layer_bytes,
                ]
            );

            // Every run is non-overlapping and strictly inside total_slab_bytes.
            for (layout, slab) in [(&small, &slab_small), (&large, &slab_large)] {
                let mut runs = slab.flat();
                runs.sort_by_key(|r| r.slab);
                for pair in runs.windows(2) {
                    assert!(pair[0].slab + pair[0].bytes <= pair[1].slab);
                }
                let last = runs.last().unwrap();
                assert!(last.slab + last.bytes <= layout.total_slab_bytes());
            }
        }

        // Committed rows beyond capacity are refused with ContextLimit.
        let layout = StepStateLayout::builder(512)
            .attention_uniform(1, KvFormat::F16, shape, None)
            .finalize()
            .unwrap();
        assert!(matches!(
            layout.slab_layout(513),
            Err(EngError::ContextLimit(_))
        ));

        // Sliding-window slab wraps cleanly and exports exactly `min(committed, window)` rows.
        let swa = StepStateLayout::builder(4_096)
            .attention_uniform(
                1,
                KV_INT8_G32,
                shape,
                Some(SlidingWindow::new(8, 2, 10).unwrap()),
            )
            .finalize()
            .unwrap();
        let wrapped = swa.slab_layout(12).unwrap();
        assert_eq!(wrapped.roles, vec![ObjectRole::Pages]);
        assert_eq!(
            wrapped.object_bytes(),
            vec![8 * KV_INT8_G32.layer_position_bytes(shape).unwrap()]
        );
    }

    #[test]
    fn poison_checksum_roundtrip_and_corruption_detection() {
        let part0: Vec<u8> = (0u8..=255).cycle().take(512).collect();
        let part1: Vec<u8> = (17u8..=255).cycle().take(1_024).collect();
        let original = [part0.as_slice(), part1.as_slice()];

        // Clean full copy passes poison-fill round-trip verification.
        let checksum = PoisonChecksum::verify_poison_roundtrip(128, &original, |dst| {
            dst[0].copy_from_slice(&part0);
            dst[1].copy_from_slice(&part1);
            Ok(())
        })
        .unwrap();
        assert_eq!(checksum.rows, 128);
        assert_eq!(checksum.total_bytes, 1_536);

        // Partial copy leaving a single poisoned byte fails verification.
        let partial = PoisonChecksum::verify_poison_roundtrip(128, &original, |dst| {
            dst[0].copy_from_slice(&part0);
            dst[1][..1_023].copy_from_slice(&part1[..1_023]);
            // Last byte remains POISON_BYTE (original[1][1023] != 0xA5).
            Ok(())
        });
        assert!(matches!(partial, Err(EngError::Checkpoint(_))));

        // Single bit flip in Kept fails verify_kept.
        let mut kept = Kept {
            rows: 128,
            parts: vec![part0.clone(), part1.clone()],
        };
        assert!(checksum.verify_kept(&kept).is_ok());
        kept.parts[1][500] ^= 0x01;
        assert!(matches!(
            checksum.verify_kept(&kept),
            Err(EngError::Checkpoint(_))
        ));

        // Row count mismatch fails verify_kept even with identical bytes.
        kept.parts[1][500] ^= 0x01;
        kept.rows = 129;
        assert!(matches!(
            checksum.verify_kept(&kept),
            Err(EngError::Checkpoint(_))
        ));

        // End-to-end slab scatter round-trip from a poisoned slab buffer proves zero stale bytes.
        let layout = StepStateLayout::builder(64)
            .recurrent(2, 16, 32)
            .attention_uniform(
                1,
                KV_INT8_G32,
                KvRowShape {
                    heads_kv: 2,
                    head_dim: 64,
                },
                None,
            )
            .finalize()
            .unwrap();
        let slab_shape = layout.slab_layout(12).unwrap();
        let mut src_slab = vec![0u8; layout.total_slab_bytes()];
        for (i, b) in src_slab.iter_mut().enumerate() {
            *b = ((i.wrapping_mul(31) ^ (i >> 3)) & 0xFF) as u8;
        }
        // Extract contiguous object payloads from src_slab.
        let object_payloads: Vec<Vec<u8>> = slab_shape
            .objects
            .iter()
            .map(|runs| {
                let mut out = Vec::new();
                for run in runs {
                    out.extend_from_slice(&src_slab[run.slab..run.slab + run.bytes]);
                }
                out
            })
            .collect();
        let payload_refs: Vec<&[u8]> = object_payloads.iter().map(Vec::as_slice).collect();

        // Scatter objects into a poison-filled destination slab, then read them back and verify.
        let mut dst_slab = vec![0u8; layout.total_slab_bytes()];
        PoisonChecksum::poison_fill(&mut dst_slab);
        for (obj_idx, payload) in object_payloads.iter().enumerate() {
            slab_shape
                .scatter(obj_idx, 0, payload, &mut |offset, chunk| {
                    dst_slab[offset..offset + chunk.len()].copy_from_slice(chunk);
                    Ok(())
                })
                .unwrap();
        }
        PoisonChecksum::verify_poison_roundtrip(12, &payload_refs, |dst| {
            for (obj_idx, runs) in slab_shape.objects.iter().enumerate() {
                let mut cursor = 0;
                for run in runs {
                    let end = cursor + run.bytes;
                    dst[obj_idx][cursor..end]
                        .copy_from_slice(&dst_slab[run.slab..run.slab + run.bytes]);
                    cursor = end;
                }
            }
            Ok(())
        })
        .unwrap();
    }

    #[test]
    fn heterogeneous_attention_layout_sizes_slab_and_standalone_per_visit() {
        let layout = StepStateLayout::builder(2_048)
            .push_attention(AttentionSpec::uniform(KvFormat::F16, hybrid_row(), None))
            .push_attention(AttentionSpec::uniform(
                KV_INT8_G32,
                hybrid_row(),
                Some(SlidingWindow::new(512, 16, 528).unwrap()),
            ))
            .finalize()
            .unwrap();
        // Slab layout and standalone buffer accounting both preserve per-visit geometry.
        let slab = layout.slab_layout(1_000).unwrap();
        assert_eq!(slab.roles, vec![ObjectRole::Pages, ObjectRole::Pages]);
        assert_eq!(
            slab.object_bytes(),
            vec![
                1_000 * KvFormat::F16.layer_position_bytes(hybrid_row()).unwrap(),
                512 * KV_INT8_G32.layer_position_bytes(hybrid_row()).unwrap(),
            ]
        );
        assert_eq!(
            layout.standalone_bytes().unwrap(),
            (layout.attention()[0].k_plane_bytes
                + layout.attention()[0].v_plane_bytes
                + layout.attention()[1].k_plane_bytes
                + layout.attention()[1].v_plane_bytes) as u64
        );
    }

    #[test]
    fn asymmetric_k_int8_v_f16_layout_and_poison_roundtrip() {
        let shape = KvRowShape {
            heads_kv: 2,
            head_dim: 256,
        };
        let layout = StepStateLayout::builder(128)
            .recurrent(2, 16, 32)
            .attention_asymmetric(1, KV_INT8_G32, KvFormat::F16, shape, None)
            .finalize()
            .unwrap();
        assert!(layout.verify_layout().is_ok());

        let visit = &layout.attention()[0];
        assert!(!visit.is_single_plane());
        assert_eq!(visit.uniform_format(), None);
        assert!(visit.has_k_scales());
        assert!(!visit.has_v_scales());
        assert!(visit.has_scales());
        assert_eq!(visit.k_payload_bytes_per_row, 512);
        assert_eq!(visit.k_scale_bytes_per_row, 32);
        assert_eq!(visit.v_payload_bytes_per_row, 1_024);
        assert_eq!(visit.v_scale_bytes_per_row, 0);
        assert_eq!(visit.v_scales.bytes, 0);
        assert_eq!(visit.v_scales.aligned_bytes, 0);

        let expected_pos = KV_INT8_G32.plane_position_bytes(shape).unwrap()
            + KvFormat::F16.plane_position_bytes(shape).unwrap();
        assert_eq!(layout.kv_bytes_per_position().unwrap(), expected_pos);

        // Drift in V codes span or K metrics fails closed.
        let mut drifted = layout.clone();
        drifted.attention[0].v_codes.offset += STATE_ALIGN;
        assert!(matches!(
            drifted.verify_layout(),
            Err(EngError::MemoryPlan(_))
        ));

        let committed = 37;
        let slab_shape = layout.slab_layout(committed).unwrap();
        assert_eq!(
            slab_shape.object_bytes(),
            vec![
                layout.recurrent_exact_bytes() as u64,
                committed as u64 * expected_pos,
            ]
        );

        let mut src_slab = vec![0u8; layout.total_slab_bytes()];
        for (i, b) in src_slab.iter_mut().enumerate() {
            *b = ((i.wrapping_mul(29) ^ (i >> 2)) & 0xFF) as u8;
        }
        let payloads: Vec<Vec<u8>> = slab_shape
            .objects
            .iter()
            .map(|runs| {
                let mut out = Vec::new();
                for run in runs {
                    out.extend_from_slice(&src_slab[run.slab..run.slab + run.bytes]);
                }
                out
            })
            .collect();
        let payload_refs: Vec<&[u8]> = payloads.iter().map(Vec::as_slice).collect();

        let mut dst_slab = vec![0u8; layout.total_slab_bytes()];
        PoisonChecksum::poison_fill(&mut dst_slab);
        for (obj_idx, payload) in payloads.iter().enumerate() {
            slab_shape
                .scatter(obj_idx, 0, payload, &mut |offset, chunk| {
                    dst_slab[offset..offset + chunk.len()].copy_from_slice(chunk);
                    Ok(())
                })
                .unwrap();
        }
        PoisonChecksum::verify_poison_roundtrip(committed, &payload_refs, |dst| {
            for (obj_idx, runs) in slab_shape.objects.iter().enumerate() {
                let mut cursor = 0;
                for run in runs {
                    let end = cursor + run.bytes;
                    dst[obj_idx][cursor..end]
                        .copy_from_slice(&dst_slab[run.slab..run.slab + run.bytes]);
                    cursor = end;
                }
            }
            Ok(())
        })
        .unwrap();
    }

    #[test]
    fn single_plane_latent_layout_and_slab_roundtrip() {
        let shape = KvRowShape {
            heads_kv: 1,
            head_dim: 576,
        };
        let layout = StepStateLayout::builder(256)
            .push_attention(AttentionSpec::single_plane(KvFormat::F16, shape, None))
            .finalize()
            .unwrap();
        assert!(layout.verify_layout().is_ok());

        let visit = &layout.attention()[0];
        assert!(visit.is_single_plane());
        assert_eq!(visit.uniform_format(), None);
        assert_eq!(visit.k_plane_bytes, 256 * 576 * 2);
        assert_eq!(visit.v_plane_bytes, 0);
        assert_eq!(visit.v_codes.bytes, 0);
        assert_eq!(visit.v_codes.aligned_bytes, 0);
        assert_eq!(visit.v_scales.bytes, 0);
        assert_eq!(visit.v_scales.aligned_bytes, 0);
        assert_eq!(visit.exact_layer_bytes, 256 * 576 * 2);
        assert_eq!(layout.kv_bytes_per_position().unwrap(), 576 * 2);

        let committed = 45;
        let slab_shape = layout.slab_layout(committed).unwrap();
        assert_eq!(slab_shape.roles, vec![ObjectRole::Pages]);
        assert_eq!(slab_shape.object_bytes(), vec![45 * 576 * 2]);

        let mut src_slab = vec![0u8; layout.total_slab_bytes()];
        for (i, b) in src_slab.iter_mut().enumerate() {
            *b = ((i.wrapping_mul(19) ^ (i >> 4)) & 0xFF) as u8;
        }
        let mut payload = Vec::new();
        for run in &slab_shape.objects[0] {
            payload.extend_from_slice(&src_slab[run.slab..run.slab + run.bytes]);
        }

        let mut dst_slab = vec![0u8; layout.total_slab_bytes()];
        PoisonChecksum::poison_fill(&mut dst_slab);
        slab_shape
            .scatter(0, 0, &payload, &mut |offset, chunk| {
                dst_slab[offset..offset + chunk.len()].copy_from_slice(chunk);
                Ok(())
            })
            .unwrap();
        PoisonChecksum::verify_poison_roundtrip(committed, &[payload.as_slice()], |dst| {
            let mut cursor = 0;
            for run in &slab_shape.objects[0] {
                let end = cursor + run.bytes;
                dst[0][cursor..end].copy_from_slice(&dst_slab[run.slab..run.slab + run.bytes]);
                cursor = end;
            }
            Ok(())
        })
        .unwrap();
    }

    #[test]
    fn hybrid_full_and_sliding_layout_byte_savings() {
        let shape = hybrid_row();
        let swa = SlidingWindow::new(512, 64, 576).unwrap();
        let hybrid = StepStateLayout::builder(32_768)
            .attention_uniform(4, KvFormat::F16, shape, None)
            .attention_uniform(20, KvFormat::F16, shape, Some(swa))
            .finalize()
            .unwrap();
        let uniform = StepStateLayout::builder(32_768)
            .attention_uniform(24, KvFormat::F16, shape, None)
            .finalize()
            .unwrap();
        let layer_pos = KvFormat::F16.layer_position_bytes(shape).unwrap() as usize;
        assert_eq!(hybrid.kv_exact_bytes(), (4 * 32_768 + 20 * 576) * layer_pos);
        assert_eq!(uniform.kv_exact_bytes(), 24 * 32_768 * layer_pos);
        assert_eq!(
            uniform.kv_exact_bytes() - hybrid.kv_exact_bytes(),
            20 * (32_768 - 576) * layer_pos
        );
    }

    #[test]
    fn sliding_window_runs_rollback_slack_and_checkpoint_shortening() {
        let sw = SlidingWindow::new(8, 4, 12).unwrap();
        // Below window: exact partial window [0..5).
        assert_eq!(sw.stored_range(5, 0).unwrap(), 0..5);
        assert_eq!(sw.cell_runs(5), vec![(0, 5)]);
        // Exactly at window: [0..8).
        assert_eq!(sw.stored_range(8, 0).unwrap(), 0..8);
        assert_eq!(sw.cell_runs(8), vec![(0, 8)]);
        // Beyond window without wrap: [2..10).
        assert_eq!(sw.stored_range(10, 0).unwrap(), 2..10);
        assert_eq!(sw.cell_runs(10), vec![(2, 8)]);
        // Multi-wrap: fed=29 -> [21..29), 21 % 12 = 9 -> [(9, 3), (0, 5)].
        assert_eq!(sw.stored_range(29, 0).unwrap(), 21..29);
        assert_eq!(sw.cell_runs(29), vec![(9, 3), (0, 5)]);
        // Rollback slack=3 keeps 11 rows [18..29): 18 % 12 = 6 -> [(6, 6), (0, 5)].
        let (first, runs) = sw.cell_runs_with_slack(29, 3).unwrap();
        assert_eq!(first, 18);
        assert_eq!(runs, vec![(6, 6), (0, 5)]);
        // Rollback slack exceeding sliding.slack is refused.
        assert!(sw.cell_runs_with_slack(29, 5).is_err());

        // Shortened restore rules:
        // Pure-attention windowed visit with no rollback slack refuses shortening past window.
        let plan_attn = CheckpointPlan::new(128, 0, false, None, 12).unwrap();
        assert!(plan_attn.allows_shortened_restore(21, 29, 29, Some(8)));
        assert!(!plan_attn.allows_shortened_restore(21, 29, 28, Some(8)));
        // With rollback slack=3 (first=18), shortening by up to 3 is covered (need_start=18).
        assert!(plan_attn.allows_shortened_restore(18, 29, 26, Some(8)));
        assert!(!plan_attn.allows_shortened_restore(18, 29, 25, Some(8)));
        // Before window fills (first=0, fed=6), shortening to 4 is covered (need_start=0).
        assert!(plan_attn.allows_shortened_restore(0, 6, 4, Some(8)));
        // Recurrent models never shorten.
        let plan_rec = CheckpointPlan::new(128, 4, true, Some(64), 1).unwrap();
        assert!(plan_rec.allows_shortened_restore(0, 512, 512, None));
        assert!(!plan_rec.allows_shortened_restore(0, 512, 511, None));
    }

    #[test]
    fn recurrent_kind_and_position_encoding_tag_slab_and_describe() {
        let mamba = StepStateLayout::builder(64)
            .recurrent_with_kind(RecurrentKind::Mamba, 4, 32, 128)
            .position_encoding(PositionEncoding::rotary(
                64,
                1e6,
                1.0,
                32_768,
                [0, 0, 0],
                Some(1e4),
            ))
            .finalize()
            .unwrap();
        let slab = mamba.slab_layout(16).unwrap();
        assert_eq!(slab.roles, vec![ObjectRole::FixedState { kind: "mamba" }]);
        assert_eq!(mamba.recurrent().kind.ring_role_kind(), "convolution");
        assert_eq!(mamba.recurrent().kind.record_role_kind(), "mamba");
        let enc = mamba.position_encoding().unwrap();
        assert_eq!(enc.policy_name(), "dual-rope-from-zero");
        assert!(enc.describe().contains("local_base=10000"));
    }

    #[test]
    fn qsa_indexer_and_extra_fixed_layout_matches_flash_next_32k_geometry() {
        let indexer = QsaIndexerSpec::new(4, 128).unwrap();
        assert_eq!(indexer.cap_blocks(4_097), 1_025);
        assert_eq!(indexer.index_key_bytes(4_097).unwrap(), 1_025 * 128 * 4);
        assert_eq!(indexer.raw_ring_bytes().unwrap(), 4 * 128 * 4);

        let qsa_spec = AttentionSpec::uniform(
            KvFormat::F16,
            KvRowShape {
                heads_kv: 2,
                head_dim: 256,
            },
            None,
        )
        .with_indexer(indexer);

        let mut builder = StepStateLayout::builder(32_768)
            .recurrent(36, 3 * 10_240, 48 * 128 * 128)
            .extra_fixed_bytes(368_640);
        for _ in 0..12 {
            builder = builder.push_attention(qsa_spec);
        }
        let layout = builder.finalize().unwrap();
        assert_eq!(layout.recurrent_exact_bytes(), 117_669_888);
        assert_eq!(layout.extra_fixed().bytes, 368_640);
        assert_eq!(layout.qsa_raw_rings_bytes(), 12 * 2_048);
        assert_eq!(layout.kv_bytes_per_position().unwrap(), 26_112);
        assert_eq!(layout.kv_exact_bytes(), 32_768 * 26_112);

        let shape = super::super::snapshot::SnapshotShape::from_layout(&layout, 0).unwrap();
        // Snapshot at 4,097 positions rounds QSA indexer blocks up to 1,025 per QSA visit.
        let expected_at_4097 =
            117_669_888 + (368_640 + 12 * 2_048) + 12 * (2 * 4_097 * 2 * 256 * 2 + 1_025 * 128 * 4);
        assert_eq!(shape.bytes(4_097).unwrap(), expected_at_4097);
    }

    #[test]
    fn qsa_indexer_selection_budget_is_the_budget_in_blocks_capped_by_the_cache() {
        let indexer = QsaIndexerSpec::new(4, 128).unwrap();
        // A short context completes fewer blocks than the budget; the kernel takes at most the
        // cache's blocks.
        assert_eq!(indexer.budget_blocks(512, 40), 10);
        // A long context is limited by the budget, not by the cache.
        assert_eq!(indexer.budget_blocks(512, 4_096), 128);
        assert_eq!(indexer.budget_blocks(0, 4_096), 0);
    }

    #[test]
    fn qsa_indexer_ratio_one_has_zero_raw_ring_for_mlx_raw_indexer_keys() {
        let indexer = QsaIndexerSpec::new(1, 128).unwrap();
        assert_eq!(indexer.cap_blocks(0), 0);
        assert_eq!(indexer.cap_blocks(4_097), 4_097);
        assert_eq!(indexer.index_key_bytes(4_097).unwrap(), 4_097 * 128 * 4);
        assert_eq!(indexer.raw_ring_bytes().unwrap(), 0);

        let qsa_spec = AttentionSpec::uniform(
            KvFormat::F32,
            KvRowShape {
                heads_kv: 2,
                head_dim: 256,
            },
            None,
        )
        .with_indexer(indexer);

        let layout = StepStateLayout::builder(32_768)
            .extra_fixed_bytes(368_640)
            .push_attention(qsa_spec)
            .finalize()
            .unwrap();
        assert_eq!(layout.qsa_raw_rings_bytes(), 0);
        assert_eq!(layout.extra_fixed().bytes, 368_640);
        let expected_per_pos: u64 = (2 * 256 * 2 + 128) * 4;
        assert_eq!(layout.kv_bytes_per_position().unwrap(), expected_per_pos);
        assert_eq!(layout.kv_exact_bytes(), 32_768 * expected_per_pos as usize);
    }

    #[test]
    fn qsa_index_format_env_switch_bytes_and_snapshot_identity() {
        use crate::family::step::snapshot::SnapshotShape;

        assert!(!QsaIndexFormat::qualified_default());
        assert_eq!(
            QsaIndexFormat::parse_env(None).unwrap(),
            QsaIndexFormat::F32
        );
        assert_eq!(
            QsaIndexFormat::parse_env(Some("")).unwrap(),
            QsaIndexFormat::F32
        );
        assert_eq!(
            QsaIndexFormat::parse_env(Some("0")).unwrap(),
            QsaIndexFormat::F32
        );
        assert_eq!(
            QsaIndexFormat::parse_env(Some("false")).unwrap(),
            QsaIndexFormat::F32
        );
        assert_eq!(
            QsaIndexFormat::parse_env(Some("off")).unwrap(),
            QsaIndexFormat::F32
        );
        assert_eq!(
            QsaIndexFormat::parse_env(Some("1")).unwrap(),
            QsaIndexFormat::Int8G32
        );
        assert_eq!(
            QsaIndexFormat::parse_env(Some("true")).unwrap(),
            QsaIndexFormat::Int8G32
        );
        assert_eq!(
            QsaIndexFormat::parse_env(Some("on")).unwrap(),
            QsaIndexFormat::Int8G32
        );
        assert!(QsaIndexFormat::parse_env(Some("bogus")).is_err());

        // Int8G32 rejects non-multiple-of-32 idx_dim.
        assert!(QsaIndexerSpec::with_format(4, 30, QsaIndexFormat::Int8G32).is_err());

        // Flash-Next 256K geometry: 12 QSA layers, ratio=4, idx_dim=128 -> 65,536 blocks.
        let f32_spec = QsaIndexerSpec::new(4, 128).unwrap();
        let q8_spec = QsaIndexerSpec::with_format(4, 128, QsaIndexFormat::Int8G32).unwrap();
        assert_eq!(f32_spec.block_bytes().unwrap(), 512);
        assert_eq!(q8_spec.block_bytes().unwrap(), 136);
        assert_eq!(f32_spec.index_key_bytes(262_144).unwrap(), 33_554_432);
        assert_eq!(q8_spec.index_key_bytes(262_144).unwrap(), 8_912_896);
        // 12 layers: 384 MiB (F32) vs 102 MiB (Int8G32) = 282 MiB saved per sequence.
        assert_eq!(
            12 * f32_spec.index_key_bytes(262_144).unwrap(),
            384 * 1024 * 1024
        );
        assert_eq!(
            12 * q8_spec.index_key_bytes(262_144).unwrap(),
            102 * 1024 * 1024
        );

        // PlanDecision records the compact format and env switch.
        let dec = q8_spec.decision(12);
        assert_eq!(dec.env.as_deref(), Some(QsaIndexFormat::ENV_SWITCH));
        assert!(dec.chosen.contains("int8g32"));
        assert_eq!(dec.vram_bytes, Some(34 * 12));

        // SnapshotShape canonical identity separates F32 and Int8G32 while preserving legacy F32 text.
        let shape = KvRowShape {
            heads_kv: 2,
            head_dim: 256,
        };
        let f32_layout = StepStateLayout::builder(4_096)
            .push_attention(
                AttentionSpec::uniform(KvFormat::F16, shape, None).with_indexer(f32_spec),
            )
            .finalize()
            .unwrap();
        let q8_layout = StepStateLayout::builder(4_096)
            .push_attention(
                AttentionSpec::uniform(KvFormat::F16, shape, None).with_indexer(q8_spec),
            )
            .finalize()
            .unwrap();
        assert_eq!(f32_layout.kv_bytes_per_position().unwrap(), 2_176);
        assert_eq!(q8_layout.kv_bytes_per_position().unwrap(), 2_082);
        assert_eq!(q8_layout.kv_exact_bytes(), 4_096 * 2_082);
        let f32_snap = SnapshotShape::from_layout(&f32_layout, 0).unwrap();
        let q8_snap = SnapshotShape::from_layout(&q8_layout, 0).unwrap();
        assert_ne!(f32_snap, q8_snap);
        assert!(f32_snap.describe_canonical().contains(",qsa(r=4,d=128)"));
        assert!(!f32_snap.describe_canonical().contains("fmt=int8g32"));
        assert!(
            q8_snap
                .describe_canonical()
                .contains(",qsa(r=4,d=128,fmt=int8g32)")
        );
    }

    #[cfg(any(
        feature = "native-cuda",
        feature = "native-vulkan",
        all(feature = "native-metal", target_os = "macos", target_arch = "aarch64")
    ))]
    #[test]
    fn from_step_layers_shared_reuses_earlier_attention_slots_only() {
        use crate::family::step::recipe::{Forward, Layer, Mixer, Scoring, Site};
        let mk = |slot: usize, scoring: Scoring| Layer {
            norms: [None, None],
            site: Site::Plain,
            mixer: Mixer::Attend { scoring, slot },
            forward: Forward::Dense(["g".into(), "u".into(), "d".into()]),
        };
        let spec = |_slot: usize, _: &Scoring| {
            Ok(AttentionSpec::uniform(
                KvFormat::F16,
                KvRowShape {
                    heads_kv: 2,
                    head_dim: 64,
                },
                None,
            ))
        };
        let shared = [
            mk(0, Scoring::Relative),
            mk(1, Scoring::Relative),
            mk(0, Scoring::Relative),
            mk(1, Scoring::Relative),
        ];
        let mut allocated = 0usize;
        let layout = StepStateLayout::from_step_layers_shared(128, &shared, None, |s, sc| {
            allocated += 1;
            spec(s, sc)
        })
        .unwrap();
        assert_eq!(allocated, 2);
        assert_eq!(layout.attention().len(), 2);
        // Non-shared constructor keeps rejecting duplicate slots.
        assert!(
            StepStateLayout::from_step_layers(128, &shared, None, spec).is_err(),
            "from_step_layers must remain strict"
        );
        // Forward reference is refused even in shared mode.
        let forward_ref = [
            mk(0, Scoring::Relative),
            mk(2, Scoring::Relative),
            mk(1, Scoring::Relative),
        ];
        assert!(StepStateLayout::from_step_layers_shared(128, &forward_ref, None, spec).is_err());
        // Mismatched scoring kind on a reused slot is refused.
        let mismatched = [
            mk(0, Scoring::Relative),
            mk(
                0,
                Scoring::Rotary {
                    stem: "blk.1".into(),
                    gate: None,
                    norms: false,
                    sinks: None,
                },
            ),
        ];
        assert!(StepStateLayout::from_step_layers_shared(128, &mismatched, None, spec).is_err());
        // Reusing a QkNorm slot without shared_kv=true is refused on CUDA builds.
        #[cfg(feature = "native-cuda")]
        {
            let non_shared_qk = [
                mk(
                    0,
                    Scoring::QkNorm {
                        stem: "blk.0".into(),
                        rope_table: None,
                        shared_values: false,
                        shared_kv: false,
                    },
                ),
                mk(
                    0,
                    Scoring::QkNorm {
                        stem: "blk.1".into(),
                        rope_table: None,
                        shared_values: false,
                        shared_kv: false,
                    },
                ),
            ];
            assert!(
                StepStateLayout::from_step_layers_shared(128, &non_shared_qk, None, spec).is_err()
            );
        }
    }

    /// Int8 KV planes of the relative-attention path: 1-byte codes and 2-byte scales per 32
    /// elements, so 2 heads x 256 cost 1,088 B per position across K and V.
    const Q8_KV: KvFormat = KvFormat::Int8 {
        group: 32,
        scale_bytes: 2,
    };

    static LASTKV_CONSUMERS: [(u32, u32); 9] = [
        (3, 27),
        (7, 27),
        (11, 27),
        (15, 27),
        (19, 27),
        (23, 27),
        (31, 27),
        (35, 27),
        (39, 27),
    ];

    static SELF_DONOR: [(u32, u32); 1] = [(3, 3)];

    static SLIDING_TOPOLOGY_LAYERS: [AttentionKind; 4] = [
        AttentionKind::Sliding,
        AttentionKind::Full,
        AttentionKind::Full,
        AttentionKind::DeltaNet,
    ];

    static SLIDING_TOPOLOGY_CONSUMERS: [(u32, u32); 1] = [(2, 1)];

    /// The Qwen4 geometry carrying the released LastKV topology: nine QSA consumers reading the
    /// QSA donor at layer 27, a 2,048-position window and 1,024 sinks.
    fn lastkv_spec() -> FamilySpec {
        let mut spec = crate::family::spec::QWEN4_35B_A3B;
        spec.kv_donor = Some(KvDonorTopology {
            consumers: &LASTKV_CONSUMERS,
            window: 2_048,
            sink: 1_024,
        });
        spec
    }

    #[test]
    fn a_donor_topology_prices_bounded_consumers_and_a_growing_donor() {
        let plan = kv_donor_bytes(&lastkv_spec(), Q8_KV, QsaIndexFormat::F32, 1_048_576, 2_048)
            .expect("a valid topology")
            .expect("the family declares a topology");
        assert_eq!(plan.consumers, 9);
        assert_eq!(plan.consumer_rows, 5_120);
        // One consumer: 5,120 rows x 1,088 B for K and V, 1,280 pooled F32 index keys of 512 B,
        // and a 4 x 128 f32 raw ring. Nine consumers carry 56,051,712 B.
        assert_eq!(plan.consumer_bytes, 56_051_712);
        // The donor alone grows: 1,048,576 rows x 1,088 B, 262,144 pooled keys, and the raw ring.
        assert_eq!(plan.other_bytes, 1_275_070_464);
        assert_eq!(plan.total_bytes, 1_331_122_176);
    }

    #[test]
    fn only_the_donor_grows_with_positions() {
        let at = |rows| {
            kv_donor_bytes(&lastkv_spec(), Q8_KV, QsaIndexFormat::F32, rows, 2_048)
                .expect("a valid topology")
                .expect("the family declares a topology")
        };
        let short = at(65_536);
        let long = at(1_048_576);
        assert_eq!(short.consumer_bytes, long.consumer_bytes);
        // 983,040 more rows at 1,088 B and 245,760 more pooled keys at 512 B.
        assert_eq!(long.other_bytes - short.other_bytes, 1_195_376_640);
    }

    #[test]
    fn a_family_without_a_donor_topology_prices_nothing() {
        let spec = crate::family::spec::QWEN4_35B_A3B;
        assert!(
            kv_donor_bytes(&spec, Q8_KV, QsaIndexFormat::F32, 1_048_576, 2_048)
                .expect("no topology")
                .is_none()
        );
    }

    #[test]
    fn a_broken_donor_topology_is_refused_before_pricing() {
        let mut spec = lastkv_spec();
        spec.kv_donor = Some(KvDonorTopology {
            consumers: &SELF_DONOR,
            window: 2_048,
            sink: 1_024,
        });
        assert!(kv_donor_bytes(&spec, Q8_KV, QsaIndexFormat::F32, 1_048_576, 2_048).is_err());
    }

    #[test]
    fn a_sliding_layer_outside_the_topology_keeps_its_own_ring() {
        let mut spec = crate::family::spec::QWEN4_35B_A3B;
        spec.layers_attention = &SLIDING_TOPOLOGY_LAYERS;
        spec.layers = 4;
        spec.sliding_window = 128;
        spec.indexer = None;
        spec.kv_donor = Some(KvDonorTopology {
            consumers: &SLIDING_TOPOLOGY_CONSUMERS,
            window: 64,
            sink: 8,
        });
        let plan = kv_donor_bytes(&spec, Q8_KV, QsaIndexFormat::F32, 4_096, 16)
            .expect("a valid topology")
            .expect("the family declares a topology");
        assert_eq!((plan.consumers, plan.consumer_rows), (1, 88));
        // The consumer holds 88 rows. The sliding layer holds its 128-row window plus 16 slack
        // rows, and the full-attention donor holds all 4,096 rows.
        assert_eq!(plan.consumer_bytes, 95_744);
        assert_eq!(plan.other_bytes, 4_613_120);
        assert_eq!(plan.total_bytes, 4_708_864);
    }

    static SHARED_TOPOLOGY_LAYERS: [AttentionKind; 4] = [AttentionKind::Full; 4];
    static SHARED_TOPOLOGY_CONSUMERS: [(u32, u32); 1] = [(0, 1)];

    #[test]
    fn a_shared_k_v_layer_is_not_priced() {
        let mut spec = crate::family::spec::QWEN4_35B_A3B;
        spec.layers_attention = &SHARED_TOPOLOGY_LAYERS;
        spec.layers = 4;
        spec.kv_shared_layers = 2;
        spec.indexer = None;
        spec.kv_donor = Some(KvDonorTopology {
            consumers: &SHARED_TOPOLOGY_CONSUMERS,
            window: 64,
            sink: 8,
        });
        let plan = kv_donor_bytes(&spec, Q8_KV, QsaIndexFormat::F32, 4_096, 0)
            .expect("a valid topology")
            .expect("the family declares a topology");
        // Layers 2 and 3 share the K/V of an earlier layer, so only the consumer and the donor
        // are priced: 72 rows and 4,096 rows at 1,088 B.
        assert_eq!((plan.consumers, plan.consumer_rows), (1, 72));
        assert_eq!(plan.consumer_bytes, 78_336);
        assert_eq!(plan.other_bytes, 4_456_448);
        assert_eq!(plan.total_bytes, 4_534_784);
    }

    #[test]
    fn a_layer_count_beyond_the_attention_table_is_refused() {
        let mut spec = lastkv_spec();
        spec.layers = 41;
        assert!(kv_donor_bytes(&spec, Q8_KV, QsaIndexFormat::F32, 1_048_576, 2_048).is_err());
    }
}
