//! Where the persistent state of the resident step lives. Covers byte offsets of the DeltaNet pool,
//! the KV pool, and the persistent words, plus the order of every element inside them.
//!
//! Pure host arithmetic. The device owner is `state.rs`. The orders below are the CONTRACT that the
//! DeltaNet kernels, the attention kernels, and `export_state` / `import_state` share. They follow
//! the GGUF semantics of llama.cpp `acecd5603` (tiled key heads, `ssm_a` as stored, `silu(z)`).
//! However, two orders are the TRANSPOSE of the reference ones. The kernels' own documentation
//! (`gdn_delta.h` and `gdn_conv.h`) says the same:
//!
//! - DeltaNet recurrent state, per layer, f32, element `(h, i, j)` of value head `h`,
//!   key row `i`, value column `j` at index `(h * key_dim + i) * value_dim + j` (the
//!   value column is the fastest). llama.cpp stores `state[h][j][i]` (the key row
//!   fastest). A llama.cpp state dump is the transpose of this layout:
//!   `llama[h][j][i] = state[h][i][j]`.
//! - DeltaNet convolution state, per layer, f32 `[tap][channel]` with `conv_kernel - 1`
//!   taps, oldest first, channel fastest. ggml and the host ring of the Q36 reference
//!   are `[channel][tap]`.
//! - KV, `Fp16`: per attention layer a K plane and a V plane, fp16
//!   `[position][kv head][head_dim]`.
//! - KV, `Int8G32` (lossy): codes `i8 [kv head][cell][head_dim]` with scales fp16
//!   `[kv head][cell][head_dim / 32]`, separate K and V planes, `cell = position`,
//!   `scale = amax / 127`.
//!
//! The kernel headers `gdn_delta.h` and `gdn_conv.h` say an import or export "transposes".
//! That means a conversion TO the reference order transposes. The export in this contract
//! copies the device order verbatim and never converts. No converter exists, so a llama.cpp
//! or host-reference state cannot be imported. A transposing export would also break the
//! layout tag.
//!
//! # Persistent words
//!
//! Three small regions live in their own block, not in a step arena. The reason is that their
//! address must match across every captured graph of every row count and across the prefill path.
//! Those regions are
//! `StepParams` (32 bytes), the result pair `{token, status}`, and the prefill status word (4
//! bytes, mask 8). The result pair is 8 bytes, 8-byte aligned, with room for 32 pairs. Each region
//! is `STATE_ALIGN` bytes apart, so a later word appends at the end and never moves another.
//! `reset` zeroes the block, leaving an invalid `StepParams` (`kv_len != pos + 1`). The host writes
//! a valid block before the first step.
//!
//! # Export contract
//!
//! The export carries the device orders above verbatim and the layout tag `LAYOUT_TAG`
//! (`qwen36-gguf-xq-1`, in `state.rs`) with the KV mode and the geometry. `import_state` refuses a
//! different tag, mode, or geometry before the first device write. No code converts to the host
//! order of llama.cpp or of the host reference implicitly. Such a conversion is a separate,
//! explicit step.
//!
//! # Prefill and verify windows
//!
//! Prefill has its own arena, sized by `family/qwen/qwen36/cuda/prefill_plan.rs`, with no overlay
//! on the decode arena. It writes the KV rows `[p0, p0 + M)` and the DeltaNet state of slot 0 IN
//! PLACE through this file's offsets. Thus nothing here changes after prefill lands. For the
//! handoff to decode, the committed token count `ResidentState::tokens()` equals the `pos` of the
//! first decode token. The host writes `StepParams` with that `pos`. Prefill reads and writes no
//! `StepParams` field. A verify window of M rows (M up to 8) writes KV rows `pos .. pos + M`
//! before it knows how many are accepted. A rollback is a lower committed count (the KV cache is
//! never cleared) plus the DeltaNet slot the window needs. `KvPool::capacity` is the `rows`
//! argument of `step_params::ensure_rows`.
//!
//! Sizing is per component, and the DeltaNet pool is indexed by slot.

use crate::family::kv_disk::{ObjectRole, Run, SlabLayout};
use crate::family::state_words::{STATE_ALIGN, Word};
use crate::family::step::layout::{FIXED_STATE_KIND, StepStateLayout};
use crate::family::step_dims::{KvMode, StepDims, StepOptions};
use crate::{
    EngError,
    family::{AttentionKind, kv_format::KvRowShape},
};

/// Values per fp16 scale in the `Int8G32` format.
pub(crate) const KV8_GROUP: usize = 32;
const HALF: usize = 2;

fn overflow() -> EngError {
    EngError::MemoryPlan("state layout: a size overflows".to_owned())
}

pub(crate) fn align_up(value: usize) -> Option<usize> {
    value.checked_next_multiple_of(STATE_ALIGN)
}

fn aligned(value: usize) -> Result<usize, EngError> {
    align_up(value).ok_or_else(overflow)
}

fn mul(a: usize, b: usize) -> Result<usize, EngError> {
    a.checked_mul(b).ok_or_else(overflow)
}

fn add(a: usize, b: usize) -> Result<usize, EngError> {
    a.checked_add(b).ok_or_else(overflow)
}

/// The DeltaNet pool: `[slot][DeltaNet layer][recurrent | convolution]`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct DeltaPool {
    pub(crate) slots: usize,
    pub(crate) layers: usize,
    /// f32 values of one layer's recurrent state and convolution state.
    pub(crate) rec_values: usize,
    pub(crate) conv_values: usize,
    rec_region: usize,
    layer_stride: usize,
    pub(crate) total: usize,
}

impl DeltaPool {
    pub(crate) fn new(dims: &StepDims, slots: usize) -> Result<Self, EngError> {
        if slots == 0 {
            return Err(EngError::BadRequest(
                "state layout: zero DeltaNet slots".to_owned(),
            ));
        }
        let d = &dims.shape.delta;
        let layers = dims.layers_of(AttentionKind::DeltaNet);
        let rec_values = mul(mul(d.value_heads, d.key_dim)?, d.value_dim)?;
        let conv_values = mul(d.conv_kernel - 1, d.conv_dim())?;
        // Validate canonical recurrent geometry and 32-bit CUDA index bounds through StepStateLayout.
        let canonical = StepStateLayout::builder(1)
            .align(STATE_ALIGN)
            .batch_slots(slots)
            .recurrent(layers, conv_values, rec_values)
            .finalize()?;
        let rec = canonical.recurrent();
        let rec_region = aligned(rec.record_slot_bytes)?;
        let conv_region = aligned(rec.ring_slot_bytes)?;
        let layer_stride = add(rec_region, conv_region)?;
        let total = mul(mul(layer_stride, rec.slots)?, slots)?;
        Ok(Self {
            slots,
            layers: rec.slots,
            rec_values: rec.record_floats,
            conv_values: rec.ring_floats,
            rec_region,
            layer_stride,
            total,
        })
    }

    /// Bytes of one DeltaNet slot across all recurrent layers.
    pub(crate) fn slot_bytes(&self) -> Result<usize, EngError> {
        self.total
            .checked_div(self.slots)
            .ok_or_else(|| EngError::BadRequest("state layout: zero DeltaNet slots".to_owned()))
    }

    fn base(&self, slot: usize, ordinal: usize) -> Result<usize, EngError> {
        if slot >= self.slots || ordinal >= self.layers {
            return Err(EngError::BadRequest(format!(
                "state layout: DeltaNet slot {slot} layer {ordinal} is outside {} slots of {} layers",
                self.slots, self.layers
            )));
        }
        Ok((slot * self.layers + ordinal) * self.layer_stride)
    }

    pub(crate) fn rec_offset(&self, slot: usize, ordinal: usize) -> Result<usize, EngError> {
        self.base(slot, ordinal)
    }

    pub(crate) fn conv_offset(&self, slot: usize, ordinal: usize) -> Result<usize, EngError> {
        Ok(self.base(slot, ordinal)? + self.rec_region)
    }
}

/// The four planes of one attention layer's KV cache (the scale planes are empty for `Fp16`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Plane {
    K,
    KScales,
    V,
    VScales,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct CopyRange {
    pub(crate) plane: Plane,
    pub(crate) device_offset: usize,
    pub(crate) bytes: usize,
}

/// The KV pool: `[attention layer][K | K scales | V | V scales]`, sized for `capacity` positions.
///
/// Projected directly from canonical [`StepStateLayout`] uniform attention visits so specialist
/// CUDA pools and `family::step` share a single KV geometry and `SlabLayout` persistence authority.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct KvPool {
    pub(crate) mode: KvMode,
    pub(crate) capacity: usize,
    pub(crate) layers: usize,
    pub(crate) kv_heads: usize,
    pub(crate) head_dim: usize,
    plane_bytes: usize,
    scale_bytes: usize,
    layer_stride: usize,
    pub(crate) total: usize,
}

impl KvPool {
    /// Whether `other` stores the same kind of cache, however many positions it holds: the same
    /// mode, layers, KV heads and head width. Only the offsets of the planes differ.
    pub(crate) fn same_form(&self, other: &Self) -> bool {
        self.mode == other.mode
            && self.layers == other.layers
            && self.kv_heads == other.kv_heads
            && self.head_dim == other.head_dim
    }

    /// Canonical [`StepStateLayout`] describing this KV pool's attention visits.
    pub(crate) fn canonical_kv_layout(&self) -> Result<StepStateLayout, EngError> {
        StepStateLayout::builder(self.capacity)
            .align(STATE_ALIGN)
            .attention_uniform(
                self.layers,
                self.mode.format(),
                KvRowShape {
                    heads_kv: self.kv_heads as u64,
                    head_dim: self.head_dim as u64,
                },
                None,
            )
            .finalize()
    }

    pub(crate) fn new(dims: &StepDims, mode: KvMode, capacity: usize) -> Result<Self, EngError> {
        Self::new_with_heads(dims, mode, capacity, dims.shape.attn.heads_kv)
    }

    /// The sliced form: `kv_heads` K/V heads per plane instead of the full
    /// replicated count (a multi-device card stores and appends only its
    /// own head groups).
    pub(crate) fn new_with_heads(
        dims: &StepDims,
        mode: KvMode,
        capacity: usize,
        kv_heads: usize,
    ) -> Result<Self, EngError> {
        let a = &dims.shape.attn;
        if capacity == 0 {
            return Err(EngError::BadRequest(
                "state layout: zero KV positions".to_owned(),
            ));
        }
        if kv_heads == 0 || kv_heads > a.heads_kv {
            return Err(EngError::BadRequest(format!(
                "state layout: {kv_heads} K/V heads is outside 1..={}",
                a.heads_kv
            )));
        }
        if mode == KvMode::Int8G32 && !a.head_dim.is_multiple_of(KV8_GROUP) {
            return Err(EngError::Checkpoint(format!(
                "state layout: head_dim {} is not a multiple of {KV8_GROUP}",
                a.head_dim
            )));
        }
        let layers = dims.layers_of(AttentionKind::Full);
        let row_shape = KvRowShape {
            heads_kv: kv_heads as u64,
            head_dim: a.head_dim as u64,
        };
        let (plane_bytes, scale_bytes, layer_stride, total) = if capacity <= i32::MAX as usize {
            let canonical = StepStateLayout::builder(capacity)
                .align(STATE_ALIGN)
                .attention_uniform(1.max(layers), mode.format(), row_shape, None)
                .finalize()?;
            let visit = &canonical.attention()[0];
            let total = if layers == 0 {
                0
            } else {
                canonical.kv_slab_bytes()
            };
            (
                visit.k_codes.aligned_bytes,
                visit.k_scales.aligned_bytes,
                visit.slab_layer_bytes,
                total,
            )
        } else {
            // Preserve 64-bit demand computation for `u32::MAX` admission probes while still
            // taking per-row payload/scale widths from canonical StepStateLayout.
            let unit = StepStateLayout::builder(1)
                .align(STATE_ALIGN)
                .attention_uniform(1, mode.format(), row_shape, None)
                .finalize()?;
            let visit = &unit.attention()[0];
            let plane_bytes = aligned(mul(capacity, visit.k_payload_bytes_per_row)?)?;
            let scale_bytes = aligned(mul(capacity, visit.k_scale_bytes_per_row)?)?;
            let layer_stride = mul(add(plane_bytes, scale_bytes)?, 2)?;
            (
                plane_bytes,
                scale_bytes,
                layer_stride,
                mul(layer_stride, layers)?,
            )
        };
        Ok(Self {
            mode,
            capacity,
            layers,
            kv_heads,
            head_dim: a.head_dim,
            plane_bytes,
            scale_bytes,
            layer_stride,
            total,
        })
    }

    /// One attention layer's four Q8 planes for a paging staging slot.
    pub(crate) fn q8_staging_layer(dims: &StepDims, capacity: usize) -> Result<Self, EngError> {
        let mut layout = Self::new(dims, KvMode::Int8G32, capacity)?;
        layout.layers = 1;
        layout.total = layout.layer_stride;
        Ok(layout)
    }

    /// The aligned per-layer stride the pool reserves (K/V and scale planes, alignment rounded).
    /// The golden pins this stride and `total` together.
    pub(crate) fn layer_stride(&self) -> usize {
        self.layer_stride
    }

    /// KV bytes for one position over all attention layers (exact, not rounded to the alignment).
    pub(crate) fn bytes_per_token(dims: &StepDims, mode: KvMode) -> Result<usize, EngError> {
        let a = &dims.shape.attn;
        let canonical = StepStateLayout::builder(1)
            .align(STATE_ALIGN)
            .attention_uniform(
                dims.layers_of(AttentionKind::Full),
                mode.format(),
                KvRowShape {
                    heads_kv: a.heads_kv as u64,
                    head_dim: a.head_dim as u64,
                },
                None,
            )
            .finalize()?;
        usize::try_from(canonical.kv_bytes_per_position()?).map_err(|_| overflow())
    }

    fn plane_start(&self, ordinal: usize, plane: Plane) -> Result<usize, EngError> {
        if ordinal >= self.layers {
            return Err(EngError::BadRequest(format!(
                "state layout: attention layer {ordinal} is outside {} layers",
                self.layers
            )));
        }
        let within = match plane {
            Plane::K => 0,
            Plane::KScales => self.plane_bytes,
            Plane::V => self.plane_bytes + self.scale_bytes,
            Plane::VScales => 2 * self.plane_bytes + self.scale_bytes,
        };
        Ok(ordinal * self.layer_stride + within)
    }

    /// `(offset, bytes)` of one whole plane (all `capacity` positions, rounded up to the
    /// alignment) of the `ordinal`-th attention layer. Empty for a scale plane of `Fp16`.
    pub(crate) fn plane_extent(
        &self,
        ordinal: usize,
        plane: Plane,
    ) -> Result<(usize, usize), EngError> {
        let bytes = match plane {
            Plane::K | Plane::V => self.plane_bytes,
            Plane::KScales | Plane::VScales => self.scale_bytes,
        };
        Ok((self.plane_start(ordinal, plane)?, bytes))
    }

    /// Planes the mode stores, in export order.
    pub(crate) fn planes(&self) -> &'static [Plane] {
        match self.mode {
            KvMode::Fp16 => &[Plane::K, Plane::V],
            KvMode::Int8G32 => &[Plane::K, Plane::KScales, Plane::V, Plane::VScales],
        }
    }

    /// `(runs, stride between runs, bytes per run)` of the first `tokens` positions of a plane.
    /// An `Fp16` plane is position-major, so it is one run. An `Int8G32` plane is head-major, so
    /// it is one run per KV head, `capacity` cells apart.
    fn plane_runs(&self, plane: Plane, tokens: usize) -> Result<(usize, usize, usize), EngError> {
        let width = mul(self.kv_heads, self.head_dim)?;
        let groups = self.head_dim / KV8_GROUP;
        Ok(match (self.mode, plane) {
            (KvMode::Fp16, _) => (1, 0, mul(mul(tokens, width)?, HALF)?),
            (KvMode::Int8G32, Plane::K | Plane::V) => (
                self.kv_heads,
                mul(self.capacity, self.head_dim)?,
                mul(tokens, self.head_dim)?,
            ),
            (KvMode::Int8G32, _) => (
                self.kv_heads,
                mul(mul(self.capacity, groups)?, HALF)?,
                mul(mul(tokens, groups)?, HALF)?,
            ),
        })
    }

    /// The runs that hold the first `tokens` positions of the `ordinal`-th attention layer,
    /// plane by plane. Export concatenates the runs of a plane, which makes the exported planes
    /// independent of the capacity.
    pub(crate) fn prefix_ranges(
        &self,
        ordinal: usize,
        tokens: usize,
    ) -> Result<Vec<CopyRange>, EngError> {
        if tokens > self.capacity {
            return Err(EngError::BadRequest(format!(
                "state layout: {tokens} positions exceed the capacity {}",
                self.capacity
            )));
        }
        let mut ranges = Vec::new();
        for &plane in self.planes() {
            let start = self.plane_start(ordinal, plane)?;
            let (runs, stride, bytes) = self.plane_runs(plane, tokens)?;
            for run in 0..runs {
                ranges.push(CopyRange {
                    plane,
                    device_offset: start + run * stride,
                    bytes,
                });
            }
        }
        Ok(ranges)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct WordsBlock {
    pub(crate) total: usize,
}

impl WordsBlock {
    fn new() -> Self {
        Self {
            total: Word::PrefillStatus.offset() + STATE_ALIGN,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct StateLayout {
    pub(crate) delta: DeltaPool,
    pub(crate) kv: KvPool,
    pub(crate) words: WordsBlock,
}

impl StateLayout {
    /// Whether `other` holds the same state, however many positions its cache has. The exported
    /// prefix of one is the import of the other ([`KvPool::prefix_ranges`] keeps the runs in the
    /// same order).
    pub(crate) fn same_form(&self, other: &Self) -> bool {
        self.delta == other.delta && self.words == other.words && self.kv.same_form(&other.kv)
    }

    /// Canonical [`StepStateLayout`] describing this specialist state's recurrent and attention
    /// geometry under `family::step::layout`.
    pub(crate) fn canonical_step_layout(&self) -> Result<StepStateLayout, EngError> {
        let mut builder = StepStateLayout::builder(self.kv.capacity)
            .align(STATE_ALIGN)
            .batch_slots(self.delta.slots);
        if self.delta.layers > 0 {
            builder = builder.recurrent(
                self.delta.layers,
                self.delta.conv_values,
                self.delta.rec_values,
            );
        }
        builder
            .attention_uniform(
                self.kv.layers,
                self.kv.mode.format(),
                KvRowShape {
                    heads_kv: self.kv.kv_heads as u64,
                    head_dim: self.kv.head_dim as u64,
                },
                None,
            )
            .finalize()
    }

    /// Device bytes of the pools and the words, the state term of the admission sum. The decode
    /// arena (`StepPlan::arena_bytes`), the workspace (`Admission`) and a prefill arena are
    /// separate terms.
    pub(crate) fn bytes(&self) -> Result<usize, EngError> {
        add(add(self.delta.total, self.kv.total)?, self.words.total)
    }

    /// Persistence [`SlabLayout`] of `positions` committed rows in a pinned specialist slab
    /// (`[slot 0 of DeltaPool | KvPool]`).
    ///
    /// Leading object(s) are [`ObjectRole::FixedState`] (`"deltanet"`), balanced-striped above
    /// `FIXED_STATE_STRIPE_BYTES` (8 MiB). Next come [`ObjectRole::Pages`] objects derived from
    /// [`StepStateLayout::slab_layout_unstriped`]. Prefix striping at 8 MiB applies with spare
    /// dependency slots available (for objects above that size). Thus object byte lengths stay
    /// independent of the process KV capacity.
    pub(crate) fn entry_slab(&self, positions: usize) -> Result<SlabLayout, EngError> {
        let delta_bytes = self
            .delta
            .total
            .checked_div(self.delta.slots)
            .ok_or_else(|| EngError::BadRequest("kv disk: zero DeltaNet slots".into()))?;
        if positions > self.kv.capacity {
            return Err(EngError::BadRequest(format!(
                "state layout: {positions} positions exceed the capacity {}",
                self.kv.capacity
            )));
        }
        let kv_slab = self
            .kv
            .canonical_kv_layout()?
            .slab_layout_unstriped(positions)?;
        let mut objects = Vec::with_capacity(1 + kv_slab.objects.len());
        let mut roles = Vec::with_capacity(1 + kv_slab.roles.len());
        objects.push(vec![Run {
            slab: 0,
            bytes: delta_bytes,
        }]);
        roles.push(ObjectRole::FixedState {
            kind: FIXED_STATE_KIND,
        });
        for (mut runs, role) in kv_slab.objects.into_iter().zip(kv_slab.roles) {
            for run in &mut runs {
                run.slab = delta_bytes
                    .checked_add(run.slab)
                    .ok_or_else(|| EngError::BadRequest("kv disk: offset overflows".into()))?;
            }
            objects.push(runs);
            roles.push(role);
        }
        let mut layout = SlabLayout { objects, roles };
        layout.stripe_large_objects();
        Ok(layout)
    }

    pub(crate) fn new(dims: &StepDims, options: &StepOptions) -> Result<Self, EngError> {
        Self::new_with_kv_heads(dims, options, dims.shape.attn.heads_kv)
    }

    /// The sliced form: the KV pool holds `kv_heads` heads per plane (a
    /// multi-device card's own K/V head groups) instead of the full
    /// replicated count.
    pub(crate) fn new_with_kv_heads(
        dims: &StepDims,
        options: &StepOptions,
        kv_heads: usize,
    ) -> Result<Self, EngError> {
        if options.delta_slots == 0 {
            return Err(EngError::BadRequest(
                "state layout: zero DeltaNet slots".to_owned(),
            ));
        }
        Ok(Self {
            delta: DeltaPool::new(dims, options.delta_slots)?,
            kv: KvPool::new_with_heads(dims, options.kv_mode, options.context_tokens, kv_heads)?,
            words: WordsBlock::new(),
        })
    }
}

/// Free-function alias for [`StateLayout::entry_slab`].
pub(crate) fn entry_slab(layout: &StateLayout, positions: usize) -> Result<SlabLayout, EngError> {
    layout.entry_slab(positions)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::family::{
        QWEN3_6_35B_A3B, gguf_model::Inventory, host_shape::HostShape, project::cuda::WeightLayout,
    };

    fn real_dims() -> StepDims {
        let shape = HostShape::from_spec(&QWEN3_6_35B_A3B, 64).expect("real shape");
        let inventory = Inventory::for_spec(&QWEN3_6_35B_A3B).expect("inventory");
        StepDims::new(&shape, &inventory).expect("dims")
    }

    fn opts(mode: KvMode, context_tokens: usize, delta_slots: usize) -> StepOptions {
        StepOptions {
            kv_mode: mode,
            context_tokens,
            delta_slots,
            forked_experts: false,
            tiered: None,
            layout: WeightLayout::Native,
        }
    }

    #[test]
    fn specialist_kv_pool_matches_canonical_step_state_layout_across_modes_and_slices() {
        let dims = real_dims();
        for mode in [KvMode::Fp16, KvMode::Int8G32] {
            for capacity in [17usize, 1_001, 16_384] {
                for heads in [1usize, dims.shape.attn.heads_kv] {
                    let layout =
                        StateLayout::new_with_kv_heads(&dims, &opts(mode, capacity, 2), heads)
                            .unwrap();
                    let canonical_kv = layout.kv.canonical_kv_layout().unwrap();
                    let canonical_full = layout.canonical_step_layout().unwrap();
                    assert_eq!(canonical_full.rows(), capacity);
                    assert_eq!(canonical_full.batch_slots(), 2);
                    assert_eq!(canonical_full.recurrent().slots, layout.delta.layers);
                    assert_eq!(
                        canonical_full.recurrent().ring_floats,
                        layout.delta.conv_values
                    );
                    assert_eq!(
                        canonical_full.recurrent().record_floats,
                        layout.delta.rec_values
                    );
                    assert_eq!(canonical_kv.kv_slab_bytes(), layout.kv.total);
                    assert_eq!(canonical_full.kv_slab_bytes(), layout.kv.total);

                    for (layer, visit) in canonical_kv.attention().iter().enumerate() {
                        assert_eq!(visit.slab_layer_bytes, layout.kv.layer_stride());
                        assert_eq!(
                            layout.kv.plane_extent(layer, Plane::K).unwrap(),
                            (visit.k_codes.offset, visit.k_codes.aligned_bytes)
                        );
                        assert_eq!(
                            layout.kv.plane_extent(layer, Plane::KScales).unwrap(),
                            (visit.k_scales.offset, visit.k_scales.aligned_bytes)
                        );
                        assert_eq!(
                            layout.kv.plane_extent(layer, Plane::V).unwrap(),
                            (visit.v_codes.offset, visit.v_codes.aligned_bytes)
                        );
                        assert_eq!(
                            layout.kv.plane_extent(layer, Plane::VScales).unwrap(),
                            (visit.v_scales.offset, visit.v_scales.aligned_bytes)
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn entry_slab_is_capacity_independent_and_matches_prefix_ranges() {
        let dims = real_dims();
        for mode in [KvMode::Fp16, KvMode::Int8G32] {
            let mut sizes = Vec::new();
            for capacity in [2_048usize, 4_096] {
                let layout = StateLayout::new(&dims, &opts(mode, capacity, 1)).unwrap();
                let shape = entry_slab(&layout, 1_500).unwrap();
                let delta_bytes = layout.delta.slot_bytes().unwrap();
                let slab = delta_bytes + layout.kv.total;
                let mut runs = shape.flat();
                runs.sort_by_key(|run| run.slab);
                for pair in runs.windows(2) {
                    assert!(
                        pair[0].slab + pair[0].bytes <= pair[1].slab,
                        "{mode:?} overlap"
                    );
                }
                let last = runs.last().unwrap();
                assert!(last.slab + last.bytes <= slab, "{mode:?} escapes the slab");
                let fixed_count = shape
                    .roles
                    .iter()
                    .take_while(|r| {
                        **r == ObjectRole::FixedState {
                            kind: FIXED_STATE_KIND,
                        }
                    })
                    .count();
                assert!(fixed_count >= 1);
                assert_eq!(shape.objects.len(), fixed_count + layout.kv.layers);
                let mut fixed_at = 0usize;
                for obj in &shape.objects[..fixed_count] {
                    for run in obj {
                        assert_eq!(run.slab, fixed_at, "{mode:?} fixed stripe gap");
                        fixed_at += run.bytes;
                    }
                }
                assert_eq!(fixed_at, delta_bytes, "{mode:?} fixed stripes cover delta");
                assert!(
                    shape.roles[fixed_count..]
                        .iter()
                        .all(|&r| r == ObjectRole::Pages)
                );
                for layer in 0..layout.kv.layers {
                    let expected: Vec<(usize, usize)> = layout
                        .kv
                        .prefix_ranges(layer, 1_500)
                        .unwrap()
                        .into_iter()
                        .filter(|r| r.bytes > 0)
                        .map(|r| (delta_bytes + r.device_offset, r.bytes))
                        .collect();
                    let actual: Vec<(usize, usize)> = shape.objects[fixed_count + layer]
                        .iter()
                        .map(|r| (r.slab, r.bytes))
                        .collect();
                    assert_eq!(actual, expected, "{mode:?} layer {layer} runs drifted");
                }
                sizes.push(shape.object_bytes());
            }
            assert_eq!(
                sizes[0], sizes[1],
                "{mode:?}: objects depend on the capacity"
            );
            assert!(sizes[0].iter().all(|&bytes| bytes > 0));
            // Long context (262,144 rows): single-pass striping keeps total objects <= 256
            // and gives FixedState priority before Pages striping consumes spare slots.
            let long_layout = StateLayout::new(&dims, &opts(mode, 262_144, 1)).unwrap();
            let long_shape = entry_slab(&long_layout, 262_144).unwrap();
            assert!(
                long_shape.objects.len() <= 256,
                "{mode:?}: {} objects exceed manifest cap 256",
                long_shape.objects.len()
            );
            let long_fixed = long_shape
                .roles
                .iter()
                .take_while(|r| {
                    **r == ObjectRole::FixedState {
                        kind: FIXED_STATE_KIND,
                    }
                })
                .count();
            assert!(
                long_fixed > 1,
                "{mode:?}: expected FixedState to be striped before Pages at 262k"
            );
            assert!(
                long_shape.roles[long_fixed..]
                    .iter()
                    .all(|&r| r == ObjectRole::Pages)
            );
            assert_eq!(
                long_shape.object_bytes().iter().sum::<u64>(),
                (long_layout.delta.slot_bytes().unwrap() + long_layout.kv.total) as u64
            );
        }
    }
}
