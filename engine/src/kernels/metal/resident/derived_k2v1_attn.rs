//! Safe Metal launch wrapper for the code-domain `DerivedStore` `K2V1` attention reader
//! (`native/derived_k2v1_attn.metal`), matching the CUDA kernel contract bit-for-bit in layout
//! and fail-closed `status |= 4` semantics.

#![cfg_attr(
    not(test),
    expect(
        dead_code,
        reason = "staged Metal code-domain DerivedStore K2V1 reader pending serving integration"
    )
)]

use crate::EngError;

use super::super::context::{Grid, Shared};
use super::super::frame::Frame;
use super::super::native::Binding;
use super::super::{DeviceRange, MetalContext};
use super::{RANGE_ALIGN, overlaps, require_range};

#[cfg(test)]
mod tests;

const SOURCE: &str = include_str!("../native/derived_k2v1_attn.metal");
const KERNEL: &str = "derived_k2v1_attn";
const KERNEL_GQA2: &str = "derived_k2v1_attn_gqa2";
const KERNEL_GQA4: &str = "derived_k2v1_attn_gqa4";
const KERNEL_GQA8: &str = "derived_k2v1_attn_gqa8";
const KERNEL_GQA2_EXACT: &str = "derived_k2v1_attn_gqa2_exact";
const KERNEL_GQA4_EXACT: &str = "derived_k2v1_attn_gqa4_exact";
const KERNEL_GQA8_EXACT: &str = "derived_k2v1_attn_gqa8_exact";
const KERNEL_GQA2_D128: &str = "derived_k2v1_attn_gqa2_d128";
const KERNEL_GQA4_D128: &str = "derived_k2v1_attn_gqa4_d128";
const KERNEL_GQA8_D128: &str = "derived_k2v1_attn_gqa8_d128";
const KERNEL_GQA2_EXACT_D128: &str = "derived_k2v1_attn_gqa2_exact_d128";
const KERNEL_GQA4_EXACT_D128: &str = "derived_k2v1_attn_gqa4_exact_d128";
const KERNEL_GQA8_EXACT_D128: &str = "derived_k2v1_attn_gqa8_exact_d128";
const KERNEL_PREFILL_GQA2: &str = "derived_k2v1_attn_prefill_gqa2";
const KERNEL_PREFILL_GQA4: &str = "derived_k2v1_attn_prefill_gqa4";
const KERNEL_PREFILL_GQA8: &str = "derived_k2v1_attn_prefill_gqa8";
const KERNEL_PREFILL_GQA2_EXACT: &str = "derived_k2v1_attn_prefill_gqa2_exact";
const KERNEL_PREFILL_GQA4_EXACT: &str = "derived_k2v1_attn_prefill_gqa4_exact";
const KERNEL_PREFILL_GQA8_EXACT: &str = "derived_k2v1_attn_prefill_gqa8_exact";
const KERNEL_PREFILL_GQA2_D128: &str = "derived_k2v1_attn_prefill_gqa2_d128";
const KERNEL_PREFILL_GQA4_D128: &str = "derived_k2v1_attn_prefill_gqa4_d128";
const KERNEL_PREFILL_GQA8_D128: &str = "derived_k2v1_attn_prefill_gqa8_d128";
const KERNEL_PREFILL_GQA2_EXACT_D128: &str = "derived_k2v1_attn_prefill_gqa2_exact_d128";
const KERNEL_PREFILL_GQA4_EXACT_D128: &str = "derived_k2v1_attn_prefill_gqa4_exact_d128";
const KERNEL_PREFILL_GQA8_EXACT_D128: &str = "derived_k2v1_attn_prefill_gqa8_exact_d128";
const KERNEL_PREFILL_QT16_D128: &str = "derived_k2v1_attn_prefill_qt16_d128";
const KERNEL_PREFILL_QT16_D256: &str = "derived_k2v1_attn_prefill_qt16_d256";
const KERNEL_MERGE: &str = "derived_k2v1_merge";
const KERNEL_EXACT_TAIL: &str = "derived_exact_tail";
const KERNEL_EXACT_TAIL_D128: &str = "derived_exact_tail_d128";
const KERNEL_EXACT_TAIL_PREFILL_QT16_D128: &str = "derived_exact_tail_prefill_qt16_d128";
const KERNEL_EXACT_TAIL_PREFILL_QT16_D256: &str = "derived_exact_tail_prefill_qt16_d256";
const KERNEL_MERGE_COMBINE: &str = "derived_k2v1_merge_combine";
const KERNEL_KV_ENCODE_PACK: &str = "derived_kv_encode_pack";
const KERNEL_KV_ENCODE_PACK_D128: &str = "derived_kv_encode_pack_d128";

pub(crate) const MIN_HEAD_DIM: usize = 32;
pub(crate) const MAX_HEAD_DIM: usize = 256;
pub(crate) const MAX_SPLITS: usize = 256;
pub(crate) const MAX_EXACT_SPLITS: usize = 64;
pub(crate) const MAX_GQA_GROUP: usize = 16;
const MAX_GRID_DIM: usize = 65_535;
const THREADS: usize = 256;

/// Measured M4 Max threadgroup occupancy target for 3-D multi-page `derived_k2v1_attn_gqa_pages`
/// (`n_pages * g_tiles * n_splits >= 256` kept all four `(head_dim, gqa_group)` shapes optimal at `256K`).
pub(crate) const TARGET_MULTIPAGE_TGS: usize = 256;

/// Selects the measured optimal `tile_g` for single-page (`n_pages == 1`) grouped-query
/// `derived_k2v1_attn_gqa` on Apple Silicon (`2` for `n_splits <= 24`, `4` for `n_splits >= 32`).
/// For multi-page 3-D dispatch (`n_pages > 1`), use `tile_g = 4` with
/// [`recommended_splits_for_pages`].
pub(crate) fn recommended_tile_g(n_splits: usize) -> usize {
    if n_splits <= 24 { 2 } else { 4 }
}

/// Selects the measured optimal `tile_g` for full-layer (`256`-page) multi-page 3-D dispatch
/// on Apple Silicon. The selection is `2` for `head_dim > 128` (cuts live registers from
/// `u_acc`, measured `1.08x` faster bit-exact) and `4` for `head_dim <= 128` (uses the
/// `kDimMax=128` specialization).
pub(crate) fn recommended_multipage_tile_g(head_dim: usize) -> usize {
    if head_dim > 128 { 2 } else { 4 }
}

/// Computes the split count keeping `n_pages * ceil(gqa_group / tile_g) * n_splits` near
/// `tg_budget` (rounded up to a power of two and clamped to `1..=MAX_SPLITS.min(rows)`).
pub(crate) fn splits_for_tg_budget(
    n_pages: usize,
    gqa_group: usize,
    tile_g: usize,
    rows: usize,
    tg_budget: usize,
) -> usize {
    if n_pages == 0 || gqa_group == 0 || tile_g == 0 || rows == 0 {
        return 1;
    }
    let g_tiles = gqa_group.div_ceil(tile_g);
    let base = n_pages.saturating_mul(g_tiles).max(1);
    let raw = tg_budget.max(1).div_ceil(base).max(1);
    let pow2 = raw.checked_next_power_of_two().unwrap_or(MAX_SPLITS);
    pow2.clamp(1, MAX_SPLITS.min(rows))
}

/// Selects the default split count for 3-D multi-page `derived_k2v1_attn_gqa_pages` targeting
/// [`TARGET_MULTIPAGE_TGS`] total threadgroups across `(n_splits, g_tiles, n_pages)`.
pub(crate) fn recommended_splits_for_pages(
    n_pages: usize,
    gqa_group: usize,
    tile_g: usize,
    rows: usize,
) -> usize {
    splits_for_tg_budget(n_pages, gqa_group, tile_g, rows, TARGET_MULTIPAGE_TGS)
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct DerivedExactTailShape {
    pub(crate) head_dim: usize,
    pub(crate) gqa_group: usize,
    pub(crate) n_kv_head: usize,
    pub(crate) cache_rows: usize,
    pub(crate) sink_exact: usize,
    pub(crate) sealed_rows: usize,
    pub(crate) n_splits: usize,
    pub(crate) ring_mode: bool,
    /// `-1` reads device `kv_len` (decode, `m_rows == 1`). `>= 0` computes causal `p0 + q_row + 1`.
    pub(crate) p0: i32,
    pub(crate) m_rows: usize,
    pub(crate) scale: f32,
}

#[derive(Clone, Copy)]
pub(crate) struct DerivedExactTailCall<'b> {
    pub(crate) q: DeviceRange<'b>,
    pub(crate) k_cache: DeviceRange<'b>,
    pub(crate) v_cache: DeviceRange<'b>,
    pub(crate) sink_k: Option<DeviceRange<'b>>,
    pub(crate) sink_v: Option<DeviceRange<'b>>,
    pub(crate) kv_len: Option<DeviceRange<'b>>,
    pub(crate) out_m: DeviceRange<'b>,
    pub(crate) out_l: DeviceRange<'b>,
    pub(crate) out_v: DeviceRange<'b>,
    pub(crate) status: DeviceRange<'b>,
    pub(crate) shape: DerivedExactTailShape,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct DerivedExactTailParams {
    head_dim: u32,
    gqa_group: u32,
    n_kv_head: u32,
    cache_rows: u32,
    sink_exact: u32,
    sealed_rows: u32,
    n_splits: u32,
    ring_mode: u32,
    p0: i32,
    m_rows: u32,
    has_sinks: u32,
    has_kv_len: u32,
    scale: f32,
    pad: u32,
}
const _: () = assert!(std::mem::size_of::<DerivedExactTailParams>() == 56);

#[derive(Debug, Clone, Copy)]
pub(crate) struct DerivedK2v1MergeCombineShape {
    pub(crate) head_dim: usize,
    pub(crate) gqa_group: usize,
    pub(crate) n_pages: usize,
    pub(crate) n_splits: usize,
    pub(crate) exact_splits: usize,
    pub(crate) head_base: usize,
    pub(crate) ld: usize,
    pub(crate) n_kv_head: usize,
    pub(crate) m_rows: usize,
}

#[derive(Clone, Copy)]
pub(crate) struct DerivedK2v1MergeCombineCall<'b> {
    pub(crate) drv_m: Option<DeviceRange<'b>>,
    pub(crate) drv_l: Option<DeviceRange<'b>>,
    pub(crate) drv_v: Option<DeviceRange<'b>>,
    pub(crate) ex_m: DeviceRange<'b>,
    pub(crate) ex_l: DeviceRange<'b>,
    pub(crate) ex_v: DeviceRange<'b>,
    pub(crate) sinks: Option<DeviceRange<'b>>,
    pub(crate) proj: Option<DeviceRange<'b>>,
    pub(crate) out: DeviceRange<'b>,
    pub(crate) status: DeviceRange<'b>,
    pub(crate) shape: DerivedK2v1MergeCombineShape,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct DerivedK2v1MergeCombineParams {
    head_dim: u32,
    gqa_group: u32,
    n_pages: u32,
    n_splits: u32,
    exact_splits: u32,
    head_base: u32,
    ld: u32,
    n_kv_head: u32,
    m_rows: u32,
    has_drv: u32,
    has_sinks: u32,
    has_proj: u32,
}
const _: () = assert!(std::mem::size_of::<DerivedK2v1MergeCombineParams>() == 48);

#[derive(Debug, Clone, Copy)]
pub(crate) struct DerivedKvPackShape {
    pub(crate) first_row: usize,
    pub(crate) n_rows: usize,
    pub(crate) cache_rows: usize,
    pub(crate) n_kv_head: usize,
    pub(crate) head_dim: usize,
    pub(crate) row_words: usize,
    pub(crate) ring_mode: bool,
    pub(crate) is_v: bool,
}

#[derive(Clone, Copy)]
pub(crate) struct DerivedKvPackCall<'b> {
    pub(crate) kv_cache: DeviceRange<'b>,
    pub(crate) mu: DeviceRange<'b>,
    pub(crate) fwd: DeviceRange<'b>,
    pub(crate) step: DeviceRange<'b>,
    pub(crate) bits: DeviceRange<'b>,
    pub(crate) perm: DeviceRange<'b>,
    pub(crate) gain_den: Option<DeviceRange<'b>>,
    pub(crate) out_packed: DeviceRange<'b>,
    pub(crate) status: DeviceRange<'b>,
    pub(crate) shape: DerivedKvPackShape,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct DerivedKvPackParams {
    first_row: u32,
    n_rows: u32,
    cache_rows: u32,
    n_kv_head: u32,
    head_dim: u32,
    row_words: u32,
    ring_mode: u32,
    is_v: u32,
    pad: u32,
}
const _: () = assert!(std::mem::size_of::<DerivedKvPackParams>() == 36);

#[derive(Debug, Clone, Copy)]
pub(crate) struct DerivedK2v1MergeShape {
    pub(crate) head_dim: usize,
    pub(crate) gqa_group: usize,
    pub(crate) n_pages: usize,
    pub(crate) n_splits: usize,
    pub(crate) sink_logit: f32,
}

#[derive(Clone, Copy)]
pub(crate) struct DerivedK2v1MergeCall<'b> {
    pub(crate) in_m: DeviceRange<'b>,
    pub(crate) in_l: DeviceRange<'b>,
    pub(crate) in_v: DeviceRange<'b>,
    pub(crate) out: DeviceRange<'b>,
    pub(crate) status: DeviceRange<'b>,
    pub(crate) shape: DerivedK2v1MergeShape,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct DerivedK2v1MergeParams {
    head_dim: u32,
    gqa_group: u32,
    n_pages: u32,
    n_splits: u32,
    sink_logit: f32,
}
const _: () = assert!(std::mem::size_of::<DerivedK2v1MergeParams>() == 20);

#[derive(Debug, Clone, Copy)]
pub(crate) struct DerivedK2v1GqaShape {
    pub(crate) head_dim: usize,
    pub(crate) rows: usize,
    pub(crate) k_row_words: usize,
    pub(crate) v_row_words: usize,
    pub(crate) n_splits: usize,
    pub(crate) gqa_group: usize,
    pub(crate) scale: f32,
}

#[derive(Clone, Copy)]
pub(crate) struct DerivedK2v1GqaCall<'b> {
    pub(crate) q: DeviceRange<'b>,
    pub(crate) k_packed: DeviceRange<'b>,
    pub(crate) k_inv8: DeviceRange<'b>,
    pub(crate) k_aux: DeviceRange<'b>,
    pub(crate) v_packed: DeviceRange<'b>,
    pub(crate) v_inv8: DeviceRange<'b>,
    pub(crate) v_aux: DeviceRange<'b>,
    pub(crate) out_m: DeviceRange<'b>,
    pub(crate) out_l: DeviceRange<'b>,
    pub(crate) out_v: DeviceRange<'b>,
    pub(crate) status: DeviceRange<'b>,
    pub(crate) shape: DerivedK2v1GqaShape,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct DerivedK2v1GqaParams {
    head_dim: u32,
    rows: u32,
    k_row_words: u32,
    v_row_words: u32,
    n_splits: u32,
    gqa_group: u32,
    n_pages: u32,
    table_shared: u32,
    scale: f32,
    n_kv_head: u32,
    m_rows: u32,
}
const _: () = assert!(std::mem::size_of::<DerivedK2v1GqaParams>() == 44);

fn encode_gqa_params(p: &DerivedK2v1GqaParams) -> [u8; 44] {
    let mut bytes = [0u8; 44];
    bytes[0..4].copy_from_slice(&p.head_dim.to_le_bytes());
    bytes[4..8].copy_from_slice(&p.rows.to_le_bytes());
    bytes[8..12].copy_from_slice(&p.k_row_words.to_le_bytes());
    bytes[12..16].copy_from_slice(&p.v_row_words.to_le_bytes());
    bytes[16..20].copy_from_slice(&p.n_splits.to_le_bytes());
    bytes[20..24].copy_from_slice(&p.gqa_group.to_le_bytes());
    bytes[24..28].copy_from_slice(&p.n_pages.to_le_bytes());
    bytes[28..32].copy_from_slice(&p.table_shared.to_le_bytes());
    bytes[32..36].copy_from_slice(&p.scale.to_le_bytes());
    bytes[36..40].copy_from_slice(&p.n_kv_head.to_le_bytes());
    bytes[40..44].copy_from_slice(&p.m_rows.to_le_bytes());
    bytes
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct DerivedK2v1Shape {
    pub(crate) head_dim: usize,
    pub(crate) rows: usize,
    pub(crate) k_row_words: usize,
    pub(crate) v_row_words: usize,
    pub(crate) n_splits: usize,
    pub(crate) scale: f32,
}

#[derive(Clone, Copy)]
pub(crate) struct DerivedK2v1Call<'b> {
    pub(crate) q: DeviceRange<'b>,
    pub(crate) k_packed: DeviceRange<'b>,
    pub(crate) k_inv8: DeviceRange<'b>,
    pub(crate) k_aux: DeviceRange<'b>,
    pub(crate) v_packed: DeviceRange<'b>,
    pub(crate) v_inv8: DeviceRange<'b>,
    pub(crate) v_aux: DeviceRange<'b>,
    pub(crate) out_m: DeviceRange<'b>,
    pub(crate) out_l: DeviceRange<'b>,
    pub(crate) out_v: DeviceRange<'b>,
    pub(crate) status: DeviceRange<'b>,
    pub(crate) shape: DerivedK2v1Shape,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct DerivedK2v1Params {
    head_dim: u32,
    rows: u32,
    k_row_words: u32,
    v_row_words: u32,
    n_splits: u32,
    scale: f32,
}
const _: () = assert!(std::mem::size_of::<DerivedK2v1Params>() == 24);

struct Plan {
    bindings: [Binding; 11],
    params: DerivedK2v1Params,
}

fn rule(detail: &str) -> EngError {
    EngError::BadRequest(format!("metal derived_k2v1_attn: {detail}"))
}

fn to_u32(v: usize) -> Result<u32, EngError> {
    u32::try_from(v).map_err(|_| rule("integer argument exceeds u32::MAX"))
}

impl MetalContext {
    /// Evaluates one fitted `(K, V)` `DerivedPage` pair strictly in code domain on Metal.
    pub(crate) fn derived_k2v1_attn(&self, call: DerivedK2v1Call<'_>) -> Result<(), EngError> {
        let mut frame = self.frame();
        frame.derived_k2v1_attn(call)?;
        frame.drain().map(|_| ())
    }

    /// Runs `repeats` back-to-back dispatches inside one command buffer and returns GPU ns.
    #[cfg(test)]
    pub(crate) fn derived_k2v1_attn_timed(
        &self,
        call: DerivedK2v1Call<'_>,
        repeats: usize,
    ) -> Result<u64, EngError> {
        let mut frame = self.frame_of(repeats);
        for _ in 0..repeats {
            frame.derived_k2v1_attn(call)?;
        }
        frame.drain()
    }

    /// Evaluates `gqa_group` (`1..=16`) query heads sharing one fitted `(K, V)` `DerivedPage`.
    pub(crate) fn derived_k2v1_attn_gqa(
        &self,
        call: DerivedK2v1GqaCall<'_>,
        tile_g: usize,
    ) -> Result<(), EngError> {
        let mut frame = self.frame();
        frame.derived_k2v1_attn_gqa(call, tile_g)?;
        frame.drain().map(|_| ())
    }

    /// Runs `repeats` back-to-back GQA dispatches inside one command buffer and returns GPU ns.
    #[cfg(test)]
    pub(crate) fn derived_k2v1_attn_gqa_timed(
        &self,
        call: DerivedK2v1GqaCall<'_>,
        tile_g: usize,
        repeats: usize,
    ) -> Result<u64, EngError> {
        let mut frame = self.frame_of(repeats);
        for _ in 0..repeats {
            frame.derived_k2v1_attn_gqa(call, tile_g)?;
        }
        frame.drain()
    }

    /// Reduces `[n_pages][gqa_group][n_splits]` `(out_m, out_l, out_v)` partials into normalized
    /// `[gqa_group][head_dim]` outputs on Metal.
    pub(crate) fn derived_k2v1_merge(
        &self,
        call: DerivedK2v1MergeCall<'_>,
    ) -> Result<(), EngError> {
        let mut frame = self.frame();
        frame.derived_k2v1_merge(call)?;
        frame.drain().map(|_| ())
    }

    /// Runs split-KV exact FP16 sink+tail attention on Metal (supports linear and `ring_mode`
    /// caches, device `kv_len` decode with `p0 == -1`, and causal `m_rows` prefill with `p0 >= 0`).
    pub(crate) fn derived_exact_tail(
        &self,
        call: DerivedExactTailCall<'_>,
    ) -> Result<(), EngError> {
        let mut frame = self.frame();
        frame.derived_exact_tail(call)?;
        frame.drain().map(|_| ())
    }

    /// Combines optional derived-page partials and exact sink+tail partials with optional logit
    /// sinks and sigmoid output projection gating across `m_rows * n_kv_head` heads on Metal.
    pub(crate) fn derived_k2v1_merge_combine(
        &self,
        call: DerivedK2v1MergeCombineCall<'_>,
    ) -> Result<(), EngError> {
        let mut frame = self.frame();
        frame.derived_k2v1_merge_combine(call)?;
        frame.drain().map(|_| ())
    }

    /// Transforms, quantizes, and bit-packs FP16 K or V rows directly into `[n_kv_head][n_rows][row_words]`
    /// device `u32` code words on Metal (matching `kvq_codec::{encode,pack_rows}` and CUDA
    /// `derived_kv_encode_pack_k`, with `_d128` specialization for `head_dim <= 128`).
    pub(crate) fn derived_kv_encode_pack(
        &self,
        call: DerivedKvPackCall<'_>,
    ) -> Result<(), EngError> {
        let mut frame = self.frame();
        frame.derived_kv_encode_pack(call)?;
        frame.drain().map(|_| ())
    }

    /// Runs `repeats` back-to-back `gqa + merge` pairs in one command buffer and returns GPU ns.
    #[cfg(test)]
    pub(crate) fn derived_k2v1_attn_gqa_merged_timed(
        &self,
        attn: DerivedK2v1GqaCall<'_>,
        tile_g: usize,
        merge: DerivedK2v1MergeCall<'_>,
        repeats: usize,
    ) -> Result<u64, EngError> {
        let mut frame = self.frame_of(repeats * 2);
        for _ in 0..repeats {
            frame.derived_k2v1_attn_gqa(attn, tile_g)?;
            frame.derived_k2v1_merge(merge)?;
        }
        frame.drain()
    }

    /// Dispatches `n_pages` contiguous `DerivedPage`s in a single 3-D grid (`grid.z = n_pages`),
    /// optionally sharing one `(k_inv8, k_aux, v_inv8, v_aux)` transform table (`table_shared`).
    pub(crate) fn derived_k2v1_attn_gqa_pages(
        &self,
        call: DerivedK2v1GqaCall<'_>,
        tile_g: usize,
        n_pages: usize,
        table_shared: bool,
    ) -> Result<(), EngError> {
        self.derived_k2v1_attn_gqa_pages_with_mode(call, tile_g, n_pages, table_shared, false)
    }

    /// Dispatches `n_pages` contiguous `DerivedPage`s. For `exact_k2v1` set to `true`, the function
    /// selects the specialized exact-`K2V1` kernel, which fails closed with `status |= 4` on
    /// non-exact pages.
    pub(crate) fn derived_k2v1_attn_gqa_pages_with_mode(
        &self,
        call: DerivedK2v1GqaCall<'_>,
        tile_g: usize,
        n_pages: usize,
        table_shared: bool,
        exact_k2v1: bool,
    ) -> Result<(), EngError> {
        self.derived_k2v1_attn_gqa_heads_with_mode(
            call,
            tile_g,
            n_pages,
            1,
            table_shared,
            exact_k2v1,
        )
    }

    /// Dispatches `[n_pages][n_kv_head]` contiguous `DerivedPage`s in one 3-D grid
    /// (`grid.z = n_pages * n_kv_head`), matching `derived_k2v1_merge_combine`'s
    /// `[page][kvh][g][split]` layout directly.
    pub(crate) fn derived_k2v1_attn_gqa_heads_with_mode(
        &self,
        call: DerivedK2v1GqaCall<'_>,
        tile_g: usize,
        n_pages: usize,
        n_kv_head: usize,
        table_shared: bool,
        exact_k2v1: bool,
    ) -> Result<(), EngError> {
        let mut frame = self.frame();
        frame.derived_k2v1_attn_gqa_heads_with_mode(
            call,
            tile_g,
            n_pages,
            n_kv_head,
            table_shared,
            exact_k2v1,
        )?;
        frame.drain().map(|_| ())
    }

    /// Runs `repeats` back-to-back single-grid `gqa_pages` (+ optional `merge`) pairs in one
    /// command buffer and returns total GPU ns.
    #[cfg(test)]
    pub(crate) fn derived_k2v1_attn_gqa_pages_merged_timed(
        &self,
        attn: DerivedK2v1GqaCall<'_>,
        tile_g: usize,
        n_pages: usize,
        table_shared: bool,
        merge: Option<DerivedK2v1MergeCall<'_>>,
        repeats: usize,
    ) -> Result<u64, EngError> {
        self.derived_k2v1_attn_gqa_pages_mode_merged_timed(
            attn,
            tile_g,
            n_pages,
            table_shared,
            false,
            merge,
            repeats,
        )
    }

    /// Runs `repeats` back-to-back `gqa_pages_with_mode` (+ optional `merge`) pairs and returns GPU ns.
    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn derived_k2v1_attn_gqa_pages_mode_merged_timed(
        &self,
        attn: DerivedK2v1GqaCall<'_>,
        tile_g: usize,
        n_pages: usize,
        table_shared: bool,
        exact_k2v1: bool,
        merge: Option<DerivedK2v1MergeCall<'_>>,
        repeats: usize,
    ) -> Result<u64, EngError> {
        let ops_per = 1 + usize::from(merge.is_some());
        let mut frame = self.frame_of(repeats * ops_per);
        for _ in 0..repeats {
            frame.derived_k2v1_attn_gqa_pages_with_mode(
                attn,
                tile_g,
                n_pages,
                table_shared,
                exact_k2v1,
            )?;
            if let Some(m) = merge {
                frame.derived_k2v1_merge(m)?;
            }
        }
        frame.drain()
    }

    /// Encodes and drains one dispatch of a named kernel from `SOURCE` (used by parity tests
    /// comparing `d128` specialization against `d256` and verifying `d128` rejects `head_dim=256`).
    #[cfg(test)]
    pub(crate) fn derived_k2v1_attn_gqa_named_kernel(
        &self,
        kname: &'static str,
        attn: DerivedK2v1GqaCall<'_>,
        tile_g: usize,
        n_pages: usize,
        table_shared: bool,
    ) -> Result<(), EngError> {
        let mut frame = self.frame_of(1);
        let shared = frame.shared();
        let (bindings, p) = plan_gqa_call(shared, &attn, n_pages, 1, table_shared)?;
        let kernel = shared.kernel(kname, SOURCE)?;
        let bytes = encode_gqa_params(&p);
        let g_tiles = (p.gqa_group as usize).div_ceil(tile_g);
        let grid: Grid = [p.n_splits as usize * THREADS, g_tiles, n_pages];
        frame.encode(&kernel, &bindings, &bytes, grid, [THREADS, 1, 1], 1)?;
        let _ = frame.drain()?;
        Ok(())
    }

    /// Runs `repeats` sequences of `attns.len()` GQA page dispatches followed by one `merge`.
    #[cfg(test)]
    pub(crate) fn derived_k2v1_attn_gqa_multipage_merged_timed(
        &self,
        attns: &[DerivedK2v1GqaCall<'_>],
        tile_g: usize,
        merge: Option<DerivedK2v1MergeCall<'_>>,
        repeats: usize,
    ) -> Result<u64, EngError> {
        let ops_per = attns.len() + usize::from(merge.is_some());
        let mut frame = self.frame_of(repeats * ops_per);
        for _ in 0..repeats {
            for &call in attns {
                frame.derived_k2v1_attn_gqa(call, tile_g)?;
            }
            if let Some(m) = merge {
                frame.derived_k2v1_merge(m)?;
            }
        }
        frame.drain()
    }
}

fn prefill_qt16_plan(
    head_dim: u32,
    rows: u32,
    n_splits: u32,
    total_q: usize,
    n_kv_head: usize,
    exact_k2v1: bool,
) -> Option<(&'static str, Grid)> {
    if exact_k2v1 || n_splits != 1 || total_q < 16 {
        return None;
    }
    let kname = match head_dim {
        128 if (rows & 31) == 0 => KERNEL_PREFILL_QT16_D128,
        256 if (rows & 15) == 0 => KERNEL_PREFILL_QT16_D256,
        _ => return None,
    };
    let q_tiles = total_q.div_ceil(16);
    if q_tiles > MAX_GRID_DIM {
        return None;
    }
    let grid: Grid = [THREADS, q_tiles, n_kv_head];
    let fits = grid
        .iter()
        .try_fold(1usize, |acc, &dim| acc.checked_mul(dim))
        .is_some_and(|total| total <= u32::MAX as usize);
    fits.then_some((kname, grid))
}

impl Frame {
    /// Encodes one code-domain `DerivedPage` attention dispatch into the frame.
    pub(crate) fn derived_k2v1_attn(&mut self, call: DerivedK2v1Call<'_>) -> Result<(), EngError> {
        let shared = self.shared();
        let plan = plan_call(shared, &call)?;
        let kernel = shared.kernel(KERNEL, SOURCE)?;
        let p = plan.params;
        let mut bytes = [0u8; 24];
        bytes[0..4].copy_from_slice(&p.head_dim.to_le_bytes());
        bytes[4..8].copy_from_slice(&p.rows.to_le_bytes());
        bytes[8..12].copy_from_slice(&p.k_row_words.to_le_bytes());
        bytes[12..16].copy_from_slice(&p.v_row_words.to_le_bytes());
        bytes[16..20].copy_from_slice(&p.n_splits.to_le_bytes());
        bytes[20..24].copy_from_slice(&p.scale.to_le_bytes());
        let grid: Grid = [p.n_splits as usize * THREADS, 1, 1];
        self.encode(&kernel, &plan.bindings, &bytes, grid, [THREADS, 1, 1], 1)
    }

    /// Encodes one grouped-query code-domain `DerivedPage` dispatch (`tile_g` must be `2`, `4`, or `8`).
    pub(crate) fn derived_k2v1_attn_gqa(
        &mut self,
        call: DerivedK2v1GqaCall<'_>,
        tile_g: usize,
    ) -> Result<(), EngError> {
        self.derived_k2v1_attn_gqa_pages(call, tile_g, 1, true)
    }

    /// Encodes `n_pages` contiguous `DerivedPage`s in one 3-D grouped-query dispatch (`grid.z = n_pages`).
    pub(crate) fn derived_k2v1_attn_gqa_pages(
        &mut self,
        call: DerivedK2v1GqaCall<'_>,
        tile_g: usize,
        n_pages: usize,
        table_shared: bool,
    ) -> Result<(), EngError> {
        self.derived_k2v1_attn_gqa_pages_with_mode(call, tile_g, n_pages, table_shared, false)
    }

    /// Encodes `n_pages` contiguous `DerivedPage`s using either the generic kernel or the
    /// compile-time specialized exact-`K2V1` kernel (fail-closed `status |= 4` on mismatch).
    pub(crate) fn derived_k2v1_attn_gqa_pages_with_mode(
        &mut self,
        call: DerivedK2v1GqaCall<'_>,
        tile_g: usize,
        n_pages: usize,
        table_shared: bool,
        exact_k2v1: bool,
    ) -> Result<(), EngError> {
        self.derived_k2v1_attn_gqa_heads_with_mode(
            call,
            tile_g,
            n_pages,
            1,
            table_shared,
            exact_k2v1,
        )
    }

    /// Encodes `[n_pages][n_kv_head]` contiguous `DerivedPage`s in one 3-D dispatch
    /// (`grid.z = n_pages * n_kv_head`) producing `[page][kvh][g][split]` partials.
    pub(crate) fn derived_k2v1_attn_gqa_heads_with_mode(
        &mut self,
        call: DerivedK2v1GqaCall<'_>,
        tile_g: usize,
        n_pages: usize,
        n_kv_head: usize,
        table_shared: bool,
        exact_k2v1: bool,
    ) -> Result<(), EngError> {
        let shared = self.shared();
        let (bindings, p) =
            plan_gqa_call_inner(shared, &call, n_pages, n_kv_head, 1, table_shared, false)?;
        let kname = match (tile_g, exact_k2v1, p.head_dim <= 128) {
            (2, false, false) => KERNEL_GQA2,
            (4, false, false) => KERNEL_GQA4,
            (8, false, false) => KERNEL_GQA8,
            (2, true, false) => KERNEL_GQA2_EXACT,
            (4, true, false) => KERNEL_GQA4_EXACT,
            (8, true, false) => KERNEL_GQA8_EXACT,
            (2, false, true) => KERNEL_GQA2_D128,
            (4, false, true) => KERNEL_GQA4_D128,
            (8, false, true) => KERNEL_GQA8_D128,
            (2, true, true) => KERNEL_GQA2_EXACT_D128,
            (4, true, true) => KERNEL_GQA4_EXACT_D128,
            (8, true, true) => KERNEL_GQA8_EXACT_D128,
            _ => return Err(rule("tile_g must be 2, 4, or 8")),
        };
        let kernel = shared.kernel(kname, SOURCE)?;
        let bytes = encode_gqa_params(&p);
        let g_tiles = (p.gqa_group as usize).div_ceil(tile_g);
        let z_dim = (p.n_pages as usize)
            .checked_mul(p.n_kv_head as usize)
            .ok_or_else(|| rule("gqa_heads grid.z overflow"))?;
        let grid: Grid = [p.n_splits as usize * THREADS, g_tiles, z_dim];
        if grid
            .iter()
            .try_fold(1usize, |acc, &dim| acc.checked_mul(dim))
            .is_none_or(|total| total > u32::MAX as usize)
        {
            return Err(rule("3-D launch grid exceeds u32::MAX threads"));
        }
        self.encode(&kernel, &bindings, &bytes, grid, [THREADS, 1, 1], 1)
    }

    /// Encodes `m_rows` prefill queries accumulating all `n_pages` derived pages into
    /// `[m_rows][n_kv_head][gqa_group][n_splits]` partials (`O(1)` VRAM in `n_pages`).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn derived_k2v1_prefill_gqa(
        &mut self,
        call: DerivedK2v1GqaCall<'_>,
        tile_g: usize,
        n_pages: usize,
        n_kv_head: usize,
        m_rows: usize,
        exact_k2v1: bool,
    ) -> Result<(), EngError> {
        let shared = self.shared();
        let (bindings, p) =
            plan_gqa_call_inner(shared, &call, n_pages, n_kv_head, m_rows, false, true)?;
        let bytes = encode_gqa_params(&p);
        let total_q = m_rows.saturating_mul(p.gqa_group as usize);
        if let Some((kname, grid)) = prefill_qt16_plan(
            p.head_dim, p.rows, p.n_splits, total_q, n_kv_head, exact_k2v1,
        ) {
            let kernel = shared.kernel(kname, SOURCE)?;
            return self.encode(&kernel, &bindings, &bytes, grid, [THREADS, 1, 1], 1);
        }
        let kname = match (tile_g, exact_k2v1, p.head_dim <= 128) {
            (2, false, false) => KERNEL_PREFILL_GQA2,
            (4, false, false) => KERNEL_PREFILL_GQA4,
            (8, false, false) => KERNEL_PREFILL_GQA8,
            (2, true, false) => KERNEL_PREFILL_GQA2_EXACT,
            (4, true, false) => KERNEL_PREFILL_GQA4_EXACT,
            (8, true, false) => KERNEL_PREFILL_GQA8_EXACT,
            (2, false, true) => KERNEL_PREFILL_GQA2_D128,
            (4, false, true) => KERNEL_PREFILL_GQA4_D128,
            (8, false, true) => KERNEL_PREFILL_GQA8_D128,
            (2, true, true) => KERNEL_PREFILL_GQA2_EXACT_D128,
            (4, true, true) => KERNEL_PREFILL_GQA4_EXACT_D128,
            (8, true, true) => KERNEL_PREFILL_GQA8_EXACT_D128,
            _ => return Err(rule("tile_g must be 2, 4, or 8")),
        };
        let kernel = shared.kernel(kname, SOURCE)?;
        let g_tiles = (p.gqa_group as usize).div_ceil(tile_g);
        let y_dim = m_rows
            .checked_mul(g_tiles)
            .ok_or_else(|| rule("prefill gqa grid.y overflow"))?;
        if y_dim > MAX_GRID_DIM {
            return Err(rule("prefill gqa m_rows * g_tiles exceeds grid limit"));
        }
        let grid: Grid = [p.n_splits as usize * THREADS, y_dim, n_kv_head];
        if grid
            .iter()
            .try_fold(1usize, |acc, &dim| acc.checked_mul(dim))
            .is_none_or(|total| total > u32::MAX as usize)
        {
            return Err(rule("3-D launch grid exceeds u32::MAX threads"));
        }
        self.encode(&kernel, &bindings, &bytes, grid, [THREADS, 1, 1], 1)
    }

    /// Encodes one multi-page/multi-split online-softmax merge dispatch into the frame.
    pub(crate) fn derived_k2v1_merge(
        &mut self,
        call: DerivedK2v1MergeCall<'_>,
    ) -> Result<(), EngError> {
        let shared = self.shared();
        let (bindings, p) = plan_merge_call(shared, &call)?;
        let kernel = shared.kernel(KERNEL_MERGE, SOURCE)?;
        let mut bytes = [0u8; 20];
        bytes[0..4].copy_from_slice(&p.head_dim.to_le_bytes());
        bytes[4..8].copy_from_slice(&p.gqa_group.to_le_bytes());
        bytes[8..12].copy_from_slice(&p.n_pages.to_le_bytes());
        bytes[12..16].copy_from_slice(&p.n_splits.to_le_bytes());
        bytes[16..20].copy_from_slice(&p.sink_logit.to_le_bytes());
        let grid: Grid = [p.gqa_group as usize * THREADS, p.head_dim as usize / 32, 1];
        self.encode(&kernel, &bindings, &bytes, grid, [THREADS, 1, 1], 1)
    }

    /// Encodes split-KV exact FP16 sink+tail attention into the frame (dispatches `_d128` for
    /// `head_dim <= 128`).
    pub(crate) fn derived_exact_tail(
        &mut self,
        call: DerivedExactTailCall<'_>,
    ) -> Result<(), EngError> {
        let shared = self.shared();
        let (bindings, p) = plan_exact_tail_call(shared, &call)?;
        let mut bytes = [0u8; 56];
        bytes[0..4].copy_from_slice(&p.head_dim.to_le_bytes());
        bytes[4..8].copy_from_slice(&p.gqa_group.to_le_bytes());
        bytes[8..12].copy_from_slice(&p.n_kv_head.to_le_bytes());
        bytes[12..16].copy_from_slice(&p.cache_rows.to_le_bytes());
        bytes[16..20].copy_from_slice(&p.sink_exact.to_le_bytes());
        bytes[20..24].copy_from_slice(&p.sealed_rows.to_le_bytes());
        bytes[24..28].copy_from_slice(&p.n_splits.to_le_bytes());
        bytes[28..32].copy_from_slice(&p.ring_mode.to_le_bytes());
        bytes[32..36].copy_from_slice(&p.p0.to_le_bytes());
        bytes[36..40].copy_from_slice(&p.m_rows.to_le_bytes());
        bytes[40..44].copy_from_slice(&p.has_sinks.to_le_bytes());
        bytes[44..48].copy_from_slice(&p.has_kv_len.to_le_bytes());
        bytes[48..52].copy_from_slice(&p.scale.to_le_bytes());
        bytes[52..56].copy_from_slice(&p.pad.to_le_bytes());
        let total_q = (p.m_rows as usize).saturating_mul(p.gqa_group as usize);
        let h4_aligned = call.k_cache.offset().is_multiple_of(8)
            && call.v_cache.offset().is_multiple_of(8)
            && call.sink_k.is_none_or(|b| b.offset().is_multiple_of(8))
            && call.sink_v.is_none_or(|b| b.offset().is_multiple_of(8));
        if h4_aligned
            && p.p0 >= 0
            && p.m_rows >= 2
            && p.n_splits == 1
            && (p.head_dim == 128 || p.head_dim == 256)
            && total_q >= 16
        {
            let q_tiles = total_q.div_ceil(16);
            if q_tiles <= MAX_GRID_DIM {
                let grid: Grid = [THREADS, q_tiles, p.n_kv_head as usize];
                if grid
                    .iter()
                    .try_fold(1usize, |acc, &dim| acc.checked_mul(dim))
                    .is_some_and(|total| total <= u32::MAX as usize)
                {
                    let kname = if p.head_dim == 128 {
                        KERNEL_EXACT_TAIL_PREFILL_QT16_D128
                    } else {
                        KERNEL_EXACT_TAIL_PREFILL_QT16_D256
                    };
                    let kernel = shared.kernel(kname, SOURCE)?;
                    return self.encode(&kernel, &bindings, &bytes, grid, [THREADS, 1, 1], 1);
                }
            }
        }
        let kname = if p.head_dim <= 128 {
            KERNEL_EXACT_TAIL_D128
        } else {
            KERNEL_EXACT_TAIL
        };
        let kernel = shared.kernel(kname, SOURCE)?;
        let grid: Grid = [
            p.n_splits as usize * THREADS,
            p.n_kv_head as usize,
            p.m_rows as usize,
        ];
        if grid
            .iter()
            .try_fold(1usize, |acc, &dim| acc.checked_mul(dim))
            .is_none_or(|total| total > u32::MAX as usize)
        {
            return Err(rule("exact_tail 3-D launch grid exceeds u32::MAX threads"));
        }
        self.encode(&kernel, &bindings, &bytes, grid, [THREADS, 1, 1], 1)
    }

    /// Encodes combined derived-page + exact sink+tail merge (with optional sinks and proj gate).
    pub(crate) fn derived_k2v1_merge_combine(
        &mut self,
        call: DerivedK2v1MergeCombineCall<'_>,
    ) -> Result<(), EngError> {
        let shared = self.shared();
        let (bindings, p) = plan_merge_combine_call(shared, &call)?;
        let kernel = shared.kernel(KERNEL_MERGE_COMBINE, SOURCE)?;
        let mut bytes = [0u8; 48];
        bytes[0..4].copy_from_slice(&p.head_dim.to_le_bytes());
        bytes[4..8].copy_from_slice(&p.gqa_group.to_le_bytes());
        bytes[8..12].copy_from_slice(&p.n_pages.to_le_bytes());
        bytes[12..16].copy_from_slice(&p.n_splits.to_le_bytes());
        bytes[16..20].copy_from_slice(&p.exact_splits.to_le_bytes());
        bytes[20..24].copy_from_slice(&p.head_base.to_le_bytes());
        bytes[24..28].copy_from_slice(&p.ld.to_le_bytes());
        bytes[28..32].copy_from_slice(&p.n_kv_head.to_le_bytes());
        bytes[32..36].copy_from_slice(&p.m_rows.to_le_bytes());
        bytes[36..40].copy_from_slice(&p.has_drv.to_le_bytes());
        bytes[40..44].copy_from_slice(&p.has_sinks.to_le_bytes());
        bytes[44..48].copy_from_slice(&p.has_proj.to_le_bytes());
        let z = (p.m_rows as usize)
            .checked_mul(p.n_kv_head as usize)
            .ok_or_else(|| rule("merge_combine grid z overflow"))?;
        let grid: Grid = [p.gqa_group as usize * THREADS, p.head_dim as usize / 32, z];
        if grid
            .iter()
            .try_fold(1usize, |acc, &dim| acc.checked_mul(dim))
            .is_none_or(|total| total > u32::MAX as usize)
        {
            return Err(rule(
                "merge_combine 3-D launch grid exceeds u32::MAX threads",
            ));
        }
        self.encode(&kernel, &bindings, &bytes, grid, [THREADS, 1, 1], 1)
    }

    /// Encodes FP16 K/V rows into packed `DerivedPage` `u32` code words. For `head_dim <= 128`, the
    /// function dispatches `_d128`.
    pub(crate) fn derived_kv_encode_pack(
        &mut self,
        call: DerivedKvPackCall<'_>,
    ) -> Result<(), EngError> {
        let shared = self.shared();
        let (bindings, p) = plan_kv_pack_call(shared, &call)?;
        let kname = if p.head_dim <= 128 {
            KERNEL_KV_ENCODE_PACK_D128
        } else {
            KERNEL_KV_ENCODE_PACK
        };
        let kernel = shared.kernel(kname, SOURCE)?;
        let mut bytes = [0u8; 36];
        bytes[0..4].copy_from_slice(&p.first_row.to_le_bytes());
        bytes[4..8].copy_from_slice(&p.n_rows.to_le_bytes());
        bytes[8..12].copy_from_slice(&p.cache_rows.to_le_bytes());
        bytes[12..16].copy_from_slice(&p.n_kv_head.to_le_bytes());
        bytes[16..20].copy_from_slice(&p.head_dim.to_le_bytes());
        bytes[20..24].copy_from_slice(&p.row_words.to_le_bytes());
        bytes[24..28].copy_from_slice(&p.ring_mode.to_le_bytes());
        bytes[28..32].copy_from_slice(&p.is_v.to_le_bytes());
        bytes[32..36].copy_from_slice(&p.pad.to_le_bytes());
        const KV_PACK_TILE_R: usize = 8;
        const KV_PACK_THREADS: usize = 128;
        let grid: Grid = [
            (p.n_rows as usize).div_ceil(KV_PACK_TILE_R) * KV_PACK_THREADS,
            p.n_kv_head as usize,
            1,
        ];
        if grid
            .iter()
            .try_fold(1usize, |acc, &dim| acc.checked_mul(dim))
            .is_none_or(|total| total > u32::MAX as usize)
        {
            return Err(rule("kv_encode_pack launch grid exceeds u32::MAX threads"));
        }
        self.encode(&kernel, &bindings, &bytes, grid, [KV_PACK_THREADS, 1, 1], 1)
    }
}

fn plan_kv_pack_call(
    shared: &Shared,
    call: &DerivedKvPackCall<'_>,
) -> Result<([Binding; 9], DerivedKvPackParams), EngError> {
    let s = call.shape;
    if !s.head_dim.is_multiple_of(MIN_HEAD_DIM)
        || !(MIN_HEAD_DIM..=MAX_HEAD_DIM).contains(&s.head_dim)
        || !(1..=MAX_GRID_DIM).contains(&s.n_rows)
        || !(1..=MAX_GRID_DIM).contains(&s.n_kv_head)
        || s.cache_rows == 0
    {
        return Err(rule("invalid derived_kv_encode_pack shape"));
    }
    if s.is_v {
        if call.gain_den.is_none() || s.row_words < 2 {
            return Err(rule(
                "V derived_kv_encode_pack requires gain_den and row_words >= 2",
            ));
        }
    } else if call.gain_den.is_some() || s.row_words < 1 {
        return Err(rule(
            "K derived_kv_encode_pack rejects gain_den and requires row_words >= 1",
        ));
    }
    if s.ring_mode {
        if s.n_rows > s.cache_rows {
            return Err(rule(
                "ring derived_kv_encode_pack requires n_rows <= cache_rows",
            ));
        }
    } else if s
        .first_row
        .checked_add(s.n_rows)
        .is_none_or(|end| end > s.cache_rows)
    {
        return Err(rule(
            "linear derived_kv_encode_pack requires first_row + n_rows <= cache_rows",
        ));
    }
    let first_row = to_u32(s.first_row)?;
    let cache_rows = to_u32(s.cache_rows)?;
    let row_words = to_u32(s.row_words)?;

    let kv_bytes = s
        .cache_rows
        .checked_mul(s.n_kv_head)
        .and_then(|v| v.checked_mul(s.head_dim))
        .and_then(|v| v.checked_mul(2))
        .ok_or_else(|| rule("kv_encode_pack kv_cache byte overflow"))?;
    let vec_f32_bytes = s
        .n_kv_head
        .checked_mul(s.head_dim)
        .and_then(|v| v.checked_mul(4))
        .ok_or_else(|| rule("kv_encode_pack vec byte overflow"))?;
    let fwd_bytes = vec_f32_bytes
        .checked_mul(s.head_dim)
        .ok_or_else(|| rule("kv_encode_pack fwd byte overflow"))?;
    let bits_bytes = s
        .n_kv_head
        .checked_mul(s.head_dim)
        .ok_or_else(|| rule("kv_encode_pack bits byte overflow"))?;
    let perm_bytes = bits_bytes
        .checked_mul(2)
        .ok_or_else(|| rule("kv_encode_pack perm byte overflow"))?;
    let out_bytes = s
        .n_kv_head
        .checked_mul(s.n_rows)
        .and_then(|v| v.checked_mul(s.row_words))
        .and_then(|v| v.checked_mul(4))
        .ok_or_else(|| rule("kv_encode_pack out_packed byte overflow"))?;

    require_range(shared, "kv_cache", &call.kv_cache, kv_bytes, RANGE_ALIGN)?;
    require_range(shared, "mu", &call.mu, vec_f32_bytes, RANGE_ALIGN)?;
    require_range(shared, "fwd", &call.fwd, fwd_bytes, RANGE_ALIGN)?;
    require_range(shared, "step", &call.step, vec_f32_bytes, RANGE_ALIGN)?;
    require_range(shared, "bits", &call.bits, bits_bytes, RANGE_ALIGN)?;
    require_range(shared, "perm", &call.perm, perm_bytes, RANGE_ALIGN)?;
    require_range(
        shared,
        "out_packed",
        &call.out_packed,
        out_bytes,
        RANGE_ALIGN,
    )?;
    require_range(shared, "status", &call.status, 4, RANGE_ALIGN)?;

    let mut reads = vec![
        call.kv_cache,
        call.mu,
        call.fwd,
        call.step,
        call.bits,
        call.perm,
    ];
    if let Some(gd) = call.gain_den {
        let gd_bytes = s
            .n_kv_head
            .checked_mul(4)
            .ok_or_else(|| rule("kv_encode_pack gain_den byte overflow"))?;
        require_range(shared, "gain_den", &gd, gd_bytes, RANGE_ALIGN)?;
        reads.push(gd);
    }
    let writes = [call.out_packed, call.status];
    check_rw_overlap(&writes, &reads)?;

    Ok((
        [
            call.kv_cache.binding(),
            call.mu.binding(),
            call.fwd.binding(),
            call.step.binding(),
            call.bits.binding(),
            call.perm.binding(),
            call.gain_den.unwrap_or(call.mu).binding(),
            call.out_packed.binding(),
            call.status.binding(),
        ],
        DerivedKvPackParams {
            first_row,
            n_rows: to_u32(s.n_rows)?,
            cache_rows,
            n_kv_head: to_u32(s.n_kv_head)?,
            head_dim: to_u32(s.head_dim)?,
            row_words,
            ring_mode: u32::from(s.ring_mode),
            is_v: u32::from(s.is_v),
            pad: 0,
        },
    ))
}

fn check_rw_overlap(writes: &[DeviceRange<'_>], reads: &[DeviceRange<'_>]) -> Result<(), EngError> {
    for (wi, w) in writes.iter().enumerate() {
        for r in reads {
            if overlaps(w, r) {
                return Err(rule("written range overlaps an input range"));
            }
        }
        for w2 in &writes[wi + 1..] {
            if overlaps(w, w2) {
                return Err(rule("written ranges overlap"));
            }
        }
    }
    Ok(())
}

fn validate_exact_tail_sinks_and_bounds(call: &DerivedExactTailCall<'_>) -> Result<(), EngError> {
    let s = call.shape;
    if !s.ring_mode {
        if call.sink_k.is_some() || call.sink_v.is_some() {
            return Err(rule("non-ring exact_tail rejects sink_k/sink_v"));
        }
    } else if s.sink_exact > 0 && s.sealed_rows > 0 {
        if call.sink_k.is_none() || call.sink_v.is_none() {
            return Err(rule(
                "ring exact_tail with sealed sinks requires sink_k/sink_v",
            ));
        }
    } else if call.sink_k.is_some() != call.sink_v.is_some() {
        return Err(rule("sink_k and sink_v must both be present or absent"));
    }

    let _ = i32::try_from(s.cache_rows).map_err(|_| rule("cache_rows exceeds i32::MAX"))?;
    let _ = s
        .sink_exact
        .checked_add(s.sealed_rows)
        .and_then(|sum| i32::try_from(sum).ok())
        .ok_or_else(|| rule("sink_exact + sealed_rows exceeds i32::MAX"))?;
    if s.p0 >= 0 {
        let _ = i32::try_from(i64::from(s.p0) + s.m_rows as i64)
            .map_err(|_| rule("p0 + m_rows exceeds i32::MAX"))?;
    }
    Ok(())
}

fn validate_exact_tail_shape(call: &DerivedExactTailCall<'_>) -> Result<(), EngError> {
    let s = call.shape;
    if !s.head_dim.is_multiple_of(MIN_HEAD_DIM)
        || !(MIN_HEAD_DIM..=MAX_HEAD_DIM).contains(&s.head_dim)
        || !(1..=MAX_GQA_GROUP).contains(&s.gqa_group)
        || !(1..=MAX_GRID_DIM).contains(&s.n_kv_head)
        || s.cache_rows == 0
        || !(1..=MAX_EXACT_SPLITS).contains(&s.n_splits)
        || s.p0 < -1
        || !(1..=MAX_GRID_DIM).contains(&s.m_rows)
        || !s.scale.is_finite()
        || s.scale <= 0.0
    {
        return Err(rule("invalid derived_exact_tail shape"));
    }
    if s.p0 == -1 {
        if s.m_rows != 1 || call.kv_len.is_none() {
            return Err(rule("decode exact_tail requires m_rows == 1 and kv_len"));
        }
    } else if call.kv_len.is_some() {
        return Err(rule("prefill exact_tail rejects kv_len when p0 >= 0"));
    }
    validate_exact_tail_sinks_and_bounds(call)
}

fn validate_exact_tail_ranges(
    shared: &Shared,
    call: &DerivedExactTailCall<'_>,
) -> Result<(u32, u32), EngError> {
    let s = call.shape;
    let q_elems = s
        .m_rows
        .checked_mul(s.n_kv_head)
        .and_then(|v| v.checked_mul(s.gqa_group))
        .and_then(|v| v.checked_mul(s.head_dim))
        .ok_or_else(|| rule("exact_tail q span overflow"))?;
    let q_bytes = q_elems
        .checked_mul(4)
        .ok_or_else(|| rule("exact_tail q byte overflow"))?;
    let kv_bytes = s
        .cache_rows
        .checked_mul(s.n_kv_head)
        .and_then(|v| v.checked_mul(s.head_dim))
        .and_then(|v| v.checked_mul(2))
        .ok_or_else(|| rule("exact_tail kv byte overflow"))?;
    let ml_bytes = s
        .m_rows
        .checked_mul(s.n_kv_head)
        .and_then(|v| v.checked_mul(s.gqa_group))
        .and_then(|v| v.checked_mul(s.n_splits))
        .and_then(|v| v.checked_mul(4))
        .ok_or_else(|| rule("exact_tail ml byte overflow"))?;
    let out_v_bytes = ml_bytes
        .checked_mul(s.head_dim)
        .ok_or_else(|| rule("exact_tail out_v byte overflow"))?;

    require_range(shared, "q", &call.q, q_bytes, RANGE_ALIGN)?;
    require_range(shared, "k_cache", &call.k_cache, kv_bytes, RANGE_ALIGN)?;
    require_range(shared, "v_cache", &call.v_cache, kv_bytes, RANGE_ALIGN)?;
    require_range(shared, "out_m", &call.out_m, ml_bytes, RANGE_ALIGN)?;
    require_range(shared, "out_l", &call.out_l, ml_bytes, RANGE_ALIGN)?;
    require_range(shared, "out_v", &call.out_v, out_v_bytes, RANGE_ALIGN)?;
    require_range(shared, "status", &call.status, 4, RANGE_ALIGN)?;

    let mut reads = vec![call.q, call.k_cache, call.v_cache];
    let has_sinks = if let (Some(sk), Some(sv)) = (call.sink_k, call.sink_v) {
        let sink_bytes = s
            .sink_exact
            .checked_mul(s.n_kv_head)
            .and_then(|v| v.checked_mul(s.head_dim))
            .and_then(|v| v.checked_mul(2))
            .ok_or_else(|| rule("exact_tail sink byte overflow"))?;
        require_range(shared, "sink_k", &sk, sink_bytes, RANGE_ALIGN)?;
        require_range(shared, "sink_v", &sv, sink_bytes, RANGE_ALIGN)?;
        reads.push(sk);
        reads.push(sv);
        1u32
    } else {
        0u32
    };
    let has_kv_len = if let Some(kl) = call.kv_len {
        require_range(shared, "kv_len", &kl, 4, RANGE_ALIGN)?;
        reads.push(kl);
        1u32
    } else {
        0u32
    };
    let writes = [call.out_m, call.out_l, call.out_v, call.status];
    check_rw_overlap(&writes, &reads)?;
    Ok((has_sinks, has_kv_len))
}

fn plan_exact_tail_call(
    shared: &Shared,
    call: &DerivedExactTailCall<'_>,
) -> Result<([Binding; 10], DerivedExactTailParams), EngError> {
    let s = call.shape;
    validate_exact_tail_shape(call)?;
    let (has_sinks, has_kv_len) = validate_exact_tail_ranges(shared, call)?;

    let sink_k_b = call.sink_k.unwrap_or(call.k_cache).binding();
    let sink_v_b = call.sink_v.unwrap_or(call.v_cache).binding();
    let kv_len_b = call.kv_len.unwrap_or(call.q).binding();
    Ok((
        [
            call.q.binding(),
            call.k_cache.binding(),
            call.v_cache.binding(),
            sink_k_b,
            sink_v_b,
            kv_len_b,
            call.out_m.binding(),
            call.out_l.binding(),
            call.out_v.binding(),
            call.status.binding(),
        ],
        DerivedExactTailParams {
            head_dim: to_u32(s.head_dim)?,
            gqa_group: to_u32(s.gqa_group)?,
            n_kv_head: to_u32(s.n_kv_head)?,
            cache_rows: to_u32(s.cache_rows)?,
            sink_exact: to_u32(s.sink_exact)?,
            sealed_rows: to_u32(s.sealed_rows)?,
            n_splits: to_u32(s.n_splits)?,
            ring_mode: u32::from(s.ring_mode),
            p0: s.p0,
            m_rows: to_u32(s.m_rows)?,
            has_sinks,
            has_kv_len,
            scale: s.scale,
            pad: 0,
        },
    ))
}

fn validate_merge_combine_drv(call: &DerivedK2v1MergeCombineCall<'_>) -> Result<u32, EngError> {
    let s = call.shape;
    if s.n_pages == 0 {
        if s.n_splits != 0 || call.drv_m.is_some() || call.drv_l.is_some() || call.drv_v.is_some() {
            return Err(rule(
                "n_pages == 0 requires n_splits == 0 and no drv buffers",
            ));
        }
        Ok(0u32)
    } else {
        if !(1..=MAX_SPLITS).contains(&s.n_splits)
            || call.drv_m.is_none()
            || call.drv_l.is_none()
            || call.drv_v.is_none()
        {
            return Err(rule("n_pages > 0 requires valid n_splits and drv buffers"));
        }
        Ok(1u32)
    }
}

fn validate_merge_combine_shape(call: &DerivedK2v1MergeCombineCall<'_>) -> Result<u32, EngError> {
    let s = call.shape;
    if !s.head_dim.is_multiple_of(MIN_HEAD_DIM)
        || !(MIN_HEAD_DIM..=MAX_HEAD_DIM).contains(&s.head_dim)
        || !(1..=MAX_GQA_GROUP).contains(&s.gqa_group)
        || !(1..=MAX_GRID_DIM).contains(&s.n_kv_head)
        || !(1..=MAX_GRID_DIM).contains(&s.m_rows)
        || s.m_rows.saturating_mul(s.n_kv_head) > MAX_GRID_DIM
        || !(1..=MAX_EXACT_SPLITS).contains(&s.exact_splits)
    {
        return Err(rule("invalid derived_k2v1_merge_combine shape"));
    }
    validate_merge_combine_drv(call)
}

fn validate_merge_combine_optional_ranges<'b>(
    shared: &Shared,
    call: &DerivedK2v1MergeCombineCall<'b>,
    reads: &mut Vec<DeviceRange<'b>>,
) -> Result<(u32, u32), EngError> {
    let s = call.shape;
    if let (Some(dm), Some(dl), Some(dv)) = (call.drv_m, call.drv_l, call.drv_v) {
        let drv_ml_bytes = s
            .m_rows
            .checked_mul(s.n_pages)
            .and_then(|v| v.checked_mul(s.n_kv_head))
            .and_then(|v| v.checked_mul(s.gqa_group))
            .and_then(|v| v.checked_mul(s.n_splits))
            .and_then(|v| v.checked_mul(4))
            .ok_or_else(|| rule("merge_combine drv_ml byte overflow"))?;
        let drv_v_bytes = drv_ml_bytes
            .checked_mul(s.head_dim)
            .ok_or_else(|| rule("merge_combine drv_v byte overflow"))?;
        require_range(shared, "drv_m", &dm, drv_ml_bytes, RANGE_ALIGN)?;
        require_range(shared, "drv_l", &dl, drv_ml_bytes, RANGE_ALIGN)?;
        require_range(shared, "drv_v", &dv, drv_v_bytes, RANGE_ALIGN)?;
        reads.push(dm);
        reads.push(dl);
        reads.push(dv);
    }
    let has_sinks = if let Some(sk) = call.sinks {
        let sk_bytes = s
            .n_kv_head
            .checked_mul(s.gqa_group)
            .and_then(|v| v.checked_mul(4))
            .ok_or_else(|| rule("merge_combine sinks byte overflow"))?;
        require_range(shared, "sinks", &sk, sk_bytes, RANGE_ALIGN)?;
        reads.push(sk);
        1u32
    } else {
        0u32
    };
    let has_proj = if let Some(pj) = call.proj {
        let need_ld = s
            .head_base
            .checked_add(
                s.n_kv_head
                    .checked_mul(s.gqa_group)
                    .ok_or_else(|| rule("proj heads overflow"))?,
            )
            .and_then(|v| v.checked_mul(2 * s.head_dim))
            .ok_or_else(|| rule("merge_combine proj ld overflow"))?;
        if s.ld < need_ld {
            return Err(rule("merge_combine proj ld below required head span"));
        }
        let pj_bytes = s
            .m_rows
            .checked_mul(s.ld)
            .and_then(|v| v.checked_mul(4))
            .ok_or_else(|| rule("merge_combine proj byte overflow"))?;
        require_range(shared, "proj", &pj, pj_bytes, RANGE_ALIGN)?;
        reads.push(pj);
        1u32
    } else {
        0u32
    };
    Ok((has_sinks, has_proj))
}

fn plan_merge_combine_call(
    shared: &Shared,
    call: &DerivedK2v1MergeCombineCall<'_>,
) -> Result<([Binding; 10], DerivedK2v1MergeCombineParams), EngError> {
    let s = call.shape;
    let has_drv = validate_merge_combine_shape(call)?;
    let ex_ml_bytes = s
        .m_rows
        .checked_mul(s.n_kv_head)
        .and_then(|v| v.checked_mul(s.gqa_group))
        .and_then(|v| v.checked_mul(s.exact_splits))
        .and_then(|v| v.checked_mul(4))
        .ok_or_else(|| rule("merge_combine ex_ml byte overflow"))?;
    let ex_v_bytes = ex_ml_bytes
        .checked_mul(s.head_dim)
        .ok_or_else(|| rule("merge_combine ex_v byte overflow"))?;
    let out_bytes = s
        .m_rows
        .checked_mul(s.n_kv_head)
        .and_then(|v| v.checked_mul(s.gqa_group))
        .and_then(|v| v.checked_mul(s.head_dim))
        .and_then(|v| v.checked_mul(4))
        .ok_or_else(|| rule("merge_combine out byte overflow"))?;

    require_range(shared, "ex_m", &call.ex_m, ex_ml_bytes, RANGE_ALIGN)?;
    require_range(shared, "ex_l", &call.ex_l, ex_ml_bytes, RANGE_ALIGN)?;
    require_range(shared, "ex_v", &call.ex_v, ex_v_bytes, RANGE_ALIGN)?;
    require_range(shared, "out", &call.out, out_bytes, RANGE_ALIGN)?;
    require_range(shared, "status", &call.status, 4, RANGE_ALIGN)?;

    let mut reads = vec![call.ex_m, call.ex_l, call.ex_v];
    let (has_sinks, has_proj) = validate_merge_combine_optional_ranges(shared, call, &mut reads)?;
    let writes = [call.out, call.status];
    check_rw_overlap(&writes, &reads)?;

    Ok((
        [
            call.drv_m.unwrap_or(call.ex_m).binding(),
            call.drv_l.unwrap_or(call.ex_l).binding(),
            call.drv_v.unwrap_or(call.ex_v).binding(),
            call.ex_m.binding(),
            call.ex_l.binding(),
            call.ex_v.binding(),
            call.sinks.unwrap_or(call.ex_m).binding(),
            call.proj.unwrap_or(call.ex_m).binding(),
            call.out.binding(),
            call.status.binding(),
        ],
        DerivedK2v1MergeCombineParams {
            head_dim: to_u32(s.head_dim)?,
            gqa_group: to_u32(s.gqa_group)?,
            n_pages: to_u32(s.n_pages)?,
            n_splits: to_u32(s.n_splits)?,
            exact_splits: to_u32(s.exact_splits)?,
            head_base: to_u32(s.head_base)?,
            ld: to_u32(s.ld)?,
            n_kv_head: to_u32(s.n_kv_head)?,
            m_rows: to_u32(s.m_rows)?,
            has_drv,
            has_sinks,
            has_proj,
        },
    ))
}

fn plan_merge_call(
    shared: &Shared,
    call: &DerivedK2v1MergeCall<'_>,
) -> Result<([Binding; 5], DerivedK2v1MergeParams), EngError> {
    let s = call.shape;
    if !s.head_dim.is_multiple_of(MIN_HEAD_DIM)
        || !(MIN_HEAD_DIM..=MAX_HEAD_DIM).contains(&s.head_dim)
        || !(1..=MAX_GQA_GROUP).contains(&s.gqa_group)
        || s.n_pages == 0
        || s.n_splits == 0
        || s.sink_logit.is_nan()
        || s.sink_logit == f32::INFINITY
    {
        return Err(rule("invalid derived_k2v1_merge shape"));
    }
    let total_parts = s
        .n_pages
        .checked_mul(s.n_splits)
        .ok_or_else(|| rule("merge part count overflow"))?;
    let _ = to_u32(total_parts)?;
    let _ = to_u32(
        total_parts
            .checked_mul(s.gqa_group)
            .ok_or_else(|| rule("merge index overflow"))?,
    )?;
    let m_bytes = total_parts
        .checked_mul(s.gqa_group)
        .and_then(|v| v.checked_mul(4))
        .ok_or_else(|| rule("merge in_m span overflow"))?;
    let v_bytes = m_bytes
        .checked_mul(s.head_dim)
        .ok_or_else(|| rule("merge in_v span overflow"))?;
    let out_bytes = s
        .gqa_group
        .checked_mul(s.head_dim)
        .and_then(|v| v.checked_mul(4))
        .ok_or_else(|| rule("merge out span overflow"))?;

    require_range(shared, "in_m", &call.in_m, m_bytes, RANGE_ALIGN)?;
    require_range(shared, "in_l", &call.in_l, m_bytes, RANGE_ALIGN)?;
    require_range(shared, "in_v", &call.in_v, v_bytes, RANGE_ALIGN)?;
    require_range(shared, "out", &call.out, out_bytes, RANGE_ALIGN)?;
    require_range(shared, "status", &call.status, 4, RANGE_ALIGN)?;

    let writes = [call.out, call.status];
    let reads = [call.in_m, call.in_l, call.in_v];
    check_rw_overlap(&writes, &reads)?;
    Ok((
        [
            call.in_m.binding(),
            call.in_l.binding(),
            call.in_v.binding(),
            call.out.binding(),
            call.status.binding(),
        ],
        DerivedK2v1MergeParams {
            head_dim: to_u32(s.head_dim)?,
            gqa_group: to_u32(s.gqa_group)?,
            n_pages: to_u32(s.n_pages)?,
            n_splits: to_u32(s.n_splits)?,
            sink_logit: s.sink_logit,
        },
    ))
}

fn plan_gqa_call(
    shared: &Shared,
    call: &DerivedK2v1GqaCall<'_>,
    n_pages: usize,
    n_kv_head: usize,
    table_shared: bool,
) -> Result<([Binding; 11], DerivedK2v1GqaParams), EngError> {
    plan_gqa_call_inner(shared, call, n_pages, n_kv_head, 1, table_shared, false)
}

fn validate_gqa_tile_dims(s: DerivedK2v1GqaShape) -> Result<(), EngError> {
    if !s.head_dim.is_multiple_of(MIN_HEAD_DIM)
        || !(MIN_HEAD_DIM..=MAX_HEAD_DIM).contains(&s.head_dim)
        || s.rows == 0
        || s.k_row_words == 0
        || s.v_row_words < 2
        || !(1..=MAX_SPLITS.min(s.rows)).contains(&s.n_splits)
        || !(1..=MAX_GQA_GROUP).contains(&s.gqa_group)
        || !s.scale.is_finite()
        || s.scale <= 0.0
    {
        return Err(rule("invalid derived_k2v1_attn_gqa shape"));
    }
    Ok(())
}

fn validate_gqa_grid_bounds(
    n_pages: usize,
    n_kv_head: usize,
    m_rows: usize,
    page_heads: usize,
    table_shared: bool,
    accum_pages: bool,
) -> Result<(), EngError> {
    if n_pages == 0
        || n_pages > MAX_GRID_DIM
        || n_kv_head == 0
        || n_kv_head > MAX_GRID_DIM
        || m_rows == 0
        || m_rows > MAX_GRID_DIM
        || (!accum_pages && page_heads > MAX_GRID_DIM)
        || (accum_pages && table_shared)
    {
        return Err(rule("invalid derived_k2v1_attn_gqa shape"));
    }
    Ok(())
}

fn validate_gqa_shape(
    s: DerivedK2v1GqaShape,
    n_pages: usize,
    n_kv_head: usize,
    m_rows: usize,
    table_shared: bool,
    accum_pages: bool,
) -> Result<(usize, usize, usize), EngError> {
    let page_heads = n_pages
        .checked_mul(n_kv_head)
        .ok_or_else(|| rule("page_heads overflow"))?;
    let out_slots = if accum_pages {
        m_rows
            .checked_mul(n_kv_head)
            .ok_or_else(|| rule("m_rows * n_kv_head overflow"))?
    } else {
        page_heads
    };
    validate_gqa_tile_dims(s)?;
    validate_gqa_grid_bounds(
        n_pages,
        n_kv_head,
        m_rows,
        page_heads,
        table_shared,
        accum_pages,
    )?;
    let total_parts = out_slots
        .checked_mul(s.n_splits)
        .ok_or_else(|| rule("part count overflow"))?;
    let _ = to_u32(total_parts)?;
    let _ = to_u32(
        total_parts
            .checked_mul(s.gqa_group)
            .ok_or_else(|| rule("split index overflow"))?,
    )?;
    let tbl_pages = if table_shared { n_kv_head } else { page_heads };
    Ok((page_heads, tbl_pages, total_parts))
}

fn validate_gqa_ranges(
    shared: &Shared,
    call: &DerivedK2v1GqaCall<'_>,
    n_kv_head: usize,
    m_rows: usize,
    page_heads: usize,
    tbl_pages: usize,
    total_parts: usize,
) -> Result<(), EngError> {
    let s = call.shape;
    let q_bytes = m_rows
        .checked_mul(n_kv_head)
        .and_then(|v| v.checked_mul(s.gqa_group))
        .and_then(|v| v.checked_mul(s.head_dim))
        .and_then(|v| v.checked_mul(4))
        .ok_or_else(|| rule("q span overflow"))?;
    let kp_bytes = s
        .rows
        .checked_mul(s.k_row_words)
        .and_then(|v| v.checked_mul(4))
        .and_then(|v| v.checked_mul(page_heads))
        .ok_or_else(|| rule("k_packed span overflow"))?;
    let vp_bytes = s
        .rows
        .checked_mul(s.v_row_words)
        .and_then(|v| v.checked_mul(4))
        .and_then(|v| v.checked_mul(page_heads))
        .ok_or_else(|| rule("v_packed span overflow"))?;
    let inv_bytes = (s.head_dim * s.head_dim)
        .checked_mul(tbl_pages)
        .ok_or_else(|| rule("inv8 span overflow"))?;
    let aux_bytes = (3 * s.head_dim * 4)
        .checked_mul(tbl_pages)
        .ok_or_else(|| rule("aux span overflow"))?;
    let sp_bytes = total_parts
        .checked_mul(s.gqa_group)
        .and_then(|v| v.checked_mul(4))
        .ok_or_else(|| rule("split span overflow"))?;
    let out_v_bytes = sp_bytes
        .checked_mul(s.head_dim)
        .ok_or_else(|| rule("out_v span overflow"))?;

    require_range(shared, "q", &call.q, q_bytes, RANGE_ALIGN)?;
    require_range(shared, "k_packed", &call.k_packed, kp_bytes, RANGE_ALIGN)?;
    require_range(shared, "k_inv8", &call.k_inv8, inv_bytes, RANGE_ALIGN)?;
    require_range(shared, "k_aux", &call.k_aux, aux_bytes, RANGE_ALIGN)?;
    require_range(shared, "v_packed", &call.v_packed, vp_bytes, RANGE_ALIGN)?;
    require_range(shared, "v_inv8", &call.v_inv8, inv_bytes, RANGE_ALIGN)?;
    require_range(shared, "v_aux", &call.v_aux, aux_bytes, RANGE_ALIGN)?;
    require_range(shared, "out_m", &call.out_m, sp_bytes, RANGE_ALIGN)?;
    require_range(shared, "out_l", &call.out_l, sp_bytes, RANGE_ALIGN)?;
    require_range(shared, "out_v", &call.out_v, out_v_bytes, RANGE_ALIGN)?;
    require_range(shared, "status", &call.status, 4, RANGE_ALIGN)?;

    let writes = [call.out_m, call.out_l, call.out_v, call.status];
    let reads = [
        call.q,
        call.k_packed,
        call.k_inv8,
        call.k_aux,
        call.v_packed,
        call.v_inv8,
        call.v_aux,
    ];
    check_rw_overlap(&writes, &reads)
}

fn plan_gqa_call_inner(
    shared: &Shared,
    call: &DerivedK2v1GqaCall<'_>,
    n_pages: usize,
    n_kv_head: usize,
    m_rows: usize,
    table_shared: bool,
    accum_pages: bool,
) -> Result<([Binding; 11], DerivedK2v1GqaParams), EngError> {
    let s = call.shape;
    let (page_heads, tbl_pages, total_parts) =
        validate_gqa_shape(s, n_pages, n_kv_head, m_rows, table_shared, accum_pages)?;
    validate_gqa_ranges(
        shared,
        call,
        n_kv_head,
        m_rows,
        page_heads,
        tbl_pages,
        total_parts,
    )?;

    Ok((
        [
            call.q.binding(),
            call.k_packed.binding(),
            call.k_inv8.binding(),
            call.k_aux.binding(),
            call.v_packed.binding(),
            call.v_inv8.binding(),
            call.v_aux.binding(),
            call.out_m.binding(),
            call.out_l.binding(),
            call.out_v.binding(),
            call.status.binding(),
        ],
        DerivedK2v1GqaParams {
            head_dim: to_u32(s.head_dim)?,
            rows: to_u32(s.rows)?,
            k_row_words: to_u32(s.k_row_words)?,
            v_row_words: to_u32(s.v_row_words)?,
            n_splits: to_u32(s.n_splits)?,
            gqa_group: to_u32(s.gqa_group)?,
            n_pages: to_u32(n_pages)?,
            table_shared: u32::from(table_shared),
            scale: s.scale,
            n_kv_head: to_u32(n_kv_head)?,
            m_rows: to_u32(m_rows)?,
        },
    ))
}

fn plan_call(shared: &Shared, call: &DerivedK2v1Call<'_>) -> Result<Plan, EngError> {
    let s = call.shape;
    if !s.head_dim.is_multiple_of(MIN_HEAD_DIM)
        || !(MIN_HEAD_DIM..=MAX_HEAD_DIM).contains(&s.head_dim)
        || s.rows == 0
        || s.k_row_words == 0
        || s.v_row_words < 2
        || !(1..=MAX_SPLITS.min(s.rows)).contains(&s.n_splits)
        || !s.scale.is_finite()
        || s.scale <= 0.0
    {
        return Err(rule("invalid derived_k2v1_attn shape"));
    }
    let q_bytes = s.head_dim * 4;
    let kp_bytes = s
        .rows
        .checked_mul(s.k_row_words)
        .and_then(|v| v.checked_mul(4))
        .ok_or_else(|| rule("k_packed span overflow"))?;
    let vp_bytes = s
        .rows
        .checked_mul(s.v_row_words)
        .and_then(|v| v.checked_mul(4))
        .ok_or_else(|| rule("v_packed span overflow"))?;
    let inv_bytes = s.head_dim * s.head_dim;
    let aux_bytes = 3 * s.head_dim * 4;
    let sp_bytes = s.n_splits * 4;
    let out_v_bytes = s.n_splits * s.head_dim * 4;

    require_range(shared, "q", &call.q, q_bytes, RANGE_ALIGN)?;
    require_range(shared, "k_packed", &call.k_packed, kp_bytes, RANGE_ALIGN)?;
    require_range(shared, "k_inv8", &call.k_inv8, inv_bytes, RANGE_ALIGN)?;
    require_range(shared, "k_aux", &call.k_aux, aux_bytes, RANGE_ALIGN)?;
    require_range(shared, "v_packed", &call.v_packed, vp_bytes, RANGE_ALIGN)?;
    require_range(shared, "v_inv8", &call.v_inv8, inv_bytes, RANGE_ALIGN)?;
    require_range(shared, "v_aux", &call.v_aux, aux_bytes, RANGE_ALIGN)?;
    require_range(shared, "out_m", &call.out_m, sp_bytes, RANGE_ALIGN)?;
    require_range(shared, "out_l", &call.out_l, sp_bytes, RANGE_ALIGN)?;
    require_range(shared, "out_v", &call.out_v, out_v_bytes, RANGE_ALIGN)?;
    require_range(shared, "status", &call.status, 4, RANGE_ALIGN)?;

    let writes = [call.out_m, call.out_l, call.out_v, call.status];
    let reads = [
        call.q,
        call.k_packed,
        call.k_inv8,
        call.k_aux,
        call.v_packed,
        call.v_inv8,
        call.v_aux,
    ];
    check_rw_overlap(&writes, &reads)?;

    Ok(Plan {
        bindings: [
            call.q.binding(),
            call.k_packed.binding(),
            call.k_inv8.binding(),
            call.k_aux.binding(),
            call.v_packed.binding(),
            call.v_inv8.binding(),
            call.v_aux.binding(),
            call.out_m.binding(),
            call.out_l.binding(),
            call.out_v.binding(),
            call.status.binding(),
        ],
        params: DerivedK2v1Params {
            head_dim: to_u32(s.head_dim)?,
            rows: to_u32(s.rows)?,
            k_row_words: to_u32(s.k_row_words)?,
            v_row_words: to_u32(s.v_row_words)?,
            n_splits: to_u32(s.n_splits)?,
            scale: s.scale,
        },
    })
}
