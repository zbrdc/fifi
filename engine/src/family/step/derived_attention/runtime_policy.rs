//! Backend-neutral policy helpers for production `FIFI_KVQ_DERIVED_STATE` runtimes across CUDA
//! and Metal.
//!
//! Shared between `derived_attention::cuda_runtime` and `derived_attention::metal_runtime` so
//! codec defaults, geometry eligibility, ring sizing, split heuristics, and packed word budgets
//! stay single-sourced across every `LoopStep` and `MetalStepRunner` family.

#![cfg_attr(
    not(any(test, feature = "native-cuda", feature = "native-metal")),
    expect(
        dead_code,
        reason = "only consumed by native-cuda and native-metal runtimes"
    )
)]

use crate::family::step::derived_state::CodecConfig;

/// Regularization factor scaled by mean diagonal of causal `Q^T Q` so Cholesky stays SPD.
pub(crate) const QCOV_REG_EPS: f32 = 1e-4;

/// Default derived-page codec selected from cross-family `w5`/`w11` Pareto receipts (`K4V4`).
pub(crate) const DEFAULT_CODEC: CodecConfig = CodecConfig {
    chunk_rows: 8192,
    key_bits: 4,
    value_bits: 4,
};

/// Default exact sink prefix rows retained verbatim beside derived pages.
pub(crate) const DEFAULT_SINK_EXACT: usize = 4;

/// Default query-tile group width (`kTileG = 4`).
pub(crate) const DEFAULT_TILE_G: usize = 4;

/// Upper bound on query rows sampled per prefill chunk for causal `Q^T Q` accumulation.
pub(crate) const MAX_Q_SAMPLES_PER_CHUNK: usize = 256;

/// Deterministic packed code words per row from target average bits (matches
/// `kvq_codec::alloc_bits`).
pub(crate) fn expected_code_words(avg_bits: u8, hd: usize) -> usize {
    ((f64::from(avg_bits) * hd as f64).round_ties_even() as usize)
        .clamp(0, hd.saturating_mul(8))
        .div_ceil(32)
        .max(1)
}

/// True when the geometry is supported by the native CUDA and Metal derived kernels
/// (`gqa in 1..=16`, `head_dim` a multiple of `32` in `32..=256`).
pub(crate) fn eligible_geometry(hq: usize, hkv: usize, hd: usize) -> bool {
    hkv > 0
        && hq.is_multiple_of(hkv)
        && (1..=16).contains(&(hq / hkv))
        && hd.is_multiple_of(32)
        && (32..=256).contains(&hd)
}

/// Physical FP16 ring capacity holding the exact sink prefix, one full unsealed derived chunk,
/// and one worst-case prefill chunk (minimum `16` rows for decode/short chunks).
pub(crate) fn ring_rows_for_prefill(prefill_rows: usize) -> usize {
    DEFAULT_SINK_EXACT
        .saturating_add(DEFAULT_CODEC.chunk_rows)
        .saturating_add(prefill_rows.max(16))
}

/// Tight upper bound on partial slots across every `1..=cap` page count for `auto_splits`,
/// preventing spurious `out_m/l/v` reallocations from split-count ceiling rounding.
pub(crate) fn tight_part_cap(unit_count: usize, cap: usize, gqa: usize, tile_g: usize) -> usize {
    let target_groups = unit_count.max(1).saturating_mul(2);
    let g_tiles = gqa.div_ceil(tile_g.max(1)).max(1);
    target_groups
        .div_ceil(g_tiles)
        .saturating_add(cap)
        .saturating_mul(gqa)
}

/// Hardware-aware split selector targeting `2` groups per SM/core cluster.
pub(crate) fn auto_splits(
    unit_count: usize,
    n_pages: usize,
    gqa: usize,
    rows_per_page: usize,
    tile_g: usize,
    max_splits: usize,
) -> usize {
    let target_groups = unit_count.max(1).saturating_mul(2);
    let g_tiles = gqa.div_ceil(tile_g.max(1)).max(1);
    let denom = n_pages.saturating_mul(g_tiles).max(1);
    target_groups
        .div_ceil(denom)
        .clamp(1, max_splits.max(1).min(rows_per_page.max(1)))
}

/// Batched split selector matching `grid.z = n_pages * hkv`.
pub(crate) fn auto_splits_batched(
    unit_count: usize,
    n_pages: usize,
    hkv: usize,
    gqa: usize,
    rows_per_page: usize,
    tile_g: usize,
    max_splits: usize,
) -> usize {
    auto_splits(
        unit_count,
        n_pages.saturating_mul(hkv),
        gqa,
        rows_per_page,
        tile_g,
        max_splits,
    )
}

/// Tight upper bound on partial slots for batched `grid.z = n_pages * hkv`.
pub(crate) fn tight_part_cap_batched(
    unit_count: usize,
    cap: usize,
    hkv: usize,
    gqa: usize,
    tile_g: usize,
) -> usize {
    tight_part_cap(unit_count, cap.saturating_mul(hkv), gqa, tile_g)
}

/// Hardware-aware split selector for exact `sink + tail` across all `n_kv_head` KV heads.
pub(crate) fn auto_exact_splits(
    unit_count: usize,
    n_kv_head: usize,
    max_exact_splits: usize,
) -> usize {
    let target_groups = unit_count.max(1).saturating_mul(2);
    target_groups
        .div_ceil(n_kv_head.max(1))
        .clamp(1, max_exact_splits.max(1))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct DerivedRuntimeConfig {
    pub(crate) chunk_rows: usize,
    pub(crate) key_bits: u8,
    pub(crate) value_bits: u8,
    pub(crate) sink_exact: usize,
    pub(crate) tile_g: usize,
    pub(crate) quota_bytes: usize,
    pub(crate) ring_mode: bool,
}

impl DerivedRuntimeConfig {
    pub(crate) fn default_k4v4_qcov(quota_bytes: usize) -> Self {
        Self {
            chunk_rows: DEFAULT_CODEC.chunk_rows,
            key_bits: DEFAULT_CODEC.key_bits,
            value_bits: DEFAULT_CODEC.value_bits,
            sink_exact: DEFAULT_SINK_EXACT,
            tile_g: DEFAULT_TILE_G,
            quota_bytes,
            ring_mode: false,
        }
    }

    pub(crate) fn with_ring_mode(mut self, ring_mode: bool) -> Self {
        self.ring_mode = ring_mode;
        self
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn policy_helpers_cover_geometry_splits_and_word_budgets() {
        const {
            assert!(QCOV_REG_EPS > 0.0);
        }
        assert_eq!(MAX_Q_SAMPLES_PER_CHUNK, 256);
        assert!(eligible_geometry(32, 8, 128));
        assert!(eligible_geometry(16, 1, 256));
        assert!(!eligible_geometry(17, 1, 128));
        assert!(!eligible_geometry(32, 8, 96 - 1));
        assert!(!eligible_geometry(0, 0, 128));

        assert_eq!(expected_code_words(4, 128), 16);
        assert_eq!(expected_code_words(4, 256), 32);
        assert_eq!(expected_code_words(2, 256), 16);
        assert_eq!(expected_code_words(1, 256), 8);
        assert_eq!(expected_code_words(0, 128), 1);

        assert_eq!(ring_rows_for_prefill(1), 8212);
        assert_eq!(ring_rows_for_prefill(512), 8708);

        assert_eq!(auto_splits(82, 1, 4, 8192, 4, 256), 164);
        assert_eq!(auto_splits(82, 1, 4, 8192, 4, 0), 1);
        assert_eq!(auto_splits_batched(82, 1, 8, 4, 8192, 4, 256), 21);
        assert_eq!(auto_exact_splits(82, 8, 64), 21);
        assert!(
            tight_part_cap_batched(82, 4, 8, 4, 4)
                >= auto_splits_batched(82, 4, 8, 4, 8192, 4, 256) * 4 * 8 * 4
        );

        let cfg = DerivedRuntimeConfig::default_k4v4_qcov(1 << 20).with_ring_mode(true);
        assert_eq!(cfg.chunk_rows, 8192);
        assert_eq!(cfg.key_bits, 4);
        assert_eq!(cfg.value_bits, 4);
        assert_eq!(cfg.sink_exact, 4);
        assert!(cfg.ring_mode);
    }
}
