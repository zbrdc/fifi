//! The routed expert projections of a chunk as grouped products.
//!
//! A router picks `used` of `experts` stacked weight matrices for every token row. Above a few
//! rows the projections through the picked experts run grouped by expert: every expert's
//! weights are read once for all the rows that picked it, and the products land at the slot
//! rows (`used` per token) a per-token launch writes. [`Picks::ids`] regroups the router ids of
//! a chunk, [`token_rows`] and [`slot_rows`] describe the input of a product, and [`grouped`]
//! runs one stack.

use super::rows::StepIo;
use crate::EngError;
use crate::kernels::cuda::prefill::gemm_q::{
    GemmQBuildIdsCall, GemmQIds, GemmQIdsShape, expert_bounds_ints, ids_dst_ints,
};
use crate::kernels::cuda::prefill::grouped::{
    Q8Cursor, RoutedQuant, RoutedX, routed_gemm, routed_serves,
};
use crate::kernels::cuda::{DeviceBuffer, DeviceRange};

/// The router picks of a model and the scratch their regrouping works in.
pub(crate) struct Picks<'a> {
    pub(crate) experts: usize,
    pub(crate) used: usize,
    /// The router ids, i32 `[rows][used]`.
    pub(crate) ids: &'a DeviceBuffer,
    pub(crate) ids_g: &'a DeviceBuffer,
    pub(crate) ids_src1: &'a DeviceBuffer,
    pub(crate) ids_dst: &'a DeviceBuffer,
    pub(crate) expert_bounds: &'a DeviceBuffer,
}

impl<'a> Picks<'a> {
    /// The ints `ids_dst` holds for a chunk of `rows` token rows.
    pub(crate) fn dst_ints(used: usize, rows: usize) -> Result<usize, EngError> {
        rows.checked_mul(used)
            .map(ids_dst_ints)
            .ok_or_else(|| EngError::BadRequest("ids_dst capacity overflows".to_owned()))
    }

    /// The id tables of `n` token rows, regrouped by expert.
    #[allow(dead_code)]
    pub(crate) fn ids(&self, io: &StepIo<'_>, n: usize) -> Result<GemmQIds<'a>, EngError> {
        self.ids_with_weights(io, n, None)
    }

    /// The id tables of `n` token rows, regrouped by expert; when `weights` is `Some`, slots with
    /// zero weight are excluded as inactive dummy routes before range/duplicate checks and
    /// expert-bounds compaction.
    pub(crate) fn ids_with_weights(
        &self,
        io: &StepIo<'_>,
        n: usize,
        weights: Option<&'a DeviceBuffer>,
    ) -> Result<GemmQIds<'a>, EngError> {
        let picks = n * self.used * 4;
        io.ctx.gemm_q_build_ids_weighted(
            io.stream,
            GemmQBuildIdsCall {
                shape: GemmQIdsShape {
                    n_experts: self.experts,
                    m: n,
                    top_k: self.used,
                },
                ids: self.ids.range(0, picks)?,
                ids_g: self.ids_g.range(0, picks)?,
                ids_src1: self.ids_src1.range(0, picks)?,
                ids_dst: self.ids_dst.range(0, Self::dst_ints(self.used, n)? * 4)?,
                expert_bounds: self
                    .expert_bounds
                    .range(0, expert_bounds_ints(self.experts)? * 4)?,
                status: None,
            },
            weights.map(|w| w.range(0, picks)).transpose()?,
        )
    }
}

/// Whether the expert stack `name` runs as a grouped product.
pub(crate) fn serves(io: &StepIo<'_>, name: &str) -> bool {
    io.native(name).is_ok_and(routed_serves)
}

/// The input of a product every picked expert of a token reads: the f32 token `rows` of `k`
/// values, and `q8` as the scratch of their quantized columns.
pub(crate) fn token_rows<'a, 'q>(
    ids: &'q GemmQIds<'q>,
    rows: DeviceRange<'a>,
    k: usize,
    q8: DeviceRange<'a>,
) -> RoutedX<'a, 'q> {
    input(ids, rows, k, q8, false)
}

/// The input of a product that reads one row per pick: the f32 slot `rows` of `k` values.
pub(crate) fn slot_rows<'a, 'q>(
    ids: &'q GemmQIds<'q>,
    rows: DeviceRange<'a>,
    k: usize,
    q8: DeviceRange<'a>,
) -> RoutedX<'a, 'q> {
    input(ids, rows, k, q8, true)
}

fn input<'a, 'q>(
    ids: &'q GemmQIds<'q>,
    rows: DeviceRange<'a>,
    k: usize,
    q8: DeviceRange<'a>,
    per_slot: bool,
) -> RoutedX<'a, 'q> {
    RoutedX {
        q8,
        rows,
        row_stride: k,
        per_slot,
        quant: RoutedQuant {
            ids,
            cursor: Q8Cursor::default(),
        },
    }
}

/// One grouped product of the expert stack `name` over the picks `ids`: the slot rows land in
/// `dst` at stride `ld`.
pub(crate) fn grouped(
    io: &StepIo<'_>,
    name: &str,
    ids: &GemmQIds<'_>,
    x: &RoutedX<'_, '_>,
    ld: usize,
    dst: DeviceRange<'_>,
) -> Result<(), EngError> {
    routed_gemm(io.ctx, io.stream, io.native(name)?, ids, x, ld, dst)
}
