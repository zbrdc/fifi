//! Grouped (per-expert) prefill GEMM support: shared weight descriptor, the in-house grouped
//! dequantizing GEMM (`dq`), sparse row selection (`dq_rows`), and the routed-expert dispatcher
//! (`routed`). The dispatcher selects `gemm_q_mmid` on Ampere+ (`k % 256 == 0`) and `gemm_dq_mmid`
//! otherwise (pre-Ampere, off-grid `k`, or dequantizing-only quant types).

pub(crate) mod dq;
pub(crate) mod dq_rows;
pub(crate) mod routed;

pub(crate) use dq::{DqMmidCall, SparseDqCall, grouped_dq_serves};
pub(crate) use dq_rows::GroupedDqRows;
pub(crate) use routed::{
    Q8Cursor, RoutedGroupedCall, RoutedQuant, RoutedX, routed_gemm, routed_gemm_grouped,
    routed_gemm_q_stride, routed_serves, routed_uses_gemm_q,
};

use crate::EngError;
use crate::kernels::cuda::context::DeviceRange;
use crate::kernels::cuda::prefill::gemm_q::GemmQType;

/// One expert weight stack for grouped prefill: `base` holds `n_experts` matrices of `n` rows by
/// `k` values, each `stride_bytes` apart.
#[derive(Clone, Copy)]
pub(crate) struct GroupedWeight<'b, T = GemmQType> {
    pub(crate) base: DeviceRange<'b>,
    pub(crate) ty: T,
    pub(crate) k: usize,
    pub(crate) n: usize,
    pub(crate) stride_bytes: usize,
}

fn rule(tag: &str, detail: &str) -> EngError {
    EngError::BadRequest(format!("grouped_gemm: {tag}: {detail}"))
}
