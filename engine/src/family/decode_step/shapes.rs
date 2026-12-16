//! MoE SwiGLU and combine kernel launch shapes derived purely from [`MoeDims`].

use crate::family::decode_step::launch::MoeDims;
use crate::kernels::cuda::prefill::swiglu_rows::SwigluRowsShape;
use crate::kernels::cuda::resident::moe_combine::CombineShape;

/// SwiGLU shape for routed experts: `m * top_k` rows with interleaved `[gate | up]` storage.
pub(in crate::family) fn routed_swiglu(m: usize, dims: &MoeDims) -> SwigluRowsShape {
    SwigluRowsShape {
        rows: m * dims.top_k,
        n_ff: dims.inter,
        up_off: dims.inter,
        ld_in: 2 * dims.inter,
        ld_out: dims.inter,
    }
}

/// Output combine kernel shape across `top_k` routed picks and optional shared term.
pub(in crate::family) fn chunk_combine_shape(dims: &MoeDims, m: usize) -> CombineShape {
    CombineShape {
        m,
        n: dims.hidden,
        top_k: dims.top_k,
        ld_down: dims.hidden,
    }
}

/// SwiGLU shape for the shared expert.
pub(in crate::family) fn shared_swiglu(m: usize, dims: &MoeDims) -> SwigluRowsShape {
    SwigluRowsShape {
        rows: m,
        n_ff: dims.shared_inter,
        up_off: dims.shared_inter,
        ld_in: 2 * dims.shared_inter,
        ld_out: dims.shared_inter,
    }
}
