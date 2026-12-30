//! Raw FFI to the prefill kernel entries of `native/prefill/<n>.cu`. This file is a child module of
//! `native.rs`, with one child per kernel declared by one line at the end. The recipe of a kernel
//! is in the doc of [`crate::kernels::cuda::resident`]. The prefill tree follows that recipe.
//!
//! Safety invariants every child of this module relies on (the resident list, restated):
//! - Each launch entry runs only through `CudaContext::launch_on`, on the thread owning the
//!   context, under the process dispatch guard. It only enqueues and never synchronizes.
//! - Every range is a `RawRange` proved inside its live allocation. Each child proves sizes,
//!   alignment, and disjointness again before the call (the one overlap rule,
//!   `super::resident::Span`). The C entry repeats its checks on the addresses.
//! - A device allocation outlives the queued work because `inference_cuda_free` synchronizes the
//!   device before `cudaFree`.
//! - No raw pointer and no unsafe function leaves this tree. The `extern` declarations, the
//!   `repr(C)` mirrors, and every raw pointer stay private to the child that owns them.
//!
//! This parent holds one shared item: the prefill status mask child kernels OR into the word. The
//! rest is the imports its children share. It still carries no module staging attribute, unlike its
//! children, which each carry their own. The mask's own `dead_code` expectation is the only one
//! here. The non-test builds fulfil it while the tree is staged.

use std::ffi::c_int;

use super::resident::{RawRange, RawStream, Span};
use super::{DeviceFailure, STAGE_NONE, checked, invalid_argument};

/// The kernels' mirror of `INFERENCE_CUDA_PREFILL_STATUS_BOUND_VIOLATION` in `prefill/status.h`:
/// mask 8 (0x8) of the prefill status word, a prefill chunk fault. `family/graph_state/book.rs`
/// `status_error` maps this mask to Backend `"prefill_chunk"`. One const lives here, and every user
/// imports this one.
#[cfg_attr(
    not(test),
    expect(
        dead_code,
        reason = "the tests read it today; the prefill driver will too"
    )
)]
pub(crate) const PREFILL_STATUS_BOUND_VIOLATION: c_int = 0x8;

pub(in crate::kernels::cuda) mod attn_full_rows;
pub(in crate::kernels::cuda) mod attn_prefill;
pub(in crate::kernels::cuda) mod attn_prep_chunk;
pub(in crate::kernels::cuda) mod flint_qk;
pub(in crate::kernels::cuda) mod gdn_scan_seq;
pub(in crate::kernels::cuda) mod gemm_dq;
pub(in crate::kernels::cuda) mod gemm_q;
pub(in crate::kernels::cuda) mod kv8_dequant;
pub(in crate::kernels::cuda) mod row_ops;
pub(in crate::kernels::cuda) mod swiglu_rows;
