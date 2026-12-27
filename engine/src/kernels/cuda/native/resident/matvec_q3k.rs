//! Raw FFI to `inference_cuda_matvec_q3k_launch` of `native/resident/matvec_q3k.cu` (declared in
//! `native/resident/matvec_q3k.h`). Child of `native::resident`, so it inherits the
//! `allow(unsafe_code)` of `native.rs`.
//!
//! Safety invariants this module relies on (mirrors `matvec_q5k`):
//! - A device range is proved in bounds by `RawRange::new` before it gets here. This module proves,
//!   again and on the sizes of the call, that `w` holds `rows` rows of `k/256` native Q3_K blocks
//!   (110 bytes each). It also proves, on the call's sizes, that `x_q8` holds the padded blocks of
//!   `ncols` rows and that `y` holds `ncols * rows` floats. This module also proves that every
//!   range is 4-byte aligned. It also proves that `y`, which the kernel writes, shares no byte with
//!   `w` or `x_q8`. The C entry repeats the checks on the addresses.
//! - The launch entry only queues work on the stream it is given. A fault in the kernel surfaces at
//!   the next synchronize.
//! - The allocations stay valid until the queued launch finishes because `inference_cuda_free`
//!   synchronizes the whole device before `cudaFree`.
//! - No raw pointer and no unsafe function leaves this module.

use std::ffi::{c_int, c_void};
use std::mem::offset_of;

use super::{
    DeviceFailure, MatvecShapeRules, RawRange, RawStream, STAGE_NONE, check_matvec_shape, checked,
    invalid_argument,
};

/// The Q3_K block: 256 values, 110 bytes on disk (32 hmask bytes, 64 qs bytes, 12 packed
/// 6-bit scale bytes, an f16 super scale). `weights/gguf_dequant.rs::q3_k` is the CPU oracle
/// of the layout.
pub(in crate::kernels::cuda) const Q3K_BLOCK: usize = 110;

/// Mirror of `inference_cuda_matvec_q3k_args` (`matvec_q3k.h`), field for field.
/// The layout is pinned as well by the `static_assert` of the header.
#[repr(C)]
struct MatvecQ3kArgsRepr {
    w: *const c_void,
    x_q8: *const c_void,
    y: *mut f32,
    k: c_int,
    rows: c_int,
    ncols: c_int,
}

const _: () = assert!(
    size_of::<MatvecQ3kArgsRepr>() == 40
        && offset_of!(MatvecQ3kArgsRepr, w) == 0
        && offset_of!(MatvecQ3kArgsRepr, x_q8) == 8
        && offset_of!(MatvecQ3kArgsRepr, y) == 16
        && offset_of!(MatvecQ3kArgsRepr, k) == 24
        && offset_of!(MatvecQ3kArgsRepr, rows) == 28
        && offset_of!(MatvecQ3kArgsRepr, ncols) == 32
);

unsafe extern "C" {
    #[link_name = "inference_cuda_matvec_q3k_launch"]
    fn matvec_q3k_launch_raw(
        args: *const MatvecQ3kArgsRepr,
        x_row_bytes: usize,
        stream: *mut c_void,
        out_stage: *mut c_int,
    ) -> c_int;
}

/// The in-house Q3_K matvec call: `w` native blocks, `x_q8` the padded `quantize_q8_1` rows,
/// `x_row_bytes` one activation row's stride (`q8_1_bytes(k, 1)` — at least the unpadded
/// `k/32` blocks), `y` f32 out with column `j`
/// at `y + j * rows`. `rows` may be any positive count: the kernel owns whole rows, unlike the
/// vendored matvec's row groups.
pub(in crate::kernels::cuda) struct MatvecQ3kRaw<'a> {
    pub(in crate::kernels::cuda) w: RawRange<'a>,
    pub(in crate::kernels::cuda) x_q8: RawRange<'a>,
    pub(in crate::kernels::cuda) y: RawRange<'a>,
    pub(in crate::kernels::cuda) k: usize,
    pub(in crate::kernels::cuda) rows: usize,
    pub(in crate::kernels::cuda) ncols: usize,
}

pub(in crate::kernels::cuda) fn check_matvec_q3k(
    call: &MatvecQ3kRaw<'_>,
    x_row_bytes: usize,
) -> Result<(), DeviceFailure> {
    check_matvec_shape(
        (&call.w, &call.x_q8, &call.y),
        (call.k, call.rows, call.ncols),
        x_row_bytes,
        &MatvecShapeRules {
            block_elems: 256,
            block_bytes: Q3K_BLOCK,
            w_align: 4,
            max_ncols: 8,
            min_x_row_bytes_per_block: 36,
            apart_x_span_all_columns: false,
        },
    )
}

pub(in crate::kernels::cuda) fn matvec_q3k_launch(
    stream: &RawStream,
    call: &MatvecQ3kRaw<'_>,
    x_row_bytes: usize,
) -> Result<(), DeviceFailure> {
    check_matvec_q3k(call, x_row_bytes)?;
    let mut stage = STAGE_NONE;
    // SAFETY: `check_matvec_q3k` proved the `w`, `x_q8` and `y` ranges inside their live
    // allocations, large enough for the call, aligned, and `y` disjoint from the ranges the
    // kernel reads; the adapter repeats the checks on the addresses. The allocations stay
    // valid until the queued launch finishes because `inference_cuda_free` synchronizes the
    // device first. `stream` is live for the call.
    let args = MatvecQ3kArgsRepr {
        w: call.w.address().cast_const(),
        x_q8: call.x_q8.address().cast_const(),
        y: call.y.address().cast::<f32>(),
        k: c_int::try_from(call.k).map_err(|_| invalid_argument())?,
        rows: c_int::try_from(call.rows).map_err(|_| invalid_argument())?,
        ncols: c_int::try_from(call.ncols).map_err(|_| invalid_argument())?,
    };
    let status =
        unsafe { matvec_q3k_launch_raw(&args, x_row_bytes, stream.0.as_ptr(), &mut stage) };
    checked(status, stage)
}
