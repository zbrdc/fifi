//! Raw FFI to `inference_cuda_matvec_q50_launch` of `native/resident/matvec_q50.cu`
//! (declared in `native/resident/matvec_q50.h`). Child of `native::resident`, so it inherits
//! the `allow(unsafe_code)` of `native.rs`.
//!
//! Safety invariants this module relies on (mirrors `matvec_q4k`):
//! - A device range is proved in bounds by `RawRange::new` before it gets here. This module proves,
//!   again and on the sizes of the call, that `w` holds `rows` rows of `k/32` native Q5_0 blocks
//!   (22 bytes each). It also proves, on the call's sizes, that `x_q8` holds the padded blocks of
//!   `ncols` rows and that `y` holds `ncols * rows` floats. This module also proves that `y`,
//!   which the kernel writes, shares no byte with `w` or `x_q8`. It also proves that every range is
//!   aligned (2 bytes for the weights, whose f16 d sits at even offsets, and 4 for the rest). The C
//!   entry repeats the checks on the addresses.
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

/// The Q5_0 block: 32 values, 22 bytes on disk (f16 d, u32 qh, 16 code bytes). The inline
/// reference of `resident/matvec_q/tests.rs` is the CPU oracle of the layout.
pub(in crate::kernels::cuda) const Q50_BLOCK: usize = 22;

/// Mirror of `inference_cuda_matvec_q50_args` (`matvec_q50.h`), field for field.
/// The layout is pinned as well by the `static_assert` of the header.
#[repr(C)]
struct MatvecQ50ArgsRepr {
    w: *const c_void,
    x_q8: *const c_void,
    y: *mut f32,
    k: c_int,
    rows: c_int,
    ncols: c_int,
}

const _: () = assert!(
    size_of::<MatvecQ50ArgsRepr>() == 40
        && offset_of!(MatvecQ50ArgsRepr, w) == 0
        && offset_of!(MatvecQ50ArgsRepr, x_q8) == 8
        && offset_of!(MatvecQ50ArgsRepr, y) == 16
        && offset_of!(MatvecQ50ArgsRepr, k) == 24
        && offset_of!(MatvecQ50ArgsRepr, rows) == 28
        && offset_of!(MatvecQ50ArgsRepr, ncols) == 32
);

unsafe extern "C" {
    #[link_name = "inference_cuda_matvec_q50_launch"]
    fn matvec_q50_launch_raw(
        args: *const MatvecQ50ArgsRepr,
        x_row_bytes: usize,
        stream: *mut c_void,
        out_stage: *mut c_int,
    ) -> c_int;
}

/// The in-house Q5_0 matvec call: `w` native blocks, `x_q8` the padded `quantize_q8_1` rows,
/// `x_row_bytes` one activation row's stride (`q8_1_bytes(k, 1)`), `y` f32 out with column `j`
/// at `y + j * rows`. `rows` may be any positive count: the kernel owns whole rows, unlike
/// the vendored matvec's row groups.
pub(in crate::kernels::cuda) struct MatvecQ50Raw<'a> {
    pub(in crate::kernels::cuda) w: RawRange<'a>,
    pub(in crate::kernels::cuda) x_q8: RawRange<'a>,
    pub(in crate::kernels::cuda) y: RawRange<'a>,
    pub(in crate::kernels::cuda) k: usize,
    pub(in crate::kernels::cuda) rows: usize,
    pub(in crate::kernels::cuda) ncols: usize,
}

pub(in crate::kernels::cuda) fn check_matvec_q50(
    call: &MatvecQ50Raw<'_>,
    x_row_bytes: usize,
) -> Result<(), DeviceFailure> {
    check_matvec_shape(
        (&call.w, &call.x_q8, &call.y),
        (call.k, call.rows, call.ncols),
        x_row_bytes,
        &MatvecShapeRules {
            block_elems: 32,
            block_bytes: Q50_BLOCK,
            w_align: 2,
            max_ncols: 16,
            min_x_row_bytes_per_block: 0,
            apart_x_span_all_columns: true,
        },
    )
}

pub(in crate::kernels::cuda) fn matvec_q50_launch(
    stream: &RawStream,
    call: &MatvecQ50Raw<'_>,
    x_row_bytes: usize,
) -> Result<(), DeviceFailure> {
    check_matvec_q50(call, x_row_bytes)?;
    let mut stage = STAGE_NONE;
    // SAFETY: `check_matvec_q50` proved the `w`, `x_q8` and `y` ranges inside their live
    // allocations, large enough for the call, aligned, and `y` disjoint from the ranges the
    // kernel reads; the adapter repeats the checks on the addresses. The allocations stay
    // valid until the queued launch finishes because `inference_cuda_free` synchronizes the
    // device first. `stream` is live for the call.
    let args = MatvecQ50ArgsRepr {
        w: call.w.address().cast_const(),
        x_q8: call.x_q8.address().cast_const(),
        y: call.y.address().cast::<f32>(),
        k: c_int::try_from(call.k).map_err(|_| invalid_argument())?,
        rows: c_int::try_from(call.rows).map_err(|_| invalid_argument())?,
        ncols: c_int::try_from(call.ncols).map_err(|_| invalid_argument())?,
    };
    let status =
        unsafe { matvec_q50_launch_raw(&args, x_row_bytes, stream.0.as_ptr(), &mut stage) };
    checked(status, stage)
}
