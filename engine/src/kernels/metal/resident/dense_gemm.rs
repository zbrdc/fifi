//! Dense half-precision product of several rows, the prefill blocks: `y[t][r]` is the sum
//! over the columns of `w[r][c] * x[t][c]` for `t` below `m` and `r` below the weight rows,
//! the contract of [`super::dense_gemv`] for every row. A lane's operations and the reduction
//! are that kernel's, so the bits of a row equal the bits of the one-row product's; a column
//! step of the rows stands in threadgroup memory, read once for the weight rows of a
//! threadgroup. One row goes through [`MetalContext::dense_gemv`].
//!
//! [`Frame::dense_gemm`] encodes one kernel into the open command buffer of a frame. The
//! not-finite flag is the frame's, as for the matvec. A call allocates nothing and copies
//! nothing. Every refusal is a `BadRequest` before any native call; a refused call changes
//! nothing.

use crate::EngError;

use super::super::MetalContext;
use super::super::context::{Grid, Shared};
use super::super::frame::Frame;
use super::super::native::Binding;
use super::dense_gemv::{DenseDtype, DenseGemvCall, DenseGemvShape, dense_gemv_bytes};
use super::{RANGE_ALIGN, overlaps, require_range};

#[cfg(test)]
mod tests;

const SOURCE: &str = include_str!("../native/dense_gemm.metal");

/// Activation rows a call takes: two to this bound.
pub(crate) const GEMM_MAX_M: usize = 16;
/// SIMD groups of a threadgroup, a weight row block a group.
const GROUPS: usize = 8;
const THREADGROUP: usize = GROUPS * 32;
/// The alignment of the vector path's 16-byte loads.
const VECTOR_ALIGN: usize = 16;
/// The vector path's columns a lane.
const LANE_COLUMNS: usize = 8;
/// The columns of one step of the shader, `kColumns` there: the tile's width.
const COLUMNS: usize = 256;
/// The tile of a threadgroup, the rows of the largest tile over a column of the step: at most
/// the 16 KiB of threadgroup memory that every Metal device has.
const TILE_BYTES: usize = GEMM_MAX_M * COLUMNS * std::mem::size_of::<f32>();
const _: () = assert!(TILE_BYTES <= 1 << 14);

/// The weight rows a SIMD group of a threadgroup owns.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Tiling {
    Rows1,
    #[cfg(test)]
    Rows2,
    #[cfg(test)]
    Rows4,
}

impl Tiling {
    #[cfg(test)]
    const ALL: [Self; 3] = [Self::Rows1, Self::Rows2, Self::Rows4];

    /// The tiling the device's timing test chose on the written-out form (M4 Max,
    /// 2026-11-28, `dense_gemm_is_timed`): one weight row a group everywhere. At sixteen
    /// rows it is the fastest on every shape of the battery (191 vs 230 us on 3072x2304,
    /// 192 vs 253 us on 2304x3072, 40 vs 51 us on 1024x2304, 5955 vs 6752 us on the
    /// 200058x2304 head, 10078 us at four); at four rows the tilings stay within 11 per
    /// cent and `Rows1` wins on two of three shapes.
    const fn for_rows(_m: usize, _rows: usize) -> Self {
        Self::Rows1
    }

    const fn rows(self) -> usize {
        match self {
            Self::Rows1 => 1,
            #[cfg(test)]
            Self::Rows2 => 2,
            #[cfg(test)]
            Self::Rows4 => 4,
        }
    }
}

/// The tile's rows: the smallest kernel of four, eight and sixteen that holds `m`.
const fn tile_rows(m: usize) -> usize {
    if m <= 4 {
        4
    } else if m <= 8 {
        8
    } else {
        16
    }
}

macro_rules! kernel_name {
    ($code:literal, $m:expr, $r:expr) => {
        match ($m, $r) {
            (4, 1) => concat!("dense_gemm_", $code, "_m4_r1"),
            (4, 2) => concat!("dense_gemm_", $code, "_m4_r2"),
            (4, 4) => concat!("dense_gemm_", $code, "_m4_r4"),
            (8, 1) => concat!("dense_gemm_", $code, "_m8_r1"),
            (8, 2) => concat!("dense_gemm_", $code, "_m8_r2"),
            (8, 4) => concat!("dense_gemm_", $code, "_m8_r4"),
            (16, 1) => concat!("dense_gemm_", $code, "_m16_r1"),
            (16, 2) => concat!("dense_gemm_", $code, "_m16_r2"),
            (16, 4) => concat!("dense_gemm_", $code, "_m16_r4"),
            _ => unreachable!(
                "a tile of four, eight or sixteen rows and one, two or four weight rows"
            ),
        }
    };
}

fn kernel(dtype: DenseDtype, m: usize, tiling: Tiling) -> &'static str {
    let (tile, rows) = (tile_rows(m), tiling.rows());
    match dtype {
        DenseDtype::F16 => kernel_name!("f16", tile, rows),
        DenseDtype::Bf16 => kernel_name!("bf16", tile, rows),
    }
}

/// The kernel's parameters, the layout of `GemmParams` in the shader.
#[repr(C)]
#[derive(Clone, Copy)]
struct GemmParams {
    m: u32,
    rows: u32,
    cols: u32,
    ld_x: u32,
    ld_y: u32,
    vector: u32,
}

const _: () = assert!(std::mem::size_of::<GemmParams>() == 24);

impl GemmParams {
    fn bytes(self) -> [u8; 24] {
        let mut out = [0u8; 24];
        for (slot, field) in out.as_chunks_mut::<4>().0.iter_mut().zip([
            self.m,
            self.rows,
            self.cols,
            self.ld_x,
            self.ld_y,
            self.vector,
        ]) {
            slot.copy_from_slice(&field.to_le_bytes());
        }
        out
    }
}

struct DenseGemmPlan {
    w: Binding,
    x: Binding,
    y: Binding,
    kernel: &'static str,
    params: GemmParams,
    rows: usize,
    weight_rows_a_threadgroup: usize,
}

impl MetalContext {
    /// The product of several rows, every product one rounded multiply and add: a frame of
    /// one dispatch, drained. The bits of a row are the bits of [`Self::dense_gemv`].
    pub(crate) fn dense_gemm(&self, call: DenseGemvCall<'_>) -> Result<(), EngError> {
        let mut frame = self.frame();
        frame.dense_gemm(call)?;
        frame.drain().map(|_| ())
    }

    /// The dispatch `repeats` times in one command buffer of a frame, for the timing test:
    /// the GPU time of the command buffer in nanoseconds, under one tiling.
    #[cfg(test)]
    pub(crate) fn dense_gemm_tiled(
        &self,
        call: DenseGemvCall<'_>,
        tiling: Tiling,
        repeats: usize,
    ) -> Result<u64, EngError> {
        let mut frame = self.frame_of(repeats);
        for _ in 0..repeats {
            frame.dense_gemm_tiled(call, tiling)?;
        }
        frame.drain()
    }
}

impl Frame {
    /// Encodes the product of several rows into the frame, under the tiling of the weight's
    /// rows. A weight that is not finite marks the frame's flag and leaves its row unwritten;
    /// the frame's drain refuses it.
    pub(crate) fn dense_gemm(&mut self, call: DenseGemvCall<'_>) -> Result<(), EngError> {
        self.dense_gemm_tiled(call, Tiling::for_rows(call.shape.m, call.shape.rows))
    }

    fn dense_gemm_tiled(
        &mut self,
        call: DenseGemvCall<'_>,
        tiling: Tiling,
    ) -> Result<(), EngError> {
        let shared = self.shared();
        let plan = plan_dense_gemm(shared, &call, tiling)?;
        let kernel = shared.kernel(plan.kernel, SOURCE)?;
        let grid: Grid = [
            plan.rows.div_ceil(plan.weight_rows_a_threadgroup) * THREADGROUP,
            1,
            1,
        ];
        self.encode_flagged_with_threadgroup(
            &kernel,
            &[plan.w, plan.x, plan.y],
            &plan.params.bytes(),
            grid,
            [THREADGROUP, 1, 1],
            TILE_BYTES,
        )
    }
}

fn invalid_rows(m: usize) -> EngError {
    EngError::BadRequest(format!(
        "the Metal dense product takes 2 to {GEMM_MAX_M} rows of activations, got {m}; one row goes through the dense matvec"
    ))
}

fn invalid_shape(shape: DenseGemvShape) -> EngError {
    EngError::BadRequest(format!(
        "the Metal dense product takes weight rows, columns and strides within the dense matvec's bounds, got {shape:?}"
    ))
}

fn plan_dense_gemm(
    shared: &Shared,
    call: &DenseGemvCall<'_>,
    tiling: Tiling,
) -> Result<DenseGemmPlan, EngError> {
    let shape = call.shape;
    if shape.m < 2 || shape.m > GEMM_MAX_M {
        return Err(invalid_rows(shape.m));
    }
    let need = dense_gemv_bytes(shape, call.dtype).map_err(|_| invalid_shape(shape))?;
    require_range(shared, "weight", &call.w, need.w, RANGE_ALIGN)?;
    require_range(shared, "activation", &call.x, need.x, RANGE_ALIGN)?;
    require_range(shared, "result", &call.y, need.y, RANGE_ALIGN)?;
    if overlaps(&call.y, &call.w) || overlaps(&call.y, &call.x) {
        return Err(EngError::BadRequest(
            "the result range overlaps the weight or the activation range".to_owned(),
        ));
    }
    let DenseGemvShape {
        m,
        rows,
        cols,
        ld_x,
        ld_y,
    } = shape;
    let vector = u32::from(
        call.w.offset().is_multiple_of(VECTOR_ALIGN)
            && call.x.offset().is_multiple_of(VECTOR_ALIGN)
            && cols.is_multiple_of(LANE_COLUMNS)
            && ld_x.is_multiple_of(4),
    );
    let params = GemmParams {
        m: m as u32,
        rows: rows as u32,
        cols: cols as u32,
        ld_x: ld_x as u32,
        ld_y: ld_y as u32,
        vector,
    };
    Ok(DenseGemmPlan {
        w: call.w.binding(),
        x: call.x.binding(),
        y: call.y.binding(),
        kernel: kernel(call.dtype, m, tiling),
        params,
        rows,
        weight_rows_a_threadgroup: GROUPS * tiling.rows(),
    })
}
