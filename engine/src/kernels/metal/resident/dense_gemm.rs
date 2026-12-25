//! Dense half-precision product of several rows, the prefill blocks. `y[t][r]` is the sum over the
//! columns of `w[r][c] * x[t][c]` for `t` below `m` and `r` below the weight rows. This sum is the
//! contract of [`super::dense_gemv`] for every row. A lane's operations and the reduction are
//! that kernel's, so the bits of a row equal the bits of the one-row product's. A column step of
//! the rows stands in threadgroup memory, read once for the weight rows of a threadgroup. One row
//! goes through [`MetalContext::dense_gemv`].
//!
//! [`Frame::dense_gemm`] encodes one kernel into the open command buffer of a frame. The not-finite
//! flag is the frame's, as for the matvec. A call allocates nothing and copies nothing. Every
//! refusal is a `BadRequest` before any native call. A refused call changes nothing.

use std::sync::OnceLock;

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
/// The tile of a threadgroup, the rows of the largest tile over a column of the step. The tile is
/// at most the 16 KiB of threadgroup memory that every Metal device has.
const TILE_BYTES: usize = GEMM_MAX_M * COLUMNS * std::mem::size_of::<f32>();
const _: () = assert!(TILE_BYTES <= 1 << 14);

/// Shared default-on switch for hardware `simdgroup_float8x8` FP32 MMA dense F16/BF16 GEMM.
/// Qualified on M4 Max (Inkling live serving + KLD, Qwen3.6, Mellum 2.1). Set
/// `FIFI_METAL_DENSE_GEMM_MMA=0` (or any non-true / malformed value) to roll back to scalar
/// `Frame::dense_gemm`.
pub(crate) fn dense_gemm_mma_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| crate::env_switch::env_allows_default_on("FIFI_METAL_DENSE_GEMM_MMA"))
}

/// Three-tier hardware `simdgroup_float8x8` FP32 MMA tile geometry matching `gguf_matvec.metal`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum MmaTiling {
    /// BM=32, BN=32, BK=32, 4 SGs (128 threads), 9.25 KiB TG SRAM (3 TGs/core on M4 Max).
    Mma32x32,
    /// BM=64, BN=32, BK=32, 8 SGs (256 threads), 13.50 KiB TG SRAM (4x2 grid, 16x16/SG).
    Mma64x32,
    /// BM=64, BN=64, BK=32, 8 SGs (256 threads), 18.25 KiB TG SRAM (4x2 accumulators/SG).
    Mma64x64,
}

impl MmaTiling {
    #[cfg(test)]
    pub(crate) const ALL: [Self; 3] = [Self::Mma32x32, Self::Mma64x32, Self::Mma64x64];

    /// Shape-dependent automatic selection across the three MMA tiers, calibrated to measured M4
    /// Max crossover points (`dense_gemm_mma_is_timed`):
    /// - `Mma64x64` wins on large grids where 256-thread TGs still saturate all 32 GPU cores (e.g.
    ///   LM head `rows >= 4096, m >= 43` at 9.0 TFLOPS, or `rows >= 3072, m >= 96`).
    /// - `Mma64x32` wins in the `m = 33..=47` window on `2048..4096`-row projections by avoiding a
    ///   partially filled second `BM=32` wave while keeping `16x16`/SG register pressure.
    /// - `Mma32x32` wins across all other MMA-admitted shapes due to 3 TGs/core occupancy (9.25 KiB
    ///   TG SRAM, `[3072x2304] m=64`: 129.8 us / 4.17x, `[2304x3072] m=64`: 147.6 us / 4.33x).
    pub(crate) const fn for_shape(m: usize, rows: usize) -> Self {
        if (rows >= 4096 && m >= 43) || (rows >= 3072 && m >= 96) {
            Self::Mma64x64
        } else if m >= 33 && m <= 47 && rows >= 2048 && rows < 4096 {
            Self::Mma64x32
        } else {
            Self::Mma32x32
        }
    }

    /// Returns `true` where hardware FP32 MMA outperforms tiled scalar `dense_gemm` on M4 Max
    /// (`dense_gemm_mma_is_timed` empirical crossover curve).
    pub(crate) const fn should_use_mma(m: usize, rows: usize) -> bool {
        if m <= 8 {
            false
        } else if m <= 16 {
            rows >= 2560
        } else if m <= 32 {
            rows >= 1024
        } else if m <= 47 {
            rows >= 256
        } else {
            rows >= 64
        }
    }

    const fn bm(self) -> usize {
        match self {
            Self::Mma32x32 => 32,
            Self::Mma64x32 | Self::Mma64x64 => 64,
        }
    }

    const fn bn(self) -> usize {
        match self {
            Self::Mma32x32 | Self::Mma64x32 => 32,
            Self::Mma64x64 => 64,
        }
    }

    const fn threads(self) -> usize {
        match self {
            Self::Mma32x32 => 128,
            Self::Mma64x32 | Self::Mma64x64 => 256,
        }
    }

    const fn kernel(self, dtype: DenseDtype) -> &'static str {
        match (dtype, self) {
            (DenseDtype::F16, Self::Mma32x32) => "dense_gemm_f16_mma32x32",
            (DenseDtype::F16, Self::Mma64x32) => "dense_gemm_f16_mma64x32",
            (DenseDtype::F16, Self::Mma64x64) => "dense_gemm_f16_mma64x64",
            (DenseDtype::Bf16, Self::Mma32x32) => "dense_gemm_bf16_mma32x32",
            (DenseDtype::Bf16, Self::Mma64x32) => "dense_gemm_bf16_mma64x32",
            (DenseDtype::Bf16, Self::Mma64x64) => "dense_gemm_bf16_mma64x64",
        }
    }
}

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

    /// The tiling the device's timing test chose on the written-out form (M4 Max, 2026-11-28,
    /// `dense_gemm_is_timed`): one weight row a group everywhere. At sixteen rows it is the fastest
    /// on every shape of the battery. The times are 191 vs 230 us on 3072x2304, 192 vs 253 us on
    /// 2304x3072 and 40 vs 51 us on 1024x2304. The times are 5955 vs 6752 us on the 200058x2304
    /// head, and 10078 us at four. At four rows the tilings stay within 11 per cent and `Rows1`
    /// wins on two of three shapes.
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

    /// The dispatch `repeats` times in one command buffer of a frame, for the timing test. Returns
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

    /// Hardware `simdgroup_float8x8` FP32 MMA dense product for arbitrary `m >= 2`.
    #[cfg(test)]
    pub(crate) fn dense_gemm_mma(&self, call: DenseGemvCall<'_>) -> Result<(), EngError> {
        let mut frame = self.frame();
        frame.dense_gemm_mma(call)?;
        frame.drain().map(|_| ())
    }

    /// MMA dispatch `repeats` times in one command buffer under an explicit [`MmaTiling`].
    #[cfg(test)]
    pub(crate) fn dense_gemm_mma_tiled(
        &self,
        call: DenseGemvCall<'_>,
        tiling: MmaTiling,
        repeats: usize,
    ) -> Result<u64, EngError> {
        let mut frame = self.frame_of(repeats);
        for _ in 0..repeats {
            frame.dense_gemm_mma_tiled(call, tiling)?;
        }
        frame.drain()
    }
}

impl Frame {
    /// Encodes the product of several rows into the frame, under the tiling of the weight's rows. A
    /// weight that is not finite marks the frame's flag and leaves its row unwritten, and the
    /// frame's drain refuses it.
    pub(crate) fn dense_gemm(&mut self, call: DenseGemvCall<'_>) -> Result<(), EngError> {
        self.dense_gemm_tiled(call, Tiling::for_rows(call.shape.m, call.shape.rows))
    }

    /// Encodes a dense F16/BF16 matrix product for arbitrary `m >= 2`. For a shape
    /// where [`MmaTiling::should_use_mma`] indicates MMA wins, the call uses hardware
    /// `simdgroup_float8x8` FP32 MMA (`32x32` / `64x32` / `64x64`) in a single dispatch. For tiny
    /// `m` or skinny `rows` where scalar occupancy beats MMA, the call falls back to tiled scalar
    /// `dense_gemm` (`<= 16` rows/tile) + `dense_gemv`.
    pub(crate) fn dense_gemm_mma(&mut self, call: DenseGemvCall<'_>) -> Result<(), EngError> {
        let shape = call.shape;
        if shape.m < 2 {
            return Err(EngError::BadRequest(format!(
                "the Metal dense MMA product takes m >= 2 rows of activations, got {}; one row goes through the dense matvec",
                shape.m
            )));
        }
        if !MmaTiling::should_use_mma(shape.m, shape.rows) {
            let need = dense_gemv_bytes(shape, call.dtype).map_err(|_| invalid_shape(shape))?;
            let shared = self.shared();
            require_range(shared, "weight", &call.w, need.w, RANGE_ALIGN)?;
            require_range(shared, "activation", &call.x, need.x, RANGE_ALIGN)?;
            require_range(shared, "result", &call.y, need.y, RANGE_ALIGN)?;
            let mut done = 0usize;
            while done < shape.m {
                let take = (shape.m - done).min(GEMM_MAX_M);
                let x_off = call.x.offset() + done * shape.ld_x * 4;
                let x_len = ((take - 1) * shape.ld_x + shape.cols) * 4;
                let y_off = call.y.offset() + done * shape.ld_y * 4;
                let y_len = ((take - 1) * shape.ld_y + shape.rows) * 4;
                let sub = DenseGemvCall {
                    shape: DenseGemvShape {
                        m: take,
                        rows: shape.rows,
                        cols: shape.cols,
                        ld_x: shape.ld_x,
                        ld_y: shape.ld_y,
                    },
                    dtype: call.dtype,
                    w: call.w,
                    x: call.x.buffer().range(x_off, x_len)?,
                    y: call.y.buffer().range(y_off, y_len)?,
                };
                if take >= 2 {
                    self.dense_gemm_tiled(sub, Tiling::Rows1)?;
                } else {
                    self.dense_gemv(sub)?;
                }
                done += take;
            }
            return Ok(());
        }
        let tiling = MmaTiling::for_shape(shape.m, shape.rows);
        self.dense_gemm_mma_tiled(call, tiling)
    }

    pub(crate) fn dense_gemm_mma_tiled(
        &mut self,
        call: DenseGemvCall<'_>,
        tiling: MmaTiling,
    ) -> Result<(), EngError> {
        let shape = call.shape;
        if shape.m < 2 {
            return Err(EngError::BadRequest(format!(
                "the Metal dense MMA product takes m >= 2 rows of activations, got {}",
                shape.m
            )));
        }
        let need = dense_gemv_bytes(shape, call.dtype).map_err(|_| invalid_shape(shape))?;
        let shared = self.shared();
        require_range(shared, "weight", &call.w, need.w, RANGE_ALIGN)?;
        require_range(shared, "activation", &call.x, need.x, RANGE_ALIGN)?;
        require_range(shared, "result", &call.y, need.y, RANGE_ALIGN)?;
        if overlaps(&call.y, &call.w) || overlaps(&call.y, &call.x) {
            return Err(EngError::BadRequest(
                "the result range overlaps the weight or the activation range".to_owned(),
            ));
        }
        let params = GemmParams {
            m: shape.m as u32,
            rows: shape.rows as u32,
            cols: shape.cols as u32,
            ld_x: shape.ld_x as u32,
            ld_y: shape.ld_y as u32,
            vector: 1,
        };
        let kernel = shared.kernel(tiling.kernel(call.dtype), SOURCE)?;
        let threads = tiling.threads();
        let grid: Grid = [
            shape.rows.div_ceil(tiling.bn()) * threads,
            shape.m.div_ceil(tiling.bm()),
            1,
        ];
        self.encode_flagged(
            &kernel,
            &[call.w.binding(), call.x.binding(), call.y.binding()],
            &params.bytes(),
            grid,
            [threads, 1, 1],
        )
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
