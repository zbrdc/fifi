//! Native GGUF quantized dense and routed-expert matvec kernels on Metal (`Q8_0`, `Q4_0`, `Q5_0`,
//! `MXFP4`, `Q4_K`, `Q5_K`, `Q6_K`), reading native file-layout blocks directly over f32 activation
//! rows.
//!
//! [`Frame::gguf_matvec`] encodes a dense projection `y[t][r] = W[r] . x[t]`, and
//! [`Frame::gguf_matvec_expert`] encodes an indexed routed-expert projection over `n_used` slots
//! with device-read `ids[slot]`. Both use the frame's nonfinite flag for invalid block scales, and
//! refuse invalid shapes, short/unaligned ranges or overlapping outputs with `BadRequest` before
//! any native call.

use std::sync::OnceLock;

use crate::EngError;
use crate::weights::GgufType;

use super::super::context::{Grid, Shared};
use super::super::frame::Frame;
use super::super::native::Binding;
use super::super::{DeviceRange, MetalContext};
use super::dense_gemv::{DenseGemvShape, GEMV_MAX_COLS, GEMV_MAX_LD, GEMV_MAX_M, GEMV_MAX_ROWS};
use super::{RANGE_ALIGN, overlaps, require_range};

#[cfg(test)]
mod tests;

const SOURCE: &str = include_str!("../native/gguf_matvec.metal");
const ROWS_PER_THREADGROUP: usize = 8;
const THREADGROUP: usize = 256;
const MMA_ROWS_PER_THREADGROUP: usize = 32;
const MMA_TILE_M: usize = 32;
const MMA_THREADGROUP: usize = 128;
const MMA64_ROWS_PER_THREADGROUP: usize = 32;
const MMA64_TILE_M: usize = 64;
const MMA64_THREADGROUP: usize = 128;
const MMA64X64_ROWS_PER_THREADGROUP: usize = 64;
const MMA64X64_TILE_M: usize = 64;
const MMA64X64_THREADGROUP: usize = 256;
const GROUPED_MMA_ROWS_PER_THREADGROUP: usize = 32;
const GROUPED_MMA_TILE_M: usize = 32;
const GROUPED_MMA_THREADGROUP: usize = 128;
const MOE_GROUP_THREADGROUP: usize = 256;
const MOE_MAX_EXPERTS: usize = (1 << 26) - 1;
const VALUE_BYTES: usize = 4;

/// Tight upper bound on active `BM = 32` grouped MoE work tiles across `n_expert` experts and
/// `n_slots = n_tokens * top_k` routed assignments.
pub(crate) const fn moe_max_work_tiles(n_expert: usize, n_slots: usize) -> usize {
    if n_slots <= n_expert {
        n_slots
    } else {
        n_expert + (n_slots - n_expert) / GROUPED_MMA_TILE_M
    }
}

/// Number of `u32` elements required in Metal's `expert_bounds` buffer:
/// - `[0 .. n_expert + 1)`: CSR `expert_bounds`
/// - `[n_expert + 1]`: `total_tiles` (active work-tile count, `<= max_tiles`)
/// - `[n_expert + 2 .. n_expert + 2 + 2 * max_tiles)`: flat LPT-ordered work tiles
///   `(word0, word1)` where `word0 = (expert << 6) | count` (`count` in `1..=32`) and `word1 = base`.
pub(crate) fn moe_bounds_u32_len(n_expert: usize, n_slots: usize) -> Result<usize, EngError> {
    let max_tiles = moe_max_work_tiles(n_expert, n_slots);
    n_expert
        .checked_add(2)
        .and_then(|base| max_tiles.checked_mul(2).and_then(|tw| base.checked_add(tw)))
        .ok_or_else(|| EngError::BadRequest("Metal GGUF MoE bounds length overflow".to_owned()))
}

pub(crate) fn prefill_mma_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var("FIFI_METAL_PREFILL_MMA").ok().as_deref() != Some("0"))
}

/// Decode matvec kernel variant, controlled via `FIFI_METAL_MATVEC_MODE` for A/B isolation:
/// - `scalar`: baseline scalar byte loads, 1 row/simdgroup (`256` threads/TG)
/// - `vec1` (default): vectorized block/activation loads, 1 row/simdgroup (`256` threads/TG)
/// - `vec2`: vectorized loads, 2 rows/simdgroup (`128` threads/TG)
/// - `vec4`: vectorized loads, 4 rows/simdgroup (`64` threads/TG)
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum MatvecDecodeMode {
    Scalar,
    Vec1,
    Vec2,
    Vec4,
}

impl MatvecDecodeMode {
    pub(crate) fn from_env() -> Self {
        static MODE: OnceLock<MatvecDecodeMode> = OnceLock::new();
        *MODE.get_or_init(
            || match std::env::var("FIFI_METAL_MATVEC_MODE").as_deref() {
                Ok("scalar") => Self::Scalar,
                Ok("vec1") | Err(_) => Self::Vec1,
                Ok("vec2") => Self::Vec2,
                Ok("vec4") => Self::Vec4,
                Ok(_) => Self::Vec1,
            },
        )
    }

    const fn index(self) -> usize {
        match self {
            Self::Scalar => 0,
            Self::Vec1 => 1,
            Self::Vec2 => 2,
            Self::Vec4 => 3,
        }
    }

    const fn threadgroup_size(self) -> usize {
        match self {
            Self::Scalar | Self::Vec1 => 256,
            Self::Vec2 => 128,
            Self::Vec4 => 64,
        }
    }
}

struct QuantKernels {
    dense_decode: [&'static str; 4],
    dense_small_m: [&'static str; 3],
    gemm4: &'static str,
    gemm8: &'static str,
    gemm16: &'static str,
    expert_decode: [&'static str; 4],
}

const QUANT_KERNELS: [QuantKernels; 7] = [
    QuantKernels {
        dense_decode: [
            "gguf_matvec_q8_0",
            "gguf_matvec_vec1_q8_0",
            "gguf_matvec_vec2_q8_0",
            "gguf_matvec_vec4_q8_0",
        ],
        dense_small_m: [
            "gguf_matvec_m2_q8_0",
            "gguf_matvec_m3_q8_0",
            "gguf_matvec_m4_q8_0",
        ],
        gemm4: "gguf_gemm4_q8_0",
        gemm8: "gguf_gemm8_q8_0",
        gemm16: "gguf_gemm16_q8_0",
        expert_decode: [
            "gguf_matvec_expert_q8_0",
            "gguf_matvec_expert_vec1_q8_0",
            "gguf_matvec_expert_vec2_q8_0",
            "gguf_matvec_expert_vec4_q8_0",
        ],
    },
    QuantKernels {
        dense_decode: [
            "gguf_matvec_q4_0",
            "gguf_matvec_vec1_q4_0",
            "gguf_matvec_vec2_q4_0",
            "gguf_matvec_vec4_q4_0",
        ],
        dense_small_m: [
            "gguf_matvec_m2_q4_0",
            "gguf_matvec_m3_q4_0",
            "gguf_matvec_m4_q4_0",
        ],
        gemm4: "gguf_gemm4_q4_0",
        gemm8: "gguf_gemm8_q4_0",
        gemm16: "gguf_gemm16_q4_0",
        expert_decode: [
            "gguf_matvec_expert_q4_0",
            "gguf_matvec_expert_vec1_q4_0",
            "gguf_matvec_expert_vec2_q4_0",
            "gguf_matvec_expert_vec4_q4_0",
        ],
    },
    QuantKernels {
        dense_decode: [
            "gguf_matvec_q5_0",
            "gguf_matvec_vec1_q5_0",
            "gguf_matvec_vec2_q5_0",
            "gguf_matvec_vec4_q5_0",
        ],
        dense_small_m: [
            "gguf_matvec_m2_q5_0",
            "gguf_matvec_m3_q5_0",
            "gguf_matvec_m4_q5_0",
        ],
        gemm4: "gguf_gemm4_q5_0",
        gemm8: "gguf_gemm8_q5_0",
        gemm16: "gguf_gemm16_q5_0",
        expert_decode: [
            "gguf_matvec_expert_q5_0",
            "gguf_matvec_expert_vec1_q5_0",
            "gguf_matvec_expert_vec2_q5_0",
            "gguf_matvec_expert_vec4_q5_0",
        ],
    },
    QuantKernels {
        dense_decode: [
            "gguf_matvec_q4_k",
            "gguf_matvec_vec1_q4_k",
            "gguf_matvec_vec2_q4_k",
            "gguf_matvec_vec4_q4_k",
        ],
        dense_small_m: [
            "gguf_matvec_m2_q4_k",
            "gguf_matvec_m3_q4_k",
            "gguf_matvec_m4_q4_k",
        ],
        gemm4: "gguf_gemm4_q4_k",
        gemm8: "gguf_gemm8_q4_k",
        gemm16: "gguf_gemm16_q4_k",
        expert_decode: [
            "gguf_matvec_expert_q4_k",
            "gguf_matvec_expert_vec1_q4_k",
            "gguf_matvec_expert_vec2_q4_k",
            "gguf_matvec_expert_vec4_q4_k",
        ],
    },
    QuantKernels {
        dense_decode: [
            "gguf_matvec_q5_k",
            "gguf_matvec_vec1_q5_k",
            "gguf_matvec_vec2_q5_k",
            "gguf_matvec_vec4_q5_k",
        ],
        dense_small_m: [
            "gguf_matvec_m2_q5_k",
            "gguf_matvec_m3_q5_k",
            "gguf_matvec_m4_q5_k",
        ],
        gemm4: "gguf_gemm4_q5_k",
        gemm8: "gguf_gemm8_q5_k",
        gemm16: "gguf_gemm16_q5_k",
        expert_decode: [
            "gguf_matvec_expert_q5_k",
            "gguf_matvec_expert_vec1_q5_k",
            "gguf_matvec_expert_vec2_q5_k",
            "gguf_matvec_expert_vec4_q5_k",
        ],
    },
    QuantKernels {
        dense_decode: [
            "gguf_matvec_q6_k",
            "gguf_matvec_vec1_q6_k",
            "gguf_matvec_vec2_q6_k",
            "gguf_matvec_vec4_q6_k",
        ],
        dense_small_m: [
            "gguf_matvec_m2_q6_k",
            "gguf_matvec_m3_q6_k",
            "gguf_matvec_m4_q6_k",
        ],
        gemm4: "gguf_gemm4_q6_k",
        gemm8: "gguf_gemm8_q6_k",
        gemm16: "gguf_gemm16_q6_k",
        expert_decode: [
            "gguf_matvec_expert_q6_k",
            "gguf_matvec_expert_vec1_q6_k",
            "gguf_matvec_expert_vec2_q6_k",
            "gguf_matvec_expert_vec4_q6_k",
        ],
    },
    QuantKernels {
        dense_decode: [
            "gguf_matvec_mxfp4",
            "gguf_matvec_vec1_mxfp4",
            "gguf_matvec_vec2_mxfp4",
            "gguf_matvec_vec4_mxfp4",
        ],
        dense_small_m: [
            "gguf_matvec_m2_mxfp4",
            "gguf_matvec_m3_mxfp4",
            "gguf_matvec_m4_mxfp4",
        ],
        gemm4: "gguf_gemm4_mxfp4",
        gemm8: "gguf_gemm8_mxfp4",
        gemm16: "gguf_gemm16_mxfp4",
        expert_decode: [
            "gguf_matvec_expert_mxfp4",
            "gguf_matvec_expert_vec1_mxfp4",
            "gguf_matvec_expert_vec2_mxfp4",
            "gguf_matvec_expert_vec4_mxfp4",
        ],
    },
];

/// GGUF quantized formats served natively by the Metal dequantizing matvec kernels.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum MetalQuantType {
    Q80,
    Q40,
    Q50,
    Q4K,
    Q5K,
    Q6K,
    Mxfp4,
}

impl MetalQuantType {
    pub(crate) fn from_gguf(ty: GgufType) -> Option<Self> {
        match ty {
            GgufType::Q80 => Some(Self::Q80),
            GgufType::Q40 => Some(Self::Q40),
            GgufType::Q50 => Some(Self::Q50),
            GgufType::Q4K => Some(Self::Q4K),
            GgufType::Q5K => Some(Self::Q5K),
            GgufType::Q6K => Some(Self::Q6K),
            GgufType::Mxfp4 => Some(Self::Mxfp4),
            _ => None,
        }
    }

    pub(crate) const fn gguf(self) -> GgufType {
        match self {
            Self::Q80 => GgufType::Q80,
            Self::Q40 => GgufType::Q40,
            Self::Q50 => GgufType::Q50,
            Self::Q4K => GgufType::Q4K,
            Self::Q5K => GgufType::Q5K,
            Self::Q6K => GgufType::Q6K,
            Self::Mxfp4 => GgufType::Mxfp4,
        }
    }

    pub(crate) const fn block_size(self) -> usize {
        match self {
            Self::Q80 | Self::Q40 | Self::Q50 | Self::Mxfp4 => 32,
            Self::Q4K | Self::Q5K | Self::Q6K => 256,
        }
    }

    pub(crate) const fn block_bytes(self) -> usize {
        match self {
            Self::Q80 => 34,
            Self::Q40 => 18,
            Self::Q50 => 22,
            Self::Q4K => 144,
            Self::Q5K => 176,
            Self::Q6K => 210,
            Self::Mxfp4 => 17,
        }
    }

    pub(crate) fn row_bytes(self, cols: usize) -> Option<usize> {
        if cols == 0 || !cols.is_multiple_of(self.block_size()) {
            return None;
        }
        (cols / self.block_size()).checked_mul(self.block_bytes())
    }

    pub(crate) fn weight_bytes(self, rows: usize, cols: usize) -> Option<usize> {
        self.row_bytes(cols)?.checked_mul(rows)
    }

    const fn kernels(self) -> &'static QuantKernels {
        match self {
            Self::Q80 => &QUANT_KERNELS[0],
            Self::Q40 => &QUANT_KERNELS[1],
            Self::Q50 => &QUANT_KERNELS[2],
            Self::Q4K => &QUANT_KERNELS[3],
            Self::Q5K => &QUANT_KERNELS[4],
            Self::Q6K => &QUANT_KERNELS[5],
            Self::Mxfp4 => &QUANT_KERNELS[6],
        }
    }

    const fn dense_decode_kernel(self, mode: MatvecDecodeMode) -> &'static str {
        self.kernels().dense_decode[mode.index()]
    }

    const fn dense_mma_kernel(self) -> &'static str {
        match self {
            Self::Q80 => "gguf_gemm_mma_q8_0",
            Self::Q40 => "gguf_gemm_mma_q4_0",
            Self::Q50 => "gguf_gemm_mma_q5_0",
            Self::Q4K => "gguf_gemm_mma_q4_k",
            Self::Q5K => "gguf_gemm_mma_q5_k",
            Self::Q6K => "gguf_gemm_mma_q6_k",
            Self::Mxfp4 => "gguf_gemm_mma_mxfp4",
        }
    }

    const fn dense_mma64_kernel(self) -> &'static str {
        match self {
            Self::Q80 => "gguf_gemm_mma64_q8_0",
            Self::Q40 => "gguf_gemm_mma64_q4_0",
            Self::Q50 => "gguf_gemm_mma64_q5_0",
            Self::Q4K => "gguf_gemm_mma64_q4_k",
            Self::Q5K => "gguf_gemm_mma64_q5_k",
            Self::Q6K => "gguf_gemm_mma64_q6_k",
            Self::Mxfp4 => "gguf_gemm_mma64_mxfp4",
        }
    }

    const fn dense_mma64x64_kernel(self) -> &'static str {
        match self {
            Self::Q80 => "gguf_gemm_mma64x64_q8_0",
            Self::Q40 => "gguf_gemm_mma64x64_q4_0",
            Self::Q50 => "gguf_gemm_mma64x64_q5_0",
            Self::Q4K => "gguf_gemm_mma64x64_q4_k",
            Self::Q5K => "gguf_gemm_mma64x64_q5_k",
            Self::Q6K => "gguf_gemm_mma64x64_q6_k",
            Self::Mxfp4 => "gguf_gemm_mma64x64_mxfp4",
        }
    }

    const fn dense_kernel(
        self,
        m: usize,
        rows: usize,
        mode: MatvecDecodeMode,
        use_mma: bool,
    ) -> (&'static str, usize, usize, usize) {
        let k = self.kernels();
        match m {
            0..=1 => (
                self.dense_decode_kernel(mode),
                ROWS_PER_THREADGROUP,
                1,
                mode.threadgroup_size(),
            ),
            2..=4 if !matches!(mode, MatvecDecodeMode::Scalar) => {
                (k.dense_small_m[m - 2], ROWS_PER_THREADGROUP, m, THREADGROUP)
            }
            2..=4 => (k.gemm4, ROWS_PER_THREADGROUP, 4, THREADGROUP),
            5..=8 => (k.gemm8, ROWS_PER_THREADGROUP, 8, THREADGROUP),
            48.. if use_mma
                && rows.div_ceil(MMA64X64_ROWS_PER_THREADGROUP) * m.div_ceil(MMA64X64_TILE_M)
                    >= 40 =>
            {
                (
                    self.dense_mma64x64_kernel(),
                    MMA64X64_ROWS_PER_THREADGROUP,
                    MMA64X64_TILE_M,
                    MMA64X64_THREADGROUP,
                )
            }
            48.. if use_mma
                && rows.div_ceil(MMA64_ROWS_PER_THREADGROUP) * m.div_ceil(MMA64_TILE_M) >= 40 =>
            {
                (
                    self.dense_mma64_kernel(),
                    MMA64_ROWS_PER_THREADGROUP,
                    MMA64_TILE_M,
                    MMA64_THREADGROUP,
                )
            }
            16.. if use_mma && rows > 32 => (
                self.dense_mma_kernel(),
                MMA_ROWS_PER_THREADGROUP,
                MMA_TILE_M,
                MMA_THREADGROUP,
            ),
            _ => (k.gemm16, ROWS_PER_THREADGROUP, 16, THREADGROUP),
        }
    }

    const fn expert_kernel(self, mode: MatvecDecodeMode) -> (&'static str, usize) {
        (
            self.kernels().expert_decode[mode.index()],
            mode.threadgroup_size(),
        )
    }

    const fn expert_swiglu_kernel(self) -> &'static str {
        match self {
            Self::Q80 => "gguf_matvec_expert_swiglu_q8_0",
            Self::Q40 => "gguf_matvec_expert_swiglu_q4_0",
            Self::Q50 => "gguf_matvec_expert_swiglu_q5_0",
            Self::Q4K => "gguf_matvec_expert_swiglu_q4_k",
            Self::Q5K => "gguf_matvec_expert_swiglu_q5_k",
            Self::Q6K => "gguf_matvec_expert_swiglu_q6_k",
            Self::Mxfp4 => "gguf_matvec_expert_swiglu_mxfp4",
        }
    }

    const fn grouped_expert_kernel(self) -> &'static str {
        match self {
            Self::Q80 => "gguf_gemm_expert_grouped_q8_0",
            Self::Q40 => "gguf_gemm_expert_grouped_q4_0",
            Self::Q50 => "gguf_gemm_expert_grouped_q5_0",
            Self::Q4K => "gguf_gemm_expert_grouped_q4_k",
            Self::Q5K => "gguf_gemm_expert_grouped_q5_k",
            Self::Q6K => "gguf_gemm_expert_grouped_q6_k",
            Self::Mxfp4 => "gguf_gemm_expert_grouped_mxfp4",
        }
    }

    const fn grouped_expert_mma_kernel(self) -> &'static str {
        match self {
            Self::Q80 => "gguf_gemm_expert_grouped_mma_q8_0",
            Self::Q40 => "gguf_gemm_expert_grouped_mma_q4_0",
            Self::Q50 => "gguf_gemm_expert_grouped_mma_q5_0",
            Self::Q4K => "gguf_gemm_expert_grouped_mma_q4_k",
            Self::Q5K => "gguf_gemm_expert_grouped_mma_q5_k",
            Self::Q6K => "gguf_gemm_expert_grouped_mma_q6_k",
            Self::Mxfp4 => "gguf_gemm_expert_grouped_mma_mxfp4",
        }
    }
}

const KERNEL_MOE_GROUP: &str = "gguf_moe_group_ids";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct GgufMoeGroupCall<'b> {
    pub(crate) ids: DeviceRange<'b>,
    pub(crate) expert_bounds: DeviceRange<'b>,
    pub(crate) ids_src: DeviceRange<'b>,
    pub(crate) ids_dst: DeviceRange<'b>,
    pub(crate) n_tokens: usize,
    pub(crate) top_k: usize,
    pub(crate) n_expert: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct GgufExpertSwigluCall<'b> {
    pub(crate) quant: MetalQuantType,
    pub(crate) w_gate: DeviceRange<'b>,
    pub(crate) w_up: DeviceRange<'b>,
    pub(crate) ids: DeviceRange<'b>,
    pub(crate) x: DeviceRange<'b>,
    pub(crate) x_per_slot: bool,
    pub(crate) act: DeviceRange<'b>,
    pub(crate) act_slot_stride: usize,
    pub(crate) k: usize,
    pub(crate) rows: usize,
    pub(crate) n_expert: usize,
    pub(crate) n_used: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct GgufGroupedExpertCall<'b> {
    pub(crate) quant: MetalQuantType,
    pub(crate) w_stack: DeviceRange<'b>,
    pub(crate) expert_bounds: DeviceRange<'b>,
    pub(crate) ids_src: DeviceRange<'b>,
    pub(crate) ids_dst: DeviceRange<'b>,
    pub(crate) x: DeviceRange<'b>,
    pub(crate) x_per_slot: bool,
    pub(crate) y: DeviceRange<'b>,
    pub(crate) y_slot_stride: usize,
    pub(crate) y_col_off: usize,
    pub(crate) k: usize,
    pub(crate) rows: usize,
    pub(crate) n_expert: usize,
    pub(crate) n_tokens: usize,
    pub(crate) top_k: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct GgufMatvecCall<'b> {
    pub(crate) shape: DenseGemvShape,
    pub(crate) quant: MetalQuantType,
    pub(crate) w: DeviceRange<'b>,
    pub(crate) x: DeviceRange<'b>,
    pub(crate) y: DeviceRange<'b>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct GgufExpertMatvecCall<'b> {
    pub(crate) quant: MetalQuantType,
    pub(crate) w_stack: DeviceRange<'b>,
    pub(crate) ids: DeviceRange<'b>,
    pub(crate) x: DeviceRange<'b>,
    pub(crate) x_per_slot: bool,
    pub(crate) y: DeviceRange<'b>,
    pub(crate) y_slot_stride: usize,
    pub(crate) k: usize,
    pub(crate) rows: usize,
    pub(crate) n_expert: usize,
    pub(crate) n_used: usize,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct GgufDenseParams {
    m: u32,
    rows: u32,
    cols: u32,
    ld_x: u32,
    ld_y: u32,
    row_bytes: u32,
}

const _: () = assert!(std::mem::size_of::<GgufDenseParams>() == 24);

impl GgufDenseParams {
    fn bytes(self) -> [u8; 24] {
        let mut out = [0u8; 24];
        for (slot, val) in [
            self.m,
            self.rows,
            self.cols,
            self.ld_x,
            self.ld_y,
            self.row_bytes,
        ]
        .into_iter()
        .enumerate()
        {
            out[slot * 4..slot * 4 + 4].copy_from_slice(&val.to_le_bytes());
        }
        out
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct GgufExpertParams {
    rows: u32,
    cols: u32,
    n_expert: u32,
    n_used: u32,
    y_slot_stride: u32,
    x_per_slot: u32,
    row_bytes: u32,
    pad: u32,
}

const _: () = assert!(std::mem::size_of::<GgufExpertParams>() == 32);

impl GgufExpertParams {
    fn bytes(self) -> [u8; 32] {
        let mut out = [0u8; 32];
        for (slot, val) in [
            self.rows,
            self.cols,
            self.n_expert,
            self.n_used,
            self.y_slot_stride,
            self.x_per_slot,
            self.row_bytes,
            self.pad,
        ]
        .into_iter()
        .enumerate()
        {
            out[slot * 4..slot * 4 + 4].copy_from_slice(&val.to_le_bytes());
        }
        out
    }
}

struct DensePlan {
    w: Binding,
    x: Binding,
    y: Binding,
    kernel: &'static str,
    rows_per_tg: usize,
    tile_m: usize,
    tg_size: usize,
    params: GgufDenseParams,
    rows: usize,
    m: usize,
}

struct ExpertPlan {
    w_stack: Binding,
    ids: Binding,
    x: Binding,
    y: Binding,
    kernel: &'static str,
    tg_size: usize,
    params: GgufExpertParams,
    rows: usize,
    n_used: usize,
}

impl MetalContext {
    pub(crate) fn gguf_matvec(&self, call: GgufMatvecCall<'_>) -> Result<(), EngError> {
        let mut frame = self.frame();
        frame.gguf_matvec(call)?;
        frame.drain().map(|_| ())
    }

    pub(crate) fn gguf_matvec_expert(
        &self,
        call: GgufExpertMatvecCall<'_>,
    ) -> Result<(), EngError> {
        let mut frame = self.frame();
        frame.gguf_matvec_expert(call)?;
        frame.drain().map(|_| ())
    }
}

impl Frame {
    pub(crate) fn gguf_matvec(&mut self, call: GgufMatvecCall<'_>) -> Result<(), EngError> {
        self.gguf_matvec_mode(call, MatvecDecodeMode::from_env())
    }

    pub(crate) fn gguf_matvec_mode(
        &mut self,
        call: GgufMatvecCall<'_>,
        mode: MatvecDecodeMode,
    ) -> Result<(), EngError> {
        self.gguf_matvec_mode_with_mma(call, mode, prefill_mma_enabled())
    }

    pub(crate) fn gguf_matvec_mode_with_mma(
        &mut self,
        call: GgufMatvecCall<'_>,
        mode: MatvecDecodeMode,
        use_mma: bool,
    ) -> Result<(), EngError> {
        let shared = self.shared();
        let plan = plan_dense(shared, &call, mode, use_mma)?;
        let kernel = shared.kernel(plan.kernel, SOURCE)?;
        let grid: Grid = [
            plan.rows.div_ceil(plan.rows_per_tg) * plan.tg_size,
            plan.m.div_ceil(plan.tile_m),
            1,
        ];
        self.encode_flagged(
            &kernel,
            &[plan.w, plan.x, plan.y],
            &plan.params.bytes(),
            grid,
            [plan.tg_size, 1, 1],
        )
    }

    pub(crate) fn gguf_matvec_expert(
        &mut self,
        call: GgufExpertMatvecCall<'_>,
    ) -> Result<(), EngError> {
        self.gguf_matvec_expert_mode(call, MatvecDecodeMode::from_env())
    }

    pub(crate) fn gguf_matvec_expert_mode(
        &mut self,
        call: GgufExpertMatvecCall<'_>,
        mode: MatvecDecodeMode,
    ) -> Result<(), EngError> {
        let shared = self.shared();
        let plan = plan_expert(shared, &call, mode)?;
        let kernel = shared.kernel(plan.kernel, SOURCE)?;
        let grid: Grid = [
            plan.rows.div_ceil(ROWS_PER_THREADGROUP) * plan.tg_size,
            plan.n_used,
            1,
        ];
        self.encode_flagged(
            &kernel,
            &[plan.w_stack, plan.ids, plan.x, plan.y],
            &plan.params.bytes(),
            grid,
            [plan.tg_size, 1, 1],
        )
    }

    /// Fused routed-expert `act = silu(w_gate * x) * (w_up * x)` for decode (`NR = 1`, 256 threads/TG).
    pub(crate) fn gguf_matvec_expert_swiglu(
        &mut self,
        call: GgufExpertSwigluCall<'_>,
    ) -> Result<(), EngError> {
        let shared = self.shared();
        if call.rows == 0
            || call.rows > GEMV_MAX_ROWS
            || call.k == 0
            || call.k > GEMV_MAX_COLS
            || call.n_expert == 0
            || call.n_used == 0
            || call.n_used > call.n_expert
            || call.act_slot_stride < call.rows
            || call.act_slot_stride > GEMV_MAX_LD
        {
            return Err(EngError::BadRequest(format!(
                "invalid Metal GGUF fused expert SwiGLU geometry: rows={}, k={}, n_expert={}, n_used={}, act_slot_stride={}",
                call.rows, call.k, call.n_expert, call.n_used, call.act_slot_stride
            )));
        }
        let Some(row_bytes) = call.quant.row_bytes(call.k) else {
            return Err(EngError::BadRequest(format!(
                "Metal {:?} fused expert SwiGLU requires k multiple of {}, got {}",
                call.quant,
                call.quant.block_size(),
                call.k
            )));
        };
        let w_need = call
            .rows
            .checked_mul(call.n_expert)
            .and_then(|total| total.checked_mul(row_bytes))
            .ok_or_else(|| {
                EngError::BadRequest("Metal fused expert stack size overflows".to_owned())
            })?;
        let ids_need = call
            .n_used
            .checked_mul(VALUE_BYTES)
            .ok_or_else(|| EngError::BadRequest("Metal fused expert ids overflow".to_owned()))?;
        let x_rows = if call.x_per_slot { call.n_used } else { 1 };
        let x_need = x_rows
            .checked_mul(call.k)
            .and_then(|v| v.checked_mul(VALUE_BYTES))
            .ok_or_else(|| EngError::BadRequest("Metal fused expert x overflow".to_owned()))?;
        let act_need = call
            .act_slot_stride
            .checked_mul(call.n_used - 1)
            .and_then(|v| v.checked_add(call.rows))
            .and_then(|v| v.checked_mul(VALUE_BYTES))
            .ok_or_else(|| EngError::BadRequest("Metal fused expert act overflow".to_owned()))?;
        require_range(shared, "w_gate", &call.w_gate, w_need, RANGE_ALIGN)?;
        require_range(shared, "w_up", &call.w_up, w_need, RANGE_ALIGN)?;
        require_range(shared, "ids", &call.ids, ids_need, RANGE_ALIGN)?;
        require_range(shared, "x", &call.x, x_need, RANGE_ALIGN)?;
        require_range(shared, "act", &call.act, act_need, RANGE_ALIGN)?;
        if overlaps(&call.act, &call.w_gate)
            || overlaps(&call.act, &call.w_up)
            || overlaps(&call.act, &call.ids)
            || overlaps(&call.act, &call.x)
        {
            return Err(EngError::BadRequest(
                "the Metal fused expert SwiGLU output overlaps an input range".to_owned(),
            ));
        }
        let params = GgufExpertParams {
            rows: call.rows as u32,
            cols: call.k as u32,
            n_expert: call.n_expert as u32,
            n_used: call.n_used as u32,
            y_slot_stride: call.act_slot_stride as u32,
            x_per_slot: u32::from(call.x_per_slot),
            row_bytes: row_bytes as u32,
            pad: 0,
        };
        let tg_size = 256usize;
        let kernel = shared.kernel(call.quant.expert_swiglu_kernel(), SOURCE)?;
        let grid: Grid = [
            call.rows.div_ceil(ROWS_PER_THREADGROUP) * tg_size,
            call.n_used,
            1,
        ];
        self.encode_flagged(
            &kernel,
            &[
                call.w_gate.binding(),
                call.w_up.binding(),
                call.ids.binding(),
                call.x.binding(),
                call.act.binding(),
            ],
            &params.bytes(),
            grid,
            [tg_size, 1, 1],
        )
    }

    pub(crate) fn gguf_moe_group_ids(
        &mut self,
        call: GgufMoeGroupCall<'_>,
    ) -> Result<(), EngError> {
        let shared = self.shared();
        if call.n_tokens == 0
            || call.top_k == 0
            || call.n_expert == 0
            || call.n_expert > MOE_MAX_EXPERTS
        {
            return Err(EngError::BadRequest(format!(
                "invalid Metal GGUF MoE group shape: n_tokens={} top_k={} n_expert={}",
                call.n_tokens, call.top_k, call.n_expert
            )));
        }
        let n_slots = call
            .n_tokens
            .checked_mul(call.top_k)
            .ok_or_else(|| EngError::BadRequest("Metal GGUF MoE slots overflow".to_owned()))?;
        let slot_bytes = n_slots
            .checked_mul(VALUE_BYTES)
            .ok_or_else(|| EngError::BadRequest("Metal GGUF MoE slot bytes overflow".to_owned()))?;
        let max_tiles = moe_max_work_tiles(call.n_expert, n_slots);
        let bounds_bytes = moe_bounds_u32_len(call.n_expert, n_slots)?
            .checked_mul(VALUE_BYTES)
            .ok_or_else(|| {
                EngError::BadRequest("Metal GGUF MoE bounds bytes overflow".to_owned())
            })?;
        require_range(shared, "ids", &call.ids, slot_bytes, RANGE_ALIGN)?;
        require_range(
            shared,
            "expert_bounds",
            &call.expert_bounds,
            bounds_bytes,
            RANGE_ALIGN,
        )?;
        require_range(shared, "ids_src", &call.ids_src, slot_bytes, RANGE_ALIGN)?;
        require_range(shared, "ids_dst", &call.ids_dst, slot_bytes, RANGE_ALIGN)?;
        for out_r in [call.expert_bounds, call.ids_src, call.ids_dst] {
            if overlaps(&out_r, &call.ids) {
                return Err(EngError::BadRequest(
                    "Metal GGUF MoE group output overlaps ids".to_owned(),
                ));
            }
        }
        if overlaps(&call.expert_bounds, &call.ids_src)
            || overlaps(&call.expert_bounds, &call.ids_dst)
            || overlaps(&call.ids_src, &call.ids_dst)
        {
            return Err(EngError::BadRequest(
                "Metal GGUF MoE group outputs overlap".to_owned(),
            ));
        }
        let mut params = [0u8; 16];
        for (slot, val) in [
            call.n_tokens as u32,
            call.top_k as u32,
            call.n_expert as u32,
            max_tiles as u32,
        ]
        .into_iter()
        .enumerate()
        {
            params[slot * 4..slot * 4 + 4].copy_from_slice(&val.to_le_bytes());
        }
        let kernel = shared.kernel(KERNEL_MOE_GROUP, SOURCE)?;
        self.encode_flagged(
            &kernel,
            &[
                call.ids.binding(),
                call.expert_bounds.binding(),
                call.ids_src.binding(),
                call.ids_dst.binding(),
            ],
            &params,
            [MOE_GROUP_THREADGROUP, 1, 1],
            [MOE_GROUP_THREADGROUP, 1, 1],
        )
    }

    pub(crate) fn gguf_matvec_expert_grouped(
        &mut self,
        call: GgufGroupedExpertCall<'_>,
    ) -> Result<(), EngError> {
        self.gguf_matvec_expert_grouped_with_mma(call, prefill_mma_enabled())
    }

    pub(crate) fn gguf_matvec_expert_grouped_with_mma(
        &mut self,
        call: GgufGroupedExpertCall<'_>,
        use_mma: bool,
    ) -> Result<(), EngError> {
        let shared = self.shared();
        if call.rows == 0
            || call.rows > GEMV_MAX_ROWS
            || call.k == 0
            || call.k > GEMV_MAX_COLS
            || call.n_expert == 0
            || call.n_expert > MOE_MAX_EXPERTS
            || call.n_tokens == 0
            || call.top_k == 0
            || call
                .y_col_off
                .checked_add(call.rows)
                .is_none_or(|end| end > call.y_slot_stride)
            || call.y_slot_stride > GEMV_MAX_LD
        {
            return Err(EngError::BadRequest(format!(
                "invalid Metal GGUF grouped expert geometry: rows={} k={} n_expert={} n_tokens={} top_k={}",
                call.rows, call.k, call.n_expert, call.n_tokens, call.top_k
            )));
        }
        let Some(row_bytes) = call.quant.row_bytes(call.k) else {
            return Err(EngError::BadRequest(format!(
                "Metal {:?} grouped expert requires k multiple of {}, got {}",
                call.quant,
                call.quant.block_size(),
                call.k
            )));
        };
        let n_slots = call.n_tokens.checked_mul(call.top_k).ok_or_else(|| {
            EngError::BadRequest("Metal grouped expert slots overflow".to_owned())
        })?;
        let w_need = call
            .rows
            .checked_mul(call.n_expert)
            .and_then(|v| v.checked_mul(row_bytes))
            .ok_or_else(|| {
                EngError::BadRequest("Metal grouped expert w_stack overflow".to_owned())
            })?;
        let max_tiles = moe_max_work_tiles(call.n_expert, n_slots);
        let bounds_u32 = if use_mma {
            moe_bounds_u32_len(call.n_expert, n_slots)?
        } else {
            call.n_expert + 1
        };
        let bounds_need = bounds_u32.checked_mul(VALUE_BYTES).ok_or_else(|| {
            EngError::BadRequest("Metal grouped expert bounds overflow".to_owned())
        })?;
        let idx_need = n_slots * VALUE_BYTES;
        let x_rows = if call.x_per_slot {
            n_slots
        } else {
            call.n_tokens
        };
        let x_need = x_rows
            .checked_mul(call.k)
            .and_then(|v| v.checked_mul(VALUE_BYTES))
            .ok_or_else(|| EngError::BadRequest("Metal grouped expert x overflow".to_owned()))?;
        let y_need = (n_slots - 1)
            .checked_mul(call.y_slot_stride)
            .and_then(|v| v.checked_add(call.y_col_off + call.rows))
            .and_then(|v| v.checked_mul(VALUE_BYTES))
            .ok_or_else(|| EngError::BadRequest("Metal grouped expert y overflow".to_owned()))?;
        require_range(shared, "w_stack", &call.w_stack, w_need, RANGE_ALIGN)?;
        require_range(
            shared,
            "expert_bounds",
            &call.expert_bounds,
            bounds_need,
            RANGE_ALIGN,
        )?;
        require_range(shared, "ids_src", &call.ids_src, idx_need, RANGE_ALIGN)?;
        require_range(shared, "ids_dst", &call.ids_dst, idx_need, RANGE_ALIGN)?;
        require_range(shared, "x", &call.x, x_need, RANGE_ALIGN)?;
        require_range(shared, "y", &call.y, y_need, RANGE_ALIGN)?;
        for inp in [
            call.w_stack,
            call.expert_bounds,
            call.ids_src,
            call.ids_dst,
            call.x,
        ] {
            if overlaps(&call.y, &inp) {
                return Err(EngError::BadRequest(
                    "Metal grouped expert y overlaps an input range".to_owned(),
                ));
            }
        }
        let mut params = [0u8; 32];
        for (slot, val) in [
            call.rows as u32,
            call.k as u32,
            call.n_expert as u32,
            call.y_slot_stride as u32,
            call.y_col_off as u32,
            u32::from(call.x_per_slot),
            row_bytes as u32,
            max_tiles as u32,
        ]
        .into_iter()
        .enumerate()
        {
            params[slot * 4..slot * 4 + 4].copy_from_slice(&val.to_le_bytes());
        }
        let (kernel_name, rows_per_tg, tg_size, grid_y) = if use_mma {
            (
                call.quant.grouped_expert_mma_kernel(),
                GROUPED_MMA_ROWS_PER_THREADGROUP,
                GROUPED_MMA_THREADGROUP,
                max_tiles,
            )
        } else {
            (
                call.quant.grouped_expert_kernel(),
                ROWS_PER_THREADGROUP,
                THREADGROUP,
                call.n_expert,
            )
        };
        let kernel = shared.kernel(kernel_name, SOURCE)?;
        let grid: Grid = [call.rows.div_ceil(rows_per_tg) * tg_size, grid_y, 1];
        self.encode_flagged(
            &kernel,
            &[
                call.w_stack.binding(),
                call.expert_bounds.binding(),
                call.ids_src.binding(),
                call.ids_dst.binding(),
                call.x.binding(),
                call.y.binding(),
            ],
            &params,
            grid,
            [tg_size, 1, 1],
        )
    }
}

fn plan_dense(
    shared: &Shared,
    call: &GgufMatvecCall<'_>,
    mode: MatvecDecodeMode,
    use_mma: bool,
) -> Result<DensePlan, EngError> {
    let DenseGemvShape {
        m,
        rows,
        cols,
        ld_x,
        ld_y,
    } = call.shape;
    if m == 0
        || m > GEMV_MAX_M
        || rows == 0
        || rows > GEMV_MAX_ROWS
        || cols == 0
        || cols > GEMV_MAX_COLS
        || ld_x < cols
        || ld_x > GEMV_MAX_LD
        || ld_y < rows
        || ld_y > GEMV_MAX_LD
    {
        return Err(EngError::BadRequest(format!(
            "invalid Metal GGUF matvec geometry: {:?}",
            call.shape
        )));
    }
    let Some(row_bytes) = call.quant.row_bytes(cols) else {
        return Err(EngError::BadRequest(format!(
            "Metal {:?} matvec requires cols to be a positive multiple of {}, got {cols}",
            call.quant,
            call.quant.block_size()
        )));
    };
    let w_need = row_bytes.checked_mul(rows).ok_or_else(|| {
        EngError::BadRequest("Metal GGUF matvec weight size overflows".to_owned())
    })?;
    let x_need = (m - 1)
        .checked_mul(ld_x)
        .and_then(|v| v.checked_add(cols))
        .and_then(|v| v.checked_mul(VALUE_BYTES))
        .ok_or_else(|| EngError::BadRequest("Metal GGUF matvec x size overflows".to_owned()))?;
    let y_need = (m - 1)
        .checked_mul(ld_y)
        .and_then(|v| v.checked_add(rows))
        .and_then(|v| v.checked_mul(VALUE_BYTES))
        .ok_or_else(|| EngError::BadRequest("Metal GGUF matvec y size overflows".to_owned()))?;
    require_range(shared, "weight", &call.w, w_need, RANGE_ALIGN)?;
    require_range(shared, "activation", &call.x, x_need, RANGE_ALIGN)?;
    require_range(shared, "result", &call.y, y_need, RANGE_ALIGN)?;
    if overlaps(&call.y, &call.w) || overlaps(&call.y, &call.x) {
        return Err(EngError::BadRequest(
            "the Metal GGUF matvec result range overlaps weight or activation".to_owned(),
        ));
    }
    let (kernel, rows_per_tg, tile_m, tg_size) = call.quant.dense_kernel(m, rows, mode, use_mma);
    Ok(DensePlan {
        w: call.w.binding(),
        x: call.x.binding(),
        y: call.y.binding(),
        kernel,
        rows_per_tg,
        tile_m,
        tg_size,
        params: GgufDenseParams {
            m: m as u32,
            rows: rows as u32,
            cols: cols as u32,
            ld_x: ld_x as u32,
            ld_y: ld_y as u32,
            row_bytes: row_bytes as u32,
        },
        rows,
        m,
    })
}

fn plan_expert(
    shared: &Shared,
    call: &GgufExpertMatvecCall<'_>,
    mode: MatvecDecodeMode,
) -> Result<ExpertPlan, EngError> {
    if call.rows == 0
        || call.rows > GEMV_MAX_ROWS
        || call.k == 0
        || call.k > GEMV_MAX_COLS
        || call.n_expert == 0
        || call.n_used == 0
        || call.n_used > call.n_expert
        || call.y_slot_stride < call.rows
        || call.y_slot_stride > GEMV_MAX_LD
    {
        return Err(EngError::BadRequest(format!(
            "invalid Metal GGUF expert matvec geometry: rows={}, k={}, n_expert={}, n_used={}, y_slot_stride={}",
            call.rows, call.k, call.n_expert, call.n_used, call.y_slot_stride
        )));
    }
    let Some(row_bytes) = call.quant.row_bytes(call.k) else {
        return Err(EngError::BadRequest(format!(
            "Metal {:?} expert matvec requires k to be a positive multiple of {}, got {}",
            call.quant,
            call.quant.block_size(),
            call.k
        )));
    };
    let w_need = call
        .rows
        .checked_mul(call.n_expert)
        .and_then(|total| total.checked_mul(row_bytes))
        .ok_or_else(|| EngError::BadRequest("Metal GGUF expert stack size overflows".to_owned()))?;
    let ids_need = call
        .n_used
        .checked_mul(VALUE_BYTES)
        .ok_or_else(|| EngError::BadRequest("Metal GGUF expert ids size overflows".to_owned()))?;
    let x_rows = if call.x_per_slot { call.n_used } else { 1 };
    let x_need = x_rows
        .checked_mul(call.k)
        .and_then(|v| v.checked_mul(VALUE_BYTES))
        .ok_or_else(|| EngError::BadRequest("Metal GGUF expert x size overflows".to_owned()))?;
    let y_need = call
        .y_slot_stride
        .checked_mul(call.n_used - 1)
        .and_then(|v| v.checked_add(call.rows))
        .and_then(|v| v.checked_mul(VALUE_BYTES))
        .ok_or_else(|| EngError::BadRequest("Metal GGUF expert y size overflows".to_owned()))?;
    require_range(shared, "w_stack", &call.w_stack, w_need, RANGE_ALIGN)?;
    require_range(shared, "ids", &call.ids, ids_need, RANGE_ALIGN)?;
    require_range(shared, "x", &call.x, x_need, RANGE_ALIGN)?;
    require_range(shared, "y", &call.y, y_need, RANGE_ALIGN)?;
    if overlaps(&call.y, &call.w_stack)
        || overlaps(&call.y, &call.ids)
        || overlaps(&call.y, &call.x)
    {
        return Err(EngError::BadRequest(
            "the Metal GGUF expert result range overlaps w_stack, ids or x".to_owned(),
        ));
    }
    let (kernel, tg_size) = call.quant.expert_kernel(mode);
    Ok(ExpertPlan {
        w_stack: call.w_stack.binding(),
        ids: call.ids.binding(),
        x: call.x.binding(),
        y: call.y.binding(),
        kernel,
        tg_size,
        params: GgufExpertParams {
            rows: call.rows as u32,
            cols: call.k as u32,
            n_expert: call.n_expert as u32,
            n_used: call.n_used as u32,
            y_slot_stride: call.y_slot_stride as u32,
            x_per_slot: u32::from(call.x_per_slot),
            row_bytes: row_bytes as u32,
            pad: 0,
        },
        rows: call.rows,
        n_used: call.n_used,
    })
}
