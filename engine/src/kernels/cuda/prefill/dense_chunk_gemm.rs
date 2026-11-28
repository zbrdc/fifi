//! The dense prompt-chunk GEMM of a family whose weights rest as the file's native blocks: the
//! packed Q8_1 input buffer and the stream-k fixup range the shared `gemm_q` kernel needs, and
//! the two calls that use them. A family keeps one of these beside its weights and runs a chunk's
//! projections through [`Self::input`] (once per activation) and [`Self::project`] (once per
//! weight).

use crate::EngError;
use crate::kernels::cuda::context::{CudaContext, DeviceBuffer, DeviceRange, DeviceStream};
use crate::kernels::cuda::prefill::gemm_dq::GemmDqTypedCall;
use crate::kernels::cuda::prefill::gemm_q::{
    GemmQDenseNativeCall, GemmQQuantizeCall, GemmQType, check_dense_rules, dense_takes,
    gemm_q_act_bytes, gemm_q_dense_needs,
};
use crate::kernels::cuda::resident::matvec_q::QuantType;
use crate::kernels::cuda::{BorrowedNativeWeight, NativeBlocks, NativeWeight};
use crate::weights::GgufType;

/// The most bytes the stream-k fixup range takes on any device (132 SMs of 128 x 128 floats +
/// aligned sync flags).
const FIXUP_CAP_BYTES: usize = 16 << 20;

pub(crate) struct DenseChunkGemm {
    input: DeviceBuffer,
    fixup: DeviceBuffer,
}

impl DenseChunkGemm {
    /// The device bytes of a gemm over activations of up to `k_max` values and `max_cols` rows,
    /// for the admission to charge before anything is allocated.
    pub(crate) fn bytes(k_max: usize, max_cols: usize) -> Option<u64> {
        Some((gemm_q_act_bytes(k_max, max_cols).ok()? + FIXUP_CAP_BYTES) as u64)
    }

    pub(crate) fn new(ctx: &CudaContext, k_max: usize, max_cols: usize) -> Result<Self, EngError> {
        if !ctx.is_ampere()? {
            return Err(EngError::BadRequest(
                "dense chunk GEMM requires Ampere (sm_80+)".to_owned(),
            ));
        }
        Ok(Self {
            input: ctx.allocate(gemm_q_act_bytes(k_max, max_cols)?)?,
            fixup: ctx.allocate(ctx.gemm_q_fixup_bytes()?)?,
        })
    }

    /// Quantizes the `m` f32 rows `x` of `weight.k()` values into the universal Q8_1 input of
    /// the [`Self::project`] calls that follow.
    pub(crate) fn input(
        &self,
        ctx: &CudaContext,
        stream: &DeviceStream,
        weight: &NativeWeight,
        x: DeviceRange<'_>,
        m: usize,
    ) -> Result<(), EngError> {
        ctx.gemm_q_quantize(
            stream,
            GemmQQuantizeCall {
                k: weight.k(),
                row_stride: weight.k(),
                m,
                x,
                y: self.input.range(0, self.input.bytes())?,
            },
        )
    }

    /// Writes the `m` rows of `weight.n_rows()` f32 outputs of the last [`Self::input`] into `y`,
    /// row after row.
    pub(crate) fn project(
        &self,
        ctx: &CudaContext,
        stream: &DeviceStream,
        weight: &NativeWeight,
        m: usize,
        y: DeviceRange<'_>,
    ) -> Result<(), EngError> {
        ctx.gemm_q_dense_native(
            stream,
            GemmQDenseNativeCall {
                weight,
                w_seg: None,
                m,
                q8_1: self.input.range(0, self.input.bytes())?,
                dst: y,
                ld: weight.n_rows(),
                col_off: 0,
                fixup: self.fixup.range(0, self.fixup.bytes())?,
            },
        )
    }
}

/// The prompt-chunk GEMM of a family whose chunk rows pack several activation planes and whose
/// weights rest as native blocks in its own buffers: one universal Q8_1 input per plane and the
/// stream-k fixup range on Ampere+, falling back to `gemm_dq` on pre-Ampere devices.
#[derive(Default)]
pub(crate) struct PlaneGemm {
    fixup: Option<DeviceBuffer>,
    inputs: Vec<(usize, DeviceBuffer)>,
}

/// One projection of [`PlaneGemm::project`]: `weight` over the rows of activation plane `plane`
/// at `x` (`ld_x` floats apart), written to `y` (`ld_y` floats apart).
pub(crate) struct PlaneProjection<'a> {
    pub(crate) weight: BorrowedNativeWeight<'a>,
    pub(crate) plane: usize,
    pub(crate) x: DeviceRange<'a>,
    pub(crate) y: DeviceRange<'a>,
    pub(crate) ld_x: usize,
    pub(crate) ld_y: usize,
}

impl PlaneGemm {
    /// The weight of `rows` rows of `cols` values of `ty` at the start of `codes`, when the GEMM
    /// has a case for its type and shape over `m` rows and the rows at `x` are whole 16-byte
    /// copies.
    pub(crate) fn weight<'a>(
        codes: DeviceRange<'a>,
        ty: GgufType,
        [rows, cols]: [usize; 2],
        (m, x, ld_x): (usize, &DeviceRange<'_>, usize),
        ld_y: usize,
    ) -> Option<BorrowedNativeWeight<'a>> {
        let quant = QuantType::from_gguf(ty).filter(|&quant| dense_takes(quant))?;
        let gemm_ty = GemmQType::of(quant)?;
        let aligned = codes.offset().is_multiple_of(16)
            && x.offset().is_multiple_of(16)
            && ld_x.is_multiple_of(4);
        if !aligned || check_dense_rules(gemm_ty, cols, rows, m, ld_y, 0, false).is_err() {
            return None;
        }
        let need = gemm_q_dense_needs(gemm_ty, cols, rows, m, ld_y, 0).ok()?;
        if codes.bytes() < need.w {
            return None;
        }
        BorrowedNativeWeight::new(codes, quant, cols, rows).ok()
    }

    /// Queues `calls` over `m` rows on `stream`: on Ampere+, each activation plane is quantized
    /// to universal Q8_1 once and read by every `gemm_q` projection over that plane; on
    /// pre-Ampere GPUs, each projection runs directly through `gemm_dq`.
    pub(crate) fn project(
        &mut self,
        ctx: &CudaContext,
        stream: &DeviceStream,
        calls: &[PlaneProjection<'_>],
        m: usize,
    ) -> Result<(), EngError> {
        if !ctx.is_ampere()? {
            for call in calls {
                let w_bytes = call
                    .weight
                    .quant()
                    .weight_bytes(call.weight.n_rows(), call.weight.k())
                    .ok_or_else(|| {
                        EngError::BadRequest("the plane GEMM weight size overflows".to_owned())
                    })?;
                let w = call.weight.buffer().range(call.weight.offset(), w_bytes)?;
                ctx.gemm_dq(
                    stream,
                    call.weight.quant(),
                    GemmDqTypedCall {
                        w,
                        x: call.x,
                        y: call.y,
                        k: call.weight.k(),
                        rows: call.weight.n_rows(),
                        ncols: m,
                        x_col_stride: call.ld_x,
                        y_col_stride: call.ld_y,
                        x_f32: true,
                    },
                )?;
            }
            return Ok(());
        }
        if self.fixup.is_none() {
            self.fixup = Some(ctx.allocate(ctx.gemm_q_fixup_bytes()?)?);
        }
        let mut quantized = Vec::new();
        for call in calls {
            let key = call.plane;
            let need = gemm_q_act_bytes(call.weight.k(), m)?;
            let index = match self.inputs.iter().position(|(held, _)| *held == key) {
                Some(index) if self.inputs[index].1.bytes() >= need => index,
                Some(index) => {
                    self.inputs[index].1 = ctx.allocate(need)?;
                    index
                }
                None => {
                    self.inputs.push((key, ctx.allocate(need)?));
                    self.inputs.len() - 1
                }
            };
            let input = &self.inputs[index].1;
            let q8_1 = input.range(0, input.bytes())?;
            if !quantized.contains(&key) {
                ctx.gemm_q_quantize(
                    stream,
                    GemmQQuantizeCall {
                        k: call.weight.k(),
                        row_stride: call.ld_x,
                        m,
                        x: call.x,
                        y: q8_1,
                    },
                )?;
                quantized.push(key);
            }
            let fixup = self.fixup.as_ref().ok_or_else(|| {
                EngError::BadRequest("the plane GEMM lost its fixup range".to_owned())
            })?;
            ctx.gemm_q_dense_native(
                stream,
                GemmQDenseNativeCall {
                    weight: &call.weight,
                    w_seg: None,
                    m,
                    q8_1,
                    dst: call.y,
                    ld: call.ld_y,
                    col_off: 0,
                    fixup: fixup.range(0, fixup.bytes())?,
                },
            )?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests;
