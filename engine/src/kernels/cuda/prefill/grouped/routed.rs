//! One routed (grouped, per-expert) GEMM of a MoE stage, for any family: selects the in-house
//! Ampere INT8 Tensor Core grouped GEMM (`gemm_q_mmid`, reading universal packed Q8_1 columns
//! quantized on demand) on Ampere+ for supported types with `k % 256 == 0`, and falls back to the
//! in-house dequantizing grouped GEMM (`gemm_dq_mmid`, reading FP32 activation rows directly) for
//! pre-Ampere GPUs, off-grid `k`, and dequantizing-only quant types.

use super::{DqMmidCall, GroupedWeight, grouped_dq_serves};
use crate::EngError;
use crate::kernels::cuda::prefill::gemm_q::{
    GemmQIds, GemmQMmidCall, GemmQQuantizeGatherCall, GemmQType,
};
use crate::kernels::cuda::resident::matvec_q::QuantType;
use crate::kernels::cuda::{CudaContext, DeviceRange, DeviceStream, NativeWeight};

/// The [`GroupedWeight`] of one routed stack: the whole stack buffer, its type, `k` values per
/// expert row, the expert's `n` rows, and the per-expert byte stride derived from the type.
pub(crate) fn routed_weight<'a>(
    stack: &'a NativeWeight,
    k: usize,
    n: usize,
) -> Result<GroupedWeight<'a, QuantType>, EngError> {
    let quant = stack.quant();
    let stride_bytes = quant.weight_bytes(n, k).ok_or_else(|| {
        EngError::BadRequest(format!(
            "routed stack: the {quant:?} stride of {n} rows of {k} values overflows"
        ))
    })?;
    Ok(GroupedWeight {
        base: stack.buffer().range(0, stack.buffer().bytes())?,
        ty: quant,
        k,
        n,
        stride_bytes,
    })
}

/// Tracks whether a shared universal Q8_1 activation buffer has already been quantized for the
/// current stage. All five `gemm_q` weight formats read the same packed Q8_1 layout, so at most
/// one quantize launch runs per stage regardless of mixed weight types.
#[derive(Default)]
pub(crate) struct Q8Cursor(std::cell::Cell<bool>);

impl Q8Cursor {
    /// Runs `quantize` unless the buffer already holds quantized activations for this stage.
    pub(crate) fn ensure(
        &self,
        quantize: impl FnOnce() -> Result<(), EngError>,
    ) -> Result<(), EngError> {
        if !self.0.get() {
            quantize()?;
            self.0.set(true);
        }
        Ok(())
    }

    /// Records that the buffer already holds valid quantized activations for this stage.
    #[cfg(test)]
    pub(crate) fn note(&self) {
        self.0.set(true);
    }
}

/// How the universal Q8_1 columns of a routed stage are built when a stack uses `gemm_q_mmid`.
pub(crate) struct RoutedQuant<'q> {
    pub(crate) ids: &'q GemmQIds<'q>,
    pub(crate) cursor: Q8Cursor,
}

/// What one routed GEMM of a stage reads: `gemm_q_mmid` reads the Q8_1 columns `q8` (built on
/// demand), while `gemm_dq_mmid` reads the FP32 `rows` directly (token rows for gate/up when
/// `!per_slot`, or slot rows for down when `per_slot`).
pub(crate) struct RoutedX<'a, 'q> {
    pub(crate) q8: DeviceRange<'a>,
    pub(crate) rows: DeviceRange<'a>,
    pub(crate) row_stride: usize,
    pub(crate) per_slot: bool,
    pub(crate) quant: RoutedQuant<'q>,
}

/// Whether the Ampere INT8 Tensor Core grouped GEMM serves `weight` on `ctx`.
fn gemm_q_serves_weight(ctx: &CudaContext, weight: &NativeWeight) -> bool {
    if !ctx.is_ampere().unwrap_or(false) {
        return false;
    }
    let (quant, k) = (weight.quant(), weight.k());
    let Some(ty) = GemmQType::of(quant) else {
        return false;
    };
    if ty == GemmQType::Q5K && !crate::kernels::cuda::prefill::gemm_q::q5k_prefill_enabled() {
        return false;
    }
    if !ty.prefill_k_valid(ctx, k) {
        return false;
    }
    let n = weight.n_rows() / weight.experts().unwrap_or(1);
    let Some(stride) = ty.weight_bytes(n, k) else {
        return false;
    };
    if !stride.is_multiple_of(16) {
        return false;
    }
    ty.weight_bytes(weight.n_rows(), k)
        .is_some_and(|need| weight.buffer().bytes() >= need)
}

/// Whether `weight` takes the dequantizing grouped GEMM on `ctx`: dequantizing-only types,
/// pre-Ampere GPUs, off-grid `k`, or unaligned expert strides.
fn takes_dq(ctx: &CudaContext, weight: &NativeWeight) -> bool {
    let quant = weight.quant();
    quant.uses_dequantizing_gemm()
        || (!gemm_q_serves_weight(ctx, weight) && grouped_dq_serves(quant))
}

/// Whether a routed GEMM serves the stack `weight` on any supported CUDA device.
pub(crate) fn routed_serves(weight: &NativeWeight) -> bool {
    let quant = weight.quant();
    let k = weight.k();
    let unit = quant.block_size().max(64);
    grouped_dq_serves(quant)
        && k > 0
        && k.is_multiple_of(unit)
        && quant
            .weight_bytes(weight.n_rows(), k)
            .is_some_and(|need| weight.buffer().bytes() >= need)
}

/// One routed GEMM of `weight` over `ids`: `gemm_q_mmid` on Ampere+ for supported types on the
/// 256-value `k` grid, and `gemm_dq_mmid` otherwise. `dst` receives the FP32 slot rows at stride
/// `ld`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn routed_gemm(
    ctx: &CudaContext,
    stream: &DeviceStream,
    weight: &NativeWeight,
    ids: &GemmQIds<'_>,
    x: &RoutedX<'_, '_>,
    ld: usize,
    dst: DeviceRange<'_>,
) -> Result<(), EngError> {
    let n = weight.n_rows() / weight.experts().unwrap_or(1);
    let routed = routed_weight(weight, weight.k(), n)?;
    if takes_dq(ctx, weight) {
        ctx.gemm_dq_mmid(
            stream,
            DqMmidCall {
                shape: ids.shape(),
                weight: routed,
                ids,
                x: x.rows,
                x_row_stride: x.row_stride,
                x_per_slot: x.per_slot,
                y: dst,
                ld,
                col_tile: 0,
            },
        )
    } else {
        let q_shape = x.quant.ids.shape();
        let x_div = if x.per_slot { 1 } else { q_shape.top_k };
        let src_rows = if x.per_slot {
            q_shape.total_cols()
        } else {
            q_shape.m
        };
        x.quant.cursor.ensure(|| {
            ctx.gemm_q_quantize_gather(
                stream,
                x.quant.ids,
                GemmQQuantizeGatherCall {
                    k: weight.k(),
                    row_stride: x.row_stride,
                    x_div,
                    src_rows,
                    x: x.rows,
                    y: x.q8,
                },
            )
        })?;
        let ty = GemmQType::of(routed.ty).ok_or_else(|| {
            EngError::BadRequest(format!("routed_gemm: {:?} has no gemm_q case", routed.ty))
        })?;
        ctx.gemm_q_mmid(
            stream,
            ids,
            GemmQMmidCall {
                ty,
                k: routed.k,
                n: routed.n,
                expert_stride: routed.stride_bytes,
                ld,
                col_off: 0,
                w: routed.base,
                y: x.q8,
                dst,
                y_scale: None,
            },
        )
    }
}
