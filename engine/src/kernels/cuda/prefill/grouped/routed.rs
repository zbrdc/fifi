//! One routed (grouped, per-expert) GEMM of a MoE stage, for any family: selects the in-house
//! Ampere INT8 Tensor Core grouped GEMM (`gemm_q_mmid`, reading universal packed Q8_1 columns
//! quantized on demand) on Ampere+ for all prefill-eligible formats (standard and codebook/2-bit
//! formats via [`GemmQType::of_prefill`], respecting `FIFI_CUDA_GEMM_Q_CODEBOOK=0` and
//! `FIFI_CUDA_GEMM_Q_Q5K=0` rollbacks) when `k` sits on the format's grid and each expert's byte
//! stride is 16-byte aligned, and falls back to the in-house dequantizing grouped GEMM
//! (`gemm_dq_mmid`, reading FP32 activation rows directly) for pre-Ampere GPUs, off-grid `k`,
//! unaligned expert strides, rolled-back formats, and dequantizing-only quant types.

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
/// current stage. All prefill-eligible `gemm_q` weight formats (standard and codebook/2-bit) read
/// the same packed Q8_1 layout, so at most one quantize launch runs per stage regardless of mixed
/// weight types.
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

/// Pure eligibility check for dispatching a routed stack to Ampere INT8 `gemm_q_mmid`.
fn routed_gemm_q_type_for(
    is_ampere: bool,
    ty: Option<GemmQType>,
    k_valid: bool,
    n_rows: usize,
    experts: usize,
    k: usize,
    buf_bytes: usize,
) -> Option<GemmQType> {
    if !is_ampere || !k_valid || experts == 0 || !n_rows.is_multiple_of(experts) {
        return None;
    }
    let ty = ty?;
    let n = n_rows / experts;
    if n == 0 {
        return None;
    }
    let stride = ty.weight_bytes(n, k)?;
    if !stride.is_multiple_of(16) {
        return None;
    }
    let need = ty.weight_bytes(n_rows, k)?;
    (buf_bytes >= need).then_some(ty)
}

/// The Ampere INT8 Tensor Core grouped GEMM type serving `weight` on `ctx`, or `None` when
/// `weight` must fall back to `gemm_dq_mmid` (pre-Ampere, rolled-back/dequantizing-only format,
/// off-grid `k`, or unaligned expert stride).
fn gemm_q_weight_type(ctx: &CudaContext, weight: &NativeWeight) -> Option<GemmQType> {
    let is_ampere = ctx.is_ampere().unwrap_or(false);
    let (quant, k) = (weight.quant(), weight.k());
    let ty = GemmQType::of_prefill(quant);
    let k_valid = ty.is_some_and(|t| t.prefill_k_valid(ctx, k));
    routed_gemm_q_type_for(
        is_ampere,
        ty,
        k_valid,
        weight.n_rows(),
        weight.experts().unwrap_or(1),
        k,
        weight.buffer().bytes(),
    )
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

/// One routed GEMM of `weight` over `ids`: `gemm_q_mmid` on Ampere+ for prefill-eligible formats
/// on their `k` grid with 16-byte-aligned expert strides, and `gemm_dq_mmid` otherwise. `dst`
/// receives the FP32 slot rows at stride `ld`.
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
    let experts = weight.experts().unwrap_or(1);
    if experts == 0 || !weight.n_rows().is_multiple_of(experts) {
        return Err(EngError::BadRequest(format!(
            "routed_gemm: n_rows {} is not divisible by experts {}",
            weight.n_rows(),
            experts
        )));
    }
    let n = weight.n_rows() / experts;
    let routed = routed_weight(weight, weight.k(), n)?;
    if let Some(ty) = gemm_q_weight_type(ctx, weight) {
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
    } else if grouped_dq_serves(routed.ty) {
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
        Err(EngError::BadRequest(format!(
            "routed_gemm: {:?} has no supported grouped kernel",
            routed.ty
        )))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::cuda::prefill::gemm_q::{
        GemmQIdsOut, GemmQIdsShape, HostIds, gemm_q_grouped_act_bytes,
    };
    use crate::kernels::cuda::{CHUNK_LIMIT, DeviceBuffer, QuantTensor, device_present};
    use crate::weights::{GgufType, dequantize};

    #[test]
    fn routed_gemm_q_policy_covers_codebook_rollback_arch_and_stride_alignment() {
        let qwen_gu_k = 2048;
        let qwen_gu_n = 512;
        let qwen_dn_k = 512;
        let qwen_dn_n = 2048;
        let experts = 256;

        // Every codebook format with aligned expert stride dispatches to gemm_q on Ampere+.
        for (ty, n, k) in [
            (GemmQType::Iq2S, qwen_gu_n, qwen_gu_k),
            (GemmQType::Iq3S, qwen_gu_n, qwen_gu_k),
            (GemmQType::Iq3Xxs, qwen_dn_n, qwen_dn_k),
            (GemmQType::Iq4Xs, qwen_dn_n, qwen_dn_k),
            (GemmQType::Iq2Xxs, 256, 512),
            (GemmQType::Iq2Xs, 256, 512),
            (GemmQType::Iq1S, 256, 512),
            (GemmQType::Iq1M, 256, 512),
            (GemmQType::Iq4Nl, 256, 384),
            (GemmQType::Q20, 256, 384),
        ] {
            let need = ty.weight_bytes(experts * n, k).expect("weight bytes");
            assert_eq!(
                routed_gemm_q_type_for(true, Some(ty), true, experts * n, experts, k, need),
                Some(ty),
                "{ty:?} should dispatch to gemm_q on Ampere+"
            );
            // Pre-Ampere falls back to gemm_dq.
            assert_eq!(
                routed_gemm_q_type_for(false, Some(ty), true, experts * n, experts, k, need),
                None,
                "{ty:?} must fall back on pre-Ampere"
            );
            // Off-grid k falls back to gemm_dq.
            assert_eq!(
                routed_gemm_q_type_for(true, Some(ty), false, experts * n, experts, k, need),
                None,
                "{ty:?} must fall back when k is off-grid"
            );
            // Undersized buffer falls back to gemm_dq.
            assert_eq!(
                routed_gemm_q_type_for(true, Some(ty), true, experts * n, experts, k, need - 1),
                None,
                "{ty:?} must fall back when buffer is undersized"
            );
        }

        // Explicit rollback (of_prefill returns None) or dequantizing-only types (Q4_0, Q3_K, Q2_K)
        // must never take gemm_q.
        assert_eq!(
            routed_gemm_q_type_for(
                true,
                None,
                true,
                experts * qwen_gu_n,
                experts,
                qwen_gu_k,
                1 << 30
            ),
            None
        );

        // Unaligned expert stride (1 row of IQ3_XXS at k=256 is 98 bytes, not % 16) falls back.
        let unaligned_need = GemmQType::Iq3Xxs.weight_bytes(8, 256).expect("bytes");
        assert_eq!(
            routed_gemm_q_type_for(
                true,
                Some(GemmQType::Iq3Xxs),
                true,
                8,
                8,
                256,
                unaligned_need
            ),
            None
        );

        // Zero experts, zero rows, or non-divisible n_rows must never divide by zero or dispatch.
        assert_eq!(
            routed_gemm_q_type_for(true, Some(GemmQType::Iq2S), true, 512, 0, 2048, 1 << 30),
            None
        );
        assert_eq!(
            routed_gemm_q_type_for(true, Some(GemmQType::Iq2S), true, 0, 8, 2048, 1 << 30),
            None
        );
        assert_eq!(
            routed_gemm_q_type_for(true, Some(GemmQType::Iq2S), true, 513, 2, 2048, 1 << 30),
            None
        );
        // Dequantizing-only formats have no gemm_q prefill mapping.
        for dq_only in [QuantType::Q40, QuantType::Q3K, QuantType::Q2K] {
            assert_eq!(GemmQType::of_prefill(dq_only), None, "{dq_only:?}");
        }
    }

    struct Lcg(u64);
    impl Lcg {
        fn next_u64(&mut self) -> u64 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            self.0
        }
        fn f32_signed(&mut self) -> f32 {
            let u = ((self.next_u64() >> 40) as f32) / ((1u32 << 24) as f32);
            (u - 0.5) * 2.0
        }
    }

    fn make_blocks(ty: GgufType, rows: usize, k: usize, rng: &mut Lcg) -> Vec<u8> {
        const SCALES: [u16; 4] = [0x1c00, 0x2000, 0x2400, 0x2800];
        let (bb, be) = (ty.block_bytes() as usize, ty.block_elems() as usize);
        let mut bytes = vec![0u8; rows * (k / be) * bb];
        for chunk in bytes.chunks_mut(8) {
            let w = rng.next_u64().to_le_bytes();
            chunk.copy_from_slice(&w[..chunk.len()]);
        }
        for block in bytes.chunks_mut(bb) {
            let d = SCALES[(rng.next_u64() % 4) as usize].to_le_bytes();
            if ty == GgufType::Q3K {
                // Q3_K puts its f16 d scale at the tail (bytes 108..110).
                block[bb - 2..bb].copy_from_slice(&d);
            } else {
                block[0..2].copy_from_slice(&d);
            }
        }
        bytes
    }

    fn upload_stack(
        ctx: &CudaContext,
        ty: GgufType,
        bytes: &[u8],
        experts: usize,
        rows: usize,
        k: usize,
    ) -> NativeWeight {
        ctx.upload_native(
            QuantTensor {
                name: "routed_test_stack",
                ty,
                n_rows: experts * rows,
                k,
                source_len: bytes.len(),
            },
            CHUNK_LIMIT,
            &mut |at, buf| {
                buf.copy_from_slice(&bytes[at..at + buf.len()]);
                Ok(())
            },
        )
        .expect("upload stack")
        .with_experts(Some(experts))
    }

    fn read_f32s(stream: &DeviceStream, buf: &DeviceBuffer, n: usize) -> Vec<f32> {
        let mut raw = vec![0u8; n * 4];
        buf.read_at(stream, 0, &mut raw).expect("read f32s");
        raw.as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .collect()
    }

    #[test]
    fn routed_gemm_dispatches_codebook_types_to_gemm_q_mmid_and_preserves_dq_fallback() {
        if !device_present(
            "routed_gemm_dispatches_codebook_types_to_gemm_q_mmid_and_preserves_dq_fallback",
        ) {
            return;
        }
        let ctx = CudaContext::new().expect("cuda context");
        let stream = ctx.stream().expect("stream");
        let is_ampere = ctx.is_ampere().expect("arch");
        let codebook_on = crate::kernels::cuda::prefill::gemm_q::codebook_prefill_enabled();

        let experts = 8usize;
        let m = 20usize;
        let top_k = 2usize;
        let slots = m * top_k;
        let expert_of: Vec<usize> = (0..slots)
            .map(|s| {
                let (t, r) = (s / top_k, s % top_k);
                if r == 0 {
                    t % experts
                } else {
                    (t * 3 + 1) % experts
                }
            })
            .collect();
        let mut ids_dst = Vec::with_capacity(slots);
        let mut bounds = vec![0i32];
        for e in 0..experts {
            ids_dst.extend((0..slots).filter(|&s| expert_of[s] == e).map(|s| s as i32));
            bounds.push(ids_dst.len() as i32);
        }
        let shape = GemmQIdsShape {
            n_experts: experts,
            m,
            top_k,
        };
        let src1 = ctx.upload(&vec![0u8; slots * 4]).expect("src1");
        let dst_ids = ctx.upload(&vec![0u8; slots * 4]).expect("dst_ids");
        let bnd = ctx.upload(&vec![0u8; (experts + 1) * 4]).expect("bnd");
        let ids = GemmQIds::from_host(
            &stream,
            shape,
            HostIds {
                ids_dst: &ids_dst,
                expert_bounds: &bounds,
            },
            GemmQIdsOut {
                ids_src1: src1.range(0, slots * 4).expect("src1"),
                ids_dst: dst_ids.range(0, slots * 4).expect("dst_ids"),
                expert_bounds: bnd.range(0, (experts + 1) * 4).expect("bnd"),
            },
        )
        .expect("ids");

        let mut rng = Lcg(0xA1C0_DE80_0000_0001);

        // 1. Qwen3.6-representative codebook types (k=512) + IQ4_NL sub-256 k=384.
        for (ty, rows, k) in [
            (GgufType::Iq2S, 64usize, 512usize),
            (GgufType::Iq3Xxs, 64, 512),
            (GgufType::Iq3S, 64, 512),
            (GgufType::Iq4Xs, 64, 512),
            (GgufType::Iq4Nl, 64, 384),
        ] {
            let w_bytes = make_blocks(ty, experts * rows, k, &mut rng);
            let w_ref = dequantize(ty, &w_bytes).expect("dequantize");
            let stack = upload_stack(&ctx, ty, &w_bytes, experts, rows, k);

            let expect_gemm_q = is_ampere && codebook_on;
            assert_eq!(
                gemm_q_weight_type(&ctx, &stack).is_some(),
                expect_gemm_q,
                "dispatch selection mismatch for {ty:?} k={k}"
            );

            let x_vals: Vec<f32> = (0..m * k).map(|_| rng.f32_signed()).collect();
            let x_raw: Vec<u8> = x_vals.iter().flat_map(|v| v.to_le_bytes()).collect();
            let x_buf = ctx.upload(&x_raw).expect("x");
            let q8_bytes = gemm_q_grouped_act_bytes(k, slots).expect("q8 bytes");
            let q8_buf = ctx.upload(&vec![0x5Au8; q8_bytes]).expect("q8");
            let out_routed = ctx.upload(&vec![0u8; slots * rows * 4]).expect("out");

            let rx = RoutedX {
                q8: q8_buf.range(0, q8_bytes).expect("q8 range"),
                rows: x_buf.range(0, x_raw.len()).expect("x range"),
                row_stride: k,
                per_slot: false,
                quant: RoutedQuant {
                    ids: &ids,
                    cursor: Q8Cursor::default(),
                },
            };
            routed_gemm(
                &ctx,
                &stream,
                &stack,
                &ids,
                &rx,
                rows,
                out_routed.range(0, slots * rows * 4).expect("out range"),
            )
            .expect("routed_gemm");
            stream.synchronize().expect("sync");

            // Confirm Q8Cursor actually quantized iff gemm_q ran.
            assert_eq!(
                rx.quant.cursor.0.get(),
                expect_gemm_q,
                "Q8Cursor trigger mismatch for {ty:?}"
            );

            let got = read_f32s(&stream, &out_routed, slots * rows);
            let mut worst = 0.0f64;
            for (s, &e) in expert_of.iter().enumerate() {
                let x_row = &x_vals[(s / top_k) * k..(s / top_k + 1) * k];
                for r in 0..rows {
                    let w_row = &w_ref[(e * rows + r) * k..(e * rows + r + 1) * k];
                    let (mut dot, mut abs) = (0.0f64, 0.0f64);
                    for (a, b) in w_row.iter().zip(x_row) {
                        let p = f64::from(*a) * f64::from(*b);
                        dot += p;
                        abs += p.abs();
                    }
                    let err = (f64::from(got[s * rows + r]) - dot).abs() / (abs + 1e-9);
                    worst = worst.max(err);
                }
            }
            let tol = if expect_gemm_q { 2e-2 } else { 2e-3 };
            assert!(worst < tol, "{ty:?} worst rel err {worst:e} >= {tol:e}");

            // When Ampere+ gemm_q ran, verify bit-exact match with direct ctx.gemm_q_mmid.
            if expect_gemm_q {
                let out_direct = ctx.upload(&vec![0u8; slots * rows * 4]).expect("direct");
                let gty = GemmQType::of_prefill(stack.quant()).expect("prefill ty");
                let stride = gty.weight_bytes(rows, k).expect("stride");
                ctx.gemm_q_mmid(
                    &stream,
                    &ids,
                    GemmQMmidCall {
                        ty: gty,
                        k,
                        n: rows,
                        expert_stride: stride,
                        ld: rows,
                        col_off: 0,
                        w: stack.buffer().range(0, stack.buffer().bytes()).expect("w"),
                        y: q8_buf.range(0, q8_bytes).expect("q8"),
                        dst: out_direct.range(0, slots * rows * 4).expect("direct out"),
                        y_scale: None,
                    },
                )
                .expect("direct gemm_q_mmid");
                stream.synchronize().expect("sync direct");
                let direct = read_f32s(&stream, &out_direct, slots * rows);
                assert_eq!(
                    got, direct,
                    "{ty:?} routed_gemm must match direct gemm_q_mmid bit-for-bit"
                );
            }
        }

        // 2. Dequantizing-only Q3_K and unaligned-stride IQ3_XXS (rows=1, stride=98B) must fall back to gemm_dq.
        for (ty, rows, k) in [
            (GgufType::Q3K, 64usize, 512usize),
            (GgufType::Iq3Xxs, 1, 256),
        ] {
            let w_bytes = make_blocks(ty, experts * rows, k, &mut rng);
            let w_ref = dequantize(ty, &w_bytes).expect("dequantize");
            let stack = upload_stack(&ctx, ty, &w_bytes, experts, rows, k);
            assert!(
                gemm_q_weight_type(&ctx, &stack).is_none(),
                "{ty:?} rows={rows} must take gemm_dq"
            );

            let x_vals: Vec<f32> = (0..m * k).map(|_| rng.f32_signed()).collect();
            let x_raw: Vec<u8> = x_vals.iter().flat_map(|v| v.to_le_bytes()).collect();
            let x_buf = ctx.upload(&x_raw).expect("x");
            let q8_bytes = gemm_q_grouped_act_bytes(k, slots).expect("q8 bytes");
            let q8_buf = ctx.upload(&vec![0x5Au8; q8_bytes]).expect("q8");
            let out_buf = ctx.upload(&vec![0u8; slots * rows * 4]).expect("out");
            let rx = RoutedX {
                q8: q8_buf.range(0, q8_bytes).expect("q8 range"),
                rows: x_buf.range(0, x_raw.len()).expect("x range"),
                row_stride: k,
                per_slot: false,
                quant: RoutedQuant {
                    ids: &ids,
                    cursor: Q8Cursor::default(),
                },
            };
            routed_gemm(
                &ctx,
                &stream,
                &stack,
                &ids,
                &rx,
                rows,
                out_buf.range(0, slots * rows * 4).expect("out range"),
            )
            .expect("fallback routed_gemm");
            stream.synchronize().expect("sync fallback");
            assert!(
                !rx.quant.cursor.0.get(),
                "{ty:?} fallback must not quantize q8_1"
            );

            let got = read_f32s(&stream, &out_buf, slots * rows);
            let mut worst = 0.0f64;
            for (s, &e) in expert_of.iter().enumerate() {
                let x_row = &x_vals[(s / top_k) * k..(s / top_k + 1) * k];
                for r in 0..rows {
                    let w_row = &w_ref[(e * rows + r) * k..(e * rows + r + 1) * k];
                    let (mut dot, mut abs) = (0.0f64, 0.0f64);
                    for (a, b) in w_row.iter().zip(x_row) {
                        let p = f64::from(*a) * f64::from(*b);
                        dot += p;
                        abs += p.abs();
                    }
                    let err = (f64::from(got[s * rows + r]) - dot).abs() / (abs + 1e-9);
                    worst = worst.max(err);
                }
            }
            assert!(
                worst < 2e-3,
                "{ty:?} fallback worst rel err {worst:e} >= 2e-3"
            );
        }
    }
}
