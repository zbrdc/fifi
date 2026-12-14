//! The dense prompt-chunk GEMM of a family whose weights rest as the file's native blocks: the
//! packed Q8_1 input buffer and the stream-k fixup range the shared `gemm_q` kernel needs, and
//! the two calls that use them. A family keeps one of these beside its weights and runs a chunk's
//! projections through [`Self::input`] (once per activation) and [`Self::project`] (once per
//! weight).

use crate::EngError;
use crate::kernels::cuda::context::{CudaContext, DeviceBuffer, DeviceRange, DeviceStream};
use crate::kernels::cuda::prefill::gemm_dq::{GemmDqTypedCall, gemm_dq_layout_spans};
use crate::kernels::cuda::prefill::gemm_q::{
    GemmQDenseNativeCall, GemmQQuantizeCall, GemmQType, check_dense_rules, gemm_q_act_bytes,
    gemm_q_dense_needs,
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
            let reason = "dense chunk GEMM requires Ampere (sm_80+)";
            crate::family::hardware_capability::record_refusal("prefill.dense_chunk_gemm", reason);
            return Err(EngError::BadRequest(reason.to_owned()));
        }
        Ok(Self {
            input: ctx.allocate(gemm_q_act_bytes(k_max, max_cols)?)?,
            fixup: ctx.allocate(ctx.gemm_q_fixup_bytes()?)?,
        })
    }

    /// Caller-owned stream-K fixup buffer reused by shared batched LM-head scoring.
    pub(crate) fn fixup_buf(&self) -> &DeviceBuffer {
        &self.fixup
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
/// weights rest as native blocks in its own buffers: one reusable universal Q8_1 scratch buffer
/// (shared sequentially across planes on the same stream to bound VRAM) and the stream-k fixup
/// range on Ampere+ for `gemm_q`-supported types, falling back to `gemm_dq` for other quant
/// types, off-grid shapes, and pre-Ampere devices.
#[derive(Default)]
pub(crate) struct PlaneGemm {
    fixup: Option<DeviceBuffer>,
    input: Option<DeviceBuffer>,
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

fn gemm_dq_fits(
    quant: QuantType,
    codes: &DeviceRange<'_>,
    [rows, cols]: [usize; 2],
    (m, ld_x, ld_y): (usize, usize, usize),
) -> bool {
    let unit = quant.block_size().max(64);
    let w_align = if matches!(quant, QuantType::Q4K | QuantType::Q5K) {
        16
    } else {
        2
    };
    if cols == 0
        || !cols.is_multiple_of(unit)
        || rows == 0
        || m == 0
        || !codes.offset().is_multiple_of(w_align)
    {
        return false;
    }
    let Some(need_w) = quant.weight_bytes(rows, cols) else {
        return false;
    };
    codes.bytes() >= need_w && gemm_dq_layout_spans(cols, rows, m, ld_x, ld_y, true).is_some()
}

fn gemm_q_fits(call: &PlaneProjection<'_>, m: usize) -> bool {
    let Some(gemm_ty) = GemmQType::of_prefill(call.weight.quant()) else {
        return false;
    };
    call.weight.offset().is_multiple_of(16)
        && check_dense_rules(
            gemm_ty,
            call.weight.k(),
            call.weight.n_rows(),
            m,
            call.ld_y,
            0,
            false,
        )
        .is_ok()
}

fn launch_dq(
    ctx: &CudaContext,
    stream: &DeviceStream,
    call: &PlaneProjection<'_>,
    m: usize,
) -> Result<(), EngError> {
    let w_bytes = call
        .weight
        .quant()
        .weight_bytes(call.weight.n_rows(), call.weight.k())
        .ok_or_else(|| EngError::BadRequest("the plane GEMM weight size overflows".to_owned()))?;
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
    )
}

impl PlaneGemm {
    /// The weight of `rows` rows of `cols` values of `ty` at the start of `codes`, when either
    /// `gemm_q` or `gemm_dq` has a case for its type and shape over `m` rows and the rows at `x`
    /// are whole 16-byte copies.
    pub(crate) fn weight<'a>(
        codes: DeviceRange<'a>,
        ty: GgufType,
        [rows, cols]: [usize; 2],
        (m, x, ld_x): (usize, &DeviceRange<'_>, usize),
        ld_y: usize,
    ) -> Option<BorrowedNativeWeight<'a>> {
        let quant = QuantType::from_gguf(ty)?;
        let aligned_x = x.offset().is_multiple_of(16) && ld_x.is_multiple_of(4);
        if !aligned_x {
            return None;
        }
        let fits_gemm_q = GemmQType::of_prefill(quant).is_some_and(|gemm_ty| {
            codes.offset().is_multiple_of(16)
                && check_dense_rules(gemm_ty, cols, rows, m, ld_y, 0, false).is_ok()
                && gemm_q_dense_needs(gemm_ty, cols, rows, m, ld_y, 0)
                    .is_ok_and(|need| codes.bytes() >= need.w)
        });
        if !fits_gemm_q && !gemm_dq_fits(quant, &codes, [rows, cols], (m, ld_x, ld_y)) {
            return None;
        }
        BorrowedNativeWeight::new(codes, quant, cols, rows).ok()
    }

    /// Queues `calls` over `m` rows on `stream`: on Ampere+, `gemm_q`-eligible projections are
    /// grouped by activation plane so each plane is quantized once into the single reusable
    /// universal Q8_1 buffer, while other quant types and off-grid shapes run directly through
    /// `gemm_dq`; on pre-Ampere GPUs, every projection runs directly through `gemm_dq`.
    pub(crate) fn project(
        &mut self,
        ctx: &CudaContext,
        stream: &DeviceStream,
        calls: &[PlaneProjection<'_>],
        m: usize,
    ) -> Result<(), EngError> {
        let ampere = ctx.is_ampere()?;
        let mut planes: Vec<usize> = Vec::new();
        for call in calls {
            if ampere && gemm_q_fits(call, m) {
                if !planes.contains(&call.plane) {
                    planes.push(call.plane);
                }
            } else {
                launch_dq(ctx, stream, call, m)?;
            }
        }
        if planes.is_empty() {
            return Ok(());
        }
        if self.fixup.is_none() {
            self.fixup = Some(ctx.allocate(ctx.gemm_q_fixup_bytes()?)?);
        }
        for plane in planes {
            let mut group = calls
                .iter()
                .filter(|call| call.plane == plane && gemm_q_fits(call, m));
            let Some(first) = group.next() else {
                continue;
            };
            let need = gemm_q_act_bytes(first.weight.k(), m)?;
            if self.input.as_ref().is_none_or(|buf| buf.bytes() < need) {
                self.input = Some(ctx.allocate(need)?);
            }
            let input = self.input.as_ref().ok_or_else(|| {
                EngError::BadRequest("the plane GEMM lost its q8_1 range".to_owned())
            })?;
            let q8_1 = input.range(0, input.bytes())?;
            ctx.gemm_q_quantize(
                stream,
                GemmQQuantizeCall {
                    k: first.weight.k(),
                    row_stride: first.ld_x,
                    m,
                    x: first.x,
                    y: q8_1,
                },
            )?;
            let fixup = self.fixup.as_ref().ok_or_else(|| {
                EngError::BadRequest("the plane GEMM lost its fixup range".to_owned())
            })?;
            let fixup_range = fixup.range(0, fixup.bytes())?;
            for call in std::iter::once(first).chain(group) {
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
                        fixup: fixup_range,
                    },
                )?;
            }
        }
        Ok(())
    }
}

/// Caller-supplied toggles for [`project_prompt`] routing between Tensor Core [`PlaneGemm`] and
/// exact multirow GEMV kernels.
#[derive(Clone, Copy)]
pub(crate) struct PromptProjectPolicy {
    pub(crate) tensor_core: bool,
    pub(crate) q8_row_reuse: bool,
    pub(crate) q6_row_reuse: bool,
    pub(crate) q8_output_exact4: bool,
    pub(crate) report: bool,
    pub(crate) label: &'static str,
}

/// Where [`project_prompt`] sends calls not taken by [`PlaneGemm`].
#[derive(Clone, Copy)]
pub(crate) enum PromptExact<'s> {
    Reuse(&'s str),
    Plain,
    Output,
}

/// Queues multirow prompt projections, grouping calls that read the same input plane into shared
/// [`PlaneGemm`] launches when `policy.tensor_core` is set and routing remaining calls through
/// `exact`.
pub(crate) fn project_prompt(
    context: &CudaContext,
    stream: &DeviceStream,
    gemm: &std::cell::RefCell<PlaneGemm>,
    calls: &[crate::kernels::cuda::resident::dense_gemv::DenseGemvCall<'_>],
    exact: PromptExact<'_>,
    policy: PromptProjectPolicy,
) -> Result<(), EngError> {
    use crate::kernels::cuda::resident::dense_gemv::DenseDtype;
    let mut rest = Vec::with_capacity(calls.len());
    let mut planes: Vec<DeviceRange<'_>> = Vec::new();
    let mut gemms: Vec<(usize, Vec<PlaneProjection<'_>>)> = Vec::new();
    for call in calls {
        let shape = call.shape;
        let weight = match call.dtype {
            DenseDtype::PackedGguf(ty) if policy.tensor_core && shape.m > 8 => PlaneGemm::weight(
                call.w,
                ty,
                [shape.rows, shape.cols],
                (shape.m, &call.x, shape.ld_x),
                shape.ld_y,
            ),
            _ => None,
        };
        let Some(weight) = weight else {
            rest.push(*call);
            continue;
        };
        let same = |held: &DeviceRange<'_>| {
            std::ptr::eq(held.buffer(), call.x.buffer()) && held.offset() == call.x.offset()
        };
        let plane = planes.iter().position(same).unwrap_or_else(|| {
            planes.push(call.x);
            planes.len() - 1
        });
        let projection = PlaneProjection {
            weight,
            plane,
            x: call.x,
            y: call.y,
            ld_x: shape.ld_x,
            ld_y: shape.ld_y,
        };
        match gemms.iter_mut().find(|(m, _)| *m == shape.m) {
            Some((_, group)) => group.push(projection),
            None => gemms.push((shape.m, vec![projection])),
        }
    }
    for (m, group) in &gemms {
        gemm.borrow_mut().project(context, stream, group, *m)?;
    }
    if !gemms.is_empty() {
        static USED: std::sync::Once = std::sync::Once::new();
        USED.call_once(|| eprintln!("{} CUDA used tensor-core prompt projections", policy.label));
    }
    if rest.is_empty() {
        return Ok(());
    }
    match exact {
        PromptExact::Reuse(stage) => project_group(context, stream, &rest, stage, policy),
        PromptExact::Plain => context.dense_gemv_group(stream, &rest),
        PromptExact::Output => rest
            .into_iter()
            .try_for_each(|call| project_output(context, stream, call, policy)),
    }
}

fn project_group(
    context: &CudaContext,
    stream: &DeviceStream,
    calls: &[crate::kernels::cuda::resident::dense_gemv::DenseGemvCall<'_>],
    stage: &str,
    policy: PromptProjectPolicy,
) -> Result<(), EngError> {
    use crate::kernels::cuda::resident::dense_gemv::AttentionRowReuse;
    let counts = if policy.q8_row_reuse || policy.q6_row_reuse {
        context.dense_gemv_group_with_attention_reuse(
            stream,
            calls,
            AttentionRowReuse {
                q8: policy.q8_row_reuse,
                q6: policy.q6_row_reuse,
            },
        )?
    } else {
        context.dense_gemv_group(stream, calls)?;
        Default::default()
    };
    if counts.q6_row_pairs != 0 {
        static USED: std::sync::Once = std::sync::Once::new();
        USED.call_once(|| eprintln!("{} CUDA used exact Q6_K attention row pairs", policy.label));
        if policy.report {
            eprintln!(
                "{} CUDA Q6 prefill {stage} rows {} pairs {}",
                policy.label, calls[0].shape.m, counts.q6_row_pairs
            );
        }
    }
    if policy.report {
        report_q8_counts(
            calls,
            stage,
            counts.q8_row_pairs,
            counts.q8_grouped_visits,
            policy.label,
        );
    }
    Ok(())
}

fn project_output(
    context: &CudaContext,
    stream: &DeviceStream,
    call: crate::kernels::cuda::resident::dense_gemv::DenseGemvCall<'_>,
    policy: PromptProjectPolicy,
) -> Result<(), EngError> {
    use crate::kernels::cuda::resident::dense_gemv::DenseDtype;
    let shape = call.shape;
    let q8 = call.dtype == DenseDtype::PackedGguf(GgufType::Q80);
    let width = if policy.q8_row_reuse {
        context.dense_gemv_with_q8_row_reuse(stream, call, policy.q8_output_exact4)?
    } else {
        context.dense_gemv(stream, call)?;
        0
    };
    if width == 4 {
        static USED: std::sync::Once = std::sync::Once::new();
        USED.call_once(|| {
            eprintln!(
                "{} CUDA used exact four-row Q8 attention output",
                policy.label
            )
        });
        if policy.report {
            eprintln!("{} CUDA Q8 output exact4 rows {}", policy.label, shape.m);
        }
    } else if policy.report && q8 {
        emit_q8_report(
            policy.label,
            "attention_output",
            shape.m,
            1,
            usize::from(width == 2),
            0,
        );
    }
    Ok(())
}

fn report_q8_counts(
    calls: &[crate::kernels::cuda::resident::dense_gemv::DenseGemvCall<'_>],
    stage: &str,
    paired: usize,
    grouped: usize,
    label: &str,
) {
    use crate::kernels::cuda::resident::dense_gemv::DenseDtype;
    let mut q8 = calls
        .iter()
        .filter(|call| call.dtype == DenseDtype::PackedGguf(GgufType::Q80));
    if let Some(first) = q8.next() {
        emit_q8_report(label, stage, first.shape.m, 1 + q8.count(), paired, grouped);
    }
}

fn emit_q8_report(
    label: &str,
    stage: &str,
    rows: usize,
    total: usize,
    paired: usize,
    grouped: usize,
) {
    let mut record = serde_json::json!({
        "stage": stage,
        "rows": rows,
        "q8_pair_calls": paired,
        "q8_gemv_calls": total - paired - grouped * 2,
    });
    if grouped != 0 {
        record["q8_grouped_visit_launches"] = grouped.into();
    }
    eprintln!("{label} CUDA Q8 prefill {record}");
}

#[cfg(test)]
mod tests;
