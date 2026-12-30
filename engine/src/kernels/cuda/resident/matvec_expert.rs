//! Routed-expert quantized matvec against a native-layout expert stack.
//! [`CudaContext::matvec_expert`] queues ONE launch for the used slots and returns immediately. The
//! kernel reads per-slot expert ids on the DEVICE from the router's `ids` buffer at run time. The
//! call allocates nothing, copies nothing, and never synchronizes. One lazy exception exists on
//! [`ExpertKernel::InHouse`] for seven table-backed codebook formats (`IQ1_S`, `IQ1_M`, `IQ2_XXS`,
//! `IQ2_XS`, `IQ2_S`, `IQ3_XXS`, `IQ3_S`). Their first launch uploads a shared 25 KiB read-only
//! lookup table buffer once per [`CudaContext`]. For those seven formats on
//! [`ExpertKernel::InHouse`] inside a CUDA graph capture without an earlier eager launch, call
//! [`CudaContext::ensure_iq_expert_tables`] before opening the capture. Every subsequent launch,
//! and every non-table format, allocates and copies nothing.
//!
//! `w_stack` holds `n_expert` experts of `rows` x `k` native blocks back to back. `x_q8` holds
//! either one shared padded activation row or one row per used slot. The shared row is for
//! `x_per_slot` false (the gate/up view, every slot reads row 0). The per-slot rows are for
//! `x_per_slot` true (the down view). `y` is f32 `[n_used][y_slot_stride]` with
//! `y_slot_stride >= rows`. The step's ExpertGu is `[top_k][gate|up]`, so gate and up are two
//! launches into one `[slot][2*rows]` buffer at offsets 0 and `rows`.
//!
//! Ids contract: the kernel reads `ids[s]` at run time, so a captured graph replay follows a
//! rewritten ids word. The router writes -1 only on a faulted row. An id outside `[0, n_expert)`
//! triggers the id range guard. The kernel writes the quiet NaN `0x7fc00000` to that slot's rows
//! and reads no weight. The resident step keeps the router status-word check.
//!
//! Every refusal is a `BadRequest` before any native call. The checks run in this order. First, the
//! backend is usable. Second, `k` is a positive multiple of the type's block size. Third, `rows`
//! and `n_expert` are above zero. Fourth, `n_used` is in `1..=32` and at most `n_expert`. Fifth,
//! `y_slot_stride >= rows`. Sixth, every range holds its used bytes and is 4-byte aligned. Seventh,
//! `y` overlaps none of `w_stack`, `x_q8`, or `ids`. A refused call changes nothing.
//!
//! [`ExpertKernel::of`] routes each [`QuantType`] ([`QuantType::expert_uses_window`]) to one of two
//! kernels. One is the in-house sub-warp routed-expert kernel
//! (`native/resident/matvec_expert_q.cu`). It supports 15 formats: Q3_K, Q4_K, Q5_0, Q6_K, Q8_0,
//! IQ4_NL, Q2_0, IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, and IQ4_XS. The default
//! route covers 12 of 15. IQ3_S, Q3_K, and IQ1_M stay on the window kernel until GPU parity and
//! latency qualification pass. The other is the in-house window kernel
//! (`native/resident/matvec_gguf.cu`). [`CudaContext::matvec_expert_on`] names the kernel
//! explicitly for comparisons.

use crate::EngError;
use crate::kernels::cuda::context::{
    Claim, CudaContext, DeviceRange, DeviceStream, require_apart, require_fit,
};
use crate::kernels::cuda::native::resident::matvec_expert_q::{
    ExpertQRaw, MAX_USED as INHOUSE_MAX_USED, matvec_expert_q_launch, supports as inhouse_supports,
    table_layout as inhouse_table_layout,
};
use crate::kernels::cuda::native::resident::matvec_gguf::{
    ExpertGgufRaw, MAX_USED, matvec_gguf_expert_launch,
};
use crate::kernels::cuda::resident::matvec_q::QuantType;
use crate::kernels::cuda::resident::quantize_q8_1::q8_1_bytes;

/// The kernel a routed-expert matvec runs on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ExpertKernel {
    /// The in-house window kernel (`matvec_gguf.cu`): any row count, up to 32 used slots per launch.
    Window,
    /// The in-house sub-warp routed-expert kernel (`matvec_expert_q.cu`). It handles any row count
    /// and up to 32 used slots per launch. It supports 15 formats (Q3_K, Q4_K, Q5_0, Q6_K, Q8_0,
    /// IQ4_NL, Q2_0, IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, and IQ4_XS). The default
    /// route covers 12 of 15. IQ3_S, Q3_K, and IQ1_M remain on `Window` until qualified.
    InHouse,
}

impl ExpertKernel {
    /// The route of `ty`: [`QuantType::expert_uses_window`].
    pub(crate) fn of(ty: QuantType) -> Self {
        if ty.expert_uses_window() {
            Self::Window
        } else {
            Self::InHouse
        }
    }
}

pub(crate) struct ExpertMatvecCall<'b> {
    pub(crate) ty: QuantType,
    pub(crate) w_stack: DeviceRange<'b>,
    pub(crate) ids: DeviceRange<'b>,
    pub(crate) x_q8: DeviceRange<'b>,
    pub(crate) x_per_slot: bool,
    pub(crate) y: DeviceRange<'b>,
    pub(crate) y_slot_stride: usize,
    pub(crate) k: usize,
    pub(crate) rows: usize,
    pub(crate) n_expert: usize,
    pub(crate) n_used: usize,
    /// The fused GLU gate stack (`None` = plain dot). With `Some`, the launch writes silu(gate)*up
    /// per y element. It must carry the same type, k, rows, and n_expert as `w_stack`. Only the
    /// shared-x view (`x_per_slot == false`) may take it.
    pub(crate) glu_gate: Option<DeviceRange<'b>>,
}

#[derive(Clone, Copy)]
struct ExpertShape {
    ty: QuantType,
    k: usize,
    rows: usize,
    n_expert: usize,
    n_used: usize,
    x_per_slot: bool,
    y_slot_stride: usize,
}

struct ExpertNeeds {
    w_stack: usize,
    ids: usize,
    x_q8: usize,
    y: usize,
}

fn expert_needs(shape: &ExpertShape) -> Option<ExpertNeeds> {
    let x_rows = if shape.x_per_slot { shape.n_used } else { 1 };
    let y_floats = shape
        .y_slot_stride
        .checked_mul(shape.n_used.checked_sub(1)?)?
        .checked_add(shape.rows)?;
    Some(ExpertNeeds {
        w_stack: shape
            .ty
            .weight_bytes(shape.rows.checked_mul(shape.n_expert)?, shape.k)?,
        ids: shape.n_used.checked_mul(4)?,
        x_q8: q8_1_bytes(shape.k, x_rows)?,
        y: y_floats.checked_mul(4)?,
    })
}

impl ExpertMatvecCall<'_> {
    fn shape(&self) -> ExpertShape {
        ExpertShape {
            ty: self.ty,
            k: self.k,
            rows: self.rows,
            n_expert: self.n_expert,
            n_used: self.n_used,
            x_per_slot: self.x_per_slot,
            y_slot_stride: self.y_slot_stride,
        }
    }
}

impl CudaContext {
    pub(crate) fn matvec_expert(
        &self,
        stream: &DeviceStream,
        call: ExpertMatvecCall<'_>,
    ) -> Result<(), EngError> {
        self.matvec_expert_routed(stream, call, None, 0)
    }

    /// [`Self::matvec_expert`] with optional `out_slots` rank scatter mapping each launched slot
    /// `s` into output/input rank `out_slots[s]` inside `[0, y_slots_total)` across all formats.
    pub(crate) fn matvec_expert_routed<'b>(
        &self,
        stream: &DeviceStream,
        call: ExpertMatvecCall<'b>,
        out_slots: Option<DeviceRange<'b>>,
        y_slots_total: usize,
    ) -> Result<(), EngError> {
        let kernel = ExpertKernel::of(call.ty);
        self.matvec_expert_routed_on(stream, call, kernel, out_slots, y_slots_total)
    }

    /// [`Self::matvec_expert`] on a named kernel instead of the type's route.
    #[cfg_attr(
        not(test),
        expect(
            dead_code,
            reason = "explicit backend kernel dispatch helper exercised by kernel comparison tests"
        )
    )]
    pub(crate) fn matvec_expert_on(
        &self,
        stream: &DeviceStream,
        call: ExpertMatvecCall<'_>,
        kernel: ExpertKernel,
    ) -> Result<(), EngError> {
        self.matvec_expert_routed_on(stream, call, kernel, None, 0)
    }

    /// [`Self::matvec_expert_routed`] on a named kernel instead of the type's route.
    pub(crate) fn matvec_expert_routed_on<'b>(
        &self,
        stream: &DeviceStream,
        call: ExpertMatvecCall<'b>,
        kernel: ExpertKernel,
        out_slots: Option<DeviceRange<'b>>,
        y_slots_total: usize,
    ) -> Result<(), EngError> {
        self.ensure_usable()?;
        match kernel {
            ExpertKernel::Window => {
                let raw =
                    self.plan_matvec_expert_codebook(&call, out_slots.as_ref(), y_slots_total)?;
                let row_bytes = q8_1_bytes(call.k, 1).expect("checked in plan");
                self.launch_on(stream, |stream_raw| {
                    matvec_gguf_expert_launch(stream_raw, &raw, row_bytes)
                })
            }
            ExpertKernel::InHouse => {
                let raw =
                    self.plan_matvec_expert_inhouse(&call, out_slots.as_ref(), y_slots_total)?;
                let row_bytes = q8_1_bytes(call.k, 1).expect("checked in plan");
                self.launch_inhouse_expert(stream, raw, row_bytes)
            }
        }
    }

    fn launch_inhouse_expert(
        &self,
        stream: &DeviceStream,
        raw: ExpertQRaw<'_>,
        row_bytes: usize,
    ) -> Result<(), EngError> {
        if let Some((offset, bytes, _)) = inhouse_table_layout(raw.ty) {
            self.with_iq_expert_table(offset, bytes, |table_raw| {
                let with_table = ExpertQRaw {
                    ty: raw.ty,
                    w_stack: raw.w_stack,
                    ids: raw.ids,
                    x_q8: raw.x_q8,
                    x_per_slot: raw.x_per_slot,
                    y: raw.y,
                    y_slot_stride: raw.y_slot_stride,
                    k: raw.k,
                    rows: raw.rows,
                    n_expert: raw.n_expert,
                    n_used: raw.n_used,
                    glu_gate: raw.glu_gate,
                    table: Some(table_raw),
                    out_slots: raw.out_slots,
                    y_slots: raw.y_slots,
                };
                self.launch_on(stream, |stream_raw| {
                    matvec_expert_q_launch(stream_raw, &with_table, row_bytes)
                })
            })
        } else {
            self.launch_on(stream, |stream_raw| {
                matvec_expert_q_launch(stream_raw, &raw, row_bytes)
            })
        }
    }

    /// Whether [`Self::matvec_expert`] takes `call`: the checks it makes before queuing.
    pub(crate) fn matvec_expert_takes(&self, call: &ExpertMatvecCall<'_>) -> bool {
        match ExpertKernel::of(call.ty) {
            ExpertKernel::Window => self.plan_matvec_expert_codebook(call, None, 0).is_ok(),
            ExpertKernel::InHouse => self.plan_matvec_expert_inhouse(call, None, 0).is_ok(),
        }
    }

    /// Queue a routed projection in supported per-format chunks. The original
    /// `matvec_expert` keeps its per-launch limits. Full-buffer claims are checked before
    /// any chunk is queued, so an earlier output cannot overwrite a later chunk's input.
    pub(crate) fn matvec_expert_chunks(
        &self,
        stream: &DeviceStream,
        call: ExpertMatvecCall<'_>,
    ) -> Result<(), EngError> {
        enum Plan<'a> {
            Window(ExpertGgufRaw<'a>),
            InHouse(ExpertQRaw<'a>),
        }
        self.ensure_usable()?;
        if call.n_used == 0 || call.n_used > call.n_expert || call.y_slot_stride < call.rows {
            return Err(EngError::BadRequest(
                "invalid CUDA expert chunk geometry".into(),
            ));
        }
        let needs = expert_needs(&call.shape())
            .ok_or_else(|| EngError::BadRequest("the CUDA expert size overflows".into()))?;
        for range in [&call.w_stack, &call.ids, &call.x_q8, &call.y] {
            self.raw_range(range)?;
        }
        require_fit("w_stack", &call.w_stack, needs.w_stack, 4)?;
        require_fit("ids", &call.ids, needs.ids, 4)?;
        require_fit("x_q8", &call.x_q8, needs.x_q8, 4)?;
        require_fit("y", &call.y, needs.y, 4)?;
        let written = Claim::of("y", &call.y, needs.y);
        require_apart(
            &written,
            &Claim::of("w_stack", &call.w_stack, needs.w_stack),
        )?;
        require_apart(&written, &Claim::of("ids", &call.ids, needs.ids))?;
        require_apart(&written, &Claim::of("x_q8", &call.x_q8, needs.x_q8))?;
        if let Some(gate) = &call.glu_gate {
            self.raw_range(gate)?;
            require_fit("glu_gate", gate, needs.w_stack, 4)?;
            require_apart(&written, &Claim::of("glu_gate", gate, needs.w_stack))?;
        }
        let qrow = q8_1_bytes(call.k, 1)
            .ok_or_else(|| EngError::BadRequest("the CUDA expert size overflows".into()))?;
        let kernel = ExpertKernel::of(call.ty);
        let max = match kernel {
            ExpertKernel::Window => MAX_USED,
            ExpertKernel::InHouse => INHOUSE_MAX_USED,
        };
        let mut plans = Vec::new();
        for first in (0..call.n_used).step_by(max) {
            let used = (call.n_used - first).min(max);
            let y_bytes = ((used - 1) * call.y_slot_stride + call.rows) * 4;
            let (x_offset, x_bytes) = if call.x_per_slot {
                (first * qrow, used * qrow)
            } else {
                (0, qrow)
            };
            let chunk = ExpertMatvecCall {
                ty: call.ty,
                w_stack: call.w_stack,
                ids: call
                    .ids
                    .buffer()
                    .range(call.ids.offset() + first * 4, used * 4)?,
                x_q8: call
                    .x_q8
                    .buffer()
                    .range(call.x_q8.offset() + x_offset, x_bytes)?,
                x_per_slot: call.x_per_slot,
                y: call
                    .y
                    .buffer()
                    .range(call.y.offset() + first * call.y_slot_stride * 4, y_bytes)?,
                y_slot_stride: call.y_slot_stride,
                k: call.k,
                rows: call.rows,
                n_expert: call.n_expert,
                n_used: used,
                glu_gate: call.glu_gate,
            };
            plans.push(match kernel {
                ExpertKernel::Window => {
                    Plan::Window(self.plan_matvec_expert_codebook(&chunk, None, 0)?)
                }
                ExpertKernel::InHouse => {
                    Plan::InHouse(self.plan_matvec_expert_inhouse(&chunk, None, 0)?)
                }
            });
        }
        for plan in plans {
            match plan {
                Plan::Window(raw) => self.launch_on(stream, |stream_raw| {
                    matvec_gguf_expert_launch(stream_raw, &raw, qrow)
                })?,
                Plan::InHouse(raw) => self.launch_inhouse_expert(stream, raw, qrow)?,
            }
        }
        Ok(())
    }

    fn validate_expert_common<'b>(
        &self,
        call: &ExpertMatvecCall<'b>,
        out_slots: Option<&DeviceRange<'b>>,
        y_slots_total: usize,
        max_used: usize,
    ) -> Result<Option<crate::kernels::cuda::native::resident::RawRange<'b>>, EngError> {
        if !call.k.is_multiple_of(call.ty.block_size()) || call.k == 0 {
            return Err(EngError::BadRequest(format!(
                "the CUDA expert matvec needs k as a multiple of {}, got {}",
                call.ty.block_size(),
                call.k
            )));
        }
        if call.rows == 0 || call.n_expert == 0 {
            return Err(EngError::BadRequest(
                "the CUDA expert matvec needs rows and experts above zero".to_owned(),
            ));
        }
        if call.n_used < 1 || call.n_used > max_used || call.n_used > call.n_expert {
            return Err(EngError::BadRequest(format!(
                "the CUDA expert launch takes 1 to {} used slots, got {}",
                call.n_expert.min(max_used),
                call.n_used
            )));
        }
        if call.y_slot_stride < call.rows {
            return Err(EngError::BadRequest(format!(
                "the CUDA expert y stride {} is below the {} rows of a slot",
                call.y_slot_stride, call.rows
            )));
        }
        let base_shape = call.shape();
        let base_need = expert_needs(&base_shape)
            .ok_or_else(|| EngError::BadRequest("the CUDA expert size overflows".to_owned()))?;
        let need = if out_slots.is_some() {
            if y_slots_total < call.n_used || y_slots_total > max_used {
                return Err(EngError::BadRequest(
                    "the CUDA expert launch has invalid y_slots_total".to_owned(),
                ));
            }
            let y_need = expert_needs(&ExpertShape {
                n_used: y_slots_total,
                ..base_shape
            })
            .ok_or_else(|| EngError::BadRequest("the CUDA expert size overflows".to_owned()))?;
            ExpertNeeds {
                ids: base_need.ids,
                ..y_need
            }
        } else if y_slots_total != 0 {
            return Err(EngError::BadRequest(
                "the CUDA expert launch expects y_slots_total == 0 without out_slots".to_owned(),
            ));
        } else {
            base_need
        };
        require_fit("w_stack", &call.w_stack, need.w_stack, 4)?;
        require_fit("ids", &call.ids, need.ids, 4)?;
        require_fit("x_q8", &call.x_q8, need.x_q8, 4)?;
        require_fit("y", &call.y, need.y, 4)?;
        let written = Claim::of("y", &call.y, need.y);
        require_apart(&written, &Claim::of("w_stack", &call.w_stack, need.w_stack))?;
        require_apart(&written, &Claim::of("ids", &call.ids, need.ids))?;
        require_apart(&written, &Claim::of("x_q8", &call.x_q8, need.x_q8))?;
        if let Some(gate) = &call.glu_gate {
            if call.x_per_slot {
                return Err(EngError::BadRequest(
                    "the CUDA expert GLU fusion takes the shared-x view only".to_owned(),
                ));
            }
            require_fit("glu_gate", gate, need.w_stack, 4)?;
            require_apart(&written, &Claim::of("glu_gate", gate, need.w_stack))?;
        }
        match out_slots {
            Some(os) => {
                require_fit("out_slots", os, need.ids, 4)?;
                require_apart(&written, &Claim::of("out_slots", os, need.ids))?;
                Ok(Some(self.raw_range(os)?))
            }
            None => Ok(None),
        }
    }

    fn plan_matvec_expert_inhouse<'b>(
        &self,
        call: &ExpertMatvecCall<'b>,
        out_slots: Option<&DeviceRange<'b>>,
        y_slots_total: usize,
    ) -> Result<ExpertQRaw<'b>, EngError> {
        if !inhouse_supports(call.ty) {
            return Err(EngError::BadRequest(format!(
                "the in-house CUDA expert matvec does not support {:?}",
                call.ty
            )));
        }
        let (w_raw, ids_raw, x_raw, y_raw) = (
            self.raw_range(&call.w_stack)?,
            self.raw_range(&call.ids)?,
            self.raw_range(&call.x_q8)?,
            self.raw_range(&call.y)?,
        );
        let out_slots_raw =
            self.validate_expert_common(call, out_slots, y_slots_total, INHOUSE_MAX_USED)?;
        Ok(ExpertQRaw {
            ty: call.ty,
            w_stack: w_raw,
            ids: ids_raw,
            x_q8: x_raw,
            x_per_slot: call.x_per_slot,
            y: y_raw,
            y_slot_stride: call.y_slot_stride,
            k: call.k,
            rows: call.rows,
            n_expert: call.n_expert,
            n_used: call.n_used,
            glu_gate: call
                .glu_gate
                .as_ref()
                .map(|g| self.raw_range(g))
                .transpose()?,
            table: None,
            out_slots: out_slots_raw,
            y_slots: if out_slots.is_some() {
                y_slots_total
            } else {
                0
            },
        })
    }

    fn plan_matvec_expert_codebook<'b>(
        &self,
        call: &ExpertMatvecCall<'b>,
        out_slots: Option<&DeviceRange<'b>>,
        y_slots_total: usize,
    ) -> Result<ExpertGgufRaw<'b>, EngError> {
        let (w_raw, ids_raw, x_raw, y_raw) = (
            self.raw_range(&call.w_stack)?,
            self.raw_range(&call.ids)?,
            self.raw_range(&call.x_q8)?,
            self.raw_range(&call.y)?,
        );
        let out_slots_raw =
            self.validate_expert_common(call, out_slots, y_slots_total, MAX_USED)?;
        Ok(ExpertGgufRaw {
            ty: call.ty,
            w_stack: w_raw,
            ids: ids_raw,
            x_q8: x_raw,
            x_per_slot: call.x_per_slot,
            y: y_raw,
            y_slot_stride: call.y_slot_stride,
            k: call.k,
            rows: call.rows,
            n_expert: call.n_expert,
            n_used: call.n_used,
            glu_gate: call
                .glu_gate
                .as_ref()
                .map(|g| self.raw_range(g))
                .transpose()?,
            out_slots: out_slots_raw,
            y_slots: if out_slots.is_some() {
                y_slots_total
            } else {
                0
            },
        })
    }
}

#[cfg(test)]
mod tests;
