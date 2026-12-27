//! Staged GGUF shared-expert execution. One row runs the original path. An exact batched window
//! runs the shared expert once per row on that row's slices of the plan's slots.
#![cfg_attr(
    not(test),
    allow(dead_code, reason = "staged for GGUF decode integration")
)]

use super::super::step::GgufDecodePrecision;
use super::{
    step::{FlashStep, refuse},
    step_plan::{Site, Slot},
};
use crate::{
    EngError,
    family::{hf_names::layer_name, project::cuda::CudaWeight, step::rows::NativeRow},
    kernels::cuda::prefill::swiglu_rows::{SwigluRowsCall, SwigluRowsShape},
};

impl FlashStep<'_> {
    /// Writes the ungated shared expert output to `SharedOut`. The MoE combine applies the shared
    /// expert's gate.
    pub(super) fn gguf_shared_expert(&self, layer: usize) -> Result<(), EngError> {
        self.gguf_shared_expert_rows(layer, 1)
    }

    /// The shared expert for `m` rows: each row runs the same exact one-row projections and
    /// SwiGLU on its slices of `Mixed(Mlp)`, `SharedGu`, `SharedAct` and `SharedOut`.
    pub(super) fn gguf_shared_expert_rows(&self, layer: usize, m: usize) -> Result<(), EngError> {
        if self.shared_prefill() {
            return Err(refuse("GGUF shared expert supports decode only".into()));
        }
        if m == 0 || m > self.rows {
            return Err(refuse(format!(
                "GGUF shared expert takes 1 to {} rows, got {m}",
                self.rows
            )));
        }
        if !self.layers.contains(&layer) {
            return Err(refuse(
                "GGUF shared expert layer is outside the owner window".into(),
            ));
        }
        let (hidden, shared) = (self.geometry.hidden, self.geometry.shared_inter);
        let twilight = shared
            .checked_mul(2)
            .ok_or_else(|| refuse("shared expert width overflows".into()))?;
        for r in 0..m {
            let x_row = self.slot_row(Slot::Mixed(Site::Mlp), r, hidden)?;
            let act_row = self.slot_row(Slot::SharedAct, r, shared)?;
            let out_row = self.slot_row(Slot::SharedOut, r, hidden)?;
            let gu_row = self.slot_row(Slot::SharedGu, r, twilight)?;
            self.gguf_shared_expert_row(
                layer, &x_row, &act_row, &out_row, &gu_row, hidden, shared,
            )?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn gguf_shared_expert_row(
        &self,
        layer: usize,
        x: &crate::kernels::cuda::DeviceRange<'_>,
        act: &crate::kernels::cuda::DeviceRange<'_>,
        out: &crate::kernels::cuda::DeviceRange<'_>,
        gu: &crate::kernels::cuda::DeviceRange<'_>,
        hidden: usize,
        shared: usize,
    ) -> Result<(), EngError> {
        let [gate, up, down] = ["gate_proj", "up_proj", "down_proj"]
            .map(|s| layer_name(layer, &format!("mlp.shared_expert.{s}")));
        let native = |name: &str, k, n| match self.weights.get(name) {
            Some(CudaWeight::Native { weight, .. })
                if weight.k() == k && weight.n_rows() == n && weight.experts().is_none() =>
            {
                Ok(weight)
            }
            _ => Err(refuse(format!(
                "{name} is not a compatible native GGUF projection"
            ))),
        };
        let gate_w = native(&gate, hidden, shared)?;
        let up_w = native(&up, hidden, shared)?;
        let _down_w = native(&down, shared, hidden)?;
        let twice = shared
            .checked_mul(2)
            .ok_or_else(|| refuse("shared expert width overflows".into()))?;
        let x = *x;
        let act = *act;
        let out = *out;
        let gu = *gu;
        #[cfg(test)]
        let precise = std::env::var_os("FIFI_FLASH_GGUF_TEST_SHARED_PRECISE").is_some();
        #[cfg(test)]
        let exact = !precise && !crate::family::qwen::flash_next::load::gguf::native_f16::enabled();
        #[cfg(not(test))]
        let exact = true;
        if exact
            && self.gguf_decode_precision() == GgufDecodePrecision::Exact
            && NativeRow::try_exact_swiglu(&self.ctx, &self.stream, gate_w, up_w, x, act)?
        {
            return self.project(&down, act, out, 1);
        }
        let gu = gu.buffer().range(gu.offset(), twice * 4)?;
        #[cfg(test)]
        if precise {
            self.gguf_shared_precise(&gate, x, gu.buffer().range(gu.offset(), shared * 4)?)?;
            self.gguf_shared_precise(
                &up,
                x,
                gu.buffer().range(gu.offset() + shared * 4, shared * 4)?,
            )?;
        } else {
            self.project_group(&[(&gate, 0, shared), (&up, shared, shared)], x, &gu, 1)?;
        }
        #[cfg(not(test))]
        self.project_group(&[(&gate, 0, shared), (&up, shared, shared)], x, &gu, 1)?;
        self.ctx.swiglu_rows(
            &self.stream,
            SwigluRowsCall {
                shape: SwigluRowsShape {
                    rows: 1,
                    n_ff: shared,
                    up_off: shared,
                    ld_in: twice,
                    ld_out: shared,
                },
                gu,
                act,
            },
        )?;
        #[cfg(test)]
        if precise {
            return self.gguf_shared_precise(&down, act, out);
        }
        self.project(&down, act, out, 1)
    }

    /// Precision ablation only: Q6_K F32, or Q8_0 dequantizing GEMM with FP16
    /// intermediates. This is not a production dispatch or a parity guarantee.
    #[cfg(test)]
    fn gguf_shared_precise(
        &self,
        name: &str,
        input: crate::kernels::cuda::DeviceRange<'_>,
        output: crate::kernels::cuda::DeviceRange<'_>,
    ) -> Result<(), EngError> {
        use super::step::project_q6_f32;
        use crate::{
            family::step::rows::NativeRow,
            kernels::cuda::{prefill::gemm_dq::GemmDqTypedCall, resident::matvec_q::QuantType},
        };
        let Some(CudaWeight::Native { weight, .. }) = self.weights.get(name) else {
            return Err(refuse(format!("{name}: expected native shared projection")));
        };
        match weight.quant() {
            QuantType::Q6K => project_q6_f32(
                &self.ctx,
                &self.stream,
                NativeRow {
                    weight,
                    input,
                    output,
                },
            ),
            QuantType::Q80 => self.ctx.gemm_dq_codebook(
                &self.stream,
                QuantType::Q80,
                GemmDqTypedCall {
                    w: weight.buffer().range(0, weight.buffer().bytes())?,
                    x: input,
                    y: output,
                    k: weight.k(),
                    rows: weight.n_rows(),
                    ncols: 1,
                    x_col_stride: 0,
                    y_col_stride: 0,
                    x_f32: true,
                },
            ),
            ty => Err(refuse(format!(
                "{name}: unsupported shared precision probe {ty:?}"
            ))),
        }
    }
}
