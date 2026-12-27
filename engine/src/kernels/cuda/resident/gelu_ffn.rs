//! The GELU-tanh gated activation of the Gemma 4 Humanizer feed-forward block:
//! one launch computing out = 0.5*g*(1 + tanh(sqrt(2/pi)*(g + 0.044715 g^3)))*u.
//!
//! [CudaContext::gelu_ffn] queues the kernel on a [DeviceStream] and returns without waiting for
//! the kernel. It allocates nothing, copies nothing and never synchronizes.
//!
//! Every refusal is a BadRequest and happens before any native call. The function requires a usable
//! backend, m in 1..=65535, and n a multiple of 32 in 32..=65536. The function requires that the
//! three ranges hold m*n floats at 4-byte alignment and that out overlaps neither gate nor up.

use crate::EngError;
use crate::kernels::cuda::context::{
    Claim, CudaContext, DeviceRange, DeviceStream, require_apart, require_fit,
};
use crate::kernels::cuda::native::resident::gelu_ffn::{
    GeluFfnRaw, gelu_ffn_launch, gelu_ffn_q8_launch,
};
use crate::kernels::cuda::resident::quantize_q8_1::{QuantizeCall, q8_1_bytes};

pub(crate) struct GeluFfnCall<'b> {
    pub(crate) out: DeviceRange<'b>,
    pub(crate) gate: DeviceRange<'b>,
    pub(crate) up: DeviceRange<'b>,
    pub(crate) m: usize,
    pub(crate) n: usize,
}

/// Call parameters for [`CudaContext::gelu_ffn_quantized`]: computes GELU-tanh(`gate`) * `up` and
/// packs `block_q8_1` rows into `q8`, either in a single fused launch (`fused = true`, `m <= 64`)
/// or via `gelu_ffn` into `mixed` followed by `quantize_q8_1`.
pub(crate) struct GeluFfnQ8Call<'b> {
    pub(crate) mixed: DeviceRange<'b>,
    pub(crate) q8: DeviceRange<'b>,
    pub(crate) gate: DeviceRange<'b>,
    pub(crate) up: DeviceRange<'b>,
    pub(crate) m: usize,
    pub(crate) n: usize,
    pub(crate) fused: bool,
}

impl CudaContext {
    pub(crate) fn gelu_ffn(
        &self,
        stream: &DeviceStream,
        call: GeluFfnCall<'_>,
    ) -> Result<(), EngError> {
        self.ensure_usable()?;
        let raw = self.plan_gelu_ffn(&call)?;
        self.launch_on(stream, |stream_raw| gelu_ffn_launch(stream_raw, &raw))
    }

    /// Fused GELU-tanh gated activation + `block_q8_1` row quantization (1..=64 rows),
    /// bit-exact with `gelu_ffn` followed by `quantize_q8_1`.
    pub(crate) fn gelu_ffn_q8(
        &self,
        stream: &DeviceStream,
        call: GeluFfnCall<'_>,
    ) -> Result<(), EngError> {
        self.ensure_usable()?;
        let raw = self.plan_gelu_ffn_q8(&call)?;
        self.launch_on(stream, |stream_raw| gelu_ffn_q8_launch(stream_raw, &raw))
    }

    /// Runs [`Self::gelu_ffn_q8`] for a call with `call.fused` set, or [`Self::gelu_ffn`] into
    /// `call.mixed` followed by [`Self::quantize_q8_1`] into `call.q8` otherwise.
    pub(crate) fn gelu_ffn_quantized(
        &self,
        stream: &DeviceStream,
        call: GeluFfnQ8Call<'_>,
    ) -> Result<(), EngError> {
        if call.fused {
            return self.gelu_ffn_q8(
                stream,
                GeluFfnCall {
                    out: call.q8,
                    gate: call.gate,
                    up: call.up,
                    m: call.m,
                    n: call.n,
                },
            );
        }
        self.gelu_ffn(
            stream,
            GeluFfnCall {
                out: call.mixed,
                gate: call.gate,
                up: call.up,
                m: call.m,
                n: call.n,
            },
        )?;
        self.quantize_q8_1(
            stream,
            QuantizeCall {
                x: call.mixed,
                y: call.q8,
                k: call.n,
                ncols: call.m,
            },
        )
    }

    fn plan_gelu_ffn_q8<'b>(&self, call: &GeluFfnCall<'b>) -> Result<GeluFfnRaw<'b>, EngError> {
        let out_raw = self.raw_range(&call.out)?;
        let gate_raw = self.raw_range(&call.gate)?;
        let up_raw = self.raw_range(&call.up)?;
        if !(1..=64).contains(&call.m) {
            return Err(EngError::BadRequest(format!(
                "the gelu_ffn_q8 takes 1 to 64 rows, got {}",
                call.m
            )));
        }
        if !(32..=65_536).contains(&call.n) || !call.n.is_multiple_of(32) {
            return Err(EngError::BadRequest(format!(
                "the gelu_ffn_q8 needs n a multiple of 32 in 32..=65536, got {}",
                call.n
            )));
        }
        let in_bytes = call
            .m
            .checked_mul(call.n)
            .and_then(|v| v.checked_mul(4))
            .ok_or_else(|| EngError::BadRequest("the gelu_ffn_q8 size overflows".to_owned()))?;
        let out_bytes = q8_1_bytes(call.n, call.m)
            .ok_or_else(|| EngError::BadRequest("the gelu_ffn_q8 q8 size overflows".to_owned()))?;
        require_fit("out", &call.out, out_bytes, 4)?;
        require_fit("gate", &call.gate, in_bytes, 4)?;
        require_fit("up", &call.up, in_bytes, 4)?;
        require_apart(
            &Claim::of("out", &call.out, out_bytes),
            &Claim::of("gate", &call.gate, in_bytes),
        )?;
        require_apart(
            &Claim::of("out", &call.out, out_bytes),
            &Claim::of("up", &call.up, in_bytes),
        )?;
        Ok(GeluFfnRaw {
            out: out_raw,
            gate: gate_raw,
            up: up_raw,
            m: call.m,
            n: call.n,
        })
    }

    fn plan_gelu_ffn<'b>(&self, call: &GeluFfnCall<'b>) -> Result<GeluFfnRaw<'b>, EngError> {
        let out_raw = self.raw_range(&call.out)?;
        let gate_raw = self.raw_range(&call.gate)?;
        let up_raw = self.raw_range(&call.up)?;
        let bytes = call
            .m
            .checked_mul(call.n)
            .and_then(|v| v.checked_mul(4))
            .ok_or_else(|| EngError::BadRequest("the gelu_ffn size overflows".to_owned()))?;
        if !(1..=65_535).contains(&call.m) {
            return Err(EngError::BadRequest(format!(
                "the gelu_ffn takes 1 to 65535 rows, got {}",
                call.m
            )));
        }
        if !(32..=65_536).contains(&call.n) || !call.n.is_multiple_of(32) {
            return Err(EngError::BadRequest(format!(
                "the gelu_ffn needs n a multiple of 32 in 32..=65536, got {}",
                call.n
            )));
        }
        require_fit("out", &call.out, bytes, 4)?;
        require_fit("gate", &call.gate, bytes, 4)?;
        require_fit("up", &call.up, bytes, 4)?;
        require_apart(
            &Claim::of("out", &call.out, bytes),
            &Claim::of("gate", &call.gate, bytes),
        )?;
        require_apart(
            &Claim::of("out", &call.out, bytes),
            &Claim::of("up", &call.up, bytes),
        )?;
        Ok(GeluFfnRaw {
            out: out_raw,
            gate: gate_raw,
            up: up_raw,
            m: call.m,
            n: call.n,
        })
    }
}

#[cfg(test)]
mod tests;
