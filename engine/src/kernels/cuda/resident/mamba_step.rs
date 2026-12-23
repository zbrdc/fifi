//! Safe resident wrappers for the shared Mamba-2 decode-step kernels in `native/mamba_step.cu`:
//! causal depthwise conv1d step, selective SSM update, SiLU-gated grouped RMSNorm, and residual add.
//!
//! Available to every Mamba-2 architecture (`nemotron35`, `nemotron_h_moe`, and future hybrid SSM
//! families) through [`CudaContext`]. Every call is launch-only on the caller's [`DeviceStream`].

#![cfg_attr(
    not(test),
    expect(
        dead_code,
        reason = "shared Mamba-2 device wrapper staged for Walk/LoopStep mixer wiring"
    )
)]

use crate::EngError;
use crate::kernels::cuda::context::{Claim, require_apart, require_fit};
pub(crate) use crate::kernels::cuda::native::resident::mamba_step::MAMBA_SSD_CHUNK;
use crate::kernels::cuda::native::resident::mamba_step::{
    MAMBA_SSD_MAX_CHUNKS, MambaConv1dPrefillRaw, MambaConv1dRaw, MambaGatedNormPrefillRaw,
    MambaGatedNormRaw, MambaResidualRaw, MambaSsdPrefillRaw, MambaSsmPrefillRaw, MambaSsmRaw,
    mamba_conv1d_prefill_launch, mamba_conv1d_step_fast_launch, mamba_conv1d_step_launch,
    mamba_gated_norm_fast_launch, mamba_gated_norm_launch, mamba_gated_norm_prefill_launch,
    mamba_residual_fast_launch, mamba_residual_launch, mamba_ssd_prefill_launch,
    mamba_ssm_prefill_launch, mamba_ssm_step_fast_launch, mamba_ssm_step_launch,
};
use crate::kernels::cuda::{CudaContext, DeviceRange, DeviceStream};

const FLOAT: usize = size_of::<f32>();

/// Bounded `(s_scratch_bytes, g_scratch_bytes)` required by [`CudaContext::mamba_ssd_prefill`]
/// for any `n_rows >= 1`. Both sizes are multiples of 16 bytes.
pub(crate) fn mamba_ssd_scratch_bytes(
    num_heads: usize,
    state_size: usize,
) -> Option<(usize, usize)> {
    let g_bytes = MAMBA_SSD_MAX_CHUNKS
        .checked_mul(num_heads)?
        .checked_mul(MAMBA_SSD_CHUNK)?
        .checked_mul(FLOAT)?;
    let s_bytes = g_bytes.checked_mul(state_size)?;
    Some((s_bytes, g_bytes))
}

pub(crate) struct MambaConv1dCall<'b> {
    pub(crate) conv_state: DeviceRange<'b>,
    pub(crate) xbc: DeviceRange<'b>,
    pub(crate) weight: DeviceRange<'b>,
    pub(crate) bias: DeviceRange<'b>,
    pub(crate) out: DeviceRange<'b>,
    pub(crate) nonfinite: DeviceRange<'b>,
    pub(crate) conv_dim: usize,
    pub(crate) conv_kernel: usize,
}

pub(crate) struct MambaSsmCall<'b> {
    pub(crate) ssm_state: DeviceRange<'b>,
    pub(crate) x: DeviceRange<'b>,
    pub(crate) b: DeviceRange<'b>,
    pub(crate) c: DeviceRange<'b>,
    pub(crate) dt: DeviceRange<'b>,
    pub(crate) dt_bias: DeviceRange<'b>,
    pub(crate) a_log: DeviceRange<'b>,
    pub(crate) d: DeviceRange<'b>,
    pub(crate) out: DeviceRange<'b>,
    pub(crate) nonfinite: DeviceRange<'b>,
    pub(crate) num_heads: usize,
    pub(crate) head_dim: usize,
    pub(crate) state_size: usize,
    pub(crate) n_groups: usize,
    pub(crate) time_step_min: f32,
}

pub(crate) struct MambaGatedNormCall<'b> {
    pub(crate) scan: DeviceRange<'b>,
    pub(crate) gate: DeviceRange<'b>,
    pub(crate) weight: DeviceRange<'b>,
    pub(crate) out: DeviceRange<'b>,
    pub(crate) nonfinite: DeviceRange<'b>,
    pub(crate) total: usize,
    pub(crate) group_size: usize,
    pub(crate) eps: f32,
}

pub(crate) struct MambaResidualCall<'b> {
    pub(crate) y: DeviceRange<'b>,
    pub(crate) residual: DeviceRange<'b>,
    pub(crate) out: DeviceRange<'b>,
    pub(crate) nonfinite: DeviceRange<'b>,
    pub(crate) total: usize,
}

fn bad(msg: impl Into<String>) -> EngError {
    EngError::BadRequest(format!("mamba_step: {}", msg.into()))
}

impl CudaContext {
    pub(crate) fn mamba_conv1d_step(
        &self,
        stream: &DeviceStream,
        call: MambaConv1dCall<'_>,
    ) -> Result<(), EngError> {
        self.ensure_usable()?;
        let state_bytes = call
            .conv_dim
            .checked_mul(call.conv_kernel)
            .and_then(|n| n.checked_mul(FLOAT))
            .ok_or_else(|| bad("conv state byte size overflow"))?;
        let vec_bytes = call
            .conv_dim
            .checked_mul(FLOAT)
            .ok_or_else(|| bad("conv vector byte size overflow"))?;
        if call.conv_dim == 0 || call.conv_kernel == 0 {
            return Err(bad("conv_dim and conv_kernel must be positive"));
        }
        require_fit("conv_state", &call.conv_state, state_bytes, FLOAT)?;
        require_fit("xbc", &call.xbc, vec_bytes, FLOAT)?;
        require_fit("weight", &call.weight, state_bytes, FLOAT)?;
        require_fit("bias", &call.bias, vec_bytes, FLOAT)?;
        require_fit("out", &call.out, vec_bytes, FLOAT)?;
        require_fit("nonfinite", &call.nonfinite, FLOAT, FLOAT)?;
        let st = Claim::of("conv_state", &call.conv_state, state_bytes);
        let xbc = Claim::of("xbc", &call.xbc, vec_bytes);
        let w = Claim::of("weight", &call.weight, state_bytes);
        let b = Claim::of("bias", &call.bias, vec_bytes);
        let out = Claim::of("out", &call.out, vec_bytes);
        let nf = Claim::of("nonfinite", &call.nonfinite, FLOAT);
        for other in [&xbc, &w, &b, &out, &nf] {
            require_apart(&st, other)?;
        }
        for other in [&xbc, &w, &b, &nf] {
            require_apart(&out, other)?;
        }
        let raw = MambaConv1dRaw {
            conv_state: self.raw_range(&call.conv_state)?,
            xbc: self.raw_range(&call.xbc)?,
            weight: self.raw_range(&call.weight)?,
            bias: self.raw_range(&call.bias)?,
            out: self.raw_range(&call.out)?,
            nonfinite: self.raw_range(&call.nonfinite)?,
            conv_dim: call.conv_dim,
            conv_kernel: call.conv_kernel,
        };
        self.launch_on(stream, move |raw_stream| {
            mamba_conv1d_step_launch(raw_stream, &raw)
        })
    }

    pub(crate) fn mamba_ssm_step(
        &self,
        stream: &DeviceStream,
        call: MambaSsmCall<'_>,
    ) -> Result<(), EngError> {
        self.ensure_usable()?;
        if call.num_heads == 0
            || call.head_dim == 0
            || call.state_size == 0
            || call.n_groups == 0
            || !call.num_heads.is_multiple_of(call.n_groups)
            || !call.time_step_min.is_finite()
        {
            return Err(bad("invalid SSM geometry or time_step_min"));
        }
        let total = call
            .num_heads
            .checked_mul(call.head_dim)
            .ok_or_else(|| bad("SSM total width overflow"))?;
        let state_bytes = total
            .checked_mul(call.state_size)
            .and_then(|n| n.checked_mul(FLOAT))
            .ok_or_else(|| bad("SSM state byte size overflow"))?;
        let total_bytes = total
            .checked_mul(FLOAT)
            .ok_or_else(|| bad("SSM vector byte size overflow"))?;
        let group_bytes = call
            .n_groups
            .checked_mul(call.state_size)
            .and_then(|n| n.checked_mul(FLOAT))
            .ok_or_else(|| bad("SSM group byte size overflow"))?;
        let head_bytes = call
            .num_heads
            .checked_mul(FLOAT)
            .ok_or_else(|| bad("SSM head byte size overflow"))?;
        require_fit("ssm_state", &call.ssm_state, state_bytes, FLOAT)?;
        require_fit("x", &call.x, total_bytes, FLOAT)?;
        require_fit("b", &call.b, group_bytes, FLOAT)?;
        require_fit("c", &call.c, group_bytes, FLOAT)?;
        require_fit("dt", &call.dt, head_bytes, FLOAT)?;
        require_fit("dt_bias", &call.dt_bias, head_bytes, FLOAT)?;
        require_fit("a_log", &call.a_log, head_bytes, FLOAT)?;
        require_fit("d", &call.d, head_bytes, FLOAT)?;
        require_fit("out", &call.out, total_bytes, FLOAT)?;
        require_fit("nonfinite", &call.nonfinite, FLOAT, FLOAT)?;
        let st = Claim::of("ssm_state", &call.ssm_state, state_bytes);
        let out = Claim::of("out", &call.out, total_bytes);
        let nf = Claim::of("nonfinite", &call.nonfinite, FLOAT);
        let inputs = [
            Claim::of("x", &call.x, total_bytes),
            Claim::of("b", &call.b, group_bytes),
            Claim::of("c", &call.c, group_bytes),
            Claim::of("dt", &call.dt, head_bytes),
            Claim::of("dt_bias", &call.dt_bias, head_bytes),
            Claim::of("a_log", &call.a_log, head_bytes),
            Claim::of("d", &call.d, head_bytes),
        ];
        for input in &inputs {
            require_apart(&st, input)?;
        }
        require_apart(&st, &out)?;
        require_apart(&st, &nf)?;
        require_apart(&out, &nf)?;
        let raw = MambaSsmRaw {
            ssm_state: self.raw_range(&call.ssm_state)?,
            x: self.raw_range(&call.x)?,
            b: self.raw_range(&call.b)?,
            c: self.raw_range(&call.c)?,
            dt: self.raw_range(&call.dt)?,
            dt_bias: self.raw_range(&call.dt_bias)?,
            a_log: self.raw_range(&call.a_log)?,
            d: self.raw_range(&call.d)?,
            gate: None,
            out: self.raw_range(&call.out)?,
            nonfinite: self.raw_range(&call.nonfinite)?,
            num_heads: call.num_heads,
            head_dim: call.head_dim,
            state_size: call.state_size,
            n_groups: call.n_groups,
            time_step_min: call.time_step_min,
        };
        self.launch_on(stream, move |raw_stream| {
            mamba_ssm_step_launch(raw_stream, &raw)
        })
    }

    pub(crate) fn mamba_gated_norm(
        &self,
        stream: &DeviceStream,
        call: MambaGatedNormCall<'_>,
    ) -> Result<(), EngError> {
        self.ensure_usable()?;
        if call.total == 0
            || call.group_size == 0
            || !call.total.is_multiple_of(call.group_size)
            || !call.eps.is_finite()
        {
            return Err(bad("invalid gated norm geometry or epsilon"));
        }
        let bytes = call
            .total
            .checked_mul(FLOAT)
            .ok_or_else(|| bad("gated norm byte size overflow"))?;
        require_fit("scan", &call.scan, bytes, FLOAT)?;
        require_fit("gate", &call.gate, bytes, FLOAT)?;
        require_fit("weight", &call.weight, bytes, FLOAT)?;
        require_fit("out", &call.out, bytes, FLOAT)?;
        require_fit("nonfinite", &call.nonfinite, FLOAT, FLOAT)?;
        let out = Claim::of("out", &call.out, bytes);
        let nf = Claim::of("nonfinite", &call.nonfinite, FLOAT);
        require_apart(&out, &nf)?;
        let raw = MambaGatedNormRaw {
            scan: self.raw_range(&call.scan)?,
            gate: Some(self.raw_range(&call.gate)?),
            weight: self.raw_range(&call.weight)?,
            out: self.raw_range(&call.out)?,
            nonfinite: self.raw_range(&call.nonfinite)?,
            total: call.total,
            group_size: call.group_size,
            eps: call.eps,
        };
        self.launch_on(stream, move |raw_stream| {
            mamba_gated_norm_launch(raw_stream, &raw)
        })
    }

    pub(crate) fn mamba_residual_add(
        &self,
        stream: &DeviceStream,
        call: MambaResidualCall<'_>,
    ) -> Result<(), EngError> {
        self.ensure_usable()?;
        if call.total == 0 {
            return Err(bad("total must be positive"));
        }
        let bytes = call
            .total
            .checked_mul(FLOAT)
            .ok_or_else(|| bad("residual byte size overflow"))?;
        require_fit("y", &call.y, bytes, FLOAT)?;
        require_fit("residual", &call.residual, bytes, FLOAT)?;
        require_fit("out", &call.out, bytes, FLOAT)?;
        require_fit("nonfinite", &call.nonfinite, FLOAT, FLOAT)?;
        let out = Claim::of("out", &call.out, bytes);
        let nf = Claim::of("nonfinite", &call.nonfinite, FLOAT);
        require_apart(&out, &nf)?;
        let raw = MambaResidualRaw {
            y: self.raw_range(&call.y)?,
            residual: self.raw_range(&call.residual)?,
            out: self.raw_range(&call.out)?,
            nonfinite: self.raw_range(&call.nonfinite)?,
            total: call.total,
        };
        self.launch_on(stream, move |raw_stream| {
            mamba_residual_launch(raw_stream, &raw)
        })
    }

    /// Fast zero-memset depthwise conv1d step (unrolled `conv_kernel == 4`). Caller clears
    /// `nonfinite` once per step.
    pub(crate) fn mamba_conv1d_step_fast(
        &self,
        stream: &DeviceStream,
        call: MambaConv1dCall<'_>,
    ) -> Result<(), EngError> {
        self.ensure_usable()?;
        let state_bytes = call
            .conv_dim
            .checked_mul(call.conv_kernel)
            .and_then(|n| n.checked_mul(FLOAT))
            .ok_or_else(|| bad("conv state byte size overflow"))?;
        let vec_bytes = call
            .conv_dim
            .checked_mul(FLOAT)
            .ok_or_else(|| bad("conv vector byte size overflow"))?;
        if call.conv_dim == 0 || call.conv_kernel == 0 {
            return Err(bad("conv_dim and conv_kernel must be positive"));
        }
        require_fit("conv_state", &call.conv_state, state_bytes, FLOAT)?;
        require_fit("xbc", &call.xbc, vec_bytes, FLOAT)?;
        require_fit("weight", &call.weight, state_bytes, FLOAT)?;
        require_fit("bias", &call.bias, vec_bytes, FLOAT)?;
        require_fit("out", &call.out, vec_bytes, FLOAT)?;
        require_fit("nonfinite", &call.nonfinite, FLOAT, FLOAT)?;
        let st = Claim::of("conv_state", &call.conv_state, state_bytes);
        let xbc = Claim::of("xbc", &call.xbc, vec_bytes);
        let w = Claim::of("weight", &call.weight, state_bytes);
        let b = Claim::of("bias", &call.bias, vec_bytes);
        let out = Claim::of("out", &call.out, vec_bytes);
        let nf = Claim::of("nonfinite", &call.nonfinite, FLOAT);
        for other in [&xbc, &w, &b, &out, &nf] {
            require_apart(&st, other)?;
        }
        for other in [&xbc, &w, &b, &nf] {
            require_apart(&out, other)?;
        }
        let raw = MambaConv1dRaw {
            conv_state: self.raw_range(&call.conv_state)?,
            xbc: self.raw_range(&call.xbc)?,
            weight: self.raw_range(&call.weight)?,
            bias: self.raw_range(&call.bias)?,
            out: self.raw_range(&call.out)?,
            nonfinite: self.raw_range(&call.nonfinite)?,
            conv_dim: call.conv_dim,
            conv_kernel: call.conv_kernel,
        };
        self.launch_on(stream, move |raw_stream| {
            mamba_conv1d_step_fast_launch(raw_stream, &raw)
        })
    }

    /// Fast zero-memset warp-coalesced selective SSM step with lane-0 per-head precompute and
    /// optional fused SiLU gate (`gate: Some(...)`). Caller clears `nonfinite` once per step.
    pub(crate) fn mamba_ssm_step_fast(
        &self,
        stream: &DeviceStream,
        call: MambaSsmCall<'_>,
        gate: Option<DeviceRange<'_>>,
    ) -> Result<(), EngError> {
        self.ensure_usable()?;
        if call.num_heads == 0
            || call.head_dim == 0
            || call.state_size == 0
            || call.n_groups == 0
            || !call.num_heads.is_multiple_of(call.n_groups)
            || !call.time_step_min.is_finite()
            || call.time_step_min < 0.0
        {
            return Err(bad("invalid SSM geometry or negative time_step_min"));
        }
        let total = call
            .num_heads
            .checked_mul(call.head_dim)
            .ok_or_else(|| bad("SSM total width overflow"))?;
        let state_bytes = total
            .checked_mul(call.state_size)
            .and_then(|n| n.checked_mul(FLOAT))
            .ok_or_else(|| bad("SSM state byte size overflow"))?;
        let total_bytes = total
            .checked_mul(FLOAT)
            .ok_or_else(|| bad("SSM vector byte size overflow"))?;
        let group_bytes = call
            .n_groups
            .checked_mul(call.state_size)
            .and_then(|n| n.checked_mul(FLOAT))
            .ok_or_else(|| bad("SSM group byte size overflow"))?;
        let head_bytes = call
            .num_heads
            .checked_mul(FLOAT)
            .ok_or_else(|| bad("SSM head byte size overflow"))?;
        require_fit("ssm_state", &call.ssm_state, state_bytes, FLOAT)?;
        require_fit("x", &call.x, total_bytes, FLOAT)?;
        require_fit("b", &call.b, group_bytes, FLOAT)?;
        require_fit("c", &call.c, group_bytes, FLOAT)?;
        require_fit("dt", &call.dt, head_bytes, FLOAT)?;
        require_fit("dt_bias", &call.dt_bias, head_bytes, FLOAT)?;
        require_fit("a_log", &call.a_log, head_bytes, FLOAT)?;
        require_fit("d", &call.d, head_bytes, FLOAT)?;
        require_fit("out", &call.out, total_bytes, FLOAT)?;
        require_fit("nonfinite", &call.nonfinite, FLOAT, FLOAT)?;
        let st = Claim::of("ssm_state", &call.ssm_state, state_bytes);
        let out = Claim::of("out", &call.out, total_bytes);
        let nf = Claim::of("nonfinite", &call.nonfinite, FLOAT);
        let inputs = [
            Claim::of("x", &call.x, total_bytes),
            Claim::of("b", &call.b, group_bytes),
            Claim::of("c", &call.c, group_bytes),
            Claim::of("dt", &call.dt, head_bytes),
            Claim::of("dt_bias", &call.dt_bias, head_bytes),
            Claim::of("a_log", &call.a_log, head_bytes),
            Claim::of("d", &call.d, head_bytes),
        ];
        for input in &inputs {
            require_apart(&st, input)?;
        }
        require_apart(&st, &out)?;
        require_apart(&st, &nf)?;
        require_apart(&out, &nf)?;
        let gate_raw = match &gate {
            Some(g) => {
                require_fit("gate", g, total_bytes, FLOAT)?;
                require_apart(&st, &Claim::of("gate", g, total_bytes))?;
                Some(self.raw_range(g)?)
            }
            None => None,
        };
        let raw = MambaSsmRaw {
            ssm_state: self.raw_range(&call.ssm_state)?,
            x: self.raw_range(&call.x)?,
            b: self.raw_range(&call.b)?,
            c: self.raw_range(&call.c)?,
            dt: self.raw_range(&call.dt)?,
            dt_bias: self.raw_range(&call.dt_bias)?,
            a_log: self.raw_range(&call.a_log)?,
            d: self.raw_range(&call.d)?,
            gate: gate_raw,
            out: self.raw_range(&call.out)?,
            nonfinite: self.raw_range(&call.nonfinite)?,
            num_heads: call.num_heads,
            head_dim: call.head_dim,
            state_size: call.state_size,
            n_groups: call.n_groups,
            time_step_min: call.time_step_min,
        };
        self.launch_on(stream, move |raw_stream| {
            mamba_ssm_step_fast_launch(raw_stream, &raw)
        })
    }

    /// Fast zero-memset grouped RMSNorm (1 CTA of 128 threads per group with warp-shuffle
    /// reduction). Pass `gate: None` when `mamba_ssm_step_fast` already fused the SiLU gate.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mamba_gated_norm_fast(
        &self,
        stream: &DeviceStream,
        scan: DeviceRange<'_>,
        gate: Option<DeviceRange<'_>>,
        weight: DeviceRange<'_>,
        out: DeviceRange<'_>,
        nonfinite: DeviceRange<'_>,
        total: usize,
        group_size: usize,
        eps: f32,
    ) -> Result<(), EngError> {
        self.ensure_usable()?;
        if total == 0
            || group_size == 0
            || !total.is_multiple_of(group_size)
            || total / group_size > 65535
            || !eps.is_finite()
            || eps <= 0.0
        {
            return Err(bad("invalid gated norm geometry or non-positive epsilon"));
        }
        let bytes = total
            .checked_mul(FLOAT)
            .ok_or_else(|| bad("gated norm byte size overflow"))?;
        require_fit("scan", &scan, bytes, FLOAT)?;
        require_fit("weight", &weight, bytes, FLOAT)?;
        require_fit("out", &out, bytes, FLOAT)?;
        require_fit("nonfinite", &nonfinite, FLOAT, FLOAT)?;
        let out_claim = Claim::of("out", &out, bytes);
        let nf_claim = Claim::of("nonfinite", &nonfinite, FLOAT);
        require_apart(&out_claim, &nf_claim)?;
        require_apart(&out_claim, &Claim::of("weight", &weight, bytes))?;
        let scan_raw = self.raw_range(&scan)?;
        let out_raw = self.raw_range(&out)?;
        if out_raw.address() != scan_raw.address() {
            require_apart(&out_claim, &Claim::of("scan", &scan, bytes))?;
        }
        let gate_raw = match &gate {
            Some(g) => {
                require_fit("gate", g, bytes, FLOAT)?;
                require_apart(&out_claim, &Claim::of("gate", g, bytes))?;
                Some(self.raw_range(g)?)
            }
            None => None,
        };
        let raw = MambaGatedNormRaw {
            scan: scan_raw,
            gate: gate_raw,
            weight: self.raw_range(&weight)?,
            out: out_raw,
            nonfinite: self.raw_range(&nonfinite)?,
            total,
            group_size,
            eps,
        };
        self.launch_on(stream, move |raw_stream| {
            mamba_gated_norm_fast_launch(raw_stream, &raw)
        })
    }

    /// Fast zero-memset vectorized `float4` residual add. Caller clears `nonfinite` once per step.
    pub(crate) fn mamba_residual_add_fast(
        &self,
        stream: &DeviceStream,
        call: MambaResidualCall<'_>,
    ) -> Result<(), EngError> {
        self.ensure_usable()?;
        if call.total == 0 {
            return Err(bad("total must be positive"));
        }
        let bytes = call
            .total
            .checked_mul(FLOAT)
            .ok_or_else(|| bad("residual byte size overflow"))?;
        require_fit("y", &call.y, bytes, FLOAT)?;
        require_fit("residual", &call.residual, bytes, FLOAT)?;
        require_fit("out", &call.out, bytes, FLOAT)?;
        require_fit("nonfinite", &call.nonfinite, FLOAT, FLOAT)?;
        let out_claim = Claim::of("out", &call.out, bytes);
        let nf_claim = Claim::of("nonfinite", &call.nonfinite, FLOAT);
        require_apart(&out_claim, &nf_claim)?;
        let y_raw = self.raw_range(&call.y)?;
        let r_raw = self.raw_range(&call.residual)?;
        let out_raw = self.raw_range(&call.out)?;
        if out_raw.address() != y_raw.address() {
            require_apart(&out_claim, &Claim::of("y", &call.y, bytes))?;
        }
        if out_raw.address() != r_raw.address() {
            require_apart(&out_claim, &Claim::of("residual", &call.residual, bytes))?;
        }
        let raw = MambaResidualRaw {
            y: y_raw,
            residual: r_raw,
            out: out_raw,
            nonfinite: self.raw_range(&call.nonfinite)?,
            total: call.total,
        };
        self.launch_on(stream, move |raw_stream| {
            mamba_residual_fast_launch(raw_stream, &raw)
        })
    }

    /// Zero-memset batched causal depthwise conv1d prefill across `n_rows` rows.
    /// Reads `xBC` directly from `proj[t, inner_size..inner_size + conv_dim]`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mamba_conv1d_prefill(
        &self,
        stream: &DeviceStream,
        conv_state: DeviceRange<'_>,
        proj: DeviceRange<'_>,
        weight: DeviceRange<'_>,
        bias: DeviceRange<'_>,
        conv_out: DeviceRange<'_>,
        nonfinite: DeviceRange<'_>,
        n_rows: usize,
        conv_dim: usize,
        conv_kernel: usize,
        inner_size: usize,
        proj_dim: usize,
    ) -> Result<(), EngError> {
        self.ensure_usable()?;
        if n_rows == 0
            || conv_dim == 0
            || conv_kernel == 0
            || proj_dim == 0
            || inner_size > proj_dim
            || conv_dim > proj_dim - inner_size
        {
            return Err(bad("invalid conv1d_prefill geometry"));
        }
        let state_bytes = conv_dim
            .checked_mul(conv_kernel)
            .and_then(|n| n.checked_mul(FLOAT))
            .ok_or_else(|| bad("conv state byte size overflow"))?;
        let vec_bytes = conv_dim
            .checked_mul(FLOAT)
            .ok_or_else(|| bad("conv bias byte size overflow"))?;
        let proj_bytes = n_rows
            .checked_mul(proj_dim)
            .and_then(|n| n.checked_mul(FLOAT))
            .ok_or_else(|| bad("conv proj byte size overflow"))?;
        let out_bytes = n_rows
            .checked_mul(conv_dim)
            .and_then(|n| n.checked_mul(FLOAT))
            .ok_or_else(|| bad("conv out byte size overflow"))?;
        require_fit("conv_state", &conv_state, state_bytes, FLOAT)?;
        require_fit("proj", &proj, proj_bytes, FLOAT)?;
        require_fit("weight", &weight, state_bytes, FLOAT)?;
        require_fit("bias", &bias, vec_bytes, FLOAT)?;
        require_fit("conv_out", &conv_out, out_bytes, FLOAT)?;
        require_fit("nonfinite", &nonfinite, FLOAT, FLOAT)?;
        let st = Claim::of("conv_state", &conv_state, state_bytes);
        let pr = Claim::of("proj", &proj, proj_bytes);
        let wt = Claim::of("weight", &weight, state_bytes);
        let bi = Claim::of("bias", &bias, vec_bytes);
        let co = Claim::of("conv_out", &conv_out, out_bytes);
        let nf = Claim::of("nonfinite", &nonfinite, FLOAT);
        for other in [&pr, &wt, &bi, &co, &nf] {
            require_apart(&st, other)?;
        }
        for other in [&pr, &wt, &bi, &nf] {
            require_apart(&co, other)?;
        }
        let raw = MambaConv1dPrefillRaw {
            conv_state: self.raw_range(&conv_state)?,
            proj: self.raw_range(&proj)?,
            weight: self.raw_range(&weight)?,
            bias: self.raw_range(&bias)?,
            conv_out: self.raw_range(&conv_out)?,
            nonfinite: self.raw_range(&nonfinite)?,
            n_rows,
            conv_dim,
            conv_kernel,
            inner_size,
            proj_dim,
        };
        self.launch_on(stream, move |raw_stream| {
            mamba_conv1d_prefill_launch(raw_stream, &raw)
        })
    }

    /// Zero-memset register-resident selective SSM prefill across `n_rows` rows.
    /// Reads/writes `ssm_state` once per prefill (`state_size` 128 or 256, 16-byte aligned).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mamba_ssm_prefill(
        &self,
        stream: &DeviceStream,
        ssm_state: DeviceRange<'_>,
        conv_out: DeviceRange<'_>,
        proj: DeviceRange<'_>,
        dt_bias: DeviceRange<'_>,
        a_log: DeviceRange<'_>,
        d: DeviceRange<'_>,
        out: DeviceRange<'_>,
        nonfinite: DeviceRange<'_>,
        n_rows: usize,
        num_heads: usize,
        head_dim: usize,
        state_size: usize,
        n_groups: usize,
        conv_dim: usize,
        proj_dim: usize,
        time_step_min: f32,
        fuse_gate: bool,
    ) -> Result<(), EngError> {
        self.ensure_usable()?;
        if n_rows == 0
            || num_heads == 0
            || head_dim == 0
            || n_groups == 0
            || (state_size != 128 && state_size != 256)
            || !num_heads.is_multiple_of(n_groups)
            || !time_step_min.is_finite()
            || time_step_min < 0.0
        {
            return Err(bad("invalid ssm_prefill geometry or parameters"));
        }
        let inner_size = num_heads
            .checked_mul(head_dim)
            .ok_or_else(|| bad("inner_size overflow"))?;
        let grouped = n_groups
            .checked_mul(state_size)
            .ok_or_else(|| bad("grouped state overflow"))?;
        let min_conv_dim = grouped
            .checked_mul(2)
            .and_then(|g2| inner_size.checked_add(g2))
            .ok_or_else(|| bad("min_conv_dim overflow"))?;
        if conv_dim < min_conv_dim
            || !inner_size.is_multiple_of(4)
            || !conv_dim.is_multiple_of(4)
            || inner_size > proj_dim
            || conv_dim > proj_dim - inner_size
            || num_heads > proj_dim - inner_size - conv_dim
        {
            return Err(bad("invalid ssm_prefill strides or alignment"));
        }
        let state_bytes = inner_size
            .checked_mul(state_size)
            .and_then(|n| n.checked_mul(FLOAT))
            .ok_or_else(|| bad("ssm_state byte size overflow"))?;
        let conv_bytes = n_rows
            .checked_mul(conv_dim)
            .and_then(|n| n.checked_mul(FLOAT))
            .ok_or_else(|| bad("conv_out byte size overflow"))?;
        let proj_bytes = n_rows
            .checked_mul(proj_dim)
            .and_then(|n| n.checked_mul(FLOAT))
            .ok_or_else(|| bad("proj byte size overflow"))?;
        let out_bytes = n_rows
            .checked_mul(inner_size)
            .and_then(|n| n.checked_mul(FLOAT))
            .ok_or_else(|| bad("out byte size overflow"))?;
        let head_bytes = num_heads
            .checked_mul(FLOAT)
            .ok_or_else(|| bad("head byte size overflow"))?;
        require_fit("ssm_state", &ssm_state, state_bytes, 16)?;
        require_fit("conv_out", &conv_out, conv_bytes, 16)?;
        require_fit("proj", &proj, proj_bytes, FLOAT)?;
        require_fit("dt_bias", &dt_bias, head_bytes, FLOAT)?;
        require_fit("a_log", &a_log, head_bytes, FLOAT)?;
        require_fit("d", &d, head_bytes, FLOAT)?;
        require_fit("out", &out, out_bytes, FLOAT)?;
        require_fit("nonfinite", &nonfinite, FLOAT, FLOAT)?;
        let st = Claim::of("ssm_state", &ssm_state, state_bytes);
        let co = Claim::of("conv_out", &conv_out, conv_bytes);
        let pr = Claim::of("proj", &proj, proj_bytes);
        let db = Claim::of("dt_bias", &dt_bias, head_bytes);
        let al = Claim::of("a_log", &a_log, head_bytes);
        let dv = Claim::of("d", &d, head_bytes);
        let out_c = Claim::of("out", &out, out_bytes);
        let nf = Claim::of("nonfinite", &nonfinite, FLOAT);
        for other in [&out_c, &co, &pr, &db, &al, &dv, &nf] {
            require_apart(&st, other)?;
        }
        for other in [&co, &pr, &nf] {
            require_apart(&out_c, other)?;
        }
        let raw = MambaSsmPrefillRaw {
            ssm_state: self.raw_range(&ssm_state)?,
            conv_out: self.raw_range(&conv_out)?,
            proj: self.raw_range(&proj)?,
            dt_bias: self.raw_range(&dt_bias)?,
            a_log: self.raw_range(&a_log)?,
            d: self.raw_range(&d)?,
            out: self.raw_range(&out)?,
            nonfinite: self.raw_range(&nonfinite)?,
            n_rows,
            num_heads,
            head_dim,
            state_size,
            n_groups,
            conv_dim,
            proj_dim,
            time_step_min,
            fuse_gate,
        };
        self.launch_on(stream, move |raw_stream| {
            mamba_ssm_prefill_launch(raw_stream, &raw)
        })
    }

    /// Zero-memset batched grouped RMSNorm prefill across `n_rows` rows.
    /// When `proj` is `None`, assumes `scan` already carries the fused SiLU gate.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mamba_gated_norm_prefill(
        &self,
        stream: &DeviceStream,
        scan: DeviceRange<'_>,
        proj: Option<DeviceRange<'_>>,
        weight: DeviceRange<'_>,
        out: DeviceRange<'_>,
        nonfinite: DeviceRange<'_>,
        n_rows: usize,
        inner_size: usize,
        group_size: usize,
        proj_dim: usize,
        eps: f32,
    ) -> Result<(), EngError> {
        self.ensure_usable()?;
        if n_rows == 0
            || inner_size == 0
            || group_size == 0
            || !inner_size.is_multiple_of(group_size)
            || inner_size / group_size > 65535
            || n_rows > 65535
            || !eps.is_finite()
            || eps <= 0.0
        {
            return Err(bad("invalid gated_norm_prefill geometry or eps"));
        }
        if proj.is_some() && proj_dim < inner_size {
            return Err(bad("proj_dim must be >= inner_size when apply_gate=true"));
        }
        let io_bytes = n_rows
            .checked_mul(inner_size)
            .and_then(|n| n.checked_mul(FLOAT))
            .ok_or_else(|| bad("gated_norm_prefill io byte size overflow"))?;
        let w_bytes = inner_size
            .checked_mul(FLOAT)
            .ok_or_else(|| bad("gated_norm_prefill weight byte size overflow"))?;
        require_fit("scan", &scan, io_bytes, FLOAT)?;
        require_fit("weight", &weight, w_bytes, FLOAT)?;
        require_fit("out", &out, io_bytes, FLOAT)?;
        require_fit("nonfinite", &nonfinite, FLOAT, FLOAT)?;
        let out_claim = Claim::of("out", &out, io_bytes);
        let nf_claim = Claim::of("nonfinite", &nonfinite, FLOAT);
        require_apart(&out_claim, &nf_claim)?;
        require_apart(&out_claim, &Claim::of("weight", &weight, w_bytes))?;
        let scan_raw = self.raw_range(&scan)?;
        let out_raw = self.raw_range(&out)?;
        if out_raw.address() != scan_raw.address() {
            require_apart(&out_claim, &Claim::of("scan", &scan, io_bytes))?;
        }
        let proj_raw = match &proj {
            Some(p) => {
                let p_bytes = n_rows
                    .checked_mul(proj_dim)
                    .and_then(|n| n.checked_mul(FLOAT))
                    .ok_or_else(|| bad("gated_norm_prefill proj byte size overflow"))?;
                require_fit("proj", p, p_bytes, FLOAT)?;
                require_apart(&out_claim, &Claim::of("proj", p, p_bytes))?;
                Some(self.raw_range(p)?)
            }
            None => None,
        };
        let raw = MambaGatedNormPrefillRaw {
            scan: scan_raw,
            proj: proj_raw,
            weight: self.raw_range(&weight)?,
            out: out_raw,
            nonfinite: self.raw_range(&nonfinite)?,
            n_rows,
            inner_size,
            group_size,
            proj_dim,
            eps,
        };
        self.launch_on(stream, move |raw_stream| {
            mamba_gated_norm_prefill_launch(raw_stream, &raw)
        })
    }

    /// Chunked TF32 Tensor Core Mamba-2 SSD prefill (`arXiv:2405.21060`, `sm_80+`).
    ///
    /// Mirrors every alignment, non-overlap, geometry, and compute-capability check of
    /// `inference_cuda_mamba_ssd_prefill_launch` before calling `launch_on`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mamba_ssd_prefill(
        &self,
        stream: &DeviceStream,
        ssm_state: DeviceRange<'_>,
        conv_out: DeviceRange<'_>,
        proj: DeviceRange<'_>,
        dt_bias: DeviceRange<'_>,
        a_log: DeviceRange<'_>,
        d: DeviceRange<'_>,
        out: DeviceRange<'_>,
        s_scratch: DeviceRange<'_>,
        g_scratch: DeviceRange<'_>,
        nonfinite: DeviceRange<'_>,
        n_rows: usize,
        num_heads: usize,
        head_dim: usize,
        state_size: usize,
        n_groups: usize,
        conv_dim: usize,
        proj_dim: usize,
        time_step_min: f32,
        fuse_gate: bool,
    ) -> Result<(), EngError> {
        self.ensure_usable()?;
        if n_rows == 0
            || num_heads == 0
            || num_heads > 65535
            || head_dim != MAMBA_SSD_CHUNK
            || n_groups == 0
            || (state_size != 128 && state_size != 256)
            || !num_heads.is_multiple_of(n_groups)
            || !time_step_min.is_finite()
            || time_step_min < 0.0
        {
            return Err(bad("invalid ssd_prefill geometry or parameters"));
        }
        if self.device_attributes_cached()?.compute_capability.0 < 8 {
            return Err(bad("ssd_prefill requires Ampere or newer (sm_80+)"));
        }
        let inner_size = num_heads
            .checked_mul(head_dim)
            .ok_or_else(|| bad("ssd_prefill inner_size overflow"))?;
        let grouped = n_groups
            .checked_mul(state_size)
            .ok_or_else(|| bad("ssd_prefill grouped state overflow"))?;
        let min_conv_dim = grouped
            .checked_mul(2)
            .and_then(|g2| inner_size.checked_add(g2))
            .ok_or_else(|| bad("ssd_prefill min_conv_dim overflow"))?;
        if conv_dim < min_conv_dim
            || !inner_size.is_multiple_of(4)
            || !conv_dim.is_multiple_of(4)
            || inner_size > proj_dim
            || conv_dim > proj_dim - inner_size
            || num_heads > proj_dim - inner_size - conv_dim
        {
            return Err(bad("invalid ssd_prefill strides or alignment"));
        }
        let state_bytes = inner_size
            .checked_mul(state_size)
            .and_then(|n| n.checked_mul(FLOAT))
            .ok_or_else(|| bad("ssd_prefill ssm_state byte size overflow"))?;
        let conv_bytes = n_rows
            .checked_mul(conv_dim)
            .and_then(|n| n.checked_mul(FLOAT))
            .ok_or_else(|| bad("ssd_prefill conv_out byte size overflow"))?;
        let proj_bytes = n_rows
            .checked_mul(proj_dim)
            .and_then(|n| n.checked_mul(FLOAT))
            .ok_or_else(|| bad("ssd_prefill proj byte size overflow"))?;
        let out_bytes = n_rows
            .checked_mul(inner_size)
            .and_then(|n| n.checked_mul(FLOAT))
            .ok_or_else(|| bad("ssd_prefill out byte size overflow"))?;
        let head_bytes = num_heads
            .checked_mul(FLOAT)
            .ok_or_else(|| bad("ssd_prefill head byte size overflow"))?;
        let (s_scr_bytes, g_scr_bytes) = mamba_ssd_scratch_bytes(num_heads, state_size)
            .ok_or_else(|| bad("ssd_prefill scratch byte size overflow"))?;
        require_fit("ssm_state", &ssm_state, state_bytes, 16)?;
        require_fit("conv_out", &conv_out, conv_bytes, 16)?;
        require_fit("proj", &proj, proj_bytes, FLOAT)?;
        require_fit("dt_bias", &dt_bias, head_bytes, FLOAT)?;
        require_fit("a_log", &a_log, head_bytes, FLOAT)?;
        require_fit("d", &d, head_bytes, FLOAT)?;
        require_fit("out", &out, out_bytes, FLOAT)?;
        require_fit("s_scratch", &s_scratch, s_scr_bytes, 16)?;
        require_fit("g_scratch", &g_scratch, g_scr_bytes, 16)?;
        require_fit("nonfinite", &nonfinite, FLOAT, FLOAT)?;
        let st = Claim::of("ssm_state", &ssm_state, state_bytes);
        let co = Claim::of("conv_out", &conv_out, conv_bytes);
        let pr = Claim::of("proj", &proj, proj_bytes);
        let db = Claim::of("dt_bias", &dt_bias, head_bytes);
        let al = Claim::of("a_log", &a_log, head_bytes);
        let dv = Claim::of("d", &d, head_bytes);
        let out_c = Claim::of("out", &out, out_bytes);
        let ss = Claim::of("s_scratch", &s_scratch, s_scr_bytes);
        let gs = Claim::of("g_scratch", &g_scratch, g_scr_bytes);
        let nf = Claim::of("nonfinite", &nonfinite, FLOAT);
        for other in [&out_c, &co, &pr, &db, &al, &dv, &ss, &gs, &nf] {
            require_apart(&st, other)?;
        }
        require_apart(&ss, &gs)?;
        for other in [&out_c, &co, &pr, &db, &al, &dv, &nf] {
            require_apart(&ss, other)?;
            require_apart(&gs, other)?;
        }
        for other in [&co, &pr, &nf] {
            require_apart(&out_c, other)?;
        }
        let raw = MambaSsdPrefillRaw {
            ssm_state: self.raw_range(&ssm_state)?,
            conv_out: self.raw_range(&conv_out)?,
            proj: self.raw_range(&proj)?,
            dt_bias: self.raw_range(&dt_bias)?,
            a_log: self.raw_range(&a_log)?,
            d: self.raw_range(&d)?,
            out: self.raw_range(&out)?,
            s_scratch: self.raw_range(&s_scratch)?,
            g_scratch: self.raw_range(&g_scratch)?,
            nonfinite: self.raw_range(&nonfinite)?,
            n_rows,
            num_heads,
            head_dim,
            state_size,
            n_groups,
            conv_dim,
            proj_dim,
            time_step_min,
            fuse_gate,
        };
        self.launch_on(stream, move |raw_stream| {
            mamba_ssd_prefill_launch(raw_stream, &raw)
        })
    }
}

#[cfg(all(test, feature = "native-cuda"))]
mod tests {
    use super::*;
    use crate::kernels::cuda::testkit::{self, Rng};

    fn silu_ref(x: f32) -> f32 {
        x * if x >= 0.0 {
            1.0 / (1.0 + (-x).exp())
        } else {
            x.exp() / (1.0 + x.exp())
        }
    }

    fn softplus_ref(x: f32) -> f32 {
        if x > 20.0 { x } else { x.exp().ln_1p() }
    }

    fn draw(rng: &mut Rng, n: usize, scale: f64) -> Vec<f32> {
        (0..n).map(|_| (rng.normal() * scale) as f32).collect()
    }

    fn read_u32(ctx: &CudaContext, buf: &crate::kernels::cuda::DeviceBuffer) -> u32 {
        let bytes = testkit::read_bytes(ctx, buf, 4);
        u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]])
    }

    fn assert_close(label: &str, got: &[f32], want: &[f32], tol: f32) {
        assert_eq!(got.len(), want.len(), "{label}: len mismatch");
        let mut max_diff = 0.0f32;
        for (i, (&g, &w)) in got.iter().zip(want).enumerate() {
            let d = (g - w).abs();
            assert!(
                d <= tol && g.is_finite(),
                "{label}[{i}]: got {g}, want {w}, diff {d} > {tol}"
            );
            max_diff = max_diff.max(d);
        }
        assert!(max_diff <= tol);
    }

    #[test]
    fn mamba_conv1d_step_matches_host_and_rejects_bad_calls() {
        const NAME: &str = "mamba_conv1d_step_matches_host_and_rejects_bad_calls";
        if !testkit::device_present(NAME) {
            return;
        }
        let ctx = CudaContext::new().expect("context");
        let stream = ctx.stream().expect("stream");
        let mut rng = Rng::new(0xC041_1D57);
        let (conv_dim, conv_kernel) = (24usize, 4usize);
        let mut st_ref = draw(&mut rng, conv_dim * conv_kernel, 0.7);
        let xbc = draw(&mut rng, conv_dim, 2.0);
        let weight = draw(&mut rng, conv_dim * conv_kernel, 0.5);
        let bias = draw(&mut rng, conv_dim, 0.3);

        let st_buf = testkit::upload_f32(&ctx, &st_ref);
        let xbc_buf = testkit::upload_f32(&ctx, &xbc);
        let w_buf = testkit::upload_f32(&ctx, &weight);
        let b_buf = testkit::upload_f32(&ctx, &bias);
        let out_buf = testkit::upload_f32(&ctx, &vec![0.0; conv_dim]);
        let nf_buf = testkit::upload_f32(&ctx, &[0.0]);

        // Host refusals must not latch TERMINAL.
        assert!(matches!(
            ctx.mamba_conv1d_step(
                &stream,
                MambaConv1dCall {
                    conv_state: st_buf.range(0, conv_dim * conv_kernel * 4).unwrap(),
                    xbc: xbc_buf.range(0, conv_dim * 4).unwrap(),
                    weight: w_buf.range(0, conv_dim * conv_kernel * 4).unwrap(),
                    bias: b_buf.range(0, conv_dim * 4).unwrap(),
                    out: out_buf.range(0, conv_dim * 4).unwrap(),
                    nonfinite: nf_buf.range(0, 4).unwrap(),
                    conv_dim: 0,
                    conv_kernel,
                }
            ),
            Err(EngError::BadRequest(_))
        ));
        assert!(matches!(
            ctx.mamba_conv1d_step(
                &stream,
                MambaConv1dCall {
                    conv_state: st_buf.range(0, conv_dim * conv_kernel * 4).unwrap(),
                    xbc: xbc_buf.range(0, conv_dim * 4).unwrap(),
                    weight: w_buf.range(0, conv_dim * conv_kernel * 4).unwrap(),
                    bias: b_buf.range(0, conv_dim * 4).unwrap(),
                    out: st_buf.range(0, conv_dim * 4).unwrap(),
                    nonfinite: nf_buf.range(0, 4).unwrap(),
                    conv_dim,
                    conv_kernel,
                }
            ),
            Err(EngError::BadRequest(_))
        ));

        let mut want_out = Vec::with_capacity(conv_dim);
        for ch in 0..conv_dim {
            let s = &mut st_ref[ch * conv_kernel..(ch + 1) * conv_kernel];
            s.rotate_left(1);
            s[conv_kernel - 1] = xbc[ch];
            let w = &weight[ch * conv_kernel..(ch + 1) * conv_kernel];
            let sum = s.iter().zip(w).map(|(a, b)| a * b).sum::<f32>() + bias[ch];
            want_out.push(silu_ref(sum));
        }

        ctx.mamba_conv1d_step(
            &stream,
            MambaConv1dCall {
                conv_state: st_buf.range(0, conv_dim * conv_kernel * 4).unwrap(),
                xbc: xbc_buf.range(0, conv_dim * 4).unwrap(),
                weight: w_buf.range(0, conv_dim * conv_kernel * 4).unwrap(),
                bias: b_buf.range(0, conv_dim * 4).unwrap(),
                out: out_buf.range(0, conv_dim * 4).unwrap(),
                nonfinite: nf_buf.range(0, 4).unwrap(),
                conv_dim,
                conv_kernel,
            },
        )
        .expect("conv1d launch");
        stream.synchronize().expect("sync");

        assert_eq!(read_u32(&ctx, &nf_buf), 0);
        let got_out = testkit::floats(&testkit::read_bytes(&ctx, &out_buf, conv_dim * 4));
        let got_st = testkit::floats(&testkit::read_bytes(
            &ctx,
            &st_buf,
            conv_dim * conv_kernel * 4,
        ));
        assert_close("conv1d_out", &got_out, &want_out, 1e-5);
        assert_close("conv1d_state", &got_st, &st_ref, 0.0);
        testkit::record_gpu_passed(NAME);
    }

    #[test]
    fn mamba_ssm_step_matches_host_and_rejects_bad_calls() {
        const NAME: &str = "mamba_ssm_step_matches_host_and_rejects_bad_calls";
        if !testkit::device_present(NAME) {
            return;
        }
        let ctx = CudaContext::new().expect("context");
        let stream = ctx.stream().expect("stream");
        let mut rng = Rng::new(0x55AA_51E9);
        let (num_heads, head_dim, state_size, n_groups) = (4usize, 8usize, 16usize, 2usize);
        let total = num_heads * head_dim;
        let time_step_min = 0.001f32;
        let mut st_ref = draw(&mut rng, total * state_size, 0.4);
        let x = draw(&mut rng, total, 0.8);
        let b = draw(&mut rng, n_groups * state_size, 0.5);
        let c = draw(&mut rng, n_groups * state_size, 0.5);
        // Exercise threshold-20 softplus shortcut, normal range, and lower dt clamp.
        let dt = vec![25.0, -10.0, 0.25, -1.5];
        let dt_bias = vec![0.5, 0.0, -0.1, 0.2];
        let a_log = vec![-2.0, 0.1, -0.7, 0.5];
        let d = vec![0.25, -0.5, 1.0, 0.0];

        let st_buf = testkit::upload_f32(&ctx, &st_ref);
        let x_buf = testkit::upload_f32(&ctx, &x);
        let b_buf = testkit::upload_f32(&ctx, &b);
        let c_buf = testkit::upload_f32(&ctx, &c);
        let dt_buf = testkit::upload_f32(&ctx, &dt);
        let dtb_buf = testkit::upload_f32(&ctx, &dt_bias);
        let al_buf = testkit::upload_f32(&ctx, &a_log);
        let d_buf = testkit::upload_f32(&ctx, &d);
        let out_buf = testkit::upload_f32(&ctx, &vec![0.0; total]);
        let nf_buf = testkit::upload_f32(&ctx, &[0.0]);

        assert!(matches!(
            ctx.mamba_ssm_step(
                &stream,
                MambaSsmCall {
                    ssm_state: st_buf.range(0, total * state_size * 4).unwrap(),
                    x: x_buf.range(0, total * 4).unwrap(),
                    b: b_buf.range(0, n_groups * state_size * 4).unwrap(),
                    c: c_buf.range(0, n_groups * state_size * 4).unwrap(),
                    dt: dt_buf.range(0, num_heads * 4).unwrap(),
                    dt_bias: dtb_buf.range(0, num_heads * 4).unwrap(),
                    a_log: al_buf.range(0, num_heads * 4).unwrap(),
                    d: d_buf.range(0, num_heads * 4).unwrap(),
                    out: out_buf.range(0, total * 4).unwrap(),
                    nonfinite: nf_buf.range(0, 4).unwrap(),
                    num_heads,
                    head_dim,
                    state_size,
                    n_groups: 3,
                    time_step_min,
                }
            ),
            Err(EngError::BadRequest(_))
        ));

        let mut want_out = vec![0.0; total];
        for h in 0..num_heads {
            let step = softplus_ref(dt[h] + dt_bias[h]).max(time_step_min);
            let a = -a_log[h].exp();
            let decay = (step * a).exp();
            let group = h / (num_heads / n_groups);
            for dim in 0..head_dim {
                let i = h * head_dim + dim;
                let mut y = 0.0f32;
                for n in 0..state_size {
                    let s = &mut st_ref[i * state_size + n];
                    let go = group * state_size + n;
                    *s = *s * decay + (step * b[go]) * x[i];
                    y += *s * c[go];
                }
                want_out[i] = y + d[h] * x[i];
            }
        }

        ctx.mamba_ssm_step(
            &stream,
            MambaSsmCall {
                ssm_state: st_buf.range(0, total * state_size * 4).unwrap(),
                x: x_buf.range(0, total * 4).unwrap(),
                b: b_buf.range(0, n_groups * state_size * 4).unwrap(),
                c: c_buf.range(0, n_groups * state_size * 4).unwrap(),
                dt: dt_buf.range(0, num_heads * 4).unwrap(),
                dt_bias: dtb_buf.range(0, num_heads * 4).unwrap(),
                a_log: al_buf.range(0, num_heads * 4).unwrap(),
                d: d_buf.range(0, num_heads * 4).unwrap(),
                out: out_buf.range(0, total * 4).unwrap(),
                nonfinite: nf_buf.range(0, 4).unwrap(),
                num_heads,
                head_dim,
                state_size,
                n_groups,
                time_step_min,
            },
        )
        .expect("ssm launch");
        stream.synchronize().expect("sync");

        assert_eq!(read_u32(&ctx, &nf_buf), 0);
        let got_out = testkit::floats(&testkit::read_bytes(&ctx, &out_buf, total * 4));
        let got_st = testkit::floats(&testkit::read_bytes(&ctx, &st_buf, total * state_size * 4));
        assert_close("ssm_out", &got_out, &want_out, 1e-5);
        assert_close("ssm_state", &got_st, &st_ref, 1e-5);
        testkit::record_gpu_passed(NAME);
    }

    #[test]
    fn mamba_gated_norm_and_residual_match_host_and_reject_bad_calls() {
        const NAME: &str = "mamba_gated_norm_and_residual_match_host_and_reject_bad_calls";
        if !testkit::device_present(NAME) {
            return;
        }
        let ctx = CudaContext::new().expect("context");
        let stream = ctx.stream().expect("stream");
        let mut rng = Rng::new(0x6A7E_D001);
        let (total, group_size, eps) = (32usize, 16usize, 1e-5f32);
        let scan = draw(&mut rng, total, 1.0);
        let gate = draw(&mut rng, total, 1.5);
        let weight = draw(&mut rng, total, 0.8);
        let resid = draw(&mut rng, total, 0.6);

        let scan_buf = testkit::upload_f32(&ctx, &scan);
        let gate_buf = testkit::upload_f32(&ctx, &gate);
        let w_buf = testkit::upload_f32(&ctx, &weight);
        let norm_out_buf = testkit::upload_f32(&ctx, &vec![0.0; total]);
        let resid_buf = testkit::upload_f32(&ctx, &resid);
        let out_buf = testkit::upload_f32(&ctx, &vec![0.0; total]);
        let nf_buf = testkit::upload_f32(&ctx, &[0.0]);

        assert!(matches!(
            ctx.mamba_gated_norm(
                &stream,
                MambaGatedNormCall {
                    scan: scan_buf.range(0, total * 4).unwrap(),
                    gate: gate_buf.range(0, total * 4).unwrap(),
                    weight: w_buf.range(0, total * 4).unwrap(),
                    out: norm_out_buf.range(0, total * 4).unwrap(),
                    nonfinite: nf_buf.range(0, 4).unwrap(),
                    total,
                    group_size: 12,
                    eps,
                }
            ),
            Err(EngError::BadRequest(_))
        ));

        let mut want_norm = Vec::with_capacity(total);
        for ((sc, gt), w) in scan
            .chunks_exact(group_size)
            .zip(gate.chunks_exact(group_size))
            .zip(weight.chunks_exact(group_size))
        {
            let gated: Vec<f32> = sc.iter().zip(gt).map(|(&s, &g)| s * silu_ref(g)).collect();
            let var = gated.iter().map(|v| v * v).sum::<f32>() / group_size as f32 + eps;
            let inv = var.sqrt().recip();
            for (&g, &wi) in gated.iter().zip(w) {
                want_norm.push((g * inv) * wi);
            }
        }
        let want_res: Vec<f32> = want_norm.iter().zip(&resid).map(|(&y, &r)| y + r).collect();

        ctx.mamba_gated_norm(
            &stream,
            MambaGatedNormCall {
                scan: scan_buf.range(0, total * 4).unwrap(),
                gate: gate_buf.range(0, total * 4).unwrap(),
                weight: w_buf.range(0, total * 4).unwrap(),
                out: norm_out_buf.range(0, total * 4).unwrap(),
                nonfinite: nf_buf.range(0, 4).unwrap(),
                total,
                group_size,
                eps,
            },
        )
        .expect("gated_norm launch");
        ctx.mamba_residual_add(
            &stream,
            MambaResidualCall {
                y: norm_out_buf.range(0, total * 4).unwrap(),
                residual: resid_buf.range(0, total * 4).unwrap(),
                out: out_buf.range(0, total * 4).unwrap(),
                nonfinite: nf_buf.range(0, 4).unwrap(),
                total,
            },
        )
        .expect("residual launch");
        stream.synchronize().expect("sync");

        assert_eq!(read_u32(&ctx, &nf_buf), 0);
        let got_norm = testkit::floats(&testkit::read_bytes(&ctx, &norm_out_buf, total * 4));
        let got_res = testkit::floats(&testkit::read_bytes(&ctx, &out_buf, total * 4));
        assert_close("gated_norm", &got_norm, &want_norm, 1e-5);
        assert_close("residual", &got_res, &want_res, 1e-5);
        testkit::record_gpu_passed(NAME);
    }

    #[test]
    fn mamba_fast_kernels_match_reference_and_fused_gate() {
        const NAME: &str = "mamba_fast_kernels_match_reference_and_fused_gate";
        if !testkit::device_present(NAME) {
            return;
        }
        let ctx = CudaContext::new().expect("context");
        let stream = ctx.stream().expect("stream");
        let nf_buf = testkit::upload_f32(&ctx, &[0.0]);

        // Test both vec4 (state_size=128) and scalar warp fallback (state_size=18).
        for &(num_heads, head_dim, state_size, n_groups, conv_kernel) in
            &[(8usize, 8usize, 128usize, 2usize, 4usize), (4, 6, 18, 2, 3)]
        {
            let mut rng = Rng::new(0xFA57_0000 ^ state_size as u64);
            let total = num_heads * head_dim;
            let conv_dim = total + 2 * n_groups * state_size;
            let group_size = total / n_groups;
            let time_step_min = 0.001f32;
            let eps = 1e-5f32;

            let cs_init = draw(&mut rng, conv_dim * conv_kernel, 0.5);
            let xbc = draw(&mut rng, conv_dim, 1.2);
            let cw = draw(&mut rng, conv_dim * conv_kernel, 0.4);
            let cb = draw(&mut rng, conv_dim, 0.2);

            let ss_init = draw(&mut rng, total * state_size, 0.3);
            let dt = draw(&mut rng, num_heads, 1.5);
            let dtb = draw(&mut rng, num_heads, 0.2);
            let al = draw(&mut rng, num_heads, 0.8);
            let d = draw(&mut rng, num_heads, 0.5);
            let gate = draw(&mut rng, total, 1.3);
            let nw = draw(&mut rng, total, 0.7);
            let resid = draw(&mut rng, total, 0.6);

            // Reference buffers.
            let cs_ref = testkit::upload_f32(&ctx, &cs_init);
            let ss_ref = testkit::upload_f32(&ctx, &ss_init);
            let conv_out_ref = testkit::upload_f32(&ctx, &vec![0.0; conv_dim]);
            let scan_ref = testkit::upload_f32(&ctx, &vec![0.0; total]);
            let norm_ref = testkit::upload_f32(&ctx, &vec![0.0; total]);
            let res_ref = testkit::upload_f32(&ctx, &vec![0.0; total]);

            // Fast buffers.
            let cs_fast = testkit::upload_f32(&ctx, &cs_init);
            let ss_fast = testkit::upload_f32(&ctx, &ss_init);
            let conv_out_fast = testkit::upload_f32(&ctx, &vec![0.0; conv_dim]);
            let scan_fast = testkit::upload_f32(&ctx, &vec![0.0; total]);
            let norm_fast = testkit::upload_f32(&ctx, &vec![0.0; total]);
            let res_fast = testkit::upload_f32(&ctx, &vec![0.0; total]);

            // Shared read-only buffers.
            let xbc_b = testkit::upload_f32(&ctx, &xbc);
            let cw_b = testkit::upload_f32(&ctx, &cw);
            let cb_b = testkit::upload_f32(&ctx, &cb);
            let dt_b = testkit::upload_f32(&ctx, &dt);
            let dtb_b = testkit::upload_f32(&ctx, &dtb);
            let al_b = testkit::upload_f32(&ctx, &al);
            let d_b = testkit::upload_f32(&ctx, &d);
            let gate_b = testkit::upload_f32(&ctx, &gate);
            let nw_b = testkit::upload_f32(&ctx, &nw);
            let resid_b = testkit::upload_f32(&ctx, &resid);

            // Host refusals must not latch TERMINAL.
            assert!(matches!(
                ctx.mamba_ssm_step_fast(
                    &stream,
                    MambaSsmCall {
                        ssm_state: ss_fast.range(0, total * state_size * 4).unwrap(),
                        x: conv_out_fast.range(0, total * 4).unwrap(),
                        b: conv_out_fast
                            .range(total * 4, n_groups * state_size * 4)
                            .unwrap(),
                        c: conv_out_fast
                            .range(
                                (total + n_groups * state_size) * 4,
                                n_groups * state_size * 4
                            )
                            .unwrap(),
                        dt: dt_b.range(0, num_heads * 4).unwrap(),
                        dt_bias: dtb_b.range(0, num_heads * 4).unwrap(),
                        a_log: al_b.range(0, num_heads * 4).unwrap(),
                        d: d_b.range(0, num_heads * 4).unwrap(),
                        out: scan_fast.range(0, total * 4).unwrap(),
                        nonfinite: nf_buf.range(0, 4).unwrap(),
                        num_heads,
                        head_dim,
                        state_size,
                        n_groups,
                        time_step_min: -0.1,
                    },
                    None,
                ),
                Err(EngError::BadRequest(_))
            ));
            assert!(matches!(
                ctx.mamba_gated_norm_fast(
                    &stream,
                    scan_fast.range(0, total * 4).unwrap(),
                    None,
                    nw_b.range(0, total * 4).unwrap(),
                    norm_fast.range(0, total * 4).unwrap(),
                    nf_buf.range(0, 4).unwrap(),
                    total,
                    group_size,
                    0.0,
                ),
                Err(EngError::BadRequest(_))
            ));

            // Run reference chain.
            let b_off = total * 4;
            let c_off = (total + n_groups * state_size) * 4;
            ctx.mamba_conv1d_step(
                &stream,
                MambaConv1dCall {
                    conv_state: cs_ref.range(0, conv_dim * conv_kernel * 4).unwrap(),
                    xbc: xbc_b.range(0, conv_dim * 4).unwrap(),
                    weight: cw_b.range(0, conv_dim * conv_kernel * 4).unwrap(),
                    bias: cb_b.range(0, conv_dim * 4).unwrap(),
                    out: conv_out_ref.range(0, conv_dim * 4).unwrap(),
                    nonfinite: nf_buf.range(0, 4).unwrap(),
                    conv_dim,
                    conv_kernel,
                },
            )
            .expect("ref conv");
            ctx.mamba_ssm_step(
                &stream,
                MambaSsmCall {
                    ssm_state: ss_ref.range(0, total * state_size * 4).unwrap(),
                    x: conv_out_ref.range(0, total * 4).unwrap(),
                    b: conv_out_ref
                        .range(b_off, n_groups * state_size * 4)
                        .unwrap(),
                    c: conv_out_ref
                        .range(c_off, n_groups * state_size * 4)
                        .unwrap(),
                    dt: dt_b.range(0, num_heads * 4).unwrap(),
                    dt_bias: dtb_b.range(0, num_heads * 4).unwrap(),
                    a_log: al_b.range(0, num_heads * 4).unwrap(),
                    d: d_b.range(0, num_heads * 4).unwrap(),
                    out: scan_ref.range(0, total * 4).unwrap(),
                    nonfinite: nf_buf.range(0, 4).unwrap(),
                    num_heads,
                    head_dim,
                    state_size,
                    n_groups,
                    time_step_min,
                },
            )
            .expect("ref ssm");
            ctx.mamba_gated_norm(
                &stream,
                MambaGatedNormCall {
                    scan: scan_ref.range(0, total * 4).unwrap(),
                    gate: gate_b.range(0, total * 4).unwrap(),
                    weight: nw_b.range(0, total * 4).unwrap(),
                    out: norm_ref.range(0, total * 4).unwrap(),
                    nonfinite: nf_buf.range(0, 4).unwrap(),
                    total,
                    group_size,
                    eps,
                },
            )
            .expect("ref norm");
            ctx.mamba_residual_add(
                &stream,
                MambaResidualCall {
                    y: norm_ref.range(0, total * 4).unwrap(),
                    residual: resid_b.range(0, total * 4).unwrap(),
                    out: res_ref.range(0, total * 4).unwrap(),
                    nonfinite: nf_buf.range(0, 4).unwrap(),
                    total,
                },
            )
            .expect("ref res");

            // Run fast chain (zero memsets, fused SiLU gate in ssm_step_fast).
            ctx.mamba_conv1d_step_fast(
                &stream,
                MambaConv1dCall {
                    conv_state: cs_fast.range(0, conv_dim * conv_kernel * 4).unwrap(),
                    xbc: xbc_b.range(0, conv_dim * 4).unwrap(),
                    weight: cw_b.range(0, conv_dim * conv_kernel * 4).unwrap(),
                    bias: cb_b.range(0, conv_dim * 4).unwrap(),
                    out: conv_out_fast.range(0, conv_dim * 4).unwrap(),
                    nonfinite: nf_buf.range(0, 4).unwrap(),
                    conv_dim,
                    conv_kernel,
                },
            )
            .expect("fast conv");
            ctx.mamba_ssm_step_fast(
                &stream,
                MambaSsmCall {
                    ssm_state: ss_fast.range(0, total * state_size * 4).unwrap(),
                    x: conv_out_fast.range(0, total * 4).unwrap(),
                    b: conv_out_fast
                        .range(b_off, n_groups * state_size * 4)
                        .unwrap(),
                    c: conv_out_fast
                        .range(c_off, n_groups * state_size * 4)
                        .unwrap(),
                    dt: dt_b.range(0, num_heads * 4).unwrap(),
                    dt_bias: dtb_b.range(0, num_heads * 4).unwrap(),
                    a_log: al_b.range(0, num_heads * 4).unwrap(),
                    d: d_b.range(0, num_heads * 4).unwrap(),
                    out: scan_fast.range(0, total * 4).unwrap(),
                    nonfinite: nf_buf.range(0, 4).unwrap(),
                    num_heads,
                    head_dim,
                    state_size,
                    n_groups,
                    time_step_min,
                },
                Some(gate_b.range(0, total * 4).unwrap()),
            )
            .expect("fast ssm");
            ctx.mamba_gated_norm_fast(
                &stream,
                scan_fast.range(0, total * 4).unwrap(),
                None,
                nw_b.range(0, total * 4).unwrap(),
                norm_fast.range(0, total * 4).unwrap(),
                nf_buf.range(0, 4).unwrap(),
                total,
                group_size,
                eps,
            )
            .expect("fast norm");
            ctx.mamba_residual_add_fast(
                &stream,
                MambaResidualCall {
                    y: norm_fast.range(0, total * 4).unwrap(),
                    residual: resid_b.range(0, total * 4).unwrap(),
                    out: res_fast.range(0, total * 4).unwrap(),
                    nonfinite: nf_buf.range(0, 4).unwrap(),
                    total,
                },
            )
            .expect("fast res");
            stream.synchronize().expect("sync");

            assert_eq!(read_u32(&ctx, &nf_buf), 0);
            let r_cs = testkit::floats(&testkit::read_bytes(
                &ctx,
                &cs_ref,
                conv_dim * conv_kernel * 4,
            ));
            let f_cs = testkit::floats(&testkit::read_bytes(
                &ctx,
                &cs_fast,
                conv_dim * conv_kernel * 4,
            ));
            let r_ss = testkit::floats(&testkit::read_bytes(&ctx, &ss_ref, total * state_size * 4));
            let f_ss =
                testkit::floats(&testkit::read_bytes(&ctx, &ss_fast, total * state_size * 4));
            let r_out = testkit::floats(&testkit::read_bytes(&ctx, &res_ref, total * 4));
            let f_out = testkit::floats(&testkit::read_bytes(&ctx, &res_fast, total * 4));
            assert_close("fast_conv_state", &f_cs, &r_cs, 0.0);
            assert_close("fast_ssm_state", &f_ss, &r_ss, 1e-5);
            assert_close("fast_final_out", &f_out, &r_out, 1e-4);
        }
        testkit::record_gpu_passed(NAME);
    }

    #[test]
    #[ignore = "GPU microbenchmark: run explicitly via fifi-gpu-run -- --ignored --nocapture"]
    fn bench_mamba_step_cascade3() {
        const NAME: &str = "bench_mamba_step_cascade3";
        if !testkit::device_present(NAME) {
            return;
        }
        let ctx = CudaContext::new().expect("context");
        let stream = ctx.stream().expect("stream");
        let (num_heads, head_dim, state_size, n_groups, conv_kernel, layers) =
            (64usize, 64usize, 128usize, 8usize, 4usize, 23usize);
        let total = num_heads * head_dim; // 4096
        let conv_dim = total + 2 * n_groups * state_size; // 6144
        let group_size = total / n_groups; // 512
        let b_off = total * 4;
        let c_off = (total + n_groups * state_size) * 4;
        let time_step_min = 0.001f32;
        let eps = 1e-5f32;

        let mut rng = Rng::new(0xCA5C_ADE3);
        let cs_buf = testkit::upload_f32(&ctx, &draw(&mut rng, conv_dim * conv_kernel, 0.1));
        let ss_buf = testkit::upload_f32(&ctx, &draw(&mut rng, total * state_size, 0.05));
        let xbc_buf = testkit::upload_f32(&ctx, &draw(&mut rng, conv_dim, 0.2));
        let cw_buf = testkit::upload_f32(&ctx, &draw(&mut rng, conv_dim * conv_kernel, 0.1));
        let cb_buf = testkit::upload_f32(&ctx, &draw(&mut rng, conv_dim, 0.05));
        let dt_buf = testkit::upload_f32(&ctx, &draw(&mut rng, num_heads, 0.5));
        let dtb_buf = testkit::upload_f32(&ctx, &draw(&mut rng, num_heads, 0.1));
        let al_buf = testkit::upload_f32(&ctx, &draw(&mut rng, num_heads, 0.3));
        let d_buf = testkit::upload_f32(&ctx, &draw(&mut rng, num_heads, 0.2));
        let gate_buf = testkit::upload_f32(&ctx, &draw(&mut rng, total, 0.3));
        let nw_buf = testkit::upload_f32(&ctx, &draw(&mut rng, total, 0.3));
        let resid_buf = testkit::upload_f32(&ctx, &draw(&mut rng, total, 0.2));
        let conv_out = testkit::upload_f32(&ctx, &vec![0.0; conv_dim]);
        let scan_buf = testkit::upload_f32(&ctx, &vec![0.0; total]);
        let norm_buf = testkit::upload_f32(&ctx, &vec![0.0; total]);
        let out_buf = testkit::upload_f32(&ctx, &vec![0.0; total]);
        let nf_buf = testkit::upload_f32(&ctx, &[0.0]);

        let run_ref = || {
            for _ in 0..layers {
                ctx.mamba_conv1d_step(
                    &stream,
                    MambaConv1dCall {
                        conv_state: cs_buf.range(0, conv_dim * conv_kernel * 4).unwrap(),
                        xbc: xbc_buf.range(0, conv_dim * 4).unwrap(),
                        weight: cw_buf.range(0, conv_dim * conv_kernel * 4).unwrap(),
                        bias: cb_buf.range(0, conv_dim * 4).unwrap(),
                        out: conv_out.range(0, conv_dim * 4).unwrap(),
                        nonfinite: nf_buf.range(0, 4).unwrap(),
                        conv_dim,
                        conv_kernel,
                    },
                )
                .unwrap();
                ctx.mamba_ssm_step(
                    &stream,
                    MambaSsmCall {
                        ssm_state: ss_buf.range(0, total * state_size * 4).unwrap(),
                        x: conv_out.range(0, total * 4).unwrap(),
                        b: conv_out.range(b_off, n_groups * state_size * 4).unwrap(),
                        c: conv_out.range(c_off, n_groups * state_size * 4).unwrap(),
                        dt: dt_buf.range(0, num_heads * 4).unwrap(),
                        dt_bias: dtb_buf.range(0, num_heads * 4).unwrap(),
                        a_log: al_buf.range(0, num_heads * 4).unwrap(),
                        d: d_buf.range(0, num_heads * 4).unwrap(),
                        out: scan_buf.range(0, total * 4).unwrap(),
                        nonfinite: nf_buf.range(0, 4).unwrap(),
                        num_heads,
                        head_dim,
                        state_size,
                        n_groups,
                        time_step_min,
                    },
                )
                .unwrap();
                ctx.mamba_gated_norm(
                    &stream,
                    MambaGatedNormCall {
                        scan: scan_buf.range(0, total * 4).unwrap(),
                        gate: gate_buf.range(0, total * 4).unwrap(),
                        weight: nw_buf.range(0, total * 4).unwrap(),
                        out: norm_buf.range(0, total * 4).unwrap(),
                        nonfinite: nf_buf.range(0, 4).unwrap(),
                        total,
                        group_size,
                        eps,
                    },
                )
                .unwrap();
                ctx.mamba_residual_add(
                    &stream,
                    MambaResidualCall {
                        y: norm_buf.range(0, total * 4).unwrap(),
                        residual: resid_buf.range(0, total * 4).unwrap(),
                        out: out_buf.range(0, total * 4).unwrap(),
                        nonfinite: nf_buf.range(0, 4).unwrap(),
                        total,
                    },
                )
                .unwrap();
            }
        };

        let run_fast = || {
            for _ in 0..layers {
                ctx.mamba_conv1d_step_fast(
                    &stream,
                    MambaConv1dCall {
                        conv_state: cs_buf.range(0, conv_dim * conv_kernel * 4).unwrap(),
                        xbc: xbc_buf.range(0, conv_dim * 4).unwrap(),
                        weight: cw_buf.range(0, conv_dim * conv_kernel * 4).unwrap(),
                        bias: cb_buf.range(0, conv_dim * 4).unwrap(),
                        out: conv_out.range(0, conv_dim * 4).unwrap(),
                        nonfinite: nf_buf.range(0, 4).unwrap(),
                        conv_dim,
                        conv_kernel,
                    },
                )
                .unwrap();
                ctx.mamba_ssm_step_fast(
                    &stream,
                    MambaSsmCall {
                        ssm_state: ss_buf.range(0, total * state_size * 4).unwrap(),
                        x: conv_out.range(0, total * 4).unwrap(),
                        b: conv_out.range(b_off, n_groups * state_size * 4).unwrap(),
                        c: conv_out.range(c_off, n_groups * state_size * 4).unwrap(),
                        dt: dt_buf.range(0, num_heads * 4).unwrap(),
                        dt_bias: dtb_buf.range(0, num_heads * 4).unwrap(),
                        a_log: al_buf.range(0, num_heads * 4).unwrap(),
                        d: d_buf.range(0, num_heads * 4).unwrap(),
                        out: scan_buf.range(0, total * 4).unwrap(),
                        nonfinite: nf_buf.range(0, 4).unwrap(),
                        num_heads,
                        head_dim,
                        state_size,
                        n_groups,
                        time_step_min,
                    },
                    Some(gate_buf.range(0, total * 4).unwrap()),
                )
                .unwrap();
                ctx.mamba_gated_norm_fast(
                    &stream,
                    scan_buf.range(0, total * 4).unwrap(),
                    None,
                    nw_buf.range(0, total * 4).unwrap(),
                    norm_buf.range(0, total * 4).unwrap(),
                    nf_buf.range(0, 4).unwrap(),
                    total,
                    group_size,
                    eps,
                )
                .unwrap();
                ctx.mamba_residual_add_fast(
                    &stream,
                    MambaResidualCall {
                        y: norm_buf.range(0, total * 4).unwrap(),
                        residual: resid_buf.range(0, total * 4).unwrap(),
                        out: out_buf.range(0, total * 4).unwrap(),
                        nonfinite: nf_buf.range(0, 4).unwrap(),
                        total,
                    },
                )
                .unwrap();
            }
        };

        let (warmup, iters) = (5usize, 50usize);
        for _ in 0..warmup {
            run_ref();
        }
        stream.synchronize().unwrap();
        let t0 = std::time::Instant::now();
        for _ in 0..iters {
            run_ref();
        }
        stream.synchronize().unwrap();
        let ref_us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;

        for _ in 0..warmup {
            run_fast();
        }
        stream.synchronize().unwrap();
        let t1 = std::time::Instant::now();
        for _ in 0..iters {
            run_fast();
        }
        stream.synchronize().unwrap();
        let fast_us = t1.elapsed().as_secs_f64() * 1e6 / iters as f64;

        println!(
            "mamba_step_cascade3 (23 layers, 1-layer-buf L2-hot): ref={ref_us:.1} us/tok ({:.2} us/layer) fast={fast_us:.1} us/tok ({:.2} us/layer) speedup={:.2}x",
            ref_us / layers as f64,
            fast_us / layers as f64,
            ref_us / fast_us
        );
        // Also measure HBM-cold realistic 23 distinct layer state buffers (46 MiB SSM state).
        let ss_layers: Vec<_> = (0..layers)
            .map(|_| testkit::upload_f32(&ctx, &vec![0.01f32; total * state_size]))
            .collect();
        let run_ref_cold = || {
            for ss in &ss_layers {
                ctx.mamba_conv1d_step(
                    &stream,
                    MambaConv1dCall {
                        conv_state: cs_buf.range(0, conv_dim * conv_kernel * 4).unwrap(),
                        xbc: xbc_buf.range(0, conv_dim * 4).unwrap(),
                        weight: cw_buf.range(0, conv_dim * conv_kernel * 4).unwrap(),
                        bias: cb_buf.range(0, conv_dim * 4).unwrap(),
                        out: conv_out.range(0, conv_dim * 4).unwrap(),
                        nonfinite: nf_buf.range(0, 4).unwrap(),
                        conv_dim,
                        conv_kernel,
                    },
                )
                .unwrap();
                ctx.mamba_ssm_step(
                    &stream,
                    MambaSsmCall {
                        ssm_state: ss.range(0, total * state_size * 4).unwrap(),
                        x: conv_out.range(0, total * 4).unwrap(),
                        b: conv_out.range(b_off, n_groups * state_size * 4).unwrap(),
                        c: conv_out.range(c_off, n_groups * state_size * 4).unwrap(),
                        dt: dt_buf.range(0, num_heads * 4).unwrap(),
                        dt_bias: dtb_buf.range(0, num_heads * 4).unwrap(),
                        a_log: al_buf.range(0, num_heads * 4).unwrap(),
                        d: d_buf.range(0, num_heads * 4).unwrap(),
                        out: scan_buf.range(0, total * 4).unwrap(),
                        nonfinite: nf_buf.range(0, 4).unwrap(),
                        num_heads,
                        head_dim,
                        state_size,
                        n_groups,
                        time_step_min,
                    },
                )
                .unwrap();
                ctx.mamba_gated_norm(
                    &stream,
                    MambaGatedNormCall {
                        scan: scan_buf.range(0, total * 4).unwrap(),
                        gate: gate_buf.range(0, total * 4).unwrap(),
                        weight: nw_buf.range(0, total * 4).unwrap(),
                        out: norm_buf.range(0, total * 4).unwrap(),
                        nonfinite: nf_buf.range(0, 4).unwrap(),
                        total,
                        group_size,
                        eps,
                    },
                )
                .unwrap();
                ctx.mamba_residual_add(
                    &stream,
                    MambaResidualCall {
                        y: norm_buf.range(0, total * 4).unwrap(),
                        residual: resid_buf.range(0, total * 4).unwrap(),
                        out: out_buf.range(0, total * 4).unwrap(),
                        nonfinite: nf_buf.range(0, 4).unwrap(),
                        total,
                    },
                )
                .unwrap();
            }
        };
        let run_fast_cold = || {
            for ss in &ss_layers {
                ctx.mamba_conv1d_step_fast(
                    &stream,
                    MambaConv1dCall {
                        conv_state: cs_buf.range(0, conv_dim * conv_kernel * 4).unwrap(),
                        xbc: xbc_buf.range(0, conv_dim * 4).unwrap(),
                        weight: cw_buf.range(0, conv_dim * conv_kernel * 4).unwrap(),
                        bias: cb_buf.range(0, conv_dim * 4).unwrap(),
                        out: conv_out.range(0, conv_dim * 4).unwrap(),
                        nonfinite: nf_buf.range(0, 4).unwrap(),
                        conv_dim,
                        conv_kernel,
                    },
                )
                .unwrap();
                ctx.mamba_ssm_step_fast(
                    &stream,
                    MambaSsmCall {
                        ssm_state: ss.range(0, total * state_size * 4).unwrap(),
                        x: conv_out.range(0, total * 4).unwrap(),
                        b: conv_out.range(b_off, n_groups * state_size * 4).unwrap(),
                        c: conv_out.range(c_off, n_groups * state_size * 4).unwrap(),
                        dt: dt_buf.range(0, num_heads * 4).unwrap(),
                        dt_bias: dtb_buf.range(0, num_heads * 4).unwrap(),
                        a_log: al_buf.range(0, num_heads * 4).unwrap(),
                        d: d_buf.range(0, num_heads * 4).unwrap(),
                        out: scan_buf.range(0, total * 4).unwrap(),
                        nonfinite: nf_buf.range(0, 4).unwrap(),
                        num_heads,
                        head_dim,
                        state_size,
                        n_groups,
                        time_step_min,
                    },
                    Some(gate_buf.range(0, total * 4).unwrap()),
                )
                .unwrap();
                ctx.mamba_gated_norm_fast(
                    &stream,
                    scan_buf.range(0, total * 4).unwrap(),
                    None,
                    nw_buf.range(0, total * 4).unwrap(),
                    norm_buf.range(0, total * 4).unwrap(),
                    nf_buf.range(0, 4).unwrap(),
                    total,
                    group_size,
                    eps,
                )
                .unwrap();
                ctx.mamba_residual_add_fast(
                    &stream,
                    MambaResidualCall {
                        y: norm_buf.range(0, total * 4).unwrap(),
                        residual: resid_buf.range(0, total * 4).unwrap(),
                        out: out_buf.range(0, total * 4).unwrap(),
                        nonfinite: nf_buf.range(0, 4).unwrap(),
                        total,
                    },
                )
                .unwrap();
            }
        };
        for _ in 0..warmup {
            run_ref_cold();
        }
        stream.synchronize().unwrap();
        let t2 = std::time::Instant::now();
        for _ in 0..iters {
            run_ref_cold();
        }
        stream.synchronize().unwrap();
        let ref_cold_us = t2.elapsed().as_secs_f64() * 1e6 / iters as f64;
        for _ in 0..warmup {
            run_fast_cold();
        }
        stream.synchronize().unwrap();
        let t3 = std::time::Instant::now();
        for _ in 0..iters {
            run_fast_cold();
        }
        stream.synchronize().unwrap();
        let fast_cold_us = t3.elapsed().as_secs_f64() * 1e6 / iters as f64;
        println!(
            "mamba_step_cascade3 (23 distinct layers, 46 MiB HBM-cold): ref={ref_cold_us:.1} us/tok ({:.2} us/layer) fast={fast_cold_us:.1} us/tok ({:.2} us/layer) speedup={:.2}x",
            ref_cold_us / layers as f64,
            fast_cold_us / layers as f64,
            ref_cold_us / fast_cold_us
        );
    }

    #[test]
    fn mamba_prefill_matches_sequential_step_fast() {
        const NAME: &str = "mamba_prefill_matches_sequential_step_fast";
        if !testkit::device_present(NAME) {
            return;
        }
        let ctx = CudaContext::new().expect("context");
        let stream = ctx.stream().expect("stream");
        let n_rows = 17usize;
        let num_heads = 4usize;
        let head_dim = 8usize;
        let state_size = 128usize;
        let n_groups = 2usize;
        let conv_kernel = 4usize;
        let inner = num_heads * head_dim; // 32
        let grouped = n_groups * state_size; // 256
        let conv_dim = inner + 2 * grouped; // 544
        let proj_dim = inner + conv_dim + num_heads; // 580
        let group_size = inner / n_groups; // 16
        let time_step_min = 0.001f32;
        let eps = 1e-5f32;

        let mut rng = Rng::new(0x9EF1_1101);
        let cs_init = draw(&mut rng, conv_dim * conv_kernel, 0.2);
        let ss_init = draw(&mut rng, inner * state_size, 0.05);
        let proj = draw(&mut rng, n_rows * proj_dim, 0.25);
        let cw = draw(&mut rng, conv_dim * conv_kernel, 0.2);
        let cb = draw(&mut rng, conv_dim, 0.05);
        let dtb = draw(&mut rng, num_heads, 0.1);
        let al = draw(&mut rng, num_heads, 0.5);
        let dv = draw(&mut rng, num_heads, 0.2);
        let nw = draw(&mut rng, inner, 0.3);

        let proj_buf = testkit::upload_f32(&ctx, &proj);
        let cw_buf = testkit::upload_f32(&ctx, &cw);
        let cb_buf = testkit::upload_f32(&ctx, &cb);
        let dtb_buf = testkit::upload_f32(&ctx, &dtb);
        let al_buf = testkit::upload_f32(&ctx, &al);
        let d_buf = testkit::upload_f32(&ctx, &dv);
        let nw_buf = testkit::upload_f32(&ctx, &nw);
        let nf_buf = testkit::upload_f32(&ctx, &[0.0]);

        // Sequential step_fast oracle across n_rows.
        let cs_seq = testkit::upload_f32(&ctx, &cs_init);
        let ss_seq = testkit::upload_f32(&ctx, &ss_init);
        let conv_tmp = testkit::upload_f32(&ctx, &vec![0.0; conv_dim]);
        let scan_tmp = testkit::upload_f32(&ctx, &vec![0.0; inner]);
        let norm_seq = testkit::upload_f32(&ctx, &vec![0.0; n_rows * inner]);
        for t in 0..n_rows {
            let p_off = t * proj_dim * 4;
            ctx.mamba_conv1d_step_fast(
                &stream,
                MambaConv1dCall {
                    conv_state: cs_seq.range(0, conv_dim * conv_kernel * 4).unwrap(),
                    xbc: proj_buf.range(p_off + inner * 4, conv_dim * 4).unwrap(),
                    weight: cw_buf.range(0, conv_dim * conv_kernel * 4).unwrap(),
                    bias: cb_buf.range(0, conv_dim * 4).unwrap(),
                    out: conv_tmp.range(0, conv_dim * 4).unwrap(),
                    nonfinite: nf_buf.range(0, 4).unwrap(),
                    conv_dim,
                    conv_kernel,
                },
            )
            .unwrap();
            ctx.mamba_ssm_step_fast(
                &stream,
                MambaSsmCall {
                    ssm_state: ss_seq.range(0, inner * state_size * 4).unwrap(),
                    x: conv_tmp.range(0, inner * 4).unwrap(),
                    b: conv_tmp.range(inner * 4, grouped * 4).unwrap(),
                    c: conv_tmp.range((inner + grouped) * 4, grouped * 4).unwrap(),
                    dt: proj_buf
                        .range(p_off + (inner + conv_dim) * 4, num_heads * 4)
                        .unwrap(),
                    dt_bias: dtb_buf.range(0, num_heads * 4).unwrap(),
                    a_log: al_buf.range(0, num_heads * 4).unwrap(),
                    d: d_buf.range(0, num_heads * 4).unwrap(),
                    out: scan_tmp.range(0, inner * 4).unwrap(),
                    nonfinite: nf_buf.range(0, 4).unwrap(),
                    num_heads,
                    head_dim,
                    state_size,
                    n_groups,
                    time_step_min,
                },
                Some(proj_buf.range(p_off, inner * 4).unwrap()),
            )
            .unwrap();
            ctx.mamba_gated_norm_fast(
                &stream,
                scan_tmp.range(0, inner * 4).unwrap(),
                None,
                nw_buf.range(0, inner * 4).unwrap(),
                norm_seq.range(t * inner * 4, inner * 4).unwrap(),
                nf_buf.range(0, 4).unwrap(),
                inner,
                group_size,
                eps,
            )
            .unwrap();
        }

        // Batched register-resident prefill (3 launches total).
        let cs_pre = testkit::upload_f32(&ctx, &cs_init);
        let ss_pre = testkit::upload_f32(&ctx, &ss_init);
        let conv_all = testkit::upload_f32(&ctx, &vec![0.0; n_rows * conv_dim]);
        let scan_all = testkit::upload_f32(&ctx, &vec![0.0; n_rows * inner]);
        let norm_pre = testkit::upload_f32(&ctx, &vec![0.0; n_rows * inner]);
        ctx.mamba_conv1d_prefill(
            &stream,
            cs_pre.range(0, conv_dim * conv_kernel * 4).unwrap(),
            proj_buf.range(0, n_rows * proj_dim * 4).unwrap(),
            cw_buf.range(0, conv_dim * conv_kernel * 4).unwrap(),
            cb_buf.range(0, conv_dim * 4).unwrap(),
            conv_all.range(0, n_rows * conv_dim * 4).unwrap(),
            nf_buf.range(0, 4).unwrap(),
            n_rows,
            conv_dim,
            conv_kernel,
            inner,
            proj_dim,
        )
        .unwrap();
        ctx.mamba_ssm_prefill(
            &stream,
            ss_pre.range(0, inner * state_size * 4).unwrap(),
            conv_all.range(0, n_rows * conv_dim * 4).unwrap(),
            proj_buf.range(0, n_rows * proj_dim * 4).unwrap(),
            dtb_buf.range(0, num_heads * 4).unwrap(),
            al_buf.range(0, num_heads * 4).unwrap(),
            d_buf.range(0, num_heads * 4).unwrap(),
            scan_all.range(0, n_rows * inner * 4).unwrap(),
            nf_buf.range(0, 4).unwrap(),
            n_rows,
            num_heads,
            head_dim,
            state_size,
            n_groups,
            conv_dim,
            proj_dim,
            time_step_min,
            true,
        )
        .unwrap();
        ctx.mamba_gated_norm_prefill(
            &stream,
            scan_all.range(0, n_rows * inner * 4).unwrap(),
            None,
            nw_buf.range(0, inner * 4).unwrap(),
            norm_pre.range(0, n_rows * inner * 4).unwrap(),
            nf_buf.range(0, 4).unwrap(),
            n_rows,
            inner,
            group_size,
            proj_dim,
            eps,
        )
        .unwrap();
        stream.synchronize().unwrap();

        let max_abs = |a: &[f32], b: &[f32]| -> f32 {
            a.iter()
                .zip(b)
                .map(|(x, y)| (x - y).abs())
                .fold(0.0f32, f32::max)
        };
        let cs_err = max_abs(
            &testkit::floats(&testkit::read_bytes(
                &ctx,
                &cs_seq,
                conv_dim * conv_kernel * 4,
            )),
            &testkit::floats(&testkit::read_bytes(
                &ctx,
                &cs_pre,
                conv_dim * conv_kernel * 4,
            )),
        );
        let ss_err = max_abs(
            &testkit::floats(&testkit::read_bytes(&ctx, &ss_seq, inner * state_size * 4)),
            &testkit::floats(&testkit::read_bytes(&ctx, &ss_pre, inner * state_size * 4)),
        );
        let y_err = max_abs(
            &testkit::floats(&testkit::read_bytes(&ctx, &norm_seq, n_rows * inner * 4)),
            &testkit::floats(&testkit::read_bytes(&ctx, &norm_pre, n_rows * inner * 4)),
        );
        assert_eq!(read_u32(&ctx, &nf_buf), 0, "nonfinite flag tripped");
        assert!(cs_err <= 1e-6, "conv_state max_abs={cs_err}");
        assert!(ss_err <= 1e-6, "ssm_state max_abs={ss_err}");
        assert!(y_err <= 1e-5, "normed out max_abs={y_err}");
        testkit::record_gpu_passed(NAME);
    }

    #[test]
    fn mamba_prefill_grp_shared_and_tiled_conv_match_step_fast() {
        const NAME: &str = "mamba_prefill_grp_shared_and_tiled_conv_match_step_fast";
        if !testkit::device_present(NAME) {
            return;
        }
        let ctx = CudaContext::new().expect("context");
        let stream = ctx.stream().expect("stream");
        let max_abs = |a: &[f32], b: &[f32]| -> f32 {
            a.iter()
                .zip(b)
                .map(|(x, y)| (x - y).abs())
                .fold(0.0f32, f32::max)
        };
        let conv_kernel = 4usize;
        let time_step_min = 0.001f32;
        let eps = 1e-5f32;
        // grp_grid = n_groups * head_dim = 4 * 16 = 64 triggers ssm_prefill_grp_shared_kernel;
        // n_rows covers single-CTA (16), race-sensitive 2-CTA (17), and multi-tile (33).
        let configs = [
            (16usize, 128usize, true),
            (17usize, 128usize, false),
            (33usize, 256usize, true),
        ];
        for (ci, &(n_rows, state_size, fuse_gate)) in configs.iter().enumerate() {
            let num_heads = 16usize;
            let head_dim = 16usize;
            let n_groups = 4usize; // heads_per_group = 4, grp_grid = 64
            let inner = num_heads * head_dim; // 256
            let grouped = n_groups * state_size;
            let conv_dim = inner + 2 * grouped;
            let proj_dim = inner + conv_dim + num_heads;
            let group_size = inner / n_groups; // 64 (uses gated_norm_prefill_reg_kernel)

            let mut rng = Rng::new(0xC300_0001 + ci as u64);
            let cs_init = draw(&mut rng, conv_dim * conv_kernel, 0.2);
            let ss_init = draw(&mut rng, inner * state_size, 0.05);
            let proj = draw(&mut rng, n_rows * proj_dim, 0.2);
            let cw = draw(&mut rng, conv_dim * conv_kernel, 0.2);
            let cb = draw(&mut rng, conv_dim, 0.05);
            let dtb = draw(&mut rng, num_heads, 0.1);
            let al = draw(&mut rng, num_heads, 0.5);
            let dv = draw(&mut rng, num_heads, 0.2);
            let nw = draw(&mut rng, inner, 0.3);

            let proj_buf = testkit::upload_f32(&ctx, &proj);
            let cw_buf = testkit::upload_f32(&ctx, &cw);
            let cb_buf = testkit::upload_f32(&ctx, &cb);
            let dtb_buf = testkit::upload_f32(&ctx, &dtb);
            let al_buf = testkit::upload_f32(&ctx, &al);
            let d_buf = testkit::upload_f32(&ctx, &dv);
            let nw_buf = testkit::upload_f32(&ctx, &nw);
            let nf_buf = testkit::upload_f32(&ctx, &[0.0]);

            let cs_seq = testkit::upload_f32(&ctx, &cs_init);
            let ss_seq = testkit::upload_f32(&ctx, &ss_init);
            let conv_tmp = testkit::upload_f32(&ctx, &vec![0.0; conv_dim]);
            let scan_tmp = testkit::upload_f32(&ctx, &vec![0.0; inner]);
            let norm_seq = testkit::upload_f32(&ctx, &vec![0.0; n_rows * inner]);
            for t in 0..n_rows {
                let p_off = t * proj_dim * 4;
                ctx.mamba_conv1d_step_fast(
                    &stream,
                    MambaConv1dCall {
                        conv_state: cs_seq.range(0, conv_dim * conv_kernel * 4).unwrap(),
                        xbc: proj_buf.range(p_off + inner * 4, conv_dim * 4).unwrap(),
                        weight: cw_buf.range(0, conv_dim * conv_kernel * 4).unwrap(),
                        bias: cb_buf.range(0, conv_dim * 4).unwrap(),
                        out: conv_tmp.range(0, conv_dim * 4).unwrap(),
                        nonfinite: nf_buf.range(0, 4).unwrap(),
                        conv_dim,
                        conv_kernel,
                    },
                )
                .unwrap();
                let gate = proj_buf.range(p_off, inner * 4).unwrap();
                ctx.mamba_ssm_step_fast(
                    &stream,
                    MambaSsmCall {
                        ssm_state: ss_seq.range(0, inner * state_size * 4).unwrap(),
                        x: conv_tmp.range(0, inner * 4).unwrap(),
                        b: conv_tmp.range(inner * 4, grouped * 4).unwrap(),
                        c: conv_tmp.range((inner + grouped) * 4, grouped * 4).unwrap(),
                        dt: proj_buf
                            .range(p_off + (inner + conv_dim) * 4, num_heads * 4)
                            .unwrap(),
                        dt_bias: dtb_buf.range(0, num_heads * 4).unwrap(),
                        a_log: al_buf.range(0, num_heads * 4).unwrap(),
                        d: d_buf.range(0, num_heads * 4).unwrap(),
                        out: scan_tmp.range(0, inner * 4).unwrap(),
                        nonfinite: nf_buf.range(0, 4).unwrap(),
                        num_heads,
                        head_dim,
                        state_size,
                        n_groups,
                        time_step_min,
                    },
                    fuse_gate.then_some(gate),
                )
                .unwrap();
                ctx.mamba_gated_norm_fast(
                    &stream,
                    scan_tmp.range(0, inner * 4).unwrap(),
                    (!fuse_gate).then_some(gate),
                    nw_buf.range(0, inner * 4).unwrap(),
                    norm_seq.range(t * inner * 4, inner * 4).unwrap(),
                    nf_buf.range(0, 4).unwrap(),
                    inner,
                    group_size,
                    eps,
                )
                .unwrap();
            }

            let cs_pre = testkit::upload_f32(&ctx, &cs_init);
            let ss_pre = testkit::upload_f32(&ctx, &ss_init);
            let conv_all = testkit::upload_f32(&ctx, &vec![0.0; n_rows * conv_dim]);
            let scan_all = testkit::upload_f32(&ctx, &vec![0.0; n_rows * inner]);
            ctx.mamba_conv1d_prefill(
                &stream,
                cs_pre.range(0, conv_dim * conv_kernel * 4).unwrap(),
                proj_buf.range(0, n_rows * proj_dim * 4).unwrap(),
                cw_buf.range(0, conv_dim * conv_kernel * 4).unwrap(),
                cb_buf.range(0, conv_dim * 4).unwrap(),
                conv_all.range(0, n_rows * conv_dim * 4).unwrap(),
                nf_buf.range(0, 4).unwrap(),
                n_rows,
                conv_dim,
                conv_kernel,
                inner,
                proj_dim,
            )
            .unwrap();
            ctx.mamba_ssm_prefill(
                &stream,
                ss_pre.range(0, inner * state_size * 4).unwrap(),
                conv_all.range(0, n_rows * conv_dim * 4).unwrap(),
                proj_buf.range(0, n_rows * proj_dim * 4).unwrap(),
                dtb_buf.range(0, num_heads * 4).unwrap(),
                al_buf.range(0, num_heads * 4).unwrap(),
                d_buf.range(0, num_heads * 4).unwrap(),
                scan_all.range(0, n_rows * inner * 4).unwrap(),
                nf_buf.range(0, 4).unwrap(),
                n_rows,
                num_heads,
                head_dim,
                state_size,
                n_groups,
                conv_dim,
                proj_dim,
                time_step_min,
                fuse_gate,
            )
            .unwrap();
            // Exercise gated_norm_prefill_reg_kernel in-place (out == scan) and apply_gate = !fuse_gate.
            let proj_opt = (!fuse_gate).then(|| proj_buf.range(0, n_rows * proj_dim * 4).unwrap());
            ctx.mamba_gated_norm_prefill(
                &stream,
                scan_all.range(0, n_rows * inner * 4).unwrap(),
                proj_opt,
                nw_buf.range(0, inner * 4).unwrap(),
                scan_all.range(0, n_rows * inner * 4).unwrap(),
                nf_buf.range(0, 4).unwrap(),
                n_rows,
                inner,
                group_size,
                proj_dim,
                eps,
            )
            .unwrap();
            stream.synchronize().unwrap();

            assert_eq!(read_u32(&ctx, &nf_buf), 0, "n={n_rows} S={state_size}");
            let cs_err = max_abs(
                &testkit::floats(&testkit::read_bytes(
                    &ctx,
                    &cs_seq,
                    conv_dim * conv_kernel * 4,
                )),
                &testkit::floats(&testkit::read_bytes(
                    &ctx,
                    &cs_pre,
                    conv_dim * conv_kernel * 4,
                )),
            );
            let ss_err = max_abs(
                &testkit::floats(&testkit::read_bytes(&ctx, &ss_seq, inner * state_size * 4)),
                &testkit::floats(&testkit::read_bytes(&ctx, &ss_pre, inner * state_size * 4)),
            );
            let y_err = max_abs(
                &testkit::floats(&testkit::read_bytes(&ctx, &norm_seq, n_rows * inner * 4)),
                &testkit::floats(&testkit::read_bytes(&ctx, &scan_all, n_rows * inner * 4)),
            );
            assert!(cs_err <= 1e-6, "n={n_rows} S={state_size} cs_err={cs_err}");
            assert!(ss_err <= 1e-6, "n={n_rows} S={state_size} ss_err={ss_err}");
            assert!(y_err <= 1e-5, "n={n_rows} S={state_size} y_err={y_err}");
        }
        testkit::record_gpu_passed(NAME);
    }

    #[test]
    #[ignore = "GPU microbenchmark: run explicitly via fifi-gpu-run -- --ignored --nocapture"]
    fn bench_mamba_prefill_cascade3() {
        const NAME: &str = "bench_mamba_prefill_cascade3";
        if !testkit::device_present(NAME) {
            return;
        }
        let ctx = CudaContext::new().expect("context");
        let stream = ctx.stream().expect("stream");
        let layers = 23usize;
        let n_rows = 512usize;
        let num_heads = 64usize;
        let head_dim = 64usize;
        let state_size = 128usize;
        let n_groups = 8usize;
        let conv_kernel = 4usize;
        let inner = num_heads * head_dim; // 4096
        let grouped = n_groups * state_size; // 1024
        let conv_dim = inner + 2 * grouped; // 6144
        let proj_dim = inner + conv_dim + num_heads; // 10304
        let group_size = inner / n_groups; // 512
        let time_step_min = 0.001f32;
        let eps = 1e-5f32;

        let mut rng = Rng::new(0xC355_D512);
        let cs_bufs: Vec<_> = (0..layers)
            .map(|_| testkit::upload_f32(&ctx, &draw(&mut rng, conv_dim * conv_kernel, 0.1)))
            .collect();
        let ss_bufs: Vec<_> = (0..layers)
            .map(|_| testkit::upload_f32(&ctx, &draw(&mut rng, inner * state_size, 0.05)))
            .collect();
        let proj_buf = testkit::upload_f32(&ctx, &draw(&mut rng, n_rows * proj_dim, 0.2));
        let cw_buf = testkit::upload_f32(&ctx, &draw(&mut rng, conv_dim * conv_kernel, 0.1));
        let cb_buf = testkit::upload_f32(&ctx, &draw(&mut rng, conv_dim, 0.05));
        let dtb_buf = testkit::upload_f32(&ctx, &draw(&mut rng, num_heads, 0.1));
        let al_buf = testkit::upload_f32(&ctx, &draw(&mut rng, num_heads, 0.3));
        let d_buf = testkit::upload_f32(&ctx, &draw(&mut rng, num_heads, 0.2));
        let nw_buf = testkit::upload_f32(&ctx, &draw(&mut rng, inner, 0.3));
        let conv_all = testkit::upload_f32(&ctx, &vec![0.0; n_rows * conv_dim]);
        let scan_all = testkit::upload_f32(&ctx, &vec![0.0; n_rows * inner]);
        let norm_all = testkit::upload_f32(&ctx, &vec![0.0; n_rows * inner]);
        let nf_buf = testkit::upload_f32(&ctx, &[0.0]);

        let run_prefill = || {
            for l in 0..layers {
                ctx.mamba_conv1d_prefill(
                    &stream,
                    cs_bufs[l].range(0, conv_dim * conv_kernel * 4).unwrap(),
                    proj_buf.range(0, n_rows * proj_dim * 4).unwrap(),
                    cw_buf.range(0, conv_dim * conv_kernel * 4).unwrap(),
                    cb_buf.range(0, conv_dim * 4).unwrap(),
                    conv_all.range(0, n_rows * conv_dim * 4).unwrap(),
                    nf_buf.range(0, 4).unwrap(),
                    n_rows,
                    conv_dim,
                    conv_kernel,
                    inner,
                    proj_dim,
                )
                .unwrap();
                ctx.mamba_ssm_prefill(
                    &stream,
                    ss_bufs[l].range(0, inner * state_size * 4).unwrap(),
                    conv_all.range(0, n_rows * conv_dim * 4).unwrap(),
                    proj_buf.range(0, n_rows * proj_dim * 4).unwrap(),
                    dtb_buf.range(0, num_heads * 4).unwrap(),
                    al_buf.range(0, num_heads * 4).unwrap(),
                    d_buf.range(0, num_heads * 4).unwrap(),
                    scan_all.range(0, n_rows * inner * 4).unwrap(),
                    nf_buf.range(0, 4).unwrap(),
                    n_rows,
                    num_heads,
                    head_dim,
                    state_size,
                    n_groups,
                    conv_dim,
                    proj_dim,
                    time_step_min,
                    true,
                )
                .unwrap();
                ctx.mamba_gated_norm_prefill(
                    &stream,
                    scan_all.range(0, n_rows * inner * 4).unwrap(),
                    None,
                    nw_buf.range(0, inner * 4).unwrap(),
                    norm_all.range(0, n_rows * inner * 4).unwrap(),
                    nf_buf.range(0, 4).unwrap(),
                    n_rows,
                    inner,
                    group_size,
                    proj_dim,
                    eps,
                )
                .unwrap();
            }
        };

        for _ in 0..2 {
            run_prefill();
        }
        stream.synchronize().unwrap();
        let iters = 10usize;
        let t0 = std::time::Instant::now();
        for _ in 0..iters {
            run_prefill();
        }
        stream.synchronize().unwrap();
        let prefill_ms = t0.elapsed().as_secs_f64() * 1e3 / iters as f64;
        let us_per_tok = prefill_ms * 1e3 / n_rows as f64;
        let tok_per_s = n_rows as f64 / (prefill_ms / 1e3);
        println!(
            "mamba_prefill_cascade3 (23 distinct layers, n={n_rows}): {prefill_ms:.3} ms ({us_per_tok:.2} us/tok, {tok_per_s:.0} tok/s)"
        );

        let (s_scr_bytes, g_scr_bytes) = mamba_ssd_scratch_bytes(num_heads, state_size).unwrap();
        let s_scr = testkit::upload_f32(&ctx, &vec![0.0; s_scr_bytes / 4]);
        let g_scr = testkit::upload_f32(&ctx, &vec![0.0; g_scr_bytes / 4]);
        let run_ssd = || {
            for l in 0..layers {
                ctx.mamba_conv1d_prefill(
                    &stream,
                    cs_bufs[l].range(0, conv_dim * conv_kernel * 4).unwrap(),
                    proj_buf.range(0, n_rows * proj_dim * 4).unwrap(),
                    cw_buf.range(0, conv_dim * conv_kernel * 4).unwrap(),
                    cb_buf.range(0, conv_dim * 4).unwrap(),
                    conv_all.range(0, n_rows * conv_dim * 4).unwrap(),
                    nf_buf.range(0, 4).unwrap(),
                    n_rows,
                    conv_dim,
                    conv_kernel,
                    inner,
                    proj_dim,
                )
                .unwrap();
                ctx.mamba_ssd_prefill(
                    &stream,
                    ss_bufs[l].range(0, inner * state_size * 4).unwrap(),
                    conv_all.range(0, n_rows * conv_dim * 4).unwrap(),
                    proj_buf.range(0, n_rows * proj_dim * 4).unwrap(),
                    dtb_buf.range(0, num_heads * 4).unwrap(),
                    al_buf.range(0, num_heads * 4).unwrap(),
                    d_buf.range(0, num_heads * 4).unwrap(),
                    scan_all.range(0, n_rows * inner * 4).unwrap(),
                    s_scr.range(0, s_scr_bytes).unwrap(),
                    g_scr.range(0, g_scr_bytes).unwrap(),
                    nf_buf.range(0, 4).unwrap(),
                    n_rows,
                    num_heads,
                    head_dim,
                    state_size,
                    n_groups,
                    conv_dim,
                    proj_dim,
                    time_step_min,
                    true,
                )
                .unwrap();
                ctx.mamba_gated_norm_prefill(
                    &stream,
                    scan_all.range(0, n_rows * inner * 4).unwrap(),
                    None,
                    nw_buf.range(0, inner * 4).unwrap(),
                    norm_all.range(0, n_rows * inner * 4).unwrap(),
                    nf_buf.range(0, 4).unwrap(),
                    n_rows,
                    inner,
                    group_size,
                    proj_dim,
                    eps,
                )
                .unwrap();
            }
        };
        for _ in 0..2 {
            run_ssd();
        }
        stream.synchronize().unwrap();
        let t1 = std::time::Instant::now();
        for _ in 0..iters {
            run_ssd();
        }
        stream.synchronize().unwrap();
        let ssd_ms = t1.elapsed().as_secs_f64() * 1e3 / iters as f64;
        let ssd_us_per_tok = ssd_ms * 1e3 / n_rows as f64;
        let ssd_tok_per_s = n_rows as f64 / (ssd_ms / 1e3);
        println!(
            "mamba_ssd_prefill_cascade3 (23 distinct layers, n={n_rows}): {ssd_ms:.3} ms ({ssd_us_per_tok:.2} us/tok, {ssd_tok_per_s:.0} tok/s) speedup_vs_grp_shared={:.2}x",
            prefill_ms / ssd_ms
        );
    }

    #[test]
    fn mamba_ssd_prefill_matches_step_fast_and_handles_tails() {
        const NAME: &str = "mamba_ssd_prefill_matches_step_fast_and_handles_tails";
        if !testkit::device_present(NAME) {
            return;
        }
        let ctx = CudaContext::new().expect("context");
        if ctx.device_attributes_cached().unwrap().compute_capability.0 < 8 {
            return;
        }
        let stream = ctx.stream().expect("stream");
        let metrics = |a: &[f32], b: &[f32]| -> (f32, f32) {
            let mut max_abs = 0.0f32;
            let mut num = 0.0f64;
            let mut den = 0.0f64;
            for (&x, &y) in a.iter().zip(b.iter()) {
                let d = (x - y).abs();
                if d > max_abs {
                    max_abs = d;
                }
                let df = f64::from(x) - f64::from(y);
                num += df * df;
                den += f64::from(x) * f64::from(x);
            }
            let rel_l2 = if den > 0.0 {
                (num / den).sqrt() as f32
            } else {
                0.0
            };
            (max_abs, rel_l2)
        };
        let conv_kernel = 4usize;
        let time_step_min = 0.001f32;
        let eps = 1e-5f32;
        let configs = [
            (33usize, 128usize, true), // single partial chunk (< 64)
            (64usize, 128usize, true),
            (97usize, 128usize, false),
            (576usize, 128usize, true), // spans 9 chunks => exercises 8+1 batching loop!
            (97usize, 256usize, true),
        ];
        for (ci, &(n_rows, state_size, fuse_gate)) in configs.iter().enumerate() {
            let num_heads = 8usize;
            let head_dim = 64usize;
            let n_groups = 2usize;
            let inner = num_heads * head_dim; // 512
            let grouped = n_groups * state_size;
            let conv_dim = inner + 2 * grouped;
            let proj_dim = inner + conv_dim + num_heads;
            let group_size = inner / n_groups;

            let mut rng = Rng::new(0x55D0_0001 + ci as u64);
            let cs_init = draw(&mut rng, conv_dim * conv_kernel, 0.15);
            let ss_init = draw(&mut rng, inner * state_size, 0.05);
            let proj = draw(&mut rng, n_rows * proj_dim, 0.15);
            let cw = draw(&mut rng, conv_dim * conv_kernel, 0.15);
            let cb = draw(&mut rng, conv_dim, 0.05);
            let dtb = draw(&mut rng, num_heads, 0.1);
            let al = draw(&mut rng, num_heads, 0.3);
            let dv = draw(&mut rng, num_heads, 0.2);
            let nw = draw(&mut rng, inner, 0.3);

            let proj_buf = testkit::upload_f32(&ctx, &proj);
            let cw_buf = testkit::upload_f32(&ctx, &cw);
            let cb_buf = testkit::upload_f32(&ctx, &cb);
            let dtb_buf = testkit::upload_f32(&ctx, &dtb);
            let al_buf = testkit::upload_f32(&ctx, &al);
            let d_buf = testkit::upload_f32(&ctx, &dv);
            let nw_buf = testkit::upload_f32(&ctx, &nw);
            let nf_buf = testkit::upload_f32(&ctx, &[0.0]);

            // Sequential FP32 oracle via mamba_conv1d_prefill + mamba_ssm_prefill (exact FP32).
            let cs_ref = testkit::upload_f32(&ctx, &cs_init);
            let ss_ref = testkit::upload_f32(&ctx, &ss_init);
            let conv_all = testkit::upload_f32(&ctx, &vec![0.0; n_rows * conv_dim]);
            let scan_ref = testkit::upload_f32(&ctx, &vec![0.0; n_rows * inner]);
            let norm_ref = testkit::upload_f32(&ctx, &vec![0.0; n_rows * inner]);
            ctx.mamba_conv1d_prefill(
                &stream,
                cs_ref.range(0, conv_dim * conv_kernel * 4).unwrap(),
                proj_buf.range(0, n_rows * proj_dim * 4).unwrap(),
                cw_buf.range(0, conv_dim * conv_kernel * 4).unwrap(),
                cb_buf.range(0, conv_dim * 4).unwrap(),
                conv_all.range(0, n_rows * conv_dim * 4).unwrap(),
                nf_buf.range(0, 4).unwrap(),
                n_rows,
                conv_dim,
                conv_kernel,
                inner,
                proj_dim,
            )
            .unwrap();
            ctx.mamba_ssm_prefill(
                &stream,
                ss_ref.range(0, inner * state_size * 4).unwrap(),
                conv_all.range(0, n_rows * conv_dim * 4).unwrap(),
                proj_buf.range(0, n_rows * proj_dim * 4).unwrap(),
                dtb_buf.range(0, num_heads * 4).unwrap(),
                al_buf.range(0, num_heads * 4).unwrap(),
                d_buf.range(0, num_heads * 4).unwrap(),
                scan_ref.range(0, n_rows * inner * 4).unwrap(),
                nf_buf.range(0, 4).unwrap(),
                n_rows,
                num_heads,
                head_dim,
                state_size,
                n_groups,
                conv_dim,
                proj_dim,
                time_step_min,
                fuse_gate,
            )
            .unwrap();
            let proj_opt = (!fuse_gate).then(|| proj_buf.range(0, n_rows * proj_dim * 4).unwrap());
            ctx.mamba_gated_norm_prefill(
                &stream,
                scan_ref.range(0, n_rows * inner * 4).unwrap(),
                proj_opt,
                nw_buf.range(0, inner * 4).unwrap(),
                norm_ref.range(0, n_rows * inner * 4).unwrap(),
                nf_buf.range(0, 4).unwrap(),
                n_rows,
                inner,
                group_size,
                proj_dim,
                eps,
            )
            .unwrap();

            // TF32 Tensor Core SSD path on the exact same conv_all & initial state.
            let ss_ssd = testkit::upload_f32(&ctx, &ss_init);
            let scan_ssd = testkit::upload_f32(&ctx, &vec![0.0; n_rows * inner]);
            let norm_ssd = testkit::upload_f32(&ctx, &vec![0.0; n_rows * inner]);
            let (s_scr_bytes, g_scr_bytes) =
                mamba_ssd_scratch_bytes(num_heads, state_size).unwrap();
            let s_scr = testkit::upload_f32(&ctx, &vec![0.0; s_scr_bytes / 4]);
            let g_scr = testkit::upload_f32(&ctx, &vec![0.0; g_scr_bytes / 4]);
            ctx.mamba_ssd_prefill(
                &stream,
                ss_ssd.range(0, inner * state_size * 4).unwrap(),
                conv_all.range(0, n_rows * conv_dim * 4).unwrap(),
                proj_buf.range(0, n_rows * proj_dim * 4).unwrap(),
                dtb_buf.range(0, num_heads * 4).unwrap(),
                al_buf.range(0, num_heads * 4).unwrap(),
                d_buf.range(0, num_heads * 4).unwrap(),
                scan_ssd.range(0, n_rows * inner * 4).unwrap(),
                s_scr.range(0, s_scr_bytes).unwrap(),
                g_scr.range(0, g_scr_bytes).unwrap(),
                nf_buf.range(0, 4).unwrap(),
                n_rows,
                num_heads,
                head_dim,
                state_size,
                n_groups,
                conv_dim,
                proj_dim,
                time_step_min,
                fuse_gate,
            )
            .unwrap();
            let proj_opt2 = (!fuse_gate).then(|| proj_buf.range(0, n_rows * proj_dim * 4).unwrap());
            ctx.mamba_gated_norm_prefill(
                &stream,
                scan_ssd.range(0, n_rows * inner * 4).unwrap(),
                proj_opt2,
                nw_buf.range(0, inner * 4).unwrap(),
                norm_ssd.range(0, n_rows * inner * 4).unwrap(),
                nf_buf.range(0, 4).unwrap(),
                n_rows,
                inner,
                group_size,
                proj_dim,
                eps,
            )
            .unwrap();
            stream.synchronize().unwrap();

            assert_eq!(
                read_u32(&ctx, &nf_buf),
                0,
                "n={n_rows} S={state_size} fg={fuse_gate}"
            );
            let (ss_max, ss_rel) = metrics(
                &testkit::floats(&testkit::read_bytes(&ctx, &ss_ref, inner * state_size * 4)),
                &testkit::floats(&testkit::read_bytes(&ctx, &ss_ssd, inner * state_size * 4)),
            );
            let (y_max, y_rel) = metrics(
                &testkit::floats(&testkit::read_bytes(&ctx, &norm_ref, n_rows * inner * 4)),
                &testkit::floats(&testkit::read_bytes(&ctx, &norm_ssd, n_rows * inner * 4)),
            );
            assert!(
                ss_rel <= 5e-3,
                "n={n_rows} S={state_size} fg={fuse_gate} ssm_state rel_l2={ss_rel} max_abs={ss_max}"
            );
            assert!(
                y_rel <= 5e-3,
                "n={n_rows} S={state_size} fg={fuse_gate} normed rel_l2={y_rel} max_abs={y_max}"
            );
        }
        testkit::record_gpu_passed(NAME);
    }
}
