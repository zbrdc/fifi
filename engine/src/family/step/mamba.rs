//! Shared Mamba-2 state-space mixer for `family::step` (`nemotron_h_moe`, `nemotron35`, and
//! compatible hybrid SSM families).
//!
//! Layout per layer matches `nemotron35::forward::mamba` and `native/mamba_step.cu`:
//! - Input projection `[proj_dim, hidden]` emits `[gate (inner) | xBC (conv_dim) | dt (num_heads)]`
//!   in one contiguous row.
//! - Causal depthwise conv state is `[conv_dim, conv_kernel]` (full window).
//! - Selective SSM state is `[num_heads, head_dim, state_size]`.
//! - Both `conv_state` and `ssm_state` live in [`State`](super::state::State) under
//!   `RecurrentKind::Mamba`, so every Mamba-2 family inherits `StepStateLayout`,
//!   `HostSnapshotReuse`, `HostStoreDisk`, `Honeycomb`, and `LoopStep` graph replay automatically.
//!
//! Execution reuses the zero-memset warp-coalesced `resident::mamba_step` fast kernels:
//! 1. `mamba_conv1d_step_fast` shifts the full conv window and computes `silu(conv + bias)`.
//! 2. `mamba_ssm_step_fast(gate: Some(...))` performs warp-coalesced `float4` SSM update with
//!    lane-0 per-head transcendental precompute and fuses the SiLU gate into `scan`.
//! 3. `mamba_gated_norm_fast(gate: None)` runs 1-CTA-per-group RMSNorm with warp-shuffle reduction.
//! 4. `out_proj` maps the normed row back to `hidden`.
//!
//! The caller clears the shared 4-byte `nonfinite` device word once per step (not per layer).

#[cfg(feature = "native-cuda")]
use super::recipe::MambaNames;
#[cfg(feature = "native-cuda")]
use super::rows::{Cuda, Device, Map, Out, Rows, StepIo};
#[cfg(feature = "native-cuda")]
use crate::EngError;
#[cfg(feature = "native-cuda")]
use crate::kernels::cuda::resident::mamba_step::{MambaConv1dCall, MambaSsmCall};
#[cfg(feature = "native-cuda")]
use crate::kernels::cuda::{DeviceBuffer, DeviceRange, NativeWeight};

#[cfg(feature = "native-cuda")]
const F32: usize = size_of::<f32>();

/// Geometry and numerical parameters of one Mamba-2 mixer layer.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct MambaDims {
    pub(crate) num_heads: usize,
    pub(crate) head_dim: usize,
    pub(crate) state_size: usize,
    pub(crate) n_groups: usize,
    pub(crate) conv_kernel: usize,
    pub(crate) eps: f32,
    pub(crate) time_step_min: f32,
}

impl MambaDims {
    /// Validates positive dimensions, divisibility, and finite numerical parameters.
    #[cfg(any(test, feature = "native-cuda"))]
    pub(crate) fn validate(&self) -> Result<(), crate::EngError> {
        if self.num_heads == 0
            || self.head_dim == 0
            || self.state_size == 0
            || self.n_groups == 0
            || self.conv_kernel == 0
            || !self.num_heads.is_multiple_of(self.n_groups)
            || !self.eps.is_finite()
            || self.eps <= 0.0
            || !self.time_step_min.is_finite()
            || self.time_step_min < 0.0
        {
            return Err(crate::EngError::BadRequest(format!(
                "step mamba: invalid geometry or parameters {self:?}"
            )));
        }
        Ok(())
    }

    pub(crate) const fn inner_size(&self) -> usize {
        self.num_heads * self.head_dim
    }

    pub(crate) const fn grouped_state(&self) -> usize {
        self.n_groups * self.state_size
    }

    pub(crate) const fn conv_dim(&self) -> usize {
        self.inner_size() + 2 * self.grouped_state()
    }

    pub(crate) const fn proj_dim(&self) -> usize {
        self.inner_size() + self.conv_dim() + self.num_heads
    }

    /// Floats in the full causal convolution window `[conv_dim, conv_kernel]`.
    pub(crate) const fn ring_floats(&self) -> usize {
        self.conv_dim() * self.conv_kernel
    }

    /// Floats in the recurrent state matrix `[num_heads, head_dim, state_size]`.
    pub(crate) const fn record_floats(&self) -> usize {
        self.num_heads * self.head_dim * self.state_size
    }
}

/// Resolved device weights and geometry for one Mamba-2 visit.
#[cfg(feature = "native-cuda")]
pub(crate) struct Mamba<'a> {
    pub(crate) in_proj: &'a NativeWeight,
    pub(crate) out_proj: &'a NativeWeight,
    pub(crate) conv_weight: DeviceRange<'a>,
    pub(crate) conv_bias: DeviceRange<'a>,
    pub(crate) dt_bias: DeviceRange<'a>,
    /// Stored as `A_log` (GGUF checkpoints storing negative `-exp(A_log)` convert via `(-a).ln()`
    /// once at upload time).
    pub(crate) a_log: DeviceRange<'a>,
    pub(crate) d: DeviceRange<'a>,
    pub(crate) norm: DeviceRange<'a>,
    pub(crate) dims: MambaDims,
}

#[cfg(feature = "native-cuda")]
impl<'a> Mamba<'a> {
    /// Resolves a layer's [`MambaNames`] against the CUDA weight map and validates dimensions.
    pub(crate) fn resolve(
        names: &MambaNames,
        map: &Map<'a, Cuda>,
        dims: MambaDims,
    ) -> Result<Self, EngError> {
        dims.validate()?;
        let in_proj = map.native(&names.in_proj)?;
        let out_proj = map.native(&names.out_proj)?;
        let want_in = dims.proj_dim();
        let got_in = Cuda::weight_rows(in_proj);
        if got_in != want_in {
            return Err(EngError::BadRequest(format!(
                "{}: Mamba in_proj writes {got_in} columns, expected {want_in}",
                map.family
            )));
        }
        let want_out_k = dims.inner_size();
        let got_out_k = out_proj.k();
        if got_out_k != want_out_k {
            return Err(EngError::BadRequest(format!(
                "{}: Mamba out_proj reads {got_out_k} columns, expected {want_out_k}",
                map.family
            )));
        }
        Ok(Self {
            in_proj,
            out_proj,
            conv_weight: map.raw(&names.conv_weight)?,
            conv_bias: map.raw(&names.conv_bias)?,
            dt_bias: map.raw(&names.dt_bias)?,
            a_log: map.raw(&names.a)?,
            d: map.raw(&names.d)?,
            norm: map.raw(&names.norm)?,
            dims,
        })
    }
}

/// Device scratch buffers for one Mamba-2 visit over `n` rows.
#[cfg(feature = "native-cuda")]
pub(crate) struct MambaRows<'a> {
    /// Normed input rows `[n, hidden]`.
    pub(crate) input: Rows<'a, Cuda>,
    /// Projected rows `[n, proj_dim]` (`[gate | xBC | dt]`).
    pub(crate) proj: &'a DeviceBuffer,
    /// Post-conv SiLU output `[conv_dim]` for the active token row.
    pub(crate) conv_out: &'a DeviceBuffer,
    /// Post-SSM SiLU-gated scan output `[inner]` for the active token row.
    pub(crate) scan: &'a DeviceBuffer,
    /// Grouped RMSNorm output `[inner]` (and optional `q8_1` row for `out_proj`).
    pub(crate) normed: Rows<'a, Cuda>,
    /// Mixer output rows `[n, hidden]`.
    pub(crate) out: &'a DeviceBuffer,
    /// Shared 4-byte step-scoped `nonfinite` device flag, cleared once per step by the caller.
    pub(crate) nonfinite: DeviceRange<'a>,
    /// Optional bounded TF32 SSD scratch (`s_scratch || g_scratch`), `sm_80+` only.
    pub(crate) ssd_scratch: Option<&'a DeviceBuffer>,
}

/// Resolves `FIFI_CUDA_MAMBA_SSD` (`=0` disables TF32 SSD and falls back to register-resident
/// FP32 `mamba_ssm_prefill`). Cached once to avoid env locks on every layer launch.
#[cfg(feature = "native-cuda")]
pub(crate) fn mamba_ssd_env_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("FIFI_CUDA_MAMBA_SSD")
            .ok()
            .map(|v| {
                !matches!(
                    v.trim().to_ascii_lowercase().as_str(),
                    "0" | "off" | "false" | "no"
                )
            })
            .unwrap_or(true)
    })
}

/// Allocates the bounded device-only TF32 SSD scratch buffer (`s_scratch || g_scratch`) when
/// the device (`sm_80+`), geometry (`head_dim == 64`, `state_size` in `{128, 256}`,
/// `num_heads <= 65535`), chunk size (`prefill_rows >= 64`), and `FIFI_CUDA_MAMBA_SSD` allow it.
#[cfg(feature = "native-cuda")]
pub(crate) fn open_ssd_scratch(
    ctx: &crate::kernels::cuda::CudaContext,
    family: &str,
    mamba_dims: Option<MambaDims>,
    prefill_rows: usize,
) -> Result<Option<DeviceBuffer>, EngError> {
    use crate::kernels::cuda::resident::mamba_step::{MAMBA_SSD_CHUNK, mamba_ssd_scratch_bytes};
    let Some(d) = mamba_dims else {
        return Ok(None);
    };
    if prefill_rows < MAMBA_SSD_CHUNK
        || d.head_dim != MAMBA_SSD_CHUNK
        || (d.state_size != 128 && d.state_size != 256)
        || d.num_heads > 65535
        || !mamba_ssd_env_enabled()
        || !ctx
            .device_attributes_cached()
            .is_ok_and(|a| a.compute_capability.0 >= 8)
    {
        return Ok(None);
    }
    let Some((s_bytes, g_bytes)) = mamba_ssd_scratch_bytes(d.num_heads, d.state_size) else {
        return Ok(None);
    };
    let total_bytes = s_bytes.checked_add(g_bytes).ok_or_else(|| {
        EngError::MemoryPlan(format!("{family}: mamba_ssd scratch size overflow"))
    })?;
    ctx.allocate(total_bytes).map(Some)
}

/// Per-visit mutable device state for one Mamba-2 layer.
#[cfg(feature = "native-cuda")]
pub(crate) struct MambaState<'a> {
    /// Causal convolution window `[conv_dim, conv_kernel]` (F32).
    pub(crate) conv_state: DeviceRange<'a>,
    /// Selective SSM state matrix `[num_heads, head_dim, state_size]` (F32).
    pub(crate) ssm_state: DeviceRange<'a>,
}

/// Runs one Mamba-2 visit over `n` rows on CUDA using the zero-memset warp-coalesced fast kernels.
///
/// For `n == 1` (decode) this performs one `in_proj`, three fast Mamba kernels with fused SiLU
/// gating (zero per-layer `cudaMemsetAsync`), and one `out_proj`. For `n > 1` (prefill) the
/// projections batch across all `n` rows and dispatch to chunked TF32 Tensor Core SSD (`n >= 64`
/// on `sm_80+` when `ssd_scratch` is present and `FIFI_CUDA_MAMBA_SSD != 0`) or register-resident
/// FP32 `mamba_ssm_prefill`.
#[cfg(feature = "native-cuda")]
pub(crate) fn mix_cuda(
    io: &StepIo<'_, Cuda>,
    layer: &Mamba<'_>,
    rows: &MambaRows<'_>,
    state: MambaState<'_>,
    n: usize,
) -> Result<(), EngError> {
    if n == 0 {
        return Err(EngError::BadRequest(format!(
            "{}: Mamba mixer requires at least one row",
            io.family
        )));
    }
    let d = &layer.dims;
    let inner = d.inner_size();
    let grouped = d.grouped_state();
    let conv_dim = d.conv_dim();
    let proj_dim = d.proj_dim();
    let group_size = inner / d.n_groups;
    let hidden = Cuda::weight_rows(layer.out_proj);

    let normed_f32 = rows.normed.f32.ok_or_else(|| {
        EngError::BadRequest(format!(
            "{}: Mamba mixer requires f32 normed scratch rows",
            io.family
        ))
    })?;

    // 1. Batched input projection: [n, hidden] -> [n, proj_dim] = [gate | xBC | dt].
    let proj_all = Cuda::buffer_range(rows.proj, 0, n * proj_dim * F32)?;
    io.project_role_into(
        "ssm_in",
        layer.in_proj,
        rows.input,
        n,
        Out {
            dst: proj_all,
            ld: proj_dim,
            col_off: 0,
        },
    )?;

    // 2. Recurrence: single-launch register-resident prefill when n > 1 and supported;
    // otherwise zero-memset warp-coalesced fast decode step(s).
    let can_prefill_reg = n > 1
        && n <= 65535
        && (d.state_size == 128 || d.state_size == 256)
        && inner.is_multiple_of(4)
        && conv_dim.is_multiple_of(4);
    let conv_w = Cuda::range_slice(layer.conv_weight, 0, d.ring_floats() * F32)?;
    let conv_b = Cuda::range_slice(layer.conv_bias, 0, conv_dim * F32)?;
    let dt_b = Cuda::range_slice(layer.dt_bias, 0, d.num_heads * F32)?;
    let a_log = Cuda::range_slice(layer.a_log, 0, d.num_heads * F32)?;
    let skip_d = Cuda::range_slice(layer.d, 0, d.num_heads * F32)?;
    let norm_w = Cuda::range_slice(layer.norm, 0, inner * F32)?;
    let normed_all = Cuda::buffer_range(normed_f32, 0, n * inner * F32)?;

    if can_prefill_reg {
        let conv_out_all = Cuda::buffer_range(rows.conv_out, 0, n * conv_dim * F32)?;
        let scan_all = Cuda::buffer_range(rows.scan, 0, n * inner * F32)?;
        io.ctx.mamba_conv1d_prefill(
            io.stream,
            state.conv_state,
            proj_all,
            conv_w,
            conv_b,
            conv_out_all,
            rows.nonfinite,
            n,
            conv_dim,
            d.conv_kernel,
            inner,
            proj_dim,
        )?;
        let ssd_pair = if n >= crate::kernels::cuda::resident::mamba_step::MAMBA_SSD_CHUNK
            && d.head_dim == crate::kernels::cuda::resident::mamba_step::MAMBA_SSD_CHUNK
            && d.num_heads <= 65535
            && mamba_ssd_env_enabled()
            && io
                .ctx
                .device_attributes_cached()
                .is_ok_and(|a| a.compute_capability.0 >= 8)
        {
            rows.ssd_scratch.and_then(|buf| {
                let (s_bytes, g_bytes) =
                    crate::kernels::cuda::resident::mamba_step::mamba_ssd_scratch_bytes(
                        d.num_heads,
                        d.state_size,
                    )?;
                let s_scr = Cuda::buffer_range(buf, 0, s_bytes).ok()?;
                let g_scr = Cuda::buffer_range(buf, s_bytes, g_bytes).ok()?;
                Some((s_scr, g_scr))
            })
        } else {
            None
        };
        if let Some((s_scr, g_scr)) = ssd_pair {
            io.ctx.mamba_ssd_prefill(
                io.stream,
                state.ssm_state,
                conv_out_all,
                proj_all,
                dt_b,
                a_log,
                skip_d,
                scan_all,
                s_scr,
                g_scr,
                rows.nonfinite,
                n,
                d.num_heads,
                d.head_dim,
                d.state_size,
                d.n_groups,
                conv_dim,
                proj_dim,
                d.time_step_min,
                true,
            )?;
        } else {
            io.ctx.mamba_ssm_prefill(
                io.stream,
                state.ssm_state,
                conv_out_all,
                proj_all,
                dt_b,
                a_log,
                skip_d,
                scan_all,
                rows.nonfinite,
                n,
                d.num_heads,
                d.head_dim,
                d.state_size,
                d.n_groups,
                conv_dim,
                proj_dim,
                d.time_step_min,
                true,
            )?;
        }
        io.ctx.mamba_gated_norm_prefill(
            io.stream,
            scan_all,
            None,
            norm_w,
            normed_all,
            rows.nonfinite,
            n,
            inner,
            group_size,
            proj_dim,
            d.eps,
        )?;
    } else {
        let conv_out = Cuda::buffer_range(rows.conv_out, 0, conv_dim * F32)?;
        let scan_row = Cuda::buffer_range(rows.scan, 0, inner * F32)?;
        let x_slice = Cuda::buffer_range(rows.conv_out, 0, inner * F32)?;
        let b_slice = Cuda::buffer_range(rows.conv_out, inner * F32, grouped * F32)?;
        let c_slice = Cuda::buffer_range(rows.conv_out, (inner + grouped) * F32, grouped * F32)?;

        for row in 0..n {
            let row_byte_off = row * proj_dim * F32;
            let gate_row = Cuda::buffer_range(rows.proj, row_byte_off, inner * F32)?;
            let xbc_row =
                Cuda::buffer_range(rows.proj, row_byte_off + inner * F32, conv_dim * F32)?;
            let dt_row = Cuda::buffer_range(
                rows.proj,
                row_byte_off + (inner + conv_dim) * F32,
                d.num_heads * F32,
            )?;
            let norm_row = Cuda::buffer_range(normed_f32, row * inner * F32, inner * F32)?;

            io.ctx.mamba_conv1d_step_fast(
                io.stream,
                MambaConv1dCall {
                    conv_state: state.conv_state,
                    xbc: xbc_row,
                    weight: conv_w,
                    bias: conv_b,
                    out: conv_out,
                    nonfinite: rows.nonfinite,
                    conv_dim,
                    conv_kernel: d.conv_kernel,
                },
            )?;
            io.ctx.mamba_ssm_step_fast(
                io.stream,
                MambaSsmCall {
                    ssm_state: state.ssm_state,
                    x: x_slice,
                    b: b_slice,
                    c: c_slice,
                    dt: dt_row,
                    dt_bias: dt_b,
                    a_log,
                    d: skip_d,
                    out: scan_row,
                    nonfinite: rows.nonfinite,
                    num_heads: d.num_heads,
                    head_dim: d.head_dim,
                    state_size: d.state_size,
                    n_groups: d.n_groups,
                    time_step_min: d.time_step_min,
                },
                Some(gate_row),
            )?;
            io.ctx.mamba_gated_norm_fast(
                io.stream,
                scan_row,
                None,
                norm_w,
                norm_row,
                rows.nonfinite,
                inner,
                group_size,
                d.eps,
            )?;
        }
    }

    // 3. Batched output projection: [n, inner] -> [n, hidden].
    if io.reads_q8(layer.out_proj, rows.normed, n) {
        Cuda::quantize_q8_1_rows(io, normed_all, rows.normed.q8, inner, n)?;
    }
    io.project_role_into(
        "ssm_out",
        layer.out_proj,
        rows.normed,
        n,
        Out::packed(rows.out, n, hidden)?,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mamba_dims_match_cascade3_geometry() {
        let d = MambaDims {
            num_heads: 64,
            head_dim: 64,
            state_size: 128,
            n_groups: 8,
            conv_kernel: 4,
            eps: 1e-5,
            time_step_min: 0.001,
        };
        assert_eq!(d.inner_size(), 4096);
        assert_eq!(d.grouped_state(), 1024);
        assert_eq!(d.conv_dim(), 6144);
        assert_eq!(d.proj_dim(), 10304);
        assert_eq!(d.ring_floats(), 24576);
        assert_eq!(d.record_floats(), 524_288);
    }
}
