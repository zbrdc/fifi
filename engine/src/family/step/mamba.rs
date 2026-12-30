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
    /// Validates dimensions, parameters, and byte sizes.
    #[cfg_attr(
        not(feature = "native-cuda"),
        allow(
            dead_code,
            reason = "validated by CUDA Mamba-2 path and host overflow tests"
        )
    )]
    pub(crate) fn validate(&self) -> Result<(), crate::EngError> {
        self.mirror_bytes().map(|_| ())
    }

    /// Returns double-buffered `(conv + ssm) * 2` F32 mirror bytes after validating overflow.
    #[cfg_attr(
        not(feature = "native-cuda"),
        allow(
            dead_code,
            reason = "validated by CUDA Mamba-2 path and host overflow tests"
        )
    )]
    pub(crate) fn mirror_bytes(&self) -> Result<u64, crate::EngError> {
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
        let overflow = || {
            crate::EngError::BadRequest(format!(
                "step mamba: dimension or byte size overflow {self:?}"
            ))
        };
        let inner = self
            .num_heads
            .checked_mul(self.head_dim)
            .ok_or_else(overflow)?;
        let grouped = self
            .n_groups
            .checked_mul(self.state_size)
            .ok_or_else(overflow)?;
        let two_grouped = grouped.checked_mul(2).ok_or_else(overflow)?;
        let conv_dim = inner.checked_add(two_grouped).ok_or_else(overflow)?;
        let _proj_dim = inner
            .checked_add(conv_dim)
            .and_then(|v| v.checked_add(self.num_heads))
            .ok_or_else(overflow)?;
        let ring_floats = conv_dim
            .checked_mul(self.conv_kernel)
            .ok_or_else(overflow)?;
        let record_floats = inner.checked_mul(self.state_size).ok_or_else(overflow)?;
        let f32_bytes = size_of::<f32>();
        let conv_bytes = ring_floats.checked_mul(f32_bytes).ok_or_else(overflow)?;
        let ssm_bytes = record_floats.checked_mul(f32_bytes).ok_or_else(overflow)?;
        let layer_bytes = conv_bytes.checked_add(ssm_bytes).ok_or_else(overflow)?;
        u64::try_from(layer_bytes)
            .ok()
            .and_then(|b| b.checked_mul(2))
            .ok_or_else(overflow)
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

/// Returns the byte size of the zero-initialized Mamba-2 scan scratch buffer `[prefill_rows, inner]`.
#[cfg(any(feature = "native-cuda", test))]
pub(crate) fn scan_scratch_bytes(
    family: &str,
    d: MambaDims,
    prefill_rows: usize,
) -> Result<usize, crate::EngError> {
    prefill_rows
        .checked_mul(d.inner_size())
        .and_then(|elems| elems.checked_mul(size_of::<f32>()))
        .ok_or_else(|| crate::EngError::MemoryPlan(format!("{family}: mamba_scan size overflow")))
}

/// Allocates and device-zeroes the Mamba-2 scan scratch buffer `[prefill_rows, inner]` without
/// staging host zero vectors.
#[cfg(feature = "native-cuda")]
pub(crate) fn open_scan_scratch(
    ctx: &crate::kernels::cuda::CudaContext,
    family: &str,
    mamba_dims: Option<MambaDims>,
    prefill_rows: usize,
) -> Result<Option<DeviceBuffer>, EngError> {
    mamba_dims
        .map(|d| ctx.allocate_zeroed(scan_scratch_bytes(family, d, prefill_rows)?))
        .transpose()
}

/// Allocates the bounded device-only TF32 SSD scratch buffer (`s_scratch || g_scratch`) for a
/// device (`sm_80+`), a geometry (`head_dim == 64`, `state_size` in `{128, 256}`,
/// `num_heads <= 65535`), a chunk size (`prefill_rows >= 64`), and a `FIFI_CUDA_MAMBA_SSD` setting
/// that together allow it.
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

/// Verification-window checkpoint arguments for [`mix_cuda_checkpointed`].
#[cfg(feature = "native-cuda")]
pub(crate) struct MambaVerify<'a> {
    pub(crate) slot: usize,
    pub(crate) checkpoints: Option<&'a super::state::RunningCheckpoints>,
    pub(crate) active: bool,
}

#[cfg(feature = "native-cuda")]
impl<'a> MambaVerify<'a> {
    /// Creates verification-window checkpoint arguments for one session `slot`.
    pub(crate) const fn new(
        slot: usize,
        checkpoints: Option<&'a super::state::RunningCheckpoints>,
        active: bool,
    ) -> Self {
        Self {
            slot,
            checkpoints,
            active,
        }
    }
}

/// Runs one Mamba-2 visit over `n` rows on CUDA.
///
/// With `verify.active` set or `verify.checkpoints` present, `n > 1` runs one row per step so
/// recurrence output matches sequential single-row decode bit-for-bit. Projections also match
/// with `io.exact` set. For `row + 1 < n`, it saves an on-device checkpoint.
#[cfg(feature = "native-cuda")]
pub(crate) fn mix_cuda_checkpointed(
    io: &StepIo<'_, Cuda>,
    layer: &Mamba<'_>,
    rows: &MambaRows<'_>,
    state: MambaState<'_>,
    verify: MambaVerify<'_>,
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

    // 2. Recurrence: single-launch register-resident prefill when n > 1, not a verify window,
    // and supported; otherwise zero-memset warp-coalesced fast decode step(s).
    let force_row_by_row = n > 1 && (verify.checkpoints.is_some() || verify.active);
    let can_prefill_reg = !force_row_by_row
        && n > 1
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
            if row + 1 < n
                && let Some(ckpts) = verify.checkpoints
            {
                let (ckpt_ring, ckpt_record) = ckpts.ranges_for(
                    row,
                    verify.slot,
                    d.ring_floats() * F32,
                    d.record_floats() * F32,
                )?;
                io.ctx
                    .copy_device_pinned(io.stream, state.conv_state, ckpt_ring)?;
                io.ctx
                    .copy_device_pinned(io.stream, state.ssm_state, ckpt_record)?;
            }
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

/// Output of one F32 Mamba-2 round-trip step: `(normed_f32, next_conv_bytes, next_ssm_bytes)`.
#[cfg(feature = "native-cuda")]
pub(crate) type F32MambaStepOut = (Vec<f32>, Vec<u8>, Vec<u8>);

/// Downloaded `(conv_layers, ssm_layers)` little-endian F32 byte vectors for a device mirror.
#[cfg(feature = "native-cuda")]
pub(crate) type F32MambaHostPair = (Vec<Vec<u8>>, Vec<Vec<u8>>);

/// Device-resident F32 state pair (`conv`, `ssm`) for one Mamba-2 layer.
#[cfg(feature = "native-cuda")]
pub(crate) struct F32MambaDeviceLayer {
    conv: DeviceBuffer,
    ssm: DeviceBuffer,
    conv_bytes: usize,
    ssm_bytes: usize,
}

/// Double-buffered per-session device mirror for F32 Mamba-2 state outside `LoopStep`.
///
/// Each layer runs against `next[slot]` after copying `active[slot]` once per step.
/// [`Self::commit`] swaps touched slots into `active`. [`Self::abort`] drops staged work
/// without changing `active`.
#[cfg(feature = "native-cuda")]
pub(crate) struct F32MambaMirror {
    active: Vec<F32MambaDeviceLayer>,
    next: Vec<F32MambaDeviceLayer>,
    staged: Vec<bool>,
    dims: Vec<MambaDims>,
    device_valid: bool,
    device_dirty: bool,
    total_bytes: u64,
    // Keep after `active`/`next` so CUDA buffers drop before ledger credits release.
    ledger_hold: Option<crate::family::mem::resource_ledger::CommittedAllocation>,
}

#[cfg(feature = "native-cuda")]
impl F32MambaMirror {
    pub(crate) fn new(
        ctx: &crate::kernels::cuda::CudaContext,
        runner: &F32MambaDeviceStep,
        dims: &[MambaDims],
    ) -> Result<Self, EngError> {
        Self::new_with_ledger(ctx, runner, dims, None)
    }

    pub(crate) fn new_with_ledger(
        ctx: &crate::kernels::cuda::CudaContext,
        runner: &F32MambaDeviceStep,
        dims: &[MambaDims],
        ledger: Option<(
            &std::sync::Arc<crate::family::mem::resource_ledger::ResourceLedger>,
            crate::family::mem::resource_ledger::ResourceOwnerId,
        )>,
    ) -> Result<Self, EngError> {
        use crate::family::mem::resource_ledger::{LedgerReservation, ResourceCategory};
        let mut total_bytes = 0u64;
        for &d in dims {
            let layer_bytes = d.mirror_bytes()?;
            total_bytes = total_bytes.checked_add(layer_bytes).ok_or_else(|| {
                EngError::BadRequest("step mamba: mirror total VRAM byte overflow".into())
            })?;
        }
        let reservation =
            try_reserve_mamba_device(ledger, ResourceCategory::RecurrentState, total_bytes)?;
        let mut active = Vec::with_capacity(dims.len());
        let mut next = Vec::with_capacity(dims.len());
        for &d in dims {
            active.push(runner.alloc_device_layer(ctx, d)?);
            next.push(runner.alloc_device_layer(ctx, d)?);
        }
        let ledger_hold = reservation.map(LedgerReservation::commit);
        Ok(Self {
            active,
            next,
            staged: vec![false; dims.len()],
            dims: dims.to_vec(),
            device_valid: false,
            device_dirty: false,
            total_bytes,
            ledger_hold,
        })
    }

    pub(crate) fn total_vram_bytes(&self) -> u64 {
        self.total_bytes
    }

    /// Adopts already-allocated mirror VRAM into `ledger` (idempotent).
    pub(crate) fn bind_resource_ledger(
        &mut self,
        ledger: &std::sync::Arc<crate::family::mem::resource_ledger::ResourceLedger>,
        owner: crate::family::mem::resource_ledger::ResourceOwnerId,
    ) {
        use crate::family::mem::resource_ledger::ResourceCategory;
        adopt_mamba_hold(
            ledger,
            owner,
            ResourceCategory::RecurrentState,
            self.total_bytes,
            &mut self.ledger_hold,
        );
    }

    pub(crate) fn matches_dims(&self, dims: &[MambaDims]) -> bool {
        self.dims.as_slice() == dims
    }

    pub(crate) fn is_valid(&self) -> bool {
        self.device_valid
    }

    pub(crate) fn is_dirty(&self) -> bool {
        self.device_dirty
    }

    pub(crate) fn invalidate(&mut self) {
        self.device_valid = false;
        self.device_dirty = false;
        self.staged.fill(false);
    }

    pub(crate) fn commit(&mut self) {
        let mut touched = false;
        for slot in 0..self.staged.len() {
            if self.staged[slot] {
                std::mem::swap(&mut self.active[slot], &mut self.next[slot]);
                self.staged[slot] = false;
                touched = true;
            }
        }
        if touched {
            self.device_valid = true;
            self.device_dirty = true;
        }
    }

    pub(crate) fn abort(&mut self) {
        self.staged.fill(false);
    }
}

/// Resident BF16 or F8_E4M3 linear weight view for stream-chained Mamba-2 projections.
#[cfg(feature = "native-cuda")]
#[derive(Clone, Copy)]
pub(crate) struct F32MambaLinear<'a> {
    pub(crate) codes: &'a DeviceBuffer,
    pub(crate) shape: [usize; 2],
    pub(crate) scale: f32,
    pub(crate) is_bf16: bool,
}

/// Host little-endian F32 weight slices for one Mamba-2 layer uploaded once by [`F32MambaDeviceStep`].
#[cfg(feature = "native-cuda")]
#[derive(Clone, Copy)]
pub(crate) struct F32MambaWeights<'a> {
    pub(crate) conv_weight: &'a [u8],
    pub(crate) conv_bias: &'a [u8],
    pub(crate) dt_bias: &'a [u8],
    pub(crate) a_log: &'a [u8],
    pub(crate) d: &'a [u8],
    pub(crate) norm: &'a [u8],
}

#[cfg(feature = "native-cuda")]
struct TrackedDeviceBuf {
    buf: DeviceBuffer,
    bytes: u64,
    ledger_hold: Option<crate::family::mem::resource_ledger::CommittedAllocation>,
}

#[cfg(feature = "native-cuda")]
struct SmallMambaWeights {
    dims: MambaDims,
    conv_weight: DeviceBuffer,
    conv_bias: DeviceBuffer,
    dt_bias: DeviceBuffer,
    a_log: DeviceBuffer,
    d: DeviceBuffer,
    norm: DeviceBuffer,
    bytes: u64,
    ledger_hold: Option<crate::family::mem::resource_ledger::CommittedAllocation>,
}

#[cfg(feature = "native-cuda")]
fn try_reserve_mamba_device(
    ledger: Option<(
        &std::sync::Arc<crate::family::mem::resource_ledger::ResourceLedger>,
        crate::family::mem::resource_ledger::ResourceOwnerId,
    )>,
    category: crate::family::mem::resource_ledger::ResourceCategory,
    bytes: u64,
) -> Result<Option<crate::family::mem::resource_ledger::LedgerReservation>, EngError> {
    use crate::family::mem::resource_ledger::PhysicalMemoryDomain;
    if bytes == 0 {
        return Ok(None);
    }
    let Some((ledger, owner)) = ledger else {
        return Ok(None);
    };
    // Pass DiscreteDevice directly so unified ledgers enforce accelerator_budget_bytes.
    ledger
        .try_reserve(owner, PhysicalMemoryDomain::DiscreteDevice, category, bytes)
        .map(Some)
        .map_err(|e| {
            EngError::BadRequest(format!(
                "step mamba: device VRAM ledger reserve failed ({bytes} B): {e}"
            ))
        })
}

#[cfg(feature = "native-cuda")]
fn adopt_mamba_hold(
    ledger: &std::sync::Arc<crate::family::mem::resource_ledger::ResourceLedger>,
    owner: crate::family::mem::resource_ledger::ResourceOwnerId,
    category: crate::family::mem::resource_ledger::ResourceCategory,
    bytes: u64,
    hold: &mut Option<crate::family::mem::resource_ledger::CommittedAllocation>,
) {
    use crate::family::mem::resource_ledger::PhysicalMemoryDomain;
    if hold.is_none() && bytes > 0 {
        *hold = Some(ledger.adopt_preallocated(
            owner,
            PhysicalMemoryDomain::DiscreteDevice,
            category,
            bytes,
        ));
    }
}

#[cfg(feature = "native-cuda")]
fn ensure_dev_buf<'a>(
    slot: &'a mut Option<TrackedDeviceBuf>,
    ctx: &crate::kernels::cuda::CudaContext,
    bytes: usize,
    ledger: Option<(
        &std::sync::Arc<crate::family::mem::resource_ledger::ResourceLedger>,
        crate::family::mem::resource_ledger::ResourceOwnerId,
    )>,
) -> Result<&'a DeviceBuffer, EngError> {
    use crate::family::mem::resource_ledger::{LedgerReservation, ResourceCategory};
    if slot.as_ref().is_none_or(|t| t.buf.bytes() < bytes) {
        // Drop any previous allocation and release its credits before reserving replacement bytes.
        *slot = None;
        let bytes_u64 = u64::try_from(bytes).map_err(|_| {
            EngError::BadRequest("step mamba: scratch buffer byte size overflow".into())
        })?;
        let reservation =
            try_reserve_mamba_device(ledger, ResourceCategory::ExecutionWorkspace, bytes_u64)?;
        let buf = ctx.allocate(bytes)?;
        *slot = Some(TrackedDeviceBuf {
            buf,
            bytes: bytes_u64,
            ledger_hold: reservation.map(LedgerReservation::commit),
        });
    }
    Ok(&slot.as_ref().expect("device buffer allocated").buf)
}

#[cfg(feature = "native-cuda")]
fn check_f32_bytes_finite(bytes: &[u8], label: &str) -> Result<(), EngError> {
    let (chunks, rem) = bytes.as_chunks::<4>();
    if !rem.is_empty() || chunks.iter().any(|b| !f32::from_le_bytes(*b).is_finite()) {
        return Err(EngError::BadRequest(format!(
            "step mamba: {label} is not finite or not F32-aligned"
        )));
    }
    Ok(())
}

#[cfg(feature = "native-cuda")]
fn validate_linear(w: F32MambaLinear<'_>, layer_key: &str, label: &str) -> Result<(), EngError> {
    let elem_bytes = if w.is_bf16 { 2usize } else { 1usize };
    let want_bytes = w.shape[0]
        .checked_mul(w.shape[1])
        .and_then(|n| n.checked_mul(elem_bytes))
        .ok_or_else(|| {
            EngError::BadRequest(format!("step mamba: {layer_key} {label} size overflow"))
        })?;
    if w.codes.bytes() != want_bytes || (!w.is_bf16 && (!w.scale.is_finite() || w.scale <= 0.0)) {
        return Err(EngError::BadRequest(format!(
            "step mamba: invalid {label} bytes or scale for {layer_key}"
        )));
    }
    Ok(())
}

#[cfg(feature = "native-cuda")]
fn launch_linear(
    ctx: &crate::kernels::cuda::CudaContext,
    stream: &crate::kernels::cuda::DeviceStream,
    w: F32MambaLinear<'_>,
    x: DeviceRange<'_>,
    y: DeviceRange<'_>,
    flag: DeviceRange<'_>,
) -> Result<(), EngError> {
    if w.is_bf16 {
        ctx.bf16_gemv_launch_on(stream, w.codes, w.shape, x, y, flag)
    } else {
        ctx.f8_gemv_launch_on(stream, w.codes, w.scale, w.shape, x, y, flag)
    }
}

#[cfg(feature = "native-cuda")]
#[allow(
    clippy::too_many_arguments,
    reason = "device launch helper forwards validated Mamba-2 buffers and dims"
)]
fn launch_step_with(
    ctx: &crate::kernels::cuda::CudaContext,
    stream: &crate::kernels::cuda::DeviceStream,
    weights: &SmallMambaWeights,
    nonfinite: &DeviceBuffer,
    layer_key: &str,
    dims: MambaDims,
    conv_state: DeviceRange<'_>,
    ssm_state: DeviceRange<'_>,
    proj_row: DeviceRange<'_>,
    conv_out: DeviceRange<'_>,
    scan: DeviceRange<'_>,
    normed: DeviceRange<'_>,
) -> Result<(), EngError> {
    launch_step_with_flag(
        ctx,
        stream,
        weights,
        nonfinite.range(0, F32)?,
        layer_key,
        dims,
        conv_state,
        ssm_state,
        proj_row,
        conv_out,
        scan,
        normed,
    )
}

#[cfg(feature = "native-cuda")]
#[allow(
    clippy::too_many_arguments,
    reason = "device launch helper forwards validated Mamba-2 buffers, flag range, and dims"
)]
fn launch_step_with_flag(
    ctx: &crate::kernels::cuda::CudaContext,
    stream: &crate::kernels::cuda::DeviceStream,
    weights: &SmallMambaWeights,
    nf: DeviceRange<'_>,
    layer_key: &str,
    dims: MambaDims,
    conv_state: DeviceRange<'_>,
    ssm_state: DeviceRange<'_>,
    proj_row: DeviceRange<'_>,
    conv_out: DeviceRange<'_>,
    scan: DeviceRange<'_>,
    normed: DeviceRange<'_>,
) -> Result<(), EngError> {
    dims.validate()?;
    if weights.dims != dims {
        return Err(EngError::BadRequest(format!(
            "step mamba: layer {layer_key} geometry mismatch"
        )));
    }
    let inner = dims.inner_size();
    let grouped = dims.grouped_state();
    let conv_dim = dims.conv_dim();
    let group_size = inner / dims.n_groups;
    let conv_w = weights.conv_weight.range(0, dims.ring_floats() * F32)?;
    let conv_b = weights.conv_bias.range(0, conv_dim * F32)?;
    let dt_b = weights.dt_bias.range(0, dims.num_heads * F32)?;
    let a_log = weights.a_log.range(0, dims.num_heads * F32)?;
    let skip_d = weights.d.range(0, dims.num_heads * F32)?;
    let norm_w = weights.norm.range(0, inner * F32)?;
    let gate = Cuda::range_slice(proj_row, 0, inner * F32)?;
    let xbc = Cuda::range_slice(proj_row, inner * F32, conv_dim * F32)?;
    let dt = Cuda::range_slice(proj_row, (inner + conv_dim) * F32, dims.num_heads * F32)?;
    let x_slice = Cuda::range_slice(conv_out, 0, inner * F32)?;
    let b_slice = Cuda::range_slice(conv_out, inner * F32, grouped * F32)?;
    let c_slice = Cuda::range_slice(conv_out, (inner + grouped) * F32, grouped * F32)?;
    ctx.mamba_conv1d_step_fast(
        stream,
        MambaConv1dCall {
            conv_state,
            xbc,
            weight: conv_w,
            bias: conv_b,
            out: conv_out,
            nonfinite: nf,
            conv_dim,
            conv_kernel: dims.conv_kernel,
        },
    )?;
    ctx.mamba_ssm_step_fast(
        stream,
        MambaSsmCall {
            ssm_state,
            x: x_slice,
            b: b_slice,
            c: c_slice,
            dt,
            dt_bias: dt_b,
            a_log,
            d: skip_d,
            out: scan,
            nonfinite: nf,
            num_heads: dims.num_heads,
            head_dim: dims.head_dim,
            state_size: dims.state_size,
            n_groups: dims.n_groups,
            time_step_min: dims.time_step_min,
        },
        Some(gate),
    )?;
    ctx.mamba_gated_norm_fast(
        stream, scan, None, norm_w, normed, nf, inner, group_size, dims.eps,
    )
}

/// Reusable CUDA runner for F32 host-orchestrated Mamba-2 layers (`nemotron35` and future hybrid
/// SSM adapters outside `LoopStep`).
///
/// Reuses `mamba_conv1d_step_fast`, `mamba_ssm_step_fast(gate: Some(...))`, and
/// `mamba_gated_norm_fast(gate: None)` with once-per-layer small-weight uploads, reusable device
/// scratch buffers, and a single shared 4-byte `nonfinite` device flag. Callers that keep state
/// resident on device can call [`Self::clear_nonfinite`] once per step and [`Self::launch_step_on`]
/// directly. Host-state callers use [`Self::step_roundtrip`].
#[cfg(feature = "native-cuda")]
pub(crate) struct F32MambaDeviceStep {
    stream: crate::kernels::cuda::DeviceStream,
    small_weights: std::collections::HashMap<String, SmallMambaWeights>,
    conv_state: Option<TrackedDeviceBuf>,
    ssm_state: Option<TrackedDeviceBuf>,
    proj: Option<TrackedDeviceBuf>,
    conv_out: Option<TrackedDeviceBuf>,
    scan: Option<TrackedDeviceBuf>,
    normed: Option<TrackedDeviceBuf>,
    norm_in: Option<TrackedDeviceBuf>,
    /// Contiguous `[out (hidden*4) | in_flag (4) | out_flag (4) | step_nf (4)]` for 1-sync D2H.
    out_pack: Option<TrackedDeviceBuf>,
    nonfinite: TrackedDeviceBuf,
    ledger: Option<(
        std::sync::Arc<crate::family::mem::resource_ledger::ResourceLedger>,
        crate::family::mem::resource_ledger::ResourceOwnerId,
    )>,
    proj_host_bytes: Vec<u8>,
    norm_host_bytes: Vec<u8>,
    out_pack_host_bytes: Vec<u8>,
}

#[cfg(feature = "native-cuda")]
impl F32MambaDeviceStep {
    pub(crate) fn new(ctx: &crate::kernels::cuda::CudaContext) -> Result<Self, EngError> {
        Self::new_with_ledger(ctx, None)
    }

    pub(crate) fn new_with_ledger(
        ctx: &crate::kernels::cuda::CudaContext,
        ledger: Option<(
            &std::sync::Arc<crate::family::mem::resource_ledger::ResourceLedger>,
            crate::family::mem::resource_ledger::ResourceOwnerId,
        )>,
    ) -> Result<Self, EngError> {
        use crate::family::mem::resource_ledger::{LedgerReservation, ResourceCategory};
        let stream = ctx.stream()?;
        let nf_bytes = u64::try_from(F32)
            .map_err(|_| EngError::BadRequest("step mamba: flag byte size overflow".into()))?;
        let reservation =
            try_reserve_mamba_device(ledger, ResourceCategory::ExecutionWorkspace, nf_bytes)?;
        let nonfinite = ctx.allocate(F32)?;
        Ok(Self {
            stream,
            small_weights: std::collections::HashMap::new(),
            conv_state: None,
            ssm_state: None,
            proj: None,
            conv_out: None,
            scan: None,
            normed: None,
            norm_in: None,
            out_pack: None,
            nonfinite: TrackedDeviceBuf {
                buf: nonfinite,
                bytes: nf_bytes,
                ledger_hold: reservation.map(LedgerReservation::commit),
            },
            ledger: ledger.map(|(l, o)| (std::sync::Arc::clone(l), o)),
            proj_host_bytes: Vec::new(),
            norm_host_bytes: Vec::new(),
            out_pack_host_bytes: Vec::new(),
        })
    }

    /// Binds this runner to `ledger` under `owner` and adopts existing weights and scratch.
    pub(crate) fn bind_resource_ledger(
        &mut self,
        ledger: &std::sync::Arc<crate::family::mem::resource_ledger::ResourceLedger>,
        owner: crate::family::mem::resource_ledger::ResourceOwnerId,
    ) {
        use crate::family::mem::resource_ledger::ResourceCategory;
        if let Some((existing, existing_owner)) = &self.ledger {
            assert!(
                std::sync::Arc::ptr_eq(existing, ledger) && *existing_owner == owner,
                "F32MambaDeviceStep already bound to a different ResourceLedger or owner"
            );
            return;
        }
        self.ledger = Some((std::sync::Arc::clone(ledger), owner));
        adopt_mamba_hold(
            ledger,
            owner,
            ResourceCategory::ExecutionWorkspace,
            self.nonfinite.bytes,
            &mut self.nonfinite.ledger_hold,
        );
        for slot in [
            &mut self.conv_state,
            &mut self.ssm_state,
            &mut self.proj,
            &mut self.conv_out,
            &mut self.scan,
            &mut self.normed,
            &mut self.norm_in,
            &mut self.out_pack,
        ] {
            if let Some(tracked) = slot.as_mut() {
                adopt_mamba_hold(
                    ledger,
                    owner,
                    ResourceCategory::ExecutionWorkspace,
                    tracked.bytes,
                    &mut tracked.ledger_hold,
                );
            }
        }
        for weights in self.small_weights.values_mut() {
            adopt_mamba_hold(
                ledger,
                owner,
                ResourceCategory::DenseWeights,
                weights.bytes,
                &mut weights.ledger_hold,
            );
        }
    }

    /// Uploads small F32 weights once per `layer_key`.
    ///
    /// Callers must not share one `F32MambaDeviceStep` across distinct models whose `layer_key`
    /// strings collide.
    pub(crate) fn ensure_weights(
        &mut self,
        ctx: &crate::kernels::cuda::CudaContext,
        layer_key: &str,
        dims: MambaDims,
        w: F32MambaWeights<'_>,
    ) -> Result<(), EngError> {
        dims.validate()?;
        let ring_b = dims.ring_floats().checked_mul(F32).ok_or_else(|| {
            EngError::BadRequest("step mamba: conv weight byte size overflow".into())
        })?;
        let conv_b = dims.conv_dim().checked_mul(F32).ok_or_else(|| {
            EngError::BadRequest("step mamba: conv bias byte size overflow".into())
        })?;
        let head_b = dims
            .num_heads
            .checked_mul(F32)
            .ok_or_else(|| EngError::BadRequest("step mamba: head byte size overflow".into()))?;
        let inner_b = dims
            .inner_size()
            .checked_mul(F32)
            .ok_or_else(|| EngError::BadRequest("step mamba: norm byte size overflow".into()))?;
        if w.conv_weight.len() != ring_b
            || w.conv_bias.len() != conv_b
            || w.dt_bias.len() != head_b
            || w.a_log.len() != head_b
            || w.d.len() != head_b
            || w.norm.len() != inner_b
        {
            return Err(EngError::BadRequest(format!(
                "step mamba: weight byte length mismatch for {layer_key}"
            )));
        }
        if let Some(entry) = self.small_weights.get(layer_key) {
            if entry.dims != dims {
                return Err(EngError::BadRequest(format!(
                    "step mamba: layer {layer_key} geometry changed"
                )));
            }
            return Ok(());
        }
        let head_total = head_b
            .checked_mul(3)
            .ok_or_else(|| EngError::BadRequest("step mamba: weight byte size overflow".into()))?;
        let total_usize = ring_b
            .checked_add(conv_b)
            .and_then(|n| n.checked_add(head_total))
            .and_then(|n| n.checked_add(inner_b))
            .ok_or_else(|| EngError::BadRequest("step mamba: weight byte size overflow".into()))?;
        let total_bytes = u64::try_from(total_usize)
            .map_err(|_| EngError::BadRequest("step mamba: weight byte size overflow".into()))?;
        let reservation = try_reserve_mamba_device(
            self.ledger.as_ref().map(|(l, o)| (l, *o)),
            crate::family::mem::resource_ledger::ResourceCategory::DenseWeights,
            total_bytes,
        )?;
        self.small_weights.insert(
            layer_key.to_owned(),
            SmallMambaWeights {
                dims,
                conv_weight: ctx.upload(w.conv_weight)?,
                conv_bias: ctx.upload(w.conv_bias)?,
                dt_bias: ctx.upload(w.dt_bias)?,
                a_log: ctx.upload(w.a_log)?,
                d: ctx.upload(w.d)?,
                norm: ctx.upload(w.norm)?,
                bytes: total_bytes,
                ledger_hold: reservation
                    .map(crate::family::mem::resource_ledger::LedgerReservation::commit),
            },
        );
        Ok(())
    }

    pub(crate) fn clear_nonfinite(&self) -> Result<(), EngError> {
        self.nonfinite.buf.zero_at(&self.stream, 0, F32)
    }

    /// Launch-only Mamba-2 decode step over device-resident buffers (zero host transfers).
    #[allow(
        clippy::too_many_arguments,
        reason = "mirrors Mamba-2 state and scratch device ranges"
    )]
    pub(crate) fn launch_step_on(
        &self,
        ctx: &crate::kernels::cuda::CudaContext,
        layer_key: &str,
        dims: MambaDims,
        conv_state: DeviceRange<'_>,
        ssm_state: DeviceRange<'_>,
        proj_row: DeviceRange<'_>,
        conv_out: DeviceRange<'_>,
        scan: DeviceRange<'_>,
        normed: DeviceRange<'_>,
    ) -> Result<(), EngError> {
        let weights = self.small_weights.get(layer_key).ok_or_else(|| {
            EngError::BadRequest(format!("step mamba: weights not uploaded for {layer_key}"))
        })?;
        launch_step_with(
            ctx,
            &self.stream,
            weights,
            &self.nonfinite.buf,
            layer_key,
            dims,
            conv_state,
            ssm_state,
            proj_row,
            conv_out,
            scan,
            normed,
        )
    }

    /// Allocates one device-resident `(conv, ssm)` state pair matching `dims`.
    pub(crate) fn alloc_device_layer(
        &self,
        ctx: &crate::kernels::cuda::CudaContext,
        dims: MambaDims,
    ) -> Result<F32MambaDeviceLayer, EngError> {
        dims.validate()?;
        let conv_bytes = dims.ring_floats().checked_mul(F32).ok_or_else(|| {
            EngError::BadRequest("step mamba: conv state byte size overflow".into())
        })?;
        let ssm_bytes = dims.record_floats().checked_mul(F32).ok_or_else(|| {
            EngError::BadRequest("step mamba: ssm state byte size overflow".into())
        })?;
        Ok(F32MambaDeviceLayer {
            conv: ctx.allocate(conv_bytes)?,
            ssm: ctx.allocate(ssm_bytes)?,
            conv_bytes,
            ssm_bytes,
        })
    }

    /// Uploads host F32 state slices into `mirror.active`.
    ///
    /// Precondition: `rings` and `records` must reside in pageable host memory so
    /// `write_at_enqueue` consumes each slice before returning.
    pub(crate) fn upload_mirror(
        &self,
        mirror: &mut F32MambaMirror,
        rings: &[&[u8]],
        records: &[&[u8]],
    ) -> Result<(), EngError> {
        if rings.len() != mirror.active.len() || records.len() != mirror.active.len() {
            return Err(EngError::BadRequest(
                "step mamba: mirror upload layer count mismatch".into(),
            ));
        }
        for ((layer, ring), rec) in mirror.active.iter().zip(rings).zip(records) {
            if ring.len() != layer.conv_bytes || rec.len() != layer.ssm_bytes {
                return Err(EngError::BadRequest(
                    "step mamba: mirror upload byte length mismatch".into(),
                ));
            }
        }
        // Invalidate before enqueueing so a mid-upload error never leaves `device_valid` true.
        mirror.invalidate();
        for ((layer, ring), rec) in mirror.active.iter().zip(rings).zip(records) {
            layer.conv.write_at_enqueue(&self.stream, 0, ring)?;
            layer.ssm.write_at_enqueue(&self.stream, 0, rec)?;
        }
        mirror.device_valid = true;
        Ok(())
    }

    /// Copies `mirror.active` to the host as F32 bytes and rejects non-finite values.
    pub(crate) fn download_mirror(
        &self,
        mirror: &F32MambaMirror,
    ) -> Result<F32MambaHostPair, EngError> {
        if !mirror.device_valid {
            return Err(EngError::BadRequest(
                "step mamba: cannot read an invalid device mirror".into(),
            ));
        }
        let mut rings = Vec::with_capacity(mirror.active.len());
        let mut records = Vec::with_capacity(mirror.active.len());
        for layer in &mirror.active {
            let mut conv = vec![0u8; layer.conv_bytes];
            let mut ssm = vec![0u8; layer.ssm_bytes];
            layer.conv.read_at(&self.stream, 0, &mut conv)?;
            layer.ssm.read_at(&self.stream, 0, &mut ssm)?;
            check_f32_bytes_finite(&conv, "conv state")?;
            check_f32_bytes_finite(&ssm, "ssm state")?;
            rings.push(conv);
            records.push(ssm);
        }
        Ok((rings, records))
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "shared launch helper executes one validated step on caller-owned state buffers"
    )]
    fn run_step_on_buffers(
        &mut self,
        ctx: &crate::kernels::cuda::CudaContext,
        layer_key: &str,
        dims: MambaDims,
        weights: F32MambaWeights<'_>,
        proj_row: &[f32],
        conv_buf: &DeviceBuffer,
        ssm_buf: &DeviceBuffer,
        conv_b: usize,
        ssm_b: usize,
    ) -> Result<Vec<f32>, EngError> {
        let inner = dims.inner_size();
        let conv_dim = dims.conv_dim();
        let proj_dim = dims.proj_dim();
        let proj_b = proj_dim.checked_mul(F32).ok_or_else(|| {
            EngError::BadRequest("step mamba: proj row byte size overflow".into())
        })?;
        let inner_b = inner.checked_mul(F32).ok_or_else(|| {
            EngError::BadRequest("step mamba: inner vector byte size overflow".into())
        })?;
        let conv_out_b = conv_dim.checked_mul(F32).ok_or_else(|| {
            EngError::BadRequest("step mamba: conv output byte size overflow".into())
        })?;
        if proj_row.len() != proj_dim {
            return Err(EngError::BadRequest(format!(
                "step mamba: projection length mismatch for {layer_key}"
            )));
        }
        if proj_row.iter().any(|v| !v.is_finite()) {
            return Err(EngError::BadRequest(
                "step mamba: input projection is not finite".into(),
            ));
        }
        self.ensure_weights(ctx, layer_key, dims, weights)?;
        self.proj_host_bytes.clear();
        self.proj_host_bytes.reserve(proj_b);
        for v in proj_row {
            self.proj_host_bytes.extend_from_slice(&v.to_le_bytes());
        }
        let ledger_ref = self.ledger.as_ref().map(|(l, o)| (l, *o));
        let _ = ensure_dev_buf(&mut self.proj, ctx, proj_b, ledger_ref)?;
        let _ = ensure_dev_buf(&mut self.conv_out, ctx, conv_out_b, ledger_ref)?;
        let _ = ensure_dev_buf(&mut self.scan, ctx, inner_b, ledger_ref)?;
        let _ = ensure_dev_buf(&mut self.normed, ctx, inner_b, ledger_ref)?;
        let proj_buf = &self.proj.as_ref().expect("proj allocated").buf;
        let conv_out_buf = &self.conv_out.as_ref().expect("conv_out allocated").buf;
        let scan_buf = &self.scan.as_ref().expect("scan allocated").buf;
        let normed_buf = &self.normed.as_ref().expect("normed allocated").buf;
        let dev_weights = self.small_weights.get(layer_key).ok_or_else(|| {
            EngError::BadRequest(format!("step mamba: weights not uploaded for {layer_key}"))
        })?;
        proj_buf.write_at_enqueue(&self.stream, 0, &self.proj_host_bytes)?;
        self.clear_nonfinite()?;
        launch_step_with(
            ctx,
            &self.stream,
            dev_weights,
            &self.nonfinite.buf,
            layer_key,
            dims,
            conv_buf.range(0, conv_b)?,
            ssm_buf.range(0, ssm_b)?,
            proj_buf.range(0, proj_b)?,
            conv_out_buf.range(0, conv_out_b)?,
            scan_buf.range(0, inner_b)?,
            normed_buf.range(0, inner_b)?,
        )?;
        let mut nf_bytes = [0u8; F32];
        self.nonfinite.buf.read_at(&self.stream, 0, &mut nf_bytes)?;
        if u32::from_ne_bytes(nf_bytes) != 0 {
            return Err(EngError::BadRequest(
                "step mamba: non-finite value produced on device".into(),
            ));
        }
        let mut normed_bytes = vec![0u8; inner_b];
        normed_buf.read_at(&self.stream, 0, &mut normed_bytes)?;
        check_f32_bytes_finite(&normed_bytes, "normed output")?;
        Ok(normed_bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .collect())
    }

    /// Runs `in_proj`, Mamba-2 conv1d/SSM/norm, and `out_proj` on one stream with one sync.
    ///
    /// Copies `mirror.active[slot]` into `mirror.next[slot]` on the first touch of the step.
    /// Call [`F32MambaMirror::abort`] on error after staging.
    #[allow(
        clippy::too_many_arguments,
        reason = "forwards mirror slot, weights, resident projections, and input slice"
    )]
    pub(crate) fn step_mirror_chained(
        &mut self,
        ctx: &crate::kernels::cuda::CudaContext,
        mirror: &mut F32MambaMirror,
        slot: usize,
        layer_key: &str,
        dims: MambaDims,
        weights: F32MambaWeights<'_>,
        in_proj: F32MambaLinear<'_>,
        out_proj: F32MambaLinear<'_>,
        norm_row: &[f32],
    ) -> Result<Vec<f32>, EngError> {
        dims.validate()?;
        let inner = dims.inner_size();
        let conv_dim = dims.conv_dim();
        let proj_dim = dims.proj_dim();
        let hidden = norm_row.len();
        if !mirror.device_valid || slot >= mirror.active.len() || mirror.dims[slot] != dims {
            return Err(EngError::BadRequest(format!(
                "step mamba: device mirror not ready for {layer_key} slot {slot}"
            )));
        }
        if hidden == 0
            || in_proj.shape != [proj_dim, hidden]
            || out_proj.shape != [hidden, inner]
            || norm_row.iter().any(|v| !v.is_finite())
        {
            return Err(EngError::BadRequest(format!(
                "step mamba: invalid chained input or projection shape for {layer_key}"
            )));
        }
        validate_linear(in_proj, layer_key, "in_proj")?;
        validate_linear(out_proj, layer_key, "out_proj")?;
        let hidden_b = hidden.checked_mul(F32).ok_or_else(|| {
            EngError::BadRequest("step mamba: hidden vector byte size overflow".into())
        })?;
        let pack_b = hidden_b.checked_add(3 * F32).ok_or_else(|| {
            EngError::BadRequest("step mamba: chained output pack size overflow".into())
        })?;
        let proj_b = proj_dim.checked_mul(F32).ok_or_else(|| {
            EngError::BadRequest("step mamba: proj row byte size overflow".into())
        })?;
        let inner_b = inner.checked_mul(F32).ok_or_else(|| {
            EngError::BadRequest("step mamba: inner vector byte size overflow".into())
        })?;
        let conv_out_b = conv_dim.checked_mul(F32).ok_or_else(|| {
            EngError::BadRequest("step mamba: conv output byte size overflow".into())
        })?;
        self.ensure_weights(ctx, layer_key, dims, weights)?;
        if !mirror.staged[slot] {
            let src = &mirror.active[slot];
            let dst = &mirror.next[slot];
            ctx.copy_device_nonoverlapping(
                &self.stream,
                src.conv.range(0, src.conv_bytes)?,
                dst.conv.range(0, dst.conv_bytes)?,
            )?;
            ctx.copy_device_nonoverlapping(
                &self.stream,
                src.ssm.range(0, src.ssm_bytes)?,
                dst.ssm.range(0, dst.ssm_bytes)?,
            )?;
            mirror.staged[slot] = true;
        }
        self.norm_host_bytes.clear();
        self.norm_host_bytes.reserve(hidden_b);
        for v in norm_row {
            self.norm_host_bytes.extend_from_slice(&v.to_le_bytes());
        }
        let ledger_ref = self.ledger.as_ref().map(|(l, o)| (l, *o));
        let _ = ensure_dev_buf(&mut self.norm_in, ctx, hidden_b, ledger_ref)?;
        let _ = ensure_dev_buf(&mut self.proj, ctx, proj_b, ledger_ref)?;
        let _ = ensure_dev_buf(&mut self.conv_out, ctx, conv_out_b, ledger_ref)?;
        let _ = ensure_dev_buf(&mut self.scan, ctx, inner_b, ledger_ref)?;
        let _ = ensure_dev_buf(&mut self.normed, ctx, inner_b, ledger_ref)?;
        let _ = ensure_dev_buf(&mut self.out_pack, ctx, pack_b, ledger_ref)?;
        let norm_in_buf = &self.norm_in.as_ref().expect("norm_in allocated").buf;
        let proj_buf = &self.proj.as_ref().expect("proj allocated").buf;
        let conv_out_buf = &self.conv_out.as_ref().expect("conv_out allocated").buf;
        let scan_buf = &self.scan.as_ref().expect("scan allocated").buf;
        let normed_buf = &self.normed.as_ref().expect("normed allocated").buf;
        let pack_buf = &self.out_pack.as_ref().expect("out_pack allocated").buf;
        let dev_weights = self.small_weights.get(layer_key).ok_or_else(|| {
            EngError::BadRequest(format!("step mamba: weights not uploaded for {layer_key}"))
        })?;
        let target = &mirror.next[slot];
        norm_in_buf.write_at_enqueue(&self.stream, 0, &self.norm_host_bytes)?;
        launch_linear(
            ctx,
            &self.stream,
            in_proj,
            norm_in_buf.range(0, hidden_b)?,
            proj_buf.range(0, proj_b)?,
            pack_buf.range(hidden_b, F32)?,
        )?;
        let step_nf = pack_buf.range(hidden_b + 2 * F32, F32)?;
        pack_buf.zero_at(&self.stream, hidden_b + 2 * F32, F32)?;
        launch_step_with_flag(
            ctx,
            &self.stream,
            dev_weights,
            step_nf,
            layer_key,
            dims,
            target.conv.range(0, target.conv_bytes)?,
            target.ssm.range(0, target.ssm_bytes)?,
            proj_buf.range(0, proj_b)?,
            conv_out_buf.range(0, conv_out_b)?,
            scan_buf.range(0, inner_b)?,
            normed_buf.range(0, inner_b)?,
        )?;
        launch_linear(
            ctx,
            &self.stream,
            out_proj,
            normed_buf.range(0, inner_b)?,
            pack_buf.range(0, hidden_b)?,
            pack_buf.range(hidden_b + F32, F32)?,
        )?;
        // One blocking read drains the stream and transfers output plus all three flag words.
        self.out_pack_host_bytes.resize(pack_b, 0);
        pack_buf.read_at(&self.stream, 0, &mut self.out_pack_host_bytes)?;
        let flags = &self.out_pack_host_bytes[hidden_b..pack_b];
        let in_nf = u32::from_ne_bytes(flags[0..F32].try_into().expect("in flag"));
        let out_nf = u32::from_ne_bytes(flags[F32..2 * F32].try_into().expect("out flag"));
        let step_nf_val =
            u32::from_ne_bytes(flags[2 * F32..3 * F32].try_into().expect("step flag"));
        if in_nf != 0 || out_nf != 0 || step_nf_val != 0 {
            return Err(EngError::BadRequest(
                "step mamba: non-finite value produced on chained device path".into(),
            ));
        }
        let out_bytes = &self.out_pack_host_bytes[..hidden_b];
        check_f32_bytes_finite(out_bytes, "chained output")?;
        Ok(out_bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .collect())
    }

    /// Runs one F32 Mamba-2 decode step against `mirror.next[slot]` with no host state transfers.
    /// Copies `mirror.active[slot]` into `mirror.next[slot]` on the first touch of the step.
    /// [`F32MambaMirror::abort`] restores the prior state atomically.
    #[allow(
        clippy::too_many_arguments,
        reason = "forwards mirror slot, layer key, geometry, weights, and projection slice"
    )]
    pub(crate) fn step_mirror(
        &mut self,
        ctx: &crate::kernels::cuda::CudaContext,
        mirror: &mut F32MambaMirror,
        slot: usize,
        layer_key: &str,
        dims: MambaDims,
        weights: F32MambaWeights<'_>,
        proj_row: &[f32],
    ) -> Result<Vec<f32>, EngError> {
        dims.validate()?;
        if !mirror.device_valid || slot >= mirror.active.len() || mirror.dims[slot] != dims {
            return Err(EngError::BadRequest(format!(
                "step mamba: device mirror not ready for {layer_key} slot {slot}"
            )));
        }
        if proj_row.len() != dims.proj_dim() || proj_row.iter().any(|v| !v.is_finite()) {
            return Err(EngError::BadRequest(format!(
                "step mamba: invalid projection input for {layer_key}"
            )));
        }
        if !mirror.staged[slot] {
            let src = &mirror.active[slot];
            let dst = &mirror.next[slot];
            ctx.copy_device_nonoverlapping(
                &self.stream,
                src.conv.range(0, src.conv_bytes)?,
                dst.conv.range(0, dst.conv_bytes)?,
            )?;
            ctx.copy_device_nonoverlapping(
                &self.stream,
                src.ssm.range(0, src.ssm_bytes)?,
                dst.ssm.range(0, dst.ssm_bytes)?,
            )?;
            mirror.staged[slot] = true;
        }
        let target = &mirror.next[slot];
        self.run_step_on_buffers(
            ctx,
            layer_key,
            dims,
            weights,
            proj_row,
            &target.conv,
            &target.ssm,
            target.conv_bytes,
            target.ssm_bytes,
        )
    }

    /// Runs one F32 Mamba-2 decode step for host-backed state tensors, returning
    /// `(normed_f32, next_conv_le_bytes, next_ssm_le_bytes)`.
    ///
    /// Precondition: `conv_state_bytes` and `ssm_state_bytes` must reside in pageable host memory
    /// so `write_at_enqueue` consumes the source before returning.
    #[allow(
        clippy::too_many_arguments,
        reason = "forwards layer key, geometry, weights, projection, and host state slices"
    )]
    pub(crate) fn step_roundtrip(
        &mut self,
        ctx: &crate::kernels::cuda::CudaContext,
        layer_key: &str,
        dims: MambaDims,
        weights: F32MambaWeights<'_>,
        proj_row: &[f32],
        conv_state_bytes: &[u8],
        ssm_state_bytes: &[u8],
    ) -> Result<F32MambaStepOut, EngError> {
        dims.validate()?;
        let conv_b = dims.ring_floats().checked_mul(F32).ok_or_else(|| {
            EngError::BadRequest("step mamba: conv state byte size overflow".into())
        })?;
        let ssm_b = dims.record_floats().checked_mul(F32).ok_or_else(|| {
            EngError::BadRequest("step mamba: ssm state byte size overflow".into())
        })?;
        if conv_state_bytes.len() != conv_b || ssm_state_bytes.len() != ssm_b {
            return Err(EngError::BadRequest(format!(
                "step mamba: input length mismatch for {layer_key}"
            )));
        }
        let ledger_ref = self.ledger.as_ref().map(|(l, o)| (l, *o));
        let _ = ensure_dev_buf(&mut self.conv_state, ctx, conv_b, ledger_ref)?;
        let _ = ensure_dev_buf(&mut self.ssm_state, ctx, ssm_b, ledger_ref)?;
        let conv_buf = self.conv_state.take().expect("conv allocated");
        let ssm_buf = self.ssm_state.take().expect("ssm allocated");
        let res = (|| -> Result<F32MambaStepOut, EngError> {
            conv_buf
                .buf
                .write_at_enqueue(&self.stream, 0, conv_state_bytes)?;
            ssm_buf
                .buf
                .write_at_enqueue(&self.stream, 0, ssm_state_bytes)?;
            let normed = self.run_step_on_buffers(
                ctx,
                layer_key,
                dims,
                weights,
                proj_row,
                &conv_buf.buf,
                &ssm_buf.buf,
                conv_b,
                ssm_b,
            )?;
            let mut next_conv = vec![0u8; conv_b];
            let mut next_ssm = vec![0u8; ssm_b];
            conv_buf.buf.read_at(&self.stream, 0, &mut next_conv)?;
            ssm_buf.buf.read_at(&self.stream, 0, &mut next_ssm)?;
            check_f32_bytes_finite(&next_conv, "next conv state")?;
            check_f32_bytes_finite(&next_ssm, "next ssm state")?;
            Ok((normed, next_conv, next_ssm))
        })();
        self.conv_state = Some(conv_buf);
        self.ssm_state = Some(ssm_buf);
        res
    }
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

    #[test]
    fn mamba_dims_mirror_bytes_matches_nemotron35_geometry() {
        let d = MambaDims {
            num_heads: 128,
            head_dim: 64,
            state_size: 128,
            n_groups: 8,
            conv_kernel: 4,
            eps: 1e-5,
            time_step_min: 0.001,
        };
        d.validate().expect("valid Nemotron-3.5 geometry");
        let per_layer = d.mirror_bytes().expect("checked mirror bytes");
        assert_eq!(per_layer, 8_716_288);
        assert_eq!(per_layer.checked_mul(23), Some(200_474_624));
    }

    #[test]
    fn mamba_dims_validate_rejects_arithmetic_overflow() {
        let base = MambaDims {
            num_heads: 1,
            head_dim: 1,
            state_size: 1,
            n_groups: 1,
            conv_kernel: 1,
            eps: 1e-5,
            time_step_min: 0.001,
        };
        let cases = [
            // inner_size overflow
            MambaDims {
                num_heads: usize::MAX,
                head_dim: 2,
                ..base
            },
            // 2 * grouped_state overflow
            MambaDims {
                state_size: usize::MAX,
                ..base
            },
            // ring_floats overflow (conv_dim = 3)
            MambaDims {
                conv_kernel: usize::MAX / 2,
                ..base
            },
            // conv_bytes = ring_floats * 4 overflow (conv_dim = 3)
            MambaDims {
                conv_kernel: (usize::MAX / 12) + 1,
                ..base
            },
            // ssm_bytes = record_floats * 4 overflow (inner = 8)
            MambaDims {
                num_heads: 2,
                head_dim: 4,
                state_size: (usize::MAX / 32) + 1,
                ..base
            },
            // grouped = n_groups * state_size overflow
            MambaDims {
                num_heads: 2,
                n_groups: 2,
                state_size: (usize::MAX / 2) + 1,
                ..base
            },
            // conv_dim = inner + two_grouped overflow
            MambaDims {
                head_dim: 2,
                state_size: usize::MAX / 2,
                ..base
            },
            // proj_dim = inner + conv_dim + num_heads overflow
            MambaDims {
                state_size: usize::MAX / 2,
                ..base
            },
            // layer_bytes = conv_bytes + ssm_bytes overflow
            MambaDims {
                state_size: (usize::MAX / 8) - 1,
                ..base
            },
            // mirror_bytes = layer_bytes * 2 overflow
            MambaDims {
                state_size: (usize::MAX / 12) - 1,
                ..base
            },
        ];
        for dims in cases {
            assert!(
                matches!(dims.validate(), Err(crate::EngError::BadRequest(_))),
                "expected overflow rejection for {dims:?}"
            );
            assert!(matches!(
                dims.mirror_bytes(),
                Err(crate::EngError::BadRequest(_))
            ));
        }
    }

    #[cfg(all(feature = "native-cuda", target_os = "linux"))]
    fn det_f32(len: usize, seed: u64, scale: f32) -> Vec<f32> {
        let mut s = seed;
        (0..len)
            .map(|_| {
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
                let v = ((s >> 33) as f32) / (u32::MAX as f32 / 2.0) - 0.5;
                v * scale
            })
            .collect()
    }

    #[cfg(all(feature = "native-cuda", target_os = "linux"))]
    fn f32_le(vals: &[f32]) -> Vec<u8> {
        vals.iter().flat_map(|v| v.to_le_bytes()).collect()
    }

    #[cfg(all(feature = "native-cuda", target_os = "linux"))]
    fn bytes_to_f32(bytes: &[u8]) -> Vec<f32> {
        bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .collect()
    }

    #[cfg(all(feature = "native-cuda", target_os = "linux"))]
    #[allow(clippy::too_many_arguments)]
    fn cpu_mamba_step_ref(
        dims: MambaDims,
        proj: &[f32],
        conv_w: &[f32],
        conv_b: &[f32],
        dt_b: &[f32],
        a_log: &[f32],
        d_skip: &[f32],
        norm_w: &[f32],
        conv_state: &mut [f32],
        ssm_state: &mut [f32],
    ) -> Vec<f32> {
        let silu = |x: f32| {
            if x >= 0.0 {
                x / (1.0 + (-x).exp())
            } else {
                let e = x.exp();
                x * (e / (1.0 + e))
            }
        };
        let inner = dims.inner_size();
        let grouped = dims.grouped_state();
        let conv_dim = dims.conv_dim();
        let (gate, rest) = proj.split_at(inner);
        let (xbc, dt) = rest.split_at(conv_dim);
        let mut conv_out = vec![0.0f32; conv_dim];
        for (ch, st) in conv_state.chunks_exact_mut(dims.conv_kernel).enumerate() {
            st.rotate_left(1);
            st[dims.conv_kernel - 1] = xbc[ch];
            let w = &conv_w[ch * dims.conv_kernel..(ch + 1) * dims.conv_kernel];
            let acc: f32 = st.iter().zip(w).map(|(s, wt)| s * wt).sum::<f32>() + conv_b[ch];
            conv_out[ch] = silu(acc);
        }
        let (x, bc) = conv_out.split_at(inner);
        let (b, c) = bc.split_at(grouped);
        let mut scan = vec![0.0f32; inner];
        let heads_per_group = dims.num_heads / dims.n_groups;
        for h in 0..dims.num_heads {
            let raw = dt[h] + dt_b[h];
            let sp = if raw > 20.0 { raw } else { raw.exp().ln_1p() };
            let step = sp.max(dims.time_step_min);
            let decay = (step * (-a_log[h].exp())).exp();
            let grp = h / heads_per_group;
            for dim in 0..dims.head_dim {
                let i = h * dims.head_dim + dim;
                let mut y = 0.0f32;
                for n in 0..dims.state_size {
                    let s = &mut ssm_state[i * dims.state_size + n];
                    let go = grp * dims.state_size + n;
                    *s = *s * decay + (step * b[go]) * x[i];
                    y += *s * c[go];
                }
                scan[i] = (y + d_skip[h] * x[i]) * silu(gate[i]);
            }
        }
        let gs = inner / dims.n_groups;
        let mut out = Vec::with_capacity(inner);
        for (grp, wt) in scan.chunks_exact(gs).zip(norm_w.chunks_exact(gs)) {
            let var = grp.iter().map(|v| v * v).sum::<f32>() / gs as f32 + dims.eps;
            let inv = var.sqrt().recip();
            out.extend(grp.iter().zip(wt).map(|(v, w)| w * (v * inv)));
        }
        out
    }

    #[cfg(all(feature = "native-cuda", target_os = "linux"))]
    #[test]
    fn f32_mamba_device_step_matches_cpu_and_rejects_nonfinite() {
        if !crate::kernels::cuda::device_present(
            "f32_mamba_device_step_matches_cpu_and_rejects_nonfinite",
        ) {
            return;
        }
        let ctx = crate::kernels::cuda::CudaContext::new().expect("CUDA context");
        let mut runner = F32MambaDeviceStep::new(&ctx).unwrap();
        for (label, dims) in [
            (
                "tiny",
                MambaDims {
                    num_heads: 2,
                    head_dim: 4,
                    state_size: 1,
                    n_groups: 1,
                    conv_kernel: 2,
                    eps: 2.0,
                    time_step_min: 0.001,
                },
            ),
            (
                "nemotron35",
                MambaDims {
                    num_heads: 128,
                    head_dim: 64,
                    state_size: 128,
                    n_groups: 8,
                    conv_kernel: 4,
                    eps: 1e-5,
                    time_step_min: 0.001,
                },
            ),
        ] {
            let proj = det_f32(dims.proj_dim(), 1, 0.25);
            let conv_w = det_f32(dims.ring_floats(), 2, 0.25);
            let conv_b = det_f32(dims.conv_dim(), 3, 0.1);
            let dt_b = det_f32(dims.num_heads, 4, 0.5);
            let a_log = det_f32(dims.num_heads, 5, 0.5);
            let d_skip = det_f32(dims.num_heads, 6, 0.5);
            let norm_w = det_f32(dims.inner_size(), 7, 0.5);
            let mut ref_conv = det_f32(dims.ring_floats(), 8, 0.1);
            let mut ref_ssm = det_f32(dims.record_floats(), 9, 0.05);
            let cw_b = f32_le(&conv_w);
            let cb_b = f32_le(&conv_b);
            let dt_b_b = f32_le(&dt_b);
            let a_b = f32_le(&a_log);
            let d_b = f32_le(&d_skip);
            let n_b = f32_le(&norm_w);
            let init_conv = f32_le(&ref_conv);
            let init_ssm = f32_le(&ref_ssm);

            let (got_out, got_conv_b, got_ssm_b) = runner
                .step_roundtrip(
                    &ctx,
                    label,
                    dims,
                    F32MambaWeights {
                        conv_weight: &cw_b,
                        conv_bias: &cb_b,
                        dt_bias: &dt_b_b,
                        a_log: &a_b,
                        d: &d_b,
                        norm: &n_b,
                    },
                    &proj,
                    &init_conv,
                    &init_ssm,
                )
                .unwrap();
            let want_out = cpu_mamba_step_ref(
                dims,
                &proj,
                &conv_w,
                &conv_b,
                &dt_b,
                &a_log,
                &d_skip,
                &norm_w,
                &mut ref_conv,
                &mut ref_ssm,
            );
            let max_diff = |a: &[f32], b: &[f32]| -> f32 {
                a.iter()
                    .zip(b)
                    .map(|(x, y)| (x - y).abs())
                    .fold(0.0f32, f32::max)
            };
            let out_diff = max_diff(&got_out, &want_out);
            let conv_diff = max_diff(&bytes_to_f32(&got_conv_b), &ref_conv);
            let ssm_diff = max_diff(&bytes_to_f32(&got_ssm_b), &ref_ssm);
            assert!(out_diff < 1e-4, "{label} out_diff={out_diff}");
            assert!(conv_diff < 1e-5, "{label} conv_diff={conv_diff}");
            assert!(ssm_diff < 1e-5, "{label} ssm_diff={ssm_diff}");

            // Double-buffered mirror: abort preserves active; commit matches roundtrip.
            let mut mirror = F32MambaMirror::new(&ctx, &runner, &[dims]).unwrap();
            runner
                .upload_mirror(&mut mirror, &[init_conv.as_slice()], &[init_ssm.as_slice()])
                .unwrap();
            let fw = F32MambaWeights {
                conv_weight: &cw_b,
                conv_bias: &cb_b,
                dt_bias: &dt_b_b,
                a_log: &a_b,
                d: &d_b,
                norm: &n_b,
            };
            let _ = runner
                .step_mirror(&ctx, &mut mirror, 0, label, dims, fw, &proj)
                .unwrap();
            mirror.abort();
            let (ab_c, ab_s) = runner.download_mirror(&mirror).unwrap();
            assert_eq!(ab_c[0], init_conv, "{label} abort conv mutated");
            assert_eq!(ab_s[0], init_ssm, "{label} abort ssm mutated");
            assert!(!mirror.is_dirty(), "{label} abort marked dirty");
            let mir_out = runner
                .step_mirror(
                    &ctx,
                    &mut mirror,
                    0,
                    label,
                    dims,
                    F32MambaWeights {
                        conv_weight: &cw_b,
                        conv_bias: &cb_b,
                        dt_bias: &dt_b_b,
                        a_log: &a_b,
                        d: &d_b,
                        norm: &n_b,
                    },
                    &proj,
                )
                .unwrap();
            mirror.commit();
            assert!(mirror.is_dirty(), "{label} commit must mark dirty");
            let (cm_c, cm_s) = runner.download_mirror(&mirror).unwrap();
            assert_eq!(mir_out, got_out, "{label} mirror out != roundtrip");
            assert_eq!(cm_c[0], got_conv_b, "{label} mirror conv != roundtrip");
            assert_eq!(cm_s[0], got_ssm_b, "{label} mirror ssm != roundtrip");

            // Non-finite projection rejected before launch and without staging mirror.
            let mut bad_proj = proj.clone();
            bad_proj[0] = f32::NAN;
            mirror.invalidate();
            assert!(runner.download_mirror(&mirror).is_err());
            runner
                .upload_mirror(&mut mirror, &[init_conv.as_slice()], &[init_ssm.as_slice()])
                .unwrap();
            assert!(
                runner
                    .step_mirror(
                        &ctx,
                        &mut mirror,
                        0,
                        label,
                        dims,
                        F32MambaWeights {
                            conv_weight: &cw_b,
                            conv_bias: &cb_b,
                            dt_bias: &dt_b_b,
                            a_log: &a_b,
                            d: &d_b,
                            norm: &n_b,
                        },
                        &bad_proj,
                    )
                    .is_err()
            );
            assert!(!mirror.staged[0], "{label} bad proj must not stage");
            assert!(
                runner
                    .step_roundtrip(
                        &ctx,
                        label,
                        dims,
                        F32MambaWeights {
                            conv_weight: &cw_b,
                            conv_bias: &cb_b,
                            dt_bias: &dt_b_b,
                            a_log: &a_b,
                            d: &d_b,
                            norm: &n_b,
                        },
                        &bad_proj,
                        &init_conv,
                        &init_ssm,
                    )
                    .is_err()
            );
        }
    }

    #[cfg(all(feature = "native-cuda", target_os = "linux"))]
    #[test]
    #[ignore = "timing benchmark; run explicitly with --ignored --nocapture"]
    fn bench_f32_mamba_device_step_nemotron35_shape() {
        if !crate::kernels::cuda::device_present("bench_f32_mamba_device_step_nemotron35_shape") {
            return;
        }
        let ctx = crate::kernels::cuda::CudaContext::new().expect("CUDA context");
        let dims = MambaDims {
            num_heads: 128,
            head_dim: 64,
            state_size: 128,
            n_groups: 8,
            conv_kernel: 4,
            eps: 1e-5,
            time_step_min: 0.001,
        };
        let proj = det_f32(dims.proj_dim(), 1, 0.25);
        let conv_w = det_f32(dims.ring_floats(), 2, 0.25);
        let conv_b = det_f32(dims.conv_dim(), 3, 0.1);
        let dt_b = det_f32(dims.num_heads, 4, 0.5);
        let a_log = det_f32(dims.num_heads, 5, 0.5);
        let d_skip = det_f32(dims.num_heads, 6, 0.5);
        let norm_w = det_f32(dims.inner_size(), 7, 0.5);
        let mut ref_conv = det_f32(dims.ring_floats(), 8, 0.1);
        let mut ref_ssm = det_f32(dims.record_floats(), 9, 0.05);
        let cw_b = f32_le(&conv_w);
        let cb_b = f32_le(&conv_b);
        let dt_b_b = f32_le(&dt_b);
        let a_b = f32_le(&a_log);
        let d_b = f32_le(&d_skip);
        let n_b = f32_le(&norm_w);
        let init_conv = f32_le(&ref_conv);
        let init_ssm = f32_le(&ref_ssm);

        let mut runner = F32MambaDeviceStep::new(&ctx).unwrap();
        let weights = F32MambaWeights {
            conv_weight: &cw_b,
            conv_bias: &cb_b,
            dt_bias: &dt_b_b,
            a_log: &a_b,
            d: &d_b,
            norm: &n_b,
        };
        // Warmup.
        runner
            .step_roundtrip(&ctx, "bench", dims, weights, &proj, &init_conv, &init_ssm)
            .unwrap();

        let iters = 23u32;
        let t_cpu = std::time::Instant::now();
        for _ in 0..iters {
            let _ = cpu_mamba_step_ref(
                dims,
                &proj,
                &conv_w,
                &conv_b,
                &dt_b,
                &a_log,
                &d_skip,
                &norm_w,
                &mut ref_conv,
                &mut ref_ssm,
            );
        }
        let cpu_ms = t_cpu.elapsed().as_secs_f64() * 1e3;

        let t_rt = std::time::Instant::now();
        for _ in 0..iters {
            let _ = runner
                .step_roundtrip(
                    &ctx,
                    "bench",
                    dims,
                    F32MambaWeights {
                        conv_weight: &cw_b,
                        conv_bias: &cb_b,
                        dt_bias: &dt_b_b,
                        a_log: &a_b,
                        d: &d_b,
                        norm: &n_b,
                    },
                    &proj,
                    &init_conv,
                    &init_ssm,
                )
                .unwrap();
        }
        let rt_ms = t_rt.elapsed().as_secs_f64() * 1e3;

        let conv_b_len = dims.ring_floats() * F32;
        let ssm_b_len = dims.record_floats() * F32;
        let proj_b_len = dims.proj_dim() * F32;
        let conv_out_len = dims.conv_dim() * F32;
        let inner_len = dims.inner_size() * F32;
        let conv_dev = &runner.conv_state.as_ref().unwrap().buf;
        let ssm_dev = &runner.ssm_state.as_ref().unwrap().buf;
        let proj_dev = &runner.proj.as_ref().unwrap().buf;
        let conv_out_dev = &runner.conv_out.as_ref().unwrap().buf;
        let scan_dev = &runner.scan.as_ref().unwrap().buf;
        let normed_dev = &runner.normed.as_ref().unwrap().buf;
        let t_dev = std::time::Instant::now();
        runner.clear_nonfinite().unwrap();
        for _ in 0..iters {
            runner
                .launch_step_on(
                    &ctx,
                    "bench",
                    dims,
                    conv_dev.range(0, conv_b_len).unwrap(),
                    ssm_dev.range(0, ssm_b_len).unwrap(),
                    proj_dev.range(0, proj_b_len).unwrap(),
                    conv_out_dev.range(0, conv_out_len).unwrap(),
                    scan_dev.range(0, inner_len).unwrap(),
                    normed_dev.range(0, inner_len).unwrap(),
                )
                .unwrap();
        }
        runner.stream.synchronize().unwrap();
        let dev_ms = t_dev.elapsed().as_secs_f64() * 1e3;

        let mut mirror = F32MambaMirror::new(&ctx, &runner, &[dims]).unwrap();
        runner
            .upload_mirror(&mut mirror, &[init_conv.as_slice()], &[init_ssm.as_slice()])
            .unwrap();
        // Warmup mirror path.
        runner
            .step_mirror(
                &ctx,
                &mut mirror,
                0,
                "bench",
                dims,
                F32MambaWeights {
                    conv_weight: &cw_b,
                    conv_bias: &cb_b,
                    dt_bias: &dt_b_b,
                    a_log: &a_b,
                    d: &d_b,
                    norm: &n_b,
                },
                &proj,
            )
            .unwrap();
        mirror.commit();
        let t_mir = std::time::Instant::now();
        for _ in 0..iters {
            let _ = runner
                .step_mirror(
                    &ctx,
                    &mut mirror,
                    0,
                    "bench",
                    dims,
                    F32MambaWeights {
                        conv_weight: &cw_b,
                        conv_bias: &cb_b,
                        dt_bias: &dt_b_b,
                        a_log: &a_b,
                        d: &d_b,
                        norm: &n_b,
                    },
                    &proj,
                )
                .unwrap();
            mirror.commit();
        }
        let mir_ms = t_mir.elapsed().as_secs_f64() * 1e3;
        eprintln!(
            "nemotron35_mamba_23layers: cpu={cpu_ms:.3}ms roundtrip={rt_ms:.3}ms mirror={mir_ms:.3}ms device_resident={dev_ms:.3}ms"
        );
    }

    #[cfg(all(feature = "native-cuda", target_os = "linux"))]
    #[test]
    fn f32_mamba_chained_bf16_and_f8_match_host_and_reject_bad_calls() {
        if !crate::kernels::cuda::device_present(
            "f32_mamba_chained_bf16_and_f8_match_host_and_reject_bad_calls",
        ) {
            return;
        }
        let ctx = crate::kernels::cuda::CudaContext::new().expect("CUDA context");
        let dims = MambaDims {
            num_heads: 2,
            head_dim: 4,
            state_size: 4,
            n_groups: 1,
            conv_kernel: 4,
            eps: 1e-5,
            time_step_min: 0.001,
        };
        let hidden = 8usize;
        let proj_dim = dims.proj_dim();
        let inner = dims.inner_size();
        let norm_row = det_f32(hidden, 10, 0.3);
        let conv_w = det_f32(dims.ring_floats(), 11, 0.2);
        let conv_b = det_f32(dims.conv_dim(), 12, 0.1);
        let dt_b = det_f32(dims.num_heads, 13, 0.4);
        let a_log = det_f32(dims.num_heads, 14, 0.4);
        let d_skip = det_f32(dims.num_heads, 15, 0.4);
        let norm_w = det_f32(inner, 16, 0.5);
        let init_conv_f = det_f32(dims.ring_floats(), 17, 0.1);
        let init_ssm_f = det_f32(dims.record_floats(), 18, 0.05);
        let (cw_b, cb_b, dt_b_b, a_b, d_b, n_b) = (
            f32_le(&conv_w),
            f32_le(&conv_b),
            f32_le(&dt_b),
            f32_le(&a_log),
            f32_le(&d_skip),
            f32_le(&norm_w),
        );
        let (init_conv, init_ssm) = (f32_le(&init_conv_f), f32_le(&init_ssm_f));

        let bf16_pack = |vals: &[f32]| -> (Vec<u8>, Vec<f32>) {
            let mut bytes = Vec::with_capacity(vals.len() * 2);
            let mut decoded = Vec::with_capacity(vals.len());
            for v in vals {
                let b = (v.to_bits() >> 16) as u16;
                bytes.extend_from_slice(&b.to_le_bytes());
                decoded.push(f32::from_bits(u32::from(b) << 16));
            }
            (bytes, decoded)
        };
        let host_mv = |w: &[f32], rows: usize, cols: usize, x: &[f32]| -> Vec<f32> {
            (0..rows)
                .map(|r| {
                    let mut s = 0.0f32;
                    for c in 0..cols {
                        s += w[r * cols + c] * x[c];
                    }
                    s
                })
                .collect()
        };

        let (in_b, in_dec) = bf16_pack(&det_f32(proj_dim * hidden, 19, 0.2));
        let (out_b, out_dec) = bf16_pack(&det_f32(hidden * inner, 20, 0.2));
        let d_in_bf16 = ctx.upload(&in_b).unwrap();
        let d_out_bf16 = ctx.upload(&out_b).unwrap();
        let mut runner = F32MambaDeviceStep::new(&ctx).unwrap();
        let mut mirror = F32MambaMirror::new(&ctx, &runner, &[dims]).unwrap();
        runner
            .upload_mirror(&mut mirror, &[init_conv.as_slice()], &[init_ssm.as_slice()])
            .unwrap();
        let fw = F32MambaWeights {
            conv_weight: &cw_b,
            conv_bias: &cb_b,
            dt_bias: &dt_b_b,
            a_log: &a_b,
            d: &d_b,
            norm: &n_b,
        };
        let in_l = F32MambaLinear {
            codes: &d_in_bf16,
            shape: [proj_dim, hidden],
            scale: 1.0,
            is_bf16: true,
        };
        let out_l = F32MambaLinear {
            codes: &d_out_bf16,
            shape: [hidden, inner],
            scale: 1.0,
            is_bf16: true,
        };
        let mut ref_c = init_conv_f.clone();
        let mut ref_s = init_ssm_f.clone();
        let ref_proj = host_mv(&in_dec, proj_dim, hidden, &norm_row);
        let ref_normed = cpu_mamba_step_ref(
            dims, &ref_proj, &conv_w, &conv_b, &dt_b, &a_log, &d_skip, &norm_w, &mut ref_c,
            &mut ref_s,
        );
        let want_out = host_mv(&out_dec, hidden, inner, &ref_normed);

        // Overlap rejection on stream-launch helper must return host error without latching device.
        let tmp_flag = ctx.allocate(F32).unwrap();
        let tmp_x = ctx.allocate(hidden * F32).unwrap();
        let tmp_y = ctx.allocate(proj_dim * F32).unwrap();
        let stream = ctx.stream().unwrap();
        assert!(
            ctx.bf16_gemv_launch_on(
                &stream,
                &d_in_bf16,
                [proj_dim, hidden],
                tmp_x.range(0, hidden * F32).unwrap(),
                tmp_x.range(0, hidden * F32).unwrap(),
                tmp_flag.range(0, F32).unwrap(),
            )
            .is_err()
        );
        // NaN norm_row rejected before staging mirror.
        let mut bad_norm = norm_row.clone();
        bad_norm[0] = f32::NAN;
        assert!(
            runner
                .step_mirror_chained(
                    &ctx,
                    &mut mirror,
                    0,
                    "bf16",
                    dims,
                    fw,
                    F32MambaLinear {
                        codes: &d_in_bf16,
                        shape: [proj_dim, hidden],
                        scale: 1.0,
                        is_bf16: true,
                    },
                    F32MambaLinear {
                        codes: &d_out_bf16,
                        shape: [hidden, inner],
                        scale: 1.0,
                        is_bf16: true,
                    },
                    &bad_norm,
                )
                .is_err()
        );
        assert!(!mirror.staged[0]);

        let got = runner
            .step_mirror_chained(
                &ctx,
                &mut mirror,
                0,
                "bf16",
                dims,
                fw,
                in_l,
                out_l,
                &norm_row,
            )
            .unwrap();
        mirror.commit();
        let (gc, gs) = runner.download_mirror(&mirror).unwrap();
        let max_diff = |a: &[f32], b: &[f32]| -> f32 {
            a.iter()
                .zip(b)
                .map(|(x, y)| (x - y).abs())
                .fold(0.0f32, f32::max)
        };
        assert!(max_diff(&got, &want_out) < 1e-4);
        assert!(max_diff(&bytes_to_f32(&gc[0]), &ref_c) < 1e-5);
        assert!(max_diff(&bytes_to_f32(&gs[0]), &ref_s) < 1e-5);

        // F8_E4M3 chained parity (0x38 = 1.0, 0xb8 = -1.0, 0x30 = 0.5).
        let f8_in_codes: Vec<u8> = (0..proj_dim * hidden)
            .map(|i| [0x38u8, 0xb8, 0x30][i % 3])
            .collect();
        let f8_out_codes: Vec<u8> = (0..hidden * inner)
            .map(|i| [0x30u8, 0x38, 0xb8][i % 3])
            .collect();
        let f8_dec = |codes: &[u8], scale: f32| -> Vec<f32> {
            codes
                .iter()
                .map(|c| match c {
                    0x38 => scale,
                    0xb8 => -scale,
                    0x30 => 0.5 * scale,
                    _ => unreachable!(),
                })
                .collect()
        };
        let d_in_f8 = ctx.upload(&f8_in_codes).unwrap();
        let d_out_f8 = ctx.upload(&f8_out_codes).unwrap();
        assert!(
            ctx.f8_gemv_launch_on(
                &stream,
                &d_in_f8,
                0.25,
                [proj_dim, hidden],
                tmp_x.range(0, hidden * F32).unwrap(),
                tmp_y.range(0, proj_dim * F32).unwrap(),
                tmp_x.range(0, F32).unwrap(),
            )
            .is_err()
        );
        let mut f8_c = init_conv_f;
        let mut f8_s = init_ssm_f;
        let f8_proj = host_mv(&f8_dec(&f8_in_codes, 0.25), proj_dim, hidden, &norm_row);
        let f8_normed = cpu_mamba_step_ref(
            dims, &f8_proj, &conv_w, &conv_b, &dt_b, &a_log, &d_skip, &norm_w, &mut f8_c, &mut f8_s,
        );
        let f8_want = host_mv(&f8_dec(&f8_out_codes, 0.5), hidden, inner, &f8_normed);
        runner
            .upload_mirror(&mut mirror, &[init_conv.as_slice()], &[init_ssm.as_slice()])
            .unwrap();
        let f8_got = runner
            .step_mirror_chained(
                &ctx,
                &mut mirror,
                0,
                "f8",
                dims,
                F32MambaWeights {
                    conv_weight: &cw_b,
                    conv_bias: &cb_b,
                    dt_bias: &dt_b_b,
                    a_log: &a_b,
                    d: &d_b,
                    norm: &n_b,
                },
                F32MambaLinear {
                    codes: &d_in_f8,
                    shape: [proj_dim, hidden],
                    scale: 0.25,
                    is_bf16: false,
                },
                F32MambaLinear {
                    codes: &d_out_f8,
                    shape: [hidden, inner],
                    scale: 0.5,
                    is_bf16: false,
                },
                &norm_row,
            )
            .unwrap();
        assert!(max_diff(&f8_got, &f8_want) < 1e-4);
        // Abort keeps active unchanged; commit matches host F8 conv/ssm state.
        mirror.abort();
        let (ac, _) = runner.download_mirror(&mirror).unwrap();
        assert_eq!(ac[0], init_conv);
        let f8_got2 = runner
            .step_mirror_chained(
                &ctx,
                &mut mirror,
                0,
                "f8",
                dims,
                fw,
                F32MambaLinear {
                    codes: &d_in_f8,
                    shape: [proj_dim, hidden],
                    scale: 0.25,
                    is_bf16: false,
                },
                F32MambaLinear {
                    codes: &d_out_f8,
                    shape: [hidden, inner],
                    scale: 0.5,
                    is_bf16: false,
                },
                &norm_row,
            )
            .unwrap();
        mirror.commit();
        let (fc, fs) = runner.download_mirror(&mirror).unwrap();
        assert!(max_diff(&f8_got2, &f8_want) < 1e-4);
        assert!(max_diff(&bytes_to_f32(&fc[0]), &f8_c) < 1e-5);
        assert!(max_diff(&bytes_to_f32(&fs[0]), &f8_s) < 1e-5);

        // Device-side non-finite rejection on BF16 (0x7fc0) and F8 (0x7f) weights + bad scale.
        assert!(
            ctx.f8_gemv_launch_on(
                &stream,
                &d_in_f8,
                0.0,
                [proj_dim, hidden],
                tmp_x.range(0, hidden * F32).unwrap(),
                tmp_y.range(0, proj_dim * F32).unwrap(),
                tmp_flag.range(0, F32).unwrap(),
            )
            .is_err()
        );
        let mut nan_bf16 = in_b;
        nan_bf16[0] = 0xc0;
        nan_bf16[1] = 0x7f;
        let d_nan_bf16 = ctx.upload(&nan_bf16).unwrap();
        assert!(
            runner
                .step_mirror_chained(
                    &ctx,
                    &mut mirror,
                    0,
                    "bf16",
                    dims,
                    fw,
                    F32MambaLinear {
                        codes: &d_nan_bf16,
                        shape: [proj_dim, hidden],
                        scale: 1.0,
                        is_bf16: true,
                    },
                    out_l,
                    &norm_row,
                )
                .is_err()
        );
        mirror.abort();
        let mut nan_f8 = f8_out_codes;
        nan_f8[0] = 0x7f;
        let d_nan_f8 = ctx.upload(&nan_f8).unwrap();
        assert!(
            runner
                .step_mirror_chained(
                    &ctx,
                    &mut mirror,
                    0,
                    "f8",
                    dims,
                    fw,
                    F32MambaLinear {
                        codes: &d_in_f8,
                        shape: [proj_dim, hidden],
                        scale: 0.25,
                        is_bf16: false,
                    },
                    F32MambaLinear {
                        codes: &d_nan_f8,
                        shape: [hidden, inner],
                        scale: 0.5,
                        is_bf16: false,
                    },
                    &norm_row,
                )
                .is_err()
        );
        mirror.abort();
        // Verify rejected host/device errors never latched CUDA TERMINAL.
        ctx.ensure_usable().expect("CUDA context remains usable");
    }

    #[cfg(all(feature = "native-cuda", target_os = "linux"))]
    #[test]
    fn f32_mamba_mirror_ledger_reserves_refuses_adopts_and_releases() {
        use crate::family::mem::resource_ledger::{
            PhysicalMemoryDomain, ResourceCategory, ResourceLedger, ResourceOwnerKind,
        };
        if !crate::kernels::cuda::device_present(
            "f32_mamba_mirror_ledger_reserves_refuses_adopts_and_releases",
        ) {
            return;
        }
        let ctx = crate::kernels::cuda::CudaContext::new().expect("CUDA context");
        let runner = F32MambaDeviceStep::new(&ctx).expect("device step");
        let dims = [MambaDims {
            num_heads: 2,
            head_dim: 4,
            state_size: 4,
            n_groups: 1,
            conv_kernel: 4,
            eps: 1e-5,
            time_step_min: 0.001,
        }; 4];
        let total = dims[0].mirror_bytes().unwrap() * 4;
        let rec_bytes = |ledger: &ResourceLedger| {
            ledger
                .snapshot()
                .category(
                    PhysicalMemoryDomain::DiscreteDevice,
                    ResourceCategory::RecurrentState,
                )
                .backed_bytes
        };
        let dom_reserved = |ledger: &ResourceLedger| {
            ledger
                .snapshot()
                .domain(PhysicalMemoryDomain::DiscreteDevice)
                .outstanding_credits
        };

        // Pre-allocation reservation commits exact VRAM and releases on Drop.
        let ledger = std::sync::Arc::new(ResourceLedger::discrete(total * 2, 0));
        let owner = ledger.register_owner(ResourceOwnerKind::Engine, "f32_mamba_mirror_test");
        {
            let mirror =
                F32MambaMirror::new_with_ledger(&ctx, &runner, &dims, Some((&ledger, owner)))
                    .expect("mirror admitted within VRAM budget");
            assert_eq!(mirror.total_vram_bytes(), total);
            assert_eq!(rec_bytes(&ledger), total);
            assert_eq!(dom_reserved(&ledger), 0);
        }
        assert_eq!(rec_bytes(&ledger), 0);
        assert_eq!(dom_reserved(&ledger), 0);

        // Tight capacity refuses allocation cleanly with zero leaked credits.
        let tight = std::sync::Arc::new(ResourceLedger::discrete(total - 1, 0));
        let tight_owner = tight.register_owner(ResourceOwnerKind::Engine, "f32_mamba_mirror_test");
        assert!(matches!(
            F32MambaMirror::new_with_ledger(&ctx, &runner, &dims, Some((&tight, tight_owner))),
            Err(EngError::BadRequest(_))
        ));
        assert_eq!(rec_bytes(&tight), 0);
        assert_eq!(dom_reserved(&tight), 0);

        // Late binding adopts preallocated VRAM idempotently and releases on Drop.
        let late = std::sync::Arc::new(ResourceLedger::discrete(total * 2, 0));
        let late_owner = late.register_owner(ResourceOwnerKind::Engine, "f32_mamba_mirror_test");
        {
            let mut mirror = F32MambaMirror::new(&ctx, &runner, &dims).expect("unbound mirror");
            assert_eq!(rec_bytes(&late), 0);
            mirror.bind_resource_ledger(&late, late_owner);
            mirror.bind_resource_ledger(&late, late_owner);
            assert_eq!(rec_bytes(&late), total);
        }
        assert_eq!(rec_bytes(&late), 0);

        // Unified topology enforces accelerator_budget_bytes and tracks unified_accel_committed_bytes.
        let uma_ok = std::sync::Arc::new(ResourceLedger::unified(total * 4, Some(total)));
        let uma_owner = uma_ok.register_owner(ResourceOwnerKind::Engine, "f32_mamba_mirror_uma");
        {
            let _mirror =
                F32MambaMirror::new_with_ledger(&ctx, &runner, &dims, Some((&uma_ok, uma_owner)))
                    .expect("mirror admitted within unified accelerator budget");
            assert_eq!(uma_ok.snapshot().unified_accel_committed_bytes, total);
        }
        assert_eq!(uma_ok.snapshot().unified_accel_committed_bytes, 0);

        let uma_tight = std::sync::Arc::new(ResourceLedger::unified(total * 4, Some(total - 1)));
        let uma_tight_owner =
            uma_tight.register_owner(ResourceOwnerKind::Engine, "f32_mamba_mirror_uma");
        assert!(matches!(
            F32MambaMirror::new_with_ledger(
                &ctx,
                &runner,
                &dims,
                Some((&uma_tight, uma_tight_owner)),
            ),
            Err(EngError::BadRequest(_))
        ));
        assert_eq!(uma_tight.snapshot().unified_accel_committed_bytes, 0);
        ctx.ensure_usable().expect("CUDA context remains usable");
    }

    #[cfg(all(feature = "native-cuda", target_os = "linux"))]
    #[test]
    fn f32_mamba_device_step_ledger_reserves_adopts_grows_and_releases() {
        use crate::family::mem::resource_ledger::{
            PhysicalMemoryDomain, ResourceCategory, ResourceLedger, ResourceOwnerKind,
        };
        if !crate::kernels::cuda::device_present(
            "f32_mamba_device_step_ledger_reserves_adopts_grows_and_releases",
        ) {
            return;
        }
        let ctx = crate::kernels::cuda::CudaContext::new().expect("CUDA context");
        let dims_small = MambaDims {
            num_heads: 2,
            head_dim: 4,
            state_size: 4,
            n_groups: 1,
            conv_kernel: 4,
            eps: 1e-5,
            time_step_min: 0.001,
        };
        let dims_big = MambaDims {
            num_heads: 4,
            head_dim: 4,
            state_size: 4,
            n_groups: 1,
            conv_kernel: 4,
            eps: 1e-5,
            time_step_min: 0.001,
        };
        let make_weights = |d: MambaDims| {
            let cw = vec![0u8; d.ring_floats() * F32];
            let cb = vec![0u8; d.conv_dim() * F32];
            let dt = vec![0u8; d.num_heads * F32];
            let al = vec![0u8; d.num_heads * F32];
            let dd = vec![0u8; d.num_heads * F32];
            let nm = 1.0f32.to_le_bytes().repeat(d.inner_size());
            let total = (cw.len() + cb.len() + dt.len() + al.len() + dd.len() + nm.len()) as u64;
            (cw, cb, dt, al, dd, nm, total)
        };
        let backed = |ledger: &ResourceLedger, cat: ResourceCategory| {
            let dom = ledger.slot_domain(PhysicalMemoryDomain::DiscreteDevice);
            ledger.snapshot().category(dom, cat).backed_bytes
        };
        let (cw, cb, dt, al, dd, nm, w_small_bytes) = make_weights(dims_small);
        let w_small = F32MambaWeights {
            conv_weight: &cw,
            conv_bias: &cb,
            dt_bias: &dt,
            a_log: &al,
            d: &dd,
            norm: &nm,
        };
        let scratch_bytes = |d: MambaDims| {
            (F32 + d.ring_floats() * F32
                + d.record_floats() * F32
                + d.proj_dim() * F32
                + d.conv_dim() * F32
                + d.inner_size() * F32
                + d.inner_size() * F32) as u64
        };

        // 1. Pre-bind reservations track nonfinite, weights, and scratch growth without double-count.
        let ledger = std::sync::Arc::new(ResourceLedger::discrete(1 << 24, 0));
        let owner = ledger.register_owner(ResourceOwnerKind::Engine, "mamba_runner_test");
        {
            let mut runner = F32MambaDeviceStep::new_with_ledger(&ctx, Some((&ledger, owner)))
                .expect("runner init");
            assert_eq!(
                backed(&ledger, ResourceCategory::ExecutionWorkspace),
                F32 as u64
            );
            runner
                .ensure_weights(&ctx, "l0", dims_small, w_small)
                .expect("weights upload");
            runner
                .ensure_weights(&ctx, "l0", dims_small, w_small)
                .expect("idempotent weights");
            assert_eq!(
                backed(&ledger, ResourceCategory::DenseWeights),
                w_small_bytes
            );

            let proj_s = vec![0.0f32; dims_small.proj_dim()];
            let conv_s = vec![0u8; dims_small.ring_floats() * F32];
            let ssm_s = vec![0u8; dims_small.record_floats() * F32];
            let _ = runner
                .step_roundtrip(&ctx, "l0", dims_small, w_small, &proj_s, &conv_s, &ssm_s)
                .expect("small roundtrip");
            assert_eq!(
                backed(&ledger, ResourceCategory::ExecutionWorkspace),
                scratch_bytes(dims_small)
            );

            // Growing dims drops each smaller buffer hold before reserving its replacement.
            let (cw2, cb2, dt2, al2, dd2, nm2, w_big_bytes) = make_weights(dims_big);
            let w_big = F32MambaWeights {
                conv_weight: &cw2,
                conv_bias: &cb2,
                dt_bias: &dt2,
                a_log: &al2,
                d: &dd2,
                norm: &nm2,
            };
            let proj_b = vec![0.0f32; dims_big.proj_dim()];
            let conv_b = vec![0u8; dims_big.ring_floats() * F32];
            let ssm_b = vec![0u8; dims_big.record_floats() * F32];
            let _ = runner
                .step_roundtrip(&ctx, "l1", dims_big, w_big, &proj_b, &conv_b, &ssm_b)
                .expect("big roundtrip");
            assert_eq!(
                backed(&ledger, ResourceCategory::DenseWeights),
                w_small_bytes + w_big_bytes
            );
            assert_eq!(
                backed(&ledger, ResourceCategory::ExecutionWorkspace),
                scratch_bytes(dims_big)
            );
        }
        assert_eq!(backed(&ledger, ResourceCategory::DenseWeights), 0);
        assert_eq!(backed(&ledger, ResourceCategory::ExecutionWorkspace), 0);

        // 2. Late bind adopts nonfinite, weights, and scratch idempotently and releases on Drop.
        let late = std::sync::Arc::new(ResourceLedger::discrete(1 << 24, 0));
        let late_owner = late.register_owner(ResourceOwnerKind::Engine, "mamba_runner_late");
        {
            let mut runner = F32MambaDeviceStep::new(&ctx).expect("unbound runner");
            let proj_s = vec![0.0f32; dims_small.proj_dim()];
            let conv_s = vec![0u8; dims_small.ring_floats() * F32];
            let ssm_s = vec![0u8; dims_small.record_floats() * F32];
            let _ = runner
                .step_roundtrip(&ctx, "l0", dims_small, w_small, &proj_s, &conv_s, &ssm_s)
                .expect("unbound roundtrip");
            runner.bind_resource_ledger(&late, late_owner);
            runner.bind_resource_ledger(&late, late_owner);
            assert_eq!(backed(&late, ResourceCategory::DenseWeights), w_small_bytes);
            assert_eq!(
                backed(&late, ResourceCategory::ExecutionWorkspace),
                scratch_bytes(dims_small)
            );
        }
        assert_eq!(backed(&late, ResourceCategory::DenseWeights), 0);
        assert_eq!(backed(&late, ResourceCategory::ExecutionWorkspace), 0);

        // 3. Tight ledgers refuse new_with_ledger and ensure_weights before allocating.
        let tiny = std::sync::Arc::new(ResourceLedger::discrete(F32 as u64 - 1, 0));
        let tiny_owner = tiny.register_owner(ResourceOwnerKind::Engine, "mamba_runner_tiny");
        assert!(matches!(
            F32MambaDeviceStep::new_with_ledger(&ctx, Some((&tiny, tiny_owner))),
            Err(EngError::BadRequest(_))
        ));
        assert_eq!(backed(&tiny, ResourceCategory::ExecutionWorkspace), 0);

        let tight_w = std::sync::Arc::new(ResourceLedger::discrete(F32 as u64, 0));
        let tight_w_owner =
            tight_w.register_owner(ResourceOwnerKind::Engine, "mamba_runner_tight_w");
        let mut runner = F32MambaDeviceStep::new_with_ledger(&ctx, Some((&tight_w, tight_w_owner)))
            .expect("fits nonfinite only");
        assert!(matches!(
            runner.ensure_weights(&ctx, "l0", dims_small, w_small),
            Err(EngError::BadRequest(_))
        ));
        assert_eq!(backed(&tight_w, ResourceCategory::DenseWeights), 0);
        drop(runner);
        assert_eq!(backed(&tight_w, ResourceCategory::ExecutionWorkspace), 0);
        ctx.ensure_usable().expect("CUDA context remains usable");
    }

    #[cfg(feature = "native-cuda")]
    #[test]
    fn mamba_mix_cuda_checkpointed_restores_exact_row_state_matching_sequential_decode() {
        use crate::family::kv_format::{KvFormat, KvRowShape};
        use crate::family::project::cuda::CudaWeights;
        use crate::family::step::layout::{RecurrentKind, StepStateLayout};
        use crate::family::step::scratch::{OnDevice, Zeroed};
        use crate::family::step::state::{RunningCheckpoints, State};
        use crate::kernels::cuda::resident::matvec_q::QuantType;

        if !crate::kernels::cuda::device_present(
            "mamba_mix_cuda_checkpointed_restores_exact_row_state_matching_sequential_decode",
        ) {
            return;
        }
        let ctx = crate::kernels::cuda::CudaContext::new().expect("cuda ctx");
        let stream = ctx.stream().expect("stream");
        let dims = MambaDims {
            num_heads: 4,
            head_dim: 8,
            state_size: 4,
            n_groups: 2,
            conv_kernel: 4,
            eps: 1e-5,
            time_step_min: 0.001,
        };
        let hidden = dims.inner_size();
        let proj_dim = dims.proj_dim();
        let ty = QuantType::Q80;
        let q80_matrix = |rows: usize, k: usize, seed: u8| {
            let row_bytes = ty.weight_bytes(1, k).expect("row bytes");
            let mut raw = vec![0u8; row_bytes * rows];
            for (r, chunk) in raw.chunks_exact_mut(row_bytes).enumerate() {
                chunk[..2].copy_from_slice(&0x3400u16.to_le_bytes()); // f16 scale 0.25
                for (i, byte) in chunk[2..].iter_mut().enumerate() {
                    *byte = ((r as u8)
                        .wrapping_mul(7)
                        .wrapping_add(i as u8)
                        .wrapping_add(seed)
                        % 5)
                    .wrapping_sub(2);
                }
            }
            NativeWeight::from_buffer(ctx.upload(&raw).expect("upload"), ty, k, rows, None)
                .expect("native weight")
        };
        let upload_f32 = |vals: &[f32]| {
            let bytes: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
            ctx.upload(&bytes).expect("upload f32")
        };
        let read_f32 = |buf: &DeviceBuffer, count: usize| {
            let mut raw = vec![0u8; count * F32];
            buf.read_at(&stream, 0, &mut raw).expect("read f32");
            stream.synchronize().expect("sync");
            raw.as_chunks::<4>()
                .0
                .iter()
                .map(|b| f32::from_le_bytes(*b))
                .collect::<Vec<_>>()
        };

        let in_proj = q80_matrix(proj_dim, hidden, 1);
        let out_proj = q80_matrix(hidden, hidden, 3);
        let conv_w_buf = upload_f32(
            &(0..dims.ring_floats())
                .map(|i| ((i % 7) as f32 - 3.0) * 0.05)
                .collect::<Vec<_>>(),
        );
        let conv_b_buf = upload_f32(&vec![0.02f32; dims.conv_dim()]);
        let dt_b_buf = upload_f32(&vec![0.1f32; dims.num_heads]);
        let a_log_buf = upload_f32(&vec![-0.5f32; dims.num_heads]);
        let d_buf = upload_f32(&vec![0.25f32; dims.num_heads]);
        let norm_buf = upload_f32(&vec![1.0f32; hidden]);
        let layer = Mamba {
            in_proj: &in_proj,
            out_proj: &out_proj,
            conv_weight: conv_w_buf.range(0, conv_w_buf.bytes()).expect("cw"),
            conv_bias: conv_b_buf.range(0, conv_b_buf.bytes()).expect("cb"),
            dt_bias: dt_b_buf.range(0, dt_b_buf.bytes()).expect("dt"),
            a_log: a_log_buf.range(0, a_log_buf.bytes()).expect("a"),
            d: d_buf.range(0, d_buf.bytes()).expect("d"),
            norm: norm_buf.range(0, norm_buf.bytes()).expect("norm"),
            dims,
        };

        let n = 4usize;
        let tokens_f32: Vec<f32> = (0..n * hidden)
            .map(|i| ((i % 13) as f32 - 6.0) * 0.1)
            .collect();
        let zeroed = Zeroed(OnDevice(&ctx));
        let layout = StepStateLayout::builder(16)
            .recurrent_with_kind(
                RecurrentKind::Mamba,
                1,
                dims.ring_floats(),
                dims.record_floats(),
            )
            .attention_uniform(
                1,
                KvFormat::F16,
                KvRowShape {
                    heads_kv: 2,
                    head_dim: 64,
                },
                None,
            )
            .finalize()
            .expect("layout");
        let weights = CudaWeights::from_weights(Vec::new()).expect("empty weights");
        let dummy = ctx.allocate(n * hidden * 8).expect("dummy");
        let proj = ctx.allocate(n * proj_dim * F32).expect("proj");
        let conv_out = ctx.allocate(n * dims.conv_dim() * F32).expect("conv_out");
        let scan = ctx.allocate(n * hidden * F32).expect("scan");
        let normed = ctx.allocate(n * hidden * F32).expect("normed");
        let out = ctx.allocate(n * hidden * F32).expect("out");
        let nonfinite = upload_f32(&[0.0f32]);
        let io = StepIo {
            family: "mamba_ckpt_test",
            ctx: &ctx,
            stream: &stream,
            weights: &weights,
            derived: None,
            product_q8: &dummy,
            fixup: &dummy,
            exact: true,
        };

        // Reference: 4 sequential 1-row steps.
        let ref_state = State::from_layout(&zeroed, &layout).expect("ref state");
        let (ref_r, ref_s) = ref_state.delta_buffers_opt().expect("ref bufs");
        let mut ref_outs = Vec::with_capacity(n);
        for row in 0..n {
            let row_in = upload_f32(&tokens_f32[row * hidden..(row + 1) * hidden]);
            let rows = MambaRows {
                input: Rows::both(&dummy, &row_in),
                proj: &proj,
                conv_out: &conv_out,
                scan: &scan,
                normed: Rows::both(&dummy, &normed),
                out: &out,
                nonfinite: nonfinite.range(0, F32).expect("nf"),
                ssd_scratch: None,
            };
            let st = MambaState {
                conv_state: ref_r.range(0, ref_r.bytes()).expect("r"),
                ssm_state: ref_s.range(0, ref_s.bytes()).expect("s"),
            };
            mix_cuda_checkpointed(&io, &layer, &rows, st, MambaVerify::new(0, None, false), 1)
                .expect("ref step");
            ref_outs.push(read_f32(&out, hidden));
        }
        let ref_conv_end = read_f32(ref_r, dims.ring_floats());
        let ref_ssm_end = read_f32(ref_s, dims.record_floats());

        // Candidate: 4-row verify window with checkpoints, restore kept_rows = 2, then run rows 2 and 3.
        let cand_state = State::from_layout(&zeroed, &layout).expect("cand state");
        let ckpts = RunningCheckpoints::allocate(&ctx, &cand_state, n - 1)
            .expect("alloc ckpts")
            .expect("mamba allocates checkpoints");
        let (cand_r, cand_s) = cand_state.delta_buffers_opt().expect("cand bufs");
        let batch_in = upload_f32(&tokens_f32);
        let batch_rows = MambaRows {
            input: Rows::both(&dummy, &batch_in),
            proj: &proj,
            conv_out: &conv_out,
            scan: &scan,
            normed: Rows::both(&dummy, &normed),
            out: &out,
            nonfinite: nonfinite.range(0, F32).expect("nf"),
            ssd_scratch: None,
        };
        let batch_st = MambaState {
            conv_state: cand_r.range(0, cand_r.bytes()).expect("r"),
            ssm_state: cand_s.range(0, cand_s.bytes()).expect("s"),
        };
        mix_cuda_checkpointed(
            &io,
            &layer,
            &batch_rows,
            batch_st,
            MambaVerify::new(0, Some(&ckpts), true),
            n,
        )
        .expect("checkpointed window");
        ckpts
            .restore(&ctx, &stream, &cand_state, 2)
            .expect("restore after row 1");
        for (idx, row) in (2..n).enumerate() {
            let row_in = upload_f32(&tokens_f32[row * hidden..(row + 1) * hidden]);
            let rows = MambaRows {
                input: Rows::both(&dummy, &row_in),
                proj: &proj,
                conv_out: &conv_out,
                scan: &scan,
                normed: Rows::both(&dummy, &normed),
                out: &out,
                nonfinite: nonfinite.range(0, F32).expect("nf"),
                ssd_scratch: None,
            };
            let st = MambaState {
                conv_state: cand_r.range(0, cand_r.bytes()).expect("r"),
                ssm_state: cand_s.range(0, cand_s.bytes()).expect("s"),
            };
            mix_cuda_checkpointed(&io, &layer, &rows, st, MambaVerify::new(0, None, false), 1)
                .expect("follow-up step");
            let got = read_f32(&out, hidden);
            assert_eq!(
                got.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                ref_outs[2 + idx]
                    .iter()
                    .map(|v| v.to_bits())
                    .collect::<Vec<_>>(),
                "row {row} output after restore must match sequential decode bit-for-bit"
            );
        }
        assert_eq!(
            read_f32(cand_r, dims.ring_floats())
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>(),
            ref_conv_end.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );
        assert_eq!(
            read_f32(cand_s, dims.record_floats())
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>(),
            ref_ssm_end.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );
    }

    #[test]
    fn scan_scratch_bytes_checks_product_and_overflow() {
        let dims = MambaDims {
            num_heads: 4,
            head_dim: 64,
            state_size: 16,
            n_groups: 2,
            conv_kernel: 4,
            eps: 1e-5,
            time_step_min: 0.0,
        };
        assert_eq!(scan_scratch_bytes("test", dims, 8).unwrap(), 8 * 256 * 4);
        assert_eq!(scan_scratch_bytes("test", dims, 0).unwrap(), 0);
        assert!(matches!(
            scan_scratch_bytes("test", dims, usize::MAX),
            Err(crate::EngError::MemoryPlan(msg)) if msg.contains("mamba_scan size overflow")
        ));
    }
}
