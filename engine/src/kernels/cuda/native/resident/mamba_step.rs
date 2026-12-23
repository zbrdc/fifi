//! Raw FFI to the Mamba-2 decode-step kernels in `native/mamba_step.cu` (declared in
//! `native/mamba_step.h`). Child of `native::resident`, so it inherits the `allow(unsafe_code)` of
//! `native.rs`.
//!
//! Safety invariants:
//! - Every entry is called only through `CudaContext::launch_on`, on the owning thread and under
//!   the dispatch guard. Each entry only enqueues work on `stream` and returns the launch status.
//! - Every buffer is a `RawRange`, verified inside a live device allocation by `RawRange::new`.
//!   Byte lengths, 4-byte alignment, and non-overlap of mutated ranges against inputs are verified
//!   here before entering C, and repeated on device addresses inside `native/mamba_step.cu`.
//! - No raw pointer and no unsafe function leaves this module.

use std::ffi::{c_float, c_int, c_uint, c_void};
use std::mem::size_of;

use super::{DeviceFailure, RawRange, RawStream, STAGE_NONE, Span, checked, invalid_argument};

const WORD_ALIGN: usize = size_of::<f32>();

unsafe extern "C" {
    #[link_name = "inference_cuda_mamba_conv1d_step_launch"]
    fn mamba_conv1d_step_raw(
        conv_state: *mut c_float,
        conv_state_bytes: usize,
        xbc: *const c_float,
        xbc_bytes: usize,
        weight: *const c_float,
        weight_bytes: usize,
        bias: *const c_float,
        bias_bytes: usize,
        out: *mut c_float,
        out_bytes: usize,
        nonfinite: *mut c_uint,
        conv_dim: usize,
        conv_kernel: usize,
        stream: *mut c_void,
        out_stage: *mut c_int,
    ) -> c_int;

    #[link_name = "inference_cuda_mamba_ssm_step_launch"]
    fn mamba_ssm_step_raw(
        ssm_state: *mut c_float,
        ssm_state_bytes: usize,
        x: *const c_float,
        x_bytes: usize,
        b: *const c_float,
        b_bytes: usize,
        c: *const c_float,
        c_bytes: usize,
        dt: *const c_float,
        dt_bytes: usize,
        dt_bias: *const c_float,
        dt_bias_bytes: usize,
        a_log: *const c_float,
        a_log_bytes: usize,
        d: *const c_float,
        d_bytes: usize,
        out: *mut c_float,
        out_bytes: usize,
        nonfinite: *mut c_uint,
        num_heads: usize,
        head_dim: usize,
        state_size: usize,
        n_groups: usize,
        time_step_min: c_float,
        stream: *mut c_void,
        out_stage: *mut c_int,
    ) -> c_int;

    #[link_name = "inference_cuda_mamba_gated_norm_launch"]
    fn mamba_gated_norm_raw(
        scan: *const c_float,
        scan_bytes: usize,
        gate: *const c_float,
        gate_bytes: usize,
        weight: *const c_float,
        weight_bytes: usize,
        out: *mut c_float,
        out_bytes: usize,
        nonfinite: *mut c_uint,
        total: usize,
        group_size: usize,
        eps: c_float,
        stream: *mut c_void,
        out_stage: *mut c_int,
    ) -> c_int;

    #[link_name = "inference_cuda_mamba_residual_launch"]
    fn mamba_residual_raw(
        y: *const c_float,
        y_bytes: usize,
        residual: *const c_float,
        residual_bytes: usize,
        out: *mut c_float,
        out_bytes: usize,
        nonfinite: *mut c_uint,
        total: usize,
        stream: *mut c_void,
        out_stage: *mut c_int,
    ) -> c_int;

    #[link_name = "inference_cuda_mamba_conv1d_step_fast_launch"]
    fn mamba_conv1d_step_fast_raw(
        conv_state: *mut c_float,
        conv_state_bytes: usize,
        xbc: *const c_float,
        xbc_bytes: usize,
        weight: *const c_float,
        weight_bytes: usize,
        bias: *const c_float,
        bias_bytes: usize,
        out: *mut c_float,
        out_bytes: usize,
        nonfinite: *mut c_uint,
        conv_dim: usize,
        conv_kernel: usize,
        stream: *mut c_void,
        out_stage: *mut c_int,
    ) -> c_int;

    #[link_name = "inference_cuda_mamba_ssm_step_fast_launch"]
    fn mamba_ssm_step_fast_raw(
        ssm_state: *mut c_float,
        ssm_state_bytes: usize,
        x: *const c_float,
        x_bytes: usize,
        b: *const c_float,
        b_bytes: usize,
        c: *const c_float,
        c_bytes: usize,
        dt: *const c_float,
        dt_bytes: usize,
        dt_bias: *const c_float,
        dt_bias_bytes: usize,
        a_log: *const c_float,
        a_log_bytes: usize,
        d: *const c_float,
        d_bytes: usize,
        gate: *const c_float,
        gate_bytes: usize,
        out: *mut c_float,
        out_bytes: usize,
        nonfinite: *mut c_uint,
        num_heads: usize,
        head_dim: usize,
        state_size: usize,
        n_groups: usize,
        time_step_min: c_float,
        stream: *mut c_void,
        out_stage: *mut c_int,
    ) -> c_int;

    #[link_name = "inference_cuda_mamba_gated_norm_fast_launch"]
    fn mamba_gated_norm_fast_raw(
        scan: *const c_float,
        scan_bytes: usize,
        gate: *const c_float,
        gate_bytes: usize,
        weight: *const c_float,
        weight_bytes: usize,
        out: *mut c_float,
        out_bytes: usize,
        nonfinite: *mut c_uint,
        total: usize,
        group_size: usize,
        eps: c_float,
        stream: *mut c_void,
        out_stage: *mut c_int,
    ) -> c_int;

    #[link_name = "inference_cuda_mamba_residual_fast_launch"]
    fn mamba_residual_fast_raw(
        y: *const c_float,
        y_bytes: usize,
        residual: *const c_float,
        residual_bytes: usize,
        out: *mut c_float,
        out_bytes: usize,
        nonfinite: *mut c_uint,
        total: usize,
        stream: *mut c_void,
        out_stage: *mut c_int,
    ) -> c_int;

    #[link_name = "inference_cuda_mamba_conv1d_prefill_launch"]
    fn mamba_conv1d_prefill_raw(
        conv_state: *mut c_float,
        conv_state_bytes: usize,
        proj: *const c_float,
        proj_bytes: usize,
        weight: *const c_float,
        weight_bytes: usize,
        bias: *const c_float,
        bias_bytes: usize,
        conv_out: *mut c_float,
        conv_out_bytes: usize,
        nonfinite: *mut c_uint,
        n_rows: usize,
        conv_dim: usize,
        conv_kernel: usize,
        inner_size: usize,
        proj_dim: usize,
        stream: *mut c_void,
        out_stage: *mut c_int,
    ) -> c_int;

    #[link_name = "inference_cuda_mamba_ssm_prefill_launch"]
    fn mamba_ssm_prefill_raw(
        ssm_state: *mut c_float,
        ssm_state_bytes: usize,
        conv_out: *const c_float,
        conv_out_bytes: usize,
        proj: *const c_float,
        proj_bytes: usize,
        dt_bias: *const c_float,
        dt_bias_bytes: usize,
        a_log: *const c_float,
        a_log_bytes: usize,
        d: *const c_float,
        d_bytes: usize,
        out: *mut c_float,
        out_bytes: usize,
        nonfinite: *mut c_uint,
        n_rows: usize,
        num_heads: usize,
        head_dim: usize,
        state_size: usize,
        n_groups: usize,
        conv_dim: usize,
        proj_dim: usize,
        time_step_min: c_float,
        fuse_gate: c_int,
        stream: *mut c_void,
        out_stage: *mut c_int,
    ) -> c_int;

    #[link_name = "inference_cuda_mamba_gated_norm_prefill_launch"]
    fn mamba_gated_norm_prefill_raw(
        scan: *const c_float,
        scan_bytes: usize,
        proj: *const c_float,
        proj_bytes: usize,
        weight: *const c_float,
        weight_bytes: usize,
        out: *mut c_float,
        out_bytes: usize,
        nonfinite: *mut c_uint,
        n_rows: usize,
        inner_size: usize,
        group_size: usize,
        proj_dim: usize,
        eps: c_float,
        apply_gate: c_int,
        stream: *mut c_void,
        out_stage: *mut c_int,
    ) -> c_int;

    #[link_name = "inference_cuda_mamba_ssd_prefill_launch"]
    fn mamba_ssd_prefill_raw(
        ssm_state: *mut c_float,
        ssm_state_bytes: usize,
        conv_out: *const c_float,
        conv_out_bytes: usize,
        proj: *const c_float,
        proj_bytes: usize,
        dt_bias: *const c_float,
        dt_bias_bytes: usize,
        a_log: *const c_float,
        a_log_bytes: usize,
        d: *const c_float,
        d_bytes: usize,
        out: *mut c_float,
        out_bytes: usize,
        s_scratch: *mut c_float,
        s_scratch_bytes: usize,
        g_scratch: *mut c_float,
        g_scratch_bytes: usize,
        nonfinite: *mut c_uint,
        n_rows: usize,
        num_heads: usize,
        head_dim: usize,
        state_size: usize,
        n_groups: usize,
        conv_dim: usize,
        proj_dim: usize,
        time_step_min: c_float,
        fuse_gate: c_int,
        stream: *mut c_void,
        out_stage: *mut c_int,
    ) -> c_int;
}

pub(in crate::kernels::cuda) struct MambaConv1dRaw<'a> {
    pub(in crate::kernels::cuda) conv_state: RawRange<'a>,
    pub(in crate::kernels::cuda) xbc: RawRange<'a>,
    pub(in crate::kernels::cuda) weight: RawRange<'a>,
    pub(in crate::kernels::cuda) bias: RawRange<'a>,
    pub(in crate::kernels::cuda) out: RawRange<'a>,
    pub(in crate::kernels::cuda) nonfinite: RawRange<'a>,
    pub(in crate::kernels::cuda) conv_dim: usize,
    pub(in crate::kernels::cuda) conv_kernel: usize,
}

pub(in crate::kernels::cuda) struct MambaSsmRaw<'a> {
    pub(in crate::kernels::cuda) ssm_state: RawRange<'a>,
    pub(in crate::kernels::cuda) x: RawRange<'a>,
    pub(in crate::kernels::cuda) b: RawRange<'a>,
    pub(in crate::kernels::cuda) c: RawRange<'a>,
    pub(in crate::kernels::cuda) dt: RawRange<'a>,
    pub(in crate::kernels::cuda) dt_bias: RawRange<'a>,
    pub(in crate::kernels::cuda) a_log: RawRange<'a>,
    pub(in crate::kernels::cuda) d: RawRange<'a>,
    pub(in crate::kernels::cuda) gate: Option<RawRange<'a>>,
    pub(in crate::kernels::cuda) out: RawRange<'a>,
    pub(in crate::kernels::cuda) nonfinite: RawRange<'a>,
    pub(in crate::kernels::cuda) num_heads: usize,
    pub(in crate::kernels::cuda) head_dim: usize,
    pub(in crate::kernels::cuda) state_size: usize,
    pub(in crate::kernels::cuda) n_groups: usize,
    pub(in crate::kernels::cuda) time_step_min: f32,
}

pub(in crate::kernels::cuda) struct MambaGatedNormRaw<'a> {
    pub(in crate::kernels::cuda) scan: RawRange<'a>,
    pub(in crate::kernels::cuda) gate: Option<RawRange<'a>>,
    pub(in crate::kernels::cuda) weight: RawRange<'a>,
    pub(in crate::kernels::cuda) out: RawRange<'a>,
    pub(in crate::kernels::cuda) nonfinite: RawRange<'a>,
    pub(in crate::kernels::cuda) total: usize,
    pub(in crate::kernels::cuda) group_size: usize,
    pub(in crate::kernels::cuda) eps: f32,
}

pub(in crate::kernels::cuda) struct MambaResidualRaw<'a> {
    pub(in crate::kernels::cuda) y: RawRange<'a>,
    pub(in crate::kernels::cuda) residual: RawRange<'a>,
    pub(in crate::kernels::cuda) out: RawRange<'a>,
    pub(in crate::kernels::cuda) nonfinite: RawRange<'a>,
    pub(in crate::kernels::cuda) total: usize,
}

fn check_range<'a>(range: &RawRange<'a>, need: usize) -> Option<Span<'a>> {
    if range.bytes() < need || !range.offset().is_multiple_of(WORD_ALIGN) {
        return None;
    }
    Some(Span::of(range, need))
}

pub(in crate::kernels::cuda) fn mamba_conv1d_step_launch(
    stream: &RawStream,
    call: &MambaConv1dRaw<'_>,
) -> Result<(), DeviceFailure> {
    let state_bytes = call
        .conv_dim
        .checked_mul(call.conv_kernel)
        .and_then(|n| n.checked_mul(WORD_ALIGN))
        .ok_or_else(invalid_argument)?;
    let vec_bytes = call
        .conv_dim
        .checked_mul(WORD_ALIGN)
        .ok_or_else(invalid_argument)?;
    if call.conv_dim == 0 || call.conv_kernel == 0 {
        return Err(invalid_argument());
    }
    let st = check_range(&call.conv_state, state_bytes).ok_or_else(invalid_argument)?;
    let xbc = check_range(&call.xbc, vec_bytes).ok_or_else(invalid_argument)?;
    let w = check_range(&call.weight, state_bytes).ok_or_else(invalid_argument)?;
    let b = check_range(&call.bias, vec_bytes).ok_or_else(invalid_argument)?;
    let out = check_range(&call.out, vec_bytes).ok_or_else(invalid_argument)?;
    let nf = check_range(&call.nonfinite, WORD_ALIGN).ok_or_else(invalid_argument)?;
    let apart = st.apart(&xbc)
        && st.apart(&w)
        && st.apart(&b)
        && st.apart(&out)
        && out.apart(&xbc)
        && out.apart(&w)
        && out.apart(&b)
        && nf.apart(&st)
        && nf.apart(&out);
    if !apart {
        return Err(invalid_argument());
    }
    let mut stage = STAGE_NONE;
    let code = unsafe {
        mamba_conv1d_step_raw(
            call.conv_state.address().cast(),
            state_bytes,
            call.xbc.address().cast(),
            vec_bytes,
            call.weight.address().cast(),
            state_bytes,
            call.bias.address().cast(),
            vec_bytes,
            call.out.address().cast(),
            vec_bytes,
            call.nonfinite.address().cast(),
            call.conv_dim,
            call.conv_kernel,
            stream.as_ptr(),
            &mut stage,
        )
    };
    checked(code, stage)
}

pub(in crate::kernels::cuda) fn mamba_ssm_step_launch(
    stream: &RawStream,
    call: &MambaSsmRaw<'_>,
) -> Result<(), DeviceFailure> {
    if call.num_heads == 0
        || call.head_dim == 0
        || call.state_size == 0
        || call.n_groups == 0
        || !call.num_heads.is_multiple_of(call.n_groups)
        || !call.time_step_min.is_finite()
    {
        return Err(invalid_argument());
    }
    let total = call
        .num_heads
        .checked_mul(call.head_dim)
        .ok_or_else(invalid_argument)?;
    let state_bytes = total
        .checked_mul(call.state_size)
        .and_then(|n| n.checked_mul(WORD_ALIGN))
        .ok_or_else(invalid_argument)?;
    let total_bytes = total.checked_mul(WORD_ALIGN).ok_or_else(invalid_argument)?;
    let group_bytes = call
        .n_groups
        .checked_mul(call.state_size)
        .and_then(|n| n.checked_mul(WORD_ALIGN))
        .ok_or_else(invalid_argument)?;
    let head_bytes = call
        .num_heads
        .checked_mul(WORD_ALIGN)
        .ok_or_else(invalid_argument)?;

    let st = check_range(&call.ssm_state, state_bytes).ok_or_else(invalid_argument)?;
    let x = check_range(&call.x, total_bytes).ok_or_else(invalid_argument)?;
    let b = check_range(&call.b, group_bytes).ok_or_else(invalid_argument)?;
    let c = check_range(&call.c, group_bytes).ok_or_else(invalid_argument)?;
    let dt = check_range(&call.dt, head_bytes).ok_or_else(invalid_argument)?;
    let dt_b = check_range(&call.dt_bias, head_bytes).ok_or_else(invalid_argument)?;
    let a = check_range(&call.a_log, head_bytes).ok_or_else(invalid_argument)?;
    let d = check_range(&call.d, head_bytes).ok_or_else(invalid_argument)?;
    let out = check_range(&call.out, total_bytes).ok_or_else(invalid_argument)?;
    let nf = check_range(&call.nonfinite, WORD_ALIGN).ok_or_else(invalid_argument)?;
    let apart = st.apart(&out)
        && st.apart(&x)
        && st.apart(&b)
        && st.apart(&c)
        && st.apart(&dt)
        && st.apart(&dt_b)
        && st.apart(&a)
        && st.apart(&d)
        && nf.apart(&st)
        && nf.apart(&out);
    if !apart {
        return Err(invalid_argument());
    }
    let mut stage = STAGE_NONE;
    let code = unsafe {
        mamba_ssm_step_raw(
            call.ssm_state.address().cast(),
            state_bytes,
            call.x.address().cast(),
            total_bytes,
            call.b.address().cast(),
            group_bytes,
            call.c.address().cast(),
            group_bytes,
            call.dt.address().cast(),
            head_bytes,
            call.dt_bias.address().cast(),
            head_bytes,
            call.a_log.address().cast(),
            head_bytes,
            call.d.address().cast(),
            head_bytes,
            call.out.address().cast(),
            total_bytes,
            call.nonfinite.address().cast(),
            call.num_heads,
            call.head_dim,
            call.state_size,
            call.n_groups,
            call.time_step_min,
            stream.as_ptr(),
            &mut stage,
        )
    };
    checked(code, stage)
}

pub(in crate::kernels::cuda) fn mamba_gated_norm_launch(
    stream: &RawStream,
    call: &MambaGatedNormRaw<'_>,
) -> Result<(), DeviceFailure> {
    let gate = call.gate.as_ref().ok_or_else(invalid_argument)?;
    if call.total == 0
        || call.group_size == 0
        || !call.total.is_multiple_of(call.group_size)
        || !call.eps.is_finite()
    {
        return Err(invalid_argument());
    }
    let bytes = call
        .total
        .checked_mul(WORD_ALIGN)
        .ok_or_else(invalid_argument)?;
    let _ = check_range(&call.scan, bytes).ok_or_else(invalid_argument)?;
    let _ = check_range(gate, bytes).ok_or_else(invalid_argument)?;
    let _ = check_range(&call.weight, bytes).ok_or_else(invalid_argument)?;
    let out = check_range(&call.out, bytes).ok_or_else(invalid_argument)?;
    let nf = check_range(&call.nonfinite, WORD_ALIGN).ok_or_else(invalid_argument)?;
    if !nf.apart(&out) {
        return Err(invalid_argument());
    }
    let mut stage = STAGE_NONE;
    let code = unsafe {
        mamba_gated_norm_raw(
            call.scan.address().cast(),
            bytes,
            gate.address().cast(),
            bytes,
            call.weight.address().cast(),
            bytes,
            call.out.address().cast(),
            bytes,
            call.nonfinite.address().cast(),
            call.total,
            call.group_size,
            call.eps,
            stream.as_ptr(),
            &mut stage,
        )
    };
    checked(code, stage)
}

pub(in crate::kernels::cuda) fn mamba_residual_launch(
    stream: &RawStream,
    call: &MambaResidualRaw<'_>,
) -> Result<(), DeviceFailure> {
    if call.total == 0 {
        return Err(invalid_argument());
    }
    let bytes = call
        .total
        .checked_mul(WORD_ALIGN)
        .ok_or_else(invalid_argument)?;
    let _ = check_range(&call.y, bytes).ok_or_else(invalid_argument)?;
    let _ = check_range(&call.residual, bytes).ok_or_else(invalid_argument)?;
    let out = check_range(&call.out, bytes).ok_or_else(invalid_argument)?;
    let nf = check_range(&call.nonfinite, WORD_ALIGN).ok_or_else(invalid_argument)?;
    if !nf.apart(&out) {
        return Err(invalid_argument());
    }
    let mut stage = STAGE_NONE;
    let code = unsafe {
        mamba_residual_raw(
            call.y.address().cast(),
            bytes,
            call.residual.address().cast(),
            bytes,
            call.out.address().cast(),
            bytes,
            call.nonfinite.address().cast(),
            call.total,
            stream.as_ptr(),
            &mut stage,
        )
    };
    checked(code, stage)
}

pub(in crate::kernels::cuda) fn mamba_conv1d_step_fast_launch(
    stream: &RawStream,
    call: &MambaConv1dRaw<'_>,
) -> Result<(), DeviceFailure> {
    let state_bytes = call
        .conv_dim
        .checked_mul(call.conv_kernel)
        .and_then(|n| n.checked_mul(WORD_ALIGN))
        .ok_or_else(invalid_argument)?;
    let vec_bytes = call
        .conv_dim
        .checked_mul(WORD_ALIGN)
        .ok_or_else(invalid_argument)?;
    if call.conv_dim == 0 || call.conv_kernel == 0 {
        return Err(invalid_argument());
    }
    let st = check_range(&call.conv_state, state_bytes).ok_or_else(invalid_argument)?;
    let xbc = check_range(&call.xbc, vec_bytes).ok_or_else(invalid_argument)?;
    let w = check_range(&call.weight, state_bytes).ok_or_else(invalid_argument)?;
    let b = check_range(&call.bias, vec_bytes).ok_or_else(invalid_argument)?;
    let out = check_range(&call.out, vec_bytes).ok_or_else(invalid_argument)?;
    let nf = check_range(&call.nonfinite, WORD_ALIGN).ok_or_else(invalid_argument)?;
    let apart = st.apart(&xbc)
        && st.apart(&w)
        && st.apart(&b)
        && st.apart(&out)
        && out.apart(&xbc)
        && out.apart(&w)
        && out.apart(&b)
        && nf.apart(&st)
        && nf.apart(&out);
    if !apart {
        return Err(invalid_argument());
    }
    let mut stage = STAGE_NONE;
    let code = unsafe {
        mamba_conv1d_step_fast_raw(
            call.conv_state.address().cast(),
            state_bytes,
            call.xbc.address().cast(),
            vec_bytes,
            call.weight.address().cast(),
            state_bytes,
            call.bias.address().cast(),
            vec_bytes,
            call.out.address().cast(),
            vec_bytes,
            call.nonfinite.address().cast(),
            call.conv_dim,
            call.conv_kernel,
            stream.as_ptr(),
            &mut stage,
        )
    };
    checked(code, stage)
}

pub(in crate::kernels::cuda) fn mamba_ssm_step_fast_launch(
    stream: &RawStream,
    call: &MambaSsmRaw<'_>,
) -> Result<(), DeviceFailure> {
    if call.num_heads == 0
        || call.head_dim == 0
        || call.state_size == 0
        || call.n_groups == 0
        || !call.num_heads.is_multiple_of(call.n_groups)
        || !call.time_step_min.is_finite()
        || call.time_step_min < 0.0
    {
        return Err(invalid_argument());
    }
    let total = call
        .num_heads
        .checked_mul(call.head_dim)
        .ok_or_else(invalid_argument)?;
    let state_bytes = total
        .checked_mul(call.state_size)
        .and_then(|n| n.checked_mul(WORD_ALIGN))
        .ok_or_else(invalid_argument)?;
    let total_bytes = total.checked_mul(WORD_ALIGN).ok_or_else(invalid_argument)?;
    let group_bytes = call
        .n_groups
        .checked_mul(call.state_size)
        .and_then(|n| n.checked_mul(WORD_ALIGN))
        .ok_or_else(invalid_argument)?;
    let head_bytes = call
        .num_heads
        .checked_mul(WORD_ALIGN)
        .ok_or_else(invalid_argument)?;

    let st = check_range(&call.ssm_state, state_bytes).ok_or_else(invalid_argument)?;
    let x = check_range(&call.x, total_bytes).ok_or_else(invalid_argument)?;
    let b = check_range(&call.b, group_bytes).ok_or_else(invalid_argument)?;
    let c = check_range(&call.c, group_bytes).ok_or_else(invalid_argument)?;
    let dt = check_range(&call.dt, head_bytes).ok_or_else(invalid_argument)?;
    let dt_b = check_range(&call.dt_bias, head_bytes).ok_or_else(invalid_argument)?;
    let a = check_range(&call.a_log, head_bytes).ok_or_else(invalid_argument)?;
    let d = check_range(&call.d, head_bytes).ok_or_else(invalid_argument)?;
    let out = check_range(&call.out, total_bytes).ok_or_else(invalid_argument)?;
    let nf = check_range(&call.nonfinite, WORD_ALIGN).ok_or_else(invalid_argument)?;
    let gate_span = match &call.gate {
        Some(g) => Some(check_range(g, total_bytes).ok_or_else(invalid_argument)?),
        None => None,
    };
    let apart = st.apart(&out)
        && st.apart(&x)
        && st.apart(&b)
        && st.apart(&c)
        && st.apart(&dt)
        && st.apart(&dt_b)
        && st.apart(&a)
        && st.apart(&d)
        && nf.apart(&st)
        && nf.apart(&out)
        && gate_span.is_none_or(|g| st.apart(&g));
    if !apart {
        return Err(invalid_argument());
    }
    let (gate_ptr, gate_bytes) = match &call.gate {
        Some(g) => (g.address().cast_const().cast(), total_bytes),
        None => (std::ptr::null(), 0),
    };
    let mut stage = STAGE_NONE;
    let code = unsafe {
        mamba_ssm_step_fast_raw(
            call.ssm_state.address().cast(),
            state_bytes,
            call.x.address().cast(),
            total_bytes,
            call.b.address().cast(),
            group_bytes,
            call.c.address().cast(),
            group_bytes,
            call.dt.address().cast(),
            head_bytes,
            call.dt_bias.address().cast(),
            head_bytes,
            call.a_log.address().cast(),
            head_bytes,
            call.d.address().cast(),
            head_bytes,
            gate_ptr,
            gate_bytes,
            call.out.address().cast(),
            total_bytes,
            call.nonfinite.address().cast(),
            call.num_heads,
            call.head_dim,
            call.state_size,
            call.n_groups,
            call.time_step_min,
            stream.as_ptr(),
            &mut stage,
        )
    };
    checked(code, stage)
}

pub(in crate::kernels::cuda) fn mamba_gated_norm_fast_launch(
    stream: &RawStream,
    call: &MambaGatedNormRaw<'_>,
) -> Result<(), DeviceFailure> {
    if call.total == 0
        || call.group_size == 0
        || !call.total.is_multiple_of(call.group_size)
        || call.total / call.group_size > 65535
        || !call.eps.is_finite()
        || call.eps <= 0.0
    {
        return Err(invalid_argument());
    }
    let bytes = call
        .total
        .checked_mul(WORD_ALIGN)
        .ok_or_else(invalid_argument)?;
    let scan = check_range(&call.scan, bytes).ok_or_else(invalid_argument)?;
    let weight = check_range(&call.weight, bytes).ok_or_else(invalid_argument)?;
    let out = check_range(&call.out, bytes).ok_or_else(invalid_argument)?;
    let nf = check_range(&call.nonfinite, WORD_ALIGN).ok_or_else(invalid_argument)?;
    let gate_span = match &call.gate {
        Some(g) => Some(check_range(g, bytes).ok_or_else(invalid_argument)?),
        None => None,
    };
    let same_scan = call.out.address() == call.scan.address();
    let apart = nf.apart(&out)
        && out.apart(&weight)
        && (same_scan || out.apart(&scan))
        && gate_span.is_none_or(|g| out.apart(&g));
    if !apart {
        return Err(invalid_argument());
    }
    let (gate_ptr, gate_bytes) = match &call.gate {
        Some(g) => (g.address().cast_const().cast(), bytes),
        None => (std::ptr::null(), 0),
    };
    let mut stage = STAGE_NONE;
    let code = unsafe {
        mamba_gated_norm_fast_raw(
            call.scan.address().cast(),
            bytes,
            gate_ptr,
            gate_bytes,
            call.weight.address().cast(),
            bytes,
            call.out.address().cast(),
            bytes,
            call.nonfinite.address().cast(),
            call.total,
            call.group_size,
            call.eps,
            stream.as_ptr(),
            &mut stage,
        )
    };
    checked(code, stage)
}

pub(in crate::kernels::cuda) fn mamba_residual_fast_launch(
    stream: &RawStream,
    call: &MambaResidualRaw<'_>,
) -> Result<(), DeviceFailure> {
    if call.total == 0 {
        return Err(invalid_argument());
    }
    let bytes = call
        .total
        .checked_mul(WORD_ALIGN)
        .ok_or_else(invalid_argument)?;
    let y = check_range(&call.y, bytes).ok_or_else(invalid_argument)?;
    let residual = check_range(&call.residual, bytes).ok_or_else(invalid_argument)?;
    let out = check_range(&call.out, bytes).ok_or_else(invalid_argument)?;
    let nf = check_range(&call.nonfinite, WORD_ALIGN).ok_or_else(invalid_argument)?;
    let same_y = call.out.address() == call.y.address();
    let same_r = call.out.address() == call.residual.address();
    if !nf.apart(&out) || (!same_y && !out.apart(&y)) || (!same_r && !out.apart(&residual)) {
        return Err(invalid_argument());
    }
    let mut stage = STAGE_NONE;
    let code = unsafe {
        mamba_residual_fast_raw(
            call.y.address().cast(),
            bytes,
            call.residual.address().cast(),
            bytes,
            call.out.address().cast(),
            bytes,
            call.nonfinite.address().cast(),
            call.total,
            stream.as_ptr(),
            &mut stage,
        )
    };
    checked(code, stage)
}

pub(in crate::kernels::cuda) struct MambaConv1dPrefillRaw<'b> {
    pub(in crate::kernels::cuda) conv_state: RawRange<'b>,
    pub(in crate::kernels::cuda) proj: RawRange<'b>,
    pub(in crate::kernels::cuda) weight: RawRange<'b>,
    pub(in crate::kernels::cuda) bias: RawRange<'b>,
    pub(in crate::kernels::cuda) conv_out: RawRange<'b>,
    pub(in crate::kernels::cuda) nonfinite: RawRange<'b>,
    pub(in crate::kernels::cuda) n_rows: usize,
    pub(in crate::kernels::cuda) conv_dim: usize,
    pub(in crate::kernels::cuda) conv_kernel: usize,
    pub(in crate::kernels::cuda) inner_size: usize,
    pub(in crate::kernels::cuda) proj_dim: usize,
}

pub(in crate::kernels::cuda) struct MambaSsmPrefillRaw<'b> {
    pub(in crate::kernels::cuda) ssm_state: RawRange<'b>,
    pub(in crate::kernels::cuda) conv_out: RawRange<'b>,
    pub(in crate::kernels::cuda) proj: RawRange<'b>,
    pub(in crate::kernels::cuda) dt_bias: RawRange<'b>,
    pub(in crate::kernels::cuda) a_log: RawRange<'b>,
    pub(in crate::kernels::cuda) d: RawRange<'b>,
    pub(in crate::kernels::cuda) out: RawRange<'b>,
    pub(in crate::kernels::cuda) nonfinite: RawRange<'b>,
    pub(in crate::kernels::cuda) n_rows: usize,
    pub(in crate::kernels::cuda) num_heads: usize,
    pub(in crate::kernels::cuda) head_dim: usize,
    pub(in crate::kernels::cuda) state_size: usize,
    pub(in crate::kernels::cuda) n_groups: usize,
    pub(in crate::kernels::cuda) conv_dim: usize,
    pub(in crate::kernels::cuda) proj_dim: usize,
    pub(in crate::kernels::cuda) time_step_min: f32,
    pub(in crate::kernels::cuda) fuse_gate: bool,
}

pub(in crate::kernels::cuda) struct MambaGatedNormPrefillRaw<'b> {
    pub(in crate::kernels::cuda) scan: RawRange<'b>,
    pub(in crate::kernels::cuda) proj: Option<RawRange<'b>>,
    pub(in crate::kernels::cuda) weight: RawRange<'b>,
    pub(in crate::kernels::cuda) out: RawRange<'b>,
    pub(in crate::kernels::cuda) nonfinite: RawRange<'b>,
    pub(in crate::kernels::cuda) n_rows: usize,
    pub(in crate::kernels::cuda) inner_size: usize,
    pub(in crate::kernels::cuda) group_size: usize,
    pub(in crate::kernels::cuda) proj_dim: usize,
    pub(in crate::kernels::cuda) eps: f32,
}

pub(in crate::kernels::cuda) fn mamba_conv1d_prefill_launch(
    stream: &RawStream,
    call: &MambaConv1dPrefillRaw<'_>,
) -> Result<(), DeviceFailure> {
    if call.n_rows == 0
        || call.conv_dim == 0
        || call.conv_kernel == 0
        || call.proj_dim == 0
        || call.inner_size > call.proj_dim
        || call.conv_dim > call.proj_dim - call.inner_size
    {
        return Err(invalid_argument());
    }
    let state_bytes = call
        .conv_dim
        .checked_mul(call.conv_kernel)
        .and_then(|n| n.checked_mul(WORD_ALIGN))
        .ok_or_else(invalid_argument)?;
    let vec_bytes = call
        .conv_dim
        .checked_mul(WORD_ALIGN)
        .ok_or_else(invalid_argument)?;
    let proj_bytes = call
        .n_rows
        .checked_mul(call.proj_dim)
        .and_then(|n| n.checked_mul(WORD_ALIGN))
        .ok_or_else(invalid_argument)?;
    let out_bytes = call
        .n_rows
        .checked_mul(call.conv_dim)
        .and_then(|n| n.checked_mul(WORD_ALIGN))
        .ok_or_else(invalid_argument)?;
    let st = check_range(&call.conv_state, state_bytes).ok_or_else(invalid_argument)?;
    let pr = check_range(&call.proj, proj_bytes).ok_or_else(invalid_argument)?;
    let wt = check_range(&call.weight, state_bytes).ok_or_else(invalid_argument)?;
    let bi = check_range(&call.bias, vec_bytes).ok_or_else(invalid_argument)?;
    let co = check_range(&call.conv_out, out_bytes).ok_or_else(invalid_argument)?;
    let nf = check_range(&call.nonfinite, WORD_ALIGN).ok_or_else(invalid_argument)?;
    let apart = st.apart(&pr)
        && st.apart(&wt)
        && st.apart(&bi)
        && st.apart(&co)
        && co.apart(&pr)
        && co.apart(&wt)
        && co.apart(&bi)
        && nf.apart(&st)
        && nf.apart(&co);
    if !apart {
        return Err(invalid_argument());
    }
    let mut stage = STAGE_NONE;
    let code = unsafe {
        mamba_conv1d_prefill_raw(
            call.conv_state.address().cast(),
            state_bytes,
            call.proj.address().cast(),
            proj_bytes,
            call.weight.address().cast(),
            state_bytes,
            call.bias.address().cast(),
            vec_bytes,
            call.conv_out.address().cast(),
            out_bytes,
            call.nonfinite.address().cast(),
            call.n_rows,
            call.conv_dim,
            call.conv_kernel,
            call.inner_size,
            call.proj_dim,
            stream.as_ptr(),
            &mut stage,
        )
    };
    checked(code, stage)
}

pub(in crate::kernels::cuda) fn mamba_ssm_prefill_launch(
    stream: &RawStream,
    call: &MambaSsmPrefillRaw<'_>,
) -> Result<(), DeviceFailure> {
    if call.n_rows == 0
        || call.num_heads == 0
        || call.head_dim == 0
        || call.n_groups == 0
        || (call.state_size != 128 && call.state_size != 256)
        || !call.num_heads.is_multiple_of(call.n_groups)
        || !call.time_step_min.is_finite()
        || call.time_step_min < 0.0
    {
        return Err(invalid_argument());
    }
    let inner_size = call
        .num_heads
        .checked_mul(call.head_dim)
        .ok_or_else(invalid_argument)?;
    let grouped = call
        .n_groups
        .checked_mul(call.state_size)
        .ok_or_else(invalid_argument)?;
    let min_conv_dim = grouped
        .checked_mul(2)
        .and_then(|g2| inner_size.checked_add(g2))
        .ok_or_else(invalid_argument)?;
    if call.conv_dim < min_conv_dim
        || !inner_size.is_multiple_of(4)
        || !call.conv_dim.is_multiple_of(4)
        || inner_size > call.proj_dim
        || call.conv_dim > call.proj_dim - inner_size
        || call.num_heads > call.proj_dim - inner_size - call.conv_dim
    {
        return Err(invalid_argument());
    }
    let state_bytes = inner_size
        .checked_mul(call.state_size)
        .and_then(|n| n.checked_mul(WORD_ALIGN))
        .ok_or_else(invalid_argument)?;
    let conv_bytes = call
        .n_rows
        .checked_mul(call.conv_dim)
        .and_then(|n| n.checked_mul(WORD_ALIGN))
        .ok_or_else(invalid_argument)?;
    let proj_bytes = call
        .n_rows
        .checked_mul(call.proj_dim)
        .and_then(|n| n.checked_mul(WORD_ALIGN))
        .ok_or_else(invalid_argument)?;
    let out_bytes = call
        .n_rows
        .checked_mul(inner_size)
        .and_then(|n| n.checked_mul(WORD_ALIGN))
        .ok_or_else(invalid_argument)?;
    let head_bytes = call
        .num_heads
        .checked_mul(WORD_ALIGN)
        .ok_or_else(invalid_argument)?;
    if !call.ssm_state.address().addr().is_multiple_of(16)
        || !call.conv_out.address().addr().is_multiple_of(16)
    {
        return Err(invalid_argument());
    }
    let st = check_range(&call.ssm_state, state_bytes).ok_or_else(invalid_argument)?;
    let co = check_range(&call.conv_out, conv_bytes).ok_or_else(invalid_argument)?;
    let pr = check_range(&call.proj, proj_bytes).ok_or_else(invalid_argument)?;
    let db = check_range(&call.dt_bias, head_bytes).ok_or_else(invalid_argument)?;
    let al = check_range(&call.a_log, head_bytes).ok_or_else(invalid_argument)?;
    let dv = check_range(&call.d, head_bytes).ok_or_else(invalid_argument)?;
    let out = check_range(&call.out, out_bytes).ok_or_else(invalid_argument)?;
    let nf = check_range(&call.nonfinite, WORD_ALIGN).ok_or_else(invalid_argument)?;
    let apart = st.apart(&out)
        && st.apart(&co)
        && st.apart(&pr)
        && st.apart(&db)
        && st.apart(&al)
        && st.apart(&dv)
        && out.apart(&co)
        && out.apart(&pr)
        && nf.apart(&st)
        && nf.apart(&out);
    if !apart {
        return Err(invalid_argument());
    }
    let mut stage = STAGE_NONE;
    let code = unsafe {
        mamba_ssm_prefill_raw(
            call.ssm_state.address().cast(),
            state_bytes,
            call.conv_out.address().cast(),
            conv_bytes,
            call.proj.address().cast(),
            proj_bytes,
            call.dt_bias.address().cast(),
            head_bytes,
            call.a_log.address().cast(),
            head_bytes,
            call.d.address().cast(),
            head_bytes,
            call.out.address().cast(),
            out_bytes,
            call.nonfinite.address().cast(),
            call.n_rows,
            call.num_heads,
            call.head_dim,
            call.state_size,
            call.n_groups,
            call.conv_dim,
            call.proj_dim,
            call.time_step_min,
            c_int::from(call.fuse_gate),
            stream.as_ptr(),
            &mut stage,
        )
    };
    checked(code, stage)
}

pub(in crate::kernels::cuda) fn mamba_gated_norm_prefill_launch(
    stream: &RawStream,
    call: &MambaGatedNormPrefillRaw<'_>,
) -> Result<(), DeviceFailure> {
    if call.n_rows == 0
        || call.inner_size == 0
        || call.group_size == 0
        || !call.inner_size.is_multiple_of(call.group_size)
        || call.inner_size / call.group_size > 65535
        || call.n_rows > 65535
        || !call.eps.is_finite()
        || call.eps <= 0.0
    {
        return Err(invalid_argument());
    }
    let apply_gate = call.proj.is_some();
    if apply_gate && call.proj_dim < call.inner_size {
        return Err(invalid_argument());
    }
    let io_bytes = call
        .n_rows
        .checked_mul(call.inner_size)
        .and_then(|n| n.checked_mul(WORD_ALIGN))
        .ok_or_else(invalid_argument)?;
    let w_bytes = call
        .inner_size
        .checked_mul(WORD_ALIGN)
        .ok_or_else(invalid_argument)?;
    let p_bytes = if apply_gate {
        call.n_rows
            .checked_mul(call.proj_dim)
            .and_then(|n| n.checked_mul(WORD_ALIGN))
            .ok_or_else(invalid_argument)?
    } else {
        0
    };
    let scan = check_range(&call.scan, io_bytes).ok_or_else(invalid_argument)?;
    let weight = check_range(&call.weight, w_bytes).ok_or_else(invalid_argument)?;
    let out = check_range(&call.out, io_bytes).ok_or_else(invalid_argument)?;
    let nf = check_range(&call.nonfinite, WORD_ALIGN).ok_or_else(invalid_argument)?;
    let proj_span = match &call.proj {
        Some(p) => Some(check_range(p, p_bytes).ok_or_else(invalid_argument)?),
        None => None,
    };
    let same_scan = call.out.address() == call.scan.address();
    let apart = nf.apart(&out)
        && out.apart(&weight)
        && (same_scan || out.apart(&scan))
        && proj_span.is_none_or(|p| out.apart(&p));
    if !apart {
        return Err(invalid_argument());
    }
    let (proj_ptr, proj_bytes) = match &call.proj {
        Some(p) => (p.address().cast_const().cast(), p_bytes),
        None => (std::ptr::null(), 0),
    };
    let mut stage = STAGE_NONE;
    let code = unsafe {
        mamba_gated_norm_prefill_raw(
            call.scan.address().cast(),
            io_bytes,
            proj_ptr,
            proj_bytes,
            call.weight.address().cast(),
            w_bytes,
            call.out.address().cast(),
            io_bytes,
            call.nonfinite.address().cast(),
            call.n_rows,
            call.inner_size,
            call.group_size,
            call.proj_dim,
            call.eps,
            c_int::from(apply_gate),
            stream.as_ptr(),
            &mut stage,
        )
    };
    checked(code, stage)
}

pub(in crate::kernels::cuda) const MAMBA_SSD_CHUNK: usize = 64;
pub(in crate::kernels::cuda) const MAMBA_SSD_MAX_CHUNKS: usize = 8;

pub(in crate::kernels::cuda) struct MambaSsdPrefillRaw<'b> {
    pub(in crate::kernels::cuda) ssm_state: RawRange<'b>,
    pub(in crate::kernels::cuda) conv_out: RawRange<'b>,
    pub(in crate::kernels::cuda) proj: RawRange<'b>,
    pub(in crate::kernels::cuda) dt_bias: RawRange<'b>,
    pub(in crate::kernels::cuda) a_log: RawRange<'b>,
    pub(in crate::kernels::cuda) d: RawRange<'b>,
    pub(in crate::kernels::cuda) out: RawRange<'b>,
    pub(in crate::kernels::cuda) s_scratch: RawRange<'b>,
    pub(in crate::kernels::cuda) g_scratch: RawRange<'b>,
    pub(in crate::kernels::cuda) nonfinite: RawRange<'b>,
    pub(in crate::kernels::cuda) n_rows: usize,
    pub(in crate::kernels::cuda) num_heads: usize,
    pub(in crate::kernels::cuda) head_dim: usize,
    pub(in crate::kernels::cuda) state_size: usize,
    pub(in crate::kernels::cuda) n_groups: usize,
    pub(in crate::kernels::cuda) conv_dim: usize,
    pub(in crate::kernels::cuda) proj_dim: usize,
    pub(in crate::kernels::cuda) time_step_min: f32,
    pub(in crate::kernels::cuda) fuse_gate: bool,
}

pub(in crate::kernels::cuda) fn mamba_ssd_prefill_launch(
    stream: &RawStream,
    call: &MambaSsdPrefillRaw<'_>,
) -> Result<(), DeviceFailure> {
    if call.n_rows == 0
        || call.num_heads == 0
        || call.num_heads > 65535
        || call.head_dim != MAMBA_SSD_CHUNK
        || call.n_groups == 0
        || (call.state_size != 128 && call.state_size != 256)
        || !call.num_heads.is_multiple_of(call.n_groups)
        || !call.time_step_min.is_finite()
        || call.time_step_min < 0.0
    {
        return Err(invalid_argument());
    }
    let inner_size = call
        .num_heads
        .checked_mul(call.head_dim)
        .ok_or_else(invalid_argument)?;
    let grouped = call
        .n_groups
        .checked_mul(call.state_size)
        .ok_or_else(invalid_argument)?;
    let min_conv_dim = grouped
        .checked_mul(2)
        .and_then(|g2| inner_size.checked_add(g2))
        .ok_or_else(invalid_argument)?;
    if call.conv_dim < min_conv_dim
        || !inner_size.is_multiple_of(4)
        || !call.conv_dim.is_multiple_of(4)
        || inner_size > call.proj_dim
        || call.conv_dim > call.proj_dim - inner_size
        || call.num_heads > call.proj_dim - inner_size - call.conv_dim
    {
        return Err(invalid_argument());
    }
    let state_bytes = inner_size
        .checked_mul(call.state_size)
        .and_then(|n| n.checked_mul(WORD_ALIGN))
        .ok_or_else(invalid_argument)?;
    let conv_bytes = call
        .n_rows
        .checked_mul(call.conv_dim)
        .and_then(|n| n.checked_mul(WORD_ALIGN))
        .ok_or_else(invalid_argument)?;
    let proj_bytes = call
        .n_rows
        .checked_mul(call.proj_dim)
        .and_then(|n| n.checked_mul(WORD_ALIGN))
        .ok_or_else(invalid_argument)?;
    let out_bytes = call
        .n_rows
        .checked_mul(inner_size)
        .and_then(|n| n.checked_mul(WORD_ALIGN))
        .ok_or_else(invalid_argument)?;
    let head_bytes = call
        .num_heads
        .checked_mul(WORD_ALIGN)
        .ok_or_else(invalid_argument)?;
    let g_scr_bytes = MAMBA_SSD_MAX_CHUNKS
        .checked_mul(call.num_heads)
        .and_then(|n| n.checked_mul(MAMBA_SSD_CHUNK))
        .and_then(|n| n.checked_mul(WORD_ALIGN))
        .ok_or_else(invalid_argument)?;
    let s_scr_bytes = g_scr_bytes
        .checked_mul(call.state_size)
        .ok_or_else(invalid_argument)?;
    if !call.ssm_state.address().addr().is_multiple_of(16)
        || !call.conv_out.address().addr().is_multiple_of(16)
        || !call.s_scratch.address().addr().is_multiple_of(16)
        || !call.g_scratch.address().addr().is_multiple_of(16)
    {
        return Err(invalid_argument());
    }
    let st = check_range(&call.ssm_state, state_bytes).ok_or_else(invalid_argument)?;
    let co = check_range(&call.conv_out, conv_bytes).ok_or_else(invalid_argument)?;
    let pr = check_range(&call.proj, proj_bytes).ok_or_else(invalid_argument)?;
    let db = check_range(&call.dt_bias, head_bytes).ok_or_else(invalid_argument)?;
    let al = check_range(&call.a_log, head_bytes).ok_or_else(invalid_argument)?;
    let dv = check_range(&call.d, head_bytes).ok_or_else(invalid_argument)?;
    let out = check_range(&call.out, out_bytes).ok_or_else(invalid_argument)?;
    let ss = check_range(&call.s_scratch, s_scr_bytes).ok_or_else(invalid_argument)?;
    let gs = check_range(&call.g_scratch, g_scr_bytes).ok_or_else(invalid_argument)?;
    let nf = check_range(&call.nonfinite, WORD_ALIGN).ok_or_else(invalid_argument)?;
    let apart = st.apart(&out)
        && st.apart(&co)
        && st.apart(&pr)
        && st.apart(&db)
        && st.apart(&al)
        && st.apart(&dv)
        && st.apart(&ss)
        && st.apart(&gs)
        && ss.apart(&gs)
        && ss.apart(&out)
        && ss.apart(&co)
        && ss.apart(&pr)
        && ss.apart(&db)
        && ss.apart(&al)
        && ss.apart(&dv)
        && gs.apart(&out)
        && gs.apart(&co)
        && gs.apart(&pr)
        && gs.apart(&db)
        && gs.apart(&al)
        && gs.apart(&dv)
        && out.apart(&co)
        && out.apart(&pr)
        && nf.apart(&st)
        && nf.apart(&out)
        && nf.apart(&ss)
        && nf.apart(&gs);
    if !apart {
        return Err(invalid_argument());
    }
    let mut stage = STAGE_NONE;
    let code = unsafe {
        mamba_ssd_prefill_raw(
            call.ssm_state.address().cast(),
            state_bytes,
            call.conv_out.address().cast(),
            conv_bytes,
            call.proj.address().cast(),
            proj_bytes,
            call.dt_bias.address().cast(),
            head_bytes,
            call.a_log.address().cast(),
            head_bytes,
            call.d.address().cast(),
            head_bytes,
            call.out.address().cast(),
            out_bytes,
            call.s_scratch.address().cast(),
            s_scr_bytes,
            call.g_scratch.address().cast(),
            g_scr_bytes,
            call.nonfinite.address().cast(),
            call.n_rows,
            call.num_heads,
            call.head_dim,
            call.state_size,
            call.n_groups,
            call.conv_dim,
            call.proj_dim,
            call.time_step_min,
            c_int::from(call.fuse_gate),
            stream.as_ptr(),
            &mut stage,
        )
    };
    checked(code, stage)
}
