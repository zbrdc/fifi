//! Raw FFI to the sequential scan entry of `native/prefill/gdn_scan_seq.cu` (declared in
//! `native/prefill/gdn_scan_seq.h`). Child module of `native/prefill.rs`, so it inherits
//! the `allow(unsafe_code)` of `native.rs`.
//!
//! The kernels are the vendored xavier-qwen per-token math restated in a value-sliced launch
//! with the q/k L2 norms in the ggml form; the wrapper's tests pin both against an f64
//! reference and against the decode kernel. The `form` bits select the Hugging Face rules
//! (grouped key heads, `rsqrt(sum + eps)` L2 norms, sigmoid output gate) per rule.
//!
//! Safety invariants this file relies on:
//! - The launch entry is called only through `CudaContext::launch_on`, on the thread that
//!   owns the context and under the process dispatch guard. It only enqueues the two
//!   kernels (the scan, then the out-gate) and returns; the stream is live for the call.
//! - Every range is a `RawRange`, proved inside a live allocation by `raw_range`. Sizes,
//!   alignment and disjointness (`super::resident::Span`) are proved again here, on the
//!   extents the kernels touch, before the call; the C entry repeats them on the addresses.
//! - The C argument struct is built in one `unsafe` block that cites those checks.
//! - A device allocation outlives the queued work because `inference_cuda_free` synchronizes
//!   the device before `cudaFree`.
//! - The `extern` declaration, the `repr(C)` mirror and every raw pointer are private to
//!   this file. Nothing is re-exported.

use std::ffi::{c_int, c_void};
use std::mem::{offset_of, size_of};

use super::{DeviceFailure, RawRange, RawStream, STAGE_NONE, Span, checked, invalid_argument};

/// Mirror of `inference_cuda_gdn_scan_seq_args` in `gdn_scan_seq.h`, field for field.
#[repr(C)]
struct GdnScanSeqArgsRaw {
    conv: *const c_void,
    proj: *const c_void,
    a: *const c_void,
    dt_bias: *const c_void,
    norm_w: *const c_void,
    state: *mut c_void,
    o_out: *mut c_void,
    status: *mut c_void,
    m: c_int,
    p0: c_int,
    ctx_tokens: c_int,
    conv_ld: c_int,
    ld: c_int,
    z_off: c_int,
    beta_off: c_int,
    alpha_off: c_int,
    n_k_heads: c_int,
    n_v_heads: c_int,
    head_dim: c_int,
    eps: f32,
    form: c_int,
    decay: *const c_void,
    norm_eps: f32,
}

const _: () = assert!(
    size_of::<GdnScanSeqArgsRaw>() == 136
        && offset_of!(GdnScanSeqArgsRaw, conv) == 0
        && offset_of!(GdnScanSeqArgsRaw, state) == 40
        && offset_of!(GdnScanSeqArgsRaw, status) == 56
        && offset_of!(GdnScanSeqArgsRaw, m) == 64
        && offset_of!(GdnScanSeqArgsRaw, p0) == 68
        && offset_of!(GdnScanSeqArgsRaw, ctx_tokens) == 72
        && offset_of!(GdnScanSeqArgsRaw, conv_ld) == 76
        && offset_of!(GdnScanSeqArgsRaw, ld) == 80
        && offset_of!(GdnScanSeqArgsRaw, z_off) == 84
        && offset_of!(GdnScanSeqArgsRaw, n_k_heads) == 96
        && offset_of!(GdnScanSeqArgsRaw, head_dim) == 104
        && offset_of!(GdnScanSeqArgsRaw, eps) == 108
        && offset_of!(GdnScanSeqArgsRaw, form) == 112
        && offset_of!(GdnScanSeqArgsRaw, decay) == 120
        && offset_of!(GdnScanSeqArgsRaw, norm_eps) == 128
);

/// The `INFERENCE_CUDA_GDN_FORM_*` bits of `gdn_scan_seq.h`.
pub(in crate::kernels::cuda) const FORM_GROUPED_HEADS: c_int = 1;
pub(in crate::kernels::cuda) const FORM_ADD_EPS_L2: c_int = 2;
pub(in crate::kernels::cuda) const FORM_SIGMOID_GATE: c_int = 4;
pub(in crate::kernels::cuda) const FORM_CHANNEL_DECAY: c_int = 8;
const FORM_ALL: c_int =
    FORM_GROUPED_HEADS | FORM_ADD_EPS_L2 | FORM_SIGMOID_GATE | FORM_CHANNEL_DECAY;

unsafe extern "C" {
    #[link_name = "inference_cuda_gdn_scan_seq_launch"]
    fn gdn_scan_seq_launch_raw(
        args: *const GdnScanSeqArgsRaw,
        stream: *mut c_void,
        out_stage: *mut c_int,
    ) -> c_int;
}

unsafe extern "C" {
    #[link_name = "inference_cuda_gdn_scan_seq_dev_pos_launch"]
    fn gdn_scan_seq_dev_pos_launch_raw(
        args: *const GdnScanSeqArgsRaw,
        pos_dev: *const c_void,
        stream: *mut c_void,
        out_stage: *mut c_int,
    ) -> c_int;
}

unsafe extern "C" {
    #[link_name = "inference_cuda_gdn_scan_seq_cols_launch"]
    fn gdn_scan_seq_cols_launch_raw(
        args: *const GdnScanSeqArgsRaw,
        stream: *mut c_void,
        out_stage: *mut c_int,
        block_cols: c_int,
    ) -> c_int;
}

unsafe extern "C" {
    #[link_name = "inference_cuda_gdn_scan_chunk_launch"]
    fn gdn_scan_chunk_launch_raw(
        args: *const GdnScanSeqArgsRaw,
        stream: *mut c_void,
        out_stage: *mut c_int,
    ) -> c_int;
}

#[cfg(all(test, feature = "cuda-fault-qualification"))]
unsafe extern "C" {
    #[link_name = "inference_cuda_gdn_scan_chunk_fault_bad_bounds_launch"]
    fn gdn_scan_chunk_fault_bad_bounds_raw(
        args: *const GdnScanSeqArgsRaw,
        stream: *mut c_void,
        out_stage: *mut c_int,
    ) -> c_int;
}

#[cfg(all(test, feature = "cuda-gdn-mutants"))]
unsafe extern "C" {
    #[link_name = "inference_cuda_gdn_scan_seq_cols_bad_bounds_launch"]
    fn gdn_scan_seq_cols_bad_bounds_raw(
        args: *const GdnScanSeqArgsRaw,
        stream: *mut c_void,
        out_stage: *mut c_int,
        block_cols: c_int,
    ) -> c_int;
}

/// Value columns per block that `gdn_scan_seq_cols_k` is instantiated for (`gdn_scan_seq.h`).
pub(in crate::kernels::cuda) const GDN_SCAN_BLOCK_COLS: [usize; 3] = [8, 16, 32];

#[cfg(all(test, feature = "cuda-fault-qualification"))]
unsafe extern "C" {
    #[link_name = "inference_cuda_gdn_scan_seq_fault_bad_bounds_launch"]
    fn gdn_scan_seq_fault_bad_bounds_raw(
        args: *const GdnScanSeqArgsRaw,
        stream: *mut c_void,
        out_stage: *mut c_int,
    ) -> c_int;
}

/// Every integer argument of the launch, already bounded and converted by the wrapper
/// before `launch_on`, so no conversion can fail inside the launch closure.
#[derive(Debug, Clone, Copy)]
pub(in crate::kernels::cuda) struct GdnScanSeqInts {
    pub(in crate::kernels::cuda) m: c_int,
    pub(in crate::kernels::cuda) p0: c_int,
    pub(in crate::kernels::cuda) ctx_tokens: c_int,
    pub(in crate::kernels::cuda) conv_ld: c_int,
    pub(in crate::kernels::cuda) ld: c_int,
    pub(in crate::kernels::cuda) z_off: c_int,
    pub(in crate::kernels::cuda) beta_off: c_int,
    pub(in crate::kernels::cuda) alpha_off: c_int,
    pub(in crate::kernels::cuda) n_k_heads: c_int,
    pub(in crate::kernels::cuda) n_v_heads: c_int,
    pub(in crate::kernels::cuda) head_dim: c_int,
}

/// The input of the `FORM_CHANNEL_DECAY` form: f32 `[m][n_v_heads][128]` decay rows and the eps
/// of the gated output RMSNorm (the q/k L2 norms keep the call's `eps`).
pub(in crate::kernels::cuda) struct DecayRows<'a> {
    pub(in crate::kernels::cuda) rows: RawRange<'a>,
    pub(in crate::kernels::cuda) norm_eps: f32,
}

/// What one scan launch reads and writes: `conv` the conv output rows, `proj` the projection
/// rows (z, beta, alpha), the per-head weights, the in-place `state`, the `o_out` rows
/// (written pre-norm by the scan kernel, rewritten in place by the out-gate kernel), the
/// optional prefill status word, the integers and the form bits.
pub(in crate::kernels::cuda) struct GdnScanSeqRaw<'a> {
    pub(in crate::kernels::cuda) conv: RawRange<'a>,
    pub(in crate::kernels::cuda) proj: RawRange<'a>,
    /// The per-head gates, `Some` exactly when the form has no `FORM_CHANNEL_DECAY` bit.
    pub(in crate::kernels::cuda) a: Option<RawRange<'a>>,
    pub(in crate::kernels::cuda) dt_bias: Option<RawRange<'a>>,
    /// The decay rows, `Some` exactly when the form has the bit.
    pub(in crate::kernels::cuda) decay: Option<DecayRows<'a>>,
    pub(in crate::kernels::cuda) norm_w: RawRange<'a>,
    pub(in crate::kernels::cuda) state: RawRange<'a>,
    pub(in crate::kernels::cuda) o_out: RawRange<'a>,
    pub(in crate::kernels::cuda) status: Option<RawRange<'a>>,
    pub(in crate::kernels::cuda) ints: GdnScanSeqInts,
    pub(in crate::kernels::cuda) eps: f32,
    pub(in crate::kernels::cuda) form: c_int,
}

struct Needs {
    conv: usize,
    proj: usize,
    head_vec: usize,
    decay: usize,
    norm_w: usize,
    state: usize,
    o_out: usize,
}

fn size(n: c_int) -> Result<usize, DeviceFailure> {
    usize::try_from(n).map_err(|_| invalid_argument())
}

fn product(factors: &[usize]) -> Result<usize, DeviceFailure> {
    factors
        .iter()
        .try_fold(1usize, |acc, &factor| acc.checked_mul(factor))
        .ok_or_else(invalid_argument)
}

fn needs(ints: &GdnScanSeqInts) -> Result<Needs, DeviceFailure> {
    let m = size(ints.m)?;
    if m == 0 {
        return Err(invalid_argument());
    }
    let (nk, nv) = (size(ints.n_k_heads)?, size(ints.n_v_heads)?);
    let head_dim = size(ints.head_dim)?;
    let conv_cols = product(&[nk + nk + nv, head_dim])?;
    let z_end = size(ints.z_off)?
        .checked_add(product(&[nv, head_dim])?)
        .ok_or_else(invalid_argument)?;
    let beta_end = size(ints.beta_off)?
        .checked_add(nv)
        .ok_or_else(invalid_argument)?;
    let alpha_end = size(ints.alpha_off)?
        .checked_add(nv)
        .ok_or_else(invalid_argument)?;
    let proj_cols = z_end.max(beta_end).max(alpha_end);
    let proj = product(&[m - 1, size(ints.ld)?])?
        .checked_add(proj_cols)
        .and_then(|floats| floats.checked_mul(4))
        .ok_or_else(invalid_argument)?;
    Ok(Needs {
        conv: product(&[m, conv_cols, 4])?,
        proj,
        head_vec: product(&[nv, 4])?,
        decay: product(&[m, nv, head_dim, 4])?,
        norm_w: product(&[head_dim, 4])?,
        state: product(&[nv, head_dim, head_dim, 4])?,
        o_out: product(&[m, nv, head_dim, 4])?,
    })
}

fn check_scan(io: &GdnScanSeqRaw<'_>) -> Result<(), DeviceFailure> {
    let need = needs(&io.ints)?;
    let channel = io.form & FORM_CHANNEL_DECAY != 0;
    // The per-head gates are read exactly when the form has no decay rows, the decay rows
    // exactly when it has.
    if channel != io.decay.is_some() || channel == (io.a.is_some() || io.dt_bias.is_some()) {
        return Err(invalid_argument());
    }
    let mut reads = vec![
        (&io.conv, need.conv),
        (&io.proj, need.proj),
        (&io.norm_w, need.norm_w),
    ];
    for (range, bytes) in [(&io.a, need.head_vec), (&io.dt_bias, need.head_vec)] {
        if let Some(range) = range {
            reads.push((range, bytes));
        }
    }
    if let Some(decay) = &io.decay {
        reads.push((&decay.rows, need.decay));
    }
    let fits = |range: &RawRange<'_>, bytes: usize| {
        range.bytes() >= bytes && range.offset().is_multiple_of(4)
    };
    let fitted = reads.iter().all(|(range, bytes)| fits(range, *bytes))
        && fits(&io.state, need.state)
        && fits(&io.o_out, need.o_out)
        && io
            .status
            .as_ref()
            .is_none_or(|s| s.bytes() >= 4 && s.offset().is_multiple_of(4));
    let state = Span::of(&io.state, need.state);
    let out = Span::of(&io.o_out, need.o_out);
    let reads: Vec<Span> = reads
        .iter()
        .map(|(range, bytes)| Span::of(range, *bytes))
        .collect();
    let apart = state.apart(&out)
        && reads
            .iter()
            .all(|read| state.apart(read) && out.apart(read))
        && io.status.as_ref().is_none_or(|s| {
            let status = Span::of(s, 4);
            status.apart(&state)
                && status.apart(&out)
                && reads.iter().all(|read| status.apart(read))
        });
    if !(fitted && apart) || io.form & !FORM_ALL != 0 {
        return Err(invalid_argument());
    }
    Ok(())
}

fn c_args(io: &GdnScanSeqRaw<'_>) -> GdnScanSeqArgsRaw {
    GdnScanSeqArgsRaw {
        conv: io.conv.address().cast_const(),
        proj: io.proj.address().cast_const(),
        a: io
            .a
            .as_ref()
            .map_or(std::ptr::null(), |r| r.address().cast_const()),
        dt_bias: io
            .dt_bias
            .as_ref()
            .map_or(std::ptr::null(), |r| r.address().cast_const()),
        norm_w: io.norm_w.address().cast_const(),
        state: io.state.address(),
        o_out: io.o_out.address(),
        status: io
            .status
            .as_ref()
            .map_or(std::ptr::null_mut(), |s| s.address()),
        m: io.ints.m,
        p0: io.ints.p0,
        ctx_tokens: io.ints.ctx_tokens,
        conv_ld: io.ints.conv_ld,
        ld: io.ints.ld,
        z_off: io.ints.z_off,
        beta_off: io.ints.beta_off,
        alpha_off: io.ints.alpha_off,
        n_k_heads: io.ints.n_k_heads,
        n_v_heads: io.ints.n_v_heads,
        head_dim: io.ints.head_dim,
        eps: io.eps,
        form: io.form,
        decay: io
            .decay
            .as_ref()
            .map_or(std::ptr::null(), |d| d.rows.address().cast_const()),
        norm_eps: io.decay.as_ref().map_or(0.0, |d| d.norm_eps),
    }
}

/// Queues the scan kernels on `stream`: the value-sliced sequential scan (the state updated
/// in place, the pre-norm rows written), then the gated output RMSNorm in place on the same
/// rows.
pub(in crate::kernels::cuda) fn gdn_scan_seq_launch(
    stream: &RawStream,
    io: GdnScanSeqRaw<'_>,
) -> Result<(), DeviceFailure> {
    check_scan(&io)?;
    let args = c_args(&io);
    let mut stage = STAGE_NONE;
    // SAFETY: `check_scan` proved every range inside its live allocation, large enough for
    // the call and 4-byte aligned, `state` and `o_out` disjoint from every other range and
    // each other, and the status word disjoint from every range, so each pointer in `args`
    // addresses bytes the kernels may touch; the C entry repeats these checks on the
    // addresses. The allocations stay valid until the queued work finishes because
    // `inference_cuda_free` synchronizes the device first. `args` lives across the call and
    // the entry copies it before returning. `stage` is a live writable `c_int`. `stream` is
    // live for the call.
    let status = unsafe { gdn_scan_seq_launch_raw(&args, stream.as_ptr(), &mut stage) };
    checked(status, stage)
}

fn check_scan_dev_pos(io: &GdnScanSeqRaw<'_>, pos_dev: &RawRange<'_>) -> Result<(), DeviceFailure> {
    check_scan(io)?;
    let need = needs(&io.ints)?;
    if pos_dev.bytes() < 4 || !pos_dev.offset().is_multiple_of(4) {
        return Err(invalid_argument());
    }
    let pos = Span::of(pos_dev, 4);
    let state = Span::of(&io.state, need.state);
    let out = Span::of(&io.o_out, need.o_out);
    let apart = pos.apart(&state)
        && pos.apart(&out)
        && io
            .status
            .as_ref()
            .is_none_or(|s| pos.apart(&Span::of(s, 4)));
    if !apart {
        return Err(invalid_argument());
    }
    Ok(())
}

/// Device-position twin of [`gdn_scan_seq_launch`]: checks `pos_dev` alignment and disjointness
/// from written ranges so the kernels read `*pos_dev` in place of `io.ints.p0`.
pub(in crate::kernels::cuda) fn gdn_scan_seq_dev_pos_launch(
    stream: &RawStream,
    io: GdnScanSeqRaw<'_>,
    pos_dev: RawRange<'_>,
) -> Result<(), DeviceFailure> {
    check_scan_dev_pos(&io, &pos_dev)?;
    let args = c_args(&io);
    let mut stage = STAGE_NONE;
    // SAFETY: as `gdn_scan_seq_launch`; `check_scan_dev_pos` additionally proved `pos_dev` covers
    // at least 4 live bytes, is 4-byte aligned, and stays disjoint from `state`, `o_out`, and
    // `status`; the C entry repeats these checks on the device addresses.
    let status = unsafe {
        gdn_scan_seq_dev_pos_launch_raw(
            &args,
            pos_dev.address().cast_const(),
            stream.as_ptr(),
            &mut stage,
        )
    };
    checked(status, stage)
}

/// The same launch with `gdn_scan_seq_cols_k` owning `block_cols` value columns per block (one of
/// [`GDN_SCAN_BLOCK_COLS`]; the entry refuses any other value). Same checks, same bytes written as
/// [`gdn_scan_seq_launch`].
pub(in crate::kernels::cuda) fn gdn_scan_seq_cols_launch(
    stream: &RawStream,
    io: GdnScanSeqRaw<'_>,
    block_cols: usize,
) -> Result<(), DeviceFailure> {
    check_scan(&io)?;
    if !GDN_SCAN_BLOCK_COLS.contains(&block_cols) || io.form & FORM_CHANNEL_DECAY != 0 {
        return Err(invalid_argument());
    }
    let args = c_args(&io);
    let mut stage = STAGE_NONE;
    // SAFETY: as `gdn_scan_seq_launch`: `check_scan` proved every range inside its live
    // allocation, large enough, 4-byte aligned, and `state` and `o_out` disjoint from every other
    // range; the entry repeats the checks on the addresses. `block_cols` is one of the three
    // instantiated values and the entry refuses any other. `args` lives across the call, `stage`
    // is a live writable `c_int` and `stream` is live for the call.
    let status = unsafe {
        gdn_scan_seq_cols_launch_raw(&args, stream.as_ptr(), &mut stage, block_cols as c_int)
    };
    checked(status, stage)
}

/// Queues the chunk-parallel WY scan (the state updated in place, the pre-norm rows
/// written), then the same gated output RMSNorm in place on the same rows. Same checks and
/// same written bytes as [`gdn_scan_seq_launch`]; the scan values differ from the
/// sequential kernel's only by rounding.
pub(in crate::kernels::cuda) fn gdn_scan_chunk_launch(
    stream: &RawStream,
    io: GdnScanSeqRaw<'_>,
) -> Result<(), DeviceFailure> {
    check_scan(&io)?;
    if io.form & FORM_CHANNEL_DECAY != 0 {
        return Err(invalid_argument());
    }
    let args = c_args(&io);
    let mut stage = STAGE_NONE;
    // SAFETY: as `gdn_scan_seq_launch`: `check_scan` proved every range inside its live
    // allocation, large enough, 4-byte aligned, and `state` and `o_out` disjoint from every
    // other range; the entry repeats the checks on the addresses. `args` lives across the
    // call, `stage` is a live writable `c_int` and `stream` is live for the call.
    let status = unsafe { gdn_scan_chunk_launch_raw(&args, stream.as_ptr(), &mut stage) };
    checked(status, stage)
}

/// The launch of `gdn_scan_seq_cols_k` with a deliberately violated p0 bound, so its own device re-check
/// (no state load, NaN rows, mask 8) is the code under test; every other rule of the call holds.
/// Mutation-test build only.
#[cfg(all(test, feature = "cuda-gdn-mutants"))]
pub(in crate::kernels::cuda) fn gdn_scan_seq_cols_bad_bounds(
    stream: &RawStream,
    io: GdnScanSeqRaw<'_>,
    block_cols: usize,
) -> Result<(), DeviceFailure> {
    check_scan(&io)?;
    if !GDN_SCAN_BLOCK_COLS.contains(&block_cols) {
        return Err(invalid_argument());
    }
    let mut args = c_args(&io);
    args.p0 = io.ints.ctx_tokens; // ctx_tokens + m > ctx_tokens: the violation
    let mut stage = STAGE_NONE;
    // SAFETY: as `gdn_scan_seq_cols_launch`; the guard refuses before any state access and its NaN
    // writes stay inside the proved `o_out` range.
    let status = unsafe {
        gdn_scan_seq_cols_bad_bounds_raw(&args, stream.as_ptr(), &mut stage, block_cols as c_int)
    };
    checked(status, stage)
}

/// Queues the same two kernels with a deliberately violated p0 bound, so the kernels' own
/// device re-check (no state load, NaN rows, mask 8) is the code under test; every other
/// rule of the call holds, so the guard's writes touch valid memory. Qualified fault path
/// only.
#[cfg(all(test, feature = "cuda-fault-qualification"))]
pub(in crate::kernels::cuda) fn gdn_scan_seq_fault_bad_bounds(
    stream: &RawStream,
    io: GdnScanSeqRaw<'_>,
) -> Result<(), DeviceFailure> {
    check_scan(&io)?;
    let mut args = c_args(&io);
    args.p0 = io.ints.ctx_tokens; // ctx_tokens + m > ctx_tokens: the violation
    let mut stage = STAGE_NONE;
    // SAFETY: as `gdn_scan_seq_launch`; the guards refuse before any state access, and the
    // NaN writes stay inside the proved `o_out` range.
    let status = unsafe { gdn_scan_seq_fault_bad_bounds_raw(&args, stream.as_ptr(), &mut stage) };
    checked(status, stage)
}

/// The chunk-parallel twin of [`gdn_scan_seq_fault_bad_bounds`]: the same deliberately
/// violated p0 bound, but against `gdn_scan_chunk_k`, whose device re-check (no state
/// load, NaN of its full (m x kCols) o_out tile per block, mask 8) is the code under test.
/// Qualified fault path only.
#[cfg(all(test, feature = "cuda-fault-qualification"))]
pub(in crate::kernels::cuda) fn gdn_scan_chunk_fault_bad_bounds(
    stream: &RawStream,
    io: GdnScanSeqRaw<'_>,
) -> Result<(), DeviceFailure> {
    check_scan(&io)?;
    let mut args = c_args(&io);
    args.p0 = io.ints.ctx_tokens; // ctx_tokens + m > ctx_tokens: the violation
    let mut stage = STAGE_NONE;
    // SAFETY: as `gdn_scan_chunk_launch`; the guard refuses before any state access, and
    // the NaN sweep stays inside the proved `o_out` range.
    let status = unsafe { gdn_scan_chunk_fault_bad_bounds_raw(&args, stream.as_ptr(), &mut stage) };
    checked(status, stage)
}
