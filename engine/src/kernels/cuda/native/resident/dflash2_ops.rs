//! Raw FFI to `native/resident/dflash2_ops.cu` (declared in `native/resident/dflash2_ops.h`).
//!
//! Safety invariants:
//! - Every `RawRange` is proved in-bounds by `RawRange::new`. Each launch wrapper re-checks exact
//!   byte sizes, 4-byte alignment, and read/write disjointness via `Span::apart` before calling
//!   into the native entry; the C++ entry repeats these checks on the raw addresses.
//! - Launches only enqueue work on `stream`; allocations stay live until queued work drains
//!   because `inference_cuda_free` synchronizes the device first.
//! - No raw pointer and no unsafe function leaves this module.

use std::ffi::{c_int, c_void};
use std::mem::offset_of;

use super::{DeviceFailure, RawRange, RawStream, STAGE_NONE, Span, checked, invalid_argument};

const F32: usize = size_of::<f32>();

#[repr(C)]
struct RmsNormArgsRepr {
    x: *const f32,
    w: *const f32,
    y: *mut f32,
    rows: c_int,
    width: c_int,
    group_len: c_int,
    eps: f32,
}

#[repr(C)]
struct RopeArgsRepr {
    x: *mut f32,
    rows: c_int,
    n_heads: c_int,
    head_dim: c_int,
    pos_start: c_int,
    theta: f32,
}

#[repr(C)]
struct ConvArgsRepr {
    x: *const f32,
    d: *const f32,
    base: *const f32,
    out: *mut f32,
    rows: c_int,
    hidden: c_int,
    ck: c_int,
    group_size: c_int,
    side: c_int,
    accumulate: c_int,
}

#[repr(C)]
struct KvAppendArgsRepr {
    src: *const f32,
    ring: *mut f32,
    n_new: c_int,
    kv_width: c_int,
    cap: c_int,
    write_pos: c_int,
}

#[repr(C)]
struct AttendArgsRepr {
    q: *const f32,
    ctx_k: *const f32,
    ctx_v: *const f32,
    draft_k: *const f32,
    draft_v: *const f32,
    out: *mut f32,
    m: c_int,
    ctx_len: c_int,
    ring_start: c_int,
    cap: c_int,
    heads_q: c_int,
    heads_kv: c_int,
    head_dim: c_int,
    causal: c_int,
    sliding: c_int,
    sliding_window: c_int,
}

#[repr(C)]
struct SwigluArgsRepr {
    gate: *mut f32,
    up: *const f32,
    n: c_int,
}

#[repr(C)]
struct SliceColsArgsRepr {
    src: *const f32,
    dst: *mut f32,
    rows: c_int,
    full_cols: c_int,
    col_start: c_int,
    chunk_cols: c_int,
}

#[repr(C)]
struct AddInplaceArgsRepr {
    dst: *mut f32,
    src: *const f32,
    n: c_int,
}

const _: () = assert!(
    size_of::<RmsNormArgsRepr>() == 40
        && offset_of!(RmsNormArgsRepr, x) == 0
        && offset_of!(RmsNormArgsRepr, w) == 8
        && offset_of!(RmsNormArgsRepr, y) == 16
        && offset_of!(RmsNormArgsRepr, rows) == 24
        && offset_of!(RmsNormArgsRepr, width) == 28
        && offset_of!(RmsNormArgsRepr, group_len) == 32
        && offset_of!(RmsNormArgsRepr, eps) == 36
);
const _: () = assert!(
    size_of::<RopeArgsRepr>() == 32
        && offset_of!(RopeArgsRepr, x) == 0
        && offset_of!(RopeArgsRepr, rows) == 8
        && offset_of!(RopeArgsRepr, n_heads) == 12
        && offset_of!(RopeArgsRepr, head_dim) == 16
        && offset_of!(RopeArgsRepr, pos_start) == 20
        && offset_of!(RopeArgsRepr, theta) == 24
);
const _: () = assert!(
    size_of::<ConvArgsRepr>() == 56
        && offset_of!(ConvArgsRepr, x) == 0
        && offset_of!(ConvArgsRepr, d) == 8
        && offset_of!(ConvArgsRepr, base) == 16
        && offset_of!(ConvArgsRepr, out) == 24
        && offset_of!(ConvArgsRepr, rows) == 32
        && offset_of!(ConvArgsRepr, hidden) == 36
        && offset_of!(ConvArgsRepr, ck) == 40
        && offset_of!(ConvArgsRepr, group_size) == 44
        && offset_of!(ConvArgsRepr, side) == 48
        && offset_of!(ConvArgsRepr, accumulate) == 52
);
const _: () = assert!(
    size_of::<KvAppendArgsRepr>() == 32
        && offset_of!(KvAppendArgsRepr, src) == 0
        && offset_of!(KvAppendArgsRepr, ring) == 8
        && offset_of!(KvAppendArgsRepr, n_new) == 16
        && offset_of!(KvAppendArgsRepr, kv_width) == 20
        && offset_of!(KvAppendArgsRepr, cap) == 24
        && offset_of!(KvAppendArgsRepr, write_pos) == 28
);
const _: () = assert!(
    size_of::<AttendArgsRepr>() == 88
        && offset_of!(AttendArgsRepr, q) == 0
        && offset_of!(AttendArgsRepr, ctx_k) == 8
        && offset_of!(AttendArgsRepr, ctx_v) == 16
        && offset_of!(AttendArgsRepr, draft_k) == 24
        && offset_of!(AttendArgsRepr, draft_v) == 32
        && offset_of!(AttendArgsRepr, out) == 40
        && offset_of!(AttendArgsRepr, m) == 48
        && offset_of!(AttendArgsRepr, ctx_len) == 52
        && offset_of!(AttendArgsRepr, ring_start) == 56
        && offset_of!(AttendArgsRepr, cap) == 60
        && offset_of!(AttendArgsRepr, heads_q) == 64
        && offset_of!(AttendArgsRepr, heads_kv) == 68
        && offset_of!(AttendArgsRepr, head_dim) == 72
        && offset_of!(AttendArgsRepr, causal) == 76
        && offset_of!(AttendArgsRepr, sliding) == 80
        && offset_of!(AttendArgsRepr, sliding_window) == 84
);
const _: () = assert!(
    size_of::<SwigluArgsRepr>() == 24
        && offset_of!(SwigluArgsRepr, gate) == 0
        && offset_of!(SwigluArgsRepr, up) == 8
        && offset_of!(SwigluArgsRepr, n) == 16
);
const _: () = assert!(
    size_of::<SliceColsArgsRepr>() == 32
        && offset_of!(SliceColsArgsRepr, src) == 0
        && offset_of!(SliceColsArgsRepr, dst) == 8
        && offset_of!(SliceColsArgsRepr, rows) == 16
        && offset_of!(SliceColsArgsRepr, full_cols) == 20
        && offset_of!(SliceColsArgsRepr, col_start) == 24
        && offset_of!(SliceColsArgsRepr, chunk_cols) == 28
);
const _: () = assert!(
    size_of::<AddInplaceArgsRepr>() == 24
        && offset_of!(AddInplaceArgsRepr, dst) == 0
        && offset_of!(AddInplaceArgsRepr, src) == 8
        && offset_of!(AddInplaceArgsRepr, n) == 16
);

unsafe extern "C" {
    #[link_name = "inference_cuda_dflash2_rmsnorm_launch"]
    fn rmsnorm_raw(
        args: *const RmsNormArgsRepr,
        stream: *mut c_void,
        out_stage: *mut c_int,
    ) -> c_int;
    #[link_name = "inference_cuda_dflash2_rope_launch"]
    fn rope_raw(args: *const RopeArgsRepr, stream: *mut c_void, out_stage: *mut c_int) -> c_int;
    #[link_name = "inference_cuda_dflash2_conv_launch"]
    fn conv_raw(args: *const ConvArgsRepr, stream: *mut c_void, out_stage: *mut c_int) -> c_int;
    #[link_name = "inference_cuda_dflash2_kv_append_launch"]
    fn kv_append_raw(
        args: *const KvAppendArgsRepr,
        stream: *mut c_void,
        out_stage: *mut c_int,
    ) -> c_int;
    #[link_name = "inference_cuda_dflash2_attend_launch"]
    fn attend_raw(args: *const AttendArgsRepr, stream: *mut c_void, out_stage: *mut c_int)
    -> c_int;
    #[link_name = "inference_cuda_dflash2_swiglu_launch"]
    fn swiglu_raw(args: *const SwigluArgsRepr, stream: *mut c_void, out_stage: *mut c_int)
    -> c_int;
    #[link_name = "inference_cuda_dflash2_slice_cols_launch"]
    fn slice_cols_raw(
        args: *const SliceColsArgsRepr,
        stream: *mut c_void,
        out_stage: *mut c_int,
    ) -> c_int;
    #[link_name = "inference_cuda_dflash2_add_inplace_launch"]
    fn add_inplace_raw(
        args: *const AddInplaceArgsRepr,
        stream: *mut c_void,
        out_stage: *mut c_int,
    ) -> c_int;
}

fn to_i32(v: usize) -> Result<c_int, DeviceFailure> {
    c_int::try_from(v).map_err(|_| invalid_argument())
}

fn fit4(r: &RawRange<'_>, bytes: usize) -> bool {
    r.offset.is_multiple_of(F32) && r.bytes >= bytes
}

pub(in crate::kernels::cuda) struct Dflash2RmsNormRaw<'a> {
    pub(in crate::kernels::cuda) x: RawRange<'a>,
    pub(in crate::kernels::cuda) w: RawRange<'a>,
    pub(in crate::kernels::cuda) y: RawRange<'a>,
    pub(in crate::kernels::cuda) rows: usize,
    pub(in crate::kernels::cuda) width: usize,
    pub(in crate::kernels::cuda) group_len: usize,
    pub(in crate::kernels::cuda) eps: f32,
}

pub(in crate::kernels::cuda) fn rmsnorm_launch(
    stream: &RawStream,
    call: &Dflash2RmsNormRaw<'_>,
) -> Result<(), DeviceFailure> {
    if call.rows == 0
        || call.width == 0
        || call.group_len == 0
        || !call.width.is_multiple_of(call.group_len)
        || !call.eps.is_finite()
        || call.eps <= 0.0
    {
        return Err(invalid_argument());
    }
    let xy_bytes = call
        .rows
        .checked_mul(call.width)
        .and_then(|n| n.checked_mul(F32))
        .ok_or_else(invalid_argument)?;
    let w_bytes = call
        .group_len
        .checked_mul(F32)
        .ok_or_else(invalid_argument)?;
    let same = call.x.address() == call.y.address();
    let y_span = Span::of(&call.y, xy_bytes);
    if !fit4(&call.x, xy_bytes)
        || !fit4(&call.w, w_bytes)
        || !fit4(&call.y, xy_bytes)
        || !y_span.apart(&Span::of(&call.w, w_bytes))
        || (!same && !y_span.apart(&Span::of(&call.x, xy_bytes)))
    {
        return Err(invalid_argument());
    }
    let args = RmsNormArgsRepr {
        x: call.x.address().cast_const().cast::<f32>(),
        w: call.w.address().cast_const().cast::<f32>(),
        y: call.y.address().cast::<f32>(),
        rows: to_i32(call.rows)?,
        width: to_i32(call.width)?,
        group_len: to_i32(call.group_len)?,
        eps: call.eps,
    };
    let mut stage = STAGE_NONE;
    // SAFETY: ranges are proved in-bounds, 4-byte aligned, and non-overlapping (or exact alias
    // for in-place norm); stream is live.
    let status = unsafe { rmsnorm_raw(&args, stream.0.as_ptr(), &mut stage) };
    checked(status, stage)
}

pub(in crate::kernels::cuda) struct Dflash2RopeRaw<'a> {
    pub(in crate::kernels::cuda) x: RawRange<'a>,
    pub(in crate::kernels::cuda) rows: usize,
    pub(in crate::kernels::cuda) n_heads: usize,
    pub(in crate::kernels::cuda) head_dim: usize,
    pub(in crate::kernels::cuda) pos_start: usize,
    pub(in crate::kernels::cuda) theta: f32,
}

pub(in crate::kernels::cuda) fn rope_launch(
    stream: &RawStream,
    call: &Dflash2RopeRaw<'_>,
) -> Result<(), DeviceFailure> {
    if call.rows == 0
        || call.n_heads == 0
        || call.head_dim == 0
        || !call.head_dim.is_multiple_of(2)
        || !call.theta.is_finite()
        || call.theta <= 0.0
    {
        return Err(invalid_argument());
    }
    let bytes = call
        .rows
        .checked_mul(call.n_heads)
        .and_then(|n| n.checked_mul(call.head_dim))
        .and_then(|n| n.checked_mul(F32))
        .ok_or_else(invalid_argument)?;
    if !fit4(&call.x, bytes) {
        return Err(invalid_argument());
    }
    let args = RopeArgsRepr {
        x: call.x.address().cast::<f32>(),
        rows: to_i32(call.rows)?,
        n_heads: to_i32(call.n_heads)?,
        head_dim: to_i32(call.head_dim)?,
        pos_start: to_i32(call.pos_start)?,
        theta: call.theta,
    };
    let mut stage = STAGE_NONE;
    // SAFETY: `x` is proved in-bounds and 4-byte aligned; stream is live.
    let status = unsafe { rope_raw(&args, stream.0.as_ptr(), &mut stage) };
    checked(status, stage)
}

pub(in crate::kernels::cuda) struct Dflash2ConvRaw<'a> {
    pub(in crate::kernels::cuda) x: RawRange<'a>,
    pub(in crate::kernels::cuda) d: RawRange<'a>,
    pub(in crate::kernels::cuda) base: RawRange<'a>,
    pub(in crate::kernels::cuda) out: RawRange<'a>,
    pub(in crate::kernels::cuda) rows: usize,
    pub(in crate::kernels::cuda) hidden: usize,
    pub(in crate::kernels::cuda) ck: usize,
    pub(in crate::kernels::cuda) group_size: usize,
    pub(in crate::kernels::cuda) side: usize,
    pub(in crate::kernels::cuda) accumulate: bool,
}

pub(in crate::kernels::cuda) fn conv_launch(
    stream: &RawStream,
    call: &Dflash2ConvRaw<'_>,
) -> Result<(), DeviceFailure> {
    if call.rows == 0
        || call.hidden == 0
        || call.ck == 0
        || call.group_size == 0
        || !call.hidden.is_multiple_of(call.group_size)
        || call.side > 1
    {
        return Err(invalid_argument());
    }
    let groups = call.hidden / call.group_size;
    let x_bytes = call
        .rows
        .checked_mul(call.hidden)
        .and_then(|n| n.checked_mul(F32))
        .ok_or_else(invalid_argument)?;
    let d_bytes = call
        .rows
        .checked_mul(2)
        .and_then(|n| n.checked_mul(call.ck))
        .and_then(|n| n.checked_mul(groups))
        .and_then(|n| n.checked_mul(F32))
        .ok_or_else(invalid_argument)?;
    let base_bytes = 2usize
        .checked_mul(call.ck)
        .and_then(|n| n.checked_mul(call.hidden))
        .and_then(|n| n.checked_mul(F32))
        .ok_or_else(invalid_argument)?;
    let out_span = Span::of(&call.out, x_bytes);
    if !fit4(&call.x, x_bytes)
        || !fit4(&call.d, d_bytes)
        || !fit4(&call.base, base_bytes)
        || !fit4(&call.out, x_bytes)
        || !out_span.apart(&Span::of(&call.x, x_bytes))
        || !out_span.apart(&Span::of(&call.d, d_bytes))
        || !out_span.apart(&Span::of(&call.base, base_bytes))
    {
        return Err(invalid_argument());
    }
    let args = ConvArgsRepr {
        x: call.x.address().cast_const().cast::<f32>(),
        d: call.d.address().cast_const().cast::<f32>(),
        base: call.base.address().cast_const().cast::<f32>(),
        out: call.out.address().cast::<f32>(),
        rows: to_i32(call.rows)?,
        hidden: to_i32(call.hidden)?,
        ck: to_i32(call.ck)?,
        group_size: to_i32(call.group_size)?,
        side: to_i32(call.side)?,
        accumulate: c_int::from(call.accumulate),
    };
    let mut stage = STAGE_NONE;
    // SAFETY: all ranges are in-bounds, 4-byte aligned, and `out` is disjoint from inputs.
    let status = unsafe { conv_raw(&args, stream.0.as_ptr(), &mut stage) };
    checked(status, stage)
}

pub(in crate::kernels::cuda) struct Dflash2KvAppendRaw<'a> {
    pub(in crate::kernels::cuda) src: RawRange<'a>,
    pub(in crate::kernels::cuda) ring: RawRange<'a>,
    pub(in crate::kernels::cuda) n_new: usize,
    pub(in crate::kernels::cuda) kv_width: usize,
    pub(in crate::kernels::cuda) cap: usize,
    pub(in crate::kernels::cuda) write_pos: usize,
}

pub(in crate::kernels::cuda) fn kv_append_launch(
    stream: &RawStream,
    call: &Dflash2KvAppendRaw<'_>,
) -> Result<(), DeviceFailure> {
    if call.n_new == 0
        || call.kv_width == 0
        || call.cap == 0
        || call.n_new > call.cap
        || call.write_pos >= call.cap
    {
        return Err(invalid_argument());
    }
    let src_bytes = call
        .n_new
        .checked_mul(call.kv_width)
        .and_then(|n| n.checked_mul(F32))
        .ok_or_else(invalid_argument)?;
    let ring_bytes = call
        .cap
        .checked_mul(call.kv_width)
        .and_then(|n| n.checked_mul(F32))
        .ok_or_else(invalid_argument)?;
    if !fit4(&call.src, src_bytes)
        || !fit4(&call.ring, ring_bytes)
        || !Span::of(&call.ring, ring_bytes).apart(&Span::of(&call.src, src_bytes))
    {
        return Err(invalid_argument());
    }
    let args = KvAppendArgsRepr {
        src: call.src.address().cast_const().cast::<f32>(),
        ring: call.ring.address().cast::<f32>(),
        n_new: to_i32(call.n_new)?,
        kv_width: to_i32(call.kv_width)?,
        cap: to_i32(call.cap)?,
        write_pos: to_i32(call.write_pos)?,
    };
    let mut stage = STAGE_NONE;
    // SAFETY: `src` and `ring` are proved in-bounds, 4-byte aligned, and disjoint.
    let status = unsafe { kv_append_raw(&args, stream.0.as_ptr(), &mut stage) };
    checked(status, stage)
}

pub(in crate::kernels::cuda) struct Dflash2AttendRaw<'a> {
    pub(in crate::kernels::cuda) q: RawRange<'a>,
    pub(in crate::kernels::cuda) ctx_k: RawRange<'a>,
    pub(in crate::kernels::cuda) ctx_v: RawRange<'a>,
    pub(in crate::kernels::cuda) draft_k: RawRange<'a>,
    pub(in crate::kernels::cuda) draft_v: RawRange<'a>,
    pub(in crate::kernels::cuda) out: RawRange<'a>,
    pub(in crate::kernels::cuda) m: usize,
    pub(in crate::kernels::cuda) ctx_len: usize,
    pub(in crate::kernels::cuda) ring_start: usize,
    pub(in crate::kernels::cuda) cap: usize,
    pub(in crate::kernels::cuda) heads_q: usize,
    pub(in crate::kernels::cuda) heads_kv: usize,
    pub(in crate::kernels::cuda) head_dim: usize,
    pub(in crate::kernels::cuda) causal: bool,
    pub(in crate::kernels::cuda) sliding: bool,
    pub(in crate::kernels::cuda) sliding_window: usize,
}

pub(in crate::kernels::cuda) fn attend_launch(
    stream: &RawStream,
    call: &Dflash2AttendRaw<'_>,
) -> Result<(), DeviceFailure> {
    if call.m == 0
        || call.cap == 0
        || call.ctx_len > call.cap
        || call.ring_start >= call.cap
        || call.heads_q == 0
        || call.heads_kv == 0
        || !call.heads_q.is_multiple_of(call.heads_kv)
        || call.head_dim == 0
        || call.head_dim > 512
        || (call.sliding && call.sliding_window == 0)
    {
        return Err(invalid_argument());
    }
    let q_bytes = call
        .m
        .checked_mul(call.heads_q)
        .and_then(|n| n.checked_mul(call.head_dim))
        .and_then(|n| n.checked_mul(F32))
        .ok_or_else(invalid_argument)?;
    let ctx_bytes = call
        .cap
        .checked_mul(call.heads_kv)
        .and_then(|n| n.checked_mul(call.head_dim))
        .and_then(|n| n.checked_mul(F32))
        .ok_or_else(invalid_argument)?;
    let dkv_bytes = call
        .m
        .checked_mul(call.heads_kv)
        .and_then(|n| n.checked_mul(call.head_dim))
        .and_then(|n| n.checked_mul(F32))
        .ok_or_else(invalid_argument)?;
    let out_span = Span::of(&call.out, q_bytes);
    if !fit4(&call.q, q_bytes)
        || !fit4(&call.ctx_k, ctx_bytes)
        || !fit4(&call.ctx_v, ctx_bytes)
        || !fit4(&call.draft_k, dkv_bytes)
        || !fit4(&call.draft_v, dkv_bytes)
        || !fit4(&call.out, q_bytes)
        || !out_span.apart(&Span::of(&call.q, q_bytes))
        || !out_span.apart(&Span::of(&call.ctx_k, ctx_bytes))
        || !out_span.apart(&Span::of(&call.ctx_v, ctx_bytes))
        || !out_span.apart(&Span::of(&call.draft_k, dkv_bytes))
        || !out_span.apart(&Span::of(&call.draft_v, dkv_bytes))
    {
        return Err(invalid_argument());
    }
    let args = AttendArgsRepr {
        q: call.q.address().cast_const().cast::<f32>(),
        ctx_k: call.ctx_k.address().cast_const().cast::<f32>(),
        ctx_v: call.ctx_v.address().cast_const().cast::<f32>(),
        draft_k: call.draft_k.address().cast_const().cast::<f32>(),
        draft_v: call.draft_v.address().cast_const().cast::<f32>(),
        out: call.out.address().cast::<f32>(),
        m: to_i32(call.m)?,
        ctx_len: to_i32(call.ctx_len)?,
        ring_start: to_i32(call.ring_start)?,
        cap: to_i32(call.cap)?,
        heads_q: to_i32(call.heads_q)?,
        heads_kv: to_i32(call.heads_kv)?,
        head_dim: to_i32(call.head_dim)?,
        causal: c_int::from(call.causal),
        sliding: c_int::from(call.sliding),
        sliding_window: to_i32(call.sliding_window)?,
    };
    let mut stage = STAGE_NONE;
    // SAFETY: all ranges are in-bounds, 4-byte aligned, and `out` is disjoint from all inputs.
    let status = unsafe { attend_raw(&args, stream.0.as_ptr(), &mut stage) };
    checked(status, stage)
}

pub(in crate::kernels::cuda) struct Dflash2SwigluRaw<'a> {
    pub(in crate::kernels::cuda) gate: RawRange<'a>,
    pub(in crate::kernels::cuda) up: RawRange<'a>,
    pub(in crate::kernels::cuda) n: usize,
}

pub(in crate::kernels::cuda) fn swiglu_launch(
    stream: &RawStream,
    call: &Dflash2SwigluRaw<'_>,
) -> Result<(), DeviceFailure> {
    if call.n == 0 {
        return Err(invalid_argument());
    }
    let bytes = call.n.checked_mul(F32).ok_or_else(invalid_argument)?;
    if !fit4(&call.gate, bytes)
        || !fit4(&call.up, bytes)
        || !Span::of(&call.gate, bytes).apart(&Span::of(&call.up, bytes))
    {
        return Err(invalid_argument());
    }
    let args = SwigluArgsRepr {
        gate: call.gate.address().cast::<f32>(),
        up: call.up.address().cast_const().cast::<f32>(),
        n: to_i32(call.n)?,
    };
    let mut stage = STAGE_NONE;
    // SAFETY: `gate` and `up` are proved in-bounds, 4-byte aligned, and disjoint.
    let status = unsafe { swiglu_raw(&args, stream.0.as_ptr(), &mut stage) };
    checked(status, stage)
}

pub(in crate::kernels::cuda) struct Dflash2SliceColsRaw<'a> {
    pub(in crate::kernels::cuda) src: RawRange<'a>,
    pub(in crate::kernels::cuda) dst: RawRange<'a>,
    pub(in crate::kernels::cuda) rows: usize,
    pub(in crate::kernels::cuda) full_cols: usize,
    pub(in crate::kernels::cuda) col_start: usize,
    pub(in crate::kernels::cuda) chunk_cols: usize,
}

pub(in crate::kernels::cuda) fn slice_cols_launch(
    stream: &RawStream,
    call: &Dflash2SliceColsRaw<'_>,
) -> Result<(), DeviceFailure> {
    if call.rows == 0
        || call.full_cols == 0
        || call.chunk_cols == 0
        || call
            .col_start
            .checked_add(call.chunk_cols)
            .is_none_or(|e| e > call.full_cols)
    {
        return Err(invalid_argument());
    }
    let src_bytes = call
        .rows
        .checked_mul(call.full_cols)
        .and_then(|n| n.checked_mul(F32))
        .ok_or_else(invalid_argument)?;
    let dst_bytes = call
        .rows
        .checked_mul(call.chunk_cols)
        .and_then(|n| n.checked_mul(F32))
        .ok_or_else(invalid_argument)?;
    if !fit4(&call.src, src_bytes)
        || !fit4(&call.dst, dst_bytes)
        || !Span::of(&call.dst, dst_bytes).apart(&Span::of(&call.src, src_bytes))
    {
        return Err(invalid_argument());
    }
    let args = SliceColsArgsRepr {
        src: call.src.address().cast_const().cast::<f32>(),
        dst: call.dst.address().cast::<f32>(),
        rows: to_i32(call.rows)?,
        full_cols: to_i32(call.full_cols)?,
        col_start: to_i32(call.col_start)?,
        chunk_cols: to_i32(call.chunk_cols)?,
    };
    let mut stage = STAGE_NONE;
    // SAFETY: `src` and `dst` are proved in-bounds, 4-byte aligned, and disjoint.
    let status = unsafe { slice_cols_raw(&args, stream.0.as_ptr(), &mut stage) };
    checked(status, stage)
}

pub(in crate::kernels::cuda) struct Dflash2AddInplaceRaw<'a> {
    pub(in crate::kernels::cuda) dst: RawRange<'a>,
    pub(in crate::kernels::cuda) src: RawRange<'a>,
    pub(in crate::kernels::cuda) n: usize,
}

pub(in crate::kernels::cuda) fn add_inplace_launch(
    stream: &RawStream,
    call: &Dflash2AddInplaceRaw<'_>,
) -> Result<(), DeviceFailure> {
    if call.n == 0 {
        return Err(invalid_argument());
    }
    let bytes = call.n.checked_mul(F32).ok_or_else(invalid_argument)?;
    if !fit4(&call.dst, bytes)
        || !fit4(&call.src, bytes)
        || !Span::of(&call.dst, bytes).apart(&Span::of(&call.src, bytes))
    {
        return Err(invalid_argument());
    }
    let args = AddInplaceArgsRepr {
        dst: call.dst.address().cast::<f32>(),
        src: call.src.address().cast_const().cast::<f32>(),
        n: to_i32(call.n)?,
    };
    let mut stage = STAGE_NONE;
    // SAFETY: `dst` and `src` are proved in-bounds, 4-byte aligned, and disjoint.
    let status = unsafe { add_inplace_raw(&args, stream.0.as_ptr(), &mut stage) };
    checked(status, stage)
}
