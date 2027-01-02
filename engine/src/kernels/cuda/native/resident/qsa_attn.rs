//! Raw FFI to `inference_cuda_qsa_attn_launch` of `native/resident/qsa_attn.cu` (declared in
//! `native/resident/qsa_attn.h`): the sparse decode attention of Qwen3.8 Flash-Next QSA. Child of
//! `native::resident`, so it inherits the `allow(unsafe_code)` of `native.rs`.
//!
//! Safety invariants this file relies on:
//! - Only `CudaContext::launch_on` calls the entry, on the owning thread and under the dispatch
//!   guard. It only enqueues and returns the launch status.
//! - Every range is a `RawRange`, proved inside a live allocation by `RawRange::new`. This file
//!   proves sizes, alignment, and disjointness (`super::Span`) again on the extents the kernels
//!   touch. The C entry repeats the checks on the addresses.
//! - `pos` and `status` may be absent. The entry receives null for an absent argument.
//! - A device allocation outlives the queued work because `inference_cuda_free` synchronizes the
//!   device before `cudaFree`.
//! - The argument struct is a live local that the entry reads only during the call. Its `repr(C)`
//!   mirror is private here and pinned by a `const` assert to the field order of `qsa_attn.h`. No
//!   raw pointer and no unsafe function leaves this module.

use std::ffi::{c_int, c_void};
use std::mem::{offset_of, size_of};

use super::{DeviceFailure, RawRange, RawStream, STAGE_NONE, Span, checked, invalid_argument};
use crate::kernels::cuda::native::resident::qsa_index::{QSA_MAX_M, optional, word_fits};
use crate::kernels::cuda::resident::qsa_attn::{QsaDonorBytes, QsaDonorShape};

/// Limits of `qsa_attn.h`.
pub(crate) const QSA_ATTN_HEAD: usize = 256;
pub(crate) const QSA_ATTN_MAX_GROUP: usize = 32;
pub(crate) const QSA_ATTN_MAX_KV_HEADS: usize = 64;
pub(crate) const QSA_ATTN_MAX_ROWS: usize = (1 << 30) - 1;
pub(crate) const QSA_ATTN_MAX_RATIO: usize = 64;
pub(crate) const QSA_ATTN_MAX_BUDGET: usize = 1 << 24;
pub(crate) const QSA_ATTN_MAX_SPLITS: usize = 128;
/// Floats per split of the scratch: a max, a sum and one partial value per dimension.
pub(crate) const QSA_ATTN_PART_STRIDE: usize = QSA_ATTN_HEAD + 2;

const FLOAT: usize = 4;
const WIDE: usize = 16;
/// One stored key or value of the QSA caches, in bytes.
const F16_ELEMENT: usize = 2;
const F32_ELEMENT: usize = 4;

#[repr(C)]
struct QsaAttnArgsRaw {
    q: *const c_void,
    proj: *const c_void,
    k_cache: *const c_void,
    v_cache: *const c_void,
    chosen: *const c_void,
    pos: *const c_void,
    part: *mut c_void,
    out: *mut c_void,
    status: *mut c_void,
    ld: c_int,
    n_head: c_int,
    n_kv_head: c_int,
    rows: c_int,
    ratio: c_int,
    budget_blocks: c_int,
    max_splits: c_int,
    pos0: c_int,
    scale: f32,
    m: c_int,
    kv_f32: c_int,
}

const _: () = assert!(
    size_of::<QsaAttnArgsRaw>() == 120
        && offset_of!(QsaAttnArgsRaw, status) == 64
        && offset_of!(QsaAttnArgsRaw, ld) == 72
        && offset_of!(QsaAttnArgsRaw, pos0) == 100
        && offset_of!(QsaAttnArgsRaw, scale) == 104
        && offset_of!(QsaAttnArgsRaw, m) == 108
        && offset_of!(QsaAttnArgsRaw, kv_f32) == 112
);

unsafe extern "C" {
    #[link_name = "inference_cuda_qsa_attn_launch"]
    fn qsa_attn_raw(
        args: *const QsaAttnArgsRaw,
        stream: *mut c_void,
        out_stage: *mut c_int,
    ) -> c_int;
    #[cfg_attr(
        not(test),
        expect(dead_code, reason = "staged donor ABI; S4 constructs it")
    )]
    #[link_name = "inference_cuda_qsa_donor_launch"]
    fn qsa_donor_raw(
        args: *const QsaDonorArgsRaw,
        stream: *mut c_void,
        out_stage: *mut c_int,
    ) -> c_int;
}

/// The `repr(C)` mirror of `inference_cuda_qsa_donor_args` in `qsa_attn.h` (#644, S3). It is
/// staged: no entry calls `qsa_donor_raw` until the two-zone kernel lands.
#[cfg_attr(
    not(test),
    expect(dead_code, reason = "staged donor ABI; S4 constructs it")
)]
#[repr(C)]
struct QsaDonorArgsRaw {
    q: *const c_void,
    proj: *const c_void,
    k_own: *const c_void,
    v_own: *const c_void,
    k_donor: *const c_void,
    v_donor: *const c_void,
    chosen: *const c_void,
    pos: *const c_void,
    part: *mut c_void,
    part_donor: *mut c_void,
    donor_out: *mut c_void,
    out: *mut c_void,
    status: *mut c_void,
    m_k: *const c_void,
    m_v_packed: *const c_void,
    dynq_w1: *const c_void,
    dynq_w3: *const c_void,
    dynq_w2: *const c_void,
    dyno_w1: *const c_void,
    dyno_wq: *const c_void,
    dyno_w2: *const c_void,
    ld: c_int,
    n_head: c_int,
    n_kv_head: c_int,
    own_rows: c_int,
    donor_rows: c_int,
    ratio: c_int,
    budget_blocks: c_int,
    max_splits: c_int,
    pos0: c_int,
    window: c_int,
    sink: c_int,
    ring: c_int,
    rank: c_int,
    m: c_int,
    kv_f32: c_int,
    scale: f32,
    use_adapter: c_int,
}

const _: () = assert!(
    size_of::<QsaDonorArgsRaw>() == 240
        && offset_of!(QsaDonorArgsRaw, status) == 96
        && offset_of!(QsaDonorArgsRaw, ld) == 168
        && offset_of!(QsaDonorArgsRaw, pos0) == 200
        && offset_of!(QsaDonorArgsRaw, scale) == 228
        && offset_of!(QsaDonorArgsRaw, use_adapter) == 232
);

/// The geometry of one call. It gives `m` tokens, and `n_head` query heads over `n_kv_head` kv
/// heads of 256. It gives a cache of `rows` positions and blocks of `ratio`. It gives at most
/// `budget_blocks` chosen blocks per token, and `max_splits` splits per kv head and token.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(in crate::kernels::cuda) struct QsaAttnDims {
    pub(in crate::kernels::cuda) m: usize,
    pub(in crate::kernels::cuda) n_head: usize,
    pub(in crate::kernels::cuda) n_kv_head: usize,
    pub(in crate::kernels::cuda) rows: usize,
    pub(in crate::kernels::cuda) ratio: usize,
    pub(in crate::kernels::cuda) budget_blocks: usize,
    pub(in crate::kernels::cuda) max_splits: usize,
}

/// The bytes each range of a call touches. `gates` is the query and gate columns of one projection
/// row. `QsaAttnDims::proj_bytes` gives the extent of all `m` rows.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(in crate::kernels::cuda) struct QsaAttnBytes {
    pub(in crate::kernels::cuda) q: usize,
    pub(in crate::kernels::cuda) gates: usize,
    pub(in crate::kernels::cuda) cache: usize,
    pub(in crate::kernels::cuda) chosen: usize,
    pub(in crate::kernels::cuda) part: usize,
    pub(in crate::kernels::cuda) out: usize,
}

impl QsaAttnDims {
    /// Reports whether every dimension is inside the limits of `qsa_attn.h`.
    pub(in crate::kernels::cuda) fn inside(self) -> bool {
        (1..=QSA_MAX_M).contains(&self.m)
            && (1..=QSA_ATTN_MAX_KV_HEADS).contains(&self.n_kv_head)
            && self.n_head >= self.n_kv_head
            && self.n_head.is_multiple_of(self.n_kv_head)
            && self.n_head / self.n_kv_head <= QSA_ATTN_MAX_GROUP
            && (1..=QSA_ATTN_MAX_ROWS).contains(&self.rows)
            && (1..=QSA_ATTN_MAX_RATIO).contains(&self.ratio)
            && (1..=QSA_ATTN_MAX_BUDGET).contains(&self.budget_blocks)
            && (1..=QSA_ATTN_MAX_SPLITS).contains(&self.max_splits)
    }

    /// The touched bytes, or `None` outside the limits. Inside them nothing overflows: the
    /// largest product is `2^30 * 64 * 256 * 4` bytes. `cache_element` is the size of one stored
    /// key or value: `F16_ELEMENT` or `F32_ELEMENT`.
    pub(in crate::kernels::cuda) fn bytes(self, cache_element: usize) -> Option<QsaAttnBytes> {
        let rows_of = |per_token: usize| self.m * per_token * FLOAT;
        self.inside().then(|| QsaAttnBytes {
            q: rows_of(self.n_head * QSA_ATTN_HEAD),
            gates: self.n_head * 2 * QSA_ATTN_HEAD * FLOAT,
            cache: self.rows * self.n_kv_head * QSA_ATTN_HEAD * cache_element,
            chosen: rows_of(self.budget_blocks),
            part: rows_of(self.n_head * self.max_splits * QSA_ATTN_PART_STRIDE),
            out: rows_of(self.n_head * QSA_ATTN_HEAD),
        })
    }

    /// The extent of `m` projection rows `ld` floats apart, or `None` outside the limits, for an
    /// `ld` past `c_int`, or for a row narrower than the query and gate columns. `ld` is bounded
    /// first, so nothing overflows: the largest product is `2^15 * 2^31 * 4` bytes.
    pub(in crate::kernels::cuda) fn proj_bytes(self, ld: usize) -> Option<usize> {
        let gates = self.bytes(F16_ELEMENT)?.gates;
        c_int::try_from(ld).ok()?;
        (ld * FLOAT >= gates).then(|| (self.m - 1) * ld * FLOAT + gates)
    }

    fn ints(self) -> Option<[c_int; 7]> {
        Some([
            c_int::try_from(self.m).ok()?,
            c_int::try_from(self.n_head).ok()?,
            c_int::try_from(self.n_kv_head).ok()?,
            c_int::try_from(self.rows).ok()?,
            c_int::try_from(self.ratio).ok()?,
            c_int::try_from(self.budget_blocks).ok()?,
            c_int::try_from(self.max_splits).ok()?,
        ])
    }
}

pub(in crate::kernels::cuda) struct QsaAttnRaw<'a> {
    pub(in crate::kernels::cuda) dims: QsaAttnDims,
    pub(in crate::kernels::cuda) ld: usize,
    pub(in crate::kernels::cuda) scale: f32,
    pub(in crate::kernels::cuda) pos0: c_int,
    pub(in crate::kernels::cuda) q: RawRange<'a>,
    pub(in crate::kernels::cuda) proj: RawRange<'a>,
    pub(in crate::kernels::cuda) k_cache: RawRange<'a>,
    pub(in crate::kernels::cuda) v_cache: RawRange<'a>,
    pub(in crate::kernels::cuda) chosen: RawRange<'a>,
    pub(in crate::kernels::cuda) pos: Option<RawRange<'a>>,
    pub(in crate::kernels::cuda) part: RawRange<'a>,
    pub(in crate::kernels::cuda) out: RawRange<'a>,
    pub(in crate::kernels::cuda) status: Option<RawRange<'a>>,
    /// Reports whether the caches hold f32 keys and values (`kv_f32` of `qsa_attn.h`).
    pub(in crate::kernels::cuda) kv_f32: bool,
}

fn check_attn(call: &QsaAttnRaw<'_>) -> Result<QsaAttnBytes, DeviceFailure> {
    let need = call
        .dims
        .bytes(if call.kv_f32 {
            F32_ELEMENT
        } else {
            F16_ELEMENT
        })
        .ok_or_else(invalid_argument)?;
    let proj = call.dims.proj_bytes(call.ld).ok_or_else(invalid_argument)?;
    let sized = call.q.fits(need.q, WIDE)
        && call.proj.fits(proj, FLOAT)
        && call.k_cache.fits(need.cache, WIDE)
        && call.v_cache.fits(need.cache, WIDE)
        && call.chosen.fits(need.chosen, FLOAT)
        && call.part.fits(need.part, FLOAT)
        && call.out.fits(need.out, FLOAT)
        && word_fits(&call.pos)
        && word_fits(&call.status);
    let mut written = vec![
        Span::of(&call.part, need.part),
        Span::of(&call.out, need.out),
    ];
    written.extend(call.status.as_ref().map(|range| Span::of(range, FLOAT)));
    let mut read = vec![
        Span::of(&call.q, need.q),
        Span::of(&call.proj, proj),
        Span::of(&call.k_cache, need.cache),
        Span::of(&call.v_cache, need.cache),
        Span::of(&call.chosen, need.chosen),
    ];
    read.extend(call.pos.as_ref().map(|range| Span::of(range, FLOAT)));
    if !(call.scale.is_finite() && sized && Span::written_apart(&written, &read)) {
        return Err(invalid_argument());
    }
    Ok(need)
}

/// Queues the split and combine kernels on `stream`.
pub(in crate::kernels::cuda) fn qsa_attn_launch(
    stream: &RawStream,
    call: QsaAttnRaw<'_>,
) -> Result<(), DeviceFailure> {
    check_attn(&call)?;
    let [m, n_head, n_kv_head, rows, ratio, budget_blocks, max_splits] =
        call.dims.ints().ok_or_else(invalid_argument)?;
    let args = QsaAttnArgsRaw {
        q: call.q.address().cast_const(),
        proj: call.proj.address().cast_const(),
        k_cache: call.k_cache.address().cast_const(),
        v_cache: call.v_cache.address().cast_const(),
        chosen: call.chosen.address().cast_const(),
        pos: optional(&call.pos).cast_const(),
        part: call.part.address(),
        out: call.out.address(),
        status: optional(&call.status),
        ld: c_int::try_from(call.ld).map_err(|_| invalid_argument())?,
        n_head,
        n_kv_head,
        rows,
        ratio,
        budget_blocks,
        max_splits,
        pos0: call.pos0,
        scale: call.scale,
        m,
        kv_f32: c_int::from(call.kv_f32),
    };
    let mut stage = STAGE_NONE;
    // SAFETY: `check_attn` proved every range inside its live allocation (`RawRange::new`), large
    // enough for the call, aligned (16 bytes for q and the caches, 4 for the rest), and every
    // written range (part, out, status) apart from the other written ranges and from every read
    // range; the entry checks the addresses again. The allocations outlive the queued work
    // (`inference_cuda_free` synchronizes first). `args` is a live local that the entry reads
    // only during the call, `stream` is live, and `stage` is a writable c_int.
    let status = unsafe { qsa_attn_raw(&raw const args, stream.0.as_ptr(), &mut stage) };
    checked(status, stage)
}

/// The staged raw call of the two-zone donor entry (`inference_cuda_qsa_donor_args`). No executor
/// builds one yet. S3c device parity tests and S4 construct it.
#[cfg_attr(
    not(test),
    expect(dead_code, reason = "staged donor call; S4 constructs it")
)]
pub(in crate::kernels::cuda) struct QsaDonorRaw<'a> {
    pub(in crate::kernels::cuda) shape: QsaDonorShape,
    pub(in crate::kernels::cuda) ld: usize,
    pub(in crate::kernels::cuda) scale: f32,
    pub(in crate::kernels::cuda) cache_element: usize,
    pub(in crate::kernels::cuda) q: RawRange<'a>,
    pub(in crate::kernels::cuda) proj: RawRange<'a>,
    pub(in crate::kernels::cuda) k_own: RawRange<'a>,
    pub(in crate::kernels::cuda) v_own: RawRange<'a>,
    pub(in crate::kernels::cuda) k_donor: RawRange<'a>,
    pub(in crate::kernels::cuda) v_donor: RawRange<'a>,
    pub(in crate::kernels::cuda) chosen: RawRange<'a>,
    pub(in crate::kernels::cuda) pos: Option<RawRange<'a>>,
    pub(in crate::kernels::cuda) part: RawRange<'a>,
    pub(in crate::kernels::cuda) part_donor: RawRange<'a>,
    pub(in crate::kernels::cuda) donor_out: RawRange<'a>,
    pub(in crate::kernels::cuda) out: RawRange<'a>,
    pub(in crate::kernels::cuda) status: Option<RawRange<'a>>,
}

#[cfg_attr(
    not(test),
    expect(dead_code, reason = "staged donor call; S4 constructs it")
)]
fn check_donor(call: &QsaDonorRaw<'_>) -> Result<QsaDonorBytes, DeviceFailure> {
    if call.cache_element != F16_ELEMENT && call.cache_element != F32_ELEMENT {
        return Err(invalid_argument());
    }
    if call.ld < call.shape.n_head * 2 * QSA_ATTN_HEAD || c_int::try_from(call.ld).is_err() {
        return Err(invalid_argument());
    }
    let need = call
        .shape
        .bytes(call.cache_element)
        .ok_or_else(invalid_argument)?;
    let proj = (call.shape.m - 1)
        .checked_mul(call.ld)
        .and_then(|v| v.checked_add(call.shape.n_head * 2 * QSA_ATTN_HEAD))
        .and_then(|v| v.checked_mul(FLOAT))
        .ok_or_else(invalid_argument)?;
    let sized = call.q.fits(need.q, WIDE)
        && call.proj.fits(proj, FLOAT)
        && call.k_own.fits(need.own_cache, WIDE)
        && call.v_own.fits(need.own_cache, WIDE)
        && call.k_donor.fits(need.donor_cache, WIDE)
        && call.v_donor.fits(need.donor_cache, WIDE)
        && call.chosen.fits(need.chosen, FLOAT)
        && call.part.fits(need.part, FLOAT)
        && call.part_donor.fits(need.part, FLOAT)
        && call.donor_out.fits(need.donor_out, FLOAT)
        && call.out.fits(need.out, FLOAT)
        && word_fits(&call.pos)
        && word_fits(&call.status);
    let mut written = vec![
        Span::of(&call.part, need.part),
        Span::of(&call.part_donor, need.part),
        Span::of(&call.donor_out, need.donor_out),
        Span::of(&call.out, need.out),
    ];
    written.extend(call.status.as_ref().map(|r| Span::of(r, FLOAT)));
    let mut read = vec![
        Span::of(&call.q, need.q),
        Span::of(&call.proj, proj),
        Span::of(&call.k_own, need.own_cache),
        Span::of(&call.v_own, need.own_cache),
        Span::of(&call.k_donor, need.donor_cache),
        Span::of(&call.v_donor, need.donor_cache),
        Span::of(&call.chosen, need.chosen),
    ];
    read.extend(call.pos.as_ref().map(|r| Span::of(r, FLOAT)));
    if !(call.scale.is_finite() && sized && Span::written_apart(&written, &read)) {
        return Err(invalid_argument());
    }
    Ok(need)
}

/// Queues the split, donor reduce and two-zone combine kernels on `stream`. Staged: no executor
/// caller until S4, and `use_adapter == 0` until S3d.
#[cfg_attr(
    not(test),
    expect(dead_code, reason = "staged two-zone entry; S4 constructs it")
)]
pub(in crate::kernels::cuda) fn qsa_donor_launch(
    stream: &RawStream,
    call: QsaDonorRaw<'_>,
) -> Result<(), DeviceFailure> {
    check_donor(&call)?;
    let s = call.shape;
    let int = |v: usize| c_int::try_from(v).map_err(|_| invalid_argument());
    let args = QsaDonorArgsRaw {
        q: call.q.address().cast_const(),
        proj: call.proj.address().cast_const(),
        k_own: call.k_own.address().cast_const(),
        v_own: call.v_own.address().cast_const(),
        k_donor: call.k_donor.address().cast_const(),
        v_donor: call.v_donor.address().cast_const(),
        chosen: call.chosen.address().cast_const(),
        pos: optional(&call.pos).cast_const(),
        part: call.part.address(),
        part_donor: call.part_donor.address(),
        donor_out: call.donor_out.address(),
        out: call.out.address(),
        status: optional(&call.status),
        m_k: std::ptr::null(),
        m_v_packed: std::ptr::null(),
        dynq_w1: std::ptr::null(),
        dynq_w3: std::ptr::null(),
        dynq_w2: std::ptr::null(),
        dyno_w1: std::ptr::null(),
        dyno_wq: std::ptr::null(),
        dyno_w2: std::ptr::null(),
        ld: int(call.ld)?,
        n_head: int(s.n_head)?,
        n_kv_head: int(s.n_kv_head)?,
        own_rows: int(s.sink + s.ring_capacity)?,
        donor_rows: int(s.donor_rows)?,
        ratio: int(s.ratio)?,
        budget_blocks: int(s.budget_blocks)?,
        max_splits: int(s.max_splits)?,
        pos0: 0,
        window: int(s.window)?,
        sink: int(s.sink)?,
        ring: int(s.ring_capacity)?,
        rank: int(s.rank)?,
        m: int(s.m)?,
        kv_f32: c_int::from(call.cache_element == F32_ELEMENT),
        scale: call.scale,
        use_adapter: 0,
    };
    let mut stage = STAGE_NONE;
    // SAFETY: `check_donor` proved every range inside its live allocation (`RawRange::new`), large
    // enough for the D7 bytes, aligned (16 bytes for q and the caches, 4 for the rest), and every
    // written range (part, part_donor, donor_out, out, status) apart from the other written ranges
    // and from every read range. The adapter pointers are null and use_adapter is 0 as required by
    // the native validator. The C entry checks the addresses again. The allocations outlive
    // the queued work (`inference_cuda_free` synchronizes first). `args` is a live local that the
    // entry reads only during the call, `stream` is live, and `stage` is a writable c_int.
    let status = unsafe { qsa_donor_raw(&raw const args, stream.0.as_ptr(), &mut stage) };
    checked(status, stage)
}
