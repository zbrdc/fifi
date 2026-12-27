//! Raw FFI to the sparse-attention deterministic top-K and per-block mass entries of
//! `native/resident/sparse_topk.cu` (declared in `native/resident/sparse_topk.h`). Child module
//! of `native/resident.rs`, so it inherits the `allow(unsafe_code)` of `native.rs`.
//!
//! Safety invariants this file relies on:
//! - The launch entry is called only through `CudaContext::launch_on`, on the thread that owns
//!   the context and under the dispatch guard. It only enqueues.
//! - Every range is a `RawRange`, proved inside a live allocation. Sizes, alignment and
//!   disjointness (`super::Span`) are proved again here, on the extents the kernel touches,
//!   before the call; the C entry repeats the alignment and shape checks on the addresses.
//! - The C argument struct is built in one `unsafe` block that cites those checks.
//! - A device allocation outlives the queued work because `inference_cuda_free` synchronizes the
//!   device before `cudaFree`.
//! - The `extern` declarations, the `repr(C)` mirror and every raw pointer are private to this
//!   file. Nothing is re-exported.
use std::ffi::{c_int, c_void};
use std::mem::{align_of, offset_of, size_of};

use super::{DeviceFailure, RawRange, RawStream, STAGE_NONE, Span, checked, invalid_argument};

/// Mirror of `inference_cuda_sparse_topk_args` in `sparse_topk.h`, field for field.
#[repr(C)]
struct SparseTopkArgsRaw {
    scores: *const c_void,
    indices: *mut c_void,
    counts: *mut c_void,
    pos: *const c_void,
    status: *mut c_void,
    n_kv_head: c_int,
    cells: c_int,
    top_k: c_int,
    sink: c_int,
    recent: c_int,
}

const _: () = assert!(
    size_of::<SparseTopkArgsRaw>() == 64
        && align_of::<SparseTopkArgsRaw>() == 8
        && offset_of!(SparseTopkArgsRaw, scores) == 0
        && offset_of!(SparseTopkArgsRaw, indices) == 8
        && offset_of!(SparseTopkArgsRaw, counts) == 16
        && offset_of!(SparseTopkArgsRaw, pos) == 24
        && offset_of!(SparseTopkArgsRaw, status) == 32
        && offset_of!(SparseTopkArgsRaw, n_kv_head) == 40
);

/// Mirror of `inference_cuda_sparse_block_mass_args` in `sparse_topk.h`, field for field.
#[repr(C)]
struct SparseBlockMassArgsRaw {
    scores: *const c_void,
    block_sums: *mut c_void,
    pos: *const c_void,
    status: *mut c_void,
    n_kv_head: c_int,
    cells: c_int,
    block_tokens: c_int,
    blocks: c_int,
    sink: c_int,
    recent: c_int,
}

const _: () = assert!(
    size_of::<SparseBlockMassArgsRaw>() == 56
        && align_of::<SparseBlockMassArgsRaw>() == 8
        && offset_of!(SparseBlockMassArgsRaw, scores) == 0
        && offset_of!(SparseBlockMassArgsRaw, block_sums) == 8
        && offset_of!(SparseBlockMassArgsRaw, pos) == 16
        && offset_of!(SparseBlockMassArgsRaw, status) == 24
        && offset_of!(SparseBlockMassArgsRaw, n_kv_head) == 32
);

/// Mirror of `inference_cuda_sparse_topk_packed_args` in `sparse_topk.h`, field for field.
#[repr(C)]
struct SparseTopkPackedArgsRaw {
    scores: *const c_void,
    indices: *mut c_void,
    packed_keys: *mut c_void,
    counts: *mut c_void,
    active_blocks: *const c_void,
    status: *mut c_void,
    n_kv_head: c_int,
    blocks: c_int,
    top_k: c_int,
    sink: c_int,
    recent: c_int,
}

const _: () = assert!(
    size_of::<SparseTopkPackedArgsRaw>() == 72
        && align_of::<SparseTopkPackedArgsRaw>() == 8
        && offset_of!(SparseTopkPackedArgsRaw, scores) == 0
        && offset_of!(SparseTopkPackedArgsRaw, indices) == 8
        && offset_of!(SparseTopkPackedArgsRaw, packed_keys) == 16
        && offset_of!(SparseTopkPackedArgsRaw, counts) == 24
        && offset_of!(SparseTopkPackedArgsRaw, active_blocks) == 32
        && offset_of!(SparseTopkPackedArgsRaw, status) == 40
        && offset_of!(SparseTopkPackedArgsRaw, n_kv_head) == 48
);

unsafe extern "C" {
    #[link_name = "inference_cuda_sparse_topk_launch"]
    fn sparse_topk_launch_raw(
        args: *const SparseTopkArgsRaw,
        stream: *mut c_void,
        out_stage: *mut c_int,
    ) -> c_int;

    #[link_name = "inference_cuda_sparse_block_mass_launch"]
    fn sparse_block_mass_launch_raw(
        args: *const SparseBlockMassArgsRaw,
        stream: *mut c_void,
        out_stage: *mut c_int,
    ) -> c_int;

    #[link_name = "inference_cuda_sparse_topk_packed_launch"]
    fn sparse_topk_packed_launch_raw(
        args: *const SparseTopkPackedArgsRaw,
        stream: *mut c_void,
        out_stage: *mut c_int,
    ) -> c_int;
}

/// Every integer argument of the launch, already bounded and converted by the wrapper before
/// `launch_on`, so no conversion can fail inside the launch closure.
#[derive(Debug, Clone, Copy)]
pub(in crate::kernels::cuda) struct SparseTopkInts {
    pub(in crate::kernels::cuda) n_kv_head: c_int,
    pub(in crate::kernels::cuda) cells: c_int,
    pub(in crate::kernels::cuda) top_k: c_int,
    pub(in crate::kernels::cuda) sink: c_int,
    pub(in crate::kernels::cuda) recent: c_int,
}

pub(in crate::kernels::cuda) struct SparseTopkDataRaw<'a> {
    pub(in crate::kernels::cuda) scores: RawRange<'a>,
    pub(in crate::kernels::cuda) indices: RawRange<'a>,
    pub(in crate::kernels::cuda) counts: RawRange<'a>,
    pub(in crate::kernels::cuda) ints: SparseTopkInts,
}

/// Integer arguments of `sparse_block_mass_launch`, bounded before `launch_on`.
#[derive(Debug, Clone, Copy)]
pub(in crate::kernels::cuda) struct SparseBlockMassInts {
    pub(in crate::kernels::cuda) n_kv_head: c_int,
    pub(in crate::kernels::cuda) cells: c_int,
    pub(in crate::kernels::cuda) block_tokens: c_int,
    pub(in crate::kernels::cuda) blocks: c_int,
    pub(in crate::kernels::cuda) sink: c_int,
    pub(in crate::kernels::cuda) recent: c_int,
}

pub(in crate::kernels::cuda) struct SparseBlockMassDataRaw<'a> {
    pub(in crate::kernels::cuda) scores: RawRange<'a>,
    pub(in crate::kernels::cuda) block_sums: RawRange<'a>,
    pub(in crate::kernels::cuda) ints: SparseBlockMassInts,
}

/// Integer arguments of `sparse_topk_packed_launch`, bounded before `launch_on`.
#[derive(Debug, Clone, Copy)]
pub(in crate::kernels::cuda) struct SparseTopkPackedInts {
    pub(in crate::kernels::cuda) n_kv_head: c_int,
    pub(in crate::kernels::cuda) blocks: c_int,
    pub(in crate::kernels::cuda) top_k: c_int,
    pub(in crate::kernels::cuda) sink: c_int,
    pub(in crate::kernels::cuda) recent: c_int,
}

pub(in crate::kernels::cuda) struct SparseTopkPackedDataRaw<'a> {
    pub(in crate::kernels::cuda) scores: RawRange<'a>,
    pub(in crate::kernels::cuda) indices: RawRange<'a>,
    pub(in crate::kernels::cuda) packed_keys: Option<RawRange<'a>>,
    pub(in crate::kernels::cuda) counts: RawRange<'a>,
    pub(in crate::kernels::cuda) ints: SparseTopkPackedInts,
}

/// The entry's device words: the position of the appended token (read; kv_len = *pos + 1) and
/// the status word (mask 4 is OR-ed in on a refused launch).
pub(in crate::kernels::cuda) struct SparseTopkWordsRaw<'a> {
    pub(in crate::kernels::cuda) pos: RawRange<'a>,
    pub(in crate::kernels::cuda) status: RawRange<'a>,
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

fn needs(ints: &SparseTopkInts) -> Result<(usize, usize, usize), DeviceFailure> {
    let (kv_heads, cells) = (size(ints.n_kv_head)?, size(ints.cells)?);
    let row = size(ints.top_k)? + size(ints.sink)? + size(ints.recent)?;
    Ok((
        product(&[kv_heads, cells, 4])?,
        product(&[kv_heads, row, 4])?,
        product(&[kv_heads, 4])?,
    ))
}

fn needs_block_mass(ints: &SparseBlockMassInts) -> Result<(usize, usize), DeviceFailure> {
    let (kv_heads, cells) = (size(ints.n_kv_head)?, size(ints.cells)?);
    let (block_tokens, blocks) = (size(ints.block_tokens)?, size(ints.blocks)?);
    let (_sink, _recent) = (size(ints.sink)?, size(ints.recent)?);
    if kv_heads == 0 || cells == 0 || block_tokens == 0 || block_tokens > cells {
        return Err(invalid_argument());
    }
    if blocks != cells.div_ceil(block_tokens) {
        return Err(invalid_argument());
    }
    Ok((
        product(&[kv_heads, cells, 4])?,
        product(&[kv_heads, blocks, 4])?,
    ))
}

/// Alignment 4: the f32 scores, the u32 index rows, the u32 counts and the device words.
fn fits(range: &RawRange<'_>, need: usize) -> bool {
    range.bytes >= need && range.offset.is_multiple_of(4)
}

fn check_disjoint(written: &[Span], read: &[Span]) -> Result<(), DeviceFailure> {
    for (i, a) in written.iter().enumerate() {
        let apart = written[i + 1..]
            .iter()
            .chain(read.iter())
            .all(|b| a.apart(b));
        if !apart {
            return Err(invalid_argument());
        }
    }
    Ok(())
}

pub(in crate::kernels::cuda) fn sparse_topk_launch(
    stream: &RawStream,
    io: SparseTopkDataRaw<'_>,
    words: SparseTopkWordsRaw<'_>,
) -> Result<(), DeviceFailure> {
    let (scores, indices, counts) = needs(&io.ints)?;
    if !(fits(&io.scores, scores)
        && fits(&io.indices, indices)
        && fits(&io.counts, counts)
        && fits(&words.pos, 4)
        && fits(&words.status, 4))
    {
        return Err(invalid_argument());
    }
    // `indices` and `counts` are the written ranges; `status` is written on a refused launch.
    // Each must be apart from every other range of the call; the reads (`scores`, `pos`) may
    // overlap each other.
    let written = [
        Span::of(&io.indices, indices),
        Span::of(&io.counts, counts),
        Span::of(&words.status, 4),
    ];
    let read = [Span::of(&io.scores, scores), Span::of(&words.pos, 4)];
    check_disjoint(&written, &read)?;
    let ints = io.ints;
    let args = SparseTopkArgsRaw {
        scores: io.scores.address().cast_const(),
        indices: io.indices.address(),
        counts: io.counts.address(),
        pos: words.pos.address().cast_const(),
        status: words.status.address(),
        n_kv_head: ints.n_kv_head,
        cells: ints.cells,
        top_k: ints.top_k,
        sink: ints.sink,
        recent: ints.recent,
    };
    let mut stage = STAGE_NONE;
    // SAFETY: (a) the fit and apart checks above proved every range inside its live allocation,
    // large enough, 4-aligned, and the written `indices` and `counts` extents and `status` word
    // disjoint from every other range, so each pointer in `args` addresses bytes the kernel may
    // touch; the C entry repeats the checks on the addresses. (b) The allocations outlive the
    // queued work because `inference_cuda_free` synchronizes the device before `cudaFree`.
    // (c) `stream` is borrowed from a live `RawStream`. (d) `args` is a live local that the
    // entry reads only during the call. (e) The dispatch guard is held by `launch_on`, the only
    // caller.
    let status = unsafe { sparse_topk_launch_raw(&raw const args, stream.0.as_ptr(), &mut stage) };
    checked(status, stage)
}

pub(in crate::kernels::cuda) fn sparse_block_mass_launch(
    stream: &RawStream,
    io: SparseBlockMassDataRaw<'_>,
    words: SparseTopkWordsRaw<'_>,
) -> Result<(), DeviceFailure> {
    let (scores, block_sums) = needs_block_mass(&io.ints)?;
    if !(fits(&io.scores, scores)
        && fits(&io.block_sums, block_sums)
        && fits(&words.pos, 4)
        && fits(&words.status, 4))
    {
        return Err(invalid_argument());
    }
    let written = [
        Span::of(&io.block_sums, block_sums),
        Span::of(&words.status, 4),
    ];
    let read = [Span::of(&io.scores, scores), Span::of(&words.pos, 4)];
    check_disjoint(&written, &read)?;
    let ints = io.ints;
    let args = SparseBlockMassArgsRaw {
        scores: io.scores.address().cast_const(),
        block_sums: io.block_sums.address(),
        pos: words.pos.address().cast_const(),
        status: words.status.address(),
        n_kv_head: ints.n_kv_head,
        cells: ints.cells,
        block_tokens: ints.block_tokens,
        blocks: ints.blocks,
        sink: ints.sink,
        recent: ints.recent,
    };
    let mut stage = STAGE_NONE;
    // SAFETY: Same fit, alignment, disjointness, allocation lifetime, borrowed stream, local
    // argument struct, and `launch_on` dispatch-guard invariants as `sparse_topk_launch`.
    let status =
        unsafe { sparse_block_mass_launch_raw(&raw const args, stream.0.as_ptr(), &mut stage) };
    checked(status, stage)
}

fn needs_packed(ints: &SparseTopkPackedInts) -> Result<(usize, usize, usize), DeviceFailure> {
    let (kv_heads, blocks, top_k, sink, recent) = (
        size(ints.n_kv_head)?,
        size(ints.blocks)?,
        size(ints.top_k)?,
        size(ints.sink)?,
        size(ints.recent)?,
    );
    if !(1..=64).contains(&kv_heads)
        || !(1..=65_536).contains(&blocks)
        || !(1..=4_096).contains(&top_k)
        || sink.saturating_add(recent) >= blocks
    {
        return Err(invalid_argument());
    }
    let row = top_k + sink + recent;
    Ok((
        product(&[kv_heads, blocks, 4])?,
        product(&[kv_heads, row, 4])?,
        product(&[kv_heads, 4])?,
    ))
}

pub(in crate::kernels::cuda) fn sparse_topk_packed_launch(
    stream: &RawStream,
    io: SparseTopkPackedDataRaw<'_>,
    words: SparseTopkWordsRaw<'_>,
) -> Result<(), DeviceFailure> {
    let (scores, indices, counts) = needs_packed(&io.ints)?;
    if !(fits(&io.scores, scores)
        && fits(&io.indices, indices)
        && io.packed_keys.as_ref().is_none_or(|k| fits(k, indices))
        && fits(&io.counts, counts)
        && fits(&words.pos, 4)
        && fits(&words.status, 4))
    {
        return Err(invalid_argument());
    }
    let mut written = vec![
        Span::of(&io.indices, indices),
        Span::of(&io.counts, counts),
        Span::of(&words.status, 4),
    ];
    if let Some(keys) = io.packed_keys.as_ref() {
        written.push(Span::of(keys, indices));
    }
    let read = [Span::of(&io.scores, scores), Span::of(&words.pos, 4)];
    check_disjoint(&written, &read)?;
    let ints = io.ints;
    let args = SparseTopkPackedArgsRaw {
        scores: io.scores.address().cast_const(),
        indices: io.indices.address(),
        packed_keys: io
            .packed_keys
            .as_ref()
            .map_or(std::ptr::null_mut(), RawRange::address),
        counts: io.counts.address(),
        active_blocks: words.pos.address().cast_const(),
        status: words.status.address(),
        n_kv_head: ints.n_kv_head,
        blocks: ints.blocks,
        top_k: ints.top_k,
        sink: ints.sink,
        recent: ints.recent,
    };
    let mut stage = STAGE_NONE;
    // SAFETY: Same fit, alignment, disjointness, allocation lifetime, borrowed stream, local
    // argument struct, and `launch_on` dispatch-guard invariants as `sparse_topk_launch`.
    let status =
        unsafe { sparse_topk_packed_launch_raw(&raw const args, stream.0.as_ptr(), &mut stage) };
    checked(status, stage)
}

#[cfg(test)]
mod tests {
    use super::{SparseBlockMassArgsRaw, SparseTopkArgsRaw, SparseTopkPackedArgsRaw};
    use std::mem::{align_of, offset_of, size_of};

    #[test]
    fn sparse_topk_argument_layout_pins_the_c_struct() {
        assert_eq!(size_of::<SparseTopkArgsRaw>(), 64);
        assert_eq!(offset_of!(SparseTopkArgsRaw, scores), 0);
        assert_eq!(offset_of!(SparseTopkArgsRaw, counts), 16);
        assert_eq!(offset_of!(SparseTopkArgsRaw, n_kv_head), 40);
        assert_eq!(align_of::<SparseTopkArgsRaw>(), 8);
    }

    #[test]
    fn sparse_block_mass_argument_layout_pins_the_c_struct() {
        assert_eq!(size_of::<SparseBlockMassArgsRaw>(), 56);
        assert_eq!(offset_of!(SparseBlockMassArgsRaw, scores), 0);
        assert_eq!(offset_of!(SparseBlockMassArgsRaw, block_sums), 8);
        assert_eq!(offset_of!(SparseBlockMassArgsRaw, pos), 16);
        assert_eq!(offset_of!(SparseBlockMassArgsRaw, status), 24);
        assert_eq!(offset_of!(SparseBlockMassArgsRaw, n_kv_head), 32);
        assert_eq!(align_of::<SparseBlockMassArgsRaw>(), 8);
    }

    #[test]
    fn sparse_topk_packed_argument_layout_pins_the_c_struct() {
        assert_eq!(size_of::<SparseTopkPackedArgsRaw>(), 72);
        assert_eq!(offset_of!(SparseTopkPackedArgsRaw, scores), 0);
        assert_eq!(offset_of!(SparseTopkPackedArgsRaw, indices), 8);
        assert_eq!(offset_of!(SparseTopkPackedArgsRaw, packed_keys), 16);
        assert_eq!(offset_of!(SparseTopkPackedArgsRaw, counts), 24);
        assert_eq!(offset_of!(SparseTopkPackedArgsRaw, active_blocks), 32);
        assert_eq!(offset_of!(SparseTopkPackedArgsRaw, status), 40);
        assert_eq!(offset_of!(SparseTopkPackedArgsRaw, n_kv_head), 48);
        assert_eq!(align_of::<SparseTopkPackedArgsRaw>(), 8);
    }
}
