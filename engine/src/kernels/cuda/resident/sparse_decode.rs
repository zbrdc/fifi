//! Safe launch wrapper of the sparse-attention decode over the SELECTED cells only. These cells
//! are the union of the top-K picks, the sink cells, and the recent window written by
//! [`CudaContext::sparse_topk`]. The kernel follows the exact Q8 arithmetic of the production
//! decode (`attn_decode_q8.cu`). It reads int8 codes with one fp16 scale per 32 values, dequantized
//! in registers as `f32(scale) * code`. It pre-scales q once and computes f32 `fmaf` dots in the
//! production fixed order, with 64-cell tiles under an online softmax. Sparsity changes
//! which tokens are attended, never how Q8 attention computes over them.
//!
//! [`CudaContext::sparse_decode`] queues one kernel and returns. It queues a single block of 256
//! threads per KV head, with one warp per query head (the production GQA mapping
//! `out[kvh * G + g]`). The call allocates nothing, copies nothing, and never synchronizes. The
//! kernel normalizes `out` per head (`acc / l`). A zero count writes zeros, not NaN.
//!
//! The selection is trusted as a SET. `sparse_topk` guarantees the picked range is disjoint from
//! sinks and the recent window, so no token contributes twice. The device words decide the rest,
//! under the poison rule. The kernel checks this head's `counts[head]` and every `indices[head][i]`
//! against `row` and `cells` BEFORE any write, block-uniformly. A divergent early return in front
//! of a barrier is undefined. A violation writes nothing except mask 4 OR-ed into the status word.
//! `count > row` is refused, never truncated. Range validity of the physical cell is all this
//! proves. The selection owns logical-position identity (paging, prefix restore), and its tests pin
//! that identity.
//!
//! Every argument is checked here, before any native call, mirroring the `valid_args` function of
//! `sparse_decode.cu`. Thus the native entry cannot return `INVALID_ARGUMENT` (which would latch
//! the backend). Local rules carry the tag `sparse_decode: <rule>`. `require_fit`
//! and `require_apart` refuse size, alignment, and overlap with their own texts.
use std::ffi::c_int;

use super::sparse_topk::{MAX_CELLS, MAX_N_KV_HEAD, MAX_TOP_K};
use crate::EngError;
use crate::kernels::cuda::context::{Claim, CudaContext, DeviceRange, DeviceStream, require_fit};
use crate::kernels::cuda::native::resident::sparse_decode::{
    SparseDecodeDataRaw, SparseDecodeInts, SparseDecodeSplitDataRaw, sparse_decode_launch,
    sparse_decode_score_ordered_launch, sparse_decode_split_launch,
    sparse_decode_split_score_ordered_launch,
};

pub(crate) const SPARSE_DECODE_MAX_SPLITS: usize = 128;

/// Exact byte size of the split-K partial scratch buffer for `sparse_decode_split`:
/// `n_head * splits * (head_dim + 2) * 4`, matching `attn_q8_part_bytes_for(1, n_head, head_dim, splits)`.
pub(crate) fn sparse_decode_part_bytes(
    n_head: usize,
    head_dim: usize,
    splits: usize,
) -> Result<usize, EngError> {
    head_dim
        .checked_add(2)
        .and_then(|v| v.checked_mul(4))
        .and_then(|v| v.checked_mul(splits))
        .and_then(|v| v.checked_mul(n_head))
        .ok_or_else(|| rule("part buffer size overflow"))
}

/// Geometry of one sparse-decode launch. It sets `n_kv_head` KV heads and `n_head` query heads
/// (`n_head / n_kv_head` per KV head). That ratio is 1 to 8 for `head_dim = 256`, or 1 to 16 for
/// `head_dim = 128`. `head_dim` is 128 or 256, with `cells` plane cells per head. It also holds
/// `row`, the indices capacity per head (`top_k + sink + recent` of the selection), and the
/// production attention `scale`.
#[derive(Debug, Clone, Copy)]
pub(crate) struct SparseDecodeShape {
    pub(crate) n_kv_head: usize,
    pub(crate) n_head: usize,
    pub(crate) head_dim: usize,
    pub(crate) cells: usize,
    pub(crate) row: usize,
    pub(crate) scale: f32,
}

impl SparseDecodeShape {
    pub(crate) fn code_bytes(&self) -> usize {
        self.n_kv_head
            .saturating_mul(self.cells)
            .saturating_mul(self.head_dim)
    }

    pub(crate) fn scale_bytes(&self) -> usize {
        self.n_kv_head
            .saturating_mul(self.cells)
            .saturating_mul(self.head_dim / 32)
            .saturating_mul(2)
    }

    pub(crate) fn index_bytes(&self) -> usize {
        self.n_kv_head.saturating_mul(self.row).saturating_mul(4)
    }

    pub(crate) fn q_out_bytes(&self) -> usize {
        self.n_head.saturating_mul(self.head_dim).saturating_mul(4)
    }

    pub(crate) fn count_bytes(&self) -> usize {
        self.n_kv_head.saturating_mul(4)
    }
}

/// The nine data ranges of one sparse-decode launch. All are device ranges of this context.
///
/// - `q`: f32 `[n_head][head_dim]`, one decode token, unscaled (`scale` applies inside),
///   16-byte aligned.
/// - `k_codes`/`v_codes`: int8 `[n_kv_head][cells][head_dim]`, 4-byte aligned.
/// - `k_scales`/`v_scales`: fp16 bits u16 `[n_kv_head][cells][head_dim / 32]`, 2-byte aligned.
/// - `indices`: u32 `[n_kv_head][row]` and `counts`: u32 `[n_kv_head]` (the `sparse_topk`
///   output), 4-byte aligned.
/// - `out`: f32 `[n_head * head_dim]`, 16-byte aligned (written).
/// - `status`: one i32 word (mask 4 is OR-ed in on a refused launch).
pub(crate) struct SparseDecodeData<'b> {
    pub(crate) q: DeviceRange<'b>,
    pub(crate) k_codes: DeviceRange<'b>,
    pub(crate) k_scales: DeviceRange<'b>,
    pub(crate) v_codes: DeviceRange<'b>,
    pub(crate) v_scales: DeviceRange<'b>,
    pub(crate) indices: DeviceRange<'b>,
    pub(crate) counts: DeviceRange<'b>,
    pub(crate) out: DeviceRange<'b>,
    /// Optional sigmoid gate `[n_head][2 * head_dim]` f32 (the production `proj` view). `None`
    /// leaves the output ungated.
    pub(crate) proj: Option<DeviceRange<'b>>,
    pub(crate) status: DeviceRange<'b>,
}

fn rule(detail: &str) -> EngError {
    EngError::BadRequest(format!("sparse_decode: {detail}"))
}

/// Post-synchronize interpretation of the status word. Bit 2 (mask 4,
/// `INFERENCE_CUDA_STATUS_INVALID_STEP_STATE`) means at least one head refused its selection
/// (per-head refusal). The whole result is then unusable, and the caller takes the dense Q8
/// fallback. A zero word is the only good outcome. Counts of zero under a zero word are the
/// legitimate empty selection (zeros out). Reading `out` or `counts` without this check conflates
/// an invalid selection with an empty one. Such a read silently substitutes an empty attention set
/// for an invalid one.
pub(crate) fn status_refused(word: u32) -> bool {
    word & 4 != 0
}

fn to_int(value: usize) -> Result<c_int, EngError> {
    c_int::try_from(value).map_err(|_| rule(&format!("an integer is {value}, above i32::MAX")))
}

fn check_shape(shape: &SparseDecodeShape) -> Result<SparseDecodeInts, EngError> {
    if !(1..=MAX_N_KV_HEAD).contains(&shape.n_kv_head) {
        return Err(rule(&format!(
            "n_kv_head is {}, not 1 to {MAX_N_KV_HEAD}",
            shape.n_kv_head
        )));
    }
    if !shape.n_head.is_multiple_of(shape.n_kv_head) {
        return Err(rule(&format!(
            "n_head {} is not a multiple of n_kv_head {}",
            shape.n_head, shape.n_kv_head
        )));
    }
    if shape.head_dim != 128 && shape.head_dim != 256 {
        return Err(rule(&format!(
            "head_dim is {}, not 128 or 256",
            shape.head_dim
        )));
    }
    let max_per_head = if shape.head_dim == 128 { 16 } else { 8 };
    let per_head = shape.n_head / shape.n_kv_head;
    if !(1..=max_per_head).contains(&per_head) {
        return Err(rule(&format!(
            "n_head / n_kv_head is {per_head}, not 1 to {max_per_head} for head_dim {}",
            shape.head_dim
        )));
    }
    if !(1..=MAX_CELLS).contains(&shape.cells) {
        return Err(rule(&format!(
            "cells is {}, not 1 to {MAX_CELLS}",
            shape.cells
        )));
    }
    if !(1..=MAX_TOP_K).contains(&shape.row) {
        return Err(rule(&format!("row is {}, not 1 to {MAX_TOP_K}", shape.row)));
    }
    Ok(SparseDecodeInts {
        n_kv_head: to_int(shape.n_kv_head)?,
        n_head: to_int(shape.n_head)?,
        head_dim: to_int(shape.head_dim)?,
        cells: to_int(shape.cells)?,
        row: to_int(shape.row)?,
        scale: shape.scale,
    })
}

impl CudaContext {
    /// Queues the sparse-attention decode of `data` on `stream`. One block of 256 threads per KV
    /// head attends over this head's selected indices at length `counts[head]`. The indices hold
    /// picks ascending, then sinks, then the recent window. Returns after queuing the kernel. `out`
    /// is valid after the stream drained.
    ///
    /// The device words are authoritative. A count above `row`, or any index at or above `cells`,
    /// makes the launch write nothing except mask 4 OR-ed into the status word. The host takes the
    /// dense fallback instead of launching then.
    ///
    /// Returns `BadRequest`, before any native call and with the backend unchanged, for a buffer
    /// or stream of another context or a freed buffer. It also refuses a shape the kernel refuses,
    /// or a range that is too short or misaligned. It refuses a written range that overlaps another
    /// range of the call.
    #[cfg_attr(
        not(test),
        allow(
            dead_code,
            reason = "direct standard entry retained for unit tests; runtime callers use sparse_decode_dispatch"
        )
    )]
    pub(crate) fn sparse_decode(
        &self,
        stream: &DeviceStream,
        shape: SparseDecodeShape,
        data: SparseDecodeData<'_>,
    ) -> Result<(), EngError> {
        self.sparse_decode_with_mode(stream, shape, data, false)
    }

    /// Queues the opt-in score-ordered online-softmax variant of [`Self::sparse_decode`].
    ///
    /// Skips online-softmax rescaling on tiles whose maximum does not exceed the running maximum
    /// and falls back to exact rescaling on tiles that raise it.
    #[cfg_attr(
        not(test),
        allow(
            dead_code,
            reason = "direct score-ordered entry retained for unit tests; runtime callers use sparse_decode_dispatch"
        )
    )]
    pub(crate) fn sparse_decode_score_ordered(
        &self,
        stream: &DeviceStream,
        shape: SparseDecodeShape,
        data: SparseDecodeData<'_>,
    ) -> Result<(), EngError> {
        self.sparse_decode_with_mode(stream, shape, data, true)
    }

    /// Dispatches [`Self::sparse_decode`] or its score-ordered variant from a resolved flag.
    pub(crate) fn sparse_decode_dispatch(
        &self,
        stream: &DeviceStream,
        shape: SparseDecodeShape,
        data: SparseDecodeData<'_>,
        score_ordered: bool,
    ) -> Result<(), EngError> {
        self.sparse_decode_with_mode(stream, shape, data, score_ordered)
    }

    fn sparse_decode_with_mode(
        &self,
        stream: &DeviceStream,
        shape: SparseDecodeShape,
        data: SparseDecodeData<'_>,
        score_ordered: bool,
    ) -> Result<(), EngError> {
        self.ensure_usable()?;
        let ints = check_shape(&shape)?;
        let (codes, scales, indices, q_out, counts) = (
            shape.code_bytes(),
            shape.scale_bytes(),
            shape.index_bytes(),
            shape.q_out_bytes(),
            shape.count_bytes(),
        );
        require_fit("q", &data.q, q_out, 16)?;
        require_fit("k_codes", &data.k_codes, codes, 4)?;
        require_fit("k_scales", &data.k_scales, scales, 2)?;
        require_fit("v_codes", &data.v_codes, codes, 4)?;
        require_fit("v_scales", &data.v_scales, scales, 2)?;
        require_fit("indices", &data.indices, indices, 4)?;
        require_fit("counts", &data.counts, counts, 4)?;
        require_fit("out", &data.out, q_out, 16)?;
        require_fit("status", &data.status, 4, 4)?;
        let gate = shape.n_head * 2 * shape.head_dim * 4;
        if let Some(proj) = data.proj.as_ref() {
            require_fit("proj", proj, gate, 4)?;
        }
        // The written ranges (`out`, and `status` on a refused launch) must be apart from
        // every range of the call; the reads may overlap each other.
        let written = [
            Claim::of("out", &data.out, q_out),
            Claim::of("status", &data.status, 4),
        ];
        let mut read = vec![
            Claim::of("q", &data.q, q_out),
            Claim::of("k_codes", &data.k_codes, codes),
            Claim::of("k_scales", &data.k_scales, scales),
            Claim::of("v_codes", &data.v_codes, codes),
            Claim::of("v_scales", &data.v_scales, scales),
            Claim::of("indices", &data.indices, indices),
            Claim::of("counts", &data.counts, counts),
        ];
        if let Some(proj) = data.proj.as_ref() {
            read.push(Claim::of("proj", proj, gate));
        }
        Claim::require_written_apart(&written, &read)?;
        let raw = SparseDecodeDataRaw {
            q: self.raw_range(&data.q)?,
            k_codes: self.raw_range(&data.k_codes)?,
            k_scales: self.raw_range(&data.k_scales)?,
            v_codes: self.raw_range(&data.v_codes)?,
            v_scales: self.raw_range(&data.v_scales)?,
            indices: self.raw_range(&data.indices)?,
            counts: self.raw_range(&data.counts)?,
            out: self.raw_range(&data.out)?,
            proj: data.proj.as_ref().map(|p| self.raw_range(p)).transpose()?,
            status: self.raw_range(&data.status)?,
            ints,
        };
        self.launch_on(stream, move |raw_stream| {
            if score_ordered {
                sparse_decode_score_ordered_launch(raw_stream, raw)
            } else {
                sparse_decode_launch(raw_stream, raw)
            }
        })
    }

    /// Split-K sparse-attention decode: launches `n_kv_head * splits` partial blocks (256 threads
    /// each) writing per-head `(acc, m, l)` into `part`, followed by a deterministic fixed-order
    /// combine kernel (`n_head` blocks of `head_dim` threads).
    #[cfg_attr(
        not(test),
        allow(
            dead_code,
            reason = "direct standard split entry retained for unit tests; runtime callers use sparse_decode_split_dispatch"
        )
    )]
    pub(crate) fn sparse_decode_split(
        &self,
        stream: &DeviceStream,
        shape: SparseDecodeShape,
        splits: usize,
        part: DeviceRange<'_>,
        data: SparseDecodeData<'_>,
    ) -> Result<(), EngError> {
        self.sparse_decode_split_with_mode(stream, shape, splits, part, data, false)
    }

    /// Queues the opt-in score-ordered online-softmax variant of [`Self::sparse_decode_split`].
    #[cfg_attr(
        not(test),
        allow(
            dead_code,
            reason = "direct score-ordered split entry retained for unit tests; runtime callers use sparse_decode_split_dispatch"
        )
    )]
    pub(crate) fn sparse_decode_split_score_ordered(
        &self,
        stream: &DeviceStream,
        shape: SparseDecodeShape,
        splits: usize,
        part: DeviceRange<'_>,
        data: SparseDecodeData<'_>,
    ) -> Result<(), EngError> {
        self.sparse_decode_split_with_mode(stream, shape, splits, part, data, true)
    }

    /// Dispatches [`Self::sparse_decode_split`] or its score-ordered variant from a resolved flag.
    pub(crate) fn sparse_decode_split_dispatch(
        &self,
        stream: &DeviceStream,
        shape: SparseDecodeShape,
        splits: usize,
        part: DeviceRange<'_>,
        data: SparseDecodeData<'_>,
        score_ordered: bool,
    ) -> Result<(), EngError> {
        self.sparse_decode_split_with_mode(stream, shape, splits, part, data, score_ordered)
    }

    fn sparse_decode_split_with_mode(
        &self,
        stream: &DeviceStream,
        shape: SparseDecodeShape,
        splits: usize,
        part: DeviceRange<'_>,
        data: SparseDecodeData<'_>,
        score_ordered: bool,
    ) -> Result<(), EngError> {
        self.ensure_usable()?;
        if !(1..=SPARSE_DECODE_MAX_SPLITS).contains(&splits) {
            return Err(rule(&format!(
                "splits is {splits}, not 1 to {SPARSE_DECODE_MAX_SPLITS}"
            )));
        }
        let ints = check_shape(&shape)?;
        let splits_i32 = to_int(splits)?;
        let part_bytes = sparse_decode_part_bytes(shape.n_head, shape.head_dim, splits)?;
        let (codes, scales, indices, q_out, counts) = (
            shape.code_bytes(),
            shape.scale_bytes(),
            shape.index_bytes(),
            shape.q_out_bytes(),
            shape.count_bytes(),
        );
        require_fit("q", &data.q, q_out, 16)?;
        require_fit("k_codes", &data.k_codes, codes, 4)?;
        require_fit("k_scales", &data.k_scales, scales, 2)?;
        require_fit("v_codes", &data.v_codes, codes, 4)?;
        require_fit("v_scales", &data.v_scales, scales, 2)?;
        require_fit("indices", &data.indices, indices, 4)?;
        require_fit("counts", &data.counts, counts, 4)?;
        require_fit("part", &part, part_bytes, 4)?;
        require_fit("out", &data.out, q_out, 16)?;
        require_fit("status", &data.status, 4, 4)?;
        let gate = shape.n_head * 2 * shape.head_dim * 4;
        if let Some(proj) = data.proj.as_ref() {
            require_fit("proj", proj, gate, 4)?;
        }
        let written = [
            Claim::of("part", &part, part_bytes),
            Claim::of("out", &data.out, q_out),
            Claim::of("status", &data.status, 4),
        ];
        let mut read = vec![
            Claim::of("q", &data.q, q_out),
            Claim::of("k_codes", &data.k_codes, codes),
            Claim::of("k_scales", &data.k_scales, scales),
            Claim::of("v_codes", &data.v_codes, codes),
            Claim::of("v_scales", &data.v_scales, scales),
            Claim::of("indices", &data.indices, indices),
            Claim::of("counts", &data.counts, counts),
        ];
        if let Some(proj) = data.proj.as_ref() {
            read.push(Claim::of("proj", proj, gate));
        }
        Claim::require_written_apart(&written, &read)?;
        let raw = SparseDecodeSplitDataRaw {
            q: self.raw_range(&data.q)?,
            k_codes: self.raw_range(&data.k_codes)?,
            k_scales: self.raw_range(&data.k_scales)?,
            v_codes: self.raw_range(&data.v_codes)?,
            v_scales: self.raw_range(&data.v_scales)?,
            indices: self.raw_range(&data.indices)?,
            counts: self.raw_range(&data.counts)?,
            part: self.raw_range(&part)?,
            out: self.raw_range(&data.out)?,
            proj: data.proj.as_ref().map(|p| self.raw_range(p)).transpose()?,
            status: self.raw_range(&data.status)?,
            splits: splits_i32,
            ints,
        };
        self.launch_on(stream, move |raw_stream| {
            if score_ordered {
                sparse_decode_split_score_ordered_launch(raw_stream, raw)
            } else {
                sparse_decode_split_launch(raw_stream, raw)
            }
        })
    }
}

#[cfg(all(test, feature = "native-cuda"))]
mod tests;

#[cfg(test)]
mod status_tests {
    use super::status_refused;

    #[test]
    fn only_bit_2_means_refused() {
        assert!(!status_refused(0), "a zero word is the only good outcome");
        assert!(status_refused(4), "mask 4 alone is a refusal");
        assert!(status_refused(5), "mask 4 sticks with other bits");
        assert!(!status_refused(1), "other status bits are not refusals");
    }
}
