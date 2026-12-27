//! Safe launch wrapper of the sparse-attention deterministic top-K: turns the relevance scores
//! of [`CudaContext::sparse_score`] into the selected index list of the sparse KV path, per KV
//! head — the `top_k` largest candidate scores ranked by value descending with ties broken by
//! ascending index (the radix-select rule of `sparse_reference.rs::deterministic_top_k`),
//! followed by the sink cells and the recent window, each ascending; `counts[head]` holds the
//! written row length `min(top_k, candidates) + sink + recent`.
//!
//! [`CudaContext::sparse_topk`] queues one kernel on a [`DeviceStream`] and returns; it
//! allocates nothing, copies nothing and never synchronizes.
//!
//! The decode entry's `pos` word (`StepParams.pos`) is authoritative: the selected kv length is
//! `*pos + 1`. A word outside `0..cells` - or a kv length that leaves no candidate
//! (`*pos + 1 <= sink + recent`) - is refused on the device: nothing is written and mask 4 is
//! OR-ed into the status word. The host takes the dense fallback instead of launching then.
//!
//! Scores are the softmax masses of `sparse_score` (finite, non-negative); the kernel ranks
//! their bit patterns, so a negative or NaN score would rank above +inf - garbage in, garbage
//! out, no mask. Every argument is checked here, before any native call, mirroring the
//! `valid_args` function of `sparse_topk.cu`, so the native entry cannot return
//! `INVALID_ARGUMENT` (which would latch the backend). Local rules carry the tag
//! `sparse_topk: <rule>`; size, alignment and overlap are refused by `require_fit` and
//! `require_apart` with their own texts.
use std::ffi::c_int;

use crate::EngError;
use crate::kernels::cuda::context::{
    Claim, CudaContext, DeviceRange, DeviceStream, require_apart, require_fit,
};
use crate::kernels::cuda::native::resident::sparse_topk::{
    SparseBlockMassDataRaw, SparseBlockMassInts, SparseTopkDataRaw, SparseTopkInts,
    SparseTopkPackedDataRaw, SparseTopkPackedInts, SparseTopkWordsRaw, sparse_block_mass_launch,
    sparse_topk_launch, sparse_topk_packed_launch,
};

pub(crate) const MAX_N_KV_HEAD: usize = 64;
pub(crate) const MAX_CELLS: usize = (1 << 30) - 1;
pub(crate) const MAX_TOP_K: usize = 1 << 24;
#[cfg_attr(
    not(test),
    allow(
        dead_code,
        reason = "staged packed 32-bit top-k limit until runtime dispatch wires it"
    )
)]
pub(crate) const MAX_PACKED_BLOCKS: usize = 65_536;
#[cfg_attr(
    not(test),
    allow(
        dead_code,
        reason = "staged packed 32-bit top-k limit until runtime dispatch wires it"
    )
)]
pub(crate) const MAX_PACKED_TOP_K: usize = 4_096;

/// Geometry of one top-K launch: `n_kv_head` heads, `cells` plane cells per head, `top_k`
/// selected candidates, `sink` leading and `recent` trailing forced cells.
#[derive(Debug, Clone, Copy)]
pub(crate) struct SparseTopkShape {
    pub(crate) n_kv_head: usize,
    pub(crate) cells: usize,
    pub(crate) top_k: usize,
    pub(crate) sink: usize,
    pub(crate) recent: usize,
}

impl SparseTopkShape {
    pub(crate) fn score_bytes(&self) -> usize {
        self.n_kv_head.saturating_mul(self.cells).saturating_mul(4)
    }

    pub(crate) fn index_bytes(&self) -> usize {
        self.n_kv_head
            .saturating_mul(self.top_k + self.sink + self.recent)
            .saturating_mul(4)
    }

    pub(crate) fn count_bytes(&self) -> usize {
        self.n_kv_head.saturating_mul(4)
    }
}

/// The three data ranges of one top-K launch. All are device ranges of this context.
///
/// - `scores`: f32 `[n_kv_head][cells]`, 4-byte aligned (the `sparse_score` output).
/// - `indices`: u32 `[n_kv_head][top_k + sink + recent]`, 4-byte aligned.
/// - `counts`: u32 `[n_kv_head]`, 4-byte aligned.
pub(crate) struct SparseTopkData<'b> {
    pub(crate) scores: DeviceRange<'b>,
    pub(crate) indices: DeviceRange<'b>,
    pub(crate) counts: DeviceRange<'b>,
}

/// Geometry of one per-block candidate score-mass launch.
#[derive(Debug, Clone, Copy)]
pub(crate) struct SparseBlockMassShape {
    pub(crate) n_kv_head: usize,
    pub(crate) cells: usize,
    pub(crate) block_tokens: usize,
    pub(crate) sink: usize,
    pub(crate) recent: usize,
}

impl SparseBlockMassShape {
    pub(crate) fn block_count(&self) -> usize {
        self.cells.div_ceil(self.block_tokens.max(1))
    }

    pub(crate) fn score_bytes(&self) -> usize {
        self.n_kv_head.saturating_mul(self.cells).saturating_mul(4)
    }

    pub(crate) fn block_sum_bytes(&self) -> usize {
        self.n_kv_head
            .saturating_mul(self.block_count())
            .saturating_mul(4)
    }
}

/// The two data ranges of one per-block score-mass launch.
///
/// - `scores`: f32 `[n_kv_head][cells]`, 4-byte aligned (the `sparse_score` output).
/// - `block_sums`: f32 `[n_kv_head][block_count()]`, 4-byte aligned.
pub(crate) struct SparseBlockMassData<'b> {
    pub(crate) scores: DeviceRange<'b>,
    pub(crate) block_sums: DeviceRange<'b>,
}

/// Geometry of one packed 32-bit `(ordered_f16_score, !u16_block_id)` top-k launch.
#[cfg_attr(
    not(test),
    allow(
        dead_code,
        reason = "staged packed 32-bit top-k shape until runtime dispatch wires it"
    )
)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct SparseTopkPackedShape {
    pub(crate) n_kv_head: usize,
    pub(crate) blocks: usize,
    pub(crate) top_k: usize,
    pub(crate) sink: usize,
    pub(crate) recent: usize,
}

#[cfg_attr(
    not(test),
    allow(
        dead_code,
        reason = "staged packed 32-bit top-k shape helpers until runtime dispatch wires them"
    )
)]
impl SparseTopkPackedShape {
    pub(crate) fn score_bytes(&self) -> usize {
        self.n_kv_head.saturating_mul(self.blocks).saturating_mul(4)
    }

    pub(crate) fn index_bytes(&self) -> usize {
        self.n_kv_head
            .saturating_mul(
                self.top_k
                    .saturating_add(self.sink)
                    .saturating_add(self.recent),
            )
            .saturating_mul(4)
    }

    pub(crate) fn count_bytes(&self) -> usize {
        self.n_kv_head.saturating_mul(4)
    }
}

/// Data ranges of one packed 32-bit top-k launch.
#[cfg_attr(
    not(test),
    allow(
        dead_code,
        reason = "staged packed 32-bit top-k data descriptor until runtime dispatch wires it"
    )
)]
pub(crate) struct SparseTopkPackedData<'b> {
    pub(crate) scores: DeviceRange<'b>,
    pub(crate) indices: DeviceRange<'b>,
    pub(crate) packed_keys: Option<DeviceRange<'b>>,
    pub(crate) counts: DeviceRange<'b>,
}

fn rule(tag: &str, detail: &str) -> EngError {
    EngError::BadRequest(format!("{tag}: {detail}"))
}

fn to_int(tag: &str, value: usize) -> Result<c_int, EngError> {
    c_int::try_from(value).map_err(|_| rule(tag, &format!("an integer is {value}, above i32::MAX")))
}

fn check_window_bounds(
    tag: &str,
    n_kv_head: usize,
    cells: usize,
    sink: usize,
    recent: usize,
) -> Result<(c_int, c_int, c_int, c_int), EngError> {
    if !(1..=MAX_N_KV_HEAD).contains(&n_kv_head) {
        return Err(rule(
            tag,
            &format!("n_kv_head is {n_kv_head}, not 1 to {MAX_N_KV_HEAD}"),
        ));
    }
    if !(1..=MAX_CELLS).contains(&cells) {
        return Err(rule(
            tag,
            &format!("cells is {cells}, not 1 to {MAX_CELLS}"),
        ));
    }
    if sink.saturating_add(recent) >= cells {
        return Err(rule(
            tag,
            &format!("sink {sink} + recent {recent} leaves no candidate of cells {cells}"),
        ));
    }
    Ok((
        to_int(tag, n_kv_head)?,
        to_int(tag, cells)?,
        to_int(tag, sink)?,
        to_int(tag, recent)?,
    ))
}

fn check_shape(shape: &SparseTopkShape) -> Result<SparseTopkInts, EngError> {
    const TAG: &str = "sparse_topk";
    let (n_kv_head, cells, sink, recent) =
        check_window_bounds(TAG, shape.n_kv_head, shape.cells, shape.sink, shape.recent)?;
    if !(1..=MAX_TOP_K).contains(&shape.top_k) {
        return Err(rule(
            TAG,
            &format!("top_k is {}, not 1 to {MAX_TOP_K}", shape.top_k),
        ));
    }
    Ok(SparseTopkInts {
        n_kv_head,
        cells,
        top_k: to_int(TAG, shape.top_k)?,
        sink,
        recent,
    })
}

fn check_block_mass_shape(shape: &SparseBlockMassShape) -> Result<SparseBlockMassInts, EngError> {
    const TAG: &str = "sparse_block_mass";
    let (n_kv_head, cells, sink, recent) =
        check_window_bounds(TAG, shape.n_kv_head, shape.cells, shape.sink, shape.recent)?;
    if !(1..=shape.cells).contains(&shape.block_tokens) {
        return Err(rule(
            TAG,
            &format!(
                "block_tokens is {}, not 1 to cells {}",
                shape.block_tokens, shape.cells
            ),
        ));
    }
    let blocks = shape.block_count();
    Ok(SparseBlockMassInts {
        n_kv_head,
        cells,
        block_tokens: to_int(TAG, shape.block_tokens)?,
        blocks: to_int(TAG, blocks)?,
        sink,
        recent,
    })
}

#[cfg_attr(
    not(test),
    allow(
        dead_code,
        reason = "staged packed 32-bit top-k validator until runtime dispatch wires it"
    )
)]
fn check_packed_shape(shape: &SparseTopkPackedShape) -> Result<SparseTopkPackedInts, EngError> {
    const TAG: &str = "sparse_topk_packed";
    if !(1..=MAX_N_KV_HEAD).contains(&shape.n_kv_head) {
        return Err(rule(
            TAG,
            &format!("n_kv_head is {}, not 1 to {MAX_N_KV_HEAD}", shape.n_kv_head),
        ));
    }
    if !(1..=MAX_PACKED_BLOCKS).contains(&shape.blocks) {
        return Err(rule(
            TAG,
            &format!("blocks is {}, not 1 to {MAX_PACKED_BLOCKS}", shape.blocks),
        ));
    }
    if !(1..=MAX_PACKED_TOP_K).contains(&shape.top_k) {
        return Err(rule(
            TAG,
            &format!("top_k is {}, not 1 to {MAX_PACKED_TOP_K}", shape.top_k),
        ));
    }
    if shape.sink.saturating_add(shape.recent) >= shape.blocks {
        return Err(rule(
            TAG,
            &format!(
                "sink {} + recent {} leaves no candidate of blocks {}",
                shape.sink, shape.recent, shape.blocks
            ),
        ));
    }
    Ok(SparseTopkPackedInts {
        n_kv_head: to_int(TAG, shape.n_kv_head)?,
        blocks: to_int(TAG, shape.blocks)?,
        top_k: to_int(TAG, shape.top_k)?,
        sink: to_int(TAG, shape.sink)?,
        recent: to_int(TAG, shape.recent)?,
    })
}

fn check_claims_apart(written: &[Claim<'_>], read: &[Claim<'_>]) -> Result<(), EngError> {
    for (i, claim) in written.iter().enumerate() {
        for other in written[i + 1..].iter().chain(read.iter()) {
            require_apart(claim, other)?;
        }
    }
    Ok(())
}

impl CudaContext {
    /// Queues the sparse-attention deterministic top-K of `data` on `stream`: one block of 512
    /// threads per KV head selects at cells `*pos + 1` of the scores plane. Returns when the
    /// kernel is queued; `indices` and `counts` are valid after the stream drained.
    ///
    /// The device word `*pos` is authoritative (`kv_len = *pos + 1`). A word outside `0..cells`,
    /// or a kv length that leaves no candidate, makes the launch write nothing and OR mask 4
    /// into the status word.
    ///
    /// Returns `BadRequest`, before any native call and with the backend unchanged, for a buffer
    /// or stream of another context, a freed buffer, a shape the kernel refuses, a range that is
    /// too short or misaligned, and a written range that overlaps another range of the call.
    pub(crate) fn sparse_topk(
        &self,
        stream: &DeviceStream,
        shape: SparseTopkShape,
        data: SparseTopkData<'_>,
        pos: DeviceRange<'_>,
        status: DeviceRange<'_>,
    ) -> Result<(), EngError> {
        self.ensure_usable()?;
        let ints = check_shape(&shape)?;
        let (scores, indices, counts) = (
            shape.score_bytes(),
            shape.index_bytes(),
            shape.count_bytes(),
        );
        require_fit("scores", &data.scores, scores, 4)?;
        require_fit("indices", &data.indices, indices, 4)?;
        require_fit("counts", &data.counts, counts, 4)?;
        require_fit("pos", &pos, 4, 4)?;
        require_fit("status", &status, 4, 4)?;
        // The written ranges (`indices`, `counts`, and `status` on a refused launch) must be
        // apart from every range of the call; the reads (`scores`, `pos`) may overlap each other.
        let written = [
            Claim::of("indices", &data.indices, indices),
            Claim::of("counts", &data.counts, counts),
            Claim::of("status", &status, 4),
        ];
        let read = [
            Claim::of("scores", &data.scores, scores),
            Claim::of("pos", &pos, 4),
        ];
        check_claims_apart(&written, &read)?;
        let raw = SparseTopkDataRaw {
            scores: self.raw_range(&data.scores)?,
            indices: self.raw_range(&data.indices)?,
            counts: self.raw_range(&data.counts)?,
            ints,
        };
        let words = SparseTopkWordsRaw {
            pos: self.raw_range(&pos)?,
            status: self.raw_range(&status)?,
        };
        self.launch_on(stream, move |raw_stream| {
            sparse_topk_launch(raw_stream, raw, words)
        })
    }

    /// Queues per-block positive finite candidate score-mass reductions of `data.scores` into
    /// `data.block_sums` `[n_kv_head][block_count()]`, enforcing the same `*pos`/`status` poison
    /// rule as [`Self::sparse_topk`].
    pub(crate) fn sparse_block_mass(
        &self,
        stream: &DeviceStream,
        shape: SparseBlockMassShape,
        data: SparseBlockMassData<'_>,
        pos: DeviceRange<'_>,
        status: DeviceRange<'_>,
    ) -> Result<(), EngError> {
        self.ensure_usable()?;
        let ints = check_block_mass_shape(&shape)?;
        let (scores, block_sums) = (shape.score_bytes(), shape.block_sum_bytes());
        require_fit("scores", &data.scores, scores, 4)?;
        require_fit("block_sums", &data.block_sums, block_sums, 4)?;
        require_fit("pos", &pos, 4, 4)?;
        require_fit("status", &status, 4, 4)?;
        let written = [
            Claim::of("block_sums", &data.block_sums, block_sums),
            Claim::of("status", &status, 4),
        ];
        let read = [
            Claim::of("scores", &data.scores, scores),
            Claim::of("pos", &pos, 4),
        ];
        check_claims_apart(&written, &read)?;
        let raw = SparseBlockMassDataRaw {
            scores: self.raw_range(&data.scores)?,
            block_sums: self.raw_range(&data.block_sums)?,
            ints,
        };
        let words = SparseTopkWordsRaw {
            pos: self.raw_range(&pos)?,
            status: self.raw_range(&status)?,
        };
        self.launch_on(stream, move |raw_stream| {
            sparse_block_mass_launch(raw_stream, raw, words)
        })
    }

    /// Queues packed 32-bit `(ordered_f16_score, !u16_block_id)` deterministic top-k on `stream`.
    ///
    /// Returns `BadRequest` before any native call for invalid shapes, `blocks > 65_536`,
    /// `top_k > 4_096`, misaligned or undersized ranges, or overlapping written buffers.
    #[cfg_attr(
        not(test),
        allow(
            dead_code,
            reason = "staged packed 32-bit top-k launcher until runtime dispatch wires it"
        )
    )]
    pub(crate) fn sparse_topk_packed(
        &self,
        stream: &DeviceStream,
        shape: SparseTopkPackedShape,
        data: SparseTopkPackedData<'_>,
        active_blocks: DeviceRange<'_>,
        status: DeviceRange<'_>,
    ) -> Result<(), EngError> {
        self.ensure_usable()?;
        let ints = check_packed_shape(&shape)?;
        let (scores, indices, counts) = (
            shape.score_bytes(),
            shape.index_bytes(),
            shape.count_bytes(),
        );
        require_fit("scores", &data.scores, scores, 4)?;
        require_fit("indices", &data.indices, indices, 4)?;
        if let Some(keys) = data.packed_keys.as_ref() {
            require_fit("packed_keys", keys, indices, 4)?;
        }
        require_fit("counts", &data.counts, counts, 4)?;
        require_fit("active_blocks", &active_blocks, 4, 4)?;
        require_fit("status", &status, 4, 4)?;
        let mut written = vec![
            Claim::of("indices", &data.indices, indices),
            Claim::of("counts", &data.counts, counts),
            Claim::of("status", &status, 4),
        ];
        if let Some(keys) = data.packed_keys.as_ref() {
            written.push(Claim::of("packed_keys", keys, indices));
        }
        let read = [
            Claim::of("scores", &data.scores, scores),
            Claim::of("active_blocks", &active_blocks, 4),
        ];
        check_claims_apart(&written, &read)?;
        let raw = SparseTopkPackedDataRaw {
            scores: self.raw_range(&data.scores)?,
            indices: self.raw_range(&data.indices)?,
            packed_keys: data
                .packed_keys
                .as_ref()
                .map(|k| self.raw_range(k))
                .transpose()?,
            counts: self.raw_range(&data.counts)?,
            ints,
        };
        let words = SparseTopkWordsRaw {
            pos: self.raw_range(&active_blocks)?,
            status: self.raw_range(&status)?,
        };
        self.launch_on(stream, move |raw_stream| {
            sparse_topk_packed_launch(raw_stream, raw, words)
        })
    }
}

#[cfg(all(test, feature = "native-cuda"))]
mod tests;
