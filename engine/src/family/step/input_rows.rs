//! The n-gram input rows of a step. This module defines the block a model folds into its residual
//! after a stored layer, and the storage its rows come from.
//!
//! The two halves are separate on purpose. [`NgramRowSource`] is the storage provider. It hashes
//! the token history into row ids and reads the stored rows in any file encoding and layout. So a
//! GGUF table of IQ4_NL rows and a pack's n-gram file are two implementations of one trait.
//! [`NgramBlock`] is the execution. It decodes the rows on the card, projects them, gates them
//! against the residual streams, and convolves them through the ring. It does this with the three
//! shared PLE kernels and the two dense projections. The arithmetic does not depend on where the
//! rows came from.
//!
//! A block keeps two things between chunks: the token history the hash reads, and the convolution
//! ring the kernels advance in place. A session restores both.
//!
//! The execution runs on CUDA and Apple Silicon Metal. Other devices refuse input rows by name
//! until a block is implemented and qualified.

// No step folds input rows in yet: the Qwen4 step is the first caller, and its tests reach the
// provider and the gather until then.
#![cfg_attr(
    not(any(test, feature = "native-cuda")),
    allow(
        dead_code,
        reason = "the first step that folds input rows in is still to come on non-CUDA builds"
    )
)]

use std::{
    collections::VecDeque,
    time::{Duration, Instant},
};

use crate::EngError;

/// Runs `f` and adds its elapsed time to `total` during active profiling.
pub(crate) fn time_feed<T>(total: Option<&mut Duration>, f: impl FnOnce() -> T) -> T {
    let Some(total) = total else { return f() };
    let began = Instant::now();
    let result = f();
    *total += began.elapsed();
    result
}

/// Runs one serial token start on either the deferred read-ahead path or eager path.
pub(crate) fn begin_serial_token<R, P>(
    defer: bool,
    token: u32,
    pending: &mut PendingTokenQueue<R, P>,
    plan_and_hint: impl FnOnce() -> Result<P, EngError>,
    stream_row: impl FnOnce() -> Result<Vec<f32>, EngError>,
    eager_rows: impl FnOnce() -> Result<(Vec<f32>, R), EngError>,
) -> Result<(Vec<f32>, Vec<f32>), EngError> {
    let deferred = defer.then(plan_and_hint).transpose()?;
    let stream = stream_row()?;
    let ple_embedding = match deferred {
        Some(plan) => {
            pending.push_deferred(token, plan);
            Vec::new()
        }
        None => {
            let (emb, rows) = eager_rows()?;
            pending.push_ready(token, rows);
            emb
        }
    };
    Ok((stream, ple_embedding))
}

/// One pending entry in a token-ordered host-feed queue: either already gathered (`Ready`) or
/// deferred behind GPU execution (`Deferred`) until `prepare_front` or `take_with` materializes it.
pub(crate) enum PendingRows<R, P> {
    Ready(R),
    Deferred(P),
}

struct PendingToken<R, P> {
    token: u32,
    rows: PendingRows<R, P>,
}

/// Token-ordered FIFO queue of eager or deferred per-token input rows shared across host feeds.
pub(crate) struct PendingTokenQueue<R, P>(VecDeque<PendingToken<R, P>>);

impl<R, P> Default for PendingTokenQueue<R, P> {
    fn default() -> Self {
        Self(VecDeque::new())
    }
}

impl<R, P> PendingTokenQueue<R, P> {
    pub(crate) fn with_capacity(cap: usize) -> Self {
        Self(VecDeque::with_capacity(cap))
    }

    pub(crate) fn push_ready(&mut self, token: u32, rows: R) {
        self.0.push_back(PendingToken {
            token,
            rows: PendingRows::Ready(rows),
        });
    }

    pub(crate) fn push_deferred(&mut self, token: u32, plan: P) {
        self.0.push_back(PendingToken {
            token,
            rows: PendingRows::Deferred(plan),
        });
    }

    pub(crate) fn clear(&mut self) {
        self.0.clear();
    }

    #[cfg(test)]
    pub(crate) fn len(&self) -> usize {
        self.0.len()
    }

    /// Materializes a deferred front entry for `token` in place (used to overlap host gather
    /// behind GPU execution of preceding layers).
    pub(crate) fn prepare_front(
        &mut self,
        token: u32,
        gather: impl FnOnce(&P) -> Result<R, EngError>,
    ) -> Result<(), EngError> {
        if let Some(front) = self.0.front_mut()
            && front.token == token
            && let PendingRows::Deferred(plan) = &front.rows
        {
            front.rows = PendingRows::Ready(gather(plan)?);
        }
        Ok(())
    }

    /// Pops the front entry for `token`. Without a prior `prepare_front` call, it materializes a
    /// deferred plan lazily. Leaves mismatched front entries untouched.
    pub(crate) fn take_with(
        &mut self,
        token: u32,
        gather: impl FnOnce(&P) -> Result<R, EngError>,
    ) -> Result<R, EngError> {
        let entry = self
            .0
            .pop_front_if(|front| front.token == token)
            .ok_or_else(|| {
                EngError::BadRequest(format!("no n-gram rows were read for token {token}"))
            })?;
        match entry.rows {
            PendingRows::Ready(rows) => Ok(rows),
            PendingRows::Deferred(plan) => gather(&plan),
        }
    }
}

/// The rows of one token, and the history after it.
pub(crate) struct RowPlan {
    /// The rows the token hashes to, in the order the block reads them.
    pub(crate) rows: Vec<u64>,
    /// The history after the token, which the next token hashes under.
    pub(crate) history: Vec<u32>,
}

/// Where a model's n-gram rows come from: the hash that picks them and the bytes its table stores
/// them in. One implementation per weight format.
pub(crate) trait NgramRowSource: Sync {
    /// The values of one row.
    fn row_dim(&self) -> usize;
    /// The bytes one row is stored in.
    fn row_bytes(&self) -> usize;
    /// The rows of `token` under the history before it, and that history afterwards.
    fn plan(&self, history: &[u32], token: u32) -> Result<RowPlan, EngError>;
    /// Appends the stored bytes of `rows` to `out`, in the order asked. A source reads a row once,
    /// however many tokens hash to it.
    fn read_rows(&self, rows: &[u64], out: &mut Vec<u8>) -> Result<(), EngError>;
}

/// The stored rows of a chunk of tokens, in token order, and the history after the last token.
#[derive(Debug)]
pub(crate) struct RowBatch {
    /// `tokens * rows_per_token` rows, each `row_bytes` long.
    pub(crate) bytes: Vec<u8>,
    /// The history after the last token of the chunk.
    pub(crate) history: Vec<u32>,
    /// The rows of one token, and the values of one row: what a block sizes its decode by.
    pub(crate) rows_per_token: usize,
    pub(crate) row_dim: usize,
}

/// Plans `tokens` under `history` and reads their rows in one batch. It sorts the distinct row
/// ids so a file reads them in address order. Each distinct row is read once regardless of
/// how many tokens hash to it. The rows come back in token order, which is the order the block
/// projects them.
pub(crate) fn gather(
    source: &dyn NgramRowSource,
    history: &[u32],
    tokens: &[u32],
) -> Result<RowBatch, EngError> {
    let (row_bytes, row_dim) = (source.row_bytes(), source.row_dim());
    if row_bytes == 0 || row_dim == 0 {
        return Err(EngError::BadRequest(
            "an n-gram row holds no bytes or no values".to_owned(),
        ));
    }
    let mut plans = Vec::with_capacity(tokens.len());
    let mut next = history.to_vec();
    for &token in tokens {
        let plan = source.plan(&next, token)?;
        next.clone_from(&plan.history);
        plans.push(plan.rows);
    }
    let rows_per_token = plans.first().map_or(0, Vec::len);
    if plans.iter().any(|rows| rows.len() != rows_per_token) {
        return Err(EngError::BadRequest(
            "the tokens of a chunk hash to different counts of n-gram rows".to_owned(),
        ));
    }
    let mut distinct: Vec<u64> = plans.iter().flatten().copied().collect();
    distinct.sort_unstable();
    distinct.dedup();
    let mut raw = Vec::with_capacity(distinct.len() * row_bytes);
    source.read_rows(&distinct, &mut raw)?;
    if raw.len() != distinct.len() * row_bytes {
        return Err(EngError::BadRequest(format!(
            "an n-gram source returned {} bytes for {} rows of {row_bytes}",
            raw.len(),
            distinct.len()
        )));
    }
    let mut bytes = Vec::with_capacity(tokens.len() * rows_per_token * row_bytes);
    for rows in &plans {
        for row in rows {
            let at = distinct.binary_search(row).map_err(|_| {
                EngError::BadRequest("a planned n-gram row was not read".to_owned())
            })?;
            bytes.extend_from_slice(&raw[at * row_bytes..(at + 1) * row_bytes]);
        }
    }
    Ok(RowBatch {
        bytes,
        history: next,
        rows_per_token,
        row_dim,
    })
}

/// The f32 values of the ring a block keeps for its session: every channel's `conv_kernel - 1`
/// taps, each `ngram` steps back.
pub(crate) fn ring_len(width: usize, conv_kernel: usize, ngram: usize) -> Result<usize, EngError> {
    if conv_kernel == 0 || ngram == 0 {
        return Err(EngError::BadRequest(
            "an n-gram convolution needs a kernel and an n-gram size".to_owned(),
        ));
    }
    width
        .checked_mul(conv_kernel - 1)
        .and_then(|taps| taps.checked_mul(ngram))
        .ok_or_else(|| EngError::BadRequest("the n-gram ring overflows".to_owned()))
}

#[cfg(feature = "native-cuda")]
use crate::kernels::cuda::resident::dense_gemv::{
    DenseDtype, DenseGemvCall, DenseGemvShape, dense_gemv_bytes,
};
#[cfg(feature = "native-cuda")]
use crate::kernels::cuda::resident::ple_block::{PleConvCall, PleGateCall, PleRowsCall};
#[cfg(feature = "native-cuda")]
use crate::kernels::cuda::resident::row_add::{MAX_ROW_ADD_ELEMS, RowAddCall};
#[cfg(feature = "native-cuda")]
use crate::kernels::cuda::{CudaContext, DeviceBuffer, DeviceRange, DeviceStream};

/// Kernel-domain bounds mirrored from `kernels::cuda::resident::ple_block` so invalid n-gram
/// specs are refused at open time and covered by backend-independent unit tests.
#[cfg(any(test, feature = "native-cuda"))]
const PLE_IQ4_BLOCK_VALUES: usize = 32;
#[cfg(any(test, feature = "native-cuda"))]
const PLE_IQ4_BLOCK_BYTES: usize = 18;
#[cfg(any(test, feature = "native-cuda"))]
const PLE_MAX_BRANCHES: usize = 64;
#[cfg(any(test, feature = "native-cuda"))]
const PLE_MAX_HIDDEN: usize = 1 << 20;
#[cfg(any(test, feature = "native-cuda"))]
const PLE_MAX_WIDTH: usize = 1 << 22;
#[cfg(any(test, feature = "native-cuda"))]
const PLE_MIN_ROW_DIM: usize = 32;
#[cfg(any(test, feature = "native-cuda"))]
const PLE_MAX_ROW_DIM: usize = 8192;
#[cfg(any(test, feature = "native-cuda"))]
const PLE_MIN_ROWS: usize = 1;
#[cfg(any(test, feature = "native-cuda"))]
const PLE_MAX_ROWS: usize = 65_536;
#[cfg(any(test, feature = "native-cuda"))]
const PLE_MIN_CONV_KERNEL: usize = 2;
#[cfg(any(test, feature = "native-cuda"))]
const PLE_MAX_CONV_KERNEL: usize = 16;
#[cfg(any(test, feature = "native-cuda"))]
const PLE_MIN_NGRAM: usize = 1;
#[cfg(any(test, feature = "native-cuda"))]
const PLE_MAX_NGRAM: usize = 16;

#[cfg(any(test, feature = "native-cuda"))]
#[derive(Clone, Copy)]
struct NgramDomain {
    branches: usize,
    hidden: usize,
    embed: usize,
    rows_per_token: usize,
    row_dim: usize,
    row_bytes: usize,
    conv_kernel: usize,
    ngram: usize,
    scale: f32,
    source_row_dim: usize,
    source_row_bytes: usize,
}

#[cfg(any(test, feature = "native-cuda"))]
fn validate_ngram_domain(family: &str, d: NgramDomain) -> Result<usize, EngError> {
    if !(1..=PLE_MAX_BRANCHES).contains(&d.branches) {
        return Err(EngError::BadRequest(format!(
            "{family}: n-gram branches {} must be in 1..={PLE_MAX_BRANCHES}",
            d.branches
        )));
    }
    if !(1..=PLE_MAX_HIDDEN).contains(&d.hidden) {
        return Err(EngError::BadRequest(format!(
            "{family}: n-gram hidden {} must be in 1..={PLE_MAX_HIDDEN}",
            d.hidden
        )));
    }
    let width = d
        .branches
        .checked_mul(d.hidden)
        .ok_or_else(|| EngError::BadRequest("the n-gram width overflows".to_owned()))?;
    if width == 0 || width > PLE_MAX_WIDTH || !width.is_multiple_of(PLE_IQ4_BLOCK_VALUES) {
        return Err(EngError::BadRequest(format!(
            "{family}: n-gram width {width} must be a positive multiple of {PLE_IQ4_BLOCK_VALUES} up to {PLE_MAX_WIDTH}"
        )));
    }
    if !(PLE_MIN_ROW_DIM..=PLE_MAX_ROW_DIM).contains(&d.row_dim)
        || !d.row_dim.is_multiple_of(PLE_IQ4_BLOCK_VALUES)
    {
        return Err(EngError::BadRequest(format!(
            "{family}: n-gram row_dim {} must be in {PLE_MIN_ROW_DIM}..={PLE_MAX_ROW_DIM} and a multiple of {PLE_IQ4_BLOCK_VALUES}",
            d.row_dim
        )));
    }
    if !(PLE_MIN_ROWS..=PLE_MAX_ROWS).contains(&d.rows_per_token) {
        return Err(EngError::BadRequest(format!(
            "{family}: n-gram rows_per_token {} must be in {PLE_MIN_ROWS}..={PLE_MAX_ROWS}",
            d.rows_per_token
        )));
    }
    if d.rows_per_token.checked_mul(d.row_dim) != Some(d.embed) {
        return Err(EngError::BadRequest(format!(
            "{family}: n-gram rows_per_token * row_dim must equal embed ({})",
            d.embed
        )));
    }
    let expected_row_bytes = (d.row_dim / PLE_IQ4_BLOCK_VALUES) * PLE_IQ4_BLOCK_BYTES;
    if d.row_bytes != expected_row_bytes {
        return Err(EngError::BadRequest(format!(
            "{family}: n-gram row_bytes {} does not match IQ4_NL size {expected_row_bytes} for row_dim {}",
            d.row_bytes, d.row_dim
        )));
    }
    if !(PLE_MIN_CONV_KERNEL..=PLE_MAX_CONV_KERNEL).contains(&d.conv_kernel) {
        return Err(EngError::BadRequest(format!(
            "{family}: n-gram conv_kernel {} must be in {PLE_MIN_CONV_KERNEL}..={PLE_MAX_CONV_KERNEL}",
            d.conv_kernel
        )));
    }
    if !(PLE_MIN_NGRAM..=PLE_MAX_NGRAM).contains(&d.ngram) {
        return Err(EngError::BadRequest(format!(
            "{family}: n-gram order {} must be in {PLE_MIN_NGRAM}..={PLE_MAX_NGRAM}",
            d.ngram
        )));
    }
    if !d.scale.is_finite() {
        return Err(EngError::BadRequest(format!(
            "{family}: n-gram scale {} must be finite",
            d.scale
        )));
    }
    if d.source_row_dim != d.row_dim || d.source_row_bytes != d.row_bytes {
        return Err(EngError::BadRequest(format!(
            "{family}: n-gram row source geometry does not match spec"
        )));
    }
    Ok(width)
}

/// Specification for a shared-step CUDA n-gram PLE input-row block.
#[cfg(feature = "native-cuda")]
#[derive(Clone)]
pub(crate) struct LoopStepNgramSpec {
    /// Logical visit index before which the n-gram block folds into the residual (`0` folds right
    /// after `begin`, `k > 0` folds right after visit `k - 1`).
    pub(crate) layer: usize,
    pub(crate) branches: usize,
    pub(crate) hidden: usize,
    pub(crate) embed: usize,
    pub(crate) rows_per_token: usize,
    pub(crate) row_dim: usize,
    pub(crate) row_bytes: usize,
    pub(crate) conv_kernel: usize,
    pub(crate) ngram: usize,
    pub(crate) scale: f32,
    pub(crate) key_dtype: DenseDtype,
    pub(crate) value_dtype: DenseDtype,
    /// `[key, value, norm_key, norm_query, norm_conv, conv]` raw tensor names in `CudaWeights`.
    pub(crate) names: [String; 6],
    pub(crate) source: std::sync::Arc<dyn NgramRowSource>,
}

/// Computes expected byte sizes for `[key, value, norm_key, norm_query, norm_conv, conv]`
/// using independent `key_dtype` and `value_dtype` encodings.
#[cfg(feature = "native-cuda")]
fn ngram_expected_bytes(
    width: usize,
    hidden: usize,
    embed: usize,
    conv_kernel: usize,
    key_dtype: DenseDtype,
    value_dtype: DenseDtype,
) -> Result<[usize; 6], EngError> {
    let key_bytes = dense_gemv_bytes(DenseGemvShape::packed(1, width, embed), key_dtype)?.w;
    let value_bytes = dense_gemv_bytes(DenseGemvShape::packed(1, hidden, embed), value_dtype)?.w;
    let norm_bytes = width
        .checked_mul(F32)
        .ok_or_else(|| EngError::MemoryPlan("the n-gram norm bytes overflow".to_owned()))?;
    let conv_bytes = width
        .checked_mul(conv_kernel)
        .and_then(|v| v.checked_mul(F32))
        .ok_or_else(|| EngError::MemoryPlan("the n-gram conv bytes overflow".to_owned()))?;
    Ok([
        key_bytes,
        value_bytes,
        norm_bytes,
        norm_bytes,
        norm_bytes,
        conv_bytes,
    ])
}

/// Extends `shape` with optional recurrence metadata and n-gram PLE trailer bytes.
#[cfg(feature = "native-cuda")]
pub(crate) fn snapshot_shape_with_ext(
    mut shape: super::snapshot::SnapshotShape,
    rec: Option<&crate::family::kv_disk::RecurrenceDescriptor>,
    ngram: Option<&LoopStepNgramRuntime>,
) -> super::snapshot::SnapshotShape {
    if let Some(r) = rec {
        shape = shape.with_recurrence(r.clone());
    }
    match ngram {
        Some(ng) => shape
            .with_extra_fixed_tail(ng.kept_bytes() as usize)
            .expect("n-gram PLE trailer fits in SnapshotShape"),
        None => shape,
    }
}

/// Appends the active n-gram PLE trailer into `base` at the end of `extra_fixed`.
#[cfg(feature = "native-cuda")]
pub(crate) fn splice_ngram_export(
    base: super::snapshot::StateSnapshot,
    stream: &DeviceStream,
    ngram: Option<&LoopStepNgramRuntime>,
) -> Result<super::snapshot::StateSnapshot, EngError> {
    let Some(ng) = ngram else {
        return Ok(base);
    };
    let tail = ng.keep(stream)?;
    super::snapshot::splice_extra_fixed_tail(base, &tail)
}

/// Optional validated base snapshot and unpacked PLE trailer produced by [`split_ngram_opt`].
#[cfg(feature = "native-cuda")]
pub(crate) type SplitNgramSnapshot = (super::snapshot::StateSnapshot, Vec<u32>, Vec<u8>);

/// Splits and validates the n-gram PLE trailer on the host before device state changes.
#[cfg(feature = "native-cuda")]
pub(crate) fn split_ngram_opt(
    snap: &super::snapshot::StateSnapshot,
    ngram: Option<&LoopStepNgramRuntime>,
) -> Result<Option<SplitNgramSnapshot>, EngError> {
    let Some(ng) = ngram else {
        return Ok(None);
    };
    let (base, tail) = super::snapshot::split_extra_fixed_tail(snap, ng.kept_bytes() as usize)?;
    let (history, ring_bytes) = ng.unpack_kept(tail)?;
    Ok(Some((base, history, ring_bytes)))
}

/// Builds a RAM [`Kept`] matching `keep_with_ngram` part order from a full [`StateSnapshot`]
/// carrying a validated PLE trailer.
#[cfg(any(
    feature = "native-cuda",
    all(feature = "native-metal", target_os = "macos", target_arch = "aarch64")
))]
pub(crate) fn warm_kept_with_ple_tail(
    snap: &super::snapshot::StateSnapshot,
    tail_len: usize,
    ring_len: usize,
    ngram_order: usize,
) -> Result<crate::family::session::Kept, EngError> {
    let (base, tail) = super::snapshot::split_extra_fixed_tail(snap, tail_len)?;
    let _ = unpack_kept_ngram_tail(tail, ring_len, ngram_order)?;
    let mut kept = base.recurrent_kept();
    kept.parts.push(tail.to_vec());
    Ok(kept)
}

/// Builds a RAM [`Kept`] matching `keep_with_ngram` part order from a full [`StateSnapshot`].
#[cfg(feature = "native-cuda")]
pub(crate) fn warm_kept_with_ngram(
    snap: &super::snapshot::StateSnapshot,
    ngram: Option<&LoopStepNgramRuntime>,
) -> Result<crate::family::session::Kept, EngError> {
    let Some(ng) = ngram else {
        return Ok(snap.recurrent_kept());
    };
    warm_kept_with_ple_tail(
        snap,
        ng.kept_bytes() as usize,
        ng.ring.bytes() / F32,
        ng.spec.ngram,
    )
}

/// Writes an optional validated n-gram PLE trailer, resetting running state and PLE on error.
#[cfg(feature = "native-cuda")]
pub(crate) fn finish_ngram(
    ngram: Option<&LoopStepNgramRuntime>,
    state: &super::state::State,
    stream: &DeviceStream,
    split: Option<SplitNgramSnapshot>,
) -> Result<(), EngError> {
    let (Some(ng), Some((_, history, ring_bytes))) = (ngram, split) else {
        return Ok(());
    };
    if let Err(err) = ng.put_back_unpacked(stream, history, &ring_bytes) {
        let _ = super::keep::reset_running(state, stream);
        let _ = ng.reset(stream);
        return Err(err);
    }
    Ok(())
}

/// Packs `history` and a raw little-endian `f32` ring buffer into the shared PLE snapshot trailer.
#[cfg(any(
    feature = "native-cuda",
    all(feature = "native-metal", target_os = "macos", target_arch = "aarch64")
))]
pub(crate) fn pack_kept_ngram_tail(
    history: &[u32],
    raw_ring: &[u8],
    ngram_order: usize,
) -> Result<Vec<u8>, EngError> {
    let max_history = ngram_order.saturating_sub(1);
    if max_history > super::snapshot::HOST_PLE_MAX_HISTORY {
        return Err(EngError::BadRequest(format!(
            "kept n-gram history limit {max_history} exceeds trailer cap {}",
            super::snapshot::HOST_PLE_MAX_HISTORY
        )));
    }
    if !raw_ring.len().is_multiple_of(4) {
        return Err(EngError::Checkpoint(
            "kept n-gram ring bytes are not 4-byte aligned".to_owned(),
        ));
    }
    let ring_f32: Vec<f32> = raw_ring
        .as_chunks::<4>()
        .0
        .iter()
        .copied()
        .map(f32::from_le_bytes)
        .collect();
    super::snapshot::pack_host_ple_tail(history, &ring_f32)
}

/// Unpacks a kept PLE trailer and validates length, history bound, and finite ring values.
#[cfg(any(
    feature = "native-cuda",
    all(feature = "native-metal", target_os = "macos", target_arch = "aarch64")
))]
pub(crate) fn unpack_kept_ngram_tail(
    bytes: &[u8],
    ring_len: usize,
    ngram_order: usize,
) -> Result<(Vec<u32>, Vec<u8>), EngError> {
    let max_history = ngram_order.saturating_sub(1);
    if max_history > super::snapshot::HOST_PLE_MAX_HISTORY {
        return Err(EngError::BadRequest(format!(
            "kept n-gram history limit {max_history} exceeds trailer cap {}",
            super::snapshot::HOST_PLE_MAX_HISTORY
        )));
    }
    let (history, ring_f32) = super::snapshot::unpack_host_ple_tail(bytes, ring_len)?;
    if history.len() > max_history {
        return Err(EngError::Checkpoint(format!(
            "kept n-gram history length {} exceeds maximum {max_history}",
            history.len()
        )));
    }
    let mut raw = Vec::with_capacity(ring_f32.len() * 4);
    for val in ring_f32 {
        raw.extend_from_slice(&val.to_le_bytes());
    }
    Ok((history, raw))
}

/// Owned runtime state of a CUDA n-gram PLE input-row block inside a shared step.
#[cfg(feature = "native-cuda")]
pub(crate) struct LoopStepNgramRuntime {
    pub(crate) spec: LoopStepNgramSpec,
    ring: DeviceBuffer,
    history: std::cell::RefCell<Vec<u32>>,
    pending_tokens: std::cell::RefCell<Vec<u32>>,
}

#[cfg(feature = "native-cuda")]
impl LoopStepNgramRuntime {
    /// Byte length of one kept n-gram PLE trailer.
    pub(crate) fn kept_bytes(&self) -> u64 {
        super::snapshot::host_ple_tail_bytes(self.ring.bytes() / F32).unwrap_or(0) as u64
    }

    /// Reads the convolution ring from `stream` and packs `(history, ring)`.
    pub(crate) fn keep(&self, stream: &DeviceStream) -> Result<Vec<u8>, EngError> {
        let mut raw = crate::alloc_zeroed_bytes("kept n-gram ring", self.ring.bytes())?;
        self.ring.read_at(stream, 0, &mut raw)?;
        pack_kept_ngram_tail(&self.history.borrow(), &raw, self.spec.ngram)
    }

    /// Validates a kept PLE trailer on the host without touching device state.
    pub(crate) fn unpack_kept(&self, bytes: &[u8]) -> Result<(Vec<u32>, Vec<u8>), EngError> {
        unpack_kept_ngram_tail(bytes, self.ring.bytes() / F32, self.spec.ngram)
    }

    /// Uploads a validated ring image, replaces `history`, and clears staged tokens.
    pub(crate) fn put_back_unpacked(
        &self,
        stream: &DeviceStream,
        history: Vec<u32>,
        ring_bytes: &[u8],
    ) -> Result<(), EngError> {
        self.ring.write_at_enqueue(stream, 0, ring_bytes)?;
        *self.history.borrow_mut() = history;
        self.pending_tokens.borrow_mut().clear();
        Ok(())
    }

    /// Validates `spec`, verifies all six raw tensors in `map`, and allocates the zeroed ring.
    pub(crate) fn open(
        ctx: &CudaContext,
        stream: &DeviceStream,
        spec: LoopStepNgramSpec,
        layer_count: usize,
        map: &super::rows::Map<'_>,
    ) -> Result<Self, EngError> {
        if spec.layer > layer_count {
            return Err(EngError::BadRequest(format!(
                "{}: n-gram layer {} exceeds {layer_count} visits",
                map.family, spec.layer
            )));
        }
        let width = validate_ngram_domain(
            map.family,
            NgramDomain {
                branches: spec.branches,
                hidden: spec.hidden,
                embed: spec.embed,
                rows_per_token: spec.rows_per_token,
                row_dim: spec.row_dim,
                row_bytes: spec.row_bytes,
                conv_kernel: spec.conv_kernel,
                ngram: spec.ngram,
                scale: spec.scale,
                source_row_dim: spec.source.row_dim(),
                source_row_bytes: spec.source.row_bytes(),
            },
        )?;
        let expected_bytes = ngram_expected_bytes(
            width,
            spec.hidden,
            spec.embed,
            spec.conv_kernel,
            spec.key_dtype,
            spec.value_dtype,
        )?;
        for (name, need) in spec.names.iter().zip(expected_bytes) {
            let got = map.raw(name)?.bytes();
            if got < need {
                return Err(EngError::BadRequest(format!(
                    "{}: n-gram tensor {name} has {got} bytes, need at least {need}",
                    map.family
                )));
            }
        }
        let ring_elems = ring_len(width, spec.conv_kernel, spec.ngram)?;
        let ring_bytes = ring_elems
            .checked_mul(F32)
            .ok_or_else(|| EngError::MemoryPlan("the n-gram ring bytes overflow".to_owned()))?;
        let ring = ctx.allocate(ring_bytes)?;
        ring.zero_at(stream, 0, ring_bytes)?;
        Ok(Self {
            spec,
            ring,
            history: std::cell::RefCell::new(Vec::new()),
            pending_tokens: std::cell::RefCell::new(Vec::new()),
        })
    }

    /// Stages the token IDs for the next chunk walk.
    pub(crate) fn stage_tokens(&self, tokens: &[u32]) {
        let mut pending = self.pending_tokens.borrow_mut();
        pending.clear();
        pending.extend_from_slice(tokens);
    }

    /// Clears any staged chunk token IDs without advancing history.
    pub(crate) fn clear_staged(&self) {
        self.pending_tokens.borrow_mut().clear();
    }

    /// Zeros the convolution ring on `stream` and clears token history.
    pub(crate) fn reset(&self, stream: &DeviceStream) -> Result<(), EngError> {
        self.ring.zero_at(stream, 0, self.ring.bytes())?;
        self.history.borrow_mut().clear();
        self.pending_tokens.borrow_mut().clear();
        Ok(())
    }

    /// Projects and folds staged n-gram rows from `cur` into `next` on `io.stream`.
    pub(crate) fn fold_chunk(
        &self,
        io: &super::rows::StepIo<'_>,
        scratch: &super::scratch::LoopStepNgramRows,
        cur: &DeviceBuffer,
        next: &DeviceBuffer,
        n: usize,
        eps: f32,
    ) -> Result<(), EngError> {
        let tokens = self.pending_tokens.borrow().clone();
        if tokens.len() != n {
            return Err(EngError::BadRequest(format!(
                "{}: expected {n} staged n-gram tokens, got {}",
                io.family,
                tokens.len()
            )));
        }
        let history = self.history.borrow().clone();
        let batch = gather(&*self.spec.source, &history, &tokens)?;
        if batch.rows_per_token != self.spec.rows_per_token || batch.row_dim != self.spec.row_dim {
            return Err(EngError::BadRequest(format!(
                "{}: gathered n-gram batch geometry does not match spec",
                io.family
            )));
        }
        scratch.raw.write_at_enqueue(io.stream, 0, &batch.bytes)?;
        let width = self.spec.branches * self.spec.hidden;
        let total_bytes = n
            .checked_mul(width)
            .and_then(|v| v.checked_mul(F32))
            .ok_or_else(|| EngError::BadRequest("the n-gram residual bytes overflow".to_owned()))?;
        let block = NgramBlock {
            branches: self.spec.branches,
            hidden: self.spec.hidden,
            embed: self.spec.embed,
            rows_per_token: self.spec.rows_per_token,
            row_dim: self.spec.row_dim,
            row_bytes: self.spec.row_bytes,
            conv_kernel: self.spec.conv_kernel,
            ngram: self.spec.ngram,
            eps,
            scale: self.spec.scale,
            key_dtype: self.spec.key_dtype,
            value_dtype: self.spec.value_dtype,
            key: io.raw(&self.spec.names[0])?,
            value: io.raw(&self.spec.names[1])?,
            norm_key: io.raw(&self.spec.names[2])?,
            norm_query: io.raw(&self.spec.names[3])?,
            norm_conv: io.raw(&self.spec.names[4])?,
            conv: io.raw(&self.spec.names[5])?,
            raw: scratch.raw.range(0, scratch.raw.bytes())?,
            rows: scratch.rows.range(0, scratch.rows.bytes())?,
            keys: scratch.keys.range(0, scratch.keys.bytes())?,
            projected: scratch.projected.range(0, scratch.projected.bytes())?,
            gated: scratch.gated.range(0, scratch.gated.bytes())?,
            normed: scratch.normed.range(0, scratch.normed.bytes())?,
            update: scratch.update.range(0, scratch.update.bytes())?,
            ring: self.ring.range(0, self.ring.bytes())?,
        };
        block.project(io.ctx, io.stream, n)?;
        block.fold(
            io.ctx,
            io.stream,
            cur.range(0, total_bytes)?,
            next.range(0, total_bytes)?,
            n,
        )?;
        *self.history.borrow_mut() = batch.history;
        self.pending_tokens.borrow_mut().clear();
        Ok(())
    }

    /// Folds staged n-gram rows between `core.resid[cur]` and `core.resid[cur ^ 1]`, flipping `cur`.
    pub(crate) fn fold_core(
        &self,
        io: &super::rows::StepIo<'_>,
        scratch: Option<&super::scratch::LoopStepNgramRows>,
        core: &super::scratch::Core,
        n: usize,
        eps: f32,
    ) -> Result<(), EngError> {
        let scratch = scratch.ok_or_else(|| {
            EngError::BadRequest(format!("{}: missing n-gram scratch buffers", io.family))
        })?;
        let (cur, next) = (core.cur.get(), core.cur.get() ^ 1);
        self.fold_chunk(io, scratch, &core.resid[cur], &core.resid[next], n, eps)?;
        core.cur.set(next);
        Ok(())
    }
}

/// Validates optional gated head tensors and opens an optional n-gram PLE runtime.
#[cfg(feature = "native-cuda")]
pub(crate) type HeadAndNgram<'a> = (
    Option<&'a DeviceBuffer>,
    Option<LoopStepNgramRuntime>,
    Option<super::scratch::LoopStepGatedDims>,
    Option<super::scratch::LoopStepNgramDims>,
);

#[cfg(feature = "native-cuda")]
pub(crate) fn open_head_and_ngram<'a>(
    ctx: &CudaContext,
    stream: &DeviceStream,
    weights: &'a crate::family::project::cuda::CudaWeights,
    map: &super::rows::Map<'_>,
    (hidden, layer_count): (usize, usize),
    gated_site: Option<&super::site::GatedSpec>,
    ngram: Option<LoopStepNgramSpec>,
) -> Result<HeadAndNgram<'a>, EngError> {
    let (output_norm, gated_dims) = match gated_site {
        Some(spec) => {
            spec.validate_for_layers(hidden, layer_count)?;
            for name in &spec.head_names {
                map.raw(name)?;
            }
            (
                None,
                Some(super::scratch::LoopStepGatedDims {
                    branches: spec.branches,
                    rank: spec.rank,
                }),
            )
        }
        None => (
            Some(super::rows::raw(weights, map.family, "output_norm.weight")?),
            None,
        ),
    };
    let (ngram_rt, ngram_dims) = match ngram {
        Some(spec) => {
            let expected_branches = gated_site.map_or(1, |g| g.branches);
            if spec.branches != expected_branches || spec.hidden != hidden {
                return Err(EngError::BadRequest(format!(
                    "{}: n-gram geometry ({}x{}) does not match step residual ({expected_branches}x{hidden})",
                    map.family, spec.branches, spec.hidden
                )));
            }
            let dims = super::scratch::LoopStepNgramDims {
                branches: spec.branches,
                embed: spec.embed,
                rows_per_token: spec.rows_per_token,
                row_bytes: spec.row_bytes,
            };
            let rt = LoopStepNgramRuntime::open(ctx, stream, spec, layer_count, map)?;
            (Some(rt), Some(dims))
        }
        None => (None, None),
    };
    Ok((output_norm, ngram_rt, gated_dims, ngram_dims))
}

/// Validates n-gram token presence and length before a prefill walk.
#[cfg(feature = "native-cuda")]
pub(crate) fn validate_prefill_ngram(
    family: &str,
    ngram: Option<&LoopStepNgramRuntime>,
    tokens: Option<&[u32]>,
    rows: usize,
) -> Result<(), EngError> {
    match (ngram, tokens) {
        (Some(_), None) => Err(EngError::BadRequest(format!(
            "{family}: n-gram step requires token ids for prefill"
        ))),
        (Some(_), Some(nt)) if nt.len() != rows => Err(EngError::BadRequest(format!(
            "{family}: n-gram token count {} does not match {rows} rows",
            nt.len()
        ))),
        (None, Some(_)) => Err(EngError::BadRequest(format!(
            "{family}: prefill_with_ngram_tokens called on non-n-gram step"
        ))),
        _ => Ok(()),
    }
}

/// Validates and stages a single token ID for a decode step carrying n-gram rows.
#[cfg(feature = "native-cuda")]
pub(crate) fn stage_decode_ngram(
    family: &str,
    ngram: Option<&LoopStepNgramRuntime>,
    token: Option<u32>,
) -> Result<(), EngError> {
    let Some(ng) = ngram else {
        return Ok(());
    };
    let tok = token.ok_or_else(|| {
        EngError::BadRequest(format!("{family}: n-gram step requires a token id"))
    })?;
    ng.stage_tokens(&[tok]);
    Ok(())
}

#[cfg(any(
    feature = "native-cuda",
    all(feature = "native-metal", target_os = "macos", target_arch = "aarch64")
))]
const F32: usize = size_of::<f32>();

/// Splits `total` elements into `(offset_elems, len_elems)` strips capped at `max_elems`.
#[cfg(any(
    test,
    feature = "native-cuda",
    all(feature = "native-metal", target_os = "macos", target_arch = "aarch64")
))]
pub(crate) fn row_add_strips(total: usize, max_elems: usize) -> Vec<(usize, usize)> {
    let mut strips = Vec::new();
    let mut done = 0usize;
    while done < total && max_elems > 0 {
        let take = (total - done).min(max_elems);
        strips.push((done, take));
        done += take;
    }
    strips
}

/// The n-gram block of a model on the card. It holds its constants, the six tensors it reads, the
/// scratch of a chunk, and the ring of the session.
///
/// A chunk runs in two calls. [`NgramBlock::project`] decodes and projects every row of the chunk
/// at once. [`NgramBlock::fold`] gates and convolves them one token at a time, and adds the update
/// to the residual. It runs per token because the convolution ring advances per token.
#[cfg(feature = "native-cuda")]
pub(crate) struct NgramBlock<'a> {
    pub(crate) branches: usize,
    pub(crate) hidden: usize,
    /// The values of one token's rows together.
    pub(crate) embed: usize,
    /// The rows of one token, the values of one row, and the bytes one row is stored in. The decode
    /// kernel reads IQ4_NL rows (`row_dim / 32` blocks of 18 bytes). That kernel's own range test
    /// refuses a source of another encoding instead of resizing it silently.
    pub(crate) rows_per_token: usize,
    pub(crate) row_dim: usize,
    pub(crate) row_bytes: usize,
    pub(crate) conv_kernel: usize,
    pub(crate) ngram: usize,
    pub(crate) eps: f32,
    /// The scale the stored rows are decoded under.
    pub(crate) scale: f32,
    pub(crate) key_dtype: DenseDtype,
    pub(crate) value_dtype: DenseDtype,
    /// `width x embed` and `hidden x embed`.
    pub(crate) key: DeviceRange<'a>,
    pub(crate) value: DeviceRange<'a>,
    /// `width` each.
    pub(crate) norm_key: DeviceRange<'a>,
    pub(crate) norm_query: DeviceRange<'a>,
    pub(crate) norm_conv: DeviceRange<'a>,
    /// `width x conv_kernel`.
    pub(crate) conv: DeviceRange<'a>,
    /// The stored rows of a chunk.
    pub(crate) raw: DeviceRange<'a>,
    /// The decoded rows of a chunk: `rows x embed`.
    pub(crate) rows: DeviceRange<'a>,
    /// The keys of a chunk: `rows x width`.
    pub(crate) keys: DeviceRange<'a>,
    /// The value of a chunk: `rows x hidden`.
    pub(crate) projected: DeviceRange<'a>,
    /// The gate and the normed gate of the token being folded: `width` each.
    pub(crate) gated: DeviceRange<'a>,
    pub(crate) normed: DeviceRange<'a>,
    /// The update of every token of a chunk: `rows x width`.
    pub(crate) update: DeviceRange<'a>,
    /// The ring of the session.
    pub(crate) ring: DeviceRange<'a>,
}

#[cfg(feature = "native-cuda")]
impl NgramBlock<'_> {
    /// The values of one token's streams, validated against overflow.
    pub(crate) fn checked_width(&self) -> Result<usize, EngError> {
        self.branches
            .checked_mul(self.hidden)
            .ok_or_else(|| EngError::BadRequest("the n-gram width overflows".to_owned()))
    }

    /// The f32 values of the ring.
    pub(crate) fn ring_len(&self) -> Result<usize, EngError> {
        ring_len(self.checked_width()?, self.conv_kernel, self.ngram)
    }

    /// Refuses a block the shared kernels cannot run. The shared row-add kernel adds the update
    /// across the stream width in whole groups of 32 values. So this function refuses any other
    /// width by name instead of partway through a chunk.
    pub(crate) fn check(&self) -> Result<(), EngError> {
        let width = self.checked_width()?;
        if width == 0 || !width.is_multiple_of(32) {
            return Err(EngError::BadRequest(format!(
                "an n-gram block folds into streams of {width} values, which is not a positive multiple of 32"
            )));
        }
        if self.rows_per_token == 0 || self.embed == 0 {
            return Err(EngError::BadRequest(
                "an n-gram block requires positive rows_per_token and embed".to_owned(),
            ));
        }
        if self.conv_kernel < 2 {
            return Err(EngError::BadRequest(
                "an n-gram block requires conv_kernel >= 2".to_owned(),
            ));
        }
        self.ring_len().map(drop)
    }

    /// The bytes of every buffer a chunk of `rows` tokens needs, aside from the tensors and the
    /// ring. Those buffers hold the stored rows, decoded rows, keys, value, update, and two
    /// single-token scratch rows. A step charges these to its workspace before it allocates.
    #[cfg_attr(
        not(test),
        allow(
            dead_code,
            reason = "workspace charge helper retained for Slice 4B admission sizing"
        )
    )]
    pub(crate) fn workspace_bytes(&self, rows: usize) -> Result<u64, EngError> {
        let overflow = || EngError::MemoryPlan("the n-gram workspace overflows".to_owned());
        let width = self.checked_width().map_err(|_| overflow())?;
        let floats = |count: usize| -> Result<u64, EngError> {
            count
                .checked_mul(F32)
                .map(|bytes| bytes as u64)
                .ok_or_else(overflow)
        };
        let stored = rows
            .checked_mul(self.rows_per_token)
            .and_then(|rows| rows.checked_mul(self.row_bytes))
            .ok_or_else(|| EngError::MemoryPlan("the n-gram rows overflow".to_owned()))?;
        let mut total = stored as u64;
        for count in [
            rows.checked_mul(self.embed).ok_or_else(overflow)?,
            rows.checked_mul(width).ok_or_else(overflow)?,
            rows.checked_mul(self.hidden).ok_or_else(overflow)?,
            rows.checked_mul(width).ok_or_else(overflow)?,
            width,
            width,
        ] {
            total = total
                .checked_add(floats(count)?)
                .ok_or_else(|| EngError::MemoryPlan("the n-gram workspace overflows".to_owned()))?;
        }
        Ok(total)
    }

    /// Decodes the `n` tokens' stored rows and projects them into the keys and the value. The rows
    /// are the ones [`gather`] returned for the chunk, already in `raw`.
    pub(crate) fn project(
        &self,
        ctx: &CudaContext,
        stream: &DeviceStream,
        n: usize,
    ) -> Result<(), EngError> {
        self.check()?;
        if n == 0 {
            return Ok(());
        }
        let width = self.checked_width()?;
        let rows_count = n
            .checked_mul(self.rows_per_token)
            .ok_or_else(|| EngError::BadRequest("the n-gram row count overflows".to_owned()))?;
        let raw_bytes = rows_count
            .checked_mul(self.row_bytes)
            .ok_or_else(|| EngError::BadRequest("the n-gram raw bytes overflow".to_owned()))?;
        let embed_bytes = n
            .checked_mul(self.embed)
            .and_then(|elems| elems.checked_mul(F32))
            .ok_or_else(|| EngError::BadRequest("the n-gram embed bytes overflow".to_owned()))?;
        ctx.ple_rows(
            stream,
            PleRowsCall {
                out: self.rows.slice(0, embed_bytes)?,
                raw: self.raw.slice(0, raw_bytes)?,
                scale: self.scale,
                rows: rows_count,
                head_dim: self.row_dim,
            },
        )?;
        for (features, dtype, weight, out) in [
            (width, self.key_dtype, self.key, self.keys),
            (self.hidden, self.value_dtype, self.value, self.projected),
        ] {
            let out_bytes = n
                .checked_mul(features)
                .and_then(|elems| elems.checked_mul(F32))
                .ok_or_else(|| {
                    EngError::BadRequest("the n-gram projection bytes overflow".to_owned())
                })?;
            ctx.dense_gemv(
                stream,
                DenseGemvCall {
                    shape: DenseGemvShape::packed(n, features, self.embed),
                    dtype,
                    w: weight,
                    x: self.rows.slice(0, embed_bytes)?,
                    y: out.slice(0, out_bytes)?,
                },
            )?;
        }
        Ok(())
    }

    /// Folds the `n` projected tokens into the residual: `next = cur + update`, so the caller
    /// flips to `next`. Every token gates against its own streams and advances the ring, in order.
    /// Splits the residual add across `MAX_ROW_ADD_ELEMS`-element strips for wide chunks.
    pub(crate) fn fold(
        &self,
        ctx: &CudaContext,
        stream: &DeviceStream,
        cur: DeviceRange<'_>,
        next: DeviceRange<'_>,
        n: usize,
    ) -> Result<(), EngError> {
        self.check()?;
        if n == 0 {
            return Ok(());
        }
        let width = self.checked_width()?;
        let width_bytes = width
            .checked_mul(F32)
            .ok_or_else(|| EngError::BadRequest("the n-gram width overflows".to_owned()))?;
        let hidden_bytes = self
            .hidden
            .checked_mul(F32)
            .ok_or_else(|| EngError::BadRequest("the n-gram hidden width overflows".to_owned()))?;
        let ring_bytes = self
            .ring_len()?
            .checked_mul(F32)
            .ok_or_else(|| EngError::BadRequest("the n-gram ring overflows".to_owned()))?;
        let total = n
            .checked_mul(width)
            .ok_or_else(|| EngError::BadRequest("the n-gram residual add overflows".to_owned()))?;
        let total_bytes = total.checked_mul(F32).ok_or_else(|| {
            EngError::BadRequest("the n-gram residual add bytes overflow".to_owned())
        })?;
        // Preflight full-chunk bounds, alignment, and cross-strip disjointness before launching
        // any kernel or mutating `self.ring`.
        let full_next = next.slice(0, total_bytes)?;
        let full_cur = cur.slice(0, total_bytes)?;
        let full_update = self.update.slice(0, total_bytes)?;
        for (name, range) in [
            ("next", full_next),
            ("cur", full_cur),
            ("update", full_update),
        ] {
            if !range.offset().is_multiple_of(F32) {
                return Err(EngError::BadRequest(format!(
                    "the n-gram {name} range offset {} is not 4-byte aligned",
                    range.offset()
                )));
            }
        }
        if full_next.overlaps(&full_cur) || full_next.overlaps(&full_update) {
            return Err(EngError::BadRequest(
                "the n-gram next range overlaps cur or update".to_owned(),
            ));
        }
        for token in 0..n {
            let at = token.checked_mul(width_bytes).ok_or_else(|| {
                EngError::BadRequest("the n-gram token offset overflows".to_owned())
            })?;
            let value_at = token.checked_mul(hidden_bytes).ok_or_else(|| {
                EngError::BadRequest("the n-gram value offset overflows".to_owned())
            })?;
            ctx.ple_gate(
                stream,
                PleGateCall {
                    keys: self.keys.slice(at, width_bytes)?,
                    hyper: cur.slice(at, width_bytes)?,
                    value: self.projected.slice(value_at, hidden_bytes)?,
                    norm_key: self.norm_key,
                    norm_query: self.norm_query,
                    norm_conv: self.norm_conv,
                    gated: self.gated.slice(0, width_bytes)?,
                    normed: self.normed.slice(0, width_bytes)?,
                    eps: self.eps,
                    branches: self.branches,
                    hidden: self.hidden,
                },
            )?;
            ctx.ple_conv(
                stream,
                PleConvCall {
                    gated: self.gated.slice(0, width_bytes)?,
                    normed: self.normed.slice(0, width_bytes)?,
                    conv: self.conv,
                    ring: self.ring.slice(0, ring_bytes)?,
                    out: self.update.slice(at, width_bytes)?,
                    width,
                    conv_kernel: self.conv_kernel,
                    ngram: self.ngram,
                },
            )?;
        }
        for (done, take) in row_add_strips(total, MAX_ROW_ADD_ELEMS) {
            let off = done.checked_mul(F32).ok_or_else(|| {
                EngError::BadRequest("the n-gram strip offset overflows".to_owned())
            })?;
            let bytes = take.checked_mul(F32).ok_or_else(|| {
                EngError::BadRequest("the n-gram strip bytes overflow".to_owned())
            })?;
            ctx.row_add(
                stream,
                RowAddCall {
                    out: full_next.slice(off, bytes)?,
                    x: full_cur.slice(off, bytes)?,
                    y: full_update.slice(off, bytes)?,
                    n: take,
                    flag: None,
                    fused: false,
                },
            )?;
        }
        Ok(())
    }
}

#[cfg(all(feature = "native-metal", target_os = "macos", target_arch = "aarch64"))]
use crate::kernels::metal::resident::dense_gemv::{
    DenseDtype as MetalDenseDtype, DenseGemvCall as MetalDenseGemvCall,
    DenseGemvShape as MetalDenseGemvShape,
};
#[cfg(all(feature = "native-metal", target_os = "macos", target_arch = "aarch64"))]
use crate::kernels::metal::resident::ple_block::{
    PleConvCall as MetalPleConvCall, PleGateCall as MetalPleGateCall,
    PleRowsCall as MetalPleRowsCall,
};
#[cfg(all(feature = "native-metal", target_os = "macos", target_arch = "aarch64"))]
use crate::kernels::metal::resident::row_add::{ROW_ADD_MAX_N, RowAddCall as MetalRowAddCall};
#[cfg(all(feature = "native-metal", target_os = "macos", target_arch = "aarch64"))]
use crate::kernels::metal::{DeviceRange as MetalRange, MetalFrame};

/// The Metal n-gram block of a model on the unified device.
///
/// Mirrors [`NgramBlock`] over Metal `ple_block`, `dense_gemv`, and `row_add` kernels.
/// [`Self::project`] decodes IQ4_NL rows starting at offset 0 (safe for 90-byte `head_dim = 160`
/// rows under `RANGE_ALIGN = 4`) and projects keys and values. [`Self::fold`] gates and convolves
/// each token in order before adding the update into the residual stream.
#[cfg(all(feature = "native-metal", target_os = "macos", target_arch = "aarch64"))]
#[cfg_attr(
    not(test),
    allow(
        dead_code,
        reason = "wired into the Metal Qwen4 step runner in a follow-up slice"
    )
)]
pub(crate) struct MetalNgramBlock<'a> {
    pub(crate) branches: usize,
    pub(crate) hidden: usize,
    pub(crate) embed: usize,
    pub(crate) rows_per_token: usize,
    pub(crate) row_dim: usize,
    pub(crate) row_bytes: usize,
    pub(crate) conv_kernel: usize,
    pub(crate) ngram: usize,
    pub(crate) eps: f32,
    pub(crate) scale: f32,
    pub(crate) dtype: MetalDenseDtype,
    pub(crate) key: MetalRange<'a>,
    pub(crate) value: MetalRange<'a>,
    pub(crate) norm_key: MetalRange<'a>,
    pub(crate) norm_query: MetalRange<'a>,
    pub(crate) norm_conv: MetalRange<'a>,
    pub(crate) conv: MetalRange<'a>,
    pub(crate) raw: MetalRange<'a>,
    pub(crate) rows: MetalRange<'a>,
    pub(crate) keys: MetalRange<'a>,
    pub(crate) projected: MetalRange<'a>,
    pub(crate) gated: MetalRange<'a>,
    pub(crate) normed: MetalRange<'a>,
    pub(crate) update: MetalRange<'a>,
    pub(crate) ring: MetalRange<'a>,
}

#[cfg(all(feature = "native-metal", target_os = "macos", target_arch = "aarch64"))]
#[cfg_attr(
    not(test),
    allow(
        dead_code,
        reason = "wired into the Metal Qwen4 step runner in a follow-up slice"
    )
)]
impl MetalNgramBlock<'_> {
    /// Returns the total stream width of one token, validated against overflow.
    pub(crate) fn checked_width(&self) -> Result<usize, EngError> {
        self.branches
            .checked_mul(self.hidden)
            .ok_or_else(|| EngError::BadRequest("the n-gram width overflows".to_owned()))
    }

    /// Returns the element count of the session convolution ring.
    pub(crate) fn ring_len(&self) -> Result<usize, EngError> {
        ring_len(self.checked_width()?, self.conv_kernel, self.ngram)
    }

    /// Validates block dimensions against the shared Metal kernel rules.
    pub(crate) fn check(&self) -> Result<(), EngError> {
        let width = self.checked_width()?;
        if width == 0 || !width.is_multiple_of(32) {
            return Err(EngError::BadRequest(format!(
                "an n-gram block folds into streams of {width} values, which is not a positive multiple of 32"
            )));
        }
        if self.rows_per_token == 0 || self.embed == 0 {
            return Err(EngError::BadRequest(
                "an n-gram block requires positive rows_per_token and embed".to_owned(),
            ));
        }
        if self.conv_kernel < 2 {
            return Err(EngError::BadRequest(
                "an n-gram block requires conv_kernel >= 2".to_owned(),
            ));
        }
        self.ring_len().map(drop)
    }

    /// Returns total scratch bytes needed for a chunk of `rows` tokens.
    pub(crate) fn workspace_bytes(&self, rows: usize) -> Result<u64, EngError> {
        let overflow = || EngError::MemoryPlan("the n-gram workspace overflows".to_owned());
        let width = self.checked_width().map_err(|_| overflow())?;
        let floats = |count: usize| -> Result<u64, EngError> {
            count
                .checked_mul(F32)
                .map(|bytes| bytes as u64)
                .ok_or_else(overflow)
        };
        let stored = rows
            .checked_mul(self.rows_per_token)
            .and_then(|count| count.checked_mul(self.row_bytes))
            .ok_or_else(|| EngError::MemoryPlan("the n-gram rows overflow".to_owned()))?;
        let mut total = stored as u64;
        for count in [
            rows.checked_mul(self.embed).ok_or_else(overflow)?,
            rows.checked_mul(width).ok_or_else(overflow)?,
            rows.checked_mul(self.hidden).ok_or_else(overflow)?,
            rows.checked_mul(width).ok_or_else(overflow)?,
            width,
            width,
        ] {
            total = total.checked_add(floats(count)?).ok_or_else(overflow)?;
        }
        Ok(total)
    }

    /// Decodes the chunk's IQ4_NL rows at offset 0 and projects keys and values on Metal.
    pub(crate) fn project(&self, frame: &MetalFrame, n: usize) -> Result<(), EngError> {
        self.check()?;
        if n == 0 {
            return Ok(());
        }
        let width = self.checked_width()?;
        let rows_count = n
            .checked_mul(self.rows_per_token)
            .ok_or_else(|| EngError::BadRequest("the n-gram row count overflows".to_owned()))?;
        let raw_bytes = rows_count
            .checked_mul(self.row_bytes)
            .ok_or_else(|| EngError::BadRequest("the n-gram raw bytes overflow".to_owned()))?;
        let embed_bytes = n
            .checked_mul(self.embed)
            .and_then(|elems| elems.checked_mul(F32))
            .ok_or_else(|| EngError::BadRequest("the n-gram embed bytes overflow".to_owned()))?;
        let key_bytes = n
            .checked_mul(width)
            .and_then(|elems| elems.checked_mul(F32))
            .ok_or_else(|| {
                EngError::BadRequest("the n-gram projection bytes overflow".to_owned())
            })?;
        let value_bytes = n
            .checked_mul(self.hidden)
            .and_then(|elems| elems.checked_mul(F32))
            .ok_or_else(|| {
                EngError::BadRequest("the n-gram projection bytes overflow".to_owned())
            })?;
        let raw_range = self.raw.slice(0, raw_bytes)?;
        let rows_range = self.rows.slice(0, embed_bytes)?;
        let keys_range = self.keys.slice(0, key_bytes)?;
        let value_range = self.projected.slice(0, value_bytes)?;
        let key_w_bytes = width
            .checked_mul(self.embed)
            .and_then(|elems| elems.checked_mul(size_of::<u16>()))
            .ok_or_else(|| {
                EngError::BadRequest("the n-gram key weight bytes overflow".to_owned())
            })?;
        let val_w_bytes = self
            .hidden
            .checked_mul(self.embed)
            .and_then(|elems| elems.checked_mul(size_of::<u16>()))
            .ok_or_else(|| {
                EngError::BadRequest("the n-gram value weight bytes overflow".to_owned())
            })?;
        let key_w = self.key.slice(0, key_w_bytes)?;
        let val_w = self.value.slice(0, val_w_bytes)?;
        for (name, range) in [
            ("raw", raw_range),
            ("rows", rows_range),
            ("keys", keys_range),
            ("projected", value_range),
            ("key", key_w),
            ("value", val_w),
        ] {
            if !range.offset().is_multiple_of(F32) {
                return Err(EngError::BadRequest(format!(
                    "the n-gram {name} range offset {} is not 4-byte aligned",
                    range.offset()
                )));
            }
        }
        if rows_range.overlaps(&raw_range)
            || keys_range.overlaps(&key_w)
            || keys_range.overlaps(&rows_range)
            || value_range.overlaps(&val_w)
            || value_range.overlaps(&rows_range)
        {
            return Err(EngError::BadRequest(
                "the n-gram project output overlaps an input range".to_owned(),
            ));
        }
        let mut enc = frame.borrow_mut();
        enc.ple_rows(MetalPleRowsCall {
            out: rows_range,
            raw: raw_range,
            scale: self.scale,
            rows: rows_count,
            head_dim: self.row_dim,
        })?;
        for (features, weight, out) in [
            (width, key_w, keys_range),
            (self.hidden, val_w, value_range),
        ] {
            enc.dense_gemv(MetalDenseGemvCall {
                shape: MetalDenseGemvShape::packed(n, features, self.embed),
                dtype: self.dtype,
                w: weight,
                x: rows_range,
                y: out,
            })?;
        }
        Ok(())
    }

    /// Gates and convolves each token sequentially on Metal, then writes `next = cur + update`.
    pub(crate) fn fold(
        &self,
        frame: &MetalFrame,
        cur: MetalRange<'_>,
        next: MetalRange<'_>,
        n: usize,
    ) -> Result<(), EngError> {
        self.fold_with_rings(frame, cur, next, n, None)
    }

    /// Gates and convolves one token per session against disjoint per-session rings on Metal, then
    /// writes `next = cur + update` in one batched pass.
    pub(crate) fn fold_multi_ring(
        &self,
        frame: &MetalFrame,
        cur: MetalRange<'_>,
        next: MetalRange<'_>,
        rings: &[MetalRange<'_>],
    ) -> Result<(), EngError> {
        self.fold_with_rings(frame, cur, next, rings.len(), Some(rings))
    }

    fn validate_fold_ring(
        ring: MetalRange<'_>,
        index: usize,
        disjoint: [MetalRange<'_>; 4],
        all_inputs: &[MetalRange<'_>],
    ) -> Result<(), EngError> {
        if !ring.offset().is_multiple_of(F32) {
            return Err(EngError::BadRequest(format!(
                "the n-gram ring[{index}] range offset {} is not 4-byte aligned",
                ring.offset()
            )));
        }
        if disjoint.iter().any(|r| ring.overlaps(r)) || all_inputs.iter().any(|r| ring.overlaps(r))
        {
            return Err(EngError::BadRequest(format!(
                "the n-gram ring[{index}] range overlaps another fold range"
            )));
        }
        Ok(())
    }

    fn resolve_fold_rings<'a>(
        &'a self,
        multi_rings: Option<&[MetalRange<'a>]>,
        n: usize,
        ring_bytes: usize,
        disjoint: [MetalRange<'_>; 4],
        all_inputs: &[MetalRange<'_>],
    ) -> Result<Vec<MetalRange<'a>>, EngError> {
        let mut ring_ranges = Vec::with_capacity(if multi_rings.is_some() { n } else { 1 });
        match multi_rings {
            Some(rings) => {
                if rings.len() != n {
                    return Err(EngError::BadRequest(format!(
                        "the n-gram multi-ring count {} does not match token count {n}",
                        rings.len()
                    )));
                }
                for (i, ring) in rings.iter().enumerate() {
                    let sliced = ring.slice(0, ring_bytes)?;
                    Self::validate_fold_ring(sliced, i, disjoint, all_inputs)?;
                    ring_ranges.push(sliced);
                }
                for i in 0..ring_ranges.len() {
                    for j in (i + 1)..ring_ranges.len() {
                        if ring_ranges[i].overlaps(&ring_ranges[j]) {
                            return Err(EngError::BadRequest(format!(
                                "the n-gram ring[{i}] and ring[{j}] ranges overlap"
                            )));
                        }
                    }
                }
            }
            None => {
                let sliced = self.ring.slice(0, ring_bytes)?;
                Self::validate_fold_ring(sliced, 0, disjoint, all_inputs)?;
                ring_ranges.push(sliced);
            }
        }
        Ok(ring_ranges)
    }

    fn fold_with_rings(
        &self,
        frame: &MetalFrame,
        cur: MetalRange<'_>,
        next: MetalRange<'_>,
        n: usize,
        multi_rings: Option<&[MetalRange<'_>]>,
    ) -> Result<(), EngError> {
        self.check()?;
        if n == 0 {
            return Ok(());
        }
        let width = self.checked_width()?;
        if width > (1 << 22) || self.conv_kernel > 16 || self.ngram > 16 {
            return Err(EngError::BadRequest(
                "the n-gram fold dimensions exceed Metal kernel limits".to_owned(),
            ));
        }
        let width_bytes = width
            .checked_mul(F32)
            .ok_or_else(|| EngError::BadRequest("the n-gram width overflows".to_owned()))?;
        let hidden_bytes = self
            .hidden
            .checked_mul(F32)
            .ok_or_else(|| EngError::BadRequest("the n-gram hidden width overflows".to_owned()))?;
        let conv_bytes = width
            .checked_mul(self.conv_kernel)
            .and_then(|elems| elems.checked_mul(F32))
            .ok_or_else(|| EngError::BadRequest("the n-gram conv bytes overflow".to_owned()))?;
        let ring_bytes = self
            .ring_len()?
            .checked_mul(F32)
            .ok_or_else(|| EngError::BadRequest("the n-gram ring overflows".to_owned()))?;
        let total = n
            .checked_mul(width)
            .ok_or_else(|| EngError::BadRequest("the n-gram residual add overflows".to_owned()))?;
        let total_bytes = total.checked_mul(F32).ok_or_else(|| {
            EngError::BadRequest("the n-gram residual add bytes overflow".to_owned())
        })?;
        let value_bytes = n
            .checked_mul(hidden_bytes)
            .ok_or_else(|| EngError::BadRequest("the n-gram value bytes overflow".to_owned()))?;
        let full_next = next.slice(0, total_bytes)?;
        let full_cur = cur.slice(0, total_bytes)?;
        let full_update = self.update.slice(0, total_bytes)?;
        let full_keys = self.keys.slice(0, total_bytes)?;
        let full_projected = self.projected.slice(0, value_bytes)?;
        let norm_key = self.norm_key.slice(0, width_bytes)?;
        let norm_query = self.norm_query.slice(0, width_bytes)?;
        let norm_conv = self.norm_conv.slice(0, width_bytes)?;
        let conv = self.conv.slice(0, conv_bytes)?;
        let gated_range = self.gated.slice(0, width_bytes)?;
        let normed_range = self.normed.slice(0, width_bytes)?;
        for (name, range) in [
            ("next", full_next),
            ("cur", full_cur),
            ("update", full_update),
            ("keys", full_keys),
            ("projected", full_projected),
            ("norm_key", norm_key),
            ("norm_query", norm_query),
            ("norm_conv", norm_conv),
            ("conv", conv),
            ("gated", gated_range),
            ("normed", normed_range),
        ] {
            if !range.offset().is_multiple_of(F32) {
                return Err(EngError::BadRequest(format!(
                    "the n-gram {name} range offset {} is not 4-byte aligned",
                    range.offset()
                )));
            }
        }
        let all_inputs = [
            full_keys,
            full_cur,
            full_projected,
            norm_key,
            norm_query,
            norm_conv,
            conv,
        ];
        if full_next.overlaps(&full_cur)
            || full_next.overlaps(&full_update)
            || full_cur.overlaps(&full_update)
            || gated_range.overlaps(&normed_range)
            || conv.overlaps(&full_update)
            || all_inputs
                .iter()
                .any(|r| gated_range.overlaps(r) || normed_range.overlaps(r))
            || gated_range.overlaps(&full_update)
            || normed_range.overlaps(&full_update)
        {
            return Err(EngError::BadRequest(
                "the n-gram fold ranges overlap".to_owned(),
            ));
        }
        let ring_ranges = self.resolve_fold_rings(
            multi_rings,
            n,
            ring_bytes,
            [full_next, full_update, gated_range, normed_range],
            &all_inputs,
        )?;
        let mut enc = frame.borrow_mut();
        for token in 0..n {
            let at = token.checked_mul(width_bytes).ok_or_else(|| {
                EngError::BadRequest("the n-gram token offset overflows".to_owned())
            })?;
            let value_at = token.checked_mul(hidden_bytes).ok_or_else(|| {
                EngError::BadRequest("the n-gram value offset overflows".to_owned())
            })?;
            let ring_range = if multi_rings.is_some() {
                ring_ranges[token]
            } else {
                ring_ranges[0]
            };
            enc.ple_gate(MetalPleGateCall {
                keys: full_keys.slice(at, width_bytes)?,
                hyper: full_cur.slice(at, width_bytes)?,
                value: full_projected.slice(value_at, hidden_bytes)?,
                norm_key,
                norm_query,
                norm_conv,
                gated: gated_range,
                normed: normed_range,
                eps: self.eps,
                branches: self.branches,
                hidden: self.hidden,
            })?;
            enc.ple_conv(MetalPleConvCall {
                gated: gated_range,
                normed: normed_range,
                conv,
                ring: ring_range,
                out: full_update.slice(at, width_bytes)?,
                width,
                conv_kernel: self.conv_kernel,
                ngram: self.ngram,
            })?;
        }
        for (done, take) in row_add_strips(total, ROW_ADD_MAX_N) {
            let off = done.checked_mul(F32).ok_or_else(|| {
                EngError::BadRequest("the n-gram strip offset overflows".to_owned())
            })?;
            let bytes = take.checked_mul(F32).ok_or_else(|| {
                EngError::BadRequest("the n-gram strip bytes overflow".to_owned())
            })?;
            enc.row_add(MetalRowAddCall {
                out: full_next.slice(off, bytes)?,
                x: full_cur.slice(off, bytes)?,
                y: full_update.slice(off, bytes)?,
                n: take,
                flag: None,
                fused: false,
            })?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;

    /// A table of four-byte rows; a token hashes to `rows_per_token` rows of `(token + head) % 4`,
    /// so tokens that share a row id share the row.
    struct Table {
        reads: Mutex<Vec<u64>>,
        rows_per_token: usize,
    }

    impl Table {
        fn new(rows_per_token: usize) -> Self {
            Self {
                reads: Mutex::new(Vec::new()),
                rows_per_token,
            }
        }
    }

    impl NgramRowSource for Table {
        fn row_dim(&self) -> usize {
            4
        }
        fn row_bytes(&self) -> usize {
            4
        }
        fn plan(&self, history: &[u32], token: u32) -> Result<RowPlan, EngError> {
            let rows = (0..self.rows_per_token)
                .map(|head| u64::from((token + head as u32) % 4))
                .collect();
            let mut history = history.to_vec();
            history.push(token);
            Ok(RowPlan { rows, history })
        }
        fn read_rows(&self, rows: &[u64], out: &mut Vec<u8>) -> Result<(), EngError> {
            self.reads.lock().unwrap().extend_from_slice(rows);
            for row in rows {
                out.extend_from_slice(&(*row as u32).to_le_bytes());
            }
            Ok(())
        }
    }

    fn ids(bytes: &[u8]) -> Vec<u32> {
        bytes
            .chunks(4)
            .map(|row| u32::from_le_bytes(row.try_into().unwrap()))
            .collect()
    }

    #[test]
    fn a_chunk_reads_every_distinct_row_once_and_keeps_token_order() {
        let table = Table::new(2);
        // Token 3 hashes to [3, 0] and token 4 to [0, 1]: row 0 is asked for twice.
        let batch = gather(&table, &[1], &[3, 4]).unwrap();
        assert_eq!(batch.rows_per_token, 2);
        assert_eq!(
            batch.row_dim, 4,
            "the batch carries the row width a block decodes by"
        );
        assert_eq!(
            batch.history,
            vec![1, 3, 4],
            "the history runs through the chunk"
        );
        assert_eq!(
            *table.reads.lock().unwrap(),
            vec![0, 1, 3],
            "the distinct rows are read once, in ascending order"
        );
        assert_eq!(
            ids(&batch.bytes),
            vec![3, 0, 0, 1],
            "the rows come back in token order, duplicates included"
        );
    }

    #[test]
    fn a_source_that_returns_the_wrong_bytes_is_refused() {
        struct Short;
        impl NgramRowSource for Short {
            fn row_dim(&self) -> usize {
                4
            }
            fn row_bytes(&self) -> usize {
                4
            }
            fn plan(&self, _: &[u32], _: u32) -> Result<RowPlan, EngError> {
                Ok(RowPlan {
                    rows: vec![1],
                    history: Vec::new(),
                })
            }
            fn read_rows(&self, _: &[u64], out: &mut Vec<u8>) -> Result<(), EngError> {
                out.extend_from_slice(&[0, 0]);
                Ok(())
            }
        }
        assert!(matches!(
            gather(&Short, &[], &[1]),
            Err(EngError::BadRequest(message)) if message.contains("2 bytes for 1 rows of 4")
        ));
    }

    #[test]
    fn a_chunk_of_uneven_rows_is_refused() {
        struct Uneven;
        impl NgramRowSource for Uneven {
            fn row_dim(&self) -> usize {
                4
            }
            fn row_bytes(&self) -> usize {
                4
            }
            fn plan(&self, history: &[u32], token: u32) -> Result<RowPlan, EngError> {
                let mut history = history.to_vec();
                history.push(token);
                Ok(RowPlan {
                    rows: vec![u64::from(token); 1 + (token % 2) as usize],
                    history,
                })
            }
            fn read_rows(&self, rows: &[u64], out: &mut Vec<u8>) -> Result<(), EngError> {
                for row in rows {
                    out.extend_from_slice(&(*row as u32).to_le_bytes());
                }
                Ok(())
            }
        }
        assert!(matches!(
            gather(&Uneven, &[], &[1, 2]),
            Err(EngError::BadRequest(message)) if message.contains("different counts")
        ));
    }

    #[test]
    fn the_ring_holds_every_channel_s_taps() {
        assert_eq!(ring_len(8, 4, 3).unwrap(), 8 * 3 * 3);
        assert_eq!(ring_len(8, 1, 3).unwrap(), 0, "one tap keeps nothing");
        assert!(ring_len(8, 0, 3).is_err());
        assert!(ring_len(8, 4, 0).is_err());
        assert!(ring_len(usize::MAX, 4, 3).is_err());
    }

    #[test]
    fn row_add_strips_splits_exact_and_partial_tail() {
        assert_eq!(row_add_strips(0, 4_194_304), vec![]);
        assert_eq!(row_add_strips(96, 4_194_304), vec![(0, 96)]);
        assert_eq!(row_add_strips(4_194_304, 4_194_304), vec![(0, 4_194_304)]);
        assert_eq!(
            row_add_strips(4_194_304 + 32, 4_194_304),
            vec![(0, 4_194_304), (4_194_304, 32)]
        );
        assert_eq!(
            row_add_strips(8_388_608, 4_194_304),
            vec![(0, 4_194_304), (4_194_304, 4_194_304)]
        );
    }

    #[test]
    fn ngram_domain_accepts_valid_and_rejects_every_kernel_limit() {
        let base = NgramDomain {
            branches: 4,
            hidden: 256,
            embed: 64,
            rows_per_token: 2,
            row_dim: 32,
            row_bytes: 18,
            conv_kernel: 4,
            ngram: 2,
            scale: 0.25,
            source_row_dim: 32,
            source_row_bytes: 18,
        };
        assert_eq!(validate_ngram_domain("qwen4", base).unwrap(), 1024);

        let bad_cases = [
            NgramDomain {
                branches: 0,
                ..base
            },
            NgramDomain {
                branches: 65,
                ..base
            },
            NgramDomain { hidden: 0, ..base },
            NgramDomain {
                hidden: (1 << 20) + 1,
                ..base
            },
            NgramDomain {
                branches: 8,
                hidden: 1 << 20,
                ..base
            },
            NgramDomain {
                branches: 1,
                hidden: 30,
                ..base
            },
            NgramDomain {
                row_dim: 16,
                embed: 32,
                source_row_dim: 16,
                ..base
            },
            NgramDomain {
                row_dim: 33,
                embed: 66,
                source_row_dim: 33,
                ..base
            },
            NgramDomain {
                row_dim: 8224,
                embed: 16448,
                source_row_dim: 8224,
                ..base
            },
            NgramDomain {
                rows_per_token: 0,
                embed: 0,
                ..base
            },
            NgramDomain {
                rows_per_token: 65_537,
                embed: 65_537 * 32,
                ..base
            },
            NgramDomain { embed: 65, ..base },
            NgramDomain {
                row_bytes: 17,
                source_row_bytes: 17,
                ..base
            },
            NgramDomain {
                conv_kernel: 1,
                ..base
            },
            NgramDomain {
                conv_kernel: 17,
                ..base
            },
            NgramDomain { ngram: 0, ..base },
            NgramDomain { ngram: 17, ..base },
            NgramDomain {
                scale: f32::NAN,
                ..base
            },
            NgramDomain {
                scale: f32::INFINITY,
                ..base
            },
            NgramDomain {
                scale: f32::NEG_INFINITY,
                ..base
            },
            NgramDomain {
                source_row_dim: 64,
                ..base
            },
            NgramDomain {
                source_row_bytes: 36,
                ..base
            },
        ];
        for (idx, case) in bad_cases.into_iter().enumerate() {
            assert!(
                validate_ngram_domain("qwen4", case).is_err(),
                "expected bad case {idx} to be rejected"
            );
        }
    }

    #[cfg(feature = "native-cuda")]
    #[test]
    fn ngram_expected_bytes_tracks_independent_key_and_value_dtypes() {
        use crate::weights::GgufType;
        let width = 128;
        let hidden = 32;
        let embed = 64;
        let conv_kernel = 4;
        let q8_0_row_bytes = (embed / 32) * 34;
        let got = ngram_expected_bytes(
            width,
            hidden,
            embed,
            conv_kernel,
            DenseDtype::F16,
            DenseDtype::PackedGguf(GgufType::Q80),
        )
        .unwrap();
        assert_eq!(got[0], width * embed * 2);
        assert_eq!(got[1], hidden * q8_0_row_bytes);
        assert_eq!(got[2], width * 4);
        assert_eq!(got[3], width * 4);
        assert_eq!(got[4], width * 4);
        assert_eq!(got[5], width * conv_kernel * 4);

        let swapped = ngram_expected_bytes(
            width,
            hidden,
            embed,
            conv_kernel,
            DenseDtype::PackedGguf(GgufType::Q80),
            DenseDtype::F32,
        )
        .unwrap();
        assert_eq!(swapped[0], width * q8_0_row_bytes);
        assert_eq!(swapped[1], hidden * embed * 4);
    }
}
