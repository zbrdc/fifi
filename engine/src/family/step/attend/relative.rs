//! Relative scoring for the attention of a step: grouped heads of 128 with no rotary
//! positions, a learned bias by distance from the current token, one zero-value sink per query
//! head and a sigmoid gate on every output channel, over rings of processed keys and values.
//!
//! A row takes two calls. [`prep_row`] makes the projected rows final: the query and the
//! relative coefficients are clipped by head (each with its own per-channel scale), the raw key
//! and value are convolved with their histories (the [`conv`] arithmetic), the key is clipped by
//! head and the value normed by head with no gain. [`attend_row`] then scores the row against
//! its rings, writing the row's cell, and projects and convolves the output into the caller's
//! row.

use super::super::conv::{self, Ring as ConvRing, Row as ConvRow, Variant};
use super::super::rows::{DefaultDevice, Device};
use crate::EngError;
#[cfg(feature = "native-cuda")]
use crate::kernels::cuda::resident::relative_attention::{
    HEAD_DIM as CUDA_HEAD_DIM, LogScale, RelativeAttentionCall, RelativeAttentionTile,
};
#[cfg(all(test, feature = "native-cuda"))]
use crate::kernels::cuda::resident::relative_prep::PrepMath;
#[cfg(feature = "native-cuda")]
use crate::kernels::cuda::resident::relative_prep::{KvPrepShape, PrepShape};
#[cfg(feature = "native-cuda")]
use crate::kernels::cuda::{CudaContext, DeviceRange, DeviceStream};
#[cfg(all(feature = "native-metal", target_os = "macos", target_arch = "aarch64"))]
use crate::kernels::metal::{RELATIVE_HEAD_DIM, RELATIVE_PREP_TAPS};

const HEAD_DIM: usize = 128;
const PREP_TAPS: usize = 4;

#[cfg(feature = "native-cuda")]
const _: () = assert!(HEAD_DIM == CUDA_HEAD_DIM && PREP_TAPS == PrepShape::TAPS);
#[cfg(all(feature = "native-metal", target_os = "macos", target_arch = "aarch64"))]
const _: () = assert!(HEAD_DIM == RELATIVE_HEAD_DIM && PREP_TAPS == RELATIVE_PREP_TAPS);

/// The rows one relative attention row is scored from: the query, the relative coefficients,
/// the sink logits and the gate logits (query wide), and the processed key and value.
pub(crate) struct Scored<'a, D: Device = DefaultDevice> {
    pub(crate) q: D::Range<'a>,
    pub(crate) relative: D::Range<'a>,
    pub(crate) sinks: D::Range<'a>,
    pub(crate) gates: D::Range<'a>,
    pub(crate) k: D::Range<'a>,
    pub(crate) v: D::Range<'a>,
}

impl<D: Device> Clone for Scored<'_, D> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<D: Device> Copy for Scored<'_, D> {}

impl<'a, D: Device> Scored<'a, D> {
    /// Builds [`Scored`] from the projection-order array `[q, k, v, relative, sinks, gates]`.
    pub(crate) fn from_order([q, k, v, relative, sinks, gates]: [D::Range<'a>; 6]) -> Self {
        Self {
            q,
            relative,
            sinks,
            gates,
            k,
            v,
        }
    }
}

/// The constant rows of the prep: the per-channel clip scales of the query and of the
/// relative coefficients, and the key and value convolution taps (static, or the effective
/// taps of a convolution with projected deltas).
pub(crate) struct PrepWeights<'a, D: Device = DefaultDevice> {
    pub(crate) query_scale: D::Range<'a>,
    pub(crate) relative_scale: D::Range<'a>,
    pub(crate) key_taps: D::Range<'a>,
    pub(crate) value_taps: D::Range<'a>,
}

impl<D: Device> Clone for PrepWeights<'_, D> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<D: Device> Copy for PrepWeights<'_, D> {}

/// One row's prep: the shape, the limits, the rows (the prep rewrites `q` and `relative` in
/// place and writes `k` and `v` from the raw projections), the `TAPS - 1` newest raw keys and
/// values of the visit (shifted in place), the prep status words (one shared word, then one
/// per head), and the row's position, which only a log scale reads.
pub(crate) struct PrepRow<'a, D: Device = DefaultDevice> {
    pub(crate) shape: D::PrepShape,
    pub(crate) math: D::PrepMath,
    pub(crate) rows: Scored<'a, D>,
    pub(crate) raw_k: D::Range<'a>,
    pub(crate) raw_v: D::Range<'a>,
    pub(crate) weights: PrepWeights<'a, D>,
    pub(crate) key_history: D::Range<'a>,
    pub(crate) value_history: D::Range<'a>,
    pub(crate) status: D::Range<'a>,
    pub(crate) pos: D::PrepPos<'a>,
}

/// Makes one row's projections final for [`attend_row`] on the build's [`DefaultDevice`].
pub(crate) fn prep_row(
    ctx: &<DefaultDevice as Device>::Context,
    stream: &<DefaultDevice as Device>::Stream,
    row: PrepRow<'_, DefaultDevice>,
) -> Result<(), EngError> {
    prep_row_on(ctx, stream, row)
}

/// Makes one row's projections final for [`attend_row_on`]. A sink or gate that is not finite,
/// or any value of the prep that is not finite, marks the head's status word.
pub(crate) fn prep_row_on<D: Device>(
    ctx: &D::Context,
    stream: &D::Stream,
    row: PrepRow<'_, D>,
) -> Result<(), EngError> {
    let Scored {
        q,
        relative,
        sinks,
        gates,
        k,
        v,
    } = row.rows;
    let (raw_k, raw_v) = (row.raw_k, row.raw_v);
    let w = row.weights;
    D::relative_prep_row(
        ctx,
        stream,
        [
            q,
            relative,
            raw_k,
            raw_v,
            k,
            v,
            sinks,
            gates,
            w.query_scale,
            w.relative_scale,
            w.key_taps,
            w.value_taps,
            row.key_history,
            row.value_history,
            row.status,
        ],
        row.shape,
        PREP_TAPS - 1,
        row.math,
        row.pos,
    )
}

/// The rings of one visit and its bias table (`[dims][extent]`, distance zero the current
/// token), plus optional split-K decode scratch `(range, splits)` for long-context rings.
pub(crate) struct Rings<'a, D: Device = DefaultDevice> {
    pub(crate) shape: D::RelativeAttentionShape,
    pub(crate) kv_format: D::RelativeKvFormat,
    pub(crate) hadamard_sign_seed: Option<u64>,
    pub(crate) table: D::Range<'a>,
    pub(crate) k: D::Range<'a>,
    pub(crate) v: D::Range<'a>,
    pub(crate) split: Option<(D::Range<'a>, usize)>,
}

impl<D: Device> Clone for Rings<'_, D> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<D: Device> Copy for Rings<'_, D> {}

/// The output projection of the attended row and the short convolution after it.
pub(crate) struct Output<'a, D: Device = DefaultDevice> {
    pub(crate) weight: D::Range<'a>,
    pub(crate) dtype: D::DenseDtype,
    /// The rows of the projection.
    pub(crate) rows: usize,
    pub(crate) conv_taps: D::Range<'a>,
    pub(crate) conv_history: D::Range<'a>,
}

impl<D: Device> Clone for Output<'_, D> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<D: Device> Copy for Output<'_, D> {}

/// One row's scoring and output: the rows [`prep_row`] made final, the position word, the
/// status word of the scoring and the health word of the convolution, two scratch rows (the
/// attended row, query wide, and its projection), and the caller's row.
pub(crate) struct AttendRow<'a, D: Device = DefaultDevice> {
    pub(crate) rows: Scored<'a, D>,
    pub(crate) rings: Rings<'a, D>,
    pub(crate) output: Output<'a, D>,
    pub(crate) pos: D::Range<'a>,
    pub(crate) status: D::Range<'a>,
    pub(crate) conv_health: D::Range<'a>,
    pub(crate) attended: D::Range<'a>,
    pub(crate) projected: D::Range<'a>,
    pub(crate) out: D::Range<'a>,
}

/// Scores one row against its rings (writing its cell), then projects and convolves the
/// attended row into `out`, on the build's [`DefaultDevice`].
pub(crate) fn attend_row(
    ctx: &<DefaultDevice as Device>::Context,
    stream: &<DefaultDevice as Device>::Stream,
    row: AttendRow<'_, DefaultDevice>,
) -> Result<(), EngError> {
    attend_row_on(ctx, stream, row)
}

/// Scores one row against its rings (writing its cell), then projects and convolves the
/// attended row into `out`, on device `D`.
pub(crate) fn attend_row_on<D: Device>(
    ctx: &D::Context,
    stream: &D::Stream,
    row: AttendRow<'_, D>,
) -> Result<(), EngError> {
    let Scored {
        q,
        relative,
        sinks,
        gates,
        k,
        v,
    } = row.rows;
    D::relative_attention_row(
        ctx,
        stream,
        row.rings.shape,
        row.rings.kv_format,
        row.rings.hadamard_sign_seed,
        [
            row.attended,
            row.rings.k,
            row.rings.v,
            row.status,
            q,
            k,
            v,
            relative,
            row.rings.table,
            sinks,
            gates,
            row.pos,
        ],
        row.rings.split,
    )?;
    let output = row.output;
    let query_channels = D::relative_query_heads(row.rings.shape) * HEAD_DIM;
    let width = D::range_bytes(row.out) / size_of::<f32>();
    D::dense_matvec_row(
        ctx,
        stream,
        output.dtype,
        output.rows,
        query_channels,
        output.weight,
        row.attended,
        row.projected,
    )?;
    conv::row_on::<D>(
        ctx,
        stream,
        Variant::Residual,
        ConvRing::<D>::newest_first(output.conv_history, width, PREP_TAPS),
        ConvRow {
            input: row.projected,
            taps: output.conv_taps,
            out: row.out,
            add: None,
            health: row.conv_health,
        },
    )
}

/// In-place query and relative-coefficient clip over a chunk of rows, with optional log-length
/// position scaling starting at the chunk's first position.
#[cfg(feature = "native-cuda")]
pub(crate) struct QueryClipRows<'a> {
    pub(crate) shape: <DefaultDevice as Device>::RelativeAttentionShape,
    pub(crate) rows: usize,
    /// Bytes of raw K and V columns between query and relative in each row of `side`.
    pub(crate) raw_kv_bytes: usize,
    pub(crate) limits: [f32; 2],
    pub(crate) log: Option<(LogScale, usize)>,
    pub(crate) side: DeviceRange<'a>,
    pub(crate) scales: DeviceRange<'a>,
    pub(crate) status: DeviceRange<'a>,
}

/// Causal convolution, key clip and value norm over a chunk of raw K and V rows, optionally
/// writing each row's position word beside its prepared K and V.
#[cfg(feature = "native-cuda")]
pub(crate) struct KvPrepRows<'a> {
    pub(crate) shape: KvPrepShape,
    pub(crate) raw: DeviceRange<'a>,
    pub(crate) history: DeviceRange<'a>,
    pub(crate) taps: DeviceRange<'a>,
    pub(crate) out: DeviceRange<'a>,
    pub(crate) status: DeviceRange<'a>,
}

/// One chunk's preparation: optional in-place query and relative clip and optional K and V
/// convolution, clip and norm. Each stage ORs non-finite flags into its status range.
#[cfg(feature = "native-cuda")]
pub(crate) struct PrepRows<'a> {
    pub(crate) query: Option<QueryClipRows<'a>>,
    pub(crate) kv: Option<KvPrepRows<'a>>,
}

/// Makes a chunk's projections final for [`attend_rows`].
#[cfg(feature = "native-cuda")]
pub(crate) fn prep_rows(
    ctx: &CudaContext,
    stream: &DeviceStream,
    rows: PrepRows<'_>,
) -> Result<(), EngError> {
    if let Some(q) = rows.query {
        ctx.relative_attention_clip_queries(
            stream,
            q.shape,
            [q.rows, q.raw_kv_bytes],
            (q.limits, q.log),
            [q.side, q.scales, q.status],
        )?;
    }
    if let Some(kv) = rows.kv {
        ctx.relative_prep_rows(
            stream,
            [kv.raw, kv.history, kv.taps, kv.out, kv.status],
            kv.shape,
        )?;
    }
    Ok(())
}

/// One row's ranges for [`attend_rows`] against [`Rings`].
#[cfg(feature = "native-cuda")]
pub(crate) struct ScoreRow<'a> {
    pub(crate) rows: Scored<'a>,
    pub(crate) pos: DeviceRange<'a>,
    pub(crate) status: DeviceRange<'a>,
    pub(crate) out: DeviceRange<'a>,
}

/// How a chunk of rows is scored against its rings: one immutable-snapshot query tile, or one
/// row at a time (which keeps the bits of repeated one-row steps).
#[cfg(feature = "native-cuda")]
pub(crate) enum ScoredRows<'a> {
    Tile {
        tile: RelativeAttentionTile,
        row: Box<ScoreRow<'a>>,
    },
    PerRow(Vec<ScoreRow<'a>>),
}

/// One chunk's scoring against its rings, either as a query tile or row by row.
#[cfg(feature = "native-cuda")]
pub(crate) struct AttendRows<'a> {
    pub(crate) rings: Rings<'a>,
    pub(crate) scored: ScoredRows<'a>,
}

/// Scores a chunk of rows against its rings, writing every row's cell.
#[cfg(feature = "native-cuda")]
pub(crate) fn attend_rows(
    ctx: &CudaContext,
    stream: &DeviceStream,
    rows: AttendRows<'_>,
) -> Result<(), EngError> {
    match rows.scored {
        ScoredRows::Tile { tile, row } => {
            ctx.relative_attention_tile(stream, attention_call(rows.rings, *row), tile)
        }
        ScoredRows::PerRow(calls) => {
            for row in calls {
                score_one(ctx, stream, rows.rings, row)?;
            }
            Ok(())
        }
    }
}

#[cfg(feature = "native-cuda")]
fn score_one<'a>(
    ctx: &CudaContext,
    stream: &DeviceStream,
    rings: Rings<'a>,
    row: ScoreRow<'a>,
) -> Result<(), EngError> {
    let call = attention_call(rings, row);
    match rings.split {
        Some((scratch, splits)) => ctx.relative_attention_split(stream, call, scratch, splits),
        None => ctx.relative_attention(stream, call),
    }
}

#[cfg(feature = "native-cuda")]
fn attention_call<'a>(rings: Rings<'a>, row: ScoreRow<'a>) -> RelativeAttentionCall<'a> {
    let Scored {
        q,
        relative,
        sinks,
        gates,
        k,
        v,
    } = row.rows;
    RelativeAttentionCall {
        shape: rings.shape,
        kv_format: rings.kv_format,
        hadamard_sign_seed: rings.hadamard_sign_seed,
        q,
        k,
        v,
        relative,
        sinks,
        gates,
        out: row.out,
        table: rings.table,
        pos: row.pos,
        status: row.status,
        k_cache: rings.k,
        v_cache: rings.v,
    }
}

#[cfg(all(test, feature = "native-cuda"))]
mod tests;
