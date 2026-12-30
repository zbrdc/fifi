//! Relative scoring for the attention of a step over rings of processed keys and values. It uses
//! grouped heads of 128 with no rotary positions, and a learned bias by distance from the current
//! token. Each query head has one zero-value sink, and every output channel has a sigmoid gate.
//!
//! A row takes two calls. [`prep_row`] makes the projected rows final. It clips the query and the
//! relative coefficients by head, each with its own per-channel scale. It convolves the raw key
//! and value with their histories (the [`conv`] arithmetic). It clips the key by head and norms the
//! value by head with no gain. [`attend_row`] then scores the row against its rings, writing the
//! row's cell. It projects and convolves the output into the caller's row.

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

/// The rows one relative attention row is scored from. These are the query, the relative
/// coefficients, the sink logits, the gate logits (query wide), and the processed key and value.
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

/// The constant rows of the prep: the per-channel clip scales of the query and of the relative
/// coefficients. This struct also holds the key and value convolution taps (static, or the
/// effective taps of a convolution with projected deltas).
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

/// One row's prep holds the shape, the limits and the rows. The prep rewrites `q` and `relative` in
/// place and writes `k` and `v` from the raw projections. This struct also holds the `TAPS - 1`
/// newest raw keys and values of the visit (shifted in place). It holds the prep status words (one
/// shared word, then one per head). It holds the row's position, which only a log scale reads.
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

/// One row's scoring and output holds the rows [`prep_row`] made final and the position word. It
/// holds the status word of the scoring and the health word of the convolution. It also holds two
/// scratch rows (the attended row, query wide, and its projection) and the caller's row.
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

/// Causal convolution, key clip and value norm over a chunk of raw K and V rows. This step
/// optionally writes each row's position word beside its prepared K and V.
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
/// row at a time. Scoring one row at a time keeps the bits of repeated one-row steps.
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

#[cfg(feature = "native-cuda")]
#[derive(Clone, Copy)]
pub(crate) struct RelativeRingSlot {
    pub(crate) shape: crate::kernels::cuda::resident::relative_attention::RelativeAttentionShape,
    pub(crate) cache_at: usize,
    pub(crate) cache_bytes: usize,
    pub(crate) is_global: bool,
}

#[cfg(feature = "native-cuda")]
pub(crate) struct RelativeKvPart {
    pub(crate) local_kv: Option<crate::kernels::cuda::DeviceBuffer>,
    pub(crate) buffers: Vec<Option<crate::kernels::cuda::DeviceBuffer>>,
    pub(crate) slots: Vec<RelativeRingSlot>,
    pub(crate) next_position: Vec<Option<usize>>,
    pub(crate) cells: usize,
}

#[cfg(feature = "native-cuda")]
impl RelativeKvPart {
    pub(crate) const fn cells(&self) -> usize {
        self.cells
    }

    pub(crate) fn global_count(&self) -> usize {
        self.buffers.iter().filter(|b| b.is_some()).count()
    }

    pub(crate) fn global_bytes(&self) -> u64 {
        self.buffers
            .iter()
            .enumerate()
            .filter(|(_, b)| b.is_some())
            .map(|(s, _)| (self.slots[s].cache_bytes as u64).saturating_mul(2))
            .sum()
    }

    /// Physical `(GlobalKv, SlidingWindowKv, RecurrentState)` device backing of this part.
    pub(crate) fn category_backed_bytes(&self) -> (u64, u64, u64) {
        let global = self.global_bytes();
        let sliding = if self.local_kv.is_some() {
            self.slots
                .iter()
                .filter(|s| !s.is_global)
                .map(|s| (s.cache_bytes as u64).saturating_mul(2))
                .sum()
        } else {
            0
        };
        (global, sliding, 0)
    }

    pub(crate) fn growth_delta_bytes(
        &self,
        kv_format: crate::kernels::cuda::resident::relative_attention::RelativeKvFormat,
        target: usize,
    ) -> Result<(u64, u64), EngError> {
        let old_total = self.global_bytes();
        let (mut new_total, mut max_visit) = (0u64, 0u64);
        for (slot, buf) in self.buffers.iter().enumerate() {
            if buf.is_none() {
                continue;
            }
            let mut sh = self.slots[slot].shape;
            sh.capacity = target;
            let [_, cb, ..] = sh.region_bytes_for(kv_format).ok_or_else(|| {
                EngError::BadRequest("CUDA progressive KV growth overflows".into())
            })?;
            let ring_bytes = (cb as u64).saturating_mul(2);
            new_total = new_total.saturating_add(ring_bytes);
            max_visit = max_visit.max(ring_bytes);
        }
        Ok((new_total.saturating_sub(old_total), max_visit))
    }

    pub(crate) fn bytes_at(
        &self,
        kv_format: crate::kernels::cuda::resident::relative_attention::RelativeKvFormat,
        cells: usize,
    ) -> u64 {
        let mut total = 0u64;
        for s in &self.slots {
            let mut sh = s.shape;
            if s.is_global {
                if cells == 0 {
                    continue;
                }
                sh.capacity = cells;
            }
            if let Some([_, cache_bytes, ..]) = sh.region_bytes_for(kv_format) {
                total = total.saturating_add((cache_bytes as u64).saturating_mul(2));
            }
        }
        total
    }

    pub(crate) fn allocate(
        context: &CudaContext,
        mut slots: Vec<RelativeRingSlot>,
        kv_format: crate::kernels::cuda::resident::relative_attention::RelativeKvFormat,
        cells: usize,
        allocate_local: bool,
    ) -> Result<(Self, usize), EngError> {
        let (local_kv, buffers, total) =
            allocate_relative_kv_part(context, &mut slots, kv_format, cells, allocate_local)?;
        let next_position = vec![None; slots.len()];
        Ok((
            Self {
                local_kv,
                buffers,
                slots,
                next_position,
                cells,
            },
            total,
        ))
    }

    pub(crate) fn swap_with(&mut self, other: &mut Self, active_cursors: &mut Vec<Option<usize>>) {
        std::mem::swap(&mut self.local_kv, &mut other.local_kv);
        std::mem::swap(&mut self.buffers, &mut other.buffers);
        std::mem::swap(&mut self.slots, &mut other.slots);
        std::mem::swap(&mut self.cells, &mut other.cells);
        std::mem::swap(active_cursors, &mut other.next_position);
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn grow_d2d(
        &mut self,
        context: &CudaContext,
        stream: &DeviceStream,
        kv_format: crate::kernels::cuda::resident::relative_attention::RelativeKvFormat,
        cursors: Option<&[Option<usize>]>,
        target_context: usize,
        populated_tokens: usize,
        min_free_floor: Option<u64>,
    ) -> Result<(u64, u64, usize, u64), EngError> {
        let old_context = self.cells;
        let active_cursors = cursors.unwrap_or(&self.next_position);
        let res = resize_relative_global_rings_d2d(
            context,
            stream,
            kv_format,
            &mut self.slots,
            &mut self.buffers,
            active_cursors,
            (old_context, target_context, populated_tokens),
            min_free_floor,
        )?;
        self.cells = target_context;
        Ok(res)
    }

    pub(crate) fn contract_global_to(
        &mut self,
        context: &CudaContext,
        stream: &DeviceStream,
        kv_format: crate::kernels::cuda::resident::relative_attention::RelativeKvFormat,
        target_context: usize,
    ) -> Result<(u64, u64, usize, u64), EngError> {
        stream.synchronize()?;
        let global_slots: Vec<usize> = self
            .buffers
            .iter()
            .enumerate()
            .filter_map(|(s, b)| b.is_some().then_some(s))
            .collect();
        let old_bytes = self.global_bytes();
        for &slot in &global_slots {
            self.buffers[slot] = None;
        }
        let mut new_bytes = 0u64;
        for &slot in &global_slots {
            let mut init_shape = self.slots[slot].shape;
            init_shape.capacity = target_context;
            let [_, init_cache_bytes, ..] =
                init_shape.region_bytes_for(kv_format).ok_or_else(|| {
                    EngError::BadRequest("CUDA progressive KV contraction overflows".into())
                })?;
            let ring_bytes = init_cache_bytes * 2;
            self.buffers[slot] = Some(context.allocate(ring_bytes)?);
            self.slots[slot].shape = init_shape;
            self.slots[slot].cache_bytes = init_cache_bytes;
            new_bytes = new_bytes.saturating_add(ring_bytes as u64);
        }
        self.cells = target_context;
        let free = context.memory_info()?.free as u64;
        Ok((old_bytes, new_bytes, global_slots.len(), free))
    }
}

#[cfg(feature = "native-cuda")]
#[allow(clippy::type_complexity)]
pub(crate) fn allocate_relative_kv_part(
    context: &CudaContext,
    slots: &mut [RelativeRingSlot],
    kv_format: crate::kernels::cuda::resident::relative_attention::RelativeKvFormat,
    cells: usize,
    allocate_local: bool,
) -> Result<
    (
        Option<crate::kernels::cuda::DeviceBuffer>,
        Vec<Option<crate::kernels::cuda::DeviceBuffer>>,
        usize,
    ),
    EngError,
> {
    let bad = |msg: &str| EngError::BadRequest(msg.to_owned());
    let (mut local_total, mut global_total) = (0usize, 0usize);
    for s in slots.iter_mut() {
        if s.is_global {
            s.shape.capacity = cells;
            let [_, cache_bytes, ..] = s
                .shape
                .region_bytes_for(kv_format)
                .ok_or_else(|| bad("CUDA global KV cache overflows"))?;
            (s.cache_at, s.cache_bytes) = (0, cache_bytes);
            global_total = global_total
                .checked_add(
                    cache_bytes
                        .checked_mul(2)
                        .ok_or_else(|| bad("CUDA global KV ring overflows"))?,
                )
                .ok_or_else(|| bad("CUDA global KV total overflows"))?;
        } else if allocate_local {
            let [_, cache_bytes, ..] = s
                .shape
                .region_bytes_for(kv_format)
                .ok_or_else(|| bad("CUDA local KV cache overflows"))?;
            (s.cache_at, s.cache_bytes) = (local_total, cache_bytes);
            local_total = local_total
                .checked_add(cache_bytes)
                .and_then(|t| t.checked_add(cache_bytes))
                .ok_or_else(|| bad("CUDA local KV total overflows"))?;
        }
    }
    let local_kv = (allocate_local && local_total > 0)
        .then(|| context.allocate(local_total))
        .transpose()?;
    let mut buffers = Vec::with_capacity(slots.len());
    for s in slots.iter() {
        buffers.push(
            s.is_global
                .then(|| context.allocate(s.cache_bytes * 2))
                .transpose()?,
        );
    }
    Ok((local_kv, buffers, local_total.saturating_add(global_total)))
}

#[cfg(feature = "native-cuda")]
#[allow(clippy::too_many_arguments)]
pub(crate) fn resize_relative_global_rings_d2d(
    context: &CudaContext,
    stream: &DeviceStream,
    kv_format: crate::kernels::cuda::resident::relative_attention::RelativeKvFormat,
    slots: &mut [RelativeRingSlot],
    buffers: &mut [Option<crate::kernels::cuda::DeviceBuffer>],
    cursors: &[Option<usize>],
    (old_context, target_context, populated_tokens): (usize, usize, usize),
    min_free_floor: Option<u64>,
) -> Result<(u64, u64, usize, u64), EngError> {
    let bad = |msg: String| EngError::BadRequest(msg);
    stream.synchronize()?;
    let old_bytes: u64 = buffers
        .iter()
        .enumerate()
        .filter(|(_, b)| b.is_some())
        .map(|(s, _)| (slots[s].cache_bytes as u64) * 2)
        .sum();
    let global_slots: Vec<usize> = buffers
        .iter()
        .enumerate()
        .filter_map(|(s, b)| b.is_some().then_some(s))
        .collect();
    let mut min_free_bytes = context.memory_info()?.free as u64;
    let mut upgraded: Vec<(usize, usize)> = Vec::with_capacity(global_slots.len());
    let mut failure: Option<EngError> = None;
    for &slot in &global_slots {
        let live_rows = cursors
            .get(slot)
            .copied()
            .flatten()
            .map_or(0, |c| c.min(populated_tokens).min(old_context));
        let old_shape = slots[slot].shape;
        let old_cache_bytes = slots[slot].cache_bytes;
        let mut new_shape = old_shape;
        new_shape.capacity = target_context;
        let [_, new_cache_bytes, ..] = new_shape
            .region_bytes_for(kv_format)
            .ok_or_else(|| bad("CUDA KV target overflows".into()))?;
        let ring_bytes = new_cache_bytes
            .checked_mul(2)
            .ok_or_else(|| bad("CUDA KV ring overflows".into()))?;
        if let Some(floor) = min_free_floor {
            let free_now = context.memory_info()?.free as u64;
            if free_now < (ring_bytes as u64).saturating_add(floor) {
                failure = Some(bad(format!(
                    "progressive KV grow {old_context}->{target_context} insufficient headroom at visit {slot}: need {:.1} MiB + floor {:.1} MiB, free {:.1} MiB",
                    ring_bytes as f64 / (1024.0 * 1024.0),
                    floor as f64 / (1024.0 * 1024.0),
                    free_now as f64 / (1024.0 * 1024.0),
                )));
                break;
            }
        }
        let new_buf = match context.allocate(ring_bytes) {
            Ok(buf) => buf,
            Err(err) => {
                failure = Some(err);
                break;
            }
        };
        min_free_bytes = min_free_bytes.min(context.memory_info()?.free as u64);
        let old_buf = buffers[slot]
            .as_ref()
            .ok_or_else(|| bad("KV resize missing global buffer".into()))?;
        let copy_res = (|| -> Result<(), EngError> {
            kv_format.copy_ring_plane_d2d(
                context,
                stream,
                old_buf,
                0,
                old_context,
                &new_buf,
                0,
                target_context,
                old_shape.kv_heads,
                live_rows,
            )?;
            kv_format.copy_ring_plane_d2d(
                context,
                stream,
                old_buf,
                old_cache_bytes,
                old_context,
                &new_buf,
                new_cache_bytes,
                target_context,
                old_shape.kv_heads,
                live_rows,
            )?;
            stream.synchronize()
        })();
        if let Err(err) = copy_res {
            drop(new_buf);
            failure = Some(err);
            break;
        }
        buffers[slot] = Some(new_buf);
        slots[slot].shape = new_shape;
        slots[slot].cache_bytes = new_cache_bytes;
        upgraded.push((slot, live_rows));
    }
    if let Some(err) = failure {
        for (slot, live_rows) in upgraded {
            let cur_cache = slots[slot].cache_bytes;
            let mut old_shape = slots[slot].shape;
            old_shape.capacity = old_context;
            if let Some([_, old_cache_bytes, ..]) = old_shape.region_bytes_for(kv_format)
                && let Ok(restored) = context.allocate(old_cache_bytes * 2)
            {
                if let Some(cur_buf) = buffers[slot].as_ref() {
                    let _ = kv_format.copy_ring_plane_d2d(
                        context,
                        stream,
                        cur_buf,
                        0,
                        target_context,
                        &restored,
                        0,
                        old_context,
                        old_shape.kv_heads,
                        live_rows,
                    );
                    let _ = kv_format.copy_ring_plane_d2d(
                        context,
                        stream,
                        cur_buf,
                        cur_cache,
                        target_context,
                        &restored,
                        old_cache_bytes,
                        old_context,
                        old_shape.kv_heads,
                        live_rows,
                    );
                    let _ = stream.synchronize();
                }
                buffers[slot] = Some(restored);
                slots[slot].shape = old_shape;
                slots[slot].cache_bytes = old_cache_bytes;
            }
        }
        return Err(err);
    }
    let new_bytes: u64 = global_slots
        .iter()
        .map(|&s| (slots[s].cache_bytes as u64) * 2)
        .sum();
    Ok((old_bytes, new_bytes, global_slots.len(), min_free_bytes))
}

#[cfg(all(test, feature = "native-cuda"))]
mod tests;
