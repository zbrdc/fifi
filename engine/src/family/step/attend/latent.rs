//! The low-rank attention mixer of a visit: every head reads one cached latent row per position.
//!
//! The query takes two projections with a norm between them and ends as a content part and a
//! rotary part per head. One projection writes the key and value of a row as a single latent row
//! with its rotary part. The prep norms that row, turns the rotary part at the row's position,
//! and stores it in the layer's cache. A per-head factor carries the query's content part into the
//! latent space. Thus the score of a head is one dot product over a cached row. A second factor
//! carries the attended latent back to the head width. A projected gate scales the result
//! before the output projection.
//!
//! The score has four forms over the same compact cache. A chunk of 2..=[`FEW_ROWS`] rows and every
//! call under the exact switch absorb into latent space. They score a row at a time with f32
//! queries, keeping pure-f32 bits. A single non-exact row absorbs and scores up to 64 heads
//! together per block on tensor cores. For a graph-captured call, it reads the position from
//! `StepParams`. A larger non-exact chunk expands cached latents per key tile into per-head f16
//! keys and values. It reuses the idle absorbed/mixed/part scratch buffers. It runs unabsorbed
//! FlashAttention over 192 score + 128 value dims, skipping absorb/reduce/project. Non-standard
//! geometries fall back to the absorbed tf32/f16 tensor-core chunk path.

#[cfg(any(test, feature = "native-cuda"))]
use super::super::rows::FEW_ROWS;
use super::super::rows::{DefaultDevice, Device, Map, Rows, StepIo};
use crate::EngError;
#[cfg(feature = "native-cuda")]
use crate::kernels::cuda::DeviceBuffer;
#[cfg(feature = "native-cuda")]
use crate::kernels::cuda::resident::block_ops::{BlockOp, MLA_GROUP, MlaShape};

#[cfg(not(feature = "native-cuda"))]
const MLA_GROUP: usize = 8;

/// The partial rows a visit may launch at most. The scratch holds room for them: `1024 = 128`
/// splits × 8 head groups. That covers up to 64-head × 128-split decode in `16.125 MiB`.
pub(crate) const PART_ROWS: usize = 1024;
/// Maximum keys expanded per tile in unabsorbed chunk attention.
#[cfg_attr(
    not(any(test, feature = "native-cuda")),
    allow(dead_code, reason = "used by CUDA unabsorbed chunk path and tests")
)]
pub(crate) const UNABSORBED_TILE_KEYS: usize = 4096;

/// Token rows of one query tile of the chunk score.
#[cfg(any(test, feature = "native-cuda"))]
const TILE_ROWS: usize = 8;
/// The fewest keys a split of a score holds.
#[cfg(any(test, feature = "native-cuda"))]
const SPLIT_KEYS: usize = 1024;
/// The minimum blocks a chunk score launches, subject to its key count. A short chunk at depth
/// splits its keys so that every multiprocessor of a large card has a block.
#[cfg(any(test, feature = "native-cuda"))]
const SCORE_BLOCKS: usize = 160;
/// The most key splits a score takes.
#[cfg(any(test, feature = "native-cuda"))]
const MAX_SPLITS: usize = 128;

/// The tensors of one layer.
pub(crate) struct Names {
    /// The two query projections and the norm between them.
    pub(crate) query_low: String,
    pub(crate) query_norm: String,
    pub(crate) query: String,
    /// The projection of the shared key and value row, and the norm of its latent part.
    pub(crate) latent: String,
    pub(crate) latent_norm: String,
    pub(crate) gate: String,
    pub(crate) out: String,
}

impl Names {
    /// Every tensor of the layer, in the order a load takes them.
    pub(crate) fn tensors(&self) -> [&str; 7] {
        [
            &self.query_low,
            &self.query_norm,
            &self.query,
            &self.latent,
            &self.latent_norm,
            &self.gate,
            &self.out,
        ]
    }

    /// Dense 2D projection tensors of the latent attention layer (excludes 1D norms).
    pub(crate) fn dense_tensors(&self) -> [&str; 5] {
        [
            &self.query_low,
            &self.query,
            &self.latent,
            &self.gate,
            &self.out,
        ]
    }

    /// Resolves every tensor against `map` on device `D`.
    pub(crate) fn check_on<D: Device>(&self, map: &Map<'_, D>) -> Result<(), EngError> {
        for name in [&self.query_norm, &self.latent_norm] {
            map.raw(name)?;
        }
        for name in [
            &self.query_low,
            &self.query,
            &self.latent,
            &self.gate,
            &self.out,
        ] {
            map.native(name)?;
        }
        Ok(())
    }
}

/// The widths of the layers.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Dims {
    pub(crate) heads: usize,
    pub(crate) head_dim: usize,
    /// The content part of a head's query.
    pub(crate) key_dim: usize,
    /// The latent part and the rotary part of a cached row.
    pub(crate) rank: usize,
    pub(crate) rot_dims: usize,
    /// The width between the two query projections.
    pub(crate) query_rank: usize,
    pub(crate) scale: f32,
    pub(crate) eps: f32,
}

/// Dequantized absorbed-attention factors for one physical latent layer (`attn_k_b`, `attn_v_b`).
#[cfg(feature = "native-cuda")]
pub(crate) struct LatentFactors {
    pub(crate) wk_b: DeviceBuffer,
    pub(crate) wv_b: DeviceBuffer,
}

/// Shared capability extension carrying latent-attention geometry and per-layer factors.
#[cfg(feature = "native-cuda")]
pub(crate) struct LatentExtension {
    pub(crate) dims: Dims,
    pub(crate) factors: Vec<LatentFactors>,
    pub(crate) slot_to_factor: Vec<usize>,
}

#[cfg(feature = "native-cuda")]
impl LatentExtension {
    /// Checks latent dimensions, numeric constants, and `slot_to_factor` indices before allocation.
    pub(crate) fn validate(&self, family: &str) -> Result<(), EngError> {
        let d = self.dims;
        if d.heads == 0
            || d.head_dim == 0
            || d.key_dim == 0
            || d.rank == 0
            || d.rot_dims == 0
            || d.query_rank == 0
        {
            return Err(EngError::BadRequest(format!(
                "{family}: latent dims must all be non-zero"
            )));
        }
        if !d.scale.is_finite() || d.scale <= 0.0 || !d.eps.is_finite() || d.eps <= 0.0 {
            return Err(EngError::BadRequest(format!(
                "{family}: latent scale and eps must be finite and positive"
            )));
        }
        if self.factors.is_empty() {
            return Err(EngError::BadRequest(format!(
                "{family}: latent extension requires at least one factor entry"
            )));
        }
        if let Some((slot, &idx)) = self
            .slot_to_factor
            .iter()
            .enumerate()
            .find(|&(_, &idx)| idx >= self.factors.len())
        {
            return Err(EngError::BadRequest(format!(
                "{family}: latent slot {slot} references factor {idx} of {}",
                self.factors.len()
            )));
        }
        Ok(())
    }

    /// Returns the arena scratch geometry derived from this extension's dimensions.
    pub(crate) fn scratch_spec(&self) -> crate::family::step::scratch::LatentScratchSpec {
        let d = self.dims;
        crate::family::step::scratch::LatentScratchSpec {
            heads: d.heads,
            head_dim: d.head_dim,
            key_dim: d.key_dim,
            rank: d.rank,
            rot_dims: d.rot_dims,
            query_rank: d.query_rank,
        }
    }
}

/// The rows a visit works in, the layer's two factors and its cache.
pub(crate) struct LatentRows<'a, D: Device = DefaultDevice> {
    /// The normed input rows.
    pub(crate) input: Rows<'a, D>,
    pub(crate) query_low: &'a D::Buffer,
    /// The q8_1 rows of the normed low query. Its f32 rows go to [`Self::out`], which the visit
    /// writes last.
    pub(crate) query_low_q8: &'a D::Buffer,
    pub(crate) query: &'a D::Buffer,
    pub(crate) latent: &'a D::Buffer,
    /// The queries carried into the latent space.
    pub(crate) absorbed: &'a D::Buffer,
    pub(crate) part: &'a D::Buffer,
    pub(crate) mixed: &'a D::Buffer,
    /// The attended rows at the head width, their gate, and the gated rows.
    pub(crate) attended: &'a D::Buffer,
    pub(crate) gate: &'a D::Buffer,
    pub(crate) gated: Rows<'a, D>,
    /// The mixer output rows, hidden wide.
    pub(crate) out: &'a D::Buffer,
    /// The factors that carry a query into the latent space and a latent to the head width.
    pub(crate) key_factor: D::Range<'a>,
    pub(crate) value_factor: D::Range<'a>,
    /// The layer's cache and the positions it holds.
    pub(crate) cache: D::Range<'a>,
    pub(crate) cells: usize,
    /// Optional device `i32` position word (`StepParams.pos`) for graph-captured 1-row decode.
    pub(crate) step_pos: Option<D::Range<'a>>,
}

/// One low-rank attention visit over `n` rows whose first row sits at `p0`.
pub(crate) fn mix<D: Device>(
    io: &StepIo<'_, D>,
    names: &Names,
    d: Dims,
    rows: &LatentRows<'_, D>,
    n: usize,
    p0: usize,
) -> Result<(), EngError> {
    let (row, width) = (d.rank + d.rot_dims, d.heads * d.head_dim);
    if rows.step_pos.is_some() && (n != 1 || io.exact || !(MLA_GROUP..=256).contains(&d.heads)) {
        return Err(EngError::BadRequest(format!(
            "{}: step_pos requires a single non-exact row with 8..=256 heads",
            io.family
        )));
    }
    io.mv_role("attn_q", &names.query_low, rows.input, rows.query_low, n)?;
    io.norm_rows(
        n,
        d.query_rank,
        d.eps,
        rows.query_low,
        io.raw(&names.query_norm)?,
        rows.out,
        rows.query_low_q8,
    )?;
    io.mv_role(
        "attn_q",
        &names.query,
        Rows::both(rows.query_low_q8, rows.out),
        rows.query,
        n,
    )?;
    io.mv_role("attn_k", &names.latent, rows.input, rows.latent, n)?;
    D::mla_kv_prep(
        io,
        n,
        d.rank,
        d.rot_dims,
        p0,
        rows.cells,
        d.eps,
        D::buffer_range(rows.latent, 0, n * row * 4)?,
        io.raw(&names.latent_norm)?,
        rows.cache,
        rows.step_pos,
    )?;
    D::mla_attend(io, d, rows, n, p0)?;
    io.mv_role("attn_gate", &names.gate, rows.input, rows.gate, n)?;
    D::gated_mul_rows(io, n, width, rows.attended, rows.gate, rows.gated)?;
    io.mv_role("attn_output", &names.out, rows.gated, rows.out, n)
}

/// One session's single-plane latent KV cache slice and capacity.
#[cfg_attr(
    not(all(feature = "native-metal", target_os = "macos", target_arch = "aarch64")),
    allow(
        dead_code,
        reason = "shared multi-session latent cache descriptor for unified-memory batched windows"
    )
)]
pub(crate) struct LatentCache<'a, D: Device = DefaultDevice> {
    pub(crate) cache: D::Range<'a>,
    pub(crate) cells: usize,
}

/// Runs batched latent-attention projections and per-slot KV prep and attention.
#[cfg_attr(
    not(all(feature = "native-metal", target_os = "macos", target_arch = "aarch64")),
    allow(
        dead_code,
        reason = "shared multi-session latent attention mixer for unified-memory batched windows"
    )
)]
pub(crate) fn mix_multi_cache<D: Device>(
    io: &StepIo<'_, D>,
    names: &Names,
    d: Dims,
    rows: &LatentRows<'_, D>,
    caches: &[LatentCache<'_, D>],
    positions: &[usize],
) -> Result<(), EngError> {
    let n = caches.len();
    if n == 0 || n != positions.len() {
        return Err(EngError::BadRequest(format!(
            "{}: multi-cache latent attention requires equal nonempty caches and positions",
            io.family
        )));
    }
    if rows.step_pos.is_some() {
        return Err(EngError::BadRequest(format!(
            "{}: multi-cache latent attention does not accept step_pos",
            io.family
        )));
    }
    let (row, width) = (d.rank + d.rot_dims, d.heads * d.head_dim);
    io.mv_role("attn_q", &names.query_low, rows.input, rows.query_low, n)?;
    io.norm_rows(
        n,
        d.query_rank,
        d.eps,
        rows.query_low,
        io.raw(&names.query_norm)?,
        rows.out,
        rows.query_low_q8,
    )?;
    io.mv_role(
        "attn_q",
        &names.query,
        Rows::both(rows.query_low_q8, rows.out),
        rows.query,
        n,
    )?;
    io.mv_role("attn_k", &names.latent, rows.input, rows.latent, n)?;
    let latent_norm = io.raw(&names.latent_norm)?;
    for (r, (c, &pos)) in caches.iter().zip(positions).enumerate() {
        D::mla_kv_prep(
            io,
            1,
            d.rank,
            d.rot_dims,
            pos,
            c.cells,
            d.eps,
            D::buffer_range(rows.latent, r * row * 4, row * 4)?,
            latent_norm,
            c.cache,
            None,
        )?;
    }
    D::mla_attend_multi_cache(io, d, rows, caches, positions)?;
    io.mv_role("attn_gate", &names.gate, rows.input, rows.gate, n)?;
    D::gated_mul_rows(io, n, width, rows.attended, rows.gate, rows.gated)?;
    io.mv_role("attn_output", &names.out, rows.gated, rows.out, n)
}

/// Keys per tile for unabsorbed chunk attention, or 0 for a geometry or scratch that declines it.
#[cfg(any(test, feature = "native-cuda"))]
fn unabsorbed_tile_keys(
    d: Dims,
    n: usize,
    tiled: bool,
    absorbed_bytes: usize,
    mixed_bytes: usize,
    part_buf_bytes: usize,
) -> usize {
    if !tiled
        || !(1..=256).contains(&d.heads)
        || d.key_dim != 128
        || d.head_dim != 128
        || d.rank != 512
        || d.rot_dims != 64
    {
        return 0;
    }
    let by_k = absorbed_bytes / (d.heads * d.key_dim * 2);
    let by_v = mixed_bytes / (d.heads * d.head_dim * 2);
    let ml_need = n.checked_mul(d.heads).and_then(|v| v.checked_mul(8));
    if ml_need.is_some_and(|need| part_buf_bytes >= need) {
        (by_k.min(by_v) / 32 * 32).min(UNABSORBED_TILE_KEYS)
    } else {
        0
    }
}

/// Maximum token rows that fit in the absorbed scratch buffers (`absorbed`, `mixed`, `part`) for
/// one absorbed or exact attention sub-tile.
pub(crate) fn absorbed_row_cap(
    d: Dims,
    absorbed_bytes: usize,
    mixed_bytes: usize,
    part_buf_bytes: usize,
) -> usize {
    let row = d.rank + d.rot_dims;
    let q_row = d.heads.saturating_mul(row).saturating_mul(4);
    let m_row = d.heads.saturating_mul(d.rank).saturating_mul(4);
    let p_row = part_bytes(d, 1, 1);
    if q_row == 0 || m_row == 0 || p_row == 0 {
        return 0;
    }
    (absorbed_bytes / q_row)
        .min(mixed_bytes / m_row)
        .min(part_buf_bytes / p_row)
}

/// Runs latent attention over `n` rows at `p0..` from `rows.query` and `rows.cache` into
/// `rows.attended`. Eligible inputs use the unabsorbed tiled path. Other inputs use the sub-tiled
/// absorbed path.
#[cfg(feature = "native-cuda")]
pub(crate) fn attend(
    io: &StepIo<'_>,
    d: Dims,
    rows: &LatentRows<'_>,
    n: usize,
    p0: usize,
) -> Result<(), EngError> {
    if rows.step_pos.is_some() && (n != 1 || io.exact || !(MLA_GROUP..=256).contains(&d.heads)) {
        return Err(EngError::BadRequest(format!(
            "{}: step_pos requires a single non-exact row with 8..=256 heads",
            io.family
        )));
    }
    let (row, query_row, width) = (
        d.rank + d.rot_dims,
        d.key_dim + d.rot_dims,
        d.heads * d.head_dim,
    );
    let tiled = !io.exact && n > FEW_ROWS;
    let tile_keys = unabsorbed_tile_keys(
        d,
        n,
        tiled,
        rows.absorbed.bytes(),
        rows.mixed.bytes(),
        rows.part.bytes(),
    );
    if tile_keys >= 32 {
        let shape = MlaShape {
            n,
            heads: d.heads,
            nope: d.key_dim,
            rope: d.rot_dims,
            rank: d.rank,
        };
        let total_keys = p0 + n;
        let q_range = rows.query.range(0, n * d.heads * query_row * 4)?;
        let out_range = rows.attended.range(0, n * width * 4)?;
        let ml_range = rows.part.range(0, n * d.heads * 2 * 4)?;
        let mut k_base = 0;
        while k_base < total_keys {
            let k_len = tile_keys.min(total_keys - k_base);
            let k_tile = rows.absorbed.range(0, d.heads * k_len * d.key_dim * 2)?;
            let v_tile = rows.mixed.range(0, d.heads * k_len * d.head_dim * 2)?;
            io.run(BlockOp::mla_kv_expand(
                k_len,
                d.heads,
                d.rank,
                d.rot_dims,
                d.key_dim,
                k_base,
                true,
                rows.cache,
                rows.key_factor,
                k_tile,
            )?)?;
            io.run(BlockOp::mla_kv_expand(
                k_len,
                d.heads,
                d.rank,
                d.rot_dims,
                d.head_dim,
                k_base,
                false,
                rows.cache,
                rows.value_factor,
                v_tile,
            )?)?;
            io.run(BlockOp::mla_attn_unabsorbed(
                shape,
                d.head_dim,
                (p0, k_base, k_len),
                d.scale,
                [q_range, k_tile, rows.cache, v_tile],
                out_range,
                ml_range,
            )?)?;
            k_base += k_len;
        }
        return Ok(());
    }
    let max_rows = absorbed_row_cap(
        d,
        rows.absorbed.bytes(),
        rows.mixed.bytes(),
        rows.part.bytes(),
    );
    if max_rows == 0 {
        return Err(EngError::BadRequest(format!(
            "{}: absorbed latent scratch cannot hold one row",
            io.family
        )));
    }
    let q_row_bytes = d.heads * query_row * 4;
    let out_row_bytes = width * 4;
    let mut done = 0;
    while done < n {
        let piece = (n - done).min(max_rows);
        let piece_tiled = !io.exact && piece > FEW_ROWS;
        let piece_shape = MlaShape {
            n: piece,
            heads: d.heads,
            nope: d.key_dim,
            rope: d.rot_dims,
            rank: d.rank,
        };
        let absorb = if piece_tiled {
            BlockOp::mla_q_absorb_chunk
        } else {
            BlockOp::mla_q_absorb
        };
        io.run(absorb(
            piece_shape,
            rows.query.range(done * q_row_bytes, piece * q_row_bytes)?,
            rows.key_factor,
            rows.absorbed.range(0, piece * d.heads * row * 4)?,
        )?)?;
        let splits = score(io, d, rows, piece, p0 + done)?;
        io.run(BlockOp::mla_reduce(
            piece,
            d.heads,
            d.rank,
            splits,
            rows.part.range(0, part_bytes(d, piece, splits))?,
            rows.mixed.range(0, piece * d.heads * d.rank * 4)?,
        )?)?;
        let project = if piece_tiled {
            BlockOp::mla_project_chunk
        } else {
            BlockOp::mla_project
        };
        io.run(project(
            piece,
            d.heads,
            d.rank,
            d.head_dim,
            rows.mixed.range(0, piece * d.heads * d.rank * 4)?,
            rows.value_factor,
            rows.attended
                .range(done * out_row_bytes, piece * out_row_bytes)?,
        )?)?;
        done += piece;
    }
    Ok(())
}

/// Bytes of the partials of `n` rows over `splits` key splits.
pub(crate) fn part_bytes(d: Dims, n: usize, splits: usize) -> usize {
    n * (d.heads / MLA_GROUP) * splits * MLA_GROUP * (d.rank + 4) * 4
}

/// Key splits for the absorbed score of `n` rows over `keys` visible keys.
#[cfg(any(test, feature = "native-cuda"))]
fn absorbed_splits(d: Dims, n: usize, keys: usize, tiled: bool, part_buf_bytes: usize) -> usize {
    let groups = d.heads / MLA_GROUP;
    let cap = part_buf_bytes / part_bytes(d, n, 1);
    if tiled {
        keys.div_ceil(SPLIT_KEYS)
            .min(SCORE_BLOCKS.div_ceil(n.div_ceil(TILE_ROWS) * groups))
            .min(MAX_SPLITS)
            .min(cap)
            .max(1)
    } else if n >= 64 {
        1
    } else {
        keys.div_ceil(SPLIT_KEYS)
            .clamp(1, 32)
            .min(PART_ROWS / (n * groups))
            .min(cap)
            .max(1)
    }
}

/// Scores the absorbed queries of `n` rows at `p0..` against the cached rows and leaves one
/// partial softmax per row, head and key split in [`LatentRows::part`]. Returns the splits.
#[cfg(feature = "native-cuda")]
fn score(
    io: &StepIo<'_>,
    d: Dims,
    rows: &LatentRows<'_>,
    n: usize,
    p0: usize,
) -> Result<usize, EngError> {
    let row = d.rank + d.rot_dims;
    let shape = MlaShape {
        n,
        heads: d.heads,
        nope: d.key_dim,
        rope: d.rot_dims,
        rank: d.rank,
    };
    let keys = p0 + n;
    // A single non-exact row uses the shared-KV decode kernel (all heads share one KV load per
    // split; fixed split count when reading pos from StepParams for graph capture).
    if rows.step_pos.is_some() && (n != 1 || io.exact || !(MLA_GROUP..=256).contains(&d.heads)) {
        return Err(EngError::BadRequest(format!(
            "{}: step_pos requires a single non-exact row with 8..=256 heads",
            io.family
        )));
    }
    if n == 1 && !io.exact && (MLA_GROUP..=256).contains(&d.heads) {
        let cap = MAX_SPLITS
            .min(rows.part.bytes() / part_bytes(d, 1, 1))
            .max(1);
        let splits = if rows.step_pos.is_some() {
            cap
        } else {
            keys.div_ceil(32).clamp(1, cap)
        };
        io.run(BlockOp::mla_attn_decode(
            shape,
            splits,
            p0,
            rows.cells,
            d.scale,
            rows.absorbed.range(0, d.heads * row * 4)?,
            rows.cache,
            rows.part.range(0, part_bytes(d, 1, splits))?,
            rows.step_pos,
        )?)?;
        return Ok(splits);
    }
    // A few rows keep the bits of a one-row step, and the exact route keeps its queries in f32:
    // both score a row at a time. A larger chunk scores in tiles on tensor cores.
    let tiled = !io.exact && n > FEW_ROWS;
    let splits = absorbed_splits(d, n, keys, tiled, rows.part.bytes());
    let per_split = keys.div_ceil(splits).div_ceil(32) * 32;
    let op = if tiled {
        BlockOp::mla_attn_chunk
    } else {
        BlockOp::mla_attn
    };
    io.run(op(
        shape,
        p0,
        splits,
        per_split,
        d.scale,
        rows.absorbed.range(0, n * d.heads * row * 4)?,
        rows.cache,
        rows.part.range(0, part_bytes(d, n, splits))?,
    )?)?;
    Ok(splits)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn standard_dims() -> Dims {
        Dims {
            heads: 40,
            head_dim: 128,
            key_dim: 128,
            rank: 512,
            rot_dims: 64,
            query_rank: 576,
            scale: 1.0 / 192.0f32.sqrt(),
            eps: 1e-6,
        }
    }

    #[test]
    fn unabsorbed_and_absorbed_capacities_match_constant_tile_scratch() {
        let d = standard_dims();
        let kv_tile = UNABSORBED_TILE_KEYS * d.heads * d.head_dim * 2;
        let part = PART_ROWS * MLA_GROUP * (d.rank + 4) * 4;

        // Unabsorbed path fits full 4096-key tiles at n = 1024 with constant-size scratch.
        assert_eq!(
            unabsorbed_tile_keys(d, 1024, true, kv_tile, kv_tile, part),
            UNABSORBED_TILE_KEYS
        );
        // Exact or non-tiled calls decline the unabsorbed path.
        assert_eq!(
            unabsorbed_tile_keys(d, 1024, false, kv_tile, kv_tile, part),
            0
        );
        // Insufficient ml scratch declines unabsorbed attention cleanly.
        assert_eq!(
            unabsorbed_tile_keys(d, 1024, true, kv_tile, kv_tile, 1024 * d.heads * 8 - 1),
            0
        );

        // Absorbed sub-tile cap is limited by part (204 rows for 40 heads / 5 groups at
        // PART_ROWS = 1024), while absorbed (455) and mixed (512) hold more, so decode (1) and
        // few-row (<=4) calls stay single-launch and larger exact chunks sub-tile without
        // overflowing any buffer.
        let cap = absorbed_row_cap(d, kv_tile, kv_tile, part);
        assert_eq!(cap, 204);
        assert!(cap >= FEW_ROWS);
        assert!(part_bytes(d, cap, 1) <= part);
        assert!(cap * d.heads * (d.rank + d.rot_dims) * 4 <= kv_tile);
        assert!(cap * d.heads * d.rank * 4 <= kv_tile);

        // 64-head (8-group) decode fits all MAX_SPLITS = 128 splits inside PART_ROWS = 1024.
        let d64 = Dims { heads: 64, ..d };
        assert_eq!(part / part_bytes(d64, 1, 1), MAX_SPLITS);

        // Smaller absorbed or mixed buffers tighten the row cap accordingly.
        assert_eq!(
            absorbed_row_cap(d, 10 * d.heads * (d.rank + d.rot_dims) * 4, kv_tile, part),
            10
        );
        assert_eq!(
            absorbed_row_cap(d, kv_tile, 7 * d.heads * d.rank * 4, part),
            7
        );
        // Sub-row scratch reports zero capacity so the caller refuses before launching.
        assert_eq!(absorbed_row_cap(d, 1024, kv_tile, part), 0);
    }

    #[test]
    fn absorbed_splits_respects_part_capacity_for_exact_and_tiled_subtiles() {
        let d = standard_dims();
        let part = PART_ROWS * MLA_GROUP * (d.rank + 4) * 4;

        // 1-row exact/decode and few-row chunks keep full split parallelism up to PART_ROWS.
        assert_eq!(absorbed_splits(d, 1, 262_144, false, part), 32);
        assert_eq!(absorbed_splits(d, FEW_ROWS, 262_144, false, part), 32);
        assert!(part_bytes(d, FEW_ROWS, 32) <= part);

        // 64-row exact sub-tile stays at 1 split; tiled sub-tile uses 3 splits within PART_ROWS.
        assert_eq!(absorbed_splits(d, 64, 262_144, false, part), 1);
        assert_eq!(absorbed_splits(d, 64, 262_144, true, part), 3);
        assert!(part_bytes(d, 64, 3) <= part);
        assert_eq!(absorbed_splits(d, 204, 262_144, false, part), 1);
        assert!(part_bytes(d, 204, 1) <= part);

        // Smaller part buffer caps splits below PART_ROWS / (n * groups).
        let small_part = part_bytes(d, 4, 3);
        assert_eq!(absorbed_splits(d, 4, 262_144, false, small_part), 3);
        assert!(part_bytes(d, 4, 3) <= small_part);
    }
}
