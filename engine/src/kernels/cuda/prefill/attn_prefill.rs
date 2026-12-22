//! Pure host-side plan and sizing of the chunked-prefill attention. No device code and no
//! allocation: these functions pick the KV-split plan of `attn_prefill` and size its partial
//! buffer, so the prefill driver can admit a chunk inside the measured budget before any
//! launch.
//!
//! The partial layout is the decode layout of `attn_decode` generalised from `G` heads times
//! `m` tokens to `G` heads times `m` rows (a query tile of 8 rows holds 8 times `G`
//! row-cells): every query row keeps its own (max, sum) pair and its own `head_dim`-float
//! accumulator per query head of its kv head's group, so the bytes are
//! `ceil(m/q_tile) * q_tile * n_kv_head * max_splits * G * (2 + head_dim) * 4` with the rows
//! rounded up to the tile.
//!
//! Two plans. [`cpf_attn_split_plan`] sizes `s_A`, the minimum split count, and is
//! independent of `kv_len` (the kernels write only the splits the key count activates; the
//! device split rule reduces `max_splits`, it never raises it). [`cpf_attn_launch_plan`] is
//! the only plan the driver calls, for the grid and the launched bytes: it starts from `s_A`
//! and, at depth, raises the split count to fill whole waves of the SMs, never past the part
//! cap. So the launched bytes grow with `kv_len`, up to [`CPF_ATTN_PART_CAP`], while the
//! allocation does not: the driver allocates `part` at the flat cap, which admission already
//! charges in every row. That keeps the no-N-squared property of chunked prefill — a deeper
//! context never grows the workspace — and the sizing tests pin it.
//!
//! Arithmetic is checked throughout: an overflowing product is a `BadRequest` (the pattern of
//! `resident::attn_decode::attn_part_bytes`), and a plan whose partials do not fit
//! [`CPF_ATTN_PART_CAP`] at one split is a `MemoryPlan` refusal: the chunk is too large for
//! the budget and must shrink (the driver owns admission).
#![cfg_attr(
    not(test),
    expect(dead_code, reason = "staged for the chunked-prefill driver")
)]

use std::ffi::c_int;

use crate::EngError;
use crate::kernels::cuda::context::{
    Claim, CudaContext, DeviceRange, DeviceStream, require_apart, require_fit,
};
use crate::kernels::cuda::native::prefill::attn_prefill::{
    AttnBlockTableRaw, AttnKvRaw, AttnPrefillLaunch, AttnPrefillRaw,
    attn_prefill_cascade_prefix_paged_launch, attn_prefill_d128_paged_supported,
    attn_prefill_d512_supported, attn_prefill_f16_group4_supported, attn_prefill_launch,
    attn_prefill_paged_launch, attn_prefill_q8_d256_fa2_paged_supported,
    attn_prefill_q8_d256_supported,
};
use crate::kernels::cuda::resident::attn_prep::{HEAD_DIM, MAX_ROWS, MAX_TOKENS};
use crate::tensor::Dtype;

/// The head-lane width of the packed MMA tile; GQA1 uses its first lane.
const GROUP: usize = 8;
/// The most kv heads (the kernel's grid and the part layout are sized for it).
const MAX_KV_HEADS: usize = 64;
/// The largest `min_keys` (attn_decode's bound).
const MAX_MIN_KEYS: usize = 1 << 20;
/// Exclusive upper bound of the score scale.
const SCALE_LIMIT: f32 = 1e30;

/// Query rows per tile of the prefill attention kernels: the compiled tile (eight query heads
/// of a GQA group packed with eight tokens into 64 MMA rows).
pub(crate) const CPF_ATTN_TILE_ROWS: usize = 8;
/// Keys per tile of the prefill attention kernels: the granule of a key range (the tile of
/// `attn_decode`).
pub(crate) const CPF_ATTN_TILE_KEYS: usize = 32;
/// The fewest keys worth one split at chunk scale (a multiple of the key tile).
pub(crate) const CPF_ATTN_MIN_KEYS: usize = 256;
/// The most splits one plan takes (one combine thread per split, the `attn_decode` bound).
pub(crate) const CPF_ATTN_MAX_SPLITS: usize = 128;
/// The SM count the five-argument sizing form binds: the 3090's 82 SMs.
pub(crate) const CPF_ATTN_SM_COUNT: usize = 82;
/// The block target of the split plan: 164 blocks (`2 x 82` on the 3090). It is a block
/// count, not an occupancy: the part kernel runs one block per SM ([`CPF_ATTN_BLOCKS_PER_SM`]).
pub(crate) const CPF_ATTN_SM_TARGET: usize = 2 * CPF_ATTN_SM_COUNT;
/// Blocks of the part kernel resident on one SM at once: its 96 KB of shared memory and its
/// 512 threads at 128 registers (the whole register file) each allow one. The launch plan
/// counts waves in these slots.
pub(crate) const CPF_ATTN_BLOCKS_PER_SM: usize = 1;
/// The KV-split partial budget: 64 MiB, charged flat in every admission row. The plan-sized
/// bytes never exceed it (the plan reduces its splits to fit).
pub(crate) const CPF_ATTN_PART_CAP: usize = 64 * 1024 * 1024;

/// The head size of the wide kernel: Q8 affine planes only, four query heads per kv head,
/// 32-value groups, no bias plane, payload rows addressable in 16-byte units.
pub(crate) const CPF_ATTN_WIDE_HEAD_DIM: usize = 512;
/// Query heads per kv head the wide kernel packs into one 32-row tile.
const WIDE_GROUP: usize = 4;
/// The fewest keys per split of the wide kernel's fixed-stride plan.
const WIDE_MIN_SPLIT_KEYS: usize = 128;

/// The split plan of the wide kernel for a linear cache that holds at most `keys` visible keys.
/// The wide kernel cuts the visible range at a fixed absolute stride, `min_keys` keys per split,
/// so a row's result over the same cache bytes does not depend on the chunk that carries it; the
/// stride is the capacity
/// over the most splits a plan may take, at least [`WIDE_MIN_SPLIT_KEYS`], rounded up to a key
/// tile of 32, and `max_splits` is the number of strides the capacity needs.
pub(crate) fn cpf_attn_wide_split(keys: usize) -> Result<CpfAttnSplit, EngError> {
    if keys == 0 {
        return Err(rule("wide split", "a wide plan needs at least one key"));
    }
    let stride = keys
        .div_ceil(CPF_ATTN_MAX_SPLITS)
        .max(WIDE_MIN_SPLIT_KEYS)
        .next_multiple_of(CPF_ATTN_TILE_KEYS);
    Ok(CpfAttnSplit {
        max_splits: keys.div_ceil(stride),
        min_keys: stride,
    })
}

/// The split plan of the wide kernel for a sliding window. A tile sees the window and its own
/// rows, and the first visible key is rounded down to a stride boundary so every tile cuts at the
/// same absolute positions; the plan therefore holds one split more than the keys alone need.
pub(crate) fn cpf_attn_wide_window_split(window: usize) -> Result<CpfAttnSplit, EngError> {
    let keys = window.saturating_add(CPF_ATTN_TILE_ROWS);
    let plan = cpf_attn_wide_split(keys)?;
    Ok(CpfAttnSplit {
        max_splits: (keys + plan.min_keys - 1).div_ceil(plan.min_keys),
        min_keys: plan.min_keys,
    })
}

/// The geometry of one prefill attention call: a chunk of `m` rows, `n_head` query heads over
/// `n_kv_head` kv heads, and the head dimension. Every value is a run-time argument; the
/// sizing is generic in all of them.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct CpfAttnGeometry {
    pub(crate) m: usize,
    pub(crate) n_head: usize,
    pub(crate) n_kv_head: usize,
    pub(crate) head_dim: usize,
}

/// The split plan of one prefill attention call: the query tile, the launch grid's split
/// bound and the fewest keys (a multiple of [`CPF_ATTN_TILE_KEYS`]) worth one split. The
/// part kernel and the combine recompute the same deterministic plan from the launch
/// arguments, so no device word carries it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct CpfAttnPlan {
    pub(crate) q_tile: usize,
    pub(crate) max_splits: usize,
    pub(crate) min_keys: usize,
}

/// A `BadRequest` that names the sizing rule that fired (the `attn_prefill` tag; the wrapper
/// mirrors these texts).
fn rule(tag: &str, detail: &str) -> EngError {
    EngError::BadRequest(format!("attn_prefill: {tag}: {detail}"))
}

/// Query heads per kv head of `geometry` (`n_head / n_kv_head`), or the `group` refusal when
/// the query heads do not divide into equal groups: a row-cell is `G` heads wide.
fn group_of(geometry: CpfAttnGeometry) -> Result<usize, EngError> {
    if geometry.n_head == 0
        || geometry.n_kv_head == 0
        || !geometry.n_head.is_multiple_of(geometry.n_kv_head)
    {
        return Err(rule(
            "group",
            &format!(
                "n_head {} is not a whole multiple of n_kv_head {}",
                geometry.n_head, geometry.n_kv_head
            ),
        ));
    }
    Ok(geometry.n_head / geometry.n_kv_head)
}

fn tiles(m: usize, q_tile: usize) -> Result<usize, EngError> {
    if q_tile == 0 {
        return Err(rule("q_tile", "q_tile is 0"));
    }
    Ok(m.div_ceil(q_tile))
}

/// The split plan of one call: it sizes `s_A`, the minimum split count, not the launch
/// ([`cpf_attn_launch_plan`] starts from it). `max_splits` fills the block target
/// ([`CPF_ATTN_SM_TARGET`] from `sm_count`) after the `q_tiles * n_kv_head` base grid, then
/// shrinks until the partial bytes fit [`CPF_ATTN_PART_CAP`]; the floor is one split, and a
/// chunk whose partials do not fit at one split is a `MemoryPlan` refusal.
///
/// `kv_len` (the keys visible to the chunk's last row, `p0 + m`) fixes no part of this plan,
/// so `s_A` — and the workspace [`cpf_attn_workspace_bytes`] sizes from it — is independent
/// of `kv_len`. That is the no-N-squared rule the tests pin; the argument stays (named
/// `_kv_len`, since no line of this function reads it) so the signature names the launch
/// geometry the plan belongs to.
pub(crate) fn cpf_attn_split_plan(
    geometry: CpfAttnGeometry,
    _kv_len: usize,
    q_tile: usize,
    sm_count: usize,
) -> Result<CpfAttnPlan, EngError> {
    let q_tiles = tiles(geometry.m, q_tile)?;
    let base = q_tiles
        .checked_mul(geometry.n_kv_head)
        .ok_or_else(|| rule("size overflow", "the base grid size overflows"))?;
    if base == 0 {
        return Err(rule("m", "a chunk has at least one row"));
    }
    let target = sm_count
        .checked_mul(2)
        .ok_or_else(|| rule("size overflow", "twice the SM count overflows"))?;
    let mut max_splits = target.div_ceil(base).clamp(1, CPF_ATTN_MAX_SPLITS);
    loop {
        let plan = CpfAttnPlan {
            q_tile,
            max_splits,
            min_keys: CPF_ATTN_MIN_KEYS,
        };
        if cpf_attn_part_bytes(geometry, plan)? <= CPF_ATTN_PART_CAP {
            return Ok(plan);
        }
        if max_splits == 1 {
            return Err(EngError::MemoryPlan(format!(
                "attn_prefill: part cap: the partials of a chunk of {} rows over {} kv heads \
                 need more than the {} byte budget at one split; shrink the chunk",
                geometry.m, geometry.n_kv_head, CPF_ATTN_PART_CAP
            )));
        }
        max_splits -= 1;
    }
}

/// Bytes of the `part` scratch of one plan: `ceil(m/q_tile) * q_tile * n_kv_head *
/// max_splits * G * (2 + head_dim) * 4`, the decode partial layout with the rows rounded up
/// to the tile (every query row of a tile keeps its own statistics pair and its own
/// accumulator, so a q_tile cell holds `q_tile * G` stat pairs then `q_tile * G * head_dim`
/// accumulator floats).
pub(crate) fn cpf_attn_part_bytes(
    geometry: CpfAttnGeometry,
    plan: CpfAttnPlan,
) -> Result<usize, EngError> {
    let group = group_of(geometry)?;
    let rows = tiles(geometry.m, plan.q_tile)?
        .checked_mul(plan.q_tile)
        .ok_or_else(|| rule("size overflow", "the rounded row count overflows"))?;
    geometry
        .head_dim
        .checked_add(2)
        .and_then(|per_head| per_head.checked_mul(group))
        .and_then(|per_cell| per_cell.checked_mul(plan.max_splits))
        .and_then(|per_row| per_row.checked_mul(geometry.n_kv_head))
        .and_then(|cells| cells.checked_mul(rows))
        .and_then(|floats| floats.checked_mul(4))
        .ok_or_else(|| rule("size overflow", "the part scratch size overflows"))
}

/// Bytes of the split plan's workspace of one chunk on the default device (the 3090's
/// [`CPF_ATTN_SM_COUNT`] SMs): the composition of [`cpf_attn_split_plan`] and
/// [`cpf_attn_part_bytes`], so the bytes of `s_A` splits. `heads` is the geometry pair
/// `(n_head, n_kv_head)` — the partial cell is `G` heads wide, so both head counts enter —
/// and `kv_len` is the keys the chunk attends; the bytes do not depend on it. The launch
/// plan may launch more splits at depth; the driver allocates `part` at the flat
/// [`CPF_ATTN_PART_CAP`], which bounds both.
pub(crate) fn cpf_attn_workspace_bytes(
    chunk: usize,
    heads: (usize, usize),
    head_dim: usize,
    kv_len: usize,
    tile: usize,
) -> Result<usize, EngError> {
    cpf_attn_workspace_bytes_for_sm(chunk, heads, head_dim, kv_len, tile, CPF_ATTN_SM_COUNT)
}

/// The same composition with the SM count explicit, so a smaller device plans against its own
/// block target.
pub(crate) fn cpf_attn_workspace_bytes_for_sm(
    chunk: usize,
    heads: (usize, usize),
    head_dim: usize,
    kv_len: usize,
    tile: usize,
    sm_count: usize,
) -> Result<usize, EngError> {
    let geometry = CpfAttnGeometry {
        m: chunk,
        n_head: heads.0,
        n_kv_head: heads.1,
        head_dim,
    };
    let plan = cpf_attn_split_plan(geometry, kv_len, tile, sm_count)?;
    cpf_attn_part_bytes(geometry, plan)
}

/// The launch plan of one call: the only plan function the driver calls, for the grid and
/// the launched bytes (`cpf_attn_part_bytes` of this plan, at most [`CPF_ATTN_PART_CAP`];
/// the driver allocates `part` at the cap). `kv_len` is `p0 + m`; `window` is the span's
/// window (0: all keys).
///
/// It starts from `s_A` ([`cpf_attn_split_plan`]). At depth, where every query tile has keys
/// for more splits, it takes the split count in `s_A + 1 ..= s_cap` whose `q_tiles * n_kv_head
/// * s` blocks fill whole waves of `sm_count * CPF_ATTN_BLOCKS_PER_SM` slots best (ties go to
/// the smaller count). `s_cap` is 128 walked down to the most splits whose partials fit the
/// cap; the `ceil(c_min / 256)` bound — `c_min` the fewest keys of any tile, from the
/// device's union-of-windows rule — is implied by full activation and debug-asserted, not
/// enforced. A count above `s_A` is taken only when every tile activates
/// all its splits under the device split rule, so the blocks carry equal work. Equality of
/// this plan and the launch's `max_splits` is the caller's contract.
///
/// Refusals: those of the split plan; `kv_len < m` (`attn_prefill: kv_len`); an `sm_count`
/// of 0 (`attn_prefill: sm_count`).
pub(crate) fn cpf_attn_launch_plan(
    geometry: CpfAttnGeometry,
    kv_len: usize,
    window: usize,
    sm_count: usize,
) -> Result<CpfAttnPlan, EngError> {
    let least = cpf_attn_split_plan(geometry, kv_len, CPF_ATTN_Q_TILE, sm_count)?;
    let p0 = kv_len.checked_sub(geometry.m).ok_or_else(|| {
        rule(
            "kv_len",
            &format!("kv_len {kv_len} is below the chunk's {} rows", geometry.m),
        )
    })?;
    if sm_count == 0 {
        return Err(rule("sm_count", "sm_count is 0"));
    }
    let c_min = tile_key_counts(geometry.m, p0, window).min().unwrap_or(0);
    let mut s_cap = CPF_ATTN_MAX_SPLITS;
    while s_cap > least.max_splits
        && cpf_attn_part_bytes(
            geometry,
            CpfAttnPlan {
                max_splits: s_cap,
                ..least
            },
        )? > CPF_ATTN_PART_CAP
    {
        s_cap -= 1;
    }
    let base = geometry
        .m
        .div_ceil(CPF_ATTN_Q_TILE)
        .saturating_mul(geometry.n_kv_head);
    let slots = sm_count.saturating_mul(CPF_ATTN_BLOCKS_PER_SM);
    let waves = |s: usize| base.saturating_mul(s).div_ceil(slots);
    let mut best = least.max_splits;
    for s in least.max_splits + 1..=s_cap {
        let all_active = tile_key_counts(geometry.m, p0, window)
            .all(|count| active_splits(count, s, CPF_ATTN_MIN_KEYS) == s);
        // Efficiency is s / waves(s) up to the common factor base / slots: compare the
        // fractions exactly, and keep the smaller count on a tie.
        if all_active && s.saturating_mul(waves(best)) > best.saturating_mul(waves(s)) {
            best = s;
        }
    }
    // Full activation of every tile at min_keys CPF_ATTN_MIN_KEYS implies s <= ceil(c_min /
    // min_keys), so no explicit bound on s is needed (pinned over the whole domain by a test).
    debug_assert!(best == least.max_splits || best <= c_min.div_ceil(CPF_ATTN_MIN_KEYS));
    Ok(CpfAttnPlan {
        max_splits: best,
        ..least
    })
}

/// Keys of each query tile of a chunk of `m` rows at `p0`: the union of its rows' windows,
/// the device's `visible` rule (from the first row's oldest visible position to the last
/// row's own).
fn tile_key_counts(m: usize, p0: usize, window: usize) -> impl Iterator<Item = usize> {
    (0..m.div_ceil(CPF_ATTN_Q_TILE)).map(move |tile| {
        let t0 = tile * CPF_ATTN_Q_TILE;
        let n_keys = p0 + m.min(t0 + CPF_ATTN_Q_TILE);
        let first = if window > 0 {
            (p0 + t0 + 1).saturating_sub(window)
        } else {
            0
        };
        n_keys - first
    })
}

/// Splits that hold keys for a tile of `count` keys under the device split rule
/// (`split_plan` of attn_prefill.cu, attn_decode's verbatim).
fn active_splits(count: usize, max_splits: usize, min_keys: usize) -> usize {
    let n_split = count.div_ceil(min_keys).clamp(1, max_splits);
    let chunk = count
        .div_ceil(n_split)
        .div_ceil(CPF_ATTN_TILE_KEYS)
        .saturating_mul(CPF_ATTN_TILE_KEYS);
    count.div_ceil(chunk)
}

// ---- the safe wrapper ---------------------------------------------------------------------

/// The span rules of a call, `attn_decode`'s [`AttnSpan`] (window 0 is all positions, else the
/// last `window`; ring 0 is a linear cache, else position p lives in row `p % ring`). A ring
/// uses physical `cache_rows >= ring` rows and absolute `p0 + m <= MAX_ROWS`. Stage the
/// immutable union `ring >= window + m - 1` before launch. Linear calls need `p0 + m <= cache_rows`.
pub(crate) type CpfAttnSpan = crate::kernels::cuda::resident::attn_decode::AttnSpan;

/// The split plan of a call, `attn_decode`'s [`AttnSplit`] type with the prefill plan's
/// values: see [`CPF_ATTN_MIN_KEYS`] and the plan above.
pub(crate) type CpfAttnSplit = crate::kernels::cuda::resident::attn_decode::AttnSplit;

/// The compiled query tile: fixed at 8, and any other tile is refused.
pub(crate) const CPF_ATTN_Q_TILE: usize = CPF_ATTN_TILE_ROWS;

/// Span sizing permits read-only broadcasts; output admission must reject self-overlap.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct AttnStrides {
    pub(crate) time_stride_bytes: usize,
    pub(crate) head_stride_bytes: usize,
}

impl AttnStrides {
    fn aligned(self, rows: usize, heads: usize, align: usize) -> bool {
        rows == 0
            || heads == 0
            || ((rows <= 1 || self.time_stride_bytes.is_multiple_of(align))
                && (heads <= 1 || self.head_stride_bytes.is_multiple_of(align)))
    }

    pub(crate) fn span_bytes(self, rows: usize, heads: usize, cell_bytes: usize) -> Option<usize> {
        if rows == 0 || heads == 0 {
            return Some(0);
        }
        if cell_bytes == 0 {
            return None;
        }
        (rows - 1)
            .checked_mul(self.time_stride_bytes)?
            .checked_add((heads - 1).checked_mul(self.head_stride_bytes)?)?
            .checked_add(cell_bytes)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct AttnScalarLayout {
    pub(crate) dtype: Dtype,
    pub(crate) strides: AttnStrides,
    pub(crate) group_stride_bytes: usize,
}

impl AttnScalarLayout {
    pub(crate) fn span_bytes(self, rows: usize, heads: usize, groups: usize) -> Option<usize> {
        let scalar_bytes = match self.dtype {
            Dtype::F16 | Dtype::Bf16 | Dtype::F32 => {
                usize::try_from(self.dtype.byte_width()).ok()?
            }
            _ => return None,
        };
        if rows == 0 || heads == 0 || groups == 0 {
            return Some(0);
        }
        let cell_bytes = (groups - 1)
            .checked_mul(self.group_stride_bytes)?
            .checked_add(scalar_bytes)?;
        self.strides.span_bytes(rows, heads, cell_bytes)
    }
}

/// KV payload encoding, independent of query/output backing and affine scalar planes.
/// F16 and Q8 affine are implemented; other tags are refused before launch.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum AttnKvStorage {
    F16,
    Bf16,
    F32,
    Q8Affine {
        group_size: usize,
        signed: bool,
    },
    Q4Affine {
        group_size: usize,
        low_nibble_first: bool,
    },
}

impl AttnKvStorage {
    fn payload_cell_bytes(self, dim: usize) -> Option<usize> {
        if dim == 0 {
            return None;
        }
        match self {
            Self::F16 => dim.checked_mul(usize::try_from(Dtype::F16.byte_width()).ok()?),
            Self::Bf16 => dim.checked_mul(usize::try_from(Dtype::Bf16.byte_width()).ok()?),
            Self::F32 => dim.checked_mul(usize::try_from(Dtype::F32.byte_width()).ok()?),
            Self::Q8Affine { group_size, .. } => {
                (group_size > 0 && dim.is_multiple_of(group_size)).then_some(dim)
            }
            Self::Q4Affine { group_size, .. } => {
                (group_size > 0 && dim.is_multiple_of(group_size)).then_some(dim.div_ceil(2))
            }
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct AttnKvLayout {
    pub(crate) storage: AttnKvStorage,
    pub(crate) payload_strides: AttnStrides,
    pub(crate) scales: Option<AttnScalarLayout>,
    pub(crate) bias: Option<AttnScalarLayout>,
}

/// Separate extents preserve absent planes versus present, empty planes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct AttnKvExtents {
    pub(crate) payload_bytes: usize,
    pub(crate) scale_bytes: Option<usize>,
    pub(crate) bias_bytes: Option<usize>,
}

impl AttnKvLayout {
    /// Sizes only: launch admission must still prove origin alignment, ownership, range fit
    /// and writable non-overlap. Read-only plane broadcasts are permitted here.
    pub(crate) fn extents(
        self,
        rows: usize,
        heads: usize,
        dim: usize,
    ) -> Result<AttnKvExtents, EngError> {
        let cell_bytes = self
            .storage
            .payload_cell_bytes(dim)
            .ok_or_else(|| rule("layout", "invalid payload dimension or affine group size"))?;
        let payload_bytes = self
            .payload_strides
            .span_bytes(rows, heads, cell_bytes)
            .ok_or_else(|| rule("layout", "KV payload extent overflows"))?;
        let (scale_bytes, bias_bytes) = match self.storage {
            AttnKvStorage::Q8Affine { group_size, .. }
            | AttnKvStorage::Q4Affine { group_size, .. } => {
                // Payload sizing proved a positive, dividing group size.
                let groups = dim / group_size;
                let scalar_span = |plane: AttnScalarLayout| {
                    plane.span_bytes(rows, heads, groups).ok_or_else(|| {
                        rule(
                            "layout",
                            "invalid affine scalar dtype or overflowing extent",
                        )
                    })
                };
                let scales = self
                    .scales
                    .ok_or_else(|| rule("layout", "affine KV requires a scale plane layout"))?;
                (
                    Some(scalar_span(scales)?),
                    self.bias.map(scalar_span).transpose()?,
                )
            }
            AttnKvStorage::F16 | AttnKvStorage::Bf16 | AttnKvStorage::F32 => {
                if self.scales.is_some() || self.bias.is_some() {
                    return Err(rule(
                        "layout",
                        "float KV does not take affine parameter planes",
                    ));
                }
                (None, None)
            }
        };
        Ok(AttnKvExtents {
            payload_bytes,
            scale_bytes,
            bias_bytes,
        })
    }
}

/// Borrowed read-only KV planes; check again at submission before forming native arguments.
#[derive(Clone, Copy)]
pub(crate) struct AttnKvView<'b> {
    pub(crate) layout: AttnKvLayout,
    pub(crate) payload: DeviceRange<'b>,
    pub(crate) scales: Option<DeviceRange<'b>>,
    pub(crate) bias: Option<DeviceRange<'b>>,
}

impl AttnKvView<'_> {
    /// Physical reads only; the caller supplies admitted, nonempty write claims.
    /// Backend support and stream/completion admission stay with the caller.
    pub(in crate::kernels::cuda) fn check(
        &self,
        ctx: &CudaContext,
        shape: [usize; 3],
        writes: &[Claim<'_>],
    ) -> Result<AttnKvExtents, EngError> {
        let [rows, heads, dim] = shape;
        let extents = self.layout.extents(rows, heads, dim)?;
        let payload_align = match self.layout.storage {
            AttnKvStorage::F16 | AttnKvStorage::Bf16 => 2,
            AttnKvStorage::F32 => 4,
            AttnKvStorage::Q8Affine { .. } | AttnKvStorage::Q4Affine { .. } => 1,
        };
        let check_plane = |name: &'static str, range: &DeviceRange<'_>, need, align| {
            require_fit(name, range, need, if need == 0 { 1 } else { align })?;
            ctx.raw_range(range)?;
            if need != 0 {
                for write in writes {
                    require_apart(&Claim::of(name, range, need), write)?;
                }
            }
            Ok::<_, EngError>(())
        };
        if !self
            .layout
            .payload_strides
            .aligned(rows, heads, payload_align)
        {
            return Err(rule("kv_payload", "unaligned active payload stride"));
        }
        check_plane(
            "kv_payload",
            &self.payload,
            extents.payload_bytes,
            payload_align,
        )?;
        let groups = match self.layout.storage {
            AttnKvStorage::Q8Affine { group_size, .. }
            | AttnKvStorage::Q4Affine { group_size, .. } => dim / group_size,
            _ => 1,
        };
        let parameters = [
            (
                "kv_scales",
                self.layout.scales,
                self.scales,
                extents.scale_bytes,
            ),
            ("kv_bias", self.layout.bias, self.bias, extents.bias_bytes),
        ];
        for (name, layout, range, need) in parameters {
            match (layout, range, need) {
                (None, None, None) => {}
                (Some(layout), Some(range), Some(need)) => {
                    let align = usize::try_from(layout.dtype.byte_width())
                        .map_err(|_| rule(name, "invalid scalar alignment"))?;
                    if !layout.strides.aligned(rows, heads, align)
                        || (rows != 0
                            && heads != 0
                            && groups > 1
                            && !layout.group_stride_bytes.is_multiple_of(align))
                    {
                        return Err(rule(name, "unaligned active scalar stride"));
                    }
                    check_plane(name, &range, need, align)?;
                }
                _ => return Err(rule(name, "KV plane layout and range presence disagree")),
            }
        }
        Ok(extents)
    }
}

/// The Q8 affine view of one layer's `Int8G32` KV planes, the layout `kv8_chunk` and the decode
/// attention share: signed codes `[kv head][cell][head_dim]` and f16 scales
/// `[kv head][cell][head_dim / 32]`, 32-value groups, no bias plane. `cells` is the capacity of a
/// kv head's plane, so the head stride is a whole plane; the view spans both planes as they are.
pub(crate) fn kv8_plane_view<'b>(
    codes: DeviceRange<'b>,
    scales: DeviceRange<'b>,
    cells: usize,
    head_dim: usize,
) -> AttnKvView<'b> {
    let groups = head_dim / 32;
    AttnKvView {
        layout: AttnKvLayout {
            storage: AttnKvStorage::Q8Affine {
                group_size: 32,
                signed: true,
            },
            payload_strides: AttnStrides {
                time_stride_bytes: head_dim,
                head_stride_bytes: cells * head_dim,
            },
            scales: Some(AttnScalarLayout {
                dtype: Dtype::F16,
                strides: AttnStrides {
                    time_stride_bytes: groups * 2,
                    head_stride_bytes: cells * groups * 2,
                },
                group_stride_bytes: 2,
            }),
            bias: None,
        },
        payload: codes,
        scales: Some(scales),
        bias: None,
    }
}

/// Builds Q8 affine KV views directly from a `Kv8BtSlab`, honoring strided `HeadMajor` elastic
/// VMM layouts (`code_stride_blocks >= total_blocks`, `scale_stride_blocks >= total_blocks`) so
/// paged prefill kernels run without dropping VMM slabs back to scalar attention.
pub(crate) fn kv8_slab_views<'b>(
    slab: crate::kernels::cuda::resident::kv8_block_table::Kv8BtSlab<'b>,
) -> Result<[AttnKvView<'b>; 2], EngError> {
    use crate::kernels::cuda::resident::kv8_block_table::{KV8_BT_BLOCK_TOKENS, Kv8BtSlabLayout};
    let shape = slab.shape;
    if shape.layout != Kv8BtSlabLayout::HeadMajor {
        return Err(rule(
            "slab layout",
            "paged prefill Q8 views require HeadMajor layout",
        ));
    }
    if shape.total_blocks == 0
        || shape.code_stride_blocks < shape.total_blocks
        || shape.scale_stride_blocks < shape.total_blocks
    {
        return Err(rule(
            "slab stride",
            "HeadMajor slab requires total_blocks >= 1 and code/scale strides >= total_blocks",
        ));
    }
    let hd = shape.head_dim;
    if hd == 0 || !hd.is_multiple_of(32) {
        return Err(rule(
            "slab head_dim",
            "paged prefill Q8 views require non-zero head_dim divisible by 32",
        ));
    }
    let _cells = shape
        .total_blocks
        .checked_mul(KV8_BT_BLOCK_TOKENS)
        .ok_or_else(|| rule("slab cells", "total_blocks * block_tokens overflow"))?;
    let code_head_stride = shape
        .code_stride_blocks
        .checked_mul(KV8_BT_BLOCK_TOKENS)
        .and_then(|c| c.checked_mul(hd))
        .ok_or_else(|| rule("slab stride", "code head stride overflow"))?;
    let groups = hd / 32;
    let scale_time_stride = groups
        .checked_mul(2)
        .ok_or_else(|| rule("slab stride", "scale time stride overflow"))?;
    let scale_head_stride = shape
        .scale_stride_blocks
        .checked_mul(KV8_BT_BLOCK_TOKENS)
        .and_then(|c| c.checked_mul(scale_time_stride))
        .ok_or_else(|| rule("slab stride", "scale head stride overflow"))?;
    let layout = AttnKvLayout {
        storage: AttnKvStorage::Q8Affine {
            group_size: 32,
            signed: true,
        },
        payload_strides: AttnStrides {
            time_stride_bytes: hd,
            head_stride_bytes: code_head_stride,
        },
        scales: Some(AttnScalarLayout {
            dtype: Dtype::F16,
            strides: AttnStrides {
                time_stride_bytes: scale_time_stride,
                head_stride_bytes: scale_head_stride,
            },
            group_stride_bytes: 2,
        }),
        bias: None,
    };
    Ok([
        AttnKvView {
            layout,
            payload: slab.k_codes,
            scales: Some(slab.k_scales),
            bias: None,
        },
        AttnKvView {
            layout,
            payload: slab.v_codes,
            scales: Some(slab.v_scales),
            bias: None,
        },
    ])
}

fn check_storage(storage: AttnKvStorage, dim: usize) -> Result<(), EngError> {
    if storage == AttnKvStorage::F16 {
        return Ok(());
    }
    if storage.payload_cell_bytes(dim).is_none() {
        return Err(rule(
            "storage",
            "invalid KV payload extent or affine group size",
        ));
    }
    if let AttnKvStorage::Q8Affine { group_size, .. } = storage
        && ([64, 128, 256].contains(&dim) || (dim == CPF_ATTN_WIDE_HEAD_DIM && group_size == 32))
    {
        return Ok(());
    }
    Err(rule(
        "storage",
        &format!("{storage:?} at D{dim} is not implemented by this CUDA entry"),
    ))
}

/// Geometry of one prefill attention call: `m` tokens at the positions `p0 .. p0 + m`,
/// `n_head` query heads over `n_kv_head` kv heads (GQA1/8 initially), the head size, the
/// cache length and the projection row length (0 or unused without `proj`).
#[derive(Debug, Clone, Copy)]
pub(crate) struct AttnPrefillShape {
    pub(crate) m: usize,
    pub(crate) n_head: usize,
    pub(crate) n_kv_head: usize,
    pub(crate) head_dim: usize,
    pub(crate) cache_rows: usize,
    pub(crate) ld: usize,
    /// The position of token 0: a launch argument, never a device word.
    pub(crate) p0: i64,
}

/// One absolute key segment occupying one slot of the shared partial buffer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct AttnPrefillSegment {
    pub(crate) key_origin: usize,
    pub(crate) key_rows: usize,
    pub(crate) part_index: usize,
}

/// One prefill attention call. All ranges are device ranges of this context.
///
/// - `q`: f32 `[m][n_head][head_dim]`, 16-byte aligned, after RMSNorm and rope, not scaled.
/// - `proj`: none (no output gate) or f32 `[m][ld]` with `ld >= n_head * 2 * head_dim`; head
///   `h`'s gate is at column `h * 2 * head_dim + head_dim + d`.
/// - `sinks`: optional published f32 `[n_head]`, 4-byte aligned, raw and unscaled;
///   contributes denominator mass once after partition merge, with no value vector.
/// - `k_cache`, `v_cache`: legacy F16 planes, or the corresponding Q8 view payload ranges.
/// - `kv_views`: both Q8 planes and affine layouts; absent for the legacy F16 path.
/// - `part`: f32 scratch of [`cpf_attn_part_bytes`] bytes of the call's split (the launch
///   plan's, [`cpf_attn_launch_plan`]; the driver allocates the flat [`CPF_ATTN_PART_CAP`]),
///   16-byte aligned, no initialization needed; only the active splits are written.
/// - `out`: f32 `[m][n_head * head_dim]`, 16-byte aligned; NaN on device bounds failure.
/// - `status`: `None`, or one device `i32`; device bounds failure ORs mask 8.
///   Host-side refusals change no device bytes; valid launches leave status untouched.
/// - `q_tile`: the compiled tile; only 8 runs.
/// - `scale`: multiplies the scores, finite and in `(0, 1e30)`; `1/sqrt(256) = 0.0625`.
pub(crate) struct AttnPrefillCall<'b> {
    pub(crate) storage: AttnKvStorage,
    pub(crate) shape: AttnPrefillShape,
    pub(crate) span: CpfAttnSpan,
    pub(crate) split: CpfAttnSplit,
    pub(crate) q_tile: usize,
    pub(crate) scale: f32,
    pub(crate) q: DeviceRange<'b>,
    pub(crate) proj: Option<DeviceRange<'b>>,
    pub(crate) k_cache: DeviceRange<'b>,
    pub(crate) v_cache: DeviceRange<'b>,
    pub(crate) kv_views: Option<[AttnKvView<'b>; 2]>,
    pub(crate) part: DeviceRange<'b>,
    pub(crate) out: DeviceRange<'b>,
    pub(crate) status: Option<DeviceRange<'b>>,
    pub(crate) sinks: Option<DeviceRange<'b>>,
}

fn geometry(shape: &AttnPrefillShape) -> CpfAttnGeometry {
    CpfAttnGeometry {
        m: shape.m,
        n_head: shape.n_head,
        n_kv_head: shape.n_kv_head,
        head_dim: shape.head_dim,
    }
}

fn plan_of(split: &CpfAttnSplit) -> CpfAttnPlan {
    CpfAttnPlan {
        q_tile: CPF_ATTN_Q_TILE,
        max_splits: split.max_splits,
        min_keys: split.min_keys,
    }
}

fn to_int(tag: &str, value: usize) -> Result<c_int, EngError> {
    c_int::try_from(value).map_err(|_| rule(tag, &format!("{tag} is {value}, above i32::MAX")))
}

/// Checks every shape rule and converts the integers once, so that no conversion can fail
/// inside the launch closure. Each refusal carries the tag `attn_prefill: <rule>`.
pub(in crate::kernels::cuda) fn check_shape(
    shape: &AttnPrefillShape,
    q_tile: usize,
) -> Result<crate::kernels::cuda::native::prefill::attn_prefill::AttnPrefillInts, EngError> {
    check_shape_mode(shape, q_tile, false, AttnKvStorage::F16)
}

fn check_full_shape(
    shape: &AttnPrefillShape,
    q_tile: usize,
    span: &CpfAttnSpan,
    storage: AttnKvStorage,
) -> Result<crate::kernels::cuda::native::prefill::attn_prefill::AttnPrefillInts, EngError> {
    check_shape_mode(shape, q_tile, span.ring > 0, storage)
}

fn check_shape_mode(
    shape: &AttnPrefillShape,
    q_tile: usize,
    absolute_positions: bool,
    storage: AttnKvStorage,
) -> Result<crate::kernels::cuda::native::prefill::attn_prefill::AttnPrefillInts, EngError> {
    use crate::kernels::cuda::native::prefill::attn_prefill::AttnPrefillInts;
    if q_tile != CPF_ATTN_Q_TILE {
        return Err(rule(
            "q_tile",
            &format!("q_tile is {q_tile}, not the compiled tile {CPF_ATTN_Q_TILE}"),
        ));
    }
    let q8 = matches!(storage, AttnKvStorage::Q8Affine { .. });
    if ![64, 128, HEAD_DIM, CPF_ATTN_WIDE_HEAD_DIM].contains(&shape.head_dim)
        || (!q8 && (shape.head_dim == 64 || shape.head_dim == CPF_ATTN_WIDE_HEAD_DIM))
    {
        return Err(rule(
            "head_dim",
            &format!("head_dim {} is unsupported for {storage:?}", shape.head_dim),
        ));
    }
    let n_kv_head = shape.n_kv_head;
    // The fp16 linear path is compiled for groups 1 and 8 at both head sizes, group 4 at 256
    // only, and group 16 at 128 only.
    if !(1..=MAX_KV_HEADS).contains(&n_kv_head)
        || !(1..=MAX_TOKENS).contains(&shape.n_head)
        || !shape.n_head.is_multiple_of(n_kv_head)
        || (!q8
            && !(shape.n_head == n_kv_head
                || (shape.n_head == 4 * n_kv_head && shape.head_dim == HEAD_DIM)
                || shape.n_head == GROUP * n_kv_head
                || (shape.n_head == 16 * n_kv_head && shape.head_dim == 128)))
    {
        return Err(rule(
            "group",
            &format!(
                "n_head {} over n_kv_head {} is unsupported for the selected storage (1 to 64 kv heads)",
                shape.n_head, n_kv_head
            ),
        ));
    }
    if !(1..=MAX_TOKENS).contains(&shape.m) {
        return Err(rule("m", &format!("m is {}, not 1 to 65535", shape.m)));
    }
    if !(1..=MAX_ROWS).contains(&shape.cache_rows) {
        return Err(rule(
            "cache_rows",
            &format!("cache_rows is {}, not 1 to 2^30 - 1", shape.cache_rows),
        ));
    }
    if shape.p0 < 0 {
        return Err(rule("p0", &format!("p0 is {}, below 0", shape.p0)));
    }
    let span = shape
        .p0
        .checked_add(i64::try_from(shape.m).map_err(|_| rule("m", "m is too large"))?)
        .ok_or_else(|| rule("p0", "p0 + m overflows"))?;
    let limit = if absolute_positions {
        MAX_ROWS
    } else {
        shape.cache_rows
    };
    if span > i64::try_from(limit).map_err(|_| rule("cache_rows", "too large"))? {
        return Err(rule(
            "p0",
            &format!("p0 + m is {span}, above the {} cache rows", limit),
        ));
    }
    Ok(AttnPrefillInts {
        ld: to_int("ld", shape.ld)?,
        p0: c_int::try_from(shape.p0).map_err(|_| rule("p0", "p0 is above i32::MAX"))?,
        m: to_int("m", shape.m)?,
        n_head: to_int("n_head", shape.n_head)?,
        n_kv_head: to_int("n_kv_head", n_kv_head)?,
        head_dim: to_int("head_dim", shape.head_dim)?,
        cache_rows: to_int("cache_rows", shape.cache_rows)?,
        max_splits: 0,
        min_keys: 0,
        window: 0,
        ring: 0,
    })
}

fn check_segment_shape(
    shape: &AttnPrefillShape,
    q_tile: usize,
    split: &CpfAttnSplit,
    storage: AttnKvStorage,
) -> Result<crate::kernels::cuda::native::prefill::attn_prefill::AttnPrefillInts, EngError> {
    let ints = check_shape_mode(shape, q_tile, true, storage)?;
    let bytes = cpf_attn_part_bytes(geometry(shape), plan_of(split))?;
    if bytes > CPF_ATTN_PART_CAP {
        return Err(EngError::MemoryPlan(format!(
            "attn_prefill: segment partials need {bytes} bytes, above the {CPF_ATTN_PART_CAP} byte budget"
        )));
    }
    Ok(ints)
}

fn check_segment(
    shape: &AttnPrefillShape,
    split: &CpfAttnSplit,
    segment: AttnPrefillSegment,
    storage: AttnKvStorage,
) -> Result<AttnPrefillLaunch, EngError> {
    let ints = check_segment_shape(shape, CPF_ATTN_Q_TILE, split, storage)?;
    let end = ints.p0 as usize + ints.m as usize;
    if segment.key_rows == 0
        || segment.key_rows > shape.cache_rows
        || segment
            .key_origin
            .checked_add(segment.key_rows)
            .is_none_or(|hi| hi > end)
        || segment.part_index >= split.max_splits
    {
        return Err(rule(
            "segment",
            "key extent or partial slot is out of bounds",
        ));
    }
    Ok(AttnPrefillLaunch::Part {
        key_origin: to_int("key_origin", segment.key_origin)?,
        key_rows: to_int("key_rows", segment.key_rows)?,
        part_index: to_int("part_index", segment.part_index)?,
    })
}

/// Checks the projection row, the span rules and the split plan.
fn check_span_split(call: &AttnPrefillCall<'_>) -> Result<(), EngError> {
    let (shape, span, split) = (&call.shape, &call.span, &call.split);
    if call.proj.is_some() && shape.ld < shape.n_head * 2 * shape.head_dim {
        return Err(rule("ld", "ld is below n_head * 2 * head_dim"));
    }
    if span.window < 0 {
        return Err(rule("window", "window is negative"));
    }
    if span.ring < 0 {
        return Err(rule("ring", "ring is negative"));
    }
    if span.ring > 0 {
        let tokens_after = i64::try_from(shape.m - 1).map_err(|_| rule("m", "m is too large"))?;
        let rows = i64::try_from(shape.cache_rows).map_err(|_| rule("cache_rows", "too large"))?;
        if span.window == 0 {
            return Err(rule("ring", "a ring needs a window"));
        }
        if span.ring > rows {
            return Err(rule("ring", "ring is above cache_rows"));
        }
        if span
            .window
            .checked_add(tokens_after)
            .is_none_or(|need| span.ring < need)
        {
            return Err(rule("ring", "ring is below window + m - 1"));
        }
    }
    if !(1..=CPF_ATTN_MAX_SPLITS).contains(&split.max_splits) {
        return Err(rule(
            "max_splits",
            &format!("max_splits is {}, not 1 to 128", split.max_splits),
        ));
    }
    let keys_ok = (CPF_ATTN_TILE_KEYS..=MAX_MIN_KEYS).contains(&split.min_keys)
        && split.min_keys.is_multiple_of(CPF_ATTN_TILE_KEYS);
    if !keys_ok {
        return Err(rule(
            "min_keys",
            "min_keys is not a multiple of 32 up to 2^20",
        ));
    }
    if !(call.scale.is_finite() && call.scale > 0.0 && call.scale < SCALE_LIMIT) {
        return Err(rule("scale", "scale is not finite and in (0, 1e30)"));
    }
    Ok(())
}

/// Bytes each range must hold, from the checked sizing functions (a product that cannot fit
/// `usize` was already refused as a shape rule; the saturating helpers stay total).
struct Needs {
    q: usize,
    proj: usize,
    sinks: usize,
    cache: [usize; 2],
    part: usize,
    out: usize,
}

fn needs(call: &AttnPrefillCall<'_>) -> Result<Needs, EngError> {
    let shape = &call.shape;
    let heads = shape.n_head * shape.head_dim;
    let proj = if call.proj.is_some() {
        (shape.m - 1)
            .saturating_mul(shape.ld)
            .saturating_add(heads * 2)
            .saturating_mul(4)
    } else {
        0
    };
    let cache = match &call.kv_views {
        Some(views) => {
            let extent = |view: &AttnKvView<'_>| {
                view.layout
                    .extents(shape.cache_rows, shape.n_kv_head, shape.head_dim)
                    .map(|e| e.payload_bytes)
            };
            [extent(&views[0])?, extent(&views[1])?]
        }
        None => {
            [shape
                .cache_rows
                .saturating_mul(shape.n_kv_head)
                .saturating_mul(shape.head_dim)
                .saturating_mul(2); 2]
        }
    };
    Ok(Needs {
        q: shape.m.saturating_mul(heads).saturating_mul(4),
        proj,
        sinks: shape.n_head.saturating_mul(4),
        cache,
        part: cpf_attn_part_bytes(geometry(shape), plan_of(&call.split))?,
        out: shape.m.saturating_mul(heads).saturating_mul(4),
    })
}

/// Size and alignment of each range, one `require_fit` per range: the `part` guard compares
/// against the plan's bytes (`cpf_attn_part_bytes`).
fn check_fit(call: &AttnPrefillCall<'_>, need: &Needs) -> Result<(), EngError> {
    require_fit("q", &call.q, need.q, 16)?;
    if let Some(proj) = &call.proj {
        require_fit("proj", proj, need.proj, 4)?;
    }
    if let Some(sinks) = &call.sinks {
        require_fit("sinks", sinks, need.sinks, 4)?;
    }
    let cache_align = if call.kv_views.is_some() { 1 } else { 16 };
    require_fit("k_cache", &call.k_cache, need.cache[0], cache_align)?;
    require_fit("v_cache", &call.v_cache, need.cache[1], cache_align)?;
    require_fit("part", &call.part, need.part, 16)?;
    require_fit("out", &call.out, need.out, 16)?;
    if let Some(status) = &call.status {
        require_fit("status", status, 4, 4)?;
    }
    Ok(())
}

/// Disjointness: `out` and `part` are written, so each is apart from every other range of the
/// call; the inputs may overlap each other, but a status write must not corrupt sinks.
fn check_apart(call: &AttnPrefillCall<'_>, need: &Needs) -> Result<(), EngError> {
    let out = Claim::of("out", &call.out, need.out);
    let part = Claim::of("part", &call.part, need.part);
    let reads = [
        Some(Claim::of("q", &call.q, need.q)),
        Some(Claim::of("k_cache", &call.k_cache, need.cache[0])),
        Some(Claim::of("v_cache", &call.v_cache, need.cache[1])),
        call.proj
            .as_ref()
            .map(|proj| Claim::of("proj", proj, need.proj)),
        call.sinks
            .as_ref()
            .map(|sinks| Claim::of("sinks", sinks, need.sinks)),
    ];
    for read in reads.iter().flatten() {
        require_apart(&out, read)?;
    }
    require_apart(&out, &part)?;
    for read in reads.iter().flatten() {
        require_apart(&part, read)?;
    }
    if let Some(status) = &call.status {
        let status = Claim::of("status", status, 4);
        require_apart(&status, &out)?;
        require_apart(&status, &part)?;
        for read in reads.iter().flatten() {
            require_apart(&status, read)?;
        }
    }
    Ok(())
}

fn check_kv_views(
    ctx: &CudaContext,
    call: &AttnPrefillCall<'_>,
    need: &Needs,
) -> Result<(), EngError> {
    let Some(views) = &call.kv_views else {
        return if call.storage == AttnKvStorage::F16 {
            Ok(())
        } else {
            Err(rule("kv_views", "Q8 storage requires both plane views"))
        };
    };
    if !matches!(call.storage, AttnKvStorage::Q8Affine { .. }) {
        return Err(rule("kv_views", "tagged views require Q8 storage"));
    }
    /* K carries the call's storage; V may match it (uniform q8) or stay F16
     * (the mixed "q8k" profile). */
    let plane_storage_ok = |plane: usize, view: &AttnKvView<'_>| {
        view.layout.storage == call.storage
            || (plane == 1 && matches!(view.layout.storage, AttnKvStorage::F16))
    };
    if call.shape.head_dim == CPF_ATTN_WIDE_HEAD_DIM {
        check_wide(call, views)?;
    }
    let mut writes = vec![
        Claim::of("out", &call.out, need.out),
        Claim::of("part", &call.part, need.part),
    ];
    if let Some(status) = &call.status {
        writes.push(Claim::of("status", status, 4));
    }
    for (plane, (view, cache)) in views.iter().zip([&call.k_cache, &call.v_cache]).enumerate() {
        if !plane_storage_ok(plane, view)
            || !std::ptr::eq(view.payload.buffer(), cache.buffer())
            || view.payload.offset() != cache.offset()
            || view.payload.bytes() != cache.bytes()
        {
            return Err(rule(
                "kv_views",
                "selected storage and cache payload range must match each view",
            ));
        }
        view.check(
            ctx,
            [
                call.shape.cache_rows,
                call.shape.n_kv_head,
                call.shape.head_dim,
            ],
            &writes,
        )?;
    }
    Ok(())
}

/// The rules of the paged head_dim 128 Q8 FA2 kernels on top of the shared view checks: both
/// planes Q8 affine with 32-value groups and no bias, GQA group in {2, 4, 8, 16}, and 8-byte
/// aligned payload/strides matching `q8_d128_fa2_views`.
fn check_d128_paged(
    call: &AttnPrefillCall<'_>,
    views: &[AttnKvView<'_>; 2],
) -> Result<(i32, bool), EngError> {
    let shape = &call.shape;
    let group = if shape.n_head == 16 * shape.n_kv_head {
        16
    } else if shape.n_head == 8 * shape.n_kv_head {
        8
    } else if shape.n_head == 4 * shape.n_kv_head {
        4
    } else if shape.n_head == 2 * shape.n_kv_head {
        2
    } else {
        return Err(rule(
            "paged",
            "paged head_dim 128 prefill requires GQA group 2, 4, 8, or 16",
        ));
    };
    let mut fast_signed_f16 = true;
    for view in views {
        let strides = view.layout.payload_strides;
        let AttnKvStorage::Q8Affine {
            group_size: 32,
            signed,
        } = view.layout.storage
        else {
            return Err(rule(
                "storage",
                "paged head_dim 128 prefill requires Q8 affine K and V planes with group_size 32",
            ));
        };
        let scale_dtype = view.layout.scales.as_ref().map(|s| s.dtype);
        fast_signed_f16 &= signed && scale_dtype == Some(Dtype::F16);
        let align_ok = view.layout.bias.is_none()
            && view.payload.offset().is_multiple_of(8)
            && (shape.cache_rows <= 1 || strides.time_stride_bytes.is_multiple_of(8))
            && (shape.n_kv_head <= 1 || strides.head_stride_bytes.is_multiple_of(8));
        if !align_ok {
            return Err(rule(
                "storage",
                "paged head_dim 128 prefill requires no bias and 8-byte aligned payload/strides",
            ));
        }
    }
    Ok((group, fast_signed_f16))
}

/// The rules of the head_dim 512 kernel on top of the shared view checks: both planes Q8
/// affine with 32-value groups and no bias, four query heads per kv head, and payload rows
/// and heads the kernel's 16-byte loads can address.
fn check_wide(call: &AttnPrefillCall<'_>, views: &[AttnKvView<'_>; 2]) -> Result<(), EngError> {
    let shape = &call.shape;
    if shape.n_head != WIDE_GROUP * shape.n_kv_head {
        return Err(rule(
            "group",
            &format!(
                "head_dim {CPF_ATTN_WIDE_HEAD_DIM} takes {WIDE_GROUP} query heads per kv head, \
                 got {} over {}",
                shape.n_head, shape.n_kv_head
            ),
        ));
    }
    for view in views {
        let strides = view.layout.payload_strides;
        let ok = matches!(
            view.layout.storage,
            AttnKvStorage::Q8Affine { group_size: 32, .. }
        ) && view.layout.bias.is_none()
            && view.payload.offset().is_multiple_of(16)
            && strides.time_stride_bytes.is_multiple_of(16)
            && strides.head_stride_bytes.is_multiple_of(16);
        if !ok {
            return Err(rule(
                "storage",
                &format!(
                    "head_dim {CPF_ATTN_WIDE_HEAD_DIM} needs Q8 affine planes with 32-value \
                     groups, no bias and 16-byte aligned payload rows"
                ),
            ));
        }
    }
    Ok(())
}

/// The fixed-stride plan of a full wide launch must reach the last key a tile can see: the cache
/// rows, or the window, one tile of rows and the stride the first visible key is rounded down by.
fn check_wide_split(call: &AttnPrefillCall<'_>) -> Result<(), EngError> {
    let reach = if call.span.window > 0 {
        usize::try_from(call.span.window)
            .unwrap_or(usize::MAX)
            .saturating_add(CPF_ATTN_TILE_ROWS)
            .saturating_add(call.split.min_keys.saturating_sub(1))
    } else {
        call.shape.cache_rows
    };
    if call.split.max_splits.saturating_mul(call.split.min_keys) < reach {
        return Err(rule(
            "wide split",
            &format!(
                "head_dim {CPF_ATTN_WIDE_HEAD_DIM} needs max_splits * min_keys >= {reach}, \
                 got {} * {} (see cpf_attn_wide_split)",
                call.split.max_splits, call.split.min_keys
            ),
        ));
    }
    Ok(())
}

// A test switch that lets a plan past the host check, so the device-side check of the same rule
// can be shown to refuse it.
#[cfg(test)]
thread_local! {
    static SKIP_WIDE_SPLIT_CHECK: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

#[cfg(test)]
fn wide_split_check_skipped() -> bool {
    SKIP_WIDE_SPLIT_CHECK.with(std::cell::Cell::get)
}

#[cfg(not(test))]
fn wide_split_check_skipped() -> bool {
    false
}

fn raw_kv<'b>(ctx: &CudaContext, view: &AttnKvView<'b>) -> Result<AttnKvRaw<'b>, EngError> {
    Ok(AttnKvRaw {
        layout: view.layout,
        payload: ctx.raw_range(&view.payload)?,
        scales: view.scales.as_ref().map(|r| ctx.raw_range(r)).transpose()?,
        bias: view.bias.as_ref().map(|r| ctx.raw_range(r)).transpose()?,
    })
}

/// Block-table descriptor for paged `head_dim` in `{256, 512}` prefill over 128-token KV8 slab blocks.
#[derive(Clone, Copy)]
pub(crate) struct AttnBlockTable<'a> {
    /// Device `u32[max_blocks]` physical block IDs (`0` is reserved `NULL_BLOCK`).
    pub(crate) block_table: DeviceRange<'a>,
    /// Logical capacity of `block_table` in 128-token blocks (`>= 1`).
    pub(crate) max_blocks: usize,
}

impl CudaContext {
    /// Queues the chunked-prefill attention of `call` on `stream`: the part kernel (one
    /// partial per query row per active split; on sm_80 and later the head_dim-quarter
    /// kernel, 512 threads, one block per SM), then the combine (fixed order, the sigmoid
    /// output gate when `proj` is given). Returns when both are queued; the output is valid
    /// after the stream drained. The split is the caller's: the driver passes the launch
    /// plan's ([`cpf_attn_launch_plan`]).
    ///
    /// Head dimension 512 ([`CPF_ATTN_WIDE_HEAD_DIM`]) runs its own part kernel (16 warps of a
    /// 32-row tile of one kv head, 80 KB of dynamic shared memory, one block per SM), then the
    /// same combine. It takes Q8 affine planes only, with four query heads per kv head,
    /// 32-value groups, no bias and 16-byte aligned payload rows and heads; every other
    /// combination, and a device whose PTX is below sm_80 or whose shared-memory opt-in is
    /// below 80 KB, is a `BadRequest` before any device write. The part and combine entries
    /// ([`Self::attn_prefill_part`], [`Self::attn_prefill_combine`]) take the same path.
    ///
    /// Positions require `p0 >= 0` and `p0 + m <= MAX_ROWS`; linear calls additionally need
    /// `p0 + m <= cache_rows`. Rust and C refuse bad bounds, also re-checked on the device
    /// (no partial, NaN `out`, mask 8 of the optional status word). A chunk whose partials
    /// exceed 64 MiB at its own split count is a `MemoryPlan` refusal: shrink the chunk.
    ///
    /// Returns `BadRequest`, before any native call and with the backend unchanged, for a
    /// buffer or stream of another context, a tile, shape, span, split or scale the kernel
    /// refuses, a `p0 + m` beyond its applicable bound, a short or misaligned range, and
    /// an `out` or `part` range that overlaps another range of the call.
    pub(crate) fn attn_prefill(
        &self,
        stream: &DeviceStream,
        call: AttnPrefillCall<'_>,
    ) -> Result<(), EngError> {
        self.attn_prefill_enqueue(stream, call, AttnPrefillLaunch::Full)
    }

    #[cfg(test)]
    pub(in crate::kernels::cuda) fn attn_prefill_d128_g16_mode(
        &self,
        stream: &DeviceStream,
        call: AttnPrefillCall<'_>,
        mode: i32,
    ) -> Result<(), EngError> {
        self.attn_prefill_enqueue(stream, call, AttnPrefillLaunch::D128G16Mode(mode))
    }

    #[cfg(test)]
    pub(in crate::kernels::cuda) fn attn_prefill_d128_g16_probe(
        &self,
        mode: i32,
    ) -> Result<crate::kernels::cuda::native::prefill::attn_prefill::D128G16Probe, EngError> {
        let _dispatch = self.enter()?;
        crate::kernels::cuda::native::prefill::attn_prefill::attn_prefill_d128_g16_probe(mode)
            .map_err(|status| {
                crate::kernels::cuda::diagnostic_backend_error(
                    "attn_prefill D128 G16 device probe",
                    status,
                )
            })
    }

    /// Whether this context's device and environment support the paged Q8 `D=256, G=8` FA2
    /// Tensor Core kernel required for mode-4 shared-prefix cascade execution.
    pub(crate) fn attn_prefill_q8_d256_fa2_paged_supported(&self) -> Result<bool, EngError> {
        let _dispatch = self.enter()?;
        attn_prefill_q8_d256_fa2_paged_supported().map_err(|status| {
            crate::kernels::cuda::diagnostic_backend_error(
                "attn_prefill Q8 D256 paged FA2 device query",
                status,
            )
        })
    }

    fn cascade_prefix_geom_ok(shape: &AttnPrefillShape) -> bool {
        shape.n_kv_head > 0
            && shape.n_head.is_multiple_of(shape.n_kv_head)
            && matches!(
                (shape.head_dim, shape.n_head / shape.n_kv_head),
                (256, 8) | (128, 4 | 8 | 16)
            )
    }

    fn check_cascade_prefix_views(call: &AttnPrefillCall<'_>) -> Result<(), EngError> {
        let Some(views) = call.kv_views.as_ref() else {
            return Err(rule(
                "kv_views",
                "cascade_prefix_paged requires signed Int8G32 F16-scale KV views",
            ));
        };
        for view in views {
            let strides = view.layout.payload_strides;
            let fast_q8 = matches!(
                view.layout.storage,
                AttnKvStorage::Q8Affine {
                    group_size: 32,
                    signed: true,
                }
            );
            let f16_scale = view.layout.scales.is_some_and(|s| s.dtype == Dtype::F16);
            let align_ok = view.layout.bias.is_none()
                && view.payload.offset().is_multiple_of(8)
                && (call.shape.cache_rows <= 1 || strides.time_stride_bytes.is_multiple_of(8))
                && (call.shape.n_kv_head <= 1 || strides.head_stride_bytes.is_multiple_of(8));
            if !fast_q8 || !f16_scale || !align_ok {
                return Err(rule(
                    "kv_views",
                    "cascade_prefix_paged requires signed Int8G32, F16 scales, no bias, and 8-byte aligned payload/strides",
                ));
            }
        }
        Ok(())
    }

    fn cascade_prefix_paged_supported(&self, shape: &AttnPrefillShape) -> Result<bool, EngError> {
        if shape.head_dim == 256 {
            self.attn_prefill_q8_d256_fa2_paged_supported()
        } else {
            self.attn_prefill_d128_paged_supported(shape.n_head / shape.n_kv_head, true)
        }
    }

    /// Writes non-causal shared-prefix partials over `[0, shared_prefix_tokens)` for `call.shape.m`
    /// concurrent sequences using the paged Q8 `D=256, G=8` or `D=128, G in {4, 8, 16}` FA2 Tensor
    /// Core kernel (mode 4).
    pub(crate) fn attn_prefill_cascade_prefix_paged(
        &self,
        stream: &DeviceStream,
        call: AttnPrefillCall<'_>,
        paged: AttnBlockTable<'_>,
        shared_prefix_tokens: usize,
    ) -> Result<(), EngError> {
        const BLOCK_TOKENS: usize = 128;
        if shared_prefix_tokens < BLOCK_TOKENS
            || !shared_prefix_tokens.is_multiple_of(BLOCK_TOKENS)
            || !Self::cascade_prefix_geom_ok(&call.shape)
            || call.span.window != 0
            || call.span.ring != 0
            || call.shape.m > shared_prefix_tokens
            || paged.max_blocks == 0
            || shared_prefix_tokens
                > paged
                    .max_blocks
                    .checked_mul(BLOCK_TOKENS)
                    .ok_or_else(|| rule("paged", "max_blocks * 128 overflows"))?
            || call.shape.cache_rows < BLOCK_TOKENS
            || !call.shape.cache_rows.is_multiple_of(BLOCK_TOKENS)
        {
            return Err(rule(
                "cascade_prefix_paged",
                "requires (D=256, G=8) or (D=128, G in {4, 8, 16}), window=0, ring=0, m<=P, and P multiple of 128 within paged blocks",
            ));
        }
        check_storage(call.storage, call.shape.head_dim)?;
        Self::check_cascade_prefix_views(&call)?;
        if !self.cascade_prefix_paged_supported(&call.shape)? {
            return Err(rule(
                "cascade_prefix_paged",
                "paged Q8 FA2 Tensor Core kernel unavailable on this device or disabled",
            ));
        }
        self.ensure_usable()?;
        let mut clamp = call.shape;
        clamp.p0 = 0;
        let mut ints = check_shape_mode(&clamp, call.q_tile, true, call.storage)?;
        ints.ld = if call.proj.is_some() { ints.ld } else { 0 };
        check_span_split(&call)?;
        let bytes = cpf_attn_part_bytes(geometry(&call.shape), plan_of(&call.split))?;
        if bytes > CPF_ATTN_PART_CAP {
            return Err(EngError::MemoryPlan(format!(
                "attn_prefill: part cap: cascade prefix partials need {bytes} bytes, above {CPF_ATTN_PART_CAP}"
            )));
        }
        let need = needs(&call)?;
        check_fit(&call, &need)?;
        check_apart(&call, &need)?;
        let table_bytes = paged
            .max_blocks
            .checked_mul(4)
            .ok_or_else(|| rule("paged", "block_table byte length overflows"))?;
        require_fit("block_table", &paged.block_table, table_bytes, 4)?;
        let bt_claim = Claim::of("block_table", &paged.block_table, table_bytes);
        require_apart(&bt_claim, &Claim::of("out", &call.out, need.out))?;
        require_apart(&bt_claim, &Claim::of("part", &call.part, need.part))?;
        if let Some(status) = &call.status {
            require_apart(&bt_claim, &Claim::of("status", status, 4))?;
        }
        check_kv_views(self, &call, &need)?;
        ints.max_splits = to_int("max_splits", call.split.max_splits)?;
        ints.min_keys = to_int("min_keys", call.split.min_keys)?;
        ints.window = 0;
        ints.ring = 0;
        let max_blocks = to_int("max_blocks", paged.max_blocks)?;
        let p_i32 = to_int("shared_prefix_tokens", shared_prefix_tokens)?;
        let (q, k_cache, v_cache, part, out, block_table) = (
            self.raw_range(&call.q)?,
            self.raw_range(&call.k_cache)?,
            self.raw_range(&call.v_cache)?,
            self.raw_range(&call.part)?,
            self.raw_range(&call.out)?,
            self.raw_range(&paged.block_table)?,
        );
        let proj = call.proj.as_ref().map(|r| self.raw_range(r)).transpose()?;
        let status = call
            .status
            .as_ref()
            .map(|r| self.raw_range(r))
            .transpose()?;
        let sinks = call.sinks.as_ref().map(|r| self.raw_range(r)).transpose()?;
        let kv_views = match call.kv_views.as_ref() {
            Some([k, v]) => Some([raw_kv(self, k)?, raw_kv(self, v)?]),
            None => None,
        };
        let scale = call.scale;
        self.launch_on(stream, move |raw| {
            attn_prefill_cascade_prefix_paged_launch(
                raw,
                AttnPrefillRaw {
                    q,
                    proj,
                    k_cache,
                    v_cache,
                    kv_views,
                    part,
                    out,
                    status,
                    sinks,
                    ints,
                    scale,
                },
                AttnBlockTableRaw {
                    block_table,
                    max_blocks,
                    block_tokens: BLOCK_TOKENS as c_int,
                },
                p_i32,
            )
        })
    }

    /// Queues paged `head_dim` in `{128, 256, 512}` chunked-prefill attention over 128-token KV8 slab blocks
    /// indexed by `paged.block_table`, sharing the `sm_80+` MMA part and combine kernels with
    /// [`Self::attn_prefill`].
    pub(crate) fn attn_prefill_paged(
        &self,
        stream: &DeviceStream,
        call: AttnPrefillCall<'_>,
        paged: AttnBlockTable<'_>,
    ) -> Result<(), EngError> {
        const BLOCK_TOKENS: usize = 128;
        if call.shape.head_dim != CPF_ATTN_WIDE_HEAD_DIM
            && call.shape.head_dim != 256
            && call.shape.head_dim != 128
        {
            return Err(rule(
                "paged",
                &format!("paged prefill requires head_dim 128, 256, or {CPF_ATTN_WIDE_HEAD_DIM}"),
            ));
        }
        if call.shape.head_dim == 128
            && call.shape.n_head != 2 * call.shape.n_kv_head
            && call.shape.n_head != 4 * call.shape.n_kv_head
            && call.shape.n_head != 8 * call.shape.n_kv_head
            && call.shape.n_head != 16 * call.shape.n_kv_head
        {
            return Err(rule(
                "paged",
                "paged head_dim 128 prefill requires GQA group 2, 4, 8, or 16",
            ));
        }
        if call.span.window != 0 || call.span.ring != 0 {
            return Err(rule("paged", "paged prefill requires zero window and ring"));
        }
        if paged.max_blocks == 0 {
            return Err(rule("paged", "max_blocks must be >= 1"));
        }
        if call.shape.cache_rows < BLOCK_TOKENS
            || !call.shape.cache_rows.is_multiple_of(BLOCK_TOKENS)
        {
            return Err(rule(
                "paged",
                "physical slab cache_rows must be a positive multiple of 128",
            ));
        }
        check_storage(call.storage, call.shape.head_dim)?;
        if !matches!(call.storage, AttnKvStorage::Q8Affine { .. }) || call.kv_views.is_none() {
            return Err(rule(
                "kv_views",
                "paged prefill requires Q8 affine KV plane views",
            ));
        }
        self.ensure_usable()?;
        let mut ints = check_shape_mode(&call.shape, call.q_tile, true, call.storage)?;
        let logical_end = usize::try_from(call.shape.p0)
            .ok()
            .and_then(|p0| p0.checked_add(call.shape.m))
            .ok_or_else(|| rule("p0", "p0 + m overflows"))?;
        let logical_cap = paged
            .max_blocks
            .checked_mul(BLOCK_TOKENS)
            .ok_or_else(|| rule("paged", "max_blocks * 128 overflows"))?;
        if logical_end > logical_cap {
            return Err(rule(
                "p0",
                &format!("p0 + m is {logical_end}, above paged capacity {logical_cap}"),
            ));
        }
        ints.ld = if call.proj.is_some() { ints.ld } else { 0 };
        check_span_split(&call)?;
        if call.shape.head_dim == CPF_ATTN_WIDE_HEAD_DIM
            && call.split.max_splits.saturating_mul(call.split.min_keys) < logical_end
        {
            return Err(rule(
                "wide split",
                &format!(
                    "paged wide prefill needs max_splits * min_keys >= {logical_end}, got {} * {}",
                    call.split.max_splits, call.split.min_keys
                ),
            ));
        }
        let bytes = cpf_attn_part_bytes(geometry(&call.shape), plan_of(&call.split))?;
        if bytes > CPF_ATTN_PART_CAP {
            return Err(EngError::MemoryPlan(format!(
                "attn_prefill: part cap: paged partials need {bytes} bytes, above {CPF_ATTN_PART_CAP}"
            )));
        }
        let need = needs(&call)?;
        check_fit(&call, &need)?;
        check_apart(&call, &need)?;
        let table_bytes = paged
            .max_blocks
            .checked_mul(4)
            .ok_or_else(|| rule("paged", "block_table byte length overflows"))?;
        require_fit("block_table", &paged.block_table, table_bytes, 4)?;
        let bt_claim = Claim::of("block_table", &paged.block_table, table_bytes);
        require_apart(&bt_claim, &Claim::of("out", &call.out, need.out))?;
        require_apart(&bt_claim, &Claim::of("part", &call.part, need.part))?;
        if let Some(status) = &call.status {
            require_apart(&bt_claim, &Claim::of("status", status, 4))?;
        }
        check_kv_views(self, &call, &need)?;
        if call.shape.head_dim == 128 {
            let views = call
                .kv_views
                .as_ref()
                .ok_or_else(|| rule("kv_views", "paged prefill requires Q8 affine KV views"))?;
            let (group, fast_signed_f16) = check_d128_paged(&call, views)?;
            self.check_d128_paged_device(group, fast_signed_f16)?;
        }
        if call.shape.head_dim == CPF_ATTN_WIDE_HEAD_DIM {
            self.check_wide_device()?;
        }
        ints.max_splits = to_int("max_splits", call.split.max_splits)?;
        ints.min_keys = to_int("min_keys", call.split.min_keys)?;
        ints.window = 0;
        ints.ring = 0;
        let max_blocks = to_int("max_blocks", paged.max_blocks)?;
        let (q, k_cache, v_cache, part, out, block_table) = (
            self.raw_range(&call.q)?,
            self.raw_range(&call.k_cache)?,
            self.raw_range(&call.v_cache)?,
            self.raw_range(&call.part)?,
            self.raw_range(&call.out)?,
            self.raw_range(&paged.block_table)?,
        );
        let proj = call.proj.as_ref().map(|r| self.raw_range(r)).transpose()?;
        let status = call
            .status
            .as_ref()
            .map(|r| self.raw_range(r))
            .transpose()?;
        let sinks = call.sinks.as_ref().map(|r| self.raw_range(r)).transpose()?;
        let kv_views = match call.kv_views.as_ref() {
            Some([k, v]) => Some([raw_kv(self, k)?, raw_kv(self, v)?]),
            None => None,
        };
        let scale = call.scale;
        self.launch_on(stream, move |raw| {
            attn_prefill_paged_launch(
                raw,
                AttnPrefillRaw {
                    q,
                    proj,
                    k_cache,
                    v_cache,
                    kv_views,
                    part,
                    out,
                    status,
                    sinks,
                    ints,
                    scale,
                },
                AttnBlockTableRaw {
                    block_table,
                    max_blocks,
                    block_tokens: BLOCK_TOKENS as c_int,
                },
            )
        })
    }

    /// Explicit sink-aware decode correctness path; default resident dispatch is unchanged.
    /// Uses host p0, not the resident device kv_len. The raw per-head sink is added once.
    pub(crate) fn attn_decode_sinks_via_prefill(
        &self,
        stream: &DeviceStream,
        call: AttnPrefillCall<'_>,
    ) -> Result<(), EngError> {
        if call.shape.m != 1 || call.sinks.is_none() {
            return Err(rule("decode sinks", "requires m=1 and raw per-head sinks"));
        }
        self.attn_prefill(stream, call)
    }

    /// Queues one staged key segment into its slot; p0 remains absolute.
    /// All slots, including neutral rows, must be produced before the one combine.
    pub(crate) fn attn_prefill_part(
        &self,
        stream: &DeviceStream,
        call: AttnPrefillCall<'_>,
        segment: AttnPrefillSegment,
    ) -> Result<(), EngError> {
        let launch = check_segment(&call.shape, &call.split, segment, call.storage)?;
        self.attn_prefill_enqueue(stream, call, launch)
    }

    /// Folds partial slot `src_slot` into `dst_slot` on the same stream using online-softmax
    /// scaling and resets `src_slot` to the neutral empty-split state `(-inf, 0, 0)`.
    pub(crate) fn attn_prefill_merge(
        &self,
        stream: &DeviceStream,
        call: AttnPrefillCall<'_>,
        dst_slot: usize,
        src_slot: usize,
    ) -> Result<(), EngError> {
        if dst_slot >= call.split.max_splits
            || src_slot >= call.split.max_splits
            || dst_slot == src_slot
        {
            return Err(rule(
                "segment",
                "merge slots must be distinct and within max_splits",
            ));
        }
        let launch = AttnPrefillLaunch::Merge {
            dst_slot: to_int("dst_slot", dst_slot)?,
            src_slot: to_int("src_slot", src_slot)?,
        };
        self.attn_prefill_enqueue(stream, call, launch)
    }

    /// Combines every initialized segment slot on the same stream and gates once.
    pub(crate) fn attn_prefill_combine(
        &self,
        stream: &DeviceStream,
        call: AttnPrefillCall<'_>,
    ) -> Result<(), EngError> {
        self.attn_prefill_enqueue(stream, call, AttnPrefillLaunch::Combine)
    }

    /// Same-ELF fixture path: identical admission and args, but the native entry launches the
    /// q8 part kernel with the pre-hoist per-element math so tests can compare it with the
    /// hoisted kernel byte for byte. Fixture builds only.
    #[cfg(all(test, feature = "cuda-q8-reference"))]
    pub(crate) fn attn_prefill_q8_reference(
        &self,
        stream: &DeviceStream,
        call: AttnPrefillCall<'_>,
    ) -> Result<(), EngError> {
        self.attn_prefill_enqueue(stream, call, AttnPrefillLaunch::Q8Reference)
    }

    /// Same-ELF fixture path: identical admission and args, but the native entry passes
    /// the tiled route — one of the two ways tests reach the tiled kernel (the
    /// default-ON production route entry is the other). Fixture builds only.
    #[cfg(all(test, feature = "cuda-q8-reference"))]
    pub(crate) fn attn_prefill_q8_tiled(
        &self,
        stream: &DeviceStream,
        call: AttnPrefillCall<'_>,
    ) -> Result<(), EngError> {
        self.attn_prefill_enqueue(stream, call, AttnPrefillLaunch::Q8Tiled)
    }

    /// Production route entry: the driver calls this whenever
    /// FIFI_FLINT_CUDA_Q8_TILED stays armed (default ON); the entry launches the tiled kernel or,
    /// when its predicate rejects the shape, the default old kernel and counts the
    /// fallback. Admission is identical to [`Self::attn_prefill`].
    #[allow(
        dead_code,
        reason = "the tiled int8 route has no caller since the Flint CUDA executor was removed"
    )]
    pub(crate) fn attn_prefill_q8_tiled_opt_in(
        &self,
        stream: &DeviceStream,
        call: AttnPrefillCall<'_>,
    ) -> Result<(), EngError> {
        self.attn_prefill_enqueue(
            stream,
            call,
            AttnPrefillLaunch::Q8TiledRoute { use_tiled: true },
        )
    }

    /// Test-only disabled form of the route entry: `use_tiled = false` keeps the
    /// default enqueue through the same entry, covering the route contract's OFF leg.
    #[cfg(all(test, feature = "cuda-q8-reference"))]
    pub(crate) fn attn_prefill_q8_tiled_disabled(
        &self,
        stream: &DeviceStream,
        call: AttnPrefillCall<'_>,
    ) -> Result<(), EngError> {
        self.attn_prefill_enqueue(
            stream,
            call,
            AttnPrefillLaunch::Q8TiledRoute { use_tiled: false },
        )
    }

    /// Route-fallback count for tests (see the native counter; production fallbacks
    /// also log once per process to stderr).
    #[cfg(test)]
    #[allow(
        dead_code,
        reason = "the tiled int8 route has no caller since the Flint CUDA executor was removed"
    )]
    pub(crate) fn q8_tiled_fallback_count() -> u64 {
        crate::kernels::cuda::native::prefill::attn_prefill::Q8_TILED_FALLBACKS
            .load(std::sync::atomic::Ordering::Relaxed)
    }

    /// Route-acceptance count for tests: how many launches ran the tile kernel
    /// through the route entry (counted only after a successful enqueue).
    #[cfg(test)]
    #[allow(
        dead_code,
        reason = "the tiled int8 route has no caller since the Flint CUDA executor was removed"
    )]
    pub(crate) fn q8_tiled_route_count() -> u64 {
        crate::kernels::cuda::native::prefill::attn_prefill::Q8_TILED_ROUTES
            .load(std::sync::atomic::Ordering::Relaxed)
    }

    /// Queries whether the calling context's device can run the paged Q8 `head_dim = 128` FA2
    /// prefill kernel for GQA `group` (`2`, `4`, `8`, or `16`) and `fast_signed_f16` without
    /// launching or latching `TERMINAL`.
    pub(crate) fn attn_prefill_d128_paged_supported(
        &self,
        group: usize,
        fast_signed_f16: bool,
    ) -> Result<bool, EngError> {
        let Ok(group_i32) = i32::try_from(group) else {
            return Ok(false);
        };
        let _dispatch = self.enter()?;
        attn_prefill_d128_paged_supported(group_i32, fast_signed_f16).map_err(|status| {
            crate::kernels::cuda::diagnostic_backend_error(
                "attn_prefill paged head_dim 128 device query",
                status,
            )
        })
    }

    /// Refuses a paged `head_dim = 128` call on a device that cannot run its kernel (PTX below
    /// sm_80, insufficient shared memory, or non-zero local stack bytes) before any device write.
    fn check_d128_paged_device(&self, group: i32, fast_signed_f16: bool) -> Result<(), EngError> {
        let supported = self.attn_prefill_d128_paged_supported(group as usize, fast_signed_f16)?;
        if supported {
            Ok(())
        } else {
            Err(rule(
                "device",
                &format!(
                    "paged head_dim 128 GQA {group} (fast_signed_f16={fast_signed_f16}) needs \
                     sm_80+ PTX, opt-in shared memory, and zero local stack bytes, which this \
                     device or build does not provide"
                ),
            ))
        }
    }

    fn check_wide_device(&self) -> Result<(), EngError> {
        if self.attn_prefill_wide_supported()? {
            Ok(())
        } else {
            Err(rule(
                "device",
                &format!(
                    "head_dim {CPF_ATTN_WIDE_HEAD_DIM} needs sm_80 PTX and an 80 KB shared \
                     memory opt-in per block, which this device or build does not provide"
                ),
            ))
        }
    }

    /// Whether the device of this context can run the head_dim 512 kernel (PTX of at least
    /// sm_80 and a shared-memory opt-in of 80 KB per block): the fact a caller reads once at
    /// load to choose that path or its fallback. A failed query is an error that latches
    /// nothing.
    pub(crate) fn attn_prefill_wide_supported(&self) -> Result<bool, EngError> {
        let _dispatch = self.enter()?;
        attn_prefill_d512_supported().map_err(|status| {
            crate::kernels::cuda::diagnostic_backend_error(
                "attn_prefill head_dim 512 device query",
                status,
            )
        })
    }

    /// Whether the device of this context can run the direct Q8 head_dim 256 GQA 8 tensor-core
    /// kernel (PTX of at least sm_80 and a shared-memory opt-in of 96 KB per block).
    pub(crate) fn attn_prefill_q8_d256_supported(&self) -> Result<bool, EngError> {
        let _dispatch = self.enter()?;
        attn_prefill_q8_d256_supported().map_err(|status| {
            crate::kernels::cuda::diagnostic_backend_error(
                "attn_prefill Q8 head_dim 256 device query",
                status,
            )
        })
    }

    /// Whether the device of this context runs the F16 head_dim 256 kernels at a group of 4 (16
    /// query heads over 4 kv heads): the launch refuses a group of 4 where the arm is the SIMT
    /// kernel, which was validated for group 8 only.
    pub(crate) fn attn_prefill_f16_group4_supported(&self) -> Result<bool, EngError> {
        let _dispatch = self.enter()?;
        attn_prefill_f16_group4_supported().map_err(|status| {
            crate::kernels::cuda::diagnostic_backend_error(
                "attn_prefill F16 head_dim 256 group 4 device query",
                status,
            )
        })
    }

    fn attn_prefill_enqueue(
        &self,
        stream: &DeviceStream,
        call: AttnPrefillCall<'_>,
        launch: AttnPrefillLaunch,
    ) -> Result<(), EngError> {
        check_storage(call.storage, call.shape.head_dim)?;
        match (call.storage, call.kv_views.is_some()) {
            (AttnKvStorage::F16, false) | (AttnKvStorage::Q8Affine { .. }, true) => {}
            _ => {
                return Err(rule(
                    "kv_views",
                    "F16 requires no views; Q8 requires both views",
                ));
            }
        }
        self.ensure_usable()?;
        #[cfg(all(test, feature = "cuda-q8-reference"))]
        let full = matches!(
            launch,
            AttnPrefillLaunch::Full
                | AttnPrefillLaunch::Q8Reference
                | AttnPrefillLaunch::Q8Tiled
                | AttnPrefillLaunch::Q8TiledRoute { .. }
                | AttnPrefillLaunch::D128G16Mode(_)
        );
        #[cfg(not(all(test, feature = "cuda-q8-reference")))]
        let full = matches!(
            launch,
            AttnPrefillLaunch::Full | AttnPrefillLaunch::Q8TiledRoute { .. }
        );
        #[cfg(all(test, not(feature = "cuda-q8-reference")))]
        let full = full || matches!(launch, AttnPrefillLaunch::D128G16Mode(_));
        let mut ints = if full {
            check_full_shape(&call.shape, call.q_tile, &call.span, call.storage)?
        } else {
            if call.span.window != 0 || call.span.ring != 0 {
                return Err(rule("segment", "staging requires zero window and ring"));
            }
            check_segment_shape(&call.shape, call.q_tile, &call.split, call.storage)?
        };
        ints.ld = if call.proj.is_some() { ints.ld } else { 0 };
        // The native launch refuses group 4 at 256 where the arm is the SIMT kernel, which was
        // validated for group 8 only. A native rejection latches the backend, so the call is
        // refused here as a rule, before any launch.
        if matches!(call.storage, AttnKvStorage::F16)
            && call.shape.head_dim == HEAD_DIM
            && call.shape.n_head == 4 * call.shape.n_kv_head
            && !self.attn_prefill_f16_group4_supported()?
        {
            return Err(rule(
                "group",
                "4 query heads per kv head at head_dim 256 on F16 planes needs the dsplit kernel \
                 (sm_80 PTX or newer); this device's arm is the SIMT kernel",
            ));
        }
        check_span_split(&call)?;
        if full && call.shape.head_dim == CPF_ATTN_WIDE_HEAD_DIM && !wide_split_check_skipped() {
            check_wide_split(&call)?;
        }
        let bytes = cpf_attn_part_bytes(geometry(&call.shape), plan_of(&call.split))?;
        if bytes > CPF_ATTN_PART_CAP {
            return Err(EngError::MemoryPlan(format!(
                "attn_prefill: part cap: the partials of a chunk of {} rows over {} kv heads \
                 at {} splits need {bytes} bytes, above the {CPF_ATTN_PART_CAP} byte budget; \
                 shrink the chunk",
                call.shape.m, call.shape.n_kv_head, call.split.max_splits
            )));
        }
        let need = needs(&call)?;
        check_fit(&call, &need)?;
        check_apart(&call, &need)?;
        check_kv_views(self, &call, &need)?;
        if call.shape.head_dim == CPF_ATTN_WIDE_HEAD_DIM {
            self.check_wide_device()?;
        }
        ints.max_splits = to_int("max_splits", call.split.max_splits)?;
        ints.min_keys = to_int("min_keys", call.split.min_keys)?;
        ints.window = i64_int("window", call.span.window)?;
        ints.ring = i64_int("ring", call.span.ring)?;
        let AttnPrefillCall {
            q,
            proj,
            k_cache,
            v_cache,
            part,
            out,
            status,
            sinks,
            scale,
            ..
        } = &call;
        let (q, k_cache, v_cache, part, out) = (
            self.raw_range(q)?,
            self.raw_range(k_cache)?,
            self.raw_range(v_cache)?,
            self.raw_range(part)?,
            self.raw_range(out)?,
        );
        let proj = proj.as_ref().map(|r| self.raw_range(r)).transpose()?;
        let status = status.as_ref().map(|r| self.raw_range(r)).transpose()?;
        let sinks = sinks.as_ref().map(|r| self.raw_range(r)).transpose()?;
        let kv_views = match call.kv_views.as_ref() {
            Some([k, v]) => Some([raw_kv(self, k)?, raw_kv(self, v)?]),
            None => None,
        };
        let scale = *scale;
        self.launch_on(stream, move |raw| {
            attn_prefill_launch(
                raw,
                AttnPrefillRaw {
                    q,
                    proj,
                    k_cache,
                    v_cache,
                    kv_views,
                    part,
                    out,
                    status,
                    sinks,
                    ints,
                    scale,
                },
                launch,
            )
        })
    }
}

fn i64_int(name: &str, value: i64) -> Result<c_int, EngError> {
    c_int::try_from(value).map_err(|_| rule("exceeds i32", &format!("{name} is {value}")))
}

mod wide;
pub(crate) use wide::{WideAttention, WideBlockTable, WideCall, WideGeometry, WideLoad};

#[cfg(all(test, feature = "native-cuda"))]
mod tests;

#[cfg(test)]
#[path = "attn_prefill/view_tests.rs"]
mod view_tests;

#[cfg(test)]
#[path = "attn_prefill/affine_view_tests.rs"]
mod affine_view_tests;

#[cfg(test)]
#[path = "attn_prefill/storage_tests.rs"]
mod storage_tests;

#[cfg(all(test, feature = "native-cuda"))]
#[path = "attn_prefill/kv_view_tests.rs"]
mod kv_view_tests;

#[cfg(all(test, feature = "native-cuda"))]
#[path = "attn_prefill/wide_paged_tests.rs"]
mod wide_paged_tests;
