//! The gated full-attention mixer of a visit.
//!
//! Three projections write the query with its gate, the key, and the value of every row into one
//! strided row. The prep norms every head, turns the rotary positions, and appends the keys
//! and values to the layer's cache. The attention reads the cache and applies the gate. An output
//! projection returns to the hidden width. One row reads its position from the step's device words,
//! so its launches match across tokens. A chunk takes the position of its first row as a launch
//! argument. An indexer-scored visit is [`Scoring::Sparse`]: one of these reads over the positions
//! its indexer selects. The walks refuse it until they run it.

pub(crate) use super::indexer::IndexerDims;
use super::layout::QsaIndexerSpec;
use super::rows::{DefaultDevice, Device, Map, Out, Rows, StepIo};
use crate::EngError;
#[cfg(feature = "native-cuda")]
use crate::kernels::cuda::resident::attn_decode::attn_part_bytes;
#[cfg(feature = "native-cuda")]
use crate::kernels::cuda::resident::attn_decode_loop::attn_loop_part_bytes;

pub(crate) mod dsa;
pub(crate) mod latent;
pub(crate) mod relative;

pub(crate) use super::recipe::Scoring;

const F32: usize = size_of::<f32>();

fn floats<D: Device>(buffer: &D::Buffer, len: usize) -> Result<D::Range<'_>, EngError> {
    D::buffer_range(buffer, 0, len * F32)
}

impl Scoring {
    /// Resolves every tensor the scoring names, so a missing one stops a load and not a step.
    #[cfg(feature = "native-cuda")]
    pub(crate) fn check(&self, map: &Map<'_>, dims: Option<Dims>) -> Result<(), EngError> {
        match (self, dims) {
            (Self::Rotary { .. }, None) => Err(EngError::BadRequest(format!(
                "{}: an attention layer needs the attention widths",
                map.family
            ))),
            (
                Self::Rotary {
                    stem,
                    gate,
                    norms,
                    sinks,
                },
                Some(dims),
            ) => resolve(map, stem, dims, gate.is_some(), *norms, sinks.as_deref()).map(|_| ()),
            // The widths differ per layer kind, so the layer resolves its tensors by name and
            // its step checks them when it runs.
            (
                Self::QkNorm {
                    stem,
                    rope_table,
                    shared_values,
                    shared_kv,
                    ..
                },
                _,
            ) => {
                for name in without_shared_kv(
                    without_value(tensors(stem, true), *shared_values),
                    *shared_kv,
                ) {
                    if name.ends_with("_norm.weight") {
                        map.raw(&name)?;
                    } else {
                        map.native(&name)?;
                    }
                }
                match rope_table {
                    Some(table) => map.raw(table).map(drop),
                    None => Ok(()),
                }
            }
            (Self::Latent(names), _) => names.check_on(map),
            (Self::Relative, _) => Ok(()),
            (Self::Dsa(names), _) => names.check_on(map),
            (Self::Sparse { attend, indexer }, dims) => {
                Self::check_sparse_inner(attend)?;
                Self::check_sparse_device::<DefaultDevice>(map.family)?;
                #[cfg(any(
                    feature = "native-cuda",
                    all(feature = "native-metal", target_os = "macos", target_arch = "aarch64")
                ))]
                if let Some(dims) = dims {
                    let idx = IndexerDims::of(&indexer.geometry, dims)?;
                    sparse_geometry_ok(dims, idx, None)?;
                    // The indexer's own projections and norms are the next first-token failure
                    // after the fused query row: resolve them here too.
                    resolve_indexer_on::<DefaultDevice>(map, indexer, idx)?;
                    // The kernels read each head's gate out of a query row of
                    // `2 * heads * head_dim` values; refusing a checkpoint that lacks it here
                    // stops the load rather than the first token.
                    if let Self::Rotary {
                        stem,
                        gate,
                        norms,
                        sinks,
                    } = attend.as_ref()
                    {
                        let resolved = resolve_on::<DefaultDevice>(
                            map,
                            stem,
                            dims,
                            gate.is_some(),
                            *norms,
                            sinks.as_deref(),
                        )?;
                        sparse_query_rows_ok(
                            DefaultDevice::weight_rows(resolved.q),
                            dims.heads,
                            dims.head_dim,
                            map.family,
                        )?;
                    }
                }
                attend.check(map, dims)?;
                check_indexer_on(map, indexer)
            }
        }
    }

    /// Resolves every tensor the scoring names against a non-CUDA weight map.
    #[cfg(not(feature = "native-cuda"))]
    pub(crate) fn check_on<D: Device>(
        &self,
        map: &Map<'_, D>,
        dims: Option<Dims>,
    ) -> Result<(), EngError> {
        match (self, dims) {
            (
                Self::Rotary {
                    stem,
                    gate,
                    norms,
                    sinks,
                },
                Some(dims),
            ) => resolve_on(map, stem, dims, gate.is_some(), *norms, sinks.as_deref()).map(|_| ()),
            (Self::Rotary { .. }, None) => Err(EngError::BadRequest(format!(
                "{}: an attention layer needs the attention widths",
                map.family
            ))),
            (Self::Latent(names), _) => names.check_on(map),
            (Self::Relative, _) => Ok(()),
            (Self::Dsa(names), _) => names.check_on(map),
            (Self::Sparse { attend, indexer }, dims) => {
                Self::check_sparse_inner(attend)?;
                Self::check_sparse_device::<D>(map.family)?;
                // No geometry or query-width check here: both are the CUDA kernels' bounds and
                // this arm runs only where those kernels are not compiled.
                attend.check_on(map, dims)?;
                check_indexer_on(map, indexer)
            }
        }
    }

    /// A device without the sparse read refuses an indexer-scored visit at the load. The load
    /// checks the CUDA geometry (the kernels' bounds over the model's widths) beside it.
    fn check_sparse_device<D: Device>(family: &'static str) -> Result<(), EngError> {
        if D::SPARSE_ATTEND {
            return Ok(());
        }
        Err(EngError::BadRequest(format!(
            "{family}: an indexer-scored attention does not run on this device"
        )))
    }

    /// An indexer scores a visit over the rotary read only. The load refuses any other read under
    /// it before any allocation. `gate: None` is the normal case: the loader merges a separate gate
    /// tensor into the query projection, so the read stays gated either way. The kernels need the
    /// double-width query row, checked by [`sparse_query_rows_ok`].
    fn check_sparse_inner(attend: &Self) -> Result<(), EngError> {
        if matches!(attend, Self::Rotary { .. }) {
            return Ok(());
        }
        Err(EngError::BadRequest(
            "an indexer-scored visit scores the rotary gated attention only".into(),
        ))
    }
}

/// Resolves the tensors an indexer names: its norms raw, its projections native.
fn check_indexer_on<D: Device>(
    map: &Map<'_, D>,
    indexer: &super::indexer::Indexer,
) -> Result<(), EngError> {
    for name in indexer.tensors() {
        if name.ends_with("_norm.weight") {
            map.raw(&name)?;
        } else {
            map.native(&name)?;
        }
    }
    Ok(())
}

/// The refusal of an indexer-scored visit by a walk or a backend that cannot run it. The visit
/// never falls through to dense attention: a dense result differs from the model's.
#[cfg_attr(
    feature = "native-cuda",
    allow(
        dead_code,
        reason = "called by non-CUDA recipe walk when sparse attention is unsupported"
    )
)]
pub(crate) fn sparse_unrun(visit: usize) -> EngError {
    EngError::BadRequest(format!(
        "visit {visit} mixes by an indexer-scored attention, which this path does not run"
    ))
}

/// The weights of one layer's indexer: its query and raw-key projections and its two head
/// norms.
pub(crate) struct IndexerAttend<'a, D: Device = DefaultDevice> {
    pub(crate) query: &'a D::Weight,
    pub(crate) key: &'a D::Weight,
    pub(crate) q_norm: D::Range<'a>,
    pub(crate) k_norm: D::Range<'a>,
}

/// The rows an indexer's two projections must have: `heads * head_dim` for the query projection
/// and `head_dim` for the key projection. The query projection rows carry every indexer head. The
/// key projection pools one key head. This check is pure. Thus a load refuses a checkpoint with
/// mismatched indexer tensors before any weight reaches the device. Unit tests also run this pure
/// rule on the host.
pub(crate) fn indexer_rows_ok(
    family: &str,
    q_rows: usize,
    k_rows: usize,
    dims: IndexerDims,
) -> Result<(), EngError> {
    let (q_width, k_width) = (
        dims.heads as usize * dims.head_dim as usize,
        dims.head_dim as usize,
    );
    if q_rows != q_width || k_rows != k_width {
        return Err(EngError::Checkpoint(format!(
            "{family}: the indexer projections have {q_rows} and {k_rows} rows, not {q_width} \
             and {k_width}"
        )));
    }
    Ok(())
}

/// Resolves the indexer's weights over the tensors of `map`, checking the projections' rows
/// against its heads and its norm widths.
pub(crate) fn resolve_indexer_on<'a, D: Device>(
    map: &Map<'a, D>,
    indexer: &super::indexer::Indexer,
    dims: IndexerDims,
) -> Result<IndexerAttend<'a, D>, EngError> {
    let (query, key) = (
        map.native(&indexer.names.query)?,
        map.native(&indexer.names.key)?,
    );
    indexer_rows_ok(map.family, D::weight_rows(query), D::weight_rows(key), dims)?;
    let width = dims.head_dim as usize * F32;
    Ok(IndexerAttend {
        query,
        key,
        q_norm: D::range_slice(map.raw(&indexer.names.q_norm)?, 0, width)?,
        k_norm: D::range_slice(map.raw(&indexer.names.k_norm)?, 0, width)?,
    })
}

/// Whether the device reads an indexer-scored visit of this geometry: the attention widths, cache
/// rows, and indexer dims against kernel limits. The refusal names every limit the geometry breaks,
/// so a load stops before any allocation. `cache_rows: None` means the cache is not admitted yet. A
/// caller that passes `Some(rows)` (the walk and the opens with a cache capacity) gets the
/// cache-dependent bounds too. The function refuses `Some(0)`.
#[cfg(any(
    feature = "native-cuda",
    all(feature = "native-metal", target_os = "macos", target_arch = "aarch64")
))]
pub(crate) fn sparse_geometry_ok(
    dims: Dims,
    indexer: IndexerDims,
    cache_rows: Option<usize>,
) -> Result<(), EngError> {
    #[cfg(feature = "native-cuda")]
    use crate::kernels::cuda::resident::qsa_attn::{
        QSA_ATTN_HEAD, QSA_ATTN_MAX_BUDGET, QSA_ATTN_MAX_GROUP, QSA_ATTN_MAX_KV_HEADS,
        QSA_ATTN_MAX_RATIO, QSA_ATTN_MAX_ROWS,
    };
    #[cfg(feature = "native-cuda")]
    use crate::kernels::cuda::resident::qsa_index::{
        QSA_MAX_CAP_BLOCKS, QSA_MAX_DIM, QSA_MAX_HEADS, QSA_MAX_QUERY_FLOATS, QSA_MAX_RATIO,
    };
    #[cfg(all(
        not(feature = "native-cuda"),
        feature = "native-metal",
        target_os = "macos",
        target_arch = "aarch64"
    ))]
    use crate::kernels::metal::resident::qsa_attn::{
        MAX_BUDGET as QSA_ATTN_MAX_BUDGET, MAX_GROUP as QSA_ATTN_MAX_GROUP,
        MAX_KV_HEADS as QSA_ATTN_MAX_KV_HEADS, MAX_RATIO as QSA_ATTN_MAX_RATIO,
        MAX_ROWS as QSA_ATTN_MAX_ROWS, QSA_ATTN_HEAD,
    };
    #[cfg(all(
        not(feature = "native-cuda"),
        feature = "native-metal",
        target_os = "macos",
        target_arch = "aarch64"
    ))]
    use crate::kernels::metal::resident::qsa_index::{
        MAX_CAP_BLOCKS as QSA_MAX_CAP_BLOCKS, MAX_DIM as QSA_MAX_DIM, MAX_HEADS as QSA_MAX_HEADS,
        MAX_QUERY_FLOATS as QSA_MAX_QUERY_FLOATS, MAX_RATIO as QSA_MAX_RATIO,
    };

    let (heads, dim, ratio) = (
        indexer.heads as usize,
        indexer.head_dim as usize,
        indexer.ratio as usize,
    );
    let mut broken = Vec::new();
    if dims.head_dim != QSA_ATTN_HEAD {
        broken.push(format!(
            "an attention head of {QSA_ATTN_HEAD} values (not {})",
            dims.head_dim
        ));
    }
    if !(1..=QSA_ATTN_MAX_KV_HEADS).contains(&dims.kv_heads) {
        broken.push(format!(
            "1 to {QSA_ATTN_MAX_KV_HEADS} kv heads (not {})",
            dims.kv_heads
        ));
    }
    if dims.kv_heads == 0 || dims.heads.div_ceil(dims.kv_heads) > QSA_ATTN_MAX_GROUP {
        broken.push(format!(
            "at most {QSA_ATTN_MAX_GROUP} query heads a kv head (not {} over {})",
            dims.heads, dims.kv_heads
        ));
    }
    if dims.heads < dims.kv_heads || !dims.heads.is_multiple_of(dims.kv_heads.max(1)) {
        broken.push(format!(
            "a query head count that is a multiple of the kv heads (not {} over {})",
            dims.heads, dims.kv_heads
        ));
    }
    if !(1..=QSA_MAX_HEADS).contains(&heads) {
        broken.push(format!("1 to {QSA_MAX_HEADS} indexer heads (not {heads})"));
    }
    if !dim.is_multiple_of(32) || !(32..=QSA_MAX_DIM).contains(&dim) {
        broken.push(format!(
            "an indexer head that is a multiple of 32 from 32 to {QSA_MAX_DIM} (not {dim})"
        ));
    }
    if heads * dim > QSA_MAX_QUERY_FLOATS {
        broken.push(format!(
            "at most {QSA_MAX_QUERY_FLOATS} indexer query values (not {})",
            heads * dim
        ));
    }
    if !indexer.rotary_dim.is_multiple_of(2) || indexer.rotary_dim > indexer.head_dim {
        broken.push(format!(
            "an even indexer rotary width at most the head (not {} of {dim})",
            indexer.rotary_dim
        ));
    }
    let max_ratio = QSA_MAX_RATIO.min(QSA_ATTN_MAX_RATIO);
    // Ratio 1 has no raw ring (`QsaIndexerSpec::raw_ring_bytes` is 0) and `qsa_index` requires
    // one, so the geometry is refused here rather than failing in the walk.
    if !(2..=max_ratio).contains(&ratio) {
        broken.push(format!("a block ratio of 2 to {max_ratio} (not {ratio})"));
    }
    if let Some(rows) = cache_rows {
        let cap_blocks = rows.div_ceil(ratio.max(1));
        if rows > QSA_ATTN_MAX_ROWS || cap_blocks > QSA_MAX_CAP_BLOCKS {
            broken.push(format!(
                "a cache of at most 2^30 - 1 rows and 2^24 blocks (not {rows} rows, {cap_blocks} blocks)"
            ));
        }
        if rows < ratio {
            // A cache shorter than one block has nothing to select: `cap_blocks` would be 0.
            broken.push(format!(
                "a cache of at least one block of {ratio} rows (not {rows})"
            ));
        }
    }
    let budget_blocks = indexer.budget as usize / ratio.max(1);
    if budget_blocks > QSA_ATTN_MAX_BUDGET {
        broken.push(format!(
            "a budget of at most 2^24 blocks (not {budget_blocks})"
        ));
    }
    if broken.is_empty() {
        return Ok(());
    }
    Err(EngError::BadRequest(format!(
        "an indexer-scored visit on this device needs {}",
        broken.join("; ")
    )))
}

/// A sparse visit reads the gate half of every head's query row (`h * 2 * head_dim + head_dim` in
/// the row, as `qsa_attn` reads it). Thus the query projection must carry `2 * heads * head_dim`
/// rows. The loader merges a separate gate tensor into it.
pub(crate) fn sparse_query_rows_ok(
    q_rows: usize,
    heads: usize,
    head_dim: usize,
    family: &str,
) -> Result<(), EngError> {
    if q_rows == 2 * heads * head_dim {
        return Ok(());
    }
    Err(EngError::Checkpoint(format!(
        "{family}: an indexer-scored visit reads queries fused with their gate: the query weight\
         has {q_rows} rows, not the {} of {heads} heads",
        2 * heads * head_dim
    )))
}

/// The indexer state of one sparse visit in the step's state. It holds the pooled keys, the visits'
/// raw rings, and the offset of this visit's ring in them.
#[derive(Clone, Copy)]
pub(crate) struct IndexerCache<'a, D: Device = DefaultDevice> {
    pub(crate) spec: QsaIndexerSpec,
    /// The pooled keys, `f32 [cap_blocks][idx_dim]`.
    pub(crate) keys: &'a D::Buffer,
    /// The raw rings of the sparse visits in visit order, `f32 [ratio][idx_dim]` each.
    pub(crate) rings: &'a D::Buffer,
    /// The byte offset of this visit's ring in `rings`.
    pub(crate) ring_off: usize,
}

/// The indexer's scratch of a visit: the queries `f32 [n][heads][dim]`, the block scores
/// `f32 [n][cap_blocks]` and the chosen blocks `i32 [n][budget_blocks]`.
pub(crate) struct IndexerRows<'a, D: Device = DefaultDevice> {
    pub(crate) queries: &'a D::Buffer,
    pub(crate) scores: &'a D::Buffer,
    pub(crate) chosen: &'a D::Buffer,
}

impl<D: Device> Clone for IndexerRows<'_, D> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<D: Device> Copy for IndexerRows<'_, D> {}

/// Extra arguments for the device read of an indexer-scored visit beyond the rotary read's
/// arguments. They are the visit's indexer state, the blocks kept by one token's selection, the
/// indexer's two head norms, and three scratch ranges for `n` rows.
pub(crate) struct IndexerRead<'a, D: Device = DefaultDevice> {
    pub(crate) cache: IndexerCache<'a, D>,
    /// The blocks one token's selection keeps: the budget, at most the cache's blocks.
    pub(crate) budget_blocks: usize,
    pub(crate) q_norm: D::Range<'a>,
    pub(crate) k_norm: D::Range<'a>,
    pub(crate) queries: D::Range<'a>,
    pub(crate) scores: D::Range<'a>,
    pub(crate) chosen: D::Range<'a>,
}

/// The weights and the widths of one attention layer.
pub(crate) struct Attend<'a, D: Device = DefaultDevice> {
    pub(crate) q: &'a D::Weight,
    pub(crate) k: &'a D::Weight,
    pub(crate) v: &'a D::Weight,
    pub(crate) o: &'a D::Weight,
    /// The per-head RMSNorm weights of the query and key heads, or `None` for a layer whose
    /// heads are not normalized.
    pub(crate) norms: Option<(D::Range<'a>, D::Range<'a>)>,
    /// Optional raw per-query-head softmax sink logits (`f32 [heads]`), unscaled.
    pub(crate) sinks: Option<D::Range<'a>>,
    pub(crate) heads: usize,
    pub(crate) kv_heads: usize,
    pub(crate) head_dim: usize,
    pub(crate) scale: f32,
    pub(crate) eps: f32,
    /// The rotary positions: the turned dimensions, the base and the inverse frequencies.
    pub(crate) rot_dims: usize,
    pub(crate) freq_base: f32,
    /// The most key splits of a one-row step.
    pub(crate) row_splits: usize,
}

impl<D: Device> Clone for Attend<'_, D> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<D: Device> Copy for Attend<'_, D> {}

/// The widths of an attention layer and its rotary positions.
#[derive(Clone, Copy)]
pub(crate) struct Dims {
    pub(crate) heads: usize,
    pub(crate) kv_heads: usize,
    pub(crate) head_dim: usize,
    pub(crate) scale: f32,
    pub(crate) eps: f32,
    pub(crate) rot_dims: usize,
    pub(crate) freq_base: f32,
    pub(crate) row_splits: usize,
}

/// The most rows a visit takes on the attention that reads its position from the step's device
/// words. It is the row count that either kernel scores in one launch.
#[cfg(feature = "native-cuda")]
pub(crate) const ROW_ATTENTION_ROWS: usize = {
    let (group, looped) = (
        crate::kernels::cuda::resident::attn_decode::MAX_TOKENS,
        crate::kernels::cuda::resident::attn_decode_loop::MAX_TOKENS,
    );
    if group < looped { group } else { looped }
};

/// The most rows a visit takes on the Metal attention that reads its position from device words.
#[cfg(all(
    not(feature = "native-cuda"),
    feature = "native-metal",
    target_os = "macos",
    target_arch = "aarch64"
))]
pub(crate) const ROW_ATTENTION_ROWS: usize = crate::kernels::metal::ATTN_PREP_MAX_TOKENS;

/// The most rows a visit takes on the standalone Vulkan attention path.
#[cfg(all(
    not(feature = "native-cuda"),
    not(all(feature = "native-metal", target_os = "macos", target_arch = "aarch64")),
    feature = "native-vulkan"
))]
pub(crate) const ROW_ATTENTION_ROWS: usize = 64;

/// Byte size of a split-KV decode partial buffer storing `(2 + head_dim)` f32 values per
/// `(row, head, split)`.
#[cfg_attr(
    not(any(test, feature = "native-cuda")),
    allow(
        dead_code,
        reason = "shared split-KV partial sizing used by CUDA attention"
    )
)]
pub(crate) fn split_partial_bytes(
    rows: usize,
    max_heads: usize,
    max_splits: usize,
    head_dim: usize,
) -> Result<usize, EngError> {
    rows.checked_mul(max_heads)
        .and_then(|v| v.checked_mul(max_splits))
        .and_then(|v| v.checked_mul(2usize.checked_add(head_dim)?))
        .and_then(|v| v.checked_mul(size_of::<f32>()))
        .ok_or_else(|| EngError::BadRequest("attention split partial buffer overflows".to_owned()))
}

/// Returns whether split-KV decode attention should run for `n` rows from `pos0`.
#[cfg_attr(
    not(any(test, feature = "native-cuda")),
    allow(
        dead_code,
        reason = "shared split-KV activation guard used by CUDA attention"
    )
)]
pub(crate) fn split_active(
    exact: bool,
    split_on: bool,
    has_part: bool,
    pos0: usize,
    n: usize,
    min_keys: usize,
) -> bool {
    !exact && split_on && has_part && pos0.saturating_add(n) > min_keys
}

impl Dims {
    /// The bytes of partial rows `n` rows take on the attention that reads its position from
    /// the step's device words.
    pub(crate) fn row_part_bytes(&self, n: usize) -> Result<usize, EngError> {
        #[cfg(feature = "native-cuda")]
        {
            // The group divides by `kv_heads`. Zero KV heads, fewer query heads than KV heads,
            // or a query head count that is not a multiple of the KV heads is a malformed layer:
            // `sparse_geometry_ok` refuses all three with this wording.
            if self.kv_heads == 0
                || self.heads < self.kv_heads
                || !self.heads.is_multiple_of(self.kv_heads)
            {
                return Err(EngError::BadRequest(format!(
                    "a query head count that is a multiple of the kv heads (not {} over {})",
                    self.heads, self.kv_heads
                )));
            }
            match self.heads / self.kv_heads {
                4 if self.head_dim == 256 => {
                    attn_loop_part_bytes(n, self.kv_heads, self.row_splits)
                }
                group => attn_part_bytes(n, self.kv_heads, self.head_dim, self.row_splits, group),
            }
        }
        #[cfg(all(
            not(feature = "native-cuda"),
            feature = "native-metal",
            target_os = "macos",
            target_arch = "aarch64"
        ))]
        {
            let _ = n;
            crate::kernels::metal::attn_decode_part_bytes(
                1,
                self.heads,
                self.head_dim,
                self.row_splits.max(1),
            )
        }
        #[cfg(not(any(
            feature = "native-cuda",
            all(feature = "native-metal", target_os = "macos", target_arch = "aarch64")
        )))]
        {
            Ok(n.max(1) * F32)
        }
    }
}

/// The tensors of the attention layer of block `stem`, by name: the four projections, and the
/// two per-head norms of a layer whose heads are normalized (`norms`).
pub(crate) fn tensors(stem: &str, norms: bool) -> impl Iterator<Item = String> + '_ {
    [
        "attn_q",
        "attn_k",
        "attn_v",
        "attn_output",
        "attn_q_norm",
        "attn_k_norm",
    ]
    .into_iter()
    .filter(move |name| norms || !name.ends_with("_norm"))
    .map(move |name| format!("{stem}.{name}.weight"))
}

/// Dense 2D projection tensors of the rotary attention layer of block `stem`.
#[cfg(any(test, feature = "native-cuda"))]
pub(crate) fn dense_tensors(stem: &str) -> impl Iterator<Item = String> + '_ {
    ["attn_q", "attn_k", "attn_v", "attn_output"]
        .into_iter()
        .map(move |name| format!("{stem}.{name}.weight"))
}

/// `names` without the value projection, for a layer that reads its values off the key
/// projection (`shared_values`).
pub(crate) fn without_value<'a>(
    names: impl Iterator<Item = String> + 'a,
    shared_values: bool,
) -> impl Iterator<Item = String> + 'a {
    names.filter(move |name| !(shared_values && name.ends_with(".attn_v.weight")))
}

/// `names` without the key/value projections or key norm, for a layer that attends into an
/// earlier layer's physical KV plane (`shared_kv`).
pub(crate) fn without_shared_kv<'a>(
    names: impl Iterator<Item = String> + 'a,
    shared_kv: bool,
) -> impl Iterator<Item = String> + 'a {
    names.filter(move |name| {
        !(shared_kv
            && (name.ends_with(".attn_k.weight")
                || name.ends_with(".attn_k_norm.weight")
                || name.ends_with(".attn_v.weight")))
    })
}

/// The layer of block `stem` over the tensors of `map` on [`DefaultDevice`], under the names a
/// GGUF gives them.
pub(crate) fn resolve<'a>(
    map: &Map<'a, DefaultDevice>,
    stem: &str,
    dims: Dims,
    gated: bool,
    norms: bool,
    sinks: Option<&str>,
) -> Result<Attend<'a, DefaultDevice>, EngError> {
    resolve_on::<DefaultDevice>(map, stem, dims, gated, norms, sinks)
}

/// The layer of block `stem` over the tensors of `map` on device `D`, under the names a GGUF gives
/// them. `gated` says the query arrives fused with its gate, as the loader makes it for a
/// checkpoint that keeps the gate apart. `norms` says the layer normalizes its query and key heads
/// with learned weights. Without them, the prep turns the heads as they are. `sinks` names optional
/// raw per-query-head attention sink logits.
pub(crate) fn resolve_on<'a, D: Device>(
    map: &Map<'a, D>,
    stem: &str,
    dims: Dims,
    gated: bool,
    norms: bool,
    sinks: Option<&str>,
) -> Result<Attend<'a, D>, EngError> {
    let native = |name: &str| map.native(&format!("{stem}.{name}.weight"));
    let raw = |name: &str| map.raw(&format!("{stem}.{name}.weight"));
    // An unmerged query would feed the gate half of every head's row from the wrong weights.
    let q = native("attn_q")?;
    if gated && D::weight_rows(q) != 2 * dims.heads * dims.head_dim {
        return Err(EngError::Checkpoint(format!(
            "{stem}: the query weight has {} rows, not the {} of {} heads fused with their gate",
            D::weight_rows(q),
            2 * dims.heads * dims.head_dim,
            dims.heads
        )));
    }
    let sinks = sinks.map(|name| map.raw(name)).transpose()?;
    Ok(Attend {
        q: native("attn_q")?,
        k: native("attn_k")?,
        v: native("attn_v")?,
        o: native("attn_output")?,
        norms: if norms {
            Some((raw("attn_q_norm")?, raw("attn_k_norm")?))
        } else {
            None
        },
        sinks,
        heads: dims.heads,
        kv_heads: dims.kv_heads,
        head_dim: dims.head_dim,
        scale: dims.scale,
        eps: dims.eps,
        rot_dims: dims.rot_dims,
        freq_base: dims.freq_base,
        row_splits: dims.row_splits,
    })
}

impl<'a, D: Device> Attend<'a, D> {
    /// The quantized projections of the layer, the output last.
    #[cfg(test)]
    pub(crate) fn projections(&self) -> [&'a D::Weight; 4] {
        [self.q, self.k, self.v, self.o]
    }

    fn dims(&self) -> Dims {
        Dims {
            heads: self.heads,
            kv_heads: self.kv_heads,
            head_dim: self.head_dim,
            scale: self.scale,
            eps: self.eps,
            rot_dims: self.rot_dims,
            freq_base: self.freq_base,
            row_splits: self.row_splits,
        }
    }
}

/// Re-export of the single authoritative [`crate::family::kv_format::KV_HADAMARD_VAR`] definition.
pub(crate) use crate::family::kv_format::KV_HADAMARD_VAR;

/// Reads [`KV_HADAMARD_VAR`] through the shared reader. The value is a parameter, so a value that
/// is not Unicode has a test.
#[cfg_attr(
    not(feature = "native-cuda"),
    allow(dead_code, reason = "called by CUDA LoopStep::open_model_with_config")
)]
fn kv_hadamard_from_env(
    value: Result<String, std::env::VarError>,
) -> Result<Option<String>, EngError> {
    crate::env_switch::read_env_opt(KV_HADAMARD_VAR, value).map_err(EngError::BadRequest)
}

/// The automatic step KV transform for an unset or `auto` [`KV_HADAMARD_VAR`] on shared [`LoopStep`].
/// The arguments describe the device and the geometry: hardware class, KV storage, attention kind,
/// dormant recall, head counts and `head_dim`.
/// The answer is `NONE` on every device, until a receipt qualifies the Hadamard form for automatic use.
pub(crate) fn step_kv_transform_qualified_default(
    _discrete_ampere_or_newer: bool,
    _q8_kv: bool,
    _heads: usize,
    _kv_heads: usize,
    _head_dim: usize,
    _has_indexer: bool,
    _dormant_on: bool,
) -> crate::family::kv_format::KvTransformMeta {
    use crate::family::kv_format::KvTransformMeta;

    // No receipt qualifies Hadamard INT8 (`FWHT_Q8_D256`) for automatic promotion. The SM86
    // full-holdout evidence of 2026-12-13 qualifies plain `Int8G32` with `tx=none` only and
    // records an induction-head regression for the Hadamard form, so the automatic answer is
    // `NONE` until a receipt covers it. An explicit `FIFI_KV_HADAMARD` keeps its precedence and
    // its own geometry, mode and fused-arithmetic guards.
    KvTransformMeta::NONE
}

/// Refuses a transform with a Hadamard basis on a step whose attention projections carry no gate.
/// The kernels read the gate half of every head's row from the fused query weight. An ungated step
/// meets this refusal at model open instead of at its first attention step.
fn require_gated_projections(
    tx: crate::family::kv_format::KvTransformMeta,
    has_gate: bool,
) -> Result<(), EngError> {
    if has_gate || !tx.uses_hadamard() {
        return Ok(());
    }
    Err(EngError::BadRequest(format!(
        "{KV_HADAMARD_VAR}={} requires gated attention projections on shared LoopStep",
        tx.tag()
    )))
}

/// Admits an already-parsed [`KvTransformMeta`] against the resolved step geometry and modes,
/// failing closed on any unsupported case.
#[allow(
    clippy::too_many_arguments,
    reason = "explicit scalar geometry and feature admission guard"
)]
pub(crate) fn admit_step_kv_transform(
    tx: crate::family::kv_format::KvTransformMeta,
    q8_kv: bool,
    heads: usize,
    kv_heads: usize,
    head_dim: usize,
    has_indexer: bool,
    dormant_on: bool,
    has_gate: bool,
) -> Result<crate::family::kv_format::KvTransformMeta, EngError> {
    use crate::family::kv_format::KvFormat;

    if tx.is_none() {
        return Ok(tx);
    }
    let fmt = if q8_kv {
        KvFormat::Int8 {
            group: 32,
            scale_bytes: 2,
        }
    } else {
        KvFormat::F16
    };
    tx.validate_for_formats(fmt, Some(fmt), head_dim as u64)?;
    if !q8_kv {
        return Err(EngError::BadRequest(format!(
            "{KV_HADAMARD_VAR}={} requires Int8G32 KV cache (got F16)",
            tx.tag()
        )));
    }
    if !tx.uses_fused_kv8() {
        return Err(EngError::BadRequest(format!(
            "{KV_HADAMARD_VAR}={} is not supported on shared LoopStep (requires fused native Int8 Hadamard such as q8_dh256)",
            tx.tag()
        )));
    }
    if has_indexer {
        return Err(EngError::BadRequest(format!(
            "{KV_HADAMARD_VAR}={} does not support sparse indexer-scored attention visits",
            tx.tag()
        )));
    }
    if !step_kv_transform_geometry_ok(heads, kv_heads, head_dim) {
        return Err(EngError::BadRequest(format!(
            "{KV_HADAMARD_VAR}={} requires GQA group 4 or 8 and head_dim 256 (got heads={heads}, kv_heads={kv_heads}, head_dim={head_dim})",
            tx.tag()
        )));
    }
    if dormant_on {
        return Err(EngError::BadRequest(format!(
            "{KV_HADAMARD_VAR}={} cannot be combined with dormant KV recall on shared LoopStep",
            tx.tag()
        )));
    }
    require_gated_projections(tx, has_gate)?;
    Ok(tx)
}

/// Resolves and admits an explicit or capability-default KV transform string on a step executor.
/// Uses `env_override.unwrap_or(qualified_default)` for unset or `auto` values. Preserves explicit
/// `0`/`off`/`false`/`none` rollback. Fails closed for an invalid explicit request or one
/// unsupported on the resolved `(q8_kv, heads, kv_heads, head_dim, has_indexer, dormant_on, has_gate)` path.
#[allow(
    clippy::too_many_arguments,
    reason = "explicit capability, geometry, and feature-interaction resolution"
)]
pub(crate) fn resolve_step_kv_transform(
    raw: Option<&str>,
    discrete_ampere_or_newer: bool,
    q8_kv: bool,
    heads: usize,
    kv_heads: usize,
    head_dim: usize,
    has_indexer: bool,
    dormant_on: bool,
    has_gate: bool,
) -> Result<crate::family::kv_format::KvTransformMeta, EngError> {
    use crate::family::kv_format::KvTransformMeta;

    let default_tx = || {
        step_kv_transform_qualified_default(
            discrete_ampere_or_newer,
            q8_kv,
            heads,
            kv_heads,
            head_dim,
            has_indexer,
            dormant_on,
        )
    };
    let tx = match raw {
        None => return Ok(default_tx()),
        Some(text) => {
            let norm = text.trim().to_ascii_lowercase();
            match norm.as_str() {
                "" | "0" | "off" | "false" | "none" => return Ok(KvTransformMeta::NONE),
                "auto" => return Ok(default_tx()),
                "1" | "on" | "true" => {
                    KvTransformMeta::for_head_dim(head_dim as u64).ok_or_else(|| {
                        EngError::BadRequest(format!(
                            "{KV_HADAMARD_VAR}={text:?} requires head_dim 256 on shared LoopStep (got {head_dim})"
                        ))
                    })?
                }
                _ => KvTransformMeta::parse(text)?,
            }
        }
    };
    admit_step_kv_transform(
        tx,
        q8_kv,
        heads,
        kv_heads,
        head_dim,
        has_indexer,
        dormant_on,
        has_gate,
    )
}

/// Reads [`KV_HADAMARD_VAR`] and applies [`resolve_step_kv_transform`] against the resolved
/// hardware capability, step geometry, and feature modes.
#[allow(
    clippy::too_many_arguments,
    reason = "explicit capability, geometry, and feature-interaction resolution"
)]
#[cfg_attr(
    not(feature = "native-cuda"),
    allow(dead_code, reason = "called by CUDA LoopStep::open_model_with_config")
)]
pub(crate) fn step_kv_transform_from_env(
    discrete_ampere_or_newer: bool,
    q8_kv: bool,
    heads: usize,
    kv_heads: usize,
    head_dim: usize,
    has_indexer: bool,
    dormant_on: bool,
    has_gate: bool,
) -> Result<crate::family::kv_format::KvTransformMeta, EngError> {
    let raw = kv_hadamard_from_env(std::env::var(KV_HADAMARD_VAR))?;
    resolve_step_kv_transform(
        raw.as_deref(),
        discrete_ampere_or_newer,
        q8_kv,
        heads,
        kv_heads,
        head_dim,
        has_indexer,
        dormant_on,
        has_gate,
    )
}

/// Admits an already-parsed [`KvTransformMeta`] against an authoritative [`KvPlanePair`] and step
/// geometry/modes, failing closed on any unsupported case.
#[allow(
    clippy::too_many_arguments,
    reason = "explicit scalar geometry and feature admission guard"
)]
pub(crate) fn admit_step_kv_transform_for_pair(
    tx: crate::family::kv_format::KvTransformMeta,
    kv_pair: crate::family::kv_format::KvPlanePair,
    heads: usize,
    kv_heads: usize,
    head_dim: usize,
    has_indexer: bool,
    dormant_on: bool,
    has_gate: bool,
) -> Result<crate::family::kv_format::KvTransformMeta, EngError> {
    use crate::family::kv_format::KvStoredRepr;

    if !super::is_packed_kv_pair(kv_pair) {
        let q8_kv = kv_pair.k == super::layout::KV_INT8_G32;
        return admit_step_kv_transform(
            tx,
            q8_kv,
            heads,
            kv_heads,
            head_dim,
            has_indexer,
            dormant_on,
            has_gate,
        );
    }
    if has_indexer {
        return Err(EngError::BadRequest(format!(
            "packed KV format {} does not support sparse indexer-scored attention visits",
            kv_pair.spec_tag()
        )));
    }
    if dormant_on {
        return Err(EngError::BadRequest(format!(
            "packed KV format {} cannot be combined with dormant KV recall on shared LoopStep",
            kv_pair.spec_tag()
        )));
    }
    if !super::packed_kv_geometry_ok(heads, kv_heads, head_dim) {
        return Err(EngError::BadRequest(format!(
            "packed KV format {} requires (head_dim=256, G in {{4,8}}) or (head_dim=128, G in {{8,16}}) (got heads={heads}, kv_heads={kv_heads}, head_dim={head_dim})",
            kv_pair.spec_tag()
        )));
    }
    if tx.is_none() {
        return Ok(tx);
    }
    require_gated_projections(tx, has_gate)?;
    tx.validate_for_formats(kv_pair.k, Some(kv_pair.v), head_dim as u64)?;
    if tx.repr != KvStoredRepr::Native {
        return Err(EngError::BadRequest(format!(
            "{KV_HADAMARD_VAR}={} uses carrier repr {:?}; genuine packed {} requires native transform metadata",
            tx.tag(),
            tx.repr,
            kv_pair.spec_tag()
        )));
    }
    if tx.sink_tokens() > 0 && !tx.preserves_f16_sinks() {
        return Err(EngError::BadRequest(format!(
            "{KV_HADAMARD_VAR}={} requires PreserveF16 sink policy for genuine packed KV",
            tx.tag()
        )));
    }
    Ok(tx)
}

#[allow(
    clippy::too_many_arguments,
    reason = "explicit capability, geometry, and feature-interaction resolution"
)]
#[cfg_attr(
    not(feature = "native-cuda"),
    allow(dead_code, reason = "called by CUDA LoopStep::open_model_with_config")
)]
pub(crate) fn resolve_step_kv_transform_for_pair(
    explicit: Option<crate::family::kv_format::KvTransformMeta>,
    discrete_ampere_or_newer: bool,
    kv_pair: crate::family::kv_format::KvPlanePair,
    heads: usize,
    kv_heads: usize,
    head_dim: usize,
    has_indexer: bool,
    dormant_on: bool,
    has_gate: bool,
) -> Result<crate::family::kv_format::KvTransformMeta, EngError> {
    use crate::family::kv_format::KvTransformMeta;

    if !super::is_packed_kv_pair(kv_pair) {
        return resolve_step_kv_transform_for_open(
            explicit,
            discrete_ampere_or_newer,
            kv_pair.k == super::layout::KV_INT8_G32,
            heads,
            kv_heads,
            head_dim,
            has_indexer,
            dormant_on,
            has_gate,
        );
    }
    let tx = match explicit {
        Some(tx) => tx,
        None => {
            let raw = kv_hadamard_from_env(std::env::var(KV_HADAMARD_VAR))?;
            match raw.as_deref().map(str::trim) {
                None | Some("") | Some("auto") => kv_pair.transform,
                Some(s)
                    if s.eq_ignore_ascii_case("0")
                        || s.eq_ignore_ascii_case("off")
                        || s.eq_ignore_ascii_case("false")
                        || s.eq_ignore_ascii_case("none") =>
                {
                    KvTransformMeta::NONE
                }
                Some(s)
                    if s.eq_ignore_ascii_case("1")
                        || s.eq_ignore_ascii_case("on")
                        || s.eq_ignore_ascii_case("true") =>
                {
                    match head_dim {
                        256 => KvTransformMeta::FWHT_D256_SINK4_F16,
                        128 => KvTransformMeta::FWHT_Q8_D128_SINK4_F16,
                        _ => KvTransformMeta::NONE,
                    }
                }
                Some(text) => KvTransformMeta::parse(text)?,
            }
        }
    };
    admit_step_kv_transform_for_pair(
        tx,
        kv_pair,
        heads,
        kv_heads,
        head_dim,
        has_indexer,
        dormant_on,
        has_gate,
    )
}

#[allow(
    clippy::too_many_arguments,
    reason = "explicit capability, geometry, and feature-interaction resolution"
)]
#[cfg_attr(
    not(feature = "native-cuda"),
    allow(dead_code, reason = "called by CUDA LoopStep::open_model_with_config")
)]
pub(crate) fn resolve_step_kv_transform_for_open(
    explicit: Option<crate::family::kv_format::KvTransformMeta>,
    discrete_ampere_or_newer: bool,
    q8_kv: bool,
    heads: usize,
    kv_heads: usize,
    head_dim: usize,
    has_indexer: bool,
    dormant_on: bool,
    has_gate: bool,
) -> Result<crate::family::kv_format::KvTransformMeta, EngError> {
    match explicit {
        Some(tx) => admit_step_kv_transform(
            tx,
            q8_kv,
            heads,
            kv_heads,
            head_dim,
            has_indexer,
            dormant_on,
            has_gate,
        ),
        None => step_kv_transform_from_env(
            discrete_ampere_or_newer,
            q8_kv,
            heads,
            kv_heads,
            head_dim,
            has_indexer,
            dormant_on,
            has_gate,
        ),
    }
}

/// Formats the canonical numerical recipe path string for shared `LoopStep` instances. Preserves
/// existing untransformed text bit-for-bit for `kv_transform.is_none()`.
#[cfg_attr(
    not(feature = "native-cuda"),
    allow(dead_code, reason = "called by CUDA LoopStep::numeric_path")
)]
pub(crate) fn format_step_numeric_path_label(
    kv_label: &str,
    dq: bool,
    exact_chunks: bool,
    piece_rows: usize,
    routing_desc: &dyn std::fmt::Debug,
    kv_transform: crate::family::kv_format::KvTransformMeta,
) -> String {
    let tx_suffix = kv_transform
        .canonical_tag()
        .map(|tag| format!("; kv_transform {tag}"))
        .unwrap_or_default();
    format!(
        "kv {kv_label}; decode projections {}; chunk projections {}; prefill rows {}; routing {routing_desc:?}{tx_suffix}",
        if dq {
            "f32 decode matvec"
        } else {
            "q8_1 matvec"
        },
        if exact_chunks {
            "dequantizing gemm"
        } else {
            "mmq"
        },
        piece_rows,
    )
}

/// Scratch and plane layout for quantized (`Int8G32` or genuine packed low-bit / asymmetric K/V)
/// attention visits. Holds post-rope f32 `k_rows` and `v_rows` (`[m][kv_heads][head_dim]`). Also
/// holds per-plane formats and byte offsets of split-plane `hi`, `scales`, and optional FP16 `sink`
/// sub-regions inside each `Cache` buffer.
pub(crate) struct Q8Attend<'a, D: Device = DefaultDevice> {
    pub(crate) k_rows: &'a D::Buffer,
    pub(crate) v_rows: &'a D::Buffer,
    pub(crate) k_format: crate::family::kv_format::KvFormat,
    pub(crate) v_format: crate::family::kv_format::KvFormat,
    pub(crate) k_hi_offset: usize,
    pub(crate) scales_offset: usize,
    pub(crate) k_sink_offset: usize,
    pub(crate) v_hi_offset: usize,
    pub(crate) v_scales_offset: usize,
    pub(crate) v_sink_offset: usize,
    pub(crate) kv_transform: crate::family::kv_format::KvTransformMeta,
    #[cfg(feature = "native-cuda")]
    pub(crate) dormant: Option<(&'a super::dormant_exec::StepDormantExecutor, usize)>,
    #[cfg(feature = "native-cuda")]
    pub(crate) cow: Option<super::cow_kv::StepCowAttend<'a>>,
}

impl<'a, D: Device> Q8Attend<'a, D> {
    #[cfg(feature = "native-cuda")]
    pub(crate) fn from_visit_spec(
        k_rows: &'a D::Buffer,
        v_rows: &'a D::Buffer,
        spec: Option<super::state::VisitStateSpec>,
        fallback_scales_offset: usize,
        kv_transform: crate::family::kv_format::KvTransformMeta,
        dormant: Option<(&'a super::dormant_exec::StepDormantExecutor, usize)>,
        cow: Option<super::cow_kv::StepCowAttend<'a>>,
    ) -> Self {
        match spec {
            Some(s) => Self {
                k_rows,
                v_rows,
                k_format: s.k_format,
                v_format: s.v_format.unwrap_or(s.k_format),
                k_hi_offset: s.k_hi_offset,
                scales_offset: s.k_scales_offset,
                k_sink_offset: s.k_sink_offset,
                v_hi_offset: s.v_hi_offset,
                v_scales_offset: s.v_scales_offset,
                v_sink_offset: s.v_sink_offset,
                kv_transform: s.transform,
                dormant,
                cow,
            },
            None => Self {
                k_rows,
                v_rows,
                k_format: super::layout::KV_INT8_G32,
                v_format: super::layout::KV_INT8_G32,
                k_hi_offset: 0,
                scales_offset: fallback_scales_offset,
                k_sink_offset: 0,
                v_hi_offset: 0,
                v_scales_offset: fallback_scales_offset,
                v_sink_offset: 0,
                kv_transform,
                dormant,
                cow,
            },
        }
    }
}

impl<D: Device> Clone for Q8Attend<'_, D> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<D: Device> Copy for Q8Attend<'_, D> {}

#[cfg(feature = "native-cuda")]
pub(crate) use super::q8_kv_geometry_ok;
#[cfg(all(test, not(feature = "native-cuda")))]
use super::q8_kv_geometry_ok;
#[cfg(test)]
use super::{parse_step_kv_format_override, resolve_step_kv_plane_pair};

/// Geometry gate for fused `FWHT_Q8_D256` KV transform on shared `LoopStep`: group 4 or 8 at
/// `head_dim = 256`.
fn step_kv_transform_geometry_ok(heads: usize, kv_heads: usize, head_dim: usize) -> bool {
    kv_heads > 0 && head_dim == 256 && (heads == 8 * kv_heads || heads == 4 * kv_heads)
}

/// Checks DeltaNet and MLP alignment invariants for LoopStep executions.
#[cfg(feature = "native-cuda")]
pub(crate) fn check_delta_mlp_geometry(
    delta_key_dim: usize,
    delta_value_dim: usize,
    conv_kernel: usize,
    hidden: usize,
    feed_forward: usize,
) -> Result<(), EngError> {
    let refuse = |what: &str| {
        Err(EngError::BadRequest(format!(
            "the Loop shape is not the pinned geometry: {what}"
        )))
    };
    if delta_key_dim != 128 || delta_value_dim != 128 || conv_kernel != 4 {
        return refuse("the GDN geometry is not kd=vd=128, ck=4");
    }
    if !hidden.is_multiple_of(256) || !feed_forward.is_multiple_of(32) {
        return refuse("hidden or feed_forward breaks the norm or swiglu units");
    }
    Ok(())
}

/// Pinned-geometry guard for Loop step kernels, shared out of the family crate.
#[cfg(feature = "native-cuda")]
#[allow(clippy::too_many_arguments)]
pub(crate) fn check_loop_geometry(
    heads_q: usize,
    heads_kv: usize,
    head_dim: usize,
    delta_key_dim: usize,
    delta_value_dim: usize,
    conv_kernel: usize,
    hidden: usize,
    feed_forward: usize,
    row_splits: usize,
) -> Result<(), EngError> {
    let refuse = |what: &str| {
        Err(EngError::BadRequest(format!(
            "the Loop shape is not the pinned geometry: {what}"
        )))
    };
    if head_dim != 256 {
        return refuse("head_dim is not 256");
    }
    if heads_q != 4 * heads_kv && heads_q != 8 * heads_kv {
        return refuse("the attention is not 4 or 8 query heads per kv head");
    }
    check_delta_mlp_geometry(
        delta_key_dim,
        delta_value_dim,
        conv_kernel,
        hidden,
        feed_forward,
    )?;
    let part_need = if heads_q == 8 * heads_kv {
        attn_part_bytes(super::rows::FEW_ROWS, heads_kv, head_dim, row_splits, 8)?
    } else {
        attn_loop_part_bytes(super::rows::FEW_ROWS, heads_kv, row_splits)?
    };
    if part_need > crate::kernels::cuda::prefill::attn_prefill::CPF_ATTN_PART_CAP {
        return refuse("attention split partials exceed the 64 MiB part cap");
    }
    Ok(())
}

/// Byte offset of the fp16 scale sub-plane inside a packed `Int8G32` K or V `Cache` buffer.
pub(crate) fn plane_scales_offset(rows: usize, kv_heads: usize, head_dim: usize) -> usize {
    (rows * kv_heads * head_dim).next_multiple_of(16)
}

/// Exact per-position KV bytes across `attend_slots` layers for an authoritative [`KvPlanePair`].
#[cfg_attr(
    not(feature = "native-cuda"),
    allow(dead_code, reason = "called by CUDA LoopStep memory planning")
)]
pub(crate) fn kv_pair_bytes_per_cell(
    attend_slots: usize,
    kv_heads: usize,
    head_dim: usize,
    kv_pair: crate::family::kv_format::KvPlanePair,
) -> Result<u64, EngError> {
    let shape = crate::family::kv_format::KvRowShape {
        heads_kv: kv_heads as u64,
        head_dim: head_dim as u64,
    };
    let per_layer = kv_pair.layer_position_bytes(shape)?;
    Ok((attend_slots as u64).saturating_mul(per_layer).max(1))
}

/// Total device bytes of one K or V `Cache` buffer for `rows` positions.
pub(crate) fn plane_bytes(rows: usize, kv_heads: usize, head_dim: usize, q8: bool) -> usize {
    if !q8 {
        return rows * kv_heads * head_dim * 2;
    }
    plane_scales_offset(rows, kv_heads, head_dim) + rows * kv_heads * (head_dim / 32) * 2
}

/// The rows an attention visit works in.
pub(crate) struct AttendRows<'a, D: Device = DefaultDevice> {
    /// The normed input rows.
    pub(crate) input: Rows<'a, D>,
    /// The strided `[query and gate | key | value]` rows.
    pub(crate) proj: &'a D::Buffer,
    pub(crate) query: &'a D::Buffer,
    /// The attention output rows before the output projection, and their q8_1 rows.
    pub(crate) attended: Rows<'a, D>,
    pub(crate) part: &'a D::Buffer,
    /// The inverse frequencies of the rotary positions, one per turned pair.
    pub(crate) inv_freq: &'a D::Buffer,
    /// The indexer's scratch, or `None` for a visit that is not indexer-scored.
    pub(crate) indexer: Option<IndexerRows<'a, D>>,
    /// The mixer output rows, hidden wide.
    pub(crate) out: &'a D::Buffer,
    /// Opt-in `Int8G32` scratch and scale-plane layout (`None` keeps `F16`).
    pub(crate) q8: Option<Q8Attend<'a, D>>,
}

impl<D: Device> Clone for AttendRows<'_, D> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<D: Device> Copy for AttendRows<'_, D> {}

/// The key and value planes of one visit, `rows` rows deep, with optional sliding window and ring
/// capacity. `ring > 0` stores position `p` at `p % ring`, and `ring == 0` is linear.
pub(crate) struct Cache<'a, D: Device = DefaultDevice> {
    pub(crate) slot: usize,
    pub(crate) k: &'a D::Buffer,
    pub(crate) v: &'a D::Buffer,
    pub(crate) rows: usize,
    pub(crate) window: Option<usize>,
    pub(crate) ring: usize,
}

impl<D: Device> Clone for Cache<'_, D> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<D: Device> Copy for Cache<'_, D> {}

/// Where the rows of a visit sit in the context.
pub(crate) enum At<'a, D: Device = DefaultDevice> {
    /// A few rows from one position. The kernels read that position and the key count from the
    /// step's device words and report into its status word. Row `t` sits at the position plus `t`
    /// and sees the keys up to itself, so each row has the bits of a one-row step.
    Row {
        pos: D::Range<'a>,
        kv_len: D::Range<'a>,
        status: D::Range<'a>,
    },
    /// A chunk whose first row sits at `p0`. `sm_count` sizes its key splits.
    Chunk { p0: usize, sm_count: usize },
}

impl<D: Device> Clone for At<'_, D> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<D: Device> Copy for At<'_, D> {}

/// One attention visit over `n` rows.
pub(crate) fn mix<D: Device>(
    io: &StepIo<'_, D>,
    layer: &Attend<'_, D>,
    rows: &AttendRows<'_, D>,
    cache: Cache<'_, D>,
    n: usize,
    at: At<'_, D>,
) -> Result<(), EngError> {
    let (hq, hd) = (layer.heads, layer.head_dim);
    let (q_rows, kv_rows) = (D::weight_rows(layer.q), D::weight_rows(layer.k));
    let (ld, hidden, width) = (q_rows + 2 * kv_rows, D::weight_rows(layer.o), hq * hd);
    let Some(attended_f32) = rows.attended.f32 else {
        return Err(EngError::BadRequest(format!(
            "{}: the attention needs f32 rows for its output",
            io.family
        )));
    };
    let proj = floats::<D>(rows.proj, n * ld)?;
    // Only single-row decode guarantees disjoint column writes without shared `product_q8`/`fixup`.
    if n == 1 && !io.exact {
        D::fork_join(
            io,
            |aux_io| {
                for (role, weight, col_off) in [
                    ("attn_k", layer.k, q_rows),
                    ("attn_v", layer.v, q_rows + kv_rows),
                ] {
                    let out = Out {
                        dst: proj,
                        ld,
                        col_off,
                    };
                    aux_io.project_role_into(role, weight, rows.input, n, out)?;
                }
                Ok(())
            },
            |main_io| {
                let out = Out {
                    dst: proj,
                    ld,
                    col_off: 0,
                };
                main_io.project_role_into("attn_q", layer.q, rows.input, n, out)
            },
        )?;
    } else {
        for (role, weight, col_off) in [
            ("attn_q", layer.q, 0),
            ("attn_k", layer.k, q_rows),
            ("attn_v", layer.v, q_rows + kv_rows),
        ] {
            let out = Out {
                dst: proj,
                ld,
                col_off,
            };
            io.project_role_into(role, weight, rows.input, n, out)?;
        }
    }
    let norms = match layer.norms {
        Some((q_norm, k_norm)) => Some((
            D::range_slice(q_norm, 0, hd * F32)?,
            D::range_slice(k_norm, 0, hd * F32)?,
        )),
        None => None,
    };
    let inv_freq = (layer.rot_dims > 0)
        .then(|| floats::<D>(rows.inv_freq, layer.rot_dims / 2))
        .transpose()?;
    let sinks = layer
        .sinks
        .map(|s| D::range_slice(s, 0, hq * F32))
        .transpose()?;
    let has_gate = q_rows == 2 * hq * hd;
    let (query, attended) = (
        floats::<D>(rows.query, n * width)?,
        floats::<D>(attended_f32, n * width)?,
    );
    let want_q8 = io.reads_q8(layer.o, rows.attended, n);
    let fused_q8 = D::rotary_attend_q8(
        io,
        layer.dims(),
        cache,
        rows.q8,
        ld,
        n,
        at,
        has_gate,
        proj,
        norms,
        inv_freq,
        sinks,
        query,
        rows.part,
        attended,
        want_q8.then_some(rows.attended.q8),
    )?;
    if want_q8 && !fused_q8 {
        D::quantize_q8_1_rows(io, attended, rows.attended.q8, width, n)?;
    }
    io.project_role_into(
        "attn_output",
        layer.o,
        rows.attended,
        n,
        Out::packed(rows.out, n, hidden)?,
    )
}

/// Runs batched QKV and output projections with per-slot rotary attention across distinct caches.
#[cfg_attr(
    not(all(feature = "native-metal", target_os = "macos", target_arch = "aarch64")),
    allow(
        dead_code,
        reason = "shared multi-session rotary attention mixer for unified-memory batched windows"
    )
)]
pub(crate) fn mix_multi_cache<D: Device>(
    io: &StepIo<'_, D>,
    layer: &Attend<'_, D>,
    rows: &AttendRows<'_, D>,
    caches: &[Cache<'_, D>],
    positions: &[usize],
) -> Result<(), EngError> {
    let n = caches.len();
    if n == 0 || n != positions.len() {
        return Err(EngError::BadRequest(format!(
            "{}: multi-cache attention requires equal nonempty caches and positions",
            io.family
        )));
    }
    let (hq, hd) = (layer.heads, layer.head_dim);
    let (q_rows, kv_rows) = (D::weight_rows(layer.q), D::weight_rows(layer.k));
    let (ld, hidden, width) = (q_rows + 2 * kv_rows, D::weight_rows(layer.o), hq * hd);
    let Some(attended_f32) = rows.attended.f32 else {
        return Err(EngError::BadRequest(format!(
            "{}: the attention needs f32 rows for its output",
            io.family
        )));
    };
    let proj = floats::<D>(rows.proj, n * ld)?;
    for (role, weight, col_off) in [
        ("attn_q", layer.q, 0),
        ("attn_k", layer.k, q_rows),
        ("attn_v", layer.v, q_rows + kv_rows),
    ] {
        let out = Out {
            dst: proj,
            ld,
            col_off,
        };
        io.project_role_into(role, weight, rows.input, n, out)?;
    }
    let norms = match layer.norms {
        Some((q_norm, k_norm)) => Some((
            D::range_slice(q_norm, 0, hd * F32)?,
            D::range_slice(k_norm, 0, hd * F32)?,
        )),
        None => None,
    };
    let inv_freq = (layer.rot_dims > 0)
        .then(|| floats::<D>(rows.inv_freq, layer.rot_dims / 2))
        .transpose()?;
    let sinks = layer
        .sinks
        .map(|s| D::range_slice(s, 0, hq * F32))
        .transpose()?;
    let has_gate = q_rows == 2 * hq * hd;
    let query = floats::<D>(rows.query, width)?;
    let attended = floats::<D>(attended_f32, n * width)?;
    for (r, (&cache, &pos)) in caches.iter().zip(positions).enumerate() {
        let row_proj = D::range_slice(proj, r * ld * F32, ld * F32)?;
        let row_attended = D::range_slice(attended, r * width * F32, width * F32)?;
        D::rotary_attend(
            io,
            layer.dims(),
            cache,
            rows.q8,
            ld,
            1,
            At::Chunk {
                p0: pos,
                sm_count: 1,
            },
            has_gate,
            row_proj,
            norms,
            inv_freq,
            sinks,
            query,
            rows.part,
            row_attended,
        )?;
    }
    if io.reads_q8(layer.o, rows.attended, n) {
        D::quantize_q8_1_rows(io, attended, rows.attended.q8, width, n)?;
    }
    io.project_role_into(
        "attn_output",
        layer.o,
        rows.attended,
        n,
        Out::packed(rows.out, n, hidden)?,
    )
}

struct PreparedSparseVisit<'a, 'b, D: Device> {
    ld: usize,
    hidden: usize,
    width: usize,
    attended_f32: &'b D::Buffer,
    scratch: &'b IndexerRows<'a, D>,
    proj: D::Range<'b>,
    norms: Option<(D::Range<'a>, D::Range<'a>)>,
    inv_freq: D::Range<'b>,
    q_norm: D::Range<'a>,
    k_norm: D::Range<'a>,
}

fn prepare_sparse_visit<'a, 'b, D: Device>(
    io: &StepIo<'_, D>,
    layer: &Attend<'a, D>,
    indexer: &IndexerAttend<'a, D>,
    dims: IndexerDims,
    rows: &'b AttendRows<'a, D>,
    n: usize,
) -> Result<PreparedSparseVisit<'a, 'b, D>, EngError> {
    if rows.q8.is_some() {
        return Err(EngError::BadRequest(format!(
            "{}: an indexer-scored visit reads f16 keys and values, not q8_1",
            io.family
        )));
    }
    let (hq, hd) = (layer.heads, layer.head_dim);
    let (q_rows, kv_rows) = (D::weight_rows(layer.q), D::weight_rows(layer.k));
    // Before any call: the kernels read each head's gate out of the query row.
    sparse_query_rows_ok(q_rows, hq, hd, io.family)?;
    let idx_off = q_rows + 2 * kv_rows;
    let idx_q = D::weight_rows(indexer.query);
    let (ld, hidden, width) = (
        idx_off + idx_q + D::weight_rows(indexer.key),
        D::weight_rows(layer.o),
        hq * hd,
    );
    let Some(attended_f32) = rows.attended.f32 else {
        return Err(EngError::BadRequest(format!(
            "{}: the attention needs f32 rows for its output",
            io.family
        )));
    };
    let Some(scratch) = &rows.indexer else {
        return Err(EngError::BadRequest(format!(
            "{}: the visit's rows carry no indexer scratch",
            io.family
        )));
    };
    let proj = floats::<D>(rows.proj, n * ld)?;
    for (role, weight, col_off) in [
        ("attn_q", layer.q, 0),
        ("attn_k", layer.k, q_rows),
        ("attn_v", layer.v, q_rows + kv_rows),
        ("attn_index_q", indexer.query, idx_off),
        ("attn_index_k", indexer.key, idx_off + idx_q),
    ] {
        let out = Out {
            dst: proj,
            ld,
            col_off,
        };
        io.project_role_into(role, weight, rows.input, n, out)?;
    }
    let norms = match layer.norms {
        Some((q_norm, k_norm)) => Some((
            D::range_slice(q_norm, 0, hd * F32)?,
            D::range_slice(k_norm, 0, hd * F32)?,
        )),
        None => None,
    };
    let idx_dim = dims.head_dim as usize;
    Ok(PreparedSparseVisit {
        ld,
        hidden,
        width,
        attended_f32,
        scratch,
        proj,
        norms,
        inv_freq: floats::<D>(rows.inv_freq, layer.rot_dims / 2)?,
        q_norm: D::range_slice(indexer.q_norm, 0, idx_dim * F32)?,
        k_norm: D::range_slice(indexer.k_norm, 0, idx_dim * F32)?,
    })
}

fn finish_sparse_visit<'a, D: Device>(
    io: &StepIo<'_, D>,
    layer: &Attend<'a, D>,
    rows: &AttendRows<'a, D>,
    attended_f32: &D::Buffer,
    hidden: usize,
    width: usize,
    n: usize,
) -> Result<(), EngError> {
    let attended = floats::<D>(attended_f32, n * width)?;
    if io.reads_q8(layer.o, rows.attended, n) {
        D::quantize_q8_1_rows(io, attended, rows.attended.q8, width, n)?;
    }
    io.project_role_into(
        "attn_output",
        layer.o,
        rows.attended,
        n,
        Out::packed(rows.out, n, hidden)?,
    )
}

/// One indexer-scored attention visit over `n` rows. Writes the rotary read's projections and the
/// indexer's into one strided row
/// (`[query and gate | key | value | indexer queries | raw indexer key]`). Then runs the device
/// read of [`Device::sparse_attend`] over the chosen blocks.
#[allow(clippy::too_many_arguments)]
pub(crate) fn mix_sparse<'a, D: Device>(
    io: &StepIo<'_, D>,
    layer: &Attend<'a, D>,
    indexer: &IndexerAttend<'a, D>,
    dims: IndexerDims,
    rows: &AttendRows<'a, D>,
    cache: Cache<'a, D>,
    keys: IndexerCache<'a, D>,
    n: usize,
    at: At<'a, D>,
) -> Result<(), EngError> {
    let prep = prepare_sparse_visit(io, layer, indexer, dims, rows, n)?;
    let (query, attended) = (
        floats::<D>(rows.query, n * prep.width)?,
        floats::<D>(prep.attended_f32, n * prep.width)?,
    );
    let (heads, idx_dim) = (dims.heads as usize, dims.head_dim as usize);
    // A context shorter than the budget completes fewer blocks than the budget: the same
    // selection over what the cache holds.
    let cap_blocks = keys.spec.cap_blocks(cache.rows);
    let budget_blocks = (dims.budget as usize / keys.spec.ratio as usize).min(cap_blocks);
    let read = IndexerRead {
        cache: keys,
        budget_blocks,
        q_norm: prep.q_norm,
        k_norm: prep.k_norm,
        queries: floats::<D>(prep.scratch.queries, n * heads * idx_dim)?,
        scores: floats::<D>(prep.scratch.scores, n * cap_blocks)?,
        chosen: D::buffer_range(prep.scratch.chosen, 0, n * budget_blocks * 4)?,
    };
    D::sparse_attend(
        io,
        layer.dims(),
        dims,
        read,
        cache,
        prep.ld,
        n,
        at,
        prep.proj,
        prep.norms,
        prep.inv_freq,
        query,
        rows.part,
        attended,
    )?;
    finish_sparse_visit(
        io,
        layer,
        rows,
        prep.attended_f32,
        prep.hidden,
        prep.width,
        n,
    )
}

/// Batched indexer-scored attention visit across `parts.len()` independent sequences. Batches all
/// five input projections and the output projection across all rows. Dispatches
/// [`Device::sparse_attend`] once per sequence row with reused single-row indexer scratch.
#[cfg_attr(
    not(any(
        feature = "native-cuda",
        all(feature = "native-metal", target_os = "macos", target_arch = "aarch64")
    )),
    allow(
        dead_code,
        reason = "called by CUDA LoopStep and Metal batched WindowWalk"
    )
)]
pub(crate) fn mix_sparse_parts<'a, D: Device>(
    io: &StepIo<'_, D>,
    layer: &Attend<'a, D>,
    indexer: &IndexerAttend<'a, D>,
    dims: IndexerDims,
    rows: &AttendRows<'a, D>,
    parts: Vec<(Cache<'a, D>, IndexerCache<'a, D>, At<'a, D>)>,
) -> Result<(), EngError> {
    let n = parts.len();
    let prep = prepare_sparse_visit(io, layer, indexer, dims, rows, n)?;
    let (heads, idx_dim) = (dims.heads as usize, dims.head_dim as usize);
    let queries = floats::<D>(prep.scratch.queries, heads * idx_dim)?;
    let layer_dims = layer.dims();
    for (r, (cache, keys, at)) in parts.into_iter().enumerate() {
        #[cfg(any(
            feature = "native-cuda",
            all(feature = "native-metal", target_os = "macos", target_arch = "aarch64")
        ))]
        sparse_geometry_ok(layer_dims, dims, Some(cache.rows))?;
        let cap_blocks = keys.spec.cap_blocks(cache.rows);
        let budget_blocks = (dims.budget as usize / keys.spec.ratio as usize).min(cap_blocks);
        let read = IndexerRead {
            cache: keys,
            budget_blocks,
            q_norm: prep.q_norm,
            k_norm: prep.k_norm,
            queries,
            scores: floats::<D>(prep.scratch.scores, cap_blocks)?,
            chosen: D::buffer_range(prep.scratch.chosen, 0, budget_blocks * 4)?,
        };
        let row_proj = D::buffer_range(rows.proj, r * prep.ld * F32, prep.ld * F32)?;
        let row_query = D::buffer_range(rows.query, r * prep.width * F32, prep.width * F32)?;
        let row_attended =
            D::buffer_range(prep.attended_f32, r * prep.width * F32, prep.width * F32)?;
        D::sparse_attend(
            io,
            layer_dims,
            dims,
            read,
            cache,
            prep.ld,
            1,
            at,
            row_proj,
            prep.norms,
            prep.inv_freq,
            row_query,
            rows.part,
            row_attended,
        )?;
    }
    finish_sparse_visit(
        io,
        layer,
        rows,
        prep.attended_f32,
        prep.hidden,
        prep.width,
        n,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kv_hadamard_env_refuses_a_value_that_is_not_unicode() {
        use std::env::VarError;
        let error = kv_hadamard_from_env(Err(VarError::NotUnicode("invalid".into())))
            .expect_err("a value that is not Unicode is refused");
        let EngError::BadRequest(message) = error else {
            panic!("expected BadRequest, got {error:?}");
        };
        assert!(message.contains(KV_HADAMARD_VAR), "{message}");
        assert_eq!(kv_hadamard_from_env(Ok("1".into())), Ok(Some("1".into())));
        assert_eq!(kv_hadamard_from_env(Err(VarError::NotPresent)), Ok(None));
    }

    #[test]
    fn scoring_tensors_cover_rotary_latent_and_relative() {
        let rotary = Scoring::Rotary {
            stem: "blk.3".into(),
            gate: None,
            norms: true,
            sinks: None,
        };
        assert_eq!(
            rotary.tensors(),
            [
                "blk.3.attn_q.weight",
                "blk.3.attn_k.weight",
                "blk.3.attn_v.weight",
                "blk.3.attn_output.weight",
                "blk.3.attn_q_norm.weight",
                "blk.3.attn_k_norm.weight",
            ]
        );
        let plain = Scoring::Rotary {
            stem: "blk.3".into(),
            gate: None,
            norms: false,
            sinks: None,
        };
        assert_eq!(
            plain.tensors(),
            [
                "blk.3.attn_q.weight",
                "blk.3.attn_k.weight",
                "blk.3.attn_v.weight",
                "blk.3.attn_output.weight",
            ]
        );
        #[cfg(feature = "native-cuda")]
        {
            let latent = Scoring::Latent(Box::new(latent::Names {
                query_low: "ql".into(),
                query_norm: "qn".into(),
                query: "q".into(),
                latent: "kv".into(),
                latent_norm: "kvn".into(),
                gate: "g".into(),
                out: "o".into(),
            }));
            assert_eq!(latent.tensors(), ["ql", "qn", "q", "kv", "kvn", "g", "o"]);
        }
        assert!(Scoring::Relative.tensors().is_empty());
    }

    #[test]
    fn a_sparse_scoring_refuses_every_read_but_the_rotary_one() {
        let rotary = Scoring::Rotary {
            stem: "blk.3".into(),
            gate: None,
            norms: true,
            sinks: None,
        };
        assert!(Scoring::check_sparse_inner(&rotary).is_ok());
        let error = Scoring::check_sparse_inner(&Scoring::Relative).unwrap_err();
        assert!(format!("{error:?}").contains("scores the rotary gated attention only"));
        let dsa = Scoring::Dsa(Box::new(dsa::Names {
            q: "q".into(),
            k: "k".into(),
            v: "v".into(),
            out: "o".into(),
            idx_k: "ik".into(),
            idx_q_b: "iq".into(),
            idx_proj: "ip".into(),
            idx_q_norm_w: "qnw".into(),
            idx_q_norm_b: "qnb".into(),
            idx_k_norm_w: "knw".into(),
            idx_k_norm_b: "knb".into(),
        }));
        let error = Scoring::check_sparse_inner(&dsa).unwrap_err();
        assert!(format!("{error:?}").contains("scores the rotary gated attention only"));
    }

    #[cfg(feature = "native-cuda")]
    #[test]
    fn row_part_bytes_refuses_malformed_kv_heads() {
        let dims = Dims {
            heads: 16,
            kv_heads: 2,
            head_dim: 256,
            scale: 0.0,
            eps: 1e-6,
            rot_dims: 64,
            freq_base: 10_000.0,
            row_splits: 1,
        };
        assert!(dims.row_part_bytes(1).is_ok());
        for (heads, kv_heads) in [(16usize, 0usize), (16, 3), (0, 2)] {
            let error = Dims {
                heads,
                kv_heads,
                ..dims
            }
            .row_part_bytes(1)
            .unwrap_err();
            assert!(matches!(error, EngError::BadRequest(_)), "got {error:?}");
        }
    }

    #[cfg(any(
        feature = "native-cuda",
        all(feature = "native-metal", target_os = "macos", target_arch = "aarch64")
    ))]
    #[test]
    fn the_sparse_geometry_admits_qwen4_and_names_what_it_refuses() {
        let dims = Dims {
            heads: 16,
            kv_heads: 2,
            head_dim: 256,
            scale: 0.0,
            eps: 1e-6,
            rot_dims: 64,
            freq_base: 10_000.0,
            row_splits: 1,
        };
        let indexer = IndexerDims::new(4, 128, 4, 2048, 64, 10_000.0, 1e-6).unwrap();
        assert!(sparse_geometry_ok(dims, indexer, None).is_ok());
        assert!(sparse_geometry_ok(dims, indexer, Some(1 << 20)).is_ok());

        let error = sparse_geometry_ok(
            Dims {
                head_dim: 128,
                ..dims
            },
            indexer,
            None,
        )
        .unwrap_err();
        assert!(format!("{error:?}").contains("head of 256 values (not 128)"));
        let error = sparse_geometry_ok(
            Dims {
                kv_heads: 0,
                ..dims
            },
            indexer,
            None,
        )
        .unwrap_err();
        assert!(format!("{error:?}").contains("1 to 64 kv heads (not 0)"));
        let error = sparse_geometry_ok(
            dims,
            IndexerDims::new(4, 100, 4, 2048, 32, 1.0, 1e-6).unwrap(),
            None,
        )
        .unwrap_err();
        assert!(format!("{error:?}").contains("multiple of 32 from 32 to 1024 (not 100)"));
        let error = sparse_geometry_ok(
            dims,
            IndexerDims::new(4, 128, 128, 2048, 32, 1.0, 1e-6).unwrap(),
            None,
        )
        .unwrap_err();
        assert!(format!("{error:?}").contains("block ratio of 2 to 64 (not 128)"));
        let error = sparse_geometry_ok(
            dims,
            IndexerDims::new(4, 128, 1, 2048, 32, 1.0, 1e-6).unwrap(),
            None,
        )
        .unwrap_err();
        assert!(format!("{error:?}").contains("block ratio of 2 to 64 (not 1)"));
        let error = sparse_geometry_ok(Dims { heads: 15, ..dims }, indexer, None).unwrap_err();
        assert!(format!("{error:?}").contains("multiple of the kv heads (not 15 over 2)"));
        let error = sparse_geometry_ok(dims, indexer, Some(3)).unwrap_err();
        assert!(format!("{error:?}").contains("at least one block of 4 rows (not 3)"));
        // The gate rule: a sparse read needs the fused double-width query row.
        assert!(sparse_query_rows_ok(2 * 16 * 256, 16, 256, "qwen").is_ok());
        let error = sparse_query_rows_ok(16 * 256, 16, 256, "qwen").unwrap_err();
        assert!(format!("{error:?}").contains("fused with their gate"));
    }

    /// The indexer's projections are resolved against the geometry the visit declares: the query
    /// projection carries every indexer head (`heads * head_dim` rows), the key projection one
    /// pooled key head (`head_dim`). A checkpoint that stores either at another width stops the
    /// load, not the first token — Qwen4's 4 x 128 and 128 are the admitted shape.
    /// The Metal device implements the shared sparse QSA read (`attn_prep`, `qsa_index`,
    /// `qsa_score`, `qsa_select`, `qsa_attn`), so `SPARSE_ATTEND` is enabled and the capability
    /// check admits an indexer-scored visit.
    #[cfg(all(feature = "native-metal", target_os = "macos", target_arch = "aarch64"))]
    #[test]
    fn the_metal_device_admits_an_indexer_scored_visit() {
        const {
            assert!(
                <super::super::rows::Metal as Device>::SPARSE_ATTEND,
                "the Metal device enables sparse QSA attention"
            );
        }
        Scoring::check_sparse_device::<super::super::rows::Metal>("qwen")
            .expect("the Metal device admits the sparse read");
    }

    #[test]
    fn the_indexer_projections_must_match_the_declared_geometry() {
        let dims = IndexerDims::new(4, 128, 4, 2048, 64, 10_000.0, 1e-6).unwrap();
        assert!(indexer_rows_ok("qwen", 4 * 128, 128, dims).is_ok());
        let error = indexer_rows_ok("qwen", 3 * 128, 128, dims).unwrap_err();
        assert!(
            format!("{error:?}").contains("384 and 128 rows, not 512 and 128"),
            "{error:?}"
        );
        let error = indexer_rows_ok("qwen", 512, 64, dims).unwrap_err();
        assert!(
            format!("{error:?}").contains("512 and 64 rows, not 512 and 128"),
            "{error:?}"
        );
        // The key width follows the indexer's head, not the attention's 256-value head: an
        // indexer declared at 64 admits 4 x 64 and 64 rows, and refuses the 128-wide tensors.
        let narrow = IndexerDims::new(4, 64, 4, 2048, 64, 10_000.0, 1e-6).unwrap();
        assert!(indexer_rows_ok("qwen", 4 * 64, 64, narrow).is_ok());
        assert!(indexer_rows_ok("qwen", 4 * 128, 128, narrow).is_err());
    }
    #[test]
    fn q8_layout_and_geometry_gate() {
        assert!(q8_kv_geometry_ok(16, 2, 256));
        assert!(q8_kv_geometry_ok(32, 4, 256));
        assert!(q8_kv_geometry_ok(16, 4, 256));
        assert!(q8_kv_geometry_ok(32, 2, 128));
        assert!(q8_kv_geometry_ok(16, 2, 128));
        assert!(!q8_kv_geometry_ok(16, 8, 256));
        assert!(!q8_kv_geometry_ok(16, 8, 128));
        assert!(!q8_kv_geometry_ok(16, 2, 64));
        assert!(!q8_kv_geometry_ok(0, 0, 256));

        let off1 = plane_scales_offset(1, 2, 256);
        assert_eq!(off1, 512);
        assert_eq!(off1 % 16, 0);
        let b1 = plane_bytes(1, 2, 256, true);
        let b2 = plane_bytes(2, 2, 256, true);
        assert_eq!(b1, 512 + 2 * 8 * 2);
        assert_eq!(b2 - b1, b1);
        assert_eq!(plane_bytes(3, 2, 256, false), 3 * 2 * 256 * 2);

        // Explicit env overrides take precedence over model defaults; geometry gate always applies.
        assert_eq!(parse_step_kv_format_override(None), None);
        assert_eq!(parse_step_kv_format_override(Some("q8")), Some(true));
        assert_eq!(parse_step_kv_format_override(Some("INT8")), Some(true));
        assert_eq!(parse_step_kv_format_override(Some("f16")), Some(false));
        assert_eq!(parse_step_kv_format_override(Some("FP16")), Some(false));
        assert_eq!(parse_step_kv_format_override(Some("0")), Some(false));
        assert_eq!(parse_step_kv_format_override(Some("bogus")), None);

        // Qualified Qwen3.6 default-on is active when unset, reversible via explicit f16.
        let q8 = resolve_step_kv_plane_pair(16, 2, 256, None, true).unwrap();
        assert_eq!(q8.k, crate::family::step::layout::KV_INT8_G32);
        let f16 = resolve_step_kv_plane_pair(16, 2, 256, Some("f16"), true).unwrap();
        assert_eq!(f16.k, crate::family::kv_format::KvFormat::F16);
        // Unqualified families stay F16 by default unless explicitly opted in.
        assert_eq!(
            resolve_step_kv_plane_pair(16, 2, 256, None, false)
                .unwrap()
                .k,
            crate::family::kv_format::KvFormat::F16
        );
        assert_eq!(
            resolve_step_kv_plane_pair(16, 4, 256, Some("q8"), false)
                .unwrap()
                .k,
            crate::family::step::layout::KV_INT8_G32
        );
        // Incompatible geometry stays F16 regardless of default or override.
        assert_eq!(
            resolve_step_kv_plane_pair(16, 8, 256, Some("q8"), true)
                .unwrap()
                .k,
            crate::family::kv_format::KvFormat::F16
        );
        assert_eq!(
            resolve_step_kv_plane_pair(16, 2, 64, None, true).unwrap().k,
            crate::family::kv_format::KvFormat::F16
        );
        // An unrecognized non-empty value is refused by the one typed reader.
        assert!(resolve_step_kv_plane_pair(16, 2, 256, Some("bogus"), true).is_err());
    }

    #[cfg(feature = "native-cuda")]
    mod cuda_tests {
        use super::*;
        use crate::family::project::cuda::CudaWeights;
        use crate::family::step::replay::Replay;
        use crate::family::step::rows::q8;
        use crate::kernels::cuda::prefill::attn_prefill::CPF_ATTN_PART_CAP;
        use crate::kernels::cuda::prefill::gemm_q::{gemm_q_act_bytes, gemm_q_fixup_bytes_for_sm};
        use crate::kernels::cuda::resident::quantize_q8_1::QuantizeCall;
        use crate::kernels::cuda::resident::step_params::{
            OFFSET_KV_LEN, OFFSET_POS, OFFSET_STATUS, STEP_PARAMS_BYTES, StepParams,
        };
        use crate::kernels::cuda::{CudaContext, DeviceStream, QuantTensor, device_present};
        use crate::kernels::cuda::{DeviceBuffer, NativeWeight};
        use crate::weights::GgufType;

        const HQ: usize = 16;
        const HKV: usize = 2;
        const HD: usize = 256;
        const HIDDEN: usize = 512;
        const ROT_DIMS: usize = 64;
        const CACHE_ROWS: usize = 128;
        const CHUNK_ROWS: usize = 96;

        fn le_f32(values: &[f32]) -> Vec<u8> {
            values.iter().flat_map(|v| v.to_le_bytes()).collect()
        }

        fn from_le_f32(bytes: &[u8]) -> Vec<f32> {
            bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes(*c))
                .collect()
        }

        fn lcg_next(state: &mut u64) -> f32 {
            *state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            ((*state >> 40) as f32 / (1u64 << 23) as f32) - 1.0
        }

        fn synth_q8_0_weight(
            ctx: &CudaContext,
            name: &'static str,
            rows: usize,
            k: usize,
            seed: u64,
            scale: f32,
        ) -> Result<NativeWeight, EngError> {
            let blocks_per_row = k / 32;
            let row_bytes = blocks_per_row * 34;
            let source_len = rows * row_bytes;
            let mut data = vec![0u8; source_len];
            let mut rng = seed;
            let scale_bits = half::f16::from_f32(scale).to_le_bytes();
            for row in 0..rows {
                for blk in 0..blocks_per_row {
                    let off = row * row_bytes + blk * 34;
                    data[off..off + 2].copy_from_slice(&scale_bits);
                    for j in 0..32 {
                        let q = (lcg_next(&mut rng) * 48.0).round().clamp(-64.0, 63.0) as i8;
                        data[off + 2 + j] = q as u8;
                    }
                }
            }
            let mut read = |at: usize, dst: &mut [u8]| -> Result<(), EngError> {
                dst.copy_from_slice(&data[at..at + dst.len()]);
                Ok(())
            };
            ctx.upload_native(
                QuantTensor {
                    name,
                    ty: GgufType::Q80,
                    n_rows: rows,
                    k,
                    source_len,
                },
                1 << 20,
                &mut read,
            )
        }

        fn parity_metrics(a: &[f32], b: &[f32]) -> (f64, f64, f32) {
            assert_eq!(a.len(), b.len());
            let mut dot = 0.0f64;
            let mut na = 0.0f64;
            let mut nb = 0.0f64;
            let mut err2 = 0.0f64;
            let mut max_diff = 0.0f32;
            for (&x, &y) in a.iter().zip(b) {
                assert!(x.is_finite() && y.is_finite(), "non-finite output");
                let (xf, yf) = (f64::from(x), f64::from(y));
                dot += xf * yf;
                na += xf * xf;
                nb += yf * yf;
                err2 += (xf - yf) * (xf - yf);
                max_diff = max_diff.max((x - y).abs());
            }
            let cos = dot / (na.sqrt() * nb.sqrt());
            let rel_l2 = err2.sqrt() / na.sqrt();
            (cos, rel_l2, max_diff)
        }

        struct Fixture {
            ctx: CudaContext,
            stream: DeviceStream,
            empty_weights: CudaWeights,
            wq: NativeWeight,
            wk: NativeWeight,
            wv: NativeWeight,
            wo: NativeWeight,
            q_norm: DeviceBuffer,
            k_norm: DeviceBuffer,
            inv_freq: DeviceBuffer,
            in_f32: DeviceBuffer,
            in_q8: DeviceBuffer,
            proj: DeviceBuffer,
            query: DeviceBuffer,
            att_f32: DeviceBuffer,
            att_q8: DeviceBuffer,
            part: DeviceBuffer,
            out: DeviceBuffer,
            product_q8: DeviceBuffer,
            fixup: DeviceBuffer,
            params: DeviceBuffer,
            k_rows: DeviceBuffer,
            v_rows: DeviceBuffer,
            host_inputs: Vec<f32>,
        }

        impl Fixture {
            fn open() -> Result<Self, EngError> {
                let ctx = CudaContext::new()?;
                let stream = ctx.stream()?;
                let sm_count = ctx.device_multiprocessors()?;
                let wq = synth_q8_0_weight(&ctx, "attn_q", 2 * HQ * HD, HIDDEN, 11, 0.0015)?;
                let wk = synth_q8_0_weight(&ctx, "attn_k", HKV * HD, HIDDEN, 23, 0.0015)?;
                let wv = synth_q8_0_weight(&ctx, "attn_v", HKV * HD, HIDDEN, 37, 0.0015)?;
                let wo = synth_q8_0_weight(&ctx, "attn_output", HIDDEN, HQ * HD, 53, 0.0005)?;
                let mut rng = 97u64;
                let qn: Vec<f32> = (0..HD).map(|_| 1.0 + 0.1 * lcg_next(&mut rng)).collect();
                let kn: Vec<f32> = (0..HD).map(|_| 1.0 + 0.1 * lcg_next(&mut rng)).collect();
                let inv: Vec<f32> = (0..ROT_DIMS / 2)
                    .map(|i| 10000.0_f32.powf(-((2 * i) as f32) / ROT_DIMS as f32))
                    .collect();
                let host_inputs: Vec<f32> = (0..CACHE_ROWS * HIDDEN)
                    .map(|_| 0.5 * lcg_next(&mut rng))
                    .collect();
                let width = HQ * HD;
                let ld = 2 * width + 2 * HKV * HD;
                Ok(Self {
                    q_norm: ctx.upload(&le_f32(&qn))?,
                    k_norm: ctx.upload(&le_f32(&kn))?,
                    inv_freq: ctx.upload(&le_f32(&inv))?,
                    in_f32: ctx.allocate(CHUNK_ROWS * HIDDEN * F32)?,
                    in_q8: ctx.allocate(q8(HIDDEN, CHUNK_ROWS))?,
                    proj: ctx.allocate(CHUNK_ROWS * ld * F32)?,
                    query: ctx.allocate(CHUNK_ROWS * width * F32)?,
                    att_f32: ctx.allocate(CHUNK_ROWS * width * F32)?,
                    att_q8: ctx.allocate(q8(width, CHUNK_ROWS))?,
                    part: ctx.allocate(CPF_ATTN_PART_CAP)?,
                    out: ctx.allocate(CHUNK_ROWS * HIDDEN * F32)?,
                    product_q8: ctx.allocate(gemm_q_act_bytes(width, CHUNK_ROWS)?)?,
                    fixup: ctx.allocate(gemm_q_fixup_bytes_for_sm(sm_count)?)?,
                    params: ctx.upload(&[0u8; STEP_PARAMS_BYTES])?,
                    k_rows: ctx.allocate(CHUNK_ROWS * HKV * HD * F32)?,
                    v_rows: ctx.allocate(CHUNK_ROWS * HKV * HD * F32)?,
                    empty_weights: CudaWeights::from_weights(Vec::new())?,
                    wq,
                    wk,
                    wv,
                    wo,
                    ctx,
                    stream,
                    host_inputs,
                })
            }

            fn layer(&self) -> Result<Attend<'_>, EngError> {
                Ok(Attend {
                    q: &self.wq,
                    k: &self.wk,
                    v: &self.wv,
                    o: &self.wo,
                    sinks: None,
                    norms: Some((
                        self.q_norm.range(0, HD * F32)?,
                        self.k_norm.range(0, HD * F32)?,
                    )),
                    heads: HQ,
                    kv_heads: HKV,
                    head_dim: HD,
                    scale: 1.0 / (HD as f32).sqrt(),
                    eps: 1e-6,
                    rot_dims: ROT_DIMS,
                    freq_base: 10000.0,
                    row_splits: 64,
                })
            }

            fn io(&self) -> StepIo<'_> {
                StepIo {
                    family: "attend_test",
                    ctx: &self.ctx,
                    stream: &self.stream,
                    weights: &self.empty_weights,
                    derived: None,
                    product_q8: &self.product_q8,
                    fixup: &self.fixup,
                    exact: false,
                }
            }

            fn rows(&self, use_q8: bool) -> AttendRows<'_> {
                AttendRows {
                    input: Rows::both(&self.in_q8, &self.in_f32),
                    proj: &self.proj,
                    query: &self.query,
                    attended: Rows::both(&self.att_q8, &self.att_f32),
                    part: &self.part,
                    inv_freq: &self.inv_freq,
                    indexer: None,
                    out: &self.out,
                    q8: use_q8.then(|| Q8Attend {
                        k_rows: &self.k_rows,
                        v_rows: &self.v_rows,
                        k_format: crate::family::kv_format::KvFormat::INT8_G32,
                        v_format: crate::family::kv_format::KvFormat::INT8_G32,
                        k_hi_offset: 0,
                        scales_offset: plane_scales_offset(CACHE_ROWS, HKV, HD),
                        k_sink_offset: 0,
                        v_hi_offset: 0,
                        v_scales_offset: plane_scales_offset(CACHE_ROWS, HKV, HD),
                        v_sink_offset: 0,
                        kv_transform: crate::family::kv_format::KvTransformMeta::NONE,
                        dormant: None,
                        cow: None,
                    }),
                }
            }

            fn alloc_cache(&self, use_q8: bool) -> Result<(DeviceBuffer, DeviceBuffer), EngError> {
                let bytes = plane_bytes(CACHE_ROWS, HKV, HD, use_q8);
                Ok((
                    self.ctx.upload(&vec![0u8; bytes])?,
                    self.ctx.upload(&vec![0u8; bytes])?,
                ))
            }

            fn run_chunk(
                &self,
                k: &DeviceBuffer,
                v: &DeviceBuffer,
                use_q8: bool,
                p0: usize,
                n: usize,
            ) -> Result<Vec<f32>, EngError> {
                let slice = &self.host_inputs[p0 * HIDDEN..(p0 + n) * HIDDEN];
                self.in_f32
                    .write_at_enqueue(&self.stream, 0, &le_f32(slice))?;
                let io = self.io();
                let rows = self.rows(use_q8);
                if io.reads_q8(&self.wq, rows.input, n) {
                    self.ctx.quantize_q8_1(
                        &self.stream,
                        QuantizeCall {
                            x: self.in_f32.range(0, n * HIDDEN * F32)?,
                            y: self.in_q8.range(0, q8(HIDDEN, n))?,
                            k: HIDDEN,
                            ncols: n,
                        },
                    )?;
                }
                let sm_count = self.ctx.device_multiprocessors()?;
                mix(
                    &io,
                    &self.layer()?,
                    &rows,
                    Cache {
                        slot: 0,
                        k,
                        v,
                        rows: CACHE_ROWS,
                        window: None,
                        ring: 0,
                    },
                    n,
                    At::Chunk { p0, sm_count },
                )?;
                self.stream.synchronize()?;
                let mut bytes = vec![0u8; n * HIDDEN * F32];
                self.out.read_at(&self.stream, 0, &mut bytes)?;
                Ok(from_le_f32(&bytes))
            }

            fn run_row(
                &self,
                k: &DeviceBuffer,
                v: &DeviceBuffer,
                use_q8: bool,
                pos: usize,
                replay: Option<&mut Replay<()>>,
            ) -> Result<Vec<f32>, EngError> {
                let slice = &self.host_inputs[pos * HIDDEN..(pos + 1) * HIDDEN];
                self.in_f32
                    .write_at_enqueue(&self.stream, 0, &le_f32(slice))?;
                let params = StepParams::new(0, pos as i32)?;
                self.params
                    .write_at_enqueue(&self.stream, 0, &params.to_bytes())?;
                let body = || -> Result<(), EngError> {
                    self.ctx
                        .step_begin(&self.stream, self.params.range(0, STEP_PARAMS_BYTES)?)?;
                    self.ctx.quantize_q8_1(
                        &self.stream,
                        QuantizeCall {
                            x: self.in_f32.range(0, HIDDEN * F32)?,
                            y: self.in_q8.range(0, q8(HIDDEN, 1))?,
                            k: HIDDEN,
                            ncols: 1,
                        },
                    )?;
                    mix(
                        &self.io(),
                        &self.layer()?,
                        &self.rows(use_q8),
                        Cache {
                            slot: 0,
                            k,
                            v,
                            rows: CACHE_ROWS,
                            window: None,
                            ring: 0,
                        },
                        1,
                        At::Row {
                            pos: self.params.range(OFFSET_POS, 4)?,
                            kv_len: self.params.range(OFFSET_KV_LEN, 4)?,
                            status: self.params.range(OFFSET_STATUS, 4)?,
                        },
                    )
                };
                match replay {
                    Some(rep) => rep.run(&self.ctx, &self.stream, body)?,
                    None => body()?,
                }
                self.stream.synchronize()?;
                let mut bytes = vec![0u8; HIDDEN * F32];
                self.out.read_at(&self.stream, 0, &mut bytes)?;
                Ok(from_le_f32(&bytes))
            }
        }

        #[test]
        fn chunk_prefill_and_decode_q8_matches_f16_with_graph_replay() {
            if !device_present("step::attend q8 chunk + decode parity") {
                return;
            }
            let (f16_chunk, f16_steps, q8_chunk, q8_steps, q8_eager_98, rec1, rec2) =
                (|| -> Result<_, EngError> {
                    let fix = Fixture::open()?;
                    let (kf16, vf16) = fix.alloc_cache(false)?;
                    let f16_chunk = fix.run_chunk(&kf16, &vf16, false, 0, CHUNK_ROWS)?;
                    let mut f16_steps = Vec::new();
                    for pos in CHUNK_ROWS..CHUNK_ROWS + 3 {
                        f16_steps.push(fix.run_row(&kf16, &vf16, false, pos, None)?);
                    }

                    let (kq8, vq8) = fix.alloc_cache(true)?;
                    let q8_chunk = fix.run_chunk(&kq8, &vq8, true, 0, CHUNK_ROWS)?;
                    let mut replay = Replay::default();
                    let mut q8_steps = Vec::new();
                    q8_steps.push(fix.run_row(&kq8, &vq8, true, CHUNK_ROWS, Some(&mut replay))?);
                    q8_steps.push(fix.run_row(
                        &kq8,
                        &vq8,
                        true,
                        CHUNK_ROWS + 1,
                        Some(&mut replay),
                    )?);
                    let rec1 = replay.recorded();
                    q8_steps.push(fix.run_row(
                        &kq8,
                        &vq8,
                        true,
                        CHUNK_ROWS + 2,
                        Some(&mut replay),
                    )?);
                    let rec2 = replay.recorded();
                    // Re-running the same position eagerly over the same cache must match bit-for-bit.
                    let q8_eager_98 = fix.run_row(&kq8, &vq8, true, CHUNK_ROWS + 2, None)?;
                    drop(replay);
                    Ok((
                        f16_chunk,
                        f16_steps,
                        q8_chunk,
                        q8_steps,
                        q8_eager_98,
                        rec1,
                        rec2,
                    ))
                })()
                .unwrap();

            assert!(
                rec1,
                "second decode step must capture and launch CUDA graph"
            );
            assert!(rec2, "third decode step must replay captured CUDA graph");
            assert_eq!(
                q8_steps[2], q8_eager_98,
                "replayed Q8 decode step must be bit-identical to eager execution"
            );
            let (cos_chunk, rel_chunk, diff_chunk) = parity_metrics(&f16_chunk, &q8_chunk);
            assert!(
                cos_chunk > 0.9998 && rel_chunk < 2e-2 && diff_chunk < 5e-2,
                "96-row chunk Q8 vs F16 mismatch: cos={cos_chunk:.6} rel_l2={rel_chunk:.6} max_diff={diff_chunk:.6}"
            );
            for (i, (f16_row, q8_row)) in f16_steps.iter().zip(&q8_steps).enumerate() {
                let (cos, rel, diff) = parity_metrics(f16_row, q8_row);
                assert!(
                    cos > 0.9998 && rel < 2e-2 && diff < 5e-2,
                    "decode step {i} Q8 vs F16 mismatch: cos={cos:.6} rel_l2={rel:.6} max_diff={diff:.6}"
                );
            }
        }

        #[test]
        fn q8_step_by_step_matches_q8_chunk_prefill() {
            if !device_present("step::attend q8 step-by-step vs chunk") {
                return;
            }
            let (chunk_out, step_out) = (|| -> Result<_, EngError> {
                let fix = Fixture::open()?;
                let (kc, vc) = fix.alloc_cache(true)?;
                let chunk_out = fix.run_chunk(&kc, &vc, true, 0, CHUNK_ROWS)?;

                let (ks, vs) = fix.alloc_cache(true)?;
                let mut step_out = Vec::with_capacity(CHUNK_ROWS * HIDDEN);
                for pos in 0..CHUNK_ROWS {
                    step_out.extend(fix.run_row(&ks, &vs, true, pos, None)?);
                }
                Ok((chunk_out, step_out))
            })()
            .unwrap();

            let (cos, rel, diff) = parity_metrics(&chunk_out, &step_out);
            assert!(
                cos > 0.9998 && rel < 2e-2 && diff < 5e-2,
                "Q8 chunk vs 96x 1-row Q8 mismatch: cos={cos:.6} rel_l2={rel:.6} max_diff={diff:.6}"
            );
        }
        // ---- S5.3d: the shared sparse-attention seam at Qwen4's own geometry ----
        //
        // Qwen4's recipe names its visit `Rotary { gate: None }` and fuses the gate into the
        // query projection (`attn_q` = 2 x heads x head_dim rows); its indexer reads 4 heads of
        // 128 values over pools of 4 positions. These constants are those numbers: a rig that
        // drifts from the real visit stops proving the seam.
        const IH: usize = 4;
        const IDIM: usize = 128;
        const IRATIO: usize = 4;
        const IBUDGET: usize = 32;
        const IROWS: usize = 12;

        struct Sparse {
            ctx: CudaContext,
            stream: DeviceStream,
            empty: CudaWeights,
            wq: NativeWeight,
            wk: NativeWeight,
            wv: NativeWeight,
            wo: NativeWeight,
            wi_q: NativeWeight,
            wi_k: NativeWeight,
            q_norm: DeviceBuffer,
            k_norm: DeviceBuffer,
            iq_norm: DeviceBuffer,
            ik_norm: DeviceBuffer,
            inv_freq: DeviceBuffer,
            in_f32: DeviceBuffer,
            in_q8: DeviceBuffer,
            proj: DeviceBuffer,
            query: DeviceBuffer,
            att_f32: DeviceBuffer,
            att_q8: DeviceBuffer,
            part: DeviceBuffer,
            out: DeviceBuffer,
            iq: DeviceBuffer,
            iscores: DeviceBuffer,
            ichosen: DeviceBuffer,
            ikeys: DeviceBuffer,
            irings: DeviceBuffer,
            iqn: Vec<f32>,
            ikn: Vec<f32>,
            product_q8: DeviceBuffer,
            fixup: DeviceBuffer,
            host_inputs: Vec<f32>,
        }

        /// A selection buffer of `n` unselected slots: the kernel never writes `-1`, so a `-1`
        /// that survives a read is a slot the kernel did not fill.
        fn poisoned_blocks(n: usize) -> Vec<u8> {
            (-1i32).to_le_bytes().repeat(n)
        }

        fn le_i32(bytes: &[u8]) -> Vec<i32> {
            bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| i32::from_le_bytes(*c))
                .collect()
        }

        impl Sparse {
            fn width() -> usize {
                HQ * HD
            }

            /// The strided projection row: `[query and gate | key | value | index_q | index_k]`.
            fn ld() -> usize {
                2 * HQ * HD + 2 * HKV * HD + IH * IDIM + IDIM
            }

            fn cap_blocks() -> usize {
                QsaIndexerSpec::new(IRATIO as u32, IDIM as u32)
                    .unwrap()
                    .cap_blocks(IROWS)
            }

            fn open() -> Result<Self, EngError> {
                let ctx = CudaContext::new()?;
                let stream = ctx.stream()?;
                let wq = synth_q8_0_weight(&ctx, "attn_q", 2 * HQ * HD, HIDDEN, 11, 0.0015)?;
                let wk = synth_q8_0_weight(&ctx, "attn_k", HKV * HD, HIDDEN, 23, 0.0015)?;
                let wv = synth_q8_0_weight(&ctx, "attn_v", HKV * HD, HIDDEN, 37, 0.0015)?;
                let wo = synth_q8_0_weight(&ctx, "attn_output", HIDDEN, HQ * HD, 53, 0.0005)?;
                let wi_q = synth_q8_0_weight(&ctx, "attn_index_q", IH * IDIM, HIDDEN, 67, 0.0015)?;
                let wi_k = synth_q8_0_weight(&ctx, "attn_index_k", IDIM, HIDDEN, 79, 0.0015)?;
                let mut rng = 97u64;
                let qn: Vec<f32> = (0..HD).map(|_| 1.0 + 0.1 * lcg_next(&mut rng)).collect();
                let kn: Vec<f32> = (0..HD).map(|_| 1.0 + 0.1 * lcg_next(&mut rng)).collect();
                let iqn: Vec<f32> = (0..IDIM).map(|_| 1.0 + 0.1 * lcg_next(&mut rng)).collect();
                let ikn: Vec<f32> = (0..IDIM).map(|_| 1.0 + 0.1 * lcg_next(&mut rng)).collect();
                let inv: Vec<f32> = (0..ROT_DIMS / 2)
                    .map(|i| 10000.0_f32.powf(-((2 * i) as f32) / ROT_DIMS as f32))
                    .collect();
                let host_inputs: Vec<f32> = (0..IROWS * HIDDEN)
                    .map(|_| 0.5 * lcg_next(&mut rng))
                    .collect();
                let (ld, width, cap) = (Self::ld(), Self::width(), Self::cap_blocks());
                let sm_count = ctx.device_multiprocessors()?;
                Ok(Self {
                    wq,
                    wk,
                    wv,
                    wo,
                    wi_q,
                    wi_k,
                    q_norm: ctx.upload(&le_f32(&qn))?,
                    k_norm: ctx.upload(&le_f32(&kn))?,
                    iq_norm: ctx.upload(&le_f32(&iqn))?,
                    ik_norm: ctx.upload(&le_f32(&ikn))?,
                    inv_freq: ctx.upload(&le_f32(&inv))?,
                    in_f32: ctx.allocate(IROWS * HIDDEN * F32)?,
                    in_q8: ctx.allocate(q8(HIDDEN, IROWS))?,
                    proj: ctx.allocate(IROWS * ld * F32)?,
                    query: ctx.allocate(IROWS * width * F32)?,
                    att_f32: ctx.allocate(IROWS * width * F32)?,
                    att_q8: ctx.allocate(q8(width, IROWS))?,
                    part: ctx.allocate(CPF_ATTN_PART_CAP)?,
                    out: ctx.allocate(IROWS * HIDDEN * F32)?,
                    iq: ctx.allocate(IROWS * IH * IDIM * F32)?,
                    iscores: ctx.allocate(IROWS * cap * F32)?,
                    ichosen: ctx.allocate(IROWS * (IBUDGET / IRATIO) * 4)?,
                    ikeys: ctx.allocate(cap * IDIM * F32)?,
                    irings: ctx.allocate(IRATIO * IDIM * F32)?,
                    iqn,
                    ikn,
                    product_q8: ctx.allocate(gemm_q_act_bytes(width, IROWS)?)?,
                    fixup: ctx.allocate(gemm_q_fixup_bytes_for_sm(sm_count)?)?,
                    empty: CudaWeights::from_weights(Vec::new())?,
                    ctx,
                    stream,
                    host_inputs,
                })
            }

            fn layer(&self) -> Attend<'_> {
                Attend {
                    q: &self.wq,
                    k: &self.wk,
                    v: &self.wv,
                    o: &self.wo,
                    sinks: None,
                    norms: Some((
                        self.q_norm.range(0, HD * F32).unwrap(),
                        self.k_norm.range(0, HD * F32).unwrap(),
                    )),
                    heads: HQ,
                    kv_heads: HKV,
                    head_dim: HD,
                    scale: 1.0 / (HD as f32).sqrt(),
                    eps: 1e-6,
                    rot_dims: ROT_DIMS,
                    freq_base: 10000.0,
                    row_splits: 64,
                }
            }

            fn dims() -> IndexerDims {
                IndexerDims::new(
                    IH as u32,
                    IDIM as u32,
                    IRATIO as u32,
                    IBUDGET as u32,
                    ROT_DIMS as u32,
                    10000.0,
                    1e-6,
                )
                .unwrap()
            }

            fn indexer(&self) -> IndexerAttend<'_> {
                IndexerAttend {
                    query: &self.wi_q,
                    key: &self.wi_k,
                    q_norm: self.iq_norm.range(0, IDIM * F32).unwrap(),
                    k_norm: self.ik_norm.range(0, IDIM * F32).unwrap(),
                }
            }

            fn io(&self) -> StepIo<'_> {
                StepIo {
                    family: "sparse_seam_test",
                    ctx: &self.ctx,
                    stream: &self.stream,
                    weights: &self.empty,
                    derived: None,
                    product_q8: &self.product_q8,
                    fixup: &self.fixup,
                    exact: false,
                }
            }

            fn rows(&self, scored: bool) -> AttendRows<'_> {
                AttendRows {
                    input: Rows::both(&self.in_q8, &self.in_f32),
                    proj: &self.proj,
                    query: &self.query,
                    attended: Rows::both(&self.att_q8, &self.att_f32),
                    part: &self.part,
                    inv_freq: &self.inv_freq,
                    indexer: scored.then_some(IndexerRows {
                        queries: &self.iq,
                        scores: &self.iscores,
                        chosen: &self.ichosen,
                    }),
                    out: &self.out,
                    q8: None,
                }
            }

            fn keys(&self) -> IndexerCache<'_> {
                IndexerCache {
                    spec: QsaIndexerSpec::new(IRATIO as u32, IDIM as u32).unwrap(),
                    keys: &self.ikeys,
                    rings: &self.irings,
                    ring_off: 0,
                }
            }

            /// One read of `n` rows from the start of a fresh cache. `dims` is `None` for the
            /// dense read of the same rows, `Some` for the shared sparse read.
            fn run(
                &self,
                cache: &Cache<'_>,
                n: usize,
                dims: Option<IndexerDims>,
            ) -> Result<Vec<f32>, EngError> {
                self.in_f32.write_at_enqueue(
                    &self.stream,
                    0,
                    &le_f32(&self.host_inputs[..n * HIDDEN]),
                )?;
                let io = self.io();
                if io.reads_q8(&self.wq, self.rows(dims.is_some()).input, n) {
                    self.ctx.quantize_q8_1(
                        &self.stream,
                        QuantizeCall {
                            x: self.in_f32.range(0, n * HIDDEN * F32)?,
                            y: self.in_q8.range(0, q8(HIDDEN, n))?,
                            k: HIDDEN,
                            ncols: n,
                        },
                    )?;
                }
                let sm_count = self.ctx.device_multiprocessors()?;
                match dims {
                    Some(dims) => mix_sparse(
                        &io,
                        &self.layer(),
                        &self.indexer(),
                        dims,
                        &self.rows(true),
                        *cache,
                        self.keys(),
                        n,
                        At::Chunk { p0: 0, sm_count },
                    )?,
                    None => mix(
                        &io,
                        &self.layer(),
                        &self.rows(false),
                        *cache,
                        n,
                        At::Chunk { p0: 0, sm_count },
                    )?,
                }
                self.stream.synchronize()?;
                let mut bytes = vec![0u8; n * HIDDEN * F32];
                self.out.read_at(&self.stream, 0, &mut bytes)?;
                Ok(from_le_f32(&bytes))
            }

            fn projection(&self, n: usize) -> Result<Vec<f32>, EngError> {
                let mut bytes = vec![0u8; n * Self::ld() * F32];
                self.proj.read_at(&self.stream, 0, &mut bytes)?;
                Ok(from_le_f32(&bytes))
            }

            /// The blocks the shared host math selects for row `t`, from the projection row the
            /// device wrote: the indexer's query columns of that row, and the indexer's key
            /// columns of every row up to `t` as the per-position raw keys. This is the reference
            /// the device's `chosen` must equal — it re-runs the rope, the pooling, the scores
            /// and the top-k on the CPU, so a wrong column offset or a wrong norm on the device
            /// changes the answer.
            fn host_blocks(
                &self,
                proj: &[f32],
                t: usize,
                dims: IndexerDims,
                budget_blocks: usize,
            ) -> Result<Vec<usize>, EngError> {
                let ld = Self::ld();
                let (idx_off, idx_q, idx_k) = (2 * HQ * HD + 2 * HKV * HD, IH * IDIM, IDIM);
                let row = &proj[t * ld..(t + 1) * ld];
                let ip = &row[idx_off..idx_off + idx_q];
                let mut ik = Vec::with_capacity((t + 1) * idx_k);
                for p in 0..=t {
                    let at = p * ld + idx_off + idx_q;
                    ik.extend_from_slice(&proj[at..at + idx_k]);
                }
                let receipt = crate::family::step::indexer::select(
                    dims, ip, &self.iqn, &ik, &self.ikn, t as u32,
                )?;
                let ratio = dims.ratio as usize;
                let completed = (t + 1) / ratio;
                let keep = budget_blocks.min(completed);
                let mut blocks: Vec<usize> = Vec::new();
                for pos in receipt.positions {
                    let b = pos / ratio;
                    if b < completed && !blocks.contains(&b) {
                        blocks.push(b);
                    }
                    if blocks.len() == keep {
                        break;
                    }
                }
                // The kernel's ordered compaction emits the chosen blocks in ascending index
                // (`qsa_select` walks the blocks in order after the radix select); the score order
                // only decides which blocks are in the set.
                blocks.sort_unstable();
                Ok(blocks)
            }

            fn chosen(&self, n: usize, blocks: usize) -> Result<Vec<i32>, EngError> {
                let mut bytes = vec![0u8; n * blocks * 4];
                self.ichosen.read_at(&self.stream, 0, &mut bytes)?;
                Ok(le_i32(&bytes))
            }
        }

        fn fresh_cache(ctx: &CudaContext, rows: usize) -> DeviceBuffer {
            ctx.upload(&vec![0u8; plane_bytes(rows, HKV, HD, false)])
                .unwrap()
        }

        #[test]
        fn cuda_qwen4_sparse_visit_executes_and_matches_the_dense_read() {
            if !device_present("step::attend sparse seam at Qwen4 geometry") {
                return;
            }
            let rig = Sparse::open().unwrap();
            let rows = IRATIO * 2; // eight positions: two complete indexer blocks
            let (k, v) = (fresh_cache(&rig.ctx, rows), fresh_cache(&rig.ctx, rows));
            let dense = rig
                .run(
                    &Cache {
                        slot: 0,
                        k: &k,
                        v: &v,
                        rows,
                        window: None,
                        ring: 0,
                    },
                    rows,
                    None,
                )
                .unwrap();
            // The selection covers every complete block here, so the sparse read must reach the
            // same keys as the dense one: the comparison proves the seam's row layout and the
            // fused-gate offsets.
            let (k2, v2) = (fresh_cache(&rig.ctx, rows), fresh_cache(&rig.ctx, rows));
            let sparse = rig
                .run(
                    &Cache {
                        slot: 0,
                        k: &k2,
                        v: &v2,
                        rows,
                        window: None,
                        ring: 0,
                    },
                    rows,
                    Some(Sparse::dims()),
                )
                .unwrap();
            let (cos, rel, diff) = parity_metrics(&sparse, &dense);
            assert!(
                cos > 0.9999 && rel < 2e-3 && diff < 5e-2,
                "sparse vs dense at Qwen4 geometry: cos={cos:.6} rel_l2={rel:.6} max_diff={diff:.6}"
            );
        }

        #[test]
        fn cuda_qwen4_sparse_visit_selects_the_blocks_its_indexer_scores() {
            if !device_present("step::attend sparse selection at Qwen4 geometry") {
                return;
            }
            let rig = Sparse::open().unwrap();
            let rows = IROWS; // twelve positions: three complete indexer blocks
            // Two blocks of budget against three complete blocks: the read must drop exactly the
            // block its indexer ranks last, which is where a wrong indexer column offset, a wrong
            // norm or a wrong score shows up.
            let mut dims = Sparse::dims();
            dims.budget = 2 * IRATIO as u32;
            let budget_blocks = 2;
            let (k, v) = (fresh_cache(&rig.ctx, rows), fresh_cache(&rig.ctx, rows));
            rig.run(
                &Cache {
                    slot: 0,
                    k: &k,
                    v: &v,
                    rows,
                    window: None,
                    ring: 0,
                },
                rows,
                Some(dims),
            )
            .unwrap();
            let proj = rig.projection(rows).unwrap();
            let chosen = rig.chosen(rows, budget_blocks).unwrap();
            for t in 0..rows {
                let completed = (t + 1) / IRATIO;
                let take = budget_blocks.min(completed);
                let host = rig.host_blocks(&proj, t, dims, budget_blocks).unwrap();
                let device: Vec<usize> = chosen[t * budget_blocks..t * budget_blocks + take]
                    .iter()
                    .map(|&b| b as usize)
                    .collect();
                assert_eq!(
                    device, host,
                    "row {t}: the device selected blocks {device:?}, the shared host math {host:?}"
                );
                if completed > budget_blocks {
                    assert!(take == budget_blocks, "row {t} must keep a full budget");
                }
            }
        }

        #[test]
        fn cuda_qwen4_sparse_visit_restricts_to_its_budget() {
            if !device_present("step::attend sparse budget at Qwen4 geometry") {
                return;
            }
            let rig = Sparse::open().unwrap();
            let rows = IROWS;
            let (k, v) = (fresh_cache(&rig.ctx, rows), fresh_cache(&rig.ctx, rows));
            let all = rig
                .run(
                    &Cache {
                        slot: 0,
                        k: &k,
                        v: &v,
                        rows,
                        window: None,
                        ring: 0,
                    },
                    rows,
                    None,
                )
                .unwrap();
            let mut one_block = Sparse::dims();
            one_block.budget = IRATIO as u32;
            // Poison the selection buffer: it is zero-allocated at open and block 0 is a valid
            // answer, so an unwritten slot and "block 0" are indistinguishable below otherwise.
            rig.ichosen
                .write_at_enqueue(&rig.stream, 0, &poisoned_blocks(IROWS * (IBUDGET / IRATIO)))
                .expect("poison the selection buffer");
            let (k2, v2) = (fresh_cache(&rig.ctx, rows), fresh_cache(&rig.ctx, rows));
            let kept = rig
                .run(
                    &Cache {
                        slot: 0,
                        k: &k2,
                        v: &v2,
                        rows,
                        window: None,
                        ring: 0,
                    },
                    rows,
                    Some(one_block),
                )
                .unwrap();
            assert!(
                kept.iter().all(|v| v.is_finite()),
                "the budgeted read must produce finite rows"
            );
            // The last row has seen all three blocks; a one-block budget keeps exactly the block
            // its indexer ranks first, and drops the other two. The identity of the kept block is
            // asserted, not just "the row differs": a read that picked the wrong block would also
            // differ from the unfiltered row.
            let proj = rig.projection(rows).unwrap();
            let host_one = rig
                .host_blocks(&proj, rows - 1, one_block, 1)
                .expect("host selection of one block");
            assert_eq!(
                host_one.len(),
                1,
                "one block of budget at three blocks seen"
            );
            let chosen = rig.chosen(rows, 1).unwrap();
            assert!(
                chosen[rows - 1] >= 0,
                "the last row must have a written selection, not the poisoned slot"
            );
            assert_eq!(
                chosen[rows - 1] as usize,
                host_one[0],
                "the kept block of the last row must be the one the indexer ranks first"
            );
            let last = (rows - 1) * HIDDEN;
            let differs = kept[last..]
                .iter()
                .zip(&all[last..])
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                differs > 1e-3,
                "a one-block budget must not reproduce the read over three blocks"
            );
        }
    }

    #[test]
    fn shared_step_kv_transform_resolution_promotes_qualified_capabilities_and_fails_closed() {
        use crate::family::kv_format::KvTransformMeta;

        // Hadamard INT8 is opt-in everywhere: no receipt qualifies FWHT_Q8_D256 for automatic
        // promotion, so an unset variable or `auto` stays on the plain (none) transform even on
        // qualified discrete Ampere+ rotary Int8G32 geometry.
        for raw in [None, Some("auto")] {
            assert_eq!(
                resolve_step_kv_transform(raw, true, true, 16, 2, 256, false, false, true).unwrap(),
                KvTransformMeta::NONE
            );
            // Unqualified hardware, format, geometry, or incompatible features stay NONE safely.
            assert_eq!(
                resolve_step_kv_transform(raw, false, true, 16, 2, 256, false, false, true)
                    .unwrap(),
                KvTransformMeta::NONE
            );
            assert_eq!(
                resolve_step_kv_transform(raw, true, false, 16, 2, 256, false, false, true)
                    .unwrap(),
                KvTransformMeta::NONE
            );
            assert_eq!(
                resolve_step_kv_transform(raw, true, true, 16, 4, 256, false, false, true).unwrap(),
                KvTransformMeta::NONE
            );
            assert_eq!(
                resolve_step_kv_transform(raw, true, true, 16, 2, 256, true, false, true).unwrap(),
                KvTransformMeta::NONE
            );
            assert_eq!(
                resolve_step_kv_transform(raw, true, true, 16, 2, 256, false, true, true).unwrap(),
                KvTransformMeta::NONE
            );
        }

        // Explicit rollback disables everywhere, even on qualified configs.
        for rollback in ["0", "none", "off", "false", ""] {
            assert_eq!(
                resolve_step_kv_transform(
                    Some(rollback),
                    true,
                    true,
                    16,
                    2,
                    256,
                    false,
                    false,
                    true
                )
                .unwrap(),
                KvTransformMeta::NONE
            );
        }

        // Explicit opt-in enables on compatible paths (including group=4 and non-Ampere) while
        // enforcing mandatory admission checks.
        for opt_in in ["1", "on", "true", "q8_dh256"] {
            assert_eq!(
                resolve_step_kv_transform(Some(opt_in), true, true, 16, 2, 256, false, false, true)
                    .unwrap(),
                KvTransformMeta::FWHT_Q8_D256
            );
            assert_eq!(
                resolve_step_kv_transform(Some(opt_in), false, true, 8, 2, 256, false, false, true)
                    .unwrap(),
                KvTransformMeta::FWHT_Q8_D256
            );
        }

        // Reject F16, unsupported sub-byte research carriers, dormant recall, sparse indexers,
        // mismatched geometry, and unknown values fail-closed.
        assert!(
            resolve_step_kv_transform(
                Some("q8_dh256"),
                true,
                false,
                16,
                2,
                256,
                false,
                false,
                true
            )
            .is_err()
        );
        assert!(
            resolve_step_kv_transform(Some("1"), true, false, 16, 2, 256, false, false, true)
                .is_err()
        );
        assert!(
            resolve_step_kv_transform(
                Some("q4_sym_dh256"),
                true,
                true,
                16,
                2,
                256,
                false,
                false,
                true
            )
            .is_err()
        );
        assert!(
            resolve_step_kv_transform(Some("q8_dh128"), true, true, 16, 2, 256, false, false, true)
                .is_err()
        );
        assert!(
            resolve_step_kv_transform(Some("q8_dh256"), true, true, 16, 2, 128, false, false, true)
                .is_err()
        );
        assert!(
            resolve_step_kv_transform(Some("1"), true, true, 16, 2, 128, false, false, true)
                .is_err()
        );
        assert!(
            resolve_step_kv_transform(Some("q8_dh256"), true, true, 12, 2, 256, false, false, true)
                .is_err()
        );
        assert!(
            resolve_step_kv_transform(Some("q8_dh256"), true, true, 16, 2, 256, true, false, true)
                .is_err()
        );
        assert!(
            resolve_step_kv_transform(Some("q8_dh256"), true, true, 16, 2, 256, false, true, true)
                .is_err()
        );
        assert!(
            resolve_step_kv_transform(
                Some("invalid_mode"),
                true,
                true,
                16,
                2,
                256,
                false,
                false,
                true
            )
            .is_err()
        );
    }

    #[test]
    fn ungated_step_refuses_a_hadamard_transform_at_open() {
        use crate::family::kv_format::{KvPlanePair, KvTransformMeta};

        // The refusal names its cause on the unpacked path and on a packed pair alike.
        let err = resolve_step_kv_transform(
            Some("q8_dh256"),
            true,
            true,
            16,
            2,
            256,
            false,
            false,
            false,
        )
        .expect_err("an ungated step does not take a Hadamard transform");
        assert!(
            format!("{err:?}").contains("requires gated attention projections"),
            "{err:?}"
        );
        let err = admit_step_kv_transform_for_pair(
            KvTransformMeta::FWHT_D256_SINK4_F16,
            KvPlanePair::INT4_SYM_G32,
            16,
            2,
            256,
            false,
            false,
            false,
        )
        .expect_err("a packed pair needs gated projections for a Hadamard transform");
        assert!(
            format!("{err:?}").contains("requires gated attention projections"),
            "{err:?}"
        );
        // No transform keeps the untransformed path open for an ungated step.
        assert_eq!(
            resolve_step_kv_transform(Some("0"), true, true, 16, 2, 256, false, false, false)
                .unwrap(),
            KvTransformMeta::NONE
        );
        assert!(
            admit_step_kv_transform_for_pair(
                KvTransformMeta::NONE,
                KvPlanePair::INT4_SYM_G32,
                16,
                2,
                256,
                false,
                false,
                false,
            )
            .is_ok()
        );
    }

    #[test]
    fn without_shared_kv_omits_k_v_and_k_norm_only_when_enabled() {
        let kept: Vec<String> = without_shared_kv(tensors("blk.7", true), false).collect();
        assert!(kept.contains(&"blk.7.attn_k.weight".to_owned()));
        assert!(kept.contains(&"blk.7.attn_k_norm.weight".to_owned()));
        assert!(kept.contains(&"blk.7.attn_v.weight".to_owned()));

        let shared: Vec<String> = without_shared_kv(tensors("blk.7", true), true).collect();
        assert_eq!(
            shared,
            vec![
                "blk.7.attn_q.weight",
                "blk.7.attn_output.weight",
                "blk.7.attn_q_norm.weight",
            ]
        );
    }

    #[test]
    fn split_partial_bytes_and_active_gate_match_boundaries() {
        assert_eq!(split_partial_bytes(64, 8, 32, 512).unwrap(), 33_685_504);
        assert_eq!(split_partial_bytes(64, 32, 8, 512).unwrap(), 33_685_504);
        assert!(split_partial_bytes(usize::MAX, 8, 32, 512).is_err());

        assert!(!split_active(false, true, true, 64, 64, 128));
        assert!(split_active(false, true, true, 64, 65, 128));
        assert!(split_active(false, true, true, usize::MAX, 1, 128));
        assert!(!split_active(true, true, true, 256, 1, 128));
        assert!(!split_active(false, false, true, 256, 1, 128));
        assert!(!split_active(false, true, false, 256, 1, 128));
    }
}
