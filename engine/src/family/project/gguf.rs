//! Host projections from checked GGUF tensor ranges. Weight chunks stay packed,
//! and scratch storage is reused across projections.

use std::collections::{HashMap, VecDeque};
use std::sync::Arc;

use crate::{
    EngError,
    family::math::{dot, dot_lanes},
    weights::{GgufHeader, GgufType, GgufWeights, dequantize_into},
};

use super::Projector;

const CHUNK_BYTES: usize = 16 << 20;

/// One stored matrix: `rows x cols` in projection orientation
/// (`y = x . W^T`), still quantized in the file.
#[derive(Debug, Clone)]
pub(crate) struct GgufMatrix {
    name: String,
    ty: GgufType,
    rows: usize,
    cols: usize,
    row_bytes: usize,
}

impl GgufMatrix {
    #[cfg(any(
        all(feature = "native-cuda", target_os = "linux"),
        all(feature = "native-metal", target_os = "macos", target_arch = "aarch64")
    ))]
    pub(crate) fn name(&self) -> &str {
        &self.name
    }

    /// `(rows, cols)` of the matrix, for a device loader that stages it as stored.
    #[cfg(any(
        all(feature = "native-cuda", target_os = "linux"),
        all(feature = "native-metal", target_os = "macos", target_arch = "aarch64")
    ))]
    pub(crate) fn shape(&self) -> (usize, usize) {
        (self.rows, self.cols)
    }

    pub(crate) fn new(
        header: &GgufHeader,
        name: &str,
        rows: usize,
        cols: usize,
    ) -> Result<Self, EngError> {
        let tensor = header
            .tensor(name)
            .ok_or_else(|| bad(format!("tensor {name} is missing")))?;
        let dims = tensor.dims();
        // AtomicChat GGUF stores a fixed four-dimensional record with trailing
        // unit extents even for vectors and matrices (`ggml_n_dims`-style
        // callers trim them; the raw header reader keeps them).  Accept only
        // those unit extensions so a genuinely higher-rank tensor still fails.
        if rows == 0
            || cols == 0
            || dims.is_empty()
            || dims[0] != cols as u64
            || dims.get(1).copied().unwrap_or(1) != rows as u64
            || dims.iter().skip(2).any(|&dim| dim != 1)
        {
            return Err(bad(format!(
                "tensor {name} must be {rows}x{cols}, found {dims:?}"
            )));
        }
        let ty = tensor.ggml_type();
        // Scaled NVFP4 needs a separate tensor scale, which this adapter cannot apply.
        if ty == GgufType::Nvfp4 || dequantize_into(ty, &[], &mut []).is_err() {
            return Err(bad(format!(
                "tensor {name}: unsupported host type {}",
                ty.name()
            )));
        }
        let block = ty.block_elems() as usize;
        if !cols.is_multiple_of(block) {
            return Err(bad(format!("tensor {name} has ragged rows")));
        }
        let row_bytes = (cols / block)
            .checked_mul(ty.block_bytes() as usize)
            .ok_or_else(|| bad(format!("tensor {name} row size overflows")))?;
        if row_bytes > CHUNK_BYTES
            || (row_bytes as u64).checked_mul(rows as u64) != Some(tensor.byte_len())
        {
            return Err(bad(format!("tensor {name} has an invalid host row size")));
        }
        Ok(Self {
            name: name.into(),
            ty,
            rows,
            cols,
            row_bytes,
        })
    }
}

/// Bounded host-RAM cache of dequantized embedding rows (`0 B` VRAM).
///
/// This cache binds to a single tensor name within its owning `GgufProjector` (which owns one
/// `Arc<GgufWeights>`). Any tensor-name change clears all cached and pinned rows, so different
/// models or tensors can never alias. Pinned rows (such as DFlash2's `mask_token_id`) survive FIFO
/// eviction. Unpinned rows stay strictly capped at `cap` entries (`cap * hidden * 4 B`).
struct EmbedRowCache {
    cap: usize,
    table_name: Option<String>,
    pinned: HashMap<u32, Box<[f32]>>,
    entries: HashMap<u32, Box<[f32]>>,
    order: VecDeque<u32>,
    hits: u64,
    misses: u64,
}

impl EmbedRowCache {
    fn new(cap: usize) -> Self {
        Self {
            cap,
            table_name: None,
            pinned: HashMap::new(),
            entries: HashMap::with_capacity(cap.min(1024)),
            order: VecDeque::with_capacity(cap.min(1024)),
            hits: 0,
            misses: 0,
        }
    }

    fn bind_table(&mut self, name: &str) {
        if self.table_name.as_deref() != Some(name) {
            self.pinned.clear();
            self.entries.clear();
            self.order.clear();
            self.table_name = Some(name.to_owned());
        }
    }

    fn get(&mut self, id: u32) -> Option<&[f32]> {
        if let Some(row) = self.pinned.get(&id) {
            self.hits = self.hits.saturating_add(1);
            return Some(row);
        }
        if let Some(row) = self.entries.get(&id) {
            self.hits = self.hits.saturating_add(1);
            return Some(row);
        }
        self.misses = self.misses.saturating_add(1);
        None
    }

    fn insert(&mut self, id: u32, row: Box<[f32]>) {
        if self.cap == 0 || self.pinned.contains_key(&id) || self.entries.contains_key(&id) {
            return;
        }
        while self.entries.len() >= self.cap {
            let Some(evict) = self.order.pop_front() else {
                break;
            };
            self.entries.remove(&evict);
        }
        self.entries.insert(id, row);
        self.order.push_back(id);
    }

    fn pin(&mut self, id: u32, row: Box<[f32]>) {
        self.entries.remove(&id);
        self.pinned.insert(id, row);
    }
}

/// Portable projector for dense GGUF matrices and embedding rows.
pub(crate) struct GgufProjector {
    weights: Arc<GgufWeights>,
    raw: Vec<u8>,
    row: Vec<f32>,
    row_cache: Option<EmbedRowCache>,
    /// Threads of [`Projector::linear_rows`]. One projects on the calling thread.
    workers: usize,
}

impl GgufProjector {
    pub(crate) fn new(weights: Arc<GgufWeights>) -> Self {
        Self {
            weights,
            raw: Vec::new(),
            row: Vec::new(),
            row_cache: None,
            workers: 1,
        }
    }

    /// Splits every [`Projector::linear_rows`] projection over at most `workers` threads.
    ///
    /// TODO(proj-split): `row_spans` and this builder's join are `host_rows::RowSplit` and
    /// `in_parts` written a second time. Fold them at the second caller that splits stored
    /// rows.
    pub(crate) fn with_workers(mut self, workers: usize) -> Self {
        self.workers = workers.max(1);
        self
    }

    /// Enables a bounded host-RAM cache of up to `cap` dequantized embedding rows (`0 B` VRAM).
    pub(crate) fn with_row_cache(mut self, cap: usize) -> Self {
        self.row_cache = Some(EmbedRowCache::new(cap));
        self
    }

    /// Preloads and permanently pins `id` in the host row cache (a no-op with caching disabled).
    pub(crate) fn pin_row(&mut self, table: &GgufMatrix, id: u32) -> Result<(), EngError> {
        let Some(cache) = self.row_cache.as_mut() else {
            return Ok(());
        };
        cache.bind_table(&table.name);
        if cache.pinned.contains_key(&id) {
            return Ok(());
        }
        let row = id as usize;
        if row >= table.rows {
            return Err(EngError::BadRequest(format!(
                "gguf embedding: token {id} is out of range"
            )));
        }
        self.read_rows(table, row, 1)?;
        let mut decoded = vec![0.0f32; table.cols];
        dequantize_into(table.ty, &self.raw, &mut decoded)?;
        if let Some(cache) = self.row_cache.as_mut() {
            cache.pin(id, decoded.into_boxed_slice());
        }
        Ok(())
    }

    /// Returns `(hits, misses)` recorded by the host embedding row cache.
    #[cfg_attr(
        not(test),
        allow(dead_code, reason = "host embed cache telemetry inspected in tests")
    )]
    pub(crate) fn row_cache_stats(&self) -> (u64, u64) {
        self.row_cache
            .as_ref()
            .map_or((0, 0), |c| (c.hits, c.misses))
    }

    fn read_rows(
        &mut self,
        weight: &GgufMatrix,
        first: usize,
        count: usize,
    ) -> Result<(), EngError> {
        self.raw.resize(count * weight.row_bytes, 0);
        self.weights.read_range(
            &weight.name,
            first as u64 * weight.row_bytes as u64,
            &mut self.raw,
        )
    }
}

impl GgufProjector {
    /// Projects one expert slice of a stacked GGUF tensor against `x`.
    ///
    /// `slice` carries the checked shard and byte range from the shared
    /// [`crate::weights::GgufExpertIndex`]. `rows` and `cols` are the view's projection shape
    /// (`y = x . W^T`). This method reads the bytes directly from the slice and dequantizes them
    /// row by row through the shared GGUF dequantizer.
    pub(crate) fn expert_slice_linear(
        &mut self,
        slice: &crate::weights::ExpertSlice<'_>,
        rows: usize,
        cols: usize,
        x: &[f32],
    ) -> Result<Vec<f32>, EngError> {
        if x.len() != cols || rows == 0 || cols == 0 {
            return Err(bad(format!(
                "tensor {}: expert projection takes {cols} inputs for {rows} rows, got {}",
                slice.name,
                x.len()
            )));
        }
        let block = slice.ty.block_elems() as usize;
        if !cols.is_multiple_of(block) {
            return Err(bad(format!(
                "tensor {}: ragged expert rows for {}",
                slice.name,
                slice.ty.name()
            )));
        }
        let row_bytes = (cols / block)
            .checked_mul(slice.ty.block_bytes() as usize)
            .ok_or_else(|| bad(format!("tensor {}: row size overflows", slice.name)))?;
        let len = usize::try_from(slice.file_range.end - slice.file_range.start)
            .map_err(|_| bad(format!("tensor {}: slice size overflows", slice.name)))?;
        if row_bytes > CHUNK_BYTES || row_bytes.checked_mul(rows).is_none_or(|want| want != len) {
            return Err(bad(format!(
                "tensor {}: expert slice of {len} bytes does not match {rows}x{cols}",
                slice.name
            )));
        }
        self.raw.resize(len, 0);
        self.weights.read_file_ranges(&mut [(
            slice.shard,
            slice.file_range.start,
            &mut self.raw,
        )])?;
        let mut out = Vec::new();
        out.try_reserve_exact(rows)
            .map_err(|error| EngError::MemoryPlan(error.to_string()))?;
        out.resize(rows, 0.0);
        self.row.resize(cols, 0.0);
        for (bytes, value) in self.raw.chunks_exact(row_bytes).zip(&mut out) {
            dequantize_into(slice.ty, bytes, &mut self.row)?;
            *value = dot(x, &self.row)?;
        }
        Ok(out)
    }
}

impl Projector for GgufProjector {
    type Weight = GgufMatrix;

    fn linear(&mut self, weight: &GgufMatrix, x: &[f32]) -> Result<Vec<f32>, EngError> {
        if x.len() != weight.cols {
            return Err(EngError::BadRequest(format!(
                "gguf projection: {} takes {} inputs, got {}",
                weight.name,
                weight.cols,
                x.len()
            )));
        }
        let mut result = Vec::new();
        result
            .try_reserve_exact(weight.rows)
            .map_err(|error| EngError::MemoryPlan(error.to_string()))?;
        result.resize(weight.rows, 0.0);
        let chunk_rows = CHUNK_BYTES / weight.row_bytes;
        for (chunk, out) in result.chunks_mut(chunk_rows).enumerate() {
            self.read_rows(weight, chunk * chunk_rows, out.len())?;
            if weight.ty == GgufType::Q4K {
                crate::kernels::expert_cpu::q4k_matvec(&self.raw, out.len(), weight.cols, x, out)
                    .map_err(|error| bad(format!("tensor {}: {error:?}", weight.name)))?;
                continue;
            }
            self.row.resize(weight.cols, 0.0);
            for (bytes, value) in self.raw.chunks_exact(weight.row_bytes).zip(out) {
                dequantize_into(weight.ty, bytes, &mut self.row)?;
                *value = dot(x, &self.row)?;
            }
        }
        Ok(result)
    }

    fn linear_rows(
        &mut self,
        weight: &GgufMatrix,
        xs: &[Vec<f32>],
    ) -> Result<Vec<Vec<f32>>, EngError> {
        if let Some(x) = xs.first()
            && x.len() != weight.cols
        {
            return Err(EngError::BadRequest(format!(
                "gguf projection: {} takes {} inputs, got {}",
                weight.name,
                weight.cols,
                x.len()
            )));
        }
        let weights = Arc::clone(&self.weights);
        let spans = row_spans(weight.rows, self.workers);
        let projected = if spans.len() == 1 {
            vec![project_rows(&weights, weight, xs, 0, weight.rows)?]
        } else {
            std::thread::scope(|scope| {
                let workers: Vec<_> = spans
                    .iter()
                    .map(|&(first, rows)| {
                        let weights = Arc::clone(&weights);
                        scope.spawn(move || project_rows(&weights, weight, xs, first, rows))
                    })
                    .collect();
                workers
                    .into_iter()
                    .map(|worker| {
                        worker.join().unwrap_or_else(|_| {
                            Err(bad(format!(
                                "tensor {}: a projection worker panicked",
                                weight.name
                            )))
                        })
                    })
                    .collect::<Result<Vec<_>, EngError>>()
            })?
        };
        // `[span][token][row]` becomes `[token][row]`.
        let mut out = vec![vec![0f32; weight.rows]; xs.len()];
        for (rows, &(first, _)) in projected.iter().zip(&spans) {
            for (token, values) in rows.iter().enumerate() {
                out[token][first..first + values.len()].copy_from_slice(values);
            }
        }
        Ok(out)
    }

    fn expert_linear(
        &mut self,
        _stack: &GgufMatrix,
        _expert: u32,
        _x: &[f32],
    ) -> Result<Vec<f32>, EngError> {
        Err(EngError::BadRequest(
            "dense GGUF projections do not have experts".into(),
        ))
    }

    fn rows(&mut self, table: &GgufMatrix, wanted: &[u32]) -> Result<Vec<f32>, EngError> {
        let mut out = Vec::new();
        let values = wanted
            .len()
            .checked_mul(table.cols)
            .ok_or_else(|| EngError::MemoryPlan("gguf embedding size overflows".into()))?;
        out.try_reserve_exact(values)
            .map_err(|error| EngError::MemoryPlan(error.to_string()))?;
        if let Some(cache) = self.row_cache.as_mut() {
            cache.bind_table(&table.name);
        }
        for &id in wanted {
            let row = id as usize;
            if row >= table.rows {
                return Err(EngError::BadRequest(format!(
                    "gguf embedding: token {id} is out of range"
                )));
            }
            if let Some(cache) = self.row_cache.as_mut()
                && let Some(cached) = cache.get(id)
            {
                out.extend_from_slice(cached);
                continue;
            }
            self.read_rows(table, row, 1)?;
            let start = out.len();
            out.resize(start + table.cols, 0.0);
            dequantize_into(table.ty, &self.raw, &mut out[start..])?;
            if let Some(cache) = self.row_cache.as_mut() {
                cache.insert(id, out[start..].to_vec().into_boxed_slice());
            }
        }
        Ok(out)
    }
}

fn bad(message: String) -> EngError {
    EngError::Checkpoint(format!("gguf projection: {message}"))
}

/// Contiguous row ranges of `rows` over `workers` threads, each one nonempty.
fn row_spans(rows: usize, workers: usize) -> Vec<(usize, usize)> {
    let workers = workers.min(rows);
    (0..workers)
        .map(|worker| {
            let first = rows * worker / workers;
            (first, rows * (worker + 1) / workers - first)
        })
        .collect()
}

/// `y[t][r] = xs[t] · W[first + r]`: `rows` stored rows, each read and dequantized once.
/// Tokens are tiled so one tile of activations stays cached across the rows of a chunk.
fn project_rows(
    weights: &GgufWeights,
    weight: &GgufMatrix,
    xs: &[Vec<f32>],
    first: usize,
    rows: usize,
) -> Result<Vec<Vec<f32>>, EngError> {
    const TOKENS: usize = 16;
    let cols = weight.cols;
    let tile = TOKENS.min(xs.len());
    let chunk_rows = (CHUNK_BYTES / weight.row_bytes).min(rows);
    let mut out = vec![vec![0f32; rows]; xs.len()];
    let mut packed = vec![0u8; chunk_rows * weight.row_bytes];
    let mut wide = vec![0f32; chunk_rows * cols];
    let mut start = 0;
    while start < rows {
        let count = chunk_rows.min(rows - start);
        let packed = &mut packed[..count * weight.row_bytes];
        weights.read_range(
            &weight.name,
            (first + start) as u64 * weight.row_bytes as u64,
            packed,
        )?;
        for (wide, bytes) in wide[..count * cols]
            .chunks_exact_mut(cols)
            .zip(packed.chunks_exact(weight.row_bytes))
        {
            dequantize_into(weight.ty, bytes, wide)?;
        }
        let wide = &wide[..count * cols];
        for (index, tokens) in xs.chunks(tile).enumerate() {
            for (r, row) in wide.chunks_exact(cols).enumerate() {
                for (x, out) in tokens.iter().zip(&mut out[index * tile..]) {
                    out[start + r] = dot_lanes(x, row)?;
                }
            }
        }
        start += count;
    }
    Ok(out)
}

#[cfg(test)]
mod cache_tests {
    use super::*;

    #[test]
    fn embed_row_cache_bounds_entries_and_preserves_pinned_rows() {
        let mut cache = EmbedRowCache::new(3);
        cache.bind_table("token_embd.weight");
        cache.pin(99, vec![9.0, 9.5].into_boxed_slice());
        for id in 0..10u32 {
            assert!(cache.get(id).is_none());
            cache.insert(id, vec![id as f32, id as f32 + 0.5].into_boxed_slice());
        }
        assert_eq!(cache.entries.len(), 3);
        // Pinned row survived all evictions.
        assert_eq!(cache.get(99), Some(&[9.0, 9.5][..]));
        // Most recent 3 unpinned rows remain hot; oldest were evicted.
        assert_eq!(cache.get(7), Some(&[7.0, 7.5][..]));
        assert_eq!(cache.get(8), Some(&[8.0, 8.5][..]));
        assert_eq!(cache.get(9), Some(&[9.0, 9.5][..]));
        assert!(cache.get(0).is_none());
        assert_eq!(cache.hits, 4);
        assert_eq!(cache.misses, 11);

        // Switching tensor identity clears both pinned and unpinned entries so tensors cannot alias.
        cache.bind_table("output.weight");
        assert!(cache.entries.is_empty());
        assert!(cache.pinned.is_empty());
        assert!(cache.get(99).is_none());
        assert!(cache.get(9).is_none());
    }
}

#[cfg(test)]
mod rows_tests {
    use super::*;

    /// A GGUF holding one F32 matrix `name` of `rows x cols`, row-major, 32-byte aligned.
    fn gguf_with_matrix(
        name: &str,
        rows: usize,
        cols: usize,
    ) -> (tempfile::TempDir, Arc<GgufWeights>) {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("rows.gguf");
        let mut bytes = b"GGUF".to_vec();
        bytes.extend_from_slice(&3_u32.to_le_bytes());
        bytes.extend_from_slice(&1_u64.to_le_bytes()); // tensor count
        bytes.extend_from_slice(&0_u64.to_le_bytes()); // metadata count
        bytes.extend_from_slice(&(name.len() as u64).to_le_bytes());
        bytes.extend_from_slice(name.as_bytes());
        bytes.extend_from_slice(&2_u32.to_le_bytes());
        bytes.extend_from_slice(&(cols as u64).to_le_bytes());
        bytes.extend_from_slice(&(rows as u64).to_le_bytes());
        bytes.extend_from_slice(&0_u32.to_le_bytes()); // F32
        bytes.extend_from_slice(&0_u64.to_le_bytes()); // tensor offset
        bytes.resize(bytes.len().next_multiple_of(32) + 4 * rows * cols, 0);
        let base = bytes.len() - 4 * rows * cols;
        for r in 0..rows {
            for c in 0..cols {
                let value = (r * cols + c) as f32 / 8.0 - 3.0;
                bytes[base + 4 * (r * cols + c)..base + 4 * (r * cols + c) + 4]
                    .copy_from_slice(&value.to_le_bytes());
            }
        }
        std::fs::write(&path, bytes).unwrap();
        let weights = GgufWeights::open(
            &path,
            crate::weights::GgufLimits {
                max_header_bytes: 1 << 20,
                max_tensor_bytes: 1 << 20,
            },
            None,
        )
        .unwrap();
        (dir, Arc::new(weights))
    }

    #[test]
    fn row_spans_cover_every_row_once_without_empty_spans() {
        for rows in 1..=13 {
            for workers in 1..=6 {
                let spans = row_spans(rows, workers);
                assert_eq!(spans.iter().map(|&(_, len)| len).sum::<usize>(), rows);
                assert!(
                    spans.iter().all(|&(_, len)| len > 0),
                    "{rows} rows, {workers} workers"
                );
                for pair in spans.windows(2) {
                    assert_eq!(pair[0].0 + pair[0].1, pair[1].0);
                }
            }
        }
    }

    #[test]
    fn linear_rows_matches_linear_for_every_token_on_one_and_many_threads() {
        let (_dir, weights) = gguf_with_matrix("w", 7, 5);
        let matrix = GgufMatrix::new(weights.header(), "w", 7, 5).unwrap();
        // More than one 16-token tile.
        let xs: Vec<Vec<f32>> = (0..35)
            .map(|t| {
                (0..5)
                    .map(|c| ((t * 7 + c * 3) % 11) as f32 - 5.0)
                    .collect()
            })
            .collect();
        let mut projector = GgufProjector::new(Arc::clone(&weights));
        let expected: Vec<Vec<f32>> = xs
            .iter()
            .map(|x| projector.linear(&matrix, x).unwrap())
            .collect();
        for workers in [1, 3, 8] {
            let got = GgufProjector::new(Arc::clone(&weights))
                .with_workers(workers)
                .linear_rows(&matrix, &xs)
                .unwrap();
            for (got, expected) in got.iter().flatten().zip(expected.iter().flatten()) {
                assert!(
                    (got - expected).abs() <= 1e-5 * (1.0 + expected.abs()),
                    "{workers} workers"
                );
            }
        }
        assert_eq!(
            GgufProjector::new(weights)
                .linear_rows(&matrix, &[vec![0.0; 4]])
                .unwrap_err()
                .describe(),
            "gguf projection: w takes 5 inputs, got 4"
        );
    }
}
