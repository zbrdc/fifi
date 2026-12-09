//! The PLE feed: the host step that turns a token's n-gram rows and the residual stream into the
//! stream update that layer `ple_layer` adds before its attention read.
//!
//! WHAT: [`NgramRows`] takes the pack's n-gram file (opened by `FlashPackFiles` through the
//! local-storage guard) and reads and decodes global rows (16 per token, 102 bytes each, random
//! positions in a 30 GiB file on local NVMe). [`PleFeed`] holds the PLE vectors from the pack (the
//! norms and the convolution, which the device does not hold) and a [`PleProjection`] for the two
//! projections, and runs the existing host step (`ple::step`) over them, so the numbers are the
//! host reference's. The update is `branches * hidden` F32 values (40 KiB); the device copy is
//! `stream_io`.
//! WHY three calls ([`PleFeed::plan`], [`PleFeed::gather`], [`PleFeed::update`]): the rows depend
//! on the token history only, not on the residual stream, so a caller may gather on another thread
//! while the device runs the layers before `ple_layer`; `gather` takes `&self` and no lock. Only
//! `update` needs the stream (the query side of the gate) and mutates the convolution ring.
//!
//! The pack carries no `weight_scale` for the EXL3 n-gram table (the scale is inside each row's
//! decode), so the step runs with scale 1. Hashing is `ple::plan_rows`, unchanged.
//!
//! Host cost: the key projection is `width x ple_embed` (10,240 x 2,560) F32 and the value
//! projection `hidden x ple_embed`, about 33 M multiply-adds per token on `threads` host threads.

use std::{rc::Rc, sync::Arc};

use super::feeds::{self, ChunkRows, RowBlock, RowReader};
use crate::{
    EngError,
    family::{
        exl3_pack::Root,
        project::Projector,
        qwen::flash_next::ple::{self, PleShape, PleState, PleWeights, RowPlan},
        stored::host_f32,
    },
    weights::{
        StreamedCheckpoint,
        exl3::ngram::{NgramAux, NgramDecoder, ROW_DIM},
        exl3::ngram_file::NgramFile,
    },
};

/// The scale of the n-gram rows in the step. The EXL3 table has none (see the module doc).
const WEIGHT_SCALE: f32 = 1.0;

// The batch route projects the packed start embeddings unscaled; `ple::step` scales its own
// rows by `WEIGHT_SCALE`. They agree only while the constant is one.
const _: () = assert!(WEIGHT_SCALE == 1.0);

fn le_i64(bytes: &[u8], what: &str) -> Result<Vec<i64>, EngError> {
    let (words, rest) = bytes.as_chunks::<8>();
    if !rest.is_empty() {
        return Err(EngError::Checkpoint(format!(
            "n-gram {what} is not a whole number of I64 values"
        )));
    }
    Ok(words.iter().map(|w| i64::from_le_bytes(*w)).collect())
}

/// Where the rows of the n-gram table come from: a table of `row_count` rows of values and the
/// hash constants that map n-grams to rows. Implemented by the EXL3 file ([`NgramRows`]) and by
/// a GGUF tensor, so one feed serves both formats. `Sync`: the rows of the next token may be
/// gathered on another thread while the card works.
pub(in crate::family) trait NgramRowSource: Sync {
    /// Rows in the table, the single virtual table the step addresses.
    fn row_count(&self) -> u64;
    /// Reads and decodes global row `row`.
    fn row(&self, row: u64) -> Result<Vec<f32>, EngError>;
    /// The layer multipliers of the hash.
    fn multipliers(&self) -> &[i64];
    /// The vocabulary size of every head.
    fn vocab(&self) -> &[i64];
    /// The first global row of every head.
    fn offsets(&self) -> &[i64];
    /// Asks for `rows` to be in the page cache by the time they are read, so the reads that
    /// follow wait together instead of one behind the other. A hint: it changes no value and
    /// refuses nothing, and a source whose rows are not file pages does nothing.
    fn read_ahead(&self, _rows: &[u64]) {}
    /// A pool that reads many rows at once, for the chunked prefill. A source without one
    /// refuses; the feed then reads row by row.
    fn reader(&self, _threads: usize) -> Result<RowReader, EngError> {
        Err(EngError::BadRequest(
            "this n-gram source has no bulk row reader".to_string(),
        ))
    }
}

/// Reads and decodes the rows of `plan`, in plan order. Takes no lock, so it may run on another
/// thread while the device works: the rows depend on the token history only.
pub(in crate::family) fn gather_rows(
    rows: &dyn NgramRowSource,
    plan: &RowPlan,
) -> Result<Gathered, EngError> {
    let rows = plan
        .rows
        .iter()
        .map(|&(_, row)| {
            let row = u64::from(row);
            Ok((row, rows.row(row)?))
        })
        .collect::<Result<Vec<_>, EngError>>()?;
    Ok(Gathered::Serial(rows))
}

impl NgramRowSource for NgramRows {
    fn row_count(&self) -> u64 {
        self.rows()
    }
    fn row(&self, row: u64) -> Result<Vec<f32>, EngError> {
        NgramRows::row(self, row)
    }
    fn multipliers(&self) -> &[i64] {
        &self.multipliers
    }
    fn vocab(&self) -> &[i64] {
        &self.vocab
    }
    fn offsets(&self) -> &[i64] {
        &self.offsets
    }
    fn reader(&self, threads: usize) -> Result<RowReader, EngError> {
        NgramRows::reader(self, threads)
    }
}

/// The n-gram file with its decoder and hash tensors: global row to values. `Sync`, so the rows of
/// the next token can be gathered on another thread while the card works (asserted below).
pub(in crate::family) struct NgramRows {
    file: Arc<NgramFile>,
    decoder: Arc<NgramDecoder>,
    multipliers: Vec<i64>,
    vocab: Vec<i64>,
    offsets: Vec<i64>,
}

impl NgramRows {
    /// Takes the table `FlashPackFiles::open` opened through the guard (the key and layout were
    /// checked there) and reads its small hash tensors.
    pub(in crate::family) fn new(file: NgramFile) -> Result<Self, EngError> {
        let offsets = le_i64(&file.read_aux(NgramAux::HeadOffsets)?, "head offsets")?;
        let vocab = le_i64(
            &file.read_aux(NgramAux::HeadVocabSizes)?,
            "head vocabulary sizes",
        )?;
        let multipliers = le_i64(
            &file.read_aux(NgramAux::LayerMultipliers)?,
            "layer multipliers",
        )?;
        let bias: Vec<u16> = file
            .read_aux(NgramAux::HeadBias)?
            .as_chunks::<2>()
            .0
            .iter()
            .map(|pair| u16::from_le_bytes(*pair))
            .collect();
        let decoder = NgramDecoder::new(file.table(), &offsets, &vocab, &bias)?;
        Ok(Self {
            file: Arc::new(file),
            decoder: Arc::new(decoder),
            multipliers,
            vocab,
            offsets,
        })
    }

    pub(in crate::family) fn reader(&self, threads: usize) -> Result<RowReader, EngError> {
        RowReader::new(Arc::clone(&self.file), Arc::clone(&self.decoder), threads)
    }

    /// Rows in the table, the single virtual table the step addresses.
    fn rows(&self) -> u64 {
        self.file.table().rows()
    }

    /// Reads and decodes the rows of `plan`, in plan order. Takes `&self` and no lock, so it may
    /// run on another thread while the device works: the rows depend on the token history only.
    pub(in crate::family) fn gather(&self, plan: &RowPlan) -> Result<Gathered, EngError> {
        gather_rows(self, plan)
    }

    /// Reads and decodes global row `row`.
    pub(in crate::family) fn row(&self, row: u64) -> Result<Vec<f32>, EngError> {
        let mut packed = vec![0u8; self.file.table().row_bytes()];
        self.file.read_row(row, &mut packed)?;
        let mut values = [0f32; ROW_DIM];
        self.decoder.decode_row(row, &packed, &mut values)?;
        Ok(values.to_vec())
    }
}

/// The keys and the value the PLE block projects from a token's gathered embedding.
#[derive(Debug, Clone, PartialEq)]
pub(in crate::family) struct PleKeyValue {
    /// `branches * hidden` values (`key_proj`).
    pub(in crate::family) keys: Vec<f32>,
    /// `hidden` values (`value_proj`).
    pub(in crate::family) value: Vec<f32>,
}

/// The two projections of the PLE block, `key_proj` (`width x ple_embed`) and `value_proj`
/// (`hidden x ple_embed`), applied to one embedding of `ple_embed` values. The step needs nothing
/// else from the weights, so a route plugs in here: [`HostProjection`] is the F32 reference; the
/// device route runs the same two matvecs on the card (one launch pair, one 44 KiB download).
///
/// Not `Send`: the step runs on one thread, and the device route holds the step's `Rc` handles to
/// the CUDA context and stream, which cannot move between threads.
pub(in crate::family) trait PleProjection {
    fn project(&mut self, embedding: &[f32]) -> Result<PleKeyValue, EngError>;
}

const _: () = {
    const fn assert_sync<T: Sync>() {}
    assert_sync::<NgramRows>();
};

/// A dense row-major `[rows, cols]` F32 matrix on the host.
pub(in crate::family) struct HostMatrix {
    rows: usize,
    cols: usize,
    data: Vec<f32>,
}

impl HostMatrix {
    pub(in crate::family) fn new(
        rows: usize,
        cols: usize,
        data: Vec<f32>,
    ) -> Result<Self, EngError> {
        if rows.checked_mul(cols) != Some(data.len()) {
            return Err(EngError::Checkpoint(format!(
                "PLE projection of {} values is not {rows} x {cols}",
                data.len()
            )));
        }
        Ok(Self { rows, cols, data })
    }

    /// `self * x`, rows split across `threads` (the row split of `qwen36::host_cpu`), each row
    /// summed in order.
    fn matvec(&self, x: &[f32], threads: usize) -> Result<Vec<f32>, EngError> {
        if x.len() != self.cols {
            return Err(EngError::BadRequest(format!(
                "PLE projection input has {} values, expected {}",
                x.len(),
                self.cols
            )));
        }
        let cols = self.cols;
        let mut out = vec![0.0f32; self.rows];
        let chunk = self.rows.div_ceil(threads.max(1)).max(1);
        std::thread::scope(|scope| {
            for (index, part) in out.chunks_mut(chunk).enumerate() {
                let data = &self.data;
                scope.spawn(move || {
                    for (offset, slot) in part.iter_mut().enumerate() {
                        let row = (index * chunk + offset) * cols;
                        *slot = data[row..row + cols]
                            .iter()
                            .zip(x)
                            .map(|(w, v)| w * v)
                            .sum();
                    }
                });
            }
        });
        Ok(out)
    }
}

/// The host route: both projections as F32 matvecs on `threads` threads.
pub(in crate::family) struct HostProjection {
    key: HostMatrix,
    value: HostMatrix,
    threads: usize,
}

impl HostProjection {
    pub(in crate::family) fn new(key: HostMatrix, value: HostMatrix, threads: usize) -> Self {
        Self {
            key,
            value,
            threads,
        }
    }

    /// The thread count the chunk driver thresholds its small-chunk fallback against.
    pub(in crate::family) fn threads(&self) -> usize {
        self.threads
    }

    /// One weight row dotted against four embeddings with the four folds interleaved. Each
    /// sum still adds its products in index order starting from `-0.0` — the identity `Sum for
    /// f32` folds from, which [`HostMatrix::matvec`]'s `.sum()` therefore uses — so the values
    /// are bit-identical, an all-`-0.0` row included; only the interleaving differs, and the
    /// fold order cannot see it. Interleaving breaks the dependent-add chain that otherwise
    /// pins one dot to one add per weight load.
    fn row_dots(weights: &[f32], quad: [&[f32]; 4], embed: usize) -> [f32; 4] {
        let mut sums = [-0.0f32; 4];
        for column in 0..embed {
            let weight = weights[column];
            sums[0] += weight * quad[0][column];
            sums[1] += weight * quad[1][column];
            sums[2] += weight * quad[2][column];
            sums[3] += weight * quad[3][column];
        }
        sums
    }

    /// Tokens a blocked product computes against one weight row before the next weight row
    /// streams in. A block's embeddings stay in cache while the 131 MB of weights sweep once
    /// per block; bigger blocks mean fewer sweeps and more residency.
    const BLOCK: usize = 32;

    /// Tokens one [`Self::row_dots`] call interleaves. Four independent folds give the
    /// scheduler four adds per weight load instead of one dependent chain.
    const UNROLL: usize = 4;

    /// Chunk rows up to which [`Self::project_chunk`] takes the slab route. A judgement
    /// call, not a measured crossover: the slab route streams each matrix's weights once per
    /// chunk (split into per-thread slabs) for any row count, while the token route streams
    /// them once per [`Self::BLOCK`]-token block per thread — fewer full sweeps once each
    /// thread's run fits one block, which serving reaches around this width (serve chunks of
    /// 16 rows: one sweep against eight).
    const SLAB_ROWS: usize = 128;

    /// Which `project_chunk` route `rows` takes: the slab route at or below [`Self::SLAB_ROWS`],
    /// the token-block route above. Pure, so tests pin the threshold on it.
    pub(in crate::family) fn uses_slab(rows: usize) -> bool {
        rows <= Self::SLAB_ROWS
    }

    /// One thread's slab of one matrix: `run` weight rows folded against every token, results
    /// laid out `sums[slab_row * tokens + token]`. Each weight row streams once and serves all
    /// its tokens while hot; every element still folds its dot exactly as
    /// [`HostMatrix::matvec`] does — the same sequential sum over the same products, only the
    /// interleave across tokens differs, which the fold order cannot see.
    fn project_slab(
        matrix: &[f32],
        matrix_rows: usize,
        embeddings: &[f32],
        tokens: usize,
        run: usize,
        first_row: usize,
        embed: usize,
    ) -> Vec<f32> {
        let last = tokens - 1;
        let quad_at = |base: usize| {
            [
                &embeddings[base.min(last) * embed..(base.min(last) + 1) * embed],
                &embeddings[(base + 1).min(last) * embed..((base + 1).min(last) + 1) * embed],
                &embeddings[(base + 2).min(last) * embed..((base + 2).min(last) + 1) * embed],
                &embeddings[(base + 3).min(last) * embed..((base + 3).min(last) + 1) * embed],
            ]
        };
        let mut sums = vec![0.0f32; run * tokens];
        for row in first_row..(first_row + run).min(matrix_rows) {
            let weights = &matrix[row * embed..(row + 1) * embed];
            for quad in (0..tokens).step_by(Self::UNROLL) {
                let dots = Self::row_dots(weights, quad_at(quad), embed);
                for (lane, dot) in dots.iter().enumerate() {
                    let token = quad + lane;
                    if token < tokens {
                        sums[(row - first_row) * tokens + token] = *dot;
                    }
                }
            }
        }
        sums
    }

    /// The projections of a whole chunk in one product: `rows` embeddings of `key.cols`
    /// values each, flattened. At or below [`Self::SLAB_ROWS`] each matrix's weights stream
    /// ONCE per chunk, split into per-thread row slabs ([`Self::project_slab`]); above it the
    /// token runs split over the projection threads (whole rows per thread, so no two threads
    /// share an output element) and the tokens go [`Self::BLOCK`] at a time inside a run, each
    /// weight row serving the whole block while hot. Every output element folds its dot
    /// exactly as [`HostMatrix::matvec`] does — the same sequential `sum` over the same
    /// products — so the pairs are bit-identical to per-token [`PleProjection::project`] calls
    /// on both routes.
    pub(in crate::family) fn project_chunk(
        &self,
        embeddings: &[f32],
        rows: usize,
    ) -> Result<Vec<PleKeyValue>, EngError> {
        let embed = self.key.cols;
        if self.value.cols != embed {
            return Err(EngError::Checkpoint(format!(
                "PLE projections disagree on the embedding: key {embed} values, value {}",
                self.value.cols
            )));
        }
        if embeddings.len() != rows * embed {
            return Err(EngError::BadRequest(format!(
                "PLE chunk projection input has {} values, expected {rows} rows of {embed}",
                embeddings.len()
            )));
        }
        if rows == 0 {
            return Ok(Vec::new());
        }
        let mut out: Vec<PleKeyValue> = (0..rows)
            .map(|_| PleKeyValue {
                keys: vec![0.0; self.key.rows],
                value: vec![0.0; self.value.rows],
            })
            .collect();
        if Self::uses_slab(rows) {
            // Slab route: each matrix streams once per chunk, split into per-thread row slabs.
            let (key, value) = (&self.key, &self.value);
            let threads = self.threads.max(1);
            let key_run = key.rows.div_ceil(threads);
            let value_run = value.rows.div_ceil(threads);
            let mut sums: Vec<(usize, Vec<f32>, usize, Vec<f32>)> = Vec::new();
            std::thread::scope(|scope| {
                let mut handles = Vec::new();
                for thread in 0..threads {
                    let k_first = thread * key_run;
                    let v_first = thread * value_run;
                    if k_first >= key.rows && v_first >= value.rows {
                        continue;
                    }
                    handles.push(scope.spawn(move || {
                        (
                            k_first,
                            Self::project_slab(
                                &key.data, key.rows, embeddings, rows, key_run, k_first, embed,
                            ),
                            v_first,
                            Self::project_slab(
                                &value.data,
                                value.rows,
                                embeddings,
                                rows,
                                value_run,
                                v_first,
                                embed,
                            ),
                        )
                    }));
                }
                for handle in handles {
                    sums.push(handle.join().expect("a slab projection thread panicked"));
                }
            });
            for (k_first, keys_sums, v_first, value_sums) in &sums {
                for slab_row in 0..key_run {
                    let row = k_first + slab_row;
                    if row >= key.rows {
                        break;
                    }
                    for (token, pair) in out.iter_mut().enumerate() {
                        pair.keys[row] = keys_sums[slab_row * rows + token];
                    }
                }
                for slab_row in 0..value_run {
                    let row = v_first + slab_row;
                    if row >= value.rows {
                        break;
                    }
                    for (token, pair) in out.iter_mut().enumerate() {
                        pair.value[row] = value_sums[slab_row * rows + token];
                    }
                }
            }
            return Ok(out);
        }
        let run = rows.div_ceil(self.threads.max(1)).max(1);
        std::thread::scope(|scope| {
            for (index, part) in out.chunks_mut(run).enumerate() {
                let (key, value) = (&self.key, &self.value);
                let first = index * run;
                scope.spawn(move || {
                    let embedding = |token: usize| &embeddings[token * embed..(token + 1) * embed];
                    let last = rows - 1;
                    let quad_at = |base: usize| {
                        [
                            embedding(base.min(last)),
                            embedding((base + 1).min(last)),
                            embedding((base + 2).min(last)),
                            embedding((base + 3).min(last)),
                        ]
                    };
                    let mut start = 0;
                    while start < part.len() {
                        let end = (start + Self::BLOCK).min(part.len());
                        let block = &mut part[start..end];
                        for row in 0..key.rows {
                            let weights = &key.data[row * embed..(row + 1) * embed];
                            for (group, slots) in block.chunks_mut(Self::UNROLL).enumerate() {
                                let sums = Self::row_dots(
                                    weights,
                                    quad_at(first + start + group * Self::UNROLL),
                                    embed,
                                );
                                for (sum, pair) in sums.iter().zip(slots.iter_mut()) {
                                    pair.keys[row] = *sum;
                                }
                            }
                        }
                        for row in 0..value.rows {
                            let weights = &value.data[row * embed..(row + 1) * embed];
                            for (group, slots) in block.chunks_mut(Self::UNROLL).enumerate() {
                                let sums = Self::row_dots(
                                    weights,
                                    quad_at(first + start + group * Self::UNROLL),
                                    embed,
                                );
                                for (sum, pair) in sums.iter().zip(slots.iter_mut()) {
                                    pair.value[row] = *sum;
                                }
                            }
                        }
                        start = end;
                    }
                });
            }
        });
        Ok(out)
    }
}

impl PleProjection for HostProjection {
    fn project(&mut self, embedding: &[f32]) -> Result<PleKeyValue, EngError> {
        Ok(PleKeyValue {
            keys: self.key.matvec(embedding, self.threads)?,
            value: self.value.matvec(embedding, self.threads)?,
        })
    }
}

/// What the host step's `Projector` calls address: the two projections and the n-gram table.
pub(in crate::family) enum FeedWeight {
    Key,
    Value,
    /// The table the step's `rows` calls address; the rows themselves are in [`Gathered`].
    Table,
}

/// The decoded rows of one token, keyed by global row.
#[derive(Debug, Clone, PartialEq)]
pub(in crate::family) enum Gathered {
    Serial(Vec<(u64, Vec<f32>)>),
    Bulk { ids: Vec<u64>, block: Rc<RowBlock> },
}

impl Gathered {
    #[cfg(test)]
    pub(in crate::family) fn len(&self) -> usize {
        match self {
            Self::Serial(rows) => rows.len(),
            Self::Bulk { ids, .. } => ids.len(),
        }
    }

    /// The decoded values of global row `row`, if it was gathered for this token.
    pub(in crate::family) fn get(&self, row: u64) -> Option<&[f32]> {
        match self {
            Self::Serial(rows) => rows
                .iter()
                .find(|(global, _)| *global == row)
                .map(|(_, values)| values.as_slice()),
            Self::Bulk { ids, block } if ids.contains(&row) => block.get(row),
            Self::Bulk { .. } => None,
        }
    }
}

/// The projector the host step runs on: the key and value calls go to the [`PleProjection`] (one
/// `project` call serves both, the step asks for the keys first and the value second on the same
/// embedding) and table rows are served from a [`Gathered`].
struct FeedProjector<'g> {
    gathered: &'g Gathered,
    projection: &'g mut dyn PleProjection,
    value: Option<Vec<f32>>,
}

impl Projector for FeedProjector<'_> {
    type Weight = FeedWeight;

    fn linear(&mut self, weight: &FeedWeight, x: &[f32]) -> Result<Vec<f32>, EngError> {
        match weight {
            FeedWeight::Key => {
                let both = self.projection.project(x)?;
                self.value = Some(both.value);
                Ok(both.keys)
            }
            FeedWeight::Value => match self.value.take() {
                Some(value) => Ok(value),
                None => Ok(self.projection.project(x)?.value),
            },
            FeedWeight::Table => Err(EngError::BadRequest("linear needs a projection".into())),
        }
    }

    fn expert_linear(&mut self, _: &FeedWeight, _: u32, _: &[f32]) -> Result<Vec<f32>, EngError> {
        Err(EngError::BadRequest(
            "the PLE feed has no expert stack".into(),
        ))
    }

    fn rows(&mut self, table: &FeedWeight, rows: &[u32]) -> Result<Vec<f32>, EngError> {
        if !matches!(table, FeedWeight::Table) {
            return Err(EngError::BadRequest("rows needs the n-gram table".into()));
        }
        let mut out = Vec::with_capacity(rows.len() * ROW_DIM);
        for &row in rows {
            let values = self.gathered.get(u64::from(row)).ok_or_else(|| {
                EngError::BadRequest(format!("n-gram row {row} was not gathered"))
            })?;
            out.extend_from_slice(values);
        }
        Ok(out)
    }
}

/// The PLE vectors of the pack, on the host: the three norms and the convolution, as stored
/// (`ple::step` applies `1 + w` itself).
pub(in crate::family) struct PleVectors {
    norm_key: Vec<f32>,
    norm_query: Vec<f32>,
    norm_conv: Vec<f32>,
    conv: Vec<f32>,
}

impl PleVectors {
    /// The vectors from values another format already decoded: the three norms as `w` of the
    /// zero-centred form (`ple::step` applies `1 + w`) and the convolution, `width * kernel`
    /// values with channel `c` at `c * kernel`.
    pub(in crate::family) fn from_parts(
        norm_key: Vec<f32>,
        norm_query: Vec<f32>,
        norm_conv: Vec<f32>,
        conv: Vec<f32>,
    ) -> Self {
        Self {
            norm_key,
            norm_query,
            norm_conv,
            conv,
        }
    }

    /// Reads the vectors of the PLE block of `layer` from the pack, and the host route over its
    /// two projections on `threads` threads. Widths come from `shape`.
    pub(in crate::family) fn read(
        source: &StreamedCheckpoint,
        layer: usize,
        shape: &PleShape,
        threads: usize,
    ) -> Result<(Self, HostProjection), EngError> {
        let dims = shape.dims();
        let (hidden, branches) = (dims.hidden as usize, dims.branches as usize);
        let width = hidden * branches;
        let embed = shape.embed();
        let at = |suffix: &str| Root::Layers.name(layer, &format!("ple.{suffix}"));
        let matrix = |suffix: &str, rows: usize| {
            HostMatrix::new(rows, embed, host_f32(source, &at(suffix), rows * embed)?)
        };
        let projection = HostProjection::new(
            matrix("key_proj.weight", width)?,
            matrix("value_proj.weight", hidden)?,
            threads,
        );
        Ok((Self::read_vectors(source, layer, shape)?, projection))
    }

    /// The device projection uses just the host norms and convolution.
    pub(in crate::family) fn read_vectors(
        source: &StreamedCheckpoint,
        layer: usize,
        shape: &PleShape,
    ) -> Result<Self, EngError> {
        let dims = shape.dims();
        let width = dims.hidden as usize * dims.branches as usize;
        let at = |suffix: &str| Root::Layers.name(layer, &format!("ple.{suffix}"));
        Ok(Self {
            norm_key: host_f32(source, &at("norm_key.weight"), width)?,
            norm_query: host_f32(source, &at("norm_query.weight"), width)?,
            norm_conv: host_f32(source, &at("norm_conv.weight"), width)?,
            conv: host_f32(
                source,
                &at("conv1d.weight"),
                width * dims.conv_kernel as usize,
            )?,
        })
    }
}

/// The weights `ple::step` and `ple::plan_rows` read, borrowed field by field so that the
/// projection can be borrowed mutably beside them.
fn step_weights<'a>(
    rows: &'a dyn NgramRowSource,
    vectors: &'a PleVectors,
    table: &'a [FeedWeight; 1],
    table_rows: &'a [u64; 1],
) -> PleWeights<'a, FeedWeight> {
    PleWeights {
        multipliers: rows.multipliers(),
        vocab: rows.vocab(),
        offsets: rows.offsets(),
        shards: table,
        shard_rows: table_rows,
        weight_scale: WEIGHT_SCALE,
        key: &FeedWeight::Key,
        value: &FeedWeight::Value,
        norm_key: &vectors.norm_key,
        norm_query: &vectors.norm_query,
        norm_conv: &vectors.norm_conv,
        conv: &vectors.conv,
    }
}

/// The host PLE step with its state.
pub(in crate::family) struct PleFeed {
    shape: PleShape,
    rows: Box<dyn NgramRowSource>,
    vectors: PleVectors,
    projection: Box<dyn PleProjection>,
    /// The device route's hand-off: when set, [`PleFeed::set_fixed`] installs a precomputed
    /// key/value pair and `ple_update` returns it instead of running the projection.
    fixed: Option<std::rc::Rc<FixedProjection>>,
    table: [FeedWeight; 1],
    table_rows: [u64; 1],
    state: PleState,
}

/// A [`PleProjection`] that returns pairs set from outside: the device route computes the
/// chunk's projections on the card and hands each row's pair over before the host step runs.
pub(in crate::family) struct FixedProjection {
    pair: std::cell::RefCell<Option<PleKeyValue>>,
}

impl FixedProjection {
    pub(in crate::family) fn new() -> Self {
        Self {
            pair: std::cell::RefCell::new(None),
        }
    }

    /// Installs the pair the next `project` returns; the last write wins.
    pub(in crate::family) fn set(&self, pair: PleKeyValue) {
        *self.pair.borrow_mut() = Some(pair);
    }

    /// Takes the installed pair (the `&self` form: the shared handle delegates here, because an
    /// `Rc` alias is the design, not an error).
    fn take(&self) -> Option<PleKeyValue> {
        self.pair.borrow_mut().take()
    }
}

impl PleProjection for FixedProjection {
    fn project(&mut self, _embedding: &[f32]) -> Result<PleKeyValue, EngError> {
        self.take().ok_or_else(|| EngError::Backend {
            operation: "flash_next_ple_device",
            message: "the device PLE pair was not set for this row".to_string(),
        })
    }
}

/// The boxed half of a [`FixedProjection`] the feed owns: delegating so the feed's `Box<dyn>` and
/// the driver's `Rc` see the same cell.
struct SharedFixed(std::rc::Rc<FixedProjection>);

impl PleProjection for SharedFixed {
    fn project(&mut self, _embedding: &[f32]) -> Result<PleKeyValue, EngError> {
        self.0.take().ok_or_else(|| EngError::Backend {
            operation: "flash_next_ple_device",
            message: "the device PLE pair was not set for this row".to_string(),
        })
    }
}

impl PleFeed {
    pub(in crate::family) fn new(
        shape: PleShape,
        rows: impl NgramRowSource + 'static,
        vectors: PleVectors,
        projection: Box<dyn PleProjection>,
    ) -> Self {
        let table_rows = [rows.row_count()];
        Self {
            state: PleState::new(&shape),
            shape,
            rows: Box::new(rows),
            vectors,
            projection,
            fixed: None,
            table: [FeedWeight::Table],
            table_rows,
        }
    }

    /// The n-gram table, which a caller may read from another thread (the source is `Sync`).
    pub(in crate::family) fn rows(&self) -> &dyn NgramRowSource {
        self.rows.as_ref()
    }

    /// A feed whose projections come from [`FixedProjection::set`]: the device route installs
    /// each row's pair there, and the host step consumes it unchanged.
    pub(in crate::family) fn with_fixed(
        shape: PleShape,
        rows: impl NgramRowSource + 'static,
        vectors: PleVectors,
        fixed: std::rc::Rc<FixedProjection>,
    ) -> Self {
        let projection = Box::new(SharedFixed(std::rc::Rc::clone(&fixed)));
        let table_rows = [rows.row_count()];
        Self {
            state: PleState::new(&shape),
            shape,
            rows: Box::new(rows),
            vectors,
            projection,
            fixed: Some(fixed),
            table: [FeedWeight::Table],
            table_rows,
        }
    }

    /// Whether [`Self::with_fixed`] built this feed.
    pub(in crate::family) fn is_fixed(&self) -> bool {
        self.fixed.is_some()
    }

    /// Installs the pair the next update of this row consumes. Only a fixed feed takes pairs.
    pub(in crate::family) fn set_fixed(&self, pair: PleKeyValue) -> Result<(), EngError> {
        self.fixed.as_ref().map_or_else(
            || {
                Err(EngError::BadRequest(
                    "PLE pairs can only be set on a fixed-projection feed".to_string(),
                ))
            },
            |fixed| {
                fixed.set(pair);
                Ok(())
            },
        )
    }

    fn weights(&self) -> PleWeights<'_, FeedWeight> {
        step_weights(
            self.rows.as_ref(),
            &self.vectors,
            &self.table,
            &self.table_rows,
        )
    }

    /// The rows `token` needs after the tokens already fed.
    pub(in crate::family) fn plan(&self, token: u32) -> Result<RowPlan, EngError> {
        ple::plan_rows(&self.shape, &self.weights(), self.state.history(), token)
    }

    /// The plan for `token` as if `prefix` tokens had been fed after the current history: row
    /// `i` of a chunk plans against the history it will have when its turn comes. The rows
    /// depend on the history only, never on the residual stream, so the plans stay valid while
    /// the device runs.
    pub(in crate::family) fn plan_after(
        &self,
        prefix: &[u32],
        token: u32,
    ) -> Result<RowPlan, EngError> {
        // The end-of-sequence token empties the history (`ple::plan_rows`), so the tokens before
        // the last one in `prefix` never reach the plan, and neither does the committed history.
        let eos = self.shape.dims().eos;
        let mut history = match prefix.iter().rposition(|&seen| seen == eos) {
            Some(last) => prefix[last + 1..].to_vec(),
            None => {
                let mut history = self.state.history().to_vec();
                history.extend_from_slice(prefix);
                history
            }
        };
        // The hash reads the pair from a history of at most two.
        let keep_from = history.len().saturating_sub(2);
        history.drain(..keep_from);
        ple::plan_rows(&self.shape, &self.weights(), &history, token)
    }

    /// Plans the chunk from the committed history without changing the PLE state.
    pub(in crate::family) fn plan_chunk(&self, tokens: &[u32]) -> Result<ChunkRows, EngError> {
        feeds::plan_chunk(&self.shape, &self.weights(), self.state.history(), tokens)
    }

    /// Reads and decodes the rows of `plan` (see [`NgramRows::gather`]).
    pub(in crate::family) fn gather(&self, plan: &RowPlan) -> Result<Gathered, EngError> {
        gather_rows(self.rows.as_ref(), plan)
    }

    /// The PLE embedding of `token` as the chunk feeds assemble it: planned against the
    /// history it will have when its turn comes (the `prefix` tokens before it in the
    /// chunk), gathered, and the gathered rows concatenated in plan order. Returns the
    /// gathered rows too — `pack_feeds::begin_chunk` keeps them pending for the update
    /// pass. The per-token step projects the same values (its own `plan` + `gather`, the
    /// rows unscaled while `WEIGHT_SCALE` is one); the chunk-embeddings test pins the two
    /// assemblies together bit for bit.
    pub(in crate::family) fn chunk_embedding(
        &self,
        prefix: &[u32],
        token: u32,
    ) -> Result<(Vec<f32>, Gathered), EngError> {
        let plan = self.plan_after(prefix, token)?;
        let rows = self.gather(&plan)?;
        let mut embedding = Vec::new();
        for &(_, local) in &plan.rows {
            let row = rows.get(u64::from(local)).ok_or_else(|| {
                EngError::BadRequest(format!("n-gram row {local} was not gathered"))
            })?;
            embedding.extend_from_slice(row);
        }
        Ok((embedding, rows))
    }

    /// The residual update of `token`: `stream` is the residual stream (`branches * hidden`) at the
    /// PLE layer's input, `gathered` the rows of [`Self::plan`] for the same token. Advances the
    /// history and the convolution ring. On an error the state is unchanged.
    pub(in crate::family) fn update(
        &mut self,
        token: u32,
        gathered: &Gathered,
        stream: &[f32],
    ) -> Result<Vec<f32>, EngError> {
        let mut next = self.state.clone();
        let profile = crate::family::qwen::flash_next::cuda::driver::chunk::prof::on();
        let mut t = std::time::Instant::now();
        let out = {
            let mut projector = FeedProjector {
                gathered,
                projection: self.projection.as_mut(),
                value: None,
            };
            let weights = step_weights(
                self.rows.as_ref(),
                &self.vectors,
                &self.table,
                &self.table_rows,
            );
            if profile {
                crate::family::qwen::flash_next::cuda::driver::chunk::prof::add(14, t.elapsed());
                t = std::time::Instant::now();
            }
            ple::step(
                &mut projector,
                &self.shape,
                &weights,
                &mut next,
                token,
                stream,
            )?
        };
        if profile {
            crate::family::qwen::flash_next::cuda::driver::chunk::prof::add(15, t.elapsed());
        }
        self.state = next;
        Ok(out)
    }

    /// Forgets the history and zeroes the ring (a new sequence).
    pub(in crate::family) fn reset(&mut self) {
        self.state = PleState::new(&self.shape);
    }

    /// The host half of a resume snapshot: the token history and the host ring mirror.
    pub(in crate::family) fn state_parts(&self) -> (&[u32], &[f32]) {
        (self.state.history(), self.state.ring_values())
    }

    /// Installs a saved host half, as a prefix restore brings the feed back to a boundary.
    pub(in crate::family) fn resume(
        &mut self,
        history: &[u32],
        ring: &[f32],
    ) -> Result<(), EngError> {
        self.state.resume(history, ring)
    }
}

#[cfg(test)]
mod tests;
