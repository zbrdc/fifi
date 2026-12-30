//! The PLE feed against the recorded real rows of the committed n-gram fixture and an independent
//! fp64 evaluation of the step.
//!
//! - Rows: `tests/fixtures/flash_next_exl3_ngram` carries the real hash metadata and the 80 real
//!   decoded rows of a five-token prompt. Hashing the prompt must land on the recorded global rows,
//!   and the gathered rows must match the recorded decoded bits.
//! - Numbers: the update of five tokens on small synthetic projections must agree with an fp64
//!   reimplementation of the step written from the design (not from `ple::step`). That includes
//!   history and the convolution ring.

use std::collections::HashMap;
use std::rc::Rc;
use std::sync::{Arc, Mutex};

use serde_json::Value;

use super::super::{
    driver::TokenFeeds, feeds::RowReader, pack_feeds::PackFeeds, testkit::checkpoint,
};
use super::{
    FixedProjection, Gathered, HostMatrix, HostProjection, NgramRowSource, PleFeed, PleKeyValue,
    PleProjection, PleVectors,
};
use crate::family::hf_names::EMBED_NAME;
use crate::{
    EngError,
    family::qwen::flash_next::ple::{PleDims, PleShape, ROW_DIM},
};

const MANIFEST_JSON: &str =
    include_str!("../../../../../../tests/fixtures/flash_next_exl3_ngram/manifest.json");
const DECODED: &[u8] =
    include_bytes!("../../../../../../tests/fixtures/flash_next_exl3_ngram/decoded_f32.bin");

const PROMPT: [u32; 5] = [760, 6511, 314, 9338, 369];
const EOS: u32 = 248_044;
const BRANCHES: usize = 4;
const CONV_KERNEL: usize = 4;
const EPS: f32 = 1e-6;

fn dims(hidden: u32) -> PleDims {
    PleDims {
        branches: BRANCHES as u32,
        hidden,
        ngram: 3,
        heads_per_ngram: 8,
        head_dim: ROW_DIM as u32,
        conv_kernel: CONV_KERNEL as u32,
        eos: EOS,
        eps: EPS,
    }
}

/// Deterministic values in about [-scale, scale].
fn values(count: usize, seed: usize, scale: f32) -> Vec<f32> {
    (0..count)
        .map(|i| (((i * 7919 + seed * 613) % 2003) as f32 - 1001.0) / 1001.0 * scale)
        .collect()
}

fn host(shape: &PleShape) -> (PleVectors, HostProjection) {
    let d = shape.dims();
    let (hidden, width, embed) = (
        d.hidden as usize,
        (d.hidden * d.branches) as usize,
        shape.embed(),
    );
    let projection = HostProjection::new(
        HostMatrix::new(width, embed, values(width * embed, 1, 0.05)).unwrap(),
        HostMatrix::new(hidden, embed, values(hidden * embed, 2, 0.05)).unwrap(),
        3,
    );
    let vectors = PleVectors {
        norm_key: values(width, 3, 0.5),
        norm_query: values(width, 4, 0.5),
        norm_conv: values(width, 5, 0.5),
        conv: values(width * CONV_KERNEL, 6, 0.5),
    };
    (vectors, projection)
}

fn manifest_integers(key: &str) -> Vec<i64> {
    let manifest: Value = serde_json::from_str(MANIFEST_JSON).expect("manifest json");
    manifest[key]
        .as_array()
        .expect("manifest integer array")
        .iter()
        .map(|v| v.as_i64().expect("i64"))
        .collect()
}

fn manifest_row_count() -> u64 {
    let manifest: Value = serde_json::from_str(MANIFEST_JSON).expect("manifest json");
    manifest["ngram_metadata"]["rows"]
        .as_str()
        .expect("rows string")
        .parse()
        .expect("rows u64")
}

struct FixtureNgramRows {
    total_rows: u64,
    multipliers: Vec<i64>,
    vocab: Vec<i64>,
    offsets: Vec<i64>,
    rows: HashMap<u64, usize>,
}

impl FixtureNgramRows {
    fn fixture() -> Arc<Self> {
        let recorded = manifest_integers("global_rows");
        let rows = recorded
            .iter()
            .enumerate()
            .map(|(idx, &id)| (id as u64, idx))
            .collect();
        Arc::new(Self {
            total_rows: manifest_row_count(),
            multipliers: manifest_integers("layer_multipliers"),
            vocab: manifest_integers("head_vocab_sizes"),
            offsets: manifest_integers("head_offsets"),
            rows,
        })
    }

    fn decode(&self, row: u64) -> Result<Vec<f32>, EngError> {
        if row >= self.total_rows {
            return Err(EngError::Checkpoint(format!(
                "n-gram row {row} is outside the {} table rows",
                self.total_rows
            )));
        }
        Ok(match self.rows.get(&row) {
            Some(&idx) => (0..ROW_DIM)
                .map(|pos| {
                    let at = (idx * ROW_DIM + pos) * 4;
                    f32::from_le_bytes(DECODED[at..at + 4].try_into().unwrap())
                })
                .collect(),
            // Sparse fixture holes (for unrecorded tokens such as EOS) read as zero bias.
            None => vec![0.0; ROW_DIM],
        })
    }
}

impl NgramRowSource for Arc<FixtureNgramRows> {
    fn row_count(&self) -> u64 {
        self.total_rows
    }

    fn row(&self, row: u64) -> Result<Vec<f32>, EngError> {
        self.decode(row)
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
        let table = Arc::clone(self);
        RowReader::with_reader(
            Arc::new(move |rows: &[u64]| {
                let mut out = Vec::with_capacity(rows.len() * ROW_DIM);
                for &row in rows {
                    out.extend(table.decode(row)?);
                }
                Ok(out)
            }),
            threads,
        )
    }
}

fn feed_on(hidden: u32) -> PleFeed {
    let shape = PleShape::new(dims(hidden)).unwrap();
    let (vectors, projection) = host(&shape);
    PleFeed::new(
        shape,
        FixtureNgramRows::fixture(),
        vectors,
        Box::new(projection),
    )
}

/// The 80 recorded rows as f32, 16 per prompt token.
fn recorded(token_index: usize, head: usize) -> Vec<f32> {
    let at = (token_index * 16 + head) * ROW_DIM * 4;
    DECODED[at..at + ROW_DIM * 4]
        .as_chunks::<4>()
        .0
        .iter()
        .map(|w| f32::from_le_bytes(*w))
        .collect()
}

/// Feeds the prompt and returns the global rows and decoded values of each token's plan.
fn feed_prompt(feed: &mut PleFeed, hidden: usize) -> Vec<(Vec<u64>, Gathered, Vec<f32>)> {
    let width = BRANCHES * hidden;
    let mut out = Vec::new();
    for (index, &token) in PROMPT.iter().enumerate() {
        let plan = feed.plan(token).unwrap();
        let globals = plan.rows.iter().map(|&(_, row)| u64::from(row)).collect();
        let gathered = feed.gather(&plan).unwrap();
        let stream = values(width, 40 + index, 1.0);
        let update = feed.update(token, &gathered, &stream).unwrap();
        out.push((globals, gathered, update));
    }
    out
}

#[test]
fn the_prompt_hashes_to_the_recorded_rows_and_they_decode_to_the_recorded_bits() {
    let mut feed = feed_on(8);
    let recorded_rows = manifest_integers("global_rows");
    for (index, (globals, gathered, _)) in feed_prompt(&mut feed, 8).iter().enumerate() {
        let want: Vec<u64> = recorded_rows[index * 16..(index + 1) * 16]
            .iter()
            .map(|&r| r as u64)
            .collect();
        assert_eq!(globals, &want, "token {index}: hashed rows");
        assert_eq!(gathered.len(), 16);
        for (head, &row) in want.iter().enumerate() {
            let got = gathered.get(row).expect("gathered");
            let exact = recorded(index, head);
            assert!(
                got.iter()
                    .zip(&exact)
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
                "token {index} head {head}: decoded bits"
            );
        }
    }
    // Two tokens of history after five tokens.
    assert_eq!(feed.state.history(), &PROMPT[3..]);
}

// ---- fp64 reference ------------------------------------------------------------------------

fn rms0(x: &[f64], weight: &[f64]) -> Vec<f64> {
    let mean = x.iter().map(|v| v * v).sum::<f64>() / x.len() as f64;
    let denom = (mean + f64::from(EPS)).sqrt();
    x.iter()
        .zip(weight)
        .map(|(v, w)| v * (1.0 + w) / denom)
        .collect()
}

fn widen(v: &[f32]) -> Vec<f64> {
    v.iter().map(|&x| f64::from(x)).collect()
}

/// The PLE step of the design, from the formulas. Each branch computes the gated key/query score,
/// gates the value by that score, and takes RMS over the branch. A causal convolution of kernel
/// 4 with dilation `ngram` follows. Its taps read the normed values `(taps - k) * ngram` steps back
/// (zeros before the start).
struct Reference {
    normed: Vec<Vec<f64>>,
}

impl Reference {
    fn step(
        &mut self,
        (host, projection): (&PleVectors, &HostProjection),
        d: &PleDims,
        emb: &[f64],
        stream: &[f64],
    ) -> Vec<f64> {
        let (hidden, width) = (d.hidden as usize, (d.hidden * d.branches) as usize);
        let matvec = |w: &HostMatrix| -> Vec<f64> {
            (0..w.rows)
                .map(|r| {
                    (0..w.cols)
                        .map(|c| f64::from(w.data[r * w.cols + c]) * emb[c])
                        .sum()
                })
                .collect()
        };
        let (keys, value) = (matvec(&projection.key), matvec(&projection.value));
        let (nk, nq, nc) = (
            widen(&host.norm_key),
            widen(&host.norm_query),
            widen(&host.norm_conv),
        );
        let mut gated = vec![0.0; width];
        let mut normed = vec![0.0; width];
        for b in 0..d.branches as usize {
            let r = b * hidden..(b + 1) * hidden;
            let kn = rms0(&keys[r.clone()], &nk[r.clone()]);
            let qn = rms0(&stream[r.clone()], &nq[r.clone()]);
            let score =
                kn.iter().zip(&qn).map(|(a, b)| a * b).sum::<f64>() / (hidden as f64).sqrt();
            let shaped = score.abs().max(1e-6).sqrt().copysign(score);
            let gate = 1.0 / (1.0 + (-shaped).exp());
            for (g, v) in gated[r.clone()].iter_mut().zip(&value) {
                *g = gate * v;
            }
            normed[r.clone()].copy_from_slice(&rms0(&gated[r.clone()], &nc[r]));
        }
        let kernel = widen(&host.conv);
        let (taps, dilation) = (CONV_KERNEL - 1, d.ngram as usize);
        let out = (0..width)
            .map(|c| {
                let k = &kernel[c * CONV_KERNEL..(c + 1) * CONV_KERNEL];
                let mut acc = k[taps] * normed[c];
                for (tap, w) in k[..taps].iter().enumerate() {
                    let back = (taps - tap) * dilation;
                    if self.normed.len() >= back {
                        acc += w * self.normed[self.normed.len() - back][c];
                    }
                }
                gated[c] + acc / (1.0 + (-acc).exp())
            })
            .collect();
        self.normed.push(normed);
        out
    }
}

fn relative_l2(got: &[f32], want: &[f64]) -> f64 {
    let diff: f64 = got
        .iter()
        .zip(want)
        .map(|(g, w)| (f64::from(*g) - w).powi(2))
        .sum();
    let norm: f64 = want.iter().map(|w| w * w).sum();
    (diff / norm).sqrt()
}

#[test]
fn five_updates_agree_with_the_fp64_step_including_history_and_ring() {
    let hidden = 8usize;
    let mut feed = feed_on(hidden as u32);
    let d = feed.shape.dims();
    let mut reference = Reference { normed: Vec::new() };
    let (vectors, projection) = host(&feed.shape);
    let steps = feed_prompt(&mut feed, hidden);
    for (index, (_, gathered, update)) in steps.iter().enumerate() {
        let emb: Vec<f64> = (0..16)
            .flat_map(|head| widen(&recorded(index, head)))
            .collect();
        assert_eq!(emb.len(), feed.shape.embed());
        let stream = widen(&values(BRANCHES * hidden, 40 + index, 1.0));
        let want = reference.step((&vectors, &projection), &d, &emb, &stream);
        let error = relative_l2(update, &want);
        assert!(error < 2e-6, "token {index}: relative L2 {error}");
        assert!(update.iter().all(|v| v.is_finite()));
        assert_eq!(gathered.len(), 16);
    }
}

#[test]
fn a_failed_update_leaves_the_history_and_ring_alone() {
    let hidden = 8usize;
    let mut feed = feed_on(hidden as u32);
    let mut fresh = feed_on(hidden as u32);
    let plan = feed.plan(PROMPT[0]).unwrap();
    let gathered = feed.gather(&plan).unwrap();
    let stream = values(BRANCHES * hidden, 40, 1.0);
    // A short stream, then rows that were not gathered for this token.
    assert!(feed.update(PROMPT[0], &gathered, &stream[1..]).is_err());
    let empty = Gathered::Serial(Vec::new());
    assert!(matches!(
        feed.update(PROMPT[0], &empty, &stream),
        Err(EngError::BadRequest(_))
    ));
    assert!(feed.state.history().is_empty());
    let got = feed.update(PROMPT[0], &gathered, &stream).unwrap();
    let plan = fresh.plan(PROMPT[0]).unwrap();
    let want = fresh
        .update(PROMPT[0], &fresh.gather(&plan).unwrap(), &stream)
        .unwrap();
    assert_eq!(got, want);
}

#[test]
fn end_of_sequence_clears_the_history_and_reset_restarts_the_sequence() {
    let hidden = 8usize;
    let mut feed = feed_on(hidden as u32);
    let stream = values(BRANCHES * hidden, 7, 1.0);
    let plan = feed.plan(PROMPT[0]).unwrap();
    let gathered = feed.gather(&plan).unwrap();
    let first = feed.update(PROMPT[0], &gathered, &stream).unwrap();
    assert_eq!(feed.state.history(), &PROMPT[..1]);
    // The end-of-sequence token empties the history. The sparse table holds holes at its rows
    // (scale bits zero), which decode to the head bias: the gather still yields 16 rows.
    let plan = feed.plan(EOS).unwrap();
    let gathered_eos = feed.gather(&plan).unwrap();
    assert_eq!(gathered_eos.len(), 16);
    feed.update(EOS, &gathered_eos, &stream).unwrap();
    assert!(feed.state.history().is_empty());
    feed.reset();
    let again = feed.update(PROMPT[0], &gathered, &stream).unwrap();
    assert_eq!(first, again, "a reset feed repeats the first token");
}

struct Counting {
    inner: HostProjection,
    calls: std::sync::Arc<std::sync::atomic::AtomicUsize>,
    fail: bool,
}

impl PleProjection for Counting {
    fn project(&mut self, embedding: &[f32]) -> Result<PleKeyValue, EngError> {
        self.calls.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        if self.fail {
            return Err(EngError::BadRequest("route failed".into()));
        }
        self.inner.project(embedding)
    }
}

#[test]
fn the_projection_route_is_called_once_per_update_and_its_failure_is_not_applied() {
    let build = |fail: bool, calls: &std::sync::Arc<std::sync::atomic::AtomicUsize>| {
        let shape = PleShape::new(dims(8)).unwrap();
        let (vectors, inner) = host(&shape);
        let route = Counting {
            inner,
            calls: calls.clone(),
            fail,
        };
        PleFeed::new(shape, FixtureNgramRows::fixture(), vectors, Box::new(route))
    };
    let calls = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let mut feed = build(false, &calls);
    let mut reference = feed_on(8);
    let stream = values(BRANCHES * 8, 11, 1.0);
    let plan = feed.plan(PROMPT[0]).unwrap();
    let gathered = feed.gather(&plan).unwrap();
    let got = feed.update(PROMPT[0], &gathered, &stream).unwrap();
    assert_eq!(calls.load(std::sync::atomic::Ordering::SeqCst), 1);
    let plan = reference.plan(PROMPT[0]).unwrap();
    let want = reference
        .update(PROMPT[0], &reference.gather(&plan).unwrap(), &stream)
        .unwrap();
    assert_eq!(got, want, "a route that delegates gives the host numbers");

    let failing_calls = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let mut failing = build(true, &failing_calls);
    let plan = failing.plan(PROMPT[0]).unwrap();
    let gathered = failing.gather(&plan).unwrap();
    assert!(failing.update(PROMPT[0], &gathered, &stream).is_err());
    assert!(failing.state.history().is_empty());
}

/// A route that records each embedding the step projects, then delegates.
struct Capturing {
    inner: HostProjection,
    seen: Arc<Mutex<Vec<Vec<f32>>>>,
}

impl PleProjection for Capturing {
    fn project(&mut self, embedding: &[f32]) -> Result<PleKeyValue, EngError> {
        self.seen.lock().unwrap().push(embedding.to_vec());
        self.inner.project(embedding)
    }
}

#[test]
fn the_chunk_product_route_threshold_is_pinned() {
    // Both routes are bit-identical, so the identity tests cannot tell them apart; this pins
    // the boundary. Mutation: change `rows <= Self::SLAB_ROWS` to `<` (or SLAB_ROWS by one) and
    // exactly one of these fails.
    assert!(HostProjection::uses_slab(128));
    assert!(!HostProjection::uses_slab(129));
}

#[test]
fn the_chunk_product_accepts_an_empty_chunk() {
    let build = || {
        HostProjection::new(
            HostMatrix::new(8, 256, values(8 * 256, 1, 0.05)).unwrap(),
            HostMatrix::new(8, 256, values(8 * 256, 2, 0.05)).unwrap(),
            2,
        )
    };
    let pairs = build().project_chunk(&[], 0).unwrap();
    assert!(pairs.is_empty());
}

#[test]
fn the_chunk_product_is_bit_identical_to_the_per_token_projections() {
    let shape = PleShape::new(dims(8)).unwrap();
    let embed = shape.embed();
    let (hidden, width) = (8, BRANCHES * 8);
    for (threads, rows) in [
        (1, 1),
        (1, 37),
        (1, 40),
        (3, 70),
        (5, 16),
        (8, 16),
        (8, 128),
        (8, 129),
        (2, 300),
    ] {
        let build = || {
            HostProjection::new(
                HostMatrix::new(width, embed, values(width * embed, 1, 0.05)).unwrap(),
                HostMatrix::new(hidden, embed, values(hidden * embed, 2, 0.05)).unwrap(),
                threads,
            )
        };
        let projection = build();
        let mut per_token = build();
        let embeddings = values(rows * embed, 7, 1.0);
        let chunk = projection.project_chunk(&embeddings, rows).unwrap();
        assert_eq!(chunk.len(), rows);
        for (token, pair) in chunk.iter().enumerate() {
            let want = per_token
                .project(&embeddings[token * embed..(token + 1) * embed])
                .unwrap();
            assert!(
                pair.keys
                    .iter()
                    .zip(&want.keys)
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
                "threads {threads}, row {token}: keys"
            );
            assert!(
                pair.value
                    .iter()
                    .zip(&want.value)
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
                "threads {threads}, row {token}: value"
            );
        }
    }
    // A short input is refused without running.
    let shape_embed = PleShape::new(dims(8)).unwrap().embed();
    let projection = HostProjection::new(
        HostMatrix::new(
            BRANCHES * 8,
            shape_embed,
            values(BRANCHES * 8 * shape_embed, 1, 0.05),
        )
        .unwrap(),
        HostMatrix::new(8, shape_embed, values(8 * shape_embed, 2, 0.05)).unwrap(),
        3,
    );
    let short = values(2 * shape_embed - 1, 7, 1.0);
    assert!(matches!(
        projection.project_chunk(&short, 2),
        Err(EngError::BadRequest(_))
    ));
}

#[test]
fn the_batched_chunk_equals_the_per_token_steps_on_the_recorded_rows() {
    let shape = PleShape::new(dims(8)).unwrap();

    // The reference: the live per-token route, capturing each embedding the step projects.
    let seen = Arc::new(Mutex::new(Vec::new()));
    let (vectors, inner) = host(&shape);
    let route = Capturing {
        inner,
        seen: Arc::clone(&seen),
    };
    let mut reference = PleFeed::new(shape, FixtureNgramRows::fixture(), vectors, Box::new(route));
    let mut per_token = Vec::new();
    for (index, &token) in PROMPT.iter().enumerate() {
        let plan = reference.plan(token).unwrap();
        let gathered = reference.gather(&plan).unwrap();
        let stream = values(BRANCHES * 8, 50 + index, 1.0);
        per_token.push(reference.update(token, &gathered, &stream).unwrap());
    }
    let embeddings: Vec<f32> = seen.lock().unwrap().iter().flatten().copied().collect();

    // The batch route: one product over the chunk, each row's pair set before its step.
    let (vectors, projection) = host(&shape);
    let fixed = Rc::new(FixedProjection::new());
    let mut batched = PleFeed::with_fixed(
        shape,
        FixtureNgramRows::fixture(),
        vectors,
        Rc::clone(&fixed),
    );
    let pairs = projection.project_chunk(&embeddings, PROMPT.len()).unwrap();
    for (index, (&token, pair)) in PROMPT.iter().zip(pairs).enumerate() {
        let plan = batched.plan(token).unwrap();
        let gathered = batched.gather(&plan).unwrap();
        let stream = values(BRANCHES * 8, 50 + index, 1.0);
        batched.set_fixed(pair).unwrap();
        let update = batched.update(token, &gathered, &stream).unwrap();
        assert!(
            update
                .iter()
                .zip(&per_token[index])
                .all(|(a, b)| a.to_bits() == b.to_bits()),
            "row {index}: the batched update differs from the per-token step"
        );
    }
}

#[test]
fn an_all_negative_zero_row_keeps_its_sign_in_the_chunk_product() {
    // `Sum for f32` folds from -0.0, so `matvec` returns -0.0 for a row of +1 weights against
    // an all-(-0.0) embedding; the chunk lanes must fold from the same identity, or a zeroed
    // embedding would project to +0.0 on one path and -0.0 on the other.
    let shape = PleShape::new(dims(8)).unwrap();
    let embed = shape.embed();
    let (hidden, width) = (8, BRANCHES * 8);
    let build = || {
        HostProjection::new(
            HostMatrix::new(width, embed, vec![1.0f32; width * embed]).unwrap(),
            HostMatrix::new(hidden, embed, vec![1.0f32; hidden * embed]).unwrap(),
            3,
        )
    };
    let projection = build();
    let mut per_token = build();
    let embeddings = vec![-0.0f32; 2 * embed];
    let chunk = projection.project_chunk(&embeddings, 2).unwrap();
    for row in 0..2 {
        let want = per_token
            .project(&embeddings[row * embed..(row + 1) * embed])
            .unwrap();
        assert!(
            chunk[row]
                .keys
                .iter()
                .zip(&want.keys)
                .chain(chunk[row].value.iter().zip(&want.value))
                .all(|(a, b)| a.to_bits() == b.to_bits()),
            "row {row}: the chunk product lost the sign of a zero fold"
        );
    }
}

#[test]
fn the_packed_chunk_embeddings_match_the_per_token_step_embeddings() {
    // `PleFeed::chunk_embedding` is the assembly `pack_feeds::begin_chunk` builds its start
    // vectors from (plan_after + gather + concat, unscaled); the per-token step builds its
    // own from `plan` + `gather`. Pin the two together bit for bit — they agree because
    // `WEIGHT_SCALE` is one and both concatenate the same gathered rows in the same order.
    let shape = PleShape::new(dims(8)).unwrap();

    let seen = Arc::new(Mutex::new(Vec::new()));
    let (vectors, inner) = host(&shape);
    let mut reference = PleFeed::new(
        shape,
        FixtureNgramRows::fixture(),
        vectors,
        Box::new(Capturing {
            inner,
            seen: Arc::clone(&seen),
        }),
    );
    for (index, &token) in PROMPT.iter().enumerate() {
        let plan = reference.plan(token).unwrap();
        let gathered = reference.gather(&plan).unwrap();
        let stream = values(BRANCHES * 8, 50 + index, 1.0);
        reference.update(token, &gathered, &stream).unwrap();
    }
    let step_embeddings: Vec<Vec<f32>> = seen.lock().unwrap().clone();

    let (vectors, _projection) = host(&shape);
    let packed = PleFeed::with_fixed(
        shape,
        FixtureNgramRows::fixture(),
        vectors,
        Rc::new(FixedProjection::new()),
    );
    for (index, &token) in PROMPT.iter().enumerate() {
        // Row i plans against the tokens before it in the chunk, as begin_chunk feeds it.
        let (ple_embedding, _rows) = packed.chunk_embedding(&PROMPT[..index], token).unwrap();
        assert_eq!(
            ple_embedding.len(),
            step_embeddings[index].len(),
            "row {index}"
        );
        assert!(
            ple_embedding
                .iter()
                .zip(&step_embeddings[index])
                .all(|(a, b)| a.to_bits() == b.to_bits()),
            "row {index}: the packed embedding differs from the one the step projects"
        );
    }
}

#[test]
fn bulk_pack_feeds_match_ordered_steps_across_resume_and_eos() {
    let hidden = 2;
    let vocab = EOS + 1;
    let source = Box::leak(Box::new(checkpoint(&[(
        EMBED_NAME,
        "BF16",
        vec![vocab, hidden],
        vec![0; (vocab * hidden * 2) as usize],
    )])));
    let baseline = feed_on(hidden);
    let bulk = feed_on(hidden);
    let reader = bulk.rows().reader(2).unwrap();
    let mut serial = PackFeeds::new(source, baseline, hidden as usize, BRANCHES, None);
    let mut batched = PackFeeds::new(source, bulk, hidden as usize, BRANCHES, Some(reader));

    let start = serial.begin(PROMPT[0]).unwrap();
    serial.ple_update(PROMPT[0], &start.stream).unwrap();
    let (history, ring) = serial.ple_state().unwrap();
    batched.ple_resume(history, ring).unwrap();

    let tokens = [PROMPT[1], EOS, PROMPT[2], PROMPT[2], PROMPT[2], PROMPT[2]];
    // An invalid last token must leave the committed state intact for the retry.
    assert!(batched.begin_chunk(&[tokens[0], vocab], true).is_err());
    assert_eq!(batched.ple_state(), serial.ple_state());

    assert!(batched.take_feed_profile().is_none());
    let starts = batched.begin_chunk(&tokens, true).unwrap();
    assert_eq!(starts.len(), tokens.len());
    for (&token, bulk_start) in tokens.iter().zip(starts) {
        let baseline = serial.begin(token).unwrap();
        assert_eq!(bulk_start.stream, baseline.stream);
        assert!(
            bulk_start
                .ple_embedding
                .iter()
                .map(|value| value.to_bits())
                .eq(baseline.ple_embedding.iter().map(|value| value.to_bits()))
        );
        let stream = values(BRANCHES * hidden as usize, token as usize, 1.0);
        assert_eq!(
            batched.ple_update(token, &stream).unwrap(),
            serial.ple_update(token, &stream).unwrap(),
        );
    }
    assert_eq!(batched.ple_state(), serial.ple_state());

    let token = PROMPT[0];
    batched.begin_chunk(&[token], true).unwrap();
    let profile = batched.take_feed_profile().unwrap();
    assert_eq!((profile.serial_rows, profile.bulk_rows), (1, tokens.len()));
    assert!(!profile.token_embedding.is_zero());
    assert!(!profile.serial_ngram.is_zero());
    assert!(!profile.bulk_plan_submit.is_zero());
    assert!(!profile.bulk_join.is_zero());
    assert!(!profile.bulk_assembly.is_zero());
    assert!(batched.take_feed_profile().is_none());
    assert!(serial.take_feed_profile().is_none());

    batched.begin_chunk(&[token], true).unwrap();
    batched.reset();
    assert!(batched.take_feed_profile().is_none());
}

/// The values `ple_update` feeds the step for `token`: deterministic and token-specific.
fn stream_of(hidden: usize, token: u32) -> Vec<f32> {
    values(BRANCHES * hidden, token as usize, 1.0)
}

/// A feed whose history and ring come from stepping `fed` one token at a time.
fn stepped_feed(hidden: u32, fed: &[u32]) -> PleFeed {
    let mut feed = feed_on(hidden);
    for &token in fed {
        let plan = feed.plan(token).unwrap();
        let gathered = feed.gather(&plan).unwrap();
        feed.update(token, &gathered, &stream_of(hidden as usize, token))
            .unwrap();
    }
    feed
}

fn local_rows(plan: &crate::family::qwen::flash_next::ple::RowPlan) -> Vec<u64> {
    plan.rows.iter().map(|&(_, row)| u64::from(row)).collect()
}

#[test]
fn a_chunk_row_plans_against_the_history_the_step_gives_it_wherever_eos_falls() {
    // `plan_after` is what the serial chunk path plans each row with. It must pick the rows the
    // per-token step picks: the end-of-sequence token empties the history, so the token after
    // it hashes against no previous tokens whatever came before.
    let hidden = 8u32;
    let chunks: [&[u32]; 7] = [
        &[PROMPT[2], EOS, PROMPT[3], PROMPT[4]],
        &[EOS, PROMPT[2], PROMPT[3]],
        &[PROMPT[2], PROMPT[3], EOS],
        &[PROMPT[2], EOS, EOS, PROMPT[3]],
        &[
            PROMPT[2], PROMPT[3], PROMPT[4], EOS, PROMPT[0], PROMPT[1], PROMPT[2],
        ],
        &[EOS],
        &[PROMPT[3], PROMPT[4]],
    ];
    // Committed histories of zero, one and two tokens, and one ending on EOS.
    let committed: [&[u32]; 4] = [
        &[],
        &[PROMPT[0]],
        &[PROMPT[0], PROMPT[1]],
        &[PROMPT[0], EOS],
    ];
    for fed in committed {
        for chunk in chunks {
            let planned = stepped_feed(hidden, fed);
            let mut stepper = stepped_feed(hidden, fed);
            for (index, &token) in chunk.iter().enumerate() {
                let by_step = local_rows(&stepper.plan(token).unwrap());
                let by_chunk = local_rows(&planned.plan_after(&chunk[..index], token).unwrap());
                assert_eq!(
                    by_chunk, by_step,
                    "committed {fed:?}, chunk {chunk:?}, row {index}"
                );
                let gathered = stepper.gather(&stepper.plan(token).unwrap()).unwrap();
                stepper
                    .update(token, &gathered, &stream_of(hidden as usize, token))
                    .unwrap();
            }
            let by_plan_chunk: Vec<Vec<u64>> = planned.plan_chunk(chunk).unwrap().per_token;
            for (index, &token) in chunk.iter().enumerate() {
                assert_eq!(
                    by_plan_chunk[index],
                    local_rows(&planned.plan_after(&chunk[..index], token).unwrap()),
                    "committed {fed:?}, chunk {chunk:?}, row {index}: bulk planner"
                );
            }
        }
    }
}

/// A `PackFeeds` over a fixture n-gram table and a zero BF16 embedding table, with the row pool for
/// a set `reader`. The checkpoint is leaked because the feeds borrow it for the process.
fn pack_feeds(hidden: u32, reader: Option<RowReader>) -> PackFeeds {
    let vocab = EOS + 1;
    let source = Box::leak(Box::new(checkpoint(&[(
        EMBED_NAME,
        "BF16",
        vec![vocab, hidden],
        vec![0; (vocab * hidden * 2) as usize],
    )])));
    PackFeeds::new(source, feed_on(hidden), hidden as usize, BRANCHES, reader)
}

/// The feed's pooled reader, as `build_driver` makes it.
fn pooled(hidden: u32) -> RowReader {
    let feed = feed_on(hidden);
    feed.rows().reader(2).unwrap()
}

fn assert_same_bits(left: &[f32], right: &[f32], what: &str) {
    assert!(
        left.iter()
            .map(|value| value.to_bits())
            .eq(right.iter().map(|value| value.to_bits())),
        "{what}"
    );
}

/// Runs `chunk` through all three feeds. It requires every start vector, every PLE update and the
/// final PLE state to agree bit for bit. `stepped` starts one token at a time. `serial` takes the
/// whole chunk through the serial chunk path, and `bulk` takes it through the row pool.
fn feed_chunk_three_ways(
    stepped: &mut PackFeeds,
    serial: &mut PackFeeds,
    bulk: &mut PackFeeds,
    chunk: &[u32],
    hidden: usize,
) {
    let serial_starts = serial.begin_chunk(chunk, false).unwrap();
    let bulk_starts = bulk.begin_chunk(chunk, false).unwrap();
    assert_eq!(serial_starts.len(), chunk.len());
    assert_eq!(bulk_starts.len(), chunk.len());
    for (index, &token) in chunk.iter().enumerate() {
        let truth = stepped.begin(token).unwrap();
        for (name, start) in [
            ("serial", &serial_starts[index]),
            ("bulk", &bulk_starts[index]),
        ] {
            assert_eq!(start.stream, truth.stream, "{name} {chunk:?} row {index}");
            assert_same_bits(
                &start.ple_embedding,
                &truth.ple_embedding,
                &format!("{name} PLE embedding, chunk {chunk:?} row {index}"),
            );
        }
        let stream = stream_of(hidden, token);
        let want = stepped.ple_update(token, &stream).unwrap();
        assert_eq!(
            serial.ple_update(token, &stream).unwrap(),
            want,
            "serial update, chunk {chunk:?} row {index}"
        );
        assert_eq!(
            bulk.ple_update(token, &stream).unwrap(),
            want,
            "bulk update, chunk {chunk:?} row {index}"
        );
    }
    assert_eq!(serial.ple_state(), stepped.ple_state(), "serial {chunk:?}");
    assert_eq!(bulk.ple_state(), stepped.ple_state(), "bulk {chunk:?}");
}

#[test]
fn bulk_and_serial_chunks_and_per_token_steps_agree_bit_for_bit_with_eos_mid_chunk() {
    let hidden = 2u32;
    let mut stepped = pack_feeds(hidden, None);
    let mut serial = pack_feeds(hidden, None);
    let mut bulk = pack_feeds(hidden, Some(pooled(hidden)));
    // The first chunk opens with a history of zero tokens; the later chunks open on the
    // histories the earlier ones left, one of them ending on EOS.
    let chunks: [&[u32]; 6] = [
        &[PROMPT[0], PROMPT[1]],
        &[PROMPT[2], EOS, PROMPT[3], PROMPT[3], PROMPT[4]],
        &[PROMPT[0], PROMPT[1], PROMPT[2], EOS],
        &[PROMPT[3], PROMPT[4]],
        &[EOS, PROMPT[0], PROMPT[1]],
        &[PROMPT[2], EOS, EOS, PROMPT[4]],
    ];
    for chunk in chunks {
        feed_chunk_three_ways(&mut stepped, &mut serial, &mut bulk, chunk, hidden as usize);
    }
}

#[test]
fn a_failed_bulk_read_fails_that_chunk_alone_and_the_retry_matches_the_serial_chunk() {
    use std::sync::atomic::{AtomicBool, Ordering};

    let hidden = 2u32;
    // A pool whose first read fails and whose later reads decode the real rows.
    let table = FixtureNgramRows::fixture();
    let failed_once = Arc::new(AtomicBool::new(false));
    let reader = RowReader::with_reader(
        Arc::new({
            let (table, failed_once) = (Arc::clone(&table), Arc::clone(&failed_once));
            move |rows: &[u64]| {
                if !failed_once.swap(true, Ordering::SeqCst) {
                    return Err(EngError::Checkpoint("test: the n-gram read failed".into()));
                }
                let mut out = Vec::with_capacity(rows.len() * ROW_DIM);
                for &row in rows {
                    out.extend(table.decode(row)?);
                }
                Ok(out)
            }
        }),
        2,
    )
    .unwrap();
    let mut bulk = pack_feeds(hidden, Some(reader));
    let mut serial = pack_feeds(hidden, None);
    let mut stepped = pack_feeds(hidden, None);
    let first: &[u32] = &[PROMPT[0], PROMPT[1]];
    let chunk: &[u32] = &[PROMPT[2], EOS, PROMPT[3], PROMPT[4]];

    match bulk.begin_chunk(first, true) {
        Err(EngError::Checkpoint(message)) => assert!(message.contains("read failed"), "{message}"),
        other => panic!("{:?}", other.map(|starts| starts.len())),
    }
    // The failed chunk changed nothing the next one reads: not the PLE state, not the profile.
    assert_eq!(bulk.ple_state(), serial.ple_state());
    assert!(bulk.take_feed_profile().is_none());
    // The same request goes on: the chunk and the ones after it match the other routes.
    for chunk in [first, chunk, &[PROMPT[1], PROMPT[2], PROMPT[3]]] {
        feed_chunk_three_ways(&mut stepped, &mut serial, &mut bulk, chunk, hidden as usize);
    }
}

#[test]
fn the_feed_profile_survives_unprofiled_calls_until_it_is_taken() {
    let hidden = 2u32;
    let mut feeds = pack_feeds(hidden, Some(pooled(hidden)));
    let chunk = [PROMPT[0], PROMPT[1], PROMPT[2]];
    feeds.begin_chunk(&chunk, true).unwrap();
    for &token in &chunk {
        feeds
            .ple_update(token, &stream_of(hidden as usize, token))
            .unwrap();
    }
    // Decode steps and an unprofiled chunk follow, as they do within one request.
    let token = PROMPT[3];
    feeds.begin(token).unwrap();
    feeds
        .ple_update(token, &stream_of(hidden as usize, token))
        .unwrap();
    feeds.begin_chunk(&[PROMPT[4], PROMPT[0]], false).unwrap();
    let profile = feeds.take_feed_profile().expect("the profile was dropped");
    assert_eq!((profile.serial_rows, profile.bulk_rows), (0, chunk.len()));
    assert!(!profile.bulk_join.is_zero());
    assert!(feeds.take_feed_profile().is_none());
}
