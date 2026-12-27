//! The feeds against the committed real rows of the Flash-Next n-gram table fixture.
//!
//! - Rows: `tests/fixtures/flash_next_exl3_ngram` carries the real hash metadata and the 80 real
//!   decoded rows of a five-token prompt (16 per token). Hashing the prompt through
//!   `ple::plan_rows` / `plan_chunk_rows` must land on the recorded global rows. The pool read must
//!   return the recorded decoded bits. Both requirements must hold for any thread count, any
//!   request order, and with repeats.
//! - Start block: a recording sink shows the write order and that a refusal writes nothing.

use std::{
    collections::HashMap,
    sync::{
        Arc, Condvar, Mutex,
        atomic::{AtomicBool, Ordering},
    },
    time::Duration,
};

use serde_json::Value;

use super::{
    DEFAULT_THREADS, NGRAM_PAGE_CACHE_RESERVE_BYTES, RowReader, StartShape, StartSink, global_rows,
    ngram_staging_bytes, plan_chunk, write_start,
};
use crate::{
    EngError,
    family::qwen::flash_next::ple::{self, PleDims, PleShape, PleWeights, ROW_DIM},
};

const MANIFEST_JSON: &str =
    include_str!("../../../../../../tests/fixtures/flash_next_exl3_ngram/manifest.json");
const DECODED: &[u8] =
    include_bytes!("../../../../../../tests/fixtures/flash_next_exl3_ngram/decoded_f32.bin");

const PROMPT: [u32; 5] = [760, 6511, 314, 9338, 369];
const EOS: u32 = 248_044;

fn dims() -> PleDims {
    PleDims {
        branches: 4,
        hidden: 2560,
        ngram: 3,
        heads_per_ngram: 8,
        head_dim: ROW_DIM as u32,
        conv_kernel: 4,
        eos: EOS,
        eps: 1e-6,
    }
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

/// The hash tensors and decoded rows of the committed fixture, as the feed reads them.
struct Hash {
    multipliers: Vec<i64>,
    vocab: Vec<i64>,
    offsets: Vec<i64>,
    shard_rows: [u64; 1],
    rows: HashMap<u64, usize>,
}

impl Hash {
    fn fixture() -> Arc<Self> {
        let recorded = recorded_rows();
        let rows = recorded
            .iter()
            .enumerate()
            .map(|(idx, &id)| (id, idx))
            .collect();
        Arc::new(Self {
            multipliers: manifest_integers("layer_multipliers"),
            vocab: manifest_integers("head_vocab_sizes"),
            offsets: manifest_integers("head_offsets"),
            shard_rows: [manifest_row_count()],
            rows,
        })
    }

    fn total_rows(&self) -> u64 {
        self.shard_rows[0]
    }

    fn read_row(&self, row: u64) -> Result<Vec<f32>, EngError> {
        if row >= self.total_rows() {
            return Err(EngError::Checkpoint(format!(
                "n-gram row {row} is outside the {} table rows",
                self.total_rows()
            )));
        }
        let max_head_end = self
            .offsets
            .last()
            .copied()
            .and_then(|off| self.vocab.last().map(|&sz| off as u64 + sz as u64))
            .unwrap_or(0);
        if row >= max_head_end {
            return Err(EngError::BadRequest(format!(
                "n-gram row {row} falls outside every hash head"
            )));
        }
        let idx = *self
            .rows
            .get(&row)
            .ok_or_else(|| EngError::BadRequest(format!("fixture has no row {row}")))?;
        Ok((0..ROW_DIM)
            .map(|pos| {
                let at = (idx * ROW_DIM + pos) * 4;
                f32::from_le_bytes(DECODED[at..at + 4].try_into().unwrap())
            })
            .collect())
    }

    /// The planner's view: only the hash tensors and the one virtual table are read.
    fn weights<'a>(&'a self, unit: &'a [(); 1], key: &'a ()) -> PleWeights<'a, ()> {
        PleWeights {
            multipliers: &self.multipliers,
            vocab: &self.vocab,
            offsets: &self.offsets,
            shards: unit,
            shard_rows: &self.shard_rows,
            weight_scale: 1.0,
            key,
            value: key,
            norm_key: &[],
            norm_query: &[],
            norm_conv: &[],
            conv: &[],
        }
    }
}

fn recorded_rows() -> Vec<u64> {
    manifest_integers("global_rows")
        .into_iter()
        .map(|row| row as u64)
        .collect()
}

/// The recorded decoded bits of the `index`-th recorded row.
fn recorded_values(index: usize) -> Vec<u32> {
    (0..ROW_DIM)
        .map(|position| {
            let at = (index * ROW_DIM + position) * 4;
            u32::from_le_bytes(DECODED[at..at + 4].try_into().unwrap())
        })
        .collect()
}

fn bits(values: &[f32]) -> Vec<u32> {
    values.iter().map(|v| v.to_bits()).collect()
}

fn reader(fixture: &Arc<Hash>, threads: usize) -> RowReader {
    let fixture = Arc::clone(fixture);
    RowReader::with_reader(
        Arc::new(move |rows: &[u64]| {
            let mut out = Vec::with_capacity(rows.len() * ROW_DIM);
            for &row in rows {
                out.extend(fixture.read_row(row)?);
            }
            Ok(out)
        }),
        threads,
    )
    .unwrap()
}

#[test]
fn hashing_the_prompt_lands_on_the_recorded_rows_token_by_token_and_as_a_chunk() {
    let hash = Hash::fixture();
    let (unit, key) = ([()], ());
    let weights = hash.weights(&unit, &key);
    let shape = PleShape::new(dims()).unwrap();
    let recorded = recorded_rows();
    assert_eq!(recorded.len(), 80);

    // One token at a time, carrying the history (the decode path).
    let mut history = Vec::new();
    for (index, &token) in PROMPT.iter().enumerate() {
        let plan = ple::plan_rows(&shape, &weights, &history, token).unwrap();
        let rows = global_rows(&plan.rows, &hash.shard_rows).unwrap();
        assert_eq!(
            rows,
            recorded[index * 16..(index + 1) * 16],
            "token {index}"
        );
        history = plan.history;
    }

    // The whole chunk at once (the prefill path), from an empty history.
    let chunk = plan_chunk(&shape, &weights, &[], &PROMPT).unwrap();
    assert_eq!(chunk.all(), recorded);
    assert_eq!(chunk.history, history);
    assert_eq!(chunk.history, vec![9338, 369]);

    // Split in two chunks the history carries over.
    let first = plan_chunk(&shape, &weights, &[], &PROMPT[..2]).unwrap();
    let second = plan_chunk(&shape, &weights, &first.history, &PROMPT[2..]).unwrap();
    assert_eq!([first.all(), second.all()].concat(), recorded);
}

#[test]
fn the_pool_returns_the_recorded_bits_for_any_thread_count_order_and_repeats() {
    let file = Hash::fixture();
    let recorded = recorded_rows();
    // Reversed, every row twice: the block is sorted and distinct whatever the request.
    let request: Vec<u64> = recorded
        .iter()
        .rev()
        .chain(recorded.iter())
        .copied()
        .collect();
    for threads in [1, 2, 3, 7, 32, 500] {
        let reader = reader(&file, threads);
        let block = reader.read(&request).unwrap();
        let mut distinct = recorded.clone();
        distinct.sort_unstable();
        distinct.dedup();
        assert_eq!(block.ids(), distinct, "{threads} threads");
        assert_eq!(block.len(), distinct.len());
        for (index, &row) in recorded.iter().enumerate() {
            assert_eq!(
                bits(block.get(row).unwrap()),
                recorded_values(index),
                "{threads} threads, row {row}"
            );
        }
        let absent = (recorded[0] + 1..)
            .find(|row| !recorded.contains(row))
            .unwrap();
        assert!(block.get(absent).is_none());
    }
}

#[test]
fn a_token_embedding_is_its_sixteen_rows_in_head_order_times_the_scale() {
    let file = Hash::fixture();
    let hash = &file;
    let (unit, key) = ([()], ());
    let weights = hash.weights(&unit, &key);
    let shape = PleShape::new(dims()).unwrap();
    let chunk = plan_chunk(&shape, &weights, &[], &PROMPT).unwrap();
    let block = reader(&file, DEFAULT_THREADS).read(&chunk.all()).unwrap();
    assert_eq!(block.len(), 80);
    for (token, rows) in chunk.per_token.iter().enumerate() {
        let embedding = block.embedding(rows, 1.0).unwrap();
        assert_eq!(embedding.len(), shape.embed());
        let want: Vec<u32> = (0..16)
            .flat_map(|head| recorded_values(token * 16 + head))
            .collect();
        assert_eq!(bits(&embedding), want, "token {token}");
        let doubled = block.embedding(rows, 2.0).unwrap();
        assert!(doubled.iter().zip(&embedding).all(|(a, b)| *a == b * 2.0));
    }
    assert!(block.embedding(&[chunk.per_token[0][0] + 1], 1.0).is_err());
}

#[test]
fn submissions_overlap_and_an_empty_or_failing_read_is_reported() {
    let file = Hash::fixture();
    let recorded = recorded_rows();
    let reader = reader(&file, 8);
    // Two reads in flight at once, awaited in the other order.
    let a = reader.submit(&recorded[..40]).unwrap();
    let b = reader.submit(&recorded[40..]).unwrap();
    let (b, a) = (b.wait().unwrap(), a.wait().unwrap());
    assert_eq!((a.len(), b.len()), (40, 40));
    assert_eq!(bits(b.get(recorded[79]).unwrap()), recorded_values(79));

    let empty = reader.read(&[]).unwrap();
    assert_eq!(empty.len(), 0);

    // A row in the padding after the last head decodes to no head: BadRequest, not a panic.
    let past_heads = file.total_rows() - 10;
    match reader.read(&[recorded[0], past_heads]) {
        Err(EngError::BadRequest(message)) => assert!(message.contains("hash head"), "{message}"),
        other => panic!("{other:?}"),
    }
    // A row outside the table is refused by the file.
    assert!(reader.read(&[file.total_rows()]).is_err());
    // The pool still works after a failed read.
    assert_eq!(reader.read(&recorded[..16]).unwrap().len(), 16);
}

#[derive(Default)]
struct Recorder {
    events: Vec<String>,
}

impl StartSink for Recorder {
    fn write_step_params(&mut self, token: i32, pos: i32) -> Result<(), EngError> {
        self.events.push(format!("params {token} {pos}"));
        Ok(())
    }
    fn write_stream(&mut self, stream: &[f32]) -> Result<(), EngError> {
        self.events.push(format!("stream {}", stream.len()));
        Ok(())
    }
    fn write_ple_embedding(&mut self, embedding: &[f32]) -> Result<(), EngError> {
        self.events.push(format!("embedding {}", embedding.len()));
        Ok(())
    }
}

/// A sampler vocabulary of 248,070 inside an embedding table of 248,320 rows: ids 248,070 to
/// 248,319 are padding rows. The padding rows would embed and run, but the argmax can never
/// draw them.
const SHAPE: StartShape = StartShape {
    sampler_vocab: 248_070,
    stream: 8,
    ple_embed: 4,
};

#[test]
fn a_token_start_writes_the_params_then_the_stream_then_the_embedding() {
    let mut sink = Recorder::default();
    write_start(&mut sink, &SHAPE, 760, 12, &[0.0; 8], &[0.0; 4]).unwrap();
    assert_eq!(sink.events, ["params 760 12", "stream 8", "embedding 4"]);
}

#[test]
fn a_refused_token_start_writes_nothing() {
    for (token, stream, embedding, pos, want) in [
        // The padding rows inside the table, first, middle, last; the first row above the table.
        (248_070u32, 8usize, 4usize, 0usize, "sampler vocabulary"),
        (248_100, 8, 4, 0, "sampler vocabulary"),
        (248_319, 8, 4, 0, "sampler vocabulary"),
        (248_320, 8, 4, 0, "sampler vocabulary"),
        (u32::MAX, 8, 4, 0, "sampler vocabulary"),
        (1, 7, 4, 0, "start stream has 7"),
        (1, 8, 5, 0, "PLE embedding has 5"),
        (1, 8, 4, usize::MAX, "position does not fit an i32"),
    ] {
        let mut sink = Recorder::default();
        let result = write_start(
            &mut sink,
            &SHAPE,
            token,
            pos,
            &vec![0.0; stream],
            &vec![0.0; embedding],
        );
        match result {
            Err(EngError::BadRequest(message)) => {
                assert!(message.contains(want), "{message} (wanted {want})");
                if want == "sampler vocabulary" {
                    assert!(message.contains(&format!("token id {token}")), "{message}");
                }
            }
            other => panic!("{other:?}"),
        }
        assert!(sink.events.is_empty(), "{:?}", sink.events);
    }
    // The last id the sampler can draw is accepted.
    let mut sink = Recorder::default();
    write_start(&mut sink, &SHAPE, 248_069, 0, &[0.0; 8], &[0.0; 4]).unwrap();
    assert_eq!(sink.events.len(), 3);
}

#[test]
fn global_rows_adds_the_start_of_each_table_and_refuses_a_missing_table() {
    let shard_rows = [10u64, 5, 7];
    assert_eq!(
        global_rows(&[(0, 3), (1, 0), (2, 6), (1, 4)], &shard_rows).unwrap(),
        [3, 10, 21, 14]
    );
    assert!(global_rows(&[(3, 0)], &shard_rows).is_err());
    assert!(global_rows(&[(0, 0)], &[u64::MAX, 1]).is_err());
}

/// The reader's runs sleep, so reads submitted together are in flight together. The reader's values
/// name the row (`row as f32` repeated), so a block can be checked without a table.
fn named_reader(threads: usize, delay: Duration) -> RowReader {
    RowReader::with_reader(
        Arc::new(move |rows: &[u64]| {
            std::thread::sleep(delay);
            Ok(rows
                .iter()
                .flat_map(|&row| std::iter::repeat_n(row as f32, ROW_DIM))
                .collect())
        }),
        threads,
    )
    .unwrap()
}

#[test]
fn a_split_gives_every_thread_a_run_and_the_runs_cover_the_rows_once() {
    let reader = named_reader(4, Duration::ZERO);
    for n in [1u64, 3, 4, 5, 7, 33, 100] {
        let rows: Vec<u64> = (0..n).map(|i| i * 3 + 1).collect();
        let block = reader.read(&rows).unwrap();
        assert_eq!(block.ids(), rows, "n = {n}");
        for &row in &rows {
            assert!(block.get(row).unwrap().iter().all(|v| *v == row as f32));
        }
    }
}

#[test]
fn reads_in_flight_together_spread_over_the_pool_instead_of_queuing_on_the_first_workers() {
    // 8 workers, 4 rows per read: the parts of read A sit on workers 0-3 and the parts of read B on
    // workers 4-7. Each part waits for all 8 to be in flight. Without the rotation, B queues behind
    // A and the eighth part never arrives. The time limit only ends a failing run.
    let in_flight = Arc::new((Mutex::new(0usize), Condvar::new()));
    let counter = Arc::clone(&in_flight);
    let reader = RowReader::with_reader(
        Arc::new(move |rows: &[u64]| {
            let (count, arrived) = &*counter;
            let mut count = count.lock().unwrap();
            *count += 1;
            arrived.notify_all();
            let (_count, limit) = arrived
                .wait_timeout_while(count, Duration::from_secs(20), |count| *count < 8)
                .unwrap();
            if limit.timed_out() {
                return Err(EngError::Checkpoint("the reads queued".into()));
            }
            Ok(vec![0.0; rows.len() * ROW_DIM])
        }),
        8,
    )
    .unwrap();
    let a = reader.submit(&[1, 2, 3, 4]).unwrap();
    let b = reader.submit(&[5, 6, 7, 8]).unwrap();
    let (b, a) = (b.wait().unwrap(), a.wait().unwrap());
    assert_eq!((a.len(), b.len()), (4, 4));
}

#[test]
fn a_pending_read_completes_after_the_reader_is_dropped() {
    let reader = named_reader(3, Duration::from_millis(20));
    let pending = reader.submit(&[10, 11, 12, 13, 14]).unwrap();
    drop(reader);
    let block = pending.wait().unwrap();
    assert_eq!(block.ids(), [10, 11, 12, 13, 14]);
}

#[test]
fn a_panicking_reader_thread_fails_that_read_and_the_pool_keeps_serving() {
    // One worker, so every submit lands on it. The first run panics; the worker survives it.
    let tripped = Arc::new(AtomicBool::new(false));
    let flag = Arc::clone(&tripped);
    let reader = RowReader::with_reader(
        Arc::new(move |rows: &[u64]| {
            if rows.contains(&13) && !flag.swap(true, Ordering::SeqCst) {
                panic!("test: the reader panics on row 13");
            }
            Ok(rows
                .iter()
                .flat_map(|&row| std::iter::repeat_n(row as f32, ROW_DIM))
                .collect())
        }),
        1,
    )
    .unwrap();
    match reader.read(&[12, 13]) {
        Err(EngError::Checkpoint(message)) => {
            assert!(message.contains("panicked"), "{message}");
            assert!(message.contains("row 13"), "{message}");
        }
        other => panic!("{other:?}"),
    }
    // Later reads, on the same worker, are served and carry the right rows.
    for _ in 0..3 {
        let block = reader.read(&[12, 13]).unwrap();
        assert_eq!(block.ids(), [12, 13]);
        assert!(block.get(13).unwrap().iter().all(|v| *v == 13.0));
    }
}

#[test]
fn a_failing_part_fails_the_whole_read_and_the_other_parts_do_not_leak_into_the_next() {
    // Four workers, eight rows: two rows per part. The part that holds row 5 fails; the rest
    // succeed. The read reports the failure, and the next read on the same pool is whole.
    let reader = RowReader::with_reader(
        Arc::new(|rows: &[u64]| {
            if rows.contains(&5) {
                return Err(EngError::Checkpoint("test: row 5 is unreadable".to_owned()));
            }
            Ok(rows
                .iter()
                .flat_map(|&row| std::iter::repeat_n(row as f32, ROW_DIM))
                .collect())
        }),
        4,
    )
    .unwrap();
    let rows: Vec<u64> = (0..8).collect();
    match reader.read(&rows) {
        Err(EngError::Checkpoint(message)) => assert!(message.contains("row 5"), "{message}"),
        other => panic!("{other:?}"),
    }
    let others: Vec<u64> = vec![0, 1, 2, 3, 6, 7, 8, 9];
    let block = reader.read(&others).unwrap();
    assert_eq!(block.ids(), others);
    assert!(block.get(9).unwrap().iter().all(|v| *v == 9.0));
}

#[test]
fn the_budget_line_is_no_reserved_page_cache_and_a_staging_bound_per_chunk() {
    assert_eq!(NGRAM_PAGE_CACHE_RESERVE_BYTES, 0);
    // 4096 tokens x 16 rows: 42 MB of decoded values, 44 MB with ids and the run copies.
    assert_eq!(ngram_staging_bytes(65_536), 65_536 * 656);
    assert!(ngram_staging_bytes(65_536) < 45 << 20);
    assert_eq!(ngram_staging_bytes(0), 0);
}
