//! The lineage walk of inkling2 on a card through the shared `family::step::walk::feed`: one
//! token stream in pieces of each requested size, then one row at a time; every decode row's
//! logits written to a file and compared outside against the same positions of the one-row walk
//! (a served piece reads no head, and the unified Walk keeps a piece's rows on the device).
//! Test-only; production code is unchanged.

use std::{fs, io::Write, path::Path};

use super::CpuForward;
use crate::EngError;
use crate::family::step::walk::{self, ChunkStep, HeadRows};

/// The positions decoded one row at a time after the pieces; their logits depend on every
/// earlier position's state, so they compare the pieces' state with the one-row walk's.
const DECODE_ROWS: usize = 128;

/// The production CUDA stepper as the shared walk sees it. The dispatch is `feed_rows`': a
/// piece of more than one row takes the grouped prefill when it is supported, one row takes
/// the decode path. The served piece reads no head; this reads the decode rows'.
struct Stepper<'a> {
    model: &'a mut CpuForward,
    /// The piece under test, which the walk cuts.
    piece: usize,
    /// The logits of each row of the piece just run.
    rows: Vec<Vec<f32>>,
}

impl ChunkStep for Stepper<'_> {
    fn family(&self) -> &'static str {
        "inkling2"
    }

    fn chunk_rows(&self) -> usize {
        self.piece
    }

    fn cells(&self) -> usize {
        self.model.context
    }

    fn vocab(&self) -> usize {
        self.model.spec.unpadded_vocab_size as usize
    }

    fn run_chunk(&mut self, tokens: &[u32], pos0: usize) -> Result<(), EngError> {
        assert_eq!(self.model.position, pos0, "the state holds other positions");
        if tokens.len() > 1 && self.model.supports_grouped_prefill() {
            return self.run_grouped(tokens);
        }
        let rows = tokens
            .iter()
            .map(|&t| self.model.token(t, true))
            .collect::<Result<Vec<_>, EngError>>()?;
        self.rows = rows.into_iter().flatten().collect();
        Ok(())
    }

    fn head_row(&self, row: usize) -> Result<Vec<f32>, EngError> {
        Ok(self.rows[row].clone())
    }

    fn drain(&self) -> Result<(), EngError> {
        Ok(())
    }
}

impl Stepper<'_> {
    /// The preamble of `prefill_grouped`, then the piece's rows with their head inputs.
    fn run_grouped(&mut self, tokens: &[u32]) -> Result<(), EngError> {
        let model = &mut *self.model;
        model.materialize_token_rows()?;
        model.prepare_prefill_residency(tokens.len())?;
        model.window = None;
        model.failed = true;
        let mut state = std::mem::take(&mut model.state);
        let rows = model.run_grouped_rows(&mut state, tokens, false)?;
        let logits = rows
            .into_iter()
            .map(|row| {
                let row = model.finish_row(&row.stream, row.taps, true)?;
                model.logits_for_head(row.head_input.as_deref().expect("head input collected"))
            })
            .collect::<Result<Vec<_>, EngError>>()?;
        model.state = state;
        model.position += tokens.len();
        model.failed = false;
        self.rows = logits;
        Ok(())
    }

    /// The stream in this stepper's pieces, cut as the walk cuts them, without reading a head.
    fn run_pieces(&mut self, tokens: &[u32]) -> Result<(), EngError> {
        for (i, piece) in tokens.chunks(self.piece).enumerate() {
            self.run_chunk(piece, i * self.piece)?;
        }
        Ok(())
    }
}

/// The stream of the walk: `<path>` when it is there, else `count` hashed ids inside the
/// vocabulary (the hash of `tests::synthetic_ids`), written to `<path>` for the next run.
fn ids_of(path: &str, count: usize, vocab: usize) -> Vec<u32> {
    if let Ok(text) = fs::read_to_string(path) {
        return text.lines().map(|line| line.parse().unwrap()).collect();
    }
    let mut state = 16_u64 ^ 0x9e37_79b9_7f4a_7c15;
    let ids: Vec<u32> = (0..count)
        .map(|_| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            128 + ((state >> 33) as usize % (vocab - 256)) as u32
        })
        .collect();
    let text = ids
        .iter()
        .map(u32::to_string)
        .collect::<Vec<_>>()
        .join("\n");
    fs::write(path, text).unwrap();
    ids
}

/// Teacher-forces `FIFI_INKLING_TOKENS` tokens (default 2056) through the CUDA forward: the first
/// positions in pieces of `FIFI_INKLING_K_ROWS` (comma list, default `1`) rows, then [`DECODE_ROWS`]
/// one at a time, writing each decode row's logits to `<FIFI_INKLING_ROWS_OUT>.k<rows>` as f32. The
/// one-row piece decodes every position and is the reference. Not a gate: the rows are compared
/// outside.
#[test]
#[ignore = "needs FIFI_INKLING_MODEL_DIR, FIFI_INKLING_ROWS_OUT and a CUDA device; run with --ignored"]
fn card_runs_the_lineage_in_pieces() {
    let (Ok(dir), Ok(out)) = (
        std::env::var("FIFI_INKLING_MODEL_DIR"),
        std::env::var("FIFI_INKLING_ROWS_OUT"),
    ) else {
        eprintln!("skipped: set FIFI_INKLING_MODEL_DIR and FIFI_INKLING_ROWS_OUT");
        return;
    };
    let count: usize = std::env::var("FIFI_INKLING_TOKENS").map_or(2056, |v| v.parse().unwrap());
    let pieces: Vec<usize> = std::env::var("FIFI_INKLING_K_ROWS")
        .map(|list| list.split(',').map(|k| k.parse().unwrap()).collect())
        .unwrap_or_else(|_| vec![1]);
    for &piece in &pieces {
        let opened = std::time::Instant::now();
        let mut model = CpuForward::open(Path::new(&dir), count + 1).unwrap();
        model.enable_cuda(0).unwrap();
        let loaded = std::time::Instant::now();
        let vocab = model.spec.unpadded_vocab_size as usize;
        let ids = ids_of(&format!("{out}.ids"), count, vocab);
        let start = if piece == 1 { 0 } else { count - DECODE_ROWS };
        let mut stepper = Stepper {
            model: &mut model,
            piece,
            rows: Vec::new(),
        };
        stepper.run_pieces(&ids[..start]).unwrap();
        let pieced = std::time::Instant::now();
        // The tail decodes one row at a time, whatever the pieces were.
        stepper.piece = 1;
        let logits = walk::feed(&mut stepper, &ids[start..], start, HeadRows::All).unwrap();
        let decoded = std::time::Instant::now();
        assert_eq!(logits.len(), count - start);
        let mut file = fs::File::create(format!("{out}.k{piece}")).unwrap();
        for row in &logits {
            let bytes: Vec<u8> = row.iter().flat_map(|v| v.to_le_bytes()).collect();
            file.write_all(&bytes).unwrap();
        }
        eprintln!(
            "FIFI_INKLING_K_ROWS {piece}: vocab {vocab}, tokens {count}, positions {start}..{count} decoded one row at a time after pieces of {piece}, one logits row per position written"
        );
        eprintln!(
            "FIFI_INKLING_TIMING {piece}: load {:.2} s, pieces {:.2} s over positions 0..{start}, decode {:.2} s over {start}..{count}",
            (loaded - opened).as_secs_f32(),
            (pieced - loaded).as_secs_f32(),
            (decoded - pieced).as_secs_f32()
        );
    }
}
