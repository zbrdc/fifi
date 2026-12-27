//! Host tests of the window driver over a small scripted family. The family's rows are a pure
//! function of the pending token, so a row's tokens cannot depend on the window it rode in, and
//! every test compares a window against solo runs.

use super::{WindowRows, decode_window, window_chunk_ranges};
use crate::EngError;
use crate::family::executor::{ExecutorOps, GenerationState};
use crate::family::sampler::{Sampler, SamplingParams};
use crate::family::session::{DecodeSession, Limits, TokenStepper};
use crate::tokenizer::{DecodeBatch, DecodeFinish, IncrementalDecoder, Tokenizer};
use std::cell::Cell;
use std::rc::Rc;
use std::sync::atomic::Ordering;

type Result<T> = std::result::Result<T, EngError>;

const VOCAB: usize = 16;
const EOS: u32 = 15;

fn tokenizer() -> Tokenizer {
    let vocab: Vec<String> = (0..VOCAB)
        .map(|id| format!("\"{}\":{id}", char::from(b'a' + id as u8)))
        .collect();
    let json = format!(
        r#"{{"version":"1.0","truncation":null,"padding":null,"added_tokens":[],"normalizer":null,"pre_tokenizer":{{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":false,"use_regex":false}},"post_processor":{{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":false,"use_regex":false}},"decoder":{{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":false,"use_regex":false}},"model":{{"type":"BPE","dropout":null,"unk_token":null,"continuing_subword_prefix":null,"end_of_word_suffix":null,"fuse_unk":false,"byte_fallback":false,"ignore_merges":false,"vocab":{{{}}},"merges":[]}}}}"#,
        vocab.join(",")
    );
    Tokenizer::from_bytes(json.as_bytes()).expect("tokenizer")
}

fn generation(limit: u32) -> GenerationState {
    GenerationState::new(IncrementalDecoder::new(&tokenizer())).with_max_tokens(limit)
}

fn sampled_generation(limit: u32, seed: u64) -> GenerationState {
    let params = SamplingParams::new(1.0, 1.0, 0).expect("params");
    GenerationState::with_sampler(
        IncrementalDecoder::new(&tokenizer()),
        Sampler::new(params, seed),
    )
    .with_max_tokens(limit)
}

/// The next token of a row: a function of its pending token alone. It never lands on `EOS`
/// from a token below 8, so a script that wants an EOS starts from a token that maps to it.
fn next_of(token: u32) -> u32 {
    (token * 5 + 3) % VOCAB as u32
}

fn logits_of(token: u32) -> Vec<f32> {
    let mut row = vec![0.0; VOCAB];
    row[next_of(token) as usize] = 4.0;
    row
}

#[derive(Default)]
struct RowSession {
    core: DecodeSession,
    fed: usize,
}

struct RowStepper<'a> {
    fed: &'a mut usize,
}

impl TokenStepper for RowStepper<'_> {
    const OPERATION: &'static str = "rows";

    fn feed(&mut self, _token: u32) -> Result<()> {
        *self.fed += 1;
        Ok(())
    }

    fn logits(&mut self, token: u32) -> Result<Vec<f32>> {
        *self.fed += 1;
        Ok(logits_of(token))
    }

    fn fed(&self) -> usize {
        *self.fed
    }

    fn reset(&mut self) -> Result<()> {
        *self.fed = 0;
        Ok(())
    }
}

struct Permit(Rc<Cell<u64>>, u64);

impl Drop for Permit {
    fn drop(&mut self) {
        self.0.set(self.0.get() - self.1);
    }
}

struct Rows {
    max: usize,
    /// Runtime caller-window limit, independent of the direct body used by a real device.
    window_limit: usize,
    eos: Vec<u32>,
    growth: u64,
    cap: u64,
    used: Rc<Cell<u64>>,
    step_calls: usize,
    stepped_rows: Vec<usize>,
    fail_after_step: Option<EngError>,
    short_result: bool,
    /// The index among the stepped rows whose logits come back too narrow to sample.
    narrow_row: Option<usize>,
    /// Makes `row_growth` fail for a session whose pending token is this one.
    growth_error_on: Option<u32>,
    /// Makes `reserve_growth` fail with a refusal that is not a memory denial.
    reserve_error: bool,
    /// The family draws the next token of every row itself, as a device sampler would.
    device_draw: bool,
    /// Calls of `step_rows_drawn`.
    drawn_calls: usize,
    /// Opt-in atomic window semantics (prevalidate all rows before mutations; outer-error sampling).
    atomic: bool,
}

impl Rows {
    fn new(max: usize) -> Self {
        Self {
            max,
            window_limit: max,
            eos: vec![EOS],
            growth: 0,
            cap: u64::MAX,
            used: Rc::new(Cell::new(0)),
            step_calls: 0,
            stepped_rows: Vec::new(),
            fail_after_step: None,
            short_result: false,
            narrow_row: None,
            growth_error_on: None,
            reserve_error: false,
            device_draw: false,
            drawn_calls: 0,
            atomic: false,
        }
    }
}

impl ExecutorOps for Rows {
    type Session = RowSession;

    fn max_seqs(&self) -> usize {
        self.max
    }

    fn history<'s>(&self, st: &'s RowSession) -> &'s [u32] {
        st.core.history()
    }

    fn reset(&mut self, st: &mut RowSession) -> Result<()> {
        st.core.reset(&mut RowStepper { fed: &mut st.fed })
    }

    fn prefill(&mut self, st: &mut RowSession, toks: &[u32]) -> Result<()> {
        st.core
            .prefill(&mut RowStepper { fed: &mut st.fed }, toks, usize::MAX)
    }

    fn decode(
        &mut self,
        st: &mut RowSession,
        generation: &mut GenerationState,
    ) -> Result<DecodeBatch> {
        let limits = Limits {
            eos: &self.eos,
            sampler_vocab: VOCAB,
            context_limit: usize::MAX,
        };
        st.core
            .decode(&mut RowStepper { fed: &mut st.fed }, generation, &limits)
    }

    fn boundary(&mut self, _st: &mut RowSession) {}
}

impl WindowRows for Rows {
    type Stepper<'a> = RowStepper<'a>;
    type Permit = Permit;
    const OPERATION: &'static str = "rows";

    fn window_row_limit(&self) -> usize {
        self.window_limit
    }

    fn split<'a>(
        &'a mut self,
        session: &'a mut RowSession,
    ) -> (&'a mut DecodeSession, RowStepper<'a>, Limits<'a>) {
        (
            &mut session.core,
            RowStepper {
                fed: &mut session.fed,
            },
            Limits {
                eos: &self.eos,
                sampler_vocab: VOCAB,
                context_limit: usize::MAX,
            },
        )
    }

    fn check_row(&self, session: &RowSession, token: u32) -> Result<()> {
        let _ = session;
        if token as usize >= VOCAB {
            return Err(EngError::BadRequest(
                "token is outside the embedding table".into(),
            ));
        }
        Ok(())
    }

    fn row_growth(&self, session: &RowSession) -> Result<u64> {
        if self.growth_error_on.is_some() && session.core.pending() == self.growth_error_on {
            return Err(EngError::BadRequest("the row has no growth plan".into()));
        }
        Ok(self.growth)
    }

    fn reserve_growth(&mut self, bytes: u64) -> Result<Permit> {
        if self.reserve_error {
            return Err(EngError::BadRequest("the growth ledger is closed".into()));
        }
        if self.used.get() + bytes > self.cap {
            return Err(EngError::MemoryPlan("the rows are out of growth".into()));
        }
        self.used.set(self.used.get() + bytes);
        Ok(Permit(Rc::clone(&self.used), bytes))
    }

    fn draws_on_device(&self) -> bool {
        self.device_draw
    }

    fn atomic_window(&self) -> bool {
        self.atomic
    }

    fn step_rows_drawn(
        &mut self,
        sessions: &mut [&mut RowSession],
        tokens: &[u32],
        samplers: &[&crate::family::sampler::Sampler],
    ) -> Result<Vec<u32>> {
        assert_eq!(samplers.len(), sessions.len(), "one sampler per row");
        self.drawn_calls += 1;
        self.step_calls += 1;
        self.stepped_rows.push(sessions.len());
        for session in sessions.iter_mut() {
            session.fed += 1;
        }
        Ok(tokens.iter().map(|&token| next_of(token)).collect())
    }

    fn step_rows(
        &mut self,
        sessions: &mut [&mut RowSession],
        tokens: &[u32],
    ) -> Result<Vec<Vec<f32>>> {
        self.step_calls += 1;
        self.stepped_rows.push(sessions.len());
        let mut rows = Vec::new();
        for (index, (session, &token)) in sessions.iter_mut().zip(tokens).enumerate() {
            session.fed += 1;
            let mut row = logits_of(token);
            if self.narrow_row == Some(index) {
                row.truncate(VOCAB - 1);
            }
            rows.push(row);
        }
        if let Some(error) = self.fail_after_step.take() {
            return Err(error);
        }
        if self.short_result {
            rows.pop();
        }
        Ok(rows)
    }
}

fn session(family: &mut Rows, prompt: &[u32]) -> RowSession {
    let mut session = RowSession::default();
    family.prefill(&mut session, prompt).expect("prefill");
    session
}

/// Runs one prompt alone to its finish and returns the tokens.
fn solo(prompt: &[u32], limit: u32) -> Vec<u32> {
    let mut family = Rows::new(1);
    let mut st = session(&mut family, prompt);
    let mut generation = generation(limit);
    let mut tokens = Vec::new();
    loop {
        let batch = family
            .decode(&mut st, &mut generation)
            .expect("solo decode");
        tokens.extend(&batch.tokens);
        if batch.finish.is_some() {
            return tokens;
        }
    }
}

/// Runs the prompts together, one window per step over the rows that are still live, and
/// returns each row's tokens.
fn windowed(prompts: &[&[u32]], limit: u32) -> Vec<Vec<u32>> {
    windowed_with(Rows::new(8), prompts, limit)
}

fn windowed_with(family: Rows, prompts: &[&[u32]], limit: u32) -> Vec<Vec<u32>> {
    windowed_with_min(family, prompts, limit, 0)
}

fn windowed_with_min(
    mut family: Rows,
    prompts: &[&[u32]],
    limit: u32,
    min_tokens: u32,
) -> Vec<Vec<u32>> {
    let mut sessions: Vec<RowSession> = prompts.iter().map(|p| session(&mut family, p)).collect();
    let mut generations: Vec<GenerationState> = prompts
        .iter()
        .map(|_| generation(limit).with_min_tokens(min_tokens))
        .collect();
    let mut tokens = vec![Vec::new(); prompts.len()];
    let mut live: Vec<usize> = (0..prompts.len()).collect();
    while !live.is_empty() {
        let batches = {
            let mut rows: Vec<&mut RowSession> = Vec::new();
            let mut gens: Vec<&mut GenerationState> = Vec::new();
            let mut sessions_iter = sessions.iter_mut().enumerate();
            let mut generations_iter = generations.iter_mut();
            for (index, session) in &mut sessions_iter {
                let generation = generations_iter.next().expect("generation");
                if live.contains(&index) {
                    rows.push(session);
                    gens.push(generation);
                }
            }
            decode_window(&mut family, &mut rows, &mut gens).expect("window")
        };
        let mut finished = Vec::new();
        for (&index, batch) in live.iter().zip(batches) {
            let batch = batch.expect("row");
            tokens[index].extend(&batch.tokens);
            if batch.finish.is_some() {
                finished.push(index);
            }
        }
        live.retain(|index| !finished.contains(index));
    }
    tokens
}

#[test]
fn every_row_of_a_window_equals_its_solo_run() {
    let prompts: [&[u32]; 4] = [&[1, 2, 3], &[4], &[7, 9, 11, 2], &[0, 5]];
    let together = windowed(&prompts, 12);
    for (prompt, tokens) in prompts.iter().zip(&together) {
        assert_eq!(tokens, &solo(prompt, 12), "prompt {prompt:?}");
        assert!(!tokens.is_empty());
    }
}

#[test]
fn every_window_size_and_runtime_limit_matches_solo() {
    let prompts: [&[u32]; 16] = [
        &[1, 2, 3],
        &[4],
        &[7, 9, 11, 2],
        &[0, 5],
        &[6, 8],
        &[3, 4, 5],
        &[2, 2, 2, 2],
        &[10, 1],
        &[12, 6, 3],
        &[9, 9],
        &[11],
        &[13, 4, 7],
        &[1, 1, 1],
        &[14, 2],
        &[8, 5, 6],
        &[3],
    ];
    for limit in [3usize, 8, 16] {
        for row_count in 1..=16 {
            let prompts = &prompts[..row_count];
            let expected: Vec<usize> = window_chunk_ranges(row_count, limit)
                .into_iter()
                .map(|(_, len)| len)
                .collect();
            assert!(expected.iter().all(|&len| len <= limit));
            for device_draw in [false, true] {
                let mut family = Rows::new(16);
                family.window_limit = limit;
                family.device_draw = device_draw;
                let mut sessions: Vec<RowSession> =
                    prompts.iter().map(|p| session(&mut family, p)).collect();
                let mut generations: Vec<GenerationState> =
                    prompts.iter().map(|_| generation(1)).collect();
                let mut rows: Vec<&mut RowSession> = sessions.iter_mut().collect();
                let mut gens: Vec<&mut GenerationState> = generations.iter_mut().collect();
                let batches = decode_window(&mut family, &mut rows, &mut gens).expect("window");
                if row_count == 1 {
                    assert!(
                        family.stepped_rows.is_empty(),
                        "a lone row takes solo decode"
                    );
                } else {
                    assert_eq!(
                        family.stepped_rows, expected,
                        "{row_count} rows split at runtime limit {limit}"
                    );
                    assert_eq!(family.step_calls, expected.len());
                    assert_eq!(
                        family.drawn_calls,
                        usize::from(device_draw) * expected.len()
                    );
                }
                assert_eq!(batches.len(), prompts.len());
                for (prompt, batch) in prompts.iter().zip(batches) {
                    let got = batch.expect("row").tokens;
                    assert_eq!(
                        got,
                        solo(prompt, 1),
                        "limit {limit} row_count {row_count} prompt {prompt:?}"
                    );
                }
            }
        }
    }
}

#[test]
fn a_family_that_draws_on_the_device_runs_the_same_windows() {
    let prompts: [&[u32]; 3] = [&[1, 2, 3], &[4], &[7, 9, 11, 2]];
    let mut family = Rows::new(8);
    family.device_draw = true;
    let drawn = windowed_with(family, &prompts, 12);
    assert_eq!(drawn, windowed(&prompts, 12));
}

#[test]
fn a_window_with_a_recording_request_takes_the_logits_rows() {
    let mut family = Rows::new(8);
    family.device_draw = true;
    let mut a = session(&mut family, &[1, 2, 3]);
    let mut b = session(&mut family, &[4]);
    let mut first = sampled_generation(4, 7);
    let mut second = sampled_generation(4, 8);
    let _capture = second.sampler.arm_capture(8);
    let batches = decode_window(
        &mut family,
        &mut [&mut a, &mut b],
        &mut [&mut first, &mut second],
    )
    .expect("window");
    assert_eq!(batches.len(), 2);
    assert_eq!(family.drawn_calls, 0, "the host walk records the draw");
    assert_eq!(family.step_calls, 1);
    let mut unarmed = Rows::new(8);
    unarmed.device_draw = true;
    let mut c = session(&mut unarmed, &[1, 2, 3]);
    let mut d = session(&mut unarmed, &[4]);
    let (mut third, mut fourth) = (sampled_generation(4, 7), sampled_generation(4, 8));
    decode_window(
        &mut unarmed,
        &mut [&mut c, &mut d],
        &mut [&mut third, &mut fourth],
    )
    .expect("window");
    assert_eq!(unarmed.drawn_calls, 1);
}

#[test]
fn a_row_does_not_depend_on_which_rows_share_its_window() {
    let a: &[u32] = &[1, 2, 3];
    let b: &[u32] = &[4];
    let c: &[u32] = &[7, 9];
    let alone = windowed(&[a, b], 10);
    let with_third = windowed(&[a, b, c], 10);
    let reordered = windowed(&[c, b, a], 10);
    assert_eq!(alone[0], with_third[0]);
    assert_eq!(alone[1], with_third[1]);
    assert_eq!(reordered[2], alone[0]);
    assert_eq!(reordered[1], alone[1]);
}

#[test]
fn a_row_that_finishes_leaves_the_others_unchanged() {
    // A limit of two ends the first window sequence early; the longer run covers the same prefix.
    let short = windowed(&[&[2], &[7]], 2);
    let long = windowed(&[&[2], &[7]], 9);
    assert_eq!(short[0].len(), 2);
    assert!(long[1].len() > 2);
    assert_eq!(&long[1][..2], &short[1][..]);
    assert_eq!(long[1], solo(&[7], 9));
}

#[test]
fn an_eos_row_ends_alone() {
    // Token 4 maps to 23 % 16 = 7, 7 maps to 38 % 16 = 6, 6 to 33 % 16 = 1, 1 to 8, 8 to 43 % 16
    // = 11, 11 to 58 % 16 = 10, 10 to 53 % 16 = 5, 5 to 28 % 16 = 12, 12 to 63 % 16 = 15 = EOS.
    let rows = windowed(&[&[4], &[0]], 30);
    assert_eq!(rows[0].last(), Some(&EOS), "{:?}", rows[0]);
    assert_eq!(rows[0], solo(&[4], 30));
    assert_eq!(rows[1], solo(&[0], 30));
}

#[test]
fn min_tokens_delays_eos_in_a_window() {
    // The solo run reaches EOS at token 9. A floor of 12 masks EOS there and keeps the row
    // alive for at least 12 non-EOS tokens.
    let without_floor = windowed(&[&[4]], 30);
    assert_eq!(without_floor[0].last(), Some(&EOS));
    assert_eq!(without_floor[0].len(), 9);
    let with_floor = windowed_with_min(Rows::new(8), &[&[4]], 30, 12);
    assert_eq!(with_floor[0].last(), Some(&EOS), "{:?}", with_floor[0]);
    assert!(with_floor[0].len() > 12, "{:?}", with_floor[0]);
    assert!(
        !with_floor[0][..12].contains(&EOS),
        "EOS before the floor: {:?}",
        with_floor[0]
    );
}

#[test]
fn each_row_draws_from_its_own_sampler() {
    let prompts: [&[u32]; 2] = [&[1, 2], &[3, 4]];
    let seeds = [11, 12];
    let mut family = Rows::new(8);
    let mut sessions: Vec<RowSession> = prompts.iter().map(|p| session(&mut family, p)).collect();
    let mut generations: Vec<GenerationState> = seeds
        .iter()
        .map(|&seed| sampled_generation(8, seed))
        .collect();
    let mut together: Vec<Vec<u32>> = vec![Vec::new(); 2];
    for _ in 0..8 {
        let [s0, s1] = sessions.as_mut_slice() else {
            unreachable!()
        };
        let [g0, g1] = generations.as_mut_slice() else {
            unreachable!()
        };
        let batches = decode_window(&mut family, &mut [s0, s1], &mut [g0, g1]).expect("window");
        for (row, batch) in batches.into_iter().enumerate() {
            together[row].extend(batch.expect("row").tokens);
        }
        if sessions.iter().any(|s| s.core.is_finished()) {
            break;
        }
    }
    for (row, prompt) in prompts.iter().enumerate() {
        let mut family = Rows::new(1);
        let mut st = session(&mut family, prompt);
        let mut generation = sampled_generation(8, seeds[row]);
        let mut tokens = Vec::new();
        for _ in 0..together[row].len() {
            tokens.extend(
                family
                    .decode(&mut st, &mut generation)
                    .expect("solo")
                    .tokens,
            );
        }
        assert_eq!(together[row], tokens, "row {row}");
    }
}

#[test]
fn a_window_of_one_row_calls_the_solo_decode() {
    let mut family = Rows::new(4);
    let mut st = session(&mut family, &[1, 2]);
    let mut first = generation(3);
    let batches =
        decode_window(&mut family, &mut [&mut st], &mut [&mut first]).expect("one-row window");
    assert_eq!(batches.len(), 1);
    assert_eq!(family.step_calls, 0, "the batched step is not entered");
    let mut other = Rows::new(1);
    let mut st2 = session(&mut other, &[1, 2]);
    let mut generation2 = generation(3);
    let want = other.decode(&mut st2, &mut generation2).expect("solo");
    assert_eq!(batches[0].as_ref().expect("row").tokens, want.tokens);
}

#[test]
fn a_bad_shape_is_refused_before_any_change() {
    let mut family = Rows::new(2);
    let mut a = session(&mut family, &[1]);
    let mut b = session(&mut family, &[2]);
    let mut c = session(&mut family, &[3]);
    let (mut ga, mut gb, mut gc) = (generation(4), generation(4), generation(4));
    assert!(matches!(
        decode_window(&mut family, &mut [], &mut []),
        Err(EngError::BadRequest(_))
    ));
    assert!(matches!(
        decode_window(&mut family, &mut [&mut a, &mut b], &mut [&mut ga]),
        Err(EngError::BadRequest(_))
    ));
    assert!(matches!(
        decode_window(
            &mut family,
            &mut [&mut a, &mut b, &mut c],
            &mut [&mut ga, &mut gb, &mut gc]
        ),
        Err(EngError::BadRequest(_))
    ));
    assert_eq!(family.step_calls, 0);
    assert!(a.core.pending().is_some() && b.core.pending().is_some());
}

#[test]
fn a_refused_row_does_not_lose_the_finish_of_another_row() {
    let mut family = Rows::new(4);
    let mut cancelled = session(&mut family, &[1, 2]);
    // A pending token past the embedding table: the family refuses this row.
    let mut wild = session(&mut family, &[VOCAB as u32 + 5]);
    let mut ok = session(&mut family, &[5, 6]);
    let (mut g0, mut g1, mut g2) = (generation(4), generation(4), generation(4));
    g0.cancel.store(true, Ordering::SeqCst);
    let batches = decode_window(
        &mut family,
        &mut [&mut cancelled, &mut wild, &mut ok],
        &mut [&mut g0, &mut g1, &mut g2],
    )
    .expect("the window itself stands");
    assert_eq!(
        batches[0].as_ref().expect("cancelled row").finish,
        Some(DecodeFinish::Cancelled),
        "the earlier row's cancel is kept"
    );
    assert!(
        matches!(batches[1], Err(EngError::BadRequest(_))),
        "{:?}",
        batches[1]
    );
    assert_eq!(batches[2].as_ref().expect("ok row").tokens, [next_of(6)]);
    assert!(
        cancelled.core.history().is_empty(),
        "the cancelled row was reset"
    );
}

#[test]
fn an_earlier_finish_survives_a_later_row_that_fails_preparation() {
    let mut family = Rows::new(4);
    let mut done = session(&mut family, &[1]);
    // No prompt: the token side has no pending token, so preparation fails.
    let mut empty = RowSession::default();
    let (mut limit_zero, mut g1) = (generation(0), generation(4));
    let batches = decode_window(
        &mut family,
        &mut [&mut done, &mut empty],
        &mut [&mut limit_zero, &mut g1],
    )
    .expect("window");
    assert_eq!(
        batches[0].as_ref().expect("finished row").finish,
        Some(DecodeFinish::Length)
    );
    assert!(matches!(batches[1], Err(EngError::BadRequest(_))));
}

#[test]
fn a_growth_plan_error_or_a_closed_ledger_refuses_that_row_only() {
    let mut family = Rows::new(4);
    family.growth_error_on = Some(2);
    let mut a = session(&mut family, &[1]);
    let mut b = session(&mut family, &[2]);
    let mut c = session(&mut family, &[3]);
    let (mut ga, mut gb, mut gc) = (generation(4), generation(0), generation(4));
    let batches = decode_window(
        &mut family,
        &mut [&mut a, &mut b, &mut c],
        &mut [&mut ga, &mut gb, &mut gc],
    )
    .expect("window");
    assert_eq!(batches[0].as_ref().expect("a").tokens, [next_of(1)]);
    assert_eq!(
        batches[1].as_ref().expect("b").finish,
        Some(DecodeFinish::Length),
        "a limit-zero row finishes without a growth plan"
    );
    assert_eq!(batches[2].as_ref().expect("c").tokens, [next_of(3)]);
    // The row whose pending token is 2 has a growth error once it needs a step.
    let mut family = Rows::new(4);
    family.growth_error_on = Some(2);
    let mut a = session(&mut family, &[1]);
    let mut b = session(&mut family, &[2]);
    let (mut ga, mut gb) = (generation(4), generation(4));
    let batches =
        decode_window(&mut family, &mut [&mut a, &mut b], &mut [&mut ga, &mut gb]).expect("window");
    assert_eq!(batches[0].as_ref().expect("a").tokens, [next_of(1)]);
    assert!(matches!(batches[1], Err(EngError::BadRequest(_))));
    assert_eq!(b.core.pending(), Some(2), "refused before its feed");
    // A ledger that refuses every reservation refuses every stepping row, none of them lost.
    let mut family = Rows::new(4);
    family.reserve_error = true;
    let mut a = session(&mut family, &[1]);
    let mut b = session(&mut family, &[2]);
    let mut done = session(&mut family, &[3]);
    let (mut ga, mut gb, mut gd) = (generation(4), generation(4), generation(0));
    let batches = decode_window(
        &mut family,
        &mut [&mut a, &mut b, &mut done],
        &mut [&mut ga, &mut gb, &mut gd],
    )
    .expect("window");
    assert!(matches!(batches[0], Err(EngError::BadRequest(_))));
    assert!(matches!(batches[1], Err(EngError::BadRequest(_))));
    assert_eq!(
        batches[2].as_ref().expect("done").finish,
        Some(DecodeFinish::Length)
    );
}

#[test]
fn cancel_and_limit_finish_their_rows_and_the_rest_step_together() {
    let mut family = Rows::new(8);
    let mut a = session(&mut family, &[1]);
    let mut b = session(&mut family, &[2]);
    let mut c = session(&mut family, &[3]);
    let mut d = session(&mut family, &[4]);
    let mut ga = generation(5);
    ga.cancel.store(true, Ordering::SeqCst);
    let mut gb = generation(0);
    let (mut gc, mut gd) = (generation(5), generation(5));
    let batches = decode_window(
        &mut family,
        &mut [&mut a, &mut b, &mut c, &mut d],
        &mut [&mut ga, &mut gb, &mut gc, &mut gd],
    )
    .expect("window");
    assert_eq!(
        batches[0].as_ref().expect("a").finish,
        Some(DecodeFinish::Cancelled)
    );
    assert_eq!(
        batches[1].as_ref().expect("b").finish,
        Some(DecodeFinish::Length)
    );
    assert_eq!(batches[2].as_ref().expect("c").tokens, [next_of(3)]);
    assert_eq!(batches[3].as_ref().expect("d").tokens, [next_of(4)]);
    assert_eq!(family.stepped_rows, [2], "only the live rows stepped");
    assert!(a.core.history().is_empty(), "a cancelled row is reset");
}

#[test]
fn a_growth_refusal_refuses_that_row_only_and_before_its_feed() {
    let mut family = Rows::new(8);
    family.growth = 10;
    family.cap = 20;
    let mut a = session(&mut family, &[1]);
    let mut b = session(&mut family, &[2]);
    let mut c = session(&mut family, &[3]);
    let (mut ga, mut gb, mut gc) = (generation(5), generation(5), generation(5));
    let fed_c = c.fed;
    let batches = decode_window(
        &mut family,
        &mut [&mut a, &mut b, &mut c],
        &mut [&mut ga, &mut gb, &mut gc],
    )
    .expect("window");
    assert_eq!(batches[0].as_ref().expect("a").tokens, [next_of(1)]);
    assert_eq!(batches[1].as_ref().expect("b").tokens, [next_of(2)]);
    assert!(matches!(batches[2], Err(EngError::MemoryPlan(_))));
    assert_eq!(c.fed, fed_c, "the refused row did not feed");
    assert_eq!(c.core.pending(), Some(3), "and kept its pending token");
    assert_eq!(family.used.get(), 0, "the reservations are released");
}

#[test]
fn growth_that_admits_one_row_runs_the_solo_decode() {
    let mut family = Rows::new(8);
    family.growth = 10;
    family.cap = 10;
    let mut a = session(&mut family, &[1]);
    let mut b = session(&mut family, &[2]);
    let (mut ga, mut gb) = (generation(5), generation(5));
    let batches =
        decode_window(&mut family, &mut [&mut a, &mut b], &mut [&mut ga, &mut gb]).expect("window");
    assert_eq!(batches[0].as_ref().expect("a").tokens, [next_of(1)]);
    assert!(matches!(batches[1], Err(EngError::MemoryPlan(_))));
    assert_eq!(family.step_calls, 0);
}

#[test]
fn a_failure_after_the_step_is_outer_and_consumes_the_inputs() {
    let mut family = Rows::new(8);
    family.fail_after_step = Some(EngError::Backend {
        operation: "rows",
        message: "device lost".into(),
    });
    let mut a = session(&mut family, &[1]);
    let mut b = session(&mut family, &[2]);
    let (mut ga, mut gb) = (generation(5), generation(5));
    let error = decode_window(&mut family, &mut [&mut a, &mut b], &mut [&mut ga, &mut gb])
        .expect_err("the step failed");
    assert!(matches!(error, EngError::Backend { .. }));
    assert_eq!(a.fed, 1);
    assert_eq!(a.core.pending(), None, "the fed token is not retried");
    assert_eq!(b.core.pending(), None);
}

#[test]
fn a_row_that_cannot_be_sampled_ends_alone_and_the_others_stand() {
    let mut family = Rows::new(8);
    family.narrow_row = Some(1);
    let mut a = session(&mut family, &[1]);
    let mut b = session(&mut family, &[2]);
    let mut c = session(&mut family, &[3]);
    let (mut ga, mut gb, mut gc) = (generation(5), generation(5), generation(5));
    let batches = decode_window(
        &mut family,
        &mut [&mut a, &mut b, &mut c],
        &mut [&mut ga, &mut gb, &mut gc],
    )
    .expect("the window stands");
    assert_eq!(batches[0].as_ref().expect("a").tokens, [next_of(1)]);
    assert!(
        matches!(batches[1], Err(EngError::Backend { .. })),
        "{:?}",
        batches[1]
    );
    assert_eq!(batches[2].as_ref().expect("c").tokens, [next_of(3)]);
    assert_eq!(b.fed, 1, "its input was consumed");
    assert_eq!(b.core.pending(), None, "so it is not retried");
}

#[test]
fn a_wrong_row_count_is_an_outer_error() {
    let mut family = Rows::new(8);
    family.short_result = true;
    let mut a = session(&mut family, &[1]);
    let mut b = session(&mut family, &[2]);
    let (mut ga, mut gb) = (generation(5), generation(5));
    assert!(decode_window(&mut family, &mut [&mut a, &mut b], &mut [&mut ga, &mut gb]).is_err());
}

#[test]
fn seeded_modified_window_matches_solo_reordered_and_cancelled() {
    let make_gen = |seed: u64, limit: u32| {
        let params = SamplingParams::new(0.85, 0.95, 6)
            .unwrap()
            .with_penalties(0.4, 0.5)
            .unwrap();
        let sampler = Sampler::new(params, seed)
            .with_logit_bias(vec![(1, 0.6)])
            .unwrap();
        GenerationState::with_sampler(IncrementalDecoder::new(&tokenizer()), sampler)
            .with_max_tokens(limit)
    };
    let run_solo = |prompt: &[u32], seed: u64, limit: u32| {
        let mut family = Rows::new(1);
        family.device_draw = true;
        let mut st = session(&mut family, prompt);
        let mut gen_state = make_gen(seed, limit);
        let mut tokens: Vec<u32> = Vec::new();
        loop {
            let batch = family.decode(&mut st, &mut gen_state).unwrap();
            tokens.extend(&batch.tokens);
            if batch.finish.is_some() {
                break;
            }
        }
        assert_eq!(
            family.drawn_calls, 0,
            "penalties/bias must bypass device draw"
        );
        tokens
    };
    let run_window = |items: &[(&[u32], u64)], limit: u32, cancel_idx: Option<usize>| {
        let mut family = Rows::new(8);
        family.device_draw = true;
        let mut sessions: Vec<RowSession> =
            items.iter().map(|(p, _)| session(&mut family, p)).collect();
        let mut gens: Vec<GenerationState> =
            items.iter().map(|(_, s)| make_gen(*s, limit)).collect();
        let mut tokens: Vec<Vec<u32>> = vec![Vec::new(); items.len()];
        let mut live: Vec<usize> = (0..items.len()).collect();
        let mut step = 0usize;
        while !live.is_empty() {
            let mut rows: Vec<&mut RowSession> = Vec::new();
            let mut row_gens: Vec<&mut GenerationState> = Vec::new();
            for (idx, (s, g)) in sessions.iter_mut().zip(gens.iter_mut()).enumerate() {
                if live.contains(&idx) {
                    rows.push(s);
                    row_gens.push(g);
                }
            }
            let batches = decode_window(&mut family, &mut rows, &mut row_gens).unwrap();
            let mut next_live = Vec::new();
            for (&idx, batch) in live.iter().zip(batches) {
                let batch = batch.unwrap();
                tokens[idx].extend(&batch.tokens);
                if batch.finish.is_none() {
                    next_live.push(idx);
                }
            }
            step += 1;
            if step == 1
                && let Some(cancel) = cancel_idx
            {
                gens[cancel].cancel.store(true, Ordering::SeqCst);
            }
            live = next_live;
        }
        assert_eq!(
            family.drawn_calls, 0,
            "window with penalties/bias must bypass device draw"
        );
        tokens
    };

    let p0: &[u32] = &[1, 2, 3];
    let p1: &[u32] = &[4, 5];
    let p2: &[u32] = &[6, 7];
    let solo0 = run_solo(p0, 101, 6);
    let solo2 = run_solo(p2, 303, 6);
    let batched = run_window(&[(p0, 101), (p1, 202), (p2, 303)], 6, None);
    let reordered = run_window(&[(p2, 303), (p1, 202), (p0, 101)], 6, None);
    let cancelled = run_window(&[(p0, 101), (p1, 202), (p2, 303)], 6, Some(1));
    assert_eq!(batched[0], solo0);
    assert_eq!(batched[2], solo2);
    assert_eq!(reordered[2], solo0);
    assert_eq!(reordered[0], solo2);
    assert_eq!(cancelled[0], solo0);
    assert_eq!(cancelled[2], solo2);
    assert!(cancelled[1].len() < 6);
}

#[test]
fn window_answer_phase_transition_preserves_request_local_isolation_and_cancellation() {
    use crate::tokenizer::{ChatProtocol, toolcall::Start};

    let tok = tokenizer();
    let params = SamplingParams::new(0.85, 0.95, 4)
        .unwrap()
        .with_penalties(0.4, 0.6)
        .unwrap();
    let make_pen_gen = |limit: u32| {
        GenerationState::with_sampler(IncrementalDecoder::new(&tok), Sampler::new(params, 707))
            .with_max_tokens(limit)
    };
    let drive_solo_ordinary = |prompt: &[u32], limit: u32| -> (Vec<u32>, String) {
        let mut family = Rows::new(1);
        let mut sess = RowSession::default();
        family.prefill(&mut sess, prompt).unwrap();
        let mut gen_state = make_pen_gen(limit);
        let mut out = Vec::new();
        loop {
            let batch = family.decode(&mut sess, &mut gen_state).unwrap();
            out.extend_from_slice(&batch.tokens);
            if batch.finish.is_some() {
                break;
            }
        }
        (out, gen_state.sampler.state_digest())
    };

    let (solo_ordinary, solo_digest) = drive_solo_ordinary(&[4, 5], 5);

    let mut family = Rows::new(3);
    let mut s0 = RowSession::default();
    let mut s1 = RowSession::default();
    let mut s2 = RowSession::default();
    family.prefill(&mut s0, &[1, 2]).unwrap();
    family.prefill(&mut s1, &[4, 5]).unwrap();
    family.prefill(&mut s2, &[6, 7]).unwrap();

    let mut g0 = GenerationState::new(IncrementalDecoder::new(&tok))
        .with_max_tokens(5)
        .with_answer_phase_adaptive(Start::Reasoning, ChatProtocol::GENERIC, vec![10, 11], 3);
    let mut g1 = make_pen_gen(5);
    let mut g2 = GenerationState::new(IncrementalDecoder::new(&tok))
        .with_max_tokens(5)
        .with_answer_phase_transition(Start::Reasoning, ChatProtocol::GENERIC, vec![10, 11], 3);

    let mut out0 = Vec::new();
    let mut out1 = Vec::new();
    let mut done = [false; 3];
    let mut step = 0usize;
    while done != [true, true, true] {
        let mut s_refs: Vec<&mut RowSession> = Vec::new();
        let mut g_refs: Vec<&mut GenerationState> = Vec::new();
        let mut idx_map = Vec::new();
        for (idx, (sess, gen_state)) in [&mut s0, &mut s1, &mut s2]
            .into_iter()
            .zip([&mut g0, &mut g1, &mut g2])
            .enumerate()
        {
            if !done[idx] {
                idx_map.push(idx);
                s_refs.push(sess);
                g_refs.push(gen_state);
            }
        }
        let res = decode_window(&mut family, &mut s_refs, &mut g_refs).unwrap();
        for (slot_pos, row_res) in res.into_iter().enumerate() {
            let b = row_res.unwrap();
            match idx_map[slot_pos] {
                0 => out0.extend_from_slice(&b.tokens),
                1 => out1.extend_from_slice(&b.tokens),
                2 => {
                    assert!(
                        step == 0 || b.finish == Some(DecodeFinish::Cancelled),
                        "cancelled slot must finish cleanly without leaking into peers"
                    );
                }
                _ => unreachable!(),
            }
            if b.finish.is_some() {
                done[idx_map[slot_pos]] = true;
            }
        }
        step += 1;
        if step == 1 {
            g2.cancel.store(true, Ordering::SeqCst);
        }
    }

    assert_eq!(
        out0.len(),
        5,
        "slot 0 conserves max_tokens across transition"
    );
    assert_eq!(
        &out0[2..4],
        &[10, 11],
        "slot 0 injected transition tokens at trigger=3"
    );
    assert_eq!(
        out1, solo_ordinary,
        "slot 1 tokens must remain isolated from peer slot 0"
    );
    assert_eq!(
        g1.sampler.state_digest(),
        solo_digest,
        "slot 1 RNG + penalty sampler state_digest must remain isolated from peer transitions"
    );
    assert!(
        s2.core.history().is_empty(),
        "cancelled slot 2 resets cleanly"
    );
}

#[test]
fn window_device_draw_stands_down_for_grammar_and_min_tokens_with_solo_parity() {
    use crate::tokenizer::{AllowedTokenSet, LazyGrammarConfig, LazyGrammarController};

    let tok = tokenizer();
    let grammar_ctrl = || {
        LazyGrammarController::new(
            LazyGrammarConfig::new(VOCAB, 32, vec![]),
            AllowedTokenSet::new(vec![1, 2], vec![]),
        )
        .into_boxed()
    };

    // Prompt 12 -> next_of(12) = 15 (EOS), so min_tokens=4 must suppress EOS on step 0 & stand down
    // device draws cleanly even though slot 2 is greedy unconstrained.
    let solo_of = |prompt: &[u32],
                   make_gen: &dyn Fn() -> GenerationState|
     -> (Vec<u32>, String, Option<String>) {
        let mut f = Rows::new(1);
        let mut s = RowSession::default();
        f.prefill(&mut s, prompt).unwrap();
        let mut g = make_gen();
        let mut out = Vec::new();
        loop {
            let b = f.decode(&mut s, &mut g).unwrap();
            out.extend_from_slice(&b.tokens);
            if b.finish.is_some() {
                break;
            }
        }
        (
            out,
            g.sampler.state_digest(),
            g.sampler.grammar_state_digest(),
        )
    };

    let make_g0 = || {
        GenerationState::with_sampler(
            IncrementalDecoder::new(&tok),
            Sampler::greedy().with_lazy_grammar(grammar_ctrl()),
        )
        .with_max_tokens(4)
    };
    let make_g1 = || {
        GenerationState::new(IncrementalDecoder::new(&tok))
            .with_min_tokens(4)
            .with_max_tokens(5)
    };
    let make_g2 = || GenerationState::new(IncrementalDecoder::new(&tok)).with_max_tokens(3);

    let solo0 = solo_of(&[1, 3], &make_g0);
    let solo1 = solo_of(&[1, 12], &make_g1);
    let solo2 = solo_of(&[1, 2], &make_g2);

    let mut family = Rows::new(3);
    family.device_draw = true;
    let mut s0 = RowSession::default();
    let mut s1 = RowSession::default();
    let mut s2 = RowSession::default();
    family.prefill(&mut s0, &[1, 3]).unwrap();
    family.prefill(&mut s1, &[1, 12]).unwrap();
    family.prefill(&mut s2, &[1, 2]).unwrap();
    let mut g0 = make_g0();
    let mut g1 = make_g1();
    let mut g2 = make_g2();

    let mut out = [Vec::new(), Vec::new(), Vec::new()];
    let mut done = [false; 3];
    while done != [true, true, true] {
        let mut s_refs = Vec::new();
        let mut g_refs = Vec::new();
        let mut map = Vec::new();
        for (i, (s, g)) in [&mut s0, &mut s1, &mut s2]
            .into_iter()
            .zip([&mut g0, &mut g1, &mut g2])
            .enumerate()
        {
            if !done[i] {
                map.push(i);
                s_refs.push(s);
                g_refs.push(g);
            }
        }
        let batch = decode_window(&mut family, &mut s_refs, &mut g_refs).unwrap();
        for (pos, res) in batch.into_iter().enumerate() {
            let b = res.unwrap();
            let slot = map[pos];
            out[slot].extend_from_slice(&b.tokens);
            if b.finish.is_some() {
                done[slot] = true;
            }
        }
    }
    assert_eq!(
        family.drawn_calls, 0,
        "mixed grammar / min_tokens window must stand down device_draw"
    );
    assert!(family.step_calls > 0);
    assert!(out[0].iter().all(|t| [1, 2].contains(t)));
    assert!(out[1].iter().take(4).all(|t| *t != EOS));
    assert_eq!(
        (
            out[0].clone(),
            g0.sampler.state_digest(),
            g0.sampler.grammar_state_digest()
        ),
        solo0
    );
    assert_eq!(
        (
            out[1].clone(),
            g1.sampler.state_digest(),
            g1.sampler.grammar_state_digest()
        ),
        solo1
    );
    assert_eq!(
        (
            out[2].clone(),
            g2.sampler.state_digest(),
            g2.sampler.grammar_state_digest()
        ),
        solo2
    );
}

#[test]
fn window_never_leaks_banned_tokens_on_early_done_growth_refusal_or_step_error() {
    let tok = tokenizer();
    let mut family = Rows::new(4);
    let mut s0 = RowSession::default();
    let mut s1 = RowSession::default();
    let mut s2 = RowSession::default();
    let mut s3 = RowSession::default();
    family.prefill(&mut s0, &[1, 2]).unwrap();
    family.prefill(&mut s1, &[1, 3]).unwrap();
    family.prefill(&mut s2, &[1, 4]).unwrap();
    family.prefill(&mut s3, &[1, 5]).unwrap();
    family.growth_error_on = Some(3);
    family.fail_after_step = Some(EngError::Backend {
        operation: "window",
        message: "injected step error".into(),
    });

    let mut g0 = GenerationState::new(IncrementalDecoder::new(&tok))
        .with_min_tokens(5)
        .with_max_tokens(5);
    g0.cancel.store(true, Ordering::SeqCst); // Done in prepare_row
    let mut g1 = GenerationState::new(IncrementalDecoder::new(&tok))
        .with_min_tokens(5)
        .with_max_tokens(5); // Fails row_growth before admission
    let mut g2 = GenerationState::new(IncrementalDecoder::new(&tok))
        .with_min_tokens(5)
        .with_max_tokens(5); // Admitted, fails inside step_window
    let mut g3 = GenerationState::new(IncrementalDecoder::new(&tok))
        .with_min_tokens(5)
        .with_max_tokens(5); // Admitted, fails inside step_window

    let err = decode_window(
        &mut family,
        &mut [&mut s0, &mut s1, &mut s2, &mut s3],
        &mut [&mut g0, &mut g1, &mut g2, &mut g3],
    )
    .expect_err("step_rows error surfaces");
    assert!(matches!(err, EngError::Backend { .. }), "{err:?}");

    for (idx, g) in [&g0, &g1, &g2, &g3].into_iter().enumerate() {
        assert!(
            !g.sampler.has_banned_tokens(),
            "slot {idx} leaked banned_tokens after failed/early-exit decode_window"
        );
    }
}

#[test]
fn atomic_window_prevalidates_bad_rows_and_propagates_sample_errors_atomically() {
    // 1. Out-of-vocab pending token in slot 1 refuses the whole window BEFORE slot 0 cancels.
    let mut family = Rows::new(4);
    family.atomic = true;
    let mut s0 = session(&mut family, &[1]);
    let mut s1 = session(&mut family, &[VOCAB as u32]);
    let mut g0 = generation(2);
    let mut g1 = generation(2);
    g0.cancel.store(true, Ordering::SeqCst);
    let err = decode_window(
        &mut family,
        &mut [&mut s0, &mut s1],
        &mut [&mut g0, &mut g1],
    )
    .unwrap_err();
    assert!(matches!(err, EngError::BadRequest(_)));
    assert_eq!(s0.core.history(), [1], "slot 0 must stay untouched");
    assert_eq!(family.step_calls, 0);

    // 2. Narrow logits on slot 1 fail window-wide before slot 0 commits any sampled token to history.
    let mut family2 = Rows::new(4);
    family2.atomic = true;
    family2.narrow_row = Some(1);
    let mut a = session(&mut family2, &[1, 2]);
    let mut b = session(&mut family2, &[3, 4]);
    let mut ga = generation(3);
    let mut gb = generation(3);
    let err2 =
        decode_window(&mut family2, &mut [&mut a, &mut b], &mut [&mut ga, &mut gb]).unwrap_err();
    assert!(matches!(err2, EngError::Backend { .. }));
    assert_eq!(a.core.history(), [1, 2], "slot 0 history stays unmutated");
    assert_eq!(b.core.history(), [3, 4], "slot 1 history stays unmutated");
}

#[test]
fn decode_window_handles_fully_masked_grammar_row_with_eos_fallback_and_isolated_abort() {
    use crate::tokenizer::{
        AllowedTokenSet, GrammarPhase, LazyGrammarConfig, LazyGrammarController,
    };

    let empty_ctrl = || {
        LazyGrammarController::new(
            LazyGrammarConfig::new(VOCAB, EOS, vec![]).with_reenter(false),
            AllowedTokenSet::new(vec![], vec![]),
        )
        .into_boxed()
    };

    // (a) With EOS permitted, slot 1 falls back to EOS and finishes with Stop while slot 0 emits
    // its normal token on both non-atomic and atomic windows.
    for atomic in [false, true] {
        let mut family = Rows::new(4);
        family.atomic = atomic;
        let mut s0 = session(&mut family, &[1]);
        let mut s1 = session(&mut family, &[2]);
        let mut g0 = generation(4);
        let mut g1 = GenerationState::with_sampler(
            IncrementalDecoder::new(&tokenizer()),
            Sampler::greedy().with_lazy_grammar(empty_ctrl()),
        )
        .with_max_tokens(4);
        let out = decode_window(
            &mut family,
            &mut [&mut s0, &mut s1],
            &mut [&mut g0, &mut g1],
        )
        .expect("window");
        let b0 = out[0].as_ref().expect("slot 0 ok");
        let b1 = out[1].as_ref().expect("slot 1 ok");
        assert_eq!(b0.tokens, vec![next_of(1)]);
        assert_eq!(b0.finish, None);
        assert_eq!(b1.tokens, vec![EOS]);
        assert_eq!(b1.finish, Some(DecodeFinish::Stop));
        assert_eq!(g1.sampler.grammar_phase(), Some(&GrammarPhase::Finished));
    }

    // (b) On a non-atomic window with EOS banned by min_tokens, only slot 1 aborts with
    // BadRequest while slot 0 succeeds and slot 1 clears its temporary EOS ban.
    let mut family = Rows::new(4);
    let mut s0 = session(&mut family, &[1]);
    let mut s1 = session(&mut family, &[2]);
    let mut g0 = generation(4);
    let mut g1 = GenerationState::with_sampler(
        IncrementalDecoder::new(&tokenizer()),
        Sampler::greedy().with_lazy_grammar(empty_ctrl()),
    )
    .with_max_tokens(4)
    .with_min_tokens(1);
    let out = decode_window(
        &mut family,
        &mut [&mut s0, &mut s1],
        &mut [&mut g0, &mut g1],
    )
    .expect("non-atomic window");
    let b0 = out[0].as_ref().expect("slot 0 must succeed");
    assert_eq!(b0.tokens, vec![next_of(1)]);
    assert_eq!(b0.finish, None);
    let err1 = out[1].as_ref().expect_err("slot 1 must abort");
    assert!(matches!(err1, EngError::BadRequest(_)), "{err1:?}");
    assert!(!g1.sampler.has_logits_modifiers());
    assert_eq!(g1.sampler.grammar_phase(), Some(&GrammarPhase::Constrained));
}
