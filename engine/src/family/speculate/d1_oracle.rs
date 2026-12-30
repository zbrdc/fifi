//! The D1 oracle checks that a speculative window equals one-row decode. It is written once
//! against a model interface. Thus the same code runs on a fake model on the host and on the real
//! step on a device.
//!
//! D1 is fifi's contract that a speculative window is bitwise identical to sequential one-row
//! decode (the test letters of its design study are used here). The checks, by letter:
//!
//! * **A** [`full_logits`]: every row's complete logits row equals a one-row step's logits row on
//!   the same prefix. The match is bit for bit over the whole row.
//! * **C** [`later_rows_isolated`]: changing the rows after row `i`, or their number, leaves rows
//!   `0..=i` unchanged. A control shows that an earlier row does reach the later ones, so the check
//!   cannot pass because nothing is connected.
//! * **D** [`accepted_prefix`]: for every accepted-prefix length `a`, the whole observable state
//!   after the commit matches a one-row loop through the same `a + 1` tokens. That state holds the
//!   model state (recurrent, convolution, KV and its length), the tokens, the pending token, the
//!   sampler's generator and the next step's logits.
//! * **E** [`ties_break_low`]: the window's draw on exact ties is the one-row draw, which takes the
//!   lowest id.
//! * **G** [`repeated_rollbacks`] (not a letter of the spec, D1 spec section 5): runs many windows
//!   in a row with varied accepted prefixes. The prefixes include the same prefix twice and a full
//!   rejection right after another. It compares them against a one-row loop of the same total
//!   length. It compares the whole observable state after the first windows, in the middle and at
//!   the end.
//! * **F** [`failure_recovery`] (not a letter of the spec): a fault injected mid-window
//!   or mid-replay leaves the pre-window state or a refusing model. It never leaves a silent
//!   partial state.
//!
//! Test B (per-layer taps) needs device-side debug taps and is not covered.
//!
//! **Status.** On the host these checks run against a fake model, including flawed copies of it.
//! Each check has a test that it fails on the flaw it is meant to catch, because an oracle
//! that cannot fail proves nothing. Implementing `D1Subject` for a real step checks it.

use super::{
    accept::Accepted,
    driver::{Drafter, Proposal, Speculator, WindowModel},
    window::{Commit, Window},
};
use crate::{
    EngError,
    family::{
        executor::GenerationState,
        sampler::Sampler,
        session::{DecodeSession, Limits},
    },
    tokenizer::{IncrementalDecoder, Tokenizer},
};
use std::{fmt, ops::AddAssign};

const A: &str = "A full logits";
const C: &str = "C later-row isolation";
const D: &str = "D accepted prefix, commit and rollback";
const E: &str = "E ties";
const F: &str = "F failure recovery";
const G: &str = "G repeated rollback cycles";

/// The job limit of the oracle's generations: far above any window.
const MAX_TOKENS: u32 = 4_096;

/// Where a fault is injected.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Fault {
    /// While the window feeds row `i`.
    Feed(usize),
    /// While the commit replays kept row `i`.
    Replay(usize),
    /// While the device path copies the state after row `i` into its slot.
    Capture(usize),
    /// While the device path copies a slot back at commit.
    Restore,
    /// While the host commit finishes the pending prefix save, before the import. This is a
    /// refusal: without Q2, the state would stay valid at the end of the window.
    PrefixSave,
    /// While the host commit checks the saved state, before `begin_import` (a refusal).
    CheckImport,
    /// While the host commit checks the resident KV, before `begin_import` (a refusal).
    ResidentKv,
    /// While the host import writes the device, after `begin_import` (poisons).
    ImportDevice,
    /// While the commit replays kept row `i`, the row is refused before launch. That takes the step
    /// back and leaves a valid state behind the verdict without Q2.
    ReplayRefused(usize),
    /// Not an injection: the plan commits a verdict whose committed rows are not the window's.
    Verdict,
}

/// What the checks need from a model, on top of the window interface.
pub(crate) trait D1Subject: WindowModel {
    /// Everything that commit and rollback must restore, compared bitwise.
    type State;

    /// Copies the committed state. The model keeps running from where it was.
    fn snapshot(&mut self) -> Result<Self::State, EngError>;

    /// Makes the model's state equal `state`, including after a failure left it poisoned.
    fn restore(&mut self, state: &Self::State) -> Result<(), EngError>;

    /// Describes the first difference between two states, or `None` for bitwise-equal states.
    fn state_difference(&self, left: &Self::State, right: &Self::State) -> Option<String>;

    /// The complete logits row of every row of the window that `run_window` just ran.
    fn window_rows(&self) -> Result<Vec<Vec<f32>>, EngError>;

    /// Arms one fault for the next window or commit. A test hook: the fault fires once.
    fn inject_fault(&mut self, fault: Fault);

    /// The fault points of a window of `rows` rows with the verdict each is committed under. The
    /// fault is armed, the window runs, the verdict is committed, and the call must fail. The
    /// default is the replay path (`Feed`, `Replay`). A model that rolls back another way lists its
    /// own points.
    fn fault_plan(&self, rows: usize) -> Vec<(Fault, Commit)> {
        faults_for(rows)
    }

    /// Whether a failed commit of this subject sets a recovery gate that only a reset clears. With
    /// a gate, check F requires that after every fault, a step, a snapshot and an import without a
    /// reset are all refused. The default is no gate.
    fn models_recovery_gate(&self) -> bool {
        false
    }

    /// Imports `state` WITHOUT a reset first. A subject that models the gate must refuse it after
    /// a fault.
    fn import_without_reset(&mut self, _state: &Self::State) -> Option<Result<(), EngError>> {
        None
    }
}

/// A failed check.
#[derive(Debug)]
pub(crate) struct D1Failure {
    /// The check, by its letter.
    pub(crate) test: &'static str,
    pub(crate) detail: String,
    /// True for a contract violation. False for a model error where the check needed a result.
    pub(crate) violation: bool,
}

impl D1Failure {
    fn violation(test: &'static str, detail: impl Into<String>) -> Self {
        Self {
            test,
            detail: detail.into(),
            violation: true,
        }
    }
}

impl fmt::Display for D1Failure {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let kind = if self.violation {
            "violation"
        } else {
            "engine error"
        };
        write!(f, "D1 {kind} in test {}: {}", self.test, self.detail)
    }
}

pub(crate) type Verdict<T> = Result<T, D1Failure>;

trait At<T> {
    fn at(self, test: &'static str) -> Verdict<T>;
}

impl<T> At<T> for Result<T, EngError> {
    fn at(self, test: &'static str) -> Verdict<T> {
        self.map_err(|error| D1Failure {
            test,
            detail: format!("{error:?}"),
            violation: false,
        })
    }
}

/// How much a check compared.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Tally {
    pub(crate) comparisons: usize,
    /// Rows whose maximum is shared by two or more ids (E only).
    pub(crate) exact_ties: usize,
}

impl AddAssign for Tally {
    fn add_assign(&mut self, other: Self) {
        self.comparisons += other.comparisons;
        self.exact_ties += other.exact_ties;
    }
}

/// The result line of a passed check. A tie check that met no exact tie did not exercise the tie
/// rule, and says so instead of a plain PASS. The line does not open with `PASS`, so a grep or a
/// prefix match for PASS never counts it. The test itself still succeeds.
pub(crate) fn describe_pass(test: &str, tally: &Tally) -> String {
    if test == "E" && tally.exact_ties == 0 {
        return format!(
            "TIE RULE NOT EXERCISED comparisons={} exact_ties=0 (no row had an exact tie, \
             so only agreement of the draws was shown)",
            tally.comparisons
        );
    }
    format!(
        "PASS comparisons={} exact_ties={}",
        tally.comparisons, tally.exact_ties
    )
}

/// The first element whose bit pattern differs, or a length mismatch. Bitwise: `0.0` and `-0.0`
/// differ, and two NaNs with the same payload are equal.
pub(crate) fn first_bit_difference(left: &[f32], right: &[f32]) -> Option<String> {
    if left.len() != right.len() {
        return Some(format!("lengths {} and {}", left.len(), right.len()));
    }
    left.iter()
        .zip(right)
        .position(|(a, b)| a.to_bits() != b.to_bits())
        .map(|at| {
            format!(
                "element {at}: {:#010x} ({}) against {:#010x} ({})",
                left[at].to_bits(),
                left[at],
                right[at].to_bits(),
                right[at]
            )
        })
}

/// The first byte that differs, or a length mismatch.
pub(crate) fn first_byte_difference(left: &[u8], right: &[u8]) -> Option<String> {
    if left.len() != right.len() {
        return Some(format!("lengths {} and {}", left.len(), right.len()));
    }
    left.iter()
        .zip(right)
        .position(|(a, b)| a != b)
        .map(|at| format!("byte {at}: {:#04x} against {:#04x}", left[at], right[at]))
}

/// The id of the largest logit among the first `vocab`, the lowest id on an exact tie. Written
/// apart from `Sampler` so that the tie rule is checked against a second statement of it.
pub(crate) fn host_greedy(row: &[f32], vocab: usize) -> u32 {
    let mut best = 0;
    for (id, value) in row[..vocab].iter().enumerate() {
        if *value > row[best] {
            best = id;
        }
    }
    best as u32
}

/// How many of the first `vocab` ids share the largest value (`0.0` and `-0.0` are equal).
pub(crate) fn tied_at_maximum(row: &[f32], vocab: usize) -> usize {
    let top = row[host_greedy(row, vocab) as usize];
    row[..vocab].iter().filter(|value| **value == top).count()
}

/// Check A: the rows of one window against one-row steps on the same prefix, from the state the
/// subject is in now. The subject is back in that state on return.
pub(crate) fn full_logits<S: D1Subject>(subject: &mut S, inputs: &[u32]) -> Verdict<Tally> {
    let base = subject.snapshot().at(A)?;
    let mut reference = Vec::with_capacity(inputs.len());
    for &token in inputs {
        reference.push(subject.logits(token).at(A)?);
    }
    subject.restore(&base).at(A)?;
    let rows = window_rows_of(subject, inputs, A)?;
    subject.restore(&base).at(A)?;
    if rows.len() != reference.len() {
        return Err(D1Failure::violation(
            A,
            format!(
                "the window kept {} rows for {} inputs",
                rows.len(),
                inputs.len()
            ),
        ));
    }
    let mut tally = Tally::default();
    for (row, (got, want)) in rows.iter().zip(&reference).enumerate() {
        tally.comparisons += 1;
        if let Some(difference) = first_bit_difference(got, want) {
            return Err(D1Failure::violation(
                A,
                format!(
                    "row {row} of a {}-row window differs from the one-row step: {difference}",
                    inputs.len()
                ),
            ));
        }
    }
    Ok(tally)
}

fn window_rows_of<S: D1Subject>(
    subject: &mut S,
    inputs: &[u32],
    test: &'static str,
) -> Verdict<Vec<Vec<f32>>> {
    subject.run_window(inputs).at(test)?;
    subject.window_rows().at(test)
}

/// The tokens that replace the rows after row `i`: all one token, and the original tail reversed.
fn later_variants(inputs: &[u32], i: usize, alternatives: &[u32]) -> Vec<Vec<u32>> {
    let mut variants = Vec::new();
    for &alternative in alternatives {
        let mut fill = inputs.to_vec();
        fill[i + 1..].fill(alternative);
        variants.push(fill);
    }
    let mut reversed = inputs.to_vec();
    reversed[i + 1..].reverse();
    variants.push(reversed);
    variants
}

/// Check C: rows `0..=i` do not move for changes to or removal of the rows after `i`.
/// `alternatives` are the replacement tokens (a stop token, the sentinel, the largest id, a
/// repeat). The control
/// changes row 0 and requires row 1 to move.
pub(crate) fn later_rows_isolated<S: D1Subject>(
    subject: &mut S,
    inputs: &[u32],
    alternatives: &[u32],
) -> Verdict<Tally> {
    let base = subject.snapshot().at(C)?;
    let original = window_rows_of(subject, inputs, C)?;
    let mut tally = Tally::default();
    let mut compare = |label: String, rows: &[Vec<f32>], upto: usize| -> Verdict<()> {
        for (row, want) in original.iter().enumerate().take(upto + 1) {
            tally.comparisons += 1;
            let got = rows.get(row).map_or(&[][..], Vec::as_slice);
            if let Some(difference) = first_bit_difference(got, want) {
                return Err(D1Failure::violation(
                    C,
                    format!("row {row} moved when {label}: {difference}"),
                ));
            }
        }
        Ok(())
    };
    for i in 0..inputs.len().saturating_sub(1) {
        for variant in later_variants(inputs, i, alternatives) {
            subject.restore(&base).at(C)?;
            let rows = window_rows_of(subject, &variant, C)?;
            compare(
                format!("rows after {i} became {:?}", &variant[i + 1..]),
                &rows,
                i,
            )?;
        }
        subject.restore(&base).at(C)?;
        let rows = window_rows_of(subject, &inputs[..=i], C)?;
        compare(format!("the window ended after row {i}"), &rows, i)?;
    }
    control_reaches_later_rows(subject, &base, inputs, alternatives, &original)?;
    subject.restore(&base).at(C)?;
    Ok(tally)
}

/// An earlier row must change a later one, or the isolation above compared unconnected values.
fn control_reaches_later_rows<S: D1Subject>(
    subject: &mut S,
    base: &S::State,
    inputs: &[u32],
    alternatives: &[u32],
    original: &[Vec<f32>],
) -> Verdict<()> {
    if inputs.len() < 2 {
        return Ok(());
    }
    let Some(&other) = alternatives.iter().find(|&&token| token != inputs[0]) else {
        return Err(D1Failure::violation(C, "control: no alternative token"));
    };
    let mut changed = inputs.to_vec();
    changed[0] = other;
    subject.restore(base).at(C)?;
    let rows = window_rows_of(subject, &changed, C)?;
    if first_bit_difference(&rows[1], &original[1]).is_none() {
        return Err(D1Failure::violation(
            C,
            format!(
                "control: changing row 0 to {other} left row 1 unchanged; \
                 the rows are not connected, so the isolation result is vacuous"
            ),
        ));
    }
    Ok(())
}

/// A synthetic tokenizer: ids 0 to 7 are the letters a to h. For fake models.
pub(crate) const FAKE_TOKENIZER_JSON: &str = r#"{"version":"1.0","truncation":null,"padding":null,"added_tokens":[],"normalizer":null,"pre_tokenizer":{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":false,"use_regex":false},"post_processor":{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":false,"use_regex":false},"decoder":{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":false,"use_regex":false},"model":{"type":"BPE","dropout":null,"unk_token":null,"continuing_subword_prefix":null,"end_of_word_suffix":null,"fuse_unk":false,"byte_fallback":false,"ignore_merges":false,"vocab":{"a":0,"b":1,"c":2,"d":3,"e":4,"f":5,"g":6,"h":7},"merges":[]}}"#;

/// What the driver-level checks need around the subject. This holds the prefilled session (matching
/// the subject's state), the tokenizer for the generation state, and the job limits.
pub(crate) struct Setup<'a> {
    pub(crate) session: &'a DecodeSession,
    pub(crate) tokenizer: &'a Tokenizer,
    pub(crate) limits: Limits<'a>,
}

impl Setup<'_> {
    fn generation(&self, sampler: Sampler) -> GenerationState {
        GenerationState::with_sampler(IncrementalDecoder::new(self.tokenizer), sampler)
            .with_max_tokens(MAX_TOKENS)
    }
}

/// Drafts accepted exactly `accepted` deep. The first `accepted` drafts are the draws of a one-row
/// run. The next draft differs from the draw, and `tail` chooses the remaining later rows. One
/// window only.
struct ExactAccept {
    reference: Vec<u32>,
    prompt_len: usize,
    drafts: usize,
    accepted: usize,
    tail: u32,
    vocab: u32,
}

impl ExactAccept {
    fn draft(&self, at: usize, emitted: usize) -> u32 {
        let draw = self.reference[emitted + at];
        if at < self.accepted {
            return draw;
        }
        // `1 + tail` is below the vocabulary, so `wrong` never equals the draw.
        let offset = if at == self.accepted {
            1 + self.tail
        } else {
            3 + self.tail * 5 + at as u32
        };
        (draw + offset) % self.vocab
    }
}

impl Drafter for ExactAccept {
    fn propose(&mut self, history: &[u32], room: usize) -> Result<Proposal, EngError> {
        let emitted = history.len() - self.prompt_len;
        let count = self.drafts.min(room);
        Ok(Proposal {
            tokens: (0..count).map(|at| self.draft(at, emitted)).collect(),
            scores: Vec::new(),
        })
    }

    fn observe(&mut self, _window: &Window, _accepted: &Accepted) -> Result<(), EngError> {
        Ok(())
    }
}

/// Everything observable after `steps` committed tokens, plus the next step. Crate-visible so
/// that the comparator can be tested field by field.
pub(crate) struct Observed<St> {
    pub(crate) tokens: Vec<u32>,
    pub(crate) history: Vec<u32>,
    pub(crate) pending: Option<u32>,
    pub(crate) rng: u64,
    pub(crate) remaining: Option<u32>,
    pub(crate) fed: usize,
    pub(crate) state: St,
    pub(crate) next_logits: Vec<f32>,
    pub(crate) state_after_next: St,
}

fn observe<S: D1Subject>(
    subject: &mut S,
    session: &DecodeSession,
    generation: &GenerationState,
    tokens: Vec<u32>,
) -> Verdict<Observed<S::State>> {
    let state = subject.snapshot().at(D)?;
    let fed = subject.fed();
    let pending = session.pending();
    let next =
        pending.ok_or_else(|| D1Failure::violation(D, "no pending token after the commit"))?;
    let next_logits = subject.logits(next).at(D)?;
    Ok(Observed {
        tokens,
        history: session.history().to_vec(),
        pending,
        rng: generation.sampler.rng_state(),
        remaining: generation.remaining_tokens(),
        fed,
        state,
        next_logits,
        state_after_next: subject.snapshot().at(D)?,
    })
}

/// `steps` one-row decodes from the subject's current state.
fn one_row_tokens<S: D1Subject>(
    subject: &mut S,
    setup: &Setup<'_>,
    make_sampler: &dyn Fn() -> Sampler,
    steps: usize,
) -> Verdict<(Vec<u32>, DecodeSession, GenerationState)> {
    let mut session = setup.session.clone();
    let mut generation = setup.generation(make_sampler());
    let mut tokens = Vec::new();
    for _ in 0..steps {
        let batch = session
            .decode(subject, &mut generation, &setup.limits)
            .at(D)?;
        tokens.extend(batch.tokens);
    }
    Ok((tokens, session, generation))
}

/// The first difference between a one-row run and a window, by field.
pub(crate) fn observed_difference<S: D1Subject>(
    subject: &S,
    window: &Observed<S::State>,
    one_row: &Observed<S::State>,
) -> Option<String> {
    let field = |name: &str, same: bool| (!same).then(|| name.to_owned());
    field("committed tokens", window.tokens == one_row.tokens)
        .or_else(|| field("session history", window.history == one_row.history))
        .or_else(|| field("pending token", window.pending == one_row.pending))
        .or_else(|| field("sampler generator state", window.rng == one_row.rng))
        .or_else(|| {
            field(
                "remaining output budget",
                window.remaining == one_row.remaining,
            )
        })
        .or_else(|| field("rows fed", window.fed == one_row.fed))
        .or_else(|| {
            subject
                .state_difference(&window.state, &one_row.state)
                .map(|d| format!("committed state: {d}"))
        })
        .or_else(|| {
            first_bit_difference(&window.next_logits, &one_row.next_logits)
                .map(|d| format!("next-step logits: {d}"))
        })
        .or_else(|| {
            subject
                .state_difference(&window.state_after_next, &one_row.state_after_next)
                .map(|d| format!("state after the next step: {d}"))
        })
}

/// Check D with the real driver, for every `a` in `0..=drafts`. One speculative step whose window
/// of `drafts + 1` rows accepts exactly `a` drafts must leave everything a one-row loop of `a + 1`
/// tokens leaves. Each `a` uses two different tails of later rows (they must not matter). The
/// subject is in the prefilled state of `setup.session` on entry and on return.
pub(crate) fn accepted_prefix<S: D1Subject>(
    subject: &mut S,
    setup: &Setup<'_>,
    drafts: usize,
    make_sampler: &dyn Fn() -> Sampler,
) -> Verdict<Tally> {
    let base = subject.snapshot().at(D)?;
    let (reference, ..) = one_row_tokens(subject, setup, make_sampler, drafts + 1)?;
    subject.restore(&base).at(D)?;
    let mut tally = Tally::default();
    for accepted in 0..=drafts {
        for tail in 0..2 {
            let (tokens, session, generation) =
                one_row_tokens(subject, setup, make_sampler, accepted + 1)?;
            let one_row = observe(subject, &session, &generation, tokens)?;
            subject.restore(&base).at(D)?;

            let drafter = ExactAccept {
                reference: reference.clone(),
                prompt_len: setup.session.history().len(),
                drafts,
                accepted,
                tail,
                vocab: setup.limits.sampler_vocab as u32,
            };
            let mut speculator = Speculator::new(drafter, drafts);
            let mut session = setup.session.clone();
            let mut generation = setup.generation(make_sampler());
            let batch = speculator
                .decode(&mut session, subject, &mut generation, &setup.limits)
                .at(D)?;
            let ran = format!(
                "windows=1 rows_fed={} drafted={drafts} accepted={accepted} emitted={}",
                drafts + 1,
                accepted + 1
            );
            if !speculator.stats.line().contains(&ran) {
                return Err(D1Failure::violation(
                    D,
                    format!(
                        "the scripted window did not run as planned ({ran}): {}",
                        speculator.stats.line()
                    ),
                ));
            }
            let window = observe(subject, &session, &generation, batch.tokens)?;
            subject.restore(&base).at(D)?;
            tally.comparisons += 1;
            if let Some(difference) = observed_difference(subject, &window, &one_row) {
                return Err(D1Failure::violation(
                    D,
                    format!(
                        "a={accepted} of {drafts} drafts (tail variant {tail}): {difference} \
                         differs from the one-row loop"
                    ),
                ));
            }
        }
    }
    Ok(tally)
}

/// Drafts for a run of windows whose accepted prefixes follow `pattern`. Window `w` is accepted
/// exactly `pattern[w % len]` deep. The draft after it differs from the draw, and the rest are
/// other tokens. The first `accepted` drafts are the draws of a one-row run.
struct CycleAccept {
    reference: Vec<u32>,
    prompt_len: usize,
    drafts: usize,
    pattern: Vec<usize>,
    vocab: u32,
    window: usize,
}

impl Drafter for CycleAccept {
    fn propose(&mut self, history: &[u32], room: usize) -> Result<Proposal, EngError> {
        let emitted = history.len() - self.prompt_len;
        let accepted = self.pattern[self.window % self.pattern.len()];
        self.window += 1;
        let tail = (self.window % 2) as u32;
        let count = self.drafts.min(room);
        let tokens = (0..count)
            .map(|at| {
                let draw = self.reference[emitted + at];
                if at < accepted {
                    return draw;
                }
                let offset = if at == accepted {
                    1 + tail
                } else {
                    3 + tail * 5 + at as u32
                };
                (draw + offset) % self.vocab
            })
            .collect();
        Ok(Proposal {
            tokens,
            scores: Vec::new(),
        })
    }

    fn observe(&mut self, _window: &Window, _accepted: &Accepted) -> Result<(), EngError> {
        Ok(())
    }
}

/// The accepted prefixes of `windows` windows of `drafts` drafts. They cover a full rejection
/// twice, a full acceptance, the same middle prefix twice, and a rejection right after an
/// acceptance. A fixed pseudo-random run over every depth follows (no clock, no entropy, same run
/// every time).
fn rollback_pattern(drafts: usize, windows: usize) -> Vec<usize> {
    let mid = drafts / 2;
    let mut pattern = vec![0, 0, drafts, mid, mid, 0];
    let mut x: u64 = 0x9E37_79B9_7F4A_7C15;
    while pattern.len() < windows {
        x = x.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
        pattern.push(((x >> 33) as usize) % (drafts + 1));
    }
    pattern.truncate(windows);
    pattern
}

/// Runs `windows` speculative steps from the subject's current state and returns what was emitted
/// per window, with the session and the generator they leave.
fn run_cycles<S: D1Subject>(
    subject: &mut S,
    setup: &Setup<'_>,
    make_sampler: &dyn Fn() -> Sampler,
    reference: &[u32],
    drafts: usize,
    pattern: &[usize],
) -> Verdict<(Vec<Vec<u32>>, DecodeSession, GenerationState)> {
    let drafter = CycleAccept {
        reference: reference.to_vec(),
        prompt_len: setup.session.history().len(),
        drafts,
        pattern: pattern.to_vec(),
        vocab: setup.limits.sampler_vocab as u32,
        window: 0,
    };
    let mut speculator = Speculator::new(drafter, drafts);
    let mut session = setup.session.clone();
    let mut generation = setup.generation(make_sampler());
    let mut emitted = Vec::new();
    for (window, &accepted) in pattern.iter().enumerate() {
        let batch = speculator
            .decode(&mut session, subject, &mut generation, &setup.limits)
            .at(G)?;
        if batch.tokens.len() != accepted + 1 {
            return Err(D1Failure::violation(
                G,
                format!(
                    "window {window} was planned to accept {accepted} drafts and emitted {} tokens",
                    batch.tokens.len()
                ),
            ));
        }
        emitted.push(batch.tokens);
    }
    Ok((emitted, session, generation))
}

/// Check G runs `windows` speculative steps in a row, each accepted to the depth `rollback_pattern`
/// says. They leave the tokens, the history, the pending token, the generator and the model state
/// of a one-row loop of the same total length. The same holds for the first 1, 2, 3
/// and `windows / 2` steps. No window is followed by an import or a reset, so rollbacks pile up on
/// one state. The subject is in the prefilled state of `setup.session` on entry and on return.
pub(crate) fn repeated_rollbacks<S: D1Subject>(
    subject: &mut S,
    setup: &Setup<'_>,
    drafts: usize,
    make_sampler: &dyn Fn() -> Sampler,
    windows: usize,
) -> Verdict<Tally> {
    let pattern = rollback_pattern(drafts, windows);
    let total: usize = pattern.iter().map(|accepted| accepted + 1).sum();
    let base = subject.snapshot().at(G)?;
    let (reference, ..) = one_row_tokens(subject, setup, make_sampler, total + drafts + 1)?;
    subject.restore(&base).at(G)?;
    let mut tally = Tally::default();
    let mut checkpoints = vec![1, 2, 3, windows / 2, windows];
    checkpoints.retain(|&count| count >= 1 && count <= windows);
    checkpoints.sort_unstable();
    checkpoints.dedup();
    for count in checkpoints {
        let prefix = &pattern[..count];
        let steps: usize = prefix.iter().map(|accepted| accepted + 1).sum();
        let (tokens, session, generation) = one_row_tokens(subject, setup, make_sampler, steps)?;
        let one_row = observe(subject, &session, &generation, tokens)?;
        subject.restore(&base).at(G)?;

        let (emitted, session, generation) =
            run_cycles(subject, setup, make_sampler, &reference, drafts, prefix)?;
        let tokens: Vec<u32> = emitted.concat();
        if tokens != reference[..steps] {
            return Err(D1Failure::violation(
                G,
                format!("after {count} windows the emitted tokens differ from the one-row loop"),
            ));
        }
        let window = observe(subject, &session, &generation, tokens)?;
        subject.restore(&base).at(G)?;
        tally.comparisons += 1;
        if let Some(difference) = observed_difference(subject, &window, &one_row) {
            return Err(D1Failure::violation(
                G,
                format!(
                    "after {count} windows (accepted {prefix:?}): {difference} differs from the \
                     one-row loop"
                ),
            ));
        }
    }
    Ok(tally)
}

/// Check E tests every row of a window. The window's greedy draw, the one-row step's greedy draw,
/// the engine's sampler, and the plain rule must give one id: the lowest tied id.
/// `tally.exact_ties` counts the rows that had a tie, so a caller can see whether the data
/// exercised the rule.
pub(crate) fn ties_break_low<S: D1Subject>(
    subject: &mut S,
    vocab: usize,
    inputs: &[u32],
) -> Verdict<Tally> {
    let base = subject.snapshot().at(E)?;
    let mut one_row = Vec::with_capacity(inputs.len());
    for &token in inputs {
        let mut greedy = Sampler::greedy();
        one_row.push(subject.next_token(token, &mut greedy, vocab).at(E)?);
    }
    subject.restore(&base).at(E)?;
    let rows = window_rows_of(subject, inputs, E)?;
    let mut tally = Tally::default();
    for (row, logits) in rows.iter().enumerate() {
        let window = subject.draw(row, &mut Sampler::greedy(), vocab).at(E)?;
        let engine = Sampler::greedy().sample(&logits[..vocab]).at(E)?;
        let statement = host_greedy(logits, vocab);
        tally.comparisons += 1;
        tally.exact_ties += usize::from(tied_at_maximum(logits, vocab) > 1);
        if [engine, statement, one_row[row]] != [window; 3] {
            return Err(D1Failure::violation(
                E,
                format!(
                    "row {row}: window draw {window}, one-row draw {}, engine rule {engine}, \
                     lowest-id rule {statement}",
                    one_row[row]
                ),
            ));
        }
    }
    subject.restore(&base).at(E)?;
    Ok(tally)
}

/// The faults of check F for a window of `rows` rows.
pub(crate) fn faults_for(rows: usize) -> Vec<(Fault, Commit)> {
    let kept = rows.saturating_sub(1).max(1);
    let commit = Commit {
        committed_rows: 0,
        kept_rows: kept,
        discarded_rows: rows - kept,
        state_slot: kept - 1,
    };
    let mut faults = vec![(Fault::Feed(0), commit), (Fault::Feed(rows - 1), commit)];
    if commit.discarded_rows > 0 {
        faults.push((Fault::Replay(0), commit));
        faults.push((Fault::Replay(kept - 1), commit));
    }
    faults
}

/// The fault points of a window of `rows` rows over `base` committed rows for a model with per-row
/// state slots. They inject faults at the first and last feed and at the first and last capture.
/// They also inject faults at the restore under two verdicts: keep one row (slot 0) and keep all
/// but one (the last slot). The verdicts name the committed rows, which the slot path checks.
pub(crate) fn slot_faults_for(base: usize, rows: usize) -> Vec<(Fault, Commit)> {
    let under = |kept: usize| Commit {
        committed_rows: base + kept,
        kept_rows: kept,
        discarded_rows: rows - kept,
        state_slot: kept - 1,
    };
    let mut faults = vec![
        (Fault::Feed(0), under(1)),
        (Fault::Feed(rows - 1), under(1)),
        (Fault::Capture(0), under(1)),
    ];
    if rows > 2 {
        faults.push((Fault::Capture(rows - 2), under(1)));
        faults.push((Fault::Restore, under(rows - 1)));
    }
    faults.push((Fault::Restore, under(1)));
    faults
}

/// The fault points of a window of `rows` rows over `base` committed rows for the host path. They
/// cover the feed, the three refusals before `begin_import`, and the device failure after it. They
/// also cover the replay (a poisoning failure and a refusal before launch) and a verdict that is
/// not the window's. Each commits under a partial verdict so a rollback is attempted, named by the
/// committed rows it keeps.
pub(crate) fn host_faults_for(base: usize, rows: usize) -> Vec<(Fault, Commit)> {
    let kept = rows.saturating_sub(1).max(1);
    let under = |committed: usize| Commit {
        committed_rows: committed,
        kept_rows: kept,
        discarded_rows: rows - kept,
        state_slot: kept - 1,
    };
    let right = under(base + kept);
    let mut faults = vec![(Fault::Feed(0), right), (Fault::Feed(rows - 1), right)];
    if right.discarded_rows > 0 {
        faults.extend([
            (Fault::PrefixSave, right),
            (Fault::CheckImport, right),
            (Fault::ResidentKv, right),
            (Fault::ImportDevice, right),
            (Fault::Replay(0), right),
            (Fault::Replay(kept - 1), right),
            (Fault::ReplayRefused(0), right),
            (Fault::ReplayRefused(kept - 1), right),
            (Fault::Verdict, under(base + kept + 1)),
        ]);
    }
    faults
}

/// Check F: each fault ends the call with an error and leaves no window to draw from or commit. It
/// also leaves either the pre-window state or a model that refuses to go on. Restoring the
/// pre-window state then lets the same window run again with the same rows.
///
/// **What this models.** A fault is injected at a feed or replay row, or at a refusal
/// before `begin_import` (`PrefixSave`, `CheckImport`, `ResidentKv`). It can also occur at a device
/// failure after it (`ImportDevice`) or at a replay row refused before launch (`ReplayRefused`).
/// Other cases are a capture or restore device fault, or a verdict that is not the window's
/// (`Verdict`). Every one of them must end the call with an error and leave a closed window. For a
/// subject with a recovery gate (`D1Subject::import_without_reset`), a failed commit leaves a state
/// that refuses three calls. It refuses a snapshot, a step and an import without a reset. The safe
/// recovery is `reset_state`, which `D1Subject::restore` performs before the import.
pub(crate) fn failure_recovery<S: D1Subject>(
    subject: &mut S,
    vocab: usize,
    inputs: &[u32],
) -> Verdict<Tally> {
    let base = subject.snapshot().at(F)?;
    let clean = window_rows_of(subject, inputs, F)?;
    subject.restore(&base).at(F)?;
    let mut tally = Tally::default();
    for (fault, commit) in subject.fault_plan(inputs.len()) {
        subject.restore(&base).at(F)?;
        subject.inject_fault(fault);
        let ran = subject.run_window(inputs).and_then(|()| {
            subject.commit_window(&commit)?;
            Ok(())
        });
        if ran.is_ok() {
            return Err(D1Failure::violation(
                F,
                format!("{fault:?} did not fail the call"),
            ));
        }
        if subject.draw(0, &mut Sampler::greedy(), vocab).is_ok() {
            return Err(D1Failure::violation(
                F,
                format!("{fault:?}: a draw came from a dead window"),
            ));
        }
        if subject.commit_window(&commit).is_ok() {
            return Err(D1Failure::violation(
                F,
                format!("{fault:?}: a dead window committed"),
            ));
        }
        require_closed_or_rolled_back(subject, &base, inputs[0], fault)?;
        require_gated(subject, &base, inputs[0], fault)?;
        subject.restore(&base).at(F)?;
        let rows = window_rows_of(subject, inputs, F)?;
        subject.restore(&base).at(F)?;
        tally.comparisons += 1;
        for (row, (got, want)) in rows.iter().zip(&clean).enumerate() {
            if let Some(difference) = first_bit_difference(got, want) {
                return Err(D1Failure::violation(
                    F,
                    format!("{fault:?}: after recovery row {row} moved: {difference}"),
                ));
            }
        }
    }
    Ok(tally)
}

/// A subject with a recovery gate (`import_without_reset` answers) must refuse a snapshot, a step
/// and an import that skips the reset after the fault. The pre-window-state outcome that
/// `require_closed_or_rolled_back` accepts is not enough for it: a failed commit may not leave a
/// usable state at all.
fn require_gated<S: D1Subject>(
    subject: &mut S,
    base: &S::State,
    token: u32,
    fault: Fault,
) -> Verdict<()> {
    let refused = |what: &str| {
        D1Failure::violation(
            F,
            format!("{fault:?}: {what} after a failed commit; only a reset may recover it"),
        )
    };
    if !subject.models_recovery_gate() {
        return Ok(());
    }
    // The order is the order of precedence of the messages: a subject that accepts a step and a
    // snapshot is reported for the step, so each assertion has a flawed subject that only it
    // (and not a later or earlier one) can report.
    if subject.logits(token).is_ok() {
        return Err(refused("a decode step was accepted"));
    }
    if subject.snapshot().is_ok() {
        return Err(refused("a snapshot was accepted"));
    }
    if matches!(subject.import_without_reset(base), Some(Ok(()))) {
        return Err(refused("an import without a reset was accepted"));
    }
    Ok(())
}

/// After a fault the state is the pre-window state, or the model refuses both a snapshot and a
/// step. A state that differs and still answers is a silent partial state.
fn require_closed_or_rolled_back<S: D1Subject>(
    subject: &mut S,
    base: &S::State,
    token: u32,
    fault: Fault,
) -> Verdict<()> {
    match subject.snapshot() {
        Ok(after) if subject.state_difference(&after, base).is_none() => Ok(()),
        Ok(_) | Err(_) => {
            if subject.logits(token).is_ok() {
                Err(D1Failure::violation(
                    F,
                    format!(
                        "{fault:?} left a state that is not the pre-window state and still \
                         answers a step: a silent partial state"
                    ),
                ))
            } else {
                Ok(())
            }
        }
    }
}
