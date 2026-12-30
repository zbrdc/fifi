//! Token and sequence scoring shared by every executor.
//!
//! One logits row is reduced in f64 after it is narrowed to the tokenizer vocabulary. The reduction
//! computes the true-token log-probability, the greedy argmax (ties to the lower id), the
//! runner-up, the full-distribution entropy, and the `top_n` entries. Probabilities are always
//! normalised over the full visible row, never over a truncated top-N set. The top-N entries are a
//! report, not a second distribution. The reductions are host-side in this slice and are the
//! reference for a later device reduction.
//!
//! A sequence score separates the prompt from the continuation. The first prompt token has no
//! preceding row and therefore no prompt log-probability. Every later prompt token and every
//! continuation token is judged in the exact history the model had. `nll`, `perplexity`, and the
//! mean entropy cover the continuation only. A score never applies sampling transforms: these are
//! raw model probabilities, not temperature-, top-p-, or grammar-shaped probabilities. A `-inf`
//! entry is an intentional mask: it carries zero probability, is excluded from argmax, runner-up,
//! top-N, and entropy, and a selected masked token is refused. NaN and `+inf` are unexpected model
//! outputs and are refused before any reduction.

use crate::EngError;

type Result<T> = std::result::Result<T, EngError>;

/// The natural-logarithm base of the bit: `bits = nats / ln 2`.
const LN2: f64 = std::f64::consts::LN_2;

/// Whether a multi-device executor advertises token scoring, decided once at start from its device
/// set. A set whose cards do not share one compute capability starts only under an unqualified
/// opt-in. A raw distribution read back from such a set has passed no numerical gate,
/// so heterogeneous card sessions do not score. The value is kept apart from the device-bound
/// sessions so the rule is tested on the host.
#[cfg(any(test, all(feature = "native-cuda", target_os = "linux")))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct DeviceSetScoring {
    homogeneous_compute_capability: bool,
}

/// `test` keeps the rule compiled for its host tests. Its one production caller is the multi-card
/// session, which exists only in the native CUDA build.
#[cfg(any(test, all(feature = "native-cuda", target_os = "linux")))]
impl DeviceSetScoring {
    /// The `BadRequest` text a heterogeneous device set answers to `ExecutorOps::score`.
    const REFUSAL: &'static str =
        "score: a heterogeneous card set (mixed compute capability) does not support token scoring";

    pub(crate) const fn new(homogeneous_compute_capability: bool) -> Self {
        Self {
            homogeneous_compute_capability,
        }
    }

    /// The `ExecutorOps::supports_score` answer of an executor over this device set.
    pub(crate) fn supports_score(self) -> bool {
        self.homogeneous_compute_capability
    }

    /// `Err` for a heterogeneous set, returned by `ExecutorOps::score` before it resets the
    /// session, so a refused score leaves the session untouched.
    pub(crate) fn check(self) -> Result<()> {
        if self.homogeneous_compute_capability {
            Ok(())
        } else {
            Err(EngError::BadRequest(Self::REFUSAL.into()))
        }
    }
}

/// The f64 log-probability of `token` and the full-row summary around it.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct TokenScore {
    /// The index of the token in its sequence (prompt or continuation).
    pub(crate) position: usize,
    pub(crate) token: u32,
    /// `log p(token)` in nats, normalised over the full visible vocabulary.
    pub(crate) logprob: f64,
    /// The greedy choice, ties to the lower id.
    pub(crate) argmax: u32,
    /// The best id other than `argmax`.
    pub(crate) runner_up: u32,
    /// `log p(argmax) - log p(token)`, zero for a matched token.
    pub(crate) margin: f64,
    /// The full-distribution entropy of this row, in nats.
    pub(crate) entropy: f64,
    /// The `top_n` entries, in falling order, ties to the lower id.
    pub(crate) top_logprobs: Vec<TopLogprob>,
    /// The UTF-8 bytes this token contributes in sequential decoding. Zero until the tokenizer pass
    /// attaches them. A token that completes a multi-byte character carries the whole character. A
    /// token that emits nothing carries zero.
    pub(crate) bytes: usize,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct TopLogprob {
    pub(crate) token: u32,
    pub(crate) logprob: f64,
}

/// What one scoring request asks for.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct ScoreRequest {
    pub(crate) prompt: Vec<u32>,
    pub(crate) continuation: Vec<u32>,
    /// The number of entries in each `top_logprobs` report. Zero reports none.
    pub(crate) top_n: usize,
    /// Whether to report prompt-token log-probabilities. The first prompt token is `None`
    /// because no row precedes it.
    pub(crate) include_prompt_logprobs: bool,
}

/// The score of one prompt and its continuation.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct ScoreOutput {
    pub(crate) prompt_tokens: usize,
    pub(crate) continuation_tokens: usize,
    /// One entry per prompt token. The first is `None` because it has no preceding row.
    pub(crate) prompt: Vec<Option<TokenScore>>,
    pub(crate) continuation: Vec<TokenScore>,
    /// The negative log-likelihood of the continuation, or `None` for an empty continuation.
    pub(crate) nll: Option<f64>,
    /// `nll / continuation_tokens`, or `None` for an empty continuation.
    pub(crate) mean_logprob: Option<f64>,
    /// `exp(mean_logprob)`, or `None` for an empty continuation.
    pub(crate) perplexity: Option<f64>,
    /// The mean full-distribution entropy over the continuation, or `None` for an
    /// empty continuation.
    pub(crate) entropy: Option<f64>,
    /// The UTF-8 bytes of the scored continuation, or zero before the tokenizer pass attaches
    /// the per-token byte lengths.
    pub(crate) continuation_bytes: usize,
    /// `nll / ln 2`, or `None` for an empty continuation.
    pub(crate) bits: Option<f64>,
    /// `bits / continuation_bytes`, or `None` with no known scored byte. This is the
    /// tokenizer-independent quality measure: the same text has the same byte count under
    /// every tokenizer.
    pub(crate) bpb: Option<f64>,
    /// Prompt tokens restored from the executor's prefix store before scoring. The count is zero
    /// with `prefix_reuse` off, `include_prompt_logprobs` set, or no matching cached prefix.
    pub(crate) reused_tokens: usize,
    /// Prefix-store report captured after prefix restore/save and before any post-score cleanup
    /// reset clears per-request lookup telemetry.
    pub(crate) prefix: Option<crate::sched::job::PrefixReport>,
}

impl ScoreOutput {
    /// Builds the summary from the records. The caller has already scored every token.
    /// A summary that is not finite is refused rather than serialized as a null or a
    /// misleading infinity.
    pub(crate) fn from_records(
        prompt_tokens: usize,
        continuation_tokens: usize,
        prompt: Vec<Option<TokenScore>>,
        continuation: Vec<TokenScore>,
    ) -> Result<Self> {
        let count = continuation.len();
        let (nll, mean_logprob, perplexity, entropy) = if count == 0 {
            (None, None, None, None)
        } else {
            let nll: f64 = continuation.iter().map(|record| -record.logprob).sum();
            let mean_logprob = -nll / count as f64;
            let entropy = continuation
                .iter()
                .map(|record| record.entropy)
                .sum::<f64>()
                / count as f64;
            (
                Some(nll),
                Some(mean_logprob),
                Some((-mean_logprob).exp()),
                Some(entropy),
            )
        };
        for (name, value) in [
            ("nll", nll),
            ("mean_logprob", mean_logprob),
            ("perplexity", perplexity),
            ("entropy", entropy),
        ] {
            if let Some(value) = value
                && !value.is_finite()
            {
                return Err(score_error(format!("{name} is not finite")));
            }
        }
        let continuation_bytes = continuation.iter().map(|record| record.bytes).sum();
        let bits = nll.map(|nll| nll / LN2);
        let bpb = bits
            .and_then(|bits| (continuation_bytes > 0).then(|| bits / continuation_bytes as f64));
        Ok(Self {
            prompt_tokens,
            continuation_tokens,
            prompt,
            continuation,
            nll,
            mean_logprob,
            perplexity,
            entropy,
            continuation_bytes,
            bits,
            bpb,
            reused_tokens: 0,
            prefix: None,
        })
    }

    /// Attaches the UTF-8 byte length of every continuation token, in sequence order. The executor
    /// cannot see the tokenizer, so its records carry zero until this pass. This pass recomputes
    /// the byte summary from the attached lengths. A length that does not match the continuation is
    /// refused rather than silently mis-attributing bytes.
    #[cfg(any(feature = "server", test))]
    pub(crate) fn attach_token_bytes(&mut self, bytes: Vec<usize>) -> Result<()> {
        if bytes.len() != self.continuation.len() {
            return Err(score_error(format!(
                "the tokenizer returned {} byte lengths for {} scored tokens",
                bytes.len(),
                self.continuation.len()
            )));
        }
        for (record, &count) in self.continuation.iter_mut().zip(&bytes) {
            record.bytes = count;
        }
        self.refresh_byte_summary();
        Ok(())
    }

    #[cfg(any(feature = "server", test))]
    fn refresh_byte_summary(&mut self) {
        let bytes = self.continuation.iter().map(|record| record.bytes).sum();
        let bits = self.nll.map(|nll| nll / LN2);
        let bpb = bits.and_then(|bits| (bytes > 0).then(|| bits / bytes as f64));
        self.continuation_bytes = bytes;
        self.bits = bits;
        self.bpb = bpb;
    }
}

/// A model-specific calibration of the raw selected-token margin. The identity calibration keeps
/// the raw gap. The evaluation that owns the model supplies a fitted scale/offset. A calibrated
/// margin is still not a correctness probability and is not comparable across models without their
/// own tokenizer-aware calibration.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct MarginCalibration {
    pub(crate) scale: f64,
    pub(crate) offset: f64,
}

impl MarginCalibration {
    #[cfg_attr(
        not(test),
        allow(dead_code, reason = "the ARC signal consumer lands with qualification")
    )]
    pub(crate) const IDENTITY: Self = Self {
        scale: 1.0,
        offset: 0.0,
    };

    pub(crate) fn apply(self, raw: f64) -> Option<f64> {
        let value = raw * self.scale + self.offset;
        (value.is_finite() && self.scale.is_finite() && self.offset.is_finite()).then_some(value)
    }
}

/// Aggregated continuation signals for ARC research. These are descriptive statistics over the
/// offline score, not a claim that the sampled answer is correct.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(
    not(test),
    allow(
        dead_code,
        reason = "ARC signal consumer lands after scoring qualification"
    )
)]
pub(crate) struct AnswerSignals {
    pub(crate) tokens: usize,
    pub(crate) mean_logprob: f64,
    pub(crate) mean_calibrated_margin: f64,
    pub(crate) mean_entropy: f64,
    /// The mean probability mass of the highest-ranked candidate, with top-N requested.
    pub(crate) mean_top1_mass: Option<f64>,
}

impl ScoreOutput {
    /// Continuation-only signals: prompt rows are excluded exactly as they are from NLL
    /// and perplexity. A continuation without a top-N report has no top-1 mass. It does not invent
    /// one from the selected token.
    #[cfg_attr(
        not(test),
        allow(
            dead_code,
            reason = "ARC signal consumer lands after scoring qualification"
        )
    )]
    pub(crate) fn answer_signals(&self, calibration: MarginCalibration) -> Option<AnswerSignals> {
        let tokens = self.continuation.len();
        if tokens == 0 {
            return None;
        }
        let mean = |values: Vec<f64>| values.iter().sum::<f64>() / tokens as f64;
        let margins = self
            .continuation
            .iter()
            .map(|record| calibration.apply(record.margin))
            .collect::<Option<Vec<_>>>()?;
        let top1 = self
            .continuation
            .iter()
            .map(|record| record.top_logprobs.first().map(|entry| entry.logprob.exp()))
            .collect::<Option<Vec<_>>>()
            .map(mean);
        Some(AnswerSignals {
            tokens,
            mean_logprob: self.mean_logprob?,
            mean_calibrated_margin: mean(margins),
            mean_entropy: self.entropy?,
            mean_top1_mass: top1,
        })
    }
}

/// What ARC may do with a score signal. There is deliberately no `Finalize` or `Correct`:
/// confidence never establishes answer correctness, so the strongest signal is a request to check.
/// Low confidence keeps reasoning/revision available.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum AnswerVerdict {
    ContinueReasoning,
    Verify,
}

/// Thresholds for the research policy. All must hold before `Verify`. A missing signal keeps
/// reasoning rather than treating absence as confidence.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct SignalPolicy {
    pub(crate) min_calibrated_margin: f64,
    pub(crate) max_entropy: f64,
    pub(crate) min_mean_logprob: f64,
    pub(crate) min_top1_mass: f64,
}

#[cfg_attr(
    not(test),
    allow(
        dead_code,
        reason = "ARC signal consumer lands after scoring qualification"
    )
)]
pub(crate) fn answer_verdict(signals: &AnswerSignals, policy: SignalPolicy) -> AnswerVerdict {
    let top1_confident = signals
        .mean_top1_mass
        .is_some_and(|mass| mass >= policy.min_top1_mass);
    if top1_confident
        && signals.mean_calibrated_margin >= policy.min_calibrated_margin
        && signals.mean_entropy <= policy.max_entropy
        && signals.mean_logprob >= policy.min_mean_logprob
    {
        AnswerVerdict::Verify
    } else {
        AnswerVerdict::ContinueReasoning
    }
}

/// The first `vocab` entries of a row. `-inf` is an intentional mask (zero probability). NaN
/// and `+inf` are unexpected model outputs and are refused. A vocabulary below two ids, or a row
/// with fewer than two unmasked ids, has no runner-up. A row narrower than the vocabulary is a
/// layout bug.
pub(crate) fn visible_row(logits: &[f32], vocab: usize) -> std::result::Result<&[f32], String> {
    if vocab < 2 {
        return Err(format!("a vocabulary of {vocab} ids has no runner-up"));
    }
    let visible = logits.get(..vocab).ok_or_else(|| {
        format!(
            "a logits row of {} values is narrower than the {vocab}-id vocabulary",
            logits.len()
        )
    })?;
    if let Some(index) = visible.iter().position(|logit| logit.is_nan()) {
        return Err(format!("logit {index} is NaN"));
    }
    if let Some(index) = visible.iter().position(|logit| *logit == f32::INFINITY) {
        return Err(format!("logit {index} is positive infinity"));
    }
    let unmasked = visible.iter().filter(|logit| logit.is_finite()).count();
    if unmasked < 2 {
        return Err(format!(
            "a row with {unmasked} unmasked ids has no runner-up"
        ));
    }
    Ok(visible)
}

/// The maximum logit and `ln(sum(exp(row - max)))`, kept separate so a caller can form
/// `(logit - max) - log_normalizer`. Adding the normalizer to a very large maximum first loses
/// small but real mass (for example, two tied `1e30` logits would report zero entropy).
pub(crate) fn max_and_log_normalizer(row: &[f32]) -> (f64, f64) {
    let max = row
        .iter()
        .copied()
        .fold(f32::NEG_INFINITY, |a, b| if b > a { b } else { a });
    if row.iter().any(|value| value.is_nan()) {
        return (f64::NAN, f64::NAN);
    }
    if !max.is_finite() {
        return (f64::from(max), 0.0);
    }
    let max = f64::from(max);
    let log_normalizer = row
        .iter()
        .map(|&value| (f64::from(value) - max).exp())
        .sum::<f64>()
        .ln();
    (max, log_normalizer)
}

/// Checks that `sampler_vocab` lies within `2..=vocab` for compact scoring.
#[cfg_attr(not(any(test, feature = "native-cuda")), allow(dead_code))]
pub(crate) fn check_compact_vocab(vocab: usize, sampler_vocab: usize) -> Result<()> {
    if !(2..=vocab).contains(&sampler_vocab) {
        return Err(EngError::BadRequest(format!(
            "score: sampler vocabulary {sampler_vocab} is outside 2..={vocab}"
        )));
    }
    Ok(())
}

/// Checks `sampler_vocab` and a single `selected` token id before any device mutation.
#[cfg_attr(not(any(test, feature = "native-cuda")), allow(dead_code))]
pub(crate) fn check_compact_row_token(
    vocab: usize,
    sampler_vocab: usize,
    selected: u32,
) -> Result<()> {
    check_compact_vocab(vocab, sampler_vocab)?;
    if selected as usize >= sampler_vocab {
        return Err(EngError::BadRequest(format!(
            "score: selected token {selected} is outside sampler_vocab {sampler_vocab}"
        )));
    }
    Ok(())
}

/// Checks upfront bounds for a batched compact-scoring chunk before any device KV/recurrent state
/// is mutated. Returns `Ok(true)` for a chunk eligible for batched scoring (`2..=max_batch`).
/// Returns `Ok(false)` for other chunks, where callers should fall back to single-row scoring.
#[cfg_attr(not(any(test, feature = "native-cuda")), allow(dead_code))]
pub(crate) fn check_compact_batch_tokens(
    family: &str,
    (inputs, selected): (&[u32], &[u32]),
    (pos, cells): (usize, usize),
    (vocab, sampler_vocab, max_batch): (usize, usize, usize),
) -> Result<bool> {
    if inputs.len() != selected.len() {
        return Err(EngError::BadRequest(format!(
            "{family}: batch inputs ({}) and selected ({}) length mismatch",
            inputs.len(),
            selected.len()
        )));
    }
    check_compact_vocab(vocab, sampler_vocab)?;
    if pos.checked_add(inputs.len()).is_none_or(|end| end > cells) {
        return Err(EngError::ContextLimit(format!(
            "{family}: {} tokens at position {pos} exceed the {cells} cached positions",
            inputs.len()
        )));
    }
    if let Some(&token) = inputs.iter().find(|&&t| t as usize >= vocab) {
        return Err(EngError::BadRequest(format!(
            "{family}: token {token} is outside the vocabulary of {vocab}"
        )));
    }
    if let Some(&tok) = selected.iter().find(|&&t| t as usize >= sampler_vocab) {
        return Err(EngError::BadRequest(format!(
            "score: selected token {tok} is outside the sampler vocabulary of {sampler_vocab}"
        )));
    }
    Ok(inputs.len() >= 2 && inputs.len() <= max_batch)
}

/// `ln(sum(exp(row)))` in f64, stable at the maximum. A row with a NaN returns NaN and an
/// all-`-inf` row returns `-inf`. Callers that require finite values use [`visible_row`] first.
/// Callers that subtract the result from a logit should prefer [`max_and_log_normalizer`],
/// which keeps the small normalizer separate from a very large maximum.
#[cfg(test)]
pub(crate) fn log_sum_exp(row: &[f32]) -> f64 {
    let (max, log_normalizer) = max_and_log_normalizer(row);
    max + log_normalizer
}

/// The log-probability of `true_id` under the row, using the separated maximum and normalizer.
#[cfg(test)]
pub(crate) fn logprob_true(row: &[f32], true_id: u32) -> std::result::Result<f64, &'static str> {
    let logit = f64::from(
        row.get(true_id as usize)
            .copied()
            .ok_or("the true token id is outside the logits row")?,
    );
    let (max, log_normalizer) = max_and_log_normalizer(row);
    Ok((logit - max) - log_normalizer)
}

/// The greedy argmax, ties to the lower id, NaN never ranks. An empty or all-NaN row is refused.
#[cfg_attr(
    not(test),
    allow(
        dead_code,
        reason = "the qualification scoring modules consume it in their tests"
    )
)]
pub(crate) fn argmax_low_id(row: &[f32]) -> std::result::Result<u32, String> {
    let mut best: Option<(u32, f32)> = None;
    for (id, &value) in row.iter().enumerate() {
        if value.is_nan() || value == f32::NEG_INFINITY {
            continue;
        }
        match best {
            Some((_, current)) if value <= current => {}
            _ => best = Some((id as u32, value)),
        }
    }
    best.map(|(id, _)| id)
        .ok_or_else(|| "no finite entry in the logits row".to_string())
}

/// The indices of the largest and second-largest values. Ties go to the lower index. The row must
/// hold at least two finite values.
pub(crate) fn top_two(row: &[f32]) -> (usize, usize) {
    let mut best: Option<(usize, f32)> = None;
    let mut second: Option<(usize, f32)> = None;
    for (index, &value) in row.iter().enumerate() {
        if !value.is_finite() {
            continue;
        }
        match best {
            None => best = Some((index, value)),
            Some((_, current)) if value > current => {
                second = best;
                best = Some((index, value));
            }
            Some((_, current)) if value == current => {
                if second.is_none_or(|(_, runner)| value > runner) {
                    second = Some((index, value));
                }
            }
            _ => match second {
                Some((_, runner)) if value <= runner => {}
                _ => second = Some((index, value)),
            },
        }
    }
    let (best, _) = best.expect("the caller checked for two unmasked ids");
    let (second, _) = second.expect("the caller checked for two unmasked ids");
    (best, second)
}

/// The `k` largest indices in falling order, ties to the lower index. `k` is clamped to the row
/// length. Zero returns an empty list.
pub(crate) fn top_k(row: &[f32], k: usize) -> Vec<u32> {
    let k = k.min(row.len());
    if k == 0 {
        return Vec::new();
    }
    let mut by_value = |a: &u32, b: &u32| {
        row[*b as usize]
            .total_cmp(&row[*a as usize])
            .then_with(|| a.cmp(b))
    };
    let mut order: Vec<u32> = (0..row.len() as u32).collect();
    if k < order.len() {
        order.select_nth_unstable_by(k, &mut by_value);
        order.truncate(k);
    }
    order.sort_by(by_value);
    order
}

/// One compact device row: the selected token's log-probability, full-row entropy, the
/// argmax/runner-up pair, the selected-token margin, and at most five top entries. This is the
/// device reduction's report, not a replacement for a caller that needs the complete row.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct CompactRow {
    pub(crate) selected_logprob: f64,
    pub(crate) entropy: f64,
    pub(crate) argmax: u32,
    pub(crate) runner_up: u32,
    pub(crate) margin: f64,
    pub(crate) top: Vec<TopLogprob>,
}

impl CompactRow {
    /// Turns the compact report into the same per-token record the host reduction builds. The
    /// caller has already restricted this path to `top_n <= 5` (including
    /// `include_prompt_logprobs` from a fresh `fed == 0` cursor).
    pub(crate) fn into_token_score(
        self,
        position: usize,
        token: u32,
        top_n: usize,
    ) -> Result<TokenScore> {
        if !self.selected_logprob.is_finite()
            || !self.entropy.is_finite()
            || !self.margin.is_finite()
        {
            return Err(score_error(
                "the compact row produced a non-finite summary".to_string(),
            ));
        }
        if self.argmax == self.runner_up {
            return Err(score_error(
                "the compact row produced no distinct runner-up".to_string(),
            ));
        }
        if self.top.len() < 2 {
            return Err(score_error(
                "the compact row returned fewer than two top entries".to_string(),
            ));
        }
        let top = self.top.into_iter().take(top_n.min(5)).collect::<Vec<_>>();
        if top
            .iter()
            .any(|entry| !entry.logprob.is_finite() || entry.logprob > 0.0)
        {
            return Err(score_error(
                "the compact row returned an invalid top entry".to_string(),
            ));
        }
        Ok(TokenScore {
            position,
            token,
            logprob: self.selected_logprob,
            argmax: self.argmax,
            runner_up: self.runner_up,
            margin: self.margin,
            entropy: self.entropy,
            top_logprobs: top,
            bytes: 0,
        })
    }
}

/// Scores `token` against one full logits row, narrowed to `vocab` ids.
pub(crate) fn score_row(
    position: usize,
    row: &[f32],
    vocab: usize,
    token: u32,
    top_n: usize,
) -> Result<TokenScore> {
    let visible = visible_row(row, vocab).map_err(score_error)?;
    let token_logit = *visible.get(token as usize).ok_or_else(|| {
        score_error(format!(
            "token {token} at position {position} is outside the {vocab}-id vocabulary"
        ))
    })?;
    if !token_logit.is_finite() {
        return Err(score_error(format!(
            "token {token} at position {position} is masked by negative infinity"
        )));
    }
    let (max, log_normalizer) = max_and_log_normalizer(visible);
    let (argmax, runner_up) = top_two(visible);
    let logprob = (f64::from(token_logit) - max) - log_normalizer;
    let argmax_logprob = (f64::from(visible[argmax]) - max) - log_normalizer;
    if !logprob.is_finite() || !argmax_logprob.is_finite() {
        return Err(score_error(
            "the row did not produce a finite log-probability".to_string(),
        ));
    }
    let entropy = visible
        .iter()
        .filter(|logit| logit.is_finite())
        .map(|&logit| {
            let logprob = (f64::from(logit) - max) - log_normalizer;
            -logprob.exp() * logprob
        })
        .sum();
    let unmasked = visible.iter().filter(|logit| logit.is_finite()).count();
    let top_logprobs = top_k(visible, top_n.min(unmasked))
        .into_iter()
        .map(|token| TopLogprob {
            token,
            logprob: (f64::from(visible[token as usize]) - max) - log_normalizer,
        })
        .collect();
    Ok(TokenScore {
        position,
        token,
        logprob,
        argmax: argmax as u32,
        runner_up: runner_up as u32,
        margin: argmax_logprob - logprob,
        entropy,
        top_logprobs,
        bytes: 0,
    })
}

fn score_error(message: String) -> EngError {
    EngError::BadRequest(format!("score: {message}"))
}

/// Per-thread accumulated timing of the compact scoring path. The phases are measured around the
/// device calls that produce one row. A request logs them once, so the overhead is a few clock
/// reads per row rather than a log record per row.
#[derive(Clone, Copy, Default, Debug)]
pub(crate) struct ScoreProfile {
    pub rows: u64,
    pub upload_ns: u64,
    pub launch_ns: u64,
    pub sync_ns: u64,
    pub download_ns: u64,
    pub decode_ns: u64,
}

thread_local! {
    static SCORE_PROFILE: std::cell::RefCell<ScoreProfile> =
        std::cell::RefCell::new(ScoreProfile::default());
}

/// Adds one row's phase timings to the current thread's profile.
#[cfg(feature = "native-cuda")]
pub(crate) fn add_score_profile(add: impl FnOnce(&mut ScoreProfile)) {
    SCORE_PROFILE.with(|profile| add(&mut profile.borrow_mut()));
}

/// Takes the current thread's profile, leaving it empty for the next request.
pub(crate) fn take_score_profile() -> ScoreProfile {
    SCORE_PROFILE.with(|profile| std::mem::take(&mut *profile.borrow_mut()))
}

#[cfg(test)]
#[cfg_attr(not(feature = "native-cuda"), allow(dead_code))]
pub(crate) fn float_within(a: f64, b: f64, tol: f64) -> bool {
    a.is_finite() && b.is_finite() && (a - b).abs() <= tol * a.abs().max(b.abs()).max(1.0)
}

#[cfg(test)]
#[cfg_attr(not(feature = "native-cuda"), allow(dead_code))]
pub(crate) fn assert_compact_row_close(got: &CompactRow, want: &CompactRow) {
    assert_eq!(
        got.argmax, want.argmax,
        "argmax mismatch: {got:?} vs {want:?}"
    );
    assert_eq!(
        got.runner_up, want.runner_up,
        "runner_up mismatch: {got:?} vs {want:?}"
    );
    assert!(
        float_within(got.selected_logprob, want.selected_logprob, 1e-5),
        "selected_logprob mismatch: {got:?} vs {want:?}"
    );
    assert!(
        float_within(got.entropy, want.entropy, 1e-5),
        "entropy mismatch: {got:?} vs {want:?}"
    );
    assert!(
        float_within(got.margin, want.margin, 1e-5),
        "margin mismatch: {got:?} vs {want:?}"
    );
    assert_eq!(
        got.top.len(),
        want.top.len(),
        "top length mismatch: {got:?} vs {want:?}"
    );
    for (g, w) in got.top.iter().zip(&want.top) {
        assert_eq!(g.token, w.token, "top token mismatch: {got:?} vs {want:?}");
        assert!(
            float_within(g.logprob, w.logprob, 1e-5),
            "top logprob mismatch: {g:?} vs {w:?}"
        );
    }
}

#[cfg(test)]
#[cfg_attr(not(feature = "native-cuda"), allow(dead_code))]
pub(crate) fn assert_token_scores_close(got: &[TokenScore], want: &[TokenScore]) {
    assert_eq!(got.len(), want.len(), "score count mismatch");
    for (g, w) in got.iter().zip(want) {
        assert_eq!(
            (g.position, g.token, g.argmax, g.runner_up, g.bytes),
            (w.position, w.token, w.argmax, w.runner_up, w.bytes),
            "token score metadata mismatch: {g:?} vs {w:?}"
        );
        assert!(
            float_within(g.logprob, w.logprob, 1e-5),
            "token logprob mismatch: {g:?} vs {w:?}"
        );
        assert!(
            float_within(g.margin, w.margin, 1e-5),
            "token margin mismatch: {g:?} vs {w:?}"
        );
        assert!(
            float_within(g.entropy, w.entropy, 1e-5),
            "token entropy mismatch: {g:?} vs {w:?}"
        );
        assert_eq!(
            g.top_logprobs.len(),
            w.top_logprobs.len(),
            "top_logprobs len mismatch: {g:?} vs {w:?}"
        );
        for (gt, wt) in g.top_logprobs.iter().zip(&w.top_logprobs) {
            assert_eq!(
                gt.token, wt.token,
                "top_logprob token mismatch: {g:?} vs {w:?}"
            );
            assert!(
                float_within(gt.logprob, wt.logprob, 1e-5),
                "top_logprob value mismatch: {gt:?} vs {wt:?}"
            );
        }
    }
}

/// Checks context span and input vocabulary bounds for a batched compact-scoring request
/// before advancing device state (shared by CUDA and Metal steppers).
#[cfg_attr(
    not(any(
        all(feature = "native-cuda", target_os = "linux"),
        all(feature = "native-metal", target_os = "macos"),
    )),
    allow(dead_code)
)]
pub(crate) fn check_compact_batch_bounds(
    family: &str,
    pos: usize,
    cells: usize,
    vocab: usize,
    tokens: &[u32],
) -> Result<()> {
    if tokens.is_empty() {
        return Err(EngError::BadRequest(format!(
            "{family}: a feed needs a token"
        )));
    }
    if pos.checked_add(tokens.len()).is_none_or(|end| end > cells) {
        return Err(EngError::ContextLimit(format!(
            "{family}: {} rows at position {pos} exceed the {cells} cached positions",
            tokens.len()
        )));
    }
    if let Some(&token) = tokens.iter().find(|&&t| t as usize >= vocab) {
        return Err(EngError::BadRequest(format!(
            "{family}: token {token} is outside the vocabulary of {vocab}"
        )));
    }
    Ok(())
}

/// Checks that every selected continuation token sits inside `0..sampler_vocab` before mutating
/// device KV/recurrent state.
#[cfg_attr(
    not(any(
        all(feature = "native-cuda", target_os = "linux"),
        all(feature = "native-metal", target_os = "macos"),
    )),
    allow(dead_code)
)]
pub(crate) fn check_compact_selected(selected: &[u32], sampler_vocab: usize) -> Result<()> {
    if let Some(&tok) = selected.iter().find(|&&t| t as usize >= sampler_vocab) {
        return Err(EngError::BadRequest(format!(
            "score: selected token {tok} is outside the sampler vocabulary of {sampler_vocab}"
        )));
    }
    Ok(())
}

/// Shared multi-chunk driver for `compact_rows_batch` implementations across model families
/// and backends. It checks batch invariants and selected-token bounds before mutating device state.
/// It splits `inputs`/`selected` into pieces of at most `piece` rows. It dispatches 1-row tails
/// through `single_row` and multi-row chunks through `batch_chunk`.
#[cfg_attr(
    not(any(
        all(feature = "native-cuda", target_os = "linux"),
        all(feature = "native-metal", target_os = "macos"),
    )),
    allow(dead_code)
)]
pub(crate) fn score_compact_chunks<S>(
    state: &mut S,
    inputs: &[u32],
    selected: &[u32],
    sampler_vocab: usize,
    piece: usize,
    mut single_row: impl FnMut(&mut S, u32, u32) -> Result<CompactRow>,
    mut batch_chunk: impl FnMut(&mut S, &[u32], &[u32]) -> Result<Vec<CompactRow>>,
) -> Result<Option<Vec<CompactRow>>> {
    if inputs.len() != selected.len() {
        return Err(EngError::BadRequest(format!(
            "score: input count {} does not match selected count {}",
            inputs.len(),
            selected.len()
        )));
    }
    if piece <= 1 || inputs.len() < 2 {
        return Ok(None);
    }
    check_compact_selected(selected, sampler_vocab)?;
    let mut out = Vec::with_capacity(inputs.len());
    for (in_chunk, sel_chunk) in inputs.chunks(piece).zip(selected.chunks(piece)) {
        if in_chunk.len() == 1 {
            out.push(single_row(state, in_chunk[0], sel_chunk[0])?);
        } else {
            out.extend(batch_chunk(state, in_chunk, sel_chunk)?);
        }
    }
    Ok(Some(out))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn signal_record(logprob: f64, margin: f64, entropy: f64, top1: f64) -> TokenScore {
        TokenScore {
            position: 0,
            token: 1,
            logprob,
            argmax: 1,
            runner_up: 2,
            margin,
            entropy,
            top_logprobs: vec![TopLogprob {
                token: 1,
                logprob: top1.ln(),
            }],
            bytes: 0,
        }
    }

    fn signal_output(continuation: Vec<TokenScore>) -> ScoreOutput {
        let prompt = vec![Some(signal_record(-9.0, 9.0, 9.0, 0.1))];
        ScoreOutput::from_records(1, continuation.len(), prompt, continuation).unwrap()
    }

    #[test]
    fn answer_signals_are_continuation_only_and_confidence_only_requests_verification() {
        let output = signal_output(vec![
            signal_record(-0.1, 4.0, 0.2, 0.9),
            signal_record(-0.2, 3.0, 0.3, 0.8),
        ]);
        let signals = output
            .answer_signals(MarginCalibration::IDENTITY)
            .expect("signals");
        assert_eq!(signals.tokens, 2);
        assert!((signals.mean_logprob + 0.15).abs() < 1e-12);
        assert!((signals.mean_entropy - 0.25).abs() < 1e-12);
        assert!((signals.mean_top1_mass.unwrap() - 0.85).abs() < 1e-12);
        let policy = SignalPolicy {
            min_calibrated_margin: 2.5,
            max_entropy: 0.5,
            min_mean_logprob: -0.5,
            min_top1_mass: 0.7,
        };
        assert_eq!(answer_verdict(&signals, policy), AnswerVerdict::Verify);
        // Confidence never establishes correctness: the strongest action is verification.
        assert_ne!(
            answer_verdict(&signals, policy),
            AnswerVerdict::ContinueReasoning
        );

        // A model-specific calibration can move the threshold without changing the score.
        let calibrated = output
            .answer_signals(MarginCalibration {
                scale: 0.5,
                offset: 0.0,
            })
            .expect("calibrated signals");
        assert!(
            (calibrated.mean_calibrated_margin - signals.mean_calibrated_margin / 2.0).abs()
                < 1e-12
        );
        assert_eq!(
            answer_verdict(&calibrated, policy),
            AnswerVerdict::ContinueReasoning
        );
        assert!(
            signal_output(Vec::new())
                .answer_signals(MarginCalibration::IDENTITY)
                .is_none()
        );
    }

    #[test]
    fn a_missing_top_n_report_keeps_reasoning_rather_than_assuming_confidence() {
        let mut record = signal_record(-0.1, 4.0, 0.2, 0.9);
        record.top_logprobs.clear();
        let signals = signal_output(vec![record])
            .answer_signals(MarginCalibration::IDENTITY)
            .expect("signals");
        assert!(signals.mean_top1_mass.is_none());
        let policy = SignalPolicy {
            min_calibrated_margin: 2.5,
            max_entropy: 0.5,
            min_mean_logprob: -0.5,
            min_top1_mass: 0.7,
        };
        assert_eq!(
            answer_verdict(&signals, policy),
            AnswerVerdict::ContinueReasoning
        );
    }

    #[test]
    fn a_row_scores_the_true_token_and_the_full_distribution() {
        // exps [1, e, e^2]: P(1) = e / (1 + e + e^2).
        let row = [0.0_f32, 1.0, 2.0];
        let score = score_row(3, &row, 3, 1, 2).unwrap();
        assert_eq!(score.position, 3);
        assert_eq!(score.token, 1);
        assert_eq!(score.argmax, 2);
        assert_eq!(score.runner_up, 1);
        let lse = (1.0 + 1.0_f64.exp() + 2.0_f64.exp()).ln();
        assert!((score.logprob - (1.0 - lse)).abs() < 1e-12);
        assert!((score.margin - (2.0 - 1.0)).abs() < 1e-12);
        assert_eq!(score.top_logprobs.len(), 2);
        assert_eq!(score.top_logprobs[0].token, 2);
        assert_eq!(score.top_logprobs[1].token, 1);
        // Full-row entropy, not the entropy of the two reported entries.
        let want: f64 = [0.0, 1.0, 2.0]
            .iter()
            .map(|value| {
                let lp = value - lse;
                -lp.exp() * lp
            })
            .sum();
        assert!((score.entropy - want).abs() < 1e-12);
    }

    #[test]
    fn extreme_logits_keep_the_normalizer_separate_from_the_maximum() {
        let row = [1.0e30_f32, 0.0, -1.0e30, 1.0e30, -1.0e30, 0.0, 0.0, 0.0];
        let score = score_row(0, &row, row.len(), 0, 5).expect("score");
        assert!((score.logprob + 2.0f64.ln()).abs() < 1e-12);
        assert!((score.entropy - 2.0f64.ln()).abs() < 1e-12);
        assert_eq!(score.top_logprobs[0].token, 0);
        assert_eq!(score.top_logprobs[1].token, 3);
    }

    #[test]
    fn padding_is_normalised_with_the_visible_row_only() {
        let row = [1.0_f32, 1.0, 1.0, 1.0, 1.0, 9.0];
        let score = score_row(0, &row, 5, 0, 5).unwrap();
        let lse = (5.0_f64 * 1.0_f64.exp()).ln();
        assert!((score.logprob - (1.0 - lse)).abs() < 1e-12);
        assert_eq!(score.argmax, 0);
        assert_eq!(score.runner_up, 1);
        assert_eq!(score.top_logprobs.len(), 5);
        assert!(score.top_logprobs.iter().all(|entry| entry.token < 5));
    }

    #[test]
    fn ties_break_to_the_lower_id() {
        let score = score_row(0, &[2.0, 2.0, 2.0, 1.0], 4, 2, 4).unwrap();
        assert_eq!(score.argmax, 0);
        assert_eq!(score.runner_up, 1);
        assert_eq!(score.margin, 0.0);
        let top: Vec<u32> = score.top_logprobs.iter().map(|entry| entry.token).collect();
        assert_eq!(top, [0, 1, 2, 3]);
        let split = score_row(0, &[2.0, 1.0, 2.0], 3, 0, 3).unwrap();
        assert_eq!(split.argmax, 0);
        assert_eq!(split.runner_up, 2);
    }

    #[test]
    fn malformed_rows_and_ids_are_refused() {
        assert!(score_row(0, &[1.0, f32::NAN, 0.0], 3, 0, 2).is_err());
        assert!(score_row(0, &[1.0, f32::INFINITY, 0.0], 3, 0, 2).is_err());
        assert!(score_row(0, &[1.0, 2.0], 3, 0, 2).is_err());
        assert!(score_row(0, &[1.0, 2.0, 3.0], 3, 3, 2).is_err());
        assert!(score_row(0, &[1.0], 1, 0, 2).is_err());
        assert!(score_row(0, &[1.0, f32::NEG_INFINITY, 0.0], 3, 1, 2).is_err());
        assert!(score_row(0, &[f32::NEG_INFINITY; 3], 3, 0, 2).is_err());
        assert!(score_row(0, &[1.0, f32::NEG_INFINITY, f32::NEG_INFINITY], 3, 0, 2).is_err());
    }

    #[test]
    fn negative_infinity_is_an_intentional_mask() {
        let row = [2.0_f32, f32::NEG_INFINITY, 1.0, f32::NEG_INFINITY];
        let score = score_row(0, &row, 4, 0, 4).unwrap();
        assert_eq!(score.argmax, 0);
        assert_eq!(score.runner_up, 2);
        assert_eq!(score.top_logprobs.len(), 2);
        assert_eq!(
            score
                .top_logprobs
                .iter()
                .map(|entry| entry.token)
                .collect::<Vec<_>>(),
            [0, 2]
        );
        let lse = (2.0_f64.exp() + 1.0_f64.exp()).ln();
        assert!((score.logprob - (2.0 - lse)).abs() < 1e-12);
        assert!(score.entropy.is_finite());
        assert!(
            score
                .top_logprobs
                .iter()
                .all(|entry| entry.logprob.is_finite())
        );
    }

    #[test]
    fn extreme_finite_rows_stay_finite_and_normalised() {
        let row = [f32::MAX, f32::MIN, 0.0];
        let score = score_row(0, &row, 3, 0, 3).unwrap();
        assert_eq!(score.argmax, 0);
        assert!(score.logprob.is_finite());
        assert!(score.entropy.is_finite());
        let mass: f64 = score
            .top_logprobs
            .iter()
            .map(|entry| entry.logprob.exp())
            .sum();
        assert!((mass - 1.0).abs() < 1e-12, "top-N mass {mass}");
        assert!(score.top_logprobs[1].logprob.is_finite());
    }

    #[test]
    fn a_summary_covers_the_continuation_only() {
        let row = [0.0_f32, 0.0];
        let first = score_row(0, &row, 2, 0, 1).unwrap();
        let second = score_row(1, &row, 2, 1, 1).unwrap();
        let output =
            ScoreOutput::from_records(2, 2, vec![None, Some(first.clone())], vec![first, second])
                .unwrap();
        let want_nll = 2.0 * (2.0_f64).ln();
        assert!((output.nll.unwrap() - want_nll).abs() < 1e-12);
        assert!((output.mean_logprob.unwrap() + (2.0_f64).ln()).abs() < 1e-12);
        assert!((output.perplexity.unwrap() - 2.0).abs() < 1e-12);
        assert!(output.entropy.unwrap() > 0.0);
    }

    #[test]
    fn a_nonfinite_summary_is_refused() {
        let row = [f32::MIN, 0.0, f32::MIN];
        let record = score_row(0, &row, 3, 0, 0).unwrap();
        let error = ScoreOutput::from_records(1, 1, Vec::new(), vec![record]).unwrap_err();
        assert!(format!("{error:?}").contains("perplexity"), "{error:?}");
    }

    #[test]
    fn an_empty_continuation_has_no_summary() {
        let output = ScoreOutput::from_records(3, 0, vec![None, None, None], Vec::new()).unwrap();
        assert!(output.nll.is_none());
        assert!(output.perplexity.is_none());
        assert!(output.entropy.is_none());
    }

    #[test]
    fn attaching_token_bytes_computes_bits_and_bits_per_byte() {
        let row = [0.0_f32, 0.0];
        let first = score_row(0, &row, 2, 0, 0).unwrap();
        let second = score_row(1, &row, 2, 1, 0).unwrap();
        let mut output =
            ScoreOutput::from_records(2, 2, vec![None, None], vec![first, second]).unwrap();
        assert_eq!(output.continuation_bytes, 0);
        assert!(
            output.bpb.is_none(),
            "no byte denominator before the tokenizer pass"
        );
        let bits_before = output.bits.expect("bits");
        output.attach_token_bytes(vec![3, 5]).expect("attach");
        assert_eq!(output.continuation_bytes, 8);
        assert_eq!(output.continuation[0].bytes, 3);
        assert_eq!(output.continuation[1].bytes, 5);
        assert!((output.bits.unwrap() - bits_before).abs() < 1e-12);
        let bpb = output.bpb.expect("bpb");
        assert!((bpb - bits_before / 8.0).abs() < 1e-12);
        assert!((bpb - output.nll.unwrap() / std::f64::consts::LN_2 / 8.0).abs() < 1e-12);
    }

    #[test]
    fn zero_scored_bytes_has_no_bits_per_byte() {
        let row = [0.0_f32, 0.0];
        let record = score_row(0, &row, 2, 0, 0).unwrap();
        let mut output = ScoreOutput::from_records(1, 1, vec![None], vec![record]).unwrap();
        output.attach_token_bytes(vec![0]).expect("attach");
        assert!(output.bits.is_some());
        assert!(output.bpb.is_none(), "zero bytes has no byte denominator");
    }

    #[test]
    fn a_byte_length_mismatch_is_refused() {
        let row = [0.0_f32, 0.0];
        let record = score_row(0, &row, 2, 0, 0).unwrap();
        let mut output = ScoreOutput::from_records(1, 1, vec![None], vec![record]).unwrap();
        assert!(output.attach_token_bytes(vec![1, 2]).is_err());
        assert_eq!(output.continuation_bytes, 0);
    }

    #[test]
    fn a_heterogeneous_device_set_does_not_advertise_scoring() {
        assert!(!DeviceSetScoring::new(false).supports_score());
        assert!(DeviceSetScoring::new(true).supports_score());
    }

    #[test]
    fn a_heterogeneous_device_set_refuses_the_score_as_a_named_bad_request() {
        let error = DeviceSetScoring::new(false).check().unwrap_err();
        assert!(
            matches!(&error, EngError::BadRequest(message) if message.contains("heterogeneous card set")),
            "{error:?}"
        );
    }

    #[test]
    fn a_homogeneous_device_set_passes_the_score_gate() {
        assert_eq!(DeviceSetScoring::new(true).check(), Ok(()));
    }
}
