//! Model-agnostic lazy trigger/bound grammar controller for constrained generation spans.
//!
//! During unconstrained prose or reasoning (`GrammarPhase::Unconstrained`), the controller does
//! zero bitmask work. The controller only advances a KMP prefix-function matcher over the
//! emitted token IDs. Once a configured trigger sequence matches (or a bound token locks forced
//! completion of the remaining trigger tokens), the controller activates a `ConstraintMatcher`.
//! The controller then produces GPU-ready packed `u32` logit bitmasks (`ceil(vocab / 32)` words,
//! bit = 1 for allowed, 0 for disallowed).
//!
//! After the end-of-sequence token is emitted, all tokens except EOS are masked. Speculative
//! verification can push checkpoints up to `max_drafts + 2` and roll back across partial draft
//! rejections. Any matcher failure transitions only that request's controller to
//! `GrammarPhase::Failed(reason)` without panicking.

use super::ToolSpec;
use super::encode::{Utf8Step, VocabPieces};
use super::protocol::{CallGrammar, ChatProtocol, ReasoningFraming};
use super::toolcall::{Start, ToolSchemas};
use serde_json::{Map, Value};
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet, VecDeque};
use std::fmt;
use std::hash::{Hash, Hasher};
use std::sync::Arc;

mod harmony;

/// Error returned by a [`ConstraintMatcher`] or controller invariant check.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ConstraintError(pub String);

impl fmt::Display for ConstraintError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for ConstraintError {}

/// Current phase of a [`LazyGrammarController`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum GrammarPhase {
    /// Free generation: no logit bitmask is produced and the matcher is not invoked.
    Unconstrained,
    /// A bound token locked the trigger transition. Force `trigger_tokens[next_idx..]` one by one.
    ForcingTrigger { next_idx: usize },
    /// Inside a constrained span: the `ConstraintMatcher` supplies the allowed-token bitmask.
    Constrained,
    /// EOS has been observed (or a single-span constraint finished with no re-entry): only EOS is allowed.
    Finished,
    /// Per-request isolated failure: the matcher or transition reported an error.
    Failed(String),
}

impl GrammarPhase {
    /// One stable token per phase: `Debug` output is a log convenience, not a contract.
    pub fn name(&self) -> String {
        match self {
            Self::Unconstrained => "unconstrained".to_string(),
            Self::ForcingTrigger { next_idx } => format!("forcing_trigger:{next_idx}"),
            Self::Constrained => "constrained".to_string(),
            Self::Finished => "finished".to_string(),
            Self::Failed(reason) => format!("failed:{reason}"),
        }
    }
}

/// GPU-ready packed logit bitmask (`ceil(vocab / 32)` `u32` words).
///
/// Bit `i % 32` of `words[i / 32]` is `1` for an allowed token `i` and `0` for a disallowed
/// token. Padding bits beyond `vocab` in the final word are always kept clear (`0`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LogitBitmask {
    pub words: Vec<u32>,
    pub vocab: usize,
}

impl LogitBitmask {
    /// Number of `u32` words needed to cover `vocab` tokens.
    #[inline]
    pub const fn word_count(vocab: usize) -> usize {
        vocab.div_ceil(32)
    }

    /// Creates a bitmask where every token in `0..vocab` is disallowed.
    pub fn empty(vocab: usize) -> Self {
        Self {
            words: vec![0; Self::word_count(vocab)],
            vocab,
        }
    }

    /// Creates a bitmask where every token in `0..vocab` is allowed.
    pub fn all_allowed(vocab: usize) -> Self {
        let mut words = vec![u32::MAX; Self::word_count(vocab)];
        let tail = vocab % 32;
        if tail != 0
            && let Some(last) = words.last_mut()
        {
            *last = (1u32 << tail) - 1;
        }
        Self { words, vocab }
    }

    /// Creates a bitmask that allows only `token_id` (for a token within
    /// `0..vocab`).
    pub fn single(vocab: usize, token_id: u32) -> Self {
        let mut mask = Self::empty(vocab);
        mask.set(token_id, true);
        mask
    }

    /// Clears all bits without reallocating.
    pub fn clear(&mut self) {
        self.words.fill(0);
    }

    /// Sets whether `token_id` is allowed. Out-of-range IDs are ignored.
    #[inline]
    pub fn set(&mut self, token_id: u32, allowed: bool) {
        let idx = token_id as usize;
        if idx >= self.vocab {
            return;
        }
        let word = idx / 32;
        let bit = 1u32 << (idx % 32);
        if allowed {
            self.words[word] |= bit;
        } else {
            self.words[word] &= !bit;
        }
    }

    /// Returns whether `token_id` is allowed (`false` for out-of-range IDs).
    #[inline]
    pub fn is_allowed(&self, token_id: u32) -> bool {
        let idx = token_id as usize;
        if idx >= self.vocab {
            return false;
        }
        let word = idx / 32;
        let bit = 1u32 << (idx % 32);
        (self.words[word] & bit) != 0
    }

    /// Counts how many tokens in `0..vocab` are currently allowed.
    pub fn allowed_count(&self) -> usize {
        self.words.iter().map(|w| w.count_ones() as usize).sum()
    }

    /// Reports whether any token in `0..limit.min(self.vocab)` is allowed.
    pub fn has_any_allowed_in(&self, limit: usize) -> bool {
        let capped = limit.min(self.vocab);
        let full_words = capped / 32;
        if self.words.iter().take(full_words).any(|&w| w != 0) {
            return true;
        }
        let rem = capped % 32;
        if rem > 0 {
            let tail_mask = (1u32 << rem) - 1;
            return self
                .words
                .get(full_words)
                .is_some_and(|&w| (w & tail_mask) != 0);
        }
        false
    }

    /// Reports whether no token in `0..self.vocab` is allowed.
    pub fn is_empty(&self) -> bool {
        !self.has_any_allowed_in(self.vocab)
    }

    /// Borrows the packed `u32` words for upload or inspection.
    #[inline]
    pub fn as_words(&self) -> &[u32] {
        &self.words
    }

    /// Applies the bitmask in-place to a logit slice, writing `f32::NEG_INFINITY` to every
    /// disallowed slot within `0..logits.len().min(self.vocab)`.
    pub fn apply_to_logits(&self, logits: &mut [f32]) {
        let limit = logits.len().min(self.vocab);
        let full_words = limit / 32;
        for (w_idx, &word) in self.words.iter().take(full_words).enumerate() {
            if word == u32::MAX {
                continue;
            }
            let base = w_idx * 32;
            if word == 0 {
                logits[base..base + 32].fill(f32::NEG_INFINITY);
                continue;
            }
            let mut inv = !word;
            while inv != 0 {
                let bit = inv.trailing_zeros() as usize;
                logits[base + bit] = f32::NEG_INFINITY;
                inv &= inv - 1;
            }
        }
        let rem = limit % 32;
        if rem > 0 {
            let base = full_words * 32;
            let word = self.words[full_words];
            for offset in 0..rem {
                if (word & (1u32 << offset)) == 0 {
                    logits[base + offset] = f32::NEG_INFINITY;
                }
            }
        }
    }

    /// ORs packed words from `src` into `self`, masking padding bits beyond `self.vocab`.
    pub(crate) fn or_words(&mut self, src: &[u32]) {
        let n = self.words.len().min(src.len());
        for (dst, &word) in self.words[..n].iter_mut().zip(&src[..n]) {
            *dst |= word;
        }
        let tail = self.vocab % 32;
        if tail != 0
            && let Some(last) = self.words.last_mut()
        {
            *last &= (1u32 << tail) - 1;
        }
    }
}

/// Host-side grammar or constraint engine invoked only while the controller is in
/// [`GrammarPhase::Constrained`].
pub trait ConstraintMatcher: Send {
    /// Writes the currently allowed token set into `mask` (already cleared and sized to `vocab`).
    fn fill_bitmask(&mut self, mask: &mut LogitBitmask) -> Result<(), ConstraintError>;

    /// Advances the constraint state by `token_id`.
    ///
    /// Returns `Ok(true)` for a constrained span that has cleanly terminated, or `Ok(false)` to
    /// stay in [`GrammarPhase::Constrained`].
    fn accept_token(&mut self, token_id: u32) -> Result<bool, ConstraintError>;

    /// Pushes a state snapshot for speculative verification rollback.
    fn checkpoint(&mut self) -> Result<(), ConstraintError>;

    /// Rolls back `depth` pushed checkpoints. `depth == 0` is a no-op. `depth == 1` restores the
    /// most recent checkpoint and pops it.
    fn rollback(&mut self, depth: usize) -> Result<(), ConstraintError>;

    /// Resets the matcher to its initial state for a subsequent constrained span.
    fn reset(&mut self);
}

impl ConstraintMatcher for Box<dyn ConstraintMatcher> {
    fn fill_bitmask(&mut self, mask: &mut LogitBitmask) -> Result<(), ConstraintError> {
        (**self).fill_bitmask(mask)
    }

    fn accept_token(&mut self, token_id: u32) -> Result<bool, ConstraintError> {
        (**self).accept_token(token_id)
    }

    fn checkpoint(&mut self) -> Result<(), ConstraintError> {
        (**self).checkpoint()
    }

    fn rollback(&mut self, depth: usize) -> Result<(), ConstraintError> {
        (**self).rollback(depth)
    }

    fn reset(&mut self) {
        (**self).reset();
    }
}

/// Configuration for [`LazyGrammarController`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LazyGrammarConfig {
    /// Vocabulary size for bitmask packing.
    pub vocab: usize,
    /// End-of-sequence token ID. Once emitted, only this token remains allowed.
    pub eos_token_id: u32,
    /// Token sequence that triggers entry into [`GrammarPhase::Constrained`].
    /// An empty sequence with no `bound_token_id` starts directly in [`GrammarPhase::Constrained`].
    pub trigger_tokens: Vec<u32>,
    /// Optional trigger-start token that locks the transition immediately and forces any remaining
    /// `trigger_tokens` one by one before entering [`GrammarPhase::Constrained`].
    pub bound_token_id: Option<u32>,
    /// This field is the maximum number of speculative draft tokens per verification round.
    /// Checkpoint stack capacity is `max_drafts + 2`.
    pub max_drafts: usize,
    /// For a true value (default for trigger-driven spans), completing a constrained span
    /// returns to [`GrammarPhase::Unconstrained`] so another trigger can activate later in
    /// the reply. For a false value, completing a constrained span transitions to
    /// [`GrammarPhase::Finished`].
    pub reenter_after_span: bool,
}

impl LazyGrammarConfig {
    /// Creates a trigger-driven configuration with sensible defaults (`max_drafts = 16`,
    /// `reenter_after_span = true` for a triggered configuration or `false` for an
    /// always-constrained one).
    pub fn new(vocab: usize, eos_token_id: u32, trigger_tokens: Vec<u32>) -> Self {
        let reenter_after_span = !trigger_tokens.is_empty();
        Self {
            vocab,
            eos_token_id,
            trigger_tokens,
            bound_token_id: None,
            max_drafts: 16,
            reenter_after_span,
        }
    }

    pub fn with_bound_token(mut self, bound_token_id: u32) -> Self {
        self.bound_token_id = Some(bound_token_id);
        self.reenter_after_span = true;
        self
    }

    pub fn with_max_drafts(mut self, max_drafts: usize) -> Self {
        self.max_drafts = max_drafts;
        self
    }

    pub fn with_reenter(mut self, reenter: bool) -> Self {
        self.reenter_after_span = reenter;
        self
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct ControllerSnapshot {
    phase: GrammarPhase,
    kmp_state: usize,
}

/// Computes the Knuth-Morris-Pratt longest-prefix-suffix (`lps`) table for `pattern`.
fn build_kmp_lps(pattern: &[u32]) -> Vec<usize> {
    let mut lps = vec![0usize; pattern.len()];
    let mut len = 0usize;
    let mut i = 1usize;
    while i < pattern.len() {
        if pattern[i] == pattern[len] {
            len += 1;
            lps[i] = len;
            i += 1;
        } else if len > 0 {
            len = lps[len - 1];
        } else {
            lps[i] = 0;
            i += 1;
        }
    }
    lps
}

/// Per-request lazy trigger/bound grammar controller.
pub struct LazyGrammarController<M: ConstraintMatcher = Box<dyn ConstraintMatcher>> {
    vocab: usize,
    eos_token_id: u32,
    trigger_tokens: Vec<u32>,
    lps: Vec<usize>,
    bound_token_id: Option<u32>,
    reenter_after_span: bool,
    max_checkpoints: usize,
    phase: GrammarPhase,
    kmp_state: usize,
    checkpoints: Vec<ControllerSnapshot>,
    matcher: M,
}

impl<M: ConstraintMatcher> LazyGrammarController<M> {
    /// Builds a new controller. Starts in [`GrammarPhase::Constrained`] with both
    /// `trigger_tokens` and `bound_token_id` empty. Otherwise it starts in
    /// [`GrammarPhase::Unconstrained`].
    pub fn new(config: LazyGrammarConfig, matcher: M) -> Self {
        let initial_phase = if config.trigger_tokens.is_empty() && config.bound_token_id.is_none() {
            GrammarPhase::Constrained
        } else {
            GrammarPhase::Unconstrained
        };
        let lps = build_kmp_lps(&config.trigger_tokens);
        let max_checkpoints = config.max_drafts.saturating_add(2);
        Self {
            vocab: config.vocab,
            eos_token_id: config.eos_token_id,
            trigger_tokens: config.trigger_tokens,
            lps,
            bound_token_id: config.bound_token_id,
            reenter_after_span: config.reenter_after_span,
            max_checkpoints,
            phase: initial_phase,
            kmp_state: 0,
            checkpoints: Vec::with_capacity(max_checkpoints),
            matcher,
        }
    }

    /// Type-erases the underlying matcher so the controller can be stored without a concrete
    /// matcher type parameter.
    pub fn into_boxed(self) -> LazyGrammarController<Box<dyn ConstraintMatcher>>
    where
        M: 'static,
    {
        LazyGrammarController {
            vocab: self.vocab,
            eos_token_id: self.eos_token_id,
            trigger_tokens: self.trigger_tokens,
            lps: self.lps,
            bound_token_id: self.bound_token_id,
            reenter_after_span: self.reenter_after_span,
            max_checkpoints: self.max_checkpoints,
            phase: self.phase,
            kmp_state: self.kmp_state,
            checkpoints: self.checkpoints,
            matcher: Box::new(self.matcher),
        }
    }

    /// Current controller phase.
    pub fn phase(&self) -> &GrammarPhase {
        &self.phase
    }

    /// Returns the configured end-of-sequence token ID.
    pub fn eos_token_id(&self) -> u32 {
        self.eos_token_id
    }

    /// Returns the digest that names this controller: the active grammar, its phase and its
    /// position in the trigger match. For the active grammar, the digest covers its vocabulary
    /// size, trigger tokens, bound token, re-entry rule and checkpoint budget. The matcher itself
    /// is not named here, because a `ConstraintMatcher` has no identity to hash. This is an
    /// identity for comparing two controllers, not a serialized form: the controller's own
    /// snapshots keep the restorable state.
    pub fn state_digest(&self) -> String {
        crate::family::execution_identity::digest_of(
            "fifi-grammar-v1",
            &(
                self.vocab,
                &self.trigger_tokens,
                self.bound_token_id,
                self.reenter_after_span,
                self.max_checkpoints,
                self.phase.name(),
                self.kmp_state,
            ),
        )
    }

    /// Whether the next decode step requires logit masking (i.e. not in
    /// [`GrammarPhase::Unconstrained`]).
    pub fn is_constraining(&self) -> bool {
        !matches!(self.phase, GrammarPhase::Unconstrained)
    }

    /// Current KMP prefix-match length (0 while outside or at start of trigger matching).
    pub fn kmp_state(&self) -> usize {
        self.kmp_state
    }

    /// Number of active checkpoints on the stack of speculative verification.
    pub fn checkpoint_depth(&self) -> usize {
        self.checkpoints.len()
    }

    /// Maximum checkpoints allowed on the stack of speculative verification (`max_drafts + 2`).
    pub fn max_checkpoints(&self) -> usize {
        self.max_checkpoints
    }

    /// Borrows the underlying matcher (useful for telemetry or test assertions).
    pub fn matcher(&self) -> &M {
        &self.matcher
    }

    /// Produces the logit bitmask for the next decode step, or `Ok(None)` in the
    /// unconstrained phase.
    ///
    /// Fast path: in [`GrammarPhase::Unconstrained`], returns `Ok(None)` immediately without
    /// allocating a bitmask or calling the underlying [`ConstraintMatcher`].
    pub fn next_bitmask(&mut self) -> Result<Option<LogitBitmask>, ConstraintError> {
        match &self.phase {
            GrammarPhase::Unconstrained => Ok(None),
            GrammarPhase::ForcingTrigger { next_idx } => {
                let Some(&token_id) = self.trigger_tokens.get(*next_idx) else {
                    let err = ConstraintError(format!(
                        "forcing trigger index {next_idx} out of bounds for length {}",
                        self.trigger_tokens.len()
                    ));
                    self.phase = GrammarPhase::Failed(err.0.clone());
                    return Err(err);
                };
                Ok(Some(LogitBitmask::single(self.vocab, token_id)))
            }
            GrammarPhase::Constrained => {
                let mut mask = LogitBitmask::empty(self.vocab);
                if let Err(err) = self.matcher.fill_bitmask(&mut mask) {
                    self.phase = GrammarPhase::Failed(err.0.clone());
                    return Err(err);
                }
                Ok(Some(mask))
            }
            GrammarPhase::Finished => Ok(Some(LogitBitmask::single(self.vocab, self.eos_token_id))),
            GrammarPhase::Failed(reason) => Err(ConstraintError(reason.clone())),
        }
    }

    /// Advances the controller by one emitted (or speculatively verified) token.
    pub fn accept_token(&mut self, token_id: u32) -> Result<(), ConstraintError> {
        if let GrammarPhase::Failed(reason) = &self.phase {
            return Err(ConstraintError(reason.clone()));
        }
        if token_id == self.eos_token_id {
            self.phase = GrammarPhase::Finished;
            self.kmp_state = 0;
            return Ok(());
        }
        match self.phase {
            GrammarPhase::Unconstrained => {
                if self.bound_token_id == Some(token_id) {
                    let next_idx = if self.trigger_tokens.first().copied() == Some(token_id) {
                        1
                    } else {
                        0
                    };
                    self.kmp_state = 0;
                    if next_idx >= self.trigger_tokens.len() {
                        self.matcher.reset();
                        self.phase = GrammarPhase::Constrained;
                    } else {
                        self.phase = GrammarPhase::ForcingTrigger { next_idx };
                    }
                    return Ok(());
                }
                if !self.trigger_tokens.is_empty() {
                    let next_state = self.advance_kmp(token_id);
                    if next_state == self.trigger_tokens.len() {
                        self.kmp_state = 0;
                        self.matcher.reset();
                        self.phase = GrammarPhase::Constrained;
                    } else {
                        self.kmp_state = next_state;
                    }
                }
                Ok(())
            }
            GrammarPhase::ForcingTrigger { next_idx } => {
                let Some(&expected) = self.trigger_tokens.get(next_idx) else {
                    let err = ConstraintError(format!(
                        "forcing trigger index {next_idx} out of bounds for length {}",
                        self.trigger_tokens.len()
                    ));
                    self.phase = GrammarPhase::Failed(err.0.clone());
                    return Err(err);
                };
                if token_id != expected {
                    let err = ConstraintError(format!(
                        "expected forced trigger token {expected} at index {next_idx}, got {token_id}"
                    ));
                    self.phase = GrammarPhase::Failed(err.0.clone());
                    return Err(err);
                }
                let next = next_idx + 1;
                if next >= self.trigger_tokens.len() {
                    self.matcher.reset();
                    self.phase = GrammarPhase::Constrained;
                } else {
                    self.phase = GrammarPhase::ForcingTrigger { next_idx: next };
                }
                Ok(())
            }
            GrammarPhase::Constrained => match self.matcher.accept_token(token_id) {
                Ok(true) => {
                    self.kmp_state = 0;
                    if self.reenter_after_span {
                        self.matcher.reset();
                        self.phase = GrammarPhase::Unconstrained;
                    } else {
                        self.phase = GrammarPhase::Finished;
                    }
                    Ok(())
                }
                Ok(false) => Ok(()),
                Err(err) => {
                    self.phase = GrammarPhase::Failed(err.0.clone());
                    Err(err)
                }
            },
            GrammarPhase::Finished => {
                // Any non-EOS token after EOS violates the post-EOS mask.
                let err = ConstraintError(format!(
                    "expected EOS token {} after finish, got {token_id}",
                    self.eos_token_id
                ));
                self.phase = GrammarPhase::Failed(err.0.clone());
                Err(err)
            }
            GrammarPhase::Failed(ref reason) => Err(ConstraintError(reason.clone())),
        }
    }

    /// Pushes a rollback checkpoint onto the stack of speculative verification (capacity `max_drafts + 2`).
    pub fn checkpoint(&mut self) -> Result<(), ConstraintError> {
        if let GrammarPhase::Failed(reason) = &self.phase {
            return Err(ConstraintError(reason.clone()));
        }
        if self.checkpoints.len() >= self.max_checkpoints {
            let err = ConstraintError(format!(
                "speculative checkpoint stack exceeded capacity {}",
                self.max_checkpoints
            ));
            self.phase = GrammarPhase::Failed(err.0.clone());
            return Err(err);
        }
        if let Err(err) = self.matcher.checkpoint() {
            self.phase = GrammarPhase::Failed(err.0.clone());
            return Err(err);
        }
        self.checkpoints.push(ControllerSnapshot {
            phase: self.phase.clone(),
            kmp_state: self.kmp_state,
        });
        Ok(())
    }

    /// Rolls back `depth` checkpoints. `depth == 0` is a no-op. `depth == 1` restores the most
    /// recent checkpoint. Rolling back past a speculative failure restores the saved healthy state.
    pub fn rollback(&mut self, depth: usize) -> Result<(), ConstraintError> {
        if depth == 0 {
            return Ok(());
        }
        if depth > self.checkpoints.len() {
            let err = ConstraintError(format!(
                "cannot rollback depth {depth}: only {} checkpoint(s) on stack",
                self.checkpoints.len()
            ));
            self.phase = GrammarPhase::Failed(err.0.clone());
            return Err(err);
        }
        let target_index = self.checkpoints.len() - depth;
        let snapshot = self.checkpoints[target_index].clone();
        self.checkpoints.truncate(target_index);
        if let Err(err) = self.matcher.rollback(depth) {
            self.phase = GrammarPhase::Failed(err.0.clone());
            return Err(err);
        }
        self.phase = snapshot.phase;
        self.kmp_state = snapshot.kmp_state;
        Ok(())
    }

    /// Discards saved checkpoints while keeping the current accepted state (e.g. after a
    /// speculative verification round commits).
    pub fn clear_checkpoints(&mut self) {
        self.checkpoints.clear();
    }

    fn advance_kmp(&self, token_id: u32) -> usize {
        let mut j = self.kmp_state;
        while j > 0 && self.trigger_tokens[j] != token_id {
            j = self.lps[j - 1];
        }
        if self.trigger_tokens[j] == token_id {
            j += 1;
        }
        j
    }
}

/// Built-in [`ConstraintMatcher`] allowing a fixed set of tokens until a close token or token cap.
#[derive(Clone, Debug)]
pub struct AllowedTokenSet {
    allowed: Vec<u32>,
    close_tokens: Vec<u32>,
    max_tokens: Option<usize>,
    accepted: usize,
    checkpoints: Vec<usize>,
}

impl AllowedTokenSet {
    pub fn new(allowed: Vec<u32>, close_tokens: Vec<u32>) -> Self {
        Self {
            allowed,
            close_tokens,
            max_tokens: None,
            accepted: 0,
            checkpoints: Vec::new(),
        }
    }

    pub fn with_max_tokens(mut self, max_tokens: usize) -> Self {
        self.max_tokens = Some(max_tokens);
        self
    }

    fn is_member(&self, token_id: u32) -> bool {
        self.allowed.contains(&token_id) || self.close_tokens.contains(&token_id)
    }
}

impl ConstraintMatcher for AllowedTokenSet {
    fn fill_bitmask(&mut self, mask: &mut LogitBitmask) -> Result<(), ConstraintError> {
        mask.clear();
        for &tok in &self.allowed {
            mask.set(tok, true);
        }
        for &tok in &self.close_tokens {
            mask.set(tok, true);
        }
        Ok(())
    }

    fn accept_token(&mut self, token_id: u32) -> Result<bool, ConstraintError> {
        if !self.is_member(token_id) {
            return Err(ConstraintError(format!(
                "token {token_id} is not in the allowed token set"
            )));
        }
        self.accepted += 1;
        let hit_close = self.close_tokens.contains(&token_id);
        let hit_limit = self.max_tokens.is_some_and(|cap| self.accepted >= cap);
        Ok(hit_close || hit_limit)
    }

    fn checkpoint(&mut self) -> Result<(), ConstraintError> {
        self.checkpoints.push(self.accepted);
        Ok(())
    }

    fn rollback(&mut self, depth: usize) -> Result<(), ConstraintError> {
        if depth == 0 {
            return Ok(());
        }
        if depth > self.checkpoints.len() {
            return Err(ConstraintError(format!(
                "AllowedTokenSet rollback depth {depth} exceeds stack {}",
                self.checkpoints.len()
            )));
        }
        let target = self.checkpoints.len() - depth;
        self.accepted = self.checkpoints[target];
        self.checkpoints.truncate(target);
        Ok(())
    }

    fn reset(&mut self) {
        self.accepted = 0;
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
struct JsonEnvelopeState {
    started: bool,
    complete: bool,
    in_string: bool,
    escape_next: bool,
    stack: Vec<u8>,
}

impl JsonEnvelopeState {
    /// Tries to advance the JSON envelope state across the bytes of one token piece. Returns
    /// `Some(next_state)` for a valid piece, or `None` for a piece that breaks envelope
    /// validity.
    fn step_bytes(&self, bytes: &[u8]) -> Option<Self> {
        let mut next = self.clone();
        for &b in bytes {
            if !next.step_byte(b) {
                return None;
            }
        }
        Some(next)
    }

    fn step_byte(&mut self, b: u8) -> bool {
        if self.complete {
            // No trailing bytes allowed after the top-level JSON envelope closes.
            return false;
        }
        if !self.started {
            return self.step_before_start(b);
        }
        if self.in_string {
            return self.step_in_string(b);
        }
        self.step_structural(b)
    }

    fn step_before_start(&mut self, b: u8) -> bool {
        if b.is_ascii_whitespace() {
            return true;
        }
        match b {
            b'{' => {
                self.started = true;
                self.stack.push(b'}');
                true
            }
            b'[' => {
                self.started = true;
                self.stack.push(b']');
                true
            }
            _ => false,
        }
    }

    fn step_in_string(&mut self, b: u8) -> bool {
        if self.escape_next {
            self.escape_next = false;
        } else if b == b'\\' {
            self.escape_next = true;
        } else if b == b'"' {
            self.in_string = false;
        } else if b < 0x20 {
            // Unescaped control characters are invalid in JSON strings.
            return false;
        }
        true
    }

    fn step_structural(&mut self, b: u8) -> bool {
        match b {
            b'"' => self.in_string = true,
            b'{' => self.stack.push(b'}'),
            b'[' => self.stack.push(b']'),
            b'}' | b']' => {
                if self.stack.pop() != Some(b) {
                    return false;
                }
                if self.stack.is_empty() {
                    self.complete = true;
                }
            }
            _ => {}
        }
        true
    }
}

/// Built-in [`ConstraintMatcher`] enforcing a balanced top-level JSON object or array envelope
/// (`{...}` or `[...]`) over a table of token byte pieces.
#[derive(Clone, Debug)]
pub struct JsonEnvelopeMatcher {
    token_pieces: Vec<Vec<u8>>,
    state: JsonEnvelopeState,
    checkpoints: Vec<JsonEnvelopeState>,
}

impl JsonEnvelopeMatcher {
    /// Constructs a matcher from a vocabulary table mapping token ID `i` to its UTF-8 bytes.
    pub fn from_pieces<S: AsRef<[u8]>>(pieces: &[S]) -> Self {
        Self {
            token_pieces: pieces.iter().map(|s| s.as_ref().to_vec()).collect(),
            state: JsonEnvelopeState::default(),
            checkpoints: Vec::new(),
        }
    }

    /// Whether the top-level JSON envelope has closed cleanly.
    pub fn is_complete(&self) -> bool {
        self.state.complete
    }
}

impl ConstraintMatcher for JsonEnvelopeMatcher {
    fn fill_bitmask(&mut self, mask: &mut LogitBitmask) -> Result<(), ConstraintError> {
        mask.clear();
        for (idx, piece) in self.token_pieces.iter().enumerate() {
            if idx >= mask.vocab {
                break;
            }
            if piece.is_empty() {
                continue;
            }
            if self.state.step_bytes(piece).is_some() {
                mask.set(idx as u32, true);
            }
        }
        Ok(())
    }

    fn accept_token(&mut self, token_id: u32) -> Result<bool, ConstraintError> {
        let Some(piece) = self.token_pieces.get(token_id as usize) else {
            return Err(ConstraintError(format!(
                "token {token_id} out of vocabulary range {}",
                self.token_pieces.len()
            )));
        };
        let Some(next) = self.state.step_bytes(piece) else {
            return Err(ConstraintError(format!(
                "token {token_id} violates JSON envelope constraints"
            )));
        };
        self.state = next;
        Ok(self.state.complete)
    }

    fn checkpoint(&mut self) -> Result<(), ConstraintError> {
        self.checkpoints.push(self.state.clone());
        Ok(())
    }

    fn rollback(&mut self, depth: usize) -> Result<(), ConstraintError> {
        if depth == 0 {
            return Ok(());
        }
        if depth > self.checkpoints.len() {
            return Err(ConstraintError(format!(
                "JsonEnvelopeMatcher rollback depth {depth} exceeds stack {}",
                self.checkpoints.len()
            )));
        }
        let target = self.checkpoints.len() - depth;
        self.state = self.checkpoints[target].clone();
        self.checkpoints.truncate(target);
        Ok(())
    }

    fn reset(&mut self) {
        self.state = JsonEnvelopeState::default();
    }
}

/// Server-level constrained generation target compiled into a [`LazyGrammarController`].
#[derive(Clone, Debug, PartialEq)]
pub enum OutputConstraintKind {
    JsonObject,
    JsonSchema { name: Option<String>, schema: Value },
    ToolChoiceRequired { tools: Vec<ToolSpec> },
    ToolChoiceNamed { name: String, tools: Vec<ToolSpec> },
}

/// Optional leading reasoning configuration permitted before the constrained output body.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct ReasoningPreamble {
    pub start_in_reasoning: bool,
    pub allow_optional_open: bool,
    pub open_marker: Vec<u8>,
    pub close_marker: Vec<u8>,
}

impl ReasoningPreamble {
    pub fn from_protocol(protocol: ChatProtocol, start: Start, thinking_enabled: bool) -> Self {
        match protocol.framing {
            ReasoningFraming::Delimited { open, close, .. } => Self {
                start_in_reasoning: start == Start::Reasoning,
                allow_optional_open: start == Start::Content
                    && thinking_enabled
                    && !open.is_empty(),
                open_marker: open.as_bytes().to_vec(),
                close_marker: close.as_bytes().to_vec(),
            },
            ReasoningFraming::SectionTagged {
                thinking, content, ..
            } => Self {
                start_in_reasoning: false,
                allow_optional_open: start == Start::Content
                    && thinking_enabled
                    && !thinking.is_empty()
                    && !content.is_empty(),
                open_marker: thinking.as_bytes().to_vec(),
                close_marker: content.as_bytes().to_vec(),
            },
            ReasoningFraming::RecipientTagged {
                thinking, content, ..
            } => Self {
                start_in_reasoning: false,
                allow_optional_open: false,
                open_marker: thinking.as_bytes().to_vec(),
                close_marker: content.as_bytes().to_vec(),
            },
        }
    }
}

/// Eagerly checks an [`OutputConstraintKind`] schema and tool specification at HTTP request parse time.
pub fn validate_output_constraint(kind: &OutputConstraintKind) -> Result<(), ConstraintError> {
    match kind {
        OutputConstraintKind::JsonObject => Ok(()),
        OutputConstraintKind::JsonSchema { schema, .. } => {
            let _ = SchemaProgram::compile(schema)?;
            Ok(())
        }
        OutputConstraintKind::ToolChoiceRequired { tools } => validate_tool_specs(tools, None),
        OutputConstraintKind::ToolChoiceNamed { name, tools } => {
            validate_tool_specs(tools, Some(name.as_str()))
        }
    }
}

fn validate_tool_specs(tools: &[ToolSpec], named: Option<&str>) -> Result<(), ConstraintError> {
    if tools.is_empty() {
        return Err(ConstraintError(
            "tool_choice requires at least one tool definition".to_string(),
        ));
    }
    let mut found_named = named.is_none();
    let mut any_valid = false;
    for tool in tools {
        let def = tool.0.get("function").unwrap_or(&tool.0);
        let Some(name) = def.get("name").and_then(Value::as_str) else {
            continue;
        };
        if let Some(target) = named {
            if name != target {
                continue;
            }
            found_named = true;
        }
        any_valid = true;
        let params_val = def
            .get("parameters")
            .or_else(|| def.get("input_schema"))
            .cloned()
            .unwrap_or_else(|| serde_json::json!({"type": "object"}));
        let prog = SchemaProgram::compile(&params_val)?;
        match prog.node(prog.root_node()) {
            SchemaNode::Object { .. } | SchemaNode::Any => {}
            _ => {
                return Err(ConstraintError(format!(
                    "tool `{name}` parameters schema must describe an object"
                )));
            }
        }
    }
    if !found_named {
        return Err(ConstraintError(format!(
            "tool_choice references unknown tool `{}`",
            named.unwrap_or("")
        )));
    }
    if !any_valid {
        return Err(ConstraintError(
            "tools must define at least one valid function".to_string(),
        ));
    }
    Ok(())
}

/// Compiles a server output constraint into a ready [`LazyGrammarController`].
pub fn compile_output_constraint(
    kind: &OutputConstraintKind,
    protocol: ChatProtocol,
    start: Start,
    thinking_enabled: bool,
    tokenizer: &super::Tokenizer,
    eos_tokens: &[u32],
) -> Result<LazyGrammarController, ConstraintError> {
    let vocab = tokenizer.vocab_size() as usize;
    let eos_token_id = eos_tokens.first().copied().ok_or_else(|| {
        ConstraintError("tokenizer has no EOS token ID for constrained decoding".to_string())
    })?;
    if !protocol.supports_output_constraints() {
        return Err(ConstraintError(
            "constrained decoding is not qualified for this model protocol".to_string(),
        ));
    }
    let pieces = tokenizer.vocab_pieces();
    let eos_set: HashSet<u32> = eos_tokens.iter().copied().collect();
    if matches!(protocol.framing, ReasoningFraming::RecipientTagged { .. }) {
        let matcher = harmony::compile(kind, protocol, pieces, eos_set)?;
        let config = LazyGrammarConfig::new(vocab, eos_token_id, Vec::new()).with_reenter(false);
        return Ok(LazyGrammarController::new(config, matcher));
    }
    let preamble = ReasoningPreamble::from_protocol(protocol, start, thinking_enabled);

    let matcher: Box<dyn ConstraintMatcher> = match kind {
        OutputConstraintKind::JsonObject => {
            let schema = serde_json::json!({ "type": "object" });
            Box::new(JsonSchemaMatcher::new_with_preamble(
                &schema,
                pieces,
                eos_token_id,
                eos_set,
                preamble,
            )?)
        }
        OutputConstraintKind::JsonSchema { schema, .. } => Box::new(
            JsonSchemaMatcher::new_with_preamble(schema, pieces, eos_token_id, eos_set, preamble)?,
        ),
        OutputConstraintKind::ToolChoiceRequired { tools } => {
            Box::new(ToolCallConstraintMatcher::new(
                tools,
                None,
                protocol.calls,
                pieces,
                eos_token_id,
                eos_set,
                preamble,
            )?)
        }
        OutputConstraintKind::ToolChoiceNamed { name, tools } => {
            Box::new(ToolCallConstraintMatcher::new(
                tools,
                Some(name.as_str()),
                protocol.calls,
                pieces,
                eos_token_id,
                eos_set,
                preamble,
            )?)
        }
    };

    let config = LazyGrammarConfig::new(vocab, eos_token_id, Vec::new()).with_reenter(false);
    Ok(LazyGrammarController::new(config, matcher))
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum AdditionalProps {
    AllowAny,
    Forbid,
    Schema(usize),
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum SchemaNode {
    Any,
    Null,
    Bool(Option<bool>),
    Number {
        integer_only: bool,
        exact_choices: Option<Vec<String>>,
    },
    String {
        exact: Option<String>,
    },
    Array {
        items: Option<usize>,
        prefix_items: Vec<usize>,
        items_after_prefix: bool,
        min_items: usize,
        max_items: Option<usize>,
    },
    Object {
        properties: Vec<(String, usize)>,
        required: Vec<String>,
        additional: AdditionalProps,
    },
    Union {
        branches: Vec<usize>,
        exclusive: bool,
    },
}

/// Compiled JSON Schema arena checked eagerly at request parse/submit time.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct SchemaProgram {
    nodes: Vec<SchemaNode>,
    root: usize,
}

const UNSUPPORTED_SCHEMA_KEYWORDS: &[&str] = &[
    "allOf",
    "not",
    "if",
    "then",
    "else",
    "dependentSchemas",
    "dependentRequired",
    "patternProperties",
    "unevaluatedProperties",
    "unevaluatedItems",
    "contains",
    "minContains",
    "maxContains",
    "propertyNames",
    "minProperties",
    "maxProperties",
    "pattern",
    "format",
    "multipleOf",
    "minimum",
    "maximum",
    "exclusiveMinimum",
    "exclusiveMaximum",
    "minLength",
    "maxLength",
    "uniqueItems",
    "contentEncoding",
    "contentMediaType",
];

fn reject_unsupported_keywords(obj: &Map<String, Value>) -> Result<(), ConstraintError> {
    for kw in UNSUPPORTED_SCHEMA_KEYWORDS {
        if obj.contains_key(*kw) {
            return Err(ConstraintError(format!(
                "unsupported JSON schema keyword `{kw}`"
            )));
        }
    }
    Ok(())
}

impl SchemaProgram {
    pub(crate) fn compile(schema: &Value) -> Result<Self, ConstraintError> {
        let mut nodes = Vec::new();
        let mut compiler = SchemaCompiler {
            root_doc: schema,
            nodes: &mut nodes,
            visiting: Vec::new(),
        };
        let root = compiler.compile_value(schema)?;
        Ok(Self { nodes, root })
    }

    pub(crate) fn root_node(&self) -> usize {
        self.root
    }

    fn node(&self, idx: usize) -> &SchemaNode {
        &self.nodes[idx]
    }
}

struct SchemaCompiler<'a> {
    root_doc: &'a Value,
    nodes: &'a mut Vec<SchemaNode>,
    visiting: Vec<String>,
}

impl<'a> SchemaCompiler<'a> {
    fn compile_value(&mut self, value: &Value) -> Result<usize, ConstraintError> {
        match value {
            Value::Bool(true) => Ok(self.push(SchemaNode::Any)),
            Value::Bool(false) => Err(ConstraintError(
                "JSON schema `false` matches no values".to_string(),
            )),
            Value::Object(obj) => self.compile_object(obj),
            _ => Err(ConstraintError(
                "JSON schema must be an object or boolean".to_string(),
            )),
        }
    }

    fn push(&mut self, node: SchemaNode) -> usize {
        let idx = self.nodes.len();
        self.nodes.push(node);
        idx
    }

    fn resolve_pointer<'b>(&self, ptr: &str) -> Result<&'b Value, ConstraintError>
    where
        'a: 'b,
    {
        if ptr == "#" {
            return Ok(self.root_doc);
        }
        let Some(path) = ptr.strip_prefix("#/") else {
            return Err(ConstraintError(format!(
                "unsupported external JSON schema $ref `{ptr}`"
            )));
        };
        let mut cur = self.root_doc;
        for raw_seg in path.split('/') {
            let seg = raw_seg.replace("~1", "/").replace("~0", "~");
            cur = cur
                .get(&seg)
                .ok_or_else(|| ConstraintError(format!("unresolved JSON schema $ref `{ptr}`")))?;
        }
        Ok(cur)
    }

    fn compile_object(&mut self, obj: &Map<String, Value>) -> Result<usize, ConstraintError> {
        if let Some(ref_val) = obj.get("$ref") {
            return self.compile_ref(obj, ref_val);
        }
        reject_unsupported_keywords(obj)?;

        // Validate container keywords even if ignored for primitives or combined cleanly.
        if let Some(defs) = obj.get("$defs").or_else(|| obj.get("definitions"))
            && !defs.is_object()
        {
            return Err(ConstraintError(
                "$defs/definitions in JSON schema must be an object".to_string(),
            ));
        }

        let declared_types = parse_type_filter(obj.get("type"))?;

        if let Some(const_val) = obj.get("const") {
            if let Some(types) = &declared_types
                && !types.iter().any(|ty| value_matches_type(const_val, *ty))
            {
                return Err(ConstraintError(
                    "JSON schema `const` value does not satisfy `type`".to_string(),
                ));
            }
            return self.compile_literal(const_val);
        }

        if let Some(enum_val) = obj.get("enum") {
            return self.compile_enum(enum_val, declared_types.as_deref());
        }

        if obj.contains_key("anyOf") || obj.contains_key("oneOf") {
            return self.compile_union(obj);
        }

        let has_obj_kw = obj.contains_key("properties")
            || obj.contains_key("required")
            || obj.contains_key("additionalProperties");
        let has_arr_kw = obj.contains_key("items")
            || obj.contains_key("prefixItems")
            || obj.contains_key("minItems")
            || obj.contains_key("maxItems");

        if let Some(types) = declared_types {
            if types.len() == 1 {
                return self.compile_single_typed(types[0], obj);
            }
            let mut branches = Vec::with_capacity(types.len());
            for ty in types {
                branches.push(self.compile_single_typed(ty, obj)?);
            }
            return Ok(self.push(SchemaNode::Union {
                branches,
                exclusive: false,
            }));
        }

        if has_obj_kw && has_arr_kw {
            return Err(ConstraintError(
                "JSON schema cannot mix object and array keywords without `type`".to_string(),
            ));
        }
        if has_obj_kw {
            return self.compile_single_typed(JsonType::Object, obj);
        }
        if has_arr_kw {
            return self.compile_single_typed(JsonType::Array, obj);
        }

        Ok(self.push(SchemaNode::Any))
    }

    fn compile_ref(
        &mut self,
        obj: &Map<String, Value>,
        ref_val: &Value,
    ) -> Result<usize, ConstraintError> {
        let ptr = ref_val
            .as_str()
            .ok_or_else(|| ConstraintError("$ref must be a string".to_string()))?;
        if self.visiting.iter().any(|seen| seen == ptr) {
            return Err(ConstraintError(format!(
                "cyclic JSON schema $ref `{ptr}` is not supported"
            )));
        }
        reject_unsupported_keywords(obj)?;
        let target = self.resolve_pointer(ptr)?;
        self.visiting.push(ptr.to_string());
        let compiled = self.compile_value(target);
        self.visiting.pop();
        compiled
    }

    fn compile_enum(
        &mut self,
        enum_val: &Value,
        declared_types: Option<&[JsonType]>,
    ) -> Result<usize, ConstraintError> {
        let items = enum_val
            .as_array()
            .ok_or_else(|| ConstraintError("JSON schema `enum` must be an array".to_string()))?;
        if items.is_empty() {
            return Err(ConstraintError(
                "JSON schema `enum` must not be empty".to_string(),
            ));
        }
        let mut branches = Vec::new();
        for item in items {
            if let Some(types) = declared_types
                && !types.iter().any(|ty| value_matches_type(item, *ty))
            {
                continue;
            }
            branches.push(self.compile_literal(item)?);
        }
        if branches.is_empty() {
            return Err(ConstraintError(
                "no `enum` variant satisfies the declared `type`".to_string(),
            ));
        }
        if branches.len() == 1 {
            return Ok(branches[0]);
        }
        Ok(self.push(SchemaNode::Union {
            branches,
            exclusive: false,
        }))
    }

    fn compile_union(&mut self, obj: &Map<String, Value>) -> Result<usize, ConstraintError> {
        if obj.contains_key("anyOf") && obj.contains_key("oneOf") {
            return Err(ConstraintError(
                "combining `anyOf` and `oneOf` on the same schema node is unsupported".to_string(),
            ));
        }
        let exclusive = obj.contains_key("oneOf");
        let key = if exclusive { "oneOf" } else { "anyOf" };
        let arr = obj
            .get(key)
            .and_then(Value::as_array)
            .ok_or_else(|| ConstraintError(format!("JSON schema `{key}` must be an array")))?;
        if arr.is_empty() {
            return Err(ConstraintError(format!(
                "JSON schema `{key}` must not be empty"
            )));
        }
        let mut branches = Vec::with_capacity(arr.len());
        for sub in arr {
            branches.push(self.compile_value(sub)?);
        }
        Ok(self.push(SchemaNode::Union {
            branches,
            exclusive,
        }))
    }

    fn compile_single_typed(
        &mut self,
        ty: JsonType,
        obj: &Map<String, Value>,
    ) -> Result<usize, ConstraintError> {
        match ty {
            JsonType::Null => Ok(self.push(SchemaNode::Null)),
            JsonType::Boolean => Ok(self.push(SchemaNode::Bool(None))),
            JsonType::Integer => Ok(self.push(SchemaNode::Number {
                integer_only: true,
                exact_choices: None,
            })),
            JsonType::Number => Ok(self.push(SchemaNode::Number {
                integer_only: false,
                exact_choices: None,
            })),
            JsonType::String => Ok(self.push(SchemaNode::String { exact: None })),
            JsonType::Array => self.compile_array_schema(obj),
            JsonType::Object => self.compile_object_schema(obj),
        }
    }

    fn compile_array_schema(&mut self, obj: &Map<String, Value>) -> Result<usize, ConstraintError> {
        let min_items = parse_nonneg_usize(obj.get("minItems"), "minItems")?.unwrap_or(0);
        let max_items = parse_nonneg_usize(obj.get("maxItems"), "maxItems")?;
        if let Some(max) = max_items
            && min_items > max
        {
            return Err(ConstraintError(format!(
                "JSON schema minItems ({min_items}) exceeds maxItems ({max})"
            )));
        }
        let mut prefix_items = Vec::new();
        if let Some(prefix_val) = obj.get("prefixItems") {
            let arr = prefix_val.as_array().ok_or_else(|| {
                ConstraintError("JSON schema prefixItems must be an array".to_string())
            })?;
            for sub in arr {
                prefix_items.push(self.compile_value(sub)?);
            }
        }
        let (items, items_after_prefix) = match obj.get("items") {
            None => (None, true),
            Some(Value::Bool(true)) => (None, true),
            Some(Value::Bool(false)) => {
                if prefix_items.is_empty() {
                    if min_items > 0 {
                        return Err(ConstraintError(
                            "JSON schema `items: false` with empty prefix conflicts with `minItems > 0`"
                                .to_string(),
                        ));
                    }
                    return Ok(self.push(SchemaNode::Array {
                        items: None,
                        prefix_items: Vec::new(),
                        items_after_prefix: false,
                        min_items,
                        max_items: Some(0),
                    }));
                }
                (None, false)
            }
            Some(Value::Array(arr)) => {
                if !prefix_items.is_empty() {
                    return Err(ConstraintError(
                        "cannot specify both array `items` and `prefixItems`".to_string(),
                    ));
                }
                for sub in arr {
                    prefix_items.push(self.compile_value(sub)?);
                }
                (None, true)
            }
            Some(sub) => (Some(self.compile_value(sub)?), true),
        };
        if !items_after_prefix && min_items > prefix_items.len() {
            return Err(ConstraintError(
                "JSON schema minItems exceeds allowed tuple prefix length".to_string(),
            ));
        }
        Ok(self.push(SchemaNode::Array {
            items,
            prefix_items,
            items_after_prefix,
            min_items,
            max_items,
        }))
    }

    fn compile_object_schema(
        &mut self,
        obj: &Map<String, Value>,
    ) -> Result<usize, ConstraintError> {
        let mut properties = Vec::new();
        let mut prop_names = BTreeSet::new();
        if let Some(props_val) = obj.get("properties") {
            let props_map = props_val.as_object().ok_or_else(|| {
                ConstraintError("JSON schema `properties` must be an object".to_string())
            })?;
            for (k, v) in props_map {
                prop_names.insert(k.clone());
                let compiled = self.compile_value(v)?;
                properties.push((k.clone(), compiled));
            }
        }
        let mut required = Vec::new();
        let mut req_seen = HashSet::new();
        if let Some(req_val) = obj.get("required") {
            let req_arr = req_val.as_array().ok_or_else(|| {
                ConstraintError("JSON schema `required` must be an array".to_string())
            })?;
            for item in req_arr {
                let key = item.as_str().ok_or_else(|| {
                    ConstraintError("JSON schema `required` entries must be strings".to_string())
                })?;
                if req_seen.insert(key.to_string()) {
                    required.push(key.to_string());
                }
            }
        }
        let additional = match obj.get("additionalProperties") {
            None | Some(Value::Bool(true)) => AdditionalProps::AllowAny,
            Some(Value::Bool(false)) => AdditionalProps::Forbid,
            Some(other) => AdditionalProps::Schema(self.compile_value(other)?),
        };
        if additional == AdditionalProps::Forbid {
            for req in &required {
                if !prop_names.contains(req) {
                    return Err(ConstraintError(format!(
                        "JSON schema requires `{req}` which is absent from `properties` while additionalProperties is false"
                    )));
                }
            }
        }
        Ok(self.push(SchemaNode::Object {
            properties,
            required,
            additional,
        }))
    }

    fn compile_literal(&mut self, value: &Value) -> Result<usize, ConstraintError> {
        match value {
            Value::Null => Ok(self.push(SchemaNode::Null)),
            Value::Bool(b) => Ok(self.push(SchemaNode::Bool(Some(*b)))),
            Value::Number(n) => {
                let raw = n.to_string();
                let mut choices = vec![raw.clone()];
                if let Some(int_part) = raw.strip_suffix(".0")
                    && !choices.iter().any(|s| s == int_part)
                {
                    choices.push(int_part.to_string());
                }
                let integer_only = n.is_i64() || n.is_u64();
                Ok(self.push(SchemaNode::Number {
                    integer_only,
                    exact_choices: Some(choices),
                }))
            }
            Value::String(s) => Ok(self.push(SchemaNode::String {
                exact: Some(s.clone()),
            })),
            Value::Array(items) => {
                let mut prefix_items = Vec::with_capacity(items.len());
                for item in items {
                    prefix_items.push(self.compile_literal(item)?);
                }
                Ok(self.push(SchemaNode::Array {
                    items: None,
                    items_after_prefix: false,
                    min_items: items.len(),
                    max_items: Some(items.len()),
                    prefix_items,
                }))
            }
            Value::Object(map) => {
                let mut properties = Vec::with_capacity(map.len());
                let mut required = Vec::with_capacity(map.len());
                for (k, v) in map {
                    required.push(k.clone());
                    properties.push((k.clone(), self.compile_literal(v)?));
                }
                Ok(self.push(SchemaNode::Object {
                    properties,
                    required,
                    additional: AdditionalProps::Forbid,
                }))
            }
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum JsonType {
    Null,
    Boolean,
    Number,
    Integer,
    String,
    Array,
    Object,
}

fn parse_one_type(s: &str) -> Result<JsonType, ConstraintError> {
    match s {
        "null" => Ok(JsonType::Null),
        "boolean" => Ok(JsonType::Boolean),
        "number" => Ok(JsonType::Number),
        "integer" => Ok(JsonType::Integer),
        "string" => Ok(JsonType::String),
        "array" => Ok(JsonType::Array),
        "object" => Ok(JsonType::Object),
        other => Err(ConstraintError(format!(
            "unsupported JSON schema type `{other}`"
        ))),
    }
}

fn parse_type_filter(val: Option<&Value>) -> Result<Option<Vec<JsonType>>, ConstraintError> {
    let Some(val) = val else {
        return Ok(None);
    };
    match val {
        Value::String(s) => Ok(Some(vec![parse_one_type(s)?])),
        Value::Array(arr) => {
            if arr.is_empty() {
                return Err(ConstraintError(
                    "JSON schema `type` array must not be empty".to_string(),
                ));
            }
            let mut types = Vec::with_capacity(arr.len());
            for item in arr {
                let s = item.as_str().ok_or_else(|| {
                    ConstraintError("JSON schema `type` array entries must be strings".to_string())
                })?;
                let parsed = parse_one_type(s)?;
                if !types.contains(&parsed) {
                    types.push(parsed);
                }
            }
            Ok(Some(types))
        }
        _ => Err(ConstraintError(
            "JSON schema `type` must be a string or array of strings".to_string(),
        )),
    }
}

fn value_matches_type(val: &Value, ty: JsonType) -> bool {
    match ty {
        JsonType::Null => val.is_null(),
        JsonType::Boolean => val.is_boolean(),
        JsonType::Integer => val.is_i64() || val.is_u64(),
        JsonType::Number => val.is_number(),
        JsonType::String => val.is_string(),
        JsonType::Array => val.is_array(),
        JsonType::Object => val.is_object(),
    }
}

fn parse_nonneg_usize(val: Option<&Value>, field: &str) -> Result<Option<usize>, ConstraintError> {
    let Some(val) = val else {
        return Ok(None);
    };
    let n = val
        .as_u64()
        .ok_or_else(|| ConstraintError(format!("JSON schema `{field}` must be an integer >= 0")))?;
    let u = usize::try_from(n)
        .map_err(|_| ConstraintError(format!("JSON schema `{field}` is too large")))?;
    Ok(Some(u))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum StrEscape {
    None,
    Backslash,
    Hex(u8, u16),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum NumStage {
    Start,
    Minus,
    Zero,
    IntDigits,
    Dot,
    FracDigits,
    ExpSignOrDigit,
    ExpDigitRequired,
    ExpDigits,
}

impl NumStage {
    fn is_complete(self) -> bool {
        matches!(
            self,
            Self::Zero | Self::IntDigits | Self::FracDigits | Self::ExpDigits
        )
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum ArrayStage {
    AfterOpen,
    AfterValue,
    Comma,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
enum ObjStage {
    AfterOpen,
    InKey {
        bytes: Vec<u8>,
        escape: StrEscape,
        utf8: Utf8Step,
        raw_utf8_buf: [u8; 4],
        raw_utf8_len: u8,
    },
    AfterKey {
        prop_match: Option<usize>,
        is_extra: bool,
        required_extra_name: Option<String>,
    },
    AfterColon {
        prop_match: Option<usize>,
        required_extra_name: Option<String>,
    },
    AfterValue,
    AfterComma,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
enum JsonFrame {
    Null {
        pos: u8,
    },
    Bool {
        target_true: bool,
        pos: u8,
    },
    String {
        exact: Option<Vec<u8>>,
        matched: usize,
        escape: StrEscape,
        utf8: Utf8Step,
        raw_utf8_buf: [u8; 4],
        raw_utf8_len: u8,
    },
    Number {
        integer_only: bool,
        exact_choices: Option<Vec<String>>,
        stage: NumStage,
        buf: Vec<u8>,
    },
    Array {
        node: Option<usize>,
        count: usize,
        stage: ArrayStage,
    },
    Object {
        node: Option<usize>,
        seen_props: Vec<bool>,
        seen_extra_keys: BTreeSet<String>,
        stage: ObjStage,
    },
}

const MAX_JSON_NESTING: usize = 64;

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct OneOfMarker {
    group_id: u64,
    branch_idx: usize,
    return_depth: usize,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
enum PreambleStage {
    Body,
    WaitClose { matched: usize },
    OptionalOpen { pos: usize },
    AfterCloseWs,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct SchemaThread {
    preamble: PreambleStage,
    stack: Vec<JsonFrame>,
    expect_value_ws: Option<Option<usize>>, // Some(schema_node) if expecting next value, else top frame active
    complete: bool,
    oneof_stack: Vec<OneOfMarker>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct JsonEngineState {
    program: Arc<SchemaProgram>,
    preamble_cfg: Arc<ReasoningPreamble>,
    threads: Vec<SchemaThread>,
    next_group_id: u64,
}

impl Hash for JsonEngineState {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.preamble_cfg.hash(state);
        self.threads.hash(state);
        if self.threads.iter().any(|t| !t.oneof_stack.is_empty()) {
            self.next_group_id.hash(state);
        }
    }
}

impl JsonEngineState {
    fn new(program: Arc<SchemaProgram>, preamble_cfg: ReasoningPreamble) -> Self {
        let root = Some(program.root_node());
        let initial_preamble = if preamble_cfg.start_in_reasoning {
            PreambleStage::WaitClose { matched: 0 }
        } else if preamble_cfg.allow_optional_open {
            PreambleStage::OptionalOpen { pos: 0 }
        } else {
            PreambleStage::Body
        };

        let mut base = Self {
            program,
            preamble_cfg: Arc::new(preamble_cfg),
            threads: Vec::new(),
            next_group_id: 1,
        };
        if matches!(initial_preamble, PreambleStage::OptionalOpen { .. }) {
            let body_thread = SchemaThread {
                preamble: PreambleStage::Body,
                stack: Vec::new(),
                expect_value_ws: Some(root),
                complete: false,
                oneof_stack: Vec::new(),
            };
            let open_thread = SchemaThread {
                preamble: PreambleStage::OptionalOpen { pos: 0 },
                stack: Vec::new(),
                expect_value_ws: Some(root),
                complete: false,
                oneof_stack: Vec::new(),
            };
            // Expand root unions if any immediately when Body is ready.
            let mut expanded = Vec::new();
            base.expand_expect_value(&body_thread, &mut expanded);
            expanded.push(open_thread);
            base.threads = expanded;
        } else if matches!(initial_preamble, PreambleStage::Body) {
            let thread = SchemaThread {
                preamble: PreambleStage::Body,
                stack: Vec::new(),
                expect_value_ws: Some(root),
                complete: false,
                oneof_stack: Vec::new(),
            };
            let mut expanded = Vec::new();
            base.expand_expect_value(&thread, &mut expanded);
            base.threads = expanded;
        } else {
            base.threads.push(SchemaThread {
                preamble: initial_preamble,
                stack: Vec::new(),
                expect_value_ws: Some(root),
                complete: false,
                oneof_stack: Vec::new(),
            });
        }
        base
    }

    fn expand_expect_value(&mut self, thread: &SchemaThread, out: &mut Vec<SchemaThread>) {
        let Some(opt_node) = thread.expect_value_ws else {
            out.push(thread.clone());
            return;
        };
        let mut work = vec![(thread.clone(), opt_node)];
        while let Some((cur_thread, node_opt)) = work.pop() {
            let Some(node_idx) = node_opt else {
                out.push(cur_thread);
                continue;
            };
            match self.program.node(node_idx) {
                SchemaNode::Union {
                    branches,
                    exclusive,
                } => {
                    let group_id = if *exclusive {
                        let id = self.next_group_id;
                        self.next_group_id += 1;
                        Some(id)
                    } else {
                        None
                    };
                    let return_depth = cur_thread.stack.len();
                    for (branch_idx, &branch_node) in branches.iter().enumerate() {
                        let mut forked = cur_thread.clone();
                        forked.expect_value_ws = Some(Some(branch_node));
                        if let Some(gid) = group_id {
                            forked.oneof_stack.push(OneOfMarker {
                                group_id: gid,
                                branch_idx,
                                return_depth,
                            });
                        }
                        work.push((forked, Some(branch_node)));
                    }
                }
                _ => out.push(cur_thread),
            }
        }
    }

    fn is_complete(&self) -> bool {
        self.threads.iter().any(|t| {
            t.preamble == PreambleStage::Body
                && (t.complete
                    || matches!(t.stack.last(), Some(JsonFrame::Number { stage, exact_choices, buf, .. }) if t.stack.len() == 1 && stage.is_complete() && number_matches_exact(buf, exact_choices.as_deref())))
        })
    }

    fn can_finish_eos(&self) -> bool {
        // Filter oneOf completion across top-level threads before permitting EOS!
        self.top_level_completing_count() > 0
    }

    fn top_level_completing_count(&self) -> usize {
        let mut completed: Vec<&SchemaThread> = Vec::new();
        for t in &self.threads {
            if t.preamble != PreambleStage::Body {
                continue;
            }
            let valid_done = t.complete
                || (t.stack.len() == 1
                    && t.expect_value_ws.is_none()
                    && matches!(
                        t.stack.last(),
                        Some(JsonFrame::Number {
                            stage,
                            exact_choices,
                            buf,
                            ..
                        }) if stage.is_complete() && number_matches_exact(buf, exact_choices.as_deref())
                    ));
            if valid_done {
                completed.push(t);
            }
        }
        if completed.is_empty() {
            return 0;
        }
        // Check any root-level oneOf constraints (return_depth == 0).
        let mut group_counts: BTreeMap<u64, BTreeSet<usize>> = BTreeMap::new();
        for t in &completed {
            for m in &t.oneof_stack {
                if m.return_depth == 0 {
                    group_counts
                        .entry(m.group_id)
                        .or_default()
                        .insert(m.branch_idx);
                }
            }
        }
        completed
            .iter()
            .filter(|t| {
                t.oneof_stack.iter().all(|m| {
                    m.return_depth != 0
                        || group_counts.get(&m.group_id).is_some_and(|s| s.len() == 1)
                })
            })
            .count()
    }

    fn is_unconstrained_json_string(&self) -> bool {
        let [t] = self.threads.as_slice() else {
            return false;
        };
        t.preamble == PreambleStage::Body
            && !t.complete
            && t.expect_value_ws.is_none()
            && matches!(
                t.stack.last(),
                Some(JsonFrame::String {
                    exact: None,
                    escape: StrEscape::None,
                    utf8: Utf8Step::Ready,
                    ..
                })
            )
    }

    fn is_unconstrained_json_open_key(&self) -> bool {
        let [t] = self.threads.as_slice() else {
            return false;
        };
        if t.preamble != PreambleStage::Body || t.complete || t.expect_value_ws.is_some() {
            return false;
        }
        matches!(
            t.stack.last(),
            Some(JsonFrame::Object {
                node,
                stage: ObjStage::InKey {
                    escape: StrEscape::None,
                    utf8: Utf8Step::Ready,
                    ..
                },
                ..
            }) if match node {
                None => true,
                Some(n) => matches!(
                    self.program.node(*n),
                    SchemaNode::Object { additional, .. } if *additional != AdditionalProps::Forbid
                ),
            }
        )
    }

    fn try_fill_fast_bitmask(&self, pieces: &VocabPieces, mask: &mut LogitBitmask) -> bool {
        let [t] = self.threads.as_slice() else {
            return false;
        };
        if let PreambleStage::WaitClose { matched } = t.preamble
            && let Some((delim, suffix)) =
                unique_lead_suffix(self.preamble_cfg.close_marker.as_slice(), matched)
        {
            let part = pieces.delimiter_partition(delim);
            fill_words_and_residual_with_suffix(
                pieces,
                &part.safe_all_words,
                &part.residual_tokens,
                suffix,
                mask,
                self,
                &mut |st, byte| st.step_one_byte(byte),
            );
            return true;
        }
        if self.is_unconstrained_json_string() || self.is_unconstrained_json_open_key() {
            fill_words_and_residual(
                pieces,
                &pieces.plain_json_string_words,
                &pieces.non_plain_json_tokens,
                mask,
                self,
                &mut |st, byte| st.step_one_byte(byte),
            );
            return true;
        }
        false
    }

    fn allows_reasoning_special(&self) -> bool {
        self.threads
            .iter()
            .any(|t| matches!(t.preamble, PreambleStage::WaitClose { .. }))
    }

    fn step_bytes(&self, bytes: &[u8]) -> Option<Self> {
        let mut next = self.clone();
        for &b in bytes {
            if !next.step_one_byte(b) {
                return None;
            }
        }
        Some(next)
    }

    fn step_one_byte(&mut self, b: u8) -> bool {
        let mut raw_next: Vec<(SchemaThread, Vec<OneOfMarker>)> = Vec::new();
        let threads = std::mem::take(&mut self.threads);

        for thread in threads {
            self.step_thread_byte(thread, b, &mut raw_next);
        }

        if raw_next.is_empty() {
            return false;
        }

        self.threads.clear();
        if raw_next.iter().all(|(_, popped)| popped.is_empty()) {
            for (thread, _) in raw_next {
                self.push_dedup(thread);
            }
            return !self.threads.is_empty();
        }

        // Enforce exclusive `oneOf` semantics for any marker popped during this byte transition.
        let mut popped_groups: BTreeMap<(u64, usize), BTreeSet<usize>> = BTreeMap::new();
        for (_, popped) in &raw_next {
            for m in popped {
                popped_groups
                    .entry((m.group_id, m.return_depth))
                    .or_default()
                    .insert(m.branch_idx);
            }
        }

        for (thread, popped) in raw_next {
            let valid_oneof = popped.iter().all(|m| {
                popped_groups
                    .get(&(m.group_id, m.return_depth))
                    .is_some_and(|branches| branches.len() == 1)
            });
            if valid_oneof {
                self.push_dedup(thread);
            }
        }
        !self.threads.is_empty()
    }

    fn push_dedup(&mut self, candidate: SchemaThread) {
        if !self.threads.contains(&candidate) {
            self.threads.push(candidate);
        }
    }

    fn step_thread_byte(
        &mut self,
        mut thread: SchemaThread,
        b: u8,
        out: &mut Vec<(SchemaThread, Vec<OneOfMarker>)>,
    ) {
        match thread.preamble {
            PreambleStage::WaitClose { matched } => {
                // Disallow invalid NUL/C0? Any UTF-8 byte is fine inside reasoning; look for close marker.
                let marker = &self.preamble_cfg.close_marker;
                let next_matched = kmp_advance_byte(marker, matched, b);
                if next_matched == marker.len() {
                    thread.preamble = PreambleStage::AfterCloseWs;
                } else {
                    thread.preamble = PreambleStage::WaitClose {
                        matched: next_matched,
                    };
                }
                out.push((thread, Vec::new()));
                return;
            }
            PreambleStage::OptionalOpen { pos } => {
                let open = &self.preamble_cfg.open_marker;
                if pos < open.len() && b == open[pos] {
                    if pos + 1 == open.len() {
                        thread.preamble = PreambleStage::WaitClose { matched: 0 };
                    } else {
                        thread.preamble = PreambleStage::OptionalOpen { pos: pos + 1 };
                    }
                    out.push((thread, Vec::new()));
                }
                return;
            }
            PreambleStage::AfterCloseWs => {
                if is_json_ws(b) {
                    out.push((thread, Vec::new()));
                    return;
                }
                thread.preamble = PreambleStage::Body;
                let mut expanded = Vec::new();
                self.expand_expect_value(&thread, &mut expanded);
                for exp in expanded {
                    self.step_body_byte(exp, b, out);
                }
                return;
            }
            PreambleStage::Body => {}
        }

        self.step_body_byte(thread, b, out);
    }

    fn step_body_byte(
        &mut self,
        mut thread: SchemaThread,
        b: u8,
        out: &mut Vec<(SchemaThread, Vec<OneOfMarker>)>,
    ) {
        if thread.complete {
            if is_json_ws(b) {
                out.push((thread, Vec::new()));
            }
            return;
        }

        if let Some(node_opt) = thread.expect_value_ws {
            if is_json_ws(b) {
                out.push((thread, Vec::new()));
                return;
            }
            if thread.stack.len() >= MAX_JSON_NESTING {
                return;
            }
            self.start_value(thread, node_opt, b, out);
            return;
        }

        let Some(top) = thread.stack.last_mut() else {
            return;
        };

        match top {
            JsonFrame::Null { pos } => {
                if let Some(done) = Self::step_literal_byte(b"null", pos, b) {
                    let popped = if done {
                        pop_completed_frame(&mut thread)
                    } else {
                        Vec::new()
                    };
                    out.push((thread, popped));
                }
            }
            JsonFrame::Bool { target_true, pos } => {
                let target: &[u8] = if *target_true { b"true" } else { b"false" };
                if let Some(done) = Self::step_literal_byte(target, pos, b) {
                    let popped = if done {
                        pop_completed_frame(&mut thread)
                    } else {
                        Vec::new()
                    };
                    out.push((thread, popped));
                }
            }
            JsonFrame::String {
                exact,
                matched,
                escape,
                utf8,
                raw_utf8_buf,
                raw_utf8_len,
            } => {
                let Some(done) = step_json_string_byte(
                    b,
                    exact.as_deref(),
                    matched,
                    escape,
                    utf8,
                    raw_utf8_buf,
                    raw_utf8_len,
                ) else {
                    return;
                };
                if done {
                    let popped = pop_completed_frame(&mut thread);
                    out.push((thread, popped));
                } else {
                    out.push((thread, Vec::new()));
                }
            }
            JsonFrame::Number { .. } => self.step_number_frame(thread, b, out),
            JsonFrame::Array { .. } => self.step_array_frame(thread, b, out),
            JsonFrame::Object { .. } => self.step_object_frame(thread, b, out),
        }
    }

    fn step_literal_byte(target: &[u8], pos: &mut u8, b: u8) -> Option<bool> {
        if (*pos as usize) < target.len() && b == target[*pos as usize] {
            *pos += 1;
            Some(*pos as usize == target.len())
        } else {
            None
        }
    }

    fn step_number_frame(
        &mut self,
        mut thread: SchemaThread,
        b: u8,
        out: &mut Vec<(SchemaThread, Vec<OneOfMarker>)>,
    ) {
        let Some(JsonFrame::Number {
            integer_only,
            exact_choices,
            stage,
            buf,
        }) = thread.stack.last_mut()
        else {
            return;
        };
        if let Some(next_stage) =
            step_number_byte(*stage, b, *integer_only, buf, exact_choices.as_deref())
        {
            *stage = next_stage;
            buf.push(b);
            out.push((thread, Vec::new()));
            return;
        }
        // Delimiter ends number only if complete and matching any `exact_choices`.
        if stage.is_complete() && number_matches_exact(buf, exact_choices.as_deref()) {
            let popped = pop_completed_frame(&mut thread);
            if !popped.is_empty() {
                let mut sub = Vec::new();
                self.step_body_byte(thread, b, &mut sub);
                for (t, mut inner_pop) in sub {
                    let mut combined = popped.clone();
                    combined.append(&mut inner_pop);
                    out.push((t, combined));
                }
            } else {
                self.step_body_byte(thread, b, out);
            }
        }
    }

    fn step_array_frame(
        &mut self,
        mut thread: SchemaThread,
        b: u8,
        out: &mut Vec<(SchemaThread, Vec<OneOfMarker>)>,
    ) {
        let Some(JsonFrame::Array { node, count, stage }) = thread.stack.last_mut() else {
            return;
        };
        let node = *node;
        let (min_items, max_items, items, prefix_items, items_after_prefix) = match node {
            None => (0usize, None, None, &[][..], true),
            Some(n) => match self.program.node(n) {
                SchemaNode::Array {
                    min_items,
                    max_items,
                    items,
                    prefix_items,
                    items_after_prefix,
                } => (
                    *min_items,
                    *max_items,
                    *items,
                    prefix_items.as_slice(),
                    *items_after_prefix,
                ),
                _ => return,
            },
        };
        if is_json_ws(b) {
            out.push((thread, Vec::new()));
            return;
        }
        match stage {
            ArrayStage::AfterOpen => {
                if b == b']' && *count >= min_items {
                    let popped = pop_completed_frame(&mut thread);
                    out.push((thread, popped));
                    return;
                }
                if array_can_add_element(*count, max_items, prefix_items.len(), items_after_prefix)
                {
                    let elem_node = array_element_node(*count, items, prefix_items);
                    *count += 1;
                    *stage = ArrayStage::AfterValue;
                    thread.expect_value_ws = Some(elem_node);
                    let mut expanded = Vec::new();
                    self.expand_expect_value(&thread, &mut expanded);
                    for exp in expanded {
                        self.step_body_byte(exp, b, out);
                    }
                }
            }
            ArrayStage::AfterValue => {
                if b == b']' && *count >= min_items {
                    let popped = pop_completed_frame(&mut thread);
                    out.push((thread, popped));
                    return;
                }
                if b == b','
                    && array_can_add_element(
                        *count,
                        max_items,
                        prefix_items.len(),
                        items_after_prefix,
                    )
                {
                    *stage = ArrayStage::Comma;
                    out.push((thread, Vec::new()));
                }
            }
            ArrayStage::Comma => {
                if array_can_add_element(*count, max_items, prefix_items.len(), items_after_prefix)
                {
                    let elem_node = array_element_node(*count, items, prefix_items);
                    *count += 1;
                    *stage = ArrayStage::AfterValue;
                    thread.expect_value_ws = Some(elem_node);
                    let mut expanded = Vec::new();
                    self.expand_expect_value(&thread, &mut expanded);
                    for exp in expanded {
                        self.step_body_byte(exp, b, out);
                    }
                }
            }
        }
    }

    fn step_object_frame(
        &mut self,
        mut thread: SchemaThread,
        b: u8,
        out: &mut Vec<(SchemaThread, Vec<OneOfMarker>)>,
    ) {
        let Some(JsonFrame::Object {
            node,
            seen_props,
            seen_extra_keys,
            stage,
        }) = thread.stack.last_mut()
        else {
            return;
        };
        let node = *node;
        let (properties, required, additional) = match node {
            None => (&[][..], &[][..], &AdditionalProps::AllowAny),
            Some(n) => match self.program.node(n) {
                SchemaNode::Object {
                    properties,
                    required,
                    additional,
                } => (properties.as_slice(), required.as_slice(), additional),
                _ => return,
            },
        };

        if matches!(stage, ObjStage::InKey { .. }) {
            Self::step_object_in_key(thread, b, properties, required, additional, out);
            return;
        }
        if is_json_ws(b) {
            out.push((thread, Vec::new()));
            return;
        }

        let all_required_seen =
            object_all_required_seen(properties, required, seen_props, seen_extra_keys);
        let more_keys_allowed =
            *additional != AdditionalProps::Forbid || seen_props.iter().any(|&s| !s);

        match stage {
            ObjStage::AfterOpen | ObjStage::AfterValue if b == b'}' && all_required_seen => {
                let popped = pop_completed_frame(&mut thread);
                out.push((thread, popped));
            }
            ObjStage::AfterOpen | ObjStage::AfterComma if b == b'"' && more_keys_allowed => {
                *stage = ObjStage::InKey {
                    bytes: Vec::new(),
                    escape: StrEscape::None,
                    utf8: Utf8Step::Ready,
                    raw_utf8_buf: [0; 4],
                    raw_utf8_len: 0,
                };
                out.push((thread, Vec::new()));
            }
            ObjStage::AfterKey {
                prop_match,
                is_extra: _,
                required_extra_name,
            } if b == b':' => {
                *stage = ObjStage::AfterColon {
                    prop_match: *prop_match,
                    required_extra_name: required_extra_name.clone(),
                };
                out.push((thread, Vec::new()));
            }
            ObjStage::AfterColon {
                prop_match,
                required_extra_name: _,
            } => {
                let val_node = match prop_match {
                    Some(idx) => Some(properties[*idx].1),
                    None => match additional {
                        AdditionalProps::AllowAny => None,
                        AdditionalProps::Schema(s) => Some(*s),
                        AdditionalProps::Forbid => return,
                    },
                };
                *stage = ObjStage::AfterValue;
                thread.expect_value_ws = Some(val_node);
                let mut expanded = Vec::new();
                self.expand_expect_value(&thread, &mut expanded);
                for exp in expanded {
                    self.step_body_byte(exp, b, out);
                }
            }
            ObjStage::AfterValue if b == b',' && more_keys_allowed => {
                *stage = ObjStage::AfterComma;
                out.push((thread, Vec::new()));
            }
            _ => {}
        }
    }

    fn step_object_in_key(
        mut thread: SchemaThread,
        b: u8,
        properties: &[(String, usize)],
        required: &[String],
        additional: &AdditionalProps,
        out: &mut Vec<(SchemaThread, Vec<OneOfMarker>)>,
    ) {
        let Some(JsonFrame::Object {
            seen_props,
            seen_extra_keys,
            stage,
            ..
        }) = thread.stack.last_mut()
        else {
            return;
        };
        let ObjStage::InKey {
            bytes: key_bytes,
            escape,
            utf8,
            raw_utf8_buf,
            raw_utf8_len,
        } = stage
        else {
            return;
        };
        let key_ok = step_object_key_byte(
            b,
            key_bytes,
            escape,
            utf8,
            raw_utf8_buf,
            raw_utf8_len,
            properties,
            seen_props,
            seen_extra_keys,
            additional,
        );
        match key_ok {
            Some(false) => {
                out.push((thread, Vec::new()));
            }
            Some(true) => {
                let Some(key_str) = String::from_utf8(key_bytes.clone()).ok() else {
                    return;
                };
                if let Some(prop_idx) = properties.iter().position(|(name, _)| *name == key_str) {
                    if seen_props[prop_idx] {
                        return;
                    }
                    seen_props[prop_idx] = true;
                    *stage = ObjStage::AfterKey {
                        prop_match: Some(prop_idx),
                        is_extra: false,
                        required_extra_name: None,
                    };
                    out.push((thread, Vec::new()));
                } else if *additional != AdditionalProps::Forbid
                    && !seen_extra_keys.contains(&key_str)
                {
                    let req_extra = required
                        .iter()
                        .any(|r| r == &key_str)
                        .then_some(key_str.clone());
                    seen_extra_keys.insert(key_str);
                    *stage = ObjStage::AfterKey {
                        prop_match: None,
                        is_extra: true,
                        required_extra_name: req_extra,
                    };
                    out.push((thread, Vec::new()));
                }
            }
            None => {}
        }
    }

    fn start_value(
        &mut self,
        mut thread: SchemaThread,
        node_opt: Option<usize>,
        b: u8,
        out: &mut Vec<(SchemaThread, Vec<OneOfMarker>)>,
    ) {
        thread.expect_value_ws = None;
        match node_opt.map(|idx| self.program.node(idx).clone()) {
            None | Some(SchemaNode::Any) => match b {
                b'n' => {
                    thread.stack.push(JsonFrame::Null { pos: 1 });
                    out.push((thread, Vec::new()));
                }
                b't' => {
                    thread.stack.push(JsonFrame::Bool {
                        target_true: true,
                        pos: 1,
                    });
                    out.push((thread, Vec::new()));
                }
                b'f' => {
                    thread.stack.push(JsonFrame::Bool {
                        target_true: false,
                        pos: 1,
                    });
                    out.push((thread, Vec::new()));
                }
                b'"' => {
                    thread.stack.push(JsonFrame::String {
                        exact: None,
                        matched: 0,
                        escape: StrEscape::None,
                        utf8: Utf8Step::Ready,
                        raw_utf8_buf: [0; 4],
                        raw_utf8_len: 0,
                    });
                    out.push((thread, Vec::new()));
                }
                b'-' | b'0'..=b'9' => {
                    if let Some(stage) = step_number_byte(NumStage::Start, b, false, &[], None) {
                        thread.stack.push(JsonFrame::Number {
                            integer_only: false,
                            exact_choices: None,
                            stage,
                            buf: vec![b],
                        });
                        out.push((thread, Vec::new()));
                    }
                }
                b'[' => {
                    thread.stack.push(JsonFrame::Array {
                        node: None,
                        count: 0,
                        stage: ArrayStage::AfterOpen,
                    });
                    out.push((thread, Vec::new()));
                }
                b'{' => {
                    thread.stack.push(JsonFrame::Object {
                        node: None,
                        seen_props: Vec::new(),
                        seen_extra_keys: BTreeSet::new(),
                        stage: ObjStage::AfterOpen,
                    });
                    out.push((thread, Vec::new()));
                }
                _ => {}
            },
            Some(SchemaNode::Null) => {
                if b == b'n' {
                    thread.stack.push(JsonFrame::Null { pos: 1 });
                    out.push((thread, Vec::new()));
                }
            }
            Some(SchemaNode::Bool(exact)) => match b {
                b't' if exact != Some(false) => {
                    thread.stack.push(JsonFrame::Bool {
                        target_true: true,
                        pos: 1,
                    });
                    out.push((thread, Vec::new()));
                }
                b'f' if exact != Some(true) => {
                    thread.stack.push(JsonFrame::Bool {
                        target_true: false,
                        pos: 1,
                    });
                    out.push((thread, Vec::new()));
                }
                _ => {}
            },
            Some(SchemaNode::String { exact }) => {
                if b == b'"' {
                    thread.stack.push(JsonFrame::String {
                        exact: exact.map(|s| s.into_bytes()),
                        matched: 0,
                        escape: StrEscape::None,
                        utf8: Utf8Step::Ready,
                        raw_utf8_buf: [0; 4],
                        raw_utf8_len: 0,
                    });
                    out.push((thread, Vec::new()));
                }
            }
            Some(SchemaNode::Number {
                integer_only,
                exact_choices,
            }) => {
                if let Some(stage) = step_number_byte(
                    NumStage::Start,
                    b,
                    integer_only,
                    &[],
                    exact_choices.as_deref(),
                ) {
                    thread.stack.push(JsonFrame::Number {
                        integer_only,
                        exact_choices,
                        stage,
                        buf: vec![b],
                    });
                    out.push((thread, Vec::new()));
                }
            }
            Some(SchemaNode::Array { .. }) => {
                if b == b'[' {
                    thread.stack.push(JsonFrame::Array {
                        node: node_opt,
                        count: 0,
                        stage: ArrayStage::AfterOpen,
                    });
                    out.push((thread, Vec::new()));
                }
            }
            Some(SchemaNode::Object { properties, .. }) => {
                if b == b'{' {
                    thread.stack.push(JsonFrame::Object {
                        node: node_opt,
                        seen_props: vec![false; properties.len()],
                        seen_extra_keys: BTreeSet::new(),
                        stage: ObjStage::AfterOpen,
                    });
                    out.push((thread, Vec::new()));
                }
            }
            Some(SchemaNode::Union { .. }) => {
                // Should already have been expanded by `expand_expect_value`.
            }
        }
    }
}

fn pop_completed_frame(thread: &mut SchemaThread) -> Vec<OneOfMarker> {
    thread.stack.pop();
    if thread.stack.is_empty() {
        thread.complete = true;
    }
    let depth = thread.stack.len();
    let mut popped = Vec::new();
    let mut keep = Vec::with_capacity(thread.oneof_stack.len());
    for m in thread.oneof_stack.drain(..) {
        if m.return_depth == depth {
            popped.push(m);
        } else {
            keep.push(m);
        }
    }
    thread.oneof_stack = keep;
    popped
}

fn array_can_add_element(
    count: usize,
    max_items: Option<usize>,
    prefix_len: usize,
    items_after_prefix: bool,
) -> bool {
    if let Some(max) = max_items
        && count >= max
    {
        return false;
    }
    if !items_after_prefix && count >= prefix_len {
        return false;
    }
    true
}

fn array_element_node(count: usize, items: Option<usize>, prefix_items: &[usize]) -> Option<usize> {
    if count < prefix_items.len() {
        Some(prefix_items[count])
    } else {
        items
    }
}

fn object_all_required_seen(
    properties: &[(String, usize)],
    required: &[String],
    seen_props: &[bool],
    seen_extra_keys: &BTreeSet<String>,
) -> bool {
    required.iter().all(|req| {
        if let Some(idx) = properties.iter().position(|(name, _)| name == req) {
            seen_props[idx]
        } else {
            seen_extra_keys.contains(req)
        }
    })
}

fn is_json_ws(b: u8) -> bool {
    matches!(b, b' ' | b'\t' | b'\n' | b'\r')
}

fn kmp_advance_byte(pattern: &[u8], mut matched: usize, byte: u8) -> usize {
    if pattern.is_empty() {
        return 0;
    }
    while matched > 0 && pattern[matched] != byte {
        // Recompute fallback over small framing marker slice cleanly without extra allocation.
        let suffix = &pattern[..matched];
        matched = (1..matched)
            .rev()
            .find(|&len| suffix[suffix.len() - len..] == pattern[..len])
            .unwrap_or(0);
    }
    if pattern[matched] == byte {
        matched += 1;
    }
    matched
}

fn step_number_int_stage(stage: NumStage, b: u8, integer_only: bool) -> Option<NumStage> {
    match (stage, b) {
        (NumStage::Start, b'-') => Some(NumStage::Minus),
        (NumStage::Start | NumStage::Minus, b'0') => Some(NumStage::Zero),
        (NumStage::Start | NumStage::Minus | NumStage::IntDigits, b'1'..=b'9') => {
            Some(NumStage::IntDigits)
        }
        (NumStage::IntDigits, b'0') => Some(NumStage::IntDigits),
        (NumStage::Zero | NumStage::IntDigits, b'.') if !integer_only => Some(NumStage::Dot),
        (NumStage::Zero | NumStage::IntDigits, b'e' | b'E') if !integer_only => {
            Some(NumStage::ExpSignOrDigit)
        }
        _ => None,
    }
}

fn step_number_frac_or_exp_stage(stage: NumStage, b: u8) -> Option<NumStage> {
    match (stage, b) {
        (NumStage::Dot, b'0'..=b'9') => Some(NumStage::FracDigits),
        (NumStage::FracDigits, b'0'..=b'9') => Some(NumStage::FracDigits),
        (NumStage::FracDigits, b'e' | b'E') => Some(NumStage::ExpSignOrDigit),
        (NumStage::ExpSignOrDigit, b'+' | b'-') => Some(NumStage::ExpDigitRequired),
        (
            NumStage::ExpSignOrDigit | NumStage::ExpDigitRequired | NumStage::ExpDigits,
            b'0'..=b'9',
        ) => Some(NumStage::ExpDigits),
        _ => None,
    }
}

fn step_number_byte(
    stage: NumStage,
    b: u8,
    integer_only: bool,
    buf: &[u8],
    exact_choices: Option<&[String]>,
) -> Option<NumStage> {
    let next = match stage {
        NumStage::Start | NumStage::Minus | NumStage::Zero | NumStage::IntDigits => {
            step_number_int_stage(stage, b, integer_only)
        }
        _ => step_number_frac_or_exp_stage(stage, b),
    }?;
    if let Some(choices) = exact_choices {
        let mut candidate = Vec::with_capacity(buf.len() + 1);
        candidate.extend_from_slice(buf);
        candidate.push(b);
        if !choices.iter().any(|c| c.as_bytes().starts_with(&candidate)) {
            return None;
        }
    }
    Some(next)
}

fn number_matches_exact(buf: &[u8], exact_choices: Option<&[String]>) -> bool {
    let Some(choices) = exact_choices else {
        return true;
    };
    choices.iter().any(|c| c.as_bytes() == buf)
}

/// Steps one byte inside a JSON string (`Some(true)` = closing `"` accepted).
#[allow(clippy::too_many_arguments)]
fn step_json_string_byte(
    b: u8,
    exact: Option<&[u8]>,
    matched: &mut usize,
    escape: &mut StrEscape,
    utf8: &mut Utf8Step,
    raw_utf8_buf: &mut [u8; 4],
    raw_utf8_len: &mut u8,
) -> Option<bool> {
    if *escape != StrEscape::None {
        return step_escape_byte(b, escape, |decoded_bytes| {
            if let Some(target) = exact {
                if !target[*matched..].starts_with(decoded_bytes) {
                    return false;
                }
                *matched += decoded_bytes.len();
            }
            true
        })
        .then_some(false);
    }

    if !utf8.is_ready() {
        let next_utf8 = utf8.feed(b)?;
        raw_utf8_buf[*raw_utf8_len as usize] = b;
        *raw_utf8_len += 1;
        *utf8 = next_utf8;
        if let Some(target) = exact {
            let chunk = &raw_utf8_buf[..*raw_utf8_len as usize];
            if utf8.is_ready() {
                if !target[*matched..].starts_with(chunk) {
                    return None;
                }
                *matched += chunk.len();
                *raw_utf8_len = 0;
            }
        } else if utf8.is_ready() {
            *raw_utf8_len = 0;
        }
        return Some(false);
    }

    if b == b'"' {
        if let Some(target) = exact
            && *matched != target.len()
        {
            return None;
        }
        return Some(true);
    }
    if b == b'\\' {
        *escape = StrEscape::Backslash;
        return Some(false);
    }
    if b < 0x20 {
        return None;
    }
    let next_utf8 = utf8.feed(b)?;
    if next_utf8.is_ready() {
        if let Some(target) = exact {
            if target.get(*matched) != Some(&b) {
                return None;
            }
            *matched += 1;
        }
    } else {
        raw_utf8_buf[0] = b;
        *raw_utf8_len = 1;
        *utf8 = next_utf8;
    }
    Some(false)
}

#[allow(clippy::too_many_arguments)]
fn step_object_key_byte(
    b: u8,
    key_bytes: &mut Vec<u8>,
    escape: &mut StrEscape,
    utf8: &mut Utf8Step,
    raw_utf8_buf: &mut [u8; 4],
    raw_utf8_len: &mut u8,
    properties: &[(String, usize)],
    seen_props: &[bool],
    seen_extra_keys: &BTreeSet<String>,
    additional: &AdditionalProps,
) -> Option<bool> {
    let key_prefix_ok = |bytes: &[u8]| -> bool {
        if *additional != AdditionalProps::Forbid {
            return true;
        }
        properties
            .iter()
            .enumerate()
            .any(|(i, (name, _))| !seen_props[i] && name.as_bytes().starts_with(bytes))
    };

    if *escape != StrEscape::None {
        return step_escape_byte(b, escape, |decoded_bytes| {
            key_bytes.extend_from_slice(decoded_bytes);
            key_prefix_ok(key_bytes)
        })
        .then_some(false);
    }

    if !utf8.is_ready() {
        let next_utf8 = utf8.feed(b)?;
        raw_utf8_buf[*raw_utf8_len as usize] = b;
        *raw_utf8_len += 1;
        *utf8 = next_utf8;
        if utf8.is_ready() {
            key_bytes.extend_from_slice(&raw_utf8_buf[..*raw_utf8_len as usize]);
            *raw_utf8_len = 0;
            if !key_prefix_ok(key_bytes) {
                return None;
            }
        }
        return Some(false);
    }

    if b == b'"' {
        let Ok(key_str) = std::str::from_utf8(key_bytes) else {
            return None;
        };
        if let Some(idx) = properties.iter().position(|(name, _)| name == key_str) {
            return (!seen_props[idx]).then_some(true);
        }
        return (*additional != AdditionalProps::Forbid && !seen_extra_keys.contains(key_str))
            .then_some(true);
    }
    if b == b'\\' {
        *escape = StrEscape::Backslash;
        return Some(false);
    }
    if b < 0x20 {
        return None;
    }
    let next_utf8 = utf8.feed(b)?;
    if next_utf8.is_ready() {
        key_bytes.push(b);
        if !key_prefix_ok(key_bytes) {
            return None;
        }
    } else {
        raw_utf8_buf[0] = b;
        *raw_utf8_len = 1;
        *utf8 = next_utf8;
    }
    Some(false)
}

fn step_escape_byte(b: u8, escape: &mut StrEscape, on_decoded: impl FnOnce(&[u8]) -> bool) -> bool {
    match *escape {
        StrEscape::None => false,
        StrEscape::Backslash => {
            let decoded: Option<u8> = match b {
                b'"' => Some(b'"'),
                b'\\' => Some(b'\\'),
                b'/' => Some(b'/'),
                b'b' => Some(0x08),
                b'f' => Some(0x0C),
                b'n' => Some(b'\n'),
                b'r' => Some(b'\r'),
                b't' => Some(b'\t'),
                b'u' => {
                    *escape = StrEscape::Hex(0, 0);
                    return true;
                }
                _ => None,
            };
            let Some(ch) = decoded else {
                return false;
            };
            *escape = StrEscape::None;
            on_decoded(&[ch])
        }
        StrEscape::Hex(count, acc) => {
            let Some(digit) = hex_val(b) else {
                return false;
            };
            let next_acc = (acc << 4) | u16::from(digit);
            if count < 3 {
                *escape = StrEscape::Hex(count + 1, next_acc);
                true
            } else {
                *escape = StrEscape::None;
                if (0xD800..=0xDFFF).contains(&next_acc) {
                    // Surrogates require UTF-16 pairing; allow raw escaped \uXXXX cleanly for unconstrained strings.
                    let mut buf = [0u8; 4];
                    let _ = &mut buf;
                    // Reject unmatched surrogate inside exact matchers only via `\u` bypass check:
                    // For arbitrary strings `\uD800` could pair next; accept decoded 3 bytes for non-exact!
                    return on_decoded(&[]);
                }
                let Some(ch) = char::from_u32(u32::from(next_acc)) else {
                    return false;
                };
                let mut utf8_buf = [0u8; 4];
                let s = ch.encode_utf8(&mut utf8_buf);
                on_decoded(s.as_bytes())
            }
        }
    }
}

fn hex_val(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

fn fill_trie_bitmask<S: Clone>(
    pieces: &VocabPieces,
    mask: &mut LogitBitmask,
    init_state: S,
    step_byte: &mut impl FnMut(&mut S, u8) -> bool,
) {
    let mut stack: Vec<(u32, S)> = vec![(0, init_state)];
    while let Some((node_idx, mut state)) = stack.pop() {
        let node = &pieces.trie_nodes[node_idx as usize];
        if node.token_len > 0 && node_idx != 0 {
            let start = node.token_start as usize;
            let end = start + node.token_len as usize;
            for &tok_id in &pieces.trie_terminals[start..end] {
                mask.set(tok_id, true);
            }
        }
        let edge_start = node.child_start as usize;
        let edge_end = edge_start + node.child_len as usize;
        let edges = &pieces.trie_edges[edge_start..edge_end];
        if let Some((&(last_byte, last_node), rest)) = edges.split_last() {
            for &(byte, next_node) in rest {
                let mut next_state = state.clone();
                if step_byte(&mut next_state, byte) {
                    stack.push((next_node, next_state));
                }
            }
            if step_byte(&mut state, last_byte) {
                stack.push((last_node, state));
            }
        }
    }
}

fn tag_has_unique_lead(tag: &[u8]) -> bool {
    tag.first().is_some_and(|lead| !tag[1..].contains(lead))
}

fn unique_lead_suffix(tag: &[u8], matched: usize) -> Option<(u8, &[u8])> {
    if matched >= tag.len() || (matched > 0 && !tag_has_unique_lead(tag)) {
        return None;
    }
    let suffix = if matched > 0 { &tag[matched..] } else { &[] };
    Some((tag[0], suffix))
}

fn fill_words_and_residual<S: Clone>(
    pieces: &VocabPieces,
    words: &[u32],
    tokens: &[u32],
    mask: &mut LogitBitmask,
    init_state: &S,
    step_byte: &mut impl FnMut(&mut S, u8) -> bool,
) {
    mask.or_words(words);
    for &tok_id in tokens {
        let idx = tok_id as usize;
        if idx >= mask.vocab {
            continue;
        }
        let mut state = init_state.clone();
        if pieces.bytes[idx].iter().all(|&b| step_byte(&mut state, b)) {
            mask.set(tok_id, true);
        }
    }
}

fn fill_words_and_residual_with_suffix<S: Clone>(
    pieces: &VocabPieces,
    words: &[u32],
    tokens: &[u32],
    suffix: &[u8],
    mask: &mut LogitBitmask,
    init_state: &S,
    step_byte: &mut impl FnMut(&mut S, u8) -> bool,
) {
    fill_words_and_residual(pieces, words, tokens, mask, init_state, step_byte);
    if suffix.is_empty() {
        return;
    }
    let mut suffix_toks = Vec::new();
    pieces.collect_prefix_tokens(suffix, &mut suffix_toks);
    for tok_id in suffix_toks {
        let idx = tok_id as usize;
        if idx >= mask.vocab {
            continue;
        }
        mask.set(tok_id, false);
        let mut state = init_state.clone();
        if pieces.bytes[idx].iter().all(|&b| step_byte(&mut state, b)) {
            mask.set(tok_id, true);
        }
    }
}

/// Maximum cached state bitmasks per matcher (`64 * ceil(262144 / 32) * 4 = 2,097,152 B`
/// at `vocab = 262,144`, verified with `math-ledger`).
const BITMASK_CACHE_CAP: usize = 64;

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct JsonMaskKey {
    threads: Vec<SchemaThread>,
    oneof_group_id: Option<u64>,
}

impl JsonMaskKey {
    fn from_state(state: &JsonEngineState) -> Self {
        let oneof_group_id = state
            .threads
            .iter()
            .any(|t| !t.oneof_stack.is_empty())
            .then_some(state.next_group_id);
        Self {
            threads: state.threads.clone(),
            oneof_group_id,
        }
    }
}

#[derive(Clone, Debug)]
struct BitmaskCache<K> {
    entries: HashMap<K, (usize, Arc<[u32]>)>,
    order: VecDeque<K>,
    #[cfg(test)]
    hits: usize,
    #[cfg(test)]
    misses: usize,
}

impl<K> Default for BitmaskCache<K> {
    fn default() -> Self {
        Self {
            entries: HashMap::new(),
            order: VecDeque::new(),
            #[cfg(test)]
            hits: 0,
            #[cfg(test)]
            misses: 0,
        }
    }
}

impl<K: Clone + Eq + Hash> BitmaskCache<K> {
    fn copy_hit(&mut self, key: &K, mask: &mut LogitBitmask) -> bool {
        if let Some((vocab, words)) = self.entries.get(key)
            && *vocab == mask.vocab
            && words.len() == mask.words.len()
        {
            mask.words.copy_from_slice(words);
            #[cfg(test)]
            {
                self.hits += 1;
            }
            return true;
        }
        #[cfg(test)]
        {
            self.misses += 1;
        }
        false
    }

    fn insert(&mut self, key: K, mask: &LogitBitmask) {
        let value = (mask.vocab, Arc::<[u32]>::from(mask.words.as_slice()));
        match self.entries.entry(key) {
            std::collections::hash_map::Entry::Occupied(mut e) => {
                e.insert(value);
            }
            std::collections::hash_map::Entry::Vacant(e) => {
                let order_key = e.key().clone();
                e.insert(value);
                if self.entries.len() > BITMASK_CACHE_CAP
                    && let Some(oldest) = self.order.pop_front()
                {
                    self.entries.remove(&oldest);
                }
                self.order.push_back(order_key);
            }
        }
    }
}

/// [`ConstraintMatcher`] enforcing a compiled JSON Schema (plus optional leading reasoning block).
#[derive(Clone, Debug)]
pub struct JsonSchemaMatcher {
    pieces: Arc<VocabPieces>,
    eos_token_id: u32,
    eos_tokens: HashSet<u32>,
    state: JsonEngineState,
    initial: JsonEngineState,
    checkpoints: Vec<JsonEngineState>,
    mask_cache: BitmaskCache<JsonMaskKey>,
}

impl JsonSchemaMatcher {
    pub fn new(
        schema: &Value,
        pieces: Arc<VocabPieces>,
        eos_token_id: u32,
    ) -> Result<Self, ConstraintError> {
        let mut eos_set = HashSet::new();
        eos_set.insert(eos_token_id);
        Self::new_with_preamble(
            schema,
            pieces,
            eos_token_id,
            eos_set,
            ReasoningPreamble::default(),
        )
    }

    pub fn new_with_preamble(
        schema: &Value,
        pieces: Arc<VocabPieces>,
        eos_token_id: u32,
        eos_tokens: HashSet<u32>,
        preamble: ReasoningPreamble,
    ) -> Result<Self, ConstraintError> {
        let program = Arc::new(SchemaProgram::compile(schema)?);
        let initial = JsonEngineState::new(program, preamble);
        Ok(Self {
            pieces,
            eos_token_id,
            eos_tokens,
            state: initial.clone(),
            initial,
            checkpoints: Vec::new(),
            mask_cache: BitmaskCache::default(),
        })
    }

    pub fn is_complete(&self) -> bool {
        self.state.is_complete()
    }
}

impl ConstraintMatcher for JsonSchemaMatcher {
    fn fill_bitmask(&mut self, mask: &mut LogitBitmask) -> Result<(), ConstraintError> {
        let key = JsonMaskKey::from_state(&self.state);
        if self.mask_cache.copy_hit(&key, mask) {
            return Ok(());
        }
        mask.clear();
        let can_eos = self.state.can_finish_eos();
        if can_eos {
            mask.set(self.eos_token_id, true);
        }
        let in_reasoning = self.state.allows_reasoning_special();
        for &(special_id, ref content) in &self.pieces.special_tokens {
            if self.eos_tokens.contains(&special_id) {
                continue;
            }
            if content == self.state.preamble_cfg.close_marker.as_slice()
                || content == self.state.preamble_cfg.open_marker.as_slice()
            {
                if self.state.step_bytes(content).is_some() {
                    mask.set(special_id, true);
                }
            } else if in_reasoning {
                mask.set(special_id, true);
            }
        }
        if !self.state.try_fill_fast_bitmask(&self.pieces, mask) {
            fill_trie_bitmask(&self.pieces, mask, self.state.clone(), &mut |st, byte| {
                st.step_one_byte(byte)
            });
        }
        self.mask_cache.insert(key, mask);
        Ok(())
    }

    fn accept_token(&mut self, token_id: u32) -> Result<bool, ConstraintError> {
        let idx = token_id as usize;
        if idx >= self.pieces.bytes.len() {
            return Err(ConstraintError(format!(
                "token {token_id} out of vocabulary range {}",
                self.pieces.bytes.len()
            )));
        }
        if self.pieces.is_special[idx] {
            if let Some((_, content)) = self
                .pieces
                .special_tokens
                .iter()
                .find(|(id, _)| *id == token_id)
            {
                if content == self.state.preamble_cfg.close_marker.as_slice()
                    || content == self.state.preamble_cfg.open_marker.as_slice()
                {
                    let Some(next) = self.state.step_bytes(content) else {
                        return Err(ConstraintError(format!(
                            "special token {token_id} violates JSON schema preamble"
                        )));
                    };
                    self.state = next;
                    return Ok(self.state.is_complete());
                }
                if self.state.allows_reasoning_special() && !self.eos_tokens.contains(&token_id) {
                    return Ok(false);
                }
            }
            return Err(ConstraintError(format!(
                "special token {token_id} disallowed inside JSON schema output"
            )));
        }

        let piece = &self.pieces.bytes[idx];
        let Some(next) = self.state.step_bytes(piece) else {
            return Err(ConstraintError(format!(
                "token {token_id} ({:?}) violates JSON schema constraint",
                String::from_utf8_lossy(piece)
            )));
        };
        self.state = next;
        Ok(self.state.is_complete())
    }

    fn checkpoint(&mut self) -> Result<(), ConstraintError> {
        self.checkpoints.push(self.state.clone());
        Ok(())
    }

    fn rollback(&mut self, depth: usize) -> Result<(), ConstraintError> {
        if depth == 0 {
            return Ok(());
        }
        if depth > self.checkpoints.len() {
            return Err(ConstraintError(format!(
                "JsonSchemaMatcher rollback depth {depth} exceeds stack {}",
                self.checkpoints.len()
            )));
        }
        let target = self.checkpoints.len() - depth;
        self.state = self.checkpoints[target].clone();
        self.checkpoints.truncate(target);
        Ok(())
    }

    fn reset(&mut self) {
        self.state = self.initial.clone();
    }
}

#[derive(Clone, Debug)]
struct CompiledTool {
    name: String,
    params_program: Arc<SchemaProgram>,
    param_is_string: Vec<bool>,
    prop_index: BTreeMap<String, usize>,
    required: Vec<String>,
    additional: AdditionalProps,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
enum TagValueMode {
    RawString {
        exact: Option<Vec<u8>>,
        matched: usize,
        utf8: Utf8Step,
        close_tag: &'static [u8],
        close_matched: usize,
        /// Pending optional `\n` or prefix before `close_tag`.
        raw_utf8_len: u8,
        need_leading_nl_check: bool,
    },
    Json {
        engine: Box<JsonEngineState>,
    },
    ColonBraceVal {
        stack: Vec<ColonFrame>,
        expect_value_ws: Option<Option<usize>>,
        complete: bool,
        oneof_stack: Vec<OneOfMarker>,
    },
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
enum ColonFrame {
    Null {
        pos: u8,
    },
    Bool {
        target_true: bool,
        pos: u8,
    },
    DelimString {
        exact: Option<Vec<u8>>,
        matched: usize,
        utf8: Utf8Step,
        raw_utf8_buf: [u8; 4],
        raw_utf8_len: u8,
        close_pos: usize,
        pending_buf: [u8; 5], // `<|"|>` is 5 bytes!
        pending_len: u8,
    },
    Number {
        integer_only: bool,
        exact_choices: Option<Vec<String>>,
        stage: NumStage,
        buf: Vec<u8>,
    },
    Array {
        node: Option<usize>,
        count: usize,
        stage: ArrayStage,
    },
    Object {
        node: Option<usize>,
        seen_props: Vec<bool>,
        seen_extra_keys: BTreeSet<String>,
        stage: ColonObjStage,
    },
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
enum ColonObjStage {
    AfterOpen,
    BareKey {
        bytes: Vec<u8>,
    },
    QuotedKey {
        bytes: Vec<u8>,
        utf8: Utf8Step,
        close_pos: usize,
        pending_buf: [u8; 5],
        pending_len: u8,
    },
    AfterKey {
        prop_match: Option<usize>,
        required_extra_name: Option<String>,
    },
    AfterColon {
        prop_match: Option<usize>,
    },
    AfterValue,
    AfterComma,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
enum ToolCallThread {
    Preamble(PreambleStage),
    /// Reasoning wait for a Mistral call envelope. `[TOOL_CALLS]` ends reasoning
    /// directly, just as `[/THINK]` does, so both markers advance side by side.
    MistralWait {
        close_matched: usize,
        call_matched: usize,
    },
    BeforeOpenWs {
        allow_ws: bool,
        matched: usize,
    },
    JsonEnvelopeBody {
        engine: JsonEngineState,
        close_pos: usize,
        closing: bool,
        done: bool,
    },
    XmlFuncPickName {
        name_buf: Vec<u8>,
    },
    XmlFuncAfterName {
        tool_idx: usize,
        saw_tag_end: bool,
    },
    XmlFuncBodyWs {
        tool_idx: usize,
        seen_props: Vec<bool>,
        seen_extra: BTreeSet<String>,
    },
    XmlFuncTag {
        tool_idx: usize,
        seen_props: Vec<bool>,
        seen_extra: BTreeSet<String>,
        buf: Vec<u8>,
    },
    XmlFuncParamKey {
        tool_idx: usize,
        seen_props: Vec<bool>,
        seen_extra: BTreeSet<String>,
        key_buf: Vec<u8>,
    },
    XmlFuncParamLeadingNl {
        tool_idx: usize,
        seen_props: Vec<bool>,
        seen_extra: BTreeSet<String>,
        param_idx: Option<usize>,
        param_node: Option<usize>,
        is_str: bool,
    },
    XmlFuncParamValue {
        tool_idx: usize,
        seen_props: Vec<bool>,
        seen_extra: BTreeSet<String>,
        mode: TagValueMode,
    },
    XmlFuncParamCloseTrailing {
        tool_idx: usize,
        seen_props: Vec<bool>,
        seen_extra: BTreeSet<String>,
        pos: usize,
    },
    XmlFuncClose {
        pos: usize,
    },
    XmlPairsPickName {
        buf: Vec<u8>,
    },
    XmlPairsBody {
        tool_idx: usize,
        seen_props: Vec<bool>,
        seen_extra: BTreeSet<String>,
        stage: XmlPairsStage,
    },
    ColonPickName {
        name_buf: Vec<u8>,
    },
    ColonBody {
        tool_idx: usize,
        seen_props: Vec<bool>,
        seen_extra: BTreeSet<String>,
        obj_stage: ColonObjStage,
        active_val: Option<TagValueMode>,
    },
    ColonClose {
        pos: usize,
    },
    MistralName {
        name_buf: Vec<u8>,
    },
    MistralArgs {
        engine: JsonEngineState,
        next_open_matched: usize,
    },
    Complete,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
enum XmlPairsStage {
    AfterToolName {
        buf: Vec<u8>,
    },
    InKey {
        key_buf: Vec<u8>,
        match_close: usize,
    },
    WaitArgValueOpen {
        key: String,
        param_idx: Option<usize>,
        param_node: Option<usize>,
        is_str: bool,
        pos: usize,
    },
    InValue {
        mode: TagValueMode,
    },
    AfterValueWs {
        close_pos: usize,
    },
}

#[derive(Clone, Debug)]
struct ToolCallEngine {
    grammar: CallGrammar,
    preamble: Arc<ReasoningPreamble>,
    tools: Arc<[CompiledTool]>,
    threads: Vec<ToolCallThread>,
    next_group_id: u64,
}

enum FastMaskKind<'a> {
    AllExcept { delim: u8, suffix: &'a [u8] },
    Utf8Except { delim: u8, suffix: &'a [u8] },
    PlainJsonString,
    PlainXmlKey,
}

const COLON_QUOTE: &[u8] = b"<|\"|>";

/// Enters the reasoning wait state. Mistral emits `[TOOL_CALLS]` without a
/// closing marker, and its marker ends reasoning as `[/THINK]` does.
fn wait_close_thread(grammar: CallGrammar) -> ToolCallThread {
    if matches!(grammar, CallGrammar::MistralArgs) {
        ToolCallThread::MistralWait {
            close_matched: 0,
            call_matched: 0,
        }
    } else {
        ToolCallThread::Preamble(PreambleStage::WaitClose { matched: 0 })
    }
}

fn compile_tools(
    tools_spec: &[ToolSpec],
    named: Option<&str>,
) -> Result<Vec<CompiledTool>, ConstraintError> {
    if tools_spec.is_empty() {
        return Err(ConstraintError(
            "tool_choice requires non-empty tools list".to_string(),
        ));
    }
    let schemas_helper = ToolSchemas::from_tools(tools_spec);
    let mut selected = Vec::new();
    for tool in tools_spec {
        let def = tool.0.get("function").unwrap_or(&tool.0);
        let Some(name) = def.get("name").and_then(Value::as_str) else {
            continue;
        };
        if let Some(target) = named
            && name != target
        {
            continue;
        }
        let params_val = def
            .get("parameters")
            .or_else(|| def.get("input_schema"))
            .cloned()
            .unwrap_or_else(|| serde_json::json!({"type": "object"}));
        let program = Arc::new(SchemaProgram::compile(&params_val)?);
        let (properties, required, additional) = match program.node(program.root_node()) {
            SchemaNode::Object {
                properties,
                required,
                additional,
            } => (properties.clone(), required.clone(), additional.clone()),
            SchemaNode::Any => (Vec::new(), Vec::new(), AdditionalProps::AllowAny),
            _ => {
                return Err(ConstraintError(format!(
                    "tool `{name}` parameters schema must describe an object"
                )));
            }
        };
        let mut prop_index = BTreeMap::new();
        let mut param_is_string = Vec::with_capacity(properties.len());
        for (i, (k, _)) in properties.iter().enumerate() {
            prop_index.insert(k.clone(), i);
            param_is_string.push(schemas_helper.is_string(name, k));
        }
        selected.push(CompiledTool {
            name: name.to_string(),
            params_program: program,
            param_is_string,
            prop_index,
            required,
            additional,
        });
    }
    if let Some(target) = named
        && selected.is_empty()
    {
        return Err(ConstraintError(format!(
            "tool_choice references unknown function `{target}`"
        )));
    }
    if selected.is_empty() {
        return Err(ConstraintError(
            "tools must define at least one valid function".to_string(),
        ));
    }
    Ok(selected)
}

impl ToolCallEngine {
    fn new(
        tools_spec: &[ToolSpec],
        named: Option<&str>,
        grammar: CallGrammar,
        preamble: ReasoningPreamble,
    ) -> Result<Self, ConstraintError> {
        if matches!(grammar, CallGrammar::Disabled) {
            return Err(ConstraintError(
                "tool_choice requires tool calling support, which this model's chat protocol disables"
                    .to_string(),
            ));
        }
        if matches!(grammar, CallGrammar::AtemFunction) {
            return Err(ConstraintError(
                "tool_choice constraints are not supported for the ATEM tool protocol".to_string(),
            ));
        }
        let selected = compile_tools(tools_spec, named)?;

        let mut threads = Vec::new();
        if preamble.start_in_reasoning {
            threads.push(wait_close_thread(grammar));
        } else {
            if preamble.allow_optional_open {
                threads.push(ToolCallThread::Preamble(PreambleStage::OptionalOpen {
                    pos: 0,
                }));
            }
            threads.push(ToolCallThread::BeforeOpenWs {
                allow_ws: true,
                matched: 0,
            });
        }

        Ok(Self {
            grammar,
            preamble: Arc::new(preamble),
            tools: Arc::from(selected),
            threads,
            next_group_id: 1,
        })
    }

    fn fast_mask_kind(&self) -> Option<FastMaskKind<'_>> {
        let [t] = self.threads.as_slice() else {
            return None;
        };
        match t {
            ToolCallThread::Preamble(PreambleStage::WaitClose { matched }) => {
                unique_lead_suffix(self.preamble.close_marker.as_slice(), *matched)
                    .map(|(delim, suffix)| FastMaskKind::AllExcept { delim, suffix })
            }
            ToolCallThread::MistralWait {
                close_matched: 0,
                call_matched: 0,
            } => {
                let close = self.preamble.close_marker.as_slice();
                let open = self.call_open_bytes();
                (!close.is_empty() && !open.is_empty() && close[0] == open[0]).then_some(
                    FastMaskKind::AllExcept {
                        delim: close[0],
                        suffix: &[],
                    },
                )
            }
            ToolCallThread::XmlFuncParamKey { tool_idx, .. }
                if self.tools[*tool_idx].additional != AdditionalProps::Forbid =>
            {
                Some(FastMaskKind::PlainXmlKey)
            }
            ToolCallThread::XmlFuncParamValue {
                mode:
                    TagValueMode::RawString {
                        exact: None,
                        utf8: Utf8Step::Ready,
                        close_tag,
                        close_matched,
                        ..
                    },
                ..
            }
            | ToolCallThread::XmlPairsBody {
                stage:
                    XmlPairsStage::InValue {
                        mode:
                            TagValueMode::RawString {
                                exact: None,
                                utf8: Utf8Step::Ready,
                                close_tag,
                                close_matched,
                                ..
                            },
                    },
                ..
            } => unique_lead_suffix(close_tag, *close_matched)
                .map(|(delim, suffix)| FastMaskKind::Utf8Except { delim, suffix }),
            ToolCallThread::ColonBody {
                active_val:
                    Some(TagValueMode::ColonBraceVal {
                        stack,
                        expect_value_ws: None,
                        complete: false,
                        ..
                    }),
                ..
            } if matches!(
                stack.last(),
                Some(ColonFrame::DelimString {
                    exact: None,
                    utf8: Utf8Step::Ready,
                    close_pos,
                    pending_len,
                    ..
                }) if (5..10).contains(close_pos) && (*pending_len as usize) == close_pos - 5
            ) =>
            {
                debug_assert!(tag_has_unique_lead(COLON_QUOTE));
                let Some(ColonFrame::DelimString { close_pos, .. }) = stack.last() else {
                    unreachable!("matched DelimString");
                };
                unique_lead_suffix(COLON_QUOTE, *close_pos - 5)
                    .map(|(delim, suffix)| FastMaskKind::Utf8Except { delim, suffix })
            }
            ToolCallThread::JsonEnvelopeBody {
                engine,
                closing: false,
                ..
            }
            | ToolCallThread::MistralArgs {
                engine,
                next_open_matched: 0,
            } if !engine.is_complete()
                && (engine.is_unconstrained_json_string()
                    || engine.is_unconstrained_json_open_key()) =>
            {
                Some(FastMaskKind::PlainJsonString)
            }
            ToolCallThread::XmlFuncParamValue {
                mode: TagValueMode::Json { engine },
                ..
            }
            | ToolCallThread::XmlPairsBody {
                stage:
                    XmlPairsStage::InValue {
                        mode: TagValueMode::Json { engine },
                    },
                ..
            } if !engine.is_complete()
                && (engine.is_unconstrained_json_string()
                    || engine.is_unconstrained_json_open_key()) =>
            {
                Some(FastMaskKind::PlainJsonString)
            }
            _ => None,
        }
    }

    fn try_fill_fast_bitmask(&self, pieces: &VocabPieces, mask: &mut LogitBitmask) -> bool {
        let Some(kind) = self.fast_mask_kind() else {
            return false;
        };
        match kind {
            FastMaskKind::AllExcept { delim, suffix } => {
                let part = pieces.delimiter_partition(delim);
                fill_words_and_residual_with_suffix(
                    pieces,
                    &part.safe_all_words,
                    &part.residual_tokens,
                    suffix,
                    mask,
                    self,
                    &mut |eng, byte| eng.step_one_byte(byte),
                );
            }
            FastMaskKind::Utf8Except { delim, suffix } => {
                let part = pieces.delimiter_partition(delim);
                fill_words_and_residual_with_suffix(
                    pieces,
                    &part.safe_utf8_words,
                    &part.residual_tokens,
                    suffix,
                    mask,
                    self,
                    &mut |eng, byte| eng.step_one_byte(byte),
                );
            }
            FastMaskKind::PlainJsonString => {
                fill_words_and_residual(
                    pieces,
                    &pieces.plain_json_string_words,
                    &pieces.non_plain_json_tokens,
                    mask,
                    self,
                    &mut |eng, byte| eng.step_one_byte(byte),
                );
            }
            FastMaskKind::PlainXmlKey => {
                fill_words_and_residual(
                    pieces,
                    &pieces.plain_xml_key_words,
                    &pieces.xml_key_gt_tokens,
                    mask,
                    self,
                    &mut |eng, byte| eng.step_one_byte(byte),
                );
            }
        }
        true
    }

    fn is_complete(&self) -> bool {
        self.threads.iter().any(|t| {
            matches!(t, ToolCallThread::Complete)
                || matches!(
                    t,
                    ToolCallThread::MistralArgs {
                        engine,
                        next_open_matched: 0
                    } if engine.is_complete()
                )
        })
    }

    fn allows_reasoning_special(&self) -> bool {
        self.threads.iter().any(|t| {
            matches!(
                t,
                ToolCallThread::Preamble(PreambleStage::WaitClose { .. })
                    | ToolCallThread::MistralWait { .. }
            )
        })
    }

    /// Whether a completed constraint must terminate generation now. Mistral calls
    /// have no closing marker: a balanced argument object is a valid stopping
    /// point, but whitespace or another `[TOOL_CALLS]` call may still follow
    /// until EOS.
    fn is_terminal(&self) -> bool {
        !matches!(self.grammar, CallGrammar::MistralArgs) && self.is_complete()
    }

    fn call_open_bytes(&self) -> &'static [u8] {
        match self.grammar {
            CallGrammar::XmlFunction | CallGrammar::XmlArgPairs => b"<tool_call>",
            CallGrammar::ColonBrace => b"<|tool_call>call:",
            CallGrammar::JsonEnvelope { open, .. } => open.as_bytes(),
            CallGrammar::MistralArgs => b"[TOOL_CALLS]",
            CallGrammar::AtemFunction => b"<atem:function_calls>",
            CallGrammar::Disabled => b"",
        }
    }

    fn json_envelope_schema(&self) -> Result<Arc<SchemaProgram>, ConstraintError> {
        let mut variants = Vec::new();
        for t in self.tools.iter() {
            let params_json = serde_json::json!({ "type": "object" });
            let _ = params_json;
            // Construct merged schema directly from compiled tool program nodes for speed & exactness.
            variants.push((t.name.clone(), Arc::clone(&t.params_program)));
        }
        // Build combined program where each tool maps to either `"args"` or `"arguments"`.
        let mut nodes = Vec::new();
        let mut branches = Vec::new();
        for (name, prog) in variants {
            let offset = nodes.len();
            nodes.extend(
                prog.nodes
                    .iter()
                    .cloned()
                    .map(|n| offset_schema_node(n, offset)),
            );
            let param_root = prog.root + offset;
            let name_node = push_node(&mut nodes, SchemaNode::String { exact: Some(name) });
            for arg_key in ["args", "arguments"] {
                let obj_node = push_node(
                    &mut nodes,
                    SchemaNode::Object {
                        properties: vec![
                            ("name".to_string(), name_node),
                            (arg_key.to_string(), param_root),
                        ],
                        required: vec!["name".to_string(), arg_key.to_string()],
                        additional: AdditionalProps::Forbid,
                    },
                );
                branches.push(obj_node);
            }
        }
        let root = if branches.len() == 1 {
            branches[0]
        } else {
            push_node(
                &mut nodes,
                SchemaNode::Union {
                    branches,
                    exclusive: false,
                },
            )
        };
        Ok(Arc::new(SchemaProgram { nodes, root }))
    }

    fn enter_open_body(&mut self) -> ToolCallThread {
        match self.grammar {
            CallGrammar::JsonEnvelope { .. } => {
                let program = self
                    .json_envelope_schema()
                    .unwrap_or_else(|_| Arc::clone(&self.tools[0].params_program));
                ToolCallThread::JsonEnvelopeBody {
                    engine: JsonEngineState::new(program, ReasoningPreamble::default()),
                    close_pos: 0,
                    closing: false,
                    done: false,
                }
            }
            CallGrammar::XmlFunction => ToolCallThread::XmlFuncAfterName {
                tool_idx: usize::MAX, // sentinel: wait optional ws + <function=
                saw_tag_end: false,
            },
            CallGrammar::XmlArgPairs => ToolCallThread::XmlPairsPickName { buf: Vec::new() },
            CallGrammar::ColonBrace => ToolCallThread::ColonPickName {
                name_buf: Vec::new(),
            },
            CallGrammar::MistralArgs => ToolCallThread::MistralName {
                name_buf: Vec::new(),
            },
            CallGrammar::AtemFunction => ToolCallThread::Complete,
            CallGrammar::Disabled => ToolCallThread::Complete,
        }
    }

    fn step_bytes(&self, bytes: &[u8]) -> Option<Self> {
        let mut next = self.clone();
        for &b in bytes {
            if !next.step_one_byte(b) {
                return None;
            }
        }
        Some(next)
    }

    fn step_one_byte(&mut self, b: u8) -> bool {
        let old = std::mem::take(&mut self.threads);
        let mut out = Vec::new();
        for thread in old {
            self.step_thread(thread, b, &mut out);
        }
        if out.is_empty() {
            return false;
        }
        for t in out {
            if !self.threads.contains(&t) {
                self.threads.push(t);
            }
        }
        true
    }

    fn step_thread(&mut self, thread: ToolCallThread, b: u8, out: &mut Vec<ToolCallThread>) {
        match thread {
            ToolCallThread::MistralWait { .. }
            | ToolCallThread::MistralName { .. }
            | ToolCallThread::MistralArgs { .. } => self.step_mistral_thread(thread, b, out),
            ToolCallThread::Complete => {
                if is_json_ws(b) {
                    out.push(ToolCallThread::Complete);
                }
            }
            ToolCallThread::Preamble(PreambleStage::WaitClose { matched }) => {
                let marker = &self.preamble.close_marker;
                let next_matched = kmp_advance_byte(marker, matched, b);
                if next_matched == marker.len() {
                    out.push(ToolCallThread::BeforeOpenWs {
                        allow_ws: true,
                        matched: 0,
                    });
                } else {
                    out.push(ToolCallThread::Preamble(PreambleStage::WaitClose {
                        matched: next_matched,
                    }));
                }
            }
            ToolCallThread::Preamble(PreambleStage::OptionalOpen { pos }) => {
                let open = &self.preamble.open_marker;
                if pos < open.len() && b == open[pos] {
                    if pos + 1 == open.len() {
                        out.push(wait_close_thread(self.grammar));
                    } else {
                        out.push(ToolCallThread::Preamble(PreambleStage::OptionalOpen {
                            pos: pos + 1,
                        }));
                    }
                }
            }
            ToolCallThread::Preamble(_) => {}
            ToolCallThread::BeforeOpenWs { allow_ws, matched } => {
                if allow_ws && matched == 0 && is_json_ws(b) {
                    out.push(ToolCallThread::BeforeOpenWs {
                        allow_ws: true,
                        matched: 0,
                    });
                    return;
                }
                let open = self.call_open_bytes();
                if matched < open.len() && b == open[matched] {
                    if matched + 1 == open.len() {
                        let next_body = self.enter_open_body();
                        out.push(next_body);
                    } else {
                        out.push(ToolCallThread::BeforeOpenWs {
                            allow_ws: false,
                            matched: matched + 1,
                        });
                    }
                }
            }
            ToolCallThread::JsonEnvelopeBody { .. } => {
                self.step_json_envelope_thread(thread, b, out)
            }
            ToolCallThread::XmlFuncAfterName { .. }
            | ToolCallThread::XmlFuncPickName { .. }
            | ToolCallThread::XmlFuncBodyWs { .. }
            | ToolCallThread::XmlFuncTag { .. }
            | ToolCallThread::XmlFuncParamKey { .. }
            | ToolCallThread::XmlFuncParamLeadingNl { .. }
            | ToolCallThread::XmlFuncParamValue { .. }
            | ToolCallThread::XmlFuncParamCloseTrailing { .. }
            | ToolCallThread::XmlFuncClose { .. } => self.step_xml_func_thread(thread, b, out),
            ToolCallThread::XmlPairsPickName { .. } | ToolCallThread::XmlPairsBody { .. } => {
                self.step_xml_pairs_thread(thread, b, out)
            }
            ToolCallThread::ColonPickName { .. }
            | ToolCallThread::ColonBody { .. }
            | ToolCallThread::ColonClose { .. } => self.step_colon_thread(thread, b, out),
        }
    }

    fn step_mistral_thread(
        &mut self,
        thread: ToolCallThread,
        b: u8,
        out: &mut Vec<ToolCallThread>,
    ) {
        match thread {
            ToolCallThread::MistralWait {
                close_matched,
                call_matched,
            } => {
                let close = self.preamble.close_marker.as_slice();
                let next_close = kmp_advance_byte(close, close_matched, b);
                if !close.is_empty() && next_close == close.len() {
                    out.push(ToolCallThread::BeforeOpenWs {
                        allow_ws: true,
                        matched: 0,
                    });
                    return;
                }
                let open = self.call_open_bytes();
                let next_call = kmp_advance_byte(open, call_matched, b);
                if !open.is_empty() && next_call == open.len() {
                    out.push(ToolCallThread::MistralName {
                        name_buf: Vec::new(),
                    });
                    return;
                }
                out.push(ToolCallThread::MistralWait {
                    close_matched: next_close,
                    call_matched: next_call,
                });
            }
            ToolCallThread::MistralName { mut name_buf } => {
                name_buf.push(b);
                const ARGS: &[u8] = b"[ARGS]";
                let mut still_a_name = false;
                for tool in self.tools.iter() {
                    let name = tool.name.as_bytes();
                    if name_buf.len() <= name.len() {
                        if name.starts_with(&name_buf) {
                            still_a_name = true;
                        }
                        continue;
                    }
                    let Some(rest) = name_buf.strip_prefix(name) else {
                        continue;
                    };
                    if rest == ARGS {
                        out.push(ToolCallThread::MistralArgs {
                            engine: JsonEngineState::new(
                                Arc::clone(&tool.params_program),
                                ReasoningPreamble::default(),
                            ),
                            next_open_matched: 0,
                        });
                    } else if ARGS.starts_with(rest) {
                        still_a_name = true;
                    }
                }
                if still_a_name {
                    out.push(ToolCallThread::MistralName { name_buf });
                }
            }
            ToolCallThread::MistralArgs {
                mut engine,
                next_open_matched,
            } => {
                if engine.is_complete() {
                    if is_json_ws(b) && next_open_matched == 0 {
                        out.push(ToolCallThread::MistralArgs {
                            engine,
                            next_open_matched: 0,
                        });
                        return;
                    }
                    const OPEN: &[u8] = b"[TOOL_CALLS]";
                    if next_open_matched < OPEN.len() && b == OPEN[next_open_matched] {
                        if next_open_matched + 1 == OPEN.len() {
                            out.push(ToolCallThread::MistralName {
                                name_buf: Vec::new(),
                            });
                        } else {
                            out.push(ToolCallThread::MistralArgs {
                                engine,
                                next_open_matched: next_open_matched + 1,
                            });
                        }
                    }
                    return;
                }
                if engine.step_one_byte(b) {
                    out.push(ToolCallThread::MistralArgs {
                        engine,
                        next_open_matched: 0,
                    });
                }
            }
            _ => {}
        }
    }

    fn step_json_envelope_thread(
        &mut self,
        thread: ToolCallThread,
        b: u8,
        out: &mut Vec<ToolCallThread>,
    ) {
        let ToolCallThread::JsonEnvelopeBody {
            mut engine,
            mut close_pos,
            closing,
            done: _,
        } = thread
        else {
            return;
        };
        let close = match self.grammar {
            CallGrammar::JsonEnvelope { close, .. } => close.as_bytes(),
            _ => b"",
        };
        if closing {
            if close_pos < close.len() && b == close[close_pos] {
                close_pos += 1;
                if close_pos == close.len() {
                    out.push(ToolCallThread::Complete);
                } else {
                    out.push(ToolCallThread::JsonEnvelopeBody {
                        engine,
                        close_pos,
                        closing: true,
                        done: false,
                    });
                }
            }
            return;
        }
        if engine.is_complete() {
            if is_json_ws(b) {
                out.push(ToolCallThread::JsonEnvelopeBody {
                    engine,
                    close_pos: 0,
                    closing: false,
                    done: false,
                });
                return;
            }
            if !close.is_empty() && b == close[0] {
                if close.len() == 1 {
                    out.push(ToolCallThread::Complete);
                } else {
                    out.push(ToolCallThread::JsonEnvelopeBody {
                        engine,
                        close_pos: 1,
                        closing: true,
                        done: false,
                    });
                }
            }
            return;
        }
        if engine.step_one_byte(b) {
            out.push(ToolCallThread::JsonEnvelopeBody {
                engine,
                close_pos: 0,
                closing: false,
                done: false,
            });
        }
    }

    // XmlFunction framing: `\s*<function=NAME>\s*(<parameter=KEY>\nVAL\n</parameter>\s*)*</function>\s*</tool_call>`
    fn step_xml_func_thread(
        &mut self,
        thread: ToolCallThread,
        b: u8,
        out: &mut Vec<ToolCallThread>,
    ) {
        match thread {
            ToolCallThread::XmlFuncAfterName { .. } => {
                self.step_xml_func_after_name(thread, b, out)
            }
            ToolCallThread::XmlFuncPickName { mut name_buf } => {
                if b == b'>' {
                    let Ok(name) = std::str::from_utf8(&name_buf) else {
                        return;
                    };
                    if let Some(idx) = self.tools.iter().position(|t| t.name == name) {
                        out.push(ToolCallThread::XmlFuncAfterName {
                            tool_idx: idx,
                            saw_tag_end: true,
                        });
                    }
                    return;
                }
                name_buf.push(b);
                if self
                    .tools
                    .iter()
                    .any(|t| t.name.as_bytes().starts_with(&name_buf))
                {
                    out.push(ToolCallThread::XmlFuncPickName { name_buf });
                }
            }
            ToolCallThread::XmlFuncBodyWs {
                tool_idx,
                seen_props,
                seen_extra,
            } => {
                if is_json_ws(b) {
                    out.push(ToolCallThread::XmlFuncBodyWs {
                        tool_idx,
                        seen_props,
                        seen_extra,
                    });
                } else if b == b'<' {
                    out.push(ToolCallThread::XmlFuncTag {
                        tool_idx,
                        seen_props,
                        seen_extra,
                        buf: vec![b],
                    });
                }
            }
            ToolCallThread::XmlFuncTag { .. } => self.step_xml_func_tag(thread, b, out),
            ToolCallThread::XmlFuncParamKey { .. } => self.step_xml_func_param_key(thread, b, out),
            ToolCallThread::XmlFuncParamLeadingNl {
                tool_idx,
                seen_props,
                seen_extra,
                param_idx: _,
                param_node,
                is_str,
            } => {
                if b == b'\n' {
                    let mode =
                        self.start_xml_param_value(tool_idx, param_node, is_str, b"</parameter>");
                    out.push(ToolCallThread::XmlFuncParamValue {
                        tool_idx,
                        seen_props,
                        seen_extra,
                        mode,
                    });
                }
            }
            ToolCallThread::XmlFuncParamValue { .. } => {
                self.step_xml_func_param_value(thread, b, out)
            }
            ToolCallThread::XmlFuncParamCloseTrailing {
                tool_idx,
                seen_props,
                seen_extra,
                mut pos,
            } => {
                const P_CLOSE: &[u8] = b"</parameter>";
                if pos < P_CLOSE.len() && b == P_CLOSE[pos] {
                    pos += 1;
                    if pos == P_CLOSE.len() {
                        out.push(ToolCallThread::XmlFuncBodyWs {
                            tool_idx,
                            seen_props,
                            seen_extra,
                        });
                    } else {
                        out.push(ToolCallThread::XmlFuncParamCloseTrailing {
                            tool_idx,
                            seen_props,
                            seen_extra,
                            pos,
                        });
                    }
                }
            }
            ToolCallThread::XmlFuncClose { mut pos } => {
                const TAIL: &[u8] = b"</tool_call>";
                if pos == 0 && is_json_ws(b) {
                    out.push(ToolCallThread::XmlFuncClose { pos: 0 });
                    return;
                }
                if pos < TAIL.len() && b == TAIL[pos] {
                    pos += 1;
                    if pos == TAIL.len() {
                        out.push(ToolCallThread::Complete);
                    } else {
                        out.push(ToolCallThread::XmlFuncClose { pos });
                    }
                }
            }
            _ => {}
        }
    }

    fn step_xml_func_after_name(
        &mut self,
        thread: ToolCallThread,
        b: u8,
        out: &mut Vec<ToolCallThread>,
    ) {
        let ToolCallThread::XmlFuncAfterName {
            tool_idx,
            saw_tag_end,
        } = thread
        else {
            return;
        };
        if tool_idx == usize::MAX {
            // Wait for `\s*<function=` encoded cleanly via tag buffer in XmlFuncTag sentinel
            if is_json_ws(b) {
                out.push(ToolCallThread::XmlFuncAfterName {
                    tool_idx,
                    saw_tag_end,
                });
            } else if b == b'<' {
                out.push(ToolCallThread::XmlFuncTag {
                    tool_idx: usize::MAX,
                    seen_props: Vec::new(),
                    seen_extra: BTreeSet::new(),
                    buf: vec![b],
                });
            }
            return;
        }
        if !saw_tag_end {
            return;
        }
        if is_json_ws(b) {
            out.push(ToolCallThread::XmlFuncBodyWs {
                tool_idx,
                seen_props: vec![false; self.tools[tool_idx].prop_index.len()],
                seen_extra: BTreeSet::new(),
            });
        } else if b == b'<' {
            let seen_props = vec![false; self.tools[tool_idx].prop_index.len()];
            out.push(ToolCallThread::XmlFuncTag {
                tool_idx,
                seen_props,
                seen_extra: BTreeSet::new(),
                buf: vec![b],
            });
        }
    }

    fn step_xml_func_tag(&mut self, thread: ToolCallThread, b: u8, out: &mut Vec<ToolCallThread>) {
        let ToolCallThread::XmlFuncTag {
            tool_idx,
            seen_props,
            seen_extra,
            mut buf,
        } = thread
        else {
            return;
        };
        buf.push(b);
        if tool_idx == usize::MAX {
            const OPEN: &[u8] = b"<function=";
            if buf == OPEN {
                out.push(ToolCallThread::XmlFuncPickName {
                    name_buf: Vec::new(),
                });
            } else if OPEN.starts_with(&buf) {
                out.push(ToolCallThread::XmlFuncTag {
                    tool_idx,
                    seen_props,
                    seen_extra,
                    buf,
                });
            }
            return;
        }
        const P_OPEN: &[u8] = b"<parameter=";
        const F_CLOSE: &[u8] = b"</function>";
        let tool = &self.tools[tool_idx];
        let more_params =
            tool.additional != AdditionalProps::Forbid || seen_props.iter().any(|&s| !s);
        let all_req = xml_all_required_seen(tool, &seen_props, &seen_extra);

        if more_params && buf == P_OPEN {
            out.push(ToolCallThread::XmlFuncParamKey {
                tool_idx,
                seen_props,
                seen_extra,
                key_buf: Vec::new(),
            });
            return;
        }
        if all_req && buf == F_CLOSE {
            out.push(ToolCallThread::XmlFuncClose { pos: 0 });
            return;
        }
        if (more_params && P_OPEN.starts_with(&buf)) || (all_req && F_CLOSE.starts_with(&buf)) {
            out.push(ToolCallThread::XmlFuncTag {
                tool_idx,
                seen_props,
                seen_extra,
                buf,
            });
        }
    }

    fn step_xml_func_param_key(
        &mut self,
        thread: ToolCallThread,
        b: u8,
        out: &mut Vec<ToolCallThread>,
    ) {
        let ToolCallThread::XmlFuncParamKey {
            tool_idx,
            mut seen_props,
            mut seen_extra,
            mut key_buf,
        } = thread
        else {
            return;
        };
        let tool = &self.tools[tool_idx];
        if b == b'>' {
            let Ok(key_str) = std::str::from_utf8(&key_buf) else {
                return;
            };
            if key_str.is_empty()
                || key_str.chars().any(char::is_whitespace)
                || key_str.contains('<')
            {
                return;
            }
            if let Some(&pidx) = tool.prop_index.get(key_str) {
                if seen_props[pidx] {
                    return;
                }
                seen_props[pidx] = true;
                let pnode = match tool.params_program.node(tool.params_program.root_node()) {
                    SchemaNode::Object { properties, .. } => Some(properties[pidx].1),
                    _ => None,
                };
                out.push(ToolCallThread::XmlFuncParamLeadingNl {
                    tool_idx,
                    seen_props,
                    seen_extra,
                    param_idx: Some(pidx),
                    param_node: pnode,
                    is_str: tool.param_is_string[pidx],
                });
            } else if tool.additional != AdditionalProps::Forbid && !seen_extra.contains(key_str) {
                seen_extra.insert(key_str.to_string());
                let pnode = match &tool.additional {
                    AdditionalProps::AllowAny => None,
                    AdditionalProps::Schema(s) => Some(*s),
                    AdditionalProps::Forbid => return,
                };
                out.push(ToolCallThread::XmlFuncParamLeadingNl {
                    tool_idx,
                    seen_props,
                    seen_extra,
                    param_idx: None,
                    param_node: pnode,
                    is_str: false,
                });
            }
            return;
        }
        key_buf.push(b);
        if b.is_ascii_whitespace() || b == b'<' {
            return;
        }
        let ok = if tool.additional == AdditionalProps::Forbid {
            tool.prop_index
                .iter()
                .any(|(k, &idx)| !seen_props[idx] && k.as_bytes().starts_with(&key_buf))
        } else {
            true
        };
        if ok {
            out.push(ToolCallThread::XmlFuncParamKey {
                tool_idx,
                seen_props,
                seen_extra,
                key_buf,
            });
        }
    }

    fn step_xml_func_param_value(
        &mut self,
        thread: ToolCallThread,
        b: u8,
        out: &mut Vec<ToolCallThread>,
    ) {
        let ToolCallThread::XmlFuncParamValue {
            tool_idx,
            seen_props,
            seen_extra,
            mode,
        } = thread
        else {
            return;
        };
        match mode {
            TagValueMode::RawString { .. } => {
                self.step_xml_func_param_raw(tool_idx, seen_props, seen_extra, mode, b, out)
            }
            TagValueMode::Json { .. } => {
                self.step_xml_func_param_json(tool_idx, seen_props, seen_extra, mode, b, out)
            }
            TagValueMode::ColonBraceVal { .. } => {}
        }
    }

    fn step_xml_func_param_raw(
        &mut self,
        tool_idx: usize,
        seen_props: Vec<bool>,
        seen_extra: BTreeSet<String>,
        mut mode: TagValueMode,
        b: u8,
        out: &mut Vec<ToolCallThread>,
    ) {
        let TagValueMode::RawString {
            exact,
            matched,
            utf8,
            close_tag,
            close_matched,
            ..
        } = &mut mode
        else {
            return;
        };
        if let Some(target) = exact.as_ref() {
            // Inside exact string constant: accept target bytes then optional `\n` + `</parameter>`.
            if *close_matched == 0 && *matched < target.len() && b == target[*matched] {
                *matched += 1;
                out.push(ToolCallThread::XmlFuncParamValue {
                    tool_idx,
                    seen_props,
                    seen_extra,
                    mode,
                });
                return;
            }
            if *matched == target.len() {
                if *close_matched == 0 && b == b'\n' {
                    out.push(ToolCallThread::XmlFuncParamValue {
                        tool_idx,
                        seen_props,
                        seen_extra,
                        mode,
                    });
                    return;
                }
                if *close_matched < close_tag.len() && b == close_tag[*close_matched] {
                    *close_matched += 1;
                    if *close_matched == close_tag.len() {
                        out.push(ToolCallThread::XmlFuncBodyWs {
                            tool_idx,
                            seen_props,
                            seen_extra,
                        });
                    } else {
                        out.push(ToolCallThread::XmlFuncParamValue {
                            tool_idx,
                            seen_props,
                            seen_extra,
                            mode,
                        });
                    }
                }
            }
            return;
        }
        if utf8.is_ready() && *close_matched < close_tag.len() && b == close_tag[*close_matched] {
            *close_matched += 1;
            if *close_matched == close_tag.len() {
                out.push(ToolCallThread::XmlFuncBodyWs {
                    tool_idx,
                    seen_props,
                    seen_extra,
                });
                return;
            }
            out.push(ToolCallThread::XmlFuncParamValue {
                tool_idx,
                seen_props,
                seen_extra,
                mode,
            });
            return;
        }
        // If we had matched partial prefix of close_tag and diverged, reset close_matched via KMP!
        let next_close = kmp_advance_byte(close_tag, *close_matched, b);
        if next_close == close_tag.len() && utf8.is_ready() {
            out.push(ToolCallThread::XmlFuncBodyWs {
                tool_idx,
                seen_props,
                seen_extra,
            });
            return;
        }
        if let Some(next_utf8) = utf8.feed(b) {
            *utf8 = next_utf8;
            *close_matched = if utf8.is_ready() { next_close } else { 0 };
            out.push(ToolCallThread::XmlFuncParamValue {
                tool_idx,
                seen_props,
                seen_extra,
                mode,
            });
        }
    }

    fn step_xml_func_param_json(
        &mut self,
        tool_idx: usize,
        seen_props: Vec<bool>,
        seen_extra: BTreeSet<String>,
        mut mode: TagValueMode,
        b: u8,
        out: &mut Vec<ToolCallThread>,
    ) {
        let TagValueMode::Json { engine } = &mut mode else {
            return;
        };
        if engine.is_complete() {
            if is_json_ws(b) {
                out.push(ToolCallThread::XmlFuncParamValue {
                    tool_idx,
                    seen_props,
                    seen_extra,
                    mode,
                });
                return;
            }
            const P_CLOSE: &[u8] = b"</parameter>";
            if b == P_CLOSE[0] {
                out.push(ToolCallThread::XmlFuncParamCloseTrailing {
                    tool_idx,
                    seen_props,
                    seen_extra,
                    pos: 1,
                });
            }
            return;
        }
        if engine.step_one_byte(b) {
            out.push(ToolCallThread::XmlFuncParamValue {
                tool_idx,
                seen_props,
                seen_extra,
                mode,
            });
        } else if engine.can_finish_eos() && is_json_ws(b) {
            // Wait: top-level JSON number finishing on trailing `\n`!
            // Close any open number frame cleanly into Complete state on whitespace!
            if close_top_level_number_in_engine(engine) {
                out.push(ToolCallThread::XmlFuncParamValue {
                    tool_idx,
                    seen_props,
                    seen_extra,
                    mode,
                });
            }
        } else if engine.can_finish_eos() && b == b'<' && close_top_level_number_in_engine(engine) {
            out.push(ToolCallThread::XmlFuncParamCloseTrailing {
                tool_idx,
                seen_props,
                seen_extra,
                pos: 1,
            });
        }
    }

    fn step_xml_pairs_thread(
        &mut self,
        thread: ToolCallThread,
        b: u8,
        out: &mut Vec<ToolCallThread>,
    ) {
        let ToolCallThread::XmlPairsBody {
            tool_idx,
            seen_props,
            seen_extra,
            stage,
        } = thread
        else {
            self.step_xml_pairs_pick_name(thread, b, out);
            return;
        };
        match stage {
            XmlPairsStage::AfterToolName { .. } => {
                self.step_xml_pairs_after_tool_name(tool_idx, seen_props, seen_extra, stage, b, out)
            }
            XmlPairsStage::InKey { .. } => {
                self.step_xml_pairs_in_key(tool_idx, seen_props, seen_extra, stage, b, out)
            }
            XmlPairsStage::WaitArgValueOpen { .. } => {
                self.step_xml_pairs_wait_open(tool_idx, seen_props, seen_extra, stage, b, out)
            }
            XmlPairsStage::InValue { .. } => {
                self.step_xml_pairs_in_value(tool_idx, seen_props, seen_extra, stage, b, out)
            }
            XmlPairsStage::AfterValueWs { .. } => {
                self.step_xml_pairs_after_value(tool_idx, seen_props, seen_extra, stage, b, out)
            }
        }
    }

    fn step_xml_pairs_pick_name(
        &mut self,
        thread: ToolCallThread,
        b: u8,
        out: &mut Vec<ToolCallThread>,
    ) {
        let ToolCallThread::XmlPairsPickName { mut buf } = thread else {
            return;
        };
        if b == b'<' {
            let Ok(name) = std::str::from_utf8(&buf) else {
                return;
            };
            if let Some(idx) = self.tools.iter().position(|t| t.name == name) {
                out.push(ToolCallThread::XmlPairsBody {
                    tool_idx: idx,
                    seen_props: vec![false; self.tools[idx].prop_index.len()],
                    seen_extra: BTreeSet::new(),
                    stage: XmlPairsStage::AfterToolName { buf: vec![b'<'] },
                });
            }
            return;
        }
        buf.push(b);
        if self
            .tools
            .iter()
            .any(|t| t.name.as_bytes().starts_with(&buf))
        {
            out.push(ToolCallThread::XmlPairsPickName { buf });
        }
    }

    fn step_xml_pairs_after_tool_name(
        &mut self,
        tool_idx: usize,
        mut seen_props: Vec<bool>,
        mut seen_extra: BTreeSet<String>,
        stage: XmlPairsStage,
        b: u8,
        out: &mut Vec<ToolCallThread>,
    ) {
        let tool = &self.tools[tool_idx];
        let more_params =
            tool.additional != AdditionalProps::Forbid || seen_props.iter().any(|&s| !s);
        let all_req = xml_all_required_seen(tool, &seen_props, &seen_extra);
        let _ = (more_params, all_req, &mut seen_props, &mut seen_extra);
        let XmlPairsStage::AfterToolName { mut buf } = stage else {
            return;
        };
        if buf.is_empty() && is_json_ws(b) {
            out.push(ToolCallThread::XmlPairsBody {
                tool_idx,
                seen_props,
                seen_extra,
                stage: XmlPairsStage::AfterToolName { buf },
            });
            return;
        }
        buf.push(b);
        const AK_OPEN: &[u8] = b"<arg_key>";
        const TC_CLOSE: &[u8] = b"</tool_call>";
        if more_params && buf == AK_OPEN {
            out.push(ToolCallThread::XmlPairsBody {
                tool_idx,
                seen_props,
                seen_extra,
                stage: XmlPairsStage::InKey {
                    key_buf: Vec::new(),
                    match_close: 0,
                },
            });
            return;
        }
        if all_req && buf == TC_CLOSE {
            out.push(ToolCallThread::Complete);
            return;
        }
        if (more_params && AK_OPEN.starts_with(&buf)) || (all_req && TC_CLOSE.starts_with(&buf)) {
            out.push(ToolCallThread::XmlPairsBody {
                tool_idx,
                seen_props,
                seen_extra,
                stage: XmlPairsStage::AfterToolName { buf },
            });
        }
    }

    fn step_xml_pairs_in_key(
        &mut self,
        tool_idx: usize,
        seen_props: Vec<bool>,
        seen_extra: BTreeSet<String>,
        stage: XmlPairsStage,
        b: u8,
        out: &mut Vec<ToolCallThread>,
    ) {
        let XmlPairsStage::InKey {
            mut key_buf,
            match_close,
        } = stage
        else {
            return;
        };
        const KEY_CLOSE: &[u8] = b"</arg_key>";
        if match_close > 0 || b == b'<' {
            let next_m = if b == KEY_CLOSE[match_close] {
                match_close + 1
            } else {
                return;
            };
            if next_m == KEY_CLOSE.len() {
                self.finish_xml_pairs_key(tool_idx, seen_props, seen_extra, &key_buf, out);
                return;
            }
            out.push(ToolCallThread::XmlPairsBody {
                tool_idx,
                seen_props,
                seen_extra,
                stage: XmlPairsStage::InKey {
                    key_buf,
                    match_close: next_m,
                },
            });
            return;
        }
        if b < 0x20 || b == b'>' {
            return;
        }
        key_buf.push(b);
        let tool = &self.tools[tool_idx];
        let ok = if tool.additional == AdditionalProps::Forbid {
            tool.prop_index
                .iter()
                .any(|(k, &idx)| !seen_props[idx] && k.as_bytes().starts_with(&key_buf))
        } else {
            true
        };
        if ok {
            out.push(ToolCallThread::XmlPairsBody {
                tool_idx,
                seen_props,
                seen_extra,
                stage: XmlPairsStage::InKey {
                    key_buf,
                    match_close: 0,
                },
            });
        }
    }

    fn finish_xml_pairs_key(
        &self,
        tool_idx: usize,
        mut seen_props: Vec<bool>,
        mut seen_extra: BTreeSet<String>,
        key_buf: &[u8],
        out: &mut Vec<ToolCallThread>,
    ) {
        let Ok(key_str) = std::str::from_utf8(key_buf) else {
            return;
        };
        let tool = &self.tools[tool_idx];
        if let Some(&pidx) = tool.prop_index.get(key_str) {
            if seen_props[pidx] {
                return;
            }
            seen_props[pidx] = true;
            let pnode = match tool.params_program.node(tool.params_program.root_node()) {
                SchemaNode::Object { properties, .. } => Some(properties[pidx].1),
                _ => None,
            };
            out.push(ToolCallThread::XmlPairsBody {
                tool_idx,
                seen_props,
                seen_extra,
                stage: XmlPairsStage::WaitArgValueOpen {
                    key: key_str.to_string(),
                    param_idx: Some(pidx),
                    param_node: pnode,
                    is_str: tool.param_is_string[pidx],
                    pos: 0,
                },
            });
        } else if tool.additional != AdditionalProps::Forbid && !seen_extra.contains(key_str) {
            seen_extra.insert(key_str.to_string());
            let pnode = match &tool.additional {
                AdditionalProps::AllowAny => None,
                AdditionalProps::Schema(s) => Some(*s),
                AdditionalProps::Forbid => return,
            };
            out.push(ToolCallThread::XmlPairsBody {
                tool_idx,
                seen_props,
                seen_extra,
                stage: XmlPairsStage::WaitArgValueOpen {
                    key: key_str.to_string(),
                    param_idx: None,
                    param_node: pnode,
                    is_str: false,
                    pos: 0,
                },
            });
        }
    }

    fn step_xml_pairs_wait_open(
        &mut self,
        tool_idx: usize,
        mut seen_props: Vec<bool>,
        mut seen_extra: BTreeSet<String>,
        stage: XmlPairsStage,
        b: u8,
        out: &mut Vec<ToolCallThread>,
    ) {
        let tool = &self.tools[tool_idx];
        let more_params =
            tool.additional != AdditionalProps::Forbid || seen_props.iter().any(|&s| !s);
        let all_req = xml_all_required_seen(tool, &seen_props, &seen_extra);
        let _ = (more_params, all_req, &mut seen_props, &mut seen_extra);
        let XmlPairsStage::WaitArgValueOpen {
            key: _,
            param_idx: _,
            param_node,
            is_str,
            mut pos,
        } = stage
        else {
            return;
        };
        const OPEN: &[u8] = b"<arg_value>";
        if pos == 0 && is_json_ws(b) {
            out.push(ToolCallThread::XmlPairsBody {
                tool_idx,
                seen_props,
                seen_extra,
                stage: XmlPairsStage::WaitArgValueOpen {
                    key: String::new(),
                    param_idx: None,
                    param_node,
                    is_str,
                    pos: 0,
                },
            });
            return;
        }
        if pos < OPEN.len() && b == OPEN[pos] {
            pos += 1;
            if pos == OPEN.len() {
                let mode =
                    self.start_xml_param_value(tool_idx, param_node, is_str, b"</arg_value>");
                out.push(ToolCallThread::XmlPairsBody {
                    tool_idx,
                    seen_props,
                    seen_extra,
                    stage: XmlPairsStage::InValue { mode },
                });
            } else {
                out.push(ToolCallThread::XmlPairsBody {
                    tool_idx,
                    seen_props,
                    seen_extra,
                    stage: XmlPairsStage::WaitArgValueOpen {
                        key: String::new(),
                        param_idx: None,
                        param_node,
                        is_str,
                        pos,
                    },
                });
            }
        }
    }

    fn step_xml_pairs_in_value(
        &mut self,
        tool_idx: usize,
        seen_props: Vec<bool>,
        seen_extra: BTreeSet<String>,
        stage: XmlPairsStage,
        b: u8,
        out: &mut Vec<ToolCallThread>,
    ) {
        let XmlPairsStage::InValue { mode } = stage else {
            return;
        };
        match mode {
            TagValueMode::RawString { .. } => {
                self.step_xml_pairs_raw_value(tool_idx, seen_props, seen_extra, mode, b, out)
            }
            TagValueMode::Json { .. } => {
                self.step_xml_pairs_json_value(tool_idx, seen_props, seen_extra, mode, b, out)
            }
            TagValueMode::ColonBraceVal { .. } => {}
        }
    }

    fn step_xml_pairs_raw_value(
        &mut self,
        tool_idx: usize,
        seen_props: Vec<bool>,
        seen_extra: BTreeSet<String>,
        mut mode: TagValueMode,
        b: u8,
        out: &mut Vec<ToolCallThread>,
    ) {
        let TagValueMode::RawString {
            exact,
            matched,
            utf8,
            close_tag,
            close_matched,
            ..
        } = &mut mode
        else {
            return;
        };
        if let Some(target) = exact.as_ref() {
            if *close_matched == 0 && *matched < target.len() && b == target[*matched] {
                *matched += 1;
                out.push(ToolCallThread::XmlPairsBody {
                    tool_idx,
                    seen_props,
                    seen_extra,
                    stage: XmlPairsStage::InValue { mode },
                });
                return;
            }
            if *matched == target.len()
                && *close_matched < close_tag.len()
                && b == close_tag[*close_matched]
            {
                *close_matched += 1;
                if *close_matched == close_tag.len() {
                    out.push(ToolCallThread::XmlPairsBody {
                        tool_idx,
                        seen_props,
                        seen_extra,
                        stage: XmlPairsStage::AfterToolName { buf: Vec::new() },
                    });
                } else {
                    out.push(ToolCallThread::XmlPairsBody {
                        tool_idx,
                        seen_props,
                        seen_extra,
                        stage: XmlPairsStage::InValue { mode },
                    });
                }
            }
            return;
        }
        let next_close = kmp_advance_byte(close_tag, *close_matched, b);
        if next_close == close_tag.len() && utf8.is_ready() {
            out.push(ToolCallThread::XmlPairsBody {
                tool_idx,
                seen_props,
                seen_extra,
                stage: XmlPairsStage::AfterToolName { buf: Vec::new() },
            });
            return;
        }
        if let Some(next_utf8) = utf8.feed(b) {
            *utf8 = next_utf8;
            *close_matched = if utf8.is_ready() { next_close } else { 0 };
            out.push(ToolCallThread::XmlPairsBody {
                tool_idx,
                seen_props,
                seen_extra,
                stage: XmlPairsStage::InValue { mode },
            });
        }
    }

    fn step_xml_pairs_json_value(
        &mut self,
        tool_idx: usize,
        seen_props: Vec<bool>,
        seen_extra: BTreeSet<String>,
        mut mode: TagValueMode,
        b: u8,
        out: &mut Vec<ToolCallThread>,
    ) {
        let TagValueMode::Json { engine } = &mut mode else {
            return;
        };
        if engine.is_complete() {
            if is_json_ws(b) {
                out.push(ToolCallThread::XmlPairsBody {
                    tool_idx,
                    seen_props,
                    seen_extra,
                    stage: XmlPairsStage::InValue { mode },
                });
                return;
            }
            if b == b'<' {
                out.push(ToolCallThread::XmlPairsBody {
                    tool_idx,
                    seen_props,
                    seen_extra,
                    stage: XmlPairsStage::AfterValueWs { close_pos: 1 },
                });
            }
            return;
        }
        if engine.step_one_byte(b) {
            out.push(ToolCallThread::XmlPairsBody {
                tool_idx,
                seen_props,
                seen_extra,
                stage: XmlPairsStage::InValue { mode },
            });
        } else if engine.can_finish_eos() && is_json_ws(b) {
            if close_top_level_number_in_engine(engine) {
                out.push(ToolCallThread::XmlPairsBody {
                    tool_idx,
                    seen_props,
                    seen_extra,
                    stage: XmlPairsStage::InValue { mode },
                });
            }
        } else if engine.can_finish_eos() && b == b'<' && close_top_level_number_in_engine(engine) {
            out.push(ToolCallThread::XmlPairsBody {
                tool_idx,
                seen_props,
                seen_extra,
                stage: XmlPairsStage::AfterValueWs { close_pos: 1 },
            });
        }
    }

    fn step_xml_pairs_after_value(
        &mut self,
        tool_idx: usize,
        mut seen_props: Vec<bool>,
        mut seen_extra: BTreeSet<String>,
        stage: XmlPairsStage,
        b: u8,
        out: &mut Vec<ToolCallThread>,
    ) {
        let tool = &self.tools[tool_idx];
        let more_params =
            tool.additional != AdditionalProps::Forbid || seen_props.iter().any(|&s| !s);
        let all_req = xml_all_required_seen(tool, &seen_props, &seen_extra);
        let _ = (more_params, all_req, &mut seen_props, &mut seen_extra);
        let XmlPairsStage::AfterValueWs { mut close_pos } = stage else {
            return;
        };
        const CLOSE: &[u8] = b"</arg_value>";
        if close_pos < CLOSE.len() && b == CLOSE[close_pos] {
            close_pos += 1;
            if close_pos == CLOSE.len() {
                out.push(ToolCallThread::XmlPairsBody {
                    tool_idx,
                    seen_props,
                    seen_extra,
                    stage: XmlPairsStage::AfterToolName { buf: Vec::new() },
                });
            } else {
                out.push(ToolCallThread::XmlPairsBody {
                    tool_idx,
                    seen_props,
                    seen_extra,
                    stage: XmlPairsStage::AfterValueWs { close_pos },
                });
            }
        }
    }

    fn step_colon_thread(&mut self, thread: ToolCallThread, b: u8, out: &mut Vec<ToolCallThread>) {
        let ToolCallThread::ColonBody {
            tool_idx,
            seen_props,
            seen_extra,
            obj_stage,
            active_val,
        } = thread
        else {
            match thread {
                ToolCallThread::ColonPickName { mut name_buf } => {
                    if name_buf.is_empty() && is_json_ws(b) {
                        out.push(ToolCallThread::ColonPickName { name_buf });
                        return;
                    }
                    if b == b'{' {
                        let Ok(name) = std::str::from_utf8(&name_buf) else {
                            return;
                        };
                        if let Some(idx) = self.tools.iter().position(|t| t.name == name) {
                            out.push(ToolCallThread::ColonBody {
                                tool_idx: idx,
                                seen_props: vec![false; self.tools[idx].prop_index.len()],
                                seen_extra: BTreeSet::new(),
                                obj_stage: ColonObjStage::AfterOpen,
                                active_val: None,
                            });
                        }
                        return;
                    }
                    name_buf.push(b);
                    if self
                        .tools
                        .iter()
                        .any(|t| t.name.as_bytes().starts_with(&name_buf))
                    {
                        out.push(ToolCallThread::ColonPickName { name_buf });
                    }
                }
                ToolCallThread::ColonClose { mut pos } => {
                    const CLOSE: &[u8] = b"<tool_call|>";
                    if pos == 0 && is_json_ws(b) {
                        out.push(ToolCallThread::ColonClose { pos: 0 });
                        return;
                    }
                    if pos < CLOSE.len() && b == CLOSE[pos] {
                        pos += 1;
                        if pos == CLOSE.len() {
                            out.push(ToolCallThread::Complete);
                        } else {
                            out.push(ToolCallThread::ColonClose { pos });
                        }
                    }
                }
                _ => {}
            }
            return;
        };
        if let Some(val_mode) = active_val {
            self.step_colon_active_value(
                tool_idx, seen_props, seen_extra, obj_stage, val_mode, b, out,
            );
            return;
        }
        match obj_stage {
            ColonObjStage::AfterOpen => {
                self.step_colon_obj_after_open(tool_idx, seen_props, seen_extra, obj_stage, b, out)
            }
            ColonObjStage::AfterComma => {
                self.step_colon_obj_after_comma(tool_idx, seen_props, seen_extra, obj_stage, b, out)
            }
            ColonObjStage::BareKey { .. } => {
                self.step_colon_obj_bare_key(tool_idx, seen_props, seen_extra, obj_stage, b, out)
            }
            ColonObjStage::QuotedKey { .. } => {
                self.step_colon_obj_quoted_key(tool_idx, seen_props, seen_extra, obj_stage, b, out)
            }
            ColonObjStage::AfterKey { .. } => {
                self.step_colon_obj_after_key(tool_idx, seen_props, seen_extra, obj_stage, b, out)
            }
            ColonObjStage::AfterColon { .. } => {
                self.step_colon_obj_after_colon(tool_idx, seen_props, seen_extra, obj_stage, b, out)
            }
            ColonObjStage::AfterValue => {
                self.step_colon_obj_after_value(tool_idx, seen_props, seen_extra, obj_stage, b, out)
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn step_colon_active_value(
        &mut self,
        tool_idx: usize,
        seen_props: Vec<bool>,
        seen_extra: BTreeSet<String>,
        obj_stage: ColonObjStage,
        mut val_mode: TagValueMode,
        b: u8,
        out: &mut Vec<ToolCallThread>,
    ) {
        let program = Arc::clone(&self.tools[tool_idx].params_program);
        match step_colon_value(&program, &mut self.next_group_id, &mut val_mode, b) {
            ColonValStep::Continue => {
                out.push(ToolCallThread::ColonBody {
                    tool_idx,
                    seen_props,
                    seen_extra,
                    obj_stage,
                    active_val: Some(val_mode),
                });
            }
            ColonValStep::FinishedConsumed => {
                out.push(ToolCallThread::ColonBody {
                    tool_idx,
                    seen_props,
                    seen_extra,
                    obj_stage: ColonObjStage::AfterValue,
                    active_val: None,
                });
            }
            ColonValStep::FinishedWithLookahead => {
                let next_thread = ToolCallThread::ColonBody {
                    tool_idx,
                    seen_props,
                    seen_extra,
                    obj_stage: ColonObjStage::AfterValue,
                    active_val: None,
                };
                self.step_thread(next_thread, b, out);
            }
            ColonValStep::Reject => {}
        }
    }

    fn step_colon_obj_after_open(
        &mut self,
        tool_idx: usize,
        mut seen_props: Vec<bool>,
        mut seen_extra: BTreeSet<String>,
        mut obj_stage: ColonObjStage,
        b: u8,
        out: &mut Vec<ToolCallThread>,
    ) {
        let tool = &self.tools[tool_idx];
        let all_req = xml_all_required_seen(tool, &seen_props, &seen_extra);
        let more_keys =
            tool.additional != AdditionalProps::Forbid || seen_props.iter().any(|&s| !s);
        let _ = (all_req, more_keys, &mut seen_props, &mut seen_extra);
        let ColonObjStage::AfterOpen = &mut obj_stage else {
            return;
        };
        if is_json_ws(b) {
            out.push(ToolCallThread::ColonBody {
                tool_idx,
                seen_props,
                seen_extra,
                obj_stage,
                active_val: None,
            });
            return;
        }
        if b == b'}' && all_req {
            out.push(ToolCallThread::ColonClose { pos: 0 });
            return;
        }
        if more_keys && b == b'<' {
            out.push(ToolCallThread::ColonBody {
                tool_idx,
                seen_props,
                seen_extra,
                obj_stage: ColonObjStage::QuotedKey {
                    bytes: Vec::new(),
                    utf8: Utf8Step::Ready,
                    close_pos: 1,
                    pending_buf: [b'<', 0, 0, 0, 0],
                    pending_len: 1,
                },
                active_val: None,
            });
        } else if more_keys && is_colon_bare_char(b) {
            let key = vec![b];
            let ok = colon_key_prefix_ok(tool, &seen_props, &key);
            if ok {
                out.push(ToolCallThread::ColonBody {
                    tool_idx,
                    seen_props,
                    seen_extra,
                    obj_stage: ColonObjStage::BareKey { bytes: key },
                    active_val: None,
                });
            }
        }
    }

    fn step_colon_obj_after_comma(
        &mut self,
        tool_idx: usize,
        mut seen_props: Vec<bool>,
        mut seen_extra: BTreeSet<String>,
        mut obj_stage: ColonObjStage,
        b: u8,
        out: &mut Vec<ToolCallThread>,
    ) {
        let tool = &self.tools[tool_idx];
        let all_req = xml_all_required_seen(tool, &seen_props, &seen_extra);
        let more_keys =
            tool.additional != AdditionalProps::Forbid || seen_props.iter().any(|&s| !s);
        let _ = (all_req, more_keys, &mut seen_props, &mut seen_extra);
        let ColonObjStage::AfterComma = &mut obj_stage else {
            return;
        };
        if is_json_ws(b) {
            out.push(ToolCallThread::ColonBody {
                tool_idx,
                seen_props,
                seen_extra,
                obj_stage,
                active_val: None,
            });
            return;
        }
        if more_keys && b == b'<' {
            out.push(ToolCallThread::ColonBody {
                tool_idx,
                seen_props,
                seen_extra,
                obj_stage: ColonObjStage::QuotedKey {
                    bytes: Vec::new(),
                    utf8: Utf8Step::Ready,
                    close_pos: 1,
                    pending_buf: [b'<', 0, 0, 0, 0],
                    pending_len: 1,
                },
                active_val: None,
            });
        } else if more_keys && is_colon_bare_char(b) {
            let key = vec![b];
            if colon_key_prefix_ok(tool, &seen_props, &key) {
                out.push(ToolCallThread::ColonBody {
                    tool_idx,
                    seen_props,
                    seen_extra,
                    obj_stage: ColonObjStage::BareKey { bytes: key },
                    active_val: None,
                });
            }
        }
    }

    fn step_colon_obj_bare_key(
        &mut self,
        tool_idx: usize,
        mut seen_props: Vec<bool>,
        mut seen_extra: BTreeSet<String>,
        mut obj_stage: ColonObjStage,
        b: u8,
        out: &mut Vec<ToolCallThread>,
    ) {
        let tool = &self.tools[tool_idx];
        let all_req = xml_all_required_seen(tool, &seen_props, &seen_extra);
        let more_keys =
            tool.additional != AdditionalProps::Forbid || seen_props.iter().any(|&s| !s);
        let _ = (all_req, more_keys, &mut seen_props, &mut seen_extra);
        let ColonObjStage::BareKey { bytes } = &mut obj_stage else {
            return;
        };
        if b == b':' || is_json_ws(b) {
            let Ok(key_str) = std::str::from_utf8(bytes) else {
                return;
            };
            if let Some(&pidx) = tool.prop_index.get(key_str) {
                if seen_props[pidx] {
                    return;
                }
                seen_props[pidx] = true;
                let next_stage = if b == b':' {
                    ColonObjStage::AfterColon {
                        prop_match: Some(pidx),
                    }
                } else {
                    ColonObjStage::AfterKey {
                        prop_match: Some(pidx),
                        required_extra_name: None,
                    }
                };
                out.push(ToolCallThread::ColonBody {
                    tool_idx,
                    seen_props,
                    seen_extra,
                    obj_stage: next_stage,
                    active_val: None,
                });
            } else if tool.additional != AdditionalProps::Forbid && !seen_extra.contains(key_str) {
                seen_extra.insert(key_str.to_string());
                let next_stage = if b == b':' {
                    ColonObjStage::AfterColon { prop_match: None }
                } else {
                    ColonObjStage::AfterKey {
                        prop_match: None,
                        required_extra_name: Some(key_str.to_string()),
                    }
                };
                out.push(ToolCallThread::ColonBody {
                    tool_idx,
                    seen_props,
                    seen_extra,
                    obj_stage: next_stage,
                    active_val: None,
                });
            }
            return;
        }
        if is_colon_bare_char(b) {
            bytes.push(b);
            if colon_key_prefix_ok(tool, &seen_props, bytes) {
                out.push(ToolCallThread::ColonBody {
                    tool_idx,
                    seen_props,
                    seen_extra,
                    obj_stage,
                    active_val: None,
                });
            }
        }
    }

    fn step_colon_obj_quoted_key(
        &mut self,
        tool_idx: usize,
        mut seen_props: Vec<bool>,
        mut seen_extra: BTreeSet<String>,
        mut obj_stage: ColonObjStage,
        b: u8,
        out: &mut Vec<ToolCallThread>,
    ) {
        let tool = &self.tools[tool_idx];
        let all_req = xml_all_required_seen(tool, &seen_props, &seen_extra);
        let more_keys =
            tool.additional != AdditionalProps::Forbid || seen_props.iter().any(|&s| !s);
        let _ = (all_req, more_keys, &mut seen_props, &mut seen_extra);
        let ColonObjStage::QuotedKey {
            bytes,
            utf8,
            close_pos,
            pending_buf,
            pending_len,
        } = &mut obj_stage
        else {
            return;
        };
        // First 5 bytes match `<|"|>` opening quote! Use pending_len before close_pos starts at 5.
        if *close_pos < 5 && bytes.is_empty() && *pending_len < 5 {
            if b == COLON_QUOTE[*close_pos] {
                pending_buf[*close_pos] = b;
                *close_pos += 1;
                *pending_len += 1;
                if *close_pos == 5 {
                    *pending_len = 0;
                    *close_pos = 5; // now in body, close matching at 0..5 -> 10
                }
                out.push(ToolCallThread::ColonBody {
                    tool_idx,
                    seen_props,
                    seen_extra,
                    obj_stage,
                    active_val: None,
                });
            }
            return;
        }
        let matched_close = *close_pos - 5;
        if utf8.is_ready() && b == COLON_QUOTE[matched_close] {
            pending_buf[matched_close] = b;
            *pending_len = (matched_close + 1) as u8;
            *close_pos += 1;
            if *close_pos == 10 {
                let Ok(key_str) = std::str::from_utf8(bytes) else {
                    return;
                };
                if key_str.is_empty() {
                    return;
                }
                if let Some(&pidx) = tool.prop_index.get(key_str) {
                    if seen_props[pidx] {
                        return;
                    }
                    seen_props[pidx] = true;
                    out.push(ToolCallThread::ColonBody {
                        tool_idx,
                        seen_props,
                        seen_extra,
                        obj_stage: ColonObjStage::AfterKey {
                            prop_match: Some(pidx),
                            required_extra_name: None,
                        },
                        active_val: None,
                    });
                } else if tool.additional != AdditionalProps::Forbid
                    && !seen_extra.contains(key_str)
                {
                    seen_extra.insert(key_str.to_string());
                    out.push(ToolCallThread::ColonBody {
                        tool_idx,
                        seen_props,
                        seen_extra,
                        obj_stage: ColonObjStage::AfterKey {
                            prop_match: None,
                            required_extra_name: Some(key_str.to_string()),
                        },
                        active_val: None,
                    });
                }
                return;
            }
            out.push(ToolCallThread::ColonBody {
                tool_idx,
                seen_props,
                seen_extra,
                obj_stage,
                active_val: None,
            });
            return;
        }
        if matched_close > 0 {
            bytes.extend_from_slice(&pending_buf[..matched_close]);
            *pending_len = 0;
            *close_pos = 5;
        }
        if let Some(next_utf8) = utf8.feed(b) {
            *utf8 = next_utf8;
            bytes.push(b);
            if colon_key_prefix_ok(tool, &seen_props, bytes) {
                out.push(ToolCallThread::ColonBody {
                    tool_idx,
                    seen_props,
                    seen_extra,
                    obj_stage,
                    active_val: None,
                });
            }
        }
    }

    fn step_colon_obj_after_key(
        &mut self,
        tool_idx: usize,
        mut seen_props: Vec<bool>,
        mut seen_extra: BTreeSet<String>,
        mut obj_stage: ColonObjStage,
        b: u8,
        out: &mut Vec<ToolCallThread>,
    ) {
        let tool = &self.tools[tool_idx];
        let all_req = xml_all_required_seen(tool, &seen_props, &seen_extra);
        let more_keys =
            tool.additional != AdditionalProps::Forbid || seen_props.iter().any(|&s| !s);
        let _ = (all_req, more_keys, &mut seen_props, &mut seen_extra);
        let ColonObjStage::AfterKey { prop_match, .. } = &mut obj_stage else {
            return;
        };
        if is_json_ws(b) {
            out.push(ToolCallThread::ColonBody {
                tool_idx,
                seen_props,
                seen_extra,
                obj_stage,
                active_val: None,
            });
            return;
        }
        if b == b':' {
            out.push(ToolCallThread::ColonBody {
                tool_idx,
                seen_props,
                seen_extra,
                obj_stage: ColonObjStage::AfterColon {
                    prop_match: *prop_match,
                },
                active_val: None,
            });
        }
    }

    fn step_colon_obj_after_colon(
        &mut self,
        tool_idx: usize,
        mut seen_props: Vec<bool>,
        mut seen_extra: BTreeSet<String>,
        mut obj_stage: ColonObjStage,
        b: u8,
        out: &mut Vec<ToolCallThread>,
    ) {
        let tool = &self.tools[tool_idx];
        let all_req = xml_all_required_seen(tool, &seen_props, &seen_extra);
        let more_keys =
            tool.additional != AdditionalProps::Forbid || seen_props.iter().any(|&s| !s);
        let _ = (all_req, more_keys, &mut seen_props, &mut seen_extra);
        let ColonObjStage::AfterColon { prop_match } = &mut obj_stage else {
            return;
        };
        if is_json_ws(b) {
            out.push(ToolCallThread::ColonBody {
                tool_idx,
                seen_props,
                seen_extra,
                obj_stage,
                active_val: None,
            });
            return;
        }
        let val_node = match *prop_match {
            Some(idx) => match tool.params_program.node(tool.params_program.root_node()) {
                SchemaNode::Object { properties, .. } => Some(properties[idx].1),
                _ => None,
            },
            None => match &tool.additional {
                AdditionalProps::AllowAny => None,
                AdditionalProps::Schema(s) => Some(*s),
                AdditionalProps::Forbid => return,
            },
        };
        let mut val_mode = TagValueMode::ColonBraceVal {
            stack: Vec::new(),
            expect_value_ws: Some(val_node),
            complete: false,
            oneof_stack: Vec::new(),
        };
        let program = Arc::clone(&tool.params_program);
        match step_colon_value(&program, &mut self.next_group_id, &mut val_mode, b) {
            ColonValStep::Continue => {
                out.push(ToolCallThread::ColonBody {
                    tool_idx,
                    seen_props,
                    seen_extra,
                    obj_stage,
                    active_val: Some(val_mode),
                });
            }
            ColonValStep::FinishedConsumed => {
                out.push(ToolCallThread::ColonBody {
                    tool_idx,
                    seen_props,
                    seen_extra,
                    obj_stage: ColonObjStage::AfterValue,
                    active_val: None,
                });
            }
            ColonValStep::FinishedWithLookahead | ColonValStep::Reject => {}
        }
    }

    fn step_colon_obj_after_value(
        &mut self,
        tool_idx: usize,
        mut seen_props: Vec<bool>,
        mut seen_extra: BTreeSet<String>,
        mut obj_stage: ColonObjStage,
        b: u8,
        out: &mut Vec<ToolCallThread>,
    ) {
        let tool = &self.tools[tool_idx];
        let all_req = xml_all_required_seen(tool, &seen_props, &seen_extra);
        let more_keys =
            tool.additional != AdditionalProps::Forbid || seen_props.iter().any(|&s| !s);
        let _ = (all_req, more_keys, &mut seen_props, &mut seen_extra);
        let ColonObjStage::AfterValue = &mut obj_stage else {
            return;
        };
        if is_json_ws(b) {
            out.push(ToolCallThread::ColonBody {
                tool_idx,
                seen_props,
                seen_extra,
                obj_stage,
                active_val: None,
            });
            return;
        }
        if b == b'}' && all_req {
            out.push(ToolCallThread::ColonClose { pos: 0 });
            return;
        }
        if b == b',' && more_keys {
            out.push(ToolCallThread::ColonBody {
                tool_idx,
                seen_props,
                seen_extra,
                obj_stage: ColonObjStage::AfterComma,
                active_val: None,
            });
        }
    }

    fn start_xml_param_value(
        &self,
        tool_idx: usize,
        param_node: Option<usize>,
        is_str: bool,
        close_tag: &'static [u8],
    ) -> TagValueMode {
        let prog = &self.tools[tool_idx].params_program;
        if is_str {
            let exact = match param_node.map(|n| prog.node(n)) {
                Some(SchemaNode::String { exact: Some(s) }) => Some(s.as_bytes().to_vec()),
                _ => None,
            };
            return TagValueMode::RawString {
                exact,
                matched: 0,
                utf8: Utf8Step::Ready,
                close_tag,
                close_matched: 0,
                raw_utf8_len: 0,
                need_leading_nl_check: false,
            };
        }
        let sub_prog = Arc::new(SchemaProgram {
            nodes: prog.nodes.clone(),
            root: param_node.unwrap_or_else(|| {
                // Create synthetic Any node when unconstrained additional property
                prog.root_node()
            }),
        });
        let sub_prog = if param_node.is_none() {
            Arc::new(SchemaProgram {
                nodes: vec![SchemaNode::Any],
                root: 0,
            })
        } else {
            sub_prog
        };
        TagValueMode::Json {
            engine: Box::new(JsonEngineState::new(sub_prog, ReasoningPreamble::default())),
        }
    }
}

fn close_top_level_number_in_engine(engine: &mut JsonEngineState) -> bool {
    let mut kept = Vec::new();
    for mut t in engine.threads.drain(..) {
        if t.preamble == PreambleStage::Body
            && t.stack.len() == 1
            && let Some(JsonFrame::Number {
                stage,
                exact_choices,
                buf,
                ..
            }) = t.stack.last()
            && stage.is_complete()
            && number_matches_exact(buf, exact_choices.as_deref())
        {
            t.stack.clear();
            t.complete = true;
            kept.push(t);
        }
    }
    if kept.is_empty() {
        return false;
    }
    engine.threads = kept;
    engine.can_finish_eos()
}

fn xml_all_required_seen(
    tool: &CompiledTool,
    seen_props: &[bool],
    seen_extra: &BTreeSet<String>,
) -> bool {
    tool.required.iter().all(|req| {
        if let Some(&idx) = tool.prop_index.get(req) {
            seen_props[idx]
        } else {
            seen_extra.contains(req)
        }
    })
}

fn is_colon_bare_char(b: u8) -> bool {
    b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'.')
}

fn colon_key_prefix_ok(tool: &CompiledTool, seen_props: &[bool], key: &[u8]) -> bool {
    if tool.additional != AdditionalProps::Forbid {
        return true;
    }
    tool.prop_index
        .iter()
        .any(|(k, &idx)| !seen_props[idx] && k.as_bytes().starts_with(key))
}

enum ColonValStep {
    Continue,
    FinishedConsumed,
    FinishedWithLookahead,
    Reject,
}

fn colon_pop_frame(stack: &mut Vec<ColonFrame>) -> ColonValStep {
    stack.pop();
    if stack.is_empty() {
        ColonValStep::FinishedConsumed
    } else {
        ColonValStep::Continue
    }
}

fn step_colon_literal(target: &[u8], pos: &mut u8, b: u8) -> Option<bool> {
    if (*pos as usize) < target.len() && b == target[*pos as usize] {
        *pos += 1;
        Some(*pos as usize == target.len())
    } else {
        None
    }
}

#[allow(clippy::too_many_arguments)]
fn step_colon_delim_string(
    exact: &Option<Vec<u8>>,
    matched: &mut usize,
    utf8: &mut Utf8Step,
    raw_utf8_buf: &mut [u8; 4],
    raw_utf8_len: &mut u8,
    close_pos: &mut usize,
    pending_buf: &mut [u8; 5],
    pending_len: &mut u8,
    b: u8,
) -> Option<bool> {
    // Opening `<|"|>` was 1..5 in close_pos (0..4 already matched `<`, leaving close_pos < 5)
    if *close_pos < 5 && *pending_len == 0 && bytes_zero(*matched, *raw_utf8_len) {
        if b == COLON_QUOTE[*close_pos] {
            *close_pos += 1;
            return Some(false);
        }
        return None;
    }
    let cpos = *close_pos - 5;
    if exact.is_none() && utf8.is_ready() && b == COLON_QUOTE[cpos] {
        pending_buf[cpos] = b;
        *pending_len = (cpos + 1) as u8;
        *close_pos += 1;
        return Some(*close_pos == 10);
    }
    if let Some(target) = exact.as_deref()
        && *matched == target.len()
        && utf8.is_ready()
        && b == COLON_QUOTE[cpos]
    {
        *close_pos += 1;
        return Some(*close_pos == 10);
    }
    if cpos > 0 {
        let flushed = &pending_buf[..cpos];
        if let Some(target) = exact.as_deref() {
            if !target[*matched..].starts_with(flushed) {
                return None;
            }
            *matched += flushed.len();
        }
        *pending_len = 0;
        *close_pos = 5;
    }
    let next_utf8 = utf8.feed(b)?;
    if let Some(target) = exact.as_deref() {
        if next_utf8.is_ready() && *raw_utf8_len == 0 {
            if target.get(*matched) != Some(&b) {
                return None;
            }
            *matched += 1;
        } else {
            raw_utf8_buf[*raw_utf8_len as usize] = b;
            *raw_utf8_len += 1;
            *utf8 = next_utf8;
            if utf8.is_ready() {
                let chunk = &raw_utf8_buf[..*raw_utf8_len as usize];
                if !target[*matched..].starts_with(chunk) {
                    return None;
                }
                *matched += chunk.len();
                *raw_utf8_len = 0;
            }
        }
    } else {
        *utf8 = next_utf8;
    }
    Some(false)
}

fn step_colon_array(program: &SchemaProgram, stack: &mut Vec<ColonFrame>, b: u8) -> ColonValStep {
    let Some(ColonFrame::Array { node, count, stage }) = stack.last_mut() else {
        return ColonValStep::Reject;
    };
    let (min_items, max_items, items, prefix_items, items_after_prefix) = match *node {
        None => (0, None, None, &[][..], true),
        Some(n) => match program.node(n) {
            SchemaNode::Array {
                min_items,
                max_items,
                items,
                prefix_items,
                items_after_prefix,
            } => (
                *min_items,
                *max_items,
                *items,
                prefix_items.as_slice(),
                *items_after_prefix,
            ),
            _ => return ColonValStep::Reject,
        },
    };
    if is_json_ws(b) {
        return ColonValStep::Continue;
    }
    match stage {
        ArrayStage::AfterOpen | ArrayStage::AfterValue if b == b']' && *count >= min_items => {
            colon_pop_frame(stack)
        }
        ArrayStage::AfterValue
            if b == b','
                && array_can_add_element(
                    *count,
                    max_items,
                    prefix_items.len(),
                    items_after_prefix,
                ) =>
        {
            *stage = ArrayStage::Comma;
            ColonValStep::Continue
        }
        ArrayStage::AfterOpen
            if array_can_add_element(*count, max_items, prefix_items.len(), items_after_prefix) =>
        {
            let elem_node = array_element_node(*count, items, prefix_items);
            *count += 1;
            *stage = ArrayStage::AfterValue;
            let resolved = unwrap_union_node(program, elem_node, b);
            start_colon_frame(program, stack, resolved, b)
        }
        ArrayStage::Comma => {
            let elem_node = array_element_node(*count, items, prefix_items);
            *count += 1;
            *stage = ArrayStage::AfterValue;
            let resolved = unwrap_union_node(program, elem_node, b);
            start_colon_frame(program, stack, resolved, b)
        }
        _ => ColonValStep::Reject,
    }
}

fn colon_bare_key_prefix_ok(
    bytes: &[u8],
    properties: &[(String, usize)],
    seen_props: &[bool],
    additional: &AdditionalProps,
) -> bool {
    *additional != AdditionalProps::Forbid
        || properties
            .iter()
            .enumerate()
            .any(|(i, (k, _))| !seen_props[i] && k.as_bytes().starts_with(bytes))
}

fn step_colon_object_bare_key(
    properties: &[(String, usize)],
    seen_props: &mut [bool],
    seen_extra_keys: &mut BTreeSet<String>,
    additional: &AdditionalProps,
    stage: &mut ColonObjStage,
    b: u8,
) -> ColonValStep {
    let ColonObjStage::BareKey { bytes } = stage else {
        return ColonValStep::Reject;
    };
    if b == b':' || is_json_ws(b) {
        let Ok(key_str) = std::str::from_utf8(bytes) else {
            return ColonValStep::Reject;
        };
        if let Some(pidx) = properties.iter().position(|(k, _)| k == key_str) {
            if seen_props[pidx] {
                return ColonValStep::Reject;
            }
            seen_props[pidx] = true;
            *stage = if b == b':' {
                ColonObjStage::AfterColon {
                    prop_match: Some(pidx),
                }
            } else {
                ColonObjStage::AfterKey {
                    prop_match: Some(pidx),
                    required_extra_name: None,
                }
            };
            return ColonValStep::Continue;
        }
        if *additional != AdditionalProps::Forbid && !seen_extra_keys.contains(key_str) {
            seen_extra_keys.insert(key_str.to_string());
            *stage = if b == b':' {
                ColonObjStage::AfterColon { prop_match: None }
            } else {
                ColonObjStage::AfterKey {
                    prop_match: None,
                    required_extra_name: Some(key_str.to_string()),
                }
            };
            return ColonValStep::Continue;
        }
        return ColonValStep::Reject;
    }
    if is_colon_bare_char(b) {
        bytes.push(b);
        if !colon_bare_key_prefix_ok(bytes, properties, seen_props, additional) {
            return ColonValStep::Reject;
        }
        return ColonValStep::Continue;
    }
    ColonValStep::Reject
}

fn step_colon_object(program: &SchemaProgram, stack: &mut Vec<ColonFrame>, b: u8) -> ColonValStep {
    let Some(ColonFrame::Object {
        node,
        seen_props,
        seen_extra_keys,
        stage,
    }) = stack.last_mut()
    else {
        return ColonValStep::Reject;
    };
    let (properties, required, additional) = match *node {
        None => (&[][..], &[][..], &AdditionalProps::AllowAny),
        Some(n) => match program.node(n) {
            SchemaNode::Object {
                properties,
                required,
                additional,
            } => (properties.as_slice(), required.as_slice(), additional),
            _ => return ColonValStep::Reject,
        },
    };
    if matches!(stage, ColonObjStage::BareKey { .. }) {
        return step_colon_object_bare_key(
            properties,
            seen_props,
            seen_extra_keys,
            additional,
            stage,
            b,
        );
    }
    if matches!(stage, ColonObjStage::QuotedKey { .. }) {
        return ColonValStep::Reject;
    }
    if is_json_ws(b) {
        return ColonValStep::Continue;
    }
    let all_req = object_all_required_seen(properties, required, seen_props, seen_extra_keys);
    let more_keys = *additional != AdditionalProps::Forbid || seen_props.iter().any(|&s| !s);
    match stage {
        ColonObjStage::AfterOpen | ColonObjStage::AfterValue if b == b'}' && all_req => {
            colon_pop_frame(stack)
        }
        ColonObjStage::AfterValue if b == b',' && more_keys => {
            *stage = ColonObjStage::AfterComma;
            ColonValStep::Continue
        }
        ColonObjStage::AfterOpen | ColonObjStage::AfterComma
            if more_keys && is_colon_bare_char(b) =>
        {
            let key = vec![b];
            if !colon_bare_key_prefix_ok(&key, properties, seen_props, additional) {
                return ColonValStep::Reject;
            }
            *stage = ColonObjStage::BareKey { bytes: key };
            ColonValStep::Continue
        }
        ColonObjStage::AfterKey { prop_match, .. } if b == b':' => {
            *stage = ColonObjStage::AfterColon {
                prop_match: *prop_match,
            };
            ColonValStep::Continue
        }
        ColonObjStage::AfterColon { prop_match } => {
            let val_node = match *prop_match {
                Some(idx) => Some(properties[idx].1),
                None => match additional {
                    AdditionalProps::AllowAny => None,
                    AdditionalProps::Schema(s) => Some(*s),
                    AdditionalProps::Forbid => return ColonValStep::Reject,
                },
            };
            *stage = ColonObjStage::AfterValue;
            let resolved = unwrap_union_node(program, val_node, b);
            start_colon_frame(program, stack, resolved, b)
        }
        _ => ColonValStep::Reject,
    }
}

fn step_colon_value(
    program: &SchemaProgram,
    next_group_id: &mut u64,
    mode: &mut TagValueMode,
    b: u8,
) -> ColonValStep {
    let TagValueMode::ColonBraceVal {
        stack,
        expect_value_ws,
        complete: _,
        oneof_stack: _,
    } = mode
    else {
        return ColonValStep::Reject;
    };
    let _ = next_group_id;

    if let Some(node_opt) = *expect_value_ws {
        if is_json_ws(b) {
            return ColonValStep::Continue;
        }
        *expect_value_ws = None;
        let first_node = unwrap_union_node(program, node_opt, b);
        return start_colon_frame(program, stack, first_node, b);
    }

    let Some(top) = stack.last_mut() else {
        return ColonValStep::Reject;
    };
    match top {
        ColonFrame::Null { pos } => match step_colon_literal(b"null", pos, b) {
            Some(true) => colon_pop_frame(stack),
            Some(false) => ColonValStep::Continue,
            None => ColonValStep::Reject,
        },
        ColonFrame::Bool { target_true, pos } => {
            let target: &[u8] = if *target_true { b"true" } else { b"false" };
            match step_colon_literal(target, pos, b) {
                Some(true) => colon_pop_frame(stack),
                Some(false) => ColonValStep::Continue,
                None => ColonValStep::Reject,
            }
        }
        ColonFrame::DelimString {
            exact,
            matched,
            utf8,
            raw_utf8_buf,
            raw_utf8_len,
            close_pos,
            pending_buf,
            pending_len,
        } => match step_colon_delim_string(
            exact,
            matched,
            utf8,
            raw_utf8_buf,
            raw_utf8_len,
            close_pos,
            pending_buf,
            pending_len,
            b,
        ) {
            None => ColonValStep::Reject,
            Some(true) => colon_pop_frame(stack),
            Some(false) => ColonValStep::Continue,
        },
        ColonFrame::Number {
            integer_only,
            exact_choices,
            stage,
            buf,
        } => {
            if let Some(next_stage) =
                step_number_byte(*stage, b, *integer_only, buf, exact_choices.as_deref())
            {
                *stage = next_stage;
                buf.push(b);
                return ColonValStep::Continue;
            }
            if stage.is_complete() && number_matches_exact(buf, exact_choices.as_deref()) {
                stack.pop();
                if stack.is_empty() {
                    return ColonValStep::FinishedWithLookahead;
                }
                return step_colon_value(program, next_group_id, mode, b);
            }
            ColonValStep::Reject
        }
        ColonFrame::Array { .. } => step_colon_array(program, stack, b),
        ColonFrame::Object { .. } => step_colon_object(program, stack, b),
    }
}

fn bytes_zero(matched: usize, raw_len: u8) -> bool {
    matched == 0 && raw_len == 0
}

fn unwrap_union_node(program: &SchemaProgram, node: Option<usize>, first_b: u8) -> Option<usize> {
    let idx = node?;
    let SchemaNode::Union { branches, .. } = program.node(idx) else {
        return Some(idx);
    };
    branches
        .iter()
        .copied()
        .find(|&b| node_accepts_first_colon_byte(program, b, first_b))
}

fn node_accepts_first_colon_byte(program: &SchemaProgram, idx: usize, b: u8) -> bool {
    match program.node(idx) {
        SchemaNode::Any => true,
        SchemaNode::Null => b == b'n',
        SchemaNode::Bool(Some(true)) => b == b't',
        SchemaNode::Bool(Some(false)) => b == b'f',
        SchemaNode::Bool(None) => b == b't' || b == b'f',
        SchemaNode::Number {
            integer_only,
            exact_choices,
        } => step_number_byte(
            NumStage::Start,
            b,
            *integer_only,
            &[],
            exact_choices.as_deref(),
        )
        .is_some(),
        SchemaNode::String { .. } => b == b'<',
        SchemaNode::Array { .. } => b == b'[',
        SchemaNode::Object { .. } => b == b'{',
        SchemaNode::Union { branches, .. } => branches
            .iter()
            .any(|&sub| node_accepts_first_colon_byte(program, sub, b)),
    }
}

fn delim_string_colon_frame(exact: Option<Vec<u8>>) -> ColonFrame {
    ColonFrame::DelimString {
        exact,
        matched: 0,
        utf8: Utf8Step::Ready,
        raw_utf8_buf: [0; 4],
        raw_utf8_len: 0,
        close_pos: 1,
        pending_buf: [0; 5],
        pending_len: 0,
    }
}

fn push_number_colon_frame(
    stack: &mut Vec<ColonFrame>,
    integer_only: bool,
    exact_choices: Option<Vec<String>>,
    b: u8,
) -> ColonValStep {
    let Some(stage) = step_number_byte(
        NumStage::Start,
        b,
        integer_only,
        &[],
        exact_choices.as_deref(),
    ) else {
        return ColonValStep::Reject;
    };
    stack.push(ColonFrame::Number {
        integer_only,
        exact_choices,
        stage,
        buf: vec![b],
    });
    ColonValStep::Continue
}

fn start_any_colon_frame(stack: &mut Vec<ColonFrame>, b: u8) -> ColonValStep {
    match b {
        b'n' => stack.push(ColonFrame::Null { pos: 1 }),
        b't' => stack.push(ColonFrame::Bool {
            target_true: true,
            pos: 1,
        }),
        b'f' => stack.push(ColonFrame::Bool {
            target_true: false,
            pos: 1,
        }),
        b'<' => stack.push(delim_string_colon_frame(None)),
        b'-' | b'0'..=b'9' => return push_number_colon_frame(stack, false, None, b),
        b'[' => stack.push(ColonFrame::Array {
            node: None,
            count: 0,
            stage: ArrayStage::AfterOpen,
        }),
        b'{' => stack.push(ColonFrame::Object {
            node: None,
            seen_props: Vec::new(),
            seen_extra_keys: BTreeSet::new(),
            stage: ColonObjStage::AfterOpen,
        }),
        _ => return ColonValStep::Reject,
    }
    ColonValStep::Continue
}

fn start_bool_colon_frame(stack: &mut Vec<ColonFrame>, exact: Option<bool>, b: u8) -> ColonValStep {
    match b {
        b't' if exact != Some(false) => stack.push(ColonFrame::Bool {
            target_true: true,
            pos: 1,
        }),
        b'f' if exact != Some(true) => stack.push(ColonFrame::Bool {
            target_true: false,
            pos: 1,
        }),
        _ => return ColonValStep::Reject,
    }
    ColonValStep::Continue
}

fn start_colon_frame(
    program: &SchemaProgram,
    stack: &mut Vec<ColonFrame>,
    node: Option<usize>,
    b: u8,
) -> ColonValStep {
    if stack.len() >= MAX_JSON_NESTING {
        return ColonValStep::Reject;
    }
    let resolved = match node {
        None => SchemaNode::Any,
        Some(idx) => program.node(idx).clone(),
    };
    match resolved {
        SchemaNode::Any => return start_any_colon_frame(stack, b),
        SchemaNode::Null => {
            if b != b'n' {
                return ColonValStep::Reject;
            }
            stack.push(ColonFrame::Null { pos: 1 });
        }
        SchemaNode::Bool(exact) => return start_bool_colon_frame(stack, exact, b),
        SchemaNode::Number {
            integer_only,
            exact_choices,
        } => return push_number_colon_frame(stack, integer_only, exact_choices, b),
        SchemaNode::String { exact } => {
            if b != b'<' {
                return ColonValStep::Reject;
            }
            stack.push(delim_string_colon_frame(exact.map(|s| s.into_bytes())));
        }
        SchemaNode::Array { .. } => {
            if b != b'[' {
                return ColonValStep::Reject;
            }
            stack.push(ColonFrame::Array {
                node,
                count: 0,
                stage: ArrayStage::AfterOpen,
            });
        }
        SchemaNode::Object { properties, .. } => {
            if b != b'{' {
                return ColonValStep::Reject;
            }
            stack.push(ColonFrame::Object {
                node,
                seen_props: vec![false; properties.len()],
                seen_extra_keys: BTreeSet::new(),
                stage: ColonObjStage::AfterOpen,
            });
        }
        SchemaNode::Union { .. } => return ColonValStep::Reject,
    }
    ColonValStep::Continue
}

fn push_node(nodes: &mut Vec<SchemaNode>, node: SchemaNode) -> usize {
    let idx = nodes.len();
    nodes.push(node);
    idx
}

fn offset_schema_node(node: SchemaNode, offset: usize) -> SchemaNode {
    match node {
        SchemaNode::Array {
            items,
            prefix_items,
            items_after_prefix,
            min_items,
            max_items,
        } => SchemaNode::Array {
            items: items.map(|i| i + offset),
            prefix_items: prefix_items.into_iter().map(|i| i + offset).collect(),
            items_after_prefix,
            min_items,
            max_items,
        },
        SchemaNode::Object {
            properties,
            required,
            additional,
        } => SchemaNode::Object {
            properties: properties
                .into_iter()
                .map(|(k, v)| (k, v + offset))
                .collect(),
            required,
            additional: match additional {
                AdditionalProps::Schema(s) => AdditionalProps::Schema(s + offset),
                other => other,
            },
        },
        SchemaNode::Union {
            branches,
            exclusive,
        } => SchemaNode::Union {
            branches: branches.into_iter().map(|i| i + offset).collect(),
            exclusive,
        },
        other => other,
    }
}

/// [`ConstraintMatcher`] forcing a valid model-protocol tool call with schema-checked arguments.
#[derive(Clone, Debug)]
pub struct ToolCallConstraintMatcher {
    pieces: Arc<VocabPieces>,
    eos_token_id: u32,
    eos_tokens: HashSet<u32>,
    engine: ToolCallEngine,
    initial: ToolCallEngine,
    checkpoints: Vec<ToolCallEngine>,
    mask_cache: BitmaskCache<Vec<ToolCallThread>>,
}

impl ToolCallConstraintMatcher {
    pub fn new(
        tools: &[ToolSpec],
        named: Option<&str>,
        grammar: CallGrammar,
        pieces: Arc<VocabPieces>,
        eos_token_id: u32,
        eos_tokens: HashSet<u32>,
        preamble: ReasoningPreamble,
    ) -> Result<Self, ConstraintError> {
        let initial = ToolCallEngine::new(tools, named, grammar, preamble)?;
        Ok(Self {
            pieces,
            eos_token_id,
            eos_tokens,
            engine: initial.clone(),
            initial,
            checkpoints: Vec::new(),
            mask_cache: BitmaskCache::default(),
        })
    }

    pub fn is_complete(&self) -> bool {
        self.engine.is_complete()
    }
}

impl ConstraintMatcher for ToolCallConstraintMatcher {
    fn fill_bitmask(&mut self, mask: &mut LogitBitmask) -> Result<(), ConstraintError> {
        if self.mask_cache.copy_hit(&self.engine.threads, mask) {
            return Ok(());
        }
        mask.clear();
        if self.engine.is_complete() {
            mask.set(self.eos_token_id, true);
        }
        let in_reasoning = self.engine.allows_reasoning_special();
        for &(special_id, ref content) in &self.pieces.special_tokens {
            if self.eos_tokens.contains(&special_id) {
                continue;
            }
            if in_reasoning {
                mask.set(special_id, true);
                continue;
            }
            if self.engine.step_bytes(content).is_some() {
                mask.set(special_id, true);
            }
        }
        if !self.engine.try_fill_fast_bitmask(&self.pieces, mask) {
            fill_trie_bitmask(&self.pieces, mask, self.engine.clone(), &mut |eng, byte| {
                eng.step_one_byte(byte)
            });
        }
        self.mask_cache.insert(self.engine.threads.clone(), mask);
        Ok(())
    }

    fn accept_token(&mut self, token_id: u32) -> Result<bool, ConstraintError> {
        let idx = token_id as usize;
        if idx >= self.pieces.bytes.len() {
            return Err(ConstraintError(format!(
                "token {token_id} out of vocabulary range {}",
                self.pieces.bytes.len()
            )));
        }
        if self.pieces.is_special[idx] {
            if let Some((_, content)) = self
                .pieces
                .special_tokens
                .iter()
                .find(|(id, _)| *id == token_id)
            {
                if let Some(next) = self.engine.step_bytes(content) {
                    self.engine = next;
                    return Ok(self.engine.is_terminal());
                }
                if self.engine.allows_reasoning_special() && !self.eos_tokens.contains(&token_id) {
                    return Ok(false);
                }
            }
            return Err(ConstraintError(format!(
                "special token {token_id} disallowed inside forced tool call"
            )));
        }
        let piece = &self.pieces.bytes[idx];
        let Some(next) = self.engine.step_bytes(piece) else {
            return Err(ConstraintError(format!(
                "token {token_id} ({:?}) violates tool call constraint",
                String::from_utf8_lossy(piece)
            )));
        };
        self.engine = next;
        Ok(self.engine.is_terminal())
    }

    fn checkpoint(&mut self) -> Result<(), ConstraintError> {
        self.checkpoints.push(self.engine.clone());
        Ok(())
    }

    fn rollback(&mut self, depth: usize) -> Result<(), ConstraintError> {
        if depth == 0 {
            return Ok(());
        }
        if depth > self.checkpoints.len() {
            return Err(ConstraintError(format!(
                "ToolCallConstraintMatcher rollback depth {depth} exceeds stack {}",
                self.checkpoints.len()
            )));
        }
        let target = self.checkpoints.len() - depth;
        self.engine = self.checkpoints[target].clone();
        self.checkpoints.truncate(target);
        Ok(())
    }

    fn reset(&mut self) {
        self.engine = self.initial.clone();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct CountingMatcher {
        inner: AllowedTokenSet,
        fill_calls: usize,
        fail_on_fill: Option<String>,
        fail_on_accept: Option<String>,
    }

    impl CountingMatcher {
        fn new(allowed: Vec<u32>, close: Vec<u32>) -> Self {
            Self {
                inner: AllowedTokenSet::new(allowed, close),
                fill_calls: 0,
                fail_on_fill: None,
                fail_on_accept: None,
            }
        }
    }

    impl ConstraintMatcher for CountingMatcher {
        fn fill_bitmask(&mut self, mask: &mut LogitBitmask) -> Result<(), ConstraintError> {
            self.fill_calls += 1;
            if let Some(reason) = &self.fail_on_fill {
                return Err(ConstraintError(reason.clone()));
            }
            self.inner.fill_bitmask(mask)
        }

        fn accept_token(&mut self, token_id: u32) -> Result<bool, ConstraintError> {
            if let Some(reason) = &self.fail_on_accept {
                return Err(ConstraintError(reason.clone()));
            }
            self.inner.accept_token(token_id)
        }

        fn checkpoint(&mut self) -> Result<(), ConstraintError> {
            self.inner.checkpoint()
        }

        fn rollback(&mut self, depth: usize) -> Result<(), ConstraintError> {
            self.inner.rollback(depth)
        }

        fn reset(&mut self) {
            self.inner.reset();
        }
    }

    #[test]
    fn unconstrained_fast_path_performs_zero_matcher_work() {
        let cfg = LazyGrammarConfig::new(100, 99, vec![10, 20]);
        let matcher = CountingMatcher::new(vec![1, 2], vec![3]);
        let mut ctrl = LazyGrammarController::new(cfg, matcher);

        assert_eq!(ctrl.phase(), &GrammarPhase::Unconstrained);
        for tok in [5u32, 6, 7, 10, 8, 9] {
            assert_eq!(ctrl.next_bitmask().unwrap(), None);
            ctrl.accept_token(tok).unwrap();
            assert_eq!(ctrl.phase(), &GrammarPhase::Unconstrained);
        }
        assert_eq!(ctrl.matcher().fill_calls, 0);
    }

    #[test]
    fn kmp_trigger_handles_overlapping_prefixes() {
        // Trigger [10, 10, 20] has lps = [0, 1, 0].
        // Feeding [10, 10, 10, 20] must not miss the match starting at index 1.
        let cfg = LazyGrammarConfig::new(64, 63, vec![10, 10, 20]);
        let matcher = CountingMatcher::new(vec![30, 31], vec![32]);
        let mut ctrl = LazyGrammarController::new(cfg, matcher);

        ctrl.accept_token(10).unwrap();
        assert_eq!(ctrl.kmp_state(), 1);
        assert_eq!(ctrl.phase(), &GrammarPhase::Unconstrained);

        ctrl.accept_token(10).unwrap();
        assert_eq!(ctrl.kmp_state(), 2);
        assert_eq!(ctrl.phase(), &GrammarPhase::Unconstrained);

        // Overlapping prefix token: stays at kmp_state = 2.
        ctrl.accept_token(10).unwrap();
        assert_eq!(ctrl.kmp_state(), 2);
        assert_eq!(ctrl.phase(), &GrammarPhase::Unconstrained);

        // Completes the trigger -> enters Constrained.
        ctrl.accept_token(20).unwrap();
        assert_eq!(ctrl.phase(), &GrammarPhase::Constrained);
        assert_eq!(ctrl.kmp_state(), 0);

        let mask = ctrl.next_bitmask().unwrap().expect("constrained bitmask");
        assert_eq!(ctrl.matcher().fill_calls, 1);
        assert!(mask.is_allowed(30));
        assert!(mask.is_allowed(31));
        assert!(mask.is_allowed(32));
        assert!(!mask.is_allowed(10));

        // Close token returns to Unconstrained for another span.
        ctrl.accept_token(32).unwrap();
        assert_eq!(ctrl.phase(), &GrammarPhase::Unconstrained);
        assert_eq!(ctrl.next_bitmask().unwrap(), None);
        assert_eq!(ctrl.matcher().fill_calls, 1);
    }

    #[test]
    fn bound_token_forces_remaining_trigger_tokens_before_constraining() {
        let cfg = LazyGrammarConfig::new(64, 63, vec![10, 11, 12]).with_bound_token(10);
        let matcher = AllowedTokenSet::new(vec![20], vec![21]);
        let mut ctrl = LazyGrammarController::new(cfg, matcher);

        assert_eq!(ctrl.phase(), &GrammarPhase::Unconstrained);
        assert_eq!(ctrl.next_bitmask().unwrap(), None);

        // Bound token locks transition and forces index 1 (token 11).
        ctrl.accept_token(10).unwrap();
        assert_eq!(ctrl.phase(), &GrammarPhase::ForcingTrigger { next_idx: 1 });
        let mask1 = ctrl.next_bitmask().unwrap().expect("forced mask 1");
        assert_eq!(mask1.allowed_count(), 1);
        assert!(mask1.is_allowed(11));

        ctrl.accept_token(11).unwrap();
        assert_eq!(ctrl.phase(), &GrammarPhase::ForcingTrigger { next_idx: 2 });
        let mask2 = ctrl.next_bitmask().unwrap().expect("forced mask 2");
        assert_eq!(mask2.allowed_count(), 1);
        assert!(mask2.is_allowed(12));

        ctrl.accept_token(12).unwrap();
        assert_eq!(ctrl.phase(), &GrammarPhase::Constrained);
        let constrained = ctrl.next_bitmask().unwrap().expect("constrained mask");
        assert!(constrained.is_allowed(20));
        assert!(constrained.is_allowed(21));
        assert!(!constrained.is_allowed(11));
    }

    #[test]
    fn packed_bitmask_exactness_and_neg_infinity_application() {
        // Non-multiple-of-32 vocab size to exercise partial trailing word.
        let vocab = 70;
        assert_eq!(LogitBitmask::word_count(vocab), 3);

        let all = LogitBitmask::all_allowed(vocab);
        assert_eq!(all.allowed_count(), vocab);
        assert_eq!(all.as_words()[0], u32::MAX);
        assert_eq!(all.as_words()[1], u32::MAX);
        // 70 % 32 = 6 -> low 6 bits set = 0b11_1111 = 63.
        assert_eq!(all.as_words()[2], (1u32 << 6) - 1);

        let mut mask = LogitBitmask::empty(vocab);
        for &tok in &[0u32, 31, 32, 64, 69] {
            mask.set(tok, true);
        }
        // Out-of-range write is safely ignored.
        mask.set(70, true);
        assert!(!mask.is_allowed(70));
        assert_eq!(mask.allowed_count(), 5);

        let mut logits: Vec<f32> = (0..vocab).map(|i| i as f32 + 0.5).collect();
        mask.apply_to_logits(&mut logits);
        for (i, &val) in logits.iter().enumerate() {
            if [0, 31, 32, 64, 69].contains(&i) {
                assert_eq!(val, i as f32 + 0.5, "allowed slot {i} changed");
            } else {
                assert_eq!(val, f32::NEG_INFINITY, "disallowed slot {i} not masked");
            }
        }
    }

    #[test]
    fn post_eos_masks_all_tokens_except_eos() {
        let eos = 50u32;
        let cfg = LazyGrammarConfig::new(64, eos, vec![10]);
        let matcher = AllowedTokenSet::new(vec![1, 2], vec![3]);
        let mut ctrl = LazyGrammarController::new(cfg, matcher);

        ctrl.accept_token(10).unwrap();
        assert_eq!(ctrl.phase(), &GrammarPhase::Constrained);

        ctrl.accept_token(eos).unwrap();
        assert_eq!(ctrl.phase(), &GrammarPhase::Finished);

        let mask = ctrl.next_bitmask().unwrap().expect("post-eos mask");
        assert_eq!(mask.allowed_count(), 1);
        assert!(mask.is_allowed(eos));
        for id in 0..64u32 {
            assert_eq!(mask.is_allowed(id), id == eos);
        }
    }

    #[test]
    fn json_envelope_matcher_enforces_balanced_structure_and_exits() {
        let pieces = ["{", "}", "[", "]", "\"a\"", ":", "1", " ", "bad"];
        let eos = 8u32;
        let cfg = LazyGrammarConfig::new(pieces.len(), eos, vec![]);
        let matcher = JsonEnvelopeMatcher::from_pieces(&pieces);
        let mut ctrl = LazyGrammarController::new(cfg, matcher);

        assert_eq!(ctrl.phase(), &GrammarPhase::Constrained);
        let m0 = ctrl.next_bitmask().unwrap().expect("start mask");
        assert!(m0.is_allowed(0)); // {
        assert!(m0.is_allowed(2)); // [
        assert!(m0.is_allowed(7)); // whitespace
        assert!(!m0.is_allowed(1)); // }
        assert!(!m0.is_allowed(8)); // bad

        ctrl.accept_token(0).unwrap(); // {
        let m1 = ctrl.next_bitmask().unwrap().expect("inside object");
        assert!(m1.is_allowed(1)); // }
        assert!(!m1.is_allowed(3)); // ] mismatched!

        ctrl.accept_token(4).unwrap(); // "a"
        ctrl.accept_token(5).unwrap(); // :
        ctrl.accept_token(6).unwrap(); // 1
        assert_eq!(ctrl.phase(), &GrammarPhase::Constrained);

        ctrl.accept_token(1).unwrap(); // } closes top-level envelope
        assert!(ctrl.matcher().is_complete());
        assert_eq!(ctrl.phase(), &GrammarPhase::Finished);
    }

    #[test]
    fn speculative_checkpoint_and_rollback_across_partial_rejection() {
        let pieces = ["<call>", "{", "}", "\"k\"", ":", "1", "prose", "EOS"];
        let eos = 7u32;
        let cfg = LazyGrammarConfig::new(pieces.len(), eos, vec![0]).with_max_drafts(4);
        let matcher = JsonEnvelopeMatcher::from_pieces(&pieces);
        let mut ctrl = LazyGrammarController::new(cfg, matcher);
        assert_eq!(ctrl.max_checkpoints(), 6);

        // Draft 4 tokens: prose (0 -> Unconstrained), <call> (-> Constrained), { , "k"
        ctrl.checkpoint().unwrap(); // cp 0: Unconstrained
        ctrl.accept_token(6).unwrap(); // prose
        ctrl.checkpoint().unwrap(); // cp 1: Unconstrained
        ctrl.accept_token(0).unwrap(); // <call> -> Constrained
        assert_eq!(ctrl.phase(), &GrammarPhase::Constrained);
        ctrl.checkpoint().unwrap(); // cp 2: Constrained (before '{')
        ctrl.accept_token(1).unwrap(); // {
        ctrl.checkpoint().unwrap(); // cp 3: Constrained (after '{')
        ctrl.accept_token(3).unwrap(); // "k"
        assert_eq!(ctrl.checkpoint_depth(), 4);

        // Suppose draft tokens 3 and 4 ('{' and '"k"') are rejected -> rollback depth 2.
        ctrl.rollback(2).unwrap();
        assert_eq!(ctrl.checkpoint_depth(), 2);
        assert_eq!(ctrl.phase(), &GrammarPhase::Constrained);

        // Now we are right after <call>, before '{' — verify '{' is required and '}' is rejected.
        let mask = ctrl.next_bitmask().unwrap().expect("mask after rollback");
        assert!(mask.is_allowed(1)); // {
        assert!(!mask.is_allowed(2)); // }

        // Accept '{' then '}' cleanly to complete the span and return to Unconstrained.
        ctrl.accept_token(1).unwrap();
        ctrl.accept_token(2).unwrap();
        assert_eq!(ctrl.phase(), &GrammarPhase::Unconstrained);

        // Capacity check: push up to max_checkpoints (6) without panic; 7th fails isolated.
        ctrl.clear_checkpoints();
        for _ in 0..6 {
            ctrl.checkpoint().unwrap();
        }
        assert!(ctrl.checkpoint().is_err());
        assert!(matches!(ctrl.phase(), GrammarPhase::Failed(_)));
    }

    #[test]
    fn matcher_failure_is_isolated_to_single_request_controller() {
        let cfg = LazyGrammarConfig::new(32, 31, vec![]);
        let mut bad_matcher = CountingMatcher::new(vec![1], vec![2]);
        bad_matcher.fail_on_fill = Some("synthetic grammar table overflow".to_string());
        let mut failed_ctrl = LazyGrammarController::new(cfg.clone(), bad_matcher);

        let good_matcher = CountingMatcher::new(vec![1], vec![2]);
        let mut healthy_ctrl = LazyGrammarController::new(cfg, good_matcher);

        let err = failed_ctrl.next_bitmask().expect_err("must fail cleanly");
        assert!(err.0.contains("synthetic grammar table overflow"));
        assert_eq!(
            failed_ctrl.phase(),
            &GrammarPhase::Failed("synthetic grammar table overflow".to_string())
        );
        // Subsequent calls stay Failed without panicking.
        assert!(failed_ctrl.accept_token(1).is_err());

        // Sibling controller is completely unaffected.
        let mask = healthy_ctrl.next_bitmask().unwrap().expect("healthy mask");
        assert!(mask.is_allowed(1));
        assert!(mask.is_allowed(2));
        healthy_ctrl.accept_token(1).unwrap();
        assert_eq!(healthy_ctrl.phase(), &GrammarPhase::Constrained);
    }

    fn ascii_vocab() -> Arc<VocabPieces> {
        // 0..128: single-byte ASCII tokens + common multi-byte tags at 128..
        let mut owned: Vec<Vec<u8>> = (0u8..128).map(|b| vec![b]).collect();
        let extras: &[&[u8]] = &[
            b"<eos>",        // 128
            b"<tool_call>",  // 129
            b"</tool_call>", // 130
            b"<think>",      // 131
            b"</think>",     // 132
            b"<|tool_call>", // 133
            b"<tool_call|>", // 134
            b"<|\"|>",       // 135
            b"\": ",         // 136
            b"\", \"",       // 137
            b"<function=",   // 138
            b"</function>",  // 139
            b"<parameter=",  // 140
            b"</parameter>", // 141
            b"<arg_key>",    // 142
            b"</arg_key>",   // 143
            b"<arg_value>",  // 144
            b"</arg_value>", // 145
            b"[THINK]",      // 146
            b"[/THINK]",     // 147
            b"[TOOL_CALLS]", // 148
            b"[ARGS]",       // 149
        ];
        for e in extras {
            owned.push(e.to_vec());
        }
        let refs: Vec<&[u8]> = owned.iter().map(Vec::as_slice).collect();
        VocabPieces::from_test_pieces(
            &refs,
            &[
                (128, b"<eos>"),
                (131, b"<think>"),
                (132, b"</think>"),
                (133, b"<|tool_call>"),
                (134, b"<tool_call|>"),
                (135, b"<|\"|>"),
                (146, b"[THINK]"),
                (147, b"[/THINK]"),
                (148, b"[TOOL_CALLS]"),
                (149, b"[ARGS]"),
            ],
        )
    }

    fn step_str(
        ctrl: &mut LazyGrammarController,
        s: &str,
        eos: u32,
    ) -> Result<(), ConstraintError> {
        for &b in s.as_bytes() {
            let mask = ctrl.next_bitmask()?.expect("constrained bitmask");
            let tok = u32::from(b);
            if !mask.is_allowed(tok) {
                return Err(ConstraintError(format!(
                    "byte {:?} rejected by bitmask",
                    char::from(b)
                )));
            }
            ctrl.accept_token(tok)?;
        }
        let end_mask = ctrl.next_bitmask()?.expect("end mask");
        assert!(end_mask.is_allowed(eos), "expected EOS after {:?}", s);
        ctrl.accept_token(eos)
    }

    fn schema_ctrl(
        schema: &Value,
        vocab: Arc<VocabPieces>,
    ) -> Result<LazyGrammarController, ConstraintError> {
        let eos = 128;
        let v = vocab.bytes.len();
        let matcher = JsonSchemaMatcher::new(schema, vocab, eos)?;
        Ok(LazyGrammarController::new(
            LazyGrammarConfig::new(v, eos, vec![]).with_reenter(false),
            Box::new(matcher),
        ))
    }

    #[test]
    fn json_schema_matcher_enforces_object_required_additional_and_primitives() {
        let vocab = ascii_vocab();
        let schema = serde_json::json!({
            "type": "object",
            "properties": {
                "city": { "type": "string" },
                "count": { "type": "integer" },
                "ok": { "type": "boolean" },
                "mode": { "enum": ["fast", "exact"] },
                "ver": { "const": 2 }
            },
            "required": ["city", "count"],
            "additionalProperties": false
        });
        let mut ctrl = schema_ctrl(&schema, Arc::clone(&vocab)).unwrap();
        step_str(
            &mut ctrl,
            r#"{"city":"NYC","count":3,"ok":true,"mode":"fast","ver":2}"#,
            128,
        )
        .expect("valid JSON object accepted");
        assert_eq!(ctrl.phase(), &GrammarPhase::Finished);

        // Missing required `count` cannot close with `}`:
        let mut ctrl2 = schema_ctrl(&schema, Arc::clone(&vocab)).unwrap();
        let err = step_str(&mut ctrl2, r#"{"city":"NYC"}"#, 128).unwrap_err();
        assert!(err.0.contains("rejected"));

        // Unknown property `extra` is rejected under additionalProperties: false:
        let mut ctrl3 = schema_ctrl(&schema, Arc::clone(&vocab)).unwrap();
        assert!(step_str(&mut ctrl3, r#"{"city":"NYC","count":1,"e"#, 128).is_err());

        // Non-integer float rejected for integer:
        let mut ctrl4 = schema_ctrl(&schema, Arc::clone(&vocab)).unwrap();
        assert!(step_str(&mut ctrl4, r#"{"city":"NYC","count":1.5}"#, 128).is_err());
    }

    #[test]
    fn json_schema_matcher_enforces_arrays_min_max_anyof_oneof_and_defs() {
        let vocab = ascii_vocab();
        let schema = serde_json::json!({
            "$defs": {
                "numOrNull": { "anyOf": [ { "type": "integer" }, { "type": "null" } ] }
            },
            "type": "object",
            "properties": {
                "tags": {
                    "type": "array",
                    "items": { "type": "string" },
                    "minItems": 1,
                    "maxItems": 2
                },
                "opt": { "$ref": "#/$defs/numOrNull" },
                "choice": {
                    "oneOf": [
                        { "type": "object", "properties": { "a": { "type": "integer" } }, "required": ["a"], "additionalProperties": true },
                        { "type": "object", "properties": { "b": { "type": "string" } }, "required": ["b"], "additionalProperties": true }
                    ]
                }
            },
            "required": ["tags", "opt", "choice"],
            "additionalProperties": false
        });
        let mut ctrl = schema_ctrl(&schema, Arc::clone(&vocab)).unwrap();
        step_str(
            &mut ctrl,
            r#"{"tags":["x","y"],"opt":null,"choice":{"a":1}}"#,
            128,
        )
        .expect("valid nested schema accepted");

        // minItems: 1 rejects empty array []:
        let mut ctrl_empty_arr = schema_ctrl(&schema, Arc::clone(&vocab)).unwrap();
        assert!(step_str(&mut ctrl_empty_arr, r#"{"tags":[]"#, 128).is_err());

        // maxItems: 2 rejects 3rd element `,`:
        let mut ctrl_too_many = schema_ctrl(&schema, Arc::clone(&vocab)).unwrap();
        assert!(step_str(&mut ctrl_too_many, r#"{"tags":["a","b","c"]"#, 128).is_err());

        // oneOf rejects object matching BOTH branches (`{"a":1,"b":"x"}`):
        let mut ctrl_both = schema_ctrl(&schema, Arc::clone(&vocab)).unwrap();
        assert!(
            step_str(
                &mut ctrl_both,
                r#"{"tags":["a"],"opt":7,"choice":{"a":1,"b":"x"}}"#,
                128
            )
            .is_err()
        );
    }

    #[test]
    fn json_schema_rejects_invalid_and_unsupported_schemas_cleanly() {
        let vocab = ascii_vocab();
        for bad in [
            serde_json::json!(false),
            serde_json::json!("object"),
            serde_json::json!({ "type": "object", "patternProperties": { "^x": { "type": "string" } } }),
            serde_json::json!({ "type": "object", "required": ["missing"], "properties": {}, "additionalProperties": false }),
            serde_json::json!({ "type": "array", "minItems": 3, "maxItems": 1 }),
            serde_json::json!({ "enum": [] }),
            serde_json::json!({ "$defs": { "A": { "$ref": "#/$defs/A" } }, "$ref": "#/$defs/A" }),
        ] {
            assert!(
                schema_ctrl(&bad, Arc::clone(&vocab)).is_err(),
                "expected error for {bad}"
            );
        }
    }

    #[test]
    fn json_schema_speculative_checkpoint_and_rollback_preserves_exact_mask() {
        let vocab = ascii_vocab();
        let schema = serde_json::json!({
            "type": "object",
            "properties": { "a": { "type": "integer" }, "b": { "const": "ok" } },
            "required": ["a", "b"],
            "additionalProperties": false
        });
        let mut ctrl = schema_ctrl(&schema, vocab).unwrap();
        for &b in br#"{"a":"# {
            ctrl.accept_token(u32::from(b)).unwrap();
        }
        let baseline_mask = ctrl.next_bitmask().unwrap().unwrap();
        ctrl.checkpoint().unwrap();
        ctrl.accept_token(u32::from(b'9')).unwrap();
        ctrl.accept_token(u32::from(b',')).unwrap();
        let diverged_mask = ctrl.next_bitmask().unwrap().unwrap();
        assert_ne!(baseline_mask, diverged_mask);

        ctrl.rollback(1).unwrap();
        assert_eq!(ctrl.next_bitmask().unwrap().unwrap(), baseline_mask);

        // Now complete cleanly from restored point.
        step_str(&mut ctrl, r#"1,"b":"ok"}"#, 128).expect("valid after rollback");
    }

    #[test]
    fn nemochonk_json_schema_constraint_accepts_think_preamble() {
        let vocab = ascii_vocab();
        let schema = serde_json::json!({
            "type": "object",
            "properties": { "a": { "type": "integer" }, "b": { "const": "ok" } },
            "required": ["a", "b"],
            "additionalProperties": false
        });
        let preamble = ReasoningPreamble::from_protocol(
            crate::family::NEMOCHONK_PROTOCOL,
            Start::Content,
            true,
        );
        let eos = 128;
        let matcher = JsonSchemaMatcher::new_with_preamble(
            &schema,
            Arc::clone(&vocab),
            eos,
            HashSet::from([eos]),
            preamble,
        )
        .unwrap();
        let mut ctrl = LazyGrammarController::new(
            LazyGrammarConfig::new(vocab.bytes.len(), eos, vec![]).with_reenter(false),
            Box::new(matcher) as Box<dyn ConstraintMatcher>,
        );
        // NemoChonk always reasons: generation opens [THINK], closes with [/THINK],
        // and then emits the schema-constrained JSON body.
        let mask = ctrl.next_bitmask().unwrap().unwrap();
        assert!(mask.is_allowed(146), "[THINK] opens reasoning");
        assert!(!mask.is_allowed(eos), "EOS before reasoning is masked");
        ctrl.accept_token(146).unwrap();
        for &b in b"plan" {
            let mask = ctrl.next_bitmask().unwrap().unwrap();
            assert!(mask.is_allowed(147), "[/THINK] is allowed during reasoning");
            assert!(mask.is_allowed(u32::from(b)), "reasoning byte {b}");
            assert!(!mask.is_allowed(eos), "EOS inside reasoning is masked");
            ctrl.accept_token(u32::from(b)).unwrap();
        }
        let mask = ctrl.next_bitmask().unwrap().unwrap();
        assert!(mask.is_allowed(147), "[/THINK] closes reasoning");
        ctrl.accept_token(147).unwrap();
        let mask = ctrl.next_bitmask().unwrap().unwrap();
        assert!(
            !mask.is_allowed(eos),
            "EOS stays masked before the JSON body"
        );
        step_str(&mut ctrl, r#"{"a":7,"b":"ok"}"#, eos).expect("schema-constrained content");
        assert_eq!(ctrl.phase(), &GrammarPhase::Finished);
    }

    #[test]
    fn tool_call_constraint_matcher_covers_all_protocols_and_rollback() {
        let vocab = ascii_vocab();
        let tools = vec![
            ToolSpec(serde_json::json!({
                "type": "function",
                "function": {
                    "name": "add",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "a": { "type": "integer" },
                            "label": { "type": "string" }
                        },
                        "required": ["a", "label"],
                        "additionalProperties": false
                    }
                }
            })),
            ToolSpec(serde_json::json!({
                "type": "function",
                "function": {
                    "name": "ping",
                    "parameters": { "type": "object", "additionalProperties": false }
                }
            })),
        ];

        let mut eos = HashSet::new();
        eos.insert(128);

        // 1. XmlFunction named `add`: forces <tool_call>\n<function=add>...
        let matcher = ToolCallConstraintMatcher::new(
            &tools,
            Some("add"),
            CallGrammar::XmlFunction,
            Arc::clone(&vocab),
            128,
            eos.clone(),
            ReasoningPreamble::default(),
        )
        .unwrap();
        let mut ctrl = LazyGrammarController::new(
            LazyGrammarConfig::new(vocab.bytes.len(), 128, vec![]).with_reenter(false),
            Box::new(matcher) as Box<dyn ConstraintMatcher>,
        );
        step_str(
            &mut ctrl,
            "<tool_call>\n<function=add>\n<parameter=a>\n7\n</parameter>\n<parameter=label>\nhi\n</parameter>\n</function>\n</tool_call>",
            128,
        )
        .expect("XmlFunction valid");

        // 2. XmlArgPairs required: allows `ping` with no required params:
        let matcher = ToolCallConstraintMatcher::new(
            &tools,
            None,
            CallGrammar::XmlArgPairs,
            Arc::clone(&vocab),
            128,
            eos.clone(),
            ReasoningPreamble::default(),
        )
        .unwrap();
        let mut ctrl = LazyGrammarController::new(
            LazyGrammarConfig::new(vocab.bytes.len(), 128, vec![]).with_reenter(false),
            Box::new(matcher) as Box<dyn ConstraintMatcher>,
        );
        step_str(&mut ctrl, "<tool_call>ping</tool_call>", 128).expect("XmlArgPairs valid");

        // 3. ColonBrace named `add` using special tokens <|"|> and <|tool_call> + rollback:
        let matcher = ToolCallConstraintMatcher::new(
            &tools,
            Some("add"),
            CallGrammar::ColonBrace,
            Arc::clone(&vocab),
            128,
            eos.clone(),
            ReasoningPreamble::default(),
        )
        .unwrap();
        let mut ctrl = LazyGrammarController::new(
            LazyGrammarConfig::new(vocab.bytes.len(), 128, vec![]).with_reenter(false),
            Box::new(matcher) as Box<dyn ConstraintMatcher>,
        );
        ctrl.accept_token(133).unwrap(); // `<|tool_call>`
        for &b in b"call:add{a:" {
            ctrl.accept_token(u32::from(b)).unwrap();
        }
        ctrl.checkpoint().unwrap();
        ctrl.accept_token(u32::from(b'9')).unwrap();
        ctrl.rollback(1).unwrap();
        for &b in b"4,label:" {
            ctrl.accept_token(u32::from(b)).unwrap();
        }
        ctrl.accept_token(135).unwrap(); // `<|"|>`
        for &b in b"go" {
            ctrl.accept_token(u32::from(b)).unwrap();
        }
        ctrl.accept_token(135).unwrap(); // `<|"|>`
        ctrl.accept_token(u32::from(b'}')).unwrap();
        ctrl.accept_token(134).unwrap(); // `<tool_call|>`
        assert!(ctrl.next_bitmask().unwrap().unwrap().is_allowed(128));
        ctrl.accept_token(128).unwrap();

        // 4. JsonEnvelope required:
        let matcher = ToolCallConstraintMatcher::new(
            &tools,
            None,
            CallGrammar::JsonEnvelope {
                open: "<call>",
                close: "</call>",
            },
            Arc::clone(&vocab),
            128,
            eos.clone(),
            ReasoningPreamble::default(),
        )
        .unwrap();
        let mut ctrl = LazyGrammarController::new(
            LazyGrammarConfig::new(vocab.bytes.len(), 128, vec![]).with_reenter(false),
            Box::new(matcher) as Box<dyn ConstraintMatcher>,
        );
        step_str(
            &mut ctrl,
            r#"<call>{"name":"add","arguments":{"a":2,"label":"x"}}</call>"#,
            128,
        )
        .expect("JsonEnvelope valid");

        // 5. Disabled protocol & unknown tool reject cleanly:
        assert!(
            ToolCallConstraintMatcher::new(
                &tools,
                None,
                CallGrammar::Disabled,
                Arc::clone(&vocab),
                128,
                eos.clone(),
                ReasoningPreamble::default(),
            )
            .is_err()
        );
        assert!(
            ToolCallConstraintMatcher::new(
                &tools,
                Some("nonexistent"),
                CallGrammar::XmlFunction,
                vocab,
                128,
                eos,
                ReasoningPreamble::default(),
            )
            .is_err()
        );
    }

    fn feed_constrained_bytes<M: ConstraintMatcher>(
        ctrl: &mut LazyGrammarController<M>,
        bytes: &[u8],
    ) {
        for &b in bytes {
            let mask = ctrl.next_bitmask().unwrap().expect("constrained bitmask");
            assert!(
                mask.is_allowed(u32::from(b)),
                "byte {:?} rejected by bitmask",
                char::from(b)
            );
            ctrl.accept_token(u32::from(b)).unwrap();
        }
    }

    fn mistral_tool_ctrl(
        tools: &[ToolSpec],
        vocab: Arc<VocabPieces>,
        preamble: ReasoningPreamble,
    ) -> LazyGrammarController<ToolCallConstraintMatcher> {
        let mut eos = HashSet::new();
        eos.insert(128);
        let matcher = ToolCallConstraintMatcher::new(
            tools,
            None,
            CallGrammar::MistralArgs,
            Arc::clone(&vocab),
            128,
            eos,
            preamble,
        )
        .unwrap();
        LazyGrammarController::new(
            LazyGrammarConfig::new(vocab.bytes.len(), 128, vec![]).with_reenter(false),
            matcher,
        )
    }

    #[test]
    fn mistral_tool_constraint_ends_reasoning_on_call_or_close_marker() {
        let vocab = ascii_vocab();
        let tools = vec![ToolSpec(serde_json::json!({
            "type": "function",
            "function": {
                "name": "add",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "a": { "type": "integer" },
                        "label": { "type": "string" }
                    },
                    "required": ["a", "label"],
                    "additionalProperties": false
                }
            }
        }))];
        let preamble = ReasoningPreamble {
            start_in_reasoning: true,
            allow_optional_open: false,
            open_marker: b"[THINK]".to_vec(),
            close_marker: b"[/THINK]".to_vec(),
        };

        // `[TOOL_CALLS]` itself ends reasoning and opens a Mistral call.
        let mut ctrl = mistral_tool_ctrl(&tools, Arc::clone(&vocab), preamble.clone());
        let mask = ctrl.next_bitmask().unwrap().unwrap();
        assert!(!mask.is_allowed(128), "EOS inside reasoning must be masked");
        assert!(
            mask.is_allowed(147),
            "close marker must be allowed in reasoning"
        );
        assert!(
            mask.is_allowed(148),
            "call marker must be allowed in reasoning"
        );
        ctrl.accept_token(148).unwrap(); // [TOOL_CALLS]
        feed_constrained_bytes(&mut ctrl, b"add");
        let mask = ctrl.next_bitmask().unwrap().unwrap();
        assert!(mask.is_allowed(149)); // [ARGS]
        assert!(
            !mask.is_allowed(148),
            "call marker cannot repeat before args"
        );
        ctrl.accept_token(149).unwrap(); // [ARGS]
        feed_constrained_bytes(&mut ctrl, br#"{"a":1,"label":"hi"}"#);
        assert_eq!(ctrl.phase(), &GrammarPhase::Constrained);
        assert!(ctrl.matcher().is_complete(), "first call is complete");
        let mask = ctrl.next_bitmask().unwrap().unwrap();
        assert!(mask.is_allowed(128), "EOS allowed after a complete call");
        assert!(
            mask.is_allowed(u32::from(b' ')),
            "trailing whitespace allowed"
        );
        assert!(mask.is_allowed(148), "parallel call marker allowed");
        assert!(
            !mask.is_allowed(u32::from(b'x')),
            "stray text after call rejected"
        );

        // Parallel calls concatenate; whitespace between calls is accepted.
        ctrl.accept_token(u32::from(b' ')).unwrap();
        ctrl.accept_token(148).unwrap();
        feed_constrained_bytes(&mut ctrl, b"add");
        ctrl.accept_token(149).unwrap();
        feed_constrained_bytes(&mut ctrl, br#"{"a":2,"label":"ok"}"#);
        assert_eq!(ctrl.phase(), &GrammarPhase::Constrained);
        let mask = ctrl.next_bitmask().unwrap().unwrap();
        assert!(mask.is_allowed(128));
        ctrl.accept_token(128).unwrap();
        assert_eq!(ctrl.phase(), &GrammarPhase::Finished);

        // `[/THINK]` closes reasoning, then the call marker starts the call.
        let mut ctrl = mistral_tool_ctrl(&tools, Arc::clone(&vocab), preamble.clone());
        ctrl.accept_token(147).unwrap(); // [/THINK]
        let mask = ctrl.next_bitmask().unwrap().unwrap();
        assert!(mask.is_allowed(148));
        assert!(
            !mask.is_allowed(147),
            "close marker cannot repeat after closing"
        );
        ctrl.accept_token(148).unwrap();
        feed_constrained_bytes(&mut ctrl, b"add");
        ctrl.accept_token(149).unwrap();
        feed_constrained_bytes(&mut ctrl, br#"{"a":3,"label":"ok"}"#);
        assert_eq!(ctrl.phase(), &GrammarPhase::Constrained);
        ctrl.accept_token(128).unwrap();
        assert_eq!(ctrl.phase(), &GrammarPhase::Finished);

        // Byte-by-byte markers must not let overlapping `[` prefixes cross over.
        let mut ctrl = mistral_tool_ctrl(&tools, Arc::clone(&vocab), preamble.clone());
        feed_constrained_bytes(&mut ctrl, b"[TOOL_C");
        assert_eq!(ctrl.phase(), &GrammarPhase::Constrained);
        feed_constrained_bytes(&mut ctrl, b"ALLS]");
        feed_constrained_bytes(&mut ctrl, b"add");
        ctrl.accept_token(149).unwrap();
        feed_constrained_bytes(&mut ctrl, br#"{"a":4,"label":"ok"}"#);
        assert!(ctrl.matcher().is_complete());

        let mut ctrl = mistral_tool_ctrl(&tools, Arc::clone(&vocab), preamble);
        feed_constrained_bytes(&mut ctrl, b"[/TH");
        let mask = ctrl.next_bitmask().unwrap().unwrap();
        assert!(
            mask.is_allowed(148),
            "partial close must not swallow call marker"
        );
        feed_constrained_bytes(&mut ctrl, b"INK]");
        let mask = ctrl.next_bitmask().unwrap().unwrap();
        assert!(mask.is_allowed(148));
    }

    #[test]
    fn mistral_tool_constraint_starts_content_and_enters_reasoning_on_think() {
        let vocab = ascii_vocab();
        let tools = vec![ToolSpec(serde_json::json!({
            "type": "function",
            "function": {
                "name": "add",
                "parameters": {
                    "type": "object",
                    "properties": { "a": { "type": "integer" } },
                    "required": ["a"],
                    "additionalProperties": false
                }
            }
        }))];
        // NemoChonk's prompt ends at `[/INST]`: generation opens `[THINK]` itself and may also
        // emit a call marker directly.
        let preamble = ReasoningPreamble {
            start_in_reasoning: false,
            allow_optional_open: true,
            open_marker: b"[THINK]".to_vec(),
            close_marker: b"[/THINK]".to_vec(),
        };
        let mut ctrl = mistral_tool_ctrl(&tools, Arc::clone(&vocab), preamble.clone());
        let mask = ctrl.next_bitmask().unwrap().unwrap();
        assert!(mask.is_allowed(146), "[THINK] opens reasoning");
        assert!(mask.is_allowed(148), "a direct call marker is accepted");
        assert!(!mask.is_allowed(128), "EOS before any output is masked");
        assert!(
            !mask.is_allowed(u32::from(b'x')),
            "content cannot precede reasoning"
        );

        ctrl.accept_token(146).unwrap(); // [THINK]
        let mask = ctrl.next_bitmask().unwrap().unwrap();
        assert!(
            mask.is_allowed(u32::from(b'x')),
            "reasoning bytes are accepted"
        );
        assert!(!mask.is_allowed(128), "EOS inside reasoning is masked");
        assert!(mask.is_allowed(147));
        assert!(mask.is_allowed(148));
        feed_constrained_bytes(&mut ctrl, b"plan");
        ctrl.accept_token(148).unwrap(); // [TOOL_CALLS] ends reasoning
        feed_constrained_bytes(&mut ctrl, b"add");
        ctrl.accept_token(149).unwrap(); // [ARGS]
        feed_constrained_bytes(&mut ctrl, br#"{"a":5}"#);
        assert_eq!(ctrl.phase(), &GrammarPhase::Constrained);
        assert!(ctrl.matcher().is_complete());
        ctrl.accept_token(128).unwrap();
        assert_eq!(ctrl.phase(), &GrammarPhase::Finished);

        // A partial follow-up call marker is not a completion point: EOS must
        // stay masked until the marker is either completed or abandoned.
        let mut ctrl = mistral_tool_ctrl(&tools, vocab, preamble.clone());
        feed_constrained_bytes(&mut ctrl, b"[TOOL_CALLS]add[ARGS]{\"a\":6}");
        assert!(ctrl.matcher().is_complete());
        feed_constrained_bytes(&mut ctrl, b"[TOOL_C");
        assert!(!ctrl.matcher().is_complete());
        let mask = ctrl.next_bitmask().unwrap().unwrap();
        assert!(
            !mask.is_allowed(128),
            "EOS masked midway through a call marker"
        );
        assert_eq!(ctrl.phase(), &GrammarPhase::Constrained);
    }

    #[test]
    fn mistral_tool_constraint_rejects_unknown_names_and_malformed_json() {
        let vocab = ascii_vocab();
        let tools = vec![ToolSpec(serde_json::json!({
            "type": "function",
            "function": {
                "name": "add",
                "parameters": {
                    "type": "object",
                    "properties": { "a": { "type": "integer" } },
                    "required": ["a"],
                    "additionalProperties": false
                }
            }
        }))];
        let preamble = ReasoningPreamble {
            start_in_reasoning: true,
            allow_optional_open: false,
            open_marker: b"[THINK]".to_vec(),
            close_marker: b"[/THINK]".to_vec(),
        };

        // A byte that cannot prefix any tool name plus `[ARGS]` is masked.
        let mut ctrl = mistral_tool_ctrl(&tools, Arc::clone(&vocab), preamble.clone());
        ctrl.accept_token(148).unwrap();
        let mask = ctrl.next_bitmask().unwrap().unwrap();
        assert!(!mask.is_allowed(u32::from(b'z')));
        assert!(mask.is_allowed(u32::from(b'a')));

        // Missing required argument cannot close the object.
        let mut ctrl = mistral_tool_ctrl(&tools, Arc::clone(&vocab), preamble.clone());
        ctrl.accept_token(148).unwrap();
        feed_constrained_bytes(&mut ctrl, b"add");
        ctrl.accept_token(149).unwrap();
        feed_constrained_bytes(&mut ctrl, br#"{"#);
        let mask = ctrl.next_bitmask().unwrap().unwrap();
        assert!(
            !mask.is_allowed(u32::from(b'}')),
            "open object cannot close yet"
        );

        // Malformed JSON is rejected by the bitmask.
        let mut ctrl = mistral_tool_ctrl(&tools, Arc::clone(&vocab), preamble);
        ctrl.accept_token(148).unwrap();
        feed_constrained_bytes(&mut ctrl, b"add");
        ctrl.accept_token(149).unwrap();
        let mask = ctrl.next_bitmask().unwrap().unwrap();
        assert!(!mask.is_allowed(u32::from(b'x')));
        assert!(mask.is_allowed(u32::from(b'{')));
    }

    #[test]
    fn json_schema_bitmask_cache_hits_repeating_states_and_matches_fresh_matcher() {
        let vocab = ascii_vocab();
        let schema = serde_json::json!({
            "type": "object",
            "properties": { "msg": { "type": "string" } },
            "required": ["msg"],
            "additionalProperties": false
        });
        let mut cached = JsonSchemaMatcher::new(&schema, Arc::clone(&vocab), 128).unwrap();
        let mut mask = LogitBitmask::empty(vocab.bytes.len());
        let mut fresh_mask = LogitBitmask::empty(vocab.bytes.len());
        let payload = br#"{"msg":"aaaaaaaaaaaaaaaaaaaa"}"#;
        for (idx, &b) in payload.iter().enumerate() {
            cached.fill_bitmask(&mut mask).unwrap();
            let mut fresh = JsonSchemaMatcher::new(&schema, Arc::clone(&vocab), 128).unwrap();
            for &prev in &payload[..idx] {
                fresh.accept_token(u32::from(prev)).unwrap();
            }
            fresh.fill_bitmask(&mut fresh_mask).unwrap();
            assert_eq!(mask.words, fresh_mask.words, "mismatch at byte {idx}");
            if idx == payload.len() - 1 {
                // Checkpoint before closing `}`, consume `}`, verify EOS allowed,
                // then roll back and verify EOS is disallowed again.
                cached.checkpoint().unwrap();
                let done = cached.accept_token(u32::from(b)).unwrap();
                assert!(done);
                cached.fill_bitmask(&mut mask).unwrap();
                assert!(mask.is_allowed(128));
                cached.rollback(1).unwrap();
                cached.fill_bitmask(&mut mask).unwrap();
                assert!(!mask.is_allowed(128));
            } else {
                let done = cached.accept_token(u32::from(b)).unwrap();
                assert!(!done, "unexpected completion at byte {idx}");
            }
        }
        assert!(
            cached.mask_cache.hits >= 19 && cached.mask_cache.misses > 0,
            "expected repeating string body hits and misses, got hits={} misses={}",
            cached.mask_cache.hits,
            cached.mask_cache.misses
        );
        // A mask with a different vocab size must bypass any cached entry.
        let mut small_mask = LogitBitmask::empty(16);
        let prev_misses = cached.mask_cache.misses;
        cached.fill_bitmask(&mut small_mask).unwrap();
        assert_eq!(cached.mask_cache.misses, prev_misses + 1);
    }

    #[test]
    fn json_schema_bitmask_cache_preserves_oneof_branch_parity() {
        let vocab = ascii_vocab();
        let schema = serde_json::json!({
            "oneOf": [
                {
                    "type": "object",
                    "properties": { "a": { "type": "string" } },
                    "required": ["a"],
                    "additionalProperties": false
                },
                {
                    "type": "object",
                    "properties": { "b": { "type": "integer" } },
                    "required": ["b"],
                    "additionalProperties": false
                }
            ]
        });
        let mut cached = JsonSchemaMatcher::new(&schema, Arc::clone(&vocab), 128).unwrap();
        let mut mask = LogitBitmask::empty(vocab.bytes.len());
        let mut fresh_mask = LogitBitmask::empty(vocab.bytes.len());
        let payload = br#"{"a":"zzzzzz"}"#;
        for (idx, &b) in payload.iter().enumerate() {
            cached.fill_bitmask(&mut mask).unwrap();
            let mut fresh = JsonSchemaMatcher::new(&schema, Arc::clone(&vocab), 128).unwrap();
            for &prev in &payload[..idx] {
                fresh.accept_token(u32::from(prev)).unwrap();
            }
            fresh.fill_bitmask(&mut fresh_mask).unwrap();
            assert_eq!(mask.words, fresh_mask.words, "oneOf mismatch at byte {idx}");
            cached.accept_token(u32::from(b)).unwrap();
        }
        assert!(cached.is_complete());
        assert!(cached.mask_cache.hits >= 5);
    }

    #[test]
    fn tool_call_bitmask_cache_hits_repeating_string_args_and_matches_fresh() {
        let vocab = ascii_vocab();
        let tools = vec![ToolSpec(serde_json::json!({
            "type": "function",
            "function": {
                "name": "echo",
                "description": "Echo text",
                "parameters": {
                    "type": "object",
                    "properties": { "text": { "type": "string" } },
                    "required": ["text"],
                    "additionalProperties": false
                }
            }
        }))];
        let mut cached = ToolCallConstraintMatcher::new(
            &tools,
            None,
            CallGrammar::JsonEnvelope {
                open: "<tool_call>",
                close: "</tool_call>",
            },
            Arc::clone(&vocab),
            128,
            HashSet::from([128]),
            ReasoningPreamble::default(),
        )
        .unwrap();
        let mut mask = LogitBitmask::empty(vocab.bytes.len());
        let mut fresh_mask = LogitBitmask::empty(vocab.bytes.len());
        let payload =
            br#"<tool_call>{"name":"echo","arguments":{"text":"bbbbbbbbbbbb"}}</tool_call>"#;
        for (idx, &b) in payload.iter().enumerate() {
            cached.fill_bitmask(&mut mask).unwrap();
            let mut fresh = ToolCallConstraintMatcher::new(
                &tools,
                None,
                CallGrammar::JsonEnvelope {
                    open: "<tool_call>",
                    close: "</tool_call>",
                },
                Arc::clone(&vocab),
                128,
                HashSet::from([128]),
                ReasoningPreamble::default(),
            )
            .unwrap();
            for &prev in &payload[..idx] {
                fresh.accept_token(u32::from(prev)).unwrap();
            }
            fresh.fill_bitmask(&mut fresh_mask).unwrap();
            assert_eq!(mask.words, fresh_mask.words, "mismatch at byte {idx}");
            cached.accept_token(u32::from(b)).unwrap();
        }
        assert!(cached.is_complete());
        assert!(
            cached.mask_cache.hits >= 11 && cached.mask_cache.misses > 0,
            "expected repeating tool-arg string hits and misses, got hits={} misses={}",
            cached.mask_cache.hits,
            cached.mask_cache.misses
        );
    }

    #[test]
    fn bitmask_cache_enforces_fifo_capacity_bound() {
        let mut cache: BitmaskCache<u32> = BitmaskCache::default();
        let mut mask = LogitBitmask::empty(32);
        for key in 0..(BITMASK_CACHE_CAP as u32 + 10) {
            mask.words[0] = key;
            cache.insert(key, &mask);
        }
        assert_eq!(cache.entries.len(), BITMASK_CACHE_CAP);
        assert_eq!(cache.order.len(), BITMASK_CACHE_CAP);
        assert!(!cache.copy_hit(&0, &mut mask));
        assert!(cache.copy_hit(&(BITMASK_CACHE_CAP as u32 + 9), &mut mask));
        assert_eq!(mask.words[0], BITMASK_CACHE_CAP as u32 + 9);
    }

    fn adversarial_vocab() -> (Arc<VocabPieces>, u32) {
        let mut owned: Vec<Vec<u8>> = (0u8..128).map(|b| vec![b]).collect();
        let extras: &[&[u8]] = &[
            b"",
            "é".as_bytes(),
            "€".as_bytes(),
            "😀".as_bytes(),
            "aé😀b".as_bytes(),
            &[0xC3],
            &[0xE2],
            &[0xE2, 0x82],
            &[0xF0],
            &[0xF0, 0x9F],
            &[0xF0, 0x9F, 0x98],
            b"hi\xE2\x82",
            &[0x80],
            &[0xC0, 0xAF],
            &[0xC1, 0xBF],
            &[0xE0, 0x9F, 0x80],
            &[0xED, 0xA0, 0x80],
            &[0xF0, 0x8F, 0x80, 0x80],
            &[0xF4, 0x90, 0x80, 0x80],
            &[0xFF],
            b"ok\xFFbad",
            br#"a"b"#,
            br#"a\b"#,
            b"a\nb",
            b"a\x00b",
            b"a\x1fb",
            br#"\""#,
            b"<",
            b"</",
            b"</p",
            b"</parameter>",
            b"</parameter>bad",
            b"</parameter>\n",
            b"</arg_value>",
            b"</arg_value>x",
            b"<|",
            b"<|\"|>",
            b"<|\"|>}",
            b"<|\"|>a",
            b"</think>",
            b"</think>x",
            b"[/THINK]",
            b"[/THINK]a",
            b"[TOOL_CALLS]",
            b"[TOOL_CALLS]a",
            b"a<b",
            b"a<",
            b"plain_ascii",
            b"parameter>",
            b"parameter>bad",
            b"parameter>\n",
            b"arg_value>x",
            b"think>x",
            b"path>\n",
            b"path>bad",
            b"bad path>",
            b"bad<>",
            b"\"|>}",
            b"\"|>a",
            b">",
            b"\xFF>",
            b"\xC2\xA0",
            b"\xC2\xA0>",
            b"path>",
            b"obj>",
        ];
        for extra in extras {
            owned.push(extra.to_vec());
        }
        let eos_id = owned.len() as u32;
        owned.push(b"eos_slot".to_vec());
        owned.push(b"think_close_slot".to_vec());
        let refs: Vec<&[u8]> = owned.iter().map(Vec::as_slice).collect();
        let specials = [(eos_id, b"<|eos|>".as_slice()), (eos_id + 1, b"</think>")];
        (VocabPieces::from_test_pieces(&refs, &specials), eos_id)
    }

    fn feed_bytes_tool(matcher: &mut ToolCallConstraintMatcher, text: &[u8]) {
        for &b in text {
            matcher.accept_token(u32::from(b)).unwrap();
        }
    }

    fn assert_tool_fast_matches_oracle(
        matcher: &mut ToolCallConstraintMatcher,
        pieces: &VocabPieces,
        vocab: usize,
        label: &str,
    ) {
        let mut fast = LogitBitmask::empty(vocab);
        assert!(
            matcher.engine.try_fill_fast_bitmask(pieces, &mut fast),
            "{label}: expected fast path to activate"
        );
        let mut oracle = LogitBitmask::empty(vocab);
        fill_trie_bitmask(pieces, &mut oracle, matcher.engine.clone(), &mut |e, b| {
            e.step_one_byte(b)
        });
        assert_eq!(fast.words, oracle.words, "{label}: fast != oracle");
        if vocab == pieces.bytes.len() {
            let mut full_expected = oracle;
            if matcher.engine.is_complete() {
                full_expected.set(matcher.eos_token_id, true);
            }
            let in_reasoning = matcher.engine.allows_reasoning_special();
            for &(special_id, ref content) in &pieces.special_tokens {
                if matcher.eos_tokens.contains(&special_id) {
                    continue;
                }
                if in_reasoning || matcher.engine.step_bytes(content).is_some() {
                    full_expected.set(special_id, true);
                }
            }
            let misses_before = matcher.mask_cache.misses;
            let hits_before = matcher.mask_cache.hits;
            let mut full = LogitBitmask::empty(vocab);
            matcher.fill_bitmask(&mut full).unwrap();
            assert_eq!(
                full.words, full_expected.words,
                "{label}: fill_bitmask != oracle+specials"
            );
            assert_eq!(matcher.mask_cache.misses, misses_before + 1);
            matcher.fill_bitmask(&mut full).unwrap();
            assert_eq!(matcher.mask_cache.hits, hits_before + 1);
        }
    }

    fn assert_json_fast_matches_oracle(
        matcher: &mut JsonSchemaMatcher,
        pieces: &VocabPieces,
        vocab: usize,
        label: &str,
    ) {
        let mut fast = LogitBitmask::empty(vocab);
        assert!(matcher.state.try_fill_fast_bitmask(pieces, &mut fast));
        let mut oracle = LogitBitmask::empty(vocab);
        fill_trie_bitmask(pieces, &mut oracle, matcher.state.clone(), &mut |s, b| {
            s.step_one_byte(b)
        });
        assert_eq!(fast.words, oracle.words, "{label} vocab={vocab}");
        if vocab == pieces.bytes.len() {
            let mut full_expected = oracle;
            if matcher.state.can_finish_eos() {
                full_expected.set(matcher.eos_token_id, true);
            }
            let in_reasoning = matcher.state.allows_reasoning_special();
            for &(special_id, ref content) in &pieces.special_tokens {
                if matcher.eos_tokens.contains(&special_id) {
                    continue;
                }
                if content == matcher.state.preamble_cfg.close_marker.as_slice()
                    || content == matcher.state.preamble_cfg.open_marker.as_slice()
                {
                    if matcher.state.step_bytes(content).is_some() {
                        full_expected.set(special_id, true);
                    }
                } else if in_reasoning {
                    full_expected.set(special_id, true);
                }
            }
            let misses_before = matcher.mask_cache.misses;
            let hits_before = matcher.mask_cache.hits;
            let mut full = LogitBitmask::empty(vocab);
            matcher.fill_bitmask(&mut full).unwrap();
            assert_eq!(
                full.words, full_expected.words,
                "{label}: fill_bitmask != oracle+specials"
            );
            assert_eq!(matcher.mask_cache.misses, misses_before + 1);
            matcher.fill_bitmask(&mut full).unwrap();
            assert_eq!(matcher.mask_cache.hits, hits_before + 1);
        }
    }

    #[test]
    fn fast_bitmask_matches_trie_oracle_for_json_schema() {
        let (pieces, eos) = adversarial_vocab();
        let schema = serde_json::json!({
            "type": "object",
            "properties": { "text": { "type": "string" } },
            "required": ["text"],
            "additionalProperties": false
        });
        let preamble = ReasoningPreamble {
            start_in_reasoning: true,
            allow_optional_open: false,
            open_marker: b"<think>".to_vec(),
            close_marker: b"</think>".to_vec(),
        };
        let mut matcher = JsonSchemaMatcher::new_with_preamble(
            &schema,
            Arc::clone(&pieces),
            eos,
            HashSet::from([eos]),
            preamble,
        )
        .unwrap();

        for vocab in [pieces.bytes.len(), 135] {
            assert_json_fast_matches_oracle(&mut matcher, &pieces, vocab, "WaitClose");
        }

        // Partial WaitClose (`</` -> matched = 2) and 1-byte suffix (`</think` -> `>`) must match oracle.
        for &b in b"</" {
            matcher.accept_token(u32::from(b)).unwrap();
        }
        for vocab in [pieces.bytes.len(), 135] {
            assert_json_fast_matches_oracle(&mut matcher, &pieces, vocab, "WaitClose_partial");
        }
        for &b in b"think" {
            matcher.accept_token(u32::from(b)).unwrap();
        }
        for vocab in [pieces.bytes.len(), 135] {
            assert_json_fast_matches_oracle(&mut matcher, &pieces, vocab, "WaitClose_1byte");
        }

        // Non-unique-lead close_marker (`||` at matched = 1) must fall back cleanly to trie.
        let mut non_unique = JsonSchemaMatcher::new_with_preamble(
            &schema,
            Arc::clone(&pieces),
            eos,
            HashSet::from([eos]),
            ReasoningPreamble {
                start_in_reasoning: true,
                allow_optional_open: false,
                open_marker: b"||".to_vec(),
                close_marker: b"||".to_vec(),
            },
        )
        .unwrap();
        non_unique.accept_token(u32::from(b'|')).unwrap();
        let mut fallback_mask = LogitBitmask::empty(pieces.bytes.len());
        assert!(
            !non_unique
                .state
                .try_fill_fast_bitmask(&pieces, &mut fallback_mask)
        );

        for &b in b">{\"" {
            matcher.accept_token(u32::from(b)).unwrap();
        }
        // Closed schema (`additionalProperties: false`) must fall back to the trie walk for keys.
        let mut closed_mask = LogitBitmask::empty(pieces.bytes.len());
        assert!(
            !matcher
                .state
                .try_fill_fast_bitmask(&pieces, &mut closed_mask)
        );

        for &b in br#"text":""# {
            matcher.accept_token(u32::from(b)).unwrap();
        }
        for vocab in [pieces.bytes.len(), 135] {
            assert_json_fast_matches_oracle(&mut matcher, &pieces, vocab, "JsonString");
        }

        // Open schema (`additionalProperties` omitted) must accelerate ObjStage::InKey.
        let open_schema = serde_json::json!({
            "type": "object",
            "properties": { "text": { "type": "string" } }
        });
        let mut open_matcher = JsonSchemaMatcher::new_with_preamble(
            &open_schema,
            Arc::clone(&pieces),
            eos,
            HashSet::from([eos]),
            ReasoningPreamble::default(),
        )
        .unwrap();
        for &b in br#"{"# {
            open_matcher.accept_token(u32::from(b)).unwrap();
        }
        open_matcher.accept_token(u32::from(b'"')).unwrap();
        for vocab in [pieces.bytes.len(), 135] {
            assert_json_fast_matches_oracle(&mut open_matcher, &pieces, vocab, "JsonOpenKey");
        }
    }

    #[test]
    fn fast_bitmask_matches_trie_oracle_for_all_tool_protocols() {
        let (pieces, eos) = adversarial_vocab();
        let tools = vec![
            ToolSpec(serde_json::json!({
                "type": "function",
                "function": {
                    "name": "echo",
                    "parameters": {
                        "type": "object",
                        "properties": { "text": { "type": "string" } },
                        "required": ["text"],
                        "additionalProperties": false
                    }
                }
            })),
            ToolSpec(serde_json::json!({
                "type": "function",
                "function": {
                    "name": "meta",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "obj": {
                                "type": "object",
                                "properties": { "k": { "type": "string" } },
                                "required": ["k"]
                            }
                        },
                        "required": ["obj"]
                    }
                }
            })),
        ];
        let full_vocab = pieces.bytes.len();
        let think_preamble = ReasoningPreamble {
            start_in_reasoning: true,
            allow_optional_open: false,
            open_marker: b"<think>".to_vec(),
            close_marker: b"</think>".to_vec(),
        };
        let mistral_preamble = ReasoningPreamble {
            start_in_reasoning: true,
            allow_optional_open: false,
            open_marker: b"[THINK]".to_vec(),
            close_marker: b"[/THINK]".to_vec(),
        };

        let cases: &[(&str, CallGrammar, ReasoningPreamble, &[u8])] = &[
            (
                "xml_func_wait",
                CallGrammar::XmlFunction,
                think_preamble.clone(),
                b"",
            ),
            (
                "xml_func_wait_partial",
                CallGrammar::XmlFunction,
                think_preamble.clone(),
                b"</",
            ),
            (
                "xml_func_open_key",
                CallGrammar::XmlFunction,
                ReasoningPreamble::default(),
                b"<tool_call><function=meta><parameter=",
            ),
            (
                "xml_func_open_key_partial",
                CallGrammar::XmlFunction,
                ReasoningPreamble::default(),
                b"<tool_call><function=meta><parameter=re",
            ),
            (
                "xml_func_open_key_seen",
                CallGrammar::XmlFunction,
                ReasoningPreamble::default(),
                b"<tool_call><function=meta><parameter=obj>\n{\"k\":\"v\"}\n</parameter><parameter=",
            ),
            (
                "xml_func_raw",
                CallGrammar::XmlFunction,
                ReasoningPreamble::default(),
                b"<tool_call><function=echo><parameter=text>\n",
            ),
            (
                "xml_func_raw_partial",
                CallGrammar::XmlFunction,
                ReasoningPreamble::default(),
                b"<tool_call><function=echo><parameter=text>\n</",
            ),
            (
                "xml_func_json",
                CallGrammar::XmlFunction,
                ReasoningPreamble::default(),
                b"<tool_call><function=meta><parameter=obj>\n{\"k\":\"",
            ),
            (
                "xml_func_json_open_key",
                CallGrammar::XmlFunction,
                ReasoningPreamble::default(),
                b"<tool_call><function=meta><parameter=obj>\n{\"",
            ),
            (
                "xml_pairs_raw",
                CallGrammar::XmlArgPairs,
                ReasoningPreamble::default(),
                b"<tool_call>echo<arg_key>text</arg_key><arg_value>",
            ),
            (
                "xml_pairs_raw_partial",
                CallGrammar::XmlArgPairs,
                ReasoningPreamble::default(),
                b"<tool_call>echo<arg_key>text</arg_key><arg_value></",
            ),
            (
                "xml_pairs_json",
                CallGrammar::XmlArgPairs,
                ReasoningPreamble::default(),
                br#"<tool_call>meta<arg_key>obj</arg_key><arg_value>{"k":""#,
            ),
            (
                "colon_delim",
                CallGrammar::ColonBrace,
                ReasoningPreamble::default(),
                b"<|tool_call>call:echo{text:<|\"|>",
            ),
            (
                "colon_delim_partial",
                CallGrammar::ColonBrace,
                ReasoningPreamble::default(),
                b"<|tool_call>call:echo{text:<|\"|><|",
            ),
            (
                "json_env_str",
                CallGrammar::JsonEnvelope {
                    open: "<tool_call>",
                    close: "</tool_call>",
                },
                ReasoningPreamble::default(),
                br#"<tool_call>{"name":"echo","arguments":{"text":""#,
            ),
            (
                "mistral_wait",
                CallGrammar::MistralArgs,
                mistral_preamble,
                b"",
            ),
            (
                "mistral_str",
                CallGrammar::MistralArgs,
                ReasoningPreamble::default(),
                br#"[TOOL_CALLS]echo[ARGS]{"text":""#,
            ),
        ];

        for (label, grammar, preamble, prefix) in cases {
            let mut matcher = ToolCallConstraintMatcher::new(
                &tools,
                None,
                *grammar,
                Arc::clone(&pieces),
                eos,
                HashSet::from([eos]),
                preamble.clone(),
            )
            .unwrap();
            feed_bytes_tool(&mut matcher, prefix);
            assert_tool_fast_matches_oracle(&mut matcher, &pieces, full_vocab, label);
            assert_tool_fast_matches_oracle(&mut matcher, &pieces, 135, &format!("{label}_narrow"));
        }

        // Closed XmlFuncParamKey (`additionalProperties: false` on `echo`) must fall back to trie.
        let mut closed_key = ToolCallConstraintMatcher::new(
            &tools,
            None,
            CallGrammar::XmlFunction,
            Arc::clone(&pieces),
            eos,
            HashSet::from([eos]),
            ReasoningPreamble::default(),
        )
        .unwrap();
        feed_bytes_tool(&mut closed_key, b"<tool_call><function=echo><parameter=");
        let mut closed_mask = LogitBitmask::empty(full_vocab);
        assert!(
            !closed_key
                .engine
                .try_fill_fast_bitmask(&pieces, &mut closed_mask),
            "closed XmlFuncParamKey must fall back to trie"
        );

        // Mismatched MistralWait close/open lead bytes must fall back cleanly to the trie walk.
        let mut mismatch = ToolCallConstraintMatcher::new(
            &tools,
            None,
            CallGrammar::MistralArgs,
            Arc::clone(&pieces),
            eos,
            HashSet::from([eos]),
            think_preamble,
        )
        .unwrap();
        let mut mask = LogitBitmask::empty(full_vocab);
        assert!(
            !mismatch.engine.try_fill_fast_bitmask(&pieces, &mut mask),
            "mismatched MistralWait delimiters must fall back to trie"
        );
        mismatch.fill_bitmask(&mut mask).unwrap();
        assert!(mask.is_allowed(u32::from(b'[')));
    }

    #[test]
    #[ignore = "manual isolated 248K-vocab release timing benchmark"]
    fn bench_fill_bitmask_248k_vocab() {
        const VOCAB: usize = 248_320;
        let mut owned: Vec<Vec<u8>> = (0u8..128).map(|b| vec![b]).collect();
        for i in 128..VOCAB {
            if i % 97 == 0 {
                owned.push(format!("tok_{i}<").into_bytes());
            } else if i % 53 == 0 {
                owned.push(format!("tok_{i}\"").into_bytes());
            } else {
                owned.push(format!("piece_{i}").into_bytes());
            }
        }
        let refs: Vec<&[u8]> = owned.iter().map(Vec::as_slice).collect();
        let eos = (VOCAB - 1) as u32;
        let pieces = VocabPieces::from_test_pieces(&refs, &[(eos, b"<|eos|>")]);
        let tools = vec![ToolSpec(serde_json::json!({
            "type": "function",
            "function": {
                "name": "read_file",
                "parameters": {
                    "type": "object",
                    "properties": { "path": { "type": "string" } },
                    "required": ["path"],
                    "additionalProperties": false
                }
            }
        }))];
        let mut matcher = ToolCallConstraintMatcher::new(
            &tools,
            None,
            CallGrammar::XmlFunction,
            Arc::clone(&pieces),
            eos,
            HashSet::from([eos]),
            ReasoningPreamble::default(),
        )
        .unwrap();
        feed_bytes_tool(
            &mut matcher,
            b"<tool_call><function=read_file><parameter=path>\n",
        );

        // Warm lazy partition cache before measuring steady-state per-token cost.
        let _ = pieces.delimiter_partition(b'<');
        let mut fast = LogitBitmask::empty(VOCAB);
        let t0 = std::time::Instant::now();
        for _ in 0..20 {
            fast.clear();
            matcher.engine.try_fill_fast_bitmask(&pieces, &mut fast);
            std::hint::black_box(&fast);
        }
        let uncached_fast_us = t0.elapsed().as_secs_f64() * 1e6 / 20.0;

        matcher.fill_bitmask(&mut fast).unwrap();
        let t1 = std::time::Instant::now();
        for _ in 0..200 {
            matcher.fill_bitmask(&mut fast).unwrap();
            std::hint::black_box(&fast);
        }
        let cached_fast_us = t1.elapsed().as_secs_f64() * 1e6 / 200.0;

        let mut oracle = LogitBitmask::empty(VOCAB);
        let t2 = std::time::Instant::now();
        fill_trie_bitmask(&pieces, &mut oracle, matcher.engine.clone(), &mut |e, b| {
            e.step_one_byte(b)
        });
        std::hint::black_box(&oracle);
        let trie_oracle_us = t2.elapsed().as_secs_f64() * 1e6;
        assert_eq!(fast.words, oracle.words);
        println!(
            "248K RawString: uncached_fast_us={uncached_fast_us:.2} cached_fast_us={cached_fast_us:.2} trie_oracle_us={trie_oracle_us:.2}"
        );
    }

    #[test]
    fn logit_bitmask_empty_and_bounded_allowed_checks() {
        for vocab in [0usize, 32, 33, 64] {
            let empty = LogitBitmask::empty(vocab);
            assert!(empty.is_empty());
            assert!(!empty.has_any_allowed_in(vocab));
            assert!(!empty.has_any_allowed_in(vocab.saturating_add(16)));
        }

        let mut mask = LogitBitmask::empty(33);
        mask.set(32, true);
        assert!(!mask.is_empty());
        assert!(!mask.has_any_allowed_in(0));
        assert!(!mask.has_any_allowed_in(32));
        assert!(mask.has_any_allowed_in(33));
        assert!(mask.has_any_allowed_in(64));

        let mut word_mask = LogitBitmask::empty(64);
        word_mask.set(31, true);
        assert!(!word_mask.has_any_allowed_in(31));
        assert!(word_mask.has_any_allowed_in(32));
        assert!(word_mask.has_any_allowed_in(64));

        let ctrl = LazyGrammarController::new(
            LazyGrammarConfig::new(33, 17, vec![]),
            AllowedTokenSet::new(vec![], vec![]),
        );
        assert_eq!(ctrl.eos_token_id(), 17);
    }

    #[test]
    fn step_xml_func_param_raw_waits_for_utf8_ready_before_closing() {
        let pieces = VocabPieces::from_test_pieces(&[b"a"], &[(1, b"<|eos|>")]);
        let tools = vec![ToolSpec(serde_json::json!({
            "type": "function",
            "function": {
                "name": "echo",
                "parameters": {
                    "type": "object",
                    "properties": { "text": { "type": "string" } },
                    "required": ["text"],
                    "additionalProperties": false
                }
            }
        }))];
        let mut matcher = ToolCallConstraintMatcher::new(
            &tools,
            None,
            CallGrammar::XmlFunction,
            Arc::clone(&pieces),
            1,
            HashSet::from([1]),
            ReasoningPreamble::default(),
        )
        .unwrap();
        let make_mode = |utf8| TagValueMode::RawString {
            exact: None,
            matched: 0,
            utf8,
            close_tag: b">",
            close_matched: 0,
            raw_utf8_len: 0,
            need_leading_nl_check: false,
        };

        let mut out = Vec::new();
        matcher.engine.step_xml_func_param_raw(
            0,
            vec![false],
            BTreeSet::new(),
            make_mode(Utf8Step::Ready),
            0xC3,
            &mut out,
        );
        assert_eq!(out.len(), 1);
        let ToolCallThread::XmlFuncParamValue { mode, .. } = out.pop().unwrap() else {
            panic!("expected XmlFuncParamValue after UTF-8 lead byte");
        };

        // Incomplete UTF-8 followed by 1-byte close_tag must be rejected, not close the param.
        matcher.engine.step_xml_func_param_raw(
            0,
            vec![false],
            BTreeSet::new(),
            mode.clone(),
            b'>',
            &mut out,
        );
        assert!(
            out.is_empty(),
            "incomplete UTF-8 followed by close_tag must not transition to XmlFuncBodyWs"
        );

        // Valid continuation byte (U+00E9 'é' = 0xC3 0xA9) restores Ready, then '>' closes cleanly.
        matcher.engine.step_xml_func_param_raw(
            0,
            vec![false],
            BTreeSet::new(),
            mode,
            0xA9,
            &mut out,
        );
        assert_eq!(out.len(), 1);
        let ToolCallThread::XmlFuncParamValue { mode, .. } = out.pop().unwrap() else {
            panic!("expected XmlFuncParamValue after UTF-8 continuation byte");
        };
        matcher.engine.step_xml_func_param_raw(
            0,
            vec![false],
            BTreeSet::new(),
            mode,
            b'>',
            &mut out,
        );
        assert!(matches!(
            out.as_slice(),
            [ToolCallThread::XmlFuncBodyWs { .. }]
        ));
    }
}
