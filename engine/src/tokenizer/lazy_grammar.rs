//! Model-agnostic lazy trigger/bound grammar controller for constrained generation spans.
//!
//! During unconstrained prose or reasoning (`GrammarPhase::Unconstrained`), the controller does
//! zero bitmask work and only advances a KMP prefix-function matcher over the emitted token IDs.
//! Once a configured trigger sequence matches (or a bound token locks forced completion of the
//! remaining trigger tokens), the controller activates a `ConstraintMatcher` and produces
//! GPU-ready packed `u32` logit bitmasks (`ceil(vocab / 32)` words, bit = 1 for allowed, 0 for
//! disallowed).
//!
//! After the end-of-sequence token is emitted, all tokens except EOS are masked. Speculative
//! verification can push checkpoints up to `max_drafts + 2` and roll back across partial draft
//! rejections. Any matcher failure transitions only that request's controller to
//! `GrammarPhase::Failed(reason)` without panicking.

use std::fmt;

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
    /// A bound token locked the trigger transition; force `trigger_tokens[next_idx..]` one by one.
    ForcingTrigger { next_idx: usize },
    /// Inside a constrained span: the `ConstraintMatcher` supplies the allowed-token bitmask.
    Constrained,
    /// EOS has been observed (or a single-span constraint finished with no re-entry): only EOS is allowed.
    Finished,
    /// Per-request isolated failure: the matcher or transition reported an error.
    Failed(String),
}

/// GPU-ready packed logit bitmask (`ceil(vocab / 32)` `u32` words).
///
/// Bit `i % 32` of `words[i / 32]` is `1` when token `i` is allowed and `0` when disallowed.
/// Padding bits beyond `vocab` in the final word are always kept clear (`0`).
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

    /// Creates a bitmask that allows only `token_id` (if within `0..vocab`).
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
}

/// Host-side grammar or constraint engine invoked only while the controller is in
/// [`GrammarPhase::Constrained`].
pub trait ConstraintMatcher: Send {
    /// Writes the currently allowed token set into `mask` (already cleared and sized to `vocab`).
    fn fill_bitmask(&mut self, mask: &mut LogitBitmask) -> Result<(), ConstraintError>;

    /// Advances the constraint state by `token_id`.
    ///
    /// Returns `Ok(true)` when the constrained span has cleanly terminated, or `Ok(false)` to stay
    /// in [`GrammarPhase::Constrained`].
    fn accept_token(&mut self, token_id: u32) -> Result<bool, ConstraintError>;

    /// Pushes a state snapshot for speculative verification rollback.
    fn checkpoint(&mut self) -> Result<(), ConstraintError>;

    /// Rolls back `depth` pushed checkpoints (`depth == 0` is a no-op; `depth == 1` restores the
    /// most recent checkpoint and pops it).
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
    /// Maximum speculative draft tokens per verification round; checkpoint stack capacity is
    /// `max_drafts + 2`.
    pub max_drafts: usize,
    /// When true (default for trigger-driven spans), completing a constrained span returns to
    /// [`GrammarPhase::Unconstrained`] so another trigger can activate later in the reply.
    /// When false, completing a constrained span transitions to [`GrammarPhase::Finished`].
    pub reenter_after_span: bool,
}

impl LazyGrammarConfig {
    /// Creates a trigger-driven configuration with sensible defaults (`max_drafts = 16`,
    /// `reenter_after_span = true` when triggered or `false` when always-constrained).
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
    /// Builds a new controller. Starts in [`GrammarPhase::Constrained`] if both `trigger_tokens`
    /// and `bound_token_id` are empty, otherwise starts in [`GrammarPhase::Unconstrained`].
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

    /// Whether the next decode step requires logit masking (i.e. not in
    /// [`GrammarPhase::Unconstrained`]).
    pub fn is_constraining(&self) -> bool {
        !matches!(self.phase, GrammarPhase::Unconstrained)
    }

    /// Current KMP prefix-match length (0 while outside or at start of trigger matching).
    pub fn kmp_state(&self) -> usize {
        self.kmp_state
    }

    /// Number of active checkpoints on the speculative verify stack.
    pub fn checkpoint_depth(&self) -> usize {
        self.checkpoints.len()
    }

    /// Maximum checkpoints allowed on the speculative verify stack (`max_drafts + 2`).
    pub fn max_checkpoints(&self) -> usize {
        self.max_checkpoints
    }

    /// Borrows the underlying matcher (useful for telemetry or test assertions).
    pub fn matcher(&self) -> &M {
        &self.matcher
    }

    /// Produces the logit bitmask for the next decode step, or `Ok(None)` when unconstrained.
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

    /// Pushes a rollback checkpoint onto the speculative verify stack (capacity `max_drafts + 2`).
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

    /// Rolls back `depth` checkpoints (`depth == 0` is a no-op; `depth == 1` restores the most
    /// recent checkpoint). Rolling back past a speculative failure restores the saved healthy state.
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
    /// speculative verify round commits).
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
    /// Tries to advance the JSON envelope state across the bytes of one token piece.
    /// Returns `Some(next_state)` if valid, or `None` if the piece breaks envelope validity.
    fn step_bytes(&self, bytes: &[u8]) -> Option<Self> {
        let mut next = self.clone();
        for &b in bytes {
            if next.complete {
                // No trailing bytes allowed after the top-level JSON envelope closes.
                return None;
            }
            if !next.started {
                if b.is_ascii_whitespace() {
                    continue;
                }
                match b {
                    b'{' => {
                        next.started = true;
                        next.stack.push(b'}');
                    }
                    b'[' => {
                        next.started = true;
                        next.stack.push(b']');
                    }
                    _ => return None,
                }
                continue;
            }
            if next.in_string {
                if next.escape_next {
                    next.escape_next = false;
                } else if b == b'\\' {
                    next.escape_next = true;
                } else if b == b'"' {
                    next.in_string = false;
                } else if b < 0x20 {
                    // Unescaped control characters are invalid in JSON strings.
                    return None;
                }
                continue;
            }
            match b {
                b'"' => next.in_string = true,
                b'{' => next.stack.push(b'}'),
                b'[' => next.stack.push(b']'),
                b'}' | b']' => {
                    if next.stack.pop() != Some(b) {
                        return None;
                    }
                    if next.stack.is_empty() {
                        next.complete = true;
                    }
                }
                _ => {}
            }
        }
        Some(next)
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
}
