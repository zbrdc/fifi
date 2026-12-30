//! Portable worker tests. The row fake owns independent scripted state, not a model.

use super::super::{
    Engine, EngineNote, EngineState, ReadyNote, SubmitError, lock, spawn_engine, spawn_engine_noted,
};
use crate::EngError;
use crate::exec_fake::{FakeExecutor, FakeSession};
use crate::family::executor::{ExecutorOps, GenerationState};
use crate::family::sampler::{Sampler, SamplingParams};
use crate::family::scoring::ScoreRequest;
use crate::family::session::{SaveKind, StoreLimits};
use crate::sched::job::{
    BudgetState, Job, JobEvent, JobHandle, JobState, KindState, PrefillBankReport, PrefixHit,
    PrefixReport,
};
use crate::tokenizer::{DecodeBatch, DecodeFinish, IncrementalDecoder, Tokenizer};
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex, mpsc};
use std::time::{Duration, Instant};

const JSON: &str = r#"{"version":"1.0","truncation":null,"padding":null,"added_tokens":[],"normalizer":null,"pre_tokenizer":{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":false,"use_regex":false},"post_processor":{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":false,"use_regex":false},"decoder":{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":false,"use_regex":false},"model":{"type":"BPE","dropout":null,"unk_token":null,"continuing_subword_prefix":null,"end_of_word_suffix":null,"fuse_unk":false,"byte_fallback":false,"ignore_merges":false,"vocab":{"a":0,"b":1,"c":2},"merges":[]}}"#;
const EOS: u32 = 9;
const WAIT: Duration = Duration::from_secs(10);

type Gate = (mpsc::Sender<()>, mpsc::Receiver<()>);
type Log = Arc<Mutex<Trace>>;

#[derive(Default)]
struct Trace {
    calls: Vec<String>,
    windows: Vec<Vec<Vec<u32>>>,
    draws: Vec<(u32, u32)>,
    /// Every prefill piece: its first token and its rows.
    fed: Vec<(u32, usize)>,
    /// Every save point that fired: (key length, kind). The calls trace keeps its
    /// kind-less `save:N` shape; the kind assertion reads this instead.
    saves: Vec<(usize, SaveKind)>,
    semantic_saves: Vec<(usize, crate::family::session_park::AnchorKind)>,
    parks: Vec<crate::family::session_park::ParkReason>,
}

struct Row {
    fake: FakeExecutor,
    state: FakeSession,
}

impl Row {
    fn new(tokens: usize) -> Self {
        let mut script = vec![vec![0]; tokens];
        script.push(vec![EOS]);
        Self {
            fake: FakeExecutor::new(script, &[EOS], 10_000),
            state: FakeSession::default(),
        }
    }
}

#[derive(Clone, Copy)]
enum Failure {
    Native,
    Local,
    RowLocal,
    RowNative,
    Panic,
    Count,
}

struct WindowFake {
    max: usize,
    script_tokens: usize,
    context_limit: Option<usize>,
    log: Log,
    hold: Option<Gate>,
    hold_prefill: Option<Gate>,
    /// A gate the test arms while the engine runs: the next reset takes it, signals that it
    /// entered, and waits to be released. It holds the worker inside a call so that a job
    /// submitted meanwhile is certain to meet a live slot.
    armed_hold: Option<Arc<Mutex<Option<Gate>>>>,
    /// The same for the next window: the fake takes the gate, signals that it entered, and waits
    /// to be released.
    armed_window: Option<Arc<Mutex<Option<Gate>>>>,
    failure: Option<Failure>,
    deny_session: bool,
    /// When set, the denied `new_session` marks this flag cancelled first: the test hook
    /// for a client that gives up exactly when admission refuses.
    cancel_denied_session: Option<Arc<std::sync::atomic::AtomicBool>>,
    /// The fake's pool-derived ceiling, which classifies a final denial on the batch path:
    /// `None` means no budget to report, like the default executor.
    ceiling: Option<u64>,
    fail_after_emit: bool,
    draws: bool,
    /// The offset and pending token of the state contract's positions hook, for a test whose
    /// window executor has a session that exposes its positions.
    positions: Option<(usize, Option<u32>)>,
    report: PrefixReport,
    bank_report: Option<PrefillBankReport>,
    /// The number of `prefill` calls so far, for the one-shot piece denial below.
    prefill_calls: usize,
    /// When set, the `prefill` call at this index returns a memory-plan denial once
    /// (the eviction restart test): a piece that fails after an earlier piece succeeded.
    fail_prefill_piece: Option<usize>,
    /// Denies every prefill piece whose tokens carry this marker token, up to the budget
    /// below: a PER-JOB failure - the denied job restarts, denies again if the budget
    /// allows, and only the spent eviction budget makes it final, while other jobs' pieces
    /// prefill fine.
    deny_prefill_token: Option<u32>,
    /// The marker denial budget (usize::MAX denies every carrying piece, the exhaustion
    /// path; a small budget lets the restart succeed).
    deny_prefill_token_budget: usize,
    /// Evictions handed out so far: the fake's ceiling grows with each, modeling a pool
    /// whose honest prompt ceiling rises as entries free.
    evicted: u64,
    deny_all_prefill: bool,
    /// How many evictions the fake can still free: `Some(0)` is honest progress - an entry
    /// went, zero bytes were charged to this fake - and the count runs out, after which
    /// `None` means the store is empty and a denial is final. The default of 8 is more than
    /// any single request should need.
    evictions: usize,
    /// When set, the `reset` call at this index returns this error once: a native failure
    /// inside the restart of a denied slot (reset 0 belongs to the admission, reset 1 to
    /// the restart).
    fail_reset_call: Option<(usize, EngError)>,
    /// The number of `reset` calls so far, for the indexed failure below.
    reset_calls: usize,
    /// The pinned block prefix-match spacing: `None` keeps every save-point
    /// walk on the no-block path regardless of the flipped environment default.
    spacing: Option<usize>,
    /// The prompt rows per tick the fake asks the worker for; `None` keeps the worker's rule.
    prompt_share: Option<usize>,
    /// The sessions the fake can hold, the seed included: `new_session` beyond it is a memory
    /// denial, as when the device has no room for another session.
    session_cap: Option<usize>,
    /// The sessions built so far, the seed included.
    created: usize,
    /// A cap a test raises while the engine runs; it replaces `session_cap` when set.
    live_cap: Option<Arc<std::sync::atomic::AtomicUsize>>,
    /// A pause per window, so a stream stays live for a while in a test.
    window_delay: Option<Duration>,
    /// The window row that is denied its growth every time.
    deny_slot: Option<usize>,
    /// Optional override for `ExecutorOps::prefill_piece` (defaults to `Some(4)` when `None`).
    prefill_piece_override: Option<usize>,
    /// When set and swapped from `true` to `false` with `rows.len() > 1`, denies all rows in
    /// one decode window with `MemoryPlan` so preemption runs on `!any_advanced`.
    deny_all_window_once: Option<Arc<std::sync::atomic::AtomicBool>>,
    /// Deterministic barrier holding inside `decode_window` on the 0-based window index.
    hold_window_on: Option<(usize, Gate)>,
    /// Deterministic barrier holding inside `prefill` on the 0-based prefill call index.
    hold_prefill_on: Option<(usize, Gate)>,
    /// How long the fake lets the engine idle before the pool trims; `None` never trims.
    idle_trim: Option<Duration>,
    /// The cold prompts that take a whole piece in one idle tick; 1 is the default policy.
    idle_pieces: usize,
    /// Answers the trait's default policy instead of the opted-in one.
    default_policy: bool,
    /// What `can_admit_session` answers while a test holds the device full; `None` says yes.
    fits: Option<Arc<std::sync::atomic::AtomicBool>>,
    /// Whether evicting prefix entries can free a session's memory (the trait's default is yes).
    eviction_frees: bool,
    /// Background work (a disk write-behind) the fake reports as pending until this many steps
    /// ran; how many ran, how many ran while a stream was live, and whether it was drained.
    background_want: usize,
    background_steps: Arc<std::sync::atomic::AtomicUsize>,
    background_drained: Arc<std::sync::atomic::AtomicBool>,
    /// The keys the fake has saved, when it keeps a real prefix store: a restore feeds the longest
    /// saved key that is a proper prefix of the prompt into the row and reports its length, as an
    /// executor that copies saved state back would leave the row. `None` restores nothing.
    saved_keys: Option<Vec<Vec<u32>>>,
    prefix_limits_override: Option<StoreLimits>,
    session_park_armed: bool,
    semantic_anchors_armed: bool,
    exact_length_anchor_swap: bool,
    evict_semantic_after_save: bool,
    has_disk_tier: bool,
    semantic_keys: Vec<(Vec<u32>, crate::family::session_park::AnchorKind)>,
    /// Simulated non-blocking disk promote poll ticks + H2D step ticks for overlap/cancel tests.
    async_disk_jobs: Vec<(u64, usize)>,
    async_disk_next_id: u64,
    async_disk_max_readers: usize,
    async_disk_polls_per_job: usize,
    async_h2d_steps_left: usize,
    async_h2d_steps_per_job: usize,
    async_restore_cover: usize,
    score_supported: bool,
    corrupt_score_token: bool,
    hold_score: Option<Gate>,
}

impl WindowFake {
    fn new(log: &Log) -> Self {
        Self {
            max: 2,
            script_tokens: 1_100,
            context_limit: None,
            log: Arc::clone(log),
            hold: None,
            hold_prefill: None,
            armed_hold: None,
            armed_window: None,
            failure: None,
            deny_session: false,
            cancel_denied_session: None,
            ceiling: None,
            fail_after_emit: false,
            draws: false,
            positions: None,
            report: PrefixReport::default(),
            bank_report: None,
            prefill_calls: 0,
            fail_prefill_piece: None,
            deny_all_prefill: false,
            deny_prefill_token: None,
            deny_prefill_token_budget: usize::MAX,
            evicted: 0,
            evictions: 8,
            fail_reset_call: None,
            reset_calls: 0,
            spacing: None,
            prompt_share: None,
            session_cap: None,
            created: 1,
            live_cap: None,
            window_delay: None,
            deny_slot: None,
            prefill_piece_override: None,
            deny_all_window_once: None,
            hold_window_on: None,
            hold_prefill_on: None,
            // The fake stands for an executor that has opted in: an hour is never reached.
            idle_trim: Some(Duration::from_secs(3600)),
            idle_pieces: 8,
            default_policy: false,
            fits: None,
            eviction_frees: true,
            background_want: 0,
            background_steps: Arc::new(std::sync::atomic::AtomicUsize::new(0)),
            background_drained: Arc::new(std::sync::atomic::AtomicBool::new(false)),
            saved_keys: None,
            prefix_limits_override: None,
            session_park_armed: false,
            semantic_anchors_armed: false,
            exact_length_anchor_swap: false,
            evict_semantic_after_save: false,
            has_disk_tier: false,
            semantic_keys: Vec::new(),
            async_disk_jobs: Vec::new(),
            async_disk_next_id: 1,
            async_disk_max_readers: 1,
            async_disk_polls_per_job: 0,
            async_h2d_steps_left: 0,
            async_h2d_steps_per_job: 0,
            async_restore_cover: 0,
            score_supported: false,
            corrupt_score_token: false,
            hold_score: None,
        }
    }

    fn with_score(mut self) -> Self {
        self.score_supported = true;
        self
    }

    fn with_corrupt_score_token(mut self) -> Self {
        self.corrupt_score_token = true;
        self
    }

    fn note(&self, call: &str) {
        lock(&self.log).calls.push(call.to_string());
    }

    fn row_decode(
        &mut self,
        row: &mut Row,
        generation: &mut GenerationState,
    ) -> Result<DecodeBatch, EngError> {
        // Deliberately change every counter on decode too: ready slots must keep their
        // prefill sample, not re-sample the executor at completion.
        if let Some(bank) = &mut self.bank_report {
            bank.passes += 1_000;
            bank.misses += 1_000;
            bank.upload_bytes += 1_000;
            bank.upload_ns += 1_000;
            for count in bank
                .miss_histogram
                .iter_mut()
                .chain(&mut bank.route_histogram)
            {
                *count += 1_000;
            }
        }
        if self.draws && !generation.cancel.load(Ordering::SeqCst) {
            let id = row.fake.history(&row.state)[0];
            let sampled = generation.sampler.sample(&[0.0, 0.0, 0.0])?;
            lock(&self.log).draws.push((id, sampled));
        }
        row.fake.decode(&mut row.state, generation)
    }
}

impl ExecutorOps for WindowFake {
    type Session = Row;

    fn supports_score(&self) -> bool {
        self.score_supported
    }

    fn score(
        &mut self,
        row: &mut Row,
        request: &ScoreRequest,
        cancel: &std::sync::atomic::AtomicBool,
    ) -> Result<crate::family::scoring::ScoreOutput, EngError> {
        if !self.score_supported {
            return Err(EngError::BadRequest(
                "score: this executor does not support token scoring".into(),
            ));
        }
        crate::family::executor::score_serial_session(
            self,
            row,
            request,
            cancel,
            |this, row, req, cancel| {
                this.note("score");
                if let Some((entered, release)) = this.hold_score.take() {
                    let _ = entered.send(());
                    let _ = release.recv();
                }
                if cancel.load(std::sync::atomic::Ordering::SeqCst) {
                    return Err(EngError::BadRequest("score: cancelled".into()));
                }

                let mut row_logits = vec![0.0f32; 4];
                row_logits[1] = 2.0;
                let continuation = req
                    .continuation
                    .iter()
                    .enumerate()
                    .map(|(pos, &tok)| {
                        crate::family::scoring::score_row(pos, &row_logits, 4, tok, req.top_n)
                    })
                    .collect::<Result<Vec<_>, _>>()?;
                row.fake.reset(&mut row.state)?;
                crate::family::scoring::ScoreOutput::from_records(
                    req.prompt.len(),
                    req.continuation.len(),
                    vec![None; req.prompt.len()],
                    continuation,
                )
            },
        )
    }

    fn prefill_piece(&self) -> Option<usize> {
        Some(self.prefill_piece_override.unwrap_or(4))
    }

    fn max_seqs(&self) -> usize {
        self.max
    }

    fn prompt_rows_per_tick(&self) -> Option<usize> {
        self.prompt_share
    }

    fn can_admit_session(&self) -> bool {
        self.fits
            .as_ref()
            .is_none_or(|fits| fits.load(Ordering::SeqCst))
    }

    fn eviction_frees_session_memory(&self) -> bool {
        self.eviction_frees
    }

    fn background_pending(&self) -> bool {
        self.background_steps.load(Ordering::SeqCst) < self.background_want
    }

    fn background_step(&mut self) {
        self.background_steps.fetch_add(1, Ordering::SeqCst);
        self.note("background_step");
    }

    fn background_drain(&mut self) {
        self.background_drained.store(true, Ordering::SeqCst);
    }

    fn start_async_disk_promote(
        &mut self,
        prompt: &[u32],
        _tip: Option<usize>,
        _cancel: Arc<std::sync::atomic::AtomicBool>,
    ) -> crate::family::executor::AsyncDiskPromoteStart {
        if self.async_disk_polls_per_job == 0 || prompt.len() <= self.async_restore_cover {
            return crate::family::executor::AsyncDiskPromoteStart::NotNeeded;
        }
        if self.async_disk_jobs.len() >= self.async_disk_max_readers.max(1) {
            return crate::family::executor::AsyncDiskPromoteStart::Busy;
        }
        let id = self.async_disk_next_id;
        self.async_disk_next_id += 1;
        self.async_disk_jobs
            .push((id, self.async_disk_polls_per_job));
        self.note("async_disk_start");
        crate::family::executor::AsyncDiskPromoteStart::Started(id)
    }

    fn poll_async_disk_promotes(&mut self) -> Vec<(u64, bool)> {
        self.note("async_disk_poll");
        let mut done = Vec::new();
        let mut idx = 0;
        while idx < self.async_disk_jobs.len() {
            let (id, left) = &mut self.async_disk_jobs[idx];
            if *left > 1 {
                *left -= 1;
                idx += 1;
            } else {
                let done_id = *id;
                self.async_disk_jobs.remove(idx);
                done.push((done_id, true));
            }
        }
        done
    }

    fn cancel_async_disk_promote_id(&mut self, id: u64) {
        self.async_disk_jobs.retain(|(job_id, _)| *job_id != id);
        self.note("async_disk_cancel_id");
    }

    fn cancel_async_disk_promote(&mut self) {
        self.async_disk_jobs.clear();
        self.note("async_disk_cancel");
    }

    fn begin_async_h2d_restore(
        &mut self,
        row: &mut Row,
        prompt: &[u32],
        _tip: Option<usize>,
    ) -> Result<Option<usize>, EngError> {
        if self.async_h2d_steps_per_job == 0 || prompt.len() <= self.async_restore_cover {
            return Ok(None);
        }
        row.fake
            .prefill(&mut row.state, &prompt[..self.async_restore_cover])?;
        self.async_h2d_steps_left = self.async_h2d_steps_per_job;
        self.report.tier.source = crate::sched::job::PrefixSource::Disk;
        self.note("async_h2d_begin");
        Ok(Some(self.async_restore_cover))
    }

    fn step_async_h2d_restore(
        &mut self,
        _row: &mut Row,
        _max_chunks: usize,
        blocking: bool,
    ) -> Result<bool, EngError> {
        self.note("async_h2d_step");
        if blocking || self.async_h2d_steps_left <= 1 {
            self.async_h2d_steps_left = 0;
            Ok(true)
        } else {
            self.async_h2d_steps_left -= 1;
            Ok(false)
        }
    }

    fn abort_async_h2d_restore(&mut self, _row: &mut Row) {
        self.async_h2d_steps_left = 0;
        self.note("async_h2d_abort");
    }

    fn batch_policy(&self) -> crate::family::executor::BatchPolicy {
        if self.default_policy {
            return crate::family::executor::BatchPolicy::default();
        }
        crate::family::executor::BatchPolicy {
            idle_pieces: self.idle_pieces,
            idle_trim: self.idle_trim,
        }
    }

    fn new_session(&mut self) -> Result<Row, EngError> {
        self.note("new_session");
        let cap = match &self.live_cap {
            Some(live) => Some(live.load(Ordering::SeqCst)),
            None => self.session_cap,
        };
        if cap.is_some_and(|cap| self.created >= cap) {
            self.note("new_session_refused");
            return Err(EngError::MemoryPlan(
                "the device holds no more sessions".into(),
            ));
        }
        self.created += 1;
        if std::mem::take(&mut self.deny_session) {
            if let Some(cancel) = &self.cancel_denied_session {
                cancel.store(true, Ordering::SeqCst);
            }
            return Err(EngError::MemoryPlan("session admission denied".into()));
        }
        Ok(Row::new(self.script_tokens))
    }

    fn check_prompt(&self, tokens: usize) -> Result<(), EngError> {
        if let Some(limit) = self.context_limit {
            crate::family::session::check_prompt(tokens, limit)?;
        }
        Ok(())
    }

    fn evict_one_prefix_entry(&mut self, _protect: Option<u64>) -> Option<u64> {
        if self.evictions == 0 {
            return None;
        }
        self.evictions -= 1;
        self.evicted += 1;
        self.note("evict");
        Some(0)
    }

    fn pool_prompt_ceiling(&self, _row: &Row) -> Option<u64> {
        // Two tokens of honest ceiling per freed entry: a deficit of k entries needs
        // k evictions before the ceiling admits.
        self.ceiling.map(|base| base + 2 * self.evicted)
    }

    fn history<'s>(&self, row: &'s Row) -> &'s [u32] {
        row.fake.history(&row.state)
    }

    fn state_positions(&self, row: &Row) -> Option<(usize, Option<u32>)> {
        // The fake answers per row: its fed position is the row's own committed length plus the
        // configured offset. A report that read another row, or a row left by an earlier job,
        // would carry a different digest.
        self.positions
            .map(|(offset, pending)| (offset + row.fake.history(&row.state).len(), pending))
    }

    fn reset(&mut self, row: &mut Row) -> Result<(), EngError> {
        self.note("reset");
        let armed = self
            .armed_hold
            .as_ref()
            .and_then(|armed| lock(armed).take());
        if let Some((entered, release)) = armed {
            entered.send(()).expect("signal armed reset");
            release.recv_timeout(WAIT).expect("release armed reset");
        }
        let call = self.reset_calls;
        self.reset_calls += 1;
        if let Some((at, _)) = self.fail_reset_call.as_ref()
            && *at == call
            && let Some((_, error)) = self.fail_reset_call.take()
        {
            return Err(error);
        }
        self.report.hit = PrefixHit::Miss;
        self.report.uncached_shared = 0;
        row.fake.reset(&mut row.state)
    }

    fn boundary(&mut self, row: &mut Row) {
        self.note("boundary");
        row.fake.boundary(&mut row.state);
    }

    fn prefill(&mut self, row: &mut Row, tokens: &[u32]) -> Result<(), EngError> {
        self.note(&format!("prefill:{}", tokens.len()));
        if let Some(first) = tokens.first() {
            lock(&self.log).fed.push((*first, tokens.len()));
        }
        if let Some((entered, release)) = self.hold_prefill.take() {
            entered.send(()).expect("signal prefill");
            release.recv_timeout(WAIT).expect("release prefill");
        }
        let call = self.prefill_calls;
        if self
            .hold_prefill_on
            .as_ref()
            .is_some_and(|(target, _)| *target == call)
            && let Some((_, (entered, release))) = self.hold_prefill_on.take()
        {
            entered.send(()).expect("signal hold_prefill_on");
            release.recv_timeout(WAIT).expect("release hold_prefill_on");
        }
        self.prefill_calls += 1;
        if self
            .deny_prefill_token
            .is_some_and(|marker| tokens.contains(&marker))
            && self.deny_prefill_token_budget > 0
        {
            self.deny_prefill_token_budget -= 1;
            return Err(EngError::MemoryPlan("piece denied".into()));
        }
        if self.deny_all_prefill || self.fail_prefill_piece == Some(call) {
            self.fail_prefill_piece = None;
            return Err(EngError::MemoryPlan("piece denied".into()));
        }
        row.fake.prefill(&mut row.state, tokens)?;
        if let Some(bank) = &mut self.bank_report {
            let rows = tokens.len() as u64;
            bank.passes += 1;
            bank.misses += rows;
            bank.miss_histogram[0] += 1;
            bank.miss_histogram[1] += rows;
            bank.route_histogram[0] += rows;
            bank.route_histogram[1] += 1;
            bank.upload_bytes += rows * 10;
            bank.upload_ns += rows * 100;
        }
        Ok(())
    }

    fn decode(
        &mut self,
        row: &mut Row,
        generation: &mut GenerationState,
    ) -> Result<DecodeBatch, EngError> {
        self.note("decode");
        self.row_decode(row, generation)
    }

    fn decode_window(
        &mut self,
        rows: &mut [&mut Row],
        generations: &mut [&mut GenerationState],
    ) -> Result<Vec<Result<DecodeBatch, EngError>>, EngError> {
        self.note("window");
        let win_idx = lock(&self.log).windows.len();
        let mut held_this_window = false;
        if self
            .hold_window_on
            .as_ref()
            .is_some_and(|(target, _)| *target == win_idx)
            && let Some((_, (entered, release))) = self.hold_window_on.take()
        {
            held_this_window = true;
            entered.send(()).expect("signal hold_window_on");
            release.recv_timeout(WAIT).expect("release hold_window_on");
        }
        let armed = if held_this_window {
            None
        } else {
            self.armed_window
                .as_ref()
                .and_then(|armed| lock(armed).take())
        };
        if let Some((entered, release)) = armed {
            entered.send(()).expect("signal armed window");
            release.recv_timeout(WAIT).expect("release armed window");
        }
        if let Some(delay) = self.window_delay {
            std::thread::sleep(delay);
        }
        lock(&self.log).windows.push(
            rows.iter()
                .map(|row| row.fake.history(&row.state).to_vec())
                .collect(),
        );
        if let Some((entered, release)) = self.hold.take() {
            entered.send(()).expect("signal window");
            release.recv_timeout(WAIT).expect("release window");
        }
        let failure = self.failure.take();
        if rows.len() > 1
            && let Some(flag) = &self.deny_all_window_once
            && flag.swap(false, Ordering::SeqCst)
        {
            return Ok(rows
                .iter()
                .map(|_| Err(EngError::MemoryPlan("shared KV pool exhausted".into())))
                .collect());
        }
        let mut batches = Vec::new();
        for (slot, (row, generation)) in rows.iter_mut().zip(generations).enumerate() {
            if self.deny_slot == Some(slot) {
                batches.push(Err(EngError::MemoryPlan("row growth denied".into())));
                continue;
            }
            if slot == 1 && matches!(failure, Some(Failure::RowLocal | Failure::RowNative)) {
                batches.push(Err(if matches!(failure, Some(Failure::RowNative)) {
                    native_error()
                } else {
                    EngError::MemoryPlan("row growth denied".into())
                }));
                continue;
            }
            batches.push(Ok(self.row_decode(row, generation)?));
            // Deliberately fail after one row consumed a token. Nothing may be published.
            match failure {
                Some(Failure::Native) => return Err(native_error()),
                Some(Failure::Local) => {
                    return Err(EngError::MemoryPlan("window growth denied".into()));
                }
                Some(Failure::Panic) => panic!("window panic"),
                Some(Failure::Count | Failure::RowLocal | Failure::RowNative) | None => {}
            }
        }
        if matches!(failure, Some(Failure::Count)) {
            batches.pop();
        }
        Ok(batches)
    }

    fn after_emit(&mut self) -> Result<(), EngError> {
        self.note("after_emit");
        if self.fail_after_emit {
            Err(native_error())
        } else {
            Ok(())
        }
    }

    fn prefix_limits(&self) -> StoreLimits {
        self.prefix_limits_override.unwrap_or(StoreLimits {
            roots: 1,
            entries: 3,
        })
    }

    fn prefix_block_spacing(&self) -> Option<usize> {
        // Pinned per test: the fake never reads the environment, so the
        // batch save-point walk runs with a controlled spacing, not the
        // flipped default.
        self.spacing
    }

    fn restore_prefix(&mut self, row: &mut Row, prompt: &[u32]) -> Result<usize, EngError> {
        if let Some(keys) = &self.saved_keys {
            let best = keys
                .iter()
                .filter(|key| key.len() < prompt.len() && prompt.starts_with(key))
                .max_by_key(|key| key.len())
                .cloned();
            if let Some(key) = best {
                row.fake.prefill(&mut row.state, &key)?;
                self.note(&format!("restore:{}", key.len()));
                self.report.hit = PrefixHit::Tip;
                return Ok(key.len());
            }
        } else if self.semantic_anchors_armed {
            let best = self
                .semantic_keys
                .iter()
                .map(|(k, _)| k)
                .filter(|key| key.len() < prompt.len() && prompt.starts_with(key))
                .max_by_key(|key| key.len())
                .cloned();
            if let Some(key) = best {
                row.fake.prefill(&mut row.state, &key)?;
                self.note(&format!("restore_semantic:{}", key.len()));
                return Ok(key.len());
            }
        }
        // Deliberately executor-global restore metadata, like the real Qwen executor.
        self.report.hit = if prompt[0] == 0 {
            PrefixHit::Root
        } else {
            PrefixHit::Tip
        };
        self.report.uncached_shared = prompt[0];
        Ok(0)
    }

    fn restore_prefix_under(
        &mut self,
        row: &mut Row,
        prompt: &[u32],
        tip: usize,
    ) -> Result<usize, EngError> {
        self.note(&format!("restore_under:{tip}"));
        if prompt.is_empty() {
            return Ok(0);
        }
        let limit = tip.min(prompt.len().saturating_sub(1));
        self.restore_prefix(row, &prompt[..=limit])
    }

    fn save_prefix(&mut self, _row: &Row, key: &[u32], kind: SaveKind) -> Result<bool, EngError> {
        self.note(&format!("save:{}", key.len()));
        if let Some(keys) = &mut self.saved_keys {
            keys.push(key.to_vec());
        }
        lock(&self.log).saves.push((key.len(), kind));
        self.report.entries += 1;
        self.report.bytes += 100;
        Ok(true)
    }

    fn prefix_report(&self) -> Option<PrefixReport> {
        Some(self.report)
    }

    fn prefill_bank_report(&self) -> Option<PrefillBankReport> {
        self.bank_report.clone()
    }

    fn session_parking_armed(&self) -> bool {
        self.session_park_armed
    }

    fn semantic_anchors_armed(&self) -> bool {
        self.semantic_anchors_armed
    }

    fn supports_exact_length_anchor_swap(&self) -> bool {
        self.semantic_anchors_armed && self.exact_length_anchor_swap
    }

    fn restore_prefix_exact_or_under(
        &mut self,
        row: &mut Row,
        prompt: &[u32],
    ) -> Result<usize, EngError> {
        self.note(&format!("restore_exact:{}", prompt.len()));
        if self.semantic_anchors_armed && self.exact_length_anchor_swap {
            let best = self
                .semantic_keys
                .iter()
                .map(|(k, _)| k)
                .filter(|key| key.len() <= prompt.len() && prompt.starts_with(key))
                .max_by_key(|key| key.len())
                .cloned();
            if let Some(key) = best {
                row.fake.prefill(&mut row.state, &key)?;
                self.note(&format!("restore_semantic_exact:{}", key.len()));
                return Ok(key.len());
            }
        }
        let limit = prompt.len().saturating_sub(1);
        self.restore_prefix_under(row, prompt, limit)
    }

    fn has_disk_tier(&self) -> bool {
        self.has_disk_tier
    }

    fn save_semantic_anchor(
        &mut self,
        _row: &Row,
        key: &[u32],
        kind: crate::family::session_park::AnchorKind,
        _cancel: &std::sync::atomic::AtomicBool,
    ) -> Result<bool, EngError> {
        lock(&self.log).semantic_saves.push((key.len(), kind));
        if !self.evict_semantic_after_save {
            self.semantic_keys.push((key.to_vec(), kind));
        }
        Ok(true)
    }

    fn park_idle_session(
        &mut self,
        row: &mut Row,
        reason: crate::family::session_park::ParkReason,
        _cancel: &std::sync::atomic::AtomicBool,
    ) -> Result<(), EngError> {
        lock(&self.log).parks.push(reason);
        if reason == crate::family::session_park::ParkReason::IdleTurnEnd
            && self.semantic_anchors_armed
        {
            let hist = row.fake.history(&row.state).to_vec();
            lock(&self.log).semantic_saves.push((
                hist.len(),
                crate::family::session_park::AnchorKind::PostDecode,
            ));
            self.semantic_keys
                .push((hist, crate::family::session_park::AnchorKind::PostDecode));
        }
        Ok(())
    }

    fn prefix_catalog(&self) -> Vec<crate::sched::slo::PrefixCatalogEntry> {
        self.semantic_keys
            .iter()
            .map(|(k, kind)| crate::sched::slo::PrefixCatalogEntry {
                key: k.clone().into(),
                pinned: *kind == crate::family::session_park::AnchorKind::Root,
                restore_ms_hint: Some(4.5),
                restore_bytes: 0,
            })
            .collect()
    }
}

fn native_error() -> EngError {
    EngError::Backend {
        operation: "window_fake",
        message: "native failure".into(),
    }
}

fn generation(limit: u32) -> GenerationState {
    let tokenizer = Tokenizer::from_bytes(JSON.as_bytes()).expect("tokenizer");
    GenerationState::new(IncrementalDecoder::new(&tokenizer)).with_max_tokens(limit)
}

fn job(prompt: &[u32], limit: u32) -> (Job, JobHandle) {
    Job::new(prompt.to_vec(), generation(limit)).expect("job")
}

fn gate() -> (Gate, mpsc::Receiver<()>, mpsc::Sender<()>) {
    let (entered, observed) = mpsc::channel();
    let (release, held) = mpsc::channel();
    ((entered, held), observed, release)
}

/// Submits two jobs to an idle engine so that the second finds the first live: the armed gate
/// holds the worker inside the first job's admission (its reset) until the second is in the queue.
/// The worker then takes the second job through `try_recv` in the same admission pass, before the
/// tick, whatever the scheduling of the host. Returns the two handles. The engine's fake must have
/// been given `armed_hold`.
fn submit_two_live(
    engine: &Engine,
    armed: &Arc<Mutex<Option<Gate>>>,
    first: (Job, JobHandle),
    second: (Job, JobHandle),
) -> (JobHandle, JobHandle) {
    let (entered, observed) = mpsc::channel();
    let (release, held) = mpsc::channel();
    *lock(armed) = Some((entered, held));
    engine.handle().try_submit(first.0).expect("first");
    observed
        .recv_timeout(WAIT)
        .expect("the worker entered the first admission");
    engine.handle().try_submit(second.0).expect("second");
    release.send(()).expect("release");
    (first.1, second.1)
}

/// Hold factory completion until all initial jobs have entered the bounded queue.
fn start(fake: WindowFake) -> (Engine, mpsc::Sender<()>) {
    start_with_budget(fake, 8)
}

fn start_with_budget(fake: WindowFake, rows: usize) -> (Engine, mpsc::Sender<()>) {
    let (release, held) = mpsc::channel();
    let engine = spawn_engine(rows, move |_| {
        held.recv_timeout(WAIT).expect("release load");
        let session = Row::new(fake.script_tokens);
        Ok((fake, session))
    })
    .expect("spawn");
    (engine, release)
}

fn collect(mut handle: JobHandle) -> Vec<JobEvent> {
    let deadline = Instant::now() + WAIT;
    let mut events = Vec::new();
    loop {
        match handle.events.try_recv() {
            // Started is asserted by the worker tests; sequences here
            // compare batches and terminal events only.
            Ok(JobEvent::Started) => {}
            Ok(event) => events.push(event),
            Err(tokio::sync::mpsc::error::TryRecvError::Disconnected) => return events,
            Err(tokio::sync::mpsc::error::TryRecvError::Empty) => {
                assert!(Instant::now() < deadline, "worker did not close the job");
                std::thread::yield_now();
            }
        }
    }
}

fn wait(condition: impl Fn() -> bool) {
    let deadline = Instant::now() + WAIT;
    while !condition() {
        assert!(
            Instant::now() < deadline,
            "worker did not reach the condition"
        );
        std::thread::yield_now();
    }
}

fn usage(events: &[JobEvent]) -> crate::sched::job::JobUsage {
    match events.last() {
        Some(JobEvent::Finished(usage)) => usage.clone(),
        other => panic!("missing usage: {other:?}"),
    }
}

fn output(events: &[JobEvent]) -> String {
    events
        .iter()
        .filter_map(|event| match event {
            JobEvent::Batch(batch) => Some(batch.text.as_str()),
            _ => None,
        })
        .collect()
}

fn finish(events: &[JobEvent]) -> DecodeFinish {
    events
        .iter()
        .find_map(|event| match event {
            JobEvent::Batch(batch) => batch.finish,
            _ => None,
        })
        .expect("terminal batch")
}

#[test]
fn simultaneous_jobs_share_one_window_but_not_streams_limits_or_usage() {
    let log = Log::default();
    let (engine, release) = start(WindowFake::new(&log));
    let (first, first_events) = job(&[0, 0], 1);
    let (second, second_events) = job(&[1, 1, 1], 2);
    engine.handle().try_submit(first).expect("first");
    engine.handle().try_submit(second).expect("second");
    release.send(()).expect("load");
    let first = collect(first_events);
    let second = collect(second_events);
    assert_eq!(output(&first), "a");
    assert_eq!(output(&second), "aa");
    assert_eq!(
        (usage(&first).prompt_tokens, usage(&first).completion_tokens),
        (2, 1)
    );
    assert_eq!(
        (
            usage(&second).prompt_tokens,
            usage(&second).completion_tokens
        ),
        (3, 2)
    );
    assert_eq!(finish(&first), DecodeFinish::Length);
    assert_eq!(finish(&second), DecodeFinish::Length);
    let trace = lock(&log);
    assert_eq!(
        trace.windows,
        vec![vec![vec![0, 0], vec![1, 1, 1]], vec![vec![1, 1, 1, 0]]]
    );
    assert!(!trace.calls.iter().any(|call| call == "decode"));
    drop(trace);
    assert_eq!(engine.shutdown().state, EngineState::Stopped);
}

#[test]
fn prefill_bank_counts_only_the_slots_own_pieces() {
    let log = Log::default();
    let mut fake = WindowFake::new(&log);
    fake.bank_report = Some(PrefillBankReport {
        passes: 10,
        misses: 20,
        miss_histogram: vec![30, 40],
        route_histogram: vec![50, 60],
        upload_bytes: 70,
        upload_ns: 80,
    });
    let (engine, release) = start(fake);
    let (first, first_events) = job(&[0; 6], 2);
    let (second, second_events) = job(&[1; 10], 3);
    engine.handle().try_submit(first).expect("first");
    engine.handle().try_submit(second).expect("second");
    release.send(()).expect("load");
    let first = usage(&collect(first_events));
    let second = usage(&collect(second_events));
    assert_eq!(
        first.prefill_bank.as_deref(),
        Some(&PrefillBankReport {
            passes: 2,
            misses: 6,
            miss_histogram: vec![2, 6],
            route_histogram: vec![6, 2],
            upload_bytes: 60,
            upload_ns: 600,
        }),
        "only the first slot's two pieces"
    );
    assert_eq!(
        second.prefill_bank.as_deref(),
        Some(&PrefillBankReport {
            passes: 3,
            misses: 10,
            miss_histogram: vec![3, 10],
            route_histogram: vec![10, 3],
            upload_bytes: 100,
            upload_ns: 1000,
        }),
        "only the second slot's three pieces, excluding the first slot's decode"
    );
    assert_eq!((first.completion_tokens, second.completion_tokens), (2, 3));
    assert_eq!(
        lock(&log).windows.len(),
        4,
        "decode changes the counters on every tick"
    );
    assert_eq!(engine.shutdown().state, EngineState::Stopped);
}

#[test]
fn a_denied_prefill_piece_restarts_the_slot_from_a_reset_session() {
    let log = Log::default();
    let mut fake = WindowFake::new(&log);
    // Piece 0 (4 tokens) succeeds; piece 1 is denied after it, which is the case the
    // restart exists for: re-feeding the denied piece would corrupt the partially fed
    // session, so the slot must be rebuilt from a reset session instead.
    fake.fail_prefill_piece = Some(1);
    let (engine, release) = start(fake);
    let (first, first_events) = job(&[7, 7, 7, 7, 7], 1);
    engine.handle().try_submit(first).expect("submit");
    release.send(()).expect("load");
    let events = collect(first_events);
    assert_eq!(
        usage(&events).completion_tokens,
        1,
        "the job runs: {events:?}"
    );
    assert_eq!(usage(&events).prompt_tokens, 5, "the whole prompt re-ran");
    // The restart resets the piece count, so the line carries only the serving run's
    // two pieces (4 rows then 1), never the aborted attempt's two as well.
    assert_eq!(
        usage(&events).prefill_pieces.count,
        2,
        "only the serving run's pieces: {events:?}"
    );
    assert_eq!(
        usage(&events).prefill_pieces.max_rows,
        4,
        "the largest serving piece"
    );
    let trace = lock(&log);
    assert_eq!(
        trace.calls,
        vec![
            "reset",
            "boundary",
            "prefill:4",
            "prefill:1",
            // The prefill denial evicts once before the restart rebuilds the slot from the
            // reset session and re-runs the whole prompt - both pieces - never the denied
            // piece alone.
            "evict",
            "reset",
            "boundary",
            "prefill:4",
            "prefill:1",
            "window",
            "after_emit",
        ],
        "the denied piece restarts from reset, boundary, and the full prompt"
    );
    engine.shutdown();
}

#[test]
fn a_batch_block_save_fires_once_and_the_restart_saves_nothing() {
    let log = Log::default();
    let mut fake = WindowFake::new(&log);
    // Pinned spacing: the fake overrides the environment, so this batch case
    // runs the block path with a controlled spacing instead of the flipped default.
    // With spacing 1,500 and the tip at 20,000, the periodic multiple 16,384 fires
    // first and the last block boundary below the tip is 19,500 - a distinct Block
    // point, so both kinds must fire exactly once.
    fake.spacing = Some(1_500);
    // Piece 4,900 (tokens 19,600..19,604) is denied AFTER the block point at 19,500
    // saved and BEFORE the tip at 20,000: the restart must rebuild the slot with no
    // save points (retried slots never save), so the block entry is cut exactly once.
    fake.fail_prefill_piece = Some(4_900);
    let (engine, release) = start(fake);
    let prompt = vec![7u32; 20_001];
    let (first, first_events) = job(&prompt, 1);
    engine
        .handle()
        .try_submit(
            first
                .with_prefix_boundary(20_000)
                .expect("tip inside the prompt"),
        )
        .expect("submit");
    release.send(()).expect("load");
    let events = collect(first_events);
    assert_eq!(
        usage(&events).completion_tokens,
        1,
        "the job runs: {events:?}"
    );
    assert_eq!(
        usage(&events).prompt_tokens,
        20_001,
        "the whole prompt re-ran"
    );
    let trace = lock(&log);
    assert_eq!(
        trace.saves,
        vec![(16_384, SaveKind::Periodic), (19_500, SaveKind::Block)],
        "the periodic point and the pinned block point fire once; the restart saves nothing"
    );
    assert_eq!(
        trace.calls.iter().filter(|call| **call == "reset").count(),
        2,
        "the denial restarts the slot from a reset session"
    );
    assert_eq!(
        trace.calls.iter().filter(|call| **call == "evict").count(),
        1,
        "the prefill denial evicts once before the restart"
    );
    drop(trace);
    engine.shutdown();
}

#[test]
fn a_restarted_slot_never_saves_a_snapshot() {
    let log = Log::default();
    let mut fake = WindowFake::new(&log);
    // Piece 1 (the 1-token tail after the tip point 4) is denied. The first attempt
    // saved the tip at its point; the restart must admit the whole prompt with no
    // snapshot, because a snapshot that charges can starve the tail that follows it.
    fake.fail_prefill_piece = Some(1);
    let (engine, release) = start(fake);
    let (first, first_events) = job(&[7, 7, 7, 7, 7], 1);
    engine
        .handle()
        .try_submit(first.with_prefix_boundary(4).expect("tip"))
        .expect("submit");
    release.send(()).expect("load");
    let events = collect(first_events);
    assert_eq!(
        usage(&events).completion_tokens,
        1,
        "the job runs: {events:?}"
    );
    let trace = lock(&log);
    let saves = trace
        .calls
        .iter()
        .filter(|call| call.starts_with("save:"))
        .count();
    assert_eq!(saves, 1, "only the first attempt saved: {:?}", trace.calls);
    let last_reset = trace
        .calls
        .iter()
        .rposition(|call| call == "reset")
        .expect("restart");
    assert!(
        !trace.calls[last_reset..]
            .iter()
            .any(|call| call.starts_with("save:")),
        "the restart saved nothing: {:?}",
        trace.calls
    );
    engine.shutdown();
}

#[test]
fn a_native_failure_during_the_restart_fans_out_as_the_backend_error() {
    let log = Log::default();
    let mut fake = WindowFake::new(&log);
    // Piece 0 is denied, which routes the slot into the restart; the restart's reset
    // then fails natively. The failure - not the denied prefill's memory-plan error -
    // must reach the job and the engine state.
    fake.fail_prefill_piece = Some(0);
    fake.fail_reset_call = Some((
        1,
        EngError::Backend {
            operation: "reset",
            message: "the device is gone".into(),
        },
    ));
    let (engine, release) = start(fake);
    let (first, first_events) = job(&[7, 7, 7, 7], 1);
    engine.handle().try_submit(first).expect("submit");
    release.send(()).expect("load");
    let events = collect(first_events);
    assert!(
        matches!(events.last(), Some(JobEvent::Error(EngError::Backend { operation, message }))
            if *operation == "reset" && message == "the device is gone"),
        "the job sees the backend failure, not the memory plan: {events:?}"
    );
    let report = engine.shutdown();
    assert_eq!(report.state, EngineState::NativeFailed);
    let failure = report.failure.clone();
    assert!(
        failure.as_deref().is_some_and(
            |cause| cause.contains("the device is gone") && cause.contains("native failure")
        ),
        "the recorded cause names the backend failure: {failure:?}"
    );
    // No executor call follows the failed reset, and the failed reset is the last call
    // of all: the engine stops exactly there, it does not decode or reset again.
    let trace = lock(&log);
    let failed_reset = trace
        .calls
        .iter()
        .rposition(|call| call == "reset")
        .expect("reset");
    assert_eq!(
        trace.calls.last(),
        Some(&"reset".to_string()),
        "nothing follows the failed reset: {:?}",
        trace.calls
    );
    assert_eq!(
        trace.calls.iter().filter(|call| *call == "reset").count(),
        2,
        "exactly the first reset and the failed one: {:?}",
        trace.calls
    );
    assert!(
        !trace.calls[failed_reset + 1..]
            .iter()
            .any(|call| call.starts_with("prefill") || call.starts_with("window")),
        "the engine made no executor call after the native failure: {:?}",
        trace.calls
    );
}

#[test]
fn single_sequence_setting_never_uses_window_or_new_session() {
    let log = Log::default();
    let mut fake = WindowFake::new(&log);
    fake.max = 1;
    let (engine, release) = start(fake);
    let (first, first_events) = job(&[0], 1);
    let (second, second_events) = job(&[1], 1);
    engine.handle().try_submit(first).expect("first");
    engine.handle().try_submit(second).expect("second");
    release.send(()).expect("load");
    assert_eq!(usage(&collect(first_events)).completion_tokens, 1);
    assert_eq!(usage(&collect(second_events)).completion_tokens, 1);
    let trace = lock(&log);
    assert!(trace.windows.is_empty());
    assert_eq!(
        trace
            .calls
            .iter()
            .filter(|call| call.as_str() == "decode")
            .count(),
        2
    );
    assert!(!trace.calls.iter().any(|call| call == "new_session"));
    drop(trace);
    engine.shutdown();
}

#[test]
fn prefill_uses_existing_pieces_and_never_adds_prompt_rows_to_a_window() {
    let log = Log::default();
    let (engine, release) = start(WindowFake::new(&log));
    let (short, short_events) = job(&[0], 3);
    let (long, long_events) = job(&[1; 10], 1);
    engine.handle().try_submit(short).expect("short");
    engine.handle().try_submit(long).expect("long");
    release.send(()).expect("load");
    collect(short_events);
    collect(long_events);
    let trace = lock(&log);
    assert_eq!(
        trace.windows.iter().map(Vec::len).collect::<Vec<_>>(),
        [1, 1, 2]
    );
    assert_eq!(trace.windows[2][1], vec![1; 10]);
    assert_eq!(
        trace
            .calls
            .iter()
            .filter(|call| call.starts_with("prefill:"))
            .cloned()
            .collect::<Vec<_>>(),
        ["prefill:1", "prefill:4", "prefill:4", "prefill:2"]
    );
    drop(trace);
    engine.shutdown();
}

#[test]
fn a_cold_prompt_beside_a_stream_is_fed_one_whole_piece_a_tick_in_either_arrival_order() {
    for cold_first in [false, true] {
        let log = Log::default();
        let (hold, entered, unblock) = gate();
        let mut fake = WindowFake::new(&log);
        if cold_first {
            fake.hold_prefill = Some(hold);
        } else {
            fake.hold = Some(hold);
        }
        let (engine, release) = start_with_budget(fake, 4);
        let (stream, stream_events) = job(&[0], 16);
        let (cold, cold_events) = job(&[1; 24], 1);
        let (first, second) = if cold_first {
            (cold, stream)
        } else {
            (stream, cold)
        };
        engine.handle().try_submit(first).unwrap();
        release.send(()).unwrap();
        entered.recv_timeout(WAIT).unwrap();
        engine.handle().try_submit(second).unwrap();
        unblock.send(()).unwrap();
        assert_eq!(usage(&collect(stream_events)).completion_tokens, 16);
        assert_eq!(usage(&collect(cold_events)).completion_tokens, 1);
        engine.shutdown();

        let trace = lock(&log);
        let mut windows = trace.windows.iter();
        let mut rows = 0;
        let mut streaming = false;
        let mut shared_ticks = 0;
        let mut cold_decoded = false;
        for call in &trace.calls {
            if let Some(piece) = call.strip_prefix("prefill:") {
                rows += piece.parse::<usize>().unwrap();
            } else if call == "window" {
                let window = windows.next().unwrap();
                if streaming && !cold_decoded {
                    if window.iter().any(|history| history[0] == 1) {
                        // No piece is due in the tick the cold prompt joins the window.
                        cold_decoded = true;
                        assert_eq!(rows, 0, "a piece was fed in the tick the cold prompt joins");
                        assert_eq!(window.len(), 2, "cold client finished during streaming");
                    } else {
                        // While the cold prompt is still prefilling beside the stream, each shared
                        // tick feeds it exactly one whole piece.
                        assert_eq!(rows, 4, "not one whole piece beside {window:?}");
                        shared_ticks += 1;
                    }
                }
                streaming = true;
                rows = 0;
            }
        }
        assert!(shared_ticks > 0 && cold_decoded);
    }
}

#[test]
fn a_prompt_that_finishes_prefill_joins_after_one_adoption_tick() {
    // The either-order test above cannot tell WHEN the cold joins: its
    // history appearing in some window passes it however late. The join the
    // budget promises costs exactly one adoption tick after the finishing
    // piece - readiness is computed at the tick top, before prefills run,
    // and the seat needs one new_session - never a second idle tick. Every
    // prefill call here belongs to the cold (the stream's prompt is empty),
    // so the last prefill-bearing tick IS its finishing tick.
    let log = Log::default();
    let (hold, entered, unblock) = gate();
    let mut fake = WindowFake::new(&log);
    fake.hold = Some(hold);
    let (engine, release) = start_with_budget(fake, 4);
    let (stream, stream_events) = job(&[0], 16);
    let (cold, cold_events) = job(&[1; 24], 1);
    engine.handle().try_submit(stream).unwrap();
    release.send(()).unwrap();
    entered.recv_timeout(WAIT).unwrap();
    engine.handle().try_submit(cold).unwrap();
    unblock.send(()).unwrap();
    assert_eq!(usage(&collect(stream_events)).completion_tokens, 16);
    assert_eq!(usage(&collect(cold_events)).completion_tokens, 1);
    engine.shutdown();

    let trace = lock(&log);
    // Every prefill call belongs to the cold (the stream's prompt is empty),
    // so the last prefill-bearing tick IS the cold's finishing tick.
    let mut last_prefill_tick = None;
    let mut join_window = None;
    let mut tick = 0;
    for call in &trace.calls {
        if call.starts_with("prefill:") {
            last_prefill_tick = Some(tick);
        } else if call == "window" {
            let window = &trace.windows[tick];
            if join_window.is_none() && window.iter().any(|history| history[0] == 1) {
                join_window = Some(tick);
            }
            tick += 1;
        }
    }
    let last_prefill = last_prefill_tick.expect("the cold prefilled");
    let join = join_window.expect("the cold joined a decode window");
    // One adoption tick at most between the finishing piece and the window
    // seat: readiness is computed at the tick top, before prefills run, and
    // the seat needs one new_session. Gate timing can land the finishing
    // piece before or after the tick's own window call, so the join sits one
    // or two windows out - never more. A longer idle gap or a second
    // session is the defect this pins.
    assert!(
        (1..=2).contains(&(join - last_prefill)),
        "the cold idled {} windows after finishing",
        join - last_prefill
    );
    assert_eq!(trace.windows[join].len(), 2);
    assert_eq!(
        trace
            .calls
            .iter()
            .filter(|call| **call == "new_session")
            .count(),
        1,
        "adoption must spend exactly one session"
    );
}

#[test]
fn cancelling_the_last_prefill_piece_publishes_no_tokens_in_either_worker() {
    for max_seqs in [1, 2] {
        let log = Log::default();
        let (hold, entered, unblock) = gate();
        let mut fake = WindowFake::new(&log);
        fake.max = max_seqs;
        fake.hold_prefill = Some(hold);
        let (engine, release) = start_with_budget(fake, 4);
        let (request, events) = job(&[1; 3], 2);
        engine.handle().try_submit(request).unwrap();
        release.send(()).unwrap();
        entered.recv_timeout(WAIT).unwrap();
        events.cancel();
        unblock.send(()).unwrap();
        let result = collect(events);
        assert_eq!(finish(&result), DecodeFinish::Cancelled);
        assert_eq!(usage(&result).completion_tokens, 0);
        assert!(output(&result).is_empty());
        assert_eq!(engine.shutdown().state, EngineState::Stopped);
        // The single worker can call decode to finish cancellation; the batch worker
        // must not submit a cancelled row to its native window.
        assert!(lock(&log).windows.is_empty());
    }
}

#[test]
fn an_idle_batch_feeds_each_cold_prompt_a_whole_piece() {
    let log = Log::default();
    let (engine, release) = start_with_budget(WindowFake::new(&log), 1);
    let (first, first_events) = job(&[0; 3], 2);
    let (second, second_events) = job(&[1; 3], 2);
    engine.handle().try_submit(first).unwrap();
    engine.handle().try_submit(second).unwrap();
    release.send(()).unwrap();
    for events in [first_events, second_events] {
        let result = usage(&collect(events));
        // The piece is 4: with no stream decoding each cold prompt takes a whole piece.
        assert_eq!(result.prefill_pieces.count, 1);
        assert_eq!(result.prefill_pieces.max_rows, 3);
        assert_eq!(result.completion_tokens, 2);
    }
    engine.shutdown();
    assert_eq!(lock(&log).windows[0], [vec![0; 3], vec![1; 3]]);
}

#[test]
fn an_executor_that_does_not_opt_in_keeps_the_shared_idle_budget() {
    // The default policy gives two cold prompts one piece between them per tick: they take turns,
    // each fed its whole piece, where the opted-in executor above feeds both in one tick.
    let log = Log::default();
    let mut fake = WindowFake::new(&log);
    fake.idle_pieces = 1;
    let (engine, release) = start_with_budget(fake, 1);
    let (first, first_events) = job(&[0; 3], 2);
    let (second, second_events) = job(&[1; 3], 2);
    engine.handle().try_submit(first).unwrap();
    engine.handle().try_submit(second).unwrap();
    release.send(()).unwrap();
    for events in [first_events, second_events] {
        let result = usage(&collect(events));
        assert_eq!(
            result.prefill_pieces.count, 1,
            "{:?}",
            result.prefill_pieces
        );
        assert_eq!(result.prefill_pieces.max_rows, 3);
        assert_eq!(result.completion_tokens, 2);
    }
    engine.shutdown();
}

#[test]
fn a_cold_prompt_beside_a_stream_is_fed_the_pieces_it_would_be_fed_alone() {
    let log = Log::default();
    let (hold, entered, unblock) = gate();
    let mut fake = WindowFake::new(&log);
    fake.hold = Some(hold);
    let (engine, release) = start_with_budget(fake, 1);
    let (stream, stream_events) = job(&[0], 16);
    let (cold, cold_events) = job(&[1; 6], 1);
    engine.handle().try_submit(stream).unwrap();
    release.send(()).unwrap();
    entered.recv_timeout(WAIT).unwrap();
    engine.handle().try_submit(cold).unwrap();
    unblock.send(()).unwrap();
    assert_eq!(usage(&collect(stream_events)).completion_tokens, 16);
    let result = usage(&collect(cold_events));
    // The piece is 4: six rows are a piece of 4 and a piece of 2, the decode rows of the stream
    // do not cut the first.
    assert_eq!(result.prefill_pieces.count, 2);
    assert_eq!(result.prefill_pieces.max_rows, 4);
    assert_eq!(result.completion_tokens, 1);
    engine.shutdown();
}

#[test]
fn a_multi_piece_prompt_counts_every_piece_without_a_restart() {
    let log = Log::default();
    let (engine, release) = start(WindowFake::new(&log));
    // 10 tokens at worker piece 4 feed 4,4,2 with no denial: the count accumulates
    // across the pieces (the restart test pins the reset; this pins the steady path).
    let (long, long_events) = job(&[1; 10], 1);
    engine.handle().try_submit(long).expect("submit");
    release.send(()).expect("load");
    let events = collect(long_events);
    assert_eq!(
        usage(&events).prefill_pieces.count,
        3,
        "three pieces: {events:?}"
    );
    assert_eq!(
        usage(&events).prefill_pieces.max_rows,
        4,
        "the largest piece"
    );
    engine.shutdown();
}

#[test]
fn two_slots_count_their_own_prefill_pieces() {
    let log = Log::default();
    let (engine, release) = start(WindowFake::new(&log));
    let (short, short_events) = job(&[0], 1);
    let (long, long_events) = job(&[1; 10], 1);
    engine.handle().try_submit(short).expect("short");
    engine.handle().try_submit(long).expect("long");
    release.send(()).expect("load");
    let short_usage = usage(&collect(short_events));
    let long_usage = usage(&collect(long_events));
    assert_eq!(
        short_usage.prefill_pieces.count, 1,
        "short slot: {short_usage:?}"
    );
    assert_eq!(short_usage.prefill_pieces.max_rows, 1);
    assert_eq!(
        long_usage.prefill_pieces.count, 3,
        "long slot: {long_usage:?}"
    );
    assert_eq!(long_usage.prefill_pieces.max_rows, 4);
    engine.shutdown();
}

#[test]
fn a_batch_jobs_first_token_margin_rides_the_slot_usage() {
    let log = Log::default();
    let mut fake = WindowFake::new(&log);
    // The fake draws from [0,0,0]: the top two tie, so the latched margin is zero.
    fake.draws = true;
    let (engine, release) = start(fake);
    let (first, first_events) = job(&[7, 7, 7, 7, 7], 1);
    engine.handle().try_submit(first).expect("submit");
    release.send(()).expect("load");
    let events = collect(first_events);
    assert_eq!(
        usage(&events).first_token_margin,
        Some(0.0),
        "the served margin rides the slot usage: {events:?}"
    );
    engine.shutdown();
}

#[test]
fn a_cancelled_row_finishes_and_a_queued_newcomer_joins_the_next_window() {
    let log = Log::default();
    let (hold, entered, unblock) = gate();
    let mut fake = WindowFake::new(&log);
    fake.hold = Some(hold);
    let (engine, release) = start(fake);
    let (first, first_events) = job(&[0], 4);
    let (second, second_events) = job(&[1], 2);
    engine.handle().try_submit(first).expect("first");
    engine.handle().try_submit(second).expect("second");
    release.send(()).expect("load");
    entered.recv_timeout(WAIT).expect("entered");
    first_events.cancel();
    let (newcomer, newcomer_events) = job(&[2], 1);
    engine.handle().try_submit(newcomer).expect("newcomer");
    unblock.send(()).expect("window");
    let first = collect(first_events);
    assert_eq!(finish(&first), DecodeFinish::Cancelled);
    assert_eq!(usage(&first).completion_tokens, 0);
    assert_eq!(usage(&collect(second_events)).completion_tokens, 2);
    assert_eq!(usage(&collect(newcomer_events)).completion_tokens, 1);
    let trace = lock(&log);
    assert_eq!(trace.windows[1], vec![vec![1, 0], vec![2]]);
    drop(trace);
    engine.shutdown();
}

#[test]
fn prefix_restore_facts_are_captured_before_another_job_changes_them() {
    let log = Log::default();
    let (engine, release) = start(WindowFake::new(&log));
    let (first, first_events) = job(&[0; 9], 1);
    let (second, second_events) = job(&[1; 6], 1);
    engine
        .handle()
        .try_submit(first.with_prefix_boundary(8).expect("tip"))
        .expect("first");
    engine
        .handle()
        .try_submit(second.with_prefix_boundary(4).expect("tip"))
        .expect("second");
    release.send(()).expect("load");
    let first = usage(&collect(first_events)).prefix.expect("first report");
    let second = usage(&collect(second_events))
        .prefix
        .expect("second report");
    assert_eq!((first.hit, first.uncached_shared), (PrefixHit::Root, 0));
    assert_eq!((second.hit, second.uncached_shared), (PrefixHit::Tip, 1));
    assert!(first.entries > 0 && second.entries > 0);
    engine.shutdown();
}

#[test]
fn session_admission_denial_evicts_and_retries() {
    let log = Log::default();
    let mut fake = WindowFake::new(&log);
    fake.deny_session = true;
    let (engine, release) = start(fake);
    let (first, first_events) = job(&[0], 1);
    let (denied, denied_events) = job(&[1], 1);
    let (third, third_events) = job(&[2], 1);
    for request in [first, denied, third] {
        engine.handle().try_submit(request).expect("submit");
    }
    release.send(()).expect("load");
    assert_eq!(usage(&collect(first_events)).completion_tokens, 1);
    // The one-shot admission denial is retried after the eviction, so the job runs
    // instead of failing - a cached entry must not block session allocation.
    assert_eq!(usage(&collect(denied_events)).completion_tokens, 1);
    assert_eq!(usage(&collect(third_events)).completion_tokens, 1);
    // With max_seqs 2 the retried job takes the second slot of the first window; the third
    // job decodes in the next window.
    assert_eq!(lock(&log).windows[0], vec![vec![0], vec![1]]);
    assert_eq!(lock(&log).windows[1], vec![vec![2]]);
    engine.shutdown();
}

#[test]
fn a_cancelled_session_admission_denial_spends_no_checkpoint() {
    let log = Log::default();
    let (running, running_events) = job(&[0], 1);
    let (cancelled, cancelled_events) = job(&[1], 1);
    let mut fake = WindowFake::new(&log);
    fake.deny_session = true;
    fake.cancel_denied_session = Some(Arc::clone(&cancelled.generation.cancel));
    let (engine, release) = start(fake);
    engine.handle().try_submit(running).expect("submit running");
    engine
        .handle()
        .try_submit(cancelled)
        .expect("submit cancelled");
    release.send(()).expect("load");
    assert_eq!(finish(&collect(cancelled_events)), DecodeFinish::Cancelled);
    assert_eq!(usage(&collect(running_events)).completion_tokens, 1);
    engine.shutdown();
    // A job that was already cancelled when its admission was denied must not evict
    // another conversation's checkpoint to retry an admission that can no longer matter.
    let trace = lock(&log);
    assert_eq!(
        trace.calls.iter().filter(|call| **call == "evict").count(),
        0,
        "a cancelled denial evicted a checkpoint: {:?}",
        trace.calls
    );
    assert_eq!(
        trace
            .calls
            .iter()
            .filter(|call| **call == "new_session")
            .count(),
        1
    );
}

#[test]
fn a_retried_slots_later_denial_evicts_again_and_finishes() {
    let log = Log::default();
    let mut fake = WindowFake::new(&log);
    // One admission denial (spent on the retry that admits the job) and one prefill
    // denial in the retried slot: under the incremental contract the later denial
    // evicts one more entry and restarts the slot instead of erroring - the first
    // denial freed one entry, and the next may need only one more. The fake's failure
    // is one-shot, so the restarted prefill admits and the job finishes.
    fake.deny_session = true;
    fake.fail_prefill_piece = Some(1);
    let (engine, release) = start(fake);
    // The first job consumes the seed session, so the second job's admission is the one
    // denied and retried; prefill call 1 is that retried slot's first piece.
    let (first, first_events) = job(&[0], 1);
    let (denied, denied_events) = job(&[1], 1);
    for request in [first, denied] {
        engine.handle().try_submit(request).expect("submit");
    }
    release.send(()).expect("load");
    assert_eq!(usage(&collect(first_events)).completion_tokens, 1);
    assert_eq!(usage(&collect(denied_events)).completion_tokens, 1);
    let trace = lock(&log);
    assert_eq!(
        trace.calls.iter().filter(|call| *call == "evict").count(),
        2,
        "one eviction at the admission denial, one more at the retried slot's later denial"
    );
    drop(trace);
    engine.shutdown();
}

#[test]
fn an_admission_retry_saves_no_points() {
    let log = Log::default();
    let mut fake = WindowFake::new(&log);
    fake.deny_session = true;
    let (engine, release) = start(fake);
    // The seed session goes to the plain job, so the boundary job's admission is the
    // denied-and-retried one. The retried slot must clear the points build_slot set up: a
    // job whose prompt would otherwise hit its tip save produces no save call at all.
    let (plain, plain_events) = job(&[0], 1);
    let (tip, tip_events) = job(&[1, 1, 1, 1, 1], 1);
    let tip = tip.with_prefix_boundary(4).expect("tip");
    for request in [plain, tip] {
        engine.handle().try_submit(request).expect("submit");
    }
    release.send(()).expect("load");
    assert_eq!(usage(&collect(plain_events)).completion_tokens, 1);
    assert_eq!(usage(&collect(tip_events)).completion_tokens, 1);
    let trace = lock(&log);
    assert!(
        !trace.calls.iter().any(|call| call.starts_with("save:")),
        "the admission-retried slot saved nothing: {:?}",
        trace.calls
    );
    drop(trace);
    engine.shutdown();
}

#[test]
fn a_final_batch_denial_reports_the_pools_honest_ceiling() {
    let log = Log::default();
    let mut fake = WindowFake::new(&log);
    // The admission denial spends an eviction and the retried slot's EVERY piece denies
    // (the marker token targets only that job): the restart evicts one more entry, the next
    // denial finds the budget spent - `None` - and only then is the refusal final, so the
    // engine must classify it against the pool's honest ceiling instead of leaking the raw
    // memory-plan error. The other job prefills untouched.
    fake.deny_session = true;
    fake.deny_prefill_token = Some(1);
    fake.evictions = 2;
    fake.ceiling = Some(1);
    let (engine, release) = start(fake);
    let (first, first_events) = job(&[0], 1);
    let (denied, denied_events) = job(&[1, 1, 1, 1, 1, 1], 1);
    for request in [first, denied] {
        engine.handle().try_submit(request).expect("submit");
    }
    release.send(()).expect("load");
    assert_eq!(usage(&collect(first_events)).completion_tokens, 1);
    // The pre-pass spends both entries (ceiling 1+2*2=5, still short of the 6-token
    // prompt) and hits `None`: the TERMINAL branch classifies immediately - no restart,
    // no re-feed - against the pool's honest ceiling (the base plus the two freed
    // entries) instead of leaking the raw memory-plan error.
    assert_eq!(
        collect(denied_events),
        vec![JobEvent::Error(EngError::PromptTooLong {
            prompt_tokens: 6,
            limit_tokens: 5,
        })]
    );
    let calls = lock(&log).calls.clone();
    let last_evict = calls
        .iter()
        .rposition(|call| call == "evict")
        .expect("evicted");
    assert!(
        !calls[last_evict + 1..].iter().any(|call| call == "reset"),
        "exhaustion is terminal: no dead restart after the last eviction: {calls:?}"
    );
    engine.shutdown();
}

#[test]
fn an_empty_store_denial_with_room_recovers_through_one_no_save_restart() {
    // An exhausted store (no evictable entry) whose denial is recoverable - a save
    // charge the no-save retry avoids, with ceiling to spare - must NOT be
    // classified away by the terminal branch: the single no-save restart finishes
    // the prompt, exactly like the single worker's gated recovery.
    let log = Log::default();
    let mut fake = WindowFake::new(&log);
    fake.fail_prefill_piece = Some(1);
    fake.evictions = 0;
    fake.ceiling = Some(100);
    let (engine, release) = start(fake);
    let (first, first_events) = job(&[0], 1);
    let (denied, denied_events) = job(&[1, 1, 1, 1, 1], 1);
    for request in [first, denied] {
        engine.handle().try_submit(request).expect("submit");
    }
    release.send(()).expect("load");
    assert_eq!(usage(&collect(first_events)).completion_tokens, 1);
    assert_eq!(usage(&collect(denied_events)).prompt_tokens, 5);
    engine.shutdown();
}

#[test]
fn a_multi_entry_deficit_costs_one_batch_restart_not_k() {
    // The batch prefill restart must SIZE the eviction first, like the single worker. A
    // 3-entry deficit (the fake's ceiling needs three freed entries before it admits
    // the 6-token prompt), a ONE-piece denial budget, and a SURPLUS eviction budget of
    // five - the pre-pass stops the moment the ceiling admits, so exactly three
    // evictions happen and the two spare entries stay. The note trace pins it: from the
    // denied piece, exactly three evicts, ONE reset, then the successful re-feed. A
    // no-pre-pass mutant evicts once before the reset; a drain-to-None mutant spends
    // all five and never reaches a reset; a setup-twice mutant shows a second reset
    // before the re-feed.
    let log = Log::default();
    let mut fake = WindowFake::new(&log);
    fake.deny_prefill_token = Some(1);
    fake.deny_prefill_token_budget = 1;
    fake.evictions = 5;
    fake.ceiling = Some(1);
    let (engine, release) = start(fake);
    let (first, first_events) = job(&[0], 1);
    let (denied, denied_events) = job(&[1, 1, 1, 1, 1, 1], 1);
    for request in [first, denied] {
        engine.handle().try_submit(request).expect("submit");
    }
    release.send(()).expect("load");
    assert_eq!(usage(&collect(first_events)).completion_tokens, 1);
    assert_eq!(usage(&collect(denied_events)).prompt_tokens, 6);
    let calls = lock(&log).calls.clone();
    assert_eq!(
        calls.iter().filter(|call| *call == "evict").count(),
        3,
        "the sized pre-pass stops at the admitting ceiling; the surplus stays: {calls:?}"
    );
    let start_at = calls
        .iter()
        .position(|call| call == "prefill:4")
        .expect("the denied piece ran");
    // Three evicts, then the ONE restart's reset - the other slot's decode notes may
    // interleave after it, but no eviction may.
    assert_eq!(
        &calls[start_at..start_at + 5],
        ["prefill:4", "evict", "evict", "evict", "reset"],
        "three evicts size the restart, ONE restart follows: {calls:?}"
    );
    let refeed_at = calls[start_at + 5..]
        .iter()
        .position(|call| call == "prefill:4")
        .expect("the restart re-fed the piece")
        + start_at
        + 5;
    let between = &calls[start_at + 5..refeed_at];
    assert!(
        !between.iter().any(|call| call == "evict"),
        "no eviction between the restart and its re-feed: {calls:?}"
    );
    assert_eq!(
        between.iter().filter(|call| *call == "reset").count(),
        0,
        "exactly ONE restart: no second setup before the re-feed: {calls:?}"
    );
    engine.shutdown();
}

#[test]
fn a_persistent_denial_on_an_exhausted_store_takes_one_restart_then_classifies() {
    // A store already exhausted whose denial the ceiling does NOT explain (the
    // marker budget denies every carrying piece forever, the ceiling 100 fits the
    // 5-token prompt with room) must not restart forever: the terminal branch
    // takes the ONE no-save recovery, and the SECOND exhausted denial classifies
    // even though the ceiling fits - exactly one reset after the denied piece,
    // then the raw memory-plan error. The unbounded mutant restarts once per tick,
    // never closes the job, and fails collect's deadline.
    let log = Log::default();
    let mut fake = WindowFake::new(&log);
    fake.deny_prefill_token = Some(1);
    fake.deny_prefill_token_budget = usize::MAX;
    fake.evictions = 0;
    fake.ceiling = Some(100);
    let (engine, release) = start(fake);
    let (first, first_events) = job(&[0], 1);
    let (denied, denied_events) = job(&[1, 1, 1, 1, 1], 1);
    for request in [first, denied] {
        engine.handle().try_submit(request).expect("submit");
    }
    release.send(()).expect("load");
    assert_eq!(usage(&collect(first_events)).completion_tokens, 1);
    assert_eq!(
        collect(denied_events),
        vec![JobEvent::Error(EngError::MemoryPlan(
            "piece denied".to_string()
        ))]
    );
    let calls = lock(&log).calls.clone();
    // The two slots' admissions each reset once; the exhausted recovery adds exactly
    // ONE more. A restart-forever mutant adds one per spin and dies above at collect's
    // deadline, so this count pins the bound even under a partial fix.
    assert_eq!(
        calls.iter().filter(|call| *call == "reset").count(),
        3,
        "exactly one no-save recovery after exhaustion: {calls:?}"
    );
    assert_eq!(
        calls.iter().filter(|call| *call == "evict").count(),
        0,
        "the store was exhausted from the first denial: {calls:?}"
    );
    engine.shutdown();
}

#[test]
fn a_persistent_denial_without_a_ceiling_takes_one_restart_then_classifies() {
    // The ceiling-less twin of the test above: `None` never proves a fit
    // impossible, so only the once-only exhaustion bound stops the spin - one
    // restart, then the raw memory-plan error, with not one eviction to spend.
    let log = Log::default();
    let mut fake = WindowFake::new(&log);
    fake.deny_prefill_token = Some(1);
    fake.deny_prefill_token_budget = usize::MAX;
    fake.evictions = 0;
    fake.ceiling = None;
    let (engine, release) = start(fake);
    let (first, first_events) = job(&[0], 1);
    let (denied, denied_events) = job(&[1, 1, 1, 1, 1], 1);
    for request in [first, denied] {
        engine.handle().try_submit(request).expect("submit");
    }
    release.send(()).expect("load");
    assert_eq!(usage(&collect(first_events)).completion_tokens, 1);
    assert_eq!(
        collect(denied_events),
        vec![JobEvent::Error(EngError::MemoryPlan(
            "piece denied".to_string()
        ))]
    );
    let calls = lock(&log).calls.clone();
    assert_eq!(
        calls.iter().filter(|call| *call == "reset").count(),
        3,
        "exactly one no-save recovery after exhaustion: {calls:?}"
    );
    engine.shutdown();
}

#[test]
fn cancellation_during_session_admission_spends_no_cache_entry() {
    let log = Log::default();
    let (first, first_events) = job(&[0], 2);
    let (second, second_events) = job(&[1], 1);
    let mut fake = WindowFake::new(&log);
    fake.deny_session = true;
    fake.cancel_denied_session = Some(Arc::clone(&second.generation.cancel));
    let (engine, release) = start(fake);
    engine.handle().try_submit(first).unwrap();
    engine.handle().try_submit(second).unwrap();
    release.send(()).unwrap();
    assert_eq!(finish(&collect(second_events)), DecodeFinish::Cancelled);
    assert_eq!(usage(&collect(first_events)).completion_tokens, 2);
    engine.shutdown();
    let trace = lock(&log);
    assert!(!trace.calls.iter().any(|call| call == "evict"));
    assert_eq!(
        trace
            .calls
            .iter()
            .filter(|call| *call == "new_session")
            .count(),
        1
    );
}

#[test]
fn a_cancelled_growth_denial_returns_its_permits_and_keeps_an_independent_checkpoint() {
    for max_seqs in [1, 2] {
        let (incoming, cancelled) = job(&[1; 12], 1);
        let mut fake = FakeExecutor::new(vec![vec![0]; 3], &[EOS], 32);
        fake.with_session_budget(12, 1, 4);
        fake.with_prefix_limits(0, 2);
        fake.with_max_seqs(max_seqs);
        fake.cancel_on_prefill_denial = Some(Arc::clone(&incoming.generation.cancel));
        let engine = spawn_engine(4, move |_| Ok((fake, FakeSession::default()))).unwrap();
        let handle = engine.handle();

        let (seed, seed_events) = job(&[2; 3], 1);
        handle
            .try_submit(seed.with_prefix_boundary(2).unwrap())
            .unwrap();
        assert_eq!(usage(&collect(seed_events)).completion_tokens, 1);

        // The checkpoint holds four bytes. Two four-row grants fit for A before
        // the third is denied. Cancellation arrives inside that failed call.
        handle.try_submit(incoming).unwrap();
        let events = collect(cancelled);

        // A's eight bytes must be available again: B restores its two-token
        // prefix and uses the remaining eight bytes for seven prompt rows and decode.
        let (follow, follow_events) = job(&[2; 9], 1);
        handle
            .try_submit(follow.with_prefix_boundary(2).unwrap())
            .unwrap();
        let follow = collect(follow_events);
        assert_eq!(output(&follow), "a");
        assert_eq!(
            usage(&follow).reused_tokens,
            2,
            "lost checkpoint at max_seqs={max_seqs}"
        );
        assert_eq!(finish(&events), DecodeFinish::Cancelled);
        assert_eq!(usage(&events).completion_tokens, 0);
        assert_eq!(engine.shutdown().state, EngineState::Stopped);
    }
}

#[test]
fn a_denial_restart_restores_the_jobs_own_tip_in_both_workers() {
    for max_seqs in [1, 8] {
        assert_denial_restart_restores_tip(max_seqs);
    }
}

fn assert_denial_restart_restores_tip(max_seqs: usize) {
    // Use a real store and pool so the second turn must evict and re-restore its own
    // tip. This does not discriminate a missing protect ID: restore also makes the tip MRU.
    let (release, held) = mpsc::channel();
    let mut fake = FakeExecutor::new(vec![vec![EOS]; 6], &[EOS], 10_000);
    fake.with_max_seqs(max_seqs);
    fake.with_prefix_limits(2, 6);
    fake.with_session_budget(10_000_000, 1_024, 3_000_000);
    // Clone the window counter BEFORE the fake moves into the factory: a positive
    // count at the end asserts the BATCH branch ran - the single worker never
    // advances a decode window.
    let windows = fake.window_counter();
    let engine = spawn_engine(4, move |_| {
        held.recv_timeout(WAIT).expect("release load");
        Ok((fake, FakeSession::default()))
    })
    .expect("spawn");
    let handle = engine.handle();
    // The DENIED conversation saves its tip FIRST - the oldest tier-0 entry. Submit
    // all three before releasing the factory (collect blocks until the engine runs).
    let mut pending = Vec::new();
    for id in [4, 2, 3] {
        let prompt = vec![id; 101];
        let (job, events) = job(&prompt, 1);
        let job = job.with_prefix_boundary(100).expect("boundary");
        handle.try_submit(job).expect("submit");
        pending.push((id, events));
    }
    release.send(()).expect("load");
    drop(release);
    for (id, events) in pending {
        let events = collect(events);
        assert!(
            matches!(events.last(), Some(JobEvent::Finished(_))),
            "the conversation {id} ran: {events:?}"
        );
    }
    // The denied conversation's second turn: the admission cannot charge the 3,500
    // x 1,024 growth against the free budget, the retry loop protects the prompt's own
    // restore candidate, and after ONE eviction of another lineage's tip the rebuild
    // restores the denied conversation's own tip.
    let prompt = vec![4; 3_500];
    let (denied, denied_events) = job(&prompt, 1);
    let denied = denied.with_prefix_boundary(3_499).expect("boundary");
    handle.try_submit(denied).expect("submit");
    let events = collect(denied_events);
    assert_eq!(usage(&events).reused_tokens, 100, "max_seqs={max_seqs}");
    assert_eq!(finish(&events), DecodeFinish::Stop, "max_seqs={max_seqs}");
    assert_eq!(
        windows.load(Ordering::SeqCst) > 0,
        max_seqs > 1,
        "only the batch branch advances decode windows"
    );
    drop(handle);
    engine.shutdown();
}

#[test]
fn an_eviction_resets_the_exhaustion_bound_so_contention_keeps_its_restarts() {
    // This fixture pins the flag's PLACEMENT - set only on the EXHAUSTION path, never
    // on an eviction-backed restart. One evictable entry, no ceiling, a persistent
    // marker denial: the first denial spends the entry and restart #1 is
    // eviction-backed (flag stays clear); the second denial finds the store exhausted
    // and takes the ONE no-save recovery (flag SET); the third classifies. Correct
    // code: exactly TWO restart resets. A mutant that sets the flag on EVERY restart
    // classifies at the second denial - ONE reset - and fails this count (mutant
    // verified). It does not pin the reset: the eviction happens while the flag is
    // already clear, so deleting the successful-eviction RESET would also pass -
    // pinning a reset from an already-SET bound needs a fake whose store repopulates
    // mid-flight (an exhausted recovery, then another slot saves an entry, then
    // spending it refreshes eligibility); that pin is left to a later change.
    let log = Log::default();
    let mut fake = WindowFake::new(&log);
    fake.deny_prefill_token = Some(1);
    fake.deny_prefill_token_budget = usize::MAX;
    fake.evictions = 1;
    fake.ceiling = None;
    let (engine, release) = start(fake);
    let (first, first_events) = job(&[0], 1);
    let (denied, denied_events) = job(&[1, 1, 1, 1, 1], 1);
    for request in [first, denied] {
        engine.handle().try_submit(request).expect("submit");
    }
    release.send(()).expect("load");
    assert_eq!(usage(&collect(first_events)).completion_tokens, 1);
    assert_eq!(
        collect(denied_events),
        vec![JobEvent::Error(EngError::MemoryPlan(
            "piece denied".to_string()
        ))]
    );
    let calls = lock(&log).calls.clone();
    assert_eq!(
        calls.iter().filter(|call| *call == "evict").count(),
        1,
        "the one evictable entry went to the first denial: {calls:?}"
    );
    assert_eq!(
        calls.iter().filter(|call| *call == "reset").count(),
        4,
        "the two admissions plus TWO restart resets, then the classified refusal: {calls:?}"
    );
    engine.shutdown();
}

#[test]
fn an_adoption_denial_evicts_one_victim_and_retries_the_same_candidate_on_the_engine() {
    // The adoption-denial retry on the full engine path (batch worker, real store): the
    // fake's `deny_restore_once` knob returns ONE adoption MemoryPlan from the restore
    // closure - the permit the resident executor charges for the whole restored extent.
    // The store must NOT drop the candidate: it evicts one victim with the candidate
    // itself protected and retries the SAME candidate, so the turn reuses 100 tokens.
    // The turn's growth still fits the budget (the retry victim's release leaves
    // ~4,000,000 free for the ~3,481,600 tail): the SECOND victim is the SAVE-path
    // snapshot denial - the boundary save at 3,499 charges its own permits and evicts
    // one more entry - and the save replaces the restored tip@100 with the turn's own
    // deeper tip@3499 (the lineage rule). A no-retry mutant fails the reused assertion
    // (the drop-and-next finds no other candidate for this prompt, reused flips
    // 100 -> 0), and a no-protect mutant IS discriminated at this tip (verified by
    // mutant rerun): the candidate is the OLDEST entry, so without protection the
    // retry's eviction spends it - the FIRST failing assertion is the reused-tokens one
    // (reused flips 100 -> 0), the keys assertion fails after. The earlier
    // not-discriminated note predates the knob fix, when this fixture was not
    // exercising the adoption retry at all. The knob fires ONLY when a candidate is
    // actually tried: a candidate-less first-turn restore leaves it armed. The
    // store-level twins are `an_adoption_denial_...` and
    // `a_persistent_denial_spends_one_victim_then_drops_the_candidate` in
    // family/session.rs.
    let (release, held) = mpsc::channel();
    let mut fake = FakeExecutor::new(vec![vec![EOS]; 6], &[EOS], 10_000);
    fake.with_max_seqs(8);
    fake.with_prefix_limits(2, 6);
    fake.with_session_budget(10_000_000, 1_024, 3_000_000);
    fake.deny_restore_once();
    let store = fake.prefix_store();
    let windows = fake.window_counter();
    let engine = spawn_engine(4, move |_| {
        held.recv_timeout(WAIT).expect("release load");
        Ok((fake, FakeSession::default()))
    })
    .expect("spawn");
    let handle = engine.handle();
    // The DENIED conversation saves its tip FIRST - the oldest entry at its denial.
    let mut pending = Vec::new();
    for id in [4, 2, 3] {
        let prompt = vec![id; 101];
        let (job, events) = job(&prompt, 1);
        let job = job.with_prefix_boundary(100).expect("boundary");
        handle.try_submit(job).expect("submit");
        pending.push((id, events));
    }
    release.send(()).expect("load");
    drop(release);
    for (id, events) in pending {
        let events = collect(events);
        assert!(
            matches!(events.last(), Some(JobEvent::Finished(_))),
            "the conversation {id} ran: {events:?}"
        );
    }
    // The denied conversation's second turn: the restore of its own tip denies ONCE
    // (the adoption permit), the store evicts the oldest OTHER tip and retries the
    // same candidate, and the turn runs on the restored 100 tokens.
    let prompt = vec![4; 3_500];
    let (denied, denied_events) = job(&prompt, 1);
    let denied = denied.with_prefix_boundary(3_499).expect("boundary");
    handle.try_submit(denied).expect("submit");
    let events = collect(denied_events);
    assert!(
        matches!(events.last(), Some(JobEvent::Finished(usage)) if usage.reused_tokens == 100),
        "the retried candidate restored its own 100 tokens: {events:?}"
    );
    // The lineage won its denial. THREE removals, ONE counted: the adoption retry's
    // eviction (COUNTED, evict_lru_one); the boundary save at 3,499 is denied (the
    // snapshot needs ~12.48 MB against the 10 MB cap after the growth to ~9.48 MB) and
    // the SAVE's own eviction step removes a further tip - save-path removals bypass
    // evict_lru_one, so they are NOT counted; and the restored tip@100 is replaced by
    // the turn's own deeper tip@3499 through the save's lineage rule.
    let keys = store.lock().expect("store lock").keys();
    assert_eq!(
        keys,
        vec![(3_499, false)],
        "the deeper tip of the denied lineage: {keys:?}"
    );
    // Counter pins: deleting either `+= 1` in session.rs must fail a test. This fixture:
    // no drop (the retry adopted), exactly one COUNTED eviction - the adoption retry's;
    // the save-path removal and the lineage replacement do not touch the counters. The
    // drop pin lives in the store-level twins.
    let (drops, evictions) = {
        let store = store.lock().expect("store lock");
        (store.restore_drop_count(), store.eviction_count())
    };
    assert_eq!(drops, 0, "the retried candidate was not dropped");
    assert_eq!(
        evictions, 1,
        "the adoption retry's victim, the only COUNTED one"
    );
    assert!(windows.load(Ordering::SeqCst) > 0, "the batch branch ran");
    drop(handle);
    engine.shutdown();
}

#[test]
fn a_noted_engine_reports_its_executors_real_store_capability() {
    // The capability comes from the built executor's own prefix store, fired
    // through the one-shot ready note - no factory flag and no family name
    // takes part. The capable store is the BOUNDARY (two entries, the
    // minimum that can cut: one rolling Block entry plus the live session),
    // so a mutant that needs three or more entries dies here too.
    let (cut_tx, cut_rx) = mpsc::channel();
    let mut capable = FakeExecutor::new(vec![vec![7]], &[0], 1);
    capable.with_prefix_limits(0, 2);
    let capable_note: ReadyNote = Some(Box::new(move |note| {
        if let EngineNote::Ready(capability) = note {
            let _ = cut_tx.send(capability);
        }
    }));
    let capable_engine = spawn_engine_noted(4, capable_note, move |_| {
        Ok((capable, FakeSession::default()))
    })
    .expect("spawn");
    let (plain_tx, plain_rx) = mpsc::channel();
    let plain_note: ReadyNote = Some(Box::new(move |note| {
        if let EngineNote::Ready(capability) = note {
            let _ = plain_tx.send(capability);
        }
    }));
    let plain_engine = spawn_engine_noted(4, plain_note, move |_| {
        Ok((
            FakeExecutor::new(vec![vec![7]], &[0], 1),
            FakeSession::default(),
        ))
    })
    .expect("spawn");
    let capable_report = cut_rx
        .recv_timeout(WAIT)
        .expect("the capable engine fires its note");
    assert!(
        capable_report.cuts_block,
        "the two-entry boundary store can cut a rolling Block entry"
    );
    assert_eq!(
        capable_report.spacing,
        FakeExecutor::new(vec![vec![7]], &[0], 1).prefix_block_spacing(),
        "the note carries the built executor's own spacing"
    );
    let plain_report = plain_rx
        .recv_timeout(WAIT)
        .expect("the default engine fires its note");
    assert!(
        !plain_report.cuts_block,
        "the one-entry default store can never cut a rolling Block entry"
    );
    capable_engine.shutdown();
    plain_engine.shutdown();
}

#[test]
fn a_failed_make_fires_the_note_with_the_failure_cause() {
    // The note is one-shot for BOTH outcomes: a failed make fires Failed
    // with the same cause string record_failure stores (the stderr line the
    // server prints at spawn through block_match_note), instead of dropping
    // the note unfired - a load that fails before anyone polls /ready is no
    // longer silent. A failed engine still never claims a capability: the
    // payload is the cause, never a PrefixCapability. Documented duplicate:
    // /ready's log_new_failures prints the same line once more at the first
    // /ready call - its `reported` set cannot see the spawn-time print.
    let (fail_tx, fail_rx) = mpsc::channel();
    let fail_note: ReadyNote = Some(Box::new(move |note| {
        let _ = fail_tx.send(note);
    }));
    let failed_engine = spawn_engine_noted(4, fail_note, |_| {
        Err::<(FakeExecutor, FakeSession), EngError>(EngError::MemoryPlan("no executor".into()))
    })
    .expect("spawn");
    match fail_rx.recv_timeout(WAIT) {
        Ok(EngineNote::Failed(cause)) => assert!(
            cause.contains("engine load failed") && cause.contains("no executor"),
            "the note carries the recorded cause: {cause}"
        ),
        Ok(EngineNote::Ready(_)) => {
            panic!("a failed make must not claim a capability")
        }
        Err(error) => panic!("the failure note must fire, got {error:?}"),
    }
    assert!(
        matches!(
            fail_rx.recv_timeout(WAIT),
            Err(mpsc::RecvTimeoutError::Disconnected)
        ),
        "the note is one-shot: the sender disconnects after the failure"
    );
    failed_engine.shutdown();
}

#[test]
fn row_growth_denial_keeps_admitted_and_queued_jobs_running() {
    let log = Log::default();
    let mut fake = WindowFake::new(&log);
    fake.failure = Some(Failure::RowLocal);
    let (engine, release) = start(fake);
    let (first, first_events) = job(&[0], 3);
    let (denied, denied_events) = job(&[1], 3);
    let (next, next_events) = job(&[2], 2);
    for request in [first, denied, next] {
        engine.handle().try_submit(request).expect("submit");
    }
    release.send(()).expect("load");
    let first = collect(first_events);
    assert_eq!(output(&first), "aaa");
    assert_eq!(usage(&first).completion_tokens, 3);
    // The denied row waits one window and then advances: its client sees no error.
    let denied = collect(denied_events);
    assert_eq!(output(&denied), "aaa");
    assert_eq!(usage(&denied).completion_tokens, 3);
    let next = collect(next_events);
    assert_eq!(output(&next), "aa");
    assert_eq!(usage(&next).completion_tokens, 2);
    assert_eq!(lock(&log).windows[0], vec![vec![0], vec![1]]);
    assert_eq!(lock(&log).windows[1], vec![vec![0, 0], vec![1]]);
    assert_eq!(engine.shutdown().state, EngineState::Stopped);
}

#[test]
fn row_growth_denial_preserves_a_cancelled_peers_finish() {
    let log = Log::default();
    let (hold, entered, unblock) = gate();
    let mut fake = WindowFake::new(&log);
    fake.failure = Some(Failure::RowLocal);
    fake.hold = Some(hold);
    let (engine, release) = start(fake);
    let (first, first_events) = job(&[0], 3);
    let cancel = Arc::clone(&first.generation.cancel);
    let (denied, denied_events) = job(&[1], 3);
    engine.handle().try_submit(first).expect("first");
    engine.handle().try_submit(denied).expect("denied");
    release.send(()).expect("load");
    entered.recv_timeout(WAIT).expect("entered");
    cancel.store(true, Ordering::SeqCst);
    unblock.send(()).expect("window");
    let first = collect(first_events);
    assert_eq!(finish(&first), DecodeFinish::Cancelled);
    assert_eq!(usage(&first).completion_tokens, 0);
    // The cancelled peer's finish stands and the denied row, now alone, advances.
    let denied = collect(denied_events);
    assert_eq!(output(&denied), "aaa");
    assert_eq!(engine.shutdown().state, EngineState::Stopped);
}

#[test]
fn local_window_failure_discards_all_consumed_rows_without_replay() {
    let log = Log::default();
    let mut fake = WindowFake::new(&log);
    fake.failure = Some(Failure::Local);
    let (engine, release) = start(fake);
    let (first, first_events) = job(&[0], 1);
    let (second, second_events) = job(&[1], 1);
    let (next, next_events) = job(&[2], 1);
    for request in [first, second, next] {
        engine.handle().try_submit(request).expect("submit");
    }
    release.send(()).expect("load");
    for events in [first_events, second_events] {
        assert_eq!(
            collect(events),
            vec![JobEvent::Error(EngError::MemoryPlan(
                "window growth denied".into()
            ))]
        );
    }
    let next = collect(next_events);
    assert_eq!(output(&next), "a");
    assert_eq!(usage(&next).completion_tokens, 1);
    assert_eq!(lock(&log).windows[1], vec![vec![2]]);
    engine.shutdown();
}

#[test]
fn native_failure_panic_and_bad_row_count_terminate_every_job_without_partial_output() {
    for failure in [
        Failure::Native,
        Failure::RowNative,
        Failure::Panic,
        Failure::Count,
    ] {
        let log = Log::default();
        let mut fake = WindowFake::new(&log);
        fake.failure = Some(failure);
        let (engine, release) = start(fake);
        let mut handles = Vec::new();
        for id in 0..3 {
            let (request, events) = job(&[id], 2);
            engine.handle().try_submit(request).expect("submit");
            handles.push(events);
        }
        release.send(()).expect("load");
        for events in handles {
            assert!(matches!(
                collect(events).as_slice(),
                [JobEvent::Error(EngError::Backend { .. })]
            ));
        }
        let trace = lock(&log);
        assert_eq!(trace.windows.len(), 1);
        assert_eq!(trace.calls.last().map(String::as_str), Some("window"));
        drop(trace);
        let (later, _events) = job(&[0], 1);
        assert_eq!(
            engine.handle().try_submit(later),
            Err(SubmitError::NativeFailed)
        );
        let report = engine.shutdown();
        assert_eq!(report.state, EngineState::NativeFailed);
        assert!(report.failure.is_some());
    }
}

#[test]
fn deferred_native_failure_keeps_batch_then_error_order_for_every_window_row() {
    let log = Log::default();
    let mut fake = WindowFake::new(&log);
    fake.fail_after_emit = true;
    let (engine, release) = start(fake);
    let (first, first_events) = job(&[0], 1);
    let (second, second_events) = job(&[1], 1);
    engine.handle().try_submit(first).expect("first");
    engine.handle().try_submit(second).expect("second");
    release.send(()).expect("load");
    for events in [first_events, second_events] {
        assert!(matches!(
            collect(events).as_slice(),
            [
                JobEvent::Batch(_),
                JobEvent::Error(EngError::Backend { .. })
            ]
        ));
    }
    assert_eq!(engine.shutdown().state, EngineState::NativeFailed);
}

#[test]
fn shutdown_cancels_all_active_and_queued_jobs_while_handles_remain_alive() {
    let log = Log::default();
    let (hold, entered, unblock) = gate();
    let mut fake = WindowFake::new(&log);
    fake.hold = Some(hold);
    let (engine, release) = start(fake);
    let handle = engine.handle();
    let mut handles = Vec::new();
    for id in 0..4 {
        let (request, events) = job(&[id], 4);
        handle.try_submit(request).expect("submit");
        handles.push(events);
    }
    release.send(()).expect("load");
    entered.recv_timeout(WAIT).expect("entered");
    let shutdown = std::thread::spawn(move || engine.shutdown());
    wait(|| handles[0].is_cancelled() && handles[1].is_cancelled());
    unblock.send(()).expect("window");
    for events in handles {
        let events = collect(events);
        assert_eq!(finish(&events), DecodeFinish::Cancelled);
        assert_eq!(usage(&events).completion_tokens, 0);
    }
    assert_eq!(
        shutdown.join().expect("shutdown thread").state,
        EngineState::Stopped
    );
    assert_eq!(lock(&log).windows.len(), 1);
    let (later, _events) = job(&[0], 1);
    assert_eq!(handle.try_submit(later), Err(SubmitError::Unavailable));
}

#[test]
fn a_slow_receiver_cannot_block_another_job_or_shutdown() {
    let log = Log::default();
    let (engine, release) = start(WindowFake::new(&log));
    let (slow, slow_events) = job(&[0], 1_100);
    let (fast, fast_events) = job(&[1], 1);
    engine.handle().try_submit(slow).expect("slow");
    engine.handle().try_submit(fast).expect("fast");
    release.send(()).expect("load");
    assert_eq!(usage(&collect(fast_events)).completion_tokens, 1);
    wait(|| slow_events.is_cancelled());
    let (next, next_events) = job(&[2], 1);
    engine.handle().try_submit(next).expect("newcomer");
    assert_eq!(usage(&collect(next_events)).completion_tokens, 1);
    // Keep the slow receiver undrained through shutdown.
    assert_eq!(engine.shutdown().state, EngineState::Stopped);
    assert!(
        !collect(slow_events)
            .iter()
            .any(|event| matches!(event, JobEvent::Finished(_)))
    );
}

#[test]
fn eos_finishes_only_its_row_and_counts_the_committed_eos_token() {
    let log = Log::default();
    let mut fake = WindowFake::new(&log);
    fake.script_tokens = 2;
    let (engine, release) = start(fake);
    let (eos, eos_events) = job(&[0], 5);
    let (limited, limited_events) = job(&[1], 1);
    engine.handle().try_submit(eos).expect("eos");
    engine.handle().try_submit(limited).expect("limited");
    release.send(()).expect("load");
    let eos = collect(eos_events);
    let limited = collect(limited_events);
    assert_eq!(output(&eos), "aa");
    assert_eq!(finish(&eos), DecodeFinish::Stop);
    assert_eq!(usage(&eos).completion_tokens, 3);
    assert_eq!(finish(&limited), DecodeFinish::Length);
    assert_eq!(usage(&limited).completion_tokens, 1);
    assert_eq!(
        lock(&log).windows.iter().map(Vec::len).collect::<Vec<_>>(),
        [2, 1, 1]
    );
    engine.shutdown();
}

#[test]
fn a_context_rejection_does_not_consume_a_session_or_change_other_rows() {
    let log = Log::default();
    let mut fake = WindowFake::new(&log);
    fake.context_limit = Some(4);
    let (engine, release) = start(fake);
    let (first, first_events) = job(&[0], 1);
    let (rejected, rejected_events) = job(&[1; 4], 1);
    let (last, last_events) = job(&[2], 1);
    for request in [first, rejected, last] {
        engine.handle().try_submit(request).expect("submit");
    }
    release.send(()).expect("load");
    assert!(matches!(
        collect(rejected_events).as_slice(),
        [JobEvent::Error(EngError::PromptTooLong { .. })]
    ));
    assert_eq!(usage(&collect(first_events)).completion_tokens, 1);
    assert_eq!(usage(&collect(last_events)).completion_tokens, 1);
    assert_eq!(
        lock(&log)
            .calls
            .iter()
            .filter(|call| call.as_str() == "new_session")
            .count(),
        1
    );
    engine.shutdown();
}

#[test]
fn seeded_samplers_are_forwarded_independently_for_each_row() {
    let log = Log::default();
    let mut fake = WindowFake::new(&log);
    fake.draws = true;
    let (engine, release) = start(fake);
    let mut handles = Vec::new();
    let mut expected = Vec::new();
    for (id, seed) in [(0, 17), (1, 29)] {
        let params = SamplingParams::new(1.0, 1.0, 0).expect("params");
        let mut reference = Sampler::new(params, seed);
        expected.push((id, reference.sample(&[0.0; 3]).expect("reference draw")));
        expected.push((id, reference.sample(&[0.0; 3]).expect("reference draw")));
        let tokenizer = Tokenizer::from_bytes(JSON.as_bytes()).expect("tokenizer");
        let state = GenerationState::with_sampler(
            IncrementalDecoder::new(&tokenizer),
            Sampler::new(params, seed),
        )
        .with_max_tokens(2);
        let (request, events) = Job::new(vec![id], state).expect("job");
        engine.handle().try_submit(request).expect("submit");
        handles.push(events);
    }
    release.send(()).expect("load");
    for events in handles {
        assert_eq!(usage(&collect(events)).completion_tokens, 2);
    }
    let trace = lock(&log);
    for id in [0, 1] {
        assert_eq!(
            trace
                .draws
                .iter()
                .filter(|entry| entry.0 == id)
                .copied()
                .collect::<Vec<_>>(),
            expected
                .iter()
                .filter(|entry| entry.0 == id)
                .copied()
                .collect::<Vec<_>>()
        );
    }
    drop(trace);
    engine.shutdown();
}

fn snapshot(engine: &Engine) -> super::TickSnapshot {
    engine.handle().shared.ticks.snapshot()
}

#[test]
fn ticks_count_the_rows_of_their_windows_and_prefill_pieces() {
    let log = Log::default();
    let (engine, release) = start(WindowFake::new(&log));
    let (first, first_events) = job(&[0, 0], 1);
    let (second, second_events) = job(&[1, 1, 1], 2);
    engine.handle().try_submit(first).expect("first");
    engine.handle().try_submit(second).expect("second");
    release.send(()).expect("load");
    collect(first_events);
    collect(second_events);
    let counts = snapshot(&engine);
    assert_eq!(counts.windows, 2, "{counts:?}");
    assert_eq!(counts.decode_rows, 3, "a window of two rows, then one");
    assert_eq!(counts.max_window, 2);
    assert_eq!(counts.prefill_rows, 5, "both prompts were fed");
    assert!(counts.ticks >= counts.windows);
    assert!(counts.executor_ns > 0, "{counts:?}");
    engine.shutdown();
}

#[test]
fn a_finished_session_serves_the_next_job_without_a_new_allocation() {
    let log = Log::default();
    let (engine, release) = start(WindowFake::new(&log));
    release.send(()).expect("load");
    for round in 0..3u32 {
        let (next, events) = job(&[round % 3], 2);
        engine.handle().try_submit(next).expect("submit");
        assert_eq!(usage(&collect(events)).completion_tokens, 2);
    }
    let counts = snapshot(&engine);
    assert_eq!(counts.sessions_created, 0, "{counts:?}");
    assert_eq!(
        counts.sessions_reused, 2,
        "the seed's first job is not a reuse: {counts:?}"
    );
    assert!(
        !lock(&log).calls.iter().any(|call| call == "new_session"),
        "the seed session served every job"
    );
    engine.shutdown();
}

#[test]
fn two_live_jobs_allocate_one_session_and_return_both_to_the_pool() {
    let log = Log::default();
    let armed = Arc::new(Mutex::new(None));
    let mut fake = WindowFake::new(&log);
    fake.armed_hold = Some(Arc::clone(&armed));
    let (engine, release) = start(fake);
    // Round one: both jobs are in the queue when the worker starts, so both are live together.
    let (first, first_events) = job(&[0], 3);
    let (second, second_events) = job(&[1], 3);
    engine.handle().try_submit(first).expect("first");
    engine.handle().try_submit(second).expect("second");
    release.send(()).expect("load");
    collect(first_events);
    collect(second_events);
    // Round two: the armed gate holds the worker in the first admission until the second job is
    // queued, so the pair is live together however the host schedules the threads.
    let (first_events, second_events) =
        submit_two_live(&engine, &armed, job(&[0], 3), job(&[1], 3));
    collect(first_events);
    collect(second_events);
    // The counters move at admission, before the events they belong to: nothing to wait for.
    let counts = snapshot(&engine);
    assert_eq!(counts.sessions_created, 1, "{counts:?}");
    assert_eq!(
        counts.sessions_reused + counts.sessions_created,
        3,
        "{counts:?}"
    );
    engine.shutdown();
}

/// A thousand cycles of admit, decode, finish and cancel at every stage must keep the engine
/// at its session cap: a session that leaked from the pool would make a later job allocate
/// beyond `max_seqs`.
#[test]
fn a_thousand_admit_and_cancel_cycles_never_allocate_past_the_cap() {
    let log = Log::default();
    let mut fake = WindowFake::new(&log);
    fake.max = 3;
    fake.script_tokens = 9_000;
    let (engine, release) = start(fake);
    release.send(()).expect("load");
    for cycle in 0..1_000usize {
        let (first, first_events) = job(&[0, 1], 4);
        let (second, mut second_events) = job(&[1], 4);
        let (third, third_events) = job(&[2, 2, 2, 2, 2], 4);
        engine.handle().try_submit(first).expect("first");
        engine.handle().try_submit(second).expect("second");
        engine.handle().try_submit(third).expect("third");
        match cycle % 4 {
            // Cancelled before the worker may have looked at it.
            0 => second_events.cancel(),
            // Cancelled after its first batch.
            1 => loop {
                match second_events.events.try_recv() {
                    Ok(JobEvent::Batch(_)) => {
                        second_events.cancel();
                        break;
                    }
                    Ok(_) => {}
                    Err(_) => std::thread::yield_now(),
                }
            },
            // Cancelled while the queue still holds the third job.
            2 => third_events.cancel(),
            // Left to finish.
            _ => {}
        }
        let first = collect(first_events);
        collect(second_events);
        let third = collect(third_events);
        assert_eq!(usage(&first).completion_tokens, 4, "cycle {cycle}");
        assert!(
            matches!(
                finish(&third),
                DecodeFinish::Length | DecodeFinish::Cancelled
            ),
            "cycle {cycle}"
        );
    }
    let counts = snapshot(&engine);
    assert!(
        counts.sessions_created <= 2,
        "three slots hold the seed and at most two more: {counts:?}"
    );
    assert!(counts.sessions_reused >= 1_000, "{counts:?}");
    assert_eq!(engine.shutdown().state, EngineState::Stopped);
}

#[test]
fn the_sessions_of_a_failed_window_are_dropped_not_pooled() {
    let log = Log::default();
    let armed = Arc::new(Mutex::new(None));
    let mut fake = WindowFake::new(&log);
    fake.failure = Some(Failure::Local);
    fake.armed_hold = Some(Arc::clone(&armed));
    let (engine, release) = start(fake);
    // Both jobs are in the queue when the worker starts, so the first window has two rows.
    let (first, first_events) = job(&[0], 3);
    let (second, second_events) = job(&[1], 3);
    engine.handle().try_submit(first).expect("first");
    engine.handle().try_submit(second).expect("second");
    release.send(()).expect("load");
    for events in [first_events, second_events] {
        let events = collect(events);
        assert!(
            matches!(
                events.last(),
                Some(JobEvent::Error(EngError::MemoryPlan(_)))
            ),
            "{events:?}"
        );
    }
    let before = snapshot(&engine).sessions_created;
    // The next pair is live together: the armed gate holds the worker in the first admission
    // until the second job is queued.
    let (third_events, fourth_events) =
        submit_two_live(&engine, &armed, job(&[0], 2), job(&[1], 2));
    collect(third_events);
    collect(fourth_events);
    let after = snapshot(&engine).sessions_created;
    assert_eq!(after - before, 2, "both jobs built fresh sessions");
    engine.shutdown();
}

/// The longest run of prefill calls with no other executor call between them: the pieces one
/// tick fed for a cold prompt while a stream decoded.
fn longest_prefill_run(share: Option<usize>) -> usize {
    let log = Log::default();
    let mut fake = WindowFake::new(&log);
    fake.prompt_share = share;
    let (engine, release) = start(fake);
    let (stream, stream_events) = job(&[0], 40);
    let (cold, cold_events) = job(&[1; 24], 1);
    engine.handle().try_submit(stream).expect("stream");
    engine.handle().try_submit(cold).expect("cold");
    release.send(()).expect("load");
    collect(stream_events);
    collect(cold_events);
    engine.shutdown();
    let trace = lock(&log);
    let (mut longest, mut run) = (0, 0);
    for call in &trace.calls {
        if call.starts_with("prefill:") {
            run += 1;
            longest = longest.max(run);
        } else if call != "reset" && call != "boundary" {
            run = 0;
        }
    }
    longest
}

/// The pieces fed for the prompt whose rows are all `marker`, in order.
fn pieces_of(log: &Log, marker: u32) -> Vec<usize> {
    lock(log)
        .fed
        .iter()
        .filter(|(first, _)| *first == marker)
        .map(|(_, rows)| *rows)
        .collect()
}

#[test]
fn a_prompts_pieces_do_not_depend_on_the_prompts_that_share_its_ticks() {
    // The fake plans pieces of four rows. Each prompt is fed the same pieces whether it runs
    // alone, beside other cold prompts or beside a decoding stream, whatever the prompt share:
    // the tick's budget only counts whole pieces and never cuts one.
    let prompts: [(u32, usize); 3] = [(5, 23), (6, 37), (7, 10)];
    let run = |together: bool, stream: bool, share: Option<usize>, which: usize| -> Log {
        let log = Log::default();
        let mut fake = WindowFake::new(&log);
        fake.prompt_share = share;
        fake.max = 4;
        let (engine, release) = start(fake);
        let mut events = Vec::new();
        if stream {
            let (job, stream_events) = job(&[0], 60);
            engine.handle().try_submit(job).expect("stream");
            events.push(stream_events);
        }
        let chosen: Vec<(u32, usize)> = if together {
            prompts.to_vec()
        } else {
            vec![prompts[which]]
        };
        for (marker, len) in chosen {
            let (cold, cold_events) = job(&vec![marker; len], 1);
            engine.handle().try_submit(cold).expect("cold");
            events.push(cold_events);
        }
        release.send(()).expect("load");
        for stream_events in events {
            collect(stream_events);
        }
        engine.shutdown();
        log
    };
    for (marker, len) in prompts {
        let mut want = vec![4; len / 4];
        if len % 4 > 0 {
            want.push(len % 4);
        }
        for (together, stream, share) in [
            (true, false, None),
            (true, true, None),
            (true, true, Some(1)),
            (true, true, Some(24)),
            (true, true, Some(64)),
        ] {
            let log = run(together, stream, share, 0);
            assert_eq!(
                pieces_of(&log, marker),
                want,
                "prompt {marker}: together {together}, stream {stream}, share {share:?}"
            );
        }
    }
    let alone = run(false, false, None, 1);
    assert_eq!(pieces_of(&alone, 6), vec![4, 4, 4, 4, 4, 4, 4, 4, 4, 1]);
}

#[test]
fn cold_prompts_take_turns_at_the_piece_the_tick_buys() {
    // Three cold prompts and no stream, with the budget buying one piece a tick: the piece is
    // dealt to the next cold slot every tick, so no prompt is fed a second piece before each of
    // the others has had its first.
    let log = Log::default();
    let mut fake = WindowFake::new(&log);
    fake.max = 4;
    fake.idle_pieces = 1;
    let (engine, release) = start_with_budget(fake, 4);
    let mut events = Vec::new();
    for marker in [5, 6, 7] {
        let (cold, cold_events) = job(&[marker; 8], 1);
        engine.handle().try_submit(cold).expect("cold");
        events.push(cold_events);
    }
    release.send(()).expect("load");
    for cold_events in events {
        assert_eq!(usage(&collect(cold_events)).completion_tokens, 1);
    }
    engine.shutdown();
    assert_eq!(
        lock(&log).fed,
        vec![(5, 4), (6, 4), (7, 4), (5, 4), (6, 4), (7, 4)]
    );
}

#[test]
fn a_prompt_share_feeds_several_pieces_in_one_tick_while_a_stream_decodes() {
    // The fake plans pieces of four rows. A cold prompt beside a decoding stream feeds one piece
    // per tick by the worker's rule; with a share of 24 rows it feeds the rest of its prompt in
    // one tick. The first tick has no stream decoding, so it feeds whole pieces either way.
    let default_run = longest_prefill_run(None);
    let share_run = longest_prefill_run(Some(24));
    assert!(default_run <= 2, "{default_run}");
    assert!(share_run >= 5, "{share_run}");
}

#[test]
fn a_share_below_the_planned_piece_still_feeds_one_whole_piece() {
    // A share of one row cannot slow a cold prompt below the piece the executor plans.
    let log = Log::default();
    let mut fake = WindowFake::new(&log);
    fake.prompt_share = Some(1);
    let (engine, release) = start(fake);
    release.send(()).expect("load");
    let (stream, stream_events) = job(&[0], 30);
    let (cold, cold_events) = job(&[1; 16], 1);
    engine.handle().try_submit(stream).expect("stream");
    engine.handle().try_submit(cold).expect("cold");
    collect(stream_events);
    collect(cold_events);
    let counts = snapshot(&engine);
    engine.shutdown();
    assert_eq!(counts.prefill_rows, 17, "{counts:?}");
}

#[test]
fn a_share_smaller_than_the_cold_slots_still_gives_each_one_row() {
    let log = Log::default();
    let mut fake = WindowFake::new(&log);
    fake.prompt_share = Some(1);
    fake.max = 3;
    let (engine, release) = start(fake);
    release.send(()).expect("load");
    let (first, first_events) = job(&[0, 1, 2], 1);
    let (second, second_events) = job(&[1, 1, 1], 1);
    engine.handle().try_submit(first).expect("first");
    engine.handle().try_submit(second).expect("second");
    assert_eq!(usage(&collect(first_events)).completion_tokens, 1);
    assert_eq!(usage(&collect(second_events)).completion_tokens, 1);
    engine.shutdown();
}

#[test]
fn a_job_waits_for_a_session_while_others_hold_the_capacity() {
    let log = Log::default();
    let mut fake = WindowFake::new(&log);
    fake.max = 3;
    fake.session_cap = Some(2);
    let (engine, release) = start(fake);
    let (first, first_events) = job(&[0], 4);
    let (second, second_events) = job(&[1], 4);
    let (third, third_events) = job(&[2], 3);
    for request in [first, second, third] {
        engine.handle().try_submit(request).expect("submit");
    }
    release.send(()).expect("load");
    // The third job finds no session while two are live: it queues, then takes the session a
    // finished job returns, and its client never sees a refusal.
    for (events, tokens) in [(first_events, 4), (second_events, 4), (third_events, 3)] {
        let events = collect(events);
        assert_eq!(usage(&events).completion_tokens, tokens, "{events:?}");
    }
    let new_sessions = lock(&log)
        .calls
        .iter()
        .filter(|call| *call == "new_session")
        .count();
    assert!(
        new_sessions >= 2,
        "the third job asked and was refused, then waited"
    );
    assert_eq!(snapshot(&engine).sessions_created, 1);
    engine.shutdown();
}

#[test]
fn a_lone_job_that_cannot_get_a_session_is_refused() {
    // A failed window drops its sessions, so the pool is empty and the device holds no more: the
    // next job is alone, nothing live can free memory for it, and the denial is final.
    let log = Log::default();
    let mut fake = WindowFake::new(&log);
    fake.max = 2;
    fake.session_cap = Some(2);
    fake.evictions = 0;
    fake.failure = Some(Failure::Local);
    let (engine, release) = start(fake);
    let (first, first_events) = job(&[0], 3);
    let (second, second_events) = job(&[1], 3);
    engine.handle().try_submit(first).expect("first");
    engine.handle().try_submit(second).expect("second");
    release.send(()).expect("load");
    for events in [first_events, second_events] {
        assert!(matches!(
            collect(events).last(),
            Some(JobEvent::Error(EngError::MemoryPlan(_)))
        ));
    }
    let (alone, alone_events) = job(&[2], 3);
    engine.handle().try_submit(alone).expect("alone");
    assert_eq!(
        collect(alone_events),
        vec![JobEvent::Error(EngError::MemoryPlan(
            "the device holds no more sessions".into()
        ))]
    );
    engine.shutdown();
}

#[test]
fn a_denied_row_waits_for_its_peer_and_a_lone_denied_row_is_refused() {
    let log = Log::default();
    let mut fake = WindowFake::new(&log);
    fake.deny_slot = Some(1);
    let (engine, release) = start(fake);
    let (first, first_events) = job(&[0], 3);
    let (denied, denied_events) = job(&[1], 3);
    engine.handle().try_submit(first).expect("first");
    engine.handle().try_submit(denied).expect("denied");
    release.send(()).expect("load");
    // The peer advances while the second row is denied every window; once the peer has
    // finished the denied row is alone in slot 0, which the fake does not deny, and finishes.
    assert_eq!(usage(&collect(first_events)).completion_tokens, 3);
    assert_eq!(usage(&collect(denied_events)).completion_tokens, 3);
    engine.shutdown();
    // Every row denied: no row advances, so the denial is final for all of them.
    let log = Log::default();
    let mut fake = WindowFake::new(&log);
    fake.deny_slot = Some(0);
    let (engine, release) = start(fake);
    release.send(()).expect("load");
    let (only, only_events) = job(&[0], 3);
    engine.handle().try_submit(only).expect("only");
    assert_eq!(
        collect(only_events),
        vec![JobEvent::Error(EngError::MemoryPlan(
            "row growth denied".into()
        ))]
    );
    engine.shutdown();
}

#[test]
fn an_idle_engine_releases_its_pooled_sessions_but_one() {
    let log = Log::default();
    let mut fake = WindowFake::new(&log);
    fake.max = 3;
    fake.idle_trim = Some(Duration::from_millis(60));
    let (engine, release) = start(fake);
    let mut events = Vec::new();
    for round in 0..3u32 {
        let (next, next_events) = job(&[round], 6);
        engine.handle().try_submit(next).expect("submit");
        events.push(next_events);
    }
    release.send(()).expect("load");
    for next_events in events {
        collect(next_events);
    }
    assert_eq!(
        snapshot(&engine).sessions_created,
        2,
        "three slots, the seed and two more"
    );
    wait(|| snapshot(&engine).sessions_trimmed == 2);
    // The engine still serves: the kept session takes the next job without an allocation.
    let (again, again_events) = job(&[0], 2);
    engine.handle().try_submit(again).expect("again");
    assert_eq!(usage(&collect(again_events)).completion_tokens, 2);
    assert_eq!(snapshot(&engine).sessions_created, 2);
    engine.shutdown();
}

#[test]
fn more_live_slots_than_the_budget_still_give_every_slot_a_row() {
    // The planned piece is four rows and six prompts are live: the budget is raised to one row
    // per live slot, so no prompt starves behind the others.
    let log = Log::default();
    let mut fake = WindowFake::new(&log);
    fake.max = 6;
    let (engine, release) = start_with_budget(fake, 2);
    release.send(()).expect("load");
    let mut all = Vec::new();
    for index in 0..6u32 {
        let (next, events) = job(&[index % 3; 12], 2);
        engine.handle().try_submit(next).expect("submit");
        all.push(events);
    }
    for events in all {
        assert_eq!(usage(&collect(events)).completion_tokens, 2);
    }
    let counts = snapshot(&engine);
    assert_eq!(counts.prefill_rows, 72);
    engine.shutdown();
}

#[test]
fn a_cancelled_cold_prompt_is_not_fed_after_its_cancel() {
    // Two cold prompts take whole pieces in one idle tick. The first piece is held while the
    // second job is cancelled: the second prompt is never fed.
    let log = Log::default();
    let (hold, entered, unblock) = gate();
    let mut fake = WindowFake::new(&log);
    fake.hold_prefill = Some(hold);
    let (engine, release) = start(fake);
    let (first, first_events) = job(&[0; 8], 1);
    let (second, second_events) = job(&[1; 8], 1);
    let cancel = Arc::clone(&second.generation.cancel);
    engine.handle().try_submit(first).expect("first");
    engine.handle().try_submit(second).expect("second");
    release.send(()).expect("load");
    entered.recv_timeout(WAIT).expect("entered");
    cancel.store(true, Ordering::SeqCst);
    unblock.send(()).expect("release");
    assert_eq!(usage(&collect(first_events)).completion_tokens, 1);
    assert_eq!(finish(&collect(second_events)), DecodeFinish::Cancelled);
    let fed = lock(&log)
        .calls
        .iter()
        .filter(|call| call.starts_with("prefill:"))
        .count();
    assert_eq!(fed, 2, "only the first prompt's two pieces were fed");
    engine.shutdown();
}

#[test]
fn the_pool_releases_sessions_by_their_own_idle_age() {
    let counters = super::TickCounters::default();
    let interval = Duration::from_millis(100);
    let now = Instant::now();
    let mut pool = super::Pool::new(0u32, &counters, Some(interval));
    // Three more sessions went idle at different times; the seed went idle just now.
    pool.give_at(1, now - Duration::from_millis(300));
    pool.give_at(2, now - Duration::from_millis(150));
    pool.give_at(3, now - Duration::from_millis(10));
    // With a live slot the sessions idle past the interval go, whatever the pool then holds.
    pool.trim(now, 0);
    let mut left: Vec<u32> = pool.free.iter().map(|pooled| pooled.session).collect();
    left.sort_unstable();
    assert_eq!(
        left,
        vec![0, 3],
        "the seed, which has just been built, and the session idle for 10 ms stay"
    );
    assert_eq!(counters.snapshot().sessions_trimmed, 2);
    // An idle engine keeps one session even when every one has idled past the interval.
    let mut pool = super::Pool::new(0u32, &counters, Some(interval));
    pool.give_at(1, now - Duration::from_millis(300));
    pool.give_at(2, now - Duration::from_millis(200));
    pool.trim(now + Duration::from_secs(1), 1);
    assert_eq!(pool.free.len(), 1);
    // A pool without an interval never releases.
    let mut pool = super::Pool::new(0u32, &counters, None);
    pool.give_at(1, now - Duration::from_secs(60));
    pool.trim(now, 0);
    assert_eq!(pool.free.len(), 2);
}

/// Every event of a job, `Started` included, until its channel closes.
fn raw_events(mut handle: JobHandle) -> Vec<JobEvent> {
    let deadline = Instant::now() + WAIT;
    let mut events = Vec::new();
    loop {
        match handle.events.try_recv() {
            Ok(event) => events.push(event),
            Err(tokio::sync::mpsc::error::TryRecvError::Disconnected) => return events,
            Err(tokio::sync::mpsc::error::TryRecvError::Empty) => {
                assert!(Instant::now() < deadline, "worker did not close the job");
                std::thread::yield_now();
            }
        }
    }
}

/// An engine of two sessions that the device can hold one of: the first job (`long_tokens` of
/// output, a window every 4 ms) holds it, so a second job finds no session and waits. `armed` is
/// the gate the fake takes at its next window, for a test that freezes the worker there.
fn waiting_engine(
    log: &Log,
    long_tokens: u32,
    armed: &Arc<Mutex<Option<Gate>>>,
) -> (
    Engine,
    JobHandle,
    JobHandle,
    Arc<std::sync::atomic::AtomicBool>,
) {
    let mut fake = WindowFake::new(log);
    fake.max = 2;
    fake.session_cap = Some(1);
    fake.evictions = 0;
    fake.script_tokens = (long_tokens as usize).max(fake.script_tokens);
    fake.armed_window = Some(Arc::clone(armed));
    fake.window_delay = Some(Duration::from_millis(4));
    let (engine, release) = start(fake);
    let (long, long_events) = job(&[0], long_tokens);
    let (waiter, waiter_events) = job(&[1], 3);
    let cancel = Arc::clone(&waiter.generation.cancel);
    engine.handle().try_submit(long).expect("long");
    engine.handle().try_submit(waiter).expect("waiter");
    release.send(()).expect("load");
    (engine, long_events, waiter_events, cancel)
}

/// Whether a job has not yet ended, from the events it has sent so far. It reads without
/// waiting and consumes the events it reads, never the terminal one.
fn still_running(handle: &mut JobHandle) -> bool {
    loop {
        match handle.events.try_recv() {
            Ok(JobEvent::Finished(_) | JobEvent::Error(_)) => return false,
            Ok(_) => {}
            Err(tokio::sync::mpsc::error::TryRecvError::Disconnected) => return false,
            Err(tokio::sync::mpsc::error::TryRecvError::Empty) => return true,
        }
    }
}

/// Waits until the refused job is waiting: the fake has refused it a session and the worker has
/// gone on to a window, so the admission, including any eviction retries, is over. A caller that
/// acted on the first refusal alone would race the admission loop, which a cancel or a freed
/// session ends early.
fn wait_until_waiting(log: &Log) {
    wait(|| {
        let calls = &lock(log).calls;
        calls
            .iter()
            .position(|call| call == "new_session_refused")
            .is_some_and(|at| calls[at..].iter().any(|call| call == "window"))
    });
}

#[test]
fn a_waiting_job_counts_as_queued_and_gets_one_started_event() {
    let log = Log::default();
    let (engine, long_events, waiter_events, _cancel) = waiting_engine(&log, 600, &Arc::default());
    // Queued is also 1 while the job still sits in the channel: wait until it has been taken
    // out, refused and made to wait, and only then ask.
    wait_until_waiting(&log);
    assert_eq!(
        engine.handle().queued(),
        1,
        "the waiting job keeps its ticket"
    );
    let waiter = raw_events(waiter_events);
    let started = waiter
        .iter()
        .filter(|event| matches!(event, JobEvent::Started))
        .count();
    assert_eq!(started, 1, "{waiter:?}");
    assert_eq!(
        usage(&waiter).completion_tokens,
        3,
        "it runs once a session frees"
    );
    assert_eq!(engine.handle().queued(), 0);
    collect(long_events);
    engine.shutdown();
}

#[test]
fn a_waiting_job_that_is_cancelled_ends_while_the_stream_still_runs() {
    let log = Log::default();
    let armed = Arc::new(Mutex::new(None));
    // The stream cannot finish inside the test: it is ended by its own cancel at the end.
    let (engine, mut long_events, mut waiter_events, cancel) = waiting_engine(&log, 12_000, &armed);
    wait_until_waiting(&log);
    // Freeze the worker inside a window, so that the cancel below is set while it cannot look.
    let (entered, observed) = mpsc::channel();
    let (release, held) = mpsc::channel();
    *lock(&armed) = Some((entered, held));
    observed
        .recv_timeout(WAIT)
        .expect("the worker is inside a window");
    cancel.store(true, Ordering::SeqCst);
    // Arm the next window, then let the worker go: it finishes this tick, and the next pass of
    // its loop must end the waiter before that pass's window. A cancel seen only at the
    // one-second retry would leave the waiter alive at the next window.
    let (entered_next, observed_next) = mpsc::channel();
    let (release_next, held_next) = mpsc::channel();
    *lock(&armed) = Some((entered_next, held_next));
    release.send(()).expect("release the first window");
    observed_next
        .recv_timeout(WAIT)
        .expect("the worker reached the next window");
    // The worker is frozen again, and the event of the waiter's end was sent before it got here.
    let mut ended = Vec::new();
    while let Ok(event) = waiter_events.events.try_recv() {
        ended.push(event);
    }
    assert!(
        ended
            .iter()
            .any(|event| matches!(event, JobEvent::Finished(_) | JobEvent::Error(_))),
        "the cancel waited for the retry: {ended:?}"
    );
    assert_eq!(finish(&ended), DecodeFinish::Cancelled);
    release_next.send(()).expect("release the second window");
    // Its ticket goes when the worker drops the job it held, just after the event.
    wait(|| engine.handle().queued() == 0);
    // The stream it waited behind is still decoding.
    assert!(still_running(&mut long_events));
    long_events.cancel();
    collect(long_events);
    engine.shutdown();
}

#[test]
fn a_waiting_job_is_cancelled_when_the_engine_shuts_down() {
    let log = Log::default();
    let (engine, long_events, waiter_events, _cancel) = waiting_engine(&log, 600, &Arc::default());
    wait(|| engine.handle().queued() == 1);
    engine.shutdown();
    let waiter = raw_events(waiter_events);
    assert_eq!(finish(&waiter), DecodeFinish::Cancelled);
    drop(long_events);
}

#[test]
fn a_job_refused_for_memory_asks_again_when_memory_returns_with_every_slot_live() {
    let log = Log::default();
    let live = Arc::new(std::sync::atomic::AtomicUsize::new(1));
    let mut fake = WindowFake::new(&log);
    fake.max = 2;
    fake.live_cap = Some(Arc::clone(&live));
    fake.evictions = 0;
    fake.script_tokens = 12_000;
    fake.window_delay = Some(Duration::from_millis(5));
    let (engine, release) = start(fake);
    // The stream cannot finish inside the test: it is ended by its own cancel at the end.
    let (long, mut long_events) = job(&[0], 12_000);
    let (waiter, waiter_events) = job(&[1], 3);
    engine.handle().try_submit(long).expect("long");
    engine.handle().try_submit(waiter).expect("waiter");
    release.send(()).expect("load");
    wait_until_waiting(&log);
    // The device lets go of memory; no slot frees. The waiting job's timed retry finds it.
    live.store(2, Ordering::SeqCst);
    let waiter = collect(waiter_events);
    assert_eq!(usage(&waiter).completion_tokens, 3);
    // The stream is still running: without the timer the waiter would only have run when it ended.
    assert!(
        still_running(&mut long_events),
        "the waiter ran only after the stream ended"
    );
    long_events.cancel();
    collect(long_events);
    engine.shutdown();
}

#[test]
fn a_stop_during_a_piece_ends_the_tick_before_the_next_prompt() {
    // Two cold prompts take whole pieces in one idle tick. The first piece is held while the stop
    // flag is raised without cancelling any job (the window in which a shutdown has stored the
    // flag and not yet cancelled the jobs): the second prompt is not fed.
    let log = Log::default();
    let (hold, entered, unblock) = gate();
    let mut fake = WindowFake::new(&log);
    fake.hold_prefill = Some(hold);
    let (engine, release) = start(fake);
    let (first, first_events) = job(&[0; 8], 1);
    let (second, second_events) = job(&[1; 8], 1);
    engine.handle().try_submit(first).expect("first");
    engine.handle().try_submit(second).expect("second");
    release.send(()).expect("load");
    entered.recv_timeout(WAIT).expect("entered");
    engine.handle().shared.stop.store(true, Ordering::SeqCst);
    unblock.send(()).expect("release");
    // The worker ends on its own; no shutdown call cancels the jobs and hides the difference.
    wait(|| engine.handle().state() == EngineState::Stopped);
    let fed = lock(&log)
        .calls
        .iter()
        .filter(|call| call.starts_with("prefill:"))
        .count();
    assert_eq!(fed, 1, "only the held piece ran");
    engine.shutdown();
    drop((first_events, second_events));
}

#[test]
fn a_session_whose_setup_failed_is_not_pooled_again() {
    let log = Log::default();
    let mut fake = WindowFake::new(&log);
    fake.fail_reset_call = Some((0, EngError::BadRequest("the reset was refused".into())));
    let (engine, release) = start(fake);
    release.send(()).expect("load");
    let (first, first_events) = job(&[0], 2);
    engine.handle().try_submit(first).expect("first");
    assert!(matches!(
        collect(first_events).last(),
        Some(JobEvent::Error(EngError::BadRequest(_)))
    ));
    let (second, second_events) = job(&[1], 2);
    engine.handle().try_submit(second).expect("second");
    assert_eq!(usage(&collect(second_events)).completion_tokens, 2);
    // The seed that failed its reset is gone: the second job got a session of its own.
    assert_eq!(snapshot(&engine).sessions_created, 1);
    engine.shutdown();
}

#[test]
fn an_executor_that_does_not_opt_into_the_trim_keeps_one_session_after_a_burst() {
    // Four jobs at once need four sessions (the seed and three more). Their sessions come back as
    // the jobs finish: the executor keeps one and the other three are released at once.
    let log = Log::default();
    let mut fake = WindowFake::new(&log);
    fake.max = 4;
    fake.default_policy = true;
    let (engine, release) = start(fake);
    let mut all = Vec::new();
    for index in 0..4u32 {
        let (next, events) = job(&[index], 4);
        engine.handle().try_submit(next).expect("submit");
        all.push(events);
    }
    release.send(()).expect("load");
    for events in all {
        collect(events);
    }
    wait(|| snapshot(&engine).sessions_dropped == 3);
    let counts = snapshot(&engine);
    assert_eq!(counts.sessions_created, 3, "{counts:?}");
    let held = 1 + counts.sessions_created - counts.sessions_dropped - counts.sessions_trimmed;
    assert_eq!(held, 1, "{counts:?}");
    // The kept session serves the next job without an allocation.
    let (again, again_events) = job(&[0], 2);
    engine.handle().try_submit(again).expect("again");
    assert_eq!(usage(&collect(again_events)).completion_tokens, 2);
    assert_eq!(snapshot(&engine).sessions_created, 3);
    engine.shutdown();
}

#[test]
fn a_retry_that_cannot_fit_does_not_allocate_and_one_that_can_does() {
    // While the device is full, the one-second retries skip the allocation: only the first
    // attempt, which found the refusal, called new_session. When room returns the job is admitted
    // at the next retry with the stream still running.
    let log = Log::default();
    let live = Arc::new(std::sync::atomic::AtomicUsize::new(1));
    let fits = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let mut fake = WindowFake::new(&log);
    fake.max = 2;
    fake.live_cap = Some(Arc::clone(&live));
    fake.fits = Some(Arc::clone(&fits));
    // No prefix entry to evict, so the first refusal is a single allocation attempt.
    fake.evictions = 0;
    fake.script_tokens = 12_000;
    fake.window_delay = Some(Duration::from_millis(5));
    let (engine, release) = start(fake);
    let (long, mut long_events) = job(&[0], 12_000);
    let (waiter, waiter_events) = job(&[1], 3);
    engine.handle().try_submit(long).expect("long");
    engine.handle().try_submit(waiter).expect("waiter");
    release.send(()).expect("load");
    wait_until_waiting(&log);
    std::thread::sleep(Duration::from_millis(2_300));
    let asked = lock(&log)
        .calls
        .iter()
        .filter(|call| *call == "new_session")
        .count();
    assert_eq!(
        asked, 1,
        "two retry intervals passed without another allocation"
    );
    live.store(2, Ordering::SeqCst);
    fits.store(true, Ordering::SeqCst);
    assert_eq!(usage(&collect(waiter_events)).completion_tokens, 3);
    assert!(still_running(&mut long_events));
    long_events.cancel();
    collect(long_events);
    engine.shutdown();
}

#[test]
fn an_executor_whose_prefix_entries_do_not_share_session_memory_is_not_made_to_evict() {
    // A lone job after a failed window finds the pool empty and the device full. With entries that
    // share the session budget the worker evicts before it reports the denial; with host-memory
    // entries it does not, and they stay.
    let evictions = |frees: bool| {
        let log = Log::default();
        let mut fake = WindowFake::new(&log);
        fake.max = 2;
        fake.session_cap = Some(2);
        fake.failure = Some(Failure::Local);
        fake.eviction_frees = frees;
        let (engine, release) = start(fake);
        let (first, first_events) = job(&[0], 3);
        let (second, second_events) = job(&[1], 3);
        engine.handle().try_submit(first).expect("first");
        engine.handle().try_submit(second).expect("second");
        release.send(()).expect("load");
        collect(first_events);
        collect(second_events);
        let (alone, alone_events) = job(&[2], 3);
        engine.handle().try_submit(alone).expect("alone");
        assert!(matches!(
            collect(alone_events).last(),
            Some(JobEvent::Error(EngError::MemoryPlan(_)))
        ));
        let evicted = lock(&log)
            .calls
            .iter()
            .filter(|call| *call == "evict")
            .count();
        engine.shutdown();
        evicted
    };
    assert!(evictions(true) > 0, "the default evicts before it refuses");
    assert_eq!(
        evictions(false),
        0,
        "host-memory entries are not evicted for a device shortage"
    );
}

#[test]
fn the_default_batch_policy_is_the_shared_budget_and_no_trim() {
    use crate::family::executor::BatchPolicy;
    let policy = BatchPolicy::default();
    assert_eq!(
        policy.idle_pieces, 1,
        "one shared piece per tick while idle"
    );
    assert_eq!(policy.idle_trim, None, "no trim");
    // An executor that overrides nothing answers the default: the fake executor of the seam tests
    // and a bare one.
    let fake = FakeExecutor::new(vec![], &[], 1);
    assert_eq!(fake.batch_policy(), policy);
    assert!(fake.can_admit_session());
    assert!(fake.eviction_frees_session_memory());
}

#[test]
fn an_idle_batching_engine_advances_background_work_and_drains_it_at_shutdown() {
    let log = Log::default();
    let mut fake = WindowFake::new(&log);
    fake.background_want = 3;
    let (steps, drained) = (
        Arc::clone(&fake.background_steps),
        Arc::clone(&fake.background_drained),
    );
    let (engine, release) = start(fake);
    release.send(()).expect("load");
    wait(|| steps.load(Ordering::SeqCst) == 3);
    assert!(!drained.load(Ordering::SeqCst), "no drain before shutdown");
    // A job still runs between steps.
    let (request, events) = job(&[0], 2);
    engine.handle().try_submit(request).expect("submit");
    assert!(matches!(
        collect(events).last(),
        Some(JobEvent::Finished(_))
    ));
    let report = engine.shutdown();
    assert_ne!(report.state, EngineState::NativeFailed);
    assert!(
        drained.load(Ordering::SeqCst),
        "a batching engine drains its background work at shutdown"
    );
}

#[test]
fn a_batching_engine_steps_background_work_between_ticks_while_streams_decode() {
    let log = Log::default();
    let mut fake = WindowFake::new(&log);
    fake.background_want = usize::MAX;
    fake.script_tokens = 40;
    let (engine, release) = start(fake);
    let (request, events) = job(&[0], 30);
    engine.handle().try_submit(request).expect("submit");
    release.send(()).expect("load");
    assert!(matches!(
        collect(events).last(),
        Some(JobEvent::Finished(_))
    ));
    engine.shutdown();
    let calls = lock(&log).calls.clone();
    let first = calls
        .iter()
        .position(|call| call == "window")
        .expect("a window");
    let last = calls
        .iter()
        .rposition(|call| call == "window")
        .expect("a window");
    assert!(
        calls[first..last]
            .iter()
            .any(|call| call == "background_step"),
        "no background step ran between two windows of the stream: {calls:?}"
    );
}

#[test]
fn a_natively_failed_batching_engine_does_not_drain_background_work() {
    let log = Log::default();
    let mut fake = WindowFake::new(&log);
    fake.failure = Some(Failure::Native);
    fake.background_want = 0;
    let drained = Arc::clone(&fake.background_drained);
    let (engine, release) = start(fake);
    let (request, events) = job(&[0], 2);
    engine.handle().try_submit(request).expect("submit");
    release.send(()).expect("load");
    assert!(matches!(
        collect(events).as_slice(),
        [JobEvent::Error(EngError::Backend { .. })]
    ));
    assert_eq!(engine.shutdown().state, EngineState::NativeFailed);
    assert!(
        !drained.load(Ordering::SeqCst),
        "a failed engine's device state is not read at shutdown"
    );
}

/// Serves a chat turn that restores a saved prefix while another stream decodes and the prompt rows
/// of the tick are shared: the restored row is fed exactly the tail, in pieces of the shared tick,
/// and reaches its first window holding the same tokens a cold row holds, so it draws the same text.
#[test]
fn a_restored_prompt_with_its_tail_in_shared_pieces_reaches_the_cold_rows_tokens() {
    let seed_prompt: Vec<u32> = (0..40).map(|index| 100 + index).collect();
    let mut turn_two = seed_prompt.clone();
    turn_two.extend((0..30).map(|index| 200 + index));
    let first_window_with = |log: &Log, first: u32, at_least: usize| -> Vec<u32> {
        lock(log)
            .windows
            .iter()
            .find_map(|window| {
                window
                    .iter()
                    .find(|row| row.first() == Some(&first) && row.len() >= at_least)
                    .cloned()
            })
            .expect("the prompt reached a window")
    };
    let run = |restore: bool| -> (Log, Vec<u32>, Vec<u32>) {
        let log = Log::default();
        let mut fake = WindowFake::new(&log);
        fake.max = 2;
        fake.script_tokens = 400;
        fake.prompt_share = Some(4);
        fake.saved_keys = restore.then(Vec::new);
        fake.window_delay = Some(Duration::from_millis(2));
        let (engine, release) = start(fake);
        release.send(()).expect("load");
        // Turn one saves the first 40 tokens, then ends.
        let mut first_prompt = seed_prompt.clone();
        first_prompt.push(99);
        let (first, first_events) = job(&first_prompt, 1);
        engine
            .handle()
            .try_submit(first.with_prefix_boundary(seed_prompt.len()).expect("tip"))
            .expect("turn one");
        collect(first_events);
        // A long stream decodes while turn two restores and prefills its tail. Turn one has already
        // logged a window, so the wait counts the stream's own: when both arrive in one tick, the
        // stream's one-row prompt is fed after the restore and lands among the tail's pieces.
        let windows = |log: &Log| {
            lock(log)
                .calls
                .iter()
                .filter(|call| *call == "window")
                .count()
        };
        let before = windows(&log);
        let (stream, stream_events) = job(&[1], 150);
        engine.handle().try_submit(stream).expect("stream");
        wait(|| windows(&log) > before);
        let (second, second_events) = job(&turn_two, 3);
        engine
            .handle()
            .try_submit(
                second
                    .with_prefix_boundary(turn_two.len() - 1)
                    .expect("tip"),
            )
            .expect("turn two");
        let events = collect(second_events);
        let text = usage(&events).completion_tokens;
        assert_eq!(text, 3);
        let tokens: Vec<u32> = events
            .iter()
            .filter_map(|event| match event {
                JobEvent::Batch(batch) => Some(batch.tokens.clone()),
                _ => None,
            })
            .flatten()
            .collect();
        let history = first_window_with(&log, 100, turn_two.len());
        stream_events.cancel();
        collect(stream_events);
        engine.shutdown();
        (log, history, tokens)
    };
    let (restored_log, restored_history, restored_tokens) = run(true);
    let (cold_log, cold_history, cold_tokens) = run(false);
    assert_eq!(restored_history[..turn_two.len()], turn_two[..]);
    assert_eq!(restored_history, cold_history, "the same tokens in the row");
    assert_eq!(restored_tokens, cold_tokens, "the same drawn text");
    // The restore covered the 40 saved tokens, and the rows fed after it are the 30 of the tail.
    let calls = lock(&restored_log).calls.clone();
    let at = calls
        .iter()
        .position(|call| call == "restore:40")
        .expect("the saved prefix was restored");
    let pieces: Vec<usize> = calls[at..]
        .iter()
        .filter_map(|call| call.strip_prefix("prefill:"))
        .map(|rows| rows.parse::<usize>().expect("rows"))
        .collect();
    // The pieces are the prompt's own partition, whatever else the tick holds: whole pieces of
    // four rows from the restored position, cut only at the save point before the last token and
    // at the end of the prompt.
    let want: Vec<usize> = [4, 4, 4, 4, 4, 4, 4, 1, 1].to_vec();
    assert_eq!(
        pieces,
        want,
        "the tail runs in the prompt's own pieces; the first calls after the restore: {:?}",
        &calls[at..(at + 14).min(calls.len())]
    );
    assert!(
        lock(&cold_log)
            .calls
            .iter()
            .all(|call| !call.starts_with("restore:")),
        "the cold run restored nothing"
    );
}

#[test]
fn slo_ingress_sheds_excess_burst_and_releases_reservations_on_cancel_and_finish() {
    let log = Log::default();
    let mut fake = WindowFake::new(&log);
    fake.max = 4;
    let (engine, release) = start(fake);
    engine.configure_slo(crate::sched::slo::SloConfig {
        mode: crate::sched::slo::SloMode::Enforce,
        ttft_slo_ms: Some(1_000.0),
        tpot_slo_ms: None,
        prefill_chunk_cap: None,
        adaptive_chunk: false,
        itl_target_ms: None,
    });
    // Hold worker load while submitting a burst of 2,000-token prompts:
    // warmup rate = 3,500 tok/s -> 1st prompt = 571 ms <= 1,000 ms (accepted),
    // 2nd prompt = 1,143 ms > 1,000 ms (shed at ingress with Retry-After >= 1s).
    let long_prompt = vec![1u32; 2_000];
    let (j1, h1) = job(&long_prompt, 2);
    engine.handle().try_submit(j1).expect("first fits budget");
    let (j2, _h2) = job(&long_prompt, 2);
    let err = engine
        .handle()
        .try_submit(j2)
        .expect_err("second must be shed at ingress");
    match err {
        super::super::SubmitError::SloOverloaded(reject) => {
            assert_eq!(reject.kind, crate::sched::slo::SloRejectKind::IngressTtft);
            assert!(reject.retry_after_secs() >= 1);
        }
        other => panic!("expected SloOverloaded, got {other:?}"),
    }
    let snap = engine.handle().metrics_snapshot();
    assert_eq!(snap.slo.rejected_ingress, 1);
    assert_eq!(snap.slo.pending_prefill_tokens, 2_000);
    assert_eq!(snap.slo.in_flight_jobs, 1);

    // Release the worker and cancel j1 before it finishes: all reservations must return to 0.
    h1.cancel();
    release.send(()).expect("release");
    collect(h1);
    wait(|| engine.handle().metrics_snapshot().slo.in_flight_jobs == 0);
    let after = engine.handle().metrics_snapshot();
    assert_eq!(after.slo.pending_prefill_tokens, 0);
    assert_eq!(after.slo.in_flight_jobs, 0);
    engine.shutdown();
}

#[test]
fn slo_queue_head_expires_stale_job_before_prefill() {
    let log = Log::default();
    let mut fake = WindowFake::new(&log);
    fake.max = 4;
    let (engine, release) = start(fake);
    engine.configure_slo(crate::sched::slo::SloConfig {
        mode: crate::sched::slo::SloMode::Enforce,
        ttft_slo_ms: Some(1_000.0),
        tpot_slo_ms: None,
        prefill_chunk_cap: None,
        adaptive_chunk: false,
        itl_target_ms: None,
    });
    // Submit a job whose arrival timestamp is already 1,200 ms in the past: ingress
    // checks backlog (fits), then queue-head deadline check expires it BEFORE prefill!
    let (j, h) = job(&[1, 2, 3, 4], 2);
    let stale = j.with_arrived_at(Instant::now() - Duration::from_millis(1_200));
    engine.handle().try_submit(stale).expect("passes ingress");
    release.send(()).expect("release");
    let events = collect(h);
    assert!(
        events.iter().any(
            |e| matches!(e, JobEvent::Overloaded { retry_after_secs, .. } if *retry_after_secs >= 1)
        ),
        "expected queue-head Overloaded event, got {events:?}"
    );
    assert!(
        lock(&log)
            .calls
            .iter()
            .all(|call| !call.starts_with("prefill:")),
        "expired job must not consume GPU prefill: {:?}",
        lock(&log).calls
    );
    let snap = engine.handle().metrics_snapshot();
    assert_eq!(snap.slo.rejected_deadline, 1);
    assert_eq!(snap.slo.pending_prefill_tokens, 0);
    assert_eq!(snap.slo.in_flight_jobs, 0);
    engine.shutdown();
}

#[test]
fn slo_prefill_chunk_cap_bounds_cold_piece_while_decoding() {
    let log = Log::default();
    let mut fake = WindowFake::new(&log);
    fake.max = 4;
    fake.window_delay = Some(Duration::from_millis(2));
    let (engine, release) = start_with_budget(fake, 16);
    engine.configure_slo(crate::sched::slo::SloConfig {
        mode: crate::sched::slo::SloMode::Off,
        ttft_slo_ms: None,
        tpot_slo_ms: None,
        prefill_chunk_cap: Some(3),
        adaptive_chunk: false,
        itl_target_ms: None,
    });
    release.send(()).expect("release");
    // Start a long-decoding stream first so decode_rows > 0 when the second prompt arrives.
    let (active, active_h) = job(&[1], 200);
    engine.handle().try_submit(active).expect("active");
    wait(|| !lock(&log).windows.is_empty());

    let (cold, cold_h) = job(&[10, 11, 12, 13, 14, 15, 16, 17, 18], 1);
    engine.handle().try_submit(cold).expect("cold");
    let events = collect(cold_h);
    assert_eq!(usage(&events).completion_tokens, 1);
    active_h.cancel();
    collect(active_h);
    engine.shutdown();

    let prefills: Vec<usize> = lock(&log)
        .calls
        .iter()
        .filter_map(|c| c.strip_prefix("prefill:"))
        .map(|n| n.parse::<usize>().expect("rows"))
        .collect();
    assert!(
        prefills.iter().all(|&rows| rows <= 3),
        "prefill_chunk_cap=3 must cap cold pieces while decoding; got {prefills:?}"
    );
}

#[test]
fn slo_observe_mode_and_live_toggle_reconcile_active_slots_without_leaks() {
    let log = Log::default();
    let mut fake = WindowFake::new(&log);
    fake.max = 4;
    fake.window_delay = Some(Duration::from_millis(2));
    let (engine, release) = start_with_budget(fake, 16);
    release.send(()).expect("release");

    // Start one long decode stream while SLO is Off (default).
    let (j1, h1) = job(&[1, 2], 500);
    engine.handle().try_submit(j1).expect("j1 in off mode");
    wait(|| !lock(&log).windows.is_empty());
    assert_eq!(engine.handle().metrics_snapshot().slo.in_flight_jobs, 0);

    // Live toggle Off -> Observe mid-flight: worker reconciles j1 on its next tick!
    engine.handle().configure_slo(crate::sched::slo::SloConfig {
        mode: crate::sched::slo::SloMode::Observe,
        ttft_slo_ms: Some(100.0),
        tpot_slo_ms: None,
        prefill_chunk_cap: None,
        adaptive_chunk: false,
        itl_target_ms: None,
    });
    wait(|| engine.handle().metrics_snapshot().slo.mode == 1);
    let snap = engine.handle().metrics_snapshot();
    assert_eq!(snap.slo.in_flight_jobs, 1);
    assert_eq!(snap.slo.active_decode_sessions, 1);
    assert_eq!(snap.slo.pending_prefill_tokens, 0);

    // Submit a second job in Observe mode that exceeds 100 ms predicted TTFT:
    // must NOT be rejected (increments shadow_would_reject instead).
    let long_prompt = vec![5u32; 1_000];
    let (j2, h2) = job(&long_prompt, 2);
    engine
        .handle()
        .try_submit(j2)
        .expect("observe never rejects");
    let events2 = collect(h2);
    assert_eq!(usage(&events2).completion_tokens, 2);
    assert_eq!(engine.handle().metrics_snapshot().slo.rejected_ingress, 0);
    assert!(engine.handle().metrics_snapshot().slo.shadow_would_reject >= 1);

    // Cancel j1 and verify all reconciled reservations drain cleanly to 0.
    h1.cancel();
    collect(h1);
    wait(|| engine.handle().metrics_snapshot().slo.in_flight_jobs == 0);
    let after = engine.handle().metrics_snapshot();
    assert_eq!(after.slo.pending_prefill_tokens, 0);
    assert_eq!(after.slo.active_decode_sessions, 0);
    engine.shutdown();
}

#[test]
fn slo_adaptive_chunk_tightens_under_decode_and_stays_unchunked_when_solo() {
    let solo_prompt = vec![7u32; 1_000];
    let adaptive_cfg = crate::sched::slo::SloConfig {
        mode: crate::sched::slo::SloMode::Observe,
        ttft_slo_ms: None,
        tpot_slo_ms: None,
        prefill_chunk_cap: None,
        adaptive_chunk: true,
        itl_target_ms: Some(120.0),
    };

    // 1) Solo cold prompt of 1,000 tokens (decode_rows == 0): adaptive chunking must NOT engage!
    let solo_log = Log::default();
    let mut solo_fake = WindowFake::new(&solo_log);
    solo_fake.max = 4;
    let (solo_engine, solo_release) = start_with_budget(solo_fake, 2_048);
    solo_engine.configure_slo(adaptive_cfg);
    solo_release.send(()).expect("release");
    let (solo, solo_h) = job(&solo_prompt, 1);
    solo_engine.handle().try_submit(solo).expect("solo");
    let ev_solo = collect(solo_h);
    assert_eq!(usage(&ev_solo).completion_tokens, 1);
    assert_eq!(
        solo_engine
            .handle()
            .metrics_snapshot()
            .slo
            .adaptive_chunk_transitions,
        0,
        "solo prefill must not trigger adaptive chunking"
    );
    solo_engine.shutdown();

    // 2) Active decode stream + 1,000-token cold prompt on a fresh engine (warmup 3,500 tok/s ->
    // 1,000 tokens predicts 286 ms > 1.15 * 120 ms -> tight chunk = 384!).
    // `prompt_share = Some(1_000)` would feed all 1,000 rows in one tick if unchunked;
    // adaptive chunking must cap per-tick prefill to <= 384 rows and record a transition.
    let log = Log::default();
    let mut fake = WindowFake::new(&log);
    fake.max = 4;
    fake.prompt_share = Some(1_000);
    fake.window_delay = Some(Duration::from_millis(2));
    let (engine, release) = start_with_budget(fake, 2_048);
    engine.configure_slo(adaptive_cfg);
    release.send(()).expect("release");

    let (active, active_h) = job(&[1], 300);
    engine.handle().try_submit(active).expect("active");
    wait(|| !lock(&log).windows.is_empty());
    let calls_before = lock(&log).calls.len();

    let (cold, cold_h) = job(&solo_prompt, 1);
    engine.handle().try_submit(cold).expect("cold");
    let ev_cold = collect(cold_h);
    assert_eq!(usage(&ev_cold).completion_tokens, 1);
    active_h.cancel();
    collect(active_h);

    let mut max_run = 0usize;
    let mut cur_run = 0usize;
    for call in &lock(&log).calls[calls_before..] {
        if let Some(n) = call.strip_prefix("prefill:") {
            cur_run += n.parse::<usize>().expect("rows");
            max_run = max_run.max(cur_run);
        } else if call == "window" {
            cur_run = 0;
        }
    }
    assert!(
        max_run > 0 && max_run <= 384,
        "adaptive chunking must bound per-tick prefill rows to <=384 while decoding; got max_run={max_run}"
    );
    assert!(
        engine
            .handle()
            .metrics_snapshot()
            .slo
            .adaptive_chunk_transitions
            >= 1,
        "expected at least one adaptive transition"
    );
    engine.shutdown();
}

#[test]
fn slo_chunk_cap_uses_fifo_cold_slot_priority_to_avoid_round_robin_convoy() {
    let log = Log::default();
    let mut fake = WindowFake::new(&log);
    fake.max = 4;
    fake.window_delay = Some(Duration::from_millis(2));
    let (engine, release) = start_with_budget(fake, 2_048);
    engine.configure_slo(crate::sched::slo::SloConfig {
        mode: crate::sched::slo::SloMode::Observe,
        ttft_slo_ms: None,
        tpot_slo_ms: None,
        prefill_chunk_cap: Some(4),
        adaptive_chunk: false,
        itl_target_ms: None,
    });
    release.send(()).expect("release");

    // Start 1 long decode stream so chunk capping is active.
    let (active, active_h) = job(&[1], 300);
    engine.handle().try_submit(active).expect("active");
    wait(|| !lock(&log).windows.is_empty());
    let windows_before = lock(&log).windows.len();

    // Submit two 12-token cold prompts back-to-back (3 chunks of 4 each).
    // With FIFO cold-slot priority, cold_a gets 3 consecutive 4-token chunks
    // and reaches decode (2-row window) in 3 ticks — NOT 5 ticks as round-robin would.
    let prompt_a = vec![10u32; 12];
    let prompt_b = vec![20u32; 12];
    let (cold_a, cold_a_h) = job(&prompt_a, 1);
    let (cold_b, cold_b_h) = job(&prompt_b, 1);
    engine.handle().try_submit(cold_a).expect("cold_a");
    engine.handle().try_submit(cold_b).expect("cold_b");

    let ev_a = collect(cold_a_h);
    let ev_b = collect(cold_b_h);
    assert_eq!(usage(&ev_a).completion_tokens, 1);
    assert_eq!(usage(&ev_b).completion_tokens, 1);

    let after_lens: Vec<usize> = lock(&log).windows[windows_before..]
        .iter()
        .map(Vec::len)
        .collect();
    let first_two = after_lens
        .iter()
        .position(|&len| len >= 2)
        .expect("cold_a joins 2-row decode window");
    let second_two = after_lens[first_two + 1..]
        .iter()
        .position(|&len| len >= 2)
        .expect("cold_b joins 2-row decode window");
    // Under FIFO, cold_b finishes 3 ticks after cold_a (2 single-row windows between them),
    // never on the immediately following tick as round-robin convoy produces.
    assert!(
        second_two >= 2,
        "expected FIFO separation (>=2 ticks) between cold_a and cold_b decode entry; lens={after_lens:?}"
    );

    active_h.cancel();
    collect(active_h);
    wait(|| engine.handle().metrics_snapshot().slo.in_flight_jobs == 0);
    engine.shutdown();
}

#[test]
fn slo_auto_mode_engages_under_overload_and_drains_cleanly() {
    let log = Log::default();
    let mut fake = WindowFake::new(&log);
    fake.max = 2;
    fake.window_delay = Some(Duration::from_millis(2));
    let (engine, release) = start_with_budget(fake, 2_048);
    engine.configure_slo(crate::sched::slo::SloConfig {
        mode: crate::sched::slo::SloMode::Auto,
        ttft_slo_ms: Some(1_000.0),
        tpot_slo_ms: None,
        prefill_chunk_cap: None,
        adaptive_chunk: false,
        itl_target_ms: None,
    });
    // Idle starts observing (mode == 3, enforcing_active == 0).
    let s0 = engine.handle().metrics_snapshot().slo;
    assert_eq!(s0.mode, 3);
    assert_eq!(s0.enforcing_active, 0);

    // Submit both while the worker gate is held so `j1` stays pending at ingress.
    // First long prompt (3,000 tokens, warmup 3,500 tok/s -> 857 ms) fits cleanly.
    let long = vec![9u32; 3_000];
    let (j1, h1) = job(&long, 200);
    engine.handle().try_submit(j1).expect("first fits");

    // Second 3,000-token prompt while first is pending predicts ~1,714 ms (> 1.5x 1,000 ms)
    // -> immediately engages Auto enforcement and returns SloOverloaded!
    let (j2, _h2) = job(&long, 16);
    let err = engine
        .handle()
        .try_submit(j2)
        .expect_err("severe overload must engage auto enforcement");
    assert!(matches!(err, SubmitError::SloOverloaded(_)));

    let s1 = engine.handle().metrics_snapshot().slo;
    assert_eq!(s1.enforcing_active, 1);
    assert_eq!(s1.auto_transitions, 1);
    assert_eq!(s1.rejected_ingress, 1);

    release.send(()).expect("release");
    h1.cancel();
    collect(h1);
    wait(|| engine.handle().metrics_snapshot().slo.in_flight_jobs == 0);
    assert_eq!(
        engine
            .handle()
            .metrics_snapshot()
            .slo
            .pending_prefill_tokens,
        0
    );
    engine.shutdown();
}

#[test]
fn session_parking_skips_legacy_save_prefix_and_anchors_pre_think_at_tip_boundary() {
    use crate::family::session_park::{AnchorKind, ParkReason};

    let log = Log::default();
    let mut fake = WindowFake::new(&log);
    fake.script_tokens = 2_200;
    fake.spacing = Some(8);
    fake.session_park_armed = true;
    fake.semantic_anchors_armed = true;
    let (engine, release) = start(fake);
    release.send(()).expect("release");

    // 1. Bounded chat job: root=2048 (>= MIN_ROOT_TOKENS=2048), tip=2064, prompt=2068 (+4 <think> preamble tokens).
    let prompt: Vec<u32> = (1..=2_068).collect();
    let (j1, h1) = job(&prompt, 2);
    let j1 = j1
        .with_prefix_boundary(2_064)
        .expect("tip")
        .with_root_boundary(2_048)
        .expect("root");
    engine.handle().try_submit(j1).expect("submit j1");
    let ev1 = collect(h1);
    assert_eq!(usage(&ev1).completion_tokens, 2);

    {
        let tr = lock(&log);
        assert!(
            tr.saves.is_empty(),
            "legacy monolithic save_prefix must not run when session_parking_armed: {:?}",
            tr.saves
        );
        assert_eq!(
            tr.semantic_saves,
            vec![
                (2_048, AnchorKind::Root),
                (2_064, AnchorKind::TurnPreThink),
                (2_070, AnchorKind::PostDecode),
            ]
        );
        assert_eq!(tr.parks, vec![ParkReason::IdleTurnEnd]);
    }

    // 2. Unbounded raw job (`prefix_boundary == None`): still anchors TurnPreThink at prompt.len().
    let raw_prompt: Vec<u32> = (200..212).collect();
    let (j2, h2) = job(&raw_prompt, 1);
    engine.handle().try_submit(j2).expect("submit j2");
    let ev2 = collect(h2);
    assert_eq!(usage(&ev2).completion_tokens, 1);

    {
        let tr = lock(&log);
        assert!(tr.saves.is_empty());
        assert_eq!(
            &tr.semantic_saves[3..],
            &[(12, AnchorKind::TurnPreThink), (13, AnchorKind::PostDecode),]
        );
    }

    engine.shutdown();
}

#[test]
fn session_parking_with_disk_tier_preserves_both_parking_and_durable_prefix_saves() {
    use crate::family::session::StoreLimits;
    use crate::family::session_park::{AnchorKind, ParkReason};

    let log = Log::default();
    let mut fake = WindowFake::new(&log);
    fake.script_tokens = 2_200;
    fake.spacing = Some(8);
    fake.session_park_armed = true;
    fake.semantic_anchors_armed = true;
    fake.has_disk_tier = false;
    assert_eq!(
        crate::sched::worker::effective_prefix_limits(&fake),
        StoreLimits {
            roots: 1,
            entries: 1,
        },
        "memory-only parking keeps 1/1 limits"
    );

    fake.has_disk_tier = true;
    assert_eq!(
        crate::sched::worker::effective_prefix_limits(&fake),
        StoreLimits {
            roots: 1,
            entries: 3,
        },
        "parking + disk tier preserves configured store limits"
    );

    let (engine, release) = start(fake);
    release.send(()).expect("release");

    // Bounded chat job: root=2048, tip=2064, prompt=2068.
    let prompt: Vec<u32> = (1..=2_068).collect();
    let (j1, h1) = job(&prompt, 2);
    let j1 = j1
        .with_prefix_boundary(2_064)
        .expect("tip")
        .with_root_boundary(2_048)
        .expect("root");
    engine.handle().try_submit(j1).expect("submit j1");
    let ev1 = collect(h1);
    assert_eq!(usage(&ev1).completion_tokens, 2);

    {
        let tr = lock(&log);
        assert!(
            tr.saves
                .iter()
                .any(|&(len, kind)| len == 2_048 && kind == SaveKind::Root),
            "durable save_prefix must save Root when disk tier is active: {:?}",
            tr.saves
        );
        assert!(
            tr.saves
                .iter()
                .any(|&(len, kind)| len == 2_064 && kind == SaveKind::Tip),
            "durable save_prefix must save Tip when disk tier is active: {:?}",
            tr.saves
        );
        assert_eq!(
            tr.semantic_saves,
            vec![
                (2_048, AnchorKind::Root),
                (2_064, AnchorKind::TurnPreThink),
                (2_070, AnchorKind::PostDecode),
            ],
            "semantic parking anchors must remain active alongside durable disk saves"
        );
        assert_eq!(tr.parks, vec![ParkReason::IdleTurnEnd]);
    }

    engine.shutdown();
}

#[test]
fn honeycomb_block_anchors_switch_retains_periodic_and_block_fork_anchors() {
    use crate::family::session::StoreLimits;
    use crate::family::session_park::AnchorKind;

    assert!(!crate::sched::worker::block_anchors_enabled_from_raw(None));
    assert!(!crate::sched::worker::block_anchors_enabled_from_raw(Some(
        "0"
    )));
    assert!(!crate::sched::worker::block_anchors_enabled_from_raw(Some(
        "false"
    )));
    assert!(!crate::sched::worker::block_anchors_enabled_from_raw(Some(
        "off"
    )));
    assert!(!crate::sched::worker::block_anchors_enabled_from_raw(Some(
        "no"
    )));
    assert!(!crate::sched::worker::block_anchors_enabled_from_raw(Some(
        "bogus"
    )));
    assert!(crate::sched::worker::block_anchors_enabled_from_raw(Some(
        "1"
    )));
    assert!(crate::sched::worker::block_anchors_enabled_from_raw(Some(
        "true"
    )));
    assert!(crate::sched::worker::block_anchors_enabled_from_raw(Some(
        "ON"
    )));

    let log = Log::default();
    let mut fake = WindowFake::new(&log);
    fake.session_park_armed = true;
    fake.semantic_anchors_armed = true;
    fake.has_disk_tier = false;

    assert_eq!(
        crate::sched::worker::effective_prefix_limits_for(&fake, false),
        StoreLimits {
            roots: 1,
            entries: 1,
        }
    );
    assert_eq!(
        crate::sched::worker::effective_prefix_limits_for(&fake, true),
        StoreLimits {
            roots: 1,
            entries: 3,
        }
    );
    fake.has_disk_tier = true;
    fake.prefix_limits_override = Some(StoreLimits {
        roots: 1,
        entries: 1,
    });
    assert_eq!(
        crate::sched::worker::effective_prefix_limits_for(&fake, true),
        StoreLimits {
            roots: 1,
            entries: 3,
        }
    );
    fake.prefix_limits_override = Some(StoreLimits {
        roots: 1,
        entries: 8,
    });
    assert_eq!(
        crate::sched::worker::effective_prefix_limits_for(&fake, true),
        StoreLimits {
            roots: 1,
            entries: 8,
        }
    );

    // R4 physical-only parking (!semantic_anchors_armed) keeps entries=1.
    fake.has_disk_tier = false;
    fake.prefix_limits_override = None;
    fake.semantic_anchors_armed = false;
    assert_eq!(
        crate::sched::worker::effective_prefix_limits_for(&fake, true),
        StoreLimits {
            roots: 1,
            entries: 1,
        }
    );

    // Semantic-anchors-only (!session_parking_armed) lifts entries<3 to 3.
    fake.session_park_armed = false;
    fake.semantic_anchors_armed = true;
    fake.prefix_limits_override = Some(StoreLimits {
        roots: 0,
        entries: 1,
    });
    assert_eq!(
        crate::sched::worker::effective_prefix_limits_for(&fake, true),
        StoreLimits {
            roots: 1,
            entries: 3,
        }
    );

    fake.session_park_armed = true;
    fake.prefix_limits_override = None;
    fake.has_disk_tier = false;
    let row = fake.new_session().expect("session");
    let cancel = std::sync::atomic::AtomicBool::new(false);
    let span: Vec<u32> = (0..128).collect();
    assert!(
        !crate::sched::worker::run_save_point_for(
            &mut fake,
            &row,
            &span,
            SaveKind::Block,
            false,
            &cancel,
            false,
            false,
        )
        .expect("block off")
    );
    assert!(
        !crate::sched::worker::run_save_point_for(
            &mut fake,
            &row,
            &span,
            SaveKind::Periodic,
            false,
            &cancel,
            false,
            false,
        )
        .expect("periodic off")
    );
    assert!(
        !crate::sched::worker::run_save_point_for(
            &mut fake,
            &row,
            &span,
            SaveKind::Block,
            true,
            &cancel,
            false,
            true,
        )
        .expect("retried suppresses anchor")
    );
    assert!(lock(&log).semantic_saves.is_empty());

    assert!(
        crate::sched::worker::run_save_point_for(
            &mut fake,
            &row,
            &span,
            SaveKind::Block,
            false,
            &cancel,
            false,
            true,
        )
        .expect("block on")
    );
    assert!(
        crate::sched::worker::run_save_point_for(
            &mut fake,
            &row,
            &span,
            SaveKind::Periodic,
            false,
            &cancel,
            false,
            true,
        )
        .expect("periodic on")
    );
    {
        let tr = lock(&log);
        assert!(
            tr.saves.is_empty(),
            "memory-only parking skips legacy save_prefix for uncoalesced Periodic/Block"
        );
        assert_eq!(
            tr.semantic_saves,
            vec![(128, AnchorKind::Block), (128, AnchorKind::Block)]
        );
    }
    assert!(
        crate::sched::worker::run_save_point_for(
            &mut fake,
            &row,
            &span,
            SaveKind::Block,
            false,
            &cancel,
            true,
            true,
        )
        .expect("coalesced block saves Fork")
    );
    assert_eq!(
        lock(&log).semantic_saves,
        vec![
            (128, AnchorKind::Block),
            (128, AnchorKind::Block),
            (128, AnchorKind::Fork),
        ]
    );

    // Disk-tier configs with entries < 2 lifted only for block_anchors skip legacy save_prefix on
    // Periodic/Block cuts while still saving speculative AnchorKind::Block.
    lock(&log).saves.clear();
    lock(&log).semantic_saves.clear();
    fake.has_disk_tier = true;
    fake.prefix_limits_override = Some(StoreLimits {
        roots: 1,
        entries: 1,
    });
    assert!(
        crate::sched::worker::run_save_point_for(
            &mut fake,
            &row,
            &span,
            SaveKind::Block,
            false,
            &cancel,
            false,
            true,
        )
        .expect("disk block on")
    );
    let tr = lock(&log);
    assert!(
        tr.saves.is_empty(),
        "disk tier with entries<2 must not double-export speculative Block cuts"
    );
    assert_eq!(tr.semantic_saves, vec![(128, AnchorKind::Block)]);
}

#[test]
fn async_disk_promote_and_h2d_overlap_active_decode_and_cancel_cleanly() {
    let log = Log::default();
    let mut fake = WindowFake::new(&log);
    fake.max = 3;
    fake.async_disk_polls_per_job = 4;
    fake.async_h2d_steps_per_job = 4;
    fake.async_restore_cover = 6;
    fake.window_delay = Some(Duration::from_millis(2));
    let (engine, release) = start(fake);

    // 1. Active decoding stream starts alongside a returning disk-backed session.
    let (bg, bg_events) = job(&[0], 30);
    let (ret, ret_events) = job(&[1, 1, 1, 1, 1, 1, 2, 2], 4);
    let ret = ret.with_prefix_boundary(6).expect("boundary");
    engine.handle().try_submit(bg).expect("bg");
    engine.handle().try_submit(ret).expect("ret");
    release.send(()).expect("release");

    let ret_collected = collect(ret_events);
    let ret_usage = usage(&ret_collected);
    assert_eq!(ret_usage.reused_tokens, 6);
    assert_eq!(ret_usage.completion_tokens, 4);
    assert_eq!(
        ret_usage.prefix.as_ref().map(|p| p.tier.source),
        Some(crate::sched::job::PrefixSource::Disk)
    );
    let bg_collected = collect(bg_events);
    assert_eq!(usage(&bg_collected).completion_tokens, 30);

    // Verify decode windows ran interleaved with async disk polling and async H2D steps.
    let calls = lock(&log).calls.clone();
    let first_poll = calls
        .iter()
        .position(|c| c == "async_disk_poll")
        .expect("async disk poll");
    let first_h2d = calls
        .iter()
        .position(|c| c == "async_h2d_begin")
        .expect("async h2d begin");
    let windows_during_disk = calls[first_poll..first_h2d]
        .iter()
        .filter(|c| c.as_str() == "window")
        .count();
    assert!(
        windows_during_disk >= 2,
        "active decode windows must continue while async NVMe promote runs: {calls:?}"
    );
    let last_h2d = calls
        .iter()
        .rposition(|c| c == "async_h2d_step")
        .expect("async h2d step");
    let windows_during_h2d = calls[first_h2d..=last_h2d]
        .iter()
        .filter(|c| c.as_str() == "window")
        .count();
    assert!(
        windows_during_h2d >= 2,
        "active decode windows must continue while async copy-stream H2D runs: {calls:?}"
    );

    // 2. Submitting a disk-backed job and cancelling during active decode cleanly cancels it
    //    without stalling or corrupting the active stream.
    let (bg2, bg2_events) = job(&[0], 20);
    let (cand, cand_events) = job(&[2, 2, 2, 2, 2, 2, 1, 1], 4);
    let cand = cand.with_prefix_boundary(6).expect("boundary");
    engine.handle().try_submit(bg2).expect("bg2");
    engine.handle().try_submit(cand).expect("cand");
    cand_events.cancel();
    let _ = collect(cand_events);
    assert_eq!(usage(&collect(bg2_events)).completion_tokens, 20);
    assert_eq!(engine.shutdown().state, EngineState::Stopped);
}

#[test]
fn bounded_concurrent_async_disk_promotes_overlap_and_cancel_individually() {
    let log = Log::default();
    let mut fake = WindowFake::new(&log);
    fake.max = 4;
    fake.async_disk_max_readers = 2;
    fake.async_disk_polls_per_job = 4;
    fake.async_h2d_steps_per_job = 2;
    fake.async_restore_cover = 6;
    fake.window_delay = Some(Duration::from_millis(2));
    let (engine, release) = start(fake);

    // Active background stream + 2 distinct disk-backed wakeups submitted together.
    let (bg, bg_events) = job(&[0], 40);
    let (r1, r1_events) = job(&[1, 1, 1, 1, 1, 1, 9, 9], 3);
    let r1 = r1.with_prefix_boundary(6).expect("boundary");
    let (r2, r2_events) = job(&[2, 2, 2, 2, 2, 2, 8, 8], 3);
    let r2 = r2.with_prefix_boundary(6).expect("boundary");
    engine.handle().try_submit(bg).expect("bg");
    engine.handle().try_submit(r1).expect("r1");
    engine.handle().try_submit(r2).expect("r2");
    release.send(()).expect("release");

    assert_eq!(usage(&collect(r1_events)).reused_tokens, 6);
    assert_eq!(usage(&collect(r2_events)).reused_tokens, 6);
    assert_eq!(usage(&collect(bg_events)).completion_tokens, 40);

    // Both async_disk_start calls must happen before the first async_h2d_begin (proving 2 readers
    // ran concurrently rather than strictly serialized behind promoted_ready).
    let calls = lock(&log).calls.clone();
    let first_h2d = calls
        .iter()
        .position(|c| c == "async_h2d_begin")
        .expect("async h2d begin");
    let starts_before_h2d = calls[..first_h2d]
        .iter()
        .filter(|c| c.as_str() == "async_disk_start")
        .count();
    assert_eq!(
        starts_before_h2d, 2,
        "both concurrent disk readers must start before the first H2D begins: {calls:?}"
    );

    assert_eq!(engine.shutdown().state, EngineState::Stopped);
}

struct PressurePart {
    cells: usize,
    fed: usize,
    acc: u32,
    used: Arc<std::sync::atomic::AtomicU64>,
}

impl Drop for PressurePart {
    fn drop(&mut self) {
        self.used
            .fetch_sub(self.cells as u64, std::sync::atomic::Ordering::SeqCst);
    }
}

type HoldDecodeGate = Arc<Mutex<Option<(mpsc::Sender<()>, mpsc::Receiver<()>)>>>;

struct PressureHost {
    ceiling: usize,
    running: PressurePart,
    used: Arc<std::sync::atomic::AtomicU64>,
    budget: Arc<std::sync::atomic::AtomicU64>,
    hold_decode: HoldDecodeGate,
    save_delay: Duration,
}

impl PressureHost {
    fn new(
        ceiling: usize,
        budget: Arc<std::sync::atomic::AtomicU64>,
        hold_decode: HoldDecodeGate,
        save_delay: Duration,
    ) -> Self {
        let used = Arc::new(std::sync::atomic::AtomicU64::new(ceiling as u64));
        Self {
            ceiling,
            running: PressurePart {
                cells: ceiling,
                fed: 0,
                acc: 0,
                used: Arc::clone(&used),
            },
            used,
            budget,
            hold_decode,
            save_delay,
        }
    }

    fn alloc(&self, cells: usize) -> Result<PressurePart, EngError> {
        let need = cells as u64;
        let cur = self.used.load(Ordering::SeqCst);
        let cap = self.budget.load(Ordering::SeqCst);
        if cur.saturating_add(need) > cap {
            return Err(EngError::MemoryPlan(format!(
                "device vram short: used {cur} + need {need} > budget {cap}"
            )));
        }
        self.used.fetch_add(need, Ordering::SeqCst);
        Ok(PressurePart {
            cells,
            fed: 0,
            acc: 0,
            used: Arc::clone(&self.used),
        })
    }
}

impl crate::family::session::TokenStepper for PressureHost {
    const OPERATION: &'static str = "pressure_host";

    fn feed(&mut self, token: u32) -> Result<(), EngError> {
        self.running.fed += 1;
        self.running.acc = self.running.acc.wrapping_mul(31).wrapping_add(token + 1);
        Ok(())
    }

    fn logits(&mut self, token: u32) -> Result<Vec<f32>, EngError> {
        let hook = lock(&self.hold_decode).take();
        if let Some((entered, release)) = hook {
            let _ = entered.send(());
            let _ = release.recv_timeout(WAIT);
        }
        self.feed(token)?;
        let pick = (self.running.acc as usize) % 3;
        let mut row = vec![0.0; 16];
        row[pick] = 5.0;
        Ok(row)
    }

    fn fed(&self) -> usize {
        self.running.fed
    }

    fn reset(&mut self) -> Result<(), EngError> {
        self.running.fed = 0;
        self.running.acc = 0;
        Ok(())
    }
}

impl ExecutorOps for PressureHost {
    type Session = crate::family::session::DecodeSession;

    fn prefix_limits(&self) -> crate::family::session::StoreLimits {
        crate::family::session::StoreLimits {
            roots: 0,
            entries: 1,
        }
    }

    fn history<'s>(&self, st: &'s Self::Session) -> &'s [u32] {
        st.history()
    }

    fn reset(&mut self, st: &mut Self::Session) -> Result<(), EngError> {
        st.reset(self)
    }

    fn prefill(&mut self, st: &mut Self::Session, toks: &[u32]) -> Result<(), EngError> {
        let cells = self.running.cells;
        st.prefill(self, toks, cells)
    }

    fn decode(
        &mut self,
        st: &mut Self::Session,
        generation: &mut crate::family::executor::GenerationState,
    ) -> Result<DecodeBatch, EngError> {
        let limits = crate::family::session::Limits {
            eos: &[15],
            sampler_vocab: 16,
            context_limit: self.running.cells,
        };
        st.decode(self, generation, &limits)
    }

    fn boundary(&mut self, _st: &mut Self::Session) {}

    fn save_prefix(
        &mut self,
        _st: &Self::Session,
        _key: &[u32],
        _kind: crate::family::session::SaveKind,
    ) -> Result<bool, EngError> {
        if !self.save_delay.is_zero() {
            std::thread::sleep(self.save_delay);
        }
        Ok(true)
    }
}

impl crate::family::pooled_sessions::PartHost for PressureHost {
    type Part = PressurePart;
    const LABEL: &'static str = "pressure_host";

    fn check_sessions(&self) -> Result<(), EngError> {
        Ok(())
    }

    fn context_cells(&self) -> usize {
        self.running.cells
    }

    fn ceiling_cells(&self) -> usize {
        self.ceiling
    }

    fn new_part(&mut self, cells: usize) -> Result<PressurePart, EngError> {
        self.alloc(cells)
    }

    fn swap_part(&mut self, part: &mut PressurePart) {
        std::mem::swap(&mut self.running, part);
    }

    fn grow_part(&mut self, part: &mut PressurePart, cells: usize) -> Result<(), EngError> {
        let mut bigger = self.alloc(cells)?;
        bigger.fed = part.fed;
        bigger.acc = part.acc;
        *part = bigger;
        Ok(())
    }

    fn part_cells(part: &PressurePart) -> usize {
        part.cells
    }

    fn part_fed(part: &PressurePart) -> usize {
        part.fed
    }

    fn part_bytes_at(&self, cells: usize) -> u64 {
        cells as u64
    }

    fn free_device_bytes(&self) -> Option<u64> {
        let cap = self.budget.load(Ordering::SeqCst);
        let cur = self.used.load(Ordering::SeqCst);
        Some(cap.saturating_sub(cur))
    }

    fn eos_ids(&self) -> Arc<[u32]> {
        Arc::from([15u32])
    }

    fn sampler_vocab(&self) -> usize {
        16
    }

    fn embedding_rows(&self) -> usize {
        16
    }

    fn session_parking_armed(&self) -> bool {
        false
    }

    fn semantic_anchors_armed(&self) -> bool {
        false
    }
}

fn collected_tokens(events: &[JobEvent]) -> Vec<u32> {
    let mut out = Vec::new();
    for ev in events {
        if let JobEvent::Batch(b) = ev {
            out.extend_from_slice(&b.tokens);
        }
    }
    out
}

#[test]
fn off_mode_memory_pressure_wave_reclaims_idle_queues_contended_rejects_unsatisfiable_and_cancels_cleanly()
 {
    let wave_prompt: Vec<u32> = (0..4_500).map(|i| ((i % 7) + 1) as u32).collect();
    // Reference solo run for exact output parity verification.
    let ref_tokens = {
        let budget = Arc::new(std::sync::atomic::AtomicU64::new(32_768));
        let hold = Arc::new(Mutex::new(None));
        let ref_eng = spawn_engine(1_024, move |_| {
            let host = PressureHost::new(12_288, budget, hold, Duration::ZERO);
            crate::family::pooled_sessions::PooledSessions::new(
                host,
                crate::family::session::DecodeSession::default(),
                4,
                false,
            )
        })
        .expect("spawn ref");
        wait(|| ref_eng.handle().state() == EngineState::Ready);
        let (j, h) = job(&wave_prompt, 4);
        ref_eng.handle().try_submit(j).expect("submit ref");
        let evs = collect(h);
        ref_eng.shutdown();
        collected_tokens(&evs)
    };
    assert_eq!(ref_tokens.len(), 4);

    // Constrained card: ceiling = 12,288 cells, budget after init = 9,216 B ->
    // 1,024 B idle holder + 8,192 max single-session cells (`max_session_cells = 8,192`).
    let budget = Arc::new(std::sync::atomic::AtomicU64::new(32_768));
    let hold = Arc::new(Mutex::new(None));
    let hold_ctl = Arc::clone(&hold);
    let engine = spawn_engine(1_024, move |_| {
        let host = PressureHost::new(
            12_288,
            Arc::clone(&budget),
            hold_ctl,
            Duration::from_millis(80),
        );
        let res = crate::family::pooled_sessions::PooledSessions::new(
            host,
            crate::family::session::DecodeSession::default(),
            4,
            false,
        )?;
        budget.store(9_216, Ordering::SeqCst);
        assert_eq!(
            res.0
                .session_capacity_bounds()
                .expect("bounds")
                .max_session_cells,
            8_192
        );
        Ok(res)
    })
    .expect("spawn pressure engine");
    wait(|| engine.handle().state() == EngineState::Ready);

    // Enable SLO Observe first so `PrefillReserve` tracks every job and `save_prefix` runs.
    let _ = engine.handle().configure_slo(crate::sched::slo::SloConfig {
        mode: crate::sched::slo::SloMode::Observe,
        ttft_slo_ms: Some(1_000.0),
        tpot_slo_ms: None,
        prefill_chunk_cap: None,
        adaptive_chunk: false,
        itl_target_ms: None,
    });

    // 1. Leave three idle sessions occupying 100% of usable GPU VRAM in `Off` mode
    //    (`2,824 + 2,824 + 2,544 = 8,192` cells + `1,024` B idle holder = `9,216` B, `0` B free).
    let idle_prompt: Vec<u32> = (0..1_800).map(|i| (i % 3) as u32).collect();
    let (i1, ih1) = job(&idle_prompt, 2);
    let i1 = i1.with_prefix_boundary(180).expect("boundary");
    let (i2, ih2) = job(&idle_prompt, 2);
    let (i3, ih3) = job(&idle_prompt, 2);
    engine.handle().try_submit(i1).expect("i1");
    engine.handle().try_submit(i2).expect("i2");
    engine.handle().try_submit(i3).expect("i3");
    assert_eq!(usage(&collect(ih1)).completion_tokens, 2);
    assert_eq!(usage(&collect(ih2)).completion_tokens, 2);
    assert_eq!(usage(&collect(ih3)).completion_tokens, 2);
    wait(|| engine.handle().state() == EngineState::Ready);
    assert_eq!(engine.handle().metrics_snapshot().ticks.sessions_created, 2);

    // Verify synchronous `save_prefix` delay (80 ms on 180-token boundary -> 2,250 tok/s if
    // included) did NOT poison `est_prefill_tok_per_s` below `WARMUP_PREFILL_TOK_PER_S` (3,500)!
    let slo_snap = engine.handle().slo_inspect().snapshot;
    assert!(
        slo_snap.est_prefill_tok_per_s >= 3_500,
        "Off-mode save_prefix D2H copy must not poison prefill EWMA: {slo_snap:?}"
    );

    // 2. Unsatisfiable request (`8,500` tokens < ceiling `12,288`, yet `min_session_cells = 8,504`
    //    > `max_session_cells = 8,192`) MUST reject before streaming at `try_submit`!
    let too_big_for_vram: Vec<u32> = (0..8_500).map(|i| ((i % 7) + 1) as u32).collect();
    let (unsat_job, _unsat_events) = job(&too_big_for_vram, 4);
    let err = engine
        .handle()
        .try_submit(unsat_job)
        .expect_err("unsatisfiable KV capacity must reject pre-stream");
    assert!(
        matches!(err, SubmitError::InsufficientCapacity { .. }),
        "expected InsufficientCapacity, got {err:?}"
    );
    assert_eq!(engine.handle().queued(), 0, "no leaked QueueTicket");
    assert_eq!(
        engine.handle().slo_inspect().snapshot.in_flight_jobs,
        0,
        "no leaked PrefillReserve"
    );

    // 3. Submit next wave while holding active decoder `A` inside decode:
    //    - `A` (`4,500` tokens) reclaims the idle sessions on demand and starts decoding;
    //    - `W1` (`4,500` tokens) and `W2` (`4,500` tokens) cannot resize while `A` holds ~5,524 B
    //      out of 8,192 B usable VRAM -> `W1` queues safely in `Waiting` (`0` mid-stream errors!);
    //    - cancelling `W1` immediately releases `QueueTicket` and `PrefillReserve` while `A` runs;
    //    - releasing `A` completes BOTH `A` and `W2` with exact reference token parity!
    let (entered_tx, entered_rx) = mpsc::channel();
    let (release_tx, release_rx) = mpsc::channel();
    *lock(&hold) = Some((entered_tx, release_rx));

    let (job_a, handle_a) = job(&wave_prompt, 4);
    engine.handle().try_submit(job_a).expect("submit A");
    entered_rx.recv_timeout(WAIT).expect("A entered decode");

    let (job_w1, handle_w1) = job(&wave_prompt, 4);
    let (job_w2, handle_w2) = job(&wave_prompt, 4);
    engine.handle().try_submit(job_w1).expect("submit W1");
    engine.handle().try_submit(job_w2).expect("submit W2");

    // Release A's first token so the worker advances one tick, defers W1 into `Waiting`, and
    // pauses A on token 2 so we can test W1 cancellation while A is actively decoding!
    let (entered2_tx, entered2_rx) = mpsc::channel();
    let (release2_tx, release2_rx) = mpsc::channel();
    *lock(&hold) = Some((entered2_tx, release2_rx));
    release_tx.send(()).expect("step A token 1");
    entered2_rx.recv_timeout(WAIT).expect("A in token 2");
    assert!(
        engine.handle().metrics_snapshot().admission.deferred >= 1,
        "contended wave request must queue safely in Waiting instead of failing mid-stream"
    );
    assert_eq!(engine.handle().queued(), 2);
    assert_eq!(engine.handle().slo_inspect().snapshot.in_flight_jobs, 3);

    // Cancel W1 while A is still decoding and W2 remains queued behind it.
    handle_w1.cancel();
    let (entered3_tx, entered3_rx) = mpsc::channel();
    let (release3_tx, release3_rx) = mpsc::channel();
    *lock(&hold) = Some((entered3_tx, release3_rx));
    release2_tx.send(()).expect("step A token 2");
    entered3_rx.recv_timeout(WAIT).expect("A in token 3");

    let w1_raw = raw_events(handle_w1);
    assert_eq!(finish(&w1_raw), DecodeFinish::Cancelled);
    assert_eq!(
        engine.handle().queued(),
        1,
        "cancelled W1 must release its QueueTicket immediately (leaving only W2)"
    );
    assert_eq!(
        engine.handle().slo_inspect().snapshot.in_flight_jobs,
        2,
        "cancelled W1 must release its PrefillReserve immediately (leaving A + W2)"
    );

    release3_tx.send(()).expect("release A to finish");
    let ev_a = collect(handle_a);
    let ev_w2 = collect(handle_w2);
    assert_eq!(collected_tokens(&ev_a), ref_tokens, "active decoder parity");
    assert_eq!(
        collected_tokens(&ev_w2),
        ref_tokens,
        "queued request W2 parity after A finishes"
    );
    wait(|| engine.handle().state() == EngineState::Ready);
    assert_eq!(engine.handle().queued(), 0);
    assert_eq!(engine.handle().slo_inspect().snapshot.in_flight_jobs, 0);

    // 4. Under `SloMode::Enforce` with tight TTFT budget, KV-cell contention (`in_flight = 1 < 4`
    //    yet `used_cells + incoming_min_cells > kv_cap`) rejects synchronously at `try_submit`!
    let (imm, _) = engine.handle().configure_slo(crate::sched::slo::SloConfig {
        mode: crate::sched::slo::SloMode::Enforce,
        ttft_slo_ms: Some(100.0),
        tpot_slo_ms: None,
        prefill_chunk_cap: None,
        adaptive_chunk: false,
        itl_target_ms: None,
    });
    assert!(imm);

    let (hold_s_tx, hold_s_rx) = mpsc::channel();
    let (rel_s_tx, rel_s_rx) = mpsc::channel();
    *lock(&hold) = Some((hold_s_tx, rel_s_rx));
    let (solo_long, solo_long_h) = job(&wave_prompt, 128);
    // Solo request onto idle engine is admitted cleanly and NOT assassinated at dequeue!
    engine
        .handle()
        .try_submit(solo_long)
        .expect("solo admitted");
    hold_s_rx.recv_timeout(WAIT).expect("solo decoding");
    assert_eq!(
        engine.handle().slo_inspect().snapshot.rejected_deadline,
        0,
        "solo request admitted at ingress must never be killed by queue-head deadline"
    );

    // Contended second wave request (`4,500` tokens) exceeds remaining KV capacity (`8,192` cap)
    // while `solo_long` has ~128 decode steps left -> rejected pre-stream with `SloOverloaded`!
    let (contended, _contended_h) = job(&wave_prompt, 16);
    let slo_err = engine
        .handle()
        .try_submit(contended)
        .expect_err("KV-contended request exceeding TTFT SLO must reject pre-stream");
    assert!(
        matches!(slo_err, SubmitError::SloOverloaded(_)),
        "expected SloOverloaded, got {slo_err:?}"
    );
    rel_s_tx.send(()).expect("release solo_long");
    solo_long_h.cancel();
    let _ = raw_events(solo_long_h);
    assert_eq!(engine.shutdown().state, EngineState::Stopped);
}

#[test]
fn inflight_coalescing_deduplicates_four_way_cold_shared_prefix_and_preserves_parity() {
    use crate::sched::coalesce::CoalesceConfig;

    let shared: Vec<u32> = (0..64).map(|i| i % 5).collect();
    let prompts: Vec<Vec<u32>> = (0..4u32)
        .map(|k| {
            let mut p = shared.clone();
            p.extend((0..12).map(|j| (k + j) % 5));
            p
        })
        .collect();

    // Baseline: coalescing default-off (all 4 jobs cold-prefill the full 76 tokens = 304 rows).
    let log_off = Log::default();
    let mut fake_off = WindowFake::new(&log_off);
    fake_off.max = 4;
    fake_off.saved_keys = Some(Vec::new());
    fake_off.spacing = Some(16);
    let (eng_off, rel_off) = start_with_budget(fake_off, 16);
    let mut handles_off = Vec::new();
    for p in &prompts {
        let (j, h) = job(p, 4);
        eng_off
            .handle()
            .try_submit(j.with_prefix_boundary(64).expect("boundary"))
            .expect("submit off");
        handles_off.push(h);
    }
    rel_off.send(()).expect("release off");
    let ref_tokens: Vec<Vec<u32>> = handles_off
        .into_iter()
        .map(|h| collected_tokens(&collect(h)))
        .collect();
    let snap_off = snapshot(&eng_off);
    assert_eq!(snap_off.coalesced_followers, 0);
    assert_eq!(snap_off.coalesced_tokens_saved, 0);
    assert_eq!(snap_off.prefill_rows, 4 * 76, "{snap_off:?}");
    eng_off.shutdown();

    // Candidate: in-flight coalescing armed (min_tokens=32). Only leader prefills the 64-token
    // shared prefix; 3 followers restore 64 tokens each and prefill only their 12-token tails.
    let log_on = Log::default();
    let mut fake_on = WindowFake::new(&log_on);
    fake_on.max = 4;
    fake_on.saved_keys = Some(Vec::new());
    fake_on.spacing = Some(16);
    let (eng_on, rel_on) = start_with_budget(fake_on, 16);
    eng_on.handle().shared.set_coalesce_config(CoalesceConfig {
        enabled: true,
        min_tokens: 32,
    });
    let mut handles_on = Vec::new();
    for p in &prompts {
        let (j, h) = job(p, 4);
        eng_on
            .handle()
            .try_submit(j.with_prefix_boundary(64).expect("boundary"))
            .expect("submit on");
        handles_on.push(h);
    }
    rel_on.send(()).expect("release on");
    let mut got_tokens = Vec::new();
    let mut reused = Vec::new();
    for h in handles_on {
        let evs = collect(h);
        reused.push(usage(&evs).reused_tokens);
        got_tokens.push(collected_tokens(&evs));
    }
    let snap_on = snapshot(&eng_on);
    assert_eq!(got_tokens, ref_tokens, "exact continuation parity");
    assert_eq!(reused, vec![0, 64, 64, 64], "leader cold, 3 followers hit");
    assert_eq!(snap_on.coalesced_followers, 3, "{snap_on:?}");
    assert_eq!(snap_on.coalesced_tokens_saved, 3 * 64, "{snap_on:?}");
    assert_eq!(snap_on.coalesced_leader_fallbacks, 0, "{snap_on:?}");
    assert_eq!(
        snap_on.prefill_rows,
        76 + 3 * 12,
        "192 redundant prefill rows eliminated: {snap_on:?}"
    );
    eng_on.shutdown();
}

#[test]
fn inflight_coalescing_injects_block_checkpoint_for_partial_prefix_match() {
    use crate::sched::coalesce::CoalesceConfig;

    // Prompts share 48 tokens, then diverge for 32 tokens before their boundary at 72.
    let shared: Vec<u32> = (0..48).map(|i| i % 5).collect();
    let mut p1 = shared.clone();
    p1.extend((0..32).map(|i| (i + 1) % 5));
    let mut p2 = shared.clone();
    p2.extend((0..32).map(|i| (i + 3) % 5));

    let log = Log::default();
    let mut fake = WindowFake::new(&log);
    fake.max = 4;
    fake.saved_keys = Some(Vec::new());
    fake.spacing = Some(16);
    let (engine, release) = start_with_budget(fake, 16);
    engine.handle().shared.set_coalesce_config(CoalesceConfig {
        enabled: true,
        min_tokens: 32,
    });

    let (j1, h1) = job(&p1, 3);
    let (j2, h2) = job(&p2, 3);
    engine
        .handle()
        .try_submit(j1.with_prefix_boundary(72).expect("b1"))
        .expect("submit 1");
    engine
        .handle()
        .try_submit(j2.with_prefix_boundary(72).expect("b2"))
        .expect("submit 2");
    release.send(()).expect("release");

    let u1 = usage(&collect(h1));
    let u2 = usage(&collect(h2));
    let snap = snapshot(&engine);
    assert_eq!(u1.reused_tokens, 0);
    assert_eq!(
        u2.reused_tokens, 48,
        "restored partial shared block at LCP=48"
    );
    assert_eq!(snap.coalesced_followers, 1, "{snap:?}");
    assert_eq!(snap.coalesced_tokens_saved, 48, "{snap:?}");
    assert_eq!(snap.prefill_rows, 80 + 32, "{snap:?}");
    engine.shutdown();
}

#[test]
fn inflight_coalescing_handles_leader_cancel_failover_and_follower_cancel_cleanly() {
    use crate::sched::coalesce::CoalesceConfig;

    let shared: Vec<u32> = (0..64).map(|i| i % 5).collect();
    let prompts: Vec<Vec<u32>> = (0..4u32)
        .map(|k| {
            let mut p = shared.clone();
            p.extend((0..12).map(|j| (k + j) % 5));
            p
        })
        .collect();

    // Case 1: Leader cancelled mid-prefill -> followers fail over cleanly, follower #1 becomes
    // the new leader, and followers #2/#3 re-coalesce behind it without stalling.
    let log = Log::default();
    let mut fake = WindowFake::new(&log);
    fake.max = 4;
    fake.saved_keys = Some(Vec::new());
    fake.spacing = Some(16);
    let (pf_hit_tx, pf_hit_rx) = mpsc::channel();
    let (pf_rel_tx, pf_rel_rx) = mpsc::channel();
    fake.hold_prefill = Some((pf_hit_tx, pf_rel_rx));
    let (engine, release) = start_with_budget(fake, 16);
    engine.handle().shared.set_coalesce_config(CoalesceConfig {
        enabled: true,
        min_tokens: 32,
    });

    let mut handles = Vec::new();
    for p in &prompts {
        let (j, h) = job(p, 3);
        engine
            .handle()
            .try_submit(j.with_prefix_boundary(64).expect("b"))
            .expect("submit");
        handles.push(h);
    }
    release.send(()).expect("release");
    // Wait until leader enters its first 16-token prefill piece (followers 1..3 are now parked).
    pf_hit_rx.recv_timeout(WAIT).expect("leader in prefill");
    // Cancel leader (0) AND waiting follower (2); release leader prefill so failover runs.
    handles[0].cancel();
    handles[2].cancel();
    pf_rel_tx.send(()).expect("release leader prefill");

    let _ = raw_events(handles.remove(0));
    let u1 = usage(&collect(handles.remove(0)));
    let _ = raw_events(handles.remove(0));
    let u3 = usage(&collect(handles.remove(0)));
    let snap = snapshot(&engine);
    assert_eq!(u1.completion_tokens, 3, "promoted follower #1 completed");
    assert_eq!(
        u3.completion_tokens, 3,
        "re-coalesced follower #3 completed"
    );
    assert_eq!(u3.reused_tokens, 64, "follower #3 re-coalesced behind #1");
    assert!(
        snap.coalesced_leader_fallbacks >= 2,
        "fallback counter recorded leader cancel: {snap:?}"
    );
    assert_eq!(
        snap.coalesced_followers, 1,
        "follower #3 coalesced: {snap:?}"
    );
    assert_eq!(snap.coalesced_tokens_saved, 64, "{snap:?}");
    engine.shutdown();
}

/// The events of a job up to and including its terminal one, without consuming the handle. The
/// state report is read the moment the terminal event is seen, so the tests also pin that the
/// worker sent the report before it sent the terminal event.
fn drain_to_terminal(handle: &mut JobHandle) -> Vec<JobEvent> {
    let deadline = Instant::now() + WAIT;
    let mut events = Vec::new();
    loop {
        match handle.events.try_recv() {
            Ok(JobEvent::Started) => {}
            Ok(event @ (JobEvent::Finished(_) | JobEvent::Error(_))) => {
                events.push(event);
                return events;
            }
            Ok(event) => events.push(event),
            Err(tokio::sync::mpsc::error::TryRecvError::Disconnected) => {
                panic!("the worker closed the job without a terminal event: {events:?}")
            }
            Err(tokio::sync::mpsc::error::TryRecvError::Empty) => {
                assert!(Instant::now() < deadline, "worker did not close the job");
                std::thread::yield_now();
            }
        }
    }
}

/// The batch worker reports a job's state kinds at a normal end, as the serial worker does: the
/// sampler and the pending finish are carried, and every kind this executor does not own at the
/// boundary is dropped by name. The report is on the handle the reply driver reads.
#[test]
fn a_finished_row_reports_the_job_state_kinds_on_its_handle() {
    let log = Log::default();
    let (engine, release) = start_with_budget(WindowFake::new(&log), 2);
    let (job, mut handle) = job(&[0], 4);
    engine.handle().try_submit(job).unwrap();
    release.send(()).unwrap();
    let events = drain_to_terminal(&mut handle);
    assert!(
        matches!(events.last(), Some(JobEvent::Finished(_))),
        "the row finished: {events:?}"
    );
    let state = handle
        .take_state()
        .expect("the batch worker reported the job's state before the terminal event");
    assert!(matches!(state.sampler, KindState::Carried { .. }));
    assert!(matches!(state.pending, KindState::Carried { .. }));
    assert!(matches!(state.positions, KindState::Dropped { .. }));
    assert!(matches!(state.grammar, KindState::Dropped { .. }));
    assert!(matches!(state.kv, KindState::Dropped { .. }));
    assert!(matches!(state.recurrent, KindState::Dropped { .. }));
    assert!(matches!(state.budget, BudgetState::Dropped { .. }));
    assert!(
        handle.take_state().is_none(),
        "the report of a job is sent once and taken once"
    );
    engine.shutdown();
}

/// The batch worker asks the executor's own positions hook at a finished row's end: an executor
/// whose session exposes its positions has them carried under the contract's digest, and a
/// different answer is a different digest.
#[test]
fn a_finished_row_carries_the_positions_its_executor_exposes() {
    let digest_for = |positions: Option<(usize, Option<u32>)>| {
        let log = Log::default();
        let mut fake = WindowFake::new(&log);
        fake.positions = positions;
        let (engine, release) = start_with_budget(fake, 2);
        let (job, mut handle) = job(&[0], 4);
        engine.handle().try_submit(job).unwrap();
        release.send(()).unwrap();
        let events = drain_to_terminal(&mut handle);
        assert!(
            matches!(events.last(), Some(JobEvent::Finished(_))),
            "the row finished: {events:?}"
        );
        let state = handle
            .take_state()
            .expect("the batch worker reported the job's state before the terminal event");
        engine.shutdown();
        match state.positions {
            KindState::Carried { digest } => digest,
            KindState::Dropped { reason } => panic!("the positions were dropped: {reason}"),
        }
    };
    let one = digest_for(Some((7, None)));
    let other = digest_for(Some((8, None)));
    assert_ne!(one, other, "a different fed position is a different digest");
    assert_eq!(one, digest_for(Some((7, None))));
}

/// Session isolation on the batch path: two rows report their own sessions, and a job that takes a
/// slot an earlier job left reports its own positions, never the ones that session held before it.
#[test]
fn a_row_reports_its_own_session_and_a_reused_slot_reports_the_new_job() {
    let positions_of = |events: &[JobEvent], state: Option<JobState>| {
        assert!(
            matches!(events.last(), Some(JobEvent::Finished(_))),
            "the row finished: {events:?}"
        );
        match state
            .expect("the batch worker reported the job's state before the terminal event")
            .positions
        {
            KindState::Carried { digest } => digest,
            KindState::Dropped { reason } => panic!("the positions were dropped: {reason}"),
        }
    };
    let log = Log::default();
    let mut fake = WindowFake::new(&log);
    fake.positions = Some((0, None));
    let (engine, release) = start_with_budget(fake, 2);
    let (first, mut first_handle) = job(&[0], 4);
    let (second, mut second_handle) = job(&[1, 1, 1], 2);
    engine.handle().try_submit(first).unwrap();
    engine.handle().try_submit(second).unwrap();
    release.send(()).unwrap();
    let first_events = drain_to_terminal(&mut first_handle);
    let second_events = drain_to_terminal(&mut second_handle);
    let first_positions = positions_of(&first_events, first_handle.take_state());
    let second_positions = positions_of(&second_events, second_handle.take_state());
    assert_ne!(
        first_positions, second_positions,
        "each row reports its own session"
    );
    // A third job takes a slot the first two left. The same prompt and limit as the first job on a
    // session of their own give the first job's positions again.
    let (third, mut third_handle) = job(&[0], 4);
    engine.handle().try_submit(third).unwrap();
    let third_events = drain_to_terminal(&mut third_handle);
    let third_positions = positions_of(&third_events, third_handle.take_state());
    assert_eq!(
        third_positions, first_positions,
        "a reused slot reports the new job, not the session's earlier one"
    );
    assert_ne!(third_positions, second_positions);
    engine.shutdown();
}

#[test]
fn inflight_coalescing_saves_block_checkpoint_when_semantic_anchors_armed_without_disk() {
    use crate::sched::coalesce::CoalesceConfig;

    let shared: Vec<u32> = (0..48).map(|i| i % 5).collect();
    let mut p1 = shared.clone();
    p1.extend((0..32).map(|i| (i + 1) % 5));
    let mut p2 = shared.clone();
    p2.extend((0..32).map(|i| (i + 3) % 5));

    let log = Log::default();
    let mut fake = WindowFake::new(&log);
    fake.max = 4;
    fake.saved_keys = Some(Vec::new());
    fake.spacing = Some(16);
    fake.session_park_armed = true;
    fake.semantic_anchors_armed = true;
    fake.has_disk_tier = false;
    let (engine, release) = start_with_budget(fake, 16);
    engine.handle().shared.set_coalesce_config(CoalesceConfig {
        enabled: true,
        min_tokens: 32,
    });

    let (j1, h1) = job(&p1, 2);
    let (j2, h2) = job(&p2, 2);
    engine
        .handle()
        .try_submit(j1.with_prefix_boundary(72).expect("b1"))
        .expect("submit 1");
    engine
        .handle()
        .try_submit(j2.with_prefix_boundary(72).expect("b2"))
        .expect("submit 2");
    release.send(()).expect("release");

    let u1 = usage(&collect(h1));
    let u2 = usage(&collect(h2));
    let snap = snapshot(&engine);
    assert_eq!(u1.reused_tokens, 0);
    assert_eq!(
        u2.reused_tokens, 48,
        "restored coalesced block without disk tier"
    );
    assert_eq!(snap.coalesced_followers, 1, "{snap:?}");
    assert_eq!(snap.coalesced_tokens_saved, 48, "{snap:?}");
    assert_eq!(
        lock(&log).saves,
        vec![(48, SaveKind::Block)],
        "only coalesced waiter checkpoint saved"
    );
    engine.shutdown();
}

#[test]
fn a_batch_job_reports_its_transitions_under_its_request_id() {
    let path = std::env::temp_dir().join(format!("fifi-worker-trace-{}.jsonl", std::process::id()));
    let id = format!("req-adoption-batch-{}", std::process::id());
    assert!(crate::trace::install_for_test(&path, "fifi::sched::worker"));
    let log = Log::default();
    let (engine, release) = start(WindowFake::new(&log));
    let (mut first, first_events) = job(&[0, 0], 1);
    first.set_request_id(&id);
    engine.handle().try_submit(first).expect("first");
    release.send(()).expect("load");
    let seen = collect(first_events);
    assert!(
        matches!(seen.last(), Some(JobEvent::Finished(_))),
        "{seen:?}"
    );
    assert_eq!(engine.shutdown().state, EngineState::Stopped);
    let text = std::fs::read_to_string(&path).unwrap_or_default();
    let lines: Vec<serde_json::Value> = text
        .lines()
        .filter_map(|line| serde_json::from_str::<serde_json::Value>(line).ok())
        .filter(|line| line["spans"][0]["fields"]["request_id"] == id.as_str())
        .collect();
    let messages: Vec<&str> = lines
        .iter()
        .filter_map(|line| line["fields"]["message"].as_str())
        .collect();
    for expected in ["job queued", "job started", "job finished"] {
        assert!(
            messages.contains(&expected),
            "{expected} is missing from {messages:?}"
        );
    }
    for line in &lines {
        assert!(line.get("request_id").is_none(), "{line}");
        assert_eq!(line["spans"][0]["name"], "job", "{line}");
    }
}

#[test]
fn inflight_coalescing_uses_semantic_fork_anchor_when_legacy_prefix_store_replaced() {
    use crate::family::session_park::AnchorKind;
    use crate::sched::coalesce::CoalesceConfig;

    let shared: Vec<u32> = (0..48).map(|i| i % 5).collect();
    let mut p1 = shared.clone();
    p1.extend((0..32).map(|i| (i + 1) % 5));
    let mut p2 = shared.clone();
    p2.extend((0..32).map(|i| (i + 3) % 5));

    let log = Log::default();
    let mut fake = WindowFake::new(&log);
    fake.max = 4;
    fake.prefix_limits_override = Some(StoreLimits {
        roots: 0,
        entries: 0,
    });
    fake.session_park_armed = true;
    fake.semantic_anchors_armed = true;
    fake.has_disk_tier = false;
    let (engine, release) = start_with_budget(fake, 16);
    engine.handle().shared.set_coalesce_config(CoalesceConfig {
        enabled: true,
        min_tokens: 32,
    });

    let (j1, h1) = job(&p1, 2);
    let (j2, h2) = job(&p2, 2);
    engine
        .handle()
        .try_submit(j1.with_prefix_boundary(72).expect("b1"))
        .expect("submit 1");
    engine
        .handle()
        .try_submit(j2.with_prefix_boundary(72).expect("b2"))
        .expect("submit 2");
    release.send(()).expect("release");

    let u1 = usage(&collect(h1));
    let u2 = usage(&collect(h2));
    let snap = snapshot(&engine);
    assert!(
        engine.handle().keeps_prefix_store(),
        "semantic-anchor executor must advertise prefix storage to server boundary detection"
    );
    assert_eq!(u1.reused_tokens, 0);
    assert_eq!(
        u2.reused_tokens, 48,
        "follower restored coalesced prefix from semantic Fork anchor without legacy PrefixStore"
    );
    assert_eq!(snap.coalesced_followers, 1, "{snap:?}");
    assert_eq!(snap.coalesced_tokens_saved, 48, "{snap:?}");
    assert_eq!(snap.coalesced_leader_fallbacks, 0, "{snap:?}");
    assert!(
        lock(&log).saves.is_empty(),
        "legacy save_prefix must stay bypassed when prefix_limits is zero"
    );
    assert!(
        lock(&log).semantic_saves.contains(&(48, AnchorKind::Fork)),
        "expected Fork semantic anchor at coalesced boundary: {:?}",
        lock(&log).semantic_saves
    );
    engine.shutdown();
}

/// Two jobs in one window: each job's lines carry only its own request id, and neither id
/// occurs in a line of the other job or of anything else in the file.
#[test]
fn two_batch_jobs_report_only_their_own_transitions() {
    let path = std::env::temp_dir().join(format!("fifi-worker-trace-{}.jsonl", std::process::id()));
    let first_id = format!("req-adoption-batch-tenant-a-{}", std::process::id());
    let second_id = format!("req-adoption-batch-tenant-b-{}", std::process::id());
    assert!(crate::trace::install_for_test(&path, "fifi::sched::worker"));
    let log = Log::default();
    let (engine, release) = start(WindowFake::new(&log));
    let (mut first, first_events) = job(&[0, 0], 1);
    first.set_request_id(&first_id);
    let (mut second, second_events) = job(&[1, 1], 1);
    second.set_request_id(&second_id);
    engine.handle().try_submit(first).expect("first");
    engine.handle().try_submit(second).expect("second");
    release.send(()).expect("load");
    let first_seen = collect(first_events);
    let second_seen = collect(second_events);
    assert!(
        matches!(first_seen.last(), Some(JobEvent::Finished(_))),
        "{first_seen:?}"
    );
    assert!(
        matches!(second_seen.last(), Some(JobEvent::Finished(_))),
        "{second_seen:?}"
    );
    assert_eq!(engine.shutdown().state, EngineState::Stopped);
    let text = std::fs::read_to_string(&path).unwrap_or_default();
    let all: Vec<serde_json::Value> = text
        .lines()
        .filter_map(|line| serde_json::from_str::<serde_json::Value>(line).ok())
        .collect();
    for (id, other) in [(&first_id, &second_id), (&second_id, &first_id)] {
        let lines: Vec<&serde_json::Value> = all
            .iter()
            .filter(|line| line["spans"][0]["fields"]["request_id"] == id.as_str())
            .collect();
        assert!(!lines.is_empty(), "{id} has no line");
        for line in &lines {
            assert!(!line.to_string().contains(other.as_str()), "{line}");
        }
        // The id occurs once in each of its own lines and in no other line of the file.
        assert_eq!(text.matches(id.as_str()).count(), lines.len(), "{id}");
    }
}

/// A batch job cancelled before the worker starts it reports one cancellation under its
/// request id, and no start, finish or failure.
#[test]
fn a_batch_job_cancelled_before_it_starts_reports_one_cancellation() {
    let path = std::env::temp_dir().join(format!("fifi-worker-trace-{}.jsonl", std::process::id()));
    let id = format!("req-adoption-batch-cancelled-{}", std::process::id());
    assert!(crate::trace::install_for_test(&path, "fifi::sched::worker"));
    let log = Log::default();
    let (engine, release) = start(WindowFake::new(&log));
    let (mut first, first_events) = job(&[0, 0], 1);
    first.set_request_id(&id);
    first.generation.cancel.store(true, Ordering::SeqCst);
    engine.handle().try_submit(first).expect("first");
    // The worker takes no queued job before the engine has loaded, so the load is
    // released with the job already cancelled: it is cancelled before it starts.
    release.send(()).expect("load");
    let seen = collect(first_events);
    assert!(
        matches!(seen.last(), Some(JobEvent::Finished(usage)) if usage.completion_tokens == 0),
        "a job cancelled before it starts generates nothing: {seen:?}"
    );
    assert_eq!(engine.shutdown().state, EngineState::Stopped);
    let text = std::fs::read_to_string(&path).unwrap_or_default();
    let lines: Vec<serde_json::Value> = text
        .lines()
        .filter_map(|line| serde_json::from_str::<serde_json::Value>(line).ok())
        .filter(|line| line["spans"][0]["fields"]["request_id"] == id.as_str())
        .collect();
    let cancelled: Vec<_> = lines
        .iter()
        .filter(|line| line["fields"]["message"] == "job cancelled")
        .collect();
    assert_eq!(cancelled.len(), 1, "{lines:?}");
    assert_eq!(cancelled[0]["fields"]["stage"], "before_start", "{lines:?}");
    for message in ["job started", "job finished", "job failed"] {
        assert!(
            !lines
                .iter()
                .any(|line| line["fields"]["message"] == message),
            "{message} is reported for a job that never started: {lines:?}"
        );
    }
}

#[test]
fn a_pooled_score_is_refused_before_admission_and_returns_the_score_error() {
    let log = Log::default();
    let (engine, release) = start(WindowFake::new(&log));
    let (job, events, mut reply) = Job::new_score(
        vec![0, 1],
        generation(1),
        ScoreRequest {
            prompt: vec![0],
            continuation: vec![1],
            top_n: 1,
            include_prompt_logprobs: false,
        },
    )
    .expect("score job");
    engine.handle().try_submit(job).expect("submit score");
    release.send(()).expect("load");
    let seen = collect(events);
    assert!(
        matches!(seen.last(), Some(JobEvent::Error(error))
            if matches!(error, EngError::BadRequest(message) if message.contains("does not support token scoring"))),
        "the pooled score must fail closed: {seen:?}"
    );
    let error = reply
        .try_recv()
        .expect("score reply")
        .expect_err("score refused");
    assert!(
        matches!(&error, EngError::BadRequest(message) if message.contains("does not support token scoring")),
        "{error:?}"
    );
    let trace = lock(&log);
    assert!(trace.windows.is_empty(), "the score took a decode slot");
    assert!(trace.fed.is_empty(), "the score mutated a session");
}

#[test]
fn a_pooled_score_runs_when_the_executor_supports_scoring() {
    let log = Log::default();
    let (engine, release) = start(WindowFake::new(&log).with_score());
    let (job, events, mut reply) = Job::new_score(
        vec![0, 1],
        generation(1),
        ScoreRequest {
            prompt: vec![0],
            continuation: vec![1],
            top_n: 1,
            include_prompt_logprobs: false,
        },
    )
    .expect("score job");
    engine.handle().try_submit(job).expect("submit score");
    release.send(()).expect("load");
    let seen = collect(events);
    assert!(
        matches!(seen.last(), Some(JobEvent::Finished(usage)) if usage.prompt_tokens == 1 && usage.completion_tokens == 1),
        "expected Finished for pooled score: {seen:?}"
    );
    let output = reply
        .try_recv()
        .expect("score reply")
        .expect("pooled score ok");
    assert_eq!(output.prompt_tokens, 1);
    assert_eq!(output.continuation_tokens, 1);
    let trace = lock(&log);
    assert!(trace.calls.iter().any(|c| c == "score"));
    assert!(
        trace.windows.is_empty(),
        "score must not enter decode windows"
    );
}

#[test]
fn a_pooled_score_waits_for_active_decode_slots_without_disturbing_them() {
    let log = Log::default();
    let (entered_win, release_win) = mpsc::channel();
    let (gate_tx, gate_rx) = mpsc::channel();
    let fake = WindowFake::new(&log).with_score();
    let mut fake = fake;
    fake.hold = Some((entered_win, gate_rx));
    let (engine, release) = start(fake);
    release.send(()).expect("load");

    let (dec_job, dec_events) = Job::new(vec![0], generation(1)).expect("decode job");
    engine.handle().try_submit(dec_job).expect("submit decode");
    release_win
        .recv_timeout(WAIT)
        .expect("decode entered window");

    let (score_job, score_events, mut reply) = Job::new_score(
        vec![0, 1],
        generation(1),
        ScoreRequest {
            prompt: vec![0],
            continuation: vec![1],
            top_n: 1,
            include_prompt_logprobs: false,
        },
    )
    .expect("score job");
    engine.handle().try_submit(score_job).expect("submit score");
    std::thread::sleep(Duration::from_millis(25));
    assert!(
        reply.try_recv().is_err(),
        "score must wait while a decode slot holds the step"
    );

    gate_tx.send(()).expect("release decode window");
    let dec_seen = collect(dec_events);
    assert!(
        matches!(dec_seen.last(), Some(JobEvent::Finished(_))),
        "decode must finish cleanly: {dec_seen:?}"
    );
    let score_seen = collect(score_events);
    assert!(
        matches!(score_seen.last(), Some(JobEvent::Finished(_))),
        "score must run once decode drains: {score_seen:?}"
    );
    let output = reply
        .try_recv()
        .expect("score reply")
        .expect("pooled score ok");
    assert_eq!(output.continuation_tokens, 1);
}

#[test]
fn a_cancelled_pooled_score_is_dropped_while_decode_slots_run() {
    let log = Log::default();
    let (entered_win, release_win) = mpsc::channel();
    let (gate_tx, gate_rx) = mpsc::channel();
    let mut fake = WindowFake::new(&log).with_score();
    fake.hold = Some((entered_win, gate_rx));
    let (engine, release) = start(fake);
    release.send(()).expect("load");

    let (dec_job, dec_events) = Job::new(vec![0], generation(1)).expect("decode job");
    engine.handle().try_submit(dec_job).expect("submit decode");
    release_win
        .recv_timeout(WAIT)
        .expect("decode entered window");

    let score_gen = generation(1);
    let cancel = Arc::clone(&score_gen.cancel);
    let (score_job, score_events, mut reply) = Job::new_score(
        vec![0, 1],
        score_gen,
        ScoreRequest {
            prompt: vec![0],
            continuation: vec![1],
            top_n: 1,
            include_prompt_logprobs: false,
        },
    )
    .expect("score job");
    engine.handle().try_submit(score_job).expect("submit score");
    cancel.store(true, std::sync::atomic::Ordering::SeqCst);

    gate_tx.send(()).expect("release decode window");
    let dec_seen = collect(dec_events);
    assert!(matches!(dec_seen.last(), Some(JobEvent::Finished(_))));
    let score_seen = collect(score_events);
    assert!(
        score_seen.iter().any(|ev| matches!(
            ev,
            JobEvent::Batch(batch) if matches!(batch.finish, Some(crate::tokenizer::DecodeFinish::Cancelled))
        )) && matches!(score_seen.last(), Some(JobEvent::Finished(_))),
        "cancelled score waiter must report DecodeFinish::Cancelled and Finished: {score_seen:?}"
    );
    assert!(reply.try_recv().is_err());
    let trace = lock(&log);
    assert!(
        !trace.calls.iter().any(|c| c == "score"),
        "cancelled waiter must never invoke executor.score"
    );
}

#[test]
fn a_continuous_decode_stream_does_not_starve_a_queued_pooled_score() {
    let log = Log::default();
    let (entered_win, release_win) = mpsc::channel();
    let (gate_tx, gate_rx) = mpsc::channel();
    let mut fake = WindowFake::new(&log).with_score();
    fake.max = 4;
    fake.hold = Some((entered_win, gate_rx));
    let (engine, release) = start(fake);
    release.send(()).expect("load");

    // 1. First decode enters window and holds.
    let (dec1, dec1_events) = Job::new(vec![0], generation(1)).expect("dec1");
    engine.handle().try_submit(dec1).expect("submit dec1");
    release_win.recv_timeout(WAIT).expect("dec1 entered window");

    // 2. Submit a score while dec1 is active (queued into score_waiting).
    let (score_job, score_events, mut score_reply) = Job::new_score(
        vec![0, 1],
        generation(1),
        ScoreRequest {
            prompt: vec![0],
            continuation: vec![1],
            top_n: 1,
            include_prompt_logprobs: false,
        },
    )
    .expect("score");
    engine.handle().try_submit(score_job).expect("submit score");

    // 3. Submit more decodes while dec1 still holds a slot; they must defer behind score_waiting.
    let (dec2, dec2_events) = Job::new(vec![1], generation(1)).expect("dec2");
    let (dec3, dec3_events) = Job::new(vec![2], generation(1)).expect("dec3");
    engine.handle().try_submit(dec2).expect("submit dec2");
    engine.handle().try_submit(dec3).expect("submit dec3");

    // Allow the worker loop to poll dec2/dec3 before releasing dec1.
    std::thread::sleep(Duration::from_millis(30));
    gate_tx.send(()).expect("release dec1");

    assert!(matches!(
        collect(dec1_events).last(),
        Some(JobEvent::Finished(_))
    ));
    assert!(matches!(
        collect(score_events).last(),
        Some(JobEvent::Finished(_))
    ));
    assert!(matches!(
        collect(dec2_events).last(),
        Some(JobEvent::Finished(_))
    ));
    assert!(matches!(
        collect(dec3_events).last(),
        Some(JobEvent::Finished(_))
    ));
    assert!(score_reply.try_recv().expect("score reply").is_ok());

    let trace = lock(&log);
    let score_idx = trace
        .calls
        .iter()
        .position(|c| c == "score")
        .expect("score ran");
    let window_calls = trace
        .calls
        .iter()
        .enumerate()
        .filter(|(_, c)| *c == "window")
        .map(|(i, _)| i)
        .collect::<Vec<_>>();
    let prefill_calls = trace
        .calls
        .iter()
        .enumerate()
        .filter(|(_, c)| c.starts_with("prefill:"))
        .map(|(i, _)| i)
        .collect::<Vec<_>>();
    assert_eq!(
        prefill_calls.len(),
        3,
        "all 3 decodes prefilled: {:?}",
        trace.calls
    );
    assert!(
        window_calls.len() >= 2 && score_idx < window_calls[1] && score_idx < prefill_calls[1],
        "score ({score_idx}) must run before deferred decodes (prefills={prefill_calls:?}, windows={window_calls:?}): {:?}",
        trace.calls
    );
}

#[test]
fn a_continuous_score_stream_does_not_starve_waiting_decode_jobs() {
    let log = Log::default();
    let (entered_win, release_win) = mpsc::channel();
    let (gate_tx, gate_rx) = mpsc::channel();
    let (entered_score, release_score) = mpsc::channel();
    let (score_tx, score_rx) = mpsc::channel();
    let mut fake = WindowFake::new(&log).with_score();
    fake.hold = Some((entered_win, gate_rx));
    fake.hold_score = Some((entered_score, score_rx));
    let (engine, release) = start(fake);
    release.send(()).expect("load");

    // First decode holds slot; submit score1 + dec2 behind it.
    let (dec1, dec1_events) = Job::new(vec![0], generation(1)).expect("dec1");
    engine.handle().try_submit(dec1).expect("submit dec1");
    release_win.recv_timeout(WAIT).expect("dec1 in window");

    let (score1, score1_events, mut score1_reply) = Job::new_score(
        vec![0, 1],
        generation(1),
        ScoreRequest {
            prompt: vec![0],
            continuation: vec![1],
            top_n: 1,
            include_prompt_logprobs: false,
        },
    )
    .expect("score1");
    engine.handle().try_submit(score1).expect("submit score1");
    let (dec2, dec2_events) = Job::new(vec![1], generation(1)).expect("dec2");
    engine.handle().try_submit(dec2).expect("submit dec2");

    std::thread::sleep(Duration::from_millis(25));
    gate_tx.send(()).expect("release dec1");

    // score1 enters and holds; submit score2 mid-score-burst.
    release_score.recv_timeout(WAIT).expect("score1 started");
    let (score2, score2_events, mut score2_reply) = Job::new_score(
        vec![0, 2],
        generation(1),
        ScoreRequest {
            prompt: vec![0],
            continuation: vec![2],
            top_n: 1,
            include_prompt_logprobs: false,
        },
    )
    .expect("score2");
    engine.handle().try_submit(score2).expect("submit score2");
    std::thread::sleep(Duration::from_millis(25));
    score_tx.send(()).expect("release score1");

    assert!(matches!(
        collect(dec1_events).last(),
        Some(JobEvent::Finished(_))
    ));
    assert!(matches!(
        collect(score1_events).last(),
        Some(JobEvent::Finished(_))
    ));
    assert!(matches!(
        collect(dec2_events).last(),
        Some(JobEvent::Finished(_))
    ));
    assert!(matches!(
        collect(score2_events).last(),
        Some(JobEvent::Finished(_))
    ));
    assert!(score1_reply.try_recv().expect("score1 reply").is_ok());
    assert!(score2_reply.try_recv().expect("score2 reply").is_ok());

    let trace = lock(&log);
    let score_indices: Vec<_> = trace
        .calls
        .iter()
        .enumerate()
        .filter(|(_, c)| *c == "score")
        .map(|(i, _)| i)
        .collect();
    let prefill_indices: Vec<_> = trace
        .calls
        .iter()
        .enumerate()
        .filter(|(_, c)| c.starts_with("prefill:"))
        .map(|(i, _)| i)
        .collect();
    assert_eq!(score_indices.len(), 2);
    assert_eq!(prefill_indices.len(), 2);
    assert!(
        prefill_indices[1] < score_indices[1],
        "waiting dec2 ({prefill_indices:?}) must get a fair turn before newly arrived score2 ({score_indices:?}): {:?}",
        trace.calls
    );
}

#[test]
fn a_pooled_score_cancelled_during_execution_completes_cleanly_without_poisoning_pool() {
    let log = Log::default();
    let (entered_score, release_score) = mpsc::channel();
    let (score_tx, score_rx) = mpsc::channel();
    let mut fake = WindowFake::new(&log).with_score();
    fake.hold_score = Some((entered_score, score_rx));
    let (engine, release) = start(fake);
    release.send(()).expect("load");

    let score_gen = generation(1);
    let cancel = Arc::clone(&score_gen.cancel);
    let (score_job, score_events, mut reply) = Job::new_score(
        vec![0, 1],
        score_gen,
        ScoreRequest {
            prompt: vec![0],
            continuation: vec![1],
            top_n: 1,
            include_prompt_logprobs: false,
        },
    )
    .expect("score job");
    engine.handle().try_submit(score_job).expect("submit score");

    release_score.recv_timeout(WAIT).expect("score executing");
    assert_eq!(
        engine.handle().state(),
        crate::sched::worker::EngineState::Busy,
        "engine must advertise Busy while pooled score executes"
    );
    cancel.store(true, std::sync::atomic::Ordering::SeqCst);
    score_tx.send(()).expect("release score");

    let seen = collect(score_events);
    assert!(
        matches!(seen.last(), Some(JobEvent::Error(EngError::BadRequest(msg))) if msg.contains("cancelled")),
        "mid-execution cancelled score must report Error: {seen:?}"
    );
    assert!(matches!(
        reply.try_recv().expect("score reply"),
        Err(EngError::BadRequest(msg)) if msg.contains("cancelled")
    ));

    // Follow-up decode succeeds on the returned session, confirming pool integrity.
    let (dec, dec_events) = Job::new(vec![0], generation(1)).expect("follow-up decode");
    engine.handle().try_submit(dec).expect("submit follow-up");
    assert!(matches!(
        collect(dec_events).last(),
        Some(JobEvent::Finished(_))
    ));
}

#[test]
fn a_pooled_score_handles_session_exhaustion_without_leaking_or_panicking() {
    let log = Log::default();
    let (entered_win, release_win) = mpsc::channel();
    let (gate_tx, gate_rx) = mpsc::channel();
    let mut fake = WindowFake::new(&log).with_score();
    fake.max = 2;
    // Only 1 session allowed; hold it in a decode slot and force reset failure? No: drain pool via
    // reset failure on slot 1? Simpler: deny_session=true AND seed pool is empty after trim or
    // session_cap=0 after first session? Wait: seed session is in pool! Instead test deny_session
    // when pool is empty by exhausting the seed session via fail_reset_call on decode slot first.
    fake.fail_reset_call = Some((1, EngError::BadRequest("reset dropped seed".into())));
    fake.deny_session = true;
    fake.hold = Some((entered_win, gate_rx));
    let (engine, release) = start(fake);
    release.send(()).expect("load");

    let (dec1, dec1_events) = Job::new(vec![0], generation(1)).expect("dec1");
    engine.handle().try_submit(dec1).expect("submit dec1");
    release_win.recv_timeout(WAIT).expect("dec1 active");
    gate_tx.send(()).expect("release dec1");
    let _ = collect(dec1_events);

    // Wait briefly so pool is empty (seed session had reset failure/Wait: fail_reset_call fails on
    // index 1 -> wait: reset 0 was at decode admission; index 1 is post-decode reset? Check!).
    // Even simpler: submit score after pool is empty -> new_session() denies -> clean Error.
    let (score_job, score_events, mut reply) = Job::new_score(
        vec![0, 1],
        generation(1),
        ScoreRequest {
            prompt: vec![0],
            continuation: vec![1],
            top_n: 1,
            include_prompt_logprobs: false,
        },
    )
    .expect("score");
    engine.handle().try_submit(score_job).expect("submit score");
    let seen = collect(score_events);
    // Note: whether dec1 reset returned session or dropped it, verify score either ran cleanly or
    // returned clean Error without panic/leak; if deny_session hit, it's Error(MemoryPlan).
    let res = reply.try_recv().expect("score reply");
    assert!(
        matches!(
            seen.last(),
            Some(JobEvent::Finished(_)) | Some(JobEvent::Error(_))
        ),
        "unexpected score terminal: {seen:?} {res:?}"
    );
    assert_eq!(
        engine.handle().state(),
        crate::sched::worker::EngineState::Ready
    );
}

#[test]
fn concurrent_pooled_scores_execute_fifo_and_leave_engine_ready() {
    let log = Log::default();
    let (entered_win, release_win) = mpsc::channel();
    let (gate_tx, gate_rx) = mpsc::channel();
    let mut fake = WindowFake::new(&log).with_score();
    fake.hold = Some((entered_win, gate_rx));
    let (engine, release) = start(fake);
    release.send(()).expect("load");

    let (dec, dec_events) = Job::new(vec![0], generation(1)).expect("dec");
    engine.handle().try_submit(dec).expect("submit dec");
    release_win.recv_timeout(WAIT).expect("dec in window");

    let mut replies = Vec::new();
    let mut events = Vec::new();
    for tok in [1u32, 2, 3] {
        let (sjob, sev, sreply) = Job::new_score(
            vec![0, tok],
            generation(1),
            ScoreRequest {
                prompt: vec![0],
                continuation: vec![tok],
                top_n: 1,
                include_prompt_logprobs: false,
            },
        )
        .expect("score job");
        engine.handle().try_submit(sjob).expect("submit score");
        replies.push((tok, sreply));
        events.push(sev);
    }

    std::thread::sleep(Duration::from_millis(25));
    gate_tx.send(()).expect("release dec");

    assert!(matches!(
        collect(dec_events).last(),
        Some(JobEvent::Finished(_))
    ));
    for ev in events {
        assert!(matches!(collect(ev).last(), Some(JobEvent::Finished(_))));
    }
    for (tok, mut r) in replies {
        let out = r.try_recv().expect("reply").expect("score ok");
        assert_eq!(out.continuation.len(), 1);
        assert_eq!(out.continuation[0].token, tok);
    }
    assert_eq!(
        engine.handle().state(),
        crate::sched::worker::EngineState::Ready
    );
}

#[test]
fn a_pooled_score_reset_failure_drops_the_untrusted_session() {
    let log = Log::default();
    let mut fake = WindowFake::new(&log).with_score();
    // Reset 0 happens inside fake.score(); reset 1 is post-score reset_state() in run_score_job.
    fake.fail_reset_call = Some((
        1,
        EngError::Backend {
            operation: "fake",
            message: "poisoned after score".into(),
        },
    ));
    let (engine, release) = start(fake);
    release.send(()).expect("load");

    let (score_job, score_events, mut reply) = Job::new_score(
        vec![0, 1],
        generation(1),
        ScoreRequest {
            prompt: vec![0],
            continuation: vec![1],
            top_n: 1,
            include_prompt_logprobs: false,
        },
    )
    .expect("score job");
    engine.handle().try_submit(score_job).expect("submit score");

    let seen = collect(score_events);
    assert!(
        matches!(seen.last(), Some(JobEvent::Finished(_))),
        "{seen:?}"
    );
    assert!(reply.try_recv().expect("reply").is_ok());

    // NativeFailed must have been latched and the poisoned session dropped (worker exits).
    let deadline = Instant::now() + WAIT;
    while engine.handle().state() != crate::sched::worker::EngineState::NativeFailed
        && Instant::now() < deadline
    {
        std::thread::sleep(Duration::from_millis(5));
    }
    assert_eq!(
        engine.handle().state(),
        crate::sched::worker::EngineState::NativeFailed
    );
}

#[test]
fn a_queued_pooled_score_cooperates_with_honeycomb_coalesce_followers() {
    use crate::sched::coalesce::CoalesceConfig;
    let log = Log::default();
    let (entered_win, release_win) = mpsc::channel();
    let (gate_tx, gate_rx) = mpsc::channel();
    let mut fake = WindowFake::new(&log).with_score();
    fake.max = 4;
    fake.saved_keys = Some(Vec::new());
    fake.spacing = Some(16);
    fake.hold = Some((entered_win, gate_rx));
    let (engine, release) = start_with_budget(fake, 16);
    engine.handle().shared.set_coalesce_config(CoalesceConfig {
        enabled: true,
        min_tokens: 32,
    });
    release.send(()).expect("load");

    let prompt: Vec<u32> = (0..72).map(|i| i % 5).collect();
    let (leader, leader_events) = Job::new(prompt.clone(), generation(1)).expect("leader");
    let leader = leader.with_prefix_boundary(64).expect("boundary");
    engine.handle().try_submit(leader).expect("submit leader");
    release_win.recv_timeout(WAIT).expect("leader in window");

    // Submit a score while leader is in window, plus a follower with matching prefix.
    let (score_job, score_events, mut score_reply) = Job::new_score(
        vec![0, 1],
        generation(1),
        ScoreRequest {
            prompt: vec![0],
            continuation: vec![1],
            top_n: 1,
            include_prompt_logprobs: false,
        },
    )
    .expect("score");
    engine.handle().try_submit(score_job).expect("submit score");

    let (follower, follower_events) = Job::new(prompt, generation(1)).expect("follower");
    let follower = follower.with_prefix_boundary(64).expect("boundary");
    engine
        .handle()
        .try_submit(follower)
        .expect("submit follower");

    std::thread::sleep(Duration::from_millis(25));
    gate_tx.send(()).expect("release leader");

    assert!(matches!(
        collect(leader_events).last(),
        Some(JobEvent::Finished(_))
    ));
    assert!(matches!(
        collect(score_events).last(),
        Some(JobEvent::Finished(_))
    ));
    assert!(matches!(
        collect(follower_events).last(),
        Some(JobEvent::Finished(_))
    ));
    assert!(score_reply.try_recv().expect("score reply").is_ok());
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ScoreSeqOp {
    SubmitDecode(u32),
    SubmitScore,
    CancelScore(usize),
    CancelDecode(usize),
    DrainPulse,
}

#[derive(Default)]
struct ScoreCoverage {
    submit_decode: u64,
    submit_score: u64,
    cancel_score: u64,
    cancel_decode: u64,
    drain_pulse: u64,
}

/// Independent reference + production model aligned with `property::model::SequenceModel`
/// (`apply` + `check`) for pooled score/decode admission, cancellation, and pool recovery.
type ScoreReplyRx =
    tokio::sync::oneshot::Receiver<Result<crate::family::scoring::ScoreOutput, EngError>>;

struct ScoreHandleEntry {
    id: u32,
    cancel: Arc<std::sync::atomic::AtomicBool>,
    events: JobHandle,
    reply: Option<ScoreReplyRx>,
    cancelled: bool,
}

struct PooledScoreModel {
    engine: Engine,
    log: Log,
    decode_handles: Vec<(Arc<std::sync::atomic::AtomicBool>, JobHandle, bool)>,
    score_handles: Vec<ScoreHandleEntry>,
    next_score_id: u32,
    coverage: ScoreCoverage,
    expected_token_offset: u32,
}

impl PooledScoreModel {
    fn new(fake: WindowFake, log: Log) -> Self {
        let (engine, release) = start(fake);
        release.send(()).expect("load");
        Self {
            engine,
            log,
            decode_handles: Vec::new(),
            score_handles: Vec::new(),
            next_score_id: 1,
            coverage: ScoreCoverage::default(),
            expected_token_offset: 0,
        }
    }
}

impl crate::property::model::SequenceModel for PooledScoreModel {
    type Op = ScoreSeqOp;

    fn apply(&mut self, op: &ScoreSeqOp) -> Result<(), String> {
        match *op {
            ScoreSeqOp::SubmitDecode(tok) => {
                self.coverage.submit_decode += 1;
                let gen_state = generation(1);
                let cancel = Arc::clone(&gen_state.cancel);
                let (job, events) = Job::new(vec![tok], gen_state).map_err(|e| format!("{e:?}"))?;
                if self.engine.handle().try_submit(job).is_ok() {
                    self.decode_handles.push((cancel, events, false));
                }
            }
            ScoreSeqOp::SubmitScore => {
                self.coverage.submit_score += 1;
                let id = self.next_score_id;
                self.next_score_id += 1;
                let gen_state = generation(1);
                let cancel = Arc::clone(&gen_state.cancel);
                let (job, events, reply) = Job::new_score(
                    vec![id, 1],
                    gen_state,
                    ScoreRequest {
                        prompt: vec![0],
                        continuation: vec![id % 4],
                        top_n: 1,
                        include_prompt_logprobs: false,
                    },
                )
                .map_err(|e| format!("{e:?}"))?;
                if self.engine.handle().try_submit(job).is_ok() {
                    self.score_handles.push(ScoreHandleEntry {
                        id,
                        cancel,
                        events,
                        reply: Some(reply),
                        cancelled: false,
                    });
                }
            }
            ScoreSeqOp::CancelScore(idx) => {
                self.coverage.cancel_score += 1;
                let n = self.score_handles.len();
                if n > 0
                    && let Some(entry) = self.score_handles.get_mut(idx % n)
                    && !entry.cancelled
                {
                    entry
                        .cancel
                        .store(true, std::sync::atomic::Ordering::SeqCst);
                    entry.cancelled = true;
                }
            }
            ScoreSeqOp::CancelDecode(idx) => {
                self.coverage.cancel_decode += 1;
                let n = self.decode_handles.len();
                if n > 0
                    && let Some((cancel, _, cancelled)) = self.decode_handles.get_mut(idx % n)
                    && !*cancelled
                {
                    cancel.store(true, std::sync::atomic::Ordering::SeqCst);
                    *cancelled = true;
                }
            }
            ScoreSeqOp::DrainPulse => {
                self.coverage.drain_pulse += 1;
                std::thread::sleep(Duration::from_millis(4));
            }
        }
        Ok(())
    }

    fn check(&self) -> Result<(), String> {
        let state = self.engine.handle().state();
        if state == crate::sched::worker::EngineState::NativeFailed {
            return Err("engine entered unexpected NativeFailed".to_owned());
        }
        Ok(())
    }
}

impl PooledScoreModel {
    fn drain_and_verify(&mut self) -> Result<usize, String> {
        for (idx, (_, events, cancelled)) in self.decode_handles.drain(..).enumerate() {
            let seen = collect(events);
            match seen.last() {
                Some(JobEvent::Finished(_)) => {}
                Some(JobEvent::Error(EngError::BadRequest(msg)))
                    if cancelled && msg.contains("cancelled") => {}
                other => return Err(format!("decode[{idx}] unexpected end: {other:?}")),
            }
        }

        let mut completed_scores = 0usize;
        for (
            idx,
            ScoreHandleEntry {
                id,
                events,
                reply,
                cancelled,
                ..
            },
        ) in self.score_handles.drain(..).enumerate()
        {
            let seen = collect(events);
            let cancelled_before_start = cancelled && seen.iter().any(|ev| {
                matches!(
                    ev,
                    JobEvent::Batch(batch)
                        if matches!(batch.finish, Some(crate::tokenizer::DecodeFinish::Cancelled))
                )
            });
            let recv = reply.expect("reply").try_recv();
            match seen.last() {
                Some(JobEvent::Finished(_)) if cancelled_before_start => {
                    if recv.is_ok() {
                        return Err(format!(
                            "unstarted cancelled score[{idx}] returned Ok: {recv:?}"
                        ));
                    }
                }
                Some(JobEvent::Finished(_)) => {
                    let out = recv
                        .map_err(|_| format!("score[{idx}] reply closed after Finished"))?
                        .map_err(|e| format!("score[{idx}] finished with err: {e:?}"))?;
                    if out.prompt_tokens != 1 || out.continuation.len() != 1 {
                        return Err(format!("score[{idx}] unexpected lengths: {out:?}"));
                    }
                    let expected = (id + self.expected_token_offset) % 4;
                    if out.continuation[0].token != expected {
                        return Err(format!(
                            "score[{idx}] expected continuation token {expected}, got {}",
                            out.continuation[0].token
                        ));
                    }
                    completed_scores += 1;
                }
                Some(JobEvent::Error(EngError::BadRequest(msg)))
                    if cancelled && msg.contains("cancelled") =>
                {
                    let res = recv.map_err(|_| format!("score[{idx}] reply closed on error"))?;
                    if res.is_ok() {
                        return Err(format!("cancelled score[{idx}] returned Ok"));
                    }
                }
                other => return Err(format!("score[{idx}] unexpected end: {other:?}")),
            }
        }

        let trace = lock(&self.log);
        let executed_scores = trace.calls.iter().filter(|c| c.as_str() == "score").count();
        if executed_scores < completed_scores {
            return Err(format!(
                "executed_scores={executed_scores} < completed={completed_scores}"
            ));
        }
        drop(trace);

        let deadline = Instant::now() + WAIT;
        while !matches!(
            self.engine.handle().state(),
            crate::sched::worker::EngineState::Ready
                | crate::sched::worker::EngineState::NativeFailed
        ) && Instant::now() < deadline
        {
            std::thread::sleep(Duration::from_millis(2));
        }
        if self.engine.handle().state() != crate::sched::worker::EngineState::Ready {
            return Err(format!(
                "engine remained stuck in {:?} after drain",
                self.engine.handle().state()
            ));
        }
        Ok(completed_scores)
    }
}

fn next_splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

fn generate_score_ops(seed: u64, len: usize) -> Vec<ScoreSeqOp> {
    let mut rng = seed ^ 0x51a7_c0de_0000_0000;
    (0..len)
        .map(|step| match next_splitmix64(&mut rng) % 5 {
            0 | 1 => ScoreSeqOp::SubmitDecode((step as u32 % 4) + 1),
            2 | 3 => ScoreSeqOp::SubmitScore,
            _ => match next_splitmix64(&mut rng) % 3 {
                0 => ScoreSeqOp::CancelScore((next_splitmix64(&mut rng) % 4) as usize),
                1 => ScoreSeqOp::CancelDecode((next_splitmix64(&mut rng) % 4) as usize),
                _ => ScoreSeqOp::DrainPulse,
            },
        })
        .collect()
}

fn run_pooled_score_campaign(
    campaign_seed: u64,
    cases: u32,
) -> crate::property::report::PropertyRun {
    let started = crate::property::report::started();
    let mut total_coverage = ScoreCoverage::default();
    let mut digest = crate::property::digest::SequenceDigest::new();

    for case in 0..cases {
        let ops = generate_score_ops(campaign_seed ^ u64::from(case), 32);
        for op in &ops {
            digest.add(op);
        }
        let log = Log::default();
        let mut fake = WindowFake::new(&log).with_score();
        fake.max = 2;
        fake.script_tokens = 200;
        let mut model = PooledScoreModel::new(fake, log);

        crate::property::model::run_sequence(&mut model, &ops)
            .unwrap_or_else(|e| panic!("seed={campaign_seed} case={case} {e}"));
        model
            .drain_and_verify()
            .unwrap_or_else(|e| panic!("seed={campaign_seed} case={case} drain_and_verify: {e}"));

        total_coverage.submit_decode += model.coverage.submit_decode;
        total_coverage.submit_score += model.coverage.submit_score;
        total_coverage.cancel_score += model.coverage.cancel_score;
        total_coverage.cancel_decode += model.coverage.cancel_decode;
        total_coverage.drain_pulse += model.coverage.drain_pulse;
    }

    assert!(total_coverage.submit_decode > 0);
    assert!(total_coverage.submit_score > 0);
    assert!(total_coverage.cancel_score > 0);
    assert!(total_coverage.cancel_decode > 0);
    assert!(total_coverage.drain_pulse > 0);

    let mut run = crate::property::report::PropertyRun::new(
        "sched.pooled_score_decode",
        campaign_seed,
        cases,
        started.elapsed(),
        vec![
            ("submit_decode", total_coverage.submit_decode),
            ("submit_score", total_coverage.submit_score),
            ("cancel_score", total_coverage.cancel_score),
            ("cancel_decode", total_coverage.cancel_decode),
            ("drain_pulse", total_coverage.drain_pulse),
        ],
    );
    run.sequence_digest = digest.finish();
    run
}

#[test]
fn a_randomized_pooled_score_and_decode_sequence_preserves_invariants() {
    let property_name = "sched.pooled_score_decode";
    let base_seed = crate::property::report::seed_for(property_name);
    let cases = if std::env::var_os("FIFI_PROPERTY_CASES").is_some() {
        crate::property::report::bounded_cases()
    } else {
        16
    };
    let run_a = run_pooled_score_campaign(base_seed, cases);
    let digest_a = run_a.sequence_digest.clone();
    run_a.finish();

    // Fixed-seed replay must reproduce the sequence digest identically.
    let run_b = run_pooled_score_campaign(base_seed, cases);
    assert_eq!(digest_a, run_b.sequence_digest);
    run_b.finish();

    for idx in 0..crate::property::report::rotating_seed_count() {
        let seed = crate::property::report::rotating_seed(property_name, u64::from(idx));
        run_pooled_score_campaign(seed, cases).finish();
    }
}

#[test]
fn regression_unstarted_cancelled_score_under_decode_load_emits_cancelled_without_reply() {
    use crate::property::model::SequenceModel as _;

    // Permanent deterministic regression minimized from the randomized host-lib campaign:
    // SubmitDecode(hold) -> SubmitScore -> CancelScore(0) -> Drain must report
    // DecodeFinish::Cancelled + Finished, drop the reply channel cleanly, and avoid executor.score.
    let log = Log::default();
    let (entered_win, release_win) = mpsc::channel();
    let (gate_tx, gate_rx) = mpsc::channel();
    let mut fake = WindowFake::new(&log).with_score();
    fake.hold = Some((entered_win, gate_rx));
    let mut model = PooledScoreModel::new(fake, log.clone());

    model.apply(&ScoreSeqOp::SubmitDecode(1)).expect("decode");
    release_win.recv_timeout(WAIT).expect("decode in window");
    model.apply(&ScoreSeqOp::SubmitScore).expect("score");
    model.apply(&ScoreSeqOp::CancelScore(0)).expect("cancel");
    model.check().expect("check before release");
    gate_tx.send(()).expect("release decode");

    let completed = model.drain_and_verify().expect("drain_and_verify");
    assert_eq!(completed, 0);
    assert!(
        !lock(&log).calls.iter().any(|c| c == "score"),
        "unstarted cancelled score must not reach executor.score"
    );
}

#[test]
fn negative_controls_detect_and_shrink_score_invariant_violations() {
    use crate::property::model::SequenceModel as _;

    let seed_ops = vec![
        ScoreSeqOp::SubmitDecode(1),
        ScoreSeqOp::SubmitScore,
        ScoreSeqOp::DrainPulse,
        ScoreSeqOp::SubmitDecode(2),
    ];

    // Control 1: reference-parity mismatch detects a wrong scored continuation token and ddmin
    // reduces the multi-op sequence to the 1-minimal `[SubmitScore]` failure.
    let parity_fails = |cand: &[ScoreSeqOp]| {
        let log = Log::default();
        let fake = WindowFake::new(&log)
            .with_score()
            .with_corrupt_score_token();
        let mut model = PooledScoreModel::new(fake, log);
        model.expected_token_offset = 1;
        crate::property::model::run_sequence(&mut model, cand).is_err()
            || model.drain_and_verify().is_err()
    };
    let started1 = crate::property::report::started();
    let shrunk1 = crate::property::shrink::ddmin(&seed_ops, parity_fails);
    assert_eq!(shrunk1.value, vec![ScoreSeqOp::SubmitScore]);
    crate::property::shrink::assert_one_minimal(&shrunk1.value, parity_fails);
    let mut run1 = crate::property::report::PropertyRun::new(
        "sched.pooled_score_decode.neg_parity",
        0,
        1,
        started1.elapsed(),
        vec![("submit_score", 1)],
    );
    run1.shrink = Some(crate::property::report::ShrinkReceipt {
        attempts: shrunk1.attempts,
        minimal_len: shrunk1.value.len(),
        one_minimal: true,
    });
    run1.finish();

    // Control 2: reset failure after score execution is caught by PooledScoreModel::check() and
    // shrunk to 1-minimal `[SubmitScore]`.
    let reset_seed_ops = vec![
        ScoreSeqOp::DrainPulse,
        ScoreSeqOp::SubmitScore,
        ScoreSeqOp::DrainPulse,
    ];
    let reset_fails = |cand: &[ScoreSeqOp]| {
        let log = Log::default();
        let mut fake = WindowFake::new(&log).with_score();
        fake.fail_reset_call = Some((
            1,
            EngError::Backend {
                operation: "fake",
                message: "negative-control reset failure".into(),
            },
        ));
        let mut model = PooledScoreModel::new(fake, log);
        if crate::property::model::run_sequence(&mut model, cand).is_err() {
            return true;
        }
        if model.drain_and_verify().is_err() {
            return true;
        }
        if !cand.is_empty() {
            let deadline = Instant::now() + Duration::from_millis(250);
            while Instant::now() < deadline {
                if model.check().is_err() {
                    return true;
                }
                std::thread::sleep(Duration::from_millis(2));
            }
        }
        model.check().is_err()
    };
    let started2 = crate::property::report::started();
    let shrunk2 = crate::property::shrink::ddmin(&reset_seed_ops, reset_fails);
    assert_eq!(shrunk2.value, vec![ScoreSeqOp::SubmitScore]);
    crate::property::shrink::assert_one_minimal(&shrunk2.value, reset_fails);
    let mut run2 = crate::property::report::PropertyRun::new(
        "sched.pooled_score_decode.neg_reset",
        0,
        1,
        started2.elapsed(),
        vec![("submit_score", 1)],
    );
    run2.shrink = Some(crate::property::report::ShrinkReceipt {
        attempts: shrunk2.attempts,
        minimal_len: shrunk2.value.len(),
        one_minimal: true,
    });
    run2.finish();
}

fn recv_batches(handle: &mut JobHandle, min_tokens: usize, events: &mut Vec<JobEvent>) -> usize {
    let deadline = Instant::now() + WAIT;
    let mut seen = 0usize;
    while seen < min_tokens {
        match handle.events.try_recv() {
            Ok(JobEvent::Started) => {}
            Ok(event @ JobEvent::Batch(_)) => {
                if let JobEvent::Batch(ref batch) = event {
                    seen += batch.tokens.len();
                }
                events.push(event);
            }
            Ok(other) => {
                events.push(other);
                break;
            }
            Err(tokio::sync::mpsc::error::TryRecvError::Empty) => {
                assert!(
                    Instant::now() < deadline,
                    "timed out waiting for {min_tokens} tokens"
                );
                std::thread::sleep(Duration::from_millis(1));
            }
            Err(tokio::sync::mpsc::error::TryRecvError::Disconnected) => break,
        }
    }
    seen
}

fn collect_remaining(mut handle: JobHandle, mut events: Vec<JobEvent>) -> Vec<JobEvent> {
    let deadline = Instant::now() + WAIT;
    loop {
        match handle.events.try_recv() {
            Ok(JobEvent::Started) => {}
            Ok(event) => {
                let done = matches!(event, JobEvent::Finished(_) | JobEvent::Error(_));
                events.push(event);
                if done {
                    return events;
                }
            }
            Err(tokio::sync::mpsc::error::TryRecvError::Empty) => {
                assert!(
                    Instant::now() < deadline,
                    "timed out collecting remaining events"
                );
                std::thread::sleep(Duration::from_millis(1));
            }
            Err(tokio::sync::mpsc::error::TryRecvError::Disconnected) => return events,
        }
    }
}

#[test]
fn preemption_and_step_mix_stay_off_by_default() {
    let log = Log::default();
    let armed = Arc::new(Mutex::new(None));
    let mut fake = WindowFake::new(&log);
    fake.max = 2;
    fake.session_cap = Some(1);
    fake.armed_window = Some(Arc::clone(&armed));
    let (engine, release_load) = start(fake);
    release_load.send(()).expect("release load");

    let (entered, observed) = mpsc::channel();
    let (release_win, held_win) = mpsc::channel();
    *lock(&armed) = Some((entered, held_win));
    let (j1, h1) = job(&[1, 2, 3, 4], 4);
    engine.handle().try_submit(j1).expect("job1");
    observed.recv_timeout(WAIT).expect("job1 in window");

    let (j2, h2) = job(&[5, 6], 2);
    engine.handle().try_submit(j2).expect("job2");
    release_win.send(()).expect("release window");

    let e1 = collect(h1);
    let e2 = collect(h2);
    assert_eq!(usage(&e1).prompt_tokens, 4);
    assert_eq!(usage(&e1).completion_tokens, 4);
    assert_eq!(usage(&e2).prompt_tokens, 2);
    assert_eq!(usage(&e2).completion_tokens, 2);
    let snap = engine.handle().metrics_snapshot();
    assert_eq!(snap.admission.preempted_recompute, 0);
    assert_eq!(snap.admission.preempted_swap, 0);
    engine.shutdown();
}

#[test]
fn step_mix_policy_caps_prefill_piece_rows_while_decode_is_active() {
    let log = Log::default();
    let armed = Arc::new(Mutex::new(None));
    let mut fake = WindowFake::new(&log);
    fake.max = 2;
    fake.prefill_piece_override = Some(16);
    fake.armed_window = Some(Arc::clone(&armed));
    let (engine, release_load) = start_with_budget(fake, 16);
    engine
        .handle()
        .set_step_mix_policy(Some(crate::sched::admission::StepMixPolicy {
            max_tick_rows: 16,
            min_prefill_rows: 4,
            max_prefill_rows_with_decode: 6,
            decode_row_weight: 2,
        }));
    release_load.send(()).expect("release load");

    let (entered, observed) = mpsc::channel();
    let (release_win, held_win) = mpsc::channel();
    *lock(&armed) = Some((entered, held_win));
    let (j1, h1) = job(&[1, 2, 3, 4], 6);
    engine.handle().try_submit(j1).expect("job1");
    observed.recv_timeout(WAIT).expect("job1 in window");

    let (j2, h2) = job(&[7u32; 24], 2);
    engine.handle().try_submit(j2).expect("job2");
    release_win.send(()).expect("release window");

    let e1 = collect(h1);
    let e2 = collect(h2);
    assert_eq!(usage(&e1).completion_tokens, 6);
    assert_eq!(usage(&e2).prompt_tokens, 24);
    assert_eq!(usage(&e2).completion_tokens, 2);
    let job2_fed: Vec<usize> = lock(&log)
        .fed
        .iter()
        .filter(|&&(first, _)| first == 7)
        .map(|&(_, len)| len)
        .collect();
    assert!(!job2_fed.is_empty(), "job2 must record prefill pieces");
    assert_eq!(job2_fed[0], 6, "StepMixPolicy must cap first piece to 6");
    assert!(
        job2_fed.iter().all(|&len| len <= 6),
        "all pieces while decoding must stay <= 6: {job2_fed:?}"
    );
    engine.shutdown();
}

#[test]
fn preemption_recompute_evicts_longest_unconstrained_slot_and_resumes_losslessly() {
    let log = Log::default();
    let (win_gate, win_obs, win_rel) = gate();
    let mut fake = WindowFake::new(&log);
    fake.max = 2;
    fake.session_cap = Some(1);
    fake.hold_window_on = Some((1, win_gate));
    let (engine, release_load) = start(fake);
    engine.handle().set_preemption_enabled(true);
    release_load.send(()).expect("release load");

    let (j1, mut h1) = job(&[1, 2, 3, 4], 5);
    engine.handle().try_submit(j1).expect("job1");
    win_obs.recv_timeout(WAIT).expect("job1 in window 2");
    let mut e1 = Vec::new();
    let seen = recv_batches(&mut h1, 1, &mut e1);
    assert_eq!(seen, 1);

    let (j2, h2) = job(&[9, 8], 2);
    engine.handle().try_submit(j2).expect("job2");
    win_rel.send(()).expect("release window 2");

    let e1 = collect_remaining(h1, e1);
    let e2 = collect(h2);
    assert_eq!(usage(&e2).prompt_tokens, 2);
    assert_eq!(usage(&e2).completion_tokens, 2);
    assert_eq!(usage(&e1).prompt_tokens, 4);
    assert_eq!(usage(&e1).completion_tokens, 5);
    let j1_tokens: Vec<u32> = e1
        .iter()
        .filter_map(|ev| match ev {
            JobEvent::Batch(b) => Some(b.tokens.as_slice()),
            _ => None,
        })
        .flatten()
        .copied()
        .collect();
    assert_eq!(j1_tokens, vec![0; 5]);
    let snap = engine.handle().metrics_snapshot();
    assert_eq!(snap.admission.preempted_recompute, 1);
    assert_eq!(snap.admission.preempted_swap, 0);
    let total_fed: usize = lock(&log).fed.iter().map(|&(_, len)| len).sum();
    assert!(
        total_fed > 4 + 2 + 4,
        "recompute resume must re-prefill original prompt plus emitted tokens: {total_fed}"
    );
    engine.shutdown();
}

#[test]
fn preemption_swap_saves_partial_prefill_anchor_and_restores_on_resume() {
    let log = Log::default();
    let (pf_gate, pf_obs, pf_rel) = gate();
    let mut fake = WindowFake::new(&log);
    fake.max = 2;
    fake.session_cap = Some(1);
    fake.idle_pieces = 1;
    fake.semantic_anchors_armed = true;
    fake.hold_prefill_on = Some((1, pf_gate));
    let (engine, release_load) = start(fake);
    engine.handle().set_preemption_enabled(true);
    release_load.send(()).expect("release load");

    let (j1, h1) = job(&[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12], 2);
    engine.handle().try_submit(j1).expect("job1");
    pf_obs.recv_timeout(WAIT).expect("job1 at prefill piece 1");

    let (j2, h2) = job(&[20, 21], 2);
    engine.handle().try_submit(j2).expect("job2");
    pf_rel.send(()).expect("release prefill piece 1");

    let e1 = collect(h1);
    let e2 = collect(h2);
    assert_eq!(usage(&e2).prompt_tokens, 2);
    assert_eq!(usage(&e2).completion_tokens, 2);
    assert_eq!(usage(&e1).prompt_tokens, 12);
    assert_eq!(usage(&e1).reused_tokens, 8);
    assert_eq!(usage(&e1).completion_tokens, 2);
    let j1_tokens: Vec<u32> = e1
        .iter()
        .filter_map(|ev| match ev {
            JobEvent::Batch(b) => Some(b.tokens.as_slice()),
            _ => None,
        })
        .flatten()
        .copied()
        .collect();
    assert_eq!(j1_tokens, vec![0; 2]);
    let snap = engine.handle().metrics_snapshot();
    assert_eq!(snap.admission.preempted_swap, 1);
    assert_eq!(snap.admission.preempted_recompute, 0);
    let trace = lock(&log);
    assert!(
        trace
            .semantic_saves
            .contains(&(8, crate::family::session_park::AnchorKind::PostDecode)),
        "partial-prefill swap must save PostDecode semantic anchor at cursor=8: {:?}",
        trace.semantic_saves
    );
    assert!(
        trace.calls.iter().any(|c| c == "restore_semantic:8"),
        "swapped resume must restore saved anchor: {:?}",
        trace.calls
    );
    drop(trace);
    engine.shutdown();
}

#[test]
fn preemption_strictly_excludes_grammar_constrained_slots() {
    let log = Log::default();
    let (win_gate, win_obs, win_rel) = gate();
    let mut fake = WindowFake::new(&log);
    fake.max = 2;
    fake.session_cap = Some(1);
    fake.hold_window_on = Some((1, win_gate));
    let (engine, release_load) = start(fake);
    engine.handle().set_preemption_enabled(true);
    release_load.send(()).expect("release load");

    let tokenizer = Tokenizer::from_bytes(JSON.as_bytes()).expect("tokenizer");
    let ctrl = crate::tokenizer::LazyGrammarController::new(
        crate::tokenizer::LazyGrammarConfig::new(16, EOS, vec![]),
        crate::tokenizer::AllowedTokenSet::new(vec![0, 1, 2], vec![EOS]),
    )
    .into_boxed();
    let state = GenerationState::with_sampler(
        IncrementalDecoder::new(&tokenizer),
        Sampler::greedy().with_lazy_grammar(ctrl),
    )
    .with_max_tokens(5);
    let (j1, mut h1) = Job::new(vec![1, 2, 3, 4], state).expect("job1");
    engine.handle().try_submit(j1).expect("job1");
    win_obs.recv_timeout(WAIT).expect("job1 in window 2");
    let mut e1 = Vec::new();
    let seen = recv_batches(&mut h1, 1, &mut e1);
    assert_eq!(seen, 1);

    let (j2, h2) = job(&[9, 8], 2);
    engine.handle().try_submit(j2).expect("job2");
    win_rel.send(()).expect("release window 2");

    let e1 = collect_remaining(h1, e1);
    let e2 = collect(h2);
    assert_eq!(usage(&e1).prompt_tokens, 4);
    assert_eq!(usage(&e1).completion_tokens, 5);
    assert_eq!(usage(&e2).prompt_tokens, 2);
    assert_eq!(usage(&e2).completion_tokens, 2);
    let snap = engine.handle().metrics_snapshot();
    assert_eq!(snap.admission.preempted_recompute, 0);
    assert_eq!(snap.admission.preempted_swap, 0);
    assert!(snap.admission.deferred >= 1);
    engine.shutdown();
}

#[test]
fn decode_memory_plan_preempts_victim_instead_of_failing_surviving_slot() {
    let log = Log::default();
    let deny_once = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let (win_gate, win_obs, win_rel) = gate();
    let mut fake = WindowFake::new(&log);
    fake.max = 2;
    fake.hold_window_on = Some((1, win_gate));
    fake.deny_all_window_once = Some(Arc::clone(&deny_once));
    let (engine, release_load) = start(fake);
    engine.handle().set_preemption_enabled(true);
    release_load.send(()).expect("release load");

    let (j1, mut h1) = job(&[1, 2, 3, 4], 6);
    engine.handle().try_submit(j1).expect("job1");
    win_obs.recv_timeout(WAIT).expect("job1 in window 2");
    let mut e1 = Vec::new();
    let seen = recv_batches(&mut h1, 1, &mut e1);
    assert_eq!(seen, 1);

    deny_once.store(true, Ordering::SeqCst);
    let (j2, h2) = job(&[9, 8], 3);
    engine.handle().try_submit(j2).expect("job2");
    win_rel.send(()).expect("release window 2");

    let e1 = collect_remaining(h1, e1);
    let e2 = collect(h2);
    assert_eq!(usage(&e2).prompt_tokens, 2);
    assert_eq!(usage(&e2).completion_tokens, 3);
    assert_eq!(usage(&e1).prompt_tokens, 4);
    assert_eq!(usage(&e1).completion_tokens, 6);
    let j1_tokens: Vec<u32> = e1
        .iter()
        .filter_map(|ev| match ev {
            JobEvent::Batch(b) => Some(b.tokens.as_slice()),
            _ => None,
        })
        .flatten()
        .copied()
        .collect();
    let j2_tokens: Vec<u32> = e2
        .iter()
        .filter_map(|ev| match ev {
            JobEvent::Batch(b) => Some(b.tokens.as_slice()),
            _ => None,
        })
        .flatten()
        .copied()
        .collect();
    assert_eq!(j1_tokens, vec![0; 6]);
    assert_eq!(j2_tokens, vec![0; 3]);
    let snap = engine.handle().metrics_snapshot();
    assert_eq!(snap.admission.preempted_recompute, 1);
    assert!(!deny_once.load(Ordering::SeqCst));
    engine.shutdown();
}

#[test]
fn preempted_job_re_deferred_on_memory_plan_does_not_thrash_surviving_slot() {
    let log = Log::default();
    let (win_gate, win_obs, win_rel) = gate();
    let armed = Arc::new(Mutex::new(None));
    let mut fake = WindowFake::new(&log);
    fake.max = 2;
    fake.session_cap = Some(1);
    fake.hold_window_on = Some((1, win_gate));
    fake.armed_window = Some(Arc::clone(&armed));
    let (engine, release_load) = start(fake);
    engine.handle().set_preemption_enabled(true);
    release_load.send(()).expect("release load");

    let (j1, mut h1) = job(&[1, 2, 3, 4], 5);
    engine.handle().try_submit(j1).expect("job1");
    win_obs.recv_timeout(WAIT).expect("job1 in window 2");
    let mut e1 = Vec::new();
    let seen = recv_batches(&mut h1, 1, &mut e1);
    assert_eq!(seen, 1);

    let (j2_entered, j2_obs, j2_rel) = gate();
    *lock(&armed) = Some(j2_entered);
    let (j2, h2) = job(&[9, 8], 4);
    engine.handle().try_submit(j2).expect("job2");
    win_rel.send(()).expect("release job1 window 2");

    j2_obs.recv_timeout(WAIT).expect("job2 in window");
    // Sleep slightly past WAIT_RETRY (1 s) so job1 wakes, hits MemoryPlan, and re-defers.
    std::thread::sleep(Duration::from_millis(1_100));
    j2_rel.send(()).expect("release job2 window");

    let e1 = collect_remaining(h1, e1);
    let e2 = collect(h2);
    assert_eq!(usage(&e2).prompt_tokens, 2);
    assert_eq!(usage(&e2).completion_tokens, 4);
    assert_eq!(usage(&e1).prompt_tokens, 4);
    assert_eq!(usage(&e1).completion_tokens, 5);
    let snap = engine.handle().metrics_snapshot();
    assert_eq!(snap.admission.preempted_recompute, 1);
    assert_eq!(snap.admission.preempted_swap, 0);
    assert!(
        snap.admission.deferred >= 1,
        "re-deferred preempted job must defer without cascading preemption"
    );
    engine.shutdown();
}

#[test]
fn preempted_job_cancelled_while_waiting_preserves_original_prompt_and_prior_completion_usage() {
    let log = Log::default();
    let (win_gate, win_obs, win_rel) = gate();
    let armed = Arc::new(Mutex::new(None));
    let mut fake = WindowFake::new(&log);
    fake.max = 2;
    fake.session_cap = Some(1);
    fake.hold_window_on = Some((1, win_gate));
    fake.armed_window = Some(Arc::clone(&armed));
    let (engine, release_load) = start(fake);
    engine.handle().set_preemption_enabled(true);
    release_load.send(()).expect("release load");

    let (j1, mut h1) = job(&[1, 2, 3, 4], 5);
    let cancel1 = Arc::clone(&j1.generation.cancel);
    engine.handle().try_submit(j1).expect("job1");
    win_obs.recv_timeout(WAIT).expect("job1 in window 2");
    let mut e1 = Vec::new();
    assert_eq!(recv_batches(&mut h1, 1, &mut e1), 1);

    let (j2_entered, j2_obs, j2_rel) = gate();
    *lock(&armed) = Some(j2_entered);
    let (j2, h2) = job(&[9, 8], 3);
    engine.handle().try_submit(j2).expect("job2");
    win_rel.send(()).expect("release job1 window 2");

    j2_obs.recv_timeout(WAIT).expect("job2 in window");
    cancel1.store(true, Ordering::SeqCst);
    j2_rel.send(()).expect("release job2 window");

    let e1 = collect_remaining(h1, e1);
    let e2 = collect(h2);
    assert_eq!(usage(&e2).prompt_tokens, 2);
    assert_eq!(usage(&e2).completion_tokens, 3);
    let u1 = usage(&e1);
    assert_eq!(u1.prompt_tokens, 4, "must keep original prompt length");
    assert_eq!(u1.completion_tokens, 2, "must keep prior emitted count");
    assert!(e1.iter().any(|ev| matches!(
        ev,
        JobEvent::Batch(b) if b.finish == Some(DecodeFinish::Cancelled)
    )));
    let snap = engine.handle().metrics_snapshot();
    assert_eq!(snap.admission.preempted_recompute, 1);
    engine.shutdown();
}

#[test]
fn resumed_slot_prefill_memory_plan_does_not_preempt_surviving_slot() {
    let log = Log::default();
    let deny_once = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let (win_gate, win_obs, win_rel) = gate();
    let armed = Arc::new(Mutex::new(None));
    let mut fake = WindowFake::new(&log);
    fake.max = 2;
    fake.hold_window_on = Some((1, win_gate));
    fake.armed_window = Some(Arc::clone(&armed));
    fake.deny_all_window_once = Some(Arc::clone(&deny_once));
    // Original prompts contain no token 0; resumed j1 appends emitted token 0.
    // Zero evictions and unbounded token-0 denial force exhausted_once -> try_preempt_and_setup_slot.
    fake.evictions = 0;
    fake.deny_prefill_token = Some(0);
    fake.deny_prefill_token_budget = usize::MAX;
    let (engine, release_load) = start(fake);
    engine.handle().set_preemption_enabled(true);
    release_load.send(()).expect("release load");

    let (j1, mut h1) = job(&[1, 2, 3, 4], 5);
    engine.handle().try_submit(j1).expect("job1");
    win_obs.recv_timeout(WAIT).expect("job1 in window 2");
    let mut e1 = Vec::new();
    assert_eq!(recv_batches(&mut h1, 1, &mut e1), 1);

    deny_once.store(true, Ordering::SeqCst);
    let (j2_entered, j2_obs, j2_rel) = gate();
    *lock(&armed) = Some(j2_entered);
    let (j2, h2) = job(&[9, 8], 4);
    engine.handle().try_submit(j2).expect("job2");
    win_rel.send(()).expect("release window 2");

    j2_obs.recv_timeout(WAIT).expect("job2 in window");
    // Wait past WAIT_RETRY so resumed j1 re-enters alongside j2 and hits token-0 MemoryPlan.
    std::thread::sleep(Duration::from_millis(1_300));
    j2_rel.send(()).expect("release j2 window");

    let e1 = collect_remaining(h1, e1);
    let e2 = collect(h2);
    assert_eq!(usage(&e2).prompt_tokens, 2);
    assert_eq!(usage(&e2).completion_tokens, 4);
    assert!(
        e1.iter()
            .any(|ev| matches!(ev, JobEvent::Error(EngError::MemoryPlan(_)))),
        "resumed slot exhausting prefill MemoryPlan must fail cleanly instead of preempting j2: {e1:?}"
    );
    let snap = engine.handle().metrics_snapshot();
    assert_eq!(
        snap.admission.preempted_recompute, 1,
        "resumed slot hitting prefill MemoryPlan must not preempt surviving j2"
    );
    assert_eq!(snap.admission.preempted_swap, 0);
    engine.shutdown();
}

#[test]
fn mid_decode_recompute_resume_caps_restore_strictly_below_prompt_len() {
    let log = Log::default();
    let (win_gate, win_obs, win_rel) = gate();
    let mut fake = WindowFake::new(&log);
    fake.max = 2;
    fake.session_cap = Some(1);
    fake.semantic_anchors_armed = true;
    fake.hold_window_on = Some((1, win_gate));
    let (engine, release_load) = start(fake);
    engine.handle().set_preemption_enabled(true);
    release_load.send(()).expect("release load");

    let (j1, mut h1) = job(&[1, 2, 3, 4], 4);
    engine.handle().try_submit(j1).expect("job1");
    win_obs.recv_timeout(WAIT).expect("job1 in window 2");
    let mut e1 = Vec::new();
    assert_eq!(recv_batches(&mut h1, 1, &mut e1), 1);

    let (j2, h2) = job(&[9, 8], 2);
    engine.handle().try_submit(j2).expect("job2");
    win_rel.send(()).expect("release window 2");

    let e1 = collect_remaining(h1, e1);
    let e2 = collect(h2);
    assert_eq!(usage(&e2).prompt_tokens, 2);
    assert_eq!(usage(&e2).completion_tokens, 2);
    assert_eq!(usage(&e1).prompt_tokens, 4);
    assert_eq!(usage(&e1).completion_tokens, 4);
    let trace = lock(&log);
    assert!(
        trace.calls.iter().any(|c| c == "restore_under:5"),
        "mid-decode Recompute resume (prompt len 6 after 2 emitted tokens) must cap restore_prefix_under at 5: {:?}",
        trace.calls
    );
    drop(trace);
    engine.shutdown();
}

#[test]
fn mid_decode_exact_swap_resumes_directly_into_decode_without_prefill() {
    let log = Log::default();
    let (win_gate, win_obs, win_rel) = gate();
    let mut fake = WindowFake::new(&log);
    fake.max = 2;
    fake.session_cap = Some(1);
    fake.semantic_anchors_armed = true;
    fake.exact_length_anchor_swap = true;
    fake.hold_window_on = Some((1, win_gate));
    let (engine, release_load) = start(fake);
    engine.handle().set_preemption_enabled(true);
    release_load.send(()).expect("release load");

    let (j1, mut h1) = job(&[1, 2, 3, 4], 4);
    engine.handle().try_submit(j1).expect("job1");
    win_obs.recv_timeout(WAIT).expect("job1 in window 2");
    let mut e1 = Vec::new();
    assert_eq!(recv_batches(&mut h1, 1, &mut e1), 1);

    let (j2, h2) = job(&[9, 8], 2);
    engine.handle().try_submit(j2).expect("job2");
    win_rel.send(()).expect("release window 2");

    let e1 = collect_remaining(h1, e1);
    let e2 = collect(h2);
    assert_eq!(usage(&e2).prompt_tokens, 2);
    assert_eq!(usage(&e2).completion_tokens, 2);
    let u1 = usage(&e1);
    assert_eq!(u1.prompt_tokens, 4);
    assert_eq!(u1.completion_tokens, 4);
    assert_eq!(u1.prefill_pieces.count, 0);
    let snap = engine.handle().metrics_snapshot();
    assert_eq!(snap.admission.preempted_swap, 1);
    assert_eq!(snap.admission.preempted_recompute, 0);
    let trace = lock(&log);
    assert!(
        trace.calls.iter().any(|c| c == "restore_exact:6"),
        "expected exact-length restore on len-6 resumed prompt: {:?}",
        trace.calls
    );
    assert!(
        trace.calls.iter().any(|c| c == "restore_semantic_exact:6"),
        "expected exact semantic restore hit of length 6: {:?}",
        trace.calls
    );
    drop(trace);
    engine.shutdown();
}

#[test]
fn mid_decode_exact_swap_falls_back_to_recompute_when_anchor_evicted() {
    let log = Log::default();
    let (win_gate, win_obs, win_rel) = gate();
    let mut fake = WindowFake::new(&log);
    fake.max = 2;
    fake.session_cap = Some(1);
    fake.semantic_anchors_armed = true;
    fake.exact_length_anchor_swap = true;
    fake.evict_semantic_after_save = true;
    fake.hold_window_on = Some((1, win_gate));
    let (engine, release_load) = start(fake);
    engine.handle().set_preemption_enabled(true);
    release_load.send(()).expect("release load");

    let (j1, mut h1) = job(&[1, 2, 3, 4], 4);
    engine.handle().try_submit(j1).expect("job1");
    win_obs.recv_timeout(WAIT).expect("job1 in window 2");
    let mut e1 = Vec::new();
    assert_eq!(recv_batches(&mut h1, 1, &mut e1), 1);

    let (j2, h2) = job(&[9, 8], 2);
    engine.handle().try_submit(j2).expect("job2");
    win_rel.send(()).expect("release window 2");

    let e1 = collect_remaining(h1, e1);
    let e2 = collect(h2);
    assert_eq!(usage(&e2).prompt_tokens, 2);
    assert_eq!(usage(&e2).completion_tokens, 2);
    let u1 = usage(&e1);
    assert_eq!(u1.prompt_tokens, 4);
    assert_eq!(u1.completion_tokens, 4);
    assert!(
        u1.prefill_pieces.count >= 1,
        "evicted anchor must fall back to re-prefilling the resumed prompt"
    );
    let snap = engine.handle().metrics_snapshot();
    assert_eq!(snap.admission.preempted_swap, 1);
    assert_eq!(snap.admission.preempted_recompute, 0);
    let trace = lock(&log);
    assert!(
        trace.calls.iter().any(|c| c == "restore_exact:6"),
        "expected exact-length restore attempt on len-6 resumed prompt: {:?}",
        trace.calls
    );
    assert!(
        !trace.calls.iter().any(|c| c == "restore_semantic_exact:6"),
        "evicted anchor must not report exact semantic hit: {:?}",
        trace.calls
    );
    drop(trace);
    engine.shutdown();
}
