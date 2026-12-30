//! The batch worker: up to `max_seqs` sessions on the engine thread, one decode window per tick.
//! No model or adapter is cloned.
//! A failed window discards its sessions, including any consumed pending tokens.
//! Output uses the job channel's reserved terminal slot and never waits for a receiver.
//!
//! Sessions live in a pool. A session that leaves its slot normally (finished, cancelled, refused
//! before its feed) goes back to the pool. The setup of the next job resets it. `new_session` runs
//! only for an empty pool. The slot count bounds the pool, so an engine holds at most `max_seqs`
//! sessions. A session of a failed window is dropped, because its state cannot be trusted.

use super::{
    ActiveJob, EngineState, Message, PromptPlan, QueueTicket, Shared, cancel_unstarted, classified,
    drain, engine_error, evict_for_retry, injected_fault, lock, prefill_save_points, prompt_tokens,
    reject, span, sync_prefix_catalog,
};
use crate::EngError;
use crate::family::executor::ExecutorOps;
use crate::family::session::SaveKind;
use crate::family::session_park::{AnchorKind, ParkReason, SessionParkReport};
use crate::sched::admission::{
    PreemptAction, PreemptCandidate, PreemptDecision, select_preemption_victim,
};
use crate::sched::job::{
    Job, JobEvent, JobState, JobUsage, PreemptResumeState, PrefillPieces, QUEUE_CAPACITY, ScoreJob,
    send_cancelled_with_resume, send_data, send_terminal,
};
use crate::tokenizer::{DecodeBatch, DecodeFinish};
use std::collections::VecDeque;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::{Receiver, RecvTimeoutError};
use std::time::{Duration, Instant};
use tokio::sync::oneshot;

struct PendingCassette {
    op: crate::family::step::cassette::CassetteSelectOp,
    on_invalidate: Option<Box<dyn FnOnce() + Send>>,
    reply: oneshot::Sender<crate::family::step::cassette::CassetteApplyOutcome>,
}

struct CassetteQuiesceView<'a, S> {
    slots: &'a [Slot<S>],
    h2d_restoring: &'a Option<H2dRestoring<S>>,
    disk_promoting: &'a [DiskPromoting],
    disk_wait_queue: &'a VecDeque<DiskPromoting>,
    coalesce_waiting: &'a [CoalesceWaiting],
}

fn has_in_flight_cassette_blockers<S>(view: &CassetteQuiesceView<'_, S>) -> bool {
    !view.slots.is_empty()
        || view.h2d_restoring.is_some()
        || !view.disk_promoting.is_empty()
        || !view.disk_wait_queue.is_empty()
        || !view.coalesce_waiting.is_empty()
}

fn maybe_run_pending_cassette<E: ExecutorOps>(
    executor: &mut E,
    pool: &mut Pool<'_, E::Session>,
    shared: &Shared,
    pending_cassette: &mut Option<PendingCassette>,
    view: &CassetteQuiesceView<'_, E::Session>,
) {
    if pending_cassette.is_some()
        && !has_in_flight_cassette_blockers(view)
        && let Some(pending) = pending_cassette.take()
    {
        run_cassette_and_reply(executor, pool, shared, pending);
    }
}

fn run_cassette_and_reply<E: ExecutorOps>(
    executor: &mut E,
    pool: &mut Pool<'_, E::Session>,
    shared: &Shared,
    pending: PendingCassette,
) {
    let PendingCassette {
        op,
        on_invalidate,
        reply,
    } = pending;
    if shared.state() == EngineState::NativeFailed || shared.stop.load(Ordering::SeqCst) {
        let _ = reply.send(crate::family::step::cassette::CassetteApplyOutcome {
            result: Err(EngError::BadRequest(
                "engine unavailable for cassette switch".into(),
            )),
            invalidated: false,
            active_after: false,
            generation_after: 0,
        });
        return;
    }
    let mut outcome = executor.apply_cassette(&op);
    if outcome.invalidated {
        pool.free.truncate(1);
        if let Some(entry) = pool.free.first_mut()
            && let Err(reset_err) = executor.reset(&mut entry.session)
            && outcome.result.is_ok()
        {
            outcome.result = Err(reset_err);
        }
        sync_prefix_catalog(shared, executor);
        if let Some(cb) = on_invalidate {
            cb();
        }
    }
    let _ = reply.send(outcome);
}

struct Slot<S> {
    slot_id: u64,
    session: S,
    job: Job,
    /// Effective cache isolation scope combining tenant scope and non-default steering bits.
    cache_scope: Option<Arc<str>>,
    cursor: usize,
    points: VecDeque<(usize, SaveKind)>,
    /// Deferred prefix save point waiting for its own tick. This keeps synchronous D2H snapshot
    /// export from stacking on top of a prefill piece while active decoders are waiting on ITL.
    pending_save: Option<(usize, SaveKind)>,
    usage: JobUsage,
    ready: bool,
    finished: bool,
    /// The finish status of the last batch this slot emitted: the pending-generation kind of
    /// the state contract at a normal end. `None` until a batch carries one.
    finish: Option<DecodeFinish>,
    slow: bool,
    /// Keep attempted work across prefill retries. Publish once the slot becomes ready.
    prefill_bank: Option<crate::sched::job::PrefillBankReport>,
    /// Whether the eviction restart already ran for this slot: a restarted slot saves nothing.
    /// Later denials are NOT final by that alone: they evict one more entry and restart again.
    /// A denial is final only through `exhausted_restart` below, the classify gate, or a
    /// failing rebuild.
    retried: bool,
    /// Whether the store was already EXHAUSTED for this slot and the unclassified no-save restart
    /// was taken anyway. A persistent denial that no eviction has relieved since must not restart
    /// again. The next exhausted denial classifies regardless of the ceiling, exactly one bounded
    /// recovery. Any successful eviction resets it, so contention that frees entries keeps its
    /// sized restarts.
    exhausted_restart: bool,
    /// RAII SLO prefill/in-flight reservation. Dropping the slot releases all reserved tokens.
    reserve: crate::sched::slo::PrefillReserve,
    /// Generated tokens committed while `FIFI_SCHED_PREEMPTION` is active, for lossless resume.
    emitted_tokens: Vec<u32>,
    /// Ends the request's sampler lifetime at the departure of the slot, however the request ended.
    sampler: crate::family::mem::alloc_sampler::RequestScope,
}

impl<S> Slot<S> {
    fn can_start_decode(&self) -> bool {
        self.cursor == self.job.prompt.len()
            && self.pending_save.is_none()
            && !self.job.generation.cancel.load(Ordering::SeqCst)
    }
}

/// What the ticks of the batch worker did. The counters only grow. A reader takes a snapshot
/// and subtracts.
#[derive(Default)]
pub(super) struct TickCounters {
    /// Ticks that reached the decode step, whether or not a window ran.
    ticks: AtomicU64,
    /// Windows handed to the executor.
    windows: AtomicU64,
    /// Rows of those windows: one per ready slot.
    decode_rows: AtomicU64,
    /// The widest window.
    max_window: AtomicU64,
    /// Prompt rows fed by prefill pieces.
    prefill_rows: AtomicU64,
    /// Nanoseconds inside executor calls (prefill pieces, windows, `after_emit`).
    executor_ns: AtomicU64,
    /// Nanoseconds of tick time outside executor calls: planning, sampling bookkeeping,
    /// channel sends.
    host_ns: AtomicU64,
    /// Sessions the executor allocated for the pool.
    sessions_created: AtomicU64,
    /// Jobs that took a pooled session that had served a job before.
    sessions_reused: AtomicU64,
    /// Sessions released because the engine sat idle.
    sessions_trimmed: AtomicU64,
    /// Finished sessions released at once because the executor keeps only one.
    sessions_dropped: AtomicU64,
    /// Coalesced followers that restored a prefix checkpointed by an in-flight cold leader.
    coalesced_followers: AtomicU64,
    /// Prompt tokens restored by coalesced followers instead of redundantly prefilled.
    coalesced_tokens_saved: AtomicU64,
    /// Coalesced followers released early because their leader cancelled, failed, retried, or
    /// declined saving the checkpoint.
    coalesced_leader_fallbacks: AtomicU64,
}

/// A copy of the counters at one moment.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct TickSnapshot {
    pub(crate) ticks: u64,
    pub(crate) windows: u64,
    pub(crate) decode_rows: u64,
    pub(crate) max_window: u64,
    pub(crate) prefill_rows: u64,
    pub(crate) executor_ns: u64,
    pub(crate) host_ns: u64,
    pub(crate) sessions_created: u64,
    pub(crate) sessions_reused: u64,
    pub(crate) sessions_trimmed: u64,
    pub(crate) sessions_dropped: u64,
    pub(crate) coalesced_followers: u64,
    pub(crate) coalesced_tokens_saved: u64,
    pub(crate) coalesced_leader_fallbacks: u64,
}

impl TickCounters {
    pub(super) fn snapshot(&self) -> TickSnapshot {
        let read = |counter: &AtomicU64| counter.load(Ordering::Relaxed);
        TickSnapshot {
            ticks: read(&self.ticks),
            windows: read(&self.windows),
            decode_rows: read(&self.decode_rows),
            max_window: read(&self.max_window),
            prefill_rows: read(&self.prefill_rows),
            executor_ns: read(&self.executor_ns),
            host_ns: read(&self.host_ns),
            sessions_created: read(&self.sessions_created),
            sessions_reused: read(&self.sessions_reused),
            sessions_trimmed: read(&self.sessions_trimmed),
            sessions_dropped: read(&self.sessions_dropped),
            coalesced_followers: read(&self.coalesced_followers),
            coalesced_tokens_saved: read(&self.coalesced_tokens_saved),
            coalesced_leader_fallbacks: read(&self.coalesced_leader_fallbacks),
        }
    }

    fn add(counter: &AtomicU64, amount: u64) {
        counter.fetch_add(amount, Ordering::Relaxed);
    }

    fn nanos(duration: Duration) -> u64 {
        u64::try_from(duration.as_nanos()).unwrap_or(u64::MAX)
    }
}

/// Times one tick from the end of admission to the end of the loop body, however the body exits. It
/// splits the time into executor calls and the rest.
struct TickTimer<'a> {
    counters: &'a TickCounters,
    started: Instant,
    executor: Duration,
}

impl<'a> TickTimer<'a> {
    fn new(counters: &'a TickCounters) -> Self {
        Self {
            counters,
            started: Instant::now(),
            executor: Duration::ZERO,
        }
    }

    fn executor_call(&mut self, since: Instant) {
        self.executor += since.elapsed();
    }
}

impl Drop for TickTimer<'_> {
    fn drop(&mut self) {
        let host = self.started.elapsed().saturating_sub(self.executor);
        TickCounters::add(
            &self.counters.executor_ns,
            TickCounters::nanos(self.executor),
        );
        TickCounters::add(&self.counters.host_ns, TickCounters::nanos(host));
    }
}

/// The sessions that no slot holds. `setup_slot` resets each one as a job takes it. A session that
/// has served a job is `used`. The seed the executor built at start is not, so taking it is not
/// counted as a reuse. Each carries the time it went idle, so the pool can release the sessions
/// that have idled longest.
struct Pool<'a, S> {
    free: Vec<PooledSession<S>>,
    counters: &'a TickCounters,
    /// How long a pooled session may idle before it is released. `None` keeps every session.
    idle_trim: Option<Duration>,
}

struct PooledSession<S> {
    session: S,
    used: bool,
    idle_since: Instant,
}

impl<'a, S> Pool<'a, S> {
    fn new(first: S, counters: &'a TickCounters, idle_trim: Option<Duration>) -> Self {
        Self {
            free: vec![PooledSession {
                session: first,
                used: false,
                idle_since: Instant::now(),
            }],
            counters,
            idle_trim,
        }
    }

    fn take(&mut self) -> Option<S> {
        let pooled = self.free.pop()?;
        if pooled.used {
            TickCounters::add(&self.counters.sessions_reused, 1);
        }
        Some(pooled.session)
    }

    /// Takes a finished session back. An executor that has not opted into the trim keeps one
    /// session. It releases every finished session beyond it at once, as the worker did before
    /// it pooled sessions. Thus a burst does not leave its sessions allocated for the life of
    /// the engine.
    fn give(&mut self, session: S) {
        if self.idle_trim.is_none() && !self.free.is_empty() {
            TickCounters::add(&self.counters.sessions_dropped, 1);
            return;
        }
        self.give_at(session, Instant::now());
    }

    fn give_at(&mut self, session: S, idle_since: Instant) {
        self.free.push(PooledSession {
            session,
            used: true,
            idle_since,
        });
    }

    /// Releases the pooled sessions that have idled for the trim interval, longest idle first,
    /// until `keep` pooled sessions would remain at most. An idle engine keeps one for its next
    /// request. An engine with a live slot keeps none that has idled that long. A session that has
    /// idled less than the interval stays.
    fn trim(&mut self, now: Instant, keep: usize) {
        let Some(interval) = self.idle_trim else {
            return;
        };
        let mut released = 0u64;
        while self.free.len() > keep {
            let oldest = self
                .free
                .iter()
                .enumerate()
                .min_by_key(|(_, pooled)| pooled.idle_since)
                .map(|(index, _)| index);
            match oldest {
                Some(index)
                    if now.saturating_duration_since(self.free[index].idle_since) >= interval =>
                {
                    self.free.swap_remove(index);
                    released += 1;
                }
                _ => break,
            }
        }
        TickCounters::add(&self.counters.sessions_trimmed, released);
    }
}

/// How long a job that capacity refused waits before it asks again while every slot stays live.
/// Memory can come back without a slot freeing (another process lets go), and a cancel by the
/// client is noticed within the same interval.
const WAIT_RETRY: Duration = Duration::from_secs(1);

/// A job that capacity refused while other slots were live. It keeps its queue ticket, so the
/// `queued` figure of `/v1/system` still counts it while it waits.
struct Waiting {
    job: Job,
    ticket: QueueTicket,
    reserve: crate::sched::slo::PrefillReserve,
    /// The live slots at the refusal: the job asks again as soon as fewer are live.
    live: usize,
    /// The time of its next timed retry.
    retry_at: Instant,
}

/// A job whose NVMe prefix is being read and verified off-thread (or waiting for a bounded
/// background disk reader slot). This keeps disk I/O off the active decode loop without holding GPU
/// VRAM yet.
struct DiskPromoting {
    promote_id: u64,
    job: Job,
    ticket: QueueTicket,
    reserve: crate::sched::slo::PrefillReserve,
}

/// A job whose promoted prefix snapshot is streaming H2D into its inactive device buffers on a
/// dedicated CUDA copy stream in bounded per-tick slices. Other sessions keep decoding meanwhile.
struct H2dRestoring<S> {
    slot: Slot<S>,
    ticket: QueueTicket,
    reserve: crate::sched::slo::PrefillReserve,
    restored: usize,
    restore_started: Instant,
    from_coalesce: bool,
}

/// An incoming cold job waiting for an active prefilling leader (`leader_id`) to checkpoint the
/// common `shared_len`-token prefix into `PrefixStore`. Thus this follower can restore it instead
/// of redundantly prefilling those tokens.
struct CoalesceWaiting {
    leader_id: u64,
    shared_len: usize,
    job: Job,
    ticket: QueueTicket,
    reserve: crate::sched::slo::PrefillReserve,
}

/// A coalesced follower woken by its leader's checkpoint (or released early as a fallback after its
/// leader cancelled/failed/retried/skipped saving) and ready for immediate admission.
struct CoalesceReady {
    job: Job,
    ticket: QueueTicket,
    reserve: crate::sched::slo::PrefillReserve,
    was_fallback: bool,
}

/// Wakes followers waiting on `leader_id` for checkpoints up to `saved_at`. For a false `saved_ok`
/// (the store declined to save the checkpoint), the function releases followers immediately as
/// fallbacks so they never stall.
fn wake_coalesce_waiters(
    leader_id: u64,
    saved_at: usize,
    saved_ok: bool,
    coalesce_waiting: &mut Vec<CoalesceWaiting>,
    coalesce_ready: &mut VecDeque<CoalesceReady>,
    ticks: &TickCounters,
) {
    let mut idx = 0;
    while idx < coalesce_waiting.len() {
        if coalesce_waiting[idx].leader_id == leader_id
            && coalesce_waiting[idx].shared_len <= saved_at
        {
            let waiter = coalesce_waiting.remove(idx);
            if !saved_ok {
                TickCounters::add(&ticks.coalesced_leader_fallbacks, 1);
            }
            coalesce_ready.push_back(CoalesceReady {
                job: waiter.job,
                ticket: waiter.ticket,
                reserve: waiter.reserve,
                was_fallback: !saved_ok,
            });
        } else {
            idx += 1;
        }
    }
}

/// Invariant guard: releases any coalesced follower whose leader left `slots`, entered decode
/// (`ready`), was retried (`retried`), was cancelled, or already moved past `shared_len` without a
/// matching `pending_save`. Guarantees no follower can ever hang on any leader exit path.
fn reconcile_coalesce_waiters<S>(
    slots: &[Slot<S>],
    coalesce_waiting: &mut Vec<CoalesceWaiting>,
    coalesce_ready: &mut VecDeque<CoalesceReady>,
    ticks: &TickCounters,
) {
    let mut idx = 0;
    while idx < coalesce_waiting.len() {
        let leader_alive = slots
            .iter()
            .find(|slot| slot.slot_id == coalesce_waiting[idx].leader_id)
            .is_some_and(|leader| {
                !leader.ready
                    && !leader.retried
                    && !leader.job.generation.cancel.load(Ordering::SeqCst)
                    && (leader.cursor < coalesce_waiting[idx].shared_len
                        || leader
                            .pending_save
                            .is_some_and(|(at, _)| at == coalesce_waiting[idx].shared_len))
            });
        if !leader_alive {
            let waiter = coalesce_waiting.remove(idx);
            TickCounters::add(&ticks.coalesced_leader_fallbacks, 1);
            coalesce_ready.push_back(CoalesceReady {
                job: waiter.job,
                ticket: waiter.ticket,
                reserve: waiter.reserve,
                was_fallback: true,
            });
        } else {
            idx += 1;
        }
    }
}

/// How many 8 MiB pinned staging chunks one concurrent-decode tick submits to the copy stream
/// while other streams are actively decoding (`2 * 8 MiB = 16 MiB` ≈ `< 1.5 ms` CPU work).
const CONCURRENT_H2D_CHUNKS_PER_TICK: usize = 2;

/// Short idle poll interval while no slot is decoding yet but an off-thread disk promotion or async
/// H2D transfer is in flight. This keeps solo TTFT within `<= 1 ms` of completion.
const ASYNC_RESTORE_IDLE_POLL: Duration = Duration::from_millis(1);

/// Reports one job's failure under the job's span. The event names no prompt, reply or token
/// id, and a disabled span costs one callsite check.
fn job_failed(span: &tracing::Span, stage: &'static str) {
    let _guard = span.enter();
    tracing::warn!(target: crate::sched::worker::JOB_TARGET, stage = stage, "job failed");
}

/// Reports one job's cancellation under the job's span.
fn job_cancelled(span: &tracing::Span, stage: &'static str) {
    let _guard = span.enter();
    tracing::info!(target: crate::sched::worker::JOB_TARGET, stage = stage, "job cancelled");
}

/// Reports one job's finish under the job's span.
fn job_finished(span: &tracing::Span, outcome: &str) {
    let _guard = span.enter();
    tracing::info!(target: crate::sched::worker::JOB_TARGET, outcome = outcome, "job finished");
}

fn register(shared: &Shared, job: &Job) {
    lock(&shared.active).push(ActiveJob {
        cancel: Arc::clone(&job.generation.cancel),
        events: job.events.clone(),
        span: job.span.clone(),
    });
    // Register first, then read stop, matching shutdown's store-then-scan order.
    if shared.stop.load(Ordering::SeqCst) {
        job.generation.cancel.store(true, Ordering::SeqCst);
    }
}

fn unregister(shared: &Shared, job: &Job) {
    unregister_cancel(shared, &job.generation.cancel);
}

fn unregister_cancel(shared: &Shared, cancel: &Arc<std::sync::atomic::AtomicBool>) {
    lock(&shared.active).retain(|entry| !Arc::ptr_eq(&entry.cancel, cancel));
}

fn copy_error(error: &EngError) -> EngError {
    match error {
        EngError::ModelOutput(message) => EngError::ModelOutput(message.clone()),
        EngError::Checkpoint(message) => EngError::Checkpoint(message.clone()),
        EngError::BadRequest(message) => EngError::BadRequest(message.clone()),
        EngError::MemoryPlan(message) => EngError::MemoryPlan(message.clone()),
        EngError::ContextLimit(message) => EngError::ContextLimit(message.clone()),
        EngError::PromptTooLong {
            prompt_tokens,
            limit_tokens,
        } => EngError::PromptTooLong {
            prompt_tokens: *prompt_tokens,
            limit_tokens: *limit_tokens,
        },
        EngError::Backend { operation, message } => EngError::Backend {
            operation,
            message: message.clone(),
        },
    }
}

/// No executor calls follow this transition, even for another active or queued job.
fn native_failed(shared: &Shared, jobs: &Receiver<Message>, error: &EngError) {
    shared.record_failure(super::EngineFailure::from_error(
        error,
        "runtime",
        format!("native failure: {}", error.describe()),
    ));
    shared.set_state(EngineState::NativeFailed);
    for job in lock(&shared.active).drain(..) {
        job.cancel.store(true, Ordering::SeqCst);
        send_terminal(&job.events, JobEvent::Error(copy_error(error)));
        job_failed(&job.span, "native");
    }
    drain(jobs, reject);
}

fn cancelled<S>(slot: &mut Slot<S>) {
    slot.job.generation.cancel.store(true, Ordering::SeqCst);
    // Finish the job's own incremental decoder without touching the executor on shutdown.
    match slot.job.generation.decoder.finish() {
        Ok(text) => {
            if send_data(
                &slot.job.events,
                JobEvent::Batch(DecodeBatch {
                    tokens: Vec::new(),
                    text,
                    finish: Some(DecodeFinish::Cancelled),
                }),
            ) {
                send_terminal(&slot.job.events, JobEvent::Finished(slot.usage.clone()));
                job_finished(&slot.job.span, "cancelled");
            }
        }
        Err(error) => {
            send_terminal(&slot.job.events, JobEvent::Error(error));
            job_failed(&slot.job.span, "shutdown");
        }
    }
}

fn park_and_give<E: ExecutorOps>(
    executor: &mut E,
    pool: &mut Pool<'_, E::Session>,
    mut session: E::Session,
    reason: ParkReason,
    cancel: &AtomicBool,
    tenant_scope: Option<&str>,
) {
    executor.set_tenant_scope(tenant_scope);
    let _ = executor.park_idle_session(&mut session, reason, cancel);
    pool.give(session);
}

fn remove_cancelled<E: ExecutorOps>(
    executor: &mut E,
    slots: &mut Vec<Slot<E::Session>>,
    index: usize,
    shared: &Shared,
    pool: &mut Pool<'_, E::Session>,
) -> bool {
    if !slots[index].job.generation.cancel.load(Ordering::SeqCst) {
        return false;
    }
    let mut slot = slots.remove(index);
    cancelled(&mut slot);
    unregister(shared, &slot.job);
    park_and_give(
        executor,
        pool,
        slot.session,
        ParkReason::Cancelled,
        &slot.job.generation.cancel,
        slot.cache_scope.as_deref(),
    );
    true
}

/// Finalizes a slot's boundary, save points, cursor, and usage after either synchronous or
/// asynchronous prefix restoration completes.
#[allow(clippy::too_many_arguments)]
fn finish_slot_after_restore<E: ExecutorOps>(
    executor: &mut E,
    slot: &mut Slot<E::Session>,
    restored: usize,
    restore_elapsed: Duration,
    h2d_only: bool,
    concurrent_decode: bool,
    prefix: Option<crate::sched::job::PrefixReport>,
    prefill_chunk: usize,
    shared: &Shared,
    allow_exact: bool,
) -> Result<(), EngError> {
    if restored > 0 {
        let is_disk = prefix
            .as_ref()
            .is_some_and(|p| p.tier.source == crate::sched::job::PrefixSource::Disk);
        if h2d_only {
            let bytes = prefix.as_ref().map_or(0, |p| p.tier.disk_bytes);
            shared.slo.record_prefix_restore_sample_bytes(
                restored,
                bytes,
                restore_elapsed,
                concurrent_decode,
            );
        } else if !is_disk {
            shared
                .slo
                .record_prefix_restore_sample(restored, restore_elapsed);
        }
    }
    sync_prefix_catalog(shared, executor);
    if restored > slot.job.prompt.len() || (!allow_exact && restored == slot.job.prompt.len()) {
        return Err(EngError::BadRequest(
            "restored prefix covers the whole prompt".to_string(),
        ));
    }
    executor.boundary(&mut slot.session);
    let plan = PromptPlan {
        tokens: &slot.job.prompt,
        boundary: slot.job.prefix_boundary,
        root: slot.job.root_boundary,
    };
    slot.points = if slot.retried || restored == slot.job.prompt.len() {
        // Eviction restarts omit saves so a snapshot cannot starve the prefill tail;
        // exact-length swap restores have no remaining prefill tail to checkpoint.
        VecDeque::new()
    } else {
        prefill_save_points(
            &plan,
            restored,
            super::effective_prefix_limits(executor),
            super::request_prefill_chunk(executor, &slot.session, prefill_chunk),
            super::block_spacing(executor.prefix_block_spacing(), plan.boundary),
            executor.aligned_tip_checkpoint_piece(),
        )
        .into()
    };
    if let Some(resume) = &slot.job.resume {
        slot.usage.prompt_tokens = resume.original_prompt_tokens;
        slot.usage.completion_tokens = resume.prior_completion_tokens;
        slot.usage.first_token_margin = resume.prior_first_token_margin;
        slot.usage.reused_tokens = u32::try_from(restored)
            .unwrap_or(u32::MAX)
            .min(resume.original_prompt_tokens);
    } else {
        slot.usage.prompt_tokens = prompt_tokens(&slot.job.prompt);
        slot.usage.reused_tokens = u32::try_from(restored).unwrap_or(u32::MAX);
    }
    slot.usage.prefix = prefix;
    // A restart re-feeds from the cursor, so the piece count keeps only the run that
    // served the prompt, never the aborted attempt's pieces (mirrors the single worker).
    slot.usage.prefill_pieces = PrefillPieces::default();
    slot.pending_save = None;
    slot.cursor = restored;
    slot.ready = false;
    Ok(())
}

/// Rebuilds a slot's prefill state from a reset session: restore, boundary, save points, cursor,
/// and usage. A prefill piece that was denied leaves the session partially fed (the pending token
/// taken, earlier split parts published). For that reason the eviction restart must rebuild the
/// slot the way `admit` built it, never re-feed the failed piece.
fn setup_slot<E: ExecutorOps>(
    executor: &mut E,
    slot: &mut Slot<E::Session>,
    prefill_chunk: usize,
    shared: &Shared,
) -> Result<(), EngError> {
    let _ = setup_slot_inner(executor, slot, prefill_chunk, shared, false)?;
    Ok(())
}

/// Returns `Ok(Some((restored, started)))` after an incremental copy-stream H2D restore has been
/// started on `slot.session` (and `slot.usage.prefix` already holds the captured restore report).
/// Returns `Ok(None)` after synchronous setup has completed.
fn setup_slot_inner<E: ExecutorOps>(
    executor: &mut E,
    slot: &mut Slot<E::Session>,
    prefill_chunk: usize,
    shared: &Shared,
    allow_async_h2d: bool,
) -> Result<Option<(usize, Instant)>, EngError> {
    let restore_started = Instant::now();
    executor.set_tenant_scope(slot.cache_scope.as_deref());
    executor.reset_for_request(
        &mut slot.session,
        slot.job.prompt.len(),
        slot.job.generation.remaining_tokens(),
        slot.job.prefix_boundary.is_some(),
    )?;
    executor.set_reasoning_effort(&mut slot.session, slot.job.reasoning_effort)?;
    let allow_async_h2d = allow_async_h2d && !slot.job.resume.as_ref().is_some_and(|r| r.swapped);
    if allow_async_h2d
        && slot.job.prefix_boundary.is_some()
        && let Some(restored) = executor.begin_async_h2d_restore(
            &mut slot.session,
            &slot.job.prompt,
            slot.job.prefix_boundary,
        )?
    {
        // Capture this request's restore report immediately before other slots overwrite it.
        slot.usage.prefix = executor.prefix_report();
        return Ok(Some((restored, restore_started)));
    }
    let resume_limit = slot
        .job
        .resume
        .is_some()
        .then(|| slot.job.prompt.len().saturating_sub(1));
    let mut allow_exact = false;
    let restored = if slot.job.resume.as_ref().is_some_and(|r| r.swapped)
        && executor.semantic_anchors_armed()
    {
        if executor.supports_exact_length_anchor_swap() {
            allow_exact = true;
            executor.restore_prefix_exact_or_under(&mut slot.session, &slot.job.prompt)?
        } else {
            let limit = resume_limit.unwrap_or_else(|| slot.job.prompt.len().saturating_sub(1));
            executor.restore_prefix_under(&mut slot.session, &slot.job.prompt, limit)?
        }
    } else if let Some(tip) = slot.job.prefix_boundary {
        let tip = tip.min(resume_limit.unwrap_or(usize::MAX));
        executor.restore_prefix_under(&mut slot.session, &slot.job.prompt, tip)?
    } else if executor.session_parking_armed() || executor.semantic_anchors_armed() {
        if let Some(limit) = resume_limit {
            executor.restore_prefix_under(&mut slot.session, &slot.job.prompt, limit)?
        } else {
            executor.restore_prefix(&mut slot.session, &slot.job.prompt)?
        }
    } else {
        0
    };
    let restore_elapsed = restore_started.elapsed();
    // Restore reporting belongs to this job. Another slot can reset or restore next.
    let prefix = executor.prefix_report();
    finish_slot_after_restore(
        executor,
        slot,
        restored,
        restore_elapsed,
        false,
        false,
        prefix,
        prefill_chunk,
        shared,
        allow_exact,
    )?;
    Ok(None)
}

enum BuiltSlot<S> {
    Ready(Slot<S>),
    AsyncH2d {
        slot: Slot<S>,
        restored: usize,
        restore_started: Instant,
    },
}

/// Builds a slot for `job`, returning the job on every error so the caller can retry or
/// report it.
fn build_slot<E: ExecutorOps>(
    executor: &mut E,
    pool: &mut Pool<'_, E::Session>,
    job: Job,
    prefill_chunk: usize,
    shared: &Shared,
    allow_async_h2d: bool,
) -> Result<BuiltSlot<E::Session>, (EngError, Box<Job>)> {
    if let Err(error) = executor.check_prompt(job.prompt.len()) {
        return Err((error, Box::new(job)));
    }
    let cache_scope = match super::effective_cache_scope(
        executor,
        job.tenant_scope.as_deref(),
        job.reasoning_effort,
    ) {
        Ok(Some(std::borrow::Cow::Borrowed(_))) => job.tenant_scope.clone(),
        Ok(Some(std::borrow::Cow::Owned(owned))) => Some(Arc::from(owned)),
        Ok(None) => None,
        Err(error) => return Err((error, Box::new(job))),
    };
    let session = match pool.take() {
        Some(session) => session,
        None => match executor.new_session() {
            Ok(session) => {
                TickCounters::add(&pool.counters.sessions_created, 1);
                session
            }
            Err(error) => return Err((error, Box::new(job))),
        },
    };
    let (emitted_tokens, retried) = match &job.resume {
        Some(resume) => (resume.emitted_tokens.clone(), true),
        None => (Vec::new(), false),
    };
    let mut slot = Slot {
        slot_id: 0,
        session,
        job,
        cache_scope,
        sampler: crate::family::mem::alloc_sampler::request_scope(),
        cursor: 0,
        points: VecDeque::new(),
        pending_save: None,
        usage: JobUsage {
            prompt_tokens: 0,
            completion_tokens: 0,
            reused_tokens: 0,
            prefix: None,
            prefill_bank: None,
            dormant: None,
            prefill_pieces: PrefillPieces::default(),
            first_token_margin: None,
            session_park: None,
            layer_visits: None,
        },
        ready: false,
        finished: false,
        finish: None,
        slow: false,
        prefill_bank: None,
        retried,
        exhausted_restart: false,
        reserve: crate::sched::slo::PrefillReserve::disabled(),
        emitted_tokens,
    };
    match setup_slot_inner(executor, &mut slot, prefill_chunk, shared, allow_async_h2d) {
        Ok(None) => Ok(BuiltSlot::Ready(slot)),
        Ok(Some((restored, restore_started))) => Ok(BuiltSlot::AsyncH2d {
            slot,
            restored,
            restore_started,
        }),
        Err(error) => {
            // A session whose reset or restore failed is not trusted again: it is dropped, and
            // the pool allocates a fresh one when it is next empty.
            drop(slot.session);
            Err((error, Box::new(slot.job)))
        }
    }
}

fn admit<E: ExecutorOps>(
    executor: &mut E,
    pool: &mut Pool<'_, E::Session>,
    mut job: Job,
    prefill_chunk: usize,
    shared: &Shared,
    allow_async_h2d: bool,
) -> Result<BuiltSlot<E::Session>, (EngError, Box<Job>)> {
    match build_slot(executor, pool, job, prefill_chunk, shared, allow_async_h2d) {
        Ok(built) => Ok(built),
        Err((EngError::MemoryPlan(message), job_back))
            if !executor.eviction_frees_session_memory() =>
        {
            // The sessions and the prefix entries do not share memory: the denial stands.
            Err((EngError::MemoryPlan(message), job_back))
        }
        Err((EngError::MemoryPlan(message), job_back)) => {
            if !evict_for_retry(
                executor,
                None,
                &job_back.prompt,
                &job_back.generation.cancel,
            ) {
                return Err((EngError::MemoryPlan(message), job_back));
            }
            sync_prefix_catalog(shared, executor);
            job = *job_back;
            let mut retried = build_slot(executor, pool, job, prefill_chunk, shared, false);
            loop {
                match retried {
                    Ok(BuiltSlot::Ready(slot)) => {
                        return Ok(BuiltSlot::Ready(Slot {
                            retried: true,
                            points: VecDeque::new(),
                            ..slot
                        }));
                    }
                    Ok(BuiltSlot::AsyncH2d {
                        slot,
                        restored,
                        restore_started,
                    }) => {
                        return Ok(BuiltSlot::AsyncH2d {
                            slot: Slot {
                                retried: true,
                                points: VecDeque::new(),
                                ..slot
                            },
                            restored,
                            restore_started,
                        });
                    }
                    Err((EngError::MemoryPlan(message), back)) => {
                        if !evict_for_retry(executor, None, &back.prompt, &back.generation.cancel) {
                            return Err((EngError::MemoryPlan(message), back));
                        }
                        sync_prefix_catalog(shared, executor);
                        retried = build_slot(executor, pool, *back, prefill_chunk, shared, false);
                    }
                    Err(failed) => return Err(failed),
                }
            }
        }
        Err(failed) => Err(failed),
    }
}

fn refresh_report<E: ExecutorOps>(executor: &E, slot: &mut Slot<E::Session>) {
    // Refresh storage totals, never the restore facts that another slot may have changed.
    if let (Some(report), Some(now)) = (&mut slot.usage.prefix, executor.prefix_report()) {
        report.entries = now.entries;
        report.bytes = now.bytes;
    }
}

/// The rows of one prefill piece of a slot: the executor's planned piece, cut to the request's own
/// width and the engine's chunk. The piece is then cut to the next save point or the end of the
/// prompt. It depends on that prompt and its session only, never on the other slots of the tick.
/// Thus a prompt is fed the same pieces whatever shares its ticks.
fn piece_rows<E: ExecutorOps>(
    executor: &E,
    slot: &Slot<E::Session>,
    prefill_chunk: usize,
) -> Result<usize, EngError> {
    let prefill_chunk = super::request_prefill_chunk(executor, &slot.session, prefill_chunk);
    let rows = executor
        .prefill_piece()
        .unwrap_or(prefill_chunk)
        .min(prefill_chunk);
    if rows == 0 {
        return Err(EngError::BadRequest(
            "the executor planned a prefill piece of 0".to_string(),
        ));
    }
    let target = slot
        .points
        .front()
        .map_or(slot.job.prompt.len(), |point| point.0);
    Ok(rows.min(target.saturating_sub(slot.cursor)))
}

/// Feeds one whole piece of the slot, respecting the executor's piece limit and save points. With
/// `defer_save` true (active decoders are running under adaptive ITL protection), a save point
/// reached below `prompt.len()` is parked in `slot.pending_save`. It runs on the next tick instead
/// of stacking a synchronous D2H snapshot export on top of this tick's prefill piece.
fn prefill<E: ExecutorOps>(
    executor: &mut E,
    slot: &mut Slot<E::Session>,
    prefill_chunk: usize,
    shared: &Shared,
    defer_save: bool,
    coalesce_min_waiter: Option<usize>,
) -> Result<(Duration, Option<(usize, bool)>), EngError> {
    let rows = piece_rows(executor, slot, prefill_chunk)?;
    let end = slot.cursor + rows;
    let piece = span(&slot.job.prompt, slot.cursor, end)?;
    let before = executor.prefill_bank_report();
    crate::family::mem::alloc_sampler::phase("prefill");
    let pf_t0 = Instant::now();
    let result = executor.prefill(&mut slot.session, piece);
    let pf_elapsed = pf_t0.elapsed();
    if let Some(before) = before
        && let Some(after) = executor.prefill_bank_report()
    {
        slot.prefill_bank
            .get_or_insert_default()
            .add_delta(&before, &after);
    }
    result?;
    if let Some(report) = executor.layer_visit_report() {
        let visits = slot
            .usage
            .layer_visits
            .get_or_insert_with(|| Box::new(report));
        visits.replay_tokens = visits
            .replay_tokens
            .saturating_add(report.replay_visits as u64 * rows as u64);
    }
    slot.usage.prefill_pieces.count = slot.usage.prefill_pieces.count.saturating_add(1);
    slot.usage.prefill_pieces.max_rows = slot
        .usage
        .prefill_pieces
        .max_rows
        .max(u32::try_from(end - slot.cursor).unwrap_or(u32::MAX));
    slot.cursor = end;
    if slot.job.generation.cancel.load(Ordering::SeqCst) {
        refresh_report(executor, slot);
        return Ok((pf_elapsed, None));
    }
    let mut completed_save = None;
    if let Some((at, kind)) = slot.points.pop_front_if(|point| point.0 == end) {
        if defer_save && at < slot.job.prompt.len() {
            slot.pending_save = Some((at, kind));
            refresh_report(executor, slot);
            return Ok((pf_elapsed, None));
        }
        let span_toks = span(&slot.job.prompt, 0, at)?;
        executor.set_tenant_scope(slot.cache_scope.as_deref());
        let coalesce_save = coalesce_min_waiter.is_some_and(|min_at| at >= min_at);
        let saved = super::run_save_point(
            executor,
            &slot.session,
            span_toks,
            kind,
            slot.retried,
            &slot.job.generation.cancel,
            coalesce_save,
        )?;
        sync_prefix_catalog(shared, executor);
        completed_save = Some((at, saved));
    }
    refresh_report(executor, slot);
    if slot.cursor == slot.job.prompt.len() {
        if executor.semantic_anchors_armed() && !slot.retried && slot.job.prefix_boundary.is_none()
        {
            executor.set_tenant_scope(slot.cache_scope.as_deref());
            let _ = executor.save_semantic_anchor(
                &slot.session,
                &slot.job.prompt,
                AnchorKind::TurnPreThink,
                &slot.job.generation.cancel,
            )?;
            sync_prefix_catalog(shared, executor);
        }
        slot.usage.prefill_bank = slot.prefill_bank.take().map(Box::new);
        shared.update_moe_heat(executor.moe_heat_report());
        shared.update_moe_evict(executor.moe_evict_report());
    }
    Ok((pf_elapsed, completed_save))
}

/// Feeds up to `pieces` whole pieces of one slot's prompt. It stops as soon as the pieces are fed,
/// the prompt is whole, the slot is cancelled, or a deferred save point is parked. It also stops as
/// soon as a coalesced-waiter save point just completed, so waiters wake on the next tick without
/// waiting for the leader's suffix. A piece that feeds nothing also stops it.
fn prefill_pieces<E: ExecutorOps>(
    executor: &mut E,
    slot: &mut Slot<E::Session>,
    prefill_chunk: usize,
    pieces: usize,
    shared: &Shared,
    defer_save: bool,
    coalesce_min_waiter: Option<usize>,
) -> Result<(Duration, Vec<(usize, bool)>), EngError> {
    let has_coalesce_waiters = coalesce_min_waiter.is_some();
    let mut pure_pf = Duration::ZERO;
    let mut saves = Vec::new();
    for _ in 0..pieces {
        let before = slot.cursor;
        let (elapsed, saved) = prefill(
            executor,
            slot,
            prefill_chunk,
            shared,
            defer_save,
            coalesce_min_waiter,
        )?;
        pure_pf += elapsed;
        let woke =
            saved.is_some_and(|(at, _)| coalesce_min_waiter.is_some_and(|min_at| at >= min_at));
        if let Some(save) = saved {
            saves.push(save);
        }
        if slot.cursor == before
            || slot.cursor == slot.job.prompt.len()
            || slot.pending_save.is_some()
            || (woke && has_coalesce_waiters)
            || slot.job.generation.cancel.load(Ordering::SeqCst)
        {
            break;
        }
    }
    Ok((pure_pf, saves))
}

/// The whole pieces each cold slot feeds this tick, in slot order. `rows` is the tick's prompt row
/// budget and `piece` the engine's piece width. The budget buys `rows / piece` pieces, at least
/// one. The pieces are dealt one at a time across the cold slots starting at `turn`. Thus slots
/// take turns with fewer pieces than slots, and share them evenly otherwise. Without a prompt share
/// (`several` false) a slot takes at most one piece a tick. A piece is never cut to the budget:
/// what a prompt is fed does not depend on the other prompts of the tick.
fn piece_grants(cold: usize, rows: usize, piece: usize, turn: usize, several: bool) -> Vec<usize> {
    let mut total = (rows / piece.max(1)).max(1);
    if !several {
        total = total.min(cold);
    }
    let (each, extra) = (total / cold, total % cold);
    (0..cold)
        .map(|ordinal| each + usize::from((ordinal + cold - turn % cold) % cold < extra))
        .collect()
}

/// Removes only failed window rows. Their mutated generations and sessions cannot be replayed.
fn window_failed<S>(slots: &mut Vec<Slot<S>>, shared: &Shared, error: &EngError) {
    slots.retain(|slot| {
        if slot.ready {
            if !slot.slow {
                send_terminal(&slot.job.events, JobEvent::Error(copy_error(error)));
                job_failed(&slot.job.span, "window");
            }
            unregister(shared, &slot.job);
            false
        } else {
            true
        }
    });
}

/// Runs one scoring job on a pooled session. The caller guarantees that no decode slot is live. A
/// session comes from the idle pool where possible. A reset failure drops it instead of returning
/// an untrusted session to the pool.
fn dispatch_pooled_score<E: ExecutorOps>(
    executor: &mut E,
    pool: &mut Pool<'_, E::Session>,
    job: Job,
    score: ScoreJob,
    shared: &Shared,
) -> EngineState {
    let mut session = match pool.take() {
        Some(session) => session,
        None => match executor.new_session() {
            Ok(session) => session,
            Err(error) => {
                unregister(shared, &job);
                let _ = job
                    .state
                    .send(JobState::at_job_end(&job.generation.sampler, None, None));
                let _ = score.reply.send(Err(error.clone()));
                send_terminal(&job.events, JobEvent::Error(error));
                return EngineState::Ready;
            }
        },
    };
    let cancel = Arc::clone(&job.generation.cancel);
    shared.set_state(EngineState::Busy);
    executor.set_tenant_scope(job.tenant_scope.as_deref());
    let state = super::run_score_job(
        executor,
        &mut session,
        score,
        &job.generation,
        &job.events,
        job.state,
        shared,
    );
    unregister_cancel(shared, &cancel);
    if matches!(state, EngineState::Ready) {
        pool.give(session);
    }
    state
}

type QueuedJob = (Job, QueueTicket, crate::sched::slo::PrefillReserve);
type ScoreWaiter = QueuedJob;

fn cancel_score_waiter(shared: &Shared, (job, ticket, reserve): ScoreWaiter) {
    unregister(shared, &job);
    cancel_unstarted(job);
    drop(ticket);
    drop(reserve);
}

fn sweep_cancelled_scores(score_waiting: &mut VecDeque<ScoreWaiter>, shared: &Shared) {
    let mut sw_idx = 0;
    while sw_idx < score_waiting.len() {
        if score_waiting[sw_idx]
            .0
            .generation
            .cancel
            .load(Ordering::SeqCst)
        {
            let waiter = score_waiting.remove(sw_idx).expect("index in bounds");
            cancel_score_waiter(shared, waiter);
        } else {
            sw_idx += 1;
        }
    }
}

/// Runs queued pooled score jobs while no decode slot or async H2D restore is active.
/// Returns `None` after shutting down on `EngineState::NativeFailed`, or `Some(allow_decode_turn)`.
fn drain_ready_scores<E: ExecutorOps>(
    executor: &mut E,
    pool: &mut Pool<'_, E::Session>,
    score_waiting: &mut VecDeque<ScoreWaiter>,
    jobs: &Receiver<Message>,
    shared: &Shared,
) -> Option<bool> {
    let queued_scores = score_waiting.len();
    for _ in 0..queued_scores {
        let Some((mut job, ticket, reserve)) = score_waiting.pop_front() else {
            break;
        };
        if shared.stop.load(Ordering::SeqCst) || job.generation.cancel.load(Ordering::SeqCst) {
            cancel_score_waiter(shared, (job, ticket, reserve));
            continue;
        }
        let Some(score) = job.score.take() else {
            continue;
        };
        let state = dispatch_pooled_score(executor, pool, job, score, shared);
        drop(ticket);
        drop(reserve);
        if matches!(state, EngineState::NativeFailed) {
            shared.set_state(EngineState::NativeFailed);
            for waiter in score_waiting.drain(..) {
                cancel_score_waiter(shared, waiter);
            }
            drain(jobs, reject);
            return None;
        }
    }
    Some(!score_waiting.is_empty())
}

fn fail_h2d_restore<S>(
    h2d: H2dRestoring<S>,
    error: EngError,
    jobs: &Receiver<Message>,
    shared: &Shared,
) -> bool {
    if matches!(error, EngError::Backend { .. }) {
        native_failed(shared, jobs, &error);
        return true;
    }
    send_terminal(&h2d.slot.job.events, JobEvent::Error(error));
    job_failed(&h2d.slot.job.span, "restore");
    unregister(shared, &h2d.slot.job);
    drop(h2d.slot.session);
    drop(h2d.ticket);
    drop(h2d.reserve);
    false
}

/// Advances one incremental copy-stream H2D restore slice. Returns `None` on fatal backend error.
#[allow(clippy::too_many_arguments)]
fn step_h2d_restore_turn<E: ExecutorOps>(
    executor: &mut E,
    pool: &mut Pool<'_, E::Session>,
    mut h2d: H2dRestoring<E::Session>,
    slots: &mut Vec<Slot<E::Session>>,
    next_slot_id: &mut u64,
    prefill_chunk: usize,
    jobs: &Receiver<Message>,
    shared: &Shared,
) -> Option<(Option<H2dRestoring<E::Session>>, Duration)> {
    if h2d.slot.job.generation.cancel.load(Ordering::SeqCst) {
        executor.abort_async_h2d_restore(&mut h2d.slot.session);
        cancelled(&mut h2d.slot);
        unregister(shared, &h2d.slot.job);
        park_and_give(
            executor,
            pool,
            h2d.slot.session,
            ParkReason::Cancelled,
            &h2d.slot.job.generation.cancel,
            h2d.slot.cache_scope.as_deref(),
        );
        drop(h2d.ticket);
        drop(h2d.reserve);
        return Some((None, Duration::ZERO));
    }
    let solo = slots.is_empty();
    let max_chunks = if solo {
        usize::MAX
    } else {
        CONCURRENT_H2D_CHUNKS_PER_TICK
    };
    let step_t0 = Instant::now();
    executor.set_tenant_scope(h2d.slot.cache_scope.as_deref());
    match executor.step_async_h2d_restore(&mut h2d.slot.session, max_chunks, solo) {
        Ok(true) => {
            let prefix = h2d.slot.usage.prefix.take();
            let elapsed = h2d.restore_started.elapsed();
            match finish_slot_after_restore(
                executor,
                &mut h2d.slot,
                h2d.restored,
                elapsed,
                true,
                !solo,
                prefix,
                prefill_chunk,
                shared,
                false,
            ) {
                Ok(()) => {
                    let admit_wall = step_t0.elapsed();
                    shared.admission.record_admitted();
                    drop(h2d.ticket);
                    h2d.reserve
                        .reconcile_after_restore(h2d.slot.job.prompt.len(), h2d.slot.cursor);
                    h2d.slot.reserve = h2d.reserve;
                    if h2d.from_coalesce && h2d.slot.cursor > 0 {
                        TickCounters::add(&shared.ticks.coalesced_followers, 1);
                        TickCounters::add(
                            &shared.ticks.coalesced_tokens_saved,
                            h2d.slot.cursor as u64,
                        );
                    }
                    h2d.slot.slot_id = *next_slot_id;
                    *next_slot_id = next_slot_id.wrapping_add(1);
                    slots.push(h2d.slot);
                    Some((None, admit_wall))
                }
                Err(error) => {
                    if fail_h2d_restore(h2d, error, jobs, shared) {
                        None
                    } else {
                        Some((None, Duration::ZERO))
                    }
                }
            }
        }
        Ok(false) => Some((Some(h2d), Duration::ZERO)),
        Err(error) => {
            if fail_h2d_restore(h2d, error, jobs, shared) {
                None
            } else {
                Some((None, Duration::ZERO))
            }
        }
    }
}

fn cancel_disk_promote(shared: &Shared, dp: DiskPromoting) {
    unregister(shared, &dp.job);
    cancel_unstarted(dp.job);
    drop(dp.ticket);
    drop(dp.reserve);
}

fn advance_disk_promotes<E: ExecutorOps>(
    executor: &mut E,
    disk_promoting: &mut Vec<DiskPromoting>,
    disk_wait_queue: &mut VecDeque<DiskPromoting>,
    promoted_ready: &mut VecDeque<DiskPromoting>,
    shared: &Shared,
) {
    let mut dp_idx = 0;
    while dp_idx < disk_promoting.len() {
        if disk_promoting[dp_idx]
            .job
            .generation
            .cancel
            .load(Ordering::SeqCst)
        {
            let dp = disk_promoting.remove(dp_idx);
            executor.cancel_async_disk_promote_id(dp.promote_id);
            cancel_disk_promote(shared, dp);
        } else {
            dp_idx += 1;
        }
    }
    if !disk_promoting.is_empty() {
        let completed = executor.poll_async_disk_promotes();
        if !completed.is_empty() {
            sync_prefix_catalog(shared, executor);
            for (done_id, _ok) in completed {
                if let Some(pos) = disk_promoting
                    .iter()
                    .position(|dp| dp.promote_id == done_id)
                {
                    let dp = disk_promoting.remove(pos);
                    promoted_ready.push_back(dp);
                }
            }
        }
    }
    // Start queued promotions into any open bounded reader slot while skipping jobs whose prefix is already being read or whose client disconnected.
    let mut kept_wait = VecDeque::with_capacity(disk_wait_queue.len());
    while let Some(mut dp) = disk_wait_queue.pop_front() {
        if dp.job.generation.cancel.load(Ordering::SeqCst) {
            cancel_disk_promote(shared, dp);
            continue;
        }
        let Ok(eff_scope) = super::effective_cache_scope(
            executor,
            dp.job.tenant_scope.as_deref(),
            dp.job.reasoning_effort,
        ) else {
            promoted_ready.push_back(dp);
            continue;
        };
        executor.set_tenant_scope(eff_scope.as_deref());
        match executor.start_async_disk_promote(
            &dp.job.prompt,
            dp.job.prefix_boundary,
            Arc::clone(&dp.job.generation.cancel),
        ) {
            crate::family::executor::AsyncDiskPromoteStart::Started(promote_id) => {
                dp.promote_id = promote_id;
                disk_promoting.push(dp);
            }
            crate::family::executor::AsyncDiskPromoteStart::Busy => {
                kept_wait.push_back(dp);
            }
            crate::family::executor::AsyncDiskPromoteStart::NotNeeded => {
                promoted_ready.push_back(dp);
            }
        }
    }
    *disk_wait_queue = kept_wait;
    let mut kept_ready = VecDeque::with_capacity(promoted_ready.len());
    while let Some(dp) = promoted_ready.pop_front() {
        if dp.job.generation.cancel.load(Ordering::SeqCst) {
            cancel_disk_promote(shared, dp);
        } else {
            kept_ready.push_back(dp);
        }
    }
    *promoted_ready = kept_ready;
}

pub(super) fn work<E: ExecutorOps>(
    executor: &mut E,
    session: E::Session,
    jobs: &Receiver<Message>,
    shared: &Arc<Shared>,
    prefill_chunk: usize,
    iteration_rows: usize,
    max_seqs: usize,
) {
    work_loop(
        executor,
        session,
        jobs,
        shared,
        prefill_chunk,
        iteration_rows,
        max_seqs,
    );
    // Every way out of the loop passes here, so the background work (a disk flush of the saved
    // prefixes) ends the same way as in the single-session worker.
    super::finish_background(executor, shared);
}

fn work_loop<E: ExecutorOps>(
    executor: &mut E,
    session: E::Session,
    jobs: &Receiver<Message>,
    shared: &Arc<Shared>,
    prefill_chunk: usize,
    iteration_rows: usize,
    max_seqs: usize,
) {
    // Score jobs run on one pooled session while no decode slot is live. The single-session
    // builder publishes the executor's own `supports_score`; this worker either serves a score
    // through that session or refuses it before it takes a slot.
    let share = executor.prompt_rows_per_tick();
    let policy = executor.batch_policy();
    let mut pool = Pool::new(session, &shared.ticks, policy.idle_trim);
    let mut slots: Vec<Slot<E::Session>> = Vec::new();
    let mut next_slot_id: u64 = 1;
    let mut waiting: VecDeque<Waiting> = VecDeque::new();
    let mut coalesce_waiting: Vec<CoalesceWaiting> = Vec::new();
    let mut coalesce_ready: VecDeque<CoalesceReady> = VecDeque::new();
    let mut disk_promoting: Vec<DiskPromoting> = Vec::new();
    let mut disk_wait_queue: VecDeque<DiskPromoting> = VecDeque::new();
    let mut promoted_ready: VecDeque<DiskPromoting> = VecDeque::new();
    let mut score_waiting: VecDeque<ScoreWaiter> = VecDeque::new();
    let mut h2d_restoring: Option<H2dRestoring<E::Session>> = None;
    let mut pending_cassette: Option<PendingCassette> = None;
    // The cold slot that is dealt the first piece of the tick; it moves on every tick that has a
    // cold slot, so slots take turns when the budget buys fewer pieces than there are slots.
    let mut turn = 0usize;
    let mut async_prefill_tokens = 0usize;
    let mut async_prefill_wall = Duration::ZERO;
    // `iteration_rows` is the engine's per-tick row budget (the rows the engine was spawned
    // with). A tick feeds at most one planned piece of prompt rows beside the decode rows, so
    // the budget is never below the piece: a smaller one only slows every cold prompt, while a
    // stream waits at most one piece per tick.
    let iteration_rows = iteration_rows.max(prefill_chunk);
    const CAPACITY_REFRESH_INTERVAL: Duration = Duration::from_millis(250);
    shared.sync_session_capacity(executor.session_capacity_bounds());
    let mut capacity_dirty = false;
    let mut last_capacity_sync = Instant::now();
    let mut prev_pool_free = pool.free.len();
    let mut prev_slots_len = slots.len();
    loop {
        if shared.stop.load(Ordering::SeqCst) {
            break;
        }
        // Sweep cancelled score waiters every tick even while decode slots are active.
        sweep_cancelled_scores(&mut score_waiting, shared);
        maybe_run_pending_cassette(
            executor,
            &mut pool,
            shared,
            &mut pending_cassette,
            &CassetteQuiesceView {
                slots: &slots,
                h2d_restoring: &h2d_restoring,
                disk_promoting: &disk_promoting,
                disk_wait_queue: &disk_wait_queue,
                coalesce_waiting: &coalesce_waiting,
            },
        );
        // A score needs the whole engine: run it only when no decode slot or async restore is
        // live, then hand the session back to the pool. A score that arrived while decoders were
        // active waits here instead of being refused.
        let mut allow_decode_turn = false;
        if pending_cassette.is_none()
            && slots.is_empty()
            && h2d_restoring.is_none()
            && !score_waiting.is_empty()
        {
            let Some(more_scores) =
                drain_ready_scores(executor, &mut pool, &mut score_waiting, jobs, shared)
            else {
                return;
            };
            allow_decode_turn = more_scores;
        }
        let mut housekeeping = TickHousekeeping {
            slots: &mut slots,
            waiting: &mut waiting,
            coalesce_waiting: &mut coalesce_waiting,
            coalesce_ready: &mut coalesce_ready,
            disk_promoting: &mut disk_promoting,
            disk_wait_queue: &mut disk_wait_queue,
            promoted_ready: &mut promoted_ready,
            score_waiting: &score_waiting,
            h2d_restoring: &mut h2d_restoring,
            next_slot_id: &mut next_slot_id,
            capacity_dirty: &mut capacity_dirty,
            last_capacity_sync: &mut last_capacity_sync,
            prev_pool_free: &mut prev_pool_free,
            prev_slots_len: &mut prev_slots_len,
            capacity_refresh_interval: CAPACITY_REFRESH_INTERVAL,
            prefill_chunk,
        };
        let Some(mut tick_admit_wall) =
            run_tick_housekeeping(executor, &mut pool, &mut housekeeping, jobs, shared)
        else {
            return;
        };
        let mut admit_loop = AdmissionLoopState {
            slots: &mut slots,
            waiting: &mut waiting,
            coalesce_waiting: &mut coalesce_waiting,
            coalesce_ready: &mut coalesce_ready,
            disk_promoting: &mut disk_promoting,
            disk_wait_queue: &mut disk_wait_queue,
            promoted_ready: &mut promoted_ready,
            score_waiting: &mut score_waiting,
            h2d_restoring: &mut h2d_restoring,
            pending_cassette: &mut pending_cassette,
            next_slot_id: &mut next_slot_id,
            tick_admit_wall: &mut tick_admit_wall,
            allow_decode_turn: &mut allow_decode_turn,
            capacity_dirty: &mut capacity_dirty,
            prefill_chunk,
            max_seqs,
        };
        if !run_admission_loop(executor, &mut pool, &mut admit_loop, jobs, shared) {
            return;
        }
        if shared.stop.load(Ordering::SeqCst) {
            break;
        }
        if slots.is_empty() {
            async_prefill_tokens = 0;
            async_prefill_wall = Duration::ZERO;
            continue;
        }
        let mut tick = TickTimer::new(&shared.ticks);
        let prompt_slots = promote_ready_slots(&mut slots);
        // One decode row per ready slot: the budget counts every non-prefilling
        // slot as exactly one decode row this tick, so decode_rows is the number
        // of ready slots, never a per-slot row count a family could raise.
        let decode_rows = slots.len() - prompt_slots;
        let budget = compute_prefill_tick_budget(
            executor,
            &slots,
            TickBudgetInput {
                decode_rows,
                prompt_slots,
                iteration_rows,
                idle_pieces: policy.idle_pieces,
                share,
                prefill_chunk,
            },
            shared,
        );
        let active_chunk = budget.active_chunk;
        let mut prompt_rows = budget.prompt_rows;
        let piece = budget.piece;
        let fifo_cold = budget.fifo_cold;
        let save_consumed_tick = match flush_deferred_save_points(
            executor,
            &mut pool,
            &mut slots,
            &mut coalesce_waiting,
            &mut coalesce_ready,
            SaveFlushContext {
                decode_rows,
                tick_admit_wall,
                shared,
            },
            &mut tick,
        ) {
            Ok(consumed) => consumed,
            Err(error) => {
                native_failed(shared, jobs, &error);
                return;
            }
        };
        let prompt_slots = slots.iter().filter(|s| !s.ready).count();
        let defer_save = decode_rows > 0 && shared.slo.adaptive_enabled();
        let grants = if prompt_slots == 0 || save_consumed_tick {
            Vec::new()
        } else {
            compute_cold_grants(
                &slots,
                ColdGrantPlan {
                    prompt_slots,
                    prompt_rows,
                    piece,
                    turn,
                    has_share: budget.has_decoding_share,
                    fifo_cold,
                },
            )
        };
        if prompt_slots > 0 && !fifo_cold {
            turn = turn.wrapping_add(1);
        }
        if !save_consumed_tick {
            let mut pf_ctx = PrefillPassContext {
                grants: &grants,
                active_chunk,
                piece,
                prefill_chunk,
                defer_save,
                h2d_active: h2d_restoring.is_some(),
                prompt_rows: &mut prompt_rows,
                async_prefill_tokens: &mut async_prefill_tokens,
                async_prefill_wall: &mut async_prefill_wall,
                waiting: &mut waiting,
                coalesce_waiting: &mut coalesce_waiting,
                coalesce_ready: &mut coalesce_ready,
                shared,
            };
            if let Err(error) =
                run_prefill_pass(executor, &mut pool, &mut slots, &mut pf_ctx, &mut tick)
            {
                native_failed(shared, jobs, &error);
                return;
            }
        }
        if shared.stop.load(Ordering::SeqCst) {
            break;
        }
        join_finished_prefills(&mut slots, prompt_rows);
        let mut decode_state = DecodeWindowState {
            waiting: &mut waiting,
            h2d_active: h2d_restoring.is_some(),
            async_prefill_tokens: &mut async_prefill_tokens,
            async_prefill_wall: &mut async_prefill_wall,
        };
        if let Err(error) = run_decode_window_phase(
            executor,
            &mut pool,
            &mut slots,
            &mut decode_state,
            &mut tick,
            shared,
        ) {
            native_failed(shared, jobs, &error);
            return;
        }
    }
    let mut queues = SloQueues {
        slots: &mut slots,
        waiting: &mut waiting,
        coalesce_waiting: &mut coalesce_waiting,
        coalesce_ready: &mut coalesce_ready,
        h2d_restoring: &mut h2d_restoring,
        disk_promoting: &mut disk_promoting,
        disk_wait_queue: &mut disk_wait_queue,
        promoted_ready: &mut promoted_ready,
    };
    drain_shutdown_queues(executor, shared, &mut queues, &mut score_waiting);
    if let Some(pending) = pending_cassette.take() {
        let _ = pending
            .reply
            .send(crate::family::step::cassette::CassetteApplyOutcome {
                result: Err(EngError::BadRequest(
                    "engine stopped before cassette switch ran".into(),
                )),
                invalidated: false,
                active_after: false,
                generation_after: 0,
            });
    }
    if let Some(line) = shared.slo.prefix_calibration_line() {
        eprintln!("{line}");
    }
    shared.set_state(EngineState::Stopped);
    drain(jobs, cancel_unstarted);
}

fn sweep_cancelled_waiters(
    waiting: &mut VecDeque<Waiting>,
    coalesce_waiting: &mut Vec<CoalesceWaiting>,
    coalesce_ready: &mut VecDeque<CoalesceReady>,
    shared: &Shared,
) {
    // Any waiting job whose client has gone is cancelled now, not at its next retry.
    while let Some(pos) = waiting
        .iter()
        .position(|held| held.job.generation.cancel.load(Ordering::SeqCst))
    {
        let held = waiting.remove(pos).expect("index in bounds");
        unregister(shared, &held.job);
        cancel_unstarted(held.job);
        drop(held.ticket);
        drop(held.reserve);
    }
    // Cancel any coalesced follower whose client disconnected while waiting.
    let mut cw_idx = 0;
    while cw_idx < coalesce_waiting.len() {
        if coalesce_waiting[cw_idx]
            .job
            .generation
            .cancel
            .load(Ordering::SeqCst)
        {
            let waiter = coalesce_waiting.remove(cw_idx);
            unregister(shared, &waiter.job);
            cancel_unstarted(waiter.job);
            drop(waiter.ticket);
            drop(waiter.reserve);
        } else {
            cw_idx += 1;
        }
    }
    while let Some(pos) = coalesce_ready
        .iter()
        .position(|ready| ready.job.generation.cancel.load(Ordering::SeqCst))
    {
        let ready = coalesce_ready.remove(pos).expect("index in bounds");
        unregister(shared, &ready.job);
        cancel_unstarted(ready.job);
        drop(ready.ticket);
        drop(ready.reserve);
    }
}

struct SloQueues<'a, S> {
    slots: &'a mut Vec<Slot<S>>,
    waiting: &'a mut VecDeque<Waiting>,
    coalesce_waiting: &'a mut Vec<CoalesceWaiting>,
    coalesce_ready: &'a mut VecDeque<CoalesceReady>,
    h2d_restoring: &'a mut Option<H2dRestoring<S>>,
    disk_promoting: &'a mut Vec<DiskPromoting>,
    disk_wait_queue: &'a mut VecDeque<DiskPromoting>,
    promoted_ready: &'a mut VecDeque<DiskPromoting>,
}

fn snap_for_job(
    job: &Job,
    remaining_prefill: usize,
    ready: bool,
) -> crate::sched::slo::LiveJobSnapshot {
    let prompt_len = job.prompt.len();
    crate::sched::slo::LiveJobSnapshot::from_job_state(
        remaining_prefill,
        job.generation.remaining_tokens(),
        ready,
    )
    .with_prompt(prompt_len)
}

fn reconcile_pending_slo_config<E: ExecutorOps>(
    executor: &mut E,
    shared: &Shared,
    queues: &mut SloQueues<'_, E::Session>,
) {
    let mut snaps = Vec::with_capacity(
        queues.slots.len()
            + queues.waiting.len()
            + queues.coalesce_waiting.len()
            + queues.coalesce_ready.len()
            + usize::from(queues.h2d_restoring.is_some())
            + queues.disk_promoting.len()
            + queues.disk_wait_queue.len()
            + queues.promoted_ready.len(),
    );
    for slot in queues.slots.iter() {
        let rem = slot.job.prompt.len().saturating_sub(slot.cursor);
        snaps.push(snap_for_job(&slot.job, rem, slot.ready));
    }
    for held in queues.waiting.iter() {
        snaps.push(snap_for_job(&held.job, held.job.prompt.len(), false));
    }
    for waiter in queues.coalesce_waiting.iter() {
        let rem = waiter.job.prompt.len().saturating_sub(waiter.shared_len);
        snaps.push(snap_for_job(&waiter.job, rem, false));
    }
    for ready in queues.coalesce_ready.iter() {
        snaps.push(snap_for_job(&ready.job, ready.job.prompt.len(), false));
    }
    if let Some(h2d) = queues.h2d_restoring.as_ref() {
        let rem = h2d.slot.job.prompt.len().saturating_sub(h2d.restored);
        snaps.push(snap_for_job(&h2d.slot.job, rem, false));
    }
    for dp in queues
        .disk_promoting
        .iter()
        .chain(queues.disk_wait_queue.iter())
        .chain(queues.promoted_ready.iter())
    {
        snaps.push(snap_for_job(&dp.job, dp.job.prompt.len(), false));
    }
    if let Some(mut reserves) = shared.slo.apply_pending_config(&snaps) {
        let mut it = reserves.drain(..);
        for slot in queues.slots.iter_mut() {
            if let Some(r) = it.next() {
                slot.reserve = r;
            }
        }
        for held in queues.waiting.iter_mut() {
            if let Some(r) = it.next() {
                held.reserve = r;
            }
        }
        for waiter in queues.coalesce_waiting.iter_mut() {
            if let Some(r) = it.next() {
                waiter.reserve = r;
            }
        }
        for ready in queues.coalesce_ready.iter_mut() {
            if let Some(r) = it.next() {
                ready.reserve = r;
            }
        }
        if let Some(h2d) = queues.h2d_restoring.as_mut()
            && let Some(r) = it.next()
        {
            h2d.reserve = r;
        }
        for dp in queues
            .disk_promoting
            .iter_mut()
            .chain(queues.disk_wait_queue.iter_mut())
            .chain(queues.promoted_ready.iter_mut())
        {
            if let Some(r) = it.next() {
                dp.reserve = r;
            }
        }
    }
    sync_prefix_catalog(shared, executor);
}

struct ColdGrantPlan {
    prompt_slots: usize,
    prompt_rows: usize,
    piece: usize,
    turn: usize,
    has_share: bool,
    fifo_cold: bool,
}

fn compute_cold_grants<S>(slots: &[Slot<S>], plan: ColdGrantPlan) -> Vec<usize> {
    if !plan.fifo_cold {
        return piece_grants(
            plan.prompt_slots,
            plan.prompt_rows,
            plan.piece,
            plan.turn,
            plan.has_share,
        );
    }
    // Shortest-Remaining-Prefill-First (SRPT) with starvation protection: let short
    // prefix-hit suffixes (e.g., 5-250 fresh tokens) finish immediately instead of
    // sitting behind a 5K+ cold prompt for seconds, while aging out any older cold
    // slot that has waited >= 2,000 ms so long cold prompts never starve.
    let now = Instant::now();
    let mut order: Vec<(usize, usize, Duration)> = slots
        .iter()
        .filter(|s| !s.ready)
        .enumerate()
        .map(|(cold_idx, s)| {
            (
                cold_idx,
                s.job.prompt.len().saturating_sub(s.cursor),
                now.saturating_duration_since(s.job.arrived_at),
            )
        })
        .collect();
    let aged_starved = order
        .iter()
        .any(|&(_, _, age)| age >= Duration::from_millis(2_000));
    if !aged_starved {
        order.sort_by_key(|&(idx, rem, _)| (rem, idx));
    }
    let mut g = vec![0usize; plan.prompt_slots];
    let mut budget_left = plan.prompt_rows.max(1);
    for (cold_idx, rem, _) in order {
        if budget_left == 0 {
            break;
        }
        let need_pieces = rem.div_ceil(plan.piece.max(1)).max(1);
        let afford_pieces =
            (budget_left / plan.piece.max(1)).max(usize::from(g.iter().all(|&x| x == 0)));
        let give = need_pieces.min(afford_pieces);
        if give > 0 {
            g[cold_idx] = give;
            let used_rows = rem.min(give * plan.piece.max(1));
            budget_left = budget_left.saturating_sub(used_rows);
        }
    }
    g
}

fn retire_finished_slots<E: ExecutorOps>(
    executor: &mut E,
    pool: &mut Pool<'_, E::Session>,
    done: Vec<Slot<E::Session>>,
    dormant_snapshot: Option<crate::sched::job::DormantReport>,
    shared: &Shared,
) -> Result<(), EngError> {
    for mut slot in done {
        executor.set_tenant_scope(slot.cache_scope.as_deref());
        if !slot.slow {
            // The token positions at the end of the last decode step, read before the idle
            // park changes the session; `None` when this executor's session keeps them inside
            // itself.
            let positions = executor
                .state_positions(&slot.session)
                .map(|(fed, pending)| {
                    JobState::positions_digest(executor.history(&slot.session), fed, pending)
                });
            slot.usage.dormant = dormant_snapshot.map(Box::new);
            if let Err(error) = executor.park_idle_session(
                &mut slot.session,
                ParkReason::IdleTurnEnd,
                &slot.job.generation.cancel,
            ) && matches!(error, EngError::Backend { .. })
            {
                return Err(error);
            }
            if executor.session_parking_armed() || executor.semantic_anchors_armed() {
                sync_prefix_catalog(shared, executor);
                refresh_report(executor, &mut slot);
                slot.usage.session_park = executor
                    .session_park_telemetry_arc()
                    .map(|tel| Box::new(SessionParkReport::from(tel.snapshot())));
            }
            // The one report of this job's state kinds, sent while the sampler that owns two
            // of them is still alive. Every other exit drops the sender, which reads as no
            // report.
            let state = slot.job.take_state_sender();
            let _ = state.send(JobState::at_job_end(
                &slot.job.generation.sampler,
                positions,
                slot.finish,
            ));
            send_terminal(&slot.job.events, JobEvent::Finished(slot.usage.clone()));
            {
                let outcome = match slot.finish {
                    Some(crate::tokenizer::DecodeFinish::Stop) => "stop",
                    Some(crate::tokenizer::DecodeFinish::Length) => "length",
                    Some(crate::tokenizer::DecodeFinish::Cancelled) => "cancelled",
                    None => "unfinished",
                };
                job_finished(&slot.job.span, outcome);
            }
            unregister(shared, &slot.job);
        } else {
            let _ = executor.park_idle_session(
                &mut slot.session,
                ParkReason::Cancelled,
                &slot.job.generation.cancel,
            );
        }
        pool.give(slot.session);
    }
    Ok(())
}

enum AdmitOutcome {
    Continue,
    Break,
    NativeFailed(EngError),
}

struct AsyncH2dContext<'a, S> {
    slots: &'a mut Vec<Slot<S>>,
    h2d_restoring: &'a mut Option<H2dRestoring<S>>,
    next_slot_id: &'a mut u64,
    tick_admit_wall: &'a mut Duration,
    prefill_chunk: usize,
    had_ready_decoders: bool,
    shared: &'a Shared,
}

struct AsyncH2dPending<S> {
    slot: Slot<S>,
    ticket: QueueTicket,
    reserve: crate::sched::slo::PrefillReserve,
    restored: usize,
    restore_started: Instant,
    admit_t0: Instant,
    from_coalesce: bool,
    events: tokio::sync::mpsc::Sender<JobEvent>,
    span: tracing::Span,
}

fn handle_admit_async_h2d<E: ExecutorOps>(
    executor: &mut E,
    ctx: &mut AsyncH2dContext<'_, E::Session>,
    pending: AsyncH2dPending<E::Session>,
) -> AdmitOutcome {
    let AsyncH2dPending {
        mut slot,
        ticket,
        mut reserve,
        restored,
        restore_started,
        admit_t0,
        from_coalesce,
        events,
        span,
    } = pending;
    // Kick off the first copy-stream slice right away:
    // - full burst when solo (zero Phase B TTFT overhead) or when the matched
    //   RAM-resident snapshot fits within the physical byte/copy-time burst
    //   ceiling (`<= 160 MiB` and `<= 35 ms` predicted H2D), so small RAM roots
    //   never serialize c=8 Wave-0 bursts behind 16 MiB/tick pacing;
    // - bounded 2x8 MiB per-tick slice for disk-sourced or large RAM restores
    //   while other streams are actively decoding.
    let solo = ctx.slots.is_empty();
    let is_disk = slot
        .usage
        .prefix
        .as_ref()
        .is_some_and(|p| p.tier.source == crate::sched::job::PrefixSource::Disk);
    let burst = solo
        || ctx
            .shared
            .slo
            .allows_fast_ram_burst(&slot.job.prompt, restored, is_disk);
    let max_chunks = if burst {
        usize::MAX
    } else {
        CONCURRENT_H2D_CHUNKS_PER_TICK
    };
    executor.set_tenant_scope(slot.cache_scope.as_deref());
    match executor.step_async_h2d_restore(&mut slot.session, max_chunks, burst) {
        Ok(true) => {
            *ctx.tick_admit_wall += admit_t0.elapsed();
            let prefix = slot.usage.prefix.take();
            let elapsed = restore_started.elapsed();
            match finish_slot_after_restore(
                executor,
                &mut slot,
                restored,
                elapsed,
                true,
                !burst,
                prefix,
                ctx.prefill_chunk,
                ctx.shared,
                false,
            ) {
                Ok(()) => {
                    ctx.shared.admission.record_admitted();
                    drop(ticket);
                    reserve.reconcile_after_restore(slot.job.prompt.len(), slot.cursor);
                    slot.reserve = reserve;
                    if from_coalesce && slot.cursor > 0 {
                        TickCounters::add(&ctx.shared.ticks.coalesced_followers, 1);
                        TickCounters::add(
                            &ctx.shared.ticks.coalesced_tokens_saved,
                            slot.cursor as u64,
                        );
                    }
                    slot.slot_id = *ctx.next_slot_id;
                    *ctx.next_slot_id = ctx.next_slot_id.wrapping_add(1);
                    ctx.slots.push(slot);
                    if ctx.had_ready_decoders
                        && ctx.shared.slo.adaptive_enabled()
                        && *ctx.tick_admit_wall >= Duration::from_millis(25)
                    {
                        AdmitOutcome::Break
                    } else {
                        AdmitOutcome::Continue
                    }
                }
                Err(error) => {
                    if matches!(error, EngError::Backend { .. }) {
                        return AdmitOutcome::NativeFailed(error);
                    }
                    send_terminal(&events, JobEvent::Error(error));
                    job_failed(&span, "restore");
                    unregister(ctx.shared, &slot.job);
                    drop(slot.session);
                    drop(ticket);
                    drop(reserve);
                    AdmitOutcome::Continue
                }
            }
        }
        Ok(false) => {
            *ctx.h2d_restoring = Some(H2dRestoring {
                slot,
                ticket,
                reserve,
                restored,
                restore_started,
                from_coalesce,
            });
            AdmitOutcome::Break
        }
        Err(error) => {
            if matches!(error, EngError::Backend { .. }) {
                return AdmitOutcome::NativeFailed(error);
            }
            send_terminal(&events, JobEvent::Error(error));
            job_failed(&span, "restore");
            unregister(ctx.shared, &slot.job);
            drop(slot.session);
            drop(ticket);
            drop(reserve);
            AdmitOutcome::Continue
        }
    }
}

struct AdmitFailure {
    error: EngError,
    job_back: Box<Job>,
    ticket: QueueTicket,
    reserve: crate::sched::slo::PrefillReserve,
    active_now: usize,
    was_waiting: bool,
    events: tokio::sync::mpsc::Sender<JobEvent>,
    span: tracing::Span,
    cancel: Arc<AtomicBool>,
    prompt_len: u32,
}

fn handle_admit_error(
    shared: &Shared,
    waiting: &mut VecDeque<Waiting>,
    failure: AdmitFailure,
) -> AdmitOutcome {
    let AdmitFailure {
        error,
        job_back,
        ticket,
        reserve,
        active_now,
        was_waiting,
        events,
        span,
        cancel,
        prompt_len,
    } = failure;
    if matches!(error, EngError::Backend { .. }) {
        return AdmitOutcome::NativeFailed(error);
    }
    if matches!(error, EngError::MemoryPlan(_)) && active_now > 0 && !cancel.load(Ordering::SeqCst)
    {
        // The sessions the live slots hold are what the memory is spent on:
        // the job waits for one to finish instead of failing. Only a lone job
        // that cannot be admitted at all is refused.
        shared.admission.record_deferred();
        let entry = Waiting {
            job: *job_back,
            ticket,
            reserve,
            live: active_now,
            retry_at: Instant::now() + WAIT_RETRY,
        };
        if was_waiting {
            waiting.push_front(entry);
        } else {
            waiting.push_back(entry);
        }
        return AdmitOutcome::Break;
    }
    if matches!(error, EngError::MemoryPlan(_)) && cancel.load(Ordering::SeqCst) {
        send_cancelled_with_resume(&events, prompt_len, job_back.resume.as_ref());
        job_cancelled(&span, "admission");
    } else {
        if matches!(
            error,
            EngError::MemoryPlan(_) | EngError::ContextLimit(_) | EngError::PromptTooLong { .. }
        ) {
            shared.admission.record_rejected();
        }
        send_terminal(&events, JobEvent::Error(error));
        job_failed(&span, "admission");
    }
    drop(reserve);
    lock(&shared.active).retain(|entry| !Arc::ptr_eq(&entry.cancel, &cancel));
    AdmitOutcome::Continue
}

fn extract_refused_decode_slots<E: ExecutorOps>(
    executor: &mut E,
    pool: &mut Pool<'_, E::Session>,
    slots: &mut Vec<Slot<E::Session>>,
    batches: Vec<Result<DecodeBatch, EngError>>,
    any_advanced: bool,
    shared: &Shared,
) -> bool {
    let mut batches = batches.into_iter();
    let mut emitted = false;
    // A row the executor refused before its feed leaves with its error; its session is
    // clean and returns to the pool.
    let refused: Vec<Slot<E::Session>> = slots
        .extract_if(.., |slot| {
            if !slot.ready {
                return false;
            }
            let batch = match batches.next().expect("row count checked") {
                Ok(batch) => batch,
                Err(EngError::MemoryPlan(_)) if any_advanced && !slot.slow => return false,
                Err(error) => {
                    if !slot.slow {
                        send_terminal(&slot.job.events, JobEvent::Error(error));
                        job_failed(&slot.job.span, "decode");
                    }
                    unregister(shared, &slot.job);
                    return true;
                }
            };
            emitted = true;
            slot.usage.completion_tokens = slot
                .usage
                .completion_tokens
                .saturating_add(u32::try_from(batch.tokens.len()).unwrap_or(u32::MAX));
            // The sampler's first-draw latch is the request's first decode position; the
            // served margin rides the slot usage from the window that drew it.
            slot.usage.first_token_margin = slot.job.generation.sampler.first_top2_margin();
            slot.finished = batch.finish.is_some();
            slot.finish = batch.finish;
            if !batch.tokens.is_empty() {
                if shared.preemption_enabled() {
                    slot.emitted_tokens.extend(batch.tokens.iter().copied());
                }
                slot.job.generation.flush_logprobs();
            }
            if !send_data(&slot.job.events, JobEvent::Batch(batch)) {
                slot.job.generation.cancel.store(true, Ordering::SeqCst);
                slot.slow = true;
                // A slow client gets no terminal event, including during failure cleanup.
                unregister(shared, &slot.job);
            }
            false
        })
        .collect();
    for slot in refused {
        park_and_give(
            executor,
            pool,
            slot.session,
            ParkReason::Cancelled,
            &slot.job.generation.cancel,
            slot.cache_scope.as_deref(),
        );
    }
    emitted
}

fn drain_shutdown_queues<E: ExecutorOps>(
    executor: &mut E,
    shared: &Shared,
    queues: &mut SloQueues<'_, E::Session>,
    score_waiting: &mut VecDeque<ScoreWaiter>,
) {
    // Shutdown cancels any in-flight async promotion / H2D restore cleanly before draining.
    if let Some(mut h2d) = queues.h2d_restoring.take() {
        executor.abort_async_h2d_restore(&mut h2d.slot.session);
        cancelled(&mut h2d.slot);
        unregister(shared, &h2d.slot.job);
    }
    if !queues.disk_promoting.is_empty() {
        executor.cancel_async_disk_promote();
        for dp in queues.disk_promoting.drain(..) {
            unregister(shared, &dp.job);
            cancel_unstarted(dp.job);
        }
    }
    for dp in queues
        .disk_wait_queue
        .drain(..)
        .chain(queues.promoted_ready.drain(..))
    {
        unregister(shared, &dp.job);
        cancel_unstarted(dp.job);
    }
    for held in queues.waiting.drain(..) {
        unregister(shared, &held.job);
        cancel_unstarted(held.job);
    }
    for waiter in queues.coalesce_waiting.drain(..) {
        unregister(shared, &waiter.job);
        cancel_unstarted(waiter.job);
    }
    for ready in queues.coalesce_ready.drain(..) {
        unregister(shared, &ready.job);
        cancel_unstarted(ready.job);
    }
    for (job, _ticket, _reserve) in score_waiting.drain(..) {
        unregister(shared, &job);
        cancel_unstarted(job);
    }
    for mut slot in queues.slots.drain(..) {
        cancelled(&mut slot);
        unregister(shared, &slot.job);
    }
}

// Opt-in in-flight cold-prefix coalescing (`FIFI_HONEYCOMB_COALESCE=1`): if an active
// prefilling slot is computing a compatible cold prefix not yet covered by `PrefixStore`,
// inject a save point at the shared boundary and hold this follower until the leader
// checkpoints it into `PrefixStore`.
fn try_coalesce_follower<E: ExecutorOps>(
    executor: &mut E,
    slots: &mut [Slot<E::Session>],
    coalesce_waiting: &mut Vec<CoalesceWaiting>,
    tip: usize,
    incoming: (Job, QueueTicket, crate::sched::slo::PrefillReserve),
    coalesce_cfg: crate::sched::coalesce::CoalesceConfig,
) -> Option<(Job, QueueTicket, crate::sched::slo::PrefillReserve)> {
    let (job, ticket, reserve) = incoming;
    let leaders: Vec<crate::sched::coalesce::LeaderView<'_>> = slots
        .iter()
        .filter(|slot| !slot.ready)
        .map(|slot| crate::sched::coalesce::LeaderView {
            slot_id: slot.slot_id,
            prompt: &slot.job.prompt,
            prefix_boundary: slot.job.prefix_boundary,
            cursor: slot.cursor,
            pending_save_at: slot.pending_save.map(|(at, _)| at),
            retried: slot.retried,
            cancelled: slot.job.generation.cancel.load(Ordering::SeqCst),
            tenant_scope: slot.cache_scope.as_deref(),
        })
        .collect();
    if !leaders.is_empty() {
        let Ok(eff_scope) = super::effective_cache_scope(
            executor,
            job.tenant_scope.as_deref(),
            job.reasoning_effort,
        ) else {
            return Some((job, ticket, reserve));
        };
        executor.set_tenant_scope(eff_scope.as_deref());
        let warm = crate::sched::coalesce::best_warm_prefix_len(
            &executor.prefix_catalog(),
            &job.prompt,
            tip,
        );
        let coalesce_entries = super::effective_prefix_limits(executor)
            .entries
            .max(usize::from(executor.semantic_anchors_armed()));
        if let Some(matched) = crate::sched::coalesce::pick_leader(
            &leaders,
            &job.prompt,
            Some(tip),
            eff_scope.as_deref(),
            warm,
            coalesce_entries,
            coalesce_cfg,
        ) && let Some(leader) = slots
            .iter_mut()
            .find(|slot| slot.slot_id == matched.leader_id)
        {
            if leader.cursor < matched.shared_len {
                crate::sched::coalesce::inject_save_point(&mut leader.points, matched.shared_len);
            }
            coalesce_waiting.push(CoalesceWaiting {
                leader_id: matched.leader_id,
                shared_len: matched.shared_len,
                job,
                ticket,
                reserve,
            });
            return None;
        }
    }
    Some((job, ticket, reserve))
}

struct TickBudgetInput {
    decode_rows: usize,
    prompt_slots: usize,
    iteration_rows: usize,
    idle_pieces: usize,
    share: Option<usize>,
    prefill_chunk: usize,
}

struct PrefillTickBudget {
    active_chunk: usize,
    prompt_rows: usize,
    piece: usize,
    has_decoding_share: bool,
    fifo_cold: bool,
}

fn compute_prefill_tick_budget<E: ExecutorOps>(
    executor: &E,
    slots: &[Slot<E::Session>],
    input: TickBudgetInput,
    shared: &Shared,
) -> PrefillTickBudget {
    let TickBudgetInput {
        decode_rows,
        prompt_slots,
        iteration_rows,
        idle_pieces,
        share,
        prefill_chunk,
    } = input;
    // With no stream decoding nothing waits on the tick, so an executor that opts in
    // (`BatchPolicy::idle_pieces`) has each cold prompt take a whole piece, up to that many
    // prompts per tick, which bounds the wait of a cancellation. Without the opt-in the cold
    // prompts share the one-piece budget.
    let tick_rows = if decode_rows == 0 {
        iteration_rows * prompt_slots.clamp(1, idle_pieces.max(1))
    } else {
        iteration_rows
    };
    let base_decoding_share = share
        .filter(|_| decode_rows > 0)
        .map(|rows| rows.max(prefill_chunk));
    let base_prompt_rows = match base_decoding_share {
        Some(rows) => rows.max(prompt_slots),
        None => tick_rows.max(slots.len()) - decode_rows,
    };
    let (max_slot_remaining, earliest_cold) = if prompt_slots > 0 && shared.slo.adaptive_enabled() {
        let mut max_rem = 0usize;
        let mut earliest: Option<(Instant, usize)> = None;
        for slot in slots {
            if !slot.ready {
                let rem = slot.job.prompt.len().saturating_sub(slot.cursor);
                max_rem = max_rem.max(rem);
                if earliest.is_none_or(|(t, _)| slot.job.arrived_at < t) {
                    earliest = Some((slot.job.arrived_at, rem));
                }
            }
        }
        (max_rem, earliest)
    } else {
        (0, None)
    };
    let chunk_cap = shared
        .slo
        .effective_prefill_chunk_cap(crate::sched::slo::PrefillTickContext {
            decode_rows,
            base_chunk: base_prompt_rows.max(prefill_chunk),
            max_slot_remaining,
            earliest_cold,
        });
    let mut active_chunk = if decode_rows > 0 {
        chunk_cap.map_or(prefill_chunk, |cap| prefill_chunk.min(cap.max(1)))
    } else {
        prefill_chunk
    };
    let decoding_share = share
        .filter(|_| decode_rows > 0)
        .map(|rows| rows.max(active_chunk));
    let mut prompt_rows = match decoding_share {
        Some(rows) => rows.max(prompt_slots),
        None => tick_rows.max(slots.len()) - decode_rows,
    };
    if decode_rows > 0
        && let Some(cap) = chunk_cap
    {
        prompt_rows = prompt_rows.min(cap.max(1));
    }
    if decode_rows > 0
        && let Some(mix) = shared.step_mix_policy()
    {
        let mix_cap = mix.prefill_row_budget(decode_rows).max(1);
        active_chunk = active_chunk.min(mix_cap);
        prompt_rows = prompt_rows.min(mix_cap);
    }
    let piece = executor
        .prefill_piece()
        .unwrap_or(active_chunk)
        .min(active_chunk);
    let fifo_cold = decode_rows > 0 && chunk_cap.is_some();
    PrefillTickBudget {
        active_chunk,
        prompt_rows,
        piece,
        has_decoding_share: decoding_share.is_some(),
        fifo_cold,
    }
}

struct SaveFlushContext<'a> {
    decode_rows: usize,
    tick_admit_wall: Duration,
    shared: &'a Shared,
}

// Flush any deferred prefix save point on its own tick before feeding new prefill pieces.
// When active decoders are waiting (`decode_rows > 0`), running one deferred save (or a
// heavy admission/H2D tick >= 25 ms) without stacking a prefill piece keeps tick ITL
// bounded while preserving every exact save point.
fn flush_deferred_save_points<E: ExecutorOps>(
    executor: &mut E,
    pool: &mut Pool<'_, E::Session>,
    slots: &mut Vec<Slot<E::Session>>,
    coalesce_waiting: &mut Vec<CoalesceWaiting>,
    coalesce_ready: &mut VecDeque<CoalesceReady>,
    ctx: SaveFlushContext<'_>,
    tick: &mut TickTimer<'_>,
) -> Result<bool, EngError> {
    let mut save_consumed_tick = ctx.decode_rows > 0
        && ctx.shared.slo.adaptive_enabled()
        && ctx.tick_admit_wall >= Duration::from_millis(25);
    let mut save_idx = 0;
    while save_idx < slots.len() && !save_consumed_tick {
        if !slots[save_idx].ready && slots[save_idx].pending_save.is_some() {
            if remove_cancelled(executor, slots, save_idx, ctx.shared, pool) {
                continue;
            }
            let (at, kind) = slots[save_idx].pending_save.take().expect("pending_save");
            let coalesce_save = coalesce_waiting
                .iter()
                .any(|w| w.leader_id == slots[save_idx].slot_id && w.shared_len <= at);
            let called = Instant::now();
            executor.set_tenant_scope(slots[save_idx].cache_scope.as_deref());
            let save_res = span(&slots[save_idx].job.prompt, 0, at).and_then(|span_toks| {
                super::run_save_point(
                    executor,
                    &slots[save_idx].session,
                    span_toks,
                    kind,
                    slots[save_idx].retried,
                    &slots[save_idx].job.generation.cancel,
                    coalesce_save,
                )
            });
            tick.executor_call(called);
            match save_res {
                Ok(saved) => {
                    sync_prefix_catalog(ctx.shared, executor);
                    refresh_report(executor, &mut slots[save_idx]);
                    wake_coalesce_waiters(
                        slots[save_idx].slot_id,
                        at,
                        saved,
                        coalesce_waiting,
                        coalesce_ready,
                        &ctx.shared.ticks,
                    );
                    if ctx.decode_rows > 0 {
                        save_consumed_tick = true;
                        break;
                    }
                }
                Err(error) => {
                    if matches!(error, EngError::Backend { .. }) {
                        return Err(error);
                    }
                    fail_and_park_slot(
                        executor,
                        pool,
                        slots,
                        save_idx,
                        SlotError {
                            error,
                            stage: "save",
                            classify: false,
                        },
                        ctx.shared,
                    );
                    continue;
                }
            }
        }
        save_idx += 1;
    }
    Ok(save_consumed_tick)
}

struct SlotError {
    error: EngError,
    stage: &'static str,
    classify: bool,
}

fn fail_and_park_slot<E: ExecutorOps>(
    executor: &mut E,
    pool: &mut Pool<'_, E::Session>,
    slots: &mut Vec<Slot<E::Session>>,
    index: usize,
    failure: SlotError,
    shared: &Shared,
) {
    let slot = slots.remove(index);
    let error = if failure.classify {
        classified(
            executor,
            &slot.session,
            prompt_tokens(&slot.job.prompt),
            failure.error,
        )
    } else {
        failure.error
    };
    send_terminal(&slot.job.events, JobEvent::Error(error));
    job_failed(&slot.job.span, failure.stage);
    unregister(shared, &slot.job);
    park_and_give(
        executor,
        pool,
        slot.session,
        ParkReason::Cancelled,
        &slot.job.generation.cancel,
        slot.cache_scope.as_deref(),
    );
}

enum PrefillRetryOutcome {
    Restarted { preempted: bool },
    Removed { preempted: bool },
    NativeFailed(EngError),
}

struct PreemptContext<'a, S> {
    slots: &'a mut Vec<Slot<S>>,
    waiting: &'a mut VecDeque<Waiting>,
    exclude_slot_id: Option<u64>,
    wait_live_target: usize,
}

/// Heuristic token-per-block divisor used solely for preemption tie-breaking.
const PREEMPT_HEURISTIC_BLOCK_TOKENS: usize = 16;

fn build_preempt_candidates<S>(
    slots: &[Slot<S>],
    exclude_slot_id: Option<u64>,
    allow_swap: bool,
    allow_exact_swap: bool,
) -> Vec<PreemptCandidate> {
    slots
        .iter()
        .filter(|slot| {
            exclude_slot_id != Some(slot.slot_id)
                && !slot.slow
                && !slot.finished
                && !slot.job.generation.cancel.load(Ordering::SeqCst)
        })
        .map(|slot| {
            let prior_emitted = slot
                .job
                .resume
                .as_ref()
                .map_or(0, |r| r.emitted_tokens.len());
            let new_emitted = slot.emitted_tokens.len().saturating_sub(prior_emitted);
            let full_key_len = slot.job.prompt.len().saturating_add(new_emitted);
            let held_blocks = if slot.cursor == 0 {
                0
            } else {
                slot.cursor
                    .saturating_add(new_emitted)
                    .div_ceil(PREEMPT_HEURISTIC_BLOCK_TOKENS)
            };
            let swappable = if slot.ready {
                allow_exact_swap && full_key_len >= 2
            } else {
                allow_swap && slot.cursor >= 2 && slot.cursor < slot.job.prompt.len()
            };
            PreemptCandidate {
                seq_id: slot.slot_id,
                generated_tokens: slot.usage.completion_tokens as usize,
                held_blocks,
                constrained_output: slot.job.generation.sampler.is_constrained(),
                swappable,
            }
        })
        .collect()
}

fn preempt_victim_slot<E: ExecutorOps>(
    executor: &mut E,
    pool: &mut Pool<'_, E::Session>,
    ctx: PreemptContext<'_, E::Session>,
    shared: &Arc<Shared>,
) -> Result<Option<PreemptDecision>, EngError> {
    let allow_swap = executor.semantic_anchors_armed();
    let allow_exact_swap = allow_swap && executor.supports_exact_length_anchor_swap();
    let candidates =
        build_preempt_candidates(ctx.slots, ctx.exclude_slot_id, allow_swap, allow_exact_swap);
    let Some(decision) = select_preemption_victim(&candidates, allow_swap) else {
        return Ok(None);
    };
    let Some(pos) = ctx.slots.iter().position(|s| s.slot_id == decision.seq_id) else {
        return Ok(None);
    };
    let mut victim = ctx.slots.remove(pos);
    let (original_prompt_tokens, already_appended) = match &victim.job.resume {
        Some(prev) => (prev.original_prompt_tokens, prev.emitted_tokens.len()),
        None => (prompt_tokens(&victim.job.prompt), 0),
    };
    if victim.emitted_tokens.len() > already_appended {
        victim
            .job
            .prompt
            .extend_from_slice(&victim.emitted_tokens[already_appended..]);
    }
    executor.set_tenant_scope(victim.cache_scope.as_deref());
    let mut actual_action = PreemptAction::Recompute;
    let swap_key = if decision.action == PreemptAction::Swap {
        if victim.ready {
            (allow_exact_swap && victim.job.prompt.len() >= 2)
                .then_some(victim.job.prompt.as_slice())
        } else {
            (victim.cursor >= 2 && victim.cursor < victim.job.prompt.len())
                .then_some(&victim.job.prompt[..victim.cursor])
        }
    } else {
        None
    };
    if let Some(key) = swap_key {
        match executor.save_semantic_anchor(
            &victim.session,
            key,
            AnchorKind::PostDecode,
            &victim.job.generation.cancel,
        ) {
            Ok(true) => {
                sync_prefix_catalog(shared, executor);
                actual_action = PreemptAction::Swap;
            }
            Ok(false) => {}
            Err(err @ EngError::Backend { .. }) => return Err(err),
            Err(_) => {}
        }
    }
    executor.set_tenant_scope(victim.cache_scope.as_deref());
    if let Err(err @ EngError::Backend { .. }) = executor.park_idle_session(
        &mut victim.session,
        ParkReason::Cancelled,
        &victim.job.generation.cancel,
    ) {
        return Err(err);
    }
    pool.give(victim.session);
    shared.admission.record_preempted(actual_action);

    victim.job.resume = Some(PreemptResumeState {
        original_prompt_tokens,
        prior_completion_tokens: victim.usage.completion_tokens,
        prior_first_token_margin: victim.usage.first_token_margin,
        emitted_tokens: victim.emitted_tokens,
        swapped: actual_action == PreemptAction::Swap,
    });
    ctx.waiting.push_back(Waiting {
        job: victim.job,
        ticket: QueueTicket::reserve(shared),
        reserve: victim.reserve,
        live: ctx.wait_live_target,
        retry_at: Instant::now() + WAIT_RETRY,
    });
    Ok(Some(PreemptDecision {
        action: actual_action,
        ..decision
    }))
}

struct PrefillPlanContext<'a> {
    waiting: &'a mut VecDeque<Waiting>,
    h2d_active: bool,
    prefill_chunk: usize,
    shared: &'a Arc<Shared>,
}

fn try_preempt_and_setup_slot<E: ExecutorOps>(
    executor: &mut E,
    pool: &mut Pool<'_, E::Session>,
    slots: &mut Vec<Slot<E::Session>>,
    current_slot_id: u64,
    ctx: &mut PrefillPlanContext<'_>,
) -> Option<PrefillRetryOutcome> {
    if !ctx.shared.preemption_enabled() || slots.len() <= 1 {
        return None;
    }
    if slots
        .iter()
        .find(|s| s.slot_id == current_slot_id)
        .is_some_and(|s| s.job.resume.is_some())
    {
        return None;
    }
    let wait_live_target = slots.len().saturating_sub(1) + usize::from(ctx.h2d_active);
    let preempt_ctx = PreemptContext {
        slots,
        waiting: ctx.waiting,
        exclude_slot_id: Some(current_slot_id),
        wait_live_target,
    };
    match preempt_victim_slot(executor, pool, preempt_ctx, ctx.shared) {
        Ok(Some(_)) => {}
        Ok(None) => return None,
        Err(native) => return Some(PrefillRetryOutcome::NativeFailed(native)),
    }
    let Some(new_idx) = slots.iter().position(|s| s.slot_id == current_slot_id) else {
        return Some(PrefillRetryOutcome::Removed { preempted: true });
    };
    let retried = setup_slot(executor, &mut slots[new_idx], ctx.prefill_chunk, ctx.shared);
    Some(finish_prefill_retry(
        executor, pool, slots, new_idx, retried, true, ctx.shared,
    ))
}

fn finish_prefill_retry<E: ExecutorOps>(
    executor: &mut E,
    pool: &mut Pool<'_, E::Session>,
    slots: &mut Vec<Slot<E::Session>>,
    index: usize,
    retried: Result<(), EngError>,
    preempted: bool,
    shared: &Shared,
) -> PrefillRetryOutcome {
    match retried {
        Ok(()) => {
            let prompt_len = slots[index].job.prompt.len();
            let cursor = slots[index].cursor;
            slots[index]
                .reserve
                .reconcile_after_restore(prompt_len, cursor);
            PrefillRetryOutcome::Restarted { preempted }
        }
        Err(native @ EngError::Backend { .. }) => PrefillRetryOutcome::NativeFailed(native),
        Err(EngError::MemoryPlan(message)) => {
            if remove_cancelled(executor, slots, index, shared, pool) {
                return PrefillRetryOutcome::Removed { preempted };
            }
            fail_and_park_slot(
                executor,
                pool,
                slots,
                index,
                SlotError {
                    error: EngError::MemoryPlan(message),
                    stage: "prefill",
                    classify: true,
                },
                shared,
            );
            PrefillRetryOutcome::Removed { preempted }
        }
        Err(other) => {
            fail_and_park_slot(
                executor,
                pool,
                slots,
                index,
                SlotError {
                    error: other,
                    stage: "prefill",
                    classify: false,
                },
                shared,
            );
            PrefillRetryOutcome::Removed { preempted }
        }
    }
}

fn size_prefill_eviction<E: ExecutorOps>(executor: &mut E, slot: &mut Slot<E::Session>) -> bool {
    loop {
        if !evict_for_retry(
            executor,
            Some(&slot.session),
            &slot.job.prompt,
            &slot.job.generation.cancel,
        ) {
            return true;
        }
        // A successful eviction is progress this slot has not been forgiven for yet: the recovery
        // bound resets, so a contention run that keeps freeing entries keeps its sized restarts,
        // one per freed entry - never a clear-all.
        slot.exhausted_restart = false;
        let Some(ceiling) = executor.pool_prompt_ceiling(&slot.session) else {
            return false;
        };
        if ceiling >= u64::from(prompt_tokens(&slot.job.prompt)) {
            return false;
        }
    }
}

fn handle_prefill_memory_plan<E: ExecutorOps>(
    executor: &mut E,
    pool: &mut Pool<'_, E::Session>,
    slots: &mut Vec<Slot<E::Session>>,
    index: usize,
    error: EngError,
    ctx: &mut PrefillPlanContext<'_>,
) -> PrefillRetryOutcome {
    let current_slot_id = slots[index].slot_id;
    slots[index].retried = true;
    let exhausted_once = slots[index].exhausted_restart;
    let terminal = size_prefill_eviction(executor, &mut slots[index]);
    if terminal {
        if remove_cancelled(executor, slots, index, ctx.shared, pool) {
            return PrefillRetryOutcome::Removed { preempted: false };
        }
        let fits_not = executor
            .pool_prompt_ceiling(&slots[index].session)
            .is_some_and(|ceiling| ceiling < u64::from(prompt_tokens(&slots[index].job.prompt)));
        if fits_not || exhausted_once {
            if let Some(outcome) =
                try_preempt_and_setup_slot(executor, pool, slots, current_slot_id, ctx)
            {
                return outcome;
            }
            fail_and_park_slot(
                executor,
                pool,
                slots,
                index,
                SlotError {
                    error,
                    stage: "prefill",
                    classify: true,
                },
                ctx.shared,
            );
            return PrefillRetryOutcome::Removed { preempted: false };
        }
        // The ONE no-save recovery after exhaustion: record it, so the next exhausted denial
        // classifies above instead of restarting again.
        slots[index].exhausted_restart = true;
    } else {
        sync_prefix_catalog(ctx.shared, executor);
    }
    let mut retried = setup_slot(executor, &mut slots[index], ctx.prefill_chunk, ctx.shared);
    while let Err(EngError::MemoryPlan(_)) = &retried {
        let slot = &slots[index];
        if !evict_for_retry(
            executor,
            Some(&slot.session),
            &slot.job.prompt,
            &slot.job.generation.cancel,
        ) {
            break;
        }
        sync_prefix_catalog(ctx.shared, executor);
        retried = setup_slot(executor, &mut slots[index], ctx.prefill_chunk, ctx.shared);
    }
    if matches!(&retried, Err(EngError::MemoryPlan(_)))
        && let Some(outcome) =
            try_preempt_and_setup_slot(executor, pool, slots, current_slot_id, ctx)
    {
        return outcome;
    }
    finish_prefill_retry(executor, pool, slots, index, retried, false, ctx.shared)
}

struct DequeuedJob {
    job: Job,
    ticket: QueueTicket,
    reserve: crate::sched::slo::PrefillReserve,
    fresh: bool,
    already_promoted: bool,
    was_waiting: bool,
    from_coalesce: bool,
    coalesce_fallback: bool,
}

enum DequeueOutcome {
    Item(Box<DequeuedJob>),
    Break,
    Continue,
    Shutdown,
}

struct AdmissionQueues<'a, S> {
    promoted_ready: &'a mut VecDeque<DiskPromoting>,
    coalesce_ready: &'a mut VecDeque<CoalesceReady>,
    waiting: &'a mut VecDeque<Waiting>,
    slots: &'a [Slot<S>],
    disk_promoting: &'a [DiskPromoting],
    disk_wait_queue: &'a VecDeque<DiskPromoting>,
    coalesce_waiting: &'a [CoalesceWaiting],
    score_waiting: &'a VecDeque<ScoreWaiter>,
    h2d_restoring: &'a Option<H2dRestoring<S>>,
    pending_cassette: &'a mut Option<PendingCassette>,
    active_total: usize,
    defer_decode_for_score: bool,
    capacity_dirty: &'a mut bool,
}

fn select_next_admission_item<E: ExecutorOps>(
    executor: &mut E,
    pool: &mut Pool<'_, E::Session>,
    jobs: &Receiver<Message>,
    queues: &mut AdmissionQueues<'_, E::Session>,
    shared: &Shared,
) -> DequeueOutcome {
    if queues.pending_cassette.is_some() {
        if queues.slots.is_empty() {
            std::thread::sleep(ASYNC_RESTORE_IDLE_POLL);
        }
        return DequeueOutcome::Break;
    }
    if !queues.defer_decode_for_score
        && queues.h2d_restoring.is_none()
        && !queues.promoted_ready.is_empty()
    {
        let dp = queues.promoted_ready.pop_front().expect("non-empty");
        return DequeueOutcome::Item(Box::new(DequeuedJob {
            job: dp.job,
            ticket: dp.ticket,
            reserve: dp.reserve,
            fresh: false,
            already_promoted: true,
            was_waiting: false,
            from_coalesce: false,
            coalesce_fallback: false,
        }));
    }
    if !queues.defer_decode_for_score && !queues.coalesce_ready.is_empty() {
        let ready = queues.coalesce_ready.pop_front().expect("non-empty");
        return DequeueOutcome::Item(Box::new(DequeuedJob {
            job: ready.job,
            ticket: ready.ticket,
            reserve: ready.reserve,
            fresh: false,
            already_promoted: false,
            was_waiting: false,
            from_coalesce: true,
            coalesce_fallback: ready.was_fallback,
        }));
    }
    if !queues.defer_decode_for_score && !queues.waiting.is_empty() {
        let mut held = queues.waiting.pop_front().expect("non-empty");
        if queues.active_total < held.live
            || (Instant::now() >= held.retry_at
                && (!pool.free.is_empty() || executor.can_admit_session()))
        {
            return DequeueOutcome::Item(Box::new(DequeuedJob {
                job: held.job,
                ticket: held.ticket,
                reserve: held.reserve,
                fresh: false,
                already_promoted: false,
                was_waiting: true,
                from_coalesce: false,
                coalesce_fallback: false,
            }));
        }
        if Instant::now() >= held.retry_at {
            held.retry_at = Instant::now() + WAIT_RETRY;
        }
        queues.waiting.push_front(held);
        return DequeueOutcome::Break;
    }
    poll_idle_or_next_message(executor, pool, jobs, queues, shared)
}

fn has_async_work<S>(queues: &AdmissionQueues<'_, S>) -> bool {
    !queues.disk_promoting.is_empty()
        || !queues.disk_wait_queue.is_empty()
        || !queues.promoted_ready.is_empty()
        || !queues.coalesce_waiting.is_empty()
        || !queues.coalesce_ready.is_empty()
        || !queues.score_waiting.is_empty()
        || queues.h2d_restoring.is_some()
}

fn idle_poll_timeout<E: ExecutorOps>(
    executor: &E,
    idle_trim: Option<Duration>,
    background: bool,
) -> Option<Duration> {
    let base_wait = match (idle_trim, background) {
        (Some(trim), true) => Some(trim.min(super::BACKGROUND_POLL)),
        (Some(trim), false) => Some(trim),
        (None, true) => Some(super::BACKGROUND_POLL),
        (None, false) => None,
    };
    match (base_wait, executor.next_background_wait()) {
        (Some(a), Some(b)) => Some(a.min(b)),
        (Some(a), None) => Some(a),
        (None, Some(b)) => Some(b),
        (None, None) => None,
    }
}

enum IdleRecv {
    Message(Option<Box<Message>>),
    Continue,
}

fn wait_for_idle_message<E: ExecutorOps>(
    executor: &mut E,
    pool: &mut Pool<'_, E::Session>,
    jobs: &Receiver<Message>,
    capacity_dirty: &mut bool,
    shared: &Shared,
) -> IdleRecv {
    shared.set_state(EngineState::Ready);
    // An executor with background work (a disk write-behind) wakes between jobs to advance it,
    // as in the single-session worker.
    let background = executor.background_pending();
    let Some(wait) = idle_poll_timeout(executor, pool.idle_trim, background) else {
        return IdleRecv::Message(jobs.recv().ok().map(Box::new));
    };
    match jobs.recv_timeout(wait) {
        Ok(message) => IdleRecv::Message(Some(Box::new(message))),
        Err(RecvTimeoutError::Timeout) => {
            if background || executor.background_pending() {
                executor.background_step();
                *capacity_dirty = true;
                shared.update_moe_heat(executor.moe_heat_report());
                shared.update_moe_evict(executor.moe_evict_report());
                if !executor.background_pending() {
                    sync_prefix_catalog(shared, executor);
                }
            }
            pool.trim(Instant::now(), 1);
            IdleRecv::Continue
        }
        Err(RecvTimeoutError::Disconnected) => IdleRecv::Message(None),
    }
}

fn poll_idle_or_next_message<E: ExecutorOps>(
    executor: &mut E,
    pool: &mut Pool<'_, E::Session>,
    jobs: &Receiver<Message>,
    queues: &mut AdmissionQueues<'_, E::Session>,
    shared: &Shared,
) -> DequeueOutcome {
    let has_async_pending = has_async_work(queues);
    let message = if queues.slots.is_empty() && has_async_pending {
        match jobs.recv_timeout(ASYNC_RESTORE_IDLE_POLL) {
            Ok(message) => Some(message),
            Err(RecvTimeoutError::Timeout) => return DequeueOutcome::Break,
            Err(RecvTimeoutError::Disconnected) => None,
        }
    } else if queues.slots.is_empty() {
        match wait_for_idle_message(executor, pool, jobs, queues.capacity_dirty, shared) {
            IdleRecv::Message(message) => message.map(|m| *m),
            IdleRecv::Continue => return DequeueOutcome::Continue,
        }
    } else {
        jobs.try_recv().ok()
    };
    let Some(message) = message else {
        if queues.slots.is_empty() && !has_async_pending {
            if let Some(line) = shared.slo.prefix_calibration_line() {
                eprintln!("{line}");
            }
            shared.set_state(EngineState::Stopped);
            return DequeueOutcome::Shutdown;
        }
        return DequeueOutcome::Break;
    };
    let (job, ticket, reserve) = match message {
        Message::Job(job, ticket, reserve) => (job, ticket, reserve),
        Message::ReconcileSlo => return DequeueOutcome::Break,
        Message::Cassette {
            op,
            on_invalidate,
            reply,
        } => {
            let view = CassetteQuiesceView {
                slots: queues.slots,
                h2d_restoring: queues.h2d_restoring,
                disk_promoting: queues.disk_promoting,
                disk_wait_queue: queues.disk_wait_queue,
                coalesce_waiting: queues.coalesce_waiting,
            };
            let pending = PendingCassette {
                op,
                on_invalidate,
                reply,
            };
            if !has_in_flight_cassette_blockers(&view) {
                run_cassette_and_reply(executor, pool, shared, pending);
                return DequeueOutcome::Continue;
            }
            // `select_next_admission_item` pauses dequeuing while `pending_cassette.is_some()`,
            // so concurrent cassette switches wait in FIFO order in the channel.
            *queues.pending_cassette = Some(pending);
            return DequeueOutcome::Break;
        }
        Message::MoeHeatSnapshot { reply } => {
            let _ = reply.send(executor.moe_heat_counts());
            return DequeueOutcome::Continue;
        }
        Message::Stop => {
            shared.stop.store(true, Ordering::SeqCst);
            return DequeueOutcome::Break;
        }
    };
    DequeueOutcome::Item(Box::new(DequeuedJob {
        job,
        ticket,
        reserve,
        fresh: true,
        already_promoted: false,
        was_waiting: false,
        from_coalesce: false,
        coalesce_fallback: false,
    }))
}

struct ScoreDispatchContext<'a> {
    slots_empty: bool,
    h2d_active: bool,
    fresh: bool,
    score_waiting: &'a mut VecDeque<ScoreWaiter>,
    jobs: &'a Receiver<Message>,
    shared: &'a Shared,
}

// Returns `false` after draining and shutting down on `EngineState::NativeFailed`.
fn handle_dequeued_score_job<E: ExecutorOps>(
    executor: &mut E,
    pool: &mut Pool<'_, E::Session>,
    incoming: ScoreWaiter,
    score: ScoreJob,
    ctx: &mut ScoreDispatchContext<'_>,
) -> bool {
    let (mut job, ticket, reserve) = incoming;
    if !executor.supports_score() {
        let error = EngError::BadRequest(
            "score: this pooled executor does not support token scoring".to_string(),
        );
        if !ctx.fresh {
            unregister(ctx.shared, &job);
        }
        ctx.shared.admission.record_rejected();
        let _ = score.reply.send(Err(error.clone()));
        send_terminal(&job.events, JobEvent::Error(error));
        drop(ticket);
        drop(reserve);
        return true;
    }
    if ctx.fresh {
        register(ctx.shared, &job);
    }
    if ctx.slots_empty && !ctx.h2d_active && ctx.score_waiting.is_empty() {
        let state = dispatch_pooled_score(executor, pool, job, score, ctx.shared);
        drop(ticket);
        drop(reserve);
        if matches!(state, EngineState::NativeFailed) {
            ctx.shared.set_state(EngineState::NativeFailed);
            for (wjob, wticket, wreserve) in ctx.score_waiting.drain(..) {
                unregister(ctx.shared, &wjob);
                cancel_unstarted(wjob);
                drop(wticket);
                drop(wreserve);
            }
            drain(ctx.jobs, reject);
            return false;
        }
    } else {
        job.score = Some(score);
        ctx.score_waiting.push_back((job, ticket, reserve));
    }
    true
}

struct ScreenContext<'a> {
    fresh: bool,
    active_total: usize,
    score_waiting: &'a VecDeque<ScoreWaiter>,
    waiting: &'a mut VecDeque<Waiting>,
    allow_decode_turn: bool,
    shared: &'a Shared,
}

fn screen_dequeued_job<E: ExecutorOps>(
    executor: &E,
    incoming: QueuedJob,
    ctx: ScreenContext<'_>,
) -> Option<QueuedJob> {
    let ScreenContext {
        fresh,
        active_total,
        score_waiting,
        waiting,
        allow_decode_turn,
        shared,
    } = ctx;
    let (job, ticket, mut reserve) = incoming;
    // A constraint this executor does not enforce is refused before the job takes a slot:
    // the alternative is a reply that silently ignores the client's `response_format`.
    if job.generation.sampler.is_constrained() && !executor.enforces_output_constraints() {
        if !fresh {
            unregister(shared, &job);
        }
        send_terminal(
            &job.events,
            JobEvent::Error(EngError::BadRequest(
                crate::sched::worker::UNENFORCED_CONSTRAINT.to_owned(),
            )),
        );
        drop(ticket);
        drop(reserve);
        return None;
    }
    shared.slo.bind_dequeued_reserve(
        &mut reserve,
        job.prompt.len(),
        job.generation.remaining_tokens(),
    );
    let prompt_for_prefix = job.prefix_boundary.map(|_| job.prompt.as_slice());
    if let Some(reject) = shared.slo.check_queue_deadline_for_prompt(
        job.arrived_at,
        prompt_for_prefix,
        job.prompt.len(),
        reserve.job_id(),
        fresh,
    ) {
        if !fresh {
            unregister(shared, &job);
        }
        shared.admission.record_rejected();
        {
            let _guard = job.span.enter();
            tracing::warn!(
                target: crate::sched::worker::JOB_TARGET,
                retry_after_secs = reject.retry_after_secs(),
                "job shed"
            );
        }
        send_terminal(
            &job.events,
            JobEvent::Overloaded {
                message: reject.message(),
                retry_after_secs: reject.retry_after_secs(),
            },
        );
        drop(ticket);
        drop(reserve);
        return None;
    }
    // Every job the worker takes past the queue deadline reports one start, so a job's span reads
    // queued, started, then its outcome. `JobEvent::Started` only fires for the fresh wake job.
    {
        let _guard = job.span.enter();
        tracing::info!(target: crate::sched::worker::JOB_TARGET, "job started");
    }
    if fresh {
        shared.set_state(EngineState::Busy);
        send_data(&job.events, JobEvent::Started);
        register(shared, &job);
    }
    if !score_waiting.is_empty() && !allow_decode_turn {
        shared.admission.record_deferred();
        waiting.push_back(Waiting {
            job,
            ticket,
            reserve,
            live: active_total.max(1),
            retry_at: Instant::now(),
        });
        return None;
    }
    Some((job, ticket, reserve))
}

struct PrefillPassContext<'a> {
    grants: &'a [usize],
    active_chunk: usize,
    piece: usize,
    prefill_chunk: usize,
    defer_save: bool,
    h2d_active: bool,
    prompt_rows: &'a mut usize,
    async_prefill_tokens: &'a mut usize,
    async_prefill_wall: &'a mut Duration,
    waiting: &'a mut VecDeque<Waiting>,
    coalesce_waiting: &'a mut Vec<CoalesceWaiting>,
    coalesce_ready: &'a mut VecDeque<CoalesceReady>,
    shared: &'a Arc<Shared>,
}

enum PrefillStepAction {
    Advance,
    Continue,
    Break,
}

fn handle_prefill_error<E: ExecutorOps>(
    executor: &mut E,
    pool: &mut Pool<'_, E::Session>,
    slots: &mut Vec<Slot<E::Session>>,
    index: usize,
    error: EngError,
    ctx: &mut PrefillPassContext<'_>,
) -> Result<PrefillStepAction, EngError> {
    if matches!(error, EngError::Backend { .. }) {
        return Err(error);
    }
    if !matches!(error, EngError::MemoryPlan(_)) {
        fail_and_park_slot(
            executor,
            pool,
            slots,
            index,
            SlotError {
                error,
                stage: "prefill",
                classify: false,
            },
            ctx.shared,
        );
        return Ok(PrefillStepAction::Continue);
    }
    let mut plan_ctx = PrefillPlanContext {
        waiting: ctx.waiting,
        h2d_active: ctx.h2d_active,
        prefill_chunk: ctx.prefill_chunk,
        shared: ctx.shared,
    };
    match handle_prefill_memory_plan(executor, pool, slots, index, error, &mut plan_ctx) {
        PrefillRetryOutcome::Restarted { preempted } => {
            *ctx.async_prefill_tokens = 0;
            *ctx.async_prefill_wall = Duration::ZERO;
            Ok(if preempted {
                PrefillStepAction::Break
            } else {
                PrefillStepAction::Advance
            })
        }
        PrefillRetryOutcome::Removed { preempted } => Ok(if preempted {
            PrefillStepAction::Break
        } else {
            PrefillStepAction::Continue
        }),
        PrefillRetryOutcome::NativeFailed(native) => Err(native),
    }
}

fn run_prefill_pass<E: ExecutorOps>(
    executor: &mut E,
    pool: &mut Pool<'_, E::Session>,
    slots: &mut Vec<Slot<E::Session>>,
    ctx: &mut PrefillPassContext<'_>,
    tick: &mut TickTimer<'_>,
) -> Result<(), EngError> {
    let mut cold = 0;
    let mut index = 0;
    while index < slots.len() {
        if slots[index].ready {
            index += 1;
            continue;
        }
        if ctx.shared.stop.load(Ordering::SeqCst) {
            break;
        }
        let pieces = ctx.grants[cold];
        cold += 1;
        if remove_cancelled(executor, slots, index, ctx.shared, pool) {
            continue;
        }
        if pieces == 0 {
            index += 1;
            continue;
        }
        let cursor = slots[index].cursor;
        let leader_id = slots[index].slot_id;
        let coalesce_min_waiter = ctx
            .coalesce_waiting
            .iter()
            .filter(|w| w.leader_id == leader_id)
            .map(|w| w.shared_len)
            .min();
        let called = Instant::now();
        let result = prefill_pieces(
            executor,
            &mut slots[index],
            ctx.active_chunk,
            pieces,
            ctx.shared,
            ctx.defer_save,
            coalesce_min_waiter,
        );
        tick.executor_call(called);
        if let Ok((pf_elapsed, saves)) = &result {
            let fed = slots[index].cursor.saturating_sub(cursor);
            TickCounters::add(&ctx.shared.ticks.prefill_rows, fed as u64);
            slots[index].reserve.consume_prefill(fed);
            *ctx.async_prefill_tokens = ctx.async_prefill_tokens.saturating_add(fed);
            *ctx.async_prefill_wall += *pf_elapsed;
            for &(saved_at, saved_ok) in saves {
                wake_coalesce_waiters(
                    leader_id,
                    saved_at,
                    saved_ok,
                    ctx.coalesce_waiting,
                    ctx.coalesce_ready,
                    &ctx.shared.ticks,
                );
            }
        }
        // A denied call can already have fed rows. Charge its grant and retry on a later tick.
        // Successful short pieces return unused rows immediately.
        *ctx.prompt_rows = ctx.prompt_rows.saturating_sub(if result.is_ok() {
            slots[index].cursor - cursor
        } else {
            pieces * ctx.piece
        });
        if let Err(error) = result {
            match handle_prefill_error(executor, pool, slots, index, error, ctx)? {
                PrefillStepAction::Advance => {}
                PrefillStepAction::Continue => continue,
                PrefillStepAction::Break => break,
            }
        }
        index += 1;
    }
    Ok(())
}

struct DecodeWindowState<'a> {
    waiting: &'a mut VecDeque<Waiting>,
    h2d_active: bool,
    async_prefill_tokens: &'a mut usize,
    async_prefill_wall: &'a mut Duration,
}

fn run_decode_window_phase<E: ExecutorOps>(
    executor: &mut E,
    pool: &mut Pool<'_, E::Session>,
    slots: &mut Vec<Slot<E::Session>>,
    state: &mut DecodeWindowState<'_>,
    tick: &mut TickTimer<'_>,
    shared: &Arc<Shared>,
) -> Result<(), EngError> {
    let count = slots.iter().filter(|slot| slot.ready).count();
    TickCounters::add(&shared.ticks.ticks, 1);
    if count == 0 {
        return Ok(());
    }
    TickCounters::add(&shared.ticks.windows, 1);
    TickCounters::add(&shared.ticks.decode_rows, count as u64);
    shared
        .ticks
        .max_window
        .fetch_max(count as u64, Ordering::Relaxed);
    let called = Instant::now();
    let entered = crate::family::mem::alloc_sampler::phase("decode");
    let batches = {
        let (mut sessions, mut generations): (Vec<_>, Vec<_>) = slots
            .iter_mut()
            .filter(|slot| slot.ready)
            .map(|slot| (&mut slot.session, &mut slot.job.generation))
            .unzip();
        executor.decode_window(&mut sessions, &mut generations)
    };
    let dec_elapsed = called.elapsed();
    let stepped = batches
        .as_ref()
        .is_ok_and(|rows| rows.iter().any(Result::is_ok));
    if entered && stepped {
        crate::family::mem::alloc_sampler::sample("decode_steady");
    }
    tick.executor_call(called);
    let dormant_snapshot = if batches.is_ok() {
        if *state.async_prefill_tokens > 0 {
            shared.slo.record_mixed_tick(
                *state.async_prefill_tokens,
                *state.async_prefill_wall,
                count,
                dec_elapsed,
            );
            *state.async_prefill_tokens = 0;
            *state.async_prefill_wall = Duration::ZERO;
        } else {
            shared.slo.record_decode_window(count, dec_elapsed);
        }
        let snap = executor.dormant_report();
        shared.update_dormant(snap);
        shared.update_moe_heat(executor.moe_heat_report());
        shared.update_moe_evict(executor.moe_evict_report());
        snap
    } else {
        None
    };
    let mut batches = match batches {
        Ok(batches) if batches.len() == count => batches,
        Ok(_) => return Err(engine_error("decode window result count mismatch")),
        Err(error) => {
            if matches!(error, EngError::Backend { .. }) {
                return Err(error);
            }
            *state.async_prefill_tokens = 0;
            *state.async_prefill_wall = Duration::ZERO;
            window_failed(slots, shared, &error);
            return Ok(());
        }
    };
    // Even a row-scoped native failure poisons the window before any token is published.
    if let Some(pos) = batches
        .iter()
        .position(|row| matches!(row, Err(EngError::Backend { .. })))
    {
        return Err(batches.swap_remove(pos).expect_err("checked backend err"));
    }
    let any_advanced = batches.iter().any(|row| row.is_ok());
    if !any_advanced
        && shared.preemption_enabled()
        && slots.len() > 1
        && batches
            .iter()
            .all(|row| matches!(row, Err(EngError::MemoryPlan(_))))
    {
        let wait_live_target = slots.len().saturating_sub(1) + usize::from(state.h2d_active);
        let preempt_ctx = PreemptContext {
            slots,
            waiting: state.waiting,
            exclude_slot_id: None,
            wait_live_target,
        };
        if preempt_victim_slot(executor, pool, preempt_ctx, shared)?.is_some() {
            *state.async_prefill_tokens = 0;
            *state.async_prefill_wall = Duration::ZERO;
            return Ok(());
        }
    }
    let emitted =
        extract_refused_decode_slots(executor, pool, slots, batches, any_advanced, shared);
    if !emitted {
        return Ok(());
    }
    // Complete deferred work once per emitted window, before dropping finished rows.
    let called = Instant::now();
    let emitted_result = executor.after_emit();
    tick.executor_call(called);
    if let Err(error) = emitted_result {
        if matches!(error, EngError::Backend { .. }) {
            return Err(error);
        }
        window_failed(slots, shared, &error);
        return Ok(());
    }
    let done: Vec<Slot<E::Session>> = slots
        .extract_if(.., |slot| slot.slow || slot.finished)
        .collect();
    retire_finished_slots(executor, pool, done, dormant_snapshot, shared)
}

enum ProcessOutcome {
    Continue,
    Break,
    Return,
    NativeFailed(EngError),
}

struct TickHousekeeping<'a, S> {
    slots: &'a mut Vec<Slot<S>>,
    waiting: &'a mut VecDeque<Waiting>,
    coalesce_waiting: &'a mut Vec<CoalesceWaiting>,
    coalesce_ready: &'a mut VecDeque<CoalesceReady>,
    disk_promoting: &'a mut Vec<DiskPromoting>,
    disk_wait_queue: &'a mut VecDeque<DiskPromoting>,
    promoted_ready: &'a mut VecDeque<DiskPromoting>,
    score_waiting: &'a VecDeque<ScoreWaiter>,
    h2d_restoring: &'a mut Option<H2dRestoring<S>>,
    next_slot_id: &'a mut u64,
    capacity_dirty: &'a mut bool,
    last_capacity_sync: &'a mut Instant,
    prev_pool_free: &'a mut usize,
    prev_slots_len: &'a mut usize,
    capacity_refresh_interval: Duration,
    prefill_chunk: usize,
}

fn run_tick_housekeeping<E: ExecutorOps>(
    executor: &mut E,
    pool: &mut Pool<'_, E::Session>,
    state: &mut TickHousekeeping<'_, E::Session>,
    jobs: &Receiver<Message>,
    shared: &Shared,
) -> Option<Duration> {
    let now_tick = Instant::now();
    if state.slots.is_empty()
        || *state.capacity_dirty
        || state.slots.len() != *state.prev_slots_len
        || pool.free.len() != *state.prev_pool_free
        || now_tick.duration_since(*state.last_capacity_sync) >= state.capacity_refresh_interval
    {
        shared.sync_session_capacity(executor.session_capacity_bounds());
        *state.capacity_dirty = false;
        *state.last_capacity_sync = now_tick;
    }
    *state.prev_pool_free = pool.free.len();
    *state.prev_slots_len = state.slots.len();
    let async_in_flight = !state.disk_promoting.is_empty()
        || !state.disk_wait_queue.is_empty()
        || !state.promoted_ready.is_empty()
        || !state.coalesce_waiting.is_empty()
        || !state.coalesce_ready.is_empty()
        || !state.score_waiting.is_empty()
        || state.h2d_restoring.is_some();
    // Pooled sessions that have idled for the trim interval go, even while other streams run;
    // an idle engine keeps one.
    pool.trim(
        Instant::now(),
        usize::from(state.slots.is_empty() && !async_in_flight),
    );
    let mut tick_admit_wall = Duration::ZERO;
    if let Some(h2d) = state.h2d_restoring.take() {
        let (next_h2d, admit_wall) = step_h2d_restore_turn(
            executor,
            pool,
            h2d,
            state.slots,
            state.next_slot_id,
            state.prefill_chunk,
            jobs,
            shared,
        )?;
        *state.h2d_restoring = next_h2d;
        tick_admit_wall += admit_wall;
    }
    advance_disk_promotes(
        executor,
        state.disk_promoting,
        state.disk_wait_queue,
        state.promoted_ready,
        shared,
    );
    if !state.slots.is_empty() && executor.background_pending() {
        let phase = if state.slots.iter().any(|slot| slot.ready) {
            crate::family::executor::BackgroundPhase::Decode
        } else {
            crate::family::executor::BackgroundPhase::Prefill
        };
        executor.background_step_phase(phase);
        *state.capacity_dirty = true;
        if !executor.background_pending() {
            sync_prefix_catalog(shared, executor);
        }
    }
    sweep_cancelled_waiters(
        state.waiting,
        state.coalesce_waiting,
        state.coalesce_ready,
        shared,
    );
    reconcile_coalesce_waiters(
        state.slots,
        state.coalesce_waiting,
        state.coalesce_ready,
        &shared.ticks,
    );
    if shared.slo.has_pending_config() {
        let mut queues = SloQueues {
            slots: state.slots,
            waiting: state.waiting,
            coalesce_waiting: state.coalesce_waiting,
            coalesce_ready: state.coalesce_ready,
            h2d_restoring: state.h2d_restoring,
            disk_promoting: state.disk_promoting,
            disk_wait_queue: state.disk_wait_queue,
            promoted_ready: state.promoted_ready,
        };
        reconcile_pending_slo_config(executor, shared, &mut queues);
    }
    Some(tick_admit_wall)
}

struct AdmitStepContext<'a, S> {
    slots: &'a mut Vec<Slot<S>>,
    waiting: &'a mut VecDeque<Waiting>,
    coalesce_waiting: &'a mut Vec<CoalesceWaiting>,
    disk_promoting: &'a mut Vec<DiskPromoting>,
    disk_wait_queue: &'a mut VecDeque<DiskPromoting>,
    score_waiting: &'a mut VecDeque<ScoreWaiter>,
    h2d_restoring: &'a mut Option<H2dRestoring<S>>,
    next_slot_id: &'a mut u64,
    tick_admit_wall: &'a mut Duration,
    allow_decode_turn: &'a mut bool,
    active_total: usize,
    prefill_chunk: usize,
    had_ready_decoders: bool,
}

fn process_dequeued_job<E: ExecutorOps>(
    executor: &mut E,
    pool: &mut Pool<'_, E::Session>,
    dequeued: DequeuedJob,
    ctx: &mut AdmitStepContext<'_, E::Session>,
    jobs: &Receiver<Message>,
    shared: &Arc<Shared>,
) -> ProcessOutcome {
    let DequeuedJob {
        mut job,
        mut ticket,
        mut reserve,
        fresh,
        already_promoted,
        was_waiting,
        from_coalesce,
        coalesce_fallback,
    } = dequeued;
    if shared.stop.load(Ordering::SeqCst) || job.generation.cancel.load(Ordering::SeqCst) {
        if !fresh {
            unregister(shared, &job);
        }
        cancel_unstarted(job);
        drop(ticket);
        drop(reserve);
        return ProcessOutcome::Continue;
    }
    if let Some(decision) = job.decision.take() {
        if !fresh {
            unregister(shared, &job);
        }
        let error = EngError::BadRequest(
            "decision: this executor does not support decision requests".to_string(),
        );
        let _ = job
            .state
            .send(JobState::at_job_end(&job.generation.sampler, None, None));
        let _ = decision.reply.send(Err(error.clone()));
        send_terminal(&job.events, JobEvent::Error(error));
        drop(ticket);
        drop(reserve);
        return ProcessOutcome::Continue;
    }
    if let Some(score) = job.score.take() {
        let mut score_ctx = ScoreDispatchContext {
            slots_empty: ctx.slots.is_empty(),
            h2d_active: ctx.h2d_restoring.is_some(),
            fresh,
            score_waiting: ctx.score_waiting,
            jobs,
            shared,
        };
        if !handle_dequeued_score_job(
            executor,
            pool,
            (job, ticket, reserve),
            score,
            &mut score_ctx,
        ) {
            return ProcessOutcome::Return;
        }
        return ProcessOutcome::Continue;
    }
    let screen_ctx = ScreenContext {
        fresh,
        active_total: ctx.active_total,
        score_waiting: ctx.score_waiting,
        waiting: ctx.waiting,
        allow_decode_turn: *ctx.allow_decode_turn,
        shared,
    };
    let Some((j, t, r)) = screen_dequeued_job(executor, (job, ticket, reserve), screen_ctx) else {
        return ProcessOutcome::Continue;
    };
    job = j;
    ticket = t;
    reserve = r;
    *ctx.allow_decode_turn = false;
    let Some((j, t, r)) = try_stage_prefix_work(
        executor,
        (job, ticket, reserve),
        ctx,
        (already_promoted, from_coalesce && !coalesce_fallback),
        shared,
    ) else {
        return ProcessOutcome::Continue;
    };
    job = j;
    ticket = t;
    reserve = r;
    match admit_prepared_job(
        executor,
        pool,
        (job, ticket, reserve),
        ctx,
        AdmitJobFlags {
            was_waiting,
            record_coalesce: from_coalesce && !coalesce_fallback,
        },
        shared,
    ) {
        AdmitOutcome::Continue => ProcessOutcome::Continue,
        AdmitOutcome::Break => ProcessOutcome::Break,
        AdmitOutcome::NativeFailed(error) => ProcessOutcome::NativeFailed(error),
    }
}

fn try_stage_prefix_work<E: ExecutorOps>(
    executor: &mut E,
    incoming: QueuedJob,
    ctx: &mut AdmitStepContext<'_, E::Session>,
    flags: (bool, bool),
    shared: &Shared,
) -> Option<QueuedJob> {
    let (already_promoted, skip_coalesce) = flags;
    let (mut job, mut ticket, mut reserve) = incoming;
    if job.resume.is_some() || already_promoted {
        return Some((job, ticket, reserve));
    }
    let Some(tip) = job.prefix_boundary else {
        return Some((job, ticket, reserve));
    };
    let coalesce_cfg = shared.coalesce_config();
    if coalesce_cfg.enabled && !skip_coalesce {
        let (j, t, r) = try_coalesce_follower(
            executor,
            ctx.slots,
            ctx.coalesce_waiting,
            tip,
            (job, ticket, reserve),
            coalesce_cfg,
        )?;
        job = j;
        ticket = t;
        reserve = r;
    }
    let Ok(eff_scope) =
        super::effective_cache_scope(executor, job.tenant_scope.as_deref(), job.reasoning_effort)
    else {
        return Some((job, ticket, reserve));
    };
    executor.set_tenant_scope(eff_scope.as_deref());
    match executor.start_async_disk_promote(
        &job.prompt,
        Some(tip),
        Arc::clone(&job.generation.cancel),
    ) {
        crate::family::executor::AsyncDiskPromoteStart::Started(promote_id) => {
            ctx.disk_promoting.push(DiskPromoting {
                promote_id,
                job,
                ticket,
                reserve,
            });
            None
        }
        crate::family::executor::AsyncDiskPromoteStart::Busy => {
            ctx.disk_wait_queue.push_back(DiskPromoting {
                promote_id: 0,
                job,
                ticket,
                reserve,
            });
            None
        }
        crate::family::executor::AsyncDiskPromoteStart::NotNeeded => Some((job, ticket, reserve)),
    }
}

struct AdmitJobFlags {
    was_waiting: bool,
    record_coalesce: bool,
}

fn admit_prepared_job<E: ExecutorOps>(
    executor: &mut E,
    pool: &mut Pool<'_, E::Session>,
    incoming: QueuedJob,
    ctx: &mut AdmitStepContext<'_, E::Session>,
    flags: AdmitJobFlags,
    shared: &Arc<Shared>,
) -> AdmitOutcome {
    let AdmitJobFlags {
        was_waiting,
        record_coalesce,
    } = flags;
    let (job, ticket, mut reserve) = incoming;
    // The qualification fault fails this job before any executor call, the way a window's device
    // error fails the worker.
    if let Some(error) = injected_fault() {
        job.generation.cancel.store(true, Ordering::SeqCst);
        send_terminal(&job.events, JobEvent::Error(copy_error(&error)));
        job_failed(&job.span, "fault");
        drop(ticket);
        drop(reserve);
        return AdmitOutcome::NativeFailed(error);
    }
    let events = job.events.clone();
    let span = job.span.clone();
    let cancel = Arc::clone(&job.generation.cancel);
    let prompt_len = prompt_tokens(&job.prompt);
    let allow_async_h2d = ctx.h2d_restoring.is_none();
    let admit_t0 = Instant::now();
    let mut current_job = job;
    let mut tried_preempt = false;
    loop {
        match admit(
            executor,
            pool,
            current_job,
            ctx.prefill_chunk,
            shared,
            allow_async_h2d && !tried_preempt,
        ) {
            Ok(BuiltSlot::Ready(mut slot)) => {
                *ctx.tick_admit_wall += admit_t0.elapsed();
                shared.admission.record_admitted();
                drop(ticket);
                reserve.reconcile_after_restore(slot.job.prompt.len(), slot.cursor);
                slot.reserve = reserve;
                if record_coalesce && slot.cursor > 0 {
                    TickCounters::add(&shared.ticks.coalesced_followers, 1);
                    TickCounters::add(&shared.ticks.coalesced_tokens_saved, slot.cursor as u64);
                }
                slot.slot_id = *ctx.next_slot_id;
                *ctx.next_slot_id = ctx.next_slot_id.wrapping_add(1);
                ctx.slots.push(slot);
                return AdmitOutcome::Continue;
            }
            Ok(BuiltSlot::AsyncH2d {
                slot,
                restored,
                restore_started,
            }) => {
                let mut h2d_ctx = AsyncH2dContext {
                    slots: ctx.slots,
                    h2d_restoring: ctx.h2d_restoring,
                    next_slot_id: ctx.next_slot_id,
                    tick_admit_wall: ctx.tick_admit_wall,
                    prefill_chunk: ctx.prefill_chunk,
                    had_ready_decoders: ctx.had_ready_decoders,
                    shared,
                };
                let pending = AsyncH2dPending {
                    slot,
                    ticket,
                    reserve,
                    restored,
                    restore_started,
                    admit_t0,
                    from_coalesce: record_coalesce,
                    events,
                    span,
                };
                return handle_admit_async_h2d(executor, &mut h2d_ctx, pending);
            }
            Err((error @ EngError::MemoryPlan(_), job_back))
                if !tried_preempt
                    && job_back.resume.is_none()
                    && shared.preemption_enabled()
                    && !cancel.load(Ordering::SeqCst)
                    && !ctx.slots.is_empty() =>
            {
                tried_preempt = true;
                let wait_live_target = ctx.slots.len() + usize::from(ctx.h2d_restoring.is_some());
                let preempt_ctx = PreemptContext {
                    slots: ctx.slots,
                    waiting: ctx.waiting,
                    exclude_slot_id: None,
                    wait_live_target,
                };
                match preempt_victim_slot(executor, pool, preempt_ctx, shared) {
                    Ok(Some(_)) => {
                        current_job = *job_back;
                        continue;
                    }
                    Ok(None) => {
                        let active_now = ctx.slots.len() + usize::from(ctx.h2d_restoring.is_some());
                        let failure = AdmitFailure {
                            error,
                            job_back,
                            ticket,
                            reserve,
                            active_now,
                            was_waiting,
                            events,
                            span,
                            cancel,
                            prompt_len,
                        };
                        return handle_admit_error(shared, ctx.waiting, failure);
                    }
                    Err(native) => {
                        drop(ticket);
                        drop(reserve);
                        return AdmitOutcome::NativeFailed(native);
                    }
                }
            }
            Err((error, job_back)) => {
                let active_now = ctx.slots.len() + usize::from(ctx.h2d_restoring.is_some());
                let failure = AdmitFailure {
                    error,
                    job_back,
                    ticket,
                    reserve,
                    active_now,
                    was_waiting,
                    events,
                    span,
                    cancel,
                    prompt_len,
                };
                return handle_admit_error(shared, ctx.waiting, failure);
            }
        }
    }
}

// A decode row advances one sequence. A prefill row feeds one prompt token.
// Reserve the ready rows first, then share the remaining rows among cold slots.
fn promote_ready_slots<S>(slots: &mut [Slot<S>]) -> usize {
    let mut prompt_slots = 0;
    for slot in slots {
        let was_ready = slot.ready;
        slot.ready |= slot.can_start_decode();
        if slot.ready && !was_ready {
            slot.reserve.mark_decoding();
        }
        prompt_slots += usize::from(!slot.ready);
    }
    prompt_slots
}

// A prompt that finished this tick can join the same window if a row remains.
fn join_finished_prefills<S>(slots: &mut [Slot<S>], mut prompt_rows: usize) {
    for slot in slots {
        if prompt_rows == 0 {
            break;
        }
        if !slot.ready && slot.can_start_decode() {
            slot.ready = true;
            slot.reserve.mark_decoding();
            prompt_rows -= 1;
        }
    }
}

struct AdmissionLoopState<'a, S> {
    slots: &'a mut Vec<Slot<S>>,
    waiting: &'a mut VecDeque<Waiting>,
    coalesce_waiting: &'a mut Vec<CoalesceWaiting>,
    coalesce_ready: &'a mut VecDeque<CoalesceReady>,
    disk_promoting: &'a mut Vec<DiskPromoting>,
    disk_wait_queue: &'a mut VecDeque<DiskPromoting>,
    promoted_ready: &'a mut VecDeque<DiskPromoting>,
    score_waiting: &'a mut VecDeque<ScoreWaiter>,
    h2d_restoring: &'a mut Option<H2dRestoring<S>>,
    pending_cassette: &'a mut Option<PendingCassette>,
    next_slot_id: &'a mut u64,
    tick_admit_wall: &'a mut Duration,
    allow_decode_turn: &'a mut bool,
    capacity_dirty: &'a mut bool,
    prefill_chunk: usize,
    max_seqs: usize,
}

// Returns `false` when the worker must return immediately (shutdown or native failure).
fn run_admission_loop<E: ExecutorOps>(
    executor: &mut E,
    pool: &mut Pool<'_, E::Session>,
    state: &mut AdmissionLoopState<'_, E::Session>,
    jobs: &Receiver<Message>,
    shared: &Arc<Shared>,
) -> bool {
    // Bound queue polling as well as live sessions. A stream of cancelled submissions
    // must not starve the jobs already decoding.
    let had_ready_decoders = state.slots.iter().any(|slot| slot.ready);
    for _ in 0..QUEUE_CAPACITY {
        let active_total = state.slots.len() + usize::from(state.h2d_restoring.is_some());
        if active_total >= state.max_seqs || (had_ready_decoders && state.h2d_restoring.is_some()) {
            break;
        }
        let defer_decode_for_score = !state.score_waiting.is_empty() && !*state.allow_decode_turn;
        let mut admit_queues = AdmissionQueues {
            promoted_ready: state.promoted_ready,
            coalesce_ready: state.coalesce_ready,
            waiting: state.waiting,
            slots: state.slots,
            disk_promoting: state.disk_promoting,
            disk_wait_queue: state.disk_wait_queue,
            coalesce_waiting: state.coalesce_waiting,
            score_waiting: state.score_waiting,
            h2d_restoring: state.h2d_restoring,
            pending_cassette: state.pending_cassette,
            active_total,
            defer_decode_for_score,
            capacity_dirty: state.capacity_dirty,
        };
        let dequeued =
            match select_next_admission_item(executor, pool, jobs, &mut admit_queues, shared) {
                DequeueOutcome::Item(item) => *item,
                DequeueOutcome::Break => break,
                DequeueOutcome::Continue => continue,
                DequeueOutcome::Shutdown => return false,
            };
        let mut admit_step = AdmitStepContext {
            slots: state.slots,
            waiting: state.waiting,
            coalesce_waiting: state.coalesce_waiting,
            disk_promoting: state.disk_promoting,
            disk_wait_queue: state.disk_wait_queue,
            score_waiting: state.score_waiting,
            h2d_restoring: state.h2d_restoring,
            next_slot_id: state.next_slot_id,
            tick_admit_wall: state.tick_admit_wall,
            allow_decode_turn: state.allow_decode_turn,
            active_total,
            prefill_chunk: state.prefill_chunk,
            had_ready_decoders,
        };
        match process_dequeued_job(executor, pool, dequeued, &mut admit_step, jobs, shared) {
            ProcessOutcome::Continue => {}
            ProcessOutcome::Break => break,
            ProcessOutcome::Return => return false,
            ProcessOutcome::NativeFailed(error) => {
                native_failed(shared, jobs, &error);
                return false;
            }
        }
    }
    true
}

#[cfg(test)]
#[path = "batch_worker_tests.rs"]
mod tests;
