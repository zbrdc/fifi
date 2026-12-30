//! Bounded two-round in-flight decode pipeline and deferred resource release.
//!
//! Overlaps device execution of round `r + 1` with host post-processing of round `r`:
//!
//! - At most [`MAX_IN_FLIGHT_ROUNDS`] (2) rounds may be queued simultaneously.
//! - Each queued round records the speculative/optimistic starting position `assumed_pos` and token
//!   count `nextn` it expected from prior rounds.
//! - On commit of `accepted_tokens <= nextn` by the oldest round, its position overshoot
//!   `overshoot = nextn - accepted_tokens` shifts the next queued round's effective starting
//!   position (`corrected_pos = next_assumed_pos - overshoot`). This keeps device `seqlen_k`
//!   identical to synchronous one-round execution.
//! - For an oldest round that hits EOS or a stop condition while round `r + 1` is already in
//!   flight, the pipeline marks round `r + 1` as `NoOp`. Its eventual completion emits zero
//!   tokens, leaves the committed position unchanged, and blocks further round submissions
//!   until [`InFlightPipeline::flush_all`].
//! - The pipeline defers per-round metadata/resources `M` (for example device buffers or completion
//!   events) by one completion step before returning them in `ready_to_release`. This ensures no
//!   handle is freed while still referenced by an in-flight graph.

use std::collections::VecDeque;

use crate::EngError;
use crate::family::step::section_timing::{PING_PONG_BANKS, PingPongBank};
use crate::kernels::sync_guard;

/// Maximum number of rounds permitted in flight simultaneously.
pub(crate) const MAX_IN_FLIGHT_ROUNDS: usize = 2;

const _: () = assert!(MAX_IN_FLIGHT_ROUNDS == PING_PONG_BANKS);

/// Environment switch enabling bounded two-round async overlap (default off, `=0` rollback).
pub(crate) const ASYNC_OVERLAP_ENV: &str = "FIFI_ASYNC_OVERLAP";

/// Parses the strict tri-state `FIFI_ASYNC_OVERLAP` override.
///
/// Unset, empty, or blank returns `Ok(false)`. `1`, `true`, and `on` return `Ok(true)`.
/// `0`, `false`, `off`, and `no` return `Ok(false)`.
/// Other values return [`EngError::BadRequest`].
pub(crate) fn parse_async_overlap(raw: Option<&str>) -> Result<bool, EngError> {
    let Some(trimmed) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
        return Ok(false);
    };
    crate::env_switch::parse_bool_word(trimmed, true).ok_or_else(|| {
        EngError::BadRequest(format!(
            "{ASYNC_OVERLAP_ENV} accepts 1, true, on, 0, false, off or no; got {trimmed:?}"
        ))
    })
}

/// Reads and validates [`ASYNC_OVERLAP_ENV`] through the shared env resolver.
pub(crate) fn async_overlap_enabled() -> Result<bool, EngError> {
    let raw = crate::env_switch::read_env_opt(ASYNC_OVERLAP_ENV, std::env::var(ASYNC_OVERLAP_ENV))
        .map_err(EngError::BadRequest)?;
    parse_async_overlap(raw.as_deref())
}

/// Explicit backend capability status for bounded two-round async overlap.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum AsyncOverlapSupport {
    /// Backend supports overlapping consecutive rounds.
    Supported {
        max_in_flight_rounds: usize,
        double_buffered_io: bool,
        event_ping_pong: bool,
    },
    /// Backend runs synchronous one-round steps.
    Unsupported {
        backend: &'static str,
        reason: &'static str,
    },
}

impl AsyncOverlapSupport {
    /// Returns the active in-flight round limit for the requested mode.
    ///
    /// A false `requested_async` flag or an unsupported backend selects `1`.
    pub(crate) const fn effective_max_in_flight(self, requested_async: bool) -> usize {
        if !requested_async {
            return 1;
        }
        match self {
            Self::Supported {
                max_in_flight_rounds,
                ..
            } => {
                if max_in_flight_rounds >= MAX_IN_FLIGHT_ROUNDS {
                    MAX_IN_FLIGHT_ROUNDS
                } else if max_in_flight_rounds < 1 {
                    1
                } else {
                    max_in_flight_rounds
                }
            }
            Self::Unsupported { .. } => 1,
        }
    }

    /// Reports true for active two-round overlap.
    pub(crate) const fn is_overlap_active(self, requested_async: bool) -> bool {
        self.effective_max_in_flight(requested_async) >= 2
    }
}

/// Reports the async overlap capability of the compiled backend.
pub(crate) const fn async_overlap_support() -> AsyncOverlapSupport {
    #[cfg(feature = "native-cuda")]
    {
        AsyncOverlapSupport::Supported {
            max_in_flight_rounds: MAX_IN_FLIGHT_ROUNDS,
            double_buffered_io: true,
            event_ping_pong: true,
        }
    }
    #[cfg(all(
        not(feature = "native-cuda"),
        feature = "native-metal",
        target_os = "macos",
        target_arch = "aarch64"
    ))]
    {
        AsyncOverlapSupport::Unsupported {
            backend: "metal",
            reason: "Metal async two-round overlap driver is not wired yet",
        }
    }
    #[cfg(all(
        not(feature = "native-cuda"),
        not(all(feature = "native-metal", target_os = "macos", target_arch = "aarch64"))
    ))]
    {
        AsyncOverlapSupport::Unsupported {
            backend: "cpu",
            reason: "CPU execution runs synchronous single-round steps",
        }
    }
}

/// Immutable dispatch identity of one queued decode round.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct RoundKey {
    /// Monotonically increasing identifier assigned as the round enters the queue.
    pub(crate) round_id: u64,
    /// Optimistic starting position assumed at round queue time.
    pub(crate) assumed_pos: usize,
    /// Number of tokens evaluated by this round (`>= 1`).
    pub(crate) nextn: usize,
}

/// Disposition of a completed in-flight round.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum RoundOutcome {
    /// Round committed `accepted_tokens` tokens to the output stream.
    Committed {
        accepted_tokens: usize,
        hit_stop: bool,
    },
    /// Round was cancelled after an earlier stop or explicit abort. Outputs are discarded.
    NoOp,
}

/// Result returned after the oldest in-flight round finishes on the device.
#[derive(Debug, PartialEq, Eq)]
pub(crate) struct RoundCommit<M> {
    /// Original identity of the completed round.
    pub(crate) key: RoundKey,
    /// Effective starting position of this round after any preceding overshoot correction.
    pub(crate) effective_pos: usize,
    /// Committed sequence position after applying this round. It is
    /// `effective_pos + emitted_tokens` for a committed round, and unchanged
    /// on [`RoundOutcome::NoOp`].
    pub(crate) committed_pos: usize,
    /// Tokens emitted by this round (`0` on [`RoundOutcome::NoOp`]).
    pub(crate) emitted_tokens: usize,
    /// Exact device position overshoot (`nextn - accepted_tokens`, or `0` on `NoOp`).
    pub(crate) overshoot: usize,
    /// Adjusted effective position for an active still-in-flight next round.
    pub(crate) next_corrected_pos: Option<usize>,
    /// Whether the round committed or became a discarded no-op.
    pub(crate) outcome: RoundOutcome,
    /// Resource metadata deferred from the prior completed round, now safe to release.
    pub(crate) ready_to_release: Option<M>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SlotMode {
    Active,
    NoOp,
}

#[derive(Debug)]
struct InFlightSlot<M> {
    key: RoundKey,
    effective_pos: usize,
    mode: SlotMode,
    metadata: M,
}

/// Bounded two-round in-flight decode pipeline with one-step deferred release of `M`.
#[derive(Debug)]
pub(crate) struct InFlightPipeline<M> {
    next_round_id: u64,
    committed_pos: usize,
    stopped: bool,
    in_flight: VecDeque<InFlightSlot<M>>,
    deferred_release: VecDeque<M>,
}

impl<M> Default for InFlightPipeline<M> {
    fn default() -> Self {
        Self::new(0)
    }
}

impl<M> InFlightPipeline<M> {
    /// Creates an empty pipeline starting at `initial_pos`.
    pub(crate) fn new(initial_pos: usize) -> Self {
        Self {
            next_round_id: 0,
            committed_pos: initial_pos,
            stopped: false,
            in_flight: VecDeque::with_capacity(MAX_IN_FLIGHT_ROUNDS),
            deferred_release: VecDeque::new(),
        }
    }

    /// Queues a new decode round with optimistic starting position `assumed_pos`, token count
    /// `nextn`, and per-round deferred resource handle `metadata`.
    ///
    /// Refuses in three cases: `nextn == 0`, the pipeline already has
    /// [`MAX_IN_FLIGHT_ROUNDS`] rounds in flight, or the pipeline was stopped/aborted without
    /// a flush via [`Self::flush_all`].
    pub(crate) fn begin_round(
        &mut self,
        assumed_pos: usize,
        nextn: usize,
        metadata: M,
    ) -> Result<RoundKey, EngError> {
        if nextn == 0 {
            return Err(EngError::BadRequest(
                "async pipeline: nextn must be at least 1".to_owned(),
            ));
        }
        if self.stopped {
            return Err(EngError::BadRequest(
                "async pipeline: stopped or aborted pipeline requires flush_all before beginning a new round".to_owned(),
            ));
        }
        if self.in_flight.len() >= MAX_IN_FLIGHT_ROUNDS {
            return Err(EngError::BadRequest(format!(
                "async pipeline: already at maximum depth {MAX_IN_FLIGHT_ROUNDS}"
            )));
        }

        let key = RoundKey {
            round_id: self.next_round_id,
            assumed_pos,
            nextn,
        };
        self.next_round_id = self.next_round_id.wrapping_add(1);
        self.in_flight.push_back(InFlightSlot {
            key,
            effective_pos: assumed_pos,
            mode: SlotMode::Active,
            metadata,
        });
        Ok(key)
    }

    /// Completes the oldest in-flight round and applies overshoot correction to any queued
    /// successor. It also suppresses the successor to `NoOp` on stop and defers release of this
    /// round's metadata by one step.
    pub(crate) fn complete_oldest(
        &mut self,
        accepted_tokens: usize,
        hit_eos_or_stop: bool,
    ) -> Result<RoundCommit<M>, EngError> {
        let Some(front) = self.in_flight.front() else {
            return Err(EngError::BadRequest(
                "async pipeline: no in-flight round to complete".to_owned(),
            ));
        };

        if front.mode == SlotMode::Active {
            if accepted_tokens > front.key.nextn {
                return Err(EngError::BadRequest(format!(
                    "async pipeline: accepted_tokens ({accepted_tokens}) exceeds round nextn ({})",
                    front.key.nextn
                )));
            }
            let overshoot = front.key.nextn - accepted_tokens;
            if let Some(next) = self.in_flight.get(1)
                && next.mode == SlotMode::Active
                && !hit_eos_or_stop
                && next.effective_pos < overshoot
            {
                return Err(EngError::BadRequest(format!(
                    "async pipeline: overshoot ({overshoot}) exceeds next round effective_pos ({})",
                    next.effective_pos
                )));
            }
            if front.effective_pos.checked_add(accepted_tokens).is_none() {
                return Err(EngError::BadRequest(
                    "async pipeline: committed position overflows usize".to_owned(),
                ));
            }
        }

        let slot = self
            .in_flight
            .pop_front()
            .expect("front checked immediately above");
        let ready_to_release = self.deferred_release.pop_front();
        self.deferred_release.push_back(slot.metadata);

        if slot.mode == SlotMode::NoOp {
            return Ok(RoundCommit {
                key: slot.key,
                effective_pos: slot.effective_pos,
                committed_pos: self.committed_pos,
                emitted_tokens: 0,
                overshoot: 0,
                next_corrected_pos: None,
                outcome: RoundOutcome::NoOp,
                ready_to_release,
            });
        }

        let overshoot = slot.key.nextn.saturating_sub(accepted_tokens);
        self.committed_pos = slot.effective_pos + accepted_tokens;

        let next_corrected_pos = if hit_eos_or_stop {
            self.stopped = true;
            for trailing in &mut self.in_flight {
                trailing.mode = SlotMode::NoOp;
            }
            None
        } else if let Some(next) = self.in_flight.front_mut() {
            if next.mode == SlotMode::Active {
                next.effective_pos -= overshoot;
                Some(next.effective_pos)
            } else {
                None
            }
        } else {
            None
        };

        Ok(RoundCommit {
            key: slot.key,
            effective_pos: slot.effective_pos,
            committed_pos: self.committed_pos,
            emitted_tokens: accepted_tokens,
            overshoot,
            next_corrected_pos,
            outcome: RoundOutcome::Committed {
                accepted_tokens,
                hit_stop: hit_eos_or_stop,
            },
            ready_to_release,
        })
    }

    /// Marks every currently in-flight round as `NoOp` and blocks new rounds until
    /// [`Self::flush_all`].
    pub(crate) fn abort_active(&mut self) {
        self.stopped = true;
        for slot in &mut self.in_flight {
            slot.mode = SlotMode::NoOp;
        }
    }

    /// Drains all deferred releases (and any uncompleted in-flight metadata) in FIFO order. It also
    /// clears the stopped state so the pipeline is clean for a prefill step or session reset.
    pub(crate) fn flush_all(&mut self) -> Vec<M> {
        let mut released = Vec::with_capacity(self.deferred_release.len() + self.in_flight.len());
        released.extend(self.deferred_release.drain(..));
        released.extend(self.in_flight.drain(..).map(|slot| slot.metadata));
        self.stopped = false;
        released
    }

    pub(crate) fn in_flight_len(&self) -> usize {
        self.in_flight.len()
    }

    pub(crate) fn deferred_release_len(&self) -> usize {
        self.deferred_release.len()
    }

    pub(crate) fn committed_pos(&self) -> usize {
        self.committed_pos
    }

    pub(crate) fn is_stopped(&self) -> bool {
        self.stopped
    }

    pub(crate) fn next_round_id(&self) -> u64 {
        self.next_round_id
    }

    /// Effective starting position of the oldest in-flight round, where one exists.
    pub(crate) fn peek_oldest_effective_pos(&self) -> Option<usize> {
        self.in_flight.front().map(|slot| slot.effective_pos)
    }
}

/// Dispatch parameters supplied to the enqueue closure of [`TwoRoundOverlapDriver`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct RoundLaunch {
    pub(crate) round_id: u64,
    pub(crate) assumed_pos: usize,
    pub(crate) nextn: usize,
}

#[derive(Debug, PartialEq, Eq)]
struct DriverSlot<M> {
    metadata: M,
    timing_bank: Option<usize>,
}

/// Completion record returned by [`TwoRoundOverlapDriver::complete_oldest`].
#[derive(Debug, PartialEq, Eq)]
pub(crate) struct OverlapCommit<M> {
    pub(crate) commit: RoundCommit<M>,
    pub(crate) completed_bank: Option<usize>,
    pub(crate) released_bank: Option<usize>,
}

/// Reusable two-round overlap driver over [`InFlightPipeline`] and optional [`PingPongBank`].
///
/// Runs round enqueue closures inside [`sync_guard::run_no_sync`].
/// Defers release of round metadata `M` by one completion step.
/// Falls back to depth `1` on disabled switch or unsupported backend.
///
/// Slice 2b note (`LoopStep::decode_token` with `[MappedBuf; 2]` and `step_advance`):
/// on EOS or stop overshoot, a queued `NoOp` round still mutates GPU KV and recurrent state
/// at `pos + 1`. Slice 2b must roll back one step or restrict overlap to reset-safe sessions.
#[derive(Debug)]
pub(crate) struct TwoRoundOverlapDriver<M> {
    pipeline: InFlightPipeline<DriverSlot<M>>,
    support: AsyncOverlapSupport,
    max_depth: usize,
    timing: Option<PingPongBank>,
    timing_started: bool,
    max_concurrent_in_flight: usize,
}

impl<M> TwoRoundOverlapDriver<M> {
    /// Creates a driver starting at `initial_pos`.
    pub(crate) fn new(
        initial_pos: usize,
        requested_async: bool,
        support: AsyncOverlapSupport,
        with_timing: bool,
    ) -> Self {
        let max_depth = support.effective_max_in_flight(requested_async);
        Self {
            pipeline: InFlightPipeline::new(initial_pos),
            support,
            max_depth,
            timing: with_timing.then(PingPongBank::new),
            timing_started: false,
            max_concurrent_in_flight: 0,
        }
    }

    /// Creates a driver using [`async_overlap_enabled`] and [`async_overlap_support`].
    pub(crate) fn from_env(initial_pos: usize, with_timing: bool) -> Result<Self, EngError> {
        let requested = async_overlap_enabled()?;
        Ok(Self::new(
            initial_pos,
            requested,
            async_overlap_support(),
            with_timing,
        ))
    }

    /// Active maximum in-flight round depth (`1` for sync fallback, `2` for overlap).
    pub(crate) fn max_depth(&self) -> usize {
        self.max_depth
    }

    /// Backend capability descriptor recorded at construction.
    pub(crate) fn support(&self) -> AsyncOverlapSupport {
        self.support
    }

    /// Highest concurrent in-flight depth observed since construction.
    pub(crate) fn max_concurrent_in_flight(&self) -> usize {
        self.max_concurrent_in_flight
    }

    pub(crate) fn in_flight_len(&self) -> usize {
        self.pipeline.in_flight_len()
    }

    pub(crate) fn deferred_release_len(&self) -> usize {
        self.pipeline.deferred_release_len()
    }

    pub(crate) fn committed_pos(&self) -> usize {
        self.pipeline.committed_pos()
    }

    pub(crate) fn is_stopped(&self) -> bool {
        self.pipeline.is_stopped()
    }

    /// Optional section-timing bank state machine coupled to this driver.
    pub(crate) fn timing_bank(&self) -> Option<&PingPongBank> {
        self.timing.as_ref()
    }

    /// Marks `bank` read on the coupled [`PingPongBank`].
    pub(crate) fn mark_timing_read(&mut self, bank: usize) {
        if let Some(timing) = self.timing.as_mut() {
            timing.mark_read(bank);
        }
    }

    fn validate_begin(&self, nextn: usize) -> Result<Option<usize>, EngError> {
        if nextn == 0 {
            return Err(EngError::BadRequest(
                "async overlap driver: nextn must be at least 1".to_owned(),
            ));
        }
        if self.pipeline.is_stopped() {
            return Err(EngError::BadRequest(
                "async overlap driver: stopped pipeline requires flush_all before beginning a new round"
                    .to_owned(),
            ));
        }
        if self.pipeline.in_flight_len() >= self.max_depth {
            return Err(EngError::BadRequest(format!(
                "async overlap driver: already at active depth {}",
                self.max_depth
            )));
        }
        match self.timing.as_ref() {
            Some(timing) => timing.ensure_next_bank_free().map(Some),
            None => Ok(None),
        }
    }

    /// Enqueues one round inside [`sync_guard::run_no_sync`] and records it in the pipeline.
    ///
    /// On enqueue failure, aborts active rounds without pushing the failed round.
    pub(crate) fn begin_round_with<E>(
        &mut self,
        assumed_pos: usize,
        nextn: usize,
        metadata: M,
        enqueue: E,
    ) -> Result<(RoundKey, Option<usize>), EngError>
    where
        E: FnOnce(RoundLaunch, Option<usize>) -> Result<(), EngError>,
    {
        let bank_hint = self.validate_begin(nextn)?;
        let launch = RoundLaunch {
            round_id: self.pipeline.next_round_id(),
            assumed_pos,
            nextn,
        };
        if let Err(err) = sync_guard::run_no_sync(|| enqueue(launch, bank_hint)) {
            self.abort_active();
            return Err(err);
        }
        if let Some(timing) = self.timing.as_mut() {
            let reserved = match timing.begin_launch(self.timing_started) {
                Ok(bank) => bank,
                Err(err) => {
                    self.abort_active();
                    return Err(err);
                }
            };
            debug_assert_eq!(Some(reserved), bank_hint);
            self.timing_started = true;
        }
        let slot = DriverSlot {
            metadata,
            timing_bank: bank_hint,
        };
        let key = match self.pipeline.begin_round(assumed_pos, nextn, slot) {
            Ok(key) => key,
            Err(err) => {
                self.abort_active();
                return Err(err);
            }
        };
        self.max_concurrent_in_flight = self
            .max_concurrent_in_flight
            .max(self.pipeline.in_flight_len());
        Ok((key, bank_hint))
    }

    /// Completes the oldest in-flight round and advances any coupled [`PingPongBank`] in FIFO
    /// order.
    ///
    /// Invalid completion inputs return [`EngError::BadRequest`] with state unchanged.
    pub(crate) fn complete_oldest(
        &mut self,
        accepted_tokens: usize,
        hit_eos_or_stop: bool,
    ) -> Result<OverlapCommit<M>, EngError> {
        let raw = self
            .pipeline
            .complete_oldest(accepted_tokens, hit_eos_or_stop)?;
        let completed_bank = match self.timing.as_mut() {
            Some(timing) => timing.complete_in_flight()?,
            None => None,
        };
        let (ready_to_release, released_bank) = match raw.ready_to_release {
            Some(slot) => (Some(slot.metadata), slot.timing_bank),
            None => (None, None),
        };
        let commit = RoundCommit {
            key: raw.key,
            effective_pos: raw.effective_pos,
            committed_pos: raw.committed_pos,
            emitted_tokens: raw.emitted_tokens,
            overshoot: raw.overshoot,
            next_corrected_pos: raw.next_corrected_pos,
            outcome: raw.outcome,
            ready_to_release,
        };
        Ok(OverlapCommit {
            commit,
            completed_bank,
            released_bank,
        })
    }

    /// Marks every active round as `NoOp` and blocks new submissions until [`Self::flush_all`].
    pub(crate) fn abort_active(&mut self) {
        self.pipeline.abort_active();
    }

    /// Drains deferred and uncompleted slots in FIFO order and resets timing bank flags.
    pub(crate) fn flush_all(&mut self) -> Vec<M> {
        self.flush_slots()
            .into_iter()
            .map(|slot| slot.metadata)
            .collect()
    }

    fn flush_slots(&mut self) -> Vec<DriverSlot<M>> {
        let drained = self.pipeline.flush_all();
        if let Some(timing) = self.timing.as_mut() {
            timing.reset();
        }
        self.timing_started = false;
        drained
    }

    fn abort_and_release(
        &mut self,
        sync_device: Option<&mut dyn FnMut() -> Result<(), EngError>>,
        on_release: &mut impl FnMut(M, Option<usize>),
        orig_err: EngError,
    ) -> EngError {
        self.abort_active();
        if let Some(sync) = sync_device
            && let Err(sync_err) = sync()
        {
            return EngError::Backend {
                operation: "async_overlap.abort_sync",
                message: format!(
                    "device sync failed ({}) during abort after error ({})",
                    sync_err.describe(),
                    orig_err.describe()
                ),
            };
        }
        for slot in self.flush_slots() {
            on_release(slot.metadata, slot.timing_bank);
        }
        orig_err
    }

    fn refill_rounds<P, E>(
        &mut self,
        pending: &mut VecDeque<(RoundKey, Option<usize>)>,
        next_assumed_pos: &mut usize,
        next_plan: &mut P,
        enqueue: &mut E,
    ) -> Result<(), EngError>
    where
        P: FnMut() -> Option<(usize, M)>,
        E: FnMut(RoundLaunch, Option<usize>) -> Result<(), EngError>,
    {
        while !self.is_stopped() && self.in_flight_len() < self.max_depth {
            let Some((nextn, metadata)) = next_plan() else {
                break;
            };
            let (key, bank) =
                self.begin_round_with(*next_assumed_pos, nextn, metadata, &mut *enqueue)?;
            pending.push_back((key, bank));
            *next_assumed_pos += nextn;
        }
        Ok(())
    }

    /// Drives rounds at the active depth (`1` sync or `2` overlapped) until drained or stopped.
    ///
    /// Runs `enqueue` inside [`sync_guard::run_no_sync`].
    /// Calls `on_commit` for round `r` while round `r + 1` stays in flight.
    /// Calls `abort_active` and `flush_all` on stop or error.
    /// On an error path, `on_release` can receive still-in-flight resources.
    /// GPU callers must use [`Self::drive_rounds_synced`] or synchronize the device before freeing
    /// handles from an error path.
    pub(crate) fn drive_rounds<P, E, C, H, R>(
        &mut self,
        next_plan: P,
        enqueue: E,
        complete: C,
        on_commit: H,
        on_release: R,
    ) -> Result<usize, EngError>
    where
        P: FnMut() -> Option<(usize, M)>,
        E: FnMut(RoundLaunch, Option<usize>) -> Result<(), EngError>,
        C: FnMut(RoundKey, Option<usize>) -> Result<(usize, bool), EngError>,
        H: FnMut(&OverlapCommit<M>) -> Result<(), EngError>,
        R: FnMut(M, Option<usize>),
    {
        self.drive_rounds_inner(None, next_plan, enqueue, complete, on_commit, on_release)
    }

    /// Drives rounds and synchronizes the device once before freeing handles on error abort.
    ///
    /// Normal completions and deferred releases do not invoke `sync_device`.
    /// On error after the stopped-state entry guard, calls `sync_device` once before `on_release`.
    /// On `sync_device` failure, skips `on_release`, keeps the driver stopped, and returns
    /// [`EngError::Backend`].
    pub(crate) fn drive_rounds_synced<S, P, E, C, H, R>(
        &mut self,
        mut sync_device: S,
        next_plan: P,
        enqueue: E,
        complete: C,
        on_commit: H,
        on_release: R,
    ) -> Result<usize, EngError>
    where
        S: FnMut() -> Result<(), EngError>,
        P: FnMut() -> Option<(usize, M)>,
        E: FnMut(RoundLaunch, Option<usize>) -> Result<(), EngError>,
        C: FnMut(RoundKey, Option<usize>) -> Result<(usize, bool), EngError>,
        H: FnMut(&OverlapCommit<M>) -> Result<(), EngError>,
        R: FnMut(M, Option<usize>),
    {
        self.drive_rounds_inner(
            Some(&mut sync_device),
            next_plan,
            enqueue,
            complete,
            on_commit,
            on_release,
        )
    }

    fn drive_rounds_inner<P, E, C, H, R>(
        &mut self,
        sync_device: Option<&mut dyn FnMut() -> Result<(), EngError>>,
        mut next_plan: P,
        mut enqueue: E,
        mut complete: C,
        mut on_commit: H,
        mut on_release: R,
    ) -> Result<usize, EngError>
    where
        P: FnMut() -> Option<(usize, M)>,
        E: FnMut(RoundLaunch, Option<usize>) -> Result<(), EngError>,
        C: FnMut(RoundKey, Option<usize>) -> Result<(usize, bool), EngError>,
        H: FnMut(&OverlapCommit<M>) -> Result<(), EngError>,
        R: FnMut(M, Option<usize>),
    {
        if self.is_stopped() {
            return Err(EngError::BadRequest(
                "async overlap driver: stopped pipeline requires flush_all before driving rounds"
                    .to_owned(),
            ));
        }
        let mut pending: VecDeque<(RoundKey, Option<usize>)> =
            VecDeque::with_capacity(self.max_depth);
        let mut next_assumed_pos = self.committed_pos();

        if let Err(err) = self.refill_rounds(
            &mut pending,
            &mut next_assumed_pos,
            &mut next_plan,
            &mut enqueue,
        ) {
            return Err(self.abort_and_release(sync_device, &mut on_release, err));
        }

        while let Some((oldest_key, oldest_bank)) = pending.pop_front() {
            let (accepted, hit_stop) = match complete(oldest_key, oldest_bank) {
                Ok(pair) => pair,
                Err(err) => {
                    return Err(self.abort_and_release(sync_device, &mut on_release, err));
                }
            };
            let mut completed = match self.complete_oldest(accepted, hit_stop) {
                Ok(record) => record,
                Err(err) => {
                    return Err(self.abort_and_release(sync_device, &mut on_release, err));
                }
            };
            if let Some(meta) = completed.commit.ready_to_release.take() {
                on_release(meta, completed.released_bank);
            }
            if let Err(err) = on_commit(&completed) {
                return Err(self.abort_and_release(sync_device, &mut on_release, err));
            }
            if let Some(bank) = completed.completed_bank {
                self.mark_timing_read(bank);
            }
            if let RoundOutcome::Committed {
                hit_stop: false, ..
            } = completed.commit.outcome
            {
                next_assumed_pos = if let Some(corrected) = completed.commit.next_corrected_pos {
                    let next_n = pending.front().map_or(0, |(k, _)| k.nextn);
                    corrected + next_n
                } else {
                    completed.commit.committed_pos
                };
                if let Err(err) = self.refill_rounds(
                    &mut pending,
                    &mut next_assumed_pos,
                    &mut next_plan,
                    &mut enqueue,
                ) {
                    return Err(self.abort_and_release(sync_device, &mut on_release, err));
                }
            }
        }

        for slot in self.flush_slots() {
            on_release(slot.metadata, slot.timing_bank);
        }
        Ok(self.committed_pos())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Rng(u64);

    impl Rng {
        fn next_u64(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        }

        fn gen_range(&mut self, upper: usize) -> usize {
            (self.next_u64() as usize) % upper
        }
    }

    #[derive(Debug, Clone, Copy)]
    struct StepEvent {
        nextn: usize,
        accepted: usize,
        hit_stop: bool,
    }

    /// Reference synchronous 1-round execution returning `(final_pos, committed_log)` where each
    /// entry is `(start_pos, emitted_tokens, hit_stop)`.
    fn run_sync(initial_pos: usize, events: &[StepEvent]) -> (usize, Vec<(usize, usize, bool)>) {
        let mut pos = initial_pos;
        let mut log = Vec::new();
        for ev in events {
            log.push((pos, ev.accepted, ev.hit_stop));
            pos += ev.accepted;
            if ev.hit_stop {
                break;
            }
        }
        (pos, log)
    }

    /// Runs the same event stream through the 2-round in-flight pipeline, queueing round `r + 1`
    /// optimistically before round `r` completes, and verifying deferred release invariants.
    fn run_async_two_in_flight(
        initial_pos: usize,
        events: &[StepEvent],
    ) -> (usize, Vec<(usize, usize, bool)>, Vec<u64>) {
        let mut pipe: InFlightPipeline<u64> = InFlightPipeline::new(initial_pos);
        let mut log = Vec::new();
        let mut released_ids = Vec::new();
        let mut queued_events: VecDeque<StepEvent> = VecDeque::new();

        let mut next_idx = 0usize;
        let mut next_assumed_pos = initial_pos;

        // Prime up to 2 rounds in flight.
        while next_idx < events.len() && pipe.in_flight_len() < MAX_IN_FLIGHT_ROUNDS {
            let ev = events[next_idx];
            let key = pipe
                .begin_round(next_assumed_pos, ev.nextn, next_idx as u64)
                .unwrap();
            assert_eq!(key.round_id, next_idx as u64);
            queued_events.push_back(ev);
            next_assumed_pos += ev.nextn;
            next_idx += 1;
        }

        while let Some(ev) = queued_events.pop_front() {
            let commit = pipe.complete_oldest(ev.accepted, ev.hit_stop).unwrap();
            if let Some(rel) = commit.ready_to_release {
                // Metadata must never be released on the same round it was completed.
                assert_ne!(rel, commit.key.round_id);
                released_ids.push(rel);
            }
            match commit.outcome {
                RoundOutcome::Committed {
                    accepted_tokens,
                    hit_stop,
                } => {
                    log.push((commit.effective_pos, accepted_tokens, hit_stop));
                    if !hit_stop {
                        if let Some(corrected) = commit.next_corrected_pos {
                            let next_n = queued_events.front().map_or(0, |e| e.nextn);
                            next_assumed_pos = corrected + next_n;
                        } else {
                            next_assumed_pos = commit.committed_pos;
                        }
                        if next_idx < events.len() {
                            let next_ev = events[next_idx];
                            pipe.begin_round(next_assumed_pos, next_ev.nextn, next_idx as u64)
                                .unwrap();
                            queued_events.push_back(next_ev);
                            next_idx += 1;
                        }
                    }
                }
                RoundOutcome::NoOp => {
                    assert_eq!(commit.emitted_tokens, 0);
                    assert_eq!(commit.overshoot, 0);
                    assert_eq!(commit.next_corrected_pos, None);
                }
            }
        }

        released_ids.extend(pipe.flush_all());
        assert_eq!(pipe.in_flight_len(), 0);
        assert_eq!(pipe.deferred_release_len(), 0);
        assert!(!pipe.is_stopped());

        (pipe.committed_pos(), log, released_ids)
    }

    #[test]
    fn async_two_in_flight_matches_sync_across_random_accept_and_stop_streams() {
        let mut rng = Rng(0xD00D_F00D_1234);

        for trial in 0..100 {
            let initial_pos = rng.gen_range(64);
            let len = 1 + rng.gen_range(32);
            let mut events = Vec::with_capacity(len);
            for step in 0..len {
                let nextn = 1 + rng.gen_range(5);
                // Cover full accepts, partial accepts, and zero accepts.
                let accepted = match rng.gen_range(4) {
                    0 => 0,
                    1 => nextn,
                    _ => rng.gen_range(nextn + 1),
                };
                let hit_stop = step > 0 && rng.gen_range(12) == 0;
                events.push(StepEvent {
                    nextn,
                    accepted,
                    hit_stop,
                });
            }

            let (sync_pos, sync_log) = run_sync(initial_pos, &events);
            let (async_pos, async_log, released) = run_async_two_in_flight(initial_pos, &events);

            assert_eq!(async_pos, sync_pos, "trial {trial} final position mismatch");
            assert_eq!(async_log, sync_log, "trial {trial} commit trace mismatch");
            // Every queued round's metadata must be released in exact FIFO order without loss.
            let expected_released: Vec<u64> = (0..released.len() as u64).collect();
            assert_eq!(released, expected_released, "trial {trial} release order");
        }
    }

    #[test]
    fn early_eos_turns_inflight_successor_into_zero_token_noop_and_blocks_new_rounds() {
        let mut pipe = InFlightPipeline::new(10);
        let r0 = pipe.begin_round(10, 4, "buf-0").unwrap();
        let r1 = pipe.begin_round(14, 4, "buf-1").unwrap();
        assert_eq!(r0.round_id, 0);
        assert_eq!(r1.round_id, 1);

        // Depth limit enforced at 2.
        assert!(pipe.begin_round(18, 4, "buf-2").is_err());

        // Round 0 accepts 2 tokens and hits EOS while Round 1 is already in flight.
        let c0 = pipe.complete_oldest(2, true).unwrap();
        assert_eq!(
            c0.outcome,
            RoundOutcome::Committed {
                accepted_tokens: 2,
                hit_stop: true
            }
        );
        assert_eq!(c0.emitted_tokens, 2);
        assert_eq!(c0.overshoot, 2);
        assert_eq!(c0.committed_pos, 12);
        assert_eq!(c0.next_corrected_pos, None);
        // Deferred by one step: buf-0 must not be released yet while r1 is still in flight.
        assert_eq!(c0.ready_to_release, None);
        assert!(pipe.is_stopped());

        // Stopped pipeline refuses new submissions even though depth dropped to 1.
        assert!(pipe.begin_round(12, 4, "buf-2").is_err());

        // Round 1 finishes on the device with arbitrary outputs; it must become a NoOp.
        let c1 = pipe.complete_oldest(4, false).unwrap();
        assert_eq!(c1.outcome, RoundOutcome::NoOp);
        assert_eq!(c1.emitted_tokens, 0);
        assert_eq!(c1.overshoot, 0);
        assert_eq!(c1.committed_pos, 12);
        assert_eq!(c1.ready_to_release, Some("buf-0"));

        // Still stopped until flush_all drains remaining deferred metadata.
        assert!(pipe.begin_round(12, 1, "buf-2").is_err());
        assert_eq!(pipe.flush_all(), vec!["buf-1"]);
        assert!(!pipe.is_stopped());

        // Cleanly reusable after flush_all.
        let r2 = pipe.begin_round(12, 1, "buf-2").unwrap();
        assert_eq!(r2.round_id, 2);
    }

    #[test]
    fn abort_active_drains_inflight_as_noops_and_preserves_deferred_release_order() {
        let mut pipe = InFlightPipeline::new(20);
        pipe.begin_round(20, 3, 100u32).unwrap();
        pipe.begin_round(23, 3, 101u32).unwrap();

        // Complete round 0 normally -> 100 enters deferred queue.
        let c0 = pipe.complete_oldest(2, false).unwrap();
        assert_eq!(c0.committed_pos, 22);
        assert_eq!(c0.next_corrected_pos, Some(22));
        assert_eq!(c0.ready_to_release, None);
        assert_eq!(pipe.peek_oldest_effective_pos(), Some(22));

        // Queue round 2 at corrected position + nextn = 22 + 3 = 25.
        pipe.begin_round(25, 3, 102u32).unwrap();

        // Abort mid-flight with rounds 1 and 2 active.
        pipe.abort_active();
        assert!(pipe.is_stopped());
        assert!(pipe.begin_round(28, 3, 103u32).is_err());

        let c1 = pipe.complete_oldest(3, false).unwrap();
        assert_eq!(c1.outcome, RoundOutcome::NoOp);
        assert_eq!(c1.committed_pos, 22);
        assert_eq!(c1.ready_to_release, Some(100));

        let c2 = pipe.complete_oldest(1, true).unwrap();
        assert_eq!(c2.outcome, RoundOutcome::NoOp);
        assert_eq!(c2.committed_pos, 22);
        assert_eq!(c2.ready_to_release, Some(101));

        assert_eq!(pipe.flush_all(), vec![102]);
        assert_eq!(pipe.committed_pos(), 22);
        assert_eq!(pipe.next_round_id(), 3);
    }

    #[test]
    fn flush_all_drains_deferred_and_uncompleted_inflight_in_fifo_order() {
        let mut pipe = InFlightPipeline::new(0);
        pipe.begin_round(0, 2, 1u32).unwrap();
        pipe.begin_round(2, 2, 2u32).unwrap();
        let c0 = pipe.complete_oldest(2, false).unwrap();
        assert_eq!(c0.ready_to_release, None);
        pipe.begin_round(4, 2, 3u32).unwrap();

        pipe.abort_active();
        // Immediate flush after external device sync releases deferred (1) then in-flight (2, 3).
        assert_eq!(pipe.flush_all(), vec![1, 2, 3]);
        assert_eq!(pipe.in_flight_len(), 0);
        assert_eq!(pipe.deferred_release_len(), 0);
        assert!(!pipe.is_stopped());
    }

    #[test]
    fn pipeline_refuses_invalid_inputs_without_corrupting_state() {
        let mut pipe: InFlightPipeline<u32> = InFlightPipeline::new(0);
        assert!(pipe.begin_round(0, 0, 1).is_err());
        assert!(pipe.complete_oldest(0, false).is_err());

        pipe.begin_round(0, 2, 10).unwrap();
        // Accepting more than nextn is rejected without popping the round.
        assert!(pipe.complete_oldest(3, false).is_err());
        assert_eq!(pipe.in_flight_len(), 1);

        // Overshoot exceeding next round's assumed_pos is rejected without mutating state.
        pipe.begin_round(0, 2, 11).unwrap();
        assert!(pipe.complete_oldest(0, false).is_err());
        assert_eq!(pipe.in_flight_len(), 2);

        // Valid completion still succeeds cleanly.
        let c0 = pipe.complete_oldest(2, false).unwrap();
        assert_eq!(c0.committed_pos, 2);
        assert_eq!(c0.next_corrected_pos, Some(0));
    }

    #[test]
    fn async_overlap_switch_defaults_off_and_rejects_invalid() {
        assert!(!parse_async_overlap(None).unwrap());
        assert!(!parse_async_overlap(Some("")).unwrap());
        assert!(!parse_async_overlap(Some("   ")).unwrap());
        for on in ["1", "true", "TRUE", "on", " On "] {
            assert!(parse_async_overlap(Some(on)).unwrap(), "on={on:?}");
        }
        for off in ["0", "false", "FALSE", "off", "no", " NO "] {
            assert!(!parse_async_overlap(Some(off)).unwrap(), "off={off:?}");
        }
        for bad in ["2", "yes", "auto", "maybe"] {
            assert!(
                matches!(parse_async_overlap(Some(bad)), Err(EngError::BadRequest(_))),
                "bad={bad:?}"
            );
        }
        match std::env::var(ASYNC_OVERLAP_ENV) {
            Ok(val) => assert_eq!(
                async_overlap_enabled().ok(),
                parse_async_overlap(Some(val.as_str())).ok()
            ),
            Err(std::env::VarError::NotPresent) => assert!(!async_overlap_enabled().unwrap()),
            Err(std::env::VarError::NotUnicode(_)) => assert!(matches!(
                async_overlap_enabled(),
                Err(EngError::BadRequest(_))
            )),
        }
    }

    #[test]
    fn async_overlap_support_reports_explicit_capability_and_fallback() {
        let supported = AsyncOverlapSupport::Supported {
            max_in_flight_rounds: MAX_IN_FLIGHT_ROUNDS,
            double_buffered_io: true,
            event_ping_pong: true,
        };
        assert_eq!(supported.effective_max_in_flight(true), 2);
        assert!(supported.is_overlap_active(true));
        assert_eq!(supported.effective_max_in_flight(false), 1);
        assert!(!supported.is_overlap_active(false));

        let capped = AsyncOverlapSupport::Supported {
            max_in_flight_rounds: 8,
            double_buffered_io: true,
            event_ping_pong: false,
        };
        assert_eq!(capped.effective_max_in_flight(true), MAX_IN_FLIGHT_ROUNDS);

        let unsupported = AsyncOverlapSupport::Unsupported {
            backend: "test-cpu",
            reason: "synchronous only",
        };
        assert_eq!(unsupported.effective_max_in_flight(true), 1);
        assert!(!unsupported.is_overlap_active(true));
        assert_eq!(unsupported.effective_max_in_flight(false), 1);

        match async_overlap_support() {
            #[cfg(feature = "native-cuda")]
            AsyncOverlapSupport::Supported {
                max_in_flight_rounds,
                double_buffered_io,
                event_ping_pong,
            } => {
                assert_eq!(max_in_flight_rounds, MAX_IN_FLIGHT_ROUNDS);
                assert!(double_buffered_io);
                assert!(event_ping_pong);
            }
            #[cfg(not(feature = "native-cuda"))]
            AsyncOverlapSupport::Unsupported { backend, reason } => {
                assert!(!backend.is_empty());
                assert!(!reason.is_empty());
            }
            other => panic!("unexpected support for current backend: {other:?}"),
        }
    }

    #[test]
    fn overlap_driver_matches_sync_across_full_partial_zero_accept_and_eos() {
        let supported = AsyncOverlapSupport::Supported {
            max_in_flight_rounds: MAX_IN_FLIGHT_ROUNDS,
            double_buffered_io: true,
            event_ping_pong: true,
        };
        let mut rng = Rng(0xC0DE_5410_1234);

        for trial in 0..100 {
            let initial_pos = rng.gen_range(64);
            let len = 2 + rng.gen_range(24);
            let mut events = Vec::with_capacity(len);
            for step in 0..len {
                let nextn = 1 + rng.gen_range(5);
                let accepted = match rng.gen_range(4) {
                    0 => 0,
                    1 => nextn,
                    _ => rng.gen_range(nextn + 1),
                };
                let hit_stop = step > 0 && rng.gen_range(10) == 0;
                events.push(StepEvent {
                    nextn,
                    accepted,
                    hit_stop,
                });
            }

            let (sync_pos, sync_log) = run_sync(initial_pos, &events);
            let with_timing = trial % 2 == 0;
            let mut driver: TwoRoundOverlapDriver<u64> =
                TwoRoundOverlapDriver::new(initial_pos, true, supported, with_timing);

            let mut plan_idx = 0usize;
            let in_flight_live = std::cell::Cell::new(0usize);
            let mut saw_host_overlap = false;
            let mut async_log = Vec::new();
            let mut released = Vec::new();
            let mut completed_banks = Vec::new();

            let final_pos = driver
                .drive_rounds(
                    || {
                        let ev = events.get(plan_idx)?;
                        let id = plan_idx as u64;
                        plan_idx += 1;
                        Some((ev.nextn, id))
                    },
                    |_launch, _bank| {
                        assert!(sync_guard::is_forbidden());
                        in_flight_live.set(in_flight_live.get() + 1);
                        Ok(())
                    },
                    |key, _bank| {
                        let ev = events[key.round_id as usize];
                        in_flight_live.set(in_flight_live.get() - 1);
                        Ok((ev.accepted, ev.hit_stop))
                    },
                    |record| {
                        if in_flight_live.get() > 0 {
                            saw_host_overlap = true;
                        }
                        if let Some(bank) = record.completed_bank {
                            completed_banks.push(bank);
                        }
                        if let RoundOutcome::Committed {
                            accepted_tokens,
                            hit_stop,
                        } = record.commit.outcome
                        {
                            async_log.push((
                                record.commit.effective_pos,
                                accepted_tokens,
                                hit_stop,
                            ));
                        }
                        Ok(())
                    },
                    |meta, _bank| released.push(meta),
                )
                .unwrap();

            assert_eq!(final_pos, sync_pos, "trial {trial} final pos");
            assert_eq!(async_log, sync_log, "trial {trial} log");
            assert_eq!(driver.max_concurrent_in_flight(), 2, "trial {trial} depth");
            assert!(saw_host_overlap, "trial {trial} must overlap host work");
            assert_eq!(driver.in_flight_len(), 0);
            assert_eq!(driver.deferred_release_len(), 0);
            assert!(!driver.is_stopped());

            let expected_released: Vec<u64> = (0..released.len() as u64).collect();
            assert_eq!(released, expected_released, "trial {trial} FIFO release");
            if with_timing {
                let expected_banks: Vec<usize> = (0..completed_banks.len())
                    .map(|idx| idx % PING_PONG_BANKS)
                    .collect();
                assert_eq!(completed_banks, expected_banks, "trial {trial} FIFO banks");
                assert_eq!(
                    driver.timing_bank().unwrap().tokens_timed(),
                    completed_banks.len() as u64
                );
            }
        }
    }

    #[test]
    fn overlap_driver_negative_controls() {
        let supported = AsyncOverlapSupport::Supported {
            max_in_flight_rounds: MAX_IN_FLIGHT_ROUNDS,
            double_buffered_io: true,
            event_ping_pong: true,
        };

        // (a) Resource metadata M is never released on the round it completed.
        let mut driver = TwoRoundOverlapDriver::new(10, true, supported, true);
        let (r0, b0) = driver
            .begin_round_with(10, 4, "res-0", |_launch, bank| {
                assert_eq!(bank, Some(0));
                Ok(())
            })
            .unwrap();
        let (r1, b1) = driver
            .begin_round_with(14, 4, "res-1", |_launch, bank| {
                assert_eq!(bank, Some(1));
                Ok(())
            })
            .unwrap();
        assert_eq!((r0.round_id, b0), (0, Some(0)));
        assert_eq!((r1.round_id, b1), (1, Some(1)));

        // (d) Overshoot exceeding next round effective_pos fails closed without mutating state.
        let mut bad_overshoot = TwoRoundOverlapDriver::new(0, true, supported, true);
        bad_overshoot
            .begin_round_with(0, 2, "a", |_, _| Ok(()))
            .unwrap();
        bad_overshoot
            .begin_round_with(0, 2, "b", |_, _| Ok(()))
            .unwrap();
        assert!(matches!(
            bad_overshoot.complete_oldest(0, false),
            Err(EngError::BadRequest(_))
        ));
        assert_eq!(bad_overshoot.in_flight_len(), 2);
        assert_eq!(bad_overshoot.committed_pos(), 0);
        assert!(bad_overshoot.timing_bank().unwrap().has_active_or_unread());
        let ok0 = bad_overshoot.complete_oldest(2, false).unwrap();
        assert_eq!(ok0.completed_bank, Some(0));
        assert_eq!(ok0.commit.committed_pos, 2);
        assert_eq!(ok0.commit.next_corrected_pos, Some(0));
        bad_overshoot.mark_timing_read(0);
        assert_eq!(bad_overshoot.flush_all(), vec!["a", "b"]);

        let c0 = driver.complete_oldest(2, true).unwrap();
        assert_eq!(c0.commit.ready_to_release, None);
        assert_eq!(c0.completed_bank, Some(0));
        assert!(driver.is_stopped());
        driver.mark_timing_read(0);

        // (b) begin_round_with and drive_rounds while stopped return BadRequest without mutation.
        assert!(matches!(
            driver.begin_round_with(12, 1, "res-2", |_, _| Ok(())),
            Err(EngError::BadRequest(_))
        ));
        assert!(matches!(
            driver.drive_rounds(
                || None,
                |_, _| Ok(()),
                |_, _| Ok((0, false)),
                |_| Ok(()),
                |_, _| {}
            ),
            Err(EngError::BadRequest(_))
        ));
        let c1 = driver.complete_oldest(4, false).unwrap();
        assert_eq!(c1.commit.outcome, RoundOutcome::NoOp);
        assert_eq!(c1.commit.ready_to_release, Some("res-0"));
        assert_eq!(c1.completed_bank, Some(1));
        assert_eq!(c1.released_bank, Some(0));
        driver.mark_timing_read(1);
        assert_eq!(driver.flush_all(), vec!["res-1"]);

        // (c) Blocking sync inside enqueue fails loudly without leaking SyncScopeGuard.
        let mut guard_driver = TwoRoundOverlapDriver::new(0, true, supported, true);
        let err = guard_driver
            .begin_round_with(0, 2, "sync-bad", |_, _| {
                sync_guard::check_host_sync("test.overlap_enqueue_sync")
            })
            .unwrap_err();
        assert!(matches!(
            err,
            EngError::Backend {
                operation: "test.overlap_enqueue_sync",
                ..
            }
        ));
        assert!(!sync_guard::is_forbidden());
        assert_eq!(sync_guard::forbid_depth(), 0);
        assert!(guard_driver.is_stopped());
        assert_eq!(guard_driver.in_flight_len(), 0);
        assert!(guard_driver.flush_all().is_empty());

        // (e) FIFI_ASYNC_OVERLAP=0 runs with max_concurrent_in_flight == 1.
        let requested_async = parse_async_overlap(Some("0")).unwrap();
        assert!(!requested_async);
        let mut sync_driver = TwoRoundOverlapDriver::new(0, requested_async, supported, false);
        assert_eq!(sync_driver.max_depth(), 1);
        let events = [
            StepEvent {
                nextn: 2,
                accepted: 2,
                hit_stop: false,
            },
            StepEvent {
                nextn: 2,
                accepted: 1,
                hit_stop: false,
            },
            StepEvent {
                nextn: 2,
                accepted: 2,
                hit_stop: true,
            },
        ];
        let mut idx = 0usize;
        let final_pos = sync_driver
            .drive_rounds(
                || {
                    let ev = events.get(idx)?;
                    let id = idx;
                    idx += 1;
                    Some((ev.nextn, id))
                },
                |_, _| Ok(()),
                |key, _| {
                    let ev = events[key.round_id as usize];
                    Ok((ev.accepted, ev.hit_stop))
                },
                |_| Ok(()),
                |_, _| {},
            )
            .unwrap();
        assert_eq!(final_pos, 5);
        assert_eq!(sync_driver.max_concurrent_in_flight(), 1);
    }

    #[test]
    fn overlap_driver_external_bank_coupling_wraps_without_drift() {
        let supported = AsyncOverlapSupport::Supported {
            max_in_flight_rounds: MAX_IN_FLIGHT_ROUNDS,
            double_buffered_io: true,
            event_ping_pong: true,
        };
        let mut driver: TwoRoundOverlapDriver<usize> =
            TwoRoundOverlapDriver::new(0, true, supported, true);
        let standalone_state = PingPongBank::new();
        let rounds = 10usize;
        let mut plan_idx = 0usize;
        let mut launched_banks = Vec::new();
        let mut completed_banks = Vec::new();

        let final_pos = driver
            .drive_rounds(
                || {
                    if plan_idx >= rounds {
                        return None;
                    }
                    let id = plan_idx;
                    plan_idx += 1;
                    Some((2, id))
                },
                |launch, bank| {
                    let bank = bank.expect("timing bank assigned");
                    assert_eq!(bank, launch.round_id as usize % PING_PONG_BANKS);
                    assert!(!standalone_state.has_active_or_unread());
                    launched_banks.push(bank);
                    Ok(())
                },
                |_key, _bank| Ok((2, false)),
                |record| {
                    completed_banks.push(record.completed_bank.expect("completed bank"));
                    Ok(())
                },
                |_meta, _bank| {},
            )
            .unwrap();

        assert_eq!(final_pos, rounds * 2);
        assert_eq!(driver.max_concurrent_in_flight(), 2);
        assert_eq!(launched_banks.len(), rounds);
        assert_eq!(completed_banks, launched_banks);
        let owner = driver.timing_bank().expect("driver owns PingPongBank");
        // Single owner: exactly one unswapped launch followed by (rounds - 1) swaps.
        assert_eq!(owner.swaps(), (rounds - 1) as u64);
        assert_eq!(owner.tokens_timed(), rounds as u64);
        assert!(!owner.has_active_or_unread());
        assert!(!standalone_state.has_active_or_unread());

        // Negative control: mismatched and out-of-range banks fail closed without drift.
        assert!(matches!(
            owner.validate_prepare_bank(1),
            Err(EngError::BadRequest(_))
        ));
        assert!(matches!(
            owner.validate_prepare_bank(PING_PONG_BANKS),
            Err(EngError::BadRequest(_))
        ));
        assert_eq!(owner.swaps(), (rounds - 1) as u64);
        assert_eq!(owner.tokens_timed(), rounds as u64);
    }

    #[test]
    fn overlap_driver_synced_invokes_sync_once_before_error_release() {
        let supported = AsyncOverlapSupport::Supported {
            max_in_flight_rounds: MAX_IN_FLIGHT_ROUNDS,
            double_buffered_io: true,
            event_ping_pong: true,
        };

        // 1. Clean 5-round overlapped run triggers zero abort syncs.
        {
            let mut driver = TwoRoundOverlapDriver::new(0, true, supported, true);
            let sync_count = std::cell::Cell::new(0usize);
            let mut idx = 0usize;
            let mut released = Vec::new();
            let final_pos = driver
                .drive_rounds_synced(
                    || {
                        sync_count.set(sync_count.get() + 1);
                        Ok(())
                    },
                    || {
                        if idx >= 5 {
                            return None;
                        }
                        let id = idx as u64;
                        idx += 1;
                        Some((2, id))
                    },
                    |_, _| Ok(()),
                    |_, _| Ok((2, false)),
                    |_| Ok(()),
                    |meta, _| released.push(meta),
                )
                .unwrap();
            assert_eq!(final_pos, 10);
            assert_eq!(sync_count.get(), 0);
            assert_eq!(driver.max_concurrent_in_flight(), 2);
            assert_eq!(released, vec![0, 1, 2, 3, 4]);
        }

        // 2. Error in enqueue (round 1 while round 0 is in flight).
        {
            let mut driver = TwoRoundOverlapDriver::new(0, true, supported, true);
            let sync_count = std::cell::Cell::new(0usize);
            let synced = std::cell::Cell::new(false);
            let mut idx = 0usize;
            let mut releases = Vec::new();
            let err = driver
                .drive_rounds_synced(
                    || {
                        sync_count.set(sync_count.get() + 1);
                        synced.set(true);
                        Ok(())
                    },
                    || {
                        let id = idx as u64;
                        idx += 1;
                        Some((2, id))
                    },
                    |launch, _| {
                        if launch.round_id == 1 {
                            return Err(EngError::Backend {
                                operation: "test.enqueue",
                                message: "boom".to_owned(),
                            });
                        }
                        Ok(())
                    },
                    |_, _| Ok((2, false)),
                    |_| Ok(()),
                    |meta, _| releases.push((meta, synced.get())),
                )
                .unwrap_err();
            assert!(matches!(
                err,
                EngError::Backend {
                    operation: "test.enqueue",
                    ..
                }
            ));
            assert_eq!(sync_count.get(), 1);
            assert_eq!(releases, vec![(0, true)]);
            assert!(!driver.is_stopped());
        }

        // 3. Error in complete while rounds 0 and 1 are in flight.
        {
            let mut driver = TwoRoundOverlapDriver::new(0, true, supported, true);
            let sync_count = std::cell::Cell::new(0usize);
            let synced = std::cell::Cell::new(false);
            let mut idx = 0usize;
            let mut releases = Vec::new();
            let err = driver
                .drive_rounds_synced(
                    || {
                        sync_count.set(sync_count.get() + 1);
                        synced.set(true);
                        Ok(())
                    },
                    || {
                        let id = idx as u64;
                        idx += 1;
                        Some((2, id))
                    },
                    |_, _| Ok(()),
                    |_, _| {
                        Err(EngError::Backend {
                            operation: "test.complete",
                            message: "boom".to_owned(),
                        })
                    },
                    |_| Ok(()),
                    |meta, _| releases.push((meta, synced.get())),
                )
                .unwrap_err();
            assert!(matches!(
                err,
                EngError::Backend {
                    operation: "test.complete",
                    ..
                }
            ));
            assert_eq!(sync_count.get(), 1);
            assert_eq!(releases, vec![(0, true), (1, true)]);
            assert!(!driver.is_stopped());
        }

        // 4. Error in on_commit while round 0 is deferred and round 1 is in flight.
        {
            let mut driver = TwoRoundOverlapDriver::new(0, true, supported, true);
            let sync_count = std::cell::Cell::new(0usize);
            let synced = std::cell::Cell::new(false);
            let mut idx = 0usize;
            let mut releases = Vec::new();
            let err = driver
                .drive_rounds_synced(
                    || {
                        sync_count.set(sync_count.get() + 1);
                        synced.set(true);
                        Ok(())
                    },
                    || {
                        let id = idx as u64;
                        idx += 1;
                        Some((2, id))
                    },
                    |_, _| Ok(()),
                    |_, _| Ok((2, false)),
                    |_| {
                        Err(EngError::Backend {
                            operation: "test.on_commit",
                            message: "boom".to_owned(),
                        })
                    },
                    |meta, _| releases.push((meta, synced.get())),
                )
                .unwrap_err();
            assert!(matches!(
                err,
                EngError::Backend {
                    operation: "test.on_commit",
                    ..
                }
            ));
            assert_eq!(sync_count.get(), 1);
            assert_eq!(releases, vec![(0, true), (1, true)]);
            assert!(!driver.is_stopped());
        }

        // 5. Device sync failure skips on_release and leaves driver stopped (fail-closed).
        {
            let mut driver = TwoRoundOverlapDriver::new(0, true, supported, true);
            let sync_count = std::cell::Cell::new(0usize);
            let mut idx = 0usize;
            let mut releases = Vec::new();
            let err = driver
                .drive_rounds_synced(
                    || {
                        sync_count.set(sync_count.get() + 1);
                        Err(EngError::Backend {
                            operation: "test.sync",
                            message: "device lost".to_owned(),
                        })
                    },
                    || {
                        let id = idx as u64;
                        idx += 1;
                        Some((2, id))
                    },
                    |_, _| Ok(()),
                    |_, _| {
                        Err(EngError::Backend {
                            operation: "test.complete",
                            message: "boom".to_owned(),
                        })
                    },
                    |_| Ok(()),
                    |meta, _| releases.push(meta),
                )
                .unwrap_err();
            assert!(matches!(
                err,
                EngError::Backend {
                    operation: "async_overlap.abort_sync",
                    ..
                }
            ));
            assert_eq!(sync_count.get(), 1);
            assert!(releases.is_empty());
            assert!(driver.is_stopped());

            // Stopped-entry guard rejects retry without calling sync_device again.
            let retry = driver.drive_rounds_synced(
                || {
                    sync_count.set(sync_count.get() + 1);
                    Ok(())
                },
                || None,
                |_, _| Ok(()),
                |_, _| Ok((0, false)),
                |_| Ok(()),
                |_, _| {},
            );
            assert!(matches!(retry, Err(EngError::BadRequest(_))));
            assert_eq!(sync_count.get(), 1);
        }
    }

    #[test]
    fn overlap_driver_eos_overshoot_noop_requires_flush_before_resume() {
        let supported = AsyncOverlapSupport::Supported {
            max_in_flight_rounds: MAX_IN_FLIGHT_ROUNDS,
            double_buffered_io: true,
            event_ping_pong: true,
        };
        let mut driver = TwoRoundOverlapDriver::new(10, true, supported, true);
        let (r0, b0) = driver
            .begin_round_with(10, 4, "res-0", |_, _| Ok(()))
            .unwrap();
        let (r1, b1) = driver
            .begin_round_with(14, 4, "res-1", |_, _| Ok(()))
            .unwrap();
        assert_eq!((r0.round_id, b0), (0, Some(0)));
        assert_eq!((r1.round_id, b1), (1, Some(1)));

        // Round 0 accepts 2 of 4 and hits EOS, creating an overshoot of 2 on queued round 1.
        let c0 = driver.complete_oldest(2, true).unwrap();
        assert_eq!(c0.commit.committed_pos, 12);
        assert_eq!(c0.commit.overshoot, 2);
        assert_eq!(c0.commit.next_corrected_pos, None);
        assert_eq!(c0.commit.ready_to_release, None);
        assert!(driver.is_stopped());
        driver.mark_timing_read(c0.completed_bank.unwrap());

        // Stopped driver rejects new rounds and drive loops before and after NoOp drain.
        assert!(matches!(
            driver.begin_round_with(12, 2, "res-2", |_, _| Ok(())),
            Err(EngError::BadRequest(_))
        ));
        assert!(matches!(
            driver.drive_rounds_synced(
                || Ok(()),
                || None,
                |_, _| Ok(()),
                |_, _| Ok((0, false)),
                |_| Ok(()),
                |_, _| {},
            ),
            Err(EngError::BadRequest(_))
        ));

        let c1 = driver.complete_oldest(4, false).unwrap();
        assert_eq!(c1.commit.outcome, RoundOutcome::NoOp);
        assert_eq!(c1.commit.emitted_tokens, 0);
        assert_eq!(c1.commit.overshoot, 0);
        assert_eq!(c1.commit.committed_pos, 12);
        assert_eq!(c1.commit.ready_to_release, Some("res-0"));
        driver.mark_timing_read(c1.completed_bank.unwrap());

        assert!(driver.is_stopped());
        assert!(matches!(
            driver.begin_round_with(12, 2, "res-2", |_, _| Ok(())),
            Err(EngError::BadRequest(_))
        ));

        assert_eq!(driver.flush_all(), vec!["res-1"]);
        assert!(!driver.is_stopped());

        let (r2, b2) = driver
            .begin_round_with(12, 2, "res-2", |_, _| Ok(()))
            .unwrap();
        assert_eq!((r2.round_id, b2), (2, Some(0)));
        assert_eq!(driver.flush_all(), vec!["res-2"]);
    }
}
