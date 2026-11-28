//! Doorbell CUDA graph coordination protocol, sticky bounded-wait abort word, windowed expert
//! popularity tracking, and scoped host-synchronization guard.
//!
//! When every active routed expert is resident on the device, graph replay uses the plain
//! [`GraphPairMode::ResidentOnly`] path with zero doorbell overhead. As soon as any active expert
//! sits in host memory, [`DoorbellCoordinator`] switches to [`GraphPairMode::Doorbell`], where
//! host-side expert work communicates through a lock-free mapped-word sequence handshake
//! ([`DoorbellChannel`]).
//!
//! Every host wait is bounded in wall time. Missing a deadline latches [`AbortWord`] to a sticky
//! non-zero code so neither the device wait nor subsequent handshakes can hang indefinitely; the
//! channel remains closed until an explicit recovery reset.
//!
//! [`HostSyncGuard`] enforces the non-blocking launch invariant on a per-thread basis: inside an
//! active no-sync launch scope, any accidental blocking host synchronization fails immediately
//! with [`EngError::Backend`] naming the offending operation.

use std::cell::Cell;
use std::cmp::Reverse;
use std::marker::PhantomData;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use crate::EngError;

/// Abort code meaning healthy (no abort latched).
pub(crate) const ABORT_NONE: u64 = 0;

/// Abort code latched when a bounded host wait misses its deadline.
pub(crate) const ABORT_TIMEOUT: u64 = 1;

/// Abort code latched when the host side reports an unrecoverable execution fault.
pub(crate) const ABORT_HOST_FAULT: u64 = 2;

const STATE_IDLE: u64 = 0;
const STATE_HOST_PLANNED: u64 = 1;
const STATE_HOST_DONE: u64 = 2;
const STATE_ABORTED: u64 = 3;

/// Active graph-capture pair mode selected by [`DoorbellCoordinator`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub(crate) enum GraphPairMode {
    /// Every active expert is device-resident; replay runs with zero doorbell overhead.
    #[default]
    ResidentOnly,
    /// At least one active expert resides in host memory; replay uses the doorbell graph pair.
    Doorbell,
}

/// Lifecycle state of a [`DoorbellChannel`] handshake.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum DoorbellState {
    /// No handshake is in flight and the abort word is clear.
    Idle,
    /// A request sequence has been published for the host side to plan and execute.
    HostPlanned,
    /// The host side has completed the published sequence and signaled completion.
    HostDone,
    /// The sticky abort word is latched; every operation fails closed until recovery reset.
    Aborted,
}

/// Sticky mapped abort word shared between the wait side and the host coordinator.
///
/// Zero denotes a healthy channel. Any non-zero code latches permanently until
/// [`AbortWord::reset_after_recovery`] is called explicitly.
#[derive(Debug, Default)]
pub(crate) struct AbortWord {
    word: AtomicU64,
}

impl AbortWord {
    pub(crate) const fn new() -> Self {
        Self {
            word: AtomicU64::new(ABORT_NONE),
        }
    }

    /// Latches `code` (substituting [`ABORT_TIMEOUT`] if `code == 0`) when no prior abort is set.
    /// Returns the sticky latched code.
    pub(crate) fn latch(&self, code: u64) -> u64 {
        let non_zero = if code == ABORT_NONE {
            ABORT_TIMEOUT
        } else {
            code
        };
        match self
            .word
            .compare_exchange(ABORT_NONE, non_zero, Ordering::AcqRel, Ordering::Acquire)
        {
            Ok(_) => non_zero,
            Err(existing) => existing,
        }
    }

    /// Returns whether a sticky abort has been latched.
    pub(crate) fn is_aborted(&self) -> bool {
        self.code() != ABORT_NONE
    }

    /// Returns the current abort word value (`0` when healthy).
    pub(crate) fn code(&self) -> u64 {
        self.word.load(Ordering::Acquire)
    }

    /// Clears the sticky abort word after external recovery has drained in-flight work.
    pub(crate) fn reset_after_recovery(&self) {
        self.word.store(ABORT_NONE, Ordering::Release);
    }

    /// Fails closed with [`EngError::Backend`] when the abort word is latched.
    pub(crate) fn check(&self, operation: &'static str) -> Result<(), EngError> {
        let code = self.code();
        if code != ABORT_NONE {
            return Err(EngError::Backend {
                operation,
                message: format!(
                    "doorbell abort word is latched (code {code}); explicit recovery reset is required"
                ),
            });
        }
        Ok(())
    }
}

/// Lock-free mapped-word doorbell handshake channel between device-side launch and host worker.
///
/// Sequence numbers advance monotonically even across recovery resets so a delayed host completion
/// from a prior aborted round cannot satisfy a newly published round.
#[derive(Debug, Default)]
pub(crate) struct DoorbellChannel {
    request_seq: AtomicU64,
    done_seq: AtomicU64,
    state: AtomicU64,
    abort: AbortWord,
}

impl DoorbellChannel {
    pub(crate) const fn new() -> Self {
        Self {
            request_seq: AtomicU64::new(0),
            done_seq: AtomicU64::new(0),
            state: AtomicU64::new(STATE_IDLE),
            abort: AbortWord::new(),
        }
    }

    /// Returns the shared sticky abort word.
    pub(crate) const fn abort_word(&self) -> &AbortWord {
        &self.abort
    }

    /// Returns the latest published request sequence number.
    pub(crate) fn request_seq(&self) -> u64 {
        self.request_seq.load(Ordering::Acquire)
    }

    /// Returns the latest completed host sequence number.
    pub(crate) fn done_seq(&self) -> u64 {
        self.done_seq.load(Ordering::Acquire)
    }

    /// Returns the current handshake state.
    pub(crate) fn state(&self) -> DoorbellState {
        if self.abort.is_aborted() {
            return DoorbellState::Aborted;
        }
        match self.state.load(Ordering::Acquire) {
            STATE_IDLE => DoorbellState::Idle,
            STATE_HOST_PLANNED => DoorbellState::HostPlanned,
            STATE_HOST_DONE => DoorbellState::HostDone,
            _ => DoorbellState::Aborted,
        }
    }

    /// Publishes a new host-work request sequence number.
    ///
    /// Fails closed with [`EngError::Backend`] when the abort word is latched or an earlier
    /// request is still in flight.
    pub(crate) fn publish_request(&self) -> Result<u64, EngError> {
        self.abort.check("doorbell.publish_request")?;
        let current = self.request_seq.load(Ordering::Acquire);
        let done = self.done_seq.load(Ordering::Acquire);
        if current != done {
            return Err(EngError::Backend {
                operation: "doorbell.publish_request",
                message: format!(
                    "cannot publish new doorbell request while sequence {current} is still in flight \
                     (done_seq={done})"
                ),
            });
        }
        let next = current.checked_add(1).ok_or_else(|| EngError::Backend {
            operation: "doorbell.publish_request",
            message: "doorbell sequence counter exhausted".into(),
        })?;
        self.state.store(STATE_HOST_PLANNED, Ordering::Release);
        self.request_seq.store(next, Ordering::Release);
        Ok(next)
    }

    /// Polls for an uncompleted request sequence number on the host side.
    ///
    /// Returns `Ok(Some(seq))` when request `seq` is waiting for host execution, `Ok(None)` when
    /// idle, or `Err(EngError::Backend)` when the abort word is latched.
    pub(crate) fn poll_request(&self) -> Result<Option<u64>, EngError> {
        self.abort.check("doorbell.poll_request")?;
        let req = self.request_seq.load(Ordering::Acquire);
        let done = self.done_seq.load(Ordering::Acquire);
        if req > done { Ok(Some(req)) } else { Ok(None) }
    }

    /// Signals host completion for `seq`.
    ///
    /// Rejects stale, duplicate, or out-of-order sequence numbers and fails closed whenever the
    /// abort word is latched.
    pub(crate) fn complete_host_pass(&self, seq: u64) -> Result<(), EngError> {
        self.abort.check("doorbell.complete_host_pass")?;
        let req = self.request_seq.load(Ordering::Acquire);
        let done = self.done_seq.load(Ordering::Acquire);
        if seq == 0 || seq != req || done >= seq {
            return Err(EngError::Backend {
                operation: "doorbell.complete_host_pass",
                message: format!(
                    "unexpected doorbell completion seq={seq} (request_seq={req}, done_seq={done})"
                ),
            });
        }
        if self
            .state
            .compare_exchange(
                STATE_HOST_PLANNED,
                STATE_HOST_DONE,
                Ordering::AcqRel,
                Ordering::Acquire,
            )
            .is_err()
        {
            return Err(EngError::Backend {
                operation: "doorbell.complete_host_pass",
                message: format!(
                    "doorbell channel left HostPlanned before completing seq={seq} \
                     (abort_code={})",
                    self.abort.code()
                ),
            });
        }
        self.done_seq.store(seq, Ordering::Release);
        Ok(())
    }

    /// Latches a host-side fault onto the abort word so any active waiter fails closed promptly.
    pub(crate) fn signal_host_fault(&self, code: u64) -> u64 {
        let non_zero = if code == ABORT_NONE {
            ABORT_HOST_FAULT
        } else {
            code
        };
        let latched = self.abort.latch(non_zero);
        self.state.store(STATE_ABORTED, Ordering::Release);
        latched
    }

    /// Waits for the host side to complete `expected_seq` within `timeout`.
    ///
    /// If `timeout` expires before `done_seq >= expected_seq`, latches [`ABORT_TIMEOUT`] onto
    /// [`AbortWord`] so the wait never hangs and every subsequent handshake fails closed until
    /// [`Self::reset_after_recovery`].
    pub(crate) fn wait_for_host_with_bound(
        &self,
        expected_seq: u64,
        timeout: Duration,
    ) -> Result<(), EngError> {
        self.abort.check("doorbell.wait_for_host")?;
        let deadline = Instant::now() + timeout;
        let mut spins: u32 = 0;

        loop {
            if self.done_seq.load(Ordering::Acquire) >= expected_seq {
                let _ = self.state.compare_exchange(
                    STATE_HOST_DONE,
                    STATE_IDLE,
                    Ordering::AcqRel,
                    Ordering::Acquire,
                );
                return Ok(());
            }
            self.abort.check("doorbell.wait_for_host")?;
            if Instant::now() >= deadline {
                // Re-check once before latching timeout in case completion raced the deadline.
                if self.done_seq.load(Ordering::Acquire) >= expected_seq {
                    let _ = self.state.compare_exchange(
                        STATE_HOST_DONE,
                        STATE_IDLE,
                        Ordering::AcqRel,
                        Ordering::Acquire,
                    );
                    return Ok(());
                }
                let latched = self.abort.latch(ABORT_TIMEOUT);
                self.state.store(STATE_ABORTED, Ordering::Release);
                return Err(EngError::Backend {
                    operation: "doorbell.wait_for_host",
                    message: format!(
                        "host doorbell response timed out after {:?} waiting for seq={expected_seq} \
                         (done_seq={}, latched abort_code={latched})",
                        timeout,
                        self.done_seq.load(Ordering::Acquire),
                    ),
                });
            }
            spins = spins.wrapping_add(1);
            if spins.is_multiple_of(64) {
                std::thread::yield_now();
            } else {
                std::hint::spin_loop();
            }
        }
    }

    /// Resets the channel back to [`DoorbellState::Idle`] after external recovery has drained
    /// aborted work. Preserves the monotonic sequence floor so late stale completions cannot
    /// match future rounds.
    pub(crate) fn reset_after_recovery(&self) {
        let req = self.request_seq.load(Ordering::Acquire);
        self.done_seq.store(req, Ordering::Release);
        self.state.store(STATE_IDLE, Ordering::Release);
        self.abort.reset_after_recovery();
    }
}

/// Coordinates graph-pair selection ([`GraphPairMode`]) and the mapped-word [`DoorbellChannel`].
#[derive(Debug, Default)]
pub(crate) struct DoorbellCoordinator {
    mode: GraphPairMode,
    mode_generation: u64,
    channel: DoorbellChannel,
}

impl DoorbellCoordinator {
    pub(crate) const fn new() -> Self {
        Self {
            mode: GraphPairMode::ResidentOnly,
            mode_generation: 0,
            channel: DoorbellChannel::new(),
        }
    }

    /// Returns the currently selected graph-pair mode.
    pub(crate) const fn mode(&self) -> GraphPairMode {
        self.mode
    }

    /// Returns how many times the coordinator has switched between `ResidentOnly` and `Doorbell`.
    pub(crate) const fn mode_generation(&self) -> u64 {
        self.mode_generation
    }

    /// Returns `true` when replay must use the doorbell graph pair.
    pub(crate) const fn requires_doorbell(&self) -> bool {
        matches!(self.mode, GraphPairMode::Doorbell)
    }

    /// Refreshes the graph-pair mode based on whether any active expert currently resides off-device.
    ///
    /// Selects [`GraphPairMode::ResidentOnly`] when `any_off_device` is `false` and switches to
    /// [`GraphPairMode::Doorbell`] when `any_off_device` is `true`, bumping `mode_generation` on
    /// every transition.
    pub(crate) fn refresh_mode(&mut self, any_off_device: bool) -> GraphPairMode {
        let target = if any_off_device {
            GraphPairMode::Doorbell
        } else {
            GraphPairMode::ResidentOnly
        };
        if self.mode != target {
            self.mode = target;
            self.mode_generation += 1;
        }
        self.mode
    }

    /// Returns a reference to the underlying lock-free doorbell channel.
    pub(crate) const fn channel(&self) -> &DoorbellChannel {
        &self.channel
    }

    /// Returns a reference to the sticky abort word.
    pub(crate) const fn abort_word(&self) -> &AbortWord {
        self.channel.abort_word()
    }

    /// Clears a latched abort and restores the channel to `Idle` after recovery.
    pub(crate) fn reset_after_recovery(&self) {
        self.channel.reset_after_recovery();
    }
}

/// Configuration for [`WindowedPopularityTracker`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct PopularityConfig {
    /// Number of routed-expert layers tracked.
    pub(crate) layers: usize,
    /// Number of routed experts per layer.
    pub(crate) experts_per_layer: usize,
    /// Steady-state rebalance interval in steps; the cold-start first rebalance fires early at
    /// `(rebalance_interval / 4).max(1)`.
    pub(crate) rebalance_interval: u64,
    /// Bit shift applied to every counter after a rebalance (`0` clears counters to zero; `1`
    /// halves counters; `2` quarters counters).
    pub(crate) decay_shift: u32,
    /// Maximum promotion and eviction candidates returned per layer per rebalance.
    pub(crate) top_k_candidates: usize,
}

impl PopularityConfig {
    fn validate(&self) -> Result<(), EngError> {
        if self.layers == 0 || self.experts_per_layer == 0 {
            return Err(EngError::BadRequest(format!(
                "windowed popularity tracker requires non-zero layers ({}) and experts_per_layer ({})",
                self.layers, self.experts_per_layer
            )));
        }
        if self.rebalance_interval == 0 {
            return Err(EngError::BadRequest(
                "windowed popularity tracker requires rebalance_interval > 0".into(),
            ));
        }
        Ok(())
    }

    /// Step number of the early cold-start first rebalance (`interval / 4`, at least 1).
    pub(crate) const fn cold_start_rebalance_step(&self) -> u64 {
        let quarter = self.rebalance_interval / 4;
        if quarter == 0 { 1 } else { quarter }
    }
}

/// One scored expert candidate for promotion or eviction.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct PopularityCandidate {
    pub(crate) expert: usize,
    pub(crate) score: u64,
}

/// Top-k promotion and eviction candidates for one layer at a rebalance boundary.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct LayerRebalanceCandidates {
    pub(crate) layer: usize,
    /// Non-resident experts with non-zero demand, sorted hottest-first.
    pub(crate) promote: Vec<PopularityCandidate>,
    /// Resident experts sorted coldest-first.
    pub(crate) evict: Vec<PopularityCandidate>,
}

/// Rebalance decision emitted by [`WindowedPopularityTracker::advance_step`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct RebalancePlan {
    /// Step number at which this rebalance triggered.
    pub(crate) step: u64,
    /// `true` for the early cold-start first rebalance at `interval / 4`.
    pub(crate) is_cold_start: bool,
    /// Per-layer top-k promotion and eviction candidates.
    pub(crate) layers: Vec<LayerRebalanceCandidates>,
}

/// Per-layer windowed expert demand tracker with configurable decay and early cold-start rebalance.
#[derive(Clone, Debug)]
pub(crate) struct WindowedPopularityTracker {
    config: PopularityConfig,
    counters: Vec<Vec<u64>>,
    steps: u64,
    next_rebalance_step: u64,
    rebalance_count: u64,
}

impl WindowedPopularityTracker {
    pub(crate) fn new(config: PopularityConfig) -> Result<Self, EngError> {
        config.validate()?;
        let next_rebalance_step = config.cold_start_rebalance_step();
        Ok(Self {
            counters: vec![vec![0u64; config.experts_per_layer]; config.layers],
            config,
            steps: 0,
            next_rebalance_step,
            rebalance_count: 0,
        })
    }

    pub(crate) const fn config(&self) -> PopularityConfig {
        self.config
    }

    pub(crate) const fn steps(&self) -> u64 {
        self.steps
    }

    pub(crate) const fn next_rebalance_step(&self) -> u64 {
        self.next_rebalance_step
    }

    pub(crate) const fn rebalance_count(&self) -> u64 {
        self.rebalance_count
    }

    /// Reads the current decayed counter for `(layer, expert)`.
    pub(crate) fn count(&self, layer: usize, expert: usize) -> Option<u64> {
        self.counters.get(layer)?.get(expert).copied()
    }

    /// Adds `weight` demand for `(layer, expert)`.
    pub(crate) fn record_demand(
        &mut self,
        layer: usize,
        expert: usize,
        weight: u64,
    ) -> Result<(), EngError> {
        let slot = self
            .counters
            .get_mut(layer)
            .and_then(|row| row.get_mut(expert))
            .ok_or_else(|| {
                EngError::BadRequest(format!(
                    "popularity demand (layer={layer}, expert={expert}) is outside {}x{}",
                    self.config.layers, self.config.experts_per_layer
                ))
            })?;
        *slot = slot.saturating_add(weight);
        Ok(())
    }

    /// Records unit demand (`+1`) for each expert picked in `layer`.
    pub(crate) fn record_picks(&mut self, layer: usize, experts: &[usize]) -> Result<(), EngError> {
        for &expert in experts {
            self.record_demand(layer, expert, 1)?;
        }
        Ok(())
    }

    /// Computes top-k promotion and eviction candidates for `layer` given its current residency
    /// mask (`resident[expert] == true` means resident on device).
    pub(crate) fn candidates_for_layer(
        &self,
        layer: usize,
        resident: &[bool],
    ) -> Result<LayerRebalanceCandidates, EngError> {
        let counts = self.counters.get(layer).ok_or_else(|| {
            EngError::BadRequest(format!(
                "layer {layer} exceeds tracked layers ({})",
                self.config.layers
            ))
        })?;
        if resident.len() != self.config.experts_per_layer {
            return Err(EngError::BadRequest(format!(
                "layer {layer}: residency mask len {} does not match experts_per_layer {}",
                resident.len(),
                self.config.experts_per_layer
            )));
        }

        let mut promote: Vec<PopularityCandidate> = counts
            .iter()
            .enumerate()
            .filter(|&(expert, &score)| !resident[expert] && score > 0)
            .map(|(expert, &score)| PopularityCandidate { expert, score })
            .collect();
        promote.sort_by_key(|c| (Reverse(c.score), c.expert));
        promote.truncate(self.config.top_k_candidates);

        let mut evict: Vec<PopularityCandidate> = counts
            .iter()
            .enumerate()
            .filter(|&(expert, _)| resident[expert])
            .map(|(expert, &score)| PopularityCandidate { expert, score })
            .collect();
        evict.sort_by_key(|c| (c.score, Reverse(c.expert)));
        evict.truncate(self.config.top_k_candidates);

        Ok(LayerRebalanceCandidates {
            layer,
            promote,
            evict,
        })
    }

    /// Advances the tracker by one step and emits a [`RebalancePlan`] when the window boundary
    /// arrives (first at `rebalance_interval / 4`, then every `rebalance_interval` steps).
    ///
    /// Applies the configured counter decay right after computing the rebalance candidates.
    pub(crate) fn advance_step(
        &mut self,
        resident_by_layer: &[&[bool]],
    ) -> Result<Option<RebalancePlan>, EngError> {
        if resident_by_layer.len() != self.config.layers {
            return Err(EngError::BadRequest(format!(
                "residency table has {} layers, expected {}",
                resident_by_layer.len(),
                self.config.layers
            )));
        }
        for (layer, &mask) in resident_by_layer.iter().enumerate() {
            if mask.len() != self.config.experts_per_layer {
                return Err(EngError::BadRequest(format!(
                    "layer {layer}: residency mask len {} does not match experts_per_layer {}",
                    mask.len(),
                    self.config.experts_per_layer
                )));
            }
        }

        self.steps = self.steps.saturating_add(1);
        if self.steps < self.next_rebalance_step {
            return Ok(None);
        }

        let mut layers = Vec::with_capacity(self.config.layers);
        for (layer, &mask) in resident_by_layer.iter().enumerate() {
            layers.push(self.candidates_for_layer(layer, mask)?);
        }

        self.apply_decay();
        self.rebalance_count += 1;
        let is_cold_start = self.rebalance_count == 1;
        self.next_rebalance_step = self.steps.saturating_add(self.config.rebalance_interval);

        Ok(Some(RebalancePlan {
            step: self.steps,
            is_cold_start,
            layers,
        }))
    }

    fn apply_decay(&mut self) {
        let shift = self.config.decay_shift;
        for row in &mut self.counters {
            for count in row {
                if shift == 0 || shift >= u64::BITS {
                    *count = 0;
                } else {
                    *count >>= shift;
                }
            }
        }
    }
}

// -------------------------------------------------------------------------------------------------
// Scoped host-synchronization guard.
// -------------------------------------------------------------------------------------------------

thread_local! {
    static NO_SYNC_SCOPE_DEPTH: Cell<usize> = const { Cell::new(0) };
}

/// RAII scope guard entered by [`enter_no_sync_scope`] (or [`HostSyncGuard::enter`]).
///
/// While at least one guard is live on the current thread, [`check_host_sync`] and
/// [`assert_no_host_sync`] fail closed with [`EngError::Backend`]. Dropping the guard decrements
/// the thread-local nesting counter cleanly even during stack unwinding.
#[derive(Debug)]
pub(crate) struct NoSyncScopeGuard {
    _thread_confined: PhantomData<*const ()>,
}

impl Drop for NoSyncScopeGuard {
    fn drop(&mut self) {
        NO_SYNC_SCOPE_DEPTH.with(|depth| {
            let current = depth.get();
            depth.set(current.saturating_sub(1));
        });
    }
}

/// Thread-local guard enforcing that non-blocking launch scopes never execute a blocking host
/// synchronization call.
#[derive(Clone, Copy, Debug)]
pub(crate) struct HostSyncGuard;

impl HostSyncGuard {
    /// Enters a nested no-sync launch scope on the current thread.
    pub(crate) fn enter() -> NoSyncScopeGuard {
        enter_no_sync_scope()
    }

    /// Returns whether the current thread is inside any no-sync launch scope.
    pub(crate) fn is_active() -> bool {
        Self::depth() > 0
    }

    /// Returns the current thread's no-sync nesting depth (`0` outside any scope).
    pub(crate) fn depth() -> usize {
        NO_SYNC_SCOPE_DEPTH.with(Cell::get)
    }

    /// Fails closed with [`EngError::Backend`] naming `operation` if the current thread is inside
    /// a no-sync launch scope.
    pub(crate) fn check(operation: &'static str) -> Result<(), EngError> {
        check_host_sync(operation)
    }
}

/// Enters a no-sync launch scope on the current thread.
pub(crate) fn enter_no_sync_scope() -> NoSyncScopeGuard {
    NO_SYNC_SCOPE_DEPTH.with(|depth| {
        let next = depth
            .get()
            .checked_add(1)
            .expect("no-sync scope depth overflow");
        depth.set(next);
    });
    NoSyncScopeGuard {
        _thread_confined: PhantomData,
    }
}

/// Checks whether a blocking host synchronization `operation` is allowed right now.
///
/// Outside a no-sync scope this performs a single thread-local counter read and returns `Ok(())`.
/// Inside a no-sync scope it returns `Err(EngError::Backend)` naming `operation`.
#[inline]
pub(crate) fn check_host_sync(operation: &'static str) -> Result<(), EngError> {
    let depth = NO_SYNC_SCOPE_DEPTH.with(Cell::get);
    if depth == 0 {
        return Ok(());
    }
    Err(EngError::Backend {
        operation,
        message: format!(
            "blocking host synchronization `{operation}` is forbidden inside a no-sync launch scope \
             (nesting depth {depth})"
        ),
    })
}

/// Alias of [`check_host_sync`] asserting that no blocking host synchronization is permitted here.
#[inline]
pub(crate) fn assert_no_host_sync(operation: &'static str) -> Result<(), EngError> {
    check_host_sync(operation)
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;

    #[test]
    fn coordinator_switches_between_resident_only_and_doorbell_modes() {
        let mut coord = DoorbellCoordinator::new();
        assert_eq!(coord.mode(), GraphPairMode::ResidentOnly);
        assert!(!coord.requires_doorbell());
        assert_eq!(coord.mode_generation(), 0);

        // Idempotent refresh while all experts stay device-resident.
        assert_eq!(coord.refresh_mode(false), GraphPairMode::ResidentOnly);
        assert_eq!(coord.mode_generation(), 0);

        // First off-device expert switches to Doorbell and bumps mode_generation.
        assert_eq!(coord.refresh_mode(true), GraphPairMode::Doorbell);
        assert!(coord.requires_doorbell());
        assert_eq!(coord.mode_generation(), 1);

        // Idempotent refresh while still off-device.
        assert_eq!(coord.refresh_mode(true), GraphPairMode::Doorbell);
        assert_eq!(coord.mode_generation(), 1);

        // Returning all experts to device switches back to ResidentOnly.
        assert_eq!(coord.refresh_mode(false), GraphPairMode::ResidentOnly);
        assert!(!coord.requires_doorbell());
        assert_eq!(coord.mode_generation(), 2);
    }

    #[test]
    fn doorbell_channel_completes_multi_round_lock_free_handshakes() {
        let channel = Arc::new(DoorbellChannel::new());
        assert_eq!(channel.state(), DoorbellState::Idle);
        assert_eq!(channel.poll_request().unwrap(), None);

        let rounds = 8u64;
        let worker_channel = Arc::clone(&channel);
        let worker = std::thread::spawn(move || {
            let mut completed = 0u64;
            while completed < rounds {
                if let Some(seq) = worker_channel.poll_request().expect("worker poll") {
                    worker_channel
                        .complete_host_pass(seq)
                        .expect("worker complete");
                    completed += 1;
                } else {
                    std::thread::yield_now();
                }
            }
        });

        for expected in 1..=rounds {
            let seq = channel.publish_request().expect("publish");
            assert_eq!(seq, expected);
            channel
                .wait_for_host_with_bound(seq, Duration::from_secs(2))
                .expect("bounded wait succeeds");
            assert_eq!(channel.done_seq(), expected);
            assert_eq!(channel.state(), DoorbellState::Idle);
        }

        worker.join().expect("worker thread joined");
        assert!(!channel.abort_word().is_aborted());
    }

    #[test]
    fn doorbell_state_transitions_through_idle_planned_done_idle() {
        let channel = DoorbellChannel::new();
        assert_eq!(channel.state(), DoorbellState::Idle);

        let seq = channel.publish_request().unwrap();
        assert_eq!(seq, 1);
        assert_eq!(channel.state(), DoorbellState::HostPlanned);
        assert_eq!(channel.poll_request().unwrap(), Some(1));

        // Double publish while in flight is refused.
        let busy = channel.publish_request().unwrap_err();
        assert!(matches!(busy, EngError::Backend { .. }), "{busy:?}");

        channel.complete_host_pass(1).unwrap();
        assert_eq!(channel.state(), DoorbellState::HostDone);
        assert_eq!(channel.poll_request().unwrap(), None);

        channel
            .wait_for_host_with_bound(1, Duration::from_millis(50))
            .unwrap();
        assert_eq!(channel.state(), DoorbellState::Idle);
    }

    #[test]
    fn bounded_wait_timeout_latches_sticky_abort_word_until_explicit_recovery_reset() {
        let coord = DoorbellCoordinator::new();
        let ch = coord.channel();

        let seq1 = ch.publish_request().unwrap();
        assert_eq!(seq1, 1);

        // No host worker answers: bounded wait must time out and latch sticky AbortWord.
        let err = ch
            .wait_for_host_with_bound(seq1, Duration::from_millis(5))
            .unwrap_err();
        assert!(
            matches!(
                err,
                EngError::Backend {
                    operation: "doorbell.wait_for_host",
                    ..
                }
            ),
            "{err:?}"
        );
        assert!(coord.abort_word().is_aborted());
        assert_eq!(coord.abort_word().code(), ABORT_TIMEOUT);
        assert_eq!(ch.state(), DoorbellState::Aborted);

        // Sticky: a second latch with another code preserves the original abort code.
        assert_eq!(coord.abort_word().latch(ABORT_HOST_FAULT), ABORT_TIMEOUT);

        // Every subsequent handshake operation fails closed while aborted.
        assert!(matches!(
            ch.publish_request(),
            Err(EngError::Backend {
                operation: "doorbell.publish_request",
                ..
            })
        ));
        assert!(matches!(
            ch.poll_request(),
            Err(EngError::Backend {
                operation: "doorbell.poll_request",
                ..
            })
        ));
        assert!(matches!(
            ch.complete_host_pass(seq1),
            Err(EngError::Backend {
                operation: "doorbell.complete_host_pass",
                ..
            })
        ));
        assert!(matches!(
            ch.wait_for_host_with_bound(seq1, Duration::from_millis(5)),
            Err(EngError::Backend {
                operation: "doorbell.wait_for_host",
                ..
            })
        ));

        // Explicit recovery reset clears the abort word and restores Idle while keeping
        // sequence numbers monotonic so stale completions from seq1 are rejected.
        coord.reset_after_recovery();
        assert!(!coord.abort_word().is_aborted());
        assert_eq!(ch.state(), DoorbellState::Idle);
        assert!(ch.complete_host_pass(seq1).is_err());

        let seq2 = ch.publish_request().unwrap();
        assert_eq!(seq2, 2);
        assert_eq!(ch.poll_request().unwrap(), Some(2));
        ch.complete_host_pass(seq2).unwrap();
        ch.wait_for_host_with_bound(seq2, Duration::from_millis(50))
            .unwrap();
        assert_eq!(ch.state(), DoorbellState::Idle);
    }

    #[test]
    fn windowed_popularity_triggers_early_quarter_interval_cold_start_rebalance() {
        let config = PopularityConfig {
            layers: 2,
            experts_per_layer: 6,
            rebalance_interval: 20, // early first rebalance at 20 / 4 = 5
            decay_shift: 1,         // halve counters after each rebalance
            top_k_candidates: 2,
        };
        let mut tracker = WindowedPopularityTracker::new(config).unwrap();
        assert_eq!(tracker.next_rebalance_step(), 5);

        // Layer 0: experts 0,1,2 resident; 3,4,5 off-device.
        // Layer 1: experts 0,1,2 resident; 3,4,5 off-device.
        let resident_l0 = [true, true, true, false, false, false];
        let resident_l1 = [true, true, true, false, false, false];
        let masks: [&[bool]; 2] = [&resident_l0, &resident_l1];

        for step in 1..5 {
            tracker.record_picks(0, &[0, 4, 5]).unwrap();
            tracker.record_demand(0, 5, 2).unwrap(); // expert 5 gets +3 per step, expert 4 gets +1
            tracker.record_picks(1, &[1, 3]).unwrap();
            assert!(
                tracker.advance_step(&masks).unwrap().is_none(),
                "must not rebalance before interval / 4 (step {step})"
            );
        }

        // Step 5 (= interval / 4): cold-start rebalance fires!
        tracker.record_picks(0, &[0, 4, 5]).unwrap();
        tracker.record_demand(0, 5, 2).unwrap();
        tracker.record_picks(1, &[1, 3]).unwrap();
        let plan = tracker
            .advance_step(&masks)
            .unwrap()
            .expect("cold-start rebalance fires at step 5");

        assert_eq!(plan.step, 5);
        assert!(plan.is_cold_start);
        assert_eq!(tracker.rebalance_count(), 1);
        assert_eq!(tracker.next_rebalance_step(), 25); // 5 + 20

        // Layer 0 promotions: expert 5 (score 15), expert 4 (score 5).
        assert_eq!(
            plan.layers[0].promote,
            vec![
                PopularityCandidate {
                    expert: 5,
                    score: 15,
                },
                PopularityCandidate {
                    expert: 4,
                    score: 5,
                },
            ]
        );
        // Layer 0 evictions: experts 2 and 1 both have score 0 (tie-broken higher id first).
        assert_eq!(
            plan.layers[0].evict,
            vec![
                PopularityCandidate {
                    expert: 2,
                    score: 0,
                },
                PopularityCandidate {
                    expert: 1,
                    score: 0,
                },
            ]
        );
        // Layer 1 promotion: expert 3 (score 5).
        assert_eq!(
            plan.layers[1].promote,
            vec![PopularityCandidate {
                expert: 3,
                score: 5,
            }]
        );

        // Counters were halved by decay_shift = 1 right after the rebalance.
        assert_eq!(tracker.count(0, 5), Some(7));
        assert_eq!(tracker.count(0, 4), Some(2));
        assert_eq!(tracker.count(1, 3), Some(2));

        // Steps 6..24 do not trigger; step 25 triggers the first steady-state rebalance.
        for _ in 6..25 {
            assert!(tracker.advance_step(&masks).unwrap().is_none());
        }
        let steady = tracker
            .advance_step(&masks)
            .unwrap()
            .expect("steady-state rebalance fires at step 25");
        assert_eq!(steady.step, 25);
        assert!(!steady.is_cold_start);
        assert_eq!(tracker.rebalance_count(), 2);
        assert_eq!(tracker.next_rebalance_step(), 45);
    }

    #[test]
    fn host_sync_guard_catches_blocking_sync_in_nested_scopes_and_unwinds_cleanly() {
        assert!(!HostSyncGuard::is_active());
        assert_eq!(HostSyncGuard::depth(), 0);
        assert!(check_host_sync("stream_synchronize").is_ok());
        assert!(assert_no_host_sync("pageable_read_at").is_ok());

        {
            let _outer = enter_no_sync_scope();
            assert!(HostSyncGuard::is_active());
            assert_eq!(HostSyncGuard::depth(), 1);

            let err = check_host_sync("stream_synchronize").unwrap_err();
            assert!(
                matches!(
                    err,
                    EngError::Backend {
                        operation: "stream_synchronize",
                        ..
                    }
                ),
                "{err:?}"
            );
            assert!(err.describe().contains("stream_synchronize"));
            assert!(err.describe().contains("nesting depth 1"));

            {
                let _inner = HostSyncGuard::enter();
                assert_eq!(HostSyncGuard::depth(), 2);
                let nested_err = assert_no_host_sync("pageable_read_at").unwrap_err();
                assert!(
                    matches!(
                        nested_err,
                        EngError::Backend {
                            operation: "pageable_read_at",
                            ..
                        }
                    ),
                    "{nested_err:?}"
                );
                assert!(nested_err.describe().contains("nesting depth 2"));
            }

            // Inner guard dropped; outer scope remains active at depth 1.
            assert_eq!(HostSyncGuard::depth(), 1);
            assert!(HostSyncGuard::check("event_synchronize").is_err());
        }

        // Outer guard dropped; syncs allowed again.
        assert!(!HostSyncGuard::is_active());
        assert_eq!(HostSyncGuard::depth(), 0);
        assert!(check_host_sync("stream_synchronize").is_ok());

        // Panic unwind safety: dropping guards during unwind must restore depth to 0.
        let unwound = std::panic::catch_unwind(|| {
            let _g1 = enter_no_sync_scope();
            let _g2 = HostSyncGuard::enter();
            assert_eq!(HostSyncGuard::depth(), 2);
            panic!("simulated launch failure");
        });
        assert!(unwound.is_err());
        assert!(!HostSyncGuard::is_active());
        assert_eq!(HostSyncGuard::depth(), 0);
        assert!(check_host_sync("stream_synchronize").is_ok());
    }

    #[test]
    fn host_fault_wakes_waiter_promptly_and_arena_drives_doorbell_mode() {
        use crate::family::mem::elastic_arena::{
            ElasticArena, ElasticArenaConfig, ExpertHeatProfile, ExpertId,
        };

        let channel = Arc::new(DoorbellChannel::new());
        let seq = channel.publish_request().unwrap();
        let fault_channel = Arc::clone(&channel);
        let signaller = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(5));
            fault_channel.signal_host_fault(ABORT_HOST_FAULT)
        });
        let started = Instant::now();
        let err = channel
            .wait_for_host_with_bound(seq, Duration::from_secs(5))
            .unwrap_err();
        assert!(started.elapsed() < Duration::from_secs(2));
        assert!(matches!(err, EngError::Backend { .. }), "{err:?}");
        assert_eq!(signaller.join().unwrap(), ABORT_HOST_FAULT);
        assert_eq!(channel.abort_word().code(), ABORT_HOST_FAULT);

        // Verify ElasticArena residency drives DoorbellCoordinator ResidentOnly <-> Doorbell.
        const MIB: u64 = 1 << 20;
        let experts = ExpertId::grid(1, 4);
        let profile = ExpertHeatProfile::new();
        let config = ElasticArenaConfig {
            min_lend_pages: 16,
            reclaim_quiet_secs: 5,
            ..ElasticArenaConfig::new(MIB, 64, 16 * MIB)
        };
        let (mut arena, _) =
            ElasticArena::from_startup(128 * MIB, &experts, &profile, config).unwrap();
        let mut coord = DoorbellCoordinator::new();
        assert_eq!(
            coord.refresh_mode(arena.any_host_resident()),
            GraphPairMode::ResidentOnly
        );
        let t0 = Instant::now();
        arena.lend_for_kv(1, t0).unwrap();
        assert_eq!(
            coord.refresh_mode(arena.any_host_resident()),
            GraphPairMode::Doorbell
        );
        arena.try_reclaim(64, t0 + Duration::from_secs(5));
        assert_eq!(
            coord.refresh_mode(arena.any_host_resident()),
            GraphPairMode::ResidentOnly
        );
    }

    #[test]
    fn popularity_tracker_rejects_invalid_config_and_supports_tumbling_window_reset() {
        assert!(
            WindowedPopularityTracker::new(PopularityConfig {
                layers: 0,
                experts_per_layer: 4,
                rebalance_interval: 10,
                decay_shift: 1,
                top_k_candidates: 2,
            })
            .is_err()
        );
        assert!(
            WindowedPopularityTracker::new(PopularityConfig {
                layers: 1,
                experts_per_layer: 4,
                rebalance_interval: 0,
                decay_shift: 1,
                top_k_candidates: 2,
            })
            .is_err()
        );

        let mut tracker = WindowedPopularityTracker::new(PopularityConfig {
            layers: 1,
            experts_per_layer: 4,
            rebalance_interval: 4, // cold start at 4 / 4 = 1
            decay_shift: 0,        // tumbling window: zero all counters on rebalance
            top_k_candidates: 2,
        })
        .unwrap();
        let resident = [true, true, false, false];
        tracker.record_demand(0, 2, 10).unwrap();
        let plan = tracker.advance_step(&[&resident]).unwrap().unwrap();
        assert_eq!(plan.step, 1);
        assert!(plan.is_cold_start);
        assert_eq!(plan.layers[0].promote[0].expert, 2);
        assert_eq!(tracker.count(0, 2), Some(0));
    }
}
