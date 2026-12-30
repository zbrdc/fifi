//! Shared in-graph section timing algebra, capability status, and two-bank ping-pong state
//! machine for captured decode steps.
//!
//! Pure host planning (`MarkedGroup`, `FineSplit`, `SectionPlan`, `SectionTimes`, `section_plan`),
//! capability status ([`SectionTimingSupport`]), tri-state env parsing
//! ([`step_section_timing_enabled`]), and event rotation ([`PingPongBank`]) compile on every
//! backend without CUDA assumptions.
//! On `native-cuda`, [`StepSectionMarks`] owns two banks of external-record [`TimingEvent`]s.
//! It swaps graph event-record nodes between replays via `cudaGraphExecEventRecordNodeSetEvent`
//! without re-capturing.
//!
//! The idea follows DeepInfer's graph timer.
//! Events recorded with the external-record flag inside a stream capture become event-record nodes
//! of the captured graph, so every replay re-records them.
//! Only one layer of each run of identical layers gets a timing pair, scaled by the run size in
//! [`section_plan`].
//! DeepInfer marks the second layer of each group.
//! A singleton run marks its only layer.

use crate::EngError;
use crate::family::AttentionKind;

#[cfg(feature = "native-cuda")]
use std::cell::RefCell;

#[cfg(feature = "native-cuda")]
use crate::kernels::cuda::{CudaContext, DeviceStream, GraphExec, TimingEvent};

/// Environment switch opting into shared in-graph step section timing (default off, `=0` rollback).
pub(crate) const STEP_SECTION_TIMING_ENV: &str = "FIFI_STEP_SECTION_TIMING";

/// Number of rotating timing-event banks used to avoid overwriting unread/in-flight events.
pub(crate) const PING_PONG_BANKS: usize = 2;

/// Explicit backend capability status for in-graph section timing.
#[cfg_attr(
    not(test),
    allow(dead_code, reason = "queried by capability diagnostics and unit tests")
)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SectionTimingSupport {
    /// Backend supports captured external event-record nodes and optional lock-free ping-pong swap.
    #[cfg_attr(
        not(feature = "native-cuda"),
        allow(dead_code, reason = "constructed only on native-cuda")
    )]
    Supported { in_graph_ping_pong: bool },
    /// Backend does not provide captured event-record node swapping. It never degrades silently.
    #[cfg_attr(
        feature = "native-cuda",
        allow(dead_code, reason = "constructed only on non-CUDA backends")
    )]
    Unsupported {
        backend: &'static str,
        reason: &'static str,
    },
}

/// Reports whether the compiled backend supports in-graph section timing.
#[cfg_attr(
    not(test),
    allow(dead_code, reason = "queried by capability diagnostics and unit tests")
)]
pub(crate) const fn section_timing_support() -> SectionTimingSupport {
    #[cfg(feature = "native-cuda")]
    {
        SectionTimingSupport::Supported {
            in_graph_ping_pong: true,
        }
    }
    #[cfg(all(
        not(feature = "native-cuda"),
        feature = "native-metal",
        target_os = "macos",
        target_arch = "aarch64"
    ))]
    {
        SectionTimingSupport::Unsupported {
            backend: "metal",
            reason: "Metal command-buffer timing has no swappable graph event-record nodes",
        }
    }
    #[cfg(all(
        not(feature = "native-cuda"),
        not(all(feature = "native-metal", target_os = "macos", target_arch = "aarch64"))
    ))]
    {
        SectionTimingSupport::Unsupported {
            backend: "cpu",
            reason: "CPU execution has no device graph event-record nodes",
        }
    }
}

/// Parses the strict tri-state `FIFI_STEP_SECTION_TIMING` override.
///
/// Unset stays off (`false`). `1`/`true`/`on` enables (`true`). `0`/`false`/`off`/`no` rolls
/// back (`false`). Unrecognized values fail closed with [`EngError::BadRequest`].
pub(crate) fn parse_step_section_timing(raw: Option<&str>) -> Result<bool, EngError> {
    let Some(trimmed) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
        return Ok(false);
    };
    crate::env_switch::parse_bool_word(trimmed, true).ok_or_else(|| {
        EngError::BadRequest(format!(
            "{STEP_SECTION_TIMING_ENV} accepts 1, true, on, 0, false, off or no; got {trimmed:?}"
        ))
    })
}

/// Reads and validates [`STEP_SECTION_TIMING_ENV`] through the shared env resolver.
#[cfg_attr(
    not(feature = "native-cuda"),
    allow(
        dead_code,
        reason = "called by CUDA StepSectionMarks::from_env_for_kinds"
    )
)]
pub(crate) fn step_section_timing_enabled() -> Result<bool, EngError> {
    let raw = crate::env_switch::read_env_opt(
        STEP_SECTION_TIMING_ENV,
        std::env::var(STEP_SECTION_TIMING_ENV),
    )
    .map_err(EngError::BadRequest)?;
    parse_step_section_timing(raw.as_deref())
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct BankFifo {
    order: [usize; PING_PONG_BANKS],
    head: usize,
    len: usize,
}

impl BankFifo {
    const fn new() -> Self {
        Self {
            order: [0; PING_PONG_BANKS],
            head: 0,
            len: 0,
        }
    }

    fn front(&self) -> Option<usize> {
        (self.len > 0).then(|| self.order[self.head])
    }

    fn push_back(&mut self, bank: usize) -> Result<(), EngError> {
        if self.len >= PING_PONG_BANKS {
            return Err(EngError::BadRequest(format!(
                "section timing: FIFO queue is full (capacity {PING_PONG_BANKS})"
            )));
        }
        let tail = (self.head + self.len) % PING_PONG_BANKS;
        self.order[tail] = bank;
        self.len += 1;
        Ok(())
    }

    fn remove(&mut self, bank: usize) {
        let mut keep = [0usize; PING_PONG_BANKS];
        let mut kept = 0usize;
        for offset in 0..self.len {
            let entry = self.order[(self.head + offset) % PING_PONG_BANKS];
            if entry != bank {
                keep[kept] = entry;
                kept += 1;
            }
        }
        self.order = keep;
        self.head = 0;
        self.len = kept;
    }

    fn clear(&mut self) {
        self.order = [0; PING_PONG_BANKS];
        self.head = 0;
        self.len = 0;
    }
}

/// Validates that `bank` is within `0..PING_PONG_BANKS`.
pub(crate) fn validate_bank_index(bank: usize) -> Result<usize, EngError> {
    if bank >= PING_PONG_BANKS {
        return Err(EngError::BadRequest(format!(
            "section timing: invalid bank {bank} (expected < {PING_PONG_BANKS})"
        )));
    }
    Ok(bank)
}

/// Validates that a measured whole-step duration in milliseconds is finite and non-negative.
#[cfg_attr(
    not(any(feature = "native-cuda", test)),
    allow(dead_code, reason = "called by CUDA StepSectionMarks and host tests")
)]
pub(crate) fn validate_whole_ms(whole_ms: f32) -> Result<f32, EngError> {
    if !whole_ms.is_finite() || whole_ms < 0.0 {
        return Err(EngError::BadRequest(format!(
            "section timing: whole-step reading {whole_ms} ms is invalid"
        )));
    }
    Ok(whole_ms)
}

/// Pure host state machine rotating between two timing-event banks so consecutive overlapped graph
/// launches never overwrite an in-flight or unread bank.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct PingPongBank {
    next_bank: usize,
    in_flight_fifo: BankFifo,
    readable_fifo: BankFifo,
    in_flight: [bool; PING_PONG_BANKS],
    readable: [bool; PING_PONG_BANKS],
    swaps: u64,
    tokens_timed: u64,
}

impl Default for PingPongBank {
    fn default() -> Self {
        Self::new()
    }
}

impl PingPongBank {
    pub(crate) const fn new() -> Self {
        Self {
            next_bank: 0,
            in_flight_fifo: BankFifo::new(),
            readable_fifo: BankFifo::new(),
            in_flight: [false; PING_PONG_BANKS],
            readable: [false; PING_PONG_BANKS],
            swaps: 0,
            tokens_timed: 0,
        }
    }

    #[cfg(test)]
    pub(crate) fn next_bank(&self) -> usize {
        self.next_bank
    }

    pub(crate) fn swaps(&self) -> u64 {
        self.swaps
    }

    pub(crate) fn tokens_timed(&self) -> u64 {
        self.tokens_timed
    }

    /// Reports true for an in-flight or unread bank.
    pub(crate) fn has_active_or_unread(&self) -> bool {
        self.in_flight.iter().any(|&busy| busy) || self.readable.iter().any(|&ready| ready)
    }

    /// Validates that `bank` is in range, not in flight, and not unread.
    pub(crate) fn ensure_bank_free(&self, bank: usize) -> Result<usize, EngError> {
        let bank = validate_bank_index(bank)?;
        if self.in_flight[bank] || self.readable[bank] {
            return Err(EngError::BadRequest(format!(
                "section timing: bank {bank} is still in flight or unread"
            )));
        }
        Ok(bank)
    }

    /// Validates that `bank` is in range, matches `next_bank`, and is not in flight or unread.
    #[cfg_attr(
        not(test),
        allow(
            dead_code,
            reason = "used by StepSectionMarks::prepare_bank_replay and Slice 2b overlap wiring"
        )
    )]
    pub(crate) fn validate_prepare_bank(&self, bank: usize) -> Result<usize, EngError> {
        let bank = validate_bank_index(bank)?;
        if bank != self.next_bank {
            return Err(EngError::BadRequest(format!(
                "section timing: bank mismatch on launch (got {bank}, expected {})",
                self.next_bank
            )));
        }
        self.ensure_bank_free(bank)
    }

    /// Validates that `bank` is in range and equals the oldest unread FIFO bank.
    #[cfg_attr(
        not(test),
        allow(
            dead_code,
            reason = "used by StepSectionMarks::complete_bank_and_read and Slice 2b overlap wiring"
        )
    )]
    pub(crate) fn ensure_bank_readable(&self, bank: usize) -> Result<usize, EngError> {
        let bank = validate_bank_index(bank)?;
        let front = self.readable_bank()?;
        if front != bank {
            return Err(EngError::BadRequest(format!(
                "section timing: bank mismatch on read (got {bank}, expected {front})"
            )));
        }
        Ok(bank)
    }

    /// Validates the next bank is neither in flight nor unread before mutating a graph.
    pub(crate) fn ensure_next_bank_free(&self) -> Result<usize, EngError> {
        self.ensure_bank_free(self.next_bank)
    }

    /// Reserves and returns the next bank for an upcoming launch, advancing to the alternate bank.
    /// Refuses a bank that is still in flight or unread.
    /// A true `counted_swap` increments `swaps`.
    pub(crate) fn begin_launch(&mut self, counted_swap: bool) -> Result<usize, EngError> {
        let bank = self.ensure_next_bank_free()?;
        self.in_flight_fifo.push_back(bank)?;
        self.in_flight[bank] = true;
        self.next_bank = (bank + 1) % PING_PONG_BANKS;
        if counted_swap {
            self.swaps = self.swaps.saturating_add(1);
        }
        Ok(bank)
    }

    /// Resets bank rotation to bank 0 and reserves bank 0 for an unswapped launch.
    ///
    /// Returns [`EngError::BadRequest`] without resetting for an in-flight or unread bank.
    #[cfg_attr(
        not(any(feature = "native-cuda", test)),
        allow(
            dead_code,
            reason = "called by CUDA StepSectionMarks::note_bank0_launch"
        )
    )]
    pub(crate) fn note_bank0_launch(&mut self) -> Result<usize, EngError> {
        if self.has_active_or_unread() {
            return Err(EngError::BadRequest(
                "section timing: cannot record bank 0 launch while a bank is in flight or unread"
                    .to_owned(),
            ));
        }
        self.reset();
        self.begin_launch(false)
    }

    /// Records that `bank` (0 or 1) completed on the device and is safe to query.
    pub(crate) fn complete_bank(&mut self, bank: usize) -> Result<(), EngError> {
        let bank = validate_bank_index(bank)?;
        if self.in_flight[bank] {
            self.in_flight[bank] = false;
            self.in_flight_fifo.remove(bank);
        }
        if !self.readable[bank] {
            self.readable_fifo.push_back(bank)?;
            self.readable[bank] = true;
        }
        Ok(())
    }

    /// Marks the oldest launched in-flight bank complete in FIFO order and returns it.
    pub(crate) fn complete_in_flight(&mut self) -> Result<Option<usize>, EngError> {
        let Some(bank) = self.in_flight_fifo.front() else {
            return Ok(None);
        };
        self.complete_bank(bank)?;
        Ok(Some(bank))
    }

    /// Returns the oldest completed bank whose events are safe to read.
    pub(crate) fn readable_bank(&self) -> Result<usize, EngError> {
        self.readable_fifo.front().ok_or_else(|| {
            EngError::BadRequest("section timing: no completed marked token to read".to_owned())
        })
    }

    /// Marks `bank` as read by the host.
    pub(crate) fn mark_read(&mut self, bank: usize) {
        if bank < PING_PONG_BANKS && self.readable[bank] {
            self.readable[bank] = false;
            self.readable_fifo.remove(bank);
            self.tokens_timed = self.tokens_timed.saturating_add(1);
        }
    }

    /// Clears all in-flight and completed bank flags while preserving lifetime counters.
    pub(crate) fn reset(&mut self) {
        self.next_bank = 0;
        self.in_flight_fifo.clear();
        self.readable_fifo.clear();
        self.in_flight = [false; PING_PONG_BANKS];
        self.readable = [false; PING_PONG_BANKS];
    }
}

/// Whole-step reading produced by [`StepSectionMarks`] for one completed marked decode token.
#[cfg_attr(
    not(feature = "native-cuda"),
    allow(dead_code, reason = "constructed by CUDA StepSectionMarks")
)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct StepTimingReading {
    pub(crate) whole_ms: f32,
    pub(crate) bank: usize,
    pub(crate) swaps: u64,
    pub(crate) tokens_timed: u64,
}

/// Two-bank external-event wrapper for shared CUDA [`super::loop_step::LoopStep`] decode graphs.
///
/// Eager warm-up and initial capture record bank 0 events. Before each subsequent
/// graph replay, [`Self::prepare_graph_replay`] rotates to the alternate bank and calls
/// [`GraphExec::swap_timing_events`] without re-capturing.
#[cfg(feature = "native-cuda")]
pub(crate) struct StepSectionMarks {
    plan: SectionPlan,
    family: &'static str,
    banks: [(TimingEvent, TimingEvent); PING_PONG_BANKS],
    state: PingPongBank,
    last_reading: Option<StepTimingReading>,
}

#[cfg(feature = "native-cuda")]
impl StepSectionMarks {
    /// Allocates two timing-event pairs up front so their addresses stay stable across captures.
    pub(crate) fn new(
        ctx: &CudaContext,
        kinds: &[AttentionKind],
        family: &'static str,
    ) -> Result<Self, EngError> {
        let bank0 = (ctx.event_timing()?, ctx.event_timing()?);
        let bank1 = (ctx.event_timing()?, ctx.event_timing()?);
        Ok(Self {
            plan: section_plan(kinds),
            family,
            banks: [bank0, bank1],
            state: PingPongBank::new(),
            last_reading: None,
        })
    }

    /// Reads [`STEP_SECTION_TIMING_ENV`] and builds timing marks for an active opt-in.
    pub(crate) fn from_env_for_kinds(
        ctx: &CudaContext,
        kinds: impl IntoIterator<Item = AttentionKind>,
        family: &'static str,
    ) -> Result<Option<Self>, EngError> {
        if !step_section_timing_enabled()? {
            return Ok(None);
        }
        let collected: Vec<AttentionKind> = kinds.into_iter().collect();
        Self::new(ctx, &collected, family).map(Some)
    }

    /// Prepares an optional timing-mark handle before a graph replay and resets on error.
    pub(crate) fn prepare_replay_opt(
        marks: Option<&RefCell<Self>>,
        graph: &GraphExec<'_>,
    ) -> Result<(), EngError> {
        let Some(marks) = marks else {
            return Ok(());
        };
        let res = marks.borrow_mut().prepare_graph_replay(graph);
        if res.is_err() {
            marks.borrow_mut().reset();
        }
        res.map(|_| ())
    }

    /// Wraps `body` with bank-0 opening and closing events for an active mark handle.
    pub(crate) fn run_marked_opt(
        marks: Option<&RefCell<Self>>,
        stream: &DeviceStream,
        mut body: impl FnMut() -> Result<(), EngError>,
    ) -> Result<(), EngError> {
        let Some(marks) = marks else {
            return body();
        };
        marks.borrow().record_whole_start(stream)?;
        let res = body();
        if res.is_err() {
            marks.borrow_mut().reset();
            return res;
        }
        marks.borrow().record_whole_end(stream)
    }

    /// Resets timing marks on error, or records a bank-0 launch for eager or initial capture.
    pub(crate) fn finish_result_opt<T>(
        marks: Option<&RefCell<Self>>,
        was_recorded: bool,
        result: Result<T, EngError>,
    ) -> Result<T, EngError> {
        let Some(marks) = marks else {
            return result;
        };
        let Ok(value) = result else {
            marks.borrow_mut().reset();
            return result;
        };
        if !was_recorded {
            marks.borrow_mut().note_bank0_launch()?;
        }
        Ok(value)
    }

    /// Records the bank-0 opening event before the decode step body (captured inside a window).
    pub(crate) fn record_whole_start(&self, stream: &DeviceStream) -> Result<(), EngError> {
        stream.record_timing(&self.banks[0].0)
    }

    /// Records the bank-0 closing event after the decode step body (captured inside a window).
    pub(crate) fn record_whole_end(&self, stream: &DeviceStream) -> Result<(), EngError> {
        stream.record_timing(&self.banks[0].1)
    }

    /// Notes that an eager or freshly captured launch recorded bank 0 on the stream.
    ///
    /// Returns [`EngError::BadRequest`] without resetting for an in-flight or unread bank.
    pub(crate) fn note_bank0_launch(&mut self) -> Result<(), EngError> {
        let _ = self.state.note_bank0_launch()?;
        Ok(())
    }

    /// Selects the next ping-pong bank and rebinds `graph`'s event-record nodes before launch.
    pub(crate) fn prepare_graph_replay(
        &mut self,
        graph: &GraphExec<'_>,
    ) -> Result<usize, EngError> {
        let target_bank = self.state.ensure_next_bank_free()?;
        let pairs = [
            (&self.banks[0].0, &self.banks[target_bank].0),
            (&self.banks[0].1, &self.banks[target_bank].1),
        ];
        graph.swap_timing_events(&pairs)?;
        self.state.begin_launch(true)
    }

    #[allow(
        dead_code,
        reason = "staged Slice 2a single-owner bank helper; Slice 2b wires LoopStep"
    )]
    fn ensure_standalone_idle(&self) -> Result<(), EngError> {
        if self.state.has_active_or_unread() {
            return Err(EngError::BadRequest(
                "section timing: standalone bank state is active; reset before external bank control"
                    .to_owned(),
            ));
        }
        Ok(())
    }

    fn record_reading(&mut self, reading: StepTimingReading) {
        if reading.tokens_timed <= 4 || reading.tokens_timed.is_multiple_of(32) {
            eprintln!(
                "section_timing family={} groups={} bank={} whole_ms={:.4} swaps={} tokens={}",
                self.family,
                self.plan.groups.len(),
                reading.bank,
                reading.whole_ms,
                reading.swaps,
                reading.tokens_timed
            );
        }
        self.last_reading = Some(reading);
    }

    /// Rebinds `graph`'s event-record nodes to `bank` under external [`PingPongBank`] ownership.
    ///
    /// Rejects invalid, busy, or mismatched banks without modifying `self.state`.
    #[allow(
        dead_code,
        reason = "staged Slice 2a single-owner bank helper; Slice 2b wires LoopStep"
    )]
    pub(crate) fn prepare_bank_replay(
        &mut self,
        graph: &GraphExec<'_>,
        bank: usize,
        owner: &PingPongBank,
    ) -> Result<(), EngError> {
        let target_bank = owner.validate_prepare_bank(bank)?;
        self.ensure_standalone_idle()?;
        let pairs = [
            (&self.banks[0].0, &self.banks[target_bank].0),
            (&self.banks[0].1, &self.banks[target_bank].1),
        ];
        graph.swap_timing_events(&pairs)
    }

    /// Reads and validates `bank`'s elapsed duration under external [`PingPongBank`] ownership.
    ///
    /// Call before `owner.mark_read(bank)` so `tokens_timed` counts the completed token.
    /// Rejects invalid, unread-mismatched, or mixed standalone state without mutating `self.state`.
    #[allow(
        dead_code,
        reason = "staged Slice 2a single-owner bank helper; Slice 2b wires LoopStep"
    )]
    pub(crate) fn complete_bank_and_read(
        &mut self,
        bank: usize,
        owner: &PingPongBank,
    ) -> Result<StepTimingReading, EngError> {
        let bank = owner.ensure_bank_readable(bank)?;
        self.ensure_standalone_idle()?;
        let (start, end) = &self.banks[bank];
        let whole_ms = validate_whole_ms(start.elapsed_ms_since(end)?)?;
        let reading = StepTimingReading {
            whole_ms,
            bank,
            swaps: owner.swaps(),
            tokens_timed: owner.tokens_timed().saturating_add(1),
        };
        self.record_reading(reading);
        Ok(reading)
    }

    /// Completes the in-flight bank after the caller synchronizes the stream, validates the
    /// elapsed whole-step reading, stores it, and emits a bounded stderr summary.
    pub(crate) fn complete_and_read(&mut self) -> Result<Option<StepTimingReading>, EngError> {
        let Some(bank) = self.state.complete_in_flight()? else {
            return Ok(None);
        };
        let ready = self.state.readable_bank()?;
        debug_assert_eq!(ready, bank);
        let (start, end) = &self.banks[bank];
        let whole_ms = start.elapsed_ms_since(end)?;
        self.state.mark_read(bank);
        let whole_ms = validate_whole_ms(whole_ms)?;
        let reading = StepTimingReading {
            whole_ms,
            bank,
            swaps: self.state.swaps(),
            tokens_timed: self.state.tokens_timed(),
        };
        self.record_reading(reading);
        Ok(Some(reading))
    }

    /// Latest validated whole-step reading for completed marked tokens.
    #[allow(
        dead_code,
        reason = "inspected by upcoming LoopStep timing tests and diagnostics"
    )]
    pub(crate) fn last_reading(&self) -> Option<StepTimingReading> {
        self.last_reading
    }

    /// Clears pending in-flight state after an error or session reset.
    pub(crate) fn reset(&mut self) {
        self.state.reset();
    }
}

/// One marked run of identical layer kinds: the timer measures only `layer`, and the reading
/// stands for `size` layers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct MarkedGroup {
    /// The layer whose mixer+MoE pair carries the timing pair (the second of the run, or the
    /// only layer of a singleton run).
    pub(crate) layer: usize,
    pub(crate) size: usize,
}

/// The finer split of the marks: the mixer half of each marked layer (`Mixer`..`Moe` opening,
/// so the MoE half is the group reading minus it) and the `LmHead` op alone, split out of the
/// tail. Twenty-two extra event nodes per graph. The decode-attribution lane reads these.
#[derive(Debug, Clone, Default)]
pub(crate) struct FineSplit {
    pub(crate) mixer_ms: Vec<f32>,
    /// The attention core of each marked layer (`Conv`/`AttnPrep` to `Delta`/`AttnDecode` end),
    /// inside its mixer reading. The projections and norms are the mixer reading minus it.
    pub(crate) core_ms: Vec<f32>,
    pub(crate) head_ms: f32,
    /// The router half of each marked layer's MoE section (`Moe` to `Router` end).
    /// Empty for unarmed MoE sub-splits (non-native layouts, tiered).
    pub(crate) router_ms: Vec<f32>,
    /// The expert-matvec span of each marked layer's MoE section (`Router` to `ExpertDownQ` end),
    /// shared expert and combine included. The remaining MoE tail is the group reading minus
    /// mixer, router, and this span. Empty like `router_ms`.
    pub(crate) experts_ms: Vec<f32>,
}

#[derive(Debug, Clone)]
pub(crate) struct SectionPlan {
    pub(crate) groups: Vec<MarkedGroup>,
}

#[derive(Debug, Clone)]
pub(crate) struct SectionTimes {
    embed_ms: f32,
    tail_ms: f32,
    group_ms: Vec<f32>,
    sizes: Vec<usize>,
    whole_ms: f32,
    #[cfg_attr(
        not(test),
        allow(
            dead_code,
            reason = "validated in reconcile and read by section_timing tests"
        )
    )]
    fine: FineSplit,
}

/// The marks of a layer-kind table: the second layer of each maximal run of equal kinds, in
/// layer order.
pub(crate) fn section_plan(kinds: &[AttentionKind]) -> SectionPlan {
    let mut groups = Vec::new();
    let mut run_start = 0;
    for at in 1..=kinds.len() {
        let run_ends = at == kinds.len() || kinds[at] != kinds[run_start];
        if run_ends {
            let size = at - run_start;
            groups.push(MarkedGroup {
                layer: run_start + usize::from(size > 1),
                size,
            });
            run_start = at;
        }
    }
    SectionPlan { groups }
}

impl SectionPlan {
    /// Reconciles the marked readings of one replay into extrapolated sections.
    /// Every reading must be finite and non-negative, and the whole token strictly positive.
    /// Each marked group needs one reading. Any other input returns an error.
    pub(crate) fn reconcile(
        &self,
        embed_ms: f32,
        tail_ms: f32,
        group_ms: &[f32],
        fine: FineSplit,
        whole_ms: f32,
    ) -> Result<SectionTimes, EngError> {
        let check = |what: &str, ms: f32| -> Result<(), EngError> {
            if !ms.is_finite() || ms < 0.0 {
                return Err(EngError::BadRequest(format!(
                    "section timing: the {what} reading is not a finite non-negative time"
                )));
            }
            Ok(())
        };
        check("embed", embed_ms)?;
        check("tail", tail_ms)?;
        if group_ms.len() != self.groups.len() {
            return Err(EngError::BadRequest(format!(
                "section timing: {} group readings for {} marked groups",
                group_ms.len(),
                self.groups.len()
            )));
        }
        for (at, ms) in group_ms.iter().enumerate() {
            check(&format!("group {at}"), *ms)?;
        }
        if fine.mixer_ms.len() != self.groups.len() {
            return Err(EngError::BadRequest(format!(
                "section timing: {} mixer readings for {} marked groups",
                fine.mixer_ms.len(),
                self.groups.len()
            )));
        }
        for (at, ms) in fine.mixer_ms.iter().enumerate() {
            check(&format!("mixer {at}"), *ms)?;
        }
        if fine.core_ms.len() != self.groups.len() {
            return Err(EngError::BadRequest(format!(
                "section timing: {} core readings for {} marked groups",
                fine.core_ms.len(),
                self.groups.len()
            )));
        }
        for (at, ms) in fine.core_ms.iter().enumerate() {
            check(&format!("core {at}"), *ms)?;
        }
        for (what, readings) in [("router", &fine.router_ms), ("experts", &fine.experts_ms)] {
            if !readings.is_empty() && readings.len() != self.groups.len() {
                return Err(EngError::BadRequest(format!(
                    "section timing: {} {what} readings for {} marked groups",
                    readings.len(),
                    self.groups.len()
                )));
            }
            for (at, ms) in readings.iter().enumerate() {
                check(&format!("{what} {at}"), *ms)?;
            }
        }
        check("head", fine.head_ms)?;
        check("whole token", whole_ms)?;
        if whole_ms <= 0.0 {
            return Err(EngError::BadRequest(
                "section timing: the whole-token reading is not positive".to_owned(),
            ));
        }
        let times = SectionTimes {
            embed_ms,
            tail_ms,
            group_ms: group_ms.to_vec(),
            sizes: self.groups.iter().map(|group| group.size).collect(),
            whole_ms,
            fine,
        };
        if !times.extrapolated_ms().is_finite() || !times.whole_ratio().is_finite() {
            return Err(EngError::BadRequest(
                "section timing: the derived totals are not finite".to_owned(),
            ));
        }
        Ok(times)
    }
}

#[cfg_attr(
    not(feature = "native-cuda"),
    allow(
        dead_code,
        reason = "read by CUDA section timing callers and host tests"
    )
)]
impl SectionTimes {
    pub(crate) fn embed_ms(&self) -> f32 {
        self.embed_ms
    }

    pub(crate) fn tail_ms(&self) -> f32 {
        self.tail_ms
    }

    pub(crate) fn whole_ms(&self) -> f32 {
        self.whole_ms
    }

    #[cfg(test)]
    pub(crate) fn group_marked_ms(&self) -> &[f32] {
        &self.group_ms
    }

    #[cfg(test)]
    pub(crate) fn mixer_marked_ms(&self) -> &[f32] {
        &self.fine.mixer_ms
    }

    #[cfg(test)]
    pub(crate) fn core_marked_ms(&self) -> &[f32] {
        &self.fine.core_ms
    }

    #[cfg(test)]
    pub(crate) fn head_ms(&self) -> f32 {
        self.fine.head_ms
    }

    #[cfg(test)]
    pub(crate) fn router_marked_ms(&self) -> &[f32] {
        &self.fine.router_ms
    }

    #[cfg(test)]
    pub(crate) fn experts_marked_ms(&self) -> &[f32] {
        &self.fine.experts_ms
    }

    pub(crate) fn extrapolated_ms(&self) -> f32 {
        self.embed_ms
            + self.tail_ms
            + self
                .group_ms
                .iter()
                .zip(&self.sizes)
                .map(|(ms, size)| ms * *size as f32)
                .sum::<f32>()
    }

    pub(crate) fn whole_ratio(&self) -> f32 {
        self.extrapolated_ms() / self.whole_ms
    }

    #[cfg(test)]
    pub(crate) fn group_totals_ms(&self) -> Vec<f32> {
        self.group_ms
            .iter()
            .zip(&self.sizes)
            .map(|(ms, size)| ms * *size as f32)
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::family::AttentionKind::{DeltaNet, Full, Qsa};

    #[test]
    fn step_section_timing_switch_defaults_off_and_rejects_invalid() {
        assert!(!parse_step_section_timing(None).unwrap());
        assert!(!parse_step_section_timing(Some("")).unwrap());
        assert!(!parse_step_section_timing(Some("   ")).unwrap());
        for on in ["1", "true", "TRUE", "on", " On "] {
            assert!(parse_step_section_timing(Some(on)).unwrap(), "on={on:?}");
        }
        for off in ["0", "false", "FALSE", "off", "no", " NO "] {
            assert!(
                !parse_step_section_timing(Some(off)).unwrap(),
                "off={off:?}"
            );
        }
        for bad in ["2", "yes", "auto", "maybe"] {
            assert!(
                matches!(
                    parse_step_section_timing(Some(bad)),
                    Err(EngError::BadRequest(_))
                ),
                "bad={bad:?}"
            );
        }
    }

    #[test]
    fn section_timing_support_reports_explicit_backend_capability() {
        match section_timing_support() {
            #[cfg(feature = "native-cuda")]
            SectionTimingSupport::Supported { in_graph_ping_pong } => {
                assert!(in_graph_ping_pong);
            }
            #[cfg(not(feature = "native-cuda"))]
            SectionTimingSupport::Unsupported { backend, reason } => {
                assert!(!backend.is_empty());
                assert!(!reason.is_empty());
            }
            other => panic!("unexpected support for current backend: {other:?}"),
        }
    }

    #[test]
    fn ping_pong_bank_rotates_without_overwriting_in_flight_or_unread_bank() {
        let mut bank = PingPongBank::new();
        assert_eq!(bank.next_bank(), 0);
        assert!(bank.readable_bank().is_err());

        let b0 = bank.begin_launch(false).unwrap();
        assert_eq!(b0, 0);
        assert_eq!(bank.next_bank(), 1);
        assert_eq!(bank.swaps(), 0);
        assert!(bank.readable_bank().is_err());

        // Overlapped launch 2 takes bank 1 before bank 0 completes.
        let b1 = bank.begin_launch(true).unwrap();
        assert_eq!(b1, 1);
        assert_eq!(bank.next_bank(), 0);
        assert_eq!(bank.swaps(), 1);
        assert!(bank.readable_bank().is_err());

        // A third launch while both banks are in flight must fail closed.
        assert!(matches!(
            bank.begin_launch(true),
            Err(EngError::BadRequest(_))
        ));

        // Completing bank 1 then bank 0 keeps both readable until read.
        bank.complete_bank(1).unwrap();
        bank.complete_bank(0).unwrap();
        let first = bank.readable_bank().unwrap();
        bank.mark_read(first);
        let second = bank.readable_bank().unwrap();
        assert_ne!(first, second);
        bank.mark_read(second);
        assert_eq!(bank.tokens_timed(), 2);
        assert!(bank.readable_bank().is_err());

        // Re-launching bank 0 succeeds once read; completing in-flight frees it.
        assert_eq!(bank.begin_launch(true).unwrap(), 0);
        assert_eq!(bank.complete_in_flight().unwrap(), Some(0));
        // Unread bank 0 blocks a wrap-around launch into bank 0.
        assert_eq!(bank.begin_launch(true).unwrap(), 1);
        assert!(matches!(
            bank.begin_launch(true),
            Err(EngError::BadRequest(_))
        ));
        bank.mark_read(0);
        assert_eq!(bank.complete_in_flight().unwrap(), Some(1));
        bank.mark_read(1);
        assert_eq!(bank.tokens_timed(), 4);

        // Invalid bank index fails closed.
        assert!(matches!(
            bank.complete_bank(PING_PONG_BANKS),
            Err(EngError::BadRequest(_))
        ));
    }

    #[test]
    fn ping_pong_bank_completes_strictly_fifo_under_overlap() {
        let mut bank = PingPongBank::new();

        // Launch bank 0 then bank 1 before completing either.
        assert_eq!(bank.begin_launch(false).unwrap(), 0);
        assert_eq!(bank.begin_launch(true).unwrap(), 1);

        // Oldest launched bank (0) must complete first, leaving bank 1 in flight.
        assert_eq!(bank.complete_in_flight().unwrap(), Some(0));
        assert_eq!(bank.readable_bank().unwrap(), 0);
        assert!(bank.has_active_or_unread());
        bank.mark_read(0);

        // Wrap-around launch takes bank 0 while bank 1 remains the oldest in-flight bank.
        assert_eq!(bank.begin_launch(true).unwrap(), 0);
        assert_eq!(bank.complete_in_flight().unwrap(), Some(1));
        assert_eq!(bank.complete_in_flight().unwrap(), Some(0));
        assert_eq!(bank.complete_in_flight().unwrap(), None);

        // Readable order remains FIFO (bank 1 before bank 0).
        assert_eq!(bank.readable_bank().unwrap(), 1);
        bank.mark_read(1);
        assert_eq!(bank.readable_bank().unwrap(), 0);
        bank.mark_read(0);
        assert!(!bank.has_active_or_unread());
        assert_eq!(bank.swaps(), 2);
        assert_eq!(bank.tokens_timed(), 3);

        // Out-of-order explicit completion removes the target bank and preserves the other bank.
        assert_eq!(bank.begin_launch(true).unwrap(), 1);
        assert_eq!(bank.begin_launch(true).unwrap(), 0);
        bank.complete_bank(0).unwrap();
        assert_eq!(bank.complete_in_flight().unwrap(), Some(1));
        assert_eq!(bank.complete_in_flight().unwrap(), None);
        assert_eq!(bank.readable_bank().unwrap(), 0);
        bank.mark_read(0);
        assert_eq!(bank.readable_bank().unwrap(), 1);
        bank.mark_read(1);
        assert_eq!(bank.tokens_timed(), 5);
    }

    #[test]
    fn note_bank0_launch_refuses_clobbering_in_flight_alternate_bank() {
        let mut bank = PingPongBank::new();

        // Idle state accepts a bank 0 launch and reserves bank 0.
        assert_eq!(bank.note_bank0_launch().unwrap(), 0);
        assert!(bank.has_active_or_unread());
        assert_eq!(bank.next_bank(), 1);

        // In-flight bank 0 blocks a second note_bank0_launch without wiping state.
        assert!(matches!(
            bank.note_bank0_launch(),
            Err(EngError::BadRequest(_))
        ));
        assert!(bank.in_flight[0]);
        assert_eq!(bank.next_bank(), 1);

        // Advance to an in-flight alternate bank (bank 1).
        assert_eq!(bank.complete_in_flight().unwrap(), Some(0));
        bank.mark_read(0);
        assert_eq!(bank.begin_launch(true).unwrap(), 1);
        assert_eq!(bank.next_bank(), 0);
        assert!(matches!(
            bank.note_bank0_launch(),
            Err(EngError::BadRequest(_))
        ));
        assert!(bank.in_flight[1]);
        assert_eq!(bank.next_bank(), 0);

        // Completing bank 1 without reading it still refuses to clobber the unread bank.
        assert_eq!(bank.complete_in_flight().unwrap(), Some(1));
        assert!(matches!(
            bank.note_bank0_launch(),
            Err(EngError::BadRequest(_))
        ));
        assert_eq!(bank.readable_bank().unwrap(), 1);

        // Reading bank 1 clears active/unread state so bank 0 launch succeeds again.
        bank.mark_read(1);
        assert_eq!(bank.note_bank0_launch().unwrap(), 0);
        assert_eq!(bank.complete_in_flight().unwrap(), Some(0));
        bank.mark_read(0);
        assert!(!bank.has_active_or_unread());
    }

    #[test]
    fn validate_bank_helpers_reject_mismatch_and_invalid_readings_without_mutation() {
        assert_eq!(validate_bank_index(0).unwrap(), 0);
        assert_eq!(validate_bank_index(1).unwrap(), 1);
        assert!(matches!(
            validate_bank_index(PING_PONG_BANKS),
            Err(EngError::BadRequest(_))
        ));
        assert_eq!(validate_whole_ms(0.0).unwrap(), 0.0);
        assert_eq!(validate_whole_ms(1.5).unwrap(), 1.5);
        for bad in [-0.1, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            assert!(matches!(
                validate_whole_ms(bad),
                Err(EngError::BadRequest(_))
            ));
        }

        let mut owner = PingPongBank::new();
        assert_eq!(owner.validate_prepare_bank(0).unwrap(), 0);
        assert!(matches!(
            owner.validate_prepare_bank(1),
            Err(EngError::BadRequest(_))
        ));
        assert!(matches!(
            owner.validate_prepare_bank(PING_PONG_BANKS),
            Err(EngError::BadRequest(_))
        ));
        assert!(matches!(
            owner.ensure_bank_readable(0),
            Err(EngError::BadRequest(_))
        ));
        assert!(!owner.has_active_or_unread());
        assert_eq!(owner.swaps(), 0);

        // Run 10 overlapped wrap-around steps validating single-owner invariants on each step.
        assert_eq!(owner.begin_launch(false).unwrap(), 0);
        for step in 1..10usize {
            let launch_bank = step % PING_PONG_BANKS;
            let wrong_bank = (launch_bank + 1) % PING_PONG_BANKS;
            assert!(matches!(
                owner.validate_prepare_bank(wrong_bank),
                Err(EngError::BadRequest(_))
            ));
            assert_eq!(
                owner.validate_prepare_bank(launch_bank).unwrap(),
                launch_bank
            );
            assert_eq!(owner.begin_launch(true).unwrap(), launch_bank);

            let expected_done = (step - 1) % PING_PONG_BANKS;
            assert_eq!(owner.complete_in_flight().unwrap(), Some(expected_done));
            assert!(matches!(
                owner.ensure_bank_readable(launch_bank),
                Err(EngError::BadRequest(_))
            ));
            assert_eq!(
                owner.ensure_bank_readable(expected_done).unwrap(),
                expected_done
            );
            owner.mark_read(expected_done);
        }
        assert_eq!(owner.complete_in_flight().unwrap(), Some(1));
        assert_eq!(owner.ensure_bank_readable(1).unwrap(), 1);
        owner.mark_read(1);
        assert_eq!(owner.swaps(), 9);
        assert_eq!(owner.tokens_timed(), 10);
        assert!(!owner.has_active_or_unread());
    }

    #[test]
    fn shared_section_plan_groups_and_validates_inputs() {
        let plan = section_plan(&[Full, Full, DeltaNet, Qsa, Qsa, Qsa]);
        assert_eq!(
            plan.groups,
            vec![
                MarkedGroup { layer: 1, size: 2 },
                MarkedGroup { layer: 2, size: 1 },
                MarkedGroup { layer: 4, size: 3 },
            ]
        );
        let fine = FineSplit {
            mixer_ms: vec![0.4, 0.2, 0.5],
            core_ms: vec![0.2, 0.1, 0.3],
            head_ms: 0.1,
            router_ms: vec![],
            experts_ms: vec![],
        };
        let times = plan
            .reconcile(0.2, 0.3, &[0.8, 0.4, 1.0], fine, 5.5)
            .unwrap();
        assert!((times.extrapolated_ms() - 5.5).abs() < 1e-5);
        assert!((times.whole_ratio() - 1.0).abs() < 1e-5);
        assert_eq!(times.group_totals_ms(), vec![1.6, 0.4, 3.0]);
    }
}
