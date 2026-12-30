//! The phase clock of a step: the device time and the host time of each phase, over many steps.
//!
//! WHAT: [`PhaseClock`] (a CUDA backend build) holds a pool of the context's timing events. A step
//! names its phases once ([`Phase`], through [`declare_phases`]) and opens them in call order. An
//! open records one event on the step's stream behind the queued work and takes a host stamp. One
//! phase lies between two opens. Its device time is the time of the stream from one mark to the
//! next. Its host time is what the host did between the two stamps. Closing a step adds its
//! readings to the totals of its group ([`Marks::set_group`]). Thus a caller whose fed and sampled
//! tokens take different phases keeps them apart. A phase the host runs without the device keeps a
//! host time only ([`Marks::host_only`]).
//!
//! WHY two clocks: an eagerly launched step runs behind its host. Thus a host clock alone cannot
//! say whether device kernels, host launches, or a wait bind a phase. Together the two clocks give
//! two indicators, and no more. For a phase with longer host time, the stream had nothing left of
//! that phase for that duration. That is a starvation indicator (launches, a host computation,
//! or a staging read may cause it). For a phase with longer device time, the stream was still
//! running after the host left. That is an overlap indicator. Neither indicator says which phase
//! is on the critical path. A phase may still matter with a small indicator because the step waits
//! for its device work. A phase has one of three kinds: work, wait, or sync. Work means queued
//! kernels. Wait means the host holds the step. Sync means the host blocks until the device
//! reaches the mark (a read-back).
//!
//! The close also reads two counters of the context: the operations the step's stream enqueued
//! and the host calls that blocked on the device. Both are counts, not estimates and not
//! durations: how long a blocking call held the host is not measured by them. The marks of the
//! clock and its own wait are taken out.
//!
//! WHAT IT DOES NOT SAY: the device time of a phase is a span of the stream, not busy time. Gaps
//! between kernels inside a phase are not seen. It carries no bytes and no energy, and it names no
//! critical path.
//!
//! Cost: every open is one event record and one clock read on the host. Every close waits for the
//! device and reads one elapsed time per phase. A profile puts the step with the clock off next to
//! the steps with it on.
//!
//! Errors: the clock never fails a step. A mark or a reading that fails stops the clock, and the
//! report says why. The step goes on unmarked.

use std::fmt::Write;
use std::time::Duration;

#[cfg(feature = "native-cuda")]
use std::time::Instant;

#[cfg(feature = "native-cuda")]
use std::{cell::RefCell, rc::Rc};

#[cfg(feature = "native-cuda")]
use crate::EngError;
#[cfg(feature = "native-cuda")]
use crate::kernels::cuda::{CudaContext, DeviceStream, TimingEvent};

/// Whether the device works or stands idle in a phase.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PhaseKind {
    /// Kernels the phase queued: its device time is work.
    Work,
    /// The host holds the step there (a host computation, a staging read): the device may stand
    /// starved.
    Wait,
    /// The host blocks there until the device reaches the next mark (a read-back).
    Sync,
}

impl PhaseKind {
    fn word(self) -> &'static str {
        match self {
            Self::Work => "work",
            Self::Wait => "wait",
            Self::Sync => "sync",
        }
    }
}

/// One named phase of a step.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Phase {
    /// The phase's name in the report.
    pub(crate) name: &'static str,
    pub(crate) kind: PhaseKind,
}

/// Declares the phases of one step as a `Copy` enum with one variant per phase. It defines
/// `ALL` (the name and kind of every variant, in variant order) and `index` (the variant's
/// place in `ALL`).
#[cfg_attr(not(feature = "native-cuda"), allow(unused_macros))]
macro_rules! declare_phases {
    ($vis:vis enum $name:ident { $($variant:ident => $text:literal, $kind:ident;)* }) => {
        #[derive(Debug, Clone, Copy, PartialEq, Eq)]
        $vis enum $name {
            $($variant,)*
        }
        impl $name {
            $vis const ALL: &'static [$crate::family::step::phase_clock::Phase] = &[
                $($crate::family::step::phase_clock::Phase {
                    name: $text,
                    kind: $crate::family::step::phase_clock::PhaseKind::$kind,
                },)*
            ];

            /// The variant's place in [`Self::ALL`].
            $vis const fn index(self) -> usize {
                self as usize
            }
        }
    };
}
#[cfg_attr(not(feature = "native-cuda"), allow(unused_imports))]
pub(crate) use declare_phases;

/// A step owner's handle on a phase clock. The default handle has no clock (no profile on) and
/// marks nothing, so an unprofiled step pays one test per mark.
#[cfg(feature = "native-cuda")]
#[derive(Clone, Default)]
pub(crate) struct Marks(Option<Rc<RefCell<PhaseClock>>>);

#[cfg(feature = "native-cuda")]
impl Marks {
    /// The handle on `clock`.
    pub(crate) fn new(clock: PhaseClock) -> Self {
        Self(Some(Rc::new(RefCell::new(clock))))
    }

    /// True with a phase clock attached (`INFERENCE_FLASH_NEXT_PROFILE`).
    pub(crate) fn is_armed(&self) -> bool {
        self.0.is_some()
    }

    /// Opens `phase`: an event on the stream behind the work queued so far, and a host stamp.
    pub(crate) fn open(&self, stream: &DeviceStream, phase: usize) {
        if let Some(clock) = &self.0 {
            clock.borrow_mut().open(stream, phase);
        }
    }

    /// Adds the host time of a phase that has no device boundary.
    pub(crate) fn host_only(&self, phase: usize, spent: Duration) {
        if let Some(clock) = &self.0 {
            clock.borrow_mut().host_only(phase, spent);
        }
    }

    /// Prepares a new step and drops the marks of any step that never closed.
    pub(crate) fn begin_step(&self) {
        if let Some(clock) = &self.0 {
            clock.borrow_mut().begin_step();
        }
    }

    /// Names the group the steps count in until the next call: a group past the clock's groups
    /// changes nothing.
    pub(crate) fn set_group(&self, group: usize) {
        if let Some(clock) = &self.0 {
            clock.borrow_mut().set_group(group);
        }
    }

    /// Ends the step behind `last`. Every `report_every` steps read since the last report
    /// across all groups, returns the report and resets the totals. Every other step returns an
    /// empty string.
    pub(crate) fn close(&self, stream: &DeviceStream, last: usize, report_every: u64) -> String {
        self.0.as_ref().map_or_else(String::new, |clock| {
            clock.borrow_mut().close(stream, last, report_every)
        })
    }

    /// The report of the steps read so far, group by group. The totals then reset. Empty without
    /// a clock.
    pub(crate) fn take_report(&self) -> String {
        self.0
            .as_ref()
            .map_or_else(String::new, |clock| clock.borrow_mut().take_report())
    }
}

/// The phase clock of one step owner: the pool of its marks and the totals of its groups.
#[cfg(feature = "native-cuda")]
pub(crate) struct PhaseClock {
    phases: &'static [Phase],
    /// One timing event per mark a step can open.
    pool: Vec<TimingEvent>,
    /// The host stamps of the marks the step opened so far, in open order.
    marks: Vec<Instant>,
    /// The phase each of those marks opened.
    opened: Vec<usize>,
    /// The readings of each group of steps.
    totals: Vec<PhaseTotals>,
    /// The group the steps being marked count in.
    group: usize,
    broken: Option<String>,
    /// The marks that found no pool entry.
    dropped: u64,
    /// The stream's count of enqueued operations and the process's count of blocking host calls,
    /// both read at the step's first mark.
    enqueued_at_begin: u64,
    blocked_at_begin: u64,
}

#[cfg(feature = "native-cuda")]
impl PhaseClock {
    /// A clock over `phases` whose steps can open up to `events` marks each, counting `groups`
    /// groups of steps apart (one, at least). The events exist from here on, so no step creates
    /// one.
    pub(crate) fn new(
        ctx: &CudaContext,
        phases: &'static [Phase],
        events: usize,
        groups: usize,
    ) -> Result<Self, EngError> {
        let mut pool = Vec::with_capacity(events);
        for _ in 0..events {
            pool.push(ctx.event_timing()?);
        }
        Ok(Self {
            phases,
            pool,
            marks: Vec::with_capacity(events),
            opened: Vec::with_capacity(events),
            totals: (0..groups.max(1))
                .map(|_| PhaseTotals::new(phases.len()))
                .collect(),
            group: 0,
            broken: None,
            dropped: 0,
            enqueued_at_begin: 0,
            blocked_at_begin: 0,
        })
    }

    fn open(&mut self, stream: &DeviceStream, phase: usize) {
        if self.broken.is_some() {
            return;
        }
        if self.marks.is_empty() {
            // The first mark of a step. The two counters are read here, so that what the step
            // enqueued and waited is what they hold at its end, less this step's marks and wait.
            self.enqueued_at_begin = stream.operations();
            self.blocked_at_begin = DeviceStream::blocking_calls();
        }
        let Some(event) = self.pool.get(self.marks.len()) else {
            self.dropped += 1;
            return;
        };
        if let Err(error) = stream.record_timing(event) {
            let why = format!("the mark of {} failed: {error:?}", self.name(phase));
            self.stop(why);
            return;
        }
        self.marks.push(Instant::now());
        self.opened.push(phase);
    }

    fn host_only(&mut self, phase: usize, spent: Duration) {
        if self.broken.is_none() {
            self.totals[self.group].add_host_only(phase, spent);
        }
    }

    fn begin_step(&mut self) {
        self.marks.clear();
        self.opened.clear();
    }

    fn set_group(&mut self, group: usize) {
        if group < self.totals.len() {
            self.group = group;
        }
    }

    /// Ends the step behind `last` and returns the report after `report_every` steps are read
    /// since the last report. The totals then reset. Every other step, and a clock that stopped,
    /// returns an empty string.
    ///
    /// The wait before the readings: a fault queued on the stream surfaces there, as in any wait
    /// of the step's owner.
    fn close(&mut self, stream: &DeviceStream, last: usize, report_every: u64) -> String {
        if self.broken.is_some() {
            self.marks.clear();
            self.opened.clear();
            return String::new();
        }
        self.open(stream, last);
        if let Err(error) = stream.synchronize() {
            self.stop(format!("the wait before the readings failed: {error:?}"));
            return String::new();
        }
        // Every mark of the clock is one event the stream enqueued, and the wait above is the
        // one call of the clock that blocked on the device.
        let own = self.opened.len() as u64;
        self.read(
            stream
                .operations()
                .saturating_sub(self.enqueued_at_begin)
                .saturating_sub(own),
            DeviceStream::blocking_calls()
                .saturating_sub(self.blocked_at_begin)
                .saturating_sub(1),
        );
        if report_every == 0 || !self.steps().is_multiple_of(report_every) {
            return String::new();
        }
        let report = self.report();
        self.clear();
        report
    }

    fn steps(&self) -> u64 {
        self.totals.iter().map(PhaseTotals::steps).sum()
    }

    fn take_report(&mut self) -> String {
        let report = self.report();
        self.clear();
        report
    }

    /// The report, group by group. A group without a step has no lines.
    fn report(&self) -> String {
        let mut out = String::new();
        if self.steps() == 0 {
            out.push_str("step phases: no step read\n");
        }
        for (group, totals) in self.totals.iter().enumerate() {
            if totals.steps() > 0 {
                let _ = writeln!(out, "step phases: group {group}");
                out.push_str(&totals.report(self.phases));
            }
        }
        if let Some(why) = &self.broken {
            let _ = writeln!(out, "step phases: the clock stopped: {why}");
        }
        if self.dropped > 0 {
            let _ = writeln!(
                out,
                "step phases: {} marks found no pool entry",
                self.dropped
            );
        }
        out
    }

    fn clear(&mut self) {
        self.totals.iter_mut().for_each(PhaseTotals::clear);
        self.dropped = 0;
    }

    /// Adds the marks of a drained step to the totals of its group. Also adds the stream's enqueued
    /// operations (`operations`) and the host calls that blocked on the device (`blocking`),
    /// excluding the clock's own.
    fn read(&mut self, operations: u64, blocking: u64) {
        let Some((whole_device_us, whole_host_us)) = self.whole() else {
            return;
        };
        let group = self.group;
        let mut failed = None;
        let events = self.pool.iter().zip(self.pool.iter().skip(1));
        let marks = self.opened.iter().zip(events).zip(self.marks.windows(2));
        for ((phase, (before, after)), stamps) in marks {
            match before.elapsed_ms_since(after) {
                Ok(ms) => self.totals[group].add(*phase, micros(ms), stamps[1] - stamps[0]),
                Err(error) => {
                    failed = Some(format!("a phase reading failed: {error:?}"));
                    break;
                }
            }
        }
        self.marks.clear();
        self.opened.clear();
        if let Some(why) = failed {
            self.stop(why);
            return;
        }
        self.totals[group].close_step(whole_device_us, whole_host_us, operations, blocking);
    }

    /// The step from its first mark to its last, on the device and on the host. `None` for fewer
    /// than two marks, and for a reading that failed (which stops the clock).
    fn whole(&mut self) -> Option<(f64, f64)> {
        if self.marks.len() < 2 {
            self.marks.clear();
            self.opened.clear();
            return None;
        }
        let (first, end) = (&self.pool[0], &self.pool[self.marks.len() - 1]);
        let whole_device_us = match first.elapsed_ms_since(end) {
            Ok(ms) => micros(ms),
            Err(error) => {
                let why = format!("the whole-step reading failed: {error:?}");
                self.stop(why);
                return None;
            }
        };
        let whole_host_us = micros_duration(self.marks[self.marks.len() - 1] - self.marks[0]);
        Some((whole_device_us, whole_host_us))
    }

    fn name(&self, phase: usize) -> &'static str {
        self.phases
            .get(phase)
            .map_or("an unnamed phase", |phase| phase.name)
    }

    fn stop(&mut self, why: String) {
        self.marks.clear();
        self.opened.clear();
        if self.broken.is_none() {
            self.broken = Some(why);
        }
    }
}

/// Milliseconds of a CUDA reading as microseconds.
#[cfg(feature = "native-cuda")]
fn micros(ms: f32) -> f64 {
    f64::from(ms) * 1_000.0
}

fn micros_duration(spent: Duration) -> f64 {
    spent.as_secs_f64() * 1_000_000.0
}

/// The readings of the steps a clock read, in microseconds.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct PhaseTotals {
    /// Per phase: the time of the stream between the phase's marks.
    device_us: Vec<f64>,
    /// Per phase: the host time between the same marks (exclusive on the host's line).
    host_us: Vec<f64>,
    /// Per phase: the host time by which the host outlasted the stream (a starvation indicator).
    starve_us: Vec<f64>,
    /// Per phase: the device time by which the stream outlasted the host (an overlap indicator).
    spill_us: Vec<f64>,
    host_only_us: Vec<f64>,
    /// The steps in which a phase was seen.
    seen: Vec<u64>,
    steps: u64,
    whole_device_us: f64,
    whole_host_us: f64,
    /// Operations the stream enqueued and host calls that blocked on the device, over the steps.
    operations: u64,
    blocking: u64,
}

impl PhaseTotals {
    fn new(phases: usize) -> Self {
        Self {
            device_us: vec![0.0; phases],
            host_us: vec![0.0; phases],
            starve_us: vec![0.0; phases],
            spill_us: vec![0.0; phases],
            host_only_us: vec![0.0; phases],
            seen: vec![0; phases],
            steps: 0,
            whole_device_us: 0.0,
            whole_host_us: 0.0,
            operations: 0,
            blocking: 0,
        }
    }

    fn add(&mut self, phase: usize, device_us: f64, host: Duration) {
        let Some(at) = self.device_us.get_mut(phase) else {
            return;
        };
        let host_us = micros_duration(host);
        *at += device_us;
        self.host_us[phase] += host_us;
        self.starve_us[phase] += (host_us - device_us).max(0.0);
        self.spill_us[phase] += (device_us - host_us).max(0.0);
        self.seen[phase] += 1;
    }

    fn add_host_only(&mut self, phase: usize, spent: Duration) {
        if let Some(at) = self.host_only_us.get_mut(phase) {
            *at += micros_duration(spent);
        }
    }

    fn close_step(
        &mut self,
        whole_device_us: f64,
        whole_host_us: f64,
        operations: u64,
        blocking: u64,
    ) {
        self.steps += 1;
        self.whole_device_us += whole_device_us;
        self.whole_host_us += whole_host_us;
        self.operations += operations;
        self.blocking += blocking;
    }

    fn steps(&self) -> u64 {
        self.steps
    }

    /// Two header lines, then one line per phase, each ending in a newline. Times are per step.
    pub(crate) fn report(&self, phases: &[Phase]) -> String {
        if self.steps == 0 {
            return "step phases: no step read\n".to_owned();
        }
        let per = |us: f64| us / self.steps as f64 / 1_000.0;
        let steps = self.steps as f64;
        let mut work = [0.0; 2];
        let mut wait = [0.0; 2];
        let mut sync = [0.0; 2];
        for ((phase, device), host) in phases.iter().zip(&self.device_us).zip(&self.host_us) {
            let kind = match phase.kind {
                PhaseKind::Work => &mut work,
                PhaseKind::Wait => &mut wait,
                PhaseKind::Sync => &mut sync,
            };
            kind[0] += per(*device);
            kind[1] += per(*host);
        }
        let mut out = format!(
            "step phases: {} steps; host wall {:.3} ms/step from the first mark to the last \
             ({:.1} steps/s); device span {:.3} ms/step: {:.3} in work phases, {:.3} in wait \
             phases, {:.3} in sync phases; host {:.3} ms/step: {:.3} in work phases, {:.3} in \
             wait phases, {:.3} in sync phases\n",
            self.steps,
            per(self.whole_host_us),
            if self.whole_host_us > 0.0 {
                1e6 * steps / self.whole_host_us
            } else {
                0.0
            },
            per(self.whole_device_us),
            work[0],
            wait[0],
            sync[0],
            per(self.whole_host_us),
            work[1],
            wait[1],
            sync[1],
        );
        let _ = writeln!(
            out,
            "step phases: device starved {:.3} ms/step (the host the longer in a phase), host \
             run-ahead {:.3} ms/step (the stream the longer in a phase: device work overlapping \
             the host's later phases); {} operations enqueued on the stream per step; {} host \
             calls blocked on the device per step (stream and event waits, blocking copies; the \
             clock's own wait and marks are left out)",
            per(self.starve_us.iter().sum::<f64>()),
            per(self.spill_us.iter().sum::<f64>()),
            self.operations / self.steps,
            self.blocking / self.steps,
        );
        for (at, phase) in phases.iter().enumerate() {
            let name = format!("{:4} {}", phase.kind.word(), phase.name);
            if self.seen[at] == 0 {
                if self.host_only_us[at] > 0.0 {
                    let _ = writeln!(
                        out,
                        "step phase: {name:52} host_ms {:9.3} (host only)",
                        per(self.host_only_us[at])
                    );
                }
                continue;
            }
            let share = if self.whole_device_us > 0.0 {
                100.0 * self.device_us[at] / self.whole_device_us
            } else {
                0.0
            };
            let _ = writeln!(
                out,
                "step phase: {name:52} device_ms {:9.3} host_ms {:9.3} share {:5.1}% starve_ms \
                 {:8.3} spill_ms {:8.3} opens/step {:6.2}",
                per(self.device_us[at]),
                per(self.host_us[at]),
                share,
                per(self.starve_us[at]),
                per(self.spill_us[at]),
                self.seen[at] as f64 / steps,
            );
        }
        out
    }

    fn clear(&mut self) {
        self.device_us.iter_mut().for_each(|us| *us = 0.0);
        self.host_us.iter_mut().for_each(|us| *us = 0.0);
        self.starve_us.iter_mut().for_each(|us| *us = 0.0);
        self.spill_us.iter_mut().for_each(|us| *us = 0.0);
        self.host_only_us.iter_mut().for_each(|us| *us = 0.0);
        self.seen.iter_mut().for_each(|n| *n = 0);
        self.steps = 0;
        self.whole_device_us = 0.0;
        self.whole_host_us = 0.0;
        self.operations = 0;
        self.blocking = 0;
    }
}

#[cfg(test)]
mod tests {
    use super::{Phase, PhaseKind, PhaseTotals};

    declare_phases! {
        pub(super) enum Phases {
            A => "phase a", Work;
            B => "phase b", Wait;
            C => "phase c", Work;
        }
    }

    fn table() -> &'static [Phase] {
        Phases::ALL
    }

    #[test]
    fn a_declared_phase_keeps_its_place() {
        assert_eq!(Phases::A.index(), 0);
        assert_eq!(Phases::B.index(), 1);
        assert_eq!(Phases::C.index(), 2);
        let names: Vec<&str> = table().iter().map(|phase| phase.name).collect();
        assert_eq!(names, ["phase a", "phase b", "phase c"]);
        assert_eq!(table()[Phases::B.index()].kind, PhaseKind::Wait);
    }

    #[test]
    fn the_totals_are_per_step_and_keep_starve_and_run_ahead_apart() {
        let mut totals = PhaseTotals::new(3);
        totals.add(
            Phases::A.index(),
            2_000.0,
            std::time::Duration::from_micros(2_500),
        );
        totals.add(
            Phases::B.index(),
            1_000.0,
            std::time::Duration::from_micros(4_000),
        );
        totals.add_host_only(Phases::C.index(), std::time::Duration::from_micros(300));
        totals.close_step(3_000.0, 6_500.0, 40, 13);
        totals.add(
            Phases::A.index(),
            4_000.0,
            std::time::Duration::from_micros(1_500),
        );
        totals.close_step(4_000.0, 1_500.0, 60, 15);
        // A phase past the table is dropped, not indexed.
        totals.add(7, 9_999.0, std::time::Duration::from_micros(9_999));
        totals.add_host_only(7, std::time::Duration::from_micros(9_999));
        assert_eq!(totals.steps(), 2);
        let report = totals.report(table());
        assert!(!report.contains("9.999"), "{report}");
        let line = |needle: &str| -> String {
            report
                .lines()
                .find(|line| line.contains(needle))
                .unwrap_or_else(|| panic!("no line with {needle} in:\n{report}"))
                .to_owned()
        };
        let header = line("host wall");
        assert!(header.contains("host wall 4.000 ms/step"), "{header}");
        assert!(header.contains("(250.0 steps/s)"), "{header}");
        assert!(header.contains("device span 3.500 ms/step"), "{header}");
        assert!(
            header.contains("3.000 in work phases, 0.500 in wait phases, 0.000 in sync phases"),
            "{header}"
        );
        assert!(
            header.contains("2.000 in work phases, 2.000 in wait phases, 0.000 in sync phases"),
            "{header}"
        );
        let overlap = line("run-ahead");
        assert!(
            overlap.contains("device starved 1.750 ms/step"),
            "{overlap}"
        );
        assert!(
            overlap.contains("host run-ahead 1.250 ms/step"),
            "{overlap}"
        );
        assert!(overlap.contains("50 operations enqueued"), "{overlap}");
        assert!(overlap.contains("14 host calls blocked"), "{overlap}");
        let a = line("phase a");
        assert!(a.contains("device_ms     3.000 host_ms     2.000"), "{a}");
        assert!(a.contains("share  85.7%"), "{a}");
        assert!(a.contains("starve_ms    0.250 spill_ms    1.250"), "{a}");
        let b = line("phase b");
        assert!(b.contains("wait phase b"), "{b}");
        assert!(b.contains("starve_ms    1.500 spill_ms    0.000"), "{b}");
        assert!(b.contains("opens/step   0.50"), "{b}");
        let c = line("phase c");
        assert!(c.contains("host_ms     0.150 (host only)"), "{c}");
        totals.clear();
        assert_eq!(totals.steps(), 0);
        assert_eq!(totals.report(table()), "step phases: no step read\n");
    }
}
