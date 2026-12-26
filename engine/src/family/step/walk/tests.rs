use super::*;
use std::cell::{Cell, RefCell};

#[derive(Debug, PartialEq, Eq)]
enum Call {
    Begin(usize),
    Read(usize, Half, usize),
    Branch(usize, Half, usize, usize),
    Apply(usize, Half, usize),
    Tap(usize, Half),
    HostUpdate,
}

struct Driver<'a> {
    calls: &'a RefCell<Vec<Call>>,
    fail_branch: bool,
}

impl Visits for Driver<'_> {
    fn range(&self) -> Range<usize> {
        0..5
    }

    fn begin(&mut self, n: usize) -> Result<(), EngError> {
        self.calls.borrow_mut().push(Call::Begin(n));
        Ok(())
    }

    fn read(&mut self, visit: usize, half: Half, n: usize) -> Result<(), EngError> {
        self.calls.borrow_mut().push(Call::Read(visit, half, n));
        Ok(())
    }

    fn branch(&mut self, visit: usize, half: Half, n: usize, p0: usize) -> Result<(), EngError> {
        self.calls
            .borrow_mut()
            .push(Call::Branch(visit, half, n, p0));
        if self.fail_branch {
            return Err(EngError::BadRequest("branch refused".into()));
        }
        Ok(())
    }

    fn apply(&mut self, visit: usize, half: Half, n: usize) -> Result<(), EngError> {
        self.calls.borrow_mut().push(Call::Apply(visit, half, n));
        Ok(())
    }
}

#[test]
fn ranges_keep_absolute_visits_without_restarting_the_chunk() {
    let calls = RefCell::new(Vec::new());
    let mut driver = Driver {
        calls: &calls,
        fail_branch: false,
    };
    let tap = |visit, half| {
        calls.borrow_mut().push(Call::Tap(visit, half));
        Ok(())
    };
    visits_in(&mut driver, 2..3, 4, 17, tap).unwrap();
    calls.borrow_mut().push(Call::HostUpdate);
    visits_in(&mut driver, 3..5, 4, 17, tap).unwrap();

    let mut expected = Vec::new();
    for visit in 2..5 {
        if visit == 3 {
            expected.push(Call::HostUpdate);
        }
        for half in [Half::Mixer, Half::Forward] {
            expected.extend([
                Call::Read(visit, half, 4),
                Call::Branch(visit, half, 4, 17),
                Call::Apply(visit, half, 4),
                Call::Tap(visit, half),
            ]);
        }
    }
    assert_eq!(calls.into_inner(), expected);
}

#[test]
fn paired_walk_reduces_only_mixer_branches_before_either_apply() {
    let calls = RefCell::new(Vec::new());
    let driver = || Driver {
        calls: &calls,
        fail_branch: false,
    };
    let mut a = driver();
    let mut b = driver();
    let err = paired_attention([&mut a, &mut b], 1, 7, |visit, half| {
        if half == Half::Forward {
            return Ok(());
        }
        calls.borrow_mut().push(Call::HostUpdate);
        if visit == 0 {
            Ok(())
        } else {
            Err(EngError::BadRequest("sum failed".into()))
        }
    })
    .unwrap_err();
    assert!(matches!(err, EngError::BadRequest(message) if message == "sum failed"));
    let mut expected = vec![Call::Begin(1), Call::Begin(1)];
    for visit in 0..=1 {
        for half in [Half::Mixer, Half::Forward] {
            for _ in 0..2 {
                expected.extend([Call::Read(visit, half, 1), Call::Branch(visit, half, 1, 7)]);
            }
            if half == Half::Mixer {
                expected.push(Call::HostUpdate);
            }
            if visit == 1 {
                break;
            }
            expected.extend([Call::Apply(visit, half, 1), Call::Apply(visit, half, 1)]);
        }
    }
    assert_eq!(calls.into_inner(), expected);
}

#[test]
fn a_router_fault_stops_both_ranks_before_the_forward_residual() {
    let calls = RefCell::new(Vec::new());
    let mut a = Driver {
        calls: &calls,
        fail_branch: false,
    };
    let mut b = Driver {
        calls: &calls,
        fail_branch: false,
    };
    let result = paired_attention([&mut a, &mut b], 1, 0, |_, half| match half {
        Half::Mixer => Ok(()),
        Half::Forward => Err(EngError::BadRequest("router fault".into())),
    });
    assert!(result.is_err());
    assert_eq!(
        calls.borrow().last(),
        Some(&Call::Branch(0, Half::Forward, 1, 0))
    );
    assert!(
        !calls
            .borrow()
            .iter()
            .any(|c| matches!(c, Call::Apply(_, Half::Forward, _)))
    );
}

#[test]
fn paired_walk_does_not_publish_when_the_second_branch_fails() {
    let calls = RefCell::new(Vec::new());
    let mut a = Driver {
        calls: &calls,
        fail_branch: false,
    };
    let mut b = Driver {
        calls: &calls,
        fail_branch: true,
    };
    let result = paired_attention([&mut a, &mut b], 1, 0, |_, _| {
        panic!("published a failed half")
    });
    assert!(result.is_err());
    assert!(!calls.borrow().iter().any(|c| matches!(c, Call::Apply(..))));
}

#[test]
fn full_walk_begins_once_and_stops_on_a_branch_error() {
    let calls = RefCell::new(Vec::new());
    let mut driver = Driver {
        calls: &calls,
        fail_branch: true,
    };
    let err = visits(&mut driver, 1, 8, |_, _| panic!("tapped a failed half")).unwrap_err();
    assert!(matches!(err, EngError::BadRequest(message) if message == "branch refused"));
    assert_eq!(
        calls.into_inner(),
        [
            Call::Begin(1),
            Call::Read(0, Half::Mixer, 1),
            Call::Branch(0, Half::Mixer, 1, 8),
        ]
    );
}

/// A chunk step that records the walk's calls. From the `fault_after`-th run on, the status
/// word answers the error a router fault maps to.
#[derive(Debug)]
struct Steps {
    chunk: usize,
    cells: usize,
    runs: Cell<usize>,
    calls: RefCell<Vec<String>>,
    fault_after: usize,
}

impl Steps {
    fn new(chunk: usize, cells: usize, fault_after: usize) -> Self {
        Self {
            chunk,
            cells,
            runs: Cell::new(0),
            calls: RefCell::new(Vec::new()),
            fault_after,
        }
    }

    fn log(&self, call: &str) {
        self.calls.borrow_mut().push(call.to_owned());
    }

    fn calls(&self) -> Vec<String> {
        self.calls.borrow().clone()
    }
}

impl ChunkStep for Steps {
    fn family(&self) -> &'static str {
        "fake"
    }

    fn chunk_rows(&self) -> usize {
        self.chunk
    }

    fn cells(&self) -> usize {
        self.cells
    }

    fn vocab(&self) -> usize {
        16
    }

    fn run_chunk(&mut self, tokens: &[u32], pos0: usize) -> Result<(), EngError> {
        self.log(&format!("run {} @ {pos0}", tokens.len()));
        self.runs.set(self.runs.get() + 1);
        Ok(())
    }

    fn check_status(&self) -> Result<(), EngError> {
        self.log("status");
        if self.runs.get() <= self.fault_after {
            return Ok(());
        }
        Err(EngError::Backend {
            operation: "route_experts",
            message: "the router reported a fault".to_owned(),
        })
    }

    fn head_row(&self, row: usize) -> Result<Vec<f32>, EngError> {
        self.log(&format!("head {row}"));
        Ok(vec![row as f32])
    }

    fn drain(&self) -> Result<(), EngError> {
        self.log("drain");
        Ok(())
    }
}

#[test]
fn a_recorded_fault_ends_the_feed_before_the_next_chunk() {
    let mut step = Steps::new(2, 16, 1);
    let err = feed(&mut step, &[1, 2, 3, 4, 5], 0, HeadRows::Last).unwrap_err();
    assert_eq!(
        err,
        EngError::Backend {
            operation: "route_experts",
            message: "the router reported a fault".to_owned(),
        }
    );
    assert_eq!(step.calls(), ["run 2 @ 0", "status", "run 2 @ 2", "status"]);
}

#[test]
fn every_chunk_is_checked_before_its_head_rows() {
    let mut step = Steps::new(2, 16, usize::MAX);
    let logits = feed(&mut step, &[1, 2, 3], 4, HeadRows::Last).unwrap();
    assert_eq!(logits, vec![vec![0.0]]);
    assert_eq!(
        step.calls(),
        ["run 2 @ 4", "status", "run 1 @ 6", "status", "head 0"]
    );

    let mut step = Steps::new(8, 16, usize::MAX);
    feed(&mut step, &[1, 2], 0, HeadRows::None).unwrap();
    assert_eq!(step.calls(), ["run 2 @ 0", "status", "drain"]);
}

#[test]
fn a_span_past_the_cells_and_a_head_row_past_the_chunk_are_refused() {
    assert_eq!(
        check_span("fake", 6, 3, 8).unwrap_err(),
        EngError::ContextLimit("fake: 3 rows at position 6 exceed the 8 cached positions".into())
    );
    // An overflowing position and a full state are both refusals.
    assert!(matches!(
        check_span("fake", usize::MAX, 1, 8),
        Err(EngError::ContextLimit(_))
    ));
    assert!(matches!(
        check_span("fake", 1, 1, 0),
        Err(EngError::ContextLimit(_))
    ));
    assert_eq!(
        check_head_row("fake", 3, 3).unwrap_err(),
        EngError::BadRequest("fake: head row 3 is outside the 3 rows of the chunk".into())
    );
    assert_eq!(check_head_row("fake", 2, 3), Ok(()));

    let mut step = Steps::new(2, 8, usize::MAX);
    assert!(matches!(
        feed(&mut step, &[1; 4], 6, HeadRows::None),
        Err(EngError::ContextLimit(_))
    ));
    assert!(step.calls().is_empty(), "nothing runs for a refused span");
}

struct NoLogitsSteps(Steps);

impl ChunkStep for NoLogitsSteps {
    fn family(&self) -> &'static str {
        self.0.family()
    }
    fn chunk_rows(&self) -> usize {
        self.0.chunk_rows()
    }
    fn cells(&self) -> usize {
        self.0.cells()
    }
    fn vocab(&self) -> usize {
        self.0.vocab()
    }
    fn run_chunk(&mut self, tokens: &[u32], pos0: usize) -> Result<(), EngError> {
        self.0.run_chunk(tokens, pos0)
    }
    fn run_chunk_no_logits(&mut self, tokens: &[u32], pos0: usize) -> Result<(), EngError> {
        self.0.log(&format!("run_kv {} @ {pos0}", tokens.len()));
        self.0.runs.set(self.0.runs.get() + 1);
        Ok(())
    }
    fn check_status(&self) -> Result<(), EngError> {
        self.0.check_status()
    }
    fn head_row(&self, row: usize) -> Result<Vec<f32>, EngError> {
        self.0.head_row(row)
    }
    fn drain(&self) -> Result<(), EngError> {
        self.0.drain()
    }
}

#[test]
fn no_logits_chunks_route_through_run_chunk_no_logits() {
    let mut step = NoLogitsSteps(Steps::new(2, 16, usize::MAX));
    feed(&mut step, &[1, 2, 3], 0, HeadRows::None).unwrap();
    assert_eq!(
        step.0.calls(),
        ["run_kv 2 @ 0", "status", "run_kv 1 @ 2", "status", "drain"]
    );

    let mut step = NoLogitsSteps(Steps::new(2, 16, usize::MAX));
    feed(&mut step, &[1, 2, 3], 4, HeadRows::Last).unwrap();
    assert_eq!(
        step.0.calls(),
        ["run_kv 2 @ 4", "status", "run 1 @ 6", "status", "head 0"]
    );

    let mut step = NoLogitsSteps(Steps::new(2, 16, usize::MAX));
    feed(&mut step, &[1, 2, 3], 4, HeadRows::All).unwrap();
    assert_eq!(
        step.0.calls(),
        [
            "run 2 @ 4",
            "status",
            "head 0",
            "head 1",
            "run 1 @ 6",
            "status",
            "head 0"
        ]
    );
}

#[test]
fn trunk_graphed_walk_segments_dense_deferred_plain_and_post_visits() {
    use super::{GraphPhaseEvent, VisitGraphMode, WalkGraphState, visits_in_trunk_graphed};
    use std::cell::Cell;

    struct SegModel {
        calls: RefCell<Vec<(&'static str, usize)>>,
        cur: Cell<usize>,
        pending: Cell<bool>,
        modes: [VisitGraphMode; 3],
    }

    impl Visits for SegModel {
        fn range(&self) -> Range<usize> {
            0..self.modes.len()
        }
        fn enter(&mut self, visit: usize, _n: usize, _p0: usize) -> Result<(), EngError> {
            self.calls.borrow_mut().push(("enter", visit));
            Ok(())
        }
        fn read(&mut self, visit: usize, half: Half, _n: usize) -> Result<(), EngError> {
            self.calls.borrow_mut().push((
                match half {
                    Half::Mixer => "mix_read",
                    Half::Forward => "fwd_read",
                },
                visit,
            ));
            if half == Half::Mixer && self.pending.replace(false) {
                self.cur.set(1 - self.cur.get());
            }
            Ok(())
        }
        fn branch(
            &mut self,
            visit: usize,
            half: Half,
            _n: usize,
            _p0: usize,
        ) -> Result<(), EngError> {
            self.calls.borrow_mut().push((
                match half {
                    Half::Mixer => "mix_branch",
                    Half::Forward => "fwd_branch",
                },
                visit,
            ));
            Ok(())
        }
        fn apply(&mut self, visit: usize, half: Half, _n: usize) -> Result<(), EngError> {
            self.calls.borrow_mut().push((
                match half {
                    Half::Mixer => "mix_apply",
                    Half::Forward => "fwd_apply",
                },
                visit,
            ));
            if half == Half::Forward {
                match self.modes[visit] {
                    VisitGraphMode::PreForwardOnly => self.pending.set(true),
                    VisitGraphMode::PreForwardWithPost | VisitGraphMode::WholeVisit => {
                        self.cur.set(1 - self.cur.get());
                    }
                }
            }
            Ok(())
        }
        fn input_rows(&mut self, visit: usize, _n: usize, _p0: usize) -> Result<(), EngError> {
            self.calls.borrow_mut().push(("input_rows", visit));
            Ok(())
        }
        fn graph_state(&self) -> WalkGraphState {
            WalkGraphState {
                cur: self.cur.get(),
                pending_forward_delta: self.pending.get(),
            }
        }
        fn set_graph_state(&self, state: WalkGraphState) {
            self.cur.set(state.cur);
            self.pending.set(state.pending_forward_delta);
        }
        fn graph_mode(&self, visit: usize) -> VisitGraphMode {
            self.modes[visit]
        }
    }

    let mut eager = SegModel {
        calls: RefCell::new(Vec::new()),
        cur: Cell::new(0),
        pending: Cell::new(false),
        modes: [
            VisitGraphMode::WholeVisit,
            VisitGraphMode::PreForwardOnly,
            VisitGraphMode::PreForwardWithPost,
        ],
    };
    let mut graphed = SegModel {
        calls: RefCell::new(Vec::new()),
        cur: Cell::new(0),
        pending: Cell::new(false),
        modes: eager.modes,
    };

    visits_in(&mut eager, 0..3, 1, 5, |_, _| Ok(())).unwrap();
    let mut phases = Vec::new();
    let mut saved: std::collections::BTreeMap<(usize, bool), WalkGraphState> =
        std::collections::BTreeMap::new();
    // Pass 1: record all phases and check identical trace order + final cursor state.
    visits_in_trunk_graphed(&mut graphed, 0..3, 1, 5, |visit, is_post, m, body| {
        phases.push((visit, is_post));
        let out = body(m)?;
        saved.insert((visit, is_post), out);
        Ok(out)
    })
    .unwrap();
    assert_eq!(*eager.calls.borrow(), *graphed.calls.borrow());
    assert_eq!(eager.graph_state(), graphed.graph_state());
    assert_eq!(phases, vec![(0, false), (1, false), (2, false), (2, true)]);

    // Pass 2: replay without running closures — only dynamic Forward::branch and deferred apply run,
    // while saved WalkGraphState transitions reproduce the exact same cursor state at the end.
    graphed.calls.borrow_mut().clear();
    graphed.cur.set(0);
    graphed.pending.set(false);
    visits_in_trunk_graphed(&mut graphed, 0..3, 1, 5, |visit, is_post, _m, _body| {
        Ok(*saved.get(&(visit, is_post)).unwrap())
    })
    .unwrap();
    assert_eq!(
        *graphed.calls.borrow(),
        vec![
            ("fwd_branch", 1),
            ("fwd_apply", 1),
            ("input_rows", 1),
            ("fwd_branch", 2),
        ]
    );
    assert_eq!(eager.graph_state(), graphed.graph_state());
    let _ = GraphPhaseEvent::BeforeCaptureRetry;
}
