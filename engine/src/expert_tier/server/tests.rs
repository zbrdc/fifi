//! Tests of the CPU-expert server (TCAP C5). A mock port scripts the device's published requests
//! and records the answers. The locator, the shared region and the CPU pool are real, over the
//! synthetic GGUF fixtures of the locator tests. Thus the tests check every answer against the same
//! jobs run through a fresh pool.

use crate::expert_tier::cpu_pool::{CpuPool, ExpertJob, MappedRegion, PoolError};
use crate::expert_tier::locator::ExpertLocator;
use crate::expert_tier::locator::ExpertTensorNames;
use crate::expert_tier::locator::LocatorError;
use crate::expert_tier::locator::tests::{Lcg, expert_file, parse};
use crate::expert_tier::server::{
    ERR_ANSWER, ERR_BAD_REQUEST, ERR_DEAD, ERR_LOCATOR, ERR_MISSING, ERR_NON_FINITE, ERR_POOL,
    ERR_ROW, LayerServer, MAX_PICKS, RequestPort, ServeError, ServerRequest,
};
use crate::kernels::expert_cpu::ExpertShape;
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

/// The fixture shape: small enough that a whole token of experts runs in milliseconds.
const SHAPE: ExpertShape = ExpertShape {
    hidden: 256,
    inter: 256,
};
const LAYERS: usize = 3;
const EXPERTS: usize = 8;
/// Generous pool timeout, reached only in a broken run.
const LONG: Duration = Duration::from_secs(60);

/// One recorded answer: the sequence and the bits of the partial or the error code.
type Recorded = (u64, Result<Vec<u32>, u32>);

/// The scripted device side of the mailbox. `poll` pops the next published request whatever its
/// sequence is. The SERVER owns the staleness rule, so a stale or repeated pop reaches the SERVER.
/// `read_row` serves the scripted row after an optional delay (whose entry flag lets a test observe
/// the thread inside a request) or refuses it on demand. `answer` records every
/// `(seq, bits | code)` that it receives. The drop flag observes the server thread's death through
/// the port the thread owns.
struct MockInner {
    requests: Mutex<VecDeque<ServerRequest>>,
    answers: Mutex<Vec<Recorded>>,
    row: Vec<f32>,
    refuse_row: AtomicBool,
    refuse_answer: AtomicBool,
    panic_on_poll: AtomicBool,
    panic_on_row: AtomicBool,
    block_poll: AtomicBool,
    row_entered: AtomicBool,
    row_delay_ms: AtomicUsize,
    polls: AtomicUsize,
    dropped: AtomicBool,
}

impl MockInner {
    fn publish(&self, request: ServerRequest) {
        self.requests.lock().unwrap().push_back(request);
    }

    fn answers(&self) -> Vec<Recorded> {
        self.answers.lock().unwrap().clone()
    }
}

/// The port handle. The server thread owns the only other one, so its `Drop` marks the thread gone.
#[derive(Clone)]
struct MockPort(Arc<MockInner>);

impl MockPort {
    fn new(row: Vec<f32>) -> (MockPort, Arc<MockInner>) {
        let inner = Arc::new(MockInner {
            requests: Mutex::new(VecDeque::new()),
            answers: Mutex::new(Vec::new()),
            row,
            refuse_row: AtomicBool::new(false),
            refuse_answer: AtomicBool::new(false),
            panic_on_poll: AtomicBool::new(false),
            panic_on_row: AtomicBool::new(false),
            block_poll: AtomicBool::new(false),
            row_entered: AtomicBool::new(false),
            row_delay_ms: AtomicUsize::new(0),
            polls: AtomicUsize::new(0),
            dropped: AtomicBool::new(false),
        });
        (MockPort(Arc::clone(&inner)), inner)
    }
}

impl RequestPort for MockPort {
    fn hidden(&self) -> usize {
        self.0.row.len()
    }

    fn poll(&self, _after: u64) -> Option<ServerRequest> {
        self.0.polls.fetch_add(1, Ordering::Relaxed);
        assert!(
            !self.0.panic_on_poll.load(Ordering::Relaxed),
            "scripted panic in poll"
        );
        while self.0.block_poll.load(Ordering::Relaxed) {
            std::thread::sleep(Duration::from_millis(1));
        }
        self.0.requests.lock().unwrap().pop_front()
    }

    fn read_row(&self, out: &mut [f32]) -> bool {
        if self.0.refuse_row.load(Ordering::Relaxed) {
            return false;
        }
        assert!(
            !self.0.panic_on_row.swap(false, Ordering::Relaxed),
            "scripted panic in read_row"
        );
        self.0.row_entered.store(true, Ordering::Relaxed);
        let delay = self.0.row_delay_ms.load(Ordering::Relaxed);
        if delay > 0 {
            std::thread::sleep(Duration::from_millis(delay as u64));
        }
        if out.len() != self.0.row.len() {
            return false;
        }
        out.copy_from_slice(&self.0.row);
        true
    }

    fn answer(&self, seq: u64, result: Result<&[f32], u32>) -> bool {
        let recorded = match result {
            Ok(partial) => Ok(partial.iter().map(|value| value.to_bits()).collect()),
            Err(code) => Err(code),
        };
        self.0.answers.lock().unwrap().push((seq, recorded));
        !self.0.refuse_answer.load(Ordering::Relaxed)
    }
}

impl Drop for MockPort {
    fn drop(&mut self) {
        self.0.dropped.store(true, Ordering::Relaxed);
    }
}

/// A region that counts its `bytes()` calls and panics on the `panic_at`-th one (`panic_at == 0`
/// never panics). The pool calls `bytes()` once per job inside `start_layer` (validation, server
/// thread) and once inside the worker. Thus a chosen call number kills a worker thread (the
/// `WorkerLost` path). The count itself also proves whether the caller asked the pool to start
/// anything at all.
struct CountingRegion {
    bytes: Arc<Vec<u8>>,
    calls: Arc<AtomicUsize>,
    panic_at: u64,
}

impl MappedRegion for CountingRegion {
    fn bytes(&self) -> &[u8] {
        let call = self.calls.fetch_add(1, Ordering::Relaxed) as u64 + 1;
        if call == self.panic_at {
            panic!("region poisoned at bytes() call {call}");
        }
        self.bytes.as_slice()
    }
}

fn fixture(seed: u64) -> (Vec<u8>, Arc<dyn MappedRegion>, Vec<f32>) {
    let mut rng = Lcg(seed);
    let ((bytes, _), _) = expert_file(&mut rng, LAYERS, EXPERTS, SHAPE);
    let row: Vec<f32> = (0..SHAPE.hidden)
        .map(|_| rng.f32_between(-1.0, 1.0))
        .collect();
    let region: Arc<dyn MappedRegion> = Arc::new(bytes.clone());
    (bytes, region, row)
}

/// A locator over the fixture's bytes (tests build as many as they need).
fn locate(bytes: &[u8]) -> ExpertLocator {
    let header = parse(bytes);
    ExpertLocator::new(
        &header,
        &ExpertTensorNames::standard(),
        LAYERS,
        EXPERTS,
        SHAPE,
    )
    .unwrap()
}

/// One request: `count` picks, the rest of the header padded as the device pads it (ids -1, weights
/// 0.0). More than [`MAX_PICKS`] picks fill the array and keep the count, which is exactly the
/// `count > MAX_PICKS` refusal case.
fn request(seq: u64, layer: u32, ids: &[i32], weights: &[f32]) -> ServerRequest {
    let mut out = ServerRequest {
        seq,
        layer,
        count: ids.len() as u32,
        ids: [-1; MAX_PICKS],
        weights: [0.0; MAX_PICKS],
    };
    let picks = ids.len().min(MAX_PICKS);
    out.ids[..picks].copy_from_slice(&ids[..picks]);
    out.weights[..picks].copy_from_slice(&weights[..picks]);
    out
}

/// The reference answer: the same jobs, in the same pick order, through a fresh pool. The pool runs
/// on the calling thread's side. The answer comes as bits (the pool's contract is exact bits).
fn reference(
    locator: &ExpertLocator,
    region: &Arc<dyn MappedRegion>,
    layer: usize,
    ids: &[i32],
    weights: &[f32],
    row: &[f32],
) -> Vec<u32> {
    let jobs: Vec<ExpertJob> = ids
        .iter()
        .zip(weights)
        .map(|(&id, &weight)| {
            locator
                .job(Arc::clone(region), layer, id as usize, weight)
                .unwrap()
        })
        .collect();
    let pool = CpuPool::new(2, SHAPE).unwrap();
    let sum = pool.run_layer(jobs, row, LONG).unwrap().unwrap();
    sum.iter().map(|value| value.to_bits()).collect()
}

#[test]
fn server_answers_in_pick_order_with_the_pool_sum() {
    let (bytes, region, row) = fixture(0x5EED_C0C5_0000_0001);
    let pool = CpuPool::new(2, SHAPE).unwrap();
    let (port, inner) = MockPort::new(row.clone());
    let server = LayerServer::spawn(port, locate(&bytes), region.clone(), pool, LONG).unwrap();
    let (a, wa) = ([5i32, 1, 6], [0.5f32, 0.25, -0.125]);
    let want_a = reference(&locate(&bytes), &region, 1, &a, &wa, &row);
    server.arm();
    inner.publish(request(1, 1, &a, &wa));
    let token = server.collect(1);
    assert_eq!((token.served, token.first_error.is_none()), (1, true));
    assert_eq!(inner.answers(), vec![(1, Ok(want_a.clone()))]);
    // Token 2: the same experts in ANOTHER pick order answer the bits of THAT order —
    // a server summing in expert-id order would answer identically for both.
    let (b, wb) = ([1i32, 6, 5], [0.25f32, -0.125, 0.5]);
    let want_b = reference(&locate(&bytes), &region, 1, &b, &wb, &row);
    assert_ne!(want_a, want_b, "the two pick orders must differ in bits");
    server.arm();
    inner.publish(request(2, 1, &b, &wb));
    let token = server.collect(1);
    assert_eq!((token.served, token.first_error.is_none()), (1, true));
    assert_eq!(inner.answers(), vec![(1, Ok(want_a)), (2, Ok(want_b))]);
    server.shutdown().unwrap();
}

#[test]
fn server_turns_a_pool_timeout_into_an_error_answer_and_a_typed_error() {
    // A zero timeout always expires (the deadline is checked first), the same way the
    // host tests provoke PoolError::Timeout.
    let (bytes, region, row) = fixture(0x5EED_C0C5_0000_0002);
    let pool = CpuPool::new(2, SHAPE).unwrap();
    let (port, inner) = MockPort::new(row);
    let server = LayerServer::spawn(port, locate(&bytes), region, pool, Duration::ZERO).unwrap();
    server.arm();
    inner.publish(request(1, 2, &[3, 4], &[0.5, 0.5]));
    let token = server.collect(1);
    assert_eq!(token.served, 1);
    assert_eq!(inner.answers(), vec![(1, Err(ERR_POOL))]);
    assert!(matches!(
        token.first_error,
        Some(ServeError::Pool(PoolError::Timeout { .. }))
    ));
    server.shutdown().unwrap();
}

#[test]
fn server_ignores_a_stale_sequence_and_answers_each_request_once() {
    let (bytes, region, row) = fixture(0x5EED_C0C5_0000_0003);
    let pool = CpuPool::new(2, SHAPE).unwrap();
    let (port, inner) = MockPort::new(row.clone());
    let server = LayerServer::spawn(port, locate(&bytes), region.clone(), pool, LONG).unwrap();
    let want = reference(&locate(&bytes), &region, 0, &[2, 5], &[0.5, 0.25], &row);
    server.arm();
    for seq in [1u64, 1, 0, 2] {
        inner.publish(request(seq, 0, &[2, 5], &[0.5, 0.25]));
    }
    let token = server.collect(2);
    assert_eq!(token.served, 2);
    assert_eq!(inner.answers(), vec![(1, Ok(want.clone())), (2, Ok(want))]);
    assert!(token.first_error.is_none());
    assert!(token.busy > Duration::ZERO, "two served requests took time");
    assert!(inner.polls.load(Ordering::Relaxed) >= 4);
    server.shutdown().unwrap();
}

#[test]
fn a_refused_answer_is_recorded_as_an_answer_error_and_never_retried() {
    // The port refuses the answer (as the real one does for a bad length or a zero code): the request is consumed
    // (served counts it, `after` moves on), the first error is `Answer`, and the same sequence is not answered again.
    let (bytes, region, row) = fixture(0x5EED_C0C5_0000_0007);
    let pool = CpuPool::new(2, SHAPE).unwrap();
    let (port, inner) = MockPort::new(row);
    inner.refuse_answer.store(true, Ordering::Relaxed);
    let server = LayerServer::spawn(port, locate(&bytes), region, pool, LONG).unwrap();
    server.arm();
    inner.publish(request(1, 0, &[2], &[0.5]));
    let token = server.collect(1);
    assert_eq!(token.served, 1);
    assert_eq!(token.first_error, Some(ServeError::Answer));
    assert_eq!(inner.answers().len(), 1, "a refused answer is not retried");
    server.shutdown().unwrap();
}

#[test]
fn dropping_the_handle_stops_and_joins_the_thread() {
    let (bytes, region, row) = fixture(0x5EED_C0C5_0000_0008);
    let pool = CpuPool::new(1, SHAPE).unwrap();
    let (port, inner) = MockPort::new(row);
    let timeout = Duration::from_millis(200);
    let server = LayerServer::spawn(port, locate(&bytes), region, pool, timeout).unwrap();
    server.arm();
    drop(server);
    assert!(
        inner.dropped.load(Ordering::Acquire),
        "the thread was still running after the drop"
    );
}

/// Lets a port blocked in `poll` go after `after`. This safety net turns a missing bound (a join
/// that would wait for the stuck thread) into a failed assert instead of a hang.
fn release_poll_after(inner: &Arc<MockInner>, after: Duration) -> std::thread::JoinHandle<()> {
    let inner = Arc::clone(inner);
    std::thread::spawn(move || {
        std::thread::sleep(after);
        inner.block_poll.store(false, Ordering::Relaxed);
    })
}

#[test]
fn dropping_the_handle_waits_for_a_thread_that_is_slow_to_leave() {
    // poll holds the thread for 300 ms after the stop flag is set: the drop must wait that out (its bound is 61 s), so the
    // port is gone when it returns.
    let (bytes, region, row) = fixture(0x5EED_C0C5_0000_000F);
    let pool = CpuPool::new(1, SHAPE).unwrap();
    let (port, inner) = MockPort::new(row);
    inner.block_poll.store(true, Ordering::Relaxed);
    let server = LayerServer::spawn(port, locate(&bytes), region, pool, LONG).unwrap();
    server.arm();
    std::thread::sleep(Duration::from_millis(30));
    let release = release_poll_after(&inner, Duration::from_millis(300));
    drop(server);
    assert!(
        inner.dropped.load(Ordering::Acquire),
        "the drop returned while the thread was still inside poll"
    );
    release.join().unwrap();
}

#[test]
fn dropping_a_handle_whose_thread_is_stuck_returns_within_its_bound() {
    // poll never returns on its own: the drop gives up after timeout + 1 s (about 1.1 s here)
    // and leaves the thread detached. The safety release sits BEYOND the asserted bound, so
    // an unconditional join would wait it out and fail the wall bound; the block-poll flag
    // still being set at drop-return proves the thread was stuck when the drop gave up.
    let (bytes, region, row) = fixture(0x5EED_C0C5_0000_0010);
    let pool = CpuPool::new(1, SHAPE).unwrap();
    let (port, inner) = MockPort::new(row);
    inner.block_poll.store(true, Ordering::Relaxed);
    let timeout = Duration::from_millis(100);
    let server = LayerServer::spawn(port, locate(&bytes), region, pool, timeout).unwrap();
    server.arm();
    // The thread must be INSIDE poll before the drop starts: on a delayed
    // schedule it could otherwise see `stop` first, exit without ever
    // polling, and let even an unconditional join pass both assertions
    // (round-2 review finding).
    let entered = Instant::now() + Duration::from_secs(30);
    while inner.polls.load(Ordering::Relaxed) == 0 {
        assert!(
            Instant::now() < entered,
            "the server thread never entered poll"
        );
        std::thread::sleep(Duration::from_millis(5));
    }
    // 12 s > the 10 s bound: a give-up returns at ~1.1 s; an unconditional join returns
    // only when this fires and fails the bound. Not joined: the flag write lands on this
    // test's own mock whenever it fires.
    let _safety = release_poll_after(&inner, Duration::from_secs(12));
    let began = Instant::now();
    drop(server);
    let waited = began.elapsed();
    // The design point is timeout + 1 s (~1.1 s here); the upper bound is
    // wall-clock, so it carries load headroom (a loaded host stretched the
    // old 2.5 s bound in the boundary train) and still proves the drop
    // gives up instead of hanging on the stuck poll.
    assert!(
        waited >= timeout && waited < Duration::from_secs(10),
        "the drop waited {waited:?}, expected about 1.1 s"
    );
    assert!(
        inner.block_poll.load(Ordering::Relaxed),
        "the drop returned after the safety release fired: it waited out the \
         stuck poll instead of giving up"
    );
}

#[test]
fn a_dead_server_thread_is_seen_by_collect_at_once_and_stays_dead() {
    // A panic in a PORT call is outside the caught request body: the thread dies. collect must say Dead without waiting out its
    // bound (timeout 60 s here, so a wait would show), on this token and on every later one.
    let (bytes, region, row) = fixture(0x5EED_C0C5_0000_0009);
    let pool = CpuPool::new(1, SHAPE).unwrap();
    let (port, inner) = MockPort::new(row);
    let server = LayerServer::spawn(port, locate(&bytes), region, pool, LONG).unwrap();
    inner.panic_on_poll.store(true, Ordering::Relaxed);
    server.arm();
    let began = Instant::now();
    let first = server.collect(1);
    assert_eq!(first.first_error, Some(ServeError::Dead));
    assert!(
        began.elapsed() < Duration::from_secs(5),
        "collect waited {:?}",
        began.elapsed()
    );
    server.arm();
    let again = server.collect(1);
    assert_eq!(
        again.first_error,
        Some(ServeError::Dead),
        "a dead server keeps refusing"
    );
    assert!(
        began.elapsed() < Duration::from_secs(10),
        "the second collect waited too"
    );
    assert_eq!(server.shutdown(), Err(ServeError::Dead));
}

#[test]
fn a_panic_while_serving_is_caught_answered_dead_and_the_next_request_is_served() {
    // read_row panics once, inside the caught request body: that request is answered ERR_DEAD and recorded as Dead, the thread
    // lives on and serves the next request normally.
    let (bytes, region, row) = fixture(0x5EED_C0C5_0000_000A);
    let pool = CpuPool::new(2, SHAPE).unwrap();
    let (port, inner) = MockPort::new(row.clone());
    let server = LayerServer::spawn(port, locate(&bytes), region.clone(), pool, LONG).unwrap();
    let want = reference(&locate(&bytes), &region, 0, &[2], &[0.5], &row);
    inner.panic_on_row.store(true, Ordering::Relaxed);
    server.arm();
    inner.publish(request(1, 0, &[2], &[0.5]));
    inner.publish(request(2, 0, &[2], &[0.5]));
    let token = server.collect(2);
    assert_eq!(token.served, 2);
    assert_eq!(token.first_error, Some(ServeError::Dead));
    assert_eq!(inner.answers(), vec![(1, Err(ERR_DEAD)), (2, Ok(want))]);
    server.shutdown().unwrap();
}

#[test]
fn collect_disarms_the_thread() {
    let (bytes, region, row) = fixture(0x5EED_C0C5_0000_000B);
    let pool = CpuPool::new(1, SHAPE).unwrap();
    let (port, inner) = MockPort::new(row);
    let server = LayerServer::spawn(port, locate(&bytes), region, pool, LONG).unwrap();
    server.arm();
    assert_eq!(server.collect(0).served, 0);
    std::thread::sleep(Duration::from_millis(20));
    let polls = inner.polls.load(Ordering::Relaxed);
    inner.publish(request(1, 0, &[2], &[0.5]));
    std::thread::sleep(Duration::from_millis(150));
    assert_eq!(
        inner.polls.load(Ordering::Relaxed),
        polls,
        "a disarmed thread polled"
    );
    assert!(inner.answers().is_empty(), "a disarmed thread answered");
    server.arm();
    assert_eq!(server.collect(1).served, 1, "the next arm serves it");
    server.shutdown().unwrap();
}

#[test]
fn spawn_refuses_a_port_or_locator_that_does_not_fit_the_pool() {
    let (bytes, region, row) = fixture(0x5EED_C0C5_0000_000C);
    let narrow = ExpertShape {
        hidden: SHAPE.hidden / 2,
        inter: SHAPE.inter,
    };
    let pool = CpuPool::new(1, narrow).unwrap();
    let (port, _) = MockPort::new(row.clone());
    let refused = LayerServer::spawn(port, locate(&bytes), region.clone(), pool, LONG).err();
    assert!(
        matches!(refused, Some(ServeError::BadRequest(ref why)) if why.contains("hidden")),
        "{refused:?}"
    );
    // The port and the pool agree on the width, the locator was built for another shape.
    let other = ExpertShape {
        hidden: SHAPE.hidden,
        inter: SHAPE.inter / 2,
    };
    let pool = CpuPool::new(1, other).unwrap();
    let (port, _) = MockPort::new(row);
    let refused = LayerServer::spawn(port, locate(&bytes), region, pool, LONG).err();
    assert!(
        matches!(refused, Some(ServeError::BadRequest(ref why)) if why.contains("shape")),
        "{refused:?}"
    );
}

#[test]
fn arm_zeroes_the_busy_time_and_the_busy_time_accumulates_over_a_token() {
    // The port delays each row read by 30 ms, so a request is busy for at least 30 ms: two requests of one token add up to at
    // least 60 ms (a busy time that is overwritten per request would show one), and the next arm starts again from zero.
    let (bytes, region, row) = fixture(0x5EED_C0C5_0000_000D);
    let pool = CpuPool::new(2, SHAPE).unwrap();
    let (port, inner) = MockPort::new(row);
    inner.row_delay_ms.store(30, Ordering::Relaxed);
    let server = LayerServer::spawn(port, locate(&bytes), region, pool, LONG).unwrap();
    server.arm();
    inner.publish(request(1, 0, &[2], &[0.5]));
    inner.publish(request(2, 0, &[3], &[0.5]));
    let token = server.collect(2);
    assert!(
        token.busy >= Duration::from_millis(60),
        "busy {:?}",
        token.busy
    );
    server.arm();
    let empty = server.collect(0);
    assert_eq!(
        (empty.served, empty.busy),
        (0, Duration::ZERO),
        "arm zeroes the counters"
    );
    server.shutdown().unwrap();
}

#[test]
fn shutdown_gives_up_on_a_thread_stuck_in_a_port_call_within_its_bound() {
    // poll blocks (until a 3 s safety net lets it go), so the thread cannot see the stop flag: shutdown returns Dead after its
    // bound (timeout + 1 s) instead of waiting for it.
    let (bytes, region, row) = fixture(0x5EED_C0C5_0000_000E);
    let pool = CpuPool::new(1, SHAPE).unwrap();
    let (port, inner) = MockPort::new(row);
    inner.block_poll.store(true, Ordering::Relaxed);
    let timeout = Duration::from_millis(100);
    let server = LayerServer::spawn(port, locate(&bytes), region, pool, timeout).unwrap();
    server.arm();
    std::thread::sleep(Duration::from_millis(30));
    let release = release_poll_after(&inner, Duration::from_secs(3));
    let began = Instant::now();
    assert_eq!(server.shutdown(), Err(ServeError::Dead));
    let waited = began.elapsed();
    assert!(
        waited >= timeout && waited < Duration::from_millis(2500),
        "shutdown waited {waited:?}, expected about 1.1 s"
    );
    release.join().unwrap();
}

#[test]
fn a_worker_panic_answers_worker_lost_and_the_next_request_is_served() {
    // Request 1 (one pick) calls bytes() once in start_layer's validation and once in
    // the worker, so call 4 is request 2's WORKER call: the region panics inside the
    // worker thread (its panic is printed by the default hook — that noise is this
    // test's doing), the worker dies and the pool reports WorkerLost; request 3 is
    // served normally by the surviving worker.
    let (bytes, _, row) = fixture(0x5EED_C0C5_0000_0004);
    let calls = Arc::new(AtomicUsize::new(0));
    let region: Arc<dyn MappedRegion> = Arc::new(CountingRegion {
        bytes: Arc::new(bytes.clone()),
        calls: Arc::clone(&calls),
        panic_at: 4,
    });
    let pool = CpuPool::new(2, SHAPE).unwrap();
    let (port, inner) = MockPort::new(row.clone());
    let server = LayerServer::spawn(port, locate(&bytes), region, pool, LONG).unwrap();
    // Exclude spawn_shards' upfront shard-bounds check so call 4 is request 2's worker call.
    calls.store(0, Ordering::Relaxed);
    server.arm();
    for seq in 1..=3u64 {
        inner.publish(request(seq, 0, &[3], &[0.5]));
    }
    let token = server.collect(3);
    assert_eq!(token.served, 3);
    let plain: Arc<dyn MappedRegion> = Arc::new(bytes.clone());
    let want = reference(&locate(&bytes), &plain, 0, &[3], &[0.5], &row);
    let answers = inner.answers();
    assert_eq!(answers[0], (1, Ok(want.clone())));
    assert_eq!(answers[1], (2, Err(ERR_POOL)));
    assert_eq!(answers[2], (3, Ok(want)));
    assert!(matches!(
        token.first_error,
        Some(ServeError::Pool(PoolError::WorkerLost))
    ));
    server.shutdown().unwrap();
}

#[test]
fn server_shutdown_joins_within_the_timeout_while_busy() {
    // A one-thread pool keeps the request in `finish`, and the port's row delay - a
    // sleep, which CPU load does not stretch - is what holds it there: the shape is the
    // small one so the compute around the sleep is milliseconds even on a loaded host.
    // That is the load-independence contract of this test: entry is gated by a
    // generous 30 s (scheduling under load 20 has lagged seconds), and the server's 5 s
    // timeout is real for its purpose - only the mock's own 40 ms sleep and millisecond
    // compute stand inside it - so a busy host cannot turn shutdown into `Err(Dead)`.
    // Shutdown is called while the thread is inside the request and must join within
    // timeout + slack, leaving no thread behind (the port it owns is dropped).
    let mut rng = Lcg(0x5EED_C0C5_0000_0005);
    let ((bytes, _), _) = expert_file(&mut rng, 1, 8, SHAPE);
    let header = parse(&bytes);
    let locator = ExpertLocator::new(&header, &ExpertTensorNames::standard(), 1, 8, SHAPE).unwrap();
    let row: Vec<f32> = (0..SHAPE.hidden)
        .map(|_| rng.f32_between(-1.0, 1.0))
        .collect();
    let region: Arc<dyn MappedRegion> = Arc::new(bytes);
    let pool = CpuPool::new(1, SHAPE).unwrap();
    let (port, inner) = MockPort::new(row);
    inner.row_delay_ms.store(40, Ordering::Relaxed);
    // Five seconds: the only wait inside the request is the mock's 40 ms sleep plus
    // millisecond compute, so the timeout is generous on any host, busy or not.
    let timeout = Duration::from_secs(5);
    let server = LayerServer::spawn(port, locator, region, pool, timeout).unwrap();
    server.arm();
    inner.publish(request(1, 0, &[0, 1, 2, 3, 4, 5, 6, 7], &[0.125; 8]));
    let gate = Instant::now();
    while !inner.row_entered.load(Ordering::Relaxed) {
        assert!(
            gate.elapsed() < Duration::from_secs(30),
            "the server never entered the request"
        );
        std::thread::sleep(Duration::from_millis(1));
    }
    let started = Instant::now();
    server.shutdown().unwrap();
    let elapsed = started.elapsed();
    let bound = timeout + Duration::from_secs(1) + Duration::from_secs(2);
    assert!(
        elapsed <= bound,
        "shutdown took {elapsed:?}, bound {bound:?}"
    );
    assert!(
        inner.dropped.load(Ordering::Relaxed),
        "the thread dropped its port on the way out"
    );
}

#[test]
fn server_answers_a_non_finite_partial_with_an_error_code() {
    // HOW the non-finite partial is provoked: a NaN WEIGHT is refused by validation,
    // so the overflow comes from the router weight — f32::MAX times the fixture's
    // O(1)-magnitude expert outputs is Inf well before the sum ends (the reference is
    // asserted non-finite, so the fixture can never silently stop provoking it).
    let (bytes, region, row) = fixture(0x5EED_C0C5_0000_0006);
    let (ids, weights) = ([1i32, 4, 6], [f32::MAX, f32::MAX, f32::MAX]);
    let check = reference(&locate(&bytes), &region, 1, &ids, &weights, &row);
    assert!(
        check.iter().any(|bits| !f32::from_bits(*bits).is_finite()),
        "the fixture must overflow the sum"
    );
    let pool = CpuPool::new(2, SHAPE).unwrap();
    let (port, inner) = MockPort::new(row);
    let server = LayerServer::spawn(port, locate(&bytes), region, pool, LONG).unwrap();
    server.arm();
    inner.publish(request(1, 1, &ids, &weights));
    let token = server.collect(1);
    assert_eq!(token.served, 1);
    assert_eq!(inner.answers(), vec![(1, Err(ERR_NON_FINITE))]);
    assert_eq!(token.first_error, Some(ServeError::NonFinitePartial));
    server.shutdown().unwrap();
}

#[test]
fn server_refuses_a_bad_request_with_an_error_answer() {
    // Each refusal is its own token, so its own message is observable; the counting
    // region proves no refusal started a pool job; the final token (two refusals and
    // one good request) proves the FIRST error is kept, every refusal is still
    // answered, and the server keeps serving afterwards.
    let (bytes, _, row) = fixture(0x5EED_C0C5_0000_0007);
    let calls = Arc::new(AtomicUsize::new(0));
    let region: Arc<dyn MappedRegion> = Arc::new(CountingRegion {
        bytes: Arc::new(bytes.clone()),
        calls: Arc::clone(&calls),
        panic_at: 0,
    });
    let pool = CpuPool::new(2, SHAPE).unwrap();
    let (port, inner) = MockPort::new(row.clone());
    let server = LayerServer::spawn(port, locate(&bytes), region, pool, LONG).unwrap();
    // Exclude spawn_shards' upfront shard-bounds check; assert no refusal starts a job.
    calls.store(0, Ordering::Relaxed);
    let cases = [
        ("count 0", 1, Vec::new(), Vec::new(), false),
        (
            "count 13",
            1,
            vec![0, 1, 2, 3, 4, 5, 6, 7, 0, 1, 2, 3, 4],
            vec![0.5; 13],
            false,
        ),
        (
            "id past the layer",
            1,
            vec![EXPERTS as i32, 1],
            vec![0.5, 0.5],
            false,
        ),
        ("repeated id", 1, vec![2, 2], vec![0.5, 0.5], false),
        ("nan weight", 1, vec![2, 3], vec![0.5, f32::NAN], false),
        (
            "layer past the model",
            LAYERS as u32,
            vec![2],
            vec![0.5],
            false,
        ),
        ("refused row", 1, vec![2, 4], vec![0.5, 0.25], true),
    ];
    let mut messages: Vec<String> = Vec::new();
    for (index, (name, layer, ids, weights, refuse_row)) in cases.iter().enumerate() {
        inner.refuse_row.store(*refuse_row, Ordering::Relaxed);
        server.arm();
        inner.publish(request(index as u64 + 1, *layer, ids, weights));
        let token = server.collect(1);
        assert_eq!(token.served, 1, "{name}");
        let answers = inner.answers();
        let (seq, code) = answers.last().unwrap();
        assert_eq!(*seq, index as u64 + 1, "{name}");
        let want = if *refuse_row {
            ERR_ROW
        } else {
            ERR_BAD_REQUEST
        };
        assert_eq!(*code, Err(want), "{name}");
        if *refuse_row {
            assert_eq!(token.first_error, Some(ServeError::Row), "{name}");
        } else {
            match token.first_error {
                Some(ServeError::BadRequest(message)) => messages.push(message),
                other => panic!("{name}: expected BadRequest, got {other:?}"),
            }
        }
    }
    inner.refuse_row.store(false, Ordering::Relaxed);
    assert_eq!(calls.load(Ordering::Relaxed), 0, "no refusal started a job");
    // Every distinct check has its own message; the two count cases share theirs.
    let mut distinct = messages.clone();
    distinct.sort();
    distinct.dedup();
    assert_eq!(distinct.len(), 5, "{messages:?}");
    server.arm();
    inner.publish(request(8, 1, &[], &[]));
    inner.publish(request(9, 1, &[2, 2], &[0.5, 0.5]));
    inner.publish(request(10, 1, &[2, 4], &[0.5, 0.25]));
    let token = server.collect(3);
    assert_eq!(token.served, 3);
    let plain: Arc<dyn MappedRegion> = Arc::new(bytes.clone());
    let want = reference(&locate(&bytes), &plain, 1, &[2, 4], &[0.5, 0.25], &row);
    let answers = inner.answers();
    assert_eq!(answers[7], (8, Err(ERR_BAD_REQUEST)));
    assert_eq!(answers[8], (9, Err(ERR_BAD_REQUEST)));
    assert_eq!(answers[9], (10, Ok(want)));
    match token.first_error {
        Some(ServeError::BadRequest(ref message)) => {
            assert_eq!(message, &messages[0], "the FIRST error is kept")
        }
        other => panic!("expected the first BadRequest, got {other:?}"),
    }
    // Only the good request reached the pool: two jobs, validated and computed.
    assert_eq!(calls.load(Ordering::Relaxed), 4);
    server.shutdown().unwrap();
}

#[test]
fn an_unarmed_server_serves_nothing_and_collect_reports_the_shortfall() {
    // Generous: under host load a 50 ms pool wait reported `Pool(Timeout)` before the shortfall was
    // visible (#314). The shortfall wait below is this timeout plus the server's 1 s slack.
    let timeout = Duration::from_secs(2);
    let (bytes, region, row) = fixture(0x5EED_C0C5_0000_0008);
    let pool = CpuPool::new(2, SHAPE).unwrap();
    let (port, inner) = MockPort::new(row);
    let server = LayerServer::spawn(port, locate(&bytes), region, pool, timeout).unwrap();
    inner.publish(request(1, 1, &[2, 4], &[0.5, 0.25]));
    std::thread::sleep(Duration::from_millis(50));
    assert_eq!(inner.polls.load(Ordering::Relaxed), 0);
    assert!(inner.answers().is_empty());
    server.arm();
    let started = Instant::now();
    let token = server.collect(2);
    let elapsed = started.elapsed();
    assert_eq!(token.served, 1);
    assert_eq!(inner.answers().len(), 1);
    assert_eq!(
        token.first_error,
        Some(ServeError::Missing {
            expected: 2,
            served: 1
        })
    );
    let bound = timeout + Duration::from_secs(1) + Duration::from_millis(500);
    assert!(
        elapsed >= timeout && elapsed <= bound,
        "collect waited {elapsed:?}, bound {bound:?}"
    );
    server.shutdown().unwrap();
}

#[test]
fn spawn_shards_refuses_missing_shard_and_serves_split_layers() {
    use crate::weights::gguf_experts::test_support::{LIMITS, T, kv_u16, write};
    use crate::weights::{GgufType, GgufWeights};
    let dir = tempfile::tempdir().expect("tempdir");
    let path = |n: u16| dir.path().join(format!("srv-{n:05}-of-00003.gguf"));
    let split = |no: u16| {
        vec![
            kv_u16("split.no", no),
            kv_u16("split.count", 3),
            kv_u16("split.tensors.count", 6),
        ]
    };
    let q4k_block = |d_bits: u16, qs: u8| -> Vec<u8> {
        let mut b = vec![0u8; 144];
        b[..2].copy_from_slice(&d_bits.to_le_bytes());
        b[4..16].fill(0x11);
        b[16..144].fill(qs);
        b
    };
    let layer_t = |blk: usize, d_bits: u16, qs: u8| {
        let blk_bytes = q4k_block(d_bits, qs);
        let q4k_per = SHAPE.inter * (SHAPE.hidden / 256) * 144;
        let payload = blk_bytes.repeat(2 * q4k_per / 144);
        vec![
            T {
                name: format!("blk.{blk}.ffn_gate_exps.weight"),
                dims: vec![SHAPE.hidden as u64, SHAPE.inter as u64, 2],
                ty: GgufType::Q4K,
                payload: payload.clone(),
            },
            T {
                name: format!("blk.{blk}.ffn_up_exps.weight"),
                dims: vec![SHAPE.hidden as u64, SHAPE.inter as u64, 2],
                ty: GgufType::Q4K,
                payload: payload.clone(),
            },
            T {
                name: format!("blk.{blk}.ffn_down_exps.weight"),
                dims: vec![SHAPE.inter as u64, SHAPE.hidden as u64, 2],
                ty: GgufType::Q4K,
                payload,
            },
        ]
    };
    write(&path(1), &split(0), &[]);
    // Distinct valid finite Q4_K scales (f16 0.25 vs 0.5) prove both shards are read.
    write(&path(2), &split(1), &layer_t(0, 0x3400, 0x33));
    write(&path(3), &split(2), &layer_t(1, 0x3800, 0x55));
    let weights = GgufWeights::open_any_type(&path(1), LIMITS, None).expect("open split");
    let lens: Vec<u64> = [1, 2, 3]
        .into_iter()
        .map(|n| std::fs::metadata(path(n)).expect("stat").len())
        .collect();
    let locator = ExpertLocator::new_for_shards(
        weights.header(),
        &lens,
        &ExpertTensorNames::standard(),
        &[0, 1],
        2,
        SHAPE,
    )
    .expect("split locator");
    let regions: Vec<Arc<dyn MappedRegion>> = [1, 2, 3]
        .into_iter()
        .map(|n| -> Arc<dyn MappedRegion> { Arc::new(std::fs::read(path(n)).expect("read")) })
        .collect();
    let row = vec![1.0_f32; SHAPE.hidden];
    // Missing shard 2 is refused before spawning the worker thread.
    let (p_bad, _) = MockPort::new(row.clone());
    assert!(matches!(
        LayerServer::spawn_shards(
            p_bad,
            ExpertLocator::new_for_shards(
                weights.header(),
                &lens,
                &ExpertTensorNames::standard(),
                &[0, 1],
                2,
                SHAPE,
            )
            .expect("loc"),
            regions[..2].to_vec(),
            CpuPool::new(1, SHAPE).unwrap(),
            LONG,
        ),
        Err(ServeError::BadRequest(_))
    ));
    // Undersized shard 2 region fails fast with BadRequest before spawning.
    let (p_short, _) = MockPort::new(row.clone());
    assert!(matches!(
        LayerServer::spawn_shards(
            p_short,
            ExpertLocator::new_for_shards(
                weights.header(),
                &lens,
                &ExpertTensorNames::standard(),
                &[0, 1],
                2,
                SHAPE,
            )
            .expect("loc"),
            vec![
                Arc::clone(&regions[0]),
                Arc::clone(&regions[1]),
                Arc::new(Vec::<u8>::new()),
            ],
            CpuPool::new(1, SHAPE).unwrap(),
            LONG,
        ),
        Err(ServeError::BadRequest(_))
    ));
    let (port, inner) = MockPort::new(row);
    let server = LayerServer::spawn_shards(
        port,
        locator,
        regions,
        CpuPool::new(1, SHAPE).unwrap(),
        LONG,
    )
    .expect("spawn_shards");
    server.arm();
    inner.publish(request(1, 0, &[0], &[1.0]));
    inner.publish(request(2, 1, &[1], &[1.0]));
    let token = server.collect(2);
    assert_eq!(token.served, 2);
    assert_eq!(token.first_error, None);
    let answers = inner.answers();
    assert_eq!(answers.len(), 2);
    let a0 = answers[0].1.as_ref().expect("shard 1 answer");
    let a1 = answers[1].1.as_ref().expect("shard 2 answer");
    assert_ne!(
        a0, a1,
        "distinct shard payloads must yield distinct outputs"
    );
    server.shutdown().unwrap();
}

#[test]
fn server_serves_ten_picks_in_order() {
    let mut rng = Lcg(0x5EED_C0C5_0000_0010);
    let ((bytes, _), _) = expert_file(&mut rng, 1, 12, SHAPE);
    let header = parse(&bytes);
    let locator =
        ExpertLocator::new(&header, &ExpertTensorNames::standard(), 1, 12, SHAPE).unwrap();
    let row: Vec<f32> = (0..SHAPE.hidden)
        .map(|_| rng.f32_between(-1.0, 1.0))
        .collect();
    let region: Arc<dyn MappedRegion> = Arc::new(bytes);
    let ids = [11, 2, 9, 0, 7, 4, 10, 1, 8, 5];
    let weights = [0.2, 0.05, 0.12, 0.08, 0.1, 0.07, 0.15, 0.03, 0.11, 0.09];
    let want = reference(&locator, &region, 0, &ids, &weights, &row);
    let (port, inner) = MockPort::new(row);
    let server =
        LayerServer::spawn(port, locator, region, CpuPool::new(2, SHAPE).unwrap(), LONG).unwrap();
    server.arm();
    inner.publish(request(1, 0, &ids, &weights));
    let token = server.collect(1);
    assert_eq!(token.served, 1);
    assert_eq!(token.first_error, None);
    assert_eq!(inner.answers(), vec![(1, Ok(want))]);
    server.shutdown().unwrap();
}

#[test]
fn error_codes_are_nonzero_and_distinct() {
    let errors = [
        ServeError::BadRequest(String::from("x")),
        ServeError::Row,
        ServeError::Locator(LocatorError::Overflow),
        ServeError::Pool(PoolError::WorkerLost),
        ServeError::NonFinitePartial,
        ServeError::Answer,
        ServeError::Missing {
            expected: 2,
            served: 1,
        },
        ServeError::Dead,
    ];
    let mut codes: Vec<u32> = errors.iter().map(ServeError::code).collect();
    assert!(codes.iter().all(|code| *code != 0));
    codes.sort();
    codes.dedup();
    assert_eq!(codes.len(), errors.len());
    assert_eq!(errors[0].code(), ERR_BAD_REQUEST);
    assert_eq!(errors[1].code(), ERR_ROW);
    assert_eq!(errors[2].code(), ERR_LOCATOR);
    assert_eq!(errors[3].code(), ERR_POOL);
    assert_eq!(errors[4].code(), ERR_NON_FINITE);
    assert_eq!(errors[5].code(), ERR_ANSWER);
    assert_eq!(errors[6].code(), ERR_MISSING);
    assert_eq!(errors[7].code(), ERR_DEAD);
}

#[test]
fn server_names_no_cuda_type() {
    // A compile-level check by construction (like the host's): the needles are
    // assembled at run time, so their text cannot appear in the production half
    // except through this test, and any other mention of them fails here.
    let source = include_str!("../server.rs");
    let production = source.split("mod tests").next().unwrap_or_default();
    for needle in [format!("kernels::{}", "cuda"), format!("{}Context", "Cuda")] {
        assert!(
            !production.contains(&needle),
            "server.rs must not contain {needle}"
        );
    }
}
