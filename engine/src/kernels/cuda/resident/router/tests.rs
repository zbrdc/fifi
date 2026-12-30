//! Device tests (3090) of the router wrapper at seam 1. Tests the Rust wrapper against the C entry
//! against the kernels, checked against two host references written here. `ref_f64` is the rule in
//! f64 (logits, softmax, rank by logit then lower index, weights, gate). `route_f32` is the f32
//! rule of `route_experts` (libm `exp`, sequential sums) applied to the logits the device wrote.
//! The test does not call `family::route_experts`: `kernels::cuda` never depends on `family`.
//!
//! The bounds are the class R1: the margin `2^-10`, the weight and the gate `2^-17`. Rows whose
//! selected set differs from the f64 set inside the margin are counted and reported, they do not
//! fail (later stages handle real flips). The device `expf` and tree sum differ from libm by
//! rounding, so a rank swap between probabilities within 4 ulp is counted as near-equal.
//!
//! The device tests assume `--test-threads=1`, as the device suite is always run.

use crate::EngError;
use crate::kernels::cuda::context::{CudaContext, DeviceRange, DeviceStream};
use crate::kernels::cuda::resident::router::{
    ROUTER_STATUS_BIT, RouterCall, RouterOut, RouterShape, RouterSigmoidBias, RouterSigmoidCall,
    RouterWeights, router_logits_bytes,
};
use crate::kernels::cuda::testkit::{self, Rng};
use crate::kernels::cuda::{CapturePlan, DeviceBuffer};

/// The R1 margin, `2^-10` (final).
const R1_MARGIN: f64 = 1.0 / 1024.0;
/// The R1 bound on a weight, `2^-17` (final).
const R1_WEIGHT: f64 = 1.0 / 131_072.0;
/// The R1 bound on the shared gate, `2^-17` (final).
const R1_GATE: f64 = 1.0 / 131_072.0;
const POISON: u8 = 0x55;
const SLACK: usize = 64;

fn shape(hidden: usize, n_expert: usize, top_k: usize, m: usize) -> RouterShape {
    RouterShape {
        m,
        hidden,
        n_expert,
        top_k,
    }
}

struct HostRow {
    logits: Vec<f64>,
    /// Expert ids by logit descending, then lower index.
    order: Vec<usize>,
    probs: Vec<f64>,
    gate: Option<f64>,
}

fn dot64(a: &[f32], b: &[f32]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(x, y)| f64::from(*x) * f64::from(*y))
        .sum()
}

fn ref_f64(x: &[f32], w: &[f32], shared: Option<&[f32]>, n_expert: usize) -> HostRow {
    let hidden = x.len();
    let logits: Vec<f64> = (0..n_expert)
        .map(|e| dot64(x, &w[e * hidden..(e + 1) * hidden]))
        .collect();
    let mut order: Vec<usize> = (0..n_expert).collect();
    order.sort_by(|a, b| logits[*b].total_cmp(&logits[*a]).then(a.cmp(b)));
    let max = logits[order[0]];
    let exps: Vec<f64> = logits.iter().map(|l| (l - max).exp()).collect();
    let sum: f64 = exps.iter().sum();
    HostRow {
        probs: exps.iter().map(|e| e / sum).collect(),
        gate: shared.map(|s| 1.0 / (1.0 + (-dot64(x, s)).exp())),
        logits,
        order,
    }
}

/// The f32 rule of `route_experts`: ids in rank order, weights, and the f32 probabilities.
fn route_f32(logits: &[f32], top_k: usize) -> (Vec<usize>, Vec<f32>, Vec<f32>) {
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let exps: Vec<f32> = logits.iter().map(|l| (l - max).exp()).collect();
    let sum = exps.iter().fold(0.0f32, |acc, e| acc + e);
    let probs: Vec<f32> = exps.iter().map(|e| e / sum).collect();
    let mut order: Vec<usize> = (0..probs.len()).collect();
    order.sort_by(|a, b| probs[*b].total_cmp(&probs[*a]).then(a.cmp(b)));
    order.truncate(top_k);
    let kept = order.iter().fold(0.0f32, |acc, e| acc + probs[*e]);
    let weights = order.iter().map(|e| probs[*e] / kept).collect();
    (order, weights, probs)
}

fn ulp_apart(a: f32, b: f32) -> u32 {
    a.to_bits().abs_diff(b.to_bits())
}

type Part<'a> = (&'a DeviceBuffer, usize, usize);

/// The ranges of one call, each as buffer, offset and bytes. A test changes one field of a valid
/// base to reach one refusal.
#[derive(Clone, Copy)]
struct Parts<'a> {
    x: Part<'a>,
    w: Part<'a>,
    w_shared: Option<Part<'a>>,
    logits: Part<'a>,
    ids: Part<'a>,
    weights: Part<'a>,
    shared_gate: Option<Part<'a>>,
    status: Part<'a>,
}

struct Rig<'c> {
    ctx: &'c CudaContext,
    stream: &'c DeviceStream,
    shape: RouterShape,
    x: DeviceBuffer,
    w: DeviceBuffer,
    w_shared: Option<DeviceBuffer>,
    logits: DeviceBuffer,
    ids: DeviceBuffer,
    weights: DeviceBuffer,
    shared_gate: Option<DeviceBuffer>,
    status: DeviceBuffer,
}

fn bytes_of(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn padded(ctx: &CudaContext, mut bytes: Vec<u8>, fill: u8) -> DeviceBuffer {
    bytes.resize(bytes.len() + SLACK, fill);
    testkit::upload_bytes(ctx, &bytes)
}

fn ints(bytes: &[u8]) -> Vec<i32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|chunk| i32::from_le_bytes(*chunk))
        .collect()
}

impl<'c> Rig<'c> {
    fn new(
        ctx: &'c CudaContext,
        stream: &'c DeviceStream,
        shape: RouterShape,
        data: (&[f32], &[f32], Option<&[f32]>),
    ) -> Self {
        let picks = shape.m * shape.top_k * 4;
        let gated = data.2.is_some();
        Self {
            ctx,
            stream,
            shape,
            x: padded(ctx, bytes_of(data.0), 0xAB),
            w: padded(ctx, bytes_of(data.1), 0xAB),
            w_shared: data.2.map(|s| padded(ctx, bytes_of(s), 0xAB)),
            logits: padded(
                ctx,
                vec![POISON; router_logits_bytes(shape).expect("bytes")],
                POISON,
            ),
            ids: padded(ctx, vec![POISON; picks], POISON),
            weights: padded(ctx, vec![POISON; picks], POISON),
            shared_gate: gated.then(|| padded(ctx, vec![POISON; shape.m * 4], POISON)),
            status: padded(ctx, vec![0; 4], 0),
        }
    }

    fn parts(&self) -> Parts<'_> {
        let s = self.shape;
        let picks = s.m * s.top_k * 4;
        Parts {
            x: (&self.x, 0, s.m * s.hidden * 4),
            w: (&self.w, 0, s.n_expert * s.hidden * 4),
            w_shared: self.w_shared.as_ref().map(|b| (b, 0, s.hidden * 4)),
            logits: (&self.logits, 0, router_logits_bytes(s).expect("bytes")),
            ids: (&self.ids, 0, picks),
            weights: (&self.weights, 0, picks),
            shared_gate: self.shared_gate.as_ref().map(|b| (b, 0, s.m * 4)),
            status: (&self.status, 0, 4),
        }
    }

    fn call(&self) -> Result<(), EngError> {
        self.call_with(self.shape, self.stream, self.parts())
    }

    fn call_with(
        &self,
        shape: RouterShape,
        stream: &DeviceStream,
        p: Parts<'_>,
    ) -> Result<(), EngError> {
        let range = range_of;
        let call = RouterCall {
            shape,
            x: range(p.x)?,
            weights: RouterWeights {
                w: range(p.w)?,
                w_shared: p.w_shared.map(range).transpose()?,
            },
            logits: range(p.logits)?,
            out: RouterOut {
                ids: range(p.ids)?,
                weights: range(p.weights)?,
                shared_gate: p.shared_gate.map(range).transpose()?,
                status: range(p.status)?,
            },
        };
        self.ctx.router(stream, call)
    }

    fn read(&self, buffer: &DeviceBuffer, bytes: usize) -> Vec<u8> {
        self.stream.synchronize().expect("synchronize");
        testkit::read_bytes(self.ctx, buffer, bytes)
    }

    fn read_logits(&self) -> Vec<f32> {
        let bytes = router_logits_bytes(self.shape).expect("bytes");
        testkit::floats(&self.read(&self.logits, bytes))
    }

    fn read_ids(&self) -> Vec<i32> {
        ints(&self.read(&self.ids, self.shape.m * self.shape.top_k * 4))
    }

    fn read_weights(&self) -> Vec<f32> {
        testkit::floats(&self.read(&self.weights, self.shape.m * self.shape.top_k * 4))
    }

    fn read_gate(&self) -> Option<Vec<f32>> {
        let buffer = self.shared_gate.as_ref()?;
        Some(testkit::floats(&self.read(buffer, self.shape.m * 4)))
    }

    fn read_status(&self) -> i32 {
        ints(&self.read(&self.status, 4))[0]
    }

    /// Every byte the call writes or that a refusal must leave alone.
    fn snapshot(&self) -> Vec<Vec<u8>> {
        let s = self.shape;
        let picks = s.m * s.top_k * 4 + SLACK;
        let mut all = vec![
            self.read(&self.logits, router_logits_bytes(s).expect("bytes") + SLACK),
            self.read(&self.ids, picks),
            self.read(&self.weights, picks),
            self.read(&self.status, 4 + SLACK),
        ];
        if let Some(gate) = &self.shared_gate {
            all.push(self.read(gate, s.m * 4 + SLACK));
        }
        all
    }
}

fn range_of(part: Part<'_>) -> Result<DeviceRange<'_>, EngError> {
    part.0.range(part.1, part.2)
}

fn gaussian(rng: &mut Rng, len: usize, scale: f64) -> Vec<f32> {
    (0..len).map(|_| (rng.normal() * scale) as f32).collect()
}

// ---------------------------------------------------------------- T1

#[derive(Default)]
struct Stats {
    rows: usize,
    ids_f32: usize,
    weights_f32: usize,
    set_f64: usize,
    weight_by_id: usize,
    gate: usize,
    status_ok: usize,
    near_equal: usize,
    flips: usize,
    max_weight_f32: f64,
    max_weight_f64: f64,
    max_gate: f64,
}

struct RowCase<'a> {
    label: &'a str,
    top_k: usize,
    x: &'a [f32],
    w: &'a [f32],
    shared: Option<&'a [f32]>,
}

struct DeviceRow<'a> {
    logits: &'a [f32],
    ids: &'a [i32],
    weights: &'a [f32],
    gate: Option<f32>,
}

/// The ids and weights against the f32 rule on the device logits.
fn check_f32_rule(case: &RowCase<'_>, dev: &DeviceRow<'_>, stats: &mut Stats) {
    let (ids, weights, probs) = route_f32(dev.logits, case.top_k);
    let got: Vec<usize> = dev
        .ids
        .iter()
        .map(|i| usize::try_from(*i).expect("id"))
        .collect();
    if let Some(rank) = (0..case.top_k).find(|r| got[*r] != ids[*r]) {
        let (a, b) = (got[rank], ids[rank]);
        assert!(
            ulp_apart(probs[a], probs[b]) <= 4,
            "{}: rank {rank} holds expert {a}, the f32 rule says {b}",
            case.label
        );
        let (mut left, mut right) = (got[rank..].to_vec(), ids[rank..].to_vec());
        left.sort_unstable();
        right.sort_unstable();
        assert_eq!(left, right, "{}: the tail sets differ", case.label);
        stats.near_equal += 1;
    }
    stats.ids_f32 += 1;
    let worst = (0..case.top_k)
        .map(|r| f64::from((dev.weights[r] - weights[r]).abs()))
        .fold(0.0, f64::max);
    stats.max_weight_f32 = stats.max_weight_f32.max(worst);
    assert!(
        worst <= R1_WEIGHT,
        "{}: weight differs by {worst:e} from the f32 rule",
        case.label
    );
    stats.weights_f32 += 1;
}

/// The margin-set rule and the weight by id against f64.
fn check_f64_rule(case: &RowCase<'_>, dev: &DeviceRow<'_>, host: &HostRow, stats: &mut Stats) {
    let k = case.top_k;
    let boundary = host.logits[host.order[k - 1]];
    let chosen: Vec<usize> = dev
        .ids
        .iter()
        .map(|i| usize::try_from(*i).expect("id"))
        .collect();
    for e in 0..host.logits.len() {
        let present = chosen.contains(&e);
        assert!(
            present || host.logits[e] <= boundary + R1_MARGIN,
            "{}: expert {e} (logit {}) is missing, the k-th logit is {boundary}",
            case.label,
            host.logits[e]
        );
        assert!(
            !present || host.logits[e] >= boundary - R1_MARGIN,
            "{}: expert {e} (logit {}) is selected, the k-th logit is {boundary}",
            case.label,
            host.logits[e]
        );
    }
    stats.set_f64 += 1;
    let mut want = host.order[..k].to_vec();
    let mut have = chosen.clone();
    want.sort_unstable();
    have.sort_unstable();
    if want != have {
        stats.flips += 1;
        return;
    }
    let kept: f64 = host.order[..k].iter().map(|e| host.probs[*e]).sum();
    for (slot, id) in chosen.iter().enumerate() {
        let diff = (f64::from(dev.weights[slot]) - host.probs[*id] / kept).abs();
        stats.max_weight_f64 = stats.max_weight_f64.max(diff);
        assert!(
            diff <= R1_WEIGHT,
            "{}: weight of expert {id} differs by {diff:e} from f64",
            case.label
        );
    }
    stats.weight_by_id += 1;
}

fn check_row(case: &RowCase<'_>, dev: &DeviceRow<'_>, stats: &mut Stats) {
    stats.rows += 1;
    let host = ref_f64(case.x, case.w, case.shared, case.w.len() / case.x.len());
    check_f32_rule(case, dev, stats);
    check_f64_rule(case, dev, &host, stats);
    if let (Some(want), Some(got)) = (host.gate, dev.gate) {
        let diff = (f64::from(got) - want).abs();
        stats.max_gate = stats.max_gate.max(diff);
        assert!(diff <= R1_GATE, "{}: gate differs by {diff:e}", case.label);
        stats.gate += 1;
    }
}

fn run_shape(
    ctx: &CudaContext,
    stream: &DeviceStream,
    s: RouterShape,
    gated: bool,
    seed: u64,
) -> Stats {
    let mut rng = Rng::new(seed);
    let unit_w = gaussian(&mut rng, s.n_expert * s.hidden, 1.0);
    let unit_s = gaussian(&mut rng, s.hidden, 1.0);
    let mut stats = Stats::default();
    let sentinel = padded(ctx, vec![POISON; s.m * 4], POISON);
    for batch in 0..20 {
        let scale = 0.02 + 0.6 * f64::from(batch) / 19.0;
        let x = gaussian(&mut rng, s.m * s.hidden, 1.0);
        let w: Vec<f32> = unit_w
            .iter()
            .map(|v| (f64::from(*v) * scale) as f32)
            .collect();
        let shared: Vec<f32> = unit_s
            .iter()
            .map(|v| (f64::from(*v) * scale) as f32)
            .collect();
        let shared = gated.then_some(shared);
        let rig = Rig::new(ctx, stream, s, (&x, &w, shared.as_deref()));
        rig.call().expect("router call");
        let (logits, ids, weights) = (rig.read_logits(), rig.read_ids(), rig.read_weights());
        let gate = rig.read_gate();
        assert_eq!(rig.read_status(), 0, "{s:?} batch {batch}: status");
        stats.status_ok += 1;
        for row in 0..s.m {
            let label = format!(
                "{:?} batch {batch} row {row}",
                (s.hidden, s.n_expert, s.top_k, s.m)
            );
            let case = RowCase {
                label: &label,
                top_k: s.top_k,
                x: &x[row * s.hidden..(row + 1) * s.hidden],
                w: &w,
                shared: shared.as_deref(),
            };
            let dev = DeviceRow {
                logits: &logits[row * (s.n_expert + 1)..row * (s.n_expert + 1) + s.n_expert],
                ids: &ids[row * s.top_k..(row + 1) * s.top_k],
                weights: &weights[row * s.top_k..(row + 1) * s.top_k],
                gate: gate.as_ref().map(|g| g[row]),
            };
            check_row(&case, &dev, &mut stats);
        }
        if !gated {
            assert_eq!(
                testkit::read_bytes(ctx, &sentinel, s.m * 4),
                vec![POISON; s.m * 4],
                "the unused shared_gate buffer changed"
            );
        }
    }
    stats
}

#[test]
fn router_matches_the_host_references() {
    if !testkit::device_present("router_matches_the_host_references") {
        return;
    }
    let ctx = CudaContext::new().expect("context");
    let stream = ctx.stream().expect("stream");
    let gated_only = [
        shape(2048, 256, 8, 1),
        shape(2048, 256, 8, 4),
        shape(2048, 256, 8, 16),
        shape(2048, 256, 1, 2),
        shape(2048, 256, 32, 2),
        shape(128, 8, 8, 3),
        shape(2052, 100, 2, 5),
        // Flash-Next: 512 experts, top 10, decode and a tiled prefill chunk.
        shape(2560, 512, 10, 1),
        shape(2560, 512, 10, 4),
        shape(2560, 512, 10, 16),
    ];
    let both = [
        shape(2304, 64, 8, 3),
        shape(2048, 63, 8, 3),
        shape(128, 1, 1, 2),
        shape(2052, 7, 7, 3),
        shape(256, 31, 4, 2),
        shape(2048, 255, 8, 2),
        // The first count of 16 experts per lane, a partial last slot, and top 32 of 511.
        shape(2048, 257, 10, 3),
        shape(256, 300, 10, 2),
        shape(2560, 511, 32, 2),
    ];
    let mut cases: Vec<(RouterShape, bool)> = gated_only.iter().map(|s| (*s, true)).collect();
    for s in both {
        cases.push((s, false));
        cases.push((s, true));
    }
    let mut total = Stats::default();
    for (index, (s, gated)) in cases.into_iter().enumerate() {
        let stats = run_shape(&ctx, &stream, s, gated, 0x5eed_0001 + index as u64);
        println!(
            "T1 {:?} gate {gated}: rows {} ids_f32 {} weights_f32 {} set_f64 {} weight_by_id {} gate {} status {} near_equal {} flips {} max_w_f32 {:e} max_w_f64 {:e} max_gate {:e}",
            (s.hidden, s.n_expert, s.top_k, s.m),
            stats.rows,
            stats.ids_f32,
            stats.weights_f32,
            stats.set_f64,
            stats.weight_by_id,
            stats.gate,
            stats.status_ok,
            stats.near_equal,
            stats.flips,
            stats.max_weight_f32,
            stats.max_weight_f64,
            stats.max_gate
        );
        total.rows += stats.rows;
        total.flips += stats.flips;
        total.near_equal += stats.near_equal;
        total.max_weight_f32 = total.max_weight_f32.max(stats.max_weight_f32);
        total.max_weight_f64 = total.max_weight_f64.max(stats.max_weight_f64);
        total.max_gate = total.max_gate.max(stats.max_gate);
    }
    println!(
        "T1 total: rows {} margin flips {} ({:.3} percent) near_equal {} max_w_f32 {:e} max_w_f64 {:e} max_gate {:e}",
        total.rows,
        total.flips,
        100.0 * total.flips as f64 / total.rows as f64,
        total.near_equal,
        total.max_weight_f32,
        total.max_weight_f64,
        total.max_gate
    );
}

/// A rig whose logit `e` is exactly `values[e]`: `x` is ones and the router row `e` holds
/// `values[e]` in column 0 and zeros elsewhere, so every dot is exact.
fn exact_rig<'c>(
    ctx: &'c CudaContext,
    stream: &'c DeviceStream,
    values: &[f32],
    top_k: usize,
    gated: bool,
) -> Rig<'c> {
    let hidden = 2048;
    let s = shape(hidden, values.len(), top_k, 1);
    let x = vec![1.0f32; hidden];
    let mut w = vec![0.0f32; values.len() * hidden];
    for (e, v) in values.iter().enumerate() {
        w[e * hidden] = *v;
    }
    let shared = vec![0.0f32; hidden];
    Rig::new(ctx, stream, s, (&x, &w, gated.then_some(shared.as_slice())))
}

fn expect_rank(rig: &Rig<'_>, ids: &[i32], label: &str) {
    rig.call().expect("router call");
    assert_eq!(rig.read_ids(), ids, "{label}: ids");
    assert_eq!(rig.read_status(), 0, "{label}: status");
}

#[test]
fn router_breaks_ties_to_the_lower_index() {
    if !testkit::device_present("router_breaks_ties_to_the_lower_index") {
        return;
    }
    let ctx = CudaContext::new().expect("context");
    let stream = ctx.stream().expect("stream");
    let zero = exact_rig(&ctx, &stream, &[0.0; 256], 8, true);
    expect_rank(&zero, &[0, 1, 2, 3, 4, 5, 6, 7], "all zero");
    assert_eq!(zero.read_weights(), vec![0.125f32; 8], "all-zero weights");
    assert_eq!(
        zero.read_gate().expect("gate"),
        vec![0.5f32],
        "all-zero gate"
    );

    let mut tied = [0.0f32; 256];
    for e in [3, 5, 20, 37, 40] {
        tied[e] = 5.0;
    }
    expect_rank(
        &exact_rig(&ctx, &stream, &tied, 8, false),
        &[3, 5, 20, 37, 40, 0, 1, 2],
        "tie across lanes, k 8",
    );
    expect_rank(
        &exact_rig(&ctx, &stream, &tied, 3, false),
        &[3, 5, 20],
        "tie across lanes, k 3",
    );

    let mut rows = [0.0f32; 256];
    for e in [40, 41, 200, 201] {
        rows[e] = 7.0;
    }
    expect_rank(
        &exact_rig(&ctx, &stream, &rows, 8, false),
        &[40, 41, 200, 201, 0, 1, 2, 3],
        "four identical rows",
    );

    let mut under = [-200.0f32; 256];
    under[100] = 0.0;
    let rig = exact_rig(&ctx, &stream, &under, 8, false);
    expect_rank(&rig, &[100, 0, 1, 2, 3, 4, 5, 6], "underflow");
    assert_eq!(rig.read_weights()[0], 1.0, "underflow: weight of the first");
}

/// 512 experts (16 per lane): ties across lanes and across the two halves of a lane's slots go to
/// the lower index. Experts in the upper half are found. A non-finite logit in the upper half or in
/// the partial slot of 257 experts faults the row.
#[test]
fn router_ranks_and_flags_512_experts() {
    if !testkit::device_present("router_ranks_and_flags_512_experts") {
        return;
    }
    let ctx = CudaContext::new().expect("context");
    let stream = ctx.stream().expect("stream");
    let mut tied = [0.0f32; 512];
    for e in [511, 300, 40, 260, 3] {
        tied[e] = 5.0;
    }
    expect_rank(
        &exact_rig(&ctx, &stream, &tied, 10, true),
        &[3, 40, 260, 300, 511, 0, 1, 2, 4, 5],
        "512: tie across lanes and halves",
    );
    let mut upper = [0.0f32; 512];
    for (rank, e) in [480usize, 256, 511, 287].into_iter().enumerate() {
        upper[e] = 9.0 - rank as f32;
    }
    let rig = exact_rig(&ctx, &stream, &upper, 10, false);
    expect_rank(
        &rig,
        &[480, 256, 511, 287, 0, 1, 2, 3, 4, 5],
        "512: upper half",
    );
    let sum: f32 = rig.read_weights().iter().sum();
    assert!((sum - 1.0).abs() < 1e-5, "512: weights sum {sum}");
    for (n_expert, at) in [(512usize, 300usize), (512, 511), (257, 256)] {
        let mut values = vec![0.0f32; n_expert];
        values[at] = f32::NAN;
        let rig = exact_rig(&ctx, &stream, &values, 10, true);
        rig.call().expect("router call");
        assert_faulty_row(&rig, 0, &format!("{n_expert} experts: NaN at {at}"));
    }
    let mut partial = vec![0.0f32; 257];
    partial[256] = 2.0;
    expect_rank(
        &exact_rig(&ctx, &stream, &partial, 10, false),
        &[256, 0, 1, 2, 3, 4, 5, 6, 7, 8],
        "257: the expert of the partial slot",
    );
}

fn whole_range(buffer: &DeviceBuffer) -> Result<DeviceRange<'_>, EngError> {
    buffer.range(0, buffer.bytes())
}

/// The f32 sigmoid rule of the split select: `p = 1 / (1 + exp(-x))`, and the top `k` by `p` (the
/// lower index on a tie). The weights are `p_i` over the sequential sum of the selected `p` in
/// rank order.
fn sigmoid_route(logits: &[f32], top_k: usize) -> (Vec<i32>, Vec<f32>) {
    let p: Vec<f32> = logits.iter().map(|x| 1.0 / (1.0 + (-x).exp())).collect();
    let mut order: Vec<usize> = (0..p.len()).collect();
    order.sort_by(|&a, &b| p[b].total_cmp(&p[a]).then(a.cmp(&b)));
    let picks = &order[..top_k];
    let sum = picks.iter().fold(0.0f32, |s, &e| s + p[e]);
    let ids = picks.iter().map(|&e| e as i32).collect();
    (ids, picks.iter().map(|&e| p[e] / sum).collect())
}

/// One split sigmoid select on uploaded f32 logits `[m][n_expert]`: the ids, the weights and the
/// status word, read back after a synchronize.
fn select_on_device(
    ctx: &CudaContext,
    stream: &DeviceStream,
    shape: RouterShape,
    logits: &[f32],
    bias: Option<RouterSigmoidBias<'_>>,
) -> Result<(Vec<i32>, Vec<f32>, i32), EngError> {
    let (m, top_k) = (shape.m, shape.top_k);
    let input = testkit::upload_bytes(ctx, &bytes_of(logits));
    let ids = testkit::upload_bytes(ctx, &vec![POISON; m * top_k * 4]);
    let weights = testkit::upload_bytes(ctx, &vec![POISON; m * top_k * 4]);
    let status = testkit::upload_bytes(ctx, &[0u8; 4]);
    ctx.router_sigmoid_select_rows(
        stream,
        RouterSigmoidCall {
            shape,
            logits: whole_range(&input)?,
            ids: whole_range(&ids)?,
            weights: whole_range(&weights)?,
            status: whole_range(&status)?,
            bias,
        },
    )?;
    stream.synchronize()?;
    let picks = m * top_k * 4;
    Ok((
        ints(&testkit::read_bytes(ctx, &ids, picks)),
        testkit::floats(&testkit::read_bytes(ctx, &weights, picks)),
        ints(&testkit::read_bytes(ctx, &status, 4))[0],
    ))
}

/// The split sigmoid select (`router_sigmoid_select_rows`) above 256 experts, where a lane
/// holds 16. Tests three rows of distinct logits 1/64 apart at 300 and 512 experts against the
/// f32 rule. The ids are equal in rank order, and weights stay within the R1 bound. A NaN logit
/// at expert 299 or 511 in row 1 faults that row only.
#[test]
fn router_sigmoid_select_ranks_and_flags_above_256_experts() -> Result<(), EngError> {
    if !testkit::device_present("router_sigmoid_select_ranks_and_flags_above_256_experts") {
        return Ok(());
    }
    let ctx = CudaContext::new()?;
    let stream = ctx.stream()?;
    let (m, top_k) = (3, 10);
    for (n_expert, step) in [(300usize, 7usize), (512, 197)] {
        let mut logits: Vec<f32> = (0..m * n_expert)
            .map(|i| {
                let (t, e) = (i / n_expert, i % n_expert);
                ((e * step + t * 61) % n_expert) as f32 / 64.0 - 4.0
            })
            .collect();
        let shape = RouterShape {
            m,
            hidden: 4,
            n_expert,
            top_k,
        };
        let (ids, weights, status) = select_on_device(&ctx, &stream, shape, &logits, None)?;
        assert_eq!(status, 0, "{n_expert}: status");
        for t in 0..m {
            let (want_ids, want_w) =
                sigmoid_route(&logits[t * n_expert..(t + 1) * n_expert], top_k);
            let slots = t * top_k..(t + 1) * top_k;
            assert_eq!(ids[slots.clone()], want_ids, "{n_expert} row {t}: ids");
            for (d, h) in weights[slots].iter().zip(&want_w) {
                let err = (f64::from(*d) - f64::from(*h)).abs() / f64::from(*h);
                assert!(err <= R1_WEIGHT, "{n_expert} row {t}: weight {d} vs {h}");
            }
        }
        logits[n_expert + n_expert - 1] = f32::NAN;
        let (ids, weights, status) = select_on_device(&ctx, &stream, shape, &logits, None)?;
        assert_eq!(
            status & ROUTER_STATUS_BIT,
            ROUTER_STATUS_BIT,
            "{n_expert}: NaN status"
        );
        assert_eq!(
            ids[top_k..2 * top_k],
            vec![-1; top_k],
            "{n_expert}: NaN row ids"
        );
        assert_eq!(
            weights[top_k..2 * top_k],
            vec![0.0f32; top_k],
            "{n_expert}: NaN row weights"
        );
        assert!(
            ids[..top_k]
                .iter()
                .chain(&ids[2 * top_k..])
                .all(|&i| i >= 0),
            "{n_expert}: a healthy row was faulted"
        );
    }
    Ok(())
}

/// The two bias profiles of the split sigmoid select on one input. Both rank by `p + bias` (the
/// bias here reverses the score order) and weight the winners by their unbiased scores.
/// KernelRounded follows the f32 rule `p / sum` and faults a row whose selected scores are all
/// zero. HostRounded normalizes by `max(sum, floor)` under its scale: a row below the floor gets
/// `scale * p / floor`, and the all-zero row is no fault.
#[test]
fn router_sigmoid_select_ranks_by_bias_under_both_profiles() -> Result<(), EngError> {
    if !testkit::device_present("router_sigmoid_select_ranks_by_bias_under_both_profiles") {
        return Ok(());
    }
    fn close(label: &str, got: f32, want: f32) {
        let err = (f64::from(got) - f64::from(want)).abs() / f64::from(want);
        assert!(err <= R1_WEIGHT, "{label}: weight {got} vs {want}");
    }
    let ctx = CudaContext::new()?;
    let stream = ctx.stream()?;
    // Row 0: scores 1/8 apart. Row 1: every sigmoid underflows to zero. Row 2: below the floor.
    let (m, n_expert, top_k) = (3, 8, 3);
    let logits: Vec<f32> = (0..m * n_expert)
        .map(|i| match i / n_expert {
            0 => (i % n_expert) as f32 / 8.0 - 0.5,
            1 => -200.0,
            _ => -80.0,
        })
        .collect();
    let shape = RouterShape {
        m,
        hidden: 4,
        n_expert,
        top_k,
    };
    // Decreasing with the index, by more than a score step: the ranking is 0, 1, 2, ..
    let bias: Vec<f32> = (0..n_expert).map(|e| (7 - e) as f32 / 16.0).collect();
    let bias = testkit::upload_bytes(&ctx, &bytes_of(&bias));
    let bias = whole_range(&bias)?;
    let p = |x: f32| 1.0f32 / (1.0f32 + (-x).exp());
    let scores: Vec<f32> = (0..n_expert).map(|e| p(e as f32 / 8.0 - 0.5)).collect();
    let sum = scores[0] + scores[1] + scores[2];

    let (ids, weights, status) = select_on_device(
        &ctx,
        &stream,
        shape,
        &logits,
        Some(RouterSigmoidBias::KernelRounded(bias)),
    )?;
    assert_eq!(
        ids[..top_k],
        [0, 1, 2],
        "kernel-rounded: rank by score + bias"
    );
    for e in 0..top_k {
        close("kernel-rounded", weights[e], scores[e] / sum);
    }
    assert_eq!(
        status & ROUTER_STATUS_BIT,
        ROUTER_STATUS_BIT,
        "kernel-rounded: the zero row faults"
    );
    assert_eq!(
        ids[top_k..2 * top_k],
        vec![-1; top_k],
        "kernel-rounded: zero row ids"
    );
    assert_eq!(
        weights[top_k..2 * top_k],
        vec![0.0; top_k],
        "kernel-rounded: zero row weights"
    );
    assert_eq!(
        ids[2 * top_k..],
        [0, 1, 2],
        "kernel-rounded: the small row ranks by bias"
    );
    for w in &weights[2 * top_k..] {
        close("kernel-rounded", *w, 1.0 / 3.0);
    }

    let (floor, scale) = (1.0f32 / 16384.0, 2.0f32);
    let (ids, weights, status) = select_on_device(
        &ctx,
        &stream,
        shape,
        &logits,
        Some(RouterSigmoidBias::HostRounded {
            values: bias,
            floor,
            scale,
        }),
    )?;
    assert_eq!(status, 0, "host-rounded: no row faults");
    assert_eq!(
        ids[..top_k],
        [0, 1, 2],
        "host-rounded: rank by score + bias"
    );
    for e in 0..top_k {
        close("host-rounded", weights[e], scale * scores[e] / sum);
    }
    assert_eq!(
        ids[top_k..2 * top_k],
        [0, 1, 2],
        "host-rounded: the zero row ranks by bias"
    );
    assert_eq!(
        weights[top_k..2 * top_k],
        vec![0.0; top_k],
        "host-rounded: zero row weights"
    );
    for w in &weights[2 * top_k..] {
        close("host-rounded", *w, scale * p(-80.0) / floor);
    }
    Ok(())
}

/// Multi-warp fast biased sigmoid selectors cover 32 < n_expert <= 256 with MaxPer 1..=4 (33/8
/// Inkling-2, 40/4, 128/16, 160/16 MiniCPM5, 256/16, and 256/32). They match host top-k ranking
/// (including ties, logit=1.0f exp(-1) precision, and extreme -200.0 underflow) and weight
/// normalization under both KernelRounded and HostRounded (bit-exact for HostRounded).
#[test]
fn router_sigmoid_biased_fast_multiwarp_matches_host() -> Result<(), EngError> {
    if !testkit::device_present("router_sigmoid_biased_fast_multiwarp_matches_host") {
        return Ok(());
    }
    let ctx = CudaContext::new()?;
    let stream = ctx.stream()?;
    for (n_expert, top_k) in [
        (33usize, 8usize),
        (40, 4),
        (128, 16),
        (160, 16),
        (256, 16),
        (256, 32),
    ] {
        let m = 2;
        let mut logits = vec![0.0f32; m * n_expert];
        let mut bias = vec![0.0f32; n_expert];
        for e in 0..n_expert {
            bias[e] = (((e * 17 + 5) % n_expert) as f32 / n_expert as f32 - 0.5) * 0.25;
            // Deliberate equal ranks at e=10 and e=20 on row 0 to test lower-index tie break.
            logits[e] = ((e * 29 + 3) % n_expert) as f32 / 32.0 - 2.0;
            logits[n_expert + e] = -200.0;
        }
        logits[10] = 0.0;
        logits[20] = 0.0;
        logits[11] = 1.0; // Triggers exp(-1.0) rounding divergence under approximate expf (#376).
        bias[10] = 5.0;
        bias[20] = 5.0;
        bias[11] = 4.5;
        let bias_dev = testkit::upload_bytes(&ctx, &bytes_of(&bias));
        let bias_range = whole_range(&bias_dev)?;
        let shape = RouterShape {
            m,
            hidden: 4,
            n_expert,
            top_k,
        };
        let mut host_scores: Vec<(f32, usize, f32)> = (0..n_expert)
            .map(|e| {
                let p = 1.0f32 / (1.0f32 + (-logits[e]).exp());
                (p + bias[e], e, p)
            })
            .collect();
        host_scores.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        let want_ids: Vec<i32> = host_scores[..top_k].iter().map(|x| x.1 as i32).collect();
        let want_sum: f32 = host_scores[..top_k].iter().map(|x| x.2).sum();

        let (ids, weights, status) = select_on_device(
            &ctx,
            &stream,
            RouterShape { m: 1, ..shape },
            &logits[..n_expert],
            Some(RouterSigmoidBias::KernelRounded(bias_range)),
        )?;
        assert_eq!(status, 0, "n={n_expert}: kernel status");
        assert_eq!(ids, want_ids, "n={n_expert}: kernel ids");
        for (got, item) in weights.iter().zip(&host_scores[..top_k]) {
            let want = item.2 / want_sum;
            let err = (f64::from(*got) - f64::from(want)).abs() / f64::from(want);
            assert!(
                err <= R1_WEIGHT,
                "n={n_expert}: kernel weight {got} vs {want}"
            );
        }

        let (floor, scale) = (1.0f32 / 16384.0, 2.5f32);
        let bias_range = whole_range(&bias_dev)?;
        let (ids, weights, status) = select_on_device(
            &ctx,
            &stream,
            RouterShape { m, ..shape },
            &logits,
            Some(RouterSigmoidBias::HostRounded {
                values: bias_range,
                floor,
                scale,
            }),
        )?;
        assert_eq!(status, 0, "n={n_expert}: host status");
        assert_eq!(ids[..top_k], want_ids, "n={n_expert}: host row 0 ids");
        assert_eq!(
            ids[top_k..].len(),
            top_k,
            "n={n_expert}: host row 1 underflow id count"
        );
        for &w in &weights[top_k..] {
            assert_eq!(w, 0.0, "n={n_expert}: host underflow weight");
        }
        for (got, item) in weights[..top_k].iter().zip(&host_scores[..top_k]) {
            let want_exact = scale * (item.2 / want_sum.max(floor));
            assert_eq!(
                got.to_bits(),
                want_exact.to_bits(),
                "n={n_expert} top_k={top_k}: host exact weight bits {got} vs {want_exact}"
            );
        }
    }
    Ok(())
}

// ---------------------------------------------------------------- T3

fn assert_faulty_row(rig: &Rig<'_>, row: usize, label: &str) {
    let k = rig.shape.top_k;
    assert_eq!(
        rig.read_ids()[row * k..(row + 1) * k],
        vec![-1; k],
        "{label}: ids"
    );
    assert_eq!(
        rig.read_weights()[row * k..(row + 1) * k],
        vec![0.0f32; k],
        "{label}: weights"
    );
    assert_eq!(rig.read_gate().expect("gate")[row], 0.0, "{label}: gate");
    assert_eq!(
        rig.read_status() & ROUTER_STATUS_BIT,
        ROUTER_STATUS_BIT,
        "{label}: status bit"
    );
}

#[test]
fn router_flags_faulty_rows() {
    if !testkit::device_present("router_flags_faulty_rows") {
        return;
    }
    let ctx = CudaContext::new().expect("context");
    let stream = ctx.stream().expect("stream");
    let mut rng = Rng::new(0x7a17);
    let s = shape(2048, 256, 8, 4);
    let mut x = gaussian(&mut rng, s.m * s.hidden, 1.0);
    let w = gaussian(&mut rng, s.n_expert * s.hidden, 0.05);
    let shared = gaussian(&mut rng, s.hidden, 0.05);
    x[s.hidden + 17] = f32::NAN;
    let rig = Rig::new(&ctx, &stream, s, (&x, &w, Some(&shared)));
    rig.call().expect("router call");
    assert_faulty_row(&rig, 1, "NaN in row 1");
    let (ids, weights) = (rig.read_ids(), rig.read_weights());
    for row in [0, 2, 3] {
        let slots = row * 8..(row + 1) * 8;
        assert!(
            ids[slots.clone()].iter().all(|i| (0..256).contains(i)),
            "row {row} ids"
        );
        let sum: f32 = weights[slots].iter().sum();
        assert!((sum - 1.0).abs() < 1e-5, "row {row} weights sum {sum}");
    }

    let mut x = gaussian(&mut rng, s.hidden, 1.0);
    let mut big_w = vec![0.0f32; 256 * s.hidden];
    x[0] = 10.0;
    big_w[0] = 3.0e38;
    let one = shape(2048, 256, 8, 1);
    let rig = Rig::new(&ctx, &stream, one, (&x, &big_w, Some(&shared)));
    rig.call().expect("router call");
    assert_faulty_row(&rig, 0, "overflowing logit");

    let mut big_shared = vec![0.0f32; s.hidden];
    big_shared[0] = 3.0e38;
    let rig = Rig::new(
        &ctx,
        &stream,
        one,
        (&x, &w[..256 * s.hidden], Some(&big_shared)),
    );
    rig.call().expect("router call");
    assert_faulty_row(&rig, 0, "overflowing gate dot");

    for (name, bad) in [
        ("NaN", f32::NAN),
        ("+inf", f32::INFINITY),
        ("-inf", f32::NEG_INFINITY),
    ] {
        for lane in [10usize, 30, 33] {
            let mut values = [0.0f32; 256];
            values[lane] = bad;
            let rig = exact_rig(&ctx, &stream, &values, 8, true);
            rig.call().expect("router call");
            assert_faulty_row(&rig, 0, &format!("{name} logit at expert {lane}"));
        }
    }

    let mut near = [0.0f32; 256];
    for e in [7, 99, 200] {
        near[e] = 100.0;
    }
    let rig = exact_rig(&ctx, &stream, &near, 8, true);
    expect_rank(&rig, &[7, 99, 200, 0, 1, 2, 3, 4], "logits near 100");
    let sum: f32 = rig.read_weights().iter().sum();
    assert!(
        (sum - 1.0).abs() < 1e-5,
        "logits near 100: weights sum {sum}"
    );
}

#[test]
fn router_flags_faulty_rows_for_an_odd_expert_count_without_a_gate() {
    if !testkit::device_present("router_flags_faulty_rows_for_an_odd_expert_count_without_a_gate") {
        return;
    }
    let ctx = CudaContext::new().expect("context");
    let stream = ctx.stream().expect("stream");
    let mut values = [0.0f32; 63];
    values[10] = f32::NAN;
    let rig = exact_rig(&ctx, &stream, &values, 8, false);
    rig.call().expect("router call");
    assert_eq!(rig.read_ids(), vec![-1; 8], "NaN logit: ids");
    assert_eq!(rig.read_weights(), vec![0.0f32; 8], "NaN logit: weights");
    assert_eq!(rig.read_status(), ROUTER_STATUS_BIT, "NaN logit: status");

    let mut rng = Rng::new(0x0dd5);
    let s = shape(2048, 63, 8, 3);
    let mut x = gaussian(&mut rng, s.m * s.hidden, 1.0);
    let w = gaussian(&mut rng, s.n_expert * s.hidden, 0.05);
    x[s.hidden + 5] = f32::NAN;
    let rig = Rig::new(&ctx, &stream, s, (&x, &w, None));
    rig.call().expect("router call");
    let (ids, weights) = (rig.read_ids(), rig.read_weights());
    assert_eq!(ids[8..16], vec![-1; 8], "NaN row: ids");
    assert_eq!(weights[8..16], vec![0.0f32; 8], "NaN row: weights");
    assert_eq!(rig.read_status() & ROUTER_STATUS_BIT, ROUTER_STATUS_BIT);
    for row in [0, 2] {
        let slots = row * 8..(row + 1) * 8;
        assert!(
            ids[slots.clone()].iter().all(|i| (0..63).contains(i)),
            "row {row} ids"
        );
        let sum: f32 = weights[slots].iter().sum();
        assert!((sum - 1.0).abs() < 1e-5, "row {row} weights sum {sum}");
    }
}

// ---------------------------------------------------------------- T4

#[test]
fn router_is_deterministic() {
    if !testkit::device_present("router_is_deterministic") {
        return;
    }
    let ctx = CudaContext::new().expect("context");
    let stream = ctx.stream().expect("stream");
    for (s, gated) in [
        (shape(2048, 256, 8, 4), true),
        (shape(2048, 63, 8, 3), false),
    ] {
        let mut rng = Rng::new(0xde7e + s.n_expert as u64);
        let x = gaussian(&mut rng, s.m * s.hidden, 1.0);
        let w = gaussian(&mut rng, s.n_expert * s.hidden, 0.1);
        let shared = gaussian(&mut rng, s.hidden, 0.1);
        let mut rig = Rig::new(
            &ctx,
            &stream,
            s,
            (&x, &w, gated.then_some(shared.as_slice())),
        );
        rig.call().expect("first launch");
        let first = (
            rig.read_logits(),
            rig.read_ids(),
            rig.read_weights(),
            rig.read_gate(),
        );
        rig.logits = padded(
            &ctx,
            vec![0xFF; router_logits_bytes(s).expect("bytes")],
            0xFF,
        );
        rig.call().expect("second launch");
        let second = (
            rig.read_logits(),
            rig.read_ids(),
            rig.read_weights(),
            rig.read_gate(),
        );
        let bits = |v: &[f32]| v.iter().map(|f| f.to_bits()).collect::<Vec<_>>();
        let stride = s.n_expert + 1;
        for row in 0..s.m {
            let range = row * stride..row * stride + s.n_expert;
            assert_eq!(
                bits(&first.0[range.clone()]),
                bits(&second.0[range]),
                "{s:?}: logits differ"
            );
        }
        assert_eq!(first.1, second.1, "{s:?}: ids differ");
        assert_eq!(bits(&first.2), bits(&second.2), "{s:?}: weights differ");
        assert_eq!(
            first.3.as_deref().map(bits),
            second.3.as_deref().map(bits),
            "{s:?}: gate differs"
        );
    }
}

// ---------------------------------------------------------------- T8

/// Gaussian values, about one in 32 of them scaled up or down by 1000. Thus a sum loses
/// different bits in different orders, so a change of summation order shows in the logits.
fn wide(rng: &mut Rng, len: usize, scale: f64) -> Vec<f32> {
    (0..len)
        .map(|_| {
            let spread = match rng.next_u64() % 64 {
                0 => 1000.0,
                1 => 0.001,
                _ => 1.0,
            };
            (rng.normal() * scale * spread) as f32
        })
        .collect()
}

/// The documented order of every logit of the router: lane `l` of 32 keeps four running sums over
/// the float4 columns `l`, `l + 32`, ... in column order with fused multiply-adds, adds them as
/// `(x + y) + (z + w)`, and the lanes combine by an xor tree (16, 8, 4, 2, 1).
fn fixed_order_dot(x: &[f32], w: &[f32]) -> f32 {
    let columns = x.len() / 4;
    let mut lanes = [0.0f32; 32];
    for (lane, total) in lanes.iter_mut().enumerate() {
        let mut sums = [0.0f32; 4];
        for column in (lane..columns).step_by(32) {
            for (c, sum) in sums.iter_mut().enumerate() {
                *sum = w[column * 4 + c].mul_add(x[column * 4 + c], *sum);
            }
        }
        *total = (sums[0] + sums[1]) + (sums[2] + sums[3]);
    }
    let mut width = 16;
    while width > 0 {
        for lane in 0..width {
            lanes[lane] += lanes[lane + width];
        }
        width /= 2;
    }
    lanes[0]
}

/// The logits of rows `0..rows` of the rig from one call per row. A one-row call runs the decode
/// kernel (one warp per dot product), whatever the rig's own row count.
fn logits_by_single_rows(rig: &Rig<'_>, rows: usize) -> Vec<u8> {
    let s = rig.shape;
    let stride = (s.n_expert + 1) * 4;
    let reference = padded(rig.ctx, vec![POISON; rows * stride], POISON);
    let one = shape(s.hidden, s.n_expert, s.top_k, 1);
    for row in 0..rows {
        let parts = Parts {
            x: (&rig.x, row * s.hidden * 4, s.hidden * 4),
            logits: (&reference, row * stride, stride),
            ids: (&rig.ids, 0, s.top_k * 4),
            weights: (&rig.weights, 0, s.top_k * 4),
            shared_gate: rig.shared_gate.as_ref().map(|b| (b, 0, 4)),
            ..rig.parts()
        };
        rig.call_with(one, rig.stream, parts)
            .expect("single-row router call");
    }
    rig.read(&reference, rows * stride)
}

/// The logits of the first `m` rows of the rig from one call: the tiled kernel from 8 rows on.
/// First, the whole logits buffer is poisoned and must stay poison past the `m` call rows. Thus a
/// store for a token past `m` (the last tile of tokens is partial) is caught. A rig with more rows
/// than `m` therefore gives that check real room.
fn logits_by_one_call(rig: &Rig<'_>, m: usize) -> Vec<u8> {
    let s = rig.shape;
    let batch = shape(s.hidden, s.n_expert, s.top_k, m);
    let bytes = router_logits_bytes(batch).expect("bytes");
    let whole = router_logits_bytes(s).expect("bytes") + SLACK;
    rig.logits
        .write_at(rig.stream, 0, &vec![POISON; whole])
        .expect("poison the logits");
    let parts = Parts {
        x: (&rig.x, 0, m * s.hidden * 4),
        logits: (&rig.logits, 0, bytes),
        ids: (&rig.ids, 0, m * s.top_k * 4),
        weights: (&rig.weights, 0, m * s.top_k * 4),
        shared_gate: rig.shared_gate.as_ref().map(|b| (b, 0, m * 4)),
        ..rig.parts()
    };
    rig.call_with(batch, rig.stream, parts)
        .expect("batched router call");
    let mut image = rig.read(&rig.logits, whole);
    let past = image.split_off(bytes);
    assert_eq!(
        past.iter()
            .position(|byte| *byte != POISON)
            .map(|at| at + bytes),
        None,
        "{m} rows: the call wrote past its rows"
    );
    image
}

/// The largest row count of the sweep of the Qwen3.6 test: a chunk of the largest prefill tier.
const SWEEP_MAX: usize = 2048;

/// The row counts of a sweep up to `max`. Includes every count from 1 to 64. Then includes the
/// edges of the warp tile (8 tokens) and block tile (16 tokens) at larger sizes, and the prefill
/// chunk sizes.
fn swept_row_counts(max: usize) -> Vec<usize> {
    let mut counts: Vec<usize> = (1..=64).collect();
    for (tokens, tiles) in [(8, [10, 16, 32, 64, 128]), (16, [8, 16, 32, 64, 128])] {
        for tile in tiles {
            counts.extend([tokens * tile - 1, tokens * tile, tokens * tile + 1]);
        }
    }
    counts.extend([1000, 1500, 512, 1024, 2048]);
    counts.retain(|m| *m <= max);
    counts.sort_unstable();
    counts.dedup();
    counts
}

fn first_logit_difference(a: &[u8], b: &[u8], columns: usize) -> Option<(usize, usize)> {
    assert_eq!(a.len(), b.len(), "logit images of different sizes");
    let word = a.iter().zip(b).position(|(l, r)| l != r)? / 4;
    Some((word / columns, word % columns))
}

/// T8: the logits of a prefill chunk (the tiled kernel) are byte for byte those of single-row calls
/// (the decode kernel). This holds for the row counts of `swept_row_counts` up to 2048 at the
/// Qwen3.6 shape. Both runs equal the documented summation order computed on the host. Rows below
/// 8 take the decode kernel in both runs. Rows of 8 and more take the tiled kernel, with every tail
/// of its 4 by 8 tile. Byte equality holds here because hidden / 4 is 512. The one exception is the
/// sign of an exact zero. That case needs padded columns in the decode kernel (see `router.cu`).
/// This data has no product that underflows either.
#[test]
fn tiled_logits_equal_the_decode_kernel_bit_for_bit() {
    if !testkit::device_present("tiled_logits_equal_the_decode_kernel_bit_for_bit") {
        return;
    }
    let ctx = CudaContext::new().expect("context");
    let stream = ctx.stream().expect("stream");
    // 16 rows more than the largest call, so that the largest call has a tile of room past it.
    let s = shape(2048, 256, 8, SWEEP_MAX + 16);
    let mut rng = Rng::new(0x7011_ed08);
    let x = wide(&mut rng, s.m * s.hidden, 1.0);
    let w = wide(&mut rng, s.n_expert * s.hidden, 0.05);
    let shared = wide(&mut rng, s.hidden, 0.05);
    let rig = Rig::new(&ctx, &stream, s, (&x, &w, Some(shared.as_slice())));
    let columns = s.n_expert + 1;
    let by_rows = logits_by_single_rows(&rig, SWEEP_MAX);
    let device = testkit::floats(&by_rows);
    let mut order_differs = 0;
    for row in [0, 1, 7, 8, 63, 1024, 2047] {
        let xr = &x[row * s.hidden..(row + 1) * s.hidden];
        for e in 0..columns {
            let wr = if e < s.n_expert {
                &w[e * s.hidden..(e + 1) * s.hidden]
            } else {
                &shared[..]
            };
            let got = device[row * columns + e];
            let want = fixed_order_dot(xr, wr);
            assert_eq!(got.to_bits(), want.to_bits(), "row {row} column {e}");
            let plain = xr
                .iter()
                .zip(wr)
                .fold(0.0f32, |acc, (a, b)| a.mul_add(*b, acc));
            order_differs += usize::from(plain.to_bits() != got.to_bits());
        }
    }
    assert!(
        order_differs > 100,
        "the data does not separate summation orders"
    );
    for m in swept_row_counts(SWEEP_MAX) {
        let batch = logits_by_one_call(&rig, m);
        assert_eq!(
            first_logit_difference(&batch, &by_rows[..batch.len()], columns),
            None,
            "{m} rows: the batched logits differ from the single-row logits"
        );
    }
    assert_eq!(rig.read_status(), 0, "status");
}

/// T8 on shapes that are not the Qwen3.6 one, with and without the shared row. These shapes use a
/// hidden size that is not a multiple of 128. The last column step is partial. They also use expert
/// counts that leave a partial tile of rows of W. The rig holds 128 rows and no call takes more
/// than 100, so every call has room past its rows. The data has no product that underflows.
/// Thus the sign of an exact zero (see `router.cu`) cannot differ, so the byte comparison
/// is exact.
#[test]
fn tiled_logits_equal_the_decode_kernel_on_odd_shapes() {
    if !testkit::device_present("tiled_logits_equal_the_decode_kernel_on_odd_shapes") {
        return;
    }
    let ctx = CudaContext::new().expect("context");
    let stream = ctx.stream().expect("stream");
    let cases = [
        (4, 1, false),
        (36, 5, true),
        (132, 7, false),
        (252, 63, true),
        (2048, 255, false),
        (2052, 100, true),
        (4100, 64, true),
    ];
    for (index, (hidden, n_expert, gated)) in cases.into_iter().enumerate() {
        let s = shape(hidden, n_expert, n_expert.min(8), 128);
        let mut rng = Rng::new(0x7011_ed10 + index as u64);
        let x = wide(&mut rng, s.m * s.hidden, 1.0);
        let w = wide(&mut rng, s.n_expert * s.hidden, 0.05);
        let shared = wide(&mut rng, s.hidden, 0.05);
        let rig = Rig::new(
            &ctx,
            &stream,
            s,
            (&x, &w, gated.then_some(shared.as_slice())),
        );
        let by_rows = logits_by_single_rows(&rig, 100);
        for m in [8, 9, 15, 16, 17, 31, 33, 100] {
            let batch = logits_by_one_call(&rig, m);
            assert_eq!(
                first_logit_difference(&batch, &by_rows[..batch.len()], n_expert + 1),
                None,
                "{:?} gate {gated}, {m} rows: the batched logits differ",
                (hidden, n_expert)
            );
        }
        assert_eq!(rig.read_status(), 0, "{s:?}: status");
    }
}

// ---------------------------------------------------------------- T5

fn assert_refused(result: Result<(), EngError>, case: &str, needle: &str) {
    match result {
        Err(EngError::BadRequest(message)) => {
            assert!(
                message.contains(needle),
                "{case}: `{message}` lacks `{needle}`"
            );
        }
        other => panic!("{case}: expected BadRequest with `{needle}`, got {other:?}"),
    }
}

fn refuse_limits(rig: &Rig<'_>) {
    let base = rig.shape;
    let limits = "the CUDA router takes";
    let rows = [
        ("m 0", RouterShape { m: 0, ..base }),
        ("m 4097", RouterShape { m: 4097, ..base }),
        ("hidden 0", RouterShape { hidden: 0, ..base }),
        ("hidden 2", RouterShape { hidden: 2, ..base }),
        ("hidden 6", RouterShape { hidden: 6, ..base }),
        (
            "hidden 65540",
            RouterShape {
                hidden: 65540,
                ..base
            },
        ),
        (
            "n_expert 0",
            RouterShape {
                n_expert: 0,
                ..base
            },
        ),
        (
            "n_expert 513",
            RouterShape {
                n_expert: 513,
                ..base
            },
        ),
        ("top_k 0", RouterShape { top_k: 0, ..base }),
        ("top_k 33", RouterShape { top_k: 33, ..base }),
        (
            "top_k above n_expert",
            RouterShape {
                n_expert: 4,
                top_k: 5,
                ..base
            },
        ),
    ];
    for (case, bad) in rows {
        assert_refused(rig.call_with(bad, rig.stream, rig.parts()), case, limits);
    }
}

fn refuse_pairing(rig: &Rig<'_>) {
    let together = "together or neither";
    let spare = padded(rig.ctx, vec![0; 4 * rig.shape.m], 0);
    let mut parts = rig.parts();
    parts.shared_gate = None;
    assert_refused(
        rig.call_with(rig.shape, rig.stream, parts),
        "w_shared without shared_gate",
        together,
    );
    let mut parts = rig.parts();
    parts.w_shared = None;
    parts.shared_gate = Some((&spare, 0, 4 * rig.shape.m));
    assert_refused(
        rig.call_with(rig.shape, rig.stream, parts),
        "shared_gate without w_shared",
        together,
    );
}

fn short(part: Part<'_>, by: usize) -> Part<'_> {
    (part.0, part.1, part.2 - by)
}

fn shifted(part: Part<'_>, by: usize) -> Part<'_> {
    (part.0, part.1 + by, part.2)
}

fn refuse_sizes_and_alignment(rig: &Rig<'_>) {
    let s = rig.shape;
    let call = |parts: Parts<'_>| rig.call_with(s, rig.stream, parts);
    let base = rig.parts();
    let holds = |name: &str| format!("the CUDA {name} range holds");
    let starts = |name: &str| format!("the CUDA {name} range starts at offset");
    assert_refused(
        call(Parts {
            x: short(base.x, 4),
            ..base
        }),
        "x short",
        &holds("x"),
    );
    assert_refused(
        call(Parts {
            w: short(base.w, 4),
            ..base
        }),
        "w short",
        &holds("w"),
    );
    assert_refused(
        call(Parts {
            w_shared: base.w_shared.map(|p| short(p, 4)),
            ..base
        }),
        "w_shared short",
        &holds("w_shared"),
    );
    assert_refused(
        call(Parts {
            logits: short(base.logits, 4),
            ..base
        }),
        "logits short",
        &holds("logits"),
    );
    assert_refused(
        call(Parts {
            ids: short(base.ids, 4),
            ..base
        }),
        "ids short",
        &holds("ids"),
    );
    assert_refused(
        call(Parts {
            weights: short(base.weights, 4),
            ..base
        }),
        "weights short",
        &holds("weights"),
    );
    assert_refused(
        call(Parts {
            shared_gate: base.shared_gate.map(|p| short(p, 4)),
            ..base
        }),
        "shared_gate short",
        &holds("shared_gate"),
    );
    assert_refused(
        call(Parts {
            status: (base.status.0, 0, 2),
            ..base
        }),
        "status of 2 bytes",
        &holds("status"),
    );
    assert_refused(
        call(Parts {
            x: shifted(base.x, 4),
            ..base
        }),
        "x +4",
        &starts("x"),
    );
    assert_refused(
        call(Parts {
            w: shifted(base.w, 8),
            ..base
        }),
        "w +8",
        &starts("w"),
    );
    assert_refused(
        call(Parts {
            w_shared: base.w_shared.map(|p| shifted(p, 4)),
            ..base
        }),
        "w_shared +4",
        &starts("w_shared"),
    );
    assert_refused(
        call(Parts {
            shared_gate: base.shared_gate.map(|p| shifted(p, 2)),
            ..base
        }),
        "shared_gate +2",
        &starts("shared_gate"),
    );
    assert_refused(
        call(Parts {
            logits: shifted(base.logits, 2),
            ..base
        }),
        "logits +2",
        &starts("logits"),
    );
    assert_refused(
        call(Parts {
            ids: shifted(base.ids, 2),
            ..base
        }),
        "ids +2",
        &starts("ids"),
    );
    assert_refused(
        call(Parts {
            weights: shifted(base.weights, 2),
            ..base
        }),
        "weights +2",
        &starts("weights"),
    );
    assert_refused(
        call(Parts {
            status: shifted(base.status, 2),
            ..base
        }),
        "status +2",
        &starts("status"),
    );
}

/// Overlap rows beyond ids/weights: one pair of ranges moved into one buffer per row, the written
/// range named first in the refusal.
fn refuse_more_overlaps(rig: &Rig<'_>, ctx: &CudaContext) {
    let s = rig.shape;
    let picks = s.m * s.top_k * 4;
    let logits = router_logits_bytes(s).expect("bytes");
    let both = padded(ctx, vec![POISON; 20_000], POISON);
    let base = rig.parts();
    let rows = [
        (
            "ids over logits",
            Parts {
                logits: (&both, 0, logits),
                ids: (&both, logits - 4, picks),
                ..base
            },
            "the CUDA ids and logits ranges overlap",
        ),
        (
            "weights over status",
            Parts {
                weights: (&both, 0, picks),
                status: (&both, picks - 4, 4),
                ..base
            },
            "the CUDA weights and status ranges overlap",
        ),
        (
            "weights over shared_gate",
            Parts {
                weights: (&both, 0, picks),
                shared_gate: Some((&both, picks - 4, s.m * 4)),
                ..base
            },
            "the CUDA weights and shared_gate ranges overlap",
        ),
        (
            "ids over x",
            Parts {
                ids: (&both, 12, picks),
                x: (&both, 0, s.m * s.hidden * 4),
                ..base
            },
            "the CUDA ids and x ranges overlap",
        ),
    ];
    for (case, parts, needle) in rows {
        assert_refused(rig.call_with(s, rig.stream, parts), case, needle);
    }
}

#[test]
fn router_rejects_bad_calls_before_any_launch() {
    if !testkit::device_present("router_rejects_bad_calls_before_any_launch") {
        return;
    }
    let ctx = CudaContext::new().expect("context");
    let stream = ctx.stream().expect("stream");
    let other = CudaContext::new().expect("second context");
    let foreign_stream = other.stream().expect("stream of the other context");
    let mut rng = Rng::new(0xbad0);
    let s = shape(2048, 256, 8, 2);
    let x = gaussian(&mut rng, s.m * s.hidden, 1.0);
    let w = gaussian(&mut rng, s.n_expert * s.hidden, 0.05);
    let shared = gaussian(&mut rng, s.hidden, 0.05);
    let rig = Rig::new(&ctx, &stream, s, (&x, &w, Some(&shared)));
    let before = rig.snapshot();
    refuse_limits(&rig);
    refuse_pairing(&rig);
    refuse_sizes_and_alignment(&rig);

    let odd = shape(2048, 63, 8, 2);
    let odd_rig = Rig::new(&ctx, &stream, odd, (&x, &w[..63 * 2048], None));
    let odd_before = odd_rig.snapshot();
    refuse_limits(&odd_rig);

    let pair = padded(&ctx, vec![POISON; 2 * s.m * s.top_k * 4], POISON);
    let picks = s.m * s.top_k * 4;
    let base = rig.parts();
    let overlap = Parts {
        ids: (&pair, 0, picks),
        weights: (&pair, picks - 4, picks),
        ..base
    };
    assert_refused(
        rig.call_with(s, &stream, overlap),
        "ids and weights overlap",
        "the CUDA ids and weights ranges overlap",
    );
    refuse_more_overlaps(&rig, &ctx);
    assert_refused(
        rig.call_with(s, &foreign_stream, base),
        "a stream of another context",
        "belongs to another adapter",
    );
    let foreign_x = testkit::upload_f32(&other, &x);
    let foreign = Parts {
        x: (&foreign_x, 0, s.m * s.hidden * 4),
        ..base
    };
    assert_refused(
        rig.call_with(s, &stream, foreign),
        "a buffer of another context",
        "belongs to another adapter",
    );

    assert_eq!(rig.snapshot(), before, "a refused call changed an output");
    assert_eq!(
        odd_rig.snapshot(),
        odd_before,
        "a refused call changed an output"
    );

    // Accepted controls: `require_fit` is an at-least check, so a longer status passes.
    let wide = padded(&ctx, vec![0; 4], 0);
    let longer = Parts {
        status: (&wide, 0, 8),
        ..base
    };
    rig.call_with(s, &stream, longer)
        .expect("status of 8 bytes");
    let inner = Parts {
        status: (&wide, 4, 4),
        ..base
    };
    rig.call_with(s, &stream, inner)
        .expect("status at offset 4");
    stream.synchronize().expect("synchronize");
    rig.call()
        .expect("the backend is usable after the refusals");
    assert_eq!(rig.read_status(), 0, "clean status after the controls");
}

// ---------------------------------------------------------------- T7

#[test]
fn router_logits_bytes_pins_the_scratch_rule() {
    assert_eq!(
        router_logits_bytes(shape(2048, 256, 8, 1)).expect("bytes"),
        1_028
    );
    assert_eq!(
        router_logits_bytes(shape(2048, 256, 8, 16)).expect("bytes"),
        16_448
    );
    assert!(router_logits_bytes(shape(2048, 256, 8, usize::MAX)).is_err());
}

// ---------------------------------------------------------------- T6: graph capture

/// The capture plan of the capture tests: the rig owns every buffer, so no pin and no hold.
fn no_pins() -> CapturePlan<'static> {
    CapturePlan {
        pins: &[],
        holds: Vec::new(),
    }
}

/// Rewrites every byte the router call writes with the poison byte. Thus a replayed graph must
/// write every byte again. The slack of each buffer keeps its poison.
fn repoison(rig: &Rig<'_>) {
    let s = rig.shape;
    let picks = s.m * s.top_k * 4;
    let logits = router_logits_bytes(s).expect("bytes");
    let word = |bytes: usize| vec![POISON; bytes];
    rig.logits
        .write_at(rig.stream, 0, &word(logits))
        .expect("poison the logits");
    rig.ids
        .write_at(rig.stream, 0, &word(picks))
        .expect("poison the ids");
    rig.weights
        .write_at(rig.stream, 0, &word(picks))
        .expect("poison the weights");
    rig.status
        .write_at(rig.stream, 0, &word(4))
        .expect("poison the status");
    if let Some(gate) = &rig.shared_gate {
        gate.write_at(rig.stream, 0, &word(s.m * 4))
            .expect("poison the gate");
    }
}

/// T6: one `router` call captured and replayed twice equals the eager run byte for byte, on a
/// two-node graph (`router_logits_k` and `router_select_k`).
#[test]
fn router_inside_a_capture_equals_eager() {
    if !testkit::device_present("router_inside_a_capture_equals_eager") {
        return;
    }
    let ctx = CudaContext::new().expect("context");
    let stream = ctx.stream().expect("stream");
    let s = shape(2048, 256, 8, 1);
    let mut rng = Rng::new(0x5eed_1102);
    let x = gaussian(&mut rng, s.m * s.hidden, 1.0);
    let w = gaussian(&mut rng, s.n_expert * s.hidden, 0.05);
    let shared = gaussian(&mut rng, s.hidden, 0.05);
    let rig = Rig::new(&ctx, &stream, s, (&x, &w, Some(shared.as_slice())));
    // The eager reference also warms both kernels of this context. It runs under the same
    // poisoned outputs as every replay: the status word is an OR-flag the kernel writes only
    // on faulty rows (like `embed`'s bit 4), so a clean launch leaves it as it started and the
    // comparison must start both runs from the same image.
    repoison(&rig);
    rig.call().expect("the eager router call");
    let eager = rig.snapshot();
    let (graph, ()) = ctx
        .capture(&stream, no_pins(), || rig.call())
        .expect("capture of the router call");
    assert_eq!(graph.nodes(), 2, "the router graph holds two kernels");
    for replay in 0..2 {
        repoison(&rig);
        graph.launch(&stream).expect("replay");
        assert_eq!(
            rig.snapshot(),
            eager,
            "replay {replay} differs from the eager run"
        );
    }
}
