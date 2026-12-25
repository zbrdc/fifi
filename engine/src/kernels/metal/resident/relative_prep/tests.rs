//! Device tests (Mac) of the relative prep: the Rust wrapper against the bridge against the shader
//! of `native/relative_prep.metal`. The tests also compare the Rust wrapper with an f32 host twin
//! in the CUDA kernel's order.
//!
//! Every buffer carries sentinel bytes around the used bytes. The prep is a fixed chain of f32
//! multiplies and adds with no contraction, a square root and a division per head. Thus every
//! result must have the bits of the twin under the device's rule, subnormals included. The device
//! makes a subnormal operand and a subnormal result a zero of its sign, where the CUDA adapter
//! keeps them. The tests upload the status words as a sentinel, so a launch must write every one of
//! them. A value that is not finite sets its head's flag and nothing else. The position scale is
//! the CUDA `log_query_scale` rule: exactly 1 below the floor, and above it a logarithm in double
//! rounded once to f32. The tests check each refusal by its error text. A refusal changes nothing.
//! The suite runs with `--test-threads=1`, because tests of it hold adapter leases.

use super::{
    LogScale, PREP_MAX_HEADS, PREP_TAPS, PREP_WIDTH, PrepCall, PrepMath, PrepShape,
    position_scale as log_pos_scale,
};
use crate::EngError;
use crate::kernels::metal::testkit::{Padded, Rig, Rng, f32_bytes, floats};

/// A row of the kit's normal distribution.
fn normal_row(rng: &mut Rng, n: usize) -> Vec<f32> {
    (0..n).map(|_| rng.normal() as f32).collect()
}

/// A value as the device's arithmetic takes it and gives it: below the least normal, a zero of
/// its sign.
fn flush(value: f32) -> f32 {
    if value.is_subnormal() {
        0.0f32.copysign(value)
    } else {
        value
    }
}

/// One f32 multiply under the device's rule.
fn product(a: f32, b: f32) -> f32 {
    flush(flush(a) * flush(b))
}

/// One f32 add under the device's rule.
fn sum(a: f32, b: f32) -> f32 {
    flush(flush(a) + flush(b))
}

/// The bits of a row.
fn bits(row: &[f32]) -> Vec<u32> {
    row.iter().map(|value| value.to_bits()).collect()
}

/// The words of a status range.
fn words(bytes: &[u8]) -> Vec<u32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|word| u32::from_le_bytes(*word))
        .collect()
}

/// The norm of the key and value convolution, as the wrapper computes it.
fn norm() -> f32 {
    (PREP_TAPS as f32 + 1.0).sqrt().recip()
}

/// The position scale of the CUDA `log_query_scale`: 1 below the floor, else
/// `1 + alpha * ln((pos + 1) / floor)`, the logarithm in double and rounded once.
fn position_scale(pos: i32, floor: u32, alpha: f32) -> f32 {
    if floor == 0 || pos < floor as i32 {
        return 1.0;
    }
    let n = (i64::from(pos) + 1) as f32;
    let ratio = n / floor as f32;
    sum(1.0, product(alpha, f64::from(ratio).ln() as f32))
}

/// The constant rows of a call: the sink and gate logits, the two scales and the two taps.
struct Fixture {
    shape: PrepShape,
    sinks: Vec<f32>,
    gates: Vec<f32>,
    query_scale: Vec<f32>,
    relative_scale: Vec<f32>,
    key_taps: Vec<f32>,
    value_taps: Vec<f32>,
}

/// The rows one step feeds the prep: the projections of the token and the two histories as the
/// previous step left them.
struct Step {
    q: Vec<f32>,
    relative: Vec<f32>,
    raw_k: Vec<f32>,
    raw_v: Vec<f32>,
    key_history: Vec<f32>,
    value_history: Vec<f32>,
}

/// The rows a step leaves: the four prepared rows, the two histories and the status words.
#[derive(Debug)]
struct Left {
    q: Vec<f32>,
    relative: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    key_history: Vec<f32>,
    value_history: Vec<f32>,
    status: Vec<u32>,
}

impl Fixture {
    /// Normal sink, gate and tap rows. Scales between 0.75 and 1. Histories zero.
    fn new(rng: &mut Rng, shape: PrepShape) -> Self {
        let q = shape.queries * PREP_WIDTH;
        let rel = shape.queries * shape.dims;
        let kv = shape.kv * PREP_WIDTH;
        let scale = |rng: &mut Rng, n: usize| {
            (0..n)
                .map(|_| 0.75 + 0.25 * (rng.normal() as f32).abs().min(1.0))
                .collect::<Vec<f32>>()
        };
        Self {
            shape,
            sinks: normal_row(rng, shape.queries),
            gates: normal_row(rng, q),
            query_scale: scale(rng, q),
            relative_scale: scale(rng, rel),
            key_taps: normal_row(rng, kv * PREP_TAPS),
            value_taps: normal_row(rng, kv * PREP_TAPS),
        }
    }

    fn step(&self, rng: &mut Rng) -> Step {
        let kv = self.shape.kv * PREP_WIDTH;
        Step {
            q: normal_row(rng, self.shape.queries * PREP_WIDTH),
            relative: normal_row(rng, self.shape.queries * self.shape.dims),
            raw_k: normal_row(rng, kv),
            raw_v: normal_row(rng, kv),
            key_history: vec![0.0; kv * (PREP_TAPS - 1)],
            value_history: vec![0.0; kv * (PREP_TAPS - 1)],
        }
    }

    fn words(&self) -> usize {
        1 + 2 * (self.shape.queries + self.shape.kv)
    }
}

/// One head's scale in the CUDA order: the squares summed in channel order from zero, then the clip
/// `min(1, limit / (sqrt(sum) + 1e-6))` or the norm `1 / sqrt(sum / width + eps)`. The function
/// also returns whether the sum was finite, which the flag reads.
fn head_scale(xs: &[f32], limit: f32, eps: f32, rms: bool) -> (f32, bool) {
    let mut total = 0.0f32;
    for &value in xs {
        total = sum(total, product(value, value));
    }
    let scale = if rms {
        1.0 / (total / xs.len() as f32 + eps).sqrt()
    } else {
        1.0f32.min(limit / (total.sqrt() + 1.0e-6))
    };
    (scale, total.is_finite())
}

/// One key or value head's channels: the convolution, the history shift, the prepared value.
fn convolved(raw: &[f32], taps: &[f32], past: &mut [f32], out: &mut [f32], history: usize) {
    let kv_words = raw.len();
    for at in 0..kv_words {
        let t = &taps[at * PREP_TAPS..at * PREP_TAPS + PREP_TAPS];
        let mut acc = product(t[PREP_TAPS - 1], raw[at]);
        for lag in 1..=history {
            acc = sum(
                acc,
                product(t[PREP_TAPS - 1 - lag], past[(lag - 1) * kv_words + at]),
            );
        }
        for lag in (1..=history.min(PREP_TAPS - 2)).rev() {
            past[lag * kv_words + at] = past[(lag - 1) * kv_words + at];
        }
        past[at] = raw[at];
        out[at] = product(sum(acc, raw[at]), norm());
    }
}

/// The twin of one step: the rows the device leaves, in the CUDA kernel's order.
fn twin(f: &Fixture, s: &Step, history: usize, math: PrepMath, pos: Option<i32>) -> Left {
    let PrepShape { queries, kv, dims } = f.shape;
    let kv_words = kv * PREP_WIDTH;
    let PrepMath {
        qk_limit,
        rel_limit,
        eps,
        log,
    } = math;
    let mut left = Left {
        q: s.q.clone(),
        relative: s.relative.clone(),
        k: vec![0.0; kv_words],
        v: vec![0.0; kv_words],
        key_history: s.key_history.clone(),
        value_history: s.value_history.clone(),
        status: vec![0; f.words()],
    };
    let mut flags = vec![0u32; 2 * (queries + kv)];
    let tau_of = |block: usize| match (log, pos) {
        (Some(scale), Some(pos)) if block < 2 * queries => {
            position_scale(pos, scale.floor, scale.alpha)
        }
        _ => 1.0,
    };
    for (head, flag) in flags.iter_mut().enumerate().take(queries) {
        let at = head * PREP_WIDTH;
        let x: Vec<f32> = (0..PREP_WIDTH)
            .map(|d| product(s.q[at + d], f.query_scale[at + d]))
            .collect();
        let (scale, finite) = head_scale(&x, qk_limit, eps, false);
        let tau = tau_of(head);
        let mut valid = true;
        for (d, value) in x.iter().enumerate() {
            let mut result = product(*value, scale);
            if tau != 1.0 {
                result = product(result, tau);
            }
            left.q[at + d] = result;
            valid &= f.gates[at + d].is_finite() && (d != 0 || f.sinks[head].is_finite());
        }
        *flag = u32::from(
            !valid
                || !finite
                || x.iter().any(|v| !v.is_finite())
                || left.q[at..at + PREP_WIDTH].iter().any(|v| !v.is_finite()),
        );
    }
    for head in 0..queries {
        let at = head * dims;
        let x: Vec<f32> = (0..dims)
            .map(|d| product(s.relative[at + d], f.relative_scale[at + d]))
            .collect();
        let (scale, finite) = head_scale(&x, rel_limit, eps, false);
        let tau = tau_of(queries + head);
        for (d, value) in x.iter().enumerate() {
            let mut result = product(*value, scale);
            if tau != 1.0 {
                result = product(result, tau);
            }
            left.relative[at + d] = result;
        }
        flags[queries + head] = u32::from(
            !finite
                || x.iter().any(|v| !v.is_finite())
                || left.relative[at..at + dims].iter().any(|v| !v.is_finite()),
        );
    }
    convolved(
        &s.raw_k,
        &f.key_taps,
        &mut left.key_history,
        &mut left.k,
        history,
    );
    convolved(
        &s.raw_v,
        &f.value_taps,
        &mut left.value_history,
        &mut left.v,
        history,
    );
    for head in 0..kv {
        let at = head * PREP_WIDTH;
        let (scale, finite) = head_scale(&left.k[at..at + PREP_WIDTH], qk_limit, eps, false);
        for d in 0..PREP_WIDTH {
            left.k[at + d] = product(left.k[at + d], scale);
        }
        flags[2 * queries + head] =
            u32::from(!finite || left.k[at..at + PREP_WIDTH].iter().any(|v| !v.is_finite()));
    }
    for head in 0..kv {
        let at = head * PREP_WIDTH;
        let (scale, finite) = head_scale(&left.v[at..at + PREP_WIDTH], qk_limit, eps, true);
        for d in 0..PREP_WIDTH {
            left.v[at + d] = product(left.v[at + d], scale);
        }
        flags[2 * queries + kv + head] =
            u32::from(!finite || left.v[at..at + PREP_WIDTH].iter().any(|v| !v.is_finite()));
    }
    for (block, flag) in flags.into_iter().enumerate() {
        left.status[1 + block] = flag;
    }
    left
}

/// One step's rows on the device, uploaded with `extra` bytes off the four-byte grid and
/// sentinel status words.
struct Uploaded {
    q: Padded,
    relative: Padded,
    raw_k: Padded,
    raw_v: Padded,
    k: Padded,
    v: Padded,
    sinks: Padded,
    gates: Padded,
    query_scale: Padded,
    relative_scale: Padded,
    key_taps: Padded,
    value_taps: Padded,
    key_history: Padded,
    value_history: Padded,
    status: Padded,
}

impl Uploaded {
    fn zeros(rig: &Rig, words: usize, extra: usize) -> Padded {
        Padded::new(&rig.ctx, &f32_bytes(&vec![0.0; words]), extra)
    }

    fn new(rig: &Rig, f: &Fixture, s: &Step, extra: usize) -> Self {
        let kv = f.shape.kv * PREP_WIDTH;
        Self {
            q: Padded::new(&rig.ctx, &f32_bytes(&s.q), extra),
            relative: Padded::new(&rig.ctx, &f32_bytes(&s.relative), extra),
            raw_k: Padded::new(&rig.ctx, &f32_bytes(&s.raw_k), extra),
            raw_v: Padded::new(&rig.ctx, &f32_bytes(&s.raw_v), extra),
            k: Self::zeros(rig, kv, extra),
            v: Self::zeros(rig, kv, extra),
            sinks: Padded::new(&rig.ctx, &f32_bytes(&f.sinks), extra),
            gates: Padded::new(&rig.ctx, &f32_bytes(&f.gates), extra),
            query_scale: Padded::new(&rig.ctx, &f32_bytes(&f.query_scale), extra),
            relative_scale: Padded::new(&rig.ctx, &f32_bytes(&f.relative_scale), extra),
            key_taps: Padded::new(&rig.ctx, &f32_bytes(&f.key_taps), extra),
            value_taps: Padded::new(&rig.ctx, &f32_bytes(&f.value_taps), extra),
            key_history: Padded::new(&rig.ctx, &f32_bytes(&s.key_history), extra),
            value_history: Padded::new(&rig.ctx, &f32_bytes(&s.value_history), extra),
            status: Padded::new(&rig.ctx, &vec![0xffu8; 4 * f.words()], extra),
        }
    }

    fn call(
        &self,
        shape: PrepShape,
        history: usize,
        math: PrepMath,
        position: Option<i32>,
    ) -> PrepCall<'_> {
        PrepCall {
            q: self.q.all(),
            relative: self.relative.all(),
            raw_k: self.raw_k.all(),
            raw_v: self.raw_v.all(),
            k: self.k.all(),
            v: self.v.all(),
            sinks: self.sinks.all(),
            gates: self.gates.all(),
            query_scale: self.query_scale.all(),
            relative_scale: self.relative_scale.all(),
            key_taps: self.key_taps.all(),
            value_taps: self.value_taps.all(),
            key_history: self.key_history.all(),
            value_history: self.value_history.all(),
            status: self.status.all(),
            position,
            shape,
            history,
            math,
        }
    }

    fn read(&self) -> Left {
        Left {
            q: floats(&self.q.read("q")),
            relative: floats(&self.relative.read("relative")),
            k: floats(&self.k.read("k")),
            v: floats(&self.v.read("v")),
            key_history: floats(&self.key_history.read("key history")),
            value_history: floats(&self.value_history.read("value history")),
            status: words(&self.status.read("status")),
        }
    }
}

/// One step on the device.
fn run(rig: &Rig, f: &Fixture, s: &Step, history: usize, math: PrepMath, pos: Option<i32>) -> Left {
    let up = Uploaded::new(rig, f, s, 0);
    rig.ctx
        .relative_prep(up.call(f.shape, history, math, pos))
        .expect("a valid call");
    up.read()
}

/// The math of Inkling's visit: the clips at 4 and 1, the epsilon of the fold.
fn inkling_math() -> PrepMath {
    PrepMath {
        qk_limit: 4.0,
        rel_limit: 1.0,
        eps: 1.0e-6,
        log: None,
    }
}

/// Three shapes, the history each reads, the step count.
const CASES: [(PrepShape, usize); 5] = [
    (
        PrepShape {
            queries: 24,
            kv: 8,
            dims: 16,
        },
        3,
    ),
    (
        PrepShape {
            queries: 24,
            kv: 8,
            dims: 16,
        },
        0,
    ),
    (
        PrepShape {
            queries: 2,
            kv: 1,
            dims: 128,
        },
        2,
    ),
    (
        PrepShape {
            queries: 1,
            kv: 1,
            dims: 1,
        },
        1,
    ),
    (
        PrepShape {
            queries: 3,
            kv: 2,
            dims: 7,
        },
        3,
    ),
];

#[test]
fn the_prep_is_the_f32_order_across_a_sequence() {
    let rig = Rig::new();
    let mut rng = Rng::new(0xa11c_0000);
    for (shape, history) in CASES {
        let f = Fixture::new(&mut rng, shape);
        // The second case's limits leave the query heads unclipped and clip the relative
        // heads hard; the others are Inkling's.
        let math = match shape {
            PrepShape { kv: 1, .. } => PrepMath {
                qk_limit: 100.0,
                rel_limit: 1.0e-3,
                ..inkling_math()
            },
            _ => inkling_math(),
        };
        let mut s = f.step(&mut rng);
        for step in 0..4 {
            let want = twin(&f, &s, history, math, None);
            let got = run(&rig, &f, &s, history, math, None);
            assert_eq!(
                bits(&got.q),
                bits(&want.q),
                "{shape:?}, history {history}, step {step}: the query row"
            );
            assert_eq!(
                bits(&got.relative),
                bits(&want.relative),
                "{shape:?}, history {history}, step {step}: the relative row"
            );
            assert_eq!(
                bits(&got.k),
                bits(&want.k),
                "{shape:?}, history {history}, step {step}: the key row"
            );
            assert_eq!(
                bits(&got.v),
                bits(&want.v),
                "{shape:?}, history {history}, step {step}: the value row"
            );
            assert_eq!(
                bits(&got.key_history),
                bits(&want.key_history),
                "{shape:?}, history {history}, step {step}: the key history"
            );
            assert_eq!(
                bits(&got.value_history),
                bits(&want.value_history),
                "{shape:?}, history {history}, step {step}: the value history"
            );
            assert_eq!(
                got.status,
                vec![0; f.words()],
                "{shape:?}, history {history}, step {step}: the status words"
            );
            (s.q, s.relative, s.raw_k, s.raw_v) = {
                let next = f.step(&mut rng);
                (next.q, next.relative, next.raw_k, next.raw_v)
            };
            s.key_history = want.key_history;
            s.value_history = want.value_history;
        }
    }
}

#[test]
fn the_position_scale_multiplies_the_clipped_query_and_relative_rows() {
    let mut rng = Rng::new(0x10a5_ca1e);
    let shape = CASES[0].0;
    let f = Fixture::new(&mut rng, shape);
    let s = f.step(&mut rng);
    let plain = run(&Rig::new(), &f, &s, 3, inkling_math(), None);
    let scale = LogScale {
        floor: 100,
        alpha: 0.1,
    };
    let math = PrepMath {
        log: Some(scale),
        ..inkling_math()
    };
    for pos in [99i32, 100, 400, 100_000] {
        let want = twin(&f, &s, 3, math, Some(pos));
        let got = run(&Rig::new(), &f, &s, 3, math, Some(pos));
        assert_eq!(bits(&got.q), bits(&want.q), "pos {pos}: the query row");
        assert_eq!(
            bits(&got.relative),
            bits(&want.relative),
            "pos {pos}: the relative row"
        );
        assert_eq!(
            bits(&got.k),
            bits(&plain.k),
            "pos {pos}: the key row takes no scale"
        );
        assert_eq!(
            bits(&got.v),
            bits(&plain.v),
            "pos {pos}: the value row takes no scale"
        );
        assert_eq!(
            bits(&got.key_history),
            bits(&plain.key_history),
            "pos {pos}: the key history"
        );
        assert_eq!(
            bits(&got.value_history),
            bits(&plain.value_history),
            "pos {pos}: the value history"
        );
        assert_eq!(
            got.status,
            vec![0; f.words()],
            "pos {pos}: the status words"
        );
        if pos < 100 {
            assert_eq!(
                bits(&got.q),
                bits(&plain.q),
                "pos {pos}: below the floor the scale is exactly 1"
            );
            assert_eq!(
                bits(&got.relative),
                bits(&plain.relative),
                "pos {pos}: below the floor the scale is exactly 1"
            );
        } else {
            assert_ne!(
                bits(&got.q),
                bits(&plain.q),
                "pos {pos}: the scale is not 1"
            );
        }
    }
}

#[test]
fn a_value_that_is_not_finite_flags_its_head() {
    let mut rng = Rng::new(0xf1a6_0000);
    let shape = CASES[0].0;
    let mut f = Fixture::new(&mut rng, shape);
    let mut s = f.step(&mut rng);
    f.sinks[5] = f32::NAN;
    f.gates[2 * PREP_WIDTH + 7] = f32::NEG_INFINITY;
    s.raw_v[3 * PREP_WIDTH + 5] = f32::INFINITY;
    let want = twin(&f, &s, 3, inkling_math(), None);
    let got = run(&Rig::new(), &f, &s, 3, inkling_math(), None);
    assert_eq!(got.status, want.status, "the flags");
    assert_eq!(got.status[0], 0, "the shared word");
    assert_eq!(got.status[1 + 2], 1, "a gate of query head 2");
    assert_eq!(got.status[1 + 5], 1, "the sink of query head 5");
    assert_eq!(
        got.status[1 + 2 * shape.queries + shape.kv + 3],
        1,
        "a raw value of value head 3"
    );
    assert_eq!(got.status.iter().sum::<u32>(), 3, "no other head");
    assert_eq!(bits(&got.k), bits(&want.k), "the key row");
    assert_eq!(
        bits(&got.relative),
        bits(&want.relative),
        "the relative row"
    );
    assert_eq!(
        bits(&got.key_history),
        bits(&want.key_history),
        "the key history"
    );
    assert_eq!(
        bits(&got.value_history),
        bits(&want.value_history),
        "the value history"
    );
    // The flagged heads' rows hold NaNs; the other heads hold the twin's bits.
    for head in (0..shape.queries).filter(|head| *head != 2 && *head != 5) {
        let at = head * PREP_WIDTH;
        assert_eq!(
            bits(&got.q[at..at + PREP_WIDTH]),
            bits(&want.q[at..at + PREP_WIDTH]),
            "query head {head}"
        );
    }
    for head in (0..shape.kv).filter(|head| *head != 3) {
        let at = head * PREP_WIDTH;
        assert_eq!(
            bits(&got.v[at..at + PREP_WIDTH]),
            bits(&want.v[at..at + PREP_WIDTH]),
            "value head {head}"
        );
    }
    assert!(
        got.v[3 * PREP_WIDTH..4 * PREP_WIDTH]
            .iter()
            .all(|v| v.is_nan()),
        "value head 3"
    );
    assert!(
        got.q[2 * PREP_WIDTH..3 * PREP_WIDTH]
            .iter()
            .all(|v| v.is_finite()),
        "a gate leaves the row finite"
    );
}

#[test]
fn a_subnormal_value_is_a_zero_of_its_sign_to_the_arithmetic() {
    let mut rng = Rng::new(0x5ab0_0000);
    let shape = CASES[0].0;
    let mut f = Fixture::new(&mut rng, shape);
    let mut s = f.step(&mut rng);
    s.q[3] = 1.0e-42;
    s.q[4] = -2.0e-45;
    s.relative[5] = f32::from_bits(1);
    s.raw_k[7] = -5.0e-43;
    s.raw_v[PREP_WIDTH + 9] = 1.0e-40;
    f.query_scale[11] = 1.0e-42;
    f.key_taps[13] = -1.0e-44;
    let want = twin(&f, &s, 3, inkling_math(), None);
    let got = run(&Rig::new(), &f, &s, 3, inkling_math(), None);
    assert_eq!(bits(&got.q), bits(&want.q), "the query row");
    assert_eq!(
        bits(&got.relative),
        bits(&want.relative),
        "the relative row"
    );
    assert_eq!(bits(&got.k), bits(&want.k), "the key row");
    assert_eq!(bits(&got.v), bits(&want.v), "the value row");
    assert_eq!(got.status, vec![0; f.words()], "a subnormal is finite");
}

/// The call must be refused with `text` in its message.
fn refuses(ctx: &crate::kernels::metal::MetalContext, call: PrepCall<'_>, text: &str) {
    match ctx.relative_prep(call) {
        Err(EngError::BadRequest(message)) => {
            assert!(message.contains(text), "{text}: {message}")
        }
        Err(other) => panic!("another error: {other:?}"),
        Ok(()) => panic!("the call ran: {text}"),
    }
}

#[test]
fn bad_arguments_are_refused_before_any_launch() {
    let rig = Rig::new();
    let mut rng = Rng::new(0xbad0_0000);
    let shape = CASES[0].0;
    let f = Fixture::new(&mut rng, shape);
    let s = f.step(&mut rng);
    let up = Uploaded::new(&rig, &f, &s, 0);
    let scale = LogScale {
        floor: 100,
        alpha: 0.1,
    };
    let scaled = PrepMath {
        log: Some(scale),
        ..inkling_math()
    };
    let base = up.call(shape, 3, inkling_math(), None);
    let scaled_base = up.call(shape, 3, scaled, Some(100));
    let alien_rig = Rig::new();
    let alien = Padded::new(&alien_rig.ctx, &f32_bytes(&vec![0.0; shape.queries]), 0);
    let mut cases = Vec::new();
    let mut c = base;
    c.math = scaled;
    cases.push((c, "takes the row's position exactly when it scales by it"));
    let mut c = scaled_base;
    c.math = inkling_math();
    cases.push((c, "takes the row's position exactly when it scales by it"));
    let mut c = scaled_base;
    c.math.log = Some(LogScale {
        floor: 0,
        alpha: 0.1,
    });
    cases.push((c, "a floor of 1 to"));
    let mut c = scaled_base;
    c.math.log = Some(LogScale {
        floor: 100,
        alpha: -1.0,
    });
    cases.push((c, "a finite alpha of at least zero"));
    for (queries, kv, dims, history) in [
        (0, 8, 16, 3),
        (24, 129, 16, 3),
        (24, 8, 0, 3),
        (24, 8, 129, 3),
        (24, 8, 16, 4),
    ] {
        let mut c = base;
        c.shape = PrepShape { queries, kv, dims };
        c.history = history;
        cases.push((c, "the relative prep takes 1 to"));
    }
    for math in [
        PrepMath {
            qk_limit: 0.0,
            ..inkling_math()
        },
        PrepMath {
            rel_limit: f32::NAN,
            ..inkling_math()
        },
        PrepMath {
            eps: -1.0,
            ..inkling_math()
        },
    ] {
        let mut c = base;
        c.math = math;
        cases.push((c, "finite limits and an epsilon above zero"));
    }
    let mut c = base;
    c.status = up.status.range(0, 4 * (f.words() - 1));
    cases.push((c, "bytes of status words"));
    let mut c = base;
    c.query_scale = up.query_scale.range(2, 4 * shape.queries * PREP_WIDTH - 4);
    cases.push((c, "bytes of query scale at a multiple of 4"));
    let mut c = base;
    c.sinks = alien.all();
    cases.push((c, "of another adapter"));
    let mut c = base;
    c.k = c.v;
    cases.push((c, "overlap: key row and value row"));
    let mut c = base;
    c.raw_k = c.k;
    cases.push((c, "overlap: raw key row and key row"));
    for (call, text) in &cases {
        refuses(&rig.ctx, *call, text);
    }
    // Nothing changed: every row reads back as uploaded.
    let left = up.read();
    assert_eq!(bits(&left.q), bits(&s.q), "the query row");
    assert_eq!(bits(&left.relative), bits(&s.relative), "the relative row");
    assert_eq!(
        bits(&left.k),
        bits(&vec![0.0; shape.kv * PREP_WIDTH]),
        "the key row"
    );
    assert_eq!(
        bits(&left.v),
        bits(&vec![0.0; shape.kv * PREP_WIDTH]),
        "the value row"
    );
    assert_eq!(
        bits(&left.key_history),
        bits(&s.key_history),
        "the key history"
    );
    assert_eq!(
        bits(&left.value_history),
        bits(&s.value_history),
        "the value history"
    );
    assert_eq!(left.status, vec![u32::MAX; f.words()], "the status words");
}

#[test]
fn relative_prep_dynamic_matches_cpu_reference() {
    let rig = Rig::new();
    let shape = PrepShape {
        queries: 2,
        kv: 2,
        dims: 16,
    };
    let mut rng = Rng::new(0xd1a0_0001);
    let f = Fixture::new(&mut rng, shape);
    let math = PrepMath {
        qk_limit: 4.0,
        rel_limit: 1.0,
        eps: 1e-6,
        log: Some(LogScale {
            floor: 4,
            alpha: 0.2,
        }),
    };
    let s = f.step(&mut rng);
    let kv_words = shape.kv * PREP_WIDTH;
    let dyn_k_v: Vec<f32> = (0..shape.kv * PREP_TAPS)
        .map(|i| ((i as f32) * 0.17).sin() * 0.25)
        .collect();
    let dyn_v_v: Vec<f32> = (0..shape.kv * PREP_TAPS)
        .map(|i| ((i as f32) * 0.23).cos() * 0.25)
        .collect();
    let up = Uploaded::new(&rig, &f, &s, 0);
    let dyn_k_bytes: Vec<u8> = dyn_k_v.iter().flat_map(|v| v.to_le_bytes()).collect();
    let dyn_v_bytes: Vec<u8> = dyn_v_v.iter().flat_map(|v| v.to_le_bytes()).collect();
    let dyn_k_buf = Padded::new(&rig.ctx, &dyn_k_bytes, 4);
    let dyn_v_buf = Padded::new(&rig.ctx, &dyn_v_bytes, 4);
    let history = 2usize;
    let pos = 10i32;

    let mut frame = rig.ctx.frame();
    frame
        .relative_prep_dynamic(
            up.call(shape, history, math, Some(pos)),
            dyn_k_buf.all(),
            dyn_v_buf.all(),
        )
        .expect("relative_prep_dynamic");
    frame.drain().expect("drain");
    let got = up.read();
    assert!(got.status.iter().all(|&w| w == 0), "non-zero prep status");

    // Reference dynamic K/V conv + clip/rmsnorm.
    let norm = ((2 * PREP_TAPS + 1) as f32).sqrt().recip();
    let mut want_k = vec![0.0f32; kv_words];
    let mut want_v = vec![0.0f32; kv_words];
    for h in 0..shape.kv {
        for d in 0..PREP_WIDTH {
            let at = h * PREP_WIDTH + d;
            let mut ck = (f.key_taps[at] + dyn_k_v[h * PREP_TAPS]) * s.raw_k[at];
            let mut cv = (f.value_taps[at] + dyn_v_v[h * PREP_TAPS]) * s.raw_v[at];
            for lag in 1..=history {
                ck += (f.key_taps[lag * kv_words + at] + dyn_k_v[h * PREP_TAPS + lag])
                    * s.key_history[(lag - 1) * kv_words + at];
                cv += (f.value_taps[lag * kv_words + at] + dyn_v_v[h * PREP_TAPS + lag])
                    * s.value_history[(lag - 1) * kv_words + at];
            }
            want_k[at] = (ck + s.raw_k[at]) * norm;
            want_v[at] = (cv + s.raw_v[at]) * norm;
        }
        let k_slice = &mut want_k[h * PREP_WIDTH..(h + 1) * PREP_WIDTH];
        let k_ss: f32 = k_slice.iter().map(|v| v * v).sum();
        let k_sc = (math.qk_limit / (k_ss.sqrt() + 1e-6)).min(1.0);
        for v in k_slice.iter_mut() {
            *v *= k_sc;
        }
        let v_slice = &mut want_v[h * PREP_WIDTH..(h + 1) * PREP_WIDTH];
        let v_ss: f32 = v_slice.iter().map(|v| v * v).sum();
        let v_sc = (v_ss / PREP_WIDTH as f32 + math.eps).sqrt().recip();
        for v in v_slice.iter_mut() {
            *v *= v_sc;
        }
    }
    for (i, (&g, &w)) in got.k.iter().zip(&want_k).enumerate() {
        assert!((g - w).abs() < 1e-5, "dynamic k[{i}]: got={g} want={w}");
    }
    for (i, (&g, &w)) in got.v.iter().zip(&want_v).enumerate() {
        assert!((g - w).abs() < 1e-5, "dynamic v[{i}]: got={g} want={w}");
    }
}

#[test]
fn relative_prep_batch_matches_sequential_single_row_static_and_dynamic() {
    let rig = Rig::new();
    let shape = PrepShape {
        queries: 4,
        kv: 2,
        dims: 16,
    };
    let n_tokens = 11usize;
    let q_w = shape.queries * PREP_WIDTH;
    let rel_w = shape.queries * shape.dims;
    let kv_w = shape.kv * PREP_WIDTH;
    let make = |n: usize, seed: usize| -> Vec<f32> {
        (0..n)
            .map(|i| (((i * 31 + seed * 19) % 89) as f32 - 44.0) * 0.025)
            .collect()
    };

    for &(dynamic, first_pos) in &[(false, 0usize), (false, 2), (true, 0), (true, 10)] {
        let log = dynamic.then_some(LogScale {
            floor: 4,
            alpha: 0.125,
        });
        let math = PrepMath {
            qk_limit: 2.5,
            rel_limit: 1.75,
            eps: 1e-6,
            log,
        };
        let q_init = make(n_tokens * q_w, 1 + first_pos);
        let rel_init = make(n_tokens * rel_w, 2 + first_pos);
        let raw_k_v = make(n_tokens * kv_w, 3 + first_pos);
        let raw_v_v = make(n_tokens * kv_w, 4 + first_pos);
        let sinks_v = make(n_tokens * shape.queries, 5);
        let gates_v = make(n_tokens * q_w, 6);
        let q_scale_v = make(q_w, 7);
        let rel_scale_v = make(rel_w, 8);
        let k_taps_v = make(kv_w * PREP_TAPS, 9);
        let v_taps_v = make(kv_w * PREP_TAPS, 10);
        let k_hist_init = make(kv_w * (PREP_TAPS - 1), 11);
        let v_hist_init = make(kv_w * (PREP_TAPS - 1), 12);
        let dyn_k_v = make(n_tokens * shape.kv * PREP_TAPS, 13);
        let dyn_v_v = make(n_tokens * shape.kv * PREP_TAPS, 14);
        let pos_scales_v: Vec<f32> = (0..n_tokens)
            .map(|t| match log {
                Some(ls) => log_pos_scale((first_pos + t) as i32, ls),
                None => 1.0,
            })
            .collect();
        let status_words = 1 + 2 * (shape.queries + shape.kv);

        // Batch execution
        let q_b = Padded::new(&rig.ctx, &f32_bytes(&q_init), 4);
        let rel_b = Padded::new(&rig.ctx, &f32_bytes(&rel_init), 4);
        let rk_b = Padded::new(&rig.ctx, &f32_bytes(&raw_k_v), 4);
        let rv_b = Padded::new(&rig.ctx, &f32_bytes(&raw_v_v), 4);
        let k_b = Padded::new(&rig.ctx, &f32_bytes(&vec![0.0; n_tokens * kv_w]), 4);
        let v_b = Padded::new(&rig.ctx, &f32_bytes(&vec![0.0; n_tokens * kv_w]), 4);
        let s_b = Padded::new(&rig.ctx, &f32_bytes(&sinks_v), 4);
        let g_b = Padded::new(&rig.ctx, &f32_bytes(&gates_v), 4);
        let qs_b = Padded::new(&rig.ctx, &f32_bytes(&q_scale_v), 4);
        let rs_b = Padded::new(&rig.ctx, &f32_bytes(&rel_scale_v), 4);
        let kt_b = Padded::new(&rig.ctx, &f32_bytes(&k_taps_v), 4);
        let vt_b = Padded::new(&rig.ctx, &f32_bytes(&v_taps_v), 4);
        let kh_b = Padded::new(&rig.ctx, &f32_bytes(&k_hist_init), 4);
        let vh_b = Padded::new(&rig.ctx, &f32_bytes(&v_hist_init), 4);
        let st_b = Padded::new(&rig.ctx, &vec![0u8; status_words * 4], 4);
        let ps_b = Padded::new(&rig.ctx, &f32_bytes(&pos_scales_v), 4);
        let dk_b = Padded::new(&rig.ctx, &f32_bytes(&dyn_k_v), 4);
        let dv_b = Padded::new(&rig.ctx, &f32_bytes(&dyn_v_v), 4);

        let mut frame = rig.ctx.frame();
        frame
            .relative_prep_batch(
                PrepCall {
                    q: q_b.all(),
                    relative: rel_b.all(),
                    raw_k: rk_b.all(),
                    raw_v: rv_b.all(),
                    k: k_b.all(),
                    v: v_b.all(),
                    sinks: s_b.all(),
                    gates: g_b.all(),
                    query_scale: qs_b.all(),
                    relative_scale: rs_b.all(),
                    key_taps: kt_b.all(),
                    value_taps: vt_b.all(),
                    key_history: kh_b.all(),
                    value_history: vh_b.all(),
                    status: st_b.all(),
                    position: dynamic.then_some(first_pos as i32),
                    shape,
                    history: first_pos.min(PREP_TAPS - 1),
                    math,
                },
                n_tokens,
                ps_b.all(),
                dynamic.then_some((dk_b.all(), dv_b.all())),
            )
            .expect("relative_prep_batch");
        frame.drain().expect("drain batch");

        // Sequential single-row execution
        let q_s = Padded::new(&rig.ctx, &f32_bytes(&q_init), 4);
        let rel_s = Padded::new(&rig.ctx, &f32_bytes(&rel_init), 4);
        let k_s = Padded::new(&rig.ctx, &f32_bytes(&vec![0.0; n_tokens * kv_w]), 4);
        let v_s = Padded::new(&rig.ctx, &f32_bytes(&vec![0.0; n_tokens * kv_w]), 4);
        let kh_s = Padded::new(&rig.ctx, &f32_bytes(&k_hist_init), 4);
        let vh_s = Padded::new(&rig.ctx, &f32_bytes(&v_hist_init), 4);
        let st_s = Padded::new(&rig.ctx, &vec![0u8; status_words * 4], 4);
        let dyn_unit = shape.kv * PREP_TAPS * 4;
        for t in 0..n_tokens {
            let mut f = rig.ctx.frame();
            let call = PrepCall {
                q: q_s.range(t * q_w * 4, q_w * 4),
                relative: rel_s.range(t * rel_w * 4, rel_w * 4),
                raw_k: rk_b.range(t * kv_w * 4, kv_w * 4),
                raw_v: rv_b.range(t * kv_w * 4, kv_w * 4),
                k: k_s.range(t * kv_w * 4, kv_w * 4),
                v: v_s.range(t * kv_w * 4, kv_w * 4),
                sinks: s_b.range(t * shape.queries * 4, shape.queries * 4),
                gates: g_b.range(t * q_w * 4, q_w * 4),
                query_scale: qs_b.all(),
                relative_scale: rs_b.all(),
                key_taps: kt_b.all(),
                value_taps: vt_b.all(),
                key_history: kh_s.all(),
                value_history: vh_s.all(),
                status: st_s.all(),
                position: dynamic.then_some((first_pos + t) as i32),
                shape,
                history: (first_pos + t).min(PREP_TAPS - 1),
                math,
            };
            if dynamic {
                f.relative_prep_dynamic(
                    call,
                    dk_b.range(t * dyn_unit, dyn_unit),
                    dv_b.range(t * dyn_unit, dyn_unit),
                )
                .expect("seq dynamic");
            } else {
                f.relative_prep(call).expect("seq static");
            }
            f.drain().expect("drain seq");
        }

        assert_eq!(
            floats(&q_b.read("qb")),
            floats(&q_s.read("qs")),
            "q mismatch dyn={dynamic} pos={first_pos}"
        );
        assert_eq!(
            floats(&rel_b.read("rb")),
            floats(&rel_s.read("rs")),
            "rel mismatch dyn={dynamic} pos={first_pos}"
        );
        assert_eq!(
            floats(&k_b.read("kb")),
            floats(&k_s.read("ks")),
            "k mismatch dyn={dynamic} pos={first_pos}"
        );
        assert_eq!(
            floats(&v_b.read("vb")),
            floats(&v_s.read("vs")),
            "v mismatch dyn={dynamic} pos={first_pos}"
        );
        assert_eq!(
            floats(&kh_b.read("khb")),
            floats(&kh_s.read("khs")),
            "kh mismatch dyn={dynamic} pos={first_pos}"
        );
        assert_eq!(
            floats(&vh_b.read("vhb")),
            floats(&vh_s.read("vhs")),
            "vh mismatch dyn={dynamic} pos={first_pos}"
        );
    }
}
